/* SPDX-License-Identifier: Apache-2.0 */
/* q4_engine.c - Portable Stage 1-3 Qwen4-35B-A3B 40-layer trunk orchestrator,
 * Hyper-Connections (4-stream GatedResidual), Layer-1 dilated PLE/Engram block,
 * 1M-context Cody-Waite double-precision modular RoPE, O(1) tensor directory binder,
 * non-mutating verify commit, and host-ref pthread worker pool shim.
 *
 * Compiles identically on:
 *   - Hexagon v81 cDSP (hexagon-clang -mv81 -mhvx -mhvx-length=128B -mhmx)
 *   - Host x86_64 / ARM64 C11 (libq4_host_ref.so / test_golden_host)
 */
#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#ifdef __hexagon__
#include <HAP_perf.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#else
#include <pthread.h>
#include <unistd.h>
#include <stdatomic.h>
#endif

static void *q4_alloc_aligned(size_t align, size_t bytes) {
    if (bytes == 0u) bytes = align;
    size_t sz = (bytes + align - 1u) & ~(align - 1u);
#ifdef __hexagon__
    void *p = memalign(align, sz);
    if (p) memset(p, 0, sz);
    return p;
#else
    void *p = NULL;
    if (posix_memalign(&p, align, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
#endif
}

static inline float q4_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

static inline float q4_silu_f32(float x) {
    return x * q4_sigmoid_f32(x);
}

/* =========================================================================
 * Host-build (#ifndef __hexagon__) portable pthread worker pool shim
 * ========================================================================= */
#ifndef __hexagon__
typedef struct {
    pthread_mutex_t dispatch_mu;
    pthread_mutex_t mu;
    pthread_cond_t  cv_go;
    pthread_cond_t  cv_done;
    pthread_t       threads[Q4_DSP_MAX_WORKERS];
    uint32_t        n_workers;
    uint64_t        epoch;
    uint32_t        done_cnt;
    int             stop;
    int             started;
    q4_work_fn_t    fn;
    void           *arg;
} q4_host_pool_t;

static q4_host_pool_t g_host_pool;
static pthread_once_t g_host_pool_once = PTHREAD_ONCE_INIT;
static _Thread_local int g_host_pool_in_worker = 0;

typedef struct { uint32_t wid; } q4_hw_arg_t;
static q4_hw_arg_t g_hw_args[Q4_DSP_MAX_WORKERS];

static void *q4_host_worker_entry(void *vp) {
    uint32_t wid = ((const q4_hw_arg_t *)vp)->wid;
    uint64_t seen = 0ULL;
    for (;;) {
        pthread_mutex_lock(&g_host_pool.mu);
        while (g_host_pool.epoch == seen && !g_host_pool.stop) {
            pthread_cond_wait(&g_host_pool.cv_go, &g_host_pool.mu);
        }
        if (g_host_pool.stop) {
            pthread_mutex_unlock(&g_host_pool.mu);
            break;
        }
        seen = g_host_pool.epoch;
        q4_work_fn_t fn = g_host_pool.fn;
        void *arg       = g_host_pool.arg;
        uint32_t nw     = g_host_pool.n_workers;
        pthread_mutex_unlock(&g_host_pool.mu);

        g_host_pool_in_worker = 1;
        if (fn) fn(arg, wid, nw);
        g_host_pool_in_worker = 0;

        pthread_mutex_lock(&g_host_pool.mu);
        g_host_pool.done_cnt++;
        if (g_host_pool.done_cnt >= nw - 1u) {
            pthread_cond_signal(&g_host_pool.cv_done);
        }
        pthread_mutex_unlock(&g_host_pool.mu);
    }
    return NULL;
}

static void q4_host_pool_shutdown(void) {
    if (!g_host_pool.started) return;
    pthread_mutex_lock(&g_host_pool.mu);
    g_host_pool.stop = 1;
    pthread_cond_broadcast(&g_host_pool.cv_go);
    pthread_mutex_unlock(&g_host_pool.mu);
    for (uint32_t i = 1u; i < g_host_pool.n_workers; i++) {
        pthread_join(g_host_pool.threads[i], NULL);
    }
    g_host_pool.started = 0;
}

static void q4_host_pool_init_once(void) {
    pthread_mutex_init(&g_host_pool.dispatch_mu, NULL);
    pthread_mutex_init(&g_host_pool.mu, NULL);
    pthread_cond_init(&g_host_pool.cv_go, NULL);
    pthread_cond_init(&g_host_pool.cv_done, NULL);
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t nw = (ncpu > 1) ? (uint32_t)ncpu : 1u;
    const char *env = getenv("Q4_HOST_THREADS");
    if (env && atoi(env) > 0) nw = (uint32_t)atoi(env);
    if (nw > Q4_DSP_MAX_WORKERS) nw = Q4_DSP_MAX_WORKERS;
    if (nw > 8u && !env) nw = 8u;
    g_host_pool.n_workers = nw;
    g_host_pool.started   = 1;
    for (uint32_t i = 1u; i < nw; i++) {
        g_hw_args[i].wid = i;
        if (pthread_create(&g_host_pool.threads[i], NULL, q4_host_worker_entry, &g_hw_args[i]) != 0) {
            g_host_pool.n_workers = i;
            break;
        }
    }
    atexit(q4_host_pool_shutdown);
}

void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    (void)sess;
    if (!fn) return;
    pthread_once(&g_host_pool_once, q4_host_pool_init_once);
    uint32_t nw = g_host_pool.n_workers;
    if (nw <= 1u || g_host_pool_in_worker) {
        fn(arg, 0u, 1u);
        return;
    }
    pthread_mutex_lock(&g_host_pool.dispatch_mu);
    pthread_mutex_lock(&g_host_pool.mu);
    g_host_pool.fn       = fn;
    g_host_pool.arg      = arg;
    g_host_pool.done_cnt = 0u;
    g_host_pool.epoch++;
    pthread_cond_broadcast(&g_host_pool.cv_go);
    pthread_mutex_unlock(&g_host_pool.mu);

    g_host_pool_in_worker = 1;
    fn(arg, 0u, nw);
    g_host_pool_in_worker = 0;

    pthread_mutex_lock(&g_host_pool.mu);
    while (g_host_pool.done_cnt < nw - 1u) {
        pthread_cond_wait(&g_host_pool.cv_done, &g_host_pool.mu);
    }
    pthread_mutex_unlock(&g_host_pool.mu);
    pthread_mutex_unlock(&g_host_pool.dispatch_mu);
}

uint32_t q4_session_n_workers(const q4_dsp_session_t *sess) {
    (void)sess;
    pthread_once(&g_host_pool_once, q4_host_pool_init_once);
    return g_host_pool.n_workers;
}
uint32_t q4_session_flags(const q4_dsp_session_t *sess) {
    (void)sess;
    return 0u;
}
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *sess) {
    (void)sess;
    return Q4_DEFAULT_WATCHDOG_PCYCLES;
}
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *sess) { (void)sess; return NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *sess)  { (void)sess; return NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *sess)         { (void)sess; return Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *sess)       { (void)sess; }
int  q4_session_hmx_available(const q4_dsp_session_t *s) { (void)s; return 0; }
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s; (void)fn; (void)arg; return Q4_ERR_HMX_LOCK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s)            { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *sess) { (void)sess; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *sess, uint32_t stage) { (void)sess; (void)stage; }
#endif /* !__hexagon__ */

/* =========================================================================
 * Reusable Exact Math Primitives
 * ========================================================================= */

void q4_rms_norm_f32(float *out, const float *x, const float *w, uint32_t d,
                     float eps, int plus_one, int use_ref) {
    if (!out || !x || d == 0u) return;
#ifdef __hexagon__
    if (!use_ref && d >= 64u && (d & 31u) == 0u &&
        ((uintptr_t)out & 127u) == 0u && ((uintptr_t)x & 127u) == 0u) {
        const float inv_d = 1.0f / (float)d;
        if (w && ((uintptr_t)w & 127u) == 0u) {
            if (plus_one) {
                q4_hvx_rmsnorm_p1_f32_v81(out, x, w, d, inv_d, eps);
            } else {
                q4_hvx_rmsnorm_f32_v81(out, x, w, d, inv_d, eps);
            }
            return;
        } else if (!w) {
            q4_hvx_l2_norm_f32_v81(out, x, d, inv_d, eps);
            return;
        }
    }
#endif
    float ss = 0.0f;
#ifdef __hexagon__
    if (!use_ref && (d & 31u) == 0u && ((uintptr_t)x & 127u) == 0u) {
        ss = q4_hvx_sum_sq_f32_v81(x, d);
    } else
#endif
    {
        for (uint32_t i = 0u; i < d; i++) {
            ss += x[i] * x[i];
        }
    }
    float inv_rms = 1.0f / sqrtf(ss / (float)d + eps);
    (void)use_ref;
    if (w) {
        if (plus_one) {
            for (uint32_t i = 0u; i < d; i++) out[i] = x[i] * inv_rms * (1.0f + w[i]);
        } else {
            for (uint32_t i = 0u; i < d; i++) out[i] = x[i] * inv_rms * w[i];
        }
    } else {
        for (uint32_t i = 0u; i < d; i++) out[i] = x[i] * inv_rms;
    }
}

void q4_grouped_rms_norm_f32(float *out, const float *x, const float *w,
                             uint32_t groups, uint32_t d, float eps, int plus_one, int use_ref) {
    for (uint32_t g = 0u; g < groups; g++) {
        q4_rms_norm_f32(out + (size_t)g * d,
                        x   + (size_t)g * d,
                        w ? (w + (size_t)g * d) : NULL,
                        d, eps, plus_one, use_ref);
    }
}

void q4_l2_norm_f32(float *out, const float *x, uint32_t d, float eps, int use_ref) {
#ifdef __hexagon__
    if (!use_ref && d >= 32u && (d & 31u) == 0u &&
        ((uintptr_t)x & 127u) == 0u && ((uintptr_t)out & 127u) == 0u) {
        q4_hvx_l2_norm_f32_v81(out, x, d, 1.0f, eps);
        return;
    }
#else
    (void)use_ref;
#endif
    float ss = 0.0f;
    for (uint32_t i = 0u; i < d; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss + eps);
    for (uint32_t i = 0u; i < d; i++) out[i] = x[i] * inv;
}

/* 1M-context safe NeoX half-split RoPE (rot_dim = 64 for QSA, 128 for DFlash2).
 * Uses double-precision Cody-Waite modular reduction modulo 2*pi so pos=1,048,576+
 * retains full FP32 sin/cos precision on high-frequency dims! */
void q4_rope_neox_sincos_f32(uint32_t rot_dim, const double *inv_freq,
                             int32_t pos_t, int32_t pos_h, int32_t pos_w, int is_mrope,
                             float *cos_out, float *sin_out, int use_ref) {
    static const double INV_TWO_PI = 0.159154943091895335768883763372514362;
    /* Exact Cody-Waite split of 2*pi: HI has 24 trailing zero mantissa bits */
    static const double TWO_PI_HI  = 6.283185307179586231995926937088370323e+00;
    static const double TWO_PI_LO  = 2.449293598294706413580420064234383276e-16;
    const uint32_t half = rot_dim >> 1;
#ifdef __hexagon__
    if (!use_ref && half >= 32u && (half & 31u) == 0u && half <= 128u &&
        (((uintptr_t)cos_out | (uintptr_t)sin_out) & 127u) == 0u) {
        float ang_f[128] __attribute__((aligned(128)));
        for (uint32_t p = 0u; p < half; p++) {
            int32_t pos = pos_t;
            if (is_mrope) {
                uint32_t sec = p % 3u;
                pos = (sec == 0u) ? pos_t : ((sec == 1u) ? pos_h : pos_w);
            }
            double dp    = (pos >= 0) ? (double)(uint32_t)pos : (double)pos;
            double angle = dp * inv_freq[p];
            if (fabs(angle) > 3.14159265358979323846) {
                double k = floor(angle * INV_TWO_PI + 0.5);
                angle = (angle - k * TWO_PI_HI) - k * TWO_PI_LO;
            }
            ang_f[p] = (float)angle;
        }
        q4_hvx_sincos_f32_v81(ang_f, cos_out, sin_out, half);
        return;
    }
#else
    (void)use_ref;
#endif
    for (uint32_t p = 0u; p < half; p++) {
        int32_t pos = pos_t;
        if (is_mrope) {
            uint32_t sec = p % 3u;
            pos = (sec == 0u) ? pos_t : ((sec == 1u) ? pos_h : pos_w);
        }
        double dp    = (pos >= 0) ? (double)(uint32_t)pos : (double)pos;
        double angle = dp * inv_freq[p];
        /* Range-reduce large angles (pos up to 1M+) before cos/sin */
        if (fabs(angle) > 3.14159265358979323846) {
            double k = floor(angle * INV_TWO_PI + 0.5);
            angle = (angle - k * TWO_PI_HI) - k * TWO_PI_LO;
        }
        cos_out[p] = (float)cos(angle);
        sin_out[p] = (float)sin(angle);
    }
}

void q4_rope_neox_apply_f32(float *heads, uint32_t n_heads, uint32_t head_stride_f32,
                            uint32_t rot_dim, const float *cos_tab, const float *sin_tab,
                            int use_ref) {
    if (!heads || !cos_tab || !sin_tab || n_heads == 0u || rot_dim == 0u) return;
#ifdef __hexagon__
    if (!use_ref && (((uintptr_t)cos_tab | (uintptr_t)sin_tab) & 127u) == 0u) {
        if (rot_dim == 64u) {
            q4_hvx_rope_neox64_f32_v81(heads, n_heads, head_stride_f32 * 4u, cos_tab, sin_tab);
            return;
        }
        if (rot_dim == 128u) {
            q4_hvx_rope_neox128_f32_v81(heads, n_heads, head_stride_f32 * 4u, cos_tab, sin_tab);
            return;
        }
    }
#else
    (void)use_ref;
#endif
    const uint32_t half = rot_dim >> 1;
    for (uint32_t h = 0u; h < n_heads; h++) {
        float *x = heads + (size_t)h * head_stride_f32;
        for (uint32_t p = 0u; p < half; p++) {
            float c = cos_tab[p], s = sin_tab[p];
            float a = x[p], b = x[p + half];
            x[p]        = a * c - b * s;
            x[p + half] = a * s + b * c;
        }
    }
}

void q4_rope_neox_f32(float *x, uint32_t rot_dim, const double *inv_freq,
                      int32_t pos_t, int32_t pos_h, int32_t pos_w, int is_mrope) {
    static const double INV_TWO_PI = 0.159154943091895335768883763372514362;
    /* Exact Cody-Waite split of 2*pi: HI has 24 trailing zero mantissa bits */
    static const double TWO_PI_HI  = 6.283185307179586231995926937088370323e+00;
    static const double TWO_PI_LO  = 2.449293598294706413580420064234383276e-16;
    const uint32_t half = rot_dim >> 1;
    for (uint32_t p = 0u; p < half; p++) {
        int32_t pos = pos_t;
        if (is_mrope) {
            uint32_t sec = p % 3u;
            pos = (sec == 0u) ? pos_t : ((sec == 1u) ? pos_h : pos_w);
        }
        double dp    = (pos >= 0) ? (double)(uint32_t)pos : (double)pos;
        double angle = dp * inv_freq[p];
        /* Range-reduce large angles (pos up to 1M+) before cos/sin */
        if (fabs(angle) > 3.14159265358979323846) {
            double k = floor(angle * INV_TWO_PI + 0.5);
            angle = (angle - k * TWO_PI_HI) - k * TWO_PI_LO;
        }
        float c = (float)cos(angle);
        float s = (float)sin(angle);
        float a = x[p];
        float b = x[p + half];
        x[p]        = a * c - b * s;
        x[p + half] = a * s + b * c;
    }
}

int q4_tensor_load_f32(const q4_tensor_view_t *tv, float *dst, uint32_t max_elems) {
    if (!tv || !tv->data || !dst || !tv->desc) return Q4_ERR_INVALID_ARG;
    const q4_tensor_desc_t *d = tv->desc;
    uint64_t total = (d->dims[0] > 0u) ? (uint64_t)d->dims[0] : 1ULL;
    for (uint32_t i = 1u; i < d->n_dims && i < 4u; i++) {
        if (d->dims[i] > 0u) total *= (uint64_t)d->dims[i];
    }
    if (total > (uint64_t)max_elems) total = (uint64_t)max_elems;

    if (tv->qtype == Q4_QT_F32) {
        memcpy(dst, tv->data, (size_t)total * sizeof(float));
        return Q4_OK;
    }
    if (tv->qtype == Q4_QT_BF16) {
        const uint16_t *p = (const uint16_t *)tv->data;
        for (uint32_t i = 0u; i < (uint32_t)total; i++) dst[i] = q4_bf16_to_f32_bits(p[i]);
        return Q4_OK;
    }
    if (tv->qtype == Q4_QT_F16) {
        const uint16_t *p = (const uint16_t *)tv->data;
        for (uint32_t i = 0u; i < (uint32_t)total; i++) dst[i] = q4_f16_to_f32_bits(p[i]);
        return Q4_OK;
    }
    /* Quantized 1D/2D fallback */
    uint32_t k_cols = tv->k_cols;
    uint32_t rows   = (uint32_t)(total / (k_cols ? k_cols : 1u));
    for (uint32_t r = 0u; r < rows; r++) {
        int rc = q4_dequant_row_ref(tv->qtype, tv->layout_mode, tv->flags & Q4_QMODE_MASK,
                                    tv->scale_exp_bias, tv->data, tv->plane_off,
                                    r, k_cols, dst + (size_t)r * k_cols);
        if (rc != Q4_OK) return rc;
    }
    return Q4_OK;
}

void q4_dbg_emit(q4_engine_ctx_t *ctx, uint32_t point, uint32_t layer_id,
                 const char *name, const void *data, size_t bytes) {
    if (!ctx || !data || bytes == 0u) return;
    if (ctx->dbg.on_tensor && name) {
        ctx->dbg.on_tensor(ctx->dbg.user, name, layer_id, data, bytes);
    }
    if (ctx->dbg.buf && point != 0u && ctx->dbg.point == point &&
        (ctx->dbg.layer_id == layer_id || ctx->dbg.layer_id == Q4_LAYER_GLOBAL)) {
        size_t n = (bytes <= (size_t)ctx->dbg.cap) ? bytes : (size_t)ctx->dbg.cap;
        memcpy(ctx->dbg.buf, data, n);
        ctx->dbg.written  = (uint32_t)n;
        ctx->dbg.captured = 1;
    }
}

/* =========================================================================
 * Hyper-Connections (4-stream Qwen4MoeTextGatedResidual)
 * ========================================================================= */

#ifdef __hexagon__
typedef struct {
    const float *hn;
    const float *u;
    float       *mixed_out;
    uint32_t     batch_k;
} q4_hc_mix_job_t;

static void q4_hc_mix_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hc_mix_job_t *j = (const q4_hc_mix_job_t *)arg;
    /* Partition Q4_HIDDEN_SIZE (2048 = 64 HVX vectors) into 128B-aligned chunks. */
    const uint32_t nvec = Q4_HIDDEN_SIZE >> 5; /* 64 */
    const uint32_t vpw  = (nvec + nw - 1u) / nw;
    const uint32_t v0   = wid * vpw;
    if (v0 >= nvec) return;
    const uint32_t v1   = (v0 + vpw < nvec) ? (v0 + vpw) : nvec;
    const uint32_t d0   = v0 << 5;
    const uint32_t cnt  = (v1 - v0) << 5;
    for (uint32_t t = 0u; t < j->batch_k; t++) {
        const float *ht = j->hn + (size_t)t * 8192u + d0;
        const float *ut = j->u  + (size_t)t * 8192u + d0;
        float *mt       = j->mixed_out + (size_t)t * Q4_HIDDEN_SIZE + d0;
        q4_hvx_hc_mix4_f32_v81(mt, ht, ut, Q4_HIDDEN_SIZE * (uint32_t)sizeof(float), cnt);
    }
}

typedef struct {
    float       *hn;
    const float *R;
    const float *wn;
    uint32_t     batch_k;
    float        eps;
    int          plus_one;
    int          use_ref;
} q4_hc_norm_job_t;

static void q4_hc_norm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hc_norm_job_t *j = (const q4_hc_norm_job_t *)arg;
    const uint32_t total = j->batch_k * Q4_HC_STREAMS;
    for (uint32_t idx = wid; idx < total; idx += nw) {
        uint32_t t = idx / Q4_HC_STREAMS;
        uint32_t c = idx % Q4_HC_STREAMS;
        size_t off = (size_t)t * 8192u + (size_t)c * Q4_HIDDEN_SIZE;
        q4_rms_norm_f32(j->hn + off, j->R + off,
                        j->wn ? (j->wn + (size_t)c * Q4_HIDDEN_SIZE) : NULL,
                        Q4_HIDDEN_SIZE, j->eps, j->plus_one, j->use_ref);
    }
}
#endif

#ifdef __hexagon__
static inline float q4_hc_exp2_neg(int8_t bias) {
    if (bias == 0) return 1.0f;
    int32_t e = 127 - (int32_t)bias;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t u = (uint32_t)e << 23;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* Arm 21a (§2.1): Persistent Single-Dispatch q4_hc_read Sub-Megakernel.
 * Collapses 5 q4_pool_dispatch global barriers -> 1 dispatch (-323 barriers/tok!),
 * overlaps w_inj [wid 0..3] with w_down act-quant [wid 4..7], overlaps silu+w_up quant
 * [wid 1] with w_up wait + next-op weight pre-kick [wid 0], and fuses w_up + hc_mix4! */
typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t        *ctx;
    q4_dma_ctx_t           *dma;
    uint8_t                *vslot[2];
    float                  *R_rw;
    const float            *prev_bo;
    const float            *prev_inj;
    const float            *R;
    const float            *wn;
    float                  *hn;
    float                  *lo;
    float                  *u;
    float                  *mixed_out;
    float                  *inj_out;
    const q4_tensor_view_t *w_down;
    const q4_tensor_view_t *w_inj;
    const q4_tensor_view_t *w_up;
    const q4_tensor_view_t *next_w;
    uint32_t                up_bytes;
    uint32_t                next_bytes;
    uint32_t                batch_k;
    uint32_t                flags;
    float                   eps;
    int                     plus_one;
    int                     up_kicked;
    int                     next_kicked;
    q4_submk_barrier_t      bar;
} q4_hc_read_pipe_t;

static void q4_hc_read_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_hc_read_pipe_t *p = (q4_hc_read_pipe_t *)arg;
    const uint32_t n_other  = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t batch_k  = p->batch_k;
    const uint32_t total_hc = batch_k * Q4_HC_STREAMS;
    uint32_t seq = 0u;

    /* ---- Phase 0 (overlapped with w_down uDMA into vslot[0]): Optional fused hc_write + Grouped RMSNorm ---- */
    const int do_write = (p->prev_bo && p->prev_inj && p->R_rw) ? 1 : 0;
    for (uint32_t idx = wid; idx < total_hc; idx += nw) {
        const uint32_t t = idx / Q4_HC_STREAMS;
        const uint32_t c = idx % Q4_HC_STREAMS;
        const size_t off = (size_t)t * 8192u + (size_t)c * Q4_HIDDEN_SIZE;
        if (do_write) {
            const float g = 2.0f * q4_sigmoid_f32(p->prev_inj[idx] * 0.25f);
            q4_hvx_vec_axpy_f32_v81(p->R_rw + off, p->prev_bo + (size_t)t * Q4_HIDDEN_SIZE, g, Q4_HIDDEN_SIZE);
        }
        q4_rms_norm_f32(p->hn + off, p->R + off,
                        p->wn ? (p->wn + (size_t)c * Q4_HIDDEN_SIZE) : NULL,
                        Q4_HIDDEN_SIZE, p->eps, p->plus_one, 0);
    }
    if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != 0) return;

    /* ---- Phase 1 (overlapped with w_down uDMA): w_inj + w_down FWHT/Q8 + wait w_down/kick w_up ---- */
    const int has_inj = (p->inj_out && p->w_inj && p->w_inj->data) ? 1 : 0;
    const uint16_t *wh = has_inj ? (const uint16_t *)p->w_inj->data : NULL;
    const float    ish = has_inj ? q4_hc_exp2_neg(p->w_inj->scale_exp_bias) : 1.0f;

    if (nw >= 8u && has_inj) {
        if (wid < 4u) {
            if (batch_k >= 4u && (((uintptr_t)wh | (uintptr_t)p->hn) & 127u) == 0u) {
                for (uint32_t t = wid; t < batch_k; t += 4u) {
                    float d4[4];
                    q4_hvx_dot4_f16_f32_v81(wh, p->hn + (size_t)t * 8192u, 8192u, d4);
                    float *ot = p->inj_out + (size_t)t * Q4_HC_STREAMS;
                    ot[0] = d4[0] * ish; ot[1] = d4[1] * ish;
                    ot[2] = d4[2] * ish; ot[3] = d4[3] * ish;
                }
            } else {
                for (uint32_t idx = wid; idx < total_hc; idx += 4u) {
                    const uint32_t t = idx / Q4_HC_STREAMS;
                    const uint32_t c = idx % Q4_HC_STREAMS;
                    p->inj_out[idx] = q4_hvx_dot_f16_f32_v81(
                        wh + (size_t)c * 8192u, p->hn + (size_t)t * 8192u, 8192u) * ish;
                }
            }
            if (wid == 0u) {
                (void)q4_dma_wait_all(p->dma);
                p->up_kicked = (q4_dma_copy_async_1d(p->dma, 1u, p->vslot[1],
                                                     p->w_up->data, p->up_bytes, 1) == Q4_OK) ? 1 : 0;
            }
        } else {
            q4_act_t32_g64_slice(p->ctx, p->w_down, p->hn, batch_k, p->flags,
                                 p->ctx->act_q8_buf, p->ctx->act_d_buf, p->ctx->act_sum_buf,
                                 wid - 4u, nw - 4u);
        }
    } else if (nw == 6u && has_inj) {
        /* SM8750 (v79) P1-7: overlap w_inj [wid 0..1] || w_down act_t32_g64 [wid 2..5] (0 idle!) */
        if (wid < 2u) {
            if (batch_k >= 2u && (((uintptr_t)wh | (uintptr_t)p->hn) & 127u) == 0u) {
                for (uint32_t t = wid; t < batch_k; t += 2u) {
                    float d4[4];
                    q4_hvx_dot4_f16_f32_v81(wh, p->hn + (size_t)t * 8192u, 8192u, d4);
                    float *ot = p->inj_out + (size_t)t * Q4_HC_STREAMS;
                    ot[0] = d4[0] * ish; ot[1] = d4[1] * ish;
                    ot[2] = d4[2] * ish; ot[3] = d4[3] * ish;
                }
            } else {
                for (uint32_t idx = wid; idx < total_hc; idx += 2u) {
                    const uint32_t t = idx / Q4_HC_STREAMS;
                    const uint32_t c = idx % Q4_HC_STREAMS;
                    p->inj_out[idx] = q4_hvx_dot_f16_f32_v81(
                        wh + (size_t)c * 8192u, p->hn + (size_t)t * 8192u, 8192u) * ish;
                }
            }
            if (wid == 0u) {
                (void)q4_dma_wait_all(p->dma);
                p->up_kicked = (q4_dma_copy_async_1d(p->dma, 1u, p->vslot[1],
                                                     p->w_up->data, p->up_bytes, 1) == Q4_OK) ? 1 : 0;
            }
        } else {
            q4_act_t32_g64_slice(p->ctx, p->w_down, p->hn, batch_k, p->flags,
                                 p->ctx->act_q8_buf, p->ctx->act_d_buf, p->ctx->act_sum_buf,
                                 wid - 2u, 4u);
        }
    } else if (nw >= 2u) {
        if (has_inj) {
            for (uint32_t idx = wid; idx < total_hc; idx += nw) {
                const uint32_t t = idx / Q4_HC_STREAMS;
                const uint32_t c = idx % Q4_HC_STREAMS;
                p->inj_out[idx] = q4_hvx_dot_f16_f32_v81(
                    wh + (size_t)c * 8192u, p->hn + (size_t)t * 8192u, 8192u) * ish;
            }
        }
        if (wid == 0u) {
            (void)q4_dma_wait_all(p->dma);
            p->up_kicked = (q4_dma_copy_async_1d(p->dma, 1u, p->vslot[1],
                                                 p->w_up->data, p->up_bytes, 1) == Q4_OK) ? 1 : 0;
        } else {
            q4_act_t32_g64_slice(p->ctx, p->w_down, p->hn, batch_k, p->flags,
                                 p->ctx->act_q8_buf, p->ctx->act_d_buf, p->ctx->act_sum_buf,
                                 wid - 1u, nw - 1u);
        }
    } else {
        if (has_inj) {
            for (uint32_t idx = 0u; idx < total_hc; idx++) {
                const uint32_t t = idx / Q4_HC_STREAMS;
                const uint32_t c = idx % Q4_HC_STREAMS;
                p->inj_out[idx] = q4_hvx_dot_f16_f32_v81(
                    wh + (size_t)c * 8192u, p->hn + (size_t)t * 8192u, 8192u) * ish;
            }
        }
        q4_act_t32_g64_slice(p->ctx, p->w_down, p->hn, batch_k, p->flags,
                             p->ctx->act_q8_buf, p->ctx->act_d_buf, p->ctx->act_sum_buf, 0u, 1u);
        (void)q4_dma_wait_all(p->dma);
        p->up_kicked = (q4_dma_copy_async_1d(p->dma, 1u, p->vslot[1],
                                             p->w_up->data, p->up_bytes, 1) == Q4_OK) ? 1 : 0;
    }
    if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != 0) return;

    /* ---- Phase 2 (overlapped with w_up uDMA into vslot[1]): w_down GEMV from VTCM[0] ---- */
    q4_lin_t32_vtcm_slice(p->ctx, p->w_down, p->vslot[0], Q4_HC_LOWRANK,
                          p->ctx->act_q8_buf, p->ctx->act_d_buf, p->ctx->act_sum_buf,
                          batch_k, p->flags, p->lo, Q4_HC_LOWRANK, wid, nw);
    if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != 0) return;

    /* ---- Phase 2.5 (overlapped): wid 1..nw-1 run parallel silu+w_up quant while wid 0 waits w_up & pre-kicks next_w into dead VTCM[0]! ---- */
    const uint32_t n_lo = batch_k * Q4_HC_LOWRANK;
    if (nw >= 2u) {
        if (wid == 0u) {
            if (p->up_kicked) (void)q4_dma_wait_all(p->dma);
            if (p->next_w && p->next_w->data && p->next_bytes > 0u) {
                if (q4_dma_copy_async_1d(p->dma, 0u, p->vslot[0],
                                         p->next_w->data, p->next_bytes, 1) == Q4_OK) {
                    p->next_kicked = 1;
                }
            }
        } else {
            const uint32_t sub_wid      = wid - 1u;
            const uint32_t sub_nw       = nw - 1u;
            const uint32_t total_groups = batch_k * (Q4_HC_LOWRANK >> 6);
            uint32_t gpw = (total_groups + sub_nw - 1u) / sub_nw;
            if (total_groups >= 2u * sub_nw && (gpw & 1u)) gpw++;
            const uint32_t g0 = sub_wid * gpw;
            if (g0 < total_groups) {
                const uint32_t g1  = (g0 + gpw < total_groups) ? (g0 + gpw) : total_groups;
                const uint32_t cnt = (g1 - g0) * 64u;
                float *lp = p->lo + (size_t)g0 * 64u;
                if (((uintptr_t)lp & 127u) == 0u) {
                    q4_hvx_vec_scale_f32_v81(lp, 0.25f, cnt);
                    q4_hvx_silu_f32_v81(lp, lp, cnt);
                } else {
                    for (uint32_t i = 0u; i < cnt; i++) {
                        lp[i] = q4_silu_f32(lp[i] * 0.25f);
                    }
                }
                q4_act_t32_g64_slice(p->ctx, p->w_up, p->lo, batch_k, p->flags,
                                     p->ctx->act_q8_buf, p->ctx->act_d_buf, p->ctx->act_sum_buf,
                                     sub_wid, sub_nw);
            }
        }
    } else {
        if ((n_lo & 31u) == 0u && ((uintptr_t)p->lo & 127u) == 0u) {
            q4_hvx_vec_scale_f32_v81(p->lo, 0.25f, n_lo);
            q4_hvx_silu_f32_v81(p->lo, p->lo, n_lo);
        } else {
            for (uint32_t i = 0u; i < n_lo; i++) {
                p->lo[i] = q4_silu_f32(p->lo[i] * 0.25f);
            }
        }
        q4_act_t32_g64_slice(p->ctx, p->w_up, p->lo, batch_k, p->flags,
                             p->ctx->act_q8_buf, p->ctx->act_d_buf, p->ctx->act_sum_buf, 0u, 1u);
        if (p->up_kicked) (void)q4_dma_wait_all(p->dma);
        if (p->next_w && p->next_w->data && p->next_bytes > 0u) {
            if (q4_dma_copy_async_1d(p->dma, 0u, p->vslot[0],
                                     p->next_w->data, p->next_bytes, 1) == Q4_OK) {
                p->next_kicked = 1;
            }
        }
    }
    if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != 0) return;

    /* ---- Phase 3 (overlapped with next_w uDMA into VTCM[0]): Fused 32-ch L1D/VTCM w_up + hc_mix4 (0 buf_hc_u DDR!) ---- */
    const uint8_t *up_ptr = p->up_kicked ? p->vslot[1] : p->w_up->data;
    if (p->w_up->qtype == Q4_QT_HVX_Q8_G64 || p->w_up->qtype == Q4_QT_HVX_W4_G64) {
        const int is_q8 = (p->w_up->qtype == Q4_QT_HVX_Q8_G64);
        const size_t tbytes = is_q8 ? (32u * 256u + 32u * 4u * 2u) : (16u * 256u + 32u * 4u * 2u);
        const uint32_t tpw  = (64u + nw - 1u) / nw;
        const uint32_t ti0  = wid * tpw;
        if (ti0 >= 64u) return;
        const uint32_t ti1  = (ti0 + tpw < 64u) ? (ti0 + tpw) : 64u;
        const float inv_sh  = q4_hc_exp2_neg(p->w_up->scale_exp_bias);
        const int8_t  *xq_u = p->ctx->act_q8_buf;
        const float   *xd_u = p->ctx->act_d_buf;
        const int32_t *xs_u = p->ctx->act_sum_buf;
        float u_tile[4][4][32] __attribute__((aligned(128))); /* 2 KiB L1D [tok][stream][32 ch] — ZERO buf_hc_u DDR! */
        for (uint32_t ti = ti0; ti < ti1; ti++) {
            const uint32_t d0 = ti << 5;
            uint32_t t = 0u;
            while (t < batch_k) {
                const uint32_t rem = batch_k - t;
                const int8_t  *xqt = xq_u + (size_t)t * 256u;
                const float   *xdt = xd_u + (size_t)t * 4u;
                if (rem >= 4u) {
                    if (is_q8) {
                        for (uint32_t c = 0u; c < 4u; c++) {
                            const uint8_t *tile = up_ptr + (size_t)(c * 64u + ti) * tbytes;
                            q4_hvx_gemv_t32_q8_k256_32rows_k4_v81(
                                (const int8_t *)tile, (const uint16_t *)(tile + 32u * 256u),
                                xqt, xdt, inv_sh, u_tile[0][c], 512u);
                        }
                    } else {
                        const int32_t *xst = xs_u + (size_t)t * 4u;
                        const void *const xds[2] = { xdt, xst };
                        for (uint32_t c = 0u; c < 4u; c++) {
                            const uint8_t *tile = up_ptr + (size_t)(c * 64u + ti) * tbytes;
                            q4_hvx_gemv_t32_w4_k256_32rows_k4_v81(
                                tile, (const uint16_t *)(tile + 16u * 256u),
                                xqt, xds, inv_sh, u_tile[0][c], 512u);
                        }
                    }
                    q4_hvx_hc_mix4_tile32_batch_f32_v81(p->mixed_out + (size_t)t * 2048u + d0,
                                                        p->hn + (size_t)t * 8192u + d0,
                                                        &u_tile[0][0][0], 4u);
                    t += 4u;
                } else if (rem >= 2u) {
                    if (is_q8) {
                        for (uint32_t c = 0u; c < 4u; c++) {
                            const uint8_t *tile = up_ptr + (size_t)(c * 64u + ti) * tbytes;
                            q4_hvx_gemv_t32_q8_k256_32rows_k2_v81(
                                (const int8_t *)tile, (const uint16_t *)(tile + 32u * 256u),
                                xqt, xdt, inv_sh, u_tile[0][c], 512u);
                        }
                    } else {
                        const int32_t *xst = xs_u + (size_t)t * 4u;
                        const void *const xds[2] = { xdt, xst };
                        for (uint32_t c = 0u; c < 4u; c++) {
                            const uint8_t *tile = up_ptr + (size_t)(c * 64u + ti) * tbytes;
                            q4_hvx_gemv_t32_w4_k256_32rows_k2_v81(
                                tile, (const uint16_t *)(tile + 16u * 256u),
                                xqt, xds, inv_sh, u_tile[0][c], 512u);
                        }
                    }
                    q4_hvx_hc_mix4_tile32_batch_f32_v81(p->mixed_out + (size_t)t * 2048u + d0,
                                                        p->hn + (size_t)t * 8192u + d0,
                                                        &u_tile[0][0][0], 2u);
                    t += 2u;
                } else {
                    const int32_t *xst = xs_u + (size_t)t * 4u;
                    const void *const xds[2] = { xdt, xst };
                    for (uint32_t c = 0u; c < 4u; c++) {
                        const uint8_t *tile = up_ptr + (size_t)(c * 64u + ti) * tbytes;
                        if (is_q8) {
                            q4_hvx_gemv_t32_q8_k256_32rows_v81(
                                (const int8_t *)tile, (const uint16_t *)(tile + 32u * 256u),
                                xqt, xdt, inv_sh, u_tile[0][c]);
                        } else {
                            q4_hvx_gemv_t32_w4_k256_32rows_v81(
                                tile, (const uint16_t *)(tile + 16u * 256u),
                                xqt, xds, inv_sh, u_tile[0][c]);
                        }
                    }
                    q4_hvx_hc_mix4_tile32_batch_f32_v81(p->mixed_out + (size_t)t * 2048u + d0,
                                                        p->hn + (size_t)t * 8192u + d0,
                                                        &u_tile[0][0][0], 1u);
                    t += 1u;
                }
            }
        }
    } else {
        q4_lin_t32_vtcm_slice(p->ctx, p->w_up, up_ptr, 8192u,
                              p->ctx->act_q8_buf, p->ctx->act_d_buf, p->ctx->act_sum_buf,
                              batch_k, p->flags, p->u, 8192u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != 0) return;
        const uint32_t nvec = Q4_HIDDEN_SIZE >> 5; /* 64 */
        const uint32_t vpw  = (nvec + nw - 1u) / nw;
        const uint32_t v0   = wid * vpw;
        if (v0 < nvec) {
            const uint32_t v1  = (v0 + vpw < nvec) ? (v0 + vpw) : nvec;
            const uint32_t d0  = v0 << 5;
            const uint32_t cnt = (v1 - v0) << 5;
            for (uint32_t t = 0u; t < batch_k; t++) {
                const float *ht = p->hn + (size_t)t * 8192u + d0;
                const float *ut = p->u  + (size_t)t * 8192u + d0;
                float *mt       = p->mixed_out + (size_t)t * Q4_HIDDEN_SIZE + d0;
                q4_hvx_hc_mix4_f32_v81(mt, ht, ut, Q4_HIDDEN_SIZE * (uint32_t)sizeof(float), cnt);
            }
        }
    }
}

/* Arm 21a (§2.2): Pre-kick next hc_down weight [256x8192 TILE32] into VTCM[0] before q4_hc_write! */
static inline void q4_hc_prekick_down(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_down,
                                      uint32_t batch_k, uint32_t flags) {
    if (!ctx || !w_down || !w_down->data || batch_k >= 16u ||
        (flags & Q4_STEP_FLAG_REF_C_KERNELS) || ctx->dma_busy_moe ||
        ctx->vtcm_preload.inflight) {
        return;
    }
    if (w_down->layout_mode != Q4_LAYOUT_HVX_TILE32 || w_down->k_cols != 8192u ||
        w_down->scale_exp_bias < 0 || ((uintptr_t)w_down->data & 127u) != 0u) {
        return;
    }
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
    const size_t down_b = ((Q4_HC_LOWRANK + 31u) >> 5) * q4_tile32_bytes(w_down->qtype, 8192u);
    if (!vtcm || !dma || !dma->udma_enabled || !vtcm->moe.expert_buf[0] ||
        down_b == 0u || down_b > (size_t)vtcm->moe.expert_buf_bytes) {
        return;
    }
    if (q4_dma_copy_async_1d(dma, 0u, vtcm->moe.expert_buf[0],
                             w_down->data, (uint32_t)down_b, 1) == Q4_OK) {
        ctx->vtcm_preload.src_ptr   = (const void *)w_down->data;
        ctx->vtcm_preload.src_va64  = 0ULL;
        ctx->vtcm_preload.vslot_idx = 0u;
        ctx->vtcm_preload.bytes     = (uint32_t)down_b;
        ctx->vtcm_preload.inflight  = 1u;
    }
}

/* Arm 23a: 8-worker token-parallel F16 w_inj [4x8192] (keeps hn hot in L1D, 8T vs 4T!). */
typedef struct {
    const uint16_t *w_f16;
    const float    *hn;
    float          *inj_out;
    uint32_t        batch_k;
    float           inv_sh;
} q4_hc_inj_f16_job_t;

static void q4_hc_inj_f16_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hc_inj_f16_job_t *j = (const q4_hc_inj_f16_job_t *)arg;
    for (uint32_t t = wid; t < j->batch_k; t += nw) {
        const float *ht = j->hn + (size_t)t * 8192u;
        float *ot = j->inj_out + (size_t)t * Q4_HC_STREAMS;
        if ((((uintptr_t)j->w_f16 | (uintptr_t)ht) & 127u) == 0u) {
            float d4[4];
            q4_hvx_dot4_f16_f32_v81(j->w_f16, ht, 8192u, d4);
            for (uint32_t c = 0u; c < Q4_HC_STREAMS; c++) ot[c] = d4[c] * j->inv_sh;
        } else {
            for (uint32_t c = 0u; c < Q4_HC_STREAMS; c++) {
                ot[c] = q4_hvx_dot_f16_f32_v81(j->w_f16 + (size_t)c * 8192u, ht, 8192u) * j->inv_sh;
            }
        }
    }
}

/* Arm 23a: 32-ch VTCM-tiled HVX fused w_up [8192x256] + hc_mix4 (ZERO buf_hc_u DDR, 0 l2fetch!). */
typedef struct {
    const uint8_t *up_base;
    const int8_t  *xq;
    const float   *xd;
    const int32_t *xs;
    const float   *hn;
    float         *mixed_out;
    uint32_t       batch_k;
    uint16_t       qtype;
    float          inv_sh;
} q4_hc_up_mix4_hvx_job_t;

static void q4_hc_up_mix4_hvx_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hc_up_mix4_hvx_job_t *j = (const q4_hc_up_mix4_hvx_job_t *)arg;
    const int is_q8 = (j->qtype == Q4_QT_HVX_Q8_G64);
    const size_t tbytes = is_q8 ? (32u * 256u + 32u * 4u * 2u) : (16u * 256u + 32u * 4u * 2u);
    const uint32_t tpw  = (64u + nw - 1u) / nw;
    const uint32_t ti0  = wid * tpw;
    if (ti0 >= 64u) return;
    const uint32_t ti1  = (ti0 + tpw < 64u) ? (ti0 + tpw) : 64u;
    float u_tile[4][4][32] __attribute__((aligned(128))); /* 2 KiB L1D — ZERO buf_hc_u DDR! */

    for (uint32_t ti = ti0; ti < ti1; ti++) {
        const uint32_t d0 = ti << 5;
        uint32_t t = 0u;
        while (t < j->batch_k) {
            const uint32_t rem = j->batch_k - t;
            const int8_t  *xqt = j->xq + (size_t)t * 256u;
            const float   *xdt = j->xd + (size_t)t * 4u;
            if (rem >= 4u) {
                if (is_q8) {
                    for (uint32_t c = 0u; c < 4u; c++) {
                        const uint8_t *tile = j->up_base + (size_t)(c * 64u + ti) * tbytes;
                        q4_hvx_gemv_t32_q8_k256_32rows_k4_v81(
                            (const int8_t *)tile, (const uint16_t *)(tile + 32u * 256u),
                            xqt, xdt, j->inv_sh, u_tile[0][c], 512u);
                    }
                } else {
                    const int32_t *xst = j->xs + (size_t)t * 4u;
                    const void *const xds[2] = { xdt, xst };
                    for (uint32_t c = 0u; c < 4u; c++) {
                        const uint8_t *tile = j->up_base + (size_t)(c * 64u + ti) * tbytes;
                        q4_hvx_gemv_t32_w4_k256_32rows_k4_v81(
                            tile, (const uint16_t *)(tile + 16u * 256u),
                            xqt, xds, j->inv_sh, u_tile[0][c], 512u);
                    }
                }
                q4_hvx_hc_mix4_tile32_batch_f32_v81(j->mixed_out + (size_t)t * 2048u + d0,
                                                    j->hn + (size_t)t * 8192u + d0,
                                                    &u_tile[0][0][0], 4u);
                t += 4u;
            } else if (rem >= 2u) {
                if (is_q8) {
                    for (uint32_t c = 0u; c < 4u; c++) {
                        const uint8_t *tile = j->up_base + (size_t)(c * 64u + ti) * tbytes;
                        q4_hvx_gemv_t32_q8_k256_32rows_k2_v81(
                            (const int8_t *)tile, (const uint16_t *)(tile + 32u * 256u),
                            xqt, xdt, j->inv_sh, u_tile[0][c], 512u);
                    }
                } else {
                    const int32_t *xst = j->xs + (size_t)t * 4u;
                    const void *const xds[2] = { xdt, xst };
                    for (uint32_t c = 0u; c < 4u; c++) {
                        const uint8_t *tile = j->up_base + (size_t)(c * 64u + ti) * tbytes;
                        q4_hvx_gemv_t32_w4_k256_32rows_k2_v81(
                            tile, (const uint16_t *)(tile + 16u * 256u),
                            xqt, xds, j->inv_sh, u_tile[0][c], 512u);
                    }
                }
                q4_hvx_hc_mix4_tile32_batch_f32_v81(j->mixed_out + (size_t)t * 2048u + d0,
                                                    j->hn + (size_t)t * 8192u + d0,
                                                    &u_tile[0][0][0], 2u);
                t += 2u;
            } else {
                const int32_t *xst = j->xs + (size_t)t * 4u;
                const void *const xds[2] = { xdt, xst };
                for (uint32_t c = 0u; c < 4u; c++) {
                    const uint8_t *tile = j->up_base + (size_t)(c * 64u + ti) * tbytes;
                    if (is_q8) {
                        q4_hvx_gemv_t32_q8_k256_32rows_v81(
                            (const int8_t *)tile, (const uint16_t *)(tile + 32u * 256u),
                            xqt, xdt, j->inv_sh, u_tile[0][c]);
                    } else {
                        q4_hvx_gemv_t32_w4_k256_32rows_v81(
                            tile, (const uint16_t *)(tile + 16u * 256u),
                            xqt, xds, j->inv_sh, u_tile[0][c]);
                    }
                }
                q4_hvx_hc_mix4_tile32_batch_f32_v81(j->mixed_out + (size_t)t * 2048u + d0,
                                                    j->hn + (size_t)t * 8192u + d0,
                                                    &u_tile[0][0][0], 1u);
                t += 1u;
            }
        }
    }
}

/* Arm 23b: 32-ch L1D-tiled HVX fused w_up [8192x256] P12 + hc_mix4 (ZERO buf_hc_u DDR!). */
typedef struct {
    const uint8_t  *vlut;
    const uint8_t  *sm_b;
    const uint8_t  *ex_b;
    const uint32_t *rp;
    const uint32_t *ec;
    const float    *ev;
    const float    *lo;
    const float    *hn;
    float          *mixed_out;
    uint32_t        batch_k;
    float           inv_sh;
} q4_hc_up_mix4_p12_job_t;

static void q4_hc_up_mix4_p12_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hc_up_mix4_p12_job_t *j = (const q4_hc_up_mix4_p12_job_t *)arg;
    const uint32_t tpw = (64u + nw - 1u) / nw;
    const uint32_t ti0 = wid * tpw;
    if (ti0 >= 64u) return;
    const uint32_t ti1 = (ti0 + tpw < 64u) ? (ti0 + tpw) : 64u;
    float u_tile[4][32] __attribute__((aligned(128)));

    for (uint32_t ti = ti0; ti < ti1; ti++) {
        const uint32_t d0 = ti << 5;
        for (uint32_t t = 0u; t < j->batch_k; t++) {
            const float *lot = j->lo + (size_t)t * 256u;
            for (uint32_t c = 0u; c < 4u; c++) {
                const uint32_t rbase = c * 2048u + d0;
                for (uint32_t r = 0u; r < 32u; r++) {
                    const uint32_t row = rbase + r;
                    float acc = q4_hvx_dot_p12_f32_v81(j->sm_b + (size_t)row * 256u,
                                                       j->ex_b + (size_t)row * 128u,
                                                       j->vlut, lot, 256u);
                    const uint32_t ks = j->rp[row];
                    const uint32_t ke = j->rp[row + 1u];
                    for (uint32_t k = ks; k < ke; k++) {
                        acc += j->ev[k] * lot[j->ec[k]];
                    }
                    u_tile[c][r] = acc * j->inv_sh;
                }
            }
            q4_hvx_hc_mix4_tile32_batch_f32_v81(j->mixed_out + (size_t)t * 2048u + d0,
                                                j->hn + (size_t)t * 8192u + d0,
                                                &u_tile[0][0], 1u);
        }
    }
}
/* Wave-9 Pillar 2 (Step 2B+2C): Single-pass 8T/6T Prefill HC Prelude!
 * Keeps each token R[t] (32 KiB) 100% hot in L1D across:
 *   1) Optional hc_write (in-place R update)
 *   2) 4-stream grouped RMSNorm -> l1_hn[8192]
 *   3) F16 w_inj dot -> inj_out[t, 0..3] (w_inj 64 KiB hot in L2!)
 *   4) Anti-aliased hn_t32 scatter (16,512 B/ti -> 0% L1D conflict misses!)
 *   5) In-L1D FWHT-64 -> 0 B buf_fwht_rot DDR bounce!
 *   6) Scaled-FP16 row slices for all 4 k0 tiles -> VTCM wgt_raw[1] + 1 MiB
 *   7) Barrier -> 8T/6T parallel act_crot packing -> VTCM wgt_raw[1] + 0! */
typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t        *ctx;
    float                  *R;
    const float            *prev_bo;
    const float            *prev_inj;
    const float            *wn;
    const uint16_t         *w_inj_f16;
    float                   w_inj_inv_sh;
    const q4_tensor_view_t *w_down;
    float                  *hn_t32;        /* ctx->buf_hn [n_m][64][4128] */
    float                  *inj_out;
    uint16_t               *tmp_a_all;     /* wgt_raw[1] + 1024 KiB */
    uint8_t                *act_crot_all;  /* wgt_raw[1] +    0 KiB */
    float                  *sx_all;        /* [4][2][32] L1D DDR */
    uint32_t                batch_k;
    uint32_t                n_m;
    float                   eps;
    int                     plus_one;
    q4_submk_barrier_t      bar;
} q4_hc_prefill_prelude_job_t;

/* Wave 2B-2 (llama.cpp#34660): Out-of-line call-free FP16 hn_t32 scatter (0 HVX spills, 0 live qf32!). */
static __attribute__((noinline)) void q4_hc_scatter_hn_t32_f16(uint16_t * restrict hn_mi_rl,
                                                               const float * restrict l1_hn) {
    const HVX_Vector v_zero_hn = Q6_V_vzero();
    const HVX_Vector v_hi_hf   = Q6_Vh_vsplat_R(0x7BFF);
    const HVX_Vector v_lo_hf   = Q6_Vh_vsplat_R((int32_t)(uint32_t)0xFBFFu);
    #pragma nounroll
    for (uint32_t ti = 0u; ti < 64u; ti++) {
        const uint32_t d0 = ti << 5;
        HVX_Vector *dst_v = (HVX_Vector *)(hn_mi_rl + (size_t)ti * 4160u);
        const HVX_Vector c0 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(l1_hn + 0u * 2048u + d0), v_zero_hn);
        const HVX_Vector c1 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(l1_hn + 1u * 2048u + d0), v_zero_hn);
        const HVX_Vector c2 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(l1_hn + 2u * 2048u + d0), v_zero_hn);
        const HVX_Vector c3 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(l1_hn + 3u * 2048u + d0), v_zero_hn);
        const HVX_Vector h01 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(c1, c0));
        const HVX_Vector h23 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(c3, c2));
        dst_v[0] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(h01, v_hi_hf), v_lo_hf);
        dst_v[1] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(h23, v_hi_hf), v_lo_hf);
    }
}

static void q4_hc_prefill_prelude_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_hc_prefill_prelude_job_t *j = (q4_hc_prefill_prelude_job_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;
    float *l1_hn = j->ctx->worker_dq + (size_t)wid * 12288u; /* 32 KiB L1D hot! */
    const uint32_t tot_m = j->n_m * 32u;
    const int do_write   = (j->prev_bo && j->prev_inj) ? 1 : 0;
    const int do_inj     = (j->inj_out && j->w_inj_f16) ? 1 : 0;
    const int do_fwht64  = (j->w_down->fwht_block_size == 64u) ? 1 : 0;
    const int do_fwhtref = (j->w_down->fwht_block_size != 0u && !do_fwht64) ? 1 : 0;

    for (uint32_t t = wid; t < tot_m; t += nw) {
        const uint32_t mi = t >> 5;
        const uint32_t rl = t & 31u;
        if (t < j->batch_k) {
            float *rt = j->R + (size_t)t * 8192u;
            if (do_write) {
                const float *ij = j->prev_inj + (size_t)t * Q4_HC_STREAMS;
                const float g0 = 2.0f * q4_sigmoid_f32(ij[0] * 0.25f);
                const float g1 = 2.0f * q4_sigmoid_f32(ij[1] * 0.25f);
                const float g2 = 2.0f * q4_sigmoid_f32(ij[2] * 0.25f);
                const float g3 = 2.0f * q4_sigmoid_f32(ij[3] * 0.25f);
                q4_hvx_hc_write4_f32_v81(rt, j->prev_bo + (size_t)t * Q4_HIDDEN_SIZE,
                                         g0, g1, g2, g3, Q4_HIDDEN_SIZE);
            }
            for (uint32_t c = 0u; c < Q4_HC_STREAMS; c++) {
                const size_t coff = (size_t)c * Q4_HIDDEN_SIZE;
                q4_rms_norm_f32(l1_hn + coff, rt + coff,
                                j->wn ? (j->wn + coff) : NULL,
                                Q4_HIDDEN_SIZE, j->eps, j->plus_one, 0);
            }
            if (do_inj) {
                float *ot = j->inj_out + (size_t)t * Q4_HC_STREAMS;
                if ((((uintptr_t)j->w_inj_f16 | (uintptr_t)l1_hn) & 127u) == 0u) {
                    float d4[4];
                    q4_hvx_dot4_f16_f32_v81(j->w_inj_f16, l1_hn, 8192u, d4);
                    for (uint32_t c = 0u; c < Q4_HC_STREAMS; c++) ot[c] = d4[c] * j->w_inj_inv_sh;
                } else {
                    for (uint32_t c = 0u; c < Q4_HC_STREAMS; c++) {
                        ot[c] = q4_hvx_dot_f16_f32_v81(j->w_inj_f16 + (size_t)c * 8192u,
                                                       l1_hn, 8192u) * j->w_inj_inv_sh;
                    }
                }
            }
            /* Wave 2B-2 (llama.cpp#34660): Scatter l1_hn -> anti-aliased FP16 hn_t32[mi][ti][rl][2 vecs]
             * (2x less DDR R/W; residual R stays strictly exact FP32; clamped [-65504, 65504]!). */
            q4_hc_scatter_hn_t32_f16(
                (uint16_t *)j->hn_t32 + (size_t)mi * 64u * 4160u + (size_t)rl * 128u, l1_hn);
            /* In-L1D FWHT-64 -> 0 B buf_fwht_rot DDR bounce! */
            if (do_fwht64) {
                q4_fwht64_apply_hvx(l1_hn, 8192u, j->w_down->flags, j->w_down->fwht_seed);
            } else if (do_fwhtref) {
                (void)q4_fwht_apply_ref(l1_hn, 8192u, j->w_down->fwht_block_size,
                                        j->w_down->flags, j->w_down->fwht_seed);
            }
            for (uint32_t k0i = 0u; k0i < 4u; k0i++) {
                uint16_t *dst = j->tmp_a_all + ((size_t)k0i * 64u + t) * 2048u;
                j->sx_all[(k0i * 2u + mi) * 32u + rl] =
                    q4_hvx_f32_row_to_f16_scaled_v81(l1_hn + (size_t)k0i * 2048u, dst, 2048u);
            }
        } else {
            memset(l1_hn, 0, 2048u * sizeof(float));
            for (uint32_t k0i = 0u; k0i < 4u; k0i++) {
                uint16_t *dst = j->tmp_a_all + ((size_t)k0i * 64u + t) * 2048u;
                (void)q4_hvx_f32_row_to_f16_scaled_v81(l1_hn, dst, 2048u);
                j->sx_all[(k0i * 2u + mi) * 32u + rl] = 0.0f;
            }
        }
    }
    if (q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;

    /* Phase B: 8T/6T parallel act_crot packing for all 4*n_m*16 row-pairs! */
    const uint32_t total_rp = 4u * j->n_m * 16u;
    const uint32_t rpw = (total_rp + nw - 1u) / nw;
    const uint32_t u0  = wid * rpw;
    const uint32_t u1  = (u0 + rpw < total_rp) ? (u0 + rpw) : total_rp;
    uint32_t u = u0;
    while (u < u1) {
        const uint32_t blk     = u >> 4;
        const uint32_t rp      = u & 15u;
        const uint32_t end_blk = (blk + 1u) << 4;
        const uint32_t cnt     = ((u1 < end_blk) ? u1 : end_blk) - u;
        const uint32_t k0i     = blk / j->n_m;
        const uint32_t mi      = blk % j->n_m;
        q4_hmx_pack_row_32xK_hf_pairs_v81(
            j->tmp_a_all + ((size_t)k0i * 64u + (size_t)mi * 32u + (size_t)(rp * 2u)) * 2048u,
            j->act_crot_all + (size_t)(k0i * 2u + mi) * 131072u + (size_t)rp * 128u,
            2048u, cnt);
        u += cnt;
    }
}
#endif

static inline int q4_is_norm_plus_one(const q4_engine_ctx_t *ctx, const q4_tensor_view_t *tv) {
    if (tv && (tv->flags & Q4_TFLAG_NORM_PLUS_ONE)) return 1;
    if (ctx && ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE)) return 1;
    return 0;
}

void q4_hc_write_read_fused_ex(q4_engine_ctx_t *ctx, float *R, uint32_t batch_k,
                               const float *prev_bo, const float *prev_inj,
                               const q4_tensor_view_t *w_norm,
                               const q4_tensor_view_t *w_down_inj,
                               const q4_tensor_view_t *w_down,
                               const q4_tensor_view_t *w_inj,
                               const q4_tensor_view_t *w_up,
                               const q4_tensor_view_t *next_w, uint32_t next_rows,
                               uint32_t flags, float *mixed_out, float *inj_out) {
    const float eps = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const int use_ref = (flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const int p1 = q4_is_norm_plus_one(ctx, w_norm);

    /* Load/alias w_norm[8192] (heap-alloc only when non-F32 to keep QuRT stack tiny!) */
    const float *wn = NULL;
    float *wn_tmp = NULL;
    if (w_norm && w_norm->data) {
        if (w_norm->qtype == Q4_QT_F32) {
            wn = (const float *)w_norm->data;
        } else {
            wn_tmp = (float *)malloc((size_t)(Q4_HC_STREAMS * Q4_HIDDEN_SIZE) * sizeof(float));
            if (wn_tmp) {
                q4_tensor_load_f32(w_norm, wn_tmp, Q4_HC_STREAMS * Q4_HIDDEN_SIZE);
                wn = wn_tmp;
            }
        }
    }

    float *hn = ctx->buf_hn;
#ifdef __hexagon__
    const int inj_fast_ok = (!inj_out || !w_inj || !w_inj->data ||
                             (w_inj->qtype == Q4_QT_F16 && w_inj->fwht_block_size == 0u &&
                              ((uintptr_t)w_inj->data & 127u) == 0u));

    /* Wave-9 Pillar 2 + Arm 28a (B1) + Wave 2B-2: Prefill Fused Single-Pass Prelude + Scaled-FP16 Deep-HMX
     * across 1..2 64-tok halves (K <= 128) with FP16 anti-aliased hn_t32 (2,080 f32 = 4,160 u16/tile -> -50% hn DDR!). */
    const size_t   hn_half_el = 2u * 64u * 2080u;
    const uint32_t n_halves   = (batch_k + 63u) >> 6;
    float *hn_all = (n_halves <= 1u)
                  ? hn
                  : ((ctx->buf_qkvz && ctx->buf_qkvz_pool_elems >= (size_t)n_halves * hn_half_el)
                     ? ctx->buf_qkvz : NULL);
    if (!use_ref && !ctx->dma_busy_moe && (flags & Q4_STEP_FLAG_USE_HMX) &&
        batch_k >= 16u && batch_k <= Q4_MAX_BATCH_K && batch_k <= ctx->act_q8_cap_k &&
        hn_all != NULL &&
        q4_session_hmx_available(ctx->sess) &&
        w_down && w_down->data && w_up && w_up->data &&
        (w_down->qtype == Q4_QT_HVX_Q8_G64 || w_down->qtype == Q4_QT_HVX_W4_G64) &&
        w_down->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_down->k_cols == 8192u && w_down->n_rows == 256u && w_down->scale_exp_bias >= 0 &&
        (w_up->qtype == Q4_QT_HVX_Q8_G64 || w_up->qtype == Q4_QT_HVX_W4_G64) &&
        w_up->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_up->k_cols == 256u && w_up->n_rows == 8192u && w_up->scale_exp_bias >= 0 &&
        inj_fast_ok && ctx->worker_dq && ctx->act_q8_buf &&
        (((uintptr_t)w_down->data | (uintptr_t)w_up->data | (uintptr_t)R |
          (uintptr_t)hn_all | (uintptr_t)mixed_out) & 127u) == 0u &&
        (!prev_bo || (((uintptr_t)prev_bo & 127u) == 0u))) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        const size_t down_b   = 8u * q4_tile32_bytes(w_down->qtype, 8192u); /* 2,112 KiB Q8 or 1,088 KiB W4 */
        if (vtcm && vtcm->hmx_a2.ready && vtcm->hmx_bias_id &&
            vtcm->hmx_a2.wgt_raw[0] && vtcm->hmx_a2.wgt_raw[1] &&
            down_b <= (size_t)vtcm->hmx_a2.wgt_raw_bytes) {
            int down_in_vtcm = 0;
            /* Wave 3C-2 (D2): Consume pre-kicked w_down directly when moe.expert_buf[0] == hmx_a2.wgt_raw[0]! */
            if (ctx->vtcm_preload.inflight &&
                ctx->vtcm_preload.src_ptr == (const void *)w_down->data &&
                ctx->vtcm_preload.src_va64 == 0ULL &&
                ctx->vtcm_preload.vslot_idx == 0u &&
                ctx->vtcm_preload.bytes >= (uint32_t)down_b &&
                vtcm->moe.expert_buf[0] == vtcm->hmx_a2.wgt_raw[0]) {
                ctx->vtcm_preload.inflight = 0u;
                down_in_vtcm = 1;
            } else {
                q4_vtcm_preload_drain(ctx);
                if (dma && dma->udma_enabled &&
                    ((uintptr_t)w_down->data < (uintptr_t)vtcm->base ||
                     (uintptr_t)w_down->data >= (uintptr_t)(vtcm->base + vtcm->usable_size))) {
                    if (q4_dma_copy_async_1d(dma, 0u, vtcm->hmx_a2.wgt_raw[0],
                                             w_down->data, (uint32_t)down_b, 1) == Q4_OK) {
                        down_in_vtcm = 1;
                    }
                }
            }
            float *sx_all = (float *)((uint8_t *)ctx->act_q8_buf + 65536u);
            int ok_dn = 1;
            uint32_t r_written_k = 0u;
            for (uint32_t m0 = 0u; m0 < batch_k && ok_dn; m0 += 64u) {
                const uint32_t cur_k = (batch_k - m0 > 64u) ? 64u : (batch_k - m0);
                q4_hc_prefill_prelude_job_t pj;
                pj.ctx          = ctx;
                pj.R            = R + (size_t)m0 * 8192u;
                pj.prev_bo      = prev_bo  ? (prev_bo  + (size_t)m0 * Q4_HIDDEN_SIZE) : NULL;
                pj.prev_inj     = prev_inj ? (prev_inj + (size_t)m0 * Q4_HC_STREAMS)  : NULL;
                pj.wn           = wn;
                pj.w_inj_f16    = (inj_out && w_inj && w_inj->data) ? (const uint16_t *)w_inj->data : NULL;
                pj.w_inj_inv_sh = (inj_out && w_inj && w_inj->data) ? q4_hc_exp2_neg(w_inj->scale_exp_bias) : 1.0f;
                pj.w_down       = w_down;
                pj.hn_t32       = hn_all + (size_t)(m0 >> 6) * hn_half_el;
                pj.inj_out      = inj_out  ? (inj_out  + (size_t)m0 * Q4_HC_STREAMS)  : NULL;
                pj.act_crot_all = vtcm->hmx_a2.wgt_raw[1];
                pj.tmp_a_all    = (uint16_t *)(vtcm->hmx_a2.wgt_raw[1] + 1024u * 1024u);
                pj.sx_all       = sx_all;
                pj.batch_k      = cur_k;
                pj.n_m          = (cur_k > 32u) ? 2u : 1u;
                pj.eps          = eps;
                pj.plus_one     = p1;
                q4_submk_barrier_init(&pj.bar);
                q4_pool_dispatch(ctx->sess, q4_hc_prefill_prelude_worker, &pj);
                r_written_k = m0 + cur_k;
                if (m0 == 0u && down_in_vtcm) (void)q4_dma_wait_all(dma);

                ok_dn = q4_linear_hc_down_hmx_hf_q8(ctx, w_down, pj.act_crot_all, sx_all,
                                                    NULL, down_in_vtcm, cur_k, flags,
                                                    ctx->buf_hc_lo + (size_t)m0 * Q4_HC_LOWRANK);
            }
            if (ok_dn) {
                int ok_up = 1;
                int up_in_vtcm = 0;
                for (uint32_t m0 = 0u; m0 < batch_k && ok_up; m0 += 64u) {
                    const uint32_t cur_k = (batch_k - m0 > 64u) ? 64u : (batch_k - m0);
                    ok_up = q4_linear_hc_up_mix4_hmx_hf_q8(
                        ctx, w_up, ctx->buf_hc_lo + (size_t)m0 * Q4_HC_LOWRANK, 1,
                        hn_all + (size_t)(m0 >> 6) * hn_half_el, 2, &up_in_vtcm,
                        cur_k, flags, mixed_out + (size_t)m0 * Q4_HIDDEN_SIZE);
                }
                if (ok_up) {
                    free(wn_tmp);
                    return;
                }
            }
            /* Rare HMX lock failure after R[0..r_written_k) updated -> finish remaining R write! */
            if (prev_bo && prev_inj && r_written_k < batch_k) {
                q4_hc_write_ctx(ctx, R + (size_t)r_written_k * 8192u,
                                prev_bo + (size_t)r_written_k * Q4_HIDDEN_SIZE,
                                prev_inj + (size_t)r_written_k * Q4_HC_STREAMS,
                                batch_k - r_written_k, use_ref);
            }
            prev_bo  = NULL;
            prev_inj = NULL;
        }
    }

    /* Arm 21a (§2) + Wave-9 Decode Phase-0 hc_write fusion + SM8750 P1-7 nw==6 overlap! */
    const int fwht_d_ok = (w_down && (w_down->fwht_block_size == 0u ||
                           (w_down->fwht_block_size == 64u && ctx->buf_fwht_rot &&
                            (size_t)batch_k * 8192u <= ctx->buf_fwht_cap_elems)));
    const int fwht_u_ok = (w_up && (w_up->fwht_block_size == 0u ||
                           (w_up->fwht_block_size == 64u && ctx->buf_fwht_rot &&
                            (size_t)batch_k * 256u <= ctx->buf_fwht_cap_elems)));
    if (!use_ref && !ctx->dma_busy_moe && batch_k < 16u &&
        batch_k <= ctx->act_q8_cap_k && ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf &&
        w_down && w_down->data && w_up && w_up->data &&
        w_down->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_up->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_down->k_cols == 8192u && w_up->k_cols == 256u &&
        w_down->scale_exp_bias >= 0 && w_up->scale_exp_bias >= 0 &&
        fwht_d_ok && fwht_u_ok && inj_fast_ok &&
        ((uintptr_t)w_down->data & 127u) == 0u && ((uintptr_t)w_up->data & 127u) == 0u &&
        ((uintptr_t)hn & 127u) == 0u && ((uintptr_t)ctx->buf_hc_u & 127u) == 0u &&
        ((uintptr_t)mixed_out & 127u) == 0u &&
        (!prev_bo || ((((uintptr_t)R | (uintptr_t)prev_bo) & 127u) == 0u))) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        const size_t down_b = ((Q4_HC_LOWRANK + 31u) >> 5) * q4_tile32_bytes(w_down->qtype, 8192u);
        const size_t up_b   = ((8192u + 31u) >> 5) * q4_tile32_bytes(w_up->qtype, 256u);
        if (vtcm && dma && dma->udma_enabled &&
            vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1] &&
            down_b > 0u && down_b <= (size_t)vtcm->moe.expert_buf_bytes &&
            up_b   > 0u && up_b   <= (size_t)vtcm->moe.expert_buf_bytes) {
            int down_kicked = 0;
            if (ctx->vtcm_preload.inflight &&
                ctx->vtcm_preload.src_ptr == (const void *)w_down->data &&
                ctx->vtcm_preload.vslot_idx == 0u &&
                ctx->vtcm_preload.bytes == (uint32_t)down_b) {
                ctx->vtcm_preload.inflight = 0u;
                ctx->vtcm_preload.src_ptr  = NULL;
                ctx->vtcm_preload.bytes    = 0u;
                down_kicked = 1;
            } else {
                q4_vtcm_preload_drain(ctx);
                if (q4_dma_copy_async_1d(dma, 0u, vtcm->moe.expert_buf[0],
                                         w_down->data, (uint32_t)down_b, 1) == Q4_OK) {
                    down_kicked = 1;
                }
            }
            if (down_kicked) {
                uint32_t next_b = (next_w && next_rows > 0u)
                                ? q4_udma_first_chunk_bytes(ctx, next_w, next_rows, batch_k, flags)
                                : 0u;
                /* #1037: Allow 2.11 MiB HC_FFN_DOWN preload behind HC_ATTN w_up for D0.5 (-34 us/trigger!). */
                if (next_b == 0u && next_w && next_w->data &&
                    next_rows == Q4_HC_LOWRANK && next_w->k_cols == 8192u &&
                    next_w->layout_mode == Q4_LAYOUT_HVX_TILE32 && next_w->scale_exp_bias >= 0 &&
                    ((uintptr_t)next_w->data & 127u) == 0u &&
                    ((uintptr_t)next_w->data < (uintptr_t)vtcm->base ||
                     (uintptr_t)next_w->data >= (uintptr_t)(vtcm->base + vtcm->usable_size))) {
                    const size_t nb = ((Q4_HC_LOWRANK + 31u) >> 5) * q4_tile32_bytes(next_w->qtype, 8192u);
                    if (nb > 0u && nb <= (size_t)vtcm->moe.expert_buf_bytes) next_b = (uint32_t)nb;
                }
                q4_hc_read_pipe_t p;
                p.ctx         = ctx;
                p.dma         = dma;
                p.vslot[0]    = vtcm->moe.expert_buf[0];
                p.vslot[1]    = vtcm->moe.expert_buf[1];
                p.R_rw        = R;
                p.prev_bo     = prev_bo;
                p.prev_inj    = prev_inj;
                p.R           = R;
                p.wn          = wn;
                p.hn          = hn;
                p.lo          = ctx->buf_hc_lo;
                p.u           = ctx->buf_hc_u;
                p.mixed_out   = mixed_out;
                p.inj_out     = inj_out;
                p.w_down      = w_down;
                p.w_inj       = w_inj;
                p.w_up        = w_up;
                p.next_w      = (next_b > 0u) ? next_w : NULL;
                p.up_bytes    = (uint32_t)up_b;
                p.next_bytes  = next_b;
                p.batch_k     = batch_k;
                p.flags       = flags;
                p.eps         = eps;
                p.plus_one    = p1;
                p.up_kicked   = 0;
                p.next_kicked = 0;
                q4_submk_barrier_init(&p.bar);
                q4_pool_dispatch(ctx->sess, q4_hc_read_pipe_worker, &p);
                if (p.next_kicked && p.next_w) {
                    ctx->vtcm_preload.src_ptr   = (const void *)p.next_w->data;
                    ctx->vtcm_preload.src_va64  = 0ULL;
                    ctx->vtcm_preload.vslot_idx = 0u;
                    ctx->vtcm_preload.bytes     = p.next_bytes;
                    ctx->vtcm_preload.inflight  = 1u;
                }
                free(wn_tmp);
                return;
            }
        }
    }
    /* Arm 28a (B3): buf_hn is capped at buf_hn_cap_k (<= 64 tok) -> chunk fallback safely! */
    const uint32_t hn_cap = ctx->buf_hn_cap_k ? ctx->buf_hn_cap_k : 64u;
    if (batch_k > hn_cap) {
        free(wn_tmp);
        for (uint32_t m0 = 0u; m0 < batch_k; m0 += hn_cap) {
            const uint32_t cur_k = (batch_k - m0 > hn_cap) ? hn_cap : (batch_k - m0);
            q4_hc_write_read_fused_ex(
                ctx, R + (size_t)m0 * 8192u, cur_k,
                prev_bo  ? (prev_bo  + (size_t)m0 * Q4_HIDDEN_SIZE) : NULL,
                prev_inj ? (prev_inj + (size_t)m0 * Q4_HC_STREAMS)  : NULL,
                w_norm, w_down_inj, w_down, w_inj, w_up,
                (m0 + cur_k >= batch_k) ? next_w : NULL,
                (m0 + cur_k >= batch_k) ? next_rows : 0u,
                flags, mixed_out + (size_t)m0 * Q4_HIDDEN_SIZE,
                inj_out ? (inj_out + (size_t)m0 * Q4_HC_STREAMS) : NULL);
        }
        return;
    }
    q4_vtcm_preload_drain(ctx);
    if (prev_bo && prev_inj) {
        q4_hc_write_ctx(ctx, R, prev_bo, prev_inj, batch_k, use_ref);
    }
    if (!use_ref && q4_session_n_workers(ctx->sess) > 1u) {
        q4_hc_norm_job_t nj;
        nj.hn       = hn;
        nj.R        = R;
        nj.wn       = wn;
        nj.batch_k  = batch_k;
        nj.eps      = eps;
        nj.plus_one = p1;
        nj.use_ref  = use_ref;
        q4_pool_dispatch(ctx->sess, q4_hc_norm_worker, &nj);
    } else
#else
    (void)next_w; (void)next_rows;
    const uint32_t hn_cap = ctx->buf_hn_cap_k ? ctx->buf_hn_cap_k : 64u;
    if (batch_k > hn_cap) {
        free(wn_tmp);
        for (uint32_t m0 = 0u; m0 < batch_k; m0 += hn_cap) {
            const uint32_t cur_k = (batch_k - m0 > hn_cap) ? hn_cap : (batch_k - m0);
            q4_hc_write_read_fused_ex(
                ctx, R + (size_t)m0 * 8192u, cur_k,
                prev_bo  ? (prev_bo  + (size_t)m0 * Q4_HIDDEN_SIZE) : NULL,
                prev_inj ? (prev_inj + (size_t)m0 * Q4_HC_STREAMS)  : NULL,
                w_norm, w_down_inj, w_down, w_inj, w_up,
                NULL, 0u, flags, mixed_out + (size_t)m0 * Q4_HIDDEN_SIZE,
                inj_out ? (inj_out + (size_t)m0 * Q4_HC_STREAMS) : NULL);
        }
        return;
    }
    q4_vtcm_preload_drain(ctx);
    if (prev_bo && prev_inj) {
        q4_hc_write_ctx(ctx, R, prev_bo, prev_inj, batch_k, use_ref);
    }
#endif
    {
        for (uint32_t t = 0u; t < batch_k; t++) {
            q4_grouped_rms_norm_f32(hn + (size_t)t * 8192u,
                                    R  + (size_t)t * 8192u,
                                    wn, Q4_HC_STREAMS, Q4_HIDDEN_SIZE, eps, p1, use_ref);
        }
    }
    free(wn_tmp);

    /* Down (+ optional inject) projection */
    float *lo = ctx->buf_hc_lo; /* [batch_k, 260] (tightly packed [batch_k, 256] after silu) */
    if (w_down && w_down->data) {
#ifdef __hexagon__
        if (!q4_linear_hc_down_hmx_hf_q8(ctx, w_down, NULL, NULL, hn, 0, batch_k, flags, lo))
#endif
        {
            q4_linear_f32(ctx, w_down, hn, batch_k, 0u, Q4_HC_LOWRANK, flags, lo, Q4_HC_LOWRANK);
        }
        if (inj_out && w_inj && w_inj->data) {
#ifdef __hexagon__
            if (!use_ref && batch_k >= 8u && w_inj->qtype == Q4_QT_F16 &&
                w_inj->fwht_block_size == 0u && w_inj->k_cols == 8192u &&
                ((uintptr_t)w_inj->data & 127u) == 0u && ((uintptr_t)hn & 127u) == 0u &&
                q4_session_n_workers(ctx->sess) > 1u) {
                q4_hc_inj_f16_job_t ij;
                ij.w_f16   = (const uint16_t *)w_inj->data;
                ij.hn      = hn;
                ij.inj_out = inj_out;
                ij.batch_k = batch_k;
                ij.inv_sh  = q4_hc_exp2_neg(w_inj->scale_exp_bias);
                q4_pool_dispatch(ctx->sess, q4_hc_inj_f16_worker, &ij);
            } else
#endif
            {
                q4_linear_f32(ctx, w_inj, hn, batch_k, 0u, Q4_HC_STREAMS, flags, inj_out, Q4_HC_STREAMS);
            }
        }
    } else if (w_down_inj && w_down_inj->data) {
        uint32_t nrows = (inj_out && w_down_inj->n_rows >= Q4_HC_LOWRANK + Q4_HC_STREAMS)
                       ? (Q4_HC_LOWRANK + Q4_HC_STREAMS) : Q4_HC_LOWRANK;
        q4_linear_f32(ctx, w_down_inj, hn, batch_k, 0u, nrows, flags, lo, nrows);
        if (inj_out && nrows == Q4_HC_LOWRANK + Q4_HC_STREAMS) {
            for (uint32_t t = 0u; t < batch_k; t++) {
                const float *src = lo + (size_t)t * nrows;
                memcpy(inj_out + (size_t)t * Q4_HC_STREAMS, src + Q4_HC_LOWRANK,
                       Q4_HC_STREAMS * sizeof(float));
            }
            /* Compact lo from stride 260 -> stride 256 in-place (t=0..batch_k-1 safe forward) */
            for (uint32_t t = 0u; t < batch_k; t++) {
                memmove(lo + (size_t)t * Q4_HC_LOWRANK, lo + (size_t)t * nrows,
                        Q4_HC_LOWRANK * sizeof(float));
            }
        }
    }

#ifdef __hexagon__
    /* Wave-9: Try fused 8T lo silu + scaled-FP16 HMX w_up + hc_mix4 before scalar/1T lo silu! */
    if (!use_ref && w_up && w_up->data) {
        if (q4_linear_hc_up_mix4_hmx_hf_q8(ctx, w_up, lo, 1, hn, 0, NULL, batch_k, flags, mixed_out)) {
            return;
        }
    }
#endif

    /* lo[r] = silu(t_lo[r] * 0.25f) */
    const uint32_t n_lo = batch_k * Q4_HC_LOWRANK;
#ifdef __hexagon__
    if (!use_ref && (n_lo & 31u) == 0u && ((uintptr_t)lo & 127u) == 0u) {
        q4_hvx_vec_scale_f32_v81(lo, 0.25f, n_lo);
        q4_hvx_silu_f32_v81(lo, lo, n_lo);
    } else
#endif
    for (uint32_t i = 0u; i < n_lo; i++) {
        lo[i] = q4_silu_f32(lo[i] * 0.25f);
    }

    /* Arm 23a: 32-ch VTCM-tiled fused w_up + hc_mix4 collapse (ZERO buf_hc_u DDR round-trip!).
     * 1) Try HMX Mode A2 stream-paired 32-ch collapse (27 TFLOPS + 0 buf_hc_u DDR!).
     * 2) Else try HVX 32-ch VTCM-tiled (uDMA srcbypass=1, 0 l2fetch, 0 buf_hc_u DDR!). */
#ifdef __hexagon__
    if (!use_ref && w_up && w_up->data) {
        if (q4_linear_hc_up_mix4_hmx_i8(ctx, w_up, lo, hn, batch_k, flags, mixed_out)) {
            return;
        }
        if (w_up->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
            (w_up->qtype == Q4_QT_HVX_Q8_G64 || w_up->qtype == Q4_QT_HVX_W4_G64) &&
            w_up->k_cols == 256u && w_up->n_rows == 8192u && w_up->scale_exp_bias >= 0 &&
            batch_k <= ctx->act_q8_cap_k && ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf &&
            ((uintptr_t)w_up->data & 127u) == 0u && ((uintptr_t)hn & 127u) == 0u &&
            ((uintptr_t)mixed_out & 127u) == 0u) {
            const int8_t  *xq_u = NULL;
            const float   *xd_u = NULL;
            const int32_t *xs_u = NULL;
            const uint8_t *up_src = w_up->data;
            q4_vtcm_arena_t *vtcm_u = q4_session_vtcm(ctx->sess);
            q4_dma_ctx_t    *dma_u  = q4_session_dma(ctx->sess);
            const size_t up_b = 256u * q4_tile32_bytes(w_up->qtype, 256u);
            int up_dma_ok = 0;
            if (!ctx->dma_busy_moe && vtcm_u && dma_u && dma_u->udma_enabled &&
                vtcm_u->moe.expert_buf[0] && up_b > 0u && up_b <= (size_t)vtcm_u->moe.expert_buf_bytes) {
                if (q4_dma_copy_async_1d(dma_u, 0u, vtcm_u->moe.expert_buf[0],
                                         w_up->data, (uint32_t)up_b, 1) == Q4_OK) {
                    up_dma_ok = 1;
                }
            }
            q4_prepare_act_t32_g64(ctx, w_up, lo, batch_k, flags, &xq_u, &xd_u, &xs_u, 0);
            if (up_dma_ok) {
                (void)q4_dma_wait_all(dma_u);
                up_src = vtcm_u->moe.expert_buf[0];
            }
            if (xq_u && xd_u && xs_u) {
                q4_hc_up_mix4_hvx_job_t uj;
                uj.up_base   = up_src;
                uj.xq        = xq_u;
                uj.xd        = xd_u;
                uj.xs        = xs_u;
                uj.hn        = hn;
                uj.mixed_out = mixed_out;
                uj.batch_k   = batch_k;
                uj.qtype     = w_up->qtype;
                uj.inv_sh    = q4_hc_exp2_neg(w_up->scale_exp_bias);
                q4_pool_dispatch(ctx->sess, q4_hc_up_mix4_hvx_worker, &uj);
                return;
            }
        }
        if (batch_k < 16u &&
            w_up->qtype == Q4_QT_HVX_P12_BF16 && w_up->layout_mode == Q4_LAYOUT_HVX_P12 &&
            w_up->k_cols == 256u && w_up->n_rows == 8192u &&
            ((uintptr_t)w_up->data & 127u) == 0u && ((uintptr_t)lo & 127u) == 0u &&
            ((uintptr_t)hn & 127u) == 0u && ((uintptr_t)mixed_out & 127u) == 0u) {
            q4_p12_mat_hdr_t ph;
            memcpy(&ph, w_up->data, sizeof(ph));
            if (ph.magic == Q4_P12_MAT_MAGIC && (ph.flags & Q4_P12_FLAG_EX_SPLIT256)) {
                q4_hc_up_mix4_p12_job_t pj;
                pj.vlut      = w_up->data + 128u;
                pj.sm_b      = w_up->data + ph.sm_off;
                pj.ex_b      = w_up->data + ph.ex_off;
                pj.rp        = (const uint32_t *)(w_up->data + ph.rowptr_off);
                pj.ec        = (const uint32_t *)(w_up->data + ph.ecol_off);
                pj.ev        = (const float    *)(w_up->data + ph.ev_off);
                pj.lo        = lo;
                pj.hn        = hn;
                pj.mixed_out = mixed_out;
                pj.batch_k   = batch_k;
                pj.inv_sh    = q4_hc_exp2_neg(w_up->scale_exp_bias);
                q4_pool_dispatch(ctx->sess, q4_hc_up_mix4_p12_worker, &pj);
                return;
            }
        }
    }
#endif

    /* Up projection + hc_mix4 fallback: chunked by buf_hc_u_cap_k (<= 16 tok, 512 KiB capped!). */
    const uint32_t u_cap = ctx->buf_hc_u_cap_k ? ctx->buf_hc_u_cap_k : 16u;
    float *u = ctx->buf_hc_u;
    for (uint32_t t0 = 0u; t0 < batch_k; t0 += u_cap) {
        const uint32_t step_u = (batch_k - t0 > u_cap) ? u_cap : (batch_k - t0);
        q4_linear_f32(ctx, w_up, lo + (size_t)t0 * Q4_HC_LOWRANK, step_u,
                      0u, Q4_HC_STREAMS * Q4_HIDDEN_SIZE,
                      flags, u, Q4_HC_STREAMS * Q4_HIDDEN_SIZE);

        /* mixed[d] = 0.25f * sum_{c=0..3} sigmoid(u[c, d]) * hn[c, d] */
        const float *hn_s = hn + (size_t)t0 * 8192u;
        float       *mo_s = mixed_out + (size_t)t0 * Q4_HIDDEN_SIZE;
#ifdef __hexagon__
        if (!use_ref &&
            ((uintptr_t)hn_s & 127u) == 0u &&
            ((uintptr_t)u & 127u) == 0u &&
            ((uintptr_t)mo_s & 127u) == 0u) {
            q4_hc_mix_job_t mj;
            mj.hn        = hn_s;
            mj.u         = u;
            mj.mixed_out = mo_s;
            mj.batch_k   = step_u;
            q4_pool_dispatch(ctx->sess, q4_hc_mix_worker, &mj);
        } else
#endif
        {
            for (uint32_t t = 0u; t < step_u; t++) {
                const float *ht = hn_s + (size_t)t * 8192u;
                const float *ut = u    + (size_t)t * 8192u;
                float *mt = mo_s + (size_t)t * Q4_HIDDEN_SIZE;
                for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; d++) {
                    float s0 = q4_sigmoid_f32(ut[0u * 2048u + d]) * ht[0u * 2048u + d];
                    float s1 = q4_sigmoid_f32(ut[1u * 2048u + d]) * ht[1u * 2048u + d];
                    float s2 = q4_sigmoid_f32(ut[2u * 2048u + d]) * ht[2u * 2048u + d];
                    float s3 = q4_sigmoid_f32(ut[3u * 2048u + d]) * ht[3u * 2048u + d];
                    mt[d] = 0.25f * ((s0 + s1) + (s2 + s3));
                }
            }
        }
    }
}

void q4_hc_read_ex(q4_engine_ctx_t *ctx, const float *R, uint32_t batch_k,
                   const q4_tensor_view_t *w_norm,
                   const q4_tensor_view_t *w_down_inj,
                   const q4_tensor_view_t *w_down,
                   const q4_tensor_view_t *w_inj,
                   const q4_tensor_view_t *w_up,
                   const q4_tensor_view_t *next_w, uint32_t next_rows,
                   uint32_t flags, float *mixed_out, float *inj_out) {
    q4_hc_write_read_fused_ex(ctx, (float *)(uintptr_t)R, batch_k, NULL, NULL,
                              w_norm, w_down_inj, w_down, w_inj, w_up,
                              next_w, next_rows, flags, mixed_out, inj_out);
}

void q4_hc_read(q4_engine_ctx_t *ctx, const float *R, uint32_t batch_k,
                const q4_tensor_view_t *w_norm,
                const q4_tensor_view_t *w_down_inj,
                const q4_tensor_view_t *w_down,
                const q4_tensor_view_t *w_inj,
                const q4_tensor_view_t *w_up,
                uint32_t flags, float *mixed_out, float *inj_out) {
    q4_hc_read_ex(ctx, R, batch_k, w_norm, w_down_inj, w_down, w_inj, w_up,
                  NULL, 0u, flags, mixed_out, inj_out);
}

void q4_hc_write(float *R, const float *block_out, const float *inj, uint32_t batch_k,
                 int use_ref) {
    (void)use_ref;
    for (uint32_t t = 0u; t < batch_k; t++) {
        const float *bo = block_out + (size_t)t * Q4_HIDDEN_SIZE;
        const float *ij = inj + (size_t)t * Q4_HC_STREAMS;
        float *rt = R + (size_t)t * 8192u;
#ifdef __hexagon__
        if (!use_ref && (((uintptr_t)rt | (uintptr_t)bo) & 127u) == 0u) {
            float g0 = 2.0f * q4_sigmoid_f32(ij[0] * 0.25f);
            float g1 = 2.0f * q4_sigmoid_f32(ij[1] * 0.25f);
            float g2 = 2.0f * q4_sigmoid_f32(ij[2] * 0.25f);
            float g3 = 2.0f * q4_sigmoid_f32(ij[3] * 0.25f);
            q4_hvx_hc_write4_f32_v81(rt, bo, g0, g1, g2, g3, Q4_HIDDEN_SIZE);
            continue;
        }
#endif
        for (uint32_t c = 0u; c < Q4_HC_STREAMS; c++) {
            float g = 2.0f * q4_sigmoid_f32(ij[c] * 0.25f);
            float *rc = rt + (size_t)c * Q4_HIDDEN_SIZE;
            for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; d++) {
                rc[d] += bo[d] * g;
            }
        }
    }
}

/* Wave-8 P0-2: 8T parallel Hyper-Connections residual writeback (token-parallel for
 * batch_k >= nw; channel-sliced across all nw workers via strided HVX write4 for K < nw). */
typedef struct {
    float       *R;
    const float *block_out;
    const float *inj;
    uint32_t     batch_k;
    int          use_ref;
} q4_hc_write_job_t;

static void q4_hc_write_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hc_write_job_t *j = (const q4_hc_write_job_t *)arg;
    const uint32_t K = j->batch_k;
    if (K >= nw) {
        for (uint32_t t = wid; t < K; t += nw) {
            const float *bo = j->block_out + (size_t)t * Q4_HIDDEN_SIZE;
            const float *ij = j->inj + (size_t)t * Q4_HC_STREAMS;
            float *rt = j->R + (size_t)t * 8192u;
            const float g0 = 2.0f * q4_sigmoid_f32(ij[0] * 0.25f);
            const float g1 = 2.0f * q4_sigmoid_f32(ij[1] * 0.25f);
            const float g2 = 2.0f * q4_sigmoid_f32(ij[2] * 0.25f);
            const float g3 = 2.0f * q4_sigmoid_f32(ij[3] * 0.25f);
#ifdef __hexagon__
            if (!j->use_ref && (((uintptr_t)rt | (uintptr_t)bo) & 127u) == 0u) {
                q4_hvx_hc_write4_f32_v81(rt, bo, g0, g1, g2, g3, Q4_HIDDEN_SIZE);
                continue;
            }
#endif
            const float gs[4] = { g0, g1, g2, g3 };
            for (uint32_t c = 0u; c < Q4_HC_STREAMS; c++) {
                float *rc = rt + (size_t)c * Q4_HIDDEN_SIZE;
                const float g = gs[c];
                for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; d++) rc[d] += bo[d] * g;
            }
        }
        return;
    }
    const uint32_t nvec = Q4_HIDDEN_SIZE >> 5; /* 64 HVX vectors */
    const uint32_t vpw  = (nvec + nw - 1u) / nw;
    const uint32_t v0   = wid * vpw;
    if (v0 >= nvec) return;
    const uint32_t v1  = (v0 + vpw < nvec) ? (v0 + vpw) : nvec;
    const uint32_t d0  = v0 << 5;
    const uint32_t cnt = (v1 - v0) << 5;
    for (uint32_t t = 0u; t < K; t++) {
        const float *bo = j->block_out + (size_t)t * Q4_HIDDEN_SIZE;
        const float *ij = j->inj + (size_t)t * Q4_HC_STREAMS;
        float *rt = j->R + (size_t)t * 8192u;
        const float g0 = 2.0f * q4_sigmoid_f32(ij[0] * 0.25f);
        const float g1 = 2.0f * q4_sigmoid_f32(ij[1] * 0.25f);
        const float g2 = 2.0f * q4_sigmoid_f32(ij[2] * 0.25f);
        const float g3 = 2.0f * q4_sigmoid_f32(ij[3] * 0.25f);
#ifdef __hexagon__
        if (!j->use_ref && (((uintptr_t)(rt + d0) | (uintptr_t)(bo + d0)) & 127u) == 0u) {
            q4_hvx_hc_write4_strided_f32_v81(rt + d0, bo + d0, g0, g1, g2, g3,
                                             cnt, Q4_HIDDEN_SIZE * (uint32_t)sizeof(float));
            continue;
        }
#endif
        const float gs[4] = { g0, g1, g2, g3 };
        for (uint32_t c = 0u; c < Q4_HC_STREAMS; c++) {
            float *rc = rt + (size_t)c * Q4_HIDDEN_SIZE;
            const float g = gs[c];
            for (uint32_t d = d0; d < d0 + cnt; d++) rc[d] += bo[d] * g;
        }
    }
}

void q4_hc_write_ctx(q4_engine_ctx_t *ctx, float *R, const float *block_out,
                     const float *inj, uint32_t batch_k, int use_ref) {
    if (!ctx || !ctx->sess || batch_k == 0u || use_ref ||
        q4_session_n_workers(ctx->sess) <= 1u) {
        q4_hc_write(R, block_out, inj, batch_k, use_ref);
        return;
    }
    q4_hc_write_job_t wj;
    wj.R         = R;
    wj.block_out = block_out;
    wj.inj       = inj;
    wj.batch_k   = batch_k;
    wj.use_ref   = use_ref;
    q4_pool_dispatch(ctx->sess, q4_hc_write_worker, &wj);
}

/* Wave-13B (Arm 31b): 8T/6T parallel Hyper-Connections residual writeback with
 * precomputed post-sigmoid gains g_pre[t, 4] = 2 * sigmoid(inj * 0.25). */
typedef struct {
    float       *R;
    const float *block_out;
    const float *block_out2; /* Optional second residual (y_gpu in OP=18; NULL for Solo-NPU) */
    const float *g_pre;
    uint32_t     batch_k;
    int          use_ref;
} q4_hc_write_pre_job_t;

static void q4_hc_write_pre_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hc_write_pre_job_t *j = (const q4_hc_write_pre_job_t *)arg;
    const uint32_t K = j->batch_k;
    if (K >= nw) {
        for (uint32_t t = wid; t < K; t += nw) {
            const float *bo  = j->block_out + (size_t)t * Q4_HIDDEN_SIZE;
            const float *bo2 = j->block_out2 ? (j->block_out2 + (size_t)t * Q4_HIDDEN_SIZE) : NULL;
            const float *gp  = j->g_pre + (size_t)t * Q4_HC_STREAMS;
            float *rt = j->R + (size_t)t * 8192u;
            const float g0 = gp[0], g1 = gp[1], g2 = gp[2], g3 = gp[3];
            if (!bo2) {
#ifdef __hexagon__
                if (!j->use_ref && (((uintptr_t)rt | (uintptr_t)bo) & 127u) == 0u) {
                    q4_hvx_hc_write4_f32_v81(rt, bo, g0, g1, g2, g3, Q4_HIDDEN_SIZE);
                    continue;
                }
#endif
                const float gs[4] = { g0, g1, g2, g3 };
                for (uint32_t c = 0u; c < Q4_HC_STREAMS; ++c) {
                    float *rc = rt + (size_t)c * Q4_HIDDEN_SIZE;
                    const float g = gs[c];
                    for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; ++d) rc[d] += bo[d] * g;
                }
            } else {
#ifdef __hexagon__
                if (!j->use_ref && (((uintptr_t)rt | (uintptr_t)bo | (uintptr_t)bo2) & 127u) == 0u) {
                    q4_hvx_hc_write4_add2_f32_v81(rt, bo, bo2, g0, g1, g2, g3, Q4_HIDDEN_SIZE);
                    continue;
                }
#endif
                const float gs[4] = { g0, g1, g2, g3 };
                for (uint32_t c = 0u; c < Q4_HC_STREAMS; ++c) {
                    float *rc = rt + (size_t)c * Q4_HIDDEN_SIZE;
                    const float g = gs[c];
                    for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; ++d) {
                        const float v = bo[d] + bo2[d];
                        rc[d] += v * g;
                    }
                }
            }
        }
        return;
    }
    const uint32_t nvec = Q4_HIDDEN_SIZE >> 5; /* 64 HVX vectors */
    const uint32_t vpw  = (nvec + nw - 1u) / nw;
    const uint32_t v0   = wid * vpw;
    if (v0 >= nvec) return;
    const uint32_t v1  = (v0 + vpw < nvec) ? (v0 + vpw) : nvec;
    const uint32_t d0  = v0 << 5;
    const uint32_t cnt = (v1 - v0) << 5;
    for (uint32_t t = 0u; t < K; ++t) {
        const float *bo  = j->block_out + (size_t)t * Q4_HIDDEN_SIZE;
        const float *bo2 = j->block_out2 ? (j->block_out2 + (size_t)t * Q4_HIDDEN_SIZE) : NULL;
        const float *gp  = j->g_pre + (size_t)t * Q4_HC_STREAMS;
        float *rt = j->R + (size_t)t * 8192u;
        const float g0 = gp[0], g1 = gp[1], g2 = gp[2], g3 = gp[3];
        if (!bo2) {
#ifdef __hexagon__
            if (!j->use_ref && (((uintptr_t)(rt + d0) | (uintptr_t)(bo + d0)) & 127u) == 0u) {
                q4_hvx_hc_write4_strided_f32_v81(rt + d0, bo + d0, g0, g1, g2, g3,
                                                 cnt, Q4_HIDDEN_SIZE * (uint32_t)sizeof(float));
                continue;
            }
#endif
            const float gs[4] = { g0, g1, g2, g3 };
            for (uint32_t c = 0u; c < Q4_HC_STREAMS; ++c) {
                float *rc = rt + (size_t)c * Q4_HIDDEN_SIZE;
                const float g = gs[c];
                for (uint32_t d = d0; d < d0 + cnt; ++d) rc[d] += bo[d] * g;
            }
        } else {
#ifdef __hexagon__
            if (!j->use_ref &&
                (((uintptr_t)(rt + d0) | (uintptr_t)(bo + d0) | (uintptr_t)(bo2 + d0)) & 127u) == 0u) {
                q4_hvx_hc_write4_add2_strided_f32_v81(rt + d0, bo + d0, bo2 + d0, g0, g1, g2, g3,
                                                      cnt, Q4_HIDDEN_SIZE * (uint32_t)sizeof(float));
                continue;
            }
#endif
            const float gs[4] = { g0, g1, g2, g3 };
            for (uint32_t c = 0u; c < Q4_HC_STREAMS; ++c) {
                float *rc = rt + (size_t)c * Q4_HIDDEN_SIZE;
                const float g = gs[c];
                for (uint32_t d = d0; d < d0 + cnt; ++d) {
                    const float v = bo[d] + bo2[d];
                    rc[d] += v * g;
                }
            }
        }
    }
}

static void q4_hc_write_precomputed_add2_ctx(q4_engine_ctx_t *ctx, float *R,
                                             const float *block_out, const float *block_out2,
                                             const float *g_pre, uint32_t batch_k, int use_ref) {
    if (batch_k == 0u) return;
    if (!block_out && !block_out2) return;
    if (!block_out) {
        block_out  = block_out2;
        block_out2 = NULL;
    }
    q4_hc_write_pre_job_t wj;
    wj.R          = R;
    wj.block_out  = block_out;
    wj.block_out2 = block_out2;
    wj.g_pre      = g_pre;
    wj.batch_k    = batch_k;
    wj.use_ref    = use_ref;
    if (!ctx || !ctx->sess || use_ref || q4_session_n_workers(ctx->sess) <= 1u) {
        q4_hc_write_pre_worker(&wj, 0u, 1u);
        return;
    }
    q4_pool_dispatch(ctx->sess, q4_hc_write_pre_worker, &wj);
}

static void q4_hc_write_precomputed_ctx(q4_engine_ctx_t *ctx, float *R,
                                        const float *block_out, const float *g_pre,
                                        uint32_t batch_k, int use_ref) {
    q4_hc_write_precomputed_add2_ctx(ctx, R, block_out, NULL, g_pre, batch_k, use_ref);
}

/* =========================================================================
 * O(1) Region & Tensor Directory Resolver
 * ========================================================================= */

static const uint8_t *q4_resolve_offset(const q4_mem_region_t *regions,
                                        uint32_t want_kind,
                                        uint64_t hdr_seg_off,
                                        uint64_t file_offset,
                                        uint64_t byte_size,
                                        int is_dflash) {
    if (!regions || byte_size == 0ULL) return NULL;
    /* Pass 1: exact kind + explicit file_base_off window */
    for (uint32_t i = 0u; i < Q4_MAX_MEM_REGIONS; i++) {
        const q4_mem_region_t *r = &regions[i];
        if (!(r->flags & Q4_RGN_FLAG_VALID) || r->dsp_vaddr == 0ULL) continue;
#ifdef __hexagon__
        if ((r->flags & Q4_RGN_FLAG_EXT_VA40) || q4_va_is_ext40(r->dsp_vaddr)) continue;
#endif
        if (r->kind != want_kind) continue;
        if (file_offset >= r->file_base_off &&
            (file_offset - r->file_base_off) + byte_size <= r->size_bytes) {
            return (const uint8_t *)(uintptr_t)(r->dsp_vaddr + (file_offset - r->file_base_off));
        }
    }
    /* Pass 2: exact kind with file_base_off == 0 relative to header segment offset */
    for (uint32_t i = 0u; i < Q4_MAX_MEM_REGIONS; i++) {
        const q4_mem_region_t *r = &regions[i];
        if (!(r->flags & Q4_RGN_FLAG_VALID) || r->dsp_vaddr == 0ULL) continue;
#ifdef __hexagon__
        if ((r->flags & Q4_RGN_FLAG_EXT_VA40) || q4_va_is_ext40(r->dsp_vaddr)) continue;
#endif
        if (r->kind != want_kind || r->file_base_off != 0ULL) continue;
        if (file_offset >= hdr_seg_off &&
            (file_offset - hdr_seg_off) + byte_size <= r->size_bytes) {
            return (const uint8_t *)(uintptr_t)(r->dsp_vaddr + (file_offset - hdr_seg_off));
        }
    }
    /* Pass 3: any compatible container region spanning [file_offset, +byte_size) */
    for (uint32_t i = 0u; i < Q4_MAX_MEM_REGIONS; i++) {
        const q4_mem_region_t *r = &regions[i];
        if (!(r->flags & Q4_RGN_FLAG_VALID) || r->dsp_vaddr == 0ULL) continue;
#ifdef __hexagon__
        if ((r->flags & Q4_RGN_FLAG_EXT_VA40) || q4_va_is_ext40(r->dsp_vaddr)) continue;
#endif
        if (is_dflash && r->kind != Q4_RGN_DFLASH2) continue;
        if (!is_dflash && r->kind == Q4_RGN_DFLASH2) continue;
        if (r->kind == Q4_RGN_IPC_RING || r->kind == Q4_RGN_GDN_STATE ||
            r->kind == Q4_RGN_KV_CACHE || r->kind == Q4_RGN_IO_SCRATCH ||
            r->kind == Q4_RGN_EXP_SLOT_TABLE || r->kind == Q4_RGN_CHECKPOINT ||
            r->kind == Q4_RGN_LOOP_SIDECAR) continue;
        if (r->file_base_off > 0ULL && file_offset >= r->file_base_off &&
            (file_offset - r->file_base_off) + byte_size <= r->size_bytes) {
            return (const uint8_t *)(uintptr_t)(r->dsp_vaddr + (file_offset - r->file_base_off));
        }
    }
    return NULL;
}

static void q4_fill_tv(q4_tensor_view_t *tv, const q4_tensor_desc_t *d, const uint8_t *ptr) {
    tv->data            = ptr;
    tv->desc            = d;
    for (uint32_t i = 0u; i < Q4_MAX_PLANES; i++) tv->plane_off[i] = d->plane_off[i];
    tv->k_cols          = (d->dims[0] > 0u) ? d->dims[0] : 1u;
    tv->n_rows          = (d->n_dims >= 2u && d->dims[1] > 0u) ? d->dims[1] : 1u;
    tv->flags           = d->flags;
    tv->fwht_seed       = d->fwht_seed;
    tv->qtype           = d->qtype;
    tv->fwht_block_size = d->fwht_block_size;
    tv->layout_mode     = d->layout_mode;
    tv->scale_exp_bias  = d->scale_exp_bias;
}

/* Forward declaration for Wave-6 P1 optional Q4LP sidecar loader */
static int q4_loop_bind_sidecar(q4_engine_ctx_t *ctx);

/* =========================================================================
 * Engine Lifecycle: init / destroy / reset_state
 * ========================================================================= */

int q4_engine_init(q4_engine_ctx_t *ctx, q4_dsp_session_t *sess,
                   q4_mem_region_t *regions, q4_state_desc_t *state,
                   q4_miss_mailbox_t *miss_mb, uint32_t max_batch_k) {
    if (!ctx || !state) return Q4_ERR_INVALID_ARG;
    q4_engine_destroy(ctx);
    memset(ctx, 0, sizeof(*ctx));

    if (max_batch_k == 0u) max_batch_k = 8u;
    if (max_batch_k > Q4_MAX_BATCH_K) max_batch_k = Q4_MAX_BATCH_K;

    ctx->sess        = sess;
    ctx->regions     = regions;
    ctx->state       = state;
    ctx->miss_mb     = miss_mb;
    ctx->max_batch_k = max_batch_k;

    if (state->rm_header_vaddr) {
        ctx->rm_hdr = (const q4_rm_header_t *)(uintptr_t)state->rm_header_vaddr;
        if (ctx->rm_hdr->magic != Q4_MAGIC_RM) return Q4_ERR_BAD_MAGIC;
    }
    if (state->tensor_dir_vaddr) {
        ctx->tensor_dir = (const q4_tensor_desc_t *)(uintptr_t)state->tensor_dir_vaddr;
    }
    if (state->expert_dir_vaddr) {
        ctx->expert_dir = (const q4_expert_desc_t *)(uintptr_t)state->expert_dir_vaddr;
    }
    if (state->df_header_vaddr) {
        ctx->df_hdr = (const q4_dflash2_header_t *)(uintptr_t)state->df_header_vaddr;
        if (ctx->df_hdr->magic != Q4_MAGIC_DFLASH2) return Q4_ERR_BAD_MAGIC;
    }
    if (state->df_tensor_dir_vaddr) {
        ctx->df_tensor_dir = (const q4_tensor_desc_t *)(uintptr_t)state->df_tensor_dir_vaddr;
    }

    /* Populate O(1) trunk + MTP tensor lookup tables */
    if (ctx->rm_hdr && ctx->tensor_dir) {
        uint64_t cnt = ctx->rm_hdr->tensor_count;
        for (uint64_t i = 0ULL; i < cnt; i++) {
            const q4_tensor_desc_t *d = &ctx->tensor_dir[i];
            uint32_t want_kind = Q4_RGN_DENSE_TRUNK;
            uint64_t seg_off   = ctx->rm_hdr->dense_data_off;
            if (d->region_hint == Q4_MHINT_LM_HEAD || d->tensor_id == Q4_TID_OUTPUT_LM_HEAD ||
                d->tensor_id == Q4_TID_LM_HEAD_1BIT || d->tensor_id == Q4_TID_LM_HEAD_RNORM ||
                d->tensor_id == Q4_TID_LM_HEAD_2BIT) {
                want_kind = Q4_RGN_LM_HEAD;
                seg_off   = ctx->rm_hdr->lm_head_data_off;
            } else if (d->region_hint == Q4_MHINT_MTP_DENSE || d->layer_id == Q4_MTP_LAYER_ID) {
                want_kind = Q4_RGN_MTP_DENSE;
                seg_off   = ctx->rm_hdr->mtp_data_off;
            } else if (d->region_hint == Q4_MHINT_EMBD_ODIRECT || d->tensor_id == Q4_TID_TOKEN_EMBD) {
                want_kind = Q4_RGN_DENSE_TRUNK;
                seg_off   = ctx->rm_hdr->embd_data_off;
            }
            const uint8_t *ptr = q4_resolve_offset(regions, want_kind, seg_off,
                                                   d->file_offset, d->byte_size, 0);
            if (!ptr && (d->tensor_id == Q4_TID_LM_HEAD_1BIT ||
                         d->tensor_id == Q4_TID_LM_HEAD_RNORM ||
                         d->tensor_id == Q4_TID_LM_HEAD_2BIT)) {
                ptr = q4_resolve_offset(regions, Q4_RGN_DENSE_TRUNK, ctx->rm_hdr->dense_data_off,
                                        d->file_offset, d->byte_size, 0);
            }
            if (d->qtype == Q4_QT_HVX_P12_BF16 && ptr != NULL) {
                uint32_t er = (d->n_dims >= 2u && d->dims[1] > 0u) ? d->dims[1] : 1u;
                uint32_t ec = (d->dims[0] > 0u) ? d->dims[0] : 1u;
                int prc = q4_p12_validate_blob(ptr, er, ec, d->byte_size, NULL);
                if (prc != Q4_OK) return prc;
            }
            if ((d->layout_mode == Q4_LAYOUT_HVX_FITQ2_32 || q4_qtype_is_fitq2_any(d->qtype)) && ptr != NULL) {
                if (d->layout_mode != Q4_LAYOUT_HVX_FITQ2_32 || !q4_qtype_is_fitq2_any(d->qtype)) {
                    return Q4_ERR_UNSUPPORTED_QT;
                }
                uint32_t er  = (d->n_dims >= 2u && d->dims[1] > 0u) ? d->dims[1] : 1u;
                uint32_t ec  = (d->dims[0] > 0u) ? d->dims[0] : 1u;
                uint32_t cap = (d->byte_size <= 0xFFFFFFFFULL) ? (uint32_t)d->byte_size : 0xFFFFFFFFu;
                q4_fitq2_mat_hdr_t fhdr __attribute__((aligned(128)));
                int frc = q4_fitq2_read_validate_hdr(ptr, cap, d->qtype, er, ec, &fhdr);
                if (frc != Q4_OK) return frc;
                float srow_chk[32] __attribute__((aligned(128)));
                const uint32_t scap = (fhdr.total_bytes != 0u) ? fhdr.total_bytes : cap;
                for (uint32_t r0 = 0u; r0 < er; r0 += 32u) {
                    const uint32_t n = (er - r0 >= 32u) ? 32u : (er - r0);
                    q4_fitq_copy_section_safe(srow_chk, ptr, fhdr.srow_off + r0 * 4u, n * 4u, scap);
                    for (uint32_t j = 0u; j < n; ++j) {
                        const float v = srow_chk[j];
                        if (!isfinite(v) || fabsf(v) < 1.1754943508222875e-38f) {
                            return Q4_ERR_INVALID_ARG;
                        }
                    }
                }
            }
            if (d->layer_id == Q4_LAYER_GLOBAL) {
                if (d->tensor_id <= Q4_TID_MAX) q4_fill_tv(&ctx->global_t[d->tensor_id], d, ptr);
            } else if (d->layer_id < Q4_MAX_LAYERS_TOTAL && d->tensor_id < 96u) {
                q4_fill_tv(&ctx->layer_t[d->layer_id][d->tensor_id], d, ptr);
            }
        }
    }

    /* Populate O(1) DFlash2 tensor lookup tables */
    if (ctx->df_hdr && ctx->df_tensor_dir) {
        uint64_t cnt = ctx->df_hdr->tensor_count;
        for (uint64_t i = 0ULL; i < cnt; i++) {
            const q4_tensor_desc_t *d = &ctx->df_tensor_dir[i];
            uint64_t seg_off = ctx->df_hdr->transformer_data_off;
            const uint8_t *ptr = q4_resolve_offset(regions, Q4_RGN_DFLASH2, seg_off,
                                                   d->file_offset, d->byte_size, 1);
            if ((d->layout_mode == Q4_LAYOUT_HVX_FITQ2_32 || q4_qtype_is_fitq2_any(d->qtype)) && ptr != NULL) {
                if (d->layout_mode != Q4_LAYOUT_HVX_FITQ2_32 || !q4_qtype_is_fitq2_any(d->qtype)) {
                    return Q4_ERR_UNSUPPORTED_QT;
                }
                uint32_t er  = (d->n_dims >= 2u && d->dims[1] > 0u) ? d->dims[1] : 1u;
                uint32_t ec  = (d->dims[0] > 0u) ? d->dims[0] : 1u;
                uint32_t cap = (d->byte_size <= 0xFFFFFFFFULL) ? (uint32_t)d->byte_size : 0xFFFFFFFFu;
                q4_fitq2_mat_hdr_t fhdr __attribute__((aligned(128)));
                int frc = q4_fitq2_read_validate_hdr(ptr, cap, d->qtype, er, ec, &fhdr);
                if (frc != Q4_OK) return frc;
                float srow_chk[32] __attribute__((aligned(128)));
                const uint32_t scap = (fhdr.total_bytes != 0u) ? fhdr.total_bytes : cap;
                for (uint32_t r0 = 0u; r0 < er; r0 += 32u) {
                    const uint32_t n = (er - r0 >= 32u) ? 32u : (er - r0);
                    q4_fitq_copy_section_safe(srow_chk, ptr, fhdr.srow_off + r0 * 4u, n * 4u, scap);
                    for (uint32_t j = 0u; j < n; ++j) {
                        const float v = srow_chk[j];
                        if (!isfinite(v) || fabsf(v) < 1.1754943508222875e-38f) {
                            return Q4_ERR_INVALID_ARG;
                        }
                    }
                }
            }
            if (d->tensor_id >= 100u && d->tensor_id < 132u) {
                uint32_t slot = d->tensor_id - 100u;
                if (d->layer_id == Q4_LAYER_GLOBAL) {
                    q4_fill_tv(&ctx->df_global_t[slot], d, ptr);
                } else if (d->layer_id < Q4_DF_LAYERS) {
                    q4_fill_tv(&ctx->df_layer_t[d->layer_id][slot], d, ptr);
                }
            }
        }
    }

    /* Precompute float64 RoPE inv_freq tables */
    double qsa_theta = (ctx->rm_hdr && ctx->rm_hdr->rope_theta > 0.0)
                     ? ctx->rm_hdr->rope_theta : 10000000.0;
    uint32_t qsa_rot = (ctx->rm_hdr && ctx->rm_hdr->qsa_rotary_dim > 0u)
                     ? ctx->rm_hdr->qsa_rotary_dim : Q4_QSA_ROTARY_DIM;
    for (uint32_t p = 0u; p < (qsa_rot >> 1) && p < 32u; p++) {
        ctx->qsa_inv_freq[p] = pow(qsa_theta, -2.0 * (double)p / (double)qsa_rot);
    }

    double df_theta = (ctx->df_hdr && ctx->df_hdr->rope_theta > 0.0)
                    ? ctx->df_hdr->rope_theta : 10000000.0;
    for (uint32_t p = 0u; p < 64u; p++) {
        ctx->df_inv_freq[p] = pow(df_theta, -2.0 * (double)p / 128.0);
    }

    /* Build compact GDN (0..29) and QSA (0..9, MTP=10) slot maps with strict capacity bounds. */
    const uint32_t n_trunk = (ctx->rm_hdr && ctx->rm_hdr->n_layers > 0u)
                           ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    if (n_trunk > Q4_TRUNK_LAYERS) {
        q4_engine_destroy(ctx);
        return Q4_ERR_INVALID_ARG;
    }
    for (uint32_t l = 0u; l < Q4_MAX_LAYERS_TOTAL; l++) {
        ctx->gdn_slot[l] = -1;
        ctx->qsa_slot[l] = -1;
    }
    uint64_t qmask = (ctx->rm_hdr && ctx->rm_hdr->qsa_layer_mask != 0ULL)
                   ? ctx->rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
    uint32_t gi = 0u, qi = 0u;
    for (uint32_t l = 0u; l < n_trunk; l++) {
        if (q4_layer_is_qsa(qmask, l)) {
            if (qi >= Q4_QSA_LAYERS) {
                q4_engine_destroy(ctx);
                return Q4_ERR_INVALID_ARG;
            }
            ctx->qsa_slot[l] = (int8_t)(qi++);
        } else {
            if (gi >= Q4_GDN_LAYERS) {
                q4_engine_destroy(ctx);
                return Q4_ERR_INVALID_ARG;
            }
            ctx->gdn_slot[l] = (int8_t)(gi++);
        }
    }
    ctx->gdn_slot[Q4_MTP_LAYER_ID] = -1;
    ctx->qsa_slot[Q4_MTP_LAYER_ID] = (int8_t)Q4_QSA_LAYERS; /* slot 10 */

    /* Bind external QSA indexer pooled buffers if provided, else grow lazily up to 1M/4+1! */
    uint32_t max_blk = (state->max_ctx_len >> 2) + 1u;
    for (uint32_t s = 0u; s < Q4_QSA_LAYERS; s++) {
        if (state->qsa_k_idx_vaddr != 0ULL && state->max_ctx_len > 0u) {
            uint64_t stride = (uint64_t)max_blk * Q4_QSA_IDX_DIM * sizeof(float);
            ctx->qsa_idx[s].ix_pooled     = (float *)(uintptr_t)(state->qsa_k_idx_vaddr + (uint64_t)s * stride);
            ctx->qsa_idx[s].ix_cap_blocks = max_blk;
            ctx->qsa_idx[s].owns_pooled   = 0;
        } else {
            ctx->qsa_idx[s].ix_pooled     = NULL;
            ctx->qsa_idx[s].ix_cap_blocks = 0u;
            ctx->qsa_idx[s].owns_pooled   = 1;
        }
    }
    if (state->mtp_k_idx_vaddr != 0ULL && state->max_ctx_len > 0u) {
        ctx->qsa_idx[Q4_QSA_LAYERS].ix_pooled     = (float *)(uintptr_t)state->mtp_k_idx_vaddr;
        ctx->qsa_idx[Q4_QSA_LAYERS].ix_cap_blocks = max_blk;
        ctx->qsa_idx[Q4_QSA_LAYERS].owns_pooled   = 0;
    } else {
        ctx->qsa_idx[Q4_QSA_LAYERS].ix_pooled     = NULL;
        ctx->qsa_idx[Q4_QSA_LAYERS].ix_cap_blocks = 0u;
        ctx->qsa_idx[Q4_QSA_LAYERS].owns_pooled   = 1;
    }

    for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
        for (uint32_t r = 0u; r < 4u; r++) ctx->qsa_idx[s].ext40_rec_blk[r] = 0xFFFFFFFFu;
        ctx->qsa_evicted_pages[s] = 0u;
    }

    /* Allocate 128B-aligned reusable scratch buffers ONCE (zero malloc in hot decode loop!).
     * Arm 28a (B3) + Arm 29a (Wave-11B) Hardened CDSP Heap (<= 32 MiB at K=128 on v81 & v79!):
     *   - buf_hn capped at 2 x 64 (2,064 KiB -> -2.02 MiB; K>64 HMX aliases dead buf_qkvz pool)
     *   - buf_hc_u capped at 16 tok (512 KiB -> -3.50 MiB; QSA qsa_scr needs <= 48 KiB)
     *   - buf_moe_y aliased onto tail of buf_tmp_b (buf_tmp_b + K*2048 -> -1.00 MiB @ K=128;
     *     y_routed only uses [0..K*2048) of buf_tmp_b [K, 8192]!)
     *   - buf_fwht_rot sized to max(min(K,16)*8192, K*4096) (2.00 MiB @ K=128, 1.00 MiB @ K=64 ->
     *     eliminates ALL 1-2 MiB per-layer memalign/free cliffs on w_qkv/w_q/k/v/w_o/shared!)
     *   - buf_qkvz + buf_tmp_a share ONE contiguous K*20480 f32 pool (10 MiB @ K=128 -> zero-cost
     *     8 MiB y_slots alias for top_k<=8 + 2 MiB xg tail in moe_fused.c -> -8.00 MiB!). */
    const size_t K = (size_t)max_batch_k;
    const size_t hn_k   = (K > 64u) ? 64u : K;
    const size_t hn_m32 = (hn_k + 31u) >> 5;
    const size_t hcu_k  = (K > 16u) ? 16u : K;
    const size_t fwht_k = (K > 16u) ? 16u : K;
    size_t fwht_el      = fwht_k * 8192u;
    if (K * 4096u > fwht_el) fwht_el = K * 4096u;
    size_t qkvz_el      = K * (12288u + 8192u);
    /* #1037: Floor >= 10.00 MiB (128 * 20480) when K >= 64 so s_tok <= 2048 K=2048
     * FITQ-t4 WS matrices fit in 1 slab with 100% ws_act reuse, K=4096 in 2 slabs,
     * and non-FITQ FWHT-64 matrices reuse idle buf_qkvz without growing buf_fwht_rot! */
    if (K >= 64u && qkvz_el < 128u * (12288u + 8192u)) qkvz_el = 128u * (12288u + 8192u);
    ctx->buf_R           = (float *)q4_alloc_aligned(128u, K * 8192u * sizeof(float));
    ctx->buf_hn          = (float *)q4_alloc_aligned(128u, hn_m32 * 64u * 4128u * sizeof(float));
    ctx->buf_hn_cap_k    = (uint32_t)hn_k;
    ctx->buf_hc_lo       = (float *)q4_alloc_aligned(128u, K * 260u  * sizeof(float));
    ctx->buf_hc_u        = (float *)q4_alloc_aligned(128u, hcu_k * 8192u * sizeof(float));
    ctx->buf_hc_u_cap_k  = (uint32_t)hcu_k;
    ctx->buf_mixed       = (float *)q4_alloc_aligned(128u, K * 2048u * sizeof(float));
    ctx->buf_out         = (float *)q4_alloc_aligned(128u, K * 2048u * sizeof(float));
    ctx->buf_qkvz_pool_elems = qkvz_el;
    ctx->buf_qkvz        = (float *)q4_alloc_aligned(128u, ctx->buf_qkvz_pool_elems * sizeof(float));
    ctx->buf_tmp_a       = ctx->buf_qkvz ? (ctx->buf_qkvz + K * 12288u) : NULL;
    ctx->buf_tmp_b       = (float *)q4_alloc_aligned(128u, K * 8192u * sizeof(float));
    ctx->buf_tmp_c       = (float *)q4_alloc_aligned(128u, K * 4096u * sizeof(float));
    ctx->buf_moe_g       = (float *)q4_alloc_aligned(128u, K * 512u  * sizeof(float));
    ctx->buf_moe_u       = (float *)q4_alloc_aligned(128u, K * 512u  * sizeof(float));
    ctx->buf_moe_y       = ctx->buf_tmp_b ? (ctx->buf_tmp_b + K * 2048u) : NULL;
    ctx->buf_r_mtp       = (float *)q4_alloc_aligned(128u, 8192u * sizeof(float));
    ctx->buf_fwht_cap_elems = fwht_el;
    ctx->buf_fwht_rot    = (float *)q4_alloc_aligned(128u, ctx->buf_fwht_cap_elems * sizeof(float));
    if (!ctx->buf_fwht_rot) ctx->buf_fwht_cap_elems = 0u; /* soft optional pool */
    ctx->buf_gdn_gb   = (float *)q4_alloc_aligned(128u, K * 160u * sizeof(float));
    ctx->buf_moe_grp  = NULL;
    ctx->buf_moe_grp_bytes = 0u;
    ctx->buf_moe_y_slots = NULL;
    ctx->buf_moe_y_slots_bytes = 0u;
    ctx->buf_fitq_pipe_ws = NULL;
    ctx->buf_fitq_pipe_ws_bytes = 0u;
    ctx->buf_df_arena = NULL;
    ctx->buf_df_arena_floats = 0u;
    ctx->buf_shortlist_ws = NULL;
    ctx->buf_shortlist_ws_bytes = 0u;
    ctx->qsa_sel_buf  = (uint32_t *)q4_alloc_aligned(128u, 2064u * sizeof(uint32_t));
    ctx->qsa_heap_buf = q4_alloc_aligned(128u, 516u * 8u);
    ctx->exp_cache_pinned_chdr = NULL;
    ctx->exp_cache_pinned_slots = 0u;
    memset(&ctx->vtcm_preload, 0, sizeof(ctx->vtcm_preload));
    ctx->hmx_pcycles_acc = 0ULL;
    ctx->worker_dq   = (float *)q4_alloc_aligned(128u, (size_t)Q4_DSP_MAX_WORKERS * 12288u * sizeof(float));
    const size_t act_k = (K < 8u) ? 8u : K; /* Safe for DFlash2 B=8 & MTP K=4 when max_batch_k<8 */
    ctx->act_q8_buf   = (int8_t *)q4_alloc_aligned(128u, act_k * 12288u);
    ctx->act_d_buf         = (float *)q4_alloc_aligned(128u, act_k * 384u * sizeof(float));
    ctx->act_sum_buf       = (int32_t *)q4_alloc_aligned(128u, act_k * 384u * sizeof(int32_t));
    ctx->gdn_s_l2_dirty     = (1u << Q4_GDN_LAYERS) - 1u;
    ctx->gdn_s_dma_written  = 0u;
    ctx->gdn_s_f16_packed   = 0u;
    ctx->gdn_s_f16_banned   = 0u;
    ctx->tp_sh.valid        = 0u;
    ctx->tp_ep.valid        = 0u;
    ctx->tp_last_op26.valid = 0u;
    ctx->tp_gdn_f16.valid   = 0u;
    ctx->tp_gdn_u8.valid    = 0u;
    ctx->act_q8_cap_k = (ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf) ? (uint32_t)act_k : 0u;
    ctx->df_ring_tags = (uint64_t *)q4_alloc_aligned(128u, Q4_DF_RING_SIZE * sizeof(uint64_t));
    ctx->owns_df_tags = 1;

    if (!ctx->buf_R || !ctx->buf_hn || !ctx->buf_hc_lo || !ctx->buf_hc_u ||
        !ctx->buf_mixed || !ctx->buf_out || !ctx->buf_qkvz ||
        !ctx->buf_tmp_a || !ctx->buf_tmp_b || !ctx->buf_tmp_c ||
        !ctx->buf_moe_g || !ctx->buf_moe_u || !ctx->buf_moe_y ||
        !ctx->buf_r_mtp || !ctx->buf_gdn_gb ||
        !ctx->qsa_sel_buf || !ctx->qsa_heap_buf ||
        !ctx->worker_dq || !ctx->df_ring_tags) {
        q4_engine_destroy(ctx);
        return Q4_ERR_INTERNAL;
    }
    memset(ctx->buf_r_mtp, 0, 8192u * sizeof(float));

    /* Non-mutating verify shadow (sized up to 8 tokens by default, grows on demand if K > 8) */
    ctx->shadow.max_k       = 0u;
    ctx->d05_ema            = 4.0f;
    ctx->d05_active         = 1u;
    memset(ctx->d05_pending_early, 0, sizeof(ctx->d05_pending_early));
    ctx->d05_pf_seq         = 0ULL;
    ctx->d05_actual_seq     = 0ULL;
    ctx->d05_auto_skips     = 0u;
    ctx->d05_short_circuits = 0u;
    ctx->d05_cached_chdr    = NULL;
    ctx->d05_cached_mb      = NULL;
    ctx->agent_rt.active_slot_id = Q4_AGENT_SLOT_NONE;
    ctx->ready = 1;
    if (q4_state_get_loop_bind_vaddr(state) != 0ULL) {
        int lrc = q4_loop_bind_sidecar(ctx);
        if (lrc != Q4_OK) {
            q4_engine_destroy(ctx);
            return lrc;
        }
    }
    return Q4_OK;
}

static void q4_tp_flush_pending(q4_engine_ctx_t *ctx, int use_ref, q4_prof_t *prof);

static void q4_free_shadow(q4_verify_shadow_t *sh) {
    if (!sh) return;
    free(sh->gdn_qkv);
    free(sh->gdn_kv_norm);
    free(sh->gdn_gb);
    free(sh->ple_normd);
    free(sh->qsa_ki);
    free(sh->qsa_pos3d);
    memset(sh, 0, sizeof(*sh));
}

void q4_engine_destroy(q4_engine_ctx_t *ctx) {
    if (!ctx) return;
    q4_vtcm_preload_drain(ctx);
    free(ctx->buf_R);
    free(ctx->buf_hn);
    free(ctx->buf_hc_lo);
    free(ctx->buf_hc_u);
    free(ctx->buf_mixed);
    free(ctx->buf_out);
    free(ctx->buf_qkvz); /* buf_tmp_a is tail slice inside buf_qkvz contiguous pool */
    free(ctx->buf_tmp_b); /* buf_moe_y is [K*2048..K*4096) slice inside buf_tmp_b (DO NOT free separately!) */
    free(ctx->buf_tmp_c);
    free(ctx->buf_moe_g);
    free(ctx->buf_moe_u);
    free(ctx->buf_r_mtp);
    free(ctx->buf_fwht_rot);
    free(ctx->buf_gdn_gb);
    free(ctx->buf_moe_grp);
    free(ctx->buf_moe_y_slots);
    free(ctx->buf_fitq_pipe_ws);
    free(ctx->buf_gdn_wy_scalar);
    free(ctx->buf_gdn_wy_hmx);
    free(ctx->buf_df_arena);
    free(ctx->buf_shortlist_ws);
    free(ctx->qsa_sel_buf);
    free(ctx->qsa_heap_buf);
    free(ctx->qsa_u8_buf);
    free(ctx->qsa_fp16_tail);
    free(ctx->qsa_fp16_tail_tags);
    free(ctx->worker_dq);
    free(ctx->act_q8_buf);
    free(ctx->act_d_buf);
    free(ctx->act_sum_buf);
    free(ctx->host_exp_scratch[0]);
    free(ctx->host_exp_scratch[1]);
    q4_free_shadow(&ctx->shadow);
    for (uint32_t sid = 0u; sid < Q4_AGENT_MAX_SLOTS; sid++) {
        if (sid == ctx->agent_rt.active_slot_id) continue;
        q4_free_shadow(&ctx->agent_rt.slot_shadow[sid]);
    }
    if (ctx->agent_rt.saved_legacy_valid) {
        q4_free_shadow(&ctx->agent_rt.saved_legacy_shadow);
    }
    for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
        if (ctx->qsa_idx[s].owns_pooled) free(ctx->qsa_idx[s].ix_pooled);
        free(ctx->qsa_idx[s].ix_pooled_bf16);
    }
    if (ctx->agent_rt.slot_qsa_idx) {
        for (uint32_t sid = 0u; sid < Q4_AGENT_MAX_SLOTS; sid++) {
            if (sid == ctx->agent_rt.active_slot_id) continue;
            for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
                if (ctx->agent_rt.slot_qsa_idx[sid][s].owns_pooled) {
                    free(ctx->agent_rt.slot_qsa_idx[sid][s].ix_pooled);
                }
                free(ctx->agent_rt.slot_qsa_idx[sid][s].ix_pooled_bf16);
            }
        }
        free(ctx->agent_rt.slot_qsa_idx);
    }
    if (ctx->agent_rt.saved_legacy_valid) {
        for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
            if (ctx->agent_rt.saved_legacy_idx[s].owns_pooled) {
                free(ctx->agent_rt.saved_legacy_idx[s].ix_pooled);
            }
            free(ctx->agent_rt.saved_legacy_idx[s].ix_pooled_bf16);
        }
    }
    free(ctx->agent_rt.mb_scratch);
    if (ctx->owns_df_tags) free(ctx->df_ring_tags);
    free(ctx->df_mask_embd_f32);
    free(ctx->df2_frspec.prompt_ids);
    free(ctx->df2_frspec.prompt_seen_bits);
    free(ctx->loop_rt.ws_buf);
    if (ctx->loop_rt.owns_snap) {
        free(ctx->loop_rt.snap_s);
        free(ctx->loop_rt.snap_conv);
    }
    q4_dfly2_unload(ctx);
    memset(ctx, 0, sizeof(*ctx));
}

static int q4_ensure_shadow(q4_engine_ctx_t *ctx, uint32_t batch_k) {
    if (ctx->shadow.max_k >= batch_k) return Q4_OK;
    uint32_t cap = (batch_k < 8u) ? 8u : batch_k;
    free(ctx->shadow.gdn_qkv);
    free(ctx->shadow.gdn_kv_norm);
    free(ctx->shadow.gdn_gb);
    free(ctx->shadow.ple_normd);
    free(ctx->shadow.qsa_ki);
    free(ctx->shadow.qsa_pos3d);
    ctx->shadow.gdn_qkv     = (float *)q4_alloc_aligned(128u, (size_t)Q4_GDN_LAYERS * cap * 8192u * sizeof(float));
    ctx->shadow.gdn_kv_norm = (float *)q4_alloc_aligned(128u, (size_t)Q4_GDN_LAYERS * cap * 6144u * sizeof(float));
    ctx->shadow.gdn_gb      = (float *)q4_alloc_aligned(128u, (size_t)Q4_GDN_LAYERS * cap * 64u   * sizeof(float));
    ctx->shadow.ple_normd   = (float *)q4_alloc_aligned(128u, (size_t)cap * 8192u * sizeof(float));
    ctx->shadow.qsa_ki      = (float *)q4_alloc_aligned(128u, (size_t)Q4_QSA_LAYERS * cap * Q4_QSA_IDX_DIM * sizeof(float));
    ctx->shadow.qsa_pos3d   = (int32_t *)q4_alloc_aligned(128u, (size_t)cap * 3u * sizeof(int32_t));
    if (!ctx->shadow.gdn_qkv || !ctx->shadow.gdn_kv_norm || !ctx->shadow.gdn_gb ||
        !ctx->shadow.ple_normd || !ctx->shadow.qsa_ki || !ctx->shadow.qsa_pos3d) {
        ctx->shadow.max_k = 0u;
        return Q4_ERR_INTERNAL;
    }
    memset(ctx->shadow.gdn_qkv,     0, (size_t)Q4_GDN_LAYERS * cap * 8192u * sizeof(float));
    memset(ctx->shadow.gdn_kv_norm, 0, (size_t)Q4_GDN_LAYERS * cap * 6144u * sizeof(float));
    memset(ctx->shadow.gdn_gb,      0, (size_t)Q4_GDN_LAYERS * cap * 64u   * sizeof(float));
    memset(ctx->shadow.ple_normd,   0, (size_t)cap * 8192u * sizeof(float));
    memset(ctx->shadow.qsa_ki,      0, (size_t)Q4_QSA_LAYERS * cap * Q4_QSA_IDX_DIM * sizeof(float));
    memset(ctx->shadow.qsa_pos3d,   0, (size_t)cap * 3u * sizeof(int32_t));
    ctx->shadow.qsa_is_mr = 0u;
    ctx->shadow.max_k = cap;
    return Q4_OK;
}

int q4_engine_reset_state(q4_engine_ctx_t *ctx) {
    if (!ctx || !ctx->state) return Q4_ERR_NOT_INIT;
    q4_state_desc_t *st = ctx->state;
    st->seq_len          = 0u;
    st->mtp_seq_len      = 0u;
    st->df_ctx_len       = 0u;
    st->pending_verify_k = 0u;
    st->df_epoch++;
    if (st->df_epoch == 0u) st->df_epoch = 1u;

    if (st->gdn_s_vaddr) {
        size_t el = (st->gdn_state_dtype == 1u) ? 2u : 4u;
        memset((void *)(uintptr_t)st->gdn_s_vaddr, 0,
               (size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * el);
    }
    ctx->gdn_s_l2_dirty     = (1u << Q4_GDN_LAYERS) - 1u;
    ctx->gdn_s_dma_written  = 0u;
    /* Wave 3E (W3E-3): Keep D1a transparent FP16 GDN state OFF for dtype==0u (pure FP32)! */
    ctx->gdn_s_f16_packed   = 0u;
    ctx->gdn_s_f16_banned   = 0u;
    ctx->tp_sh.valid        = 0u;
    ctx->tp_ep.valid        = 0u;
    ctx->tp_last_op26.valid = 0u;
    ctx->tp_gdn_f16.valid   = 0u;
    ctx->tp_gdn_u8.valid    = 0u;
    if (st->gdn_conv_vaddr) {
        memset((void *)(uintptr_t)st->gdn_conv_vaddr, 0,
               (size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * sizeof(float));
    }
    if (st->ple_conv_hist_vaddr) {
        memset((void *)(uintptr_t)st->ple_conv_hist_vaddr, 0,
               (size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * sizeof(float));
    }
    for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
        ctx->qsa_idx[s].ix_len   = 0u;
        ctx->qsa_idx[s].snap_len = 0u;
        memset(ctx->qsa_idx[s].ix_tail, 0, sizeof(ctx->qsa_idx[s].ix_tail));
        memset(ctx->qsa_idx[s].ix_tail_pos3d, 0, sizeof(ctx->qsa_idx[s].ix_tail_pos3d));
        ctx->qsa_idx[s].ix_tail_pos3d_valid = 0u;
        memset(ctx->qsa_idx[s].snap_tail_pos3d, 0, sizeof(ctx->qsa_idx[s].snap_tail_pos3d));
        ctx->qsa_idx[s].snap_tail_pos3d_valid = 0u;
        memset(ctx->qsa_idx[s].ix_dead, 0, sizeof(ctx->qsa_idx[s].ix_dead));
        memset(ctx->qsa_idx[s].ix_dead_bf16, 0, sizeof(ctx->qsa_idx[s].ix_dead_bf16));
        memset(ctx->qsa_idx[s].snap_dead_bf16, 0, sizeof(ctx->qsa_idx[s].snap_dead_bf16));
        for (uint32_t r = 0u; r < 4u; r++) ctx->qsa_idx[s].ext40_rec_blk[r] = 0xFFFFFFFFu;
        ctx->qsa_evicted_pages[s] = 0u;
    }
    if (ctx->df_ring_tags) {
        memset(ctx->df_ring_tags, 0, Q4_DF_RING_SIZE * sizeof(uint64_t));
    }
    q4_qsa_fp16_tail_invalidate_all(ctx);
    if (ctx->buf_r_mtp) {
        memset(ctx->buf_r_mtp, 0, 8192u * sizeof(float));
    }
    q4_vtcm_preload_drain(ctx);
    ctx->exp_cache_pinned_chdr  = NULL;
    ctx->exp_cache_pinned_slots = 0u;
    ctx->hmx_pcycles_acc        = 0ULL;
    ctx->shadow.active     = 0;
    ctx->shadow.batch_k    = 0u;
    ctx->shadow.is_tree    = 0u;
    ctx->shadow.captured_taps = 0u;
    ctx->shadow.saved_r_trunk = 0u;
    ctx->shadow.qsa_is_mr     = 0u;
    memset(&ctx->tree, 0, sizeof(ctx->tree));
    ctx->shadow_was_ref    = 0u;
    ctx->df2_mid_vocab_seen = 0u;
    ctx->df2_hi32k_seen     = 0u;
    q4_engine_frspec_reset_prompt(ctx);
    ctx->hc_pend_write      = 0u;
    ctx->d05_ema            = 4.0f;
    ctx->d05_active         = 1u;
    memset(ctx->d05_pending_early, 0, sizeof(ctx->d05_pending_early));
    ctx->d05_auto_skips     = 0u;
    ctx->d05_short_circuits = 0u;
    ctx->d05_cached_chdr    = NULL;
    ctx->d05_cached_mb      = NULL;
    ctx->df_mask_embd_valid = 0u;
    ctx->df_mask_embd_va    = 0ULL;
    ctx->df_mask_embd_id    = 0u;
    q4_dfly2_reset_state(ctx);
    ctx->host_abort_req     = 0u;
    ctx->tp_l1_ple_done     = 0u;
    ctx->tp_gdn_f16.valid   = 0u;
    ctx->tp_gdn_u8.valid    = 0u;
    return Q4_OK;
}

static inline uint32_t q4_kvp_evicted_pages_for_seq(const q4_kv_paging_desc_t *kvp,
                                                    uint32_t seq_len) {
    if (!kvp || seq_len == 0u) return 0u;
    const uint32_t rp = kvp->ring_cap_toks >> 6;
    uint32_t rw = (kvp->verify_runway_toks >= 64u) ? (kvp->verify_runway_toks >> 6) : 1u;
    if (rw >= rp) rw = 1u;
    const uint32_t hot_pages  = rp - rw;
    const uint32_t need_pages = (seq_len + 63u) >> 6;
    uint32_t ev = (need_pages > hot_pages) ? (need_pages - hot_pages) : 0u;
    const uint32_t max_ev = seq_len >> 6;
    if (ev > max_ev) ev = max_ev;
    return ev;
}

/* =========================================================================
 * BS-S1 / Wave-15B Whole-State Q4PC Prefix Cache Sync (Q4_OP_SYNC_STATE = 15)
 *   dir == 0 (Export DSP -> Host): flush DSP L2 across KV, GDN_STATE, PLE,
 *     copy df_ring_tags -> state->df_ring_tag_vaddr, pack Q4IX v2 BF16 into aux.
 *   dir == 1 (Import Host -> DSP): reset internal shadow/evict/idx metadata
 *     (WITHOUT zeroing host-written slabs!), invalidate DSP L2 across KV,
 *     GDN_STATE, PLE & aux, restore df_ring_tags, unpack Q4IX v1/v2 from aux,
 *     and restore 4KVP qsa_evicted_pages[] from restored seq_len / mtp_seq_len.
 * ========================================================================= */
int q4_engine_sync_state(q4_engine_ctx_t *ctx, uint32_t dir,
                         void *aux_ptr, size_t aux_cap, uint32_t *out_written) {
    if (out_written) *out_written = 0u;
    if (!ctx || !ctx->ready || !ctx->state) return Q4_ERR_NOT_INIT;
    if (dir > 1u) return Q4_ERR_INVALID_ARG;

    q4_state_desc_t *st = ctx->state;
    q4_tp_flush_pending(ctx, 0, NULL);
    q4_vtcm_preload_drain(ctx);

    /* Resolve active KV ring capacity (supports both flat KV and 4KVP paged 1M KV). */
    uint32_t rc = st->max_ctx_len;
    const q4_kv_paging_desc_t *kvp_active = NULL;
    if (st->qsa_k_idx_pending != 0ULL) {
        if (dir == 1u) {
            q4_dcache_invalidate((const void *)(uintptr_t)st->qsa_k_idx_pending,
                                 sizeof(q4_kv_paging_desc_t));
        }
        const q4_kv_paging_desc_t *kvp =
            (const q4_kv_paging_desc_t *)(uintptr_t)st->qsa_k_idx_pending;
        if (kvp->magic == Q4_KV_PAGING_MAGIC && kvp->version == Q4_KV_PAGING_VER &&
            kvp->ring_cap_toks >= 256u && (kvp->ring_cap_toks & 63u) == 0u) {
            rc = kvp->ring_cap_toks;
            if (kvp->logical_max_ctx >= kvp->ring_cap_toks) {
                kvp_active = kvp;
            }
        }
    }

    size_t kb = 1024u, vb = 1024u, sb = 0u;
    if (st->kv_format == Q4_KV_FMT_K8V4_G64) {
        kb = 512u; vb = 256u; sb = 32u;
    } else if (st->kv_format == Q4_KV_FMT_INT8_SYM) {
        kb = 512u; vb = 512u; sb = 32u;
    }

    const uint32_t sl  = (st->seq_len < rc)     ? st->seq_len     : rc;
    const uint32_t msl = (st->mtp_seq_len < rc) ? st->mtp_seq_len : rc;
    const size_t el = (st->gdn_state_dtype == 1u) ? 2u : 4u;
    const size_t gdn_layer_b = (size_t)Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * el;
    const size_t gdn_all_b   = (size_t)Q4_GDN_LAYERS * gdn_layer_b;
    const size_t gdn_conv_b  = (size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * sizeof(float);
    const size_t ple_conv_b  = (size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * sizeof(float);
    const size_t r_save_b    = (size_t)ctx->max_batch_k * 8192u * sizeof(float);
    const size_t df_kv_b     = (size_t)Q4_DF_LAYERS * 2u * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM * sizeof(uint16_t);
    const size_t df_tag_b    = (size_t)Q4_DF_RING_SIZE * sizeof(uint64_t);

    if (dir == 0u) {
        /* Export: flush dirty DSP L2 write-back lines so host DMA_BUF_IOCTL_SYNC sees exact state. */
        if (st->qsa_k_vaddr && sl > 0u) {
            const uint8_t *qk = (const uint8_t *)(uintptr_t)st->qsa_k_vaddr;
            const uint8_t *qv = (const uint8_t *)(uintptr_t)st->qsa_v_vaddr;
            const uint8_t *qs = (const uint8_t *)(uintptr_t)st->qsa_kv_scale_vaddr;
            for (uint32_t l = 0u; l < Q4_QSA_LAYERS; l++) {
                q4_dcache_clean(qk + (size_t)l * rc * kb, (size_t)sl * kb);
                if (qv) q4_dcache_clean(qv + (size_t)l * rc * vb, (size_t)sl * vb);
                if (sb && qs) q4_dcache_clean(qs + (size_t)l * rc * sb, (size_t)sl * sb);
            }
        }
        if (st->mtp_k_vaddr && msl > 0u) {
            q4_dcache_clean((const void *)(uintptr_t)st->mtp_k_vaddr, (size_t)msl * kb);
            if (st->mtp_v_vaddr) {
                q4_dcache_clean((const void *)(uintptr_t)st->mtp_v_vaddr, (size_t)msl * vb);
            }
            if (sb && st->mtp_kv_scale_vaddr) {
                q4_dcache_clean((const void *)(uintptr_t)st->mtp_kv_scale_vaddr, (size_t)msl * sb);
            }
        }
        if (st->qsa_k_idx_vaddr && rc > 0u) {
            size_t nb = (size_t)((rc >> 2) + 1u);
            q4_dcache_clean((const void *)(uintptr_t)st->qsa_k_idx_vaddr,
                            (size_t)Q4_QSA_LAYERS * nb * Q4_QSA_IDX_DIM * sizeof(float));
        }
        if (st->mtp_k_idx_vaddr && rc > 0u) {
            size_t nb = (size_t)((rc >> 2) + 1u);
            q4_dcache_clean((const void *)(uintptr_t)st->mtp_k_idx_vaddr,
                            nb * Q4_QSA_IDX_DIM * sizeof(float));
        }
        if (st->gdn_s_vaddr) {
            q4_deltanet_materialize_s_f32(ctx, 0x3FFFFFFFu);
            const uint8_t *gs = (const uint8_t *)(uintptr_t)st->gdn_s_vaddr;
            for (uint32_t g = 0u; g < Q4_GDN_LAYERS; g++) {
                const uint32_t gbit = 1u << g;
                if ((ctx->gdn_s_l2_dirty & gbit) ||
                    (st->gdn_state_dtype == 1u && !(ctx->gdn_s_dma_written & gbit))) {
                    q4_dcache_clean(gs + (size_t)g * gdn_layer_b, gdn_layer_b);
                }
            }
            ctx->gdn_s_l2_dirty = 0u;
        }
        if (st->gdn_conv_vaddr) {
            q4_dcache_clean((const void *)(uintptr_t)st->gdn_conv_vaddr, gdn_conv_b);
        }
        if (st->r_trunk_save_vaddr && r_save_b > 0u) {
            q4_dcache_clean((const void *)(uintptr_t)st->r_trunk_save_vaddr, r_save_b);
        }
        if (st->df_kv_ring_vaddr) {
            q4_dcache_clean((const void *)(uintptr_t)st->df_kv_ring_vaddr, df_kv_b);
        }
        if (st->df_ring_tag_vaddr && ctx->df_ring_tags) {
            memcpy((void *)(uintptr_t)st->df_ring_tag_vaddr, ctx->df_ring_tags, df_tag_b);
            q4_dcache_clean((const void *)(uintptr_t)st->df_ring_tag_vaddr, df_tag_b);
        }
        if (st->ple_conv_hist_vaddr) {
            q4_dcache_clean((const void *)(uintptr_t)st->ple_conv_hist_vaddr, ple_conv_b);
        }
        if (aux_ptr && aux_cap > 0u) {
            size_t w = q4_qsa_idx_pack_state(ctx, (uint8_t *)aux_ptr, aux_cap);
            if (w > 0u) {
                q4_dcache_clean(aux_ptr, w);
            }
            if (out_written) *out_written = (uint32_t)w;
        }
        return Q4_OK;
    }

    /* dir == 1u (Import Host -> DSP): reset ONLY internal DSP transient/metadata state
     * (NEVER memset host-written DDR slabs!), then INVALIDATE L2 across all imported slabs. */
    st->pending_verify_k    = 0u;
    if (st->df_epoch == 0u) st->df_epoch = 1u;
    ctx->shadow.active      = 0;
    ctx->shadow.batch_k     = 0u;
    ctx->shadow_was_ref     = 0u;
    ctx->hc_pend_write      = 0u;
    ctx->df2_mid_vocab_seen = 0u;
    ctx->df2_hi32k_seen     = 0u;
    q4_engine_frspec_reset_prompt(ctx);
    q4_dfly2_reset_state(ctx);
    ctx->gdn_s_l2_dirty     = 0u;
    ctx->gdn_s_dma_written  = 0u;
    ctx->gdn_s_f16_packed   = 0u;
    ctx->gdn_s_f16_banned   = 0u;
    ctx->tp_l1_ple_done     = 0u;
    ctx->tp_gdn_f16.valid   = 0u;
    ctx->tp_gdn_u8.valid    = 0u;
    ctx->tp_gdn_f16.valid   = 0u;
    ctx->tp_gdn_u8.valid    = 0u;
    for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
        ctx->qsa_idx[s].ix_len   = 0u;
        ctx->qsa_idx[s].snap_len = 0u;
        memset(ctx->qsa_idx[s].ix_tail, 0, sizeof(ctx->qsa_idx[s].ix_tail));
        memset(ctx->qsa_idx[s].ix_tail_pos3d, 0, sizeof(ctx->qsa_idx[s].ix_tail_pos3d));
        ctx->qsa_idx[s].ix_tail_pos3d_valid = 0u;
        memset(ctx->qsa_idx[s].snap_tail_pos3d, 0, sizeof(ctx->qsa_idx[s].snap_tail_pos3d));
        ctx->qsa_idx[s].snap_tail_pos3d_valid = 0u;
        memset(ctx->qsa_idx[s].ix_dead, 0, sizeof(ctx->qsa_idx[s].ix_dead));
        memset(ctx->qsa_idx[s].ix_dead_bf16, 0, sizeof(ctx->qsa_idx[s].ix_dead_bf16));
        memset(ctx->qsa_idx[s].snap_dead_bf16, 0, sizeof(ctx->qsa_idx[s].snap_dead_bf16));
        for (uint32_t r = 0u; r < 4u; r++) ctx->qsa_idx[s].ext40_rec_blk[r] = 0xFFFFFFFFu;
        ctx->qsa_evicted_pages[s] = 0u;
    }

    if (st->qsa_k_vaddr && sl > 0u) {
        const uint8_t *qk = (const uint8_t *)(uintptr_t)st->qsa_k_vaddr;
        const uint8_t *qv = (const uint8_t *)(uintptr_t)st->qsa_v_vaddr;
        const uint8_t *qs = (const uint8_t *)(uintptr_t)st->qsa_kv_scale_vaddr;
        for (uint32_t l = 0u; l < Q4_QSA_LAYERS; l++) {
            q4_dcache_invalidate(qk + (size_t)l * rc * kb, (size_t)sl * kb);
            if (qv) q4_dcache_invalidate(qv + (size_t)l * rc * vb, (size_t)sl * vb);
            if (sb && qs) q4_dcache_invalidate(qs + (size_t)l * rc * sb, (size_t)sl * sb);
        }
    }
    if (st->mtp_k_vaddr && msl > 0u) {
        q4_dcache_invalidate((const void *)(uintptr_t)st->mtp_k_vaddr, (size_t)msl * kb);
        if (st->mtp_v_vaddr) {
            q4_dcache_invalidate((const void *)(uintptr_t)st->mtp_v_vaddr, (size_t)msl * vb);
        }
        if (sb && st->mtp_kv_scale_vaddr) {
            q4_dcache_invalidate((const void *)(uintptr_t)st->mtp_kv_scale_vaddr, (size_t)msl * sb);
        }
    }
    if (st->qsa_k_idx_vaddr && rc > 0u) {
        size_t nb = (size_t)((rc >> 2) + 1u);
        q4_dcache_invalidate((const void *)(uintptr_t)st->qsa_k_idx_vaddr,
                             (size_t)Q4_QSA_LAYERS * nb * Q4_QSA_IDX_DIM * sizeof(float));
    }
    if (st->mtp_k_idx_vaddr && rc > 0u) {
        size_t nb = (size_t)((rc >> 2) + 1u);
        q4_dcache_invalidate((const void *)(uintptr_t)st->mtp_k_idx_vaddr,
                             nb * Q4_QSA_IDX_DIM * sizeof(float));
    }
    if (st->gdn_s_vaddr) {
        q4_dcache_invalidate((const void *)(uintptr_t)st->gdn_s_vaddr, gdn_all_b);
    }
    if (st->gdn_conv_vaddr) {
        q4_dcache_invalidate((const void *)(uintptr_t)st->gdn_conv_vaddr, gdn_conv_b);
    }
    if (st->r_trunk_save_vaddr && r_save_b > 0u) {
        q4_dcache_invalidate((const void *)(uintptr_t)st->r_trunk_save_vaddr, r_save_b);
    }
    if (st->df_kv_ring_vaddr) {
        q4_dcache_invalidate((const void *)(uintptr_t)st->df_kv_ring_vaddr, df_kv_b);
    }
    if (st->ple_conv_hist_vaddr) {
        q4_dcache_invalidate((const void *)(uintptr_t)st->ple_conv_hist_vaddr, ple_conv_b);
    }

    if (ctx->df_ring_tags) {
        if (st->df_ring_tag_vaddr) {
            q4_dcache_invalidate((const void *)(uintptr_t)st->df_ring_tag_vaddr, df_tag_b);
            memcpy(ctx->df_ring_tags, (const void *)(uintptr_t)st->df_ring_tag_vaddr, df_tag_b);
        } else {
            memset(ctx->df_ring_tags, 0, df_tag_b);
            if (st->df_ctx_len > 0u) {
                const uint64_t ep_hi = (uint64_t)st->df_epoch << 32;
                const uint32_t win_start = (st->df_ctx_len > Q4_DF_RING_SIZE)
                                         ? (st->df_ctx_len - Q4_DF_RING_SIZE) : 0u;
                for (uint32_t p = win_start; p < st->df_ctx_len; p++) {
                    ctx->df_ring_tags[p % Q4_DF_RING_SIZE] = ep_hi | (uint64_t)p;
                }
            }
        }
    }

    if (aux_ptr && aux_cap >= 16u) {
        q4_dcache_invalidate(aux_ptr, aux_cap);
        int urc = q4_qsa_idx_unpack_state(ctx, (const uint8_t *)aux_ptr, aux_cap);
        if (urc != Q4_OK) return urc;
    }
    q4_qsa_fp16_tail_invalidate_all(ctx);
    /* Wave-15B: Restore 4KVP qsa_evicted_pages[] from restored logical seq_len / mtp_seq_len
     * AFTER Q4IX unpack so spilled 1M KV resume aligns 100% with host cold-page spill! */
    if (kvp_active) {
        const uint32_t trunk_ev = q4_kvp_evicted_pages_for_seq(kvp_active, st->seq_len);
        const uint32_t mtp_ev   = q4_kvp_evicted_pages_for_seq(kvp_active, st->mtp_seq_len);
        for (uint32_t s = 0u; s < Q4_QSA_LAYERS; s++) {
            ctx->qsa_evicted_pages[s] = trunk_ev;
        }
        ctx->qsa_evicted_pages[Q4_QSA_LAYERS] = mtp_ev;
    }
    return Q4_OK;
}

/* =========================================================================
 * v2.0 BS-S1 DSP-Local Q4PC Multi-Slot Checkpoint (Q4_OP_Q4PC_SLOT_OP = 29)
 *   uDMA-streams GDN S + conv + PLE conv + QSA pending tails + DFlash2 ring
 *   to/from a 32-bit or 40-bit EXT_VA40 slot (0 B QSA KV copy when intact).
 * ========================================================================= */
static inline uint64_t q4_pc_align128(uint64_t v) {
    return (v + 127ULL) & ~127ULL;
}

static int q4_pc_slot_save_chunk(q4_engine_ctx_t *ctx, uint64_t dst_va64,
                                 const void *src_ddr, size_t nbytes, int clean_src) {
    if (nbytes == 0u) return Q4_OK;
    if (!src_ddr || dst_va64 == 0ULL) return Q4_ERR_INVALID_ARG;
#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
    if (clean_src) q4_dcache_clean(src_ddr, nbytes);
    if (dma && dma->udma_enabled && vtcm && vtcm->moe.expert_buf[0] &&
        vtcm->moe.expert_buf_bytes >= 65536u) {
        uint8_t *vbuf = vtcm->moe.expert_buf[0];
        uint32_t chunk = (vtcm->moe.expert_buf_bytes > 2097152u)
                       ? 2097152u : (vtcm->moe.expert_buf_bytes & ~127u);
        for (size_t off = 0u; off < nbytes; off += chunk) {
            uint32_t cb = (nbytes - off > chunk) ? chunk : (uint32_t)(nbytes - off);
            int rc = q4_dma_copy_async_1d(dma, 0u, vbuf, (const uint8_t *)src_ddr + off, cb, 1);
            if (rc != Q4_OK) return rc;
            (void)q4_dma_wait_all(dma);
            rc = q4_dma_store_async_1d_va64(dma, 0u, dst_va64 + (uint64_t)off, vbuf, cb, 1);
            if (rc != Q4_OK) return rc;
            (void)q4_dma_wait_all(dma);
        }
        return Q4_OK;
    }
    if (q4_va_is_ext40(dst_va64)) return Q4_ERR_DMA_FAULT;
    memcpy((void *)(uintptr_t)dst_va64, src_ddr, nbytes);
    q4_dcache_clean((const void *)(uintptr_t)dst_va64, nbytes);
    return Q4_OK;
#else
    (void)ctx; (void)clean_src;
    memcpy((void *)(uintptr_t)dst_va64, src_ddr, nbytes);
    return Q4_OK;
#endif
}

static int q4_pc_slot_restore_chunk(q4_engine_ctx_t *ctx, void *dst_ddr,
                                    uint64_t src_va64, size_t nbytes,
                                    int flush_before, int inv_after) {
    if (nbytes == 0u) return Q4_OK;
    if (!dst_ddr || src_va64 == 0ULL) return Q4_ERR_INVALID_ARG;
#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
    if (dma && dma->udma_enabled && vtcm && vtcm->moe.expert_buf[0] &&
        vtcm->moe.expert_buf_bytes >= 65536u) {
        if (flush_before) q4_dcache_flush_inv(dst_ddr, nbytes);
        uint8_t *vbuf = vtcm->moe.expert_buf[0];
        uint32_t chunk = (vtcm->moe.expert_buf_bytes > 2097152u)
                       ? 2097152u : (vtcm->moe.expert_buf_bytes & ~127u);
        for (size_t off = 0u; off < nbytes; off += chunk) {
            uint32_t cb = (nbytes - off > chunk) ? chunk : (uint32_t)(nbytes - off);
            int rc = q4_dma_copy_async_1d_va64(dma, 0u, vbuf, src_va64 + (uint64_t)off, cb, 1);
            if (rc != Q4_OK) return rc;
            (void)q4_dma_wait_all(dma);
            rc = q4_dma_copy_async_1d(dma, 0u, (uint8_t *)dst_ddr + off, vbuf, cb, 0);
            if (rc != Q4_OK) return rc;
            (void)q4_dma_wait_all(dma);
        }
        if (inv_after) q4_dcache_invalidate(dst_ddr, nbytes);
        return Q4_OK;
    }
    if (q4_va_is_ext40(src_va64)) return Q4_ERR_DMA_FAULT;
    q4_dcache_invalidate((const void *)(uintptr_t)src_va64, nbytes);
    memcpy(dst_ddr, (const void *)(uintptr_t)src_va64, nbytes);
    return Q4_OK;
#else
    (void)ctx; (void)flush_before; (void)inv_after;
    memcpy(dst_ddr, (const void *)(uintptr_t)src_va64, nbytes);
    return Q4_OK;
#endif
}

int q4_engine_q4pc_slot_op(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !ctx->state || !cmd || !cpl) return Q4_ERR_NOT_INIT;
    const uint32_t op       = (uint32_t)cmd->arg[0];
    const uint32_t slot_id  = (uint32_t)cmd->arg[1];
    const uint64_t slot_cap = cmd->arg[2];
    const uint64_t slot_va  = cmd->aux_vaddr;
    if (op > Q4_PC_SLOT_RESTORE || slot_id >= 2u ||
        slot_va == 0ULL || (slot_va & 127ULL) != 0ULL ||
        slot_cap < (uint64_t)sizeof(q4_pc_slot_hdr_t)) {
        return Q4_ERR_INVALID_ARG;
    }

    q4_state_desc_t *st = ctx->state;
    q4_tp_flush_pending(ctx, 0, NULL);
    q4_vtcm_preload_drain(ctx);

    const size_t el          = (st->gdn_state_dtype == 1u) ? 2u : 4u;
    const size_t gdn_layer_b = (size_t)Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * el;
    const uint32_t gdn_s_b    = st->gdn_s_vaddr         ? (uint32_t)((size_t)Q4_GDN_LAYERS * gdn_layer_b) : 0u;
    const uint32_t gdn_conv_b = st->gdn_conv_vaddr      ? (uint32_t)((size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * sizeof(float)) : 0u;
    const uint32_t ple_conv_b = st->ple_conv_hist_vaddr ? (uint32_t)((size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * sizeof(float)) : 0u;
    const uint32_t qsa_pend_b = (uint32_t)q4_qsa_idx_pending_bytes(ctx);
    const uint32_t df_kv_b    = st->df_kv_ring_vaddr    ? (uint32_t)((size_t)Q4_DF_LAYERS * 2u * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM * sizeof(uint16_t)) : 0u;
    const uint32_t df_tags_b  = (df_kv_b > 0u && ctx->df_ring_tags) ? (uint32_t)((size_t)Q4_DF_RING_SIZE * sizeof(uint64_t)) : 0u;

    if (op == Q4_PC_SLOT_SAVE) {
        const uint64_t off_gdn_s    = 128ULL;
        const uint64_t off_gdn_conv = off_gdn_s    + q4_pc_align128(gdn_s_b);
        const uint64_t off_ple_conv = off_gdn_conv + q4_pc_align128(gdn_conv_b);
        const uint64_t off_qsa_pend = off_ple_conv + q4_pc_align128(ple_conv_b);
        const uint64_t off_df_kv    = off_qsa_pend + q4_pc_align128(qsa_pend_b);
        const uint64_t off_df_tags  = off_df_kv    + q4_pc_align128(df_kv_b);
        const uint64_t total_b64    = off_df_tags  + q4_pc_align128(df_tags_b);
        if (total_b64 > slot_cap || total_b64 > 0xFFFFFFFFULL) return Q4_ERR_INVALID_ARG;

        int rc = Q4_OK;
        if (gdn_s_b > 0u) {
            q4_deltanet_materialize_s_f32(ctx, 0x3FFFFFFFu);
            const uint8_t *gs = (const uint8_t *)(uintptr_t)st->gdn_s_vaddr;
            for (uint32_t g = 0u; g < Q4_GDN_LAYERS; g++) {
                const uint32_t gbit = 1u << g;
                if ((ctx->gdn_s_l2_dirty & gbit) ||
                    (st->gdn_state_dtype == 1u && !(ctx->gdn_s_dma_written & gbit))) {
                    q4_dcache_clean(gs + (size_t)g * gdn_layer_b, gdn_layer_b);
                }
            }
            ctx->gdn_s_l2_dirty = 0u;
            rc = q4_pc_slot_save_chunk(ctx, slot_va + off_gdn_s, gs, gdn_s_b, 0);
            if (rc != Q4_OK) return rc;
        }
        if (gdn_conv_b > 0u) {
            rc = q4_pc_slot_save_chunk(ctx, slot_va + off_gdn_conv,
                                       (const void *)(uintptr_t)st->gdn_conv_vaddr, gdn_conv_b, 1);
            if (rc != Q4_OK) return rc;
        }
        if (ple_conv_b > 0u) {
            rc = q4_pc_slot_save_chunk(ctx, slot_va + off_ple_conv,
                                       (const void *)(uintptr_t)st->ple_conv_hist_vaddr, ple_conv_b, 1);
            if (rc != Q4_OK) return rc;
        }
        if (qsa_pend_b > 0u) {
            uint8_t *qbuf = (uint8_t *)q4_alloc_aligned(128u, qsa_pend_b);
            if (!qbuf) return Q4_ERR_INTERNAL;
            size_t pw = q4_qsa_idx_pack_pending(ctx, qbuf, qsa_pend_b);
            if (pw != qsa_pend_b) {
                free(qbuf);
                return Q4_ERR_INTERNAL;
            }
            rc = q4_pc_slot_save_chunk(ctx, slot_va + off_qsa_pend, qbuf, qsa_pend_b, 1);
            free(qbuf);
            if (rc != Q4_OK) return rc;
        }
        if (df_kv_b > 0u) {
            rc = q4_pc_slot_save_chunk(ctx, slot_va + off_df_kv,
                                       (const void *)(uintptr_t)st->df_kv_ring_vaddr, df_kv_b, 1);
            if (rc != Q4_OK) return rc;
        }
        if (df_tags_b > 0u) {
            rc = q4_pc_slot_save_chunk(ctx, slot_va + off_df_tags, ctx->df_ring_tags, df_tags_b, 1);
            if (rc != Q4_OK) return rc;
        }

        q4_pc_slot_hdr_t hdr __attribute__((aligned(128)));
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic       = Q4_PC_SLOT_MAGIC;
        hdr.ver         = Q4_PC_SLOT_VER;
        hdr.seq_len     = st->seq_len;
        hdr.mtp_seq_len = st->mtp_seq_len;
        hdr.df_ctx_len  = st->df_ctx_len;
        hdr.df_epoch    = st->df_epoch;
        hdr.gdn_s_b     = gdn_s_b;
        hdr.gdn_conv_b  = gdn_conv_b;
        hdr.ple_conv_b  = ple_conv_b;
        hdr.qsa_pend_b  = qsa_pend_b;
        hdr.df_kv_b     = df_kv_b;
        hdr.df_tags_b   = df_tags_b;
        hdr.total_b     = (uint32_t)total_b64;
        hdr.flags       = ((st->gdn_state_dtype == 1u) ? Q4_PC_SLOT_FLAG_GDN_F16 : 0u)
                        | ((df_kv_b > 0u) ? Q4_PC_SLOT_FLAG_HAS_DF : 0u);
        rc = q4_pc_slot_save_chunk(ctx, slot_va, &hdr, sizeof(hdr), 1);
        if (rc != Q4_OK) return rc;

        cpl->out_val[0]     = total_b64;
        cpl->out_seq_len    = st->seq_len;
        cpl->out_df_ctx_len = st->df_ctx_len;
        return Q4_OK;
    }

    /* Q4_PC_SLOT_RESTORE */
    q4_pc_slot_hdr_t hdr __attribute__((aligned(128)));
    memset(&hdr, 0, sizeof(hdr));
    int rc = q4_pc_slot_restore_chunk(ctx, &hdr, slot_va, sizeof(hdr), 1, 1);
    if (rc != Q4_OK) return rc;
    if (hdr.magic != Q4_PC_SLOT_MAGIC) return Q4_ERR_BAD_MAGIC;
    if (hdr.ver   != Q4_PC_SLOT_VER)   return Q4_ERR_BAD_MAGIC;
    if ((uint64_t)hdr.total_b < (uint64_t)sizeof(hdr) || (uint64_t)hdr.total_b > slot_cap) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t want_f16 = (st->gdn_state_dtype == 1u) ? 1u : 0u;
    const uint32_t got_f16  = (hdr.flags & Q4_PC_SLOT_FLAG_GDN_F16) ? 1u : 0u;
    if (got_f16 != want_f16 ||
        hdr.gdn_s_b != gdn_s_b || hdr.gdn_conv_b != gdn_conv_b ||
        hdr.ple_conv_b != ple_conv_b || hdr.qsa_pend_b > 131072u ||
        (hdr.df_kv_b != 0u && hdr.df_kv_b != df_kv_b) ||
        (hdr.df_tags_b != 0u && hdr.df_tags_b != df_tags_b)) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint64_t off_gdn_s    = 128ULL;
    const uint64_t off_gdn_conv = off_gdn_s    + q4_pc_align128(hdr.gdn_s_b);
    const uint64_t off_ple_conv = off_gdn_conv + q4_pc_align128(hdr.gdn_conv_b);
    const uint64_t off_qsa_pend = off_ple_conv + q4_pc_align128(hdr.ple_conv_b);
    const uint64_t off_df_kv    = off_qsa_pend + q4_pc_align128(hdr.qsa_pend_b);
    const uint64_t off_df_tags  = off_df_kv    + q4_pc_align128(hdr.df_kv_b);
    const uint64_t expect_tot   = off_df_tags  + q4_pc_align128(hdr.df_tags_b);
    if (expect_tot != (uint64_t)hdr.total_b) return Q4_ERR_INVALID_ARG;

    if (hdr.gdn_s_b > 0u) {
        uint8_t *gs = (uint8_t *)(uintptr_t)st->gdn_s_vaddr;
        for (uint32_t g = 0u; g < Q4_GDN_LAYERS; g++) {
            if (st->gdn_state_dtype == 1u || (ctx->gdn_s_l2_dirty & (1u << g))) {
                q4_dcache_flush_inv(gs + (size_t)g * gdn_layer_b, gdn_layer_b);
            }
        }
        rc = q4_pc_slot_restore_chunk(ctx, gs, slot_va + off_gdn_s, hdr.gdn_s_b,
                                      0, 0);
        if (rc != Q4_OK) return rc;
        ctx->gdn_s_l2_dirty    = 0u;
        ctx->gdn_s_f16_packed  = 0u;
        ctx->gdn_s_f16_banned  = 0u;
#ifdef __hexagon__
        ctx->gdn_s_dma_written = (st->gdn_state_dtype <= 1u) ? ((1u << Q4_GDN_LAYERS) - 1u) : 0u;
#else
        ctx->gdn_s_dma_written = 0u;
#endif
    }
    if (hdr.gdn_conv_b > 0u) {
        rc = q4_pc_slot_restore_chunk(ctx, (void *)(uintptr_t)st->gdn_conv_vaddr,
                                      slot_va + off_gdn_conv, hdr.gdn_conv_b, 1, 1);
        if (rc != Q4_OK) return rc;
    }
    if (hdr.ple_conv_b > 0u) {
        rc = q4_pc_slot_restore_chunk(ctx, (void *)(uintptr_t)st->ple_conv_hist_vaddr,
                                      slot_va + off_ple_conv, hdr.ple_conv_b, 1, 1);
        if (rc != Q4_OK) return rc;
    }
    if (hdr.qsa_pend_b > 0u) {
        const size_t qcap = (size_t)q4_pc_align128(hdr.qsa_pend_b);
        uint8_t *qbuf = (uint8_t *)q4_alloc_aligned(128u, qcap);
        if (!qbuf) return Q4_ERR_INTERNAL;
        rc = q4_pc_slot_restore_chunk(ctx, qbuf, slot_va + off_qsa_pend, hdr.qsa_pend_b, 1, 1);
        if (rc == Q4_OK) {
            rc = q4_qsa_idx_unpack_pending(ctx, qbuf, hdr.qsa_pend_b);
        }
        free(qbuf);
        if (rc != Q4_OK) return rc;
    }
    q4_qsa_fp16_tail_invalidate_all(ctx);
    if (hdr.df_kv_b > 0u) {
        rc = q4_pc_slot_restore_chunk(ctx, (void *)(uintptr_t)st->df_kv_ring_vaddr,
                                      slot_va + off_df_kv, hdr.df_kv_b, 1, 1);
        if (rc != Q4_OK) return rc;
    }
    if (hdr.df_tags_b > 0u) {
        rc = q4_pc_slot_restore_chunk(ctx, ctx->df_ring_tags,
                                      slot_va + off_df_tags, hdr.df_tags_b, 1, 1);
        if (rc != Q4_OK) return rc;
        if (st->df_ring_tag_vaddr) {
            memcpy((void *)(uintptr_t)st->df_ring_tag_vaddr, ctx->df_ring_tags, hdr.df_tags_b);
            q4_dcache_clean((const void *)(uintptr_t)st->df_ring_tag_vaddr, hdr.df_tags_b);
        }
    }

    st->seq_len             = hdr.seq_len;
    st->mtp_seq_len         = hdr.mtp_seq_len;
    st->df_ctx_len          = hdr.df_ctx_len;
    st->df_epoch            = hdr.df_epoch ? hdr.df_epoch : 1u;
    st->pending_verify_k    = 0u;
    ctx->shadow.active      = 0;
    ctx->shadow.batch_k     = 0u;
    ctx->shadow_was_ref     = 0u;
    ctx->hc_pend_write      = 0u;
    ctx->df2_mid_vocab_seen = 0u;
    ctx->df2_hi32k_seen     = 0u;
    q4_engine_frspec_reset_prompt(ctx);
    q4_dfly2_reset_state(ctx);
    ctx->tp_l1_ple_done     = 0u;
    ctx->tp_gdn_f16.valid   = 0u;
    ctx->tp_gdn_u8.valid    = 0u;

    if (st->qsa_k_idx_pending != 0ULL) {
        const q4_kv_paging_desc_t *kvp =
            (const q4_kv_paging_desc_t *)(uintptr_t)st->qsa_k_idx_pending;
        if (kvp->magic == Q4_KV_PAGING_MAGIC && kvp->version == Q4_KV_PAGING_VER &&
            kvp->ring_cap_toks >= 256u && (kvp->ring_cap_toks & 63u) == 0u &&
            kvp->logical_max_ctx >= kvp->ring_cap_toks) {
            const uint32_t trunk_ev = q4_kvp_evicted_pages_for_seq(kvp, st->seq_len);
            const uint32_t mtp_ev   = q4_kvp_evicted_pages_for_seq(kvp, st->mtp_seq_len);
            for (uint32_t s = 0u; s < Q4_QSA_LAYERS; s++) ctx->qsa_evicted_pages[s] = trunk_ev;
            ctx->qsa_evicted_pages[Q4_QSA_LAYERS] = mtp_ev;
        }
    }

    cpl->out_val[0]     = (uint64_t)hdr.total_b;
    cpl->out_seq_len    = st->seq_len;
    cpl->out_df_ctx_len = st->df_ctx_len;
    return Q4_OK;
}

/* =========================================================================
 * Layer-1 PLE / 20.48B Engram Module (dilation=3, kernel=4, state_len=9)
 * ========================================================================= */

static void q4_ple_commit_hist(float *ple_hist, const float *normd, uint32_t n_keep) {
    if (!ple_hist || !normd || n_keep == 0u) return;
    const uint32_t C = Q4_GDN_QKV_DIM; /* 8192 */
    if (n_keep >= Q4_PLE_CONV_HIST) {
        uint32_t src_off = n_keep - Q4_PLE_CONV_HIST;
        memcpy(ple_hist, normd + (size_t)src_off * C,
               (size_t)Q4_PLE_CONV_HIST * C * sizeof(float));
    } else {
        uint32_t keep_old = Q4_PLE_CONV_HIST - n_keep;
        memmove(ple_hist, ple_hist + (size_t)n_keep * C,
                (size_t)keep_old * C * sizeof(float));
        memcpy(ple_hist + (size_t)keep_old * C, normd,
               (size_t)n_keep * C * sizeof(float));
    }
}

static void q4_ple_commit_hist_path(float *ple_hist, const float *normd,
                                    uint32_t n_keep, const uint8_t *win_path) {
    if (!win_path) {
        q4_ple_commit_hist(ple_hist, normd, n_keep);
        return;
    }
    if (!ple_hist || !normd || n_keep == 0u) return;
    const uint32_t C = Q4_GDN_QKV_DIM; /* 8192 */
    if (n_keep >= Q4_PLE_CONV_HIST) {
        const uint32_t src_off = n_keep - Q4_PLE_CONV_HIST;
        for (uint32_t i = 0u; i < Q4_PLE_CONV_HIST; i++) {
            memcpy(ple_hist + (size_t)i * C,
                   normd + (size_t)win_path[src_off + i] * C, C * sizeof(float));
        }
    } else {
        const uint32_t keep_old = Q4_PLE_CONV_HIST - n_keep;
        memmove(ple_hist, ple_hist + (size_t)n_keep * C,
                (size_t)keep_old * C * sizeof(float));
        for (uint32_t i = 0u; i < n_keep; i++) {
            memcpy(ple_hist + (size_t)(keep_old + i) * C,
                   normd + (size_t)win_path[i] * C, C * sizeof(float));
        }
    }
}

typedef struct {
    q4_engine_ctx_t *ctx;
    const float     *R;
    float           *k_raw;
    const float     *val;
    float           *gated;
    float           *normd;
    const float     *nk;
    const float     *nq;
    const float     *nc;
    uint32_t         batch_k;
    float            eps;
    float            inv_sq;
    int              p1_nk;
    int              p1_nq;
    int              p1_nc;
    int              use_ref;
    float            gate_last[4];
} q4_ple_norm_gate_job_t;

static void q4_ple_norm_gate_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_ple_norm_gate_job_t *j = (q4_ple_norm_gate_job_t *)arg;
    float *qry = (j->ctx->worker_dq && nw > 1u)
               ? (j->ctx->worker_dq + (size_t)wid * 12288u)
               : j->ctx->buf_hn;
    for (uint32_t t = wid; t < j->batch_k; t += nw) {
        float       *kt = j->k_raw + (size_t)t * 8192u;
        const float *ht = j->R     + (size_t)t * 8192u;
        q4_grouped_rms_norm_f32(kt,  kt, j->nk, 4u, 2048u, j->eps, j->p1_nk, j->use_ref);
        q4_grouped_rms_norm_f32(qry, ht, j->nq, 4u, 2048u, j->eps, j->p1_nq, j->use_ref);

        float g[4];
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float *kc = kt  + (size_t)c * 2048u;
            const float *qc = qry + (size_t)c * 2048u;
            float dot = 0.0f;
#ifdef __hexagon__
            if (!j->use_ref && (((uintptr_t)kc | (uintptr_t)qc) & 127u) == 0u) {
                dot = q4_hvx_dot_f32_f32_v81(kc, qc, 2048u);
            } else
#endif
            for (uint32_t d = 0u; d < 2048u; ++d) dot += kc[d] * qc[d];
            const float s   = dot * j->inv_sq;
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            g[c] = q4_sigmoid_f32(sgn * mag);
            if (t + 1u == j->batch_k) j->gate_last[c] = g[c];
        }
        const float *vt = j->val   + (size_t)t * 2048u;
        float       *gt = j->gated + (size_t)t * 8192u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float gc = g[c];
            float *gtc = gt + (size_t)c * 2048u;
#ifdef __hexagon__
            if (!j->use_ref && (((uintptr_t)vt | (uintptr_t)gtc) & 127u) == 0u) {
                uint32_t gu;
                memcpy(&gu, &gc, 4u);
                const HVX_Vector vg = Q6_V_vsplat_R((int32_t)gu);
                const HVX_Vector *sv = (const HVX_Vector *)vt;
                HVX_Vector       *dv = (HVX_Vector *)gtc;
                for (uint32_t vi = 0u; vi < 64u; ++vi) {
                    dv[vi] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv[vi], vg));
                }
            } else
#endif
            for (uint32_t d = 0u; d < 2048u; ++d) gtc[d] = vt[d] * gc;
        }
        q4_grouped_rms_norm_f32(j->normd + (size_t)t * 8192u, gt, j->nc, 4u, 2048u,
                                j->eps, j->p1_nc, j->use_ref);
    }
}

/* Wave 3C (P3): Per-stream contiguous PLE gate worker (eliminates 64 MiB 32 KiB-strided k_raw!) */
typedef struct {
    q4_engine_ctx_t *ctx;
    const float     *R;
    float           *k_stream;  /* [s_tok, 2048] contiguous! */
    float           *g_all;     /* [s_tok, 4] */
    const float     *nk_c;      /* 2048 or NULL */
    const float     *nq_c;      /* 2048 or NULL */
    uint32_t         s_tok;
    uint32_t         stream_c;
    float            eps;
    float            inv_sq;
    int              p1_nk;
    int              p1_nq;
    int              use_ref;
} q4_ple_stream_gate_job_t;

static void q4_ple_stream_gate_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_ple_stream_gate_job_t *j = (q4_ple_stream_gate_job_t *)arg;
    float *qry = (j->ctx->worker_dq && nw > 1u)
               ? (j->ctx->worker_dq + (size_t)wid * 12288u)
               : j->ctx->buf_hn;
    const size_t c_off = (size_t)j->stream_c * 2048u;
    for (uint32_t t = wid; t < j->s_tok; t += nw) {
        float       *kc = j->k_stream + (size_t)t * 2048u;
        const float *hc = j->R        + (size_t)t * 8192u + c_off;
        q4_grouped_rms_norm_f32(kc,  kc, j->nk_c, 1u, 2048u, j->eps, j->p1_nk, j->use_ref);
        q4_grouped_rms_norm_f32(qry, hc, j->nq_c, 1u, 2048u, j->eps, j->p1_nq, j->use_ref);
        float dot = 0.0f;
#ifdef __hexagon__
        if (!j->use_ref && (((uintptr_t)kc | (uintptr_t)qry) & 127u) == 0u) {
            dot = q4_hvx_dot_f32_f32_v81(kc, qry, 2048u);
        } else
#endif
        for (uint32_t d = 0u; d < 2048u; ++d) dot += kc[d] * qry[d];
        const float s   = dot * j->inv_sq;
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        j->g_all[(size_t)t * 4u + j->stream_c] = q4_sigmoid_f32(sgn * mag);
    }
}

/* Wave 3C (P3): L2-hot 64-tok gated + RMSNorm worker (eliminates 128 MiB gated DDR!). */
typedef struct {
    const float *val;       /* [batch_k, 2048] */
    const float *g_ck;      /* [batch_k, 4] */
    float       *gated;     /* [batch_k, 8192] fixed L2-hot 2 MiB */
    float       *normd;     /* [batch_k, 8192] fixed L2-hot 2 MiB */
    const float *nc;
    uint32_t     batch_k;
    float        eps;
    int          p1_nc;
    int          use_ref;
} q4_ple_apply_gate_job_t;

static void q4_ple_apply_gate_norm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_ple_apply_gate_job_t *j = (const q4_ple_apply_gate_job_t *)arg;
    for (uint32_t t = wid; t < j->batch_k; t += nw) {
        const float *vt = j->val   + (size_t)t * 2048u;
        const float *g  = j->g_ck  + (size_t)t * 4u;
        float       *gt = j->gated + (size_t)t * 8192u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float gc = g[c];
            float *gtc = gt + (size_t)c * 2048u;
#ifdef __hexagon__
            if (!j->use_ref && (((uintptr_t)vt | (uintptr_t)gtc) & 127u) == 0u) {
                uint32_t gu;
                memcpy(&gu, &gc, 4u);
                const HVX_Vector vg = Q6_V_vsplat_R((int32_t)gu);
                const HVX_Vector *sv = (const HVX_Vector *)vt;
                HVX_Vector       *dv = (HVX_Vector *)gtc;
                for (uint32_t vi = 0u; vi < 64u; ++vi) {
                    dv[vi] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv[vi], vg));
                }
            } else
#endif
            for (uint32_t d = 0u; d < 2048u; ++d) gtc[d] = vt[d] * gc;
        }
        q4_grouped_rms_norm_f32(j->normd + (size_t)t * 8192u, gt, j->nc, 4u, 2048u,
                                j->eps, j->p1_nc, j->use_ref);
    }
}

#ifdef __hexagon__
/* Wave 3C-1B (P3): Single sequential 8T pass computing q_eff[t,c] = RMSNorm(R[t,c], nq) * nk_eff! */
typedef struct {
    q4_engine_ctx_t *ctx;
    const float     *R;         /* [s_tok, 8192] */
    uint16_t        *q_eff_f16; /* [4][s_tok][2048] stream-major FP16 q_eff (32 MiB, 0 32K conflicts!) */
    const float     *nq_eff;    /* [8192] effective (already +1 if p1_nq) */
    const float     *nk_eff;    /* [8192] effective (already +1 if p1_nk), or NULL if unit */
    uint32_t         s_tok;
    float            eps;
} q4_ple_qeff_job_t;

static void q4_ple_qeff_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_ple_qeff_job_t *j = (const q4_ple_qeff_job_t *)arg;
    const float inv_2k = 1.0f / 2048.0f;
    float *l1_q = j->ctx->worker_dq + (size_t)wid * 12288u; /* 8 KiB L1D-hot [2048] */
    for (uint32_t t = wid; t < j->s_tok; t += nw) {
        const float *rt = j->R + (size_t)t * 8192u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float *src = rt + (size_t)c * 2048u;
            q4_hvx_rmsnorm_f32_v81(l1_q, src, j->nq_eff + (size_t)c * 2048u, 2048u, inv_2k, j->eps);
            if (j->nk_eff) {
                const HVX_Vector *nkv = (const HVX_Vector *)(j->nk_eff + (size_t)c * 2048u);
                HVX_Vector       *dv  = (HVX_Vector *)l1_q;
                for (uint32_t vi = 0u; vi < 64u; ++vi) {
                    dv[vi] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv[vi], nkv[vi]));
                }
            }
            uint16_t *dst16 = j->q_eff_f16 + ((size_t)c * j->s_tok + t) * 2048u;
            q4_hvx_f32_to_f16_v81(l1_q, dst16, 2048u);
        }
    }
}
#endif

/* Wave 3C-1B (P3): Single-dispatch L2-hot ck=16 fused gate+RMSNorm+conv4+SiLU+res worker!
 * Keeps gated_l (512 KiB) + ping-pong normd_ring[0..1] (2x512 KiB) = 1.50 MiB 100% L2-hot
 * with 0 per-chunk ple_hist copies and 1 pool dispatch across all s_tok! */
typedef struct __attribute__((aligned(64))) {
    float             *R;            /* [s_tok, 8192] */
    const float       *val;          /* [s_tok, 2048] */
    const float       *g_all;        /* [s_tok, 4] */
    float             *gated_l;      /* [ck_conv, 8192] (512 KiB) */
    float             *normd_ring[2];/* 2 x [ck_conv, 8192] (1.00 MiB) */
    const float       *ple_hist;     /* [9, 8192] initial history or NULL */
    const float       *nc;           /* [8192] or NULL */
    const float       *kw;           /* [8192, 4] or NULL */
    float             *conv_last;    /* [8192] */
    uint32_t           s_tok;
    uint32_t           ck_conv;      /* 16 (always >= 9!) */
    float              eps;
    int                p1_nc;
    int                use_ref;
    q4_submk_barrier_t bar;
} q4_ple_fused_conv_job_t;

static void q4_ple_fused_conv_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_ple_fused_conv_job_t *j = (q4_ple_fused_conv_job_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t ck_conv = j->ck_conv;
    uint32_t seq = 0u;

    for (uint32_t ci = 0u, off = 0u; off < j->s_tok; ++ci, off += ck_conv) {
        const uint32_t ck          = (j->s_tok - off > ck_conv) ? ck_conv : (j->s_tok - off);
        float         *cur_normd   = j->normd_ring[ci & 1u];
        const float   *prev_normd  = j->normd_ring[(ci ^ 1u) & 1u];

        /* Phase 1: gated_l[t] = val[off+t] * g_all[off+t] -> cur_normd[t] = RMSNorm(gated_l[t]) */
        for (uint32_t t = wid; t < ck; t += nw) {
            const float *vt = j->val   + (size_t)(off + t) * 2048u;
            const float *g  = j->g_all + (size_t)(off + t) * 4u;
            float       *gt = j->gated_l + (size_t)t * 8192u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float gc = g[c];
                float *gtc = gt + (size_t)c * 2048u;
#ifdef __hexagon__
                if (!j->use_ref && (((uintptr_t)vt | (uintptr_t)gtc) & 127u) == 0u) {
                    uint32_t gu;
                    memcpy(&gu, &gc, 4u);
                    const HVX_Vector vg = Q6_V_vsplat_R((int32_t)gu);
                    const HVX_Vector *sv = (const HVX_Vector *)vt;
                    HVX_Vector       *dv = (HVX_Vector *)gtc;
                    for (uint32_t vi = 0u; vi < 64u; ++vi) {
                        dv[vi] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv[vi], vg));
                    }
                } else
#endif
                for (uint32_t d = 0u; d < 2048u; ++d) gtc[d] = vt[d] * gc;
            }
            q4_grouped_rms_norm_f32(cur_normd + (size_t)t * 8192u, gt, j->nc, 4u, 2048u,
                                    j->eps, j->p1_nc, j->use_ref);
        }
        if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;

        /* Phase 2: dilated conv4 (taps t-9, t-6, t-3, t) + SiLU + residual into R! */
        for (uint32_t t = wid; t < ck; t += nw) {
            float       *rt = j->R       + (size_t)(off + t) * 8192u;
            const float *gt = j->gated_l + (size_t)t * 8192u;
            const float *taps[4];
            for (int k = 0; k < 4; ++k) {
                const int p = (int)t - 9 + 3 * k;
                if (p >= 0) {
                    taps[k] = cur_normd + (size_t)p * 8192u;
                } else if (ci > 0u) {
                    taps[k] = prev_normd + (size_t)((int)ck_conv + p) * 8192u;
                } else if (j->ple_hist) {
                    taps[k] = j->ple_hist + (size_t)(9 + p) * 8192u;
                } else {
                    taps[k] = NULL;
                }
            }
            const int is_last = (off + t + 1u == j->s_tok) ? 1 : 0;
#ifdef __hexagon__
            if (!j->use_ref && j->kw) {
                q4_hvx_ple_conv4_silu_res_f32_v81(rt, gt, j->kw, taps,
                                                  is_last ? j->conv_last : NULL, 8192u);
            } else
#endif
            for (uint32_t ch = 0u; ch < 8192u; ++ch) {
                float acc = 0.0f;
                if (j->kw) {
                    const float *kc = j->kw + (size_t)ch * 4u;
                    if (taps[0]) acc += kc[0] * taps[0][ch];
                    if (taps[1]) acc += kc[1] * taps[1][ch];
                    if (taps[2]) acc += kc[2] * taps[2][ch];
                    if (taps[3]) acc += kc[3] * taps[3][ch];
                }
                const float co = q4_silu_f32(acc);
                if (is_last) j->conv_last[ch] = acc;
                rt[ch] = rt[ch] + gt[ch] + co;
            }
        }
        if (off + ck < j->s_tok && n_other > 0u) {
            if (q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
        }
    }
}

typedef struct {
    const q4_engine_ctx_t *ctx;
    float                 *R;
    const float           *gated;
    const float           *normd;
    const float           *ple_hist;
    const float           *kw;
    float                 *conv_last;
    uint32_t               batch_k;
    int                    tree_active;
    int                    use_ref;
} q4_ple_conv_job_t;

static void q4_ple_conv_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_ple_conv_job_t *j = (const q4_ple_conv_job_t *)arg;
    for (uint32_t t = wid; t < j->batch_k; t += nw) {
        float       *rt = j->R     + (size_t)t * 8192u;
        const float *gt = j->gated + (size_t)t * 8192u;
        const float *taps[4];
        if (j->tree_active) {
            static const uint8_t lag_idx[3] = { 8u, 5u, 2u };
            for (int k = 0; k < 3; ++k) {
                const int8_t a = j->ctx->tree.anc[t][lag_idx[k]];
                if (a >= 0) {
                    taps[k] = j->normd + (size_t)a * 8192u;
                } else if (j->ple_hist && (9 + (int)a) >= 0) {
                    taps[k] = j->ple_hist + (size_t)(9 + (int)a) * 8192u;
                } else {
                    taps[k] = NULL;
                }
            }
            taps[3] = j->normd + (size_t)t * 8192u;
        } else {
            for (int k = 0; k < 4; ++k) {
                const int p = (int)t - 9 + 3 * k;
                if (p >= 0) {
                    taps[k] = j->normd + (size_t)p * 8192u;
                } else if (j->ple_hist) {
                    taps[k] = j->ple_hist + (size_t)(9 + p) * 8192u;
                } else {
                    taps[k] = NULL;
                }
            }
        }
#ifdef __hexagon__
        if (!j->use_ref && j->kw) {
            q4_hvx_ple_conv4_silu_res_f32_v81(rt, gt, j->kw, taps,
                                              (t + 1u == j->batch_k) ? j->conv_last : NULL, 8192u);
        } else
#endif
        for (uint32_t ch = 0u; ch < 8192u; ++ch) {
            float acc = 0.0f;
            if (j->kw) {
                const float *kc = j->kw + (size_t)ch * 4u;
                if (taps[0]) acc += kc[0] * taps[0][ch];
                if (taps[1]) acc += kc[1] * taps[1][ch];
                if (taps[2]) acc += kc[2] * taps[2][ch];
                if (taps[3]) acc += kc[3] * taps[3][ch];
            }
            const float co = q4_silu_f32(acc);
            if (t + 1u == j->batch_k) j->conv_last[ch] = acc;
            rt[ch] = rt[ch] + gt[ch] + co;
        }
    }
}

typedef struct {
    const uint16_t *src_bf16;
    float          *dst_f32;
    uint32_t        s_tok;
    int             use_ref;
} q4_bf16_to_f32_job_t;

static void q4_bf16_to_f32_2048_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_bf16_to_f32_job_t *j = (const q4_bf16_to_f32_job_t *)arg;
    for (uint32_t t = wid; t < j->s_tok; t += nw) {
        const uint16_t *s = j->src_bf16 + (size_t)t * Q4_HIDDEN_SIZE;
        float          *d = j->dst_f32  + (size_t)t * Q4_HIDDEN_SIZE;
#ifdef __hexagon__
        if (!j->use_ref && (((uintptr_t)s | (uintptr_t)d) & 127u) == 0u) {
            for (uint32_t o = 0u; o < Q4_HIDDEN_SIZE; o += 256u) {
                q4_hvx_bf16_to_f32_256_v81(s + o, d + o);
            }
        } else
#endif
        for (uint32_t o = 0u; o < Q4_HIDDEN_SIZE; ++o) d[o] = q4_bf16_to_f32_bits(s[o]);
    }
}

static void q4_ple_layer1_epilogue_chunk(q4_engine_ctx_t *ctx, float *R, uint32_t batch_k,
                                         float *k_raw, const float *val,
                                         float *gated, float *normd,
                                         const float *nk, const float *nq, const float *nc,
                                         const float *kw, int p1_nk, int p1_nq, int p1_nc,
                                         uint32_t step_flags, int emit_dbg) {
    const float eps     = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const int   use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const uint32_t nw   = q4_session_n_workers(ctx->sess);

    q4_ple_norm_gate_job_t ngj;
    memset(&ngj, 0, sizeof(ngj));
    ngj.ctx     = ctx;
    ngj.R       = R;
    ngj.k_raw   = k_raw;
    ngj.val     = val;
    ngj.gated   = gated;
    ngj.normd   = normd;
    ngj.nk      = nk;
    ngj.nq      = nq;
    ngj.nc      = nc;
    ngj.batch_k = batch_k;
    ngj.eps     = eps;
    ngj.inv_sq  = 1.0f / sqrtf((float)Q4_HIDDEN_SIZE);
    ngj.p1_nk   = p1_nk;
    ngj.p1_nq   = p1_nq;
    ngj.p1_nc   = p1_nc;
    ngj.use_ref = use_ref;
    if (batch_k > 1u && nw > 1u && ctx->worker_dq) {
        q4_pool_dispatch(ctx->sess, q4_ple_norm_gate_worker, &ngj);
    } else {
        q4_ple_norm_gate_worker(&ngj, 0u, 1u);
    }
    if (emit_dbg) {
        q4_dbg_emit(ctx, 0u, Q4_PLE_LAYER_ID, "layer1_ple_gate",
                    ngj.gate_last, sizeof(ngj.gate_last));
    }

    float *ple_hist = ctx->state->ple_conv_hist_vaddr
                    ? (float *)(uintptr_t)ctx->state->ple_conv_hist_vaddr : NULL;
    float *conv_last = ctx->buf_hc_u;
    const int tree_active = (ctx->tree.active && (step_flags & Q4_STEP_FLAG_VERIFY_NOMUT) &&
                             batch_k == (uint32_t)ctx->tree.k && batch_k <= 8u) ? 1 : 0;

    q4_ple_conv_job_t cj;
    cj.ctx         = ctx;
    cj.R           = R;
    cj.gated       = gated;
    cj.normd       = normd;
    cj.ple_hist    = ple_hist;
    cj.kw          = kw;
    cj.conv_last   = conv_last;
    cj.batch_k     = batch_k;
    cj.tree_active = tree_active;
    cj.use_ref     = use_ref;
    if (batch_k > 1u && nw > 1u) {
        q4_pool_dispatch(ctx->sess, q4_ple_conv_worker, &cj);
    } else {
        q4_ple_conv_worker(&cj, 0u, 1u);
    }

    if (emit_dbg) {
        q4_dbg_emit(ctx, 0u, Q4_PLE_LAYER_ID, "layer1_ple_conv", conv_last, 8192u * sizeof(float));
        q4_dbg_emit(ctx, Q4_DBG_POST_PLE, Q4_PLE_LAYER_ID, "layer1_ple_out",
                    R + (size_t)(batch_k - 1u) * 8192u, 8192u * sizeof(float));
    }

    if (step_flags & Q4_STEP_FLAG_VERIFY_NOMUT) {
        if (ctx->shadow.ple_normd) {
            memcpy(ctx->shadow.ple_normd, normd, (size_t)batch_k * 8192u * sizeof(float));
        }
    } else if (ple_hist) {
        q4_ple_commit_hist(ple_hist, normd, batch_k);
    }
}

static void q4_ple_layer1_forward(q4_engine_ctx_t *ctx, float *R, uint32_t batch_k,
                                  const float *ple_emb, uint32_t step_flags, q4_prof_t *prof) {
    const q4_tensor_view_t *w_key   = &ctx->layer_t[Q4_PLE_LAYER_ID][Q4_TID_PLE_KEY];
    const q4_tensor_view_t *w_val   = &ctx->layer_t[Q4_PLE_LAYER_ID][Q4_TID_PLE_VALUE];
    const q4_tensor_view_t *w_nkey  = &ctx->layer_t[Q4_PLE_LAYER_ID][Q4_TID_PLE_NORM_KEY];
    const q4_tensor_view_t *w_nqry  = &ctx->layer_t[Q4_PLE_LAYER_ID][Q4_TID_PLE_NORM_QUERY];
    const q4_tensor_view_t *w_nconv = &ctx->layer_t[Q4_PLE_LAYER_ID][Q4_TID_PLE_NORM_CONV];
    const q4_tensor_view_t *w_conv  = &ctx->layer_t[Q4_PLE_LAYER_ID][Q4_TID_PLE_CONV1D];
    if (!w_key->data || !w_val->data || !ple_emb) return;

    uint64_t c0 = q4_read_pcycles();
    float *k_raw = ctx->buf_tmp_a; /* [K, 8192] */
    float *val   = ctx->buf_mixed; /* [K, 2048] */
    float *normd = ctx->buf_tmp_b; /* [K, 8192] */
    float *gated = ctx->buf_qkvz;  /* [K, 8192] */

    q4_linear_f32(ctx, w_key, ple_emb, batch_k, 0u, 8192u, step_flags, k_raw, 8192u);
    q4_linear_f32(ctx, w_val, ple_emb, batch_k, 0u, 2048u, step_flags, val,   2048u);

    const float *nk = (w_nkey->data  && w_nkey->qtype  == Q4_QT_F32) ? (const float *)w_nkey->data  : NULL;
    const float *nq = (w_nqry->data  && w_nqry->qtype  == Q4_QT_F32) ? (const float *)w_nqry->data  : NULL;
    const float *nc = (w_nconv->data && w_nconv->qtype == Q4_QT_F32) ? (const float *)w_nconv->data : NULL;
    const float *kw = (w_conv->data  && w_conv->qtype  == Q4_QT_F32) ? (const float *)w_conv->data  : NULL;
    float *kw_alloc = NULL;
    if (!kw && w_conv->data) {
        kw_alloc = (float *)malloc(4u * 8192u * sizeof(float));
        if (kw_alloc) {
            q4_tensor_load_f32(w_conv, kw_alloc, 4u * 8192u);
            kw = kw_alloc;
        }
    }

    q4_ple_layer1_epilogue_chunk(ctx, R, batch_k, k_raw, val, gated, normd,
                                 nk, nq, nc, kw,
                                 q4_is_norm_plus_one(ctx, w_nkey),
                                 q4_is_norm_plus_one(ctx, w_nqry),
                                 q4_is_norm_plus_one(ctx, w_nconv),
                                 step_flags, 1);

    free(kw_alloc);
    if (prof) prof->ple_pcycles += q4_read_pcycles() - c0;
}

/* =========================================================================
 * LM Head + Top-16 / Argmax Helper
 * ========================================================================= */

static void q4_extract_topk_row_masked(const float *row, uint32_t vocab,
                                       uint32_t *argmax_out,
                                       uint32_t *top16_ids, float *top16_vals,
                                       int use_ref, const uint64_t *gmask) {
    (void)use_ref;
    float best_v = -FLT_MAX;
    uint32_t best_id = 0u;
    int has_best = 0;
    if (!top16_ids || !top16_vals) {
#ifdef __hexagon__
        if (!use_ref && !gmask) {
            uint32_t n32 = vocab & ~31u;
            if (n32 >= 32u) {
                best_id = q4_hvx_argmax_f32_v81(row, n32);
                best_v  = row[best_id];
                if (isnan(best_v)) { best_v = -FLT_MAX; best_id = 0u; }
                else has_best = 1;
            }
            for (uint32_t v = n32; v < vocab; v++) {
                float x = row[v];
                if (!isnan(x) && (!has_best || x > best_v)) { best_v = x; best_id = v; has_best = 1; }
            }
        } else
#endif
        for (uint32_t v = 0u; v < vocab; v++) {
            if (gmask && !q4_gmask_allow(gmask, v)) continue;
            float x = row[v];
            if (!isnan(x) && (!has_best || x > best_v || (x == best_v && v < best_id))) {
                best_v = x; best_id = v; has_best = 1;
            }
        }
        if (argmax_out) *argmax_out = best_id;
        return;
    }
    float vals[16];
    uint32_t ids[16];
    for (uint32_t i = 0u; i < 16u; i++) { vals[i] = -FLT_MAX; ids[i] = 0xFFFFFFFFu; }
    for (uint32_t v = 0u; v < vocab; v++) {
        if (gmask && !q4_gmask_allow(gmask, v)) continue;
        float x = row[v];
        if (isnan(x)) continue;
        if (!has_best || x > best_v || (x == best_v && v < best_id)) { best_v = x; best_id = v; has_best = 1; }
        if (x > vals[15] || (x == vals[15] && v < ids[15])) {
            uint32_t pos = 15u;
            while (pos > 0u && (x > vals[pos - 1u] || (x == vals[pos - 1u] && v < ids[pos - 1u]))) {
                vals[pos] = vals[pos - 1u];
                ids[pos]  = ids[pos - 1u];
                pos--;
            }
            vals[pos] = x;
            ids[pos]  = v;
        }
    }
    if (argmax_out) *argmax_out = best_id;
    for (uint32_t i = 0u; i < 16u; i++) {
        top16_ids[i]  = ids[i];
        top16_vals[i] = vals[i];
    }
}

/* Arm 21a (§3.3): 8-thread HVX predicate-mask Top-16 + argmax batch extractor.
 * Uses q4_hvx_find_ge_f32_v81 (128 floats/iter) to skip all lanes < vals[15] while preserving
 * 0-ULP bit-exact parity on ties (lower ID wins), NaN, -Inf, +Inf, and -FLT_MAX! */
typedef struct {
    float    vals[16];
    uint32_t ids[16];
    float    best_v;
    uint32_t best_id;
} q4_topk_partial_t;

static inline void q4_topk_insert_16(float *vals, uint32_t *ids, float x, uint32_t v) {
    if (x > vals[15] || (x == vals[15] && v < ids[15])) {
        uint32_t pos = 15u;
        while (pos > 0u && (x > vals[pos - 1u] || (x == vals[pos - 1u] && v < ids[pos - 1u]))) {
            vals[pos] = vals[pos - 1u];
            ids[pos]  = ids[pos - 1u];
            pos--;
        }
        vals[pos] = x;
        ids[pos]  = v;
    }
}

static void q4_extract_topk_slice(const float *row, uint32_t v0, uint32_t v1,
                                  int want_top16, int use_ref, const uint64_t *gmask,
                                  q4_topk_partial_t *out) {
    float    best_v  = -FLT_MAX;
    uint32_t best_id = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < 16u; i++) {
        out->vals[i] = -FLT_MAX;
        out->ids[i]  = 0xFFFFFFFFu;
    }
    if (v0 >= v1) {
        out->best_v  = best_v;
        out->best_id = best_id;
        return;
    }
    uint32_t v = v0;
#ifdef __hexagon__
    if (!use_ref && !gmask && (v1 - v0) >= 64u) {
        const uint32_t v_end32 = v0 + ((v1 - v0) & ~31u);
        while (v < v_end32) {
            const float tau = want_top16 ? out->vals[15] : best_v;
            const uint32_t rel = q4_hvx_find_ge_f32_v81(row + v, v_end32 - v, tau);
            v += rel;
            if (v >= v_end32) break;
            const uint32_t blk_end = v + 32u;
            for (; v < blk_end; v++) {
                float x = row[v];
                if (isnan(x)) continue;
                if (best_id == 0xFFFFFFFFu || x > best_v || (x == best_v && v < best_id)) {
                    best_v = x;
                    best_id = v;
                }
                if (want_top16) q4_topk_insert_16(out->vals, out->ids, x, v);
            }
        }
    }
#else
    (void)use_ref;
#endif
    for (; v < v1; v++) {
        if (gmask && !q4_gmask_allow(gmask, v)) continue;
        float x = row[v];
        if (isnan(x)) continue;
        if (best_id == 0xFFFFFFFFu || x > best_v || (x == best_v && v < best_id)) {
            best_v  = x;
            best_id = v;
        }
        if (want_top16) q4_topk_insert_16(out->vals, out->ids, x, v);
    }
    out->best_v  = best_v;
    out->best_id = best_id;
}

typedef struct {
    const float      *rows;
    uint32_t          n_rows;
    uint32_t          vocab;
    uint32_t         *argmax_out;
    uint32_t         *top16_ids_out;
    float            *top16_vals_out;
    const uint64_t   *gmask;
    uint8_t           gmask_pos0_only;
    int               want_top16;
    int               use_ref;
    uint32_t          nw_eff;
    q4_topk_partial_t partials[Q4_DSP_MAX_WORKERS];
} q4_topk_batch_job_t;

static void q4_topk_batch_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_topk_batch_job_t *j = (q4_topk_batch_job_t *)arg;
    const uint32_t nw_use = (nw < j->nw_eff) ? nw : j->nw_eff;
    if (wid >= nw_use) return;
    if (j->n_rows >= nw_use) {
        /* Mode 1: Each worker owns full rows (0 merge overhead!) */
        for (uint32_t r = wid; r < j->n_rows; r += nw_use) {
            const uint64_t *rm = (j->gmask && (!j->gmask_pos0_only || r == 0u)) ? j->gmask : NULL;
            q4_topk_partial_t loc;
            q4_extract_topk_slice(j->rows + (size_t)r * j->vocab, 0u, j->vocab,
                                  j->want_top16, j->use_ref, rm, &loc);
            if (j->argmax_out) j->argmax_out[r] = (loc.best_id != 0xFFFFFFFFu) ? loc.best_id : 0u;
            if (j->want_top16) {
                memcpy(j->top16_ids_out  + (size_t)r * 16u, loc.ids,  16u * sizeof(uint32_t));
                memcpy(j->top16_vals_out + (size_t)r * 16u, loc.vals, 16u * sizeof(float));
            }
        }
        return;
    }
    /* Mode 2 (1 <= n_rows < nw_use): Distribute all nw_use workers across rows,
     * row r owns cnt[r] = nw_use/n_rows + (r < nw_use%n_rows) slices of vocab! */
    const uint32_t base_s = nw_use / j->n_rows;
    const uint32_t extra  = nw_use % j->n_rows;
    uint32_t r = 0u, sub = wid, cnt = base_s + (extra > 0u ? 1u : 0u);
    uint32_t acc = 0u;
    for (uint32_t ri = 0u; ri < j->n_rows; ri++) {
        uint32_t c = base_s + ((ri < extra) ? 1u : 0u);
        if (wid < acc + c) {
            r   = ri;
            sub = wid - acc;
            cnt = c;
            break;
        }
        acc += c;
    }
    uint32_t chunk = (j->vocab + cnt - 1u) / cnt;
    if (chunk >= 64u) chunk = (chunk + 31u) & ~31u;
    uint32_t v0 = sub * chunk;
    if (v0 > j->vocab) v0 = j->vocab;
    uint32_t v1 = v0 + chunk;
    if (v1 > j->vocab || sub + 1u == cnt) v1 = j->vocab;
    const uint64_t *rm = (j->gmask && (!j->gmask_pos0_only || r == 0u)) ? j->gmask : NULL;
    q4_extract_topk_slice(j->rows + (size_t)r * j->vocab, v0, v1,
                          j->want_top16, j->use_ref, rm, &j->partials[wid]);
}

void q4_extract_topk_batch(q4_engine_ctx_t *ctx, const float *rows,
                           uint32_t n_rows, uint32_t vocab,
                           uint32_t *argmax_out, uint32_t *top16_ids_out,
                           float *top16_vals_out, int use_ref) {
    if (!rows || n_rows == 0u || vocab == 0u) return;
    if (!argmax_out && !(top16_ids_out && top16_vals_out)) return;
    const int want_top16 = (top16_ids_out && top16_vals_out) ? 1 : 0;
    const uint64_t *gmask = ctx ? ctx->active_grammar_mask : NULL;
    const uint8_t   gpos0 = ctx ? ctx->active_grammar_mask_pos0_only : 0u;

    uint32_t nw = (ctx && ctx->sess) ? q4_session_n_workers(ctx->sess) : 1u;
    if (nw > Q4_DSP_MAX_WORKERS) nw = Q4_DSP_MAX_WORKERS;

    if (use_ref || !ctx || (nw <= 1u && n_rows == 1u && vocab < 1024u)) {
        for (uint32_t r = 0u; r < n_rows; r++) {
            const uint64_t *rm = (gmask && (!gpos0 || r == 0u)) ? gmask : NULL;
            q4_extract_topk_row_masked(rows + (size_t)r * vocab, vocab,
                                       argmax_out ? (argmax_out + r) : NULL,
                                       want_top16 ? (top16_ids_out + (size_t)r * 16u) : NULL,
                                       want_top16 ? (top16_vals_out + (size_t)r * 16u) : NULL,
                                       use_ref, rm);
        }
        return;
    }

    if (nw <= 1u) {
        for (uint32_t r = 0u; r < n_rows; r++) {
            const uint64_t *rm = (gmask && (!gpos0 || r == 0u)) ? gmask : NULL;
            q4_topk_partial_t loc;
            q4_extract_topk_slice(rows + (size_t)r * vocab, 0u, vocab,
                                  want_top16, 0, rm, &loc);
            if (argmax_out) argmax_out[r] = (loc.best_id != 0xFFFFFFFFu) ? loc.best_id : 0u;
            if (want_top16) {
                memcpy(top16_ids_out  + (size_t)r * 16u, loc.ids,  16u * sizeof(uint32_t));
                memcpy(top16_vals_out + (size_t)r * 16u, loc.vals, 16u * sizeof(float));
            }
        }
        return;
    }

    q4_topk_batch_job_t job;
    job.rows            = rows;
    job.n_rows          = n_rows;
    job.vocab           = vocab;
    job.argmax_out      = argmax_out;
    job.top16_ids_out   = top16_ids_out;
    job.top16_vals_out  = top16_vals_out;
    job.gmask           = gmask;
    job.gmask_pos0_only = gpos0;
    job.want_top16      = want_top16;
    job.use_ref         = 0;
    job.nw_eff          = nw;
    q4_pool_dispatch(ctx->sess, q4_topk_batch_worker, &job);

    if (n_rows < nw) {
        const uint32_t base_s = nw / n_rows;
        const uint32_t extra  = nw % n_rows;
        uint32_t acc = 0u;
        for (uint32_t r = 0u; r < n_rows; r++) {
            const uint32_t cnt = base_s + ((r < extra) ? 1u : 0u);
            float    g_best_v  = -FLT_MAX;
            uint32_t g_best_id = 0xFFFFFFFFu;
            float    g_vals[16];
            uint32_t g_ids[16];
            for (uint32_t i = 0u; i < 16u; i++) {
                g_vals[i] = -FLT_MAX;
                g_ids[i]  = 0xFFFFFFFFu;
            }
            for (uint32_t s = 0u; s < cnt; s++) {
                const q4_topk_partial_t *pt = &job.partials[acc + s];
                if (pt->best_id != 0xFFFFFFFFu &&
                    (g_best_id == 0xFFFFFFFFu || pt->best_v > g_best_v ||
                     (pt->best_v == g_best_v && pt->best_id < g_best_id))) {
                    g_best_v  = pt->best_v;
                    g_best_id = pt->best_id;
                }
                if (want_top16) {
                    for (uint32_t i = 0u; i < 16u; i++) {
                        if (pt->ids[i] == 0xFFFFFFFFu) break;
                        q4_topk_insert_16(g_vals, g_ids, pt->vals[i], pt->ids[i]);
                    }
                }
            }
            if (argmax_out) argmax_out[r] = (g_best_id != 0xFFFFFFFFu) ? g_best_id : 0u;
            if (want_top16) {
                memcpy(top16_ids_out  + (size_t)r * 16u, g_ids,  16u * sizeof(uint32_t));
                memcpy(top16_vals_out + (size_t)r * 16u, g_vals, 16u * sizeof(float));
            }
            acc += cnt;
        }
    }
}

void q4_engine_frspec_reset_prompt(q4_engine_ctx_t *ctx) {
    if (!ctx) return;
    ctx->df2_frspec.n_prompt = 0u;
    ctx->df2_frspec.overflow = 0u;
    if (ctx->df2_frspec.prompt_seen_bits) {
        memset(ctx->df2_frspec.prompt_seen_bits, 0,
               (size_t)Q4_FRSPEC_BITSET_WORDS * sizeof(uint32_t));
    }
}

void q4_engine_frspec_observe_tokens(q4_engine_ctx_t *ctx, const uint32_t *toks, uint32_t n) {
    if (!ctx || !toks || n == 0u || !ctx->df2_frspec.enabled || ctx->df2_frspec.overflow) return;
    const uint32_t V   = ctx->global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
    const uint32_t lim = (V > 0u && V < Q4_FRSPEC_BITSET_WORDS * 32u)
                       ? V : (Q4_FRSPEC_BITSET_WORDS * 32u);
    const uint32_t lo  = ctx->df2_frspec.static_prefix_end;
    const uint32_t hi  = ctx->df2_frspec.tail_hi_start;

    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t tok = toks[i];
        if (tok < lo) continue;
        if (hi > 0u && tok >= hi) continue;
        if (tok >= lim) continue;

        if (!ctx->df2_frspec.prompt_ids || !ctx->df2_frspec.prompt_seen_bits) {
            if (!ctx->df2_frspec.prompt_ids) {
                ctx->df2_frspec.prompt_ids = (uint32_t *)q4_alloc_aligned(
                    128u, (size_t)Q4_FRSPEC_MAX_PROMPT * sizeof(uint32_t));
            }
            if (!ctx->df2_frspec.prompt_seen_bits) {
                ctx->df2_frspec.prompt_seen_bits = (uint32_t *)q4_alloc_aligned(
                    128u, (size_t)Q4_FRSPEC_BITSET_WORDS * sizeof(uint32_t));
                if (ctx->df2_frspec.prompt_seen_bits) {
                    memset(ctx->df2_frspec.prompt_seen_bits, 0,
                           (size_t)Q4_FRSPEC_BITSET_WORDS * sizeof(uint32_t));
                }
            }
            if (!ctx->df2_frspec.prompt_ids || !ctx->df2_frspec.prompt_seen_bits) {
                ctx->df2_frspec.overflow = 1u;
                return;
            }
        }
        const uint32_t wi  = tok >> 5;
        const uint32_t bit = 1u << (tok & 31u);
        if (ctx->df2_frspec.prompt_seen_bits[wi] & bit) continue;
        if (ctx->df2_frspec.n_prompt >= Q4_FRSPEC_MAX_PROMPT) {
            ctx->df2_frspec.overflow = 1u;
            return;
        }
        ctx->df2_frspec.prompt_seen_bits[wi] |= bit;
        ctx->df2_frspec.prompt_ids[ctx->df2_frspec.n_prompt++] = tok;
    }
}

int q4_engine_set_df2_frspec(q4_engine_ctx_t *ctx, int enabled,
                             uint32_t static_prefix_end, uint32_t tail_hi_start,
                             const uint32_t *extra_prompt_ids, uint32_t n_extra) {
    if (!ctx) return Q4_ERR_INVALID_ARG;
    if (!enabled) {
        ctx->df2_frspec.enabled = 0u;
        q4_engine_frspec_reset_prompt(ctx);
        return Q4_OK;
    }
    const uint32_t V = ctx->global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
    uint32_t lo = (static_prefix_end > 0u) ? static_prefix_end : Q4_FRSPEC_DEFAULT_STATIC;
    uint32_t hi = (tail_hi_start > 0u) ? tail_hi_start : Q4_DF2_VBAND_HI_START;
    if (V > 0u && hi > V) hi = V;
    if (lo >= hi) return Q4_ERR_INVALID_ARG;
    ctx->df2_frspec.static_prefix_end = lo;
    ctx->df2_frspec.tail_hi_start     = hi;
    ctx->df2_frspec.enabled           = 1u;
    q4_engine_frspec_reset_prompt(ctx);
    if (extra_prompt_ids && n_extra > 0u) {
        q4_engine_frspec_observe_tokens(ctx, extra_prompt_ids, n_extra);
    }
    return Q4_OK;
}

int q4_engine_lm_head_ex2(q4_engine_ctx_t *ctx, const float *x_final, uint32_t n_rows,
                          uint32_t flags, float *logits_out, uint32_t *argmax_out,
                          float *argmax_val_out, uint32_t *top16_ids_out,
                          float *top16_vals_out, q4_prof_t *prof, int use_df2_vband) {
    if (!ctx || !x_final || n_rows == 0u) return Q4_ERR_INVALID_ARG;
    const q4_tensor_view_t *W = &ctx->global_t[Q4_TID_OUTPUT_LM_HEAD];
    if (!W->data) return Q4_ERR_NOT_INIT;

    uint64_t c0 = q4_read_pcycles();
    const uint32_t V = W->n_rows;
    const q4_tensor_view_t *W1 = &ctx->global_t[Q4_TID_LM_HEAD_1BIT];
    const q4_tensor_view_t *Wr = &ctx->global_t[Q4_TID_LM_HEAD_RNORM];
    const q4_tensor_view_t *W2 = &ctx->global_t[Q4_TID_LM_HEAD_2BIT];
    const int has_w2 = (W2->data != NULL &&
                        W2->qtype == Q4_QT_HVX_W2_LMHEAD &&
                        W2->layout_mode == Q4_LAYOUT_HVX_TILE128_W2 &&
                        W2->n_rows == V && W2->k_cols == W->k_cols &&
                        (W2->n_rows & 127u) == 0u && (W2->k_cols & 127u) == 0u) ? 1 : 0;
    /* Wave 4A (W4A-3): FR-Spec active ONLY for draft LM-head (use_df2_vband != 0).
     * Target verification (use_df2_vband == 0) ALWAYS scans full 248K (0.0 TV distance!).
     * EG-A5: When active_grammar_mask != NULL, bypass band/FR-Spec pruning so no allowed
     * mid-vocab token can ever be skipped (W2 fast-skips all-zero 128-row tiles instead!). */
    const int gmask_on = (ctx->active_grammar_mask != NULL) ? 1 : 0;
    const int frspec_on = (!gmask_on && use_df2_vband != 0 && !logits_out &&
                           !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                           ctx->df2_frspec.enabled && !ctx->df2_frspec.overflow &&
                           ctx->df2_frspec.static_prefix_end > 0u &&
                           ctx->df2_frspec.static_prefix_end < ctx->df2_frspec.tail_hi_start &&
                           ctx->df2_frspec.tail_hi_start <= V) ? 1 : 0;

    /* Wave 1K/150 D2b: When Q4_STEP_FLAG_GREEDY_ARGMAX is active with W2 LM-head (and no debug
     * tensor capture), never materialize the [K, 248,320] (7.95 MiB) FP32 logits slab to DDR! */
    const int w2_greedy_no_logits = (has_w2 && !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                                     (flags & Q4_STEP_FLAG_GREEDY_ARGMAX) && argmax_out != NULL &&
                                     !ctx->dbg.on_tensor && !ctx->dbg.buf) ? 1 : 0;
    const int auto_w2 = (has_w2 && !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                         ((flags & Q4_STEP_FLAG_LM_HEAD_SHORTLIST) || w2_greedy_no_logits ||
                          (!logits_out && (argmax_out || (top16_ids_out && top16_vals_out))))) ? 1 : 0;

    if (auto_w2 || ((flags & Q4_STEP_FLAG_LM_HEAD_SHORTLIST) && (has_w2 || W1->data))) {
        const int vband_on = (!gmask_on && !frspec_on && use_df2_vband == 1 && !ctx->df2_mid_vocab_seen &&
                              !logits_out && !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                              V > Q4_DF2_VBAND_HI_START) ? 1 : 0;
        /* Wave 1K/150 2A-1: DFlash2 draft (use_df2_vband != 0) uses w2_top_m=128 (4x less Stage-2
         * W6 rerank; CandidateSelector reads top-16 only!), target verify keeps strictly 1024u! */
        const uint32_t sl_top_m = Q4_SHORTLIST_TOP_K;
        if (has_w2) {
            const uint32_t w2_top_m = (use_df2_vband != 0) ? 128u : 1024u;
            const uint32_t blo = frspec_on ? ctx->df2_frspec.static_prefix_end
                                           : (vband_on ? Q4_DF2_VBAND_LO_END : 0u);
            const uint32_t bhi = frspec_on ? ctx->df2_frspec.tail_hi_start
                                           : (vband_on ? Q4_DF2_VBAND_HI_START : 0u);
            const uint32_t *pids = frspec_on ? ctx->df2_frspec.prompt_ids : NULL;
            const uint32_t  npid = frspec_on ? ctx->df2_frspec.n_prompt   : 0u;
            float *w2_logits_out = w2_greedy_no_logits ? NULL : logits_out;
            int rc = q4_lm_head_shortlist_w2_batch_f32_v(
                ctx, W, W2, x_final, n_rows, flags, w2_top_m,
                w2_logits_out, top16_ids_out, top16_vals_out, argmax_out, argmax_val_out,
                blo, bhi, pids, npid);
            if (rc != Q4_OK) return rc;
            if (prof) prof->lm_head_pcycles += q4_read_pcycles() - c0;
            return Q4_OK;
        }
        if ((n_rows > 1u || vband_on || frspec_on) && n_rows <= 8u) {
            const uint32_t blo = frspec_on ? ctx->df2_frspec.static_prefix_end
                                           : (vband_on ? Q4_DF2_VBAND_LO_END : 0u);
            const uint32_t bhi = frspec_on ? ctx->df2_frspec.tail_hi_start
                                           : (vband_on ? Q4_DF2_VBAND_HI_START : 0u);
            const uint32_t *pids = frspec_on ? ctx->df2_frspec.prompt_ids : NULL;
            const uint32_t  npid = frspec_on ? ctx->df2_frspec.n_prompt   : 0u;
            int rc = q4_lm_head_shortlist_batch_f32_frspec(
                ctx, W, W1, Wr->data ? Wr : NULL,
                x_final, n_rows, flags, sl_top_m,
                logits_out, top16_ids_out, top16_vals_out, argmax_out,
                blo, bhi, pids, npid);
            if (rc != Q4_OK) return rc;
            if (argmax_val_out) {
                for (uint32_t r = 0u; r < n_rows; r++) {
                    argmax_val_out[r] = top16_vals_out ? top16_vals_out[(size_t)r * 16u] : 0.0f;
                }
            }
            if (prof) prof->lm_head_pcycles += q4_read_pcycles() - c0;
            return Q4_OK;
        }
        const uint64_t *saved_gm = ctx->active_grammar_mask;
        const uint8_t   saved_p0 = ctx->active_grammar_mask_pos0_only;
        for (uint32_t r = 0u; r < n_rows; r++) {
            float *lr = logits_out ? (logits_out + (size_t)r * V) : NULL;
            uint32_t *t16i = top16_ids_out ? (top16_ids_out + (size_t)r * 16u) : NULL;
            float    *t16v = top16_vals_out ? (top16_vals_out + (size_t)r * 16u) : NULL;
            uint32_t *am   = argmax_out ? (argmax_out + r) : NULL;
            ctx->active_grammar_mask = (saved_gm && (!saved_p0 || r == 0u)) ? saved_gm : NULL;
            int rc = q4_lm_head_shortlist_f32(ctx, W, W1, Wr->data ? Wr : NULL,
                                              x_final + (size_t)r * Q4_HIDDEN_SIZE,
                                              flags, sl_top_m, lr, t16i, t16v, am);
            if (rc != Q4_OK) {
                ctx->active_grammar_mask = saved_gm;
                return rc;
            }
            if (argmax_val_out) argmax_val_out[r] = t16v ? t16v[0] : 0.0f;
        }
        ctx->active_grammar_mask = saved_gm;
        if (prof) prof->lm_head_pcycles += q4_read_pcycles() - c0;
        return Q4_OK;
    }

    /* Wave-9 Pillar 3 / M1 + Wave 3B + Wave 4A (W4A-3): Zero-DDR-logits fused streaming SPLIT_W6_hi2 / W6_G64.
     * Draft-only calls (use_df2_vband != 0) use top_m=512 (and FR-Spec 60K+V_p when enabled);
     * target verify (use_df2_vband == 0) ALWAYS scans full 1024/248K! */
    if (!logits_out && (argmax_out || (top16_ids_out && top16_vals_out)) && n_rows <= 8u &&
        !(flags & Q4_STEP_FLAG_REF_C_KERNELS)) {
        uint32_t blo = 0u, bhi = 0u;
        const uint32_t *pids = NULL;
        uint32_t npid = 0u;
        if (frspec_on) {
            blo  = ctx->df2_frspec.static_prefix_end;
            bhi  = ctx->df2_frspec.tail_hi_start;
            pids = ctx->df2_frspec.prompt_ids;
            npid = ctx->df2_frspec.n_prompt;
        } else if (!gmask_on && use_df2_vband == 1 && !ctx->df2_mid_vocab_seen && V > Q4_DF2_VBAND_HI_START) {
            blo = Q4_DF2_VBAND_LO_END;
            bhi = Q4_DF2_VBAND_HI_START;
        }
        const uint32_t w6_cand_cap = (use_df2_vband != 0) ? 512u : 0u;
        int rc_am = q4_linear_t32_w6_topk_f32_frspec(ctx, W, x_final, n_rows, flags,
                                                     argmax_out, argmax_val_out,
                                                     top16_ids_out, top16_vals_out,
                                                     blo, bhi, pids, npid, w6_cand_cap);
        if (rc_am == Q4_OK) {
            if (prof) prof->lm_head_pcycles += q4_read_pcycles() - c0;
            return Q4_OK;
        }
    }

    float *tmp_logits = NULL;
    float *dst = logits_out;
    if (!dst) {
        tmp_logits = (float *)malloc((size_t)n_rows * V * sizeof(float));
        if (!tmp_logits) return Q4_ERR_INTERNAL;
        dst = tmp_logits;
    }

    q4_linear_f32(ctx, W, x_final, n_rows, 0u, V, flags, dst, V);

    if (gmask_on && logits_out) {
        const uint64_t *gm = ctx->active_grammar_mask;
        const uint8_t   p0 = ctx->active_grammar_mask_pos0_only;
        for (uint32_t r = 0u; r < n_rows; r++) {
            if (p0 && r != 0u) break;
            float *lr = logits_out + (size_t)r * V;
            for (uint32_t v = 0u; v < V; v++) {
                if (!q4_gmask_allow(gm, v)) lr[v] = -HUGE_VALF;
            }
        }
    }

    if (argmax_out || (top16_ids_out && top16_vals_out)) {
        const int use_ref = (flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
        q4_extract_topk_batch(ctx, dst, n_rows, V, argmax_out,
                              top16_ids_out, top16_vals_out, use_ref);
        if (argmax_out && argmax_val_out) {
            for (uint32_t r = 0u; r < n_rows; r++) {
                uint32_t id = argmax_out[r];
                argmax_val_out[r] = (id < V) ? dst[(size_t)r * V + id] : 0.0f;
            }
        }
    }

    free(tmp_logits);
    if (prof) prof->lm_head_pcycles += q4_read_pcycles() - c0;
    return Q4_OK;
}

int q4_engine_lm_head_ex(q4_engine_ctx_t *ctx, const float *x_final, uint32_t n_rows,
                         uint32_t flags, float *logits_out, uint32_t *argmax_out,
                         uint32_t *top16_ids_out, float *top16_vals_out, q4_prof_t *prof,
                         int use_df2_vband) {
    return q4_engine_lm_head_ex2(ctx, x_final, n_rows, flags, logits_out, argmax_out, NULL,
                                 top16_ids_out, top16_vals_out, prof, use_df2_vband);
}

int q4_engine_lm_head(q4_engine_ctx_t *ctx, const float *x_final, uint32_t n_rows,
                      uint32_t flags, float *logits_out, uint32_t *argmax_out,
                      uint32_t *top16_ids_out, float *top16_vals_out, q4_prof_t *prof) {
    return q4_engine_lm_head_ex(ctx, x_final, n_rows, flags, logits_out, argmax_out,
                                top16_ids_out, top16_vals_out, prof, 0);
}

/* =========================================================================
 * Wave-6 P1: Optional Zero-LoRA Q4LP Adaptive Recurrent-Depth Runtime
 * (docs/specs/WAVE6_P12_AND_LOOPED_SPEC.md §2; 0 B overhead when unbound!)
 * ========================================================================= */

static uint32_t q4_crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (uint32_t b = 0u; b < 8u; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static int q4_loop_parse_mat_ptr(const uint8_t *base, uint64_t total_bytes, uint16_t mat_qt,
                                 uint32_t n_rows, uint32_t k_cols,
                                 uint64_t *off_io, const uint8_t **ptr_out) {
    uint64_t off = *off_io;
    if (mat_qt == Q4_QT_HVX_P12_BF16) {
        off = (off + 127ULL) & ~127ULL;
        if (off >= total_bytes) return Q4_ERR_INVALID_ARG;
        q4_p12_mat_hdr_t ph;
        int rc = q4_p12_validate_blob(base + off, n_rows, k_cols, total_bytes - off, &ph);
        if (rc != Q4_OK) return rc;
        *ptr_out = base + off;
        *off_io  = off + (uint64_t)ph.total_bytes;
        return Q4_OK;
    }
    const uint64_t sz = (uint64_t)n_rows * (uint64_t)k_cols * 2ULL;
    if (off + sz > total_bytes) return Q4_ERR_INVALID_ARG;
    *ptr_out = base + off;
    *off_io  = off + sz;
    return Q4_OK;
}

static void q4_loop_unbind_sidecar(q4_engine_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->loop_rt.ws_buf);
    if (ctx->loop_rt.owns_snap) {
        free(ctx->loop_rt.snap_s);
        free(ctx->loop_rt.snap_conv);
    }
    memset(&ctx->loop_rt, 0, sizeof(ctx->loop_rt));
}

static __attribute__((noinline)) int q4_loop_bind_sidecar(q4_engine_ctx_t *ctx) {
    if (!ctx || !ctx->state) return Q4_ERR_INVALID_ARG;
    const uint64_t bind_va = q4_state_get_loop_bind_vaddr(ctx->state);
    q4_loop_unbind_sidecar(ctx);
    if (bind_va == 0ULL) return Q4_OK;

    q4_loop_bind_desc_t bd;
    memcpy(&bd, (const void *)(uintptr_t)bind_va, sizeof(bd));
    if (bd.magic != Q4_LOOP_BIND_MAGIC || bd.version != 1u) return Q4_ERR_BAD_MAGIC;
    if (bd.q4lp_dsp_vaddr == 0ULL || bd.q4lp_bytes < Q4_LOOP_HDR_BYTES) return Q4_ERR_INVALID_ARG;

    const uint8_t *qbase = (const uint8_t *)(uintptr_t)bd.q4lp_dsp_vaddr;
    q4_loop_header_t lh;
    memcpy(&lh, qbase, sizeof(lh));
    if (lh.magic != Q4_MAGIC_LOOP || lh.version != Q4_LOOP_VERSION) return Q4_ERR_BAD_MAGIC;

    /* Fail-closed structural & strict zero-LoRA validation (spec §2.1 #3) */
    if (lh.lora_b_param_count != 0u) return Q4_ERR_INVALID_ARG;
    if (lh.hc_count != Q4_HC_STREAMS || lh.hidden_size != Q4_HIDDEN_SIZE) return Q4_ERR_INVALID_ARG;
    if (lh.core_start != 12u || lh.core_end != 28u) return Q4_ERR_INVALID_ARG;
    if (lh.num_passes < 2u || lh.num_passes > Q4_LOOP_MAX_PASSES) return Q4_ERR_INVALID_ARG;
    if (lh.n_mixers > Q4_LOOP_MAX_MIXERS) return Q4_ERR_INVALID_ARG;
    if (lh.rank == 0u || lh.rank > Q4_LOOP_MAX_RANK) return Q4_ERR_INVALID_ARG;

    const uint16_t mat_qt = (lh.mat_qtype == 0u) ? (uint16_t)Q4_QT_BF16 : (uint16_t)lh.mat_qtype;
    if (mat_qt != Q4_QT_BF16 && mat_qt != Q4_QT_HVX_P12_BF16) return Q4_ERR_UNSUPPORTED_QT;

    if (lh.flags & Q4_LPFLAG_HAS_CRC32) {
        q4_loop_header_t htmp = lh;
        htmp.header_crc32 = 0u;
        if (q4_crc32_ieee((const uint8_t *)&htmp, sizeof(htmp)) != lh.header_crc32) {
            return Q4_ERR_BAD_MAGIC;
        }
        if (q4_crc32_ieee(qbase + Q4_LOOP_HDR_BYTES,
                          (size_t)(bd.q4lp_bytes - Q4_LOOP_HDR_BYTES)) != lh.payload_crc32) {
            return Q4_ERR_BAD_MAGIC;
        }
    }

    for (uint32_t mi = 0u; mi < lh.n_mixers; mi++) {
        if (lh.mixer_layers[mi] < (int32_t)lh.core_start ||
            lh.mixer_layers[mi] >= (int32_t)lh.core_end) {
            return Q4_ERR_INVALID_ARG;
        }
    }

    const uint32_t CD      = Q4_HC_STREAMS * Q4_HIDDEN_SIZE; /* 8192 */
    const uint32_t n_extra = lh.num_passes - 1u;
    const uint32_t M       = lh.n_mixers;
    const uint64_t vec_sz  = (uint64_t)CD * sizeof(float);
    uint64_t off = Q4_LOOP_HDR_BYTES;

    if (off + (2ULL + 2ULL * n_extra + (uint64_t)M * (1ULL + 2ULL * n_extra)) * vec_sz > bd.q4lp_bytes) {
        return Q4_ERR_INVALID_ARG;
    }

    ctx->loop_rt.hdr        = lh;
    ctx->loop_rt.bind_vaddr = bind_va;
    ctx->loop_rt.mat_qtype  = mat_qt;
    ctx->loop_rt.tau_p1     = (bd.tau_p1_override > 0.0f) ? bd.tau_p1_override : lh.tau_p1;
    ctx->loop_rt.tau_p2     = (bd.tau_p2_override > 0.0f) ? bd.tau_p2_override : lh.tau_p2;
    ctx->loop_rt.omega      = (bd.omega_override >= 0.0f) ? bd.omega_override  : lh.loop_cd_omega;

    ctx->loop_rt.ws_scale_s = (const float *)(qbase + off); off += vec_sz;
    ctx->loop_rt.ws_scale_a = (const float *)(qbase + off); off += vec_sz;
    for (uint32_t pi = 0u; pi < n_extra; pi++) {
        ctx->loop_rt.ws_gs[pi] = (const float *)(qbase + off); off += vec_sz;
        ctx->loop_rt.ws_gm[pi] = (const float *)(qbase + off); off += vec_sz;
    }
    /* Spec §2.1 + pack_loop_q4lp.py:491: mi OUTER, pi INNER! */
    for (uint32_t mi = 0u; mi < M; mi++) {
        ctx->loop_rt.mix_scale[mi] = (const float *)(qbase + off); off += vec_sz;
        for (uint32_t pi = 0u; pi < n_extra; pi++) {
            ctx->loop_rt.mix_one_plus_dk[pi][mi] = (const float *)(qbase + off); off += vec_sz;
            ctx->loop_rt.mix_gamma[pi][mi]       = (const float *)(qbase + off); off += vec_sz;
        }
    }

    int mrc = q4_loop_parse_mat_ptr(qbase, bd.q4lp_bytes, mat_qt, lh.rank, 2u * CD,
                                    &off, &ctx->loop_rt.ws_a);
    if (mrc != Q4_OK) { q4_loop_unbind_sidecar(ctx); return mrc; }
    mrc = q4_loop_parse_mat_ptr(qbase, bd.q4lp_bytes, mat_qt, CD, lh.rank,
                                &off, &ctx->loop_rt.ws_b);
    if (mrc != Q4_OK) { q4_loop_unbind_sidecar(ctx); return mrc; }
    for (uint32_t mi = 0u; mi < M; mi++) {
        mrc = q4_loop_parse_mat_ptr(qbase, bd.q4lp_bytes, mat_qt, lh.rank, CD,
                                    &off, &ctx->loop_rt.mix_a[mi]);
        if (mrc != Q4_OK) { q4_loop_unbind_sidecar(ctx); return mrc; }
        mrc = q4_loop_parse_mat_ptr(qbase, bd.q4lp_bytes, mat_qt, CD, lh.rank,
                                    &off, &ctx->loop_rt.mix_b[mi]);
        if (mrc != Q4_OK) { q4_loop_unbind_sidecar(ctx); return mrc; }
    }

    /* Map Core [12..28) GDN layers -> compact snapshot slots 0..11 */
    for (uint32_t l = 0u; l < Q4_TRUNK_LAYERS; l++) ctx->loop_rt.core_gdn_idx[l] = -1;
    ctx->loop_rt.n_core_gdn = 0u;
    for (uint32_t l = lh.core_start; l < lh.core_end && l < Q4_TRUNK_LAYERS; l++) {
        if (ctx->gdn_slot[l] >= 0 && ctx->loop_rt.n_core_gdn < 16u) {
            ctx->loop_rt.core_gdn_idx[l] = (int8_t)ctx->loop_rt.n_core_gdn;
            ctx->loop_rt.core_gdn_layers[ctx->loop_rt.n_core_gdn++] = l;
        }
    }

    if (bd.core_gdn_snap_s_vaddr != 0ULL && bd.core_gdn_snap_conv_vaddr != 0ULL) {
        ctx->loop_rt.snap_s    = (float *)(uintptr_t)bd.core_gdn_snap_s_vaddr;
        ctx->loop_rt.snap_conv = (float *)(uintptr_t)bd.core_gdn_snap_conv_vaddr;
        ctx->loop_rt.owns_snap = 0;
    } else {
#ifdef __hexagon__
        q4_loop_unbind_sidecar(ctx);
        return Q4_ERR_INVALID_ARG;
#else
        const size_t ncg = (size_t)(ctx->loop_rt.n_core_gdn ? ctx->loop_rt.n_core_gdn : 12u);
        ctx->loop_rt.snap_s    = (float *)q4_alloc_aligned(128u, ncg * Q4_GDN_HEADS_V * 128u * 128u * sizeof(float));
        ctx->loop_rt.snap_conv = (float *)q4_alloc_aligned(128u, ncg * 3u * Q4_GDN_QKV_DIM * sizeof(float));
        ctx->loop_rt.owns_snap = 1;
        if (!ctx->loop_rt.snap_s || !ctx->loop_rt.snap_conv) {
            q4_loop_unbind_sidecar(ctx);
            return Q4_ERR_INTERNAL;
        }
#endif
    }

    /* Heap scratch (~656 KiB): anchor[8*8192] + s_prev[8*8192] + s_pass0[8192]
     * + cat[16384] + delta[8192] + mid[256] (ZERO stack arrays!). */
    const size_t ws_floats = 8u * 8192u + 8u * 8192u + 8192u + 16384u + 8192u + 256u;
    ctx->loop_rt.ws_buf = (float *)q4_alloc_aligned(128u, ws_floats * sizeof(float));
    if (!ctx->loop_rt.ws_buf) {
        q4_loop_unbind_sidecar(ctx);
        return Q4_ERR_INTERNAL;
    }
    ctx->loop_rt.bound = 1;
    return Q4_OK;
}

static inline void q4_loop_bf16_round_inplace(float *v, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) {
        v[i] = q4_bf16_to_f32_bits(q4_f32_to_bf16_bits(v[i]));
    }
}

static float q4_loop_stream_rms(const float *x, uint32_t d, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0u; i < d; i++) {
        double v = (double)x[i];
        ss += v * v;
    }
    return (float)sqrt(ss / (double)d + (double)eps);
}

/* Spec §2.2: L27 4-stream HC syndrome s_L27 = 4 - 0.25 * ||sum_a u_a||_2^2 in [0, 4]. */
static __attribute__((noinline)) float q4_loop_syndrome_l27(const float *R_tok) {
    double inv_n[4];
    for (uint32_t a = 0u; a < 4u; a++) {
        const float *ha = R_tok + (size_t)a * Q4_HIDDEN_SIZE;
        double ss = 0.0;
        for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; d++) {
            double v = (double)ha[d];
            ss += v * v;
        }
        inv_n[a] = 1.0 / (sqrt(ss) + 1e-8);
    }
    double sum_sq = 0.0;
    for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; d++) {
        double su = (double)R_tok[0u * Q4_HIDDEN_SIZE + d] * inv_n[0]
                  + (double)R_tok[1u * Q4_HIDDEN_SIZE + d] * inv_n[1]
                  + (double)R_tok[2u * Q4_HIDDEN_SIZE + d] * inv_n[2]
                  + (double)R_tok[3u * Q4_HIDDEN_SIZE + d] * inv_n[3];
        sum_sq += su * su;
    }
    double syn = 4.0 - 0.25 * sum_sq;
    if (syn < 0.0) syn = 0.0;
    if (syn > 4.0) syn = 4.0;
    return (float)syn;
}

static void q4_loop_matvec(q4_engine_ctx_t *ctx, const uint8_t *mat_ptr,
                           uint32_t n_rows, uint32_t k_cols,
                           const float *x_f32, float *y_f32, uint32_t step_flags) {
    const uint16_t qt = ctx->loop_rt.mat_qtype;
    const uint8_t  lm = (qt == Q4_QT_HVX_P12_BF16) ? (uint8_t)Q4_LAYOUT_HVX_P12
                                                   : (uint8_t)Q4_LAYOUT_ROW_MAJOR;
    q4_linear_raw_f32(ctx, qt, lm, 0u, 0u, 0u, 0, mat_ptr, NULL,
                      k_cols, n_rows, x_f32, 1u, step_flags, y_f32, n_rows);
}

static __attribute__((noinline)) void q4_loop_workspace_entry(
    q4_engine_ctx_t *ctx, float *R_tok, const float *anchor, const float *s_prev,
    uint32_t pi, uint32_t step_flags) {
    const uint32_t D  = Q4_HIDDEN_SIZE;
    const uint32_t CD = 4u * D;
    const uint32_t Rk = ctx->loop_rt.hdr.rank;
    const uint32_t fl = ctx->loop_rt.hdr.flags;
    const float   eps = 1e-6f;
    float *cat   = ctx->loop_rt.ws_buf + 139264u; /* [16384] */
    float *delta = ctx->loop_rt.ws_buf + 155648u; /* [8192] */
    float *mid   = ctx->loop_rt.ws_buf + 163840u; /* [256] */
    float *ns    = cat;
    float *na    = cat + CD;

    float af_rms[4];
    for (uint32_t s = 0u; s < 4u; s++) {
        const uint32_t off = s * D;
        const float a_rms = q4_loop_stream_rms(anchor + off, D, eps);
        const float s_rms = q4_loop_stream_rms(s_prev + off, D, eps);
        const float inv_a = 1.0f / a_rms;
        const float inv_s = 1.0f / s_rms;
        af_rms[s] = a_rms;
        const float *ws_s = ctx->loop_rt.ws_scale_s + off;
        const float *ws_a = ctx->loop_rt.ws_scale_a + off;
        for (uint32_t d = 0u; d < D; d++) {
            ns[off + d] = (s_prev[off + d] * inv_s) * ws_s[d];
            na[off + d] = (anchor[off + d] * inv_a) * ws_a[d];
        }
        const float sh_mul = (fl & Q4_LPFLAG_S_HAT_MUL_REF)
                           ? a_rms
                           : (a_rms / q4_loop_stream_rms(ns + off, D, eps));
        for (uint32_t d = 0u; d < D; d++) {
            R_tok[off + d] = ns[off + d] * sh_mul; /* full-FP32 s_hat[s] */
        }
    }

    q4_loop_bf16_round_inplace(cat, 2u * CD);
    q4_loop_matvec(ctx, ctx->loop_rt.ws_a, Rk, 2u * CD, cat, mid, step_flags);
    q4_loop_bf16_round_inplace(mid, Rk);
    q4_loop_matvec(ctx, ctx->loop_rt.ws_b, CD, Rk, mid, delta, step_flags);
    q4_loop_bf16_round_inplace(delta, CD);

    const float *gs = ctx->loop_rt.ws_gs[pi];
    const float *gm = ctx->loop_rt.ws_gm[pi];
    for (uint32_t s = 0u; s < 4u; s++) {
        const uint32_t off = s * D;
        const float d_sc = (fl & Q4_LPFLAG_DELTA_RMS_MATCH)
                         ? (af_rms[s] / q4_loop_stream_rms(delta + off, D, eps))
                         : 1.0f;
        for (uint32_t d = 0u; d < D; d++) {
            const uint32_t idx = off + d;
            const float an = anchor[idx];
            R_tok[idx] = an + gs[idx] * (R_tok[idx] - an) + gm[idx] * (delta[idx] * d_sc);
        }
    }
}

static __attribute__((noinline)) void q4_loop_cross_pass_mixer(
    q4_engine_ctx_t *ctx, float *R_tok, const float *s_prev,
    uint32_t pi, uint32_t mi, uint32_t step_flags) {
    const uint32_t D  = Q4_HIDDEN_SIZE;
    const uint32_t CD = 4u * D;
    const uint32_t Rk = ctx->loop_rt.hdr.rank;
    const uint32_t fl = ctx->loop_rt.hdr.flags;
    const float   eps = 1e-6f;
    float *u     = ctx->loop_rt.ws_buf + 139264u; /* [8192] */
    float *delta = ctx->loop_rt.ws_buf + 155648u; /* [8192] */
    float *mid   = ctx->loop_rt.ws_buf + 163840u; /* [256] */

    const float *ms = ctx->loop_rt.mix_scale[mi];
    for (uint32_t s = 0u; s < 4u; s++) {
        const uint32_t off = s * D;
        const float inv_sp = 1.0f / q4_loop_stream_rms(s_prev + off, D, eps);
        for (uint32_t d = 0u; d < D; d++) {
            u[off + d] = (s_prev[off + d] * inv_sp) * ms[off + d];
        }
    }
    q4_loop_bf16_round_inplace(u, CD);
    q4_loop_matvec(ctx, ctx->loop_rt.mix_a[mi], Rk, CD, u, mid, step_flags);
    q4_loop_bf16_round_inplace(mid, Rk);
    q4_loop_matvec(ctx, ctx->loop_rt.mix_b[mi], CD, Rk, mid, delta, step_flags);
    q4_loop_bf16_round_inplace(delta, CD);

    const float *opd = ctx->loop_rt.mix_one_plus_dk[pi][mi];
    const float *gam = ctx->loop_rt.mix_gamma[pi][mi];
    for (uint32_t s = 0u; s < 4u; s++) {
        const uint32_t off = s * D;
        const float d_sc = (fl & Q4_LPFLAG_DELTA_RMS_MATCH)
                         ? (q4_loop_stream_rms(R_tok + off, D, eps)
                            / q4_loop_stream_rms(delta + off, D, eps))
                         : 1.0f;
        for (uint32_t d = 0u; d < D; d++) {
            const uint32_t idx = off + d;
            R_tok[idx] = opd[idx] * R_tok[idx] + gam[idx] * (delta[idx] * d_sc);
        }
    }
}

static __attribute__((noinline)) void q4_loop_cd_hidden(
    float *R_tok, const float *s_pass0, float omega, float *tmp_8192) {
    const uint32_t D = Q4_HIDDEN_SIZE;
    for (uint32_t s = 0u; s < 4u; s++) {
        const uint32_t off = s * D;
        const float rf = q4_loop_stream_rms(R_tok + off, D, 1e-6f);
        for (uint32_t d = 0u; d < D; d++) {
            const float sf = R_tok[off + d];
            tmp_8192[off + d] = sf + omega * (sf - s_pass0[off + d]);
        }
        const float re = q4_loop_stream_rms(tmp_8192 + off, D, 1e-6f);
        const float sc = (re > 0.0f) ? (rf / re) : 1.0f;
        for (uint32_t d = 0u; d < D; d++) {
            R_tok[off + d] = tmp_8192[off + d] * sc;
        }
    }
}

static __attribute__((noinline)) void q4_loop_snapshot_core_gdn(q4_engine_ctx_t *ctx) {
    if (!ctx || !ctx->state || !ctx->loop_rt.snap_s || !ctx->loop_rt.snap_conv) return;
    q4_deltanet_materialize_s_f32(ctx, 0x3FFFFFFFu);
    const size_t s_el = (size_t)Q4_GDN_HEADS_V * 128u * 128u;
    const size_t c_el = (size_t)(Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM;
    for (uint32_t ci = 0u; ci < ctx->loop_rt.n_core_gdn; ci++) {
        const uint32_t l = ctx->loop_rt.core_gdn_layers[ci];
        const int8_t gsi = ctx->gdn_slot[l];
        if (gsi < 0) continue;
        const uint32_t gslot = (uint32_t)gsi;
        float *dst_s = ctx->loop_rt.snap_s    + (size_t)ci * s_el;
        float *dst_c = ctx->loop_rt.snap_conv + (size_t)ci * c_el;
        if (ctx->state->gdn_s_vaddr) {
            const uint32_t gbit = (gslot < 32u) ? (1u << gslot) : 0u;
            if (ctx->state->gdn_state_dtype == 1u) {
                const uint16_t *src16 = (const uint16_t *)(uintptr_t)ctx->state->gdn_s_vaddr
                                        + (size_t)gslot * s_el;
                if (ctx->gdn_s_dma_written & gbit) {
                    q4_dcache_invalidate(src16, s_el * sizeof(uint16_t));
                    ctx->gdn_s_dma_written &= ~gbit;
                }
#ifdef __hexagon__
                if ((((uintptr_t)src16 | (uintptr_t)dst_s) & 127u) == 0u) {
                    q4_hvx_f16_to_f32_v81(src16, dst_s, (uint32_t)s_el);
                } else
#endif
                for (size_t i = 0u; i < s_el; i++) dst_s[i] = q4_f16_to_f32_bits(src16[i]);
            } else {
                const float *src32 = (const float *)(uintptr_t)ctx->state->gdn_s_vaddr
                                     + (size_t)gslot * s_el;
                if (ctx->gdn_s_dma_written & gbit) {
                    q4_dcache_invalidate(src32, s_el * sizeof(float));
                    ctx->gdn_s_dma_written &= ~gbit;
                }
                memcpy(dst_s, src32, s_el * sizeof(float));
            }
            q4_dcache_clean(dst_s, s_el * sizeof(float));
        }
        if (ctx->state->gdn_conv_vaddr) {
            const float *src_c = (const float *)(uintptr_t)ctx->state->gdn_conv_vaddr
                                 + (size_t)gslot * c_el;
            memcpy(dst_c, src_c, c_el * sizeof(float));
        }
    }
}

/* =========================================================================
 * v1.3.0 Track A (#964 / #963): Harmony D0.5 Adaptive UFS 4.1 MoE Prefetch
 *   - Discovers 48 KiB uncached q4_d05_mailbox_t at tail of EXP_SLOT_TABLE.
 *   - Runs HC_FFN(l)(R_post_moe[l-1]) + W_gate[l] right after HC_ATTN(l)
 *     (before GDN/QSA(l)) when d05_active==1, overlapping GDN/QSA(l)+HC_FFN(l).
 *   - 0.00 ms warm 16 GB tax when auto-skip pauses (!d05_active).
 *   - DSP NEVER blocks on Host CL1 pf_ack_seq / actual_ack_seq.
 * ========================================================================= */
static q4_d05_mailbox_t *q4_d05_resolve_mb(q4_engine_ctx_t *ctx,
                                           q4_exp_cache_hdr_t **chdr_out) {
    if (chdr_out) *chdr_out = NULL;
    if (!ctx || !ctx->state || ctx->state->exp_cache_hdr_vaddr == 0ULL) return NULL;
    q4_exp_cache_hdr_t *chdr = (q4_exp_cache_hdr_t *)(uintptr_t)ctx->state->exp_cache_hdr_vaddr;
    if (ctx->d05_cached_chdr != (const void *)chdr) {
        q4_dcache_invalidate(chdr, sizeof(*chdr));
        ctx->d05_cached_chdr = (const void *)chdr;
        ctx->d05_cached_mb   = q4_exp_cache_get_d05_mb(chdr);
        if (ctx->d05_cached_mb) {
            q4_dcache_invalidate(ctx->d05_cached_mb, 128u);
            uint64_t ps = __atomic_load_n(&ctx->d05_cached_mb->pf_seq, __ATOMIC_ACQUIRE);
            uint64_t as = __atomic_load_n(&ctx->d05_cached_mb->actual_seq, __ATOMIC_ACQUIRE);
            if (ps > ctx->d05_pf_seq)     ctx->d05_pf_seq     = ps;
            if (as > ctx->d05_actual_seq) ctx->d05_actual_seq = as;
        }
    }
    if (chdr_out) *chdr_out = chdr;
    return ctx->d05_cached_mb;
}

static void q4_d05_f32_to_f16_row(const float *src, uint16_t *dst,
                                  uint32_t n_elems, uint32_t pad_to,
                                  float scale, int use_ref) {
#ifdef __hexagon__
    if (!use_ref && n_elems == 256u && pad_to == 256u) {
        q4_hvx_f32_to_f16_scale_256_v81(src, dst, scale);
        return;
    }
    if (!use_ref && n_elems == 2048u && pad_to == 2048u) {
        for (uint32_t d = 0u; d < 2048u; d += 256u) {
            q4_hvx_f32_to_f16_scale_256_v81(src + d, dst + d, scale);
        }
        return;
    }
#else
    (void)use_ref;
#endif
    for (uint32_t i = 0u; i < n_elems; ++i) {
        dst[i] = q4_f32_to_f16_bits(src[i] * scale);
    }
    for (uint32_t i = n_elems; i < pad_to; ++i) {
        dst[i] = 0u;
    }
}

/* #1037: Fast O(256) resident check BEFORE HC_ATTN(l) & D0.5 HC_FFN(l).
 * Returns 0 iff every expert in layer l is already resident in T1/T2 SLRU (skips 5.02 MiB
 * HC_FFN+w_rtr in 0.2 us AND keeps HC_ATTN -> next_mix_w preload intact!). */
static int q4_d05_layer_has_uncached(const q4_engine_ctx_t *ctx, const q4_exp_cache_hdr_t *chdr,
                                     uint32_t l, uint32_t n_exp) {
    if (!chdr || chdr->magic != 0x43584534u || chdr->max_slots == 0u) return 1;
    if (chdr->n_layers_indexed > 0u && l >= chdr->n_layers_indexed) return 0;
    const uint32_t max_slots    = chdr->max_slots;
    const uint32_t n_layers_tot = ctx->rm_hdr ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    if (chdr->n_pinned_slots >= max_slots && max_slots >= n_layers_tot * n_exp) {
        return 0;
    }
    const uint32_t *lookup = (const uint32_t *)((const uint8_t *)chdr + chdr->lookup_table_off);
    q4_dcache_invalidate(&lookup[(size_t)l * n_exp], (size_t)n_exp * sizeof(uint32_t));
    for (uint32_t e = 0u; e < n_exp; ++e) {
        if (__atomic_load_n(&lookup[(size_t)l * n_exp + e], __ATOMIC_ACQUIRE) >= max_slots) {
            return 1;
        }
    }
    return 0;
}

static __attribute__((noinline)) void q4_d05_run_lookahead(
    q4_engine_ctx_t *ctx, uint32_t l, const float *R, uint32_t K,
    const q4_tensor_view_t *next_mix_w, uint32_t next_mix_rows,
    int prechecked_has_unc, uint32_t step_flags) {
    const uint32_t n_layers_tot = (ctx && ctx->rm_hdr && ctx->rm_hdr->n_layers > 0u)
                                ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    if (!ctx || !R || l == 0u || l >= n_layers_tot || l >= Q4_TRUNK_LAYERS ||
        K == 0u || K > Q4_D05_MAX_K) return;
    q4_exp_cache_hdr_t *chdr = NULL;
    q4_d05_mailbox_t *mb = q4_d05_resolve_mb(ctx, &chdr);
    if (!mb) return;

    if (!ctx->d05_active) {
        ctx->d05_auto_skips++;
        ctx->d05_pending_early[l] = 0u;
        return;
    }

    const int is_zeroshot = ((step_flags & Q4_STEP_FLAG_D05_HC_ZEROSHOT) != 0u) ? 1 : 0;
    const uint32_t n_exp = ctx->rm_hdr ? ctx->rm_hdr->n_experts : Q4_NUM_EXPERTS;
    const q4_tensor_view_t *w_rtr = &ctx->layer_t[l][Q4_TID_FFN_GATE_INP];
    if (!w_rtr->data || n_exp == 0u || n_exp > Q4_NUM_EXPERTS ||
        !ctx->buf_out || !ctx->buf_qkvz) {
        return;
    }

    /* #1037: 0.2 us fast-path when every expert in layer l is ALREADY resident (n_uncached == 0):
     * skip 4.27 MiB HC_FFN(l) + 0.75 MiB w_rtr completely while emitting exact short-circuit CL0! */
    const int has_unc = (prechecked_has_unc >= 0)
                      ? prechecked_has_unc
                      : q4_d05_layer_has_uncached(ctx, chdr, l, n_exp);
    if (!has_unc) {
        ctx->d05_short_circuits++;
        ctx->d05_pending_early[l] = 0u;
        mb->target_layer       = l;
        mb->batch_k            = is_zeroshot ? 1u : K;
        mb->n_cands            = 0u;
        for (uint32_t ci = 0u; ci < Q4_D05_POOL_P; ++ci) {
            mb->cands[ci].eid         = 0u;
            mb->cands[ci].margin_q8_8 = 0;
        }
        mb->dsp_auto_skips     = ctx->d05_auto_skips;
        mb->dsp_short_circuits = ctx->d05_short_circuits;
        mb->flags              = (mb->flags & Q4_D05_FLAG_HAS_ACTUAL_PREV) |
                                 Q4_D05_FLAG_SHORT_CIRCUITED |
                                 (is_zeroshot ? Q4_D05_FLAG_ZERO_SHOT_HC_FFN : 0u);
        __atomic_store_n(&mb->pf_seq, ++ctx->d05_pf_seq, __ATOMIC_RELEASE);
        q4_dcache_clean(mb, 128u);
        return;
    }

    /* 1. Non-mutating HC_FFN(l)(R_post_moe[l-1]) -> dead ctx->buf_out [K_pf, 2048].
     *    EG-B4 zero-shot runs anchor token 0 only (K_pf=1) to keep verify overhead tiny!
     *    #1037: Preload next_mix_w (w_qkv/w_q) into dead VTCM[0] behind HC_FFN w_up compute
     *    (survives P12_BF16 w_rtr without draining -> recovers 100% of GDN/QSA preload!). */
    const uint32_t K_pf = is_zeroshot ? 1u : K;
    float *x_d05        = ctx->buf_out;
    float *early_logits = ctx->buf_qkvz;         /* [K_pf, n_exp] <= 2048 floats */
    float *best_m       = early_logits + 2048u;  /* [n_exp] 0 B stack! */
    const int use_ref   = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;

    q4_hc_read_ex(ctx, R, K_pf,
                  &ctx->layer_t[l][Q4_TID_HC_FFN_NORM],
                  &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN_INJECT],
                  &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN],
                  NULL,
                  &ctx->layer_t[l][Q4_TID_HC_FFN_UP],
                  next_mix_w, next_mix_rows,
                  step_flags, x_d05, NULL);

    /* 2. Provisional router logits W_gate[l] @ x_d05 -> early_logits [K_pf, n_exp] */
    q4_linear_f32(ctx, w_rtr, x_d05, K_pf, 0u, n_exp, step_flags, early_logits, n_exp);

    /* 3. Per-token top_k threshold (shared by EG-B4 zero-shot & legacy D0.5 MLP) */
    const uint32_t hdr_tk = (ctx->rm_hdr && ctx->rm_hdr->n_experts_used > 0u)
                          ? ctx->rm_hdr->n_experts_used : Q4_TOP_K_EXPERTS;
    uint32_t top_k = ctx->moe_top_k_override ? (uint32_t)ctx->moe_top_k_override : hdr_tk;
    if (top_k == 0u) top_k = Q4_TOP_K_EXPERTS;
    if (top_k > Q4_MOE_MAX_TOP_K) top_k = Q4_MOE_MAX_TOP_K;
    if (top_k > n_exp) top_k = n_exp;

    const uint32_t max_slots = (chdr && chdr->magic == 0x43584534u) ? chdr->max_slots : 0u;
    const uint32_t *lookup = (chdr && chdr->magic == 0x43584534u && max_slots > 0u)
                           ? (const uint32_t *)((const uint8_t *)chdr + chdr->lookup_table_off) : NULL;

    /* EG-B4 Zero-Shot L->L+1 hc_ffn + router prefetch (87.27% cold recall@16, 91.82% LRU-filtered):
     *   - Select exact top-16 experts from anchor token 0's Layer l router logits.
     *   - Filter against resident lookup table (skip all cached experts!).
     *   - Hard-cap at <= 4 cold misses/layer (Q4_D05_ZEROSHOT_MAX_COLD) to protect UFS IOPS.
     *   - Emit ONLY 128 B CL0 (0x 36 KiB payload write, 0x actual_logits_f16 feedback!). */
    if (is_zeroshot) {
        const uint32_t k16 = (n_exp < Q4_D05_ZEROSHOT_TOP_K) ? n_exp : Q4_D05_ZEROSHOT_TOP_K;
        uint16_t t16_e[Q4_D05_ZEROSHOT_TOP_K];
        float    t16_v[Q4_D05_ZEROSHOT_TOP_K];
        uint32_t n16 = 0u;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const float v = isfinite(early_logits[e]) ? early_logits[e] : -1e30f;
            if (n16 < k16) {
                uint32_t p = n16++;
                while (p > 0u && v > t16_v[p - 1u]) {
                    t16_v[p] = t16_v[p - 1u];
                    t16_e[p] = t16_e[p - 1u];
                    p--;
                }
                t16_v[p] = v;
                t16_e[p] = (uint16_t)e;
            } else if (v > t16_v[k16 - 1u]) {
                uint32_t p = k16 - 1u;
                while (p > 0u && v > t16_v[p - 1u]) {
                    t16_v[p] = t16_v[p - 1u];
                    t16_e[p] = t16_e[p - 1u];
                    p--;
                }
                t16_v[p] = v;
                t16_e[p] = (uint16_t)e;
            }
        }
        const float th = (n16 > 0u)
                       ? t16_v[(top_k <= n16) ? (top_k - 1u) : (n16 - 1u)]
                       : 0.0f;
        uint16_t cold_e[Q4_D05_ZEROSHOT_MAX_COLD];
        float    cold_m[Q4_D05_ZEROSHOT_MAX_COLD];
        uint32_t n_cold = 0u;
        for (uint32_t i = 0u; i < n16 && n_cold < Q4_D05_ZEROSHOT_MAX_COLD; ++i) {
            const uint32_t e = (uint32_t)t16_e[i];
            if (lookup) {
                const uint32_t sidx = __atomic_load_n(&lookup[(size_t)l * n_exp + e], __ATOMIC_ACQUIRE);
                if (sidx < max_slots) continue; /* Resident in T1/T2 SLRU */
            }
            cold_e[n_cold] = (uint16_t)e;
            cold_m[n_cold] = t16_v[i] - th;
            n_cold++;
        }
        const int is_sc = (n_cold == 0u) ? 1 : 0;
        if (is_sc) ctx->d05_short_circuits++;
        ctx->d05_pending_early[l] = 0u;
        mb->target_layer          = l;
        mb->batch_k               = 1u;
        mb->n_cands               = n_cold;
        for (uint32_t ci = 0u; ci < Q4_D05_POOL_P; ++ci) {
            if (ci < n_cold) {
                const float mq = cold_m[ci] * 256.0f;
                int32_t qi = (mq >= 32767.0f) ? 32767
                           : ((mq <= -32768.0f) ? -32768
                           : (int32_t)((mq >= 0.0f) ? (mq + 0.5f) : (mq - 0.5f)));
                mb->cands[ci].eid         = cold_e[ci];
                mb->cands[ci].margin_q8_8 = (int16_t)qi;
            } else {
                mb->cands[ci].eid         = 0u;
                mb->cands[ci].margin_q8_8 = 0;
            }
        }
        mb->dsp_auto_skips     = ctx->d05_auto_skips;
        mb->dsp_short_circuits = ctx->d05_short_circuits;
        uint32_t fl = (mb->flags & Q4_D05_FLAG_HAS_ACTUAL_PREV) | Q4_D05_FLAG_ZERO_SHOT_HC_FFN;
        if (is_sc) fl |= Q4_D05_FLAG_SHORT_CIRCUITED;
        mb->flags = fl;
        __atomic_store_n(&mb->pf_seq, ++ctx->d05_pf_seq, __ATOMIC_RELEASE);
        q4_dcache_clean(mb, 128u);
        return;
    }

    for (uint32_t t = 0u; t < K; ++t) {
        const float *rl = early_logits + (size_t)t * n_exp;
        float topv[Q4_MOE_MAX_TOP_K];
        for (uint32_t k = 0u; k < top_k; ++k) topv[k] = -1e30f;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const float v = isfinite(rl[e]) ? rl[e] : -1e30f;
            if (v > topv[top_k - 1u]) {
                uint32_t p = top_k - 1u;
                while (p > 0u && v > topv[p - 1u]) {
                    topv[p] = topv[p - 1u];
                    p--;
                }
                topv[p] = v;
            }
        }
        const float th = topv[top_k - 1u];
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const float v = isfinite(rl[e]) ? rl[e] : -1e30f;
            const float m = v - th;
            if (t == 0u || m > best_m[e]) best_m[e] = m;
        }
    }

    /* 4. Filter uncached experts via sh_lookup[l] (already invalidated in q4_d05_layer_has_uncached!) */
    uint16_t top_e[Q4_D05_POOL_P];
    float    top_m[Q4_D05_POOL_P];
    uint32_t n_cands = 0u;
    for (uint32_t e = 0u; e < n_exp; ++e) {
        if (lookup) {
            uint32_t sidx = __atomic_load_n(&lookup[(size_t)l * n_exp + e], __ATOMIC_ACQUIRE);
            if (sidx < max_slots) continue; /* Resident in T1/T2 SLRU */
        }
        const float m = best_m[e];
        if (n_cands < Q4_D05_POOL_P) {
            uint32_t p = n_cands++;
            while (p > 0u && m > top_m[p - 1u]) {
                top_m[p] = top_m[p - 1u];
                top_e[p] = top_e[p - 1u];
                p--;
            }
            top_m[p] = m;
            top_e[p] = (uint16_t)e;
        } else if (m > top_m[Q4_D05_POOL_P - 1u]) {
            uint32_t p = Q4_D05_POOL_P - 1u;
            while (p > 0u && m > top_m[p - 1u]) {
                top_m[p] = top_m[p - 1u];
                top_e[p] = top_e[p - 1u];
                p--;
            }
            top_m[p] = m;
            top_e[p] = (uint16_t)e;
        }
    }

    /* 5. Read Host CL1 host_ring_full_mask & evaluate <-2.5f pre-SGEMM short-circuit */
    q4_dcache_invalidate((const uint8_t *)mb + 128u, 128u);
    const uint64_t full_mask = __atomic_load_n(&mb->host_ring_full_mask, __ATOMIC_ACQUIRE);
    const int is_sc = (n_cands == 0u) ||
                      ((((full_mask >> l) & 1ULL) != 0ULL) && (top_m[0] < -2.5f));

    /* 6. Write uncached payload (skip 32 KiB x_norm_f16 & 4 KiB early_logits on short-circuit!) */
    if (!is_sc) {
        for (uint32_t t = 0u; t < K; ++t) {
            q4_d05_f32_to_f16_row(early_logits + (size_t)t * n_exp,
                                  mb->early_logits_f16[t], n_exp, 256u, 1.0f, use_ref);
            const float *xt = x_d05 + (size_t)t * Q4_HIDDEN_SIZE;
            float ss = 0.0f;
#ifdef __hexagon__
            if (!use_ref && (((uintptr_t)xt & 127u) == 0u)) {
                ss = q4_hvx_sum_sq_f32_v81(xt, Q4_HIDDEN_SIZE);
            } else
#endif
            {
                for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; ++d) ss += xt[d] * xt[d];
            }
            const float inv_n = (ss > 1e-24f) ? (1.0f / sqrtf(ss)) : 0.0f;
            q4_d05_f32_to_f16_row(xt, mb->x_norm_f16[t],
                                  Q4_HIDDEN_SIZE, Q4_HIDDEN_SIZE, inv_n, use_ref);
        }
        q4_dcache_clean(mb->early_logits_f16, (size_t)K * 256u * sizeof(uint16_t));
        q4_dcache_clean(mb->x_norm_f16,       (size_t)K * Q4_HIDDEN_SIZE * sizeof(uint16_t));
        ctx->d05_pending_early[l] = 1u;
    } else {
        ctx->d05_short_circuits++;
        ctx->d05_pending_early[l] = 0u;
    }

    /* 7. Populate CL0 & release-store monotonic pf_seq (DSP NEVER waits on pf_ack_seq!) */
    mb->target_layer       = l;
    mb->batch_k            = K;
    mb->n_cands            = n_cands;
    for (uint32_t ci = 0u; ci < Q4_D05_POOL_P; ++ci) {
        if (ci < n_cands) {
            const float mq = top_m[ci] * 256.0f;
            int32_t qi = (mq >= 32767.0f) ? 32767
                       : ((mq <= -32768.0f) ? -32768
                       : (int32_t)((mq >= 0.0f) ? (mq + 0.5f) : (mq - 0.5f)));
            mb->cands[ci].eid         = top_e[ci];
            mb->cands[ci].margin_q8_8 = (int16_t)qi;
        } else {
            mb->cands[ci].eid         = 0u;
            mb->cands[ci].margin_q8_8 = 0;
        }
    }
    mb->dsp_auto_skips     = ctx->d05_auto_skips;
    mb->dsp_short_circuits = ctx->d05_short_circuits;
    uint32_t fl = mb->flags & Q4_D05_FLAG_HAS_ACTUAL_PREV;
    if (is_sc) fl |= Q4_D05_FLAG_SHORT_CIRCUITED;
    mb->flags = fl;
    __atomic_store_n(&mb->pf_seq, ++ctx->d05_pf_seq, __ATOMIC_RELEASE);
    q4_dcache_clean(mb, 128u);
}

void q4_d05_on_real_router(q4_engine_ctx_t *ctx, uint32_t layer_id,
                           const float *r_logits, uint32_t batch_k,
                           uint32_t n_exp, uint32_t step_flags) {
    if (!ctx || !r_logits || !(step_flags & Q4_STEP_FLAG_PREFETCH_D05) ||
        batch_k == 0u || batch_k > Q4_D05_MAX_K ||
        layer_id == 0u || layer_id >= Q4_TRUNK_LAYERS || ctx->loop_extra_pass) {
        return;
    }
    /* #1037: Skip actual_logits_f16 pack + 2x dcache_clean whenever layer was short-circuited/paused! */
    if (!ctx->d05_pending_early[layer_id]) return;
    q4_d05_mailbox_t *mb = q4_d05_resolve_mb(ctx, NULL);
    if (!mb) return;

    ctx->d05_pending_early[layer_id] = 0u;
    const uint32_t ne = (n_exp > 256u) ? 256u : n_exp;
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    for (uint32_t t = 0u; t < batch_k; ++t) {
        q4_d05_f32_to_f16_row(r_logits + (size_t)t * n_exp,
                              mb->actual_logits_f16[t], ne, 256u, 1.0f, use_ref);
    }
    q4_dcache_clean(mb->actual_logits_f16, (size_t)batch_k * 256u * sizeof(uint16_t));
    mb->actual_layer       = layer_id;
    mb->actual_batch_k     = batch_k;
    mb->flags             |= Q4_D05_FLAG_HAS_ACTUAL_PREV;
    mb->dsp_auto_skips     = ctx->d05_auto_skips;
    mb->dsp_short_circuits = ctx->d05_short_circuits;
    __atomic_store_n(&mb->actual_seq, ++ctx->d05_actual_seq, __ATOMIC_RELEASE);
    q4_dcache_clean(mb, 128u);
}

void q4_d05_on_layer_misses(q4_engine_ctx_t *ctx, uint32_t layer_id,
                            uint32_t batch_k, uint32_t n_misses,
                            uint32_t step_flags) {
    (void)layer_id;
    if (!ctx || !(step_flags & (Q4_STEP_FLAG_PREFETCH_D05 | Q4_STEP_FLAG_D05_HC_ZEROSHOT)) ||
        batch_k == 0u || batch_k > Q4_D05_MAX_K || ctx->loop_extra_pass) {
        return;
    }
    ctx->d05_ema = 0.97f * ctx->d05_ema + 0.03f * (float)n_misses;
    const float    pause_ema  = (batch_k == 1u) ? 0.75f : 1.75f;
    const float    resume_ema = (batch_k == 1u) ? 1.15f : 2.15f;
    const uint32_t spike_miss = (batch_k == 1u) ? 2u    : 4u;
    if (ctx->d05_active && ctx->d05_ema < pause_ema && n_misses < spike_miss) {
        ctx->d05_active = 0u;
    } else if (!ctx->d05_active && (ctx->d05_ema > resume_ema || n_misses >= spike_miss)) {
        ctx->d05_active = 1u;
    }
}

static void q4_d05_sync_telemetry(q4_engine_ctx_t *ctx) {
    q4_d05_mailbox_t *mb = q4_d05_resolve_mb(ctx, NULL);
    if (!mb) return;
    mb->dsp_auto_skips     = ctx->d05_auto_skips;
    mb->dsp_short_circuits = ctx->d05_short_circuits;
    if (!ctx->d05_active) mb->flags |=  Q4_D05_FLAG_AUTO_SKIP_PAUSED;
    else                  mb->flags &= ~Q4_D05_FLAG_AUTO_SKIP_PAUSED;
    q4_dcache_clean(mb, 128u);
}

/* Single trunk layer execution (shared by normal forward & Q4LP Core replay; small stack!). */
static __attribute__((noinline)) int q4_engine_run_layer(
    q4_engine_ctx_t *ctx, uint32_t l, float *R, uint32_t K,
    uint32_t pos_start, const int32_t *pos_3d,
    const float *ple_emb_f32, float *df_taps,
    const uint32_t *tap_layers, uint32_t tap_style,
    uint64_t qmask, uint32_t step_flags,
    uint32_t loop_end, uint32_t n_layers, uint32_t stop_l,
    int is_final_slice, int allow_next_prekick, q4_prof_t *prof) {
    if (l >= Q4_TRUNK_LAYERS) return Q4_ERR_INVALID_ARG;
    float *inj_buf = ctx->hc_inj_buf; /* Arm 28a (B4): off-stack -> ~360 B frame! */
    if (l == Q4_PLE_LAYER_ID && ple_emb_f32) {
        q4_vtcm_preload_drain(ctx);
        q4_ple_layer1_forward(ctx, R, K, ple_emb_f32, step_flags, prof);
    }

    const int is_qsa_l = q4_layer_is_qsa(qmask, l) ? 1 : 0;
    const q4_tensor_view_t *next_mix_w = NULL;
    uint32_t next_mix_rows = 0u;
    if (is_qsa_l) {
        next_mix_w    = &ctx->layer_t[l][Q4_TID_ATTN_Q];
        next_mix_rows = 8192u;
    } else if (ctx->layer_t[l][Q4_TID_GDN_QKV].data && ctx->layer_t[l][Q4_TID_GDN_GATE].data) {
        next_mix_w    = &ctx->layer_t[l][Q4_TID_GDN_QKV];
        next_mix_rows = 8192u;
    } else if (ctx->layer_t[l][Q4_TID_ATTN_QKV_GATE].data) {
        next_mix_w    = &ctx->layer_t[l][Q4_TID_ATTN_QKV_GATE];
        next_mix_rows = 12288u;
    }

    const float *prev_bo_attn  = ctx->hc_pend_write ? ctx->buf_out     : NULL;
    const float *prev_inj_attn = ctx->hc_pend_write ? ctx->hc_pend_inj : NULL;
    ctx->hc_pend_write = 0u;

    const int want_d05_l = ((step_flags & (Q4_STEP_FLAG_PREFETCH_D05 | Q4_STEP_FLAG_D05_HC_ZEROSHOT)) != 0u &&
                            K >= 1u && K <= Q4_D05_MAX_K &&
                            l >= 1u && l < n_layers && l < Q4_TRUNK_LAYERS &&
                            !ctx->loop_extra_pass) ? 1 : 0;
    q4_exp_cache_hdr_t *d05_chdr = NULL;
    const int d05_mb_ok = (want_d05_l && ctx->d05_active &&
                           q4_d05_resolve_mb(ctx, &d05_chdr) != NULL) ? 1 : 0;
    const uint32_t d05_n_exp = ctx->rm_hdr ? ctx->rm_hdr->n_experts : Q4_NUM_EXPERTS;
    const int d05_has_unc = d05_mb_ok
                          ? q4_d05_layer_has_uncached(ctx, d05_chdr, l,
                                                      (d05_n_exp > 0u && d05_n_exp <= Q4_NUM_EXPERTS)
                                                          ? d05_n_exp : Q4_NUM_EXPERTS)
                          : -1;
    const int d05_will_hc = (d05_has_unc > 0) ? 1 : 0;

    uint64_t hc0 = q4_read_pcycles();
    q4_hc_write_read_fused_ex(ctx, R, K, prev_bo_attn, prev_inj_attn,
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_NORM],
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_DOWN_INJECT],
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_DOWN],
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_INJECT],
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_UP],
                              d05_will_hc ? &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN] : next_mix_w,
                              d05_will_hc ? Q4_HC_LOWRANK                        : next_mix_rows,
                              step_flags, ctx->buf_mixed, inj_buf);
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

    /* v1.3.0 Track A (#964 / #963 / #1037): D0.5 lookahead right after HC_ATTN(l) while R_post_moe[l-1]
     * is hot in CDSP L2, chained with HC_FFN_DOWN preload & next_mix_w preload! */
    if (want_d05_l) {
        q4_d05_run_lookahead(ctx, l, R, K, next_mix_w, next_mix_rows, d05_has_unc, step_flags);
    }

    q4_dbg_emit(ctx, Q4_DBG_POST_HC_ATTN, l, "hc_attn_mixed",
                ctx->buf_mixed + (size_t)(K - 1u) * Q4_HIDDEN_SIZE,
                Q4_HIDDEN_SIZE * sizeof(float));

    /* DFlash2 block-input tap: capture mixed (x_attn) at layer (target_id + 1).
     * During Q4LP extra passes, overwrites slots L20/L24 with final-pass taps (NG-ARCH-02!). */
    if (df_taps && tap_style == Q4_DF_TAP_BLOCK_INPUT) {
        for (uint32_t ti = 0u; ti < Q4_DF_NUM_TAPS; ti++) {
            if (l == tap_layers[ti] + 1u) {
                for (uint32_t t = 0u; t < K; t++) {
                    memcpy(df_taps + (size_t)t * 10240u + (size_t)ti * 2048u,
                           ctx->buf_mixed + (size_t)t * 2048u,
                           2048u * sizeof(float));
                }
            }
        }
    }

    int rc;
    if (is_qsa_l) {
        rc = q4_qsa_layer_forward(ctx, l, ctx->buf_mixed, K, pos_start,
                                  pos_3d, step_flags, ctx->buf_out, prof);
    } else {
        rc = q4_deltanet_layer_forward(ctx, l, ctx->buf_mixed, K,
                                       step_flags, ctx->buf_out, prof);
    }
    if (rc != Q4_OK) return rc;

    const int use_ref_l = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    hc0 = q4_read_pcycles();
#ifdef __hexagon__
    q4_hc_prekick_down(ctx, &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN], K, step_flags);
#endif
    const q4_tensor_view_t *w_router_l = &ctx->layer_t[l][Q4_TID_FFN_GATE_INP];
    q4_hc_write_read_fused_ex(ctx, R, K, ctx->buf_out, inj_buf,
                              &ctx->layer_t[l][Q4_TID_HC_FFN_NORM],
                              &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN_INJECT],
                              &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN],
                              &ctx->layer_t[l][Q4_TID_HC_FFN_INJECT],
                              &ctx->layer_t[l][Q4_TID_HC_FFN_UP],
                              w_router_l, w_router_l->n_rows,
                              step_flags, ctx->buf_mixed, inj_buf);
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

    rc = q4_moe_layer_forward(ctx, l, ctx->buf_mixed, K, step_flags, ctx->buf_out, prof);
    if (rc != Q4_OK) return rc;

    hc0 = q4_read_pcycles();
#ifdef __hexagon__
    if (allow_next_prekick) {
        if (l + 1u < loop_end && l + 1u < Q4_TRUNK_LAYERS) {
            if (!(l + 1u == Q4_PLE_LAYER_ID && ple_emb_f32 != NULL)) {
                q4_hc_prekick_down(ctx, &ctx->layer_t[l + 1u][Q4_TID_HC_ATTN_DOWN], K, step_flags);
            }
        } else if (l + 1u == n_layers && is_final_slice &&
                   !((step_flags & Q4_STEP_FLAG_STOP_AFTER_LAYER) && stop_l + 1u < n_layers)) {
            q4_hc_prekick_down(ctx, &ctx->global_t[Q4_TID_OUTPUT_HC_DOWN], K, step_flags);
        }
    }
#else
    (void)loop_end; (void)n_layers; (void)stop_l; (void)is_final_slice; (void)allow_next_prekick;
#endif
    /* Wave-9 Pillar 2: Defer FFN hc_write into next layer's attn hc_read (all 79 interior transitions!)
     * whenever next layer runs immediately without PLE/debug/BLOCK_OUTPUT tap barriers. */
    const int can_defer_ffn_wr = (!use_ref_l && allow_next_prekick && l + 1u < loop_end &&
                                  !(l + 1u == Q4_PLE_LAYER_ID && ple_emb_f32 != NULL) &&
                                  !(df_taps && tap_style == Q4_DF_TAP_BLOCK_OUTPUT) &&
                                  !ctx->dbg.on_tensor && !ctx->dbg.buf &&
                                  K <= Q4_MAX_BATCH_K) ? 1 : 0;
    if (can_defer_ffn_wr) {
        memcpy(ctx->hc_pend_inj, inj_buf, (size_t)K * Q4_HC_STREAMS * sizeof(float));
        ctx->hc_pend_write = 1u;
    } else {
        q4_hc_write_ctx(ctx, R, ctx->buf_out, inj_buf, K, use_ref_l);
    }
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

    if (df_taps && tap_style == Q4_DF_TAP_BLOCK_OUTPUT) {
        for (uint32_t ti = 0u; ti < Q4_DF_NUM_TAPS; ti++) {
            if (l == tap_layers[ti]) {
                for (uint32_t t = 0u; t < K; t++) {
                    const float *rt = R + (size_t)t * 8192u;
                    float *dt = df_taps + (size_t)t * 10240u + (size_t)ti * 2048u;
                    for (uint32_t d = 0u; d < 2048u; d++) {
                        dt[d] = 0.25f * (rt[d] + rt[2048u + d] + rt[4096u + d] + rt[6144u + d]);
                    }
                }
            }
        }
    }

    q4_dbg_emit(ctx, Q4_DBG_POST_LAYER_H, l, "layer_residual",
                R + (size_t)(K - 1u) * 8192u, 8192u * sizeof(float));
    return Q4_OK;
}

/* Execute extra passes p = 1..T_max-1 on a single token R_tok using pre-snapshotted Core GDN
 * & read-only Core QSA (Pass 0 already ran and produced s_prev!). */
static __attribute__((noinline)) int q4_loop_run_extra_passes_1tok(
    q4_engine_ctx_t *ctx, float *R_tok, const float *anchor, float *s_prev,
    uint8_t loop_mode, uint32_t pos, const int32_t *pos_3d_tok,
    float *df_taps_tok, const uint32_t *tap_layers, uint32_t tap_style,
    uint64_t qmask, uint32_t step_flags, uint32_t loop_end, uint32_t n_layers,
    uint32_t stop_l, int is_final_slice, q4_prof_t *prof) {
    const q4_loop_header_t *lh = &ctx->loop_rt.hdr;
    const uint32_t core_start = lh->core_start;
    const uint32_t core_end   = lh->core_end;
    uint32_t T_max = (loop_mode == Q4_LOOP_T2) ? 2u
                   : ((loop_mode == Q4_LOOP_T3) ? 3u : lh->num_passes);
    if (T_max > lh->num_passes) T_max = lh->num_passes;

    uint32_t passes_run = 1u;
    uint32_t exit_p1    = 0u;
    uint32_t exit_p2    = 0u;
    if (loop_mode == Q4_LOOP_AUTO && ctx->loop_rt.tau_p1 > 0.0f) {
        if (q4_loop_syndrome_l27(s_prev) < ctx->loop_rt.tau_p1) {
            exit_p1 = 1u;
            T_max   = 1u;
        }
    }

    float *s_pass0 = ctx->loop_rt.ws_buf + 131072u; /* [8192] */
    const float omega = ctx->loop_rt.omega;
    if (T_max > 1u && omega > 0.0f) {
        memcpy(s_pass0, s_prev, 8192u * sizeof(float));
    }

    const size_t s_el = (size_t)Q4_GDN_HEADS_V * 128u * 128u;
    const size_t c_el = (size_t)(Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM;
    int rc = Q4_OK;

    for (uint32_t p = 1u; p < T_max; p++) {
        const uint32_t pi = p - 1u;
        q4_vtcm_preload_drain(ctx);
        q4_loop_workspace_entry(ctx, R_tok, anchor, s_prev, pi, step_flags);

        ctx->loop_extra_pass = 1u;
        for (uint32_t l = core_start; l < core_end; l++) {
            for (uint32_t mi = 0u; mi < lh->n_mixers; mi++) {
                if (lh->mixer_layers[mi] == (int32_t)l) {
                    q4_vtcm_preload_drain(ctx);
                    if (ctx->hc_pend_write) {
                        q4_hc_write_ctx(ctx, R_tok, ctx->buf_out, ctx->hc_pend_inj, 1u,
                                        (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0);
                        ctx->hc_pend_write = 0u;
                    }
                    q4_loop_cross_pass_mixer(ctx, R_tok, s_prev, pi, mi, step_flags);
                    break;
                }
            }
            int8_t ci = ctx->loop_rt.core_gdn_idx[l];
            if (ci >= 0) {
                ctx->loop_core_s_override    = ctx->loop_rt.snap_s    + (size_t)ci * s_el;
                ctx->loop_core_conv_override = ctx->loop_rt.snap_conv + (size_t)ci * c_el;
            } else {
                ctx->loop_core_s_override    = NULL;
                ctx->loop_core_conv_override = NULL;
            }
            rc = q4_engine_run_layer(ctx, l, R_tok, 1u, pos, pos_3d_tok,
                                     NULL, df_taps_tok, tap_layers, tap_style,
                                     qmask, step_flags, loop_end, n_layers, stop_l,
                                     is_final_slice, (l + 1u < core_end) ? 1 : 0, prof);
            if (rc != Q4_OK) break;
        }
        ctx->loop_extra_pass         = 0u;
        ctx->loop_core_s_override    = NULL;
        ctx->loop_core_conv_override = NULL;
        ctx->loop_qsa_k_tmp          = NULL;
        ctx->loop_qsa_v_tmp          = NULL;
        ctx->loop_qsa_batch_k        = 0u;
        if (rc != Q4_OK) return rc;

        memcpy(s_prev, R_tok, 8192u * sizeof(float));
        passes_run++;
        if (loop_mode == Q4_LOOP_AUTO && p == 1u && p + 1u < T_max && ctx->loop_rt.tau_p2 > 0.0f) {
            if (q4_loop_syndrome_l27(s_prev) < ctx->loop_rt.tau_p2) {
                exit_p2 = 1u;
                break;
            }
        }
    }

    if (passes_run > 1u && omega > 0.0f) {
        q4_loop_cd_hidden(R_tok, s_pass0, omega, ctx->loop_rt.ws_buf + 155648u);
    }
    q4_prof_add_loop_stats(prof, passes_run, exit_p1, exit_p2);
    return Q4_OK;
}

/* =========================================================================
 * Full 40-Layer Trunk Forward Pass (Q4_OP_FORWARD_TRUNK)
 * ========================================================================= */

int q4_load_token_embd_f32(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd,
                           uint32_t batch_k, float *emb_out) {
    const uint32_t D = Q4_HIDDEN_SIZE;
    const uint32_t emb_mask = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE;
    if (cmd->tokens_vaddr && q4_df2_should_observe(ctx)) {
        const uint32_t *toks_chk = (const uint32_t *)(uintptr_t)cmd->tokens_vaddr;
        for (uint32_t t = 0u; t < batch_k; t++) {
            q4_df2_observe_tok(ctx, toks_chk[t]);
            if (!q4_df2_should_observe(ctx)) break;
        }
    }
    if ((cmd->flags & emb_mask) && cmd->embd_in_vaddr) {
        const int is_ovr = ((cmd->flags & Q4_STEP_FLAG_EMBD_OVERRIDE) != 0u);
        if (is_ovr && ((cmd->arg[7] & 4ULL) != 0ULL)) {
            /* Optional FP16 vision/text override rows (arg[7] bit 2) */
            const uint16_t *src = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
            for (size_t i = 0; i < (size_t)batch_k * D; i++) {
                emb_out[i] = q4_f16_to_f32_bits(src[i]);
            }
        } else if ((cmd->arg[7] & 1ULL) != 0ULL) {
            const uint16_t *src = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
            for (size_t i = 0; i < (size_t)batch_k * D; i++) {
                emb_out[i] = q4_bf16_to_f32_bits(src[i]);
            }
        } else {
            memcpy(emb_out, (const void *)(uintptr_t)cmd->embd_in_vaddr,
                   (size_t)batch_k * D * sizeof(float));
        }
        return Q4_OK;
    }
    if (!cmd->tokens_vaddr) return Q4_ERR_INVALID_ARG;
    const uint32_t *toks = (const uint32_t *)(uintptr_t)cmd->tokens_vaddr;
    const q4_tensor_view_t *te = &ctx->global_t[Q4_TID_TOKEN_EMBD];
    for (uint32_t t = 0u; t < batch_k; t++) {
        uint32_t tid = toks[t];
        float *dst = emb_out + (size_t)t * D;
        if (te->data) {
            int rc = q4_dequant_row_ref(te->qtype, te->layout_mode, te->flags & Q4_QMODE_MASK,
                                        te->scale_exp_bias, te->data, te->plane_off,
                                        tid, D, dst);
            if (rc != Q4_OK) return rc;
        } else if (ctx->host_row_fn) {
            int rc = ctx->host_row_fn(ctx->host_row_user, Q4_TID_TOKEN_EMBD, tid, dst, D);
            if (rc != Q4_OK) return rc;
        } else {
            return Q4_ERR_INVALID_ARG;
        }
    }
    return Q4_OK;
}

/* =========================================================================
 * Wave-14C-2 + EG-B3: Fail-Closed General K<=8 Ancestor-Closed Tree Validation,
 * Light-First DFS Schedule (proven fork stack <= 2 for all K<=14) & Ancestor Tables
 * ========================================================================= */

static __attribute__((noinline)) int q4_tree_validate_and_build(
        uint32_t K, uint64_t packed_parent, uint64_t packed_depth,
        q4_tree_verify_t *out) {
    if (!out || K == 0u || K > 8u) return Q4_ERR_INVALID_ARG;
    q4_tree_verify_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.k = (uint8_t)K;

    for (uint32_t t = 0u; t < K; t++) {
        tmp.parent[t] = (uint8_t)((packed_parent >> (8u * t)) & 0xFFu);
        tmp.depth[t]  = (uint8_t)((packed_depth  >> (8u * t)) & 0xFFu);
    }
    if (tmp.parent[0] != 0xFFu || tmp.depth[0] != 0u) return Q4_ERR_INVALID_ARG;

    for (uint32_t t = 1u; t < K; t++) {
        const uint8_t p = tmp.parent[t];
        if (p >= (uint8_t)t) return Q4_ERR_INVALID_ARG;
        if (tmp.depth[t] != (uint8_t)(tmp.depth[p] + 1u)) return Q4_ERR_INVALID_ARG;
        tmp.out_deg[p]++;
    }

    uint32_t n_forks = 0u;
    for (uint32_t t = 0u; t < K; t++) {
        if (tmp.out_deg[t] >= 2u) n_forks++;
    }
    tmp.n_forks = (uint8_t)n_forks;

    /* Compute subtree sizes bottom-up (parent[t] < t guarantees reverse topological order). */
    uint8_t sub_sz[8];
    for (uint32_t t = 0u; t < K; t++) sub_sz[t] = 1u;
    for (uint32_t t = K; t > 1u; t--) {
        const uint32_t node = t - 1u;
        sub_sz[tmp.parent[node]] = (uint8_t)(sub_sz[tmp.parent[node]] + sub_sz[node]);
    }

    /* EG-B3: Build light-first DFS execution schedule (heaviest child visited LAST).
     * Peak LIFO fork-stack depth is <= 2 for EVERY rooted tree with K <= 14 (0 extra VTCM!). */
    uint8_t  dfs_stk[8];
    uint32_t dsp   = 0u;
    uint32_t ord_n = 0u;
    dfs_stk[dsp++] = 0u;
    while (dsp > 0u) {
        const uint8_t u = dfs_stk[--dsp];
        if (ord_n >= K) return Q4_ERR_INVALID_ARG;
        tmp.dfs_ord[ord_n++] = u;
        uint8_t  ch[8];
        uint32_t nc = 0u;
        for (uint32_t c = (uint32_t)u + 1u; c < K; c++) {
            if (tmp.parent[c] == u) ch[nc++] = (uint8_t)c;
        }
        /* Sort children descending by (sub_sz[c], c) so LIFO pop visits smallest first, largest last. */
        for (uint32_t i = 1u; i < nc; i++) {
            const uint8_t key = ch[i];
            uint32_t j = i;
            while (j > 0u &&
                   (sub_sz[ch[j - 1u]] < sub_sz[key] ||
                    (sub_sz[ch[j - 1u]] == sub_sz[key] && ch[j - 1u] < key))) {
                ch[j] = ch[j - 1u];
                j--;
            }
            ch[j] = key;
        }
        for (uint32_t i = 0u; i < nc; i++) {
            if (dsp >= 8u) return Q4_ERR_INVALID_ARG;
            dfs_stk[dsp++] = ch[i];
        }
    }
    if (ord_n != K || tmp.dfs_ord[0] != 0u) return Q4_ERR_INVALID_ARG;

    /* Fail-closed verification of LIFO fork-stack contiguity (<= 2 concurrent fork slots in VTCM s_tile). */
    uint8_t  f_node[2] = { 0u, 0u };
    uint8_t  f_rem[2]  = { 0u, 0u };
    uint32_t sp = 0u;
    uint8_t  cur = 0xFFu;
    for (uint32_t step = 0u; step < K; step++) {
        const uint8_t t = tmp.dfs_ord[step];
        if (step > 0u && tmp.parent[t] != cur) {
            if (sp == 0u || f_node[sp - 1u] != tmp.parent[t]) return Q4_ERR_INVALID_ARG;
            if (--f_rem[sp - 1u] == 0u) sp--;
        }
        cur = t;
        if (tmp.out_deg[t] >= 2u) {
            if (sp >= 2u) return Q4_ERR_INVALID_ARG;
            f_node[sp] = t;
            f_rem[sp]  = (uint8_t)(tmp.out_deg[t] - 1u);
            sp++;
        }
    }
    if (sp != 0u) return Q4_ERR_INVALID_ARG;

    /* Derive exact QSA ancestor attention bitmask & GDN/PLE conv1d ancestor lag table. */
    tmp.attn_mask[0] = 1u;
    for (uint32_t t = 1u; t < K; t++) {
        tmp.attn_mask[t] = (uint8_t)(tmp.attn_mask[tmp.parent[t]] | (1u << t));
    }
    for (uint32_t t = 0u; t < K; t++) {
        uint8_t cur_a = tmp.parent[t];
        int8_t  hist_lag = -1;
        for (uint32_t d = 0u; d < 9u; d++) {
            if (cur_a != 0xFFu) {
                tmp.anc[t][d] = (int8_t)cur_a;
                cur_a = tmp.parent[cur_a];
            } else {
                tmp.anc[t][d] = hist_lag--;
            }
        }
    }
    tmp.active = 1u;
    *out = tmp;
    return Q4_OK;
}

int q4_tree_validate_win_path(const q4_engine_ctx_t *ctx, uint32_t n_keep,
                              uint64_t packed_win_path, uint8_t out_win_path[8]) {
    if (!ctx || !out_win_path || !ctx->shadow.active) return Q4_ERR_INVALID_ARG;
    if (n_keep == 0u || n_keep > ctx->shadow.batch_k || n_keep > 8u) return Q4_ERR_INVALID_ARG;
    memset(out_win_path, 0, 8u);
    for (uint32_t i = 0u; i < n_keep; i++) {
        out_win_path[i] = (uint8_t)((packed_win_path >> (8u * i)) & 0xFFu);
    }
    if (out_win_path[0] != 0u) return Q4_ERR_INVALID_ARG;
    for (uint32_t i = 1u; i < n_keep; i++) {
        if (out_win_path[i] <= out_win_path[i - 1u] ||
            out_win_path[i] >= ctx->shadow.batch_k) {
            return Q4_ERR_INVALID_ARG;
        }
        if (ctx->shadow.is_tree) {
            if (ctx->shadow.tree_parent[out_win_path[i]] != out_win_path[i - 1u]) {
                return Q4_ERR_INVALID_ARG;
            }
        } else if (out_win_path[i] != (uint8_t)i) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    return Q4_OK;
}

static int q4_agent_check_preempt_single(q4_engine_ctx_t *ctx, uint32_t l,
                                         float *R, uint32_t K, uint32_t step_flags,
                                         q4_cpl_t *cpl);

int q4_engine_forward_trunk(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd || !ctx->state) return Q4_ERR_NOT_INIT;
    const uint32_t K = cmd->batch_k;
    if (K == 0u || K > ctx->max_batch_k) return Q4_ERR_INVALID_ARG;
    q4_tp_flush_pending(ctx, (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0, NULL);
    if (cmd->moe_top_k > Q4_MOE_MAX_TOP_K ||
        cmd->moe_norm_cal > Q4_MOE_CAL_TOKEN_ALPHA ||
        cmd->moe_k_train > Q4_MOE_MAX_TOP_K) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint8_t loop_mode  = q4_cmd_get_loop_mode(cmd);
    const uint8_t loop_flags = q4_cmd_get_loop_flags(cmd);
    if (loop_mode > Q4_LOOP_T3) return Q4_ERR_INVALID_ARG;
    if (loop_mode != Q4_LOOP_OFF) {
        const uint64_t bva = q4_state_get_loop_bind_vaddr(ctx->state);
        if (bva == 0ULL) return Q4_ERR_NOT_INIT;
        if (!ctx->loop_rt.bound || ctx->loop_rt.bind_vaddr != bva) {
            int brc = q4_loop_bind_sidecar(ctx);
            if (brc != Q4_OK) return brc;
        }
        if (!ctx->loop_rt.bound) return Q4_ERR_NOT_INIT;
        if ((loop_flags & Q4_LOOP_CMD_STRICT_LORA0) && ctx->loop_rt.hdr.lora_b_param_count != 0u) {
            return Q4_ERR_INVALID_ARG;
        }
    }

    const uint32_t n_layers = ctx->rm_hdr ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    if (n_layers == 0u || n_layers > Q4_TRUNK_LAYERS) return Q4_ERR_INVALID_ARG;
    const int is_range = (cmd->flags & Q4_STEP_FLAG_LAYER_RANGE) ? 1 : 0;
    uint32_t start_l = 0u;
    uint32_t end_l   = n_layers;
    if (is_range) {
        start_l = (uint32_t)cmd->start_layer;
        end_l   = (cmd->end_layer == 0u) ? n_layers : (uint32_t)cmd->end_layer;
        /* Canonical half-open [start_layer, end_layer) semantics (#135), plus Wave 4E
         * post-final-layer resume (start_l == end_l == n_layers with RESIDUAL_IN). */
        const int post_final_resume = (start_l == n_layers && end_l == n_layers &&
                                       (cmd->flags & Q4_STEP_FLAG_RESIDUAL_IN) != 0u &&
                                       cmd->embd_in_vaddr != 0ULL) ? 1 : 0;
        if ((!post_final_resume && start_l >= end_l) || end_l > n_layers) return Q4_ERR_INVALID_ARG;
    }
    const uint32_t stop_l = (cmd->flags & Q4_STEP_FLAG_STOP_AFTER_LAYER)
                          ? cmd->layer_id : (n_layers - 1u);
    const uint32_t loop_end = (stop_l + 1u < end_l) ? (stop_l + 1u) : end_l;
    const int is_first_slice = (start_l == 0u);
    const int is_final_slice = (end_l == n_layers);

    const int is_tree_verify = (cmd->flags & Q4_STEP_FLAG_TREE_VERIFY) ? 1 : 0;
    if (is_tree_verify) {
        if (!(cmd->flags & Q4_STEP_FLAG_VERIFY_NOMUT) || loop_mode != Q4_LOOP_OFF) {
            return Q4_ERR_INVALID_ARG;
        }
        int trc = q4_tree_validate_and_build(K, cmd->arg[5], cmd->arg[6], &ctx->tree);
        if (trc != Q4_OK) {
            ctx->tree.active = 0u;
            return trc;
        }
    } else {
        ctx->tree.active = 0u;
    }

    if (cmd->flags & Q4_STEP_FLAG_VERIFY_NOMUT) {
        if (is_first_slice || !ctx->shadow.active ||
            ctx->shadow.batch_k != K || ctx->shadow.pos_start != cmd->pos_start) {
            int rc_s = q4_ensure_shadow(ctx, K);
            if (rc_s != Q4_OK) {
                ctx->tree.active = 0u;
                return rc_s;
            }
            ctx->shadow.batch_k       = K;
            ctx->shadow.pos_start     = cmd->pos_start;
            ctx->shadow.active        = 1;
            ctx->shadow.is_tree       = (uint8_t)is_tree_verify;
            ctx->shadow.captured_taps = 0u;
            ctx->shadow.saved_r_trunk = 0u;
    ctx->shadow.qsa_is_mr     = 0u;
            if (is_tree_verify) {
                memcpy(ctx->shadow.tree_parent, ctx->tree.parent, 8u);
                memcpy(ctx->shadow.tree_depth,  ctx->tree.depth,  8u);
            }
        } else if (is_tree_verify) {
            /* Subsequent LAYER_RANGE slice MUST match slice-0 verified tree topology! */
            if (!ctx->shadow.is_tree ||
                memcmp(ctx->shadow.tree_parent, ctx->tree.parent, K) != 0 ||
                memcmp(ctx->shadow.tree_depth,  ctx->tree.depth,  K) != 0) {
                ctx->tree.active = 0u;
                return Q4_ERR_INVALID_ARG;
            }
        }
        if ((cmd->flags & Q4_STEP_FLAG_CAPTURE_TAPS) && ctx->state->df_taps_vaddr) {
            ctx->shadow.captured_taps = 1u;
        }
        if ((cmd->flags & Q4_STEP_FLAG_SAVE_R_TRUNK) && ctx->state->r_trunk_save_vaddr) {
            ctx->shadow.saved_r_trunk = 1u;
        }
        ctx->shadow_was_ref = (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1u : 0u;
    } else {
        ctx->shadow.active        = 0;
        ctx->shadow.is_tree       = 0u;
        ctx->shadow.captured_taps = 0u;
        ctx->shadow.saved_r_trunk = 0u;
    ctx->shadow.qsa_is_mr     = 0u;
        ctx->shadow_was_ref       = 0u;
    }

    q4_prof_t *prof = cpl ? &cpl->prof : NULL;
    float *R = ctx->buf_R;
    int rc = Q4_OK;

    /* 1. Load token embeddings [K, 2048] and replicate across 4 residual streams [K, 8192]
     *    ONLY on start_layer == 0; subsequent LAYER_RANGE slices reuse resident ctx->buf_R! */
    if (is_first_slice) {
        float *emb = ctx->buf_mixed;
        rc = q4_load_token_embd_f32(ctx, cmd, K, emb);
        if (rc != Q4_OK) return rc;
        q4_dbg_emit(ctx, 0u, Q4_LAYER_GLOBAL, "token_embd",
                    emb + (size_t)(K - 1u) * Q4_HIDDEN_SIZE, Q4_HIDDEN_SIZE * sizeof(float));

        for (uint32_t t = 0u; t < K; t++) {
            const float *et = emb + (size_t)t * Q4_HIDDEN_SIZE;
            float *rt = R + (size_t)t * 8192u;
            for (uint32_t c = 0u; c < Q4_HC_STREAMS; c++) {
                memcpy(rt + (size_t)c * Q4_HIDDEN_SIZE, et, Q4_HIDDEN_SIZE * sizeof(float));
            }
        }
        q4_dbg_emit(ctx, Q4_DBG_POST_EMBD, Q4_LAYER_GLOBAL, "post_embd_R",
                    R + (size_t)(K - 1u) * 8192u, 8192u * sizeof(float));
    } else if ((cmd->flags & Q4_STEP_FLAG_RESIDUAL_IN) && cmd->embd_in_vaddr) {
        /* Layer-major whole-prompt prefill (arm13): restore 4-stream FP32 residual [K, 8192]. */
        memcpy(R, (const void *)(uintptr_t)cmd->embd_in_vaddr, (size_t)K * 8192u * sizeof(float));
    }

    /* Optional PLE embeddings [K, 2048] (loaded on whichever slice executes Q4_PLE_LAYER_ID=1,
     * enabling SlackTier deferred Engram overlap after slice [0, 1) per #137!). */
    float *ple_emb_f32 = NULL;
    float *ple_emb_alloc = NULL;
    uint64_t ple_va = cmd->ple_emb_vaddr ? cmd->ple_emb_vaddr : ctx->state->ple_emb_in_vaddr;
    if (start_l <= Q4_PLE_LAYER_ID && Q4_PLE_LAYER_ID < loop_end &&
        (cmd->flags & Q4_STEP_FLAG_HAS_PLE_EMB) && ple_va) {
        if ((cmd->arg[7] & 2ULL) != 0ULL) {
            ple_emb_alloc = (float *)malloc((size_t)K * Q4_HIDDEN_SIZE * sizeof(float));
            if (!ple_emb_alloc) return Q4_ERR_INTERNAL;
            const uint16_t *src = (const uint16_t *)(uintptr_t)ple_va;
            for (size_t i = 0; i < (size_t)K * Q4_HIDDEN_SIZE; i++) {
                ple_emb_alloc[i] = q4_bf16_to_f32_bits(src[i]);
            }
            ple_emb_f32 = ple_emb_alloc;
        } else {
            ple_emb_f32 = (float *)(uintptr_t)ple_va;
        }
    }

    /* Configure DFlash2 tap capture table */
    uint32_t tap_layers[Q4_DF_NUM_TAPS] = { 19u, 23u, 27u, 31u, 35u };
    uint32_t tap_style = Q4_DF_TAP_BLOCK_INPUT;
    if (ctx->df_hdr && ctx->df_hdr->n_target_layers == Q4_DF_NUM_TAPS) {
        for (uint32_t i = 0u; i < Q4_DF_NUM_TAPS; i++) {
            tap_layers[i] = ctx->df_hdr->target_layer_ids[i];
        }
        tap_style = ctx->df_hdr->tap_style;
    }
    float *df_taps = ((cmd->flags & Q4_STEP_FLAG_CAPTURE_TAPS) && ctx->state->df_taps_vaddr)
                   ? (float *)(uintptr_t)ctx->state->df_taps_vaddr : NULL;

    const uint64_t qmask = ctx->rm_hdr ? ctx->rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
    const int32_t *pos_3d = ((cmd->mrope_mode || (cmd->flags & Q4_STEP_FLAG_MROPE_3D)) && cmd->pos_3d_vaddr)
                          ? (const int32_t *)(uintptr_t)cmd->pos_3d_vaddr : NULL;

    /* 2. Run trunk layers [start_l .. loop_end). */
    const uint8_t  prev_moe_k   = ctx->moe_top_k_override;
    const uint8_t  prev_moe_cal = ctx->moe_norm_cal;
    const uint8_t  prev_moe_kt  = ctx->moe_k_train_override;
    const uint8_t  prev_gpu_pct = ctx->moe_prefill_gpu_pct;
    const uint32_t prev_accel   = ctx->moe_accel_mask;
    ctx->moe_top_k_override     = cmd->moe_top_k;
    ctx->moe_norm_cal           = cmd->moe_norm_cal;
    ctx->moe_k_train_override   = cmd->moe_k_train;
    ctx->moe_prefill_gpu_pct    = (cmd->accel_mask & Q4_ACCEL_GPU_PREFILL_MOE)
                                ? cmd->prefill_gpu_pct : 0u;
    ctx->moe_accel_mask         = cmd->accel_mask;

    ctx->hmx_pcycles_acc = 0ULL;
    ctx->hc_pend_write   = 0u;
    q4_vtcm_preload_drain(ctx);

    const int do_loop = (loop_mode != Q4_LOOP_OFF && ctx->loop_rt.bound &&
                         start_l <= ctx->loop_rt.hdr.core_start &&
                         loop_end >= ctx->loop_rt.hdr.core_end) ? 1 : 0;

    if (!do_loop) {
        for (uint32_t l = start_l; l < loop_end; l++) {
            rc = q4_engine_run_layer(ctx, l, R, K, cmd->pos_start, pos_3d,
                                     ple_emb_f32, df_taps, tap_layers, tap_style,
                                     qmask, cmd->flags, loop_end, n_layers, stop_l,
                                     is_final_slice, 1, prof);
            if (rc != Q4_OK) goto trunk_fail;
            if (ctx->agent_rt.preempt_ctrl != NULL && ctx->agent_rt.active_slot != NULL) {
                int prc = q4_agent_check_preempt_single(ctx, l, R, K, cmd->flags, cpl);
                if (prc != Q4_OK) {
                    rc = prc;
                    goto trunk_fail;
                }
            }
        }
    } else {
        const uint32_t core_start = ctx->loop_rt.hdr.core_start;
        const uint32_t core_end   = ctx->loop_rt.hdr.core_end;
        /* 2a. Prelude [start_l .. core_start) */
        for (uint32_t l = start_l; l < core_start; l++) {
            rc = q4_engine_run_layer(ctx, l, R, K, cmd->pos_start, pos_3d,
                                     ple_emb_f32, df_taps, tap_layers, tap_style,
                                     qmask, cmd->flags, loop_end, n_layers, stop_l,
                                     is_final_slice, (l + 1u < core_start) ? 1 : 0, prof);
            if (rc != Q4_OK) goto trunk_fail;
        }
        q4_vtcm_preload_drain(ctx);

        float *anchor_all = ctx->loop_rt.ws_buf;           /* [8, 8192] */
        float *s_prev_all = ctx->loop_rt.ws_buf + 65536u;  /* [8, 8192] */
        const int is_verify = ((cmd->flags & Q4_STEP_FLAG_VERIFY_NOMUT) != 0u) ? 1 : 0;

        /* 2b. Core [core_start .. core_end) with commit_p1 + adaptive recurrent depth */
        if (K == 1u) {
            memcpy(anchor_all, R, 8192u * sizeof(float));
            q4_loop_snapshot_core_gdn(ctx);
            for (uint32_t l = core_start; l < core_end; l++) {
                rc = q4_engine_run_layer(ctx, l, R, 1u, cmd->pos_start, pos_3d,
                                         NULL, df_taps, tap_layers, tap_style,
                                         qmask, cmd->flags, loop_end, n_layers, stop_l,
                                         is_final_slice, (l + 1u < core_end) ? 1 : 0, prof);
                if (rc != Q4_OK) goto trunk_fail;
            }
            memcpy(s_prev_all, R, 8192u * sizeof(float));
            rc = q4_loop_run_extra_passes_1tok(ctx, R, anchor_all, s_prev_all,
                                               loop_mode, cmd->pos_start, pos_3d,
                                               df_taps, tap_layers, tap_style,
                                               qmask, cmd->flags, loop_end, n_layers,
                                               stop_l, is_final_slice, prof);
            if (rc != Q4_OK) goto trunk_fail;
        } else if (is_verify && K <= 8u) {
            /* Non-mutating speculative verify K=2..8: Pass 0 vectorized + per-token replay! */
            memcpy(anchor_all, R, (size_t)K * 8192u * sizeof(float));
            q4_loop_snapshot_core_gdn(ctx);
            for (uint32_t l = core_start; l < core_end; l++) {
                rc = q4_engine_run_layer(ctx, l, R, K, cmd->pos_start, pos_3d,
                                         NULL, df_taps, tap_layers, tap_style,
                                         qmask, cmd->flags, loop_end, n_layers, stop_l,
                                         is_final_slice, (l + 1u < core_end) ? 1 : 0, prof);
                if (rc != Q4_OK) goto trunk_fail;
            }
            memcpy(s_prev_all, R, (size_t)K * 8192u * sizeof(float));
            const int use_ref_v = (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
            const size_t s_el = (size_t)Q4_GDN_HEADS_V * 128u * 128u;
            const size_t c_el = (size_t)(Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM;
            for (uint32_t t = 0u; t < K; t++) {
                if (t > 0u) {
                    for (uint32_t ci = 0u; ci < ctx->loop_rt.n_core_gdn; ci++) {
                        float *ds = ctx->loop_rt.snap_s    + (size_t)ci * s_el;
                        float *dc = ctx->loop_rt.snap_conv + (size_t)ci * c_el;
                        q4_deltanet_advance_snap_1tok(ctx, ctx->loop_rt.core_gdn_layers[ci],
                                                      t - 1u, ds, dc, use_ref_v);
                        q4_dcache_clean(ds, s_el * sizeof(float));
                    }
                }
                rc = q4_loop_run_extra_passes_1tok(
                    ctx, R + (size_t)t * 8192u,
                    anchor_all + (size_t)t * 8192u,
                    s_prev_all + (size_t)t * 8192u,
                    loop_mode, cmd->pos_start + t,
                    pos_3d ? (pos_3d + (size_t)t * 3u) : NULL,
                    df_taps ? (df_taps + (size_t)t * 10240u) : NULL,
                    tap_layers, tap_style, qmask, cmd->flags,
                    loop_end, n_layers, stop_l, is_final_slice, prof);
                if (rc != Q4_OK) goto trunk_fail;
            }
        } else {
            /* Prefill Prompt-Split (K > 1): tokens 0..K-2 run T=1 (0% slowdown!),
             * final token K-1 runs adaptive loop with exact post-(K-2) GDN/KV state! */
            const uint32_t K_pre = K - 1u;
            for (uint32_t l = core_start; l < core_end; l++) {
                rc = q4_engine_run_layer(ctx, l, R, K_pre, cmd->pos_start, pos_3d,
                                         NULL, df_taps, tap_layers, tap_style,
                                         qmask, cmd->flags, loop_end, n_layers, stop_l,
                                         is_final_slice, (l + 1u < core_end) ? 1 : 0, prof);
                if (rc != Q4_OK) goto trunk_fail;
            }
            q4_prof_add_loop_stats(prof, K_pre, K_pre, 0u);
            q4_vtcm_preload_drain(ctx);

            float *R_last = R + (size_t)K_pre * 8192u;
            const int32_t *pos3d_last = pos_3d ? (pos_3d + (size_t)K_pre * 3u) : NULL;
            float *df_taps_last = df_taps ? (df_taps + (size_t)K_pre * 10240u) : NULL;
            memcpy(anchor_all, R_last, 8192u * sizeof(float));
            q4_loop_snapshot_core_gdn(ctx);
            for (uint32_t l = core_start; l < core_end; l++) {
                rc = q4_engine_run_layer(ctx, l, R_last, 1u, cmd->pos_start + K_pre, pos3d_last,
                                         NULL, df_taps_last, tap_layers, tap_style,
                                         qmask, cmd->flags, loop_end, n_layers, stop_l,
                                         is_final_slice, (l + 1u < core_end) ? 1 : 0, prof);
                if (rc != Q4_OK) goto trunk_fail;
            }
            memcpy(s_prev_all, R_last, 8192u * sizeof(float));
            rc = q4_loop_run_extra_passes_1tok(ctx, R_last, anchor_all, s_prev_all,
                                               loop_mode, cmd->pos_start + K_pre, pos3d_last,
                                               df_taps_last, tap_layers, tap_style,
                                               qmask, cmd->flags, loop_end, n_layers,
                                               stop_l, is_final_slice, prof);
            if (rc != Q4_OK) goto trunk_fail;
        }
        q4_vtcm_preload_drain(ctx);

        /* 2c. Coda [core_end .. loop_end) runs once on final R */
        for (uint32_t l = core_end; l < loop_end; l++) {
            rc = q4_engine_run_layer(ctx, l, R, K, cmd->pos_start, pos_3d,
                                     NULL, df_taps, tap_layers, tap_style,
                                     qmask, cmd->flags, loop_end, n_layers, stop_l,
                                     is_final_slice, 1, prof);
            if (rc != Q4_OK) goto trunk_fail;
        }
    }

    if ((cmd->flags & (Q4_STEP_FLAG_PREFETCH_D05 | Q4_STEP_FLAG_D05_HC_ZEROSHOT)) != 0u &&
        K >= 1u && K <= Q4_D05_MAX_K) {
        q4_d05_sync_telemetry(ctx);
    }
    ctx->moe_top_k_override   = prev_moe_k;
    ctx->moe_norm_cal         = prev_moe_cal;
    ctx->moe_k_train_override = prev_moe_kt;
    ctx->moe_prefill_gpu_pct  = prev_gpu_pct;
    ctx->moe_accel_mask       = prev_accel;
    ctx->tree.active          = 0u;
    free(ple_emb_alloc);
    goto trunk_post_layers;

trunk_fail:
    ctx->tree.active             = 0u;
    ctx->hc_pend_write           = 0u;
    ctx->loop_extra_pass         = 0u;
    ctx->loop_core_s_override    = NULL;
    ctx->loop_core_conv_override = NULL;
    ctx->loop_qsa_k_tmp          = NULL;
    ctx->loop_qsa_v_tmp          = NULL;
    ctx->loop_qsa_batch_k        = 0u;
    q4_vtcm_preload_drain(ctx);
    if (prof) { prof->hmx_pcycles += ctx->hmx_pcycles_acc; ctx->hmx_pcycles_acc = 0ULL; }
    ctx->moe_top_k_override   = prev_moe_k;
    ctx->moe_norm_cal         = prev_moe_cal;
    ctx->moe_k_train_override = prev_moe_kt;
    ctx->moe_prefill_gpu_pct  = prev_gpu_pct;
    ctx->moe_accel_mask       = prev_accel;
    free(ple_emb_alloc);
    return rc;

trunk_post_layers: ;

    /* Non-final LAYER_RANGE slice: save 4-stream residual if RESIDUAL_OUT set, else keep ctx->buf_R resident. */
    if (!is_final_slice) {
        q4_vtcm_preload_drain(ctx);
        if (prof) { prof->hmx_pcycles += ctx->hmx_pcycles_acc; ctx->hmx_pcycles_acc = 0ULL; }
        if ((cmd->flags & Q4_STEP_FLAG_RESIDUAL_OUT) && cmd->hidden_out_vaddr) {
            memcpy((void *)(uintptr_t)cmd->hidden_out_vaddr, R, (size_t)K * 8192u * sizeof(float));
        }
        return Q4_OK;
    }

    if (df_taps) {
        q4_dbg_emit(ctx, Q4_DBG_DFLASH2_TAPS, Q4_LAYER_GLOBAL, "dflash2_tap_row",
                    df_taps + (size_t)(K - 1u) * 10240u, 10240u * sizeof(float));
    }

    /* Update sequence counter / pending verify */
    if (!(cmd->flags & Q4_STEP_FLAG_STOP_AFTER_LAYER)) {
        if (cmd->flags & Q4_STEP_FLAG_VERIFY_NOMUT) {
            ctx->state->pending_verify_k = K;
        } else {
            ctx->state->seq_len          = cmd->pos_start + K;
            ctx->state->pending_verify_k = 0u;
        }
    }

    if ((cmd->flags & Q4_STEP_FLAG_STOP_AFTER_LAYER) && stop_l + 1u < n_layers) {
        q4_vtcm_preload_drain(ctx);
        if (prof) { prof->hmx_pcycles += ctx->hmx_pcycles_acc; ctx->hmx_pcycles_acc = 0ULL; }
        return Q4_OK;
    }

    /* 3. Save post-layer-39 4-stream residual for MTP blk.40 if requested */
    if ((cmd->flags & Q4_STEP_FLAG_SAVE_R_TRUNK) && ctx->state->r_trunk_save_vaddr) {
        memcpy((void *)(uintptr_t)ctx->state->r_trunk_save_vaddr,
               R, (size_t)K * 8192u * sizeof(float));
    }
    q4_dbg_emit(ctx, 0u, Q4_LAYER_GLOBAL, "final_residual",
                R + (size_t)(K - 1u) * 8192u, 8192u * sizeof(float));

    /* 4. Final output_hc collapse (no inject! Consumes pre-kicked output_hc_down!) -> x_final [K, 2048] */
    uint64_t lhc0 = q4_read_pcycles();
    q4_hc_read_ex(ctx, R, K,
                  &ctx->global_t[Q4_TID_OUTPUT_HC_NORM],
                  NULL,
                  &ctx->global_t[Q4_TID_OUTPUT_HC_DOWN],
                  NULL,
                  &ctx->global_t[Q4_TID_OUTPUT_HC_UP],
                  NULL, 0u,
                  cmd->flags, ctx->buf_mixed, NULL);
    if (prof) prof->lm_head_pcycles += q4_read_pcycles() - lhc0;

    if (cmd->hidden_out_vaddr) {
        memcpy((void *)(uintptr_t)cmd->hidden_out_vaddr, ctx->buf_mixed,
               (size_t)K * Q4_HIDDEN_SIZE * sizeof(float));
    }
    if (ctx->dfly2.loaded) {
        q4_dfly2_record_r_trunk(ctx, R, ctx->buf_mixed, K,
                                ((cmd->flags & Q4_STEP_FLAG_VERIFY_NOMUT) != 0u) ? 1 : 0);
    }
    q4_dbg_emit(ctx, Q4_DBG_FINAL_HIDDEN, Q4_LAYER_GLOBAL, "final_hidden",
                ctx->buf_mixed + (size_t)(K - 1u) * Q4_HIDDEN_SIZE,
                Q4_HIDDEN_SIZE * sizeof(float));

    /* 5. LM head projection (skip if GPU offload set or COMPUTE_LOGITS unset) */
    if ((cmd->flags & Q4_STEP_FLAG_COMPUTE_LOGITS) && !(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD)) {
        const uint32_t out_rows = (cmd->flags & Q4_STEP_FLAG_ALL_LOGITS) ? K : 1u;
        const float   *x_ptr    = (out_rows == K) ? ctx->buf_mixed
                                : (ctx->buf_mixed + (size_t)(K - 1u) * Q4_HIDDEN_SIZE);
        float    *logits_out = cmd->logits_out_vaddr ? (float *)(uintptr_t)cmd->logits_out_vaddr : NULL;
        uint32_t *out_toks   = cmd->out_tokens_vaddr ? (uint32_t *)(uintptr_t)cmd->out_tokens_vaddr : NULL;
        uint32_t *t16_ids    = ((cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS) && cmd->top16_ids_vaddr)
                             ? (uint32_t *)(uintptr_t)cmd->top16_ids_vaddr : NULL;
        float    *t16_vals   = ((cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS) && cmd->top16_vals_vaddr)
                             ? (float *)(uintptr_t)cmd->top16_vals_vaddr : NULL;
        uint32_t am_stack[Q4_MAX_BATCH_K];
        float    am_vals[8];
        uint32_t *am_ptr = out_toks ? out_toks : ((cmd->flags & Q4_STEP_FLAG_GREEDY_ARGMAX) ? am_stack : NULL);
        float    *am_vptr = (am_ptr && out_rows <= 8u) ? am_vals : NULL;

        rc = q4_engine_lm_head_ex2(ctx, x_ptr, out_rows, cmd->flags,
                                   logits_out, am_ptr, am_vptr, t16_ids, t16_vals, prof, 0);
        if (rc != Q4_OK) {
            q4_vtcm_preload_drain(ctx);
            if (prof) { prof->hmx_pcycles += ctx->hmx_pcycles_acc; ctx->hmx_pcycles_acc = 0ULL; }
            return rc;
        }
        if (am_ptr && q4_df2_should_observe(ctx)) {
            for (uint32_t r = 0u; r < out_rows; r++) {
                q4_df2_observe_tok(ctx, am_ptr[r]);
                if (!q4_df2_should_observe(ctx)) break;
            }
        }
        if (cpl && am_ptr) {
            cpl->n_out      = out_rows;
            cpl->out_val[3] = am_ptr[out_rows - 1u];
            if ((cmd->flags & Q4_STEP_FLAG_GREEDY_ARGMAX) && out_rows <= 8u) {
                cpl->flags |= Q4_CPL_FLAG_GREEDY_INLINE;
                for (uint32_t r = 0u; r < out_rows; r++) {
                    cpl->greedy_toks[r]     = am_ptr[r];
                    cpl->greedy_top1_f16[r] = q4_f32_to_f16_bits(am_vals[r]);
                }
            }
        }
        if (logits_out) {
            const uint32_t V = ctx->global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
            q4_dbg_emit(ctx, Q4_DBG_FINAL_LOGITS, Q4_LAYER_GLOBAL, "final_logits",
                        logits_out + (size_t)(out_rows - 1u) * V,
                        (size_t)V * sizeof(float));
        }
    }

    q4_vtcm_preload_drain(ctx);
    if (ctx->agent_rt.active_slot != NULL) {
        q4_agent_slot_desc_t *aslot = ctx->agent_rt.active_slot;
        aslot->token_pos          = ctx->state->seq_len;
        aslot->mtp_seq_len        = ctx->state->mtp_seq_len;
        aslot->df_ctx_len         = ctx->state->df_ctx_len;
        aslot->df_epoch           = ctx->state->df_epoch;
        aslot->preempted_at_layer = Q4_AGENT_LAYER_NONE;
        aslot->pending_k_tokens   = 0u;
        aslot->flags             |= Q4_AGENT_SLOT_FLAG_DIRTY_Q4PC;
        q4_dcache_clean(aslot, sizeof(*aslot));
    }
    if (prof) { prof->hmx_pcycles += ctx->hmx_pcycles_acc; ctx->hmx_pcycles_acc = 0ULL; }
    return Q4_OK;
}

/* =========================================================================
 * Non-Mutating Verify Commit (Q4_OP_COMMIT_STATE) — 0-byte-diff replay!
 * Supports both linear [0..n_keep-1] and Wave-14C-2 winning tree path win_path[].
 * ========================================================================= */

int q4_engine_commit_state_ex(q4_engine_ctx_t *ctx, uint32_t n_keep, const uint8_t *win_path) {
    if (!ctx || !ctx->ready || !ctx->state) return Q4_ERR_NOT_INIT;
    if (!ctx->shadow.active || n_keep > ctx->shadow.batch_k) return Q4_ERR_INVALID_ARG;

    if (win_path != NULL) {
        if (n_keep == 0u || n_keep > 8u || win_path[0] != 0u) return Q4_ERR_INVALID_ARG;
        for (uint32_t i = 1u; i < n_keep; i++) {
            if (win_path[i] <= win_path[i - 1u] || win_path[i] >= ctx->shadow.batch_k) {
                return Q4_ERR_INVALID_ARG;
            }
            if (ctx->shadow.is_tree) {
                if (ctx->shadow.tree_parent[win_path[i]] != win_path[i - 1u]) {
                    return Q4_ERR_INVALID_ARG;
                }
            } else if (win_path[i] != (uint8_t)i) {
                return Q4_ERR_INVALID_ARG;
            }
        }
    } else if (ctx->shadow.is_tree && n_keep > 1u) {
        /* Fail-closed: linear commit on a tree verify is valid iff [0..n_keep-1] is a chain. */
        for (uint32_t i = 1u; i < n_keep; i++) {
            if (ctx->shadow.tree_parent[i] != (uint8_t)(i - 1u)) return Q4_ERR_INVALID_ARG;
        }
    }

    if (n_keep > 0u) {
        int rc = q4_deltanet_commit_ex(ctx, n_keep, win_path);
        if (rc != Q4_OK) return rc;

        float *ple_hist = ctx->state->ple_conv_hist_vaddr
                        ? (float *)(uintptr_t)ctx->state->ple_conv_hist_vaddr : NULL;
        if (ple_hist && ctx->shadow.ple_normd) {
            q4_ple_commit_hist_path(ple_hist, ctx->shadow.ple_normd, n_keep, win_path);
        }

        rc = q4_qsa_commit_ex(ctx, n_keep, win_path);
        if (rc != Q4_OK) return rc;

        /* Wave-14C-2: Forward in-place compaction of DFlash2 taps & saved r_trunk along win_path[]. */
        if (win_path != NULL) {
            if (ctx->shadow.captured_taps && ctx->state->df_taps_vaddr != 0ULL) {
                float *taps = (float *)(uintptr_t)ctx->state->df_taps_vaddr;
                for (uint32_t i = 0u; i < n_keep; i++) {
                    const uint32_t src = (uint32_t)win_path[i];
                    if (src != i) {
                        memcpy(taps + (size_t)i * 10240u,
                               taps + (size_t)src * 10240u,
                               10240u * sizeof(float));
                    }
                }
            }
            if (ctx->shadow.saved_r_trunk && ctx->state->r_trunk_save_vaddr != 0ULL) {
                float *rsav = (float *)(uintptr_t)ctx->state->r_trunk_save_vaddr;
                for (uint32_t i = 0u; i < n_keep; i++) {
                    const uint32_t src = (uint32_t)win_path[i];
                    if (src != i) {
                        memcpy(rsav + (size_t)i * 8192u,
                               rsav + (size_t)src * 8192u,
                               8192u * sizeof(float));
                    }
                }
            }
        }

        ctx->state->seq_len = ctx->shadow.pos_start + n_keep;
    } else {
        q4_qsa_fp16_tail_invalidate_all_from(ctx, ctx->shadow.pos_start);
    }
    if (ctx->dfly2.loaded) {
        q4_dfly2_commit_sel(ctx, n_keep, win_path);
    }
    ctx->state->pending_verify_k = 0u;
    ctx->shadow.active        = 0;
    ctx->shadow.is_tree       = 0u;
    ctx->shadow.captured_taps = 0u;
    ctx->shadow.saved_r_trunk = 0u;
    ctx->shadow.qsa_is_mr     = 0u;
    ctx->shadow_was_ref       = 0u;
    return Q4_OK;
}

int q4_engine_commit_state(q4_engine_ctx_t *ctx, uint32_t n_keep) {
    return q4_engine_commit_state_ex(ctx, n_keep, NULL);
}

/* =========================================================================
 * Wave-13B (Arm 31b): Two-Pass Layer-Major Prefill Opcodes (16 / 17 / 18)
 *   - Q4_OP_TWO_PASS_PASS_A   (16): Single-layer sub-chunk (sk <= 128) dense
 *     + PLE(L1) + Attn HC + GDN/QSA + FFN HC + Shared Expert + Router + save
 *     post-sigmoid h_post_mlp[sk, 4].
 *   - Q4_OP_TWO_PASS_PASS_B   (17): Pooled Routed MoE ONLY across s_tok<=2048
 *     tokens via host-built flat uint16_t CSR -> Arm 31a W8A16 Deep-HMX!
 *   - Q4_OP_TWO_PASS_EPILOGUE (18): 8T/6T HVX merge R += h_post_mlp * y_routed
 *     across s_tok<=2048 tokens + L39 seq_len / SAVE_R_TRUNK / output_hc / lm_head.
 * ========================================================================= */

/* Wave 3A (H2): Safe flush helpers for deferred OP=26 y_shared and deferred OP=18 epilogue. */
static void q4_tp_flush_sh(q4_engine_ctx_t *ctx, int use_ref, q4_prof_t *prof) {
    if (!ctx || !ctx->tp_sh.valid) return;
    float       *r_all    = ctx->tp_sh.r_all;
    const float *y_shared = ctx->tp_sh.y_shared;
    const float *hp_mlp   = ctx->tp_sh.hp_mlp;
    const uint32_t s_tok  = ctx->tp_sh.s_tok;
    ctx->tp_sh.valid      = 0u;
    uint64_t hc0 = q4_read_pcycles();
    q4_hc_write_precomputed_ctx(ctx, r_all, y_shared, hp_mlp, s_tok, use_ref);
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;
}

static void q4_tp_flush_ep(q4_engine_ctx_t *ctx, int use_ref, q4_prof_t *prof) {
    if (!ctx || !ctx->tp_ep.valid) return;
    float       *r_all    = ctx->tp_ep.r_all;
    const float *y_routed = ctx->tp_ep.y_routed;
    const float *y_gpu    = ctx->tp_ep.y_gpu;
    const float *hp_mlp   = ctx->tp_ep.hp_mlp;
    const uint32_t s_tok  = ctx->tp_ep.s_tok;
    ctx->tp_ep.valid      = 0u;
    uint64_t hc0 = q4_read_pcycles();
    q4_hc_write_precomputed_add2_ctx(ctx, r_all, y_routed, y_gpu, hp_mlp, s_tok, use_ref);
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;
}

static void q4_tp_flush_pending(q4_engine_ctx_t *ctx, int use_ref, q4_prof_t *prof) {
    q4_tp_flush_ep(ctx, use_ref, prof);
    q4_tp_flush_sh(ctx, use_ref, prof);
}

int q4_engine_two_pass_pass_a(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd || !ctx->state) return Q4_ERR_NOT_INIT;
    const uint32_t sk       = cmd->batch_k;
    const uint32_t l        = cmd->layer_id;
    const uint32_t n_layers = ctx->rm_hdr ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    const int is_dense_batched = (cmd->flags & Q4_STEP_FLAG_DENSE_BATCHED) ? 1 : 0;
    const uint64_t qmask_pa = ctx->rm_hdr ? ctx->rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
    const int is_qsa_pa = (l < n_layers && q4_layer_is_qsa(qmask_pa, l)) ? 1 : 0;
    const int is_mr_pa  = (cmd->mrope_mode || (cmd->flags & Q4_STEP_FLAG_MROPE_3D)) ? 1 : 0;
    const uint32_t max_sk_pa = (is_dense_batched &&
                                (!is_qsa_pa || !is_mr_pa || cmd->pos_3d_vaddr != 0ULL))
                             ? Q4_TWO_PASS_MAX_STOK : ctx->max_batch_k;
    if (sk == 0u || sk > max_sk_pa || l >= n_layers || l >= Q4_TRUNK_LAYERS) return Q4_ERR_INVALID_ARG;
    if (cmd->flags & Q4_STEP_FLAG_VERIFY_NOMUT) return Q4_ERR_INVALID_ARG;
    if (cmd->moe_top_k > Q4_MOE_MAX_TOP_K ||
        cmd->moe_norm_cal > Q4_MOE_CAL_TOKEN_ALPHA ||
        cmd->moe_k_train > Q4_MOE_MAX_TOP_K) {
        return Q4_ERR_INVALID_ARG;
    }
    if (is_dense_batched) {
        if (!cmd->arg[0] || !cmd->arg[3] || !cmd->arg[4] || !cmd->arg[5]) {
            return Q4_ERR_INVALID_ARG;
        }
    } else if (!cmd->arg[0] || !cmd->arg[1] || !cmd->arg[2] || !cmd->arg[3] || !cmd->arg[4]) {
        return Q4_ERR_INVALID_ARG;
    }

    float    *r_sub  = (float    *)(uintptr_t)cmd->arg[0];
    float    *x_moe  = (float    *)(uintptr_t)cmd->arg[1];
    if (!is_dense_batched) {
        q4_tp_flush_pending(ctx, (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0,
                            cpl ? &cpl->prof : NULL);
        ctx->tp_last_op26.valid = 0u;
        ctx->tp_gdn_f16.valid   = 0u;
        ctx->tp_gdn_u8.valid    = 0u;
    }
    uint16_t *r_idx  = (uint16_t *)(uintptr_t)cmd->arg[2];
    float    *r_w    = (float    *)(uintptr_t)cmd->arg[3];
    float    *hp_mlp = (float    *)(uintptr_t)cmd->arg[4];
    q4_prof_t *prof  = cpl ? &cpl->prof : NULL;

    const uint8_t  prev_moe_k   = ctx->moe_top_k_override;
    const uint8_t  prev_moe_cal = ctx->moe_norm_cal;
    const uint8_t  prev_moe_kt  = ctx->moe_k_train_override;
    const uint8_t  prev_gpu_pct = ctx->moe_prefill_gpu_pct;
    const uint32_t prev_accel   = ctx->moe_accel_mask;
    ctx->moe_top_k_override     = cmd->moe_top_k;
    ctx->moe_norm_cal           = cmd->moe_norm_cal;
    ctx->moe_k_train_override   = cmd->moe_k_train;
    ctx->moe_prefill_gpu_pct    = 0u;
    ctx->moe_accel_mask         = cmd->accel_mask;

    ctx->shadow.active   = 0;
    ctx->shadow_was_ref  = 0u;
    ctx->hc_pend_write   = 0u;
    ctx->hmx_pcycles_acc = 0ULL;
    q4_vtcm_preload_drain(ctx);

    int rc = Q4_OK;

    /* Wave-13C Causal Phase A2 ONLY: consume pre-projected dense_io (arg[3]=qkv_sub,
     * arg[4]=aux_sub) and write o_gated_sub (arg[5], aliasing-safe w/ arg[3]!). */
    if (is_dense_batched) {
        const uint64_t qmask    = ctx->rm_hdr ? ctx->rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
        const int      is_qsa_l = q4_layer_is_qsa(qmask, l) ? 1 : 0;
        const int32_t *pos_3d   = ((cmd->mrope_mode || (cmd->flags & Q4_STEP_FLAG_MROPE_3D)) && cmd->pos_3d_vaddr)
                                ? (const int32_t *)(uintptr_t)cmd->pos_3d_vaddr : NULL;
        const float *qkv_sub = (const float *)(uintptr_t)cmd->arg[3];
        const float *aux_sub = (const float *)(uintptr_t)cmd->arg[4];
        float       *og_sub  = (float       *)(uintptr_t)cmd->arg[5];
        if (is_qsa_l) {
            rc = q4_qsa_layer_causal_batched(ctx, l, qkv_sub, aux_sub, sk,
                                             cmd->pos_start, pos_3d, cmd->flags, og_sub, prof);
        } else {
            const uint32_t total_st = (uint32_t)(cmd->arg[6] >> 32);
            const uint32_t sub_off  = (uint32_t)(cmd->arg[6] & 0xFFFFFFFFULL);
            const uint32_t eff_tot  = (total_st >= sk) ? total_st : sk;
            rc = q4_deltanet_layer_causal_batched_ex(ctx, l, qkv_sub, aux_sub, sk,
                                                     sub_off, eff_tot, cmd->flags, og_sub, prof);
        }
        goto pass_a_exit;
    }

    /* 1. Optional Layer-1 PLE / Engram (convert BF16 into idle ctx->buf_R with 0 malloc!) */
    if (l == Q4_PLE_LAYER_ID && (cmd->flags & Q4_STEP_FLAG_HAS_PLE_EMB)) {
        uint64_t ple_va = cmd->ple_emb_vaddr ? cmd->ple_emb_vaddr : ctx->state->ple_emb_in_vaddr;
        if (ple_va) {
            const float *ple_f32 = NULL;
            if ((cmd->arg[7] & 2ULL) != 0ULL) {
                const uint16_t *src16 = (const uint16_t *)(uintptr_t)ple_va;
                float *dst32 = ctx->buf_R;
                for (size_t i = 0u; i < (size_t)sk * Q4_HIDDEN_SIZE; ++i) {
                    dst32[i] = q4_bf16_to_f32_bits(src16[i]);
                }
                ple_f32 = dst32;
            } else {
                ple_f32 = (const float *)(uintptr_t)ple_va;
            }
            q4_ple_layer1_forward(ctx, r_sub, sk, ple_f32, cmd->flags, prof);
        }
    }

    /* 2. Attn HC read */
    const uint64_t qmask    = ctx->rm_hdr ? ctx->rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
    const int      is_qsa_l = q4_layer_is_qsa(qmask, l) ? 1 : 0;
    const q4_tensor_view_t *next_mix_w = NULL;
    uint32_t next_mix_rows = 0u;
    if (is_qsa_l) {
        next_mix_w    = &ctx->layer_t[l][Q4_TID_ATTN_Q];
        next_mix_rows = 8192u;
    } else if (ctx->layer_t[l][Q4_TID_GDN_QKV].data && ctx->layer_t[l][Q4_TID_GDN_GATE].data) {
        next_mix_w    = &ctx->layer_t[l][Q4_TID_GDN_QKV];
        next_mix_rows = 8192u;
    } else if (ctx->layer_t[l][Q4_TID_ATTN_QKV_GATE].data) {
        next_mix_w    = &ctx->layer_t[l][Q4_TID_ATTN_QKV_GATE];
        next_mix_rows = 12288u;
    }

    float *inj_buf = ctx->hc_inj_buf;
    uint64_t hc0 = q4_read_pcycles();
    q4_hc_write_read_fused_ex(ctx, r_sub, sk, NULL, NULL,
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_NORM],
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_DOWN_INJECT],
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_DOWN],
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_INJECT],
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_UP],
                              next_mix_w, next_mix_rows,
                              cmd->flags, ctx->buf_mixed, inj_buf);
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

    /* 3. Optional DFlash2 BLOCK_INPUT tap capture ([sk, 10240] at aux_vaddr or df_taps_vaddr) */
    if (cmd->flags & Q4_STEP_FLAG_CAPTURE_TAPS) {
        uint64_t tva = cmd->aux_vaddr ? cmd->aux_vaddr : ctx->state->df_taps_vaddr;
        if (tva) {
            uint32_t tap_layers[Q4_DF_NUM_TAPS] = { 19u, 23u, 27u, 31u, 35u };
            uint32_t tap_style = Q4_DF_TAP_BLOCK_INPUT;
            if (ctx->df_hdr && ctx->df_hdr->n_target_layers == Q4_DF_NUM_TAPS) {
                for (uint32_t i = 0u; i < Q4_DF_NUM_TAPS; ++i) {
                    tap_layers[i] = ctx->df_hdr->target_layer_ids[i];
                }
                tap_style = ctx->df_hdr->tap_style;
            }
            if (tap_style == Q4_DF_TAP_BLOCK_INPUT) {
                float *df_taps = (float *)(uintptr_t)tva;
                for (uint32_t ti = 0u; ti < Q4_DF_NUM_TAPS; ++ti) {
                    if (l == tap_layers[ti] + 1u) {
                        for (uint32_t t = 0u; t < sk; ++t) {
                            memcpy(df_taps + (size_t)t * 10240u + (size_t)ti * 2048u,
                                   ctx->buf_mixed + (size_t)t * 2048u,
                                   2048u * sizeof(float));
                        }
                    }
                }
            }
        }
    }

    /* 4. Token mixer (GDN or QSA) */
    const int32_t *pos_3d = ((cmd->mrope_mode || (cmd->flags & Q4_STEP_FLAG_MROPE_3D)) && cmd->pos_3d_vaddr)
                          ? (const int32_t *)(uintptr_t)cmd->pos_3d_vaddr : NULL;
    if (is_qsa_l) {
        rc = q4_qsa_layer_forward(ctx, l, ctx->buf_mixed, sk, cmd->pos_start,
                                  pos_3d, cmd->flags, ctx->buf_out, prof);
    } else {
        rc = q4_deltanet_layer_forward(ctx, l, ctx->buf_mixed, sk,
                                       cmd->flags, ctx->buf_out, prof);
    }
    if (rc != Q4_OK) goto pass_a_exit;

    /* 5. FFN HC fused write (attn out -> r_sub) + read (x_moe_sub + FFN inj_buf) */
    const int use_ref_l = (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    float *xm_dst = (((uintptr_t)x_moe & 127u) == 0u) ? x_moe : ctx->buf_mixed;
    hc0 = q4_read_pcycles();
#ifdef __hexagon__
    q4_hc_prekick_down(ctx, &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN], sk, cmd->flags);
#endif
    const q4_tensor_view_t *w_router_l = &ctx->layer_t[l][Q4_TID_FFN_GATE_INP];
    q4_hc_write_read_fused_ex(ctx, r_sub, sk, ctx->buf_out, inj_buf,
                              &ctx->layer_t[l][Q4_TID_HC_FFN_NORM],
                              &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN_INJECT],
                              &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN],
                              &ctx->layer_t[l][Q4_TID_HC_FFN_INJECT],
                              &ctx->layer_t[l][Q4_TID_HC_FFN_UP],
                              w_router_l, w_router_l->n_rows,
                              cmd->flags, xm_dst, inj_buf);
    if (xm_dst != x_moe) {
        memcpy(x_moe, xm_dst, (size_t)sk * Q4_HIDDEN_SIZE * sizeof(float));
    }
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

    /* 6. Router top-k + gated Shared Expert */
    rc = q4_moe_eval_shared_and_router(ctx, l, xm_dst, sk, cmd->flags,
                                       ctx->buf_out, r_idx, r_w, prof);
    if (rc != Q4_OK) goto pass_a_exit;

    /* 7. Save post-sigmoid h_post_mlp[sk, 4] & fold H_post_mlp^T @ y_shared into r_sub */
    hc0 = q4_read_pcycles();
    for (uint32_t t = 0u; t < sk; ++t) {
        const float *ij = inj_buf + (size_t)t * Q4_HC_STREAMS;
        float       *hp = hp_mlp  + (size_t)t * Q4_HC_STREAMS;
        hp[0] = 2.0f * q4_sigmoid_f32(ij[0] * 0.25f);
        hp[1] = 2.0f * q4_sigmoid_f32(ij[1] * 0.25f);
        hp[2] = 2.0f * q4_sigmoid_f32(ij[2] * 0.25f);
        hp[3] = 2.0f * q4_sigmoid_f32(ij[3] * 0.25f);
    }
    q4_hc_write_precomputed_ctx(ctx, r_sub, ctx->buf_out, hp_mlp, sk, use_ref_l);
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

pass_a_exit:
    ctx->moe_top_k_override   = prev_moe_k;
    ctx->moe_norm_cal         = prev_moe_cal;
    ctx->moe_k_train_override = prev_moe_kt;
    ctx->moe_prefill_gpu_pct  = prev_gpu_pct;
    ctx->moe_accel_mask       = prev_accel;
    q4_vtcm_preload_drain(ctx);
    if (prof) {
        prof->hmx_pcycles += ctx->hmx_pcycles_acc;
        ctx->hmx_pcycles_acc = 0ULL;
    }
    return rc;
}

int q4_engine_two_pass_pass_b(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd || !ctx->state) return Q4_ERR_NOT_INIT;
    const uint32_t s_tok    = cmd->batch_k;
    const uint32_t l        = cmd->layer_id;
    const uint32_t n_layers = ctx->rm_hdr ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    if (s_tok == 0u || s_tok > Q4_TWO_PASS_MAX_STOK || l >= n_layers || l >= Q4_TRUNK_LAYERS) return Q4_ERR_INVALID_ARG;
    if (!cmd->arg[0] || !cmd->arg[1] || !cmd->arg[2] || !cmd->arg[3] || !cmd->arg[4]) {
        return Q4_ERR_INVALID_ARG;
    }
    q4_prof_t *prof = cpl ? &cpl->prof : NULL;

    const uint8_t  prev_moe_k   = ctx->moe_top_k_override;
    const uint8_t  prev_gpu_pct = ctx->moe_prefill_gpu_pct;
    const uint32_t prev_accel   = ctx->moe_accel_mask;
    ctx->moe_top_k_override     = cmd->moe_top_k;
    ctx->moe_prefill_gpu_pct    = 0u;
    ctx->moe_accel_mask         = cmd->accel_mask;

    ctx->hmx_pcycles_acc = 0ULL;
    q4_vtcm_preload_drain(ctx);

    /* Wave 3A (H2 Half 1): Consume deferred OP=26 y_shared as y_routed seed (kills 128 MiB R_all sweep!). */
    const float *x_moe_pb = (const float *)(uintptr_t)cmd->arg[0];
    const float *y_seed   = NULL;
    if (ctx->tp_sh.valid) {
        if (ctx->tp_sh.layer_id == l && ctx->tp_sh.s_tok == s_tok && ctx->tp_sh.x_moe == x_moe_pb) {
            y_seed           = ctx->tp_sh.y_shared;
            ctx->tp_sh.valid = 0u;
        } else {
            q4_tp_flush_sh(ctx, (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0, prof);
        }
    }

    int rc = q4_moe_layer_pass_b_csr_ex(
        ctx, l,
        x_moe_pb,
        s_tok,
        (const uint32_t *)(uintptr_t)cmd->arg[2],
        (const uint16_t *)(uintptr_t)cmd->arg[3],
        (const float    *)(uintptr_t)cmd->arg[4],
        cmd->flags,
        y_seed,
        (float          *)(uintptr_t)cmd->arg[1],
        prof);

    ctx->moe_top_k_override  = prev_moe_k;
    ctx->moe_prefill_gpu_pct = prev_gpu_pct;
    ctx->moe_accel_mask      = prev_accel;
    q4_vtcm_preload_drain(ctx);
    if (prof) {
        prof->hmx_pcycles += ctx->hmx_pcycles_acc;
        ctx->hmx_pcycles_acc = 0ULL;
    }
    return rc;
}

int q4_engine_two_pass_epilogue(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd || !ctx->state) return Q4_ERR_NOT_INIT;
    const uint32_t s_tok    = cmd->batch_k;
    const uint32_t l        = cmd->layer_id;
    const uint32_t n_layers = ctx->rm_hdr ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    if (s_tok == 0u || s_tok > Q4_TWO_PASS_MAX_STOK || l >= n_layers || l >= Q4_TRUNK_LAYERS) return Q4_ERR_INVALID_ARG;
    if (!cmd->arg[0] || !cmd->arg[2] || (!cmd->arg[1] && !cmd->arg[3])) return Q4_ERR_INVALID_ARG;

    float       *r_all      = (float       *)(uintptr_t)cmd->arg[0];
    const float *y_routed   = cmd->arg[1] ? (const float *)(uintptr_t)cmd->arg[1] : NULL;
    const float *h_post_mlp = (const float *)(uintptr_t)cmd->arg[2];
    const float *y_gpu      = cmd->arg[3] ? (const float *)(uintptr_t)cmd->arg[3] : NULL;
    const int    use_ref_l  = (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    q4_prof_t   *prof       = cpl ? &cpl->prof : NULL;

    ctx->hmx_pcycles_acc = 0ULL;
    ctx->hc_pend_write   = 0u;
    q4_vtcm_preload_drain(ctx);

    /* Wave 3A (H2): Reconcile any unconsumed OP=26 y_shared on this slice (e.g. npu_pairs==0 GPU-only)
     * and any previous deferred OP=18 epilogue before handling this layer's OP=18. */
    if (ctx->tp_sh.valid && ctx->tp_sh.r_all == r_all) {
        if (!y_routed && y_gpu && ctx->tp_sh.layer_id == l && ctx->tp_sh.s_tok == s_tok) {
            y_routed         = ctx->tp_sh.y_shared;
            ctx->tp_sh.valid = 0u;
        } else {
            q4_tp_flush_sh(ctx, use_ref_l, prof);
        }
    }
    if (ctx->tp_ep.valid) {
        q4_tp_flush_ep(ctx, use_ref_l, prof);
    }

    /* Check if this layer requires immediate BLOCK_OUTPUT tap capture */
    int need_block_out_tap = 0;
    if (cmd->flags & Q4_STEP_FLAG_CAPTURE_TAPS) {
        uint64_t tva = cmd->aux_vaddr ? cmd->aux_vaddr : ctx->state->df_taps_vaddr;
        if (tva) {
            uint32_t tap_layers[Q4_DF_NUM_TAPS] = { 19u, 23u, 27u, 31u, 35u };
            uint32_t tap_style = Q4_DF_TAP_BLOCK_INPUT;
            if (ctx->df_hdr && ctx->df_hdr->n_target_layers == Q4_DF_NUM_TAPS) {
                for (uint32_t i = 0u; i < Q4_DF_NUM_TAPS; ++i) {
                    tap_layers[i] = ctx->df_hdr->target_layer_ids[i];
                }
                tap_style = ctx->df_hdr->tap_style;
            }
            if (tap_style == Q4_DF_TAP_BLOCK_OUTPUT) {
                for (uint32_t ti = 0u; ti < Q4_DF_NUM_TAPS; ++ti) {
                    if (l == tap_layers[ti]) { need_block_out_tap = 1; break; }
                }
            }
        }
    }

    /* Wave 3A (H2 Half 2): Defer OP=18 R_all merge on L1..n_layers-2 into OP=25(l+1) mHC_attn
     * Pass 1 when s_tok > max_ck (DDR-bound WS regime: saves 38 x 128 MiB = 4.86 GB DDR at 0-ULP;
     * s_tok <= max_ck stays L2-hot & 0-ULP memcmp-identical to Wave-13B!). Strict tp_last_op26
     * match guarantees 0 races in PINGPONG=1 (y_gpu) & immediate exec in Wave-13B/unit tests. */
    const uint32_t max_ck_ep = (ctx->max_batch_k > 0u && ctx->max_batch_k <= Q4_MAX_BATCH_K)
                             ? ctx->max_batch_k : Q4_MAX_BATCH_K;
    const int can_defer_ep = (l >= 1u && l + 1u < n_layers &&
                              s_tok > max_ck_ep && !use_ref_l &&
                              (cmd->flags & Q4_STEP_FLAG_USE_HMX) != 0u &&
                              !(cmd->flags & Q4_STEP_FLAG_VERIFY_NOMUT) &&
                              !need_block_out_tap &&
                              (((uintptr_t)r_all & 127u) == 0u) &&
                              (!y_routed || (((uintptr_t)y_routed & 127u) == 0u)) &&
                              (!y_gpu    || (((uintptr_t)y_gpu    & 127u) == 0u)) &&
                              ctx->tp_last_op26.valid &&
                              ctx->tp_last_op26.layer_id == l &&
                              ctx->tp_last_op26.r_all == r_all &&
                              ctx->tp_last_op26.s_tok == s_tok) ? 1 : 0;
    if (can_defer_ep) {
        ctx->tp_ep.r_all    = r_all;
        ctx->tp_ep.y_routed = y_routed;
        ctx->tp_ep.y_gpu    = y_gpu;
        ctx->tp_ep.hp_mlp   = h_post_mlp;
        ctx->tp_ep.layer_id = l;
        ctx->tp_ep.s_tok    = s_tok;
        ctx->tp_ep.valid    = 1u;
        return Q4_OK;
    }

    /* 1. 8T/6T HVX merge R[t, c, :] += h_post_mlp[t, c] * (y_routed[t, :] + y_gpu[t, :])
     *    When arg[3] == 0 (y_gpu == NULL): 100% bit-identical to v1.1.0 Solo-NPU path. */
    uint64_t hc0 = q4_read_pcycles();
    q4_hc_write_precomputed_add2_ctx(ctx, r_all, y_routed, y_gpu, h_post_mlp, s_tok, use_ref_l);
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

    /* 2. Optional DFlash2 BLOCK_OUTPUT tap capture */
    if (cmd->flags & Q4_STEP_FLAG_CAPTURE_TAPS) {
        uint64_t tva = cmd->aux_vaddr ? cmd->aux_vaddr : ctx->state->df_taps_vaddr;
        if (tva) {
            uint32_t tap_layers[Q4_DF_NUM_TAPS] = { 19u, 23u, 27u, 31u, 35u };
            uint32_t tap_style = Q4_DF_TAP_BLOCK_INPUT;
            if (ctx->df_hdr && ctx->df_hdr->n_target_layers == Q4_DF_NUM_TAPS) {
                for (uint32_t i = 0u; i < Q4_DF_NUM_TAPS; ++i) {
                    tap_layers[i] = ctx->df_hdr->target_layer_ids[i];
                }
                tap_style = ctx->df_hdr->tap_style;
            }
            if (tap_style == Q4_DF_TAP_BLOCK_OUTPUT) {
                float *df_taps = (float *)(uintptr_t)tva;
                for (uint32_t ti = 0u; ti < Q4_DF_NUM_TAPS; ++ti) {
                    if (l == tap_layers[ti]) {
                        for (uint32_t t = 0u; t < s_tok; ++t) {
                            const float *rt = r_all + (size_t)t * 8192u;
                            float *dt = df_taps + (size_t)t * 10240u + (size_t)ti * 2048u;
                            for (uint32_t d = 0u; d < 2048u; ++d) {
                                dt[d] = 0.25f * (rt[d] + rt[2048u + d] + rt[4096u + d] + rt[6144u + d]);
                            }
                        }
                    }
                }
            }
        }
    }

    /* 3. Final layer (l == n_layers - 1): update seq_len, optional SAVE_R_TRUNK (last tok),
     *    optional output_hc collapse & lm_head (last token unless Q4_STEP_FLAG_ALL_LOGITS). */
    int rc = Q4_OK;
    if (l + 1u == n_layers) {
        ctx->state->seq_len          = cmd->pos_start + s_tok;
        ctx->state->pending_verify_k = 0u;
        if (cpl) cpl->out_seq_len    = ctx->state->seq_len;

        if ((cmd->flags & Q4_STEP_FLAG_SAVE_R_TRUNK) && ctx->state->r_trunk_save_vaddr) {
            memcpy((void *)(uintptr_t)ctx->state->r_trunk_save_vaddr,
                   r_all + (size_t)(s_tok - 1u) * 8192u,
                   8192u * sizeof(float));
        }

        if (cmd->hidden_out_vaddr != 0ULL || (cmd->flags & Q4_STEP_FLAG_COMPUTE_LOGITS)) {
            const int want_all = (cmd->flags & Q4_STEP_FLAG_ALL_LOGITS) ? 1 : 0;
            const int run_lm   = ((cmd->flags & Q4_STEP_FLAG_COMPUTE_LOGITS) &&
                                  !(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD)) ? 1 : 0;
            const uint32_t V   = ctx->global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
            float    *hid_out  = cmd->hidden_out_vaddr ? (float *)(uintptr_t)cmd->hidden_out_vaddr : NULL;
            float    *log_out  = cmd->logits_out_vaddr ? (float *)(uintptr_t)cmd->logits_out_vaddr : NULL;
            uint32_t *out_toks = cmd->out_tokens_vaddr ? (uint32_t *)(uintptr_t)cmd->out_tokens_vaddr : NULL;
            uint32_t *t16_ids  = ((cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS) && cmd->top16_ids_vaddr)
                               ? (uint32_t *)(uintptr_t)cmd->top16_ids_vaddr : NULL;
            float    *t16_vals = ((cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS) && cmd->top16_vals_vaddr)
                               ? (float *)(uintptr_t)cmd->top16_vals_vaddr : NULL;
            uint32_t am_stack[Q4_MAX_BATCH_K];
            float    am_vals[8];

            if (!want_all) {
                uint64_t lhc0 = q4_read_pcycles();
                q4_hc_read_ex(ctx, r_all + (size_t)(s_tok - 1u) * 8192u, 1u,
                              &ctx->global_t[Q4_TID_OUTPUT_HC_NORM],
                              NULL,
                              &ctx->global_t[Q4_TID_OUTPUT_HC_DOWN],
                              NULL,
                              &ctx->global_t[Q4_TID_OUTPUT_HC_UP],
                              NULL, 0u,
                              cmd->flags, ctx->buf_mixed, NULL);
                if (prof) prof->lm_head_pcycles += q4_read_pcycles() - lhc0;
                if (hid_out) {
                    memcpy(hid_out, ctx->buf_mixed, Q4_HIDDEN_SIZE * sizeof(float));
                }
                if (ctx->dfly2.loaded) {
                    q4_dfly2_record_r_trunk(ctx, r_all + (size_t)(s_tok - 1u) * 8192u,
                                            ctx->buf_mixed, 1u, 0);
                }
                if (run_lm) {
                    uint32_t *am_ptr  = out_toks ? out_toks
                                      : ((cmd->flags & Q4_STEP_FLAG_GREEDY_ARGMAX) ? am_stack : NULL);
                    float    *am_vptr = am_ptr ? am_vals : NULL;
                    rc = q4_engine_lm_head_ex2(ctx, ctx->buf_mixed, 1u, cmd->flags,
                                               log_out, am_ptr, am_vptr, t16_ids, t16_vals, prof, 0);
                    if (rc != Q4_OK) goto epi_exit;
                    if (am_ptr && q4_df2_should_observe(ctx)) {
                        q4_df2_observe_tok(ctx, am_ptr[0]);
                    }
                    if (cpl && am_ptr) {
                        cpl->n_out      = 1u;
                        cpl->out_val[3] = am_ptr[0];
                        if (cmd->flags & Q4_STEP_FLAG_GREEDY_ARGMAX) {
                            cpl->flags |= Q4_CPL_FLAG_GREEDY_INLINE;
                            cpl->greedy_toks[0]     = am_ptr[0];
                            cpl->greedy_top1_f16[0] = q4_f32_to_f16_bits(am_vals[0]);
                        }
                    }
                }
            } else {
                const uint32_t max_ck = (ctx->max_batch_k > 0u) ? ctx->max_batch_k : 1u;
                uint32_t last_am = 0u;
                uint32_t am_inline_toks[8] = {0};
                float    am_inline_vals[8] = {0};
                const int want_am = (out_toks != NULL || (cmd->flags & Q4_STEP_FLAG_GREEDY_ARGMAX)) ? 1 : 0;
                for (uint32_t t0 = 0u; t0 < s_tok; t0 += max_ck) {
                    const uint32_t ck = ((s_tok - t0) > max_ck) ? max_ck : (s_tok - t0);
                    uint64_t lhc0 = q4_read_pcycles();
                    q4_hc_read_ex(ctx, r_all + (size_t)t0 * 8192u, ck,
                                  &ctx->global_t[Q4_TID_OUTPUT_HC_NORM],
                                  NULL,
                                  &ctx->global_t[Q4_TID_OUTPUT_HC_DOWN],
                                  NULL,
                                  &ctx->global_t[Q4_TID_OUTPUT_HC_UP],
                                  NULL, 0u,
                                  cmd->flags, ctx->buf_mixed, NULL);
                    if (prof) prof->lm_head_pcycles += q4_read_pcycles() - lhc0;
                    if (hid_out) {
                        memcpy(hid_out + (size_t)t0 * Q4_HIDDEN_SIZE, ctx->buf_mixed,
                               (size_t)ck * Q4_HIDDEN_SIZE * sizeof(float));
                    }
                    if (run_lm) {
                        uint32_t *am_ptr  = out_toks ? (out_toks + t0) : (want_am ? am_stack : NULL);
                        float    *am_vptr = (am_ptr && s_tok <= 8u && ck <= 8u) ? am_vals : NULL;
                        rc = q4_engine_lm_head_ex2(
                            ctx, ctx->buf_mixed, ck, cmd->flags,
                            log_out  ? (log_out  + (size_t)t0 * V)   : NULL,
                            am_ptr, am_vptr,
                            t16_ids  ? (t16_ids  + (size_t)t0 * 16u) : NULL,
                            t16_vals ? (t16_vals + (size_t)t0 * 16u) : NULL,
                            prof, 0);
                        if (rc != Q4_OK) goto epi_exit;
                        if (am_ptr) {
                            last_am = am_ptr[ck - 1u];
                            for (uint32_t r = 0u; r < ck; ++r) {
                                if (q4_df2_should_observe(ctx)) {
                                    q4_df2_observe_tok(ctx, am_ptr[r]);
                                }
                                if (am_vptr && (t0 + r) < 8u) {
                                    am_inline_toks[t0 + r] = am_ptr[r];
                                    am_inline_vals[t0 + r] = am_vptr[r];
                                }
                            }
                        }
                    }
                }
                if (run_lm && cpl && want_am) {
                    cpl->n_out      = s_tok;
                    cpl->out_val[3] = last_am;
                    if ((cmd->flags & Q4_STEP_FLAG_GREEDY_ARGMAX) && s_tok <= 8u) {
                        cpl->flags |= Q4_CPL_FLAG_GREEDY_INLINE;
                        for (uint32_t r = 0u; r < s_tok; ++r) {
                            cpl->greedy_toks[r]     = am_inline_toks[r];
                            cpl->greedy_top1_f16[r] = q4_f32_to_f16_bits(am_inline_vals[r]);
                        }
                    }
                }
            }
        }
    }

epi_exit:
    q4_vtcm_preload_drain(ctx);
    if (prof) {
        prof->hmx_pcycles += ctx->hmx_pcycles_acc;
        ctx->hmx_pcycles_acc = 0ULL;
    }
    return rc;
}

/* =========================================================================
 * Wave-13C: Layer-Major Weight-Stationary Dense Prefill (OP=25 & OP=26)
 *   Phase A1 (OP=25): mHC_attn + weight-stationary GDN/QSA input projections
 *   Phase A2 (OP=16 | DENSE_BATCHED): causal GDN/QSA mixer (sk <= 128)
 *   Phase A3 (OP=26): weight-stationary o_proj + mHC_mlp + router + shared
 *   Phase B  (OP=17): expert-major CSR MoE
 *   Phase C  (OP=18): HC merge + final-layer epilogue
 * ========================================================================= */

int q4_engine_two_pass_dense_pre(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd || !ctx->state) return Q4_ERR_NOT_INIT;
    const uint32_t s_tok    = cmd->batch_k;
    const uint32_t l        = cmd->layer_id;
    const uint32_t n_layers = ctx->rm_hdr ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    if (s_tok == 0u || s_tok > Q4_TWO_PASS_MAX_STOK || l >= n_layers || l >= Q4_TRUNK_LAYERS) return Q4_ERR_INVALID_ARG;
    if (cmd->flags & Q4_STEP_FLAG_VERIFY_NOMUT) return Q4_ERR_INVALID_ARG;
    if (!cmd->arg[0] || !cmd->arg[1] || !cmd->arg[2] || !cmd->arg[3] || !cmd->arg[4]) {
        return Q4_ERR_INVALID_ARG;
    }

    ctx->tp_l1_ple_done = 0u;

    /* CRITICAL Layer-1 PLE ordering guard:
     * Engram PLE mutates R BEFORE Layer-1 mHC_attn reads R. If this model has Layer-1 PLE
     * weights bound and the caller omitted HAS_PLE_EMB / ple_emb_va on DENSE_PRE(l=1), return
     * Q4_ERR_BAD_OPCODE so host transparently executes ONLY Layer 1 via Wave-13B PASS_A
     * (with exact PLE -> mHC_attn ordering!) while Layers 0 & 2..39 run full Wave-13C! */
    const int has_l1_ple = (l == Q4_PLE_LAYER_ID &&
                            ctx->layer_t[l][Q4_TID_PLE_KEY].data != NULL &&
                            ctx->layer_t[l][Q4_TID_PLE_VALUE].data != NULL) ? 1 : 0;
    uint64_t ple_va = 0ULL;
    if (has_l1_ple) {
        if (!(cmd->flags & Q4_STEP_FLAG_HAS_PLE_EMB)) {
            return Q4_ERR_BAD_OPCODE;
        }
        ple_va = cmd->ple_emb_vaddr ? cmd->ple_emb_vaddr : ctx->state->ple_emb_in_vaddr;
        if (ple_va == 0ULL) {
            return Q4_ERR_BAD_OPCODE;
        }
    }

    float     *r_all     = (float *)(uintptr_t)cmd->arg[0];
    float     *x_attn    = (float *)(uintptr_t)cmd->arg[1];
    float     *hp_attn   = (float *)(uintptr_t)cmd->arg[2];
    float     *dense_qkv = (float *)(uintptr_t)cmd->arg[3];
    float     *dense_aux = (float *)(uintptr_t)cmd->arg[4];
    q4_prof_t *prof      = cpl ? &cpl->prof : NULL;

    const uint32_t max_ck = (ctx->max_batch_k > 0u && ctx->max_batch_k <= Q4_MAX_BATCH_K)
                          ? ctx->max_batch_k : Q4_MAX_BATCH_K;

    ctx->shadow.active   = 0;
    ctx->shadow_was_ref  = 0u;
    ctx->hc_pend_write   = 0u;
    ctx->hmx_pcycles_acc = 0ULL;
    ctx->tp_last_op26.valid = 0u;
    q4_vtcm_preload_drain(ctx);

    /* Wave 3A (H2): Flush any dangling OP=26 y_shared BEFORE dense_io is overwritten, and
     * extract matching deferred OP=18 (l-1) epilogue for 0-ULP fusion into mHC_attn Pass 1! */
    const int use_ref_pre = (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    q4_tp_flush_sh(ctx, use_ref_pre, prof);
    const float *ep_bo1 = NULL;
    const float *ep_bo2 = NULL;
    const float *ep_hp  = NULL;
    if (ctx->tp_ep.valid) {
        if (!has_l1_ple && ctx->tp_ep.layer_id + 1u == l &&
            ctx->tp_ep.r_all == r_all && ctx->tp_ep.s_tok == s_tok) {
            ep_bo1           = ctx->tp_ep.y_routed;
            ep_bo2           = ctx->tp_ep.y_gpu;
            ep_hp            = ctx->tp_ep.hp_mlp;
            ctx->tp_ep.valid = 0u;
        } else {
            q4_tp_flush_ep(ctx, use_ref_pre, prof);
        }
    }

    /* 0. Apply Layer-1 PLE across all s_tok BEFORE mHC_attn when caller supplied ple_emb.
     * Wave 3A (P1 + P2): Reuse dead x_attn/dense_qkv/dense_aux for 1x WS P12_BF16 HMX
     * (PLE_KEY + PLE_VALUE) + 8T parallel BF16->F32, 3x RMSNorm, gate, and conv4+SiLU+res! */
    const uint64_t qmask_pre = ctx->rm_hdr ? ctx->rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
    const int      is_qsa_pre = q4_layer_is_qsa(qmask_pre, l) ? 1 : 0;
    if (has_l1_ple && ple_va != 0ULL) {
        const int is_bf16 = ((cmd->arg[7] & 2ULL) != 0ULL) ? 1 : 0;
        const int use_ref_ple = (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
        if (s_tok > max_ck && !is_qsa_pre) {
            uint64_t ple_c0 = q4_read_pcycles();
            const q4_tensor_view_t *w_key   = &ctx->layer_t[Q4_PLE_LAYER_ID][Q4_TID_PLE_KEY];
            const q4_tensor_view_t *w_val   = &ctx->layer_t[Q4_PLE_LAYER_ID][Q4_TID_PLE_VALUE];
            const q4_tensor_view_t *w_nkey  = &ctx->layer_t[Q4_PLE_LAYER_ID][Q4_TID_PLE_NORM_KEY];
            const q4_tensor_view_t *w_nqry  = &ctx->layer_t[Q4_PLE_LAYER_ID][Q4_TID_PLE_NORM_QUERY];
            const q4_tensor_view_t *w_nconv = &ctx->layer_t[Q4_PLE_LAYER_ID][Q4_TID_PLE_NORM_CONV];
            const q4_tensor_view_t *w_conv  = &ctx->layer_t[Q4_PLE_LAYER_ID][Q4_TID_PLE_CONV1D];

            const float *ple_f32_all = NULL;
            if (is_bf16) {
                q4_bf16_to_f32_job_t bj = { (const uint16_t *)(uintptr_t)ple_va,
                                            x_attn, s_tok, use_ref_ple };
                if (q4_session_n_workers(ctx->sess) > 1u) {
                    q4_pool_dispatch(ctx->sess, q4_bf16_to_f32_2048_worker, &bj);
                } else {
                    q4_bf16_to_f32_2048_worker(&bj, 0u, 1u);
                }
                ple_f32_all = x_attn;
            } else {
                ple_f32_all = (const float *)(uintptr_t)ple_va;
            }

            /* Wave 3C (P3): 1x PLE_VALUE (caches act_crot_ddr) + 4 contiguous 2048-row PLE_KEY
             * streams (p_blk=16, 1-barrier prep, y_stride=2048 -> 0 32 KiB-stride DDR!) ->
             * g_all[s_tok, 4] (<=32 KiB) -> L2-hot 64-tok gated+normd+conv4 (0-ULP exact!). */
            q4_bf16_ws_act_t ple_act;
            memset(&ple_act, 0, sizeof(ple_act));
            q4_linear_ws_bf16_p12_ex(ctx, w_val, ple_f32_all, s_tok, 0u, 2048u,
                                     cmd->flags, dense_aux, 2048u, &ple_act);

            const float *nk = (w_nkey->data  && w_nkey->qtype  == Q4_QT_F32) ? (const float *)w_nkey->data  : NULL;
            const float *nq = (w_nqry->data  && w_nqry->qtype  == Q4_QT_F32) ? (const float *)w_nqry->data  : NULL;
            const float *nc = (w_nconv->data && w_nconv->qtype == Q4_QT_F32) ? (const float *)w_nconv->data : NULL;
            const float *kw = (w_conv->data  && w_conv->qtype  == Q4_QT_F32) ? (const float *)w_conv->data  : NULL;
            float *kw_alloc = NULL;
            if (!kw && w_conv->data) {
                kw_alloc = (float *)malloc(4u * 8192u * sizeof(float));
                if (kw_alloc) {
                    q4_tensor_load_f32(w_conv, kw_alloc, 4u * 8192u);
                    kw = kw_alloc;
                }
            }
            const int p1_nk = q4_is_norm_plus_one(ctx, w_nkey);
            const int p1_nq = q4_is_norm_plus_one(ctx, w_nqry);
            const int p1_nc = q4_is_norm_plus_one(ctx, w_nconv);
            const float eps_ple = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
            const float inv_sq  = 1.0f / sqrtf((float)Q4_HIDDEN_SIZE);
            const uint32_t nw_p = q4_session_n_workers(ctx->sess);

            /* Wave 3C-1B (P3): Place g_all / ss_h / dot_h in free tail of dense_aux [s_tok*2048 .. s_tok*4160),
             * strictly disjoint from dense_qkv (holds q_eff during w_key, then L2-hot 512 KiB gated_l!). */
            float *g_all = dense_aux + (size_t)s_tok * 2048u;

            int ple_key_fused = 0;
#ifdef __hexagon__
            const size_t g_elems = ((size_t)s_tok * 4u + 31u) & ~(size_t)31u;
            const size_t h_elems = ((size_t)s_tok * 8u + 31u) & ~(size_t)31u;
            float *ss_h  = g_all + g_elems;
            float *dot_h = ss_h  + h_elems;
            if (!use_ref_ple && (cmd->flags & Q4_STEP_FLAG_USE_HMX) &&
                ctx->buf_tmp_b && max_ck >= 2u &&
                (((uintptr_t)r_all | (uintptr_t)dense_qkv) & 127u) == 0u) {
                /* Precompute effective nq_eff & nk_eff (64 KiB in idle ctx->buf_tmp_b) + 1 sequential
                 * 8T pass computing q_eff[t,c] = RMSNorm(R[t,c], nq) * nk_eff -> dense_qkv! */
                float *nq_eff = ctx->buf_tmp_b;
                float *nk_eff = ctx->buf_tmp_b + 8192u;
                if (nq) {
                    if (p1_nq) {
                        for (uint32_t i = 0u; i < 8192u; ++i) nq_eff[i] = 1.0f + nq[i];
                    } else {
                        memcpy(nq_eff, nq, 8192u * sizeof(float));
                    }
                } else {
                    for (uint32_t i = 0u; i < 8192u; ++i) nq_eff[i] = 1.0f;
                }
                const float *nk_use = NULL;
                if (nk) {
                    if (p1_nk) {
                        for (uint32_t i = 0u; i < 8192u; ++i) nk_eff[i] = 1.0f + nk[i];
                    } else {
                        memcpy(nk_eff, nk, 8192u * sizeof(float));
                    }
                    nk_use = nk_eff;
                }
                uint16_t *q_eff_f16 = (uint16_t *)dense_qkv;
                q4_ple_qeff_job_t qj = { ctx, r_all, q_eff_f16, nq_eff, nk_use, s_tok, eps_ple };
                if (nw_p > 1u) {
                    q4_pool_dispatch(ctx->sess, q4_ple_qeff_worker, &qj);
                } else {
                    q4_ple_qeff_worker(&qj, 0u, 1u);
                }
                memset(ss_h,  0, (size_t)s_tok * 8u * sizeof(float));
                memset(dot_h, 0, (size_t)s_tok * 8u * sizeof(float));
                q4_ple_gate_acc_t pacc = { q_eff_f16, ss_h, dot_h, s_tok };
                if (q4_linear_ws_bf16_p12_ple_gate(ctx, w_key, ple_f32_all, s_tok,
                                                   cmd->flags, &ple_act, &pacc)) {
                    const float inv_2k = 1.0f / 2048.0f;
                    for (uint32_t t = 0u; t < s_tok; ++t) {
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            const size_t hidx = ((size_t)t * 4u + c) * 2u;
                            const float ss    = ss_h[hidx]  + ss_h[hidx + 1u];
                            const float raw_d = dot_h[hidx] + dot_h[hidx + 1u];
                            const float inv_k = 1.0f / sqrtf(ss * inv_2k + eps_ple);
                            const float s     = (raw_d * inv_k) * inv_sq;
                            const float mag   = sqrtf(fmaxf(fabsf(s), 1e-6f));
                            const float sgn   = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
                            g_all[(size_t)t * 4u + c] = q4_sigmoid_f32(sgn * mag);
                        }
                    }
                    ple_key_fused = 1;
                }
            }
#endif
            if (!ple_key_fused) {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    q4_linear_ws_bf16_p12_ex(ctx, w_key, ple_f32_all, s_tok, c * 2048u, 2048u,
                                             cmd->flags, dense_qkv, 2048u, &ple_act);
                    q4_ple_stream_gate_job_t sgj;
                    sgj.ctx      = ctx;
                    sgj.R        = r_all;
                    sgj.k_stream = dense_qkv;
                    sgj.g_all    = g_all;
                    sgj.nk_c     = nk ? (nk + (size_t)c * 2048u) : NULL;
                    sgj.nq_c     = nq ? (nq + (size_t)c * 2048u) : NULL;
                    sgj.s_tok    = s_tok;
                    sgj.stream_c = c;
                    sgj.eps      = eps_ple;
                    sgj.inv_sq   = inv_sq;
                    sgj.p1_nk    = p1_nk;
                    sgj.p1_nq    = p1_nq;
                    sgj.use_ref  = use_ref_ple;
                    if (nw_p > 1u && ctx->worker_dq) {
                        q4_pool_dispatch(ctx->sess, q4_ple_stream_gate_worker, &sgj);
                    } else {
                        q4_ple_stream_gate_worker(&sgj, 0u, 1u);
                    }
                }
            }

            float *ple_hist  = ctx->state->ple_conv_hist_vaddr
                             ? (float *)(uintptr_t)ctx->state->ple_conv_hist_vaddr : NULL;
            float *conv_last = ctx->buf_hc_u;
            const uint32_t ck_conv = (max_ck >= 32u) ? 16u : ((max_ck >= 18u) ? (max_ck >> 1) : 0u);
            if (ck_conv >= 9u && ctx->buf_tmp_b) {
                /* 1-dispatch L2-hot ck=16 fused gate+RMSNorm+conv4 (1.50 MiB working set, 1x final hist commit!). */
                q4_ple_fused_conv_job_t fcj;
                memset(&fcj, 0, sizeof(fcj));
                fcj.R             = r_all;
                fcj.val           = dense_aux;
                fcj.g_all         = g_all;
                fcj.gated_l       = dense_qkv;
                fcj.normd_ring[0] = ctx->buf_tmp_b;
                fcj.normd_ring[1] = ctx->buf_tmp_b + (size_t)ck_conv * 8192u;
                fcj.ple_hist      = ple_hist;
                fcj.nc            = nc;
                fcj.kw            = kw;
                fcj.conv_last     = conv_last;
                fcj.s_tok         = s_tok;
                fcj.ck_conv       = ck_conv;
                fcj.eps           = eps_ple;
                fcj.p1_nc         = p1_nc;
                fcj.use_ref       = use_ref_ple;
                q4_submk_barrier_init(&fcj.bar);
                if (nw_p > 1u) {
                    q4_pool_dispatch(ctx->sess, q4_ple_fused_conv_worker, &fcj);
                } else {
                    q4_ple_fused_conv_worker(&fcj, 0u, 1u);
                }
                q4_dbg_emit(ctx, 0u, Q4_PLE_LAYER_ID, "layer1_ple_gate",
                            g_all + (size_t)(s_tok - 1u) * 4u, 4u * sizeof(float));
                q4_dbg_emit(ctx, 0u, Q4_PLE_LAYER_ID, "layer1_ple_conv",
                            conv_last, 8192u * sizeof(float));
                q4_dbg_emit(ctx, Q4_DBG_POST_PLE, Q4_PLE_LAYER_ID, "layer1_ple_out",
                            r_all + (size_t)(s_tok - 1u) * 8192u, 8192u * sizeof(float));
                if (ple_hist) {
                    const uint32_t n_ch     = (s_tok + ck_conv - 1u) / ck_conv;
                    const uint32_t last_ci  = n_ch - 1u;
                    const uint32_t last_off = last_ci * ck_conv;
                    const float   *last_n   = fcj.normd_ring[last_ci & 1u];
                    const float   *prev_n   = fcj.normd_ring[(last_ci ^ 1u) & 1u];
                    for (uint32_t i = 0u; i < 9u; ++i) {
                        const uint32_t g = s_tok - 9u + i;
                        const float   *src = (g >= last_off)
                            ? (last_n + (size_t)(g - last_off) * 8192u)
                            : (prev_n + (size_t)(g - (last_off - ck_conv)) * 8192u);
                        memcpy(ple_hist + (size_t)i * 8192u, src, 8192u * sizeof(float));
                    }
                }
            } else {
                for (uint32_t off = 0u; off < s_tok; off += max_ck) {
                    const uint32_t ck      = ((s_tok - off) > max_ck) ? max_ck : (s_tok - off);
                    const int      emit_d  = (off + ck == s_tok) ? 1 : 0;
                    float         *r_sub   = r_all + (size_t)off * 8192u;
                    float         *gated_l = dense_qkv;
                    float         *normd_l = ctx->buf_tmp_b;

                    q4_ple_apply_gate_job_t agj;
                    agj.val     = dense_aux + (size_t)off * 2048u;
                    agj.g_ck    = g_all     + (size_t)off * 4u;
                    agj.gated   = gated_l;
                    agj.normd   = normd_l;
                    agj.nc      = nc;
                    agj.batch_k = ck;
                    agj.eps     = eps_ple;
                    agj.p1_nc   = p1_nc;
                    agj.use_ref = use_ref_ple;
                    if (ck > 1u && nw_p > 1u) {
                        q4_pool_dispatch(ctx->sess, q4_ple_apply_gate_norm_worker, &agj);
                    } else {
                        q4_ple_apply_gate_norm_worker(&agj, 0u, 1u);
                    }
                    if (emit_d) {
                        q4_dbg_emit(ctx, 0u, Q4_PLE_LAYER_ID, "layer1_ple_gate",
                                    g_all + (size_t)(s_tok - 1u) * 4u, 4u * sizeof(float));
                    }

                    q4_ple_conv_job_t cj;
                    cj.ctx         = ctx;
                    cj.R           = r_sub;
                    cj.gated       = gated_l;
                    cj.normd       = normd_l;
                    cj.ple_hist    = ple_hist;
                    cj.kw          = kw;
                    cj.conv_last   = conv_last;
                    cj.batch_k     = ck;
                    cj.tree_active = 0;
                    cj.use_ref     = use_ref_ple;
                    if (ck > 1u && nw_p > 1u) {
                        q4_pool_dispatch(ctx->sess, q4_ple_conv_worker, &cj);
                    } else {
                        q4_ple_conv_worker(&cj, 0u, 1u);
                    }
                    if (emit_d) {
                        q4_dbg_emit(ctx, 0u, Q4_PLE_LAYER_ID, "layer1_ple_conv",
                                    conv_last, 8192u * sizeof(float));
                        q4_dbg_emit(ctx, Q4_DBG_POST_PLE, Q4_PLE_LAYER_ID, "layer1_ple_out",
                                    r_sub + (size_t)(ck - 1u) * 8192u, 8192u * sizeof(float));
                    }
                    if (cmd->flags & Q4_STEP_FLAG_VERIFY_NOMUT) {
                        if (ctx->shadow.ple_normd) {
                            memcpy(ctx->shadow.ple_normd, normd_l, (size_t)ck * 8192u * sizeof(float));
                        }
                    } else if (ple_hist) {
                        q4_ple_commit_hist(ple_hist, normd_l, ck);
                    }
                }
            }
            free(kw_alloc);
            if (prof) prof->ple_pcycles += q4_read_pcycles() - ple_c0;
        } else {
            for (uint32_t off = 0u; off < s_tok; off += max_ck) {
                const uint32_t ck = ((s_tok - off) > max_ck) ? max_ck : (s_tok - off);
                const float *ple_f32 = NULL;
                if (is_bf16) {
                    q4_bf16_to_f32_job_t bj = { (const uint16_t *)(uintptr_t)ple_va + (size_t)off * Q4_HIDDEN_SIZE,
                                                ctx->buf_R, ck, use_ref_ple };
                    if (ck > 1u && q4_session_n_workers(ctx->sess) > 1u) {
                        q4_pool_dispatch(ctx->sess, q4_bf16_to_f32_2048_worker, &bj);
                    } else {
                        q4_bf16_to_f32_2048_worker(&bj, 0u, 1u);
                    }
                    ple_f32 = ctx->buf_R;
                } else {
                    ple_f32 = (const float *)(uintptr_t)ple_va + (size_t)off * Q4_HIDDEN_SIZE;
                }
                q4_ple_layer1_forward(ctx, r_all + (size_t)off * 8192u, ck, ple_f32, cmd->flags, prof);
            }
        }
        ctx->tp_l1_ple_done = 1u;
    }

    /* 1. mHC_attn read across all s_tok -> x_attn [s_tok, 2048] & post-sigmoid hp_attn [s_tok, 4].
     * #1037 + Wave 3A (H2): True WS Q8_G64 Deep-HMX fusing deferred OP=18(l-1) writeback (ep_bo1+ep_bo2)! */
    uint64_t hc0 = q4_read_pcycles();
    const float hc_eps_pre = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const int   hc_p1_attn = q4_is_norm_plus_one(ctx, &ctx->layer_t[l][Q4_TID_HC_ATTN_NORM]);
    if (!q4_hc_read_ws_q8_hmx_ex(ctx, r_all, s_tok, ep_bo1, ep_bo2, ep_hp,
                                 &ctx->layer_t[l][Q4_TID_HC_ATTN_NORM],
                                 &ctx->layer_t[l][Q4_TID_HC_ATTN_DOWN],
                                 &ctx->layer_t[l][Q4_TID_HC_ATTN_INJECT],
                                 &ctx->layer_t[l][Q4_TID_HC_ATTN_UP],
                                 hc_eps_pre, hc_p1_attn, cmd->flags, x_attn, hp_attn)) {
        if ((ep_bo1 || ep_bo2) && ep_hp) {
            q4_hc_write_precomputed_add2_ctx(ctx, r_all, ep_bo1, ep_bo2, ep_hp, s_tok, use_ref_pre);
        }
        float *inj_buf = ctx->hc_inj_buf;
        for (uint32_t off = 0u; off < s_tok; off += max_ck) {
            const uint32_t ck = ((s_tok - off) > max_ck) ? max_ck : (s_tok - off);
            float *xa_sub = x_attn + (size_t)off * Q4_HIDDEN_SIZE;
            float *xa_dst = (((uintptr_t)xa_sub & 127u) == 0u) ? xa_sub : ctx->buf_mixed;
            q4_hc_write_read_fused_ex(ctx, r_all + (size_t)off * 8192u, ck, NULL, NULL,
                                      &ctx->layer_t[l][Q4_TID_HC_ATTN_NORM],
                                      &ctx->layer_t[l][Q4_TID_HC_ATTN_DOWN_INJECT],
                                      &ctx->layer_t[l][Q4_TID_HC_ATTN_DOWN],
                                      &ctx->layer_t[l][Q4_TID_HC_ATTN_INJECT],
                                      &ctx->layer_t[l][Q4_TID_HC_ATTN_UP],
                                      NULL, 0u,
                                      cmd->flags, xa_dst, inj_buf);
            if (xa_dst != xa_sub) {
                memcpy(xa_sub, xa_dst, (size_t)ck * Q4_HIDDEN_SIZE * sizeof(float));
            }
            for (uint32_t t = 0u; t < ck; ++t) {
                const float *ij = inj_buf + (size_t)t * Q4_HC_STREAMS;
                float       *hp = hp_attn + (size_t)(off + t) * Q4_HC_STREAMS;
                hp[0] = 2.0f * q4_sigmoid_f32(ij[0] * 0.25f);
                hp[1] = 2.0f * q4_sigmoid_f32(ij[1] * 0.25f);
                hp[2] = 2.0f * q4_sigmoid_f32(ij[2] * 0.25f);
                hp[3] = 2.0f * q4_sigmoid_f32(ij[3] * 0.25f);
            }
        }
    }
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

    /* 2. Optional DFlash2 BLOCK_INPUT tap capture ([s_tok, 10240] at aux_vaddr or df_taps_vaddr) */
    if (cmd->flags & Q4_STEP_FLAG_CAPTURE_TAPS) {
        uint64_t tva = cmd->aux_vaddr ? cmd->aux_vaddr : ctx->state->df_taps_vaddr;
        if (tva) {
            uint32_t tap_layers[Q4_DF_NUM_TAPS] = { 19u, 23u, 27u, 31u, 35u };
            uint32_t tap_style = Q4_DF_TAP_BLOCK_INPUT;
            if (ctx->df_hdr && ctx->df_hdr->n_target_layers == Q4_DF_NUM_TAPS) {
                for (uint32_t i = 0u; i < Q4_DF_NUM_TAPS; ++i) {
                    tap_layers[i] = ctx->df_hdr->target_layer_ids[i];
                }
                tap_style = ctx->df_hdr->tap_style;
            }
            if (tap_style == Q4_DF_TAP_BLOCK_INPUT) {
                float *df_taps = (float *)(uintptr_t)tva;
                for (uint32_t ti = 0u; ti < Q4_DF_NUM_TAPS; ++ti) {
                    if (l == tap_layers[ti] + 1u) {
                        for (uint32_t t = 0u; t < s_tok; ++t) {
                            memcpy(df_taps + (size_t)t * 10240u + (size_t)ti * 2048u,
                                   x_attn  + (size_t)t * 2048u,
                                   2048u * sizeof(float));
                        }
                    }
                }
            }
        }
    }

    /* 3. Weight-Stationary Dense Input Projections (1x weight load across all s_tok!) */
    const uint64_t qmask    = ctx->rm_hdr ? ctx->rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
    const int      is_qsa_l = q4_layer_is_qsa(qmask, l) ? 1 : 0;
    int rc = Q4_OK;
    uint64_t p0 = q4_read_pcycles();

    if (!is_qsa_l) {
        /* GDN: qkv [s_tok, 8192], aux [s_tok, 4160] (z[4096] + beta[32] + alpha[32]) */
        const q4_tensor_view_t *w_qkvz = &ctx->layer_t[l][Q4_TID_ATTN_QKV_GATE];
        const q4_tensor_view_t *w_qkv  = &ctx->layer_t[l][Q4_TID_GDN_QKV];
        const q4_tensor_view_t *w_gate = &ctx->layer_t[l][Q4_TID_GDN_GATE];
        const q4_tensor_view_t *w_ba   = &ctx->layer_t[l][Q4_TID_SSM_BETA_ALPHA];
        const q4_tensor_view_t *w_beta = &ctx->layer_t[l][Q4_TID_SSM_BETA];
        const q4_tensor_view_t *w_alp  = &ctx->layer_t[l][Q4_TID_SSM_ALPHA];
        ctx->tp_gdn_f16.valid = 0u;
        ctx->tp_gdn_u8.valid  = 0u;
        int did_gdn_f16 = 0;

        if (w_qkv->data && w_gate->data) {
            /* Wave 3C-2 (G-IN): 1024-row FITQ-t4 WS W8A8 -> non-pow2 FP16 dense_qkv (8256 u16) &
             * dense_aux (4224 u16 = 4096 FP16 z + 64 FP32 beta/alpha @ +2048 f32)! */
            if (s_tok > max_ck && s_tok <= Q4_TWO_PASS_MAX_STOK &&
                q4_linear_pair_ws_fitq_f16_ex(ctx, w_qkv, 8192u, (uint16_t *)dense_qkv, 8256u,
                                              w_gate, 4096u, (uint16_t *)dense_aux, 4224u,
                                              x_attn, s_tok, cmd->flags)) {
                did_gdn_f16 = 1;
            } else {
                q4_linear_pair_ws_f32(ctx, w_qkv, 8192u, dense_qkv, 8192u,
                                      w_gate, 4096u, dense_aux, 4160u,
                                      x_attn, s_tok, cmd->flags);
            }
        } else if (w_qkvz->data) {
            for (uint32_t off = 0u; off < s_tok; off += max_ck) {
                const uint32_t ck = ((s_tok - off) > max_ck) ? max_ck : (s_tok - off);
                float *qkvz = ctx->buf_qkvz;
                q4_linear_f32(ctx, w_qkvz, x_attn + (size_t)off * Q4_HIDDEN_SIZE, ck,
                              0u, 12288u, cmd->flags, qkvz, 12288u);
                for (uint32_t t = 0u; t < ck; ++t) {
                    const float *src = qkvz + (size_t)t * 12288u;
                    memcpy(dense_qkv + (size_t)(off + t) * 8192u, src,         8192u * sizeof(float));
                    memcpy(dense_aux + (size_t)(off + t) * 4160u, src + 8192u, 4096u * sizeof(float));
                }
            }
        } else {
            rc = Q4_ERR_NOT_INIT;
            goto dense_pre_exit;
        }

        const uint32_t ba_off = did_gdn_f16 ? 2048u : 4096u;
        const uint32_t ba_str = did_gdn_f16 ? 2112u : 4160u;
        if (w_beta->data && w_alp->data) {
            if (!q4_deltanet_proj_ba_ws_f16(ctx, w_beta, w_alp, x_attn, s_tok, cmd->flags,
                                            dense_aux + ba_off, ba_str)) {
                q4_linear_pair_ws_f32(ctx, w_beta, 32u, dense_aux + ba_off, ba_str,
                                      w_alp, 32u, dense_aux + ba_off + 32u, ba_str,
                                      x_attn, s_tok, cmd->flags);
            }
        } else if (w_ba->data) {
            q4_linear_ws_f32(ctx, w_ba, x_attn, s_tok, 0u, 64u, cmd->flags,
                             dense_aux + ba_off, ba_str);
        } else {
            rc = Q4_ERR_NOT_INIT;
            goto dense_pre_exit;
        }
        if (did_gdn_f16) {
            ctx->tp_gdn_f16.qkv_base     = dense_qkv;
            ctx->tp_gdn_f16.aux_base     = dense_aux;
            ctx->tp_gdn_f16.layer_id     = l;
            ctx->tp_gdn_f16.s_tok        = s_tok;
            ctx->tp_gdn_f16.qkv_stride_h = 8256u;
            ctx->tp_gdn_f16.aux_stride_h = 4224u;
            ctx->tp_gdn_f16.valid        = 1u;
        }
        if (prof) prof->gdn_proj_pcycles += q4_read_pcycles() - p0;
    } else {
        ctx->tp_gdn_f16.valid = 0u;
        ctx->tp_gdn_u8.valid  = 0u;
        /* QSA: q_full [s_tok, 8192], aux [s_tok, 1664] (k[512]+v[512]+iq[512]+ik[128]) */
        const q4_tensor_view_t *w_q   = &ctx->layer_t[l][Q4_TID_ATTN_Q];
        const q4_tensor_view_t *w_k   = &ctx->layer_t[l][Q4_TID_ATTN_K];
        const q4_tensor_view_t *w_v   = &ctx->layer_t[l][Q4_TID_ATTN_V];
        const q4_tensor_view_t *w_iq  = &ctx->layer_t[l][Q4_TID_INDEXER_Q_PROJ];
        const q4_tensor_view_t *w_ik  = &ctx->layer_t[l][Q4_TID_INDEXER_K_PROJ];
        const q4_tensor_view_t *w_iqn = &ctx->layer_t[l][Q4_TID_INDEXER_Q_NORM];
        const q4_tensor_view_t *w_ikn = &ctx->layer_t[l][Q4_TID_INDEXER_K_NORM];
        if (!w_q->data || !w_k->data || !w_v->data) {
            rc = Q4_ERR_NOT_INIT;
            goto dense_pre_exit;
        }

        const uint32_t budget = (ctx->rm_hdr && ctx->rm_hdr->qsa_top_k_tokens > 0u)
                              ? ctx->rm_hdr->qsa_top_k_tokens : Q4_QSA_TOP_K_TOKENS;
        const uint32_t b_cap  = (budget > 2048u) ? 2048u : budget;
        const uint32_t dense_max = ((b_cap >> 2) << 2) + 3u; /* Wave 4E (W4E-1 / llama.cpp#34959): 2051 for budget=2048 */
        const int has_idx_k   = (w_ik->data && w_ikn->data) ? 1 : 0;
        const int has_idx     = (has_idx_k && w_iq->data && w_iqn->data) ? 1 : 0;
        const int need_scores = ((cmd->pos_start + s_tok) > dense_max) ||
                                (ctx->dbg.on_tensor != NULL) ||
                                (ctx->dbg.buf && ctx->dbg.point == Q4_DBG_QSA_IDX_TOPK);

        /* Wave 3D (W3D-2b): Share 1x pre-packed WS activation cache across Q, K, V, IQ, IK! */
        q4_fitq_ws_act_t ws_act;
        q4_t32_ws_u8_act_t t32_act;
        memset(&ws_act, 0, sizeof(ws_act));
        memset(&t32_act, 0, sizeof(t32_act));
        q4_linear_ws_f32_cached(ctx, w_q, x_attn, s_tok, 0u, 8192u, cmd->flags,
                                dense_qkv, 8192u, &ws_act, &t32_act);
        q4_linear_ws_f32_cached(ctx, w_k, x_attn, s_tok, 0u, 512u, cmd->flags,
                                dense_aux + 0u, 1664u, &ws_act, &t32_act);
        q4_linear_ws_f32_cached(ctx, w_v, x_attn, s_tok, 0u, 512u, cmd->flags,
                                dense_aux + 512u, 1664u, &ws_act, &t32_act);
        if (need_scores && has_idx) {
            q4_linear_ws_f32_cached(ctx, w_iq, x_attn, s_tok, 0u, 512u, cmd->flags,
                                    dense_aux + 1024u, 1664u, &ws_act, &t32_act);
        }
        if (has_idx_k) {
            q4_linear_ws_f32_cached(ctx, w_ik, x_attn, s_tok, 0u, Q4_QSA_IDX_DIM, cmd->flags,
                                    dense_aux + 1536u, 1664u, &ws_act, &t32_act);
        }
        if (prof) prof->qsa_proj_pcycles += q4_read_pcycles() - p0;
    }

dense_pre_exit:
    q4_vtcm_preload_drain(ctx);
    if (prof) {
        prof->hmx_pcycles += ctx->hmx_pcycles_acc;
        ctx->hmx_pcycles_acc = 0ULL;
    }
    return rc;
}

int q4_engine_two_pass_dense_post(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd || !ctx->state) return Q4_ERR_NOT_INIT;
    const uint32_t s_tok    = cmd->batch_k;
    const uint32_t l        = cmd->layer_id;
    const uint32_t n_layers = ctx->rm_hdr ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    if (s_tok == 0u || s_tok > Q4_TWO_PASS_MAX_STOK ||
        n_layers == 0u || n_layers > Q4_TRUNK_LAYERS ||
        l >= n_layers || l >= Q4_TRUNK_LAYERS) return Q4_ERR_INVALID_ARG;
    if (cmd->flags & Q4_STEP_FLAG_VERIFY_NOMUT) return Q4_ERR_INVALID_ARG;
    if (cmd->moe_top_k > Q4_MOE_MAX_TOP_K ||
        cmd->moe_norm_cal > Q4_MOE_CAL_TOKEN_ALPHA ||
        cmd->moe_k_train > Q4_MOE_MAX_TOP_K) {
        return Q4_ERR_INVALID_ARG;
    }
    if (!cmd->arg[0] || !cmd->arg[1] || !cmd->arg[2] || !cmd->arg[3] ||
        !cmd->arg[4] || !cmd->arg[5] || !cmd->arg[6]) {
        return Q4_ERR_INVALID_ARG;
    }

    float       *r_all      = (float       *)(uintptr_t)cmd->arg[0];
    float       *o_gated    = (float       *)(uintptr_t)cmd->arg[1];
    const float *hp_attn    = (const float *)(uintptr_t)cmd->arg[2];
    float       *x_moe      = (float       *)(uintptr_t)cmd->arg[3];
    float       *hp_mlp     = (float       *)(uintptr_t)cmd->arg[4];
    uint16_t    *router_idx = (uint16_t    *)(uintptr_t)cmd->arg[5];
    float       *router_w   = (float       *)(uintptr_t)cmd->arg[6];
    q4_prof_t   *prof       = cpl ? &cpl->prof : NULL;

    const uint8_t  prev_moe_k   = ctx->moe_top_k_override;
    const uint8_t  prev_moe_cal = ctx->moe_norm_cal;
    const uint8_t  prev_moe_kt  = ctx->moe_k_train_override;
    const uint8_t  prev_gpu_pct = ctx->moe_prefill_gpu_pct;
    const uint32_t prev_accel   = ctx->moe_accel_mask;
    ctx->moe_top_k_override     = cmd->moe_top_k;
    ctx->moe_norm_cal           = cmd->moe_norm_cal;
    ctx->moe_k_train_override   = cmd->moe_k_train;
    ctx->moe_prefill_gpu_pct    = 0u;
    ctx->moe_accel_mask         = cmd->accel_mask;

    ctx->shadow.active   = 0;
    ctx->shadow_was_ref  = 0u;
    ctx->hc_pend_write   = 0u;
    ctx->tp_l1_ple_done  = 0u;
    ctx->hmx_pcycles_acc = 0ULL;
    q4_vtcm_preload_drain(ctx);

    const uint64_t qmask     = ctx->rm_hdr ? ctx->rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
    const int      is_qsa_l  = q4_layer_is_qsa(qmask, l) ? 1 : 0;
    const int      use_ref_l = (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const uint32_t max_ck    = (ctx->max_batch_k > 0u && ctx->max_batch_k <= Q4_MAX_BATCH_K)
                             ? ctx->max_batch_k : Q4_MAX_BATCH_K;
    int rc = Q4_OK;

    /* Flush any dangling prior H2 state on this slice before mutating r_all / o_gated. */
    q4_tp_flush_sh(ctx, use_ref_l, prof);
    if (ctx->tp_ep.valid && ctx->tp_ep.r_all == r_all) {
        q4_tp_flush_ep(ctx, use_ref_l, prof);
    }

    /* 1. Weight-stationary output projection w_o [2048x4096]: o_gated -> temp x_moe,
     *    then fold R_all += hp_attn * y_attn (zero extra scratch allocation!). */
    const q4_tensor_view_t *w_o = is_qsa_l ? &ctx->layer_t[l][Q4_TID_ATTN_OUTPUT]
                                           : &ctx->layer_t[l][Q4_TID_SSM_OUT];
    if (!w_o->data) {
        rc = Q4_ERR_NOT_INIT;
        goto dense_post_exit;
    }
    {
        uint64_t p0 = q4_read_pcycles();
        const int use_pre_u8 = (!is_qsa_l && ctx->tp_gdn_u8.valid && !ctx->tp_gdn_u8.is_fitq &&
                                ctx->tp_gdn_u8.layer_id == l &&
                                ctx->tp_gdn_u8.s_tok == s_tok &&
                                ctx->tp_gdn_u8.o_gated_base == o_gated &&
                                w_o->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
                                w_o->k_cols == ctx->tp_gdn_u8.k_cols &&
                                w_o->fwht_block_size == ctx->tp_gdn_u8.fwht_blk &&
                                w_o->fwht_seed == ctx->tp_gdn_u8.fwht_seed &&
                                (w_o->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) == ctx->tp_gdn_u8.fwht_flags) ? 1 : 0;
        const int use_pre_fitq = (!is_qsa_l && ctx->tp_gdn_u8.valid && ctx->tp_gdn_u8.is_fitq &&
                                  (cmd->flags & Q4_STEP_FLAG_USE_HMX) &&
                                  !(cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                                  ctx->tp_gdn_u8.layer_id == l &&
                                  ctx->tp_gdn_u8.s_tok == s_tok &&
                                  ctx->tp_gdn_u8.o_gated_base == o_gated &&
                                  w_o->layout_mode == Q4_LAYOUT_HVX_FITQ32 &&
                                  w_o->qtype == Q4_QT_HVX_FITQ_T4 &&
                                  w_o->k_cols == ctx->tp_gdn_u8.k_cols) ? 1 : 0;
        const int u8_cleaned = (int)ctx->tp_gdn_u8.act_cleaned;
        q4_fitq_ws_act_t gdn_fitq_act;
        if (use_pre_fitq) {
            memset(&gdn_fitq_act, 0, sizeof(gdn_fitq_act));
            gdn_fitq_act.x_ptr        = o_gated;
            gdn_fitq_act.in_signs_ptr = ctx->tp_gdn_u8.fitq_in_signs;
            gdn_fitq_act.max_norm_a   = ctx->tp_gdn_u8.fitq_max_norm_a;
            gdn_fitq_act.s_tok        = s_tok;
            gdn_fitq_act.k_cols       = ctx->tp_gdn_u8.k_cols;
            gdn_fitq_act.rot_in       = ctx->tp_gdn_u8.fitq_rot_in;
            gdn_fitq_act.c256         = ctx->tp_gdn_u8.fitq_c256;
            gdn_fitq_act.has_in_signs = ctx->tp_gdn_u8.fitq_has_in_signs;
            gdn_fitq_act.valid        = 1u;
        }
        ctx->tp_gdn_u8.valid  = 0u;
        ctx->tp_gdn_f16.valid = 0u;
        if (use_pre_fitq) {
            q4_linear_ws_f32_ex(ctx, w_o, o_gated, s_tok, 0u, Q4_HIDDEN_SIZE, cmd->flags,
                                x_moe, Q4_HIDDEN_SIZE, &gdn_fitq_act);
        } else if (!use_pre_u8 ||
            !q4_linear_ws_tile32_prepacked_u8(ctx, w_o, s_tok, 0u, Q4_HIDDEN_SIZE,
                                              cmd->flags, x_moe, Q4_HIDDEN_SIZE, u8_cleaned)) {
            q4_linear_ws_f32(ctx, w_o, o_gated, s_tok, 0u, Q4_HIDDEN_SIZE, cmd->flags,
                             x_moe, Q4_HIDDEN_SIZE);
        }
        if (prof) {
            uint64_t dt = q4_read_pcycles() - p0;
            if (is_qsa_l) prof->qsa_proj_pcycles += dt;
            else          prof->gdn_proj_pcycles += dt;
        }
    }
    /* 2. Fused y_attn writeback (R_all += hp_attn * x_moe) + Weight-Stationary mHC_mlp read
     *    -> new x_moe [s_tok, 2048] & post-sigmoid hp_mlp [s_tok, 4].
     *    Aliasing-safe: Pass 1 reads prev_bo (x_moe = y_attn) and finishes across all s_tok
     *    BEFORE Pass 2 writes mixed_out (new x_moe)! Eliminates 5.12 GB cold r_all sweep! */
    {
        uint64_t hc0 = q4_read_pcycles();
        const float hc_eps_post = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
        const int   hc_p1_ffn   = q4_is_norm_plus_one(ctx, &ctx->layer_t[l][Q4_TID_HC_FFN_NORM]);
        if (!q4_hc_read_ws_q8_hmx(ctx, r_all, s_tok, x_moe, hp_attn,
                                  &ctx->layer_t[l][Q4_TID_HC_FFN_NORM],
                                  &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN],
                                  &ctx->layer_t[l][Q4_TID_HC_FFN_INJECT],
                                  &ctx->layer_t[l][Q4_TID_HC_FFN_UP],
                                  hc_eps_post, hc_p1_ffn, cmd->flags, x_moe, hp_mlp)) {
            q4_hc_write_precomputed_ctx(ctx, r_all, x_moe, hp_attn, s_tok, use_ref_l);
            float *inj_buf = ctx->hc_inj_buf;
            for (uint32_t off = 0u; off < s_tok; off += max_ck) {
                const uint32_t ck = ((s_tok - off) > max_ck) ? max_ck : (s_tok - off);
                float *xm_sub = x_moe + (size_t)off * Q4_HIDDEN_SIZE;
                float *xm_dst = (((uintptr_t)xm_sub & 127u) == 0u) ? xm_sub : ctx->buf_mixed;
                q4_hc_write_read_fused_ex(ctx, r_all + (size_t)off * 8192u, ck, NULL, NULL,
                                          &ctx->layer_t[l][Q4_TID_HC_FFN_NORM],
                                          &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN_INJECT],
                                          &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN],
                                          &ctx->layer_t[l][Q4_TID_HC_FFN_INJECT],
                                          &ctx->layer_t[l][Q4_TID_HC_FFN_UP],
                                          NULL, 0u,
                                          cmd->flags, xm_dst, inj_buf);
                if (xm_dst != xm_sub) {
                    memcpy(xm_sub, xm_dst, (size_t)ck * Q4_HIDDEN_SIZE * sizeof(float));
                }
                for (uint32_t t = 0u; t < ck; ++t) {
                    const float *ij = inj_buf + (size_t)t * Q4_HC_STREAMS;
                    float       *hp = hp_mlp  + (size_t)(off + t) * Q4_HC_STREAMS;
                    hp[0] = 2.0f * q4_sigmoid_f32(ij[0] * 0.25f);
                    hp[1] = 2.0f * q4_sigmoid_f32(ij[1] * 0.25f);
                    hp[2] = 2.0f * q4_sigmoid_f32(ij[2] * 0.25f);
                    hp[3] = 2.0f * q4_sigmoid_f32(ij[3] * 0.25f);
                }
            }
        }
        if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;
    }

    /* 3. Router top-k across all s_tok -> router_idx, router_w */
    rc = q4_moe_eval_router_only(ctx, l, x_moe, s_tok, cmd->flags, router_idx, router_w, prof);
    if (rc != Q4_OK) goto dense_post_exit;

    /* 4. Weight-stationary Shared Expert reusing DEAD o_gated [s_tok, 4096]:
     *    y_shared = o_gated[s_tok*2048 .. s_tok*4096) — 100% DISJOINT from both fallback
     *    g_buf+u_buf [0 .. s_tok*1024) AND y_gpu [0 .. s_tok*2048) + q4_dsp_main.c dcache_inv!
     *    Wave 3A (H2 Half 1): Defer R_all += hp_mlp * y_shared -> seed y_routed in OP=17! */
    {
        float *y_shared = o_gated + (size_t)s_tok * 2048u;
        rc = q4_moe_eval_shared_ws(ctx, l, x_moe, s_tok, cmd->flags, o_gated, y_shared, prof);
        if (rc != Q4_OK) goto dense_post_exit;
        if (!use_ref_l && s_tok > max_ck) {
            ctx->tp_sh.r_all    = r_all;
            ctx->tp_sh.x_moe    = x_moe;
            ctx->tp_sh.hp_mlp   = hp_mlp;
            ctx->tp_sh.y_shared = y_shared;
            ctx->tp_sh.layer_id = l;
            ctx->tp_sh.s_tok    = s_tok;
            ctx->tp_sh.valid    = 1u;
        } else {
            uint64_t hc0 = q4_read_pcycles();
            q4_hc_write_precomputed_ctx(ctx, r_all, y_shared, hp_mlp, s_tok, use_ref_l);
            if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;
        }
        ctx->tp_last_op26.r_all    = r_all;
        ctx->tp_last_op26.layer_id = l;
        ctx->tp_last_op26.s_tok    = s_tok;
        ctx->tp_last_op26.valid    = 1u;
    }

dense_post_exit:
    ctx->moe_top_k_override   = prev_moe_k;
    ctx->moe_norm_cal         = prev_moe_cal;
    ctx->moe_k_train_override = prev_moe_kt;
    ctx->moe_prefill_gpu_pct  = prev_gpu_pct;
    ctx->moe_accel_mask       = prev_accel;
    q4_vtcm_preload_drain(ctx);
    if (prof) {
        prof->hmx_pcycles += ctx->hmx_pcycles_acc;
        ctx->hmx_pcycles_acc = 0ULL;
    }
    return rc;
}

/* =========================================================================
 * Wave 4E (W4E-3): Phase 3 Parallel Multi-Agent Core (include/q4_agent_pool.h)
 *   1. Q4_OP_AGENT_SLOT_BIND (40): < 0.1 ms zero-copy multi-slot Q4State
 *      pointer swap with strict per-slot qsa_idx & GDN coherency isolation.
 *   2. <= 20 ms P0 layer-boundary preemption (q4_preempt_ctrl_t) + cancel_slot_mask
 *      + Q4_OP_AGENT_RESUME_LAYER (42) 0-ULP bit-exact resume.
 *   3. Q4_OP_AGENT_MICROBATCH (41): B=1..4 continuous micro-batching sharing 1x
 *      weight reads (mHC, dense GDN/QSA proj, MoE, output_hc, lm_head) while
 *      keeping GDN S, conv1d, QSA KV+qsa_idx, PLE conv1d, & token_pos 100% isolated.
 * ========================================================================= */

static inline void q4_agent_kv_fmt_bpt(uint32_t kv_fmt, uint32_t *kbpt,
                                       uint32_t *vbpt, uint32_t *sbpt) {
    if (kv_fmt == Q4_KV_FMT_K8V4_G64) {
        *kbpt = 512u; *vbpt = 256u; *sbpt = 32u;
    } else if (kv_fmt == Q4_KV_FMT_INT8_SYM) {
        *kbpt = 512u; *vbpt = 512u; *sbpt = 32u;
    } else {
        *kbpt = 1024u; *vbpt = 1024u; *sbpt = 0u;
    }
}

static void q4_agent_reset_active_qsa_idx(q4_engine_ctx_t *ctx) {
    for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
        ctx->qsa_idx[s].ix_len   = 0u;
        ctx->qsa_idx[s].snap_len = 0u;
        memset(ctx->qsa_idx[s].ix_tail, 0, sizeof(ctx->qsa_idx[s].ix_tail));
        memset(ctx->qsa_idx[s].ix_tail_pos3d, 0, sizeof(ctx->qsa_idx[s].ix_tail_pos3d));
        ctx->qsa_idx[s].ix_tail_pos3d_valid = 0u;
        memset(ctx->qsa_idx[s].snap_tail_pos3d, 0, sizeof(ctx->qsa_idx[s].snap_tail_pos3d));
        ctx->qsa_idx[s].snap_tail_pos3d_valid = 0u;
        memset(ctx->qsa_idx[s].ix_dead, 0, sizeof(ctx->qsa_idx[s].ix_dead));
        memset(ctx->qsa_idx[s].ix_dead_bf16, 0, sizeof(ctx->qsa_idx[s].ix_dead_bf16));
        memset(ctx->qsa_idx[s].snap_dead_bf16, 0, sizeof(ctx->qsa_idx[s].snap_dead_bf16));
        for (uint32_t r = 0u; r < 4u; r++) ctx->qsa_idx[s].ext40_rec_blk[r] = 0xFFFFFFFFu;
        ctx->qsa_evicted_pages[s] = 0u;
    }
    ctx->gdn_s_l2_dirty    = (1u << Q4_GDN_LAYERS) - 1u;
    ctx->gdn_s_dma_written = 0u;
    ctx->gdn_s_f16_packed  = 0u;
    ctx->gdn_s_f16_banned  = 0u;
}

static __attribute__((noinline)) int q4_agent_bind_slot_desc(
    q4_engine_ctx_t *ctx, q4_agent_slot_desc_t *slot) {
    if (!ctx || !ctx->ready || !ctx->state || !slot) return Q4_ERR_INVALID_ARG;
    const uint32_t new_id = slot->slot_id;
    if (new_id >= Q4_AGENT_MAX_SLOTS) return Q4_ERR_INVALID_ARG;

    q4_tp_flush_pending(ctx, 0, NULL);
    q4_vtcm_preload_drain(ctx);
    q4_state_desc_t *st = ctx->state;

    if (!ctx->agent_rt.slot_qsa_idx) {
        ctx->agent_rt.slot_qsa_idx =
            (q4_qsa_idx_state_t (*)[Q4_QSA_LAYERS + 1u])calloc(
                Q4_AGENT_MAX_SLOTS, sizeof(*ctx->agent_rt.slot_qsa_idx));
        if (!ctx->agent_rt.slot_qsa_idx) return Q4_ERR_INTERNAL;
    }

    const uint32_t prev_id = ctx->agent_rt.active_slot_id;
    if (prev_id == Q4_AGENT_SLOT_NONE) {
        if (!ctx->agent_rt.saved_legacy_valid) {
            memcpy(ctx->agent_rt.saved_legacy_idx, ctx->qsa_idx, sizeof(ctx->qsa_idx));
            ctx->agent_rt.saved_legacy_shadow = ctx->shadow;
            memset(&ctx->shadow, 0, sizeof(ctx->shadow));
            ctx->agent_rt.saved_legacy_valid  = 1u;
        }
    } else if (prev_id < Q4_AGENT_MAX_SLOTS && prev_id != new_id) {
        memcpy(ctx->agent_rt.slot_qsa_idx[prev_id], ctx->qsa_idx, sizeof(ctx->qsa_idx));
        memcpy(ctx->agent_rt.slot_qsa_evicted[prev_id], ctx->qsa_evicted_pages,
               sizeof(ctx->qsa_evicted_pages));
        ctx->agent_rt.slot_shadow[prev_id]          = ctx->shadow;
        ctx->agent_rt.slot_gdn_l2_dirty[prev_id]    = ctx->gdn_s_l2_dirty;
        ctx->agent_rt.slot_gdn_dma_written[prev_id] = ctx->gdn_s_dma_written;
        ctx->agent_rt.slot_gdn_f16_packed[prev_id]  = ctx->gdn_s_f16_packed;
        ctx->agent_rt.slot_gdn_f16_banned[prev_id]  = ctx->gdn_s_f16_banned;
        if (ctx->agent_rt.active_slot != NULL) {
            q4_agent_slot_desc_t *ps = ctx->agent_rt.active_slot;
            if (ps->state == Q4_AGENT_SLOT_ACTIVE) {
                ps->token_pos   = st->seq_len;
                ps->mtp_seq_len = st->mtp_seq_len;
                ps->df_ctx_len  = st->df_ctx_len;
                ps->df_epoch    = st->df_epoch;
                ps->state       = Q4_AGENT_SLOT_HOT_RESIDENT;
                q4_dcache_clean(ps, sizeof(*ps));
            }
        }
    }

    if (prev_id != new_id) {
        if (!ctx->agent_rt.slot_initialized[new_id]) {
            memset(ctx->agent_rt.slot_qsa_idx[new_id], 0, sizeof(ctx->qsa_idx));
            memset(&ctx->agent_rt.slot_shadow[new_id], 0, sizeof(ctx->shadow));
            for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
                ctx->agent_rt.slot_qsa_idx[new_id][s].owns_pooled = 1;
                for (uint32_t r = 0u; r < 4u; r++) {
                    ctx->agent_rt.slot_qsa_idx[new_id][s].ext40_rec_blk[r] = 0xFFFFFFFFu;
                }
                ctx->agent_rt.slot_qsa_evicted[new_id][s] = 0u;
            }
            ctx->agent_rt.slot_gdn_l2_dirty[new_id]    = (1u << Q4_GDN_LAYERS) - 1u;
            ctx->agent_rt.slot_gdn_dma_written[new_id] = 0u;
            ctx->agent_rt.slot_gdn_f16_packed[new_id]  = 0u;
            ctx->agent_rt.slot_gdn_f16_banned[new_id]  = 0u;
            ctx->agent_rt.slot_initialized[new_id]     = 1u;
        }
        memcpy(ctx->qsa_idx, ctx->agent_rt.slot_qsa_idx[new_id], sizeof(ctx->qsa_idx));
        memcpy(ctx->qsa_evicted_pages, ctx->agent_rt.slot_qsa_evicted[new_id],
               sizeof(ctx->qsa_evicted_pages));
        ctx->shadow            = ctx->agent_rt.slot_shadow[new_id];
        ctx->gdn_s_l2_dirty    = ctx->agent_rt.slot_gdn_l2_dirty[new_id];
        ctx->gdn_s_dma_written = ctx->agent_rt.slot_gdn_dma_written[new_id];
        ctx->gdn_s_f16_packed  = ctx->agent_rt.slot_gdn_f16_packed[new_id];
        ctx->gdn_s_f16_banned  = ctx->agent_rt.slot_gdn_f16_banned[new_id];
    }

    if (slot->token_pos == 0u && slot->preempted_at_layer == Q4_AGENT_LAYER_NONE) {
        q4_agent_reset_active_qsa_idx(ctx);
        ctx->shadow.active  = 0;
        ctx->shadow.batch_k = 0u;
    }
    if (prev_id != new_id || (slot->token_pos == 0u && slot->preempted_at_layer == Q4_AGENT_LAYER_NONE)) {
        q4_qsa_fp16_tail_invalidate_all(ctx);
        q4_dfly2_reset_state(ctx);
    }

    uint32_t kbpt = 512u, vbpt = 256u, sbpt = 32u;
    q4_agent_kv_fmt_bpt(slot->kv_format, &kbpt, &vbpt, &sbpt);
    (void)vbpt;
    (void)sbpt;

    st->gdn_s_vaddr      = slot->gdn_s_vaddr;
    st->gdn_state_dtype  = (slot->flags & Q4_AGENT_SLOT_FLAG_GDN_F16) ? 1u : 0u;
    st->gdn_conv_vaddr   = slot->conv_hist_vaddr;
    if (slot->conv_hist_vaddr != 0ULL &&
        slot->conv_hist_bytes >= (Q4_AGENT_GDN_CONV_BYTES + Q4_AGENT_PLE_CONV_BYTES)) {
        st->ple_conv_hist_vaddr = slot->conv_hist_vaddr + (uint64_t)Q4_AGENT_GDN_CONV_BYTES;
    } else {
        st->ple_conv_hist_vaddr = 0ULL;
    }
    st->kv_format        = slot->kv_format;
    st->max_ctx_len      = slot->max_ctx_len;
    const uint64_t k_plane_b = (uint64_t)Q4_QSA_LAYERS * (uint64_t)slot->max_ctx_len * (uint64_t)kbpt;
    st->qsa_k_vaddr      = slot->qsa_kv_vaddr;
    st->qsa_v_vaddr      = (slot->qsa_kv_vaddr != 0ULL) ? (slot->qsa_kv_vaddr + k_plane_b) : 0ULL;
    st->qsa_kv_scale_vaddr = slot->qsa_kv_scale_vaddr;
    st->qsa_k_idx_vaddr  = 0ULL;
    st->qsa_k_idx_pending = 0ULL;
    st->seq_len          = slot->token_pos;
    st->mtp_seq_len      = slot->mtp_seq_len;
    st->df_ctx_len       = slot->df_ctx_len;
    st->pending_verify_k = 0u;

    if ((slot->flags & Q4_AGENT_SLOT_FLAG_HAS_DF2_RING) && slot->df_kv_ring_vaddr != 0ULL) {
        st->df_kv_ring_vaddr = slot->df_kv_ring_vaddr;
        st->df_epoch         = slot->df_epoch ? slot->df_epoch : 1u;
    } else if (prev_id != new_id) {
        st->df_epoch++;
        if (st->df_epoch == 0u) st->df_epoch = 1u;
        slot->df_epoch = st->df_epoch;
    }

    ctx->hc_pend_write       = 0u;
    ctx->tp_l1_ple_done      = 0u;
    ctx->tp_gdn_f16.valid    = 0u;
    ctx->tp_gdn_u8.valid     = 0u;
    ctx->agent_rt.active_slot_id = new_id;
    ctx->agent_rt.active_slot    = slot;
    slot->state = Q4_AGENT_SLOT_ACTIVE;
    if (ctx->agent_rt.preempt_ctrl != NULL) {
        /* Refresh host-written fields on the shared 64B line BEFORE storing active_slot_id
         * so q4_dcache_clean never flushes stale cached p0_interrupt_seq/cancel_slot_mask! */
        q4_dcache_invalidate(ctx->agent_rt.preempt_ctrl, sizeof(*ctx->agent_rt.preempt_ctrl));
        __atomic_store_n(&ctx->agent_rt.preempt_ctrl->active_slot_id, new_id, __ATOMIC_RELEASE);
        q4_dcache_clean(ctx->agent_rt.preempt_ctrl, sizeof(*ctx->agent_rt.preempt_ctrl));
    }
    q4_dcache_clean(slot, sizeof(*slot));
    return Q4_OK;
}

static __attribute__((noinline)) void q4_agent_unbind_slot(q4_engine_ctx_t *ctx) {
    if (!ctx) return;
    const uint32_t prev_id = ctx->agent_rt.active_slot_id;
    if (prev_id < Q4_AGENT_MAX_SLOTS && ctx->agent_rt.slot_qsa_idx) {
        memcpy(ctx->agent_rt.slot_qsa_idx[prev_id], ctx->qsa_idx, sizeof(ctx->qsa_idx));
        memcpy(ctx->agent_rt.slot_qsa_evicted[prev_id], ctx->qsa_evicted_pages,
               sizeof(ctx->qsa_evicted_pages));
        ctx->agent_rt.slot_shadow[prev_id]          = ctx->shadow;
        ctx->agent_rt.slot_gdn_l2_dirty[prev_id]    = ctx->gdn_s_l2_dirty;
        ctx->agent_rt.slot_gdn_dma_written[prev_id] = ctx->gdn_s_dma_written;
        ctx->agent_rt.slot_gdn_f16_packed[prev_id]  = ctx->gdn_s_f16_packed;
        ctx->agent_rt.slot_gdn_f16_banned[prev_id]  = ctx->gdn_s_f16_banned;
        if (ctx->agent_rt.active_slot != NULL &&
            ctx->agent_rt.active_slot->state == Q4_AGENT_SLOT_ACTIVE) {
            ctx->agent_rt.active_slot->state = Q4_AGENT_SLOT_HOT_RESIDENT;
            q4_dcache_clean(ctx->agent_rt.active_slot, sizeof(*ctx->agent_rt.active_slot));
        }
        if (ctx->agent_rt.saved_legacy_valid) {
            memcpy(ctx->qsa_idx, ctx->agent_rt.saved_legacy_idx, sizeof(ctx->qsa_idx));
            ctx->shadow = ctx->agent_rt.saved_legacy_shadow;
            memset(&ctx->agent_rt.saved_legacy_shadow, 0, sizeof(ctx->shadow));
            ctx->agent_rt.saved_legacy_valid = 0u;
        } else {
            memset(&ctx->shadow, 0, sizeof(ctx->shadow));
        }
    }
    ctx->agent_rt.active_slot_id = Q4_AGENT_SLOT_NONE;
    ctx->agent_rt.active_slot    = NULL;
    q4_dfly2_reset_state(ctx);
    if (ctx->agent_rt.preempt_ctrl != NULL) {
        q4_dcache_invalidate(ctx->agent_rt.preempt_ctrl, sizeof(*ctx->agent_rt.preempt_ctrl));
        __atomic_store_n(&ctx->agent_rt.preempt_ctrl->active_slot_id,
                         Q4_AGENT_SLOT_NONE, __ATOMIC_RELEASE);
        q4_dcache_clean(ctx->agent_rt.preempt_ctrl, sizeof(*ctx->agent_rt.preempt_ctrl));
    }
}

static q4_agent_slot_desc_t *q4_agent_resolve_slot_ptr(
    q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, int *out_is_unbind) {
    if (out_is_unbind) *out_is_unbind = 0;
    if (!ctx || !cmd) return NULL;
    if (cmd->arg[1] == 0xFFFFFFFFFFFFFFFFULL) {
        ctx->agent_rt.preempt_ctrl = NULL;
    } else if (cmd->arg[1] != 0ULL) {
        ctx->agent_rt.preempt_ctrl = (q4_preempt_ctrl_t *)(uintptr_t)cmd->arg[1];
    }
    if (cmd->aux_vaddr == 0ULL && cmd->arg[0] == (uint64_t)Q4_AGENT_SLOT_NONE) {
        if (out_is_unbind) *out_is_unbind = 1;
        return NULL;
    }
    if (cmd->aux_vaddr != 0ULL) {
        q4_agent_slot_desc_t *p0 = (q4_agent_slot_desc_t *)(uintptr_t)cmd->aux_vaddr;
        if ((cmd->arg[2] & 1ULL) != 0ULL) {
            if (cmd->arg[0] >= Q4_AGENT_MAX_SLOTS) return NULL;
            ctx->agent_rt.slot_table = p0;
            return &p0[(uint32_t)cmd->arg[0]];
        }
        /* Single-descriptor mode (arg[2] bit 0 == 0): NEVER index p0[want] out-of-bounds! */
        if (p0->slot_id >= Q4_AGENT_MAX_SLOTS) return NULL;
        if (cmd->arg[0] < Q4_AGENT_MAX_SLOTS && p0->slot_id != (uint32_t)cmd->arg[0]) {
            /* Q4_OP_AGENT_RESUME_LAYER Form B allows callers to pass &slot_tbl[id]
             * with zero-initialized cmd->arg[0] == 0. */
            if (!(cmd->opcode == Q4_OP_AGENT_RESUME_LAYER && cmd->arg[0] == 0ULL)) {
                return NULL;
            }
        }
        return p0;
    }
    if (ctx->agent_rt.slot_table != NULL && cmd->arg[0] < Q4_AGENT_MAX_SLOTS) {
        return &ctx->agent_rt.slot_table[(uint32_t)cmd->arg[0]];
    }
    return ctx->agent_rt.active_slot;
}

static __attribute__((noinline)) int q4_agent_check_preempt_single(
    q4_engine_ctx_t *ctx, uint32_t l, float *R, uint32_t K,
    uint32_t step_flags, q4_cpl_t *cpl) {
    q4_preempt_ctrl_t    *ctrl = ctx->agent_rt.preempt_ctrl;
    q4_agent_slot_desc_t *slot = ctx->agent_rt.active_slot;
    if (!ctrl || !slot || slot->slot_id >= Q4_AGENT_MAX_SLOTS) return Q4_OK;

    /* ALWAYS invalidate shared 64B WB cache line FIRST before reading host-written signals.
     * On Hexagon (#ifdef __hexagon__), DO NOT dirty ctrl->dsp_current_layer on non-preempted
     * polls so dirty line eviction/writeback never overwrites concurrent host p0_interrupt_seq
     * or cancel_slot_mask on the same 64B cache line! */
    q4_dcache_invalidate(ctrl, sizeof(*ctrl));
    ctx->agent_rt.last_layer = l;

    const uint32_t iseq  = __atomic_load_n(&ctrl->p0_interrupt_seq, __ATOMIC_ACQUIRE);
    const uint32_t aseq  = __atomic_load_n(&ctrl->yield_ack_seq,    __ATOMIC_RELAXED);
    const uint32_t cmask = __atomic_load_n(&ctrl->cancel_slot_mask, __ATOMIC_ACQUIRE);
    const uint32_t cut_l = __atomic_load_n(&ctrl->preempt_after_layer, __ATOMIC_RELAXED);
    const uint32_t sbit  = 1u << slot->slot_id;
    const int is_cancel  = ((cmask & sbit) != 0u) ? 1 : 0;
    const int is_yield   = (iseq != aseq && (cut_l == Q4_AGENT_LAYER_NONE || l >= cut_l)) ? 1 : 0;
    if (!is_cancel && !is_yield) {
#ifndef __hexagon__
        __atomic_store_n(&ctrl->dsp_current_layer, l, __ATOMIC_RELEASE);
#endif
        return Q4_OK;
    }

    const uint64_t y0 = q4_read_pcycles();
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    q4_vtcm_preload_drain(ctx);

    if (is_cancel) {
        ctx->hc_pend_write       = 0u;
        slot->state              = Q4_AGENT_SLOT_CANCELLED;
        slot->preempted_at_layer = l;
        slot->pending_k_tokens   = 0u;
    } else {
        if (slot->r_mid_vaddr == 0ULL) return Q4_ERR_INVALID_ARG;
        if (ctx->hc_pend_write) {
            q4_hc_write_ctx(ctx, R, ctx->buf_out, ctx->hc_pend_inj, K, use_ref);
            ctx->hc_pend_write = 0u;
        }
        const size_t r_bytes = (size_t)K * 8192u * sizeof(float);
        memcpy((void *)(uintptr_t)slot->r_mid_vaddr, R, r_bytes);
        q4_dcache_clean((const void *)(uintptr_t)slot->r_mid_vaddr, r_bytes);
        slot->preempted_at_layer = l;
        slot->pending_k_tokens   = K;
        slot->state              = Q4_AGENT_SLOT_PREEMPTED;
        slot->flags             |= Q4_AGENT_SLOT_FLAG_DIRTY_Q4PC;
    }

    __atomic_store_n(&ctrl->dsp_current_layer,  l,                  __ATOMIC_RELEASE);
    __atomic_store_n(&ctrl->preempted_slot_id,  slot->slot_id,      __ATOMIC_RELEASE);
    __atomic_store_n(&ctrl->preempted_at_layer, l,                  __ATOMIC_RELEASE);
    __atomic_store_n(&ctrl->active_slot_id,     Q4_AGENT_SLOT_NONE, __ATOMIC_RELEASE);
    ctrl->total_preemptions++;
    ctrl->dsp_yield_pcycles = q4_read_pcycles() - y0;
    if (iseq != aseq) {
        __atomic_store_n(&ctrl->yield_ack_seq, iseq, __ATOMIC_RELEASE);
    }
    q4_dcache_clean(slot, sizeof(*slot));
    q4_dcache_clean(ctrl, sizeof(*ctrl));
    if (cpl) {
        cpl->out_val[0] = (uint64_t)slot->slot_id;
        cpl->out_val[1] = (uint64_t)l;
        cpl->out_val[2] = (uint64_t)K;
        cpl->out_val[3] = (uint64_t)(is_cancel ? Q4_AGENT_SLOT_CANCELLED : Q4_AGENT_SLOT_PREEMPTED);
    }
    return Q4_AGENT_STATUS_PREEMPTED;
}

int q4_engine_agent_slot_bind(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd || !ctx->state) return Q4_ERR_NOT_INIT;
    int is_unbind = 0;
    q4_agent_slot_desc_t *slot = q4_agent_resolve_slot_ptr(ctx, cmd, &is_unbind);
    if (is_unbind) {
        q4_agent_unbind_slot(ctx);
        if (cpl) {
            cpl->out_val[0] = (uint64_t)Q4_AGENT_SLOT_NONE;
            cpl->out_val[1] = 0ULL;
        }
        return Q4_OK;
    }
    if (!slot) return Q4_ERR_INVALID_ARG;
    int rc = q4_agent_bind_slot_desc(ctx, slot);
    if (rc == Q4_OK && cpl) {
        cpl->out_val[0] = (uint64_t)slot->slot_id;
        cpl->out_val[1] = (uint64_t)slot->token_pos;
        cpl->out_val[2] = (uint64_t)slot->preempted_at_layer;
        cpl->out_val[3] = (uint64_t)slot->state;
    }
    return rc;
}

static __attribute__((noinline)) int q4_agent_ensure_mb_scratch(
    q4_engine_ctx_t *ctx, uint32_t k_tot) {
    if (ctx->agent_rt.mb_scratch && ctx->agent_rt.mb_scratch_cap_k >= k_tot) {
        return Q4_OK;
    }
    const uint32_t cap = (k_tot < 8u) ? 8u : k_tot;
    const size_t total_f = (size_t)cap * (8192u + 4160u + 4096u);
    float *nb = (float *)q4_alloc_aligned(128u, total_f * sizeof(float));
    if (!nb) return Q4_ERR_INTERNAL;
    free(ctx->agent_rt.mb_scratch);
    ctx->agent_rt.mb_scratch       = nb;
    ctx->agent_rt.mb_scratch_cap_k = cap;
    return Q4_OK;
}

static __attribute__((noinline)) int q4_agent_check_preempt_mb(
    q4_engine_ctx_t *ctx, q4_preempt_ctrl_t *ctrl,
    q4_agent_slot_desc_t **slots, const uint32_t *off_b, const uint32_t *k_b,
    uint32_t B, uint32_t l, float *R, uint32_t K_tot,
    uint32_t step_flags, q4_cpl_t *cpl) {
    if (!ctrl || B == 0u) return Q4_OK;
    q4_dcache_invalidate(ctrl, sizeof(*ctrl));
    ctx->agent_rt.last_layer = l;

    const uint32_t iseq  = __atomic_load_n(&ctrl->p0_interrupt_seq, __ATOMIC_ACQUIRE);
    const uint32_t aseq  = __atomic_load_n(&ctrl->yield_ack_seq,    __ATOMIC_RELAXED);
    const uint32_t cmask = __atomic_load_n(&ctrl->cancel_slot_mask, __ATOMIC_ACQUIRE);
    const uint32_t cut_l = __atomic_load_n(&ctrl->preempt_after_layer, __ATOMIC_RELAXED);

    uint32_t active_mask = 0u;
    for (uint32_t b = 0u; b < B; b++) active_mask |= (1u << slots[b]->slot_id);
    const int any_cancel = ((cmask & active_mask) != 0u) ? 1 : 0;
    const int is_yield   = (iseq != aseq && (cut_l == Q4_AGENT_LAYER_NONE || l >= cut_l)) ? 1 : 0;
    if (!any_cancel && !is_yield) {
#ifndef __hexagon__
        __atomic_store_n(&ctrl->dsp_current_layer, l, __ATOMIC_RELEASE);
#endif
        return Q4_OK;
    }

    const uint64_t y0 = q4_read_pcycles();
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    q4_vtcm_preload_drain(ctx);
    if (ctx->hc_pend_write) {
        q4_hc_write_ctx(ctx, R, ctx->buf_out, ctx->hc_pend_inj, K_tot, use_ref);
        ctx->hc_pend_write = 0u;
    }

    for (uint32_t b = 0u; b < B; b++) {
        q4_agent_slot_desc_t *sb = slots[b];
        if ((cmask & (1u << sb->slot_id)) != 0u) {
            sb->state              = Q4_AGENT_SLOT_CANCELLED;
            sb->preempted_at_layer = l;
            sb->pending_k_tokens   = 0u;
        } else {
            if (sb->r_mid_vaddr == 0ULL) return Q4_ERR_INVALID_ARG;
            const size_t rb = (size_t)k_b[b] * 8192u * sizeof(float);
            memcpy((void *)(uintptr_t)sb->r_mid_vaddr,
                   R + (size_t)off_b[b] * 8192u, rb);
            q4_dcache_clean((const void *)(uintptr_t)sb->r_mid_vaddr, rb);
            sb->preempted_at_layer = l;
            sb->pending_k_tokens   = k_b[b];
            sb->state              = Q4_AGENT_SLOT_PREEMPTED;
            sb->flags             |= Q4_AGENT_SLOT_FLAG_DIRTY_Q4PC;
        }
        q4_dcache_clean(sb, sizeof(*sb));
    }

    __atomic_store_n(&ctrl->dsp_current_layer,  l,                  __ATOMIC_RELEASE);
    __atomic_store_n(&ctrl->preempted_slot_id,  slots[0]->slot_id,  __ATOMIC_RELEASE);
    __atomic_store_n(&ctrl->preempted_at_layer, l,                  __ATOMIC_RELEASE);
    __atomic_store_n(&ctrl->active_slot_id,     Q4_AGENT_SLOT_NONE, __ATOMIC_RELEASE);
    ctrl->total_preemptions++;
    ctrl->dsp_yield_pcycles = q4_read_pcycles() - y0;
    if (iseq != aseq) {
        __atomic_store_n(&ctrl->yield_ack_seq, iseq, __ATOMIC_RELEASE);
    }
    q4_dcache_clean(ctrl, sizeof(*ctrl));
    if (cpl) {
        cpl->out_val[0] = (uint64_t)slots[0]->slot_id;
        cpl->out_val[1] = (uint64_t)l;
        cpl->out_val[2] = (uint64_t)K_tot;
        cpl->out_val[3] = (uint64_t)(any_cancel ? Q4_AGENT_SLOT_CANCELLED : Q4_AGENT_SLOT_PREEMPTED);
    }
    return Q4_AGENT_STATUS_PREEMPTED;
}

static __attribute__((noinline)) int q4_agent_mb_run_layer(
    q4_engine_ctx_t *ctx, uint32_t l, float *R, uint32_t K_tot,
    uint32_t B, q4_agent_slot_desc_t **slots, const q4_microbatch_entry_t *entries,
    const uint32_t *off_b, const uint32_t *k_b, const uint32_t *pos_b,
    float *dense_qkv, float *dense_aux, float *o_gated,
    uint64_t qmask, uint32_t step_flags, uint32_t arg7,
    uint32_t loop_end, int allow_preempt, q4_prof_t *prof) {
    if (l >= Q4_TRUNK_LAYERS) return Q4_ERR_INVALID_ARG;
    const int use_ref  = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const int is_qsa_l = q4_layer_is_qsa(qmask, l) ? 1 : 0;
    float *inj_buf     = ctx->hc_inj_buf;

    /* 1. Layer-1 Engram PLE (strictly isolated per slot's ple_conv_hist_vaddr!) */
    if (l == Q4_PLE_LAYER_ID) {
        for (uint32_t b = 0u; b < B; b++) {
            if (entries[b].ple_emb_va == 0ULL) continue;
            if (ctx->hc_pend_write) {
                q4_hc_write_ctx(ctx, R, ctx->buf_out, ctx->hc_pend_inj, K_tot, use_ref);
                ctx->hc_pend_write = 0u;
            }
            int brc = q4_agent_bind_slot_desc(ctx, slots[b]);
            if (brc != Q4_OK) return brc;
            float *ple_ptr   = (float *)(uintptr_t)entries[b].ple_emb_va;
            float *ple_alloc = NULL;
            if ((arg7 & 2ULL) != 0ULL) {
                ple_alloc = (float *)malloc((size_t)k_b[b] * Q4_HIDDEN_SIZE * sizeof(float));
                if (!ple_alloc) return Q4_ERR_INTERNAL;
                const uint16_t *src = (const uint16_t *)(uintptr_t)entries[b].ple_emb_va;
                for (size_t i = 0u; i < (size_t)k_b[b] * Q4_HIDDEN_SIZE; i++) {
                    ple_alloc[i] = q4_bf16_to_f32_bits(src[i]);
                }
                ple_ptr = ple_alloc;
            }
            q4_vtcm_preload_drain(ctx);
            const int nomut_b = (entries[b].entry_flags & Q4_MB_ENTRY_FLAG_NON_MUTATING) ? 1 : 0;
            uint32_t fb = step_flags;
            if (nomut_b) {
                int src = q4_ensure_shadow(ctx, k_b[b]);
                if (src != Q4_OK) { free(ple_alloc); return src; }
                ctx->shadow.active    = 1;
                ctx->shadow.batch_k   = k_b[b];
                ctx->shadow.pos_start = pos_b[b];
                ctx->shadow.is_tree   = 0u;
                fb |= Q4_STEP_FLAG_VERIFY_NOMUT;
            } else {
                ctx->shadow.active = 0;
                fb &= ~Q4_STEP_FLAG_VERIFY_NOMUT;
            }
            q4_ple_layer1_forward(ctx, R + (size_t)off_b[b] * 8192u, k_b[b], ple_ptr, fb, prof);
            free(ple_alloc);
        }
    }

    /* 2. SHARED 1x mHC_attn read across ALL K_tot tokens -> x_attn = ctx->buf_mixed [K_tot, 2048] */
    const float *prev_bo_attn  = ctx->hc_pend_write ? ctx->buf_out     : NULL;
    const float *prev_inj_attn = ctx->hc_pend_write ? ctx->hc_pend_inj : NULL;
    ctx->hc_pend_write = 0u;

    uint64_t hc0 = q4_read_pcycles();
    q4_hc_write_read_fused_ex(ctx, R, K_tot, prev_bo_attn, prev_inj_attn,
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_NORM],
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_DOWN_INJECT],
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_DOWN],
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_INJECT],
                              &ctx->layer_t[l][Q4_TID_HC_ATTN_UP],
                              NULL, 0u,
                              step_flags, ctx->buf_mixed, inj_buf);
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

    /* 3. Token Mixer: SHARED 1x Dense Input Projections -> ISOLATED per-slot Causal Core -> SHARED 1x Output Projection */
    int rc = Q4_OK;
    if (!is_qsa_l) {
        const q4_tensor_view_t *w_qkvz = &ctx->layer_t[l][Q4_TID_ATTN_QKV_GATE];
        const q4_tensor_view_t *w_qkv  = &ctx->layer_t[l][Q4_TID_GDN_QKV];
        const q4_tensor_view_t *w_gate = &ctx->layer_t[l][Q4_TID_GDN_GATE];
        const q4_tensor_view_t *w_ba   = &ctx->layer_t[l][Q4_TID_SSM_BETA_ALPHA];
        const q4_tensor_view_t *w_beta = &ctx->layer_t[l][Q4_TID_SSM_BETA];
        const q4_tensor_view_t *w_alp  = &ctx->layer_t[l][Q4_TID_SSM_ALPHA];
        const q4_tensor_view_t *w_out  = &ctx->layer_t[l][Q4_TID_SSM_OUT];
        if (!w_out->data) return Q4_ERR_NOT_INIT;

        uint64_t p0 = q4_read_pcycles();
        if (w_qkv->data && w_gate->data) {
            q4_linear_pair_shared_x(ctx, w_qkv, 8192u, dense_qkv, 8192u,
                                    w_gate, 4096u, dense_aux, 4160u,
                                    ctx->buf_mixed, K_tot, step_flags);
        } else if (w_qkvz->data) {
            q4_linear_f32(ctx, w_qkvz, ctx->buf_mixed, K_tot, 0u, 12288u,
                          step_flags, ctx->buf_qkvz, 12288u);
            for (uint32_t t = 0u; t < K_tot; t++) {
                const float *src = ctx->buf_qkvz + (size_t)t * 12288u;
                memcpy(dense_qkv + (size_t)t * 8192u, src,         8192u * sizeof(float));
                memcpy(dense_aux + (size_t)t * 4160u, src + 8192u, 4096u * sizeof(float));
            }
        } else {
            return Q4_ERR_NOT_INIT;
        }
        if (w_beta->data && w_alp->data) {
            q4_linear_f32(ctx, w_beta, ctx->buf_mixed, K_tot, 0u, 32u,
                          step_flags, dense_aux + 4096u, 4160u);
            q4_linear_f32(ctx, w_alp,  ctx->buf_mixed, K_tot, 0u, 32u,
                          step_flags, dense_aux + 4128u, 4160u);
        } else if (w_ba->data) {
            q4_linear_f32(ctx, w_ba, ctx->buf_mixed, K_tot, 0u, 64u,
                          step_flags, dense_aux + 4096u, 4160u);
        } else {
            return Q4_ERR_NOT_INIT;
        }
        if (prof) prof->gdn_proj_pcycles += q4_read_pcycles() - p0;

        for (uint32_t b = 0u; b < B; b++) {
            rc = q4_agent_bind_slot_desc(ctx, slots[b]);
            if (rc != Q4_OK) return rc;
            const int nomut_b = (entries[b].entry_flags & Q4_MB_ENTRY_FLAG_NON_MUTATING) ? 1 : 0;
            uint32_t fb = step_flags;
            if (nomut_b) {
                rc = q4_ensure_shadow(ctx, k_b[b]);
                if (rc != Q4_OK) return rc;
                ctx->shadow.active    = 1;
                ctx->shadow.batch_k   = k_b[b];
                ctx->shadow.pos_start = pos_b[b];
                ctx->shadow.is_tree   = 0u;
                fb |= Q4_STEP_FLAG_VERIFY_NOMUT;
            } else {
                ctx->shadow.active = 0;
                fb &= ~Q4_STEP_FLAG_VERIFY_NOMUT;
            }
            rc = q4_deltanet_layer_causal_batched(
                ctx, l,
                dense_qkv + (size_t)off_b[b] * 8192u,
                dense_aux + (size_t)off_b[b] * 4160u,
                k_b[b], fb,
                o_gated + (size_t)off_b[b] * 4096u, prof);
            if (rc != Q4_OK) return rc;
        }

        p0 = q4_read_pcycles();
        q4_linear_f32(ctx, w_out, o_gated, K_tot, 0u, Q4_HIDDEN_SIZE,
                      step_flags, ctx->buf_out, Q4_HIDDEN_SIZE);
        if (prof) prof->gdn_proj_pcycles += q4_read_pcycles() - p0;
    } else {
        const q4_tensor_view_t *w_q   = &ctx->layer_t[l][Q4_TID_ATTN_Q];
        const q4_tensor_view_t *w_k   = &ctx->layer_t[l][Q4_TID_ATTN_K];
        const q4_tensor_view_t *w_v   = &ctx->layer_t[l][Q4_TID_ATTN_V];
        const q4_tensor_view_t *w_o   = &ctx->layer_t[l][Q4_TID_ATTN_OUTPUT];
        const q4_tensor_view_t *w_iq  = &ctx->layer_t[l][Q4_TID_INDEXER_Q_PROJ];
        const q4_tensor_view_t *w_ik  = &ctx->layer_t[l][Q4_TID_INDEXER_K_PROJ];
        const q4_tensor_view_t *w_iqn = &ctx->layer_t[l][Q4_TID_INDEXER_Q_NORM];
        const q4_tensor_view_t *w_ikn = &ctx->layer_t[l][Q4_TID_INDEXER_K_NORM];
        if (!w_q->data || !w_k->data || !w_v->data || !w_o->data) return Q4_ERR_NOT_INIT;

        uint64_t p0 = q4_read_pcycles();
        q4_linear_f32(ctx, w_q, ctx->buf_mixed, K_tot, 0u, 8192u,
                      step_flags, dense_qkv, 8192u);
        q4_linear_f32(ctx, w_k, ctx->buf_mixed, K_tot, 0u, 512u,
                      step_flags, dense_aux + 0u, 1664u);
        q4_linear_f32(ctx, w_v, ctx->buf_mixed, K_tot, 0u, 512u,
                      step_flags, dense_aux + 512u, 1664u);
        if (w_iq->data && w_iqn->data && w_ik->data && w_ikn->data) {
            q4_linear_f32(ctx, w_iq, ctx->buf_mixed, K_tot, 0u, 512u,
                          step_flags, dense_aux + 1024u, 1664u);
        }
        if (w_ik->data && w_ikn->data) {
            q4_linear_f32(ctx, w_ik, ctx->buf_mixed, K_tot, 0u, Q4_QSA_IDX_DIM,
                          step_flags, dense_aux + 1536u, 1664u);
        }
        if (prof) prof->qsa_proj_pcycles += q4_read_pcycles() - p0;

        for (uint32_t b = 0u; b < B; b++) {
            rc = q4_agent_bind_slot_desc(ctx, slots[b]);
            if (rc != Q4_OK) return rc;
            const int nomut_b = (entries[b].entry_flags & Q4_MB_ENTRY_FLAG_NON_MUTATING) ? 1 : 0;
            uint32_t fb = step_flags;
            if (nomut_b) {
                rc = q4_ensure_shadow(ctx, k_b[b]);
                if (rc != Q4_OK) return rc;
                ctx->shadow.active    = 1;
                ctx->shadow.batch_k   = k_b[b];
                ctx->shadow.pos_start = pos_b[b];
                ctx->shadow.is_tree   = 0u;
                fb |= Q4_STEP_FLAG_VERIFY_NOMUT;
            } else {
                ctx->shadow.active = 0;
                fb &= ~Q4_STEP_FLAG_VERIFY_NOMUT;
            }
            rc = q4_qsa_layer_causal_batched(
                ctx, l,
                dense_qkv + (size_t)off_b[b] * 8192u,
                dense_aux + (size_t)off_b[b] * 1664u,
                k_b[b], pos_b[b], NULL, fb,
                o_gated + (size_t)off_b[b] * 4096u, prof);
            if (rc != Q4_OK) return rc;
        }

        p0 = q4_read_pcycles();
        q4_linear_f32(ctx, w_o, o_gated, K_tot, 0u, Q4_HIDDEN_SIZE,
                      step_flags, ctx->buf_out, Q4_HIDDEN_SIZE);
        if (prof) prof->qsa_proj_pcycles += q4_read_pcycles() - p0;
    }

    /* 4. SHARED 1x mHC_attn write + mHC_ffn read across ALL K_tot tokens */
    hc0 = q4_read_pcycles();
    const q4_tensor_view_t *w_router_l = &ctx->layer_t[l][Q4_TID_FFN_GATE_INP];
    q4_hc_write_read_fused_ex(ctx, R, K_tot, ctx->buf_out, inj_buf,
                              &ctx->layer_t[l][Q4_TID_HC_FFN_NORM],
                              &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN_INJECT],
                              &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN],
                              &ctx->layer_t[l][Q4_TID_HC_FFN_INJECT],
                              &ctx->layer_t[l][Q4_TID_HC_FFN_UP],
                              w_router_l, w_router_l->n_rows,
                              step_flags, ctx->buf_mixed, inj_buf);
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

    /* 5. SHARED 1x Routed + Shared MoE across ALL K_tot tokens (1x expert weight reads!) */
    rc = q4_moe_layer_forward(ctx, l, ctx->buf_mixed, K_tot, step_flags, ctx->buf_out, prof);
    if (rc != Q4_OK) return rc;

    /* 6. SHARED 1x mHC_ffn write (defer iff !allow_preempt && interior layer) */
    hc0 = q4_read_pcycles();
    const int can_defer = (!use_ref && !allow_preempt && (l + 1u < loop_end) &&
                           (l + 1u != Q4_PLE_LAYER_ID) && K_tot <= Q4_MAX_BATCH_K) ? 1 : 0;
    if (can_defer) {
        memcpy(ctx->hc_pend_inj, inj_buf, (size_t)K_tot * Q4_HC_STREAMS * sizeof(float));
        ctx->hc_pend_write = 1u;
    } else {
        q4_hc_write_ctx(ctx, R, ctx->buf_out, inj_buf, K_tot, use_ref);
    }
    if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;
    return Q4_OK;
}

static __attribute__((noinline)) int q4_agent_mb_run_lm_head(
    q4_engine_ctx_t *ctx, const q4_microbatch_req_t *req,
    const uint32_t *off_b, const uint32_t *k_b,
    const float *x_all, uint32_t step_flags, q4_cpl_t *cpl, q4_prof_t *prof) {
    const uint32_t B = req->batch_b;
    const int want_all = (step_flags & Q4_STEP_FLAG_ALL_LOGITS) ? 1 : 0;
    uint8_t  emit_entry[Q4_MAX_BATCH_K];
    uint8_t  emit_local_row[Q4_MAX_BATCH_K];
    uint32_t n_emit = 0u;
    int any_logits_va = 0;

    for (uint32_t b = 0u; b < B; b++) {
        const q4_microbatch_entry_t *e = &req->entries[b];
        if (!((req->req_flags & Q4_MB_REQ_FLAG_RUN_LM_HEAD) ||
              (e->entry_flags & Q4_MB_ENTRY_FLAG_EMIT_LOGITS))) {
            continue;
        }
        if (e->logits_out_va != 0ULL) any_logits_va = 1;
        const uint32_t r0 = want_all ? 0u : (k_b[b] - 1u);
        for (uint32_t r = r0; r < k_b[b]; r++) {
            if (n_emit >= ctx->max_batch_k || n_emit >= Q4_MAX_BATCH_K) {
                return Q4_ERR_INVALID_ARG;
            }
            memcpy(ctx->buf_out + (size_t)n_emit * Q4_HIDDEN_SIZE,
                   x_all + (size_t)(off_b[b] + r) * Q4_HIDDEN_SIZE,
                   Q4_HIDDEN_SIZE * sizeof(float));
            emit_entry[n_emit]     = (uint8_t)b;
            emit_local_row[n_emit] = (uint8_t)(want_all ? r : 0u);
            n_emit++;
        }
    }
    if (n_emit == 0u) return Q4_OK;

    const q4_tensor_view_t *W = &ctx->global_t[Q4_TID_OUTPUT_LM_HEAD];
    if (!W->data) return Q4_ERR_NOT_INIT;
    const uint32_t V = W->n_rows;
    if (V == 0u) return Q4_ERR_NOT_INIT;

    uint32_t am_toks[Q4_MAX_BATCH_K];
    float    am_vals[Q4_MAX_BATCH_K];
    memset(am_toks, 0, sizeof(am_toks));
    for (uint32_t i = 0u; i < n_emit; i++) am_vals[i] = -FLT_MAX;

    if (!any_logits_va) {
        int rc = q4_engine_lm_head_ex2(ctx, ctx->buf_out, n_emit, step_flags,
                                       NULL, am_toks, am_vals, NULL, NULL, prof, 0);
        if (rc != Q4_OK) return rc;
    } else if (B == 1u && req->entries[0].logits_out_va != 0ULL) {
        float *lout = (float *)(uintptr_t)req->entries[0].logits_out_va;
        int rc = q4_engine_lm_head_ex2(ctx, ctx->buf_out, n_emit, step_flags,
                                       lout, am_toks, am_vals, NULL, NULL, prof, 0);
        if (rc != Q4_OK) return rc;
        q4_dcache_clean(lout, (size_t)n_emit * V * sizeof(float));
    } else {
        /* Multi-slot 0-malloc 1x-weight-read vocab tile scatter into per-entry logits_out_va! */
        uint64_t l0 = q4_read_pcycles();
        const uint32_t max_tile_v = (uint32_t)(((size_t)ctx->max_batch_k * 8192u) / (size_t)n_emit);
        uint32_t tile_v = (max_tile_v > 2048u) ? 2048u : max_tile_v;
        tile_v &= ~31u;
        if (tile_v < 32u) tile_v = 32u;
        float *tbuf = ctx->buf_tmp_b;
        for (uint32_t v0 = 0u; v0 < V; v0 += tile_v) {
            const uint32_t vr = ((V - v0) > tile_v) ? tile_v : (V - v0);
            q4_linear_f32(ctx, W, ctx->buf_out, n_emit, v0, vr, step_flags, tbuf, vr);
            for (uint32_t r = 0u; r < n_emit; r++) {
                const float *src = tbuf + (size_t)r * vr;
                const uint32_t eb = emit_entry[r];
                const uint32_t lr = emit_local_row[r];
                if (req->entries[eb].logits_out_va != 0ULL) {
                    float *dst = (float *)(uintptr_t)req->entries[eb].logits_out_va
                               + (size_t)lr * V + v0;
                    memcpy(dst, src, (size_t)vr * sizeof(float));
                }
                for (uint32_t j = 0u; j < vr; j++) {
                    if (src[j] > am_vals[r]) {
                        am_vals[r] = src[j];
                        am_toks[r] = v0 + j;
                    }
                }
            }
        }
        for (uint32_t b = 0u; b < B; b++) {
            const q4_microbatch_entry_t *e = &req->entries[b];
            if (e->logits_out_va != 0ULL &&
                ((req->req_flags & Q4_MB_REQ_FLAG_RUN_LM_HEAD) ||
                 (e->entry_flags & Q4_MB_ENTRY_FLAG_EMIT_LOGITS))) {
                const uint32_t nr_b = want_all ? k_b[b] : 1u;
                q4_dcache_clean((const void *)(uintptr_t)e->logits_out_va,
                                (size_t)nr_b * V * sizeof(float));
            }
        }
        if (prof) prof->lm_head_pcycles += q4_read_pcycles() - l0;
    }

    if (cpl) {
        cpl->n_out = n_emit;
        const uint32_t n_in = (n_emit < 8u) ? n_emit : 8u;
        cpl->flags |= Q4_CPL_FLAG_GREEDY_INLINE;
        for (uint32_t r = 0u; r < n_in; r++) {
            cpl->greedy_toks[r]     = am_toks[r];
            cpl->greedy_top1_f16[r] = q4_f32_to_f16_bits(am_vals[r]);
        }
        for (uint32_t r = 0u; r < 4u && r < n_emit; r++) {
            cpl->out_val[r] = (uint64_t)am_toks[r];
        }
    }
    return Q4_OK;
}

int q4_engine_agent_microbatch(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd || !ctx->state) return Q4_ERR_NOT_INIT;
    if (cmd->aux_vaddr == 0ULL) return Q4_ERR_INVALID_ARG;

    const q4_microbatch_req_t *req = (const q4_microbatch_req_t *)(uintptr_t)cmd->aux_vaddr;
    if (req->magic != Q4_AGENT_POOL_MAGIC ||
        req->abi_version != Q4_AGENT_POOL_ABI_VERSION ||
        req->batch_b == 0u || req->batch_b > Q4_AGENT_MAX_MICROBATCH ||
        req->slot_table_va == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t B        = req->batch_b;
    const uint32_t n_layers = ctx->rm_hdr ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    if (n_layers == 0u || n_layers > Q4_TRUNK_LAYERS) return Q4_ERR_INVALID_ARG;
    q4_agent_slot_desc_t *slot_tbl = (q4_agent_slot_desc_t *)(uintptr_t)req->slot_table_va;
    q4_preempt_ctrl_t    *ctrl     = req->preempt_ctrl_va
                                   ? (q4_preempt_ctrl_t *)(uintptr_t)req->preempt_ctrl_va
                                   : ctx->agent_rt.preempt_ctrl;
    ctx->agent_rt.slot_table = slot_tbl;
    if (ctrl != NULL) ctx->agent_rt.preempt_ctrl = ctrl;

    q4_agent_slot_desc_t *slots[Q4_AGENT_MAX_MICROBATCH];
    uint32_t off_b[Q4_AGENT_MAX_MICROBATCH];
    uint32_t k_b[Q4_AGENT_MAX_MICROBATCH];
    uint32_t pos_b[Q4_AGENT_MAX_MICROBATCH];
    const uint32_t max_k_cap = (ctx->max_batch_k < Q4_AGENT_MAX_PREFILL_KTOT)
                             ? ctx->max_batch_k : Q4_AGENT_MAX_PREFILL_KTOT;
    uint32_t seen_mask = 0u;
    uint32_t K_tot     = 0u;
    for (uint32_t b = 0u; b < B; b++) {
        const uint32_t sid = req->entries[b].slot_id;
        const uint32_t kb  = req->entries[b].k_tokens;
        if (sid >= Q4_AGENT_MAX_SLOTS || kb == 0u ||
            kb > max_k_cap || kb > max_k_cap - K_tot) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((seen_mask & (1u << sid)) != 0u) return Q4_ERR_INVALID_ARG;
        seen_mask |= (1u << sid);
        slots[b]   = &slot_tbl[sid];
        if (slots[b]->slot_id != sid) return Q4_ERR_INVALID_ARG;
        off_b[b]   = K_tot;
        k_b[b]     = kb;
        pos_b[b]   = slots[b]->token_pos;
        K_tot     += kb;
    }
    if ((req->total_k != 0u && req->total_k != K_tot) ||
        K_tot == 0u || K_tot > max_k_cap) {
        return Q4_ERR_INVALID_ARG;
    }

    uint32_t start_l  = req->start_layer;
    uint32_t end_incl = (req->end_layer < n_layers) ? req->end_layer : (n_layers - 1u);
    uint32_t loop_end = (start_l == n_layers) ? n_layers : (end_incl + 1u);
    if (start_l > n_layers || start_l > loop_end || loop_end > n_layers) {
        return Q4_ERR_INVALID_ARG;
    }
    const int is_final_slice = (loop_end == n_layers) ? 1 : 0;

    int rc = q4_agent_ensure_mb_scratch(ctx, K_tot);
    if (rc != Q4_OK) return rc;

    q4_tp_flush_pending(ctx, (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0, NULL);
    q4_vtcm_preload_drain(ctx);

    float *R         = ctx->buf_R;
    float *dense_qkv = ctx->agent_rt.mb_scratch;
    float *dense_aux = dense_qkv + (size_t)ctx->agent_rt.mb_scratch_cap_k * 8192u;
    float *o_gated   = dense_aux + (size_t)ctx->agent_rt.mb_scratch_cap_k * 4160u;
    q4_prof_t *prof  = cpl ? &cpl->prof : NULL;

    /* 1. Initialize 4-stream residual R[K_tot, 8192] per entry (fresh embeddings OR mid-layer resume) */
    for (uint32_t b = 0u; b < B; b++) {
        const q4_microbatch_entry_t *e = &req->entries[b];
        float *rb_dst = R + (size_t)off_b[b] * 8192u;
        if ((e->entry_flags & Q4_MB_ENTRY_FLAG_RESUME_MID_LAYER) || start_l > 0u) {
            if (slots[b]->r_mid_vaddr == 0ULL) return Q4_ERR_INVALID_ARG;
            memcpy(rb_dst, (const void *)(uintptr_t)slots[b]->r_mid_vaddr,
                   (size_t)k_b[b] * 8192u * sizeof(float));
        } else {
            q4_cmd_t ecmd;
            memset(&ecmd, 0, sizeof(ecmd));
            ecmd.flags         = (cmd->flags & (Q4_STEP_FLAG_EMBD_OVERRIDE | Q4_STEP_FLAG_REF_C_KERNELS)) |
                                 (e->embd_in_va ? Q4_STEP_FLAG_HAS_EMBD_IN : 0u);
            ecmd.tokens_vaddr  = e->token_ids_va;
            ecmd.embd_in_vaddr = e->embd_in_va;
            ecmd.arg[7]        = cmd->arg[7];
            float *emb_b = ctx->buf_mixed;
            rc = q4_load_token_embd_f32(ctx, &ecmd, k_b[b], emb_b);
            if (rc != Q4_OK) return rc;
            for (uint32_t t = 0u; t < k_b[b]; t++) {
                const float *et = emb_b + (size_t)t * Q4_HIDDEN_SIZE;
                float *rt = rb_dst + (size_t)t * 8192u;
                for (uint32_t c = 0u; c < Q4_HC_STREAMS; c++) {
                    memcpy(rt + (size_t)c * Q4_HIDDEN_SIZE, et, Q4_HIDDEN_SIZE * sizeof(float));
                }
            }
        }
    }

    const uint8_t  prev_moe_k   = ctx->moe_top_k_override;
    const uint8_t  prev_moe_cal = ctx->moe_norm_cal;
    const uint8_t  prev_moe_kt  = ctx->moe_k_train_override;
    const uint8_t  prev_gpu_pct = ctx->moe_prefill_gpu_pct;
    const uint32_t prev_accel   = ctx->moe_accel_mask;
    ctx->moe_top_k_override     = cmd->moe_top_k;
    ctx->moe_norm_cal           = cmd->moe_norm_cal;
    ctx->moe_k_train_override   = cmd->moe_k_train;
    ctx->moe_prefill_gpu_pct    = 0u;
    ctx->moe_accel_mask         = cmd->accel_mask;
    ctx->hmx_pcycles_acc        = 0ULL;
    ctx->hc_pend_write          = 0u;
    ctx->tree.active            = 0u;

    const uint64_t qmask        = ctx->rm_hdr ? ctx->rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
    const int allow_preempt     = ((req->req_flags & Q4_MB_REQ_FLAG_ALLOW_PREEMPT) != 0u &&
                                   ctrl != NULL) ? 1 : 0;

    /* 2. Execute shared-weight trunk layers [start_l .. loop_end) with per-slot state isolation */
    for (uint32_t l = start_l; l < loop_end; l++) {
        rc = q4_agent_mb_run_layer(ctx, l, R, K_tot, B, slots, req->entries,
                                   off_b, k_b, pos_b, dense_qkv, dense_aux, o_gated,
                                   qmask, cmd->flags, (uint32_t)cmd->arg[7],
                                   loop_end, allow_preempt, prof);
        if (rc != Q4_OK) goto mb_exit;

        if (allow_preempt) {
            int prc = q4_agent_check_preempt_mb(ctx, ctrl, slots, off_b, k_b,
                                                B, l, R, K_tot, cmd->flags, cpl);
            if (prc != Q4_OK) {
                rc = prc;
                goto mb_exit;
            }
        }
    }

    if (ctx->hc_pend_write) {
        q4_hc_write_ctx(ctx, R, ctx->buf_out, ctx->hc_pend_inj, K_tot,
                        (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0);
        ctx->hc_pend_write = 0u;
    }

    if (!is_final_slice) {
        for (uint32_t b = 0u; b < B; b++) {
            if (slots[b]->r_mid_vaddr != 0ULL) {
                const size_t rb = (size_t)k_b[b] * 8192u * sizeof(float);
                memcpy((void *)(uintptr_t)slots[b]->r_mid_vaddr,
                       R + (size_t)off_b[b] * 8192u, rb);
                q4_dcache_clean((const void *)(uintptr_t)slots[b]->r_mid_vaddr, rb);
            }
            slots[b]->preempted_at_layer = (loop_end > 0u) ? (loop_end - 1u) : Q4_AGENT_LAYER_NONE;
            slots[b]->pending_k_tokens   = k_b[b];
            q4_dcache_clean(slots[b], sizeof(*slots[b]));
        }
        goto mb_exit;
    }

    /* 3. Commit slot sequence counters */
    for (uint32_t b = 0u; b < B; b++) {
        const int nomut_b = (req->entries[b].entry_flags & Q4_MB_ENTRY_FLAG_NON_MUTATING) ? 1 : 0;
        if (!nomut_b) {
            slots[b]->token_pos = pos_b[b] + k_b[b];
        }
        slots[b]->preempted_at_layer = Q4_AGENT_LAYER_NONE;
        slots[b]->pending_k_tokens   = 0u;
        slots[b]->state              = (b + 1u == B) ? Q4_AGENT_SLOT_ACTIVE : Q4_AGENT_SLOT_HOT_RESIDENT;
        slots[b]->flags             |= Q4_AGENT_SLOT_FLAG_DIRTY_Q4PC;
        q4_dcache_clean(slots[b], sizeof(*slots[b]));
    }
    ctx->state->seq_len = slots[B - 1u]->token_pos;

    /* 4. SHARED 1x final output_hc collapse across ALL K_tot tokens -> ctx->buf_mixed */
    {
        uint64_t lhc0 = q4_read_pcycles();
        q4_hc_read_ex(ctx, R, K_tot,
                      &ctx->global_t[Q4_TID_OUTPUT_HC_NORM],
                      NULL,
                      &ctx->global_t[Q4_TID_OUTPUT_HC_DOWN],
                      NULL,
                      &ctx->global_t[Q4_TID_OUTPUT_HC_UP],
                      NULL, 0u,
                      cmd->flags, ctx->buf_mixed, NULL);
        if (prof) prof->lm_head_pcycles += q4_read_pcycles() - lhc0;
    }

    if (cmd->hidden_out_vaddr != 0ULL) {
        memcpy((void *)(uintptr_t)cmd->hidden_out_vaddr, ctx->buf_mixed,
               (size_t)K_tot * Q4_HIDDEN_SIZE * sizeof(float));
        q4_dcache_clean((const void *)(uintptr_t)cmd->hidden_out_vaddr,
                        (size_t)K_tot * Q4_HIDDEN_SIZE * sizeof(float));
    }

    /* 5. SHARED 1x lm_head across all emitting entries */
    if (!(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD)) {
        rc = q4_agent_mb_run_lm_head(ctx, req, off_b, k_b, ctx->buf_mixed, cmd->flags, cpl, prof);
    }

mb_exit:
    ctx->hc_pend_write        = 0u;
    ctx->tree.active          = 0u;
    q4_vtcm_preload_drain(ctx);
    ctx->moe_top_k_override   = prev_moe_k;
    ctx->moe_norm_cal         = prev_moe_cal;
    ctx->moe_k_train_override = prev_moe_kt;
    ctx->moe_prefill_gpu_pct  = prev_gpu_pct;
    ctx->moe_accel_mask       = prev_accel;
    if (prof) { prof->hmx_pcycles += ctx->hmx_pcycles_acc; ctx->hmx_pcycles_acc = 0ULL; }
    return rc;
}

int q4_engine_agent_resume_layer(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd || !ctx->state) return Q4_ERR_NOT_INIT;

    /* Form A: aux_vaddr points to a q4_microbatch_req_t (magic == Q4_AGENT_POOL_MAGIC) */
    if (cmd->aux_vaddr != 0ULL) {
        uint32_t magic = 0u;
        memcpy(&magic, (const void *)(uintptr_t)cmd->aux_vaddr, sizeof(magic));
        if (magic == Q4_AGENT_POOL_MAGIC) {
            return q4_engine_agent_microbatch(ctx, cmd, cpl);
        }
    }

    /* Form B: direct single-slot resume of a PREEMPTED q4_agent_slot_desc_t */
    int is_unbind = 0;
    q4_agent_slot_desc_t *slot = q4_agent_resolve_slot_ptr(ctx, cmd, &is_unbind);
    if (!slot || is_unbind) return Q4_ERR_INVALID_ARG;
    const uint32_t n_layers = ctx->rm_hdr ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    if (slot->state != Q4_AGENT_SLOT_PREEMPTED ||
        slot->preempted_at_layer >= n_layers ||
        slot->r_mid_vaddr == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t resume_k   = (cmd->batch_k > 0u) ? cmd->batch_k : slot->pending_k_tokens;
    const uint32_t resume_l   = slot->preempted_at_layer + 1u;
    const uint32_t resume_pos = (cmd->pos_start > 0u || slot->token_pos == 0u)
                              ? cmd->pos_start : slot->token_pos;
    if (resume_k == 0u || resume_k > ctx->max_batch_k) return Q4_ERR_INVALID_ARG;

    int rc = q4_agent_bind_slot_desc(ctx, slot);
    if (rc != Q4_OK) return rc;
    q4_dcache_invalidate((const void *)(uintptr_t)slot->r_mid_vaddr,
                         (size_t)resume_k * 8192u * sizeof(float));

    q4_cmd_t rcmd = *cmd;
    rcmd.opcode        = Q4_OP_FORWARD_TRUNK;
    rcmd.batch_k       = resume_k;
    rcmd.pos_start     = resume_pos;
    rcmd.start_layer   = (uint16_t)resume_l;
    rcmd.end_layer     = (cmd->end_layer > 0u) ? cmd->end_layer : (uint16_t)n_layers;
    rcmd.flags        |= Q4_STEP_FLAG_LAYER_RANGE | Q4_STEP_FLAG_RESIDUAL_IN;
    rcmd.embd_in_vaddr = slot->r_mid_vaddr;

    rc = q4_engine_forward_trunk(ctx, &rcmd, cpl);
    if (rc == Q4_OK) {
        slot->preempted_at_layer = Q4_AGENT_LAYER_NONE;
        slot->pending_k_tokens   = 0u;
        slot->token_pos          = ctx->state->seq_len;
        q4_dcache_clean(slot, sizeof(*slot));
    }
    return rc;
}
