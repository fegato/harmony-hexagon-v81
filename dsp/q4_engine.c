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

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#ifdef __hexagon__
#include <HAP_perf.h>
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

        if (fn) fn(arg, wid, nw);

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
    if (nw <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    pthread_mutex_lock(&g_host_pool.mu);
    g_host_pool.fn       = fn;
    g_host_pool.arg      = arg;
    g_host_pool.done_cnt = 0u;
    g_host_pool.epoch++;
    pthread_cond_broadcast(&g_host_pool.cv_go);
    pthread_mutex_unlock(&g_host_pool.mu);

    fn(arg, 0u, nw);

    pthread_mutex_lock(&g_host_pool.mu);
    while (g_host_pool.done_cnt < nw - 1u) {
        pthread_cond_wait(&g_host_pool.cv_done, &g_host_pool.mu);
    }
    pthread_mutex_unlock(&g_host_pool.mu);
}

uint32_t q4_session_n_workers(const q4_dsp_session_t *sess) {
    (void)sess;
    pthread_once(&g_host_pool_once, q4_host_pool_init_once);
    return g_host_pool.n_workers;
}
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *sess) {
    (void)sess;
    return Q4_DEFAULT_WATCHDOG_PCYCLES;
}
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *sess) { (void)sess; return NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *sess)  { (void)sess; return NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *sess)         { (void)sess; return Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *sess)       { (void)sess; }
int  q4_session_abort_requested(const q4_dsp_session_t *sess) { (void)sess; return 0; }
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

typedef struct {
    const uint16_t *wh;
    const float    *hn;
    float          *inj_out;
    float           ish;
    uint32_t        batch_k;
} q4_hc_inj_job_t;

static void q4_hc_inj_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hc_inj_job_t *j = (const q4_hc_inj_job_t *)arg;
    const uint32_t total = j->batch_k * Q4_HC_STREAMS;
    for (uint32_t idx = wid; idx < total; idx += nw) {
        uint32_t t = idx / Q4_HC_STREAMS;
        uint32_t c = idx % Q4_HC_STREAMS;
        j->inj_out[idx] = q4_hvx_dot_f16_f32_v81(
            j->wh + (size_t)c * 8192u, j->hn + (size_t)t * 8192u, 8192u) * j->ish;
    }
}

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
typedef struct {
    const uint8_t *w_up_vtcm; /* [256 tiles of 32x256 Q8_G64] in 0-latency VTCM */
    const int8_t  *xq;
    const float   *xd;
    const float   *hn;
    float         *u;
    float         *mixed_out;
    float          inv_sh;
    uint32_t       batch_k;
} q4_hc_up_mix_job_t;

/* Arm 6: Fused w_up [8192x256 Q8_G64] + hc_mix4 in ONE dispatch!
 * Each worker computes matching 32-dim tiles across all 4 streams (c=0..3) directly into
 * L1-hot u_buf and immediately folds sigmoid(u)*hn into mixed_out (0 extra barrier!). */
static void q4_hc_up_mix_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hc_up_mix_job_t *j = (const q4_hc_up_mix_job_t *)arg;
    const size_t tbytes = 32u * 256u + 32u * 4u * 2u; /* 8,448 B */
    const uint32_t tpw = (64u + nw - 1u) / nw;
    const uint32_t ti0 = wid * tpw;
    if (ti0 >= 64u) return;
    const uint32_t ti1 = (ti0 + tpw < 64u) ? (ti0 + tpw) : 64u;
    for (uint32_t t = 0u; t < j->batch_k; t++) {
        const int8_t *xqt = j->xq + (size_t)t * 256u;
        const float  *xdt = j->xd + (size_t)t * 4u;
        const float  *ht  = j->hn + (size_t)t * 8192u;
        float        *ut  = j->u  + (size_t)t * 8192u;
        float        *mt  = j->mixed_out + (size_t)t * 2048u;
        for (uint32_t ti = ti0; ti < ti1; ti++) {
            const uint32_t d0 = ti << 5;
            for (uint32_t c = 0u; c < 4u; c++) {
                const uint8_t *tile = j->w_up_vtcm + (size_t)(c * 64u + ti) * tbytes;
                q4_hvx_gemv_t32_q8_k256_32rows_v81(
                    (const int8_t *)tile, (const uint16_t *)(tile + 32u * 256u),
                    xqt, xdt, j->inv_sh, ut + (size_t)c * 2048u + d0);
            }
            q4_hvx_hc_mix4_f32_v81(mt + d0, ht + d0, ut + d0,
                                   2048u * (uint32_t)sizeof(float), 32u);
        }
    }
}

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
#endif

static inline int q4_is_norm_plus_one(const q4_engine_ctx_t *ctx, const q4_tensor_view_t *tv) {
    if (tv && (tv->flags & Q4_TFLAG_NORM_PLUS_ONE)) return 1;
    if (ctx && ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE)) return 1;
    return 0;
}

void q4_hc_read(q4_engine_ctx_t *ctx, const float *R, uint32_t batch_k,
                const q4_tensor_view_t *w_norm,
                const q4_tensor_view_t *w_down_inj,
                const q4_tensor_view_t *w_down,
                const q4_tensor_view_t *w_inj,
                const q4_tensor_view_t *w_up,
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
    /* Arm 6: Whole-tensor overlapped srcbypass=1 VTCM uDMA for hc_read (each matrix 2,112 KiB
     * fits 100% WHOLE inside 2,176 KiB expert_buf[0/1]!). Overlaps w_down DMA with norm+inj+FWHT+Q8,
     * overlaps w_up DMA with w_down VTCM compute+silu+FWHT+Q8, and fuses w_up+hc_mix4! */
    if (!use_ref && !ctx->dma_busy_moe && batch_k < 16u &&
        batch_k <= ctx->act_q8_cap_k && ctx->act_q8_buf &&
        w_down && w_down->data && w_up && w_up->data &&
        w_down->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_up->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_down->k_cols == 8192u && w_up->k_cols == 256u &&
        w_down->scale_exp_bias >= 0 && w_up->scale_exp_bias >= 0 &&
        ((uintptr_t)w_down->data & 127u) == 0u && ((uintptr_t)w_up->data & 127u) == 0u &&
        ((uintptr_t)hn & 127u) == 0u && ((uintptr_t)ctx->buf_hc_u & 127u) == 0u &&
        ((uintptr_t)mixed_out & 127u) == 0u) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        const size_t down_b = ((Q4_HC_LOWRANK + 31u) >> 5) * q4_tile32_bytes(w_down->qtype, 8192u);
        const size_t up_b   = ((8192u + 31u) >> 5) * q4_tile32_bytes(w_up->qtype, 256u);
        if (vtcm && dma && dma->udma_enabled &&
            vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1] &&
            down_b > 0u && down_b <= (size_t)vtcm->moe.expert_buf_bytes &&
            up_b   > 0u && up_b   <= (size_t)vtcm->moe.expert_buf_bytes &&
            q4_dma_copy_async_1d(dma, 0u, vtcm->moe.expert_buf[0],
                                 w_down->data, (uint32_t)down_b, 1) == Q4_OK) {
            /* Arm 8 (reverts #207 per #228 live CCC: hc 248.1->298.1ms): keep transient hn & u
             * in L1D/L2-cached ctx->buf_hn/buf_hc_u (32 KiB @ K=1 fits in cache & avoids
             * uncacheable VTCM scalar stalls + uDMA port contention on y_moe!). */
            float *hn_use = hn;
            float *u_use  = ctx->buf_hc_u;
            /* Step 1 (overlapped with w_down 2.16 MB uDMA!): grouped RMSNorm + w_inj + FWHT + Q8 */
            if (q4_session_n_workers(ctx->sess) > 1u) {
                q4_hc_norm_job_t nj = { hn_use, R, wn, batch_k, eps, p1, 0 };
                q4_pool_dispatch(ctx->sess, q4_hc_norm_worker, &nj);
            } else {
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_grouped_rms_norm_f32(hn_use + (size_t)t * 8192u, R + (size_t)t * 8192u,
                                            wn, Q4_HC_STREAMS, Q4_HIDDEN_SIZE, eps, p1, 0);
                }
            }
            free(wn_tmp);
            if (inj_out && w_inj && w_inj->data) {
                if (w_inj->qtype == Q4_QT_F16 && w_inj->fwht_block_size == 0u &&
                    ((uintptr_t)w_inj->data & 127u) == 0u) {
                    const uint16_t *wh = (const uint16_t *)w_inj->data;
                    const float ish = q4_hc_exp2_neg(w_inj->scale_exp_bias);
                    if (q4_session_n_workers(ctx->sess) >= 4u) {
                        q4_hc_inj_job_t ij = { wh, hn_use, inj_out, ish, batch_k };
                        q4_pool_dispatch(ctx->sess, q4_hc_inj_worker, &ij);
                    } else {
                        for (uint32_t t = 0u; t < batch_k; t++) {
                            const float *ht = hn_use + (size_t)t * 8192u;
                            float *io = inj_out + (size_t)t * Q4_HC_STREAMS;
                            for (uint32_t c = 0u; c < Q4_HC_STREAMS; c++) {
                                io[c] = q4_hvx_dot_f16_f32_v81(wh + (size_t)c * 8192u, ht, 8192u) * ish;
                            }
                        }
                    }
                } else {
                    q4_linear_f32(ctx, w_inj, hn_use, batch_k, 0u, Q4_HC_STREAMS, flags, inj_out, Q4_HC_STREAMS);
                }
            }
            /* Arm 9: Keep xq/xd/xsum in L1D-cached DDR (stage_vtcm=0 -> avoids NG-HW-VTCM-SCALAR!). */
            const int8_t *xq_d = NULL; const float *xd_d = NULL; const int32_t *xs_d = NULL;
            q4_prepare_act_t32_g64(ctx, w_down, hn_use, batch_k, flags, &xq_d, &xd_d, &xs_d, 0);

            /* Step 2: Wait w_down -> immediately kick w_up 2.16 MB uDMA into slot 1! */
            (void)q4_dma_wait_all(dma);
            int up_ok = (q4_dma_copy_async_1d(dma, 1u, vtcm->moe.expert_buf[1],
                                              w_up->data, (uint32_t)up_b, 1) == Q4_OK);

            /* Step 3 (overlapped with w_up uDMA!): compute w_down from VTCM + silu + FWHT + Q8 */
            float *lo = ctx->buf_hc_lo;
            q4_linear_vtcm_t32_prequant(ctx, w_down, vtcm->moe.expert_buf[0], Q4_HC_LOWRANK,
                                        xq_d, xd_d, xs_d, batch_k, flags, lo, Q4_HC_LOWRANK);
            const uint32_t n_lo = batch_k * Q4_HC_LOWRANK;
            if ((n_lo & 31u) == 0u && ((uintptr_t)lo & 127u) == 0u) {
                q4_hvx_vec_scale_f32_v81(lo, 0.25f, n_lo);
                q4_hvx_silu_f32_v81(lo, lo, n_lo);
            } else {
                for (uint32_t i = 0u; i < n_lo; i++) {
                    lo[i] = q4_silu_f32(lo[i] * 0.25f);
                }
            }
            const int8_t *xq_u = NULL; const float *xd_u = NULL; const int32_t *xs_u = NULL;
            q4_prepare_act_t32_g64(ctx, w_up, lo, batch_k, flags, &xq_u, &xd_u, &xs_u, 0);

            /* Step 4: Wait w_up -> fused single-dispatch w_up + hc_mix4 from 0-latency VTCM! */
            const uint8_t *up_ptr = w_up->data;
            if (up_ok) {
                (void)q4_dma_wait_all(dma);
                up_ptr = vtcm->moe.expert_buf[1];
            }
            if (w_up->qtype == Q4_QT_HVX_Q8_G64) {
                q4_hc_up_mix_job_t umj;
                umj.w_up_vtcm = up_ptr;
                umj.xq        = xq_u;
                umj.xd        = xd_u;
                umj.hn        = hn_use;
                umj.u         = u_use;
                umj.mixed_out = mixed_out;
                umj.inv_sh    = q4_hc_exp2_neg(w_up->scale_exp_bias);
                umj.batch_k   = batch_k;
                q4_pool_dispatch(ctx->sess, q4_hc_up_mix_worker, &umj);
            } else {
                q4_linear_vtcm_t32_prequant(ctx, w_up, up_ptr, 8192u,
                                            xq_u, xd_u, xs_u, batch_k, flags, u_use, 8192u);
                q4_hc_mix_job_t mj = { hn_use, u_use, mixed_out, batch_k };
                q4_pool_dispatch(ctx->sess, q4_hc_mix_worker, &mj);
            }
            return;
        }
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
        q4_linear_f32(ctx, w_down, hn, batch_k, 0u, Q4_HC_LOWRANK, flags, lo, Q4_HC_LOWRANK);
        if (inj_out && w_inj && w_inj->data) {
            q4_linear_f32(ctx, w_inj, hn, batch_k, 0u, Q4_HC_STREAMS, flags, inj_out, Q4_HC_STREAMS);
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

    /* Up projection: u[batch_k, 8192] = W_up @ lo */
    float *u = ctx->buf_hc_u;
    q4_linear_f32(ctx, w_up, lo, batch_k, 0u, Q4_HC_STREAMS * Q4_HIDDEN_SIZE,
                  flags, u, Q4_HC_STREAMS * Q4_HIDDEN_SIZE);

    /* mixed[d] = 0.25f * sum_{c=0..3} sigmoid(u[c, d]) * hn[c, d] */
#ifdef __hexagon__
    if (!use_ref &&
        ((uintptr_t)hn & 127u) == 0u &&
        ((uintptr_t)u & 127u) == 0u &&
        ((uintptr_t)mixed_out & 127u) == 0u) {
        q4_hc_mix_job_t mj;
        mj.hn        = hn;
        mj.u         = u;
        mj.mixed_out = mixed_out;
        mj.batch_k   = batch_k;
        q4_pool_dispatch(ctx->sess, q4_hc_mix_worker, &mj);
    } else
#endif
    {
        for (uint32_t t = 0u; t < batch_k; t++) {
            const float *ht = hn + (size_t)t * 8192u;
            const float *ut = u  + (size_t)t * 8192u;
            float *mt = mixed_out + (size_t)t * Q4_HIDDEN_SIZE;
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
            r->kind == Q4_RGN_EXP_SLOT_TABLE || r->kind == Q4_RGN_CHECKPOINT) continue;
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
                d->tensor_id == Q4_TID_LM_HEAD_1BIT || d->tensor_id == Q4_TID_LM_HEAD_RNORM) {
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
            if (!ptr && (d->tensor_id == Q4_TID_LM_HEAD_1BIT || d->tensor_id == Q4_TID_LM_HEAD_RNORM)) {
                ptr = q4_resolve_offset(regions, Q4_RGN_DENSE_TRUNK, ctx->rm_hdr->dense_data_off,
                                        d->file_offset, d->byte_size, 0);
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

    /* Build compact GDN (0..29) and QSA (0..9, MTP=10) slot maps */
    uint64_t qmask = ctx->rm_hdr ? ctx->rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
    int8_t gi = 0, qi = 0;
    for (uint32_t l = 0u; l < Q4_TRUNK_LAYERS; l++) {
        if (q4_layer_is_qsa(qmask, l)) {
            ctx->gdn_slot[l] = -1;
            ctx->qsa_slot[l] = qi++;
        } else {
            ctx->gdn_slot[l] = gi++;
            ctx->qsa_slot[l] = -1;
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

    /* Allocate 128B-aligned reusable scratch buffers ONCE (zero malloc in hot decode loop!). */
    const size_t K = (size_t)max_batch_k;
    ctx->buf_R       = (float *)q4_alloc_aligned(128u, K * 8192u * sizeof(float));
    ctx->buf_hn      = (float *)q4_alloc_aligned(128u, K * 8192u * sizeof(float));
    ctx->buf_hc_lo   = (float *)q4_alloc_aligned(128u, K * 260u  * sizeof(float));
    ctx->buf_hc_u    = (float *)q4_alloc_aligned(128u, K * 8192u * sizeof(float));
    ctx->buf_mixed   = (float *)q4_alloc_aligned(128u, K * 2048u * sizeof(float));
    ctx->buf_out     = (float *)q4_alloc_aligned(128u, K * 2048u * sizeof(float));
    ctx->buf_qkvz    = (float *)q4_alloc_aligned(128u, K * 12288u * sizeof(float));
    ctx->buf_tmp_a   = (float *)q4_alloc_aligned(128u, K * 8192u * sizeof(float));
    ctx->buf_tmp_b   = (float *)q4_alloc_aligned(128u, K * 8192u * sizeof(float));
    ctx->buf_tmp_c   = (float *)q4_alloc_aligned(128u, K * 4096u * sizeof(float));
    ctx->buf_moe_g   = (float *)q4_alloc_aligned(128u, K * 512u  * sizeof(float));
    ctx->buf_moe_u   = (float *)q4_alloc_aligned(128u, K * 512u  * sizeof(float));
    ctx->buf_moe_y   = (float *)q4_alloc_aligned(128u, K * 2048u * sizeof(float));
    ctx->buf_r_mtp   = (float *)q4_alloc_aligned(128u, 8192u * sizeof(float));
    ctx->buf_fwht_cap_elems = K * 8192u;
    ctx->buf_fwht_rot = (float *)q4_alloc_aligned(128u, ctx->buf_fwht_cap_elems * sizeof(float));
    if (!ctx->buf_fwht_rot) ctx->buf_fwht_cap_elems = 0u; /* soft optional pool */
    ctx->buf_gdn_gb   = (float *)q4_alloc_aligned(128u, K * 160u * sizeof(float));
    ctx->buf_moe_grp  = NULL;
    ctx->buf_moe_grp_bytes = 0u;
    ctx->worker_dq   = (float *)q4_alloc_aligned(128u, (size_t)Q4_DSP_MAX_WORKERS * 12288u * sizeof(float));
    const size_t act_k = (K < 8u) ? 8u : K; /* Safe for DFlash2 B=8 & MTP K=4 when max_batch_k<8 */
    ctx->act_q8_buf   = (int8_t *)q4_alloc_aligned(128u, act_k * 12288u);
    ctx->act_d_buf         = (float *)q4_alloc_aligned(128u, act_k * 384u * sizeof(float));
    ctx->act_sum_buf       = (int32_t *)q4_alloc_aligned(128u, act_k * 384u * sizeof(int32_t));
    ctx->gdn_s_l2_dirty    = (1u << Q4_GDN_LAYERS) - 1u;
    ctx->gdn_s_dma_written = 0u;
    ctx->act_q8_cap_k = (ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf) ? (uint32_t)act_k : 0u;
    ctx->df_ring_tags = (uint64_t *)q4_alloc_aligned(128u, Q4_DF_RING_SIZE * sizeof(uint64_t));
    ctx->owns_df_tags = 1;

    if (!ctx->buf_R || !ctx->buf_hn || !ctx->buf_hc_lo || !ctx->buf_hc_u ||
        !ctx->buf_mixed || !ctx->buf_out || !ctx->buf_qkvz ||
        !ctx->buf_tmp_a || !ctx->buf_tmp_b || !ctx->buf_tmp_c ||
        !ctx->buf_moe_g || !ctx->buf_moe_u || !ctx->buf_moe_y ||
        !ctx->buf_r_mtp || !ctx->worker_dq || !ctx->df_ring_tags) {
        q4_engine_destroy(ctx);
        return Q4_ERR_INTERNAL;
    }

    /* Non-mutating verify shadow (sized up to 8 tokens by default, grows on demand if K > 8) */
    ctx->shadow.max_k = 0u;
    ctx->ready = 1;
    return Q4_OK;
}

void q4_engine_destroy(q4_engine_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->buf_R);
    free(ctx->buf_hn);
    free(ctx->buf_hc_lo);
    free(ctx->buf_hc_u);
    free(ctx->buf_mixed);
    free(ctx->buf_out);
    free(ctx->buf_qkvz);
    free(ctx->buf_tmp_a);
    free(ctx->buf_tmp_b);
    free(ctx->buf_tmp_c);
    free(ctx->buf_moe_g);
    free(ctx->buf_moe_u);
    free(ctx->buf_moe_y);
    free(ctx->buf_r_mtp);
    free(ctx->buf_fwht_rot);
    free(ctx->buf_gdn_gb);
    free(ctx->buf_moe_grp);
    free(ctx->worker_dq);
    free(ctx->act_q8_buf);
    free(ctx->act_d_buf);
    free(ctx->act_sum_buf);
    free(ctx->host_exp_scratch[0]);
    free(ctx->host_exp_scratch[1]);
    free(ctx->shadow.gdn_qkv);
    free(ctx->shadow.gdn_kv_norm);
    free(ctx->shadow.gdn_gb);
    free(ctx->shadow.ple_normd);
    free(ctx->shadow.qsa_ki);
    for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
        if (ctx->qsa_idx[s].owns_pooled) free(ctx->qsa_idx[s].ix_pooled);
    }
    if (ctx->owns_df_tags) free(ctx->df_ring_tags);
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
    ctx->shadow.gdn_qkv     = (float *)q4_alloc_aligned(128u, (size_t)Q4_GDN_LAYERS * cap * 8192u * sizeof(float));
    ctx->shadow.gdn_kv_norm = (float *)q4_alloc_aligned(128u, (size_t)Q4_GDN_LAYERS * cap * 6144u * sizeof(float));
    ctx->shadow.gdn_gb      = (float *)q4_alloc_aligned(128u, (size_t)Q4_GDN_LAYERS * cap * 64u   * sizeof(float));
    ctx->shadow.ple_normd   = (float *)q4_alloc_aligned(128u, (size_t)cap * 8192u * sizeof(float));
    ctx->shadow.qsa_ki      = (float *)q4_alloc_aligned(128u, (size_t)Q4_QSA_LAYERS * cap * Q4_QSA_IDX_DIM * sizeof(float));
    if (!ctx->shadow.gdn_qkv || !ctx->shadow.gdn_kv_norm || !ctx->shadow.gdn_gb ||
        !ctx->shadow.ple_normd || !ctx->shadow.qsa_ki) {
        ctx->shadow.max_k = 0u;
        return Q4_ERR_INTERNAL;
    }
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
    ctx->gdn_s_l2_dirty    = (1u << Q4_GDN_LAYERS) - 1u;
    ctx->gdn_s_dma_written = 0u;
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
        memset(ctx->qsa_idx[s].ix_dead, 0, sizeof(ctx->qsa_idx[s].ix_dead));
    }
    if (ctx->df_ring_tags) {
        memset(ctx->df_ring_tags, 0, Q4_DF_RING_SIZE * sizeof(uint64_t));
    }
    ctx->shadow.active  = 0;
    ctx->shadow.batch_k = 0u;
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
    const float eps     = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const int   use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const float inv_sq  = 1.0f / sqrtf((float)Q4_HIDDEN_SIZE);

    float *k_raw = ctx->buf_tmp_a; /* [K, 8192] */
    float *val   = ctx->buf_mixed; /* [K, 2048] */
    float *normd = ctx->buf_tmp_b; /* [K, 8192] */
    float *gated = ctx->buf_qkvz;  /* [K, 8192] (buf_qkvz holds 12288 floats/tok) */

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

    float *qry = ctx->buf_hn; /* [8192] per token tmp */
    float gate_last[4] = {0};
    for (uint32_t t = 0u; t < batch_k; t++) {
        float *kt = k_raw + (size_t)t * 8192u;
        const float *ht = R + (size_t)t * 8192u;
        q4_grouped_rms_norm_f32(kt,  kt, nk, 4u, 2048u, eps, q4_is_norm_plus_one(ctx, w_nkey), use_ref);
        q4_grouped_rms_norm_f32(qry, ht, nq, 4u, 2048u, eps, q4_is_norm_plus_one(ctx, w_nqry), use_ref);

        float g[4];
        for (uint32_t c = 0u; c < 4u; c++) {
            const float *kc = kt  + (size_t)c * 2048u;
            const float *qc = qry + (size_t)c * 2048u;
            float dot = 0.0f;
#ifdef __hexagon__
            if (!use_ref && (((uintptr_t)kc | (uintptr_t)qc) & 127u) == 0u) {
                dot = q4_hvx_dot_f32_f32_v81(kc, qc, 2048u);
            } else
#endif
            for (uint32_t d = 0u; d < 2048u; d++) dot += kc[d] * qc[d];
            float s   = dot * inv_sq;
            float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            g[c] = q4_sigmoid_f32(sgn * mag);
            gate_last[c] = g[c];
        }
        const float *vt = val + (size_t)t * 2048u;
        float *gt = gated + (size_t)t * 8192u;
        for (uint32_t c = 0u; c < 4u; c++) {
            float gc = g[c];
            float *gtc = gt + (size_t)c * 2048u;
            for (uint32_t d = 0u; d < 2048u; d++) gtc[d] = vt[d] * gc;
        }
        q4_grouped_rms_norm_f32(normd + (size_t)t * 8192u, gt, nc, 4u, 2048u, eps,
                                q4_is_norm_plus_one(ctx, w_nconv), use_ref);
    }
    q4_dbg_emit(ctx, 0u, Q4_PLE_LAYER_ID, "layer1_ple_gate", gate_last, sizeof(gate_last));

    /* Depthwise causal dilated Conv1d (kernel=4, dilation=3, taps t-9, t-6, t-3, t) + SiLU */
    float *ple_hist = ctx->state->ple_conv_hist_vaddr
                    ? (float *)(uintptr_t)ctx->state->ple_conv_hist_vaddr : NULL;
    float *conv_last = ctx->buf_hc_u; /* scratch [8192] */
    for (uint32_t t = 0u; t < batch_k; t++) {
        float *rt = R     + (size_t)t * 8192u;
        const float *gt = gated + (size_t)t * 8192u;
        const float *taps[4];
        for (int k = 0; k < 4; k++) {
            int p = (int)t - 9 + 3 * k;
            if (p >= 0) {
                taps[k] = normd + (size_t)p * 8192u;
            } else if (ple_hist) {
                taps[k] = ple_hist + (size_t)(9 + p) * 8192u;
            } else {
                taps[k] = NULL;
            }
        }
#ifdef __hexagon__
        if (!use_ref && kw) {
            q4_hvx_ple_conv4_silu_res_f32_v81(rt, gt, kw, taps,
                                              (t + 1u == batch_k) ? conv_last : NULL, 8192u);
        } else
#endif
        for (uint32_t ch = 0u; ch < 8192u; ch++) {
            float acc = 0.0f;
            if (kw) {
                const float *kc = kw + (size_t)ch * 4u;
                if (taps[0]) acc += kc[0] * taps[0][ch];
                if (taps[1]) acc += kc[1] * taps[1][ch];
                if (taps[2]) acc += kc[2] * taps[2][ch];
                if (taps[3]) acc += kc[3] * taps[3][ch];
            }
            float co = q4_silu_f32(acc);
            if (t + 1u == batch_k) conv_last[ch] = acc; /* pre-SiLU matches tok1_layer1_ple_conv.f32 */
            rt[ch] = rt[ch] + gt[ch] + co;
        }
    }

    q4_dbg_emit(ctx, 0u, Q4_PLE_LAYER_ID, "layer1_ple_conv", conv_last, 8192u * sizeof(float));
    q4_dbg_emit(ctx, Q4_DBG_POST_PLE, Q4_PLE_LAYER_ID, "layer1_ple_out",
                R + (size_t)(batch_k - 1u) * 8192u, 8192u * sizeof(float));

    if (step_flags & Q4_STEP_FLAG_VERIFY_NOMUT) {
        if (ctx->shadow.ple_normd) {
            memcpy(ctx->shadow.ple_normd, normd, (size_t)batch_k * 8192u * sizeof(float));
        }
    } else if (ple_hist) {
        q4_ple_commit_hist(ple_hist, normd, batch_k);
    }

    free(kw_alloc);
    if (prof) prof->ple_pcycles += q4_read_pcycles() - c0;
}

/* =========================================================================
 * LM Head + Top-16 / Argmax Helper
 * ========================================================================= */

static void q4_extract_topk_row(const float *row, uint32_t vocab,
                                uint32_t *argmax_out,
                                uint32_t *top16_ids, float *top16_vals,
                                int use_ref) {
    (void)use_ref;
    float best_v = -FLT_MAX;
    uint32_t best_id = 0u;
    if (!top16_ids || !top16_vals) {
#ifdef __hexagon__
        if (!use_ref) {
            uint32_t n32 = vocab & ~31u;
            if (n32 >= 32u) {
                best_id = q4_hvx_argmax_f32_v81(row, n32);
                best_v  = row[best_id];
                if (isnan(best_v)) { best_v = -FLT_MAX; best_id = 0u; }
            }
            for (uint32_t v = n32; v < vocab; v++) {
                float x = row[v];
                if (x > best_v) { best_v = x; best_id = v; }
            }
        } else
#endif
        for (uint32_t v = 0u; v < vocab; v++) {
            float x = row[v];
            if (x > best_v) { best_v = x; best_id = v; }
        }
        if (argmax_out) *argmax_out = best_id;
        return;
    }
    float vals[16];
    uint32_t ids[16];
    for (uint32_t i = 0u; i < 16u; i++) { vals[i] = -FLT_MAX; ids[i] = 0xFFFFFFFFu; }
    for (uint32_t v = 0u; v < vocab; v++) {
        float x = row[v];
        if (isnan(x)) continue;
        if (x > best_v || (x == best_v && v < best_id)) { best_v = x; best_id = v; }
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

int q4_engine_lm_head(q4_engine_ctx_t *ctx, const float *x_final, uint32_t n_rows,
                      uint32_t flags, float *logits_out, uint32_t *argmax_out,
                      uint32_t *top16_ids_out, float *top16_vals_out, q4_prof_t *prof) {
    if (!ctx || !x_final || n_rows == 0u) return Q4_ERR_INVALID_ARG;
    const q4_tensor_view_t *W = &ctx->global_t[Q4_TID_OUTPUT_LM_HEAD];
    if (!W->data) return Q4_ERR_NOT_INIT;

    uint64_t c0 = q4_read_pcycles();
    const uint32_t V = W->n_rows;
    const q4_tensor_view_t *W1 = &ctx->global_t[Q4_TID_LM_HEAD_1BIT];
    const q4_tensor_view_t *Wr = &ctx->global_t[Q4_TID_LM_HEAD_RNORM];

    if ((flags & Q4_STEP_FLAG_LM_HEAD_SHORTLIST) && W1->data) {
        if (n_rows > 1u && n_rows <= 8u) {
            int rc = q4_lm_head_shortlist_batch_f32(ctx, W, W1, Wr->data ? Wr : NULL,
                                                    x_final, n_rows, flags, Q4_SHORTLIST_TOP_K,
                                                    logits_out, top16_ids_out, top16_vals_out, argmax_out);
            if (rc != Q4_OK) return rc;
            if (prof) prof->lm_head_pcycles += q4_read_pcycles() - c0;
            return Q4_OK;
        }
        for (uint32_t r = 0u; r < n_rows; r++) {
            float *lr = logits_out ? (logits_out + (size_t)r * V) : NULL;
            uint32_t *t16i = top16_ids_out ? (top16_ids_out + (size_t)r * 16u) : NULL;
            float    *t16v = top16_vals_out ? (top16_vals_out + (size_t)r * 16u) : NULL;
            uint32_t *am   = argmax_out ? (argmax_out + r) : NULL;
            int rc = q4_lm_head_shortlist_f32(ctx, W, W1, Wr->data ? Wr : NULL,
                                              x_final + (size_t)r * Q4_HIDDEN_SIZE,
                                              flags, Q4_SHORTLIST_TOP_K, lr, t16i, t16v, am);
            if (rc != Q4_OK) return rc;
        }
        if (prof) prof->lm_head_pcycles += q4_read_pcycles() - c0;
        return Q4_OK;
    }

    float *tmp_logits = NULL;
    float *dst = logits_out;
    if (!dst) {
        tmp_logits = (float *)malloc((size_t)n_rows * V * sizeof(float));
        if (!tmp_logits) return Q4_ERR_INTERNAL;
        dst = tmp_logits;
    }

    q4_linear_f32(ctx, W, x_final, n_rows, 0u, V, flags, dst, V);

    if (argmax_out || (top16_ids_out && top16_vals_out)) {
        const int use_ref = (flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
        for (uint32_t r = 0u; r < n_rows; r++) {
            q4_extract_topk_row(dst + (size_t)r * V, V,
                                argmax_out ? (argmax_out + r) : NULL,
                                top16_ids_out ? (top16_ids_out + (size_t)r * 16u) : NULL,
                                top16_vals_out ? (top16_vals_out + (size_t)r * 16u) : NULL,
                                use_ref);
        }
    }

    free(tmp_logits);
    if (prof) prof->lm_head_pcycles += q4_read_pcycles() - c0;
    return Q4_OK;
}

/* =========================================================================
 * Full 40-Layer Trunk Forward Pass (Q4_OP_FORWARD_TRUNK)
 * ========================================================================= */

int q4_load_token_embd_f32(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd,
                           uint32_t batch_k, float *emb_out) {
    const uint32_t D = Q4_HIDDEN_SIZE;
    const uint32_t emb_mask = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE;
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

int q4_engine_forward_trunk(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd || !ctx->state) return Q4_ERR_NOT_INIT;
    const uint32_t K = cmd->batch_k;
    if (K == 0u || K > ctx->max_batch_k) return Q4_ERR_INVALID_ARG;

    const uint32_t n_layers = ctx->rm_hdr ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    const int is_range = (cmd->flags & Q4_STEP_FLAG_LAYER_RANGE) ? 1 : 0;
    uint32_t start_l = 0u;
    uint32_t end_l   = n_layers;
    if (is_range) {
        start_l = (uint32_t)cmd->start_layer;
        end_l   = (cmd->end_layer == 0u) ? n_layers : (uint32_t)cmd->end_layer;
        /* Canonical half-open [start_layer, end_layer) semantics (#135). */
        if (start_l >= end_l || end_l > n_layers) return Q4_ERR_INVALID_ARG;
    }
    const uint32_t stop_l = (cmd->flags & Q4_STEP_FLAG_STOP_AFTER_LAYER)
                          ? cmd->layer_id : (n_layers - 1u);
    const uint32_t loop_end = (stop_l + 1u < end_l) ? (stop_l + 1u) : end_l;
    const int is_first_slice = (start_l == 0u);
    const int is_final_slice = (end_l == n_layers);

    if (cmd->flags & Q4_STEP_FLAG_VERIFY_NOMUT) {
        if (is_first_slice || !ctx->shadow.active ||
            ctx->shadow.batch_k != K || ctx->shadow.pos_start != cmd->pos_start) {
            int rc_s = q4_ensure_shadow(ctx, K);
            if (rc_s != Q4_OK) return rc_s;
            ctx->shadow.batch_k   = K;
            ctx->shadow.pos_start = cmd->pos_start;
            ctx->shadow.active    = 1;
        }
    } else {
        ctx->shadow.active = 0;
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
    float inj_buf[Q4_MAX_BATCH_K * Q4_HC_STREAMS];

    /* 2. Run trunk layers [start_l .. loop_end). Hold HMX lock once across prefill chunk! */
    int held_hmx = 0;
#ifdef __hexagon__
    if (!(cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        (cmd->flags & Q4_STEP_FLAG_USE_HMX) && K >= 16u) {
        if (q4_session_lock_hmx(ctx->sess) == Q4_OK) held_hmx = 1;
    }
#endif
    for (uint32_t l = start_l; l < loop_end; l++) {
        if (l == Q4_PLE_LAYER_ID && ple_emb_f32) {
            q4_ple_layer1_forward(ctx, R, K, ple_emb_f32, cmd->flags, prof);
        }

        /* Attention Hyper-Connection Read */
        uint64_t hc0 = q4_read_pcycles();
        q4_hc_read(ctx, R, K,
                   &ctx->layer_t[l][Q4_TID_HC_ATTN_NORM],
                   &ctx->layer_t[l][Q4_TID_HC_ATTN_DOWN_INJECT],
                   &ctx->layer_t[l][Q4_TID_HC_ATTN_DOWN],
                   &ctx->layer_t[l][Q4_TID_HC_ATTN_INJECT],
                   &ctx->layer_t[l][Q4_TID_HC_ATTN_UP],
                   cmd->flags, ctx->buf_mixed, inj_buf);
        if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

        q4_dbg_emit(ctx, Q4_DBG_POST_HC_ATTN, l, "hc_attn_mixed",
                    ctx->buf_mixed + (size_t)(K - 1u) * Q4_HIDDEN_SIZE,
                    Q4_HIDDEN_SIZE * sizeof(float));

        /* DFlash2 block-input tap: capture mixed (x_attn) at layer (target_id + 1) */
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

        /* Sequence Mixer: QSA (10 layers) vs Gated DeltaNet (30 layers) */
        if (q4_layer_is_qsa(qmask, l)) {
            rc = q4_qsa_layer_forward(ctx, l, ctx->buf_mixed, K, cmd->pos_start,
                                      pos_3d, cmd->flags, ctx->buf_out, prof);
        } else {
            rc = q4_deltanet_layer_forward(ctx, l, ctx->buf_mixed, K,
                                           cmd->flags, ctx->buf_out, prof);
        }
        if (rc != Q4_OK) { if (held_hmx) q4_session_unlock_hmx(ctx->sess); free(ple_emb_alloc); return rc; }

        /* Attention Hyper-Connection Write */
        const int use_ref_l = (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
        hc0 = q4_read_pcycles();
        q4_hc_write(R, ctx->buf_out, inj_buf, K, use_ref_l);

        /* FFN Hyper-Connection Read */
        q4_hc_read(ctx, R, K,
                   &ctx->layer_t[l][Q4_TID_HC_FFN_NORM],
                   &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN_INJECT],
                   &ctx->layer_t[l][Q4_TID_HC_FFN_DOWN],
                   &ctx->layer_t[l][Q4_TID_HC_FFN_INJECT],
                   &ctx->layer_t[l][Q4_TID_HC_FFN_UP],
                   cmd->flags, ctx->buf_mixed, inj_buf);
        if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

        /* MoE Block (256 routed top-8 + 1 gated shared expert) */
        rc = q4_moe_layer_forward(ctx, l, ctx->buf_mixed, K, cmd->flags, ctx->buf_out, prof);
        if (rc != Q4_OK) { if (held_hmx) q4_session_unlock_hmx(ctx->sess); free(ple_emb_alloc); return rc; }

        /* FFN Hyper-Connection Write */
        hc0 = q4_read_pcycles();
        q4_hc_write(R, ctx->buf_out, inj_buf, K, use_ref_l);
        if (prof) prof->hc_pcycles += q4_read_pcycles() - hc0;

        /* DFlash2 block-output tap (optional fallback mode) */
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
    }

    if (held_hmx) q4_session_unlock_hmx(ctx->sess);
    free(ple_emb_alloc);

    /* Non-final LAYER_RANGE slice: save 4-stream residual if RESIDUAL_OUT set, else keep ctx->buf_R resident. */
    if (!is_final_slice) {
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
        return Q4_OK;
    }

    /* 3. Save post-layer-39 4-stream residual for MTP blk.40 if requested */
    if ((cmd->flags & Q4_STEP_FLAG_SAVE_R_TRUNK) && ctx->state->r_trunk_save_vaddr) {
        memcpy((void *)(uintptr_t)ctx->state->r_trunk_save_vaddr,
               R, (size_t)K * 8192u * sizeof(float));
    }
    q4_dbg_emit(ctx, 0u, Q4_LAYER_GLOBAL, "final_residual",
                R + (size_t)(K - 1u) * 8192u, 8192u * sizeof(float));

    /* 4. Final output_hc collapse (no inject!) -> x_final [K, 2048] */
    uint64_t lhc0 = q4_read_pcycles();
    q4_hc_read(ctx, R, K,
               &ctx->global_t[Q4_TID_OUTPUT_HC_NORM],
               NULL,
               &ctx->global_t[Q4_TID_OUTPUT_HC_DOWN],
               NULL,
               &ctx->global_t[Q4_TID_OUTPUT_HC_UP],
               cmd->flags, ctx->buf_mixed, NULL);
    if (prof) prof->lm_head_pcycles += q4_read_pcycles() - lhc0;

    if (cmd->hidden_out_vaddr) {
        memcpy((void *)(uintptr_t)cmd->hidden_out_vaddr, ctx->buf_mixed,
               (size_t)K * Q4_HIDDEN_SIZE * sizeof(float));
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
        uint32_t *am_ptr = out_toks ? out_toks : ((cmd->flags & Q4_STEP_FLAG_GREEDY_ARGMAX) ? am_stack : NULL);

        rc = q4_engine_lm_head(ctx, x_ptr, out_rows, cmd->flags,
                               logits_out, am_ptr, t16_ids, t16_vals, prof);
        if (rc != Q4_OK) return rc;
        if (cpl && am_ptr) {
            cpl->n_out      = out_rows;
            cpl->out_val[3] = am_ptr[out_rows - 1u];
        }
        if (logits_out) {
            const uint32_t V = ctx->global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
            q4_dbg_emit(ctx, Q4_DBG_FINAL_LOGITS, Q4_LAYER_GLOBAL, "final_logits",
                        logits_out + (size_t)(out_rows - 1u) * V,
                        (size_t)V * sizeof(float));
        }
    }

    return Q4_OK;
}

/* =========================================================================
 * Non-Mutating Verify Commit (Q4_OP_COMMIT_STATE) — 0-byte-diff replay!
 * ========================================================================= */

int q4_engine_commit_state(q4_engine_ctx_t *ctx, uint32_t n_keep) {
    if (!ctx || !ctx->ready || !ctx->state) return Q4_ERR_NOT_INIT;
    if (!ctx->shadow.active || n_keep > ctx->shadow.batch_k) return Q4_ERR_INVALID_ARG;

    if (n_keep > 0u) {
        int rc = q4_deltanet_commit(ctx, n_keep);
        if (rc != Q4_OK) return rc;

        float *ple_hist = ctx->state->ple_conv_hist_vaddr
                        ? (float *)(uintptr_t)ctx->state->ple_conv_hist_vaddr : NULL;
        if (ple_hist && ctx->shadow.ple_normd) {
            q4_ple_commit_hist(ple_hist, ctx->shadow.ple_normd, n_keep);
        }

        rc = q4_qsa_commit(ctx, n_keep);
        if (rc != Q4_OK) return rc;

        ctx->state->seq_len = ctx->shadow.pos_start + n_keep;
    }
    ctx->state->pending_verify_k = 0u;
    ctx->shadow.active = 0;
    return Q4_OK;
}
