/*
 * vision_vit.c - Mode D 27-Layer Q8_0 / Q8_ROW / F16 / BF16 / F32 Vision ViT
 *                Encoder (Q4_OP_VISION_VIT_ENCODE = 24, Q4_RGN_VISION_WEIGHTS = 15).
 *
 * Implements BOTH:
 *   - q4_vision_vit_encode(sess, cmd, cpl):
 *       Hexagon v81 Mode D VTCM Map 5.2B (8,096 + 96 = 8,192 KiB) INT8 Deep-HMX
 *       + 8-thread HVX (LayerNorm, gelu_pytorch_tanh, FP32-O global bidirectional
 *       FlashAttention) + uDMA va64 (desc_type=10) 32-bit / 40-bit .q4v streaming.
 *       Zero scalar VTCM accesses; all stack frames <= 4,096 B; works in minimal
 *       DSP session without Q4_OP_INIT / .q4rm; clean Q4_ERR_HMX_LOCK fallback.
 *   - q4_vision_vit_encode_ref(...):
 *       Exact portable C11 reference compiled into libq4_host_ref.a / .so.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "q4_dsp_internal.h"
#include "q4_vision.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#ifdef __hexagon__
#include <HAP_perf.h>
extern void *memalign(size_t alignment, size_t size);
#endif

static void *vis_alloc_aligned(size_t align, size_t bytes) {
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

static inline uint64_t vis_now_us(void) {
#ifdef __hexagon__
    return HAP_perf_get_time_us();
#else
    return 0ULL;
#endif
}

typedef struct {
    uint64_t lin_us;
    uint64_t attn_us;
    uint64_t pipe_us;
    uint64_t act_us;
    uint64_t lgr_us;
    uint64_t pp_us;
} vis_prof_t;

static inline uint16_t vis_rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline float vis_gelu_tanh_scalar(float x) {
    /* Exact PyTorch gelu_pytorch_tanh: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))) */
    const float c = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(c));
}

static inline float vis_gelu_erf_scalar(float x) {
    /* Exact PyTorch nn.GELU(): 0.5 * x * (1 + erf(x / sqrt(2))) */
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

/* ============================================================================
 * 1. Unified 32-bit / 40-bit Extended-VA .q4v Reader (0 32-bit derefs on ext40)
 * ========================================================================== */
typedef struct {
    uint64_t       base_va;
    const uint8_t *host_ptr;        /* Non-NULL iff host build or 32-bit VA on Hexagon */
    uint64_t       file_bytes;
    q4_dma_ctx_t  *dma;
    uint8_t       *vtcm_stage;      /* VTCM bounce buffer for 40-bit VA small reads */
    uint32_t       vtcm_stage_bytes;
    uint8_t       *ddr_bounce;      /* 128B-aligned DDR bounce buffer (for 0 scalar VTCM) */
    uint32_t       ddr_bounce_bytes;
} q4_vis_src_t;

static int vis_read_bytes(const q4_vis_src_t *src, uint64_t off, void *dst, size_t bytes) {
    if (!src || (!dst && bytes > 0u)) return Q4_ERR_INVALID_ARG;
    if (bytes == 0u) return Q4_OK;
    if (src->file_bytes > 0ULL && (off > src->file_bytes || bytes > src->file_bytes - off)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (src->host_ptr) {
        memcpy(dst, src->host_ptr + (size_t)off, bytes);
        return Q4_OK;
    }
#ifdef __hexagon__
    if (!src->dma || !src->dma->udma_enabled || !src->vtcm_stage || !src->ddr_bounce) {
        return Q4_ERR_DMA_FAULT;
    }
    uint32_t max_chunk = src->vtcm_stage_bytes;
    if (src->ddr_bounce_bytes < max_chunk) max_chunk = src->ddr_bounce_bytes;
    if (max_chunk < 256u) return Q4_ERR_DMA_FAULT;
    max_chunk = (max_chunk - 128u) & ~127u;

    uint8_t *out = (uint8_t *)dst;
    size_t rem = bytes;
    uint64_t cur_off = off;
    while (rem > 0u) {
        uint32_t lead = (uint32_t)(cur_off & 127ULL);
        uint64_t off_a = cur_off - (uint64_t)lead;
        uint32_t chunk = (rem > (size_t)max_chunk) ? max_chunk : (uint32_t)rem;
        uint32_t n_dma = lead + chunk;
        uint32_t n_vecs = (n_dma + 127u) >> 7;
        uint32_t n_pad = n_vecs << 7;
        if (src->file_bytes == 0ULL || off_a + (uint64_t)n_pad <= src->file_bytes) {
            n_dma = n_pad;
        }
        int rc = q4_dma_copy_async_1d_va64(src->dma, 0u, src->vtcm_stage,
                                           src->base_va + off_a, n_dma, 1);
        if (rc != Q4_OK) return Q4_ERR_DMA_FAULT;
        (void)q4_dma_wait_all(src->dma);
        /* Transfer VTCM -> DDR strictly via 128B HVX vmem (ZERO scalar VTCM accesses!) */
        q4_hvx_copy_vecs_v81(src->ddr_bounce, src->vtcm_stage, n_vecs);
        memcpy(out, src->ddr_bounce + lead, chunk);
        out     += chunk;
        cur_off += (uint64_t)chunk;
        rem     -= chunk;
    }
    return Q4_OK;
#else
    return Q4_ERR_INVALID_ARG;
#endif
}

/* ============================================================================
 * 2. Tensor Directory Helpers & Exact Scalar Dequantization
 * ========================================================================== */
static const q4_vis_tensor_desc_t *vis_find_tensor(const q4_vis_tensor_desc_t *dir,
                                                   uint32_t count,
                                                   uint16_t tid, uint16_t layer_id) {
    uint16_t slot = q4_vis_tensor_slot(tid, layer_id);
    if (slot != (uint16_t)Q4_VIS_INVALID_SLOT && (uint32_t)slot < count) {
        if (dir[slot].tid == tid && dir[slot].layer_id == layer_id) {
            return &dir[slot];
        }
    }
    for (uint32_t i = 0u; i < count; i++) {
        if (dir[i].tid == tid && dir[i].layer_id == layer_id) {
            return &dir[i];
        }
    }
    return NULL;
}

static int vis_check_mat2d(const q4_vis_tensor_desc_t *td, uint32_t rows, uint32_t cols,
                           uint64_t file_bytes, uint32_t *out_rs) {
    if (!td || td->ndims != 2u || td->dims[0] != rows || td->dims[1] != cols) return 0;
    if (td->dtype >= Q4_VDT_COUNT) return 0;
    uint32_t min_rs = q4_vis_row_bytes(td->dtype, cols);
    uint32_t rs = td->row_stride_bytes ? td->row_stride_bytes : min_rs;
    if (min_rs == 0u || rs < min_rs) return 0;
    uint64_t need = (uint64_t)rows * (uint64_t)rs;
    if (need > td->byte_size) return 0;
    if (file_bytes > 0ULL && (td->file_offset > file_bytes || td->byte_size > file_bytes - td->file_offset)) {
        return 0;
    }
    if (out_rs) *out_rs = rs;
    return 1;
}

static int vis_unpack_vec_f32(uint32_t dtype, const uint8_t *raw, uint32_t n_elems, float *dst) {
    switch (dtype) {
        case Q4_VDT_F32:
            memcpy(dst, raw, (size_t)n_elems * sizeof(float));
            return Q4_OK;
        case Q4_VDT_F16:
            for (uint32_t i = 0u; i < n_elems; i++) {
                dst[i] = q4_f16_to_f32_bits(vis_rd_u16(raw + (size_t)i * 2u));
            }
            return Q4_OK;
        case Q4_VDT_BF16:
            for (uint32_t i = 0u; i < n_elems; i++) {
                dst[i] = q4_bf16_to_f32_bits(vis_rd_u16(raw + (size_t)i * 2u));
            }
            return Q4_OK;
        case Q4_VDT_Q8_0: {
            uint32_t nb = (n_elems + 31u) >> 5;
            for (uint32_t b = 0u; b < nb; b++) {
                const uint8_t *bp = raw + (size_t)b * 34u;
                float d = q4_f16_to_f32_bits(vis_rd_u16(bp));
                const int8_t *qs = (const int8_t *)(bp + 2u);
                uint32_t base = b << 5;
                uint32_t cnt = (base + 32u <= n_elems) ? 32u : (n_elems - base);
                for (uint32_t j = 0u; j < cnt; j++) {
                    dst[base + j] = d * (float)qs[j];
                }
            }
            return Q4_OK;
        }
        case Q4_VDT_Q8_ROW: {
            float d = 0.0f;
            memcpy(&d, raw, 4u);
            const int8_t *qs = (const int8_t *)(raw + 4u);
            for (uint32_t i = 0u; i < n_elems; i++) {
                dst[i] = d * (float)qs[i];
            }
            return Q4_OK;
        }
        default:
            return Q4_ERR_UNSUPPORTED_QT;
    }
}

static int vis_load_vec1d(const q4_vis_src_t *src, const q4_vis_tensor_desc_t *td,
                          uint32_t n_elems, uint8_t *raw_tmp, size_t raw_cap, float *dst) {
    if (!td || td->ndims != 1u || td->dims[0] != n_elems) return Q4_ERR_INVALID_ARG;
    uint32_t rb = q4_vis_row_bytes(td->dtype, n_elems);
    if (rb == 0u || (uint64_t)rb > td->byte_size || rb > raw_cap) return Q4_ERR_INVALID_ARG;
    int rc = vis_read_bytes(src, td->file_offset, raw_tmp, rb);
    if (rc != Q4_OK) return rc;
    return vis_unpack_vec_f32(td->dtype, raw_tmp, n_elems, dst);
}

/* ============================================================================
 * 3. Portable + HVX LayerNorm, 2D NeoX RoPE, GELU, and Scalar/HVX Linear
 * ========================================================================== */
typedef struct {
    const float *x;
    const float *w;
    const float *b;
    float       *out;
    uint32_t     N;
    uint32_t     D;
    float        eps;
    int          use_ref;
} vis_ln_job_t;

static void vis_ln_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_ln_job_t *j = (const vis_ln_job_t *)arg;
    const uint32_t D = j->D;
#ifdef __hexagon__
    if (!j->use_ref && (D & 31u) == 0u && D >= 32u) {
        const uint32_t n4 = j->N >> 2;
        const uint32_t blk_bytes = 4u * D * (uint32_t)sizeof(float);
        for (uint32_t b = wid; b < n4; b += nw) {
            const uint32_t t = b << 2;
            const uint32_t b_next = b + nw;
            if (b_next < n4) {
                q4_dma_l2fetch_1d(j->x + (size_t)(b_next << 2) * D, blk_bytes);
            }
            q4_hvx_layernorm_f32_4row_v81(j->out + (size_t)t * D,
                                          j->x   + (size_t)t * D,
                                          j->w, j->b, D, j->eps);
        }
        for (uint32_t t = (n4 << 2) + wid; t < j->N; t += nw) {
            q4_hvx_layernorm_f32_v81(j->out + (size_t)t * D,
                                     j->x   + (size_t)t * D,
                                     j->w, j->b, D, j->eps);
        }
        return;
    }
#endif
    for (uint32_t t = wid; t < j->N; t += nw) {
        const float *xr = j->x + (size_t)t * D;
        float *yr = j->out + (size_t)t * D;
        double sum = 0.0;
        for (uint32_t d = 0u; d < D; d++) sum += (double)xr[d];
        double mean = sum / (double)D;
        double vs = 0.0;
        for (uint32_t d = 0u; d < D; d++) {
            double df = (double)xr[d] - mean;
            vs += df * df;
        }
        float inv = 1.0f / sqrtf((float)(vs / (double)D) + j->eps);
        float mf  = (float)mean;
        for (uint32_t d = 0u; d < D; d++) {
            yr[d] = (xr[d] - mf) * inv * j->w[d] + j->b[d];
        }
    }
}

typedef struct {
    float       *qkv;
    const float *rope_c;
    const float *rope_s;
    uint32_t     N;
    uint32_t     N_sp;
    uint32_t     D;
    uint32_t     H;
    uint32_t     HD;
    int          use_ref;
} vis_rope_job_t;

static void vis_rope_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_rope_job_t *j = (const vis_rope_job_t *)arg;
    const uint32_t half = j->HD >> 1;
    const uint32_t D3   = 3u * j->D;
    for (uint32_t t = wid; t < j->N; t += nw) {
        uint32_t ts = t % j->N_sp;
        float *qr = j->qkv + (size_t)t * D3;
        float *kr = qr + j->D;
        const float *cr = j->rope_c + (size_t)ts * half;
        const float *sr = j->rope_s + (size_t)ts * half;
#ifdef __hexagon__
        if (!j->use_ref && j->HD == 72u) {
            q4_hvx_vit_rope_hd72_v81(qr, kr, j->H, cr, sr);
            continue;
        }
#endif
        for (uint32_t hi = 0u; hi < j->H; hi++) {
            float *qh = qr + (size_t)hi * j->HD;
            float *kh = kr + (size_t)hi * j->HD;
            for (uint32_t k = 0u; k < half; k++) {
                float c = cr[k], s = sr[k];
                float q0 = qh[k], q1 = qh[k + half];
                qh[k] = q0 * c - q1 * s;
                qh[k + half] = q1 * c + q0 * s;
                float k0 = kh[k], k1 = kh[k + half];
                kh[k] = k0 * c - k1 * s;
                kh[k + half] = k1 * c + k0 * s;
            }
        }
    }
}

typedef struct {
    const uint8_t *raw_strip;
    float         *w_eff;
    uint32_t       row0;
    uint32_t       n_rows;
    uint32_t       dtype;
    uint32_t       rs_pw;
    uint32_t       row_elems;
    uint32_t       K_patch;
    uint32_t       pt;
    uint32_t       pp;
    int            is_video;
    float         *row_tmp_base;
    uint32_t       row_tmp_stride;
} vis_patch_unpack_job_t;

static void vis_patch_unpack_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_patch_unpack_job_t *j = (const vis_patch_unpack_job_t *)arg;
    float *rtmp = j->row_tmp_base + (size_t)wid * j->row_tmp_stride;
    for (uint32_t i = wid; i < j->n_rows; i += nw) {
        const uint8_t *raw = j->raw_strip + (size_t)i * j->rs_pw;
        float *wd = j->w_eff + (size_t)(j->row0 + i) * j->K_patch;
        if (j->is_video || j->pt == 1u) {
            (void)vis_unpack_vec_f32(j->dtype, raw, j->K_patch, wd);
        } else {
            (void)vis_unpack_vec_f32(j->dtype, raw, j->row_elems, rtmp);
            for (uint32_t c = 0u; c < 3u; c++) {
                const float *t0p = rtmp + (size_t)(c * 2u + 0u) * j->pp;
                const float *t1p = rtmp + (size_t)(c * 2u + 1u) * j->pp;
                float *cd = wd + (size_t)c * j->pp;
                for (uint32_t k = 0u; k < j->pp; k++) cd[k] = t0p[k] + t1p[k];
            }
        }
    }
}

typedef struct {
    const uint8_t  *pe_base;     /* host_ptr + file_off if host_ptr != NULL, else pe_cache */
    const int32_t  *y_slot;      /* NULL if direct host_ptr, else y -> cache strip index */
    size_t          strip_b;
    uint32_t        pe_rs;
    uint32_t        dtype;
    uint32_t        G;
    uint32_t        D;
    uint32_t        N_sp;
    uint32_t        nt;
    const uint32_t *tx_arr;
    const uint32_t *ty_arr;
    double          sfx;
    double          sfy;
    float          *x;
    uint8_t        *ddr_work;
    uint32_t        ddr_work_stride;
} vis_pos_embed_job_t;

static void vis_pos_embed_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_pos_embed_job_t *j = (const vis_pos_embed_job_t *)arg;
    const uint32_t D = j->D;
    const uint32_t D_al = (D + 31u) & ~31u;
    uint8_t *ws = j->ddr_work + (size_t)wid * j->ddr_work_stride;
    float *r00 = (float *)ws;
    float *r01 = r00 + D_al;
    float *r10 = r01 + D_al;
    float *r11 = r10 + D_al;
    for (uint32_t ts = wid; ts < j->N_sp; ts += nw) {
        double fy = (double)j->ty_arr[ts] / j->sfy;
        double fx = (double)j->tx_arr[ts] / j->sfx;
        int y0 = (int)floor(fy); if (y0 < 0) y0 = 0; if (y0 >= (int)j->G) y0 = (int)j->G - 1;
        int x0 = (int)floor(fx); if (x0 < 0) x0 = 0; if (x0 >= (int)j->G) x0 = (int)j->G - 1;
        int y1 = (y0 + 1 < (int)j->G) ? (y0 + 1) : ((int)j->G - 1);
        int x1 = (x0 + 1 < (int)j->G) ? (x0 + 1) : ((int)j->G - 1);
        double dy = fy - (double)y0; if (dy < 0.0) dy = 0.0; if (dy > 1.0) dy = 1.0;
        double dx = fx - (double)x0; if (dx < 0.0) dx = 0.0; if (dx > 1.0) dx = 1.0;
        float w00 = (float)((1.0 - dy) * (1.0 - dx));
        float w01 = (float)((1.0 - dy) * dx);
        float w10 = (float)(dy * (1.0 - dx));
        float w11 = (float)(dy * dx);

        uint32_t s0 = j->y_slot ? (uint32_t)j->y_slot[y0] : (uint32_t)y0;
        uint32_t s1 = j->y_slot ? (uint32_t)j->y_slot[y1] : (uint32_t)y1;
        const uint8_t *ys0 = j->pe_base + (size_t)s0 * j->strip_b;
        const uint8_t *ys1 = j->pe_base + (size_t)s1 * j->strip_b;
        (void)vis_unpack_vec_f32(j->dtype, ys0 + (size_t)(uint32_t)x0 * j->pe_rs, D, r00);
        (void)vis_unpack_vec_f32(j->dtype, ys0 + (size_t)(uint32_t)x1 * j->pe_rs, D, r01);
        (void)vis_unpack_vec_f32(j->dtype, ys1 + (size_t)(uint32_t)x0 * j->pe_rs, D, r10);
        (void)vis_unpack_vec_f32(j->dtype, ys1 + (size_t)(uint32_t)x1 * j->pe_rs, D, r11);
        for (uint32_t ti = 0u; ti < j->nt; ti++) {
            float *xt = j->x + (size_t)(ti * j->N_sp + ts) * D;
            for (uint32_t d = 0u; d < D; d++) {
                xt[d] += w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d];
            }
        }
    }
}

typedef struct {
    const uint32_t *tx_arr;
    const uint32_t *ty_arr;
    const double   *inv_f;
    float          *rope_c;
    float          *rope_s;
    uint32_t        N_sp;
    uint32_t        half;
    uint32_t        quarter;
} vis_rope_precomp_job_t;

static void vis_rope_precomp_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_rope_precomp_job_t *j = (const vis_rope_precomp_job_t *)arg;
    if (nw == 0u || j->quarter == 0u) return;
    for (uint32_t ts = wid; ts < j->N_sp; ts += nw) {
        float *cr = j->rope_c + (size_t)ts * j->half;
        float *sr = j->rope_s + (size_t)ts * j->half;
        for (uint32_t k = 0u; k < j->half; k++) {
            double pos = (k < j->quarter) ? (double)j->ty_arr[ts] : (double)j->tx_arr[ts];
            double ang = pos * j->inv_f[k % j->quarter];
            cr[k] = (float)cos(ang);
            sr[k] = (float)sin(ang);
        }
    }
}

typedef struct {
    float   *buf;
    uint32_t n_elems;
    int      use_tanh;
    int      use_ref;
} vis_gelu_job_t;

static void vis_gelu_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_gelu_job_t *j = (const vis_gelu_job_t *)arg;
    uint32_t chunk = ((j->n_elems + nw - 1u) / nw + 31u) & ~31u;
    uint32_t i0 = wid * chunk;
    if (i0 >= j->n_elems) return;
    uint32_t i1 = i0 + chunk;
    if (i1 > j->n_elems) i1 = j->n_elems;
    uint32_t n = i1 - i0;
    float *p = j->buf + i0;
    if (j->use_tanh) {
#ifdef __hexagon__
        if (!j->use_ref && n >= 32u) {
            uint32_t nv = n & ~31u;
            q4_hvx_gelu_tanh_f32_v81(p, nv);
            for (uint32_t i = nv; i < n; i++) p[i] = vis_gelu_tanh_scalar(p[i]);
            return;
        }
#endif
        for (uint32_t i = 0u; i < n; i++) p[i] = vis_gelu_tanh_scalar(p[i]);
    } else {
        for (uint32_t i = 0u; i < n; i++) p[i] = vis_gelu_erf_scalar(p[i]);
    }
}

#ifdef __hexagon__
typedef struct {
    float       *Y;
    const float *bias;
    uint32_t     M_rows;
    uint32_t     N_out;
    int          add_res;
    int          use_ref;
} vis_bias_init_job_t;

static void vis_bias_init_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_bias_init_job_t *j = (const vis_bias_init_job_t *)arg;
    for (uint32_t m = wid; m < j->M_rows; m += nw) {
        float *ym = j->Y + (size_t)m * j->N_out;
        if (!j->add_res) {
            if (j->bias) memcpy(ym, j->bias, (size_t)j->N_out * sizeof(float));
            else         memset(ym, 0,       (size_t)j->N_out * sizeof(float));
        } else if (j->bias) {
            if (!j->use_ref && (j->N_out & 31u) == 0u &&
                (((uintptr_t)ym | (uintptr_t)j->bias) & 127u) == 0u) {
                q4_hvx_vec_add_f32_v81(ym, ym, j->bias, j->N_out);
                continue;
            }
            for (uint32_t o = 0u; o < j->N_out; o++) ym[o] += j->bias[o];
        }
    }
}
#endif

/* ============================================================================
 * 4. Exact Portable + HVX Global Bidirectional FlashAttention (FP32 O!)
 * ========================================================================== */
typedef struct {
    const float *qkv;
    float       *out;
    uint32_t     N_sp;
    uint32_t     nt;
    uint32_t     D;
    uint32_t     H;
    uint32_t     HD;
    float        scale;
    int          use_ref;
    uint8_t     *vtcm_attn;      /* Map 5.2B attn_tile (1,088 KiB -> 128 KiB/worker x 8) */
    uint8_t     *ddr_work;       /* Per-worker 128B-aligned DDR scratch (64 KiB/worker) */
    uint32_t     ddr_work_stride;
} vis_attn_job_t;

static void vis_attn_head_ref(const float *qkv_f, float *out_f, uint32_t N_sp,
                              uint32_t D, uint32_t HD, uint32_t hi, float scale,
                              float *o_acc) {
    const uint32_t D3 = 3u * D;
    const uint32_t h_off = hi * HD;
    for (uint32_t qi = 0u; qi < N_sp; qi++) {
        const float *q = qkv_f + (size_t)qi * D3 + h_off;
        float m_max = -FLT_MAX;
        float l_sum = 0.0f;
        memset(o_acc, 0, (size_t)HD * sizeof(float));
        for (uint32_t ki = 0u; ki < N_sp; ki++) {
            const float *k = qkv_f + (size_t)ki * D3 + D + h_off;
            const float *v = qkv_f + (size_t)ki * D3 + 2u * D + h_off;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < HD; d++) dot += q[d] * k[d];
            float s = dot * scale;
            if (s > m_max) {
                float alpha = (m_max > -1.0e29f) ? expf(m_max - s) : 0.0f;
                for (uint32_t d = 0u; d < HD; d++) o_acc[d] = o_acc[d] * alpha + v[d];
                l_sum = l_sum * alpha + 1.0f;
                m_max = s;
            } else {
                float p = expf(s - m_max);
                for (uint32_t d = 0u; d < HD; d++) o_acc[d] += p * v[d];
                l_sum += p;
            }
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float *dst = out_f + (size_t)qi * D + h_off;
        for (uint32_t d = 0u; d < HD; d++) dst[d] = o_acc[d] * inv_l;
    }
}

#ifdef __hexagon__
/* Mode D HVX FlashAttention for HD=72 (Arm 21b):
 *   - Pre-transposes ALL Q blocks ONCE per head (-86% Q transpose!)
 *   - Fused 8q x 32k HVX online softmax + 4-insn vshuff transpose (0 scalar expf/transpose!)
 *   - Exact 12-pkt/d QK + 14-pkt/k PV + HVX O / l normalize! 0 scalar VTCM! */
static __attribute__((noinline)) void vis_attn_head_hvx72(const float *qkv_f, float *out_f,
                                                          uint32_t N_sp, uint32_t D,
                                                          uint32_t hi, float scale,
                                                          uint8_t *vtcm_slot,
                                                          uint8_t *ddr_slot,
                                                          uint32_t ddr_slot_bytes) {
    const uint32_t D3    = 3u * D;
    const uint32_t h_off = hi * 72u;

    /* Disjoint VTCM layout inside 128 KiB worker slice (strictly 128B HVX vmem ONLY!):
     *   [0 .. 9,216)       : kt_vtcm [72, 32] f32 (9 KiB)
     *   [9,216 .. 21,504)  : v_vtcm  [32, 96] f32 (12 KiB)
     *   [24,576 .. 122,880): o_all   [256, 96] f32 (96 KiB — holds ALL O in VTCM for N_sp <= 256!) */
    float *kt_vtcm = (float *)(vtcm_slot + 0u);
    float *v_vtcm  = (float *)(vtcm_slot + 9216u);

    /* Disjoint L1D/L2 DDR layout inside 128 KiB worker slice (ALL 128B aligned, 0 stack arrays!):
     *   [0 .. 9,216)      : kt_ddr     [72, 32] f32 (9 KiB)
     *   [9,216 .. 21,504) : v_ddr      [32, 96] f32 (12 KiB)
     *   [21,504 .. 22,528): scores_ddr [8, 32]  f32 (1 KiB)
     *   [22,528 .. 23,552): pt_ddr     [2, 32, 4] f32 (1 KiB)
     *   [23,552 .. 23,680): rescale    [32] f32 (128 B — full vector used by vit_softmax_8x32!)
     *   [23,680 .. 40,064): m_arr[2048] + l_arr[2048] (16 KiB -> up to N_sp=2048!)
     *   [40,064 .. 113,792): qt_all    [32, 72, 8] f32 (72 KiB -> up to N_sp=256 pre-transposed!) */
    float *kt_ddr     = (float *)(ddr_slot + 0u);
    float *v_ddr      = (float *)(ddr_slot + 9216u);
    float *scores_ddr = (float *)(ddr_slot + 21504u);
    float *pt_ddr     = (float *)(ddr_slot + 22528u);
    float *rescale    = (float *)(ddr_slot + 23552u);
    float *m_arr      = (float *)(ddr_slot + 23680u);
    float *l_arr      = (float *)(ddr_slot + 31872u);

    const uint32_t n_q_pad = (N_sp + 7u) & ~7u;
    const uint32_t n_qb    = n_q_pad >> 3;
    const size_t   qt_bytes = (size_t)n_qb * 72u * 8u * sizeof(float);
    float *qt_alloc = NULL;
    float *qt_all   = NULL;
    if (40064u + qt_bytes <= (size_t)ddr_slot_bytes) {
        qt_all = (float *)(ddr_slot + 40064u);
    } else {
        qt_alloc = (float *)vis_alloc_aligned(128u, qt_bytes);
        qt_all = qt_alloc;
    }

    float *o_ddr = NULL;
    float *o_store = NULL;
    int o_in_vtcm = 0;
    if (n_q_pad <= 256u) {
        o_store   = (float *)(vtcm_slot + 24576u);
        o_in_vtcm = 1;
        /* Zero o_store via 128B HVX copy from zeroed DDR region (0 scalar VTCM!) */
        memset(v_ddr, 0, 12288u);
        uint32_t n_vecs = (n_q_pad * 96u) >> 5;
        uint32_t done_v = 0u;
        while (done_v < n_vecs) {
            uint32_t blk = (n_vecs - done_v > 96u) ? 96u : (n_vecs - done_v);
            q4_hvx_copy_vecs_v81((uint8_t *)o_store + (size_t)done_v * 128u, v_ddr, blk);
            done_v += blk;
        }
    } else {
        o_ddr = (float *)vis_alloc_aligned(128u, (size_t)n_q_pad * 96u * sizeof(float));
        if (!o_ddr) {
            free(qt_alloc);
            vis_attn_head_ref(qkv_f, out_f, N_sp, D, 72u, hi, scale, scores_ddr);
            return;
        }
        o_store = o_ddr;
    }

    for (uint32_t q = 0u; q < N_sp; q++) {
        m_arr[q] = -FLT_MAX;
        l_arr[q] = 0.0f;
    }

    /* Pre-transpose ALL Q blocks [n_qb, 72, 8] ONCE per head (eliminates 6/7 = 85.7% Q xpose!) */
    if (qt_all) {
        for (uint32_t qbi = 0u; qbi < n_qb; qbi++) {
            const uint32_t qb = qbi << 3;
            const uint32_t qv = (qb + 8u <= N_sp) ? 8u : (N_sp - qb);
            float *qtd = qt_all + (size_t)qbi * 576u;
            for (uint32_t qi = 0u; qi < qv; qi++) {
                const float *qr = qkv_f + (size_t)(qb + qi) * D3 + h_off;
                for (uint32_t d = 0u; d < 72u; d++) qtd[d * 8u + qi] = qr[d];
            }
            if (qv < 8u) {
                for (uint32_t d = 0u; d < 72u; d++) {
                    for (uint32_t qi = qv; qi < 8u; qi++) qtd[d * 8u + qi] = 0.0f;
                }
            }
        }
    }

    /* Outer loop over 32-key blocks: pack K_T & V_pad ONCE into VTCM! */
    for (uint32_t kb = 0u; kb < N_sp; kb += 32u) {
        const uint32_t kv = (kb + 32u <= N_sp) ? 32u : (N_sp - kb);
        for (uint32_t k = 0u; k < kv; k++) {
            const float *kr = qkv_f + (size_t)(kb + k) * D3 + D + h_off;
            for (uint32_t d = 0u; d < 72u; d++) kt_ddr[d * 32u + k] = kr[d];
        }
        if (kv < 32u) {
            for (uint32_t d = 0u; d < 72u; d++) {
                for (uint32_t k = kv; k < 32u; k++) kt_ddr[d * 32u + k] = 0.0f;
            }
        }
        q4_hvx_copy_vecs_v81(kt_vtcm, kt_ddr, 72u);

        for (uint32_t k = 0u; k < kv; k++) {
            const float *vr = qkv_f + (size_t)(kb + k) * D3 + 2u * D + h_off;
            float *vd = v_ddr + (size_t)k * 96u;
            memcpy(vd, vr, 72u * sizeof(float));
            memset(vd + 72u, 0, 24u * sizeof(float));
        }
        if (kv < 32u) {
            memset(v_ddr + (size_t)kv * 96u, 0, (size_t)(32u - kv) * 96u * sizeof(float));
        }
        q4_hvx_copy_vecs_v81(v_vtcm, v_ddr, 96u);

        /* Inner loop over 8-query blocks (100% HVX Q*K^T + fused softmax/transpose + P*V!) */
        for (uint32_t qbi = 0u; qbi < n_qb; qbi++) {
            const uint32_t qb = qbi << 3;
            const uint32_t qv = (qb + 8u <= N_sp) ? 8u : (N_sp - qb);
            const float *qt_cur;
            if (qt_all) {
                qt_cur = qt_all + (size_t)qbi * 576u;
            } else {
                float *qtd = (float *)(ddr_slot + 40064u);
                for (uint32_t qi = 0u; qi < qv; qi++) {
                    const float *qr = qkv_f + (size_t)(qb + qi) * D3 + h_off;
                    for (uint32_t d = 0u; d < 72u; d++) qtd[d * 8u + qi] = qr[d];
                }
                if (qv < 8u) {
                    for (uint32_t d = 0u; d < 72u; d++) {
                        for (uint32_t qi = qv; qi < 8u; qi++) qtd[d * 8u + qi] = 0.0f;
                    }
                }
                qt_cur = qtd;
            }
            q4_hvx_vit_qk_8q_32k_hd72_v81(qt_cur, kt_vtcm, scale, scores_ddr);
            q4_hvx_vit_softmax_8q_32k_v81(scores_ddr, (qv << 16) | kv,
                                          &m_arr[qb], &l_arr[qb],
                                          rescale, pt_ddr);

            float *o0 = o_store + (size_t)qb * 96u;
            q4_hvx_vit_pv_4q_32k_hd72_v81(pt_ddr, v_vtcm, o0, rescale);
            if (qv > 4u) {
                float *o1 = o_store + (size_t)(qb + 4u) * 96u;
                q4_hvx_vit_pv_4q_32k_hd72_v81(pt_ddr + 128u, v_vtcm, o1, rescale + 4u);
            }
        }
    }

    /* Final normalization O / l -> out_f[q, h_off..+72] via HVX vec_scale (0 scalar VTCM!) */
    if (o_in_vtcm) {
        for (uint32_t qb = 0u; qb < N_sp; qb += 8u) {
            uint32_t qv = (qb + 8u <= N_sp) ? 8u : (N_sp - qb);
            q4_hvx_copy_vecs_v81(v_ddr, o_store + (size_t)qb * 96u, qv * 3u);
            for (uint32_t qi = 0u; qi < qv; qi++) {
                float inv_l = (l_arr[qb + qi] > 0.0f) ? (1.0f / l_arr[qb + qi]) : 0.0f;
                float *src = v_ddr + (size_t)qi * 96u;
                q4_hvx_vec_scale_f32_v81(src, inv_l, 96u);
                memcpy(out_f + (size_t)(qb + qi) * D + h_off, src, 72u * sizeof(float));
            }
        }
    } else {
        for (uint32_t q = 0u; q < N_sp; q++) {
            float inv_l = (l_arr[q] > 0.0f) ? (1.0f / l_arr[q]) : 0.0f;
            float *src = o_store + (size_t)q * 96u;
            q4_hvx_vec_scale_f32_v81(src, inv_l, 96u);
            memcpy(out_f + (size_t)q * D + h_off, src, 72u * sizeof(float));
        }
    }
    free(qt_alloc);
    free(o_ddr);
}
#endif

static void vis_attn_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_attn_job_t *j = (const vis_attn_job_t *)arg;
    const uint32_t total_tasks = j->nt * j->H;
    uint8_t *ddr_slot = j->ddr_work + (size_t)wid * j->ddr_work_stride;
    for (uint32_t task = wid; task < total_tasks; task += nw) {
        uint32_t ti = task / j->H;
        uint32_t hi = task % j->H;
        const float *qkv_f = j->qkv + (size_t)ti * j->N_sp * 3u * j->D;
        float       *out_f = j->out + (size_t)ti * j->N_sp * j->D;
#ifdef __hexagon__
        if (!j->use_ref && j->HD == 72u && j->vtcm_attn && wid < 8u && j->N_sp <= 2048u) {
            vis_attn_head_hvx72(qkv_f, out_f, j->N_sp, j->D, hi, j->scale,
                                j->vtcm_attn + (size_t)wid * 128u * 1024u,
                                ddr_slot, j->ddr_work_stride);
            continue;
        }
#endif
        vis_attn_head_ref(qkv_f, out_f, j->N_sp, j->D, j->HD, hi, j->scale, (float *)ddr_slot);
    }
}

/* ============================================================================
 * 5. Portable Scalar/HVX Linear Fallback (ALL 5 dtypes, 32-bit/40-bit VA safe)
 * ========================================================================== */
typedef struct {
    const float   *X;
    const uint8_t *W_raw;        /* Staged DDR strip of rows [0..n_strip-1] */
    const float   *bias;         /* bias + row0 (or NULL) */
    float         *Y;            /* Y + row0 */
    uint32_t       M_rows;
    uint32_t       n_strip;
    uint32_t       K;
    uint32_t       N_out;
    uint32_t       dtype;
    uint32_t       rs;
    int            add_res;
    float         *row_tmp_base; /* [nw, K_aligned] DDR scratch */
    uint32_t       row_tmp_stride;
} vis_lin_ref_job_t;

static void vis_lin_ref_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_lin_ref_job_t *j = (const vis_lin_ref_job_t *)arg;
    float *w_f32 = j->row_tmp_base + (size_t)wid * j->row_tmp_stride;
    const uint32_t K = j->K;
    for (uint32_t r = wid; r < j->n_strip; r += nw) {
        const uint8_t *rp = j->W_raw + (size_t)r * j->rs;
        const float *wp;
        if (j->dtype == Q4_VDT_F32 && (((uintptr_t)rp) & 127u) == 0u) {
            wp = (const float *)rp;
        } else {
            (void)vis_unpack_vec_f32(j->dtype, rp, K, w_f32);
            wp = w_f32;
        }
        const float bv = j->bias ? j->bias[r] : 0.0f;
        for (uint32_t m = 0u; m < j->M_rows; m++) {
            const float *xm = j->X + (size_t)m * K;
            float acc = bv;
#ifdef __hexagon__
            if ((K & 31u) == 0u && (((uintptr_t)xm | (uintptr_t)wp) & 127u) == 0u) {
                acc += q4_hvx_dot_f32_f32_v81(wp, xm, K);
            } else
#endif
            {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                uint32_t k = 0u;
                for (; k + 4u <= K; k += 4u) {
                    s0 += xm[k + 0u] * wp[k + 0u];
                    s1 += xm[k + 1u] * wp[k + 1u];
                    s2 += xm[k + 2u] * wp[k + 2u];
                    s3 += xm[k + 3u] * wp[k + 3u];
                }
                acc += (s0 + s1) + (s2 + s3);
                for (; k < K; k++) acc += xm[k] * wp[k];
            }
            if (j->add_res) j->Y[(size_t)m * j->N_out + r] += acc;
            else            j->Y[(size_t)m * j->N_out + r]  = acc;
        }
    }
}

static int vis_linear_strip_ref(q4_dsp_session_t *sess, const q4_vis_src_t *src,
                                uint64_t w_file_off, uint32_t dtype, uint32_t rs,
                                const float *X, const float *bias, float *Y,
                                uint32_t M_rows, uint32_t row_start, uint32_t row_count,
                                uint32_t N_out, uint32_t K, int add_res,
                                uint8_t *w_ddr_buf, size_t w_ddr_cap,
                                float *row_tmp_base, uint32_t row_tmp_stride) {
    uint32_t max_rows = (uint32_t)(w_ddr_cap / rs);
    if (max_rows == 0u) return Q4_ERR_INVALID_ARG;
    for (uint32_t r0 = 0u; r0 < row_count; r0 += max_rows) {
        uint32_t rc_rows = (r0 + max_rows <= row_count) ? max_rows : (row_count - r0);
        const uint8_t *w_ptr = NULL;
        if (src->host_ptr) {
            w_ptr = src->host_ptr + (size_t)(w_file_off + (uint64_t)(row_start + r0) * rs);
        } else {
            int rc = vis_read_bytes(src, w_file_off + (uint64_t)(row_start + r0) * rs,
                                    w_ddr_buf, (size_t)rc_rows * rs);
            if (rc != Q4_OK) return rc;
            w_ptr = w_ddr_buf;
        }
        vis_lin_ref_job_t lj;
        lj.X              = X;
        lj.W_raw          = w_ptr;
        lj.bias           = bias ? (bias + row_start + r0) : NULL;
        lj.Y              = Y + row_start + r0;
        lj.M_rows         = M_rows;
        lj.n_strip        = rc_rows;
        lj.K              = K;
        lj.N_out          = N_out;
        lj.dtype          = dtype;
        lj.rs             = rs;
        lj.add_res        = add_res;
        lj.row_tmp_base   = row_tmp_base;
        lj.row_tmp_stride = row_tmp_stride;
        q4_pool_dispatch(sess, vis_lin_ref_worker, &lj);
    }
    return Q4_OK;
}

/* ============================================================================
 * 6. Mode D (Map 5.2B) INT8 Deep-HMX ViT Linear Engine (Hexagon v81 ONLY)
 *    - Double-buffered uDMA va64 (desc_type=10) raw Q8_0 / Q8_ROW strips
 *    - Zero scalar VTCM accesses (Q8_0 staged to L1D DDR via 128B HVX vmem!)
 *    - Exact Q15 HVX Q8_0 chunk rescaler + 4-stage vdeal acc packer
 *    - K=4304 -> 4352 zero-padded croton & u16=32768 padded activations
 *    - 3-way pipeline: uDMA + 8T HVX prep/epilogue + q4-hmx-q (HW thread 9)
 * ========================================================================== */
#ifdef __hexagon__
typedef struct {
    const float    *X;
    uint8_t        *act_dst_base;  /* VTCM act_crot or DDR act_crot_alloc */
    uint8_t        *rm_pool_base;  /* per-worker 40 KiB tmp_a_rm in vis.misc VTCM (0 scalar VTCM!) */
    uint32_t        rm_stride;     /* 40,960 B (holds 32 x 576 x 2 = 36,864 B, 128B aligned) */
    float          *sx_ddr;        /* L1D DDR [n_k_chunks, n_m, 32] */
    float          *pad_ddr;       /* L1D DDR [nw, 1024] zero-pad scratch for FC2 tail */
    uint32_t        m_base;
    uint32_t        m_blk;
    uint32_t        n_m;
    uint32_t        K_full;
    uint32_t        n_k_chunks;
    const uint32_t *k0_arr;
    const uint32_t *kv_arr;
    const uint32_t *kc_arr;
    const size_t   *act_off;
} vis_hmx_act_pack_job_t;

/* Arm 20c (2B): Single-dispatch 8-thread parallel activation quant + HMX croton pack!
 * Eliminates up to 72 sequential barriers + single-threaded pack_row calls per linear layer. */
static void vis_hmx_act_pack_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_hmx_act_pack_job_t *j = (const vis_hmx_act_pack_job_t *)arg;
    uint16_t *my_rm = (uint16_t *)(j->rm_pool_base + (size_t)wid * j->rm_stride);
    float    *pad   = j->pad_ddr + (size_t)wid * 1024u;
    const uint32_t total_tiles = j->n_k_chunks * j->n_m;
    for (uint32_t tile = wid; tile < total_tiles; tile += nw) {
        const uint32_t ki = tile / j->n_m;
        const uint32_t mi = tile - ki * j->n_m;
        const uint32_t m0 = j->m_base + mi * 32u;
        const uint32_t mb = (m0 + 32u <= j->m_base + j->m_blk) ? 32u : (j->m_base + j->m_blk - m0);
        const uint32_t k0 = j->k0_arr[ki];
        const uint32_t kv = j->kv_arr[ki];
        const uint32_t kc = j->kc_arr[ki];
        float *sx_m = j->sx_ddr + (size_t)(ki * j->n_m + mi) * 32u;
        for (uint32_t r = 0u; r < 32u; r++) {
            uint16_t *dst = my_rm + (size_t)r * kc;
            const float *src = NULL;
            if (r < mb) {
                const float *xr = j->X + (size_t)(m0 + r) * j->K_full + k0;
                if (kv == kc) {
                    src = xr;
                } else {
                    /* Exact FC2 tail zero-padding (lanes kv..kc-1 = 0.0f -> u16 = 32768!) */
                    memcpy(pad, xr, (size_t)kv * sizeof(float));
                    memset(pad + kv, 0, (size_t)(kc - kv) * sizeof(float));
                    src = pad;
                }
            }
            q4_hmx_quant_act_i8_chunk_v81(src, kc, 1u, dst, &sx_m[r]);
        }
        q4_hmx_pack_row_32xK_hf_v81(my_rm,
                                    j->act_dst_base + j->act_off[ki] + (size_t)mi * kc * 64u,
                                    kc);
    }
}

typedef struct vis_hmx_pipe_s vis_hmx_pipe_t;
typedef struct {
    const vis_hmx_pipe_t *p;
    uint32_t              hslot;
    uint32_t              n_sub_pairs; /* 1..4 pairs in this super-tile */
    uint32_t              k_chunk;
    const uint8_t        *act_base;    /* VTCM pointer to active k_idx act_crot */
} vis_hmx_cb_arg_t;

#define VIS_HMX_MAX_KCHUNKS 12u
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
#define VIS_HMX_SUPER_PAIRS 3u         /* 3 pairs = 6 halves = exact 1:1 across 6 HVX workers on v79! */
#else
#define VIS_HMX_SUPER_PAIRS 4u         /* 4 pairs = 8 halves = exact 1:1 across 8 HVX workers on v81! */
#endif

struct __attribute__((aligned(64))) vis_hmx_pipe_s {
    q4_dsp_session_t *sess;
    q4_dma_ctx_t     *dma;
    const q4_vis_src_t *src;
    uint64_t          w_file_off;
    uint8_t          *wgt_raw[2];      /* Map 5.2B vis.wgt_raw[0..1] (2 x 1,536 KiB) */
    uint8_t          *wgt_crot[2];     /* Map 5.2B vis.wgt_crot[0..1] (2 x 512 KiB, holds 4 pairs!) */
    uint8_t          *act_crot_vtcm;   /* Map 5.2B vis.act_crot (1,152 KiB) */
    const uint8_t    *act_crot_ddr;    /* Pre-quantized DDR act_crot when !act_all_in_vtcm */
    int               act_all_in_vtcm; /* 1 if all k_chunks fit inside vis.act_crot */
    uint8_t          *out_crot[2];     /* Inside Map 5.2B vis.out_f32 (2 x 4 * n_m * 4 KiB) */
    uint32_t         *bias_buf[2];     /* Inside Map 5.2B vis.out_f32 (2 x 2 KiB) */
    float            *sc_w_eff[3];     /* Inside Map 5.2B vis.out_f32 (3 x 1 KiB) */
    float            *sx_all;          /* L1D DDR [n_k_chunks, n_m * 32] */
    uint8_t          *ddr_work;        /* L1D DDR [nw, 128 KiB] */
    uint32_t          ddr_work_stride;
    float            *Y_mbase;
    const float      *bias_f32;        /* Fused ki==0 !add_res bias (NULL if none) */
    int               add_res;         /* 0 => overwrite+bias on ki==0; 1 => accumulate */
    uint32_t          N_out;
    uint32_t          K_full;
    uint32_t          n_k_chunks;
    uint32_t          k0_arr[VIS_HMX_MAX_KCHUNKS];
    uint32_t          kv_arr[VIS_HMX_MAX_KCHUNKS];
    uint32_t          kc_arr[VIS_HMX_MAX_KCHUNKS];
    size_t            act_off[VIS_HMX_MAX_KCHUNKS];
    uint32_t          dtype;
    uint32_t          rs;
    uint32_t          n_pairs;         /* N_hmx / 64 */
    uint32_t          chunk_pairs;
    uint32_t          n_chunks;
    uint32_t          n_m;             /* ceil(M_blk / 32) <= 18 */
    uint32_t          mb[20];
    int               use_udma;
    int               use_nop;
    int               hmx_err;
    vis_hmx_cb_arg_t  hmx_args[2];
    uint32_t          go_seq   __attribute__((aligned(64)));
    uint32_t          done_cnt __attribute__((aligned(64)));
};

static inline void vis_pipe_barrier(vis_hmx_pipe_t *p, uint32_t wid, uint32_t n_other,
                                    uint32_t *seq_io) {
    uint32_t s = ++(*seq_io);
    if (wid == 0u) {
        const uint32_t need = s * n_other;
        while (__atomic_load_n(&p->done_cnt, __ATOMIC_ACQUIRE) < need) {
            __asm__ volatile("pause(#4)" ::: "memory");
        }
        __atomic_store_n(&p->go_seq, s, __ATOMIC_RELEASE);
    } else {
        (void)__atomic_fetch_add(&p->done_cnt, 1u, __ATOMIC_RELEASE);
        while (__atomic_load_n(&p->go_seq, __ATOMIC_ACQUIRE) < s) {
            __asm__ volatile("pause(#4)" ::: "memory");
        }
    }
}

/* Pack one 32-row half of Q8_0 or Q8_ROW weights for [k0 .. k0+k_chunk) -> HMX weight.b croton.
 * Arm 21b: supports partial tail halves (valid_rows in 0..32) so FC1 4304 = 67*64 + 16 runs 100%
 * inside Mode D HMX with ZERO vis_linear_strip_ref fallback! Zero scalar VTCM accesses. */
static __attribute__((noinline)) void vis_hmx_prep_half(const vis_hmx_pipe_t *p,
                                                        const uint8_t *raw_pair,
                                                        uint32_t half,
                                                        uint32_t valid_rows,
                                                        uint32_t k0, uint32_t k_valid, uint32_t k_chunk,
                                                        uint8_t *dst_crot,
                                                        uint32_t *dst_bias,
                                                        float *dst_sc,
                                                        uint8_t *ddr_scr) {
    int8_t   *w_s8      = (int8_t   *)(ddr_scr + 0u);      /* 18,432 B (max 9 x 2048) */
    int32_t  *sum_w     = (int32_t  *)(ddr_scr + 18432u);  /* 128 B */
    uint32_t *l1_w      = (uint32_t *)(ddr_scr + 18560u);  /* 128 B */
    float    *sc_f32    = (float    *)(ddr_scr + 18688u);  /* 128 B */
    void     *tmp_512b  = (void     *)(ddr_scr + 18816u);  /* 512 B (h32_e/o + rq_e/o) */
    uint8_t  *row_ddr_e = (uint8_t  *)(ddr_scr + 19328u);  /* 1,024 B (row 2p L1D stage) */
    uint8_t  *row_ddr_o = (uint8_t  *)(ddr_scr + 20352u);  /* 1,024 B (row 2p+1 L1D stage) */
    int8_t   *qs_tmp    = (int8_t   *)(ddr_scr + 21376u);  /* 1,024 B (Q8_ROW only) */

    const uint32_t n64 = k_chunk >> 6;
    const uint32_t rs  = p->rs;
    const uint8_t *raw_half = raw_pair + (size_t)(half * 32u) * rs;

    if (valid_rows == 0u) {
        memset(w_s8, 0, (size_t)n64 * 2048u);
        memset(sc_f32, 0, 32u * sizeof(float));
    } else if (p->dtype == Q4_VDT_Q8_0) {
        const uint32_t b0       = k0 >> 5;
        const uint32_t nb_val   = (k_valid + 31u) >> 5;
        const size_t   sl_off   = (size_t)b0 * 34u;
        const size_t   sl_len   = (size_t)nb_val * 34u;
        const uint32_t tail_rem = k_valid & 31u;
        const uint32_t nb_n64   = nb_val | (n64 << 16);

        if (valid_rows < 32u) {
            memset(w_s8, 0, (size_t)n64 * 2048u);
            memset(sc_f32, 0, 32u * sizeof(float));
        }
        for (uint32_t r = 0u; r < valid_rows; r += 2u) {
            const uint8_t *src_e = raw_half + (size_t)r * rs + sl_off;
            const uint32_t lead_e = (uint32_t)((uintptr_t)src_e & 127u);
            const uint32_t nv_e   = ((uint32_t)sl_len + lead_e + 127u) >> 7;
            q4_hvx_copy_vecs_v81(row_ddr_e, src_e - lead_e, nv_e);
            uint8_t *rp_e = row_ddr_e + lead_e;
            uint8_t *rp_o;
            if (r + 1u < valid_rows) {
                const uint8_t *src_o = src_e + rs;
                const uint32_t lead_o = (uint32_t)((uintptr_t)src_o & 127u);
                const uint32_t nv_o   = ((uint32_t)sl_len + lead_o + 127u) >> 7;
                q4_hvx_copy_vecs_v81(row_ddr_o, src_o - lead_o, nv_o);
                rp_o = row_ddr_o + lead_o;
            } else {
                memset(row_ddr_o, 0, sl_len);
                rp_o = row_ddr_o;
            }
            if (tail_rem != 0u) {
                /* Defensive zero-pad of FC2 partial tail block (lanes tail_rem..31) */
                const size_t z_off = (size_t)(nb_val - 1u) * 34u + 2u + tail_rem;
                memset(rp_e + z_off, 0, (size_t)(32u - tail_rem));
                memset(rp_o + z_off, 0, (size_t)(32u - tail_rem));
            }
            q4_hvx_q8_0_prep_rowpair_v81(rp_e, rp_o, nb_n64,
                                         w_s8 + (size_t)r * 64u,
                                         &sc_f32[r], tmp_512b);
        }
    } else { /* Q4_VDT_Q8_ROW: [float d (4 B) | int8 qs[K]] */
        if (valid_rows < 32u) {
            memset(w_s8, 0, (size_t)n64 * 2048u);
            memset(sc_f32, 0, 32u * sizeof(float));
        }
        for (uint32_t r = 0u; r < valid_rows; r++) {
            const uint8_t *src_r = raw_half + (size_t)r * rs;
            float d = 0.0f;
            if (p->use_udma) {
                /* Stage only 4 B scale (<= 2 vecs) + [k0..k0+k_valid) slice (<= 6 vecs) — 0 scalar VTCM! */
                const uint32_t lead_d = (uint32_t)((uintptr_t)src_r & 127u);
                const uint32_t nv_d   = (4u + lead_d + 127u) >> 7;
                q4_hvx_copy_vecs_v81(row_ddr_e, src_r - lead_d, nv_d);
                memcpy(&d, row_ddr_e + lead_d, 4u);

                const uint8_t *src_q  = src_r + 4u + k0;
                const uint32_t lead_q = (uint32_t)((uintptr_t)src_q & 127u);
                const uint32_t nv_q   = (k_valid + lead_q + 127u) >> 7;
                q4_hvx_copy_vecs_v81(row_ddr_o, src_q - lead_q, nv_q);
                memcpy(qs_tmp, row_ddr_o + lead_q, k_valid);
            } else {
                memcpy(&d, src_r, 4u);
                memcpy(qs_tmp, src_r + 4u + k0, k_valid);
            }
            sc_f32[r] = d;
            if (k_valid < k_chunk) memset(qs_tmp + k_valid, 0, k_chunk - k_valid);
            for (uint32_t g = 0u; g < n64; g++) {
                const uint64_t *s64 = (const uint64_t *)(qs_tmp + (size_t)g * 64u);
                uint64_t *d64 = (uint64_t *)(w_s8 + (size_t)g * 2048u + (size_t)r * 64u);
                d64[0] = s64[0]; d64[1] = s64[1]; d64[2] = s64[2]; d64[3] = s64[3];
                d64[4] = s64[4]; d64[5] = s64[5]; d64[6] = s64[6]; d64[7] = s64[7];
            }
        }
    }

    q4_hmx_pack_wgt_32x64_s8_v81(w_s8, dst_crot, sum_w, l1_w);
    for (uint32_t g = 1u; g < n64; g++) {
        q4_hmx_pack_wgt_32x64_s8_acc_v81(w_s8 + (size_t)g * 2048u,
                                         dst_crot + (size_t)g * 2048u,
                                         sum_w, l1_w);
    }
    q4_hmx_fill_i8_bias_f32sc_v81(dst_bias, sum_w, l1_w, dst_sc, sc_f32);
}

/* 8-worker 1:1 parallel super-tile weight prep: up to 4 pairs = 8 halves of 32 rows! */
static void vis_hmx_prep_super_slice(const vis_hmx_pipe_t *p, const uint8_t *raw_super,
                                     uint32_t pair_start, uint32_t n_sub_pairs, uint32_t ki,
                                     uint32_t slot, uint32_t sc_slot,
                                     uint32_t wid, uint32_t nw) {
    const uint32_t k0      = p->k0_arr[ki];
    const uint32_t k_valid = p->kv_arr[ki];
    const uint32_t k_chunk = p->kc_arr[ki];
    const size_t pair_bytes     = (size_t)64u * p->rs;
    const size_t wgt_half_bytes = (size_t)k_chunk * 32u;
    const size_t wgt_pair_bytes = 2u * wgt_half_bytes;
    const uint32_t n_halves = n_sub_pairs * 2u;
    uint8_t *ddr_scr = p->ddr_work + (size_t)wid * p->ddr_work_stride;

    for (uint32_t hid = wid; hid < n_halves; hid += nw) {
        const uint32_t sp       = hid >> 1;
        const uint32_t half     = hid & 1u;
        const uint32_t row_base = (pair_start + sp) * 64u + half * 32u;
        const uint32_t valid_r  = (row_base >= p->N_out) ? 0u :
                                  ((row_base + 32u <= p->N_out) ? 32u : (p->N_out - row_base));
        vis_hmx_prep_half(p, raw_super + (size_t)sp * pair_bytes, half, valid_r,
                          k0, k_valid, k_chunk,
                          p->wgt_crot[slot] + (size_t)sp * wgt_pair_bytes + (size_t)half * wgt_half_bytes,
                          p->bias_buf[slot] + (size_t)sp * 128u + (size_t)half * 64u,
                          p->sc_w_eff[sc_slot] + (size_t)sp * 64u + (size_t)half * 32u,
                          ddr_scr);
    }
}

static void vis_hmx_epi_super_slice(const vis_hmx_pipe_t *p, uint32_t hslot, uint32_t sc_slot,
                                    uint32_t pair_start, uint32_t n_sub_pairs, uint32_t ki,
                                    uint32_t wid, uint32_t nw) {
    uint32_t tot_rp = 0u;
    for (uint32_t mi = 0u; mi < p->n_m; mi++) tot_rp += (p->mb[mi] + 1u) >> 1;
    const uint32_t total_jobs = n_sub_pairs * tot_rp;
    const int      overwrite  = (ki == 0u && !p->add_res) ? 1 : 0;
    const uint32_t ng_word    = 1u | 0x80000000u; /* 1 chunk, accumulate onto Y */
    const size_t   out_pair_b = (size_t)p->n_m * 4096u;
    const float   *sx_ki      = p->sx_all + (size_t)ki * p->n_m * 32u;
    uint8_t       *ddr_scr    = p->ddr_work + (size_t)wid * p->ddr_work_stride;
    float         *yt_a       = (float *)(ddr_scr + 0u);
    float         *yt_b       = (float *)(ddr_scr + 256u);
    float         *btmp       = (float *)(ddr_scr + 512u);

    for (uint32_t job = wid; job < total_jobs; job += nw) {
        uint32_t sp  = job / tot_rp;
        uint32_t rem = job - sp * tot_rp;
        uint32_t mi  = 0u;
        while (mi + 1u < p->n_m) {
            uint32_t rpm = (p->mb[mi] + 1u) >> 1;
            if (rem < rpm) break;
            rem -= rpm;
            mi++;
        }
        uint32_t rp = rem;
        uint32_t mb = p->mb[mi];
        uint32_t ra = rp * 2u;
        uint32_t rb = ra + 1u;
        const float *sxm = sx_ki + (size_t)mi * 32u;
        const float *sxa = &sxm[ra];
        const float *sxb = (rb < mb) ? &sxm[rb] : sxa;
        const uint32_t col_base = (pair_start + sp) * 64u;
        const uint32_t valid_c  = (col_base + 64u <= p->N_out) ? 64u : (p->N_out - col_base);
        float *ym = p->Y_mbase + (size_t)(mi * 32u) * p->N_out + col_base;
        float *ya = ym + (size_t)ra * p->N_out;
        float *yb = (rb < mb) ? (ym + (size_t)rb * p->N_out) : NULL;
        const uint16_t *oc = (const uint16_t *)(p->out_crot[hslot] + (size_t)sp * out_pair_b + (size_t)mi * 4096u);
        const float    *sc = p->sc_w_eff[sc_slot] + (size_t)sp * 64u;

        if (valid_c == 64u) {
            if (overwrite) {
                const float *bp = p->bias_f32 ? (p->bias_f32 + col_base) : NULL;
                q4_hmx_epilogue_rowpair_bias_f32_v81(oc + (size_t)rp * 64u, sc, sxa, sxb, bp, ya, yb);
            } else {
                q4_hmx_epilogue_rowpair_f32_v81(oc + (size_t)rp * 64u, sc, sxa, sxb, ng_word, ya, yb);
            }
        } else {
            /* Partial tail pair (e.g. FC1 cols 4304-16..4303): stage through 128B-aligned DDR scratch */
            if (overwrite) {
                const float *bp = NULL;
                if (p->bias_f32) {
                    memcpy(btmp, p->bias_f32 + col_base, (size_t)valid_c * sizeof(float));
                    memset(btmp + valid_c, 0, (size_t)(64u - valid_c) * sizeof(float));
                    bp = btmp;
                }
                q4_hmx_epilogue_rowpair_bias_f32_v81(oc + (size_t)rp * 64u, sc, sxa, sxb,
                                                     bp, yt_a, yb ? yt_b : NULL);
            } else {
                memcpy(yt_a, ya, (size_t)valid_c * sizeof(float));
                memset(yt_a + valid_c, 0, (size_t)(64u - valid_c) * sizeof(float));
                if (yb) {
                    memcpy(yt_b, yb, (size_t)valid_c * sizeof(float));
                    memset(yt_b + valid_c, 0, (size_t)(64u - valid_c) * sizeof(float));
                }
                q4_hmx_epilogue_rowpair_f32_v81(oc + (size_t)rp * 64u, sc, sxa, sxb,
                                                ng_word, yt_a, yb ? yt_b : NULL);
            }
            memcpy(ya, yt_a, (size_t)valid_c * sizeof(float));
            if (yb) memcpy(yb, yt_b, (size_t)valid_c * sizeof(float));
        }
    }
}

static void vis_hmx_tile_cb(void *arg) {
    const vis_hmx_cb_arg_t *ha = (const vis_hmx_cb_arg_t *)arg;
    const vis_hmx_pipe_t *p = ha->p;
    const uint32_t hslot   = ha->hslot;
    const uint32_t k_chunk = ha->k_chunk;
    const size_t act_tile_bytes = (size_t)k_chunk * 64u;
    const size_t wgt_pair_bytes = (size_t)k_chunk * 64u;
    const size_t out_pair_bytes = (size_t)p->n_m * 4096u;

    for (uint32_t sp = 0u; sp < ha->n_sub_pairs; sp++) {
        const uint8_t  *wc = p->wgt_crot[hslot] + (size_t)sp * wgt_pair_bytes;
        const uint32_t *bc = p->bias_buf[hslot] + (size_t)sp * 128u;
        uint8_t        *ob = p->out_crot[hslot] + (size_t)sp * out_pair_bytes;
        for (uint32_t mi = 0u; mi < p->n_m; mi++) {
            const uint8_t *ac = ha->act_base + (size_t)mi * act_tile_bytes;
            uint8_t       *oc = ob + (size_t)mi * 4096u;
            if (p->use_nop) {
                q4_hmx_gemm_32xK_dual_w8a16_nop_v81(ac, wc, oc, bc, 1u, k_chunk);
            } else {
                q4_hmx_gemm_32xK_dual_w8a16_v81(ac, wc, oc, bc, 1u, k_chunk);
            }
        }
    }
}

/* 1.00x-weight-read N_chunk-outer / k_idx-inner 3-way pipeline (uDMA + 8T HVX + q4-hmx-q)! */
static void vis_hmx_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    vis_hmx_pipe_t *p = (vis_hmx_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const size_t pair_bytes = (size_t)64u * p->rs;
    uint32_t seq = 0u;

    for (uint32_t ci = 0u; ci < p->n_chunks; ci++) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        const uint32_t p0 = ci * p->chunk_pairs;
        const uint32_t pc = (p0 + p->chunk_pairs <= p->n_pairs) ? p->chunk_pairs : (p->n_pairs - p0);
        const uint32_t cslot = ci & 1u;
        const uint8_t *vcur = NULL;
        if (p->use_udma) {
            if (wid == 0u) {
                (void)q4_dma_wait_all(p->dma);
                if (ci + 1u < p->n_chunks) {
                    uint32_t np0 = (ci + 1u) * p->chunk_pairs;
                    uint32_t npc = (np0 + p->chunk_pairs <= p->n_pairs) ? p->chunk_pairs : (p->n_pairs - np0);
                    uint32_t n_rows_valid = npc * 64u;
                    if (np0 * 64u + n_rows_valid > p->N_out) n_rows_valid = p->N_out - np0 * 64u;
                    (void)q4_dma_copy_async_1d_va64(p->dma, cslot ^ 1u, p->wgt_raw[cslot ^ 1u],
                                                    p->src->base_va + p->w_file_off + (uint64_t)np0 * pair_bytes,
                                                    (uint32_t)((size_t)n_rows_valid * p->rs), 1);
                }
            }
            if (n_other > 0u) vis_pipe_barrier(p, wid, n_other, &seq);
            vcur = p->wgt_raw[cslot];
        } else {
            vcur = p->src->host_ptr + (size_t)(p->w_file_off + (uint64_t)p0 * pair_bytes);
        }

        const uint32_t n_st = (pc + VIS_HMX_SUPER_PAIRS - 1u) / VIS_HMX_SUPER_PAIRS;

        /* Loop ALL k_chunks against resident vcur (1.00x DDR weight read!) */
        for (uint32_t ki = 0u; ki < p->n_k_chunks; ki++) {
            const uint32_t k_chunk = p->kc_arr[ki];
            const uint8_t *act_base;
            if (p->act_all_in_vtcm) {
                act_base = p->act_crot_vtcm + p->act_off[ki];
            } else {
                /* 8T parallel 128B HVX copy of k_idx act_crot from L2 DDR -> VTCM (~3 us!) */
                const size_t abytes = (size_t)p->n_m * k_chunk * 64u;
                const uint32_t tot_v = (uint32_t)(abytes >> 7);
                const uint32_t vpw = (tot_v + nw - 1u) / nw;
                const uint32_t v0  = wid * vpw;
                if (v0 < tot_v) {
                    uint32_t vc = (v0 + vpw <= tot_v) ? vpw : (tot_v - v0);
                    q4_hvx_copy_vecs_v81(p->act_crot_vtcm + (size_t)v0 * 128u,
                                         p->act_crot_ddr + p->act_off[ki] + (size_t)v0 * 128u, vc);
                }
                if (n_other > 0u) vis_pipe_barrier(p, wid, n_other, &seq);
                act_base = p->act_crot_vtcm;
            }

            if (n_other == 0u) {
                for (uint32_t si = 0u; si < n_st; si++) {
                    uint32_t sp0 = si * VIS_HMX_SUPER_PAIRS;
                    uint32_t sb  = (sp0 + VIS_HMX_SUPER_PAIRS <= pc) ? VIS_HMX_SUPER_PAIRS : (pc - sp0);
                    vis_hmx_prep_super_slice(p, vcur + (size_t)sp0 * pair_bytes, p0 + sp0, sb, ki, 0u, 0u, 0u, 1u);
                    p->hmx_args[0].n_sub_pairs = sb;
                    p->hmx_args[0].k_chunk     = k_chunk;
                    p->hmx_args[0].act_base    = act_base;
                    int hrc = q4_session_hmx_submit(p->sess, vis_hmx_tile_cb, &p->hmx_args[0]);
                    if (hrc == Q4_OK) hrc = q4_session_hmx_wait(p->sess);
                    if (hrc != Q4_OK) { p->hmx_err = hrc; break; }
                    vis_hmx_epi_super_slice(p, 0u, 0u, p0 + sp0, sb, ki, 0u, 1u);
                }
                if (p->hmx_err != Q4_OK) break;
                continue;
            }

            /* Prime super-tile 0 across ALL 8 HVX workers into slot 0 */
            uint32_t sb0 = (VIS_HMX_SUPER_PAIRS <= pc) ? VIS_HMX_SUPER_PAIRS : pc;
            vis_hmx_prep_super_slice(p, vcur, p0, sb0, ki, 0u, 0u, wid, nw);
            vis_pipe_barrier(p, wid, n_other, &seq);

            for (uint32_t si = 0u; si < n_st; si++) {
                const uint32_t cur = si & 1u;
                const uint32_t nxt = cur ^ 1u;
                const uint32_t sp0 = si * VIS_HMX_SUPER_PAIRS;
                const uint32_t sb  = (sp0 + VIS_HMX_SUPER_PAIRS <= pc) ? VIS_HMX_SUPER_PAIRS : (pc - sp0);
                int sub_rc = Q4_OK;
                if (wid == 0u) {
                    p->hmx_args[cur].n_sub_pairs = sb;
                    p->hmx_args[cur].k_chunk     = k_chunk;
                    p->hmx_args[cur].act_base    = act_base;
                    sub_rc = q4_session_hmx_submit(p->sess, vis_hmx_tile_cb, &p->hmx_args[cur]);
                }
                if (si > 0u) {
                    uint32_t p_sp0 = (si - 1u) * VIS_HMX_SUPER_PAIRS;
                    uint32_t p_sb  = (p_sp0 + VIS_HMX_SUPER_PAIRS <= pc) ? VIS_HMX_SUPER_PAIRS : (pc - p_sp0);
                    vis_hmx_epi_super_slice(p, nxt, (si - 1u) % 3u, p0 + p_sp0, p_sb, ki, wid, nw);
                }
                if (si + 1u < n_st) {
                    uint32_t n_sp0 = (si + 1u) * VIS_HMX_SUPER_PAIRS;
                    uint32_t n_sb  = (n_sp0 + VIS_HMX_SUPER_PAIRS <= pc) ? VIS_HMX_SUPER_PAIRS : (pc - n_sp0);
                    vis_hmx_prep_super_slice(p, vcur + (size_t)n_sp0 * pair_bytes, p0 + n_sp0, n_sb, ki,
                                             nxt, (si + 1u) % 3u, wid, nw);
                }
                if (wid == 0u) {
                    int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->sess) : sub_rc;
                    if (wrc != Q4_OK) {
                        __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
                    }
                }
                vis_pipe_barrier(p, wid, n_other, &seq);
                if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
            }
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

            uint32_t l_sp0 = (n_st - 1u) * VIS_HMX_SUPER_PAIRS;
            uint32_t l_sb  = (l_sp0 + VIS_HMX_SUPER_PAIRS <= pc) ? VIS_HMX_SUPER_PAIRS : (pc - l_sp0);
            vis_hmx_epi_super_slice(p, (n_st - 1u) & 1u, (n_st - 1u) % 3u,
                                    p0 + l_sp0, l_sb, ki, wid, nw);
            if (ki + 1u < p->n_k_chunks || ci + 1u < p->n_chunks) {
                vis_pipe_barrier(p, wid, n_other, &seq);
            }
        }
    }
}

/* Mode D HMX Linear wrapper: Y[M_rows, N_out] = X[M_rows, K] @ W^T + bias (+ residual).
 * Reads every weight matrix 1.00x via uDMA va64 + 8T parallel B_pairs=4 super-tiles! */
static int vis_linear_try_hmx_v81(q4_dsp_session_t *sess, q4_vtcm_arena_t *vtcm,
                                  q4_dma_ctx_t *dma, const q4_vis_src_t *src,
                                  const q4_vis_tensor_desc_t *tw, uint32_t rs,
                                  const float *X, const float *bias, float *Y,
                                  uint32_t M_rows, uint32_t N_out, uint32_t K,
                                  int add_res, uint32_t step_flags,
                                  uint8_t *ddr_work, uint32_t ddr_work_stride,
                                  float *sx_ddr, float *pad_ddr,
                                  uint8_t *w_ddr_buf, size_t w_ddr_cap,
                                  float *row_tmp_base, uint32_t row_tmp_stride,
                                  vis_prof_t *prof) {
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) {
        return 1;
    }
    if (!vtcm || !vtcm->vis.ready || !q4_session_hmx_available(sess)) return 1;
    if (M_rows < 16u || N_out == 0u) return 1;
    if (tw->dtype != Q4_VDT_Q8_0 && tw->dtype != Q4_VDT_Q8_ROW) return 1;

    const uint32_t base_k_chunk = (K == 1152u) ? 576u : 512u;
    const uint32_t n_k_chunks   = (K + base_k_chunk - 1u) / base_k_chunk;
    if (n_k_chunks == 0u || n_k_chunks > VIS_HMX_MAX_KCHUNKS) return 1;

    const uint32_t max_nm_act = vtcm->vis.act_crot_bytes / (base_k_chunk * 64u);
    const uint32_t max_nm = (max_nm_act > 18u) ? 18u : max_nm_act; /* up to 576 tokens! */
    if (max_nm == 0u) return 1;

    /* Arm 21b: Skip vis_bias_init_worker completely on !add_res!
     * ki==0 fuses bias overwrite via q4_hmx_epilogue_rowpair_bias_f32_v81 (-56 barriers, -360 MiB)! */
    if (add_res && bias != NULL) {
        vis_bias_init_job_t bj = { Y, bias, M_rows, N_out, 1, 0 };
        q4_pool_dispatch(sess, vis_bias_init_worker, &bj);
    }

    /* Arm 21b: Full ceil(N_out / 64) pairs inside Mode D HMX (0 vis_linear_strip_ref tail calls!) */
    const uint32_t n_pairs = (N_out + 63u) >> 6;
    const size_t pair_bytes = (size_t)64u * rs;
    const int use_udma = (dma && dma->udma_enabled && pair_bytes + 256u <= vtcm->vis.wgt_raw_bytes) ? 1 : 0;
    if (!use_udma && !src->host_ptr) {
        return Q4_ERR_DMA_FAULT;
    }

    uint32_t chunk_pairs = n_pairs;
    if (use_udma) {
        /* Leave >= 256 B safety tail inside wgt_raw for 128B HVX aligned row copies! */
        uint32_t max_p = (vtcm->vis.wgt_raw_bytes - 256u) / (uint32_t)pair_bytes;
        if (max_p == 0u) max_p = 1u;
        if (n_pairs <= max_p) {
            chunk_pairs = n_pairs;
        } else {
            chunk_pairs = max_p;
            if (chunk_pairs > (n_pairs >> 1)) chunk_pairs = n_pairs >> 1;
            if (chunk_pairs == 0u) chunk_pairs = 1u;
        }
    }

    /* Map 5.2B vis.out_f32 (1,152 KiB) sub-layout:
     *   [128 .. 416 KiB)     : out_crot[0] (4 * 18 * 4 KiB = 288 KiB)
     *   [416 .. 704 KiB)     : out_crot[1] (4 * 18 * 4 KiB = 288 KiB)
     *   [704 .. 712 KiB)     : bias_buf[0..1] (2 x 2 KiB) + sc_w_eff[0..2] (3 x 1 KiB)
     *   vis.misc (608 KiB)   : 8 x 40 KiB = 320 KiB per-worker tmp_a_rm for 1-dispatch act pack! */
    uint8_t  *out_crot0  = vtcm->vis.out_f32 + 128u * 1024u;
    uint8_t  *out_crot1  = vtcm->vis.out_f32 + 416u * 1024u;
    uint32_t *bias0      = (uint32_t *)(vtcm->vis.out_f32 + 704u * 1024u);
    uint32_t *bias1      = (uint32_t *)(vtcm->vis.out_f32 + 706u * 1024u);
    float    *sc0        = (float    *)(vtcm->vis.out_f32 + 708u * 1024u);
    float    *sc1        = (float    *)(vtcm->vis.out_f32 + 709u * 1024u);
    float    *sc2        = (float    *)(vtcm->vis.out_f32 + 710u * 1024u);

    const uint32_t rm_stride = 40960u; /* 40 KiB >= 32 * 576 * 2 B (128B aligned) */
    const uint32_t nw_act    = q4_session_n_workers(sess);
    uint8_t *rm_pool_ddr     = NULL;
    uint8_t *rm_pool_base    = vtcm->vis.misc;
    if ((size_t)nw_act * rm_stride > (size_t)vtcm->vis.misc_bytes) {
        rm_pool_ddr = (uint8_t *)vis_alloc_aligned(128u, (size_t)nw_act * rm_stride);
        if (!rm_pool_ddr) return Q4_ERR_INTERNAL;
        rm_pool_base = rm_pool_ddr;
    }

    const uint32_t max_m_blk = max_nm * 32u;
    const int use_nop = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;

    for (uint32_t m_base = 0u; m_base < M_rows; m_base += max_m_blk) {
        const uint32_t m_blk = (m_base + max_m_blk <= M_rows) ? max_m_blk : (M_rows - m_base);
        const uint32_t n_m   = (m_blk + 31u) >> 5;

        vis_hmx_pipe_t pipe;
        memset(&pipe, 0, sizeof(pipe));
        pipe.n_k_chunks = n_k_chunks;
        size_t tot_act_bytes = 0u;
        for (uint32_t ki = 0u; ki < n_k_chunks; ki++) {
            uint32_t k0 = ki * base_k_chunk;
            uint32_t kv = (k0 + base_k_chunk <= K) ? base_k_chunk : (K - k0);
            uint32_t kc = (kv + 63u) & ~63u;
            pipe.k0_arr[ki]  = k0;
            pipe.kv_arr[ki]  = kv;
            pipe.kc_arr[ki]  = kc;
            pipe.act_off[ki] = tot_act_bytes;
            tot_act_bytes   += (size_t)n_m * kc * 64u;
        }

        const int all_in_vtcm = (tot_act_bytes <= (size_t)vtcm->vis.act_crot_bytes) ? 1 : 0;
        uint8_t *act_ddr_alloc = NULL;
        uint8_t *act_dst_base  = vtcm->vis.act_crot;
        if (!all_in_vtcm) {
            act_ddr_alloc = (uint8_t *)vis_alloc_aligned(128u, tot_act_bytes);
            if (!act_ddr_alloc) { free(rm_pool_ddr); return Q4_ERR_INTERNAL; }
            act_dst_base = act_ddr_alloc;
        }

        /* Kick off first N_chunk uDMA BEFORE quantizing activations (free overlap!) */
        if (use_udma) {
            uint32_t c0_p = (chunk_pairs < n_pairs) ? chunk_pairs : n_pairs;
            uint32_t c0_rows = c0_p * 64u;
            if (c0_rows > N_out) c0_rows = N_out;
            int drc = q4_dma_copy_async_1d_va64(dma, 0u, vtcm->vis.wgt_raw[0],
                                                src->base_va + tw->file_offset,
                                                (uint32_t)((size_t)c0_rows * rs), 1);
            if (drc != Q4_OK) { free(act_ddr_alloc); free(rm_pool_ddr); return Q4_ERR_DMA_FAULT; }
        }

        /* Arm 20c (2B): Single-dispatch 8T parallel act quant + croton pack across ALL (ki, mi)! */
        uint64_t t_act0 = vis_now_us();
        vis_hmx_act_pack_job_t apj;
        apj.X            = X;
        apj.act_dst_base = act_dst_base;
        apj.rm_pool_base = rm_pool_base;
        apj.rm_stride    = rm_stride;
        apj.sx_ddr       = sx_ddr;
        apj.pad_ddr      = pad_ddr;
        apj.m_base       = m_base;
        apj.m_blk        = m_blk;
        apj.n_m          = n_m;
        apj.K_full       = K;
        apj.n_k_chunks   = n_k_chunks;
        apj.k0_arr       = pipe.k0_arr;
        apj.kv_arr       = pipe.kv_arr;
        apj.kc_arr       = pipe.kc_arr;
        apj.act_off      = pipe.act_off;
        q4_pool_dispatch(sess, vis_hmx_act_pack_worker, &apj);
        if (prof) prof->act_us += (vis_now_us() - t_act0);

        pipe.sess            = sess;
        pipe.dma             = dma;
        pipe.src             = src;
        pipe.w_file_off      = tw->file_offset;
        pipe.wgt_raw[0]      = vtcm->vis.wgt_raw[0];
        pipe.wgt_raw[1]      = vtcm->vis.wgt_raw[1];
        pipe.wgt_crot[0]     = vtcm->vis.wgt_crot[0];
        pipe.wgt_crot[1]     = vtcm->vis.wgt_crot[1];
        pipe.act_crot_vtcm   = vtcm->vis.act_crot;
        pipe.act_crot_ddr    = act_ddr_alloc;
        pipe.act_all_in_vtcm = all_in_vtcm;
        pipe.out_crot[0]     = out_crot0;
        pipe.out_crot[1]     = out_crot1;
        pipe.bias_buf[0]     = bias0;
        pipe.bias_buf[1]     = bias1;
        pipe.sc_w_eff[0]     = sc0;
        pipe.sc_w_eff[1]     = sc1;
        pipe.sc_w_eff[2]     = sc2;
        pipe.sx_all          = sx_ddr;
        pipe.ddr_work        = ddr_work;
        pipe.ddr_work_stride = ddr_work_stride;
        pipe.Y_mbase         = Y + (size_t)m_base * N_out;
        pipe.bias_f32        = bias;
        pipe.add_res         = add_res;
        pipe.N_out           = N_out;
        pipe.K_full          = K;
        pipe.dtype           = tw->dtype;
        pipe.rs              = rs;
        pipe.n_pairs         = n_pairs;
        pipe.chunk_pairs     = use_udma ? chunk_pairs : n_pairs;
        pipe.n_chunks        = use_udma ? ((n_pairs + chunk_pairs - 1u) / chunk_pairs) : 1u;
        pipe.n_m             = n_m;
        for (uint32_t mi = 0u; mi < n_m; mi++) {
            uint32_t m0 = mi * 32u;
            pipe.mb[mi] = (m0 + 32u <= m_blk) ? 32u : (m_blk - m0);
        }
        pipe.use_udma        = use_udma;
        pipe.use_nop         = use_nop;
        pipe.hmx_err         = Q4_OK;
        pipe.hmx_args[0].p   = &pipe; pipe.hmx_args[0].hslot = 0u;
        pipe.hmx_args[1].p   = &pipe; pipe.hmx_args[1].hslot = 1u;
        uint64_t t_pipe0 = vis_now_us();
        q4_pool_dispatch(sess, vis_hmx_pipe_worker, &pipe);
        if (use_udma) (void)q4_dma_wait_all(dma);
        if (prof) prof->pipe_us += (vis_now_us() - t_pipe0);
        free(act_ddr_alloc);
        if (pipe.hmx_err != Q4_OK) {
            free(rm_pool_ddr);
            return pipe.hmx_err;
        }
    }
    free(rm_pool_ddr);
    (void)w_ddr_buf; (void)w_ddr_cap; (void)row_tmp_base; (void)row_tmp_stride;
    return Q4_OK;
}
#endif /* __hexagon__ */

static int vis_linear(q4_dsp_session_t *sess, q4_vtcm_arena_t *vtcm, q4_dma_ctx_t *dma,
                      const q4_vis_src_t *src, const q4_vis_tensor_desc_t *tw, uint32_t rs,
                      const float *X, const float *bias, float *Y,
                      uint32_t M_rows, uint32_t N_out, uint32_t K,
                      int add_res, uint32_t step_flags,
                      uint8_t *ddr_work, uint32_t ddr_work_stride,
                      float *sx_ddr, float *pad_ddr,
                      uint8_t *w_ddr_buf, size_t w_ddr_cap,
                      float *row_tmp_base, uint32_t row_tmp_stride,
                      vis_prof_t *prof) {
    uint64_t t_lin0 = vis_now_us();
    int rc;
#ifdef __hexagon__
    int hrc = vis_linear_try_hmx_v81(sess, vtcm, dma, src, tw, rs,
                                     X, bias, Y, M_rows, N_out, K, add_res, step_flags,
                                     ddr_work, ddr_work_stride, sx_ddr, pad_ddr,
                                     w_ddr_buf, w_ddr_cap, row_tmp_base, row_tmp_stride, prof);
    if (hrc == Q4_OK) {
        if (prof) prof->lin_us += (vis_now_us() - t_lin0);
        return Q4_OK;
    }
    if (hrc != 1) return hrc; /* Propagate real error (e.g. Q4_ERR_HMX_LOCK / DMA_FAULT) */
#else
    (void)vtcm; (void)dma; (void)step_flags;
    (void)ddr_work; (void)ddr_work_stride; (void)sx_ddr; (void)pad_ddr;
#endif
    rc = vis_linear_strip_ref(sess, src, tw->file_offset, tw->dtype, rs,
                              X, bias, Y, M_rows, 0u, N_out, N_out, K, add_res,
                              w_ddr_buf, w_ddr_cap, row_tmp_base, row_tmp_stride);
    if (prof) prof->lin_us += (vis_now_us() - t_lin0);
    return rc;
}

/* ============================================================================
 * 7. Core Shared 27-Layer ViT Forward Pipeline (DSP Mode D + Host-Ref C11)
 * ========================================================================== */
static int q4_vision_vit_run_core(q4_dsp_session_t *sess,
                                  const q4_vis_src_t *src_in,
                                  const float *patches_in,
                                  uint32_t n_patches, uint32_t pw, uint32_t ph,
                                  uint32_t enc_flags, uint32_t step_flags,
                                  float *emb_out, uint32_t *out_n_tokens,
                                  vis_prof_t *prof_out) {
    if (prof_out) memset(prof_out, 0, sizeof(*prof_out));
    vis_prof_t prof;
    memset(&prof, 0, sizeof(prof));
    if (!src_in || !patches_in || !emb_out) return Q4_ERR_INVALID_ARG;
    if (pw < 2u || ph < 2u || (pw & 1u) != 0u || (ph & 1u) != 0u) return Q4_ERR_INVALID_ARG;
    if ((uint64_t)pw * (uint64_t)ph > 4096ULL) return Q4_ERR_INVALID_ARG;
    const uint32_t N_sp = pw * ph;
    if (N_sp == 0u || n_patches == 0u || n_patches > 4096u) return Q4_ERR_INVALID_ARG;
    const int is_video = (enc_flags & Q4_VIS_ENC_FLAG_VIDEO) ? 1 : 0;
    if (!is_video && n_patches != N_sp) return Q4_ERR_INVALID_ARG;
    if (is_video && (n_patches % N_sp) != 0u) return Q4_ERR_INVALID_ARG;
    const uint32_t nt = is_video ? (n_patches / N_sp) : 1u;
    const uint32_t N  = n_patches;
    const uint32_t nx = pw >> 1;
    const uint32_t ny = ph >> 1;
    const uint32_t M  = nt * nx * ny;
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;

    q4_vtcm_arena_t *vtcm = q4_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_session_dma(sess);

    /* Allocate small aligned DDR bounce buffer for 40-bit VA metadata/small-tensor reads */
    const uint32_t bounce_cap = 256u * 1024u;
    uint8_t *ddr_bounce = (uint8_t *)vis_alloc_aligned(128u, bounce_cap);
    if (!ddr_bounce) return Q4_ERR_INTERNAL;

    q4_vis_src_t src = *src_in;
    src.dma = dma;
    src.ddr_bounce = ddr_bounce;
    src.ddr_bounce_bytes = bounce_cap;
    if (vtcm) {
        if (vtcm->vis.ready) {
            src.vtcm_stage       = vtcm->vis.wgt_raw[0];
            src.vtcm_stage_bytes = vtcm->vis.wgt_raw_bytes;
        } else if (vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf_bytes >= 64u * 1024u) {
            src.vtcm_stage       = vtcm->moe.expert_buf[0];
            src.vtcm_stage_bytes = vtcm->moe.expert_buf_bytes;
        }
    }

    q4_vis_header_t *hdr = (q4_vis_header_t *)vis_alloc_aligned(128u, sizeof(q4_vis_header_t));
    if (!hdr) { free(ddr_bounce); return Q4_ERR_INTERNAL; }

    int rc = vis_read_bytes(&src, 0ULL, hdr, sizeof(*hdr));
    if (rc != Q4_OK) { free(hdr); free(ddr_bounce); return rc; }

    if (hdr->magic != Q4_VIS_MAGIC || hdr->header_bytes != Q4_VIS_HEADER_BYTES ||
        hdr->depth == 0u || hdr->depth > Q4_VIS_DEPTH ||
        hdr->hidden_size == 0u || hdr->hidden_size > 16384u ||
        hdr->num_heads == 0u || hdr->head_dim == 0u || hdr->head_dim > 1024u ||
        (uint64_t)hdr->num_heads * (uint64_t)hdr->head_dim != (uint64_t)hdr->hidden_size ||
        hdr->intermediate_size == 0u || hdr->intermediate_size > 65536u ||
        hdr->patch_size == 0u || hdr->patch_size > 64u ||
        hdr->pos_grid_size == 0u || hdr->pos_grid_size > 4096u ||
        hdr->num_pos_embed == 0u ||
        (uint64_t)hdr->pos_grid_size * (uint64_t)hdr->pos_grid_size != (uint64_t)hdr->num_pos_embed ||
        (uint64_t)hdr->merger_in_size != (uint64_t)hdr->hidden_size * 4ULL ||
        hdr->merger_hidden_size == 0u || hdr->merger_hidden_size > 65536u ||
        hdr->out_hidden_size == 0u || hdr->out_hidden_size > 16384u ||
        hdr->tensor_count == 0ULL || hdr->tensor_count > 512ULL ||
        hdr->tensor_dir_bytes < hdr->tensor_count * (uint64_t)sizeof(q4_vis_tensor_desc_t)) {
        free(hdr); free(ddr_bounce);
        return Q4_ERR_INVALID_ARG;
    }
    if (src.file_bytes == 0ULL) src.file_bytes = hdr->file_bytes;
    if (hdr->tensor_dir_off > src.file_bytes ||
        hdr->tensor_dir_bytes > src.file_bytes - hdr->tensor_dir_off) {
        free(hdr); free(ddr_bounce);
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t depth = hdr->depth;
    const uint32_t D     = hdr->hidden_size;
    const uint32_t H     = hdr->num_heads;
    const uint32_t HD    = hdr->head_dim;
    const uint32_t FFN   = hdr->intermediate_size;
    const uint32_t P     = hdr->patch_size;
    const uint32_t G     = hdr->pos_grid_size;
    const uint32_t MI    = hdr->merger_in_size;
    const uint32_t MH    = hdr->merger_hidden_size;
    const uint32_t DO    = hdr->out_hidden_size;
    const uint32_t K_patch = (is_video ? 6u : 3u) * P * P;
    const float    eps   = (hdr->norm_eps > 0.0f) ? hdr->norm_eps : Q4_VIS_NORM_EPS_DEF;
    const uint32_t tcnt  = (uint32_t)hdr->tensor_count;
    const uint32_t nw    = q4_session_n_workers(sess);

    q4_vis_tensor_desc_t *dir = (q4_vis_tensor_desc_t *)vis_alloc_aligned(128u, (size_t)tcnt * sizeof(*dir));
    if (!dir) { free(hdr); free(ddr_bounce); return Q4_ERR_INTERNAL; }
    rc = vis_read_bytes(&src, hdr->tensor_dir_off, dir, (size_t)tcnt * sizeof(*dir));
    if (rc != Q4_OK) { free(dir); free(hdr); free(ddr_bounce); return rc; }

    /* Allocate 128B-aligned workspace buffers (ZERO large stack arrays!) */
    uint32_t max_k = D;
    if (FFN > max_k) max_k = FFN;
    if (MI  > max_k) max_k = MI;
    if (MH  > max_k) max_k = MH;
    if (K_patch > max_k) max_k = K_patch;
    if (6u * P * P > max_k) max_k = 6u * P * P;
    uint32_t max_vec = 3u * D;
    if (FFN > max_vec) max_vec = FFN;
    if (MH  > max_vec) max_vec = MH;
    if (DO  > max_vec) max_vec = DO;

    const uint32_t row_tmp_stride = (max_k + 31u) & ~31u;
    const uint32_t ddr_work_stride = 128u * 1024u; /* 128 KiB/worker -> holds pre-transposed qt_all! */
    const size_t   w_ddr_cap = 256u * 1024u;

    float   *x         = (float   *)vis_alloc_aligned(128u, (size_t)N * D * sizeof(float));
    float   *hbuf      = (float   *)vis_alloc_aligned(128u, (size_t)N * D * sizeof(float));
    float   *qkv       = (float   *)vis_alloc_aligned(128u, (size_t)N * 3u * D * sizeof(float));
    float   *ffn_buf   = (float   *)vis_alloc_aligned(128u, (size_t)N * FFN * sizeof(float));
    float   *m1        = (float   *)vis_alloc_aligned(128u, (size_t)M * MH * sizeof(float));
    float   *nw_buf    = (float   *)vis_alloc_aligned(128u, (size_t)D * sizeof(float));
    float   *nb_buf    = (float   *)vis_alloc_aligned(128u, (size_t)D * sizeof(float));
    float   *bias_buf  = (float   *)vis_alloc_aligned(128u, (size_t)max_vec * sizeof(float));
    uint8_t *raw1d_tmp = (uint8_t *)vis_alloc_aligned(128u, (size_t)max_vec * 4u + 128u);
    float   *rope_c    = (float   *)vis_alloc_aligned(128u, (size_t)N_sp * (HD >> 1) * sizeof(float));
    float   *rope_s    = (float   *)vis_alloc_aligned(128u, (size_t)N_sp * (HD >> 1) * sizeof(float));
    uint32_t *tx_arr   = (uint32_t *)vis_alloc_aligned(128u, (size_t)N_sp * sizeof(uint32_t));
    uint32_t *ty_arr   = (uint32_t *)vis_alloc_aligned(128u, (size_t)N_sp * sizeof(uint32_t));
    uint8_t *ddr_work  = (uint8_t *)vis_alloc_aligned(128u, (size_t)nw * ddr_work_stride);
    float   *row_tmp   = (float   *)vis_alloc_aligned(128u, (size_t)nw * row_tmp_stride * sizeof(float));
    uint8_t *w_ddr_buf = (uint8_t *)vis_alloc_aligned(128u, w_ddr_cap);
    float   *sx_ddr    = (float   *)vis_alloc_aligned(128u, 12u * 20u * 32u * sizeof(float));
    float   *pad_ddr   = (float   *)vis_alloc_aligned(128u, (size_t)nw * 1024u * sizeof(float));

    if (!x || !hbuf || !qkv || !ffn_buf || !m1 || !nw_buf || !nb_buf || !bias_buf ||
        !raw1d_tmp || !rope_c || !rope_s || !tx_arr || !ty_arr || !ddr_work || !row_tmp ||
        !w_ddr_buf || !sx_ddr || !pad_ddr) {
        rc = Q4_ERR_INTERNAL;
        goto cleanup;
    }

    for (uint32_t ts = 0u; ts < N_sp; ts++) {
        q4_vis_patch_xy(ts, nx, &tx_arr[ts], &ty_arr[ts]);
    }

    /* ---- Stage 1: Conv3D Patch Embedding ([N, K_patch] -> [N, D]) ---- */
    uint64_t t_pp0 = vis_now_us();
    {
        const q4_vis_tensor_desc_t *d_pw = vis_find_tensor(dir, tcnt, Q4_VTID_PATCH_EMBED_W, Q4_VIS_LAYER_GLOBAL);
        const q4_vis_tensor_desc_t *d_pb = vis_find_tensor(dir, tcnt, Q4_VTID_PATCH_EMBED_B, Q4_VIS_LAYER_GLOBAL);
        if (!d_pw || !d_pb || d_pw->ndims != 5u || d_pw->dims[0] != D ||
            d_pw->dims[1] != 3u || (d_pw->dims[2] != 1u && d_pw->dims[2] != 2u) ||
            d_pw->dims[3] != P || d_pw->dims[4] != P) {
            rc = Q4_ERR_INVALID_ARG; goto cleanup;
        }
        const uint32_t pt = d_pw->dims[2];
        if (is_video && pt != 2u) { rc = Q4_ERR_INVALID_ARG; goto cleanup; }
        const uint32_t row_elems = 3u * pt * P * P;
        const uint32_t min_rs = q4_vis_row_bytes(d_pw->dtype, row_elems);
        const uint32_t rs_pw  = d_pw->row_stride_bytes ? d_pw->row_stride_bytes : min_rs;
        if (min_rs == 0u || rs_pw < min_rs ||
            d_pw->file_offset > src.file_bytes ||
            d_pw->byte_size > src.file_bytes - d_pw->file_offset ||
            (uint64_t)D * (uint64_t)rs_pw > d_pw->byte_size) {
            rc = Q4_ERR_INVALID_ARG; goto cleanup;
        }
        rc = vis_load_vec1d(&src, d_pb, D, raw1d_tmp, (size_t)max_vec * 4u, bias_buf);
        if (rc != Q4_OK) goto cleanup;

        float *w_eff = (float *)vis_alloc_aligned(128u, (size_t)D * K_patch * sizeof(float));
        if (!w_eff) { rc = Q4_ERR_INTERNAL; goto cleanup; }
        const uint32_t pp = P * P;
        /* Arm 21b: Bulk-read patch_embed.w in <= 256 KiB strips + 8T unpack/sum (0 per-row uDMA!) */
        if (src.host_ptr) {
            vis_patch_unpack_job_t upj;
            upj.raw_strip      = src.host_ptr + (size_t)d_pw->file_offset;
            upj.w_eff          = w_eff;
            upj.row0           = 0u;
            upj.n_rows         = D;
            upj.dtype          = d_pw->dtype;
            upj.rs_pw          = rs_pw;
            upj.row_elems      = row_elems;
            upj.K_patch        = K_patch;
            upj.pt             = pt;
            upj.pp             = pp;
            upj.is_video       = is_video;
            upj.row_tmp_base   = row_tmp;
            upj.row_tmp_stride = row_tmp_stride;
            q4_pool_dispatch(sess, vis_patch_unpack_worker, &upj);
        } else {
            uint32_t max_rows = (uint32_t)(w_ddr_cap / rs_pw);
            if (max_rows == 0u) max_rows = 1u;
            uint8_t *strip_alloc = NULL;
            uint8_t *strip_buf = w_ddr_buf;
            if ((size_t)rs_pw > w_ddr_cap) {
                strip_alloc = (uint8_t *)vis_alloc_aligned(128u, (size_t)rs_pw + 128u);
                if (!strip_alloc) { free(w_eff); rc = Q4_ERR_INTERNAL; goto cleanup; }
                strip_buf = strip_alloc;
            }
            for (uint32_t o0 = 0u; o0 < D; o0 += max_rows) {
                uint32_t oc = (o0 + max_rows <= D) ? max_rows : (D - o0);
                rc = vis_read_bytes(&src, d_pw->file_offset + (uint64_t)o0 * rs_pw,
                                    strip_buf, (size_t)oc * rs_pw);
                if (rc != Q4_OK) { free(strip_alloc); free(w_eff); goto cleanup; }
                vis_patch_unpack_job_t upj;
                upj.raw_strip      = strip_buf;
                upj.w_eff          = w_eff;
                upj.row0           = o0;
                upj.n_rows         = oc;
                upj.dtype          = d_pw->dtype;
                upj.rs_pw          = rs_pw;
                upj.row_elems      = row_elems;
                upj.K_patch        = K_patch;
                upj.pt             = pt;
                upj.pp             = pp;
                upj.is_video       = is_video;
                upj.row_tmp_base   = row_tmp;
                upj.row_tmp_stride = row_tmp_stride;
                q4_pool_dispatch(sess, vis_patch_unpack_worker, &upj);
            }
            free(strip_alloc);
        }

        vis_lin_ref_job_t pj;
        pj.X              = patches_in;
        pj.W_raw          = (const uint8_t *)w_eff;
        pj.bias           = bias_buf;
        pj.Y              = x;
        pj.M_rows         = N;
        pj.n_strip        = D;
        pj.K              = K_patch;
        pj.N_out          = D;
        pj.dtype          = Q4_VDT_F32;
        pj.rs             = K_patch * (uint32_t)sizeof(float);
        pj.add_res        = 0;
        pj.row_tmp_base   = row_tmp;
        pj.row_tmp_stride = row_tmp_stride;
        q4_pool_dispatch(sess, vis_lin_ref_worker, &pj);
        free(w_eff);
    }

    /* ---- Stage 2: GxG (48x48) Bilinear pos_embed (Arm 21b: unique y-strip bulk load + 8T!) ---- */
    {
        const q4_vis_tensor_desc_t *d_pe = vis_find_tensor(dir, tcnt, Q4_VTID_POS_EMBED_W, Q4_VIS_LAYER_GLOBAL);
        uint32_t pe_rs = 0u;
        if (!vis_check_mat2d(d_pe, G * G, D, src.file_bytes, &pe_rs)) {
            rc = Q4_ERR_INVALID_ARG; goto cleanup;
        }
        const size_t strip_b = (size_t)G * pe_rs;
        const double sfx = (pw > 1u && G > 1u) ? ((double)(pw - 1u) / (double)(G - 1u)) : ((double)pw / (double)G);
        const double sfy = (ph > 1u && G > 1u) ? ((double)(ph - 1u) / (double)(G - 1u)) : ((double)ph / (double)G);
        const uint32_t D_al = (D + 31u) & ~31u;
        const int can_8t_ws = ((size_t)4u * D_al * sizeof(float) <= (size_t)ddr_work_stride);

        if (src.host_ptr && can_8t_ws) {
            vis_pos_embed_job_t pej;
            pej.pe_base         = src.host_ptr + (size_t)d_pe->file_offset;
            pej.y_slot          = NULL;
            pej.strip_b         = strip_b;
            pej.pe_rs           = pe_rs;
            pej.dtype           = d_pe->dtype;
            pej.G               = G;
            pej.D               = D;
            pej.N_sp            = N_sp;
            pej.nt              = nt;
            pej.tx_arr          = tx_arr;
            pej.ty_arr          = ty_arr;
            pej.sfx             = sfx;
            pej.sfy             = sfy;
            pej.x               = x;
            pej.ddr_work        = ddr_work;
            pej.ddr_work_stride = ddr_work_stride;
            q4_pool_dispatch(sess, vis_pos_embed_worker, &pej);
        } else {
            /* Deduplicate unique y strips referenced by 2x2 merge-order tiles (fixes 40ms thrash!) */
            int32_t *y_slot = (int32_t *)malloc((size_t)G * sizeof(int32_t));
            if (!y_slot) { rc = Q4_ERR_INTERNAL; goto cleanup; }
            for (uint32_t y = 0u; y < G; y++) y_slot[y] = -1;
            for (uint32_t ts = 0u; ts < N_sp; ts++) {
                double fy = (double)ty_arr[ts] / sfy;
                int y0 = (int)floor(fy); if (y0 < 0) y0 = 0; if (y0 >= (int)G) y0 = (int)G - 1;
                int y1 = (y0 + 1 < (int)G) ? (y0 + 1) : ((int)G - 1);
                y_slot[y0] = 1;
                y_slot[y1] = 1;
            }
            uint32_t n_uniq_y = 0u;
            for (uint32_t y = 0u; y < G; y++) {
                if (y_slot[y] > 0) y_slot[y] = (int32_t)(n_uniq_y++);
            }
            const size_t cache_bytes = (size_t)n_uniq_y * strip_b;
            uint8_t *pe_cache = (can_8t_ws && cache_bytes <= 16u * 1024u * 1024u)
                ? (uint8_t *)vis_alloc_aligned(128u, cache_bytes + 128u) : NULL;
            if (pe_cache) {
                /* Coalesce contiguous unique y-strips into single bulk vis_read_bytes calls! */
                uint32_t y = 0u;
                while (y < G) {
                    if (y_slot[y] < 0) { y++; continue; }
                    uint32_t y_end = y + 1u;
                    while (y_end < G && y_slot[y_end] == y_slot[y_end - 1u] + 1) y_end++;
                    rc = vis_read_bytes(&src, d_pe->file_offset + (uint64_t)y * strip_b,
                                        pe_cache + (size_t)(uint32_t)y_slot[y] * strip_b,
                                        (size_t)(y_end - y) * strip_b);
                    if (rc != Q4_OK) { free(pe_cache); free(y_slot); goto cleanup; }
                    y = y_end;
                }
                vis_pos_embed_job_t pej;
                pej.pe_base         = pe_cache;
                pej.y_slot          = y_slot;
                pej.strip_b         = strip_b;
                pej.pe_rs           = pe_rs;
                pej.dtype           = d_pe->dtype;
                pej.G               = G;
                pej.D               = D;
                pej.N_sp            = N_sp;
                pej.nt              = nt;
                pej.tx_arr          = tx_arr;
                pej.ty_arr          = ty_arr;
                pej.sfx             = sfx;
                pej.sfy             = sfy;
                pej.x               = x;
                pej.ddr_work        = ddr_work;
                pej.ddr_work_stride = ddr_work_stride;
                q4_pool_dispatch(sess, vis_pos_embed_worker, &pej);
                free(pe_cache);
                free(y_slot);
            } else {
                free(y_slot);
                /* Low-memory streaming fallback */
                float   *r00 = (float   *)vis_alloc_aligned(128u, (size_t)D * sizeof(float));
                float   *r01 = (float   *)vis_alloc_aligned(128u, (size_t)D * sizeof(float));
                float   *r10 = (float   *)vis_alloc_aligned(128u, (size_t)D * sizeof(float));
                float   *r11 = (float   *)vis_alloc_aligned(128u, (size_t)D * sizeof(float));
                uint8_t *ys0 = (uint8_t *)vis_alloc_aligned(128u, strip_b + 128u);
                uint8_t *ys1 = (uint8_t *)vis_alloc_aligned(128u, strip_b + 128u);
                if (!r00 || !r01 || !r10 || !r11 || !ys0 || !ys1) {
                    free(r00); free(r01); free(r10); free(r11); free(ys0); free(ys1);
                    rc = Q4_ERR_INTERNAL; goto cleanup;
                }
                int cached_y0 = -1, cached_y1 = -1;
                for (uint32_t ts = 0u; ts < N_sp; ts++) {
                    double fy = (double)ty_arr[ts] / sfy;
                    double fx = (double)tx_arr[ts] / sfx;
                    int y0 = (int)floor(fy); if (y0 < 0) y0 = 0; if (y0 >= (int)G) y0 = (int)G - 1;
                    int x0 = (int)floor(fx); if (x0 < 0) x0 = 0; if (x0 >= (int)G) x0 = (int)G - 1;
                    int y1 = (y0 + 1 < (int)G) ? (y0 + 1) : ((int)G - 1);
                    int x1 = (x0 + 1 < (int)G) ? (x0 + 1) : ((int)G - 1);
                    double dy = fy - (double)y0; if (dy < 0.0) dy = 0.0; if (dy > 1.0) dy = 1.0;
                    double dx = fx - (double)x0; if (dx < 0.0) dx = 0.0; if (dx > 1.0) dx = 1.0;
                    float w00 = (float)((1.0 - dy) * (1.0 - dx));
                    float w01 = (float)((1.0 - dy) * dx);
                    float w10 = (float)(dy * (1.0 - dx));
                    float w11 = (float)(dy * dx);
                    if (cached_y0 != y0) {
                        if (vis_read_bytes(&src, d_pe->file_offset + (uint64_t)(uint32_t)y0 * strip_b,
                                           ys0, strip_b) != Q4_OK) {
                            free(r00); free(r01); free(r10); free(r11); free(ys0); free(ys1);
                            rc = Q4_ERR_DMA_FAULT; goto cleanup;
                        }
                        cached_y0 = y0;
                    }
                    const uint8_t *ys1_ptr = ys0;
                    if (y1 != y0) {
                        if (cached_y1 != y1) {
                            if (vis_read_bytes(&src, d_pe->file_offset + (uint64_t)(uint32_t)y1 * strip_b,
                                               ys1, strip_b) != Q4_OK) {
                                free(r00); free(r01); free(r10); free(r11); free(ys0); free(ys1);
                                rc = Q4_ERR_DMA_FAULT; goto cleanup;
                            }
                            cached_y1 = y1;
                        }
                        ys1_ptr = ys1;
                    }
                    (void)vis_unpack_vec_f32(d_pe->dtype, ys0     + (size_t)(uint32_t)x0 * pe_rs, D, r00);
                    (void)vis_unpack_vec_f32(d_pe->dtype, ys0     + (size_t)(uint32_t)x1 * pe_rs, D, r01);
                    (void)vis_unpack_vec_f32(d_pe->dtype, ys1_ptr + (size_t)(uint32_t)x0 * pe_rs, D, r10);
                    (void)vis_unpack_vec_f32(d_pe->dtype, ys1_ptr + (size_t)(uint32_t)x1 * pe_rs, D, r11);
                    for (uint32_t ti = 0u; ti < nt; ti++) {
                        float *xt = x + (size_t)(ti * N_sp + ts) * D;
                        for (uint32_t d = 0u; d < D; d++) {
                            xt[d] += w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d];
                        }
                    }
                }
                free(r00); free(r01); free(r10); free(r11); free(ys0); free(ys1);
            }
        }
    }

    /* ---- Stage 3: Precompute 2D ViT NeoX Split-Half RoPE in 8T parallel ---- */
    {
        const uint32_t half = HD >> 1;
        const uint32_t quarter = HD >> 2;
        const double theta = (hdr->rope_theta > 0.0f) ? (double)hdr->rope_theta : 10000.0;
        double inv_f[32];
        if (quarter == 0u || quarter > 32u) { rc = Q4_ERR_INVALID_ARG; goto cleanup; }
        for (uint32_t m = 0u; m < quarter; m++) {
            inv_f[m] = pow(theta, -2.0 * (double)m / (double)half);
        }
        vis_rope_precomp_job_t rpj = { tx_arr, ty_arr, inv_f, rope_c, rope_s, N_sp, half, quarter };
        q4_pool_dispatch(sess, vis_rope_precomp_worker, &rpj);
    }

    /* ---- Stage 4: depth (27) Transformer Blocks ---- */
    prof.pp_us += (vis_now_us() - t_pp0);
    const float attn_scale = 1.0f / sqrtf((float)HD);
    for (uint32_t L = 0u; L < depth; L++) {
        uint16_t lid = (uint16_t)L;
        const q4_vis_tensor_desc_t *n1w  = vis_find_tensor(dir, tcnt, Q4_VTID_BLK_NORM1_W,     lid);
        const q4_vis_tensor_desc_t *n1b  = vis_find_tensor(dir, tcnt, Q4_VTID_BLK_NORM1_B,     lid);
        const q4_vis_tensor_desc_t *qkvw = vis_find_tensor(dir, tcnt, Q4_VTID_BLK_ATTN_QKV_W,  lid);
        const q4_vis_tensor_desc_t *qkvb = vis_find_tensor(dir, tcnt, Q4_VTID_BLK_ATTN_QKV_B,  lid);
        const q4_vis_tensor_desc_t *prjw = vis_find_tensor(dir, tcnt, Q4_VTID_BLK_ATTN_PROJ_W, lid);
        const q4_vis_tensor_desc_t *prjb = vis_find_tensor(dir, tcnt, Q4_VTID_BLK_ATTN_PROJ_B, lid);
        const q4_vis_tensor_desc_t *n2w  = vis_find_tensor(dir, tcnt, Q4_VTID_BLK_NORM2_W,     lid);
        const q4_vis_tensor_desc_t *n2b  = vis_find_tensor(dir, tcnt, Q4_VTID_BLK_NORM2_B,     lid);
        const q4_vis_tensor_desc_t *fc1w = vis_find_tensor(dir, tcnt, Q4_VTID_BLK_MLP_FC1_W,   lid);
        const q4_vis_tensor_desc_t *fc1b = vis_find_tensor(dir, tcnt, Q4_VTID_BLK_MLP_FC1_B,   lid);
        const q4_vis_tensor_desc_t *fc2w = vis_find_tensor(dir, tcnt, Q4_VTID_BLK_MLP_FC2_W,   lid);
        const q4_vis_tensor_desc_t *fc2b = vis_find_tensor(dir, tcnt, Q4_VTID_BLK_MLP_FC2_B,   lid);

        uint32_t rs_qkv = 0u, rs_prj = 0u, rs_fc1 = 0u, rs_fc2 = 0u;
        if (!vis_check_mat2d(qkvw, 3u * D, D, src.file_bytes, &rs_qkv) ||
            !vis_check_mat2d(prjw, D, D,      src.file_bytes, &rs_prj) ||
            !vis_check_mat2d(fc1w, FFN, D,    src.file_bytes, &rs_fc1) ||
            !vis_check_mat2d(fc2w, D, FFN,    src.file_bytes, &rs_fc2)) {
            rc = Q4_ERR_INVALID_ARG; goto cleanup;
        }

        /* 4a. Norm 1 + QKV Projection */
        rc = vis_load_vec1d(&src, n1w, D, raw1d_tmp, (size_t)max_vec * 4u, nw_buf);
        if (rc != Q4_OK) goto cleanup;
        rc = vis_load_vec1d(&src, n1b, D, raw1d_tmp, (size_t)max_vec * 4u, nb_buf);
        if (rc != Q4_OK) goto cleanup;
        uint64_t t_lgr0 = vis_now_us();
        vis_ln_job_t ln1 = { x, nw_buf, nb_buf, hbuf, N, D, eps, use_ref };
        q4_pool_dispatch(sess, vis_ln_worker, &ln1);
        prof.lgr_us += (vis_now_us() - t_lgr0);

        rc = vis_load_vec1d(&src, qkvb, 3u * D, raw1d_tmp, (size_t)max_vec * 4u, bias_buf);
        if (rc != Q4_OK) goto cleanup;
        rc = vis_linear(sess, vtcm, dma, &src, qkvw, rs_qkv, hbuf, bias_buf, qkv,
                        N, 3u * D, D, 0, step_flags, ddr_work, ddr_work_stride,
                        sx_ddr, pad_ddr, w_ddr_buf, w_ddr_cap, row_tmp, row_tmp_stride, &prof);
        if (rc != Q4_OK) goto cleanup;

        /* 4b. 2D NeoX RoPE on contiguous Q | K */
        t_lgr0 = vis_now_us();
        vis_rope_job_t rj = { qkv, rope_c, rope_s, N, N_sp, D, H, HD, use_ref };
        q4_pool_dispatch(sess, vis_rope_worker, &rj);
        prof.lgr_us += (vis_now_us() - t_lgr0);

        /* 4c. Global Bidirectional FlashAttention (per temporal frame span of N_sp tokens) */
        uint64_t t_att0 = vis_now_us();
        vis_attn_job_t aj;
        aj.qkv             = qkv;
        aj.out             = hbuf;
        aj.N_sp            = N_sp;
        aj.nt              = nt;
        aj.D               = D;
        aj.H               = H;
        aj.HD              = HD;
        aj.scale           = attn_scale;
        aj.use_ref         = use_ref;
        aj.vtcm_attn       = (vtcm && vtcm->vis.ready) ? vtcm->vis.attn_tile : NULL;
        aj.ddr_work        = ddr_work;
        aj.ddr_work_stride = ddr_work_stride;
        q4_pool_dispatch(sess, vis_attn_worker, &aj);
        prof.attn_us += (vis_now_us() - t_att0);

        /* 4d. Attn Output Projection + Residual */
        rc = vis_load_vec1d(&src, prjb, D, raw1d_tmp, (size_t)max_vec * 4u, bias_buf);
        if (rc != Q4_OK) goto cleanup;
        rc = vis_linear(sess, vtcm, dma, &src, prjw, rs_prj, hbuf, bias_buf, x,
                        N, D, D, 1, step_flags, ddr_work, ddr_work_stride,
                        sx_ddr, pad_ddr, w_ddr_buf, w_ddr_cap, row_tmp, row_tmp_stride, &prof);
        if (rc != Q4_OK) goto cleanup;

        /* 4e. Norm 2 + MLP FC1 + gelu_pytorch_tanh (blocks 0..26 ALWAYS tanh-GELU!) */
        rc = vis_load_vec1d(&src, n2w, D, raw1d_tmp, (size_t)max_vec * 4u, nw_buf);
        if (rc != Q4_OK) goto cleanup;
        rc = vis_load_vec1d(&src, n2b, D, raw1d_tmp, (size_t)max_vec * 4u, nb_buf);
        if (rc != Q4_OK) goto cleanup;
        t_lgr0 = vis_now_us();
        vis_ln_job_t ln2 = { x, nw_buf, nb_buf, hbuf, N, D, eps, use_ref };
        q4_pool_dispatch(sess, vis_ln_worker, &ln2);
        prof.lgr_us += (vis_now_us() - t_lgr0);

        rc = vis_load_vec1d(&src, fc1b, FFN, raw1d_tmp, (size_t)max_vec * 4u, bias_buf);
        if (rc != Q4_OK) goto cleanup;
        rc = vis_linear(sess, vtcm, dma, &src, fc1w, rs_fc1, hbuf, bias_buf, ffn_buf,
                        N, FFN, D, 0, step_flags, ddr_work, ddr_work_stride,
                        sx_ddr, pad_ddr, w_ddr_buf, w_ddr_cap, row_tmp, row_tmp_stride, &prof);
        if (rc != Q4_OK) goto cleanup;

        t_lgr0 = vis_now_us();
        vis_gelu_job_t gj = { ffn_buf, N * FFN, 1, use_ref };
        q4_pool_dispatch(sess, vis_gelu_worker, &gj);
        prof.lgr_us += (vis_now_us() - t_lgr0);

        /* 4f. MLP FC2 (K=4304 -> 4352 zero-padded HMX croton!) + Residual */
        rc = vis_load_vec1d(&src, fc2b, D, raw1d_tmp, (size_t)max_vec * 4u, bias_buf);
        if (rc != Q4_OK) goto cleanup;
        rc = vis_linear(sess, vtcm, dma, &src, fc2w, rs_fc2, ffn_buf, bias_buf, x,
                        N, D, FFN, 1, step_flags, ddr_work, ddr_work_stride,
                        sx_ddr, pad_ddr, w_ddr_buf, w_ddr_cap, row_tmp, row_tmp_stride, &prof);
        if (rc != Q4_OK) goto cleanup;
    }

    /* ---- Stage 5: PRE-MERGE LayerNorm [D] -> zero-copy [M, 4*D] -> Merger MLP ---- */
    {
        const q4_vis_tensor_desc_t *mnw = vis_find_tensor(dir, tcnt, Q4_VTID_MERGER_NORM_W, Q4_VIS_LAYER_GLOBAL);
        const q4_vis_tensor_desc_t *mnb = vis_find_tensor(dir, tcnt, Q4_VTID_MERGER_NORM_B, Q4_VIS_LAYER_GLOBAL);
        const q4_vis_tensor_desc_t *m1w = vis_find_tensor(dir, tcnt, Q4_VTID_MERGER_FC1_W,  Q4_VIS_LAYER_GLOBAL);
        const q4_vis_tensor_desc_t *m1b = vis_find_tensor(dir, tcnt, Q4_VTID_MERGER_FC1_B,  Q4_VIS_LAYER_GLOBAL);
        const q4_vis_tensor_desc_t *m2w = vis_find_tensor(dir, tcnt, Q4_VTID_MERGER_FC2_W,  Q4_VIS_LAYER_GLOBAL);
        const q4_vis_tensor_desc_t *m2b = vis_find_tensor(dir, tcnt, Q4_VTID_MERGER_FC2_B,  Q4_VIS_LAYER_GLOBAL);
        uint32_t rs_m1 = 0u, rs_m2 = 0u;
        if (!vis_check_mat2d(m1w, MH, MI, src.file_bytes, &rs_m1) ||
            !vis_check_mat2d(m2w, DO, MH, src.file_bytes, &rs_m2)) {
            rc = Q4_ERR_INVALID_ARG; goto cleanup;
        }
        rc = vis_load_vec1d(&src, mnw, D, raw1d_tmp, (size_t)max_vec * 4u, nw_buf);
        if (rc != Q4_OK) goto cleanup;
        rc = vis_load_vec1d(&src, mnb, D, raw1d_tmp, (size_t)max_vec * 4u, nb_buf);
        if (rc != Q4_OK) goto cleanup;
        /* PRE-MERGE LayerNorm over [N, D=1152]! */
        uint64_t t_lgr0 = vis_now_us();
        vis_ln_job_t lnm = { x, nw_buf, nb_buf, hbuf, N, D, eps, use_ref };
        q4_pool_dispatch(sess, vis_ln_worker, &lnm);
        prof.lgr_us += (vis_now_us() - t_lgr0);

        /* Zero-copy reshape hbuf [N, 1152] -> [M, 4608] -> merger.fc1 */
        rc = vis_load_vec1d(&src, m1b, MH, raw1d_tmp, (size_t)max_vec * 4u, bias_buf);
        if (rc != Q4_OK) goto cleanup;
        rc = vis_linear(sess, vtcm, dma, &src, m1w, rs_m1, hbuf, bias_buf, m1,
                        M, MH, MI, 0, step_flags, ddr_work, ddr_work_stride,
                        sx_ddr, pad_ddr, w_ddr_buf, w_ddr_cap, row_tmp, row_tmp_stride, &prof);
        if (rc != Q4_OK) goto cleanup;

        /* Merger GELU: default exact erf GELU (bit 1 == 0), gelu_pytorch_tanh when bit 1 set! */
        const int merger_tanh = (enc_flags & Q4_VIS_ENC_FLAG_GELU_TANH) ? 1 : 0;
        t_lgr0 = vis_now_us();
        vis_gelu_job_t mgj = { m1, M * MH, merger_tanh, use_ref };
        q4_pool_dispatch(sess, vis_gelu_worker, &mgj);
        prof.lgr_us += (vis_now_us() - t_lgr0);

        /* merger.fc2 -> emb_out [M, 2048] */
        rc = vis_load_vec1d(&src, m2b, DO, raw1d_tmp, (size_t)max_vec * 4u, bias_buf);
        if (rc != Q4_OK) goto cleanup;
        rc = vis_linear(sess, vtcm, dma, &src, m2w, rs_m2, m1, bias_buf, emb_out,
                        M, DO, MH, 0, step_flags, ddr_work, ddr_work_stride,
                        sx_ddr, pad_ddr, w_ddr_buf, w_ddr_cap, row_tmp, row_tmp_stride, &prof);
        if (rc != Q4_OK) goto cleanup;
    }

    if (out_n_tokens) *out_n_tokens = M;
    if (prof_out)     *prof_out     = prof;
    rc = Q4_OK;

cleanup:
    free(pad_ddr); free(sx_ddr); free(w_ddr_buf); free(row_tmp); free(ddr_work);
    free(ty_arr); free(tx_arr); free(rope_s); free(rope_c);
    free(raw1d_tmp); free(bias_buf); free(nb_buf); free(nw_buf);
    free(m1); free(ffn_buf); free(qkv); free(hbuf); free(x);
    free(dir); free(hdr); free(ddr_bounce);
    return rc;
}

/* ============================================================================
 * 8. Public Entrypoints (DSP Q4_OP_VISION_VIT_ENCODE + Host-Ref C11 API)
 * ========================================================================== */
int q4_vision_vit_encode(q4_dsp_session_t *sess, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!cmd || !cpl) return Q4_ERR_INVALID_ARG;
    if (!cmd->embd_in_vaddr || !cmd->hidden_out_vaddr || !cmd->aux_vaddr) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t n_patches  = (uint32_t)cmd->arg[0];
    const uint32_t pw         = (uint32_t)cmd->arg[1];
    const uint32_t ph         = (uint32_t)cmd->arg[2];
    const uint32_t enc_flags  = (uint32_t)cmd->arg[3];
    const uint64_t file_bytes = cmd->arg[4];

    q4_vis_src_t src;
    memset(&src, 0, sizeof(src));
    src.base_va    = cmd->aux_vaddr;
    src.file_bytes = file_bytes;
#ifdef __hexagon__
    if (!q4_va_is_ext40(cmd->aux_vaddr)) {
        src.host_ptr = (const uint8_t *)(uintptr_t)cmd->aux_vaddr;
    }
#else
    src.host_ptr = (const uint8_t *)(uintptr_t)cmd->aux_vaddr;
#endif

    const float *patches_in = (const float *)(uintptr_t)cmd->embd_in_vaddr;
    float       *emb_out    = (float       *)(uintptr_t)cmd->hidden_out_vaddr;
    uint32_t     n_out      = 0u;
    vis_prof_t   prof;
    memset(&prof, 0, sizeof(prof));
    int rc = q4_vision_vit_run_core(sess, &src, patches_in, n_patches, pw, ph,
                                    enc_flags, cmd->flags, emb_out, &n_out, &prof);
    if (rc == Q4_OK) {
        cpl->n_out      = n_out;
        cpl->out_val[0] = (uint64_t)n_out;
        cpl->out_val[1] = ((uint64_t)(uint32_t)prof.lin_us  << 32) | (uint64_t)(uint32_t)prof.attn_us;
        cpl->out_val[2] = ((uint64_t)(uint32_t)prof.pipe_us << 32) | (uint64_t)(uint32_t)prof.act_us;
        cpl->out_val[3] = ((uint64_t)(uint32_t)prof.lgr_us  << 32) | (uint64_t)(uint32_t)prof.pp_us;
    }
    return rc;
}

int q4_vision_vit_encode_ref(const void *q4v_base, size_t q4v_bytes,
                             const float *patches_in, uint32_t n_patches,
                             uint32_t pw, uint32_t ph, uint32_t enc_flags,
                             uint32_t step_flags, float *emb_out,
                             uint32_t *out_n_tokens) {
    if (!q4v_base || q4v_bytes < sizeof(q4_vis_header_t) || !patches_in || !emb_out) {
        return Q4_ERR_INVALID_ARG;
    }
    q4_vis_src_t src;
    memset(&src, 0, sizeof(src));
    src.base_va    = (uint64_t)(uintptr_t)q4v_base;
    src.host_ptr   = (const uint8_t *)q4v_base;
    src.file_bytes = (uint64_t)q4v_bytes;
    return q4_vision_vit_run_core(NULL, &src, patches_in, n_patches, pw, ph,
                                  enc_flags, step_flags | Q4_STEP_FLAG_REF_C_KERNELS,
                                  emb_out, out_n_tokens, NULL);
}
