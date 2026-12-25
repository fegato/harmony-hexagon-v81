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
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
extern void *memalign(size_t alignment, size_t size);
typedef HVX_Vector __attribute__((aligned(1))) vis_hvx_u_t;
#endif

static void *vis_alloc_aligned_uninit(size_t align, size_t bytes) {
    if (bytes == 0u) bytes = align;
    size_t sz = (bytes + align - 1u) & ~(align - 1u);
#ifdef __hexagon__
    return memalign(align, sz);
#else
    void *p = NULL;
    if (posix_memalign(&p, align, sz) != 0) return NULL;
    return p;
#endif
}

static void *vis_alloc_aligned(size_t align, size_t bytes) {
    if (bytes == 0u) bytes = align;
    size_t sz = (bytes + align - 1u) & ~(align - 1u);
    void *p = vis_alloc_aligned_uninit(align, sz);
    if (p) memset(p, 0, sz);
    return p;
}

#ifdef __hexagon__
/* Allocate [bytes] aligned to [align] inside [*cur .. end) without crossing any 4 MiB TLB page
 * boundary when guard_4mb != 0 (SM8850 NG-HW-4MB-PAGE safety for all HMX buffers!). */
static inline uint8_t *vis_vtcm_bump(uint8_t **cur, uint8_t *end,
                                     size_t bytes, size_t align, int guard_4mb) {
    uintptr_t raw = (uintptr_t)(*cur);
    uintptr_t p = (raw + (uintptr_t)(align - 1u)) & ~(uintptr_t)(align - 1u);
    if (p < raw) return NULL;
    if (guard_4mb && bytes > 0u) {
        const uintptr_t page_mask = (uintptr_t)0x3FFFFFu;
        const size_t tail_guard = 8192u;
        if (bytes > (size_t)0x400000u - tail_guard) return NULL;
        const uintptr_t next_page = (p & ~page_mask) + (uintptr_t)0x400000u;
        if (next_page < p || p + bytes < p || p + bytes + tail_guard < p) return NULL;
        if (p + bytes + tail_guard > next_page) {
            p = (next_page + (uintptr_t)(align - 1u)) & ~(uintptr_t)(align - 1u);
            if (p < next_page) return NULL;
        }
    }
    if (p + bytes > (uintptr_t)end || p + bytes < p) return NULL;
    *cur = (uint8_t *)(p + bytes);
    return (uint8_t *)p;
}
#endif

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
        case Q4_VDT_F16: {
            uint32_t i = 0u;
#ifdef __hexagon__
            const uint32_t n64 = n_elems & ~63u;
            if (n64 > 0u) {
                q4_hvx_f16_to_f32_v81((const uint16_t *)raw, dst, n64);
                i = n64;
            }
#endif
            for (; i < n_elems; i++) {
                dst[i] = q4_f16_to_f32_bits(vis_rd_u16(raw + (size_t)i * 2u));
            }
            return Q4_OK;
        }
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
    if (!src || !td || td->ndims != 1u || td->dims[0] != n_elems) return Q4_ERR_INVALID_ARG;
    uint32_t rb = q4_vis_row_bytes(td->dtype, n_elems);
    if (rb == 0u || (uint64_t)rb > td->byte_size || rb > raw_cap) return Q4_ERR_INVALID_ARG;
    int rc = vis_read_bytes(src, td->file_offset, raw_tmp, rb);
    if (rc != Q4_OK) return rc;
    return vis_unpack_vec_f32(td->dtype, raw_tmp, n_elems, dst);
}

/* Coalesce adjacent 1D norm weight+bias pairs into ONE uDMA/read when within 256 B in .q4v! */
static int vis_load_vec1d_pair(const q4_vis_src_t *src,
                               const q4_vis_tensor_desc_t *t0,
                               const q4_vis_tensor_desc_t *t1,
                               uint32_t n_elems, uint8_t *raw_tmp, size_t raw_cap,
                               float *dst0, float *dst1) {
    if (!src || !t0 || !t1 || t0->ndims != 1u || t1->ndims != 1u ||
        t0->dims[0] != n_elems || t1->dims[0] != n_elems) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t rb0 = q4_vis_row_bytes(t0->dtype, n_elems);
    const uint32_t rb1 = q4_vis_row_bytes(t1->dtype, n_elems);
    if (rb0 == 0u || rb1 == 0u || (uint64_t)rb0 > t0->byte_size || (uint64_t)rb1 > t1->byte_size) {
        return Q4_ERR_INVALID_ARG;
    }
    if (!src->host_ptr &&
        t0->file_offset <= UINT64_MAX - (uint64_t)rb0 &&
        t1->file_offset >= t0->file_offset + (uint64_t)rb0) {
        const uint64_t gap = t1->file_offset - t0->file_offset;
        if (gap <= (uint64_t)rb0 + 256ULL &&
            gap <= UINT64_MAX - (uint64_t)rb1) {
            const uint64_t span = gap + (uint64_t)rb1;
            if (span <= (uint64_t)raw_cap) {
                int rc = vis_read_bytes(src, t0->file_offset, raw_tmp, (size_t)span);
                if (rc != Q4_OK) return rc;
                rc = vis_unpack_vec_f32(t0->dtype, raw_tmp, n_elems, dst0);
                if (rc != Q4_OK) return rc;
                return vis_unpack_vec_f32(t1->dtype, raw_tmp + (size_t)gap, n_elems, dst1);
            }
        }
    }
    int rc = vis_load_vec1d(src, t0, n_elems, raw_tmp, raw_cap, dst0);
    if (rc != Q4_OK) return rc;
    return vis_load_vec1d(src, t1, n_elems, raw_tmp, raw_cap, dst1);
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
#ifdef __hexagon__
            if ((D & 31u) == 0u && (((uintptr_t)xt) & 127u) == 0u) {
                q4_hvx_vec_axpy_f32_v81(xt, r00, w00, D);
                q4_hvx_vec_axpy_f32_v81(xt, r01, w01, D);
                q4_hvx_vec_axpy_f32_v81(xt, r10, w10, D);
                q4_hvx_vec_axpy_f32_v81(xt, r11, w11, D);
                continue;
            }
#endif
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
typedef struct __attribute__((aligned(64))) {
    uint32_t go_seq   __attribute__((aligned(64)));
    uint32_t done_cnt __attribute__((aligned(64)));
} vis_barrier_t;

static inline void vis_barrier_sync(vis_barrier_t *b, uint32_t wid, uint32_t n_other,
                                    uint32_t *seq_io) {
    uint32_t s = ++(*seq_io);
    if (wid == 0u) {
        const uint32_t need = s * n_other;
        while (__atomic_load_n(&b->done_cnt, __ATOMIC_ACQUIRE) < need) {
            __asm__ volatile("pause(#4)" ::: "memory");
        }
        __atomic_store_n(&b->go_seq, s, __ATOMIC_RELEASE);
    } else {
        (void)__atomic_fetch_add(&b->done_cnt, 1u, __ATOMIC_RELEASE);
        while (__atomic_load_n(&b->go_seq, __ATOMIC_ACQUIRE) < s) {
            __asm__ volatile("pause(#4)" ::: "memory");
        }
    }
}
#endif

/* ============================================================================
 * 4. Exact Portable + HMX FP16 / HVX Global Bidirectional FlashAttention
 *    - Primary (Hexagon v81/v79/v85 when vis_hmx_hf_selftest passes):
 *      FP16 Deep-HMX Q@K^T + direct interleaved vlut16 exp2_f16_le0_x2 softmax
 *      (ZERO unpack/repack on S/P crotons, exact power-of-2 scale folding,
 *      2-head ping-pong across disjoint 4 MiB VTCM banks for N_sp <= 1024,
 *      online BQ=256/BK=512 FP32-O tiled FlashAttention for 1024 < N_sp <= 4096).
 *    - Fallback (when HMX FP16 unavailable/sim-zeroed):
 *      Zero-spill VTCM-resident HVX72 (1,008 KiB/worker -> O in VTCM up to
 *      N_sp=2048 + 2-strip Q-tiling up to N_sp=4096, ZERO malloc/free!).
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
    uint8_t     *vtcm_base;       /* Full overlay_base (8,096 KiB -> 1,008 KiB/worker!) or attn_tile */
    uint32_t     vtcm_slot_bytes; /* Bytes per worker slice (>= 128 KiB, up to 1,008 KiB!) */
    uint8_t     *ddr_work;        /* Per-worker 128B-aligned DDR scratch (256 KiB/worker) */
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
/* 16-entry piecewise-linear vlut16 table for exact nonpositive FP16 2^x (x <= 0, max_rel 0.088%). */
static const int16_t g_vis_exp2_f16_le0_lut16[64] __attribute__((aligned(128))) = {
    (int16_t)0x2680, 0, (int16_t)0x2113, 0, (int16_t)0x1ba4, 0, (int16_t)0x19b2, 0,
    (int16_t)0x123f, 0, (int16_t)0x0e49, 0, (int16_t)0x0bd0, 0, (int16_t)0x0456, 0,
    (int16_t)0xff58, 0, (int16_t)0xfb58, 0, (int16_t)0xf5d5, 0, (int16_t)0xef4f, 0,
    (int16_t)0xe946, 0, (int16_t)0xe1ba, 0, (int16_t)0xd92b, 0, (int16_t)0xd118, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

static inline void vis_hvx_exp2_f16_le0_x2(HVX_Vector x0, HVX_Vector x1,
                                           HVX_Vector v_lut,
                                           HVX_Vector *p0_out, HVX_Vector *p1_out) {
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_sign  = Q6_V_vsplat_R((int32_t)0x80008000u);
    const HVX_Vector v_clamp = Q6_V_vsplat_R((int32_t)0xcb80cb80u); /* -15.0h -> exact 0.0h */
    const HVX_Vector v_e10   = Q6_V_vsplat_R((int32_t)0x28002800u); /* *1024 exact exp add */
    const HVX_Vector v_one   = Q6_V_vsplat_R((int32_t)0x3c003c00u); /* 1.0h */
    const HVX_Vector v_m7f   = Q6_V_vsplat_R((int32_t)0x007f007fu);
    const HVX_Vector v_m3f   = Q6_V_vsplat_R((int32_t)0x003f003fu);

    x0 = Q6_Vhf_vmin_VhfVhf(x0, v_zero);
    x1 = Q6_Vhf_vmin_VhfVhf(x1, v_zero);
    HVX_Vector u0 = Q6_Vuh_vmin_VuhVuh(Q6_V_vor_VV(x0, v_sign), v_clamp);
    HVX_Vector u1 = Q6_Vuh_vmin_VuhVuh(Q6_V_vor_VV(x1, v_sign), v_clamp);

    HVX_Vector q0 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(u0, v_e10));
    HVX_Vector q1 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(u1, v_e10));

    HVX_Vector i0 = Q6_Vh_vasr_VhR(q0, 6);
    HVX_Vector i1 = Q6_Vh_vasr_VhR(q1, 6);
    HVX_Vector idx01 = Q6_Vb_vshuffe_VbVb(i1, i0);
    HVX_VectorPair wl = Q6_Wh_vlut16_VbVhR_nomatch(idx01, v_lut, 0);
    HVX_Vector l0 = Q6_V_lo_W(wl);
    HVX_Vector l1 = Q6_V_hi_W(wl);

    HVX_Vector r0 = Q6_V_vand_VV(q0, v_m3f);
    HVX_Vector r1 = Q6_V_vand_VV(q1, v_m3f);
    HVX_Vector c0 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(l0, v_m7f), Q6_Vh_vmpy_VhVh_s1_rnd_sat(l0, r0));
    HVX_Vector c1 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(l1, v_m7f), Q6_Vh_vmpy_VhVh_s1_rnd_sat(l1, r1));

    *p0_out = Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(q0, v_one), c0);
    *p1_out = Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(q1, v_one), c1);
}

static inline int vis_f32_exp2_ceil(float a) {
    /* Exact IEEE-754 frexpf exponent for positive normal a: a in [2^(e-1), 2^e). */
    uint32_t u = 0u;
    memcpy(&u, &a, 4u);
    return (int)((u >> 23) & 0xFFu) - 126;
}

static inline float vis_f32_pow2(int e) {
    /* Exact IEEE-754 2^e for e in [-126, 127]. */
    uint32_t u = (uint32_t)(e + 127) << 23;
    float f = 0.0f;
    memcpy(&f, &u, 4u);
    return f;
}

/* Branchless paired exp2+sum helper for Pass 2 of vis_hmx_softmax_rp_inplace.
 * Strictly zero single-vec qf32 across any conditional branch (--strict-qf32-phi / #34016 clean!):
 * accumulates p0+p1 into 128B-aligned L1D sum_eo_64[0..31] (even) & [32..63] (odd) via ASM vec_add! */
static __attribute__((noinline)) void vis_hmx_softmax_exp2_pair_acc(
    uint8_t *s0_ptr, uint8_t *s1_ptr, int mask_s0, int mask_s1, int zero_s1,
    HVX_Vector vmax, HVX_Vector v_sc, HVX_Vector v_lut, HVX_Vector v_tail_mask,
    float *sum_eo_64, float *tmp_eo_64) {
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_one_hf = Q6_V_vsplat_R((int32_t)0x3c003c00u);
    const HVX_VectorPred q_pad = Q6_Q_vcmp_gt_VuhVuh(v_tail_mask, v_zero);

    HVX_Vector s0 = *((const HVX_Vector *)s0_ptr);
    HVX_Vector s1 = *((const HVX_Vector *)s1_ptr);
    HVX_Vector d0 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(s0, vmax), v_sc));
    HVX_Vector d1 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(s1, vmax), v_sc));
    HVX_Vector p0, p1;
    vis_hvx_exp2_f16_le0_x2(d0, d1, v_lut, &p0, &p1);
    if (mask_s0) p0 = Q6_V_vmux_QVV(q_pad, v_zero, p0);
    if (mask_s1) p1 = Q6_V_vmux_QVV(q_pad, v_zero, p1);
    if (zero_s1) p1 = v_zero;
    *((HVX_Vector *)s0_ptr) = p0;
    if (!zero_s1) *((HVX_Vector *)s1_ptr) = p1;

    /* Widen (p0+p1) via Q6_Wqf32_vmpy_Vqf16Vhf -> convert pair to .sf BEFORE any branch! */
    HVX_VectorPair sp = Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(p0, p1), v_one_hf);
    *((HVX_Vector *)(tmp_eo_64 + 0u))  = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sp));
    *((HVX_Vector *)(tmp_eo_64 + 32u)) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sp));
    q4_hvx_vec_add_f32_v81(sum_eo_64, sum_eo_64, tmp_eo_64, 64u);
}

/* Direct interleaved in-place S -> P softmax on one row-pair rp across n_kb HMX [32x32] crotons!
 *   - 0 unpack, 0 repack: operates directly on VTCM [16 rp][32 cols][2 rows] FP16 crotons!
 *   - 0 live single-vec .qf32 across ANY branch (--strict-qf32-phi / #34016 clean!).
 *   - When m_state == NULL: single-pass softmax normalizing P to sum == 1.0 in-place.
 *   - When m_state != NULL: online tiled softmax updating m_state[2], l_state[2], writing
 *     alpha_out[2], sum_out[2], and normalizing P_blk to sum == 1.0 (0 FP16 P@V overflow!). */
static __attribute__((noinline)) void vis_hmx_softmax_rp_inplace(
    uint8_t *s_rp_base, uint32_t n_kb,
    uint16_t sc_log2e_hf, float sc_log2e_f32, float inv_sc_log2e_f32,
    HVX_Vector v_tail_mask, HVX_Vector v_lut,
    float *m_state, float *l_state, float *alpha_out, float *sum_out,
    float *l1_scr_512b) {
    const HVX_Vector v_neg_max = Q6_V_vsplat_R((int32_t)0xfbfffbffu); /* -65504.0h */
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_sc      = Q6_V_vsplat_R((int32_t)((uint32_t)sc_log2e_hf |
                                                         ((uint32_t)sc_log2e_hf << 16)));
    const HVX_VectorPred q_pad_last = Q6_Q_vcmp_gt_VuhVuh(v_tail_mask, v_zero);

    /* Pass 1: dual-row max across all n_kb crotons (pure 128B HVX vmem on VTCM) */
    HVX_Vector vmax = v_neg_max;
    for (uint32_t kb = 0u; kb < n_kb; kb++) {
        HVX_Vector v = *((const HVX_Vector *)(s_rp_base + (size_t)kb * 2048u));
        if (kb + 1u == n_kb) {
            v = Q6_V_vmux_QVV(q_pad_last, v_neg_max, v);
        }
        vmax = Q6_Vhf_vmax_VhfVhf(vmax, v);
    }
    /* 5-step even/odd-preserving horizontal max (strides 64..4 B keep even & odd disjoint!) */
    vmax = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 64));
    vmax = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 32));
    vmax = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 16));
    vmax = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 8));
    vmax = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 4));

    if (m_state != NULL) {
        uint32_t m_eo = (uint32_t)Q6_R_vextract_VR(vmax, 0);
        float mb_e = q4_f16_to_f32_bits((uint16_t)(m_eo & 0xFFFFu)) * sc_log2e_f32;
        float mb_o = q4_f16_to_f32_bits((uint16_t)(m_eo >> 16))      * sc_log2e_f32;
        float mo_e = m_state[0], mo_o = m_state[1];
        float mn_e = (mb_e > mo_e) ? mb_e : mo_e;
        float mn_o = (mb_o > mo_o) ? mb_o : mo_o;
        alpha_out[0] = (mo_e > -1.0e29f) ? expf((mo_e - mn_e) * 0.6931471805599453f) : 0.0f;
        alpha_out[1] = (mo_o > -1.0e29f) ? expf((mo_o - mn_o) * 0.6931471805599453f) : 0.0f;
        m_state[0] = mn_e;
        m_state[1] = mn_o;
        float se_c = mn_e * inv_sc_log2e_f32;
        float so_c = mn_o * inv_sc_log2e_f32;
        if (se_c >  65504.0f) se_c =  65504.0f;
        if (se_c < -65504.0f) se_c = -65504.0f;
        if (so_c >  65504.0f) so_c =  65504.0f;
        if (so_c < -65504.0f) so_c = -65504.0f;
        uint32_t packed_m = (uint32_t)q4_f32_to_f16_bits(se_c) |
                            ((uint32_t)q4_f32_to_f16_bits(so_c) << 16);
        vmax = Q6_V_vsplat_R((int32_t)packed_m);
    }

    /* Pass 2: paired vlut16 exp2 + L1D FP32 accumulation (ZERO live qf32 across branches!) */
    float *sum_eo = l1_scr_512b;         /* [64] = 256 B (0..31 even, 32..63 odd) */
    float *tmp_eo = l1_scr_512b + 64u;   /* [64] = 256 B */
    *((HVX_Vector *)(sum_eo + 0u))  = v_zero;
    *((HVX_Vector *)(sum_eo + 32u)) = v_zero;

    uint32_t kb = 0u;
    for (; kb + 1u < n_kb; kb += 2u) {
        vis_hmx_softmax_exp2_pair_acc(s_rp_base + (size_t)(kb + 0u) * 2048u,
                                      s_rp_base + (size_t)(kb + 1u) * 2048u,
                                      0, (kb + 2u == n_kb) ? 1 : 0, 0,
                                      vmax, v_sc, v_lut, v_tail_mask, sum_eo, tmp_eo);
    }
    if (kb < n_kb) {
        uint8_t *sp = s_rp_base + (size_t)kb * 2048u;
        vis_hmx_softmax_exp2_pair_acc(sp, sp, 1, 0, 1,
                                      vmax, v_sc, v_lut, v_tail_mask, sum_eo, tmp_eo);
    }

    float f_se = 0.0f, f_so = 0.0f;
    for (uint32_t i = 0u; i < 32u; i++) {
        f_se += sum_eo[i];
        f_so += sum_eo[32u + i];
    }
    /* Clamp sub-2^-15 block mass to 0 so 1/f_s <= 32768 (strictly finite in FP16, 0 NaN!) */
    if (f_se < 3.0517578e-5f) f_se = 0.0f;
    if (f_so < 3.0517578e-5f) f_so = 0.0f;
    if (l_state != NULL && sum_out != NULL) {
        l_state[0] = l_state[0] * alpha_out[0] + f_se;
        l_state[1] = l_state[1] * alpha_out[1] + f_so;
        sum_out[0] = f_se;
        sum_out[1] = f_so;
    }
    float inv_e = (f_se > 0.0f) ? (1.0f / f_se) : 0.0f;
    float inv_o = (f_so > 0.0f) ? (1.0f / f_so) : 0.0f;
    uint32_t inv_packed = (uint32_t)q4_f32_to_f16_bits(inv_e) |
                          ((uint32_t)q4_f32_to_f16_bits(inv_o) << 16);
    HVX_Vector v_inv_eo = Q6_V_vsplat_R((int32_t)inv_packed);

    /* Pass 3: normalize P *= inv_eo in-place in VTCM (0 unpack/repack, 0 single-vec qf32!) */
    for (uint32_t k = 0u; k < n_kb; k++) {
        HVX_Vector p = *((const HVX_Vector *)(s_rp_base + (size_t)k * 2048u));
        HVX_Vector pn = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(p, v_inv_eo));
        *((HVX_Vector *)(s_rp_base + (size_t)k * 2048u)) = pn;
    }
}

typedef struct {
    const void *act;
    const void *wgt;
    void       *out;
    const void *bias;
    uint32_t    dims_pack;
    uint32_t    out_pack;
} vis_hmx_hf_cb_arg_t;

static void vis_hmx_hf_grid_cb(void *arg) {
    const vis_hmx_hf_cb_arg_t *a = (const vis_hmx_hf_cb_arg_t *)arg;
    q4_hmx_gemm_grid_hf_v81(a->act, a->wgt, a->out, a->bias, a->dims_pack, a->out_pack);
}

/* < 5 us runtime self-test verifying FP16 Deep-HMX (q4_hmx_gemm_grid_hf_v81) on Thread 9.
 * Detects Tools 21.0.04 hexagon-sim cvt.hf zeroing cleanly and falls back to HVX72! */
static __attribute__((noinline)) int vis_hmx_hf_selftest(q4_dsp_session_t *sess,
                                                         q4_vtcm_arena_t *vtcm,
                                                         int use_nop,
                                                         uint8_t *ddr_scr) {
    if (!sess || !vtcm || !vtcm->vis.ready || !vtcm->hmx_bias_id || !q4_session_hmx_available(sess)) {
        return 0;
    }
    uint8_t *cur = vtcm->vis.act_crot;
    uint8_t *end = vtcm->vis.act_crot + vtcm->vis.act_crot_bytes;
    uint8_t *v_act = vis_vtcm_bump(&cur, end, 4096u, 2048u, 1);
    uint8_t *v_wgt = vis_vtcm_bump(&cur, end, 8192u, 2048u, 1);
    uint8_t *v_out = vis_vtcm_bump(&cur, end, 4096u, 2048u, 1);
    if (!v_act || !v_wgt || !v_out) return 0;

    uint16_t *p16 = (uint16_t *)(ddr_scr + 0u);      /* 32 x 64 = 4,096 B */
    uint16_t *v16 = (uint16_t *)(ddr_scr + 4096u);   /* 64 x 64 = 8,192 B */
    uint16_t *o16 = (uint16_t *)(ddr_scr + 12288u);  /* 32 x 64 = 4,096 B */
    for (uint32_t i = 0u; i < 32u * 64u; i++) p16[i] = 0x3800u; /* 0.5h */
    for (uint32_t i = 0u; i < 64u * 64u; i++) v16[i] = 0x3C00u; /* 1.0h */
    memset(o16, 0, 4096u);
    q4_hmx_pack_row_32xK_hf_v81(p16, v_act, 64u);
    q4_hmx_pack_col_Kx64_hf_v81(v16, v_wgt, 64u, 64u);

    vis_hmx_hf_cb_arg_t a = {
        v_act, v_wgt, v_out, vtcm->hmx_bias_id,
        1u | (1u << 8) | (2u << 16),
        1u | (1u << 8) | ((uint32_t)(use_nop ? 1u : 0u) << 16)
    };
    if (q4_session_hmx_submit(sess, vis_hmx_hf_grid_cb, &a) != Q4_OK) return 0;
    if (q4_session_hmx_wait(sess) != Q4_OK) return 0;
    q4_hmx_unpack_out_32x64_hf_v81(v_out, o16, 64u);
    return (o16[0] == 0x5000u && o16[31u * 64u + 31u] == 0x5000u) ? 1 : 0;
}

/* Helper: stage 32 rows of [32 x 72] f32 -> zero-padded [32 x 128] scaled FP16 in L1D!
 * Uses pure ASM q4_hvx_vec_scale_f32_v81 + q4_hvx_f32_to_f16_v81 (0 C qf32 ops!). */
static __attribute__((noinline)) void vis_attn_stage_32x72_f16(const float *src_base,
                                                               uint32_t tok0, uint32_t N_sp,
                                                               uint32_t row_stride_f, uint32_t col_off,
                                                               float scale_f,
                                                               float *f32_blk_16k,
                                                               uint16_t *f16_blk_8k) {
    const uint32_t valid = (tok0 + 32u <= N_sp) ? 32u : ((tok0 < N_sp) ? (N_sp - tok0) : 0u);
    for (uint32_t r = 0u; r < valid; r++) {
        float *dst = f32_blk_16k + (size_t)r * 128u;
        memcpy(dst, src_base + (size_t)(tok0 + r) * row_stride_f + col_off, 72u * sizeof(float));
        memset(dst + 72u, 0, 56u * sizeof(float));
    }
    if (valid < 32u) {
        memset(f32_blk_16k + (size_t)valid * 128u, 0, (size_t)(32u - valid) * 128u * sizeof(float));
    }
    if (valid > 0u && scale_f != 1.0f) {
        q4_hvx_vec_scale_f32_v81(f32_blk_16k, scale_f, valid * 128u);
    }
    q4_hvx_f32_to_f16_v81(f32_blk_16k, f16_blk_8k, 32u * 128u);
}

/* Pack one 32-token Q block [32 x 72 -> 32 x 96] into 3 HMX crotons (6 KiB VTCM, 0 C qf32!) */
static __attribute__((noinline)) void vis_attn_hmx_pack_q_blk(const float *qkv_f,
                                                              uint32_t q_base, uint32_t N_sp,
                                                              uint32_t D3, uint32_t h_off,
                                                              float g_q, uint8_t *q_crot_6k,
                                                              uint8_t *ddr_scr) {
    float    *f32_blk = (float    *)(ddr_scr + 0u);     /* 16,384 B */
    uint16_t *f16_blk = (uint16_t *)(ddr_scr + 16384u); /* 8,192 B */
    vis_attn_stage_32x72_f16(qkv_f, q_base, N_sp, D3, h_off, g_q, f32_blk, f16_blk);
    for (uint32_t rp = 0u; rp < 16u; rp++) {
        const uint16_t *re = f16_blk + (size_t)(2u * rp + 0u) * 128u;
        const uint16_t *ro = f16_blk + (size_t)(2u * rp + 1u) * 128u;
        HVX_VectorPair p01 = Q6_W_vshuff_VVR(*((const HVX_Vector *)(ro + 0u)),
                                             *((const HVX_Vector *)(re + 0u)), -2);
        HVX_VectorPair p23 = Q6_W_vshuff_VVR(*((const HVX_Vector *)(ro + 64u)),
                                             *((const HVX_Vector *)(re + 64u)), -2);
        *((HVX_Vector *)(q_crot_6k + 0u    + rp * 128u)) = Q6_V_lo_W(p01);
        *((HVX_Vector *)(q_crot_6k + 2048u + rp * 128u)) = Q6_V_hi_W(p01);
        *((HVX_Vector *)(q_crot_6k + 4096u + rp * 128u)) = Q6_V_lo_W(p23);
    }
}

/* Pack one 32-token K block [32 x 72 -> K^T 96 x 32] into 3 HMX weight crotons (0 C qf32!) */
static __attribute__((noinline)) void vis_attn_hmx_pack_kt_blk(const float *qkv_f,
                                                               uint32_t k_base, uint32_t N_sp,
                                                               uint32_t D, uint32_t h_off,
                                                               float g_k, uint8_t *kt_crot_6k,
                                                               uint8_t *ddr_scr) {
    float    *f32_blk = (float    *)(ddr_scr + 0u);     /* 16,384 B */
    uint16_t *k_f16   = (uint16_t *)(ddr_scr + 16384u); /* 8,192 B */
    uint8_t  *kt_tmp  = (uint8_t  *)(ddr_scr + 24576u); /* 2,048 B */
    uint8_t  *kt_drop = (uint8_t  *)(ddr_scr + 26624u); /* 2,048 B discard for d=96..127 */
    vis_attn_stage_32x72_f16(qkv_f, k_base, N_sp, 3u * D, D + h_off, g_k, f32_blk, k_f16);
    q4_hvx_pack_kt_32x64_crot_v81(k_f16 + 0u,  256u, kt_crot_6k + 0u,    kt_crot_6k + 2048u, kt_tmp);
    q4_hvx_pack_kt_32x64_crot_v81(k_f16 + 64u, 256u, kt_crot_6k + 4096u, kt_drop,            kt_tmp);
}

/* Pack one 32-token V block [32 x 72 -> 3 col-strips of 32] into V_crot[0..2][kb] (0 C qf32!) */
static __attribute__((noinline)) void vis_attn_hmx_pack_v_blk(const float *qkv_f,
                                                              uint32_t k_base, uint32_t N_sp,
                                                              uint32_t D, uint32_t h_off,
                                                              float g_v, uint8_t *v_crot_base,
                                                              uint32_t kb_idx, uint32_t n_kb_stride,
                                                              uint8_t *ddr_scr) {
    float    *f32_blk = (float    *)(ddr_scr + 0u);     /* 16,384 B */
    uint16_t *f16_blk = (uint16_t *)(ddr_scr + 16384u); /* 8,192 B */
    vis_attn_stage_32x72_f16(qkv_f, k_base, N_sp, 3u * D, 2u * D + h_off, g_v, f32_blk, f16_blk);
    uint8_t *vc0 = v_crot_base + (size_t)(0u * n_kb_stride + kb_idx) * 2048u;
    uint8_t *vc1 = v_crot_base + (size_t)(1u * n_kb_stride + kb_idx) * 2048u;
    uint8_t *vc2 = v_crot_base + (size_t)(2u * n_kb_stride + kb_idx) * 2048u;
    for (uint32_t kp = 0u; kp < 16u; kp++) {
        const uint16_t *re = f16_blk + (size_t)(2u * kp + 0u) * 128u;
        const uint16_t *ro = f16_blk + (size_t)(2u * kp + 1u) * 128u;
        HVX_VectorPair p01 = Q6_W_vshuff_VVR(*((const HVX_Vector *)(ro + 0u)),
                                             *((const HVX_Vector *)(re + 0u)), -2);
        HVX_VectorPair p23 = Q6_W_vshuff_VVR(*((const HVX_Vector *)(ro + 64u)),
                                             *((const HVX_Vector *)(re + 64u)), -2);
        *((HVX_Vector *)(vc0 + kp * 128u)) = Q6_V_lo_W(p01);
        *((HVX_Vector *)(vc1 + kp * 128u)) = Q6_V_hi_W(p01);
        *((HVX_Vector *)(vc2 + kp * 128u)) = Q6_V_lo_W(p23);
    }
}

/* Unpack one 32-token O block (3 crotons in VTCM) -> DDR out_f (or online-tiled FP32 o_acc)! */
static __attribute__((noinline)) void vis_attn_hmx_unpack_o_blk(const uint8_t *o_crot_6k,
                                                                uint32_t q_base, uint32_t N_sp,
                                                                float *out_f, uint32_t D, uint32_t h_off,
                                                                float v_scale_out,
                                                                float *o_acc_base,
                                                                const float *alpha_32,
                                                                const float *sum_32,
                                                                uint8_t *ddr_scr) {
    const HVX_Vector v_z = Q6_V_vzero();
    uint16_t *f16_a = (uint16_t *)(ddr_scr + 0u);    /* 128 hf = 256 B */
    uint16_t *f16_b = (uint16_t *)(ddr_scr + 256u);  /* 128 hf = 256 B */
    float    *f32_a = (float    *)(ddr_scr + 512u);  /* 128 f32 = 512 B */
    float    *f32_b = (float    *)(ddr_scr + 1024u); /* 128 f32 = 512 B */

    for (uint32_t rp = 0u; rp < 16u; rp++) {
        const uint32_t re = q_base + 2u * rp;
        const uint32_t ro = re + 1u;
        if (re >= N_sp) break;
        HVX_Vector v0 = *((const HVX_Vector *)(o_crot_6k + 0u    + rp * 128u));
        HVX_Vector v1 = *((const HVX_Vector *)(o_crot_6k + 2048u + rp * 128u));
        HVX_Vector v2 = *((const HVX_Vector *)(o_crot_6k + 4096u + rp * 128u));
        HVX_VectorPair p01 = Q6_W_vdeal_VVR(v1, v0, -2);
        HVX_VectorPair p23 = Q6_W_vdeal_VVR(v_z, v2, -2);
        *((HVX_Vector *)(f16_a + 0u))  = Q6_V_lo_W(p01);
        *((HVX_Vector *)(f16_a + 64u)) = Q6_V_lo_W(p23);
        *((HVX_Vector *)(f16_b + 0u))  = Q6_V_hi_W(p01);
        *((HVX_Vector *)(f16_b + 64u)) = Q6_V_hi_W(p23);

        q4_hvx_f16_to_f32_v81(f16_a, f32_a, 128u);
        if (o_acc_base) {
            q4_hvx_vec_scale_axpy_f32_v81(o_acc_base + (size_t)(2u * rp) * 96u,
                                          f32_a, alpha_32[2u * rp], sum_32[2u * rp] * v_scale_out, 96u);
        } else {
            if (v_scale_out != 1.0f) q4_hvx_vec_scale_f32_v81(f32_a, v_scale_out, 96u);
            memcpy(out_f + (size_t)re * D + h_off, f32_a, 72u * sizeof(float));
        }

        if (ro < N_sp) {
            q4_hvx_f16_to_f32_v81(f16_b, f32_b, 128u);
            if (o_acc_base) {
                q4_hvx_vec_scale_axpy_f32_v81(o_acc_base + (size_t)(2u * rp + 1u) * 96u,
                                              f32_b, alpha_32[2u * rp + 1u],
                                              sum_32[2u * rp + 1u] * v_scale_out, 96u);
            } else {
                if (v_scale_out != 1.0f) q4_hvx_vec_scale_f32_v81(f32_b, v_scale_out, 96u);
                memcpy(out_f + (size_t)ro * D + h_off, f32_b, 72u * sizeof(float));
            }
        }
    }
}

typedef struct {
    uint8_t *q_crot;
    uint8_t *kt_crot;
    uint8_t *v_crot;
    uint8_t *sp_crot;
    uint8_t *o_crot;
    float    g_q;
    float    g_k;
    float    g_v;
    float    v_scale_out;
    float    sc_log2e_f32;
    float    inv_sc_log2e_f32;
    uint16_t sc_log2e_hf;
} vis_attn_hmx_slot_t;

typedef struct __attribute__((aligned(64))) {
    q4_dsp_session_t   *sess;
    const void         *bias_id;
    const float        *qkv;
    float              *out;
    uint32_t            N_sp;
    uint32_t            nt;
    uint32_t            D;
    uint32_t            H;
    uint32_t            n_b;
    uint32_t            total_tasks;
    float               g_base;       /* sqrt(scale * log2(e)) */
    int                 use_nop;
    int                 hmx_err;
    uint8_t            *ddr_work;
    uint32_t            ddr_work_stride;
    uint16_t            tail_mask[64] __attribute__((aligned(128)));
    float               amax_part[16][3] __attribute__((aligned(64))); /* [wid][0=Q,1=K,2=V] */
    vis_attn_hmx_slot_t slot[2];
    vis_hmx_hf_cb_arg_t hmx_arg;
    vis_barrier_t       bar;
} vis_attn_hmx_pipe_t;

static void vis_attn_hmx_compute_head_scales(vis_attn_hmx_pipe_t *p, uint32_t task,
                                             uint32_t sidx, uint32_t wid, uint32_t nw,
                                             uint32_t *seq_io) {
    const uint32_t ti = task / p->H;
    const uint32_t hi = task % p->H;
    const uint32_t D  = p->D;
    const uint32_t D3 = 3u * D;
    const uint32_t h_off = hi * 72u;
    const float *qkv_f = p->qkv + (size_t)ti * p->N_sp * D3;
    const HVX_Vector v_abs = Q6_V_vsplat_R((int32_t)0x7FFFFFFFu);
    HVX_Vector vmq = Q6_V_vzero(), vmk = Q6_V_vzero(), vmv = Q6_V_vzero();
    float mq = 0.0f, mk = 0.0f, mv = 0.0f;

    for (uint32_t t = wid; t < p->N_sp; t += nw) {
        const float *pq = qkv_f + (size_t)t * D3 + h_off;
        const float *pk = pq + D;
        const float *pv = pk + D;
        /* Positive IEEE-754 floats (sign bit cleared) are monotonically ordered as int32 (0 banned .sf!) */
        vmq = Q6_Vw_vmax_VwVw(vmq, Q6_V_vand_VV(*((const vis_hvx_u_t *)(pq + 0u)),  v_abs));
        vmq = Q6_Vw_vmax_VwVw(vmq, Q6_V_vand_VV(*((const vis_hvx_u_t *)(pq + 32u)), v_abs));
        vmk = Q6_Vw_vmax_VwVw(vmk, Q6_V_vand_VV(*((const vis_hvx_u_t *)(pk + 0u)),  v_abs));
        vmk = Q6_Vw_vmax_VwVw(vmk, Q6_V_vand_VV(*((const vis_hvx_u_t *)(pk + 32u)), v_abs));
        vmv = Q6_Vw_vmax_VwVw(vmv, Q6_V_vand_VV(*((const vis_hvx_u_t *)(pv + 0u)),  v_abs));
        vmv = Q6_Vw_vmax_VwVw(vmv, Q6_V_vand_VV(*((const vis_hvx_u_t *)(pv + 32u)), v_abs));
        for (uint32_t d = 64u; d < 72u; d++) {
            float aq = fabsf(pq[d]), ak = fabsf(pk[d]), av = fabsf(pv[d]);
            if (aq > mq) mq = aq;
            if (ak > mk) mk = ak;
            if (av > mv) mv = av;
        }
    }
    for (int sh = 64; sh >= 4; sh >>= 1) {
        vmq = Q6_Vw_vmax_VwVw(vmq, Q6_V_vror_VR(vmq, sh));
        vmk = Q6_Vw_vmax_VwVw(vmk, Q6_V_vror_VR(vmk, sh));
        vmv = Q6_Vw_vmax_VwVw(vmv, Q6_V_vror_VR(vmv, sh));
    }
    uint32_t uq = (uint32_t)Q6_R_vextract_VR(vmq, 0);
    uint32_t uk = (uint32_t)Q6_R_vextract_VR(vmk, 0);
    uint32_t uv = (uint32_t)Q6_R_vextract_VR(vmv, 0);
    float fq, fk, fv;
    memcpy(&fq, &uq, 4u); memcpy(&fk, &uk, 4u); memcpy(&fv, &uv, 4u);
    if (fq > mq) mq = fq;
    if (fk > mk) mk = fk;
    if (fv > mv) mv = fv;
    p->amax_part[wid][0] = mq;
    p->amax_part[wid][1] = mk;
    p->amax_part[wid][2] = mv;

    if (nw > 1u) vis_barrier_sync(&p->bar, wid, nw - 1u, seq_io);
    if (wid == 0u) {
        float gq_m = 0.0f, gk_m = 0.0f, gv_m = 0.0f;
        for (uint32_t w = 0u; w < nw; w++) {
            if (p->amax_part[w][0] > gq_m) gq_m = p->amax_part[w][0];
            if (p->amax_part[w][1] > gk_m) gk_m = p->amax_part[w][1];
            if (p->amax_part[w][2] > gv_m) gv_m = p->amax_part[w][2];
        }
        int eq = 0, ek = 0, ev = 0;
        float qa = gq_m * p->g_base;
        float ka = gk_m * p->g_base;
        if (qa > 1.0e-20f) eq = vis_f32_exp2_ceil(qa) - 3;
        if (ka > 1.0e-20f) ek = vis_f32_exp2_ceil(ka) - 3;
        if (gv_m > 1.0e-20f) ev = vis_f32_exp2_ceil(gv_m) - 4;
        if (eq < -7) eq = -7; if (eq > 7) eq = 7;
        if (ek < -7) ek = -7; if (ek > 7) ek = 7;
        if (ev < -14) ev = -14; if (ev > 14) ev = 14;
        vis_attn_hmx_slot_t *sl = &p->slot[sidx];
        sl->g_q              = p->g_base * vis_f32_pow2(-eq);
        sl->g_k              = p->g_base * vis_f32_pow2(-ek);
        sl->g_v              = vis_f32_pow2(-ev);
        sl->v_scale_out      = vis_f32_pow2( ev);
        sl->sc_log2e_f32     = vis_f32_pow2( eq + ek);
        sl->inv_sc_log2e_f32 = vis_f32_pow2(-(eq + ek));
        sl->sc_log2e_hf      = q4_f32_to_f16_bits(sl->sc_log2e_f32);
    }
    if (nw > 1u) vis_barrier_sync(&p->bar, wid, nw - 1u, seq_io);
}

/* 2-Head Ping-Pong Single-Pass HMX FP16 ViT FlashAttention (N_sp <= 1024, 1 dispatch / layer!) */
static void vis_attn_hmx_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    vis_attn_hmx_pipe_t *p = (vis_attn_hmx_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t n_b = p->n_b;
    const uint32_t D   = p->D;
    const uint32_t D3  = 3u * D;
    uint8_t *ddr_scr   = p->ddr_work + (size_t)wid * p->ddr_work_stride;
    const HVX_Vector v_lut   = *((const HVX_Vector *)g_vis_exp2_f16_le0_lut16);
    const HVX_Vector v_tmask = *((const HVX_Vector *)p->tail_mask);
    uint32_t seq = 0u;

    /* Prime head 0 into slot 0 */
    vis_attn_hmx_compute_head_scales(p, 0u, 0u, wid, nw, &seq);
    {
        const float *qkv0 = p->qkv;
        const vis_attn_hmx_slot_t *s0 = &p->slot[0];
        for (uint32_t b = wid; b < n_b; b += nw) {
            vis_attn_hmx_pack_q_blk(qkv0, b * 32u, p->N_sp, D3, 0u, s0->g_q,
                                    s0->q_crot + (size_t)b * 6144u, ddr_scr);
            vis_attn_hmx_pack_kt_blk(qkv0, b * 32u, p->N_sp, D, 0u, s0->g_k,
                                     s0->kt_crot + (size_t)b * 6144u, ddr_scr);
            vis_attn_hmx_pack_v_blk(qkv0, b * 32u, p->N_sp, D, 0u, s0->g_v,
                                    s0->v_crot, b, n_b, ddr_scr);
        }
    }
    if (n_other > 0u) vis_barrier_sync(&p->bar, wid, n_other, &seq);

    for (uint32_t task = 0u; task < p->total_tasks; task++) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        const uint32_t cur = task & 1u;
        const uint32_t nxt = cur ^ 1u;
        vis_attn_hmx_slot_t *sc = &p->slot[cur];
        vis_attn_hmx_slot_t *sn = &p->slot[nxt];

        /* Save task-1's v_scale_out BEFORE overwriting slot[nxt] scales for task+1! */
        const float prev_v_scale_out = (task > 0u) ? sn->v_scale_out : 1.0f;

        /* Precompute scales for task+1 BEFORE submitting Q@K^T so pack runs overlap-ready! */
        if (task + 1u < p->total_tasks) {
            vis_attn_hmx_compute_head_scales(p, task + 1u, nxt, wid, nw, &seq);
        }

        /* Sub-step 1: HMX Q@K^T(task, cur) || HVX unpack O(task-1, nxt) + pack Q,KT(task+1, nxt) */
        int sub_rc = Q4_OK;
        if (wid == 0u) {
            p->hmx_arg.act       = sc->q_crot;
            p->hmx_arg.wgt       = sc->kt_crot;
            p->hmx_arg.out       = sc->sp_crot;
            p->hmx_arg.bias      = p->bias_id;
            p->hmx_arg.dims_pack = n_b | (n_b << 8) | (3u << 16);
            p->hmx_arg.out_pack  = n_b | (1u << 8) | ((uint32_t)(p->use_nop ? 1u : 0u) << 16);
            sub_rc = q4_session_hmx_submit(p->sess, vis_hmx_hf_grid_cb, &p->hmx_arg);
        }
        if (task > 0u) {
            const uint32_t pt = task - 1u;
            const uint32_t pti = pt / p->H, phi = pt % p->H;
            float *out_p = p->out + (size_t)pti * p->N_sp * D;
            for (uint32_t qb = wid; qb < n_b; qb += nw) {
                vis_attn_hmx_unpack_o_blk(sn->o_crot + (size_t)qb * 6144u,
                                          qb * 32u, p->N_sp, out_p, D, phi * 72u,
                                          prev_v_scale_out, NULL, NULL, NULL, ddr_scr);
            }
        }
        if (task + 1u < p->total_tasks) {
            const uint32_t nt_idx = task + 1u;
            const uint32_t nti = nt_idx / p->H, nhi = nt_idx % p->H;
            const float *qkv_n = p->qkv + (size_t)nti * p->N_sp * D3;
            for (uint32_t b = wid; b < n_b; b += nw) {
                vis_attn_hmx_pack_q_blk(qkv_n, b * 32u, p->N_sp, D3, nhi * 72u, sn->g_q,
                                        sn->q_crot + (size_t)b * 6144u, ddr_scr);
                vis_attn_hmx_pack_kt_blk(qkv_n, b * 32u, p->N_sp, D, nhi * 72u, sn->g_k,
                                         sn->kt_crot + (size_t)b * 6144u, ddr_scr);
            }
        }
        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->sess) : sub_rc;
            if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
        }
        if (n_other > 0u) vis_barrier_sync(&p->bar, wid, n_other, &seq);
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        /* Sub-step 2: 8T HVX direct interleaved vlut16 Softmax S->P(task, cur) in-place! */
        const uint32_t tot_rp = (p->N_sp + 1u) >> 1;
        for (uint32_t idx = wid; idx < tot_rp; idx += nw) {
            const uint32_t qb = idx >> 4;
            const uint32_t rp = idx & 15u;
            uint8_t *s_rp = sc->sp_crot + (size_t)(qb * n_b) * 2048u + (size_t)rp * 128u;
            vis_hmx_softmax_rp_inplace(s_rp, n_b, sc->sc_log2e_hf,
                                       sc->sc_log2e_f32, sc->inv_sc_log2e_f32,
                                       v_tmask, v_lut, NULL, NULL, NULL, NULL,
                                       (float *)ddr_scr);
        }
        if (n_other > 0u) vis_barrier_sync(&p->bar, wid, n_other, &seq);

        /* Sub-step 3: HMX P@V(task, cur) || HVX pack V(task+1, nxt) */
        sub_rc = Q4_OK;
        if (wid == 0u) {
            p->hmx_arg.act       = sc->sp_crot;
            p->hmx_arg.wgt       = sc->v_crot;
            p->hmx_arg.out       = sc->o_crot;
            p->hmx_arg.bias      = p->bias_id;
            p->hmx_arg.dims_pack = n_b | (3u << 8) | (n_b << 16);
            p->hmx_arg.out_pack  = 3u | (1u << 8) | ((uint32_t)(p->use_nop ? 1u : 0u) << 16);
            sub_rc = q4_session_hmx_submit(p->sess, vis_hmx_hf_grid_cb, &p->hmx_arg);
        }
        if (task + 1u < p->total_tasks) {
            const uint32_t nt_idx = task + 1u;
            const uint32_t nti = nt_idx / p->H, nhi = nt_idx % p->H;
            const float *qkv_n = p->qkv + (size_t)nti * p->N_sp * D3;
            for (uint32_t b = wid; b < n_b; b += nw) {
                vis_attn_hmx_pack_v_blk(qkv_n, b * 32u, p->N_sp, D, nhi * 72u, sn->g_v,
                                        sn->v_crot, b, n_b, ddr_scr);
            }
        }
        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->sess) : sub_rc;
            if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
        }
        if (n_other > 0u) vis_barrier_sync(&p->bar, wid, n_other, &seq);
    }

    /* Drain final head O -> DDR */
    if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) == Q4_OK && p->total_tasks > 0u) {
        const uint32_t lt = p->total_tasks - 1u;
        const uint32_t lti = lt / p->H, lhi = lt % p->H;
        const vis_attn_hmx_slot_t *sl = &p->slot[lt & 1u];
        float *out_l = p->out + (size_t)lti * p->N_sp * D;
        for (uint32_t qb = wid; qb < n_b; qb += nw) {
            vis_attn_hmx_unpack_o_blk(sl->o_crot + (size_t)qb * 6144u,
                                      qb * 32u, p->N_sp, out_l, D, lhi * 72u,
                                      sl->v_scale_out, NULL, NULL, NULL, ddr_scr);
        }
    }
}

/* Online-Tiled HMX FP16 FlashAttention (BQ=256, BK=512, FP32 O_acc) for 1024 < N_sp <= 4096! */
typedef struct __attribute__((aligned(64))) {
    vis_attn_hmx_pipe_t base;
    float              *o_acc_f32;  /* [256, 96] FP32 = 96 KiB DDR (reused inside ddr_work or alloc) */
    float               m_st[256]   __attribute__((aligned(64)));
    float               l_st[256]   __attribute__((aligned(64)));
    float               al_st[256]  __attribute__((aligned(64)));
    float               sm_st[256]  __attribute__((aligned(64)));
} vis_attn_hmx_tiled_t;

static void vis_attn_hmx_tiled_worker(void *arg, uint32_t wid, uint32_t nw) {
    vis_attn_hmx_tiled_t *tp = (vis_attn_hmx_tiled_t *)arg;
    vis_attn_hmx_pipe_t  *p  = &tp->base;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t D  = p->D;
    const uint32_t D3 = 3u * D;
    uint8_t *ddr_scr  = p->ddr_work + (size_t)wid * p->ddr_work_stride;
    const HVX_Vector v_lut   = *((const HVX_Vector *)g_vis_exp2_f16_le0_lut16);
    const HVX_Vector v_zero  = Q6_V_vzero();
    uint32_t seq = 0u;

    for (uint32_t task = 0u; task < p->total_tasks; task++) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        vis_attn_hmx_compute_head_scales(p, task, 0u, wid, nw, &seq);
        const vis_attn_hmx_slot_t *sl = &p->slot[0];
        const uint32_t ti = task / p->H, hi = task % p->H;
        const uint32_t h_off = hi * 72u;
        const float *qkv_f = p->qkv + (size_t)ti * p->N_sp * D3;
        float       *out_f = p->out + (size_t)ti * p->N_sp * D;

        for (uint32_t q0 = 0u; q0 < p->N_sp; q0 += 256u) {
            const uint32_t qv = (q0 + 256u <= p->N_sp) ? 256u : (p->N_sp - q0);
            const uint32_t n_qb = (qv + 31u) >> 5;
            for (uint32_t qb = wid; qb < n_qb; qb += nw) {
                vis_attn_hmx_pack_q_blk(qkv_f, q0 + qb * 32u, p->N_sp, D3, h_off, sl->g_q,
                                        sl->q_crot + (size_t)qb * 6144u, ddr_scr);
            }
            for (uint32_t r = wid; r < qv; r += nw) {
                tp->m_st[r] = -FLT_MAX;
                tp->l_st[r] = 0.0f;
                memset(tp->o_acc_f32 + (size_t)r * 96u, 0, 96u * sizeof(float));
            }
            if (n_other > 0u) vis_barrier_sync(&p->bar, wid, n_other, &seq);

            for (uint32_t k0 = 0u; k0 < p->N_sp; k0 += 512u) {
                const uint32_t kv = (k0 + 512u <= p->N_sp) ? 512u : (p->N_sp - k0);
                const uint32_t n_kb = (kv + 31u) >> 5;
                for (uint32_t kb = wid; kb < n_kb; kb += nw) {
                    vis_attn_hmx_pack_kt_blk(qkv_f, k0 + kb * 32u, p->N_sp, D, h_off, sl->g_k,
                                             sl->kt_crot + (size_t)kb * 6144u, ddr_scr);
                    vis_attn_hmx_pack_v_blk(qkv_f, k0 + kb * 32u, p->N_sp, D, h_off, sl->g_v,
                                            sl->v_crot, kb, n_kb, ddr_scr);
                }
                if (n_other > 0u) vis_barrier_sync(&p->bar, wid, n_other, &seq);

                if (wid == 0u) {
                    p->hmx_arg.act       = sl->q_crot;
                    p->hmx_arg.wgt       = sl->kt_crot;
                    p->hmx_arg.out       = sl->sp_crot;
                    p->hmx_arg.bias      = p->bias_id;
                    p->hmx_arg.dims_pack = n_qb | (n_kb << 8) | (3u << 16);
                    p->hmx_arg.out_pack  = n_kb | (1u << 8) | ((uint32_t)(p->use_nop ? 1u : 0u) << 16);
                    int rc = q4_session_hmx_submit(p->sess, vis_hmx_hf_grid_cb, &p->hmx_arg);
                    if (rc == Q4_OK) rc = q4_session_hmx_wait(p->sess);
                    if (rc != Q4_OK) __atomic_store_n(&p->hmx_err, rc, __ATOMIC_RELEASE);
                }
                if (n_other > 0u) vis_barrier_sync(&p->bar, wid, n_other, &seq);
                if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

                const uint32_t tail_valid = kv - (n_kb - 1u) * 32u;
                HVX_Vector v_tmask = v_zero;
                if (tail_valid < 32u) {
                    uint16_t *tm = (uint16_t *)(ddr_scr + 1024u);
                    for (uint32_t c = 0u; c < 32u; c++) {
                        uint16_t mv = (c >= tail_valid) ? 0xFFFFu : 0x0000u;
                        tm[2u * c + 0u] = mv;
                        tm[2u * c + 1u] = mv;
                    }
                    v_tmask = *((const HVX_Vector *)tm);
                }

                const uint32_t tot_rp = (qv + 1u) >> 1;
                for (uint32_t idx = wid; idx < tot_rp; idx += nw) {
                    const uint32_t qb = idx >> 4;
                    const uint32_t rp = idx & 15u;
                    const uint32_t r0 = qb * 32u + rp * 2u;
                    uint8_t *s_rp = sl->sp_crot + (size_t)(qb * n_kb) * 2048u + (size_t)rp * 128u;
                    vis_hmx_softmax_rp_inplace(s_rp, n_kb, sl->sc_log2e_hf,
                                               sl->sc_log2e_f32, sl->inv_sc_log2e_f32,
                                               v_tmask, v_lut,
                                               &tp->m_st[r0], &tp->l_st[r0],
                                               &tp->al_st[r0], &tp->sm_st[r0],
                                               (float *)ddr_scr);
                }
                if (n_other > 0u) vis_barrier_sync(&p->bar, wid, n_other, &seq);

                if (wid == 0u) {
                    p->hmx_arg.act       = sl->sp_crot;
                    p->hmx_arg.wgt       = sl->v_crot;
                    p->hmx_arg.out       = sl->o_crot;
                    p->hmx_arg.bias      = p->bias_id;
                    p->hmx_arg.dims_pack = n_qb | (3u << 8) | (n_kb << 16);
                    p->hmx_arg.out_pack  = 3u | (1u << 8) | ((uint32_t)(p->use_nop ? 1u : 0u) << 16);
                    int rc = q4_session_hmx_submit(p->sess, vis_hmx_hf_grid_cb, &p->hmx_arg);
                    if (rc == Q4_OK) rc = q4_session_hmx_wait(p->sess);
                    if (rc != Q4_OK) __atomic_store_n(&p->hmx_err, rc, __ATOMIC_RELEASE);
                }
                if (n_other > 0u) vis_barrier_sync(&p->bar, wid, n_other, &seq);
                if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

                for (uint32_t qb = wid; qb < n_qb; qb += nw) {
                    vis_attn_hmx_unpack_o_blk(sl->o_crot + (size_t)qb * 6144u,
                                              q0 + qb * 32u, p->N_sp, out_f, D, h_off,
                                              sl->v_scale_out,
                                              tp->o_acc_f32 + (size_t)(qb * 32u) * 96u,
                                              &tp->al_st[qb * 32u], &tp->sm_st[qb * 32u],
                                              ddr_scr);
                }
                if (n_other > 0u) vis_barrier_sync(&p->bar, wid, n_other, &seq);
            }
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

            for (uint32_t r = wid; r < qv; r += nw) {
                float inv_l = (tp->l_st[r] > 0.0f) ? (1.0f / tp->l_st[r]) : 0.0f;
                float *row = tp->o_acc_f32 + (size_t)r * 96u;
                q4_hvx_vec_scale_f32_v81(row, inv_l, 96u);
                memcpy(out_f + (size_t)(q0 + r) * D + h_off, row, 72u * sizeof(float));
            }
            if (n_other > 0u) vis_barrier_sync(&p->bar, wid, n_other, &seq);
        }
    }
}

/* Dispatch HMX FP16 ViT FlashAttention (returns Q4_OK if handled, 1 to fall back to HVX72). */
static __attribute__((noinline)) int vis_attn_try_hmx_hf_v81(
    q4_dsp_session_t *sess, q4_vtcm_arena_t *vtcm,
    const float *qkv, float *out, uint32_t N_sp, uint32_t nt,
    uint32_t D, uint32_t H, uint32_t HD, float scale,
    int use_nop, uint8_t *ddr_work, uint32_t ddr_work_stride) {
    if (!sess || !vtcm || !vtcm->vis.ready || !vtcm->hmx_bias_id || !vtcm->overlay_base) {
        return 1;
    }
    if (HD != 72u || N_sp == 0u || N_sp > 4096u || nt == 0u || H == 0u) return 1;
    if (ddr_work_stride < 32768u) return 1;

    uint8_t *ov_end = vtcm->overlay_base + vtcm->overlay_bytes;
    if (N_sp <= 1024u) {
        const uint32_t n_b = (N_sp + 31u) >> 5;
        const size_t qkv_b = (size_t)n_b * 6144u;
        const size_t sp_b  = (size_t)n_b * n_b * 2048u;

        /* Plan 2 disjoint 4 MiB-TLB-safe slots (Slot 0 in Page 0, Slot 1 in Page 1)! */
        vis_attn_hmx_pipe_t *pipe = (vis_attn_hmx_pipe_t *)vis_alloc_aligned(128u, sizeof(*pipe));
        if (!pipe) return 1;
        uint8_t *cur = vtcm->overlay_base;
        int ok = 1;
        for (uint32_t s = 0u; s < 2u; s++) {
            pipe->slot[s].q_crot  = vis_vtcm_bump(&cur, ov_end, qkv_b, 2048u, 1);
            pipe->slot[s].kt_crot = vis_vtcm_bump(&cur, ov_end, qkv_b, 2048u, 1);
            pipe->slot[s].v_crot  = vis_vtcm_bump(&cur, ov_end, qkv_b, 2048u, 1);
            pipe->slot[s].sp_crot = vis_vtcm_bump(&cur, ov_end, sp_b,  2048u, 1);
            pipe->slot[s].o_crot  = vis_vtcm_bump(&cur, ov_end, qkv_b, 2048u, 1);
            if (!pipe->slot[s].q_crot || !pipe->slot[s].kt_crot || !pipe->slot[s].v_crot ||
                !pipe->slot[s].sp_crot || !pipe->slot[s].o_crot) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            pipe->sess            = sess;
            pipe->bias_id         = vtcm->hmx_bias_id;
            pipe->qkv             = qkv;
            pipe->out             = out;
            pipe->N_sp            = N_sp;
            pipe->nt              = nt;
            pipe->D               = D;
            pipe->H               = H;
            pipe->n_b             = n_b;
            pipe->total_tasks     = nt * H;
            pipe->g_base          = sqrtf(scale * 1.4426950408889634f);
            pipe->use_nop         = use_nop;
            pipe->hmx_err         = Q4_OK;
            pipe->ddr_work        = ddr_work;
            pipe->ddr_work_stride = ddr_work_stride;
            const uint32_t tail_valid = N_sp - (n_b - 1u) * 32u;
            for (uint32_t c = 0u; c < 32u; c++) {
                uint16_t mv = (c >= tail_valid) ? 0xFFFFu : 0x0000u;
                pipe->tail_mask[2u * c + 0u] = mv;
                pipe->tail_mask[2u * c + 1u] = mv;
            }
            q4_pool_dispatch(sess, vis_attn_hmx_pipe_worker, pipe);
            int rc = pipe->hmx_err;
            free(pipe);
            return (rc == Q4_OK) ? Q4_OK : 1;
        }
        /* Unlucky 4 MiB page split prevented 2-head ping-pong: fall through to 544 KiB tiled HMX! */
        free(pipe);
    }

    /* High-res 1024 < N_sp <= 4096: Online-tiled BQ=256 (8 blks) x BK=512 (16 blks) */
    vis_attn_hmx_tiled_t *tp = (vis_attn_hmx_tiled_t *)vis_alloc_aligned(128u, sizeof(*tp));
    float *o_acc = (float *)vis_alloc_aligned_uninit(128u, 256u * 96u * sizeof(float));
    if (!tp || !o_acc) { free(o_acc); free(tp); return 1; }
    uint8_t *cur = vtcm->overlay_base;
    tp->base.slot[0].q_crot  = vis_vtcm_bump(&cur, ov_end,  8u * 6144u,      2048u, 1);
    tp->base.slot[0].kt_crot = vis_vtcm_bump(&cur, ov_end, 16u * 6144u,      2048u, 1);
    tp->base.slot[0].v_crot  = vis_vtcm_bump(&cur, ov_end, 16u * 6144u,      2048u, 1);
    tp->base.slot[0].sp_crot = vis_vtcm_bump(&cur, ov_end,  8u * 16u * 2048u, 2048u, 1);
    tp->base.slot[0].o_crot  = vis_vtcm_bump(&cur, ov_end,  8u * 6144u,      2048u, 1);
    if (!tp->base.slot[0].q_crot || !tp->base.slot[0].kt_crot || !tp->base.slot[0].v_crot ||
        !tp->base.slot[0].sp_crot || !tp->base.slot[0].o_crot) {
        free(o_acc); free(tp);
        return 1;
    }
    tp->base.sess            = sess;
    tp->base.bias_id         = vtcm->hmx_bias_id;
    tp->base.qkv             = qkv;
    tp->base.out             = out;
    tp->base.N_sp            = N_sp;
    tp->base.nt              = nt;
    tp->base.D               = D;
    tp->base.H               = H;
    tp->base.n_b             = 8u;
    tp->base.total_tasks     = nt * H;
    tp->base.g_base          = sqrtf(scale * 1.4426950408889634f);
    tp->base.use_nop         = use_nop;
    tp->base.hmx_err         = Q4_OK;
    tp->base.ddr_work        = ddr_work;
    tp->base.ddr_work_stride = ddr_work_stride;
    tp->o_acc_f32            = o_acc;
    q4_pool_dispatch(sess, vis_attn_hmx_tiled_worker, tp);
    int rc = tp->base.hmx_err;
    free(o_acc);
    free(tp);
    return (rc == Q4_OK) ? Q4_OK : 1;
}

/* Zero-Spill VTCM-Resident HVX FlashAttention for HD=72 (fallback when HMX FP16 unavailable):
 *   - Uses up to 1,008 KiB/worker VTCM from full 8,096 KiB overlay -> O stays 100% in VTCM
 *     for ALL N_sp <= 2,048 (ZERO malloc, ZERO DDR O bounce!) + Q-strip tiled up to N_sp=4,096!
 *   - Strips pre-transposed qt_all into ddr_slot (ZERO qt_alloc malloc/free!). */
static __attribute__((noinline)) void vis_attn_head_hvx72(const float *qkv_f, float *out_f,
                                                          uint32_t N_sp, uint32_t D,
                                                          uint32_t hi, float scale,
                                                          uint8_t *vtcm_slot,
                                                          uint32_t vtcm_slot_bytes,
                                                          uint8_t *ddr_slot,
                                                          uint32_t ddr_slot_bytes) {
    const uint32_t D3    = 3u * D;
    const uint32_t h_off = hi * 72u;

    /* VTCM layout inside vtcm_slot (strictly 128B HVX vmem ONLY!):
     *   [0 .. 9,216)      : kt_vtcm [72, 32] f32 (9 KiB)
     *   [9,216 .. 21,504) : v_vtcm  [32, 96] f32 (12 KiB)
     *   [24,576 .. end)   : o_all   [strip_q, 96] f32 (up to 2048 x 96 x 4 = 768 KiB in 1,008 KiB!) */
    float *kt_vtcm = (float *)(vtcm_slot + 0u);
    float *v_vtcm  = (float *)(vtcm_slot + 9216u);
    float *o_vtcm  = (float *)(vtcm_slot + 24576u);
    uint32_t max_q_vtcm = (vtcm_slot_bytes > 24576u)
                        ? (((vtcm_slot_bytes - 24576u) / (96u * (uint32_t)sizeof(float))) & ~7u)
                        : 0u;
    if (max_q_vtcm > 2048u) max_q_vtcm = 2048u;

    /* Disjoint L1D/L2 DDR layout inside ddr_slot (ALL 128B aligned, 0 stack arrays, 0 malloc!):
     *   [0 .. 9,216)       : kt_ddr     [72, 32] f32 (9 KiB)
     *   [9,216 .. 21,504)  : v_ddr      [32, 96] f32 (12 KiB)
     *   [21,504 .. 22,528) : scores_ddr [8, 32]  f32 (1 KiB)
     *   [22,528 .. 23,552) : pt_ddr     [2, 32, 4] f32 (1 KiB)
     *   [23,552 .. 23,680) : rescale    [32] f32 (128 B)
     *   [23,680 .. 40,064) : m_arr[2048] + l_arr[2048] (16 KiB)
     *   [40,064 .. end)    : qt_all     [strip_qb, 72, 8] f32 (216 KiB in 256 KiB -> up to 736 Q!) */
    float *kt_ddr     = (float *)(ddr_slot + 0u);
    float *v_ddr      = (float *)(ddr_slot + 9216u);
    float *scores_ddr = (float *)(ddr_slot + 21504u);
    float *pt_ddr     = (float *)(ddr_slot + 22528u);
    float *rescale    = (float *)(ddr_slot + 23552u);
    float *m_arr      = (float *)(ddr_slot + 23680u);
    float *l_arr      = (float *)(ddr_slot + 31872u);

    if (max_q_vtcm < 8u || ddr_slot_bytes < 42368u) {
        vis_attn_head_ref(qkv_f, out_f, N_sp, D, 72u, hi, scale, scores_ddr);
        return;
    }

    const uint32_t max_qb_ddr = (ddr_slot_bytes - 40064u) / (72u * 8u * (uint32_t)sizeof(float));
    uint32_t q_strip_max = max_q_vtcm;
    if (max_qb_ddr * 8u < q_strip_max) q_strip_max = max_qb_ddr * 8u;
    if (q_strip_max < 8u) q_strip_max = 8u;

    float *qt_all = (float *)(ddr_slot + 40064u);

    for (uint32_t q_off = 0u; q_off < N_sp; q_off += q_strip_max) {
        const uint32_t q_cnt   = (q_off + q_strip_max <= N_sp) ? q_strip_max : (N_sp - q_off);
        const uint32_t n_q_pad = (q_cnt + 7u) & ~7u;
        const uint32_t n_qb    = n_q_pad >> 3;

        /* Zero o_vtcm via 128B HVX copy from zeroed DDR region (0 scalar VTCM!) */
        memset(v_ddr, 0, 12288u);
        uint32_t n_vecs = (n_q_pad * 96u) >> 5;
        uint32_t done_v = 0u;
        while (done_v < n_vecs) {
            uint32_t blk = (n_vecs - done_v > 96u) ? 96u : (n_vecs - done_v);
            q4_hvx_copy_vecs_v81((uint8_t *)o_vtcm + (size_t)done_v * 128u, v_ddr, blk);
            done_v += blk;
        }
        for (uint32_t q = 0u; q < q_cnt; q++) {
            m_arr[q] = -FLT_MAX;
            l_arr[q] = 0.0f;
        }

        /* Pre-transpose ALL Q blocks in this strip ONCE (0 malloc!) */
        for (uint32_t qbi = 0u; qbi < n_qb; qbi++) {
            const uint32_t qb = qbi << 3;
            const uint32_t qv = (qb + 8u <= q_cnt) ? 8u : (q_cnt - qb);
            float *qtd = qt_all + (size_t)qbi * 576u;
            for (uint32_t qi = 0u; qi < qv; qi++) {
                const float *qr = qkv_f + (size_t)(q_off + qb + qi) * D3 + h_off;
                for (uint32_t d = 0u; d < 72u; d++) qtd[d * 8u + qi] = qr[d];
            }
            if (qv < 8u) {
                for (uint32_t d = 0u; d < 72u; d++) {
                    for (uint32_t qi = qv; qi < 8u; qi++) qtd[d * 8u + qi] = 0.0f;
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

            for (uint32_t qbi = 0u; qbi < n_qb; qbi++) {
                const uint32_t qb = qbi << 3;
                const uint32_t qv = (qb + 8u <= q_cnt) ? 8u : (q_cnt - qb);
                const float *qt_cur = qt_all + (size_t)qbi * 576u;
                q4_hvx_vit_qk_8q_32k_hd72_v81(qt_cur, kt_vtcm, scale, scores_ddr);
                q4_hvx_vit_softmax_8q_32k_v81(scores_ddr, (qv << 16) | kv,
                                              &m_arr[qb], &l_arr[qb],
                                              rescale, pt_ddr);

                float *o0 = o_vtcm + (size_t)qb * 96u;
                q4_hvx_vit_pv_4q_32k_hd72_v81(pt_ddr, v_vtcm, o0, rescale);
                if (qv > 4u) {
                    float *o1 = o_vtcm + (size_t)(qb + 4u) * 96u;
                    q4_hvx_vit_pv_4q_32k_hd72_v81(pt_ddr + 128u, v_vtcm, o1, rescale + 4u);
                }
            }
        }

        /* Final normalization O / l -> out_f[q_off + q, h_off..+72] (0 scalar VTCM!) */
        for (uint32_t qb = 0u; qb < q_cnt; qb += 8u) {
            uint32_t qv = (qb + 8u <= q_cnt) ? 8u : (q_cnt - qb);
            q4_hvx_copy_vecs_v81(v_ddr, o_vtcm + (size_t)qb * 96u, qv * 3u);
            for (uint32_t qi = 0u; qi < qv; qi++) {
                float inv_l = (l_arr[qb + qi] > 0.0f) ? (1.0f / l_arr[qb + qi]) : 0.0f;
                float *src = v_ddr + (size_t)qi * 96u;
                q4_hvx_vec_scale_f32_v81(src, inv_l, 96u);
                memcpy(out_f + (size_t)(q_off + qb + qi) * D + h_off, src, 72u * sizeof(float));
            }
        }
    }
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
        if (!j->use_ref && j->HD == 72u && j->vtcm_base && j->vtcm_slot_bytes >= 128u * 1024u &&
            wid < 8u && j->N_sp <= 4096u) {
            vis_attn_head_hvx72(qkv_f, out_f, j->N_sp, j->D, hi, j->scale,
                                j->vtcm_base + (size_t)wid * j->vtcm_slot_bytes,
                                j->vtcm_slot_bytes,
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
 * 5.5. FP16 Deep-HMX Patch Embedding (Hexagon v81/v79/v85, ~30x faster!)
 *      X[N, K_patch] @ W_eff[D, K_patch]^T + bias -> Y[N, D]
 * ========================================================================== */
#ifdef __hexagon__
typedef struct {
    const float *W_eff;
    uint8_t     *w_crot;     /* [nc_blk][nd] crotons in VTCM Page 0 */
    float       *sc_w;       /* [nc_blk * 32] 128B aligned DDR */
    uint8_t     *ddr_work;
    uint32_t     ddr_work_stride;
    uint32_t     n0;
    uint32_t     nc_blk;     /* number of 32-row output tiles */
    uint32_t     k0;
    uint32_t     k_tile;     /* mult 64, <= 768 */
    uint32_t     K_patch;
} vis_pe_wpack_job_t;

static void vis_pe_wpack_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_pe_wpack_job_t *j = (const vis_pe_wpack_job_t *)arg;
    uint8_t  *scr    = j->ddr_work + (size_t)wid * j->ddr_work_stride;
    uint16_t *w_f16  = (uint16_t *)(scr + 0u);                     /* 32 * 768 * 2 = 49,152 B */
    uint8_t  *kt_tmp = (uint8_t  *)(scr + 49152u);                 /* 2,048 B */
    const uint32_t nd = j->k_tile >> 5;
    const uint32_t n64 = j->k_tile >> 6;
    const uint32_t row_stride_b = j->k_tile * 2u;

    for (uint32_t c = wid; c < j->nc_blk; c += nw) {
        const uint32_t row_base = j->n0 + c * 32u;
        for (uint32_t r = 0u; r < 32u; r++) {
            const float *wr = j->W_eff + (size_t)(row_base + r) * j->K_patch + j->k0;
            j->sc_w[c * 32u + r] = q4_hvx_f32_row_to_f16_scaled_v81(wr, w_f16 + (size_t)r * j->k_tile, j->k_tile);
        }
        uint8_t *dst_c = j->w_crot + (size_t)c * nd * 2048u;
        for (uint32_t kc = 0u; kc < n64; kc++) {
            q4_hvx_pack_kt_32x64_crot_v81(w_f16 + (size_t)kc * 64u, row_stride_b,
                                          dst_c + (size_t)(kc * 2u) * 2048u,
                                          dst_c + (size_t)(kc * 2u + 1u) * 2048u, kt_tmp);
        }
    }
}

typedef struct {
    const float *X;
    uint8_t     *x_crot;     /* [nr_blk][nd] crotons in VTCM Page 1 */
    float       *sc_x;       /* [nr_blk * 32] 128B aligned DDR */
    uint8_t     *ddr_work;
    uint32_t     ddr_work_stride;
    uint32_t     m0;
    uint32_t     m_blk;
    uint32_t     nr_blk;
    uint32_t     k0;
    uint32_t     k_tile;
    uint32_t     K_patch;
} vis_pe_xpack_job_t;

static void vis_pe_xpack_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_pe_xpack_job_t *j = (const vis_pe_xpack_job_t *)arg;
    uint8_t  *scr   = j->ddr_work + (size_t)wid * j->ddr_work_stride;
    uint16_t *a_f16 = (uint16_t *)scr;                             /* 32 * 768 * 2 = 49,152 B */
    const uint32_t nd = j->k_tile >> 5;

    for (uint32_t mi = wid; mi < j->nr_blk; mi += nw) {
        const uint32_t mb_off = mi * 32u;
        const uint32_t mb = (mb_off + 32u <= j->m_blk) ? 32u : (j->m_blk - mb_off);
        for (uint32_t r = 0u; r < mb; r++) {
            const float *xr = j->X + (size_t)(j->m0 + mb_off + r) * j->K_patch + j->k0;
            j->sc_x[mb_off + r] = q4_hvx_f32_row_to_f16_scaled_v81(xr, a_f16 + (size_t)r * j->k_tile, j->k_tile);
        }
        if (mb < 32u) {
            memset(a_f16 + (size_t)mb * j->k_tile, 0, (size_t)(32u - mb) * j->k_tile * sizeof(uint16_t));
            for (uint32_t r = mb; r < 32u; r++) j->sc_x[mb_off + r] = 0.0f;
        }
        q4_hmx_pack_row_32xK_hf_v81(a_f16, j->x_crot + (size_t)mi * nd * 2048u, j->k_tile);
    }
}

typedef struct {
    const uint8_t *o_crot;   /* [nr_blk][nc_blk] crotons in VTCM Page 1 */
    const float   *sc_x;
    const float   *sc_w;
    const float   *bias;     /* bias + n0 (non-NULL only on final k_tile) */
    float         *Y;        /* Y + m0 * D + n0 */
    uint8_t       *ddr_work;
    uint32_t       ddr_work_stride;
    uint32_t       m_blk;
    uint32_t       nr_blk;
    uint32_t       nc_blk;   /* even (multiple of 2 -> 64-col pairs) */
    uint32_t       D;
    uint32_t       acc_flag;
} vis_pe_epi_job_t;

static void vis_pe_epi_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vis_pe_epi_job_t *j = (const vis_pe_epi_job_t *)arg;
    uint8_t  *scr  = j->ddr_work + (size_t)wid * j->ddr_work_stride;
    uint16_t *o_rm = (uint16_t *)scr;                              /* 32 * 64 * 2 = 4,096 B */
    const uint32_t n_pairs = j->nc_blk >> 1;
    const uint32_t total_tiles = j->nr_blk * n_pairs;

    for (uint32_t tile = wid; tile < total_tiles; tile += nw) {
        const uint32_t mi = tile / n_pairs;
        const uint32_t pi = tile - mi * n_pairs;
        const uint32_t mb_off = mi * 32u;
        const uint32_t mb = (mb_off + 32u <= j->m_blk) ? 32u : (j->m_blk - mb_off);
        const uint8_t *oc = j->o_crot + (size_t)(mi * j->nc_blk + pi * 2u) * 2048u;
        q4_hmx_unpack_out_32x64_hf_v81(oc, o_rm, 64u);
        const float *sw64 = j->sc_w + (size_t)pi * 64u;
        const float *bp64 = j->bias ? (j->bias + (size_t)pi * 64u) : NULL;
        for (uint32_t r = 0u; r < mb; r++) {
            float *dst = j->Y + (size_t)(mb_off + r) * j->D + (size_t)pi * 64u;
            q4_hvx_f16_unscale_64_v81(dst, o_rm + (size_t)r * 64u, sw64, j->sc_x[mb_off + r], j->acc_flag);
            if (bp64) {
                q4_hvx_vec_add_f32_v81(dst, dst, bp64, 64u);
            }
        }
    }
}

static __attribute__((noinline)) int vis_patch_embed_try_hmx_hf_v81(
    q4_dsp_session_t *sess, q4_vtcm_arena_t *vtcm,
    const float *X, const float *W_eff, const float *bias, float *Y,
    uint32_t N, uint32_t D, uint32_t K_patch, int use_nop,
    uint8_t *ddr_work, uint32_t ddr_work_stride) {
    if (!sess || !vtcm || !vtcm->vis.ready || !vtcm->hmx_bias_id || !vtcm->overlay_base) return 1;
    if (N < 16u || D == 0u || (D & 63u) != 0u || K_patch < 64u || (K_patch & 63u) != 0u) return 1;
    if ((((uintptr_t)X | (uintptr_t)W_eff) & 127u) != 0u) return 1;
    if (ddr_work_stride < 65536u) return 1;

    const uint32_t max_k_tile = (K_patch <= 768u) ? K_patch : 768u;
    if ((max_k_tile & 63u) != 0u) return 1;
    const uint32_t max_nc = 36u; /* 1,152 cols: 36 * 24 * 2 KiB = 1,728 KiB <= 4 MiB Page 0! */
    const uint32_t max_nr = 18u; /* 576 tokens: X=864 KiB + O=1,296 KiB = 2,160 KiB <= Page 1! */

    uint8_t *ov_end = vtcm->overlay_base + vtcm->overlay_bytes;
    uint8_t *cur = vtcm->overlay_base;
    const uint32_t max_nd = max_k_tile >> 5;
    uint8_t *w_crot = vis_vtcm_bump(&cur, ov_end, (size_t)max_nc * max_nd * 2048u, 2048u, 1);
    uint8_t *x_crot = vis_vtcm_bump(&cur, ov_end, (size_t)max_nr * max_nd * 2048u, 2048u, 1);
    uint8_t *o_crot = vis_vtcm_bump(&cur, ov_end, (size_t)max_nr * max_nc * 2048u, 2048u, 1);
    if (!w_crot || !x_crot || !o_crot) return 1;

    float *sc_w = (float *)vis_alloc_aligned_uninit(128u, (size_t)max_nc * 32u * sizeof(float));
    float *sc_x = (float *)vis_alloc_aligned_uninit(128u, (size_t)max_nr * 32u * sizeof(float));
    if (!sc_w || !sc_x) { free(sc_x); free(sc_w); return 1; }

    int hmx_rc = Q4_OK;
    for (uint32_t k0 = 0u; k0 < K_patch && hmx_rc == Q4_OK; k0 += max_k_tile) {
        const uint32_t k_tile = (k0 + max_k_tile <= K_patch) ? max_k_tile : (K_patch - k0);
        const uint32_t nd = k_tile >> 5;
        const int is_last_k = (k0 + k_tile >= K_patch) ? 1 : 0;
        const uint32_t acc_flag = (k0 > 0u) ? 1u : 0u;

        for (uint32_t n0 = 0u; n0 < D && hmx_rc == Q4_OK; n0 += max_nc * 32u) {
            const uint32_t n_blk  = (n0 + max_nc * 32u <= D) ? (max_nc * 32u) : (D - n0);
            const uint32_t nc_blk = n_blk >> 5;

            vis_pe_wpack_job_t wpj = {
                W_eff, w_crot, sc_w, ddr_work, ddr_work_stride, n0, nc_blk, k0, k_tile, K_patch
            };
            q4_pool_dispatch(sess, vis_pe_wpack_worker, &wpj);

            for (uint32_t m0 = 0u; m0 < N && hmx_rc == Q4_OK; m0 += max_nr * 32u) {
                const uint32_t m_blk  = (m0 + max_nr * 32u <= N) ? (max_nr * 32u) : (N - m0);
                const uint32_t nr_blk = (m_blk + 31u) >> 5;

                vis_pe_xpack_job_t xpj = {
                    X, x_crot, sc_x, ddr_work, ddr_work_stride, m0, m_blk, nr_blk, k0, k_tile, K_patch
                };
                q4_pool_dispatch(sess, vis_pe_xpack_worker, &xpj);

                vis_hmx_hf_cb_arg_t ha = {
                    x_crot, w_crot, o_crot, vtcm->hmx_bias_id,
                    nr_blk | (nc_blk << 8) | (nd << 16),
                    nc_blk | (1u << 8) | ((uint32_t)(use_nop ? 1u : 0u) << 16)
                };
                hmx_rc = q4_session_hmx_submit(sess, vis_hmx_hf_grid_cb, &ha);
                if (hmx_rc == Q4_OK) hmx_rc = q4_session_hmx_wait(sess);
                if (hmx_rc != Q4_OK) break;

                vis_pe_epi_job_t epj = {
                    o_crot, sc_x, sc_w, (is_last_k && bias) ? (bias + n0) : NULL,
                    Y + (size_t)m0 * D + n0, ddr_work, ddr_work_stride,
                    m_blk, nr_blk, nc_blk, D, acc_flag
                };
                q4_pool_dispatch(sess, vis_pe_epi_worker, &epj);
            }
        }
    }
    free(sc_x);
    free(sc_w);
    return (hmx_rc == Q4_OK) ? Q4_OK : 1;
}
#endif

/* ============================================================================
 * 6. Mode D (Map 5.2B) INT8 Deep-HMX ViT Linear Engine (Hexagon v81/v79/v85)
 *    - Dynamic 4,000 KiB post-wgt_crot VTCM partitioning (0 q4_vtcm_layout.h edits!)
 *    - Flattened si-outer / ki-inner single-stream pipeline:
 *        * VTCM FP32 super-tile accumulation (out_acc_vtcm) -> 1.0x DDR Y writes!
 *        * Fused FC1 gelu_pytorch_tanh in L1D on final ki (-1.04 GiB ffn_buf DDR, -27 barriers!)
 *        * Fused PROJ/FC2 add_res + bias on final ki (-1.21 GiB x DDR, -54 vis_bias_init barriers!)
 *        * Double-buffered act_crot_vtcm[0..1] overlapping DDR->VTCM act copy behind HMX on FC2!
 *    - Zero scalar VTCM accesses; 100% 4 MiB TLB page safe!
 * ========================================================================== */
#ifdef __hexagon__
typedef struct {
    const float    *X;
    uint8_t        *act_dst_base;  /* VTCM act_crot or reusable DDR act_ddr_pool */
    uint8_t        *rm_pool_base;  /* per-worker 40 KiB tmp_a_rm in VTCM tail (0 scalar VTCM!) */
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
    uint8_t          *act_crot_vtcm[2];/* [0] holds all k_chunks if act_all_in_vtcm; else ping-pong! */
    const uint8_t    *act_crot_ddr;    /* Pre-quantized DDR act_crot when !act_all_in_vtcm */
    int               act_all_in_vtcm; /* 1 if all k_chunks fit inside act_crot_vtcm[0] */
    int               act_double_buf;  /* 1 if act_crot_vtcm[1] overlaps DDR->VTCM copy behind HMX */
    uint8_t          *out_crot[2];     /* 2 x VIS_HMX_SUPER_PAIRS * n_m * 4 KiB */
    float            *out_acc_vtcm;    /* Non-NULL: VIS_HMX_SUPER_PAIRS * n_m * 32 * 64 f32 in VTCM! */
    uint32_t         *bias_buf[2];     /* 2 x 2 KiB */
    float            *sc_w_eff[3];     /* 3 x 1 KiB */
    float            *sx_all;          /* L1D DDR [n_k_chunks, n_m * 32] */
    uint8_t          *ddr_work;        /* L1D DDR [nw, 256 KiB] */
    uint32_t          ddr_work_stride;
    float            *Y_mbase;
    const float      *bias_f32;        /* Fused bias (applied on ki==0 if !add_res, final ki if add_res) */
    int               add_res;         /* 0 => overwrite; 1 => accumulate onto Y + bias */
    int               do_gelu_tanh;    /* 1 => fuse gelu_pytorch_tanh on final ki in L1D! */
    uint32_t          N_out;
    uint32_t          K_full;
    uint32_t          n_k_chunks;
    uint32_t          k0_arr[VIS_HMX_MAX_KCHUNKS];
    uint32_t          kv_arr[VIS_HMX_MAX_KCHUNKS];
    uint32_t          kc_arr[VIS_HMX_MAX_KCHUNKS];
    size_t            act_off[VIS_HMX_MAX_KCHUNKS];
    uint32_t          dtype;
    uint32_t          rs;
    uint32_t          n_pairs;         /* ceil(N_out / 64) */
    uint32_t          chunk_pairs;
    uint32_t          n_chunks;
    uint32_t          n_m;             /* ceil(M_blk / 32) <= 32 */
    uint32_t          mb[32];
    int               use_udma;
    int               use_nop;
    int               hmx_err;
    vis_hmx_cb_arg_t  hmx_args[2];
    vis_barrier_t     bar;
};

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
                const size_t z_off = (size_t)(nb_val - 1u) * 34u + 2u + tail_rem;
                memset(rp_e + z_off, 0, (size_t)(32u - tail_rem));
                memset(rp_o + z_off, 0, (size_t)(32u - tail_rem));
            }
            q4_hvx_q8_0_prep_rowpair_v81(rp_e, rp_o, nb_n64,
                                         w_s8 + (size_t)r * 64u,
                                         &sc_f32[r], tmp_512b);
        }
    } else {
        if (valid_rows < 32u) {
            memset(w_s8, 0, (size_t)n64 * 2048u);
            memset(sc_f32, 0, 32u * sizeof(float));
        }
        for (uint32_t r = 0u; r < valid_rows; r++) {
            const uint8_t *src_r = raw_half + (size_t)r * rs;
            float d = 0.0f;
            if (p->use_udma) {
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

/* Drain one 64-col L1D row (yt_64) -> DDR dst_y with optional fused add_res, bias, and gelu_tanh!
 * Uses pure ASM q4_hvx_vec_add_f32_v81 + q4_hvx_gelu_tanh_f32_v81 (0 C qf32 ops!). */
static inline void vis_hmx_drain_row64(float *yt_64, float *tmp_64, float *dst_y,
                                       const float *bias_64_or_null,
                                       uint32_t valid_c, int add_res, int do_gelu_tanh) {
    if (add_res) {
        if (valid_c == 64u) {
            *((HVX_Vector *)(tmp_64 + 0u))  = *((const vis_hvx_u_t *)(dst_y + 0u));
            *((HVX_Vector *)(tmp_64 + 32u)) = *((const vis_hvx_u_t *)(dst_y + 32u));
            q4_hvx_vec_add_f32_v81(yt_64, yt_64, tmp_64, 64u);
            if (bias_64_or_null) {
                *((HVX_Vector *)(tmp_64 + 0u))  = *((const vis_hvx_u_t *)(bias_64_or_null + 0u));
                *((HVX_Vector *)(tmp_64 + 32u)) = *((const vis_hvx_u_t *)(bias_64_or_null + 32u));
                q4_hvx_vec_add_f32_v81(yt_64, yt_64, tmp_64, 64u);
            }
            if (do_gelu_tanh) q4_hvx_gelu_tanh_f32_v81(yt_64, 64u);
            *((vis_hvx_u_t *)(dst_y + 0u))  = *((const HVX_Vector *)(yt_64 + 0u));
            *((vis_hvx_u_t *)(dst_y + 32u)) = *((const HVX_Vector *)(yt_64 + 32u));
        } else {
            for (uint32_t c = 0u; c < valid_c; c++) {
                yt_64[c] += dst_y[c] + (bias_64_or_null ? bias_64_or_null[c] : 0.0f);
            }
            if (do_gelu_tanh) q4_hvx_gelu_tanh_f32_v81(yt_64, 64u);
            memcpy(dst_y, yt_64, (size_t)valid_c * sizeof(float));
        }
    } else {
        if (do_gelu_tanh) q4_hvx_gelu_tanh_f32_v81(yt_64, 64u);
        if (valid_c == 64u) {
            *((vis_hvx_u_t *)(dst_y + 0u))  = *((const HVX_Vector *)(yt_64 + 0u));
            *((vis_hvx_u_t *)(dst_y + 32u)) = *((const HVX_Vector *)(yt_64 + 32u));
        } else {
            memcpy(dst_y, yt_64, (size_t)valid_c * sizeof(float));
        }
    }
}

static void vis_hmx_epi_super_slice(const vis_hmx_pipe_t *p, uint32_t hslot, uint32_t sc_slot,
                                    uint32_t pair_start, uint32_t n_sub_pairs, uint32_t ki,
                                    uint32_t wid, uint32_t nw) {
    uint32_t tot_rp = 0u;
    for (uint32_t mi = 0u; mi < p->n_m; mi++) tot_rp += (p->mb[mi] + 1u) >> 1;
    const uint32_t total_jobs = n_sub_pairs * tot_rp;
    const int      is_first   = (ki == 0u) ? 1 : 0;
    const int      is_last    = (ki + 1u == p->n_k_chunks) ? 1 : 0;
    const uint32_t ng_word    = 1u | 0x80000000u; /* 1 chunk, accumulate */
    const size_t   out_pair_b = (size_t)p->n_m * 4096u;
    const size_t   acc_pair_f = (size_t)p->n_m * 32u * 64u;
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

        if (p->out_acc_vtcm != NULL) {
            /* VTCM FP32 Accumulation Path (1.0x DDR writes on Y, 0 scalar VTCM accesses!) */
            float *acc_base = p->out_acc_vtcm + (size_t)sp * acc_pair_f + (size_t)(mi * 32u) * 64u;
            float *aa = acc_base + (size_t)ra * 64u;
            float *ab = yb ? (acc_base + (size_t)rb * 64u) : NULL;
            if (is_first) {
                const float *bp = NULL;
                if (!p->add_res && p->bias_f32) {
                    if (valid_c == 64u) {
                        bp = p->bias_f32 + col_base;
                    } else {
                        memcpy(btmp, p->bias_f32 + col_base, (size_t)valid_c * sizeof(float));
                        memset(btmp + valid_c, 0, (size_t)(64u - valid_c) * sizeof(float));
                        bp = btmp;
                    }
                }
                if (is_last) {
                    /* n_k_chunks == 1: epilogue straight into L1D yt_a/yt_b (0 VTCM acc roundtrip!) */
                    q4_hmx_epilogue_rowpair_bias_f32_v81(oc + (size_t)rp * 64u, sc, sxa, sxb,
                                                         bp, yt_a, yb ? yt_b : NULL);
                    const float *b_res = (p->add_res && p->bias_f32) ? (p->bias_f32 + col_base) : NULL;
                    vis_hmx_drain_row64(yt_a, btmp, ya, b_res, valid_c, p->add_res, p->do_gelu_tanh);
                    if (yb) vis_hmx_drain_row64(yt_b, btmp, yb, b_res, valid_c, p->add_res, p->do_gelu_tanh);
                } else {
                    q4_hmx_epilogue_rowpair_bias_f32_v81(oc + (size_t)rp * 64u, sc, sxa, sxb,
                                                         bp, aa, ab);
                }
            } else {
                q4_hmx_epilogue_rowpair_f32_v81(oc + (size_t)rp * 64u, sc, sxa, sxb,
                                                ng_word, aa, ab);
                if (is_last) {
                    /* Pure 128B HVX vmem VTCM -> L1D copy (0 scalar VTCM!) + fused GELU/residual */
                    *((HVX_Vector *)(yt_a + 0u))  = *((const HVX_Vector *)(aa + 0u));
                    *((HVX_Vector *)(yt_a + 32u)) = *((const HVX_Vector *)(aa + 32u));
                    const float *b_res = (p->add_res && p->bias_f32) ? (p->bias_f32 + col_base) : NULL;
                    vis_hmx_drain_row64(yt_a, btmp, ya, b_res, valid_c, p->add_res, p->do_gelu_tanh);
                    if (yb) {
                        *((HVX_Vector *)(yt_b + 0u))  = *((const HVX_Vector *)(ab + 0u));
                        *((HVX_Vector *)(yt_b + 32u)) = *((const HVX_Vector *)(ab + 32u));
                        vis_hmx_drain_row64(yt_b, btmp, yb, b_res, valid_c, p->add_res, p->do_gelu_tanh);
                    }
                }
            }
            continue;
        }

        /* Fallback DDR Accumulation Path (when out_acc_vtcm does not fit for very large n_m) */
        const int overwrite = (is_first && !p->add_res) ? 1 : 0;
        if (valid_c == 64u && !(is_last && (p->do_gelu_tanh || (p->add_res && p->bias_f32)))) {
            if (overwrite) {
                const float *bp = p->bias_f32 ? (p->bias_f32 + col_base) : NULL;
                q4_hmx_epilogue_rowpair_bias_f32_v81(oc + (size_t)rp * 64u, sc, sxa, sxb, bp, ya, yb);
            } else {
                q4_hmx_epilogue_rowpair_f32_v81(oc + (size_t)rp * 64u, sc, sxa, sxb, ng_word, ya, yb);
            }
        } else {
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
            if (is_last && p->add_res && p->bias_f32) {
                const float *bp = p->bias_f32 + col_base;
                for (uint32_t c = 0u; c < valid_c; c++) {
                    yt_a[c] += bp[c];
                    if (yb) yt_b[c] += bp[c];
                }
            }
            if (is_last && p->do_gelu_tanh) {
                q4_hvx_gelu_tanh_f32_v81(yt_a, 64u);
                if (yb) q4_hvx_gelu_tanh_f32_v81(yt_b, 64u);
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

static inline void vis_hmx_copy_act_slice(const vis_hmx_pipe_t *p, uint32_t ki, uint32_t aslot,
                                          uint32_t wid, uint32_t nw) {
    const size_t abytes = (size_t)p->n_m * p->kc_arr[ki] * 64u;
    const uint32_t tot_v = (uint32_t)(abytes >> 7);
    const uint32_t vpw = (tot_v + nw - 1u) / nw;
    const uint32_t v0  = wid * vpw;
    if (v0 < tot_v) {
        uint32_t vc = (v0 + vpw <= tot_v) ? vpw : (tot_v - v0);
        q4_hvx_copy_vecs_v81(p->act_crot_vtcm[aslot] + (size_t)v0 * 128u,
                             p->act_crot_ddr + p->act_off[ki] + (size_t)v0 * 128u, vc);
    }
}

/* Flattened si-outer / ki-inner 3-way pipeline (uDMA + 8T HVX prep/act/epi + q4-hmx-q)!
 *   - 1.00x DDR weight reads (all (si, ki) execute against resident vcur)
 *   - 1.00x DDR Y writes (VTCM out_acc_vtcm + fused GELU + fused add_res+bias!)
 *   - 1 prime + 1 drain per N_chunk (89% overlap on FC2, 0 per-ki bubbles!)
 *   - Overlapped act_crot_vtcm[0..1] DDR->VTCM copy behind HMX when !act_all_in_vtcm! */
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
            if (n_other > 0u) vis_barrier_sync(&p->bar, wid, n_other, &seq);
            vcur = p->wgt_raw[cslot];
        } else {
            vcur = p->src->host_ptr + (size_t)(p->w_file_off + (uint64_t)p0 * pair_bytes);
        }

        const uint32_t n_st = (pc + VIS_HMX_SUPER_PAIRS - 1u) / VIS_HMX_SUPER_PAIRS;
        const uint32_t total_steps = n_st * p->n_k_chunks;

        if (n_other == 0u) {
            for (uint32_t step = 0u; step < total_steps; step++) {
                const uint32_t si  = step / p->n_k_chunks;
                const uint32_t ki  = step - si * p->n_k_chunks;
                const uint32_t sp0 = si * VIS_HMX_SUPER_PAIRS;
                const uint32_t sb  = (sp0 + VIS_HMX_SUPER_PAIRS <= pc) ? VIS_HMX_SUPER_PAIRS : (pc - sp0);
                const uint8_t *act_base;
                if (p->act_all_in_vtcm) {
                    act_base = p->act_crot_vtcm[0] + p->act_off[ki];
                } else {
                    vis_hmx_copy_act_slice(p, ki, 0u, 0u, 1u);
                    act_base = p->act_crot_vtcm[0];
                }
                vis_hmx_prep_super_slice(p, vcur + (size_t)sp0 * pair_bytes, p0 + sp0, sb, ki, 0u, 0u, 0u, 1u);
                p->hmx_args[0].n_sub_pairs = sb;
                p->hmx_args[0].k_chunk     = p->kc_arr[ki];
                p->hmx_args[0].act_base    = act_base;
                int hrc = q4_session_hmx_submit(p->sess, vis_hmx_tile_cb, &p->hmx_args[0]);
                if (hrc == Q4_OK) hrc = q4_session_hmx_wait(p->sess);
                if (hrc != Q4_OK) { p->hmx_err = hrc; break; }
                vis_hmx_epi_super_slice(p, 0u, 0u, p0 + sp0, sb, ki, 0u, 1u);
            }
            if (p->hmx_err != Q4_OK) break;
            continue;
        }

        /* Prime step 0 (si=0, ki=0) into slot 0 */
        {
            const uint32_t sb0 = (VIS_HMX_SUPER_PAIRS <= pc) ? VIS_HMX_SUPER_PAIRS : pc;
            if (!p->act_all_in_vtcm) {
                vis_hmx_copy_act_slice(p, 0u, 0u, wid, nw);
            }
            vis_hmx_prep_super_slice(p, vcur, p0, sb0, 0u, 0u, 0u, wid, nw);
            vis_barrier_sync(&p->bar, wid, n_other, &seq);
        }

        for (uint32_t step = 0u; step < total_steps; step++) {
            const uint32_t cur = step & 1u;
            const uint32_t nxt = cur ^ 1u;
            const uint32_t si  = step / p->n_k_chunks;
            const uint32_t ki  = step - si * p->n_k_chunks;
            const uint32_t sp0 = si * VIS_HMX_SUPER_PAIRS;
            const uint32_t sb  = (sp0 + VIS_HMX_SUPER_PAIRS <= pc) ? VIS_HMX_SUPER_PAIRS : (pc - sp0);

            const uint8_t *act_base;
            if (p->act_all_in_vtcm) {
                act_base = p->act_crot_vtcm[0] + p->act_off[ki];
            } else if (p->act_double_buf) {
                act_base = p->act_crot_vtcm[cur];
            } else {
                if (step > 0u) {
                    vis_hmx_copy_act_slice(p, ki, 0u, wid, nw);
                    vis_barrier_sync(&p->bar, wid, n_other, &seq);
                }
                act_base = p->act_crot_vtcm[0];
            }

            int sub_rc = Q4_OK;
            if (wid == 0u) {
                p->hmx_args[cur].n_sub_pairs = sb;
                p->hmx_args[cur].k_chunk     = p->kc_arr[ki];
                p->hmx_args[cur].act_base    = act_base;
                sub_rc = q4_session_hmx_submit(p->sess, vis_hmx_tile_cb, &p->hmx_args[cur]);
            }
            if (step > 0u) {
                const uint32_t p_si  = (step - 1u) / p->n_k_chunks;
                const uint32_t p_ki  = (step - 1u) - p_si * p->n_k_chunks;
                const uint32_t p_sp0 = p_si * VIS_HMX_SUPER_PAIRS;
                const uint32_t p_sb  = (p_sp0 + VIS_HMX_SUPER_PAIRS <= pc) ? VIS_HMX_SUPER_PAIRS : (pc - p_sp0);
                vis_hmx_epi_super_slice(p, nxt, (step - 1u) % 3u, p0 + p_sp0, p_sb, p_ki, wid, nw);
            }
            if (step + 1u < total_steps) {
                const uint32_t n_si  = (step + 1u) / p->n_k_chunks;
                const uint32_t n_ki  = (step + 1u) - n_si * p->n_k_chunks;
                const uint32_t n_sp0 = n_si * VIS_HMX_SUPER_PAIRS;
                const uint32_t n_sb  = (n_sp0 + VIS_HMX_SUPER_PAIRS <= pc) ? VIS_HMX_SUPER_PAIRS : (pc - n_sp0);
                if (!p->act_all_in_vtcm && p->act_double_buf) {
                    vis_hmx_copy_act_slice(p, n_ki, nxt, wid, nw);
                }
                vis_hmx_prep_super_slice(p, vcur + (size_t)n_sp0 * pair_bytes, p0 + n_sp0, n_sb, n_ki,
                                         nxt, (step + 1u) % 3u, wid, nw);
            }
            if (wid == 0u) {
                int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->sess) : sub_rc;
                if (wrc != Q4_OK) {
                    __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
                }
            }
            vis_barrier_sync(&p->bar, wid, n_other, &seq);
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        }
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        /* Drain final step epilogue */
        {
            const uint32_t last  = total_steps - 1u;
            const uint32_t l_si  = last / p->n_k_chunks;
            const uint32_t l_ki  = last - l_si * p->n_k_chunks;
            const uint32_t l_sp0 = l_si * VIS_HMX_SUPER_PAIRS;
            const uint32_t l_sb  = (l_sp0 + VIS_HMX_SUPER_PAIRS <= pc) ? VIS_HMX_SUPER_PAIRS : (pc - l_sp0);
            vis_hmx_epi_super_slice(p, last & 1u, last % 3u, p0 + l_sp0, l_sb, l_ki, wid, nw);
            if (ci + 1u < p->n_chunks) {
                vis_barrier_sync(&p->bar, wid, n_other, &seq);
            }
        }
    }
}

/* 4 MiB-TLB-safe dynamic VTCM layout planner for Mode D HMX Linear.
 * Because vis_vtcm_bump() is strictly monotone in (cur, bytes), any layout that succeeds
 * for max_nm is mathematically guaranteed to succeed for every tail chunk n_m <= max_nm! */
typedef struct {
    uint8_t  *act_v0;
    uint8_t  *act_v1;
    uint8_t  *out_crot0;
    uint8_t  *out_crot1;
    float    *out_acc_vtcm;
    uint32_t *bias0;
    uint32_t *bias1;
    float    *sc0;
    float    *sc1;
    float    *sc2;
    uint8_t  *rm_pool_base;
    int       all_in_vtcm;
    int       act_db;
} vis_hmx_dyn_layout_t;

static int vis_plan_hmx_dyn_vtcm(uint8_t *dyn_base, uint8_t *dyn_end,
                                 uint32_t n_m, size_t tot_act_bytes,
                                 size_t max_chunk_act_bytes, size_t rm_total,
                                 vis_hmx_dyn_layout_t *out) {
    memset(out, 0, sizeof(*out));
    if (n_m == 0u || dyn_base >= dyn_end) return 0;
    const size_t out_crot_b = (size_t)VIS_HMX_SUPER_PAIRS * n_m * 4096u;
    const size_t out_acc_b  = (size_t)VIS_HMX_SUPER_PAIRS * n_m * 32u * 64u * sizeof(float);

    /* Try 1: ALL act_crot in VTCM + out_crot[0..1] + out_acc_vtcm (QKV/PROJ/FC1/Merger!) */
    uint8_t *cur = dyn_base;
    uint8_t *a0 = vis_vtcm_bump(&cur, dyn_end, tot_act_bytes, 2048u, 1);
    uint8_t *o0 = a0 ? vis_vtcm_bump(&cur, dyn_end, out_crot_b, 2048u, 1) : NULL;
    uint8_t *o1 = o0 ? vis_vtcm_bump(&cur, dyn_end, out_crot_b, 2048u, 1) : NULL;
    uint8_t *b0 = o1 ? vis_vtcm_bump(&cur, dyn_end, 2048u, 256u, 1) : NULL;
    uint8_t *b1 = b0 ? vis_vtcm_bump(&cur, dyn_end, 2048u, 256u, 1) : NULL;
    uint8_t *s0 = b1 ? vis_vtcm_bump(&cur, dyn_end, 1024u, 128u, 0) : NULL;
    uint8_t *s1 = s0 ? vis_vtcm_bump(&cur, dyn_end, 1024u, 128u, 0) : NULL;
    uint8_t *s2 = s1 ? vis_vtcm_bump(&cur, dyn_end, 1024u, 128u, 0) : NULL;
    if (s2) {
        out->all_in_vtcm = 1;
        out->act_v0 = a0; out->out_crot0 = o0; out->out_crot1 = o1;
        out->bias0 = (uint32_t *)b0; out->bias1 = (uint32_t *)b1;
        out->sc0 = (float *)s0; out->sc1 = (float *)s1; out->sc2 = (float *)s2;
        uint8_t *acc_p = vis_vtcm_bump(&cur, dyn_end, out_acc_b, 128u, 0);
        if (acc_p) out->out_acc_vtcm = (float *)acc_p;
        /* rm_pool runs BEFORE pipe starts; reuse disjoint [a0 + tot_act_bytes .. dyn_end) or [dyn_base .. a0)! */
        uint8_t *rm_cur = a0 + tot_act_bytes;
        out->rm_pool_base = vis_vtcm_bump(&rm_cur, dyn_end, rm_total, 128u, 0);
        if (!out->rm_pool_base && a0 > dyn_base) {
            rm_cur = dyn_base;
            out->rm_pool_base = vis_vtcm_bump(&rm_cur, a0, rm_total, 128u, 0);
        }
        return 1;
    }

    /* Try 2: Double-buffered act_crot[0..1] + out_crot[0..1] + out_acc_vtcm (FC2!) */
    cur = dyn_base;
    a0 = vis_vtcm_bump(&cur, dyn_end, max_chunk_act_bytes, 2048u, 1);
    uint8_t *a1 = a0 ? vis_vtcm_bump(&cur, dyn_end, max_chunk_act_bytes, 2048u, 1) : NULL;
    o0 = a1 ? vis_vtcm_bump(&cur, dyn_end, out_crot_b, 2048u, 1) : NULL;
    o1 = o0 ? vis_vtcm_bump(&cur, dyn_end, out_crot_b, 2048u, 1) : NULL;
    b0 = o1 ? vis_vtcm_bump(&cur, dyn_end, 2048u, 256u, 1) : NULL;
    b1 = b0 ? vis_vtcm_bump(&cur, dyn_end, 2048u, 256u, 1) : NULL;
    s0 = b1 ? vis_vtcm_bump(&cur, dyn_end, 1024u, 128u, 0) : NULL;
    s1 = s0 ? vis_vtcm_bump(&cur, dyn_end, 1024u, 128u, 0) : NULL;
    s2 = s1 ? vis_vtcm_bump(&cur, dyn_end, 1024u, 128u, 0) : NULL;
    if (s2) {
        out->act_db = 1;
        out->act_v0 = a0; out->act_v1 = a1; out->out_crot0 = o0; out->out_crot1 = o1;
        out->bias0 = (uint32_t *)b0; out->bias1 = (uint32_t *)b1;
        out->sc0 = (float *)s0; out->sc1 = (float *)s1; out->sc2 = (float *)s2;
        uint8_t *acc_p = vis_vtcm_bump(&cur, dyn_end, out_acc_b, 128u, 0);
        if (acc_p) out->out_acc_vtcm = (float *)acc_p;
        /* act_pack writes DDR pool, so full [dyn_base .. dyn_end) is free for rm_pool! */
        uint8_t *rm_cur = dyn_base;
        out->rm_pool_base = vis_vtcm_bump(&rm_cur, dyn_end, rm_total, 128u, 0);
        return 1;
    }
    return 0;
}

/* Mode D HMX Linear wrapper: Y[M_rows, N_out] = [gelu_tanh](X[M_rows, K] @ W^T + bias [+ Y]). */
static int vis_linear_try_hmx_v81(q4_dsp_session_t *sess, q4_vtcm_arena_t *vtcm,
                                  q4_dma_ctx_t *dma, const q4_vis_src_t *src,
                                  const q4_vis_tensor_desc_t *tw, uint32_t rs,
                                  const float *X, const float *bias, float *Y,
                                  uint32_t M_rows, uint32_t N_out, uint32_t K,
                                  int add_res, int do_gelu_tanh, uint32_t step_flags,
                                  uint8_t *ddr_work, uint32_t ddr_work_stride,
                                  float *sx_ddr, float *pad_ddr,
                                  uint8_t **act_ddr_pool_io, size_t *act_ddr_cap_io,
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

    uint32_t sum_kc = 0u, max_kc = 0u;
    for (uint32_t ki = 0u; ki < n_k_chunks; ki++) {
        uint32_t k0 = ki * base_k_chunk;
        uint32_t kv = (k0 + base_k_chunk <= K) ? base_k_chunk : (K - k0);
        uint32_t kc = (kv + 63u) & ~63u;
        sum_kc += kc;
        if (kc > max_kc) max_kc = kc;
    }
    if (max_kc == 0u) return 1;

    /* Dynamic contiguous post-wgt_crot VTCM region (4,000 KiB on 8 MiB v81, 5,824 KiB on 12 MiB v85!) */
    uint8_t *dyn_base  = vtcm->vis.act_crot;
    size_t   dyn_bytes = vtcm->vis.act_crot_bytes;
    int      dyn_contig = 0;
    if (vtcm->vis.out_f32   == vtcm->vis.act_crot  + vtcm->vis.act_crot_bytes &&
        vtcm->vis.attn_tile == vtcm->vis.out_f32   + vtcm->vis.out_f32_bytes  &&
        vtcm->vis.misc      == vtcm->vis.attn_tile + vtcm->vis.attn_tile_bytes) {
        dyn_bytes  = (size_t)vtcm->vis.act_crot_bytes + vtcm->vis.out_f32_bytes +
                     vtcm->vis.attn_tile_bytes + vtcm->vis.misc_bytes;
        dyn_contig = 1;
    }
    uint8_t *dyn_end = dyn_base + dyn_bytes;

    /* Choose AND 4 MiB-page-validate max_nm BEFORE entering m_base loop (never overflow legacy Map 5.2B!) */
    const uint32_t nw_act = q4_session_n_workers(sess);
    const uint32_t rm_stride = 40960u; /* 40 KiB >= 32 * 576 * 2 B (128B aligned) */
    const size_t   rm_total  = (size_t)nw_act * rm_stride;
    uint32_t n_m_cap = (M_rows + 31u) >> 5;
    if (n_m_cap > 32u) n_m_cap = 32u;
    uint32_t max_nm = 18u;
    int use_dyn_layout = 0;
    vis_hmx_dyn_layout_t lay;

    if (dyn_contig) {
        /* 28 * (72 + 32 + 32) KiB + 16 KiB = 3,824 KiB <= 4,000 KiB! */
        const size_t per_nm_all = (size_t)sum_kc * 64u +
                                  (size_t)VIS_HMX_SUPER_PAIRS * 8192u +
                                  (size_t)VIS_HMX_SUPER_PAIRS * 8192u;
        if (n_k_chunks <= 2u && dyn_bytes >= 32u * 1024u + per_nm_all) {
            uint32_t fit_nm = (uint32_t)((dyn_bytes - 32u * 1024u) / per_nm_all);
            if (fit_nm > 32u) fit_nm = 32u;
            if (fit_nm >= 18u) max_nm = fit_nm;
        } else {
            /* FC2 / multi-chunk: reserve 2x single-chunk act_crot + out_crot[0..1] + out_acc_vtcm */
            const size_t per_nm_db = (size_t)2u * max_kc * 64u +
                                     (size_t)VIS_HMX_SUPER_PAIRS * 16384u;
            if (dyn_bytes >= 32u * 1024u + per_nm_db) {
                uint32_t fit_nm = (uint32_t)((dyn_bytes - 32u * 1024u) / per_nm_db);
                if (fit_nm > 32u) fit_nm = 32u;
                if (fit_nm >= 18u) max_nm = fit_nm;
            }
        }
        if (max_nm > n_m_cap) max_nm = n_m_cap;
        /* Shrink max_nm until the actual 4 MiB-TLB-guarded planner succeeds on this VTCM base! */
        while (max_nm > 0u) {
            if (vis_plan_hmx_dyn_vtcm(dyn_base, dyn_end, max_nm,
                                      (size_t)max_nm * sum_kc * 64u,
                                      (size_t)max_nm * max_kc * 64u,
                                      rm_total, &lay)) {
                use_dyn_layout = 1;
                break;
            }
            max_nm--;
        }
    }
    if (!use_dyn_layout) {
        /* Legacy Map 5.2B static layout: out_crot[0..1] are strictly 288 KiB = 18 tiles each! */
        if (vtcm->vis.out_f32_bytes < 712u * 1024u) return 1;
        uint32_t leg_nm = vtcm->vis.act_crot_bytes / (max_kc * 64u);
        if (leg_nm > 18u) leg_nm = 18u;
        if (leg_nm > n_m_cap) leg_nm = n_m_cap;
        max_nm = leg_nm;
    }
    if (max_nm == 0u) return 1;

    const uint32_t n_pairs = (N_out + 63u) >> 6;
    const size_t pair_bytes = (size_t)64u * rs;
    const int use_udma = (dma && dma->udma_enabled && pair_bytes + 256u <= vtcm->vis.wgt_raw_bytes) ? 1 : 0;
    if (!use_udma && !src->host_ptr) {
        return Q4_ERR_DMA_FAULT;
    }

    uint32_t chunk_pairs = n_pairs;
    if (use_udma) {
        uint32_t max_p = (vtcm->vis.wgt_raw_bytes - 256u) / (uint32_t)pair_bytes;
        if (max_p == 0u) max_p = 1u;
        if (n_pairs <= max_p) {
            chunk_pairs = n_pairs;
        } else {
            chunk_pairs = max_p;
            if (chunk_pairs > (n_pairs >> 1)) chunk_pairs = n_pairs >> 1;
            if (chunk_pairs == 0u) chunk_pairs = 1u;
        }
        /* For multi-chunk FC2 (K=4304, n_k_chunks>=4): cap chunk_pairs to a multiple of
         * VIS_HMX_SUPER_PAIRS (4 -> 1 balanced super-tile) to avoid skewed 4+1 tail bubbles! */
        if (n_k_chunks >= 4u && chunk_pairs > VIS_HMX_SUPER_PAIRS) {
            chunk_pairs = (chunk_pairs / VIS_HMX_SUPER_PAIRS) * VIS_HMX_SUPER_PAIRS;
        }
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
        size_t max_chunk_act_bytes = 0u;
        for (uint32_t ki = 0u; ki < n_k_chunks; ki++) {
            uint32_t k0 = ki * base_k_chunk;
            uint32_t kv = (k0 + base_k_chunk <= K) ? base_k_chunk : (K - k0);
            uint32_t kc = (kv + 63u) & ~63u;
            pipe.k0_arr[ki]  = k0;
            pipe.kv_arr[ki]  = kv;
            pipe.kc_arr[ki]  = kc;
            pipe.act_off[ki] = tot_act_bytes;
            size_t cb = (size_t)n_m * kc * 64u;
            tot_act_bytes += cb;
            if (cb > max_chunk_act_bytes) max_chunk_act_bytes = cb;
        }

        /* Plan dynamic VTCM sub-layout (strictly 4 MiB TLB page safe!) */
        uint8_t *rm_pool_ddr = NULL;
        int dyn_ok = use_dyn_layout &&
            vis_plan_hmx_dyn_vtcm(dyn_base, dyn_end, n_m, tot_act_bytes,
                                  max_chunk_act_bytes, rm_total, &lay);
        if (!dyn_ok) {
            /* Legacy Map 5.2B static layout strictly requires n_m <= 18 and single-chunk fit! */
            if (n_m > 18u || max_chunk_act_bytes > (size_t)vtcm->vis.act_crot_bytes ||
                vtcm->vis.out_f32_bytes < 712u * 1024u) {
                return (m_base == 0u) ? 1 : Q4_ERR_INTERNAL;
            }
            memset(&lay, 0, sizeof(lay));
            lay.all_in_vtcm  = (tot_act_bytes <= (size_t)vtcm->vis.act_crot_bytes) ? 1 : 0;
            lay.act_v0       = vtcm->vis.act_crot;
            lay.out_crot0    = vtcm->vis.out_f32 + 128u * 1024u;
            lay.out_crot1    = vtcm->vis.out_f32 + 416u * 1024u;
            lay.bias0        = (uint32_t *)(vtcm->vis.out_f32 + 704u * 1024u);
            lay.bias1        = (uint32_t *)(vtcm->vis.out_f32 + 706u * 1024u);
            lay.sc0          = (float    *)(vtcm->vis.out_f32 + 708u * 1024u);
            lay.sc1          = (float    *)(vtcm->vis.out_f32 + 709u * 1024u);
            lay.sc2          = (float    *)(vtcm->vis.out_f32 + 710u * 1024u);
            if (rm_total <= (size_t)vtcm->vis.misc_bytes) lay.rm_pool_base = vtcm->vis.misc;
        }
        if (!lay.rm_pool_base) {
            rm_pool_ddr = (uint8_t *)vis_alloc_aligned_uninit(128u, rm_total);
            if (!rm_pool_ddr) return Q4_ERR_INTERNAL;
            lay.rm_pool_base = rm_pool_ddr;
        }

        uint8_t *act_dst_base = lay.act_v0;
        const uint8_t *act_ddr_ptr = NULL;
        if (!lay.all_in_vtcm) {
            if (!(*act_ddr_pool_io) || *act_ddr_cap_io < tot_act_bytes) {
                uint8_t *np = (uint8_t *)vis_alloc_aligned_uninit(128u, tot_act_bytes);
                if (!np) { free(rm_pool_ddr); return Q4_ERR_INTERNAL; }
                free(*act_ddr_pool_io);
                *act_ddr_pool_io = np;
                *act_ddr_cap_io  = tot_act_bytes;
            }
            act_dst_base = *act_ddr_pool_io;
            act_ddr_ptr  = *act_ddr_pool_io;
        }

        /* Kick off first N_chunk uDMA BEFORE quantizing activations (free overlap!) */
        if (use_udma) {
            uint32_t c0_p = (chunk_pairs < n_pairs) ? chunk_pairs : n_pairs;
            uint32_t c0_rows = c0_p * 64u;
            if (c0_rows > N_out) c0_rows = N_out;
            int drc = q4_dma_copy_async_1d_va64(dma, 0u, vtcm->vis.wgt_raw[0],
                                                src->base_va + tw->file_offset,
                                                (uint32_t)((size_t)c0_rows * rs), 1);
            if (drc != Q4_OK) { free(rm_pool_ddr); return Q4_ERR_DMA_FAULT; }
        }

        uint64_t t_act0 = vis_now_us();
        vis_hmx_act_pack_job_t apj;
        apj.X            = X;
        apj.act_dst_base = act_dst_base;
        apj.rm_pool_base = lay.rm_pool_base;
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

        pipe.sess             = sess;
        pipe.dma              = dma;
        pipe.src              = src;
        pipe.w_file_off       = tw->file_offset;
        pipe.wgt_raw[0]       = vtcm->vis.wgt_raw[0];
        pipe.wgt_raw[1]       = vtcm->vis.wgt_raw[1];
        pipe.wgt_crot[0]      = vtcm->vis.wgt_crot[0];
        pipe.wgt_crot[1]      = vtcm->vis.wgt_crot[1];
        pipe.act_crot_vtcm[0] = lay.act_v0;
        pipe.act_crot_vtcm[1] = lay.act_v1;
        pipe.act_crot_ddr     = act_ddr_ptr;
        pipe.act_all_in_vtcm  = lay.all_in_vtcm;
        pipe.act_double_buf   = lay.act_db;
        pipe.out_crot[0]      = lay.out_crot0;
        pipe.out_crot[1]      = lay.out_crot1;
        pipe.out_acc_vtcm     = lay.out_acc_vtcm;
        pipe.bias_buf[0]      = lay.bias0;
        pipe.bias_buf[1]      = lay.bias1;
        pipe.sc_w_eff[0]      = lay.sc0;
        pipe.sc_w_eff[1]      = lay.sc1;
        pipe.sc_w_eff[2]      = lay.sc2;
        pipe.sx_all           = sx_ddr;
        pipe.ddr_work         = ddr_work;
        pipe.ddr_work_stride  = ddr_work_stride;
        pipe.Y_mbase          = Y + (size_t)m_base * N_out;
        pipe.bias_f32         = bias;
        pipe.add_res          = add_res;
        pipe.do_gelu_tanh     = do_gelu_tanh;
        pipe.N_out            = N_out;
        pipe.K_full           = K;
        pipe.dtype            = tw->dtype;
        pipe.rs               = rs;
        pipe.n_pairs          = n_pairs;
        pipe.chunk_pairs      = use_udma ? chunk_pairs : n_pairs;
        pipe.n_chunks         = use_udma ? ((n_pairs + chunk_pairs - 1u) / chunk_pairs) : 1u;
        pipe.n_m              = n_m;
        for (uint32_t mi = 0u; mi < n_m; mi++) {
            uint32_t m0 = mi * 32u;
            pipe.mb[mi] = (m0 + 32u <= m_blk) ? 32u : (m_blk - m0);
        }
        pipe.use_udma         = use_udma;
        pipe.use_nop          = use_nop;
        pipe.hmx_err          = Q4_OK;
        pipe.hmx_args[0].p    = &pipe; pipe.hmx_args[0].hslot = 0u;
        pipe.hmx_args[1].p    = &pipe; pipe.hmx_args[1].hslot = 1u;
        uint64_t t_pipe0 = vis_now_us();
        q4_pool_dispatch(sess, vis_hmx_pipe_worker, &pipe);
        if (use_udma) (void)q4_dma_wait_all(dma);
        if (prof) prof->pipe_us += (vis_now_us() - t_pipe0);
        free(rm_pool_ddr);
        if (pipe.hmx_err != Q4_OK) {
            return pipe.hmx_err;
        }
    }
    return Q4_OK;
}
#endif /* __hexagon__ */

static int vis_linear(q4_dsp_session_t *sess, q4_vtcm_arena_t *vtcm, q4_dma_ctx_t *dma,
                      const q4_vis_src_t *src, const q4_vis_tensor_desc_t *tw, uint32_t rs,
                      const float *X, const float *bias, float *Y,
                      uint32_t M_rows, uint32_t N_out, uint32_t K,
                      int add_res, int do_gelu_tanh, uint32_t step_flags,
                      uint8_t *ddr_work, uint32_t ddr_work_stride,
                      float *sx_ddr, float *pad_ddr,
                      uint8_t **act_ddr_pool_io, size_t *act_ddr_cap_io,
                      uint8_t *w_ddr_buf, size_t w_ddr_cap,
                      float *row_tmp_base, uint32_t row_tmp_stride,
                      vis_prof_t *prof) {
    uint64_t t_lin0 = vis_now_us();
    int rc;
#ifdef __hexagon__
    int hrc = vis_linear_try_hmx_v81(sess, vtcm, dma, src, tw, rs,
                                     X, bias, Y, M_rows, N_out, K, add_res, do_gelu_tanh,
                                     step_flags, ddr_work, ddr_work_stride, sx_ddr, pad_ddr,
                                     act_ddr_pool_io, act_ddr_cap_io, prof);
    if (hrc == Q4_OK) {
        if (prof) prof->lin_us += (vis_now_us() - t_lin0);
        return Q4_OK;
    }
    if (hrc != 1) return hrc; /* Propagate real error (e.g. Q4_ERR_HMX_LOCK / DMA_FAULT) */
#else
    (void)vtcm; (void)dma; (void)step_flags;
    (void)ddr_work; (void)ddr_work_stride; (void)sx_ddr; (void)pad_ddr;
    (void)act_ddr_pool_io; (void)act_ddr_cap_io;
#endif
    rc = vis_linear_strip_ref(sess, src, tw->file_offset, tw->dtype, rs,
                              X, bias, Y, M_rows, 0u, N_out, N_out, K, add_res,
                              w_ddr_buf, w_ddr_cap, row_tmp_base, row_tmp_stride);
    if (rc == Q4_OK && do_gelu_tanh) {
        const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
        vis_gelu_job_t gj = { Y, M_rows * N_out, 1, use_ref };
        q4_pool_dispatch(sess, vis_gelu_worker, &gj);
    }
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
    uint8_t *ddr_bounce = (uint8_t *)vis_alloc_aligned_uninit(128u, bounce_cap);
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

    /* Allocate 128B-aligned workspace buffers (ZERO large stack arrays, uninit for overwritten mats!) */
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

    const uint32_t row_tmp_stride  = (max_k + 31u) & ~31u;
    const uint32_t ddr_work_stride = 256u * 1024u; /* 256 KiB/worker -> 0-malloc HVX72 qt_all <= 736! */
    const size_t   w_ddr_cap       = 256u * 1024u;
    const size_t   raw1d_cap       = (size_t)max_vec * 4u + 512u;

    const uint32_t mlp_blk = (N > 896u) ? 896u : N;
    const uint32_t m_blk   = (M > 512u) ? 512u : M;
    size_t sb_bytes = (size_t)N * 3u * D * sizeof(float);
    {
        size_t sz_ffn = (size_t)mlp_blk * FFN * sizeof(float);
        size_t sz_m1  = (size_t)m_blk   * MH  * sizeof(float);
        size_t sz_pe  = (size_t)D * K_patch   * sizeof(float);
        if (sz_ffn > sb_bytes) sb_bytes = sz_ffn;
        if (sz_m1  > sb_bytes) sb_bytes = sz_m1;
        if (sz_pe  > sb_bytes) sb_bytes = sz_pe;
    }

    float   *x            = (float   *)vis_alloc_aligned_uninit(128u, (size_t)N * D * sizeof(float));
    float   *hbuf         = (float   *)vis_alloc_aligned_uninit(128u, (size_t)N * D * sizeof(float));
    /* Single aliased scratch_big for 100% disjoint-lifetime w_eff / qkv / ffn_buf / m1
     * (-90.2 MiB peak CDSP PD heap at N=4096: 190.6 MiB -> 100.4 MiB!) */
    float   *scratch_big  = (float   *)vis_alloc_aligned_uninit(128u, sb_bytes);
    float   *qkv          = scratch_big;
    float   *ffn_buf      = scratch_big;
    float   *m1           = scratch_big;
    float   *nw_buf       = (float   *)vis_alloc_aligned(128u, (size_t)D * sizeof(float));
    float   *nb_buf       = (float   *)vis_alloc_aligned(128u, (size_t)D * sizeof(float));
    float   *bias_buf     = (float   *)vis_alloc_aligned(128u, (size_t)max_vec * sizeof(float));
    uint8_t *raw1d_tmp    = (uint8_t *)vis_alloc_aligned_uninit(128u, raw1d_cap);
    float   *rope_c       = (float   *)vis_alloc_aligned(128u, (size_t)N_sp * (HD >> 1) * sizeof(float));
    float   *rope_s       = (float   *)vis_alloc_aligned(128u, (size_t)N_sp * (HD >> 1) * sizeof(float));
    uint32_t *tx_arr      = (uint32_t *)vis_alloc_aligned(128u, (size_t)N_sp * sizeof(uint32_t));
    uint32_t *ty_arr      = (uint32_t *)vis_alloc_aligned(128u, (size_t)N_sp * sizeof(uint32_t));
    uint8_t *ddr_work     = (uint8_t *)vis_alloc_aligned_uninit(128u, (size_t)nw * ddr_work_stride);
    float   *row_tmp      = (float   *)vis_alloc_aligned_uninit(128u, (size_t)nw * row_tmp_stride * sizeof(float));
    uint8_t *w_ddr_buf    = (uint8_t *)vis_alloc_aligned_uninit(128u, w_ddr_cap);
    float   *sx_ddr       = (float   *)vis_alloc_aligned(128u, 12u * 32u * 32u * sizeof(float));
    float   *pad_ddr      = (float   *)vis_alloc_aligned(128u, (size_t)nw * 1024u * sizeof(float));
    uint8_t *act_ddr_pool = NULL;
    size_t   act_ddr_cap  = 0u;

    if (!x || !hbuf || !scratch_big || !nw_buf || !nb_buf || !bias_buf ||
        !raw1d_tmp || !rope_c || !rope_s || !tx_arr || !ty_arr || !ddr_work || !row_tmp ||
        !w_ddr_buf || !sx_ddr || !pad_ddr) {
        rc = Q4_ERR_INTERNAL;
        goto cleanup;
    }

    for (uint32_t ts = 0u; ts < N_sp; ts++) {
        q4_vis_patch_xy(ts, nx, &tx_arr[ts], &ty_arr[ts]);
    }

#ifdef __hexagon__
    const int use_nop = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    const int hmx_hf_ok = (!use_ref && (step_flags & Q4_STEP_FLAG_USE_HMX))
                        ? vis_hmx_hf_selftest(sess, vtcm, use_nop, ddr_work)
                        : 0;
#endif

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
        rc = vis_load_vec1d(&src, d_pb, D, raw1d_tmp, raw1d_cap, bias_buf);
        if (rc != Q4_OK) goto cleanup;

        /* Alias w_eff directly into idle scratch_big (0 B extra CDSP PD heap!) */
        float *w_eff = scratch_big;
        const uint32_t pp = P * P;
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
                strip_alloc = (uint8_t *)vis_alloc_aligned_uninit(128u, (size_t)rs_pw + 128u);
                if (!strip_alloc) { rc = Q4_ERR_INTERNAL; goto cleanup; }
                strip_buf = strip_alloc;
            }
            for (uint32_t o0 = 0u; o0 < D; o0 += max_rows) {
                uint32_t oc = (o0 + max_rows <= D) ? max_rows : (D - o0);
                rc = vis_read_bytes(&src, d_pw->file_offset + (uint64_t)o0 * rs_pw,
                                    strip_buf, (size_t)oc * rs_pw);
                if (rc != Q4_OK) { free(strip_alloc); goto cleanup; }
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

        int pe_done = 0;
#ifdef __hexagon__
        if (hmx_hf_ok &&
            vis_patch_embed_try_hmx_hf_v81(sess, vtcm, patches_in, w_eff, bias_buf, x,
                                           N, D, K_patch, use_nop, ddr_work, ddr_work_stride) == Q4_OK) {
            pe_done = 1;
        }
#endif
        if (!pe_done) {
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
        }
    }

    /* ---- Stage 2: GxG (48x48) Bilinear pos_embed (unique y-strip bulk load + 8T HVX!) ---- */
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
                ? (uint8_t *)vis_alloc_aligned_uninit(128u, cache_bytes + 128u) : NULL;
            if (pe_cache) {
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
                float   *r00 = (float   *)vis_alloc_aligned_uninit(128u, (size_t)D * sizeof(float));
                float   *r01 = (float   *)vis_alloc_aligned_uninit(128u, (size_t)D * sizeof(float));
                float   *r10 = (float   *)vis_alloc_aligned_uninit(128u, (size_t)D * sizeof(float));
                float   *r11 = (float   *)vis_alloc_aligned_uninit(128u, (size_t)D * sizeof(float));
                uint8_t *ys0 = (uint8_t *)vis_alloc_aligned_uninit(128u, strip_b + 128u);
                uint8_t *ys1 = (uint8_t *)vis_alloc_aligned_uninit(128u, strip_b + 128u);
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

        /* 4a. Norm 1 (coalesced norm1.w + norm1.b) + QKV Projection */
        rc = vis_load_vec1d_pair(&src, n1w, n1b, D, raw1d_tmp, raw1d_cap, nw_buf, nb_buf);
        if (rc != Q4_OK) goto cleanup;
        uint64_t t_lgr0 = vis_now_us();
        vis_ln_job_t ln1 = { x, nw_buf, nb_buf, hbuf, N, D, eps, use_ref };
        q4_pool_dispatch(sess, vis_ln_worker, &ln1);
        prof.lgr_us += (vis_now_us() - t_lgr0);

        rc = vis_load_vec1d(&src, qkvb, 3u * D, raw1d_tmp, raw1d_cap, bias_buf);
        if (rc != Q4_OK) goto cleanup;
        rc = vis_linear(sess, vtcm, dma, &src, qkvw, rs_qkv, hbuf, bias_buf, qkv,
                        N, 3u * D, D, 0, 0, step_flags, ddr_work, ddr_work_stride,
                        sx_ddr, pad_ddr, &act_ddr_pool, &act_ddr_cap,
                        w_ddr_buf, w_ddr_cap, row_tmp, row_tmp_stride, &prof);
        if (rc != Q4_OK) goto cleanup;

        /* 4b. 2D NeoX RoPE on contiguous Q | K */
        t_lgr0 = vis_now_us();
        vis_rope_job_t rj = { qkv, rope_c, rope_s, N, N_sp, D, H, HD, use_ref };
        q4_pool_dispatch(sess, vis_rope_worker, &rj);
        prof.lgr_us += (vis_now_us() - t_lgr0);

        /* 4c. Global Bidirectional FlashAttention (HMX FP16 + vlut16 softmax, fallback VTCM HVX72) */
        uint64_t t_att0 = vis_now_us();
        int attn_done = 0;
#ifdef __hexagon__
        if (hmx_hf_ok &&
            vis_attn_try_hmx_hf_v81(sess, vtcm, qkv, hbuf, N_sp, nt, D, H, HD,
                                    attn_scale, use_nop, ddr_work, ddr_work_stride) == Q4_OK) {
            attn_done = 1;
        }
#endif
        if (!attn_done) {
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
            if (vtcm && vtcm->overlay_base && vtcm->overlay_bytes >= 8096u * 1024u) {
                /* Entire 8,096 KiB overlay is idle during Attention -> 1,008 KiB/worker x 8! */
                aj.vtcm_base       = vtcm->overlay_base;
                aj.vtcm_slot_bytes = (vtcm->overlay_bytes / 8u) & ~4095u;
            } else if (vtcm && vtcm->vis.ready) {
                aj.vtcm_base       = vtcm->vis.attn_tile;
                aj.vtcm_slot_bytes = 128u * 1024u;
            } else {
                aj.vtcm_base       = NULL;
                aj.vtcm_slot_bytes = 0u;
            }
            aj.ddr_work        = ddr_work;
            aj.ddr_work_stride = ddr_work_stride;
            q4_pool_dispatch(sess, vis_attn_worker, &aj);
        }
        prof.attn_us += (vis_now_us() - t_att0);

        /* 4d. Attn Output Projection + Fused Residual + Bias */
        rc = vis_load_vec1d(&src, prjb, D, raw1d_tmp, raw1d_cap, bias_buf);
        if (rc != Q4_OK) goto cleanup;
        rc = vis_linear(sess, vtcm, dma, &src, prjw, rs_prj, hbuf, bias_buf, x,
                        N, D, D, 1, 0, step_flags, ddr_work, ddr_work_stride,
                        sx_ddr, pad_ddr, &act_ddr_pool, &act_ddr_cap,
                        w_ddr_buf, w_ddr_cap, row_tmp, row_tmp_stride, &prof);
        if (rc != Q4_OK) goto cleanup;

        /* 4e-4f. Norm 2 + Tiled MLP (mlp_blk<=896: FC1+GELU -> FC2+res, 0 extra HMX passes!) */
        rc = vis_load_vec1d_pair(&src, n2w, n2b, D, raw1d_tmp, raw1d_cap, nw_buf, nb_buf);
        if (rc != Q4_OK) goto cleanup;
        t_lgr0 = vis_now_us();
        vis_ln_job_t ln2 = { x, nw_buf, nb_buf, hbuf, N, D, eps, use_ref };
        q4_pool_dispatch(sess, vis_ln_worker, &ln2);
        prof.lgr_us += (vis_now_us() - t_lgr0);

        for (uint32_t m0 = 0u; m0 < N; m0 += mlp_blk) {
            const uint32_t mb = (m0 + mlp_blk <= N) ? mlp_blk : (N - m0);
            rc = vis_load_vec1d(&src, fc1b, FFN, raw1d_tmp, raw1d_cap, bias_buf);
            if (rc != Q4_OK) goto cleanup;
            rc = vis_linear(sess, vtcm, dma, &src, fc1w, rs_fc1,
                            hbuf + (size_t)m0 * D, bias_buf, ffn_buf,
                            mb, FFN, D, 0, 1, step_flags, ddr_work, ddr_work_stride,
                            sx_ddr, pad_ddr, &act_ddr_pool, &act_ddr_cap,
                            w_ddr_buf, w_ddr_cap, row_tmp, row_tmp_stride, &prof);
            if (rc != Q4_OK) goto cleanup;

            rc = vis_load_vec1d(&src, fc2b, D, raw1d_tmp, raw1d_cap, bias_buf);
            if (rc != Q4_OK) goto cleanup;
            rc = vis_linear(sess, vtcm, dma, &src, fc2w, rs_fc2,
                            ffn_buf, bias_buf, x + (size_t)m0 * D,
                            mb, D, FFN, 1, 0, step_flags, ddr_work, ddr_work_stride,
                            sx_ddr, pad_ddr, &act_ddr_pool, &act_ddr_cap,
                            w_ddr_buf, w_ddr_cap, row_tmp, row_tmp_stride, &prof);
            if (rc != Q4_OK) goto cleanup;
        }
    }

    /* ---- Stage 5: PRE-MERGE LayerNorm [D] -> zero-copy [M, 4*D] -> Tiled Merger MLP ---- */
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
        rc = vis_load_vec1d_pair(&src, mnw, mnb, D, raw1d_tmp, raw1d_cap, nw_buf, nb_buf);
        if (rc != Q4_OK) goto cleanup;
        /* PRE-MERGE LayerNorm over [N, D=1152]! */
        uint64_t t_lgr0 = vis_now_us();
        vis_ln_job_t lnm = { x, nw_buf, nb_buf, hbuf, N, D, eps, use_ref };
        q4_pool_dispatch(sess, vis_ln_worker, &lnm);
        prof.lgr_us += (vis_now_us() - t_lgr0);

        /* Zero-copy reshape hbuf [N, 1152] -> [M, 4608] -> tiled merger.fc1 -> GELU -> merger.fc2 */
        const int merger_tanh = (enc_flags & Q4_VIS_ENC_FLAG_GELU_TANH) ? 1 : 0;
        for (uint32_t m0 = 0u; m0 < M; m0 += m_blk) {
            const uint32_t mb = (m0 + m_blk <= M) ? m_blk : (M - m0);
            rc = vis_load_vec1d(&src, m1b, MH, raw1d_tmp, raw1d_cap, bias_buf);
            if (rc != Q4_OK) goto cleanup;
            rc = vis_linear(sess, vtcm, dma, &src, m1w, rs_m1,
                            hbuf + (size_t)m0 * MI, bias_buf, m1,
                            mb, MH, MI, 0, merger_tanh, step_flags, ddr_work, ddr_work_stride,
                            sx_ddr, pad_ddr, &act_ddr_pool, &act_ddr_cap,
                            w_ddr_buf, w_ddr_cap, row_tmp, row_tmp_stride, &prof);
            if (rc != Q4_OK) goto cleanup;

            if (!merger_tanh) {
                t_lgr0 = vis_now_us();
                vis_gelu_job_t mgj = { m1, mb * MH, 0, use_ref };
                q4_pool_dispatch(sess, vis_gelu_worker, &mgj);
                prof.lgr_us += (vis_now_us() - t_lgr0);
            }

            rc = vis_load_vec1d(&src, m2b, DO, raw1d_tmp, raw1d_cap, bias_buf);
            if (rc != Q4_OK) goto cleanup;
            rc = vis_linear(sess, vtcm, dma, &src, m2w, rs_m2,
                            m1, bias_buf, emb_out + (size_t)m0 * DO,
                            mb, DO, MH, 0, 0, step_flags, ddr_work, ddr_work_stride,
                            sx_ddr, pad_ddr, &act_ddr_pool, &act_ddr_cap,
                            w_ddr_buf, w_ddr_cap, row_tmp, row_tmp_stride, &prof);
            if (rc != Q4_OK) goto cleanup;
        }
    }

    if (out_n_tokens) *out_n_tokens = M;
    if (prof_out)     *prof_out     = prof;
    rc = Q4_OK;

cleanup:
    free(act_ddr_pool);
    free(pad_ddr); free(sx_ddr); free(w_ddr_buf); free(row_tmp); free(ddr_work);
    free(ty_arr); free(tx_arr); free(rope_s); free(rope_c);
    free(raw1d_tmp); free(bias_buf); free(nb_buf); free(nw_buf);
    free(scratch_big); free(hbuf); free(x);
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
