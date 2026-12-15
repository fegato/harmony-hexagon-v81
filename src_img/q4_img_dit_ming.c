/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_dit_ming.c — Real 34-Block Ming-Image-0.2-Design S3-DiT Forward Pass
 *
 * Implements the exact upstream MIT inclusionAI/Ming-Image-0.2-Design S3-DiT
 * architecture over FP8_E4M3 + pinned BF16 .q4img packs:
 *   - Global BF16 pin (~23.7 MiB): t_embedder, all_x_embedder.2-1 (2x2x16=64),
 *     cap_embedder (RMSNorm + Linear 2560->3840), all_final_layer.2-1.
 *   - 2-layer context_refiner (blk=1000..1001, no AdaLN, cached once per image).
 *   - 2-layer noise_refiner   (blk=2000..2001, 4-chunk tanh AdaLN-Zero).
 *   - 30-layer main S3-DiT    (blk=0..29, unified [image || caption] sequence,
 *     Sandwich-RMSNorm + tanh(gate) AdaLN, 3D [32,48,48] theta=256 interleaved
 *     mRoPE, zero-masked SageAttention, 1/16 o_proj prescale, SwiGLU FFN).
 *   - Tensor-level 2-buffer async O_DIRECT ping-pong (2 x 48 MiB = 96 MiB)
 *     holding peak Stage 2 RAM <= 450 MiB (512^2) / <= 850 MiB (1024^2).
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
#define MING_DIT_SLOT_BYTES  (48u * 1024u * 1024u) /* largest tensor qkv = 44.28 MB */

typedef struct ming_blk_indices {
    bool     has_adaln;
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
} ming_blk_indices_t;

struct q4_img_ming_dit {
    const q4_img_file_t *file;
    q4_img_fastrpc_t    *rpc;
    q4_img_stream_t     *stream;
    bool                 owns_stream;

    /* Pinned global BF16 weights converted to FP32 (~47 MB total, freed on close) */
    float *final_adaln_b;  /* [3840] */
    float *final_adaln_w;  /* [3840, 256] */
    float *final_lin_b;    /* [64] */
    float *final_lin_w;    /* [64, 3840] */
    float *x_emb_b;        /* [3840] */
    float *x_emb_w;        /* [3840, 64] */
    float *cap_norm_w;     /* [2560] */
    float *cap_lin_b;      /* [3840] */
    float *cap_lin_w;      /* [3840, 2560] */
    float *t_mlp0_b;       /* [1024] */
    float *t_mlp0_w;       /* [1024, 256] */
    float *t_mlp2_b;       /* [256] */
    float *t_mlp2_w;       /* [256, 1024] */

    /* Canonical validated block index tables */
    ming_blk_indices_t ctx_ref[MING_DIT_N_REFINER];
    ming_blk_indices_t noise_ref[MING_DIT_N_REFINER];
    ming_blk_indices_t layers[MING_DIT_N_LAYERS];

    /* Cached refined caption stream across all denoising steps of one image */
    float   *cap_refined;   /* [n_cap_pad, 3840] */
    uint8_t *cap_mask;      /* [n_cap_pad] */
    uint32_t n_cap_valid;
    uint32_t n_cap_pad;

    /* Reusable Hexagon fused s3_block DMA-BUF workspace (allocated lazily when dsp_active) */
    void    *dsp_w_slab;
    int32_t  dsp_w_fd;
    uint64_t dsp_w_va;
    size_t   dsp_w_cap;
    bool     dsp_w_va40;

    void    *dsp_t1_buf;
    int32_t  dsp_t1_fd;
    uint64_t dsp_t1_va;
    size_t   dsp_t1_cap;
    bool     dsp_t1_va40;
    uint64_t dsp_bytes_read;
};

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

static bool validate_2d_mat(const q4_img_file_t *f, uint32_t idx, uint32_t n, uint32_t k) {
    if (idx >= f->tensor_count) return false;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    if (td->dims[0] != n || td->dims[1] != k || td->byte_size == 0u) return false;
    return (td->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3 ||
            td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 ||
            td->qtype == (uint16_t)Q4_QT_HVX_W4_G64 ||
            td->qtype == (uint16_t)Q4_QT_BF16 ||
            td->qtype == (uint16_t)Q4_QT_F32);
}

static bool validate_1d_bf16(const q4_img_file_t *f, uint32_t idx, uint32_t len) {
    if (idx >= f->tensor_count) return false;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    return (td->qtype == (uint16_t)Q4_QT_BF16 &&
            td->dims[0] == len && td->dims[1] == 0u &&
            td->byte_size == (uint64_t)len * sizeof(uint16_t));
}

static int bind_ming_block(const q4_img_file_t *f, int16_t blk_id, bool has_adaln,
                           ming_blk_indices_t *out) {
    memset(out, 0, sizeof(*out));
    out->has_adaln = has_adaln;
    uint32_t idxs[16];
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        if (f->tensors[i].block_id == blk_id) {
            if (cnt >= 16u) return Q4_IMG_ERR_FORMAT;
            idxs[cnt++] = i;
        }
    }
    const uint32_t exp_cnt = has_adaln ? 13u : 11u;
    if (cnt != exp_cnt) return Q4_IMG_ERR_FORMAT;

    out->attn_norm1 = idxs[0];
    out->attn_norm2 = idxs[1];
    out->ffn_norm1  = idxs[2];
    out->ffn_norm2  = idxs[3];
    out->norm_q     = idxs[4];
    out->norm_k     = idxs[5];
    uint32_t p = 6u;
    if (has_adaln) {
        out->adaln_bias = idxs[p++];
        out->adaln_w    = idxs[p++];
    }
    out->qkv    = idxs[p++];
    out->to_out = idxs[p++];
    out->w1     = idxs[p++];
    out->w3     = idxs[p++];
    out->w2     = idxs[p++];

    if (!validate_1d_bf16(f, out->attn_norm1, MING_DIT_DIM) ||
        !validate_1d_bf16(f, out->attn_norm2, MING_DIT_DIM) ||
        !validate_1d_bf16(f, out->ffn_norm1,  MING_DIT_DIM) ||
        !validate_1d_bf16(f, out->ffn_norm2,  MING_DIT_DIM) ||
        !validate_1d_bf16(f, out->norm_q,     MING_DIT_HEAD_DIM) ||
        !validate_1d_bf16(f, out->norm_k,     MING_DIT_HEAD_DIM)) {
        return Q4_IMG_ERR_FORMAT;
    }
    if (has_adaln) {
        if (!validate_1d_bf16(f, out->adaln_bias, 4u * MING_DIT_DIM) ||
            !validate_2d_mat(f, out->adaln_w, 4u * MING_DIT_DIM, MING_DIT_T_DIM)) {
            return Q4_IMG_ERR_FORMAT;
        }
    }
    if (!validate_2d_mat(f, out->qkv,    3u * MING_DIT_DIM, MING_DIT_DIM) ||
        !validate_2d_mat(f, out->to_out, MING_DIT_DIM,      MING_DIT_DIM) ||
        !validate_2d_mat(f, out->w1,     MING_DIT_MLP_DIM,  MING_DIT_DIM) ||
        !validate_2d_mat(f, out->w3,     MING_DIT_MLP_DIM,  MING_DIT_DIM) ||
        !validate_2d_mat(f, out->w2,     MING_DIT_DIM,      MING_DIT_MLP_DIM)) {
        return Q4_IMG_ERR_FORMAT;
    }
    return Q4_IMG_OK;
}

bool q4_img_ming_dit_file_valid(const q4_img_file_t *f) {
    if (!f || f->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_MING_IMAGE_02) return false;
    return (f->tensor_count >= 451u &&
            f->hdr.hidden_size == MING_DIT_DIM &&
            f->hdr.n_single_layers == MING_DIT_N_LAYERS);
}

int q4_img_ming_dit_create(const q4_img_file_t *dit_file,
                           q4_img_fastrpc_t *rpc,
                           q4_img_ming_dit_t **out_dit) {
    *out_dit = NULL;
    if (!q4_img_ming_dit_file_valid(dit_file)) return Q4_IMG_ERR_FORMAT;

    q4_img_ming_dit_t *d = (q4_img_ming_dit_t *)calloc(1u, sizeof(*d));
    if (!d) return Q4_IMG_ERR_OOM;
    d->file      = dit_file;
    d->rpc       = rpc;
    d->dsp_w_fd  = -1;
    d->dsp_t1_fd = -1;

    /* Bind & validate global blk=-1 tensors [0..12] */
    uint32_t g_idx[16];
    uint32_t g_cnt = 0u;
    for (uint32_t i = 0u; i < dit_file->tensor_count; i++) {
        if (dit_file->tensors[i].block_id == -1) {
            if (g_cnt >= 16u) { q4_img_ming_dit_destroy(d); return Q4_IMG_ERR_FORMAT; }
            g_idx[g_cnt++] = i;
        }
    }
    if (g_cnt != 13u) { q4_img_ming_dit_destroy(d); return Q4_IMG_ERR_FORMAT; }

    int rc = Q4_IMG_OK;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[0],  MING_DIT_DIM,       0u,                 &d->final_adaln_b)) != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[1],  MING_DIT_PATCH_DIM, 0u,                 &d->final_lin_b))   != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[2],  MING_DIT_DIM,       0u,                 &d->x_emb_b))       != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[3],  MING_DIT_DIM,       0u,                 &d->cap_lin_b))     != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[4],  MING_DIT_T_HID,     0u,                 &d->t_mlp0_b))      != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[5],  MING_DIT_T_DIM,     0u,                 &d->t_mlp2_b))      != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[6],  MING_DIT_DIM,       MING_DIT_PATCH_DIM, &d->x_emb_w))       != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[7],  MING_DIT_CAP_DIM,   0u,                 &d->cap_norm_w))    != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[8],  MING_DIT_DIM,       MING_DIT_CAP_DIM,   &d->cap_lin_w))     != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[9],  MING_DIT_T_HID,     MING_DIT_T_DIM,     &d->t_mlp0_w))      != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[10], MING_DIT_T_DIM,     MING_DIT_T_HID,     &d->t_mlp2_w))      != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[11], MING_DIT_DIM,       MING_DIT_T_DIM,     &d->final_adaln_w)) != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, g_idx[12], MING_DIT_PATCH_DIM, MING_DIT_DIM,       &d->final_lin_w))   != Q4_IMG_OK) goto fail;

    /* Validate all 34 transformer blocks */
    for (uint32_t i = 0u; i < MING_DIT_N_REFINER; i++) {
        if ((rc = bind_ming_block(dit_file, (int16_t)(1000 + i), false, &d->ctx_ref[i]))   != Q4_IMG_OK) goto fail;
        if ((rc = bind_ming_block(dit_file, (int16_t)(2000 + i), true,  &d->noise_ref[i])) != Q4_IMG_OK) goto fail;
    }
    for (uint32_t i = 0u; i < MING_DIT_N_LAYERS; i++) {
        if ((rc = bind_ming_block(dit_file, (int16_t)i, true, &d->layers[i])) != Q4_IMG_OK) goto fail;
    }

    /* Dedicated 2 x 48 MiB async O_DIRECT ping-pong streamer for FP8 weights */
    d->stream = q4_img_stream_create(rpc, MING_DIT_SLOT_BYTES, Q4_IMG_STREAM_CHUNK_BYTES);
    if (!d->stream) { rc = Q4_IMG_ERR_OOM; goto fail; }
    d->owns_stream = true;

    *out_dit = d;
    return Q4_IMG_OK;

fail:
    q4_img_ming_dit_destroy(d);
    return rc;
}

void q4_img_ming_dit_destroy(q4_img_ming_dit_t *d) {
    if (!d) return;
    if (d->dsp_t1_buf) {
        q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_buf, d->dsp_t1_fd, d->dsp_t1_cap, d->dsp_t1_va40);
        d->dsp_t1_buf = NULL;
    }
    if (d->dsp_w_slab) {
        q4_img_fastrpc_free_buf(d->rpc, d->dsp_w_slab, d->dsp_w_fd, d->dsp_w_cap, d->dsp_w_va40);
        d->dsp_w_slab = NULL;
    }
    if (d->owns_stream && d->stream) q4_img_stream_destroy(d->stream);
    q4_img_fastrpc_release_scratch(d->rpc);
    free(d->final_adaln_b); free(d->final_adaln_w);
    free(d->final_lin_b);   free(d->final_lin_w);
    free(d->x_emb_b);       free(d->x_emb_w);
    free(d->cap_norm_w);    free(d->cap_lin_b); free(d->cap_lin_w);
    free(d->t_mlp0_b);      free(d->t_mlp0_w);
    free(d->t_mlp2_b);      free(d->t_mlp2_w);
    free(d->cap_refined);   free(d->cap_mask);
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

static size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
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

/* Opportunistic 1-call fused Hexagon HMX/HVX S3-DiT block (q4_img_dsp_s3_block).
 * Returns Q4_IMG_OK on hardware execution, or Q4_IMG_ERR_DSP to trigger seamless fallback. */
static int try_run_ming_s3_block_dsp(q4_img_ming_dit_t *d,
                                     const ming_blk_indices_t *bi,
                                     float *X_io,
                                     uint32_t n_tok,
                                     const float *mod4_raw, /* [4*H] if bi->has_adaln */
                                     const float *rope_cos,
                                     const float *rope_sin,
                                     const uint8_t *mask,
                                     const float *an1,
                                     const float *an2,
                                     const float *fn1,
                                     const float *fn2,
                                     const float *nq,
                                     const float *nk,
                                     uint64_t *io_pcycles) {
    if (!d->rpc) return Q4_IMG_ERR_DSP;
    q4_img_dsp_caps_t caps;
    q4_img_fastrpc_get_caps(d->rpc, &caps);
    if (!caps.dsp_active) return Q4_IMG_ERR_DSP;

    const q4_img_file_t *f = d->file;
    const uint32_t H = MING_DIT_DIM;
    const uint32_t M_mlp = MING_DIT_MLP_DIM;
    const q4_img_tensor_desc_t *t_qkv = &f->tensors[bi->qkv];
    const q4_img_tensor_desc_t *t_out = &f->tensors[bi->to_out];
    const q4_img_tensor_desc_t *t_w1  = &f->tensors[bi->w1];
    const q4_img_tensor_desc_t *t_w3  = &f->tensors[bi->w3];
    const q4_img_tensor_desc_t *t_w2  = &f->tensors[bi->w2];

    const size_t off_qkv = 0u;
    const size_t off_out = align_up_sz(off_qkv + (size_t)t_qkv->byte_size, 4096u);
    const size_t off_w1  = align_up_sz(off_out + (size_t)t_out->byte_size, 4096u);
    const size_t off_w3  = align_up_sz(off_w1  + (size_t)t_w1->byte_size,  4096u);
    const size_t off_w2  = align_up_sz(off_w3  + (size_t)t_w3->byte_size,  4096u);
    const size_t need_w  = align_up_sz(off_w2  + (size_t)t_w2->byte_size,  4096u);

    if (d->dsp_w_cap < need_w) {
        if (d->dsp_w_slab) {
            q4_img_fastrpc_free_buf(d->rpc, d->dsp_w_slab, d->dsp_w_fd, d->dsp_w_cap, d->dsp_w_va40);
            d->dsp_w_slab = NULL; d->dsp_w_fd = -1; d->dsp_w_va = 0ULL; d->dsp_w_cap = 0u;
        }
        if (q4_img_fastrpc_alloc_buf(d->rpc, need_w, true,
                                     &d->dsp_w_slab, &d->dsp_w_fd, &d->dsp_w_va, &d->dsp_w_va40) != Q4_IMG_OK ||
            !d->dsp_w_slab || d->dsp_w_va == 0ULL) {
            return Q4_IMG_ERR_DSP;
        }
        d->dsp_w_cap = need_w;
    }

    size_t off = 0u;
    const size_t off_x    = off; off = align_up_sz(off + (size_t)n_tok * H * sizeof(float), 128u);
    const size_t off_mod  = off; if (bi->has_adaln && mod4_raw) off = align_up_sz(off + (size_t)4u * H * sizeof(float), 128u);
    const size_t off_cos  = off; off = align_up_sz(off + (size_t)n_tok * (MING_DIT_HEAD_DIM / 2u) * sizeof(float), 128u);
    const size_t off_sin  = off; off = align_up_sz(off + (size_t)n_tok * (MING_DIT_HEAD_DIM / 2u) * sizeof(float), 128u);
    const size_t off_an1  = off; off = align_up_sz(off + (size_t)H * sizeof(float), 128u);
    const size_t off_an2  = off; off = align_up_sz(off + (size_t)H * sizeof(float), 128u);
    const size_t off_fn1  = off; off = align_up_sz(off + (size_t)H * sizeof(float), 128u);
    const size_t off_fn2  = off; off = align_up_sz(off + (size_t)H * sizeof(float), 128u);
    const size_t off_nq   = off; off = align_up_sz(off + (size_t)MING_DIT_HEAD_DIM * sizeof(float), 128u);
    const size_t off_nk   = off; off = align_up_sz(off + (size_t)MING_DIT_HEAD_DIM * sizeof(float), 128u);
    const size_t off_mask = off; if (mask) off = align_up_sz(off + (size_t)n_tok, 128u);
    const size_t off_scr  = off;

    const uint32_t qkv_c  = (n_tok < 192u) ? n_tok : 192u;
    const uint32_t ffn_c  = (n_tok < 128u) ? n_tok : 128u;
    const size_t   pa_b   = ((size_t)4u * n_tok * H + (size_t)qkv_c * 3u * H) * sizeof(float);
    const size_t   pb_b   = (size_t)ffn_c * (size_t)(H + 2u * M_mlp) * sizeof(float);
    const size_t   scr_sz = align_up_sz((pa_b > pb_b ? pa_b : pb_b) + (size_t)4u * H * sizeof(float) + 8192u, 4096u);
    const size_t   need_t1 = align_up_sz(off_scr + scr_sz, 4096u);

    if (d->dsp_t1_cap < need_t1) {
        if (d->dsp_t1_buf) {
            q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_buf, d->dsp_t1_fd, d->dsp_t1_cap, d->dsp_t1_va40);
            d->dsp_t1_buf = NULL; d->dsp_t1_fd = -1; d->dsp_t1_va = 0ULL; d->dsp_t1_cap = 0u;
        }
        if (q4_img_fastrpc_alloc_buf(d->rpc, need_t1, false,
                                     &d->dsp_t1_buf, &d->dsp_t1_fd, &d->dsp_t1_va, &d->dsp_t1_va40) != Q4_IMG_OK ||
            !d->dsp_t1_buf || d->dsp_t1_va == 0ULL || d->dsp_t1_va40) {
            return Q4_IMG_ERR_DSP;
        }
        d->dsp_t1_cap = need_t1;
    }

    uint8_t *wb = (uint8_t *)d->dsp_w_slab;
    if (q4_img_file_read_direct(f, t_qkv->file_offset, wb + off_qkv, (size_t)t_qkv->byte_size) != Q4_IMG_OK ||
        q4_img_file_read_direct(f, t_out->file_offset, wb + off_out, (size_t)t_out->byte_size) != Q4_IMG_OK ||
        q4_img_file_read_direct(f, t_w1->file_offset,  wb + off_w1,  (size_t)t_w1->byte_size)  != Q4_IMG_OK ||
        q4_img_file_read_direct(f, t_w3->file_offset,  wb + off_w3,  (size_t)t_w3->byte_size)  != Q4_IMG_OK ||
        q4_img_file_read_direct(f, t_w2->file_offset,  wb + off_w2,  (size_t)t_w2->byte_size)  != Q4_IMG_OK) {
        return Q4_IMG_ERR_IO;
    }
    d->dsp_bytes_read += t_qkv->byte_size + t_out->byte_size + t_w1->byte_size +
                         t_w3->byte_size + t_w2->byte_size;

    uint8_t *tb = (uint8_t *)d->dsp_t1_buf;
    const size_t x_bytes = (size_t)n_tok * H * sizeof(float);
    const size_t r_bytes = (size_t)n_tok * (MING_DIT_HEAD_DIM / 2u) * sizeof(float);
    memcpy(tb + off_x,   X_io,     x_bytes);
    if (bi->has_adaln && mod4_raw) memcpy(tb + off_mod, mod4_raw, (size_t)4u * H * sizeof(float));
    memcpy(tb + off_cos, rope_cos, r_bytes);
    memcpy(tb + off_sin, rope_sin, r_bytes);
    memcpy(tb + off_an1, an1,      (size_t)H * sizeof(float));
    memcpy(tb + off_an2, an2,      (size_t)H * sizeof(float));
    memcpy(tb + off_fn1, fn1,      (size_t)H * sizeof(float));
    memcpy(tb + off_fn2, fn2,      (size_t)H * sizeof(float));
    memcpy(tb + off_nq,  nq,       (size_t)MING_DIT_HEAD_DIM * sizeof(float));
    memcpy(tb + off_nk,  nk,       (size_t)MING_DIT_HEAD_DIM * sizeof(float));
    if (mask) memcpy(tb + off_mask, mask, n_tok);

    q4_img_s3_block_params_t sp;
    memset(&sp, 0, sizeof(sp));
    sp.x_va          = d->dsp_t1_va + off_x;
    sp.mod_va        = (bi->has_adaln && mod4_raw) ? (d->dsp_t1_va + off_mod) : 0ULL;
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
    fill_s3_weight_ref(t_qkv, d->dsp_w_va + off_qkv, d->dsp_w_va40, &sp.w_qkv);
    fill_s3_weight_ref(t_out, d->dsp_w_va + off_out, d->dsp_w_va40, &sp.w_o);
    fill_s3_weight_ref(t_w1,  d->dsp_w_va + off_w1,  d->dsp_w_va40, &sp.w_w1);
    fill_s3_weight_ref(t_w3,  d->dsp_w_va + off_w3,  d->dsp_w_va40, &sp.w_w3);
    fill_s3_weight_ref(t_w2,  d->dsp_w_va + off_w2,  d->dsp_w_va40, &sp.w_w2);
    sp.n_tot         = n_tok;
    sp.hidden_size   = H;
    sp.mlp_dim       = M_mlp;
    sp.n_heads       = MING_DIT_HEADS;
    sp.head_dim      = MING_DIT_HEAD_DIM;
    sp.has_adaln     = (bi->has_adaln && mod4_raw) ? 1u : 0u;
    sp.attn_mode     = (uint32_t)Q4_IMG_ATTN_FULL;
    sp.norm_eps      = MING_DIT_NORM_EPS;
    sp.flags         = IMG_ATTN_FLAG_SAGE_INT8_QK;

    uint64_t pc = 0ULL;
    int drc = q4_img_fastrpc_s3_block(d->rpc, &sp, &pc);
    if (drc != Q4_IMG_OK) return drc;

    memcpy(X_io, tb + off_x, x_bytes);
    if (mask) {
        for (uint32_t t = 0u; t < n_tok; t++) {
            if (!mask[t]) memset(X_io + (size_t)t * H, 0, (size_t)H * sizeof(float));
        }
    }
    if (io_pcycles) *io_pcycles += pc;
    return Q4_IMG_OK;
}

/* Execute one Ming-Image-0.2 S3-DiT block (context_refiner / noise_refiner / main layer)
 * using 1-call fused Hexagon HMX/HVX s3_block (when dsp_active) or tensor-level
 * 2-buffer async O_DIRECT ping-pong across FP8_E4M3 weights. */
static int run_ming_s3_block(q4_img_ming_dit_t *d,
                             const ming_blk_indices_t *bi,
                             float *X_io,           /* [n_tok, 3840] */
                             uint32_t n_tok,
                             const float *t_emb,    /* optional [256] when bi->has_adaln */
                             const float *rope_cos, /* [n_tok, 64] */
                             const float *rope_sin, /* [n_tok, 64] */
                             const uint8_t *mask,   /* optional [n_tok] */
                             uint64_t *io_pcycles) {
    const q4_img_file_t *f = d->file;
    const uint32_t H = MING_DIT_DIM;
    const uint32_t M_mlp = MING_DIT_MLP_DIM;
    int rc = Q4_IMG_OK;

    /* 1. Load tiny 1D BF16 block norms (~31 KB total) */
    float *an1 = NULL, *an2 = NULL, *fn1 = NULL, *fn2 = NULL, *nq = NULL, *nk = NULL, *ad_b = NULL;
    if ((rc = load_bf16_tensor_f32(f, bi->attn_norm1, H, 0u, &an1)) != Q4_IMG_OK) goto cleanup_norms;
    if ((rc = load_bf16_tensor_f32(f, bi->attn_norm2, H, 0u, &an2)) != Q4_IMG_OK) goto cleanup_norms;
    if ((rc = load_bf16_tensor_f32(f, bi->ffn_norm1,  H, 0u, &fn1)) != Q4_IMG_OK) goto cleanup_norms;
    if ((rc = load_bf16_tensor_f32(f, bi->ffn_norm2,  H, 0u, &fn2)) != Q4_IMG_OK) goto cleanup_norms;
    if ((rc = load_bf16_tensor_f32(f, bi->norm_q, MING_DIT_HEAD_DIM, 0u, &nq)) != Q4_IMG_OK) goto cleanup_norms;
    if ((rc = load_bf16_tensor_f32(f, bi->norm_k, MING_DIT_HEAD_DIM, 0u, &nk)) != Q4_IMG_OK) goto cleanup_norms;
    if (bi->has_adaln) {
        if ((rc = load_bf16_tensor_f32(f, bi->adaln_bias, 4u * H, 0u, &ad_b)) != Q4_IMG_OK) goto cleanup_norms;
    }

    /* 2. Compute 4-chunk AdaLN modulation [scale_msa, gate_msa, scale_mlp, gate_mlp] in strict FP32 */
    float mod4[4u * MING_DIT_DIM];
    float scale_msa[MING_DIT_DIM], gate_msa[MING_DIT_DIM];
    float scale_mlp[MING_DIT_DIM], gate_mlp[MING_DIT_DIM];
    if (bi->has_adaln && t_emb) {
        const q4_img_tensor_desc_t *t_ad = &f->tensors[bi->adaln_w];
        rc = q4_img_stream_prefetch(d->stream, f, t_ad->file_offset, (size_t)t_ad->byte_size, 0);
        if (rc != Q4_IMG_OK) goto cleanup_norms;
        q4_img_stream_buf_t sb_ad;
        rc = q4_img_stream_wait(d->stream, 0, &sb_ad);
        if (rc != Q4_IMG_OK) goto cleanup_norms;

        rc = q4_img_linear_q(d->rpc, t_ad, sb_ad.host_ptr, sb_ad.dsp_va, sb_ad.is_va40,
                             ad_b, t_emb, mod4, 1u, 4u * H, false, io_pcycles);
        if (rc != Q4_IMG_OK) goto cleanup_norms;

        if (try_run_ming_s3_block_dsp(d, bi, X_io, n_tok, mod4, rope_cos, rope_sin, mask,
                                      an1, an2, fn1, fn2, nq, nk, io_pcycles) == Q4_IMG_OK) {
            goto cleanup_norms;
        }

        const q4_img_tensor_desc_t *t_qkv = &f->tensors[bi->qkv];
        rc = q4_img_stream_prefetch(d->stream, f, t_qkv->file_offset, (size_t)t_qkv->byte_size, 1);
        if (rc != Q4_IMG_OK) goto cleanup_norms;

        for (uint32_t i = 0u; i < H; i++) {
            scale_msa[i] = 1.0f + mod4[0u * H + i];
            gate_msa[i]  = tanhf(mod4[1u * H + i]);
            scale_mlp[i] = 1.0f + mod4[2u * H + i];
            gate_mlp[i]  = tanhf(mod4[3u * H + i]);
        }
    } else {
        if (try_run_ming_s3_block_dsp(d, bi, X_io, n_tok, NULL, rope_cos, rope_sin, mask,
                                      an1, an2, fn1, fn2, nq, nk, io_pcycles) == Q4_IMG_OK) {
            goto cleanup_norms;
        }
        const q4_img_tensor_desc_t *t_qkv = &f->tensors[bi->qkv];
        rc = q4_img_stream_prefetch(d->stream, f, t_qkv->file_offset, (size_t)t_qkv->byte_size, 1);
        if (rc != Q4_IMG_OK) goto cleanup_norms;
        for (uint32_t i = 0u; i < H; i++) {
            scale_msa[i] = 1.0f; gate_msa[i] = 1.0f;
            scale_mlp[i] = 1.0f; gate_mlp[i] = 1.0f;
        }
    }

    /* 3. Attention Sub-Block: Sandwich-RMSNorm + FP8 QKV + QK-Norm + 3D mRoPE + SageAttn + 1/16 to_out */
    float *h_buf = (float *)malloc((size_t)n_tok * H * sizeof(float));
    float *qkv   = (float *)malloc((size_t)n_tok * 3u * H * sizeof(float));
    float *Q     = (float *)malloc((size_t)n_tok * H * sizeof(float));
    float *K     = (float *)malloc((size_t)n_tok * H * sizeof(float));
    float *V     = (float *)malloc((size_t)n_tok * H * sizeof(float));
    float *attnO = (float *)malloc((size_t)n_tok * H * sizeof(float));
    if (!h_buf || !qkv || !Q || !K || !V || !attnO) {
        free(h_buf); free(qkv); free(Q); free(K); free(V); free(attnO);
        rc = Q4_IMG_ERR_OOM;
        goto cleanup_norms;
    }

    q4_img_rmsnorm_rows(X_io, an1, h_buf, n_tok, H, MING_DIT_NORM_EPS);
    if (bi->has_adaln) {
        for (uint32_t t = 0u; t < n_tok; t++) {
            float *hr = h_buf + (size_t)t * H;
            for (uint32_t i = 0u; i < H; i++) hr[i] *= scale_msa[i];
        }
    }

    /* Wait QKV (slot 1), prefetch to_out (slot 0) */
    const q4_img_tensor_desc_t *t_qkv = &f->tensors[bi->qkv];
    const q4_img_tensor_desc_t *t_out = &f->tensors[bi->to_out];
    q4_img_stream_buf_t sb_qkv;
    rc = q4_img_stream_wait(d->stream, 1, &sb_qkv);
    if (rc == Q4_IMG_OK) {
        (void)q4_img_stream_prefetch(d->stream, f, t_out->file_offset, (size_t)t_out->byte_size, 0);
        rc = q4_img_linear_q(d->rpc, t_qkv, sb_qkv.host_ptr, sb_qkv.dsp_va, sb_qkv.is_va40,
                             NULL, h_buf, qkv, n_tok, 3u * H, false, io_pcycles);
    }
    if (rc != Q4_IMG_OK) {
        free(h_buf); free(qkv); free(Q); free(K); free(V); free(attnO);
        goto cleanup_norms;
    }

    /* Split [N, 3*H] -> Q, K, V [N, H] */
    for (uint32_t t = 0u; t < n_tok; t++) {
        const float *src = qkv + (size_t)t * 3u * H;
        memcpy(Q + (size_t)t * H, src + 0u * H, (size_t)H * sizeof(float));
        memcpy(K + (size_t)t * H, src + 1u * H, (size_t)H * sizeof(float));
        memcpy(V + (size_t)t * H, src + 2u * H, (size_t)H * sizeof(float));
    }
    free(qkv);
    qkv = NULL;

    /* Per-head QK-RMSNorm (eps=1e-5) + 3D interleaved mRoPE */
    q4_img_rmsnorm_rows(Q, nq, Q, n_tok * MING_DIT_HEADS, MING_DIT_HEAD_DIM, MING_DIT_NORM_EPS);
    q4_img_rmsnorm_rows(K, nk, K, n_tok * MING_DIT_HEADS, MING_DIT_HEAD_DIM, MING_DIT_NORM_EPS);
    q4_img_apply_rope_interleaved(Q, rope_cos, rope_sin, n_tok, MING_DIT_HEADS, MING_DIT_HEAD_DIM);
    q4_img_apply_rope_interleaved(K, rope_cos, rope_sin, n_tok, MING_DIT_HEADS, MING_DIT_HEAD_DIM);

    /* Zero out masked padding tokens so Q/K/V stay strictly clean */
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
    if (rc != Q4_IMG_OK) { free(h_buf); free(attnO); goto cleanup_norms; }

    /* Wait to_out (slot 0), prefetch w1 (slot 1) */
    const q4_img_tensor_desc_t *t_w1 = &f->tensors[bi->w1];
    q4_img_stream_buf_t sb_out;
    rc = q4_img_stream_wait(d->stream, 0, &sb_out);
    if (rc == Q4_IMG_OK) {
        (void)q4_img_stream_prefetch(d->stream, f, t_w1->file_offset, (size_t)t_w1->byte_size, 1);
        rc = q4_img_linear_q(d->rpc, t_out, sb_out.host_ptr, sb_out.dsp_va, sb_out.is_va40,
                             NULL, attnO, h_buf, n_tok, H, false, io_pcycles);
    }
    free(attnO);
    if (rc != Q4_IMG_OK) { free(h_buf); goto cleanup_norms; }

    /* Post-attention Sandwich-RMSNorm + tanh-gated residual add */
    q4_img_rmsnorm_rows(h_buf, an2, h_buf, n_tok, H, MING_DIT_NORM_EPS);
    for (uint32_t t = 0u; t < n_tok; t++) {
        if (mask && !mask[t]) continue;
        float *xr = X_io  + (size_t)t * H;
        const float *hr = h_buf + (size_t)t * H;
        for (uint32_t i = 0u; i < H; i++) xr[i] += gate_msa[i] * hr[i];
    }

    /* 4. SwiGLU FFN Sub-Block: w1 -> SiLU -> chunked w3 * in-place -> w2 -> ffn_norm2 -> gated res */
    q4_img_rmsnorm_rows(X_io, fn1, h_buf, n_tok, H, MING_DIT_NORM_EPS);
    if (bi->has_adaln) {
        for (uint32_t t = 0u; t < n_tok; t++) {
            float *hr = h_buf + (size_t)t * H;
            for (uint32_t i = 0u; i < H; i++) hr[i] *= scale_mlp[i];
        }
    }

    float *ffn_g = (float *)malloc((size_t)n_tok * M_mlp * sizeof(float));
    if (!ffn_g) { free(h_buf); rc = Q4_IMG_ERR_OOM; goto cleanup_norms; }

    /* Wait w1 (slot 1), prefetch w3 (slot 0) */
    const q4_img_tensor_desc_t *t_w3 = &f->tensors[bi->w3];
    const q4_img_tensor_desc_t *t_w2 = &f->tensors[bi->w2];
    q4_img_stream_buf_t sb_w1;
    rc = q4_img_stream_wait(d->stream, 1, &sb_w1);
    if (rc == Q4_IMG_OK) {
        (void)q4_img_stream_prefetch(d->stream, f, t_w3->file_offset, (size_t)t_w3->byte_size, 0);
        rc = q4_img_linear_q(d->rpc, t_w1, sb_w1.host_ptr, sb_w1.dsp_va, sb_w1.is_va40,
                             NULL, h_buf, ffn_g, n_tok, M_mlp, false, io_pcycles);
    }
    if (rc != Q4_IMG_OK) { free(ffn_g); free(h_buf); goto cleanup_norms; }
    q4_img_silu_inplace(ffn_g, (size_t)n_tok * M_mlp);

    /* Wait w3 (slot 0), prefetch w2 (slot 1); compute w3 in <=512-token chunks to halve peak RAM! */
    const uint32_t u_chunk = (n_tok > 512u) ? 512u : n_tok;
    float *u_tmp = (float *)malloc((size_t)u_chunk * M_mlp * sizeof(float));
    if (!u_tmp) { free(ffn_g); free(h_buf); rc = Q4_IMG_ERR_OOM; goto cleanup_norms; }

    q4_img_stream_buf_t sb_w3;
    rc = q4_img_stream_wait(d->stream, 0, &sb_w3);
    if (rc == Q4_IMG_OK) {
        (void)q4_img_stream_prefetch(d->stream, f, t_w2->file_offset, (size_t)t_w2->byte_size, 1);
        for (uint32_t t0 = 0u; t0 < n_tok && rc == Q4_IMG_OK; t0 += u_chunk) {
            const uint32_t tc = (t0 + u_chunk <= n_tok) ? u_chunk : (n_tok - t0);
            rc = q4_img_linear_q(d->rpc, t_w3, sb_w3.host_ptr, sb_w3.dsp_va, sb_w3.is_va40,
                                 NULL, h_buf + (size_t)t0 * H, u_tmp, tc, M_mlp, false, io_pcycles);
            if (rc == Q4_IMG_OK) {
                float *gp = ffn_g + (size_t)t0 * M_mlp;
                const size_t nel = (size_t)tc * M_mlp;
                for (size_t i = 0u; i < nel; i++) gp[i] *= u_tmp[i];
            }
        }
    }
    free(u_tmp);
    if (rc != Q4_IMG_OK) { free(ffn_g); free(h_buf); goto cleanup_norms; }

    /* Wait w2 (slot 1) -> ffn_out [n_tok, 3840] */
    q4_img_stream_buf_t sb_w2;
    rc = q4_img_stream_wait(d->stream, 1, &sb_w2);
    if (rc == Q4_IMG_OK) {
        rc = q4_img_linear_q(d->rpc, t_w2, sb_w2.host_ptr, sb_w2.dsp_va, sb_w2.is_va40,
                             NULL, ffn_g, h_buf, n_tok, H, false, io_pcycles);
    }
    free(ffn_g);
    if (rc != Q4_IMG_OK) { free(h_buf); goto cleanup_norms; }

    /* Post-FFN Sandwich-RMSNorm + tanh-gated residual add */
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

cleanup_norms:
    free(an1); free(an2); free(fn1); free(fn2); free(nq); free(nk); free(ad_b);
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
    const uint32_t n_cap = n_scale + n_direct;
    if (n_cap == 0u) return Q4_IMG_ERR_ARG;
    const uint32_t n_cap_pad = (n_cap + 31u) & ~31u;

    free(d->cap_refined); d->cap_refined = NULL;
    free(d->cap_mask);    d->cap_mask    = NULL;

    float   *cap  = (float *)calloc((size_t)n_cap_pad * MING_DIT_DIM, sizeof(float));
    uint8_t *mask = (uint8_t *)calloc(n_cap_pad, 1u);
    float   *pos  = (float *)calloc((size_t)n_cap_pad * 3u, sizeof(float));
    if (!cap || !mask || !pos) {
        free(cap); free(mask); free(pos);
        return Q4_IMG_ERR_OOM;
    }

    /* Stream 1: cap_embedder(scale_embeds) = Linear(RMSNorm(scale_embeds, 1e-5)) */
    if (n_scale > 0u) {
        float *sn = (float *)malloc((size_t)n_scale * MING_DIT_CAP_DIM * sizeof(float));
        if (!sn) { free(cap); free(mask); free(pos); return Q4_IMG_ERR_OOM; }
        q4_img_rmsnorm_rows(scale_embeds, d->cap_norm_w, sn, n_scale, MING_DIT_CAP_DIM, MING_DIT_NORM_EPS);
        q4_img_gemm_f32_mt(sn, d->cap_lin_w, d->cap_lin_b, cap,
                           n_scale, MING_DIT_DIM, MING_DIT_CAP_DIM, MING_DIT_DIM, false);
        free(sn);
    }
    /* Stream 2: direct MLLM tap features [n_direct, 3840] */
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

    float *rcos = NULL, *rsin = NULL;
    int rc = build_ming_3d_rope(pos, n_cap_pad, &rcos, &rsin);
    free(pos);
    if (rc != Q4_IMG_OK) { free(cap); free(mask); return rc; }

    /* Run 2-layer context_refiner (blk=1000..1001, NO AdaLN) ONCE per image */
    for (uint32_t l = 0u; l < MING_DIT_N_REFINER && rc == Q4_IMG_OK; l++) {
        rc = run_ming_s3_block(d, &d->ctx_ref[l], cap, n_cap_pad, NULL, rcos, rsin, mask, io_pcycles);
    }
    free(rcos);
    free(rsin);
    if (rc != Q4_IMG_OK) { free(cap); free(mask); return rc; }

    d->cap_refined = cap;
    d->cap_mask    = mask;
    d->n_cap_valid = n_cap;
    d->n_cap_pad   = n_cap_pad;
    return Q4_IMG_OK;
}

int q4_img_ming_dit_step_vpred(q4_img_ming_dit_t *d,
                               const float *latents_chw, /* [16, h_lat, w_lat] */
                               uint32_t h_lat,
                               uint32_t w_lat,
                               float sigma,
                               float *out_vpred_chw,     /* [16, h_lat, w_lat] */
                               uint64_t *io_pcycles) {
    if (!d || !d->cap_refined || !latents_chw || !out_vpred_chw ||
        (h_lat & 1u) != 0u || (w_lat & 1u) != 0u || h_lat == 0u || w_lat == 0u) {
        return Q4_IMG_ERR_ARG;
    }

    const uint32_t hp = h_lat / 2u;
    const uint32_t wp = w_lat / 2u;
    const uint32_t n_img = hp * wp;
    const uint32_t n_img_pad = (n_img + 31u) & ~31u;
    const uint32_t n_cap_pad = d->n_cap_pad;
    const uint32_t n_tot = n_img_pad + n_cap_pad;
    const size_t   lat_sp = (size_t)h_lat * (size_t)w_lat;

    /* 1. Timestep embedding: t_in = (1 - sigma) * 1000 */
    float t_emb[MING_DIT_T_DIM];
    compute_timestep_emb(d, sigma, t_emb);

    /* 2. 2x2 Patchify [16, h_lat, w_lat] -> [n_img, 64] in (pH, pW, C) order */
    float *patches = (float *)malloc((size_t)n_img * MING_DIT_PATCH_DIM * sizeof(float));
    float *x_img   = (float *)calloc((size_t)n_img_pad * MING_DIT_DIM, sizeof(float));
    uint8_t *imask = (uint8_t *)calloc(n_img_pad, 1u);
    float *ipos    = (float *)calloc((size_t)n_img_pad * 3u, sizeof(float));
    if (!patches || !x_img || !imask || !ipos) {
        free(patches); free(x_img); free(imask); free(ipos);
        return Q4_IMG_ERR_OOM;
    }

    for (uint32_t py = 0u; py < hp; py++) {
        for (uint32_t px = 0u; px < wp; px++) {
            const uint32_t tok = py * wp + px;
            float *dst = patches + (size_t)tok * MING_DIT_PATCH_DIM;
            for (uint32_t dy = 0u; dy < 2u; dy++) {
                for (uint32_t dx = 0u; dx < 2u; dx++) {
                    const size_t pos2d = (size_t)(py * 2u + dy) * w_lat + (size_t)(px * 2u + dx);
                    float *sub = dst + (size_t)(dy * 2u + dx) * 16u;
                    for (uint32_t c = 0u; c < 16u; c++) {
                        sub[c] = latents_chw[(size_t)c * lat_sp + pos2d];
                    }
                }
            }
            imask[tok]          = 1u;
            ipos[tok * 3u + 0u] = (float)(n_cap_pad + 1u);
            ipos[tok * 3u + 1u] = (float)py;
            ipos[tok * 3u + 2u] = (float)px;
        }
    }

    /* Project patches -> [n_img, 3840] */
    q4_img_gemm_f32_mt(patches, d->x_emb_w, d->x_emb_b, x_img,
                       n_img, MING_DIT_DIM, MING_DIT_PATCH_DIM, MING_DIT_DIM, false);
    free(patches);

    /* 3. Run 2-layer noise_refiner (blk=2000..2001, WITH AdaLN) */
    float *icos = NULL, *isin = NULL;
    int rc = build_ming_3d_rope(ipos, n_img_pad, &icos, &isin);
    if (rc != Q4_IMG_OK) { free(x_img); free(imask); free(ipos); return rc; }

    for (uint32_t l = 0u; l < MING_DIT_N_REFINER && rc == Q4_IMG_OK; l++) {
        rc = run_ming_s3_block(d, &d->noise_ref[l], x_img, n_img_pad, t_emb, icos, isin, imask, io_pcycles);
    }
    free(icos); free(isin);
    if (rc != Q4_IMG_OK) { free(x_img); free(imask); free(ipos); return rc; }

    /* 4. Unified Sequence U = [image_tokens || caption_tokens] ([n_tot, 3840]) */
    float   *U     = (float *)malloc((size_t)n_tot * MING_DIT_DIM * sizeof(float));
    uint8_t *umask = (uint8_t *)calloc(n_tot, 1u);
    float   *upos  = (float *)calloc((size_t)n_tot * 3u, sizeof(float));
    if (!U || !umask || !upos) {
        free(U); free(umask); free(upos); free(x_img); free(imask); free(ipos);
        return Q4_IMG_ERR_OOM;
    }
    memcpy(U, x_img, (size_t)n_img_pad * MING_DIT_DIM * sizeof(float));
    memcpy(U + (size_t)n_img_pad * MING_DIT_DIM, d->cap_refined,
           (size_t)n_cap_pad * MING_DIT_DIM * sizeof(float));
    memcpy(umask, imask, n_img_pad);
    memcpy(umask + n_img_pad, d->cap_mask, n_cap_pad);
    memcpy(upos, ipos, (size_t)n_img_pad * 3u * sizeof(float));
    for (uint32_t i = 0u; i < d->n_cap_valid; i++) {
        upos[(size_t)(n_img_pad + i) * 3u + 0u] = (float)(i + 1u);
    }
    free(x_img); free(imask); free(ipos);

    float *ucos = NULL, *usin = NULL;
    rc = build_ming_3d_rope(upos, n_tot, &ucos, &usin);
    free(upos);
    if (rc != Q4_IMG_OK) { free(U); free(umask); return rc; }

    /* 5. Run 30-layer main S3-DiT (blk=0..29) */
    for (uint32_t l = 0u; l < MING_DIT_N_LAYERS && rc == Q4_IMG_OK; l++) {
        rc = run_ming_s3_block(d, &d->layers[l], U, n_tot, t_emb, ucos, usin, umask, io_pcycles);
    }
    free(ucos); free(usin); free(umask);
    if (rc != Q4_IMG_OK) { free(U); return rc; }

    /* 6. all_final_layer.2-1 on U[0..n_img-1]: SiLU(t_emb) -> scale -> affine-free LN -> Linear -> -out */
    float t_silu[MING_DIT_T_DIM];
    memcpy(t_silu, t_emb, sizeof(t_silu));
    q4_img_silu_inplace(t_silu, MING_DIT_T_DIM);

    float f_scale[MING_DIT_DIM];
    q4_img_gemm_f32_mt(t_silu, d->final_adaln_w, d->final_adaln_b, f_scale,
                       1u, MING_DIT_DIM, MING_DIT_T_DIM, MING_DIT_DIM, false);
    for (uint32_t i = 0u; i < MING_DIT_DIM; i++) f_scale[i] += 1.0f;

    float *u_norm = (float *)malloc((size_t)n_img * MING_DIT_DIM * sizeof(float));
    float *p_out  = (float *)malloc((size_t)n_img * MING_DIT_PATCH_DIM * sizeof(float));
    if (!u_norm || !p_out) {
        free(u_norm); free(p_out); free(U);
        return Q4_IMG_ERR_OOM;
    }
    q4_img_layernorm_noaffine_rows(U, u_norm, n_img, MING_DIT_DIM, MING_DIT_FINAL_EPS);
    free(U);
    for (uint32_t t = 0u; t < n_img; t++) {
        float *ur = u_norm + (size_t)t * MING_DIT_DIM;
        for (uint32_t i = 0u; i < MING_DIT_DIM; i++) ur[i] *= f_scale[i];
    }
    q4_img_gemm_f32_mt(u_norm, d->final_lin_w, d->final_lin_b, p_out,
                       n_img, MING_DIT_PATCH_DIM, MING_DIT_DIM, MING_DIT_PATCH_DIM, false);
    free(u_norm);

    /* Unpatchify & velocity sign flip: v_pred = -model_out (Ming pipeline.py:669) */
    for (uint32_t py = 0u; py < hp; py++) {
        for (uint32_t px = 0u; px < wp; px++) {
            const uint32_t tok = py * wp + px;
            const float *src = p_out + (size_t)tok * MING_DIT_PATCH_DIM;
            for (uint32_t dy = 0u; dy < 2u; dy++) {
                for (uint32_t dx = 0u; dx < 2u; dx++) {
                    const size_t pos2d = (size_t)(py * 2u + dy) * w_lat + (size_t)(px * 2u + dx);
                    const float *sub = src + (size_t)(dy * 2u + dx) * 16u;
                    for (uint32_t c = 0u; c < 16u; c++) {
                        out_vpred_chw[(size_t)c * lat_sp + pos2d] = -sub[c];
                    }
                }
            }
        }
    }
    free(p_out);
    return Q4_IMG_OK;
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
    rc = run_ming_s3_block(d, bi, X_io, n_tok, bi->has_adaln ? t_emb : NULL, rcos, rsin, mask, io_pcycles);
    free(rcos);
    free(rsin);
    return rc;
}

void q4_img_ming_dit_get_stream_stats(const q4_img_ming_dit_t *d, q4_img_stream_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (d && d->stream) q4_img_stream_get_stats(d->stream, out);
    if (d) {
        out->bytes_read += d->dsp_bytes_read;
        if (d->dsp_w_cap > out->peak_staging_bytes) out->peak_staging_bytes = d->dsp_w_cap;
        if (d->dsp_w_va40) out->dma40_active = true;
    }
}
