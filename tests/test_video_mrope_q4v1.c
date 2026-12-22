/*
 * test_video_mrope_q4v1.c - Standalone C11 verification suite for Qwen4-35B-A3B
 *                           multi-frame video 3D M-RoPE, Conv3D temporal patch
 *                           layout, tiny NumPy-verified ViT golden parity, and
 *                           end-to-end 4-frame & 8-frame Q4V1/Q4VE video tests.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "q4_vision.h"
#include "vision_enc.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                 \
    do {                                                                 \
        if (cond) {                                                      \
            g_pass++;                                                    \
        } else {                                                         \
            g_fail++;                                                    \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        }                                                                \
    } while (0)

/* ============================================================================
 * Synthetic Q4V1 Container Writer Helpers (F32 / F16 / BF16 / Q8_0)
 * ========================================================================== */

static uint16_t f32_to_bf16_trunc(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    return (uint16_t)(u >> 16);
}

static uint16_t f32_to_f16_rne(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        if (mant != 0u) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t rounded = (mant + half_bit - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | rounded);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded & 0x00800000u) {
        rounded = 0u;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

static void encode_row(uint32_t dtype, const float *src, uint32_t cols, uint8_t *dst) {
    if (dtype == Q4_VDT_F32) {
        memcpy(dst, src, (size_t)cols * sizeof(float));
        return;
    }
    if (dtype == Q4_VDT_F16) {
        for (uint32_t i = 0u; i < cols; i++) {
            uint16_t h = f32_to_f16_rne(src[i]);
            dst[i * 2u + 0u] = (uint8_t)(h & 0xFFu);
            dst[i * 2u + 1u] = (uint8_t)(h >> 8);
        }
        return;
    }
    if (dtype == Q4_VDT_BF16) {
        for (uint32_t i = 0u; i < cols; i++) {
            uint16_t b = f32_to_bf16_trunc(src[i]);
            dst[i * 2u + 0u] = (uint8_t)(b & 0xFFu);
            dst[i * 2u + 1u] = (uint8_t)(b >> 8);
        }
        return;
    }
    if (dtype == Q4_VDT_Q8_0) {
        uint32_t nblk = (cols + 31u) / 32u;
        for (uint32_t b = 0u; b < nblk; b++) {
            uint32_t base = b * 32u;
            uint32_t take = (base + 32u <= cols) ? 32u : (cols - base);
            float amax = 0.0f;
            for (uint32_t j = 0u; j < take; j++) {
                float a = fabsf(src[base + j]);
                if (a > amax) amax = a;
            }
            float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            uint16_t dh = f32_to_f16_rne(d);
            uint8_t *bp = dst + (size_t)b * Q4_VIS_Q8_0_BLOCK_BYTES;
            bp[0] = (uint8_t)(dh & 0xFFu);
            bp[1] = (uint8_t)(dh >> 8);
            int8_t *qs = (int8_t *)(bp + 2u);
            memset(qs, 0, 32u);
            if (d > 0.0f) {
                float inv = 1.0f / d;
                for (uint32_t j = 0u; j < take; j++) {
                    long q = lrintf(src[base + j] * inv);
                    if (q < -127) q = -127;
                    if (q >  127) q =  127;
                    qs[j] = (int8_t)q;
                }
            }
        }
    }
}

typedef struct {
    uint16_t tid;
    uint16_t layer_id;
    uint32_t dtype;
    uint8_t  ndims;
    uint16_t flags;
    uint32_t dims[5];
    float   *vals;
    size_t   n_elems;
} syn_tensor_t;

static int write_q4v_archive(const char *path,
                             q4_vis_header_t *hdr,
                             const syn_tensor_t *tensors,
                             uint32_t n_tensors) {
    const uint64_t align = Q4_VIS_TENSOR_ALIGN_DEF;
    const uint64_t dir_off = Q4_VIS_HEADER_BYTES;
    const uint64_t dir_bytes = (uint64_t)n_tensors * sizeof(q4_vis_tensor_desc_t);
    const uint64_t data_off = q4_vis_align_up_u64(dir_off + dir_bytes, Q4_VIS_DATA_ALIGN);

    q4_vis_tensor_desc_t *dir = (q4_vis_tensor_desc_t *)calloc(n_tensors, sizeof(*dir));
    if (!dir) return -1;

    uint64_t cur = data_off;
    for (uint32_t i = 0u; i < n_tensors; i++) {
        const syn_tensor_t *t = &tensors[i];
        uint32_t rows = (t->ndims == 1u) ? 1u : t->dims[0];
        uint32_t cols = 1u;
        if (t->ndims == 1u) {
            cols = t->dims[0];
        } else {
            for (uint8_t d = 1u; d < t->ndims; d++) cols *= t->dims[d];
        }
        uint32_t rs = q4_vis_row_bytes(t->dtype, cols);
        uint64_t bsz = (uint64_t)rows * (uint64_t)rs;

        dir[i].tid = t->tid;
        dir[i].layer_id = t->layer_id;
        dir[i].dtype = (uint8_t)t->dtype;
        dir[i].ndims = t->ndims;
        dir[i].flags = (uint16_t)(t->flags | Q4_VTFLAG_HAS_CRC32);
        for (uint8_t d = 0u; d < 5u; d++) dir[i].dims[d] = t->dims[d];
        dir[i].file_offset = cur;
        dir[i].byte_size = bsz;
        dir[i].n_elems = (uint64_t)t->n_elems;
        dir[i].row_stride_bytes = rs;
        cur = q4_vis_align_up_u64(cur + bsz, align);
    }

    const uint64_t total_bytes = cur;
    uint8_t *buf = (uint8_t *)calloc(1u, (size_t)total_bytes);
    if (!buf) { free(dir); return -1; }

    for (uint32_t i = 0u; i < n_tensors; i++) {
        const syn_tensor_t *t = &tensors[i];
        uint32_t rows = (t->ndims == 1u) ? 1u : t->dims[0];
        uint32_t cols = 1u;
        if (t->ndims == 1u) {
            cols = t->dims[0];
        } else {
            for (uint8_t d = 1u; d < t->ndims; d++) cols *= t->dims[d];
        }
        uint32_t rs = dir[i].row_stride_bytes;
        uint8_t *dst = buf + dir[i].file_offset;
        for (uint32_t r = 0u; r < rows; r++) {
            encode_row(t->dtype, t->vals + (size_t)r * cols, cols, dst + (size_t)r * rs);
        }
        dir[i].crc32 = q4_vis_crc32(dst, (size_t)dir[i].byte_size);
    }

    hdr->magic            = Q4_VIS_MAGIC;
    hdr->version          = Q4_VIS_VERSION;
    hdr->header_bytes     = Q4_VIS_HEADER_BYTES;
    hdr->flags           |= Q4_VFLAG_HAS_HEADER_CRC32 | Q4_VFLAG_HAS_DIR_CRC32 |
                            Q4_VFLAG_HAS_DATA_CRC32   | Q4_VFLAG_HAS_TENSOR_CRC32 |
                            Q4_VFLAG_QKV_CONTIGUOUS   | Q4_VFLAG_POS_ALIGN_CORNERS;
    hdr->tensor_align     = (uint32_t)align;
    hdr->arch_id          = Q4_VARCH_QWEN4_MOE_VISION;
    hdr->tensor_count     = n_tensors;
    hdr->tensor_dir_off   = dir_off;
    hdr->tensor_dir_bytes = dir_bytes;
    hdr->data_off         = data_off;
    hdr->file_bytes       = total_bytes;
    hdr->dir_crc32        = q4_vis_crc32(dir, (size_t)dir_bytes);
    hdr->data_crc32       = q4_vis_crc32(buf + data_off, (size_t)(total_bytes - data_off));
    hdr->header_crc32     = 0u;
    hdr->header_crc32     = q4_vis_crc32(hdr, Q4_VIS_HEADER_BYTES);

    memcpy(buf, hdr, sizeof(*hdr));
    memcpy(buf + dir_off, dir, (size_t)dir_bytes);

    FILE *f = fopen(path, "wb");
    int rc = -1;
    if (f) {
        if (fwrite(buf, 1u, (size_t)total_bytes, f) == (size_t)total_bytes) rc = 0;
        fclose(f);
    }
    free(buf);
    free(dir);
    return rc;
}

static void init_default_q4v_header(q4_vis_header_t *h,
                                    uint32_t depth, uint32_t D, uint32_t H,
                                    uint32_t FFN, uint32_t P, uint32_t G,
                                    uint32_t MH, uint32_t DO, uint32_t default_dtype) {
    memset(h, 0, sizeof(*h));
    h->default_dtype         = default_dtype;
    h->norm_dtype            = Q4_VDT_F32;
    h->depth                 = depth;
    h->hidden_size           = D;
    h->num_heads             = H;
    h->head_dim              = D / H;
    h->intermediate_size     = FFN;
    h->in_channels           = 3u;
    h->patch_size            = P;
    h->temporal_patch_size   = 2u;
    h->spatial_merge_size    = 2u;
    h->pos_grid_size         = G;
    h->num_pos_embed         = G * G;
    h->merger_in_size        = 4u * D;
    h->merger_hidden_size    = MH;
    h->out_hidden_size       = DO;
    h->norm_kind             = Q4_VNORM_LAYERNORM;
    h->act_kind              = Q4_VACT_GELU_TANH;
    h->norm_eps              = Q4_VIS_NORM_EPS_DEF;
    h->rope_theta            = Q4_VIS_ROPE_THETA_DEF;
    h->image_mean[0]         = 0.5f;
    h->image_mean[1]         = 0.5f;
    h->image_mean[2]         = 0.5f;
    h->image_std[0]          = 0.5f;
    h->image_std[1]          = 0.5f;
    h->image_std[2]          = 0.5f;
    h->img_min_pixels        = 16u;
    h->img_max_pixels        = 16777216u;
    h->vid_min_pixels        = 16u;
    h->vid_max_pixels        = 25165824u;
    h->vision_start_token_id = Q4_VIS_TOK_VISION_START;
    h->vision_end_token_id   = Q4_VIS_TOK_VISION_END;
    h->image_token_id        = Q4_VIS_TOK_IMAGE_PAD;
    h->video_token_id        = Q4_VIS_TOK_VIDEO_PAD;
    h->mrope_section[0]      = 11u;
    h->mrope_section[1]      = 11u;
    h->mrope_section[2]      = 10u;
    h->mrope_interleaved     = 1u;
    h->text_rotary_dim       = 64u;
    h->text_head_dim         = 256u;
    h->text_rope_theta       = 10000000.0f;
    h->ple_image_token_id    = Q4_VIS_TOK_IMAGE_PAD;
    h->q8_block_size         = 32u;
    snprintf(h->model_name, sizeof(h->model_name), "qwen4-test-synthetic");
}

/* ============================================================================
 * Group 1: Exact Qwen4 3D M-RoPE Position, Delta, Error & Head-Rotation Tests
 * ========================================================================== */

static void test_mrope_reference_vectors(void) {
    printf("[group 1] 3D M-RoPE reference parity (text + image + whole/timestamped video + phase/rotate)\n");

    /* T1.1: Text, width-fast image (1,2,2), and whole video (2,1,2) -> 13 triples, delta=-4 */
    {
        q4_vis_mrope_opts_t opts;
        q4_vis_mrope_opts_default(&opts);
        opts.tok_vision_start = 1;
        opts.tok_image_pad    = 2;
        opts.tok_video_pad    = 3;
        opts.allow_trailing_pad = true;

        const int32_t tokens[13] = { 9, 1, 2, 2, 2, 2, 8, 1, 3, 3, 3, 3, 7 };
        const q4_vis_span_t img_spans[1] = { { 1u, 2u, 2u, NULL } };
        const q4_vis_span_t vid_spans[1] = { { 2u, 1u, 2u, NULL } };
        const int32_t expected[13][3] = {
            { 0, 0, 0 }, { 1, 1, 1 }, { 2, 2, 2 }, { 2, 2, 3 }, { 2, 3, 2 }, { 2, 3, 3 },
            { 4, 4, 4 }, { 5, 5, 5 }, { 6, 6, 6 }, { 6, 6, 7 }, { 7, 6, 6 }, { 7, 6, 7 },
            { 8, 8, 8 }
        };
        int32_t pos3d[13 * 3];
        int32_t delta = 0;
        int rc = q4_vis_build_pos3d_ex(tokens, 13u, img_spans, 1u, vid_spans, 1u, &opts, pos3d, &delta);
        bool ok = (rc == 0 && delta == -4);
        for (int i = 0; i < 13 && ok; i++) {
            if (pos3d[i * 3 + 0] != expected[i][0] ||
                pos3d[i * 3 + 1] != expected[i][1] ||
                pos3d[i * 3 + 2] != expected[i][2]) {
                ok = false;
            }
        }
        CHECK(ok, "T1.1 text + width-fast image (1,2,2) + whole video (2,1,2) exact 13 triples & delta=-4");
    }

    /* T1.2: Timestamp-delimited video + all 5 error conditions */
    {
        q4_vis_mrope_opts_t opts;
        q4_vis_mrope_opts_default(&opts);
        opts.tok_vision_start = 1;
        opts.tok_image_pad    = 2;
        opts.tok_video_pad    = 3;
        opts.allow_trailing_pad = true;

        const q4_vis_span_t vid_grid[1] = { { 2u, 1u, 2u, NULL } };
        const q4_vis_span_t img_grid[1] = { { 1u, 2u, 2u, NULL } };
        const int32_t ts_toks[7] = { 1, 3, 3, 42, 1, 3, 3 };
        const int32_t exp_ts[7][3] = {
            { 0, 0, 0 }, { 1, 1, 1 }, { 1, 1, 2 }, { 3, 3, 3 },
            { 4, 4, 4 }, { 5, 5, 5 }, { 5, 5, 6 }
        };
        int32_t pos3d[16 * 3];
        int32_t delta = 99;
        int rc = q4_vis_build_pos3d_ex(ts_toks, 7u, NULL, 0u, vid_grid, 1u, &opts, pos3d, &delta);
        bool ok = (rc == 0 && delta == 0);
        for (int i = 0; i < 7 && ok; i++) {
            if (pos3d[i * 3 + 0] != exp_ts[i][0] ||
                pos3d[i * 3 + 1] != exp_ts[i][1] ||
                pos3d[i * 3 + 2] != exp_ts[i][2]) {
                ok = false;
            }
        }
        CHECK(ok, "T1.2a timestamp-delimited video {1,3,3,42,1,3,3} exact 7 triples & delta=0");

        /* Trailing pad rejected when allow_trailing_pad == false */
        q4_vis_mrope_opts_t strict_opts = opts;
        strict_opts.allow_trailing_pad = false;
        CHECK(q4_vis_build_pos3d_ex(ts_toks, 7u, NULL, 0u, vid_grid, 1u, &strict_opts, pos3d, &delta) != 0,
              "T1.2b rejects trailing pad when allow_trailing_pad=false");

        const int32_t err_unused[3]   = { 1, 3, 3 };
        const int32_t err_nostart[1]  = { 3 };
        const int32_t err_count[2]    = { 1, 3 };
        const int32_t err_nogrid[2]   = { 1, 2 };
        const int32_t err_interr[8]   = { 1, 3, 3, 1, 2, 2, 2, 2 };

        CHECK(q4_vis_build_pos3d_ex(err_unused, 3u, NULL, 0u, vid_grid, 1u, &opts, pos3d, &delta) != 0,
              "T1.2c rejects UnusedVisionGrid (incomplete pending video temporal slices)");
        CHECK(q4_vis_build_pos3d_ex(err_nostart, 1u, NULL, 0u, vid_grid, 1u, &opts, pos3d, &delta) != 0,
              "T1.2d rejects MissingVisionStart");
        CHECK(q4_vis_build_pos3d_ex(err_count, 2u, NULL, 0u, vid_grid, 1u, &opts, pos3d, &delta) != 0,
              "T1.2e rejects VisionPlaceholderCountMismatch");
        CHECK(q4_vis_build_pos3d_ex(err_nogrid, 2u, NULL, 0u, vid_grid, 1u, &opts, pos3d, &delta) != 0,
              "T1.2f rejects MissingVisionGrid");
        CHECK(q4_vis_build_pos3d_ex(err_interr, 8u, img_grid, 1u, vid_grid, 1u, &opts, pos3d, &delta) != 0,
              "T1.2g rejects InterruptedVisionVideo (image run mid-video)");

        /* Invalid duplicate token IDs & zero grid_t */
        q4_vis_mrope_opts_t bad_ids = opts;
        bad_ids.tok_image_pad = bad_ids.tok_video_pad;
        CHECK(q4_vis_build_pos3d_ex(ts_toks, 7u, NULL, 0u, vid_grid, 1u, &bad_ids, pos3d, &delta) != 0,
              "T1.2h rejects duplicate token IDs");
        const q4_vis_span_t zero_t[1] = { { 0u, 1u, 2u, NULL } };
        CHECK(q4_vis_build_pos3d_ex(ts_toks, 7u, NULL, 0u, zero_t, 1u, &opts, pos3d, &delta) != 0,
              "T1.2i rejects grid_t==0 in q4_vis_build_pos3d_ex");
    }

    /* T1.3: Interleaved section=[11,11,10] axes, rotary_dim=64, theta=1e7, rotateHead */
    {
        uint32_t cnt[3] = { 0u, 0u, 0u };
        for (uint32_t p = 0u; p < 32u; p++) cnt[q4_vis_mrope_axis(p)]++;
        CHECK(cnt[0] == 11u && cnt[1] == 11u && cnt[2] == 10u &&
              q4_vis_mrope_axis(29u) == 2u && q4_vis_mrope_axis(30u) == 0u && q4_vis_mrope_axis(31u) == 1u,
              "T1.3a interleaved M-RoPE section=[11,11,10] with pair 30=t, pair 31=h, pair 29=w");

        float head[80];
        for (int i = 0; i < 80; i++) head[i] = 1.0f;
        CHECK(q4_vis_mrope_rotate_head(head, 80u, 0, 2, 3) == 0,
              "T1.3b q4_vis_mrope_rotate_head(pos={0,2,3}) succeeds");
        const double h1 = 2.0 / pow(10000000.0, 2.0 / 64.0);
        const double w2 = 3.0 / pow(10000000.0, 4.0 / 64.0);
        const float exp_h1 = (float)(cos(h1) - sin(h1));
        const float exp_w2 = (float)(sin(w2) + cos(w2));
        bool suffix_ok = true;
        for (int i = 64; i < 80; i++) {
            if (head[i] != 1.0f) suffix_ok = false;
        }
        CHECK(head[0] == 1.0f &&
              fabsf(head[1]  - exp_h1) < 1e-6f &&
              fabsf(head[34] - exp_w2) < 1e-6f &&
              suffix_ok,
              "T1.3c head rotation matches interleaved (t,h,w) phases <1e-6 & leaves dims[64..79] untouched");

        float c[32], s[32];
        CHECK(q4_vis_mrope_phase(-1, 0, 0, c, s) != 0 &&
              q4_vis_mrope_rotate_head(head, 32u, 0, 0, 0) != 0,
              "T1.3d rejects negative M-RoPE coordinates and head_dim < 64");
    }
}

/* ============================================================================
 * Group 2: Real Qwen4 Token IDs (248053/248054/248056/248057) Multi-Frame Video
 *          & Mixed Interleaved Image + Video Prompts
 * ========================================================================== */

static void test_qwen4_mixed_multiframe_mrope(void) {
    printf("[group 2] Real Qwen4 IDs: still, multi-image, grid_t=4 whole/timestamped video, interleaved mixed\n");
    const int32_t VS = (int32_t)Q4_VIS_TOK_VISION_START;
    const int32_t VE = (int32_t)Q4_VIS_TOK_VISION_END;
    const int32_t IP = (int32_t)Q4_VIS_TOK_IMAGE_PAD;
    const int32_t VP = (int32_t)Q4_VIS_TOK_VIDEO_PAD;

    /* T2.1: Whole-run multi-frame video grid_t=4, ny=2, nx=3 (24 contiguous VIDEO_PAD tokens) */
    {
        float emb_v[24 * 8];
        for (int i = 0; i < 24 * 8; i++) emb_v[i] = (float)i * 0.125f;
        int32_t toks[28];
        toks[0] = 10; toks[1] = VS;
        for (int j = 0; j < 24; j++) toks[2 + j] = VP;
        toks[26] = VE; toks[27] = 11;

        q4_vis_span_t vsp = { 4u, 2u, 3u, emb_v };
        int32_t pos_ex[28 * 3], pos_leg[28 * 3];
        int32_t d_ex = 0, d_leg = 0;
        q4_vis_mrope_opts_t mo; q4_vis_mrope_opts_default(&mo);
        mo.out_dim = 8u;

        CHECK(q4_vis_build_pos3d_ex(toks, 28u, NULL, 0u, &vsp, 1u, &mo, pos_ex, &d_ex) == 0 &&
              q4_vis_build_pos3d(toks, 28u, &vsp, 1u, pos_leg, &d_leg) == 0 &&
              d_ex == -20 && d_leg == -20 &&
              memcmp(pos_ex, pos_leg, sizeof(pos_ex)) == 0 &&
              pos_ex[2 * 3 + 0] == 2 && pos_ex[2 * 3 + 1] == 2 && pos_ex[2 * 3 + 2] == 2 &&
              pos_ex[25 * 3 + 0] == 5 && pos_ex[25 * 3 + 1] == 3 && pos_ex[25 * 3 + 2] == 4 &&
              pos_ex[26 * 3 + 0] == 6 && pos_ex[27 * 3 + 0] == 7,
              "T2.1a whole-run video grid_t=4 (2x3) exact 3D coords, bump=max(4,2,3)=4, delta=-20");

        const float *rows_ex[28];
        int m_ex = q4_vis_map_prompt_embs_ex(toks, 28u, NULL, 0u, &vsp, 1u, &mo, rows_ex);
        bool ptr_ok = (m_ex == 24 && rows_ex[0] == NULL && rows_ex[1] == NULL &&
                       rows_ex[26] == NULL && rows_ex[27] == NULL);
        for (int j = 0; j < 24 && ptr_ok; j++) {
            if (rows_ex[2 + j] != emb_v + (size_t)j * 8u) ptr_ok = false;
        }
        CHECK(ptr_ok, "T2.1b whole-run video q4_vis_map_prompt_embs_ex maps all 24 rows exactly");
    }

    /* T2.2: Timestamp-delimited multi-frame video grid_t=4, ny=2, nx=3: unexpanded vs expanded */
    {
        float *emb_2048 = (float *)calloc(24u * Q4_VIS_OUT_HIDDEN_SIZE, sizeof(float));
        CHECK(emb_2048 != NULL, "T2.2 alloc 24x2048 video emb");
        if (emb_2048) {
            for (uint32_t r = 0u; r < 24u; r++) emb_2048[(size_t)r * Q4_VIS_OUT_HIDDEN_SIZE] = (float)(r + 1u);
            /* Prompt: [text] [VS, 6*VP, VE, ts_tok] x 4 [end_text] = 1 + 4*9 + 1 = 38 tokens */
            int32_t toks[38];
            uint32_t k = 0u;
            toks[k++] = 100;
            for (int f = 0; f < 4; f++) {
                toks[k++] = VS;
                for (int j = 0; j < 6; j++) toks[k++] = VP;
                toks[k++] = VE;
                toks[k++] = 500 + f; /* timestamp marker token */
            }
            toks[k++] = 200;

            q4_vis_emb_t vemb;
            memset(&vemb, 0, sizeof(vemb));
            vemb.data = emb_2048; vemb.grid_t = 4u; vemb.grid_y = 2u; vemb.grid_x = 3u;
            vemb.n_tokens = 24u; vemb.out_dim = Q4_VIS_OUT_HIDDEN_SIZE;

            q4_vis_span_t sp_unexp = { 4u, 2u, 3u, emb_2048 };
            q4_vis_span_t sp_exp[4];
            int nsp = q4_vis_expand_emb_to_spans(&vemb, sp_exp, 4u);

            int32_t p_ex[38 * 3], p_leg_u[38 * 3], p_leg_e[38 * 3];
            int32_t d_ex = 0, d_leg_u = 0, d_leg_e = 0;
            /* Per run: 6 physical pad tokens advance logical pos by max(1,2,3)=3 -> delta = 4*(3-6) = -12 */
            CHECK(nsp == 4 &&
                  q4_vis_build_pos3d_ex(toks, 38u, NULL, 0u, &sp_unexp, 1u, NULL, p_ex, &d_ex) == 0 &&
                  q4_vis_build_pos3d(toks, 38u, &sp_unexp, 1u, p_leg_u, &d_leg_u) == 0 &&
                  q4_vis_build_pos3d(toks, 38u, sp_exp, 4u, p_leg_e, &d_leg_e) == 0 &&
                  d_ex == -12 && d_leg_u == -12 && d_leg_e == -12 &&
                  memcmp(p_ex, p_leg_u, sizeof(p_ex)) == 0 &&
                  memcmp(p_ex, p_leg_e, sizeof(p_ex)) == 0,
                  "T2.2a timestamped grid_t=4 video: unexpanded (_ex & legacy) == pre-expanded, delta=-12");

            const float *r_ex[38], *r_leg_u[38], *r_leg_e[38];
            int me1 = q4_vis_map_prompt_embs_ex(toks, 38u, NULL, 0u, &sp_unexp, 1u, NULL, r_ex);
            int me2 = q4_vis_map_prompt_embs(toks, 38u, &sp_unexp, 1u, r_leg_u);
            int me3 = q4_vis_map_prompt_embs(toks, 38u, sp_exp, 4u, r_leg_e);
            bool map_ok = (me1 == 24 && me2 == 24 && me3 == 24 &&
                           memcmp(r_ex, r_leg_u, sizeof(r_ex)) == 0 &&
                           memcmp(r_ex, r_leg_e, sizeof(r_ex)) == 0);
            for (int f = 0; f < 4 && map_ok; f++) {
                uint32_t run_start = 1u + (uint32_t)f * 9u + 1u;
                for (int j = 0; j < 6; j++) {
                    const float *want = emb_2048 + (size_t)(f * 6 + j) * Q4_VIS_OUT_HIDDEN_SIZE;
                    if (r_ex[run_start + (uint32_t)j] != want) map_ok = false;
                }
            }
            CHECK(map_ok, "T2.2b timestamped grid_t=4 embedding mapper maps all 4x6 temporal slices bit-exact");
            free(emb_2048);
        }
    }

    /* T2.3: Arbitrarily interleaved [VIDEO0(ts 2x2x2), IMAGE0(1x2x3), VIDEO1(whole 3x1x2), IMAGE1(1x3x2)] */
    {
        float v0_emb[8 * 4], i0_emb[6 * 4], v1_emb[6 * 4], i1_emb[6 * 4];
        for (int i = 0; i < 32; i++) v0_emb[i] = 100.0f + (float)i;
        for (int i = 0; i < 24; i++) {
            i0_emb[i] = 200.0f + (float)i;
            v1_emb[i] = 300.0f + (float)i;
            i1_emb[i] = 400.0f + (float)i;
        }
        q4_vis_span_t imgs[2] = { { 1u, 2u, 3u, i0_emb }, { 1u, 3u, 2u, i1_emb } };
        q4_vis_span_t vids[2] = { { 2u, 2u, 2u, v0_emb }, { 3u, 1u, 2u, v1_emb } };

        int32_t toks[64];
        uint32_t k = 0u;
        toks[k++] = 10;
        /* VIDEO0 temporal slice 0 (4 VP) */
        toks[k++] = VS; uint32_t off_v0a = k; for (int j = 0; j < 4; j++) toks[k++] = VP; toks[k++] = VE;
        toks[k++] = 20; /* timestamp separator */
        /* VIDEO0 temporal slice 1 (4 VP) */
        toks[k++] = VS; uint32_t off_v0b = k; for (int j = 0; j < 4; j++) toks[k++] = VP; toks[k++] = VE;
        /* IMAGE0 (6 IP) */
        toks[k++] = VS; uint32_t off_i0  = k; for (int j = 0; j < 6; j++) toks[k++] = IP; toks[k++] = VE;
        /* VIDEO1 whole-run (6 VP: t=3, h=1, w=2) */
        toks[k++] = VS; uint32_t off_v1  = k; for (int j = 0; j < 6; j++) toks[k++] = VP; toks[k++] = VE;
        /* IMAGE1 (6 IP) */
        toks[k++] = VS; uint32_t off_i1  = k; for (int j = 0; j < 6; j++) toks[k++] = IP; toks[k++] = VE;
        toks[k++] = 30;

        q4_vis_mrope_opts_t mo; q4_vis_mrope_opts_default(&mo);
        mo.out_dim = 4u;

        int32_t pos3d[64 * 3];
        int32_t delta = 0;
        const float *rows[64];
        int rc = q4_vis_build_pos3d_ex(toks, k, imgs, 2u, vids, 2u, &mo, pos3d, &delta);
        int nm = q4_vis_map_prompt_embs_ex(toks, k, imgs, 2u, vids, 2u, &mo, rows);
        /* Physical delta: v0a (2-4=-2) + v0b (2-4=-2) + i0 (3-6=-3) + v1 (3-6=-3) + i1 (3-6=-3) = -13 */
        bool ok = (rc == 0 && nm == 26 && delta == -13 &&
                   rows[off_v0a + 0] == v0_emb + 0 && rows[off_v0a + 3] == v0_emb + 12 &&
                   rows[off_v0b + 0] == v0_emb + 16 && rows[off_v0b + 3] == v0_emb + 28 &&
                   rows[off_i0  + 0] == i0_emb + 0 && rows[off_i0  + 5] == i0_emb + 20 &&
                   rows[off_v1  + 0] == v1_emb + 0 && rows[off_v1  + 5] == v1_emb + 20 &&
                   rows[off_i1  + 0] == i1_emb + 0 && rows[off_i1  + 5] == i1_emb + 20);
        /* Verify VIDEO1 whole-run temporal progression: j=0..5 -> t={p,p,p+1,p+1,p+2,p+2} */
        int32_t p_v1 = pos3d[off_v1 * 3u + 0u];
        ok = ok &&
             (pos3d[(off_v1 + 0u) * 3u + 0u] == p_v1 + 0 && pos3d[(off_v1 + 0u) * 3u + 2u] == p_v1 + 0) &&
             (pos3d[(off_v1 + 1u) * 3u + 0u] == p_v1 + 0 && pos3d[(off_v1 + 1u) * 3u + 2u] == p_v1 + 1) &&
             (pos3d[(off_v1 + 4u) * 3u + 0u] == p_v1 + 2 && pos3d[(off_v1 + 5u) * 3u + 0u] == p_v1 + 2) &&
             (pos3d[(off_v1 + 5u) * 3u + 2u] == p_v1 + 1) &&
             (pos3d[(off_v1 + 6u) * 3u + 0u] == p_v1 + 3); /* VE after VIDEO1 */
        CHECK(ok, "T2.3 interleaved [VIDEO0(ts), IMAGE0, VIDEO1(whole), IMAGE1] dual-queue M-RoPE & emb mapping exact");

        /* Legacy API must also reject missing <|vision_start|> and interrupted video */
        int32_t bad_nostart[6] = { 10, VP, VP, VP, VP, VE };
        q4_vis_span_t sp_one = { 1u, 2u, 2u, v0_emb };
        CHECK(q4_vis_build_pos3d(bad_nostart, 6u, &sp_one, 1u, pos3d, &delta) != 0 &&
              q4_vis_map_prompt_embs(bad_nostart, 6u, &sp_one, 1u, rows) < 0,
              "T2.4 legacy q4_vis_build_pos3d & q4_vis_map_prompt_embs enforce <|vision_start|>");

        int32_t bad_interr[14] = { VS, VP, VP, VP, VP, VE, VS, IP, IP, IP, IP, IP, IP, VE };
        q4_vis_span_t sp_mix[2] = { { 2u, 2u, 2u, v0_emb }, { 1u, 2u, 3u, i0_emb } };
        CHECK(q4_vis_build_pos3d(bad_interr, 14u, sp_mix, 2u, pos3d, &delta) != 0 &&
              q4_vis_map_prompt_embs(bad_interr, 14u, sp_mix, 2u, rows) < 0,
              "T2.5 legacy q4_vis_build_pos3d & q4_vis_map_prompt_embs reject interrupted video");
    }
}

/* ============================================================================
 * Group 3: Odd-Frame Temporal Padding, Conv3D[2,P,P] Layout & Still-Only Guard
 * ========================================================================== */

static int write_minimal_q4v_for_patch_test(const char *path,
                                            uint32_t P,
                                            uint32_t hdr_flags,
                                            uint32_t pw_t_dim,
                                            uint16_t pw_flags) {
    const uint32_t D = 4u, H = 1u, FFN = 5u, G = 3u, MH = 16u, DO = 3u;
    q4_vis_header_t hdr;
    init_default_q4v_header(&hdr, 1u, D, H, FFN, P, G, MH, DO, Q4_VDT_F32);
    hdr.flags |= hdr_flags;
    hdr.temporal_patch_size = pw_t_dim;

    size_t n_pw = (size_t)D * 3u * pw_t_dim * P * P;
    float *z = (float *)calloc(n_pw > 256u ? n_pw : 256u, sizeof(float));
    if (!z) return -1;

    syn_tensor_t t;
    memset(&t, 0, sizeof(t));
    t.tid = Q4_VTID_PATCH_EMBED_W;
    t.layer_id = Q4_VIS_LAYER_GLOBAL;
    t.dtype = Q4_VDT_F32;
    t.ndims = 5u;
    t.flags = pw_flags;
    t.dims[0] = D; t.dims[1] = 3u; t.dims[2] = pw_t_dim; t.dims[3] = P; t.dims[4] = P;
    t.vals = z; t.n_elems = n_pw;

    int rc = write_q4v_archive(path, &hdr, &t, 1u);
    free(z);
    return rc;
}

static void test_conv3d_patch_order_and_guards(void) {
    printf("[group 3] Odd-frame temporal padding, Conv3D[2,P,P] patch order & still-only guards\n");
    char p_p1[128], p_p16[128], p_still_hdr[128], p_still_tf[128];
    long pid = (long)getpid();
    snprintf(p_p1,        sizeof(p_p1),        "/tmp/q4_vm_p1_%ld.q4v",  pid);
    snprintf(p_p16,       sizeof(p_p16),       "/tmp/q4_vm_p16_%ld.q4v", pid);
    snprintf(p_still_hdr, sizeof(p_still_hdr), "/tmp/q4_vm_sh_%ld.q4v",  pid);
    snprintf(p_still_tf,  sizeof(p_still_tf),  "/tmp/q4_vm_st_%ld.q4v",  pid);

    /* T3.1: Exact 3-frame P=1 odd-frame temporal padding & channel-major merge-order parity */
    CHECK(write_minimal_q4v_for_patch_test(p_p1, 1u, 0u, 2u, 0u) == 0,
          "T3.1a wrote minimal P=1 Conv3D Q4V1");
    {
        const uint8_t src0[24] = {
            0, 10, 20,  1, 11, 21,  2, 12, 22,  3, 13, 23,
            4, 14, 24,  5, 15, 25,  6, 16, 26,  7, 17, 27
        };
        uint8_t src1[24], src2[24];
        memset(src1, 128, sizeof(src1));
        memset(src2, 255, sizeof(src2));
        q4_vis_image_t frames[3] = {
            { (uint8_t *)src0, 4u, 2u },
            { src1, 4u, 2u },
            { src2, 4u, 2u }
        };
        q4_vis_encode_opts_t opts; q4_vis_encode_opts_default(&opts);
        opts.override_min_pixels = true;
        opts.min_pixels = 32u;
        opts.vid_max_pixels = 32u;

        q4_vis_patches_t vp;
        int rc = q4_vis_prepare_video_patches(p_p1, frames, 3u, &opts, &vp);
        bool ok = (rc == 0 && vp.grid_t == 2u && vp.ph == 2u && vp.pw == 4u &&
                   vp.ny == 1u && vp.nx == 2u && vp.n_patches == 16u &&
                   vp.patch_dim == 6u && vp.n_tokens == 4u);
        const uint32_t order[8] = { 0u, 1u, 4u, 5u, 2u, 3u, 6u, 7u };
        for (uint32_t i = 0u; i < 8u && ok; i++) {
            for (uint32_t ch = 0u; ch < 3u && ok; ch++) {
                float want0 = ((float)src0[order[i] * 3u + ch] - 127.5f) / 127.5f;
                float want1 = 0.5f / 127.5f;
                if (fabsf(vp.patches[i * 6u + ch * 2u + 0u] - want0) > 1e-6f ||
                    fabsf(vp.patches[i * 6u + ch * 2u + 1u] - want1) > 1e-6f) {
                    ok = false;
                }
            }
        }
        /* Temporal pair 1 repeats frame 2 (all 255 -> +1.0f on both dt=0 and dt=1) */
        for (uint32_t k = 48u; k < 96u && ok; k++) {
            if (fabsf(vp.patches[k] - 1.0f) > 1e-6f) ok = false;
        }
        CHECK(ok, "T3.1b 3-frame P=1 odd-frame repeat + channel-major (c,dt) merge order exact <1e-6");
        q4_vis_patches_free(&vp);
    }

    /* T3.2: Real P=16 3-frame Conv3D[2,16,16] (K=1536) layout vs direct reference */
    CHECK(write_minimal_q4v_for_patch_test(p_p16, 16u, 0u, 2u, 0u) == 0,
          "T3.2a wrote minimal P=16 Conv3D Q4V1");
    {
        const uint32_t W = 32u, H = 32u;
        uint8_t *f0 = (uint8_t *)malloc(W * H * 3u);
        uint8_t *f1 = (uint8_t *)malloc(W * H * 3u);
        uint8_t *f2 = (uint8_t *)malloc(W * H * 3u);
        CHECK(f0 && f1 && f2, "T3.2b alloc 3x 32x32 RGB frames");
        if (f0 && f1 && f2) {
            for (uint32_t y = 0u; y < H; y++) {
                for (uint32_t x = 0u; x < W; x++) {
                    size_t o = ((size_t)y * W + x) * 3u;
                    f0[o + 0] = (uint8_t)((x * 5u + y * 3u) & 255u);
                    f0[o + 1] = (uint8_t)((x * 7u) & 255u);
                    f0[o + 2] = (uint8_t)((y * 9u) & 255u);
                    f1[o + 0] = (uint8_t)(255u - f0[o + 0]);
                    f1[o + 1] = (uint8_t)((x ^ y) & 255u);
                    f1[o + 2] = (uint8_t)((x + y * 2u) & 255u);
                    f2[o + 0] = (uint8_t)(((x * 11u + y * 13u) + 17u) & 255u);
                    f2[o + 1] = (uint8_t)(((x * 3u + y * 5u) + 31u) & 255u);
                    f2[o + 2] = (uint8_t)(((x * 17u) ^ (y * 19u)) & 255u);
                }
            }
            q4_vis_image_t fr[3] = { { f0, W, H }, { f1, W, H }, { f2, W, H } };
            q4_vis_encode_opts_t opts; q4_vis_encode_opts_default(&opts);
            opts.override_min_pixels = true;
            opts.min_pixels = 0u;
            opts.vid_max_pixels = 4096u * 4u;

            q4_vis_patches_t vp;
            int rc = q4_vis_prepare_video_patches(p_p16, fr, 3u, &opts, &vp);
            bool ok = (rc == 0 && vp.grid_t == 2u && vp.pw == 2u && vp.ph == 2u &&
                       vp.n_patches == 8u && vp.patch_dim == 1536u && vp.n_tokens == 2u);
            for (uint32_t ti = 0u; ti < 2u && ok; ti++) {
                const uint8_t *src_a = (ti == 0u) ? f0 : f2;
                const uint8_t *src_b = (ti == 0u) ? f1 : f2; /* odd-frame repeats f2! */
                for (uint32_t sp = 0u; sp < 4u && ok; sp++) {
                    uint32_t tx = 0u, ty = 0u;
                    q4_vis_patch_xy(sp, vp.nx, &tx, &ty);
                    const float *row = vp.patches + ((size_t)ti * 4u + sp) * 1536u;
                    for (uint32_t c = 0u; c < 3u && ok; c++) {
                        for (uint32_t ky = 0u; ky < 16u && ok; ky++) {
                            for (uint32_t kx = 0u; kx < 16u && ok; kx++) {
                                size_t pix = ((size_t)(ty * 16u + ky) * W + (tx * 16u + kx)) * 3u + c;
                                float w0 = ((float)src_a[pix] - 127.5f) / 127.5f;
                                float w1 = ((float)src_b[pix] - 127.5f) / 127.5f;
                                float g0 = row[(c * 2u + 0u) * 256u + ky * 16u + kx];
                                float g1 = row[(c * 2u + 1u) * 256u + ky * 16u + kx];
                                if (fabsf(g0 - w0) > 1e-6f || fabsf(g1 - w1) > 1e-6f) ok = false;
                            }
                        }
                    }
                }
            }
            CHECK(ok, "T3.2c P=16 3-frame Conv3D[2,16,16] K=1536 layout & odd-frame repeat exact <1e-6");
            q4_vis_patches_free(&vp);
        }
        free(f0); free(f1); free(f2);
    }

    /* T3.3: Still-only .q4v guards (Q4_VFLAG_STILL_PRE_SUMMED & Q4_VTFLAG_TEMPORAL_SUMMED) */
    CHECK(write_minimal_q4v_for_patch_test(p_still_hdr, 16u, Q4_VFLAG_STILL_PRE_SUMMED, 1u, Q4_VTFLAG_TEMPORAL_SUMMED) == 0 &&
          write_minimal_q4v_for_patch_test(p_still_tf,  16u, 0u, 2u, Q4_VTFLAG_TEMPORAL_SUMMED) == 0,
          "T3.3a wrote still-only header-flag and tensor-flag Q4V1 guards");
    {
        uint8_t rgb[32 * 32 * 3];
        memset(rgb, 64, sizeof(rgb));
        q4_vis_image_t fr[2] = { { rgb, 32u, 32u }, { rgb, 32u, 32u } };
        q4_vis_encode_opts_t opts; q4_vis_encode_opts_default(&opts);
        opts.override_min_pixels = true; opts.min_pixels = 0u;
        q4_vis_patches_t vp;
        CHECK(q4_vis_prepare_video_patches(p_still_hdr, fr, 2u, &opts, &vp) != 0 &&
              q4_vis_prepare_video_patches(p_still_tf,  fr, 2u, &opts, &vp) != 0,
              "T3.3b video patch prep loudly rejects Q4_VFLAG_STILL_PRE_SUMMED and Q4_VTFLAG_TEMPORAL_SUMMED");
    }

    unlink(p_p1); unlink(p_p16); unlink(p_still_hdr); unlink(p_still_tf);
}

/* ============================================================================
 * Group 4: Exact NumPy-Verified Tiny Qwen4 ViT Golden Parity
 *          (both pre-merge D and post-merge 4*D merger LayerNorm layouts)
 * ========================================================================== */

static void fill_ref_tensor(const char *name, float *dst, size_t count) {
    size_t seed = 0u;
    for (size_t i = 0u; name[i] != '\0'; i++) {
        seed += (i + 1u) * (size_t)(unsigned char)name[i];
    }
    seed %= 97u;
    bool is_norm_w = (strstr(name, "norm") != NULL);
    size_t nlen = strlen(name);
    if (is_norm_w && !(nlen >= 7u && strcmp(name + nlen - 7u, ".weight") == 0)) {
        is_norm_w = false;
    }
    for (size_t ix = 0u; ix < count; ix++) {
        float v = ((float)((ix * 17u + seed + ix / 9u) % 31u) - 15.0f) / 64.0f;
        if (is_norm_w) v += 1.0f;
        dst[ix] = v;
    }
}

static void fill_ref_patches(float *dst, size_t count) {
    for (size_t i = 0u; i < count; i++) {
        dst[i] = ((float)((i * 7u) % 31u) - 15.0f) / 16.0f;
    }
}

static void test_tiny_vit_numpy_golden_parity(void) {
    printf("[group 4] Tiny Qwen4 ViT mixed-dtype BF16/F16/F32 golden parity (pre-merge & post-merge norm)\n");

    /* Exact NumPy-verified goldens for grids {{2,2,4}, {1,2,2}} (5 tokens x 3 dims = 15 floats) */
    static const float k_goldens[2][15] = {
        { -0.28451052f,  0.03551319f, -0.15854846f, -0.47559291f,  0.39682403f,
          -0.17744190f, -0.32823500f, -0.15300579f, -0.20550698f, -0.29980057f,
           0.13965738f, -0.15061176f, -0.21924292f, -0.14764455f,  0.00677243f },
        { -0.23112649f, -0.07920784f, -0.18513298f, -0.43172431f,  0.20698272f,
          -0.21489599f, -0.31808388f, -0.15485114f, -0.22041684f, -0.30047980f,
           0.06084135f, -0.13172379f, -0.25221789f, -0.08785369f, -0.04912922f }
    };
    static const uint32_t k_norm_widths[2] = { 4u, 16u };

    float patches[20 * 6];
    fill_ref_patches(patches, 20u * 6u);

    for (int mode = 0; mode < 2; mode++) {
        const uint32_t mw = k_norm_widths[mode];
        char q4v_path[128];
        snprintf(q4v_path, sizeof(q4v_path), "/tmp/q4_vm_tiny_mw%u_%ld.q4v", mw, (long)getpid());

        struct {
            const char *name;
            uint16_t tid;
            uint16_t lid;
            uint8_t  ndims;
            uint32_t dims[5];
        } specs[21] = {
            { "patch_embed.proj.weight",  Q4_VTID_PATCH_EMBED_W,   Q4_VIS_LAYER_GLOBAL, 5u, { 4, 3, 2, 1, 1 } },
            { "patch_embed.proj.bias",    Q4_VTID_PATCH_EMBED_B,   Q4_VIS_LAYER_GLOBAL, 1u, { 4, 0, 0, 0, 0 } },
            { "pos_embed.weight",         Q4_VTID_POS_EMBED_W,     Q4_VIS_LAYER_GLOBAL, 2u, { 9, 4, 0, 0, 0 } },
            { "merger.norm.weight",       Q4_VTID_MERGER_NORM_W,   Q4_VIS_LAYER_GLOBAL, 1u, { mw, 0, 0, 0, 0 } },
            { "merger.norm.bias",         Q4_VTID_MERGER_NORM_B,   Q4_VIS_LAYER_GLOBAL, 1u, { mw, 0, 0, 0, 0 } },
            { "merger.linear_fc1.weight", Q4_VTID_MERGER_FC1_W,    Q4_VIS_LAYER_GLOBAL, 2u, { 16, 16, 0, 0, 0 } },
            { "merger.linear_fc1.bias",   Q4_VTID_MERGER_FC1_B,    Q4_VIS_LAYER_GLOBAL, 1u, { 16, 0, 0, 0, 0 } },
            { "merger.linear_fc2.weight", Q4_VTID_MERGER_FC2_W,    Q4_VIS_LAYER_GLOBAL, 2u, { 3, 16, 0, 0, 0 } },
            { "merger.linear_fc2.bias",   Q4_VTID_MERGER_FC2_B,    Q4_VIS_LAYER_GLOBAL, 1u, { 3, 0, 0, 0, 0 } },
            { "blocks.0.norm1.weight",    Q4_VTID_BLK_NORM1_W,     0u, 1u, { 4, 0, 0, 0, 0 } },
            { "blocks.0.norm1.bias",      Q4_VTID_BLK_NORM1_B,     0u, 1u, { 4, 0, 0, 0, 0 } },
            { "blocks.0.norm2.weight",    Q4_VTID_BLK_NORM2_W,     0u, 1u, { 4, 0, 0, 0, 0 } },
            { "blocks.0.norm2.bias",      Q4_VTID_BLK_NORM2_B,     0u, 1u, { 4, 0, 0, 0, 0 } },
            { "blocks.0.attn.qkv.weight", Q4_VTID_BLK_ATTN_QKV_W,  0u, 2u, { 12, 4, 0, 0, 0 } },
            { "blocks.0.attn.qkv.bias",   Q4_VTID_BLK_ATTN_QKV_B,  0u, 1u, { 12, 0, 0, 0, 0 } },
            { "blocks.0.attn.proj.weight",Q4_VTID_BLK_ATTN_PROJ_W, 0u, 2u, { 4, 4, 0, 0, 0 } },
            { "blocks.0.attn.proj.bias",  Q4_VTID_BLK_ATTN_PROJ_B, 0u, 1u, { 4, 0, 0, 0, 0 } },
            { "blocks.0.mlp.linear_fc1.weight", Q4_VTID_BLK_MLP_FC1_W, 0u, 2u, { 5, 4, 0, 0, 0 } },
            { "blocks.0.mlp.linear_fc1.bias",   Q4_VTID_BLK_MLP_FC1_B, 0u, 1u, { 5, 0, 0, 0, 0 } },
            { "blocks.0.mlp.linear_fc2.weight", Q4_VTID_BLK_MLP_FC2_W, 0u, 2u, { 4, 5, 0, 0, 0 } },
            { "blocks.0.mlp.linear_fc2.bias",   Q4_VTID_BLK_MLP_FC2_B, 0u, 1u, { 4, 0, 0, 0, 0 } }
        };

        syn_tensor_t tensors[21];
        memset(tensors, 0, sizeof(tensors));
        for (int j = 0; j < 21; j++) {
            size_t cnt = 1u;
            for (uint8_t d = 0u; d < specs[j].ndims; d++) cnt *= specs[j].dims[d];
            tensors[j].tid      = specs[j].tid;
            tensors[j].layer_id = specs[j].lid;
            tensors[j].dtype    = (j % 3 == 0) ? Q4_VDT_BF16 : ((j % 3 == 1) ? Q4_VDT_F16 : Q4_VDT_F32);
            tensors[j].ndims    = specs[j].ndims;
            memcpy(tensors[j].dims, specs[j].dims, sizeof(tensors[j].dims));
            tensors[j].n_elems  = cnt;
            tensors[j].vals     = (float *)malloc(cnt * sizeof(float));
            fill_ref_tensor(specs[j].name, tensors[j].vals, cnt);
        }

        q4_vis_header_t hdr;
        init_default_q4v_header(&hdr, 1u, 4u, 1u, 5u, 1u, 3u, 16u, 3u, Q4_VDT_F32);
        if (mw == 4u) hdr.flags |= Q4_VFLAG_MERGER_PRE_NORM;
        CHECK(write_q4v_archive(q4v_path, &hdr, tensors, 21u) == 0,
              "T4a wrote tiny mixed-dtype Q4V1 golden fixture");

        q4_vis_encode_opts_t vo; q4_vis_encode_opts_default(&vo);
        vo.backend = Q4_VIS_BACKEND_CPU;
        vo.verify_tensor_crc = true;
        vo.merger_gelu_tanh = false; /* exact erf GELU (default!) */

        /* Encode grid0 = {t=2, h=2, w=4} -> 16 patches, 4 tokens -> 12 floats */
        q4_vis_patches_t vp0;
        memset(&vp0, 0, sizeof(vp0));
        vp0.patches = patches;
        vp0.n_patches = 16u; vp0.patch_dim = 6u;
        vp0.grid_t = 2u; vp0.ph = 2u; vp0.pw = 4u;
        vp0.ny = 1u; vp0.nx = 2u; vp0.n_tokens = 4u;

        /* Encode grid1 = {t=1, h=2, w=2} -> 4 patches, 1 token -> 3 floats */
        q4_vis_patches_t vp1;
        memset(&vp1, 0, sizeof(vp1));
        vp1.patches = patches + 16u * 6u;
        vp1.n_patches = 4u; vp1.patch_dim = 6u;
        vp1.grid_t = 1u; vp1.ph = 2u; vp1.pw = 2u;
        vp1.ny = 1u; vp1.nx = 1u; vp1.n_tokens = 1u;

        /* Encode frame 0 alone: grid = {t=1, h=2, w=4} -> 8 patches, 2 tokens -> 6 floats */
        q4_vis_patches_t vp_f0;
        memset(&vp_f0, 0, sizeof(vp_f0));
        vp_f0.patches = patches;
        vp_f0.n_patches = 8u; vp_f0.patch_dim = 6u;
        vp_f0.grid_t = 1u; vp_f0.ph = 2u; vp_f0.pw = 4u;
        vp_f0.ny = 1u; vp_f0.nx = 2u; vp_f0.n_tokens = 2u;

        q4_vis_emb_t e0 = {0}, e1 = {0}, ef0 = {0}, e0_tanh = {0};
        CHECK(q4_vis_encode_video_patches(q4v_path, &vp0, &vo, &e0) == 0 &&
              q4_vis_encode_video_patches(q4v_path, &vp1, &vo, &e1) == 0 &&
              q4_vis_encode_video_patches(q4v_path, &vp_f0, &vo, &ef0) == 0 &&
              e0.n_tokens == 4u && e0.out_dim == 3u &&
              e1.n_tokens == 1u && e1.out_dim == 3u,
              "T4b tiny Qwen4 ViT forward passes succeed");

        float max_err = 0.0f;
        for (int i = 0; i < 12; i++) {
            float err = fabsf(e0.data[i] - k_goldens[mode][i]);
            if (err > max_err) max_err = err;
        }
        for (int i = 0; i < 3; i++) {
            float err = fabsf(e1.data[i] - k_goldens[mode][12 + i]);
            if (err > max_err) max_err = err;
        }
        float max_iso = 0.0f;
        for (int i = 0; i < 6; i++) {
            float err = fabsf(ef0.data[i] - e0.data[i]);
            if (err > max_iso) max_iso = err;
        }
        printf("  [T4 mw=%u] max_golden_err=%.3e (limit 3e-6), max_temporal_isolation_err=%.3e\n",
               mw, max_err, max_iso);
        CHECK(max_err < 3e-6f, "T4c tiny Qwen4 ViT exact <3e-6 parity vs NumPy-verified golden");
        CHECK(max_iso < 1e-6f, "T4d frame-0 isolated encode matches prefix of t=2 video <1e-6 (zero cross-frame attn)");

        /* Confirm merger_gelu_tanh toggle changes CPU merger output vs exact erf GELU */
        vo.merger_gelu_tanh = true;
        CHECK(q4_vis_encode_video_patches(q4v_path, &vp0, &vo, &e0_tanh) == 0,
              "T4e merger_gelu_tanh=true CPU forward succeeds");
        float max_act_diff = 0.0f;
        for (int i = 0; i < 12; i++) {
            float d = fabsf(e0.data[i] - e0_tanh.data[i]);
            if (d > max_act_diff) max_act_diff = d;
        }
        CHECK(max_act_diff > 1e-6f, "T4f CPU merger honors merger_gelu_tanh (exact erf != tanh GELU)");

        /* Confirm q4_vis_expand_emb_to_spans uses emb->out_dim (3) instead of hardcoded 2048 */
        q4_vis_span_t tiny_sp[2];
        CHECK(q4_vis_expand_emb_to_spans(&e0, tiny_sp, 2u) == 2 &&
              tiny_sp[0].emb == e0.data &&
              tiny_sp[1].emb == e0.data + 2u * 3u,
              "T4g q4_vis_expand_emb_to_spans uses emb->out_dim stride cleanly");

        q4_vis_emb_free(&e0);
        q4_vis_emb_free(&e1);
        q4_vis_emb_free(&ef0);
        q4_vis_emb_free(&e0_tanh);
        for (int j = 0; j < 21; j++) free(tensors[j].vals);
        unlink(q4v_path);
    }
}

/* ============================================================================
 * Group 5: End-to-End Synthetic 4-Frame & 8-Frame P=16 Video ViT Forward Pass,
 *          Q4VE Round-Trip & Mixed 248056/248057 Mapping
 * ========================================================================== */

static int write_synth_p16_q4v(const char *path, uint32_t mat_dtype) {
    const uint32_t depth = 2u, D = 64u, H = 4u, FFN = 96u, P = 16u, G = 8u;
    const uint32_t MI = 4u * D, MH = 128u, DO = Q4_VIS_OUT_HIDDEN_SIZE;
    const uint32_t n_tensors = 3u + depth * 12u + 6u; /* 33 */

    syn_tensor_t *ts = (syn_tensor_t *)calloc(n_tensors, sizeof(*ts));
    if (!ts) return -1;

    uint32_t idx = 0u;
    uint32_t rng = 0x51A9F00Du;
    #define ADD_T(TID, LID, DT, ND, D0, D1, D2, D3, D4, IS_NW) \
        do { \
            syn_tensor_t *_t = &ts[idx++]; \
            _t->tid = (TID); _t->layer_id = (LID); _t->dtype = (DT); _t->ndims = (ND); \
            _t->dims[0] = (D0); _t->dims[1] = (D1); _t->dims[2] = (D2); _t->dims[3] = (D3); _t->dims[4] = (D4); \
            size_t _ne = 1u; \
            for (uint8_t _k = 0u; _k < (ND); _k++) _ne *= _t->dims[_k]; \
            _t->n_elems = _ne; \
            _t->vals = (float *)malloc(_ne * sizeof(float)); \
            for (size_t _m = 0u; _m < _ne; _m++) { \
                rng = rng * 1664525u + 1013904223u; \
                float _v = ((float)((int32_t)(rng >> 20) - 2048)) * (0.04f / 2048.0f); \
                if (IS_NW) _v += 1.0f; \
                _t->vals[_m] = _v; \
            } \
        } while (0)

    ADD_T(Q4_VTID_PATCH_EMBED_W, Q4_VIS_LAYER_GLOBAL, mat_dtype,  5u, D, 3u, 2u, P, P, false);
    ADD_T(Q4_VTID_PATCH_EMBED_B, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 1u, D, 0u, 0u, 0u, 0u, false);
    ADD_T(Q4_VTID_POS_EMBED_W,   Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 2u, G * G, D, 0u, 0u, 0u, false);

    for (uint16_t L = 0u; L < depth; L++) {
        ADD_T(Q4_VTID_BLK_NORM1_W,     L, Q4_VDT_F32, 1u, D,      0u,  0u, 0u, 0u, true);
        ADD_T(Q4_VTID_BLK_NORM1_B,     L, Q4_VDT_F32, 1u, D,      0u,  0u, 0u, 0u, false);
        ADD_T(Q4_VTID_BLK_ATTN_QKV_W,  L, mat_dtype,  2u, 3u * D, D,   0u, 0u, 0u, false);
        ADD_T(Q4_VTID_BLK_ATTN_QKV_B,  L, Q4_VDT_F32, 1u, 3u * D, 0u,  0u, 0u, 0u, false);
        ADD_T(Q4_VTID_BLK_ATTN_PROJ_W, L, mat_dtype,  2u, D,      D,   0u, 0u, 0u, false);
        ADD_T(Q4_VTID_BLK_ATTN_PROJ_B, L, Q4_VDT_F32, 1u, D,      0u,  0u, 0u, 0u, false);
        ADD_T(Q4_VTID_BLK_NORM2_W,     L, Q4_VDT_F32, 1u, D,      0u,  0u, 0u, 0u, true);
        ADD_T(Q4_VTID_BLK_NORM2_B,     L, Q4_VDT_F32, 1u, D,      0u,  0u, 0u, 0u, false);
        ADD_T(Q4_VTID_BLK_MLP_FC1_W,   L, mat_dtype,  2u, FFN,    D,   0u, 0u, 0u, false);
        ADD_T(Q4_VTID_BLK_MLP_FC1_B,   L, Q4_VDT_F32, 1u, FFN,    0u,  0u, 0u, 0u, false);
        ADD_T(Q4_VTID_BLK_MLP_FC2_W,   L, mat_dtype,  2u, D,      FFN, 0u, 0u, 0u, false);
        ADD_T(Q4_VTID_BLK_MLP_FC2_B,   L, Q4_VDT_F32, 1u, D,      0u,  0u, 0u, 0u, false);
    }

    ADD_T(Q4_VTID_MERGER_NORM_W, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 1u, D,  0u, 0u, 0u, 0u, true);
    ADD_T(Q4_VTID_MERGER_NORM_B, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 1u, D,  0u, 0u, 0u, 0u, false);
    ADD_T(Q4_VTID_MERGER_FC1_W,  Q4_VIS_LAYER_GLOBAL, mat_dtype,  2u, MH, MI, 0u, 0u, 0u, false);
    ADD_T(Q4_VTID_MERGER_FC1_B,  Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 1u, MH, 0u, 0u, 0u, 0u, false);
    ADD_T(Q4_VTID_MERGER_FC2_W,  Q4_VIS_LAYER_GLOBAL, mat_dtype,  2u, DO, MH, 0u, 0u, 0u, false);
    ADD_T(Q4_VTID_MERGER_FC2_B,  Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 1u, DO, 0u, 0u, 0u, 0u, false);
    #undef ADD_T

    q4_vis_header_t hdr;
    init_default_q4v_header(&hdr, depth, D, H, FFN, P, G, MH, DO, mat_dtype);
    hdr.flags |= Q4_VFLAG_MERGER_PRE_NORM;

    int rc = write_q4v_archive(path, &hdr, ts, n_tensors);
    for (uint32_t i = 0u; i < n_tensors; i++) free(ts[i].vals);
    free(ts);
    return rc;
}

static double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
}

static void test_e2e_4f_8f_video_and_q4ve_roundtrip(void) {
    printf("[group 5] End-to-end 4-frame & 8-frame P=16 video ViT + Q4VE round-trip + mixed 248056/248057 map\n");
    long pid = (long)getpid();
    char pf32[128], pf16[128], pq8[128], pe8[128];
    snprintf(pf32, sizeof(pf32), "/tmp/q4_vm_p16_f32_%ld.q4v", pid);
    snprintf(pf16, sizeof(pf16), "/tmp/q4_vm_p16_f16_%ld.q4v", pid);
    snprintf(pq8,  sizeof(pq8),  "/tmp/q4_vm_p16_q8_%ld.q4v",  pid);
    snprintf(pe8,  sizeof(pe8),  "/tmp/q4_vm_8f_%ld.q4ve",     pid);

    CHECK(write_synth_p16_q4v(pf32, Q4_VDT_F32)  == 0 &&
          write_synth_p16_q4v(pf16, Q4_VDT_F16)  == 0 &&
          write_synth_p16_q4v(pq8,  Q4_VDT_Q8_0) == 0,
          "T5.1 generated synthetic P=16 (K=1536, out_dim=2048) F32/F16/Q8_0 Q4V1 containers");

    /* 8 distinct 64x64 RGB frames (moving bright bar across frames -> temporal variance) */
    const uint32_t W = 64u, H = 64u;
    q4_vis_image_t frames[8];
    for (uint32_t f = 0u; f < 8u; f++) {
        frames[f].w = W; frames[f].h = H;
        frames[f].rgb = (uint8_t *)malloc((size_t)W * H * 3u);
        for (uint32_t y = 0u; y < H; y++) {
            for (uint32_t x = 0u; x < W; x++) {
                size_t o = ((size_t)y * W + x) * 3u;
                uint32_t bar = (x >= f * 8u && x < (f + 1u) * 8u) ? 220u : 20u;
                frames[f].rgb[o + 0] = (uint8_t)((bar + (y * 3u)) & 255u);
                frames[f].rgb[o + 1] = (uint8_t)(((x * 4u) ^ (f * 29u)) & 255u);
                frames[f].rgb[o + 2] = (uint8_t)((y * 4u + f * 17u) & 255u);
            }
        }
    }

    q4_vis_encode_opts_t vo; q4_vis_encode_opts_default(&vo);
    vo.backend = Q4_VIS_BACKEND_CPU;
    vo.override_min_pixels = true;
    vo.min_pixels = 0u;
    vo.vid_max_pixels = 65536u;
    vo.verify_tensor_crc = true;

    /* 4-frame video (grid_t=2, ny=2, nx=2 -> 8 tokens x 2048) */
    q4_vis_emb_t v4_f32 = {0}, v4_f16 = {0}, v4_q8 = {0};
    CHECK(q4_vis_encode_video_frames(pf32, frames, 4u, &vo, &v4_f32) == 0 &&
          q4_vis_encode_video_frames(pf16, frames, 4u, &vo, &v4_f16) == 0 &&
          q4_vis_encode_video_frames(pq8,  frames, 4u, &vo, &v4_q8)  == 0 &&
          v4_f32.grid_t == 2u && v4_f32.grid_y == 2u && v4_f32.grid_x == 2u &&
          v4_f32.n_tokens == 8u && v4_f32.out_dim == Q4_VIS_OUT_HIDDEN_SIZE,
          "T5.2 4-frame P=16 video encode (grid 2x2x2 = 8x2048) succeeds across F32/F16/Q8_0");

    double c4_f16 = cosine_sim(v4_f32.data, v4_f16.data, (size_t)v4_f32.n_tokens * v4_f32.out_dim);
    double c4_q8  = cosine_sim(v4_f32.data, v4_q8.data,  (size_t)v4_f32.n_tokens * v4_f32.out_dim);
    printf("  [T5 4-frame] cos(F16,F32)=%.6f, cos(Q8_0,F32)=%.6f\n", c4_f16, c4_q8);
    CHECK(c4_f16 > 0.9999 && c4_q8 > 0.9990,
          "T5.3 4-frame video ViT parity: F16 > 0.9999 & Q8_0 > 0.9990 vs F32");

    /* 8-frame video (grid_t=4, ny=2, nx=2 -> 16 tokens x 2048): chunked invariance + 1T vs 4T + Q4VE */
    q4_vis_emb_t v8_c4 = {0}, v8_c1 = {0}, v8_t1 = {0}, v8_t4 = {0}, v8_rd = {0};
    vo.video_max_chunk_nt = 4u; vo.n_threads = 1u;
    CHECK(q4_vis_encode_video_frames(pq8, frames, 8u, &vo, &v8_c4) == 0 &&
          v8_c4.grid_t == 4u && v8_c4.grid_y == 2u && v8_c4.grid_x == 2u && v8_c4.n_tokens == 16u,
          "T5.4 8-frame P=16 Q8_0 video encode (grid 4x2x2 = 16x2048) succeeds");
    vo.video_max_chunk_nt = 1u; vo.n_threads = 1u;
    CHECK(q4_vis_encode_video_frames(pq8, frames, 8u, &vo, &v8_c1) == 0 &&
          memcmp(v8_c4.data, v8_c1.data, (size_t)v8_c4.n_tokens * v8_c4.out_dim * sizeof(float)) == 0,
          "T5.5 8-frame video chunk_nt=4 vs chunk_nt=1 is 0-ULP bit-exact");

    vo.video_max_chunk_nt = 2u; vo.n_threads = 1u;
    CHECK(q4_vis_encode_video_frames(pq8, frames, 8u, &vo, &v8_t1) == 0, "T5.6a 1T encode ok");
    vo.n_threads = 4u;
    CHECK(q4_vis_encode_video_frames(pq8, frames, 8u, &vo, &v8_t4) == 0 &&
          memcmp(v8_t1.data, v8_t4.data, (size_t)v8_t1.n_tokens * v8_t1.out_dim * sizeof(float)) == 0,
          "T5.6b 8-frame video 1T vs 4T is 0-ULP bit-exact");

    /* Confirm prefix of 8-frame video matches 4-frame video (zero cross-temporal-pair leakage) */
    CHECK(memcmp(v4_q8.data, v8_c4.data, (size_t)v4_q8.n_tokens * v4_q8.out_dim * sizeof(float)) == 0,
          "T5.7 first 2 temporal pairs of 8-frame video bit-identical to 4-frame video");

    /* Q4VE save/load round-trip */
    CHECK(q4_vis_save_q4ve(pe8, &v8_c4) == 0 &&
          q4_vis_load_q4ve(pe8, &v8_rd) == 0 &&
          v8_rd.grid_t == 4u && v8_rd.grid_y == 2u && v8_rd.grid_x == 2u &&
          v8_rd.n_tokens == 16u && v8_rd.out_dim == Q4_VIS_OUT_HIDDEN_SIZE &&
          memcmp(v8_rd.data, v8_c4.data, (size_t)v8_c4.n_tokens * v8_c4.out_dim * sizeof(float)) == 0,
          "T5.8 8-frame video Q4VE save/load CRC32 round-trip bit-exact");

    /* Still image encode + mixed 248056/248057 prompt mapping (whole-run & timestamped) */
    q4_vis_emb_t img_emb = {0};
    vo.max_pixels = 4096u;
    CHECK(q4_vis_encode_rgb(pq8, frames[0].rgb, W, H, &vo, &img_emb) == 0 &&
          img_emb.grid_t == 1u && img_emb.grid_y == 2u && img_emb.grid_x == 2u && img_emb.n_tokens == 4u,
          "T5.9 still image encode on same Conv3D Q4V1 produces 1x2x2=4 tokens");

    /* Build mixed prompt: [text, VS, 16*VP (whole 8f video), VE, text, VS, 4*IP (image), VE, text] */
    {
        const int32_t VS = (int32_t)Q4_VIS_TOK_VISION_START;
        const int32_t VE = (int32_t)Q4_VIS_TOK_VISION_END;
        const int32_t IP = (int32_t)Q4_VIS_TOK_IMAGE_PAD;
        const int32_t VP = (int32_t)Q4_VIS_TOK_VIDEO_PAD;
        int32_t toks[27];
        uint32_t k = 0u;
        toks[k++] = 1;
        toks[k++] = VS;
        for (int j = 0; j < 16; j++) toks[k++] = VP;
        toks[k++] = VE;
        toks[k++] = 2;
        toks[k++] = VS;
        for (int j = 0; j < 4; j++) toks[k++] = IP;
        toks[k++] = VE;
        toks[k++] = 3;

        q4_vis_span_t img_sp = { img_emb.grid_t, img_emb.grid_y, img_emb.grid_x, img_emb.data };
        q4_vis_span_t vid_sp = { v8_rd.grid_t,   v8_rd.grid_y,   v8_rd.grid_x,   v8_rd.data };
        q4_vis_span_t flat_sp[2] = { vid_sp, img_sp };

        int32_t p_ex[27 * 3], p_leg[27 * 3];
        int32_t d_ex = 0, d_leg = 0;
        const float *r_ex[27], *r_leg[27];
        /* Video bump = max(4,2,2)=4 (delta -12), Image bump = max(1,2,2)=2 (delta -2) => total delta -14 */
        CHECK(q4_vis_build_pos3d_ex(toks, k, &img_sp, 1u, &vid_sp, 1u, NULL, p_ex, &d_ex) == 0 &&
              q4_vis_build_pos3d(toks, k, flat_sp, 2u, p_leg, &d_leg) == 0 &&
              d_ex == -14 && d_leg == -14 &&
              memcmp(p_ex, p_leg, sizeof(p_ex)) == 0 &&
              q4_vis_map_prompt_embs_ex(toks, k, &img_sp, 1u, &vid_sp, 1u, NULL, r_ex) == 20 &&
              q4_vis_map_prompt_embs(toks, k, flat_sp, 2u, r_leg) == 20 &&
              memcmp(r_ex, r_leg, sizeof(r_ex)) == 0 &&
              r_ex[2]  == v8_rd.data &&
              r_ex[17] == v8_rd.data + 15u * Q4_VIS_OUT_HIDDEN_SIZE &&
              r_ex[21] == img_emb.data &&
              r_ex[24] == img_emb.data + 3u * Q4_VIS_OUT_HIDDEN_SIZE,
              "T5.10 mixed whole-run 8-frame video (248057) + still image (248056) M-RoPE & emb map exact");
    }

    /* Build timestamped 8-frame video + still image mixed prompt via expand + unexpanded */
    {
        const int32_t VS = (int32_t)Q4_VIS_TOK_VISION_START;
        const int32_t VE = (int32_t)Q4_VIS_TOK_VISION_END;
        const int32_t IP = (int32_t)Q4_VIS_TOK_IMAGE_PAD;
        const int32_t VP = (int32_t)Q4_VIS_TOK_VIDEO_PAD;
        int32_t toks[48];
        uint32_t k = 0u;
        toks[k++] = 1;
        /* Image first */
        toks[k++] = VS; uint32_t off_img = k; for (int j = 0; j < 4; j++) toks[k++] = IP; toks[k++] = VE;
        /* 4 timestamped video temporal slices */
        uint32_t off_v[4];
        for (int f = 0; f < 4; f++) {
            toks[k++] = 50 + f;
            toks[k++] = VS;
            off_v[f] = k;
            for (int j = 0; j < 4; j++) toks[k++] = VP;
            toks[k++] = VE;
        }
        toks[k++] = 99;

        q4_vis_span_t img_sp = { 1u, 2u, 2u, img_emb.data };
        q4_vis_span_t vid_sp = { 4u, 2u, 2u, v8_rd.data };
        q4_vis_span_t exp_flat[5];
        exp_flat[0] = img_sp;
        int n_exp = q4_vis_expand_emb_to_spans(&v8_rd, exp_flat + 1, 4u);

        int32_t p_ex[48 * 3], p_leg[48 * 3];
        int32_t d_ex = 0, d_leg = 0;
        const float *r_ex[48], *r_leg[48];
        /* 5 spans of 4 tokens each advancing by 2 -> delta = 5 * (2 - 4) = -10 */
        CHECK(n_exp == 4 &&
              q4_vis_build_pos3d_ex(toks, k, &img_sp, 1u, &vid_sp, 1u, NULL, p_ex, &d_ex) == 0 &&
              q4_vis_build_pos3d(toks, k, exp_flat, 5u, p_leg, &d_leg) == 0 &&
              d_ex == -10 && d_leg == -10 &&
              memcmp(p_ex, p_leg, (size_t)k * 3u * sizeof(int32_t)) == 0 &&
              q4_vis_map_prompt_embs_ex(toks, k, &img_sp, 1u, &vid_sp, 1u, NULL, r_ex) == 20 &&
              q4_vis_map_prompt_embs(toks, k, exp_flat, 5u, r_leg) == 20 &&
              memcmp(r_ex, r_leg, (size_t)k * sizeof(const float *)) == 0 &&
              r_ex[off_img]  == img_emb.data &&
              r_ex[off_v[0]] == v8_rd.data + 0u  * Q4_VIS_OUT_HIDDEN_SIZE &&
              r_ex[off_v[3]] == v8_rd.data + 12u * Q4_VIS_OUT_HIDDEN_SIZE,
              "T5.11 mixed still image (248056) + timestamped 8-frame video (248057) M-RoPE & emb map exact");
    }

    q4_vis_emb_free(&v4_f32); q4_vis_emb_free(&v4_f16); q4_vis_emb_free(&v4_q8);
    q4_vis_emb_free(&v8_c4);  q4_vis_emb_free(&v8_c1);
    q4_vis_emb_free(&v8_t1);  q4_vis_emb_free(&v8_t4);  q4_vis_emb_free(&v8_rd);
    q4_vis_emb_free(&img_emb);
    for (uint32_t f = 0u; f < 8u; f++) q4_vis_image_free(&frames[f]);
    unlink(pf32); unlink(pf16); unlink(pq8); unlink(pe8);
}

int main(void) {
    test_mrope_reference_vectors();
    test_qwen4_mixed_multiframe_mrope();
    test_conv3d_patch_order_and_guards();
    test_tiny_vit_numpy_golden_parity();
    test_e2e_4f_8f_video_and_q4ve_roundtrip();

    printf("\n=== test_video_mrope_q4v1 summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
