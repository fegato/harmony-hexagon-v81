/* SPDX-License-Identifier: Apache-2.0
 *
 * test_vlocr_builder.h — Shared Synthetic Q4VLOCR v1 ("Q4VO") Container &
 *                        Uncompressed PNG Builder for Unit & CLI/JNI Tests.
 */

#ifndef Q4_TEST_VLOCR_BUILDER_H
#define Q4_TEST_VLOCR_BUILDER_H

#include "q4_vlocr.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct syn_buf {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} syn_buf_t;

static inline bool sb_grow(syn_buf_t *b, size_t need) {
    if (need <= b->cap) return true;
    size_t nc = b->cap ? b->cap : 4096u;
    while (nc < need) nc *= 2u;
    uint8_t *nd = (uint8_t *)realloc(b->data, nc);
    if (!nd) return false;
    b->data = nd;
    b->cap  = nc;
    return true;
}

static inline bool sb_append(syn_buf_t *b, const void *src, size_t n) {
    if (!sb_grow(b, b->len + n)) return false;
    if (n > 0u) memcpy(b->data + b->len, src, n);
    b->len += n;
    return true;
}

static inline bool sb_pad_to(syn_buf_t *b, size_t align) {
    const size_t aligned = (b->len + align - 1u) & ~(align - 1u);
    if (aligned == b->len) return true;
    if (!sb_grow(b, aligned)) return false;
    memset(b->data + b->len, 0, aligned - b->len);
    b->len = aligned;
    return true;
}

static inline uint16_t f32_to_f16_ref(float f) {
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp  = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255u) return (uint16_t)(sign | (mant ? 0x7E00u : 0x7C00u));
    const int32_t he = (int32_t)exp - 127 + 15;
    if (he >= 31) return (uint16_t)(sign | 0x7C00u);
    if (he <= 0) return (uint16_t)sign;
    return (uint16_t)(sign | ((uint32_t)he << 10u) | (mant >> 13u));
}

static inline uint32_t lcg_next(uint32_t *st) {
    *st = (*st) * 1664525u + 1013904223u;
    return *st;
}

static inline float lcg_f32(uint32_t *st, float amp) {
    const float u = (float)(lcg_next(st) & 0xFFFFu) / 32768.0f - 1.0f;
    return u * amp;
}

static inline uint8_t *make_tensor_payload(uint32_t qtype, uint32_t rows, uint32_t cols,
                                           float amp, bool all_ones, uint32_t *rng,
                                           size_t *out_bytes) {
    const uint64_t bsz = q4_vlocr_tensor_expected_bytes(qtype, rows, cols);
    uint8_t *buf = (uint8_t *)calloc(1u, (size_t)bsz);
    if (!buf) return NULL;
    *out_bytes = (size_t)bsz;

    if (qtype == Q4_VLOCR_QT_F32) {
        float *f = (float *)buf;
        for (size_t i = 0u; i < (size_t)rows * cols; i++) {
            f[i] = all_ones ? 1.0f : lcg_f32(rng, amp);
        }
    } else if (qtype == Q4_VLOCR_QT_F16) {
        for (size_t i = 0u; i < (size_t)rows * cols; i++) {
            const uint16_t h = f32_to_f16_ref(all_ones ? 1.0f : lcg_f32(rng, amp));
            buf[i * 2u + 0u] = (uint8_t)(h & 0xFFu);
            buf[i * 2u + 1u] = (uint8_t)(h >> 8u);
        }
    } else if (qtype == Q4_VLOCR_QT_Q8_0) {
        const uint32_t nblk = (cols + 31u) / 32u;
        const uint16_t d16 = f32_to_f16_ref(amp / 127.0f);
        for (uint32_t r = 0u; r < rows; r++) {
            for (uint32_t b = 0u; b < nblk; b++) {
                uint8_t *bp = buf + ((size_t)r * nblk + b) * 34u;
                bp[0] = (uint8_t)(d16 & 0xFFu);
                bp[1] = (uint8_t)(d16 >> 8u);
                const uint32_t rem = (b * 32u + 32u <= cols) ? 32u : (cols - b * 32u);
                for (uint32_t i = 0u; i < rem; i++) {
                    const int8_t q = (int8_t)((int)(lcg_next(rng) % 121u) - 60);
                    bp[2u + i] = (uint8_t)q;
                }
            }
        }
    } else if (qtype == Q4_VLOCR_QT_Q8_ROW) {
        const size_t qlen = (size_t)rows * cols;
        for (size_t i = 0u; i < qlen; i++) {
            buf[i] = (uint8_t)(int8_t)((int)(lcg_next(rng) % 121u) - 60);
        }
        const float sc = amp / 127.0f;
        for (uint32_t r = 0u; r < rows; r++) {
            memcpy(buf + qlen + (size_t)r * 4u, &sc, 4u);
        }
    } else if (qtype == Q4_VLOCR_QT_W4_G64) {
        const uint32_t ng = cols / 64u;
        const uint16_t d16 = f32_to_f16_ref(amp / 7.0f);
        for (uint32_t r = 0u; r < rows; r++) {
            for (uint32_t g = 0u; g < ng; g++) {
                uint8_t *bp = buf + ((size_t)r * ng + g) * 34u;
                bp[0] = (uint8_t)(d16 & 0xFFu);
                bp[1] = (uint8_t)(d16 >> 8u);
                for (uint32_t i = 0u; i < 32u; i++) {
                    const uint8_t lo = (uint8_t)(4u + (lcg_next(rng) % 9u));
                    const uint8_t hi = (uint8_t)(4u + (lcg_next(rng) % 9u));
                    bp[2u + i] = (uint8_t)(lo | (hi << 4u));
                }
            }
        }
    }
    return buf;
}

typedef struct syn_tentry {
    uint32_t role_id;
    int32_t  layer_id;
    uint32_t qtype;
    uint32_t rows;
    uint32_t cols;
    uint8_t *payload;
    size_t   bytes;
} syn_tentry_t;

static inline int write_synthetic_q4vo_ex(const char *path,
                                          uint32_t llm_layers,
                                          uint64_t gqa_mask,
                                          uint32_t head_qtype,
                                          bool tied_embed,
                                          bool uthmani_vocab,
                                          uint32_t seed) {
    /* Mini geometry exercising ALL real OvisOCR3 (24L) and Nuqta (26L) paths! */
    const uint32_t VD = 2u, VH = 64u, VNH = 4u, VHD = 16u, VFFN = 128u;
    const uint32_t VP = 4u, VG = 4u, VMI = VH * 4u, VMH = VH * 4u;
    const uint32_t H = 64u, I = 128u, V = 64u;
    const uint32_t HK = 4u, HV = 4u, DK = 16u, DV = 16u, CK = 4u;
    const uint32_t C_ssm = 2u * HK * DK + HV * DV; /* 192 */
    const uint32_t V_dim = HV * DV;               /* 64 */
    const uint32_t NQ = 4u, NKV = 2u, HD = 32u;   /* NQ*HD = 128 */
    const uint32_t PK = 3u * VP * VP;             /* 48 */

    const uint32_t max_vit = 3u + 12u * VD + 6u;
    const uint32_t max_llm = 3u + llm_layers * 15u;
    syn_tentry_t *vit = (syn_tentry_t *)calloc(max_vit, sizeof(*vit));
    syn_tentry_t *llm = (syn_tentry_t *)calloc(max_llm, sizeof(*llm));
    if (!vit || !llm) { free(vit); free(llm); return -1; }
    uint32_t nv = 0u, nl = 0u;
    uint32_t rng = seed;

#define Q4TB_ADD_T(arr, cnt, role, lid, qt, r, c, amp, ones) do { \
    arr[cnt].role_id  = (role); \
    arr[cnt].layer_id = (lid);  \
    arr[cnt].qtype    = (qt);   \
    arr[cnt].rows     = (r);    \
    arr[cnt].cols     = (c);    \
    arr[cnt].payload  = make_tensor_payload((qt), (r), (c), (amp), (ones), &rng, &arr[cnt].bytes); \
    if (!arr[cnt].payload) goto fail; \
    (cnt)++; \
} while (0)

    Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_PATCH_W, -1, Q4_VLOCR_QT_F32, VH, PK, 0.05f, false);
    Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_PATCH_B, -1, Q4_VLOCR_QT_F32, VH, 1u, 0.01f, false);
    Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_POS_W,   -1, Q4_VLOCR_QT_F16, VG * VG, VH, 0.02f, false);
    for (uint32_t l = 0u; l < VD; l++) {
        const int32_t lid = (int32_t)l;
        Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_NORM1_W, lid, Q4_VLOCR_QT_F32,  VH, 1u, 1.0f, true);
        Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_NORM1_B, lid, Q4_VLOCR_QT_F32,  VH, 1u, 0.0f, false);
        Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_QKV_W,   lid, Q4_VLOCR_QT_Q8_0, 3u * VH, VH, 0.05f, false);
        Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_QKV_B,   lid, Q4_VLOCR_QT_F32,  3u * VH, 1u, 0.01f, false);
        Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_PROJ_W,  lid, Q4_VLOCR_QT_Q8_0, VH, VH, 0.05f, false);
        Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_PROJ_B,  lid, Q4_VLOCR_QT_F32,  VH, 1u, 0.01f, false);
        Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_NORM2_W, lid, Q4_VLOCR_QT_F32,  VH, 1u, 1.0f, true);
        Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_NORM2_B, lid, Q4_VLOCR_QT_F32,  VH, 1u, 0.0f, false);
        Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_FC1_W,   lid, Q4_VLOCR_QT_Q8_0, VFFN, VH, 0.05f, false);
        Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_FC1_B,   lid, Q4_VLOCR_QT_F32,  VFFN, 1u, 0.01f, false);
        Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_FC2_W,   lid, Q4_VLOCR_QT_Q8_0, VH, VFFN, 0.05f, false);
        Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_FC2_B,   lid, Q4_VLOCR_QT_F32,  VH, 1u, 0.01f, false);
    }
    Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_NORM_W, -1, Q4_VLOCR_QT_F32,  VH, 1u, 1.0f, true);
    Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_NORM_B, -1, Q4_VLOCR_QT_F32,  VH, 1u, 0.0f, false);
    Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_FC1_W,  -1, Q4_VLOCR_QT_Q8_0, VMH, VMI, 0.05f, false);
    Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_FC1_B,  -1, Q4_VLOCR_QT_F32,  VMH, 1u, 0.01f, false);
    Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_FC2_W,  -1, Q4_VLOCR_QT_Q8_0, H, VMH, 0.05f, false);
    Q4TB_ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_FC2_B,  -1, Q4_VLOCR_QT_F32,  H, 1u, 0.01f, false);

    Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_TOKEN_EMBD,  -1, head_qtype,      V, H, 0.10f, false);
    Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_OUTPUT_NORM, -1, Q4_VLOCR_QT_F32, H, 1u, 0.02f, false);
    if (!tied_embed) {
        Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_LM_HEAD, -1, head_qtype,      V, H, 0.10f, false);
    }
    for (uint32_t l = 0u; l < llm_layers; l++) {
        const int32_t lid = (int32_t)l;
        const bool is_gqa = (((gqa_mask >> l) & 1ULL) != 0ULL);
        Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_ATTN_NORM, lid, Q4_VLOCR_QT_F32,    H, 1u, 0.02f, false);
        Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_FFN_NORM,  lid, Q4_VLOCR_QT_F32,    H, 1u, 0.02f, false);
        Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_FFN_GATE,  lid, Q4_VLOCR_QT_W4_G64, I, H, 0.05f, false);
        Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_FFN_UP,    lid, Q4_VLOCR_QT_W4_G64, I, H, 0.05f, false);
        Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_FFN_DOWN,  lid, Q4_VLOCR_QT_W4_G64, H, I, 0.05f, false);
        if (!is_gqa) {
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_QKV,     lid, Q4_VLOCR_QT_W4_G64, C_ssm, H, 0.05f, false);
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_GATE,    lid, Q4_VLOCR_QT_W4_G64, V_dim, H, 0.05f, false);
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_BETA,    lid, Q4_VLOCR_QT_Q8_ROW, HV, H, 0.05f, false);
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_ALPHA,   lid, Q4_VLOCR_QT_Q8_ROW, HV, H, 0.05f, false);
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_CONV1D,  lid, Q4_VLOCR_QT_F32,    C_ssm, CK, 0.08f, false);
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_SSM_A,   lid, Q4_VLOCR_QT_F32,    HV, 1u, 0.1f, false);
            {
                float *sa = (float *)llm[nl - 1u].payload;
                for (uint32_t i = 0u; i < HV; i++) sa[i] = -0.35f - 0.05f * (float)i;
            }
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_DT_BIAS, lid, Q4_VLOCR_QT_F32,    HV, 1u, 0.1f, false);
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_NORM,    lid, Q4_VLOCR_QT_F32,    DV, 1u, 1.0f, true);
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_OUT,     lid, Q4_VLOCR_QT_W4_G64, H, V_dim, 0.05f, false);
        } else {
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_Q,      lid, Q4_VLOCR_QT_W4_G64, NQ * HD * 2u, H, 0.05f, false);
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_K,      lid, Q4_VLOCR_QT_W4_G64, NKV * HD, H, 0.05f, false);
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_V,      lid, Q4_VLOCR_QT_W4_G64, NKV * HD, H, 0.05f, false);
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_O,      lid, Q4_VLOCR_QT_W4_G64, H, NQ * HD, 0.05f, false);
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_Q_NORM, lid, Q4_VLOCR_QT_F32,    HD, 1u, 0.02f, false);
            Q4TB_ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_K_NORM, lid, Q4_VLOCR_QT_F32,    HD, 1u, 0.02f, false);
        }
    }
#undef Q4TB_ADD_T

    syn_buf_t tok_tbl = { NULL, 0u, 0u };
    {
        const uint32_t magic_t = Q4_VLOCR_TOK_MAGIC;
        const uint32_t tcnt    = V;
        if (!sb_append(&tok_tbl, &magic_t, 4u) || !sb_append(&tok_tbl, &tcnt, 4u)) {
            free(tok_tbl.data); goto fail;
        }
        syn_buf_t blob = { NULL, 0u, 0u };
        uint32_t *offs = (uint32_t *)calloc(V + 1u, sizeof(uint32_t));
        if (!offs) { free(tok_tbl.data); goto fail; }
        for (uint32_t i = 0u; i < V; i++) {
            offs[i] = (uint32_t)blob.len;
            const char *s = NULL;
            char tmp[64];
            if (uthmani_vocab) {
                /* Authentic Hafs Uthmani Quranic tokens (Tashkeel, U+0670, U+0671, U+06D6, U+06DD) */
                static const char *const k_uth[4] = {
                    "\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 ",
                    "\xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 ",
                    "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x92\xD9\x85\xD9\x8E\xD9\xB0\xD9\x86\xD9\x90\xDB\x96 ",
                    "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x90\xD9\x8A\xD9\x85\xD9\x90 \xDB\x9D\xD9\xA1 "
                };
                s = k_uth[i & 3u];
            } else if (i == 0u) {
                s = "\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 ";
            } else if (i == 1u) {
                s = "\xD8\xA7\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90";
            } else if (i == 2u) {
                const uint8_t b = 0xD8u;
                if (!sb_append(&blob, &b, 1u)) { free(offs); free(blob.data); free(tok_tbl.data); goto fail; }
                continue;
            } else if (i == 3u) {
                const uint8_t b = 0xA8u;
                if (!sb_append(&blob, &b, 1u)) { free(offs); free(blob.data); free(tok_tbl.data); goto fail; }
                continue;
            } else {
                snprintf(tmp, sizeof(tmp), "t%u ", (unsigned int)i);
                s = tmp;
            }
            if (!sb_append(&blob, s, strlen(s))) { free(offs); free(blob.data); free(tok_tbl.data); goto fail; }
        }
        offs[V] = (uint32_t)blob.len;
        if (!sb_append(&tok_tbl, offs, (size_t)(V + 1u) * 4u) ||
            !sb_append(&tok_tbl, blob.data, blob.len)) {
            free(offs); free(blob.data); free(tok_tbl.data); goto fail;
        }
        free(offs);
        free(blob.data);
    }

    syn_buf_t fbuf = { NULL, 0u, 0u };
    q4_vlocr_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic        = Q4_VLOCR_MAGIC;
    hdr.version      = Q4_VLOCR_VERSION;
    hdr.header_bytes = Q4_VLOCR_HEADER_BYTES;
    hdr.flags        = Q4_VLOCR_FLAG_HAS_PAYLOAD_SHA256 |
                       Q4_VLOCR_FLAG_HAS_DIR_CRC32 |
                       Q4_VLOCR_FLAG_HAS_TENSOR_CRC32 |
                       Q4_VLOCR_FLAG_HAS_TOK_TABLE |
                       Q4_VLOCR_FLAG_RMSNORM_PLUS_ONE |
                       Q4_VLOCR_FLAG_GQA_GATED |
                       Q4_VLOCR_FLAG_GQA_QK_NORM |
                       Q4_VLOCR_FLAG_VIT_PATCH_SUMMED |
                       (tied_embed ? Q4_VLOCR_FLAG_TIED_EMBED : 0u);
    hdr.tensor_align = Q4_VLOCR_TENSOR_ALIGN;
    hdr.page_align   = Q4_VLOCR_PAGE_ALIGN;
    hdr.model_family = (llm_layers == 26u) ? Q4_VLOCR_FAMILY_NUQTA_ARABIC : Q4_VLOCR_FAMILY_OVISOCR3;

    hdr.vit_depth              = VD;
    hdr.vit_hidden_size        = VH;
    hdr.vit_num_heads          = VNH;
    hdr.vit_head_dim           = VHD;
    hdr.vit_intermediate_size  = VFFN;
    hdr.vit_in_channels        = 3u;
    hdr.vit_patch_size         = VP;
    hdr.vit_temporal_patch     = 2u;
    hdr.vit_spatial_merge      = 2u;
    hdr.vit_pos_grid_size      = VG;
    hdr.vit_num_pos_embed      = VG * VG;
    hdr.vit_out_hidden_size    = H;
    hdr.vit_norm_eps           = 1e-6f;
    hdr.vit_rope_theta         = 10000.0f;
    hdr.vit_image_mean[0] = hdr.vit_image_mean[1] = hdr.vit_image_mean[2] = 0.5f;
    hdr.vit_image_std[0]  = hdr.vit_image_std[1]  = hdr.vit_image_std[2]  = 0.5f;
    hdr.img_min_pixels         = 64u;
    hdr.img_max_pixels         = 4096u;
    hdr.vit_merger_hidden_size = VMH;

    hdr.llm_num_layers        = llm_layers;
    hdr.llm_hidden_size       = H;
    hdr.llm_intermediate_size = I;
    hdr.vocab_size            = V;
    hdr.pruned_vocab_size     = V;
    hdr.max_context_len       = 256u;
    hdr.gqa_q_heads           = NQ;
    hdr.gqa_kv_heads          = NKV;
    hdr.gqa_head_dim          = HD;
    hdr.rope_rot_dim          = 8u;
    hdr.llm_rope_theta        = 10000000.0f;
    hdr.llm_rms_norm_eps      = 1e-6f;
    hdr.mrope_section[0]      = 2u;
    hdr.mrope_section[1]      = 1u;
    hdr.mrope_section[2]      = 1u;
    hdr.mrope_interleaved     = 1u;
    hdr.gdn_k_heads           = HK;
    hdr.gdn_v_heads           = HV;
    hdr.gdn_k_dim             = DK;
    hdr.gdn_v_dim             = DV;
    hdr.gdn_conv_kernel       = CK;
    hdr.full_attn_interval    = 4u;
    hdr.gqa_layer_mask        = gqa_mask;

    hdr.bos_token_id          = 58;
    hdr.eos_token_id          = 59;
    hdr.pad_token_id          = 59;
    hdr.vision_start_token_id = 60;
    hdr.vision_end_token_id   = 61;
    hdr.image_pad_token_id    = 62;
    hdr.video_pad_token_id    = 63;
    hdr.im_start_token_id     = 58;

    hdr.vit_tensor_count = nv;
    hdr.llm_tensor_count = nl;
    snprintf(hdr.arch_name, sizeof(hdr.arch_name), "%s",
             (llm_layers == 26u) ? "nuqta-arabic-0.8b-mini" : "ovisocr3-0.8b-mini");
    snprintf(hdr.license_spdx, sizeof(hdr.license_spdx), "Apache-2.0");
    snprintf(hdr.quant_profile, sizeof(hdr.quant_profile), "vit-q8_0-llm-w4_g64");

    q4_vlocr_tensor_desc_t *vdescs = (q4_vlocr_tensor_desc_t *)calloc(nv, sizeof(*vdescs));
    q4_vlocr_tensor_desc_t *ldescs = (q4_vlocr_tensor_desc_t *)calloc(nl, sizeof(*ldescs));
    if (!vdescs || !ldescs) { free(vdescs); free(ldescs); free(tok_tbl.data); goto fail; }

    sb_append(&fbuf, &hdr, sizeof(hdr));
    hdr.vit_dir_off   = fbuf.len;
    hdr.vit_dir_bytes = (uint64_t)nv * sizeof(q4_vlocr_tensor_desc_t);
    sb_append(&fbuf, vdescs, (size_t)hdr.vit_dir_bytes);
    sb_pad_to(&fbuf, Q4_VLOCR_TENSOR_ALIGN);
    hdr.llm_dir_off   = fbuf.len;
    hdr.llm_dir_bytes = (uint64_t)nl * sizeof(q4_vlocr_tensor_desc_t);
    sb_append(&fbuf, ldescs, (size_t)hdr.llm_dir_bytes);
    sb_pad_to(&fbuf, Q4_VLOCR_TENSOR_ALIGN);
    hdr.tok_table_off   = fbuf.len;
    hdr.tok_table_bytes = tok_tbl.len;
    sb_append(&fbuf, tok_tbl.data, tok_tbl.len);
    sb_pad_to(&fbuf, Q4_VLOCR_PAGE_ALIGN);
    hdr.vit_data_off = fbuf.len;

    for (uint32_t i = 0u; i < nv; i++) {
        sb_pad_to(&fbuf, Q4_VLOCR_TENSOR_ALIGN);
        vdescs[i].role_id     = vit[i].role_id;
        vdescs[i].layer_id    = vit[i].layer_id;
        vdescs[i].qtype       = vit[i].qtype;
        vdescs[i].flags       = Q4_VLOCR_TFLAG_HAS_CRC32;
        vdescs[i].rows        = vit[i].rows;
        vdescs[i].cols        = vit[i].cols;
        vdescs[i].file_offset = fbuf.len;
        vdescs[i].byte_size   = vit[i].bytes;
        vdescs[i].crc32       = q4_vlocr_crc32(vit[i].payload, vit[i].bytes);
        sb_append(&fbuf, vit[i].payload, vit[i].bytes);
    }
    sb_pad_to(&fbuf, Q4_VLOCR_PAGE_ALIGN);
    hdr.vit_data_bytes = fbuf.len - hdr.vit_data_off;
    hdr.llm_data_off   = fbuf.len;

    for (uint32_t i = 0u; i < nl; i++) {
        sb_pad_to(&fbuf, Q4_VLOCR_TENSOR_ALIGN);
        ldescs[i].role_id     = llm[i].role_id;
        ldescs[i].layer_id    = llm[i].layer_id;
        ldescs[i].qtype       = llm[i].qtype;
        ldescs[i].flags       = Q4_VLOCR_TFLAG_HAS_CRC32;
        ldescs[i].rows        = llm[i].rows;
        ldescs[i].cols        = llm[i].cols;
        ldescs[i].file_offset = fbuf.len;
        ldescs[i].byte_size   = llm[i].bytes;
        ldescs[i].crc32       = q4_vlocr_crc32(llm[i].payload, llm[i].bytes);
        sb_append(&fbuf, llm[i].payload, llm[i].bytes);
    }
    hdr.llm_data_bytes   = fbuf.len - hdr.llm_data_off;
    hdr.total_file_bytes = fbuf.len;

    memcpy(fbuf.data + hdr.vit_dir_off, vdescs, (size_t)hdr.vit_dir_bytes);
    memcpy(fbuf.data + hdr.llm_dir_off, ldescs, (size_t)hdr.llm_dir_bytes);
    hdr.dir_crc32      = q4_vlocr_crc32(fbuf.data + hdr.vit_dir_off, (size_t)(hdr.vit_data_off - hdr.vit_dir_off));
    hdr.vit_data_crc32 = q4_vlocr_crc32(fbuf.data + hdr.vit_data_off, (size_t)hdr.vit_data_bytes);
    q4_ocr_sha256(fbuf.data + hdr.vit_data_off, (size_t)(hdr.total_file_bytes - hdr.vit_data_off), hdr.payload_sha256);
    hdr.header_crc32 = q4_vlocr_crc32(&hdr, offsetof(q4_vlocr_header_t, header_crc32));
    memcpy(fbuf.data, &hdr, sizeof(hdr));

    FILE *fp = fopen(path, "wb");
    int wrc = -1;
    if (fp) {
        if (fwrite(fbuf.data, 1u, fbuf.len, fp) == fbuf.len) wrc = 0;
        if (fclose(fp) != 0) wrc = -1;
    }

    free(vdescs);
    free(ldescs);
    free(tok_tbl.data);
    free(fbuf.data);
    for (uint32_t i = 0u; i < nv; i++) free(vit[i].payload);
    for (uint32_t i = 0u; i < nl; i++) free(llm[i].payload);
    free(vit);
    free(llm);
    return wrc;

fail:
    for (uint32_t i = 0u; i < nv; i++) free(vit[i].payload);
    for (uint32_t i = 0u; i < nl; i++) free(llm[i].payload);
    free(vit);
    free(llm);
    return -1;
}

static inline int write_synthetic_q4vo(const char *path,
                                       uint32_t llm_layers,
                                       uint64_t gqa_mask,
                                       uint32_t head_qtype,
                                       bool tied_embed,
                                       uint32_t seed) {
    return write_synthetic_q4vo_ex(path, llm_layers, gqa_mask, head_qtype, tied_embed, false, seed);
}

/* Zero-dep RFC 2083 RGBA PNG encoder using stored RFC 1950/1951 blocks (for E2E CLI/JNI tests) */
static inline void q4tb_wr_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24u);
    p[1] = (uint8_t)(v >> 16u);
    p[2] = (uint8_t)(v >> 8u);
    p[3] = (uint8_t)(v);
}

static inline bool q4tb_png_append_chunk(syn_buf_t *out, const char type[4],
                                         const uint8_t *data, size_t len) {
    uint8_t hdr[8];
    q4tb_wr_be32(hdr, (uint32_t)len);
    memcpy(hdr + 4u, type, 4u);
    if (!sb_append(out, hdr, 8u)) return false;
    if (len > 0u && !sb_append(out, data, len)) return false;
    /* CRC32 over type + data */
    uint8_t *tmp = (uint8_t *)malloc(4u + len);
    if (!tmp) return false;
    memcpy(tmp, type, 4u);
    if (len > 0u) memcpy(tmp + 4u, data, len);
    const uint32_t crc = q4_vlocr_crc32(tmp, 4u + len);
    free(tmp);
    uint8_t cbuf[4];
    q4tb_wr_be32(cbuf, crc);
    return sb_append(out, cbuf, 4u);
}

static inline int q4tb_encode_rgba_png(const uint8_t *rgba, uint32_t w, uint32_t h,
                                       uint8_t **out_png, size_t *out_len) {
    if (!rgba || w == 0u || h == 0u || !out_png || !out_len) return -1;
    *out_png = NULL;
    *out_len = 0u;

    const size_t row_bytes = 1u + (size_t)w * 4u;
    const size_t raw_len   = row_bytes * (size_t)h;
    uint8_t *raw = (uint8_t *)malloc(raw_len);
    if (!raw) return -1;
    for (uint32_t y = 0u; y < h; y++) {
        raw[(size_t)y * row_bytes] = 0u; /* Filter type 0 (None) */
        memcpy(raw + (size_t)y * row_bytes + 1u,
               rgba + (size_t)y * (size_t)w * 4u,
               (size_t)w * 4u);
    }

    /* Zlib stream with stored DEFLATE blocks (<= 65535 bytes each) */
    syn_buf_t zbuf = { NULL, 0u, 0u };
    const uint8_t zhdr[2] = { 0x78u, 0x01u };
    if (!sb_append(&zbuf, zhdr, 2u)) { free(raw); free(zbuf.data); return -1; }
    size_t pos = 0u;
    while (pos < raw_len) {
        size_t blk = raw_len - pos;
        if (blk > 65535u) blk = 65535u;
        const bool is_last = (pos + blk == raw_len);
        const uint16_t b16 = (uint16_t)blk;
        const uint16_t nb16 = (uint16_t)(~b16);
        uint8_t bh[5] = {
            is_last ? 0x01u : 0x00u,
            (uint8_t)(b16 & 0xFFu), (uint8_t)(b16 >> 8u),
            (uint8_t)(nb16 & 0xFFu), (uint8_t)(nb16 >> 8u)
        };
        if (!sb_append(&zbuf, bh, 5u) || !sb_append(&zbuf, raw + pos, blk)) {
            free(raw); free(zbuf.data); return -1;
        }
        pos += blk;
    }
    /* Adler-32 */
    uint32_t s1 = 1u, s2 = 0u;
    for (size_t i = 0u; i < raw_len; i++) {
        s1 = (s1 + raw[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    uint8_t adl[4];
    q4tb_wr_be32(adl, (s2 << 16u) | s1);
    if (!sb_append(&zbuf, adl, 4u)) { free(raw); free(zbuf.data); return -1; }
    free(raw);

    syn_buf_t png = { NULL, 0u, 0u };
    static const uint8_t k_sig[8] = { 0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au };
    uint8_t ihdr[13];
    q4tb_wr_be32(ihdr + 0u, w);
    q4tb_wr_be32(ihdr + 4u, h);
    ihdr[8]  = 8u; /* bit depth */
    ihdr[9]  = 6u; /* color type: RGBA */
    ihdr[10] = 0u; /* compression */
    ihdr[11] = 0u; /* filter */
    ihdr[12] = 0u; /* interlace */

    if (!sb_append(&png, k_sig, 8u) ||
        !q4tb_png_append_chunk(&png, "IHDR", ihdr, 13u) ||
        !q4tb_png_append_chunk(&png, "IDAT", zbuf.data, zbuf.len) ||
        !q4tb_png_append_chunk(&png, "IEND", NULL, 0u)) {
        free(zbuf.data);
        free(png.data);
        return -1;
    }
    free(zbuf.data);
    *out_png = png.data;
    *out_len = png.len;
    return 0;
}

static inline int q4tb_write_rgba_png(const char *path, const uint8_t *rgba, uint32_t w, uint32_t h) {
    uint8_t *png = NULL;
    size_t   len = 0u;
    if (q4tb_encode_rgba_png(rgba, w, h, &png, &len) != 0) return -1;
    FILE *fp = fopen(path, "wb");
    int rc = -1;
    if (fp) {
        if (fwrite(png, 1u, len, fp) == len) rc = 0;
        if (fclose(fp) != 0) rc = -1;
    }
    free(png);
    return rc;
}

#endif /* Q4_TEST_VLOCR_BUILDER_H */
