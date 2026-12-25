/* SPDX-License-Identifier: Apache-2.0
 *
 * test_vlocr_unit.c — Comprehensive Unit, Fuzz, E2E & PDF Bridge Suite for Q4VLOCR v1 ("Q4VO")
 *
 * Verifies:
 *   1. Q4VO v1 binary ABI (4096B header, CRC32 @ 544, 64B tensor descriptors, dtype byte math)
 *   2. Both 24L OvisOCR3 (18 GDN + 6 GQA, 0x00888888) AND 26L Nuqta-Arabic-OCR-0.8B
 *      (18 GDN + 8 GQA, 0x03111888) end-to-end C11 ViT + hybrid GDN+GQA inference!
 *   3. Exact lazy ViT mmap -> MADV_DONTNEED + munmap (vit_mapped_bytes == 0 after encode)
 *   4. Streaming valid-UTF-8 token reassembly across split multi-byte Arabic codepoints,
 *      repetition-loop guard, and caller cancellation
 *   5. Fail-closed security & 120-iteration malformed .q4vo fuzz rejection (CRC32, SHA-256,
 *      O_NOFOLLOW symlink block, truncation, overflow, overlapping spans)
 *   6. Native [0, 1000) grounding bbox JSON / inline / Markdown / HTML RTL Arabic table /
 *      LaTeX parser -> Searchable PDF 1.4 export (q4_ocr_pdf.c bridge)
 *   7. Optional CLI mode `--eval-q4vo <path>` for live Python-packed -> C11 round-trip verification.
 */

#define _POSIX_C_SOURCE 200809L
#include "q4_vlocr.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                             \
    if (cond) {                                                           \
        g_pass++;                                                         \
    } else {                                                              \
        g_fail++;                                                         \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);  \
    }                                                                     \
} while (0)

/* =========================================================================
 * Synthetic .q4vo Writer Helper (Matches pack_q4vlocr.py Bit-For-Bit)
 * ========================================================================= */

typedef struct syn_buf {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} syn_buf_t;

static bool sb_grow(syn_buf_t *b, size_t need) {
    if (need <= b->cap) return true;
    size_t nc = b->cap ? b->cap : 4096u;
    while (nc < need) nc *= 2u;
    uint8_t *nd = (uint8_t *)realloc(b->data, nc);
    if (!nd) return false;
    b->data = nd;
    b->cap  = nc;
    return true;
}

static bool sb_append(syn_buf_t *b, const void *src, size_t n) {
    if (!sb_grow(b, b->len + n)) return false;
    if (n > 0u) memcpy(b->data + b->len, src, n);
    b->len += n;
    return true;
}

static bool sb_pad_to(syn_buf_t *b, size_t align) {
    const size_t aligned = (b->len + align - 1u) & ~(align - 1u);
    if (aligned == b->len) return true;
    if (!sb_grow(b, aligned)) return false;
    memset(b->data + b->len, 0, aligned - b->len);
    b->len = aligned;
    return true;
}

static uint16_t f32_to_f16_ref(float f) {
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

static uint32_t lcg_next(uint32_t *st) {
    *st = (*st) * 1664525u + 1013904223u;
    return *st;
}

static float lcg_f32(uint32_t *st, float amp) {
    const float u = (float)(lcg_next(st) & 0xFFFFu) / 32768.0f - 1.0f;
    return u * amp;
}

static uint8_t *make_tensor_payload(uint32_t qtype, uint32_t rows, uint32_t cols,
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

static int write_synthetic_q4vo(const char *path,
                                uint32_t llm_layers,
                                uint64_t gqa_mask,
                                uint32_t head_qtype,
                                bool tied_embed,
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

#define ADD_T(arr, cnt, role, lid, qt, r, c, amp, ones) do { \
    arr[cnt].role_id  = (role); \
    arr[cnt].layer_id = (lid);  \
    arr[cnt].qtype    = (qt);   \
    arr[cnt].rows     = (r);    \
    arr[cnt].cols     = (c);    \
    arr[cnt].payload  = make_tensor_payload((qt), (r), (c), (amp), (ones), &rng, &arr[cnt].bytes); \
    if (!arr[cnt].payload) goto fail; \
    (cnt)++; \
} while (0)

    /* ViT tensors (Q8_0 matrices, F16 pos_embed, F32 norms/biases) */
    ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_PATCH_W, -1, Q4_VLOCR_QT_F32, VH, PK, 0.05f, false);
    ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_PATCH_B, -1, Q4_VLOCR_QT_F32, VH, 1u, 0.01f, false);
    ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_POS_W,   -1, Q4_VLOCR_QT_F16, VG * VG, VH, 0.02f, false);
    for (uint32_t l = 0u; l < VD; l++) {
        const int32_t lid = (int32_t)l;
        ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_NORM1_W, lid, Q4_VLOCR_QT_F32,  VH, 1u, 1.0f, true);
        ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_NORM1_B, lid, Q4_VLOCR_QT_F32,  VH, 1u, 0.0f, false);
        ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_QKV_W,   lid, Q4_VLOCR_QT_Q8_0, 3u * VH, VH, 0.05f, false);
        ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_QKV_B,   lid, Q4_VLOCR_QT_F32,  3u * VH, 1u, 0.01f, false);
        ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_PROJ_W,  lid, Q4_VLOCR_QT_Q8_0, VH, VH, 0.05f, false);
        ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_PROJ_B,  lid, Q4_VLOCR_QT_F32,  VH, 1u, 0.01f, false);
        ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_NORM2_W, lid, Q4_VLOCR_QT_F32,  VH, 1u, 1.0f, true);
        ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_NORM2_B, lid, Q4_VLOCR_QT_F32,  VH, 1u, 0.0f, false);
        ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_FC1_W,   lid, Q4_VLOCR_QT_Q8_0, VFFN, VH, 0.05f, false);
        ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_FC1_B,   lid, Q4_VLOCR_QT_F32,  VFFN, 1u, 0.01f, false);
        ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_FC2_W,   lid, Q4_VLOCR_QT_Q8_0, VH, VFFN, 0.05f, false);
        ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_FC2_B,   lid, Q4_VLOCR_QT_F32,  VH, 1u, 0.01f, false);
    }
    ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_NORM_W, -1, Q4_VLOCR_QT_F32,  VH, 1u, 1.0f, true);
    ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_NORM_B, -1, Q4_VLOCR_QT_F32,  VH, 1u, 0.0f, false);
    ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_FC1_W,  -1, Q4_VLOCR_QT_Q8_0, VMH, VMI, 0.05f, false);
    ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_FC1_B,  -1, Q4_VLOCR_QT_F32,  VMH, 1u, 0.01f, false);
    ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_FC2_W,  -1, Q4_VLOCR_QT_Q8_0, H, VMH, 0.05f, false);
    ADD_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_FC2_B,  -1, Q4_VLOCR_QT_F32,  H, 1u, 0.01f, false);

    /* LLM tensors (W4_G64 body, Q8_ROW alpha/beta, head_qtype embed/head) */
    ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_TOKEN_EMBD,  -1, head_qtype,      V, H, 0.10f, false);
    ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_OUTPUT_NORM, -1, Q4_VLOCR_QT_F32, H, 1u, 0.02f, false);
    if (!tied_embed) {
        ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_LM_HEAD, -1, head_qtype,      V, H, 0.10f, false);
    }
    for (uint32_t l = 0u; l < llm_layers; l++) {
        const int32_t lid = (int32_t)l;
        const bool is_gqa = (((gqa_mask >> l) & 1ULL) != 0ULL);
        ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_ATTN_NORM, lid, Q4_VLOCR_QT_F32,    H, 1u, 0.02f, false);
        ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_FFN_NORM,  lid, Q4_VLOCR_QT_F32,    H, 1u, 0.02f, false);
        ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_FFN_GATE,  lid, Q4_VLOCR_QT_W4_G64, I, H, 0.05f, false);
        ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_FFN_UP,    lid, Q4_VLOCR_QT_W4_G64, I, H, 0.05f, false);
        ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_FFN_DOWN,  lid, Q4_VLOCR_QT_W4_G64, H, I, 0.05f, false);
        if (!is_gqa) {
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_QKV,     lid, Q4_VLOCR_QT_W4_G64, C_ssm, H, 0.05f, false);
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_GATE,    lid, Q4_VLOCR_QT_W4_G64, V_dim, H, 0.05f, false);
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_BETA,    lid, Q4_VLOCR_QT_Q8_ROW, HV, H, 0.05f, false);
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_ALPHA,   lid, Q4_VLOCR_QT_Q8_ROW, HV, H, 0.05f, false);
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_CONV1D,  lid, Q4_VLOCR_QT_F32,    C_ssm, CK, 0.08f, false);
            /* ssm_a <= 0 */
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_SSM_A,   lid, Q4_VLOCR_QT_F32,    HV, 1u, 0.1f, false);
            {
                float *sa = (float *)llm[nl - 1u].payload;
                for (uint32_t i = 0u; i < HV; i++) sa[i] = -0.35f - 0.05f * (float)i;
            }
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_DT_BIAS, lid, Q4_VLOCR_QT_F32,    HV, 1u, 0.1f, false);
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_NORM,    lid, Q4_VLOCR_QT_F32,    DV, 1u, 1.0f, true);
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GDN_OUT,     lid, Q4_VLOCR_QT_W4_G64, H, V_dim, 0.05f, false);
        } else {
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_Q,      lid, Q4_VLOCR_QT_W4_G64, NQ * HD * 2u, H, 0.05f, false);
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_K,      lid, Q4_VLOCR_QT_W4_G64, NKV * HD, H, 0.05f, false);
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_V,      lid, Q4_VLOCR_QT_W4_G64, NKV * HD, H, 0.05f, false);
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_O,      lid, Q4_VLOCR_QT_W4_G64, H, NQ * HD, 0.05f, false);
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_Q_NORM, lid, Q4_VLOCR_QT_F32,    HD, 1u, 0.02f, false);
            ADD_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_K_NORM, lid, Q4_VLOCR_QT_F32,    HD, 1u, 0.02f, false);
        }
    }
#undef ADD_T

    /* Build compact UTF-8 token table ("Q4VT") including Arabic + Tashkeel + split multi-byte token test */
    syn_buf_t tok_tbl = { NULL, 0u, 0u };
    {
        const uint32_t magic_t = Q4_VLOCR_TOK_MAGIC;
        const uint32_t tcnt    = V;
        sb_append(&tok_tbl, &magic_t, 4u);
        sb_append(&tok_tbl, &tcnt, 4u);
        syn_buf_t blob = { NULL, 0u, 0u };
        uint32_t *offs = (uint32_t *)calloc(V + 1u, sizeof(uint32_t));
        if (!offs) { free(tok_tbl.data); goto fail; }
        for (uint32_t i = 0u; i < V; i++) {
            offs[i] = (uint32_t)blob.len;
            const char *s = NULL;
            char tmp[32];
            if (i == 0u)      s = "\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 "; /* بِسْمِ  */
            else if (i == 1u) s = "\xD8\xA7\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90"; /* اللَّهِ */
            else if (i == 2u) { /* First byte of 2-byte Arabic Ba (0xD8) to exercise split UTF-8 streaming! */
                const uint8_t b = 0xD8u;
                sb_append(&blob, &b, 1u);
                continue;
            } else if (i == 3u) { /* Second byte of Arabic Ba (0xA8) */
                const uint8_t b = 0xA8u;
                sb_append(&blob, &b, 1u);
                continue;
            } else {
                snprintf(tmp, sizeof(tmp), "t%u ", (unsigned int)i);
                s = tmp;
            }
            sb_append(&blob, s, strlen(s));
        }
        offs[V] = (uint32_t)blob.len;
        sb_append(&tok_tbl, offs, (size_t)(V + 1u) * 4u);
        sb_append(&tok_tbl, blob.data, blob.len);
        free(offs);
        free(blob.data);
    }

    /* Assemble full file buffer */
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

    /* Reserve header + metadata layout */
    sb_append(&fbuf, &hdr, sizeof(hdr));
    hdr.vit_dir_off   = fbuf.len;
    hdr.vit_dir_bytes = (uint64_t)nv * sizeof(q4_vlocr_tensor_desc_t);
    q4_vlocr_tensor_desc_t *vdescs = (q4_vlocr_tensor_desc_t *)calloc(nv, sizeof(*vdescs));
    q4_vlocr_tensor_desc_t *ldescs = (q4_vlocr_tensor_desc_t *)calloc(nl, sizeof(*ldescs));
    if (!vdescs || !ldescs) { free(vdescs); free(ldescs); free(tok_tbl.data); free(fbuf.data); goto fail; }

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

    /* Copy finalized descriptors into fbuf and compute dir_crc32 + payload_sha256 + header_crc32 */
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

/* =========================================================================
 * Test 1: ABI, Layer Mask (OvisOCR3 24L & Nuqta 26L), Smart Resize & Rep Guard
 * ========================================================================= */

static void test_abi_and_masks(void) {
    printf("[vlocr-test] 1. ABI, gqa_layer_mask (24L OvisOCR3 + 26L Nuqta), Smart Resize & Rep Guard...\n");
    CHECK(sizeof(q4_vlocr_header_t) == 4096u, "header size == 4096");
    CHECK(offsetof(q4_vlocr_header_t, header_crc32) == 544u, "header_crc32 offset == 544");
    CHECK(sizeof(q4_vlocr_tensor_desc_t) == 64u, "tensor desc size == 64");
    CHECK(q4_vlocr_crc32("123456789", 9u) == 0xCBF43926u, "IEEE CRC32 standard vector");

    /* Exact byte sizing */
    CHECK(q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, 8u, 64u) == 2048ULL, "F32 bytes");
    CHECK(q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F16, 8u, 64u) == 1024ULL, "F16 bytes");
    CHECK(q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_Q8_0, 4u, 48u) == 4ULL * 2ULL * 34ULL, "Q8_0 odd-tail bytes");
    CHECK(q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_Q8_ROW, 8u, 64u) == 544ULL, "Q8_ROW bytes");
    CHECK(q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_W4_G64, 8u, 128u) == 8ULL * 2ULL * 34ULL, "W4_G64 bytes");
    CHECK(q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_W4_G64, 8u, 48u) == 0ULL, "W4_G64 rejects cols%64!=0");

    /* Verify OvisOCR3 24L = 18 GDN + 6 GQA */
    q4_vlocr_header_t ho;
    memset(&ho, 0, sizeof(ho));
    ho.llm_num_layers = 24u;
    ho.gqa_layer_mask = Q4_VLOCR_OVISOCR3_GQA_MASK;
    uint32_t ogdn = 0u, ogqa = 0u;
    for (uint32_t l = 0u; l < 24u; l++) {
        if (q4_vlocr_layer_is_gqa(&ho, l)) ogqa++; else ogdn++;
    }
    CHECK(ogdn == 18u && ogqa == 6u, "OvisOCR3 24L mask = 18 GDN + 6 GQA");

    /* Verify Nuqta-Arabic-OCR-0.8B 26L = 18 GDN + 8 GQA (exact {3,7,11,12,16,20,24,25}) */
    q4_vlocr_header_t hn;
    memset(&hn, 0, sizeof(hn));
    hn.llm_num_layers = 26u;
    hn.gqa_layer_mask = Q4_VLOCR_NUQTA_08B_GQA_MASK;
    uint32_t ngdn = 0u, ngqa = 0u;
    for (uint32_t l = 0u; l < 26u; l++) {
        if (q4_vlocr_layer_is_gqa(&hn, l)) ngqa++; else ngdn++;
    }
    CHECK(ngdn == 18u && ngqa == 8u &&
          q4_vlocr_layer_is_gqa(&hn, 12u) && q4_vlocr_layer_is_gqa(&hn, 25u) &&
          !q4_vlocr_layer_is_gqa(&hn, 13u),
          "Nuqta-0.8B 26L mask = 18 GDN + 8 GQA incl. L12 & L25");

    /* Smart resize aspect preservation */
    uint32_t rw = 0u, rh = 0u;
    CHECK(q4_vlocr_smart_resize(2480u, 3508u, 32u, 65536u, 1048576u, &rw, &rh) == Q4_VLOCR_OK &&
          (rw % 32u) == 0u && (rh % 32u) == 0u &&
          (uint64_t)rw * (uint64_t)rh <= 1048576ULL && rh > rw,
          "A4 300DPI smart_resize preserves portrait ratio <= 1M px");

    /* Repetition-loop guard */
    const int32_t rep1[6] = { 10, 20, 7, 7, 7, 7 };
    const int32_t rep3[14] = { 1, 2, 5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7 };
    const int32_t clean[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    CHECK(q4_vlocr_detect_repetition_loop(rep1, 6u, 32u, 4u), "rep guard catches period-1 x4");
    CHECK(q4_vlocr_detect_repetition_loop(rep3, 14u, 32u, 4u), "rep guard catches period-3 x4");
    CHECK(!q4_vlocr_detect_repetition_loop(clean, 10u, 32u, 4u), "rep guard allows non-repeating text");
}

/* =========================================================================
 * Test 2: Full E2E C11 Inference (24L OvisOCR3 + 26L Nuqta) & Lazy ViT Unmap
 * ========================================================================= */

typedef struct stream_acc {
    uint32_t calls;
    size_t   bytes;
    bool     all_valid_utf8;
    uint32_t cancel_after;
    char     buf[4096];
} stream_acc_t;

static bool is_valid_utf8_buf(const uint8_t *s, size_t n) {
    size_t i = 0u;
    while (i < n) {
        if (s[i] < 0x80u) { i += 1u; }
        else if ((s[i] & 0xE0u) == 0xC0u && i + 2u <= n && (s[i + 1u] & 0xC0u) == 0x80u) { i += 2u; }
        else if ((s[i] & 0xF0u) == 0xE0u && i + 3u <= n &&
                 (s[i + 1u] & 0xC0u) == 0x80u && (s[i + 2u] & 0xC0u) == 0x80u) { i += 3u; }
        else if ((s[i] & 0xF8u) == 0xF0u && i + 4u <= n &&
                 (s[i + 1u] & 0xC0u) == 0x80u && (s[i + 2u] & 0xC0u) == 0x80u &&
                 (s[i + 3u] & 0xC0u) == 0x80u) { i += 4u; }
        else return false;
    }
    return true;
}

static int test_stream_cb(int32_t tok_id, const char *piece, size_t len, void *user) {
    (void)tok_id;
    stream_acc_t *acc = (stream_acc_t *)user;
    acc->calls++;
    if (len > 0u && acc->bytes + len < sizeof(acc->buf)) {
        memcpy(acc->buf + acc->bytes, piece, len);
        acc->buf[acc->bytes + len] = '\0';
    }
    acc->bytes += len;
    if (len > 0u && !is_valid_utf8_buf((const uint8_t *)piece, len)) {
        acc->all_valid_utf8 = false;
    }
    if (acc->cancel_after > 0u && acc->calls >= acc->cancel_after) return 1;
    return 0;
}

static void test_e2e_ovis_and_nuqta(void) {
    printf("[vlocr-test] 2. E2E 24L OvisOCR3 + 26L Nuqta Inference, Lazy ViT Unmap & Streaming...\n");
    const uint32_t img_w = 16u, img_h = 16u;
    uint8_t rgba[16u * 16u * 4u];
    for (uint32_t y = 0u; y < img_h; y++) {
        for (uint32_t x = 0u; x < img_w; x++) {
            const size_t idx = ((size_t)y * img_w + x) * 4u;
            rgba[idx + 0u] = (uint8_t)((x * 16u + y * 5u) & 255u);
            rgba[idx + 1u] = (uint8_t)((y * 16u + 30u) & 255u);
            rgba[idx + 2u] = (uint8_t)(((x ^ y) * 19u) & 255u);
            rgba[idx + 3u] = 255u;
        }
    }

    const struct {
        const char *tag;
        uint32_t    layers;
        uint64_t    mask;
        uint32_t    exp_gdn;
        uint32_t    exp_gqa;
        uint32_t    head_qt;
        bool        tied;
    } cases[2] = {
        { "ovisocr3_24L", 24u, Q4_VLOCR_OVISOCR3_GQA_MASK,  18u, 6u, Q4_VLOCR_QT_W4_G64, true  },
        { "nuqta_26L",    26u, Q4_VLOCR_NUQTA_08B_GQA_MASK, 18u, 8u, Q4_VLOCR_QT_Q8_ROW, false },
    };

    for (int ci = 0; ci < 2; ci++) {
        char tmp_path[128];
        snprintf(tmp_path, sizeof(tmp_path), "/tmp/test_vlocr_%s_%ld.q4vo",
                 cases[ci].tag, (long)getpid());
        CHECK(write_synthetic_q4vo(tmp_path, cases[ci].layers, cases[ci].mask,
                                   cases[ci].head_qt, cases[ci].tied, 1000u + (uint32_t)ci) == 0,
              "write synthetic .q4vo");

        q4_vlocr_opts_t opts;
        q4_vlocr_opts_default(&opts);
        opts.num_threads         = 2u;
        opts.max_context_len     = 128u;
        opts.override_min_pixels = true;
        opts.img_min_pixels      = 64u;
        opts.img_max_pixels      = 1024u;
        opts.verify_sha256       = true;

        q4_vlocr_engine_t *eng = NULL;
        CHECK(q4_vlocr_open(tmp_path, &opts, &eng) == Q4_VLOCR_OK && eng != NULL,
              "q4_vlocr_open succeeds");
        if (!eng) { (void)remove(tmp_path); continue; }

        q4_vlocr_stats_t st;
        q4_vlocr_get_stats(eng, &st);
        CHECK(st.sha256_verified, "SHA-256 verified on open");
        CHECK(st.vit_mapped_bytes == 0ULL, "0 B ViT RAM mapped at rest");
        CHECK(st.gdn_layers == cases[ci].exp_gdn && st.gqa_layers == cases[ci].exp_gqa,
              "exact GDN/GQA layer split from gqa_layer_mask");

        /* Explicit ViT encode + verify immediate munmap */
        q4_vlocr_vit_emb_t emb;
        CHECK(q4_vlocr_encode_rgba(eng, rgba, img_w, img_h, &emb) == Q4_VLOCR_OK,
              "q4_vlocr_encode_rgba succeeds");
        CHECK(emb.n_tokens == 4u && emb.grid_x == 2u && emb.grid_y == 2u && emb.out_dim == 64u,
              "16x16 P=4 merge=2 -> 2x2 = 4 merged ViT tokens x 64D");
        bool all_finite = true;
        double norm2 = 0.0;
        for (uint32_t i = 0u; i < emb.n_tokens * emb.out_dim; i++) {
            if (!isfinite(emb.data[i])) all_finite = false;
            norm2 += (double)emb.data[i] * (double)emb.data[i];
        }
        CHECK(all_finite && norm2 > 1e-6, "ViT embeddings finite & non-zero");
        q4_vlocr_get_stats(eng, &st);
        CHECK(st.vit_mapped_bytes == 0ULL && st.vit_unmap_count == 1u,
              "ViT unmapped immediately after encode (0 B resident!)");
        q4_vlocr_vit_emb_free(&emb);

        /* Full end-to-end recognize with streaming callback & determinism check */
        const int32_t prefix[2] = { 58, 0 };
        const int32_t suffix[2] = { 1, 58 };
        q4_vlocr_gen_opts_t go;
        q4_vlocr_gen_opts_default(&go);
        go.max_new_tokens = 12u;

        stream_acc_t acc1 = { 0u, 0u, true, 0u, {0} };
        q4_vlocr_result_t res1;
        CHECK(q4_vlocr_recognize_rgba(eng, rgba, img_w, img_h, prefix, 2u, suffix, 2u,
                                      &go, test_stream_cb, &acc1, &res1) == Q4_VLOCR_OK,
              "recognize_rgba pass 1");
        CHECK(res1.stats.vit_mapped_bytes == 0ULL && res1.stats.vit_unmap_count == 2u,
              "0 B ViT RAM resident after recognize_rgba");
        CHECK(acc1.all_valid_utf8 && res1.text != NULL, "streaming callback emitted valid UTF-8");
        CHECK(res1.n_tokens > 0u && res1.n_tokens <= 12u, "generated tokens within bound");

        /* Deterministic repeatability across state reset */
        q4_vlocr_result_t res2;
        CHECK(q4_vlocr_recognize_rgba(eng, rgba, img_w, img_h, prefix, 2u, suffix, 2u,
                                      &go, NULL, NULL, &res2) == Q4_VLOCR_OK,
              "recognize_rgba pass 2");
        CHECK(res1.n_tokens == res2.n_tokens &&
              memcmp(res1.token_ids, res2.token_ids, (size_t)res1.n_tokens * sizeof(int32_t)) == 0,
              "deterministic greedy output across reset");

        /* Streaming caller cancel test */
        stream_acc_t acc_c = { 0u, 0u, true, 2u, {0} };
        q4_vlocr_result_t res_c;
        CHECK(q4_vlocr_recognize_rgba(eng, rgba, img_w, img_h, prefix, 2u, suffix, 2u,
                                      &go, test_stream_cb, &acc_c, &res_c) == Q4_VLOCR_OK,
              "recognize_rgba cancel run");
        CHECK(res_c.stopped_by_cancel || res_c.n_tokens <= 2u, "caller cancel stops decode cleanly");

        q4_vlocr_result_free(&res1);
        q4_vlocr_result_free(&res2);
        q4_vlocr_result_free(&res_c);
        q4_vlocr_close(eng);
        (void)remove(tmp_path);
    }
}

/* =========================================================================
 * Test 3: Malformed .q4vo Security & 120-Iter Fuzz Rejection
 * ========================================================================= */

static void test_malformed_and_fuzz(void) {
    printf("[vlocr-test] 3. Malformed .q4vo Security (CRC32, SHA-256, O_NOFOLLOW) & 120-Iter Fuzz...\n");
    char good_path[128], bad_path[128], sym_path[128];
    snprintf(good_path, sizeof(good_path), "/tmp/test_vlocr_good_%ld.q4vo", (long)getpid());
    snprintf(bad_path,  sizeof(bad_path),  "/tmp/test_vlocr_bad_%ld.q4vo",  (long)getpid());
    snprintf(sym_path,  sizeof(sym_path),  "/tmp/test_vlocr_sym_%ld.q4vo",  (long)getpid());

    CHECK(write_synthetic_q4vo(good_path, 4u, 0x08ULL, Q4_VLOCR_QT_W4_G64, true, 4242u) == 0,
          "create golden .q4vo for fuzz");

    FILE *fp = fopen(good_path, "rb");
    CHECK(fp != NULL, "read golden .q4vo");
    if (!fp) return;
    fseek(fp, 0, SEEK_END);
    const long fsz_l = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    const size_t fsz = (fsz_l > 0) ? (size_t)fsz_l : 0u;
    uint8_t *orig = (uint8_t *)malloc(fsz);
    CHECK(orig != NULL && fread(orig, 1u, fsz, fp) == fsz, "buffer golden .q4vo");
    fclose(fp);
    if (!orig) { (void)remove(good_path); return; }

    /* O_NOFOLLOW symlink rejection */
    (void)remove(sym_path);
    if (symlink(good_path, sym_path) == 0) {
        q4_vlocr_engine_t *eng = NULL;
        CHECK(q4_vlocr_open(sym_path, NULL, &eng) != Q4_VLOCR_OK && eng == NULL,
              "O_NOFOLLOW rejects symlink .q4vo");
        (void)remove(sym_path);
    }

    /* Targeted corruptions: truncated, bad magic, header pad, dir CRC, ViT payload, LLM payload */
    q4_vlocr_header_t hdr;
    memcpy(&hdr, orig, sizeof(hdr));
    const size_t flip_pos[6] = {
        0u,                                   /* magic */
        600u,                                 /* reserved header pad */
        (size_t)hdr.vit_dir_off + 16u,        /* dir CRC32 */
        (size_t)hdr.vit_data_off + 4u,        /* ViT payload SHA-256 */
        (size_t)hdr.llm_data_off + 4u,        /* LLM payload SHA-256 */
        fsz - 1u                              /* final byte SHA-256 */
    };
    uint8_t *mut = (uint8_t *)malloc(fsz);
    CHECK(mut != NULL, "alloc mut buffer");
    if (mut) {
        for (int k = 0; k < 6; k++) {
            memcpy(mut, orig, fsz);
            mut[flip_pos[k]] ^= 0x01u;
            FILE *bf = fopen(bad_path, "wb");
            if (bf) { (void)fwrite(mut, 1u, fsz, bf); fclose(bf); }
            q4_vlocr_engine_t *eng = NULL;
            CHECK(q4_vlocr_open(bad_path, NULL, &eng) != Q4_VLOCR_OK && eng == NULL,
                  "targeted 1-bit tamper rejected fail-closed");
        }
        /* Truncation cases */
        const size_t truncs[4] = { 0u, 64u, 4095u, 4096u };
        for (int k = 0; k < 4; k++) {
            FILE *bf = fopen(bad_path, "wb");
            if (bf) { if (truncs[k] > 0u) (void)fwrite(orig, 1u, truncs[k], bf); fclose(bf); }
            q4_vlocr_engine_t *eng = NULL;
            CHECK(q4_vlocr_open(bad_path, NULL, &eng) != Q4_VLOCR_OK && eng == NULL,
                  "truncated .q4vo rejected fail-closed");
        }

        /* 120 deterministic PRNG fuzz mutations:
         *   - 60 raw byte flips across entire container -> MUST be 60/60 rejected by CRC32/SHA-256!
         *   - 60 header-geometry/offset mutations (re-signed CRC32 to stress deep bounds parser)
         *     -> MUST never crash, leak, or trigger ASan/UBSan! */
        uint32_t rng = 0xDEADBEEFu;
        int raw_rejected = 0;
        int deep_safe = 0;
        for (int it = 0; it < 120; it++) {
            memcpy(mut, orig, fsz);
            if (it < 60) {
                const size_t nflips = 1u + (lcg_next(&rng) % 6u);
                for (size_t f = 0u; f < nflips; f++) {
                    const size_t p = lcg_next(&rng) % fsz;
                    mut[p] ^= (uint8_t)(1u + (lcg_next(&rng) % 255u));
                }
            } else {
                /* Mutate structural header fields [0..384) and re-sign header_crc32 */
                const size_t p = lcg_next(&rng) % 384u;
                mut[p] ^= (uint8_t)(1u + (lcg_next(&rng) % 255u));
                const uint32_t crc = q4_vlocr_crc32(mut, offsetof(q4_vlocr_header_t, header_crc32));
                memcpy(mut + offsetof(q4_vlocr_header_t, header_crc32), &crc, 4u);
            }
            FILE *bf = fopen(bad_path, "wb");
            if (bf) { (void)fwrite(mut, 1u, fsz, bf); fclose(bf); }
            q4_vlocr_engine_t *eng = NULL;
            const int orc = q4_vlocr_open(bad_path, NULL, &eng);
            if (it < 60) {
                if (orc != Q4_VLOCR_OK && eng == NULL) raw_rejected++;
                else if (eng) q4_vlocr_close(eng);
            } else {
                if (eng) q4_vlocr_close(eng);
                deep_safe++;
            }
        }
        CHECK(raw_rejected == 60, "60/60 raw malformed .q4vo mutations rejected fail-closed");
        CHECK(deep_safe == 60, "60/60 re-signed header structural fuzz iterations handled with 0 crash/leak");

        /* Regression 1 (P0): Header u32 overflow in gdn_k_heads * gdn_k_dim MUST fail closed */
        {
            q4_vlocr_header_t bh;
            memcpy(&bh, orig, sizeof(bh));
            bh.gdn_k_heads = 0x40000000u;
            bh.gdn_k_dim   = 2u;
            bh.gdn_v_heads = 1u;
            bh.gdn_v_dim   = 1u;
            bh.header_crc32 = q4_vlocr_crc32(&bh, offsetof(q4_vlocr_header_t, header_crc32));
            CHECK(q4_vlocr_validate_header(&bh, (uint64_t)fsz) == Q4_VLOCR_ERR_FORMAT,
                  "P0 regression: header GDN u32 overflow rejected fail-closed");
        }

        /* Regression 3 (P1): opts.verify_tensor_crc32 rejects corrupted tensor CRC32 even if verify_sha256=false */
        {
            q4_vlocr_opts_t vopts;
            q4_vlocr_opts_default(&vopts);
            vopts.verify_sha256       = false;
            vopts.verify_tensor_crc32 = true;
            q4_vlocr_engine_t *eng = NULL;
            CHECK(q4_vlocr_open(good_path, &vopts, &eng) == Q4_VLOCR_OK && eng != NULL,
                  "valid .q4vo passes opts.verify_tensor_crc32=true");
            if (eng) q4_vlocr_close(eng);

            /* Corrupt 1st ViT descriptor crc32 & re-sign dir_crc32 + header_crc32 */
            memcpy(mut, orig, fsz);
            q4_vlocr_header_t mh;
            memcpy(&mh, mut, sizeof(mh));
            q4_vlocr_tensor_desc_t td0;
            memcpy(&td0, mut + mh.vit_dir_off, sizeof(td0));
            td0.crc32 ^= 0x12345678u;
            memcpy(mut + mh.vit_dir_off, &td0, sizeof(td0));
            mh.dir_crc32 = q4_vlocr_crc32(mut + mh.vit_dir_off, (size_t)(mh.vit_data_off - mh.vit_dir_off));
            mh.header_crc32 = q4_vlocr_crc32(&mh, offsetof(q4_vlocr_header_t, header_crc32));
            memcpy(mut, &mh, sizeof(mh));
            FILE *bf = fopen(bad_path, "wb");
            if (bf) { (void)fwrite(mut, 1u, fsz, bf); fclose(bf); }
            eng = NULL;
            CHECK(q4_vlocr_open(bad_path, &vopts, &eng) == Q4_VLOCR_ERR_INTEGRITY && eng == NULL,
                  "P1 regression: corrupted ViT tensor CRC32 rejected when verify_tensor_crc32=true");

            /* Corrupt 1st LLM descriptor crc32 & re-sign dir_crc32 + header_crc32 */
            memcpy(mut, orig, fsz);
            memcpy(&mh, mut, sizeof(mh));
            memcpy(&td0, mut + mh.llm_dir_off, sizeof(td0));
            td0.crc32 ^= 0x87654321u;
            memcpy(mut + mh.llm_dir_off, &td0, sizeof(td0));
            mh.dir_crc32 = q4_vlocr_crc32(mut + mh.vit_dir_off, (size_t)(mh.vit_data_off - mh.vit_dir_off));
            mh.header_crc32 = q4_vlocr_crc32(&mh, offsetof(q4_vlocr_header_t, header_crc32));
            memcpy(mut, &mh, sizeof(mh));
            bf = fopen(bad_path, "wb");
            if (bf) { (void)fwrite(mut, 1u, fsz, bf); fclose(bf); }
            eng = NULL;
            CHECK(q4_vlocr_open(bad_path, &vopts, &eng) == Q4_VLOCR_ERR_INTEGRITY && eng == NULL,
                  "P1 regression: corrupted LLM tensor CRC32 rejected when verify_tensor_crc32=true");
        }

        /* Regression 4 (P1): 1D ViT bias with non-F32/F16 qtype (Q8_ROW, non-overlapping, valid SHA-256!) rejected fail-closed */
        {
            memcpy(mut, orig, fsz);
            q4_vlocr_header_t mh;
            memcpy(&mh, mut, sizeof(mh));
            uint64_t vit_max_end = mh.vit_data_off;
            for (uint32_t i = 0u; i < mh.vit_tensor_count; i++) {
                q4_vlocr_tensor_desc_t td;
                memcpy(&td, mut + mh.vit_dir_off + (size_t)i * sizeof(td), sizeof(td));
                if (td.file_offset + td.byte_size > vit_max_end) {
                    vit_max_end = td.file_offset + td.byte_size;
                }
            }
            const uint64_t slack_off = (vit_max_end + 63ULL) & ~63ULL;
            bool patched = false;
            for (uint32_t i = 0u; i < mh.vit_tensor_count; i++) {
                q4_vlocr_tensor_desc_t td;
                const size_t off = (size_t)mh.vit_dir_off + (size_t)i * sizeof(td);
                memcpy(&td, mut + off, sizeof(td));
                if (td.role_id == Q4_VLOCR_ROLE_VIT_PATCH_B) {
                    const uint64_t q8r_sz = q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_Q8_ROW, td.rows, td.cols);
                    if (slack_off + q8r_sz <= mh.vit_data_off + mh.vit_data_bytes) {
                        td.qtype       = Q4_VLOCR_QT_Q8_ROW;
                        td.file_offset = slack_off;
                        td.byte_size   = q8r_sz;
                        td.crc32       = q4_vlocr_crc32(mut + slack_off, (size_t)q8r_sz);
                        memcpy(mut + off, &td, sizeof(td));
                        patched = true;
                    }
                    break;
                }
            }
            mh.dir_crc32 = q4_vlocr_crc32(mut + mh.vit_dir_off, (size_t)(mh.vit_data_off - mh.vit_dir_off));
            q4_ocr_sha256(mut + mh.vit_data_off, (size_t)(mh.total_file_bytes - mh.vit_data_off), mh.payload_sha256);
            mh.header_crc32 = q4_vlocr_crc32(&mh, offsetof(q4_vlocr_header_t, header_crc32));
            memcpy(mut, &mh, sizeof(mh));
            FILE *bf = fopen(bad_path, "wb");
            if (bf) { (void)fwrite(mut, 1u, fsz, bf); fclose(bf); }
            q4_vlocr_engine_t *eng = NULL;
            CHECK(patched && q4_vlocr_open(bad_path, NULL, &eng) == Q4_VLOCR_ERR_FORMAT && eng == NULL,
                  "P1 regression: signed non-overlapping 1D ViT bias with Q8_ROW qtype rejected fail-closed");
        }

        /* Regression 2 (P0): prefill_multimodal NULL deref + u32 total_tok / grid_y*grid_x wrap guards */
        {
            q4_vlocr_opts_t opts;
            q4_vlocr_opts_default(&opts);
            opts.max_context_len = 64u;
            q4_vlocr_engine_t *eng = NULL;
            CHECK(q4_vlocr_open(good_path, &opts, &eng) == Q4_VLOCR_OK && eng != NULL,
                  "open good .q4vo for prefill_multimodal adversarial guards");
            if (eng) {
                q4_vlocr_header_t gh;
                q4_vlocr_get_header(eng, &gh);
                float dummy_vec[64];
                memset(dummy_vec, 0, sizeof(dummy_vec));
                q4_vlocr_vit_emb_t emb;
                memset(&emb, 0, sizeof(emb));
                emb.data     = dummy_vec;
                emb.n_tokens = 1u;
                emb.grid_t   = 1u;
                emb.grid_y   = 1u;
                emb.grid_x   = 1u;
                emb.out_dim  = gh.llm_hidden_size;

                const int32_t pref[1] = { 1 };
                CHECK(q4_vlocr_prefill_multimodal(eng, NULL, 1u, &emb, NULL, 0u, NULL) == Q4_VLOCR_ERR_ARG,
                      "P0 regression: NULL prefix_tokens with n_prefix=1 rejected");
                CHECK(q4_vlocr_prefill_multimodal(eng, pref, 1u, &emb, NULL, 1u, NULL) == Q4_VLOCR_ERR_ARG,
                      "P0 regression: NULL suffix_tokens with n_suffix=1 rejected");
                CHECK(q4_vlocr_prefill_multimodal(eng, pref, 0xFFFFFFFDu, &emb, NULL, 0u, NULL) == Q4_VLOCR_ERR_CTX,
                      "P0 regression: n_prefix u32 wrap rejected with ERR_CTX");
                emb.grid_y = 0x10001u;
                emb.grid_x = 0xFFFF0001u;
                emb.n_tokens = 1u;
                CHECK(q4_vlocr_prefill_multimodal(eng, NULL, 0u, &emb, NULL, 0u, NULL) == Q4_VLOCR_ERR_ARG,
                      "P0 regression: grid_y * grid_x u32 wrap rejected with ERR_ARG");

                uint8_t tiny_rgba[16u * 16u * 4u];
                memset(tiny_rgba, 200, sizeof(tiny_rgba));
                q4_vlocr_result_t rtmp;
                CHECK(q4_vlocr_recognize_rgba(eng, tiny_rgba, 16u, 16u, NULL, 1u, NULL, 0u,
                                              NULL, NULL, NULL, &rtmp) == Q4_VLOCR_ERR_ARG,
                      "P0 regression: recognize_rgba rejects NULL prefix with n_prefix=1");
                CHECK(q4_vlocr_recognize_tiled_rgba(eng, tiny_rgba, 16u, 16u, NULL, NULL, 0u,
                                                    NULL, 1u, NULL, NULL, NULL, &rtmp) == Q4_VLOCR_ERR_ARG,
                      "P0 regression: recognize_tiled_rgba rejects NULL suffix with n_suffix=1");

                /* Regression 6a (P2): custom stop_token_ids[] terminates generation cleanly */
                q4_vlocr_gen_opts_t go;
                q4_vlocr_gen_opts_default(&go);
                go.max_new_tokens = 4u;
                q4_vlocr_result_t r1;
                if (q4_vlocr_recognize_rgba(eng, tiny_rgba, 16u, 16u, pref, 1u, NULL, 0u,
                                            &go, NULL, NULL, &r1) == Q4_VLOCR_OK && r1.n_tokens > 0u) {
                    const int32_t first_tok = r1.token_ids[0];
                    go.n_stop_tokens     = 1u;
                    go.stop_token_ids[0] = first_tok;
                    q4_vlocr_result_t r2;
                    CHECK(q4_vlocr_recognize_rgba(eng, tiny_rgba, 16u, 16u, pref, 1u, NULL, 0u,
                                                  &go, NULL, NULL, &r2) == Q4_VLOCR_OK &&
                          r2.n_tokens == 0u && r2.stopped_by_eos,
                          "P2 regression: custom stop_token_ids[] stops immediately with stopped_by_eos=true");
                    q4_vlocr_result_free(&r2);
                }
                q4_vlocr_result_free(&r1);
                q4_vlocr_close(eng);
            }
        }
        free(mut);
    }
    free(orig);
    (void)remove(good_path);
    (void)remove(bad_path);
}

/* =========================================================================
 * Test 4: [0, 1000) Grounding BBox + RTL Arabic Markdown/HTML Table -> PDF 1.4
 * ========================================================================= */

static bool find_bytes(const uint8_t *hay, size_t hay_len, const char *needle) {
    const size_t nlen = strlen(needle);
    if (nlen == 0u) return true;
    if (!hay || hay_len < nlen) return false;
    for (size_t i = 0u; i + nlen <= hay_len; i++) {
        if (memcmp(hay + i, needle, nlen) == 0) return true;
    }
    return false;
}

static void test_bbox_table_pdf_bridge(void) {
    printf("[vlocr-test] 4. [0,1000) Grounding BBox + Arabic Tashkeel + HTML/MD Table -> Searchable PDF 1.4...\n");

    /* 4a. OvisOCR3 JSON structured output (Arabic + Tashkeel + HTML table + LaTeX + \uXXXX) */
    const char *ovis_json =
        "```json\n"
        "[\n"
        "  {\"bbox\": [100, 40, 900, 110], \"type\": \"title\", \"text\": \"\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 \xD8\xA7\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 \xD8\xA7\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x92\xD9\x85\xD9\x8E\xD9\xB0\xD9\x86\xD9\x90 \xD8\xA7\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x90\xD9\x8A\xD9\x85\xD9\x90\"},\n"
        "  {\"bbox_2d\": [50, 150, 950, 450], \"category\": \"table\", \"content\": \"<table><tr><th>\xD8\xA7\xD9\x84\xD8\xA8\xD9\x8A\xD8\xA7\xD9\x86</th><th>\xD8\xA7\xD9\x84\xD9\x82\xD9\x8A\xD9\x85\xD8\xA9 &amp; \xD8\xA7\xD9\x84\xD8\xB9\xD8\xAF\xD8\xAF</th></tr><tr><td>\xD9\x83\xD8\xAA\xD8\xA7\xD8\xA8</td><td>&#x0661;&#x0660;&#x0660;</td></tr></table>\"},\n"
        "  {\"box\": [920, 600, 80, 500], \"label\": \"formula\", \"markdown\": \"$$E = mc^2$$ \\u0627\\u0644\\u0639\\u0631\\u0628\\u064A\\u0629\"}\n"
        "]\n"
        "```\n";

    q4_vlocr_doc_t doc;
    CHECK(q4_vlocr_parse_grounded_output(ovis_json, 1000u, 2000u, &doc) == Q4_OCR_OK,
          "parse OvisOCR3 JSON grounded output");
    CHECK(doc.n_blocks == 3u, "parsed 3 grounded blocks");
    if (doc.n_blocks == 3u) {
        CHECK(doc.blocks[0].type == Q4_VLOCR_BLK_HEADING &&
              fabsf(doc.blocks[0].box_px.x0 - 100.0f) < 1e-3f &&
              fabsf(doc.blocks[0].box_px.y1 - 220.0f) < 1e-3f,
              "block 0 heading bbox scaled to 1000x2000 px");
        CHECK(doc.blocks[1].type == Q4_VLOCR_BLK_TABLE &&
              strstr(doc.blocks[1].plain_text, "\t") != NULL &&
              strstr(doc.blocks[1].plain_text, "&") != NULL &&
              strstr(doc.blocks[1].plain_text, "<table") == NULL,
              "block 1 HTML table stripped & entities decoded");
        CHECK(doc.blocks[2].type == Q4_VLOCR_BLK_FORMULA &&
              fabsf(doc.blocks[2].box_px.x0 - 80.0f) < 1e-3f &&
              fabsf(doc.blocks[2].box_px.y0 - 1000.0f) < 1e-3f &&
              strstr(doc.blocks[2].plain_text, "\xD8\xA7\xD9\x84\xD8\xB9\xD8\xB1\xD8\xA8\xD9\x8A\xD8\xA9") != NULL,
              "block 2 reversed bbox normalized & JSON \\uXXXX Arabic decoded");
    }

    /* Convert doc -> page_result & verify expanded table rows */
    q4_ocr_page_result_t page;
    CHECK(q4_vlocr_doc_to_page_result(&doc, &page) == Q4_OCR_OK, "doc -> page_result");
    CHECK(page.n_lines == 4u && page.text != NULL, "3 blocks (2-row table) -> 4 searchable lines");
    q4_ocr_page_result_free(&page);
    q4_vlocr_doc_free(&doc);

    /* 4b. Inline [x1, y1, x2, y2] grounded lines */
    const char *inline_txt = "[100, 100, 900, 200] \xD8\xA7\xD9\x84\xD8\xB3\xD9\x84\xD8\xA7\xD9\x85 \xD8\xB9\xD9\x84\xD9\x8A\xD9\x83\xD9\x85\n[[100, 250, 900, 350]] Hello 2026\n";
    CHECK(q4_vlocr_parse_grounded_output(inline_txt, 800u, 1000u, &doc) == Q4_OCR_OK && doc.n_blocks == 2u,
          "inline [x1,y1,x2,y2] & [[x1,y1,x2,y2]] grounded lines parsed");
    q4_vlocr_doc_free(&doc);

    /* 4c. Ungrounded Markdown pipe table + heading fallback (per-line block types!) */
    const char *md_tbl = "# \xD8\xAA\xD9\x82\xD8\xB1\xD9\x8A\xD8\xB1\n| **\xD8\xA7\xD9\x84\xD8\xB5\xD9\x86\xD9\x81** | \xD8\xA7\xD9\x84\xD8\xB3\xD8\xB9\xD8\xB1 |\n|---|---|\n| \xD9\x82\xD9\x84\xD9\x85 | 15 |\n";
    CHECK(q4_vlocr_parse_grounded_output(md_tbl, 600u, 800u, &doc) == Q4_OCR_OK && doc.n_blocks == 3u &&
          doc.blocks[0].type == Q4_VLOCR_BLK_HEADING &&
          doc.blocks[1].type == Q4_VLOCR_BLK_TABLE &&
          doc.blocks[2].type == Q4_VLOCR_BLK_TABLE,
          "Markdown heading + pipe table parsed with accurate per-line block types");
    q4_vlocr_doc_free(&doc);

    /* 4c-reg5a (P1): Pass-3 HTML table MUST NOT double-decode cell contents or drop tabs */
    {
        const char *html_edge =
            "<table><tr><td># Title</td><td>2**3**4</td></tr>"
            "<tr><td>&lt;td&gt;X&lt;/td&gt;</td><td>---</td></tr></table>";
        CHECK(q4_vlocr_parse_grounded_output(html_edge, 800u, 1000u, &doc) == Q4_OCR_OK &&
              doc.n_blocks == 2u &&
              strcmp(doc.blocks[0].plain_text, "# Title\t2**3**4") == 0 &&
              strcmp(doc.blocks[1].plain_text, "<td>X</td>\t---") == 0,
              "P1 regression: HTML table cell contents decoded ONCE with exact tabs preserved");
        q4_vlocr_doc_free(&doc);
    }

    /* 4c-reg5b (P1): Malformed bbox in JSON recovers cleanly and preserves subsequent valid blocks */
    {
        const char *rec_json =
            "[{\"bbox\":[10,20,\"bad\",40],\"text\":\"skip\"},"
            "{\"bbox\":[50,60,300,120],\"text\":\"kept\"}]";
        CHECK(q4_vlocr_parse_grounded_output(rec_json, 800u, 1000u, &doc) == Q4_OCR_OK &&
              doc.n_blocks == 1u &&
              strcmp(doc.blocks[0].plain_text, "kept") == 0,
              "P1 regression: malformed JSON bbox recovers cleanly to parse next valid block");
        q4_vlocr_doc_free(&doc);
    }

    /* 4c-adv. Malformed / truncated JSON & huge float overflow never hang or crash */
    const char *bad_jsons[] = {
        "{\"k\":\"unterminated",
        "[{\"bbox\":[1e50,0,10,10],\"text\":\"hi\"}]",
        "[{\"a\": \"unterm",
        "[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[",
        "{\"blocks\":[{\"bbox\":[0,0,100,100],\"bad\":123,\"text\":\"ok\"}]}"
    };
    for (size_t i = 0u; i < sizeof(bad_jsons) / sizeof(bad_jsons[0]); i++) {
        q4_vlocr_doc_t bdoc;
        CHECK(q4_vlocr_parse_grounded_output(bad_jsons[i], 400u, 400u, &bdoc) == Q4_OCR_OK,
              "malformed/edge JSON terminates safely");
        q4_vlocr_doc_free(&bdoc);
    }

    /* 4d. Direct Searchable PDF 1.4 export with raw RGB scan + Arabic Tashkeel verification */
    const int pw = 120, ph = 160;
    uint8_t *rgb = (uint8_t *)malloc((size_t)pw * (size_t)ph * 3u);
    CHECK(rgb != NULL, "alloc synthetic RGB page");
    if (rgb) {
        memset(rgb, 245, (size_t)pw * (size_t)ph * 3u);
        char pdf_path[128];
        snprintf(pdf_path, sizeof(pdf_path), "/tmp/test_vlocr_bridge_%ld.pdf", (long)getpid());
        CHECK(q4_vlocr_export_searchable_pdf(ovis_json, rgb, (size_t)pw * (size_t)ph * 3u,
                                             pw, ph, pdf_path) == Q4_OCR_OK,
              "q4_vlocr_export_searchable_pdf succeeds");
        FILE *pf = fopen(pdf_path, "rb");
        CHECK(pf != NULL, "open generated PDF 1.4");
        if (pf) {
            fseek(pf, 0, SEEK_END);
            const long plen = ftell(pf);
            fseek(pf, 0, SEEK_SET);
            uint8_t *pbuf = (uint8_t *)malloc((size_t)plen);
            if (pbuf && fread(pbuf, 1u, (size_t)plen, pf) == (size_t)plen) {
                CHECK(plen > 500 && memcmp(pbuf, "%PDF-1.4\n", 9u) == 0, "valid %PDF-1.4 header");
                CHECK(find_bytes(pbuf, (size_t)plen, "/Identity-H") &&
                      find_bytes(pbuf, (size_t)plen, "/ToUnicode") &&
                      find_bytes(pbuf, (size_t)plen, "/ActualText <FEFF") &&
                      find_bytes(pbuf, (size_t)plen, "06280650") && /* Ba + Kasra UTF-16BE! */
                      find_bytes(pbuf, (size_t)plen, "xref\n0 9\n") &&
                      find_bytes(pbuf, (size_t)plen, "%%EOF"),
                      "PDF 1.4 contains Identity-H, ToUnicode, ActualText Arabic+Tashkeel & xref");
            }
            free(pbuf);
            fclose(pf);
        }
        (void)remove(pdf_path);
        free(rgb);
    }
}

/* =========================================================================
 * Test 5: Uthmani Quranic UTF-8 + Harakat + Dagger Alif + Alif Wasla + Waqf
 *         + End-of-Ayah Round-Trip & High-Res 15-Line Mushaf Strip-Tiling
 * ========================================================================= */

static void test_uthmani_quran_and_mushaf_tiling(void) {
    printf("[vlocr-test] 5. Uthmani Quranic UTF-8 (U+0670/0671/06D6..06ED/06DD) & 15-Line Mushaf Tiling...\n");

    /* Authentic Hafs Uthmani Surah Al-Fatiha + Ayat Al-Kursi excerpt containing:
     *   - Stacked Harakat (Fatha U+064E, Kasra U+0650, Damma U+064F, Shadda U+0651,
     *     Sukun U+0652, Tanween U+064B..064D)
     *   - Dagger Alif (U+0670 = D9 B0), Alif Wasla (U+0671 = D9 B1)
     *   - Waqf pause marks: Sila (U+06D6 = DB 96), Qila (U+06D7 = DB 97), Jim (U+06DA = DB 9A)
     *   - End-of-Ayah (U+06DD = DB 9D) + Arabic-Indic digits */
    const char *uthmani_ayah =
        "\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 "
        "\xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 "
        "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x92\xD9\x85\xD9\x8E\xD9\xB0\xD9\x86\xD9\x90 "
        "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x90\xD9\x8A\xD9\x85\xD9\x90 "
        "\xDB\x9D\xD9\xA1 "
        "\xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x8F \xD9\x84\xD9\x8E\xD8\xA7\xD9\x93 "
        "\xD8\xA5\xD9\x90\xD9\x84\xD9\x8E\xD9\xB0\xD9\x87\xD9\x8E \xD8\xA5\xD9\x90\xD9\x84\xD9\x91\xD9\x8E\xD8\xA7 "
        "\xD9\x87\xD9\x8F\xD9\x88\xD9\x8E \xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x8A\xD9\x91\xD9\x8F "
        "\xD9\xB1\xD9\x84\xD9\x92\xD9\x82\xD9\x8E\xD9\x8A\xD9\x91\xD9\x8F\xD9\x88\xD9\x85\xD9\x8F\xDB\x9A "
        "\xD9\x88\xD9\x8E\xD8\xB3\xD9\x90\xD8\xB9\xD9\x8E \xD9\x83\xD9\x8F\xD8\xB1\xD9\x92\xD8\xB3\xD9\x90\xD9\x8A\xD9\x91\xD9\x8F\xD9\x87\xD9\x8F\xDB\x96 "
        "\xD8\xB9\xD9\x8E\xD9\x84\xD9\x8E\xD9\x8A\xD9\x92\xD9\x87\xD9\x90\xD9\x85\xD9\x92\xDB\x97 "
        "\xDB\x9D\xD9\xA2";

    q4_vlocr_uthmani_counts_t uc;
    q4_vlocr_count_uthmani_marks(uthmani_ayah, &uc);
    CHECK(uc.base_arabic >= 40u, "Uthmani counter detects Arabic base letters");
    CHECK(uc.tashkeel >= 40u,    "Uthmani counter detects stacked Harakat/Shadda/Sukun/Maddah");
    CHECK(uc.dagger_alif == 2u,  "Uthmani counter detects U+0670 Dagger Alif (2x)");
    CHECK(uc.alif_wasla == 6u,   "Uthmani counter detects U+0671 Alif Wasla (6x)");
    CHECK(uc.waqf_marks == 3u,   "Uthmani counter detects U+06D6/U+06D7/U+06DA Waqf marks (3x)");
    CHECK(uc.end_of_ayah == 2u,  "Uthmani counter detects U+06DD End-of-Ayah (2x)");

    /* 5a. Grounded [0,1000) JSON -> Parse -> PDF 1.4 must preserve 100% of Uthmani codepoints verbatim! */
    char ujson[2048];
    snprintf(ujson, sizeof(ujson),
             "[{\"bbox\":[60,80,940,220],\"type\":\"text\",\"text\":\"%s\"}]",
             uthmani_ayah);
    q4_vlocr_doc_t udoc;
    CHECK(q4_vlocr_parse_grounded_output(ujson, 1200u, 2400u, &udoc) == Q4_OCR_OK && udoc.n_blocks == 1u,
          "parse Uthmani Quran grounded JSON");
    if (udoc.n_blocks == 1u) {
        CHECK(strcmp(udoc.blocks[0].plain_text, uthmani_ayah) == 0,
              "100% verbatim byte-for-byte Uthmani UTF-8 preservation (0 marks stripped!)");
        q4_vlocr_uthmani_counts_t uc2;
        q4_vlocr_count_uthmani_marks(udoc.blocks[0].plain_text, &uc2);
        CHECK(uc2.dagger_alif == uc.dagger_alif &&
              uc2.alif_wasla  == uc.alif_wasla &&
              uc2.tashkeel    == uc.tashkeel &&
              uc2.waqf_marks  == uc.waqf_marks &&
              uc2.end_of_ayah == uc.end_of_ayah,
              "all Uthmani marks preserved identically after parsing");
    }
    q4_vlocr_doc_free(&udoc);

    /* Export Uthmani Quran page to Searchable PDF 1.4 and verify UTF-16BE codepoints */
    {
        const int pw = 120, ph = 200;
        uint8_t *rgb = (uint8_t *)malloc((size_t)pw * (size_t)ph * 3u);
        CHECK(rgb != NULL, "alloc Quran PDF RGB page");
        if (rgb) {
            memset(rgb, 250, (size_t)pw * (size_t)ph * 3u);
            char qpdf[128];
            snprintf(qpdf, sizeof(qpdf), "/tmp/test_vlocr_uthmani_%ld.pdf", (long)getpid());
            CHECK(q4_vlocr_export_searchable_pdf(ujson, rgb, (size_t)pw * (size_t)ph * 3u,
                                                 pw, ph, qpdf) == Q4_OCR_OK,
                  "export Uthmani Quran Searchable PDF 1.4");
            FILE *pf = fopen(qpdf, "rb");
            if (pf) {
                fseek(pf, 0, SEEK_END);
                const long plen = ftell(pf);
                fseek(pf, 0, SEEK_SET);
                uint8_t *pbuf = (uint8_t *)malloc((size_t)plen);
                if (pbuf && fread(pbuf, 1u, (size_t)plen, pf) == (size_t)plen) {
                    /* Verify U+0670 (0670), U+0671 (0671), U+06D6 (06D6), U+06D7 (06D7),
                     * U+06DA (06DA), U+06DD (06DD), Shadda+Fatha (0651064E), and zero-width /W [0] */
                    CHECK(find_bytes(pbuf, (size_t)plen, "0670") &&
                          find_bytes(pbuf, (size_t)plen, "0671") &&
                          find_bytes(pbuf, (size_t)plen, "06D6") &&
                          find_bytes(pbuf, (size_t)plen, "06D7") &&
                          find_bytes(pbuf, (size_t)plen, "06DA") &&
                          find_bytes(pbuf, (size_t)plen, "06DD") &&
                          find_bytes(pbuf, (size_t)plen, "0651064E") &&
                          find_bytes(pbuf, (size_t)plen, " [0] "),
                          "Quran Searchable PDF preserves 0670/0671/06D6/06D7/06DA/06DD + zero-width /W");
                }
                free(pbuf);
                fclose(pf);
            }
            (void)remove(qpdf);
            free(rgb);
        }
    }

    /* 5b. High-Res 15-Line Mushaf Vertical Strip-Tiling (ink-valley snapping = 0 sliced lines!) */
    {
        const uint32_t mw = 1200u, mh = 2400u;
        uint8_t *mushaf = (uint8_t *)malloc((size_t)mw * (size_t)mh * 4u);
        CHECK(mushaf != NULL, "alloc synthetic 15-line 1200x2400 Mushaf page");
        if (mushaf) {
            memset(mushaf, 255, (size_t)mw * (size_t)mh * 4u);
            /* Draw 15 dense dark Arabic text bands (height 90 px each, 65 px whitespace valleys) */
            for (uint32_t line = 0u; line < 15u; line++) {
                const uint32_t y_start = 60u + line * 155u;
                for (uint32_t y = y_start; y < y_start + 90u && y < mh; y++) {
                    uint8_t *row = mushaf + (size_t)y * mw * 4u;
                    for (uint32_t x = 100u; x < mw - 100u; x++) {
                        row[x * 4u + 0u] = 20u;
                        row[x * 4u + 1u] = 20u;
                        row[x * 4u + 2u] = 20u;
                    }
                }
            }
            q4_vlocr_strip_t strips[16];
            uint32_t n_strips = 0u;
            CHECK(q4_vlocr_plan_vertical_strips(mushaf, mw, mh, 1048576u, NULL,
                                                strips, 16u, &n_strips) == Q4_VLOCR_OK,
                  "plan_vertical_strips succeeds on 15-line 1200x2400 Mushaf");
            CHECK(n_strips >= 2u && n_strips <= 8u, "1200x2400 page automatically splits into >= 2 strips");
            bool clean_valleys = (strips[0].y0 == 0u && strips[n_strips - 1u].y1 == mh);
            for (uint32_t s = 0u; s + 1u < n_strips; s++) {
                if (strips[s].valley_ink != 0u) clean_valleys = false;
                if (strips[s].y1 < strips[s + 1u].y0) clean_valleys = false; /* continuous/overlapping */
            }
            CHECK(clean_valleys, "every Mushaf strip cut lands in 0-ink whitespace valley (0 sliced diacritics!)");
            free(mushaf);
        }
    }

    /* 5c. Live end-to-end q4_vlocr_recognize_tiled_rgba() on tall multi-strip page */
    {
        char tpath[128];
        snprintf(tpath, sizeof(tpath), "/tmp/test_vlocr_tiled_%ld.q4vo", (long)getpid());
        CHECK(write_synthetic_q4vo(tpath, 26u, Q4_VLOCR_NUQTA_08B_GQA_MASK,
                                   Q4_VLOCR_QT_W4_G64, true, 9001u) == 0,
              "write 26L Nuqta .q4vo for tiled Mushaf test");
        q4_vlocr_opts_t opts;
        q4_vlocr_opts_default(&opts);
        opts.num_threads         = 2u;
        opts.max_context_len     = 128u;
        opts.override_min_pixels = true;
        opts.img_min_pixels      = 64u;
        opts.img_max_pixels      = 512u;

        q4_vlocr_engine_t *eng = NULL;
        CHECK(q4_vlocr_open(tpath, &opts, &eng) == Q4_VLOCR_OK && eng != NULL,
              "open 26L Nuqta for tiled recognize");
        if (eng) {
            const uint32_t tw = 16u, th = 48u;
            uint8_t *tall_rgba = (uint8_t *)malloc((size_t)tw * (size_t)th * 4u);
            if (tall_rgba) {
                memset(tall_rgba, 255, (size_t)tw * (size_t)th * 4u);
                for (uint32_t y = 4u; y < 12u; y++)
                    memset(tall_rgba + (size_t)y * tw * 4u, 25, (size_t)tw * 4u);
                for (uint32_t y = 32u; y < 40u; y++)
                    memset(tall_rgba + (size_t)y * tw * 4u, 25, (size_t)tw * 4u);

                q4_vlocr_strip_opts_t so;
                q4_vlocr_strip_opts_default(&so);
                so.max_strip_height = 24u;
                so.overlap_px       = 4u;
                so.valley_search_px = 6u;

                q4_vlocr_gen_opts_t go;
                q4_vlocr_gen_opts_default(&go);
                go.max_new_tokens = 4u;
                const int32_t pref[1] = { 58 };
                const int32_t suff[1] = { 1 };
                q4_vlocr_result_t tres;
                stream_acc_t sacc;
                memset(&sacc, 0, sizeof(sacc));
                sacc.all_valid_utf8 = true;
                CHECK(q4_vlocr_recognize_tiled_rgba(eng, tall_rgba, tw, th, &so,
                                                    pref, 1u, suff, 1u, &go,
                                                    test_stream_cb, &sacc, &tres) == Q4_VLOCR_OK,
                      "q4_vlocr_recognize_tiled_rgba succeeds across strips");
                CHECK(tres.stats.n_strips == 2u &&
                      tres.stats.vit_mapped_bytes == 0ULL &&
                      tres.stats.vit_unmap_count == 2u &&
                      sacc.all_valid_utf8 &&
                      strcmp(sacc.buf, tres.text) == 0,
                      "tiled Mushaf ran 2 strips, 0 B ViT resident, streamed text matches res.text with newline sep");
                q4_vlocr_result_free(&tres);
                free(tall_rgba);
            }
            q4_vlocr_close(eng);
        }
        (void)remove(tpath);
    }
}

/* =========================================================================
 * Optional CLI Mode: --eval-q4vo <path> (Python -> C11 Live Round-Trip!)
 * ========================================================================= */

static int run_eval_q4vo_cli(const char *q4vo_path) {
    q4_vlocr_opts_t opts;
    q4_vlocr_opts_default(&opts);
    opts.num_threads         = 2u;
    opts.max_context_len     = 128u;
    opts.override_min_pixels = true;
    opts.img_min_pixels      = 64u;
    opts.img_max_pixels      = 1024u;
    opts.verify_sha256       = true;

    q4_vlocr_engine_t *eng = NULL;
    int rc = q4_vlocr_open(q4vo_path, &opts, &eng);
    if (rc != Q4_VLOCR_OK || !eng) {
        fprintf(stderr, "q4_vlocr_open failed rc=%d on %s\n", rc, q4vo_path);
        return 1;
    }

    q4_vlocr_header_t hdr;
    q4_vlocr_get_header(eng, &hdr);
    uint8_t rgba[16u * 16u * 4u];
    for (uint32_t i = 0u; i < 16u * 16u; i++) {
        rgba[i * 4u + 0u] = (uint8_t)((i * 7u) & 255u);
        rgba[i * 4u + 1u] = (uint8_t)((i * 13u) & 255u);
        rgba[i * 4u + 2u] = (uint8_t)((i * 29u) & 255u);
        rgba[i * 4u + 3u] = 255u;
    }
    const int32_t pref[1] = { hdr.bos_token_id };
    const int32_t suff[1] = { 1 };
    q4_vlocr_gen_opts_t go;
    q4_vlocr_gen_opts_default(&go);
    go.max_new_tokens = 8u;

    q4_vlocr_result_t res;
    rc = q4_vlocr_recognize_rgba(eng, rgba, 16u, 16u, pref, 1u, suff, 1u, &go, NULL, NULL, &res);
    if (rc != Q4_VLOCR_OK) {
        fprintf(stderr, "q4_vlocr_recognize_rgba failed rc=%d\n", rc);
        q4_vlocr_close(eng);
        return 2;
    }
    printf("{\"ok\":true,\"arch\":\"%s\",\"llm_layers\":%u,\"gdn_layers\":%u,\"gqa_layers\":%u,"
           "\"gqa_layer_mask\":\"0x%08llx\",\"vit_mapped_bytes\":%llu,\"vit_unmap_count\":%u,"
           "\"sha256_verified\":%s,\"vit_tokens\":%u,\"generated_tokens\":%u}\n",
           hdr.arch_name,
           (unsigned int)hdr.llm_num_layers,
           (unsigned int)res.stats.gdn_layers,
           (unsigned int)res.stats.gqa_layers,
           (unsigned long long)hdr.gqa_layer_mask,
           (unsigned long long)res.stats.vit_mapped_bytes,
           (unsigned int)res.stats.vit_unmap_count,
           res.stats.sha256_verified ? "true" : "false",
           (unsigned int)res.stats.vit_tokens,
           (unsigned int)res.n_tokens);

    q4_vlocr_result_free(&res);
    q4_vlocr_close(eng);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--eval-q4vo") == 0) {
        return run_eval_q4vo_cli(argv[2]);
    }
    printf("=== q4-vlocr bare-metal C11 Q4VLOCR v1 (OvisOCR3 + Nuqta) unit tests ===\n");
    test_abi_and_masks();
    test_e2e_ovis_and_nuqta();
    test_malformed_and_fuzz();
    test_bbox_table_pdf_bridge();
    test_uthmani_quran_and_mushaf_tiling();
    printf("VLOCR RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
