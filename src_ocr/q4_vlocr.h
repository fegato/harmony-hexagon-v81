/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_vlocr.h — Bare-Metal C11 Q4VLOCR v1 ("Q4VO") Vision-Language OCR Engine
 *
 * Unified Qwen3.5-0.8B VLM OCR runtime replacing legacy 2-stage Waraqa CNN+DBNet+CTC:
 *   - Supports ATH-MaaS/OvisOCR3 (0.853B, Apache-2.0, 12L ViT + 24L = 18 GDN + 6 GQA,
 *     gqa_layer_mask = 0x00888888ULL, ~483 MiB packed)
 *   - Supports SalahALHaismawi/Nuqta-Arabic-OCR-0.8B (0.890B, Apache-2.0, 12L ViT +
 *     26L = 18 GDN + 8 GQA, gqa_layer_mask = 0x03111888ULL, ~502 MiB packed)
 *   - Supports lightonai/LightOnOCR-3-0.8B (0.853B, Apache-2.0, 24L) with ZERO code edits
 *   - Lazy ViT mmap -> MADV_DONTNEED + munmap immediately after image encode
 *     (0 B ViT weight RAM resident during autoregressive decode!)
 *   - Native [0, 1000) grounding bounding-box + Markdown/HTML table parser bridging
 *     directly into src_ocr/q4_ocr_pdf.c Searchable PDF 1.4 export.
 */

#ifndef Q4_VLOCR_H
#define Q4_VLOCR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_ocr.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Q4VLOCR v1 ("Q4VO") Binary Container ABI Constants
 * ========================================================================= */

#define Q4_VLOCR_MAGIC                0x4F563451u /* "Q4VO" little-endian */
#define Q4_VLOCR_TOK_MAGIC            0x54563451u /* "Q4VT" compact UTF-8 token table */
#define Q4_VLOCR_VERSION              1u
#define Q4_VLOCR_HEADER_BYTES         4096u
#define Q4_VLOCR_TENSOR_ALIGN         64u
#define Q4_VLOCR_PAGE_ALIGN           4096u
#define Q4_VLOCR_MAX_VIT_LAYERS       64u
#define Q4_VLOCR_MAX_LLM_LAYERS       64u
#define Q4_VLOCR_MAX_TENSORS          4096u

#define Q4_VLOCR_OVISOCR3_GQA_MASK    0x00888888ULL /* 24L: 18 GDN + 6 GQA */
#define Q4_VLOCR_NUQTA_08B_GQA_MASK   0x03111888ULL /* 26L: 18 GDN + 8 GQA */

#define Q4_VLOCR_Q8_0_GROUP           32u
#define Q4_VLOCR_Q8_0_BLK_BYTES       34u /* uint16 d_f16 + int8 qs[32] */
#define Q4_VLOCR_W4_G64_GROUP         64u
#define Q4_VLOCR_W4_G64_BLK_BYTES     34u /* uint16 d_f16 + uint8 qs[32] */

/* Error codes (aligned with q4_ocr.h) */
#define Q4_VLOCR_OK                   Q4_OCR_OK
#define Q4_VLOCR_ERR_ARG              Q4_OCR_ERR_ARG
#define Q4_VLOCR_ERR_IO               Q4_OCR_ERR_IO
#define Q4_VLOCR_ERR_FORMAT           Q4_OCR_ERR_FORMAT
#define Q4_VLOCR_ERR_OOM              Q4_OCR_ERR_OOM
#define Q4_VLOCR_ERR_UNSUP            Q4_OCR_ERR_UNSUP
#define Q4_VLOCR_ERR_CTX              (-6)
#define Q4_VLOCR_ERR_CANCEL           (-7)
#define Q4_VLOCR_ERR_INTEGRITY        (-8)

/* Model family IDs */
typedef enum q4_vlocr_family {
    Q4_VLOCR_FAMILY_GENERIC      = 0,
    Q4_VLOCR_FAMILY_OVISOCR3     = 1,
    Q4_VLOCR_FAMILY_NUQTA_ARABIC = 2,
    Q4_VLOCR_FAMILY_LIGHTONOCR3  = 3
} q4_vlocr_family_t;

/* Header feature flags */
#define Q4_VLOCR_FLAG_HAS_PAYLOAD_SHA256 (1u << 0)
#define Q4_VLOCR_FLAG_HAS_DIR_CRC32      (1u << 1)
#define Q4_VLOCR_FLAG_HAS_TENSOR_CRC32   (1u << 2)
#define Q4_VLOCR_FLAG_TIED_EMBED         (1u << 3)
#define Q4_VLOCR_FLAG_PRUNED_VOCAB_MAP   (1u << 4)
#define Q4_VLOCR_FLAG_HAS_TOK_TABLE      (1u << 5)
#define Q4_VLOCR_FLAG_RMSNORM_PLUS_ONE   (1u << 6)
#define Q4_VLOCR_FLAG_GQA_GATED          (1u << 7)
#define Q4_VLOCR_FLAG_GQA_QK_NORM        (1u << 8)
#define Q4_VLOCR_FLAG_GDN_GATE_SIGMOID   (1u << 9)
#define Q4_VLOCR_FLAG_GDN_PAIR_GROUPED   (1u << 10)
#define Q4_VLOCR_FLAG_VIT_POST_NORM      (1u << 11)
#define Q4_VLOCR_FLAG_VIT_PATCH_SUMMED   (1u << 12)

/* Per-tensor descriptor flags */
#define Q4_VLOCR_TFLAG_HAS_CRC32         (1u << 0)
#define Q4_VLOCR_TFLAG_Q8_TAIL_ZPAD      (1u << 1)

/* Quantization dtypes */
typedef enum q4_vlocr_qtype {
    Q4_VLOCR_QT_F32    = 0,
    Q4_VLOCR_QT_F16    = 1,
    Q4_VLOCR_QT_Q8_0   = 2,
    Q4_VLOCR_QT_Q8_ROW = 3,
    Q4_VLOCR_QT_W4_G64 = 4
} q4_vlocr_qtype_t;

/* Tensor role IDs */
typedef enum q4_vlocr_role {
    Q4_VLOCR_ROLE_NONE            = 0,

    /* ViT roles (1..35) */
    Q4_VLOCR_ROLE_VIT_PATCH_W     = 1,
    Q4_VLOCR_ROLE_VIT_PATCH_B     = 2,
    Q4_VLOCR_ROLE_VIT_POS_W       = 3,
    Q4_VLOCR_ROLE_VIT_NORM1_W     = 10,
    Q4_VLOCR_ROLE_VIT_NORM1_B     = 11,
    Q4_VLOCR_ROLE_VIT_QKV_W       = 12,
    Q4_VLOCR_ROLE_VIT_QKV_B       = 13,
    Q4_VLOCR_ROLE_VIT_PROJ_W      = 14,
    Q4_VLOCR_ROLE_VIT_PROJ_B      = 15,
    Q4_VLOCR_ROLE_VIT_NORM2_W     = 16,
    Q4_VLOCR_ROLE_VIT_NORM2_B     = 17,
    Q4_VLOCR_ROLE_VIT_FC1_W       = 18,
    Q4_VLOCR_ROLE_VIT_FC1_B       = 19,
    Q4_VLOCR_ROLE_VIT_FC2_W       = 20,
    Q4_VLOCR_ROLE_VIT_FC2_B       = 21,
    Q4_VLOCR_ROLE_VIT_M_NORM_W    = 30,
    Q4_VLOCR_ROLE_VIT_M_NORM_B    = 31,
    Q4_VLOCR_ROLE_VIT_M_FC1_W     = 32,
    Q4_VLOCR_ROLE_VIT_M_FC1_B     = 33,
    Q4_VLOCR_ROLE_VIT_M_FC2_W     = 34,
    Q4_VLOCR_ROLE_VIT_M_FC2_B     = 35,

    /* LLM roles (100..150) */
    Q4_VLOCR_ROLE_LLM_TOKEN_EMBD  = 101,
    Q4_VLOCR_ROLE_LLM_OUTPUT_NORM = 102,
    Q4_VLOCR_ROLE_LLM_LM_HEAD     = 103,
    Q4_VLOCR_ROLE_LLM_ATTN_NORM   = 110,
    Q4_VLOCR_ROLE_LLM_FFN_NORM    = 111,
    Q4_VLOCR_ROLE_LLM_FFN_GATE    = 112,
    Q4_VLOCR_ROLE_LLM_FFN_UP      = 113,
    Q4_VLOCR_ROLE_LLM_FFN_DOWN    = 114,
    Q4_VLOCR_ROLE_LLM_GDN_QKV     = 120,
    Q4_VLOCR_ROLE_LLM_GDN_GATE    = 121,
    Q4_VLOCR_ROLE_LLM_GDN_BETA    = 122,
    Q4_VLOCR_ROLE_LLM_GDN_ALPHA   = 123,
    Q4_VLOCR_ROLE_LLM_GDN_CONV1D  = 124,
    Q4_VLOCR_ROLE_LLM_GDN_SSM_A   = 125,
    Q4_VLOCR_ROLE_LLM_GDN_DT_BIAS = 126,
    Q4_VLOCR_ROLE_LLM_GDN_NORM    = 127,
    Q4_VLOCR_ROLE_LLM_GDN_OUT     = 128,
    Q4_VLOCR_ROLE_LLM_GQA_Q       = 140,
    Q4_VLOCR_ROLE_LLM_GQA_K       = 141,
    Q4_VLOCR_ROLE_LLM_GQA_V       = 142,
    Q4_VLOCR_ROLE_LLM_GQA_O       = 143,
    Q4_VLOCR_ROLE_LLM_GQA_Q_NORM  = 144,
    Q4_VLOCR_ROLE_LLM_GQA_K_NORM  = 145
} q4_vlocr_role_t;

/* Fixed 64-byte tensor descriptor */
typedef struct q4_vlocr_tensor_desc {
    uint32_t role_id;       /* @0  q4_vlocr_role_t */
    int32_t  layer_id;      /* @4  -1 global, 0..depth-1 per-layer */
    uint32_t qtype;         /* @8  q4_vlocr_qtype_t */
    uint32_t flags;         /* @12 Q4_VLOCR_TFLAG_* */
    uint32_t rows;          /* @16 outer dim */
    uint32_t cols;          /* @20 inner dim (1 for 1D) */
    uint64_t file_offset;   /* @24 absolute byte offset (% 64 == 0) */
    uint64_t byte_size;     /* @32 exact payload length */
    uint32_t crc32;         /* @40 IEEE 802.3 CRC32 */
    uint32_t dims[5];       /* @44 optional source shape metadata */
} q4_vlocr_tensor_desc_t;

/* Fixed 4096-byte Q4VLOCR v1 ("Q4VO") file header */
typedef struct q4_vlocr_header {
    /* [0..31] Identity & Flags */
    uint32_t magic;                  /* @0   "Q4VO" */
    uint32_t version;                /* @4   1 */
    uint32_t header_bytes;           /* @8   4096 */
    uint32_t flags;                  /* @12  Q4_VLOCR_FLAG_* */
    uint32_t tensor_align;           /* @16  64 */
    uint32_t page_align;             /* @20  4096 */
    uint32_t model_family;           /* @24  q4_vlocr_family_t */
    uint32_t reserved_id0;           /* @28  0 */

    /* [32..111] ViT Geometry */
    uint32_t vit_depth;              /* @32  12 */
    uint32_t vit_hidden_size;        /* @36  768 */
    uint32_t vit_num_heads;          /* @40  12 */
    uint32_t vit_head_dim;           /* @44  64 */
    uint32_t vit_intermediate_size;  /* @48  3072 */
    uint32_t vit_in_channels;        /* @52  3 */
    uint32_t vit_patch_size;         /* @56  16 */
    uint32_t vit_temporal_patch;     /* @60  2 */
    uint32_t vit_spatial_merge;      /* @64  2 */
    uint32_t vit_pos_grid_size;      /* @68  48 */
    uint32_t vit_num_pos_embed;      /* @72  2304 */
    uint32_t vit_out_hidden_size;    /* @76  1024 */
    float    vit_norm_eps;           /* @80  1e-6f */
    float    vit_rope_theta;         /* @84  10000.0f */
    float    vit_image_mean[3];      /* @88  {0.5, 0.5, 0.5} */
    float    vit_image_std[3];       /* @100 {0.5, 0.5, 0.5} */

    /* [112..127] Image Bounds & Merger */
    uint32_t img_min_pixels;         /* @112 65536 */
    uint32_t img_max_pixels;         /* @116 1048576 */
    uint32_t vit_merger_hidden_size; /* @120 3072 */
    uint32_t vit_reserved0;          /* @124 0 */

    /* [128..231] Hybrid GDN+GQA LLM Geometry */
    uint32_t llm_num_layers;         /* @128 24 (OvisOCR3) or 26 (Nuqta) */
    uint32_t llm_hidden_size;        /* @132 1024 */
    uint32_t llm_intermediate_size;  /* @136 3584 */
    uint32_t vocab_size;             /* @140 248320 */
    uint32_t pruned_vocab_size;      /* @144 <= vocab_size */
    uint32_t max_context_len;        /* @148 4096..262144 */
    uint32_t gqa_q_heads;            /* @152 8 */
    uint32_t gqa_kv_heads;           /* @156 2 */
    uint32_t gqa_head_dim;           /* @160 256 */
    uint32_t rope_rot_dim;           /* @164 64 */
    float    llm_rope_theta;         /* @168 10000000.0f */
    float    llm_rms_norm_eps;       /* @172 1e-6f */
    uint32_t mrope_section[3];       /* @176 {11, 11, 10} */
    uint32_t mrope_interleaved;      /* @188 1 */
    uint32_t gdn_k_heads;            /* @192 16 */
    uint32_t gdn_v_heads;            /* @196 16 */
    uint32_t gdn_k_dim;              /* @200 128 */
    uint32_t gdn_v_dim;              /* @204 128 */
    uint32_t gdn_conv_kernel;        /* @208 4 */
    uint32_t full_attn_interval;     /* @212 4 */
    uint64_t gqa_layer_mask;         /* @216 bit l == 1 => GQA, 0 => GDN */
    uint32_t llm_reserved0;          /* @224 0 */
    uint32_t llm_reserved1;          /* @228 0 */

    /* [232..263] Special Tokens */
    int32_t  bos_token_id;           /* @232 */
    int32_t  eos_token_id;           /* @236 */
    int32_t  pad_token_id;           /* @240 */
    int32_t  vision_start_token_id;  /* @244 */
    int32_t  vision_end_token_id;    /* @248 */
    int32_t  image_pad_token_id;     /* @252 */
    int32_t  video_pad_token_id;     /* @256 */
    int32_t  im_start_token_id;      /* @260 */

    /* [264..383] Section Offsets & Counts */
    uint32_t vit_tensor_count;       /* @264 */
    uint32_t llm_tensor_count;       /* @268 */
    uint64_t vit_dir_off;            /* @272 */
    uint64_t vit_dir_bytes;          /* @280 */
    uint64_t llm_dir_off;            /* @288 */
    uint64_t llm_dir_bytes;          /* @296 */
    uint64_t vocab_map_off;          /* @304 */
    uint64_t vocab_map_bytes;        /* @312 */
    uint64_t tok_table_off;          /* @320 */
    uint64_t tok_table_bytes;        /* @328 */
    uint64_t vit_data_off;           /* @336 4096B aligned */
    uint64_t vit_data_bytes;         /* @344 */
    uint64_t llm_data_off;           /* @352 4096B aligned */
    uint64_t llm_data_bytes;         /* @360 */
    uint64_t total_file_bytes;       /* @368 */
    uint32_t dir_crc32;              /* @376 */
    uint32_t vit_data_crc32;         /* @380 */

    /* [384..543] Digests & Provenance */
    uint8_t  payload_sha256[32];     /* @384 */
    char     arch_name[32];          /* @416 */
    char     license_spdx[32];       /* @448 */
    char     quant_profile[64];      /* @480 */

    /* [544..547] Header Integrity CRC32 over [0 .. 544) */
    uint32_t header_crc32;           /* @544 */
    uint8_t  pad[4096u - 548u];      /* @548..4095 */
} q4_vlocr_header_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(q4_vlocr_tensor_desc_t) == 64u, "q4_vlocr_tensor_desc_t must be 64 bytes");
_Static_assert(offsetof(q4_vlocr_header_t, header_crc32) == 544u, "header_crc32 offset must be 544");
_Static_assert(sizeof(q4_vlocr_header_t) == Q4_VLOCR_HEADER_BYTES, "q4_vlocr_header_t must be 4096 bytes");
#endif

static inline uint64_t q4_vlocr_tensor_expected_bytes(uint32_t qtype, uint32_t rows, uint32_t cols) {
    if (rows == 0u || cols == 0u) return 0ULL;
    const uint64_t elems = (uint64_t)rows * (uint64_t)cols;
    switch (qtype) {
        case Q4_VLOCR_QT_F32:
            if (elems > (UINT64_MAX / 4ULL)) return 0ULL;
            return elems * 4ULL;
        case Q4_VLOCR_QT_F16:
            if (elems > (UINT64_MAX / 2ULL)) return 0ULL;
            return elems * 2ULL;
        case Q4_VLOCR_QT_Q8_0: {
            const uint64_t nblk = ((uint64_t)cols + (uint64_t)(Q4_VLOCR_Q8_0_GROUP - 1u)) /
                                  (uint64_t)Q4_VLOCR_Q8_0_GROUP;
            if ((uint64_t)rows > (UINT64_MAX / Q4_VLOCR_Q8_0_BLK_BYTES) / nblk) return 0ULL;
            return (uint64_t)rows * nblk * (uint64_t)Q4_VLOCR_Q8_0_BLK_BYTES;
        }
        case Q4_VLOCR_QT_Q8_ROW: {
            const uint64_t sc = (uint64_t)rows * 4ULL;
            if (elems > UINT64_MAX - sc) return 0ULL;
            return elems + sc;
        }
        case Q4_VLOCR_QT_W4_G64: {
            if ((cols & (Q4_VLOCR_W4_G64_GROUP - 1u)) != 0u) return 0ULL;
            const uint64_t ng = (uint64_t)(cols / Q4_VLOCR_W4_G64_GROUP);
            if ((uint64_t)rows > (UINT64_MAX / Q4_VLOCR_W4_G64_BLK_BYTES) / ng) return 0ULL;
            return (uint64_t)rows * ng * (uint64_t)Q4_VLOCR_W4_G64_BLK_BYTES;
        }
        default:
            return 0ULL;
    }
}

static inline bool q4_vlocr_layer_is_gqa(const q4_vlocr_header_t *hdr, uint32_t layer_idx) {
    if (!hdr || layer_idx >= 64u) return false;
    if (hdr->gqa_layer_mask != 0ULL) {
        return ((hdr->gqa_layer_mask >> layer_idx) & 1ULL) != 0ULL;
    }
    const uint32_t iv = (hdr->full_attn_interval > 0u) ? hdr->full_attn_interval : 4u;
    return ((layer_idx + 1u) % iv) == 0u;
}

/* =========================================================================
 * 2. Engine Configuration, Streaming Callback, Telemetry & Lifecycle
 * ========================================================================= */

typedef struct q4_vlocr_engine q4_vlocr_engine_t;

typedef struct q4_vlocr_opts {
    uint32_t num_threads;          /* 0 => auto (<= 6) */
    uint32_t max_context_len;      /* 0 => clamp(hdr.max_context_len, 4096) */
    uint32_t img_min_pixels;       /* 0 => hdr.img_min_pixels */
    uint32_t img_max_pixels;       /* 0 => hdr.img_max_pixels (default 1,048,576) */
    bool     override_min_pixels;  /* true allows img_min_pixels == 0 for tiny tests */
    bool     verify_sha256;        /* default true */
    bool     verify_tensor_crc32;  /* default false (header+dir+sha256 always checked) */
    bool     kv_fp16;              /* default true (compact FP16 KV cache) */
} q4_vlocr_opts_t;

#define Q4_VLOCR_IM_END_TOKEN_ID     248046
#define Q4_VLOCR_MAX_STOP_TOKENS     8u

typedef struct q4_vlocr_gen_opts {
    uint32_t max_new_tokens;       /* default 1024 */
    uint32_t rep_guard_max_period; /* max cycle period checked (default 32, 0 disables) */
    uint32_t rep_guard_min_repeats;/* stop after N consecutive repeats (default 4) */
    bool     stop_on_eos;          /* default true */
    bool     stop_on_im_end;       /* default true (stops on Qwen3.5 <|im_end|> 248046) */
    uint32_t n_stop_tokens;        /* optional extra stop token count (<= Q4_VLOCR_MAX_STOP_TOKENS) */
    int32_t  stop_token_ids[Q4_VLOCR_MAX_STOP_TOKENS];
} q4_vlocr_gen_opts_t;

/* Streaming token callback: return 0 to continue, non-zero to abort generation cleanly. */
typedef int (*q4_vlocr_stream_cb)(int32_t token_id,
                                  const char *utf8_piece,
                                  size_t piece_len,
                                  void *user);

typedef struct q4_vlocr_vit_emb {
    float   *data;                 /* [n_tokens * out_dim] FP32 */
    uint32_t n_tokens;             /* M = grid_y * grid_x */
    uint32_t grid_t;               /* 1 */
    uint32_t grid_y;               /* resized_h / (patch * 2) */
    uint32_t grid_x;               /* resized_w / (patch * 2) */
    uint32_t out_dim;              /* == llm_hidden_size */
    uint32_t src_w;
    uint32_t src_h;
    uint32_t resized_w;
    uint32_t resized_h;
    double   encode_ms;
} q4_vlocr_vit_emb_t;

typedef struct q4_vlocr_stats {
    double   load_ms;
    double   vit_ms;
    double   prefill_ms;
    double   decode_ms;
    uint32_t vit_tokens;
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    uint32_t gdn_layers;
    uint32_t gqa_layers;
    uint64_t vit_mapped_bytes;     /* 0 at rest and after ViT encode/unmap! */
    uint64_t llm_mapped_bytes;
    uint64_t state_alloc_bytes;
    uint32_t vit_unmap_count;
    uint32_t n_strips;             /* 1 for single-pass, >= 2 for tiled Mushaf pages */
    bool     sha256_verified;
    bool     stopped_by_eos;
    bool     stopped_by_rep_guard;
    bool     stopped_by_cancel;
} q4_vlocr_stats_t;

typedef struct q4_vlocr_result {
    char    *text;                 /* heap UTF-8 decoded output (caller frees via _free) */
    int32_t *token_ids;            /* heap generated canonical token IDs */
    uint32_t n_tokens;
    bool     stopped_by_eos;
    bool     stopped_by_rep_guard;
    bool     stopped_by_cancel;
    q4_vlocr_stats_t stats;
} q4_vlocr_result_t;

/* Pure CRC32 & fail-closed container validators */
uint32_t q4_vlocr_crc32(const void *data, size_t len);
int      q4_vlocr_validate_header(const q4_vlocr_header_t *hdr, uint64_t file_size);
int      q4_vlocr_validate_tensor_desc(const q4_vlocr_tensor_desc_t *td,
                                       uint64_t section_lo,
                                       uint64_t section_hi,
                                       uint32_t tensor_align);

/* Engine lifecycle */
void q4_vlocr_opts_default(q4_vlocr_opts_t *opts);
void q4_vlocr_gen_opts_default(q4_vlocr_gen_opts_t *gopts);
int  q4_vlocr_open(const char *q4vo_path,
                   const q4_vlocr_opts_t *opts_opt,
                   q4_vlocr_engine_t **out_eng);
void q4_vlocr_close(q4_vlocr_engine_t *eng);
void q4_vlocr_reset(q4_vlocr_engine_t *eng);
void q4_vlocr_get_header(const q4_vlocr_engine_t *eng, q4_vlocr_header_t *out_hdr);
void q4_vlocr_get_stats(const q4_vlocr_engine_t *eng, q4_vlocr_stats_t *out_stats);
const char *q4_vlocr_token_piece(const q4_vlocr_engine_t *eng,
                                 int32_t token_id,
                                 size_t *out_len);

/* Dynamic aspect-ratio-preserving smart resize & lazy ViT encode (mmap -> encode -> munmap) */
int  q4_vlocr_smart_resize(uint32_t w, uint32_t h, uint32_t align,
                           uint32_t min_pixels, uint32_t max_pixels,
                           uint32_t *out_w, uint32_t *out_h);
int  q4_vlocr_encode_rgba(q4_vlocr_engine_t *eng,
                          const uint8_t *rgba,
                          uint32_t width,
                          uint32_t height,
                          q4_vlocr_vit_emb_t *out_emb);
void q4_vlocr_vit_emb_free(q4_vlocr_vit_emb_t *emb);

/* Low-level multimodal prefill & autoregressive step (0-malloc decode step) */
int  q4_vlocr_prefill_multimodal(q4_vlocr_engine_t *eng,
                                 const int32_t *prefix_tokens,
                                 uint32_t n_prefix,
                                 const q4_vlocr_vit_emb_t *vis_emb,
                                 const int32_t *suffix_tokens,
                                 uint32_t n_suffix,
                                 float *out_logits_opt);
int  q4_vlocr_decode_step(q4_vlocr_engine_t *eng,
                          int32_t token_id,
                          float *out_logits_opt);

/* Repetition-loop guard helper (detects 1..max_period token cycles >= min_repeats) */
bool q4_vlocr_detect_repetition_loop(const int32_t *tokens,
                                     uint32_t n_tokens,
                                     uint32_t max_period,
                                     uint32_t min_repeats);

/* End-to-end single-pass RGBA -> ViT (lazy munmap) -> GDN+GQA greedy decode + UTF-8 stream */
int  q4_vlocr_recognize_rgba(q4_vlocr_engine_t *eng,
                             const uint8_t *rgba,
                             uint32_t width,
                             uint32_t height,
                             const int32_t *prefix_tokens_opt,
                             uint32_t n_prefix,
                             const int32_t *suffix_tokens_opt,
                             uint32_t n_suffix,
                             const q4_vlocr_gen_opts_t *gopts_opt,
                             q4_vlocr_stream_cb stream_cb,
                             void *stream_user,
                             q4_vlocr_result_t *out_res);
void q4_vlocr_result_free(q4_vlocr_result_t *res);

/* High-res Mushaf strip-tiling, preprocessing & anchored overlap stitching for
 * dense 15-line Quran Mushaf pages and smartphone camera photos
 * (preserves tiny stacked Shadda/Fatha/Dagger-Alif/Waqf marks at >= 30 px!). */
#define Q4_VLOCR_TILER_NO_PAGE_CROP      (1u << 0) /* disable dark desk/border auto-crop */
#define Q4_VLOCR_TILER_NO_DESKEW         (1u << 1) /* disable +/-5 deg projection deskew */
#define Q4_VLOCR_TILER_NO_ILLUM_NORM     (1u << 2) /* disable spine-shadow illumination norm */
#define Q4_VLOCR_TILER_NO_TIGHT_X_CROP   (1u << 3) /* disable per-strip tight [min_x, max_x] crop */
#define Q4_VLOCR_TILER_FORCE_TILE        (1u << 4) /* force strip tiling even for <= 8 lines */
#define Q4_VLOCR_TILER_NO_STITCH         (1u << 5) /* disable overlap deduplication (debug only) */
#define Q4_VLOCR_TILER_FORCE_ILLUM_NORM  (1u << 6) /* always run illumination normalization */
#define Q4_VLOCR_OVERLAP_NONE            0xFFFFFFFFu /* explicit 0 overlapping lines */

typedef struct q4_vlocr_strip_opts {
    uint32_t max_strip_height;    /* 0 => auto Mushaf line-aware tiler; >0 => manual height cap */
    uint32_t overlap_px;          /* 0 => auto (manual-height fallback) */
    uint32_t valley_search_px;    /* 0 => auto (48 px, manual-height fallback) */
    uint32_t max_strips;          /* 0 => default 8 (hard cap 32) */
    uint32_t lines_per_strip;     /* 0 => default 5 lines per strip */
    uint32_t overlap_lines;       /* 0 => default 1 overlapping line; Q4_VLOCR_OVERLAP_NONE => 0 */
    uint32_t min_lines_to_tile;   /* 0 => default 9 (<= 8 lines single-pass if diacritic >= 24px) */
    float    min_diacritic_px;    /* <= 0 => default 24.0f (single-pass diacritic height gate) */
    float    target_diacritic_px; /* <= 0 => default 32.0f (tiled strip diacritic target >= 30px) */
    float    max_deskew_deg;      /* <= 0 => default 5.0f (+/-5 deg small-angle deskew) */
    uint32_t flags;               /* Q4_VLOCR_TILER_* bitmask (0 => full Mushaf pipeline ON) */
} q4_vlocr_strip_opts_t;

typedef struct q4_vlocr_strip {
    uint32_t y0;                  /* inclusive top row in page pixels */
    uint32_t y1;                  /* exclusive bottom row in page pixels */
    uint32_t valley_ink;          /* dark ink pixel count at bottom cut boundary */
    uint32_t x0;                  /* inclusive left col (tight horizontal crop) */
    uint32_t x1;                  /* exclusive right col (tight horizontal crop) */
    uint32_t line_start;          /* inclusive detected line index (0 if fallback) */
    uint32_t line_end;            /* exclusive detected line index (0 if fallback) */
    float    est_diacritic_px;    /* estimated stacked diacritic height after ViT resize */
} q4_vlocr_strip_t;

typedef struct q4_vlocr_rect {
    uint32_t x0;                  /* inclusive left */
    uint32_t y0;                  /* inclusive top */
    uint32_t x1;                  /* exclusive right */
    uint32_t y1;                  /* exclusive bottom */
} q4_vlocr_rect_t;

typedef struct q4_vlocr_line_band {
    uint32_t y0;                  /* inclusive top row (includes merged above-line marks) */
    uint32_t y1;                  /* exclusive bottom row (includes merged below-line marks) */
    uint32_t x0;                  /* inclusive tight left text column */
    uint32_t x1;                  /* exclusive tight right text column */
    uint32_t merged_satellites;   /* diacritic-only satellite rows merged into this line */
} q4_vlocr_line_band_t;

typedef struct q4_vlocr_mushaf_strip_img {
    uint8_t        *rgba;             /* heap RGBA buffer ready for ViT encode */
    uint32_t        width;
    uint32_t        height;
    q4_vlocr_rect_t src_box;          /* [x0, y0, x1, y1) inside cleaned_rgba */
    uint32_t        line_start;
    uint32_t        line_end;
    uint32_t        valley_ink;
    float           est_line_px;      /* estimated line pitch in ViT pixels */
    float           est_diacritic_px; /* estimated stacked diacritic height in ViT pixels */
} q4_vlocr_mushaf_strip_img_t;

typedef struct q4_vlocr_mushaf_plan {
    uint8_t                     *cleaned_rgba; /* cropped + deskewed + illum-normalized page */
    uint32_t                     cleaned_w;
    uint32_t                     cleaned_h;
    q4_vlocr_rect_t              page_crop_box;
    bool                         was_page_cropped;
    float                        skew_angle_deg;
    bool                         illum_normalized;
    float                        illum_span_before;
    float                        illum_span_after;
    q4_vlocr_line_band_t        *lines;
    uint32_t                     n_lines;
    uint32_t                     satellites_merged;
    float                        median_line_height_px;
    float                        median_line_pitch_px;
    float                        projected_full_diacritic_px;
    bool                         triggered_tiling;
    q4_vlocr_mushaf_strip_img_t *strips;
    uint32_t                     n_strips;
} q4_vlocr_mushaf_plan_t;

typedef struct q4_vlocr_stitch_opts {
    uint32_t max_overlap_lines;   /* 0 => default 3 */
    uint32_t max_overlap_words;   /* 0 => default 34 */
    uint32_t min_overlap_words;   /* 0 => default 3 */
    float    min_line_sim;        /* <= 0 => default 0.62f */
    float    min_word_sim;        /* <= 0 => default 0.78f */
} q4_vlocr_stitch_opts_t;

typedef struct q4_vlocr_uthmani_counts {
    uint32_t base_arabic;      /* U+0621..U+064A, U+0671 (Alif Wasla) */
    uint32_t tashkeel;         /* U+064B..U+065F (Fatha/Kasra/Damma/Shadda/Sukun/Tanween) */
    uint32_t dagger_alif;      /* U+0670 */
    uint32_t alif_wasla;       /* U+0671 */
    uint32_t waqf_marks;       /* U+06D6..U+06DC, U+06DF..U+06ED */
    uint32_t end_of_ayah;      /* U+06DD */
} q4_vlocr_uthmani_counts_t;

void q4_vlocr_strip_opts_default(q4_vlocr_strip_opts_t *sopts);
void q4_vlocr_stitch_opts_default(q4_vlocr_stitch_opts_t *opts);

/* Pure-C11 anchored overlap stitcher (normalized Arabic base-letter skeleton
 * suffix-prefix alignment keeping full Uthmani diacritics from higher-confidence
 * interior strip without duplicating or dropping boundary lines). Caller frees *out_utf8. */
int  q4_vlocr_stitch_strip_texts(const char *const *strip_texts,
                                 uint32_t n_strips,
                                 const q4_vlocr_stitch_opts_t *opts_opt,
                                 char **out_utf8);

/* Composable MushafStripTiler C11 preprocessing & layout stages */
int  q4_vlocr_detect_page_crop(const uint8_t *rgba,
                               uint32_t width,
                               uint32_t height,
                               q4_vlocr_rect_t *out_box,
                               bool *out_was_cropped);
int  q4_vlocr_estimate_skew_deg(const uint8_t *rgba,
                                uint32_t width,
                                uint32_t height,
                                float max_deg,
                                float *out_deg);
int  q4_vlocr_normalize_illumination_rgba(const uint8_t *rgba,
                                          uint32_t width,
                                          uint32_t height,
                                          uint8_t *out_rgba);
int  q4_vlocr_detect_mushaf_lines(const uint8_t *rgba,
                                  uint32_t width,
                                  uint32_t height,
                                  q4_vlocr_line_band_t *out_lines,
                                  uint32_t max_lines,
                                  uint32_t *out_n_lines,
                                  uint32_t *out_satellites_merged,
                                  float *out_median_height,
                                  float *out_median_pitch);
int  q4_vlocr_mushaf_preprocess_rgba(const uint8_t *rgba,
                                     uint32_t width,
                                     uint32_t height,
                                     uint32_t full_max_pixels,
                                     uint32_t strip_max_pixels,
                                     const q4_vlocr_strip_opts_t *sopts_opt,
                                     q4_vlocr_mushaf_plan_t *out_plan);
void q4_vlocr_mushaf_plan_free(q4_vlocr_mushaf_plan_t *plan);

int  q4_vlocr_plan_vertical_strips(const uint8_t *rgba_opt,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t max_pixels,
                                   const q4_vlocr_strip_opts_t *sopts_opt,
                                   q4_vlocr_strip_t *out_strips,
                                   uint32_t max_out_strips,
                                   uint32_t *out_n_strips);
int  q4_vlocr_recognize_tiled_rgba(q4_vlocr_engine_t *eng,
                                   const uint8_t *rgba,
                                   uint32_t width,
                                   uint32_t height,
                                   const q4_vlocr_strip_opts_t *sopts_opt,
                                   const int32_t *prefix_tokens_opt,
                                   uint32_t n_prefix,
                                   const int32_t *suffix_tokens_opt,
                                   uint32_t n_suffix,
                                   const q4_vlocr_gen_opts_t *gopts_opt,
                                   q4_vlocr_stream_cb stream_cb,
                                   void *stream_user,
                                   q4_vlocr_result_t *out_res);
void q4_vlocr_count_uthmani_marks(const char *utf8,
                                  q4_vlocr_uthmani_counts_t *out_counts);

/* =========================================================================
 * 3. Native [0, 1000) Grounding BBox + Markdown/HTML Table -> Searchable PDF
 *    (Implemented additively in src_ocr/q4_ocr_pdf.c with 0 legacy regressions!)
 * ========================================================================= */

typedef enum q4_vlocr_block_type {
    Q4_VLOCR_BLK_TEXT    = 0,
    Q4_VLOCR_BLK_HEADING = 1,
    Q4_VLOCR_BLK_TABLE   = 2,
    Q4_VLOCR_BLK_FORMULA = 3,
    Q4_VLOCR_BLK_LIST    = 4,
    Q4_VLOCR_BLK_CAPTION = 5
} q4_vlocr_block_type_t;

typedef struct q4_vlocr_block {
    q4_vlocr_block_type_t type;
    float                 bbox_norm[4]; /* [x1, y1, x2, y2] normalized in [0, 1000) */
    q4_ocr_box_t          box_px;       /* scaled pixel coordinates on (page_w, page_h) */
    char                 *raw_text;     /* original Markdown / HTML / LaTeX UTF-8 */
    char                 *plain_text;   /* clean searchable UTF-8 (HTML/MD stripped) */
} q4_vlocr_block_t;

typedef struct q4_vlocr_doc {
    q4_vlocr_block_t *blocks;
    uint32_t          n_blocks;
    uint32_t          page_w;
    uint32_t          page_h;
} q4_vlocr_doc_t;

/* Strip HTML <table>/<tr>/<td>/<th> & Markdown pipe tables / formatting into clean UTF-8 lines */
int  q4_vlocr_parse_table_to_text(const char *markup_utf8,
                                  char **out_plain_utf8);

/* Parse ONLY OvisOCR3 / Nuqta structured JSON blocks (returns 1 if valid grounded JSON
 * container — including empty "[]" / {"blocks":[]} with out_doc->n_blocks == 0,
 * 0 if input is not grounded JSON, or negative Q4_OCR_ERR_* on error). */
int  q4_vlocr_parse_grounded_json_only(const char *vlm_output_utf8,
                                       uint32_t page_w,
                                       uint32_t page_h,
                                       q4_vlocr_doc_t *out_doc);

/* Parse OvisOCR3 / Nuqta structured JSON, inline [x1,y1,x2,y2], or Markdown/HTML/LaTeX
 * into normalized [0,1000) + pixel-scaled blocks. */
int  q4_vlocr_parse_grounded_output(const char *vlm_output_utf8,
                                    uint32_t page_w,
                                    uint32_t page_h,
                                    q4_vlocr_doc_t *out_doc);
void q4_vlocr_doc_free(q4_vlocr_doc_t *doc);

/* Bridge parsed [0,1000) grounded blocks directly into q4_ocr_page_result_t */
int  q4_vlocr_doc_to_page_result(const q4_vlocr_doc_t *doc,
                                 q4_ocr_page_result_t *out_page);

/* Direct one-shot export: VLM structured/Markdown/HTML output + scan image -> Searchable PDF 1.4 */
int  q4_vlocr_export_searchable_pdf(const char *vlm_output_utf8,
                                    const uint8_t *img_bytes,
                                    size_t img_len,
                                    int img_w,
                                    int img_h,
                                    const char *out_pdf_path);

/* =========================================================================
 * 4. CLI & JNI Live Auto-Dispatch, Mushaf Auto-Tiling & Structured JSON API
 * ========================================================================= */

typedef enum q4_vlocr_container_kind {
    Q4_VLOCR_CONTAINER_UNKNOWN = 0,
    Q4_VLOCR_CONTAINER_WARAQA  = 1, /* Legacy Waraqa "Q4OCR001" (.q4ocr) */
    Q4_VLOCR_CONTAINER_VLOCR   = 2  /* Q4VLOCR v1 "Q4VO" (.q4vlocr / .q4vo) */
} q4_vlocr_container_kind_t;

/* Auto-detect Q4VO vs Q4OCR001 container magic from memory or file path */
q4_vlocr_container_kind_t q4_vlocr_probe_magic_mem(const uint8_t *buf, size_t len);
int  q4_vlocr_probe_file_magic(const char *path, q4_vlocr_container_kind_t *out_kind);

/* Checked uint64_t RGBA buffer validation (enforces w > 0, h > 0, w * h * 4 == buf_len) */
bool q4_vlocr_validate_rgba_dims(int64_t width,
                                 int64_t height,
                                 int64_t buf_len,
                                 uint32_t max_dim,
                                 uint64_t *out_bytes_opt);

/* Automatic Mushaf tall-page strip-tiling heuristic (height > 1.35 * width) */
bool q4_vlocr_should_auto_tile(uint32_t width, uint32_t height);
void q4_vlocr_strip_opts_for_page(const q4_vlocr_header_t *hdr_opt,
                                  uint32_t width,
                                  uint32_t height,
                                  bool force_tile,
                                  uint32_t max_strips_opt,
                                  q4_vlocr_strip_opts_t *out_sopts);

/* Telemetry & model family helpers */
uint64_t    q4_vlocr_process_rss_bytes(void);
const char *q4_vlocr_family_name(uint32_t model_family);

/* Structured UTF-8 JSON serializers (NFC-safe Uthmani preservation + Waraqa lines compat) */
char *q4_vlocr_format_result_json(const q4_vlocr_engine_t *eng_opt,
                                  const q4_vlocr_result_t *res,
                                  uint32_t page_w,
                                  uint32_t page_h,
                                  double elapsed_ms);
char *q4_vlocr_format_capabilities_json(const q4_vlocr_engine_t *eng_opt);

#ifdef __cplusplus
}
#endif

#endif /* Q4_VLOCR_H */
