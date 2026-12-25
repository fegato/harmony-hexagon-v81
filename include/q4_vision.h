/* SPDX-License-Identifier: Apache-2.0 */
/*
 * q4_vision.h - Standalone C11 ABI & binary container specification for
 *               Qwen4-35B-A3B native multimodal vision tower (.q4v, "Q4V1").
 *
 * Target model : Qwen/Qwen4-35B-A3B (`model_type = "qwen4_moe_vision"`,
 *                27-layer ViT, 333 `model.visual.*` BF16 safetensors).
 * Compilers    : Strict ISO C11 (`-std=c11 -Wall -Wextra -Werror -pedantic`)
 *                on BOTH aarch64-linux-android35-clang (LP64) and
 *                hexagon-clang -mv81 (ILP32). Zero external deps beyond
 *                <stdint.h>. Zero modifications to q4_format.h / q4_ipc.h.
 * Endianness   : Little-endian throughout.
 * Text-only RAM: 0 bytes (loaded lazily on image/video turns, unmapped after
 *                producing [M, 2048] embeddings).
 *
 * Primary-source spec: docs/QWEN4_VISION_SPEC.md
 */

#ifndef Q4_VISION_H
#define Q4_VISION_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Compile-time assertion helper (C11 / C++11, zero external headers)
 * ========================================================================== */
#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define Q4_VIS_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#elif defined(__cplusplus) && (__cplusplus >= 201103L)
#define Q4_VIS_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define Q4_VIS_STATIC_ASSERT(cond, msg) \
    typedef char q4_vis_sa_##__LINE__[(cond) ? 1 : -1]
#endif

/* ============================================================================
 * 2. Container magic, versioning, and alignment constants
 * ========================================================================== */
#define Q4_VIS_MAGIC            0x31563451u /* "Q4V1" little-endian */
#define Q4_VIS_EMB_MAGIC        0x45563451u /* "Q4VE" little-endian */
#define Q4_VIS_VERSION_MAJOR    1u
#define Q4_VIS_VERSION_MINOR    0u
#define Q4_VIS_VERSION          ((Q4_VIS_VERSION_MAJOR << 16) | Q4_VIS_VERSION_MINOR)

#define Q4_VIS_HEADER_BYTES     4096u       /* 4 KiB page / O_DIRECT aligned */
#define Q4_VIS_DATA_ALIGN       4096u       /* data_off alignment in bytes */
#define Q4_VIS_TENSOR_ALIGN_DEF 128u        /* Default per-tensor alignment (HVX 128B) */
#define Q4_VIS_TENSOR_ALIGN_MIN 64u         /* Minimum per-tensor alignment (cache line) */
#define Q4_VIS_LAYER_GLOBAL     0xFFFFu     /* layer_id for front / merger tensors */
#define Q4_VIS_INVALID_SLOT     0xFFFFu     /* Sentinel returned by slot mapper */

/* ============================================================================
 * 3. Verified Qwen/Qwen4-35B-A3B ViT geometry & tokenizer constants
 *    (Source: HuggingFace config.json, preprocessor_config.json,
 *     video_preprocessor_config.json, safetensors headers 00011/31/32/33)
 * ========================================================================== */
#define Q4_VIS_DEPTH                27u
#define Q4_VIS_HIDDEN_SIZE          1152u
#define Q4_VIS_NUM_HEADS            16u
#define Q4_VIS_HEAD_DIM             72u     /* 1152 / 16 */
#define Q4_VIS_ROPE_HALF_DIM        36u     /* 72 / 2 (NeoX split-half) */
#define Q4_VIS_ROPE_QUARTER_DIM     18u     /* 72 / 4 (18 y-pairs + 18 x-pairs) */
#define Q4_VIS_INTERMEDIATE_SIZE    4304u   /* NOTE: 4304 % 32 == 16 (NOT 32-aligned!) */
#define Q4_VIS_IN_CHANNELS          3u      /* RGB CHW */
#define Q4_VIS_PATCH_SIZE           16u
#define Q4_VIS_TEMPORAL_PATCH_SIZE  2u
#define Q4_VIS_SPATIAL_MERGE_SIZE   2u
#define Q4_VIS_RESIZE_FACTOR        32u     /* patch_size * spatial_merge_size */
#define Q4_VIS_POS_GRID_SIZE        48u
#define Q4_VIS_NUM_POS_EMBED        2304u   /* 48 * 48 */
#define Q4_VIS_MERGER_IN_SIZE       4608u   /* 1152 * 2 * 2 */
#define Q4_VIS_MERGER_HIDDEN_SIZE   4608u
#define Q4_VIS_OUT_HIDDEN_SIZE      2048u   /* Matches Qwen4-35B-A3B text hidden_size */
#define Q4_VIS_QKV_OUT_SIZE         3456u   /* 3 * 1152, contiguous Q | K | V */
#define Q4_VIS_PATCH_K_VIDEO        1536u   /* 3 * 2 * 16 * 16 */
#define Q4_VIS_PATCH_K_STILL        768u    /* 3 * 16 * 16 (temporal t=0 + t=1 summed) */
#define Q4_VIS_DEEPSTACK_COUNT      0u

/* Exact tensor counts: 3 front + (27 * 12) block + 6 merger = 333 */
#define Q4_VIS_NUM_FRONT_TENSORS    3u
#define Q4_VIS_TENSORS_PER_BLOCK    12u
#define Q4_VIS_NUM_BLOCK_TENSORS    (Q4_VIS_DEPTH * Q4_VIS_TENSORS_PER_BLOCK)
#define Q4_VIS_NUM_MERGER_TENSORS   6u
#define Q4_VIS_NUM_TENSORS          333u

/* Exact raw BF16 parameter & byte totals from HF safetensors */
#define Q4_VIS_TOTAL_PARAMS         446571248ULL
#define Q4_VIS_RAW_BF16_BYTES       893142496ULL

/* Default preprocessing pixel-area bounds */
#define Q4_VIS_IMG_MIN_PIXELS       65536u      /* 64 merged tokens */
#define Q4_VIS_IMG_MAX_PIXELS       16777216u   /* 16384 merged tokens */
#define Q4_VIS_VID_MIN_PIXELS       4096u
#define Q4_VIS_VID_MAX_PIXELS       25165824u

/* Special token IDs (config.json / tokenizer_config.json) */
#define Q4_VIS_TOK_VISION_START     248053u     /* <|vision_start|> */
#define Q4_VIS_TOK_VISION_END       248054u     /* <|vision_end|> */
#define Q4_VIS_TOK_IMAGE_PAD        248056u     /* <|image_pad|> (also PLE image_token_id) */
#define Q4_VIS_TOK_VIDEO_PAD        248057u     /* <|video_pad|> */

/* Text-side interleaved M-RoPE parameters (text_config.rope_parameters) */
#define Q4_VIS_MROPE_SEC_T          11u
#define Q4_VIS_MROPE_SEC_H          11u
#define Q4_VIS_MROPE_SEC_W          10u
#define Q4_VIS_MROPE_PAIRS          32u         /* 11 + 11 + 10 = 32 pairs = 64 dims */
#define Q4_VIS_TEXT_ROTARY_DIM      64u
#define Q4_VIS_TEXT_HEAD_DIM        256u

/* Default float hyperparams */
#define Q4_VIS_NORM_EPS_DEF         1.0e-6f
#define Q4_VIS_ROPE_THETA_DEF       10000.0f
#define Q4_VIS_TEXT_ROPE_THETA_DEF  10000000.0f
#define Q4_VIS_NORM_MEAN_DEF        0.5f
#define Q4_VIS_NORM_STD_DEF         0.5f

/* Block quantization constants */
#define Q4_VIS_Q8_0_BLOCK_ELEMS     32u
#define Q4_VIS_Q8_0_BLOCK_BYTES     34u         /* uint16_t d_f16 + int8_t qs[32] */
#define Q4_VIS_Q8_ROW_ALIGN         16u         /* Row stride alignment for Q8_ROW */

/* ============================================================================
 * 4. Header & tensor flags
 * ========================================================================== */
#define Q4_VFLAG_HAS_HEADER_CRC32   (1u << 0)   /* header_crc32 is populated */
#define Q4_VFLAG_HAS_DIR_CRC32      (1u << 1)   /* dir_crc32 is populated */
#define Q4_VFLAG_HAS_DATA_CRC32     (1u << 2)   /* data_crc32 covers [data_off..file_bytes) */
#define Q4_VFLAG_HAS_TENSOR_CRC32   (1u << 3)   /* Each tensor desc crc32 is populated */
#define Q4_VFLAG_MERGER_PRE_NORM    (1u << 4)   /* merger.norm is [1152] PRE-merge (required) */
#define Q4_VFLAG_QKV_CONTIGUOUS     (1u << 5)   /* attn.qkv rows are [Q(D) | K(D) | V(D)] */
#define Q4_VFLAG_POS_ALIGN_CORNERS  (1u << 6)   /* pos_embed bilinear align_corners=true */
#define Q4_VFLAG_STILL_PRE_SUMMED   (1u << 7)   /* patch_embed.proj.weight has t=0+t=1 summed */
#define Q4_VFLAG_SOURCE_SHA256      (1u << 8)   /* source_sha256[32] is populated */

#define Q4_VTFLAG_HAS_CRC32         (1u << 0)   /* desc.crc32 is valid */
#define Q4_VTFLAG_TRANSPOSED_KN     (1u << 1)   /* 2D matrix stored [K, N] instead of [N, K] */
#define Q4_VTFLAG_TEMPORAL_SUMMED   (1u << 2)   /* patch_embed dim[2]==1 (t=0 + t=1 summed) */
#define Q4_VTFLAG_Q8_TAIL_ZPAD      (1u << 3)   /* Row tail padded with zeros to block width */

/* ============================================================================
 * 5. Enumerations (all values fit cleanly in signed 32-bit int)
 * ========================================================================== */
typedef enum q4_vis_arch_e {
    Q4_VARCH_UNKNOWN          = 0,
    Q4_VARCH_QWEN4_MOE_VISION = 1  /* Qwen/Qwen4-35B-A3B 27L global ViT */
} q4_vis_arch_t;

typedef enum q4_vis_norm_kind_e {
    Q4_VNORM_UNKNOWN   = 0,
    Q4_VNORM_LAYERNORM = 1         /* Standard LayerNorm with weight + bias */
} q4_vis_norm_kind_t;

typedef enum q4_vis_act_kind_e {
    Q4_VACT_UNKNOWN   = 0,
    Q4_VACT_GELU_TANH = 1          /* gelu_pytorch_tanh (0.5*x*(1+tanh(sqrt(2/pi)*x*(1+0.044715*x^2)))) */
} q4_vis_act_kind_t;

/*
 * Payload element / block encoding:
 *   Q4_VDT_F32    : IEEE-754 binary32 (4 B/elem).
 *   Q4_VDT_F16    : IEEE-754 binary16 (2 B/elem), round-to-nearest-even.
 *   Q4_VDT_BF16   : bfloat16 (2 B/elem, lossless copy of HF safetensors).
 *   Q4_VDT_Q8_0   : GGML-compatible rowwise block-32 symmetric int8:
 *                   each block is `q4_vis_q8_0_block_t` (34 B: fp16 d + int8 qs[32]),
 *                   dequant: x[i] = fp16_to_f32(d) * (float)qs[i].
 *                   CRITICAL: For rows whose inner dim K is NOT a multiple of 32
 *                   (specifically `mlp.linear_fc2.weight` [1152, 4304] where
 *                   4304 = 134*32 + 16), each row stores ceil(K/32) = 135 blocks
 *                   with tail lanes qs[16..31] == 0 and Q4_VTFLAG_Q8_TAIL_ZPAD set!
 *   Q4_VDT_Q8_ROW : Per-row symmetric int8: `float d` (4 B) followed by `int8_t qs[K]`,
 *                   zero-padded to `row_stride_bytes = align_up(4 + K, 16)`.
 *                   dequant: x[i] = d * (float)qs[i]. Exact for K=4304 (no block split).
 */
typedef enum q4_vis_dtype_e {
    Q4_VDT_F32    = 0,
    Q4_VDT_F16    = 1,
    Q4_VDT_BF16   = 2,
    Q4_VDT_Q8_0   = 3,
    Q4_VDT_Q8_ROW = 4,
    Q4_VDT_COUNT  = 5
} q4_vis_dtype_t;

/*
 * Complete tensor ID enum covering all 333 `model.visual.*` tensors:
 *   - Front  (layer_id = Q4_VIS_LAYER_GLOBAL): IDs 1..3   (3 tensors)
 *   - Block  (layer_id = 0..26):               IDs 10..21 (12 * 27 = 324 tensors)
 *   - Merger (layer_id = Q4_VIS_LAYER_GLOBAL): IDs 30..35 (6 tensors)
 */
typedef enum q4_vis_tid_e {
    Q4_VTID_NONE            = 0,

    /* Front tensors (3, layer_id = Q4_VIS_LAYER_GLOBAL) */
    Q4_VTID_PATCH_EMBED_W   = 1,   /* model.visual.patch_embed.proj.weight [1152,3,2,16,16] */
    Q4_VTID_PATCH_EMBED_B   = 2,   /* model.visual.patch_embed.proj.bias   [1152] */
    Q4_VTID_POS_EMBED_W     = 3,   /* model.visual.pos_embed.weight        [2304,1152] */

    /* Per-block tensors (12 per layer, layer_id = 0..26 -> 324 total) */
    Q4_VTID_BLK_NORM1_W     = 10,  /* model.visual.blocks.{L}.norm1.weight           [1152] */
    Q4_VTID_BLK_NORM1_B     = 11,  /* model.visual.blocks.{L}.norm1.bias             [1152] */
    Q4_VTID_BLK_ATTN_QKV_W  = 12,  /* model.visual.blocks.{L}.attn.qkv.weight        [3456,1152] */
    Q4_VTID_BLK_ATTN_QKV_B  = 13,  /* model.visual.blocks.{L}.attn.qkv.bias          [3456] */
    Q4_VTID_BLK_ATTN_PROJ_W = 14,  /* model.visual.blocks.{L}.attn.proj.weight       [1152,1152] */
    Q4_VTID_BLK_ATTN_PROJ_B = 15,  /* model.visual.blocks.{L}.attn.proj.bias         [1152] */
    Q4_VTID_BLK_NORM2_W     = 16,  /* model.visual.blocks.{L}.norm2.weight           [1152] */
    Q4_VTID_BLK_NORM2_B     = 17,  /* model.visual.blocks.{L}.norm2.bias             [1152] */
    Q4_VTID_BLK_MLP_FC1_W   = 18,  /* model.visual.blocks.{L}.mlp.linear_fc1.weight  [4304,1152] */
    Q4_VTID_BLK_MLP_FC1_B   = 19,  /* model.visual.blocks.{L}.mlp.linear_fc1.bias    [4304] */
    Q4_VTID_BLK_MLP_FC2_W   = 20,  /* model.visual.blocks.{L}.mlp.linear_fc2.weight  [1152,4304] */
    Q4_VTID_BLK_MLP_FC2_B   = 21,  /* model.visual.blocks.{L}.mlp.linear_fc2.bias    [1152] */

    /* Spatial 2x2 patch merger tensors (6, layer_id = Q4_VIS_LAYER_GLOBAL) */
    Q4_VTID_MERGER_NORM_W   = 30,  /* model.visual.merger.norm.weight         [1152] PRE-MERGE */
    Q4_VTID_MERGER_NORM_B   = 31,  /* model.visual.merger.norm.bias           [1152] PRE-MERGE */
    Q4_VTID_MERGER_FC1_W    = 32,  /* model.visual.merger.linear_fc1.weight   [4608,4608] */
    Q4_VTID_MERGER_FC1_B    = 33,  /* model.visual.merger.linear_fc1.bias     [4608] */
    Q4_VTID_MERGER_FC2_W    = 34,  /* model.visual.merger.linear_fc2.weight   [2048,4608] */
    Q4_VTID_MERGER_FC2_B    = 35   /* model.visual.merger.linear_fc2.bias     [2048] */
} q4_vis_tid_t;

/* ============================================================================
 * 6. On-disk binary structures (exact LP64 == ILP32 byte layouts)
 * ========================================================================== */

/* Block-32 Q8_0 quantization block (34 bytes, natural 2-byte alignment) */
typedef struct q4_vis_q8_0_block_s {
    uint16_t d;         /* IEEE-754 binary16 scale factor */
    int8_t   qs[32];    /* Quantized symmetric weights in [-127, 127] */
} q4_vis_q8_0_block_t;

Q4_VIS_STATIC_ASSERT(sizeof(q4_vis_q8_0_block_t) == 34u,
                     "q4_vis_q8_0_block_t must be 34 bytes");

/*
 * File header at byte offset 0 of every `.q4v` archive (4096 bytes).
 *
 * Checksum rule: IEEE 802.3 CRC32 (poly 0xEDB88320, init 0xFFFFFFFF,
 * final XOR 0xFFFFFFFF). Compute `header_crc32` over bytes [0..4095] with
 * the 4-byte `header_crc32` field (offset 72..75) temporarily set to 0.
 */
typedef struct q4_vis_header_s {
    /* [0..63] Container identity & layout */
    uint32_t magic;                 /* @0   Q4_VIS_MAGIC ("Q4V1") */
    uint32_t version;               /* @4   Q4_VIS_VERSION (0x00010000) */
    uint32_t header_bytes;          /* @8   4096 */
    uint32_t flags;                 /* @12  Q4_VFLAG_* bitmask */
    uint32_t default_dtype;         /* @16  Primary matrix weight dtype (q4_vis_dtype_t) */
    uint32_t norm_dtype;            /* @20  Norm / bias / pos_embed dtype */
    uint32_t tensor_align;          /* @24  Payload alignment (>= 64, power of 2, def 128) */
    uint32_t arch_id;               /* @28  Q4_VARCH_QWEN4_MOE_VISION (1) */
    uint64_t tensor_count;          /* @32  333 */
    uint64_t tensor_dir_off;        /* @40  4096 */
    uint64_t tensor_dir_bytes;      /* @48  tensor_count * 64 (21312 for 333 tensors) */
    uint64_t data_off;              /* @56  4096-aligned offset of first tensor payload */

    /* [64..127] File size, checksums & core ViT geometry */
    uint64_t file_bytes;            /* @64  Total `.q4v` file length in bytes */
    uint32_t header_crc32;          /* @72  CRC32 of [0..4095] with this field == 0 */
    uint32_t dir_crc32;             /* @76  CRC32 of tensor directory bytes */
    uint32_t data_crc32;            /* @80  CRC32 of [data_off..file_bytes) or 0 */
    uint32_t depth;                 /* @84  27 */
    uint32_t hidden_size;           /* @88  1152 */
    uint32_t num_heads;             /* @92  16 */
    uint32_t head_dim;              /* @96  72 */
    uint32_t intermediate_size;     /* @100 4304 */
    uint32_t in_channels;           /* @104 3 */
    uint32_t patch_size;            /* @108 16 */
    uint32_t temporal_patch_size;   /* @112 2 */
    uint32_t spatial_merge_size;    /* @116 2 */
    uint32_t num_pos_embed;         /* @120 2304 */
    uint32_t pos_grid_size;         /* @124 48 */

    /* [128..191] Merger, norm/RoPE hyperparams & image preprocessor */
    uint32_t merger_in_size;        /* @128 4608 */
    uint32_t merger_hidden_size;    /* @132 4608 */
    uint32_t out_hidden_size;       /* @136 2048 */
    uint32_t norm_kind;             /* @140 Q4_VNORM_LAYERNORM (1) */
    uint32_t act_kind;              /* @144 Q4_VACT_GELU_TANH (1) */
    uint32_t deepstack_count;       /* @148 0 */
    float    norm_eps;              /* @152 1.0e-6f */
    float    rope_theta;            /* @156 10000.0f */
    float    image_mean[3];         /* @160 {0.5f, 0.5f, 0.5f} */
    float    image_std[3];          /* @172 {0.5f, 0.5f, 0.5f} */
    uint32_t img_min_pixels;        /* @184 65536 */
    uint32_t img_max_pixels;        /* @188 16777216 */

    /* [192..255] Video bounds, special tokens & text M-RoPE contract */
    uint32_t vid_min_pixels;        /* @192 4096 */
    uint32_t vid_max_pixels;        /* @196 25165824 */
    uint32_t vision_start_token_id; /* @200 248053 */
    uint32_t vision_end_token_id;   /* @204 248054 */
    uint32_t image_token_id;        /* @208 248056 */
    uint32_t video_token_id;        /* @212 248057 */
    uint32_t mrope_section[3];      /* @216 {11, 11, 10} */
    uint32_t mrope_interleaved;     /* @228 1 (true: axis = pair % 3) */
    uint32_t text_rotary_dim;       /* @232 64 */
    uint32_t text_head_dim;         /* @236 256 */
    float    text_rope_theta;       /* @240 10000000.0f */
    uint32_t ple_image_token_id;    /* @244 248056 (PLE hashes directly) */
    uint32_t q8_block_size;         /* @248 32 */
    uint32_t reserved_hdr0;         /* @252 0 */

    /* [256..351] Provenance */
    char     model_name[64];        /* @256 NUL-terminated ASCII model ID */
    uint8_t  source_sha256[32];     /* @320 Optional SHA-256 of HF index/manifest */

    /* [352..4095] Zero-padded reserved area */
    uint8_t  reserved[3744];        /* @352..4095 MUST be zero */
} q4_vis_header_t;

Q4_VIS_STATIC_ASSERT(sizeof(q4_vis_header_t) == Q4_VIS_HEADER_BYTES,
                     "q4_vis_header_t must be exactly 4096 bytes");

/*
 * Tensor directory entry (64 bytes, tightly packed at `tensor_dir_off`).
 * Entries MUST be sorted in ascending `q4_vis_tensor_slot(tid, layer_id)` order
 * (0..332) so readers can index in O(1) after validating tid & layer_id.
 *
 * `dims[]` uses PyTorch / safetensors row-major order (outermost dim first,
 * innermost contiguous dim at `dims[ndims - 1]`). Unused entries `dims[ndims..4]`
 * MUST be 0.
 */
typedef struct q4_vis_tensor_desc_s {
    uint16_t tid;               /* @0   q4_vis_tid_t */
    uint16_t layer_id;          /* @2   0..26 for block tensors, 0xFFFF global */
    uint8_t  dtype;             /* @4   q4_vis_dtype_t */
    uint8_t  ndims;             /* @5   1..5 (5 for patch_embed.proj.weight) */
    uint16_t flags;             /* @6   Q4_VTFLAG_* bitmask */
    uint32_t dims[5];           /* @8   Row-major shape; trailing unused == 0 */
    uint32_t crc32;             /* @28  CRC32 of [file_offset .. +byte_size) */
    uint64_t file_offset;       /* @32  Absolute byte offset, % tensor_align == 0 */
    uint64_t byte_size;         /* @40  Exact payload byte length */
    uint64_t n_elems;           /* @48  Logical product dims[0] * ... * dims[ndims-1] */
    uint32_t row_stride_bytes;  /* @56  Byte stride per outer row (dims[0] slice) */
    uint32_t reserved;          /* @60  MUST be 0 */
} q4_vis_tensor_desc_t;

Q4_VIS_STATIC_ASSERT(sizeof(q4_vis_tensor_desc_t) == 64u,
                     "q4_vis_tensor_desc_t must be exactly 64 bytes");

/*
 * Standalone serialized image/video embedding record header ("Q4VE", 64 bytes),
 * immediately followed by `n_tokens * out_dim` elements of `dtype` (F32 or F16).
 * Used for offline golden parity tests (`tools/pack_vision.py` <-> `src/vision_enc.c`)
 * and cached visual embeddings without modifying q4_ipc.h.
 */
typedef struct q4_vis_emb_hdr_s {
    uint32_t magic;         /* @0   Q4_VIS_EMB_MAGIC ("Q4VE") */
    uint32_t version;       /* @4   Q4_VIS_VERSION */
    uint32_t dtype;         /* @8   Q4_VDT_F32 (0) or Q4_VDT_F16 (1) */
    uint32_t n_tokens;      /* @12  Merged visual token count M = nt * ny * nx */
    uint32_t grid_t;        /* @16  Temporal merged grid (1 for still image) */
    uint32_t grid_y;        /* @20  Merged height ny = resized_h / 32 */
    uint32_t grid_x;        /* @24  Merged width  nx = resized_w / 32 */
    uint32_t out_dim;       /* @28  2048 */
    uint32_t src_w;         /* @32  Original input width in pixels */
    uint32_t src_h;         /* @36  Original input height in pixels */
    uint32_t resized_w;     /* @40  Post-smart_resize width (multiple of 32) */
    uint32_t resized_h;     /* @44  Post-smart_resize height (multiple of 32) */
    uint32_t data_crc32;    /* @48  IEEE 802.3 CRC32 of following payload bytes */
    uint32_t flags;         /* @52  Reserved (0) */
    uint64_t data_bytes;    /* @56  Exact following payload byte length */
} q4_vis_emb_hdr_t;

Q4_VIS_STATIC_ASSERT(sizeof(q4_vis_emb_hdr_t) == 64u,
                     "q4_vis_emb_hdr_t must be exactly 64 bytes");

/* ============================================================================
 * 7. Inline pure-C11 helpers (zero libc dependencies)
 * ========================================================================== */

/* Round `v` up to a power-of-two `align` (align must be > 0 and power of 2). */
static inline uint64_t q4_vis_align_up_u64(uint64_t v, uint64_t align) {
    return (v + (align - 1ULL)) & ~(align - 1ULL);
}

/* Bytes required for one outer row of `row_elems` elements in `dtype`. */
static inline uint32_t q4_vis_row_bytes(uint32_t dtype, uint32_t row_elems) {
    switch (dtype) {
        case Q4_VDT_F32:
            return row_elems * 4u;
        case Q4_VDT_F16:
        case Q4_VDT_BF16:
            return row_elems * 2u;
        case Q4_VDT_Q8_0: {
            uint32_t nblk = (row_elems + (Q4_VIS_Q8_0_BLOCK_ELEMS - 1u))
                          / Q4_VIS_Q8_0_BLOCK_ELEMS;
            return nblk * Q4_VIS_Q8_0_BLOCK_BYTES;
        }
        case Q4_VDT_Q8_ROW: {
            uint32_t raw = 4u + row_elems;
            return (raw + (Q4_VIS_Q8_ROW_ALIGN - 1u)) & ~(Q4_VIS_Q8_ROW_ALIGN - 1u);
        }
        default:
            return 0u;
    }
}

/*
 * Canonical bijective slot index in [0..332] for (tid, layer_id):
 *   0..2       : front (tid 1..3, layer_id == 0xFFFF)
 *   3..326     : blocks (layer_id 0..26, tid 10..21) -> 3 + layer_id*12 + (tid-10)
 *   327..332   : merger (tid 30..35, layer_id == 0xFFFF)
 * Returns Q4_VIS_INVALID_SLOT (0xFFFF) if out of range.
 */
static inline uint16_t q4_vis_tensor_slot(uint16_t tid, uint16_t layer_id) {
    if (tid >= Q4_VTID_PATCH_EMBED_W && tid <= Q4_VTID_POS_EMBED_W) {
        if (layer_id != Q4_VIS_LAYER_GLOBAL) {
            return (uint16_t)Q4_VIS_INVALID_SLOT;
        }
        return (uint16_t)(tid - Q4_VTID_PATCH_EMBED_W);
    }
    if (tid >= Q4_VTID_BLK_NORM1_W && tid <= Q4_VTID_BLK_MLP_FC2_B) {
        if (layer_id >= Q4_VIS_DEPTH) {
            return (uint16_t)Q4_VIS_INVALID_SLOT;
        }
        return (uint16_t)(Q4_VIS_NUM_FRONT_TENSORS
                          + (uint32_t)layer_id * Q4_VIS_TENSORS_PER_BLOCK
                          + (uint32_t)(tid - Q4_VTID_BLK_NORM1_W));
    }
    if (tid >= Q4_VTID_MERGER_NORM_W && tid <= Q4_VTID_MERGER_FC2_B) {
        if (layer_id != Q4_VIS_LAYER_GLOBAL) {
            return (uint16_t)Q4_VIS_INVALID_SLOT;
        }
        return (uint16_t)(Q4_VIS_NUM_FRONT_TENSORS + Q4_VIS_NUM_BLOCK_TENSORS
                          + (uint32_t)(tid - Q4_VTID_MERGER_NORM_W));
    }
    return (uint16_t)Q4_VIS_INVALID_SLOT;
}

/*
 * Interleaved M-RoPE axis for Qwen4-35B-A3B text/MTP rotary pair index `pair`
 * in [0..31] (sections [11, 11, 10], mrope_interleaved = true):
 *   returns 0 for temporal (t): pairs 0, 3, 6, ..., 30 (11 pairs)
 *   returns 1 for height   (h): pairs 1, 4, 7, ..., 31 (11 pairs)
 *   returns 2 for width    (w): pairs 2, 5, 8, ..., 29 (10 pairs)
 */
static inline uint32_t q4_vis_mrope_axis(uint32_t pair) {
    return pair % 3u;
}

/*
 * 2x2 spatial-merge token coordinate mapping for patch index `t` in [0..pw*ph-1],
 * where `pw = resized_w / 16` (even), `nbx = pw / 2` (merged width nx).
 * Contiguous groups of 4 tokens (4*b + 0..3) form merged token `b` in row-major
 * 2x2 order: (0,0), (0,1), (1,0), (1,1).
 */
static inline void q4_vis_patch_xy(uint32_t t, uint32_t nbx,
                                   uint32_t *out_tx, uint32_t *out_ty) {
    uint32_t b = t >> 2;
    uint32_t r = t & 3u;
    *out_ty = ((b / nbx) << 1) | (r >> 1);
    *out_tx = ((b % nbx) << 1) | (r & 1u);
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_VISION_H */
