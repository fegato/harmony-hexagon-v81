/* SPDX-License-Identifier: Apache-2.0 */
/*
 * q4_format.h — Unified Binary Pack Format ABI (v1) for Qwen4-35B-A3B on Hexagon v81
 *
 * Strictly valid ISO C11 (zero external dependencies beyond <stdint.h>).
 * Binary-identical across LP64 ARM64 host (aarch64-linux-android35-clang) and
 * ILP32 Hexagon v81 cDSP (hexagon-clang -mv81 -mhvx -mhvx-length=128B -mhmx).
 *
 * Containers defined in this header:
 *   .q4rm ("Q4RM") - Unified trunk (+ optional embedded blk.40 MTP) container
 *                    supporting BOTH lossless repacked GGML GSQ-RCO (IQ & K-quants)
 *                    AND LUT-free planar Q4-RM11-HVX (W2/W3/W4/W6/Q8_G64 + FWHT)
 *                    with per-expert independent quant-type descriptors.
 *   .q4e  ("Q4EN" / "Q4E2") - 4KB-aligned O_DIRECT Engram / PLE n-gram embedding table
 *                             (v1 flat-row Q4EN; v2 4 KiB self-contained super-page Q4E2).
 *   .q4d  ("Q4DF") - DFlash2 parallel block-diffusion drafter + codebooks.
 *   .q4m  ("Q4MT") - Optional standalone MTP (blk.40) container.
 *   .q4t  ("Q4TK") - Zero-dependency binary Qwen4 BPE tokenizer container.
 *   .q4p  ("Q4PR") - Expert routing frequency profile (40 x 256).
 *
 * Endianness: little-endian only.
 * Spec doc:   docs/PACK_FORMAT_SPEC.md
 */

#ifndef Q4_FORMAT_H
#define Q4_FORMAT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define Q4_FMT_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define Q4_FMT_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* =========================================================================
 * Version, Magic Constants & Alignment Rules
 * ========================================================================= */

#define Q4_FORMAT_VERSION_MAJOR 1u
#define Q4_FORMAT_VERSION_MINOR 0u
#define Q4_FORMAT_VERSION       ((Q4_FORMAT_VERSION_MAJOR << 16) | Q4_FORMAT_VERSION_MINOR)

/* Little-endian 4-byte magic values */
#define Q4_MAGIC_RM         0x4D523451u /* "Q4RM" */
#define Q4_MAGIC_ENGRAM     0x4E453451u /* "Q4EN" (v1 flat-row .q4e) */
#define Q4_MAGIC_ENGRAM_P4K 0x32453451u /* "Q4E2" (v2 4 KiB super-page .q4e, fail-closed vs Q4EN) */
#define Q4_MAGIC_DFLASH2    0x46443451u /* "Q4DF" */
#define Q4_MAGIC_MTP        0x544D3451u /* "Q4MT" */
#define Q4_MAGIC_TOK        0x4B543451u /* "Q4TK" */
#define Q4_MAGIC_PROFILE    0x52503451u /* "Q4PR" */

#define Q4_ENGRAM_P4K_VERSION 0x00020000u /* Q4E2 v2.0 (matches ENGRAM_Q4E2_VERSION) */

#define Q4_ALIGN_HVX     128u   /* 1 Hexagon v81 HVX vector (1024 bits) */
#define Q4_ALIGN_BIAS    256u   /* HMX v73+/v81 bias=mxmem2 block */
#define Q4_ALIGN_CROTON  2048u  /* 1 HMX FP16 32x32 croton tile */
#define Q4_ALIGN_PAGE    4096u  /* UFS 4.1 O_DIRECT block size */

#define Q4_LAYER_GLOBAL  0xFFFFu
#define Q4_MAX_PLANES    6u     /* Max SoA sub-planes per dense tensor */
#define Q4_EXP_PLANES    5u     /* Max SoA sub-planes per expert matrix (IQ3_S = 5) */

/* =========================================================================
 * Canonical Qwen4-35B-A3B Geometry & Special Token Defaults
 * ========================================================================= */

#define Q4_TRUNK_LAYERS        40u
#define Q4_GDN_LAYERS          30u
#define Q4_QSA_LAYERS          10u
#define Q4_MTP_LAYER_ID        40u
#define Q4_NUM_EXPERTS         256u
#define Q4_TOP_K_EXPERTS       8u
#define Q4_HIDDEN_SIZE         2048u
#define Q4_EXPERT_INTER        512u
#define Q4_SHARED_INTER        512u
#define Q4_HC_STREAMS          4u
#define Q4_HC_LOWRANK          256u
#define Q4_VOCAB_SIZE          248320u

/* Gated DeltaNet defaults */
#define Q4_GDN_HEADS_K         16u
#define Q4_GDN_HEADS_V         32u
#define Q4_GDN_HEAD_DIM        128u
#define Q4_GDN_QKV_DIM         8192u  /* q:2048 + k:2048 + v:4096 */
#define Q4_GDN_GATE_DIM        4096u
#define Q4_GDN_CONV_KERNEL     4u

/* QSA Sparse Attention defaults */
#define Q4_QSA_HEADS_Q         16u
#define Q4_QSA_HEADS_KV        2u
#define Q4_QSA_HEAD_DIM        256u
#define Q4_QSA_ROTARY_DIM      64u
#define Q4_QSA_IDX_HEADS       4u
#define Q4_QSA_IDX_DIM         128u
#define Q4_QSA_IDX_BLOCK_RATIO 4u
#define Q4_QSA_TOP_K_TOKENS    2048u  /* 512 blocks of 4 */
#define Q4_QSA_LAYER_MASK_DEF  0x0000008888888888ULL /* layers 3,7,11,15,19,23,27,31,35,39 */

/* Layer-1 Engram / PLE defaults (64-bit odd multipliers: NEVER cast via float!) */
#define Q4_PLE_LAYER_ID        1u
#define Q4_PLE_MAX_NGRAM       3u
#define Q4_PLE_HEADS_PER_NGRAM 8u
#define Q4_PLE_TOTAL_HEADS     16u
#define Q4_PLE_ROW_DIM         128u
#define Q4_PLE_TOTAL_DIM       2048u  /* 16 * 128 */
#define Q4_PLE_ROWS_ACTIVE     160003086ULL
#define Q4_PLE_ROWS_PADDED     160003584ULL /* rounded to multiple of 512 (+498 pad rows) */
#define Q4_PLE_CONV_KERNEL     4u
#define Q4_PLE_CONV_DILATION   3u
#define Q4_PLE_CONV_HIST       9u     /* (kernel - 1) * dilation */
#define Q4_PLE_MULT_0          23703573157769ULL
#define Q4_PLE_MULT_1          20109073645365ULL
#define Q4_PLE_MULT_2          8052911324071ULL

/* DFlash2 defaults (RadixArk/Qwen4-35B-A3B-Dflash2) */
#define Q4_DF_LAYERS           5u
#define Q4_DF_HIDDEN_SIZE      2048u
#define Q4_DF_INTER_SIZE       6144u
#define Q4_DF_HEADS_Q          16u
#define Q4_DF_HEADS_KV         2u
#define Q4_DF_HEAD_DIM         128u
#define Q4_DF_ROTARY_DIM       128u
#define Q4_DF_SLIDING_WINDOW   2048u
#define Q4_DF_RING_SIZE        2064u
#define Q4_DF_BLOCK_SIZE       8u     /* 1 anchor + 7 draft masks */
#define Q4_DF_MAX_DRAFT        7u
#define Q4_DF_NUM_TAPS         5u
#define Q4_DF_CONV_KERNEL      2u
#define Q4_DF_CONV_GROUP_SIZE  16u
#define Q4_DF_SEL_RANK         256u
#define Q4_DF_SEL_TOP_K        16u

/* Qwen4 canonical special token IDs */
#define Q4_TOK_ENDOFTEXT       248044u /* Stop #2, PAD, PLE n-gram context reset */
#define Q4_TOK_IM_START        248045u /* <|im_start|> */
#define Q4_TOK_IM_END          248046u /* <|im_end|> (primary stop #1; does NOT reset PLE) */
#define Q4_TOK_VISION_START    248053u
#define Q4_TOK_VISION_END      248054u
#define Q4_TOK_VISION_PAD      248055u
#define Q4_TOK_IMAGE_PAD       248056u /* PLE multimodal placeholder */
#define Q4_TOK_VIDEO_PAD       248057u
#define Q4_TOK_TOOL_CALL_START 248058u
#define Q4_TOK_TOOL_CALL_END   248059u
#define Q4_TOK_TOOL_RESP_START 248066u
#define Q4_TOK_TOOL_RESP_END   248067u
#define Q4_TOK_THINK_START     248068u /* <think> */
#define Q4_TOK_THINK_END       248069u /* </think> */
#define Q4_TOK_AUDIO_START     248070u
#define Q4_TOK_AUDIO_END       248071u
#define Q4_TOK_AUDIO_PAD       248076u
#define Q4_TOK_DFLASH_MASK     248077u /* <|MASK|> */

/* Canonical balanced Rademacher FWHT-64/128 sign mask (popcount == 32 each).
 * Verified +0.98 dB on blk.0.hc_attn_up and +0.41 dB on blk.19.hc_ffn_up.
 * Bit i == 1 => multiply lane i by -1.0f before Sylvester H_B / sqrt(B). */
#define Q4_FWHT_SEED_CANONICAL 0x5134524Du /* "Q4RM" */
#define Q4_FWHT_SIGN_LO        0x9D36C6A3596AC534ULL /* lanes 0..63   (popcount=32) */
#define Q4_FWHT_SIGN_HI        0x6A953C5AC356995AULL /* lanes 64..127 (popcount=32) */

/* =========================================================================
 * Unified Quantization Type Enum (stored as uint16_t in structs)
 * ========================================================================= */

typedef enum q4_qtype_e {
    /* Uncompressed floats */
    Q4_QT_F32                = 0,  /* blk=1,   bytes=4   (32.00 bpw) */
    Q4_QT_F16                = 1,  /* blk=1,   bytes=2   (16.00 bpw) */
    Q4_QT_BF16               = 2,  /* blk=1,   bytes=2   (16.00 bpw) */

    /* GGML legacy & K-quant formats (lossless repacked via layout_mode) */
    Q4_QT_Q4_0               = 10, /* blk=32,  bytes=18  (4.5000 bpw) */
    Q4_QT_Q8_0               = 11, /* blk=32,  bytes=34  (8.5000 bpw) */
    Q4_QT_Q2_K               = 12, /* blk=256, bytes=84  (2.6250 bpw) */
    Q4_QT_Q3_K               = 13, /* blk=256, bytes=110 (3.4375 bpw) */
    Q4_QT_Q4_K               = 14, /* blk=256, bytes=144 (4.5000 bpw) */
    Q4_QT_Q5_K               = 15, /* blk=256, bytes=176 (5.5000 bpw) */
    Q4_QT_Q6_K               = 16, /* blk=256, bytes=210 (6.5625 bpw) */
    Q4_QT_Q8_K               = 17, /* blk=256, bytes=292 (9.1250 bpw) */

    /* GGML IQ codebook formats (used in GSQ-RCO IQ3_XXS) */
    Q4_QT_IQ1_S              = 20, /* blk=256, bytes=50  (1.5625 bpw) */
    Q4_QT_IQ1_M              = 21, /* blk=256, bytes=56  (1.7500 bpw) */
    Q4_QT_IQ2_XXS            = 22, /* blk=256, bytes=66  (2.0625 bpw) */
    Q4_QT_IQ2_XS             = 23, /* blk=256, bytes=74  (2.3125 bpw) */
    Q4_QT_IQ2_S              = 24, /* blk=256, bytes=82  (2.5625 bpw) */
    Q4_QT_IQ3_XXS            = 25, /* blk=256, bytes=98  (3.0625 bpw) */
    Q4_QT_IQ3_S              = 26, /* blk=256, bytes=110 (3.4375 bpw) */
    Q4_QT_IQ4_NL             = 27, /* blk=32,  bytes=18  (4.5000 bpw) */
    Q4_QT_IQ4_XS             = 28, /* blk=256, bytes=136 (4.2500 bpw) */

    /* Native LUT-free planar hardware formats (Q4-RM11-HVX; shared by NPU/GPU/SME) */
    Q4_QT_HVX_Q8_G64         = 40, /* blk=64,  bytes=66  (8.2500 bpw): i8[64] + fp16 d */
    Q4_QT_HVX_W6_G64         = 41, /* blk=64,  bytes=50  (6.2500 bpw): lo4[32] + hi2[16] + fp16 d */
    Q4_QT_HVX_W4_G64         = 42, /* blk=64,  bytes=34  (4.2500 bpw): q4[32] + fp16 d */
    Q4_QT_HVX_W3_G64         = 43, /* blk=64,  bytes=26  (3.2500 bpw): lo2[16] + hi1[8] + fp16 d */
    Q4_QT_HVX_W2_G64         = 44, /* blk=64,  bytes=18  (2.2500 bpw): q2[16] + fp16 d */
    Q4_QT_HVX_W4_G32         = 45, /* blk=32,  bytes=18  (4.5000 bpw): optional finer group */
    Q4_QT_HVX_W4_G128        = 46, /* blk=128, bytes=66  (4.1250 bpw): optional coarser group */
    Q4_QT_HVX_W2_TERNARY_G64 = 47, /* blk=64,  bytes=18  (2.2500 bpw): {-1,0,+1} 2b + fp16 d */
    Q4_QT_HVX_FP8_E4M3       = 48, /* blk=1,   bytes=1   (8.0000 bpw): v81 HMX FP8 / Engram */
    Q4_QT_HVX_W1_SIGN        = 49, /* blk=64,  bytes=8   (1.0000 bpw): 1-bit FWHT lm_head shortlist */

    /* Table-free tail-biting bitshift trellis codecs (Harmony v3, L=16, G=512, k=4..8 bits/pair;
     * bytes = 2 + 32*k per 512 weights [fp16 scale w/ scale_exp_bias=+7 + 4 circular 128w streams];
     * 32x512 Q4_LAYOUT_HVX_TRELLIS32 tile = 64 + 1024*k bytes; every 2048x512 matrix is 4KB-exact) */
    Q4_QT_FNT4_512           = 50, /* fnt-c2w16-v1,  blk=512, bytes=130 (2.03125 bpw) */
    Q4_QT_FNT5_512           = 51, /* fnt-c2w16-v1,  blk=512, bytes=162 (2.53125 bpw) */
    Q4_QT_FNT6_512           = 52, /* fnt-c2w16-v1,  blk=512, bytes=194 (3.03125 bpw) */
    Q4_QT_FNT7_512           = 53, /* fnt-c2w16-v1,  blk=512, bytes=226 (3.53125 bpw) */
    Q4_QT_FNT8_512           = 54, /* fnt-c2w16-v1,  blk=512, bytes=258 (4.03125 bpw) */
    Q4_QT_HVX_FNTI8_4_512    = 55, /* fnt-hvx-i8-v1, blk=512, bytes=130 (2.03125 bpw, s8 4-mpy + vrmpy) */
    Q4_QT_HVX_FNTI8_5_512    = 56, /* fnt-hvx-i8-v1, blk=512, bytes=162 (2.53125 bpw, s8 4-mpy + vrmpy) */
    Q4_QT_HVX_FNTI8_6_512    = 57, /* fnt-hvx-i8-v1, blk=512, bytes=194 (3.03125 bpw, s8 4-mpy + vrmpy) */
    Q4_QT_HVX_FNTI8_7_512    = 58, /* fnt-hvx-i8-v1, blk=512, bytes=226 (3.53125 bpw, s8 4-mpy + vrmpy) */
    Q4_QT_HVX_FNTI8_8_512    = 59, /* fnt-hvx-i8-v1, blk=512, bytes=258 (4.03125 bpw, s8 4-mpy + vrmpy) */

    /* Harmony Quant v4 — FITQ 1.0 zero-LUT direct-INT8 trellis codecs (16x16 tiles, L=32, V=4;
     * SyAv: t2/t2p5/t3; Q3 split w/ planar 2-bit fine words: t4. Morrowmake/fitq, Apache-2.0).
     * Stored in self-contained FTQ1 matrix blobs with Q4_LAYOUT_HVX_FITQ32 (512x16 super-tiles). */
    Q4_QT_HVX_FITQ_T2        = 60, /* SyAv, kS=8,      W=16 u32 (64 B/tile,  2,048 B/FITQ32), 2.0 bpw */
    Q4_QT_HVX_FITQ_T2P5      = 61, /* SyAv, kS=10,     W=20 u32 (80 B/tile,  2,560 B/FITQ32), 2.5 bpw */
    Q4_QT_HVX_FITQ_T3        = 62, /* SyAv, kS=12,     W=24 u32 (96 B/tile,  3,072 B/FITQ32), 3.0 bpw */
    Q4_QT_HVX_FITQ_T4        = 63, /* Q3,   kS=8c+8f,  W=32 u32 (128 B/tile, 4,096 B/FITQ32), 4.0 bpw */

    /* Harmony Quant v5 — Q4E2 4 KiB-super-page Engram / PLE formats (0% page straddle;
     * non-colliding IDs 70..72 matching ENGRAM_P4K_QT_* in hw_quant/engram/engram_page4k_ref.h) */
    Q4_QT_ENGRAM_P4K_I8       = 70, /* 31 rows/4K: int8[128] + fp16 scale (0.65% rel L2, 21.14 GB) */
    Q4_QT_ENGRAM_P4K_Q4_LLOYD = 71, /* 62 rows/4K: u4[128] Lloyd-Max + norm-restored fp16 scale (10.57 GB) */
    Q4_QT_ENGRAM_P4K_Q4_SYM   = 72, /* 62 rows/4K: u4[128] mid-riser (2q-15) + norm-restored fp16 scale */

    /* Harmony Quant v7 — FITQ 2.0.0 unified 15-code zero-LUT trellis ladder + plain8
     * (Morrowmake/fitq@v2.0.0, Apache-2.0 / CC-BY-4.0; 16x16 tiles, unconditional FP32 s_row,
     * block-128 dynamic A8. Contiguous non-colliding IDs 80..95: code_id = qt - 80).
     * Stored in self-contained FTQ2 matrix blobs with Q4_LAYOUT_HVX_FITQ2_32 (10). */
    Q4_QT_HVX_FITQ2_FQ0P5     = 80, /* V16_LIN,  V=16, L=32, kS_c=8,  f=0, W=4  (16 B/tile,  512 B/T32)  */
    Q4_QT_HVX_FITQ2_FQ0P75    = 81, /* V16_TERN, V=16, L=32, kS_c=12, f=0, W=6  (24 B/tile,  768 B/T32)  */
    Q4_QT_HVX_FITQ2_FQ1       = 82, /* U4_V8,    V=8,  L=32, kS_c=8,  f=0, W=8  (32 B/tile,  1024 B/T32) */
    Q4_QT_HVX_FITQ2_FQ1P25    = 83, /* Q2,       V=8,  L=32, kS_c=10, f=0, W=10 (40 B/tile,  1280 B/T32) */
    Q4_QT_HVX_FITQ2_FQ1P5     = 84, /* Q2,       V=8,  L=32, kS_c=12, f=0, W=12 (48 B/tile,  1536 B/T32) */
    Q4_QT_HVX_FITQ2_FQ1P75    = 85, /* Q2,       V=4,  L=32, kS_c=7,  f=0, W=14 (56 B/tile,  1792 B/T32) */
    Q4_QT_HVX_FITQ2_FQ2       = 86, /* Q3,       V=4,  L=32, kS_c=8,  f=0, W=16 (64 B/tile,  2048 B/T32) */
    Q4_QT_HVX_FITQ2_FQ2P5     = 87, /* Q3,       V=4,  L=32, kS_c=10, f=0, W=20 (80 B/tile,  2560 B/T32) */
    Q4_QT_HVX_FITQ2_FQ3       = 88, /* Q2+1f,    V=4,  L=32, kS_c=8,  f=1, W=24 (96 B/tile,  3072 B/T32) */
    Q4_QT_HVX_FITQ2_FQ3P5     = 89, /* Q2+2f,    V=4,  L=24, kS_c=6,  f=2, W=28 (112 B/tile, 3584 B/T32) */
    Q4_QT_HVX_FITQ2_FQ4       = 90, /* Q3+2f,    V=4,  L=32, kS_c=8,  f=2, W=32 (128 B/tile, 4096 B/T32) */
    Q4_QT_HVX_FITQ2_FQ4P5     = 91, /* Q3+2f,    V=4,  L=32, kS_c=10, f=2, W=36 (144 B/tile, 4608 B/T32) */
    Q4_QT_HVX_FITQ2_FQ5       = 92, /* Q3+3f,    V=4,  L=32, kS_c=8,  f=3, W=40 (160 B/tile, 5120 B/T32) */
    Q4_QT_HVX_FITQ2_FQ5P5     = 93, /* Q3+4f,    V=4,  L=24, kS_c=6,  f=4, W=44 (176 B/tile, 5632 B/T32) */
    Q4_QT_HVX_FITQ2_FQ6       = 94, /* Q4+4f,    V=4,  L=32, kS_c=8,  f=4, W=48 (192 B/tile, 6144 B/T32) */
    Q4_QT_HVX_FITQ2_PLAIN8    = 95, /* plain8,   raw u8[N,K] (q = u - 128) + unconditional FP32 s_row    */

    Q4_QT_NONE               = 0xFFFF
} q4_qtype_t;

/* Orthogonal memory layout mode (stored as uint8_t) */
typedef enum q4_layout_mode_e {
    Q4_LAYOUT_GGML_RAW      = 0,  /* Verbatim GGML AoS block stream */
    Q4_LAYOUT_HVX_PLANAR    = 1,  /* 128B-aligned SoA planar arrays (lossless for GGML; native for HVX_*) */
    Q4_LAYOUT_HMX_CROTON    = 2,  /* Pre-swizzled 2KB spatial-major HMX 32x32 croton tiles */
    Q4_LAYOUT_ROW_MAJOR     = 3,  /* Flat row-major dense floats [dims[1], dims[0]] */
    Q4_LAYOUT_HVX_SWIZZLED  = 4,  /* Offline register-bijected HVX/HMX pre-interleaved layout (see swizzle_id) */
    Q4_LAYOUT_HVX_TILE32    = 5,  /* Self-contained 32-row, 128B-chunked planar tiles [q_lo|(q_hi)|fp16 d] */
    Q4_LAYOUT_HVX_TRELLIS32 = 6,  /* 32-row lane-transposed 64-stream planar trellis tile [lo4|(hi_bits)|d[32]] */
    Q4_LAYOUT_HVX_FITQ32    = 7,  /* FITQ 1.0 FTQ1 128B header + 512x16 lane-transposed u32[W][32] super-tiles */
    /* IDs 8 (Q4_LAYOUT_HVX_P12) and 9 (Q4_LAYOUT_HVX_TILE128_W2) reserved by DSP internal headers */
    Q4_LAYOUT_HVX_FITQ2_32  = 10  /* FITQ 2.0 FTQ2 128B header + 512x16 lane-transposed u32[W][32] + FP32 s_row */
} q4_layout_mode_t;

/* Self-contained 128B header at offset 0 of each Q4_LAYOUT_HVX_FITQ32 matrix blob.
 * All section offsets are relative to the start of this header and 128B-aligned.
 * Super-tile array at tiles_off is laid out as u32[n_rows/512][n_cols/16][W_c][32] LE. */
#define Q4_FITQ_MAT_MAGIC       0x31515446u /* "FTQ1" little-endian */
#define Q4_FITQ_FLAG_IN_SIGNS   (1u << 0)   /* packed bitmask in_signs[n_cols/8] at insign_off */
#define Q4_FITQ_FLAG_OUT_SIGNS  (1u << 1)   /* packed bitmask out_signs[n_rows/8] at outsign_off */
#define Q4_FITQ_FLAG_POST_SV    (1u << 2)   /* closed-form post-LDLQ row-scale refit applied */

typedef struct q4_fitq_mat_hdr_s {
    uint32_t magic;        /* Q4_FITQ_MAT_MAGIC ("FTQ1") */
    uint16_t code_id;      /* 0=t2, 1=t2p5, 2=t3, 3=t4 */
    uint16_t flags;        /* Q4_FITQ_FLAG_* */
    uint16_t rot_in;       /* FWHT input block size (512; 0 or 1 = none) */
    uint16_t rot_out;      /* FWHT output block size (1 for gate/up, 128 for down) */
    uint32_t n_rows;       /* Multiple of 512 (512 for gate/up, 2048 for down) */
    uint32_t n_cols;       /* Multiple of 16 (2048 for gate/up, 512 for down) */
    float    unit_f32;     /* Normative FITQ scale unit (t2=0.018788149f, t4=0.12019884f) */
    int32_t  c256;         /* 32347 for SyAv (t2/t2p5/t3), 7296 for Q3 (t4) */
    uint32_t tiles_off;    /* 128B-aligned offset to FITQ_TILE32 u32 stream */
    uint32_t srow_off;     /* 128B-aligned offset to uint16_t s_row_f16[n_rows] */
    uint32_t insign_off;   /* 128B-aligned offset to uint8_t in_signs[n_cols/8] (0 if absent) */
    uint32_t outsign_off;  /* 128B-aligned offset to uint8_t out_signs[n_rows/8] (0 if absent) */
    uint8_t  reserved[84]; /* Zero-initialized (44 + 84 = 128 B exact) */
} q4_fitq_mat_hdr_t;
_Static_assert(sizeof(q4_fitq_mat_hdr_t) == 128, "q4_fitq_mat_hdr_t must be 128 bytes");

/* Self-contained 128B header at offset 0 of each Q4_LAYOUT_HVX_FITQ2_32 matrix blob.
 * Distinct magic ("FTQ2") and layout mode (10) keep FITQ 1.0 (FTQ1 / layout 7) 100% untouched.
 * All non-zero section offsets are relative to header offset 0, >= 128, and 128B-aligned.
 * Default super-tile stream (TILE_INMAJOR=0) is u32[r_bands][n_cols/16][W][32] LE, where
 * r_bands = (n_rows + 511) >> 9 (trailing lanes zero-padded if n_rows % 512 != 0).
 * For code_id == 15 (plain8), tiles_off points to flat row-major uint8_t[n_rows][n_cols]. */
#define Q4_FITQ2_MAT_MAGIC         0x32515446u /* "FTQ2" little-endian */
#define Q4_FITQ2_MAT_VERSION       2u
#define Q4_FITQ2_FLAG_IN_SIGNS     (1u << 0)   /* LSB-first uint32_t in_signs[ceil(n_cols/32)] at insign_off */
#define Q4_FITQ2_FLAG_OUT_SIGNS    (1u << 1)   /* LSB-first uint32_t out_signs[ceil(n_rows/32)] at outsign_off */
#define Q4_FITQ2_FLAG_SROW_FP32    (1u << 2)   /* Mandatory: s_row at srow_off is unconditional IEEE FP32[n_rows] */
#define Q4_FITQ2_FLAG_TILE_INMAJOR (1u << 3)   /* Super-tiles ordered [n_kt][r_bands][W][32] instead of [r_bands][n_kt][W][32] */
#define Q4_FITQ2_FLAG_SIGNED_I8    (1u << 4)   /* Informational: code requires q^0x80 for s8xs8 (fq5/fq5p5/fq6/plain8) */

typedef struct q4_fitq2_mat_hdr_s {
    uint32_t magic;         /* @0   Q4_FITQ2_MAT_MAGIC ("FTQ2") */
    uint16_t version;       /* @4   Q4_FITQ2_MAT_VERSION (2) */
    uint16_t code_id;       /* @6   0=fq0p5 .. 14=fq6, 15=plain8 (matches qt - Q4_QT_HVX_FITQ2_FQ0P5) */
    uint16_t flags;         /* @8   Q4_FITQ2_FLAG_* (Q4_FITQ2_FLAG_SROW_FP32 mandatory) */
    uint16_t a8_block_size; /* @10  Normative dynamic A8 block size: 128 default (0 = whole-token / A16) */
    uint16_t rot_in;        /* @12  Input Hadamard block size (1 = none, else pow2 dividing n_cols) */
    uint16_t rot_out;       /* @14  Output Hadamard block size (1 = none, else pow2 dividing n_rows) */
    uint32_t n_rows;        /* @16  Matrix rows N (positive multiple of 16) */
    uint32_t n_cols;        /* @20  Matrix cols K (positive multiple of 16) */
    float    unit_f32;      /* @24  Exact stored FP32 unit from fitq_manifest.json (1.0f for plain8) */
    float    centre_f32;    /* @28  Exact code mathematical centre (128.0f for plain8) */
    uint32_t tile_words;    /* @32  W u32 words per 16x16 tile (4..48; 64 for plain8) */
    uint32_t tiles_off;     /* @36  128B-aligned offset to FITQ2_TILE32 stream (or u8[N,K] for plain8) */
    uint32_t srow_off;      /* @40  128B-aligned offset to float s_row_f32[n_rows] (4 * n_rows B) */
    uint32_t insign_off;    /* @44  128B-aligned offset to in_signs bitmask (0 if absent) */
    uint32_t outsign_off;   /* @48  128B-aligned offset to out_signs bitmask (0 if absent) */
    uint32_t total_bytes;   /* @52  Total 128B-aligned blob byte size (0 = unspecified, else strict check) */
    uint8_t  reserved[72];  /* @56..127 Zero-initialized (56 + 72 = 128 B exact) */
} q4_fitq2_mat_hdr_t;
Q4_FMT_STATIC_ASSERT(sizeof(q4_fitq2_mat_hdr_t) == 128, "q4_fitq2_mat_hdr_t must be 128 bytes");

/* Offline register-bijection swizzle IDs (stored as uint8_t swizzle_id; 0 = none) */
typedef enum q4_swizzle_id_e {
    Q4_SWZ_NONE           = 0,
    Q4_SWZ_HMX_HF_32X32   = 1, /* 2KB spatial-major FP16 croton: 32*(r&~1) + 2*c + (r&1) */
    Q4_SWZ_HMX_U8I8_64C   = 2, /* Deep-HMX 64-channel int8 weight tile */
    Q4_SWZ_HMX_I4_2X      = 3, /* HMX weight.n:2x nibble tile */
    Q4_SWZ_HVX_VRMPY_4X   = 4, /* 4-row pre-interleaved HVX vrmpy register bijection */
    Q4_SWZ_HVX_TILE32     = 5  /* 32-row, 128B-chunked zero-vshuff planar tile (matches Q4_LAYOUT_HVX_TILE32) */
} q4_swizzle_id_t;

/* Scale audit summary record (32 bytes, Diamond v3 ScaleAuditStats; all-zero if unaudited) */
typedef struct q4_scale_audit_s {
    uint32_t nan_count;        /* Must be 0 for valid pack */
    uint32_t inf_count;        /* Must be 0 for valid pack */
    uint32_t overflow_count;   /* Scales clamped/saturated to FP16 max (65504) */
    uint32_t subnormal_count;  /* Subnormal FP16 scales (< 2^-14 = 6.1035e-5) */
    uint32_t zero_count;       /* Exactly-zero group scales (dead groups) */
    uint32_t flags;            /* Bit 0: audit populated; Bit 1: non-FTZ verified */
    float    min_abs_nonzero;  /* Smallest positive finite |d| before exp bias */
    float    max_abs_scale;    /* Largest finite |d| before exp bias */
} q4_scale_audit_t;

Q4_FMT_STATIC_ASSERT(sizeof(q4_scale_audit_t) == 32, "q4_scale_audit_t must be 32 bytes");

/* Scale element dtype override (stored as uint8_t; 0 = format default fp16) */
typedef enum q4_scale_dtype_e {
    Q4_SCALE_FP16 = 0,
    Q4_SCALE_BF16 = 1,
    Q4_SCALE_FP32 = 2,
    Q4_SCALE_E8M0 = 3
} q4_scale_dtype_t;

/* Grid reconstruction mode encoded in bits [3:0] of tensor/expert flags */
#define Q4_QMODE_MASK        0x0000000Fu
#define Q4_QMODE_DEFAULT     0x00000000u /* GGML native; or mid-riser (2q-(2^b-1))*d for HVX_W2..W6, q*d for Q8 */
#define Q4_QMODE_TWOS_COMP   0x00000001u /* (q - 2^(b-1)) * d */
#define Q4_QMODE_SYM_ZERO    0x00000002u /* signed symmetric including 0: -(2^(b-1)-1)..+(2^(b-1)-1) */
#define Q4_QMODE_AFFINE      0x00000003u /* q * d + z (extra fp16 zero-point plane) */

/* =========================================================================
 * Tensor, Expert & Model Feature Flags
 * ========================================================================= */

/* q4_rm_header_t.flags */
#define Q4_MODEL_FLAG_GDN_PAIR_GROUPED  (1u << 0) /* 0=tiled (v_h % 16, DEFAULT), 1=grouped (v_h / 2) */
#define Q4_MODEL_FLAG_HAS_MTP           (1u << 1) /* blk.40 embedded in this .q4rm */
#define Q4_MODEL_FLAG_HAS_TOKEN_EMBD    (1u << 2) /* token_embd.weight stored inside .q4rm (4KB-aligned rows) */
#define Q4_MODEL_FLAG_NORM_PLUS_ONE     (1u << 3) /* 0=GGUF pre-folded gamma (DEFAULT), 1=apply (1+w) */
#define Q4_MODEL_FLAG_SSM_A_NEGATED     (1u << 4) /* 1=ssm_a already negated (GGUF DEFAULT) */
#define Q4_MODEL_FLAG_MTP_HNORM_PER_STR (1u << 5) /* 0=flat 8192 RMSNorm (DEFAULT), 1=per-stream 2048 RMSNorm */
#define Q4_MODEL_FLAG_HAS_CRC32         (1u << 6) /* crc32 fields populated */
#define Q4_MODEL_FLAG_HAS_PROFILE_RANKS (1u << 7) /* expert freq_rank / freq_prob populated */
#define Q4_MODEL_FLAG_HAS_SPLIT_HC      (1u << 8) /* hc_*_down & hc_*_inject split into separate tensors */
#define Q4_MODEL_FLAG_HAS_SPLIT_QKVZ    (1u << 9) /* attn_qkv_gate split into GDN_QKV + GDN_GATE */
#define Q4_MODEL_FLAG_HAS_SPLIT_BA      (1u << 10)/* ssm_beta_alpha split into SSM_BETA + SSM_ALPHA */
#define Q4_MODEL_FLAG_HAS_SPLIT_EH      (1u << 11)/* nextn.eh_proj column-split into EH_PROJ_E + EH_PROJ_H */

/* q4_tensor_desc_t.flags (bits [3:0] reserved for Q4_QMODE_*) */
#define Q4_TFLAG_PAGE_ALIGNED           (1u << 4) /* file_offset & byte_size are 4096B aligned */
#define Q4_TFLAG_ODIRECT_STREAM         (1u << 5) /* intended for host O_DIRECT row read (e.g. token_embd) */
#define Q4_TFLAG_PROMOTED_F32           (1u << 6) /* e.g. blk.1.ple_conv1d promoted BF16/F16 -> F32 */
#define Q4_TFLAG_FWHT_SIGNS             (1u << 7) /* apply Rademacher signs (fwht_seed) before H_B */
#define Q4_TFLAG_TRANSPOSED_KN          (1u << 8) /* stored [K, N] instead of [N, K] */
#define Q4_TFLAG_NORM_PLUS_ONE          (1u << 9) /* per-tensor override: apply (1+w) */
#define Q4_TFLAG_FWHT_RUDIN_SHAPIRO     (1u << 10)/* Rudin-Shapiro-32/64 sign sequence */

/* q4_expert_desc_t.flags (bits [3:0] reserved for Q4_QMODE_*) */
#define Q4_EFLAG_FWHT_GATE_UP           (1u << 4) /* apply FWHT on K=2048 input of gate & up */
#define Q4_EFLAG_FWHT_DOWN              (1u << 5) /* apply FWHT on K=512 input of down */
#define Q4_EFLAG_FWHT_SIGNS             (1u << 6) /* apply Rademacher signs (fwht_seed) before H_B */
#define Q4_EFLAG_IS_MTP_EXPERT          (1u << 7) /* belongs to blk.40 MTP layer */
#define Q4_EFLAG_PIN_HINT               (1u << 8) /* hint to pin in hot RAM cache at startup */
#define Q4_EFLAG_FWHT_RUDIN_SHAPIRO     (1u << 9) /* Rudin-Shapiro sign sequence */
#define Q4_EFLAG_SWIZZLE_SHIFT          12u       /* bits [15:12] hold q4_swizzle_id_t (0=none) */
#define Q4_EFLAG_SWIZZLE_MASK           0x0000F000u

/* q4_dflash2_header_t.flags */
#define Q4_DF_FLAG_NORM_PLUS_ONE        (1u << 0) /* 0=direct gamma (RadixArk default), 1=(1+w) */
#define Q4_DF_FLAG_CODEBOOK_ODIRECT     (1u << 1) /* pred/succ codebooks 4KB-aligned for O_DIRECT */
#define Q4_DF_FLAG_HAS_DRAFT_VOCAB      (1u << 2) /* pruned draft vocab map tensor present */
#define Q4_DF_FLAG_HAS_EMBED_TOKENS     (1u << 3) /* embedded token table copy included */

/* DFlash2 tap_style */
#define Q4_DF_TAP_BLOCK_OUTPUT          0u /* post-FFN residual stream mean */
#define Q4_DF_TAP_BLOCK_INPUT           1u /* mixed buffer of layer (id + 1), RadixArk DEFAULT */

/* Memory region placement hints (q4_tensor_desc_t.region_hint) */
typedef enum q4_mem_hint_e {
    Q4_MHINT_DENSE        = 0, /* Resident cDSP RPCMEM dense weights */
    Q4_MHINT_LM_HEAD      = 1, /* output.weight (resident RPCMEM or GPU DMA-BUF) */
    Q4_MHINT_EMBD_ODIRECT = 2, /* token_embd.weight (4KB row O_DIRECT from UFS, 0 MB RAM) */
    Q4_MHINT_MTP_DENSE    = 3, /* blk.40 dense weights */
    Q4_MHINT_DFLASH2      = 4, /* DFlash2 transformer weights */
    Q4_MHINT_DF_CODEBOOK  = 5  /* DFlash2 candidate_selector pred/succ codebooks */
} q4_mem_hint_t;

/* =========================================================================
 * Dense Tensor ID Enum (O(1) lookup, zero strcmp on DSP)
 * Covers 100% of all 48 unique Qwen4-35B-A3B GGUF tensor suffixes + splits + DFlash2
 * ========================================================================= */

typedef enum q4_tensor_id_e {
    Q4_TID_INVALID = 0,

    /* Global trunk tensors (layer_id == Q4_LAYER_GLOBAL) */
    Q4_TID_TOKEN_EMBD          = 1,  /* token_embd.weight [2048, 248320] */
    Q4_TID_OUTPUT_LM_HEAD      = 2,  /* output.weight     [2048, 248320] */
    Q4_TID_OUTPUT_HC_NORM      = 3,  /* output_hc_norm.weight [8192] */
    Q4_TID_OUTPUT_HC_DOWN      = 4,  /* output_hc_down.weight [8192, 256] */
    Q4_TID_OUTPUT_HC_UP        = 5,  /* output_hc_up.weight   [256, 8192] */
    Q4_TID_LM_HEAD_1BIT        = 6,  /* optional 1-bit FWHT lm_head shortlist [2048, 248320] (63.6 MB) */
    Q4_TID_LM_HEAD_RNORM       = 7,  /* optional lm_head row L2 norms [248320] F16/F32 (485 KiB F16) */

    /* Hyper-Connections (layers 0..40) */
    Q4_TID_HC_ATTN_NORM        = 10, /* blk.L.hc_attn_norm.weight [8192] */
    Q4_TID_HC_ATTN_DOWN_INJECT = 11, /* blk.L.hc_attn_down_inject.weight [8192, 260] (fused) */
    Q4_TID_HC_ATTN_UP          = 12, /* blk.L.hc_attn_up.weight [256, 8192] */
    Q4_TID_HC_FFN_NORM         = 13, /* blk.L.hc_ffn_norm.weight [8192] */
    Q4_TID_HC_FFN_DOWN_INJECT  = 14, /* blk.L.hc_ffn_down_inject.weight [8192, 260] (fused) */
    Q4_TID_HC_FFN_UP           = 15, /* blk.L.hc_ffn_up.weight [256, 8192] */
    /* Optional split HC forms (e.g. down=W4, inject=Q8) */
    Q4_TID_HC_ATTN_DOWN        = 16, /* cols [0:256]   of hc_attn_down_inject [8192, 256] */
    Q4_TID_HC_ATTN_INJECT      = 17, /* cols [256:260] of hc_attn_down_inject [8192, 4]   */
    Q4_TID_HC_FFN_DOWN         = 18, /* cols [0:256]   of hc_ffn_down_inject  [8192, 256] */
    Q4_TID_HC_FFN_INJECT       = 19, /* cols [256:260] of hc_ffn_down_inject  [8192, 4]   */

    /* Gated DeltaNet token mixer (30 layers: L % 4 != 3) */
    Q4_TID_ATTN_QKV_GATE       = 20, /* blk.L.attn_qkv_gate.weight [2048, 12288] (qkv[0:8192]|z[8192:12288]) */
    Q4_TID_SSM_CONV1D          = 21, /* blk.L.ssm_conv1d.weight [4, 8192] */
    Q4_TID_SSM_BETA_ALPHA      = 22, /* blk.L.ssm_beta_alpha.weight [2048, 64] (beta[0:32]|alpha[32:64]) */
    Q4_TID_SSM_A               = 23, /* blk.L.ssm_a [32] (pre-negated F32) */
    Q4_TID_SSM_DT_BIAS         = 24, /* blk.L.ssm_dt.bias [32] (F32) */
    Q4_TID_SSM_NORM            = 25, /* blk.L.ssm_norm.weight [128] (F32) */
    Q4_TID_SSM_OUT             = 26, /* blk.L.ssm_out.weight [4096, 2048] */
    /* Optional split GDN forms */
    Q4_TID_GDN_QKV             = 27, /* [2048, 8192] */
    Q4_TID_GDN_GATE            = 28, /* [2048, 4096] */
    Q4_TID_SSM_BETA            = 29, /* [2048, 32] */
    Q4_TID_SSM_ALPHA           = 30, /* [2048, 32] */

    /* QSA Sparse Attention token mixer (10 trunk layers L % 4 == 3, plus MTP L == 40) */
    Q4_TID_ATTN_Q              = 40, /* blk.L.attn_q.weight [2048, 8192] (interleaved [16, 2, 256] Q|gate) */
    Q4_TID_ATTN_K              = 41, /* blk.L.attn_k.weight [2048, 512] */
    Q4_TID_ATTN_V              = 42, /* blk.L.attn_v.weight [2048, 512] */
    Q4_TID_ATTN_Q_NORM         = 43, /* blk.L.attn_q_norm.weight [256] */
    Q4_TID_ATTN_K_NORM         = 44, /* blk.L.attn_k_norm.weight [256] */
    Q4_TID_ATTN_OUTPUT         = 45, /* blk.L.attn_output.weight [4096, 2048] */
    Q4_TID_INDEXER_Q_PROJ      = 46, /* blk.L.indexer.q_proj.weight [2048, 512] */
    Q4_TID_INDEXER_K_PROJ      = 47, /* blk.L.indexer.k_proj.weight [2048, 128] */
    Q4_TID_INDEXER_Q_NORM      = 48, /* blk.L.indexer.q_norm.weight [128] */
    Q4_TID_INDEXER_K_NORM      = 49, /* blk.L.indexer.k_norm.weight [128] */
    Q4_TID_KV_V_CENTER         = 50, /* optional K8V4 per-channel V-cache center [512] F32 */

    /* Layer-1 Engram / PLE (layer_id == 1) */
    Q4_TID_PLE_KEY             = 60, /* blk.1.ple_key.weight [2048, 8192] */
    Q4_TID_PLE_VALUE           = 61, /* blk.1.ple_value.weight [2048, 2048] */
    Q4_TID_PLE_NORM_KEY        = 62, /* blk.1.ple_norm_key.weight [8192] */
    Q4_TID_PLE_NORM_QUERY      = 63, /* blk.1.ple_norm_query.weight [8192] */
    Q4_TID_PLE_CONV1D          = 64, /* blk.1.ple_conv1d.weight [4, 8192] (promoted to F32) */
    Q4_TID_PLE_NORM_CONV       = 65, /* blk.1.ple_norm_conv.weight [8192] */

    /* MoE Dense weights (layers 0..40; routed *_exps use q4_expert_desc_t!) */
    Q4_TID_FFN_GATE_INP        = 70, /* blk.L.ffn_gate_inp.weight [2048, 256] */
    Q4_TID_FFN_GATE_INP_SHEXP  = 71, /* blk.L.ffn_gate_inp_shexp.weight [2048] */
    Q4_TID_FFN_GATE_SHEXP      = 72, /* blk.L.ffn_gate_shexp.weight [2048, 512] */
    Q4_TID_FFN_UP_SHEXP        = 73, /* blk.L.ffn_up_shexp.weight [2048, 512] */
    Q4_TID_FFN_DOWN_SHEXP      = 74, /* blk.L.ffn_down_shexp.weight [512, 2048] */

    /* Dec 7, 2026 MTP block (layer_id == 40) */
    Q4_TID_NEXTN_ENORM         = 80, /* blk.40.nextn.enorm.weight [2048] */
    Q4_TID_NEXTN_HNORM         = 81, /* blk.40.nextn.hnorm.weight [8192] (flat 8192 default) */
    Q4_TID_NEXTN_EH_PROJ       = 82, /* blk.40.nextn.eh_proj.weight [4096, 2048] (fused, shared per stream) */
    Q4_TID_NEXTN_EH_PROJ_E     = 83, /* Optional column split [2048, 2048] (embd cols [0:2048]) */
    Q4_TID_NEXTN_EH_PROJ_H     = 84, /* Optional column split [2048, 2048] (hidden stream cols [2048:4096]) */
    Q4_TID_NEXTN_HC_HEAD_NORM  = 85, /* blk.40.nextn.hc_head_norm.weight [8192] */
    Q4_TID_NEXTN_HC_HEAD_DOWN  = 86, /* blk.40.nextn.hc_head_down.weight [8192, 256] */
    Q4_TID_NEXTN_HC_HEAD_UP    = 87, /* blk.40.nextn.hc_head_up.weight [256, 8192] */

    /* DFlash2 drafter tensors (.q4d container) */
    Q4_TID_DF_FC               = 100, /* fc.weight [10240, 2048] */
    Q4_TID_DF_HIDDEN_NORM      = 101, /* hidden_norm.weight [2048] */
    Q4_TID_DF_NORM             = 102, /* norm.weight [2048] */
    Q4_TID_DF_INPUT_LN         = 103, /* layers.L.input_layernorm.weight [2048] */
    Q4_TID_DF_POST_ATTN_LN     = 104, /* layers.L.post_attention_layernorm.weight [2048] */
    Q4_TID_DF_Q_PROJ           = 105, /* layers.L.self_attn.q_proj.weight [2048, 2048] */
    Q4_TID_DF_K_PROJ           = 106, /* layers.L.self_attn.k_proj.weight [2048, 256] */
    Q4_TID_DF_V_PROJ           = 107, /* layers.L.self_attn.v_proj.weight [2048, 256] */
    Q4_TID_DF_O_PROJ           = 108, /* layers.L.self_attn.o_proj.weight [2048, 2048] */
    Q4_TID_DF_Q_NORM           = 109, /* layers.L.self_attn.q_norm.weight [128] */
    Q4_TID_DF_K_NORM           = 110, /* layers.L.self_attn.k_norm.weight [128] */
    Q4_TID_DF_GATE_PROJ        = 111, /* layers.L.mlp.gate_proj.weight [2048, 6144] */
    Q4_TID_DF_UP_PROJ          = 112, /* layers.L.mlp.up_proj.weight [2048, 6144] */
    Q4_TID_DF_DOWN_PROJ        = 113, /* layers.L.mlp.down_proj.weight [6144, 2048] */
    Q4_TID_DF_ATTN_CONV_BASE   = 114, /* layers.L.attention_conv.base_kernel [2048, 2, 2] */
    Q4_TID_DF_ATTN_CONV_PROJ   = 115, /* layers.L.attention_conv.kernel_projection.weight [2048, 512] */
    Q4_TID_DF_MLP_CONV_BASE    = 116, /* layers.L.mlp_conv.base_kernel [2048, 2, 2] */
    Q4_TID_DF_MLP_CONV_PROJ    = 117, /* layers.L.mlp_conv.kernel_projection.weight [2048, 512] */
    Q4_TID_DF_SEL_HIDDEN_PROJ  = 118, /* candidate_selector.hidden_projection.weight [2048, 256] */
    Q4_TID_DF_SEL_PRED_CB      = 119, /* candidate_selector.predecessor_codebook [256, 248320] */
    Q4_TID_DF_SEL_SUCC_CB      = 120, /* candidate_selector.successor_codebook [256, 248320] */
    Q4_TID_DF_DRAFT_VOCAB_MAP  = 121, /* optional uint32_t[draft_vocab_size] -> target token id */
    Q4_TID_DF_EMBED_TOKENS     = 122, /* optional embed_tokens copy */

    Q4_TID_MAX                 = 255
} q4_tensor_id_t;

/* =========================================================================
 * Fixed-Size Descriptor Records (128 bytes each = 1 HVX vector)
 * ========================================================================= */

typedef struct q4_tensor_desc_s {
    uint64_t file_offset;                 /* Absolute file offset (128B or 4096B aligned) */
    uint64_t byte_size;                   /* Padded byte size in container */
    uint32_t dims[4];                     /* GGML order: dims[0]=K (innermost), dims[1]=N (rows) */
    uint32_t plane_off[Q4_MAX_PLANES];    /* Relative byte offsets of SoA planes (128B aligned) */
    uint32_t plane_size[Q4_MAX_PLANES];   /* Exact logical/padded byte sizes of SoA planes */
    uint32_t flags;                       /* Q4_TFLAG_* | (Q4_QMODE_* in bits [3:0]) */
    uint32_t fwht_seed;                   /* 0 = pure Hadamard; nonzero = Rademacher sign seed */
    uint32_t crc32;                       /* Optional IEEE CRC32 of [file_offset, +byte_size) */
    uint32_t region_hint;                 /* q4_mem_hint_t */
    uint16_t tensor_id;                   /* q4_tensor_id_t */
    uint16_t layer_id;                    /* 0..39 trunk, 40 MTP, 0..4 DF2, 0xFFFF global */
    uint16_t qtype;                       /* q4_qtype_t */
    uint16_t fwht_block_size;             /* 0 (none), 64, or 128 */
    uint8_t  layout_mode;                 /* q4_layout_mode_t */
    uint8_t  n_dims;                      /* 1..4 */
    uint8_t  n_planes;                    /* 1..6 */
    uint8_t  scale_dtype;                 /* q4_scale_dtype_t (0=fp16 default) */
    uint32_t group_size;                  /* Quant group size: 1, 32, 64, 128, or 256 */
    int8_t   scale_exp_bias;              /* Subnormal guard: stored d = true_d * 2^bias (0, +7, +8) */
    uint8_t  swizzle_id;                  /* q4_swizzle_id_t (0 = none) */
    uint8_t  reserved[14];                /* Must be zero */
} q4_tensor_desc_t;

Q4_FMT_STATIC_ASSERT(sizeof(q4_tensor_desc_t) == 128, "q4_tensor_desc_t must be 128 bytes");

/*
 * Per-expert descriptor record. Indexed directly as experts[layer * n_experts + expert_id].
 * Every single routed expert has independent gate/up/down quant types so both layer-uniform
 * GSQ-RCO AND per-expert Pareto-optimal Q4-RM11-HVX share ONE format and ONE loader!
 * file_offset and total_bytes are ALWAYS multiples of 4,096 B for single-call O_DIRECT reads.
 */
typedef struct q4_expert_desc_s {
    uint64_t file_offset;                     /* 4096B-aligned offset in .q4rm (or shard) */
    uint32_t total_bytes;                     /* 4096B-multiple O_DIRECT read length */
    uint32_t payload_bytes;                   /* Actual bytes used (<= total_bytes) */
    uint32_t gate_off;                        /* Relative to file_offset (128B aligned; 0) */
    uint32_t gate_bytes;                      /* gate [2048, 512] bytes */
    uint32_t up_off;                          /* Relative to file_offset (128B aligned) */
    uint32_t up_bytes;                        /* up   [2048, 512] bytes */
    uint32_t down_off;                        /* Relative to file_offset (128B aligned) */
    uint32_t down_bytes;                      /* down [512, 2048] bytes */
    uint32_t gate_plane_off[Q4_EXP_PLANES];   /* Relative to file_offset + gate_off */
    uint32_t up_plane_off[Q4_EXP_PLANES];     /* Relative to file_offset + up_off */
    uint32_t down_plane_off[Q4_EXP_PLANES];   /* Relative to file_offset + down_off */
    uint16_t gate_qtype;                      /* q4_qtype_t */
    uint16_t up_qtype;                        /* q4_qtype_t */
    uint16_t down_qtype;                      /* q4_qtype_t */
    uint16_t fwht_block_size;                 /* 0 (none), 32, 64, or 128 */
    uint8_t  layout_mode;                     /* q4_layout_mode_t (RAW or HVX_PLANAR) */
    int8_t   scale_exp_bias;                  /* Subnormal guard: stored d = true_d * 2^bias (0,+7,+8) */
    uint16_t freq_rank;                       /* 0 = hottest (from calibration profile) */
    uint32_t flags;                           /* Q4_EFLAG_* | (Q4_QMODE_* in bits [3:0]) */
    uint32_t fwht_seed;                       /* 0 = pure Hadamard; nonzero = Rademacher seed */
    float    freq_prob;                       /* Routing probability hint in [0, 1] */
    uint32_t crc32;                           /* Optional IEEE CRC32 of record */
} q4_expert_desc_t;

Q4_FMT_STATIC_ASSERT(sizeof(q4_expert_desc_t) == 128, "q4_expert_desc_t must be 128 bytes");

/* =========================================================================
 * Container 1: .q4rm ("Q4RM") — Unified Trunk (+ Optional MTP blk.40) Header
 * Exact size = 4,096 bytes (1 O_DIRECT page).
 * ========================================================================= */

typedef struct q4_rm_header_s {
    /* [0..31] Identification (32 B) */
    uint32_t magic;                /* Q4_MAGIC_RM ("Q4RM") */
    uint32_t version;              /* Q4_FORMAT_VERSION (0x00010000) */
    uint32_t header_bytes;         /* 4096 */
    uint32_t flags;                /* Q4_MODEL_FLAG_* */
    uint64_t total_file_bytes;     /* Full container size on disk */
    uint32_t header_crc32;         /* CRC32 of header with this field set to 0 */
    uint32_t default_layout_mode;  /* q4_layout_mode_t */

    /* [32..191] Core Model Geometry (160 B) */
    uint32_t n_layers;             /* 40 (trunk layers, excl. MTP) */
    uint32_t n_mtp_layers;         /* 0 or 1 (blk.40) */
    uint32_t hidden_size;          /* 2048 */
    uint32_t vocab_size;           /* 248320 */
    uint32_t n_experts;            /* 256 */
    uint32_t n_experts_used;       /* 8 */
    uint32_t expert_inter_size;    /* 512 */
    uint32_t shared_inter_size;    /* 512 */
    uint32_t hc_streams;           /* 4 */
    uint32_t hc_lowrank;           /* 256 */
    uint32_t gdn_heads_k;          /* 16 */
    uint32_t gdn_heads_v;          /* 32 */
    uint32_t gdn_head_dim;         /* 128 */
    uint32_t gdn_conv_kernel;      /* 4 */
    uint32_t qsa_heads_q;          /* 16 */
    uint32_t qsa_heads_kv;         /* 2 */
    uint32_t qsa_head_dim;         /* 256 */
    uint32_t qsa_rotary_dim;       /* 64 */
    uint32_t qsa_idx_heads;        /* 4 */
    uint32_t qsa_idx_dim;          /* 128 */
    uint32_t qsa_idx_block_ratio;  /* 4 */
    uint32_t qsa_top_k_tokens;     /* 2048 */
    uint32_t mrope_sections[4];    /* {11, 11, 10, 0} */
    uint32_t max_position_embd;    /* 262144 */
    uint32_t max_expert_bytes;     /* Largest q4_expert_desc_t.total_bytes (4KB multiple) */
    uint64_t qsa_layer_mask;       /* Bit L = 1 if layer L is QSA sparse attention */
    double   rope_theta;           /* 10000000.0 */
    float    rms_norm_eps;         /* 1e-6f */
    float    qsa_attn_scale;       /* 1.0f / sqrt(256.0f) = 0.0625f */
    float    router_scale;         /* 1.0f (reserved if checkpoint adds scaling) */
    float    avg_expert_bpw;       /* Informational average routed expert bits/weight */
    uint32_t pad_geom[4];          /* Reserved geometry padding (16 B) */

    /* [192..319] Directory & Segment Offsets (128 B) */
    uint64_t tensor_dir_off;       /* 4KB-aligned offset of q4_tensor_desc_t[tensor_count] */
    uint64_t tensor_count;         /* Number of dense tensor descriptors */
    uint64_t expert_dir_off;       /* 4KB-aligned offset of q4_expert_desc_t[expert_count] */
    uint64_t expert_count;         /* (n_layers + n_mtp_layers) * n_experts */
    uint64_t meta_json_off;        /* Optional UTF-8 JSON provenance blob (0 if absent) */
    uint64_t meta_json_bytes;      /* Length of meta JSON blob */
    uint64_t dense_data_off;       /* 4KB-aligned start of resident dense trunk tensors */
    uint64_t dense_data_bytes;     /* Total resident dense trunk bytes (excl. lm_head/embd) */
    uint64_t lm_head_data_off;     /* 4KB-aligned start of output.weight */
    uint64_t lm_head_data_bytes;   /* Bytes of output.weight */
    uint64_t embd_data_off;        /* 4KB-aligned start of token_embd.weight (0 if external) */
    uint64_t embd_data_bytes;      /* Bytes of token_embd.weight */
    uint64_t expert_data_off;      /* 4KB-aligned start of trunk routed experts */
    uint64_t expert_data_bytes;    /* Total bytes of trunk routed experts */
    uint64_t mtp_data_off;         /* 4KB-aligned start of blk.40 MTP region (0 if absent) */
    uint64_t mtp_data_bytes;       /* Total bytes of blk.40 MTP region */

    /* [320..655] Embedded PLE / Engram Hash Parameters (336 B) */
    uint32_t ple_layer_id;         /* 1 */
    uint32_t ple_max_ngram;        /* 3 */
    uint32_t ple_heads_per_ngram;  /* 8 */
    uint32_t ple_row_dim;          /* 128 */
    uint32_t ple_conv_kernel;      /* 4 */
    uint32_t ple_conv_dilation;    /* 3 */
    uint32_t ple_eos_token_id;     /* 248044 */
    uint32_t ple_image_token_id;   /* 248056 */
    uint64_t ple_rows_active;      /* 160003086 */
    uint64_t ple_rows_padded;      /* 160003584 */
    uint64_t ple_multipliers[4];   /* [0..2] = {23703573157769, 20109073645365, 8052911324071}, [3]=0 */
    uint64_t ple_head_vocab[16];   /* 16 consecutive primes >= 10,000,000 */
    uint64_t ple_head_offsets[16]; /* Prefix sum of ple_head_vocab */

    /* [656..879] Provenance Strings & Checksum (224 B) */
    char     model_name[128];      /* Null-terminated UTF-8, e.g. "Qwen4-35B-A3B" */
    char     quant_profile[64];    /* e.g. "GSQ-RCO-IQ3_XXS" or "Q4-RM11-HVX-A-fast" */
    uint8_t  source_sha256[32];    /* SHA-256 of source checkpoint or allocation file */

    /* [880..911] Optional global ScaleAuditStats (32 B; zero if unaudited) */
    q4_scale_audit_t scale_audit;

    /* [912..4095] Reserved zero-padded tail to exact 4,096 B page */
    uint8_t  reserved[4096 - 912];
} q4_rm_header_t;

Q4_FMT_STATIC_ASSERT(sizeof(q4_rm_header_t) == 4096, "q4_rm_header_t must be 4096 bytes");

/* =========================================================================
 * Container 2: .q4e ("Q4EN") — 4KB-Aligned O_DIRECT Engram Table Header
 * Row 0 begins at file offset data_offset (4,096 B — fixes GGUF's 192 B offset!).
 * ========================================================================= */

typedef struct q4_engram_header_s {
    /* [0..31] Identification (32 B) */
    uint32_t magic;                /* Q4_MAGIC_ENGRAM ("Q4EN") */
    uint32_t version;              /* Q4_FORMAT_VERSION */
    uint32_t header_bytes;         /* 4096 */
    uint32_t flags;                /* Reserved (0) */
    uint64_t total_file_bytes;     /* data_offset + n_rows_padded * row_bytes (4KB padded) */
    uint32_t header_crc32;         /* CRC32 with this field = 0 */
    uint32_t qtype;                /* BF16 (2), Q8_0 (11), IQ4_NL (27), Q4_0 (10), HVX_* */

    /* [32..95] Table Layout (64 B) */
    uint64_t data_offset;          /* 4096 (always multiple of 4096 for O_DIRECT) */
    uint64_t payload_bytes;        /* n_rows_padded * row_bytes */
    uint64_t n_rows_active;        /* 160003086 */
    uint64_t n_rows_padded;        /* 160003584 */
    uint32_t row_dim;              /* 128 */
    uint32_t row_bytes;            /* 256 (BF16), 136 (Q8_0), 72 (IQ4_NL/Q4_0), 132 (HVX_Q8_G64) */
    uint32_t rows_per_page;        /* 16 for BF16 (4096 / 256); 0 if row_bytes doesn't divide 4096 */
    uint32_t layer_id;             /* 1 */
    uint32_t max_ngram;            /* 3 */
    uint32_t heads_per_ngram;      /* 8 */
    uint32_t eos_token_id;         /* 248044 */
    uint32_t image_token_id;       /* 248056 */

    /* [96..383] Exact 64-bit Hash Tables (288 B) */
    uint64_t multipliers[4];       /* {23703573157769, 20109073645365, 8052911324071, 0} */
    uint64_t head_vocab[16];       /* 16 consecutive primes >= 10,000,000 */
    uint64_t head_offsets[16];     /* Prefix sum of head_vocab */

    /* [384..479] Provenance (96 B) */
    char     source_name[64];      /* e.g. "Qwen4-35B-A3B-engram-BF16" */
    uint8_t  payload_sha256[32];   /* Verified SHA-256 of raw payload bytes */

    /* [480..4095] Optional global scale (e.g. FP8 E4M3 fixed absmax) + pad to 4,096 B */
    float    global_scale;         /* 0.0f or 1.0f = unused; else multiplier for FP8_E4M3 */
    uint8_t  reserved[4096 - 484];
} q4_engram_header_t;

Q4_FMT_STATIC_ASSERT(sizeof(q4_engram_header_t) == 4096, "q4_engram_header_t must be 4096 bytes");

/* =========================================================================
 * Container 2b: .q4e ("Q4E2" v2.0) — 4 KiB Super-Page O_DIRECT Engram Table
 *
 * Self-contained 4,096 B UFS 4.1 O_DIRECT super-pages (0% page straddle,
 * 1 IOPS fetches row data + FP16 scale together).
 *   - Q4_QT_ENGRAM_P4K_I8       (70): 31 rows/page (128B-aligned int8[128] + fp16 scale)
 *   - Q4_QT_ENGRAM_P4K_Q4_LLOYD (71): 62 rows/page (64B-aligned u4[128] + norm-restored fp16 scale)
 *   - Q4_QT_ENGRAM_P4K_Q4_SYM   (72): 62 rows/page (64B-aligned u4[128] mid-riser + fp16 scale)
 *
 * Wire layout of q4_engram_q4e2_header_t matches q4_engram_page4k_header_t in
 * hw_quant/engram/engram_page4k_ref.h byte-for-byte (distinct C tag/typedef avoids
 * redefinition when both headers are included in either order). Bytes [0..483]
 * match q4_engram_header_t (Q4EN) 1:1; distinct magic "Q4E2" + version 0x00020000
 * ensure legacy Q4E1 flat-row readers fail closed.
 * ========================================================================= */

#define Q4_ENGRAM_P4K_PAGE_BYTES         4096u
#define Q4_ENGRAM_P4K_ROW_DIM            128u
#define Q4_ENGRAM_P4K_SCALE_FLOOR        6.103515625e-5f /* 2^-14: exact IEEE FP16 min normal */

#define Q4_ENGRAM_P4K_I8_ROWS            31u
#define Q4_ENGRAM_P4K_I8_ROW_BYTES       128u
#define Q4_ENGRAM_P4K_I8_DATA_OFFSET     0u
#define Q4_ENGRAM_P4K_I8_DATA_BYTES      3968u /* 31 * 128 */
#define Q4_ENGRAM_P4K_I8_SCALE_OFFSET    3968u
#define Q4_ENGRAM_P4K_I8_SCALE_BYTES     62u   /* 31 * 2 */
#define Q4_ENGRAM_P4K_I8_TRAILER_OFFSET  4030u
#define Q4_ENGRAM_P4K_I8_TRAILER_BYTES   66u   /* 3968 + 62 + 66 == 4096 */

#define Q4_ENGRAM_P4K_Q4_ROWS            62u
#define Q4_ENGRAM_P4K_Q4_ROW_BYTES       64u
#define Q4_ENGRAM_P4K_Q4_DATA_OFFSET     0u
#define Q4_ENGRAM_P4K_Q4_DATA_BYTES      3968u /* 62 * 64 */
#define Q4_ENGRAM_P4K_Q4_SCALE_OFFSET    3968u
#define Q4_ENGRAM_P4K_Q4_SCALE_BYTES     124u  /* 62 * 2 */
#define Q4_ENGRAM_P4K_Q4_TRAILER_OFFSET  4092u
#define Q4_ENGRAM_P4K_Q4_TRAILER_BYTES   4u    /* 3968 + 124 + 4 == 4096 */

/* Header flags (q4_engram_q4e2_header_t.flags) */
#define Q4_ENGRAM_Q4E2_FLAG_PAGE_CRC32   (1u << 0) /* Bytes [4092..4095] of each 4K page hold IEEE CRC32([0..4091]) */
#define Q4_ENGRAM_Q4E2_FLAG_HAS_SHA256   (1u << 1) /* payload_sha256[32] populated and verified */

/* Quantization audit flags (q4_engram_q4e2_header_t.quant_flags) */
#define Q4_ENGRAM_P4K_QFLAG_NORM_RESTORE  (1u << 0) /* Per-row L2 norm restoration applied */
#define Q4_ENGRAM_P4K_QFLAG_SCALE_FLOOR_N (1u << 1) /* Nonzero tiny scales clamped >= 2^-14 (0 subnormals) */
#define Q4_ENGRAM_P4K_QFLAG_SUBNORMAL_OK  (1u << 2) /* Subnormal IEEE FP16 scales allowed (non-FTZ decode required) */

typedef struct q4_engram_q4e2_header_s {
    /* [0..31] Identification (32 B) */
    uint32_t magic;                 /* Q4_MAGIC_ENGRAM_P4K ("Q4E2") */
    uint32_t version;               /* Q4_ENGRAM_P4K_VERSION (0x00020000) */
    uint32_t header_bytes;          /* 4096 */
    uint32_t flags;                 /* Q4_ENGRAM_Q4E2_FLAG_* */
    uint64_t total_file_bytes;      /* data_offset + payload_bytes (multiple of 4096) */
    uint32_t header_crc32;          /* IEEE CRC32 over [0..4095] with this field zeroed */
    uint32_t qtype;                 /* Q4_QT_ENGRAM_P4K_I8 (70), Q4_LLOYD (71), or Q4_SYM (72) */

    /* [32..95] Table Layout (64 B) */
    uint64_t data_offset;           /* 4096 (always multiple of 4096 for O_DIRECT) */
    uint64_t payload_bytes;         /* n_pages * 4096 */
    uint64_t n_rows_active;         /* e.g. 160003086 */
    uint64_t n_rows_padded;         /* n_pages * rows_per_page */
    uint32_t row_dim;               /* 128 */
    uint32_t row_bytes;             /* 128 (I8) or 64 (Q4): packed data bytes/row (scale in page scale region) */
    uint32_t rows_per_page;         /* 31 (I8) or 62 (Q4) */
    uint32_t layer_id;              /* 1 */
    uint32_t max_ngram;             /* 3 */
    uint32_t heads_per_ngram;       /* 8 */
    uint32_t eos_token_id;          /* 248044 */
    uint32_t image_token_id;        /* 248056 */

    /* [96..383] Exact 64-bit Hash Tables (288 B) */
    uint64_t multipliers[4];        /* {23703573157769, 20109073645365, 8052911324071, 0} */
    uint64_t head_vocab[16];        /* 16 consecutive primes >= 10,000,000 */
    uint64_t head_offsets[16];      /* Prefix sum of head_vocab */

    /* [384..479] Provenance (96 B) */
    char     source_name[64];       /* Null-terminated source tag (no local paths) */
    uint8_t  payload_sha256[32];    /* SHA-256 of raw payload bytes [data_offset .. total_file_bytes) */

    /* [480..483] Legacy compatibility field (4 B) */
    float    global_scale;          /* 0.0f = unused (per-row FP16 scales live in page scale region) */

    /* [484..543] Q4E2 Super-Page Geometry & Scale Audit Extension (60 B, naturally aligned) */
    uint32_t page_bytes;            /* 4096 */
    uint64_t n_pages;               /* ceil(n_rows_active / rows_per_page) */
    uint32_t data_region_offset;    /* 0 (128B aligned) */
    uint32_t data_region_bytes;     /* 3968 */
    uint32_t scale_region_offset;   /* 3968 */
    uint32_t scale_region_bytes;    /* 62 (I8) or 124 (Q4) */
    uint32_t trailer_offset;        /* 4030 (I8) or 4092 (Q4) */
    uint32_t trailer_bytes;         /* 66 (I8) or 4 (Q4) */
    uint32_t quant_flags;           /* Q4_ENGRAM_P4K_QFLAG_* */
    uint32_t scale_audit_nan_inf;   /* MUST be 0 */
    uint32_t scale_audit_subnormal; /* 0 when Q4_ENGRAM_P4K_QFLAG_SCALE_FLOOR_N is set */
    uint32_t scale_audit_zero;      /* Count of exact-zero active rows */
    float    scale_audit_min_nz;    /* Minimum nonzero FP16 scale value across active rows */
    float    scale_audit_max;       /* Maximum FP16 scale value across active rows */

    /* [544..607] Optional 16-Level Codebook (64 B; populated for Q4_LLOYD, zeroed otherwise) */
    float    lut16[16];

    /* [608..4095] Zero-filled reserved pad (3,488 B) */
    uint8_t  reserved[4096 - 608];
} q4_engram_q4e2_header_t;

Q4_FMT_STATIC_ASSERT(sizeof(q4_engram_q4e2_header_t) == 4096, "q4_engram_q4e2_header_t must be 4096 bytes");

/* Self-contained 4,096 B O_DIRECT super-page for Q4_QT_ENGRAM_P4K_I8 (70) */
typedef struct q4_engram_page4k_i8_s {
    int8_t   q[Q4_ENGRAM_P4K_I8_ROWS][Q4_ENGRAM_P4K_ROW_DIM]; /* [0 .. 3967]    3,968 B: slot s @ s * 128 B */
    uint16_t scale_f16[Q4_ENGRAM_P4K_I8_ROWS];                /* [3968 .. 4029]    62 B: IEEE FP16 scale    */
    uint8_t  pad[62];                                         /* [4030 .. 4091]    62 B: MUST be zero       */
    uint32_t page_crc32;                                      /* [4092 .. 4095]     4 B: optional CRC32     */
} q4_engram_page4k_i8_t;

Q4_FMT_STATIC_ASSERT(sizeof(q4_engram_page4k_i8_t) == 4096, "q4_engram_page4k_i8_t must be 4096 bytes");

/* Self-contained 4,096 B O_DIRECT super-page for Q4_QT_ENGRAM_P4K_Q4_LLOYD (71) / Q4_SYM (72) */
typedef struct q4_engram_page4k_q4_s {
    uint8_t  q[Q4_ENGRAM_P4K_Q4_ROWS][Q4_ENGRAM_P4K_Q4_ROW_BYTES]; /* [0 .. 3967]    3,968 B: slot s @ s * 64 B */
    uint16_t scale_f16[Q4_ENGRAM_P4K_Q4_ROWS];                     /* [3968 .. 4091]   124 B: IEEE FP16 scale   */
    uint32_t page_crc32;                                           /* [4092 .. 4095]     4 B: optional CRC32    */
} q4_engram_page4k_q4_t;

Q4_FMT_STATIC_ASSERT(sizeof(q4_engram_page4k_q4_t) == 4096, "q4_engram_page4k_q4_t must be 4096 bytes");

/* =========================================================================
 * Container 3: .q4d ("Q4DF") — DFlash2 Parallel Block-Diffusion Drafter
 * ========================================================================= */

typedef struct q4_dflash2_header_s {
    /* [0..31] Identification (32 B) */
    uint32_t magic;                /* Q4_MAGIC_DFLASH2 ("Q4DF") */
    uint32_t version;              /* Q4_FORMAT_VERSION */
    uint32_t header_bytes;         /* 4096 */
    uint32_t flags;                /* Q4_DF_FLAG_* */
    uint64_t total_file_bytes;
    uint32_t header_crc32;
    uint32_t default_layout_mode;

    /* [32..191] DFlash2 Geometry (160 B) */
    uint32_t n_layers;             /* 5 */
    uint32_t hidden_size;          /* 2048 */
    uint32_t intermediate_size;    /* 6144 */
    uint32_t n_heads_q;            /* 16 */
    uint32_t n_heads_kv;           /* 2 */
    uint32_t head_dim;             /* 128 */
    uint32_t rotary_dim;           /* 128 (full NeoX RoPE, partial_rotary_factor=1.0) */
    uint32_t sliding_window;       /* 2048 */
    uint32_t ring_capacity;        /* 2064 */
    uint32_t block_size;           /* 8 (1 anchor + 7 mask tokens) */
    uint32_t n_draft_tokens;       /* 7 */
    uint32_t vocab_size;           /* 248320 */
    uint32_t draft_vocab_size;     /* 248320 (or pruned subset if Q4_DF_FLAG_HAS_DRAFT_VOCAB) */
    uint32_t mask_token_id;        /* 248077 */
    uint32_t conv_kernel_size;     /* 2 */
    uint32_t conv_group_size;      /* 16 (groups = 128, dyn_stride = 512) */
    uint32_t selector_rank;        /* 256 */
    uint32_t selector_top_k;       /* 16 */
    uint32_t n_target_layers;      /* 5 */
    uint32_t tap_style;            /* Q4_DF_TAP_BLOCK_INPUT (1) -> capture layer id+1 mixed */
    uint32_t target_layer_ids[8];  /* {19, 23, 27, 31, 35, 0, 0, 0} */
    uint32_t mrope_sections[4];    /* {0, 0, 0, 0} for 1D NeoX RoPE */
    double   rope_theta;           /* 10000000.0 */
    float    rms_norm_eps;         /* 1e-6f */
    float    attn_scale;           /* 1.0f / sqrt(128.0f) = 0.0883883476f */
    float    output_multiplier;    /* 1.0f */
    uint32_t pad_geom[3];

    /* [192..279] Directory & Fast Codebook Offsets (88 B) */
    uint64_t tensor_dir_off;       /* 4KB-aligned offset of q4_tensor_desc_t[tensor_count] */
    uint64_t tensor_count;         /* Typically 81 */
    uint64_t transformer_data_off; /* 4KB-aligned resident transformer + projection weights */
    uint64_t transformer_data_bytes;
    uint64_t codebook_pred_off;    /* 4KB-aligned predecessor_codebook [256, vocab] */
    uint64_t codebook_pred_bytes;
    uint64_t codebook_succ_off;    /* 4KB-aligned successor_codebook [256, vocab] */
    uint64_t codebook_succ_bytes;
    uint32_t codebook_qtype;       /* BF16 (2), Q8_0 (11), Q4_0 (10), HVX_W4_G64 (42), etc. */
    uint32_t codebook_row_bytes;   /* Bytes per vocab row of 256 dims */
    uint64_t meta_json_off;
    uint64_t meta_json_bytes;

    /* [280..503] Provenance (224 B) */
    char     model_name[128];      /* "Qwen4-35B-A3B-Dflash2" */
    char     quant_profile[64];
    uint8_t  source_sha256[32];

    /* [504..535] Optional global ScaleAuditStats (32 B; zero if unaudited) */
    q4_scale_audit_t scale_audit;

    /* [536..4095] Pad to 4,096 B */
    uint8_t  reserved[4096 - 536];
} q4_dflash2_header_t;

Q4_FMT_STATIC_ASSERT(sizeof(q4_dflash2_header_t) == 4096, "q4_dflash2_header_t must be 4096 bytes");

/* =========================================================================
 * Container 4: .q4m ("Q4MT") — Optional Standalone MTP (blk.40) Container
 * ========================================================================= */

typedef struct q4_mtp_header_s {
    uint32_t magic;                /* Q4_MAGIC_MTP ("Q4MT") */
    uint32_t version;              /* Q4_FORMAT_VERSION */
    uint32_t header_bytes;         /* 4096 */
    uint32_t flags;                /* Subset of Q4_MODEL_FLAG_* (e.g. MTP_HNORM_PER_STR) */
    uint64_t total_file_bytes;
    uint32_t header_crc32;
    uint32_t layer_id;             /* 40 */
    uint32_t hidden_size;          /* 2048 */
    uint32_t hc_streams;           /* 4 */
    uint32_t n_experts;            /* 256 */
    uint32_t n_experts_used;       /* 8 */
    uint32_t expert_inter_size;    /* 512 */
    uint32_t max_expert_bytes;     /* 4KB multiple (e.g. 1,769,472 for Q4_K) */
    uint64_t tensor_dir_off;       /* q4_tensor_desc_t[tensor_count] */
    uint64_t tensor_count;         /* 27 dense tensors (30 total minus 3 *_exps) */
    uint64_t expert_dir_off;       /* q4_expert_desc_t[256] */
    uint64_t expert_count;         /* 256 */
    uint64_t dense_data_off;
    uint64_t dense_data_bytes;
    uint64_t expert_data_off;
    uint64_t expert_data_bytes;
    char     quant_profile[64];
    uint8_t  source_sha256[32];
    uint8_t  reserved[4096 - 216];
} q4_mtp_header_t;

Q4_FMT_STATIC_ASSERT(sizeof(q4_mtp_header_t) == 4096, "q4_mtp_header_t must be 4096 bytes");

/* =========================================================================
 * Container 5: .q4t ("Q4TK") — Binary Zero-Dependency Qwen4 BPE Tokenizer
 * ========================================================================= */

/* Token type flags stored in token_types[vocab_size] */
#define Q4_TOK_TYPE_NORMAL     1u
#define Q4_TOK_TYPE_UNKNOWN    2u
#define Q4_TOK_TYPE_CONTROL    3u /* Special/control token (guarded by allow_special) */
#define Q4_TOK_TYPE_USER_DEF   4u
#define Q4_TOK_TYPE_UNUSED     5u
#define Q4_TOK_TYPE_BYTE       6u

typedef struct q4_tok_header_s {
    /* [0..31] */
    uint32_t magic;                /* Q4_MAGIC_TOK ("Q4TK") */
    uint32_t version;              /* Q4_FORMAT_VERSION */
    uint32_t header_bytes;         /* 4096 */
    uint32_t flags;                /* Bit 0: byte-level GPT-2/Qwen2 BPE */
    uint64_t total_file_bytes;
    uint32_t header_crc32;
    uint32_t pre_tokenizer_id;     /* 1 = qwen2/qwen4 regex */

    /* [32..143] Table offsets (112 B) */
    uint32_t vocab_size;           /* 248320 */
    uint32_t n_merges;             /* Number of BPE merge rules */
    uint32_t n_added_tokens;       /* Added/special token count for fast Aho-Corasick/trie */
    uint32_t max_token_len;        /* Longest UTF-8 token byte length */
    uint64_t vocab_offsets_off;    /* uint32_t[vocab_size + 1] offsets into vocab_strings */
    uint64_t vocab_strings_off;    /* Packed UTF-8 bytes (not null-terminated; len = off[i+1]-off[i]) */
    uint64_t vocab_strings_bytes;
    uint64_t token_types_off;      /* uint8_t[vocab_size] (Q4_TOK_TYPE_*) */
    uint64_t merges_off;           /* uint32_t[n_merges * 3]: (left_id, right_id, merged_id) in rank order */
    uint64_t added_ids_off;        /* uint32_t[n_added_tokens] sorted by length desc */
    uint64_t added_flags_off;      /* uint8_t[n_added_tokens]: bit0=special, bit1=lstrip, bit2=rstrip */
    uint64_t chat_template_off;    /* Optional raw UTF-8 Jinja template for reference */
    uint64_t chat_template_bytes;
    uint64_t pad_tok0;
    uint64_t pad_tok1;
    uint64_t pad_tok2;

    /* [144..223] Canonical Special Token IDs (80 B; 0xFFFFFFFF = absent) */
    uint32_t tok_bos;              /* 0xFFFFFFFF (Qwen4 has no BOS) */
    uint32_t tok_eos;              /* 248046 (<|im_end|>) */
    uint32_t tok_eot;              /* 248044 (<|endoftext|>) */
    uint32_t tok_pad;              /* 248044 (<|endoftext|>) */
    uint32_t tok_im_start;         /* 248045 */
    uint32_t tok_im_end;           /* 248046 */
    uint32_t tok_think_start;      /* 248068 */
    uint32_t tok_think_end;        /* 248069 */
    uint32_t tok_tool_call_start;  /* 248058 */
    uint32_t tok_tool_call_end;    /* 248059 */
    uint32_t tok_tool_resp_start;  /* 248066 */
    uint32_t tok_tool_resp_end;    /* 248067 */
    uint32_t tok_image_pad;        /* 248056 */
    uint32_t tok_video_pad;        /* 248057 */
    uint32_t tok_audio_pad;        /* 248076 */
    uint32_t tok_dflash_mask;      /* 248077 */
    uint32_t tok_reserved[4];

    /* [224..4095] Pad to 4,096 B */
    uint8_t  source_sha256[32];
    uint8_t  reserved[4096 - 256];
} q4_tok_header_t;

Q4_FMT_STATIC_ASSERT(sizeof(q4_tok_header_t) == 4096, "q4_tok_header_t must be 4096 bytes");

/* =========================================================================
 * Container 6: .q4p ("Q4PR") — Expert Routing Frequency Profile
 * Followed by:
 *   uint64_t counts[n_layers * n_experts]
 *   float    weight_sums[n_layers * n_experts] (if flags & 1)
 * ========================================================================= */

typedef struct q4_profile_header_s {
    uint32_t magic;            /* Q4_MAGIC_PROFILE ("Q4PR") */
    uint32_t version;          /* Q4_FORMAT_VERSION */
    uint32_t header_bytes;     /* 256 */
    uint32_t flags;            /* Bit 0: weight_sums array follows counts */
    uint32_t n_layers;         /* 40 (or 41 incl. MTP) */
    uint32_t n_experts;        /* 256 */
    uint64_t total_tokens;     /* Total tokens profiled */
    char     description[128];
    uint8_t  reserved[256 - 160];
} q4_profile_header_t;

Q4_FMT_STATIC_ASSERT(sizeof(q4_profile_header_t) == 256, "q4_profile_header_t must be 256 bytes");

/* =========================================================================
 * Inline Helper Functions (Pure C11, Zero External Dependencies)
 * ========================================================================= */

static inline uint64_t q4_align_up_u64(uint64_t val, uint64_t align) {
    return (val + (align - 1ULL)) & ~(align - 1ULL);
}

static inline uint32_t q4_align_up_u32(uint32_t val, uint32_t align) {
    return (val + (align - 1u)) & ~(align - 1u);
}

static inline uint32_t q4_qtype_block_elems(uint16_t qt) {
    switch (qt) {
        case Q4_QT_F32:
        case Q4_QT_F16:
        case Q4_QT_BF16:
        case Q4_QT_HVX_FP8_E4M3:       return 1u;
        case Q4_QT_Q4_0:
        case Q4_QT_Q8_0:
        case Q4_QT_IQ4_NL:
        case Q4_QT_HVX_W4_G32:         return 32u;
        case Q4_QT_HVX_Q8_G64:
        case Q4_QT_HVX_W6_G64:
        case Q4_QT_HVX_W4_G64:
        case Q4_QT_HVX_W3_G64:
        case Q4_QT_HVX_W2_G64:
        case Q4_QT_HVX_W2_TERNARY_G64:
        case Q4_QT_HVX_W1_SIGN:        return 64u;
        case Q4_QT_HVX_W4_G128:        return 128u;
        case Q4_QT_Q2_K:
        case Q4_QT_Q3_K:
        case Q4_QT_Q4_K:
        case Q4_QT_Q5_K:
        case Q4_QT_Q6_K:
        case Q4_QT_Q8_K:
        case Q4_QT_IQ1_S:
        case Q4_QT_IQ1_M:
        case Q4_QT_IQ2_XXS:
        case Q4_QT_IQ2_XS:
        case Q4_QT_IQ2_S:
        case Q4_QT_IQ3_XXS:
        case Q4_QT_IQ3_S:
        case Q4_QT_IQ4_XS:             return 256u;
        case Q4_QT_FNT4_512:
        case Q4_QT_FNT5_512:
        case Q4_QT_FNT6_512:
        case Q4_QT_FNT7_512:
        case Q4_QT_FNT8_512:
        case Q4_QT_HVX_FNTI8_4_512:
        case Q4_QT_HVX_FNTI8_5_512:
        case Q4_QT_HVX_FNTI8_6_512:
        case Q4_QT_HVX_FNTI8_7_512:
        case Q4_QT_HVX_FNTI8_8_512:    return 512u;
        default:                       return 0u;
    }
}

static inline uint32_t q4_qtype_block_bytes(uint16_t qt) {
    switch (qt) {
        case Q4_QT_F32:                return 4u;
        case Q4_QT_F16:
        case Q4_QT_BF16:               return 2u;
        case Q4_QT_HVX_FP8_E4M3:       return 1u;
        case Q4_QT_Q4_0:
        case Q4_QT_IQ4_NL:
        case Q4_QT_HVX_W4_G32:         return 18u;
        case Q4_QT_Q8_0:               return 34u;
        case Q4_QT_Q2_K:               return 84u;
        case Q4_QT_Q3_K:               return 110u;
        case Q4_QT_Q4_K:               return 144u;
        case Q4_QT_Q5_K:               return 176u;
        case Q4_QT_Q6_K:               return 210u;
        case Q4_QT_Q8_K:               return 292u;
        case Q4_QT_IQ1_S:              return 50u;
        case Q4_QT_IQ1_M:              return 56u;
        case Q4_QT_IQ2_XXS:            return 66u;
        case Q4_QT_IQ2_XS:             return 74u;
        case Q4_QT_IQ2_S:              return 82u;
        case Q4_QT_IQ3_XXS:            return 98u;
        case Q4_QT_IQ3_S:              return 110u;
        case Q4_QT_IQ4_XS:             return 136u;
        case Q4_QT_HVX_Q8_G64:         return 66u;
        case Q4_QT_HVX_W6_G64:         return 50u;
        case Q4_QT_HVX_W4_G64:         return 34u;
        case Q4_QT_HVX_W3_G64:         return 26u;
        case Q4_QT_HVX_W2_G64:
        case Q4_QT_HVX_W2_TERNARY_G64: return 18u;
        case Q4_QT_HVX_W4_G128:        return 66u;
        case Q4_QT_HVX_W1_SIGN:        return 8u;
        case Q4_QT_FNT4_512:
        case Q4_QT_HVX_FNTI8_4_512:    return 130u; /* 2 + 32*4 B per 512 weights */
        case Q4_QT_FNT5_512:
        case Q4_QT_HVX_FNTI8_5_512:    return 162u; /* 2 + 32*5 B per 512 weights */
        case Q4_QT_FNT6_512:
        case Q4_QT_HVX_FNTI8_6_512:    return 194u; /* 2 + 32*6 B per 512 weights */
        case Q4_QT_FNT7_512:
        case Q4_QT_HVX_FNTI8_7_512:    return 226u; /* 2 + 32*7 B per 512 weights */
        case Q4_QT_FNT8_512:
        case Q4_QT_HVX_FNTI8_8_512:    return 258u; /* 2 + 32*8 B per 512 weights */
        default:                       return 0u;
    }
}

static inline uint32_t q4_qtype_is_hvx_native(uint16_t qt) {
    return (qt >= Q4_QT_HVX_Q8_G64 && qt <= Q4_QT_HVX_W1_SIGN) ? 1u : 0u;
}

static inline uint32_t q4_qtype_is_iq_codebook(uint16_t qt) {
    return (qt >= Q4_QT_IQ1_S && qt <= Q4_QT_IQ4_XS) ? 1u : 0u;
}

static inline uint32_t q4_qtype_is_fnt_trellis(uint16_t qt) {
    return (qt >= Q4_QT_FNT4_512 && qt <= Q4_QT_HVX_FNTI8_8_512) ? 1u : 0u;
}

static inline uint32_t q4_qtype_is_fnt_i8(uint16_t qt) {
    return (qt >= Q4_QT_HVX_FNTI8_4_512 && qt <= Q4_QT_HVX_FNTI8_8_512) ? 1u : 0u;
}

static inline uint32_t q4_qtype_is_engram_page4k(uint16_t qt) {
    return (qt >= Q4_QT_ENGRAM_P4K_I8 && qt <= Q4_QT_ENGRAM_P4K_Q4_SYM) ? 1u : 0u;
}

static inline uint32_t q4_qtype_is_fitq2(uint16_t qt) {
    return (qt >= Q4_QT_HVX_FITQ2_FQ0P5 && qt <= Q4_QT_HVX_FITQ2_FQ6) ? 1u : 0u;
}

static inline uint32_t q4_qtype_is_fitq2_any(uint16_t qt) {
    return (qt >= Q4_QT_HVX_FITQ2_FQ0P5 && qt <= Q4_QT_HVX_FITQ2_PLAIN8) ? 1u : 0u;
}

/* FITQ 2.0 16x16 tile word count W (u32 words/tile; 64 for plain8; 0 if non-FITQ2). */
static inline uint32_t q4_fitq2_tile_words(uint16_t qt) {
    switch (qt) {
        case Q4_QT_HVX_FITQ2_FQ0P5:  return 4u;
        case Q4_QT_HVX_FITQ2_FQ0P75: return 6u;
        case Q4_QT_HVX_FITQ2_FQ1:    return 8u;
        case Q4_QT_HVX_FITQ2_FQ1P25: return 10u;
        case Q4_QT_HVX_FITQ2_FQ1P5:  return 12u;
        case Q4_QT_HVX_FITQ2_FQ1P75: return 14u;
        case Q4_QT_HVX_FITQ2_FQ2:    return 16u;
        case Q4_QT_HVX_FITQ2_FQ2P5:  return 20u;
        case Q4_QT_HVX_FITQ2_FQ3:    return 24u;
        case Q4_QT_HVX_FITQ2_FQ3P5:  return 28u;
        case Q4_QT_HVX_FITQ2_FQ4:    return 32u;
        case Q4_QT_HVX_FITQ2_FQ4P5:  return 36u;
        case Q4_QT_HVX_FITQ2_FQ5:    return 40u;
        case Q4_QT_HVX_FITQ2_FQ5P5:  return 44u;
        case Q4_QT_HVX_FITQ2_FQ6:    return 48u;
        case Q4_QT_HVX_FITQ2_PLAIN8: return 64u;
        default:                     return 0u;
    }
}

/* FITQ 2.0 single 16x16 tile byte size (4 * W: 16..192 B for fq0p5..fq6; 256 B for plain8). */
static inline uint32_t q4_fitq2_tile_bytes(uint16_t qt) {
    return q4_fitq2_tile_words(qt) * 4u;
}

/* FITQ 2.0 Harmony HVX-lockstep TILE32 (512x16 super-tile) byte size (128 * W: 512..6144 B). */
static inline uint32_t q4_fitq2_tile32_bytes(uint16_t qt) {
    return q4_fitq2_tile_words(qt) * 128u;
}

/* Raw unpadded byte count for n_elems elements (requires n_elems % block_elems == 0) */
static inline uint64_t q4_qtype_raw_bytes(uint16_t qt, uint64_t n_elems) {
    uint32_t be = q4_qtype_block_elems(qt);
    uint32_t bb = q4_qtype_block_bytes(qt);
    if (be == 0u || (n_elems % (uint64_t)be) != 0ULL) {
        return 0ULL;
    }
    return (n_elems / (uint64_t)be) * (uint64_t)bb;
}

/* Map standard GGML/GGUF enum ID -> q4_qtype_t (returns Q4_QT_NONE if unsupported) */
static inline uint16_t q4_qtype_from_ggml(uint32_t ggml_type) {
    switch (ggml_type) {
        case 0u:  return (uint16_t)Q4_QT_F32;
        case 1u:  return (uint16_t)Q4_QT_F16;
        case 2u:  return (uint16_t)Q4_QT_Q4_0;
        case 8u:  return (uint16_t)Q4_QT_Q8_0;
        case 10u: return (uint16_t)Q4_QT_Q2_K;
        case 11u: return (uint16_t)Q4_QT_Q3_K;
        case 12u: return (uint16_t)Q4_QT_Q4_K;
        case 13u: return (uint16_t)Q4_QT_Q5_K;
        case 14u: return (uint16_t)Q4_QT_Q6_K;
        case 15u: return (uint16_t)Q4_QT_Q8_K;
        case 16u: return (uint16_t)Q4_QT_IQ2_XXS;
        case 17u: return (uint16_t)Q4_QT_IQ2_XS;
        case 18u: return (uint16_t)Q4_QT_IQ3_XXS;
        case 19u: return (uint16_t)Q4_QT_IQ1_S;
        case 20u: return (uint16_t)Q4_QT_IQ4_NL;
        case 21u: return (uint16_t)Q4_QT_IQ3_S;
        case 22u: return (uint16_t)Q4_QT_IQ2_S;
        case 23u: return (uint16_t)Q4_QT_IQ4_XS;
        case 29u: return (uint16_t)Q4_QT_IQ1_M;
        case 30u: return (uint16_t)Q4_QT_BF16;
        default:  return (uint16_t)Q4_QT_NONE;
    }
}

/* Number of SoA planes when layout_mode == Q4_LAYOUT_HVX_PLANAR */
static inline uint8_t q4_qtype_planar_count(uint16_t qt) {
    switch (qt) {
        case Q4_QT_F32:
        case Q4_QT_F16:
        case Q4_QT_BF16:
        case Q4_QT_HVX_FP8_E4M3:
        case Q4_QT_HVX_W1_SIGN:        return 1u;
        case Q4_QT_Q4_0:
        case Q4_QT_Q8_0:
        case Q4_QT_IQ4_NL:
        case Q4_QT_HVX_Q8_G64:
        case Q4_QT_HVX_W4_G64:
        case Q4_QT_HVX_W2_G64:
        case Q4_QT_HVX_W4_G32:
        case Q4_QT_HVX_W4_G128:
        case Q4_QT_HVX_W2_TERNARY_G64: return 2u; /* (d, q) */
        case Q4_QT_Q2_K:
        case Q4_QT_Q4_K:
        case Q4_QT_Q8_K:
        case Q4_QT_IQ1_S:
        case Q4_QT_IQ1_M:
        case Q4_QT_IQ2_XXS:
        case Q4_QT_IQ2_XS:
        case Q4_QT_IQ3_XXS:
        case Q4_QT_HVX_W6_G64:
        case Q4_QT_HVX_W3_G64:         return 3u;
        case Q4_QT_Q3_K:
        case Q4_QT_Q5_K:
        case Q4_QT_Q6_K:
        case Q4_QT_IQ4_XS:             return 4u;
        case Q4_QT_IQ2_S:
        case Q4_QT_IQ3_S:              return 5u; /* (d, qs_grid, signs, qh, scales) */
        default:                       return 0u;
    }
}

static inline uint32_t q4_layer_is_qsa(uint64_t qsa_layer_mask, uint32_t layer_id) {
    if (layer_id == Q4_MTP_LAYER_ID) {
        return 1u; /* blk.40 MTP uses QSA sparse attention + indexer */
    }
    if (layer_id >= 64u) {
        return 0u;
    }
    return (uint32_t)((qsa_layer_mask >> layer_id) & 1ULL);
}

#undef Q4_FMT_STATIC_ASSERT

#ifdef __cplusplus
}
#endif

#endif /* Q4_FORMAT_H */
