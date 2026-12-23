/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_format.h — Maximum-Quality Image Container ABI (.q4img / "Q4IM")
 *                   and FastRPC Kernel Parameter Structs for Hexagon v81/v79.
 *
 * Strictly valid ISO C11 (zero external dependencies beyond q4_format.h).
 * Binary-identical across LP64 ARM64 host (aarch64-linux-android35-clang) and
 * ILP32 Hexagon cDSP (hexagon-clang -mv81/-mv79 -mhvx-length=128B -mhmx).
 *
 * Supported architectures:
 *   - FLUX.2-klein-4B (Apache-2.0): 5 double + 20 single blocks, h=3072, 4D mRoPE
 *   - Z-Image-Turbo   (Apache-2.0): 30 single + 2+2 refiner,     h=3840, 3D mRoPE
 *   - Qwen-Image-2.1  (BYOM-NC):    32 single blocks,            h=3072, 3D mRoPE + prefix KV
 *   - Qwen3-4B TE     (Apache-2.0): shared 35L text encoder (taps [9,18,27] or [-2])
 *   - AutoencoderKLFlux2 / FLUX.1 / Qwen2.1 RGBA VAEs (BF16 weights + FP32 BN/accum)
 *
 * Endianness: little-endian only.
 */

#ifndef Q4_IMG_FORMAT_H
#define Q4_IMG_FORMAT_H

#include <stddef.h>
#include <stdint.h>
#include "q4_format.h"

#ifdef __cplusplus
extern "C" {
#define Q4_IMG_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define Q4_IMG_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* =========================================================================
 * Version, Magic, Component & Flag Constants
 * ========================================================================= */

#define Q4_MAGIC_IMG        0x4D493451u /* "Q4IM" — uniform w/ Q4RM/Q4DF/Q4MT */
#define Q4_IMG_FMT_VERSION  1u
#define Q4_IMG_ABI_VERSION  1u

typedef enum q4_img_arch_e {
    Q4_IMG_ARCH_FLUX2_KLEIN_4B  = 1,  /* Apache-2.0: 5 double + 20 single, h=3072, 4D mRoPE */
    Q4_IMG_ARCH_Z_IMAGE_TURBO   = 2,  /* Apache-2.0: 30 single + 2+2 refiner, h=3840, 3D mRoPE */
    Q4_IMG_ARCH_QWEN_IMAGE_21   = 3,  /* BYOM-NC:    32 single, h=3072, 3D mRoPE + prefix KV */
    Q4_IMG_ARCH_MING_IMAGE_02   = 4,  /* MIT:        30L+2 refiner S3-DiT, h=3840, 3D [32,48,48] mRoPE */
    Q4_IMG_ARCH_QWEN_IMAGE_2512 = 5,  /* Apache-2.0: 60L MMDiT, h=3072, 3D [16,56,56] mRoPE */
    Q4_IMG_ARCH_FIRERED_EDIT_11 = 6,  /* Apache-2.0: 60L MMDiT 8-step Lightning, h=3072, 3D mRoPE */
    Q4_IMG_ARCH_QWEN3_4B_TE     = 10, /* Apache-2.0: shared 35L TE (taps [9,18,27] or [-2]) */
    Q4_IMG_ARCH_QWEN3_VL_8B_TE  = 11, /* BYOM:       pruned 36L TE (+ optional 27L ViT) */
    Q4_IMG_ARCH_MING_BAILING_TE = 12, /* MIT:        BailingMoeV2 (Ling-Mini-2.0) MoE TE + connector */
    Q4_IMG_ARCH_VAE_FLUX2       = 20, /* Apache-2.0: AutoencoderKLFlux2 32->128ch + BN */
    Q4_IMG_ARCH_VAE_FLUX1       = 21, /* Apache-2.0: FLUX.1 16ch AutoencoderKL */
    Q4_IMG_ARCH_VAE_QWEN21_RGBA = 22, /* BYOM-NC:    337.7M RGBA VAE (BF16/FP32 only) */
    Q4_IMG_ARCH_VAE_QWEN_WAN    = 23  /* Apache-2.0: AutoencoderKLQwenImage (shared Ming/FireRed/Qwen2512) */
} q4_img_arch_t;

/* Additive image quantization type alias (reuses q4_format.h Q4_QT_HVX_FP8_E4M3 = 48).
 * Layout (Q4_LAYOUT_ROW_MAJOR):
 *   plane_off[0] = 0                 : uint8_t fp8_e4m3fn[N * K] (1.0 B/param, finite [-448,+448])
 *   plane_off[1] = align128(N * K)   : float   scales[N] (per-row, plane_off[2]==0) OR
 *                                      float   scales[N * (K / g)] (per-group, plane_off[2]==g, e.g. 64)
 *   plane_off[2] = scale_group       : 0 = per-row FP32 scales, 64 = per-group-64 FP32 scales */
#define Q4_IMG_QT_FP8_E4M3          Q4_QT_HVX_FP8_E4M3

typedef enum q4_img_component_e {
    Q4_IMG_COMP_DIT    = 1,
    Q4_IMG_COMP_TE     = 2,
    Q4_IMG_COMP_VAE    = 3,
    Q4_IMG_COMP_BUNDLE = 4
} q4_img_component_t;

/* Header flags (q4_img_header_t.flags) */
#define Q4_IMG_FLAG_COMMERCIAL_OK    (1u << 0) /* Verified Apache-2.0 or MIT license */
#define Q4_IMG_FLAG_IS_DISTILLED     (1u << 1) /* Guidance/step-distilled (CFG=1.0) */
#define Q4_IMG_FLAG_HAS_PREVIEW_PROJ (1u << 2) /* Calibrated 128x12 FP32 x0->RGB matrix present */
#define Q4_IMG_FLAG_HAS_VAE_BN       (1u << 3) /* VAE FP32 running_mean/var present at vae_bn_off */
#define Q4_IMG_FLAG_FP32_ADALN       (1u << 4) /* Strict FP32/QF32 AdaLN-Zero required */
#define Q4_IMG_FLAG_HDR_AUTH_SHA256  (1u << 5) /* payload_sha256 authenticates hdr_zeroed[4096] || payload (#126) */

/* Per-tensor flags (q4_img_tensor_desc_t.flags, uint8_t) */
#define Q4_IMG_TFLAG_BF16_PINNED         (1u << 0) /* Pinned full BF16 (global boundary/mod) */
#define Q4_IMG_TFLAG_FP32_ACCUM_REQ      (1u << 1) /* Strict FP32 accumulation required */
#define Q4_IMG_TFLAG_FWHT64              (1u << 2) /* Apply FWHT-64 activation rotation */
#define Q4_IMG_TFLAG_O_DIRECT_ROW        (1u << 3) /* 4096B-aligned row table for O_DIRECT lookup */
#define Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16 (1u << 4) /* sd.cpp#2074: pre-scale X by 1/16, epilogue *16 */
#define Q4_IMG_TFLAG_HAS_SVD_LOWRANK     (1u << 5) /* Main weight paired with SVD factors A[N,r], B[r,K] */
#define Q4_IMG_TFLAG_SVD_FACTOR_A        (1u << 6) /* Companion SVD factor A[N, r] (F16/BF16 row-major) */
#define Q4_IMG_TFLAG_SVD_FACTOR_B        (1u << 7) /* Companion SVD factor B[r, K] (F16/BF16 row-major) */

/* Canonical tensor role IDs (stored in q4_img_tensor_desc_t.role_id) */
typedef enum q4_img_role_e {
    Q4_IMG_ROLE_UNKNOWN            = 0,

    /* Global DiT boundary & modulation weights (block_id == -1, pinned BF16) */
    Q4_IMG_ROLE_IMG_IN             = 1,
    Q4_IMG_ROLE_TXT_IN             = 2,
    Q4_IMG_ROLE_TIME_IN_0          = 3,
    Q4_IMG_ROLE_TIME_IN_1          = 4,
    Q4_IMG_ROLE_MOD_DOUBLE_IMG     = 5,
    Q4_IMG_ROLE_MOD_DOUBLE_TXT     = 6,
    Q4_IMG_ROLE_MOD_SINGLE         = 7,
    Q4_IMG_ROLE_FINAL_ADALN        = 8,
    Q4_IMG_ROLE_FINAL_LINEAR       = 9,

    /* Double-stream DiT block weights (FLUX.2 blocks 0..4) */
    Q4_IMG_ROLE_DBL_IMG_QKV        = 20,
    Q4_IMG_ROLE_DBL_IMG_PROJ       = 21,
    Q4_IMG_ROLE_DBL_IMG_MLP_UP     = 22, /* fused gate+up [2*mlp_dim, h] */
    Q4_IMG_ROLE_DBL_IMG_MLP_DOWN   = 23,
    Q4_IMG_ROLE_DBL_IMG_Q_NORM     = 24,
    Q4_IMG_ROLE_DBL_IMG_K_NORM     = 25,
    Q4_IMG_ROLE_DBL_TXT_QKV        = 30,
    Q4_IMG_ROLE_DBL_TXT_PROJ       = 31,
    Q4_IMG_ROLE_DBL_TXT_MLP_UP     = 32,
    Q4_IMG_ROLE_DBL_TXT_MLP_DOWN   = 33,
    Q4_IMG_ROLE_DBL_TXT_Q_NORM     = 34,
    Q4_IMG_ROLE_DBL_TXT_K_NORM     = 35,

    /* Single-stream DiT block weights (FLUX.2 / Z-Image / Qwen-Image-2.1) */
    Q4_IMG_ROLE_SGL_LINEAR1        = 40, /* fused QKV + MLP gate/up */
    Q4_IMG_ROLE_SGL_LINEAR2        = 41, /* fused attn_out + mlp_out (K up to 12288) */
    Q4_IMG_ROLE_SGL_Q_NORM         = 42,
    Q4_IMG_ROLE_SGL_K_NORM         = 43,
    Q4_IMG_ROLE_SGL_ADALN          = 44, /* per-block AdaLN (Z-Image / Qwen-Image-2.1) */
    Q4_IMG_ROLE_SGL_QKV            = 45, /* split QKV (Z-Image / Qwen-Image-2.1) */
    Q4_IMG_ROLE_SGL_ATTN_OUT       = 46,
    Q4_IMG_ROLE_SGL_MLP_GATE       = 47,
    Q4_IMG_ROLE_SGL_MLP_UP         = 48,
    Q4_IMG_ROLE_SGL_MLP_DOWN       = 49,

    /* Shared Text Encoder (Qwen3-4B / Qwen3-VL-8B) */
    Q4_IMG_ROLE_TE_EMBED_TOKENS    = 60,
    Q4_IMG_ROLE_TE_INPUT_NORM      = 61,
    Q4_IMG_ROLE_TE_Q_PROJ          = 62,
    Q4_IMG_ROLE_TE_K_PROJ          = 63,
    Q4_IMG_ROLE_TE_V_PROJ          = 64,
    Q4_IMG_ROLE_TE_O_PROJ          = 65,
    Q4_IMG_ROLE_TE_Q_NORM          = 66,
    Q4_IMG_ROLE_TE_K_NORM          = 67,
    Q4_IMG_ROLE_TE_POST_NORM       = 68,
    Q4_IMG_ROLE_TE_GATE_PROJ       = 69,
    Q4_IMG_ROLE_TE_UP_PROJ         = 70,
    Q4_IMG_ROLE_TE_DOWN_PROJ       = 71,
    Q4_IMG_ROLE_TE_FINAL_NORM      = 72,
    Q4_IMG_ROLE_TE_MOE_ROUTER      = 73, /* BailingMoeV2 MoE router gate */
    Q4_IMG_ROLE_TE_MOE_EXPERTS     = 74, /* BailingMoeV2 routed sparse experts */
    Q4_IMG_ROLE_TE_MOE_SHARED      = 75, /* BailingMoeV2 shared dense expert */
    Q4_IMG_ROLE_TE_CONNECTOR       = 76, /* Ming Qwen2-1.5B / Bailing connector */
    Q4_IMG_ROLE_TE_VISION          = 77, /* Optional Ming edit vision tower */

    /* VAE tensors */
    Q4_IMG_ROLE_VAE_GENERIC        = 80,
    Q4_IMG_ROLE_VAE_BN_MEAN        = 81,
    Q4_IMG_ROLE_VAE_BN_VAR         = 82
} q4_img_role_t;

/* =========================================================================
 * Binary Container Descriptors (128 B Tensor Desc + 4096 B Header)
 * ========================================================================= */

typedef struct __attribute__((aligned(64))) q4_img_tensor_desc_s {
    uint32_t role_id;          /* canonical tensor enum (q4_img_role_t) */
    int16_t  block_id;         /* -1 = global/boundary, 0..N-1 = transformer/VAE block */
    uint16_t qtype;            /* EXACT q4_qtype_e reuse: BF16=2, F32=0, Q8_G64=40, W6_G64=41, W4_G64=42, FITQ_T4=63 */
    uint8_t  layout_mode;      /* Q4_LAYOUT_GGML_RAW=0, Q4_LAYOUT_ROW_MAJOR=3, Q4_LAYOUT_HVX_TILE32=5, Q4_LAYOUT_HVX_FITQ32=7 */
    uint8_t  swizzle_id;       /* q4_swizzle_id_t reuse */
    int8_t   scale_exp_bias;   /* non-FTZ scale bias (q4_format.h exact semantics) */
    uint8_t  flags;            /* Q4_IMG_TFLAG_* */
    uint32_t dims[4];          /* [n_rows, k_cols, d2, d3] */
    uint32_t reserved0;        /* explicit 4-byte alignment pad [28..31] (must be 0) */
    uint64_t file_offset;      /* 4096B-aligned for O_DIRECT / dma40 direct load */
    uint64_t byte_size;        /* exact stored bytes */
    uint32_t fwht_block_size;  /* 0 or 64/128/512 */
    uint32_t fwht_seed;
    uint32_t plane_off[4];     /* intra-tile offsets (lo4/hi2/scales/bias) */
    uint8_t  reserved[56];
} q4_img_tensor_desc_t;

Q4_IMG_STATIC_ASSERT(sizeof(q4_img_tensor_desc_t) == 128, "128B q4_img_tensor_desc_t");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_tensor_desc_t, reserved0) == 28, "reserved0 at 28");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_tensor_desc_t, file_offset) == 32, "file_offset at 32");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_tensor_desc_t, plane_off) == 56, "plane_off at 56");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_tensor_desc_t, reserved) == 72, "reserved at 72");

typedef struct __attribute__((aligned(4096))) q4_img_header_s {
    uint32_t magic;                /* Q4_MAGIC_IMG ("Q4IM") */
    uint32_t version;              /* Q4_IMG_FMT_VERSION (1) */
    uint32_t header_bytes;         /* 4096 */
    uint32_t arch_id;              /* q4_img_arch_t */
    uint32_t component_kind;       /* q4_img_component_t: 1=DiT, 2=TE, 3=VAE, 4=Bundle */
    uint32_t flags;                /* Q4_IMG_FLAG_* */
    uint32_t hidden_size;          /* 3072 / 3840 / 2560 */
    uint32_t mlp_dim;              /* 9216 / 10240 / 12288 / 9728 */
    uint32_t n_double_layers;      /* 5 / 0 */
    uint32_t n_single_layers;      /* 20 / 30 / 32 / 35 */
    uint32_t n_refiner_layers;     /* 0 / 2 */
    uint32_t n_heads;              /* 24 / 30 / 32 */
    uint32_t n_kv_heads;           /* 24 / 30 / 8 */
    uint32_t head_dim;             /* 128 */
    uint32_t in_channels;          /* 128 / 64 / 32 */
    uint32_t txt_dim;              /* 7680 / 2560 / 3584 */
    uint32_t n_rope_axes;          /* 4 / 3 / 1 */
    uint32_t rope_axes_dims[4];    /* [32,32,32,32] | [32,48,48,0] | [16,56,56,0] */
    float    rope_theta;           /* 2000.0f | 256.0f | 10000.0f | 1e6f */
    float    norm_eps;             /* 1e-6f */
    uint32_t default_steps;        /* 4 / 8 */
    float    default_cfg;          /* 1.0f */
    float    flow_base_shift;      /* 0.5f */
    uint32_t te_tap_layers[4];     /* [9,18,27,0] | [35,0,0,0] */
    uint64_t tensor_table_off;     /* 4096 */
    uint32_t tensor_count;
    uint32_t reserved0;
    uint64_t data_off;             /* 4096B-aligned */
    uint64_t total_file_bytes;
    uint64_t preview_proj_off;     /* HexAnima x0->RGB linear proj (128x12 FP32 = 6 KiB) */
    uint32_t preview_proj_bytes;
    uint32_t vae_bn_channels;      /* 128 for AutoencoderKLFlux2 */
    uint64_t vae_bn_off;           /* running_mean[128] + running_var[128] FP32 (1 KiB) */
    q4_scale_audit_t scale_audit;  /* 32 B reused verbatim from q4_format.h */
    char     license_spdx[32];     /* "Apache-2.0", "MIT", or "BYOM-RESEARCH-NC" */
    char     quant_profile[64];    /* e.g. "flux2-klein-4b-w8g64-bf16glob-v1" */
    uint8_t  source_sha256[32];    /* upstream checkpoint manifest digest */
    uint8_t  payload_sha256[32];   /* FIPS 180-4 SHA-256 over [tensor_table_off .. total_file_bytes) */
    uint8_t  reserved[4096 - 368]; /* exact zero-fill to 4096 B (fields above = 368 B) */
} q4_img_header_t;

Q4_IMG_STATIC_ASSERT(sizeof(q4_img_header_t) == 4096, "4096B q4_img_header_t");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_header_t, tensor_table_off) == 120, "tensor_table_off at 120");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_header_t, scale_audit) == 176, "scale_audit at 176");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_header_t, payload_sha256) == 336, "payload_sha256 at 336");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_header_t, reserved) == 368, "reserved at 368");

/* =========================================================================
 * DSP Image Kernel Modes & FastRPC Parameter Descriptors
 * ========================================================================= */

typedef enum q4_img_attn_mode_e {
    Q4_IMG_ATTN_FULL      = 0, /* Full bidirectional joint attention (FLUX.2 / Z-Image) */
    Q4_IMG_ATTN_CAUSAL    = 1, /* Causal mask k_pos <= q_pos + causal_offset (Qwen3-4B TE) */
    Q4_IMG_ATTN_PREFIX_KV = 2  /* Attend to static prefix [K_pre, V_pre] + [K, V] (Qwen-Image-2.1) */
} q4_img_attn_mode_t;

/* Compact weight descriptor passed inside FastRPC kernel/block calls (48 B) */
typedef struct q4_img_weight_ref_s {
    uint64_t base_va64;       /* 32-bit T1 DSP VA (upper 32b=0) OR 40-bit dma40 VA (v81) */
    uint64_t bias_va64;       /* optional FP32 bias[n_rows] (0 if none) */
    uint32_t n_rows;          /* output dim N */
    uint32_t k_cols;          /* input dim K (up to 12288) */
    uint16_t qtype;           /* Q4_QT_HVX_Q8_G64 / W6_G64 / W4_G64 / BF16 / F32 */
    uint8_t  layout_mode;     /* Q4_LAYOUT_HVX_TILE32 / Q4_LAYOUT_ROW_MAJOR */
    int8_t   scale_exp_bias;  /* non-FTZ scale exponent bias */
    uint32_t flags;           /* Q4_IMG_TFLAG_* */
    uint32_t fwht_seed;       /* FWHT-64 seed when Q4_IMG_TFLAG_FWHT64 is set */
    uint32_t is_va40;         /* 1 = base_va64 uses 40-bit dma40 uDMA, 0 = 32-bit DSP VA */
    uint32_t scale_group;     /* FP8_E4M3: 0 = per-row f32[N], 64 = per-group-64 f32[N*(K/64)] */
    uint32_t reserved1;
} q4_img_weight_ref_t;

Q4_IMG_STATIC_ASSERT(sizeof(q4_img_weight_ref_t) == 48, "48B q4_img_weight_ref_t");

/* Parameters for q4_img_dsp_gemm() */
typedef struct q4_img_gemm_params_s {
    q4_img_weight_ref_t w;
    uint64_t x_va;            /* input  FP32 [M, K] (128B aligned, 32-bit T1 VA) */
    uint64_t y_va;            /* output FP32 [M, y_stride] (128B aligned, 32-bit T1 VA) */
    uint32_t m_tokens;        /* number of tokens M >= 1 */
    uint32_t y_stride;        /* output row stride in floats (>= w.n_rows; 0 => w.n_rows) */
    uint32_t flags;           /* bit0 = USE_REF_C, bit1 = ACCUMULATE_Y */
    uint32_t reserved;
    /* Optional fused SVDQuant low-rank branch (appended cleanly after legacy 80B prefix):
     * Computes Y += (X @ B^T) @ A^T inside VTCM on the same FP32 accumulator tile.
     * Active when (w.flags & Q4_IMG_TFLAG_HAS_SVD_LOWRANK) && svd_rank > 0. */
    uint64_t svd_a_va;        /* A [N, svd_rank] row-major (Q4_QT_F16 or Q4_QT_BF16, T1 VA) */
    uint64_t svd_b_va;        /* B [svd_rank, K] row-major (Q4_QT_F16 or Q4_QT_BF16, T1 VA) */
    uint32_t svd_rank;        /* 0 (disabled) or 32 / 64 / 128 */
    uint16_t svd_qtype;       /* Q4_QT_F16 (1) or Q4_QT_BF16 (2) */
    uint16_t svd_reserved;    /* must be 0 */
} q4_img_gemm_params_t;

Q4_IMG_STATIC_ASSERT(offsetof(q4_img_gemm_params_t, svd_a_va) == 80, "80B legacy gemm prefix");
Q4_IMG_STATIC_ASSERT(sizeof(q4_img_gemm_params_t) == 104, "104B q4_img_gemm_params_t");

#define Q4_IMG_OP_FLAG_REF_C        (1u << 0)
#define Q4_IMG_OP_FLAG_ACCUM_Y      (1u << 1)
#define Q4_IMG_OP_FLAG_SWIGLU       (1u << 2)
#define Q4_IMG_OP_FLAG_NORM_P1      (1u << 3) /* (1 + w) RMSNorm */
#define Q4_IMG_OP_FLAG_SAGE_INT8_QK (1u << 4) /* SageAttention v1: K-centered INT8 QK^T + FP16 PV */
#define IMG_ATTN_FLAG_SAGE_INT8_QK  Q4_IMG_OP_FLAG_SAGE_INT8_QK
#define Q4_IMG_S3_FLAG_MOD_PREACT    (1u << 8) /* s3_block: mod_va already has (1+s, tanh(g)) applied */
#define Q4_IMG_TE_FLAG_BIDIRECTIONAL   (1u << 9) /* te_layer: Q4_IMG_ATTN_FULL (Ming 28L connector); default=CAUSAL */
/* Upper 16 bits of q4_img_te_layer_params_t.flags optionally carry n_kv_valid (0 => all n_tok valid).
 * Exact 0-ULP HF right-padded causal mask: (kv <= q) & (kv < n_kv_valid) == CAUSAL with n_kv=n_kv_valid. */
#define Q4_IMG_TE_VALID_KV_SHIFT       16u
#define Q4_IMG_TE_VALID_KV_MASK        0xFFFF0000u
#define Q4_IMG_TE_PACK_VALID_KV(n_kv)  (((uint32_t)(n_kv) & 0xFFFFu) << Q4_IMG_TE_VALID_KV_SHIFT)

/* Parameters for q4_img_dsp_attn() */
typedef struct q4_img_attn_params_s {
    uint64_t q_va;            /* FP32 [n_q, n_heads, head_dim] (128B aligned) */
    uint64_t k_va;            /* FP32 [n_kv, n_kv_heads, head_dim] (128B aligned) */
    uint64_t v_va;            /* FP32 [n_kv, n_kv_heads, head_dim] (128B aligned) */
    uint64_t o_va;            /* FP32 [n_q, n_heads, head_dim] (128B aligned) */
    uint64_t k_prefix_va;     /* optional static prefix K [n_prefix, n_kv_heads, head_dim] */
    uint64_t v_prefix_va;     /* optional static prefix V [n_prefix, n_kv_heads, head_dim] */
    uint32_t n_q;             /* query sequence length */
    uint32_t n_kv;            /* dynamic key/value sequence length */
    uint32_t n_prefix;        /* static prefix KV length (IMG_ATTN_PREFIX_KV) */
    uint32_t n_heads;         /* query head count (24 / 30 / 32) */
    uint32_t n_kv_heads;      /* KV head count (24 / 30 / 8; n_heads % n_kv_heads == 0) */
    uint32_t head_dim;        /* 128 */
    uint32_t mode;            /* q4_img_attn_mode_t */
    int32_t  causal_offset;   /* causal mask k_pos <= q_pos + causal_offset */
    float    attn_scale;      /* 1.0f / sqrtf((float)head_dim) (0 => default 1/sqrt(head_dim)) */
    uint32_t flags;           /* Q4_IMG_OP_FLAG_* */
} q4_img_attn_params_t;

/* Parameters for q4_img_dsp_mrope() */
typedef struct q4_img_mrope_params_s {
    uint64_t x_va;            /* in/out FP32 [n_tok, n_heads, 128] (128B aligned) */
    uint64_t cos_va;          /* FP32 [n_tok, 64] (128B aligned; is_neox==2 uses [t*64 + 0..31]) */
    uint64_t sin_va;          /* FP32 [n_tok, 64] (128B aligned; is_neox==2 uses [t*64 + 0..31]) */
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t is_neox;         /* 0 = interleaved N-axis mRoPE, 1 = 1D NeoX 128, 2 = partial-64 NeoX ([0..31]<->[32..63], [64..127] id) */
    uint32_t flags;
} q4_img_mrope_params_t;

/* Parameters for q4_img_dsp_adaln() */
typedef struct q4_img_adaln_params_s {
    uint64_t dst_va;          /* output FP32 [n_tok, hidden] (or acc for gate_res_add) */
    uint64_t x_va;            /* input  FP32 [n_tok, hidden] */
    uint64_t shift_va;        /* FP32 [hidden] (broadcast across n_tok) or [n_tok, hidden] */
    uint64_t scale_va;        /* FP32 [hidden] or [n_tok, hidden] */
    uint64_t gate_va;         /* optional gate [hidden] when op_kind == 1 (gate_res_add) */
    uint32_t n_tok;
    uint32_t hidden_size;     /* multiple of 32 */
    float    eps;             /* 1e-6f */
    uint32_t op_kind;         /* 0 = AdaLN-Zero mod, 1 = gate_res_add (dst += gate * x) */
    uint32_t per_tok_mod;     /* 0 = broadcast [hidden] across all tokens, 1 = [n_tok, hidden] */
    uint32_t flags;
} q4_img_adaln_params_t;

/* Parameters for q4_img_dsp_double_block() (FLUX.2-klein-4B Double-Stream DiT Block) */
typedef struct q4_img_double_block_params_s {
    uint64_t img_va;          /* in/out FP32 [n_img, H] */
    uint64_t txt_va;          /* in/out FP32 [n_txt, H] */
    uint64_t mod_img_va;      /* FP32 [6 * H]: shift1, scale1, gate1, shift2, scale2, gate2 */
    uint64_t mod_txt_va;      /* FP32 [6 * H] */
    uint64_t cos_va;          /* FP32 [n_txt + n_img, 64] (txt first, then img) */
    uint64_t sin_va;          /* FP32 [n_txt + n_img, 64] */
    uint64_t scratch_va;      /* host-provided T1 scratch arena for Q/K/V/O/MLP intermediates */
    uint64_t scratch_bytes;
    uint64_t img_q_norm_va;   /* FP32 [128] QK-RMSNorm weight */
    uint64_t img_k_norm_va;   /* FP32 [128] */
    uint64_t txt_q_norm_va;   /* FP32 [128] */
    uint64_t txt_k_norm_va;   /* FP32 [128] */
    q4_img_weight_ref_t w_img_qkv;      /* [3*H, H] */
    q4_img_weight_ref_t w_img_proj;     /* [H, H] */
    q4_img_weight_ref_t w_img_mlp_up;   /* [2*mlp_dim, H] (SwiGLU gate||up) */
    q4_img_weight_ref_t w_img_mlp_down; /* [H, mlp_dim] */
    q4_img_weight_ref_t w_txt_qkv;      /* [3*H, H] */
    q4_img_weight_ref_t w_txt_proj;     /* [H, H] */
    q4_img_weight_ref_t w_txt_mlp_up;   /* [2*mlp_dim, H] */
    q4_img_weight_ref_t w_txt_mlp_down; /* [H, mlp_dim] */
    uint32_t n_img;
    uint32_t n_txt;
    uint32_t hidden_size;     /* 3072 */
    uint32_t mlp_dim;         /* 9216 */
    uint32_t n_heads;         /* 24 */
    uint32_t head_dim;        /* 128 */
    float    norm_eps;        /* 1e-6f */
    uint32_t flags;
} q4_img_double_block_params_t;

/* Parameters for q4_img_dsp_single_block() (FLUX.2-klein-4B Single-Stream DiT Block) */
typedef struct q4_img_single_block_params_s {
    uint64_t x_va;            /* in/out FP32 [n_tot, H] (txt || img) */
    uint64_t mod_va;          /* FP32 [3 * H]: shift, scale, gate */
    uint64_t cos_va;          /* FP32 [n_tot, 64] */
    uint64_t sin_va;          /* FP32 [n_tot, 64] */
    uint64_t scratch_va;      /* T1 scratch arena */
    uint64_t scratch_bytes;
    uint64_t q_norm_va;       /* FP32 [128] */
    uint64_t k_norm_va;       /* FP32 [128] */
    uint64_t k_prefix_va;     /* optional static prefix K (IMG_ATTN_PREFIX_KV) */
    uint64_t v_prefix_va;     /* optional static prefix V */
    q4_img_weight_ref_t w_linear1; /* [3*H + 2*mlp_dim, H] */
    q4_img_weight_ref_t w_linear2; /* [H, H + mlp_dim] (K up to 12288) */
    uint32_t n_tot;
    uint32_t n_prefix;
    uint32_t hidden_size;     /* 3072 */
    uint32_t mlp_dim;         /* 9216 */
    uint32_t n_heads;         /* 24 */
    uint32_t head_dim;        /* 128 */
    uint32_t attn_mode;       /* q4_img_attn_mode_t */
    float    norm_eps;        /* 1e-6f */
    uint32_t flags;
} q4_img_single_block_params_t;

/* Parameters for q4_img_dsp_te_layer() (Shared Qwen3-4B Text Encoder Layer) */
typedef struct q4_img_te_layer_params_s {
    uint64_t x_va;            /* in/out FP32 [n_tok, H] (H=2560) */
    uint64_t cos_va;          /* FP32 [n_tok, 64] (1D NeoX RoPE) */
    uint64_t sin_va;          /* FP32 [n_tok, 64] */
    uint64_t scratch_va;      /* T1 scratch arena */
    uint64_t scratch_bytes;
    uint64_t in_norm_va;      /* FP32 [H] */
    uint64_t post_norm_va;    /* FP32 [H] */
    uint64_t q_norm_va;       /* FP32 [128] */
    uint64_t k_norm_va;       /* FP32 [128] */
    q4_img_weight_ref_t w_q;    /* [n_heads*128, H]    = [4096, 2560] */
    q4_img_weight_ref_t w_k;    /* [n_kv_heads*128, H] = [1024, 2560] */
    q4_img_weight_ref_t w_v;    /* [n_kv_heads*128, H] = [1024, 2560] */
    q4_img_weight_ref_t w_o;    /* [H, n_heads*128]    = [2560, 4096] */
    q4_img_weight_ref_t w_gate; /* [mlp_dim, H]        = [9728, 2560] */
    q4_img_weight_ref_t w_up;   /* [mlp_dim, H]        = [9728, 2560] */
    q4_img_weight_ref_t w_down; /* [H, mlp_dim]        = [2560, 9728] */
    uint32_t n_tok;
    uint32_t hidden_size;     /* 2560 */
    uint32_t mlp_dim;         /* 9728 */
    uint32_t n_heads;         /* 32 */
    uint32_t n_kv_heads;      /* 8 */
    uint32_t head_dim;        /* 128 */
    float    norm_eps;        /* 1e-6f */
    uint32_t flags;
} q4_img_te_layer_params_t;

/* Parameters for q4_img_dsp_s3_block() (Ming-Image-0.2-Design / Z-Image S3-DiT Block).
 * Fuses Sandwich-RMSNorm + optional 4-chunk tanh-gated AdaLN (has_adaln=0 for context_refiner,
 * has_adaln=1 for noise_refiner & 30 main layers) + QKV + QK-RMSNorm + 3D mRoPE +
 * FlashAttention/SageAttention + to_out (honors OPROJ_PRESCALE_1_16) + split SwiGLU (w1,w3,w2). */
typedef struct q4_img_s3_block_params_s {
    uint64_t x_va;            /* in/out FP32 [n_tot, H] (128B aligned) */
    uint64_t mod_va;          /* FP32 [4 * H]: [scale_msa, gate_msa, scale_mlp, gate_mlp] (0 if !has_adaln) */
    uint64_t cos_va;          /* FP32 [n_tot, 64] 3D interleaved mRoPE cos (0 to skip RoPE) */
    uint64_t sin_va;          /* FP32 [n_tot, 64] 3D interleaved mRoPE sin (0 to skip RoPE) */
    uint64_t scratch_va;      /* host-provided T1 scratch arena (128B aligned) */
    uint64_t scratch_bytes;   /* >= (4*n_tot*H + 192*H + 4*H)*4 B (larger enables 1-pass QKV/FFN) */
    uint64_t attn_norm1_va;   /* FP32 [H] pre-attention RMSNorm weight */
    uint64_t attn_norm2_va;   /* FP32 [H] post-attention RMSNorm weight (0 to skip post-norm) */
    uint64_t ffn_norm1_va;    /* FP32 [H] pre-FFN RMSNorm weight */
    uint64_t ffn_norm2_va;    /* FP32 [H] post-FFN RMSNorm weight (0 to skip post-norm) */
    uint64_t q_norm_va;       /* FP32 [128] QK-RMSNorm weight (0 to skip) */
    uint64_t k_norm_va;       /* FP32 [128] QK-RMSNorm weight (0 to skip) */
    uint64_t kv_mask_va;      /* optional uint8 [n_tot]: !=0 valid key, 0 masked pad key (0=all valid) */
    q4_img_weight_ref_t w_qkv;/* [3*H, H]   fused QKV projection */
    q4_img_weight_ref_t w_o;  /* [H, H]     attention output projection (honors OPROJ_PRESCALE_1_16) */
    q4_img_weight_ref_t w_w1; /* [mlp, H]   SwiGLU gate projection */
    q4_img_weight_ref_t w_w3; /* [mlp, H]   SwiGLU up projection */
    q4_img_weight_ref_t w_w2; /* [H, mlp]   SwiGLU down projection */
    uint32_t n_tot;           /* total tokens (e.g. N_img_pad + N_cap_pad) */
    uint32_t hidden_size;     /* 3840 (multiple of 32) */
    uint32_t mlp_dim;         /* 10240 (multiple of 32) */
    uint32_t n_heads;         /* 30 (n_heads * head_dim == hidden_size) */
    uint32_t head_dim;        /* 128 */
    uint32_t has_adaln;       /* 0 = context_refiner (no AdaLN), 1 = noise_refiner / main layer */
    uint32_t attn_mode;       /* q4_img_attn_mode_t (Q4_IMG_ATTN_FULL = 0) */
    float    norm_eps;        /* 1e-5f (0 => default 1e-5f) */
    uint32_t flags;           /* Q4_IMG_OP_FLAG_* (incl. SAGE_INT8_QK) | Q4_IMG_S3_FLAG_* */
    uint32_t reserved0;       /* explicit 8-byte alignment tail pad (must be 0) */
} q4_img_s3_block_params_t;

Q4_IMG_STATIC_ASSERT(sizeof(q4_img_s3_block_params_t) == 384, "384B q4_img_s3_block_params_t");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_s3_block_params_t, w_qkv) == 104, "w_qkv at 104");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_s3_block_params_t, n_tot) == 344, "n_tot at 344");

/* Per-expert descriptor inside q4_img_dsp_moe_chunk() (32 B, LP64/ILP32-identical) */
typedef struct q4_img_moe_exp_desc_s {
    uint32_t gate_rel_off;    /* [0..3]   byte offset of gate_proj from slab_va64 (<= 4 GiB) */
    uint32_t up_rel_off;      /* [4..7]   byte offset of up_proj from slab_va64 */
    uint32_t down_rel_off;    /* [8..11]  byte offset of down_proj from slab_va64 */
    uint32_t pair_offset;     /* [12..15] start index in tok_idx[] / tok_w[] */
    uint32_t pair_count;      /* [16..19] number of tokens routed to this expert (0 = skip) */
    int8_t   gate_bias;       /* [20]     gate_proj scale_exp_bias (e.g. 7 for Diamond-v2 TILE32) */
    int8_t   up_bias;         /* [21]     up_proj scale_exp_bias */
    int8_t   down_bias;       /* [22]     down_proj scale_exp_bias */
    uint8_t  tflags;          /* [23]     shared Q4_IMG_TFLAG_* (e.g. Q4_IMG_TFLAG_FWHT64) */
    uint32_t fwht_seed;       /* [24..27] FWHT-64 seed (Q4_FWHT_SEED_CANONICAL = 0x5134524Du) */
    uint32_t reserved0;       /* [28..31] must be 0 */
} q4_img_moe_exp_desc_t;

Q4_IMG_STATIC_ASSERT(sizeof(q4_img_moe_exp_desc_t) == 32, "32B q4_img_moe_exp_desc_t");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_moe_exp_desc_t, pair_offset) == 12, "pair_offset at 12");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_moe_exp_desc_t, gate_bias) == 20, "gate_bias at 20");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_moe_exp_desc_t, fwht_seed) == 24, "fwht_seed at 24");

/* Parameters for q4_img_dsp_moe_chunk() (Fused Contiguous MoE Super-Chunk, 96 B).
 * Executes n_experts routed SwiGLU experts residing in one contiguous weight slab
 * (slab_va64) in a single FastRPC call: gather x[tok_idx] -> gate & up GEMM ->
 * SiLU(gate)*up -> down GEMM -> weighted scatter-add into y[tok_idx] += tok_w * ey.
 * If (flags & Q4_IMG_OP_FLAG_ACCUM_Y) == 0, DSP zero-initializes y[n_tok, hidden_size] first. */
typedef struct q4_img_moe_chunk_params_s {
    uint64_t x_va;            /* [0..7]   input  FP32 [n_tok, hidden_size] (128B aligned, T1 VA) */
    uint64_t y_va;            /* [8..15]  in/out FP32 [n_tok, hidden_size] (128B aligned, T1 VA) */
    uint64_t slab_va64;       /* [16..23] base VA of contiguous expert slab (T1 or 40-bit dma40) */
    uint64_t exp_meta_va;     /* [24..31] T1 VA -> q4_img_moe_exp_desc_t[n_experts] (32 B each) */
    uint64_t tok_idx_va;      /* [32..39] T1 VA -> uint32_t[total_pairs] token indices (< n_tok) */
    uint64_t tok_w_va;        /* [40..47] T1 VA -> float[total_pairs] routing weights */
    uint64_t scratch_va;      /* [48..55] T1 scratch arena (batch_x, eg, eu, ey; 128B aligned) */
    uint64_t scratch_bytes;   /* [56..63] byte size of scratch_va */
    uint32_t n_tok;           /* [64..67] total tokens (e.g. 286) */
    uint32_t hidden_size;     /* [68..71] hidden dim H (e.g. 2048) */
    uint32_t inter_dim;       /* [72..75] expert intermediate dim (e.g. 512) */
    uint32_t n_experts;       /* [76..79] active experts in this chunk (1..256, typically <= 32) */
    uint32_t total_pairs;     /* [80..83] sum(pair_count) across chunk */
    uint16_t qtype;           /* [84..85] Q4_QT_HVX_W4_G64 / W6_G64 / Q8_G64 / FP8_E4M3 */
    uint8_t  layout_mode;     /* [86]     Q4_LAYOUT_HVX_TILE32 / Q4_LAYOUT_ROW_MAJOR */
    uint8_t  reserved0;       /* [87]     must be 0 */
    uint32_t is_va40;         /* [88..91] 1 = slab_va64 uses 40-bit dma40 uDMA, 0 = 32-bit T1 VA */
    uint32_t flags;           /* [92..95] Q4_IMG_OP_FLAG_* (ACCUM_Y, REF_C) */
} q4_img_moe_chunk_params_t;

Q4_IMG_STATIC_ASSERT(sizeof(q4_img_moe_chunk_params_t) == 96, "96B q4_img_moe_chunk_params_t");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_moe_chunk_params_t, n_tok) == 64, "n_tok at 64");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_moe_chunk_params_t, qtype) == 84, "qtype at 84");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_moe_chunk_params_t, is_va40) == 88, "is_va40 at 88");
Q4_IMG_STATIC_ASSERT(offsetof(q4_img_moe_chunk_params_t, flags) == 92, "flags at 92");

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_FORMAT_H */
