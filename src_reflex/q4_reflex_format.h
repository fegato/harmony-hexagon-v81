/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_reflex_format.h — Q4RF v1 Binary Container Specification for Tier-0 Reflex Runtime
 *
 * Designed for Qwen3.5-0.8B (Apache-2.0, 24L = 18 Gated DeltaNet + 6 GQA,
 * 248,320 Qwen4 canonical vocab with optional 64K-pruned Q8 LM head + W4_G64/Q4_0 body,
 * ~380 MB RSS, 0% Hexagon NPU / VTCM lock).
 *
 * Binary layout (little-endian, 64-byte aligned tensor payloads):
 *   [0 .. 4096)                  q4_rf_header_t (padded to 4096B, CRC32 over [0..offsetof(header_crc32)))
 *   [tensor_table_off .. +N*64)  q4_rf_tensor_desc_t[tensor_count]
 *   [vocab_map_off .. +P*4)      optional uint32_t pruned_to_canon[pruned_vocab_size]
 *   [data_off .. file_size)      64-byte aligned tensor payloads
 *
 * Full integrity: payload_sha256 covers [data_off .. total_file_bytes) and is verified
 * at load time using ARMv8-A HW SHA-256 (AT_HWCAP & HWCAP_SHA2) with portable C11 fallback.
 */

#ifndef Q4_REFLEX_FORMAT_H
#define Q4_REFLEX_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Little-endian magic "Q4RF" */
#define Q4_RF_MAGIC              0x46523451u
#define Q4_RF_FMT_VERSION        1u
#define Q4_RF_HEADER_BYTES       4096u
#define Q4_RF_TENSOR_ALIGN       64u
#define Q4_RF_MAX_LAYERS         64u
#define Q4_RF_MAX_TENSORS        4096u

/* Canonical Qwen3.5-0.8B architecture defaults (all fields are header-driven at runtime) */
#define Q4_RF_QWEN35_08B_LAYERS           24u
#define Q4_RF_QWEN35_08B_HIDDEN           1024u
#define Q4_RF_QWEN35_08B_INTERMEDIATE     3584u
#define Q4_RF_QWEN35_08B_GQA_Q_HEADS      8u
#define Q4_RF_QWEN35_08B_GQA_KV_HEADS     2u
#define Q4_RF_QWEN35_08B_GQA_HEAD_DIM     256u
#define Q4_RF_QWEN35_08B_GDN_K_HEADS      16u
#define Q4_RF_QWEN35_08B_GDN_V_HEADS      16u
#define Q4_RF_QWEN35_08B_GDN_K_DIM        128u
#define Q4_RF_QWEN35_08B_GDN_V_DIM        128u
#define Q4_RF_QWEN35_08B_GDN_CONV_K       4u
#define Q4_RF_QWEN35_08B_FULL_ATTN_INT    4u
#define Q4_RF_QWEN35_08B_ROPE_ROT_DIM     64u     /* 0.25 * 256 */
#define Q4_RF_QWEN35_08B_ROPE_THETA       10000000.0f
#define Q4_RF_QWEN35_08B_VOCAB            248320u
#define Q4_RF_QWEN35_08B_PRUNED_VOCAB     65536u  /* 64K pruned head */

/* Header feature flags */
#define Q4_RF_FLAG_GDN_GATE_SIGMOID   (1u << 0) /* 0 = Qwen3.5 SiLU(z) [default], 1 = Qwen4 sigmoid(z) */
#define Q4_RF_FLAG_GDN_PAIR_GROUPED   (1u << 1) /* 0 = tiled vh % hk [default], 1 = grouped vh / (hv/hk) */
#define Q4_RF_FLAG_GQA_GATED          (1u << 2) /* 1 = double-width interleaved [q(HD)|gate(HD)] * sigmoid(gate) */
#define Q4_RF_FLAG_TIED_EMBED         (1u << 3) /* 1 = reuse token_embd as lm_head when ROLE_LM_HEAD absent */
#define Q4_RF_FLAG_PRUNED_VOCAB_MAP   (1u << 4) /* 1 = vocab_map_off maps pruned index -> canonical 248K ID */
#define Q4_RF_FLAG_RMSNORM_PLUS_ONE   (1u << 5) /* 1 = raw HF weights needing (1.0f + w) on RMSNorms */
#define Q4_RF_FLAG_HAS_PAYLOAD_SHA256 (1u << 6) /* 1 = payload_sha256 is populated & enforced */
#define Q4_RF_FLAG_GQA_QK_NORM        (1u << 7) /* 1 = per-head RMSNorm on GQA Q and K before RoPE */

/* Supported tensor quantization dtypes */
typedef enum q4_rf_qtype_e {
    Q4_RF_QT_F32    = 0, /* raw float32 [rows * cols * 4] */
    Q4_RF_QT_F16    = 1, /* IEEE-754 binary16 [rows * cols * 2] */
    Q4_RF_QT_Q8_ROW = 2, /* int8[rows * cols] + float32 scales[rows] (exact per-row sym Q8) */
    Q4_RF_QT_W4_G64 = 3, /* group-64 sym int4: rows * (cols/64) blocks of {uint16 d_fp16, uint8 qs[32]} (34 B/blk) */
    Q4_RF_QT_Q4_0   = 4  /* GGML Q4_0 group-32: rows * (cols/32) blocks of {uint16 d_fp16, uint8 qs[16]} (18 B/blk) */
} q4_rf_qtype_t;

/* Exact block byte sizes */
#define Q4_RF_W4_G64_GROUP      64u
#define Q4_RF_W4_G64_BLK_BYTES  34u /* 2B fp16 scale + 32B nibbles (lo=0..31, hi=32..63) */
#define Q4_RF_Q4_0_GROUP        32u
#define Q4_RF_Q4_0_BLK_BYTES    18u /* 2B fp16 scale + 16B nibbles (lo=0..15, hi=16..31) */

/* Canonical tensor role IDs (layer_id = -1 for global tensors, 0..num_layers-1 for per-layer) */
typedef enum q4_rf_role_e {
    Q4_RF_ROLE_NONE            = 0,

    /* Global tensors (layer_id == -1) */
    Q4_RF_ROLE_TOKEN_EMBD      = 1,  /* [vocab_rows, hidden_size] (F16 / Q8_ROW / W4_G64 / Q4_0 / F32) */
    Q4_RF_ROLE_OUTPUT_NORM     = 2,  /* [hidden_size] (F32 / F16) */
    Q4_RF_ROLE_LM_HEAD         = 3,  /* [head_vocab, hidden_size] (Q8_ROW / F16 / F32) */

    /* Shared per-layer norms & dense SwiGLU MLP (all layers 0..num_layers-1) */
    Q4_RF_ROLE_ATTN_NORM       = 10, /* [hidden_size] F32/F16 */
    Q4_RF_ROLE_FFN_NORM        = 11, /* [hidden_size] F32/F16 */
    Q4_RF_ROLE_FFN_GATE        = 12, /* [intermediate_size, hidden_size] */
    Q4_RF_ROLE_FFN_UP          = 13, /* [intermediate_size, hidden_size] */
    Q4_RF_ROLE_FFN_DOWN        = 14, /* [hidden_size, intermediate_size] */

    /* Gated DeltaNet (GDN) linear-attention layer tensors */
    Q4_RF_ROLE_GDN_QKV         = 20, /* [2*hk*dk + hv*dv, hidden_size] */
    Q4_RF_ROLE_GDN_GATE        = 21, /* [hv*dv, hidden_size] */
    Q4_RF_ROLE_GDN_BETA        = 22, /* [hv, hidden_size] (typically Q8_ROW or F32/F16) */
    Q4_RF_ROLE_GDN_ALPHA       = 23, /* [hv, hidden_size] (typically Q8_ROW or F32/F16) */
    Q4_RF_ROLE_GDN_CONV1D      = 24, /* [2*hk*dk + hv*dv, conv_k] F32/F16 (ne0=conv_k fastest) */
    Q4_RF_ROLE_GDN_SSM_A       = 25, /* [hv] F32 (already -exp(A_log) <= 0!) */
    Q4_RF_ROLE_GDN_DT_BIAS     = 26, /* [hv] F32 */
    Q4_RF_ROLE_GDN_NORM        = 27, /* [dv] F32/F16 (shared across hv heads, NEVER +1!) */
    Q4_RF_ROLE_GDN_OUT         = 28, /* [hidden_size, hv*dv] */

    /* Full GQA attention layer tensors */
    Q4_RF_ROLE_GQA_Q           = 40, /* [nq * hd * (gated ? 2 : 1), hidden_size] */
    Q4_RF_ROLE_GQA_K           = 41, /* [nkv * hd, hidden_size] */
    Q4_RF_ROLE_GQA_V           = 42, /* [nkv * hd, hidden_size] */
    Q4_RF_ROLE_GQA_O           = 43, /* [hidden_size, nq * hd] */
    Q4_RF_ROLE_GQA_Q_NORM      = 44, /* [hd] F32/F16 (optional when Q4_RF_FLAG_GQA_QK_NORM) */
    Q4_RF_ROLE_GQA_K_NORM      = 45  /* [hd] F32/F16 (optional when Q4_RF_FLAG_GQA_QK_NORM) */
} q4_rf_role_t;

/* Fixed 64-byte tensor descriptor */
typedef struct q4_rf_tensor_desc {
    uint32_t role_id;       /* q4_rf_role_t */
    int32_t  layer_id;      /* -1 for global, 0..num_layers-1 for per-layer */
    uint32_t qtype;         /* q4_rf_qtype_t */
    uint32_t flags;         /* reserved (0) */
    uint32_t rows;          /* output dim (ne1) or vector length */
    uint32_t cols;          /* input dim (ne0); 1 for 1D vectors */
    uint64_t file_offset;   /* byte offset from start of file (>= data_off, 64B aligned) */
    uint64_t byte_size;     /* exact byte length of tensor payload */
    uint32_t crc32;         /* optional IEEE 802.3 CRC32 (0 = not set) */
    uint32_t reserved[5];
} q4_rf_tensor_desc_t;

/* Fixed 4096-byte Q4RF v1 binary file header */
typedef struct q4_rf_header {
    uint32_t magic;                  /* Q4_RF_MAGIC */
    uint32_t version;                /* Q4_RF_FMT_VERSION */
    uint32_t header_bytes;           /* 4096 */
    uint32_t flags;                  /* Q4_RF_FLAG_* */

    /* Core transformer dimensions */
    uint32_t num_layers;             /* e.g. 24 (18 GDN + 6 GQA) */
    uint32_t hidden_size;            /* e.g. 1024 */
    uint32_t intermediate_size;      /* e.g. 3584 */
    uint32_t vocab_size;             /* canonical vocab size (e.g. 248320) */
    uint32_t pruned_vocab_size;      /* active LM-head/embed rows (<= vocab_size, e.g. 65536) */
    uint32_t max_context_len;        /* e.g. 4096..262144 */

    /* Full GQA parameters */
    uint32_t gqa_q_heads;            /* e.g. 8 */
    uint32_t gqa_kv_heads;           /* e.g. 2 */
    uint32_t gqa_head_dim;           /* e.g. 256 */
    uint32_t rope_rot_dim;           /* e.g. 64 (0.25 * 256) */
    float    rope_theta;             /* e.g. 10000000.0f */
    float    rms_norm_eps;           /* e.g. 1e-6f */

    /* Gated DeltaNet (GDN) parameters */
    uint32_t gdn_k_heads;            /* e.g. 16 */
    uint32_t gdn_v_heads;            /* e.g. 16 */
    uint32_t gdn_k_dim;              /* e.g. 128 */
    uint32_t gdn_v_dim;              /* e.g. 128 */
    uint32_t gdn_conv_kernel;        /* e.g. 4 */
    uint32_t full_attn_interval;     /* e.g. 4 (layer l is GQA if bit l in gqa_layer_mask or (l+1)%4==0) */

    /* Explicit 64-bit bitmask of GQA layers (bit l == 1 => GQA, 0 => GDN).
     * If 0, derived from full_attn_interval: ((l + 1) % full_attn_interval == 0). */
    uint64_t gqa_layer_mask;

    /* Special tokens */
    int32_t  bos_token_id;
    int32_t  eos_token_id;
    int32_t  pad_token_id;
    uint32_t reserved_tok;

    /* File layout offsets & counts */
    uint32_t tensor_count;
    uint32_t reserved_cnt;
    uint64_t tensor_table_off;       /* byte offset of q4_rf_tensor_desc_t[tensor_count] */
    uint64_t vocab_map_off;          /* byte offset of uint32_t[pruned_vocab_size] (0 if none) */
    uint64_t data_off;               /* byte offset of tensor data payload (>= 4096) */
    uint64_t total_file_bytes;       /* exact file size in bytes */

    /* Cryptographic integrity & provenance */
    uint8_t  payload_sha256[32];     /* FIPS 180-4 SHA-256 of [data_off .. total_file_bytes) */
    char     arch_name[32];          /* e.g. "qwen35-0.8b-reflex" */
    char     license_spdx[32];       /* e.g. "Apache-2.0" */
    char     quant_profile[32];      /* e.g. "w4g64-body-q8-head-64k" */

    /* Header integrity CRC32 over bytes [0 .. offsetof(q4_rf_header_t, header_crc32)) */
    uint32_t header_crc32;
    uint8_t  pad[4096u - 284u];
} q4_rf_header_t;

_Static_assert(sizeof(q4_rf_tensor_desc_t) == 64u, "q4_rf_tensor_desc_t must be 64 bytes");
_Static_assert(offsetof(q4_rf_header_t, header_crc32) == 280u, "q4_rf_header_t header_crc32 offset mismatch");
_Static_assert(sizeof(q4_rf_header_t) == Q4_RF_HEADER_BYTES, "q4_rf_header_t must be 4096 bytes");

/* Compute expected payload byte size for a tensor (0 on invalid/overflow) */
static inline uint64_t q4_rf_tensor_expected_bytes(uint32_t qtype, uint32_t rows, uint32_t cols) {
    if (rows == 0u || cols == 0u) return 0ULL;
    /* Both operands are uint32_t, so (uint64_t)rows * (uint64_t)cols <= (2^32-1)^2 < UINT64_MAX. */
    const uint64_t elems = (uint64_t)rows * (uint64_t)cols;
    switch (qtype) {
        case Q4_RF_QT_F32:
            if (elems > (UINT64_MAX / 4ULL)) return 0ULL;
            return elems * 4ULL;
        case Q4_RF_QT_F16:
            if (elems > (UINT64_MAX / 2ULL)) return 0ULL;
            return elems * 2ULL;
        case Q4_RF_QT_Q8_ROW: {
            const uint64_t sc_bytes = (uint64_t)rows * 4ULL;
            if (elems > UINT64_MAX - sc_bytes) return 0ULL;
            return elems + sc_bytes;
        }
        case Q4_RF_QT_W4_G64: {
            if ((cols & (Q4_RF_W4_G64_GROUP - 1u)) != 0u) return 0ULL;
            const uint64_t nblk = (uint64_t)rows * (uint64_t)(cols / Q4_RF_W4_G64_GROUP);
            if (nblk > (UINT64_MAX / Q4_RF_W4_G64_BLK_BYTES)) return 0ULL;
            return nblk * Q4_RF_W4_G64_BLK_BYTES;
        }
        case Q4_RF_QT_Q4_0: {
            if ((cols & (Q4_RF_Q4_0_GROUP - 1u)) != 0u) return 0ULL;
            const uint64_t nblk = (uint64_t)rows * (uint64_t)(cols / Q4_RF_Q4_0_GROUP);
            if (nblk > (UINT64_MAX / Q4_RF_Q4_0_BLK_BYTES)) return 0ULL;
            return nblk * Q4_RF_Q4_0_BLK_BYTES;
        }
        default:
            return 0ULL;
    }
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_REFLEX_FORMAT_H */
