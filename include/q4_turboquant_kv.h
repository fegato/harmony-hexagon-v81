/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * include/q4_turboquant_kv.h - Harmony V8 RoPE-Isolated FWHT-64 Deterministic
 *                              Lloyd-Max TurboQuant KV Cache (TQ-K4V4 / TQ-K4V3
 *                              / TQ-K3V3, ZERO 1-bit QJL) + Compressed QSA R=4
 *                              Indexer (INT8_G128 & TQ-4b)
 *
 * Strictly valid ISO C11 (zero dynamic allocations, zero mutable global state,
 * binary-identical ABI across LP64 ARM64/x86-64 hosts and ILP32 Hexagon
 * v79/v81/v85 cDSP).
 *
 * Mathematical & Real-Data Design Basis (Qwen4-35B-A3B 10L QSA Geometry):
 *   - 10 QSA layers, 2 KV heads, 16 Q heads (GQA 8:1), head_dim = 256:
 *     RoPE dims [0..63] isolated in block 0; NoPE dims [64..255] in blocks 1..3.
 *   - Deterministic orthonormal FWHT-64 (H_64 = H_2^{\otimes 6} / 8):
 *     exact involution (FWHT64(FWHT64(x)) == x) and exact inner-product
 *     invariance (<FWHT64(q), FWHT64(k)> == <q, k>) per 64-dim block AFTER RoPE.
 *   - ZERO 1-bit QJL overhead: pure deterministic FWHT-64 + optimal Gaussian
 *     Lloyd-Max centroids (16-level 4-bit = 20.22 dB theoretical, 8-level 3-bit
 *     = 14.62 dB theoretical) is both faster on Hexagon HVX (vlut16/vshuff)
 *     and strictly lower KL on real Qwen4-35B-A3B 64K/128K attention.
 *   - ZERO per-token inverse FWHT during attention:
 *       1. Rotate Q ONCE via 4x FWHT-64 -> score <FWHT(q), dequant_lloyd(k_hat)>
 *          directly in Hadamard domain (0 inverse FWHT on K!).
 *       2. Accumulate O_had = sum_j P_j * dequant_lloyd(v_hat_j) directly in
 *          Hadamard domain (0 per-token inverse FWHT on V!), then apply ONE
 *          single 4x FWHT-64 to the final head output O.
 *   - Exact Per-Token Per-Layer KV Footprints (2 KV heads x head_dim=256):
 *       * TQ-K4V4: 2*(128+8) + 2*(128+4) = 536 B/tok*L (670 MiB @ 128K)
 *       * TQ-K4V3: 2*(128+8) + 2*( 96+4) = 472 B/tok*L (590 MiB @ 128K)
 *       * TQ-K3V3: 2*( 96+8) + 2*( 96+4) = 408 B/tok*L (510 MiB @ 128K)
 *   - Compressed QSA R=4 Pooled Indexer (idx_dim=128):
 *       * INT8_G128: 128 B int8 + 2 B FP16 scale         = 130 B/blk (2x vs BF16)
 *       * TQ-4b:      64 B 4-bit + 4 B (2x FP16 scales)  =  68 B/blk (4x vs BF16)
 *
 * Scope Disclosure:
 *   Standalone modular library for host C11 & Hexagon v79/v81/v85 cDSP
 *   (zero edits to dsp/qsa_attn.c, dsp/q4_dsp_main.c, or src/kv_spill.c).
 */
#ifndef Q4_TURBOQUANT_KV_H
#define Q4_TURBOQUANT_KV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define Q4_TQ_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define Q4_TQ_ALIGNAS(n)               alignas(n)
extern "C" {
#else
#define Q4_TQ_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define Q4_TQ_ALIGNAS(n)               _Alignas(n)
#endif

/* =========================================================================
 * 1. Canonical Constants, Exact Footprints & Status Codes
 * ========================================================================= */

#define Q4_TQ_QSA_LAYERS               10u    /* Qwen4-35B-A3B trunk QSA layers */
#define Q4_TQ_KV_HEADS                 2u     /* Qwen4-35B-A3B KV heads */
#define Q4_TQ_Q_HEADS                  16u    /* Qwen4-35B-A3B Q heads (GQA 8:1) */
#define Q4_TQ_HEAD_DIM                 256u   /* RoPE[0..63] + NoPE[64..255] */
#define Q4_TQ_BLOCK_DIM                64u    /* Exact RoPE/NoPE FWHT-64 block */
#define Q4_TQ_BLOCKS_PER_HEAD          4u     /* 256 / 64 = 4 independent blocks */
#define Q4_TQ_IDX_DIM                  128u   /* QSA R=4 pooled indexer dim */
#define Q4_TQ_IDX_BLOCKS_PER_VEC       2u     /* 128 / 64 = 2 FWHT-64 blocks */
#define Q4_TQ_IDX_R_BLOCK              4u     /* QSA R=4 tokens per indexer block */

#define Q4_TQ_ALLOTROPE_SINK_TOKS      32u    /* Allotrope FP16 sink tokens */
#define Q4_TQ_ALLOTROPE_RECENT_TOKS    128u   /* Allotrope FP16 recent tokens */
#define Q4_TQ_ALLOTROPE_SIDECAR_TOKS   160u   /* 32 + 128 FP16 sidecar tokens */

#define Q4_TQ_SUBNORMAL_FLOOR          1.0e-30f
#define Q4_TQ_FP16_MAX_FINITE          65504.0f
#define Q4_TQ_DEFAULT_ATTN_SCALE       0.0625f /* 1 / sqrt(256) */

/* Exact byte sizes per quantized 64-dim block / 256-dim KV head / 128-dim idx block */
#define Q4_TQ_BLK64_4B_DATA_BYTES      32u    /* 64 * 4b / 8 = 32 B */
#define Q4_TQ_BLK64_3B_DATA_BYTES      24u    /* 64 * 3b / 8 = 24 B */
#define Q4_TQ_K4_HEAD_BYTES            136u   /* 128 B 4b + 4*2 B FP16 per-64 scales */
#define Q4_TQ_K3_HEAD_BYTES            104u   /*  96 B 3b + 4*2 B FP16 per-64 scales */
#define Q4_TQ_V4_HEAD_BYTES            132u   /* 128 B 4b + 2*2 B FP16 per-128 scales */
#define Q4_TQ_V3_HEAD_BYTES            100u   /*  96 B 3b + 2*2 B FP16 per-128 scales */

/* Exact per-token per-layer KV byte sizes (2 KV heads x head_dim=256) */
#define Q4_TQ_K4V4_TOK_BYTES           536u   /* 2*136 + 2*132 */
#define Q4_TQ_K4V3_TOK_BYTES           472u   /* 2*136 + 2*100 */
#define Q4_TQ_K3V3_TOK_BYTES           408u   /* 2*104 + 2*100 */
#define Q4_TQ_BASELINE_K8V4_G64_BYTES  800u   /* 512 K + 256 V + 32 FP16 scales */
#define Q4_TQ_BASELINE_BF16_TOK_BYTES  2048u  /* 2*256*2 K + 2*256*2 V */

/* Exact per-block QSA R=4 indexer byte sizes (dim=128) */
#define Q4_TQ_IDX_BF16_BLK_BYTES       256u   /* 128 * 2 B */
#define Q4_TQ_IDX_INT8_BLK_BYTES       130u   /* 128 B int8 + 2 B FP16 scale */
#define Q4_TQ_IDX_TQ4B_BLK_BYTES       68u    /*  64 B 4b   + 4 B (2x FP16 scales) */

/* Return status codes */
#define Q4_TQ_OK                       0
#define Q4_TQ_ERR_INVALID_ARG          (-1)
#define Q4_TQ_ERR_NONFINITE            (-2)
#define Q4_TQ_ERR_OVERFLOW             (-3)

/* =========================================================================
 * 2. Enumerations & ABI-Fixed Packed Data Structures
 * ========================================================================= */

typedef enum q4_tq_kv_mode {
    Q4_TQ_KV_TQ_K4V4           = 0, /* 536 B/tok*L (670 MiB @ 128K) */
    Q4_TQ_KV_TQ_K4V3           = 1, /* 472 B/tok*L (590 MiB @ 128K) */
    Q4_TQ_KV_TQ_K3V3           = 2, /* 408 B/tok*L (510 MiB @ 128K) */
    Q4_TQ_KV_BASELINE_K8V4_G64 = 3, /* 800 B/tok*L Harmony K8V4_G64 baseline */
    Q4_TQ_KV_BASELINE_BF16     = 4  /* 2048 B/tok*L BF16/FP16 reference */
} q4_tq_kv_mode_t;

typedef enum q4_tq_idx_mode {
    Q4_TQ_IDX_BF16      = 0, /* 256 B/blk (80.00 MiB @ 128K) */
    Q4_TQ_IDX_INT8_G128 = 1, /* 130 B/blk (40.625 MiB @ 128K, 2x smaller) */
    Q4_TQ_IDX_TQ4B      = 2  /*  68 B/blk (21.25 MiB @ 128K, 4x smaller) */
} q4_tq_idx_mode_t;

/* Packed 256-dim K head (4-bit Lloyd-Max, 4 independent FWHT-64 blocks).
 * Layout of q[128]: for block b in 0..3 and i in 0..31:
 *   q[b*32 + i] = (code[b*64 + i] & 0xF) | ((code[b*64 + i + 32] & 0xF) << 4) */
typedef struct q4_tq_k4_head_s {
    uint8_t  q[128];        /* @0   Split-half 4-bit Lloyd-Max codes */
    uint16_t scale_f16[4];  /* @128 Per-64-block FP16 RMS scales (RoPE[0] + NoPE[1..3]) */
} q4_tq_k4_head_t;

/* Packed 256-dim K head (3-bit Lloyd-Max, 4 independent FWHT-64 blocks).
 * Layout of q[96]:
 *   q[0..63]  = low 2 bits packed across 4x64 split halves
 *   q[64..95] = high bit (bit 2) packed across 8x32 slices */
typedef struct q4_tq_k3_head_s {
    uint8_t  q[96];         /* @0   HVX-native 2+1 bitplane 3-bit Lloyd-Max codes */
    uint16_t scale_f16[4];  /* @96  Per-64-block FP16 RMS scales */
} q4_tq_k3_head_t;

/* Packed 256-dim V head (4-bit Lloyd-Max, 4x FWHT-64 blocks, 2x per-128 FP16 scales). */
typedef struct q4_tq_v4_head_s {
    uint8_t  q[128];        /* @0   Split-half 4-bit Lloyd-Max codes */
    uint16_t scale_f16[2];  /* @128 Half-head FP16 RMS scales ([0..127], [128..255]) */
} q4_tq_v4_head_t;

/* Packed 256-dim V head (3-bit Lloyd-Max, 4x FWHT-64 blocks, 2x per-128 FP16 scales). */
typedef struct q4_tq_v3_head_s {
    uint8_t  q[96];         /* @0   HVX-native 2+1 bitplane 3-bit Lloyd-Max codes */
    uint16_t scale_f16[2];  /* @96  Half-head FP16 RMS scales ([0..127], [128..255]) */
} q4_tq_v3_head_t;

/* Compressed QSA R=4 Indexer Block: INT8_G128 (exact 130 B/blk, 2x vs BF16). */
typedef struct q4_tq_idx_int8_blk_s {
    int8_t   q[128];        /* @0   Symmetric INT8 [-127..127] */
    uint16_t scale_f16;     /* @128 Per-128-dim FP16 amax/127 scale */
} q4_tq_idx_int8_blk_t;

/* Compressed QSA R=4 Indexer Block: TQ-4b (exact 68 B/blk, 4x vs BF16).
 * Layout of q[64]: 2 independent FWHT-64 blocks (32 B each, split-half nibbles). */
typedef struct q4_tq_idx_tq4b_blk_s {
    uint8_t  q[64];         /* @0   2x32 B split-half 4-bit Lloyd-Max codes */
    uint16_t scale_f16[2];  /* @64  Per-64-block FP16 RMS scales */
} q4_tq_idx_tq4b_blk_t;

Q4_TQ_STATIC_ASSERT(sizeof(q4_tq_k4_head_t)      == Q4_TQ_K4_HEAD_BYTES,      "q4_tq_k4_head_t must be 136 B");
Q4_TQ_STATIC_ASSERT(sizeof(q4_tq_k3_head_t)      == Q4_TQ_K3_HEAD_BYTES,      "q4_tq_k3_head_t must be 104 B");
Q4_TQ_STATIC_ASSERT(sizeof(q4_tq_v4_head_t)      == Q4_TQ_V4_HEAD_BYTES,      "q4_tq_v4_head_t must be 132 B");
Q4_TQ_STATIC_ASSERT(sizeof(q4_tq_v3_head_t)      == Q4_TQ_V3_HEAD_BYTES,      "q4_tq_v3_head_t must be 100 B");
Q4_TQ_STATIC_ASSERT(sizeof(q4_tq_idx_int8_blk_t) == Q4_TQ_IDX_INT8_BLK_BYTES, "q4_tq_idx_int8_blk_t must be 130 B");
Q4_TQ_STATIC_ASSERT(sizeof(q4_tq_idx_tq4b_blk_t) == Q4_TQ_IDX_TQ4B_BLK_BYTES, "q4_tq_idx_tq4b_blk_t must be 68 B");

/* Pre-rotated query head prepared ONCE per decode step for zero-inverse-FWHT Q.K scoring.
 * Holds both exact FP32 q_had[256] and Q11 vlut16-matched even/odd int16 lanes for HVX. */
typedef struct q4_tq_q_prep_s {
    Q4_TQ_ALIGNAS(128) float   q_had[Q4_TQ_HEAD_DIM];  /* 4x FWHT-64 rotated query */
    Q4_TQ_ALIGNAS(128) int16_t q_lo_even[64];          /* Q11 even lanes of lo-halves */
    Q4_TQ_ALIGNAS(128) int16_t q_lo_odd[64];           /* Q11 odd  lanes of lo-halves */
    Q4_TQ_ALIGNAS(128) int16_t q_hi_even[64];          /* Q11 even lanes of hi-halves */
    Q4_TQ_ALIGNAS(128) int16_t q_hi_odd[64];           /* Q11 odd  lanes of hi-halves */
    float                      q_blk_scale[4];         /* Per-64-block Q11 dequant scale */
    uint32_t                   valid;                  /* Non-zero when validly initialized */
    uint32_t                   reserved[3];
} q4_tq_q_prep_t;

/* Exact Memory Footprint Planner Input & Output */
typedef struct q4_tq_mem_cfg_s {
    uint32_t        n_qsa_layers;          /* Default 10 */
    uint32_t        kv_heads;              /* Default 2 */
    uint32_t        head_dim;              /* Default 256 (multiple of 128) */
    uint32_t        idx_dim;               /* Default 128 (multiple of 64) */
    uint32_t        idx_r_block;           /* Default 4 (QSA R=4 pooling) */
    uint32_t        context_len_toks;      /* Target context length (e.g. 16384..131072) */
    uint32_t        allotrope_sidecar_toks;/* Default 160 (32 sink + 128 recent FP16) */
    q4_tq_kv_mode_t kv_mode;
    q4_tq_idx_mode_t idx_mode;
} q4_tq_mem_cfg_t;

typedef struct q4_tq_mem_plan_s {
    uint32_t kv_bytes_per_tok_layer;
    uint32_t idx_bytes_per_block;
    uint64_t n_idx_blocks_per_layer;
    uint64_t kv_backing_bytes;
    uint64_t indexer_bytes;
    uint64_t kv_plus_indexer_bytes;
    uint64_t allotrope_sidecar_bytes;
    uint64_t allotrope_sidecar_net_delta_bytes;
    uint64_t total_with_sidecar_bytes;
    uint64_t baseline_bf16_kv_bytes;
    uint64_t baseline_bf16_idx_bytes;
    uint64_t baseline_bf16_total_bytes;
    uint64_t baseline_k8v4_total_bytes;
    double   kv_backing_mib;
    double   indexer_mib;
    double   kv_plus_indexer_mib;
    double   total_with_sidecar_mib;
    double   baseline_bf16_total_mib;
    double   compression_ratio_vs_bf16;
    double   compression_ratio_with_sidecar;
    double   compression_ratio_vs_k8v4;
} q4_tq_mem_plan_t;

/* =========================================================================
 * 3. Centroid Tables & Exact IEEE-754 FP16 / BF16 Helpers
 * ========================================================================= */

/* Read-only optimal Gaussian N(0,1) Lloyd-Max centroids (Max 1960):
 *   - 4-bit (16 levels): MSE = 0.009501, SQNR = 20.2223 dB
 *   - 3-bit ( 8 levels): MSE = 0.034548, SQNR = 14.6158 dB */
const float *q4_tq_lloyd4_centroids(void);
const float *q4_tq_lloyd3_centroids(void);

uint16_t q4_tq_f32_to_f16(float x);
float    q4_tq_f16_to_f32(uint16_t h);
uint16_t q4_tq_f32_to_bf16(float x);
float    q4_tq_bf16_to_f32(uint16_t b);

/* =========================================================================
 * 4. Deliverable 1: Deterministic RoPE-Isolated FWHT-64 Transform
 * ========================================================================= */

/* Exact normalized 64-point Sylvester Walsh-Hadamard transform (involution:
 * FWHT64(FWHT64(x)) == x, inner-product invariant <FWHT(q), FWHT(k)> == <q, k>).
 * Operates on `n_blocks` contiguous 64-float blocks (e.g. n_blocks=4 for
 * head_dim=256 AFTER RoPE so dims[0..63] stay strictly isolated from [64..255]).
 * Supports in-place (dst == src) or non-overlapping out-of-place.
 * Fails closed with Q4_TQ_ERR_NONFINITE (zeroing dst) on any NaN/Inf/overflow. */
int q4_tq_fwht64_f32(float *dst, const float *src, uint32_t n_blocks);

/* =========================================================================
 * 5. Deliverable 2: Optimal Gaussian Lloyd-Max Quantizers & Zero-Inverse-FWHT
 *    Hadamard-Domain Q.K Scoring and P.V Attention
 * ========================================================================= */

/* Single 64-float Hadamard-domain block quantize / dequantize primitives
 * (per-64-block FP16 RMS scale with NaN/Inf/subnormal < 1e-30f fail-closed guards). */
int q4_tq_quant_block64_4b(const float *x_had64,
                           uint8_t out_q32[Q4_TQ_BLK64_4B_DATA_BYTES],
                           uint16_t *out_scale_f16);
int q4_tq_dequant_block64_4b(const uint8_t q32[Q4_TQ_BLK64_4B_DATA_BYTES],
                             uint16_t scale_f16,
                             float out_had64[Q4_TQ_BLOCK_DIM]);

int q4_tq_quant_block64_3b(const float *x_had64,
                           uint8_t out_q24[Q4_TQ_BLK64_3B_DATA_BYTES],
                           uint16_t *out_scale_f16);
int q4_tq_dequant_block64_3b(const uint8_t q24[Q4_TQ_BLK64_3B_DATA_BYTES],
                             uint16_t scale_f16,
                             float out_had64[Q4_TQ_BLOCK_DIM]);

/* Full head_dim=256 K & V head quantize (applies 4x FWHT-64 + Lloyd-Max, 0 QJL)
 * and inverse-transformed dequantize (for verification/inspection). */
int q4_tq_quant_k4_head(const float *k_post_rope_256, q4_tq_k4_head_t *out_k);
int q4_tq_dequant_k4_head(const q4_tq_k4_head_t *k, float *out_k_256);

int q4_tq_quant_k3_head(const float *k_post_rope_256, q4_tq_k3_head_t *out_k);
int q4_tq_dequant_k3_head(const q4_tq_k3_head_t *k, float *out_k_256);

int q4_tq_quant_v4_head(const float *v_256, q4_tq_v4_head_t *out_v);
int q4_tq_dequant_v4_head(const q4_tq_v4_head_t *v, float *out_v_256);

int q4_tq_quant_v3_head(const float *v_256, q4_tq_v3_head_t *out_v);
int q4_tq_dequant_v3_head(const q4_tq_v3_head_t *v, float *out_v_256);

/* Rotate Q ONCE by 4x FWHT-64 and pack Q11 HVX lanes for zero-inverse-FWHT Q.K. */
int q4_tq_prepare_query_head(const float *q_post_rope_256, q4_tq_q_prep_t *out_q);

/* Score Q.K directly in Hadamard domain (ZERO inverse FWHT on K!).
 * If sel_pos == NULL, scores dense positions [0 .. n_toks-1] (requires n_toks <= cache_cap).
 * If sel_pos != NULL, scores gathered positions sel_pos[0 .. n_toks-1] (all < cache_cap). */
int q4_tq_score_k4_batch(const q4_tq_q_prep_t *q_prep,
                         const q4_tq_k4_head_t *k_cache,
                         const uint32_t *sel_pos,
                         uint32_t n_toks,
                         uint32_t cache_cap,
                         float attn_scale,
                         float *out_scores);

int q4_tq_score_k3_batch(const q4_tq_q_prep_t *q_prep,
                         const q4_tq_k3_head_t *k_cache,
                         const uint32_t *sel_pos,
                         uint32_t n_toks,
                         uint32_t cache_cap,
                         float attn_scale,
                         float *out_scores);

/* Weighted P.V accumulation in Hadamard domain (ZERO per-token inverse FWHT on V!)
 * followed by ONE single 4x FWHT-64 on the final accumulated head vector out_o_256. */
int q4_tq_pv_weighted_v4_head(const float *weights,
                              const q4_tq_v4_head_t *v_cache,
                              const uint32_t *sel_pos,
                              uint32_t n_toks,
                              uint32_t cache_cap,
                              float *out_o_256);

int q4_tq_pv_weighted_v3_head(const float *weights,
                              const q4_tq_v3_head_t *v_cache,
                              const uint32_t *sel_pos,
                              uint32_t n_toks,
                              uint32_t cache_cap,
                              float *out_o_256);

/* Complete zero-malloc tiled online-softmax single-head attention:
 *   - 1x FWHT-64 on Q
 *   - Hadamard-domain Q.K (0 inverse FWHT on K!)
 *   - Tiled online softmax (0 heap allocs!)
 *   - Hadamard-domain P.V (0 per-token inverse FWHT on V!)
 *   - 1x final FWHT-64 on O
 * If attn_scale <= 0.0f, defaults to Q4_TQ_DEFAULT_ATTN_SCALE (0.0625f). */
int q4_tq_attend_k4v4_head(const float *q_post_rope_256,
                           const q4_tq_k4_head_t *k_cache,
                           const q4_tq_v4_head_t *v_cache,
                           const uint32_t *sel_pos,
                           uint32_t n_toks,
                           uint32_t cache_cap,
                           float attn_scale,
                           float *out_o_256);

int q4_tq_attend_k4v3_head(const float *q_post_rope_256,
                           const q4_tq_k4_head_t *k_cache,
                           const q4_tq_v3_head_t *v_cache,
                           const uint32_t *sel_pos,
                           uint32_t n_toks,
                           uint32_t cache_cap,
                           float attn_scale,
                           float *out_o_256);

int q4_tq_attend_k3v3_head(const float *q_post_rope_256,
                           const q4_tq_k3_head_t *k_cache,
                           const q4_tq_v3_head_t *v_cache,
                           const uint32_t *sel_pos,
                           uint32_t n_toks,
                           uint32_t cache_cap,
                           float attn_scale,
                           float *out_o_256);

/* =========================================================================
 * 6. Deliverable 3: Compressed QSA R=4 Indexer (INT8_G128 & TQ-4b)
 * ========================================================================= */

int q4_tq_idx_quant_int8(const float *pooled_128, q4_tq_idx_int8_blk_t *out_blk);
int q4_tq_idx_dequant_int8(const q4_tq_idx_int8_blk_t *blk, float out_128[Q4_TQ_IDX_DIM]);
int q4_tq_idx_score_int8(const float *q_idx_128,
                         const q4_tq_idx_int8_blk_t *blocks,
                         uint32_t n_blocks,
                         float *out_scores);

int q4_tq_idx_quant_tq4b(const float *pooled_128, q4_tq_idx_tq4b_blk_t *out_blk);
int q4_tq_idx_dequant_tq4b(const q4_tq_idx_tq4b_blk_t *blk, float out_128[Q4_TQ_IDX_DIM]);
int q4_tq_idx_score_tq4b(const float *q_idx_128,
                         const q4_tq_idx_tq4b_blk_t *blocks,
                         uint32_t n_blocks,
                         float *out_scores);

/* Reference BF16 indexer scorer & K8V4_G64 baseline for exact A/B parity & cycle checks. */
int q4_tq_idx_score_bf16_ref(const float *q_idx_128,
                             const uint16_t *bf16_blocks,
                             uint32_t n_blocks,
                             float *out_scores);

/* =========================================================================
 * 7. Deliverable 4: Exact Overflow-Safe Memory Footprint Planner
 * ========================================================================= */

void q4_tq_mem_cfg_qwen4_default(q4_tq_mem_cfg_t *cfg,
                                 uint32_t context_len_toks,
                                 q4_tq_kv_mode_t kv_mode,
                                 q4_tq_idx_mode_t idx_mode);

int q4_tq_plan_memory(const q4_tq_mem_cfg_t *cfg, q4_tq_mem_plan_t *out_plan);

#ifdef __cplusplus
}
#endif

#endif /* Q4_TURBOQUANT_KV_H */
