/*
 * hvx_fitq2_v81.h — Production bare-metal Hexagon v81/v79/v85 HVX VLIW kernels
 * for Harmony V7 FITQ 2.0.0 Barbell codecs (fq1p5, fq3, fq4), fused in-kernel
 * block-128 dynamic A8 accumulation, direct 128B-aligned FP32 s_row epilogues,
 * and software-pipelined single-pass block-128 A8 quantization.
 *
 * Clean-room Apache-2.0 implementation derived from the normative FITQ 2.0.0
 * format specification by Morrowmake (https://github.com/Morrowmake/fitq,
 * Apache-2.0 / CC-BY-4.0).
 *
 * Harmony FTQ2 TILE32 layout (32 vertically stacked 16x16 tiles = 512 output
 * rows x 16 input cols per k-tile), stored transposed as uint32_t words[W][32]
 * with 128-byte alignment per word:
 *   - fq1p5 (1.50 bpw, V=8, Q2,    kS_c=12, f=0): W = 12 -> 1,536 B / k-tile
 *   - fq3   (3.00 bpw, V=4, Q2+1f, kS_c=8,  f=1): W = 24 -> 3,072 B / k-tile
 *   - fq4   (4.00 bpw, V=4, Q3+2f, kS_c=8,  f=2): W = 32 -> 4,096 B / k-tile
 *
 * Whole-token output layout per token: acc_out[r * 32 + lane] (512 int32_t,
 * 128B aligned), corresponding to canonical output row (lane * 16 + r).
 * Fused block-128 output layout per token: y_swz[r * 32 + lane] (512 floats,
 * 128B aligned), finalized by q4_hvx_fitq2_blk128_finish_f32_512_v81().
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef Q4_HVX_FITQ2_V81_H
#define Q4_HVX_FITQ2_V81_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Normative FITQ 2.0.0 Barbell Geometry & Mathematical Constants
 * ========================================================================= */
#define Q4_FITQ2_FQ1P5_TILE_BYTES   48u    /* 12 u32 words / 16x16 tile */
#define Q4_FITQ2_FQ3_TILE_BYTES     96u    /* 24 u32 words / 16x16 tile */
#define Q4_FITQ2_FQ4_TILE_BYTES     128u   /* 32 u32 words / 16x16 tile */

#define Q4_FITQ2_FQ1P5_KTILE_BYTES  1536u  /* 12 u32[32] HVX vectors */
#define Q4_FITQ2_FQ3_KTILE_BYTES    3072u  /* 16 coarse + 8 fine u32[32] */
#define Q4_FITQ2_FQ4_KTILE_BYTES    4096u  /* 16 coarse + 16 fine u32[32] */

#define Q4_FITQ2_TILE32_ROWS        512u   /* 32 vertical 16x16 tiles */
#define Q4_FITQ2_TILE32_KSTEP       16u    /* 16 input cols / k-tile */
#define Q4_FITQ2_BLK128_KTILES      8u     /* 8 k-tiles = 128 cols = 1 HVX vec */
#define Q4_FITQ2_BLK128_ELEMS       128u

#define Q4_FITQ2_FQ1P5_CENTRE_F32   15.0f  /* exact binary32 (c256 = 3840) */
#define Q4_FITQ2_FQ3_CENTRE_F32     19.0f  /* exact binary32 (c256 = 4864) */
#define Q4_FITQ2_FQ4_CENTRE_F32     28.5f  /* exact binary32 (c256 = 7296) */

#define Q4_FITQ2_FQ1P5_C256         3840
#define Q4_FITQ2_FQ3_C256           4864
#define Q4_FITQ2_FQ4_C256           7296

#define Q4_FITQ2_UNIT_FQ1P5_U32     0x3E19EED5u
#define Q4_FITQ2_UNIT_FQ3_U32       0x3E18A01Cu
#define Q4_FITQ2_UNIT_FQ4_U32       0x3DF62ACFu

/* =========================================================================
 * Batch Descriptor for Fused Block-128 Multi-Token Kernels (k=2, 4)
 * Passing a pointer keeps all Hexagon ABI arguments in r0..r4 (zero stack args)
 * and zero inner/outer stack spills.
 * ========================================================================= */
typedef struct q4_fitq2_blk128_batch_s {
    const float   *s_a_blk;    /* @0:  [k][blk_stride] block-128 scales (float) */
    const int32_t *sum_a_blk;  /* @4:  [k][blk_stride] block-128 sums (NULL => skip centre) */
    int32_t       *acc_tmp;    /* @8:  128B-aligned L1D workspace: k * 512 int32_t */
    uint32_t       a_stride;   /* @12: byte stride between tokens in a_s8 */
    uint32_t       blk_stride; /* @16: element stride between tokens in s_a_blk/sum_a_blk */
} q4_fitq2_blk128_batch_t;

#ifdef __hexagon__
_Static_assert(offsetof(q4_fitq2_blk128_batch_t, s_a_blk) == 0u,
               "q4_fitq2_blk128_batch_t.s_a_blk offset must be 0 on Hexagon ILP32");
_Static_assert(offsetof(q4_fitq2_blk128_batch_t, sum_a_blk) == 4u,
               "q4_fitq2_blk128_batch_t.sum_a_blk offset must be 4 on Hexagon ILP32");
_Static_assert(offsetof(q4_fitq2_blk128_batch_t, acc_tmp) == 8u,
               "q4_fitq2_blk128_batch_t.acc_tmp offset must be 8 on Hexagon ILP32");
_Static_assert(offsetof(q4_fitq2_blk128_batch_t, a_stride) == 12u,
               "q4_fitq2_blk128_batch_t.a_stride offset must be 12 on Hexagon ILP32");
_Static_assert(offsetof(q4_fitq2_blk128_batch_t, blk_stride) == 16u,
               "q4_fitq2_blk128_batch_t.blk_stride offset must be 16 on Hexagon ILP32");
#endif

/* =========================================================================
 * 1. fq1p5 (1.50 bpw, 48 B/tile, V=8, Q2, kS_c=12) — Full DFlash2 Ladder k=1,2,4,6,8
 *    tiles & acc_out MUST be 128B aligned; a_s8 MUST be 4B aligned.
 * ========================================================================= */
void q4_hvx_fitq2_fq1p5_tile32_k1_v81(const uint32_t *tiles,
                                      const int8_t *a_s8,
                                      int32_t *acc_out,
                                      uint32_t n_ktiles);

void q4_hvx_fitq2_fq1p5_tile32_k2_v81(const uint32_t *tiles,
                                      const int8_t *a_s8_2,
                                      uint32_t a_stride,
                                      int32_t *acc_out_2,
                                      uint32_t n_ktiles);

void q4_hvx_fitq2_fq1p5_tile32_k4_v81(const uint32_t *tiles,
                                      const int8_t *a_s8_4,
                                      uint32_t a_stride,
                                      int32_t *acc_out_4,
                                      uint32_t n_ktiles);

void q4_hvx_fitq2_fq1p5_tile32_k6_v81(const uint32_t *tiles,
                                      const int8_t *a_s8_6,
                                      uint32_t a_stride,
                                      int32_t *acc_out_6,
                                      uint32_t n_ktiles);

void q4_hvx_fitq2_fq1p5_tile32_k8_v81(const uint32_t *tiles,
                                      const int8_t *a_s8_8,
                                      uint32_t a_stride,
                                      int32_t *acc_out_8,
                                      uint32_t n_ktiles);

/* =========================================================================
 * 2. fq3 (3.00 bpw, 96 B/tile, V=4, Q2+1f, kS_c=8, delta=8) — Full Ladder k=1,2,4,6,8
 *    tiles & acc_out MUST be 128B aligned; a_s8 MUST be 4B aligned.
 * ========================================================================= */
void q4_hvx_fitq2_fq3_tile32_k1_v81(const uint32_t *tiles,
                                    const int8_t *a_s8,
                                    int32_t *acc_out,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq3_tile32_k2_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_2,
                                    uint32_t a_stride,
                                    int32_t *acc_out_2,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq3_tile32_k4_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_4,
                                    uint32_t a_stride,
                                    int32_t *acc_out_4,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq3_tile32_k6_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_6,
                                    uint32_t a_stride,
                                    int32_t *acc_out_6,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq3_tile32_k8_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_8,
                                    uint32_t a_stride,
                                    int32_t *acc_out_8,
                                    uint32_t n_ktiles);

/* =========================================================================
 * 3. fq4 (4.00 bpw, 128 B/tile, V=4, Q3+2f, kS_c=8, delta=4) — Zero-Bloat Wrappers
 *    1-packet tail-jump wrappers reusing 0-ULP-identical shipped t4 kernels
 *    (q4_hvx_fitq_t4_tile32_k{1,2,4,6,8}_v81) for use with FP32 s_row epilogue.
 * ========================================================================= */
void q4_hvx_fitq2_fq4_tile32_k1_v81(const uint32_t *tiles,
                                    const int8_t *a_s8,
                                    int32_t *acc_out,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq4_tile32_k2_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_2,
                                    uint32_t a_stride,
                                    int32_t *acc_out_2,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq4_tile32_k4_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_4,
                                    uint32_t a_stride,
                                    int32_t *acc_out_4,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq4_tile32_k6_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_6,
                                    uint32_t a_stride,
                                    int32_t *acc_out_6,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq4_tile32_k8_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_8,
                                    uint32_t a_stride,
                                    int32_t *acc_out_8,
                                    uint32_t n_ktiles);

/* =========================================================================
 * 4. FUSED In-Kernel Block-128 Dynamic A8 GEMV/GEMM (8 k-tiles / block)
 *    Computes swizzled FP32 partial output per token:
 *      y_swz[t, r] = sum_{b=0}^{n_blocks-1} ((float)acc_b[t, r] - centre * sum_a[t, b]) * s_a[t, b]
 *    - k=1: 100% register-resident v16..v31 across 8 k-tiles (0 B acc_tmp,
 *           0 int32 L1D stores/reloads!).
 *    - k=2, 4: kt=0 starts from #0 (0 acc_tmp zeroing/loads) + kt=1..6 +
 *              kt=7 flushes directly from registers into y_swz (0 int32 L1D
 *              round-trips vs whole-token!).
 *    Finalize each token with q4_hvx_fitq2_blk128_finish_f32_512_v81().
 * ========================================================================= */
void q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81(const uint32_t *tiles,
                                             const int8_t *a_s8,
                                             const float *s_a_blk,
                                             const int32_t *sum_a_blk,
                                             float *y_swz_out,
                                             uint32_t n_blocks);

void q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81(const uint32_t *tiles,
                                             const int8_t *a_s8_2,
                                             const q4_fitq2_blk128_batch_t *batch,
                                             float *y_swz_2,
                                             uint32_t n_blocks);

void q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81(const uint32_t *tiles,
                                             const int8_t *a_s8_4,
                                             const q4_fitq2_blk128_batch_t *batch,
                                             float *y_swz_4,
                                             uint32_t n_blocks);

void q4_hvx_fitq2_fq3_tile32_blk128_k1_v81(const uint32_t *tiles,
                                           const int8_t *a_s8,
                                           const float *s_a_blk,
                                           const int32_t *sum_a_blk,
                                           float *y_swz_out,
                                           uint32_t n_blocks);

void q4_hvx_fitq2_fq3_tile32_blk128_k2_v81(const uint32_t *tiles,
                                           const int8_t *a_s8_2,
                                           const q4_fitq2_blk128_batch_t *batch,
                                           float *y_swz_2,
                                           uint32_t n_blocks);

void q4_hvx_fitq2_fq3_tile32_blk128_k4_v81(const uint32_t *tiles,
                                           const int8_t *a_s8_4,
                                           const q4_fitq2_blk128_batch_t *batch,
                                           float *y_swz_4,
                                           uint32_t n_blocks);

void q4_hvx_fitq2_fq4_tile32_blk128_k1_v81(const uint32_t *tiles,
                                           const int8_t *a_s8,
                                           const float *s_a_blk,
                                           const int32_t *sum_a_blk,
                                           float *y_swz_out,
                                           uint32_t n_blocks);

void q4_hvx_fitq2_fq4_tile32_blk128_k4_v81(const uint32_t *tiles,
                                           const int8_t *a_s8_4,
                                           const q4_fitq2_blk128_batch_t *batch,
                                           float *y_swz_4,
                                           uint32_t n_blocks);

/* =========================================================================
 * 5. Direct 128B-Aligned FP32 s_row Epilogues & Block-128 A8 Quantizer
 * ========================================================================= */

/* Whole-token FP32 s_row epilogue (512 rows, 1.32x faster than FP16 s_row):
 *   y_out[row] = ((float)(acc_swz[r*32+lane] - bias_q) - bias_r) * scale_mul * s_row_f32[row]
 * acc_swz, s_row_f32, and y_out MUST be 128B aligned. */
void q4_hvx_fitq2_epilogue_f32_512_v81(const int32_t *acc_swz,
                                       const float *s_row_f32,
                                       float scale_mul,
                                       int32_t bias_q,
                                       float bias_r,
                                       float *y_out);

/* Fused block-128 final deswizzle + unit * s_row_f32 scaling (512 rows):
 *   y_out[row] = y_swz[r*32+lane] * unit_f32 * s_row_f32[row]
 * y_swz, s_row_f32, and y_out MUST be 128B aligned. */
void q4_hvx_fitq2_blk128_finish_f32_512_v81(const float *y_swz,
                                            const float *s_row_f32,
                                            float unit_f32,
                                            float *y_out);

/* Software-pipelined single-pass HVX block-128 dynamic A8 quantizer:
 *   - 4 HVX vecs (128 floats) stay register-resident per block (0 second load pass)
 *   - Exact FITQ 2.0.0 floor max(amax, 1e-8f), IEEE round-to-nearest-ties-to-even,
 *     clamp [-127, 127], and exact int32 sum_a[b]
 * x and q_out MUST be 128B aligned; scale_out and sum_a_out MUST be 4B aligned. */
void q4_hvx_fitq2_quant_blk128_i8_sum_v81(const float *x,
                                          uint32_t n_blocks,
                                          int8_t *q_out,
                                          float *scale_out,
                                          int32_t *sum_a_out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_HVX_FITQ2_V81_H */
