/*
 * q4_fitq_v81.h — Bare-metal Hexagon v81 HVX VLIW assembly kernels for
 * Harmony Quant v4 FITQ 1.0 zero-LUT direct-INT8 trellis codecs (t2 & t4).
 *
 * Clean-room Apache-2.0 implementation derived from the normative FITQ 1.0
 * format specification by Morrowmake (https://github.com/Morrowmake/fitq,
 * commit 06529180b5362799fbd9252a6b619152e55c26aa, Apache-2.0 / CC-BY-4.0).
 *
 * Harmony FITQ_TILE32 layout (32 vertically stacked 16x16 tiles = 512 output
 * rows x 16 input cols per k-tile), stored transposed as uint32_t words[W_c][32]
 * with 128-byte alignment per word:
 *   - t2 (2.0 bpw SyAv):      W_c = 16 -> 2,048 B / k-tile
 *   - t4 (4.0 bpw Q3 split):  W_c = 32 -> 4,096 B / k-tile (16 coarse + 16 fine)
 * Output accumulator layout per token: acc_out[r * 32 + lane] (512 int32_t,
 * 128B aligned), corresponding to canonical output row (lane * 16 + r).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef Q4_FITQ_V81_H
#define Q4_FITQ_V81_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_FITQ_T2_KTILE_BYTES   2048u /* 16 u32[32] vectors */
#define Q4_FITQ_T2P5_KTILE_BYTES 2560u /* 20 u32[32] vectors */
#define Q4_FITQ_T3_KTILE_BYTES   3072u /* 24 u32[32] vectors */
#define Q4_FITQ_T4_KTILE_BYTES   4096u /* 16 coarse + 16 fine u32[32] vectors */
#define Q4_FITQ_TILE32_ROWS     512u  /* 32 vertical 16x16 tiles */
#define Q4_FITQ_TILE32_KSTEP    16u   /* 16 input cols per k-tile */

#define Q4_FITQ_SYAV_C256       32347
#define Q4_FITQ_T4_C256         7296
#define Q4_FITQ_SYAV_C_F32      126.35546875f /* 32347 / 256, exact binary32 */
#define Q4_FITQ_T4_C_F32        28.5f         /*  7296 / 256, exact binary32 */

#define Q4_FITQ_UNIT_T2_F32     0.018788149f  /* upstream FITQ 1.0 commit 06529180b5 */
#define Q4_FITQ_UNIT_T2P5_F32   0.020539405f  /* 0x3CA84241 */
#define Q4_FITQ_UNIT_T3_F32     0.020899745f  /* 0x3CAB35F1 */
#define Q4_FITQ_UNIT_T4_F32     0.12019884f

/* Single-token t2 (2.0 bpw SyAv) GEMV across n_ktiles (K = 16 * n_ktiles).
 * Keeps all 16 int32x32 accumulators (v16..v31) resident; 0 inner spills.
 * tiles and acc_out MUST be 128B aligned; a_s8 MUST be 4B aligned. */
void q4_hvx_fitq_t2_tile32_k1_v81(const uint32_t *tiles,
                                  const int8_t *a_s8,
                                  int32_t *acc_out,
                                  uint32_t n_ktiles);

/* Lockstep 2-token t2 GEMV: decodes each 128w block once for 2 tokens.
 * a_s8_2 points to token 0 (token 1 at a_s8_2 + a_stride; both 4B aligned).
 * acc_out_2 stores 2 contiguous 512-int32 slices (128B aligned, 4,096 B). */
void q4_hvx_fitq_t2_tile32_k2_v81(const uint32_t *tiles,
                                  const int8_t *a_s8_2,
                                  uint32_t a_stride,
                                  int32_t *acc_out_2,
                                  uint32_t n_ktiles);

/* Lockstep 4-token t2 GEMV (MTP d=3, DFlash2 d=4, prefill): decodes each
 * 128w block once for 4 tokens. a_s8_4 token t is at a_s8_4 + t * a_stride.
 * acc_out_4 stores 4 contiguous 512-int32 slices (128B aligned, 8,192 B). */
void q4_hvx_fitq_t2_tile32_k4_v81(const uint32_t *tiles,
                                  const int8_t *a_s8_4,
                                  uint32_t a_stride,
                                  int32_t *acc_out_4,
                                  uint32_t n_ktiles);

/* Wave-7 (Arm 24a): t2p5 (2.5 bpw SyAv, kS=10, W=20 u32 = 2,560 B/FITQ32) k1/k2/k4. */
void q4_hvx_fitq_t2p5_tile32_k1_v81(const uint32_t *tiles,
                                    const int8_t *a_s8,
                                    int32_t *acc_out,
                                    uint32_t n_ktiles);
void q4_hvx_fitq_t2p5_tile32_k2_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_2,
                                    uint32_t a_stride,
                                    int32_t *acc_out_2,
                                    uint32_t n_ktiles);
void q4_hvx_fitq_t2p5_tile32_k4_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_4,
                                    uint32_t a_stride,
                                    int32_t *acc_out_4,
                                    uint32_t n_ktiles);

/* Wave-7 (Arm 24a): t3 (3.0 bpw SyAv, kS=12, W=24 u32 = 3,072 B/FITQ32) k1/k2/k4. */
void q4_hvx_fitq_t3_tile32_k1_v81(const uint32_t *tiles,
                                  const int8_t *a_s8,
                                  int32_t *acc_out,
                                  uint32_t n_ktiles);
void q4_hvx_fitq_t3_tile32_k2_v81(const uint32_t *tiles,
                                  const int8_t *a_s8_2,
                                  uint32_t a_stride,
                                  int32_t *acc_out_2,
                                  uint32_t n_ktiles);
void q4_hvx_fitq_t3_tile32_k4_v81(const uint32_t *tiles,
                                  const int8_t *a_s8_4,
                                  uint32_t a_stride,
                                  int32_t *acc_out_4,
                                  uint32_t n_ktiles);

/* Single-token t4 (4.0 bpw Q3 split trellis, q in [0..57]) GEMV.
 * Software-pipelined phase-major across all 16 accumulators; 0 inner spills.
 * tiles and acc_out MUST be 128B aligned; a_s8 MUST be 4B aligned. */
void q4_hvx_fitq_t4_tile32_k1_v81(const uint32_t *tiles,
                                  const int8_t *a_s8,
                                  int32_t *acc_out,
                                  uint32_t n_ktiles);

/* Lockstep 2-token t4 GEMV: decodes each 128w block once for 2 tokens.
 * a_s8_2 points to token 0 (token 1 at a_s8_2 + a_stride; both 4B aligned).
 * acc_out_2 stores 2 contiguous 512-int32 slices (128B aligned, 4,096 B). */
void q4_hvx_fitq_t4_tile32_k2_v81(const uint32_t *tiles,
                                  const int8_t *a_s8_2,
                                  uint32_t a_stride,
                                  int32_t *acc_out_2,
                                  uint32_t n_ktiles);

/* Lockstep 4-token t4 GEMV (MTP d=3, DFlash2 d=4, prefill): decodes each
 * 128w block once for 4 tokens. a_s8_4 token t is at a_s8_4 + t * a_stride.
 * acc_out_4 stores 4 contiguous 512-int32 slices (128B aligned, 8,192 B). */
void q4_hvx_fitq_t4_tile32_k4_v81(const uint32_t *tiles,
                                  const int8_t *a_s8_4,
                                  uint32_t a_stride,
                                  int32_t *acc_out_4,
                                  uint32_t n_ktiles);

/* Wave 3C-2 (D1b): 1x-weight-read Lockstep 8-token t4 GEMV (B=5..8 verify & DFlash2 draft).
 * acc_out_8 stores 8 contiguous 512-int32 slices (128B aligned, 16,384 B). */
void q4_hvx_fitq_t4_tile32_k8_v81(const uint32_t *tiles,
                                  const int8_t *a_s8_8,
                                  uint32_t a_stride,
                                  int32_t *acc_out_8,
                                  uint32_t n_ktiles);

/* Pure-Assembly Mastery Wave: 1x-weight-read Lockstep 6-token t4 GEMV (M=5..6 verify, 0 dummy toks).
 * acc_out_6 stores 6 contiguous 512-int32 slices (128B aligned, 12,288 B). */
void q4_hvx_fitq_t4_tile32_k6_v81(const uint32_t *tiles,
                                  const int8_t *a_s8_6,
                                  uint32_t a_stride,
                                  int32_t *acc_out_6,
                                  uint32_t n_ktiles);

/* Deswizzle acc_swz[r * 32 + lane] -> contiguous y_out[lane * 16 + r] (512 rows):
 *   y_out[row] = ((float)(acc - bias_q) - bias_r) * scale_mul * fp16_nonftz(s_row_f16[row])
 * where (int64_t)sum_a * c256 == 256 * bias_q + round(256 * bias_r), avoiding
 * int32 bias overflow and FP32 DC catastrophic cancellation at large K. */
void q4_hvx_fitq_epilogue_512_v81(const int32_t *acc_swz,
                                  const uint16_t *s_row_f16,
                                  float scale_mul,
                                  int32_t sum_a,
                                  int32_t c256,
                                  float *y_out);
#ifdef __hexagon__
void q4_hvx_fitq_epilogue_512_asm_v81(const int32_t *acc_swz,
                                      const uint16_t *s_row_f16,
                                      float scale_mul,
                                      int32_t bias_q,
                                      float bias_r,
                                      float *y_out);
#endif

/* Orthonormal input sign + FWHT-512 (H_512 / sqrt(512) after diag(s_in)).
 * Bit (i & 7) of in_sign_bits[i >> 3] == 1 negates element i. x is 128B aligned. */
void q4_hvx_fwht512_presign_f32_v81(float *x,
                                    const uint8_t *in_sign_bits,
                                    uint32_t n_blocks);

/* Orthonormal input sign + FWHT-128 (H_128 / sqrt(128) after diag(s_in)). */
void q4_hvx_fwht128_presign_f32_v81(float *x,
                                    const uint8_t *in_sign_bits,
                                    uint32_t n_blocks);

/* Orthonormal output FWHT-128 + post-sign (diag(s_out) after H_128 / sqrt(128)). */
void q4_hvx_fwht128_postsign_f32_v81(float *x,
                                     const uint8_t *out_sign_bits,
                                     uint32_t n_blocks);

/* Symmetric per-vector int8 quantization (clamp [-127, 127], RNE) + exact int32 sum_a. */
void q4_hvx_quant_vec_i8_sum(const float *x,
                             uint32_t K,
                             int8_t *q_out,
                             float *scale_out,
                             int32_t *sum_a_out);

/* C2/C3 bare-metal fused pre-sign + FWHT-512 + int8 quant + sum_a (no memcpy,
 * no 1/sqrt(512) multiply, no separate amax pass; n_blocks==1 is 100% in-register). */
void q4_hvx_fwht512_quant_i8_sum_v81(const float *x_in,
                                     const uint8_t *in_sign_bits,
                                     uint32_t n_blocks,
                                     float *xrot_tmp,
                                     int8_t *q_out,
                                     float *scale_out,
                                     int32_t *sum_a_out);

/* ROADMAP C2: 100% register-resident (v0..v15) fused SiLU(gate)*up*pre_sign ->
 * 9-stage vdeal FWHT-512 -> int8 quant + sum_a for 512-wide FITQ down_proj. */
void q4_hvx_swiglu_fwht512_quant_i8_sum_v81(const float *gate_512,
                                            const float *up_512,
                                            const uint8_t *in_sign_bits_64,
                                            int8_t *q_out_512,
                                            float *scale_out,
                                            int32_t *sum_a_out);

/* 128B-aligned heap workspace for FITQ forward (keeps all caller stack frames < 1 KiB
 * on the FastRPC ring thread and keeps all VTCM-copied headers/tables 128B-aligned). */
typedef struct __attribute__((aligned(128))) q4_fitq_scratch_s {
    int32_t  acc[12u * 4u * 512u];/* 98,304 B split-K partial accumulator (up to 12 splits for v79 6T Down) */
    float    xrot[2048u];         /*  8,192 B FWHT rotation buffer */
    uint16_t srow[2048u];         /*  4,096 B down_proj row scales (or gate+up) */
    int8_t   xq[4u * 512u];       /*  2,048 B down_proj quantized batch (step <= 4) */
    uint8_t  hdr0[128u];          /*    128 B aligned FTQ1 header copy 0 */
    uint8_t  hdr1[128u];          /*    128 B aligned FTQ1 header copy 1 */
    uint8_t  insign0[256u];       /*    256 B aligned in_signs copy 0 */
    uint8_t  insign1[256u];       /*    256 B aligned in_signs copy 1 */
    uint8_t  outsign0[256u];      /*    256 B aligned out_signs copy 0 */
    uint8_t  outsign1[256u];      /*    256 B aligned out_signs copy 1 */
} q4_fitq_scratch_t;

/* 128B HVX vmem copy helper (zero scalar VTCM reads when reading FTQ1 headers/tables,
 * including < 128 B 128B-aligned padded payloads such as 64 B down_proj in_signs). */
void q4_fitq_copy_128b(void *dst, const void *src, uint32_t n_bytes);

/* Arm 21a (§1): Exported building blocks for Persistent Layer-MoE FITQ Sub-Megakernel. */
struct q4_fitq_mat_hdr_s;
uint32_t q4_fitq_tile_words_u32(uint32_t code_id);
int  q4_fitq_read_validate_hdr(const uint8_t *mat_base, uint32_t mat_max_bytes,
                               uint32_t exp_rows, uint32_t exp_cols,
                               struct q4_fitq_mat_hdr_s *hdr);
void q4_fitq_copy_section_safe(void *dst, const uint8_t *base,
                               uint32_t off, uint32_t n_bytes, uint32_t cap);
void q4_fitq_run_slice(const uint32_t *tiles_ptr, uint32_t code_id,
                       const int8_t *a_ptr, uint32_t a_stride,
                       int32_t *acc_dst, uint32_t kt_cnt, uint32_t step, int use_hvx);
void q4_fitq_acc_add_512(int32_t *dst, const int32_t *src);
void q4_fitq_rot_in_inplace(float *x, uint32_t n_cols, uint16_t rot_in, const uint8_t *in_signs);
void q4_fitq_rot_out_inplace(float *y, uint32_t n_rows, uint16_t rot_out, const uint8_t *out_signs);

/* Single-token or batched (nt <= 64) FTQ1 matrix forward (q4_fitq_ops.c).
 * scratch may be NULL (falls back to lazy 128B-aligned heap alloc/free). */
struct q4_dsp_session;
int q4_fitq_mat_forward_f32(struct q4_dsp_session *sess,
                            const uint8_t *mat_base,
                            uint32_t mat_max_bytes,
                            uint32_t exp_rows,
                            uint32_t exp_cols,
                            const float *x_f32,
                            const int8_t *preq_x,
                            const float *preq_scale,
                            const int32_t *preq_sum,
                            uint32_t nt,
                            int use_ref,
                            q4_fitq_scratch_t *scratch,
                            float *y_out);

/* Fused parallel gate+up FTQ1 forward sharing 1 dispatch across 8 workers (4+4 split-K). */
int q4_fitq_gate_up_forward_f32(struct q4_dsp_session *sess,
                                const uint8_t *gate_base,
                                uint32_t gate_max_bytes,
                                const uint8_t *up_base,
                                uint32_t up_max_bytes,
                                uint32_t inter,
                                uint32_t dim,
                                const int8_t *x_q,
                                const float *x_scale,
                                const int32_t *x_sum,
                                uint32_t nt,
                                int use_ref,
                                q4_fitq_scratch_t *scratch,
                                float *g_out,
                                float *u_out);

/* =========================================================================
 * Harmony V7 Phase-D: FITQ 2.0.0 ("FTQ2", Q4_LAYOUT_HVX_FITQ2_32 = 10)
 * Production Runtime API (100% additive; FITQ 1.0 FTQ1 paths unchanged!)
 * ========================================================================= */
struct q4_fitq2_mat_hdr_s;

typedef struct __attribute__((aligned(128))) q4_fitq2_scratch_s {
    int32_t acc[12u * 8u * 512u];         /* 196,608 B: up to 12 tasks x k=8 x 512 (i32 or f32 y_swz) */
    int32_t blk_acc_tmp[12u * 4u * 512u]; /*  98,304 B: per-worker fused blk128 k2/k4 acc_tmp (12x8 KiB) */
    float   xrot[2048u];                  /*   8,192 B: FWHT rotation buffer */
    float   srow_f32[2048u];              /*   8,192 B: aligned FP32 s_row copy */
    float   srow_pad[512u];               /*   2,048 B: zero-padded s_row for partial (<512) final band */
    float   y_pad[512u];                  /*   2,048 B: aligned epilogue staging for partial/unaligned band */
    int8_t  xq[8u * 2048u];               /*  16,384 B: quantized activations up to k=8 x K=2048 */
    float   sc_blk[8u * 128u];            /*   4,096 B: block A8 scales up to k=8 x 128 blocks */
    int32_t sum_blk[8u * 128u];           /*   4,096 B: block A8 sum_a up to k=8 x 128 blocks */
    uint8_t hdr0[128u];                   /*     128 B: aligned FTQ2 header 0 */
    uint8_t hdr1[128u];                   /*     128 B: aligned FTQ2 header 1 */
    uint8_t insign0[512u];                /*     512 B: aligned in_signs copy 0 (up to K=4096) */
    uint8_t insign1[512u];                /*     512 B: aligned in_signs copy 1 (up to K=4096) */
    uint8_t outsign0[512u];               /*     512 B: aligned out_signs copy 0 (up to N=4096) */
    uint8_t outsign1[512u];               /*     512 B: aligned out_signs copy 1 (up to N=4096) */
} q4_fitq2_scratch_t;

int      q4_fitq2_is_fast_barbell_code(uint32_t code_id);
int32_t  q4_fitq2_code_c256(uint32_t code_id);
uint32_t q4_fitq2_eff_a8_block(uint32_t n_cols, uint16_t a8_block_size);
int      q4_fitq2_read_validate_hdr(const uint8_t *mat_base, uint32_t mat_max_bytes,
                                    uint16_t exp_qtype, uint32_t exp_rows, uint32_t exp_cols,
                                    struct q4_fitq2_mat_hdr_s *hdr);

void q4_fitq2_quant_blk128_i8_sum(const float *x, uint32_t n_blocks,
                                  int8_t *q_out, float *scale_out, int32_t *sum_a_out);
void q4_fitq2_quant_a8_blocks(const float *x, uint32_t K, uint32_t b_a8,
                              int8_t *q_out, float *scale_out, int32_t *sum_a_out,
                              int use_hvx);
void q4_fitq2_epilogue_f32_512(const int32_t *acc_swz, const float *s_row_f32,
                               float scale_mul, int32_t sum_a, int32_t c256,
                               float *y_out, int use_hvx);
void q4_fitq2_blk128_finish_f32_512(const float *y_swz, const float *s_row_f32,
                                    float unit_f32, float *y_out, int use_hvx);
void q4_fitq2_f32_acc_add_512(float *dst, const float *src);

void q4_fitq2_run_whole_slice(const uint32_t *tiles_ptr, uint32_t code_id,
                              const int8_t *a_ptr, uint32_t a_stride,
                              int32_t *acc_dst, uint32_t kt_cnt,
                              uint32_t step, int use_hvx,
                              uint32_t st_stride_u32);
void q4_fitq2_run_blk128_slice(const uint32_t *tiles_ptr, uint32_t code_id,
                               const int8_t *a_ptr, uint32_t a_stride,
                               const float *s_a_blk, const int32_t *sum_a_blk,
                               uint32_t blk_stride, int32_t *acc_tmp,
                               float *y_swz_dst, uint32_t n_blocks,
                               uint32_t step, int use_hvx,
                               uint32_t st_stride_u32);
void q4_fitq2_run_blk_generic_slice(const uint32_t *tiles_ptr, uint32_t code_id,
                                    const int8_t *a_ptr, uint32_t a_stride,
                                    const float *s_a_blk, const int32_t *sum_a_blk,
                                    uint32_t blk_stride, int32_t *acc_tmp,
                                    float *y_swz_dst, uint32_t n_blocks,
                                    uint32_t kt_per_blk, uint32_t step,
                                    int use_hvx, uint32_t st_stride_u32);

/* Full FTQ2 matrix forward (supports all 16 codes fq0p5..fq6+plain8, block-128 & whole-token
 * A8, arbitrary pow2 rot_in/rot_out + signs, non-512 n_rows, row slices, and y_stride). */
int q4_fitq2_mat_forward_slice_f32(struct q4_dsp_session *sess,
                                   const uint8_t *mat_base,
                                   uint32_t mat_max_bytes,
                                   uint16_t exp_qtype,
                                   uint32_t exp_rows,
                                   uint32_t exp_cols,
                                   uint32_t row_start,
                                   uint32_t row_count,
                                   const float *x_f32,
                                   const int8_t *preq_x,
                                   const float *preq_scale,
                                   const int32_t *preq_sum,
                                   uint32_t preq_b_a8,
                                   uint32_t nt,
                                   int use_ref,
                                   q4_fitq2_scratch_t *scratch,
                                   float *y_out,
                                   uint32_t y_stride);

int q4_fitq2_mat_forward_f32(struct q4_dsp_session *sess,
                             const uint8_t *mat_base,
                             uint32_t mat_max_bytes,
                             uint16_t exp_qtype,
                             uint32_t exp_rows,
                             uint32_t exp_cols,
                             const float *x_f32,
                             const int8_t *preq_x,
                             const float *preq_scale,
                             const int32_t *preq_sum,
                             uint32_t preq_b_a8,
                             uint32_t nt,
                             int use_ref,
                             q4_fitq2_scratch_t *scratch,
                             float *y_out);

/* Fused parallel gate+up FTQ2 forward sharing 1 dispatch across workers (supports mixed
 * gate/up codes, whole-token k=1..8 AND fused block-128 A8 k=1..4!). */
int q4_fitq2_gate_up_forward_f32(struct q4_dsp_session *sess,
                                 const uint8_t *gate_base,
                                 uint32_t gate_max_bytes,
                                 uint16_t gate_qtype,
                                 const uint8_t *up_base,
                                 uint32_t up_max_bytes,
                                 uint16_t up_qtype,
                                 uint32_t inter,
                                 uint32_t dim,
                                 const int8_t *x_q,
                                 const float *x_scale,
                                 const int32_t *x_sum,
                                 uint32_t b_a8,
                                 uint32_t nt,
                                 int use_ref,
                                 q4_fitq2_scratch_t *scratch,
                                 float *g_out,
                                 float *u_out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_FITQ_V81_H */
