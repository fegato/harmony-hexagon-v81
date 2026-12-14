/* SPDX-License-Identifier: Apache-2.0 */
#ifndef BS_HMX_KERNELS_H
#define BS_HMX_KERNELS_H

#include <stdint.h>

/* ============================================================================
 * Prototype zero-spill Hexagon v81/v79 HVX + HMX kernels for Rule #1 Gates
 * BS-S2 (HMX QSA FlashAttention) and BS-S3 (W8A8 64-row U8xS8 G=64 Prefill).
 * ============================================================================ */

/* Convert 64 FP32 values (e.g., softmax P in [0, 1]) -> 64 IEEE FP16 (128 B). */
void bs_hvx_f32_to_f16_64_v81(const float *src_64_128b, uint16_t *dst_64_128b);

/* Convert 256 FP32 values * inv_scale -> 256 IEEE FP16 (512 B). */
void bs_hvx_f32_to_f16_scale_256_v81(const float *src_256_128b,
                                     uint16_t *dst_256_128b,
                                     float inv_scale);

/* Non-FTZ FP16 -> FP32 * row_scale + accumulate into o_acc[256]. */
void bs_hvx_f16_to_f32_scale_acc_256_v81(float *o_acc_256_128b,
                                         const uint16_t *o_f16_256_128b,
                                         float row_scale);

/* Pure-HVX max(|x|) over n_mult32 floats (0 B frame, 0 spills). */
float bs_hvx_amax_f32_v81(const float *src_128b, uint32_t n_mult32);

/* Pure-HVX exact signed FP32 max over 64 floats (0 B frame, 0 spills). */
float bs_hvx_max64_f32_v81(const float *src_64_128b);

/* Pure-HVX exact FP32 sum over 64 floats (0 B frame, 0 spills). */
float bs_hvx_sum64_f32_v81(const float *src_64_128b);

/* Quantize ng G=64 groups of FP32 -> uint8_t in [1..255] (u8 >= 1 clamp, NG-ISA-12 safe)
 * and write per-group scale sx[g] = amax / 127.0f.
 * If src_f32 == NULL, fills zero-point 128 and sx = 0.0f. */
void bs_hmx_quant_act_u8_row_v81(const float *src_f32, uint32_t ng,
                                 uint8_t *dst_u8, float *sx_out);

/* Pack [64 x K] uint8_t row-major (K mult 128) into K/32 sequential 2 KiB
 * 64-row U8xS8 HMX activation crotons:
 *   croton[cb][(r>>2)*128 + (k&31)*4 + (r&3)] = src[r*K + k]. */
void bs_hmx_pack_act_64xK_u8_v81(const uint8_t *src_64xK_128b,
                                 void *dst_vtcm_2k_aligned,
                                 uint32_t k_dim_mult128);

/* Emit dual-bank U8xS8 HMX bias pair (512 B total: bias_hi [0..255] + bias_lo [256..511])
 * and optional non-FTZ sc_eff_32 = f16_to_f32(h32) * inv_sh * 2^p.
 * Identical ib in both banks; exp_hi = (16-p)<<10, exp_lo = (24-p)<<10. */
void bs_hmx_fill_i8_bias_hilo_v81(uint32_t *dst_512b,
                                  const int32_t *sum_w_32,
                                  const uint32_t *l1_w_32,
                                  float *sc_eff_32_or_null,
                                  const uint32_t *h32_or_null,
                                  uint32_t inv_sh_bits);

/* Execute n_groups consecutive 64-row G=64 dual-half ([64x64] U8 x [64x64] S8 -> [64x64] 16-bit)
 * HMX GEMMs with exact 0-LSB 2x cvt.ub (hi+lo) extraction.
 * Per group g:
 *   act:  4,096 B (2 x 2 KiB 64-row U8 crotons)
 *   wgt:  4,096 B (wgt_L 2 KiB + wgt_R 2 KiB, UNCHANGED q4_hmx_pack_wgt_32x64_s8 format!)
 *   out:  8,192 B (out_L_hi 2 KiB, out_L_lo 2 KiB, out_R_hi 2 KiB, out_R_lo 2 KiB)
 *   bias: 1,024 B (bias_L_hi 256 B, bias_L_lo 256 B, bias_R_hi 256 B, bias_R_lo 256 B) */
void bs_hmx_gemm_64x64_g64_u8s8_dual_v81(const void *act_ng4k,
                                         const void *wgt_ng4k,
                                         void *out_ng8k,
                                         const void *bias_ng1k,
                                         uint32_t n_groups);

/* 8-bit single-drain variant (1x cvt.ub hi-only -> 4,096 B out/group) for accuracy ablation. */
void bs_hmx_gemm_64x64_g64_u8s8_hi8_dual_v81(const void *act_ng4k,
                                             const void *wgt_ng4k,
                                             void *out_ng4k,
                                             const void *bias_ng1k,
                                             uint32_t n_groups);

/* Pure-HVX 4-row x 32-col exact 16-bit (hi<<8|lo - 32768) epilogue across n_groups groups
 * (one 32-col half L or R at a time).
 *   out_hi_g0_q: &out_g0_half_hi[q * 128] (out_lo is at +2048 B, next group at +8192 B!)
 *   sc_w_g0_32:  &sc_w_eff[g=0][half * 32] (next group at +256 B = +64 floats!)
 *   sx_4ptrs:    array of 4 pointers to sx[r][0..ng-1] (one per row in quad; r0..r3)
 *   y_4ptrs:     array of 4 output float* destinations (32 floats each; NULL skips store)
 *   ng_and_acc:  n_groups | (acc_flag ? 0x80000000u : 0u) */
void bs_hmx_epi_u8s8_quad_half_f32_v81(const uint8_t *out_hi_g0_q,
                                       const float *sc_w_g0_32,
                                       const float *const sx_4ptrs[4],
                                       float *const y_4ptrs[4],
                                       uint32_t ng_and_acc);

/* 8-bit hi-only epilogue ablation: (int32_t)(hi - 128) * 256.0f * sc_w * sx. */
void bs_hmx_epi_u8s8_hi8_quad_half_f32_v81(const uint8_t *out_hi_g0_q,
                                           const float *sc_w_g0_32,
                                           const float *const sx_4ptrs[4],
                                           float *const y_4ptrs[4],
                                           uint32_t ng_and_acc);

#endif /* BS_HMX_KERNELS_H */
