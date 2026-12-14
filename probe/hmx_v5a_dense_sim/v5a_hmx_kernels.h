/* SPDX-License-Identifier: Apache-2.0 */
#ifndef V5A_HMX_KERNELS_H
#define V5A_HMX_KERNELS_H

#include <stdint.h>

/* ============================================================================
 * Prototype zero-spill Hexagon v81/v79 HVX + HMX kernels for Rule #1 Pre-Gate:
 * Harmony V5-A Native FITQ-t4 (Q3, 4.0 bpw) Dense + Full-K Chained Deep-HMX.
 *
 * Key Architectural Property (Zero-Transpose Direct Croton Emission):
 *   FITQ_TILE32 decodes 32 lanes (rows 16*lane + r) x 4 consecutive K-cols
 *   per 128 B vector — bit-for-bit identical to Hexagon HMX weight.b croton
 *   vectors! All 16 32-col HMX tiles T_0..T_15 (512 rows) are emitted directly
 *   into VTCM with ZERO vdeal/vshuff transpose and ZERO intermediate staging.
 * ============================================================================ */

/* Zero-transpose FITQ-t4 (raw q in [0..57]) -> 16 contiguous HMX weight.b
 * croton tiles T_0..T_15 (tile_stride = n_kt * 512 B = K * 32 B) + fused
 * swizzled sum_w[16][32] and l2_w[16][32] = sum(q^2). */
void v5a_hvx_fitq_t4_unpack_crot_raw_v81(const uint32_t *tiles,
                                         uint8_t *wgt_crot,
                                         uint32_t n_kt,
                                         int32_t *sum_w_512,
                                         uint32_t *l2_w_512);

/* Zero-transpose FITQ-t4 centered (q_sym = q - 29 in [-29..+28]) -> 16
 * contiguous HMX weight.b croton tiles T_0..T_15 + fused swizzled
 * sum_w[16][32] = sum(q_sym) and l2_w[16][32] = sum(q_sym^2). */
void v5a_hvx_fitq_t4_unpack_crot_sym_v81(const uint32_t *tiles,
                                         uint8_t *wgt_crot,
                                         uint32_t n_kt,
                                         int32_t *sum_w_512,
                                         uint32_t *l2_w_512);

/* Full-K chained 64-row U8xS8 Deep-HMX ([64 x K] u8 * [K x 32] s8 -> 16-bit
 * hi+lo with a SINGLE drain across all K = 1024 * n_chunks, K in {2048,4096}).
 *   act_crot:  64 * K bytes (64 KiB per K=1024 chunk)
 *   wgt_crot:  32 * K bytes (32 KiB per K=1024 chunk)
 *   out_hi_2k: 2,048 B hi-byte output croton
 *   out_lo_2k: 2,048 B lo-byte output croton
 *   bias_512b: 512 B (bias_hi [0..255] + bias_lo [256..511]) */
void v5a_hmx_gemm_64xK_u8s8_full_v81(const void *act_crot,
                                     const void *wgt_crot,
                                     void *out_hi_2k,
                                     void *out_lo_2k,
                                     const void *bias_512b,
                                     uint32_t k_dim);

/* Global per-row U8 activation quantizer over full K (mult 128, e.g. 2048/4096):
 *   u8[k] = clamp(RNE(x[k] * 127 / amax), -127, 127) + 128  (in [1..255], NG-ISA-12 safe)
 *   *sx_out = amax / 127.0f; *sum_a_out = sum(a_q); *l2_a_out = sum(a_q^2). */
void v5a_hmx_quant_act_u8_full_v81(const float *src_f32,
                                   uint32_t k_mult128,
                                   uint8_t *dst_u8,
                                   float *sx_out,
                                   int32_t *sum_a_out,
                                   uint32_t *l2_a_out);

/* Global per-row U16 activation quantizer for W8A16 (:2x1) over full K (mult 128):
 *   u16[k] = clamp(RNE(x[k] * 32767 / amax), -32767, 32767) + 32768  (in [1..65535])
 *   *sx_out = amax * (256.0f / 32767.0f); *sum_a16_out = sum(a16); *l2_a_f32_out = sum((a16/256)^2). */
void v5a_hmx_quant_act_u16_full_v81(const float *src_f32,
                                    uint32_t k_mult128,
                                    uint16_t *dst_u16,
                                    float *sx_out,
                                    int32_t *sum_a16_out,
                                    float *l2_a_f32_out);

typedef struct {
    const float *sx;        /* [64] (U8xS8) or [32] (W8A16) per-token sx */
    const float *dc;        /* [64] or [32] per-token affine DC term (+0.5*sum_a or -28.5*sum_a) */
    float       *dst_swz;   /* [M][16][32] swizzled FP32 output (token stride = 2048 B) */
    uint32_t     tile_r;    /* 0..15 (writes at token_base + tile_r * 32) */
} v5a_epi_args_t;

/* Single-drain 64-row x 32-col U8xS8 FITQ-t4 epilogue for tile T_r:
 *   y[t, r, lane] = (float((hi<<8|lo)-32768) * sc_eff[lane] + dc[t] * dc_eff[lane]) * sx[t] */
void v5a_hmx_epi_fitq_u8s8_tile_v81(const uint8_t *out_hi_2k,
                                    const uint8_t *out_lo_2k,
                                    const float *sc_eff_32,
                                    const float *dc_eff_32,
                                    const v5a_epi_args_t *args);

/* Single-drain 32-row x 32-col W8A16 (:2x1) FITQ-t4 epilogue for tile T_r:
 *   y[t, r, lane] = (float(u16 - 32768) * sc_eff[lane] + dc[t] * dc_eff[lane]) * sx[t] */
void v5a_hmx_epi_fitq_w8a16_tile_v81(const uint16_t *out_u16_2k,
                                     const float *sc_eff_32,
                                     const float *dc_eff_32,
                                     const v5a_epi_args_t *args);

/* 16x32 HVX vshuff deswizzle: src_swz[r*32 + lane] -> dst_512[lane*16 + r] (512 FP32). */
void v5a_hvx_deswizzle_512_f32_v81(const float *src_swz_512, float *dst_512);

#endif /* V5A_HMX_KERNELS_H */
