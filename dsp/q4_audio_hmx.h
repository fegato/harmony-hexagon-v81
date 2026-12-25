/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/q4_audio_hmx.h — Bare-Metal Hexagon v81/v79 HMX & HVX Audio Kernels
 *                      Running Strictly Inside Unified CDSP Hypervisor VTCM Lease
 *
 * Kernels provided (all verified on hexagon-sim --mv81 & --mv79 + portable host-ref):
 *   1. Pre-croutonized W8A16 Deep-HMX GEMM for Q8_0 & Q4_0 weights
 *      (Cohere FastConformer D=512/768/1024/1280, NeuCodec RoFormer D=512/1024,
 *       Audar prefill/spec D=896/1024) — zero online weight packing, direct VTCM!
 *   2. Audar M=1 Q8_0_g32 & Q4_0_g32 HVX GEMV (15-bit Hi/Lo vrmpy, arbitrary K % 128 == 0
 *      including Audar hidden D=896 & FFN D=4864, cos >= 0.999999 vs FP32!)
 *   3. HVX Depthwise Conv1d (K=9 Cohere FastConformer, K=31 Conformer / NeuCodec)
 *   4. HMX + HVX RoFormer / FastConformer Multi-Head Self-Attention (D=512/1024, HD=64/128,
 *      optional NeoX RoPE, causal or bidirectional)
 *   5. HVX SwiGLU (silu(gate) * up) & LayerNorm (with optional affine weight/bias)
 *
 * All kernels validate active hypervisor AUDIO_ASR / AUDIO_TTS VTCM lease and
 * support cooperative <= 20 ms preemption polling between tiles/layers.
 */
#ifndef Q4_DSP_AUDIO_HMX_H
#define Q4_DSP_AUDIO_HMX_H

#include "q4_cdsp_hypervisor.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Audio quantization formats (matching src_audio/q4_audio_format.h verbatim) */
#define Q4_AUD_HMX_QT_Q8_0_G32    2u /* 34 B / 32 elems: fp16 d + int8 qs[32] */
#define Q4_AUD_HMX_QT_Q4_0_G32    3u /* 18 B / 32 elems: fp16 d + uint8 qs[16] (lo4/hi4, zp=8) */
#define Q4_AUD_HMX_Q8_BLK_BYTES   34u
#define Q4_AUD_HMX_Q4_BLK_BYTES   18u

/* Pre-croutonized W8A16 Deep-HMX weight descriptor (zero HVX weight pack at inference!)
 * Layout for N (multiple of 64), K (multiple of k_chunk), k_chunk in {64,128,256,512,1024}:
 *   n_tiles  = N / 64
 *   n_chunks = K / k_chunk
 *   crot_s8  : [n_tiles][n_chunks][2 halves][k_chunk * 32 B]   (2048 B aligned)
 *   bias_hmx : [n_tiles][n_chunks][2 halves][64 uint32 = 256 B]( 256 B aligned)
 *   sc_eff   : [n_tiles][n_chunks][64 floats]                  ( 128 B aligned) */
typedef struct q4_audio_hmx_wgt_s {
    uint32_t  N;
    uint32_t  K;
    uint32_t  k_chunk;
    uint32_t  n_tiles;
    uint32_t  n_chunks;
    uint32_t  src_qtype;    /* Q4_AUD_HMX_QT_Q8_0_G32 or Q4_AUD_HMX_QT_Q4_0_G32 */
    uint8_t  *crot_s8;
    uint32_t *bias_hmx;
    float    *sc_eff;
    size_t    crot_bytes;
    size_t    bias_bytes;
    size_t    sc_bytes;
} q4_audio_hmx_wgt_t;

/* Exact buffer sizing queries for zero-malloc offline/static allocation. */
size_t q4_audio_hmx_wgt_crot_bytes(uint32_t N, uint32_t K);
size_t q4_audio_hmx_wgt_bias_bytes(uint32_t N, uint32_t K, uint32_t k_chunk);
size_t q4_audio_hmx_wgt_sc_bytes(uint32_t N, uint32_t K, uint32_t k_chunk);

/* Offline / load-time pre-croutonizers: raw Q8_0_g32 or Q4_0_g32 -> HMX-native crotons.
 * Caller provides 2048B-aligned crot_buf, 256B-aligned bias_buf, 128B-aligned sc_buf. */
int q4_audio_hmx_pack_q8_0_g32(const uint8_t *src_q8,
                               uint32_t N,
                               uint32_t K,
                               uint32_t k_chunk,
                               uint8_t *crot_buf,
                               uint32_t *bias_buf,
                               float *sc_buf,
                               q4_audio_hmx_wgt_t *out_wgt);

int q4_audio_hmx_pack_q4_0_g32(const uint8_t *src_q4,
                               uint32_t N,
                               uint32_t K,
                               uint32_t k_chunk,
                               uint8_t *crot_buf,
                               uint32_t *bias_buf,
                               float *sc_buf,
                               q4_audio_hmx_wgt_t *out_wgt);

/* 1. Pre-croutonized W8A16 Deep-HMX GEMM inside hypervisor VTCM lease:
 *    Y[m, n] = (bias_opt ? bias_opt[n] : 0) + sum_k X[m, k] * W[n, k]
 *    If h != NULL and cooperative preemption triggers between tiles, returns Q4_HYP_ERR_PREEMPTED.
 *    use_nop != 0 selects the NOP-padded HMX hazard-check variant on Hexagon. */
int q4_audio_hmx_linear_precrouton(q4_cdsp_hypervisor_t *h,
                                   const q4_hyp_lease_t *lease,
                                   const q4_audio_hmx_wgt_t *W,
                                   const float *X,
                                   uint32_t M,
                                   const float *bias_opt,
                                   float *Y,
                                   int use_nop);

/* 2. Audar M=1 Q8_0_g32 & Q4_0_g32 HVX GEMV (arbitrary K % 128 == 0, e.g. D=896/1024/4864):
 *    Uses 15-bit Hi/Lo vrmpy on Hexagon (cos >= 0.999999 vs FP32 reference).
 *    Supports raw interleaved Q8_0_g32 (34 B/blk) / Q4_0_g32 (18 B/blk). */
int q4_audio_gemv_q8_0_g32(q4_cdsp_hypervisor_t *h,
                           const q4_hyp_lease_t *lease,
                           const uint8_t *w_q8,
                           uint32_t N,
                           uint32_t K,
                           const float *bias_opt,
                           const float *x,
                           float *y);

int q4_audio_gemv_q4_0_g32(q4_cdsp_hypervisor_t *h,
                           const q4_hyp_lease_t *lease,
                           const uint8_t *w_q4,
                           uint32_t N,
                           uint32_t K,
                           const float *bias_opt,
                           const float *x,
                           float *y);

/* Planar 128B-aligned M=1 Q8_0 & Q4_0 HVX GEMV (zero per-block memcpy!).
 *   Q8 planar: qs_i8 [N][K] (128B aligned per row), scales_f16 [N][K/32]
 *   Q4 planar: qs_u8 [N][K/2] (128B aligned per row), scales_f16 [N][K/32] */
int q4_audio_gemv_q8_0_planar(q4_cdsp_hypervisor_t *h,
                              const q4_hyp_lease_t *lease,
                              const int8_t *qs_i8,
                              const uint16_t *scales_f16,
                              uint32_t N,
                              uint32_t K,
                              const float *bias_opt,
                              const float *x,
                              float *y);

int q4_audio_gemv_q4_0_planar(q4_cdsp_hypervisor_t *h,
                              const q4_hyp_lease_t *lease,
                              const uint8_t *qs_u8,
                              const uint16_t *scales_f16,
                              uint32_t N,
                              uint32_t K,
                              const float *bias_opt,
                              const float *x,
                              float *y);

/* 3. HVX Depthwise Conv1d (K=9 Cohere FastConformer, K=31 Conformer / NeuCodec):
 *    X: [T, D] (D % 32 == 0, 128B aligned), W: [K_tap, D] (tap-major, 128B aligned),
 *    bias_opt: [D] (or NULL), Y: [T, D] (128B aligned).
 *    causal == 0: symmetric 'same' padding (pad_left = K_tap / 2)
 *    causal != 0: causal padding (pad_left = K_tap - 1, zero lookahead) */
int q4_audio_dwconv1d_exec(q4_cdsp_hypervisor_t *h,
                           const q4_hyp_lease_t *lease,
                           const float *X,
                           const float *W_kd,
                           const float *bias_opt,
                           uint32_t T,
                           uint32_t D,
                           uint32_t K_tap,
                           int causal,
                           float *Y);

#ifdef __hexagon__
/* Leaf zero-spill HVX hardware-loop0 depthwise tap accumulator (audited by check_asm.py). */
void q4_audio_hvx_conv1d_taps_v81(float *dst_128b,
                                  const float *init_128b,
                                  const float *const *x_taps,
                                  const float *const *w_taps,
                                  uint32_t byte_off,
                                  uint32_t n_taps);
#endif

/* 4. HMX + HVX RoFormer / FastConformer Multi-Head Self-Attention:
 *    Q, K, V: [T, D] where D = n_heads * head_dim (e.g., D=512, H=8, HD=64).
 *    Optional NeoX RoPE tables cos_tbl / sin_tbl: [T, head_dim / 2] (NULL = no RoPE).
 *    scale <= 0.0f defaults to 1.0f / sqrtf((float)head_dim).
 *    Runs strictly inside the hypervisor's VTCM lease (attn_tile + HMX banks). */
int q4_audio_hmx_roformer_attn(q4_cdsp_hypervisor_t *h,
                               const q4_hyp_lease_t *lease,
                               const float *Q,
                               const float *K,
                               const float *V,
                               uint32_t T,
                               uint32_t n_heads,
                               uint32_t head_dim,
                               float scale,
                               int causal,
                               const float *rope_cos_opt,
                               const float *rope_sin_opt,
                               float *O);

/* 5. HVX SwiGLU (out[i] = silu(gate[i]) * up[i]) & LayerNorm (out = ((x-mu)/std)*w + b). */
int q4_audio_swiglu_exec(q4_cdsp_hypervisor_t *h,
                         const q4_hyp_lease_t *lease,
                         const float *gate,
                         const float *up,
                         uint32_t n_elems,
                         float *out);

int q4_audio_layernorm_exec(q4_cdsp_hypervisor_t *h,
                            const q4_hyp_lease_t *lease,
                            const float *X,
                            const float *weight,
                            const float *bias_opt,
                            uint32_t n_rows,
                            uint32_t D,
                            float eps,
                            float *Y);

/* Helper IEEE-754 FP16 <-> FP32 bit-exact conversions (non-FTZ). */
float    q4_audio_f16_to_f32(uint16_t h);
uint16_t q4_audio_f32_to_f16(float x);

#ifdef __cplusplus
}
#endif

#endif /* Q4_DSP_AUDIO_HMX_H */
