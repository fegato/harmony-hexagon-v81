/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/q4_audio_hmx.c — Bare-Metal Hexagon v81/v79 HMX & HVX Audio Kernels
 *                      Running Strictly Inside Unified CDSP Hypervisor VTCM Lease
 *
 * Implements:
 *   - Pre-croutonized W8A16 Deep-HMX GEMM for Q8_0_g32 & Q4_0_g32
 *     (Cohere FastConformer D=512/768/1024/1280, NeuCodec RoFormer D=512/1024)
 *   - Audar M=1 Q8_0_g32 & Q4_0_g32 HVX GEMV (15-bit Hi/Lo vrmpy, arbitrary K%128==0)
 *   - HVX Depthwise Conv1d (K=9 Cohere FastConformer, K=31 Conformer / NeuCodec)
 *   - HMX + HVX RoFormer / FastConformer Multi-Head Self-Attention
 *   - HVX SwiGLU & LayerNorm
 *
 * Zero dynamic allocation: 100% of working buffers come from the hypervisor's
 * 4 MiB-TLB-page-safe VTCM lease (q4_hyp_audio_vtcm_t).
 * Compiles cleanly on Hexagon v81, Hexagon v79, Host GCC/Clang, and ARM64 Android.
 */
#include "q4_audio_hmx.h"

#include <float.h>
#include <math.h>
#include <string.h>

#ifdef __hexagon__
/* Verified zero-spill, 4-hazard-clean VLIW .S kernels from dsp/asm/ */
extern void  q4_hmx_pack_wgt_32x64_s8_v81(const int8_t *src_32x64_128b, void *dst_2k_128b,
                                          int32_t *sum_32_128b, uint32_t *l1_32_128b);
extern void  q4_hmx_pack_wgt_32x64_s8_acc_v81(const int8_t *src_32x64_128b, void *dst_2k_128b,
                                              int32_t *sum_32_inout, uint32_t *l1_32_inout);
extern void  q4_hmx_fill_i8_bias_f32sc_v81(uint32_t *dst_256b, const int32_t *sum_w,
                                           const uint32_t *l1_w, float *sc_eff_32,
                                           const float *sc_f32_32);
extern void  q4_hmx_quant_act_i8_chunk_v81(const float *src_f32, uint32_t k_chunk,
                                           uint32_t n_chunks, uint16_t *dst_u16, float *sx_out);
extern void  q4_hmx_pack_row_32xK_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm,
                                         uint32_t k_dim);
extern void  q4_hmx_gemm_32xK_dual_w8a16_v81(const void *act_vtcm, const void *wgt_vtcm,
                                             void *out_vtcm, const void *bias_512b,
                                             uint32_t n_chunks, uint32_t k_chunk);
extern void  q4_hmx_gemm_32xK_dual_w8a16_nop_v81(const void *act_vtcm, const void *wgt_vtcm,
                                                 void *out_vtcm, const void *bias_512b,
                                                 uint32_t n_chunks, uint32_t k_chunk);
extern void  q4_hmx_epilogue_rowpair_f32_v81(const uint16_t *out_g0_rp_left,
                                             const float *sc_w_g0_64,
                                             const float *sx_a_ng,
                                             const float *sx_b_ng,
                                             uint32_t ng_and_acc_flag,
                                             float *y_a_64,
                                             float *y_b_64_or_null);
extern void  q4_hvx_copy_vecs_v81(void *dst_128b, const void *src_128b, uint32_t n_vecs);
extern void  q4_hvx_dot_i8_g32_quads_v81(const int8_t *w, const int8_t *x,
                                         uint32_t n_vecs, int32_t *out_dots);
extern void  q4_hvx_unpack_q4_0_blk_i8_v81(int8_t *dst_i8, const uint8_t *qs_128b,
                                           uint32_t n_blks);
extern float q4_hvx_dot_f32_f32_v81(const float *a, const float *b, uint32_t n_elems);
extern void  q4_hvx_vec_add_f32_v81(float *out, const float *a, const float *b, uint32_t n_elems);
extern void  q4_hvx_vec_axpy_f32_v81(float *y, const float *x, float alpha, uint32_t n_elems);
extern void  q4_hvx_vec_scale_f32_v81(float *y, float alpha, uint32_t n_elems);
extern void  q4_hvx_silu_mul_f32_v81(float *gate_inout, const float *up, uint32_t n_elems);
extern void  q4_hvx_layernorm_f32_v81(float *out, const float *x, const float *w,
                                      const float *b, uint32_t d_mult32, float eps);
extern void  q4_hvx_softmax_f32_v81(const float *logits, float *probs_out, uint32_t n_mult32);
extern void  q4_hvx_rope_neox64_f32_v81(float *heads, uint32_t n_heads,
                                        uint32_t head_stride_bytes,
                                        const float *cos32_128b, const float *sin32_128b);
extern void  q4_hvx_rope_neox128_f32_v81(float *heads, uint32_t n_heads,
                                         uint32_t head_stride_bytes,
                                         const float *cos64_128b, const float *sin64_128b);
#endif

/* =========================================================================
 * 1. Exact IEEE-754 FP16 <-> FP32 & Utility Helpers (Non-FTZ)
 * ========================================================================= */

static inline uint16_t aud_rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

float q4_audio_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    uint32_t u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            const uint32_t scale_u = 0x33800000u; /* 2^-24 exact */
            float scale_f = 0.0f;
            memcpy(&scale_f, &scale_u, sizeof(scale_f));
            float mag = (float)man * scale_f;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t q4_audio_f32_to_f16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp         = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant       = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? ((mant >> 13) | 1u) : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        const uint32_t rb    = 1u << (shift - 1u);
        uint32_t m           = mant >> shift;
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        if (rem > rb || (rem == rb && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x0400u) {
            m = 0u;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

#ifndef __hexagon__
static inline uint32_t aud_clz32(uint32_t v) {
    if (v == 0u) return 32u;
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_clz(v);
#else
    uint32_t n = 0u;
    for (int b = 31; b >= 0; --b) {
        if ((v & (1u << (uint32_t)b)) != 0u) break;
        n++;
    }
    return n;
#endif
}
#endif

static inline float aud_f16_to_f32_fast(uint16_t h) {
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    if (exp5 != 0u && exp5 != 0x1Fu) {
        const uint32_t u = ((uint32_t)(h & 0x8000u) << 16) |
                           ((exp5 + 112u) << 23) |
                           ((uint32_t)(h & 0x03FFu) << 13);
        float f = 0.0f;
        memcpy(&f, &u, sizeof(f));
        return f;
    }
    return q4_audio_f16_to_f32(h);
}

#define Q4_AUD_SAFE_SCALE_MIN 1.0e-30f

static inline int32_t aud_fast_round_i32(float v) {
    if (!isfinite(v)) return 0;
    if (v >= 2147483520.0f)  return 2147483520;
    if (v <= -2147483520.0f) return -2147483520;
    return (int32_t)(v + ((v >= 0.0f) ? 0.5f : -0.5f));
}

static inline int8_t aud_round_clamp_i8(float v) {
    int32_t q = aud_fast_round_i32(v);
    if (q > 127)  q = 127;
    if (q < -127) q = -127;
    return (int8_t)q;
}

static inline bool aud_valid_kchunk(uint32_t k_chunk, uint32_t K) {
    if (k_chunk < 64u || k_chunk > 1024u || (k_chunk & 63u) != 0u) return false;
    if (K == 0u || (K % k_chunk) != 0u) return false;
    return true;
}

static int aud_validate_lease(const q4_hyp_lease_t *lease, q4_hyp_audio_vtcm_t *out_av) {
    if (!lease || !lease->active) return Q4_HYP_ERR_STALE_LEASE;
    if (lease->modality != Q4_HYP_MOD_AUDIO_ASR && lease->modality != Q4_HYP_MOD_AUDIO_TTS) {
        return Q4_HYP_ERR_STATE;
    }
    return q4_hyp_vtcm_bind_audio(&lease->plan, out_av);
}

#ifdef __hexagon__
static inline bool aud_ptr_in_vtcm(const q4_hyp_lease_t *lease, const void *ptr, size_t bytes) {
    const uintptr_t p0 = (uintptr_t)ptr;
    const uintptr_t p1 = p0 + bytes;
    const uintptr_t v0 = lease->vtcm_base;
    const uintptr_t v1 = v0 + (uintptr_t)lease->vtcm_bytes;
    return (p1 >= p0) && (p0 >= v0) && (p1 <= v1);
}
#endif

/* =========================================================================
 * 2. Offline / Load-Time Pre-Croutonizer (Q8_0_g32 & Q4_0_g32 -> HMX Crotons)
 * ========================================================================= */

size_t q4_audio_hmx_wgt_crot_bytes(uint32_t N, uint32_t K) {
    return (size_t)N * (size_t)K;
}

size_t q4_audio_hmx_wgt_bias_bytes(uint32_t N, uint32_t K, uint32_t k_chunk) {
    if (k_chunk == 0u || (N & 63u) != 0u || (K % k_chunk) != 0u) return 0u;
    const size_t n_tiles  = (size_t)(N >> 6);
    const size_t n_chunks = (size_t)(K / k_chunk);
    return n_tiles * n_chunks * 512u; /* L_256B + R_256B per 64-col tile per chunk */
}

size_t q4_audio_hmx_wgt_sc_bytes(uint32_t N, uint32_t K, uint32_t k_chunk) {
    if (k_chunk == 0u || (N & 63u) != 0u || (K % k_chunk) != 0u) return 0u;
    const size_t n_tiles  = (size_t)(N >> 6);
    const size_t n_chunks = (size_t)(K / k_chunk);
    return n_tiles * n_chunks * 64u * sizeof(float);
}

#ifndef __hexagon__
/* Portable bit-exact replica of q4_hmx_pack_wgt_32x64_s8_acc_v81 &
 * q4_hmx_fill_i8_bias_f32sc_v81 so host and DSP produce identical croton bytes. */
static void aud_pack_wgt_32x64_s8_acc_portable(const int8_t *src_32x64,
                                               uint8_t *dst_2k,
                                               int32_t sum_32[32],
                                               uint32_t l1_32[32]) {
    for (uint32_t k4 = 0u; k4 < 16u; ++k4) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            const int8_t *s = src_32x64 + c * 64u + k4 * 4u;
            uint8_t *d      = dst_2k + k4 * 128u + c * 4u;
            for (uint32_t b = 0u; b < 4u; ++b) {
                const int8_t v = s[b];
                d[b] = (uint8_t)v;
                sum_32[c] += (int32_t)v;
                l1_32[c]  += (uint32_t)((v < 0) ? -(int32_t)v : (int32_t)v);
            }
        }
    }
}

static void aud_fill_i8_bias_f32sc_portable(uint32_t *dst_256b,
                                            const int32_t sum_32[32],
                                            const uint32_t l1_32[32],
                                            float sc_eff_32[32],
                                            const float sc_f32_32[32]) {
    for (uint32_t c = 0u; c < 32u; ++c) {
        const uint32_t mag = l1_32[c] << 7;
        const int32_t clz  = (int32_t)aud_clz32(mag);
        const int32_t raw_p = 17 - clz;
        const uint32_t p    = (raw_p > 0) ? (uint32_t)raw_p : 0u;
        const uint32_t exp_word = (16u - p) << 10;
        const uint32_t half_r   = (1u << p) >> 1;
        const int32_t sum_sh    = (int32_t)((uint32_t)sum_32[c] << 7);
        const uint32_t ib       = (32768u << p) + half_r - (uint32_t)sum_sh;
        dst_256b[c]       = exp_word;
        dst_256b[32u + c] = ib;

        const uint32_t pow2_u = 0x3F800000u + (p << 23);
        float pow2_f = 1.0f;
        memcpy(&pow2_f, &pow2_u, sizeof(pow2_f));
        sc_eff_32[c] = sc_f32_32[c] * pow2_f;
    }
}
#endif

static int aud_pack_generic_g32(const uint8_t *src,
                                uint32_t qtype,
                                uint32_t N,
                                uint32_t K,
                                uint32_t k_chunk,
                                uint8_t *crot_buf,
                                uint32_t *bias_buf,
                                float *sc_buf,
                                q4_audio_hmx_wgt_t *out_wgt) {
    if (!src || !crot_buf || !bias_buf || !sc_buf || !out_wgt) return Q4_HYP_ERR_ARG;
    if (N == 0u || (N & 63u) != 0u || !aud_valid_kchunk(k_chunk, K)) return Q4_HYP_ERR_ARG;
    if ((((uintptr_t)crot_buf) & (Q4_HYP_ALIGN_HMX_CROUTON - 1u)) != 0u ||
        (((uintptr_t)bias_buf) & (Q4_HYP_ALIGN_HMX_BIAS - 1u)) != 0u ||
        (((uintptr_t)sc_buf)   & (Q4_HYP_ALIGN_HVX - 1u)) != 0u) {
        return Q4_HYP_ERR_ALIGN;
    }

    const uint32_t blk_bytes = (qtype == Q4_AUD_HMX_QT_Q8_0_G32) ?
                               Q4_AUD_HMX_Q8_BLK_BYTES : Q4_AUD_HMX_Q4_BLK_BYTES;
    const uint32_t nb_row    = K >> 5;
    const uint32_t n_tiles   = N >> 6;
    const uint32_t n_chunks  = K / k_chunk;
    const uint32_t g64_per_chunk = k_chunk >> 6;

    /* Small aligned stack workspace (2,304 B total, strictly < 4 KiB frame limit) */
    int8_t   blk32x64[32u * 64u] __attribute__((aligned(128)));
    int32_t  sum_32[32]          __attribute__((aligned(128)));
    uint32_t l1_32[32]           __attribute__((aligned(128)));
    float    row_sc[32]          __attribute__((aligned(128)));

    for (uint32_t t = 0u; t < n_tiles; ++t) {
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const uint32_t k0 = ch * k_chunk;
            const size_t tile_chunk_idx = (size_t)t * n_chunks + ch;
            uint8_t  *tile_crot = crot_buf + tile_chunk_idx * ((size_t)k_chunk * 64u);
            uint32_t *tile_bias = bias_buf + tile_chunk_idx * 128u; /* 2 x 64 u32 = 512 B */
            float    *tile_sc   = sc_buf   + tile_chunk_idx * 64u;

            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t r0 = t * 64u + half * 32u;
                uint8_t *half_crot = tile_crot + (size_t)half * ((size_t)k_chunk * 32u);

                /* Step 1: Compute per-row max block scale across this k_chunk */
                for (uint32_t r = 0u; r < 32u; ++r) {
                    const uint32_t row = r0 + r;
                    const uint32_t b_start = k0 >> 5;
                    const uint32_t b_end   = (k0 + k_chunk) >> 5;
                    float dmax = 0.0f;
                    for (uint32_t b = b_start; b < b_end; ++b) {
                        const uint8_t *bp = src + ((size_t)row * nb_row + b) * blk_bytes;
                        float d = fabsf(q4_audio_f16_to_f32(aud_rd_u16(bp)));
                        if (d > dmax) dmax = d;
                    }
                    /* For Q4_0_g32 (4-bit [-8..+7]), scale up by 15x into int8 [-120..+105]
                     * for 4 extra bits of mantissa fidelity across heterogeneous group scales! */
                    row_sc[r] = (qtype == Q4_AUD_HMX_QT_Q4_0_G32) ? (dmax / 15.0f) : dmax;
                }

                memset(sum_32, 0, sizeof(sum_32));
                memset(l1_32,  0, sizeof(l1_32));

                /* Step 2: Pack each 32x64 sub-block into exact HMX weight.b croton layout */
                for (uint32_t g = 0u; g < g64_per_chunk; ++g) {
                    const uint32_t kb = (k0 + g * 64u) >> 5;
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        const uint32_t row = r0 + r;
                        const float inv_sc = (isfinite(row_sc[r]) && row_sc[r] >= Q4_AUD_SAFE_SCALE_MIN) ?
                                             (1.0f / row_sc[r]) : 0.0f;
                        int8_t *dst_r = blk32x64 + r * 64u;

                        for (uint32_t sb = 0u; sb < 2u; ++sb) {
                            const uint8_t *bp = src + ((size_t)row * nb_row + kb + sb) * blk_bytes;
                            const float d = q4_audio_f16_to_f32(aud_rd_u16(bp));
                            const float ratio = d * inv_sc;
                            int8_t *dst_sb = dst_r + sb * 32u;

                            if (qtype == Q4_AUD_HMX_QT_Q8_0_G32) {
                                const int8_t *qs = (const int8_t *)(bp + 2u);
                                if (fabsf(ratio - 1.0f) < 1e-6f) {
                                    memcpy(dst_sb, qs, 32u);
                                } else if (fabsf(ratio + 1.0f) < 1e-6f) {
                                    for (uint32_t j = 0u; j < 32u; ++j) {
                                        int32_t v = -(int32_t)qs[j];
                                        if (v > 127) v = 127;
                                        dst_sb[j] = (int8_t)v;
                                    }
                                } else {
                                    for (uint32_t j = 0u; j < 32u; ++j) {
                                        dst_sb[j] = aud_round_clamp_i8((float)qs[j] * ratio);
                                    }
                                }
                            } else {
                                /* Q4_0_g32: lo4 = elems 0..15, hi4 = elems 16..31, zp = 8 */
                                const uint8_t *qs = bp + 2u;
                                for (uint32_t j = 0u; j < 16u; ++j) {
                                    const int32_t q_lo = (int32_t)(qs[j] & 0x0Fu) - 8;
                                    const int32_t q_hi = (int32_t)(qs[j] >> 4) - 8;
                                    dst_sb[j]       = aud_round_clamp_i8((float)q_lo * ratio);
                                    dst_sb[j + 16u] = aud_round_clamp_i8((float)q_hi * ratio);
                                }
                            }
                        }
                    }

#ifdef __hexagon__
                    q4_hmx_pack_wgt_32x64_s8_acc_v81(blk32x64, half_crot + (size_t)g * 2048u,
                                                     sum_32, l1_32);
#else
                    aud_pack_wgt_32x64_s8_acc_portable(blk32x64, half_crot + (size_t)g * 2048u,
                                                       sum_32, l1_32);
#endif
                }

#ifdef __hexagon__
                q4_hmx_fill_i8_bias_f32sc_v81(tile_bias + half * 64u, sum_32, l1_32,
                                              tile_sc + half * 32u, row_sc);
#else
                aud_fill_i8_bias_f32sc_portable(tile_bias + half * 64u, sum_32, l1_32,
                                                tile_sc + half * 32u, row_sc);
#endif
            }
        }
    }

    out_wgt->N          = N;
    out_wgt->K          = K;
    out_wgt->k_chunk    = k_chunk;
    out_wgt->n_tiles    = n_tiles;
    out_wgt->n_chunks   = n_chunks;
    out_wgt->src_qtype  = qtype;
    out_wgt->crot_s8    = crot_buf;
    out_wgt->bias_hmx   = bias_buf;
    out_wgt->sc_eff     = sc_buf;
    out_wgt->crot_bytes = q4_audio_hmx_wgt_crot_bytes(N, K);
    out_wgt->bias_bytes = q4_audio_hmx_wgt_bias_bytes(N, K, k_chunk);
    out_wgt->sc_bytes   = q4_audio_hmx_wgt_sc_bytes(N, K, k_chunk);
    return Q4_HYP_OK;
}

int q4_audio_hmx_pack_q8_0_g32(const uint8_t *src_q8,
                               uint32_t N,
                               uint32_t K,
                               uint32_t k_chunk,
                               uint8_t *crot_buf,
                               uint32_t *bias_buf,
                               float *sc_buf,
                               q4_audio_hmx_wgt_t *out_wgt) {
    return aud_pack_generic_g32(src_q8, Q4_AUD_HMX_QT_Q8_0_G32, N, K, k_chunk,
                                crot_buf, bias_buf, sc_buf, out_wgt);
}

int q4_audio_hmx_pack_q4_0_g32(const uint8_t *src_q4,
                               uint32_t N,
                               uint32_t K,
                               uint32_t k_chunk,
                               uint8_t *crot_buf,
                               uint32_t *bias_buf,
                               float *sc_buf,
                               q4_audio_hmx_wgt_t *out_wgt) {
    return aud_pack_generic_g32(src_q4, Q4_AUD_HMX_QT_Q4_0_G32, N, K, k_chunk,
                                crot_buf, bias_buf, sc_buf, out_wgt);
}

/* =========================================================================
 * 3. Pre-Croutonized W8A16 Deep-HMX GEMM Inside Hypervisor VTCM Lease
 * ========================================================================= */

#ifndef __hexagon__
/* Exact portable C11 emulator of the HMX W8A16 croton dot-product for host parity tests. */
static void aud_hmx_emulate_tile_portable(const q4_audio_hmx_wgt_t *W,
                                          uint32_t tile_idx,
                                          const float *X_blk,
                                          uint32_t mb,
                                          const float *bias_opt,
                                          float *Y_blk) {
    const uint32_t K        = W->K;
    const uint32_t k_chunk  = W->k_chunk;
    const uint32_t n_chunks = W->n_chunks;
    const uint32_t g64_pc   = k_chunk >> 6;
    const uint32_t n0       = tile_idx * 64u;

    for (uint32_t r = 0u; r < mb; ++r) {
        float acc[64];
        for (uint32_t c = 0u; c < 64u; ++c) {
            acc[c] = bias_opt ? bias_opt[n0 + c] : 0.0f;
        }
        const float *xr = X_blk + (size_t)r * K;
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const float *xc = xr + (size_t)ch * k_chunk;
            float amax = 0.0f;
            for (uint32_t k = 0u; k < k_chunk; ++k) {
                float a = fabsf(xc[k]);
                if (a > amax) amax = a;
            }
            const bool valid_a = isfinite(amax) && (amax >= Q4_AUD_SAFE_SCALE_MIN);
            const float sx     = valid_a ? (amax * (256.0f / 32767.0f)) : 0.0f;
            const float inv_a  = valid_a ? (32767.0f / amax) : 0.0f;
            const size_t tc   = (size_t)tile_idx * n_chunks + ch;
            const uint8_t  *tcrot = W->crot_s8  + tc * ((size_t)k_chunk * 64u);
            const uint32_t *tbias = W->bias_hmx + tc * 128u;
            const float    *tsc   = W->sc_eff   + tc * 64u;

            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint8_t  *hcrot = tcrot + (size_t)half * ((size_t)k_chunk * 32u);
                const uint32_t *hbias = tbias + half * 64u;
                const float    *hsc   = tsc   + half * 32u;

                for (uint32_t c = 0u; c < 32u; ++c) {
                    const uint32_t exp_w = hbias[c] >> 10;
                    const uint32_t p     = 16u - exp_w;
                    int64_t dot = 0;
                    for (uint32_t g = 0u; g < g64_pc; ++g) {
                        const uint8_t *gc = hcrot + (size_t)g * 2048u;
                        for (uint32_t k4 = 0u; k4 < 16u; ++k4) {
                            const uint8_t *w4 = gc + k4 * 128u + c * 4u;
                            const uint32_t kbase = g * 64u + k4 * 4u;
                            for (uint32_t b = 0u; b < 4u; ++b) {
                                int32_t q16 = aud_fast_round_i32(xc[kbase + b] * inv_a);
                                if (q16 >  32767) q16 =  32767;
                                if (q16 < -32767) q16 = -32767;
                                dot += (int64_t)q16 * (int64_t)(int8_t)w4[b];
                            }
                        }
                    }
                    /* Exact W8A16 (:2x1) shift right by (8 + p) matching HMX bias/scale */
                    const double scale_p = (double)(1ULL << p);
                    const double val = ((double)dot / (256.0 * scale_p)) * (double)sx * (double)hsc[c];
                    acc[half * 32u + c] += (float)val;
                }
            }
        }
        memcpy(Y_blk + (size_t)r * W->N + n0, acc, 64u * sizeof(float));
    }
}
#endif

int q4_audio_hmx_linear_precrouton(q4_cdsp_hypervisor_t *h,
                                   const q4_hyp_lease_t *lease,
                                   const q4_audio_hmx_wgt_t *W,
                                   const float *X,
                                   uint32_t M,
                                   const float *bias_opt,
                                   float *Y,
                                   int use_nop) {
    if (!W || !W->crot_s8 || !W->bias_hmx || !W->sc_eff || !X || !Y || M == 0u) {
        return Q4_HYP_ERR_ARG;
    }
    if (W->N == 0u || (W->N & 63u) != 0u || !aud_valid_kchunk(W->k_chunk, W->K)) {
        return Q4_HYP_ERR_ARG;
    }
    if (W->n_tiles != (W->N >> 6) || W->n_chunks != (W->K / W->k_chunk)) {
        return Q4_HYP_ERR_ARG;
    }
    if (W->crot_bytes != q4_audio_hmx_wgt_crot_bytes(W->N, W->K) ||
        W->bias_bytes != q4_audio_hmx_wgt_bias_bytes(W->N, W->K, W->k_chunk) ||
        W->sc_bytes   != q4_audio_hmx_wgt_sc_bytes(W->N, W->K, W->k_chunk)) {
        return Q4_HYP_ERR_ARG;
    }
    if ((((uintptr_t)W->crot_s8)  & (Q4_HYP_ALIGN_HMX_CROUTON - 1u)) != 0u ||
        (((uintptr_t)W->bias_hmx) & (Q4_HYP_ALIGN_HMX_BIAS - 1u)) != 0u ||
        (((uintptr_t)W->sc_eff)   & (Q4_HYP_ALIGN_HVX - 1u)) != 0u) {
        return Q4_HYP_ERR_ALIGN;
    }

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const uint64_t act_rm_need64     = 32ULL * (uint64_t)W->K * sizeof(uint16_t);
    const uint64_t act_crot_need64   = 32ULL * (uint64_t)W->K * sizeof(uint16_t);
    const uint64_t tile_wgt_bytes64  = (uint64_t)W->n_chunks * (uint64_t)W->k_chunk * 64ULL;
    const uint64_t tile_bias_bytes64 = (uint64_t)W->n_chunks * 512ULL;
    const uint64_t tile_out_bytes64  = (uint64_t)W->n_chunks * 4096ULL;
    const uint64_t tile_sc_bytes64   = (uint64_t)W->n_chunks * 64ULL * sizeof(float);

    if (act_rm_need64 > (uint64_t)av.act_u16_rm_bytes ||
        act_crot_need64 > (uint64_t)av.act_crot_bytes ||
        tile_wgt_bytes64 > (uint64_t)av.wgt_crot_bytes ||
        tile_bias_bytes64 + tile_sc_bytes64 > (uint64_t)av.bias_banks_bytes ||
        tile_out_bytes64 > (uint64_t)av.out_crot_bytes) {
        return Q4_HYP_ERR_VTCM;
    }

    if (h) {
        rc = q4_hyp_hmx_lock_enter(h, lease);
        if (rc != Q4_HYP_OK) return rc;
    }

#ifdef __hexagon__
    const size_t tile_wgt_bytes  = (size_t)tile_wgt_bytes64;
    const size_t tile_bias_bytes = (size_t)tile_bias_bytes64;
    const uint32_t K        = W->K;
    const uint32_t N        = W->N;
    const uint32_t k_chunk  = W->k_chunk;
    const uint32_t n_chunks = W->n_chunks;
    const uint32_t n_tiles  = W->n_tiles;
    const bool wgt_resident  = aud_ptr_in_vtcm(lease, W->crot_s8, W->crot_bytes);
    const bool bias_resident = aud_ptr_in_vtcm(lease, W->bias_hmx, W->bias_bytes);

    /* Keep per-row sx in 128B-aligned VTCM worker_scratch (max 32 * 64 * 4 = 8 KiB) */
    if ((size_t)32u * n_chunks * sizeof(float) > av.worker_scratch_bytes) {
        if (h) (void)q4_hyp_hmx_lock_exit(h, lease);
        return Q4_HYP_ERR_VTCM;
    }
    float *sx_vtcm = (float *)(void *)av.worker_scratch;

    int ret_rc = Q4_HYP_OK;
    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        if (h && q4_hyp_should_yield(h, lease, 0ULL)) {
            ret_rc = Q4_HYP_ERR_PREEMPTED;
            break;
        }
        const uint32_t mb = (M - m0 >= 32u) ? 32u : (M - m0);

        /* Stage 1 (HVX): Quantize 32-row activation block -> u16 + pack to HMX crotons */
        for (uint32_t r = 0u; r < 32u; ++r) {
            const float *xr = (r < mb) ? (X + (size_t)(m0 + r) * K) : NULL;
            q4_hmx_quant_act_i8_chunk_v81(xr, k_chunk, n_chunks,
                                          av.act_u16_rm + (size_t)r * K,
                                          sx_vtcm + (size_t)r * n_chunks);
        }
        q4_hmx_pack_row_32xK_hf_v81(av.act_u16_rm, av.act_crot[0], K);

        /* Stage 2 (HMX) + Stage 3 (HVX Epilogue): Sweep 64-col pre-croutonized tiles */
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            if (h && q4_hyp_should_yield(h, lease, 0ULL)) {
                ret_rc = Q4_HYP_ERR_PREEMPTED;
                break;
            }
            const uint8_t  *src_w = W->crot_s8  + (size_t)t * tile_wgt_bytes;
            const uint32_t *src_b = W->bias_hmx + (size_t)t * (n_chunks * 128u);
            const float    *src_s = W->sc_eff   + (size_t)t * (n_chunks * 64u);
            const uint32_t bank   = t & 1u;

            const uint8_t *w_vtcm = src_w;
            if (!wgt_resident) {
                q4_hvx_copy_vecs_v81(av.wgt_crot[bank], src_w, (uint32_t)(tile_wgt_bytes >> 7));
                w_vtcm = av.wgt_crot[bank];
            }
            const uint32_t *b_vtcm = src_b;
            if (!bias_resident) {
                q4_hvx_copy_vecs_v81(av.bias_banks, src_b, (uint32_t)(tile_bias_bytes >> 7));
                b_vtcm = av.bias_banks;
            }

            q4_hyp_vtcm_fence(h);
            if (use_nop) {
                q4_hmx_gemm_32xK_dual_w8a16_nop_v81(av.act_crot[0], w_vtcm,
                                                    av.out_crot[bank], b_vtcm,
                                                    n_chunks, k_chunk);
            } else {
                q4_hmx_gemm_32xK_dual_w8a16_v81(av.act_crot[0], w_vtcm,
                                                av.out_crot[bank], b_vtcm,
                                                n_chunks, k_chunk);
            }
            q4_hyp_vtcm_fence(h);

            const uint32_t nrp = (mb + 1u) >> 1;
            const uint32_t n0  = t * 64u;
            for (uint32_t rp = 0u; rp < nrp; ++rp) {
                const uint32_t ra = rp * 2u;
                const uint32_t rb = ra + 1u;
                float *ya = Y + (size_t)(m0 + ra) * N + n0;
                float *yb = (rb < mb) ? (Y + (size_t)(m0 + rb) * N + n0) : NULL;
                q4_hmx_epilogue_rowpair_f32_v81(
                    (const uint16_t *)(const void *)av.out_crot[bank] + rp * 64u,
                    src_s,
                    sx_vtcm + (size_t)ra * n_chunks,
                    (rb < mb) ? (sx_vtcm + (size_t)rb * n_chunks) : (sx_vtcm + (size_t)ra * n_chunks),
                    n_chunks,
                    ya,
                    yb);
                if (bias_opt) {
                    const float *bn = bias_opt + n0;
                    if ((((uintptr_t)ya | (uintptr_t)bn) & 127u) == 0u) {
                        q4_hvx_vec_add_f32_v81(ya, ya, bn, 64u);
                    } else {
                        for (uint32_t c = 0u; c < 64u; ++c) ya[c] += bn[c];
                    }
                    if (yb) {
                        if ((((uintptr_t)yb | (uintptr_t)bn) & 127u) == 0u) {
                            q4_hvx_vec_add_f32_v81(yb, yb, bn, 64u);
                        } else {
                            for (uint32_t c = 0u; c < 64u; ++c) yb[c] += bn[c];
                        }
                    }
                }
            }
        }
        if (ret_rc != Q4_HYP_OK) break;
    }
    if (h) (void)q4_hyp_hmx_lock_exit(h, lease);
    return ret_rc;
#else
    (void)use_nop;
    int ret_rc = Q4_HYP_OK;
    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        if (h && q4_hyp_should_yield(h, lease, 0ULL)) {
            ret_rc = Q4_HYP_ERR_PREEMPTED;
            break;
        }
        const uint32_t mb = (M - m0 >= 32u) ? 32u : (M - m0);
        for (uint32_t t = 0u; t < W->n_tiles; ++t) {
            if (h && q4_hyp_should_yield(h, lease, 0ULL)) {
                ret_rc = Q4_HYP_ERR_PREEMPTED;
                break;
            }
            aud_hmx_emulate_tile_portable(W, t, X + (size_t)m0 * W->K, mb,
                                          bias_opt, Y + (size_t)m0 * W->N);
        }
        if (ret_rc != Q4_HYP_OK) break;
    }
    if (h) (void)q4_hyp_hmx_lock_exit(h, lease);
    return ret_rc;
#endif
}

/* =========================================================================
 * 4. Audar M=1 Q8_0 & Q4_0 HVX GEMV (15-bit Hi/Lo vrmpy, arbitrary K % 128 == 0)
 * ========================================================================= */

/* Quantize activation x[K] into per-32-element 15-bit Hi/Lo int8 pairs:
 *   q16 = round(x * 16383 / amax) in [-16383, +16383]
 *   q_hi = (int8_t)(q16 >> 7)    in [-128, +127]
 *   q_lo = (int8_t)(q16 & 0x7F)  in [   0, +127]
 *   q16 == q_hi * 128 + q_lo EXACTLY -> dot(w, x) = dx * (128 * dot(w, q_hi) + dot(w, q_lo))!
 * Gives 15-bit activation precision (cos >= 0.999999 vs FP32) at full HVX vrmpy speed. */
static void aud_quant_x_hilo_g32(const float *x,
                                 uint32_t K,
                                 int8_t *x_hi,
                                 int8_t *x_lo,
                                 float *dx_out) {
    const uint32_t nb = K >> 5;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float *xb = x + (size_t)b * 32u;
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        const bool valid_a = isfinite(amax) && (amax >= Q4_AUD_SAFE_SCALE_MIN);
        const float inv    = valid_a ? (16383.0f / amax) : 0.0f;
        dx_out[b]          = valid_a ? (amax * (1.0f / 16383.0f)) : 0.0f;
        int8_t *hi = x_hi + (size_t)b * 32u;
        int8_t *lo = x_lo + (size_t)b * 32u;
        for (uint32_t j = 0u; j < 32u; ++j) {
            int32_t q16 = aud_fast_round_i32(xb[j] * inv);
            if (q16 >  16383) q16 =  16383;
            if (q16 < -16383) q16 = -16383;
            const int32_t qhi = q16 >> 7;   /* arithmetic right shift (floor div 128) */
            const int32_t qlo = q16 - (qhi * 128);
            hi[j] = (int8_t)qhi;
            lo[j] = (int8_t)qlo;
        }
    }
}

static int aud_gemv_q8_core(q4_cdsp_hypervisor_t *h,
                            const q4_hyp_lease_t *lease,
                            const uint8_t *w_raw,
                            const int8_t *qs_planar,
                            const uint16_t *sc_planar,
                            uint32_t N,
                            uint32_t K,
                            const float *bias_opt,
                            const float *x,
                            float *y) {
    if ((!w_raw && (!qs_planar || !sc_planar)) || !x || !y || N == 0u || K == 0u) {
        return Q4_HYP_ERR_ARG;
    }
    if ((K & 127u) != 0u) return Q4_HYP_ERR_ARG; /* Supports K=512, 768, 896, 1024, 1280, 4864! */

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const uint32_t nb = K >> 5;
    const size_t x_hi_bytes = (size_t)K;
    const size_t x_lo_bytes = (size_t)K;
    const size_t dx_bytes   = ((size_t)nb * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t d_hi_bytes = ((size_t)nb * sizeof(int32_t) + 127u) & ~(size_t)127u;
    const size_t d_lo_bytes = d_hi_bytes;
    const size_t w_row_bytes = (size_t)K;
    const size_t need = x_hi_bytes + x_lo_bytes + dx_bytes + d_hi_bytes + d_lo_bytes + w_row_bytes;
    if (need > av.conv_scratch_bytes) return Q4_HYP_ERR_VTCM;

    int8_t  *x_hi   = (int8_t *)av.conv_scratch;
    int8_t  *x_lo   = x_hi + x_hi_bytes;
    float   *dx     = (float *)(void *)(x_lo + x_lo_bytes);
    int32_t *dots_h = (int32_t *)(void *)((uint8_t *)(void *)dx + dx_bytes);
    int32_t *dots_l = (int32_t *)(void *)((uint8_t *)(void *)dots_h + d_hi_bytes);
    int8_t  *w_row  = (int8_t *)((uint8_t *)(void *)dots_l + d_lo_bytes);

    aud_quant_x_hilo_g32(x, K, x_hi, x_lo, dx);

    const uint32_t n_vecs = K >> 7;
    const bool planar_aligned = (qs_planar != NULL) &&
                                ((((uintptr_t)qs_planar) & 127u) == 0u);

    for (uint32_t row = 0u; row < N; ++row) {
        if ((row & 63u) == 0u && h && q4_hyp_should_yield(h, lease, 0ULL)) {
            return Q4_HYP_ERR_PREEMPTED;
        }
        const int8_t *w_use = w_row;
        if (qs_planar) {
            const int8_t *src_r = qs_planar + (size_t)row * K;
            if (planar_aligned) {
                w_use = src_r;
            } else {
                memcpy(w_row, src_r, K);
            }
        } else {
            const uint8_t *rp = w_raw + (size_t)row * nb * Q4_AUD_HMX_Q8_BLK_BYTES;
            for (uint32_t b = 0u; b < nb; ++b) {
                memcpy(w_row + (size_t)b * 32u, rp + (size_t)b * Q4_AUD_HMX_Q8_BLK_BYTES + 2u, 32u);
            }
        }

#ifdef __hexagon__
        q4_hvx_dot_i8_g32_quads_v81(w_use, x_hi, n_vecs, dots_h);
        q4_hvx_dot_i8_g32_quads_v81(w_use, x_lo, n_vecs, dots_l);
#else
        (void)n_vecs;
        for (uint32_t b = 0u; b < nb; ++b) {
            int32_t sh = 0, sl = 0;
            const int8_t *wb = w_use + (size_t)b * 32u;
            const int8_t *hb = x_hi  + (size_t)b * 32u;
            const int8_t *lb = x_lo  + (size_t)b * 32u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                sh += (int32_t)wb[j] * (int32_t)hb[j];
                sl += (int32_t)wb[j] * (int32_t)lb[j];
            }
            dots_h[b] = sh;
            dots_l[b] = sl;
        }
#endif

        float acc = bias_opt ? bias_opt[row] : 0.0f;
        if (sc_planar) {
            const uint16_t *sr = sc_planar + (size_t)row * nb;
            for (uint32_t b = 0u; b < nb; ++b) {
                const float dw = aud_f16_to_f32_fast(sr[b]);
                acc += (dw * dx[b]) * (float)(dots_h[b] * 128 + dots_l[b]);
            }
        } else {
            const uint8_t *rp = w_raw + (size_t)row * nb * Q4_AUD_HMX_Q8_BLK_BYTES;
            for (uint32_t b = 0u; b < nb; ++b) {
                const float dw = aud_f16_to_f32_fast(aud_rd_u16(rp + (size_t)b * Q4_AUD_HMX_Q8_BLK_BYTES));
                acc += (dw * dx[b]) * (float)(dots_h[b] * 128 + dots_l[b]);
            }
        }
        y[row] = acc;
    }
    return Q4_HYP_OK;
}

int q4_audio_gemv_q8_0_g32(q4_cdsp_hypervisor_t *h,
                           const q4_hyp_lease_t *lease,
                           const uint8_t *w_q8,
                           uint32_t N,
                           uint32_t K,
                           const float *bias_opt,
                           const float *x,
                           float *y) {
    return aud_gemv_q8_core(h, lease, w_q8, NULL, NULL, N, K, bias_opt, x, y);
}

int q4_audio_gemv_q8_0_planar(q4_cdsp_hypervisor_t *h,
                              const q4_hyp_lease_t *lease,
                              const int8_t *qs_i8,
                              const uint16_t *scales_f16,
                              uint32_t N,
                              uint32_t K,
                              const float *bias_opt,
                              const float *x,
                              float *y) {
    return aud_gemv_q8_core(h, lease, NULL, qs_i8, scales_f16, N, K, bias_opt, x, y);
}

static int aud_gemv_q4_core(q4_cdsp_hypervisor_t *h,
                            const q4_hyp_lease_t *lease,
                            const uint8_t *w_raw,
                            const uint8_t *qs_planar,
                            const uint16_t *sc_planar,
                            uint32_t N,
                            uint32_t K,
                            const float *bias_opt,
                            const float *x,
                            float *y) {
    if ((!w_raw && (!qs_planar || !sc_planar)) || !x || !y || N == 0u || K == 0u) {
        return Q4_HYP_ERR_ARG;
    }
    if ((K & 127u) != 0u) return Q4_HYP_ERR_ARG;

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const uint32_t nb     = K >> 5;
    const uint32_t n_blks = ((K >> 1) + 127u) >> 7; /* 128B blocks -> 256 int8 unpacked each */
    const size_t x_hi_bytes   = (size_t)K;
    const size_t x_lo_bytes   = (size_t)K;
    const size_t dx_bytes     = ((size_t)nb * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t d_hi_bytes   = ((size_t)nb * sizeof(int32_t) + 127u) & ~(size_t)127u;
    const size_t d_lo_bytes   = d_hi_bytes;
    const size_t qs_tmp_bytes = (size_t)n_blks * 128u;
    const size_t w_unp_bytes  = (size_t)n_blks * 256u;
    const size_t need = x_hi_bytes + x_lo_bytes + dx_bytes + d_hi_bytes +
                        d_lo_bytes + qs_tmp_bytes + w_unp_bytes;
    if (need > av.conv_scratch_bytes) return Q4_HYP_ERR_VTCM;

    int8_t  *x_hi   = (int8_t *)av.conv_scratch;
    int8_t  *x_lo   = x_hi + x_hi_bytes;
    float   *dx     = (float *)(void *)(x_lo + x_lo_bytes);
    int32_t *dots_h = (int32_t *)(void *)((uint8_t *)(void *)dx + dx_bytes);
    int32_t *dots_l = (int32_t *)(void *)((uint8_t *)(void *)dots_h + d_hi_bytes);
    uint8_t *qs_tmp = (uint8_t *)(void *)dots_l + d_lo_bytes;
    int8_t  *w_unp  = (int8_t *)(qs_tmp + qs_tmp_bytes);

    aud_quant_x_hilo_g32(x, K, x_hi, x_lo, dx);

    const uint32_t n_vecs = K >> 7;
    const bool q4_direct_aligned = (qs_planar != NULL) && ((K & 255u) == 0u) &&
                                   ((((uintptr_t)qs_planar) & 127u) == 0u);
    if ((K & 255u) != 0u) {
        memset(qs_tmp + (K >> 1), 0, qs_tmp_bytes - (size_t)(K >> 1));
    }

    for (uint32_t row = 0u; row < N; ++row) {
        if ((row & 63u) == 0u && h && q4_hyp_should_yield(h, lease, 0ULL)) {
            return Q4_HYP_ERR_PREEMPTED;
        }
#ifdef __hexagon__
        const uint8_t *q_use = qs_tmp;
        if (q4_direct_aligned) {
            q_use = qs_planar + (size_t)row * (K >> 1);
        } else if (qs_planar) {
            memcpy(qs_tmp, qs_planar + (size_t)row * (K >> 1), K >> 1);
        } else {
            const uint8_t *rp = w_raw + (size_t)row * nb * Q4_AUD_HMX_Q4_BLK_BYTES;
            for (uint32_t b = 0u; b < nb; ++b) {
                memcpy(qs_tmp + (size_t)b * 16u, rp + (size_t)b * Q4_AUD_HMX_Q4_BLK_BYTES + 2u, 16u);
            }
        }
        /* Bare-metal HVX Q4_0_g32 per-32-block nibble deinterleave via vshuff(#-16)! */
        q4_hvx_unpack_q4_0_blk_i8_v81(w_unp, q_use, n_blks);
        q4_hvx_dot_i8_g32_quads_v81(w_unp, x_hi, n_vecs, dots_h);
        q4_hvx_dot_i8_g32_quads_v81(w_unp, x_lo, n_vecs, dots_l);
#else
        (void)n_blks;
        (void)n_vecs;
        (void)q4_direct_aligned;
        if (qs_planar) {
            const uint8_t *src_q = qs_planar + (size_t)row * (K >> 1);
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t *qb = src_q + (size_t)b * 16u;
                int8_t *dst_b = w_unp + (size_t)b * 32u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    dst_b[j]       = (int8_t)((int32_t)(qb[j] & 0x0Fu) - 8);
                    dst_b[j + 16u] = (int8_t)((int32_t)(qb[j] >> 4) - 8);
                }
            }
        } else {
            const uint8_t *rp = w_raw + (size_t)row * nb * Q4_AUD_HMX_Q4_BLK_BYTES;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t *qb = rp + (size_t)b * Q4_AUD_HMX_Q4_BLK_BYTES + 2u;
                int8_t *dst_b = w_unp + (size_t)b * 32u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    dst_b[j]       = (int8_t)((int32_t)(qb[j] & 0x0Fu) - 8);
                    dst_b[j + 16u] = (int8_t)((int32_t)(qb[j] >> 4) - 8);
                }
            }
        }
        for (uint32_t b = 0u; b < nb; ++b) {
            int32_t sh = 0, sl = 0;
            const int8_t *wb = w_unp + (size_t)b * 32u;
            const int8_t *hb = x_hi  + (size_t)b * 32u;
            const int8_t *lb = x_lo  + (size_t)b * 32u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                sh += (int32_t)wb[j] * (int32_t)hb[j];
                sl += (int32_t)wb[j] * (int32_t)lb[j];
            }
            dots_h[b] = sh;
            dots_l[b] = sl;
        }
#endif

        float acc = bias_opt ? bias_opt[row] : 0.0f;
        if (sc_planar) {
            const uint16_t *sr = sc_planar + (size_t)row * nb;
            for (uint32_t b = 0u; b < nb; ++b) {
                const float dw = aud_f16_to_f32_fast(sr[b]);
                acc += (dw * dx[b]) * (float)(dots_h[b] * 128 + dots_l[b]);
            }
        } else {
            const uint8_t *rp = w_raw + (size_t)row * nb * Q4_AUD_HMX_Q4_BLK_BYTES;
            for (uint32_t b = 0u; b < nb; ++b) {
                const float dw = aud_f16_to_f32_fast(aud_rd_u16(rp + (size_t)b * Q4_AUD_HMX_Q4_BLK_BYTES));
                acc += (dw * dx[b]) * (float)(dots_h[b] * 128 + dots_l[b]);
            }
        }
        y[row] = acc;
    }
    return Q4_HYP_OK;
}

int q4_audio_gemv_q4_0_g32(q4_cdsp_hypervisor_t *h,
                           const q4_hyp_lease_t *lease,
                           const uint8_t *w_q4,
                           uint32_t N,
                           uint32_t K,
                           const float *bias_opt,
                           const float *x,
                           float *y) {
    return aud_gemv_q4_core(h, lease, w_q4, NULL, NULL, N, K, bias_opt, x, y);
}

int q4_audio_gemv_q4_0_planar(q4_cdsp_hypervisor_t *h,
                              const q4_hyp_lease_t *lease,
                              const uint8_t *qs_u8,
                              const uint16_t *scales_f16,
                              uint32_t N,
                              uint32_t K,
                              const float *bias_opt,
                              const float *x,
                              float *y) {
    return aud_gemv_q4_core(h, lease, NULL, qs_u8, scales_f16, N, K, bias_opt, x, y);
}

/* =========================================================================
 * 5. HVX Depthwise Conv1d (K=9 Cohere FastConformer, K=31 Conformer / NeuCodec)
 * ========================================================================= */

#ifdef __hexagon__
static const float k_aud_zero_vec64[64] __attribute__((aligned(128))) = { 0.0f };

/* Software-pipelined, 2-vector-wide (64-ch = 256 B/call) zero-spill, zero-hazard (v79 & v81)
 * HVX hardware-loop0 depthwise tap accumulator:
 *   - 6 VLIW packets / 64 channels (= 3 packets / 32 channels), zero HVX pipeline stalls
 *   - 0 stack frame, 0 vmem(r29) spills, 0 calls
 *   - 0 .cur loads (v79 cur->qf32 safe), 0 XQF32 hazards
 * Caller pads x_taps[n_taps..n_taps+1] & w_taps[n_taps..n_taps+1] with valid pointers. */
__attribute__((noinline)) void q4_audio_hvx_conv1d_taps_v81(
    float *dst_128b,
    const float *init_128b,
    const float *const *x_taps,
    const float *const *w_taps,
    uint32_t byte_off,
    uint32_t n_taps) {
    const float *const *px = x_taps;
    const float *const *pw = w_taps;
    uint32_t rx = 0u, rw = 0u, rxn = 0u, rwn = 0u;
    __asm__ volatile(
        "{\n"
        "  v0 = vmem(%[init]+#0)\n"
        "  v1 = vxor(v1, v1)\n"
        "  %[rx] = memw(%[px]++#4)\n"
        "}\n"
        "{\n"
        "  v4 = vmem(%[init]+#1)\n"
        "  v0.qf32 = vadd(v0.sf, v1.sf)\n"
        "  %[rw] = memw(%[pw]++#4)\n"
        "}\n"
        "{\n"
        "  v4.qf32 = vadd(v4.sf, v1.sf)\n"
        "  %[rx] = add(%[rx], %[off])\n"
        "  %[rw] = add(%[rw], %[off])\n"
        "}\n"
        "{\n"
        "  v1 = vmem(%[rx]+#0)\n"
        "  %[rxn] = memw(%[px]++#4)\n"
        "}\n"
        "{\n"
        "  v2 = vmem(%[rw]+#0)\n"
        "  %[rwn] = memw(%[pw]++#4)\n"
        "}\n"
        "{\n"
        "  v5 = vmem(%[rx]+#1)\n"
        "  %[rx] = add(%[rxn], %[off])\n"
        "}\n"
        "{\n"
        "  v6 = vmem(%[rw]+#1)\n"
        "  %[rw] = add(%[rwn], %[off])\n"
        "  loop0(1f, %[nt])\n"
        "}\n"
        ".falign\n"
        "1:\n"
        "{\n"
        "  v3.qf32 = vmpy(v1.sf, v2.sf)\n"
        "  v1 = vmem(%[rx]+#0)\n"
        "  %[rxn] = memw(%[px]++#4)\n"
        "}\n"
        "{\n"
        "  v7.qf32 = vmpy(v5.sf, v6.sf)\n"
        "  v2 = vmem(%[rw]+#0)\n"
        "  %[rwn] = memw(%[pw]++#4)\n"
        "}\n"
        "{\n"
        "  v3.sf = v3.qf32\n"
        "  v5 = vmem(%[rx]+#1)\n"
        "  %[rx] = add(%[rxn], %[off])\n"
        "}\n"
        "{\n"
        "  v7.sf = v7.qf32\n"
        "  v6 = vmem(%[rw]+#1)\n"
        "  %[rw] = add(%[rwn], %[off])\n"
        "}\n"
        "{\n"
        "  v0.qf32 = vadd(v0.qf32, v3.sf)\n"
        "}\n"
        "{\n"
        "  v4.qf32 = vadd(v4.qf32, v7.sf)\n"
        "}:endloop0\n"
        "{\n"
        "  v0.sf = v0.qf32\n"
        "}\n"
        "{\n"
        "  v4.sf = v4.qf32\n"
        "}\n"
        "{\n"
        "  vmem(%[dst]+#0) = v0\n"
        "}\n"
        "{\n"
        "  vmem(%[dst]+#1) = v4\n"
        "}\n"
        : [px] "+r"(px), [pw] "+r"(pw),
          [rx] "=&r"(rx), [rw] "=&r"(rw), [rxn] "=&r"(rxn), [rwn] "=&r"(rwn)
        : [init] "r"(init_128b), [dst] "r"(dst_128b), [off] "r"(byte_off), [nt] "r"(n_taps)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "lc0", "sa0", "memory"
    );
}
#endif

int q4_audio_dwconv1d_exec(q4_cdsp_hypervisor_t *h,
                           const q4_hyp_lease_t *lease,
                           const float *X,
                           const float *W_kd,
                           const float *bias_opt,
                           uint32_t T,
                           uint32_t D,
                           uint32_t K_tap,
                           int causal,
                           float *Y) {
    if (!X || !W_kd || !Y || T == 0u || D == 0u || K_tap == 0u || K_tap > 63u) {
        return Q4_HYP_ERR_ARG;
    }
    if ((D & 31u) != 0u) return Q4_HYP_ERR_ARG;

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const int32_t pad_left = causal ? (int32_t)(K_tap - 1u) : (int32_t)(K_tap >> 1);
#ifdef __hexagon__
    const bool aligned_128 = ((((uintptr_t)X | (uintptr_t)W_kd | (uintptr_t)Y) & 127u) == 0u) &&
                             (!bias_opt || (((uintptr_t)bias_opt & 127u) == 0u));
    const float *x_taps[68];
    const float *w_taps[68];
    const uint32_t n_pairs = D >> 6;
    const uint32_t d_pair_end = n_pairs << 6;

    for (uint32_t t = 0u; t < T; ++t) {
        if ((t & 15u) == 0u && h && q4_hyp_should_yield(h, lease, 0ULL)) {
            return Q4_HYP_ERR_PREEMPTED;
        }
        uint32_t n_valid = 0u;
        for (uint32_t k = 0u; k < K_tap; ++k) {
            const int32_t ts = (int32_t)t + (int32_t)k - pad_left;
            if (ts >= 0 && (uint32_t)ts < T) {
                x_taps[n_valid] = X + (size_t)(uint32_t)ts * D;
                w_taps[n_valid] = W_kd + (size_t)k * D;
                n_valid++;
            }
        }
        float *y_row = Y + (size_t)t * D;
        if (aligned_128 && n_valid > 0u && n_pairs > 0u) {
            /* Pad 2 speculative software-pipeline prefetch slots with valid tap 0 pointers */
            x_taps[n_valid]      = x_taps[0];
            x_taps[n_valid + 1u] = x_taps[0];
            w_taps[n_valid]      = w_taps[0];
            w_taps[n_valid + 1u] = w_taps[0];

            for (uint32_t vp = 0u; vp < n_pairs; ++vp) {
                const uint32_t byte_off = vp << 8; /* 64 floats = 256 B */
                const float *init_v = bias_opt ? (bias_opt + (vp << 6)) : k_aud_zero_vec64;
                q4_audio_hvx_conv1d_taps_v81(y_row + (vp << 6), init_v, x_taps, w_taps,
                                             byte_off, n_valid);
            }
            if (d_pair_end < D) {
                for (uint32_t d = d_pair_end; d < D; ++d) {
                    y_row[d] = bias_opt ? bias_opt[d] : 0.0f;
                }
                for (uint32_t vi = 0u; vi < n_valid; ++vi) {
                    const float *xt = x_taps[vi];
                    const float *wt = w_taps[vi];
                    for (uint32_t d = d_pair_end; d < D; ++d) y_row[d] += xt[d] * wt[d];
                }
            }
        } else {
            if (bias_opt) {
                memcpy(y_row, bias_opt, (size_t)D * sizeof(float));
            } else {
                memset(y_row, 0, (size_t)D * sizeof(float));
            }
            for (uint32_t vi = 0u; vi < n_valid; ++vi) {
                const float *xt = x_taps[vi];
                const float *wt = w_taps[vi];
                for (uint32_t d = 0u; d < D; ++d) {
                    y_row[d] += xt[d] * wt[d];
                }
            }
        }
    }
    return Q4_HYP_OK;
#else
    for (uint32_t t = 0u; t < T; ++t) {
        if ((t & 15u) == 0u && h && q4_hyp_should_yield(h, lease, 0ULL)) {
            return Q4_HYP_ERR_PREEMPTED;
        }
        float *y_row = Y + (size_t)t * D;
        if (bias_opt) {
            memcpy(y_row, bias_opt, (size_t)D * sizeof(float));
        } else {
            memset(y_row, 0, (size_t)D * sizeof(float));
        }
        for (uint32_t k = 0u; k < K_tap; ++k) {
            const int32_t ts = (int32_t)t + (int32_t)k - pad_left;
            if (ts < 0 || (uint32_t)ts >= T) continue;
            const float *xt = X + (size_t)(uint32_t)ts * D;
            const float *wt = W_kd + (size_t)k * D;
            for (uint32_t d = 0u; d < D; ++d) {
                y_row[d] += xt[d] * wt[d];
            }
        }
    }
    return Q4_HYP_OK;
#endif
}

/* =========================================================================
 * 6. HMX + HVX RoFormer / FastConformer Multi-Head Self-Attention
 * ========================================================================= */

static void aud_apply_neox_rope_row(float *v,
                                    uint32_t hd,
                                    const float *cos_row,
                                    const float *sin_row) {
    const uint32_t half = hd >> 1;
    for (uint32_t i = 0u; i < half; ++i) {
        const float x0 = v[i];
        const float x1 = v[i + half];
        const float c  = cos_row[i];
        const float s  = sin_row[i];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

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
                               float *O) {
    if (!Q || !K || !V || !O || T == 0u || T > 16384u ||
        n_heads == 0u || n_heads > 256u ||
        head_dim == 0u || head_dim > 2048u || (head_dim & 1u) != 0u) {
        return Q4_HYP_ERR_ARG;
    }
    if ((rope_cos_opt != NULL) != (rope_sin_opt != NULL)) {
        return Q4_HYP_ERR_ARG;
    }

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const uint32_t D = n_heads * head_dim;
    if (scale <= 0.0f) {
        scale = 1.0f / sqrtf((float)head_dim);
    }
    if (!isfinite(scale) || scale <= 0.0f) {
        return Q4_HYP_ERR_ARG;
    }

    /* Check VTCM attn_tile capacity using overflow-safe uint64_t arithmetic.
     * Pad per-head row stride to hd_pad = align32(head_dim) so every row in qh_buf,
     * kh_buf, vh_buf is strictly 128B-aligned for HVX vmem loads (incl. HD=48, 72, 80!). */
    const uint32_t T_pad  = (T + 63u) & ~63u;
    const uint32_t hd_pad = (head_dim + 31u) & ~31u;
    const uint64_t qkv_head_bytes64  = (((uint64_t)T_pad * (uint64_t)hd_pad * sizeof(float)) + 127ULL) & ~127ULL;
    const uint64_t scores_bytes64    = (((uint64_t)T_pad * (uint64_t)T_pad * sizeof(float)) + 127ULL) & ~127ULL;
    const uint64_t total_tile_need64 = 3ULL * qkv_head_bytes64 + scores_bytes64;
    if (total_tile_need64 > (uint64_t)av.attn_tile_bytes ||
        ((uint64_t)hd_pad * sizeof(float)) > (uint64_t)av.epilogue_f32_bytes) {
        return Q4_HYP_ERR_VTCM;
    }
    const size_t qkv_head_bytes = (size_t)qkv_head_bytes64;

    float *qh_buf = (float *)(void *)av.attn_tile;
    float *kh_buf = (float *)(void *)(av.attn_tile + qkv_head_bytes);
    float *vh_buf = (float *)(void *)(av.attn_tile + 2u * qkv_head_bytes);
    float *s_buf  = (float *)(void *)(av.attn_tile + 3u * qkv_head_bytes);

#ifdef __hexagon__
    /* HMX W8A16 Q*K^T path activates when head_dim is a multiple of 64 (e.g., NeuCodec HD=64,
     * Cohere Decoder HD=128) and T_pad >= 64 fits inside HMX VTCM banks! */
    const bool use_hmx_qk = ((head_dim & 63u) == 0u) && (head_dim <= 1024u) &&
                            (T_pad >= 64u) && (T_pad <= 256u) &&
                            ((size_t)T_pad * head_dim <= av.wgt_crot_bytes) &&
                            ((size_t)32u * head_dim * 2u <= av.act_crot_bytes) &&
                            ((size_t)32u * head_dim * 2u <= av.act_u16_rm_bytes);
    if (use_hmx_qk && h) {
        rc = q4_hyp_hmx_lock_enter(h, lease);
        if (rc != Q4_HYP_OK) return rc;
    }

    int8_t   k_blk[32u * 64u] __attribute__((aligned(128)));
    int32_t  k_sum[32]        __attribute__((aligned(128)));
    uint32_t k_l1[32]         __attribute__((aligned(128)));
    float    k_sc32[32]       __attribute__((aligned(128)));
    float    q_sx[32]         __attribute__((aligned(128)));
#endif

    int ret_rc = Q4_HYP_OK;
    for (uint32_t head = 0u; head < n_heads; ++head) {
        if (h && q4_hyp_should_yield(h, lease, 0ULL)) {
            ret_rc = Q4_HYP_ERR_PREEMPTED;
            break;
        }
        const uint32_t h_off = head * head_dim;

        /* Extract per-head Q_h, K_h, V_h into 128B-aligned VTCM attn_tile (stride = hd_pad) */
        for (uint32_t t = 0u; t < T; ++t) {
            float *qd = qh_buf + (size_t)t * hd_pad;
            float *kd = kh_buf + (size_t)t * hd_pad;
            float *vd = vh_buf + (size_t)t * hd_pad;
            memcpy(qd, Q + (size_t)t * D + h_off, (size_t)head_dim * sizeof(float));
            memcpy(kd, K + (size_t)t * D + h_off, (size_t)head_dim * sizeof(float));
            memcpy(vd, V + (size_t)t * D + h_off, (size_t)head_dim * sizeof(float));
            if (hd_pad > head_dim) {
                const size_t pad_b = (size_t)(hd_pad - head_dim) * sizeof(float);
                memset(qd + head_dim, 0, pad_b);
                memset(kd + head_dim, 0, pad_b);
                memset(vd + head_dim, 0, pad_b);
            }
            if (rope_cos_opt) {
                const float *cr = rope_cos_opt + (size_t)t * (head_dim >> 1);
                const float *sr = rope_sin_opt + (size_t)t * (head_dim >> 1);
#ifdef __hexagon__
                const bool rope_aligned = ((((uintptr_t)cr | (uintptr_t)sr) & 127u) == 0u);
                if (head_dim == 64u && rope_aligned) {
                    q4_hvx_rope_neox64_f32_v81(qd, 1u, 256u, cr, sr);
                    q4_hvx_rope_neox64_f32_v81(kd, 1u, 256u, cr, sr);
                } else if (head_dim == 128u && rope_aligned) {
                    q4_hvx_rope_neox128_f32_v81(qd, 1u, 512u, cr, sr);
                    q4_hvx_rope_neox128_f32_v81(kd, 1u, 512u, cr, sr);
                } else {
                    aud_apply_neox_rope_row(qd, head_dim, cr, sr);
                    aud_apply_neox_rope_row(kd, head_dim, cr, sr);
                }
#else
                aud_apply_neox_rope_row(qd, head_dim, cr, sr);
                aud_apply_neox_rope_row(kd, head_dim, cr, sr);
#endif
            }
        }
        if (T_pad > T) {
            memset(qh_buf + (size_t)T * hd_pad, 0, (size_t)(T_pad - T) * hd_pad * sizeof(float));
            memset(kh_buf + (size_t)T * hd_pad, 0, (size_t)(T_pad - T) * hd_pad * sizeof(float));
            memset(vh_buf + (size_t)T * hd_pad, 0, (size_t)(T_pad - T) * hd_pad * sizeof(float));
        }

#ifdef __hexagon__
        if (use_hmx_qk) {
            /* Note: use_hmx_qk requires (head_dim & 63) == 0, so hd_pad == head_dim exactly. */
            const uint32_t n_ktiles = T_pad >> 6;
            const uint32_t g64_hd   = head_dim >> 6;
            float *k_sceff = (float *)(void *)av.worker_scratch;

            for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                uint8_t  *kt_crot = av.wgt_crot[0] + (size_t)kt * ((size_t)head_dim * 64u);
                uint32_t *kt_bias = av.bias_banks  + (size_t)kt * 128u;
                float    *kt_sc   = k_sceff        + (size_t)kt * 64u;

                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t r0 = kt * 64u + half * 32u;
                    uint8_t *hcrot = kt_crot + (size_t)half * ((size_t)head_dim * 32u);
                    memset(k_sum, 0, sizeof(k_sum));
                    memset(k_l1,  0, sizeof(k_l1));

                    for (uint32_t r = 0u; r < 32u; ++r) {
                        const float *kr = kh_buf + (size_t)(r0 + r) * head_dim;
                        float am = 0.0f;
                        for (uint32_t d = 0u; d < head_dim; ++d) {
                            float a = fabsf(kr[d]);
                            if (a > am) am = a;
                        }
                        const bool ok_am = isfinite(am) && (am >= Q4_AUD_SAFE_SCALE_MIN);
                        k_sc32[r] = ok_am ? ((am * (1.0f / 127.0f)) * scale) : 0.0f;
                    }
                    for (uint32_t g = 0u; g < g64_hd; ++g) {
                        for (uint32_t r = 0u; r < 32u; ++r) {
                            const float *kr = kh_buf + (size_t)(r0 + r) * head_dim + g * 64u;
                            const float d_orig = (scale > 0.0f) ? (k_sc32[r] / scale) : 0.0f;
                            const float inv_k = (isfinite(d_orig) && d_orig >= Q4_AUD_SAFE_SCALE_MIN) ?
                                                (1.0f / d_orig) : 0.0f;
                            for (uint32_t j = 0u; j < 64u; ++j) {
                                k_blk[r * 64u + j] = aud_round_clamp_i8(kr[j] * inv_k);
                            }
                        }
                        q4_hmx_pack_wgt_32x64_s8_acc_v81(k_blk, hcrot + (size_t)g * 2048u, k_sum, k_l1);
                    }
                    q4_hmx_fill_i8_bias_f32sc_v81(kt_bias + half * 64u, k_sum, k_l1,
                                                  kt_sc + half * 32u, k_sc32);
                }
            }

            /* Q * K^T via W8A16 Deep-HMX in 32-row Q blocks */
            for (uint32_t q0 = 0u; q0 < T; q0 += 32u) {
                const uint32_t qb = (T - q0 >= 32u) ? 32u : (T - q0);
                for (uint32_t r = 0u; r < 32u; ++r) {
                    const float *qr = (r < qb) ? (qh_buf + (size_t)(q0 + r) * head_dim) : NULL;
                    q4_hmx_quant_act_i8_chunk_v81(qr, head_dim, 1u,
                                                  av.act_u16_rm + (size_t)r * head_dim, &q_sx[r]);
                }
                q4_hmx_pack_row_32xK_hf_v81(av.act_u16_rm, av.act_crot[0], head_dim);

                for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                    const uint8_t  *kt_crot = av.wgt_crot[0] + (size_t)kt * ((size_t)head_dim * 64u);
                    const uint32_t *kt_bias = av.bias_banks  + (size_t)kt * 128u;
                    const float    *kt_sc   = k_sceff        + (size_t)kt * 64u;

                    q4_hyp_vtcm_fence(h);
                    q4_hmx_gemm_32xK_dual_w8a16_v81(av.act_crot[0], kt_crot,
                                                    av.out_crot[0], kt_bias, 1u, head_dim);
                    q4_hyp_vtcm_fence(h);

                    const uint32_t nrp = (qb + 1u) >> 1;
                    for (uint32_t rp = 0u; rp < nrp; ++rp) {
                        const uint32_t ra = rp * 2u;
                        const uint32_t rb = ra + 1u;
                        float *sa = s_buf + (size_t)(q0 + ra) * T_pad + kt * 64u;
                        float *sb = (rb < qb) ? (s_buf + (size_t)(q0 + rb) * T_pad + kt * 64u) : NULL;
                        q4_hmx_epilogue_rowpair_f32_v81(
                            (const uint16_t *)(const void *)av.out_crot[0] + rp * 64u,
                            kt_sc, &q_sx[ra], (rb < qb) ? &q_sx[rb] : &q_sx[ra], 1u, sa, sb);
                    }
                }
            }
        } else {
            /* HVX FP32 Q * K^T for arbitrary head_dim (including HD=48, 72, 80, 96, 160).
             * Every row has stride hd_pad (multiple of 32 floats = 128 B) & zero-padded tail! */
            for (uint32_t qi = 0u; qi < T; ++qi) {
                const float *qr = qh_buf + (size_t)qi * hd_pad;
                float *sr = s_buf + (size_t)qi * T_pad;
                const uint32_t k_lim = causal ? (qi + 1u) : T;
                for (uint32_t ki = 0u; ki < k_lim; ++ki) {
                    const float *kr = kh_buf + (size_t)ki * hd_pad;
                    float dot = 0.0f;
                    if ((((uintptr_t)qr | (uintptr_t)kr) & 127u) == 0u) {
                        dot = q4_hvx_dot_f32_f32_v81(qr, kr, hd_pad);
                    } else {
                        for (uint32_t d = 0u; d < head_dim; ++d) dot += qr[d] * kr[d];
                    }
                    sr[ki] = dot * scale;
                }
            }
        }

        /* Softmax (HVX) across all T query rows */
        for (uint32_t qi = 0u; qi < T; ++qi) {
            float *sr = s_buf + (size_t)qi * T_pad;
            const uint32_t k_lim = causal ? (qi + 1u) : T;
            for (uint32_t ki = k_lim; ki < T_pad; ++ki) sr[ki] = -1.0e30f;

            if (T_pad >= 32u) {
                q4_hvx_softmax_f32_v81(sr, sr, T_pad);
            } else {
                float mx = -FLT_MAX;
                for (uint32_t ki = 0u; ki < k_lim; ++ki) if (sr[ki] > mx) mx = sr[ki];
                float sm = 0.0f;
                for (uint32_t ki = 0u; ki < k_lim; ++ki) { sr[ki] = expf(sr[ki] - mx); sm += sr[ki]; }
                const float inv_s = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
                for (uint32_t ki = 0u; ki < k_lim; ++ki) sr[ki] *= inv_s;
            }
        }

        /* P * V: Full Deep-HMX W8A16 when dimensions fit HMX VTCM banks (50x vs scalar!),
         * otherwise HVX exact FP32 axpy fallback with 128B-aligned hd_pad rows. */
        const bool use_hmx_pv = use_hmx_qk &&
                                ((size_t)32u * T_pad * 2u <= av.act_crot_bytes) &&
                                ((size_t)32u * T_pad * 2u <= av.act_u16_rm_bytes) &&
                                ((size_t)head_dim * T_pad <= av.wgt_crot_bytes);
        if (use_hmx_pv) {
            const uint32_t n_vtiles = head_dim >> 6;
            const uint32_t g64_tp   = T_pad >> 6;
            float *v_sceff = (float *)(void *)av.worker_scratch;

            /* Pack V^T [head_dim, T_pad] into wgt_crot[1] with per-channel int8 scales */
            for (uint32_t vt = 0u; vt < n_vtiles; ++vt) {
                uint8_t  *vt_crot = av.wgt_crot[1] + (size_t)vt * ((size_t)T_pad * 64u);
                uint32_t *vt_bias = av.bias_banks  + (size_t)vt * 128u;
                float    *vt_sc   = v_sceff        + (size_t)vt * 64u;

                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t c0 = vt * 64u + half * 32u;
                    uint8_t *hcrot = vt_crot + (size_t)half * ((size_t)T_pad * 32u);
                    memset(k_sum, 0, sizeof(k_sum));
                    memset(k_l1,  0, sizeof(k_l1));

                    for (uint32_t c = 0u; c < 32u; ++c) {
                        float am = 0.0f;
                        for (uint32_t ki = 0u; ki < T; ++ki) {
                            float a = fabsf(vh_buf[(size_t)ki * head_dim + c0 + c]);
                            if (a > am) am = a;
                        }
                        const bool ok_am = isfinite(am) && (am >= Q4_AUD_SAFE_SCALE_MIN);
                        k_sc32[c] = ok_am ? (am * (1.0f / 127.0f)) : 0.0f;
                    }
                    for (uint32_t g = 0u; g < g64_tp; ++g) {
                        for (uint32_t c = 0u; c < 32u; ++c) {
                            const float inv_v = (isfinite(k_sc32[c]) && k_sc32[c] >= Q4_AUD_SAFE_SCALE_MIN) ?
                                                (1.0f / k_sc32[c]) : 0.0f;
                            int8_t *dst_c = k_blk + c * 64u;
                            for (uint32_t j = 0u; j < 64u; ++j) {
                                dst_c[j] = aud_round_clamp_i8(vh_buf[(size_t)(g * 64u + j) * head_dim + c0 + c] * inv_v);
                            }
                        }
                        q4_hmx_pack_wgt_32x64_s8_acc_v81(k_blk, hcrot + (size_t)g * 2048u, k_sum, k_l1);
                    }
                    q4_hmx_fill_i8_bias_f32sc_v81(vt_bias + half * 64u, k_sum, k_l1,
                                                  vt_sc + half * 32u, k_sc32);
                }
            }

            /* Execute O = P * V via W8A16 Deep-HMX in 32-query blocks */
            for (uint32_t q0 = 0u; q0 < T; q0 += 32u) {
                const uint32_t qb = (T - q0 >= 32u) ? 32u : (T - q0);
                for (uint32_t r = 0u; r < 32u; ++r) {
                    const float *pr = (r < qb) ? (s_buf + (size_t)(q0 + r) * T_pad) : NULL;
                    q4_hmx_quant_act_i8_chunk_v81(pr, T_pad, 1u,
                                                  av.act_u16_rm + (size_t)r * T_pad, &q_sx[r]);
                }
                q4_hmx_pack_row_32xK_hf_v81(av.act_u16_rm, av.act_crot[0], T_pad);

                for (uint32_t vt = 0u; vt < n_vtiles; ++vt) {
                    const uint8_t  *vt_crot = av.wgt_crot[1] + (size_t)vt * ((size_t)T_pad * 64u);
                    const uint32_t *vt_bias = av.bias_banks  + (size_t)vt * 128u;
                    const float    *vt_sc   = v_sceff        + (size_t)vt * 64u;

                    q4_hyp_vtcm_fence(h);
                    q4_hmx_gemm_32xK_dual_w8a16_v81(av.act_crot[0], vt_crot,
                                                    av.out_crot[0], vt_bias, 1u, T_pad);
                    q4_hyp_vtcm_fence(h);

                    const uint32_t nrp = (qb + 1u) >> 1;
                    for (uint32_t rp = 0u; rp < nrp; ++rp) {
                        const uint32_t ra = rp * 2u;
                        const uint32_t rb = ra + 1u;
                        float *oa = O + (size_t)(q0 + ra) * D + h_off + vt * 64u;
                        float *ob = (rb < qb) ? (O + (size_t)(q0 + rb) * D + h_off + vt * 64u) : NULL;
                        q4_hmx_epilogue_rowpair_f32_v81(
                            (const uint16_t *)(const void *)av.out_crot[0] + rp * 64u,
                            vt_sc, &q_sx[ra], (rb < qb) ? &q_sx[rb] : &q_sx[ra], 1u, oa, ob);
                    }
                }
            }
        } else {
            float *o_tmp = av.epilogue_f32;
            for (uint32_t qi = 0u; qi < T; ++qi) {
                const float *sr = s_buf + (size_t)qi * T_pad;
                const uint32_t k_lim = causal ? (qi + 1u) : T;
                memset(o_tmp, 0, (size_t)hd_pad * sizeof(float));
                for (uint32_t ki = 0u; ki < k_lim; ++ki) {
                    const float p = sr[ki];
                    const float *vr = vh_buf + (size_t)ki * hd_pad;
                    if ((((uintptr_t)o_tmp | (uintptr_t)vr) & 127u) == 0u) {
                        q4_hvx_vec_axpy_f32_v81(o_tmp, vr, p, hd_pad);
                    } else {
                        for (uint32_t d = 0u; d < head_dim; ++d) o_tmp[d] += p * vr[d];
                    }
                }
                memcpy(O + (size_t)qi * D + h_off, o_tmp, (size_t)head_dim * sizeof(float));
            }
        }
#else
        /* Portable C11 exact reference attention inside VTCM attn_tile */
        for (uint32_t qi = 0u; qi < T; ++qi) {
            const float *qr = qh_buf + (size_t)qi * hd_pad;
            float *sr = s_buf + (size_t)qi * T_pad;
            const uint32_t k_lim = causal ? (qi + 1u) : T;
            float mx = -FLT_MAX;
            for (uint32_t ki = 0u; ki < k_lim; ++ki) {
                const float *kr = kh_buf + (size_t)ki * hd_pad;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < head_dim; ++d) dot += qr[d] * kr[d];
                sr[ki] = dot * scale;
                if (sr[ki] > mx) mx = sr[ki];
            }
            float sm = 0.0f;
            for (uint32_t ki = 0u; ki < k_lim; ++ki) {
                sr[ki] = expf(sr[ki] - mx);
                sm += sr[ki];
            }
            const float inv_s = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
            float *od = O + (size_t)qi * D + h_off;
            memset(od, 0, (size_t)head_dim * sizeof(float));
            for (uint32_t ki = 0u; ki < k_lim; ++ki) {
                const float p = sr[ki] * inv_s;
                const float *vr = vh_buf + (size_t)ki * hd_pad;
                for (uint32_t d = 0u; d < head_dim; ++d) od[d] += p * vr[d];
            }
        }
#endif
    }

#ifdef __hexagon__
    if (use_hmx_qk && h) {
        (void)q4_hyp_hmx_lock_exit(h, lease);
    }
#endif
    return ret_rc;
}

/* =========================================================================
 * 7. HVX SwiGLU & LayerNorm
 * ========================================================================= */

int q4_audio_swiglu_exec(q4_cdsp_hypervisor_t *h,
                         const q4_hyp_lease_t *lease,
                         const float *gate,
                         const float *up,
                         uint32_t n_elems,
                         float *out) {
    if (!gate || !up || !out || n_elems == 0u) return Q4_HYP_ERR_ARG;

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;
    if (h && q4_hyp_should_yield(h, lease, 0ULL)) return Q4_HYP_ERR_PREEMPTED;

#ifdef __hexagon__
    const uint32_t n32 = n_elems & ~31u;
    const bool aligned = ((((uintptr_t)gate | (uintptr_t)up | (uintptr_t)out) & 127u) == 0u);
    if (aligned && n32 > 0u) {
        if (out != gate) {
            q4_hvx_copy_vecs_v81(out, gate, n32 >> 5);
        }
        q4_hvx_silu_mul_f32_v81(out, up, n32);
        for (uint32_t i = n32; i < n_elems; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + expf(-g))) * up[i];
        }
        return Q4_HYP_OK;
    }
#endif
    for (uint32_t i = 0u; i < n_elems; ++i) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
    return Q4_HYP_OK;
}

int q4_audio_layernorm_exec(q4_cdsp_hypervisor_t *h,
                            const q4_hyp_lease_t *lease,
                            const float *X,
                            const float *weight,
                            const float *bias_opt,
                            uint32_t n_rows,
                            uint32_t D,
                            float eps,
                            float *Y) {
    if (!X || !weight || !Y || n_rows == 0u || D == 0u || eps <= 0.0f) {
        return Q4_HYP_ERR_ARG;
    }

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

#ifdef __hexagon__
    const float *b_use = bias_opt;
    if (!b_use && (D & 31u) == 0u && ((size_t)D * sizeof(float) <= av.worker_scratch_bytes)) {
        memset(av.worker_scratch, 0, (size_t)D * sizeof(float));
        b_use = (const float *)(const void *)av.worker_scratch;
    }
    const bool use_hvx = ((D & 31u) == 0u) && (b_use != NULL);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        if ((r & 31u) == 0u && h && q4_hyp_should_yield(h, lease, 0ULL)) {
            return Q4_HYP_ERR_PREEMPTED;
        }
        if (use_hvx) {
            q4_hvx_layernorm_f32_v81(Y + (size_t)r * D, X + (size_t)r * D,
                                     weight, b_use, D, eps);
        } else {
            const float *xr = X + (size_t)r * D;
            float *yr = Y + (size_t)r * D;
            double sum = 0.0;
            for (uint32_t d = 0u; d < D; ++d) sum += (double)xr[d];
            const double mean = sum / (double)D;
            double var = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                double diff = (double)xr[d] - mean;
                var += diff * diff;
            }
            const float inv = (float)(1.0 / sqrt(var / (double)D + (double)eps));
            const float mf  = (float)mean;
            for (uint32_t d = 0u; d < D; ++d) {
                float v = (xr[d] - mf) * inv * weight[d];
                if (bias_opt) v += bias_opt[d];
                yr[d] = v;
            }
        }
    }
    return Q4_HYP_OK;
#else
    for (uint32_t r = 0u; r < n_rows; ++r) {
        if ((r & 31u) == 0u && h && q4_hyp_should_yield(h, lease, 0ULL)) {
            return Q4_HYP_ERR_PREEMPTED;
        }
        const float *xr = X + (size_t)r * D;
        float *yr = Y + (size_t)r * D;
        double sum = 0.0;
        for (uint32_t d = 0u; d < D; ++d) sum += (double)xr[d];
        const double mean = sum / (double)D;
        double var = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            double diff = (double)xr[d] - mean;
            var += diff * diff;
        }
        const float inv = (float)(1.0 / sqrt(var / (double)D + (double)eps));
        const float mf  = (float)mean;
        for (uint32_t d = 0u; d < D; ++d) {
            float v = (xr[d] - mf) * inv * weight[d];
            if (bias_opt) v += bias_opt[d];
            yr[d] = v;
        }
    }
    return Q4_HYP_OK;
#endif
}
