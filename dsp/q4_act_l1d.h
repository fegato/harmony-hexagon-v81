/*
 * q4_act_l1d.h — Compact L1D-Resident Q8 Activation Layout (<= 4 KiB/row)
 *
 * Keeps M=1..6 decode and speculative-verify activation rows in a single
 * 128B-aligned contiguous slab (<= 13.5 KiB for K=2048 M=6, <= 3.75 KiB for
 * K=512 M=6, strictly < 32 KiB Hexagon L1D!) with zero pointer-chasing across
 * separate q8/d/sum allocations:
 *
 *   1) G=64 TILE32 (Q8_G64 / W4_G64 / W6_G64 / W3_G64 / W2_G64):
 *      - K = 2048 (ng=32): row_stride = 2,304 B (18 x 128B vectors <= 4 KiB)
 *          [+   0 .. 2047] int8_t  q8[2048]   (16 HVX vectors)
 *          [+2048 .. 2175] float   d[32]      ( 1 HVX vector, 128B aligned)
 *          [+2176 .. 2303] int32_t sum_q[32]  ( 1 HVX vector, 128B aligned)
 *      - K =  512 (ng= 8): row_stride =   640 B ( 5 x 128B vectors <= 4 KiB)
 *          [+   0 ..  511] int8_t  q8[512]    ( 4 HVX vectors)
 *          [+ 512 ..  543] float   d[8]       (32 B, inline tail vector)
 *          [+ 544 ..  575] int32_t sum_q[8]   (32 B, inline tail vector)
 *          [+ 576 ..  639] zero pad           (64 B, 128B row alignment)
 *      - General K <= 3584 (K % 256 == 0):
 *          d_off   = K
 *          sum_off = K + align128((K / 64) * 4)
 *          stride  = sum_off + align128((K / 64) * 4)   (<= 4,096 B)
 *
 *   2) FITQ per-row symmetric INT8 + inline {scale, sum_a}:
 *      - K = 2048: row_stride = 2,176 B (17 x 128B vectors, M=6 = 12.75 KiB)
 *      - K =  512: row_stride =   640 B ( 5 x 128B vectors, M=6 =  3.75 KiB)
 *          [+0 .. K-1]   int8_t  q8[K]
 *          [+K .. K+127] q4_act_l1d_fitq_meta_t { float scale; int32_t sum_a; }
 *
 * Clean-room Apache-2.0, portable ISO C11 + Hexagon v79/v81/v85 HVX.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef Q4_ACT_L1D_H
#define Q4_ACT_L1D_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_ACT_L1D_MAX_ROW_BYTES      4096u  /* <= 4 KiB/row hard L1D ceiling */
#define Q4_ACT_L1D_MAX_M              8u     /* M=1..8 fits in <= 18 KiB (K=2048) < 32 KiB L1D */

#define Q4_ACT_L1D_G64_K2048_STRIDE   2304u  /* 2048 + 128 + 128 */
#define Q4_ACT_L1D_G64_K2048_D_OFF    2048u
#define Q4_ACT_L1D_G64_K2048_SUM_OFF  2176u

#define Q4_ACT_L1D_G64_K512_STRIDE    640u   /* 512 + 128 (d[8]@+512, sum[8]@+544) */
#define Q4_ACT_L1D_G64_K512_D_OFF     512u
#define Q4_ACT_L1D_G64_K512_SUM_OFF   544u

#define Q4_ACT_L1D_FITQ_K2048_STRIDE  2176u  /* 2048 + 128 */
#define Q4_ACT_L1D_FITQ_K512_STRIDE   640u   /*  512 + 128 */

typedef struct __attribute__((aligned(128))) q4_act_l1d_fitq_meta_s {
    float    scale;
    int32_t  sum_a;
    uint32_t reserved[30];
} q4_act_l1d_fitq_meta_t;

_Static_assert(sizeof(q4_act_l1d_fitq_meta_t) == 128, "q4_act_l1d_fitq_meta_t must be 128 bytes");

static inline uint32_t q4_act_l1d_g64_d_off(uint32_t K) {
    return K;
}

static inline uint32_t q4_act_l1d_g64_sum_off(uint32_t K) {
    if (K == 512u) return Q4_ACT_L1D_G64_K512_SUM_OFF;
    const uint32_t ng_bytes = (K >> 6) * 4u;
    return K + ((ng_bytes + 127u) & ~127u);
}

static inline uint32_t q4_act_l1d_g64_stride(uint32_t K) {
    if (K == 2048u) return Q4_ACT_L1D_G64_K2048_STRIDE;
    if (K == 512u)  return Q4_ACT_L1D_G64_K512_STRIDE;
    if (K == 0u || (K & 255u) != 0u) return 0u;
    const uint32_t ng_bytes = (K >> 6) * 4u;
    const uint32_t grp_pad  = (ng_bytes + 127u) & ~127u;
    const uint32_t stride   = K + 2u * grp_pad;
    return (stride <= Q4_ACT_L1D_MAX_ROW_BYTES) ? stride : 0u;
}

static inline uint32_t q4_act_l1d_fitq_stride(uint32_t K) {
    if (K == 0u || (K & 127u) != 0u) return 0u;
    const uint32_t stride = K + 128u;
    return (stride <= Q4_ACT_L1D_MAX_ROW_BYTES) ? stride : 0u;
}

static inline int8_t *q4_act_l1d_g64_q_ptr(uint8_t *slab, uint32_t K, uint32_t row) {
    return (int8_t *)(slab + (size_t)row * q4_act_l1d_g64_stride(K));
}

static inline const int8_t *q4_act_l1d_g64_q_cptr(const uint8_t *slab, uint32_t K, uint32_t row) {
    return (const int8_t *)(slab + (size_t)row * q4_act_l1d_g64_stride(K));
}

static inline float *q4_act_l1d_g64_d_ptr(uint8_t *slab, uint32_t K, uint32_t row) {
    return (float *)(slab + (size_t)row * q4_act_l1d_g64_stride(K) + q4_act_l1d_g64_d_off(K));
}

static inline const float *q4_act_l1d_g64_d_cptr(const uint8_t *slab, uint32_t K, uint32_t row) {
    return (const float *)(slab + (size_t)row * q4_act_l1d_g64_stride(K) + q4_act_l1d_g64_d_off(K));
}

static inline int32_t *q4_act_l1d_g64_sum_ptr(uint8_t *slab, uint32_t K, uint32_t row) {
    return (int32_t *)(slab + (size_t)row * q4_act_l1d_g64_stride(K) + q4_act_l1d_g64_sum_off(K));
}

static inline const int32_t *q4_act_l1d_g64_sum_cptr(const uint8_t *slab, uint32_t K, uint32_t row) {
    return (const int32_t *)(slab + (size_t)row * q4_act_l1d_g64_stride(K) + q4_act_l1d_g64_sum_off(K));
}

static inline q4_act_l1d_fitq_meta_t *q4_act_l1d_fitq_meta_ptr(uint8_t *slab, uint32_t K, uint32_t row) {
    return (q4_act_l1d_fitq_meta_t *)(slab + (size_t)row * q4_act_l1d_fitq_stride(K) + K);
}

static inline const q4_act_l1d_fitq_meta_t *q4_act_l1d_fitq_meta_cptr(const uint8_t *slab, uint32_t K, uint32_t row) {
    return (const q4_act_l1d_fitq_meta_t *)(slab + (size_t)row * q4_act_l1d_fitq_stride(K) + K);
}

/* Portable ISO C11 reference packer for host-ref and golden parity verification. */
static inline int q4_act_l1d_pack_g64_ref(const float *x, uint32_t M, uint32_t K, uint8_t *slab) {
    const uint32_t stride = q4_act_l1d_g64_stride(K);
    if (!x || !slab || M == 0u || stride == 0u) return -1;
    const uint32_t ng      = K >> 6;
    const uint32_t d_off   = q4_act_l1d_g64_d_off(K);
    const uint32_t sum_off = q4_act_l1d_g64_sum_off(K);
    const uint32_t min_norm_u = 0x04000000u; /* matches hvx_elem_v81.S v21 */
    float min_norm = 0.0f;
    memcpy(&min_norm, &min_norm_u, 4);

    for (uint32_t t = 0u; t < M; ++t) {
        const float *xr = x + (size_t)t * K;
        uint8_t     *rb = slab + (size_t)t * stride;
        int8_t      *qr = (int8_t *)rb;
        float       *dr = (float *)(rb + d_off);
        int32_t     *sr = (int32_t *)(rb + sum_off);
        /* Zero any inline tail padding beyond sum_q for deterministic L1D slab bytes. */
        if (K == 512u) {
            memset(rb + 576u, 0, 64u);
        }
        for (uint32_t g = 0u; g < ng; ++g) {
            const float *xg = xr + (size_t)g * 64u;
            int8_t      *qg = qr + (size_t)g * 64u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 64u; ++i) {
                float a = fabsf(xg[i]);
                if (a > amax) amax = a;
            }
            if (!(amax > min_norm)) {
                dr[g] = 0.0f;
                sr[g] = 0;
                memset(qg, 0, 64u);
                continue;
            }
            const float d   = amax / 127.0f;
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int32_t s = 0;
            for (uint32_t i = 0u; i < 64u; ++i) {
                float v = xg[i] * inv;
                int32_t q = (int32_t)((v >= 0.0f) ? (v + 0.5f) : (v - 0.5f));
                if (q >  127) q =  127;
                if (q < -127) q = -127;
                qg[i] = (int8_t)q;
                s += q;
            }
            dr[g] = d;
            sr[g] = s;
        }
    }
    return 0;
}

static inline int q4_act_l1d_pack_fitq_ref(const float *x, uint32_t M, uint32_t K, uint8_t *slab) {
    const uint32_t stride = q4_act_l1d_fitq_stride(K);
    if (!x || !slab || M == 0u || stride == 0u) return -1;
    for (uint32_t t = 0u; t < M; ++t) {
        const float *xr = x + (size_t)t * K;
        uint8_t     *rb = slab + (size_t)t * stride;
        int8_t      *qr = (int8_t *)rb;
        q4_act_l1d_fitq_meta_t *meta = (q4_act_l1d_fitq_meta_t *)(rb + K);
        memset(meta, 0, sizeof(*meta));
        float amax = 0.0f;
        for (uint32_t i = 0u; i < K; ++i) {
            float a = fabsf(xr[i]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            memset(qr, 0, K);
            meta->scale = 0.0f;
            meta->sum_a = 0;
            continue;
        }
        const float inv = 127.0f / amax;
        int32_t sa = 0;
        for (uint32_t i = 0u; i < K; ++i) {
            float v = xr[i] * inv;
            if (v >  127.0f) v =  127.0f;
            if (v < -127.0f) v = -127.0f;
            int32_t q = (int32_t)nearbyintf(v);
            if (q >  127) q =  127;
            if (q < -127) q = -127;
            qr[i] = (int8_t)q;
            sa += q;
        }
        meta->scale = amax / 127.0f;
        meta->sum_a = sa;
    }
    return 0;
}

#ifdef __hexagon__
/* Pure-assembly Hexagon HVX compact L1D Q8 activation packer (4 groups / iter,
 * 0 HVX stack spills, strictly IEEE Vsf across loops, 0 XQF32 hazards).
 * Supports K == 2048 (stride=2304 B) and K == 512 (stride=640 B), M >= 1. */
void q4_hvx_quant_q8_g64_l1d_v81(const float *x, uint32_t M, uint32_t K, uint8_t *l1d_slab);

/* Lockstep 6-token (M=6) 1x-weight-read TILE32 W4/Q8 K=2048 2-row dot products
 * reading directly from compact L1D slab (x_stride=2304 B, 13.5 KiB total in L1D!). */
void q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81(const uint8_t *qr0, uint32_t row_stride,
                                             const uint8_t *l1d_slab, uint32_t x_stride,
                                             uint32_t nb2k, int32_t *out_base);
void q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81(const int8_t *qr0, uint32_t row_stride,
                                             const uint8_t *l1d_slab, uint32_t x_stride,
                                             uint32_t nb2k, int32_t *out_base);

/* 1x-FP16-scale-decode multi-token (M=1..6) fused scale+reduce reading inline
 * d[32] (@+2048) & sum[32] (@+2176) directly from compact L1D slab (0 pointer chasing!).
 * m_and_bias_c = (M << 16) | (bias_c & 0xFFFFu). Writes M*4 FP32 outputs to out_m4. */
void q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81(const int32_t *dots4_base,
                                                const uint8_t *l1d_slab,
                                                const uint16_t *sr0,
                                                uint32_t m_and_bias_c,
                                                float inv_sh,
                                                float *out_m4);

/* Lockstep multi-token (M=1..6) 1x-weight-read TILE32 W4/Q8 K=512 32-row GEMV
 * pinning all M tokens' x[0..255] in HVX regs and reading inline d[8]/sum[8]
 * from 640 B/row compact L1D slab (M=6 = 3.75 KiB in L1D!).
 * y_stride_and_m = (y_stride_floats << 4) | (M & 0xFu). */
void q4_hvx_gemv_t32_w4_k512_32rows_m_l1d_v81(const uint8_t *tile_q0,
                                              const uint16_t *sr0,
                                              const uint8_t *l1d_slab,
                                              uint32_t y_stride_and_m,
                                              float inv_sh,
                                              float *y_base);
void q4_hvx_gemv_t32_q8_k512_32rows_m_l1d_v81(const int8_t *tile_q0,
                                              const uint16_t *sr0,
                                              const uint8_t *l1d_slab,
                                              uint32_t y_stride_and_m,
                                              float inv_sh,
                                              float *y_base);

/* Lockstep 6-token (M=6) 1x-weight-read FITQ t4 GEMV (zero dummy rows 6..7!). */
void q4_hvx_fitq_t4_tile32_k6_v81(const uint32_t *tiles,
                                  const int8_t *a_s8_6,
                                  uint32_t a_stride,
                                  int32_t *acc_out_6,
                                  uint32_t n_ktiles);
#endif /* __hexagon__ */

#ifdef __cplusplus
}
#endif

#endif /* Q4_ACT_L1D_H */
