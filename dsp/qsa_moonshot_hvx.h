/* SPDX-License-Identifier: Apache-2.0 */
/* qsa_moonshot_hvx.h - Zero-Loss Bare-Metal Hexagon HVX Kernels for QSA Moonshot:
 *   - K3 (MobiInfer#522): Direct Interleaved S->P + Paired vlut16 exp2_f16_le0_x2
 *                         for Wave-11B HMX QSA FlashAttention (K_acc=256 & G=64).
 *   - K1 (llama.cpp#34650/#34660): 2-Cell Paired Native vrmpy Q8_0 QK +
 *                         32-Lane HVX Online Softmax + 2-Cell Fused 4-Q-Head
 *                         Dealt HVX_VectorPair PV (zero v_tmp bounce,
 *                         exact factored v_center for K8V4_G64, exact INT8_SYM Q8_0).
 *   - K2 (MobiInfer#540): 5->1 Register-Resident RMS_NORM + MUL + ROPE +
 *                         POST_SCALE + HADAMARD + KV_STORE Fusion (HVX rsqrt +
 *                         4-group vectorized NR reciprocal, exact BUG-6 NaN/Inf
 *                         detection & #33166 rounding, 0 libm calls, 0 spills!).
 *
 * Hexagon v79 / v81 / v85 Silicon Invariants Strictly Enforced:
 *   - ZERO banned -mhvx-ieee-fp opcodes (NG-ISA-01)
 *   - ZERO live .qf32/.qf16 across branches or loop backedges (--strict-qf32-phi / NG-ISA-02)
 *   - ZERO vror -> vadd(qf32, qf32) zero-sentinel poison (NG-ISA-11)
 *   - ZERO XQF32 untyped ops reading live .qf32/.qf16
 *   - ZERO HVX inner-loop stack spills (allocframe << 3968 B)
 *   - ZERO raw 0x5082 qf16 constant traps
 */
#ifndef QSA_MOONSHOT_HVX_H
#define QSA_MOONSHOT_HVX_H

#include "q4_dsp_internal.h"
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <float.h>

#ifdef __hexagon__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
typedef HVX_Vector __attribute__((aligned(1))) qsa_m_hvx_u_t;
#endif

#ifdef __hexagon__
/* Exact 16-entry piecewise-linear vlut16 table for nonpositive FP16 2^x (MobiInfer#522).
 * Exhaustively verified on v79 & v81: 0/32768 non-finite, max_rel_[-14,0]=0.087671%. */
static const int16_t qsa_m_exp2_f16_le0_lut16[64] __attribute__((aligned(128))) = {
    (int16_t)0x2680, 0, (int16_t)0x2113, 0, (int16_t)0x1ba4, 0, (int16_t)0x19b2, 0,
    (int16_t)0x123f, 0, (int16_t)0x0e49, 0, (int16_t)0x0bd0, 0, (int16_t)0x0456, 0,
    (int16_t)0xff58, 0, (int16_t)0xfb58, 0, (int16_t)0xf5d5, 0, (int16_t)0xef4f, 0,
    (int16_t)0xe946, 0, (int16_t)0xe1ba, 0, (int16_t)0xd92b, 0, (int16_t)0xd118, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

static const uint32_t qsa_m_bitpos32[32] __attribute__((aligned(128))) = {
    0x00000001u, 0x00000002u, 0x00000004u, 0x00000008u,
    0x00000010u, 0x00000020u, 0x00000040u, 0x00000080u,
    0x00000100u, 0x00000200u, 0x00000400u, 0x00000800u,
    0x00001000u, 0x00002000u, 0x00004000u, 0x00008000u,
    0x00010000u, 0x00020000u, 0x00040000u, 0x00080000u,
    0x00100000u, 0x00200000u, 0x00400000u, 0x00800000u,
    0x01000000u, 0x02000000u, 0x04000000u, 0x08000000u,
    0x10000000u, 0x20000000u, 0x40000000u, 0x80000000u
};

static const float qsa_m_zero_256[256] __attribute__((aligned(128))) = { 0.0f };

static inline HVX_Vector qsa_m_vadd_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

static inline HVX_Vector qsa_m_vsub_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}

static inline HVX_Vector qsa_m_vmpy_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

static inline HVX_Vector qsa_m_vfma_sf(HVX_Vector acc, HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(a, b), acc));
}

static inline uint32_t qsa_m_f32_fin_bit(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    return ((u & 0x7F800000u) != 0x7F800000u) ? 1u : 0u;
}

static inline HVX_Vector qsa_m_vsplat_f32(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    return Q6_V_vsplat_R((int32_t)u);
}

static inline float qsa_m_vextract_f32(HVX_Vector v, int byte_off) {
    uint32_t u = (uint32_t)Q6_R_vextract_VR(v, byte_off);
    float f = 0.0f;
    memcpy(&f, &u, 4u);
    return f;
}

/* NG-ISA-11 safe horizontal sum (v.sf = v.qf32 BEFORE every vror + vadd!). */
static inline HVX_Vector qsa_m_hsum_sf(HVX_Vector v) {
    v = qsa_m_vadd_sf(v, Q6_V_vror_VR(v, 64));
    v = qsa_m_vadd_sf(v, Q6_V_vror_VR(v, 32));
    v = qsa_m_vadd_sf(v, Q6_V_vror_VR(v, 16));
    v = qsa_m_vadd_sf(v, Q6_V_vror_VR(v,  8));
    v = qsa_m_vadd_sf(v, Q6_V_vror_VR(v,  4));
    return v;
}

/* 4-way interleaved NG-ISA-11 safe horizontal sum (hides 2-cycle vadd/vror latency!). */
static inline void qsa_m_hsum_4x_sf(HVX_Vector *v0, HVX_Vector *v1,
                                    HVX_Vector *v2, HVX_Vector *v3) {
    static const int rots[5] = { 64, 32, 16, 8, 4 };
    HVX_Vector a0 = *v0, a1 = *v1, a2 = *v2, a3 = *v3;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int r = rots[i];
        HVX_Vector r0 = Q6_V_vror_VR(a0, r);
        HVX_Vector r1 = Q6_V_vror_VR(a1, r);
        HVX_Vector r2 = Q6_V_vror_VR(a2, r);
        HVX_Vector r3 = Q6_V_vror_VR(a3, r);
        HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(a0, r0);
        HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(a1, r1);
        HVX_Vector q2 = Q6_Vqf32_vadd_VsfVsf(a2, r2);
        HVX_Vector q3 = Q6_Vqf32_vadd_VsfVsf(a3, r3);
        a0 = Q6_Vsf_equals_Vqf32(q0);
        a1 = Q6_Vsf_equals_Vqf32(q1);
        a2 = Q6_Vsf_equals_Vqf32(q2);
        a3 = Q6_Vsf_equals_Vqf32(q3);
    }
    *v0 = a0; *v1 = a1; *v2 = a2; *v3 = a3;
}

/* 4-way interleaved horizontal max across 4 vectors (hides vror/vcmp/vmux latency!). */
static inline void qsa_m_hmax_4x_sf(HVX_Vector *v0, HVX_Vector *v1,
                                    HVX_Vector *v2, HVX_Vector *v3) {
    static const int rots[5] = { 64, 32, 16, 8, 4 };
    HVX_Vector a0 = *v0, a1 = *v1, a2 = *v2, a3 = *v3;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int r = rots[i];
        HVX_Vector r0 = Q6_V_vror_VR(a0, r);
        HVX_Vector r1 = Q6_V_vror_VR(a1, r);
        HVX_Vector r2 = Q6_V_vror_VR(a2, r);
        HVX_Vector r3 = Q6_V_vror_VR(a3, r);
        HVX_VectorPred p0 = Q6_Q_vcmp_gt_VsfVsf(a0, r0);
        HVX_VectorPred p1 = Q6_Q_vcmp_gt_VsfVsf(a1, r1);
        HVX_VectorPred p2 = Q6_Q_vcmp_gt_VsfVsf(a2, r2);
        HVX_VectorPred p3 = Q6_Q_vcmp_gt_VsfVsf(a3, r3);
        a0 = Q6_V_vmux_QVV(p0, a0, r0);
        a1 = Q6_V_vmux_QVV(p1, a1, r1);
        a2 = Q6_V_vmux_QVV(p2, a2, r2);
        a3 = Q6_V_vmux_QVV(p3, a3, r3);
    }
    *v0 = a0; *v1 = a1; *v2 = a2; *v3 = a3;
}

/* 4-way interleaved horizontal unsigned max (exact for non-negative FP32 |x|!). */
static inline void qsa_m_hmax_4x_u32(HVX_Vector *v0, HVX_Vector *v1,
                                     HVX_Vector *v2, HVX_Vector *v3) {
    static const int rots[5] = { 64, 32, 16, 8, 4 };
    HVX_Vector a0 = *v0, a1 = *v1, a2 = *v2, a3 = *v3;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int r = rots[i];
        a0 = Q6_Vw_vmax_VwVw(a0, Q6_V_vror_VR(a0, r));
        a1 = Q6_Vw_vmax_VwVw(a1, Q6_V_vror_VR(a1, r));
        a2 = Q6_Vw_vmax_VwVw(a2, Q6_V_vror_VR(a2, r));
        a3 = Q6_Vw_vmax_VwVw(a3, Q6_V_vror_VR(a3, r));
    }
    *v0 = a0; *v1 = a1; *v2 = a2; *v3 = a3;
}

/* Branchless HVX 24-bit IEEE reciprocal (1/x for finite normal x > 0, 0 otherwise; 3 NR steps). */
static inline HVX_Vector qsa_m_vrcp_pos_sf(HVX_Vector x_sf) {
    const HVX_Vector v_min_norm = Q6_V_vsplat_R(0x00800000); /* 2^-126 */
    const HVX_Vector v_inf32    = Q6_V_vsplat_R(0x7F800000); /* +Inf   */
    const HVX_Vector v_one      = Q6_V_vsplat_R(0x3F800000);
    const HVX_Vector v_two      = Q6_V_vsplat_R(0x40000000);
    const HVX_Vector v_magic    = Q6_V_vsplat_R(0x7EF311C3);
    const HVX_Vector v_zero     = Q6_V_vzero();

    HVX_VectorPred q_ok = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(x_sf, v_min_norm),
                                      Q6_Q_vcmp_gt_VwVw(v_inf32, x_sf));
    HVX_Vector xs = Q6_V_vmux_QVV(q_ok, x_sf, v_one);
    HVX_Vector y  = Q6_Vw_vsub_VwVw(v_magic, xs);
    #pragma unroll
    for (int it = 0; it < 3; it++) {
        HVX_Vector xy = qsa_m_vmpy_sf(xs, y);
        y = qsa_m_vmpy_sf(y, qsa_m_vsub_sf(v_two, xy));
    }
    return Q6_V_vmux_QVV(q_ok, y, v_zero);
}

/* Branchless HVX 24-bit IEEE rsqrt (1/sqrt(x) for finite normal x > 0, 0 otherwise; 3 NR steps). */
static inline HVX_Vector qsa_m_vrsqrt_pos_sf(HVX_Vector x_sf) {
    const HVX_Vector v_min_norm = Q6_V_vsplat_R(0x00800000); /* 2^-126 */
    const HVX_Vector v_inf32    = Q6_V_vsplat_R(0x7F800000); /* +Inf   */
    const HVX_Vector v_one      = Q6_V_vsplat_R(0x3F800000);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_half     = Q6_V_vsplat_R(0x3F000000); /* 0.5f */
    const HVX_Vector v_1p5      = Q6_V_vsplat_R(0x3FC00000); /* 1.5f */
    const HVX_Vector v_magic    = Q6_V_vsplat_R(0x5F3759DF);

    HVX_VectorPred q_ok = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(x_sf, v_min_norm),
                                      Q6_Q_vcmp_gt_VwVw(v_inf32, x_sf));
    HVX_Vector xs = Q6_V_vmux_QVV(q_ok, x_sf, v_one);
    HVX_Vector xh = qsa_m_vmpy_sf(xs, v_half);
    HVX_Vector y  = Q6_Vw_vsub_VwVw(v_magic, Q6_Vw_vasr_VwR(xs, 1));
    #pragma unroll
    for (int it = 0; it < 3; it++) {
        HVX_Vector y2 = qsa_m_vmpy_sf(y, y);
        HVX_Vector t  = qsa_m_vsub_sf(v_1p5, qsa_m_vmpy_sf(xh, y2));
        y = qsa_m_vmpy_sf(y, t);
    }
    return Q6_V_vmux_QVV(q_ok, y, v_zero);
}

static inline void qsa_m_exp2_f16_le0_x2(HVX_Vector x0, HVX_Vector x1,
                                         HVX_Vector v_lut,
                                         HVX_Vector *p0_out, HVX_Vector *p1_out) {
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_absm    = Q6_V_vsplat_R((int32_t)0x7FFF7FFFu);
    const HVX_Vector v_hinf    = Q6_V_vsplat_R((int32_t)0x7C007C00u);
    const HVX_Vector v_sign    = Q6_V_vsplat_R((int32_t)0x80008000u);
    const HVX_Vector v_clamp   = Q6_V_vsplat_R((int32_t)0xcb80cb80u); /* -15.0h -> exact 0.0h */
    const HVX_Vector v_e10     = Q6_V_vsplat_R((int32_t)0x28002800u); /* *1024 exact exp add */
    const HVX_Vector v_one     = Q6_V_vsplat_R((int32_t)0x3c003c00u); /* 1.0h */
    const HVX_Vector v_m7f     = Q6_V_vsplat_R((int32_t)0x007f007fu);
    const HVX_Vector v_m3f     = Q6_V_vsplat_R((int32_t)0x003f003fu);
    const HVX_Vector v_minnorm = Q6_V_vsplat_R((int32_t)0x03ff03ffu); /* FTZ: <= 0x03FF -> 0.0h */

    /* Pure bit-wise NaN & sign handling (100% immune to Hexagon v79 vmin.hf +NaN quirk!) */
    HVX_VectorPred q_nan0 = Q6_Q_vcmp_gt_VuhVuh(Q6_V_vand_VV(x0, v_absm), v_hinf);
    HVX_VectorPred q_nan1 = Q6_Q_vcmp_gt_VuhVuh(Q6_V_vand_VV(x1, v_absm), v_hinf);
    HVX_Vector u0 = Q6_Vuh_vmin_VuhVuh(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(v_zero, x0), x0, v_sign), v_clamp);
    HVX_Vector u1 = Q6_Vuh_vmin_VuhVuh(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(v_zero, x1), x1, v_sign), v_clamp);

    HVX_Vector q0 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(u0, v_e10));
    HVX_Vector q1 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(u1, v_e10));

    HVX_Vector idx01 = Q6_Vb_vshuffe_VbVb(Q6_Vh_vasr_VhR(q1, 6), Q6_Vh_vasr_VhR(q0, 6));
    HVX_VectorPair wl = Q6_Wh_vlut16_VbVhR_nomatch(idx01, v_lut, 0);
    HVX_Vector l0 = Q6_V_lo_W(wl);
    HVX_Vector l1 = Q6_V_hi_W(wl);

    HVX_Vector r0 = Q6_V_vand_VV(q0, v_m3f);
    HVX_Vector r1 = Q6_V_vand_VV(q1, v_m3f);
    HVX_Vector c0 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(l0, v_m7f), Q6_Vh_vmpy_VhVh_s1_rnd_sat(l0, r0));
    HVX_Vector c1 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(l1, v_m7f), Q6_Vh_vmpy_VhVh_s1_rnd_sat(l1, r1));

    HVX_Vector p0 = Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(q0, v_one), c0);
    HVX_Vector p1 = Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(q1, v_one), c1);

    /* Flush FP16 subnormals (<= 0x03FF) & zero ALL +/-NaN lanes on v79/v81/v85! */
    HVX_VectorPred q_ok0 = Q6_Q_and_QQn(Q6_Q_vcmp_gt_VhVh(p0, v_minnorm), q_nan0);
    HVX_VectorPred q_ok1 = Q6_Q_and_QQn(Q6_Q_vcmp_gt_VhVh(p1, v_minnorm), q_nan1);
    *p0_out = Q6_V_vmux_QVV(q_ok0, p0, v_zero);
    *p1_out = Q6_V_vmux_QVV(q_ok1, p1, v_zero);
}

/* Branchless inline 32-lane FP32 exp(x) for x <= 0 (Cody-Waite deg-5; 0 calls, 0 branches). */
static inline HVX_Vector qsa_m_vexp_neg_sf_inline(HVX_Vector x_in) {
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_absm  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf32 = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_lo    = Q6_V_vsplat_R((int32_t)0xC2AEAC4Au); /* -87.3365f */
    const HVX_Vector v_l2e   = Q6_V_vsplat_R((int32_t)0x3FB8AA3Bu); /* log2(e) */
    const HVX_Vector v_mag   = Q6_V_vsplat_R((int32_t)0x4B400000u); /* 1.5*2^23 */
    const HVX_Vector v_ln2h  = Q6_V_vsplat_R((int32_t)0xBF317200u); /* -ln2_hi */
    const HVX_Vector v_ln2l  = Q6_V_vsplat_R((int32_t)0xB5BFBE8Eu); /* -ln2_lo */
    const HVX_Vector v_c5    = Q6_V_vsplat_R((int32_t)0x3C088889u); /* 1/120 */
    const HVX_Vector v_c4    = Q6_V_vsplat_R((int32_t)0x3D2AAAABu); /* 1/24 */
    const HVX_Vector v_c3    = Q6_V_vsplat_R((int32_t)0x3E2AAAABu); /* 1/6 */
    const HVX_Vector v_c2    = Q6_V_vsplat_R((int32_t)0x3F000000u); /* 1/2 */
    const HVX_Vector v_one   = Q6_V_vsplat_R((int32_t)0x3F800000u); /* 1.0f */
    const HVX_Vector v_127   = Q6_V_vsplat_R(127);

    HVX_VectorPred q_ok = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(x_in, v_lo),
                                      Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(x_in, v_absm)));
    HVX_Vector x  = Q6_V_vmux_QVV(q_ok, x_in, v_zero);
    HVX_Vector z  = qsa_m_vmpy_sf(x, v_l2e);
    HVX_Vector zm = qsa_m_vadd_sf(z, v_mag);
    HVX_Vector ni = Q6_Vw_vsub_VwVw(zm, v_mag);
    HVX_Vector nf = qsa_m_vsub_sf(zm, v_mag);
    HVX_Vector p2 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni, v_127), 23);
    HVX_Vector r  = qsa_m_vadd_sf(qsa_m_vfma_sf(x, nf, v_ln2h), qsa_m_vmpy_sf(nf, v_ln2l));
    HVX_Vector p  = qsa_m_vfma_sf(v_c4, v_c5, r);
    p = qsa_m_vfma_sf(v_c3, p, r);
    p = qsa_m_vfma_sf(v_c2, p, r);
    p = qsa_m_vfma_sf(v_one, p, r);
    p = qsa_m_vfma_sf(v_one, p, r);
    p = qsa_m_vmpy_sf(p, p2);
    return Q6_V_vmux_QVV(q_ok, p, v_zero);
}

/* =========================================================================
 * K3: 4-Row Interleaved Direct S->P + Paired vlut16 exp2_f16_le0_x2!
 *   - 100% branchless inner quad (ZERO calls, ZERO spills, ZERO #34016 risks!)
 *   - Direct Q6_Vhf_vcvt_VsfVsf(even, odd) -> HMX croton layout (ZERO vdeal/vshuff!)
 *   - Interleaved 4-row max, 4-row sub*log2e, 2x paired vlut16, 4-row hsum!
 * ========================================================================= */

static inline void qsa_m_sm4_finish_4rows_vlut16(
    HVX_Vector s0_L, HVX_Vector s0_R, HVX_Vector s1_L, HVX_Vector s1_R,
    HVX_Vector s2_L, HVX_Vector s2_R, HVX_Vector s3_L, HVX_Vector s3_R,
    HVX_Vector v_lut, uint8_t *p_dst_lo, uint8_t *p_dst_hi,
    float *m_out4, float *l_out4) {
    const HVX_Vector v_l2e    = Q6_V_vsplat_R((int32_t)0x3FB8AA3Bu); /* log2(e) */
    const HVX_Vector v_one_hf = Q6_V_vsplat_R((int32_t)0x3C003C00u); /* 1.0h */
    const HVX_Vector v_neg29  = Q6_V_vsplat_R((int32_t)0xEFA18F08u); /* -1.0e29f */
    const HVX_Vector v_absm   = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf32  = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_zero   = Q6_V_vzero();

    /* 4-way interleaved row max */
    HVX_Vector m0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s0_L, s0_R), s0_L, s0_R);
    HVX_Vector m1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s1_L, s1_R), s1_L, s1_R);
    HVX_Vector m2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s2_L, s2_R), s2_L, s2_R);
    HVX_Vector m3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s3_L, s3_R), s3_L, s3_R);
    qsa_m_hmax_4x_sf(&m0, &m1, &m2, &m3);
    m_out4[0] = qsa_m_vextract_f32(m0, 0);
    m_out4[1] = qsa_m_vextract_f32(m1, 0);
    m_out4[2] = qsa_m_vextract_f32(m2, 0);
    m_out4[3] = qsa_m_vextract_f32(m3, 0);

    /* Guard empty (-1e30f) & non-finite (NaN/Inf) rows identically across v79/v81/v85:
     * never feed qNaN into .qf32 (which lacks IEEE NaN semantics); use 0.0f so -1e30f -> 0.0h! */
    HVX_Vector m0_e = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m0, v_neg29), Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(m0, v_absm))), m0, v_zero);
    HVX_Vector m1_e = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m1, v_neg29), Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(m1, v_absm))), m1, v_zero);
    HVX_Vector m2_e = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m2, v_neg29), Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(m2, v_absm))), m2, v_zero);
    HVX_Vector m3_e = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m3, v_neg29), Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(m3, v_absm))), m3, v_zero);

    /* Pair (0, 1): (s - m)*log2(e) -> direct HMX-interleaved FP16 -> paired vlut16 -> VTCM store! */
    HVX_Vector d0_L = qsa_m_vmpy_sf(qsa_m_vsub_sf(s0_L, m0_e), v_l2e);
    HVX_Vector d1_L = qsa_m_vmpy_sf(qsa_m_vsub_sf(s1_L, m1_e), v_l2e);
    HVX_Vector d0_R = qsa_m_vmpy_sf(qsa_m_vsub_sf(s0_R, m0_e), v_l2e);
    HVX_Vector d1_R = qsa_m_vmpy_sf(qsa_m_vsub_sf(s1_R, m1_e), v_l2e);
    HVX_Vector x01_L = Q6_Vhf_vcvt_VsfVsf(d0_L, d1_L);
    HVX_Vector x01_R = Q6_Vhf_vcvt_VsfVsf(d0_R, d1_R);
    HVX_Vector p01_L, p01_R;
    qsa_m_exp2_f16_le0_x2(x01_L, x01_R, v_lut, &p01_L, &p01_R);
    *((HVX_Vector *)(p_dst_lo + 0u)) = p01_L;
    *((HVX_Vector *)(p_dst_hi + 0u)) = p01_R;

    /* Pair (2, 3): (s - m)*log2(e) -> direct HMX-interleaved FP16 -> paired vlut16 -> VTCM store! */
    HVX_Vector d2_L = qsa_m_vmpy_sf(qsa_m_vsub_sf(s2_L, m2_e), v_l2e);
    HVX_Vector d3_L = qsa_m_vmpy_sf(qsa_m_vsub_sf(s3_L, m3_e), v_l2e);
    HVX_Vector d2_R = qsa_m_vmpy_sf(qsa_m_vsub_sf(s2_R, m2_e), v_l2e);
    HVX_Vector d3_R = qsa_m_vmpy_sf(qsa_m_vsub_sf(s3_R, m3_e), v_l2e);
    HVX_Vector x23_L = Q6_Vhf_vcvt_VsfVsf(d2_L, d3_L);
    HVX_Vector x23_R = Q6_Vhf_vcvt_VsfVsf(d2_R, d3_R);
    HVX_Vector p23_L, p23_R;
    qsa_m_exp2_f16_le0_x2(x23_L, x23_R, v_lut, &p23_L, &p23_R);
    *((HVX_Vector *)(p_dst_lo + 128u)) = p23_L;
    *((HVX_Vector *)(p_dst_hi + 128u)) = p23_R;

    /* Single widening dual-row sum for BOTH pairs -> 4-way interleaved hsum (NG-ISA-11 safe!) */
    HVX_VectorPair w01 = Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(p01_L, p01_R), v_one_hf);
    HVX_VectorPair w23 = Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(p23_L, p23_R), v_one_hf);
    HVX_Vector l0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w01));
    HVX_Vector l1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w01));
    HVX_Vector l2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w23));
    HVX_Vector l3 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w23));
    qsa_m_hsum_4x_sf(&l0, &l1, &l2, &l3);
    l_out4[0] = qsa_m_vextract_f32(l0, 0);
    l_out4[1] = qsa_m_vextract_f32(l1, 0);
    l_out4[2] = qsa_m_vextract_f32(l2, 0);
    l_out4[3] = qsa_m_vextract_f32(l3, 0);
}

/* 100% branchless, 0-call, 0-spill 32-row FP32 online softmax update leaf! */
static __attribute__((noinline)) void qsa_m_sm4_online_update_32_leaf(
    float *m_state, float *l_state, float *alpha_mtile, float *beta_ltile) {
    const HVX_Vector v_neg29 = Q6_V_vsplat_R((int32_t)0xEFA18F08u); /* -1.0e29f */
    const HVX_Vector v_absm  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf32 = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_one   = Q6_V_vsplat_R((int32_t)0x3F800000u); /*  1.0f    */
    const HVX_Vector v_zero  = Q6_V_vzero();

    HVX_Vector m_tile = *((const qsa_m_hvx_u_t *)alpha_mtile);
    HVX_Vector l_tile = *((const qsa_m_hvx_u_t *)beta_ltile);
    HVX_Vector m_old  = *((const qsa_m_hvx_u_t *)m_state);
    HVX_Vector l_old  = *((const qsa_m_hvx_u_t *)l_state);

    /* Explicit bit-wise finiteness mask on m_tile & m_old (immune to Hexagon v79 vcmp.gt NaN quirk!) */
    HVX_VectorPred q_mfin = Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(m_tile, v_absm));
    HVX_VectorPred q_ofin = Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(m_old,  v_absm));
    HVX_VectorPred q_tok  = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m_tile, v_neg29), q_mfin);
    HVX_VectorPred q_ook  = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m_old,  v_neg29), q_ofin);
    HVX_VectorPred q_gt   = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m_tile, m_old), q_mfin);

    HVX_Vector m_new = Q6_V_vmux_QVV(q_gt, m_tile, m_old);
    HVX_Vector m_oth = Q6_V_vmux_QVV(q_gt, m_old,  m_tile);
    HVX_Vector e_df  = qsa_m_vexp_neg_sf_inline(qsa_m_vsub_sf(m_oth, m_new));

    HVX_Vector a_gt  = Q6_V_vmux_QVV(q_ook, e_df, v_zero);
    HVX_Vector a_v   = Q6_V_vmux_QVV(q_gt,  a_gt, v_one);
    HVX_Vector b_v   = Q6_V_vmux_QVV(q_gt,  v_one, e_df);

    m_new = Q6_V_vmux_QVV(q_tok, m_new, m_old);
    a_v   = Q6_V_vmux_QVV(q_tok, a_v,   v_one);
    b_v   = Q6_V_vmux_QVV(q_tok, b_v,   v_zero);

    HVX_Vector l_new = qsa_m_vadd_sf(qsa_m_vmpy_sf(l_old, a_v), qsa_m_vmpy_sf(l_tile, b_v));
    l_new = Q6_V_vmux_QVV(q_tok, l_new, l_old);

    *((qsa_m_hvx_u_t *)m_state)     = m_new;
    *((qsa_m_hvx_u_t *)l_state)     = l_new;
    *((qsa_m_hvx_u_t *)alpha_mtile) = a_v;
    *((qsa_m_hvx_u_t *)beta_ltile)  = b_v;
}

/* 100% branchless, 0-call, 0-spill K_acc=256 quad leaf (direct interleaved vlut16)! */
static __attribute__((noinline)) void qsa_m_sm4_vlut16_k256_quad(
    const uint8_t *s_out_q, const float *sc_w, const float *sx_q_r0,
    uint32_t mask_lo, uint32_t mask_hi,
    uint8_t *p_dst_lo, uint8_t *p_dst_hi,
    float *m_out4, float *l_out4) {
    const HVX_Vector v_lut   = *((const HVX_Vector *)qsa_m_exp2_f16_le0_lut16);
    const HVX_Vector v_32768 = Q6_V_vsplat_R(32768);
    const HVX_Vector v_bitp  = *((const HVX_Vector *)qsa_m_bitpos32);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_ninf  = Q6_V_vsplat_R((int32_t)0xF149F2CAu);

    HVX_Vector vx0 = qsa_m_vsplat_f32(sx_q_r0[0]);
    HVX_Vector vx1 = qsa_m_vsplat_f32(sx_q_r0[1]);
    HVX_Vector vx2 = qsa_m_vsplat_f32(sx_q_r0[2]);
    HVX_Vector vx3 = qsa_m_vsplat_f32(sx_q_r0[3]);

    /* Hoist L & R vshuff+vdeal before any .qf32 ops (0 XQF32 hazards on v79/v81/v85!) */
    HVX_VectorPair shL  = Q6_W_vshuff_VVR(*((const HVX_Vector *)(s_out_q +    0u)),
                                          *((const HVX_Vector *)(s_out_q + 2048u)), -1);
    HVX_VectorPair dlL  = Q6_W_vdeal_VVR(Q6_V_hi_W(shL), Q6_V_lo_W(shL), -2);
    HVX_VectorPair shR  = Q6_W_vshuff_VVR(*((const HVX_Vector *)(s_out_q + 4096u)),
                                          *((const HVX_Vector *)(s_out_q + 6144u)), -1);
    HVX_VectorPair dlR  = Q6_W_vdeal_VVR(Q6_V_hi_W(shR), Q6_V_lo_W(shR), -2);

    /* L half (cols 0..31) — branchless mask! */
    HVX_VectorPair p02 = Q6_Wuw_vzxt_Vuh(Q6_V_lo_W(dlL));
    HVX_VectorPair p13 = Q6_Wuw_vzxt_Vuh(Q6_V_hi_W(dlL));
    HVX_Vector v_scL   = *((const HVX_Vector *)(sc_w + 0u));
    HVX_VectorPred qmL = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vsplat_R((int32_t)mask_lo), v_bitp), v_zero);

    HVX_Vector s0_L = Q6_V_vmux_QVV(qmL, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p02), v_32768)), qsa_m_vmpy_sf(v_scL, vx0)));
    HVX_Vector s2_L = Q6_V_vmux_QVV(qmL, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p02), v_32768)), qsa_m_vmpy_sf(v_scL, vx2)));
    HVX_Vector s1_L = Q6_V_vmux_QVV(qmL, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p13), v_32768)), qsa_m_vmpy_sf(v_scL, vx1)));
    HVX_Vector s3_L = Q6_V_vmux_QVV(qmL, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p13), v_32768)), qsa_m_vmpy_sf(v_scL, vx3)));

    /* R half (cols 32..63) — branchless mask! */
    p02  = Q6_Wuw_vzxt_Vuh(Q6_V_lo_W(dlR));
    p13  = Q6_Wuw_vzxt_Vuh(Q6_V_hi_W(dlR));
    HVX_Vector v_scR   = *((const HVX_Vector *)(sc_w + 32u));
    HVX_VectorPred qmR = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vsplat_R((int32_t)mask_hi), v_bitp), v_zero);

    HVX_Vector s0_R = Q6_V_vmux_QVV(qmR, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p02), v_32768)), qsa_m_vmpy_sf(v_scR, vx0)));
    HVX_Vector s2_R = Q6_V_vmux_QVV(qmR, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p02), v_32768)), qsa_m_vmpy_sf(v_scR, vx2)));
    HVX_Vector s1_R = Q6_V_vmux_QVV(qmR, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p13), v_32768)), qsa_m_vmpy_sf(v_scR, vx1)));
    HVX_Vector s3_R = Q6_V_vmux_QVV(qmR, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p13), v_32768)), qsa_m_vmpy_sf(v_scR, vx3)));

    qsa_m_sm4_finish_4rows_vlut16(s0_L, s0_R, s1_L, s1_R, s2_L, s2_R, s3_L, s3_R,
                                  v_lut, p_dst_lo, p_dst_hi, m_out4, l_out4);
}

/* 100% branchless, 0-spill G=64 half-accum leaf (all vshuff+vdeal hoisted BEFORE .qf32 -> 0 XQF32 on v79/v81/v85!) */
static __attribute__((noinline)) void qsa_m_sm4_g64_accum_half_leaf(
    const uint8_t *s_half, const float *sc_half, const float *sx_q_r0_4,
    uint32_t mask32, float *out_4x32) {
    const HVX_Vector v_32768 = Q6_V_vsplat_R(32768);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_ninf  = Q6_V_vsplat_R((int32_t)0xF149F2CAu);
    const HVX_Vector v_bitp  = *((const HVX_Vector *)qsa_m_bitpos32);
    HVX_Vector dl_lo[4], dl_hi[4];
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; g++) {
        const uint8_t *sg = s_half + (size_t)g * 8192u;
        HVX_VectorPair sh = Q6_W_vshuff_VVR(*((const HVX_Vector *)(sg + 0u)),
                                            *((const HVX_Vector *)(sg + 2048u)), -1);
        HVX_VectorPair dl = Q6_W_vdeal_VVR(Q6_V_hi_W(sh), Q6_V_lo_W(sh), -2);
        dl_lo[g] = Q6_V_lo_W(dl);
        dl_hi[g] = Q6_V_hi_W(dl);
    }
    HVX_Vector s0 = v_zero, s1 = v_zero, s2 = v_zero, s3 = v_zero;
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; g++) {
        HVX_VectorPair p02 = Q6_Wuw_vzxt_Vuh(dl_lo[g]);
        HVX_VectorPair p13 = Q6_Wuw_vzxt_Vuh(dl_hi[g]);
        HVX_Vector v_sc    = *((const HVX_Vector *)(sc_half + (size_t)g * 64u));
        s0 = qsa_m_vfma_sf(s0, Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p02), v_32768)), qsa_m_vmpy_sf(v_sc, qsa_m_vsplat_f32(sx_q_r0_4[0u  + g])));
        s2 = qsa_m_vfma_sf(s2, Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p02), v_32768)), qsa_m_vmpy_sf(v_sc, qsa_m_vsplat_f32(sx_q_r0_4[8u  + g])));
        s1 = qsa_m_vfma_sf(s1, Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p13), v_32768)), qsa_m_vmpy_sf(v_sc, qsa_m_vsplat_f32(sx_q_r0_4[4u  + g])));
        s3 = qsa_m_vfma_sf(s3, Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p13), v_32768)), qsa_m_vmpy_sf(v_sc, qsa_m_vsplat_f32(sx_q_r0_4[12u + g])));
    }
    HVX_VectorPred qm = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vsplat_R((int32_t)mask32), v_bitp), v_zero);
    HVX_Vector *dst = (HVX_Vector *)out_4x32;
    dst[0] = Q6_V_vmux_QVV(qm, v_ninf, s0);
    dst[1] = Q6_V_vmux_QVV(qm, v_ninf, s1);
    dst[2] = Q6_V_vmux_QVV(qm, v_ninf, s2);
    dst[3] = Q6_V_vmux_QVV(qm, v_ninf, s3);
}

/* 100% branchless, 0-spill G=64 finish leaf (reads L[4] & R[4] from L1D -> vlut16 -> VTCM!) */
static __attribute__((noinline)) void qsa_m_sm4_finish_4rows_from_buf_leaf(
    const float *s_lr_8x32, uint8_t *p_dst_lo, uint8_t *p_dst_hi,
    float *m_out4, float *l_out4) {
    const HVX_Vector *sv  = (const HVX_Vector *)s_lr_8x32;
    const HVX_Vector v_lut = *((const HVX_Vector *)qsa_m_exp2_f16_le0_lut16);
    qsa_m_sm4_finish_4rows_vlut16(sv[0], sv[4], sv[1], sv[5], sv[2], sv[6], sv[3], sv[7],
                                  v_lut, p_dst_lo, p_dst_hi, m_out4, l_out4);
}

/* 0-spill G=64 quad wrapper (0 v79/v81/v85 hazards!) */
static __attribute__((noinline)) void qsa_m_sm4_vlut16_g64_quad(
    const uint8_t *s_out_q, const float *sc_w0, const float *sx_q_r0_4,
    uint32_t mask_lo, uint32_t mask_hi,
    uint8_t *p_dst_lo, uint8_t *p_dst_hi,
    float *m_out4, float *l_out4) {
    float s_lr[256] __attribute__((aligned(128)));
    qsa_m_sm4_g64_accum_half_leaf(s_out_q +    0u, sc_w0 +  0u, sx_q_r0_4, mask_lo, s_lr +   0u);
    qsa_m_sm4_g64_accum_half_leaf(s_out_q + 4096u, sc_w0 + 32u, sx_q_r0_4, mask_hi, s_lr + 128u);
    qsa_m_sm4_finish_4rows_from_buf_leaf(s_lr, p_dst_lo, p_dst_hi, m_out4, l_out4);
}

/* Outer-wrapper NaN/Inf column pre-check (runs ONCE per tile, 0 hot-path cycles inside quad leaves!) */
static __attribute__((noinline)) int qsa_m_hvx_has_nonfinite_64(const float *x_64) {
    const HVX_Vector v_exp_m = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_zero  = Q6_V_vzero();
    HVX_Vector v0 = *((const qsa_m_hvx_u_t *)(x_64 +  0u));
    HVX_Vector v1 = *((const qsa_m_hvx_u_t *)(x_64 + 32u));
    HVX_Vector b0 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v0, v_exp_m), v_exp_m), v_exp_m, v_zero);
    HVX_Vector b1 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v1, v_exp_m), v_exp_m), v_exp_m, v_zero);
    HVX_Vector vb = Q6_V_vor_VV(b0, b1);
    vb = Q6_V_vor_VV(vb, Q6_V_vror_VR(vb, 64));
    vb = Q6_V_vor_VV(vb, Q6_V_vror_VR(vb, 32));
    vb = Q6_V_vor_VV(vb, Q6_V_vror_VR(vb, 16));
    vb = Q6_V_vor_VV(vb, Q6_V_vror_VR(vb,  8));
    vb = Q6_V_vor_VV(vb, Q6_V_vror_VR(vb,  4));
    return (Q6_R_vextract_VR(vb, 0) != 0) ? 1 : 0;
}

/* Aligned 128B HVX VTCM row-lane zeroing for rare non-finite sx_q rows (0 scalar VTCM writes!) */
static inline void qsa_m_sm4_zero_bad_rows_vtcm(uint8_t *p_dst_lo, uint8_t *p_dst_hi,
                                                uint32_t sx_ok_bits, float *alpha_4, float *beta_4) {
    const HVX_Vector v_keep_hi = Q6_V_vsplat_R((int32_t)0xFFFF0000u); /* zeroes even row (r&1==0) */
    const HVX_Vector v_keep_lo = Q6_V_vsplat_R((int32_t)0x0000FFFFu); /* zeroes odd  row (r&1==1) */
    for (uint32_t r = 0u; r < 4u; r++) {
        if ((sx_ok_bits & (1u << r)) == 0u) {
            const size_t voff = (size_t)(r >> 1) * 128u;
            const HVX_Vector vmask = (r & 1u) ? v_keep_lo : v_keep_hi;
            *((HVX_Vector *)(p_dst_lo + voff)) = Q6_V_vand_VV(*((const HVX_Vector *)(p_dst_lo + voff)), vmask);
            *((HVX_Vector *)(p_dst_hi + voff)) = Q6_V_vand_VV(*((const HVX_Vector *)(p_dst_hi + voff)), vmask);
            alpha_4[r] = -1.0e30f;
            beta_4[r]  = 0.0f;
        }
    }
}

static __attribute__((noinline, unused)) void qsa_hvx_sm4_packp_vlut16_k256(const q4_qsa_sm4_arg_t *arg) {
    if (!arg || arg->n_quads == 0u) return;
    const HVX_Vector v_zero = Q6_V_vzero();
    const uint8_t  *s_base  = (const uint8_t *)arg->s_out;
    uint8_t        *p_base  = (uint8_t *)arg->p_crot;

    float sc_safe[64] __attribute__((aligned(128)));
    const float *sc_use = arg->sc_w0;
    uint64_t sc_valid64 = ~0ULL;
    if (__builtin_expect(qsa_m_hvx_has_nonfinite_64(arg->sc_w0), 0)) {
        for (uint32_t c = 0u; c < 64u; c++) {
            if (qsa_m_f32_fin_bit(arg->sc_w0[c])) {
                sc_safe[c] = arg->sc_w0[c];
            } else {
                sc_safe[c] = 0.0f;
                sc_valid64 &= ~(1ULL << c);
            }
        }
        sc_use = sc_safe;
    }

    const int sx_any_nf = (arg->qv >= 64u) ? qsa_m_hvx_has_nonfinite_64(arg->sx_q) : 1;

    for (uint32_t q = 0u; q < arg->n_quads; q++) {
        const uint32_t r0 = q * 4u;
        uint8_t *p_dst_lo = p_base + (size_t)(q >> 3) * 4096u + (size_t)(q & 7u) * 256u;
        uint8_t *p_dst_hi = p_dst_lo + 2048u;
        const uint64_t m64 = arg->q_mask64[q >> 1] & sc_valid64;
        if (r0 >= arg->qv || m64 == 0ULL) {
            *((HVX_Vector *)(p_dst_lo + 0u))   = v_zero;
            *((HVX_Vector *)(p_dst_hi + 0u))   = v_zero;
            *((HVX_Vector *)(p_dst_lo + 128u)) = v_zero;
            *((HVX_Vector *)(p_dst_hi + 128u)) = v_zero;
            arg->alpha[r0 + 0u] = -1.0e30f; arg->alpha[r0 + 1u] = -1.0e30f;
            arg->alpha[r0 + 2u] = -1.0e30f; arg->alpha[r0 + 3u] = -1.0e30f;
            arg->beta[r0 + 0u]  = 0.0f;     arg->beta[r0 + 1u]  = 0.0f;
            arg->beta[r0 + 2u]  = 0.0f;     arg->beta[r0 + 3u]  = 0.0f;
            continue;
        }
        const float *sx4 = arg->sx_q + r0;
        uint32_t sx_ok = 0xFu;
        if (__builtin_expect(sx_any_nf != 0, 0)) {
            sx_ok = 0u;
            for (uint32_t r = 0u; r < 4u; r++) {
                if (r0 + r < arg->qv && qsa_m_f32_fin_bit(sx4[r])) sx_ok |= (1u << r);
            }
        }
        if (__builtin_expect(sx_ok == 0xFu, 1)) {
            qsa_m_sm4_vlut16_k256_quad(
                s_base + (size_t)q * 128u, sc_use, sx4,
                (uint32_t)(m64 & 0xFFFFFFFFULL), (uint32_t)(m64 >> 32),
                p_dst_lo, p_dst_hi, arg->alpha + r0, arg->beta + r0);
        } else {
            float sx_safe[4] = {
                (sx_ok & 1u) ? sx4[0] : 0.0f, (sx_ok & 2u) ? sx4[1] : 0.0f,
                (sx_ok & 4u) ? sx4[2] : 0.0f, (sx_ok & 8u) ? sx4[3] : 0.0f
            };
            qsa_m_sm4_vlut16_k256_quad(
                s_base + (size_t)q * 128u, sc_use, sx_safe,
                (uint32_t)(m64 & 0xFFFFFFFFULL), (uint32_t)(m64 >> 32),
                p_dst_lo, p_dst_hi, arg->alpha + r0, arg->beta + r0);
            qsa_m_sm4_zero_bad_rows_vtcm(p_dst_lo, p_dst_hi, sx_ok, arg->alpha + r0, arg->beta + r0);
        }
    }
    const uint32_t n_vecs = (arg->n_quads + 7u) >> 3;
    for (uint32_t vi = 0u; vi < n_vecs; vi++) {
        const size_t off = (size_t)vi * 32u;
        qsa_m_sm4_online_update_32_leaf(arg->m_state + off, arg->l_state + off,
                                        arg->alpha + off, arg->beta + off);
    }
}

static __attribute__((noinline, unused)) void qsa_hvx_sm4_packp_vlut16_g64(const q4_qsa_sm4_arg_t *arg) {
    if (!arg || arg->n_quads == 0u) return;
    const HVX_Vector v_zero = Q6_V_vzero();
    const uint8_t  *s_base  = (const uint8_t *)arg->s_out;
    uint8_t        *p_base  = (uint8_t *)arg->p_crot;

    float sc_safe[256] __attribute__((aligned(128)));
    const float *sc_use = arg->sc_w0;
    uint64_t sc_valid64 = ~0ULL;
    if (__builtin_expect(qsa_m_hvx_has_nonfinite_64(arg->sc_w0 +   0u) ||
                         qsa_m_hvx_has_nonfinite_64(arg->sc_w0 +  64u) ||
                         qsa_m_hvx_has_nonfinite_64(arg->sc_w0 + 128u) ||
                         qsa_m_hvx_has_nonfinite_64(arg->sc_w0 + 192u), 0)) {
        for (uint32_t g = 0u; g < 4u; g++) {
            for (uint32_t c = 0u; c < 64u; c++) {
                float v = arg->sc_w0[g * 64u + c];
                if (qsa_m_f32_fin_bit(v)) {
                    sc_safe[g * 64u + c] = v;
                } else {
                    sc_safe[g * 64u + c] = 0.0f;
                    sc_valid64 &= ~(1ULL << c);
                }
            }
        }
        sc_use = sc_safe;
    }

    const int sx_any_nf = (arg->qv >= 64u)
                        ? (qsa_m_hvx_has_nonfinite_64(arg->sx_q +   0u) ||
                           qsa_m_hvx_has_nonfinite_64(arg->sx_q +  64u) ||
                           qsa_m_hvx_has_nonfinite_64(arg->sx_q + 128u) ||
                           qsa_m_hvx_has_nonfinite_64(arg->sx_q + 192u))
                        : 1;

    for (uint32_t q = 0u; q < arg->n_quads; q++) {
        const uint32_t r0 = q * 4u;
        uint8_t *p_dst_lo = p_base + (size_t)(q >> 3) * 4096u + (size_t)(q & 7u) * 256u;
        uint8_t *p_dst_hi = p_dst_lo + 2048u;
        const uint64_t m64 = arg->q_mask64[q >> 1] & sc_valid64;
        if (r0 >= arg->qv || m64 == 0ULL) {
            *((HVX_Vector *)(p_dst_lo + 0u))   = v_zero;
            *((HVX_Vector *)(p_dst_hi + 0u))   = v_zero;
            *((HVX_Vector *)(p_dst_lo + 128u)) = v_zero;
            *((HVX_Vector *)(p_dst_hi + 128u)) = v_zero;
            arg->alpha[r0 + 0u] = -1.0e30f; arg->alpha[r0 + 1u] = -1.0e30f;
            arg->alpha[r0 + 2u] = -1.0e30f; arg->alpha[r0 + 3u] = -1.0e30f;
            arg->beta[r0 + 0u]  = 0.0f;     arg->beta[r0 + 1u]  = 0.0f;
            arg->beta[r0 + 2u]  = 0.0f;     arg->beta[r0 + 3u]  = 0.0f;
            continue;
        }
        const float *sx16 = arg->sx_q + (size_t)r0 * 4u;
        uint32_t sx_ok = 0xFu;
        if (__builtin_expect(sx_any_nf != 0, 0)) {
            sx_ok = 0u;
            for (uint32_t r = 0u; r < 4u; r++) {
                if (r0 + r < arg->qv) {
                    uint32_t rok = qsa_m_f32_fin_bit(sx16[r * 4u + 0u]) & qsa_m_f32_fin_bit(sx16[r * 4u + 1u])
                                 & qsa_m_f32_fin_bit(sx16[r * 4u + 2u]) & qsa_m_f32_fin_bit(sx16[r * 4u + 3u]);
                    sx_ok |= (rok << r);
                }
            }
        }
        if (__builtin_expect(sx_ok == 0xFu, 1)) {
            qsa_m_sm4_vlut16_g64_quad(
                s_base + (size_t)q * 128u, sc_use, sx16,
                (uint32_t)(m64 & 0xFFFFFFFFULL), (uint32_t)(m64 >> 32),
                p_dst_lo, p_dst_hi, arg->alpha + r0, arg->beta + r0);
        } else {
            float sx_safe[16];
            for (uint32_t r = 0u; r < 4u; r++) {
                uint32_t ok_r = (sx_ok >> r) & 1u;
                for (uint32_t g = 0u; g < 4u; g++) sx_safe[r * 4u + g] = ok_r ? sx16[r * 4u + g] : 0.0f;
            }
            qsa_m_sm4_vlut16_g64_quad(
                s_base + (size_t)q * 128u, sc_use, sx_safe,
                (uint32_t)(m64 & 0xFFFFFFFFULL), (uint32_t)(m64 >> 32),
                p_dst_lo, p_dst_hi, arg->alpha + r0, arg->beta + r0);
            qsa_m_sm4_zero_bad_rows_vtcm(p_dst_lo, p_dst_hi, sx_ok, arg->alpha + r0, arg->beta + r0);
        }
    }
    const uint32_t n_vecs = (arg->n_quads + 7u) >> 3;
    for (uint32_t vi = 0u; vi < n_vecs; vi++) {
        const size_t off = (size_t)vi * 32u;
        qsa_m_sm4_online_update_32_leaf(arg->m_state + off, arg->l_state + off,
                                        arg->alpha + off, arg->beta + off);
    }
}

/* =========================================================================
 * K1: 2-Cell Paired Native vrmpy Q8_0 QK + Single-Vector 24-Lane HVX Online
 *     Softmax + 2-Cell Fused 4-Q-Head Dealt HVX_VectorPair PV!
 *   - 0 libm expf() calls (single 32-lane HVX vexp computes [alpha, b0, b1] for BOTH cells!)
 *   - 2x fewer acc loads & stores (fused 2-cell PV updates acc ONCE per 2 KV cells!)
 *   - 2x fewer Q L1D reloads (qq[h] loaded ONCE across 2 KV cells!)
 *   - 0 v_tmp stack dequant bounce, 0 inner-loop v_center loads, 0 spills, 0 #34016!
 * ========================================================================= */

static __attribute__((noinline)) void qsa_m_k8_vrmpy_score_8h_1cell_leaf(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *k_i8, const float *k_sc_4, float *s_out32) {
    HVX_Vector k_lo = *((const qsa_m_hvx_u_t *)(k_i8 + 0u));
    HVX_Vector k_hi = *((const qsa_m_hvx_u_t *)(k_i8 + 128u));
    HVX_Vector vh[8];
    #pragma unroll
    for (uint32_t h = 0u; h < 8u; h++) {
        const int8_t *qh = qq_8x256 + (size_t)h * 256u;
        HVX_VectorPair dl = Q6_W_vdeal_VVR(
            Q6_Vw_vrmpy_VbVb(*((const HVX_Vector *)(qh + 128u)), k_hi),
            Q6_Vw_vrmpy_VbVb(*((const HVX_Vector *)(qh +   0u)), k_lo), -4);
        HVX_Vector r = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dl), Q6_V_hi_W(dl));
        r = Q6_Vw_vadd_VwVw(r, Q6_V_vror_VR(r, 16));
        r = Q6_Vw_vadd_VwVw(r, Q6_V_vror_VR(r,  8));
        r = Q6_Vw_vadd_VwVw(r, Q6_V_vror_VR(r,  4));
        vh[h] = r;
    }
    HVX_VectorPair p01 = Q6_W_vshuff_VVR(vh[1], vh[0], -4);
    HVX_VectorPair p23 = Q6_W_vshuff_VVR(vh[3], vh[2], -4);
    HVX_VectorPair p45 = Q6_W_vshuff_VVR(vh[5], vh[4], -4);
    HVX_VectorPair p67 = Q6_W_vshuff_VVR(vh[7], vh[6], -4);
    HVX_VectorPair q03 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -8);
    HVX_VectorPair q47 = Q6_W_vshuff_VVR(Q6_V_lo_W(p67), Q6_V_lo_W(p45), -8);
    HVX_VectorPair r03 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -8);
    HVX_VectorPair r47 = Q6_W_vshuff_VVR(Q6_V_hi_W(p67), Q6_V_hi_W(p45), -8);
    HVX_Vector g0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(q47), Q6_V_lo_W(q03), -16));
    HVX_Vector g1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(q47), Q6_V_hi_W(q03), -16));
    HVX_Vector g2 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(r47), Q6_V_lo_W(r03), -16));
    HVX_Vector g3 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(r47), Q6_V_hi_W(r03), -16));
    HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, -32));
    HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, -32));
    HVX_VectorPred q8  = Q6_Q_vsetq_R(32);
    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_VectorPred q24 = Q6_Q_vsetq_R(96);
    HVX_Vector all_i32 = Q6_V_vmux_QVV(q16, g01, Q6_V_vror_VR(g23, 64));
    HVX_Vector sk01 = Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(k_sc_4[0]), qsa_m_vsplat_f32(k_sc_4[1]));
    HVX_Vector sk23 = Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(k_sc_4[2]), qsa_m_vsplat_f32(k_sc_4[3]));
    HVX_Vector v_ksc = Q6_V_vmux_QVV(q16, sk01, sk23);
    HVX_Vector sc = qsa_m_vmpy_sf(qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(all_i32), *((const HVX_Vector *)qd_sc_32)), v_ksc);
    sc = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 64));
    sc = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 32));
    *((HVX_Vector *)s_out32) = sc;
}

/* Branchless 2-cell paired QK + 32-lane HVX online softmax (split 4H+4H -> peak <= 14 HVX regs -> 0 spills!) */
static __attribute__((noinline)) void qsa_m_gqa8_qk_sm_2cell_leaf(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *k0_i8, const float *k0_sc_4,
    const int8_t *k1_i8, const float *k1_sc_4,
    float *ml_buf, float *l_k8v4_32, float *ab_out32) {
    HVX_Vector k0_lo = *((const qsa_m_hvx_u_t *)(k0_i8 + 0u));
    HVX_Vector k0_hi = *((const qsa_m_hvx_u_t *)(k0_i8 + 128u));
    HVX_Vector k1_lo = *((const qsa_m_hvx_u_t *)(k1_i8 + 0u));
    HVX_Vector k1_hi = *((const qsa_m_hvx_u_t *)(k1_i8 + 128u));

    /* First 4 Q heads (h = 0..3) -> pack immediately into 4 live vectors (q03_0, r03_0, q03_1, r03_1)! */
    HVX_Vector a0[4], a1[4];
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; h++) {
        const int8_t *qh = qq_8x256 + (size_t)h * 256u;
        HVX_Vector qa = *((const HVX_Vector *)(qh + 0u));
        HVX_Vector qb = *((const HVX_Vector *)(qh + 128u));
        HVX_VectorPair d0 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(qb, k0_hi), Q6_Vw_vrmpy_VbVb(qa, k0_lo), -4);
        HVX_Vector r0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d0), Q6_V_hi_W(d0));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 16));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0,  8));
        a0[h] = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 4));
        HVX_VectorPair d1 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(qb, k1_hi), Q6_Vw_vrmpy_VbVb(qa, k1_lo), -4);
        HVX_Vector r1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d1), Q6_V_hi_W(d1));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 16));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1,  8));
        a1[h] = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 4));
    }
    HVX_VectorPair p01_0 = Q6_W_vshuff_VVR(a0[1], a0[0], -4);
    HVX_VectorPair p23_0 = Q6_W_vshuff_VVR(a0[3], a0[2], -4);
    HVX_VectorPair q03_0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23_0), Q6_V_lo_W(p01_0), -8);
    HVX_VectorPair r03_0 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23_0), Q6_V_hi_W(p01_0), -8);
    HVX_VectorPair p01_1 = Q6_W_vshuff_VVR(a1[1], a1[0], -4);
    HVX_VectorPair p23_1 = Q6_W_vshuff_VVR(a1[3], a1[2], -4);
    HVX_VectorPair q03_1 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23_1), Q6_V_lo_W(p01_1), -8);
    HVX_VectorPair r03_1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23_1), Q6_V_hi_W(p01_1), -8);

    /* Second 4 Q heads (h = 4..7) -> pack & finish both cells' 8-head scores! */
    HVX_Vector b0[4], b1[4];
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; h++) {
        const int8_t *qh = qq_8x256 + (size_t)(h + 4u) * 256u;
        HVX_Vector qa = *((const HVX_Vector *)(qh + 0u));
        HVX_Vector qb = *((const HVX_Vector *)(qh + 128u));
        HVX_VectorPair d0 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(qb, k0_hi), Q6_Vw_vrmpy_VbVb(qa, k0_lo), -4);
        HVX_Vector r0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d0), Q6_V_hi_W(d0));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 16));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0,  8));
        b0[h] = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 4));
        HVX_VectorPair d1 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(qb, k1_hi), Q6_Vw_vrmpy_VbVb(qa, k1_lo), -4);
        HVX_Vector r1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d1), Q6_V_hi_W(d1));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 16));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1,  8));
        b1[h] = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 4));
    }

    HVX_Vector v_qd = *((const HVX_Vector *)qd_sc_32);
    HVX_VectorPred q8  = Q6_Q_vsetq_R(32);
    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_VectorPred q24 = Q6_Q_vsetq_R(96);

    HVX_Vector sc_pair[2];
    {
        HVX_VectorPair p45 = Q6_W_vshuff_VVR(b0[1], b0[0], -4);
        HVX_VectorPair p67 = Q6_W_vshuff_VVR(b0[3], b0[2], -4);
        HVX_VectorPair q47 = Q6_W_vshuff_VVR(Q6_V_lo_W(p67), Q6_V_lo_W(p45), -8);
        HVX_VectorPair r47 = Q6_W_vshuff_VVR(Q6_V_hi_W(p67), Q6_V_hi_W(p45), -8);
        HVX_Vector g0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(q47), Q6_V_lo_W(q03_0), -16));
        HVX_Vector g1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(q47), Q6_V_hi_W(q03_0), -16));
        HVX_Vector g2 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(r47), Q6_V_lo_W(r03_0), -16));
        HVX_Vector g3 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(r47), Q6_V_hi_W(r03_0), -16));
        HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, -32));
        HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, -32));
        HVX_Vector all_i32 = Q6_V_vmux_QVV(q16, g01, Q6_V_vror_VR(g23, 64));
        HVX_Vector sk01 = Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(k0_sc_4[0]), qsa_m_vsplat_f32(k0_sc_4[1]));
        HVX_Vector sk23 = Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(k0_sc_4[2]), qsa_m_vsplat_f32(k0_sc_4[3]));
        HVX_Vector sc = qsa_m_vmpy_sf(qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(all_i32), v_qd), Q6_V_vmux_QVV(q16, sk01, sk23));
        sc = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 64));
        sc_pair[0] = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 32));
    }
    {
        HVX_VectorPair p45 = Q6_W_vshuff_VVR(b1[1], b1[0], -4);
        HVX_VectorPair p67 = Q6_W_vshuff_VVR(b1[3], b1[2], -4);
        HVX_VectorPair q47 = Q6_W_vshuff_VVR(Q6_V_lo_W(p67), Q6_V_lo_W(p45), -8);
        HVX_VectorPair r47 = Q6_W_vshuff_VVR(Q6_V_hi_W(p67), Q6_V_hi_W(p45), -8);
        HVX_Vector g0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(q47), Q6_V_lo_W(q03_1), -16));
        HVX_Vector g1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(q47), Q6_V_hi_W(q03_1), -16));
        HVX_Vector g2 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(r47), Q6_V_lo_W(r03_1), -16));
        HVX_Vector g3 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(r47), Q6_V_hi_W(r03_1), -16));
        HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, -32));
        HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, -32));
        HVX_Vector all_i32 = Q6_V_vmux_QVV(q16, g01, Q6_V_vror_VR(g23, 64));
        HVX_Vector sk01 = Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(k1_sc_4[0]), qsa_m_vsplat_f32(k1_sc_4[1]));
        HVX_Vector sk23 = Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(k1_sc_4[2]), qsa_m_vsplat_f32(k1_sc_4[3]));
        HVX_Vector sc = qsa_m_vmpy_sf(qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(all_i32), v_qd), Q6_V_vmux_QVV(q16, sk01, sk23));
        sc = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 64));
        sc_pair[1] = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 32));
    }

    /* Single-vector 24-lane online softmax for BOTH cells: [alpha[0..7], b0[0..7], b1[0..7]]! */
    const HVX_Vector v_abs  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf  = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_nmax = Q6_V_vsplat_R((int32_t)0xFF7FFFFFu); /* -FLT_MAX */
    const HVX_Vector v_m100 = Q6_V_vsplat_R((int32_t)0xC2C80000u); /* -100.0f */
    const HVX_Vector v_zero = Q6_V_vzero();

    HVX_Vector v_ml   = *((const HVX_Vector *)ml_buf); /* m_old[0..7], l_old[8..15] */
    HVX_Vector s0     = sc_pair[0];
    HVX_Vector s1     = sc_pair[1];
    HVX_VectorPred n0 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s0, v_abs), v_inf); /* isnan(s0) */
    HVX_VectorPred n1 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s1, v_abs), v_inf); /* isnan(s1) */
    s0 = Q6_V_vmux_QVV(n0, v_nmax, s0);
    s1 = Q6_V_vmux_QVV(n1, v_nmax, s1);

    HVX_Vector m_old  = v_ml;
    HVX_VectorPred q_mo_empty = Q6_Q_vcmp_eq_VwVw(m_old, v_nmax);
    HVX_Vector m01    = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s0, s1), s0, s1);
    HVX_Vector m_new  = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(m01, m_old), m01, m_old);
    HVX_VectorPred q_mn_empty = Q6_Q_vcmp_eq_VwVw(m_new, v_nmax);

    HVX_Vector d_a  = Q6_V_vmux_QVV(q_mo_empty, v_m100, qsa_m_vsub_sf(m_old, m_new));
    HVX_Vector d_b0 = Q6_V_vmux_QVV(Q6_Q_or_QQ(n0, q_mn_empty), v_m100, qsa_m_vsub_sf(s0, m_new));
    HVX_Vector d_b1 = Q6_V_vmux_QVV(Q6_Q_or_QQ(n1, q_mn_empty), v_m100, qsa_m_vsub_sf(s1, m_new));

    /* Pack [d_a[0..7], d_b0[0..7], d_b1[0..7], 0] into ONE HVX vector -> ONE 32-lane vexp! */
    HVX_Vector d_ab0 = Q6_V_vmux_QVV(q8,  d_a,   Q6_V_vror_VR(d_b0, 96));
    HVX_Vector d_all = Q6_V_vmux_QVV(q16, d_ab0, Q6_V_vror_VR(d_b1, 64));
    HVX_Vector e_all = qsa_m_vexp_neg_sf_inline(d_all); /* [alpha[0..7], b0[0..7], b1[0..7]] */

    /* Update l_new = l_old * alpha + b0 + b1 (lanes 0..7 -> rotate into lanes 8..15 of ml_buf!) */
    HVX_Vector l_old = Q6_V_vror_VR(v_ml, 32);
    HVX_Vector b0_v  = Q6_V_vror_VR(e_all, 32);
    HVX_Vector b1_v  = Q6_V_vror_VR(e_all, 64);
    HVX_Vector bsum  = qsa_m_vadd_sf(b0_v, b1_v);
    HVX_Vector l_new = qsa_m_vadd_sf(qsa_m_vmpy_sf(l_old, e_all), bsum);
    *((HVX_Vector *)ml_buf)   = Q6_V_vmux_QVV(q8, m_new, Q6_V_vror_VR(l_new, 96));
    *((HVX_Vector *)ab_out32) = e_all;

    /* Always update l_k8v4_32 (caller passes dummy scratch when !is_v4 -> ZERO branches!) */
    HVX_Vector lk_old = *((const HVX_Vector *)l_k8v4_32);
    *((HVX_Vector *)l_k8v4_32) = qsa_m_vadd_sf(qsa_m_vmpy_sf(lk_old, e_all), bsum);
    (void)v_zero;
}

/* Branchless 1-cell HVX online softmax leaf (0 libm expf, 0 spills, 0 #34016)! */
static __attribute__((noinline)) void qsa_m_gqa8_sm_1cell_leaf(
    const float *s_in32, float *ml_buf, float *l_k8v4_32, float *ab_out32) {
    const HVX_Vector v_abs  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf  = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_nmax = Q6_V_vsplat_R((int32_t)0xFF7FFFFFu);
    const HVX_Vector v_m100 = Q6_V_vsplat_R((int32_t)0xC2C80000u);
    HVX_VectorPred q8 = Q6_Q_vsetq_R(32);

    HVX_Vector v_ml  = *((const HVX_Vector *)ml_buf);
    HVX_Vector s0    = *((const HVX_Vector *)s_in32);
    HVX_VectorPred n0 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s0, v_abs), v_inf);
    s0 = Q6_V_vmux_QVV(n0, v_nmax, s0);

    HVX_Vector m_old = v_ml;
    HVX_VectorPred q_mo_e = Q6_Q_vcmp_eq_VwVw(m_old, v_nmax);
    HVX_Vector m_new = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s0, m_old), s0, m_old);
    HVX_VectorPred q_mn_e = Q6_Q_vcmp_eq_VwVw(m_new, v_nmax);

    HVX_Vector d_a  = Q6_V_vmux_QVV(q_mo_e, v_m100, qsa_m_vsub_sf(m_old, m_new));
    HVX_Vector d_b0 = Q6_V_vmux_QVV(Q6_Q_or_QQ(n0, q_mn_e), v_m100, qsa_m_vsub_sf(s0, m_new));
    HVX_Vector e_ab = qsa_m_vexp_neg_sf_inline(Q6_V_vmux_QVV(q8, d_a, Q6_V_vror_VR(d_b0, 96)));

    HVX_Vector l_old = Q6_V_vror_VR(v_ml, 32);
    HVX_Vector b0_v  = Q6_V_vror_VR(e_ab, 32);
    HVX_Vector l_new = qsa_m_vadd_sf(qsa_m_vmpy_sf(l_old, e_ab), b0_v);
    *((HVX_Vector *)ml_buf)   = Q6_V_vmux_QVV(q8, m_new, Q6_V_vror_VR(l_new, 96));
    *((HVX_Vector *)ab_out32) = e_ab;
    HVX_Vector lk_old = *((const HVX_Vector *)l_k8v4_32);
    *((HVX_Vector *)l_k8v4_32) = qsa_m_vadd_sf(qsa_m_vmpy_sf(lk_old, e_ab), b0_v);
}

/* 2-Cell Fused 8-Q-Head Dealt INT8_SYM PV (unpacks v0/v1 ONCE across ALL 8 heads, 0 spills!) */
static __attribute__((noinline)) void qsa_m_pv_8h_dealt_i8_2c_a1(
    const int8_t *v0_128, float sv0a, float sv0b,
    const int8_t *v1_128, float sv1a, float sv1b,
    const float *b0_8, const float *b1_8,
    float *acc_base, size_t half_off) {
    HVX_VectorPair vh0  = Q6_Wh_vsxt_Vb(*((const qsa_m_hvx_u_t *)v0_128));
    HVX_VectorPair vw00 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh0));
    HVX_VectorPair vw01 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh0));
    HVX_Vector vf0[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw00)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw00)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01))
    };
    HVX_VectorPair vh1  = Q6_Wh_vsxt_Vb(*((const qsa_m_hvx_u_t *)v1_128));
    HVX_VectorPair vw10 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh1));
    HVX_VectorPair vw11 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh1));
    HVX_Vector vf1[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw10)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw10)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw11)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw11))
    };

    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    #pragma unroll
    for (uint32_t q = 0u; q < 2u; q++) {
        const float *b0_4 = b0_8 + q * 4u;
        const float *b1_4 = b1_8 + q * 4u;
        HVX_Vector p0_0 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[0] * sv0a), qsa_m_vsplat_f32(b0_4[0] * sv0b));
        HVX_Vector p0_1 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[1] * sv0a), qsa_m_vsplat_f32(b0_4[1] * sv0b));
        HVX_Vector p0_2 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[2] * sv0a), qsa_m_vsplat_f32(b0_4[2] * sv0b));
        HVX_Vector p0_3 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[3] * sv0a), qsa_m_vsplat_f32(b0_4[3] * sv0b));
        HVX_Vector p1_0 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[0] * sv1a), qsa_m_vsplat_f32(b1_4[0] * sv1b));
        HVX_Vector p1_1 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[1] * sv1a), qsa_m_vsplat_f32(b1_4[1] * sv1b));
        HVX_Vector p1_2 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[2] * sv1a), qsa_m_vsplat_f32(b1_4[2] * sv1b));
        HVX_Vector p1_3 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[3] * sv1a), qsa_m_vsplat_f32(b1_4[3] * sv1b));
        HVX_Vector *a0 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 0u) * 256u + half_off);
        HVX_Vector *a1 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 1u) * 256u + half_off);
        HVX_Vector *a2 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 2u) * 256u + half_off);
        HVX_Vector *a3 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 3u) * 256u + half_off);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            HVX_Vector u0 = vf0[k], u1 = vf1[k];
            a0[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a0[k], u0, p0_0), u1, p1_0);
            a1[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a1[k], u0, p0_1), u1, p1_1);
            a2[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a2[k], u0, p0_2), u1, p1_2);
            a3[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a3[k], u0, p0_3), u1, p1_3);
        }
    }
}

/* 2-Cell Fused 4-Q-Head Dealt INT8_SYM PV (general alpha != 1.0f, 0 spills, 0 v79 hazards!) */
static __attribute__((noinline)) void qsa_m_pv_4h_dealt_i8_2c_gen(
    const int8_t *v0_128, float sv0a, float sv0b,
    const int8_t *v1_128, float sv1a, float sv1b,
    const float *a_4, const float *b0_4, const float *b1_4,
    float *acc_h0, float *acc_h1, float *acc_h2, float *acc_h3) {
    HVX_VectorPair vh0  = Q6_Wh_vsxt_Vb(*((const qsa_m_hvx_u_t *)v0_128));
    HVX_VectorPair vw00 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh0));
    HVX_VectorPair vw01 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh0));
    HVX_Vector vf0[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw00)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw00)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01))
    };
    HVX_VectorPair vh1  = Q6_Wh_vsxt_Vb(*((const qsa_m_hvx_u_t *)v1_128));
    HVX_VectorPair vw10 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh1));
    HVX_VectorPair vw11 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh1));
    HVX_Vector vf1[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw10)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw10)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw11)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw11))
    };

    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_Vector va0 = qsa_m_vsplat_f32(a_4[0]), va1 = qsa_m_vsplat_f32(a_4[1]);
    HVX_Vector va2 = qsa_m_vsplat_f32(a_4[2]), va3 = qsa_m_vsplat_f32(a_4[3]);
    HVX_Vector p0_0 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[0] * sv0a), qsa_m_vsplat_f32(b0_4[0] * sv0b));
    HVX_Vector p0_1 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[1] * sv0a), qsa_m_vsplat_f32(b0_4[1] * sv0b));
    HVX_Vector p0_2 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[2] * sv0a), qsa_m_vsplat_f32(b0_4[2] * sv0b));
    HVX_Vector p0_3 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[3] * sv0a), qsa_m_vsplat_f32(b0_4[3] * sv0b));
    HVX_Vector p1_0 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[0] * sv1a), qsa_m_vsplat_f32(b1_4[0] * sv1b));
    HVX_Vector p1_1 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[1] * sv1a), qsa_m_vsplat_f32(b1_4[1] * sv1b));
    HVX_Vector p1_2 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[2] * sv1a), qsa_m_vsplat_f32(b1_4[2] * sv1b));
    HVX_Vector p1_3 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[3] * sv1a), qsa_m_vsplat_f32(b1_4[3] * sv1b));

    HVX_Vector *a0 = (HVX_Vector *)acc_h0, *a1 = (HVX_Vector *)acc_h1;
    HVX_Vector *a2 = (HVX_Vector *)acc_h2, *a3 = (HVX_Vector *)acc_h3;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        HVX_Vector u0 = vf0[k], u1 = vf1[k];
        a0[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a0[k], va0), u0, p0_0), u1, p1_0);
        a1[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a1[k], va1), u0, p0_1), u1, p1_1);
        a2[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a2[k], va2), u0, p0_2), u1, p1_2);
        a3[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a3[k], va3), u0, p0_3), u1, p1_3);
    }
}

/* 2-Cell Fused 8-Q-Head Dealt K8V4_G64 half-leaf (128 elems across ALL 8 heads, 0 spills!) */
static __attribute__((noinline)) void qsa_m_pv_8h_dealt_v4_2c_half_a1(
    HVX_Vector b0, HVX_Vector b1, HVX_Vector v_sv0, HVX_Vector v_sv1,
    const float *b0_8, const float *b1_8, float *acc_base, size_t half_off) {
    HVX_VectorPair vh0  = Q6_Wh_vsxt_Vb(b0);
    HVX_VectorPair vw00 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh0));
    HVX_VectorPair vw01 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh0));
    HVX_Vector vf0[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw00)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw00)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01))
    };
    HVX_VectorPair vh1  = Q6_Wh_vsxt_Vb(b1);
    HVX_VectorPair vw10 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh1));
    HVX_VectorPair vw11 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh1));
    HVX_Vector vf1[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw10)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw10)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw11)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw11))
    };
    #pragma unroll
    for (uint32_t q = 0u; q < 2u; q++) {
        const float *b0_4 = b0_8 + q * 4u;
        const float *b1_4 = b1_8 + q * 4u;
        HVX_Vector p0_0 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[0]));
        HVX_Vector p0_1 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[1]));
        HVX_Vector p0_2 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[2]));
        HVX_Vector p0_3 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[3]));
        HVX_Vector p1_0 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[0]));
        HVX_Vector p1_1 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[1]));
        HVX_Vector p1_2 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[2]));
        HVX_Vector p1_3 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[3]));
        HVX_Vector *a0 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 0u) * 256u + half_off);
        HVX_Vector *a1 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 1u) * 256u + half_off);
        HVX_Vector *a2 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 2u) * 256u + half_off);
        HVX_Vector *a3 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 3u) * 256u + half_off);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            HVX_Vector u0 = vf0[k], u1 = vf1[k];
            a0[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a0[k], u0, p0_0), u1, p1_0);
            a1[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a1[k], u0, p0_1), u1, p1_1);
            a2[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a2[k], u0, p0_2), u1, p1_2);
            a3[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a3[k], u0, p0_3), u1, p1_3);
        }
    }
}

/* 2-Cell Fused 8-Q-Head Dealt K8V4_G64 PV (unpacks v0/v1 nibbles ONCE across ALL 8 heads!) */
static __attribute__((noinline)) void qsa_m_pv_8h_dealt_v4_2c_a1(
    const uint8_t *v0_128, const float *svh0,
    const uint8_t *v1_128, const float *svh1,
    const float *b0_8, const float *b1_8,
    float *acc_base) {
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0Fu);
    HVX_Vector vp0 = *((const qsa_m_hvx_u_t *)v0_128);
    HVX_Vector vp1 = *((const qsa_m_hvx_u_t *)v1_128);
    HVX_Vector q0e = Q6_V_vand_VV(vp0, v_0f);
    HVX_Vector q0o = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_0f);
    HVX_Vector q1e = Q6_V_vand_VV(vp1, v_0f);
    HVX_Vector q1o = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 4), v_0f);
    HVX_Vector b0e = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q0e, q0e), v_0f);
    HVX_Vector b0o = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q0o, q0o), v_0f);
    HVX_Vector b1e = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q1e, q1e), v_0f);
    HVX_Vector b1o = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q1o, q1o), v_0f);

    HVX_VectorPred q8  = Q6_Q_vsetq_R(32);
    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_VectorPred q24 = Q6_Q_vsetq_R(96);
    HVX_Vector v_sv0 = Q6_V_vmux_QVV(q16,
        Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(svh0[0]), qsa_m_vsplat_f32(svh0[1])),
        Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(svh0[2]), qsa_m_vsplat_f32(svh0[3])));
    HVX_Vector v_sv1 = Q6_V_vmux_QVV(q16,
        Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(svh1[0]), qsa_m_vsplat_f32(svh1[1])),
        Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(svh1[2]), qsa_m_vsplat_f32(svh1[3])));

    qsa_m_pv_8h_dealt_v4_2c_half_a1(b0e, b1e, v_sv0, v_sv1, b0_8, b1_8, acc_base,   0u);
    qsa_m_pv_8h_dealt_v4_2c_half_a1(b0o, b1o, v_sv0, v_sv1, b0_8, b1_8, acc_base, 128u);
}

/* 2-Cell Fused 4-Q-Head Dealt K8V4_G64 PV (general alpha != 1.0f, 0 spills, 0 v79 hazards!) */
static __attribute__((noinline)) void qsa_m_pv_4h_dealt_v4_2c_gen(
    const uint8_t *v0_128, const float *svh0,
    const uint8_t *v1_128, const float *svh1,
    const float *a_4, const float *b0_4, const float *b1_4,
    float *acc_h0, float *acc_h1, float *acc_h2, float *acc_h3) {
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0Fu);
    HVX_Vector vp0 = *((const qsa_m_hvx_u_t *)v0_128);
    HVX_Vector vp1 = *((const qsa_m_hvx_u_t *)v1_128);
    HVX_Vector q0e = Q6_V_vand_VV(vp0, v_0f);
    HVX_Vector q0o = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_0f);
    HVX_Vector q1e = Q6_V_vand_VV(vp1, v_0f);
    HVX_Vector q1o = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 4), v_0f);
    HVX_Vector b0_hlf[2] = { Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q0e, q0e), v_0f),
                             Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q0o, q0o), v_0f) };
    HVX_Vector b1_hlf[2] = { Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q1e, q1e), v_0f),
                             Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q1o, q1o), v_0f) };

    HVX_VectorPred q8  = Q6_Q_vsetq_R(32);
    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_VectorPred q24 = Q6_Q_vsetq_R(96);
    HVX_Vector v_sv0 = Q6_V_vmux_QVV(q16,
        Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(svh0[0]), qsa_m_vsplat_f32(svh0[1])),
        Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(svh0[2]), qsa_m_vsplat_f32(svh0[3])));
    HVX_Vector v_sv1 = Q6_V_vmux_QVV(q16,
        Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(svh1[0]), qsa_m_vsplat_f32(svh1[1])),
        Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(svh1[2]), qsa_m_vsplat_f32(svh1[3])));

    HVX_Vector va0 = qsa_m_vsplat_f32(a_4[0]), va1 = qsa_m_vsplat_f32(a_4[1]);
    HVX_Vector va2 = qsa_m_vsplat_f32(a_4[2]), va3 = qsa_m_vsplat_f32(a_4[3]);
    HVX_Vector p0_0 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[0]));
    HVX_Vector p0_1 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[1]));
    HVX_Vector p0_2 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[2]));
    HVX_Vector p0_3 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[3]));
    HVX_Vector p1_0 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[0]));
    HVX_Vector p1_1 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[1]));
    HVX_Vector p1_2 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[2]));
    HVX_Vector p1_3 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[3]));

    HVX_Vector *a0 = (HVX_Vector *)acc_h0, *a1 = (HVX_Vector *)acc_h1;
    HVX_Vector *a2 = (HVX_Vector *)acc_h2, *a3 = (HVX_Vector *)acc_h3;
    #pragma unroll
    for (int hi = 0; hi < 2; hi++) {
        HVX_VectorPair vh0  = Q6_Wh_vsxt_Vb(b0_hlf[hi]);
        HVX_VectorPair vw00 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh0));
        HVX_VectorPair vw01 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh0));
        HVX_Vector vf0[4] = {
            Q6_Vsf_equals_Vw(Q6_V_lo_W(vw00)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw00)),
            Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01))
        };
        HVX_VectorPair vh1  = Q6_Wh_vsxt_Vb(b1_hlf[hi]);
        HVX_VectorPair vw10 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh1));
        HVX_VectorPair vw11 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh1));
        HVX_Vector vf1[4] = {
            Q6_Vsf_equals_Vw(Q6_V_lo_W(vw10)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw10)),
            Q6_Vsf_equals_Vw(Q6_V_lo_W(vw11)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw11))
        };
        const int base = hi * 4;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            HVX_Vector u0 = vf0[k], u1 = vf1[k];
            a0[base + k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a0[base + k], va0), u0, p0_0), u1, p1_0);
            a1[base + k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a1[base + k], va1), u0, p0_1), u1, p1_1);
            a2[base + k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a2[base + k], va2), u0, p0_2), u1, p1_2);
            a3[base + k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a3[base + k], va3), u0, p0_3), u1, p1_3);
        }
    }
}

/* 1-Cell 4-Q-Head Dealt PV (branchless a1/gen pairs for tail cell, 0 spills, 0 #34016!) */
static __attribute__((noinline)) void qsa_m_pv_4h_dealt_i8_1c_gen(
    const int8_t *v0_128, float sv0a, float sv0b,
    const float *a_4, const float *b0_4,
    float *acc_h0, float *acc_h1, float *acc_h2, float *acc_h3) {
    HVX_VectorPair vh0  = Q6_Wh_vsxt_Vb(*((const qsa_m_hvx_u_t *)v0_128));
    HVX_VectorPair vw00 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh0));
    HVX_VectorPair vw01 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh0));
    HVX_Vector vf0[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw00)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw00)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01))
    };
    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_Vector va0 = qsa_m_vsplat_f32(a_4[0]), va1 = qsa_m_vsplat_f32(a_4[1]);
    HVX_Vector va2 = qsa_m_vsplat_f32(a_4[2]), va3 = qsa_m_vsplat_f32(a_4[3]);
    HVX_Vector p0_0 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[0] * sv0a), qsa_m_vsplat_f32(b0_4[0] * sv0b));
    HVX_Vector p0_1 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[1] * sv0a), qsa_m_vsplat_f32(b0_4[1] * sv0b));
    HVX_Vector p0_2 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[2] * sv0a), qsa_m_vsplat_f32(b0_4[2] * sv0b));
    HVX_Vector p0_3 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[3] * sv0a), qsa_m_vsplat_f32(b0_4[3] * sv0b));
    HVX_Vector *a0 = (HVX_Vector *)acc_h0, *a1 = (HVX_Vector *)acc_h1;
    HVX_Vector *a2 = (HVX_Vector *)acc_h2, *a3 = (HVX_Vector *)acc_h3;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        HVX_Vector u0 = vf0[k];
        a0[k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a0[k], va0), u0, p0_0);
        a1[k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a1[k], va1), u0, p0_1);
        a2[k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a2[k], va2), u0, p0_2);
        a3[k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a3[k], va3), u0, p0_3);
    }
}

static __attribute__((noinline)) void qsa_m_pv_4h_dealt_v4_1c_gen(
    const uint8_t *v0_128, const float *svh0,
    const float *a_4, const float *b0_4,
    float *acc_h0, float *acc_h1, float *acc_h2, float *acc_h3) {
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0Fu);
    HVX_Vector vp0 = *((const qsa_m_hvx_u_t *)v0_128);
    HVX_Vector q0e = Q6_V_vand_VV(vp0, v_0f);
    HVX_Vector q0o = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_0f);
    HVX_Vector b0_hlf[2] = { Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q0e, q0e), v_0f),
                             Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q0o, q0o), v_0f) };
    HVX_VectorPred q8 = Q6_Q_vsetq_R(32), q16 = Q6_Q_vsetq_R(64), q24 = Q6_Q_vsetq_R(96);
    HVX_Vector v_sv0 = Q6_V_vmux_QVV(q16,
        Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(svh0[0]), qsa_m_vsplat_f32(svh0[1])),
        Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(svh0[2]), qsa_m_vsplat_f32(svh0[3])));
    HVX_Vector va0 = qsa_m_vsplat_f32(a_4[0]), va1 = qsa_m_vsplat_f32(a_4[1]);
    HVX_Vector va2 = qsa_m_vsplat_f32(a_4[2]), va3 = qsa_m_vsplat_f32(a_4[3]);
    HVX_Vector p0_0 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[0]));
    HVX_Vector p0_1 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[1]));
    HVX_Vector p0_2 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[2]));
    HVX_Vector p0_3 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[3]));
    HVX_Vector *a0 = (HVX_Vector *)acc_h0, *a1 = (HVX_Vector *)acc_h1;
    HVX_Vector *a2 = (HVX_Vector *)acc_h2, *a3 = (HVX_Vector *)acc_h3;
    #pragma unroll
    for (int hi = 0; hi < 2; hi++) {
        HVX_VectorPair vh0  = Q6_Wh_vsxt_Vb(b0_hlf[hi]);
        HVX_VectorPair vw00 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh0));
        HVX_VectorPair vw01 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh0));
        HVX_Vector vf0[4] = {
            Q6_Vsf_equals_Vw(Q6_V_lo_W(vw00)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw00)),
            Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01))
        };
        const int base = hi * 4;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            HVX_Vector u0 = vf0[k];
            a0[base + k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a0[base + k], va0), u0, p0_0);
            a1[base + k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a1[base + k], va1), u0, p0_1);
            a2[base + k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a2[base + k], va2), u0, p0_2);
            a3[base + k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a3[base + k], va3), u0, p0_3);
        }
    }
}

/* Exact inverse un-deal of 8 dealt FP32 vectors -> sequential [0..255] ONCE at slice end! */
static __attribute__((noinline, unused)) void qsa_m_undeal_i8_256_inplace(float *acc_256) {
    HVX_Vector *a = (HVX_Vector *)acc_256;
    #pragma unroll
    for (int hi = 0; hi < 2; hi++) {
        const int b = hi * 4;
        HVX_VectorPair p0 = Q6_W_vshuff_VVR(a[b + 2], a[b + 0], -4);
        HVX_VectorPair p1 = Q6_W_vshuff_VVR(a[b + 3], a[b + 1], -4);
        HVX_VectorPair o0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -8);
        HVX_VectorPair o1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -8);
        a[b + 0] = Q6_V_lo_W(o0);
        a[b + 1] = Q6_V_hi_W(o0);
        a[b + 2] = Q6_V_lo_W(o1);
        a[b + 3] = Q6_V_hi_W(o1);
    }
}

/* Exact inverse un-deal of K8V4 dealt FP32 accumulators + branchless factored l_k8v4 * v_center! */
static __attribute__((noinline)) void qsa_m_undeal_v4_add_vc_leaf(
    float *acc_256, const float *v_center_256, float l_k8v4) {
    HVX_Vector *a = (HVX_Vector *)acc_256;
    HVX_VectorPair pe0 = Q6_W_vshuff_VVR(a[2], a[0], -4);
    HVX_VectorPair pe1 = Q6_W_vshuff_VVR(a[3], a[1], -4);
    HVX_VectorPair oe0 = Q6_W_vshuff_VVR(Q6_V_lo_W(pe1), Q6_V_lo_W(pe0), -8);
    HVX_VectorPair oe1 = Q6_W_vshuff_VVR(Q6_V_hi_W(pe1), Q6_V_hi_W(pe0), -8);

    HVX_VectorPair po0 = Q6_W_vshuff_VVR(a[6], a[4], -4);
    HVX_VectorPair po1 = Q6_W_vshuff_VVR(a[7], a[5], -4);
    HVX_VectorPair oo0 = Q6_W_vshuff_VVR(Q6_V_lo_W(po1), Q6_V_lo_W(po0), -8);
    HVX_VectorPair oo1 = Q6_W_vshuff_VVR(Q6_V_hi_W(po1), Q6_V_hi_W(po0), -8);

    HVX_VectorPair f0 = Q6_W_vshuff_VVR(Q6_V_lo_W(oo0), Q6_V_lo_W(oe0), -4);
    HVX_VectorPair f1 = Q6_W_vshuff_VVR(Q6_V_hi_W(oo0), Q6_V_hi_W(oe0), -4);
    HVX_VectorPair f2 = Q6_W_vshuff_VVR(Q6_V_lo_W(oo1), Q6_V_lo_W(oe1), -4);
    HVX_VectorPair f3 = Q6_W_vshuff_VVR(Q6_V_hi_W(oo1), Q6_V_hi_W(oe1), -4);
    HVX_Vector vl = qsa_m_vsplat_f32(l_k8v4);
    HVX_Vector out[8] = {
        Q6_V_lo_W(f0), Q6_V_hi_W(f0), Q6_V_lo_W(f1), Q6_V_hi_W(f1),
        Q6_V_lo_W(f2), Q6_V_hi_W(f2), Q6_V_lo_W(f3), Q6_V_hi_W(f3)
    };
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        a[k] = qsa_m_vfma_sf(out[k], *((const qsa_m_hvx_u_t *)(v_center_256 + (size_t)k * 32u)), vl);
    }
}

static __attribute__((noinline, unused)) void qsa_m_undeal_v4_256_inplace(
    float *acc_256, const float *v_center_256, float l_k8v4) {
    qsa_m_undeal_v4_add_vc_leaf(acc_256, v_center_256 ? v_center_256 : qsa_m_zero_256,
                                v_center_256 ? l_k8v4 : 0.0f);
}

/* Public 1-cell zero-dequant Q8_0 QK + 4-Q-Head Dealt HVX_VectorPair PV step!
 * ml_buf must be >= 512 B (128B aligned):
 *   [0..31]  = m_old[0..7], l_old[8..15]
 *   [32..63] = scratch s_in32 (128 B)
 *   [64..95] = scratch ab_out32 (128 B)
 *   [96..127]= l_k8v4_32 (128 B; caller zeroes at slice init) */
static __attribute__((noinline, unused)) void qsa_hvx_gqa8_dealt_step_1cell(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *k_i8, const float *k_sc_4,
    const void *v_raw, const float *v_sc_4, int is_v4,
    float *ml_buf_512b, float *acc_dealt_8x256) {
    float *s_scr  = ml_buf_512b + 32u;
    float *ab_scr = ml_buf_512b + 64u;
    float *lk_scr = ml_buf_512b + 96u;
    qsa_m_k8_vrmpy_score_8h_1cell_leaf(qq_8x256, qd_sc_32, k_i8, k_sc_4, s_scr);
    qsa_m_gqa8_sm_1cell_leaf(s_scr, ml_buf_512b, lk_scr, ab_scr);
    const float *a8 = ab_scr;
    const float *b8 = ab_scr + 8u;
    for (uint32_t q = 0u; q < 2u; q++) {
        const float *aq = a8 + q * 4u;
        const float *bq = b8 + q * 4u;
        float *ah0 = acc_dealt_8x256 + (size_t)(q * 4u + 0u) * 256u;
        float *ah1 = acc_dealt_8x256 + (size_t)(q * 4u + 1u) * 256u;
        float *ah2 = acc_dealt_8x256 + (size_t)(q * 4u + 2u) * 256u;
        float *ah3 = acc_dealt_8x256 + (size_t)(q * 4u + 3u) * 256u;
        if (is_v4) {
            qsa_m_pv_4h_dealt_v4_1c_gen((const uint8_t *)v_raw, v_sc_4, aq, bq, ah0, ah1, ah2, ah3);
        } else {
            const int8_t *vi8 = (const int8_t *)v_raw;
            qsa_m_pv_4h_dealt_i8_1c_gen(vi8 +   0u, v_sc_4[0], v_sc_4[1], aq, bq, ah0,        ah1,        ah2,        ah3);
            qsa_m_pv_4h_dealt_i8_1c_gen(vi8 + 128u, v_sc_4[2], v_sc_4[3], aq, bq, ah0 + 128u, ah1 + 128u, ah2 + 128u, ah3 + 128u);
        }
    }
}

/* Public 2-cell paired zero-dequant Q8_0 QK + 32-lane HVX softmax + 2-cell fused 8H Dealt PV! */
static __attribute__((noinline, unused)) void qsa_hvx_gqa8_dealt_step_2cell(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *k0_i8, const float *k0_sc_4, const void *v0_raw, const float *v0_sc_4,
    const int8_t *k1_i8, const float *k1_sc_4, const void *v1_raw, const float *v1_sc_4,
    int is_v4, float *ml_buf_512b, float *acc_dealt_8x256) {
    float *ab_scr = ml_buf_512b + 64u;
    float *lk_scr = ml_buf_512b + 96u;
    qsa_m_gqa8_qk_sm_2cell_leaf(qq_8x256, qd_sc_32, k0_i8, k0_sc_4, k1_i8, k1_sc_4,
                                ml_buf_512b, lk_scr, ab_scr);
    const float *a8  = ab_scr;
    const float *b08 = ab_scr + 8u;
    const float *b18 = ab_scr + 16u;
    const int all_a1 = (a8[0] == 1.0f && a8[1] == 1.0f && a8[2] == 1.0f && a8[3] == 1.0f &&
                        a8[4] == 1.0f && a8[5] == 1.0f && a8[6] == 1.0f && a8[7] == 1.0f) ? 1 : 0;
    if (all_a1) {
        int any_b = 0;
        for (uint32_t h = 0u; h < 8u; h++) {
            if (b08[h] != 0.0f || b18[h] != 0.0f) { any_b = 1; break; }
        }
        if (!any_b) return;
    }
    if (is_v4) {
        if (all_a1) {
            qsa_m_pv_8h_dealt_v4_2c_a1((const uint8_t *)v0_raw, v0_sc_4,
                                       (const uint8_t *)v1_raw, v1_sc_4,
                                       b08, b18, acc_dealt_8x256);
        } else {
            for (uint32_t q = 0u; q < 2u; q++) {
                qsa_m_pv_4h_dealt_v4_2c_gen((const uint8_t *)v0_raw, v0_sc_4,
                                            (const uint8_t *)v1_raw, v1_sc_4,
                                            a8 + q * 4u, b08 + q * 4u, b18 + q * 4u,
                                            acc_dealt_8x256 + (size_t)(q * 4u + 0u) * 256u,
                                            acc_dealt_8x256 + (size_t)(q * 4u + 1u) * 256u,
                                            acc_dealt_8x256 + (size_t)(q * 4u + 2u) * 256u,
                                            acc_dealt_8x256 + (size_t)(q * 4u + 3u) * 256u);
            }
        }
    } else {
        const int8_t *v0i = (const int8_t *)v0_raw;
        const int8_t *v1i = (const int8_t *)v1_raw;
        if (all_a1) {
            qsa_m_pv_8h_dealt_i8_2c_a1(v0i +   0u, v0_sc_4[0], v0_sc_4[1],
                                       v1i +   0u, v1_sc_4[0], v1_sc_4[1],
                                       b08, b18, acc_dealt_8x256, 0u);
            qsa_m_pv_8h_dealt_i8_2c_a1(v0i + 128u, v0_sc_4[2], v0_sc_4[3],
                                       v1i + 128u, v1_sc_4[2], v1_sc_4[3],
                                       b08, b18, acc_dealt_8x256, 128u);
        } else {
            for (uint32_t q = 0u; q < 2u; q++) {
                float *ah0 = acc_dealt_8x256 + (size_t)(q * 4u + 0u) * 256u;
                float *ah1 = acc_dealt_8x256 + (size_t)(q * 4u + 1u) * 256u;
                float *ah2 = acc_dealt_8x256 + (size_t)(q * 4u + 2u) * 256u;
                float *ah3 = acc_dealt_8x256 + (size_t)(q * 4u + 3u) * 256u;
                qsa_m_pv_4h_dealt_i8_2c_gen(v0i +   0u, v0_sc_4[0], v0_sc_4[1],
                                            v1i +   0u, v1_sc_4[0], v1_sc_4[1],
                                            a8 + q * 4u, b08 + q * 4u, b18 + q * 4u,
                                            ah0, ah1, ah2, ah3);
                qsa_m_pv_4h_dealt_i8_2c_gen(v0i + 128u, v0_sc_4[2], v0_sc_4[3],
                                            v1i + 128u, v1_sc_4[2], v1_sc_4[3],
                                            a8 + q * 4u, b08 + q * 4u, b18 + q * 4u,
                                            ah0 + 128u, ah1 + 128u, ah2 + 128u, ah3 + 128u);
            }
        }
    }
}

/* =========================================================================
 * K2: 5->1 Fused RMS_NORM + MUL + ROPE + POST_SCALE + HADAMARD + KV_STORE
 *   - 0 libm sqrtf(), 0 scalar divides, 0 HVX stack spills, 0 #34016 risks!
 *   - Pure HVX rsqrt + 4-group vectorized NR reciprocal + exact #33166 +/-0.5f round!
 *   - Exact BUG-6 IEEE-754 non-finite (NaN/Inf) detector!
 * ========================================================================= */

static inline void qsa_m_fwht64_reg_pair(HVX_Vector *v0_io, HVX_Vector *v1_io) {
    HVX_Vector a = *v0_io;
    HVX_Vector b = *v1_io;
    #pragma unroll
    for (int st = 0; st < 6; st++) {
        HVX_VectorPair d = Q6_W_vdeal_VVR(b, a, -4);
        HVX_Vector lo = Q6_V_lo_W(d);
        HVX_Vector hi = Q6_V_hi_W(d);
        a = qsa_m_vadd_sf(lo, hi);
        b = qsa_m_vsub_sf(lo, hi);
    }
    const HVX_Vector v_inv8 = Q6_V_vsplat_R(0x3E000000); /* 0.125f */
    *v0_io = qsa_m_vmpy_sf(a, v_inv8);
    *v1_io = qsa_m_vmpy_sf(b, v_inv8);
}

static inline HVX_Vector qsa_m_quant_i8_g64_half_v(HVX_Vector x0, HVX_Vector x1, HVX_Vector v_inv) {
    const HVX_Vector v_sign = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_half = Q6_V_vsplat_R(0x3F000000); /* 0.5f */
    const HVX_Vector v_p127 = Q6_V_vsplat_R(127);
    const HVX_Vector v_m127 = Q6_V_vsplat_R(-127);
    HVX_Vector y0 = qsa_m_vmpy_sf(x0, v_inv);
    HVX_Vector y1 = qsa_m_vmpy_sf(x1, v_inv);
    HVX_Vector r0 = qsa_m_vadd_sf(y0, Q6_V_vor_VV(Q6_V_vand_VV(y0, v_sign), v_half));
    HVX_Vector r1 = qsa_m_vadd_sf(y1, Q6_V_vor_VV(Q6_V_vand_VV(y1, v_sign), v_half));
    HVX_Vector q0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(r0), v_m127), v_p127);
    HVX_Vector q1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(r1), v_m127), v_p127);
    return Q6_Vh_vpack_VwVw_sat(q1, q0);
}

/* Pure-HVX 4-group FP16 scale encode + 4-lane NR reciprocal (always_inline, ~20 pkts, 0 calls, 0 spills!) */
static inline __attribute__((always_inline)) void qsa_m_4g_scales_and_invs(
    HVX_Vector am0, HVX_Vector am1, HVX_Vector am2, HVX_Vector am3,
    float div_factor, uint16_t *sd_f16_4,
    HVX_Vector *inv0, HVX_Vector *inv1, HVX_Vector *inv2, HVX_Vector *inv3) {
    const HVX_Vector v_one_hf = Q6_V_vsplat_R((int32_t)0x3C003C00u);
    HVX_VectorPred q8 = Q6_Q_vsetq_R(32), q16 = Q6_Q_vsetq_R(64), q24 = Q6_Q_vsetq_R(96);
    HVX_Vector v_am = Q6_V_vmux_QVV(q16, Q6_V_vmux_QVV(q8, am0, am1), Q6_V_vmux_QVV(q24, am2, am3));
    HVX_Vector v_sc = qsa_m_vmpy_sf(v_am, qsa_m_vsplat_f32(div_factor));
    /* Single HVX IEEE-RNE FP32->FP16 convert: lane k sits at halfword 2*k (byte offset 4*k)! */
    HVX_Vector v_hf = Q6_Vhf_vcvt_VsfVsf(v_sc, v_sc);
    sd_f16_4[0] = (uint16_t)(uint32_t)Q6_R_vextract_VR(v_hf,  0);
    sd_f16_4[1] = (uint16_t)(uint32_t)Q6_R_vextract_VR(v_hf, 32);
    sd_f16_4[2] = (uint16_t)(uint32_t)Q6_R_vextract_VR(v_hf, 64);
    sd_f16_4[3] = (uint16_t)(uint32_t)Q6_R_vextract_VR(v_hf, 96);
    /* Widen FP16-rounded scales back to FP32 in 2 HVX ops -> single 3-NR reciprocal! */
    HVX_Vector v_sc_q = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(v_hf, v_one_hf)));
    HVX_Vector v_inv  = qsa_m_vrcp_pos_sf(v_sc_q);
    *inv0 = Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv,  0));
    *inv1 = Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv, 32));
    *inv2 = Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv, 64));
    *inv3 = Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv, 96));
}

/* Branchless HVX non-finite check on 256 floats (0 live qf32, 0 spills, 100% BUG-6 exact!). */
static __attribute__((noinline)) int qsa_m_hvx_has_nonfinite_256(const float *x_256) {
    const HVX_Vector v_exp_m = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_zero  = Q6_V_vzero();
    HVX_Vector v_bad = v_zero;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        HVX_Vector v = *((const qsa_m_hvx_u_t *)(x_256 + (size_t)i * 32u));
        HVX_VectorPred q_nf = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v, v_exp_m), v_exp_m);
        v_bad = Q6_V_vor_VV(v_bad, Q6_V_vmux_QVV(q_nf, v_exp_m, v_zero));
    }
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 64));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 32));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 16));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad,  8));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad,  4));
    return (Q6_R_vextract_VR(v_bad, 0) != 0) ? 1 : 0;
}

/* Branchless HVX non-finite check on 32 floats (for rc_32 / rs_32; 0 qf32, 0 spills). */
static __attribute__((noinline)) int qsa_m_hvx_has_nonfinite_32(const float *x_32) {
    const HVX_Vector v_exp_m = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_zero  = Q6_V_vzero();
    HVX_Vector v = *((const qsa_m_hvx_u_t *)x_32);
    HVX_VectorPred q_nf = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v, v_exp_m), v_exp_m);
    HVX_Vector v_bad = Q6_V_vmux_QVV(q_nf, v_exp_m, v_zero);
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 64));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 32));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 16));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad,  8));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad,  4));
    return (Q6_R_vextract_VR(v_bad, 0) != 0) ? 1 : 0;
}

static inline int qsa_m_sd4_has_nonfinite(const uint16_t *sd4) {
    return (((sd4[0] & 0x7C00u) == 0x7C00u) || ((sd4[1] & 0x7C00u) == 0x7C00u) ||
            ((sd4[2] & 0x7C00u) == 0x7C00u) || ((sd4[3] & 0x7C00u) == 0x7C00u)) ? 1 : 0;
}

/* Branchless hot-path leaf: RMSNorm(+p1) + NeoX RoPE-64 + Direct K8 Quant & Store (+ optional F16 tail)!
 * Returns 1 iff v_mean is finite positive normal; ZERO branches inside .qf32 region, ZERO spills! */
static __attribute__((noinline)) int qsa_m_fused_k_norm_rope_k8_leaf(
    const float *k_src_256, const float *knw_256,
    const float *rc_32, const float *rs_32,
    float eps, float p1_add, float post_scale,
    int8_t *kd_i8_256, uint16_t *sd_f16_4, uint16_t *f16_tail_dst) {
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_p1    = qsa_m_vsplat_f32(p1_add);
    const HVX_Vector v_invd  = Q6_V_vsplat_R(0x3B800000); /* 1/256 */
    const HVX_Vector v_eps   = qsa_m_vsplat_f32(eps);
    const HVX_Vector v_ps    = qsa_m_vsplat_f32(post_scale);

    HVX_Vector x[8];
    HVX_Vector ss0 = Q6_V_vzero(), ss1 = Q6_V_vzero();
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        x[i]     = *((const qsa_m_hvx_u_t *)(k_src_256 + (size_t)i * 32u));
        x[i + 1] = *((const qsa_m_hvx_u_t *)(k_src_256 + (size_t)(i + 1) * 32u));
        ss0 = qsa_m_vfma_sf(ss0, x[i],     x[i]);
        ss1 = qsa_m_vfma_sf(ss1, x[i + 1], x[i + 1]);
    }
    HVX_Vector v_mean = qsa_m_vfma_sf(v_eps, qsa_m_hsum_sf(qsa_m_vadd_sf(ss0, ss1)), v_invd);
    const uint32_t mean_bits = (uint32_t)Q6_R_vextract_VR(v_mean, 0);
    HVX_Vector v_irms = qsa_m_vmpy_sf(qsa_m_vrsqrt_pos_sf(v_mean), v_ps);
    __asm__ volatile("" ::: "memory"); /* Prevent hoisting knw/mul valign loads into ss0/ss1 .qf32 phase */

    /* Apply RMSNorm * (w + p1_add) */
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        HVX_Vector w = qsa_m_vadd_sf(*((const qsa_m_hvx_u_t *)(knw_256 + (size_t)i * 32u)), v_p1);
        x[i] = qsa_m_vmpy_sf(qsa_m_vmpy_sf(x[i], v_irms), w);
    }

    /* NeoX RoPE-64 IN REGISTERS on (x[0], x[1]) */
    HVX_Vector vc = *((const qsa_m_hvx_u_t *)rc_32);
    HVX_Vector vs = *((const qsa_m_hvx_u_t *)rs_32);
    HVX_Vector y0 = qsa_m_vsub_sf(qsa_m_vmpy_sf(x[0], vc), qsa_m_vmpy_sf(x[1], vs));
    HVX_Vector y1 = qsa_m_vadd_sf(qsa_m_vmpy_sf(x[1], vc), qsa_m_vmpy_sf(x[0], vs));
    x[0] = y0; x[1] = y1;

    /* Write FP16 tail straight from registers (caller passes scratch if tail disabled -> 0 branches!) */
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        *((qsa_m_hvx_u_t *)(f16_tail_dst + (size_t)g * 64u)) =
            Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(x[2 * g], x[2 * g + 1]));
    }

    /* 4-way interleaved group-64 amax -> 1 HVX NR reciprocal -> direct K8 store! */
    HVX_Vector am0 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[0], v_abs_m), Q6_V_vand_VV(x[1], v_abs_m));
    HVX_Vector am1 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[2], v_abs_m), Q6_V_vand_VV(x[3], v_abs_m));
    HVX_Vector am2 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[4], v_abs_m), Q6_V_vand_VV(x[5], v_abs_m));
    HVX_Vector am3 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[6], v_abs_m), Q6_V_vand_VV(x[7], v_abs_m));
    qsa_m_hmax_4x_u32(&am0, &am1, &am2, &am3);

    HVX_Vector i0, i1, i2, i3;
    qsa_m_4g_scales_and_invs(am0, am1, am2, am3, 1.0f / 127.0f, sd_f16_4, &i0, &i1, &i2, &i3);
    HVX_Vector h0 = qsa_m_quant_i8_g64_half_v(x[0], x[1], i0);
    HVX_Vector h1 = qsa_m_quant_i8_g64_half_v(x[2], x[3], i1);
    HVX_Vector h2 = qsa_m_quant_i8_g64_half_v(x[4], x[5], i2);
    HVX_Vector h3 = qsa_m_quant_i8_g64_half_v(x[6], x[7], i3);
    *((qsa_m_hvx_u_t *)(kd_i8_256 +   0u)) = Q6_Vb_vpack_VhVh_sat(h1, h0);
    *((qsa_m_hvx_u_t *)(kd_i8_256 + 128u)) = Q6_Vb_vpack_VhVh_sat(h3, h2);
    return (mean_bits > 0x00800000u && mean_bits < 0x7F800000u) ? 1 : 0;
}

/* Branchless 5->1 leaf WITHOUT FWHT-64, storing full FP32 registers to k_f32_dst (0 FP16 truncation!). */
static __attribute__((noinline)) int qsa_m_fused_k_5to1_nohad_f32_leaf(
    const float *k_src_256, const float *knw_256, const float *mul_256,
    const float *rc_32, const float *rs_32,
    float eps, float p1_add, float post_scale,
    int8_t *kd_i8_256, uint16_t *sd_f16_4, uint16_t *f16_tail_dst, float *k_f32_dst) {
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_p1    = qsa_m_vsplat_f32(p1_add);
    const HVX_Vector v_invd  = Q6_V_vsplat_R(0x3B800000);
    const HVX_Vector v_eps   = qsa_m_vsplat_f32(eps);
    const HVX_Vector v_ps    = qsa_m_vsplat_f32(post_scale);

    HVX_Vector x[8];
    HVX_Vector ss0 = Q6_V_vzero(), ss1 = Q6_V_vzero();
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        x[i]     = *((const qsa_m_hvx_u_t *)(k_src_256 + (size_t)i * 32u));
        x[i + 1] = *((const qsa_m_hvx_u_t *)(k_src_256 + (size_t)(i + 1) * 32u));
        ss0 = qsa_m_vfma_sf(ss0, x[i],     x[i]);
        ss1 = qsa_m_vfma_sf(ss1, x[i + 1], x[i + 1]);
    }
    HVX_Vector v_mean = qsa_m_vfma_sf(v_eps, qsa_m_hsum_sf(qsa_m_vadd_sf(ss0, ss1)), v_invd);
    const uint32_t mean_bits = (uint32_t)Q6_R_vextract_VR(v_mean, 0);
    HVX_Vector v_irms = qsa_m_vmpy_sf(qsa_m_vrsqrt_pos_sf(v_mean), v_ps);
    __asm__ volatile("" ::: "memory"); /* Prevent hoisting knw/mul valign loads into ss0/ss1 .qf32 phase */

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        HVX_Vector w  = qsa_m_vadd_sf(*((const qsa_m_hvx_u_t *)(knw_256 + (size_t)i * 32u)), v_p1);
        HVX_Vector mv = *((const qsa_m_hvx_u_t *)(mul_256 + (size_t)i * 32u));
        x[i] = qsa_m_vmpy_sf(qsa_m_vmpy_sf(qsa_m_vmpy_sf(x[i], v_irms), w), mv);
    }

    HVX_Vector vc = *((const qsa_m_hvx_u_t *)rc_32);
    HVX_Vector vs = *((const qsa_m_hvx_u_t *)rs_32);
    HVX_Vector y0 = qsa_m_vsub_sf(qsa_m_vmpy_sf(x[0], vc), qsa_m_vmpy_sf(x[1], vs));
    HVX_Vector y1 = qsa_m_vadd_sf(qsa_m_vmpy_sf(x[1], vc), qsa_m_vmpy_sf(x[0], vs));
    x[0] = y0; x[1] = y1;

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        *((qsa_m_hvx_u_t *)(k_f32_dst + (size_t)i * 32u)) = x[i];
    }
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        *((qsa_m_hvx_u_t *)(f16_tail_dst + (size_t)g * 64u)) =
            Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(x[2 * g], x[2 * g + 1]));
    }
    HVX_Vector am0 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[0], v_abs_m), Q6_V_vand_VV(x[1], v_abs_m));
    HVX_Vector am1 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[2], v_abs_m), Q6_V_vand_VV(x[3], v_abs_m));
    HVX_Vector am2 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[4], v_abs_m), Q6_V_vand_VV(x[5], v_abs_m));
    HVX_Vector am3 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[6], v_abs_m), Q6_V_vand_VV(x[7], v_abs_m));
    qsa_m_hmax_4x_u32(&am0, &am1, &am2, &am3);

    HVX_Vector i0, i1, i2, i3;
    qsa_m_4g_scales_and_invs(am0, am1, am2, am3, 1.0f / 127.0f, sd_f16_4, &i0, &i1, &i2, &i3);
    HVX_Vector h0 = qsa_m_quant_i8_g64_half_v(x[0], x[1], i0);
    HVX_Vector h1 = qsa_m_quant_i8_g64_half_v(x[2], x[3], i1);
    HVX_Vector h2 = qsa_m_quant_i8_g64_half_v(x[4], x[5], i2);
    HVX_Vector h3 = qsa_m_quant_i8_g64_half_v(x[6], x[7], i3);
    *((qsa_m_hvx_u_t *)(kd_i8_256 +   0u)) = Q6_Vb_vpack_VhVh_sat(h1, h0);
    *((qsa_m_hvx_u_t *)(kd_i8_256 + 128u)) = Q6_Vb_vpack_VhVh_sat(h3, h2);
    return (mean_bits > 0x00800000u && mean_bits < 0x7F800000u) ? 1 : 0;
}

/* Branchless full 5->1 leaf: RMSNorm(+p1) + MUL + RoPE + POST_SCALE + FWHT-64 + F32/F16/K8 store! */
static __attribute__((noinline)) int qsa_m_fused_k_5to1_hadamard_leaf(
    const float *k_src_256, const float *knw_256, const float *mul_256,
    const float *rc_32, const float *rs_32,
    float eps, float p1_add, float post_scale,
    int8_t *kd_i8_256, uint16_t *sd_f16_4, uint16_t *f16_tail_dst, float *k_f32_dst) {
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_p1    = qsa_m_vsplat_f32(p1_add);
    const HVX_Vector v_invd  = Q6_V_vsplat_R(0x3B800000);
    const HVX_Vector v_eps   = qsa_m_vsplat_f32(eps);
    const HVX_Vector v_ps    = qsa_m_vsplat_f32(post_scale);

    HVX_Vector x[8];
    HVX_Vector ss0 = Q6_V_vzero(), ss1 = Q6_V_vzero();
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        x[i]     = *((const qsa_m_hvx_u_t *)(k_src_256 + (size_t)i * 32u));
        x[i + 1] = *((const qsa_m_hvx_u_t *)(k_src_256 + (size_t)(i + 1) * 32u));
        ss0 = qsa_m_vfma_sf(ss0, x[i],     x[i]);
        ss1 = qsa_m_vfma_sf(ss1, x[i + 1], x[i + 1]);
    }
    HVX_Vector v_mean = qsa_m_vfma_sf(v_eps, qsa_m_hsum_sf(qsa_m_vadd_sf(ss0, ss1)), v_invd);
    const uint32_t mean_bits = (uint32_t)Q6_R_vextract_VR(v_mean, 0);
    HVX_Vector v_irms = qsa_m_vmpy_sf(qsa_m_vrsqrt_pos_sf(v_mean), v_ps);
    __asm__ volatile("" ::: "memory"); /* Prevent hoisting knw/mul valign loads into ss0/ss1 .qf32 phase */

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        HVX_Vector w  = qsa_m_vadd_sf(*((const qsa_m_hvx_u_t *)(knw_256 + (size_t)i * 32u)), v_p1);
        HVX_Vector mv = *((const qsa_m_hvx_u_t *)(mul_256 + (size_t)i * 32u));
        x[i] = qsa_m_vmpy_sf(qsa_m_vmpy_sf(qsa_m_vmpy_sf(x[i], v_irms), w), mv);
    }

    HVX_Vector vc = *((const qsa_m_hvx_u_t *)rc_32);
    HVX_Vector vs = *((const qsa_m_hvx_u_t *)rs_32);
    HVX_Vector y0 = qsa_m_vsub_sf(qsa_m_vmpy_sf(x[0], vc), qsa_m_vmpy_sf(x[1], vs));
    HVX_Vector y1 = qsa_m_vadd_sf(qsa_m_vmpy_sf(x[1], vc), qsa_m_vmpy_sf(x[0], vs));
    x[0] = y0; x[1] = y1;

    #pragma unroll
    for (int g = 0; g < 4; g++) {
        qsa_m_fwht64_reg_pair(&x[2 * g], &x[2 * g + 1]);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        *((qsa_m_hvx_u_t *)(k_f32_dst + (size_t)i * 32u)) = x[i];
    }
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        *((qsa_m_hvx_u_t *)(f16_tail_dst + (size_t)g * 64u)) =
            Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(x[2 * g], x[2 * g + 1]));
    }
    HVX_Vector am0 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[0], v_abs_m), Q6_V_vand_VV(x[1], v_abs_m));
    HVX_Vector am1 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[2], v_abs_m), Q6_V_vand_VV(x[3], v_abs_m));
    HVX_Vector am2 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[4], v_abs_m), Q6_V_vand_VV(x[5], v_abs_m));
    HVX_Vector am3 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[6], v_abs_m), Q6_V_vand_VV(x[7], v_abs_m));
    qsa_m_hmax_4x_u32(&am0, &am1, &am2, &am3);

    HVX_Vector i0, i1, i2, i3;
    qsa_m_4g_scales_and_invs(am0, am1, am2, am3, 1.0f / 127.0f, sd_f16_4, &i0, &i1, &i2, &i3);
    HVX_Vector h0 = qsa_m_quant_i8_g64_half_v(x[0], x[1], i0);
    HVX_Vector h1 = qsa_m_quant_i8_g64_half_v(x[2], x[3], i1);
    HVX_Vector h2 = qsa_m_quant_i8_g64_half_v(x[4], x[5], i2);
    HVX_Vector h3 = qsa_m_quant_i8_g64_half_v(x[6], x[7], i3);
    *((qsa_m_hvx_u_t *)(kd_i8_256 +   0u)) = Q6_Vb_vpack_VhVh_sat(h1, h0);
    *((qsa_m_hvx_u_t *)(kd_i8_256 + 128u)) = Q6_Vb_vpack_VhVh_sat(h3, h2);
    return (mean_bits > 0x00800000u && mean_bits < 0x7F800000u) ? 1 : 0;
}

static __attribute__((noinline, unused)) int qsa_hvx_fused_k_5to1_256(
    const float *k_src_256, const float *knw_256,
    const float *mul_or_null, const float *rc_32, const float *rs_32,
    float eps, int plus_one, float post_scale, int do_hadamard,
    int8_t *kd_i8_256, uint16_t *sd_f16_4,
    uint16_t *f16_tail_or_null, float *k_f32_or_null) {
    if (!isfinite(eps) || eps < 0.0f || !isfinite(post_scale)) return 0;
    if (qsa_m_hvx_has_nonfinite_256(k_src_256)) return 0;
    if (qsa_m_hvx_has_nonfinite_256(knw_256)) return 0;
    if (mul_or_null != NULL && qsa_m_hvx_has_nonfinite_256(mul_or_null)) return 0;
    if (rc_32 != NULL && qsa_m_hvx_has_nonfinite_32(rc_32)) return 0;
    if (rs_32 != NULL && qsa_m_hvx_has_nonfinite_32(rs_32)) return 0;

    uint16_t dummy_f16[256] __attribute__((aligned(128)));
    uint16_t *tf_dst = f16_tail_or_null ? f16_tail_or_null : dummy_f16;
    const float p1_add = plus_one ? 1.0f : 0.0f;

    if (mul_or_null == NULL && !do_hadamard && k_f32_or_null == NULL &&
        rc_32 != NULL && rs_32 != NULL && kd_i8_256 != NULL && sd_f16_4 != NULL) {
        int ok = qsa_m_fused_k_norm_rope_k8_leaf(k_src_256, knw_256, rc_32, rs_32,
                                                 eps, p1_add, post_scale, kd_i8_256, sd_f16_4, tf_dst);
        if (!ok || qsa_m_sd4_has_nonfinite(sd_f16_4)) return 0;
        return 1;
    }

    float ones_mul[256] __attribute__((aligned(128)));
    float ones_rc[32]   __attribute__((aligned(128)));
    float tmp_f32[256]  __attribute__((aligned(128)));
    int8_t tmp_kd[256]  __attribute__((aligned(128)));
    uint16_t tmp_sd[4];
    uint16_t *sd_use = sd_f16_4 ? sd_f16_4 : tmp_sd;
    const float *mul_use = mul_or_null;
    if (!mul_use) {
        for (int i = 0; i < 256; i++) ones_mul[i] = 1.0f;
        mul_use = ones_mul;
    }
    const float *rc_use = rc_32, *rs_use = rs_32;
    if (!rc_use || !rs_use) {
        for (int i = 0; i < 32; i++) ones_rc[i] = 1.0f;
        rc_use = ones_rc; rs_use = qsa_m_zero_256;
    }
    int ok = 0;
    if (do_hadamard) {
        ok = qsa_m_fused_k_5to1_hadamard_leaf(k_src_256, knw_256, mul_use, rc_use, rs_use,
                                              eps, p1_add, post_scale,
                                              kd_i8_256 ? kd_i8_256 : tmp_kd,
                                              sd_use, tf_dst,
                                              k_f32_or_null ? k_f32_or_null : tmp_f32);
    } else {
        ok = qsa_m_fused_k_5to1_nohad_f32_leaf(k_src_256, knw_256, mul_use, rc_use, rs_use,
                                               eps, p1_add, post_scale,
                                               kd_i8_256 ? kd_i8_256 : tmp_kd,
                                               sd_use, tf_dst,
                                               k_f32_or_null ? k_f32_or_null : tmp_f32);
    }
    if (!ok || qsa_m_sd4_has_nonfinite(sd_use)) return 0;
    return 1;
}

/* Branchless V4 quant + store leaf (0 libm calls, 0 scalar divides, 0 spills, 0 #34016!) */
static __attribute__((noinline)) void qsa_m_fused_v4_store_256_leaf(
    const float *v_src_256, const float *vc_256,
    uint8_t *vd_128, uint16_t *sd_f16_4, uint16_t *f16_tail_dst) {
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_7p5   = Q6_V_vsplat_R(0x40F00000); /* 7.5f */
    const HVX_Vector v_0p5   = Q6_V_vsplat_R(0x3F000000); /* 0.5f */
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_15f   = Q6_V_vsplat_R(0x41700000); /* 15.0f */
    const HVX_Vector v_15i   = Q6_V_vsplat_R(15);
    const HVX_Vector v_0fb   = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_f0b   = Q6_V_vsplat_R((int32_t)0xF0F0F0F0u);

    HVX_Vector x[8], c[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        x[i] = *((const qsa_m_hvx_u_t *)(v_src_256 + (size_t)i * 32u));
        c[i] = qsa_m_vsub_sf(x[i], *((const qsa_m_hvx_u_t *)(vc_256 + (size_t)i * 32u)));
    }
    /* Store uncentered FP16 tail BEFORE quantization */
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        *((qsa_m_hvx_u_t *)(f16_tail_dst + (size_t)g * 64u)) =
            Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(x[2 * g], x[2 * g + 1]));
    }
    HVX_Vector am0 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(c[0], v_abs_m), Q6_V_vand_VV(c[1], v_abs_m));
    HVX_Vector am1 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(c[2], v_abs_m), Q6_V_vand_VV(c[3], v_abs_m));
    HVX_Vector am2 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(c[4], v_abs_m), Q6_V_vand_VV(c[5], v_abs_m));
    HVX_Vector am3 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(c[6], v_abs_m), Q6_V_vand_VV(c[7], v_abs_m));
    qsa_m_hmax_4x_u32(&am0, &am1, &am2, &am3);

    HVX_Vector iv[4];
    qsa_m_4g_scales_and_invs(am0, am1, am2, am3, 1.0f / 7.5f, sd_f16_4, &iv[0], &iv[1], &iv[2], &iv[3]);
    HVX_Vector hp[4];
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        HVX_Vector y0 = qsa_m_vfma_sf(v_7p5, c[2 * g],     iv[g]);
        HVX_Vector y1 = qsa_m_vfma_sf(v_7p5, c[2 * g + 1], iv[g]);
        y0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(y0, v_zero), y0, v_zero);
        y0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v_15f, y0),  y0, v_15f);
        y1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(y1, v_zero), y1, v_zero);
        y1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v_15f, y1),  y1, v_15f);
        HVX_Vector q0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(qsa_m_vadd_sf(y0, v_0p5)), v_zero), v_15i);
        HVX_Vector q1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(qsa_m_vadd_sf(y1, v_0p5)), v_zero), v_15i);
        hp[g] = Q6_Vh_vpack_VwVw_sat(q1, q0);
    }
    HVX_VectorPair dl = Q6_W_vdeal_VVR(Q6_Vb_vpack_VhVh_sat(hp[3], hp[2]),
                                       Q6_Vb_vpack_VhVh_sat(hp[1], hp[0]), -1);
    HVX_Vector lo_n = Q6_V_vand_VV(Q6_V_lo_W(dl), v_0fb);
    HVX_Vector hi_s = Q6_V_vand_VV(Q6_Vh_vasl_VhR(Q6_V_vand_VV(Q6_V_hi_W(dl), v_0fb), 4), v_f0b);
    *((qsa_m_hvx_u_t *)vd_128) = Q6_V_vor_VV(lo_n, hi_s);
}

/* Branchless V8 (INT8_SYM) quant + store leaf (0 libm calls, 0 scalar divides, 0 spills!) */
static __attribute__((noinline)) void qsa_m_fused_v8_store_256_leaf(
    const float *v_src_256, int8_t *vd_256, uint16_t *sd_f16_4) {
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFF);
    HVX_Vector x[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) x[i] = *((const qsa_m_hvx_u_t *)(v_src_256 + (size_t)i * 32u));
    HVX_Vector am0 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[0], v_abs_m), Q6_V_vand_VV(x[1], v_abs_m));
    HVX_Vector am1 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[2], v_abs_m), Q6_V_vand_VV(x[3], v_abs_m));
    HVX_Vector am2 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[4], v_abs_m), Q6_V_vand_VV(x[5], v_abs_m));
    HVX_Vector am3 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[6], v_abs_m), Q6_V_vand_VV(x[7], v_abs_m));
    qsa_m_hmax_4x_u32(&am0, &am1, &am2, &am3);

    HVX_Vector i0, i1, i2, i3;
    qsa_m_4g_scales_and_invs(am0, am1, am2, am3, 1.0f / 127.0f, sd_f16_4, &i0, &i1, &i2, &i3);
    HVX_Vector h0 = qsa_m_quant_i8_g64_half_v(x[0], x[1], i0);
    HVX_Vector h1 = qsa_m_quant_i8_g64_half_v(x[2], x[3], i1);
    HVX_Vector h2 = qsa_m_quant_i8_g64_half_v(x[4], x[5], i2);
    HVX_Vector h3 = qsa_m_quant_i8_g64_half_v(x[6], x[7], i3);
    *((qsa_m_hvx_u_t *)(vd_256 +   0u)) = Q6_Vb_vpack_VhVh_sat(h1, h0);
    *((qsa_m_hvx_u_t *)(vd_256 + 128u)) = Q6_Vb_vpack_VhVh_sat(h3, h2);
}

static __attribute__((noinline, unused)) int qsa_hvx_fused_v_store_256(
    const float *v_src_256, const float *vc_or_null, int is_v4,
    void *vd_out, uint16_t *sd_f16_4, uint16_t *f16_tail_or_null) {
    if (qsa_m_hvx_has_nonfinite_256(v_src_256)) return 0;
    if (is_v4 && vc_or_null != NULL && qsa_m_hvx_has_nonfinite_256(vc_or_null)) return 0;
    if (is_v4) {
        uint16_t dummy_f16[256] __attribute__((aligned(128)));
        qsa_m_fused_v4_store_256_leaf(v_src_256, vc_or_null ? vc_or_null : qsa_m_zero_256,
                                      (uint8_t *)vd_out, sd_f16_4,
                                      f16_tail_or_null ? f16_tail_or_null : dummy_f16);
    } else {
        qsa_m_fused_v8_store_256_leaf(v_src_256, (int8_t *)vd_out, sd_f16_4);
    }
    if (qsa_m_sd4_has_nonfinite(sd_f16_4)) return 0;
    return 1;
}
#endif /* __hexagon__ */

/* =========================================================================
 * Portable C11 Reference Implementations (Host-Ref + Sim Unit-Test Oracles!)
 * ========================================================================= */
static inline void qsa_m_fwht64_ref(float *x) {
    for (uint32_t len = 1u; len < 64u; len <<= 1) {
        for (uint32_t i = 0u; i < 64u; i += (len << 1)) {
            for (uint32_t j = 0u; j < len; j++) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (uint32_t i = 0u; i < 64u; i++) x[i] *= 0.125f;
}

static inline int qsa_ref_fused_k_5to1_256(
    const float *k_src_256, const float *knw_256,
    const float *mul_or_null, const float *rc_32, const float *rs_32,
    float eps, int plus_one, float post_scale, int do_hadamard,
    int8_t *kd_i8_256, uint16_t *sd_f16_4,
    uint16_t *f16_tail_or_null, float *k_f32_or_null) {
    if (!isfinite(eps) || eps < 0.0f || !isfinite(post_scale)) return 0;
    if (rc_32) { for (uint32_t i = 0u; i < 32u; i++) if (!isfinite(rc_32[i])) return 0; }
    if (rs_32) { for (uint32_t i = 0u; i < 32u; i++) if (!isfinite(rs_32[i])) return 0; }
    float buf[256];
    float ss = 0.0f;
    for (uint32_t i = 0u; i < 256u; i++) {
        if (!isfinite(k_src_256[i]) || !isfinite(knw_256[i])) return 0;
        if (mul_or_null && !isfinite(mul_or_null[i])) return 0;
        ss += k_src_256[i] * k_src_256[i];
    }
    const float mean = ss * (1.0f / 256.0f) + eps;
    if (!isfinite(ss) || !isfinite(mean) || !(mean > 0.0f)) return 0;
    float inv_rms = 1.0f / sqrtf(mean);
    if (!isfinite(inv_rms)) return 0;
    for (uint32_t i = 0u; i < 256u; i++) {
        float w = plus_one ? (1.0f + knw_256[i]) : knw_256[i];
        float y = k_src_256[i] * (inv_rms * post_scale) * w;
        if (mul_or_null) y *= mul_or_null[i];
        if (!isfinite(y)) return 0;
        buf[i] = y;
    }
    if (rc_32 && rs_32) {
        for (uint32_t i = 0u; i < 32u; i++) {
            float a = buf[i], b = buf[32u + i];
            buf[i]       = a * rc_32[i] - b * rs_32[i];
            buf[32u + i] = b * rc_32[i] + a * rs_32[i];
        }
    }
    if (do_hadamard) {
        for (uint32_t g = 0u; g < 4u; g++) qsa_m_fwht64_ref(buf + (size_t)g * 64u);
    }
    for (uint32_t i = 0u; i < 256u; i++) {
        if (!isfinite(buf[i])) return 0;
    }
    if (k_f32_or_null) memcpy(k_f32_or_null, buf, sizeof(buf));
    if (f16_tail_or_null) {
        for (uint32_t i = 0u; i < 256u; i++) f16_tail_or_null[i] = q4_f32_to_f16_bits(buf[i]);
    }
    for (uint32_t g = 0u; g < 4u; g++) {
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 64u; i++) {
            float a = fabsf(buf[g * 64u + i]);
            if (a > amax) amax = a;
        }
        const float sc_f = amax * (1.0f / 127.0f);
        if (!isfinite(sc_f) || sc_f >= 65520.0f) return 0;
        uint16_t sk16 = q4_f32_to_f16_bits(sc_f);
        if ((sk16 & 0x7C00u) == 0x7C00u) return 0;
        if (kd_i8_256 && sd_f16_4) {
            sd_f16_4[g] = sk16;
            float sk  = q4_f16_to_f32_bits(sk16);
            float inv = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                int32_t q = (int32_t)lrintf(buf[g * 64u + i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                kd_i8_256[g * 64u + i] = (int8_t)q;
            }
        }
    }
    return 1;
}

#ifndef __hexagon__
/* Host-ref verification hook for TileWeave Br=64 (O(1) gen-tagged hash union + 2-pass radix sort
 * + >=96-pool dense/sparse split + Wave-11B HMX & HVX fallback parity) — defined in qsa_attn.c. */
typedef struct {
    uint32_t n_unique_blks;
    uint32_t n_dense_pool;
    uint32_t n_sparse_pool;
    uint32_t n_cells;
    uint32_t n_kv_tiles;
    uint32_t active_qt_kt_pairs;
    uint32_t total_qt_kt_pairs;
    uint16_t gen_after;
} qsa_tw64_verify_stats_t;

int q4_qsa_tileweave64_host_verify(
    q4_engine_ctx_t *ctx, uint32_t layer_id,
    const float *pre_q, const float *pre_aux_1664,
    uint32_t pos_start, uint32_t batch_k, const int32_t *pos_3d,
    int use_hmx_sim, float *gated_all_out,
    qsa_tw64_verify_stats_t *out_stats);
#endif

#endif /* QSA_MOONSHOT_HVX_H */
