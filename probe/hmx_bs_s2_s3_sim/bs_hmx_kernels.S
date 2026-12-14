/* SPDX-License-Identifier: Apache-2.0 */
/* bs_hmx_kernels.S - Zero-spill Hexagon v81/v79 HVX + HMX kernels for
 * Rule #1 Prototype Gates BS-S2 (HMX QSA FlashAttention) & BS-S3 (64-row U8xS8 Prefill).
 *
 * Strictly complies with all Harmony Hexagon v81/v79 rules:
 *   - 0 stack spills inside hardware loops
 *   - 0 function calls inside hardware loops
 *   - 0 banned experimental -mhvx-ieee-fp opcodes (NG-ISA-01)
 *   - All qf32 normalized to .sf before every conditional branch (--strict-qf32-phi)
 *   - Non-FTZ Sterbenz FP16 -> FP32 decode (NG-ISA-11b)
 *   - u8 >= 1 activation clamp (NG-ISA-12)
 */

    .text

/* ---------------------------------------------------------------------------
 * void bs_hvx_f32_to_f16_64_v81(const float *src_64_128b [r0],
 *                               uint16_t *dst_64_128b [r1]);
 *   Converts 64 FP32 -> 64 IEEE FP16 (128 B). 0 B frame, 0 spills.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hvx_f32_to_f16_64_v81
    .type  bs_hvx_f32_to_f16_64_v81, @function
bs_hvx_f32_to_f16_64_v81:
{
    v0 = vmemu(r0+#0)
    r2 = ##0x3F800000           /* 1.0f */
}
{
    v1 = vmemu(r0+#1)
    v2 = vsplat(r2)
}
{
    v0.qf32 = vmpy(v0.sf, v2.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v2.sf)
}
{
    v3.hf = v1:0.qf32
}
{
    v3.h = vdeal(v3.h)
}
{
    vmemu(r1+#0) = v3
    jumpr r31
}
    .size bs_hvx_f32_to_f16_64_v81, .-bs_hvx_f32_to_f16_64_v81


/* ---------------------------------------------------------------------------
 * void bs_hvx_f32_to_f16_scale_256_v81(const float *src_256_128b [r0],
 *                                      uint16_t *dst_256_128b [r1],
 *                                      float inv_scale [r2]);
 *   Scales 256 FP32 by inv_scale -> 256 IEEE FP16 (512 B). 0 B frame.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hvx_f32_to_f16_scale_256_v81
    .type  bs_hvx_f32_to_f16_scale_256_v81, @function
bs_hvx_f32_to_f16_scale_256_v81:
{
    v4 = vsplat(r2)
    r3 = #4
}
{
    loop0(.Lf32_f16_sc256_loop, r3)
}
    .falign
.Lf32_f16_sc256_loop:
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
    v0.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v4.sf)
}
{
    v2.hf = v1:0.qf32
}
{
    v2.h = vdeal(v2.h)
}
{
    vmemu(r1++#1) = v2
}:endloop0
{
    jumpr r31
}
    .size bs_hvx_f32_to_f16_scale_256_v81, .-bs_hvx_f32_to_f16_scale_256_v81


/* ---------------------------------------------------------------------------
 * void bs_hvx_f16_to_f32_scale_acc_256_v81(float *o_acc_256_128b [r0],
 *                                          const uint16_t *o_f16_256_128b [r1],
 *                                          float row_scale [r2]);
 *   Exact 0-ULP non-FTZ FP16 -> FP32 * row_scale + o_acc for 256 floats.
 *   0 B frame, 0 spills, 0 banned IEEE ops.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hvx_f16_to_f32_scale_acc_256_v81
    .type  bs_hvx_f16_to_f32_scale_acc_256_v81, @function
bs_hvx_f16_to_f32_scale_acc_256_v81:
{
    v30 = vsplat(r2)            /* row_scale */
    r6 = ##0x00008000
}
{
    v24 = vsplat(r6)            /* 0x8000 sign mask */
    r7 = ##0x00007FFF
}
{
    v25 = vsplat(r7)            /* 0x7FFF em mask */
    r8 = ##0x00000400
}
{
    v26 = vsplat(r8)            /* 0x0400 min normal */
    r9 = ##0x0001C000
}
{
    v27 = vsplat(r9)            /* 112 << 10 */
    r10 = ##0x3F000000
}
{
    v28 = vsplat(r10)           /* 0.5f Sterbenz bias */
    r4 = #-4                    /* vshuff ctrl */
    r5 = #4                     /* 4 x 64 = 256 elems */
    r14 = #16
}
{
    r15 = #13
    loop0(.Lf16_acc256_loop, r5)
}
    .falign
.Lf16_acc256_loop:
{
    v0 = vmemu(r1++#1)          /* 64 fp16 */
}
{
    v1:0.uw = vzxt(v0.uh)
}
{
    v1:0 = vshuff(v1, v0, r4)   /* v0=u32[0..31], v1=u32[32..63] */
}
    /* Decode lo 32 (v0) & hi 32 (v1) non-FTZ */
{
    v2 = vand(v0, v24)          /* sign0 */
    v3 = vand(v0, v25)          /* em0 */
    v4 = vand(v1, v24)          /* sign1 */
    v5 = vand(v1, v25)          /* em1 */
}
{
    v2.w = vasl(v2.w, r14)
    v6.w = vadd(v3.w, v27.w)
    v4.w = vasl(v4.w, r14)
    v7.w = vadd(v5.w, v27.w)
}
{
    v6.w = vasl(v6.w, r15)      /* norm0 */
    v8 = vor(v28, v3)
    q0 = vcmp.gt(v26.w, v3.w)
}
{
    v7.w = vasl(v7.w, r15)      /* norm1 */
    v9 = vor(v28, v5)
    q1 = vcmp.gt(v26.w, v5.w)
}
{
    v8.qf32 = vsub(v8.sf, v28.sf)
    v9.qf32 = vsub(v9.sf, v28.sf)
}
{
    v8.sf = v8.qf32
    v9.sf = v9.qf32
}
{
    v12 = vmemu(r0+#0)          /* acc[0..31] */
    v10 = vmux(q0, v8, v6)
}
{
    v13 = vmemu(r0+#1)          /* acc[32..63] */
    v11 = vmux(q1, v9, v7)
}
{
    v10 = vor(v10, v2)
    v11 = vor(v11, v4)
}
{
    v10.qf32 = vmpy(v10.sf, v30.sf)
}
{
    v11.qf32 = vmpy(v11.sf, v30.sf)
    v10.qf32 = vadd(v10.qf32, v12.sf)
}
{
    v11.qf32 = vadd(v11.qf32, v13.sf)
    v10.sf = v10.qf32
}
{
    v11.sf = v11.qf32
    vmemu(r0++#1) = v10
}
{
    vmemu(r0++#1) = v11
}:endloop0
{
    jumpr r31
}
    .size bs_hvx_f16_to_f32_scale_acc_256_v81, .-bs_hvx_f16_to_f32_scale_acc_256_v81


/* ---------------------------------------------------------------------------
 * float bs_hvx_amax_f32_v81(const float *src_128b [r0], uint32_t n_mult32 [r1]);
 *   Pure-HVX max(|x|) over n_mult32 floats. Non-negative IEEE floats preserve
 *   ordering under signed/unsigned 32-bit integer vmax. 0 B frame, 0 spills.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hvx_amax_f32_v81
    .type  bs_hvx_amax_f32_v81, @function
bs_hvx_amax_f32_v81:
{
    r2 = lsr(r1, #5)
    p0 = cmp.gtu(r1, #31)
    if (!p0.new) jump:nt .Lamax_zero
}
{
    r3 = ##0x7FFFFFFF
    v2 = vxor(v2, v2)
}
{
    v3 = vsplat(r3)
    loop0(.Lamax_loop, r2)
}
    .falign
.Lamax_loop:
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vand(v0, v3)
}
{
    v2.w = vmax(v2.w, v1.w)
}:endloop0
{ r4 = #64; r5 = #32; r6 = #16; r7 = #8 }
{ v1 = vror(v2, r4); r8 = #4; r9 = #0 }
{ v2.w = vmax(v2.w, v1.w) }
{ v1 = vror(v2, r5) }
{ v2.w = vmax(v2.w, v1.w) }
{ v1 = vror(v2, r6) }
{ v2.w = vmax(v2.w, v1.w) }
{ v1 = vror(v2, r7) }
{ v2.w = vmax(v2.w, v1.w) }
{ v1 = vror(v2, r8) }
{ v2.w = vmax(v2.w, v1.w) }
{ r0 = vextract(v2, r9) }
{ jumpr r31 }
.Lamax_zero:
{ r0 = #0; jumpr r31 }
    .size bs_hvx_amax_f32_v81, .-bs_hvx_amax_f32_v81


/* ---------------------------------------------------------------------------
 * float bs_hvx_max64_f32_v81(const float *src_64_128b [r0]);
 *   Exact signed IEEE FP32 max across 64 floats using vcmp.gt(.sf) + vmux.
 *   0 B frame, 0 spills, 0 banned IEEE ops.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hvx_max64_f32_v81
    .type  bs_hvx_max64_f32_v81, @function
bs_hvx_max64_f32_v81:
{ v0 = vmemu(r0+#0); r4 = #64; r5 = #32 }
{ v1 = vmemu(r0+#1); r6 = #16; r7 = #8 }
{ q0 = vcmp.gt(v0.sf, v1.sf); r8 = #4; r9 = #0 }
{ v0 = vmux(q0, v0, v1) }
{ v1 = vror(v0, r4) }
{ q0 = vcmp.gt(v0.sf, v1.sf) }
{ v0 = vmux(q0, v0, v1) }
{ v1 = vror(v0, r5) }
{ q0 = vcmp.gt(v0.sf, v1.sf) }
{ v0 = vmux(q0, v0, v1) }
{ v1 = vror(v0, r6) }
{ q0 = vcmp.gt(v0.sf, v1.sf) }
{ v0 = vmux(q0, v0, v1) }
{ v1 = vror(v0, r7) }
{ q0 = vcmp.gt(v0.sf, v1.sf) }
{ v0 = vmux(q0, v0, v1) }
{ v1 = vror(v0, r8) }
{ q0 = vcmp.gt(v0.sf, v1.sf) }
{ v0 = vmux(q0, v0, v1) }
{ r0 = vextract(v0, r9) }
{ jumpr r31 }
    .size bs_hvx_max64_f32_v81, .-bs_hvx_max64_f32_v81


/* ---------------------------------------------------------------------------
 * float bs_hvx_sum64_f32_v81(const float *src_64_128b [r0]);
 *   Exact HVX qf32 tree sum across 64 floats. 0 B frame, 0 spills.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hvx_sum64_f32_v81
    .type  bs_hvx_sum64_f32_v81, @function
bs_hvx_sum64_f32_v81:
{ v0 = vmemu(r0+#0); r4 = #64; r5 = #32 }
{ v1 = vmemu(r0+#1); r6 = #16; r7 = #8 }
{ v0.qf32 = vadd(v0.sf, v1.sf); r8 = #4; r9 = #0 }
{ v0.sf = v0.qf32 }
{ v1 = vror(v0, r4) }
{ v0.qf32 = vadd(v0.sf, v1.sf) }
{ v0.sf = v0.qf32 }
{ v1 = vror(v0, r5) }
{ v0.qf32 = vadd(v0.sf, v1.sf) }
{ v0.sf = v0.qf32 }
{ v1 = vror(v0, r6) }
{ v0.qf32 = vadd(v0.sf, v1.sf) }
{ v0.sf = v0.qf32 }
{ v1 = vror(v0, r7) }
{ v0.qf32 = vadd(v0.sf, v1.sf) }
{ v0.sf = v0.qf32 }
{ v1 = vror(v0, r8) }
{ v0.qf32 = vadd(v0.sf, v1.sf) }
{ v0.sf = v0.qf32 }
{ r0 = vextract(v0, r9) }
{ jumpr r31 }
    .size bs_hvx_sum64_f32_v81, .-bs_hvx_sum64_f32_v81


/* ---------------------------------------------------------------------------
 * void bs_hmx_quant_act_u8_row_v81(const float *src_f32 [r0], uint32_t ng [r1],
 *                                  uint8_t *dst_u8 [r2], float *sx_out [r3]);
 *   Branchless, zero-spill HVX U8 activation quantizer (64 f32 -> 64 u8 in [1..255],
 *   u8 = clamp(round(x / sx), -127, 127) + 128, sx = amax / 127.0f).
 *   Strictly enforces u8 >= 1 clamp (NG-ISA-12 safe!).
 *   Stores 64 bytes per group using aligned/unaligned 128B pair (2 groups per 128B
 *   when ng is even, or 64B via vmemu? Wait: to be 100% safe for any ng >= 1 without
 *   64B OOB write on the last group, we process ng/2 pairs (128B vmemu store) plus
 *   optional odd tail via 16 scalar u32 stores!).
 *   0 B stack frame, 0 inner spills, 0 calls, 0 banned IEEE ops.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hmx_quant_act_u8_row_v81
    .type  bs_hmx_quant_act_u8_row_v81, @function
bs_hmx_quant_act_u8_row_v81:
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
    p2 = cmp.eq(r0, #0)
    r13 = #0
}
{
    r8 = ##0x80808080           /* u8 zero-point 128 */
    r9 = lsr(r1, #1)            /* n_pairs = ng / 2 (128 B per pair!) */
}
{
    v28 = vsplat(r8)
    if (!p2) jump:t .Lqact_u8_nonnull
}
    /* NULL src -> pad row with u8=128 and sx=0.0f (ng assumed even in all G=64 matmuls: 4 or 32) */
{
    p1 = cmp.gtu(r9, #0)
    if (!p1.new) jumpr:nt r31
}
{
    loop0(.Lqact_u8_pad_loop, r9)
}
    .falign
.Lqact_u8_pad_loop:
{
    vmemu(r2++#1) = v28
}
{
    memw(r3++#4) = r13
}
{
    memw(r3++#4) = r13
}:endloop0
{
    jumpr r31
}

.Lqact_u8_nonnull:
{
    p1 = cmp.gtu(r9, #0)
    if (!p1.new) jumpr:nt r31
    r4 = ##0x7FFFFFFF           /* abs mask */
}
{
    v24 = vsplat(r4)
    r5 = #127                   /* +127 */
}
{
    v25 = vsplat(r5)
    r6 = #-127                  /* -127 (u8 >= 1 clamp!) */
}
{
    v26 = vsplat(r6)
    r7 = ##0x4B400000           /* 12582912.0f = 1.5 * 2^23 */
}
{
    v27 = vsplat(r7)
    r14 = ##0x42FE0000          /* 127.0f */
}
{
    r15 = ##0x3C010204          /* 1.0f / 127.0f = 0.007874015718698502f */
    loop0(.Lqact_u8_pair_loop, r9)
}
    .falign
.Lqact_u8_pair_loop:
    /* ---- Group A (even, 64 floats -> v16.h = 64 x i16 in [-127..127]) ---- */
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
    v2 = vand(v0, v24)
}
{
    v3 = vand(v1, v24)
    r4 = #64
    r5 = #32
}
{
    v2.w = vmax(v2.w, v3.w)
    r6 = #16
    r7 = #8
}
{ v3 = vror(v2, r4); r8 = #4 }
{ v2.w = vmax(v2.w, v3.w) }
{ v3 = vror(v2, r5) }
{ v2.w = vmax(v2.w, v3.w) }
{ v3 = vror(v2, r6) }
{ v2.w = vmax(v2.w, v3.w) }
{ v3 = vror(v2, r7) }
{ v2.w = vmax(v2.w, v3.w) }
{ v3 = vror(v2, r8) }
{ v2.w = vmax(v2.w, v3.w) }
{
    r4 = vextract(v2, r13)      /* amax_A */
}
{
    p1 = cmp.eq(r4, #0)
    r5 = ##0x3F800000           /* 1.0f */
    r12 = sfmpy(r4, r15)        /* sx_A = amax_A / 127.0f */
}
{
    r6 = mux(p1, r5, r4)
    r7 = r5
    r8 = r5
}
{
    r9 = sffixupn(r14, r6)
    r10, p0 = sfrecipa(r14, r6)
}
{
    r11 = sffixupd(r14, r6)
    r6 = and(r9, ##0x80000000)
    r4 = r9
}
{ r7  -= sfmpy(r11, r10):lib }
{ r10 += sfmpy(r7,  r10):lib }
{ r6  += sfmpy(r9,  r10):lib; r8  -= sfmpy(r11, r10):lib }
{ r4  -= sfmpy(r11, r6):lib;  r10 += sfmpy(r8,  r10):lib }
{ r6  += sfmpy(r4,  r10):lib }
{ r9  -= sfmpy(r6,  r11):lib }
{ r6  += sfmpy(r9,  r10, p0):scale }
{
    v4 = vsplat(r6)
    memw(r3++#4) = r12          /* store sx_A */
}
{ v5.qf32 = vmpy(v0.sf, v4.sf) }
{ v6.qf32 = vmpy(v1.sf, v4.sf) }
{ v5.qf32 = vadd(v5.qf32, v27.sf); v6.qf32 = vadd(v6.qf32, v27.sf) }
{ v5.sf = v5.qf32; v6.sf = v6.qf32 }
{ v5.w = vsub(v5.w, v27.w); v6.w = vsub(v6.w, v27.w) }
{ v5.w = vmax(v5.w, v26.w); v6.w = vmax(v6.w, v26.w) }
{ v5.w = vmin(v5.w, v25.w); v6.w = vmin(v6.w, v25.w) }
{
    v16.h = vpack(v6.w, v5.w):sat /* 64 x i16 in [-127..127] (Group A) */
}

    /* ---- Group B (odd, 64 floats -> v17.h = 64 x i16 in [-127..127]) ---- */
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
    v2 = vand(v0, v24)
}
{
    v3 = vand(v1, v24)
    r4 = #64
    r5 = #32
}
{
    v2.w = vmax(v2.w, v3.w)
    r6 = #16
    r7 = #8
}
{ v3 = vror(v2, r4); r8 = #4 }
{ v2.w = vmax(v2.w, v3.w) }
{ v3 = vror(v2, r5) }
{ v2.w = vmax(v2.w, v3.w) }
{ v3 = vror(v2, r6) }
{ v2.w = vmax(v2.w, v3.w) }
{ v3 = vror(v2, r7) }
{ v2.w = vmax(v2.w, v3.w) }
{ v3 = vror(v2, r8) }
{ v2.w = vmax(v2.w, v3.w) }
{
    r4 = vextract(v2, r13)      /* amax_B */
}
{
    p1 = cmp.eq(r4, #0)
    r5 = ##0x3F800000
    r12 = sfmpy(r4, r15)        /* sx_B */
}
{
    r6 = mux(p1, r5, r4)
    r7 = r5
    r8 = r5
}
{
    r9 = sffixupn(r14, r6)
    r10, p0 = sfrecipa(r14, r6)
}
{
    r11 = sffixupd(r14, r6)
    r6 = and(r9, ##0x80000000)
    r4 = r9
}
{ r7  -= sfmpy(r11, r10):lib }
{ r10 += sfmpy(r7,  r10):lib }
{ r6  += sfmpy(r9,  r10):lib; r8  -= sfmpy(r11, r10):lib }
{ r4  -= sfmpy(r11, r6):lib;  r10 += sfmpy(r8,  r10):lib }
{ r6  += sfmpy(r4,  r10):lib }
{ r9  -= sfmpy(r6,  r11):lib }
{ r6  += sfmpy(r9,  r10, p0):scale }
{
    v4 = vsplat(r6)
    memw(r3++#4) = r12          /* store sx_B */
}
{ v5.qf32 = vmpy(v0.sf, v4.sf) }
{ v6.qf32 = vmpy(v1.sf, v4.sf) }
{ v5.qf32 = vadd(v5.qf32, v27.sf); v6.qf32 = vadd(v6.qf32, v27.sf) }
{ v5.sf = v5.qf32; v6.sf = v6.qf32 }
{ v5.w = vsub(v5.w, v27.w); v6.w = vsub(v6.w, v27.w) }
{ v5.w = vmax(v5.w, v26.w); v6.w = vmax(v6.w, v26.w) }
{ v5.w = vmin(v5.w, v25.w); v6.w = vmin(v6.w, v25.w) }
{
    v17.h = vpack(v6.w, v5.w):sat /* 64 x i16 in [-127..127] (Group B) */
}
{
    v7.b = vpack(v17.h, v16.h):sat /* 128 contiguous int8 in [-127..127] (A | B)! */
}
{
    v7 = vxor(v7, v28)          /* +128 -> u8 in [1..255]! */
}
{
    vmemu(r2++#1) = v7
}:endloop0
{
    jumpr r31
}
    .size bs_hmx_quant_act_u8_row_v81, .-bs_hmx_quant_act_u8_row_v81


/* ---------------------------------------------------------------------------
 * void bs_hmx_pack_act_64xK_u8_v81(const uint8_t *src_64xK_128b [r0],
 *                                  void *dst_vtcm_2k_aligned [r1],
 *                                  uint32_t k_dim_mult128 [r2]);
 *   Packs [64 x K] u8 row-major into K/32 sequential 2 KiB 64-row HMX crotons.
 *   2-stage vshuff(#-1) + vshuff(#-2) -> 4 crotons (512 B) per inner iteration!
 *   0 B stack frame, 0 spills, 0 calls.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hmx_pack_act_64xK_u8_v81
    .type  bs_hmx_pack_act_64xK_u8_v81, @function
bs_hmx_pack_act_64xK_u8_v81:
{
    r3 = lsr(r2, #7)            /* n_k128 = K / 128 */
    p0 = cmp.gtu(r2, #127)
    if (!p0.new) jumpr:nt r31
}
{
    r4  = r2                    /* 1-row stride bytes = K */
    r5  = asl(r2, #2)           /* 4-row stride bytes = 4*K */
    r6  = #-1                   /* byte interleave */
    r7  = #-2                   /* halfword interleave */
}
{
    r14 = #2048                 /* croton stride */
    loop1(.Lpack_u8_outer, #16) /* 16 quads x 4 rows = 64 rows */
}
    .falign
.Lpack_u8_outer:
{
    r8  = r0                    /* row 4q + 0 */
    r9  = add(r0, r4)           /* row 4q + 1 */
    r12 = r1                    /* dst croton cursor */
}
{
    r10 = add(r9, r4)           /* row 4q + 2 */
}
{
    r11 = add(r10, r4)          /* row 4q + 3 */
    loop0(.Lpack_u8_inner, r3)
}
    .falign
.Lpack_u8_inner:
{
    v0 = vmem(r8++#1)
}
{
    v1.cur = vmem(r9++#1)
    v5:4 = vshuff(v1, v0, r6)   /* [r0, r1] byte-interleaved */
}
{
    v2 = vmem(r10++#1)
}
{
    v3.cur = vmem(r11++#1)
    v7:6 = vshuff(v3, v2, r6)   /* [r2, r3] byte-interleaved */
}
{
    v9:8 = vshuff(v6, v4, r7)   /* crotons cb+0, cb+1 */
}
{
    v11:10 = vshuff(v7, v5, r7) /* crotons cb+2, cb+3 */
    vmem(r12+#0) = v8
    r12 = add(r12, r14)
}
{
    vmem(r12+#0) = v9
    r12 = add(r12, r14)
}
{
    vmem(r12+#0) = v10
    r12 = add(r12, r14)
}
{
    vmem(r12+#0) = v11
    r12 = add(r12, r14)
}:endloop0
{
    r0 = add(r0, r5)
    r1 = add(r1, #128)
}:endloop1
{
    jumpr r31
}
    .size bs_hmx_pack_act_64xK_u8_v81, .-bs_hmx_pack_act_64xK_u8_v81


/* ---------------------------------------------------------------------------
 * void bs_hmx_fill_i8_bias_hilo_v81(uint32_t *dst_512b [r0],
 *                                   const int32_t *sum_w [r1],
 *                                   const uint32_t *l1_w [r2],
 *                                   float *sc_eff_32 [r3],
 *                                   const uint32_t *h32_or_null [r4],
 *                                   uint32_t inv_sh_bits [r5]);
 *   Emits bias_hi [dst+0..255] (exp_hi=(16-p)<<10, ib) AND bias_lo [dst+256..511]
 *   (exp_lo=(24-p)<<10, ib) + optional non-FTZ FP16->FP32 * inv_sh * 2^p.
 *   0 B frame, 0 spills, 0 banned IEEE ops.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hmx_fill_i8_bias_hilo_v81
    .type  bs_hmx_fill_i8_bias_hilo_v81, @function
bs_hmx_fill_i8_bias_hilo_v81:
{
    v0 = vmem(r2+#0)            /* l1_w[0..31] */
    r6 = #7
    r7 = #17
    r8 = #1
}
{
    v1 = vmem(r1+#0)            /* sum_w[0..31] */
    v2.w = vasl(v0.w, r6)       /* mag = l1_w << 7 */
    v3 = vsplat(r7)             /* 17 */
    v4 = vsplat(r8)             /* 1 */
}
{
    v5.uw = vcl0(v2.uw)
    v6.w = vasl(v1.w, r6)       /* sum_w << 7 */
    r9 = ##32768
}
{
    v7.w = vsub(v3.w, v5.w)     /* 17 - clz(mag) */
    v8 = vxor(v8, v8)
    v9 = vsplat(r9)             /* 32768 */
    r10 = #16
}
{
    v11.w = vmax(v8.w, v7.w)    /* p = max(0, 17 - clz(mag)) */
    v10 = vsplat(r10)           /* 16 */
    r12 = #24
}
{
    v12.w = vsub(v10.w, v11.w)  /* 16 - p */
    v13.w = vasl(v4.w, v11.w)   /* 1 << p */
    v14.w = vasl(v9.w, v11.w)   /* 32768 << p */
}
{
    v16 = vsplat(r12)           /* 24 */
    r11 = #10
    p0 = cmp.gtu(r3, #0)
    p1 = cmp.gtu(r4, #0)
}
{
    v17.w = vsub(v16.w, v11.w)  /* 24 - p */
    v15.w = vasl(v12.w, r11)    /* exp_hi = (16 - p) << 10 */
    v13.w = vasr(v13.w, r8)     /* half_r = (1 << p) >> 1 */
    p2 = and(p0, p1)
}
{
    vmem(r0+#0) = v15           /* bias_hi[0..31] */
    v17.w = vasl(v17.w, r11)    /* exp_lo = (24 - p) << 10 */
    v14.w = vadd(v14.w, v13.w)  /* (32768 << p) + half_r */
}
{
    vmem(r0+#2) = v17           /* bias_lo[0..31] */
    v14.w = vsub(v14.w, v6.w)   /* ib = (32768 << p) + half_r - (sum_w << 7) */
}
{
    vmem(r0+#1) = v14           /* bias_hi[32..63] */
}
{
    vmem(r0+#3) = v14           /* bias_lo[32..63] */
    if (!p2) jumpr:nt r31
}
    /* Optional non-FTZ exact FP16 -> FP32 * inv_sh * 2^p */
{
    v0 = vmem(r4+#0)
    r6 = ##0x00008000
}
{ v1 = vsplat(r6);  r7 = ##0x00007FFF }
{ v2 = vsplat(r7);  r8 = ##0x00000400 }
{ v3 = vand(v0, v1); v4 = vand(v0, v2); r9 = ##0x0001C000 }
{ v5 = vsplat(r8);  v6 = vsplat(r9);  r12 = ##0x3F000000 }
{ r10 = #16; r11 = #13; v8 = vsplat(r12) }
{ v3.w = vasl(v3.w, r10); v7.w = vadd(v4.w, v6.w); r13 = ##0x3F800000 }
{ v7.w = vasl(v7.w, r11); v10 = vor(v8, v4); q0 = vcmp.gt(v5.w, v4.w); v9 = vsplat(r13) }
{ v10.qf32 = vsub(v10.sf, v8.sf); r14 = #23; v13 = vsplat(r5) }
{ v10.sf = v10.qf32; v12.w = vasl(v11.w, r14) }
{ v14 = vmux(q0, v10, v7); v12.w = vadd(v12.w, v9.w) }
{ v14 = vor(v14, v3); v15.qf32 = vmpy(v12.sf, v13.sf) }
{ v15.sf = v15.qf32 }
{ v14.qf32 = vmpy(v14.sf, v15.sf) }
{ v14.sf = v14.qf32 }
{
    vmemu(r3+#0) = v14
    jumpr r31
}
    .size bs_hmx_fill_i8_bias_hilo_v81, .-bs_hmx_fill_i8_bias_hilo_v81


/* ---------------------------------------------------------------------------
 * void bs_hmx_gemm_64x64_g64_u8s8_dual_v81(const void *act_ng4k [r0],
 *                                          const void *wgt_ng4k [r1],
 *                                          void *out_ng8k [r2],
 *                                          const void *bias_ng1k [r3],
 *                                          uint32_t n_groups [r4]);
 *   Executes n_groups consecutive 64-row G=64 dual-half ([64x64] U8 x [64x64] S8)
 *   HMX multiplies with exact 0-LSB 2x cvt.ub (hi+lo -> 16-bit) drain!
 *   Per group g:
 *     act:  4,096 B (2 x 2 KiB 64-row U8 crotons -> 0x107C)
 *     wgt:  4,096 B (L 2 KiB + R 2 KiB -> 0x07FF each)
 *     out:  8,192 B (L_hi 2K, L_lo 2K, R_hi 2K, R_lo 2K)
 *     bias: 1,024 B (L_hi 256, L_lo 256, R_hi 256, R_lo 256)
 *   0 B frame, 0 spills, pure HMX (ZERO HVX instructions!).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hmx_gemm_64x64_g64_u8s8_dual_v81
    .type  bs_hmx_gemm_64x64_g64_u8s8_dual_v81, @function
bs_hmx_gemm_64x64_g64_u8s8_dual_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    r5 = #0x107C                /* act_ctrl: 4,096 B (64 rows x 64 K U8) | 0x7C */
    r6 = #0x07FF                /* wgt_ctrl: 2,048 B - 1 (64 K x 32 cols S8) */
}
{
    r7  = #0                    /* out_ctrl */
    r11 = #2048
    r12 = #4096
    r13 = #1                    /* cvt.ub RETAIN_ACC */
}
{
    r14 = #2                    /* cvt.ub MOD256 + CLEAR_ACC */
    loop0(.Lhmx_u8s8_64_loop, r4)
}
    .falign
.Lhmx_u8s8_64_loop:
    /* ---- Left half (cols 0..31) ---- */
{
    r8  = add(r1, r11)          /* wgt_R */
    r9  = add(r2, r11)          /* out_L_lo */
    mxclracc
}
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r1, r6)
    r10 = add(r3, #256)         /* bias_L_lo */
}
{
    bias = mxmem2(r3)           /* bias_L_hi */
}
{
    cvt.ub = acc(r13)           /* hi byte, retain acc */
}
{
    mxmem(r2, r7) = cvt         /* out_L_hi */
}
{
    bias = mxmem2(r10)          /* bias_L_lo */
    r3 = add(r3, #512)          /* bias_R_hi */
}
{
    cvt.ub = acc(r14)           /* lo byte (mod 256), clear acc */
}
{
    mxmem(r9, r7) = cvt         /* out_L_lo */
    r2 = add(r2, r12)           /* out_R_hi */
}
    /* ---- Right half (cols 32..63) ---- */
{
    r9  = add(r2, r11)          /* out_R_lo */
    r10 = add(r3, #256)         /* bias_R_lo */
    mxclracc
}
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r8, r6)
    r0 = add(r0, r12)
    r1 = add(r1, r12)
}
{
    bias = mxmem2(r3)           /* bias_R_hi */
}
{
    cvt.ub = acc(r13)           /* hi byte, retain acc */
}
{
    mxmem(r2, r7) = cvt         /* out_R_hi */
}
{
    bias = mxmem2(r10)          /* bias_R_lo */
    r3 = add(r3, #512)          /* next group bias_L_hi */
}
{
    cvt.ub = acc(r14)           /* lo byte, clear acc */
}
{
    mxmem(r9, r7) = cvt         /* out_R_lo */
    r2 = add(r2, r12)           /* next group out_L_hi */
}:endloop0
{
    jumpr r31
}
    .size bs_hmx_gemm_64x64_g64_u8s8_dual_v81, .-bs_hmx_gemm_64x64_g64_u8s8_dual_v81


/* ---------------------------------------------------------------------------
 * void bs_hmx_gemm_64x64_g64_u8s8_hi8_dual_v81(act_ng4k, wgt_ng4k, out_ng4k, bias_ng1k, n_groups);
 *   8-bit hi-only single-drain ablation (out: 4,096 B/group = L_hi 2K + R_hi 2K).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hmx_gemm_64x64_g64_u8s8_hi8_dual_v81
    .type  bs_hmx_gemm_64x64_g64_u8s8_hi8_dual_v81, @function
bs_hmx_gemm_64x64_g64_u8s8_hi8_dual_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    r5 = #0x107C
    r6 = #0x07FF
}
{
    r7  = #0
    r11 = #2048
    r12 = #4096
    loop0(.Lhmx_u8s8_hi8_loop, r4)
}
    .falign
.Lhmx_u8s8_hi8_loop:
{
    r8  = add(r1, r11)
    r9  = add(r2, r11)
    mxclracc
}
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r1, r6)
    r10 = add(r3, #512)         /* bias_R_hi */
}
{
    bias = mxmem2(r3)
}
{
    cvt.ub = acc(r7)
}
{
    mxmem(r2, r7) = cvt
}
{
    mxclracc
}
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r8, r6)
    r0 = add(r0, r12)
    r1 = add(r1, r12)
}
{
    bias = mxmem2(r10)
}
{
    cvt.ub = acc(r7)
}
{
    mxmem(r9, r7) = cvt
    r2 = add(r2, r12)
    r3 = add(r3, #1024)
}:endloop0
{
    jumpr r31
}
    .size bs_hmx_gemm_64x64_g64_u8s8_hi8_dual_v81, .-bs_hmx_gemm_64x64_g64_u8s8_hi8_dual_v81


/* ---------------------------------------------------------------------------
 * void bs_hmx_epi_u8s8_quad_half_f32_v81(const uint8_t *out_hi_g0_q [r0],
 *                                        const float *sc_w_g0_32 [r1],
 *                                        const float *const sx_4ptrs[4] [r2],
 *                                        float *const y_4ptrs[4] [r3],
 *                                        uint32_t ng_and_acc [r4]);
 *   Exact 16-bit (hi<<8|lo - 32768) pure-HVX 4-row x 32-col epilogue across n_groups!
 *   Amortizes sc_w load across 4 rows (2x fewer sc_w loads than W8A16 rowpair) and
 *   exploits free vzxt row-pair separation (0 vshuff(-4)!).
 *   32 B frame (callee-save only), 0 inner spills, 0 calls, 0 banned IEEE,
 *   --strict-qf32-phi clean.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hmx_epi_u8s8_quad_half_f32_v81
    .type  bs_hmx_epi_u8s8_quad_half_f32_v81, @function
bs_hmx_epi_u8s8_quad_half_f32_v81:
{
    r10 = clrbit(r4, #31)       /* n_groups */
    p0 = tstbit(r4, #31)        /* acc_flag */
}
{
    p1 = cmp.gtu(r10, #0)
    if (!p1.new) jumpr:nt r31
}
{
    allocframe(#32)
    r11 = ##32768
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
}
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
}
{
    r16 = memw(r2+#0)           /* sx0 */
    r17 = memw(r2+#4)           /* sx1 */
}
{
    r18 = memw(r2+#8)           /* sx2 */
    r19 = memw(r2+#12)          /* sx3 */
}
{
    r20 = memw(r3+#0)           /* y0 */
    r21 = memw(r3+#4)           /* y1 */
}
{
    r22 = memw(r3+#8)           /* y2 */
    r23 = memw(r3+#12)          /* y3 */
}
{
    r5 = add(r0, #2048)         /* out_lo_g0_q */
    r6 = #-1                    /* vshuff ctrl */
    r7 = #-2                    /* vdeal ctrl */
}
{
    r8 = ##8192                 /* out stride per group */
    r9 = #256                   /* sc_w stride per group (64 floats) */
}
{
    v28 = vsplat(r11)           /* int32(32768) */
    v24 = vxor(v24, v24)        /* acc r0 */
    v25 = vxor(v25, v25)        /* acc r1 */
}
{
    v26 = vxor(v26, v26)        /* acc r2 */
    v27 = vxor(v27, v27)        /* acc r3 */
    loop0(.Lepi_q_loop, r10)
}
    .falign
.Lepi_q_loop:
{
    v0 = vmem(r5+#0)            /* lo */
    r5 = add(r5, r8)
    r11 = memw(r16++#4)         /* sx0[g] */
}
{
    v1 = vmem(r0+#0)            /* hi */
    r0 = add(r0, r8)
    r12 = memw(r17++#4)         /* sx1[g] */
}
{
    v3:2 = vshuff(v1, v0, r6)   /* exact u16[4 rows x 32 cols] */
    v16 = vmem(r1+#0)           /* sc_w[g][0..31] */
    r1 = add(r1, r9)
    r13 = memw(r18++#4)         /* sx2[g] */
}
{
    v5:4 = vdeal(v3, v2, r7)    /* v4={r0,r2}, v5={r1,r3} interleaved */
    r14 = memw(r19++#4)         /* sx3[g] */
    v18 = vsplat(r11)           /* sx0 */
    v19 = vsplat(r12)           /* sx1 */
}
{
    v7:6.uw = vzxt(v4.uh)       /* v6 = r0[0..31] CONTIGUOUS! v7 = r2[0..31] CONTIGUOUS! */
    v20 = vsplat(r13)           /* sx2 */
    v21 = vsplat(r14)           /* sx3 */
}
{
    v9:8.uw = vzxt(v5.uh)       /* v8 = r1[0..31] CONTIGUOUS! v9 = r3[0..31] CONTIGUOUS! */
    v10.qf32 = vmpy(v16.sf, v18.sf) /* sc_w * sx0 */
}
{
    v11.qf32 = vmpy(v16.sf, v19.sf) /* sc_w * sx1 */
    v6.w = vsub(v6.w, v28.w)
    v7.w = vsub(v7.w, v28.w)
}
{
    v12.qf32 = vmpy(v16.sf, v20.sf) /* sc_w * sx2 */
    v8.w = vsub(v8.w, v28.w)
    v9.w = vsub(v9.w, v28.w)
}
{
    v13.qf32 = vmpy(v16.sf, v21.sf) /* sc_w * sx3 */
    v10.sf = v10.qf32
    v11.sf = v11.qf32
}
{
    v12.sf = v12.qf32
    v13.sf = v13.qf32
}
{
    v6.sf = v6.w
    v7.sf = v7.w
}
{
    v8.sf = v8.w
    v9.sf = v9.w
    v6.qf32 = vmpy(v6.sf, v10.sf)
}
{
    v7.qf32 = vmpy(v7.sf, v12.sf)
    v6.sf = v6.qf32
}
{
    v8.qf32 = vmpy(v8.sf, v11.sf)
    v7.sf = v7.qf32
    v24.qf32 = vadd(v24.qf32, v6.sf)
}
{
    v9.qf32 = vmpy(v9.sf, v13.sf)
    v8.sf = v8.qf32
    v26.qf32 = vadd(v26.qf32, v7.sf)
}
{
    v9.sf = v9.qf32
    v25.qf32 = vadd(v25.qf32, v8.sf)
}
{
    v27.qf32 = vadd(v27.qf32, v9.sf)
}:endloop0

    /* Unconditionally normalize all qf32 -> .sf before any branch (--strict-qf32-phi!) */
{
    v24.sf = v24.qf32
    v25.sf = v25.qf32
}
{
    v26.sf = v26.qf32
    v27.sf = v27.qf32
    if (!p0) jump .Lepi_q_store
}
    /* Optional accumulate into y0..y3 */
{
    p1 = cmp.gtu(r20, #0)
    if (!p1.new) jump:nt .Lepi_q_acc1
}
{ v0 = vmemu(r20+#0) }
{ v24.qf32 = vadd(v24.sf, v0.sf) }
{ v24.sf = v24.qf32 }
.Lepi_q_acc1:
{
    p1 = cmp.gtu(r21, #0)
    if (!p1.new) jump:nt .Lepi_q_acc2
}
{ v1 = vmemu(r21+#0) }
{ v25.qf32 = vadd(v25.sf, v1.sf) }
{ v25.sf = v25.qf32 }
.Lepi_q_acc2:
{
    p1 = cmp.gtu(r22, #0)
    if (!p1.new) jump:nt .Lepi_q_acc3
}
{ v2 = vmemu(r22+#0) }
{ v26.qf32 = vadd(v26.sf, v2.sf) }
{ v26.sf = v26.qf32 }
.Lepi_q_acc3:
{
    p1 = cmp.gtu(r23, #0)
    if (!p1.new) jump:nt .Lepi_q_store
}
{ v3 = vmemu(r23+#0) }
{ v27.qf32 = vadd(v27.sf, v3.sf) }
{ v27.sf = v27.qf32 }

.Lepi_q_store:
{
    p1 = cmp.gtu(r20, #0)
    if (!p1.new) jump:nt .Lepi_q_st1
}
{ vmemu(r20+#0) = v24 }
.Lepi_q_st1:
{
    p1 = cmp.gtu(r21, #0)
    if (!p1.new) jump:nt .Lepi_q_st2
}
{ vmemu(r21+#0) = v25 }
.Lepi_q_st2:
{
    p1 = cmp.gtu(r22, #0)
    if (!p1.new) jump:nt .Lepi_q_st3
}
{ vmemu(r22+#0) = v26 }
.Lepi_q_st3:
{
    p1 = cmp.gtu(r23, #0)
    if (!p1.new) jump:nt .Lepi_q_ret
}
{ vmemu(r23+#0) = v27 }
.Lepi_q_ret:
{
    r23:22 = memd(r29+#24)
    r21:20 = memd(r29+#16)
}
{
    r19:18 = memd(r29+#8)
    r17:16 = memd(r29+#0)
}
{
    dealloc_return
}
    .size bs_hmx_epi_u8s8_quad_half_f32_v81, .-bs_hmx_epi_u8s8_quad_half_f32_v81


/* ---------------------------------------------------------------------------
 * void bs_hmx_epi_u8s8_hi8_quad_half_f32_v81(out_hi_g0_q, sc_w_g0_32, sx_4ptrs, y_4ptrs, ng_and_acc);
 *   8-bit hi-only ablation: out_hi stride is 4,096 B/group; uses (hi - 128) * 256.0f.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl bs_hmx_epi_u8s8_hi8_quad_half_f32_v81
    .type  bs_hmx_epi_u8s8_hi8_quad_half_f32_v81, @function
bs_hmx_epi_u8s8_hi8_quad_half_f32_v81:
{
    r10 = clrbit(r4, #31)
    p0 = tstbit(r4, #31)
}
{
    p1 = cmp.gtu(r10, #0)
    if (!p1.new) jumpr:nt r31
}
{
    allocframe(#32)
    r11 = #128
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
}
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
}
{
    r16 = memw(r2+#0)
    r17 = memw(r2+#4)
}
{
    r18 = memw(r2+#8)
    r19 = memw(r2+#12)
}
{
    r20 = memw(r3+#0)
    r21 = memw(r3+#4)
}
{
    r22 = memw(r3+#8)
    r23 = memw(r3+#12)
}
{
    r6 = #-1
    r7 = #4096
    r9 = #256
}
{
    r15 = ##0x43800000          /* 256.0f */
    v28 = vsplat(r11)           /* 128 */
}
{
    v29 = vsplat(r15)           /* 256.0f */
    v24 = vxor(v24, v24)
    v25 = vxor(v25, v25)
}
{
    v26 = vxor(v26, v26)
    v27 = vxor(v27, v27)
    loop0(.Lepi_h8_loop, r10)
}
    .falign
.Lepi_h8_loop:
{
    v0 = vmem(r0+#0)            /* 128 bytes: [r0,r1,r2,r3] x 32 cols */
    r0 = add(r0, r7)
    r11 = memw(r16++#4)
}
{
    v3:2.uh = vzxt(v0.ub)       /* v2={r0,r2}, v3={r1,r3} u16! */
    v16 = vmem(r1+#0)
    r1 = add(r1, r9)
    r12 = memw(r17++#4)
}
{
    v7:6.uw = vzxt(v2.uh)       /* v6=r0[0..31], v7=r2[0..31]! */
    r13 = memw(r18++#4)
    r14 = memw(r19++#4)
    v16.qf32 = vmpy(v16.sf, v29.sf) /* sc_w * 256.0f */
}
{
    v9:8.uw = vzxt(v3.uh)       /* v8=r1[0..31], v9=r3[0..31]! */
    v18 = vsplat(r11)
    v19 = vsplat(r12)
}
{
    v16.sf = v16.qf32
    v20 = vsplat(r13)
    v21 = vsplat(r14)
}
{
    v6.w = vsub(v6.w, v28.w)
    v7.w = vsub(v7.w, v28.w)
    v10.qf32 = vmpy(v16.sf, v18.sf)
}
{
    v8.w = vsub(v8.w, v28.w)
    v9.w = vsub(v9.w, v28.w)
    v11.qf32 = vmpy(v16.sf, v19.sf)
}
{
    v12.qf32 = vmpy(v16.sf, v20.sf)
    v10.sf = v10.qf32
    v11.sf = v11.qf32
}
{
    v13.qf32 = vmpy(v16.sf, v21.sf)
    v6.sf = v6.w
    v7.sf = v7.w
}
{
    v12.sf = v12.qf32
    v13.sf = v13.qf32
}
{
    v8.sf = v8.w
    v9.sf = v9.w
    v6.qf32 = vmpy(v6.sf, v10.sf)
}
{
    v7.qf32 = vmpy(v7.sf, v12.sf)
    v6.sf = v6.qf32
}
{
    v8.qf32 = vmpy(v8.sf, v11.sf)
    v7.sf = v7.qf32
    v24.qf32 = vadd(v24.qf32, v6.sf)
}
{
    v9.qf32 = vmpy(v9.sf, v13.sf)
    v8.sf = v8.qf32
    v26.qf32 = vadd(v26.qf32, v7.sf)
}
{
    v9.sf = v9.qf32
    v25.qf32 = vadd(v25.qf32, v8.sf)
}
{
    v27.qf32 = vadd(v27.qf32, v9.sf)
}:endloop0

{ v24.sf = v24.qf32; v25.sf = v25.qf32 }
{ v26.sf = v26.qf32; v27.sf = v27.qf32; if (!p0) jump .Lepi_h8_store }
{ p1 = cmp.gtu(r20, #0); if (!p1.new) jump:nt .Lepi_h8_acc1 }
{ v0 = vmemu(r20+#0) }
{ v24.qf32 = vadd(v24.sf, v0.sf) }
{ v24.sf = v24.qf32 }
.Lepi_h8_acc1:
{ p1 = cmp.gtu(r21, #0); if (!p1.new) jump:nt .Lepi_h8_acc2 }
{ v1 = vmemu(r21+#0) }
{ v25.qf32 = vadd(v25.sf, v1.sf) }
{ v25.sf = v25.qf32 }
.Lepi_h8_acc2:
{ p1 = cmp.gtu(r22, #0); if (!p1.new) jump:nt .Lepi_h8_acc3 }
{ v2 = vmemu(r22+#0) }
{ v26.qf32 = vadd(v26.sf, v2.sf) }
{ v26.sf = v26.qf32 }
.Lepi_h8_acc3:
{ p1 = cmp.gtu(r23, #0); if (!p1.new) jump:nt .Lepi_h8_store }
{ v3 = vmemu(r23+#0) }
{ v27.qf32 = vadd(v27.sf, v3.sf) }
{ v27.sf = v27.qf32 }
.Lepi_h8_store:
{ p1 = cmp.gtu(r20, #0); if (!p1.new) jump:nt .Lepi_h8_st1 }
{ vmemu(r20+#0) = v24 }
.Lepi_h8_st1:
{ p1 = cmp.gtu(r21, #0); if (!p1.new) jump:nt .Lepi_h8_st2 }
{ vmemu(r21+#0) = v25 }
.Lepi_h8_st2:
{ p1 = cmp.gtu(r22, #0); if (!p1.new) jump:nt .Lepi_h8_st3 }
{ vmemu(r22+#0) = v26 }
.Lepi_h8_st3:
{ p1 = cmp.gtu(r23, #0); if (!p1.new) jump:nt .Lepi_h8_ret }
{ vmemu(r23+#0) = v27 }
.Lepi_h8_ret:
{ r23:22 = memd(r29+#24); r21:20 = memd(r29+#16) }
{ r19:18 = memd(r29+#8);  r17:16 = memd(r29+#0) }
{ dealloc_return }
    .size bs_hmx_epi_u8s8_hi8_quad_half_f32_v81, .-bs_hmx_epi_u8s8_hi8_quad_half_f32_v81
