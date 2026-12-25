/* SPDX-License-Identifier: Apache-2.0
 *
 * hvx_img_ops_v81.S — Hand-scheduled Hexagon v81/v79 128B HVX VLIW kernels
 *                     for Maximum-Quality DiT Image Generation (Phase B.2).
 *
 * Kernels:
 *   1. q4_hvx_mrope_naxis_hd128_f32_v81 — Unified N-axis interleaved-pair mRoPE
 *      for FLUX.2-klein-4B (4D), Z-Image-Turbo (3D), and Qwen-Image-2.1 (3D),
 *      head_dim = 128. Uses vdeal/vshuff (r = #-4) with hoisted cos/sin loads.
 *   2. q4_hvx_adaln_mod_f32_v81         — Strict FP32/QF32 two-pass affine-free
 *      LayerNorm + AdaLN-Zero modulation: norm(x) * (1 + scale) + shift.
 *   3. q4_hvx_gate_res_add_f32_v81      — Strict FP32/QF32 gated residual add:
 *      acc[i] += gate[i] * y[i].
 *
 * Hard invariants:
 *   - 0 B stack frame, 0 spills, 0 calls, 0 banned -mhvx-ieee-fp `.sf` opcodes.
 *   - --strict-qf32-phi clean (0 live `.qf32` values across any branch).
 *   - NG-ISA-11 clean (explicit .sf conversion before horizontal vror reduction).
 *   - Identical binary compatibility across -mv81 and -mv79.
 */

    .text

/* =========================================================================
 * 1. q4_hvx_mrope_naxis_hd128_f32_v81
 *
 *   void q4_hvx_mrope_naxis_hd128_f32_v81(
 *       float       *x_f32   [r0],   // [n_tok, n_heads, 128] FP32 in-place
 *       const float *cos_tab [r1],   // [n_tok, 64] FP32
 *       const float *sin_tab [r2],   // [n_tok, 64] FP32
 *       uint32_t     n_tok   [r3],
 *       uint32_t     n_heads [r4]);
 *
 *   Interleaved-pair complex rotation for each pair p in 0..63:
 *     x_e = x[2*p], x_o = x[2*p + 1]
 *     y_e = x_e * cos[p] - x_o * sin[p]
 *     y_o = x_e * sin[p] + x_o * cos[p]
 *   0 B stack frame, 0 spills, 0 calls, nested loop1/loop0.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_mrope_naxis_hd128_f32_v81
    .type  q4_hvx_mrope_naxis_hd128_f32_v81, @function
q4_hvx_mrope_naxis_hd128_f32_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r5 = #-4                            /* word-level (4B) vdeal / vshuff */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
}
{
    loop1(.Lmrope_tok_loop, r3)
}
    .falign
.Lmrope_tok_loop:
{
    v20 = vmemu(r1++#1)                 /* cos[0..31] */
}
{
    v21 = vmemu(r1++#1)                 /* cos[32..63] */
}
{
    v22 = vmemu(r2++#1)                 /* sin[0..31] */
}
{
    v23 = vmemu(r2++#1)                 /* sin[32..63] */
    loop0(.Lmrope_head_loop, r4)
}
    .falign
.Lmrope_head_loop:
    /* Load dims 0..63 (v0, v1) and de-interleave -> v0=even[0..31], v1=odd[0..31] */
{
    v0 = vmemu(r0+#0)
}
{
    v1 = vmemu(r0+#1)
}
{
    v1:0 = vdeal(v1, v0, r5)            /* xlane+shift */
}
{
    v2 = vmemu(r0+#2)                   /* prefetch dims 64..95 (xlane) */
    v4.qf32 = vmpy(v0.sf, v20.sf)       /* xe0 * c0 (mpy0,mpy1) */
}
{
    v3 = vmemu(r0+#3)                   /* prefetch dims 96..127 (xlane) */
    v5.qf32 = vmpy(v1.sf, v22.sf)       /* xo0 * s0 (mpy0,mpy1) */
    v4.sf = v4.qf32                     /* shift */
}
{
    v3:2 = vdeal(v3, v2, r5)            /* v2=even[32..63], v3=odd[32..63] (xlane+shift) */
    v6.qf32 = vmpy(v0.sf, v22.sf)       /* xe0 * s0 (mpy0,mpy1) */
}
{
    v5.sf = v5.qf32                     /* xlane */
    v6.sf = v6.qf32                     /* shift */
    v7.qf32 = vmpy(v1.sf, v20.sf)       /* xo0 * c0 (mpy0,mpy1) */
}
{
    v7.sf = v7.qf32                     /* xlane */
    v8.qf32 = vsub(v4.sf, v5.sf)        /* ye0 = xe0*c0 - xo0*s0 (shift) */
    v10.qf32 = vmpy(v2.sf, v21.sf)      /* xe1 * c1 (mpy0,mpy1) */
}
{
    v8.sf = v8.qf32                     /* xlane */
    v9.qf32 = vadd(v6.sf, v7.sf)        /* yo0 = xe0*s0 + xo0*c0 (shift) */
    v11.qf32 = vmpy(v3.sf, v23.sf)      /* xo1 * s1 (mpy0,mpy1) */
}
{
    v9.sf = v9.qf32                     /* xlane */
    v10.sf = v10.qf32                   /* shift */
    v12.qf32 = vmpy(v2.sf, v23.sf)      /* xe1 * s1 (mpy0,mpy1) */
}
{
    v9:8 = vshuff(v9, v8, r5)           /* re-interleave dims 0..63 (xlane+shift) */
    v13.qf32 = vmpy(v3.sf, v21.sf)      /* xo1 * c1 (mpy0,mpy1) */
}
{
    vmemu(r0+#0) = v8                   /* xlane */
    v11.sf = v11.qf32                   /* shift */
}
{
    vmemu(r0+#1) = v9                   /* xlane */
    v12.sf = v12.qf32                   /* shift */
}
{
    v13.sf = v13.qf32                   /* xlane */
    v14.qf32 = vsub(v10.sf, v11.sf)     /* ye1 = xe1*c1 - xo1*s1 (shift) */
}
{
    v14.sf = v14.qf32                   /* xlane */
    v15.qf32 = vadd(v12.sf, v13.sf)     /* yo1 = xe1*s1 + xo1*c1 (shift) */
}
{
    v15.sf = v15.qf32
}
{
    v15:14 = vshuff(v15, v14, r5)       /* re-interleave dims 64..127 */
}
{
    vmemu(r0+#2) = v14
}
{
    vmemu(r0+#3) = v15
    r0 = add(r0, #512)
}:endloop0
{
    nop
}:endloop1
{
    jumpr r31
}
    .size q4_hvx_mrope_naxis_hd128_f32_v81, .-q4_hvx_mrope_naxis_hd128_f32_v81


/* =========================================================================
 * 2. q4_hvx_adaln_mod_f32_v81
 *
 *   void q4_hvx_adaln_mod_f32_v81(
 *       float       *dst      [r0],     // [d_mult32] FP32 (in-place safe: dst == x)
 *       const float *x        [r1],     // [d_mult32] FP32
 *       const float *shift    [r2],     // [d_mult32] FP32 (or NULL)
 *       const float *scale    [r3],     // [d_mult32] FP32 (or NULL)
 *       uint32_t     d_mult32 [r4],     // multiple of 32 (>= 32)
 *       float        eps      [r5]);    // e.g. 1e-6f
 *
 *   Strict FP32/QF32 two-pass affine-free LayerNorm + AdaLN-Zero modulation:
 *     mean    = sum(x) / d
 *     var     = sum((x - mean)^2) / d
 *     inv_std = 1 / sqrt(var + eps)
 *     norm_x  = (x - mean) * inv_std
 *     dst[i]  = norm_x[i] * (1.0f + (scale ? scale[i] : 0)) + (shift ? shift[i] : 0)
 *
 *   0 B stack frame, 0 spills, 0 calls, --strict-qf32-phi & NG-ISA-11 clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_adaln_mod_f32_v81
    .type  q4_hvx_adaln_mod_f32_v81, @function
q4_hvx_adaln_mod_f32_v81:
{
    r6 = lsr(r4, #5)                    /* n_vecs = d / 32 */
    p0 = cmp.gtu(r4, #31)
    if (!p0.new) jumpr:nt r31
}
    /* Compute exact IEEE-754 1.0f / (float)d via sfrecipa (0-ULP, 0 lib calls!) */
{
    r7 = #0
    r8 = ##0x3F800000                   /* 1.0f */
    r9 = convert_uw2sf(r4)              /* (float)d */
}
{
    r10 = r8                            /* 1.0f */
    r11 = r8                            /* 1.0f */
    r12 = sffixupn(r8, r9)
    r13, p0 = sfrecipa(r8, r9)
}
{
    r14 = sffixupd(r8, r9)
    r15 = and(r12, ##0x80000000)
    r7  = r12
}
{ r10 -= sfmpy(r14, r13):lib }
{ r13 += sfmpy(r10, r13):lib }
{ r15 += sfmpy(r12, r13):lib; r11 -= sfmpy(r14, r13):lib }
{ r7  -= sfmpy(r14, r15):lib; r13 += sfmpy(r11, r13):lib }
{ r15 += sfmpy(r7,  r13):lib }
{ r12 -= sfmpy(r15, r14):lib }
{
    r15 += sfmpy(r12, r13, p0):scale    /* r15 = exact 1.0f / d */
    r7  = memw(r1+#0)                   /* c = x[0] (Chan shifted-mean anchor!) */
    v0  = vxor(v0, v0)                  /* sum(x - c) */
}
{
    v13 = vsplat(r8)                    /* 1.0f (kept across output loop) */
    v16 = vsplat(r7)                    /* c = x[0] broadcast (Sterbenz-exact shift) */
    r7  = r1                            /* x scan cursor */
}
{
    v15 = vsplat(r15)                   /* inv_d */
    loop0(.Ladaln_mean_loop, r6)
}
    .falign
.Ladaln_mean_loop:
{
    v1 = vmemu(r7++#1)
}
{
    v2.qf32 = vsub(v1.sf, v16.sf)       /* dx = x - c */
}
{
    v2.sf = v2.qf32
}
{
    v0.qf32 = vadd(v0.qf32, v2.sf)
}:endloop0
{
    v0.sf = v0.qf32
    r8  = #64
    r9  = #32
    r10 = #16
}
{
    r11 = #8
    r12 = #4
}
    /* NG-ISA-11 safe 5-stage horizontal sum -> broadcast delta_mean in v14.sf */
    .irp rot, r8, r9, r10, r11, r12
    { v1 = vror(v0, \rot) }
    { v0.qf32 = vadd(v0.sf, v1.sf) }
    { v0.sf = v0.qf32 }
    .endr
{
    v14.qf32 = vmpy(v0.sf, v15.sf)
    r7 = r1
    v0 = vxor(v0, v0)                   /* sum(((x - c) - delta_mean)^2) */
}
{
    v14.sf = v14.qf32                   /* delta_mean broadcast */
    loop0(.Ladaln_var_loop, r6)
}
    .falign
.Ladaln_var_loop:
{
    v1 = vmemu(r7++#1)
}
{
    v2.qf32 = vsub(v1.sf, v16.sf)       /* dx = x - c */
}
{
    v2.sf = v2.qf32
}
{
    v2.qf32 = vsub(v2.sf, v14.sf)       /* x - mean = dx - delta_mean */
}
{
    v2.sf = v2.qf32
}
{
    v3.qf32 = vmpy(v2.sf, v2.sf)
}
{
    v3.sf = v3.qf32
}
{
    v0.qf32 = vadd(v0.qf32, v3.sf)
}:endloop0
{
    v0.sf = v0.qf32
}
    .irp rot, r8, r9, r10, r11, r12
    { v1 = vror(v0, \rot) }
    { v0.qf32 = vadd(v0.sf, v1.sf) }
    { v0.sf = v0.qf32 }
    .endr
    /* var = sum_sq * inv_d + eps -> 3-step NR rsqrt in v10.sf */
{
    v0.qf32 = vmpy(v0.sf, v15.sf)
    r8 = ##0x3F000000                   /* 0.5f */
}
{
    v0.sf = v0.qf32
    v6 = vsplat(r5)                     /* eps */
    v7 = vsplat(r8)                     /* 0.5f */
}
{
    r9 = ##0x5F3759DF
    v0.qf32 = vadd(v0.sf, v6.sf)
}
{
    v8 = vsplat(r9)                     /* rsqrt magic */
    r10 = ##0x3FC00000                  /* 1.5f */
}
{
    v0.sf = v0.qf32                     /* y = var + eps (> 0) */
    v9 = vsplat(r10)                    /* 1.5f */
    r11 = #1
}
{
    v11.qf32 = vmpy(v0.sf, v7.sf)       /* half_y = 0.5 * y */
    v10.uw = vlsr(v0.uw, r11)
}
{
    v10.w = vsub(v8.w, v10.w)           /* r0 */
}
    /* NR Iter 1 */
{ v1.qf32 = vmpy(v10.sf, v10.sf) }
{ v1.qf32 = vmpy(v11.qf32, v1.qf32) }
{ v1.sf = v1.qf32 }
{ v1.qf32 = vsub(v9.sf, v1.sf) }
{ v1.sf = v1.qf32 }
{ v10.qf32 = vmpy(v10.sf, v1.sf) }
    /* NR Iter 2 & 3 */
    .rept 2
{ v1.qf32 = vmpy(v10.qf32, v10.qf32) }
{ v1.qf32 = vmpy(v11.qf32, v1.qf32) }
{ v1.sf = v1.qf32 }
{ v1.qf32 = vsub(v9.sf, v1.sf) }
{ v10.qf32 = vmpy(v10.qf32, v1.qf32) }
    .endr
{
    v10.sf = v10.qf32                   /* inv_std broadcast (all live regs are .sf!) */
    v11.sf = v11.qf32                   /* kill .qf32 state cleanly before branch */
    p0 = cmp.eq(r2, #0)
    p1 = cmp.eq(r3, #0)
}
{
    if (p0) jump .Ladaln_check_opt
}
{
    if (p1) jump .Ladaln_shift_only
}
    /* Fast path: BOTH shift (r2) and scale (r3) are non-NULL! */
{
    loop0(.Ladaln_both_loop, r6)
}
    .falign
.Ladaln_both_loop:
{
    v1 = vmemu(r1++#1)                  /* x */
}
{
    v2 = vmemu(r3++#1)                  /* scale */
    v4.qf32 = vsub(v1.sf, v16.sf)       /* x - c */
}
{
    v3 = vmemu(r2++#1)                  /* shift */
    v4.sf = v4.qf32
}
{
    v4.qf32 = vsub(v4.sf, v14.sf)       /* (x - c) - delta_mean */
    v5.qf32 = vadd(v13.sf, v2.sf)       /* 1.0f + scale */
}
{
    v4.sf = v4.qf32
    v5.sf = v5.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v10.sf)       /* norm_x */
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v5.sf)        /* norm_x * (1.0f + scale) */
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vadd(v4.sf, v3.sf)        /* + shift */
}
{
    v4.sf = v4.qf32
}
{
    vmemu(r0++#1) = v4
}:endloop0
{
    jumpr r31
}

.Ladaln_check_opt:
{
    if (!p1) jump .Ladaln_scale_only
}
    /* Pure affine-free LayerNorm (shift == NULL && scale == NULL) */
{
    loop0(.Ladaln_plain_loop, r6)
}
    .falign
.Ladaln_plain_loop:
{
    v1 = vmemu(r1++#1)
}
{
    v4.qf32 = vsub(v1.sf, v16.sf)
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vsub(v4.sf, v14.sf)
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v10.sf)
}
{
    v4.sf = v4.qf32
}
{
    vmemu(r0++#1) = v4
}:endloop0
{
    jumpr r31
}

.Ladaln_scale_only:
{
    loop0(.Ladaln_scale_loop, r6)
}
    .falign
.Ladaln_scale_loop:
{
    v1 = vmemu(r1++#1)
}
{
    v2 = vmemu(r3++#1)
    v4.qf32 = vsub(v1.sf, v16.sf)
}
{
    v5.qf32 = vadd(v13.sf, v2.sf)
    v4.sf = v4.qf32
}
{
    v4.qf32 = vsub(v4.sf, v14.sf)
    v5.sf = v5.qf32
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v10.sf)
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v5.sf)
}
{
    v4.sf = v4.qf32
}
{
    vmemu(r0++#1) = v4
}:endloop0
{
    jumpr r31
}

.Ladaln_shift_only:
{
    loop0(.Ladaln_shift_loop, r6)
}
    .falign
.Ladaln_shift_loop:
{
    v1 = vmemu(r1++#1)
}
{
    v3 = vmemu(r2++#1)
    v4.qf32 = vsub(v1.sf, v16.sf)
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vsub(v4.sf, v14.sf)
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v10.sf)
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vadd(v4.sf, v3.sf)
}
{
    v4.sf = v4.qf32
}
{
    vmemu(r0++#1) = v4
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_adaln_mod_f32_v81, .-q4_hvx_adaln_mod_f32_v81


/* =========================================================================
 * 3. q4_hvx_gate_res_add_f32_v81
 *
 *   void q4_hvx_gate_res_add_f32_v81(
 *       float       *acc      [r0],     // [d_mult32] FP32 in/out
 *       const float *gate     [r1],     // [d_mult32] FP32
 *       const float *y        [r2],     // [d_mult32] FP32
 *       uint32_t     d_mult32 [r3]);    // multiple of 32 (>= 32)
 *
 *   Computes acc[i] += gate[i] * y[i] in strict FP32/QF32.
 *   0 B stack frame, 0 spills, 0 calls.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gate_res_add_f32_v81
    .type  q4_hvx_gate_res_add_f32_v81, @function
q4_hvx_gate_res_add_f32_v81:
{
    r4 = lsr(r3, #5)                    /* n_vecs = d / 32 */
    p0 = cmp.gtu(r3, #31)
    if (!p0.new) jumpr:nt r31
    r5 = r0                             /* acc read cursor */
}
{
    loop0(.Lgate_res_loop, r4)
}
    .falign
.Lgate_res_loop:
{
    v0 = vmemu(r1++#1)                  /* gate */
}
{
    v1 = vmemu(r2++#1)                  /* y */
}
{
    v2 = vmemu(r5++#1)                  /* acc */
    v3.qf32 = vmpy(v0.sf, v1.sf)        /* unrounded 32-bit-mantissa gate * y */
}
{
    v2.qf32 = vadd(v3.qf32, v2.sf)      /* fused single-rounding acc + gate * y */
}
{
    v2.sf = v2.qf32
}
{
    vmemu(r0++#1) = v2
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_gate_res_add_f32_v81, .-q4_hvx_gate_res_add_f32_v81


/* =========================================================================
 * 4. q4_hvx_fp8_e4m3_to_f16_div256_v81
 *
 *   void q4_hvx_fp8_e4m3_to_f16_div256_v81(
 *       const uint8_t *src_fp8        [r0],  // >= align128(n_elems) readable bytes
 *       uint16_t      *dst_f16        [r1],  // [n_elems] FP16 output
 *       uint32_t       n_elems_mult64 [r2]); // multiple of 64 (>= 64)
 *
 *   Exact bit-level E4M3FN -> IEEE-754 binary16 with 1/256 exponent fold:
 *     fp16 = ((b & 0x80) << 8) | (((b & 0x7F) == 0x7F ? 0 : (b & 0x7F)) << 7)
 *   For every finite E4M3FN code (bias=7, range [-448, +448]):
 *     FP16 exp = e4 (bias=15) => value == fp8(b) * 2^-8 = fp8(b) / 256 (max 1.75).
 *   Caller folds * 256.0f into the per-row / per-group FP32 epilogue scale.
 *   0 B stack frame, 0 spills, 0 calls, 0 LUTs, v81 & v79 binary compatible.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fp8_e4m3_to_f16_div256_v81
    .type  q4_hvx_fp8_e4m3_to_f16_div256_v81, @function
q4_hvx_fp8_e4m3_to_f16_div256_v81:
{
    p0 = cmp.gtu(r2, #63)
    if (!p0.new) jumpr:nt r31
    r3 = lsr(r2, #7)                    /* n_128 = n_elems / 128 */
    r4 = #-2                            /* halfword vshuff control */
}
{
    r5 = ##0x00800080                   /* sign bit mask per u16 lane */
    r7 = #7                             /* payload << 7 -> (1/256) * fp8 */
    r8 = #8                             /* sign    << 8 -> bit 15 */
}
{
    r6 = ##0x007F007F                   /* 7-bit payload / NaN mask */
    v20 = vsplat(r5)
    p1 = cmp.gtu(r3, #0)
}
{
    v21 = vsplat(r6)
    v22 = vxor(v22, v22)                /* zero vector for NaN sanitize */
    if (!p1) jump .Lfp8_check_tail64
}
{
    loop0(.Lfp8_loop128, r3)
}
    .falign
.Lfp8_loop128:
{
    v0 = vmemu(r0++#1)                  /* 128 FP8 bytes [b0..b127] */
}
{
    v3:2.uh = vzxt(v0.ub)               /* v2=even bytes, v3=odd bytes */
}
{
    v3:2 = vshuff(v3, v2, r4)           /* v2=[b0..b63], v3=[b64..b127] */
}
{
    v4 = vand(v2, v20)                  /* sgn0 */
    v5 = vand(v2, v21)                  /* mag0 */
}
{
    v6 = vand(v3, v20)                  /* sgn1 */
    v7 = vand(v3, v21)                  /* mag1 */
}
{
    q0 = vcmp.eq(v5.h, v21.h)           /* is_nan0 */
    v4.h = vasl(v4.h, r8)               /* sgn0 << 8 */
}
{
    v5 = vmux(q0, v22, v5)              /* sanitize NaN0 -> 0 */
    q1 = vcmp.eq(v7.h, v21.h)           /* is_nan1 */
}
{
    v7 = vmux(q1, v22, v7)              /* sanitize NaN1 -> 0 */
    v5.h = vasl(v5.h, r7)               /* mag0 << 7 */
}
{
    v6.h = vasl(v6.h, r8)               /* sgn1 << 8 */
    v4 = vor(v4, v5)                    /* out0 = fp16[0..63] */
}
{
    vmemu(r1++#1) = v4
    v7.h = vasl(v7.h, r7)               /* mag1 << 7 */
}
{
    v6 = vor(v6, v7)                    /* out1 = fp16[64..127] */
}
{
    vmemu(r1++#1) = v6
}:endloop0

.Lfp8_check_tail64:
{
    p0 = tstbit(r2, #6)
    if (!p0.new) jumpr:t r31
}
{
    v0 = vmemu(r0+#0)
}
{
    v3:2.uh = vzxt(v0.ub)
}
{
    v3:2 = vshuff(v3, v2, r4)           /* v2=[b0..b63] */
}
{
    v4 = vand(v2, v20)
    v5 = vand(v2, v21)
}
{
    q0 = vcmp.eq(v5.h, v21.h)
    v4.h = vasl(v4.h, r8)
}
{
    v5 = vmux(q0, v22, v5)
}
{
    v5.h = vasl(v5.h, r7)
}
{
    v4 = vor(v4, v5)
}
{
    vmemu(r1+#0) = v4
    jumpr r31
}
    .size q4_hvx_fp8_e4m3_to_f16_div256_v81, .-q4_hvx_fp8_e4m3_to_f16_div256_v81


/* =========================================================================
 * 5. q4_hvx_vec_scale_copy_f32_v81
 *
 *   void q4_hvx_vec_scale_copy_f32_v81(
 *       float       *dst      [r0],     // [n_mult32] FP32 output
 *       const float *src      [r1],     // [n_mult32] FP32 input
 *       float        alpha    [r2],     // e.g. 0.0625f (sd.cpp#2074 1/16 prescale)
 *       uint32_t     n_mult32 [r3]);    // multiple of 32 (>= 32)
 *
 *   Single-pass dst[i] = src[i] * alpha in strict FP32/QF32 (0 B frame, 0 spills).
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_vec_scale_copy_f32_v81
    .type  q4_hvx_vec_scale_copy_f32_v81, @function
q4_hvx_vec_scale_copy_f32_v81:
{
    r4 = lsr(r3, #5)
    p0 = cmp.gtu(r3, #31)
    if (!p0.new) jumpr:nt r31
}
{
    v1 = vsplat(r2)
    loop0(.Lscale_copy_loop, r4)
}
    .falign
.Lscale_copy_loop:
{
    v0 = vmemu(r1++#1)
}
{
    v2.qf32 = vmpy(v0.sf, v1.sf)
}
{
    v2.sf = v2.qf32
}
{
    vmemu(r0++#1) = v2
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_vec_scale_copy_f32_v81, .-q4_hvx_vec_scale_copy_f32_v81


/* =========================================================================
 * 6. q4_hvx_fill_i8_bias_hilo_f32_v81
 *
 *   void q4_hvx_fill_i8_bias_hilo_f32_v81(
 *       uint32_t       *dst_512b   [r0], // 512 B HMX hilo bias (128B aligned)
 *       const int32_t  *sum_w_32   [r1], // 32 int32 row sums (128B aligned)
 *       const uint32_t *l1_w_32    [r2], // 32 uint32 row L1 norms (128B aligned)
 *       float          *sc_eff_32  [r3], // 32 output FP32 scales (sk * scale * 2^p)
 *       const float    *sk_f32_32  [r4], // 32 input FP32 key scales
 *       float           scale_f32  [r5]);// attention scale (e.g. 1/sqrt(128))
 *
 *   Branchless 32-lane HVX U8xS8 hilo bias + direct FP32 scale emitter for
 *   SageAttention v1 (0 FP16 conversion, 0 B frame, 0 spills, 0 calls).
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fill_i8_bias_hilo_f32_v81
    .type  q4_hvx_fill_i8_bias_hilo_f32_v81, @function
q4_hvx_fill_i8_bias_hilo_f32_v81:
{
    v0 = vmem(r2+#0)                    /* l1_w[0..31] */
    r6 = #7
    r7 = #17
    r8 = #1
}
{
    v1 = vmem(r1+#0)                    /* sum_w[0..31] */
    v2.w = vasl(v0.w, r6)               /* mag = l1_w << 7 */
    v3 = vsplat(r7)                     /* 17 */
    v4 = vsplat(r8)                     /* 1 */
}
{
    v5.uw = vcl0(v2.uw)
    v6.w = vasl(v1.w, r6)               /* sum_w << 7 */
    r9 = ##32768
}
{
    v7.w = vsub(v3.w, v5.w)             /* 17 - clz(mag) */
    v8 = vxor(v8, v8)
    v9 = vsplat(r9)                     /* 32768 */
    r10 = #16
}
{
    v11.w = vmax(v8.w, v7.w)            /* p = max(0, 17 - clz(mag)) */
    v10 = vsplat(r10)                   /* 16 */
    r12 = #24
}
{
    v12.w = vsub(v10.w, v11.w)          /* 16 - p */
    v13.w = vasl(v4.w, v11.w)           /* 1 << p */
    v14.w = vasl(v9.w, v11.w)           /* 32768 << p */
}
{
    v16 = vsplat(r12)                   /* 24 */
    r11 = #10
    r13 = #23
}
{
    v17.w = vsub(v16.w, v11.w)          /* 24 - p */
    v15.w = vasl(v12.w, r11)            /* exp_hi = (16 - p) << 10 */
    v13.w = vasr(v13.w, r8)             /* half_r = (1 << p) >> 1 */
}
{
    vmem(r0+#0) = v15                   /* bias_hi[0..31] */
    v17.w = vasl(v17.w, r11)            /* exp_lo = (24 - p) << 10 */
    v14.w = vadd(v14.w, v13.w)          /* (32768 << p) + half_r */
}
{
    vmem(r0+#2) = v17                   /* bias_lo[0..31] */
    v14.w = vsub(v14.w, v6.w)           /* ib = (32768 << p) + half_r - (sum_w << 7) */
    r14 = ##0x3F800000                  /* 1.0f */
}
{
    vmem(r0+#1) = v14                   /* bias_hi[32..63] */
    v18.w = vasl(v11.w, r13)            /* p << 23 */
    v19 = vsplat(r14)                   /* 1.0f */
}
{
    vmem(r0+#3) = v14                   /* bias_lo[32..63] */
    v18.w = vadd(v18.w, v19.w)          /* IEEE FP32 2^p */
    r6 = ##0x7FFFFFFF                   /* FP32 abs mask */
}
{
    v20 = vsplat(r5)                    /* scale_f32 */
    v21 = vsplat(r6)                    /* 0x7FFFFFFF */
    r7 = ##0x7F800000                   /* FP32 +Inf bits */
}
{
    v0 = vmemu(r4+#0)                   /* sk_f32[0..31] */
    v22 = vsplat(r7)                    /* 0x7F800000 */
}
{
    v1 = vand(v20, v21)                 /* |scale_f32| */
    v2 = vand(v0, v21)                  /* |sk_f32| */
}
{
    q0 = vcmp.gt(v22.uw, v1.uw)         /* isfinite(scale_f32) */
    q1 = vcmp.gt(v22.uw, v2.uw)         /* isfinite(sk_f32) */
}
{
    v20 = vmux(q0, v20, v8)             /* non-finite scale_f32 -> 0.0f */
    v0 = vmux(q1, v0, v8)               /* non-finite sk_f32 -> 0.0f (prevents Inf*0=NaN!) */
}
{
    v15.qf32 = vmpy(v18.sf, v20.sf)     /* scale * 2^p */
}
{
    v15.sf = v15.qf32
}
{
    v1 = vand(v15, v21)                 /* |scale * 2^p| */
}
{
    q0 = vcmp.gt(v22.uw, v1.uw)         /* isfinite(scale * 2^p) */
}
{
    v15 = vmux(q0, v15, v8)             /* overflowing scale * 2^p -> 0.0f */
}
{
    v14.qf32 = vmpy(v0.sf, v15.sf)      /* sk_f32 * scale * 2^p */
}
{
    v14.sf = v14.qf32
}
{
    v2 = vand(v14, v21)                 /* |sc_eff| */
}
{
    q1 = vcmp.gt(v22.uw, v2.uw)         /* isfinite(sc_eff) */
}
{
    v14 = vmux(q1, v14, v8)             /* overflowing/NaN sc_eff -> 0.0f */
}
{
    vmemu(r3+#0) = v14
    jumpr r31
}
    .size q4_hvx_fill_i8_bias_hilo_f32_v81, .-q4_hvx_fill_i8_bias_hilo_f32_v81


/* =========================================================================
 * 6b. q4_img_hvx_fp8_sanitize_scales_f32_v81
 *
 *   void q4_img_hvx_fp8_sanitize_scales_f32_v81(
 *       float       *dst      [r0], // output FP32 scales (may alias src, vmemu)
 *       const float *src      [r1], // input FP32 scales (vmemu)
 *       float        mul      [r2], // scalar FP32 multiplier (e.g. 256.0f * inv_sh)
 *       uint32_t     n_mult32 [r3]);// element count (multiple of 32)
 *
 *   Vectorized finite-scale guard for FP8_E4M3 / Q8_ROW GEMM:
 *   dst[i] = (isfinite(src[i]) && isfinite(mul) && isfinite(src[i]*mul))
 *            ? (src[i] * mul) : 0.0f.
 *   0 B frame, 0 spills, 0 calls, 0 banned IEEE ops, v81 & v79 safe.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_fp8_sanitize_scales_f32_v81
    .type  q4_img_hvx_fp8_sanitize_scales_f32_v81, @function
q4_img_hvx_fp8_sanitize_scales_f32_v81:
{
    r4 = lsr(r3, #5)
    p0 = cmp.gtu(r3, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r5 = ##0x7FFFFFFF
    r6 = ##0x7F800000
}
{
    v4 = vsplat(r5)                     /* FP32 abs mask */
    v1 = vsplat(r2)                     /* mul */
    v6 = vxor(v6, v6)                   /* 0.0f */
}
{
    v5 = vsplat(r6)                     /* FP32 +Inf bits */
    v7 = vand(v1, v4)                   /* |mul| */
}
{
    q1 = vcmp.gt(v5.uw, v7.uw)          /* isfinite(mul) */
}
{
    v1 = vmux(q1, v1, v6)               /* non-finite mul -> 0.0f */
    loop0(.Lfp8_san_loop, r4)
}
    .falign
.Lfp8_san_loop:
{
    v0 = vmemu(r1++#1)
}
{
    v2 = vand(v0, v4)                   /* |src| */
}
{
    q0 = vcmp.gt(v5.uw, v2.uw)          /* isfinite(src) */
}
{
    v0 = vmux(q0, v0, v6)               /* sanitize src BEFORE vmpy */
}
{
    v3.qf32 = vmpy(v0.sf, v1.sf)        /* src * mul */
}
{
    v3.sf = v3.qf32
}
{
    v2 = vand(v3, v4)                   /* |out| */
}
{
    q0 = vcmp.gt(v5.uw, v2.uw)          /* isfinite(out) */
}
{
    v3 = vmux(q0, v3, v6)               /* overflow/NaN -> 0.0f */
}
{
    vmemu(r0++#1) = v3
}:endloop0
{
    jumpr r31
}
    .size q4_img_hvx_fp8_sanitize_scales_f32_v81, .-q4_img_hvx_fp8_sanitize_scales_f32_v81


/* =========================================================================
 * 7. Wave v1.5.2 Pure-HMX 64x64xK U8xS8 (W8A8, 54.8 TOPS) Deep-HMX Kernel
 *    Supports arbitrary chained K >= 64 (mult-64, e.g. 3840 / 5120) via
 *    1024-element :deep MAC loop + tail before ONE single HI+LO cvt.ub drain!
 *
 *   void q4_img_hmx_gemm_64x64_k_u8s8_dual_v81(
 *       const void *act_64xK_u8_vtcm [r0], // [64 x K] packed U8 crotons (64*K B)
 *       const void *wgt_Kx64_s8_vtcm [r1], // [L: 32*K B][R: 32*K B] S8 crotons
 *       void       *out_8k_vtcm      [r2], // [L_hi 2K, L_lo 2K, R_hi 2K, R_lo 2K]
 *       const void *bias_1k_vtcm     [r3], // [L_hi 256, L_lo 256, R_hi 256, R_lo 256]
 *       uint32_t    k_dim            [r4]);// >= 64, multiple of 64 (chained > 1024!)
 *
 *   ZERO HVX instructions (safe for Thread-9 HMX-only lock!).
 *   Output layout matches q4_hmx_epi_u8s8_quad_half_f32_v81 with n_groups=1.
 *   0 B stack frame, 0 spills, 0 calls, v81 & v79 binary compatible.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hmx_gemm_64x64_k_u8s8_dual_v81
    .type  q4_img_hmx_gemm_64x64_k_u8s8_dual_v81, @function
q4_img_hmx_gemm_64x64_k_u8s8_dual_v81:
{
    p2 = cmp.gtu(r4, #63)
    if (!p2.new) jumpr:nt r31
}
{
    r5 = lsr(r4, #10)                   /* n_k1024 = k_dim / 1024 */
    r6 = and(r4, #1023)                 /* k_rem   = k_dim % 1024 */
    r7 = asl(r4, #5)                    /* wgt_half_bytes = k_dim * 32 */
}
{
    r8 = add(r1, r7)                    /* wgt_R = wgt_L + wgt_half_bytes */
    r12 = asl(r6, #6)                   /* k_rem * 64 */
    r13 = asl(r6, #5)                   /* k_rem * 32 */
    p0 = cmp.gtu(r5, #0)                /* has 1024-chunks? */
}
{
    r9 = ##32768                        /* wgt_step = 32768 B (1024 * 32) */
    p1 = cmp.gtu(r6, #0)                /* has tail? */
    r12 = or(r12, #0x7C)                /* act_ctrl_tail */
}
{
    r7 = add(r9, r9)                    /* act_step = 65536 B (1024 * 64) */
    r11 = add(r9, #-1)                  /* wgt_ctrl_1024 = 0x7FFF */
    r13 = add(r13, #-1)                 /* wgt_ctrl_tail */
    r6 = #0                             /* out_ctrl = 0 */
}
{
    r10 = or(r7, #0x7C)                 /* act_ctrl_1024 = 0x0001007C */
    r4 = r0                             /* act_cur = act_base */
    r14 = #1                            /* cvt.ub RETAIN_ACC */
    r15 = #2                            /* cvt.ub MOD256 + CLEAR_ACC */
}
{
    mxclracc
    if (!p0) jump:nt .Limg_u8s8_L_tail
}
{
    loop0(.Limg_u8s8_L_loop, r5)
}
    .falign
.Limg_u8s8_L_loop:
{
    activation.ub = mxmem(r4, r10):deep
    weight.b = mxmem(r1, r11)
    r4 = add(r4, r7)
    r1 = add(r1, r9)
}:endloop0
.Limg_u8s8_L_tail:
{
    if (!p1) jump:nt .Limg_u8s8_L_cvt
}
{
    activation.ub = mxmem(r4, r12):deep
    weight.b = mxmem(r1, r13)
}
.Limg_u8s8_L_cvt:
{
    r1 = add(r2, #2048)                 /* out_L_lo */
    r4 = add(r3, #256)                  /* bias_L_lo */
}
{
    bias = mxmem2(r3)                   /* bias_L_hi */
}
{
    cvt.ub = acc(r14)
}
{
    mxmem(r2, r6) = cvt                 /* out_L_hi */
}
{
    bias = mxmem2(r4)                   /* bias_L_lo */
    r3 = add(r3, #512)                  /* bias_R_hi */
}
{
    cvt.ub = acc(r15)
}
{
    mxmem(r1, r6) = cvt                 /* out_L_lo */
    r2 = add(r2, #4096)                 /* out_R_hi */
}
{
    r4 = r0                             /* act_cur = act_base */
    mxclracc
    if (!p0) jump:nt .Limg_u8s8_R_tail
}
{
    loop0(.Limg_u8s8_R_loop, r5)
}
    .falign
.Limg_u8s8_R_loop:
{
    activation.ub = mxmem(r4, r10):deep
    weight.b = mxmem(r8, r11)
    r4 = add(r4, r7)
    r8 = add(r8, r9)
}:endloop0
.Limg_u8s8_R_tail:
{
    if (!p1) jump:nt .Limg_u8s8_R_cvt
}
{
    activation.ub = mxmem(r4, r12):deep
    weight.b = mxmem(r8, r13)
}
.Limg_u8s8_R_cvt:
{
    r8 = add(r2, #2048)                 /* out_R_lo */
    r4 = add(r3, #256)                  /* bias_R_lo */
}
{
    bias = mxmem2(r3)                   /* bias_R_hi */
}
{
    cvt.ub = acc(r14)
}
{
    mxmem(r2, r6) = cvt                 /* out_R_hi */
}
{
    bias = mxmem2(r4)                   /* bias_R_lo */
}
{
    cvt.ub = acc(r15)
}
{
    mxmem(r8, r6) = cvt                 /* out_R_lo */
}
{
    jumpr r31
}
    .size q4_img_hmx_gemm_64x64_k_u8s8_dual_v81, .-q4_img_hmx_gemm_64x64_k_u8s8_dual_v81


/* =========================================================================
 * 8. Wave v1.5.2 Fused 4x-vlut32 FP8_E4M3 -> S8 + 32x64 HMX Weight Croton
 *    Packer + Exact Column sum_w / l1_w (ZERO DDR scratch, ZERO scalar VTCM!)
 *
 *   void q4_img_hvx_fp8_e4m3_to_s8_v81(
 *       const uint8_t *src_fp8         [r0], // [n_elems] E4M3FN bytes
 *       int8_t        *dst_s8          [r1], // [n_elems] int8 [-127..127]
 *       uint32_t       n_elems_mult128 [r2], // multiple of 128 (>= 128)
 *       const uint8_t *lut_256b        [r3]);// 128B aligned 2x128B vlut32 table
 *
 *   void q4_img_hvx_fp8_to_wgt_32x64_s8_v81(
 *       const uint8_t *src_r0_c0_64b   [r0], // 64B-aligned inside 128B rows (VTCM or DDR)
 *       uint32_t       row_stride_128b [r1], // K bytes (multiple of 128)
 *       void          *dst_2k_128b     [r2], // 2 KiB HMX weight.b croton in VTCM
 *       int32_t       *sum_32_128b     [r3], // 32 int32 column sums (DDR)
 *       uint32_t      *l1_32_128b      [r4], // 32 uint32 column L1 norms (DDR)
 *       const uint8_t *lut_256b        [r5]);// 128B aligned 2x128B vlut32 table
 *
 *   0 B stack frame, 0 spills, 0 calls, v81 & v79 binary compatible.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_fp8_e4m3_to_s8_v81
    .type  q4_img_hvx_fp8_e4m3_to_s8_v81, @function
q4_img_hvx_fp8_e4m3_to_s8_v81:
{
    r4 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    if (!p0.new) jumpr:nt r31
}
{
    v24 = vmem(r3+#0)                   /* vlut32 table [0..63] */
    r5 = ##0x7F7F7F7F
}
{
    v25 = vmem(r3+#1)                   /* vlut32 table [64..127] */
    v26 = vsplat(r5)
    v27 = vxor(v27, v27)
    loop0(.Limg_fp8_s8_loop, r4)
}
    .falign
.Limg_fp8_s8_loop:
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vand(v0, v26)                  /* 7-bit magnitude [0..127] */
    q0 = vcmp.gt(v27.b, v0.b)           /* sign bit set iff (int8)b < 0 */
}
{
    v2.b = vlut32(v1.b, v24.b, #0)      /* mag 0..31 */
}
{
    v2.b |= vlut32(v1.b, v24.b, #1)     /* mag 32..63 */
}
{
    v2.b |= vlut32(v1.b, v25.b, #2)     /* mag 64..95 */
}
{
    v2.b |= vlut32(v1.b, v25.b, #3)     /* mag 96..127 (127=NaN -> 0) */
}
{
    v3.b = vsub(v27.b, v2.b)            /* -mag */
}
{
    v2 = vmux(q0, v3, v2)               /* signed int8 [-127..127] */
}
{
    vmemu(r1++#1) = v2
}:endloop0
{
    jumpr r31
}
    .size q4_img_hvx_fp8_e4m3_to_s8_v81, .-q4_img_hvx_fp8_e4m3_to_s8_v81

.macro Q4_IMG_FP8_LD_PAIR_LO64 vdst
{
    v16 = vmem(r8+#0)
    r8 = add(r8, r10)
}
{
    v17 = vmem(r9+#0)
    r9 = add(r9, r10)
    v16 = vror(v16, r6)
}
{
    v18 = valign(v17, v16, r6)
}
{
    v19 = vand(v18, v26)
    q0 = vcmp.gt(v27.b, v18.b)
}
{
    v20.b = vlut32(v19.b, v24.b, #0)
}
{
    v20.b |= vlut32(v19.b, v24.b, #1)
}
{
    v20.b |= vlut32(v19.b, v25.b, #2)
}
{
    v20.b |= vlut32(v19.b, v25.b, #3)
}
{
    v19.b = vsub(v27.b, v20.b)
}
{
    \vdst = vmux(q0, v19, v20)
}
.endm

.macro Q4_IMG_FP8_LD_PAIR_HI64 vdst
{
    v16 = vmem(r8+#0)
    r8 = add(r8, r10)
}
{
    v17 = vmem(r9+#0)
    r9 = add(r9, r10)
}
{
    v17 = vror(v17, r6)
}
{
    v18 = valign(v17, v16, r6)
}
{
    v19 = vand(v18, v26)
    q0 = vcmp.gt(v27.b, v18.b)
}
{
    v20.b = vlut32(v19.b, v24.b, #0)
}
{
    v20.b |= vlut32(v19.b, v24.b, #1)
}
{
    v20.b |= vlut32(v19.b, v25.b, #2)
}
{
    v20.b |= vlut32(v19.b, v25.b, #3)
}
{
    v19.b = vsub(v27.b, v20.b)
}
{
    \vdst = vmux(q0, v19, v20)
}
.endm

.macro Q4_IMG_ACC_COL_STATS vsrc
{
    v0.w += vrmpy(\vsrc\().b, v4.b)
    v3.b = vsub(v2.b, \vsrc\().b)
    q0 = vcmp.gt(v2.b, \vsrc\().b)
}
{
    vmem(r1++#1) = \vsrc
    v3 = vmux(q0, v3, \vsrc)
}
{
    v1.uw += vrmpy(v3.ub, r5.ub)
}
.endm

    .p2align 5
    .globl q4_img_hvx_fp8_to_wgt_32x64_s8_v81
    .type  q4_img_hvx_fp8_to_wgt_32x64_s8_v81, @function
q4_img_hvx_fp8_to_wgt_32x64_s8_v81:
{
    p0 = tstbit(r0, #6)
    r8 = clrbit(r0, #6)
    r10 = add(r1, r1)
    v24 = vmem(r5+#0)                   /* vlut32 table [0..63] */
}
{
    r9 = add(r8, r1)
    r11 = ##0x7F7F7F7F
    v25 = vmem(r5+#1)                   /* vlut32 table [64..127] */
}
{
    r1 = r2                             /* dst_2k_128b */
    r2 = r3                             /* sum_32_128b */
    r3 = r4                             /* l1_32_128b */
    v26 = vsplat(r11)
}
{
    r4 = #-4
    r6 = #64
    v27 = vxor(v27, v27)
}
{
    r5 = ##0x01010101
    if (p0) jump .Limg_fp8_wgt_hi64
}
    Q4_IMG_FP8_LD_PAIR_LO64 v0
    Q4_IMG_FP8_LD_PAIR_LO64 v1
    Q4_IMG_FP8_LD_PAIR_LO64 v2
    Q4_IMG_FP8_LD_PAIR_LO64 v3
    Q4_IMG_FP8_LD_PAIR_LO64 v4
    Q4_IMG_FP8_LD_PAIR_LO64 v5
    Q4_IMG_FP8_LD_PAIR_LO64 v6
    Q4_IMG_FP8_LD_PAIR_LO64 v7
    Q4_IMG_FP8_LD_PAIR_LO64 v8
    Q4_IMG_FP8_LD_PAIR_LO64 v9
    Q4_IMG_FP8_LD_PAIR_LO64 v10
    Q4_IMG_FP8_LD_PAIR_LO64 v11
    Q4_IMG_FP8_LD_PAIR_LO64 v12
    Q4_IMG_FP8_LD_PAIR_LO64 v13
    Q4_IMG_FP8_LD_PAIR_LO64 v14
    Q4_IMG_FP8_LD_PAIR_LO64 v15
{
    jump .Limg_fp8_wgt_xpose
}
.Limg_fp8_wgt_hi64:
    Q4_IMG_FP8_LD_PAIR_HI64 v0
    Q4_IMG_FP8_LD_PAIR_HI64 v1
    Q4_IMG_FP8_LD_PAIR_HI64 v2
    Q4_IMG_FP8_LD_PAIR_HI64 v3
    Q4_IMG_FP8_LD_PAIR_HI64 v4
    Q4_IMG_FP8_LD_PAIR_HI64 v5
    Q4_IMG_FP8_LD_PAIR_HI64 v6
    Q4_IMG_FP8_LD_PAIR_HI64 v7
    Q4_IMG_FP8_LD_PAIR_HI64 v8
    Q4_IMG_FP8_LD_PAIR_HI64 v9
    Q4_IMG_FP8_LD_PAIR_HI64 v10
    Q4_IMG_FP8_LD_PAIR_HI64 v11
    Q4_IMG_FP8_LD_PAIR_HI64 v12
    Q4_IMG_FP8_LD_PAIR_HI64 v13
    Q4_IMG_FP8_LD_PAIR_HI64 v14
    Q4_IMG_FP8_LD_PAIR_HI64 v15
.Limg_fp8_wgt_xpose:
    /* 4-stage vdeal(#-4) 32x64 HMX weight.b croton transpose + sum_w/l1_w */
{ v1:0   = vdeal(v1,  v0,  r4) }
{ v3:2   = vdeal(v3,  v2,  r4) }
{ v5:4   = vdeal(v5,  v4,  r4) }
{ v7:6   = vdeal(v7,  v6,  r4) }
{ v9:8   = vdeal(v9,  v8,  r4) }
{ v11:10 = vdeal(v11, v10, r4) }
{ v13:12 = vdeal(v13, v12, r4) }
{ v15:14 = vdeal(v15, v14, r4) }
{ v17:16 = vdeal(v2,  v0,  r4) }
{ v19:18 = vdeal(v3,  v1,  r4) }
{ v21:20 = vdeal(v6,  v4,  r4) }
{ v23:22 = vdeal(v7,  v5,  r4) }
{ v25:24 = vdeal(v10, v8,  r4) }
{ v27:26 = vdeal(v11, v9,  r4) }
{ v29:28 = vdeal(v14, v12, r4) }
{ v31:30 = vdeal(v15, v13, r4) }
{ v1:0   = vdeal(v20, v16, r4) }
{ v3:2   = vdeal(v22, v18, r4) }
{ v5:4   = vdeal(v21, v17, r4) }
{ v7:6   = vdeal(v23, v19, r4) }
{ v9:8   = vdeal(v28, v24, r4) }
{ v11:10 = vdeal(v30, v26, r4) }
{ v13:12 = vdeal(v29, v25, r4) }
{ v15:14 = vdeal(v31, v27, r4) }
{ v17:16 = vdeal(v8,  v0,  r4) }
{ v19:18 = vdeal(v10, v2,  r4) }
{ v21:20 = vdeal(v12, v4,  r4) }
{ v23:22 = vdeal(v14, v6,  r4) }
{ v25:24 = vdeal(v9,  v1,  r4) }
{ v27:26 = vdeal(v11, v3,  r4) }
{ v29:28 = vdeal(v13, v5,  r4) }
{ v31:30 = vdeal(v15, v7,  r4) }
{
    v0 = vxor(v0, v0)
    v1 = vxor(v1, v1)
}
{
    v2 = vxor(v2, v2)
    v4 = vsplat(r5)
}
    Q4_IMG_ACC_COL_STATS v16
    Q4_IMG_ACC_COL_STATS v18
    Q4_IMG_ACC_COL_STATS v20
    Q4_IMG_ACC_COL_STATS v22
    Q4_IMG_ACC_COL_STATS v24
    Q4_IMG_ACC_COL_STATS v26
    Q4_IMG_ACC_COL_STATS v28
    Q4_IMG_ACC_COL_STATS v30
    Q4_IMG_ACC_COL_STATS v17
    Q4_IMG_ACC_COL_STATS v19
    Q4_IMG_ACC_COL_STATS v21
    Q4_IMG_ACC_COL_STATS v23
    Q4_IMG_ACC_COL_STATS v25
    Q4_IMG_ACC_COL_STATS v27
    Q4_IMG_ACC_COL_STATS v29
    Q4_IMG_ACC_COL_STATS v31
{
    vmem(r2+#0) = v0
}
{
    vmem(r3+#0) = v1
    jumpr r31
}
    .size q4_img_hvx_fp8_to_wgt_32x64_s8_v81, .-q4_img_hvx_fp8_to_wgt_32x64_s8_v81


/* =========================================================================
 * 9. Wave v1.5.2 Per-K-Tile FP32 -> U8 [1..255] Activation Quantizer
 *    (NG-ISA-12 safe, 0 B stack frame, 0 spills, 0 calls)
 *
 *   float q4_img_hvx_quant_act_u8_tile_v81(
 *       const float *src_f32        [r0], // [k_tile] FP32 (or NULL -> 0x80 pad)
 *       uint8_t     *dst_u8         [r1], // [k_tile] U8 [1..255] (128 = 0.0f)
 *       uint32_t     k_tile_mult128 [r2]);// multiple of 128 (>= 128)
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_quant_act_u8_tile_v81
    .type  q4_img_hvx_quant_act_u8_tile_v81, @function
q4_img_hvx_quant_act_u8_tile_v81:
{
    r3 = lsr(r2, #7)                    /* n_128 = k_tile / 128 */
    p0 = cmp.gtu(r2, #127)
    if (!p0.new) jumpr:nt r31
    if (!p0.new) r0 = #0
}
{
    p1 = cmp.eq(r0, #0)
    r4 = ##0x80808080
    if (!p1.new) jump:t .Limg_qu8_nonnull
}
{
    v0 = vsplat(r4)
    loop0(.Limg_qu8_zero_loop, r3)
}
    .falign
.Limg_qu8_zero_loop:
{
    vmemu(r1++#1) = v0
}:endloop0
{
    r0 = #0
    jumpr r31
}
.Limg_qu8_nonnull:
{
    r5 = lsr(r2, #5)                    /* n_32 = k_tile / 32 */
    r6 = ##0x7FFFFFFF                   /* abs mask */
    r7 = r0                             /* scan cursor */
    v2 = vxor(v2, v2)                   /* amax acc */
}
{
    v24 = vsplat(r6)
    loop0(.Limg_qu8_max_loop, r5)
}
    .falign
.Limg_qu8_max_loop:
{
    v0 = vmemu(r7++#1)
}
{
    v0 = vand(v0, v24)
}
{
    v2.w = vmax(v2.w, v0.w)
}:endloop0
{ r4 = #64; r5 = #32; r6 = #16; r7 = #8 }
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
    r13 = #0
    r14 = ##0x42FE0000                  /* 127.0f */
}
{
    r4 = vextract(v2, r13)              /* amax (isSolo) */
}
{
    r15 = ##0x3C010204                  /* 1.0f / 127.0f */
    r5 = ##0x3F800000                   /* 1.0f */
}
{
    p1 = cmp.eq(r4, #0)
    r12 = sfmpy(r4, r15)                /* sx = amax / 127.0f */
}
{
    r6 = mux(p1, r5, r4)                /* denom = (amax == 0) ? 1.0f : amax */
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
{ r6  += sfmpy(r9,  r10, p0):scale }    /* r6 = exact 127.0f / amax */
{
    r4 = ##0x4B400000                   /* 12582912.0f round-to-nearest-even magic */
    r5 = #127
    r7 = #-127
}
{
    r8 = ##0x80808080
    v20 = vsplat(r6)                    /* inv_sx */
    v25 = vsplat(r5)                    /* +127 */
}
{
    v26 = vsplat(r7)                    /* -127 */
    v27 = vsplat(r4)                    /* magic */
}
{
    v28 = vsplat(r8)                    /* 0x80 xor (+128 -> [1..255]) */
    loop0(.Limg_qu8_quant_loop, r3)
}
    .falign
.Limg_qu8_quant_loop:
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
    v4.qf32 = vmpy(v0.sf, v20.sf)
}
{
    v2 = vmemu(r0++#1)
    v5.qf32 = vmpy(v1.sf, v20.sf)
}
{
    v3 = vmemu(r0++#1)
    v6.qf32 = vmpy(v2.sf, v20.sf)
    v4.qf32 = vadd(v4.qf32, v27.sf)
}
{
    v7.qf32 = vmpy(v3.sf, v20.sf)
    v5.qf32 = vadd(v5.qf32, v27.sf)
    v4.sf = v4.qf32
}
{
    v6.qf32 = vadd(v6.qf32, v27.sf)
    v5.sf = v5.qf32
    v4.w = vsub(v4.w, v27.w)
}
{
    v7.qf32 = vadd(v7.qf32, v27.sf)
    v6.sf = v6.qf32
    v5.w = vsub(v5.w, v27.w)
}
{
    v7.sf = v7.qf32
    v6.w = vsub(v6.w, v27.w)
    v4.w = vmax(v4.w, v26.w)
}
{
    v7.w = vsub(v7.w, v27.w)
    v5.w = vmax(v5.w, v26.w)
    v4.w = vmin(v4.w, v25.w)
}
{
    v6.w = vmax(v6.w, v26.w)
    v5.w = vmin(v5.w, v25.w)
}
{
    v7.w = vmax(v7.w, v26.w)
    v6.w = vmin(v6.w, v25.w)
    v16.h = vpack(v5.w, v4.w):sat
}
{
    v7.w = vmin(v7.w, v25.w)
}
{
    v17.h = vpack(v7.w, v6.w):sat
}
{
    v16.b = vpack(v17.h, v16.h):sat
}
{
    v16 = vxor(v16, v28)
}
{
    vmemu(r1++#1) = v16
}:endloop0
{
    r0 = r12                            /* return sx */
    jumpr r31
}
    .size q4_img_hvx_quant_act_u8_tile_v81, .-q4_img_hvx_quant_act_u8_tile_v81


/* =========================================================================
 * 10. Wave v1.5.2 L1D-Hot 4-Row Quad U8 Activation Croton Packer
 *
 *   void q4_img_hmx_pack_act_64xK_u8_quad_v81(
 *       const uint8_t *src_4xK_u8     [r0], // [4][k_dim] U8 (128B aligned)
 *       void          *dst_vtcm_q     [r1], // act_crot + q * 128 (128B aligned)
 *       uint32_t       k_dim_mult128  [r2]);// multiple of 128 (>= 128)
 *
 *   0 B stack frame, 0 spills, 0 calls.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hmx_pack_act_64xK_u8_quad_v81
    .type  q4_img_hmx_pack_act_64xK_u8_quad_v81, @function
q4_img_hmx_pack_act_64xK_u8_quad_v81:
{
    r3 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    if (!p0.new) jumpr:nt r31
}
{
    r8  = r0
    r9  = add(r0, r2)
    r6  = #-1
    r7  = #-2
}
{
    r10 = add(r9, r2)
    r14 = #2048
}
{
    r11 = add(r10, r2)
    r12 = r1
    loop0(.Limg_pack_u8q_loop, r3)
}
    .falign
.Limg_pack_u8q_loop:
{
    v0 = vmem(r8++#1)
}
{
    v1.cur = vmem(r9++#1)
    v5:4 = vshuff(v1, v0, r6)
}
{
    v2 = vmem(r10++#1)
}
{
    v3.cur = vmem(r11++#1)
    v7:6 = vshuff(v3, v2, r6)
}
{
    v9:8 = vshuff(v6, v4, r7)
}
{
    v11:10 = vshuff(v7, v5, r7)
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
    jumpr r31
}
    .size q4_img_hmx_pack_act_64xK_u8_quad_v81, .-q4_img_hmx_pack_act_64xK_u8_quad_v81


/* =========================================================================
 * 11. Wave v1.5.2 HVX Int32 Vector Sum Reducer (sum_w / l1_w across K/64)
 *
 *   void q4_img_hvx_sum_u32_vecs_v81(
 *       void       *dst_128b [r0],
 *       const void *src_base [r1],
 *       uint32_t    n_vecs   [r2]);
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_sum_u32_vecs_v81
    .type  q4_img_hvx_sum_u32_vecs_v81, @function
q4_img_hvx_sum_u32_vecs_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    v0 = vxor(v0, v0)
}
{
    loop0(.Limg_sum_u32_loop, r2)
}
    .falign
.Limg_sum_u32_loop:
{
    v1 = vmem(r1++#1)
}
{
    v0.w = vadd(v0.w, v1.w)
}:endloop0
{
    vmem(r0+#0) = v0
    jumpr r31
}
    .size q4_img_hvx_sum_u32_vecs_v81, .-q4_img_hvx_sum_u32_vecs_v81


/* =========================================================================
 * 12. Wave v1.5.2 Fused Sandwich Post-RMSNorm + Residual Add (S3-DiT A7/B6)
 *
 *   void q4_img_hvx_rmsnorm_res_add_f32_v81(
 *       float       *x_inout  [r0], // x[i] += y[i] * inv_rms * eff_w[i]
 *       const float *y_in     [r1], // post-proj vector (not modified -> 0 writeback!)
 *       const float *eff_w    [r2], // effective norm2 * tanh(gate)
 *       uint32_t     d_mult32 [r3], // multiple of 32 (>= 32)
 *       float        inv_d    [r4], // 1.0f / d
 *       float        eps      [r5]);
 *
 *   Eliminates 2 full 20 MiB DDR passes & 2 pool dispatches per S3-DiT block.
 *   0 B stack frame, 0 spills, 0 calls, --strict-qf32-phi & NG-ISA-11 clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_rmsnorm_res_add_f32_v81
    .type  q4_img_hvx_rmsnorm_res_add_f32_v81, @function
q4_img_hvx_rmsnorm_res_add_f32_v81:
{
    r6 = lsr(r3, #5)
    p0 = cmp.gtu(r3, #31)
    if (!p0.new) jumpr:nt r31
    r7 = r1
}
{
    v0 = vxor(v0, v0)
    loop0(.Limg_rnres_ss_loop, r6)
}
    .falign
.Limg_rnres_ss_loop:
{
    v1 = vmemu(r7++#1)
}
{
    v2.qf32 = vmpy(v1.sf, v1.sf)
}
{
    v2.sf = v2.qf32
}
{
    v0.qf32 = vadd(v0.qf32, v2.sf)
}:endloop0
{
    v0.sf = v0.qf32
    r8 = #64; r9 = #32; r10 = #16
}
{
    r11 = #8; r12 = #4
}
    .irp rot, r8, r9, r10, r11, r12
    { v1 = vror(v0, \rot) }
    { v0.qf32 = vadd(v0.sf, v1.sf) }
    { v0.sf = v0.qf32 }
    .endr
{
    v15 = vsplat(r4)                    /* inv_d */
    v6  = vsplat(r5)                    /* eps */
    r8  = ##0x3F000000                  /* 0.5f */
}
{
    v0.qf32 = vmpy(v0.sf, v15.sf)
    r9 = ##0x5F3759DF
}
{
    v0.sf = v0.qf32
    v7 = vsplat(r8)
    v8 = vsplat(r9)
}
{
    v0.qf32 = vadd(v0.sf, v6.sf)
    r10 = ##0x3FC00000                  /* 1.5f */
    r11 = #1
}
{
    v0.sf = v0.qf32
    v9 = vsplat(r10)
}
{
    v11.qf32 = vmpy(v0.sf, v7.sf)
    v10.uw = vlsr(v0.uw, r11)
}
{
    v10.w = vsub(v8.w, v10.w)
}
    /* 3-step NR rsqrt -> exact inv_rms in v10.sf */
{ v1.qf32 = vmpy(v10.sf, v10.sf) }
{ v1.qf32 = vmpy(v11.qf32, v1.qf32) }
{ v1.sf = v1.qf32 }
{ v1.qf32 = vsub(v9.sf, v1.sf) }
{ v1.sf = v1.qf32 }
{ v10.qf32 = vmpy(v10.sf, v1.sf) }
    .rept 2
{ v1.qf32 = vmpy(v10.qf32, v10.qf32) }
{ v1.qf32 = vmpy(v11.qf32, v1.qf32) }
{ v1.sf = v1.qf32 }
{ v1.qf32 = vsub(v9.sf, v1.sf) }
{ v10.qf32 = vmpy(v10.qf32, v1.qf32) }
    .endr
{
    v10.sf = v10.qf32
    v11.sf = v11.qf32                   /* kill .qf32 cleanly */
    r7 = r0                             /* x read cursor */
    loop0(.Limg_rnres_add_loop, r6)
}
    .falign
.Limg_rnres_add_loop:
{
    v1 = vmemu(r1++#1)                  /* y */
}
{
    v2 = vmemu(r2++#1)                  /* eff_w */
    v4.qf32 = vmpy(v1.sf, v10.sf)       /* y * inv_rms */
}
{
    v3 = vmemu(r7++#1)                  /* x */
    v4.sf = v4.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v2.sf)        /* y * inv_rms * eff_w */
}
{
    v3.qf32 = vadd(v4.qf32, v3.sf)      /* x + norm(y) * eff_w */
}
{
    v3.sf = v3.qf32
}
{
    vmemu(r0++#1) = v3
}:endloop0
{
    jumpr r31
}
    .size q4_img_hvx_rmsnorm_res_add_f32_v81, .-q4_img_hvx_rmsnorm_res_add_f32_v81


/* =========================================================================
 * 13. Wave v1.5.2 Batched 128-Dim Q/K Head-Wise RMSNorm (S3-DiT A3)
 *
 *   void q4_img_hvx_qk_rmsnorm_hd128_f32_v81(
 *       float       *x_inout  [r0], // [n_heads, 128] FP32 in-place
 *       const float *w_128    [r1], // [128] FP32 norm weight (hoisted once!)
 *       uint32_t     n_heads  [r2], // number of 128-dim heads
 *       float        eps      [r3],
 *       uint32_t     plus_one [r4]);// 1 = (1+w), 0 = w
 *
 *   Hoists w[0..127] in v20..v23 and processes n_heads in 1 tight loop0.
 *   0 B stack frame, 0 spills, 0 calls, --strict-qf32-phi & NG-ISA-11 clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_qk_rmsnorm_hd128_f32_v81
    .type  q4_img_hvx_qk_rmsnorm_hd128_f32_v81, @function
q4_img_hvx_qk_rmsnorm_hd128_f32_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.gtu(r4, #0)
}
{
    v20 = vmemu(r1+#0)
    r5 = ##0x3F800000                   /* 1.0f */
}
{
    v21 = vmemu(r1+#1)
    v24 = vsplat(r5)                    /* 1.0f */
}
{
    v22 = vmemu(r1+#2)
}
{
    v23 = vmemu(r1+#3)
    if (!p1) jump .Limg_qkn_setup
}
{ v20.qf32 = vadd(v20.sf, v24.sf); v21.qf32 = vadd(v21.sf, v24.sf) }
{ v22.qf32 = vadd(v22.sf, v24.sf); v23.qf32 = vadd(v23.sf, v24.sf) }
{ v20.sf = v20.qf32; v21.sf = v21.qf32 }
{ v22.sf = v22.qf32; v23.sf = v23.qf32 }
.Limg_qkn_setup:
{
    r5 = ##0x3C000000                   /* 1.0f / 128.0f = 0.0078125f */
    r6 = ##0x3F000000                   /* 0.5f */
}
{
    r7 = ##0x5F3759DF                   /* rsqrt magic */
    r8 = ##0x3FC00000                   /* 1.5f */
}
{
    v25 = vsplat(r5)                    /* inv_128 */
    v26 = vsplat(r3)                    /* eps */
}
{
    v27 = vsplat(r6)                    /* 0.5f */
    v28 = vsplat(r7)                    /* magic */
}
{
    v29 = vsplat(r8)                    /* 1.5f */
    r9  = #64; r10 = #32; r11 = #16
}
{
    r12 = #8;  r13 = #4;  r14 = #1
    loop0(.Limg_qkn_loop, r2)
}
    .falign
.Limg_qkn_loop:
{ v0 = vmemu(r0+#0) }
{ v1 = vmemu(r0+#1); v4.qf32 = vmpy(v0.sf, v0.sf) }
{ v2 = vmemu(r0+#2); v5.qf32 = vmpy(v1.sf, v1.sf) }
{ v3 = vmemu(r0+#3); v6.qf32 = vmpy(v2.sf, v2.sf); v4.sf = v4.qf32 }
{ v7.qf32 = vmpy(v3.sf, v3.sf); v5.sf = v5.qf32; v6.sf = v6.qf32 }
{ v4.qf32 = vadd(v4.sf, v5.sf); v7.sf = v7.qf32 }
{ v6.qf32 = vadd(v6.sf, v7.sf); v4.sf = v4.qf32 }
{ v6.sf = v6.qf32 }
{ v4.qf32 = vadd(v4.sf, v6.sf) }
{ v4.sf = v4.qf32 }
    .irp rot, r9, r10, r11, r12, r13
    { v5 = vror(v4, \rot) }
    { v4.qf32 = vadd(v4.sf, v5.sf) }
    { v4.sf = v4.qf32 }
    .endr
{ v4.qf32 = vmpy(v4.sf, v25.sf) }
{ v4.sf = v4.qf32 }
{ v4.qf32 = vadd(v4.sf, v26.sf) }
{ v4.sf = v4.qf32 }
{ v11.qf32 = vmpy(v4.sf, v27.sf); v10.uw = vlsr(v4.uw, r14) }
{ v10.w = vsub(v28.w, v10.w) }
{ v5.qf32 = vmpy(v10.sf, v10.sf) }
{ v5.qf32 = vmpy(v11.qf32, v5.qf32) }
{ v5.sf = v5.qf32 }
{ v5.qf32 = vsub(v29.sf, v5.sf) }
{ v5.sf = v5.qf32 }
{ v10.qf32 = vmpy(v10.sf, v5.sf) }
    .rept 2
{ v5.qf32 = vmpy(v10.qf32, v10.qf32) }
{ v5.qf32 = vmpy(v11.qf32, v5.qf32) }
{ v5.sf = v5.qf32 }
{ v5.qf32 = vsub(v29.sf, v5.sf) }
{ v10.qf32 = vmpy(v10.qf32, v5.qf32) }
    .endr
{ v10.sf = v10.qf32; v5.sf = v5.qf32 }
{ v11.sf = v11.qf32 }
{ v0.qf32 = vmpy(v0.sf, v10.sf) }
{ v1.qf32 = vmpy(v1.sf, v10.sf); v0.sf = v0.qf32 }
{ v2.qf32 = vmpy(v2.sf, v10.sf); v1.sf = v1.qf32 }
{ v3.qf32 = vmpy(v3.sf, v10.sf); v2.sf = v2.qf32 }
{ v0.qf32 = vmpy(v0.sf, v20.sf); v3.sf = v3.qf32 }
{ v1.qf32 = vmpy(v1.sf, v21.sf); v0.sf = v0.qf32 }
{ v2.qf32 = vmpy(v2.sf, v22.sf); v1.sf = v1.qf32 }
{ v3.qf32 = vmpy(v3.sf, v23.sf); v2.sf = v2.qf32 }
{ v3.sf = v3.qf32 }
{ vmemu(r0+#0) = v0 }
{ vmemu(r0+#1) = v1 }
{ vmemu(r0+#2) = v2 }
{ vmemu(r0+#3) = v3; r0 = add(r0, #512) }:endloop0
{
    jumpr r31
}
    .size q4_img_hvx_qk_rmsnorm_hd128_f32_v81, .-q4_img_hvx_qk_rmsnorm_hd128_f32_v81


/* =========================================================================
 * 14. Fix #1 (Turbo Wave): Fused Register-Resident SageAttention G=128
 *     K-Block Center + Symmetric S8 Quantizer (ZERO 32 KiB k_f32 L1D bounce!)
 *
 *   void q4_img_hvx_kblk_center_quant_s8_v81(
 *       const float *k_base        [r0], // K row 0 (vmemu safe)
 *       uint32_t     k_stride_b    [r1], // byte stride between tokens
 *       const float *k_mean_128    [r2], // [128] FP32 mean (128B aligned)
 *       int8_t      *dst_s8_64x128 [r3], // [kv][128] int8 (128B aligned)
 *       float       *dst_sk_64     [r4], // [kv] FP32 scales
 *       uint32_t     kv            [r5]);// 1..64 valid rows
 *
 *   Hoists k_mean[0..127] ONCE in v20..v23; 0 B stack frame, 0 spills, 0 calls,
 *   branchless amax==0 guard, --strict-qf32-phi & NG-ISA-12 clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_kblk_center_quant_s8_v81
    .type  q4_img_hvx_kblk_center_quant_s8_v81, @function
q4_img_hvx_kblk_center_quant_s8_v81:
{
    p0 = cmp.gtu(r5, #0)
    if (!p0.new) jumpr:nt r31
    r6 = ##0x7FFFFFFF
}
{
    v20 = vmem(r2+#0)                   /* k_mean[0..31] */
    v24 = vsplat(r6)                    /* abs mask */
    r7 = #127
}
{
    v21 = vmem(r2+#1)                   /* k_mean[32..63] */
    v25 = vsplat(r7)                    /* +127 */
    r8 = #-127
}
{
    v22 = vmem(r2+#2)                   /* k_mean[64..95] */
    v26 = vsplat(r8)                    /* -127 */
    r9 = ##0x4B400000                   /* 12582912.0f RNE magic */
}
{
    v23 = vmem(r2+#3)                   /* k_mean[96..127] */
    v27 = vsplat(r9)                    /* magic */
    loop0(.Limg_kq_loop, r5)
}
    .falign
.Limg_kq_loop:
{
    v0 = vmemu(r0+#0)
}
{
    v1 = vmemu(r0+#1)
    v0.qf32 = vsub(v0.sf, v20.sf)
}
{
    v2 = vmemu(r0+#2)
    v1.qf32 = vsub(v1.sf, v21.sf)
}
{
    v3 = vmemu(r0+#3)
    v2.qf32 = vsub(v2.sf, v22.sf)
    r0 = add(r0, r1)
}
{
    v3.qf32 = vsub(v3.sf, v23.sf)
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
    v2.sf = v2.qf32
    v4 = vand(v0, v24)
}
{
    v3.sf = v3.qf32
    v5 = vand(v1, v24)
    v6 = vand(v2, v24)
}
{
    v4.w = vmax(v4.w, v5.w)
}
{
    v7 = vand(v3, v24)
    r6 = #64; r7 = #32
}
{
    v6.w = vmax(v6.w, v7.w)
    r8 = #16; r9 = #8
}
{
    v4.w = vmax(v4.w, v6.w)
    r10 = #4; r13 = #0
}
{ v5 = vror(v4, r6) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r7) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r8) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r9) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r10) }
{ v4.w = vmax(v4.w, v5.w) }
{
    r6 = vextract(v4, r13)              /* amax (isSolo) */
}
{
    r15 = ##0x3C010204                  /* 1.0f / 127.0f */
    p1 = cmp.eq(r6, #0)
}
{
    r12 = sfmpy(r6, r15)                /* sk = amax / 127.0f */
    memw(r4++#4) = r12.new
    r7 = ##0x3F800000                   /* 1.0f */
}
{
    r8 = ##0x42FE0000                   /* 127.0f */
    r6 = mux(p1, r7, r6)                /* denom = (amax==0) ? 1.0f : amax */
    r11 = r7                            /* 1.0f */
}
{
    r9 = sffixupn(r8, r6)
    r10, p0 = sfrecipa(r8, r6)
}
{
    r13 = sffixupd(r8, r6)
    r12 = and(r9, ##0x80000000)
    r14 = r9
}
{ r7  -= sfmpy(r13, r10):lib }
{ r10 += sfmpy(r7,  r10):lib }
{ r12 += sfmpy(r9,  r10):lib; r11 -= sfmpy(r13, r10):lib }
{ r14 -= sfmpy(r13, r12):lib; r10 += sfmpy(r11, r10):lib }
{ r12 += sfmpy(r14, r10):lib }
{ r9  -= sfmpy(r12, r13):lib }
{ r12 += sfmpy(r9,  r10, p0):scale }    /* r12 = exact 127.0f / denom */
{
    v28 = vsplat(r12)
}
{
    v4.qf32 = vmpy(v0.sf, v28.sf)
}
{
    v5.qf32 = vmpy(v1.sf, v28.sf)
    v4.qf32 = vadd(v4.qf32, v27.sf)
}
{
    v6.qf32 = vmpy(v2.sf, v28.sf)
    v5.qf32 = vadd(v5.qf32, v27.sf)
    v4.sf = v4.qf32
}
{
    v7.qf32 = vmpy(v3.sf, v28.sf)
    v6.qf32 = vadd(v6.qf32, v27.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.qf32, v27.sf)
    v6.sf = v6.qf32
    v4.w = vsub(v4.w, v27.w)
}
{
    v7.sf = v7.qf32
    v5.w = vsub(v5.w, v27.w)
    v4.w = vmax(v4.w, v26.w)
}
{
    v6.w = vsub(v6.w, v27.w)
    v5.w = vmax(v5.w, v26.w)
    v4.w = vmin(v4.w, v25.w)
}
{
    v7.w = vsub(v7.w, v27.w)
    v6.w = vmax(v6.w, v26.w)
    v5.w = vmin(v5.w, v25.w)
}
{
    v7.w = vmax(v7.w, v26.w)
    v6.w = vmin(v6.w, v25.w)
    v16.h = vpack(v5.w, v4.w):sat
}
{
    v7.w = vmin(v7.w, v25.w)
}
{
    v17.h = vpack(v7.w, v6.w):sat
}
{
    v16.b = vpack(v17.h, v16.h):sat
}
{
    vmem(r3++#1) = v16
}:endloop0
{
    jumpr r31
}
    .size q4_img_hvx_kblk_center_quant_s8_v81, .-q4_img_hvx_kblk_center_quant_s8_v81


/* =========================================================================
 * 15. Fix #1a (Turbo Wave): Fused Direct-VTCM O_crot Slice Unpack + Online
 *     o_acc Rescale/Accumulate + Optional Final 1/l Normalize & Store to O
 *
 *   void q4_img_hvx_attn_oacc_slice_v81(
 *       const void  *oc_half_rp0   [r0],     // VTCM oc + half*8192 + rp0*128
 *       const float *sc_v_128      [r1],     // [128] FP32 V col scales (128B)
 *       const float *alpha_rows    [r2],     // &alp[r0]
 *       const float *beta_rows     [r3],     // &bet[r0]
 *       float       *o_acc_rows    [r4],     // &o_acc[r0][0] (128B, stride 512B)
 *       uint32_t     n_rows        [r5],     // 1..32 rows in this half (r0 even)
 *       const float *l_state_rows  [sp+0],   // NULL unless final_store!
 *       float       *o_dst_base    [sp+4],   // NULL unless final_store!
 *       uint32_t     o_dst_stride_b[sp+8]);  // token stride in O (bytes)
 *
 *   Kills 4x redundant unpack, 8 KiB o_half_l/r scratch, 2nd o_acc pass,
 *   and final memcpy(O). 32 B frame, 0 inner spills, 0 calls, NG-ISA-11b
 *   non-FTZ FP16->FP32, --strict-qf32-phi clean.
 * ========================================================================= */
.macro Q4_IMG_OACC_ROW128 v_lo64, v_hi64, lbl
{
    r2 = memw(r18++#4)                  /* alpha */
    r3 = memw(r19++#4)                  /* beta */
    r8 = ##0x3F800000                   /* 1.0f */
}
{
    p0 = cmp.eq(r2, r8)                 /* a == 1.0f */
    p1 = cmp.eq(r3, #0)                 /* b == 0.0f */
    p2 = cmp.eq(r21, #0)                /* !final_store */
}
{
    p0 = and(p0, p1)
    r7 = #-4                            /* vshuff ctrl */
    r14 = #16
    r15 = #13
}
{
    p0 = and(p0, p2)
    if (p0.new) jump:nt \lbl\()_skip
}
{
    v29 = vsplat(r2)                    /* a */
    v30 = vsplat(r3)                    /* b */
}
    /* Compute b * sc_v[0..127] -> v12..v15 (exact .sf) */
{
    v12.qf32 = vmpy(v20.sf, v30.sf)
    v1:0.uw = vzxt(\v_lo64\().uh)       /* decode cols 0..63 */
}
{
    v13.qf32 = vmpy(v21.sf, v30.sf)
    v1:0 = vshuff(v1, v0, r7)
}
{
    v14.qf32 = vmpy(v22.sf, v30.sf)
    v12.sf = v12.qf32
    v2 = vand(v0, v24)                  /* sign0 */
}
{
    v15.qf32 = vmpy(v23.sf, v30.sf)
    v13.sf = v13.qf32
    v3 = vand(v0, v25)                  /* em0 */
}
{
    v14.sf = v14.qf32
    v4 = vand(v1, v24)                  /* sign1 */
    v5 = vand(v1, v25)                  /* em1 */
}
{
    v15.sf = v15.qf32
    v2.w = vasl(v2.w, r14)
    v6.w = vadd(v3.w, v27.w)
}
{
    v4.w = vasl(v4.w, r14)
    v7.w = vadd(v5.w, v27.w)
    v6.w = vasl(v6.w, r15)
    v8 = vor(v28, v3)
}
{
    v7.w = vasl(v7.w, r15)
    v9 = vor(v28, v5)
    q0 = vcmp.gt(v26.w, v3.w)
    q1 = vcmp.gt(v26.w, v5.w)
}
{
    v8.qf32 = vsub(v8.sf, v28.sf)
    v9.qf32 = vsub(v9.sf, v28.sf)
    v10 = vmem(r20+#0)                  /* o_acc[0..31] */
}
{
    v8.sf = v8.qf32
    v9.sf = v9.qf32
    v11 = vmem(r20+#1)                  /* o_acc[32..63] */
}
{
    v0 = vmux(q0, v8, v6)
    v1 = vmux(q1, v9, v7)
    v10.qf32 = vmpy(v10.sf, v29.sf)     /* a * o_acc[0..31] */
}
{
    v0 = vor(v0, v2)
    v1 = vor(v1, v4)
    v11.qf32 = vmpy(v11.sf, v29.sf)     /* a * o_acc[32..63] */
}
{
    v0.qf32 = vmpy(v0.sf, v12.sf)       /* (b*sc_v0) * o_f16[0..31] */
    v5:4.uw = vzxt(\v_hi64\().uh)       /* start cols 64..127 decode */
}
{
    v1.qf32 = vmpy(v1.sf, v13.sf)       /* (b*sc_v1) * o_f16[32..63] */
    v5:4 = vshuff(v5, v4, r7)
}
{
    v0.qf32 = vadd(v10.qf32, v0.qf32)
    v1.qf32 = vadd(v11.qf32, v1.qf32)
    v2 = vand(v4, v24)                  /* sign2 */
    v3 = vand(v4, v25)                  /* em2 */
}
{
    v0.sf = v0.qf32                     /* new o_acc[0..31] */
    v1.sf = v1.qf32                     /* new o_acc[32..63] */
    v6 = vand(v5, v24)                  /* sign3 */
    v7 = vand(v5, v25)                  /* em3 */
}
{
    v10.sf = v10.qf32                   /* clear qf32 */
    v11.sf = v11.qf32                   /* clear qf32 */
    v8.w = vadd(v3.w, v27.w)
    v9.w = vadd(v7.w, v27.w)
}
{
    v2.w = vasl(v2.w, r14)
    v6.w = vasl(v6.w, r14)
}
{
    v8.w = vasl(v8.w, r15)
    v10 = vor(v28, v3)
    v9.w = vasl(v9.w, r15)
    v11 = vor(v28, v7)
}
{
    q0 = vcmp.gt(v26.w, v3.w)
    q1 = vcmp.gt(v26.w, v7.w)
}
{
    v10.qf32 = vsub(v10.sf, v28.sf)
    v11.qf32 = vsub(v11.sf, v28.sf)
    v12 = vmem(r20+#2)                  /* o_acc[64..95] */
}
{
    v10.sf = v10.qf32
    v11.sf = v11.qf32
    v13 = vmem(r20+#3)                  /* o_acc[96..127] */
}
{
    v4 = vmux(q0, v10, v8)
    v5 = vmux(q1, v11, v9)
    v12.qf32 = vmpy(v12.sf, v29.sf)     /* a * o_acc[64..95] */
}
{
    v4 = vor(v4, v2)
    v5 = vor(v5, v6)
    v13.qf32 = vmpy(v13.sf, v29.sf)     /* a * o_acc[96..127] */
}
{
    v4.qf32 = vmpy(v4.sf, v14.sf)       /* (b*sc_v2) * o_f16[64..95] */
}
{
    v5.qf32 = vmpy(v5.sf, v15.sf)       /* (b*sc_v3) * o_f16[96..127] */
    v4.qf32 = vadd(v12.qf32, v4.qf32)
}
{
    v5.qf32 = vadd(v13.qf32, v5.qf32)
    v4.sf = v4.qf32                     /* new o_acc[64..95] */
}
{
    v5.sf = v5.qf32                     /* new o_acc[96..127] */
    v12.sf = v12.qf32                   /* clear qf32 */
}
{
    v13.sf = v13.qf32                   /* clear qf32 */
    p2 = cmp.eq(r21, #0)
    if (!p2.new) jump:nt \lbl\()_final
}
{ vmem(r20+#0) = v0 }
{ vmem(r20+#1) = v1 }
{ vmem(r20+#2) = v4 }
{
    vmem(r20+#3) = v5
    r20 = add(r20, #512)
    jump \lbl\()_done
}
\lbl\()_final:
{
    r8 = memw(r21++#4)                  /* l_state[r] */
    r10 = ##0x7F7FFFFF
}
{
    r9 = add(r8, #-1)
    r7 = ##0x3F800000                   /* 1.0f */
}
{
    p1 = cmp.gtu(r10, r9)               /* ls > 0 && isfinite(ls) */
    r11 = r7                            /* 1.0f */
    r2 = r7                             /* 1.0f numerator */
}
{
    r6 = mux(p1, r8, r7)                /* denom = valid ? ls : 1.0f */
}
{
    r9 = sffixupn(r2, r6)
    r10, p0 = sfrecipa(r2, r6)
}
{
    r13 = sffixupd(r2, r6)
    r12 = and(r9, ##0x80000000)
    r14 = r9
}
{ r7  -= sfmpy(r13, r10):lib }
{ r10 += sfmpy(r7,  r10):lib }
{ r12 += sfmpy(r9,  r10):lib; r11 -= sfmpy(r13, r10):lib }
{ r14 -= sfmpy(r13, r12):lib; r10 += sfmpy(r11, r10):lib }
{ r12 += sfmpy(r14, r10):lib }
{ r9  -= sfmpy(r12, r13):lib }
{ r12 += sfmpy(r9,  r10, p0):scale }    /* 1.0f / denom */
{
    r13 = #0
    r12 = mux(p1, r12, r13)             /* inv_l = valid ? (1/ls) : 0.0f */
}
{
    v31 = vsplat(r12)
}
{
    v0.qf32 = vmpy(v0.sf, v31.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v31.sf)
    v0.sf = v0.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v31.sf)
    v1.sf = v1.qf32
}
{
    v5.qf32 = vmpy(v5.sf, v31.sf)
    v4.sf = v4.qf32
    vmemu(r22+#0) = v0
}
{
    v5.sf = v5.qf32
    vmemu(r22+#1) = v1
}
{
    vmemu(r22+#2) = v4
}
{
    vmemu(r22+#3) = v5
    r22 = add(r22, r23)
    r20 = add(r20, #512)
}
{
    jump \lbl\()_done
}
\lbl\()_skip:
{
    r20 = add(r20, #512)
}
\lbl\()_done:
.endm

    .p2align 5
    .globl q4_img_hvx_attn_oacc_slice_v81
    .type  q4_img_hvx_attn_oacc_slice_v81, @function
q4_img_hvx_attn_oacc_slice_v81:
{
    p0 = cmp.gtu(r5, #0)
    if (!p0.new) jumpr:nt r31
    r6 = memw(r29+#0)                   /* l_state_rows */
    r7 = memw(r29+#4)                   /* o_dst_base */
}
{
    r8 = memw(r29+#8)                   /* o_dst_stride_b */
    allocframe(#32)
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
    r16 = r0                            /* oc_c0_l */
    r17 = add(r0, ##4096)               /* oc_c1_l */
    r18 = r2                            /* alpha_rows */
    r19 = r3                            /* beta_rows */
}
{
    r20 = r4                            /* o_acc_rows */
    r21 = r6                            /* l_state_rows */
    r22 = r7                            /* o_dst_base */
    r23 = r8                            /* o_dst_stride_b */
}
    /* Hoist sc_v[0..127] (v20..v23) and non-FTZ FP16 constants (v24..v28) ONCE */
{
    v20 = vmem(r1+#0)
    r6 = ##0x00008000
}
{
    v21 = vmem(r1+#1)
    v24 = vsplat(r6)
    r7 = ##0x00007FFF
}
{
    v22 = vmem(r1+#2)
    v25 = vsplat(r7)
    r8 = ##0x00000400
}
{
    v23 = vmem(r1+#3)
    v26 = vsplat(r8)
    r9 = ##0x0001C000
}
{
    v27 = vsplat(r9)
    r10 = ##0x3F000000
}
{
    v28 = vsplat(r10)
    r1 = r5                             /* rem_rows = n_rows */
}
    .falign
.Limg_oacc_pair_loop:
{
    r2 = #2048
    r6 = #-2
    v0 = vmem(r16+#0)                   /* c0 left */
}
{
    r3 = add(r16, r2)
    v4 = vmem(r17+#0)                   /* c1 left */
}
{
    v1.cur = vmem(r3+#0)                /* c0 right */
    v3:2 = vdeal(v1, v0, r6)            /* v2=even[0..63], v3=odd[0..63] */
    r3 = add(r17, r2)
    r16 = add(r16, #128)
}
{
    v5.cur = vmem(r3+#0)                /* c1 right */
    v7:6 = vdeal(v5, v4, r6)            /* v6=even[64..127], v7=odd[64..127] */
    r17 = add(r17, #128)
}
{
    v16 = v2                            /* save even[0..63] (unclobbered by macro) */
    v17 = v6                            /* save even[64..127] (v6 is clobbered!) */
}
{
    v18 = v3                            /* save odd[0..63] */
    v19 = v7                            /* save odd[64..127] */
}
    Q4_IMG_OACC_ROW128 v16, v17, .Loacc_even
{
    r1 = add(r1, #-1)
    if (cmp.eq(r1.new, #0)) jump:nt .Limg_oacc_done
}
    Q4_IMG_OACC_ROW128 v18, v19, .Loacc_odd
{
    r1 = add(r1, #-1)
    if (cmp.gtu(r1.new, #0)) jump:t .Limg_oacc_pair_loop
}
.Limg_oacc_done:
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
    .size q4_img_hvx_attn_oacc_slice_v81, .-q4_img_hvx_attn_oacc_slice_v81


/* =========================================================================
 * 16. I1 (MobiInfer#522) Direct Interleaved S->P + Paired vlut16 exp2_f16_le0_x2
 *     - q4_img_hvx_exp2_f16_le0_x2_v81 (standalone 128-lane unit-testable kernel)
 *     - q4_img_hvx_attn_sm4_packp_sage_v81 (Sage G=128 U8xS8, 8 KiB s_crot)
 *     - q4_img_hvx_attn_sm4_packp_fp16_v81 (FP16 8 KiB s_crot)
 *
 *   Expects r0 = const q4_img_attn_sm_arg_t *arg.
 *   Hoists sc_k[0..63] (v20..v21) & all vlut16/softmax constants (v22..v31) ONCE
 *   per worker slice; packs row A & B directly into HMX interleaved p_crot
 *   (0 vdeal, 0 vshuff, 0 DDR scores bounce, 0 NaN leaks, 0 subnormals,
 *   0 inner spills, 0 calls, --strict-qf32-phi & NG-ISA-11 clean!).
 * ========================================================================= */

    .section .rodata
    .p2align 7
.Limg_exp2_f16_le0_lut16:
    .hword 0x2680, 0x0000, 0x2113, 0x0000, 0x1ba4, 0x0000, 0x19b2, 0x0000
    .hword 0x123f, 0x0000, 0x0e49, 0x0000, 0x0bd0, 0x0000, 0x0456, 0x0000
    .hword 0xff58, 0x0000, 0xfb58, 0x0000, 0xf5d5, 0x0000, 0xef4f, 0x0000
    .hword 0xe946, 0x0000, 0xe1ba, 0x0000, 0xd92b, 0x0000, 0xd118, 0x0000
    .space 64, 0
    .text

/* Standalone 128-lane paired vlut16 exp2_f16_le0_x2 (NaN-safe, subnormal-FTZ):
 *   void q4_img_hvx_exp2_f16_le0_x2_v81(const uint16_t *x0 [r0], const uint16_t *x1 [r1],
 *                                       uint16_t *p0 [r2], uint16_t *p1 [r3]); */
    .p2align 5
    .globl q4_img_hvx_exp2_f16_le0_x2_v81
    .type  q4_img_hvx_exp2_f16_le0_x2_v81, @function
q4_img_hvx_exp2_f16_le0_x2_v81:
{
    v0 = vmemu(r0+#0)
    r4 = add(pc, ##.Limg_exp2_f16_le0_lut16@PCREL)
}
{
    v1 = vmemu(r1+#0)
    r5 = ##0x80008000
}
{
    v23 = vmem(r4+#0)                   /* 16-entry vlut16 table */
    v25 = vsplat(r5)                    /* 0x80008000 sign mask */
    r6 = ##0xCB80CB80
}
{
    v26 = vsplat(r6)                    /* -15.0h clamp */
    v30 = vxor(v30, v30)                /* 0.0h */
    r7 = ##0x7C017C01                   /* lowest +NaN FP16 pattern (v79/v81/v85 exact!) */
}
{
    v27 = vsplat(r7)                    /* 0x7C017C01 */
    r7 = ##0x28002800                   /* *1024 exponent add */
}
{
    q0 = vcmp.gt(v27.uh, v0.uh)         /* 1 iff [+0.0..+Inf]; 0 for all 2046 +/-NaN & <=-0.0 */
    q1 = vcmp.gt(v27.uh, v1.uh)
    r8 = ##0x007F007F
}
{
    v27 = vsplat(r7)                    /* 0x28002800 */
    v28 = vsplat(r8)                    /* 0x007F007F */
    r9 = ##0x003F003F
}
{
    v0 = vmux(q0, v30, v0)
    v1 = vmux(q1, v30, v1)
    r10 = ##0x3C003C00
}
{
    v0 = vor(v0, v25)
    v1 = vor(v1, v25)
    v16 = vsplat(r9)                    /* 0x003F003F */
}
{
    v0.uh = vmin(v0.uh, v26.uh)
    v1.uh = vmin(v1.uh, v26.uh)
    v29 = vsplat(r10)                   /* 1.0h */
    r6 = #6
}
{
    v0.h = vadd(v0.h, v27.h)
    v1.h = vadd(v1.h, v27.h)
    r11 = ##0x03FF03FF
}
{
    v17 = vsplat(r11)                   /* subnormal flush threshold */
    v0.h = v0.hf
    r7 = #0
}
{
    v1.h = v1.hf
}
{
    v2.h = vasr(v0.h, r6)
}
{
    v3.h = vasr(v1.h, r6)
}
{
    v2.b = vshuffe(v3.b, v2.b)
    v12 = vand(v0, v16)
}
{
    v15:14.h = vlut16(v2.b, v23.h, r7):nomatch
    v13 = vand(v1, v16)
}
{
    v8 = vand(v14, v28)
    v9 = vand(v15, v28)
}
{
    v14.h = vmpy(v14.h, v12.h):<<1:rnd:sat
    v0.h  = vadd(v0.h, v29.h)
}
{
    v15.h = vmpy(v15.h, v13.h):<<1:rnd:sat
    v1.h  = vadd(v1.h, v29.h)
}
{
    v8.h = vadd(v8.h, v14.h)
    v9.h = vadd(v9.h, v15.h)
}
{
    v14.h = vsub(v0.h, v8.h)
    v15.h = vsub(v1.h, v9.h)
}
{
    q0 = vcmp.gt(v14.uh, v17.uh)
    q1 = vcmp.gt(v15.uh, v17.uh)
}
{
    v14 = vmux(q0, v14, v30)
    v15 = vmux(q1, v15, v30)
}
{
    vmemu(r2+#0) = v14
}
{
    vmemu(r3+#0) = v15
    jumpr r31
}
    .size q4_img_hvx_exp2_f16_le0_x2_v81, .-q4_img_hvx_exp2_f16_le0_x2_v81

/* Direct Interleaved 2-row max64 + paired vlut16 exp2_f16_le0_x2 + direct VTCM
 * p_crot store (0 vdeal, 0 vshuff!) + exact FP32 l_blk sum.
 *   Inputs:  v0,v1 = row A [0..31],[32..63]; v2,v3 = row B [0..31],[32..63]
 *            v22=log2e, v23=vlut16_lut, v24=magic, v25=0x80008000, v26=0xCB80CB80,
 *            v27=0x28002800, v28=0x007F007F, v29=1.0h, v30=0
 *            r20 = p_dst_lo (col 0..31), r21 = p_dst_hi (col 32..63)
 *            p_off = #0 (Pair 0: r0,r1) or #1 (Pair 1: r2,r3)
 *   Preserves: v4..v7, v18..v31, r16..r23
 *   Outputs: r8 = mA, r9 = mB, r10 = lA, r11 = lB */
.macro Q4_IMG_SM_PAIR_PACKP p_off
{
    q0 = vcmp.gt(v0.sf, v1.sf)
    q1 = vcmp.gt(v2.sf, v3.sf)
    r4 = #64; r5 = #32
}
{
    v8 = vmux(q0, v0, v1)
    v9 = vmux(q1, v2, v3)
    r6 = #16; r7 = #8
}
{
    r12 = #4; r13 = #0
}
    .irp rot, r4, r5, r6, r7, r12
    { v10 = vror(v8, \rot) }
    { v11 = vror(v9, \rot); q0 = vcmp.gt(v8.sf, v10.sf) }
    { q1 = vcmp.gt(v9.sf, v11.sf); v8 = vmux(q0, v8, v10) }
    { v9 = vmux(q1, v9, v11) }
    .endr
{ r8 = vextract(v8, r13) }              /* mA */
{ r9 = vextract(v9, r13) }              /* mB */
{
    v0.qf32 = vsub(v0.sf, v8.sf)        /* sA_lo - mA */
    v1.qf32 = vsub(v1.sf, v8.sf)        /* sA_hi - mA */
    r14 = ##0xEFA18F08                  /* -1.0e29f */
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
    r15 = ##0xC1800000                  /* -16.0f (all-masked sentinel -> 0.0h) */
}
{
    v16 = vsplat(r14)                   /* -1.0e29f */
    v17 = vsplat(r15)                   /* -16.0f */
    v2.qf32 = vsub(v2.sf, v9.sf)        /* sB_lo - mB */
    v3.qf32 = vsub(v3.sf, v9.sf)        /* sB_hi - mB */
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
    q2 = vcmp.gt(v8.sf, v16.sf)         /* rowA_ok */
    q3 = vcmp.gt(v9.sf, v16.sf)         /* rowB_ok */
}
{
    v0 = vmux(q2, v0, v17)
    v1 = vmux(q2, v1, v17)
}
{
    v2 = vmux(q3, v2, v17)
    v3 = vmux(q3, v3, v17)
    v8.qf32 = vmpy(v0.sf, v22.sf)       /* xA_lo */
}
{
    v9.qf32 = vmpy(v2.sf, v22.sf)       /* xB_lo */
    r6 = #6
    r14 = ##0x003F003F
}
{
    v12.qf32 = vmpy(v1.sf, v22.sf)      /* xA_hi */
    r15 = ##0x03FF03FF
}
{
    v13.qf32 = vmpy(v3.sf, v22.sf)      /* xB_hi */
    v10.hf = v9:8.qf32                  /* DIRECT interleaved p_left  [xA_lo, xB_lo] */
}
{
    v11.hf = v13:12.qf32                /* DIRECT interleaved p_right [xA_hi, xB_hi] */
    v16 = vsplat(r14)                   /* 0x003F003F */
    r14 = ##0x7C017C01                  /* lowest +NaN FP16 pattern (v79/v81/v85 exact!) */
}
{
    v17 = vsplat(r14)                   /* 0x7C017C01 */
    r7 = #0                             /* vlut16 bank select r0..r7 */
}
{
    q0 = vcmp.gt(v17.uh, v10.uh)        /* 1 iff [+0.0..+Inf]; 0 for all 2046 +/-NaN & <=-0.0 */
    q1 = vcmp.gt(v17.uh, v11.uh)
}
{
    v17 = vsplat(r15)                   /* 0x03FF03FF subnormal flush threshold */
    v10 = vmux(q0, v30, v10)
    v11 = vmux(q1, v30, v11)
}
{
    v10 = vor(v10, v25)
    v11 = vor(v11, v25)
}
{
    v10.uh = vmin(v10.uh, v26.uh)       /* clamp to -15.0h (incl. -Inf & +/-NaN!) */
    v11.uh = vmin(v11.uh, v26.uh)
}
{
    v10.h = vadd(v10.h, v27.h)          /* *1024 exact exponent add */
    v11.h = vadd(v11.h, v27.h)
}
{
    v10.h = v10.hf                      /* q0 */
}
{
    v11.h = v11.hf                      /* q1 */
}
{
    v12.h = vasr(v10.h, r6)             /* i0 = q0 >> 6 */
}
{
    v13.h = vasr(v11.h, r6)             /* i1 = q1 >> 6 */
}
{
    v12.b = vshuffe(v13.b, v12.b)       /* idx01 */
    v0 = vand(v10, v16)                 /* r0 = q0 & 0x3F */
}
{
    v15:14.h = vlut16(v12.b, v23.h, r7):nomatch
    v1 = vand(v11, v16)                 /* r1 = q1 & 0x3F */
}
{
    v8 = vand(v14, v28)                 /* l0 & 0x7F */
    v9 = vand(v15, v28)                 /* l1 & 0x7F */
}
{
    v14.h = vmpy(v14.h, v0.h):<<1:rnd:sat
    v10.h = vadd(v10.h, v29.h)          /* q0 + 1.0h */
}
{
    v15.h = vmpy(v15.h, v1.h):<<1:rnd:sat
    v11.h = vadd(v11.h, v29.h)          /* q1 + 1.0h */
}
{
    v8.h = vadd(v8.h, v14.h)            /* c0 */
    v9.h = vadd(v9.h, v15.h)            /* c1 */
}
{
    v14.h = vsub(v10.h, v8.h)           /* p_left raw */
    v15.h = vsub(v11.h, v9.h)           /* p_right raw */
}
{
    q0 = vcmp.gt(v14.uh, v17.uh)        /* flush subnormals (< 0x0400 -> 0) */
    q1 = vcmp.gt(v15.uh, v17.uh)
}
{
    v14 = vmux(q0, v14, v30)            /* p_left final */
    v15 = vmux(q1, v15, v30)            /* p_right final */
}
{
    vmem(r20+\p_off) = v14              /* DIRECT VTCM p_crot left (cols 0..31) */
    v1:0.qf32 = vmpy(v14.hf, v29.hf)    /* widen: v0=pA[0..31], v1=pB[0..31] */
    r6 = #16; r7 = #8                   /* restore vror shifts for sum reduction */
}
{
    vmem(r21+\p_off) = v15              /* DIRECT VTCM p_crot right (cols 32..63) */
    v3:2.qf32 = vmpy(v15.hf, v29.hf)    /* widen: v2=pA[32..63], v3=pB[32..63] */
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
{
    v0.qf32 = vadd(v0.sf, v2.sf)        /* pA partial sum [0..31] */
    v1.qf32 = vadd(v1.sf, v3.sf)        /* pB partial sum [0..31] */
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
    .irp rot, r4, r5, r6, r7, r12
    { v2 = vror(v0, \rot) }
    { v3 = vror(v1, \rot); v0.qf32 = vadd(v0.sf, v2.sf) }
    { v1.qf32 = vadd(v1.sf, v3.sf); v0.sf = v0.qf32 }
    { v1.sf = v1.qf32 }
    .endr
{ r10 = vextract(v0, r13) }             /* lA */
{ r11 = vextract(v1, r13) }             /* lB */
.endm

/* 4-row simultaneous FP32 online softmax update (m_state, l_state, alpha, beta).
 *   Inputs:  v18 = [mb0, mb1, mb2, mb3], v19 = [lb0, lb1, lb2, lb3]
 *            v22 = log2(e), v24 = magic, v30 = 0
 *            r16 = arg ptr, r18 = r0*4 (byte offset into m/l/alpha/beta)
 *   Preserves: v20..v31, r16..r23. Zero stack accesses, zero branches! */
.macro Q4_IMG_SM4_ONLINE_UPDATE
{
    r4 = memw(r16+#16)                  /* m_state */
    r5 = memw(r16+#20)                  /* l_state */
    r14 = #124                          /* vror -4 */
}
{
    r4 = add(r4, r18)                   /* &m_state[r0] */
    r5 = add(r5, r18)                   /* &l_state[r0] */
}
{
    r6 = memw(r4+#12)                   /* mo3 */
    r7 = memw(r4+#8)                    /* mo2 */
}
{
    r8 = memw(r4+#4)                    /* mo1 */
    r9 = memw(r4+#0)                    /* mo0 */
}
{ v0.w = vinsert(r6) }
{ v0 = vror(v0, r14) }
{ v0.w = vinsert(r7) }
{ v0 = vror(v0, r14) }
{ v0.w = vinsert(r8) }
{ v0 = vror(v0, r14) }
{ v0.w = vinsert(r9) }                  /* v0 = [mo0, mo1, mo2, mo3] */
{
    r6 = memw(r5+#12)                   /* lo3 */
    r7 = memw(r5+#8)                    /* lo2 */
}
{
    r8 = memw(r5+#4)                    /* lo1 */
    r9 = memw(r5+#0)                    /* lo0 */
}
{ v1.w = vinsert(r6) }
{ v1 = vror(v1, r14) }
{ v1.w = vinsert(r7) }
{ v1 = vror(v1, r14) }
{ v1.w = vinsert(r8) }
{ v1 = vror(v1, r14) }
{ v1.w = vinsert(r9) }                  /* v1 = [lo0, lo1, lo2, lo3] */
{
    r6 = ##0xEFA18F08                   /* -1.0e29f */
    r7 = ##0x38000000                   /* 2^-15 min valid block mass guard */
}
{
    v2 = vsplat(r6)                     /* -1.0e29f */
    v3 = vsplat(r7)                     /* 2^-15 */
    r8 = ##0xC2AEAC4A                   /* -87.3365f */
}
{
    q0 = vcmp.gt(v18.sf, v2.sf)         /* mb > -1e29f */
    q3 = vcmp.gt(v19.sf, v3.sf)         /* lb > 2^-15 (subnormal mass guard) */
    v3 = vsplat(r8)                     /* -87.3365f */
}
{
    q0 = and(q0, q3)                    /* q_valid: (mb > -1e29f) && (lb > 2^-15) */
    r8 = ##0xBF317200                   /* -ln2_hi */
}
{
    q1 = vcmp.gt(v18.sf, v0.sf)         /* q_gt:    mb > mo */
    q2 = vcmp.gt(v0.sf,  v2.sf)         /* q_mo_ok: mo > -1e29f */
    v10 = vsplat(r8)                    /* -ln2_hi */
}
{
    v4 = vmux(q1, v18, v0)              /* mn = max(mo, mb) */
    v5 = vmux(q1, v0, v18)              /* lo_m = min(mo, mb) */
    r9 = ##0xB5BFBE8E                   /* -ln2_lo */
}
{
    v6.qf32 = vsub(v5.sf, v4.sf)        /* d = min - max <= 0 */
    v11 = vsplat(r9)                    /* -ln2_lo */
    r10 = ##0x3AB60B61                  /* 1/720 */
}
{
    v6.sf = v6.qf32
    v12 = vsplat(r10)                   /* c6 */
    r11 = ##0x3C088889                  /* 1/120 */
}
{
    q3 = vcmp.gt(v6.sf, v3.sf)          /* q_eok: d > -87.3365f */
    v13 = vsplat(r11)                   /* c5 */
    r12 = ##0x3D2AAAAB                  /* 1/24 */
}
{
    v6 = vmux(q3, v6, v30)              /* clamp d <= -87.3365 -> 0 */
    v14 = vsplat(r12)                   /* c4 */
    r13 = ##0x3E2AAAAB                  /* 1/6 */
}
{
    v15 = vsplat(r13)                   /* c3 */
    r14 = ##0x3F000000                  /* 0.5f */
}
{
    v7.qf32 = vmpy(v6.sf, v22.sf)       /* t = d * log2(e) */
    r15 = ##0x3F800000                  /* 1.0f */
}
{
    v7.sf = v7.qf32
    v16 = vsplat(r14)                   /* c2 */
}
{
    v8.qf32 = vadd(v7.sf, v24.sf)       /* tf = t + magic */
    v17 = vsplat(r15)                   /* 1.0f */
}
{
    v8.sf = v8.qf32
}
{
    v9.w = vsub(v8.w, v24.w)            /* ni = round(t) */
    v8.qf32 = vsub(v8.sf, v24.sf)       /* nf = (float)ni */
    r6 = #127
    r7 = #23
}
{
    v8.sf = v8.qf32
    v2 = vsplat(r6)                     /* 127 */
}
{
    v7.qf32 = vmpy(v8.sf, v10.sf)       /* -nf * ln2_hi */
    v9.w = vadd(v9.w, v2.w)             /* ni + 127 */
}
{
    v3.qf32 = vmpy(v8.sf, v11.sf)       /* -nf * ln2_lo */
    v7.qf32 = vadd(v7.qf32, v6.sf)      /* d - nf*ln2_hi */
    v9.w = vasl(v9.w, r7)               /* 2^ni IEEE FP32 */
}
{
    v7.sf = v7.qf32
    v3.sf = v3.qf32
}
{
    v6.qf32 = vadd(v7.sf, v3.sf)        /* r in [-0.3466, +0.3466] */
}
{
    v6.sf = v6.qf32
}
    /* 6th-order Horner: p = (((((c6*r+c5)*r+c4)*r+c3)*r+c2)*r+1)*r+1 */
{ v7.qf32 = vmpy(v12.sf, v6.sf) }
{ v7.qf32 = vadd(v7.qf32, v13.sf) }
{ v7.sf = v7.qf32 }
{ v7.qf32 = vmpy(v7.sf, v6.sf) }
{ v7.qf32 = vadd(v7.qf32, v14.sf) }
{ v7.sf = v7.qf32 }
{ v7.qf32 = vmpy(v7.sf, v6.sf) }
{ v7.qf32 = vadd(v7.qf32, v15.sf) }
{ v7.sf = v7.qf32 }
{ v7.qf32 = vmpy(v7.sf, v6.sf) }
{ v7.qf32 = vadd(v7.qf32, v16.sf) }
{ v7.sf = v7.qf32 }
{ v7.qf32 = vmpy(v7.sf, v6.sf) }
{ v7.qf32 = vadd(v7.qf32, v17.sf) }
{ v7.sf = v7.qf32 }
{ v7.qf32 = vmpy(v7.sf, v6.sf) }
{ v7.qf32 = vadd(v7.qf32, v17.sf) }
{ v7.sf = v7.qf32 }
{ v7.qf32 = vmpy(v7.sf, v9.sf) }        /* e = p * 2^ni */
{ v7.sf = v7.qf32 }
{
    v7 = vmux(q3, v7, v30)              /* e = 0 if d <= -87.3365 */
}
{
    v8 = vmux(q2, v7, v30)              /* (mo > -1e29) ? e : 0 */
    v9 = vmux(q1, v17, v7)              /* b = (mb > mo) ? 1 : e */
}
{
    v8 = vmux(q1, v8, v17)              /* a = (mb > mo) ? (mo>-1e29?e:0) : 1 */
}
{
    v4 = vmux(q0, v4, v0)               /* mn = valid ? mn : mo */
    v8 = vmux(q0, v8, v17)              /* a  = valid ? a  : 1.0f */
    v9 = vmux(q0, v9, v30)              /* b  = valid ? b  : 0.0f */
}
{
    v2.qf32 = vmpy(v1.sf, v8.sf)        /* l_state * a */
    r6 = memw(r16+#24)                  /* alpha */
    r7 = memw(r16+#28)                  /* beta */
}
{
    v3.qf32 = vmpy(v19.sf, v9.sf)       /* l_blk * b */
    r6 = add(r6, r18)                   /* &alpha[r0] */
    r7 = add(r7, r18)                   /* &beta[r0] */
}
{
    v2.qf32 = vadd(v2.qf32, v3.qf32)    /* l_new */
    v3.sf = v3.qf32                     /* clear qf32 */
}
{
    v2.sf = v2.qf32                     /* v2 = l_new, v4 = m_new, v8 = a, v9 = b */
    r10 = #0; r11 = #4
}
{
    r12 = #8; r13 = #12
}
    /* Store 4 floats each to m_state, l_state, alpha, beta (100% worker-disjoint!) */
{ r8 = vextract(v4, r10) }
{ memw(r4+#0) = r8 }
{ r8 = vextract(v4, r11) }
{ memw(r4+#4) = r8 }
{ r8 = vextract(v4, r12) }
{ memw(r4+#8) = r8 }
{ r8 = vextract(v4, r13) }
{ memw(r4+#12) = r8 }
{ r8 = vextract(v2, r10) }
{ memw(r5+#0) = r8 }
{ r8 = vextract(v2, r11) }
{ memw(r5+#4) = r8 }
{ r8 = vextract(v2, r12) }
{ memw(r5+#8) = r8 }
{ r8 = vextract(v2, r13) }
{ memw(r5+#12) = r8 }
{ r8 = vextract(v8, r10) }
{ memw(r6+#0) = r8 }
{ r8 = vextract(v8, r11) }
{ memw(r6+#4) = r8 }
{ r8 = vextract(v8, r12) }
{ memw(r6+#8) = r8 }
{ r8 = vextract(v8, r13) }
{ memw(r6+#12) = r8 }
{ r8 = vextract(v9, r10) }
{ memw(r7+#0) = r8 }
{ r8 = vextract(v9, r11) }
{ memw(r7+#4) = r8 }
{ r8 = vextract(v9, r12) }
{ memw(r7+#8) = r8 }
{ r8 = vextract(v9, r13) }
{ memw(r7+#12) = r8 }
.endm

    .p2align 5
    .globl q4_img_hvx_attn_sm4_packp_sage_v81
    .type  q4_img_hvx_attn_sm4_packp_sage_v81, @function
q4_img_hvx_attn_sm4_packp_sage_v81:
{
    r1 = memw(r0+#40)                   /* n_quads */
}
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#32)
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
    r16 = r0                            /* arg ptr */
    r17 = memw(r0+#36)                  /* q = q0 */
    r19 = memw(r0+#40)                  /* rem_quads */
}
{
    r22 = memw(r0+#32)                  /* mask_bits_4x64 (or NULL) */
    r23 = memw(r0+#44)                  /* qv */
}
{
    r2 = memw(r0+#8)                    /* sc_k_64 */
}
    /* Hoist sc_k[0..63] (v20..v21) and all vlut16+Sage constants (v22..v31) ONCE */
{
    v20 = vmem(r2+#0)                   /* sc_k[0..31] */
    r4 = add(pc, ##.Limg_exp2_f16_le0_lut16@PCREL)
}
{
    v21 = vmem(r2+#1)                   /* sc_k[32..63] */
    r3 = ##0x3FB8AA3B                   /* log2(e) */
}
{
    v23 = vmem(r4+#0)                   /* 16-entry vlut16 table */
    v22 = vsplat(r3)                    /* log2(e) */
    r5 = ##0x4B400000                   /* magic */
}
{
    v24 = vsplat(r5)                    /* magic */
    r6 = ##0x80008000                   /* sign mask */
}
{
    v25 = vsplat(r6)                    /* 0x80008000 */
    r7 = ##0xCB80CB80                   /* -15.0h clamp */
}
{
    v26 = vsplat(r7)                    /* 0xCB80CB80 */
    r8 = ##0x28002800                   /* *1024 exp add */
}
{
    v27 = vsplat(r8)                    /* 0x28002800 */
    r9 = ##0x007F007F                   /* vlut16 base mask */
}
{
    v28 = vsplat(r9)                    /* 0x007F007F */
    r10 = ##0x3C003C00                  /* 1.0h */
}
{
    v29 = vsplat(r10)                   /* 1.0h */
    v30 = vxor(v30, v30)                /* 0 */
    r11 = ##32768
}
{
    v31 = vsplat(r11)                   /* int32(32768) */
}
    .falign
.Limg_sms_quad_loop:
{
    r18 = asl(r17, #4)                  /* r0 * 4 = q * 16 */
    r4 = asl(r17, #2)                   /* r0 = q * 4 */
    r5 = memw(r16+#4)                   /* p_crot base */
}
{
    r6 = lsr(r17, #3)                   /* half = q >> 3 */
    r7 = and(r17, #7)                   /* q & 7 */
    p0 = cmp.gtu(r23, r4)               /* r0 < qv? */
}
{
    r6 = asl(r6, #12)                   /* half * 4096 */
    r7 = asl(r7, #8)                    /* (q & 7) * 256 */
}
{
    r20 = add(r5, r6)
}
{
    r20 = add(r20, r7)                  /* p_dst_lo */
}
{
    r21 = add(r20, ##2048)              /* p_dst_hi */
    if (!p0) jump:nt .Limg_sms_pad_quad
}
    /* Unpack Sage G=128 s_crot (8 KiB) directly into v0..v7 (r2,r3 in v0..v3; r0,r1 in v4..v7) */
{
    r0 = memw(r16+#0)                   /* s_crot */
    r1 = asl(r17, #7)                   /* q * 128 */
    r2 = memw(r16+#12)                  /* sq_64 */
}
{
    r0 = add(r0, r1)                    /* s_L_hi */
    r2 = add(r2, r18)                   /* &sq_64[r0] */
    r6 = #-1
    r7 = #-2
}
{
    r3 = add(r0, ##2048)                /* s_L_lo */
    r11 = memw(r2+#0)                   /* sq0 */
    r12 = memw(r2+#4)                   /* sq1 */
}
{
    r4 = add(r0, ##4096)                /* s_R_hi */
    r13 = memw(r2+#8)                   /* sq2 */
    r14 = memw(r2+#12)                  /* sq3 */
}
{
    r5 = add(r4, ##2048)                /* s_R_lo */
    v0 = vmem(r3+#0)                    /* L_lo */
    v12 = vsplat(r11)                   /* sq0 */
}
{
    v1 = vmem(r0+#0)                    /* L_hi */
    v13 = vsplat(r12)                   /* sq1 */
    v14 = vsplat(r13)                   /* sq2 */
}
{
    v3:2 = vshuff(v1, v0, r6)
    v15 = vsplat(r14)                   /* sq3 */
    v0 = vmem(r5+#0)                    /* R_lo */
}
{
    v5:4 = vdeal(v3, v2, r7)            /* v4={r0,r2}, v5={r1,r3} L */
    v1 = vmem(r4+#0)                    /* R_hi */
}
{
    v7:6.uw = vzxt(v4.uh)               /* v6=r0_L, v7=r2_L */
    v3:2 = vshuff(v1, v0, r6)
}
{
    v9:8.uw = vzxt(v5.uh)               /* v8=r1_L, v9=r3_L */
    v6.w = vsub(v6.w, v31.w)
    v7.w = vsub(v7.w, v31.w)
}
{
    v5:4 = vdeal(v3, v2, r7)            /* v4={r0,r2}, v5={r1,r3} R */
    v8.w = vsub(v8.w, v31.w)
    v9.w = vsub(v9.w, v31.w)
}
{
    v10.qf32 = vmpy(v20.sf, v12.sf)     /* sc_L * sq0 */
    v6.sf = v6.w                        /* r0_L */
    v7.sf = v7.w                        /* r2_L */
}
{
    v11.qf32 = vmpy(v20.sf, v13.sf)     /* sc_L * sq1 */
    v8.sf = v8.w                        /* r1_L */
    v9.sf = v9.w                        /* r3_L */
}
{
    v16.qf32 = vmpy(v20.sf, v14.sf)     /* sc_L * sq2 */
    v10.sf = v10.qf32
    v11.sf = v11.qf32
}
{
    v17.qf32 = vmpy(v20.sf, v15.sf)     /* sc_L * sq3 */
    v16.sf = v16.qf32
}
{
    v6.qf32 = vmpy(v6.sf, v10.sf)       /* r0[0..31] */
    v17.sf = v17.qf32
}
{
    v8.qf32 = vmpy(v8.sf, v11.sf)       /* r1[0..31] */
    v6.sf = v6.qf32
}
{
    v7.qf32 = vmpy(v7.sf, v16.sf)       /* r2[0..31] */
    v8.sf = v8.qf32
}
{
    v9.qf32 = vmpy(v9.sf, v17.sf)       /* r3[0..31] */
    v7.sf = v7.qf32
}
{
    v9.sf = v9.qf32
    v18 = v6                            /* save r0[0..31] temp */
    v19 = v8                            /* save r1[0..31] temp */
}
{
    v0 = v7                             /* v0 = r2[0..31] */
    v2 = v9                             /* v2 = r3[0..31] */
    v7:6.uw = vzxt(v4.uh)               /* v6=r0_R, v7=r2_R */
}
{
    v9:8.uw = vzxt(v5.uh)               /* v8=r1_R, v9=r3_R */
    v6.w = vsub(v6.w, v31.w)
    v7.w = vsub(v7.w, v31.w)
}
{
    v8.w = vsub(v8.w, v31.w)
    v9.w = vsub(v9.w, v31.w)
    v10.qf32 = vmpy(v21.sf, v12.sf)     /* sc_R * sq0 */
}
{
    v11.qf32 = vmpy(v21.sf, v13.sf)     /* sc_R * sq1 */
    v6.sf = v6.w
    v7.sf = v7.w
}
{
    v16.qf32 = vmpy(v21.sf, v14.sf)     /* sc_R * sq2 */
    v8.sf = v8.w
    v9.sf = v9.w
}
{
    v17.qf32 = vmpy(v21.sf, v15.sf)     /* sc_R * sq3 */
    v10.sf = v10.qf32
    v11.sf = v11.qf32
}
{
    v6.qf32 = vmpy(v6.sf, v10.sf)       /* r0[32..63] */
    v16.sf = v16.qf32
    v17.sf = v17.qf32
}
{
    v8.qf32 = vmpy(v8.sf, v11.sf)       /* r1[32..63] */
    v6.sf = v6.qf32
}
{
    v7.qf32 = vmpy(v7.sf, v16.sf)       /* r2[32..63] */
    v8.sf = v8.qf32
}
{
    v9.qf32 = vmpy(v9.sf, v17.sf)       /* r3[32..63] */
    v7.sf = v7.qf32
}
{
    v9.sf = v9.qf32
    v4 = v18                            /* v4 = r0[0..31] */
    v5 = v6                             /* v5 = r0[32..63] */
}
{
    v6 = v19                            /* v6 = r1[0..31] */
    v1 = v7                             /* v1 = r2[32..63] */
    v3 = v9                             /* v3 = r3[32..63] */
    v7 = v8                             /* v7 = r1[32..63] */
}
    /* Optional mask (mask_bits_4x64: r0,r1,r2,r3 order -> v4,v5,v6,v7,v0,v1,v2,v3!) */
{
    p0 = cmp.eq(r22, #0)
    if (p0.new) jump:t .Limg_sms_no_mask
    r8 = ##0xF149F2CA                   /* -1.0e30f */
}
{
    v10 = vsplat(r8)
}
    .irp vreg, v4, v5, v6, v7, v0, v1, v2, v3
    { v8 = vmem(r22++#1) }
    { q0 = vcmp.eq(v8.w, v30.w) }
    { \vreg = vmux(q0, \vreg, v10) }
    .endr
.Limg_sms_no_mask:
    /* Pair 1 (r2, r3 in v0..v3) -> p_crot + 1, insert (m3, m2) & (l3, l2) */
    Q4_IMG_SM_PAIR_PACKP #1
{
    r14 = #124
}
{ v18.w = vinsert(r9) }                 /* m3 */
{ v18 = vror(v18, r14) }
{ v18.w = vinsert(r8) }                 /* m2 */
{ v18 = vror(v18, r14) }
{ v19.w = vinsert(r11) }                /* l3 */
{ v19 = vror(v19, r14) }
{ v19.w = vinsert(r10) }                /* l2 */
{ v19 = vror(v19, r14) }
    /* Pair 0 (r0, r1 in v4..v7 -> v0..v3) -> p_crot + 0, insert (m1, m0) & (l1, l0) */
{
    v0 = v4
    v1 = v5
}
{
    v2 = v6
    v3 = v7
}
    Q4_IMG_SM_PAIR_PACKP #0
{
    r14 = #124
}
{ v18.w = vinsert(r9) }                 /* m1 */
{ v18 = vror(v18, r14) }
{ v18.w = vinsert(r8) }                 /* m0 -> v18 = [m0,m1,m2,m3] */
{ v19.w = vinsert(r11) }                /* l1 */
{ v19 = vror(v19, r14) }
{ v19.w = vinsert(r10) }                /* l0 -> v19 = [l0,l1,l2,l3] */
    Q4_IMG_SM4_ONLINE_UPDATE
{
    jump .Limg_sms_next_quad
}
.Limg_sms_pad_quad:
{
    r4 = lsr(r17, #3)                   /* half */
    p0 = cmp.gtu(r23, #32)              /* n_halves == 2? */
}
{
    p1 = cmp.eq(r4, #0)
}
{
    p0 = or(p0, p1)                     /* half < n_halves? */
    if (!p0.new) jump:nt .Limg_sms_pad_skipmask
}
{ vmem(r20+#0) = v30 }
{ vmem(r21+#0) = v30 }
{ vmem(r20+#1) = v30 }
{ vmem(r21+#1) = v30 }
.Limg_sms_pad_skipmask:
{
    p0 = cmp.eq(r22, #0)
    if (!p0.new) r22 = add(r22, ##1024) /* advance mask_bits by 4*64*4 B */
}
.Limg_sms_next_quad:
{
    r17 = add(r17, #1)
    r19 = add(r19, #-1)
    if (cmp.gtu(r19.new, #0)) jump:t .Limg_sms_quad_loop
}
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
    .size q4_img_hvx_attn_sm4_packp_sage_v81, .-q4_img_hvx_attn_sm4_packp_sage_v81


/* Helper macro: non-FTZ FP16[64] in vsrc -> scaled FP32 [0..31],[32..63] in vdst0,vdst1
 *   Uses v14=0x8000, v15=0x7FFF, v16=0x0400, v17=0x1C000, v18=0x3F000000, v20=sc_L, v21=sc_R
 *   r_sq = scalar FP32 sq[r]*scale; r6=#-4, r14=#16, r15=#13; clobbers v8..v13, v19, q0, q1 */
.macro Q4_IMG_FP16_SCORE_ROW64 vsrc, vdst0, vdst1, r_sq
{
    v9:8.uw = vzxt(\vsrc\().uh)
    v19 = vsplat(\r_sq)
}
{
    v9:8 = vshuff(v9, v8, r6)
}
{
    v10 = vand(v8, v14)
    v11 = vand(v8, v15)
    v12 = vand(v9, v14)
    v13 = vand(v9, v15)
}
{
    v10.w = vasl(v10.w, r14)
    v8.w = vadd(v11.w, v17.w)
    v12.w = vasl(v12.w, r14)
    v9.w = vadd(v13.w, v17.w)
}
{
    v8.w = vasl(v8.w, r15)
    \vdst0 = vor(v18, v11)
    q0 = vcmp.gt(v16.w, v11.w)
}
{
    v9.w = vasl(v9.w, r15)
    \vdst1 = vor(v18, v13)
    q1 = vcmp.gt(v16.w, v13.w)
}
{
    \vdst0\().qf32 = vsub(\vdst0\().sf, v18.sf)
    \vdst1\().qf32 = vsub(\vdst1\().sf, v18.sf)
    v11.qf32 = vmpy(v20.sf, v19.sf)     /* sc_L * sq */
}
{
    \vdst0\().sf = \vdst0\().qf32
    \vdst1\().sf = \vdst1\().qf32
    v13.qf32 = vmpy(v21.sf, v19.sf)     /* sc_R * sq */
}
{
    \vdst0 = vmux(q0, \vdst0, v8)
    \vdst1 = vmux(q1, \vdst1, v9)
    v11.sf = v11.qf32
}
{
    \vdst0 = vor(\vdst0, v10)
    \vdst1 = vor(\vdst1, v12)
    v13.sf = v13.qf32
}
{
    \vdst0\().qf32 = vmpy(\vdst0\().sf, v11.sf)
}
{
    \vdst1\().qf32 = vmpy(\vdst1\().sf, v13.sf)
    \vdst0\().sf = \vdst0\().qf32
}
{
    \vdst1\().sf = \vdst1\().qf32
}
.endm

    .p2align 5
    .globl q4_img_hvx_attn_sm4_packp_fp16_v81
    .type  q4_img_hvx_attn_sm4_packp_fp16_v81, @function
q4_img_hvx_attn_sm4_packp_fp16_v81:
{
    r1 = memw(r0+#40)                   /* n_quads */
}
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#32)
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
    r16 = r0
    r17 = memw(r0+#36)                  /* q = q0 */
    r19 = memw(r0+#40)                  /* rem_quads */
}
{
    r22 = memw(r0+#32)                  /* mask_bits_4x64 */
    r23 = memw(r0+#44)                  /* qv */
}
{
    r2 = memw(r0+#8)                    /* sc_k_64 */
}
{
    v20 = vmem(r2+#0)                   /* sc_k[0..31] */
    r4 = add(pc, ##.Limg_exp2_f16_le0_lut16@PCREL)
}
{
    v21 = vmem(r2+#1)                   /* sc_k[32..63] */
    r3 = ##0x3FB8AA3B                   /* log2(e) */
}
{
    v23 = vmem(r4+#0)                   /* 16-entry vlut16 table */
    v22 = vsplat(r3)                    /* log2(e) */
    r5 = ##0x4B400000                   /* magic */
}
{
    v24 = vsplat(r5)                    /* magic */
    r6 = ##0x80008000                   /* sign mask */
}
{
    v25 = vsplat(r6)
    r7 = ##0xCB80CB80                   /* -15.0h clamp */
}
{
    v26 = vsplat(r7)
    r8 = ##0x28002800                   /* *1024 exp add */
}
{
    v27 = vsplat(r8)
    r9 = ##0x007F007F                   /* vlut16 base mask */
}
{
    v28 = vsplat(r9)
    r10 = ##0x3C003C00                  /* 1.0h */
}
{
    v29 = vsplat(r10)
    v30 = vxor(v30, v30)
}
    .falign
.Limg_smf_quad_loop:
{
    r18 = asl(r17, #4)                  /* r0 * 4 */
    r4 = asl(r17, #2)                   /* r0 */
    r5 = memw(r16+#4)                   /* p_crot */
}
{
    r6 = lsr(r17, #3)                   /* half */
    r7 = and(r17, #7)                   /* q & 7 */
    p0 = cmp.gtu(r23, r4)
}
{
    r6 = asl(r6, #12)                   /* half * 4096 */
    r7 = asl(r7, #8)                    /* (q & 7) * 256 */
}
{
    r8 = add(r6, r7)                    /* byte offset in both s_crot and p_crot! */
    r20 = add(r5, r6)
}
{
    r20 = add(r20, r7)                  /* p_dst_lo */
    r0 = memw(r16+#0)                   /* s_crot */
}
{
    r21 = add(r20, ##2048)              /* p_dst_hi */
    r0 = add(r0, r8)                    /* s_crot_rp0_L */
    if (!p0) jump:nt .Limg_smf_pad_quad
}
    /* Read 2 row-pairs (4 rows) from VTCM s_crot -> vdeal(#-2) -> v2,v3,v6,v7 */
{
    r1 = add(r0, ##2048)                /* s_crot_rp0_R */
    r6 = #-2
    v0 = vmem(r0+#0)                    /* rp0 L */
}
{
    v1.cur = vmem(r1+#0)                /* rp0 R */
    v3:2 = vdeal(v1, v0, r6)            /* v2=r0_f16, v3=r1_f16 */
}
{
    v4 = vmem(r0+#1)                    /* rp1 L */
}
{
    v5.cur = vmem(r1+#1)                /* rp1 R */
    v7:6 = vdeal(v5, v4, r6)            /* v6=r2_f16, v7=r3_f16 */
    r2 = memw(r16+#12)                  /* sq_64 (pre-multiplied by scale!) */
}
{
    r2 = add(r2, r18)
    v31 = v3                            /* save r1_f16 (v31 unused in FP16!) */
    v1 = v2                             /* save r0_f16 */
}
{
    v0 = v6                             /* save r2_f16 */
    v2 = v7                             /* save r3_f16 */
    r3 = ##0x00008000
}
{
    v14 = vsplat(r3)
    r4 = ##0x00007FFF
}
{
    v15 = vsplat(r4)
    r5 = ##0x00000400
}
{
    v16 = vsplat(r5)
    r7 = ##0x0001C000
}
{
    v17 = vsplat(r7)
    r8 = ##0x3F000000
}
{
    v18 = vsplat(r8)
    r6 = #-4; r14 = #16; r15 = #13
}
{
    r4 = memw(r2+#0)                    /* sq0 */
    r5 = memw(r2+#4)                    /* sq1 */
}
{
    r7 = memw(r2+#8)                    /* sq2 */
    r8 = memw(r2+#12)                   /* sq3 */
}
    /* Decode r0 -> v4,v5; r1 -> v6,v7; r2 -> v0,v1; r3 -> v2,v3 */
    Q4_IMG_FP16_SCORE_ROW64 v1,  v4, v5, r4
    Q4_IMG_FP16_SCORE_ROW64 v31, v6, v7, r5
    Q4_IMG_FP16_SCORE_ROW64 v0,  v0, v1, r7
    Q4_IMG_FP16_SCORE_ROW64 v2,  v2, v3, r8
{
    p0 = cmp.eq(r22, #0)
    if (p0.new) jump:t .Limg_smf_no_mask
    r8 = ##0xF149F2CA                   /* -1.0e30f */
}
{
    v10 = vsplat(r8)
}
    .irp vreg, v4, v5, v6, v7, v0, v1, v2, v3
    { v8 = vmem(r22++#1) }
    { q0 = vcmp.eq(v8.w, v30.w) }
    { \vreg = vmux(q0, \vreg, v10) }
    .endr
.Limg_smf_no_mask:
    Q4_IMG_SM_PAIR_PACKP #1
{
    r14 = #124
}
{ v18.w = vinsert(r9) }
{ v18 = vror(v18, r14) }
{ v18.w = vinsert(r8) }
{ v18 = vror(v18, r14) }
{ v19.w = vinsert(r11) }
{ v19 = vror(v19, r14) }
{ v19.w = vinsert(r10) }
{ v19 = vror(v19, r14) }
{
    v0 = v4
    v1 = v5
}
{
    v2 = v6
    v3 = v7
}
    Q4_IMG_SM_PAIR_PACKP #0
{
    r14 = #124
}
{ v18.w = vinsert(r9) }
{ v18 = vror(v18, r14) }
{ v18.w = vinsert(r8) }
{ v19.w = vinsert(r11) }
{ v19 = vror(v19, r14) }
{ v19.w = vinsert(r10) }
    Q4_IMG_SM4_ONLINE_UPDATE
{
    jump .Limg_smf_next_quad
}
.Limg_smf_pad_quad:
{
    r4 = lsr(r17, #3)
    p0 = cmp.gtu(r23, #32)
}
{
    p1 = cmp.eq(r4, #0)
}
{
    p0 = or(p0, p1)
    if (!p0.new) jump:nt .Limg_smf_pad_skipmask
}
{ vmem(r20+#0) = v30 }
{ vmem(r21+#0) = v30 }
{ vmem(r20+#1) = v30 }
{ vmem(r21+#1) = v30 }
.Limg_smf_pad_skipmask:
{
    p0 = cmp.eq(r22, #0)
    if (!p0.new) r22 = add(r22, ##1024)
}
.Limg_smf_next_quad:
{
    r17 = add(r17, #1)
    r19 = add(r19, #-1)
    if (cmp.gtu(r19.new, #0)) jump:t .Limg_smf_quad_loop
}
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
    .size q4_img_hvx_attn_sm4_packp_fp16_v81, .-q4_img_hvx_attn_sm4_packp_fp16_v81


/* =========================================================================
 * 17. Fix #2a (Turbo Wave): 4x-Interleaved Fused SignXOR + FWHT-64 + amax
 *     + Algebraic 1/8-Cancelled Per-Row U8 Quantizer
 *
 *   float q4_img_hvx_fwht64_sign_quant_u8_v81(
 *       const float    *src_f32               [r0], // [k_tile] FP32 (vmemu safe)
 *       uint8_t        *dst_u8                [r1], // [k_tile] U8 [1..255], 0x80=0
 *       float          *l1_tmp_f32            [r2], // [k_tile] 128B aligned L1D tmp
 *       const uint32_t *sign_masks_64_or_null [r3], // NULL or 128B aligned [64]
 *       uint32_t        k_tile_mult128        [r4]);// >= 128, multiple of 128
 *
 *   Eliminates 100% of FWHT-64 pipeline stalls (4 blocks = 256 floats in flight),
 *   fuses sign-mask XOR & running amax_raw, and cancels the 1/8 FWHT scale
 *   algebraically: sx = amax_raw * (1/1016), inv_sx = 127 / amax_raw!
 *   0 B stack frame, 0 spills, 0 calls, --strict-qf32-phi clean, v81 & v79 safe.
 * ========================================================================= */
.macro Q4_IMG_FWHT64_STAGE_4X ctrl_r
{ v8.qf32  = vadd(v0.sf, v1.sf); v9.qf32  = vsub(v0.sf, v1.sf) }
{ v10.qf32 = vadd(v2.sf, v3.sf); v11.qf32 = vsub(v2.sf, v3.sf) }
{ v12.qf32 = vadd(v4.sf, v5.sf); v13.qf32 = vsub(v4.sf, v5.sf) }
{ v14.qf32 = vadd(v6.sf, v7.sf); v15.qf32 = vsub(v6.sf, v7.sf) }
{ v0.sf = v8.qf32;  v1.sf = v9.qf32  }
{ v2.sf = v10.qf32; v3.sf = v11.qf32 }
{ v4.sf = v12.qf32; v5.sf = v13.qf32 }
{ v6.sf = v14.qf32; v7.sf = v15.qf32 }
{ vdeal(v1, v0, \ctrl_r) }
{ vdeal(v3, v2, \ctrl_r) }
{ vdeal(v5, v4, \ctrl_r) }
{ vdeal(v7, v6, \ctrl_r) }
.endm

.macro Q4_IMG_FWHT64_STAGE_2X ctrl_r
{ v8.qf32  = vadd(v0.sf, v1.sf); v9.qf32  = vsub(v0.sf, v1.sf) }
{ v10.qf32 = vadd(v2.sf, v3.sf); v11.qf32 = vsub(v2.sf, v3.sf) }
{ v0.sf = v8.qf32;  v1.sf = v9.qf32  }
{ v2.sf = v10.qf32; v3.sf = v11.qf32 }
{ vdeal(v1, v0, \ctrl_r) }
{ vdeal(v3, v2, \ctrl_r) }
.endm

.macro Q4_IMG_FWHT64_STAGE_1X ctrl_r
{ v8.qf32 = vadd(v0.sf, v1.sf); v9.qf32 = vsub(v0.sf, v1.sf) }
{ v0.sf = v8.qf32; v1.sf = v9.qf32 }
{ vdeal(v1, v0, \ctrl_r) }
.endm

    .p2align 5
    .globl q4_img_hvx_fwht64_sign_quant_u8_v81
    .type  q4_img_hvx_fwht64_sign_quant_u8_v81, @function
q4_img_hvx_fwht64_sign_quant_u8_v81:
{
    p0 = cmp.gtu(r4, #127)
    if (!p0.new) jumpr:nt r31
    r6 = #-4                            /* vdeal word-interleave ctrl (r0..r7!) */
}
{
    r7 = lsr(r4, #8)                    /* n_quads = k_tile / 256 */
    r8 = ##0x7FFFFFFF                   /* FP32 abs mask */
    p1 = cmp.gtu(r3, #0)                /* has sign_masks_64? */
}
{
    v20 = #0
    v21 = #0
    v22 = #0                            /* running amax_raw */
}
{
    v23 = vsplat(r8)                    /* abs mask */
    r5  = r2                            /* Pass 1 write cursor = l1_tmp_f32 */
    if (!p1) jump .Limg_fq8_nosign
}
{ v20 = vmemu(r3+#0) }
{ v21 = vmemu(r3+#1) }
.Limg_fq8_nosign:
{
    p0 = cmp.gtu(r7, #0)
    if (!p0.new) jump:nt .Limg_fq8_tail2
    r3 = lsr(r4, #7)                    /* n_128 = k_tile / 128 (for Pass 2) */
}
{
    loop0(.Limg_fq8_loop4, r7)
}
    .falign
.Limg_fq8_loop4:
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1) }
{ v2 = vmemu(r0++#1); v0 = vxor(v0, v20) }
{ v3 = vmemu(r0++#1); v1 = vxor(v1, v21) }
{ v4 = vmemu(r0++#1); v2 = vxor(v2, v20) }
{ v5 = vmemu(r0++#1); v3 = vxor(v3, v21) }
{ v6 = vmemu(r0++#1); v4 = vxor(v4, v20) }
{ v7 = vmemu(r0++#1); v5 = vxor(v5, v21) }
{ v6 = vxor(v6, v20); v7 = vxor(v7, v21) }
    Q4_IMG_FWHT64_STAGE_4X r6
    Q4_IMG_FWHT64_STAGE_4X r6
    Q4_IMG_FWHT64_STAGE_4X r6
    Q4_IMG_FWHT64_STAGE_4X r6
    Q4_IMG_FWHT64_STAGE_4X r6
    Q4_IMG_FWHT64_STAGE_4X r6
{ v8  = vand(v0, v23); v9  = vand(v1, v23); vmem(r5++#1) = v0 }
{ v10 = vand(v2, v23); v11 = vand(v3, v23); vmem(r5++#1) = v1 }
{ v12 = vand(v4, v23); v13 = vand(v5, v23); vmem(r5++#1) = v2 }
{ v14 = vand(v6, v23); v15 = vand(v7, v23); vmem(r5++#1) = v3 }
{ v8.w  = vmax(v8.w,  v9.w);  v10.w = vmax(v10.w, v11.w); vmem(r5++#1) = v4 }
{ v12.w = vmax(v12.w, v13.w); v14.w = vmax(v14.w, v15.w); vmem(r5++#1) = v5 }
{ v8.w  = vmax(v8.w,  v10.w); v12.w = vmax(v12.w, v14.w); vmem(r5++#1) = v6 }
{ v8.w  = vmax(v8.w,  v12.w); vmem(r5++#1) = v7 }
{ v22.w = vmax(v22.w, v8.w) }:endloop0

.Limg_fq8_tail2:
{
    p0 = tstbit(r4, #7)                 /* odd 128-float (2-block64) tail? */
    if (!p0.new) jump:t .Limg_fq8_reduce
}
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1) }
{ v2 = vmemu(r0++#1); v0 = vxor(v0, v20) }
{ v3 = vmemu(r0++#1); v1 = vxor(v1, v21) }
{ v2 = vxor(v2, v20); v3 = vxor(v3, v21) }
    Q4_IMG_FWHT64_STAGE_2X r6
    Q4_IMG_FWHT64_STAGE_2X r6
    Q4_IMG_FWHT64_STAGE_2X r6
    Q4_IMG_FWHT64_STAGE_2X r6
    Q4_IMG_FWHT64_STAGE_2X r6
    Q4_IMG_FWHT64_STAGE_2X r6
{ v8  = vand(v0, v23); v9  = vand(v1, v23); vmem(r5++#1) = v0 }
{ v10 = vand(v2, v23); v11 = vand(v3, v23); vmem(r5++#1) = v1 }
{ v8.w = vmax(v8.w, v9.w); v10.w = vmax(v10.w, v11.w); vmem(r5++#1) = v2 }
{ v8.w = vmax(v8.w, v10.w); vmem(r5++#1) = v3 }
{ v22.w = vmax(v22.w, v8.w) }

.Limg_fq8_reduce:
{ r4 = #64; r5 = #32; r6 = #16; r7 = #8 }
{ v3 = vror(v22, r4); r8 = #4 }
{ v22.w = vmax(v22.w, v3.w) }
{ v3 = vror(v22, r5) }
{ v22.w = vmax(v22.w, v3.w) }
{ v3 = vror(v22, r6) }
{ v22.w = vmax(v22.w, v3.w) }
{ v3 = vror(v22, r7) }
{ v22.w = vmax(v22.w, v3.w) }
{ v3 = vror(v22, r8) }
{ v22.w = vmax(v22.w, v3.w) }
{
    r13 = #0
    r14 = ##0x42FE0000                  /* 127.0f */
}
{
    r4 = vextract(v22, r13)             /* amax_raw (isSolo) */
}
{
    r15 = ##0x3A810204                  /* 1.0f / (127.0f * 8.0f) = 1.0f / 1016.0f */
    r5  = ##0x3F800000                  /* 1.0f */
}
{
    r12 = sfmpy(r4, r15)                /* sx = amax_raw / 1016.0f (exact 1/8 cancel!) */
}
{
    p1 = cmp.gtu(r12, #0)               /* catches amax_raw == 0 AND underflow */
    if (!p1.new) jump:nt .Limg_fq8_zero
    r7 = r5
    r8 = r5
}
{
    r9 = sffixupn(r14, r4)
    r10, p0 = sfrecipa(r14, r4)
}
{
    r11 = sffixupd(r14, r4)
    r6 = and(r9, ##0x80000000)
    r4 = r9
}
{ r7  -= sfmpy(r11, r10):lib }
{ r10 += sfmpy(r7,  r10):lib }
{ r6  += sfmpy(r9,  r10):lib; r8  -= sfmpy(r11, r10):lib }
{ r4  -= sfmpy(r11, r6):lib;  r10 += sfmpy(r8,  r10):lib }
{ r6  += sfmpy(r4,  r10):lib }
{ r9  -= sfmpy(r6,  r11):lib }
{ r6  += sfmpy(r9,  r10, p0):scale }    /* r6 = exact 127.0f / amax_raw */
{
    r4 = ##0x4B400000                   /* 12582912.0f round-to-nearest-even magic */
    r5 = #127
    r7 = #-127
}
{
    r8 = ##0x80808080
    v20 = vsplat(r6)                    /* inv_sx_raw */
    v25 = vsplat(r5)                    /* +127 */
}
{
    v26 = vsplat(r7)                    /* -127 */
    v27 = vsplat(r4)                    /* magic */
}
{
    v28 = vsplat(r8)                    /* 0x80 xor (+128 -> [1..255]) */
    loop0(.Limg_fq8_quant_loop, r3)
}
    .falign
.Limg_fq8_quant_loop:
{ v0 = vmem(r2++#1) }
{ v1 = vmem(r2++#1); v4.qf32 = vmpy(v0.sf, v20.sf) }
{ v2 = vmem(r2++#1); v5.qf32 = vmpy(v1.sf, v20.sf) }
{ v3 = vmem(r2++#1); v6.qf32 = vmpy(v2.sf, v20.sf); v4.qf32 = vadd(v4.qf32, v27.sf) }
{ v7.qf32 = vmpy(v3.sf, v20.sf); v5.qf32 = vadd(v5.qf32, v27.sf); v4.sf = v4.qf32 }
{ v6.qf32 = vadd(v6.qf32, v27.sf); v5.sf = v5.qf32; v4.w = vsub(v4.w, v27.w) }
{ v7.qf32 = vadd(v7.qf32, v27.sf); v6.sf = v6.qf32; v5.w = vsub(v5.w, v27.w) }
{ v7.sf = v7.qf32; v6.w = vsub(v6.w, v27.w); v4.w = vmax(v4.w, v26.w) }
{ v7.w = vsub(v7.w, v27.w); v5.w = vmax(v5.w, v26.w); v4.w = vmin(v4.w, v25.w) }
{ v6.w = vmax(v6.w, v26.w); v5.w = vmin(v5.w, v25.w) }
{ v7.w = vmax(v7.w, v26.w); v6.w = vmin(v6.w, v25.w); v16.h = vpack(v5.w, v4.w):sat }
{ v7.w = vmin(v7.w, v25.w) }
{ v17.h = vpack(v7.w, v6.w):sat }
{ v16.b = vpack(v17.h, v16.h):sat }
{ v16 = vxor(v16, v28) }
{ vmemu(r1++#1) = v16 }:endloop0
{
    r0 = r12                            /* return sx */
    jumpr r31
}
.Limg_fq8_zero:
{
    r8 = ##0x80808080
}
{
    v0 = vsplat(r8)
    loop0(.Limg_fq8_zero_loop, r3)
}
    .falign
.Limg_fq8_zero_loop:
{
    vmemu(r1++#1) = v0
}:endloop0
{
    r0 = #0
    jumpr r31
}
    .size q4_img_hvx_fwht64_sign_quant_u8_v81, .-q4_img_hvx_fwht64_sign_quant_u8_v81


/* =========================================================================
 * 18. Fix #2a (Turbo Wave): 4x-Interleaved Fused SignXOR + FWHT-64 -> FP32
 *     (for Q8_G64 TILE32 activation prep & DDR img_fwht_worker)
 *
 *   void q4_img_hvx_fwht64_sign_f32_v81(
 *       float          *dst_128b              [r0], // 128B aligned output (in-place safe!)
 *       const float    *src_f32               [r1], // vmemu safe input
 *       const uint32_t *sign_masks_64_or_null [r2], // NULL or 128B aligned [64]
 *       uint32_t        n_blocks64            [r3]);// >= 1
 *
 *   0 B stack frame, 0 spills, 0 calls, --strict-qf32-phi clean, v81 & v79 safe.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_fwht64_sign_f32_v81
    .type  q4_img_hvx_fwht64_sign_f32_v81, @function
q4_img_hvx_fwht64_sign_f32_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r6 = #-4                            /* vdeal ctrl (r0..r7!) */
}
{
    r7 = lsr(r3, #2)                    /* n_quads = n_blocks64 / 4 */
    r8 = ##0x3E000000                   /* 0.125f = 1 / sqrt(64) */
    p1 = cmp.gtu(r2, #0)
}
{
    v20 = #0
    v21 = #0
    v27 = vsplat(r8)
    if (!p1) jump .Limg_ff32_nosign
}
{ v20 = vmemu(r2+#0) }
{ v21 = vmemu(r2+#1) }
.Limg_ff32_nosign:
{
    p0 = cmp.gtu(r7, #0)
    if (!p0.new) jump:nt .Limg_ff32_tail2
}
{
    loop0(.Limg_ff32_loop4, r7)
}
    .falign
.Limg_ff32_loop4:
{ v0 = vmemu(r1++#1) }
{ v1 = vmemu(r1++#1) }
{ v2 = vmemu(r1++#1); v0 = vxor(v0, v20) }
{ v3 = vmemu(r1++#1); v1 = vxor(v1, v21) }
{ v4 = vmemu(r1++#1); v2 = vxor(v2, v20) }
{ v5 = vmemu(r1++#1); v3 = vxor(v3, v21) }
{ v6 = vmemu(r1++#1); v4 = vxor(v4, v20) }
{ v7 = vmemu(r1++#1); v5 = vxor(v5, v21) }
{ v6 = vxor(v6, v20); v7 = vxor(v7, v21) }
    Q4_IMG_FWHT64_STAGE_4X r6
    Q4_IMG_FWHT64_STAGE_4X r6
    Q4_IMG_FWHT64_STAGE_4X r6
    Q4_IMG_FWHT64_STAGE_4X r6
    Q4_IMG_FWHT64_STAGE_4X r6
    Q4_IMG_FWHT64_STAGE_4X r6
{ v8.qf32  = vmpy(v0.sf, v27.sf) }
{ v9.qf32  = vmpy(v1.sf, v27.sf) }
{ v10.qf32 = vmpy(v2.sf, v27.sf); v0.sf = v8.qf32  }
{ v11.qf32 = vmpy(v3.sf, v27.sf); v1.sf = v9.qf32;  vmem(r0++#1) = v0 }
{ v12.qf32 = vmpy(v4.sf, v27.sf); v2.sf = v10.qf32; vmem(r0++#1) = v1 }
{ v13.qf32 = vmpy(v5.sf, v27.sf); v3.sf = v11.qf32; vmem(r0++#1) = v2 }
{ v14.qf32 = vmpy(v6.sf, v27.sf); v4.sf = v12.qf32; vmem(r0++#1) = v3 }
{ v15.qf32 = vmpy(v7.sf, v27.sf); v5.sf = v13.qf32; vmem(r0++#1) = v4 }
{ v6.sf = v14.qf32; vmem(r0++#1) = v5 }
{ v7.sf = v15.qf32; vmem(r0++#1) = v6 }
{ vmem(r0++#1) = v7 }:endloop0

.Limg_ff32_tail2:
{
    p0 = tstbit(r3, #1)
    if (!p0.new) jump:t .Limg_ff32_tail1
}
{ v0 = vmemu(r1++#1) }
{ v1 = vmemu(r1++#1) }
{ v2 = vmemu(r1++#1); v0 = vxor(v0, v20) }
{ v3 = vmemu(r1++#1); v1 = vxor(v1, v21) }
{ v2 = vxor(v2, v20); v3 = vxor(v3, v21) }
    Q4_IMG_FWHT64_STAGE_2X r6
    Q4_IMG_FWHT64_STAGE_2X r6
    Q4_IMG_FWHT64_STAGE_2X r6
    Q4_IMG_FWHT64_STAGE_2X r6
    Q4_IMG_FWHT64_STAGE_2X r6
    Q4_IMG_FWHT64_STAGE_2X r6
{ v8.qf32  = vmpy(v0.sf, v27.sf) }
{ v9.qf32  = vmpy(v1.sf, v27.sf) }
{ v10.qf32 = vmpy(v2.sf, v27.sf); v0.sf = v8.qf32 }
{ v11.qf32 = vmpy(v3.sf, v27.sf); v1.sf = v9.qf32;  vmem(r0++#1) = v0 }
{ v2.sf = v10.qf32; vmem(r0++#1) = v1 }
{ v3.sf = v11.qf32; vmem(r0++#1) = v2 }
{ vmem(r0++#1) = v3 }

.Limg_ff32_tail1:
{
    p0 = tstbit(r3, #0)
    if (!p0.new) jumpr:t r31
}
{ v0 = vmemu(r1++#1) }
{ v1 = vmemu(r1++#1) }
{ v0 = vxor(v0, v20); v1 = vxor(v1, v21) }
    Q4_IMG_FWHT64_STAGE_1X r6
    Q4_IMG_FWHT64_STAGE_1X r6
    Q4_IMG_FWHT64_STAGE_1X r6
    Q4_IMG_FWHT64_STAGE_1X r6
    Q4_IMG_FWHT64_STAGE_1X r6
    Q4_IMG_FWHT64_STAGE_1X r6
{ v8.qf32 = vmpy(v0.sf, v27.sf) }
{ v9.qf32 = vmpy(v1.sf, v27.sf); v0.sf = v8.qf32 }
{ v1.sf = v9.qf32; vmem(r0++#1) = v0 }
{ vmem(r0++#1) = v1; jumpr r31 }
    .size q4_img_hvx_fwht64_sign_f32_v81, .-q4_img_hvx_fwht64_sign_f32_v81


/* =========================================================================
 * 19. Fix #2c (Turbo Wave): Quad-Row Strided SwiGLU (Hoists 10 Sigmoid
 *     Constants ONCE per 4-Row Quad + Optional Fused Bias on Up!)
 *
 *   void q4_img_hvx_silu_mul_quad64_v81(
 *       float       *dst_r0          [r0], // gate_inout row 0 (128B aligned)
 *       uint32_t     dst_stride_b    [r1], // byte stride between rows (mult 128B)
 *       const float *up_4x64         [r2], // [n_rows][64] contiguous up (128B aligned)
 *       const float *bias_64_or_null [r3], // NULL or [64] bias added to up
 *       uint32_t     n_rows          [r4]);// 1..4
 *
 *   0 B stack frame, 0 spills, 0 calls, --strict-qf32-phi clean, v81 & v79 safe.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_silu_mul_quad64_v81
    .type  q4_img_hvx_silu_mul_quad64_v81, @function
q4_img_hvx_silu_mul_quad64_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.gtu(r3, #0)
}
{
    v18 = #0                            /* bias[0..31] */
    v19 = #0                            /* bias[32..63] */
}
{
    r13 = ##0x41900000                  /* +18.0f (HI_CLAMP) */
    if (!p1) jump .Limg_smq_consts
}
{ v18 = vmemu(r3+#0) }
{ v19 = vmemu(r3+#1) }
.Limg_smq_consts:
{
    r14 = ##0xC2AA0000                  /* -85.0f (LO_CLAMP) */
    v22 = vsplat(r13)
}
{
    r13 = ##0x3F38AA3B                  /* 0.5 * log2(e) */
    v23 = vsplat(r14)
}
{
    r14 = ##0x4B400000                  /* 1.5 * 2^23 magic round */
    v24 = vsplat(r13)
}
{
    r13 = ##0x3FB8AA3B                  /* log2(e) */
    v25 = vsplat(r14)
}
{
    r14 = ##0x3E8DF4E0                  /* c2 = 2*ln(2)/5 */
    v26 = vsplat(r13)
}
{
    r13 = ##0x3D03321A                  /* c1 = (2*ln(2))^2/60 */
    v27 = vsplat(r14)
}
{
    r14 = ##0x3F800000                  /* 1.0f */
    v28 = vsplat(r13)
}
{
    r13 = ##0x7EF311C3                  /* optimal 6th-order NR rcp seed */
    v29 = vsplat(r14)
    v31 = #0                            /* 0.0f */
}
{
    v30 = vsplat(r13)
    r11 = #24                           /* vaslacc exponent shift for 2^(2n) */
    loop0(.Limg_smq_loop, r4)
}
    .falign
.Limg_smq_loop:
{ v0 = vmem(r0+#0) }                    /* gateA [0..31] */
{ v13 = vmem(r0+#1); q0 = vcmp.gt(v0.sf, v22.sf); q1 = vcmp.gt(v23.sf, v0.sf) }
{ v15 = vmem(r2++#1); q2 = vcmp.gt(v13.sf, v22.sf); q3 = vcmp.gt(v23.sf, v13.sf) }
{ v16 = vmem(r2++#1); v1 = vmux(q0, v22, v0); v7 = vmux(q2, v22, v13) }
{ v1 = vmux(q1, v23, v1); v7 = vmux(q3, v23, v7) }
{ v2.qf32 = vmpy(v1.sf, v24.sf); v15.qf32 = vadd(v15.sf, v18.sf) }
{ v8.qf32 = vmpy(v7.sf, v24.sf); v3.qf32 = vadd(v2.qf32, v25.sf); v16.qf32 = vadd(v16.sf, v19.sf) }
{ v9.qf32 = vadd(v8.qf32, v25.sf); v3.sf = v3.qf32 }
{ v4.w = vsub(v3.w, v25.w); v3.qf32 = vsub(v3.sf, v25.sf); v9.sf = v9.qf32 }
{ v10.w = vsub(v9.w, v25.w); v9.qf32 = vsub(v9.sf, v25.sf); v3.sf = v3.qf32 }
{ v2.qf32 = vsub(v2.qf32, v3.sf); v9.sf = v9.qf32 }
{ v3.qf32 = vmpy(v2.qf32, v2.qf32); v8.qf32 = vsub(v8.qf32, v9.sf); v15.sf = v15.qf32 }
{ v9.qf32 = vmpy(v8.qf32, v8.qf32); v3.sf = v3.qf32; v16.sf = v16.qf32 }
{ v5.qf32 = vmpy(v3.sf, v27.sf); v9.sf = v9.qf32 }
{ v6.qf32 = vmpy(v3.sf, v28.sf); v5.qf32 = vadd(v5.qf32, v26.sf) }
{ v11.qf32 = vmpy(v9.sf, v27.sf); v6.qf32 = vadd(v6.qf32, v29.sf); v5.sf = v5.qf32 }
{ v6.qf32 = vmpy(v2.qf32, v6.qf32); v11.qf32 = vadd(v11.qf32, v26.sf) }
{ v12.qf32 = vmpy(v9.sf, v28.sf); v6.sf = v6.qf32; v11.sf = v11.qf32 }
{ v2.qf32 = vadd(v5.sf, v6.sf); v12.qf32 = vadd(v12.qf32, v29.sf) }
{ v12.qf32 = vmpy(v8.qf32, v12.qf32); v3.qf32 = vsub(v5.sf, v6.sf); v2.sf = v2.qf32 }
{ v2.w += vasl(v4.w, r11); v3.sf = v3.qf32 }
{ v3.qf32 = vadd(v2.sf, v3.sf); v12.sf = v12.qf32 }
{ v8.qf32 = vadd(v11.sf, v12.sf); v3.sf = v3.qf32 }
{ v4.w = vsub(v30.w, v3.w); v9.qf32 = vsub(v11.sf, v12.sf); v8.sf = v8.qf32 }
{ v3.qf32 = vmpy(v3.sf, v4.sf); v8.w += vasl(v10.w, r11); v9.sf = v9.qf32 }
{ v2.qf32 = vmpy(v2.sf, v4.sf); v3.qf32 = vsub(v3.qf32, v29.sf); v9.qf32 = vadd(v8.sf, v9.sf) }
{ v4.qf32 = vmpy(v3.qf32, v3.qf32); v6.sf = v3.qf32; v9.sf = v9.qf32 }
{ v4.qf32 = vmpy(v4.qf32, v3.qf32); v5.qf32 = vadd(v4.qf32, v29.sf); v10.w = vsub(v30.w, v9.w) }
{ v9.qf32 = vmpy(v9.sf, v10.sf); v5.qf32 = vsub(v5.qf32, v6.sf); v4.sf = v4.qf32 }
{ v2.qf32 = vmpy(v2.qf32, v5.qf32); v4.qf32 = vsub(v29.sf, v4.sf); v9.qf32 = vsub(v9.qf32, v29.sf) }
{ v8.qf32 = vmpy(v8.sf, v10.sf); v12.sf = v9.qf32 }
{ v10.qf32 = vmpy(v9.qf32, v9.qf32) }
{ v2.qf32 = vmpy(v2.qf32, v4.qf32); v11.qf32 = vadd(v10.qf32, v29.sf) }
{ v10.qf32 = vmpy(v10.qf32, v9.qf32); v11.qf32 = vsub(v11.qf32, v12.sf); v2.sf = v2.qf32 }
{ v8.qf32 = vmpy(v8.qf32, v11.qf32); v10.sf = v10.qf32 }
{ v2.qf32 = vmpy(v2.sf, v0.sf); v10.qf32 = vsub(v29.sf, v10.sf) }
{ v8.qf32 = vmpy(v8.qf32, v10.qf32); v2.sf = v2.qf32 }
{ v8.sf = v8.qf32; v2 = vmux(q1, v31, v2) }
{ v8.qf32 = vmpy(v8.sf, v13.sf); v2 = vmux(q0, v0, v2) }
{ v2.qf32 = vmpy(v2.sf, v15.sf); v8.sf = v8.qf32 }
{ v2.sf = v2.qf32; v8 = vmux(q3, v31, v8) }
{ v8 = vmux(q2, v13, v8); vmem(r0+#0) = v2 }
{ v8.qf32 = vmpy(v8.sf, v16.sf) }
{ v8.sf = v8.qf32 }
{ vmem(r0+#1) = v8; r0 = add(r0, r1) }:endloop0
{
    jumpr r31
}
    .size q4_img_hvx_silu_mul_quad64_v81, .-q4_img_hvx_silu_mul_quad64_v81


/* =========================================================================
 * 20. Fix #2c (Turbo Wave): Single-Call Fused L+R (64-Col) W8A8 Chained-K
 *     Quad-Row Epilogue with Optional Bias & Non-Temporal (:nt) Store!
 *
 *   void q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(
 *       const void  *om_q            [r0],    // VTCM out_base + mi*8192 + q*128
 *       const float *sc_w_64         [r1],    // DDR [64] FP32 scales (128B aligned)
 *       const float *sx_4            [r2],    // DDR [4] FP32 row scales sx_m + r0
 *       float       *y_r0            [r3],    // DDR output row r0
 *       uint32_t     y_stride_b      [r4],    // byte stride between rows
 *       uint32_t     n_rows_and_flags[r5],    // bits[2:0]=n_rows(1..4), bit31=:nt, bit30=accum
 *       const float *bias_64_or_null [sp+#0]);// NULL or DDR [64] FP32 bias
 *
 *   Replaces 2x q4_hmx_epi_u8s8_quad_half_f32_v81 + 4x img_flush_row64_f32!
 *   Eliminates ~310 MB/blk WB write-allocate RFO via vmem(dst+#0/1):nt, AND
 *   supports bit-30 accumulate (y += val, vmemu safe) for multi-k_pass / L2 y_acc!
 *   0 B stack frame, 0 spills, 0 calls, --strict-qf32-phi clean, v81 & v79 safe.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hmx_epi_u8s8_quad64_f32_nt_v81
    .type  q4_img_hmx_epi_u8s8_quad64_f32_nt_v81, @function
q4_img_hmx_epi_u8s8_quad64_f32_nt_v81:
{
    r8 = and(r5, #7)                    /* n_rows (1..4) */
    p0 = tstbit(r5, #31)                /* use_nt (caller guarantees 128B align) */
    p3 = tstbit(r5, #30)                /* do_accum (y += val, mutually exclusive w/ :nt) */
    r6 = memw(r29+#0)                   /* bias_64_or_null */
}
{
    p2 = cmp.gtu(r8, #0)
    if (!p2.new) jumpr:nt r31
    p1 = cmp.gtu(r6, #0)                /* has_bias? */
}
{
    r14 = ##32768
    r10 = memw(r2+#0)                   /* sx0 */
    r11 = memw(r2+#4)                   /* sx1 */
}
{
    r12 = memw(r2+#8)                   /* sx2 */
    r13 = memw(r2+#12)                  /* sx3 */
    v28 = vsplat(r14)                   /* int32(32768) */
}
{
    v18 = vsplat(r10)
    v19 = vsplat(r11)
}
{
    v20 = vsplat(r12)
    v21 = vsplat(r13)
    if (!p1) jump .Limg_epi64_nobias
}
{ v29 = vmemu(r6+#0) }                  /* bias[0..31] */
{ v30 = vmemu(r6+#1) }                  /* bias[32..63] */
.Limg_epi64_nobias:
{
    r14 = add(r0, #2048)                /* L_lo */
    r9  = add(r0, #4096)                /* R_hi */
    r6  = #-1                           /* vshuff ctrl (r0..r7!) */
    r7  = #-2                           /* vdeal  ctrl (r0..r7!) */
}
{
    r15 = add(r9, #2048)                /* R_lo */
    r10 = add(r3, r4)                   /* y_r1 */
    v16 = vmem(r1+#0)                   /* sc_w[0..31] */
}
{
    r11 = add(r10, r4)                  /* y_r2 */
    v17 = vmem(r1+#1)                   /* sc_w[32..63] */
}
{
    r12 = add(r11, r4)                  /* y_r3 */
    v0  = vmem(r14+#0)                  /* L_lo */
}
{
    v1 = vmem(r0+#0)                    /* L_hi */
    v10.qf32 = vmpy(v16.sf, v18.sf)     /* sc_L * sx0 */
}
{
    v3:2 = vshuff(v1, v0, r6)           /* L u16[4x32] */
    v11.qf32 = vmpy(v16.sf, v19.sf)     /* sc_L * sx1 */
}
{
    v5:4 = vdeal(v3, v2, r7)            /* v4={r0,r2}, v5={r1,r3} */
    v12.qf32 = vmpy(v16.sf, v20.sf)     /* sc_L * sx2 */
}
{
    v7:6.uw = vzxt(v4.uh)               /* v6=L_r0, v7=L_r2 */
    v13.qf32 = vmpy(v16.sf, v21.sf)     /* sc_L * sx3 */
}
{
    v9:8.uw = vzxt(v5.uh)               /* v8=L_r1, v9=L_r3 */
    v6.w = vsub(v6.w, v28.w)
    v7.w = vsub(v7.w, v28.w)
}
{
    v10.sf = v10.qf32
    v11.sf = v11.qf32
    v8.w = vsub(v8.w, v28.w)
    v9.w = vsub(v9.w, v28.w)
}
{
    v12.sf = v12.qf32
    v13.sf = v13.qf32
    v0 = vmem(r15+#0)                   /* R_lo */
}
{
    v6.sf = v6.w
    v7.sf = v7.w
    v1 = vmem(r9+#0)                    /* R_hi */
}
{
    v8.sf = v8.w
    v9.sf = v9.w
    v24.qf32 = vmpy(v6.sf, v10.sf)      /* L_r0 */
}
{
    v3:2 = vshuff(v1, v0, r6)           /* R u16[4x32] */
    v25.qf32 = vmpy(v8.sf, v11.sf)      /* L_r1 */
}
{
    v5:4 = vdeal(v3, v2, r7)
    v26.qf32 = vmpy(v7.sf, v12.sf)      /* L_r2 */
}
{
    v7:6.uw = vzxt(v4.uh)               /* v6=R_r0, v7=R_r2 */
    v27.qf32 = vmpy(v9.sf, v13.sf)      /* L_r3 */
}
{
    v9:8.uw = vzxt(v5.uh)               /* v8=R_r1, v9=R_r3 */
    v10.qf32 = vmpy(v17.sf, v18.sf)     /* sc_R * sx0 */
}
{
    v24.sf = v24.qf32
    v25.sf = v25.qf32
    v11.qf32 = vmpy(v17.sf, v19.sf)     /* sc_R * sx1 */
}
{
    v26.sf = v26.qf32
    v27.sf = v27.qf32
    v12.qf32 = vmpy(v17.sf, v20.sf)     /* sc_R * sx2 */
}
{
    v13.qf32 = vmpy(v17.sf, v21.sf)     /* sc_R * sx3 */
    v6.w = vsub(v6.w, v28.w)
    v7.w = vsub(v7.w, v28.w)
}
{
    v10.sf = v10.qf32
    v11.sf = v11.qf32
    v8.w = vsub(v8.w, v28.w)
    v9.w = vsub(v9.w, v28.w)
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
    v0.qf32 = vmpy(v6.sf, v10.sf)       /* R_r0 */
}
{
    v1.qf32 = vmpy(v8.sf, v11.sf)       /* R_r1 */
}
{
    v2.qf32 = vmpy(v7.sf, v12.sf)       /* R_r2 */
    v0.sf = v0.qf32
}
{
    v3.qf32 = vmpy(v9.sf, v13.sf)       /* R_r3 */
    v1.sf = v1.qf32
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
    if (!p1) jump .Limg_epi64_store
}
{ v24.qf32 = vadd(v24.sf, v29.sf); v0.qf32 = vadd(v0.sf, v30.sf) }
{ v25.qf32 = vadd(v25.sf, v29.sf); v1.qf32 = vadd(v1.sf, v30.sf) }
{ v26.qf32 = vadd(v26.sf, v29.sf); v2.qf32 = vadd(v2.sf, v30.sf) }
{ v27.qf32 = vadd(v27.sf, v29.sf); v3.qf32 = vadd(v3.sf, v30.sf) }
{ v24.sf = v24.qf32; v0.sf = v0.qf32 }
{ v25.sf = v25.qf32; v1.sf = v1.qf32 }
{ v26.sf = v26.qf32; v2.sf = v2.qf32 }
{ v27.sf = v27.qf32; v3.sf = v3.qf32 }
.Limg_epi64_store:
{
    if (p3) jump:nt .Limg_epi64_accum
}
{
    if (!p0) jump:nt .Limg_epi64_store_u
}
    /* Fast path: 128B-aligned non-temporal (:nt) stores -> 0 WB RFO! */
{ vmem(r3+#0):nt  = v24 }
{ vmem(r3+#1):nt  = v0; p2 = cmp.gtu(r8, #1); if (!p2.new) jumpr:nt r31 }
{ vmem(r10+#0):nt = v25 }
{ vmem(r10+#1):nt = v1; p2 = cmp.gtu(r8, #2); if (!p2.new) jumpr:nt r31 }
{ vmem(r11+#0):nt = v26 }
{ vmem(r11+#1):nt = v2; p2 = cmp.gtu(r8, #3); if (!p2.new) jumpr:nt r31 }
{ vmem(r12+#0):nt = v27 }
{ vmem(r12+#1):nt = v3; jumpr r31 }

.Limg_epi64_store_u:
{ vmemu(r3+#0)  = v24 }
{ vmemu(r3+#1)  = v0 }
{ p2 = cmp.gtu(r8, #1); if (!p2.new) jumpr:nt r31 }
{ vmemu(r10+#0) = v25 }
{ vmemu(r10+#1) = v1 }
{ p2 = cmp.gtu(r8, #2); if (!p2.new) jumpr:nt r31 }
{ vmemu(r11+#0) = v26 }
{ vmemu(r11+#1) = v2 }
{ p2 = cmp.gtu(r8, #3); if (!p2.new) jumpr:nt r31 }
{ vmemu(r12+#0) = v27 }
{ vmemu(r12+#1) = v3 }
{ jumpr r31 }

.Limg_epi64_accum:
{ p2 = cmp.eq(r8, #4); if (!p2.new) jump:nt .Limg_epi64_accum_tail }
    /* Hot 4-row accumulate: vmemu uses xlane -> pair 1 vadd or 1 .sf per vmemu! */
{ v4 = vmemu(r3+#0) }
{ v5 = vmemu(r3+#1) }
{ v6 = vmemu(r10+#0); v24.qf32 = vadd(v24.sf, v4.sf) }
{ v7 = vmemu(r10+#1); v0.qf32  = vadd(v0.sf,  v5.sf) }
{ v8 = vmemu(r11+#0); v25.qf32 = vadd(v25.sf, v6.sf) }
{ v9 = vmemu(r11+#1); v1.qf32  = vadd(v1.sf,  v7.sf) }
{ v4 = vmemu(r12+#0); v26.qf32 = vadd(v26.sf, v8.sf) }
{ v5 = vmemu(r12+#1); v2.qf32  = vadd(v2.sf,  v9.sf) }
{ v27.qf32 = vadd(v27.sf, v4.sf); v24.sf = v24.qf32 }
{ v3.qf32  = vadd(v3.sf,  v5.sf); v0.sf  = v0.qf32 }
{ v25.sf = v25.qf32; vmemu(r3+#0)  = v24 }
{ v1.sf  = v1.qf32;  vmemu(r3+#1)  = v0 }
{ v26.sf = v26.qf32; vmemu(r10+#0) = v25 }
{ v2.sf  = v2.qf32;  vmemu(r10+#1) = v1 }
{ v27.sf = v27.qf32; vmemu(r11+#0) = v26 }
{ v3.sf  = v3.qf32;  vmemu(r11+#1) = v2 }
{ vmemu(r12+#0) = v27 }
{ vmemu(r12+#1) = v3; jumpr r31 }

.Limg_epi64_accum_tail:
    /* Tail n_rows in {1, 2, 3}: zero OOB loads/stores, 0 .qf32 live across any branch! */
{ v4 = vmemu(r3+#0); p2 = cmp.gtu(r8, #1) }
{ v5 = vmemu(r3+#1) }
{ v24.qf32 = vadd(v24.sf, v4.sf) }
{ v0.qf32  = vadd(v0.sf,  v5.sf); v24.sf = v24.qf32 }
{ v0.sf    = v0.qf32; vmemu(r3+#0) = v24 }
{ vmemu(r3+#1) = v0; if (!p2) jumpr:nt r31 }
{ v4 = vmemu(r10+#0); p2 = cmp.gtu(r8, #2) }
{ v5 = vmemu(r10+#1) }
{ v25.qf32 = vadd(v25.sf, v4.sf) }
{ v1.qf32  = vadd(v1.sf,  v5.sf); v25.sf = v25.qf32 }
{ v1.sf    = v1.qf32; vmemu(r10+#0) = v25 }
{ vmemu(r10+#1) = v1; if (!p2) jumpr:nt r31 }
{ v4 = vmemu(r11+#0) }
{ v5 = vmemu(r11+#1) }
{ v26.qf32 = vadd(v26.sf, v4.sf) }
{ v2.qf32  = vadd(v2.sf,  v5.sf); v26.sf = v26.qf32 }
{ v2.sf    = v2.qf32; vmemu(r11+#0) = v26 }
{ vmemu(r11+#1) = v2; jumpr r31 }
    .size q4_img_hmx_epi_u8s8_quad64_f32_nt_v81, .-q4_img_hmx_epi_u8s8_quad64_f32_nt_v81


/* =========================================================================
 * 21. Fix #2c (Turbo Wave): Non-Temporal 64-Float Row Flush (L2 -> DDR :nt)
 *
 *   void q4_img_hvx_copy_row64_nt_v81(
 *       float       *dst_128b [r0], // 128B aligned cold DDR destination
 *       const float *src_128b [r1]);// 128B aligned L2 y_acc_blk source
 *
 *   0 B stack frame, 0 spills, 0 calls, v81 & v79 binary compatible.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_copy_row64_nt_v81
    .type  q4_img_hvx_copy_row64_nt_v81, @function
q4_img_hvx_copy_row64_nt_v81:
{
    v0 = vmem(r1+#0)
}
{
    v1 = vmem(r1+#1)
    vmem(r0+#0):nt = v0
}
{
    vmem(r0+#1):nt = v1
    jumpr r31
}
    .size q4_img_hvx_copy_row64_nt_v81, .-q4_img_hvx_copy_row64_nt_v81


/* =========================================================================
 * 22. Fix #3 (Turbo Wave 2): Paired 32x128 Strided S8 Weight Croton Packer
 *
 *   void q4_img_hmx_pack_wgt_32x128_s8_strided_v81(
 *       const int8_t *src_128b        [r0], // 128B aligned VTCM/DDR row 0
 *       uint32_t      row_stride_128b [r1], // multiple of 128 B
 *       void         *dst_4k_vtcm     [r2], // 128B aligned VTCM dst (lo64+0, hi64+2048)
 *       int32_t      *sum_32_inout    [r3], // 128B aligned L1D in/out [32] int32
 *       uint32_t     *l1_32_inout     [r4], // 128B aligned L1D in/out [32] uint32
 *       void         *l1_stage_2k_128b[r5]);// 128B aligned L1D 2 KiB scratch
 *
 *   Loads each 128B row ONCE (32 loads vs 64!), splits lo64 & hi64 in one
 *   vshuff(#-64) butterfly, stages hi64 into L1D, runs two 4-stage vdeal(#-4)
 *   transposes with 2-pkt pipelined exact sum_w & l1_w (-128 -> +128) accumulated
 *   directly into *sum_32_inout / *l1_32_inout.
 *   0 B stack frame, 0 spills, 0 calls, v81 & v79 binary compatible.
 * ========================================================================= */
.macro Q4_IMG_PACK_WGT_STATS_HEAD vcur
{
    v0.w += vrmpy(\vcur\().b, v4.b)
    v3.b = vsub(v2.b, \vcur\().b)
    q0 = vcmp.gt(v2.b, \vcur\().b)
}
{
    vmem(r2++#1) = \vcur
    v3 = vmux(q0, v3, \vcur)
}
.endm

.macro Q4_IMG_PACK_WGT_STATS_PIPE vcur, vabs_c, vabs_p
{
    v0.w += vrmpy(\vcur\().b, v4.b)
    \vabs_c\().b = vsub(v2.b, \vcur\().b)
    q0 = vcmp.gt(v2.b, \vcur\().b)
}
{
    vmem(r2++#1) = \vcur
    \vabs_c = vmux(q0, \vabs_c, \vcur)
    v1.uw += vrmpy(\vabs_p\().ub, r7.ub)
}
.endm

.macro Q4_IMG_PACK_WGT_STATS_16
    Q4_IMG_PACK_WGT_STATS_HEAD v16
    Q4_IMG_PACK_WGT_STATS_PIPE v18, v5, v3
    Q4_IMG_PACK_WGT_STATS_PIPE v20, v3, v5
    Q4_IMG_PACK_WGT_STATS_PIPE v22, v5, v3
    Q4_IMG_PACK_WGT_STATS_PIPE v24, v3, v5
    Q4_IMG_PACK_WGT_STATS_PIPE v26, v5, v3
    Q4_IMG_PACK_WGT_STATS_PIPE v28, v3, v5
    Q4_IMG_PACK_WGT_STATS_PIPE v30, v5, v3
    Q4_IMG_PACK_WGT_STATS_PIPE v17, v3, v5
    Q4_IMG_PACK_WGT_STATS_PIPE v19, v5, v3
    Q4_IMG_PACK_WGT_STATS_PIPE v21, v3, v5
    Q4_IMG_PACK_WGT_STATS_PIPE v23, v5, v3
    Q4_IMG_PACK_WGT_STATS_PIPE v25, v3, v5
    Q4_IMG_PACK_WGT_STATS_PIPE v27, v5, v3
    Q4_IMG_PACK_WGT_STATS_PIPE v29, v3, v5
    Q4_IMG_PACK_WGT_STATS_PIPE v31, v5, v3
.endm

    .p2align 5
    .globl q4_img_hmx_pack_wgt_32x128_s8_strided_v81
    .type  q4_img_hmx_pack_wgt_32x128_s8_strided_v81, @function
q4_img_hmx_pack_wgt_32x128_s8_strided_v81:
{
    r8  = r0                            /* src_even */
    r9  = add(r0, r1)                   /* src_odd */
    r10 = add(r1, r1)                   /* 2 * row_stride */
    r11 = r5                            /* stage_wr cursor */
}
{
    r12 = r5                            /* stage_rd base (for hi64) */
    r13 = r3                            /* sum_32_inout */
    r14 = r4                            /* l1_32_inout */
    r6  = #-64                          /* vshuff 64B chunk butterfly */
}
    /* Phase 1: Single 32-row pass -> v0..v15 (lo64) + stage_2k[0..15] (hi64) */
    /* Pair 0 */
{ v16 = vmem(r8+#0); r8 = add(r8, r10); r7 = ##0x01010101 }
{ v17.cur = vmem(r9+#0); v19:18 = vshuff(v17, v16, r6); r9 = add(r9, r10) }
    /* Pair 1 */
{ v22 = vmem(r8+#0); r8 = add(r8, r10) }
{ v23.cur = vmem(r9+#0); v21:20 = vshuff(v23, v22, r6); r9 = add(r9, r10) }
    /* Pairs 2..15: commit pair (k-2) alongside pair k load (0 RAW stall!) */
{ v16 = vmem(r8+#0); r8 = add(r8, r10); v0  = v18; vmem(r11++#1) = v19 }
{ v17.cur = vmem(r9+#0); v19:18 = vshuff(v17, v16, r6); r9 = add(r9, r10) }
{ v22 = vmem(r8+#0); r8 = add(r8, r10); v1  = v20; vmem(r11++#1) = v21 }
{ v23.cur = vmem(r9+#0); v21:20 = vshuff(v23, v22, r6); r9 = add(r9, r10) }
{ v16 = vmem(r8+#0); r8 = add(r8, r10); v2  = v18; vmem(r11++#1) = v19 }
{ v17.cur = vmem(r9+#0); v19:18 = vshuff(v17, v16, r6); r9 = add(r9, r10) }
{ v22 = vmem(r8+#0); r8 = add(r8, r10); v3  = v20; vmem(r11++#1) = v21 }
{ v23.cur = vmem(r9+#0); v21:20 = vshuff(v23, v22, r6); r9 = add(r9, r10) }
{ v16 = vmem(r8+#0); r8 = add(r8, r10); v4  = v18; vmem(r11++#1) = v19 }
{ v17.cur = vmem(r9+#0); v19:18 = vshuff(v17, v16, r6); r9 = add(r9, r10) }
{ v22 = vmem(r8+#0); r8 = add(r8, r10); v5  = v20; vmem(r11++#1) = v21 }
{ v23.cur = vmem(r9+#0); v21:20 = vshuff(v23, v22, r6); r9 = add(r9, r10) }
{ v16 = vmem(r8+#0); r8 = add(r8, r10); v6  = v18; vmem(r11++#1) = v19 }
{ v17.cur = vmem(r9+#0); v19:18 = vshuff(v17, v16, r6); r9 = add(r9, r10) }
{ v22 = vmem(r8+#0); r8 = add(r8, r10); v7  = v20; vmem(r11++#1) = v21 }
{ v23.cur = vmem(r9+#0); v21:20 = vshuff(v23, v22, r6); r9 = add(r9, r10) }
{ v16 = vmem(r8+#0); r8 = add(r8, r10); v8  = v18; vmem(r11++#1) = v19 }
{ v17.cur = vmem(r9+#0); v19:18 = vshuff(v17, v16, r6); r9 = add(r9, r10) }
{ v22 = vmem(r8+#0); r8 = add(r8, r10); v9  = v20; vmem(r11++#1) = v21 }
{ v23.cur = vmem(r9+#0); v21:20 = vshuff(v23, v22, r6); r9 = add(r9, r10) }
{ v16 = vmem(r8+#0); r8 = add(r8, r10); v10 = v18; vmem(r11++#1) = v19 }
{ v17.cur = vmem(r9+#0); v19:18 = vshuff(v17, v16, r6); r9 = add(r9, r10) }
{ v22 = vmem(r8+#0); r8 = add(r8, r10); v11 = v20; vmem(r11++#1) = v21 }
{ v23.cur = vmem(r9+#0); v21:20 = vshuff(v23, v22, r6); r9 = add(r9, r10) }
{ v16 = vmem(r8+#0); r8 = add(r8, r10); v12 = v18; vmem(r11++#1) = v19 }
{ v17.cur = vmem(r9+#0); v19:18 = vshuff(v17, v16, r6); r9 = add(r9, r10) }
{ v22 = vmem(r8+#0); r8 = add(r8, r10); v13 = v20; vmem(r11++#1) = v21 }
{ v23.cur = vmem(r9+#0); v21:20 = vshuff(v23, v22, r6); r9 = add(r9, r10) }
    /* Drain Pairs 14..15 + switch r6 to #-4 */
{ v14 = v18; vmem(r11++#1) = v19; r6 = #-4 }
{ v15 = v20; vmem(r11++#1) = v21 }

    /* Phase 2: Half 0 (lo64) 4-stage vdeal(#-4) transpose */
{ v1:0   = vdeal(v1,  v0,  r6) }
{ v3:2   = vdeal(v3,  v2,  r6) }
{ v5:4   = vdeal(v5,  v4,  r6) }
{ v7:6   = vdeal(v7,  v6,  r6) }
{ v9:8   = vdeal(v9,  v8,  r6) }
{ v11:10 = vdeal(v11, v10, r6) }
{ v13:12 = vdeal(v13, v12, r6) }
{ v15:14 = vdeal(v15, v14, r6) }
{ v17:16 = vdeal(v2,  v0,  r6) }
{ v19:18 = vdeal(v3,  v1,  r6) }
{ v21:20 = vdeal(v6,  v4,  r6) }
{ v23:22 = vdeal(v7,  v5,  r6) }
{ v25:24 = vdeal(v10, v8,  r6) }
{ v27:26 = vdeal(v11, v9,  r6) }
{ v29:28 = vdeal(v14, v12, r6) }
{ v31:30 = vdeal(v15, v13, r6) }
{ v1:0   = vdeal(v20, v16, r6) }
{ v3:2   = vdeal(v22, v18, r6) }
{ v5:4   = vdeal(v21, v17, r6) }
{ v7:6   = vdeal(v23, v19, r6) }
{ v9:8   = vdeal(v28, v24, r6) }
{ v11:10 = vdeal(v30, v26, r6) }
{ v13:12 = vdeal(v29, v25, r6) }
{ v15:14 = vdeal(v31, v27, r6) }
{ v17:16 = vdeal(v8,  v0,  r6) }
{ v19:18 = vdeal(v10, v2,  r6) }
{ v21:20 = vdeal(v12, v4,  r6) }
{ v23:22 = vdeal(v14, v6,  r6) }
{ v25:24 = vdeal(v9,  v1,  r6) }
{ v27:26 = vdeal(v11, v3,  r6) }
{ v29:28 = vdeal(v13, v5,  r6) }
{ v31:30 = vdeal(v15, v7,  r6) }

    /* Phase 3: Half 0 store + pipelined in-place sum_w / l1_w accumulate */
{ v0 = vmem(r13+#0); v2 = vxor(v2, v2) }
{ v1 = vmem(r14+#0); v4 = vsplat(r7) }
    Q4_IMG_PACK_WGT_STATS_16
{ v1.uw += vrmpy(v5.ub, r7.ub); vmem(r13+#0) = v0 }

    /* Phase 4: Store half-0 l1_w + reload hi64 from L1D overlapped w/ Stage-1 & 2 vdeal! */
{ vmem(r14+#0) = v1; v0 = vmem(r12++#1) }
{ v1  = vmem(r12++#1) }
{ v2  = vmem(r12++#1) }
{ v3  = vmem(r12++#1) }
{ v4  = vmem(r12++#1); v1:0   = vdeal(v1,  v0,  r6) }
{ v5  = vmem(r12++#1) }
{ v6  = vmem(r12++#1); v3:2   = vdeal(v3,  v2,  r6) }
{ v7  = vmem(r12++#1) }
{ v8  = vmem(r12++#1); v5:4   = vdeal(v5,  v4,  r6) }
{ v9  = vmem(r12++#1); v17:16 = vdeal(v2,  v0,  r6) }
{ v10 = vmem(r12++#1); v7:6   = vdeal(v7,  v6,  r6) }
{ v11 = vmem(r12++#1); v19:18 = vdeal(v3,  v1,  r6) }
{ v12 = vmem(r12++#1); v9:8   = vdeal(v9,  v8,  r6) }
{ v13 = vmem(r12++#1); v21:20 = vdeal(v6,  v4,  r6) }
{ v14 = vmem(r12++#1); v11:10 = vdeal(v11, v10, r6) }
{ v15 = vmem(r12++#1); v23:22 = vdeal(v7,  v5,  r6) }

    /* Phase 5: Finish Half 1 (hi64) transpose */
{ v13:12 = vdeal(v13, v12, r6) }
{ v15:14 = vdeal(v15, v14, r6) }
{ v25:24 = vdeal(v10, v8,  r6) }
{ v27:26 = vdeal(v11, v9,  r6) }
{ v29:28 = vdeal(v14, v12, r6) }
{ v31:30 = vdeal(v15, v13, r6) }
{ v1:0   = vdeal(v20, v16, r6) }
{ v3:2   = vdeal(v22, v18, r6) }
{ v5:4   = vdeal(v21, v17, r6) }
{ v7:6   = vdeal(v23, v19, r6) }
{ v9:8   = vdeal(v28, v24, r6) }
{ v11:10 = vdeal(v30, v26, r6) }
{ v13:12 = vdeal(v29, v25, r6) }
{ v15:14 = vdeal(v31, v27, r6) }
{ v17:16 = vdeal(v8,  v0,  r6) }
{ v19:18 = vdeal(v10, v2,  r6) }
{ v21:20 = vdeal(v12, v4,  r6) }
{ v23:22 = vdeal(v14, v6,  r6) }
{ v25:24 = vdeal(v9,  v1,  r6) }
{ v27:26 = vdeal(v11, v3,  r6) }
{ v29:28 = vdeal(v13, v5,  r6) }
{ v31:30 = vdeal(v15, v7,  r6) }

    /* Phase 6: Half 1 store (dst + 2048..4095) + pipelined sum_w / l1_w accumulate */
{ v0 = vmem(r13+#0); v2 = vxor(v2, v2) }
{ v1 = vmem(r14+#0); v4 = vsplat(r7) }
    Q4_IMG_PACK_WGT_STATS_16
{ v1.uw += vrmpy(v5.ub, r7.ub); vmem(r13+#0) = v0 }
{ vmem(r14+#0) = v1; jumpr r31 }
    .size q4_img_hmx_pack_wgt_32x128_s8_strided_v81, .-q4_img_hmx_pack_wgt_32x128_s8_strided_v81


/* =========================================================================
 * 24. v2.2 HVX 3D-RoPE Interleaved-Pair Rotation (head_dim = 64, LTX-Video-2B)
 *
 *   void q4_hvx_rope3d_interleaved_hd64_f32_v81(
 *       float       *x_f32   [r0],   // [n_tok, n_heads, 64] FP32 in-place
 *       const float *cos_32  [r1],   // [n_tok, 32] FP32
 *       const float *sin_32  [r2],   // [n_tok, 32] FP32
 *       uint32_t     n_tok   [r3],
 *       uint32_t     n_heads [r4]);
 *
 *   0 B stack frame, 0 spills, 0 calls, --strict-qf32-phi & NG-ISA-11 clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_rope3d_interleaved_hd64_f32_v81
    .type  q4_hvx_rope3d_interleaved_hd64_f32_v81, @function
q4_hvx_rope3d_interleaved_hd64_f32_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r5 = #-4
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
}
{
    loop1(.Lr3di_tok_loop, r3)
}
    .falign
.Lr3di_tok_loop:
{
    v20 = vmemu(r1++#1)                 /* cos[0..31] */
}
{
    v21 = vmemu(r2++#1)                 /* sin[0..31] */
    loop0(.Lr3di_head_loop, r4)
}
    .falign
.Lr3di_head_loop:
{
    v0 = vmemu(r0+#0)
}
{
    v1 = vmemu(r0+#1)
}
{
    v1:0 = vdeal(v1, v0, r5)            /* v0=even[0..31], v1=odd[0..31] */
}
{
    v4.qf32 = vmpy(v0.sf, v20.sf)       /* xe * c */
}
{
    v5.qf32 = vmpy(v1.sf, v21.sf)       /* xo * s */
    v4.sf = v4.qf32
}
{
    v6.qf32 = vmpy(v0.sf, v21.sf)       /* xe * s */
    v5.sf = v5.qf32
}
{
    v7.qf32 = vmpy(v1.sf, v20.sf)       /* xo * c */
    v6.sf = v6.qf32
}
{
    v8.qf32 = vsub(v4.sf, v5.sf)        /* ye = xe*c - xo*s */
    v7.sf = v7.qf32
}
{
    v9.qf32 = vadd(v6.sf, v7.sf)        /* yo = xe*s + xo*c */
    v8.sf = v8.qf32
}
{
    v9.sf = v9.qf32
}
{
    v9:8 = vshuff(v9, v8, r5)           /* re-interleave dims 0..63 */
}
{
    vmemu(r0+#0) = v8
}
{
    vmemu(r0+#1) = v9
    r0 = add(r0, #256)
}:endloop0
{
    nop
}:endloop1
{
    jumpr r31
}
    .size q4_hvx_rope3d_interleaved_hd64_f32_v81, .-q4_hvx_rope3d_interleaved_hd64_f32_v81


/* =========================================================================
 * 25. v2.2 HVX 3D-RoPE Split-Half Rotation (head_dim = 64, NeoX / LTX split)
 *
 *   void q4_hvx_rope3d_splithalf_hd64_f32_v81(
 *       float       *x_f32   [r0],   // [n_tok, n_heads, 64] FP32 in-place
 *       const float *cos_32  [r1],   // [n_tok, 32] FP32
 *       const float *sin_32  [r2],   // [n_tok, 32] FP32
 *       uint32_t     n_tok   [r3],
 *       uint32_t     n_heads [r4]);
 *
 *   0 B stack frame, 0 spills, 0 calls, --strict-qf32-phi & NG-ISA-11 clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_rope3d_splithalf_hd64_f32_v81
    .type  q4_hvx_rope3d_splithalf_hd64_f32_v81, @function
q4_hvx_rope3d_splithalf_hd64_f32_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
}
{
    loop1(.Lr3ds_tok_loop, r3)
}
    .falign
.Lr3ds_tok_loop:
{
    v20 = vmemu(r1++#1)                 /* cos[0..31] */
}
{
    v21 = vmemu(r2++#1)                 /* sin[0..31] */
    loop0(.Lr3ds_head_loop, r4)
}
    .falign
.Lr3ds_head_loop:
{
    v0 = vmemu(r0+#0)                   /* x_a = x[0..31] */
}
{
    v1 = vmemu(r0+#1)                   /* x_b = x[32..63] */
    v4.qf32 = vmpy(v0.sf, v20.sf)       /* xa * c */
}
{
    v5.qf32 = vmpy(v1.sf, v21.sf)       /* xb * s */
    v4.sf = v4.qf32
}
{
    v6.qf32 = vmpy(v0.sf, v21.sf)       /* xa * s */
    v5.sf = v5.qf32
}
{
    v7.qf32 = vmpy(v1.sf, v20.sf)       /* xb * c */
    v6.sf = v6.qf32
}
{
    v8.qf32 = vsub(v4.sf, v5.sf)        /* ya = xa*c - xb*s */
    v7.sf = v7.qf32
}
{
    v9.qf32 = vadd(v6.sf, v7.sf)        /* yb = xa*s + xb*c */
    v8.sf = v8.qf32
}
{
    v9.sf = v9.qf32
    vmemu(r0+#0) = v8
}
{
    vmemu(r0+#1) = v9
    r0 = add(r0, #256)
}:endloop0
{
    nop
}:endloop1
{
    jumpr r31
}
    .size q4_hvx_rope3d_splithalf_hd64_f32_v81, .-q4_hvx_rope3d_splithalf_hd64_f32_v81


/* =========================================================================
 * 26. v2.2 Batched 64-Dim Q/K Head-Wise RMSNorm (LTX-Video-2B / hd=64 DiT)
 *
 *   void q4_img_hvx_qk_rmsnorm_hd64_f32_v81(
 *       float       *x_inout  [r0], // [n_heads, 64] FP32 in-place
 *       const float *w_64     [r1], // [64] FP32 norm weight (hoisted once!)
 *       uint32_t     n_heads  [r2], // number of 64-dim heads
 *       float        eps      [r3],
 *       uint32_t     plus_one [r4]);// 1 = (1+w), 0 = w
 *
 *   0 B stack frame, 0 spills, 0 calls, --strict-qf32-phi & NG-ISA-11 clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_qk_rmsnorm_hd64_f32_v81
    .type  q4_img_hvx_qk_rmsnorm_hd64_f32_v81, @function
q4_img_hvx_qk_rmsnorm_hd64_f32_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.gtu(r4, #0)
}
{
    v20 = vmemu(r1+#0)
    r5 = ##0x3F800000                   /* 1.0f */
}
{
    v21 = vmemu(r1+#1)
    v24 = vsplat(r5)
    if (!p1) jump .Limg_qkn64_setup
}
{ v20.qf32 = vadd(v20.sf, v24.sf); v21.qf32 = vadd(v21.sf, v24.sf) }
{ v20.sf = v20.qf32; v21.sf = v21.qf32 }
.Limg_qkn64_setup:
{
    r5 = ##0x3C800000                   /* 1.0f / 64.0f = 0.015625f */
    r6 = ##0x3F000000                   /* 0.5f */
}
{
    r7 = ##0x5F3759DF                   /* rsqrt magic */
    r8 = ##0x3FC00000                   /* 1.5f */
}
{
    v25 = vsplat(r5)                    /* inv_64 */
    v26 = vsplat(r3)                    /* eps */
}
{
    v27 = vsplat(r6)                    /* 0.5f */
    v28 = vsplat(r7)                    /* magic */
}
{
    v29 = vsplat(r8)                    /* 1.5f */
    r9  = #64; r10 = #32; r11 = #16
}
{
    r12 = #8;  r13 = #4;  r14 = #1
    loop0(.Limg_qkn64_loop, r2)
}
    .falign
.Limg_qkn64_loop:
{ v0 = vmemu(r0+#0) }
{ v1 = vmemu(r0+#1); v4.qf32 = vmpy(v0.sf, v0.sf) }
{ v5.qf32 = vmpy(v1.sf, v1.sf); v4.sf = v4.qf32 }
{ v5.sf = v5.qf32 }
{ v4.qf32 = vadd(v4.sf, v5.sf) }
{ v4.sf = v4.qf32 }
    .irp rot, r9, r10, r11, r12, r13
    { v5 = vror(v4, \rot) }
    { v4.qf32 = vadd(v4.sf, v5.sf) }
    { v4.sf = v4.qf32 }
    .endr
{ v4.qf32 = vmpy(v4.sf, v25.sf) }
{ v4.sf = v4.qf32 }
{ v4.qf32 = vadd(v4.sf, v26.sf) }
{ v4.sf = v4.qf32 }
{ v11.qf32 = vmpy(v4.sf, v27.sf); v10.uw = vlsr(v4.uw, r14) }
{ v10.w = vsub(v28.w, v10.w) }
{ v5.qf32 = vmpy(v10.sf, v10.sf) }
{ v5.qf32 = vmpy(v11.qf32, v5.qf32) }
{ v5.sf = v5.qf32 }
{ v5.qf32 = vsub(v29.sf, v5.sf) }
{ v5.sf = v5.qf32 }
{ v10.qf32 = vmpy(v10.sf, v5.sf) }
    .rept 2
{ v5.qf32 = vmpy(v10.qf32, v10.qf32) }
{ v5.qf32 = vmpy(v11.qf32, v5.qf32) }
{ v5.sf = v5.qf32 }
{ v5.qf32 = vsub(v29.sf, v5.sf) }
{ v10.qf32 = vmpy(v10.qf32, v5.qf32) }
    .endr
{ v10.sf = v10.qf32; v5.sf = v5.qf32 }
{ v11.sf = v11.qf32 }
{ v0.qf32 = vmpy(v0.sf, v10.sf) }
{ v1.qf32 = vmpy(v1.sf, v10.sf); v0.sf = v0.qf32 }
{ v0.qf32 = vmpy(v0.sf, v20.sf); v1.sf = v1.qf32 }
{ v1.qf32 = vmpy(v1.sf, v21.sf); v0.sf = v0.qf32 }
{ v1.sf = v1.qf32; vmemu(r0+#0) = v0 }
{ vmemu(r0+#1) = v1; r0 = add(r0, #256) }:endloop0
{
    jumpr r31
}
    .size q4_img_hvx_qk_rmsnorm_hd64_f32_v81, .-q4_img_hvx_qk_rmsnorm_hd64_f32_v81


/* =========================================================================
 * 27. v2.2 XAttention Antidiagonal 15-Probe Block-Score Estimator (hd=64/128)
 *
 *   void q4_img_hvx_xattn_antidiag15_v81(
 *       const float *q_pool_8xhd  [r0], // 128B aligned [8][hd] 8-tok pooled Q
 *       const float *k_pool_8xhd  [r1], // 128B aligned [8][hd] 8-tok pooled K
 *       float       *out_15_f32   [r2], // [15] FP32 scaled antidiagonal scores
 *       uint32_t     hd_64_or_128 [r3], // 64 or 128
 *       float        scale        [r4]);// attn_scale (1/sqrt(hd))
 *
 *   Evaluates all 15 antidiagonal probe pairs covering EVERY diagonal (-7..+7),
 *   column (0..7), and row (0..7) of the 8x8 pooled 64x64 attention block:
 *     out[0..7]  = dot(Q[g], K[7-g]) * scale   (g = 0..7, main antidiag g+h=7)
 *     out[8..14] = dot(Q[g], K[6-g]) * scale   (g = 0..6, adj  antidiag g+h=6)
 *   hd=64 hoists ALL 8 Q_pool rows in v16..v31 and streams K_pool[0..7] ONCE!
 *   0 B stack frame, 0 spills, 0 calls, --strict-qf32-phi & NG-ISA-11 clean.
 * ========================================================================= */
.macro Q4_XATTN_H64_PAIR qa0, qa1, out_a, qb0, qb1, out_b
{ v0 = vmem(r1++#1) }
{ v1 = vmem(r1++#1); v2.qf32 = vmpy(v0.sf, \qa0\().sf) }
{ v3.qf32 = vmpy(v1.sf, \qa1\().sf) }
{ v4.qf32 = vmpy(v0.sf, \qb0\().sf); v2.qf32 = vadd(v2.qf32, v3.qf32) }
{ v5.qf32 = vmpy(v1.sf, \qb1\().sf); v2.sf = v2.qf32; v3.sf = v3.qf32 }
{ v4.qf32 = vadd(v4.qf32, v5.qf32) }
{ v4.sf = v4.qf32; v5.sf = v5.qf32 }
    .irp rot, r6, r7, r8, r9, r10
    { v6 = vror(v2, \rot) }
    { v7 = vror(v4, \rot); v2.qf32 = vadd(v2.sf, v6.sf) }
    { v4.qf32 = vadd(v4.sf, v7.sf); v2.sf = v2.qf32 }
    { v4.sf = v4.qf32 }
    .endr
{ v2.qf32 = vmpy(v2.sf, v15.sf) }
{ v4.qf32 = vmpy(v4.sf, v15.sf); v2.sf = v2.qf32 }
{ v4.sf = v4.qf32 }
{ r12 = vextract(v2, r11) }
{ r13 = vextract(v4, r11) }
{ memw(r2+#\out_a) = r12; memw(r2+#\out_b) = r13 }
.endm

.macro Q4_XATTN_H128_ONE g_idx, h_idx, out_off
{ r12 = add(r0, #(\g_idx * 512)); r13 = add(r1, #(\h_idx * 512)) }
{ v0 = vmem(r12+#0) }
{ v4 = vmem(r13+#0) }
{ v1 = vmem(r12+#1); v8.qf32 = vmpy(v0.sf, v4.sf) }
{ v5 = vmem(r13+#1); v8.sf = v8.qf32 }
{ v2 = vmem(r12+#2); v9.qf32 = vmpy(v1.sf, v5.sf) }
{ v6 = vmem(r13+#2); v9.sf = v9.qf32 }
{ v3 = vmem(r12+#3); v10.qf32 = vmpy(v2.sf, v6.sf); v8.qf32 = vadd(v8.sf, v9.sf) }
{ v7 = vmem(r13+#3); v10.sf = v10.qf32; v8.sf = v8.qf32 }
{ v11.qf32 = vmpy(v3.sf, v7.sf) }
{ v11.sf = v11.qf32 }
{ v10.qf32 = vadd(v10.sf, v11.sf) }
{ v10.sf = v10.qf32 }
{ v8.qf32 = vadd(v8.sf, v10.sf) }
{ v8.sf = v8.qf32 }
    .irp rot, r6, r7, r8, r9, r10
    { v9 = vror(v8, \rot) }
    { v8.qf32 = vadd(v8.sf, v9.sf) }
    { v8.sf = v8.qf32 }
    .endr
{ v8.qf32 = vmpy(v8.sf, v15.sf) }
{ v8.sf = v8.qf32 }
{ r14 = vextract(v8, r11) }
{ memw(r2+#\out_off) = r14 }
.endm

    .p2align 5
    .globl q4_img_hvx_xattn_antidiag15_v81
    .type  q4_img_hvx_xattn_antidiag15_v81, @function
q4_img_hvx_xattn_antidiag15_v81:
{
    v15 = vsplat(r4)                    /* attn_scale */
    r6 = #64; r7 = #32; r8 = #16
}
{
    r9 = #8; r10 = #4; r11 = #0
}
{
    p0 = cmp.eq(r3, #64)
    if (!p0.new) jump:nt .Lxattn_hd128
}
    /* Hoist ALL 8 Q_pool[0..7] (hd=64) into v16..v31 ONCE! */
{ v16 = vmem(r0++#1) }
{ v17 = vmem(r0++#1) }
{ v18 = vmem(r0++#1) }
{ v19 = vmem(r0++#1) }
{ v20 = vmem(r0++#1) }
{ v21 = vmem(r0++#1) }
{ v22 = vmem(r0++#1) }
{ v23 = vmem(r0++#1) }
{ v24 = vmem(r0++#1) }
{ v25 = vmem(r0++#1) }
{ v26 = vmem(r0++#1) }
{ v27 = vmem(r0++#1) }
{ v28 = vmem(r0++#1) }
{ v29 = vmem(r0++#1) }
{ v30 = vmem(r0++#1) }
{ v31 = vmem(r0++#1) }
    /* Stream K_pool[0..6] once each, computing (7-h, h) & (6-h, h) in pairs */
    Q4_XATTN_H64_PAIR v30, v31, 28, v28, v29, 56
    Q4_XATTN_H64_PAIR v28, v29, 24, v26, v27, 52
    Q4_XATTN_H64_PAIR v26, v27, 20, v24, v25, 48
    Q4_XATTN_H64_PAIR v24, v25, 16, v22, v23, 44
    Q4_XATTN_H64_PAIR v22, v23, 12, v20, v21, 40
    Q4_XATTN_H64_PAIR v20, v21,  8, v18, v19, 36
    Q4_XATTN_H64_PAIR v18, v19,  4, v16, v17, 32
    /* Final K_pool[7] x Q_pool[0] -> out[0] */
{ v0 = vmem(r1++#1) }
{ v1 = vmem(r1++#1); v2.qf32 = vmpy(v0.sf, v16.sf) }
{ v3.qf32 = vmpy(v1.sf, v17.sf) }
{ v2.qf32 = vadd(v2.qf32, v3.qf32); v3.sf = v3.qf32 }
{ v2.sf = v2.qf32 }
    .irp rot, r6, r7, r8, r9, r10
    { v6 = vror(v2, \rot) }
    { v2.qf32 = vadd(v2.sf, v6.sf) }
    { v2.sf = v2.qf32 }
    .endr
{ v2.qf32 = vmpy(v2.sf, v15.sf) }
{ v2.sf = v2.qf32 }
{ r12 = vextract(v2, r11) }
{ memw(r2+#0) = r12; jumpr r31 }

.Lxattn_hd128:
{
    p0 = cmp.eq(r3, #128)
    if (!p0.new) jumpr:nt r31
}
    Q4_XATTN_H128_ONE 0, 7,  0
    Q4_XATTN_H128_ONE 1, 6,  4
    Q4_XATTN_H128_ONE 2, 5,  8
    Q4_XATTN_H128_ONE 3, 4, 12
    Q4_XATTN_H128_ONE 4, 3, 16
    Q4_XATTN_H128_ONE 5, 2, 20
    Q4_XATTN_H128_ONE 6, 1, 24
    Q4_XATTN_H128_ONE 7, 0, 28
    Q4_XATTN_H128_ONE 0, 6, 32
    Q4_XATTN_H128_ONE 1, 5, 36
    Q4_XATTN_H128_ONE 2, 4, 40
    Q4_XATTN_H128_ONE 3, 3, 44
    Q4_XATTN_H128_ONE 4, 2, 48
    Q4_XATTN_H128_ONE 5, 1, 52
    Q4_XATTN_H128_ONE 6, 0, 56
{
    jumpr r31
}
    .size q4_img_hvx_xattn_antidiag15_v81, .-q4_img_hvx_xattn_antidiag15_v81


/* =========================================================================
 * 28. v2.3 Pure-ASM Branchless Tanh-Approx GELU (0 spills, 0 calls, 0 .cur)
 *
 *   void q4_img_hvx_gelu_approx_f32_v81(
 *       float       *dst      [r0], // FP32 out (in-place safe, vmemu)
 *       const float *src      [r1], // FP32 in  (vmemu)
 *       uint32_t     n_mult32 [r2]);// multiple of 32 (e.g. 32 or 64)
 *
 *   Computes x * sigmoid(2*sqrt(2/pi)*xc*(1 + 0.044715*xc^2)), xc=clamp(x,-12,12)
 *   using exact 6th-order Pade+NR sigmoid (matching q4_img_hvx_silu_mul_quad64_v81).
 *   0 B stack frame, 0 spills, 0 calls, 0 XQF32, 0 .cur->.qf32, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_gelu_approx_f32_v81
    .type  q4_img_hvx_gelu_approx_f32_v81, @function
q4_img_hvx_gelu_approx_f32_v81:
{
    r3 = lsr(r2, #5)
    p0 = cmp.gtu(r2, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r4 = ##0x7FFFFFFF                   /* abs_mask */
    r5 = ##0x80000000                   /* sgn_mask */
}
{
    v16 = vsplat(r4)
    v17 = vsplat(r5)
    r4 = ##0x41400000                   /* 12.0f clamp */
}
{
    v18 = vsplat(r4)
    r4 = ##0x3FCC422A                   /* 2 * sqrt(2 / pi) = 1.59576912f */
}
{
    v19 = vsplat(r4)
    r5 = ##0x3D372713                   /* 0.044715f */
}
{
    v20 = vsplat(r5)
    r4 = ##0x41900000                   /* +18.0f (HI_CLAMP) */
}
{
    v22 = vsplat(r4)
    r4 = ##0xC2AA0000                   /* -85.0f (LO_CLAMP) */
}
{
    v23 = vsplat(r4)
    r5 = ##0x3F38AA3B                   /* 0.5 * log2(e) */
}
{
    v24 = vsplat(r5)
    r4 = ##0x4B400000                   /* 1.5 * 2^23 magic round */
}
{
    v25 = vsplat(r4)
    r4 = ##0x3FB8AA3B                   /* log2(e) */
}
{
    v26 = vsplat(r4)
    r5 = ##0x3E8DF4E0                   /* c2 = 2*ln(2)/5 */
}
{
    v27 = vsplat(r5)
    r4 = ##0x3D03321A                   /* c1 = (2*ln(2))^2/60 */
}
{
    v28 = vsplat(r4)
    r4 = ##0x3F800000                   /* 1.0f */
}
{
    v29 = vsplat(r4)
    r5 = ##0x7EF311C3                   /* optimal 6th-order NR rcp seed */
}
{
    v30 = vsplat(r5)
    v31 = #0                            /* 0.0f */
    r11 = #24
}
{
    loop0(.Limg_gelu_loop, r3)
}
    .falign
.Limg_gelu_loop:
{ v0 = vmemu(r1++#1) }
{ v1 = vand(v0, v16); v2 = vand(v0, v17) }
{ v1.w = vmin(v1.w, v18.w) }
{ v1 = vor(v1, v2) }                    /* xc = clamp(x, -12, 12) */
{ v2.qf32 = vmpy(v1.sf, v1.sf) }        /* xc^2 */
{ v3.qf32 = vmpy(v1.sf, v19.sf); v2.sf = v2.qf32 }
{ v2.qf32 = vmpy(v2.sf, v20.sf); v3.sf = v3.qf32 }
{ v2.qf32 = vadd(v2.qf32, v29.sf) }     /* 1 + c2*xc^2 */
{ v2.sf = v2.qf32 }
{ v1.qf32 = vmpy(v3.sf, v2.sf) }        /* u = c1*xc*(1 + c2*xc^2) */
{ v1.sf = v1.qf32 }
{ q0 = vcmp.gt(v1.sf, v22.sf); q1 = vcmp.gt(v23.sf, v1.sf) }
{ v1 = vmux(q0, v22, v1) }
{ v1 = vmux(q1, v23, v1) }
{ v2.qf32 = vmpy(v1.sf, v24.sf) }
{ v3.qf32 = vadd(v2.qf32, v25.sf) }
{ v3.sf = v3.qf32 }
{ v4.w = vsub(v3.w, v25.w); v3.qf32 = vsub(v3.sf, v25.sf) }
{ v3.sf = v3.qf32 }
{ v2.qf32 = vsub(v2.qf32, v3.sf) }
{ v3.qf32 = vmpy(v2.qf32, v2.qf32) }
{ v3.sf = v3.qf32 }
{ v5.qf32 = vmpy(v3.sf, v27.sf) }
{ v6.qf32 = vmpy(v3.sf, v28.sf); v5.qf32 = vadd(v5.qf32, v26.sf) }
{ v6.qf32 = vadd(v6.qf32, v29.sf); v5.sf = v5.qf32 }
{ v6.qf32 = vmpy(v2.qf32, v6.qf32) }
{ v6.sf = v6.qf32; v2.sf = v2.qf32 }
{ v2.qf32 = vadd(v5.sf, v6.sf); v3.qf32 = vsub(v5.sf, v6.sf) }
{ v2.sf = v2.qf32; v3.sf = v3.qf32 }
{ v2.w += vasl(v4.w, r11) }
{ v3.qf32 = vadd(v2.sf, v3.sf) }
{ v3.sf = v3.qf32 }
{ v4.w = vsub(v30.w, v3.w) }
{ v3.qf32 = vmpy(v3.sf, v4.sf) }
{ v2.qf32 = vmpy(v2.sf, v4.sf); v3.qf32 = vsub(v3.qf32, v29.sf) }
{ v4.qf32 = vmpy(v3.qf32, v3.qf32); v6.sf = v3.qf32 }
{ v5.qf32 = vadd(v4.qf32, v29.sf); v4.qf32 = vmpy(v4.qf32, v3.qf32) }
{ v5.qf32 = vsub(v5.qf32, v6.sf); v4.sf = v4.qf32 }
{ v2.qf32 = vmpy(v2.qf32, v5.qf32); v4.qf32 = vsub(v29.sf, v4.sf) }
{ v2.qf32 = vmpy(v2.qf32, v4.qf32); v5.sf = v5.qf32 }
{ v2.sf = v2.qf32; v4.sf = v4.qf32 }
{ v2.qf32 = vmpy(v2.sf, v0.sf); v3.sf = v3.qf32 }
{ v2.sf = v2.qf32 }
{ v2 = vmux(q1, v31, v2) }
{ v2 = vmux(q0, v0, v2) }
{ vmemu(r0++#1) = v2 }:endloop0
{
    jumpr r31
}
    .size q4_img_hvx_gelu_approx_f32_v81, .-q4_img_hvx_gelu_approx_f32_v81


/* =========================================================================
 * 29. v2.3 Waraqa OCR Stem.0 9-Tap 1->32 Conv3x3 + Bias + Fused GELU
 *
 *   void q4_img_hvx_ocr_stem0_pix32_v81(
 *       float          *dst32   [r0], // [32] FP32 output (vmemu)
 *       const uint32_t *x9_bits [r1], // [9] IEEE FP32 bit patterns
 *       const float    *w9x32   [r2], // [9][32] FP32 128B aligned weights
 *       const float    *b32     [r3]);// [32] FP32 128B aligned bias
 *
 *   0 B stack frame, 0 spills, 0 calls (tail-jumps to gelu_approx), 0 .cur->.qf32.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_ocr_stem0_pix32_v81
    .type  q4_img_hvx_ocr_stem0_pix32_v81, @function
q4_img_hvx_ocr_stem0_pix32_v81:
{
    v0 = vmem(r3+#0)                    /* bias[0..31] */
    loop0(.Limg_stem0_tap, #9)
}
    .falign
.Limg_stem0_tap:
{
    r4 = memw(r1++#4)
    v1 = vmem(r2++#1)
}
{
    v2 = vsplat(r4)
}
{
    v3.qf32 = vmpy(v2.sf, v1.sf)
}
{
    v3.sf = v3.qf32
}
{
    v0.qf32 = vadd(v0.sf, v3.sf)
}
{
    v0.sf = v0.qf32
}:endloop0
{
    vmemu(r0+#0) = v0
    r1 = r0
    r2 = #32
    jump q4_img_hvx_gelu_approx_f32_v81
}
    .size q4_img_hvx_ocr_stem0_pix32_v81, .-q4_img_hvx_ocr_stem0_pix32_v81


/* =========================================================================
 * 30. v2.3 Waraqa OCR Depthwise Conv1d(k=9) + Bias + Residual (32 Channels)
 *
 *   void q4_img_hvx_ocr_dw1d_tap9_vec32_v81(
 *       float              *dst32   [r0], // [32] FP32 out (128B aligned)
 *       const float        *x_cur32 [r1], // [32] FP32 residual (128B aligned)
 *       const float        *b32     [r2], // [32] FP32 bias (128B aligned)
 *       const float *const *xp9     [r3], // [9] pointers to 128B-aligned [32] inputs
 *       const float        *w_9c_c  [r4], // [9][D] weights at channel offset c
 *       uint32_t            D_bytes [r5]);// D * sizeof(float) byte stride
 *
 *   Eliminates all LLVM-21 .cur->.qf32 v79 hazards!
 *   0 B stack frame, 0 spills, 0 calls, 0 .cur->.qf32, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_ocr_dw1d_tap9_vec32_v81
    .type  q4_img_hvx_ocr_dw1d_tap9_vec32_v81, @function
q4_img_hvx_ocr_dw1d_tap9_vec32_v81:
{
    v0 = vmem(r1+#0)                    /* x_cur32 */
}
{
    v1 = vmem(r2+#0)                    /* b32 */
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
    loop0(.Limg_dw1d_tap, #9)
}
    .falign
.Limg_dw1d_tap:
{
    r6 = memw(r3++#4)
    v1 = vmem(r4+#0)
    r4 = add(r4, r5)
}
{
    v2 = vmem(r6+#0)
}
{
    v3.qf32 = vmpy(v2.sf, v1.sf)
}
{
    v3.sf = v3.qf32
}
{
    v0.qf32 = vadd(v0.sf, v3.sf)
}
{
    v0.sf = v0.qf32
}:endloop0
{
    vmem(r0+#0) = v0
    jumpr r31
}
    .size q4_img_hvx_ocr_dw1d_tap9_vec32_v81, .-q4_img_hvx_ocr_dw1d_tap9_vec32_v81


/* =========================================================================
 * 31. v2.3 Leaf Zero-Spill HVX Helpers (eliminates all C-worker vmem(r29) spills)
 *   - q4_img_hvx_add_i32x32_v81(dst_128b, src_128b): dst[0..31] += src[0..31]
 *   - q4_img_hvx_xor80_copy64_v81(dst64, src128):    dst[0..63] = src[0..63] ^ 0x80
 *   - q4_img_hvx_pack_hd64_q_quad_u8_v81(quad_u8, q_crot_q): pack 4x64 u8 -> VTCM
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_add_i32x32_v81
    .type  q4_img_hvx_add_i32x32_v81, @function
q4_img_hvx_add_i32x32_v81:
{
    v0 = vmem(r0+#0)
}
{
    v1 = vmem(r1+#0)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    vmem(r0+#0) = v0
    jumpr r31
}
    .size q4_img_hvx_add_i32x32_v81, .-q4_img_hvx_add_i32x32_v81

    .p2align 5
    .globl q4_img_hvx_xor80_copy64_v81
    .type  q4_img_hvx_xor80_copy64_v81, @function
q4_img_hvx_xor80_copy64_v81:
{
    v0 = vmem(r1+#0)
    r2 = ##0x80808080
}
{
    v1 = vsplat(r2)
    r3 = #0
}
{
    v0 = vxor(v0, v1)
    r4 = #64
}
{
    vmem(r1+#0) = v0
    loop0(.Limg_xor80_cp, #16)
}
    .falign
.Limg_xor80_cp:
{
    r5 = memw(r1++#4)
    memw(r0++#4) = r5.new
}:endloop0
{
    jumpr r31
}
    .size q4_img_hvx_xor80_copy64_v81, .-q4_img_hvx_xor80_copy64_v81

    .p2align 5
    .globl q4_img_hvx_pack_hd64_q_quad_u8_v81
    .type  q4_img_hvx_pack_hd64_q_quad_u8_v81, @function
q4_img_hvx_pack_hd64_q_quad_u8_v81:
{
    v0 = vmem(r0+#0)
    r2 = #-1
    r3 = #-2
}
{
    v1 = vmem(r0+#1)
}
{
    v2 = vmem(r0+#2)
    v5:4 = vshuff(v1, v0, r2)
}
{
    v3 = vmem(r0+#3)
    r4 = add(r1, #2048)
}
{
    v7:6 = vshuff(v3, v2, r2)
}
{
    v9:8 = vshuff(v6, v4, r3)
}
{
    vmem(r1+#0) = v8
}
{
    vmem(r4+#0) = v9
    jumpr r31
}
    .size q4_img_hvx_pack_hd64_q_quad_u8_v81, .-q4_img_hvx_pack_hd64_q_quad_u8_v81


/* =========================================================================
 * Wave v3.0.2 Out-of-Place Sandwich Post-RMSNorm + Residual Add (S3-DiT A7/B6)
 *
 *   void q4_img_hvx_rmsnorm_res_add_out_f32_v81(const q4_img_rnres_out_arg_t *arg [r0]);
 *   Computes dst[i] = x_in[i] + (y_in[i] * inv_rms(y_in)) * eff_w[i].
 *   Eliminates single-threaded scalar memcpy(x_work, x) & memcpy(x, x_work) while
 *   keeping caller x 100% atomic on preemption/error.
 *   0 B stack frame, 0 spills, 0 calls, --strict-qf32-phi & NG-ISA-11 clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_rmsnorm_res_add_out_f32_v81
    .type  q4_img_hvx_rmsnorm_res_add_out_f32_v81, @function
q4_img_hvx_rmsnorm_res_add_out_f32_v81:
{
    r5 = memw(r0 + #16)                 /* d_mult32 */
    r1 = memw(r0 + #0)                  /* dst */
}
{
    r13 = lsr(r5, #5)                   /* n_vecs = d / 32 */
    p0 = cmp.gtu(r5, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r2 = memw(r0 + #4)                  /* x_in */
    r3 = memw(r0 + #8)                  /* y_in */
}
{
    r4 = memw(r0 + #12)                 /* eff_w */
    r6 = memw(r0 + #20)                 /* inv_d */
}
{
    r7 = memw(r0 + #24)                 /* eps */
}
{
    r0 = r3                             /* pass-1 y_in read cursor */
    v0 = vxor(v0, v0)
    loop0(.Limg_rnreso_ss_loop, r13)
}
    .falign
.Limg_rnreso_ss_loop:
{
    v1 = vmemu(r0++#1)
}
{
    v2.qf32 = vmpy(v1.sf, v1.sf)
}
{
    v2.sf = v2.qf32
}
{
    v0.qf32 = vadd(v0.qf32, v2.sf)
}:endloop0
{
    v0.sf = v0.qf32
    r8 = #64; r9 = #32; r10 = #16
}
{
    r11 = #8; r12 = #4
}
    .irp rot, r8, r9, r10, r11, r12
    { v1 = vror(v0, \rot) }
    { v0.qf32 = vadd(v0.sf, v1.sf) }
    { v0.sf = v0.qf32 }
    .endr
{
    v15 = vsplat(r6)                    /* inv_d */
    v6  = vsplat(r7)                    /* eps */
    r8  = ##0x3F000000                  /* 0.5f */
}
{
    v0.qf32 = vmpy(v0.sf, v15.sf)
    r9 = ##0x5F3759DF
}
{
    v0.sf = v0.qf32
    v7 = vsplat(r8)
    v8 = vsplat(r9)
}
{
    v0.qf32 = vadd(v0.sf, v6.sf)
    r10 = ##0x3FC00000                  /* 1.5f */
    r11 = #1
}
{
    v0.sf = v0.qf32
    v9 = vsplat(r10)
}
{
    v11.qf32 = vmpy(v0.sf, v7.sf)
    v10.uw = vlsr(v0.uw, r11)
}
{
    v10.w = vsub(v8.w, v10.w)
}
    /* 3-step NR rsqrt -> exact inv_rms in v10.sf */
{ v1.qf32 = vmpy(v10.sf, v10.sf) }
{ v1.qf32 = vmpy(v11.qf32, v1.qf32) }
{ v1.sf = v1.qf32 }
{ v1.qf32 = vsub(v9.sf, v1.sf) }
{ v1.sf = v1.qf32 }
{ v10.qf32 = vmpy(v10.sf, v1.sf) }
    .rept 2
{ v1.qf32 = vmpy(v10.qf32, v10.qf32) }
{ v1.qf32 = vmpy(v11.qf32, v1.qf32) }
{ v1.sf = v1.qf32 }
{ v1.qf32 = vsub(v9.sf, v1.sf) }
{ v10.qf32 = vmpy(v10.qf32, v1.qf32) }
    .endr
{
    v10.sf = v10.qf32
    v11.sf = v11.qf32                   /* kill .qf32 cleanly */
    loop0(.Limg_rnreso_add_loop, r13)
}
    .falign
.Limg_rnreso_add_loop:
{
    v1 = vmemu(r3++#1)                  /* y_in */
}
{
    v2 = vmemu(r4++#1)                  /* eff_w */
    v4.qf32 = vmpy(v1.sf, v10.sf)       /* y_in * inv_rms */
}
{
    v3 = vmemu(r2++#1)                  /* x_in */
    v4.sf = v4.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v2.sf)        /* norm(y_in) * eff_w */
}
{
    v3.qf32 = vadd(v4.qf32, v3.sf)      /* x_in + norm(y_in) * eff_w */
}
{
    v3.sf = v3.qf32
}
{
    vmemu(r1++#1) = v3                  /* dst */
}:endloop0
{
    jumpr r31
}
    .size q4_img_hvx_rmsnorm_res_add_out_f32_v81, .-q4_img_hvx_rmsnorm_res_add_out_f32_v81


/* =========================================================================
 * Wave v3.0.2 Out-of-Place Gated Residual Add (S3-DiT & Double Block)
 *
 *   void q4_img_hvx_gate_res_add_out_f32_v81(
 *       float       *dst      [r0],     // [d_mult32] FP32 out
 *       const float *x_in     [r1],     // [d_mult32] FP32 residual base
 *       const float *gate     [r2],     // [d_mult32] FP32
 *       const float *y        [r3],     // [d_mult32] FP32
 *       uint32_t     d_mult32 [r4]);    // multiple of 32 (>= 32)
 *
 *   Computes dst[i] = x_in[i] + gate[i] * y[i] in strict FP32/QF32.
 *   0 B stack frame, 0 spills, 0 calls.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_gate_res_add_out_f32_v81
    .type  q4_img_hvx_gate_res_add_out_f32_v81, @function
q4_img_hvx_gate_res_add_out_f32_v81:
{
    r5 = lsr(r4, #5)                    /* n_vecs = d / 32 */
    p0 = cmp.gtu(r4, #31)
    if (!p0.new) jumpr:nt r31
}
{
    loop0(.Lgate_reso_loop, r5)
}
    .falign
.Lgate_reso_loop:
{
    v0 = vmemu(r2++#1)                  /* gate */
}
{
    v1 = vmemu(r3++#1)                  /* y */
}
{
    v2 = vmemu(r1++#1)                  /* x_in */
    v3.qf32 = vmpy(v0.sf, v1.sf)        /* unrounded 32-bit-mantissa gate * y */
}
{
    v2.qf32 = vadd(v3.qf32, v2.sf)      /* fused single-rounding x_in + gate * y */
}
{
    v2.sf = v2.qf32
}
{
    vmemu(r0++#1) = v2                  /* dst */
}:endloop0
{
    jumpr r31
}
    .size q4_img_hvx_gate_res_add_out_f32_v81, .-q4_img_hvx_gate_res_add_out_f32_v81


/* =========================================================================
 * Wave v3.0.2 128B HVX Vector Copy & Zero (Multi-Thread DDR Bandwidth!)
 *
 *   void q4_img_hvx_copy_f32_v81(float *dst [r0], const float *src [r1], uint32_t n_mult32 [r2]);
 *   void q4_img_hvx_zero_f32_v81(float *dst [r0], uint32_t n_mult32 [r1]);
 *   0 B stack frame, 0 spills, 0 calls.
 * ========================================================================= */
    .p2align 5
    .globl q4_img_hvx_copy_f32_v81
    .type  q4_img_hvx_copy_f32_v81, @function
q4_img_hvx_copy_f32_v81:
{
    r3 = lsr(r2, #5)                    /* n_vecs = n / 32 */
    p0 = cmp.gtu(r2, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r4 = lsr(r3, #1)                    /* n_pairs = n_vecs / 2 */
    p1 = tstbit(r3, #0)                 /* trailing odd vector */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Limg_copy_f32_tail
}
{
    loop0(.Limg_copy_f32_pair, r4)
}
    .falign
.Limg_copy_f32_pair:
{
    v0 = vmemu(r1++#1)
}
{
    v1 = vmemu(r1++#1)
}
{
    vmemu(r0++#1) = v0
}
{
    vmemu(r0++#1) = v1
}:endloop0
.Limg_copy_f32_tail:
{
    if (!p1) jumpr:t r31
}
{
    v0 = vmemu(r1+#0)
}
{
    vmemu(r0+#0) = v0
    jumpr r31
}
    .size q4_img_hvx_copy_f32_v81, .-q4_img_hvx_copy_f32_v81

    .p2align 5
    .globl q4_img_hvx_zero_f32_v81
    .type  q4_img_hvx_zero_f32_v81, @function
q4_img_hvx_zero_f32_v81:
{
    r2 = lsr(r1, #5)                    /* n_vecs = n / 32 */
    p0 = cmp.gtu(r1, #31)
    if (!p0.new) jumpr:nt r31
}
{
    v0 = vxor(v0, v0)
    loop0(.Limg_zero_f32_loop, r2)
}
    .falign
.Limg_zero_f32_loop:
{
    vmemu(r0++#1) = v0
}:endloop0
{
    jumpr r31
}
    .size q4_img_hvx_zero_f32_v81, .-q4_img_hvx_zero_f32_v81
