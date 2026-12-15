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
    v20 = vsplat(r5)                    /* scale_f32 */
}
{
    v0 = vmemu(r4+#0)                   /* sk_f32[0..31] */
    v15.qf32 = vmpy(v18.sf, v20.sf)     /* scale * 2^p */
}
{
    v15.sf = v15.qf32
}
{
    v14.qf32 = vmpy(v0.sf, v15.sf)      /* sk_f32 * scale * 2^p */
}
{
    v14.sf = v14.qf32
}
{
    vmemu(r3+#0) = v14
    jumpr r31
}
    .size q4_hvx_fill_i8_bias_hilo_f32_v81, .-q4_hvx_fill_i8_bias_hilo_f32_v81
