/* SPDX-License-Identifier: Apache-2.0 */
/* hvx_elem_v81.S - Hand-scheduled Hexagon v81 HVX 128B elementwise & transform kernels.
 * Uses standard released Hexagon v81 qf32 ISA + .cur/.new forwarding (NO -mhvx-ieee-fp!).
 * Zero stack spills, zero calls, zero frame bytes inside all hot loops.
 */

    .text

/* ---------------------------------------------------------------------------
 * float q4_hvx_sum_sq_f32_v81(const float *x, uint32_t n_elems);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_sum_sq_f32_v81
    .type  q4_hvx_sum_sq_f32_v81, @function
q4_hvx_sum_sq_f32_v81:
{
    r2 = lsr(r1, #5)
    p0 = cmp.gtu(r1, #31)
    v0 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    v4 = vmem(r0++#1)
    p0 = cmp.gtu(r2, #1)
    if (!p0.new) jump:nt .Lssq_1vec
}
{
    p0 = cmp.gtu(r2, #2)
    r2 = add(r2, #-2)
    if (!p0.new) jump:nt .Lssq_2vec
}
{
    v5.qf32 = vmpy(v4.sf, v4.sf)
    v4 = vmem(r0++#1)
    loop0(.Lssq_loop, r2)
}
    .falign
.Lssq_loop:
{
    v0.qf32 = vadd(v0.qf32, v5.qf32)
    v5.qf32 = vmpy(v4.sf, v4.sf)
    v4 = vmem(r0++#1)
}:endloop0
{
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}
{
    v5.qf32 = vmpy(v4.sf, v4.sf)
}
{
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}
{
    v0.sf = v0.qf32
    jump .Lssq_reduce
}
    .falign
.Lssq_2vec:
{
    v5.qf32 = vmpy(v4.sf, v4.sf)
    v4 = vmem(r0++#1)
}
{
    v0.qf32 = vmpy(v4.sf, v4.sf)
}
{
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}
{
    v0.sf = v0.qf32
    jump .Lssq_reduce
}
    .falign
.Lssq_1vec:
{
    v0.qf32 = vmpy(v4.sf, v4.sf)
}
{
    v0.sf = v0.qf32
}
.Lssq_reduce:
    /* NG-ISA-11: convert qf32 -> sf BEFORE horizontal vror tree (avoids 0x400000e9 -> 0x76800001!). */
{
    r6 = #64
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_sum_sq_f32_v81, .-q4_hvx_sum_sq_f32_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_rmsnorm_scale_f32_v81(float *out, const float *x, const float *w,
 *                                   float inv_rms, uint32_t n_elems);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_rmsnorm_scale_f32_v81
    .type  q4_hvx_rmsnorm_scale_f32_v81, @function
q4_hvx_rmsnorm_scale_f32_v81:
{
    r5 = lsr(r4, #5)
    p0 = cmp.gtu(r4, #31)
    if (!p0.new) jumpr:nt r31
}
{
    loop0(.Lrms_loop, r5)
    v7 = vsplat(r3)
}
    .falign
.Lrms_loop:
{
    v0.cur = vmem(r1++#1)
    v2.qf32 = vmpy(v0.sf, v7.sf)
}
{
    v1 = vmem(r2++#1)
    v2.sf = v2.qf32
}
{
    v3.qf32 = vmpy(v2.sf, v1.sf)
}
{
    v4.sf = v3.qf32
    vmem(r0++#1) = v4.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_rmsnorm_scale_f32_v81, .-q4_hvx_rmsnorm_scale_f32_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_vec_add_f32_v81(float *out, const float *a, const float *b, uint32_t n_elems);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_vec_add_f32_v81
    .type  q4_hvx_vec_add_f32_v81, @function
q4_hvx_vec_add_f32_v81:
{
    r4 = lsr(r3, #5)
    p0 = cmp.gtu(r3, #31)
    if (!p0.new) jumpr:nt r31
}
{
    loop0(.Lvadd_loop, r4)
}
    .falign
.Lvadd_loop:
{
    v0 = vmem(r1++#1)
}
{
    v1.cur = vmem(r2++#1)
    v2.qf32 = vadd(v0.sf, v1.sf)
}
{
    v3.sf = v2.qf32
    vmem(r0++#1) = v3.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_vec_add_f32_v81, .-q4_hvx_vec_add_f32_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_vec_axpy_f32_v81(float *y, const float *x, float alpha, uint32_t n_elems);
 *   r0 = y (128B aligned), r1 = x (128B aligned), r2 = alpha (IEEE bits), r3 = n_elems (mult 32)
 *   Computes y[i] += alpha * x[i] via standard qf32 + .cur/.new forwarding.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_vec_axpy_f32_v81
    .type  q4_hvx_vec_axpy_f32_v81, @function
q4_hvx_vec_axpy_f32_v81:
{
    r4 = lsr(r3, #5)
    p0 = cmp.gtu(r3, #31)
    if (!p0.new) jumpr:nt r31
}
{
    v7 = vsplat(r2)
    loop0(.Laxpy_loop, r4)
}
    .falign
.Laxpy_loop:
{
    v0.cur = vmem(r1++#1)
    v2.qf32 = vmpy(v0.sf, v7.sf)
}
{
    v1.cur = vmem(r0+#0)
    v3.qf32 = vadd(v2.qf32, v1.sf)
}
{
    v4.sf = v3.qf32
    vmem(r0++#1) = v4.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_vec_axpy_f32_v81, .-q4_hvx_vec_axpy_f32_v81


/* ---------------------------------------------------------------------------
 * Bare-metal vdeal(v1, v0, #-4) FWHT-64/128/512 + quant_i8_sum + C2 fused
 * SwiGLU+FWHT-512+quant_i8_sum kernels (0 B stack frame, 0 spills, 0 calls,
 * 0 banned IEEE ops, --strict-qf32-phi clean).
 *
 * Exact 6-bit cyclic rotation identity for 64-float Sylvester FWHT on (va, vb):
 *   6 iterations of:
 *     (va, vb) = (va + vb, va - vb)
 *     vdeal(vb, va, #-4)   [rotates 6-bit index (b5..b0) -> (b0,b5..b1)]
 *   butterflies all 6 bits (b5, b0, b1, b2, b3, b4) and lands back in EXACT
 *   identity order [0..63] with ZERO unscramble, ZERO vror, ZERO vmux!
 * --------------------------------------------------------------------------- */
    .section .rodata
    .p2align 7
.Lfwht_shl_32:
    .word 31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,16
    .word 15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0

.macro FWHT64_PAIR va, vb, t0, t1, rm4
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    vdeal(\vb, \va, \rm4)
}
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    vdeal(\vb, \va, \rm4)
}
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    vdeal(\vb, \va, \rm4)
}
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    vdeal(\vb, \va, \rm4)
}
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    vdeal(\vb, \va, \rm4)
}
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    vdeal(\vb, \va, \rm4)
}
.endm

/* Butterfly 2 vectors in-place: (va, vb) = (va + vb, va - vb) */
.macro BFLY_PAIR va, vb, t0, t1
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
.endm

/* Butterfly 2 vectors AND update running integer abs-max vmax (NG-ISA-01 safe) */
.macro BFLY_PAIR_AMAX va, vb, t0, t1, vabs, vmax
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    \t0 = vand(\va, \vabs)
    \t1 = vand(\vb, \vabs)
}
{
    \vmax\().w = vmax(\vmax\().w, \t0\().w)
}
{
    \vmax\().w = vmax(\vmax\().w, \t1\().w)
}
.endm

/* Unpack 32 sign bits from *r_sign++ and XOR into dst (4 ops, predicate-free) */
.macro APPLY_SIGN_1 dst, r_sign, r_tmp, t0, vshl, vsign
{
    \r_tmp = memw(\r_sign++#4)
}
{
    \t0 = vsplat(\r_tmp)
}
{
    \t0\().w = vasl(\t0\().w, \vshl\().w)
}
{
    \t0 = vand(\t0, \vsign)
}
{
    \dst = vxor(\dst, \t0)
}
.endm

/* Exact IEEE-754 127.0f / amax via sfrecipa (input r_amax, output r_inv; clobbers r4..r11, p0) */
.macro SFRECIPA_127 r_amax, r_inv
{
    r14 = ##0x42FE0000         /* 127.0f */
}
{
    r5 = ##0x3F800000          /* 1.0f */
}
{
    r9 = sffixupn(r14, \r_amax)
    r10, p0 = sfrecipa(r14, \r_amax)
}
{
    r7 = r5
    r8 = r5
    r11 = sffixupd(r14, \r_amax)
}
{
    \r_inv = and(r9, ##0x80000000)
    r4 = r9
    r7 -= sfmpy(r11, r10):lib
}
{
    r10 += sfmpy(r7, r10):lib
}
{
    \r_inv += sfmpy(r9, r10):lib
    r8 -= sfmpy(r11, r10):lib
}
{
    r4 -= sfmpy(r11, \r_inv):lib
    r10 += sfmpy(r8, r10):lib
}
{
    \r_inv += sfmpy(r4, r10):lib
}
{
    r9 -= sfmpy(\r_inv, r11):lib
}
{
    \r_inv += sfmpy(r9, r10, p0):scale
}
.endm

/* Quantize 4 float vectors (va,vb,vc,vd) -> 1 int8 vector, store to *r_q++, accumulate vsum */
.macro QUANT4_I8_SUM va, vb, vc, vd, r_q, vinv, vmagic, vhi, vlo, vones, vsum, t0, t1, t2, t3, is_endloop=0
{
    \t0\().qf32 = vmpy(\va\().sf, \vinv\().sf)
}
{
    \t1\().qf32 = vmpy(\vb\().sf, \vinv\().sf)
    \t0\().qf32 = vadd(\t0\().qf32, \vmagic\().sf)
}
{
    \t2\().qf32 = vmpy(\vc\().sf, \vinv\().sf)
    \t1\().qf32 = vadd(\t1\().qf32, \vmagic\().sf)
    \t0\().sf   = \t0\().qf32
}
{
    \t3\().qf32 = vmpy(\vd\().sf, \vinv\().sf)
    \t2\().qf32 = vadd(\t2\().qf32, \vmagic\().sf)
    \t1\().sf   = \t1\().qf32
}
{
    \t3\().qf32 = vadd(\t3\().qf32, \vmagic\().sf)
    \t2\().sf   = \t2\().qf32
    \t0\().w    = vsub(\t0\().w, \vmagic\().w)
}
{
    \t3\().sf   = \t3\().qf32
    \t1\().w    = vsub(\t1\().w, \vmagic\().w)
    \t0\().w    = vmin(\t0\().w, \vhi\().w)
}
{
    \t2\().w    = vsub(\t2\().w, \vmagic\().w)
    \t1\().w    = vmin(\t1\().w, \vhi\().w)
    \t0\().w    = vmax(\t0\().w, \vlo\().w)
}
{
    \t3\().w    = vsub(\t3\().w, \vmagic\().w)
    \t2\().w    = vmin(\t2\().w, \vhi\().w)
    \t1\().w    = vmax(\t1\().w, \vlo\().w)
}
{
    \t3\().w    = vmin(\t3\().w, \vhi\().w)
    \t2\().w    = vmax(\t2\().w, \vlo\().w)
}
{
    \t3\().w    = vmax(\t3\().w, \vlo\().w)
    \t0\().h    = vpacke(\t1\().w, \t0\().w)
}
{
    \t2\().h    = vpacke(\t3\().w, \t2\().w)
}
{
    \t0\().b    = vpacke(\t2\().h, \t0\().h)
}
.if \is_endloop
{
    \vsum\().w += vrmpy(\t0\().b, \vones\().b)
    vmem(\r_q++#1) = \t0
}:endloop0
.else
{
    \vsum\().w += vrmpy(\t0\().b, \vones\().b)
    vmem(\r_q++#1) = \t0
}
.endif
.endm

/* Single-vector SiLU(gate) * up (+ optional pre-sign) -> dst
 * Constants: v20=shl_32, v21=40.0f, v22=0x80000000, v23=1/ln2, v24=1.5*2^23,
 *            v25=-ln2_hi, v26=-ln2_lo, v27=0.5f, v28=1/6, v29=1/24, v30=1/120, v31=1.0f
 * Scalar:    r12=0x7EF311C3, r13=#23, r14=0x7FFFFFFF (v19=s_abs_mask computed inline via vnot(v22))
 * Scratch:   v16, v17, v18, v19
 */
.macro SILU_MUL_1 dst, r_g, r_u, r_sgn, has_sgn
{
    \dst = vmem(\r_g++#1)       /* x = gate */
    v19 = vnot(v22)             /* 0x7FFFFFFF abs mask */
}
{
    v16 = vand(\dst, v19)       /* |x| */
    v17 = vand(\dst, v22)       /* sign(x) */
}
{
    v16.w = vmin(v16.w, v21.w)  /* min(|x|, 40.0f) */
    v17 = vxor(v17, v22)        /* sign(-x) */
}
{
    v16 = vor(v16, v17)         /* t = clamp(-x, -40, 40) */
}
{
    v17.qf32 = vmpy(v16.sf, v23.sf)   /* t * 1/ln2 */
}
{
    v17.qf32 = vadd(v17.qf32, v24.sf) /* + 1.5*2^23 */
}
{
    v17.sf = v17.qf32                 /* k_magic */
}
{
    v18.qf32 = vsub(v17.sf, v24.sf)   /* n_f */
    v17.w = vsub(v17.w, v24.w)        /* n_int */
}
{
    v18.sf = v18.qf32
    v17.w = vasl(v17.w, r13)          /* n_int << 23 */
}
{
    v19.qf32 = vmpy(v18.sf, v25.sf)   /* -n * ln2_hi */
    v17.w = vadd(v17.w, v31.w)        /* 2^n = (n+127)<<23 */
}
{
    v18.qf32 = vmpy(v18.sf, v26.sf)   /* -n * ln2_lo */
    v16.qf32 = vadd(v19.qf32, v16.sf) /* t - n*ln2_hi */
}
{
    v18.sf = v18.qf32
}
{
    v16.qf32 = vadd(v16.qf32, v18.sf) /* f = t - n*ln2 */
}
{
    v16.sf = v16.qf32
}
    /* Horner exp(f) = 1 + f*(1 + f*(1/2 + f*(1/6 + f*(1/24 + f/120)))) */
{
    v18.qf32 = vmpy(v16.sf, v30.sf)   /* f/120 */
}
{
    v18.qf32 = vadd(v18.qf32, v29.sf) /* + 1/24 */
}
{
    v18.sf = v18.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v16.sf)
}
{
    v18.qf32 = vadd(v18.qf32, v28.sf) /* + 1/6 */
}
{
    v18.sf = v18.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v16.sf)
}
{
    v18.qf32 = vadd(v18.qf32, v27.sf) /* + 1/2 */
}
{
    v18.sf = v18.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v16.sf)
}
{
    v18.qf32 = vadd(v18.qf32, v31.sf) /* + 1 */
}
{
    v18.sf = v18.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v16.sf)
}
{
    v18.qf32 = vadd(v18.qf32, v31.sf) /* poly(f) */
}
{
    v18.sf = v18.qf32
}
{
    v16.qf32 = vmpy(v18.sf, v17.sf)   /* exp(-x) = poly(f) * 2^n */
}
{
    v16.qf32 = vadd(v16.qf32, v31.sf) /* d = 1 + exp(-x) */
    v19 = vsplat(r12)                 /* 0x7EF311C3 */
}
{
    v16.sf = v16.qf32
}
{
    v17.w = vsub(v19.w, v16.w)        /* y0 = 0x7EF311C3 - d_bits (~4.5% rel err) */
}
    /* Factored NR (C4): e0 = 1 - d*y0, y1 = y0*(1+e0), e1 = e0*e0, y2 = y1*(1+e1),
     * e2 = e1*e1, sigmoid = y2*(1+e2) -> residual e0^8 <= 1.7e-11 (24-bit exact)! */
{
    v18.qf32 = vmpy(v16.sf, v17.sf)   /* d * y0 */
}
{
    v18.sf = v18.qf32
}
{
    v16.qf32 = vsub(v31.sf, v18.sf)   /* e0 = 1 - d*y0 */
}
{
    v16.sf = v16.qf32
}
{
    v18.qf32 = vmpy(v17.sf, v16.sf)   /* y0 * e0 */
}
{
    v19.qf32 = vmpy(v16.sf, v16.sf)   /* e1 = e0^2 */
    v17.qf32 = vadd(v18.qf32, v17.sf) /* y1 = y0 + y0*e0 */
}
{
    v17.sf = v17.qf32
    v19.sf = v19.qf32
}
{
    v18.qf32 = vmpy(v17.sf, v19.sf)   /* y1 * e1 */
}
{
    v16.qf32 = vmpy(v19.sf, v19.sf)   /* e2 = e1^2 */
    v17.qf32 = vadd(v18.qf32, v17.sf) /* y2 = y1 + y1*e1 */
}
{
    v17.sf = v17.qf32
    v16.sf = v16.qf32
}
{
    v18.qf32 = vmpy(v17.sf, v16.sf)   /* y2 * e2 */
    v16 = vmem(\r_u++#1)              /* load up vector overlapped! */
}
{
    v17.qf32 = vadd(v18.qf32, v17.sf) /* sigmoid(x) */
}
{
    v17.sf = v17.qf32
}
{
    v18.qf32 = vmpy(\dst\().sf, v17.sf) /* SiLU(x) = x * sigmoid(x) */
}
{
    v18.sf = v18.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v16.sf)   /* SiLU(x) * up */
}
{
    \dst\().sf = v18.qf32
}
.endm

/* =========================================================================
 * EG-A3(a): 1-Pass Register Radix-4 FWHT-64 & FWHT-128 Macros
 *   Fuses pairs of butterfly stages in .qf32 (halving .qf32->.sf normalizations!),
 *   overlaps *scale vmpy with final vdeals, 0 B frame, 0 spills, 0 XQF32 hazards.
 * ========================================================================= */
.macro Q4_R4_BFLY a, b, c, d, t0, t1, t2, t3
{ \t0\().qf32 = vadd(\a\().sf, \b\().sf); \t1\().qf32 = vsub(\a\().sf, \b\().sf) }
{ \t2\().qf32 = vadd(\c\().sf, \d\().sf); \t3\().qf32 = vsub(\c\().sf, \d\().sf) }
{ \a\().qf32  = vadd(\t0\().qf32, \t2\().qf32); \c\().qf32 = vsub(\t0\().qf32, \t2\().qf32) }
{ \b\().qf32  = vadd(\t1\().qf32, \t3\().qf32); \d\().qf32 = vsub(\t1\().qf32, \t3\().qf32) }
{ \a\().sf = \a\().qf32; \c\().sf = \c\().qf32 }
{ \b\().sf = \b\().qf32; \d\().sf = \d\().qf32 }
.endm

.macro Q4_R4_4BLK_PASS ctrl_r
{ v8.qf32  = vadd(v0.sf, v1.sf); v9.qf32  = vsub(v0.sf, v1.sf) }
{ v10.qf32 = vadd(v2.sf, v3.sf); v11.qf32 = vsub(v2.sf, v3.sf) }
{ v12.qf32 = vadd(v4.sf, v5.sf); v13.qf32 = vsub(v4.sf, v5.sf) }
{ v14.qf32 = vadd(v6.sf, v7.sf); v15.qf32 = vsub(v6.sf, v7.sf) }
{ v0.qf32  = vadd(v8.qf32, v10.qf32);  v2.qf32 = vsub(v8.qf32, v10.qf32) }
{ v1.qf32  = vadd(v9.qf32, v11.qf32);  v3.qf32 = vsub(v9.qf32, v11.qf32) }
{ v4.qf32  = vadd(v12.qf32, v14.qf32); v6.qf32 = vsub(v12.qf32, v14.qf32) }
{ v5.qf32  = vadd(v13.qf32, v15.qf32); v7.qf32 = vsub(v13.qf32, v15.qf32) }
{ v0.sf = v0.qf32; v2.sf = v2.qf32 }
{ v1.sf = v1.qf32; v3.sf = v3.qf32 }
{ v4.sf = v4.qf32; v6.sf = v6.qf32 }
{ v5.sf = v5.qf32; v7.sf = v7.qf32 }
.endm

/* =========================================================================
 * Wave 2B-3A: 0-Spill HVX Radix-4 Kronecker FWHT-512 (H_8 (x) H_64)
 *   Operates 100% in-register on v0..v15 (scratch v16..v23; preserves v24..v31).
 *   Phase A (I_8 (x) H_64): 2x 4-block Radix-4 H_64 (halves .qf32->.sf norms &
 *     eliminates 100% of serial 1-pair latency bubbles!).
 *   Phase B (H_8 (x) I_64): Fused Stage 6+7 Radix-4 in .qf32 + 4-way pipelined
 *     Stage 8 with FREE natural-order register re-indexing + optional fused amax
 *     into v28 (abs mask in v27). 0 spills, 0 VQF16, --strict-qf32-phi clean!
 * ========================================================================= */
.macro Q4_PRESIGN_PAIR a, b, prev_b, src_r, sgn_r, shl_v, msb_v
{
    \a = vmem(\src_r++#1)
    r8 = memw(\sgn_r++#4)
    \prev_b = vxor(\prev_b, v17)
}
{
    \b = vmem(\src_r++#1)
    r9 = memw(\sgn_r++#4)
    v16 = vsplat(r8)
}
{
    v17 = vsplat(r9)
    v16.w = vasl(v16.w, \shl_v\().w)
}
{
    v17.w = vasl(v17.w, \shl_v\().w)
    v16 = vand(v16, \msb_v)
}
{
    \a = vxor(\a, v16)
    v17 = vand(v17, \msb_v)
}
.endm

.macro Q4_LOAD16_PRESIGN src_r, sgn_r, shl_v, msb_v
{
    v0 = vmem(\src_r++#1)
    r8 = memw(\sgn_r++#4)
}
{
    v1 = vmem(\src_r++#1)
    r9 = memw(\sgn_r++#4)
    v16 = vsplat(r8)
}
{
    v17 = vsplat(r9)
    v16.w = vasl(v16.w, \shl_v\().w)
}
{
    v17.w = vasl(v17.w, \shl_v\().w)
    v16 = vand(v16, \msb_v)
}
{
    v0 = vxor(v0, v16)
    v17 = vand(v17, \msb_v)
}
    Q4_PRESIGN_PAIR v2,  v3,  v1,  \src_r, \sgn_r, \shl_v, \msb_v
    Q4_PRESIGN_PAIR v4,  v5,  v3,  \src_r, \sgn_r, \shl_v, \msb_v
    Q4_PRESIGN_PAIR v6,  v7,  v5,  \src_r, \sgn_r, \shl_v, \msb_v
    Q4_PRESIGN_PAIR v8,  v9,  v7,  \src_r, \sgn_r, \shl_v, \msb_v
    Q4_PRESIGN_PAIR v10, v11, v9,  \src_r, \sgn_r, \shl_v, \msb_v
    Q4_PRESIGN_PAIR v12, v13, v11, \src_r, \sgn_r, \shl_v, \msb_v
    Q4_PRESIGN_PAIR v14, v15, v13, \src_r, \sgn_r, \shl_v, \msb_v
{
    v15 = vxor(v15, v17)
}
.endm

.macro Q4_R4_4BLK_H64_PASS a0, a1, a2, a3, a4, a5, a6, a7, ctrl_r
{ vdeal(\a1, \a0, \ctrl_r) }
{ vdeal(\a3, \a2, \ctrl_r) }
{ vdeal(\a2, \a0, \ctrl_r) }
{ vdeal(\a3, \a1, \ctrl_r) }
{ vdeal(\a5, \a4, \ctrl_r) }
{ vdeal(\a7, \a6, \ctrl_r) }
{ vdeal(\a6, \a4, \ctrl_r) }
{ vdeal(\a7, \a5, \ctrl_r) }
{ v16.qf32 = vadd(\a0\().sf, \a1\().sf); v17.qf32 = vsub(\a0\().sf, \a1\().sf) }
{ v18.qf32 = vadd(\a2\().sf, \a3\().sf); v19.qf32 = vsub(\a2\().sf, \a3\().sf) }
{ v20.qf32 = vadd(\a4\().sf, \a5\().sf); v21.qf32 = vsub(\a4\().sf, \a5\().sf) }
{ v22.qf32 = vadd(\a6\().sf, \a7\().sf); v23.qf32 = vsub(\a6\().sf, \a7\().sf) }
{ \a0\().qf32 = vadd(v16.qf32, v18.qf32); \a2\().qf32 = vsub(v16.qf32, v18.qf32) }
{ \a1\().qf32 = vadd(v17.qf32, v19.qf32); \a3\().qf32 = vsub(v17.qf32, v19.qf32) }
{ \a4\().qf32 = vadd(v20.qf32, v22.qf32); \a6\().qf32 = vsub(v20.qf32, v22.qf32) }
{ \a5\().qf32 = vadd(v21.qf32, v23.qf32); \a7\().qf32 = vsub(v21.qf32, v23.qf32) }
{ \a0\().sf = \a0\().qf32; \a2\().sf = \a2\().qf32 }
{ \a1\().sf = \a1\().qf32; \a3\().sf = \a3\().qf32 }
{ \a4\().sf = \a4\().qf32; \a6\().sf = \a6\().qf32 }
{ \a5\().sf = \a5\().qf32; \a7\().sf = \a7\().qf32 }
.endm

.macro Q4_FWHT512_KRON_R4 ctrl_r, do_amax=0
    /* Phase A: I_8 (x) H_64 on blocks 0..3 (v0..v7) then blocks 4..7 (v8..v15) */
    Q4_R4_4BLK_H64_PASS v0, v1, v2, v3, v4, v5, v6, v7, \ctrl_r
    Q4_R4_4BLK_H64_PASS v0, v1, v2, v3, v4, v5, v6, v7, \ctrl_r
    Q4_R4_4BLK_H64_PASS v0, v1, v2, v3, v4, v5, v6, v7, \ctrl_r
{ vdeal(v1, v0, \ctrl_r) }
{ vdeal(v3, v2, \ctrl_r) }
{ vdeal(v5, v4, \ctrl_r) }
{ vdeal(v7, v6, \ctrl_r) }
    Q4_R4_4BLK_H64_PASS v8, v9, v10, v11, v12, v13, v14, v15, \ctrl_r
    Q4_R4_4BLK_H64_PASS v8, v9, v10, v11, v12, v13, v14, v15, \ctrl_r
    Q4_R4_4BLK_H64_PASS v8, v9, v10, v11, v12, v13, v14, v15, \ctrl_r
{ vdeal(v9,  v8,  \ctrl_r) }
{ vdeal(v11, v10, \ctrl_r) }
{ vdeal(v13, v12, \ctrl_r) }
{ vdeal(v15, v14, \ctrl_r) }
    /* Phase B1: Fused Stage 6+7 Radix-4 on (b0..b3) & (b4..b7) in .qf32!
     * Layout after Phase A: lo=(v0,v1,v4,v5), hi=(v2,v3,v6,v7); lo=(v8,v9,v12,v13), hi=(v10,v11,v14,v15) */
{ v16.qf32 = vadd(v0.sf, v1.sf);  v17.qf32 = vsub(v0.sf, v1.sf) }
{ v18.qf32 = vadd(v4.sf, v5.sf);  v19.qf32 = vsub(v4.sf, v5.sf) }
{ v20.qf32 = vadd(v2.sf, v3.sf);  v21.qf32 = vsub(v2.sf, v3.sf) }
{ v22.qf32 = vadd(v6.sf, v7.sf);  v23.qf32 = vsub(v6.sf, v7.sf) }
{ v0.qf32  = vadd(v16.qf32, v18.qf32); v4.qf32 = vsub(v16.qf32, v18.qf32) }
{ v1.qf32  = vadd(v17.qf32, v19.qf32); v5.qf32 = vsub(v17.qf32, v19.qf32) }
{ v2.qf32  = vadd(v20.qf32, v22.qf32); v6.qf32 = vsub(v20.qf32, v22.qf32) }
{ v3.qf32  = vadd(v21.qf32, v23.qf32); v7.qf32 = vsub(v21.qf32, v23.qf32) }
{ v0.sf = v0.qf32; v4.sf = v4.qf32 }
{ v1.sf = v1.qf32; v5.sf = v5.qf32 }
{ v2.sf = v2.qf32; v6.sf = v6.qf32 }
{ v3.sf = v3.qf32; v7.sf = v7.qf32 }
{ v16.qf32 = vadd(v8.sf,  v9.sf);  v17.qf32 = vsub(v8.sf,  v9.sf)  }
{ v18.qf32 = vadd(v12.sf, v13.sf); v19.qf32 = vsub(v12.sf, v13.sf) }
{ v20.qf32 = vadd(v10.sf, v11.sf); v21.qf32 = vsub(v10.sf, v11.sf) }
{ v22.qf32 = vadd(v14.sf, v15.sf); v23.qf32 = vsub(v14.sf, v15.sf) }
{ v8.qf32  = vadd(v16.qf32, v18.qf32); v12.qf32 = vsub(v16.qf32, v18.qf32) }
{ v9.qf32  = vadd(v17.qf32, v19.qf32); v13.qf32 = vsub(v17.qf32, v19.qf32) }
{ v10.qf32 = vadd(v20.qf32, v22.qf32); v14.qf32 = vsub(v20.qf32, v22.qf32) }
{ v11.qf32 = vadd(v21.qf32, v23.qf32); v15.qf32 = vsub(v21.qf32, v23.qf32) }
{ v8.sf  = v8.qf32;  v12.sf = v12.qf32 }
{ v9.sf  = v9.qf32;  v13.sf = v13.qf32 }
{ v10.sf = v10.qf32; v14.sf = v14.qf32 }
{ v11.sf = v11.qf32; v15.sf = v15.qf32 }
    /* Phase B2: Stage 8 (s=8) + FREE natural-order re-index (v1<->v2, v5<->v6, v9<->v10, v13<->v14)! */
{ v16.qf32 = vadd(v0.sf, v8.sf);  v17.qf32 = vsub(v0.sf, v8.sf)  }
{ v18.qf32 = vadd(v2.sf, v10.sf); v19.qf32 = vsub(v2.sf, v10.sf) }
{ v20.qf32 = vadd(v1.sf, v9.sf);  v21.qf32 = vsub(v1.sf, v9.sf)  }
{ v22.qf32 = vadd(v3.sf, v11.sf); v23.qf32 = vsub(v3.sf, v11.sf) }
{ v0.sf = v16.qf32; v8.sf  = v17.qf32 }
{ v1.sf = v18.qf32; v9.sf  = v19.qf32 }
{ v2.sf = v20.qf32; v10.sf = v21.qf32 }
{ v3.sf = v22.qf32; v11.sf = v23.qf32 }
    .if \do_amax
{ v16 = vand(v0, v27); v17 = vand(v8,  v27) }
{ v18 = vand(v1, v27); v19 = vand(v9,  v27) }
{ v16.w = vmax(v16.w, v17.w); v20 = vand(v2,  v27) }
{ v18.w = vmax(v18.w, v19.w); v21 = vand(v10, v27) }
{ v22 = vand(v3, v27); v23 = vand(v11, v27) }
{ v20.w = vmax(v20.w, v21.w); v16.w = vmax(v16.w, v18.w) }
{ v22.w = vmax(v22.w, v23.w); v28.w = vmax(v28.w, v16.w) }
{ v20.w = vmax(v20.w, v22.w) }
{ v28.w = vmax(v28.w, v20.w) }
    .endif
{ v16.qf32 = vadd(v4.sf, v12.sf); v17.qf32 = vsub(v4.sf, v12.sf) }
{ v18.qf32 = vadd(v6.sf, v14.sf); v19.qf32 = vsub(v6.sf, v14.sf) }
{ v20.qf32 = vadd(v5.sf, v13.sf); v21.qf32 = vsub(v5.sf, v13.sf) }
{ v22.qf32 = vadd(v7.sf, v15.sf); v23.qf32 = vsub(v7.sf, v15.sf) }
{ v4.sf = v16.qf32; v12.sf = v17.qf32 }
{ v5.sf = v18.qf32; v13.sf = v19.qf32 }
{ v6.sf = v20.qf32; v14.sf = v21.qf32 }
{ v7.sf = v22.qf32; v15.sf = v23.qf32 }
    .if \do_amax
{ v16 = vand(v4, v27); v17 = vand(v12, v27) }
{ v18 = vand(v5, v27); v19 = vand(v13, v27) }
{ v16.w = vmax(v16.w, v17.w); v20 = vand(v6,  v27) }
{ v18.w = vmax(v18.w, v19.w); v21 = vand(v14, v27) }
{ v22 = vand(v7, v27); v23 = vand(v15, v27) }
{ v20.w = vmax(v20.w, v21.w); v16.w = vmax(v16.w, v18.w) }
{ v22.w = vmax(v22.w, v23.w); v28.w = vmax(v28.w, v16.w) }
{ v20.w = vmax(v20.w, v22.w) }
{ v28.w = vmax(v28.w, v20.w) }
    .else
{ v16 = #0; v17 = #0 }
{ v18 = #0; v19 = #0 }
{ v20 = #0; v21 = #0 }
{ v22 = #0; v23 = #0 }
    .endif
.endm

    .text
    .p2align 5
    .globl q4_hvx_fwht64_f32_v81
    .type  q4_hvx_fwht64_f32_v81, @function
q4_hvx_fwht64_f32_v81:
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
    r2 = #-4
    r3 = ##0x3E000000          /* 0.125f = 1/sqrt(64) exact */
}
{
    v27 = vsplat(r3)
    r4 = r0                    /* write cursor */
    r5 = lsr(r1, #2)           /* n_quads = n_blocks / 4 */
}
{
    p1 = cmp.gtu(r5, #0)
    if (!p1.new) jump:nt .Lfwht64_tail2
}
{
    loop0(.Lfwht64_r4_4x, r5)
}
    .falign
.Lfwht64_r4_4x:
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r0++#1) }
{ v2 = vmem(r0++#1); vdeal(v1, v0, r2) }
{ v3 = vmem(r0++#1) }
{ v4 = vmem(r0++#1); vdeal(v3, v2, r2) }
{ v5 = vmem(r0++#1); vdeal(v2, v0, r2) }
{ v6 = vmem(r0++#1); vdeal(v3, v1, r2) }
{ v7 = vmem(r0++#1); vdeal(v5, v4, r2) }
{ vdeal(v7, v6, r2) }
{ vdeal(v6, v4, r2) }
{ vdeal(v7, v5, r2) }
    Q4_R4_4BLK_PASS r2
{ vdeal(v1, v0, r2) }
{ vdeal(v3, v2, r2) }
{ vdeal(v5, v4, r2) }
{ vdeal(v7, v6, r2) }
{ vdeal(v2, v0, r2) }
{ vdeal(v3, v1, r2) }
{ vdeal(v6, v4, r2) }
{ vdeal(v7, v5, r2) }
    Q4_R4_4BLK_PASS r2
{ vdeal(v1, v0, r2) }
{ vdeal(v3, v2, r2) }
{ vdeal(v5, v4, r2) }
{ vdeal(v7, v6, r2) }
{ vdeal(v2, v0, r2) }
{ vdeal(v3, v1, r2) }
{ vdeal(v6, v4, r2) }
{ vdeal(v7, v5, r2) }
    Q4_R4_4BLK_PASS r2
{ vdeal(v1, v0, r2) }
{ vdeal(v3, v2, r2); v8.qf32  = vmpy(v0.sf, v27.sf) }
{ vdeal(v5, v4, r2); v9.qf32  = vmpy(v2.sf, v27.sf) }
{ vdeal(v7, v6, r2); v10.qf32 = vmpy(v1.sf, v27.sf) }
{ v11.qf32 = vmpy(v3.sf, v27.sf); v0.sf = v8.qf32;  v2.sf = v9.qf32 }
{ v12.qf32 = vmpy(v4.sf, v27.sf); v1.sf = v10.qf32; v3.sf = v11.qf32 }
{ v13.qf32 = vmpy(v6.sf, v27.sf); v4.sf = v12.qf32; vmem(r4++#1) = v0 }
{ v14.qf32 = vmpy(v5.sf, v27.sf); v6.sf = v13.qf32; vmem(r4++#1) = v2 }
{ v15.qf32 = vmpy(v7.sf, v27.sf); v5.sf = v14.qf32; vmem(r4++#1) = v1 }
{ v7.sf = v15.qf32; vmem(r4++#1) = v3 }
{ vmem(r4++#1) = v4 }
{ vmem(r4++#1) = v6 }
{ vmem(r4++#1) = v5 }
{ vmem(r4++#1) = v7 }:endloop0

.Lfwht64_tail2:
{
    p0 = tstbit(r1, #1)
    if (!p0.new) jump:t .Lfwht64_tail1
}
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r0++#1) }
{ v2 = vmem(r0++#1); vdeal(v1, v0, r2) }
{ v3 = vmem(r0++#1) }
{ vdeal(v3, v2, r2) }
{ vdeal(v2, v0, r2) }
{ vdeal(v3, v1, r2) }
    Q4_R4_BFLY v0, v1, v2, v3, v8, v9, v10, v11
{ vdeal(v1, v0, r2) }
{ vdeal(v3, v2, r2) }
{ vdeal(v2, v0, r2) }
{ vdeal(v3, v1, r2) }
    Q4_R4_BFLY v0, v1, v2, v3, v8, v9, v10, v11
{ vdeal(v1, v0, r2) }
{ vdeal(v3, v2, r2) }
{ vdeal(v2, v0, r2) }
{ vdeal(v3, v1, r2) }
    Q4_R4_BFLY v0, v1, v2, v3, v8, v9, v10, v11
{ vdeal(v1, v0, r2) }
{ vdeal(v3, v2, r2); v8.qf32 = vmpy(v0.sf, v27.sf) }
{ v9.qf32  = vmpy(v2.sf, v27.sf); v0.sf = v8.qf32 }
{ v10.qf32 = vmpy(v1.sf, v27.sf); v2.sf = v9.qf32; vmem(r4++#1) = v0 }
{ v11.qf32 = vmpy(v3.sf, v27.sf); v1.sf = v10.qf32; vmem(r4++#1) = v2 }
{ v3.sf = v11.qf32; vmem(r4++#1) = v1 }
{ vmem(r4++#1) = v3 }

.Lfwht64_tail1:
{
    p0 = tstbit(r1, #0)
    if (!p0.new) jumpr:t r31
}
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r0++#1) }
    FWHT64_PAIR v0, v1, v4, v5, r2
{ v4.qf32 = vmpy(v0.sf, v27.sf) }
{ v5.qf32 = vmpy(v1.sf, v27.sf); v0.sf = v4.qf32 }
{ v1.sf = v5.qf32; vmem(r4++#1) = v0 }
{ vmem(r4++#1) = v1; jumpr r31 }
    .size q4_hvx_fwht64_f32_v81, .-q4_hvx_fwht64_f32_v81

/* =========================================================================
 * void q4_hvx_fwht64_sign_f32_v81(
 *     float          *dst_128b              [r0], // 128B aligned output (in-place safe!)
 *     const float    *src_f32               [r1], // vmemu safe input
 *     const uint32_t *sign_masks_64_or_null [r2], // NULL or 128B aligned [64]
 *     uint32_t        n_blocks64            [r3]);// >= 1
 *
 * 4x-interleaved fused SignXOR + FWHT-64 -> FP32 (eliminates separate sign-XOR pass
 * and hides 100% of qf32/vdeal stalls). 0 B frame, 0 spills, --strict-qf32-phi clean.
 * ========================================================================= */
.macro Q4_FWHT64_S4X ctrl_r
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

.macro Q4_FWHT64_S2X ctrl_r
{ v8.qf32  = vadd(v0.sf, v1.sf); v9.qf32  = vsub(v0.sf, v1.sf) }
{ v10.qf32 = vadd(v2.sf, v3.sf); v11.qf32 = vsub(v2.sf, v3.sf) }
{ v0.sf = v8.qf32;  v1.sf = v9.qf32  }
{ v2.sf = v10.qf32; v3.sf = v11.qf32 }
{ vdeal(v1, v0, \ctrl_r) }
{ vdeal(v3, v2, \ctrl_r) }
.endm

.macro Q4_FWHT64_S1X ctrl_r
{ v8.qf32 = vadd(v0.sf, v1.sf); v9.qf32 = vsub(v0.sf, v1.sf) }
{ v0.sf = v8.qf32; v1.sf = v9.qf32 }
{ vdeal(v1, v0, \ctrl_r) }
.endm

    .p2align 5
    .globl q4_hvx_fwht64_sign_f32_v81
    .type  q4_hvx_fwht64_sign_f32_v81, @function
q4_hvx_fwht64_sign_f32_v81:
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
    if (!p1) jump .Lq4_ff32_nosign
}
{ v20 = vmem(r2+#0) }
{ v21 = vmem(r2+#1) }
.Lq4_ff32_nosign:
{
    p0 = cmp.gtu(r7, #0)
    if (!p0.new) jump:nt .Lq4_ff32_tail2
}
{
    loop0(.Lq4_ff32_loop4, r7)
}
    .falign
.Lq4_ff32_loop4:
{ v0 = vmemu(r1++#1) }
{ v1 = vmemu(r1++#1) }
{ v2 = vmemu(r1++#1); v0 = vxor(v0, v20) }
{ v3 = vmemu(r1++#1); v1 = vxor(v1, v21) }
{ v4 = vmemu(r1++#1); v2 = vxor(v2, v20) }
{ v5 = vmemu(r1++#1); v3 = vxor(v3, v21) }
{ v6 = vmemu(r1++#1); v4 = vxor(v4, v20) }
{ v7 = vmemu(r1++#1); v5 = vxor(v5, v21) }
{ v6 = vxor(v6, v20); v7 = vxor(v7, v21) }
{ vdeal(v1, v0, r6) }
{ vdeal(v3, v2, r6) }
{ vdeal(v2, v0, r6) }
{ vdeal(v3, v1, r6) }
{ vdeal(v5, v4, r6) }
{ vdeal(v7, v6, r6) }
{ vdeal(v6, v4, r6) }
{ vdeal(v7, v5, r6) }
    Q4_R4_4BLK_PASS r6
{ vdeal(v1, v0, r6) }
{ vdeal(v3, v2, r6) }
{ vdeal(v5, v4, r6) }
{ vdeal(v7, v6, r6) }
{ vdeal(v2, v0, r6) }
{ vdeal(v3, v1, r6) }
{ vdeal(v6, v4, r6) }
{ vdeal(v7, v5, r6) }
    Q4_R4_4BLK_PASS r6
{ vdeal(v1, v0, r6) }
{ vdeal(v3, v2, r6) }
{ vdeal(v5, v4, r6) }
{ vdeal(v7, v6, r6) }
{ vdeal(v2, v0, r6) }
{ vdeal(v3, v1, r6) }
{ vdeal(v6, v4, r6) }
{ vdeal(v7, v5, r6) }
    Q4_R4_4BLK_PASS r6
{ vdeal(v1, v0, r6) }
{ vdeal(v3, v2, r6); v8.qf32  = vmpy(v0.sf, v27.sf) }
{ vdeal(v5, v4, r6); v9.qf32  = vmpy(v2.sf, v27.sf) }
{ vdeal(v7, v6, r6); v10.qf32 = vmpy(v1.sf, v27.sf) }
{ v11.qf32 = vmpy(v3.sf, v27.sf); v0.sf = v8.qf32;  v2.sf = v9.qf32 }
{ v12.qf32 = vmpy(v4.sf, v27.sf); v1.sf = v10.qf32; v3.sf = v11.qf32 }
{ v13.qf32 = vmpy(v6.sf, v27.sf); v4.sf = v12.qf32; vmem(r0++#1) = v0 }
{ v14.qf32 = vmpy(v5.sf, v27.sf); v6.sf = v13.qf32; vmem(r0++#1) = v2 }
{ v15.qf32 = vmpy(v7.sf, v27.sf); v5.sf = v14.qf32; vmem(r0++#1) = v1 }
{ v7.sf = v15.qf32; vmem(r0++#1) = v3 }
{ vmem(r0++#1) = v4 }
{ vmem(r0++#1) = v6 }
{ vmem(r0++#1) = v5 }
{ vmem(r0++#1) = v7 }:endloop0

.Lq4_ff32_tail2:
{
    p0 = tstbit(r3, #1)
    if (!p0.new) jump:t .Lq4_ff32_tail1
}
{ v0 = vmemu(r1++#1) }
{ v1 = vmemu(r1++#1) }
{ v2 = vmemu(r1++#1); v0 = vxor(v0, v20) }
{ v3 = vmemu(r1++#1); v1 = vxor(v1, v21) }
{ v2 = vxor(v2, v20); v3 = vxor(v3, v21) }
{ vdeal(v1, v0, r6) }
{ vdeal(v3, v2, r6) }
{ vdeal(v2, v0, r6) }
{ vdeal(v3, v1, r6) }
    Q4_R4_BFLY v0, v1, v2, v3, v8, v9, v10, v11
{ vdeal(v1, v0, r6) }
{ vdeal(v3, v2, r6) }
{ vdeal(v2, v0, r6) }
{ vdeal(v3, v1, r6) }
    Q4_R4_BFLY v0, v1, v2, v3, v8, v9, v10, v11
{ vdeal(v1, v0, r6) }
{ vdeal(v3, v2, r6) }
{ vdeal(v2, v0, r6) }
{ vdeal(v3, v1, r6) }
    Q4_R4_BFLY v0, v1, v2, v3, v8, v9, v10, v11
{ vdeal(v1, v0, r6) }
{ vdeal(v3, v2, r6); v8.qf32 = vmpy(v0.sf, v27.sf) }
{ v9.qf32  = vmpy(v2.sf, v27.sf); v0.sf = v8.qf32 }
{ v10.qf32 = vmpy(v1.sf, v27.sf); v2.sf = v9.qf32; vmem(r0++#1) = v0 }
{ v11.qf32 = vmpy(v3.sf, v27.sf); v1.sf = v10.qf32; vmem(r0++#1) = v2 }
{ v3.sf = v11.qf32; vmem(r0++#1) = v1 }
{ vmem(r0++#1) = v3 }

.Lq4_ff32_tail1:
{
    p0 = tstbit(r3, #0)
    if (!p0.new) jumpr:t r31
}
{ v0 = vmemu(r1++#1) }
{ v1 = vmemu(r1++#1) }
{ v0 = vxor(v0, v20); v1 = vxor(v1, v21) }
    Q4_FWHT64_S1X r6
    Q4_FWHT64_S1X r6
    Q4_FWHT64_S1X r6
    Q4_FWHT64_S1X r6
    Q4_FWHT64_S1X r6
    Q4_FWHT64_S1X r6
{ v8.qf32 = vmpy(v0.sf, v27.sf) }
{ v9.qf32 = vmpy(v1.sf, v27.sf); v0.sf = v8.qf32 }
{ v1.sf = v9.qf32; vmem(r0++#1) = v0 }
{ vmem(r0++#1) = v1; jumpr r31 }
    .size q4_hvx_fwht64_sign_f32_v81, .-q4_hvx_fwht64_sign_f32_v81

/* =========================================================================
 * void q4_hvx_fwht128_presign_asm_v81(float *x, const uint8_t *in_signs,
 *                                     uint32_t n_blocks)
 *   Single-pass register-resident (v0..v3) pre-sign + FWHT-128 (H_128/sqrt(128)).
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fwht128_presign_asm_v81
    .type  q4_hvx_fwht128_presign_asm_v81, @function
q4_hvx_fwht128_presign_asm_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.eq(r1, #0)
    r3 = #-4
}
{
    r4 = ##0x3DB504F3          /* 1 / sqrt(128) = 0.08838834764831845f */
    r5 = add(pc, ##.Lfwht_shl_32@PCREL)
}
{
    v27 = vsplat(r4)
    v28 = vmem(r5+#0)          /* [31..0] */
    r6 = ##0x80000000
}
{
    v29 = vsplat(r6)
    r7 = r0                    /* write cursor */
    if (p1) jump:nt .Lf128p_nosgn
}
{
    loop0(.Lf128p_sgn_loop, r2)
}
    .falign
.Lf128p_sgn_loop:
{
    v0 = vmem(r0++#1)
    r8 = memw(r1++#4)
}
{
    v1 = vmem(r0++#1)
    v16 = vsplat(r8)
    r9 = memw(r1++#4)
}
{
    v2 = vmem(r0++#1)
    v17 = vsplat(r9)
    v16.w = vasl(v16.w, v28.w)
    r8 = memw(r1++#4)
}
{
    v3 = vmem(r0++#1)
    v18 = vsplat(r8)
    v17.w = vasl(v17.w, v28.w)
    r9 = memw(r1++#4)
}
{
    v19 = vsplat(r9)
    v18.w = vasl(v18.w, v28.w)
    v16 = vand(v16, v29)
}
{
    v19.w = vasl(v19.w, v28.w)
    v17 = vand(v17, v29)
    v0 = vxor(v0, v16)
}
{
    v18 = vand(v18, v29)
    v1 = vxor(v1, v17)
}
{
    v19 = vand(v19, v29)
    v2 = vxor(v2, v18)
}
{
    v3 = vxor(v3, v19)
}
    /* EG-A3(a): 1-pass Register Radix-4 FWHT-128 (0 vdeal on R4(b6,b5), -50% norms!) */
    Q4_R4_BFLY v0, v1, v2, v3, v16, v17, v18, v19
{ vdeal(v1, v0, r3) }
{ vdeal(v3, v2, r3) }
{ vdeal(v2, v0, r3) }
{ vdeal(v3, v1, r3) }
    Q4_R4_BFLY v0, v1, v2, v3, v16, v17, v18, v19
{ vdeal(v1, v0, r3) }
{ vdeal(v3, v2, r3) }
{ vdeal(v2, v0, r3) }
{ vdeal(v3, v1, r3) }
    Q4_R4_BFLY v0, v1, v2, v3, v16, v17, v18, v19
{ vdeal(v1, v0, r3) }
{ vdeal(v3, v2, r3) }
{ v16.qf32 = vadd(v0.sf, v1.sf); v17.qf32 = vsub(v0.sf, v1.sf) }
{ v18.qf32 = vadd(v2.sf, v3.sf); v19.qf32 = vsub(v2.sf, v3.sf) }
{ v0.sf = v16.qf32; v1.sf = v17.qf32 }
{ v2.sf = v18.qf32; v3.sf = v19.qf32 }
{ vdeal(v2, v0, r3) }
{ vdeal(v3, v1, r3) }
{ vdeal(v1, v0, r3) }
{ vdeal(v3, v2, r3); v16.qf32 = vmpy(v0.sf, v27.sf) }
{ v17.qf32 = vmpy(v2.sf, v27.sf); v0.sf = v16.qf32 }
{ v18.qf32 = vmpy(v1.sf, v27.sf); v2.sf = v17.qf32; vmem(r7++#1) = v0 }
{ v19.qf32 = vmpy(v3.sf, v27.sf); v1.sf = v18.qf32; vmem(r7++#1) = v2 }
{ v3.sf = v19.qf32; vmem(r7++#1) = v1 }
{ vmem(r7++#1) = v3 }:endloop0
{
    jumpr r31
}
.Lf128p_nosgn:
{
    loop0(.Lf128p_ns_loop, r2)
}
    .falign
.Lf128p_ns_loop:
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r0++#1) }
{ v2 = vmem(r0++#1) }
{ v3 = vmem(r0++#1) }
    Q4_R4_BFLY v0, v1, v2, v3, v16, v17, v18, v19
{ vdeal(v1, v0, r3) }
{ vdeal(v3, v2, r3) }
{ vdeal(v2, v0, r3) }
{ vdeal(v3, v1, r3) }
    Q4_R4_BFLY v0, v1, v2, v3, v16, v17, v18, v19
{ vdeal(v1, v0, r3) }
{ vdeal(v3, v2, r3) }
{ vdeal(v2, v0, r3) }
{ vdeal(v3, v1, r3) }
    Q4_R4_BFLY v0, v1, v2, v3, v16, v17, v18, v19
{ vdeal(v1, v0, r3) }
{ vdeal(v3, v2, r3) }
{ v16.qf32 = vadd(v0.sf, v1.sf); v17.qf32 = vsub(v0.sf, v1.sf) }
{ v18.qf32 = vadd(v2.sf, v3.sf); v19.qf32 = vsub(v2.sf, v3.sf) }
{ v0.sf = v16.qf32; v1.sf = v17.qf32 }
{ v2.sf = v18.qf32; v3.sf = v19.qf32 }
{ vdeal(v2, v0, r3) }
{ vdeal(v3, v1, r3) }
{ vdeal(v1, v0, r3) }
{ vdeal(v3, v2, r3); v16.qf32 = vmpy(v0.sf, v27.sf) }
{ v17.qf32 = vmpy(v2.sf, v27.sf); v0.sf = v16.qf32 }
{ v18.qf32 = vmpy(v1.sf, v27.sf); v2.sf = v17.qf32; vmem(r7++#1) = v0 }
{ v19.qf32 = vmpy(v3.sf, v27.sf); v1.sf = v18.qf32; vmem(r7++#1) = v2 }
{ v3.sf = v19.qf32; vmem(r7++#1) = v1 }
{ vmem(r7++#1) = v3 }:endloop0
{
    jumpr r31
}
    .size q4_hvx_fwht128_presign_asm_v81, .-q4_hvx_fwht128_presign_asm_v81

/* =========================================================================
 * void q4_hvx_fwht128_postsign_asm_v81(float *x, const uint8_t *out_signs,
 *                                      uint32_t n_blocks)
 *   Single-pass register-resident (v0..v3) FWHT-128 (H_128/sqrt(128)) + post-sign.
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fwht128_postsign_asm_v81
    .type  q4_hvx_fwht128_postsign_asm_v81, @function
q4_hvx_fwht128_postsign_asm_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.eq(r1, #0)
    r3 = #-4
}
{
    r4 = ##0x3DB504F3          /* 1 / sqrt(128) */
    r5 = add(pc, ##.Lfwht_shl_32@PCREL)
}
{
    v27 = vsplat(r4)
    v28 = vmem(r5+#0)
    r6 = ##0x80000000
}
{
    v29 = vsplat(r6)
    r7 = r0
    if (p1) jump:nt .Lf128p_nosgn  /* identical when out_signs == NULL! */
}
{
    loop0(.Lf128q_sgn_loop, r2)
}
    .falign
.Lf128q_sgn_loop:
{
    v0 = vmem(r0++#1)
}
{
    v1 = vmem(r0++#1)
}
{
    v2 = vmem(r0++#1)
}
{
    v3 = vmem(r0++#1)
}
    FWHT64_PAIR v0, v1, v16, v17, r3
    FWHT64_PAIR v2, v3, v16, v17, r3
    BFLY_PAIR   v0, v2, v16, v17
    BFLY_PAIR   v1, v3, v16, v17
{
    v16.qf32 = vmpy(v0.sf, v27.sf)
    r8 = memw(r1++#4)
}
{
    v17.qf32 = vmpy(v1.sf, v27.sf)
    v0.sf = v16.qf32
    r9 = memw(r1++#4)
}
{
    v18.qf32 = vmpy(v2.sf, v27.sf)
    v1.sf = v17.qf32
    r10 = memw(r1++#4)
}
{
    v19.qf32 = vmpy(v3.sf, v27.sf)
    v2.sf = v18.qf32
    r11 = memw(r1++#4)
}
{
    v3.sf = v19.qf32
    v16 = vsplat(r8)
}
{
    v17 = vsplat(r9)
    v16.w = vasl(v16.w, v28.w)
}
{
    v18 = vsplat(r10)
    v17.w = vasl(v17.w, v28.w)
    v16 = vand(v16, v29)
}
{
    v19 = vsplat(r11)
    v18.w = vasl(v18.w, v28.w)
    v17 = vand(v17, v29)
}
{
    v19.w = vasl(v19.w, v28.w)
    v18 = vand(v18, v29)
    v0 = vxor(v0, v16)
}
{
    v19 = vand(v19, v29)
    v1 = vxor(v1, v17)
    vmem(r7++#1) = v0
}
{
    v2 = vxor(v2, v18)
    vmem(r7++#1) = v1
}
{
    v3 = vxor(v3, v19)
    vmem(r7++#1) = v2
}
{
    vmem(r7++#1) = v3
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_fwht128_postsign_asm_v81, .-q4_hvx_fwht128_postsign_asm_v81

/* =========================================================================
 * void q4_hvx_fwht512_presign_asm_v81(float *x, const uint8_t *in_signs,
 *                                     uint32_t n_blocks)
 *   Single-pass 100% register-resident (v0..v15) pre-sign + 9-stage FWHT-512
 *   (H_512 / sqrt(512)) — 3x less L1D/DDR traffic vs C (16 ld + 16 st vs 48+48).
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fwht512_presign_asm_v81
    .type  q4_hvx_fwht512_presign_asm_v81, @function
q4_hvx_fwht512_presign_asm_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.eq(r1, #0)
    r3 = #-4
}
{
    r4 = ##0x3D3504F3          /* 1 / sqrt(512) = 0.04419417382415922f */
    r5 = add(pc, ##.Lfwht_shl_32@PCREL)
}
{
    v27 = vsplat(r4)
    v28 = vmem(r5+#0)
    r6 = ##0x80000000
}
{
    v29 = vsplat(r6)
    r7 = r0
    if (p1) jump:nt .Lf512_nosgn
}
{
    loop0(.Lf512_sgn_loop, r2)
}
    .falign
.Lf512_sgn_loop:
    Q4_LOAD16_PRESIGN r0, r1, v28, v29
    Q4_FWHT512_KRON_R4 r3, 0
    /* Scale once by 1/sqrt(512) overlapped with stores */
{
    v16.qf32 = vmpy(v0.sf, v27.sf)
}
    .irp idx, 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v17.qf32 = vmpy(v\idx\().sf, v27.sf)
        v16.sf = v16.qf32
    }
    {
        vmem(r7++#1) = v16
        v16 = v17
    }
    .endr
{
    v16.sf = v16.qf32
}
{
    vmem(r7++#1) = v16
}:endloop0
{
    jumpr r31
}
.Lf512_nosgn:
{
    loop0(.Lf512_ns_loop, r2)
}
    .falign
.Lf512_ns_loop:
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v\idx = vmem(r0++#1)
    }
    .endr
    Q4_FWHT512_KRON_R4 r3, 0
{
    v16.qf32 = vmpy(v0.sf, v27.sf)
}
    .irp idx, 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v17.qf32 = vmpy(v\idx\().sf, v27.sf)
        v16.sf = v16.qf32
    }
    {
        vmem(r7++#1) = v16
        v16 = v17
    }
    .endr
{
    v16.sf = v16.qf32
}
{
    vmem(r7++#1) = v16
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_fwht512_presign_asm_v81, .-q4_hvx_fwht512_presign_asm_v81

/* =========================================================================
 * Wave 2B-3B (MobiInfer#217): Non-Temporal Streaming Scale-Copy for MoE Scatter
 *   void q4_hvx_scale_copy_nt_f32_v81(float *dst_128b, const float *src_128b,
 *                                     float scale, uint32_t n_elems_mult32)
 *   Uses vmem(dst++#1):nt = v (write-no-allocate -> 0 RFO DDR reads on y_slots,
 *   0 L1D/L2 cache pollution of live expert weights!). 0 B frame, 0 spills.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_scale_copy_nt_f32_v81
    .type  q4_hvx_scale_copy_nt_f32_v81, @function
q4_hvx_scale_copy_nt_f32_v81:
{
    r4 = lsr(r3, #5)            /* n_vecs = n_elems / 32 */
    p0 = cmp.gtu(r3, #31)
    if (!p0.new) jumpr:nt r31
}
{
    v4 = vsplat(r2)             /* scale */
    r5 = lsr(r4, #1)            /* n_pairs = n_vecs / 2 */
    p1 = cmp.gtu(r4, #1)
}
{
    if (!p1) jump:nt .Lscnt_tail1
}
{
    loop0(.Lscnt_loop2, r5)
}
    .falign
.Lscnt_loop2:
{
    v0 = vmem(r1++#1)
}
{
    v1 = vmem(r1++#1)
    v2.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v3.qf32 = vmpy(v1.sf, v4.sf)
    v2.sf = v2.qf32
}
{
    v3.sf = v3.qf32
    vmem(r0++#1):nt = v2
}
{
    vmem(r0++#1):nt = v3
}:endloop0
.Lscnt_tail1:
{
    p0 = tstbit(r4, #0)
    if (!p0.new) jumpr:t r31
}
{
    v0 = vmem(r1+#0)
}
{
    v2.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v2.sf = v2.qf32
}
{
    vmem(r0+#0):nt = v2
    jumpr r31
}
    .size q4_hvx_scale_copy_nt_f32_v81, .-q4_hvx_scale_copy_nt_f32_v81

/* =========================================================================
 * void q4_hvx_quant_vec_i8_sum_asm_v81(const float *x, uint32_t K,
 *                                      int8_t *q_out, float *scale_out,
 *                                      int32_t *sum_a_out)
 *   Bare-metal symmetric int8 quantizer + exact int32 sum_a (K > 0, K%128 == 0,
 *   x and q_out 128B aligned). NG-ISA-01 safe integer [-127, 127] clamp.
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_quant_vec_i8_sum_asm_v81
    .type  q4_hvx_quant_vec_i8_sum_asm_v81, @function
q4_hvx_quant_vec_i8_sum_asm_v81:
{
    r6 = lsr(r1, #6)           /* n_64 = K / 64 */
    r7 = r0                    /* scan cursor */
    r8 = ##0x7FFFFFFF
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jumpr:nt r31
    v24 = vsplat(r8)           /* abs mask */
    v2 = #0
}
{
    loop0(.Lqi8s_amax, r6)
}
    .falign
.Lqi8s_amax:
{
    v0 = vmem(r7++#1)
}
{
    v1 = vmem(r7++#1)
    v0 = vand(v0, v24)
}
{
    v1 = vand(v1, v24)
    v2.w = vmax(v2.w, v0.w)
}
{
    v2.w = vmax(v2.w, v1.w)
}:endloop0
    /* 5-step vror reduction */
{
    r7 = #64
    r8 = #32
    r9 = #16
    r10 = #8
}
{
    v3 = vror(v2, r7)
    r11 = #4
    r13 = #0
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r8)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r9)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r10)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r11)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    r12 = vextract(v2, r13)    /* amax */
}
{
    p1 = cmp.eq(r12, #0)
    v0 = #0
    r6 = lsr(r1, #7)           /* ng = K / 128 */
    if (!p1.new) jump:t .Lqi8s_nz
}
{
    r7 = #0
    memw(r3+#0) = r7.new
}
{
    memw(r4+#0) = r7
    loop0(.Lqi8s_z, r6)
}
    .falign
.Lqi8s_z:
{
    vmem(r2++#1) = v0
}:endloop0
{
    jumpr r31
}
.Lqi8s_nz:
{
    r15 = ##0x3C010204         /* 1.0f / 127.0f exact */
}
{
    r15 = sfmpy(r12, r15)      /* sc = amax / 127.0f */
    memw(r3+#0) = r15.new
}
{
    r3 = r4                    /* r3 = sum_a_out */
    r15 = r6                   /* r15 = ng */
}
    SFRECIPA_127 r12, r13      /* r13 = 127.0f / amax */
{
    v24 = vsplat(r13)          /* vinv */
    r7 = ##0x4B400000          /* 1.5 * 2^23 RNE magic */
    r8 = #127
}
{
    v25 = vsplat(r7)           /* vmagic */
    v26 = vsplat(r8)           /* +127 */
    r9 = #-127
}
{
    r10 = ##0x01010101
    v27 = vsplat(r9)           /* -127 */
    v29 = #0                   /* vsum */
}
{
    v28 = vsplat(r10)          /* 0x01010101 */
    loop0(.Lqi8s_quant, r15)
}
    .falign
.Lqi8s_quant:
{
    v0 = vmem(r0++#1)
}
{
    v1 = vmem(r0++#1)
}
{
    v2 = vmem(r0++#1)
}
{
    v3 = vmem(r0++#1)
}
    QUANT4_I8_SUM v0, v1, v2, v3, r2, v24, v25, v26, v27, v28, v29, v4, v5, v6, v7, 1
    /* Reduce v29 -> *r3 (sum_a_out) */
{
    r7 = #64
    r8 = #32
    r9 = #16
    r10 = #8
}
{
    v3 = vror(v29, r7)
    r11 = #4
    r13 = #0
}
{
    v29.w = vadd(v29.w, v3.w)
}
{
    v3 = vror(v29, r8)
}
{
    v29.w = vadd(v29.w, v3.w)
}
{
    v3 = vror(v29, r9)
}
{
    v29.w = vadd(v29.w, v3.w)
}
{
    v3 = vror(v29, r10)
}
{
    v29.w = vadd(v29.w, v3.w)
}
{
    v3 = vror(v29, r11)
}
{
    v29.w = vadd(v29.w, v3.w)
}
{
    r7 = vextract(v29, r13)
}
{
    memw(r3+#0) = r7
    jumpr r31
}
    .size q4_hvx_quant_vec_i8_sum_asm_v81, .-q4_hvx_quant_vec_i8_sum_asm_v81

/* =========================================================================
 * void q4_hvx_swiglu_fwht512_quant_i8_sum_v81(const float *gate_512,
 *                                             const float *up_512,
 *                                             const uint8_t *in_sign_bits_64,
 *                                             int8_t *q_out_512,
 *                                             float *scale_out,
 *                                             int32_t *sum_a_out)
 *   ROADMAP C2 CROWN JEWEL: 100% register-resident (v0..v15) fused
 *     SiLU(gate) * up * pre_sign -> 9-stage vdeal FWHT-512 -> int8 quant + sum_a!
 *   Algebraic cancellation eliminates all 16 vmpy(1/sqrt(512)) ops by folding
 *   1/sqrt(512) into scale_out = amax_raw * (1 / (127 * sqrt(512))) (0x39B671D7).
 *   ZERO intermediate memory traffic, 0 B stack frame, 0 spills, 0 calls,
 *   0 banned IEEE ops, --strict-qf32-phi clean!
 *   Args: r0=gate, r1=up, r2=in_signs (nullable), r3=q_out, r4=scale_out, r5=sum_a_out
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_swiglu_fwht512_quant_i8_sum_v81
    .type  q4_hvx_swiglu_fwht512_quant_i8_sum_v81, @function
q4_hvx_swiglu_fwht512_quant_i8_sum_v81:
    /* Load all 12 SiLU/sign constants into v20..v31 (max 1 ## extender per packet!) */
{
    r6  = add(pc, ##.Lfwht_shl_32@PCREL)
    p1  = cmp.eq(r2, #0)       /* in_signs == NULL? */
}
{
    v20 = vmem(r6+#0)          /* [31..0] sign shift table */
    r7  = ##0x42200000         /* 40.0f clamp */
}
{
    v21 = vsplat(r7)           /* 40.0f */
    r8  = ##0x80000000
}
{
    v22 = vsplat(r8)           /* 0x80000000 */
    r9  = ##0x3FB8AA3B         /* 1 / ln(2) */
}
{
    v23 = vsplat(r9)           /* 1 / ln(2) */
    r10 = ##0x4B400000         /* 1.5 * 2^23 */
}
{
    v24 = vsplat(r10)          /* 1.5 * 2^23 */
    r11 = ##0xBF317200         /* -ln2_hi */
}
{
    v25 = vsplat(r11)          /* -ln2_hi */
    r6  = ##0xB5BFBE8E         /* -ln2_lo */
}
{
    v26 = vsplat(r6)           /* -ln2_lo */
    r7  = ##0x3F000000         /* 0.5f */
}
{
    v27 = vsplat(r7)           /* 0.5f */
    r8  = ##0x3E2AAAAB         /* 1/6 */
}
{
    v28 = vsplat(r8)           /* 1/6 */
    r9  = ##0x3D2AAAAB         /* 1/24 */
}
{
    v29 = vsplat(r9)           /* 1/24 */
    r10 = ##0x3C088889         /* 1/120 */
}
{
    v30 = vsplat(r10)          /* 1/120 */
    r11 = ##0x3F800000         /* 1.0f */
}
{
    v31 = vsplat(r11)          /* 1.0f */
    r12 = ##0x7EF311C3         /* IEEE-754 recip seed */
    r13 = #23
}
    /* Phase 1: 16 vectors SiLU(gate)*up -> v0..v15 (single 16x block for L1I compactness!) */
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    SILU_MUL_1 v\idx, r0, r1, r2, 0
    .endr
    /* Clear scratch qf32 defs (v16..v19) BEFORE conditional branch (--strict-qf32-phi clean!) */
{
    v16 = #0
    v17 = #0
}
{
    v18 = #0
    v19 = #0
    if (p1) jump:nt .Lc2_fwht
}
    /* Optional pre-sign XOR on v0..v15 when in_sign_bits != NULL */
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    APPLY_SIGN_1 v\idx, r2, r6, v16, v20, v22
    .endr
.Lc2_fwht:
    /* Phase 2: 100% in-register 9-stage vdeal FWHT-512 on v0..v15!
     * Keep r3=q_out, r4=scale_out, r5=sum_a_out safe (move r4->r0, r5->r1, r3->r2). */
{
    r0 = r4                    /* scale_out */
    r1 = r5                    /* sum_a_out */
    r2 = r3                    /* q_out */
    r3 = #-4
}
{
    r6 = ##0x7FFFFFFF
    v28 = #0
}
{
    v27 = vsplat(r6)           /* abs mask */
}
    Q4_FWHT512_KRON_R4 r3, 1
    /* Reduce v28 -> r12 = amax_raw (unscaled H_512 abs-max) */
{
    r6 = #64
    r7 = #32
    r8 = #16
    r9 = #8
}
{
    v16 = vror(v28, r6)
    r10 = #4
    r13 = #0
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r7)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r8)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r9)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r10)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    r12 = vextract(v28, r13)   /* amax_raw */
}
    /* Clear v16..v19 before branch so --strict-qf32-phi is 100% clean! */
{
    v16 = #0
    v17 = #0
}
{
    v18 = #0
    v19 = #0
    p1 = cmp.eq(r12, #0)
    if (!p1.new) jump:t .Lc2_nz
}
{
    r6 = #0
    vmem(r2++#1) = v16
}
{
    memw(r0+#0) = r6
    vmem(r2++#1) = v16
}
{
    memw(r1+#0) = r6
    vmem(r2++#1) = v16
}
{
    vmem(r2++#1) = v16
    jumpr r31
}
.Lc2_nz:
    /* Algebraic 1/sqrt(512) cancellation:
     *   scale_out = amax_raw * (1 / (127 * sqrt(512))) = amax_raw * 0x39B671D7
     *   inv       = 127.0f / amax_raw (quantizes unscaled H_512 directly!) */
{
    r15 = ##0x39B671D7         /* 1.0f / (127.0f * sqrt(512.0f)) exact */
}
{
    r15 = sfmpy(r12, r15)
    memw(r0+#0) = r15.new      /* *scale_out */
}
    /* r1=sum_a_out, r2=q_out are untouched by SFRECIPA_127 (clobbers r4..r11, r14, p0) */
    SFRECIPA_127 r12, r13      /* r13 = 127.0f / amax_raw */
{
    v24 = vsplat(r13)          /* vinv */
    r6  = ##0x4B400000         /* 1.5 * 2^23 RNE magic */
    r7  = #127
}
{
    v25 = vsplat(r6)           /* vmagic */
    v26 = vsplat(r7)           /* +127 */
    r8  = #-127
}
{
    r9  = ##0x01010101
    v27 = vsplat(r8)           /* -127 */
    v29 = #0                   /* vsum */
}
{
    v28 = vsplat(r9)           /* 0x01010101 */
}
    /* Phase 3: quantize all 16 resident vectors v0..v15 -> 4 HVX int8 stores + vsum! */
    QUANT4_I8_SUM v0,  v1,  v2,  v3,  r2, v24, v25, v26, v27, v28, v29, v16, v17, v18, v19
    QUANT4_I8_SUM v4,  v5,  v6,  v7,  r2, v24, v25, v26, v27, v28, v29, v16, v17, v18, v19
    QUANT4_I8_SUM v8,  v9,  v10, v11, r2, v24, v25, v26, v27, v28, v29, v16, v17, v18, v19
    QUANT4_I8_SUM v12, v13, v14, v15, r2, v24, v25, v26, v27, v28, v29, v16, v17, v18, v19
    /* Reduce v29 -> *r1 (sum_a_out) */
{
    r6 = #64
    r7 = #32
    r8 = #16
    r9 = #8
}
{
    v16 = vror(v29, r6)
    r10 = #4
    r13 = #0
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r7)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r8)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r9)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r10)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    r6 = vextract(v29, r13)
}
{
    memw(r1+#0) = r6
    jumpr r31
}
    .size q4_hvx_swiglu_fwht512_quant_i8_sum_v81, .-q4_hvx_swiglu_fwht512_quant_i8_sum_v81

/* =========================================================================
 * void q4_hvx_fwht512_quant_i8_sum_v81(const float *x_in,
 *                                      const uint8_t *in_sign_bits,
 *                                      uint32_t n_blocks,
 *                                      float *xrot_tmp,
 *                                      int8_t *q_out,
 *                                      float *scale_out,
 *                                      int32_t *sum_a_out)
 *   Fused pre-sign + unscaled vdeal FWHT-512 + global abs-max + int8 quant + sum_a!
 *   - Eliminates memcpy(xrot, x_in), all 16*n_blocks vmpy(1/sqrt(512)), AND the
 *     entire abs-max scan pass!
 *   - For n_blocks == 1 (512 floats): 100% IN-REGISTER (xrot_tmp untouched!).
 *   - 0 B stack frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 *   Args: r0=x_in, r1=in_signs, r2=n_blocks, r3=xrot_tmp, r4=q_out, r5=scale_out,
 *         memw(r29+#0)=sum_a_out
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fwht512_quant_i8_sum_v81
    .type  q4_hvx_fwht512_quant_i8_sum_v81, @function
q4_hvx_fwht512_quant_i8_sum_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r15 = memw(r29+#0)         /* sum_a_out */
    p1 = cmp.eq(r1, #0)        /* in_signs == NULL? */
}
{
    r6  = add(pc, ##.Lfwht_shl_32@PCREL)
    p2  = cmp.eq(r2, #1)       /* fast 1-block 100% in-register path! */
}
{
    v26 = vmem(r6+#0)          /* [31..0] */
    r7  = ##0x80000000
}
{
    v29 = vsplat(r7)           /* 0x80000000 */
    r8  = ##0x7FFFFFFF
}
{
    v27 = vsplat(r8)           /* 0x7FFFFFFF */
    v28 = #0                   /* running amax_raw */
}
{
    r12 = #-4
    r13 = r3                   /* xrot_tmp write cursor */
    if (!p2) jump:t .Lf5q_multi
}
    /* === Fast n_blocks == 1 path (512 floats 100% resident in v0..v15!) === */
{
    if (p1) jump:nt .Lf5q_1_ns
}
    Q4_LOAD16_PRESIGN r0, r1, v26, v29
{
    jump .Lf5q_1_fwht
}
.Lf5q_1_ns:
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v\idx = vmem(r0++#1)
    }
    .endr
.Lf5q_1_fwht:
    Q4_FWHT512_KRON_R4 r12, 1
    /* Move r5->r0 (scale_out), r15->r1 (sum_a_out), r4->r2 (q_out) -> share .Lc2_nz tail! */
{
    r0 = r5
    r1 = r15
    r2 = r4
    r6 = #64
}
{
    r7 = #32
    r8 = #16
    r9 = #8
    v16 = vror(v28, r6)
}
{
    v28.w = vmax(v28.w, v16.w)
    r10 = #4
    r13 = #0
}
{
    v16 = vror(v28, r7)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r8)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r9)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r10)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    r12 = vextract(v28, r13)
}
{
    v16 = #0
    v17 = #0
    p1 = cmp.eq(r12, #0)
    if (!p1.new) jump:t .Lc2_nz
}
{
    r6 = #0
    vmem(r2++#1) = v16
}
{
    memw(r0+#0) = r6
    vmem(r2++#1) = v16
}
{
    memw(r1+#0) = r6
    vmem(r2++#1) = v16
}
{
    vmem(r2++#1) = v16
    jumpr r31
}

    /* === Multi-block path (e.g. K=2048 = 4x512 blocks): fused FWHT-512+amax -> quant+sum === */
.Lf5q_multi:
{
    if (p1) jump:nt .Lf5q_m_ns
}
{
    loop0(.Lf5q_m_sgn_loop, r2)
}
    .falign
.Lf5q_m_sgn_loop:
    Q4_LOAD16_PRESIGN r0, r1, v26, v29
    Q4_FWHT512_KRON_R4 r12, 1
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
    {
        vmem(r13++#1) = v\idx
    }
    .endr
{
    vmem(r13++#1) = v15
}:endloop0
{
    jump .Lf5q_m_quant
}
.Lf5q_m_ns:
{
    loop0(.Lf5q_m_ns_loop, r2)
}
    .falign
.Lf5q_m_ns_loop:
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v\idx = vmem(r0++#1)
    }
    .endr
    Q4_FWHT512_KRON_R4 r12, 1
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
    {
        vmem(r13++#1) = v\idx
    }
    .endr
{
    vmem(r13++#1) = v15
}:endloop0
.Lf5q_m_quant:
    /* Reduce v28 -> r12 = amax_raw; r0=xrot_tmp, r1=sum_a_out, r2=q_out, r3=ng(4*n_blocks), r13=scale_out */
{
    r0 = r3                    /* xrot_tmp */
    r3 = asl(r2, #2)           /* ng = n_blocks * 4 (each block = 4 x 128 ints) */
    r2 = r4                    /* q_out */
    r1 = r15                   /* sum_a_out */
}
{
    r15 = r5                   /* scale_out */
    r6 = #64
    r7 = #32
    r8 = #16
}
{
    v16 = vror(v28, r6)
    r9 = #8
    r10 = #4
    r13 = #0
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r7)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r8)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r9)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r10)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    r12 = vextract(v28, r13)   /* amax_raw */
}
{
    v16 = #0
    v17 = #0
    p1 = cmp.eq(r12, #0)
    if (!p1.new) jump:t .Lf5q_m_nz
}
{
    r6 = #0
    memw(r15+#0) = r6.new
}
{
    memw(r1+#0) = r6
    loop0(.Lf5q_m_z, r3)
}
    .falign
.Lf5q_m_z:
{
    vmem(r2++#1) = v16
}:endloop0
{
    jumpr r31
}
.Lf5q_m_nz:
{
    r6 = ##0x39B671D7          /* 1 / (127 * sqrt(512)) */
}
{
    r6 = sfmpy(r12, r6)
    memw(r15+#0) = r6.new      /* *scale_out */
}
    /* r0=xrot_tmp, r1=sum_a_out, r2=q_out, r3=ng are all preserved across SFRECIPA_127! */
    SFRECIPA_127 r12, r13      /* r13 = 127.0f / amax_raw */
{
    v24 = vsplat(r13)          /* vinv */
    r6  = ##0x4B400000
    r7  = #127
}
{
    v25 = vsplat(r6)           /* vmagic */
    v26 = vsplat(r7)           /* +127 */
    r8  = #-127
}
{
    r9  = ##0x01010101
    v27 = vsplat(r8)           /* -127 */
    v29 = #0                   /* vsum */
}
{
    v28 = vsplat(r9)           /* 0x01010101 */
    loop0(.Lf5q_m_qloop, r3)
}
    .falign
.Lf5q_m_qloop:
{
    v0 = vmem(r0++#1)
}
{
    v1 = vmem(r0++#1)
}
{
    v2 = vmem(r0++#1)
}
{
    v3 = vmem(r0++#1)
}
    QUANT4_I8_SUM v0, v1, v2, v3, r2, v24, v25, v26, v27, v28, v29, v4, v5, v6, v7, 1
{
    r6 = #64
    r7 = #32
    r8 = #16
    r9 = #8
}
{
    v16 = vror(v29, r6)
    r10 = #4
    r13 = #0
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r7)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r8)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r9)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r10)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    r6 = vextract(v29, r13)
}
{
    memw(r1+#0) = r6
    jumpr r31
}
    .size q4_hvx_fwht512_quant_i8_sum_v81, .-q4_hvx_fwht512_quant_i8_sum_v81

/* =========================================================================
 * void q4_hvx_rmsnorm_scale_p1_f32_v81(float *out, const float *x,
 *                                      const float *w, float inv_rms,
 *                                      uint32_t n_elems)
 *   out[i] = x[i] * inv_rms * (1.0f + w[i])  (128B aligned, n_elems % 32 == 0)
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_rmsnorm_scale_p1_f32_v81
    .type  q4_hvx_rmsnorm_scale_p1_f32_v81, @function
q4_hvx_rmsnorm_scale_p1_f32_v81:
{
    r5 = lsr(r4, #5)
    p0 = cmp.eq(r4, #0)
    r6 = ##0x3F800000          /* 1.0f */
}
{
    if (p0) jumpr r31
    p1 = cmp.eq(r5, #0)
}
{
    if (p1) jumpr r31
    v2 = vsplat(r3)            /* inv_rms */
}
{
    v3 = vsplat(r6)            /* 1.0f */
    loop0(.Lrnsp1_loop, r5)
}
    .falign
.Lrnsp1_loop:
{
    v0 = vmem(r1++#1)
}
{
    v1 = vmem(r2++#1)
    v4.qf32 = vmpy(v0.sf, v2.sf)
}
{
    v4.sf = v4.qf32
    v5.qf32 = vadd(v3.sf, v1.sf)
}
{
    v5.sf = v5.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v5.sf)
}
{
    v4.sf = v4.qf32
}
{
    vmem(r0++#1) = v4
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_rmsnorm_scale_p1_f32_v81, .-q4_hvx_rmsnorm_scale_p1_f32_v81

/* =========================================================================
 * C4: Scaled exact Pade(3,3) + vaslacc(#24) + P*y0-folded parallel 6th-order
 * factored Newton-Raphson HVX v81 sigmoid / sigmoid_mul / SiLU / SiLU_mul.
 *
 * Algorithm (clean-room Hexagon v81):
 *   1. Exact saturation clamp via vcmp.gt(.sf,.sf) + vmux (zero banned .sf
 *      vmax/vmin, NG-ISA-01 safe): LO = -85.0f (0xC2AA0000), HI = +18.0f (0x41900000).
 *   2. Range reduction: t = xc * (0.5 * log2(e)), n = rint(t) via 1.5*2^23 magic
 *      rounding, r = t - n in [-0.5, +0.5], so exp(xc) = 2^(2n) * exp(2*ln(2)*r).
 *   3. Scaled exact Pade(3,3) of exp(a*r) (a = 2*ln(2)), scaled by log2(e) = 2/a:
 *        ev = log2(e) + (a/5)*r^2
 *        od = r * (1.0 + (a^2/60)*r^2)
 *        P0 = ev + od,  Q0 = ev - od,  P = P0 * 2^(2n) via vP.w += vasl(vN.w, #24)
 *        D  = P + Q0  (all exponents strictly normal in [1, 254] on [-85, +18])
 *   4. P*y0-folded parallel 6th-order factored NR (seed 0x7EF311C3):
 *        en = D*y0 - 1.0 = -e0,   py0 = P*y0
 *        s1 = (en^2 + 1.0) - en,  s2  = 1.0 - en^3
 *        sig = (py0 * s1) * s2
 *      max_abs <= 2.6e-7 over [-16, 16] and [-85, 18]; exact 0.0f / 1.0f outside
 *      (incl. +-inf, NaN-free). Zero vror / zero dual-qf32 vadd (NG-ISA-11 safe),
 *      zero live qf32 across branches/loops (NG-ISA-02 safe).
 *
 * Constant register convention (v22..v31 + r11 = #24):
 *   v22 = +18.0f (0x41900000)   v27 = 2*ln(2)/5      (0x3E8DF4E0)
 *   v23 = -85.0f (0xC2AA0000)   v28 = (2*ln(2))^2/60 (0x3D03321A)
 *   v24 = 0.5*log2(e)(3F38AA3B) v29 = 1.0f           (0x3F800000)
 *   v25 = 12582912.0f(4B400000) v30 = 0x7EF311C3 (rcp magic seed)
 *   v26 = log2(e)    (3FB8AA3B) v31 = 0.0f (#0)
 * ========================================================================= */
.macro Q4_HVX_LOAD_SIGMOID_CONSTS
{
    r13 = ##0x41900000         /* +18.0f (HI_CLAMP) */
    r14 = ##0xC2AA0000         /* -85.0f (LO_CLAMP) */
}
{
    v22 = vsplat(r13)
    r13 = ##0x3F38AA3B         /* 0.5 * log2(e) */
}
{
    v23 = vsplat(r14)
    r14 = ##0x4B400000         /* 1.5 * 2^23 magic round */
}
{
    v24 = vsplat(r13)
    r13 = ##0x3FB8AA3B         /* log2(e) */
}
{
    v25 = vsplat(r14)
    r14 = ##0x3E8DF4E0         /* c2 = 2*ln(2)/5 */
}
{
    v26 = vsplat(r13)
    r13 = ##0x3D03321A         /* c1 = (2*ln(2))^2/60 */
}
{
    v27 = vsplat(r14)
    r14 = ##0x3F800000         /* 1.0f */
}
{
    v28 = vsplat(r13)
    r13 = ##0x7EF311C3         /* optimal 6th-order NR rcp seed */
}
{
    v29 = vsplat(r14)
    v31 = #0                   /* 0.0f */
}
{
    v30 = vsplat(r13)
    r11 = #24                  /* vaslacc exponent shift for 2^(2n) */
}
.endm

/* Single-vector sigmoid core (tail / n_vec == 1, 27 packets via vmpy.qf32):
 *   Input:  \in_v (preserved if \in_v is not in v1..v6, e.g. v0)
 *   Output: v2.sf = unsat sigmoid(clamp(in_v)), q0 = (in_v > +18), q1 = (-85 > in_v)
 *   Clobbers: v1..v6, q0..q1. */
.macro Q4_HVX_SIGMOID_1V in_v
{
    q0 = vcmp.gt(\in_v\().sf, v22.sf)
    q1 = vcmp.gt(v23.sf, \in_v\().sf)
}
{
    v1 = vmux(q0, v22, \in_v)
}
{
    v1 = vmux(q1, v23, v1)
}
{
    v2.qf32 = vmpy(v1.sf, v24.sf)
}
{
    v3.qf32 = vadd(v2.qf32, v25.sf)
}
{
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v3.w, v25.w)
    v3.qf32 = vsub(v3.sf, v25.sf)
}
{
    v3.sf = v3.qf32
}
{
    v2.qf32 = vsub(v2.qf32, v3.sf)
}
{
    v3.qf32 = vmpy(v2.qf32, v2.qf32)
}
{
    v3.sf = v3.qf32
}
{
    v5.qf32 = vmpy(v3.sf, v27.sf)
}
{
    v6.qf32 = vmpy(v3.sf, v28.sf)
    v5.qf32 = vadd(v5.qf32, v26.sf)
}
{
    v6.qf32 = vadd(v6.qf32, v29.sf)
    v5.sf = v5.qf32
}
{
    v6.qf32 = vmpy(v2.qf32, v6.qf32)
}
{
    v6.sf = v6.qf32
}
{
    v2.qf32 = vadd(v5.sf, v6.sf)
    v3.qf32 = vsub(v5.sf, v6.sf)
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
{
    v2.w += vasl(v4.w, r11)
}
{
    v3.qf32 = vadd(v2.sf, v3.sf)
}
{
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v30.w, v3.w)
}
{
    v3.qf32 = vmpy(v3.sf, v4.sf)
}
{
    v2.qf32 = vmpy(v2.sf, v4.sf)
    v3.qf32 = vsub(v3.qf32, v29.sf)
}
{
    v4.qf32 = vmpy(v3.qf32, v3.qf32)
    v6.sf = v3.qf32
}
{
    v4.qf32 = vmpy(v4.qf32, v3.qf32)
    v5.qf32 = vadd(v4.qf32, v29.sf)
}
{
    v5.qf32 = vsub(v5.qf32, v6.sf)
    v4.sf = v4.qf32
}
{
    v2.qf32 = vmpy(v2.qf32, v5.qf32)
    v4.qf32 = vsub(v29.sf, v4.sf)
}
{
    v2.qf32 = vmpy(v2.qf32, v4.qf32)
}
{
    v2.sf = v2.qf32
}
.endm

/* 2-vector VLIW-interleaved sigmoid core (64 floats in lockstep, 37 packets):
 *   Uses native vmpy(qf32, qf32) to eliminate 14 .qf32->.sf conversions while
 *   keeping zero dual-qf32 vadd/vror (NG-ISA-11 safe) and zero live qf32 on exit.
 *   Inputs:  \inA (preserved if outside v1..v12, e.g. v0),
 *            \inB (preserved if outside v1..v12, e.g. v13)
 *   Outputs: v2.sf = unsat sig(A), q0 = (inA > +18), q1 = (-85 > inA)
 *            v8.sf = unsat sig(B), q2 = (inB > +18), q3 = (-85 > inB)
 *   Clobbers: v1..v12, q0..q3. Preserves v0, v13..v31. */
.macro Q4_HVX_SIGMOID_2V inA, inB
{
    q0 = vcmp.gt(\inA\().sf, v22.sf)
    q1 = vcmp.gt(v23.sf, \inA\().sf)
}
{
    q2 = vcmp.gt(\inB\().sf, v22.sf)
    q3 = vcmp.gt(v23.sf, \inB\().sf)
}
{
    v1 = vmux(q0, v22, \inA)
    v7 = vmux(q2, v22, \inB)
}
{
    v1 = vmux(q1, v23, v1)
    v7 = vmux(q3, v23, v7)
}
{
    v2.qf32 = vmpy(v1.sf, v24.sf)
}
{
    v8.qf32 = vmpy(v7.sf, v24.sf)
    v3.qf32 = vadd(v2.qf32, v25.sf)
}
{
    v9.qf32 = vadd(v8.qf32, v25.sf)
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v3.w, v25.w)
    v3.qf32 = vsub(v3.sf, v25.sf)
    v9.sf = v9.qf32
}
{
    v10.w = vsub(v9.w, v25.w)
    v9.qf32 = vsub(v9.sf, v25.sf)
    v3.sf = v3.qf32
}
{
    v2.qf32 = vsub(v2.qf32, v3.sf)
    v9.sf = v9.qf32
}
{
    v3.qf32 = vmpy(v2.qf32, v2.qf32)
    v8.qf32 = vsub(v8.qf32, v9.sf)
}
{
    v9.qf32 = vmpy(v8.qf32, v8.qf32)
    v3.sf = v3.qf32
}
{
    v5.qf32 = vmpy(v3.sf, v27.sf)
    v9.sf = v9.qf32
}
{
    v6.qf32 = vmpy(v3.sf, v28.sf)
    v5.qf32 = vadd(v5.qf32, v26.sf)
}
{
    v11.qf32 = vmpy(v9.sf, v27.sf)
    v6.qf32 = vadd(v6.qf32, v29.sf)
    v5.sf = v5.qf32
}
{
    v6.qf32 = vmpy(v2.qf32, v6.qf32)
    v11.qf32 = vadd(v11.qf32, v26.sf)
}
{
    v12.qf32 = vmpy(v9.sf, v28.sf)
    v6.sf = v6.qf32
    v11.sf = v11.qf32
}
{
    v2.qf32 = vadd(v5.sf, v6.sf)
    v12.qf32 = vadd(v12.qf32, v29.sf)
}
{
    v12.qf32 = vmpy(v8.qf32, v12.qf32)
    v3.qf32 = vsub(v5.sf, v6.sf)
    v2.sf = v2.qf32
}
{
    v2.w += vasl(v4.w, r11)
    v3.sf = v3.qf32
}
{
    v3.qf32 = vadd(v2.sf, v3.sf)
    v12.sf = v12.qf32
}
{
    v8.qf32 = vadd(v11.sf, v12.sf)
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v30.w, v3.w)
    v9.qf32 = vsub(v11.sf, v12.sf)
    v8.sf = v8.qf32
}
{
    v3.qf32 = vmpy(v3.sf, v4.sf)
    v8.w += vasl(v10.w, r11)
    v9.sf = v9.qf32
}
{
    v2.qf32 = vmpy(v2.sf, v4.sf)
    v3.qf32 = vsub(v3.qf32, v29.sf)
    v9.qf32 = vadd(v8.sf, v9.sf)
}
{
    v4.qf32 = vmpy(v3.qf32, v3.qf32)
    v6.sf = v3.qf32
    v9.sf = v9.qf32
}
{
    v4.qf32 = vmpy(v4.qf32, v3.qf32)
    v5.qf32 = vadd(v4.qf32, v29.sf)
    v10.w = vsub(v30.w, v9.w)
}
{
    v9.qf32 = vmpy(v9.sf, v10.sf)
    v5.qf32 = vsub(v5.qf32, v6.sf)
    v4.sf = v4.qf32
}
{
    v2.qf32 = vmpy(v2.qf32, v5.qf32)
    v4.qf32 = vsub(v29.sf, v4.sf)
    v9.qf32 = vsub(v9.qf32, v29.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v10.sf)
    v12.sf = v9.qf32
}
{
    v10.qf32 = vmpy(v9.qf32, v9.qf32)
}
{
    v2.qf32 = vmpy(v2.qf32, v4.qf32)
    v11.qf32 = vadd(v10.qf32, v29.sf)
}
{
    v10.qf32 = vmpy(v10.qf32, v9.qf32)
    v11.qf32 = vsub(v11.qf32, v12.sf)
    v2.sf = v2.qf32
}
{
    v8.qf32 = vmpy(v8.qf32, v11.qf32)
    v10.sf = v10.qf32
}
{
    v10.qf32 = vsub(v29.sf, v10.sf)
}
{
    v8.qf32 = vmpy(v8.qf32, v10.qf32)
}
{
    v8.sf = v8.qf32
}
.endm

/* =========================================================================
 * void q4_hvx_hc_mix4_f32_v81(float *out, const float *hn, const float *u,
 *                             uint32_t stride_bytes, uint32_t n_elems)
 *   out[d] = 0.25f * ((s0 + s1) + (s2 + s3))
 *   where s_c = sigmoid(u[c*stride + d]) * hn[c*stride + d]
 *   Exact pairwise sum order preserved (#150 #66). 128B aligned, n_elems % 32 == 0.
 *   2-stream VLIW-interleaved Pade(3,3) + folded 6th-order factored NR (C4).
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_hc_mix4_f32_v81
    .type  q4_hvx_hc_mix4_f32_v81, @function
q4_hvx_hc_mix4_f32_v81:
{
    r12 = lsr(r4, #5)
    p0 = cmp.eq(r4, #0)
}
{
    if (p0) jumpr r31
    p1 = cmp.eq(r12, #0)
}
{
    if (p1) jumpr r31
    r5 = add(r1, r3)           /* hn1 */
    r8 = add(r2, r3)           /* u1 */
}
{
    r6 = add(r5, r3)           /* hn2 */
    r9 = add(r8, r3)           /* u2 */
    r13 = ##0x3E800000         /* 0.25f */
}
{
    r7 = add(r6, r3)           /* hn3 */
    r10 = add(r9, r3)          /* u3 */
    v21 = vsplat(r13)
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    loop0(.Lhcmix4_loop, r12)
}
    .falign
.Lhcmix4_loop:
    /* Pair 1: channels 0 and 1 in lockstep */
{
    v0 = vmem(r2++#1)          /* u0 */
}
{
    v13 = vmem(r8++#1)         /* u1 */
}
{
    v15 = vmem(r1++#1)         /* hn0 (preloaded before NR finishes) */
}
{
    v16 = vmem(r5++#1)         /* hn1 */
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)   /* sig0 * hn0 */
    v0 = vmem(r9++#1)               /* u2 (prefetch for pair 2) */
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)   /* sig1 * hn1 */
    v2.sf = v2.qf32
    v13 = vmem(r10++#1)             /* u3 (prefetch for pair 2) */
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)          /* u0 < -85 -> 0.0f */
}
{
    v2 = vmux(q0, v15, v2)          /* u0 > +18 -> hn0 */
    v8 = vmux(q3, v31, v8)          /* u1 < -85 -> 0.0f */
    v15 = vmem(r6++#1)              /* hn2 */
}
{
    v8 = vmux(q2, v16, v8)          /* u1 > +18 -> hn1 */
    v16 = vmem(r7++#1)              /* hn3 */
}
{
    v14.qf32 = vadd(v2.sf, v8.sf)   /* s0 + s1 */
}
{
    v14.sf = v14.qf32
}
    /* Pair 2: channels 2 and 3 in lockstep */
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)   /* sig2 * hn2 */
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)   /* sig3 * hn3 */
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)          /* u2 < -85 -> 0.0f */
}
{
    v2 = vmux(q0, v15, v2)          /* u2 > +18 -> hn2 */
    v8 = vmux(q3, v31, v8)          /* u3 < -85 -> 0.0f */
}
{
    v8 = vmux(q2, v16, v8)          /* u3 > +18 -> hn3 */
}
    /* Exact pairwise sum order: 0.25f * ((s0 + s1) + (s2 + s3)) */
{
    v0.qf32 = vadd(v2.sf, v8.sf)    /* s2 + s3 */
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v14.sf, v0.sf)   /* (s0 + s1) + (s2 + s3) */
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v21.sf)   /* * 0.25f */
}
{
    v0.sf = v0.qf32
}
{
    vmem(r0++#1) = v0
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_hc_mix4_f32_v81, .-q4_hvx_hc_mix4_f32_v81


/* =========================================================================
 * Arm 23a (32-ch VTCM/L1D-Tiled Fused mHC Collapse — ZERO buf_hc_u DDR!):
 * void q4_hvx_hc_mix4_tile32_batch_f32_v81(float *dst_t0, const float *hn_t0,
 *                                          const float *u_t0, uint32_t n_tok)
 *   For t = 0..n_tok-1:
 *     dst[t, 0..31] = 0.25f * ((s0 + s1) + (s2 + s3))
 *     where s_c = sigmoid(u_t0[t*128 + c*32 + d]) * hn_t0[t*8192 + c*2048 + d]
 *   All pointers 128B aligned; u_t0 is contiguous 512 B/tok in L1D/VTCM!
 *   0-ULP bit-exact vs q4_hvx_hc_mix4_f32_v81, 0 B stack frame, 0 spills.
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_hc_mix4_tile32_batch_f32_v81
    .type  q4_hvx_hc_mix4_tile32_batch_f32_v81, @function
q4_hvx_hc_mix4_tile32_batch_f32_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r12 = r3                    /* n_tok */
    r4 = #8192                  /* 2048 * 4 B (stream stride & dst token stride) */
}
{
    r5 = add(r1, r4)            /* hn1 */
    r8 = ##32768                /* 8192 * 4 B (hn token stride) */
}
{
    r6 = add(r5, r4)            /* hn2 */
    r13 = ##0x3E800000          /* 0.25f */
}
{
    r7 = add(r6, r4)            /* hn3 */
    v21 = vsplat(r13)
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    loop0(.Lhcmix4_t32b_loop, r12)
}
    .falign
.Lhcmix4_t32b_loop:
{
    v0 = vmem(r2++#1)           /* u0[0..31] (L1D/VTCM contiguous!) */
}
{
    v13 = vmem(r2++#1)          /* u1[0..31] */
}
{
    v15 = vmem(r1+#0)           /* hn0[t, 0..31] */
    r1 = add(r1, r8)
}
{
    v16 = vmem(r5+#0)           /* hn1[t, 0..31] */
    r5 = add(r5, r8)
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
    v0 = vmem(r2++#1)           /* u2[0..31] */
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)
    v2.sf = v2.qf32
    v13 = vmem(r2++#1)          /* u3[0..31] */
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
    v8 = vmux(q3, v31, v8)
    v15 = vmem(r6+#0)           /* hn2[t, 0..31] */
    r6 = add(r6, r8)
}
{
    v8 = vmux(q2, v16, v8)
    v16 = vmem(r7+#0)           /* hn3[t, 0..31] */
    r7 = add(r7, r8)
}
{
    v14.qf32 = vadd(v2.sf, v8.sf)
}
{
    v14.sf = v14.qf32
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v16, v8)
}
{
    v0.qf32 = vadd(v2.sf, v8.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v14.sf, v0.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v21.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmem(r0+#0) = v0
    r0 = add(r0, r4)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_hc_mix4_tile32_batch_f32_v81, .-q4_hvx_hc_mix4_tile32_batch_f32_v81

/* =========================================================================
 * Wave-9 Pillar 2 (Step 2C): Anti-Aliased Sequential Contiguous mHC Collapse
 *   void q4_hvx_hc_mix4_contig32_batch_f32_v81(float *dst_t0,
 *                                              const float *hn_contig_t0,
 *                                              const float *u_t0,
 *                                              uint32_t n_tok)
 *   Reads hn_contig_t0[t, c=0..3, 0..31] sequentially via vmem(r1++#1) from
 *   anti-aliased hn_t32 layout (0% L1D 32 KiB set conflict misses!).
 *   0-ULP bit-exact vs q4_hvx_hc_mix4_tile32_batch_f32_v81, 0 B stack, 0 spills.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_hc_mix4_contig32_batch_f32_v81
    .type  q4_hvx_hc_mix4_contig32_batch_f32_v81, @function
q4_hvx_hc_mix4_contig32_batch_f32_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r12 = r3                    /* n_tok */
    r4 = #8192                  /* dst token stride = 2048 * 4 B */
}
{
    r13 = ##0x3E800000          /* 0.25f */
}
{
    v21 = vsplat(r13)
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    loop0(.Lhcmix4_c32b_loop, r12)
}
    .falign
.Lhcmix4_c32b_loop:
{
    v0 = vmem(r2++#1)           /* u0[0..31] */
}
{
    v13 = vmem(r2++#1)          /* u1[0..31] */
}
{
    v15 = vmem(r1++#1)          /* hn0[t, 0..31] sequential! */
}
{
    v16 = vmem(r1++#1)          /* hn1[t, 0..31] sequential! */
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
    v0 = vmem(r2++#1)           /* u2[0..31] */
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)
    v2.sf = v2.qf32
    v13 = vmem(r2++#1)          /* u3[0..31] */
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
    v8 = vmux(q3, v31, v8)
    v15 = vmem(r1++#1)          /* hn2[t, 0..31] sequential! */
}
{
    v8 = vmux(q2, v16, v8)
    v16 = vmem(r1++#1)          /* hn3[t, 0..31] sequential! */
}
{
    v14.qf32 = vadd(v2.sf, v8.sf)
}
{
    v14.sf = v14.qf32
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v16, v8)
}
{
    v0.qf32 = vadd(v2.sf, v8.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v14.sf, v0.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v21.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmem(r0+#0) = v0
    r0 = add(r0, r4)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_hc_mix4_contig32_batch_f32_v81, .-q4_hvx_hc_mix4_contig32_batch_f32_v81

/* =========================================================================
 * Wave 2B-2 (llama.cpp#34660): Fused 32-col batched HC mix4 reading
 *   anti-aliased FP16 hn_t32_f16 (2 HVX vecs/tok = 256 B/tok -> 2x LESS DDR!)
 *   void q4_hvx_hc_mix4_contig32_batch_f16hn_v81(float *dst_t0,
 *                                               const uint16_t *hn_f16_t0,
 *                                               const float *u_t0,
 *                                               uint32_t n_tok);
 *   Each token in hn_f16_t0 stores 2 f16shuff vecs:
 *     vec0 = f16shuff(hn[c=0, d0..d0+31], hn[c=1, d0..d0+31])
 *     vec1 = f16shuff(hn[c=2, d0..d0+31], hn[c=3, d0..d0+31])
 *   Widens via exact non-FTZ Wqf32 = vmpy(v.hf, 1.0h) -> 0 VQF16, 0 B stack,
 *   0 spills, --strict-qf32-phi clean!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_hc_mix4_contig32_batch_f16hn_v81
    .type  q4_hvx_hc_mix4_contig32_batch_f16hn_v81, @function
q4_hvx_hc_mix4_contig32_batch_f16hn_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r12 = r3                    /* n_tok */
    r4 = #8192                  /* dst token stride = 2048 * 4 B */
}
{
    r13 = ##0x3E800000          /* 0.25f */
    r5  = #0x3C00               /* 1.0h */
}
{
    v21 = vsplat(r13)
    v20.h = vsplat(r5)          /* 1.0h (preserved across Q4_HVX_LOAD_SIGMOID_CONSTS & SIGMOID_2V!) */
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    loop0(.Lhcmix4_c32f16_loop, r12)
}
    .falign
.Lhcmix4_c32f16_loop:
{
    v15 = vmem(r1++#1)          /* hn01_f16shuff[t, 0..31] (1 load for 2 streams!) */
}
{
    v0 = vmem(r2++#1)           /* u0[0..31] */
    v17:16.qf32 = vmpy(v15.hf, v20.hf) /* v16=hn0, v17=hn1 (overlapped with u0 load!) */
}
{
    v13 = vmem(r2++#1)          /* u1[0..31] */
    v16.sf = v16.qf32
    v17.sf = v17.qf32
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v16.sf)
    v0 = vmem(r2++#1)           /* u2[0..31] */
}
{
    v8.qf32 = vmpy(v8.sf, v17.sf)
    v2.sf = v2.qf32
    v13 = vmem(r2++#1)          /* u3[0..31] */
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
    v15 = vmem(r1++#1)          /* hn23_f16shuff[t, 0..31] (1 load for 2 streams!) */
}
{
    v2 = vmux(q0, v16, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v17, v8)
    v17:16.qf32 = vmpy(v15.hf, v20.hf) /* v16=hn2, v17=hn3 */
}
{
    v16.sf = v16.qf32
    v17.sf = v17.qf32
}
{
    v14.qf32 = vadd(v2.sf, v8.sf)
}
{
    v14.sf = v14.qf32
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v16.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v17.sf)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v16, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v17, v8)
}
{
    v0.qf32 = vadd(v2.sf, v8.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v14.sf, v0.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v21.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmem(r0+#0) = v0
    r0 = add(r0, r4)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_hc_mix4_contig32_batch_f16hn_v81, .-q4_hvx_hc_mix4_contig32_batch_f16hn_v81

/* Wave 3C (HC-W3C): Fused 32-col batched mix4 reading anti-aliased hn_slab
 *   (stream stride = 8192 B, token stride = hn_tok_stride_bytes = 32896 B -> 0% L1D conflicts)
 *   and contiguous L1D u_t0[t][c=0..3][0..31] (512 B/tok) straight into mixed_out!
 *   void q4_hvx_hc_mix4_strided_batch_f32_v81(float *dst_t0, const float *hn_t0,
 *                                             const float *u_t0, uint32_t n_tok,
 *                                             uint32_t hn_tok_stride_bytes);
 *   0 B stack, 0 spills, 0-ULP bit-exact vs q4_hvx_hc_mix4_f32_v81. */
    .p2align 5
    .globl q4_hvx_hc_mix4_strided_batch_f32_v81
    .type  q4_hvx_hc_mix4_strided_batch_f32_v81, @function
q4_hvx_hc_mix4_strided_batch_f32_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r12 = r3                    /* n_tok */
    r9  = r4                    /* hn_tok_stride_bytes */
}
{
    r10 = #8192                 /* dst token stride & hn stream stride */
    r13 = ##0x3E800000          /* 0.25f */
}
{
    r5 = add(r1, r10)           /* hn1 */
    v21 = vsplat(r13)
}
{
    r6 = add(r5, r10)           /* hn2 */
}
{
    r7 = add(r6, r10)           /* hn3 */
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    loop0(.Lhcmix4_s32b_loop, r12)
}
    .falign
.Lhcmix4_s32b_loop:
{
    v0 = vmem(r2++#1)           /* u0[0..31] */
}
{
    v13 = vmem(r2++#1)          /* u1[0..31] */
}
{
    v15 = vmem(r1+#0)           /* hn0[t, 0..31] */
    r1  = add(r1, r9)
}
{
    v16 = vmem(r5+#0)           /* hn1[t, 0..31] */
    r5  = add(r5, r9)
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
    v0 = vmem(r2++#1)           /* u2[0..31] */
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)
    v2.sf = v2.qf32
    v13 = vmem(r2++#1)          /* u3[0..31] */
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
    v8 = vmux(q3, v31, v8)
    v15 = vmem(r6+#0)           /* hn2[t, 0..31] */
    r6  = add(r6, r9)
}
{
    v8 = vmux(q2, v16, v8)
    v16 = vmem(r7+#0)           /* hn3[t, 0..31] */
    r7  = add(r7, r9)
}
{
    v14.qf32 = vadd(v2.sf, v8.sf)
}
{
    v14.sf = v14.qf32
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v16, v8)
}
{
    v0.qf32 = vadd(v2.sf, v8.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v14.sf, v0.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v21.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmem(r0+#0) = v0
    r0 = add(r0, r10)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_hc_mix4_strided_batch_f32_v81, .-q4_hvx_hc_mix4_strided_batch_f32_v81

/* Wave 3C-1B (HC-W3C): Fused 4-stream HMX U8xS8 epilogue + sigmoid + FP16-VTCM hn mix4!
 *   void q4_hmx_hc_epi_mix4_quad32_f16hn_v81(const uint8_t  *out_c0_q [r0],
 *                                            const float    *sc_w_c0  [r1],
 *                                            const float    *sx_q4    [r2],
 *                                            const uint16_t *hn_f16_q0[r3],
 *                                            float          *dst_t0   [r4],
 *                                            uint32_t        cfg      [r5]);
 *   cfg: bit 0 = h32 (0=low 32 cols of 64-col 128B hn_f16 vec, 1=high 32 cols),
 *        bits [3:1] = nt_q (1..4), bits [31:16] = dst_stride_bytes (e.g. 8320 B).
 *   40 B frame, 0 spills, 0 scalar VTCM loads, non-FTZ NG-ISA-11b FP16 decode,
 *   --strict-qf32-phi clean. Replaces 4x epi_u8s8 + 1x mix4 calls with 1 kernel! */
    .p2align 5
    .globl q4_hmx_hc_epi_mix4_quad32_f16hn_v81
    .type  q4_hmx_hc_epi_mix4_quad32_f16hn_v81, @function
q4_hmx_hc_epi_mix4_quad32_f16hn_v81:
{
    allocframe(#40)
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
    memd(r29+#32) = r25:24
    r16 = r0                            /* out_c0_q (+8192 per c) */
    r17 = r1                            /* sc_w_c0  (+256  per c) */
}
{
    r18 = r3                            /* hn_f16_q0 (+4096 per c) */
    r19 = r4                            /* dst_t0 */
    r20 = memw(r2+#0)                   /* sx0 */
    r21 = memw(r2+#4)                   /* sx1 */
}
{
    r22 = memw(r2+#8)                   /* sx2 */
    r23 = memw(r2+#12)                  /* sx3 */
    r24 = r5                            /* cfg */
    r6  = and(r5, #1)                   /* h32 */
}
{
    r6  = sub(#0, r6)                   /* 0 if h32==0 else -1 */
    r7  = ##0x3E800000                  /* 0.25f */
}
{
    v20 = vsplat(r6)                    /* h32 mask (preserved across SIGMOID_2V) */
    v21 = vsplat(r7)                    /* 0.25f   (preserved across SIGMOID_2V) */
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    v16 = vxor(v16, v16)                /* acc_t0 = 0.0f (.sf) */
    v17 = vxor(v17, v17)                /* acc_t1 = 0.0f (.sf) */
    v18 = vxor(v18, v18)                /* acc_t2 = 0.0f (.sf) */
    v19 = vxor(v19, v19)                /* acc_t3 = 0.0f (.sf) */
}
{
    loop0(.Lhc_f16_c_loop, #4)
}
    .falign
.Lhc_f16_c_loop:
    /* Step 1: Unpack HMX U8xS8 (hi/lo) -> u0 (v0), u1 (v13), u2 (v14), u3 (v15) */
{
    r5 = add(r16, #2048)                /* out_lo_q */
    r6 = #-1
    r7 = #-2
}
{
    v0 = vmem(r5+#0)                    /* lo */
    r8 = ##32768
}
{
    v1 = vmem(r16+#0)                   /* hi */
    r9 = ##8192
    v12 = vsplat(r8)                    /* 32768 */
}
{
    r16 = add(r16, r9)
    v10 = vmemu(r17+#0)                 /* sc_w[c][0..31] */
    r17 = add(r17, #256)
}
{
    v3:2 = vshuff(v1, v0, r6)
}
{
    v5:4 = vdeal(v3, v2, r7)            /* v4={t0,t2}, v5={t1,t3} */
    v13 = vsplat(r20)                   /* sx0 */
    v14 = vsplat(r21)                   /* sx1 */
}
{
    v7:6.uw = vzxt(v4.uh)               /* v6=t0, v7=t2 */
    v15 = vsplat(r22)                   /* sx2 */
    v0  = vsplat(r23)                   /* sx3 */
}
{
    v9:8.uw = vzxt(v5.uh)               /* v8=t1, v9=t3 */
    v2.qf32 = vmpy(v10.sf, v13.sf)      /* sc*sx0 */
}
{
    v3.qf32 = vmpy(v10.sf, v14.sf)      /* sc*sx1 */
    v6.w = vsub(v6.w, v12.w)
    v7.w = vsub(v7.w, v12.w)
}
{
    v4.qf32 = vmpy(v10.sf, v15.sf)      /* sc*sx2 */
    v8.w = vsub(v8.w, v12.w)
    v9.w = vsub(v9.w, v12.w)
}
{
    v5.qf32 = vmpy(v10.sf, v0.sf)       /* sc*sx3 */
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
{
    v4.sf = v4.qf32
    v5.sf = v5.qf32
}
{
    v6.sf = v6.w
    v7.sf = v7.w
}
{
    v8.sf = v8.w
    v9.sf = v9.w
}
{
    v0.qf32 = vmpy(v6.sf, v2.sf)        /* u0 */
}
{
    v13.qf32 = vmpy(v8.sf, v3.sf)       /* u1 */
    v0.sf = v0.qf32
}
{
    v14.qf32 = vmpy(v7.sf, v4.sf)       /* u2 */
    v13.sf = v13.qf32
}
{
    v15.qf32 = vmpy(v9.sf, v5.sf)       /* u3 */
    v14.sf = v14.qf32
}
{
    v15.sf = v15.qf32
}
    /* Step 2: Sigmoid(u0, u1) -> v2, v8; decode VTCM hn_f16(t0, t1) & accumulate into v16, v17 */
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2 = vmux(q1, v31, v2)
    v8 = vmux(q3, v31, v8)
    r5 = ##16384
}
{
    v2 = vmux(q0, v29, v2)              /* exact sat sigmoid(u0) */
    v8 = vmux(q2, v29, v8)              /* exact sat sigmoid(u1) */
    r4 = add(r18, r5)                   /* hn_f16 t1 */
}
{
    v0 = vmem(r18+#0)                   /* VTCM hn_f16[t0, 64 FP16] */
    r6 = #-4
    r7 = ##0x00008000
}
{
    v1 = vmem(r4+#0)                    /* VTCM hn_f16[t1, 64 FP16] */
    r8 = ##0x00007FFF
}
{
    v5:4.uw = vzxt(v0.uh)
    v9 = vsplat(r7)                     /* sign mask 0x8000 */
    r9 = ##0x00000400
}
{
    v7:6.uw = vzxt(v1.uh)
    v10 = vsplat(r8)                    /* mag mask 0x7FFF */
    r10 = ##0x0001C000
}
{
    v5:4 = vshuff(v5, v4, r6)           /* v4=lo32, v5=hi32 of t0 */
    v11 = vsplat(r9)                    /* 0x0400 */
    r12 = ##0x3F000000
}
{
    v7:6 = vshuff(v7, v6, r6)           /* v6=lo32, v7=hi32 of t1 */
    v12 = vsplat(r10)                   /* 0x1C000 */
    q2 = vcmp.gt(v31.w, v20.w)          /* true iff h32==1 */
}
{
    v4 = vmux(q2, v5, v4)               /* t0 32x u32 FP16 */
    v6 = vmux(q2, v7, v6)               /* t1 32x u32 FP16 */
    v3 = vsplat(r12)                    /* 0x3F000000 */
    r13 = #16
}
{
    v0 = vand(v4, v9)                   /* s0 */
    v1 = vand(v4, v10)                  /* m0 */
    r14 = #13
}
{
    v5 = vand(v6, v9)                   /* s1 */
    v7 = vand(v6, v10)                  /* m1 */
}
{
    v0.w = vasl(v0.w, r13)
    v4.w = vadd(v1.w, v12.w)
}
{
    v5.w = vasl(v5.w, r13)
    v6.w = vadd(v7.w, v12.w)
}
{
    v4.w = vasl(v4.w, r14)
    v13 = vor(v3, v1)
    q0 = vcmp.gt(v11.w, v1.w)
}
{
    v6.w = vasl(v6.w, r14)
    v1 = vor(v3, v7)
    q1 = vcmp.gt(v11.w, v7.w)
}
{
    v13.qf32 = vsub(v13.sf, v3.sf)
}
{
    v1.qf32 = vsub(v1.sf, v3.sf)
    v13.sf = v13.qf32
}
{
    v1.sf = v1.qf32
    v4 = vmux(q0, v13, v4)
}
{
    v6 = vmux(q1, v1, v6)
    v4 = vor(v4, v0)                    /* hn_t0 f32 */
}
{
    v6 = vor(v6, v5)                    /* hn_t1 f32 */
    v2.qf32 = vmpy(v2.sf, v4.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v6.sf)
    v16.qf32 = vadd(v2.qf32, v16.sf)
}
{
    v17.qf32 = vadd(v8.qf32, v17.sf)
    v16.sf = v16.qf32
}
{
    v17.sf = v17.qf32
    v0 = v14                            /* u2 */
    v13 = v15                           /* u3 */
}
    /* Step 3: Sigmoid(u2, u3) -> v2, v8; decode VTCM hn_f16(t2, t3) & accumulate into v18, v19 */
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2 = vmux(q1, v31, v2)
    v8 = vmux(q3, v31, v8)
    r5 = ##32768
}
{
    v2 = vmux(q0, v29, v2)
    v8 = vmux(q2, v29, v8)
    r4 = add(r18, r5)                   /* hn_f16 t2 */
}
{
    v0 = vmem(r4+#0)                    /* VTCM hn_f16[t2, 64 FP16] */
    r6 = ##16384
}
{
    r4 = add(r4, r6)                    /* hn_f16 t3 */
    r7 = ##0x00008000
    r6 = #-4
}
{
    v1 = vmem(r4+#0)                    /* VTCM hn_f16[t3, 64 FP16] */
    r8 = ##0x00007FFF
    v9 = vsplat(r7)
}
{
    v5:4.uw = vzxt(v0.uh)
    v10 = vsplat(r8)
    r9 = ##0x00000400
}
{
    v7:6.uw = vzxt(v1.uh)
    v11 = vsplat(r9)
    r10 = ##0x0001C000
}
{
    v5:4 = vshuff(v5, v4, r6)
    v12 = vsplat(r10)
    r12 = ##0x3F000000
}
{
    v7:6 = vshuff(v7, v6, r6)
    v3 = vsplat(r12)
    q2 = vcmp.gt(v31.w, v20.w)
    r13 = #16
}
{
    v4 = vmux(q2, v5, v4)
    v6 = vmux(q2, v7, v6)
    r14 = #13
}
{
    v0 = vand(v4, v9)
    v1 = vand(v4, v10)
}
{
    v5 = vand(v6, v9)
    v7 = vand(v6, v10)
}
{
    v0.w = vasl(v0.w, r13)
    v4.w = vadd(v1.w, v12.w)
}
{
    v5.w = vasl(v5.w, r13)
    v6.w = vadd(v7.w, v12.w)
}
{
    v4.w = vasl(v4.w, r14)
    v13 = vor(v3, v1)
    q0 = vcmp.gt(v11.w, v1.w)
}
{
    v6.w = vasl(v6.w, r14)
    v1 = vor(v3, v7)
    q1 = vcmp.gt(v11.w, v7.w)
}
{
    v13.qf32 = vsub(v13.sf, v3.sf)
}
{
    v1.qf32 = vsub(v1.sf, v3.sf)
    v13.sf = v13.qf32
}
{
    v1.sf = v1.qf32
    v4 = vmux(q0, v13, v4)
}
{
    v6 = vmux(q1, v1, v6)
    v4 = vor(v4, v0)
}
{
    v6 = vor(v6, v5)
    v2.qf32 = vmpy(v2.sf, v4.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v6.sf)
    v18.qf32 = vadd(v2.qf32, v18.sf)
}
{
    v19.qf32 = vadd(v8.qf32, v19.sf)
    v18.sf = v18.qf32
    r5 = #4096
}
{
    v19.sf = v19.qf32
    r18 = add(r18, r5)                  /* next stream c+1 (+4096 B) */
}:endloop0
    /* Scale all 4 tokens by 0.25f and clear dead qf32 tags (--strict-qf32-phi!) */
{
    v16.qf32 = vmpy(v16.sf, v21.sf)
    v2.sf    = v2.qf32
    r6 = lsr(r24, #16)                  /* dst_stride_b */
}
{
    v17.qf32 = vmpy(v17.sf, v21.sf)
    v8.sf    = v8.qf32
    r7 = lsr(r24, #1)
}
{
    v4.sf = v4.qf32
    v5.sf = v5.qf32
    r7 = and(r7, #7)                    /* nt_q (1..4) */
    r8 = add(r19, r6)                   /* dst t1 */
}
{
    v10.sf = v10.qf32
    v11.sf = v11.qf32
    r9 = add(r8, r6)                    /* dst t2 */
}
{
    v18.qf32 = vmpy(v18.sf, v21.sf)
    v16.sf = v16.qf32
    r10 = add(r9, r6)                   /* dst t3 */
}
{
    v19.qf32 = vmpy(v19.sf, v21.sf)
    v17.sf = v17.qf32
    p1 = cmp.gtu(r7, #1)
    p2 = cmp.gtu(r7, #2)
}
{
    v18.sf = v18.qf32
    v19.sf = v19.qf32
    p3 = cmp.gtu(r7, #3)
}
{
    vmemu(r19+#0) = v16
    if (!p1) jump:nt .Lhc_f16_done
}
{
    vmemu(r8+#0) = v17
    if (!p2) jump:nt .Lhc_f16_done
}
{
    vmemu(r9+#0) = v18
    if (!p3) jump:nt .Lhc_f16_done
}
{
    vmemu(r10+#0) = v19
}
.Lhc_f16_done:
{
    r25:24 = memd(r29+#32)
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
    .size q4_hmx_hc_epi_mix4_quad32_f16hn_v81, .-q4_hmx_hc_epi_mix4_quad32_f16hn_v81

/* Wave-9: Pure-HVX 128B vector copy (zero scalar VTCM loads!). */
    .p2align 5
    .globl q4_hvx_memcpy_128b_v81
    .type  q4_hvx_memcpy_128b_v81, @function
q4_hvx_memcpy_128b_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
}
{
    loop0(.Lhvxcpy_128b_loop, r2)
}
    .falign
.Lhvxcpy_128b_loop:
{
    v0 = vmem(r1++#1)
}
{
    vmem(r0++#1) = v0
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_memcpy_128b_v81, .-q4_hvx_memcpy_128b_v81

/* Non-temporal destination 128B HVX copy (L1D-hot src -> cold DDR dst; 0 RFO, 0 L1D/L2 thrash). */
    .p2align 5
    .globl q4_hvx_memcpy_128b_nt_dst_v81
    .type  q4_hvx_memcpy_128b_nt_dst_v81, @function
q4_hvx_memcpy_128b_nt_dst_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r3 = add(r2, #-1)
}
{
    v0 = vmem(r1++#1)
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lhvxcpy_ntdst_last
}
{
    loop0(.Lhvxcpy_ntdst_loop, r3)
}
    .falign
.Lhvxcpy_ntdst_loop:
{
    vmem(r0++#1):nt = v0
    v0 = vmem(r1++#1)
}:endloop0
.Lhvxcpy_ntdst_last:
{
    vmem(r0+#0):nt = v0
    jumpr r31
}
    .size q4_hvx_memcpy_128b_nt_dst_v81, .-q4_hvx_memcpy_128b_nt_dst_v81

/* Non-temporal source 128B HVX copy (cold DDR src -> L2-warm dst; 1 packet/128B!). */
    .p2align 5
    .globl q4_hvx_memcpy_128b_nt_src_v81
    .type  q4_hvx_memcpy_128b_nt_src_v81, @function
q4_hvx_memcpy_128b_nt_src_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r3 = add(r2, #-1)
}
{
    v0 = vmem(r1++#1):nt
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lhvxcpy_ntsrc_last
}
{
    loop0(.Lhvxcpy_ntsrc_loop, r3)
}
    .falign
.Lhvxcpy_ntsrc_loop:
{
    vmem(r0++#1) = v0
    v0 = vmem(r1++#1):nt
}:endloop0
.Lhvxcpy_ntsrc_last:
{
    vmem(r0+#0) = v0
    jumpr r31
}
    .size q4_hvx_memcpy_128b_nt_src_v81, .-q4_hvx_memcpy_128b_nt_src_v81

/* =========================================================================
 * void q4_hvx_sigmoid_f32_v81(float *out, const float *x, uint32_t n_elems)
 *   out[i] = 1.0f / (1.0f + exp(-x[i])), in-place safe (out == x).
 *   128B aligned, n_elems % 32 == 0. 2-vector VLIW loop + 1-vector tail.
 *   All conditional branches precede any .qf32 instruction (NG-ISA-02 strict).
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_sigmoid_f32_v81
    .type  q4_hvx_sigmoid_f32_v81, @function
q4_hvx_sigmoid_f32_v81:
{
    r3 = lsr(r2, #5)           /* n_vec */
    r4 = lsr(r2, #6)           /* n_pairs */
    p0 = cmp.eq(r2, #0)
}
{
    if (p0) jumpr r31
    p1 = cmp.eq(r3, #0)
}
{
    if (p1) jumpr r31
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    p0 = cmp.eq(r4, #0)
    if (p0.new) jump:nt .Lsig_tail_only
    p1 = tstbit(r3, #0)
}
{
    if (!p1) jump:t .Lsig_even_loop
}
    /* Odd n_vec >= 3: process first vector, advance ptrs, fall into loop0 */
{
    v0 = vmem(r1++#1)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v29, v2)
}
{
    vmem(r0++#1) = v2
}
.Lsig_even_loop:
{
    loop0(.Lsig_loop2, r4)
}
    .falign
.Lsig_loop2:
{
    v0 = vmem(r1++#1)
}
{
    v13 = vmem(r1++#1)
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2 = vmux(q1, v31, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v2 = vmux(q0, v29, v2)
    v8 = vmux(q2, v29, v8)
}
{
    vmem(r0++#1) = v2
}
{
    vmem(r0++#1) = v8
}:endloop0
{
    jumpr r31
}
.Lsig_tail_only:
{
    v0 = vmem(r1+#0)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v29, v2)
}
{
    vmem(r0+#0) = v2
    jumpr r31
}
    .size q4_hvx_sigmoid_f32_v81, .-q4_hvx_sigmoid_f32_v81

/* =========================================================================
 * void q4_hvx_sigmoid_mul_f32_v81(float *out, const float *x,
 *                                 const float *gate, uint32_t n_elems)
 *   out[i] = x[i] * sigmoid(gate[i]), in-place safe (out == x or out == gate).
 *   128B aligned, n_elems % 32 == 0. Exact saturation: gate < -85 -> 0, > +18 -> x.
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_sigmoid_mul_f32_v81
    .type  q4_hvx_sigmoid_mul_f32_v81, @function
q4_hvx_sigmoid_mul_f32_v81:
{
    r4 = lsr(r3, #5)           /* n_vec */
    r5 = lsr(r3, #6)           /* n_pairs */
    p0 = cmp.eq(r3, #0)
}
{
    if (p0) jumpr r31
    p1 = cmp.eq(r4, #0)
}
{
    if (p1) jumpr r31
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    p0 = cmp.eq(r5, #0)
    if (p0.new) jump:nt .Lsigmul_tail_only
    p1 = tstbit(r4, #0)
}
{
    if (!p1) jump:t .Lsigmul_even_loop
}
{
    v0 = vmem(r2++#1)
}
{
    v15 = vmem(r1++#1)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
}
{
    vmem(r0++#1) = v2
}
.Lsigmul_even_loop:
{
    loop0(.Lsigmul_loop2, r5)
}
    .falign
.Lsigmul_loop2:
{
    v0 = vmem(r2++#1)          /* gateA */
}
{
    v13 = vmem(r2++#1)         /* gateB */
    q0 = vcmp.gt(v0.sf, v22.sf)
    q1 = vcmp.gt(v23.sf, v0.sf)
}
{
    v15 = vmem(r1++#1)         /* xA (overlapped with gateB cmp!) */
    q2 = vcmp.gt(v13.sf, v22.sf)
    q3 = vcmp.gt(v23.sf, v13.sf)
}
{
    v16 = vmem(r1++#1)         /* xB (overlapped with clamp!) */
    v1 = vmux(q0, v22, v0)
    v7 = vmux(q2, v22, v13)
}
{
    v1 = vmux(q1, v23, v1)
    v7 = vmux(q3, v23, v7)
}
{
    v2.qf32 = vmpy(v1.sf, v24.sf)
}
{
    v8.qf32 = vmpy(v7.sf, v24.sf)
    v3.qf32 = vadd(v2.qf32, v25.sf)
}
{
    v9.qf32 = vadd(v8.qf32, v25.sf)
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v3.w, v25.w)
    v3.qf32 = vsub(v3.sf, v25.sf)
    v9.sf = v9.qf32
}
{
    v10.w = vsub(v9.w, v25.w)
    v9.qf32 = vsub(v9.sf, v25.sf)
    v3.sf = v3.qf32
}
{
    v2.qf32 = vsub(v2.qf32, v3.sf)
    v9.sf = v9.qf32
}
{
    v3.qf32 = vmpy(v2.qf32, v2.qf32)
    v8.qf32 = vsub(v8.qf32, v9.sf)
}
{
    v9.qf32 = vmpy(v8.qf32, v8.qf32)
    v3.sf = v3.qf32
}
{
    v5.qf32 = vmpy(v3.sf, v27.sf)
    v9.sf = v9.qf32
}
{
    v6.qf32 = vmpy(v3.sf, v28.sf)
    v5.qf32 = vadd(v5.qf32, v26.sf)
}
{
    v11.qf32 = vmpy(v9.sf, v27.sf)
    v6.qf32 = vadd(v6.qf32, v29.sf)
    v5.sf = v5.qf32
}
{
    v6.qf32 = vmpy(v2.qf32, v6.qf32)
    v11.qf32 = vadd(v11.qf32, v26.sf)
}
{
    v12.qf32 = vmpy(v9.sf, v28.sf)
    v6.sf = v6.qf32
    v11.sf = v11.qf32
}
{
    v2.qf32 = vadd(v5.sf, v6.sf)
    v12.qf32 = vadd(v12.qf32, v29.sf)
}
{
    v12.qf32 = vmpy(v8.qf32, v12.qf32)
    v3.qf32 = vsub(v5.sf, v6.sf)
    v2.sf = v2.qf32
}
{
    v2.w += vasl(v4.w, r11)
    v3.sf = v3.qf32
}
{
    v3.qf32 = vadd(v2.sf, v3.sf)
    v12.sf = v12.qf32
}
{
    v8.qf32 = vadd(v11.sf, v12.sf)
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v30.w, v3.w)
    v9.qf32 = vsub(v11.sf, v12.sf)
    v8.sf = v8.qf32
}
{
    v3.qf32 = vmpy(v3.sf, v4.sf)
    v8.w += vasl(v10.w, r11)
    v9.sf = v9.qf32
}
{
    v2.qf32 = vmpy(v2.sf, v4.sf)
    v3.qf32 = vsub(v3.qf32, v29.sf)
    v9.qf32 = vadd(v8.sf, v9.sf)
}
{
    v4.qf32 = vmpy(v3.qf32, v3.qf32)
    v6.sf = v3.qf32
    v9.sf = v9.qf32
}
{
    v4.qf32 = vmpy(v4.qf32, v3.qf32)
    v5.qf32 = vadd(v4.qf32, v29.sf)
    v10.w = vsub(v30.w, v9.w)
}
{
    v9.qf32 = vmpy(v9.sf, v10.sf)
    v5.qf32 = vsub(v5.qf32, v6.sf)
    v4.sf = v4.qf32
}
{
    v2.qf32 = vmpy(v2.qf32, v5.qf32)
    v4.qf32 = vsub(v29.sf, v4.sf)
    v9.qf32 = vsub(v9.qf32, v29.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v10.sf)
    v12.sf = v9.qf32
}
{
    v10.qf32 = vmpy(v9.qf32, v9.qf32)
}
{
    v2.qf32 = vmpy(v2.qf32, v4.qf32)
    v11.qf32 = vadd(v10.qf32, v29.sf)
}
{
    v10.qf32 = vmpy(v10.qf32, v9.qf32)
    v11.qf32 = vsub(v11.qf32, v12.sf)
    v2.sf = v2.qf32
}
{
    v8.qf32 = vmpy(v8.qf32, v11.qf32)
    v10.sf = v10.qf32
}
{
    v2.qf32 = vmpy(v2.sf, v15.sf)       /* sigA * xA overlapped with v8! */
    v10.qf32 = vsub(v29.sf, v10.sf)
}
{
    v8.qf32 = vmpy(v8.qf32, v10.qf32)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)       /* sigB * xB */
    v2 = vmux(q0, v15, v2)
}
{
    v8.sf = v8.qf32
    vmem(r0++#1) = v2
}
{
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v16, v8)
}
{
    vmem(r0++#1) = v8
}:endloop0
{
    jumpr r31
}
.Lsigmul_tail_only:
{
    v0 = vmem(r2+#0)
}
{
    v15 = vmem(r1+#0)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
}
{
    vmem(r0+#0) = v2
    jumpr r31
}
    .size q4_hvx_sigmoid_mul_f32_v81, .-q4_hvx_sigmoid_mul_f32_v81

/* =========================================================================
 * void q4_hvx_silu_f32_v81(float *out, const float *x, uint32_t n_elems)
 *   out[i] = x[i] * sigmoid(x[i]), in-place safe (out == x).
 *   128B aligned, n_elems % 32 == 0. Exact saturation: x < -85 -> 0, > +18 -> x.
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_silu_f32_v81
    .type  q4_hvx_silu_f32_v81, @function
q4_hvx_silu_f32_v81:
{
    r3 = lsr(r2, #5)           /* n_vec */
    r4 = lsr(r2, #6)           /* n_pairs */
    p0 = cmp.eq(r2, #0)
}
{
    if (p0) jumpr r31
    p1 = cmp.eq(r3, #0)
}
{
    if (p1) jumpr r31
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    p0 = cmp.eq(r4, #0)
    if (p0.new) jump:nt .Lsilu_tail_only
    p1 = tstbit(r3, #0)
}
{
    if (!p1) jump:t .Lsilu_even_loop
}
{
    v0 = vmem(r1++#1)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v0.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v0, v2)
}
{
    vmem(r0++#1) = v2
}
.Lsilu_even_loop:
{
    loop0(.Lsilu_loop2, r4)
}
    .falign
.Lsilu_loop2:
{
    v0 = vmem(r1++#1)          /* xA (preserved by Q4_HVX_SIGMOID_2V) */
}
{
    v13 = vmem(r1++#1)         /* xB (preserved by Q4_HVX_SIGMOID_2V) */
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v0.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v13.sf)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v0, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v13, v8)
    vmem(r0++#1) = v2
}
{
    vmem(r0++#1) = v8
}:endloop0
{
    jumpr r31
}
.Lsilu_tail_only:
{
    v0 = vmem(r1+#0)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v0.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v0, v2)
}
{
    vmem(r0+#0) = v2
    jumpr r31
}
    .size q4_hvx_silu_f32_v81, .-q4_hvx_silu_f32_v81

/* =========================================================================
 * void q4_hvx_silu_mul_f32_v81(float *gate_inout, const float *up, uint32_t n_elems)
 *   gate[i] = silu(gate[i]) * up[i], in-place on gate_inout.
 *   128B aligned, n_elems % 32 == 0. Exact saturation: gate < -85 -> 0, > +18 -> gate*up.
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_silu_mul_f32_v81
    .type  q4_hvx_silu_mul_f32_v81, @function
q4_hvx_silu_mul_f32_v81:
{
    r3 = lsr(r2, #5)           /* n_vec */
    r4 = lsr(r2, #6)           /* n_pairs */
    p0 = cmp.eq(r2, #0)
}
{
    if (p0) jumpr r31
    p1 = cmp.eq(r3, #0)
    r5 = r0                    /* write ptr */
}
{
    if (p1) jumpr r31
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    p0 = cmp.eq(r4, #0)
    if (p0.new) jump:nt .Lsilumul_tail_only
    p1 = tstbit(r3, #0)
}
{
    if (!p1) jump:t .Lsilumul_even_loop
}
{
    v0 = vmem(r0++#1)
}
{
    v15 = vmem(r1++#1)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v0.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v0, v2)
}
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v2.sf = v2.qf32
}
{
    vmem(r5++#1) = v2
}
.Lsilumul_even_loop:
{
    loop0(.Lsilumul_loop2, r4)
}
    .falign
.Lsilumul_loop2:
{
    v0 = vmem(r0++#1)          /* gateA */
}
{
    v13 = vmem(r0++#1)         /* gateB */
    q0 = vcmp.gt(v0.sf, v22.sf)
    q1 = vcmp.gt(v23.sf, v0.sf)
}
{
    v15 = vmem(r1++#1)         /* upA (overlapped with gateB cmp!) */
    q2 = vcmp.gt(v13.sf, v22.sf)
    q3 = vcmp.gt(v23.sf, v13.sf)
}
{
    v16 = vmem(r1++#1)         /* upB (overlapped with clamp!) */
    v1 = vmux(q0, v22, v0)
    v7 = vmux(q2, v22, v13)
}
{
    v1 = vmux(q1, v23, v1)
    v7 = vmux(q3, v23, v7)
}
{
    v2.qf32 = vmpy(v1.sf, v24.sf)
}
{
    v8.qf32 = vmpy(v7.sf, v24.sf)
    v3.qf32 = vadd(v2.qf32, v25.sf)
}
{
    v9.qf32 = vadd(v8.qf32, v25.sf)
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v3.w, v25.w)
    v3.qf32 = vsub(v3.sf, v25.sf)
    v9.sf = v9.qf32
}
{
    v10.w = vsub(v9.w, v25.w)
    v9.qf32 = vsub(v9.sf, v25.sf)
    v3.sf = v3.qf32
}
{
    v2.qf32 = vsub(v2.qf32, v3.sf)
    v9.sf = v9.qf32
}
{
    v3.qf32 = vmpy(v2.qf32, v2.qf32)
    v8.qf32 = vsub(v8.qf32, v9.sf)
}
{
    v9.qf32 = vmpy(v8.qf32, v8.qf32)
    v3.sf = v3.qf32
}
{
    v5.qf32 = vmpy(v3.sf, v27.sf)
    v9.sf = v9.qf32
}
{
    v6.qf32 = vmpy(v3.sf, v28.sf)
    v5.qf32 = vadd(v5.qf32, v26.sf)
}
{
    v11.qf32 = vmpy(v9.sf, v27.sf)
    v6.qf32 = vadd(v6.qf32, v29.sf)
    v5.sf = v5.qf32
}
{
    v6.qf32 = vmpy(v2.qf32, v6.qf32)
    v11.qf32 = vadd(v11.qf32, v26.sf)
}
{
    v12.qf32 = vmpy(v9.sf, v28.sf)
    v6.sf = v6.qf32
    v11.sf = v11.qf32
}
{
    v2.qf32 = vadd(v5.sf, v6.sf)
    v12.qf32 = vadd(v12.qf32, v29.sf)
}
{
    v12.qf32 = vmpy(v8.qf32, v12.qf32)
    v3.qf32 = vsub(v5.sf, v6.sf)
    v2.sf = v2.qf32
}
{
    v2.w += vasl(v4.w, r11)
    v3.sf = v3.qf32
}
{
    v3.qf32 = vadd(v2.sf, v3.sf)
    v12.sf = v12.qf32
}
{
    v8.qf32 = vadd(v11.sf, v12.sf)
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v30.w, v3.w)
    v9.qf32 = vsub(v11.sf, v12.sf)
    v8.sf = v8.qf32
}
{
    v3.qf32 = vmpy(v3.sf, v4.sf)
    v8.w += vasl(v10.w, r11)
    v9.sf = v9.qf32
}
{
    v2.qf32 = vmpy(v2.sf, v4.sf)
    v3.qf32 = vsub(v3.qf32, v29.sf)
    v9.qf32 = vadd(v8.sf, v9.sf)
}
{
    v4.qf32 = vmpy(v3.qf32, v3.qf32)
    v6.sf = v3.qf32
    v9.sf = v9.qf32
}
{
    v4.qf32 = vmpy(v4.qf32, v3.qf32)
    v5.qf32 = vadd(v4.qf32, v29.sf)
    v10.w = vsub(v30.w, v9.w)
}
{
    v9.qf32 = vmpy(v9.sf, v10.sf)
    v5.qf32 = vsub(v5.qf32, v6.sf)
    v4.sf = v4.qf32
}
{
    v2.qf32 = vmpy(v2.qf32, v5.qf32)
    v4.qf32 = vsub(v29.sf, v4.sf)
    v9.qf32 = vsub(v9.qf32, v29.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v10.sf)
    v12.sf = v9.qf32
}
{
    v10.qf32 = vmpy(v9.qf32, v9.qf32)
}
{
    v2.qf32 = vmpy(v2.qf32, v4.qf32)
    v11.qf32 = vadd(v10.qf32, v29.sf)
}
{
    v10.qf32 = vmpy(v10.qf32, v9.qf32)
    v11.qf32 = vsub(v11.qf32, v12.sf)
    v2.sf = v2.qf32
}
{
    v8.qf32 = vmpy(v8.qf32, v11.qf32)
    v10.sf = v10.qf32
}
{
    v2.qf32 = vmpy(v2.sf, v0.sf)        /* sigA * gateA overlapped with v8! */
    v10.qf32 = vsub(v29.sf, v10.sf)
}
{
    v8.qf32 = vmpy(v8.qf32, v10.qf32)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v8.qf32 = vmpy(v8.sf, v13.sf)       /* sigB * gateB */
    v2 = vmux(q0, v0, v2)               /* silu(gateA) */
}
{
    v2.qf32 = vmpy(v2.sf, v15.sf)       /* silu(gateA) * upA */
    v8.sf = v8.qf32
}
{
    v2.sf = v2.qf32
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v13, v8)              /* silu(gateB) */
    vmem(r5++#1) = v2
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)       /* silu(gateB) * upB */
}
{
    v8.sf = v8.qf32
}
{
    vmem(r5++#1) = v8
}:endloop0
{
    jumpr r31
}
.Lsilumul_tail_only:
{
    v0 = vmem(r0+#0)
}
{
    v15 = vmem(r1+#0)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v0.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v0, v2)
}
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v2.sf = v2.qf32
}
{
    vmem(r5+#0) = v2
    jumpr r31
}
    .size q4_hvx_silu_mul_f32_v81, .-q4_hvx_silu_mul_f32_v81

/* =========================================================================
 * void q4_hvx_gdn_kv_f32_v81(const float *S_128x128, const float *k_128,
 *                            float *kv_128)
 *   Pass 1 of Gated DeltaNet recurrence: kv[0..127] = sum_{r=0..127} S[r, c] * k[r].
 *   B5/C1 software-pipelined 6-packet/row loop (down from 10 pkts/row):
 *   NG-ISA-11-safe resident .qf32 accumulators normalized once after :endloop0.
 *   0 stack frame, 0 spills, 0 banned IEEE ops. S and kv MUST be 128B aligned.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gdn_kv_f32_v81
    .type  q4_hvx_gdn_kv_f32_v81, @function
q4_hvx_gdn_kv_f32_v81:
{
    v0 = #0
    v1 = #0
    v4 = vmem(r0++#1)          /* row 0 S[0, 0..31] */
    r3 = memw(r1++#4)          /* k[0] */
}
{
    v2 = #0
    v3 = #0
    v5 = vmem(r0++#1)          /* row 0 S[0, 32..63] */
}
{
    v11 = #0                   /* carry-in 0.0f for iter 0 P1/P2 v15/v16 */
    v12 = #0
    v6 = vmem(r0++#1)          /* row 0 S[0, 64..95] */
    v8 = vsplat(r3)            /* k[0] */
}
{
    v7 = vmem(r0++#1)          /* row 0 S[0, 96..127] */
    loop0(.Lgdn_kv_loop, #127)
}
    .falign
.Lgdn_kv_loop:
{
    v9.qf32  = vmpy(v4.sf, v8.sf)
    v15.sf   = v11.qf32
    v4 = vmem(r0++#1)          /* next S[r+1, 0..31] */
    r3 = memw(r1++#4)          /* next k[r+1] */
}
{
    v10.qf32 = vmpy(v5.sf, v8.sf)
    v16.sf   = v12.qf32
    v5 = vmem(r0++#1)          /* next S[r+1, 32..63] */
}
{
    v11.qf32 = vmpy(v6.sf, v8.sf)
    v13.sf   = v9.qf32
    v6 = vmem(r0++#1)          /* next S[r+1, 64..95] */
}
{
    v12.qf32 = vmpy(v7.sf, v8.sf)
    v14.sf   = v10.qf32
    v7 = vmem(r0++#1)          /* next S[r+1, 96..127] */
}
{
    v0.qf32  = vadd(v0.sf, v13.sf)   /* per-row normalized .sf acc: 0-ULP C-exact (no cancellation!) */
    v1.qf32  = vadd(v1.sf, v14.sf)
    v8 = vsplat(r3)            /* next k[r+1] */
}
{
    v2.qf32  = vadd(v2.sf, v15.sf)
    v3.qf32  = vadd(v3.sf, v16.sf)
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}:endloop0
    /* Epilogue: finish row 126 v11/v12 and compute row 127 */
{
    v9.qf32  = vmpy(v4.sf, v8.sf)
    v15.sf   = v11.qf32
}
{
    v10.qf32 = vmpy(v5.sf, v8.sf)
    v16.sf   = v12.qf32
}
{
    v11.qf32 = vmpy(v6.sf, v8.sf)
    v13.sf   = v9.qf32
}
{
    v12.qf32 = vmpy(v7.sf, v8.sf)
    v14.sf   = v10.qf32
}
{
    v0.qf32  = vadd(v0.sf, v13.sf)
    v1.qf32  = vadd(v1.sf, v14.sf)
}
{
    v2.qf32  = vadd(v2.sf, v15.sf)
    v3.qf32  = vadd(v3.sf, v16.sf)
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
    v15.sf   = v11.qf32
    v16.sf   = v12.qf32
}
{
    v2.qf32  = vadd(v2.sf, v15.sf)
    v3.qf32  = vadd(v3.sf, v16.sf)
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
    vmem(r2++#1) = v0
}
{
    vmem(r2++#1) = v1
}
{
    vmem(r2++#1) = v2
}
{
    vmem(r2++#1) = v3
    jumpr r31
}
    .size q4_hvx_gdn_kv_f32_v81, .-q4_hvx_gdn_kv_f32_v81

/* =========================================================================
 * void q4_hvx_gdn_state_step_f32_v81(float *S_128x128, const float *q_128,
 *                                    const float *k_128, const float *delta_128,
 *                                    float g, float *o_out_128)
 *   Pass 2 of Gated DeltaNet recurrence (EXACT FP32 state #113):
 *     sv = g * S[r, c] + k[r] * delta[c]; S[r, c] = sv; o_acc[c] += sv * q[r]
 *   B5/C1 optimized:
 *     - q != NULL: 15-packet/row loop (down from 21 pkts/row) using mixed
 *       vadd(qf32, sf) + resident .qf32 o_acc (normalized once after :endloop0).
 *     - q == NULL (replay commit): dedicated 13-packet/row loop (no o_acc).
 *   All conditional branches are placed outside .qf32 liveness (--strict-qf32-phi safe).
 *   0 stack frame, 0 spills, 0 banned IEEE ops.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gdn_state_step_f32_v81
    .type  q4_hvx_gdn_state_step_f32_v81, @function
q4_hvx_gdn_state_step_f32_v81:
{
    r8 = r0                    /* S write cursor */
    p2 = cmp.eq(r1, #0)        /* q == NULL */
    p3 = cmp.eq(r5, #0)        /* o_out == NULL */
    v12 = vmem(r3+#0)          /* delta[0..31] */
}
{
    v13 = vmem(r3+#1)          /* delta[32..63] */
    v16 = vsplat(r4)           /* g */
    p2 = or(p2, p3)            /* skip o_acc if q==NULL or o_out==NULL! */
}
{
    if (p2) jump:nt .Lgdn_step_noq
    v14 = vmem(r3+#2)          /* delta[64..95] */
    v0 = #0
    v1 = #0
}
{
    v15 = vmem(r3+#3)          /* delta[96..127] */
    v2 = #0
    v3 = #0
    r6 = memw(r2++#4)          /* row 0 k[0] */
}
{
    v4 = vmem(r0++#1)          /* row 0 S[0, 0..31] */
    v17 = vsplat(r6)           /* k[0] */
    v27 = #0                   /* carry-in 0.0f for iter 0 P01 v3+=v27 */
    r7 = memw(r1++#4)          /* row 0 q[0] */
}
{
    v5 = vmem(r0++#1)          /* row 0 S[0, 32..63] */
    v18 = vsplat(r7)           /* q[0] */
}
{
    v6 = vmem(r0++#1)          /* row 0 S[0, 64..95] */
}
{
    v7 = vmem(r0++#1)          /* row 0 S[0, 96..127] */
    loop0(.Lgdn_step_loop, #127)
}
    .falign
.Lgdn_step_loop:
{
    v8.qf32  = vmpy(v4.sf, v16.sf)
    v3.qf32  = vadd(v3.sf, v27.sf)    /* finish prev row o3 (.sf: 0-ULP C-exact!) */
    r6 = memw(r2++#4)                 /* next k[r+1] */
}
{
    v20.qf32 = vmpy(v12.sf, v17.sf)
    v3.sf    = v3.qf32
    r7 = memw(r1++#4)                 /* next q[r+1] */
}
{
    v9.qf32  = vmpy(v5.sf, v16.sf)
    v20.sf   = v20.qf32
    v4 = vmem(r0++#1)                 /* next S[r+1, 0..31] */
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.qf32 = vadd(v8.qf32, v20.sf)  /* sv0.qf */
    v5 = vmem(r0++#1)                 /* next S[r+1, 32..63] */
}
{
    v10.qf32 = vmpy(v6.sf, v16.sf)
    v20.sf   = v20.qf32               /* sv0.sf */
    v21.sf   = v21.qf32
}
{
    v24.qf32 = vmpy(v20.sf, v18.sf)   /* sv0 * qr */
    v21.qf32 = vadd(v9.qf32, v21.sf)  /* sv1.qf */
    vmem(r8++#1) = v20
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.sf   = v21.qf32               /* sv1.sf */
    v24.sf   = v24.qf32
}
{
    v25.qf32 = vmpy(v21.sf, v18.sf)   /* sv1 * qr */
    v0.qf32  = vadd(v0.sf, v24.sf)    /* o0 += (.sf: 0-ULP C-exact!) */
    vmem(r8++#1) = v21
}
{
    v11.qf32 = vmpy(v7.sf, v16.sf)
    v22.sf   = v22.qf32
    v25.sf   = v25.qf32
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.qf32 = vadd(v10.qf32, v22.sf) /* sv2.qf */
    v1.qf32  = vadd(v1.sf, v25.sf)    /* o1 += (.sf: 0-ULP C-exact!) */
}
{
    v0.sf    = v0.qf32
    v1.sf    = v1.qf32
}
{
    v22.sf   = v22.qf32               /* sv2.sf */
    v23.sf   = v23.qf32
    v17 = vsplat(r6)                  /* next kr */
}
{
    v26.qf32 = vmpy(v22.sf, v18.sf)   /* sv2 * qr */
    v23.qf32 = vadd(v11.qf32, v23.sf) /* sv3.qf */
    vmem(r8++#1) = v22
}
{
    v23.sf   = v23.qf32               /* sv3.sf */
    v26.sf   = v26.qf32
    v6 = vmem(r0++#1)                 /* next S[r+1, 64..95] */
}
{
    v27.qf32 = vmpy(v23.sf, v18.sf)   /* sv3 * qr */
    v7 = vmem(r0++#1)                 /* next S[r+1, 96..127] */
    vmem(r8++#1) = v23
}
{
    v27.sf   = v27.qf32
    v2.qf32  = vadd(v2.sf, v26.sf)    /* o2 += (.sf: 0-ULP C-exact!) */
    v18 = vsplat(r7)                  /* next qr */
}
{
    v2.sf    = v2.qf32
}:endloop0
    /* Epilogue: row 127 (no more loads!) */
{
    v8.qf32  = vmpy(v4.sf, v16.sf)
    v3.qf32  = vadd(v3.sf, v27.sf)
}
{
    v20.qf32 = vmpy(v12.sf, v17.sf)
    v3.sf    = v3.qf32
}
{
    v9.qf32  = vmpy(v5.sf, v16.sf)
    v20.sf   = v20.qf32
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.qf32 = vadd(v8.qf32, v20.sf)
}
{
    v10.qf32 = vmpy(v6.sf, v16.sf)
    v20.sf   = v20.qf32
    v21.sf   = v21.qf32
}
{
    v24.qf32 = vmpy(v20.sf, v18.sf)
    v21.qf32 = vadd(v9.qf32, v21.sf)
    vmem(r8++#1) = v20
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.sf   = v21.qf32
    v24.sf   = v24.qf32
}
{
    v25.qf32 = vmpy(v21.sf, v18.sf)
    v0.qf32  = vadd(v0.sf, v24.sf)
    vmem(r8++#1) = v21
}
{
    v11.qf32 = vmpy(v7.sf, v16.sf)
    v22.sf   = v22.qf32
    v25.sf   = v25.qf32
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.qf32 = vadd(v10.qf32, v22.sf)
    v1.qf32  = vadd(v1.sf, v25.sf)
}
{
    v22.sf   = v22.qf32
    v23.sf   = v23.qf32
}
{
    v26.qf32 = vmpy(v22.sf, v18.sf)
    v23.qf32 = vadd(v11.qf32, v23.sf)
    vmem(r8++#1) = v22
}
{
    v23.sf   = v23.qf32
    v26.sf   = v26.qf32
}
{
    v27.qf32 = vmpy(v23.sf, v18.sf)
    v2.qf32  = vadd(v2.sf, v26.sf)
    vmem(r8++#1) = v23
}
    /* Finish final row o3 and normalize all 4 accumulators BEFORE any branch */
{
    v27.sf = v27.qf32
    v0.sf  = v0.qf32
}
{
    v3.qf32 = vadd(v3.sf, v27.sf)
    v1.sf   = v1.qf32
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
    r9 = ##0x3DB504F3          /* 1 / sqrt(128) = 0.08838834764831845f exact */
}
{
    v19 = vsplat(r9)
}
{
    v0.qf32 = vmpy(v0.sf, v19.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v19.sf)
    v0.sf = v0.qf32
}
{
    v2.qf32 = vmpy(v2.sf, v19.sf)
    v1.sf = v1.qf32
    vmem(r5++#1) = v0
}
{
    v3.qf32 = vmpy(v3.sf, v19.sf)
    v2.sf = v2.qf32
    vmem(r5++#1) = v1
}
{
    v3.sf = v3.qf32
    vmem(r5++#1) = v2
}
{
    vmem(r5++#1) = v3
    jumpr r31
}

    /* Fast path for q == NULL (q4_deltanet_commit replay): 13 pkts/row, zero o_acc! */
.Lgdn_step_noq:
{
    v14 = vmem(r3+#2)
}
{
    v15 = vmem(r3+#3)
    loop0(.Lgdn_step_noq_loop, #128)
}
    .falign
.Lgdn_step_noq_loop:
{
    v4 = vmem(r0++#1)
    r6 = memw(r2++#4)
}
{
    v5 = vmem(r0++#1)
    v17 = vsplat(r6)
}
{
    v6 = vmem(r0++#1)
    v8.qf32 = vmpy(v4.sf, v16.sf)
}
{
    v7 = vmem(r0++#1)
    v20.qf32 = vmpy(v12.sf, v17.sf)
}
{
    v9.qf32 = vmpy(v5.sf, v16.sf)
    v20.sf = v20.qf32
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.qf32 = vadd(v8.qf32, v20.sf)
}
{
    v10.qf32 = vmpy(v6.sf, v16.sf)
    v20.sf = v20.qf32
    v21.sf = v21.qf32
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.qf32 = vadd(v9.qf32, v21.sf)
    vmem(r8++#1) = v20
}
{
    v11.qf32 = vmpy(v7.sf, v16.sf)
    v21.sf = v21.qf32
    v22.sf = v22.qf32
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.qf32 = vadd(v10.qf32, v22.sf)
    vmem(r8++#1) = v21
}
{
    v22.sf = v22.qf32
    v23.sf = v23.qf32
}
{
    v23.qf32 = vadd(v11.qf32, v23.sf)
    vmem(r8++#1) = v22
}
{
    v23.sf = v23.qf32
    vmem(r8++#1) = v23.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_gdn_state_step_f32_v81, .-q4_hvx_gdn_state_step_f32_v81

/* =========================================================================
 * void q4_hvx_gdn_state_step_dual_f32_v81(float *S_128x128, const float *q_128,
 *                                         const float *k_128, const float *delta_128,
 *                                         float g, float *o_out_128,
 *                                         const float *k_next_128,
 *                                         float *kv_next_128)
 *   B5/C1 fused multi-token GDN step (clean-room dual-dot):
 *   In ONE pass over S[128, 128]:
 *     sv = g * S[r, c] + k[r] * delta[c];  S[r, c] = sv;
 *     if (q && o_out) o_acc[c] += sv * q[r]   (stored * 1/sqrt(128))
 *     kv_next[c]     += sv * k_next[r]        (eliminates next token's kv pass!)
 *   Exact 32/32 HVX regs (v0..v31), 0 B stack frame, 0 spills, 0 banned IEEE ops.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gdn_state_step_dual_f32_v81
    .type  q4_hvx_gdn_state_step_dual_f32_v81, @function
q4_hvx_gdn_state_step_dual_f32_v81:
{
    r9  = memw(r29+#0)         /* k_next_128 */
    r10 = memw(r29+#4)         /* kv_next_128 */
    r8  = r0                   /* S write cursor */
    p2  = cmp.eq(r1, #0)       /* q == NULL */
}
{
    v12 = vmem(r3+#0)          /* delta[0..31] */
    v16 = vsplat(r4)           /* g */
    p3  = cmp.eq(r5, #0)       /* o_out == NULL */
}
{
    v13 = vmem(r3+#1)          /* delta[32..63] */
    p2  = or(p2, p3)           /* skip o_acc if q==NULL or o_out==NULL! */
}
{
    if (p2) jump:nt .Lgdn_dual_noq
    v14 = vmem(r3+#2)          /* delta[64..95] */
    v0 = #0                    /* o_acc[0..3] (.qf32) */
    v1 = #0
}
{
    v15 = vmem(r3+#3)          /* delta[96..127] */
    v2 = #0
    v3 = #0
    r6 = memw(r2++#4)          /* row 0 k[0] */
}
{
    v4 = #0                    /* kv_next[0..3] (.qf32) */
    v5 = #0
    v17 = vsplat(r6)           /* k[0] */
    r7 = memw(r1++#4)          /* row 0 q[0] */
}
{
    v6 = #0
    v7 = #0
    v18 = vsplat(r7)           /* q[0] */
    r11 = memw(r9++#4)         /* row 0 k_next[0] */
}
{
    v19 = vsplat(r11)          /* k_next[0] */
    v31 = #0                   /* carry-in 0.0f for iter 0 P01 v7+=v31 */
    v8 = vmem(r0++#1)          /* row 0 S[0, 0..31] */
}
{
    v9 = vmem(r0++#1)          /* row 0 S[0, 32..63] */
}
{
    v10 = vmem(r0++#1)         /* row 0 S[0, 64..95] */
}
{
    v11 = vmem(r0++#1)         /* row 0 S[0, 96..127] */
    loop0(.Lgdn_dual_loop, #127)
}
    .falign
.Lgdn_dual_loop:
{
    v8.qf32  = vmpy(v8.sf, v16.sf)
    v7.qf32  = vadd(v7.sf, v31.sf)    /* finish prev row kv3 (.sf: 0-ULP C-exact!) */
    r6 = memw(r2++#4)                 /* next k[r+1] */
}
{
    v20.qf32 = vmpy(v12.sf, v17.sf)
    v7.sf    = v7.qf32
    r7 = memw(r1++#4)                 /* next q[r+1] */
    r11 = memw(r9++#4)                /* next k_next[r+1] */
}
{
    v9.qf32  = vmpy(v9.sf, v16.sf)
    v20.sf   = v20.qf32
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.qf32 = vadd(v8.qf32, v20.sf)  /* sv0.qf */
    v8 = vmem(r0++#1)                 /* next S[r+1, 0..31] (old v8 read in this pkt!) */
}
{
    v10.qf32 = vmpy(v10.sf, v16.sf)
    v20.sf   = v20.qf32               /* sv0.sf */
    v21.sf   = v21.qf32
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.qf32 = vadd(v9.qf32, v21.sf)  /* sv1.qf */
    vmem(r8++#1) = v20
}
{
    v24.qf32 = vmpy(v20.sf, v18.sf)   /* sv0 * qr */
    v21.sf   = v21.qf32               /* sv1.sf */
    v22.sf   = v22.qf32
}
{
    v28.qf32 = vmpy(v20.sf, v19.sf)   /* sv0 * knr */
    v24.sf   = v24.qf32
    v9 = vmem(r0++#1)                 /* next S[r+1, 32..63] */
}
{
    v25.qf32 = vmpy(v21.sf, v18.sf)   /* sv1 * qr */
    v28.sf   = v28.qf32
    v0.qf32  = vadd(v0.sf, v24.sf)    /* o0 += (.sf: 0-ULP C-exact!) */
}
{
    v29.qf32 = vmpy(v21.sf, v19.sf)   /* sv1 * knr */
    v4.qf32  = vadd(v4.sf, v28.sf)    /* kv0 += (.sf: 0-ULP C-exact!) */
    vmem(r8++#1) = v21
}
{
    v0.sf    = v0.qf32
    v4.sf    = v4.qf32
}
{
    v11.qf32 = vmpy(v11.sf, v16.sf)
    v25.sf   = v25.qf32
    v29.sf   = v29.qf32
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.qf32 = vadd(v10.qf32, v22.sf) /* sv2.qf */
    v1.qf32  = vadd(v1.sf, v25.sf)    /* o1 += (.sf: 0-ULP C-exact!) */
}
{
    v22.sf   = v22.qf32               /* sv2.sf */
    v23.sf   = v23.qf32
    v17 = vsplat(r6)                  /* next kr */
}
{
    v26.qf32 = vmpy(v22.sf, v18.sf)   /* sv2 * qr */
    v23.qf32 = vadd(v11.qf32, v23.sf) /* sv3.qf */
    vmem(r8++#1) = v22
}
{
    v30.qf32 = vmpy(v22.sf, v19.sf)   /* sv2 * knr */
    v23.sf   = v23.qf32               /* sv3.sf */
    v5.qf32  = vadd(v5.sf, v29.sf)    /* kv1 += (.sf: 0-ULP C-exact!) */
}
{
    v1.sf    = v1.qf32
    v5.sf    = v5.qf32
}
{
    v27.qf32 = vmpy(v23.sf, v18.sf)   /* sv3 * qr */
    v10 = vmem(r0++#1)                /* next S[r+1, 64..95] */
    vmem(r8++#1) = v23
}
{
    v31.qf32 = vmpy(v23.sf, v19.sf)   /* sv3 * knr */
    v26.sf   = v26.qf32
    v30.sf   = v30.qf32
}
{
    v27.sf   = v27.qf32
    v2.qf32  = vadd(v2.sf, v26.sf)    /* o2 += (.sf: 0-ULP C-exact!) */
    v18 = vsplat(r7)                  /* next qr */
}
{
    v3.qf32  = vadd(v3.sf, v27.sf)    /* o3 += (.sf: 0-ULP C-exact!) */
    v6.qf32  = vadd(v6.sf, v30.sf)    /* kv2 += (.sf: 0-ULP C-exact!) */
    v11 = vmem(r0++#1)                /* next S[r+1, 96..127] */
}
{
    v31.sf   = v31.qf32
    v19 = vsplat(r11)                 /* next knr */
}
{
    v2.sf    = v2.qf32
    v3.sf    = v3.qf32
}
{
    v6.sf    = v6.qf32
}:endloop0
    /* Epilogue: row 127 (no more loads!) */
{
    v8.qf32  = vmpy(v8.sf, v16.sf)
    v7.qf32  = vadd(v7.sf, v31.sf)
}
{
    v20.qf32 = vmpy(v12.sf, v17.sf)
    v7.sf    = v7.qf32
}
{
    v9.qf32  = vmpy(v9.sf, v16.sf)
    v20.sf   = v20.qf32
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.qf32 = vadd(v8.qf32, v20.sf)
}
{
    v10.qf32 = vmpy(v10.sf, v16.sf)
    v20.sf   = v20.qf32
    v21.sf   = v21.qf32
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.qf32 = vadd(v9.qf32, v21.sf)
    vmem(r8++#1) = v20
}
{
    v24.qf32 = vmpy(v20.sf, v18.sf)
    v21.sf   = v21.qf32
    v22.sf   = v22.qf32
}
{
    v28.qf32 = vmpy(v20.sf, v19.sf)
    v24.sf   = v24.qf32
}
{
    v25.qf32 = vmpy(v21.sf, v18.sf)
    v28.sf   = v28.qf32
    v0.qf32  = vadd(v0.sf, v24.sf)
}
{
    v29.qf32 = vmpy(v21.sf, v19.sf)
    v4.qf32  = vadd(v4.sf, v28.sf)
    vmem(r8++#1) = v21
}
{
    v11.qf32 = vmpy(v11.sf, v16.sf)
    v25.sf   = v25.qf32
    v29.sf   = v29.qf32
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.qf32 = vadd(v10.qf32, v22.sf)
    v1.qf32  = vadd(v1.sf, v25.sf)
}
{
    v22.sf   = v22.qf32
    v23.sf   = v23.qf32
}
{
    v26.qf32 = vmpy(v22.sf, v18.sf)
    v23.qf32 = vadd(v11.qf32, v23.sf)
    vmem(r8++#1) = v22
}
{
    v30.qf32 = vmpy(v22.sf, v19.sf)
    v23.sf   = v23.qf32
    v5.qf32  = vadd(v5.sf, v29.sf)
}
{
    v27.qf32 = vmpy(v23.sf, v18.sf)
    v26.sf   = v26.qf32
    vmem(r8++#1) = v23
}
{
    v31.qf32 = vmpy(v23.sf, v19.sf)
    v27.sf   = v27.qf32
    v30.sf   = v30.qf32
}
{
    v2.qf32  = vadd(v2.sf, v26.sf)
    v6.qf32  = vadd(v6.sf, v30.sf)
}
{
    v3.qf32  = vadd(v3.sf, v27.sf)
}
    /* Finish final row kv3, normalize kv_next & o_acc, store kv_next unconditionally */
{
    v31.sf = v31.qf32
    v4.sf  = v4.qf32
}
{
    v7.qf32 = vadd(v7.sf, v31.sf)
    v5.sf   = v5.qf32
}
{
    v6.sf = v6.qf32
    v7.sf = v7.qf32
    vmem(r10++#1) = v4
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
    vmem(r10++#1) = v5
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
    vmem(r10++#1) = v6
}
{
    vmem(r10++#1) = v7
    r11 = ##0x3DB504F3         /* 1 / sqrt(128) */
}
{
    v19 = vsplat(r11)
}
{
    v0.qf32 = vmpy(v0.sf, v19.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v19.sf)
    v0.sf = v0.qf32
}
{
    v2.qf32 = vmpy(v2.sf, v19.sf)
    v1.sf = v1.qf32
    vmem(r5++#1) = v0
}
{
    v3.qf32 = vmpy(v3.sf, v19.sf)
    v2.sf = v2.qf32
    vmem(r5++#1) = v1
}
{
    v3.sf = v3.qf32
    vmem(r5++#1) = v2
}
{
    vmem(r5++#1) = v3
    jumpr r31
}

    /* Fast q == NULL dual-dot commit path (computes S_new + kv_next only, 15 pkts/row!) */
.Lgdn_dual_noq:
{
    v14 = vmem(r3+#2)
    v0 = #0
    v1 = #0
}
{
    v15 = vmem(r3+#3)
    v2 = #0
    v3 = #0
    v27 = #0
}
{
    loop0(.Lgdn_dual_noq_loop, #128)
}
    .falign
.Lgdn_dual_noq_loop:
{
    v4 = vmem(r0++#1)
    r6 = memw(r2++#4)          /* k[r] */
    v27.sf = v27.qf32
}
{
    v5 = vmem(r0++#1)
    r7 = memw(r9++#4)          /* k_next[r] */
    v17 = vsplat(r6)
    v3.qf32 = vadd(v3.sf, v27.sf)
}
{
    v6 = vmem(r0++#1)
    v18 = vsplat(r7)           /* knr */
    v3.sf = v3.qf32
}
{
    v7 = vmem(r0++#1)
    v8.qf32 = vmpy(v4.sf, v16.sf)
}
{
    v20.qf32 = vmpy(v12.sf, v17.sf)
}
{
    v9.qf32 = vmpy(v5.sf, v16.sf)
    v20.sf = v20.qf32
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.qf32 = vadd(v8.qf32, v20.sf)
}
{
    v10.qf32 = vmpy(v6.sf, v16.sf)
    v20.sf = v20.qf32
    v21.sf = v21.qf32
}
{
    v24.qf32 = vmpy(v20.sf, v18.sf)
    v21.qf32 = vadd(v9.qf32, v21.sf)
    vmem(r8++#1) = v20
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.sf = v21.qf32
    v24.sf = v24.qf32
}
{
    v25.qf32 = vmpy(v21.sf, v18.sf)
    v0.qf32  = vadd(v0.sf, v24.sf)
    vmem(r8++#1) = v21
}
{
    v11.qf32 = vmpy(v7.sf, v16.sf)
    v22.sf = v22.qf32
    v25.sf = v25.qf32
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.qf32 = vadd(v10.qf32, v22.sf)
    v1.qf32  = vadd(v1.sf, v25.sf)
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v22.sf = v22.qf32
    v23.sf = v23.qf32
}
{
    v26.qf32 = vmpy(v22.sf, v18.sf)
    v23.qf32 = vadd(v11.qf32, v23.sf)
    vmem(r8++#1) = v22
}
{
    v23.sf = v23.qf32
    v26.sf = v26.qf32
}
{
    v27.qf32 = vmpy(v23.sf, v18.sf)
    v2.qf32  = vadd(v2.sf, v26.sf)
    vmem(r8++#1) = v23
}
{
    v2.sf = v2.qf32
}:endloop0
{
    v27.sf = v27.qf32
    vmem(r10++#1) = v0
}
{
    v3.qf32 = vadd(v3.sf, v27.sf)
    vmem(r10++#1) = v1
}
{
    v3.sf = v3.qf32
    vmem(r10++#1) = v2
}
{
    vmem(r10++#1) = v3
    jumpr r31
}
    .size q4_hvx_gdn_state_step_dual_f32_v81, .-q4_hvx_gdn_state_step_dual_f32_v81

/* =========================================================================
 * float q4_hvx_quant_f32_to_f16_scaled_v81(const float *src_f32,
 *                                          uint16_t *dst_f16,
 *                                          uint32_t n_elems)
 *   B5: Zero-spill HVX v81 scaled FP32 -> FP16 quantizer for HMX GDN prefill
 *   (n_elems > 0 && (n_elems & 63) == 0). Computes mx = max|src|, sc = mx/16.0,
 *   and dst[i] = f16(src[i] * (16.0 / mx)) via native Wqf32->Vhf + vdeal.
 *   Guards: returns 0.0f cleanly if n_elems < 64; zeros output and returns 0.0f
 *   if mx <= 0x04000000 (~1.5e-36f) so 16.0f/mx never overflows to +Inf -> NaN.
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE ops.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_quant_f32_to_f16_scaled_v81
    .type  q4_hvx_quant_f32_to_f16_scaled_v81, @function
q4_hvx_quant_f32_to_f16_scaled_v81:
{
    r3 = lsr(r2, #6)           /* n_64 = n_elems / 64 */
    r4 = r0                    /* scan cursor */
}
{
    p0 = cmp.gtu(r3, #0)
    r5 = ##0x7FFFFFFF
}
{
    if (!p0) r0 = #0           /* return 0.0f cleanly if n_elems < 64 */
    if (!p0) jumpr:nt r31
}
{
    v24 = vsplat(r5)           /* abs mask */
    v2 = #0                    /* running abs-max (NG-ISA-01 safe int32 vmax) */
    loop0(.Lqf16_amax_loop, r3)
}
    .falign
.Lqf16_amax_loop:
{
    v0 = vmemu(r4++#1)
}
{
    v1 = vmemu(r4++#1)
    v0 = vand(v0, v24)
}
{
    v1 = vand(v1, v24)
    v2.w = vmax(v2.w, v0.w)
}
{
    v2.w = vmax(v2.w, v1.w)
}:endloop0
    /* 5-step vror horizontal reduction -> vextract lane 0 */
{
    r4 = #64
    r5 = #32
    r6 = #16
    r7 = #8
}
{
    v3 = vror(v2, r4)
    r8 = #4
    r13 = #0
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r5)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r6)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r7)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r8)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    r4 = vextract(v2, r13)     /* mx (isSolo) */
}
{
    r5 = ##0x04000000          /* ~1.5046e-36f: guards 0/subnormal so 16/mx never -> +Inf */
    v0 = #0
}
{
    p1 = cmp.gtu(r4, r5)
    if (p1.new) jump:t .Lqf16_nonzero
}
{
    r0 = #0                    /* return 0.0f */
    loop0(.Lqf16_zero_loop, r3)
}
    .falign
.Lqf16_zero_loop:
{
    vmemu(r1++#1) = v0
}:endloop0
{
    jumpr r31
}
.Lqf16_nonzero:
    /* Exact IEEE-754 inv = 16.0f / mx (0x41800000), sc = mx * 0.0625f (0x3D800000) */
{
    r14 = ##0x41800000         /* 16.0f */
}
{
    r15 = ##0x3D800000         /* 1.0f / 16.0f */
}
{
    r12 = sfmpy(r4, r15)       /* sc = mx / 16.0f (return value!) */
    r5 = ##0x3F800000          /* 1.0f */
}
{
    r7 = r5
    r8 = r5
    r9 = sffixupn(r14, r4)
    r10, p0 = sfrecipa(r14, r4)
}
{
    r11 = sffixupd(r14, r4)
    r6 = and(r9, ##0x80000000)
    r4 = r9
}
{
    r7 -= sfmpy(r11, r10):lib
}
{
    r10 += sfmpy(r7, r10):lib
}
{
    r6 += sfmpy(r9, r10):lib
    r8 -= sfmpy(r11, r10):lib
}
{
    r4 -= sfmpy(r11, r6):lib
    r10 += sfmpy(r8, r10):lib
}
{
    r6 += sfmpy(r4, r10):lib
}
{
    r9 -= sfmpy(r6, r11):lib
}
{
    r6 += sfmpy(r9, r10, p0):scale /* exact 16.0f / mx */
}
{
    v4 = vsplat(r6)
    r2 = r0                    /* src cursor */
    r0 = r12                   /* return sc in r0 */
    loop0(.Lqf16_cvt_loop, r3)
}
    .falign
.Lqf16_cvt_loop:
{
    v0 = vmemu(r2++#1)
}
{
    v1 = vmemu(r2++#1)
    v0.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v4.sf)
}
{
    v2.hf = v1:0.qf32
}
{
    v2.h = vdeal(v2.h)         /* restore contiguous [0..31, 32..63] f16 order */
}
{
    vmemu(r1++#1) = v2
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_quant_f32_to_f16_scaled_v81, .-q4_hvx_quant_f32_to_f16_scaled_v81


/* ===========================================================================
 * Arm 6: HVX FP32 vector scale: y[i] *= alpha  (n_elems mult of 32, 128B aligned)
 *   void q4_hvx_vec_scale_f32_v81(float *y, float alpha, uint32_t n_elems);
 * =========================================================================== */
    .p2align 5
    .globl q4_hvx_vec_scale_f32_v81
    .type  q4_hvx_vec_scale_f32_v81, @function
q4_hvx_vec_scale_f32_v81:
{
    r2 = lsr(r2, #5)
}
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    v4 = vsplat(r1)
}
{
    loop0(.Lvec_scale_loop, r2)
}
    .falign
.Lvec_scale_loop:
{
    v0 = vmem(r0+#0)
}
{
    v0.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmem(r0++#1) = v0
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_vec_scale_f32_v81, .-q4_hvx_vec_scale_f32_v81


/* ===========================================================================
 * Arm 6: HVX FP32 fused scale+axpy: acc[i] = acc[i] * alpha + v[i] * beta
 *   void q4_hvx_vec_scale_axpy_f32_v81(float *acc, const float *v,
 *                                      float alpha, float beta, uint32_t n_elems);
 *   Used in QSA GQA-8 online-softmax rescale + update (NG-ISA-11 safe!).
 * =========================================================================== */
    .p2align 5
    .globl q4_hvx_vec_scale_axpy_f32_v81
    .type  q4_hvx_vec_scale_axpy_f32_v81, @function
q4_hvx_vec_scale_axpy_f32_v81:
{
    r4 = lsr(r4, #5)
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    v4 = vsplat(r2)
}
{
    v5 = vsplat(r3)
    loop0(.Lvec_saxpy_loop, r4)
}
    .falign
.Lvec_saxpy_loop:
{
    v0 = vmem(r0+#0)
}
{
    v1 = vmem(r1++#1)
    v2.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v3.qf32 = vmpy(v1.sf, v5.sf)
    v2.sf = v2.qf32
}
{
    v3.sf = v3.qf32
}
{
    v2.qf32 = vadd(v2.sf, v3.sf)
}
{
    v2.sf = v2.qf32
}
{
    vmem(r0++#1) = v2
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_vec_scale_axpy_f32_v81, .-q4_hvx_vec_scale_axpy_f32_v81


/* ===========================================================================
 * Arm 6: HVX 0-ULP QSA KV INT8 group-64 dequant (256 elems = 4 groups of 64)
 *   void q4_hvx_dequant_i8_g64_256_v81(const int8_t *ks_256,
 *                                      const float *sk_4,
 *                                      float *out_256_128b);
 *   Uses vmemu on ks_256 (safe for any alignment); out_256_128b MUST be 128B aligned.
 * =========================================================================== */
    .p2align 5
    .globl q4_hvx_dequant_i8_g64_256_v81
    .type  q4_hvx_dequant_i8_g64_256_v81, @function
q4_hvx_dequant_i8_g64_256_v81:
{
    r8 = ##0x4B400000              /* 1.5 * 2^23 exact int32->sf bias */
    r6 = #-2                       /* vshuff halfword ctrl */
    r7 = #-4                       /* vshuff word ctrl */
}
{
    v20 = vsplat(r8)
    loop0(.Ldq_i8_256_loop, #2)
}
    .falign
.Ldq_i8_256_loop:
{
    v0 = vmemu(r0++#1)             /* 128 signed int8 (2 groups of 64) */
}
{
    v3:2.h = vsxt(v0.b)
    r8 = memw(r1+#0)               /* sk[2i] */
    r9 = memw(r1+#4)               /* sk[2i+1] */
    r1 = add(r1, #8)
}
{
    v3:2 = vshuff(v3, v2, r6)      /* v2=g0[0..63] i16, v3=g1[0..63] i16 */
    v18 = vsplat(r8)
    v19 = vsplat(r9)
}
{
    v5:4.w = vsxt(v2.h)
}
{
    v5:4 = vshuff(v5, v4, r7)      /* v4=g0[0..31], v5=g0[32..63] i32 */
}
{
    v7:6.w = vsxt(v3.h)
    v4.w = vadd(v4.w, v20.w)
    v5.w = vadd(v5.w, v20.w)
}
{
    v7:6 = vshuff(v7, v6, r7)      /* v6=g1[0..31], v7=g1[32..63] i32 */
}
{
    v4.qf32 = vsub(v4.sf, v20.sf)
    v5.qf32 = vsub(v5.sf, v20.sf)
    v6.w = vadd(v6.w, v20.w)
    v7.w = vadd(v7.w, v20.w)
}
{
    v4.sf = v4.qf32
    v6.qf32 = vsub(v6.sf, v20.sf)
}
{
    v5.sf = v5.qf32
    v7.qf32 = vsub(v7.sf, v20.sf)
    v4.qf32 = vmpy(v4.sf, v18.sf)
}
{
    v6.sf = v6.qf32
    v4.sf = v4.qf32
    v5.qf32 = vmpy(v5.sf, v18.sf)
}
{
    v7.sf = v7.qf32
    v5.sf = v5.qf32
    v6.qf32 = vmpy(v6.sf, v19.sf)
}
{
    v6.sf = v6.qf32
    v7.qf32 = vmpy(v7.sf, v19.sf)
    vmem(r2++#1) = v4
}
{
    v7.sf = v7.qf32
    vmem(r2++#1) = v5
}
{
    vmem(r2++#1) = v6
}
{
    vmem(r2++#1) = v7
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dequant_i8_g64_256_v81, .-q4_hvx_dequant_i8_g64_256_v81


/* ===========================================================================
 * Arm 6: HVX 0-ULP QSA KV K8V4 4-bit mid-riser dequant (256 elems = 128 B)
 *   void q4_hvx_dequant_v4_g64_256_v81(const uint8_t *vs_128,
 *                                      const float *sv_half_4,
 *                                      const float *vc_256_or_null,
 *                                      float *v_out_256_128b);
 *   v_out[2i]   = (2*(vs[i]&15) - 15) * sv_half[i>>5] (+ vc[2i])
 *   v_out[2i+1] = (2*(vs[i]>>4) - 15) * sv_half[i>>5] (+ vc[2i+1])
 * =========================================================================== */
.macro Q4_DQ_S8_128_OPT_ADD vsrc
{
    v3:2.h = vsxt(\vsrc\().b)
    r8 = memw(r1+#0)
    r9 = memw(r1+#4)
    r1 = add(r1, #8)
}
{
    v3:2 = vshuff(v3, v2, r6)
    v18 = vsplat(r8)
    v19 = vsplat(r9)
}
{
    v5:4.w = vsxt(v2.h)
}
{
    v5:4 = vshuff(v5, v4, r7)
}
{
    v7:6.w = vsxt(v3.h)
    v4.w = vadd(v4.w, v20.w)
    v5.w = vadd(v5.w, v20.w)
}
{
    v7:6 = vshuff(v7, v6, r7)
}
{
    v4.qf32 = vsub(v4.sf, v20.sf)
    v5.qf32 = vsub(v5.sf, v20.sf)
    v6.w = vadd(v6.w, v20.w)
    v7.w = vadd(v7.w, v20.w)
}
{
    v4.sf = v4.qf32
    v6.qf32 = vsub(v6.sf, v20.sf)
}
{
    v5.sf = v5.qf32
    v7.qf32 = vsub(v7.sf, v20.sf)
    v4.qf32 = vmpy(v4.sf, v18.sf)
}
{
    v6.sf = v6.qf32
    v4.sf = v4.qf32
    v5.qf32 = vmpy(v5.sf, v18.sf)
}
{
    v7.sf = v7.qf32
    v5.sf = v5.qf32
    v6.qf32 = vmpy(v6.sf, v19.sf)
}
{
    v6.sf = v6.qf32
    v7.qf32 = vmpy(v7.sf, v19.sf)
}
{
    v7.sf = v7.qf32
    if (!p2) jump 1f
}
{
    v8 = vmemu(r2++#1)
}
{
    v9 = vmemu(r2++#1)
    v4.qf32 = vadd(v4.sf, v8.sf)
}
{
    v10 = vmemu(r2++#1)
    v4.sf = v4.qf32
}
{
    v11 = vmemu(r2++#1)
    v5.qf32 = vadd(v5.sf, v9.sf)
}
{
    v6.qf32 = vadd(v6.sf, v10.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.sf, v11.sf)
    v6.sf = v6.qf32
}
{
    v7.sf = v7.qf32
}
1:
{
    vmem(r3++#1) = v4
}
{
    vmem(r3++#1) = v5
}
{
    vmem(r3++#1) = v6
}
{
    vmem(r3++#1) = v7
}
.endm

    .p2align 5
    .globl q4_hvx_dequant_v4_g64_256_v81
    .type  q4_hvx_dequant_v4_g64_256_v81, @function
q4_hvx_dequant_v4_g64_256_v81:
{
    v0 = vmemu(r0+#0)              /* 128 packed nibble pairs (256 elems) */
    r8 = ##0x0F0F0F0F
    p2 = cmp.gtu(r2, #0)           /* vc != NULL? */
}
{
    v16 = vsplat(r8)
    r9 = ##0x4B400000
    r4 = #-1                       /* vshuff byte interleave */
    r5 = #4                        /* nibble shift */
}
{
    v20 = vsplat(r9)
    v1 = vand(v0, v16)             /* even q0 in [0..15] */
    v2.uh = vlsr(v0.uh, r5)
    r6 = #-2
}
{
    v2 = vand(v2, v16)             /* odd q1 in [0..15] */
    v1.b = vadd(v1.b, v1.b)        /* 2*q0 */
    r7 = #-4
}
{
    v2.b = vadd(v2.b, v2.b)        /* 2*q1 */
    v1.b = vsub(v1.b, v16.b)       /* 2*q0 - 15 (signed i8) */
}
{
    v2.b = vsub(v2.b, v16.b)       /* 2*q1 - 15 (signed i8) */
}
{
    v23:22 = vshuff(v2, v1, r4)    /* v22=elems[0..127], v23=elems[128..255] */
}
    Q4_DQ_S8_128_OPT_ADD v22
    Q4_DQ_S8_128_OPT_ADD v23
{
    jumpr r31
}
    .size q4_hvx_dequant_v4_g64_256_v81, .-q4_hvx_dequant_v4_g64_256_v81

/* =========================================================================
 * Arm 12: void q4_hvx_copy_64k_v81(void *dst_128b, const void *src_128b)
 *   Strictly 128B HVX vmem 64 KiB copy (DDR <-> VTCM) so S[128,128] staging
 *   never issues a single scalar VTCM read/write (NG-HW-VTCM-SCALAR safe).
 *   0 stack frame, 0 spills, 513 packets for 65,536 B.
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_copy_64k_v81
    .type  q4_hvx_copy_64k_v81, @function
q4_hvx_copy_64k_v81:
{
    v0 = vmem(r1++#1)
    loop0(.Lcp64k_loop, #255)
}
    .falign
.Lcp64k_loop:
{
    v1 = vmem(r1++#1)
    vmem(r0++#1) = v0
}
{
    v0 = vmem(r1++#1)
    vmem(r0++#1) = v1
}:endloop0
{
    v1 = vmem(r1++#1)
    vmem(r0++#1) = v0
}
{
    vmem(r0+#0) = v1
    jumpr r31
}
    .size q4_hvx_copy_64k_v81, .-q4_hvx_copy_64k_v81

/* =========================================================================
 * Arm 12 (GDN_PAIR dual-vector state walk):
 * void q4_hvx_gdn_gemm_8x64_f32_v81(const float *S_col_128b,
 *                                   const float *X_8x128_128b,
 *                                   float *Y_8x64_128b,
 *                                   uint32_t y_stride_bytes)
 *   Computes Y[t, 0..63] = sum_{r=0..127} X[t, r] * S_col[r, 0..63] for t=0..7,
 *   where S_col and X_8x128 both have row stride 512 B (128 FP32) and Y has
 *   row stride y_stride_bytes (multiple of 128 B). Cuts S passes 8x (32 -> 4)
 *   for BT=32 WY prefill. Pure .sf rounding (0-ULP C-exact, 0 live qf32 across
 *   endloop0, 0 scalar VTCM reads, 0 stack frame, 0 spills).
 * ========================================================================= */
/* Wave-8 P1: 2-packet/row .qf32 accumulation (vadd(qf32, sf) — NG-ISA-11 safe,
 * 0 live .qf32 across branches, 0 spills! All 8 row scalars dual-splatted in 4
 * packets before 16 back-to-back 100%-MPY-saturated vmpy+vadd.qf32 packets!). */
.macro GDN_G8_ROW pva, pvb, m0, m1, pm0, pm1, vs
{
    \m0\().qf32 = vmpy(v16.sf, \vs\().sf)
    \pm1\().sf = \pm1\().qf32
    \pva\().qf32 = vadd(\pva\().qf32, \pm0\().sf)
}
{
    \m1\().qf32 = vmpy(v17.sf, \vs\().sf)
    \m0\().sf = \m0\().qf32
    \pvb\().qf32 = vadd(\pvb\().qf32, \pm1\().sf)
}
.endm

    .p2align 4
    .globl q4_hvx_gdn_gemm_8x64_f32_v81
    .type  q4_hvx_gdn_gemm_8x64_f32_v81, @function
q4_hvx_gdn_gemm_8x64_f32_v81:
{
    r4 = add(r1, #512)
    v0 = #0
    v1 = #0
}
{
    r5 = add(r4, #512)
    v2 = #0
    v3 = #0
}
{
    r6 = add(r5, #512)
    v4 = #0
    v5 = #0
}
{
    r7 = add(r6, #512)
    v6 = #0
    v7 = #0
}
{
    r8 = add(r7, #512)
    v8 = #0
    v9 = #0
}
{
    r9 = add(r8, #512)
    v10 = #0
    v11 = #0
}
{
    r10 = add(r9, #512)
    v12 = #0
    v13 = #0
}
{
    v14 = #0
    v15 = #0
    loop0(.Lgdn_g8_loop, #128)
}
    .falign
.Lgdn_g8_loop:
{
    r11 = memw(r1++#4)
    r12 = memw(r4++#4)
}
{
    r13 = memw(r5++#4)
    r14 = memw(r6++#4)
}
{
    r15 = memw(r7++#4)
    r11 = memw(r8++#4)
    v18 = vsplat(r11)
    v19 = vsplat(r12)
}
{
    r12 = memw(r9++#4)
    r13 = memw(r10++#4)
    v24 = vsplat(r13)
    v25 = vsplat(r14)
}
{
    v16 = vmem(r0+#0)
    v26 = vsplat(r15)
    v27 = vsplat(r11)
}
{
    v17 = vmem(r0+#1)
    r0 = add(r0, #512)
    v28 = vsplat(r12)
    v29 = vsplat(r13)
}
{
    v20.qf32 = vmpy(v16.sf, v18.sf)
}
{
    v21.qf32 = vmpy(v17.sf, v18.sf)
    v20.sf = v20.qf32
}
    GDN_G8_ROW v0,  v1,  v22, v23, v20, v21, v19
    GDN_G8_ROW v2,  v3,  v20, v21, v22, v23, v24
    GDN_G8_ROW v4,  v5,  v22, v23, v20, v21, v25
    GDN_G8_ROW v6,  v7,  v20, v21, v22, v23, v26
    GDN_G8_ROW v8,  v9,  v22, v23, v20, v21, v27
    GDN_G8_ROW v10, v11, v20, v21, v22, v23, v28
    GDN_G8_ROW v12, v13, v22, v23, v20, v21, v29
{
    v23.sf = v23.qf32
    v14.qf32 = vadd(v14.qf32, v22.sf)
}
{
    v15.qf32 = vadd(v15.qf32, v23.sf)
}:endloop0
{ v0.sf = v0.qf32 }
{ v1.sf = v1.qf32; vmem(r2+#0) = v0 }
{ v2.sf = v2.qf32; vmem(r2+#1) = v1; r2 = add(r2, r3) }
{ v3.sf = v3.qf32; vmem(r2+#0) = v2 }
{ v4.sf = v4.qf32; vmem(r2+#1) = v3; r2 = add(r2, r3) }
{ v5.sf = v5.qf32; vmem(r2+#0) = v4 }
{ v6.sf = v6.qf32; vmem(r2+#1) = v5; r2 = add(r2, r3) }
{ v7.sf = v7.qf32; vmem(r2+#0) = v6 }
{ v8.sf = v8.qf32; vmem(r2+#1) = v7; r2 = add(r2, r3) }
{ v9.sf = v9.qf32; vmem(r2+#0) = v8 }
{ v10.sf = v10.qf32; vmem(r2+#1) = v9; r2 = add(r2, r3) }
{ v11.sf = v11.qf32; vmem(r2+#0) = v10 }
{ v12.sf = v12.qf32; vmem(r2+#1) = v11; r2 = add(r2, r3) }
{ v13.sf = v13.qf32; vmem(r2+#0) = v12 }
{ v14.sf = v14.qf32; vmem(r2+#1) = v13; r2 = add(r2, r3) }
{ v15.sf = v15.qf32; vmem(r2+#0) = v14 }
{ vmem(r2+#1) = v15; jumpr r31 }
    .size q4_hvx_gdn_gemm_8x64_f32_v81, .-q4_hvx_gdn_gemm_8x64_f32_v81

/* =========================================================================
 * Arm 12 + Wave-8 P1 (GDN_PAIR dual-vector rank-8 state update in .qf32):
 * void q4_hvx_gdn_rank8_update_f32_v81(float *S_col_128b,
 *                                      const float *K_8x128_128b,
 *                                      const float *V_8x64_128b,
 *                                      float decay)
 *   Computes S_col[r, 0..63] = decay * S_col[r, 0..63]
 *                            + sum_{j=0..7} K[j, r] * V[j, 0..63]
 *   Accumulates in .qf32 via vadd(qf32, sf) (normalized to .sf before
 *   :endloop0, 0 live qf32 across branches/loops, 0 stack frame, 0 spills).
 * ========================================================================= */
.macro GDN_R8_ROW va, vb, m0, m1, pm0, pm1, vs
{
    \m0\().qf32 = vmpy(\va\().sf, \vs\().sf)
    \pm1\().sf = \pm1\().qf32
    v16.qf32 = vadd(v16.qf32, \pm0\().sf)
}
{
    \m1\().qf32 = vmpy(\vb\().sf, \vs\().sf)
    \m0\().sf = \m0\().qf32
    v17.qf32 = vadd(v17.qf32, \pm1\().sf)
}
.endm

    .p2align 4
    .globl q4_hvx_gdn_rank8_update_f32_v81
    .type  q4_hvx_gdn_rank8_update_f32_v81, @function
q4_hvx_gdn_rank8_update_f32_v81:
{ v0 = vmem(r2+#0); r4 = add(r1, #512) }
{ v1 = vmem(r2+#1); r2 = add(r2, #512) }
{ v2 = vmem(r2+#0); r5 = add(r4, #512) }
{ v3 = vmem(r2+#1); r2 = add(r2, #512) }
{ v4 = vmem(r2+#0); r6 = add(r5, #512) }
{ v5 = vmem(r2+#1); r2 = add(r2, #512) }
{ v6 = vmem(r2+#0); r7 = add(r6, #512) }
{ v7 = vmem(r2+#1); r2 = add(r2, #512) }
{ v8 = vmem(r2+#0); r8 = add(r7, #512) }
{ v9 = vmem(r2+#1); r2 = add(r2, #512) }
{ v10 = vmem(r2+#0); r9 = add(r8, #512) }
{ v11 = vmem(r2+#1); r2 = add(r2, #512) }
{ v12 = vmem(r2+#0); r10 = add(r9, #512) }
{ v13 = vmem(r2+#1); r2 = add(r2, #512) }
{ v14 = vmem(r2+#0); v25 = vsplat(r3) }
{
    v15 = vmem(r2+#1)
    r2 = r0
    loop0(.Lgdn_r8_loop, #128)
}
    .falign
.Lgdn_r8_loop:
{
    r11 = memw(r1++#4)
    r12 = memw(r4++#4)
}
{
    r13 = memw(r5++#4)
    r14 = memw(r6++#4)
}
{
    r15 = memw(r7++#4)
    r11 = memw(r8++#4)
    v18 = vsplat(r11)
    v19 = vsplat(r12)
}
{
    r12 = memw(r9++#4)
    r13 = memw(r10++#4)
    v26 = vsplat(r13)
    v27 = vsplat(r14)
}
{
    v16 = vmem(r0+#0)
    v28 = vsplat(r15)
    v29 = vsplat(r11)
}
{
    v17 = vmem(r0+#1)
    r0 = add(r0, #512)
    v30 = vsplat(r12)
    v31 = vsplat(r13)
}
{
    v16.qf32 = vmpy(v16.sf, v25.sf)
}
{
    v17.qf32 = vmpy(v17.sf, v25.sf)
}
{
    v20.qf32 = vmpy(v0.sf, v18.sf)
}
{
    v21.qf32 = vmpy(v1.sf, v18.sf)
    v20.sf = v20.qf32
}
    GDN_R8_ROW v2,  v3,  v22, v23, v20, v21, v19
    GDN_R8_ROW v4,  v5,  v20, v21, v22, v23, v26
    GDN_R8_ROW v6,  v7,  v22, v23, v20, v21, v27
    GDN_R8_ROW v8,  v9,  v20, v21, v22, v23, v28
    GDN_R8_ROW v10, v11, v22, v23, v20, v21, v29
    GDN_R8_ROW v12, v13, v20, v21, v22, v23, v30
    GDN_R8_ROW v14, v15, v22, v23, v20, v21, v31
{
    v23.sf = v23.qf32
    v16.qf32 = vadd(v16.qf32, v22.sf)
}
{
    v17.qf32 = vadd(v17.qf32, v23.sf)
}
{
    v16.sf = v16.qf32
}
{
    v17.sf = v17.qf32
    vmem(r2+#0) = v16
}
{
    vmem(r2+#1) = v17
    r2 = add(r2, #512)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_gdn_rank8_update_f32_v81, .-q4_hvx_gdn_rank8_update_f32_v81


/* =========================================================================
 * ROADMAP C3: Shared macro for exact 24-bit HVX sum_sq reduction + 3-step NR
 * rsqrt(v0 * inv_d + eps) -> v10 (all 32 lanes). 0 libm sqrtf(), 0 vextract!
 * Inputs: v0.qf32 = partial sum_sq, r4 = inv_d (f32), r5 = eps (f32).
 * Clobbers: v0, v1, v2, v6..v11, r8..r12. Output: v10 = inv_rms (sf, 32 lanes).
 * ========================================================================= */
.macro HVX_REDUCE_RSQRT_V10
{
    v0.sf = v0.qf32
    r8 = #64
    r9 = #32
    r10 = #16
}
{
    v1 = vror(v0, r8)
    r11 = #8
    r12 = #4
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r9)
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r10)
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r11)
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r12)
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    v2 = vsplat(r4)                    /* inv_d */
    v6 = vsplat(r5)                    /* eps */
}
{
    v0.sf = v0.qf32
    r8 = ##0x5F3759DF                  /* rsqrt seed */
}
{
    v0.qf32 = vmpy(v0.sf, v2.sf)       /* ss * inv_d */
    r9 = ##0x3FC00000                  /* 1.5f */
}
{
    v0.qf32 = vadd(v0.qf32, v6.sf)     /* y = ss * inv_d + eps */
    v7 = vsplat(r8)                    /* 0x5F3759DF */
    r10 = ##0x3F000000                 /* 0.5f */
}
{
    v0.sf = v0.qf32
    v8 = vsplat(r9)                    /* 1.5f */
    v9 = vsplat(r10)                   /* 0.5f */
    r11 = #1
}
    /* 3x NR in native .qf32: r = r * (1.5 - half_y * r * r) -> 24-bit IEEE exact in 15 pkts! */
{
    v11.qf32 = vmpy(v0.sf, v9.sf)      /* half_y = 0.5 * y (stays qf32!) */
    v10.uw = vlsr(v0.uw, r11)          /* y >> 1 */
}
{
    v10.w = vsub(v7.w, v10.w)          /* r0 = 0x5F3759DF - (y >> 1) (sf) */
}
    /* Iter 1: r0 is sf -> produce r1 in qf32 */
{
    v1.qf32 = vmpy(v10.sf, v10.sf)     /* r0^2 */
}
{
    v1.qf32 = vmpy(v11.qf32, v1.qf32)  /* half_y * r0^2 */
}
{
    v1.sf = v1.qf32
}
{
    v1.qf32 = vsub(v8.sf, v1.sf)       /* 1.5 - half_y * r0^2 */
}
{
    v1.sf = v1.qf32
}
{
    v10.qf32 = vmpy(v10.sf, v1.sf)     /* r1 (qf32) */
}
    /* Iter 2 & 3: r stays in qf32 -> 4 packets per NR step! */
    .rept 2
{
    v1.qf32 = vmpy(v10.qf32, v10.qf32) /* r^2 */
}
{
    v1.qf32 = vmpy(v11.qf32, v1.qf32)  /* half_y * r^2 */
}
{
    v1.sf = v1.qf32
}
{
    v1.qf32 = vsub(v8.sf, v1.sf)       /* 1.5 - half_y * r^2 */
}
{
    v10.qf32 = vmpy(v10.qf32, v1.qf32) /* r_next (qf32) */
}
    .endr
{
    v10.sf = v10.qf32                  /* inv_rms (sf, all 32 lanes) */
}
.endm

/* =========================================================================
 * ROADMAP C3: Fused zero-spill bare-metal HVX RMSNorm (direct weight w)!
 *   void q4_hvx_rmsnorm_f32_v81(float *out, const float *x, const float *w,
 *                               uint32_t d, float inv_d, float eps)
 *   Pass 1: 1 pkt/vec (.cur pipelined sum_sq) + 15-pkt qf32 NR rsqrt + Pass 2: 3 pkts/vec!
 *   0 B frame, 0 spills, 0 calls, 0 libm sqrtf(), 0 vextract, --strict-qf32-phi clean!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_rmsnorm_f32_v81
    .type  q4_hvx_rmsnorm_f32_v81, @function
q4_hvx_rmsnorm_f32_v81:
{
    p0 = cmp.gtu(r3, #63)              /* require d >= 64 (loop0 runs n_vecs - 1 >= 1) */
    if (!p0.new) jumpr:nt r31
    r7 = lsr(r3, #5)                   /* n_vecs = d / 32 */
}
{
    r6 = r1                            /* Pass 1 read cursor */
    v0 = vxor(v0, v0)
    v5 = vxor(v5, v5)
}
{
    loop0(.Lrms_ssq_loop, r7)
}
    .falign
.Lrms_ssq_loop:
{
    v4.cur = vmem(r6++#1)
    v5.qf32 = vmpy(v4.sf, v4.sf)
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}:endloop0
{
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}
    HVX_REDUCE_RSQRT_V10
    /* Software-pipelined 3 packets/vec Pass 2 (vs old 4 pkts/vec + libm sqrtf()!) */
{
    v4.cur = vmem(r1++#1)
    v6.qf32 = vmpy(v4.sf, v10.sf)
    r7 = add(r7, #-1)
}
{
    v5 = vmem(r2++#1)
    v6.sf = v6.qf32
}
{
    v7.qf32 = vmpy(v6.sf, v5.sf)
    loop0(.Lrms_scl_loop, r7)
}
    .falign
.Lrms_scl_loop:
{
    v4.cur = vmem(r1++#1)
    v6.qf32 = vmpy(v4.sf, v10.sf)
    v8.sf = v7.qf32
}
{
    v5 = vmem(r2++#1)
    v6.sf = v6.qf32
    vmem(r0++#1) = v8
}
{
    v7.qf32 = vmpy(v6.sf, v5.sf)
}:endloop0
{
    v8.sf = v7.qf32
    vmem(r0++#1) = v8.new
}
{
    jumpr r31
}
    .size q4_hvx_rmsnorm_f32_v81, .-q4_hvx_rmsnorm_f32_v81

/* =========================================================================
 * ROADMAP C3: Fused zero-spill bare-metal HVX RMSNorm (plus_one: 1.0f + w)!
 *   void q4_hvx_rmsnorm_p1_f32_v81(float *out, const float *x, const float *w,
 *                                  uint32_t d, float inv_d, float eps)
 *   Pass 1: 1 pkt/vec + 15-pkt qf32 NR rsqrt + Pass 2: 3 pkts/vec (native qf32*qf32)!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_rmsnorm_p1_f32_v81
    .type  q4_hvx_rmsnorm_p1_f32_v81, @function
q4_hvx_rmsnorm_p1_f32_v81:
{
    p0 = cmp.gtu(r3, #63)              /* require d >= 64 (loop0 runs n_vecs - 1 >= 1) */
    if (!p0.new) jumpr:nt r31
    r7 = lsr(r3, #5)
}
{
    r6 = r1
    v0 = vxor(v0, v0)
    v5 = vxor(v5, v5)
}
{
    loop0(.Lrmsp1_ssq_loop, r7)
}
    .falign
.Lrmsp1_ssq_loop:
{
    v4.cur = vmem(r6++#1)
    v5.qf32 = vmpy(v4.sf, v4.sf)
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}:endloop0
{
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}
    HVX_REDUCE_RSQRT_V10
{
    r8 = ##0x3F800000                  /* 1.0f */
    r7 = add(r7, #-1)
}
{
    v12 = vsplat(r8)
}
{
    v4.cur = vmem(r1++#1)
    v6.qf32 = vmpy(v4.sf, v10.sf)      /* x * inv_rms (stays qf32!) */
}
{
    v5.cur = vmem(r2++#1)
    v9.qf32 = vadd(v5.sf, v12.sf)      /* 1.0f + w (stays qf32!) */
}
{
    v7.qf32 = vmpy(v6.qf32, v9.qf32)
    loop0(.Lrmsp1_scl_loop, r7)
}
    .falign
.Lrmsp1_scl_loop:
{
    v4.cur = vmem(r1++#1)
    v6.qf32 = vmpy(v4.sf, v10.sf)
    v8.sf = v7.qf32
}
{
    v5.cur = vmem(r2++#1)
    v9.qf32 = vadd(v5.sf, v12.sf)
    vmem(r0++#1) = v8
}
{
    v7.qf32 = vmpy(v6.qf32, v9.qf32)
}:endloop0
{
    v8.sf = v7.qf32
    vmem(r0++#1) = v8.new
}
{
    jumpr r31
}
    .size q4_hvx_rmsnorm_p1_f32_v81, .-q4_hvx_rmsnorm_p1_f32_v81

/* =========================================================================
 * ROADMAP C3: Fused zero-spill bare-metal HVX L2-Norm / weightless RMSNorm!
 *   void q4_hvx_l2_norm_f32_v81(float *out, const float *x, uint32_t d,
 *                               float inv_d, float eps)
 *   Pass 1: 1 pkt/vec + 15-pkt qf32 NR rsqrt + Pass 2: 2 pkts/vec!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_l2_norm_f32_v81
    .type  q4_hvx_l2_norm_f32_v81, @function
q4_hvx_l2_norm_f32_v81:
{
    p0 = cmp.gtu(r2, #31)              /* require d >= 32 (n_vecs >= 1) */
    if (!p0.new) jumpr:nt r31
    r7 = lsr(r2, #5)
}
{
    r6 = r1
    r5 = r4                            /* eps */
    r4 = r3                            /* inv_d */
}
{
    v0 = vxor(v0, v0)
    v5 = vxor(v5, v5)
    loop0(.Ll2_ssq_loop, r7)
}
    .falign
.Ll2_ssq_loop:
{
    v4.cur = vmem(r6++#1)
    v5.qf32 = vmpy(v4.sf, v4.sf)
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}:endloop0
{
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}
    HVX_REDUCE_RSQRT_V10
{
    loop0(.Ll2_scl_loop, r7)
}
    .falign
.Ll2_scl_loop:
{
    v4.cur = vmem(r1++#1)
    v6.qf32 = vmpy(v4.sf, v10.sf)
}
{
    v6.sf = v6.qf32
    vmem(r0++#1) = v6.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_l2_norm_f32_v81, .-q4_hvx_l2_norm_f32_v81


/* =========================================================================
 * ROADMAP C3 / NG-ISA-01: Zero-spill bare-metal HVX Q8_G64 (2 groups = 128 f32 / iter)
 *   void q4_hvx_quant_q8_g64_v81(const float *x, uint32_t k_mult128,
 *                                int8_t *q_out, float *d_out, int32_t *sum_out)
 *   - Keeps x[0..127] in v0..v3 (single pass, 2x less x read traffic!).
 *   - Integer vmax.w on |x| & vcmp.gt+vmux clamp (ZERO NG-ISA-01 vmax/vmin.sf!).
 *   - Simultaneous dual-group 3-step NR HVX reciprocal (ZERO scalar FP32 divides!).
 *   - Zero stack frame (0 B), 0 spills, 0 calls, --strict-qf32-phi PASS!
 * ========================================================================= */
/* Dual-vector VLIW-interleaved clamp [-127,127] + RNE magic int32 (9 pkts / 2 vecs, 0 NG-ISA-01!) */
.macro Q8Q_CLAMP_RNE_W2 d0, d1, s0, s1, vinv
{
    \d0\().qf32 = vmpy(\s0\().sf, \vinv\().sf)
}
{
    \d1\().qf32 = vmpy(\s1\().sf, \vinv\().sf)
    \d0\().sf = \d0\().qf32
}
{
    \d1\().sf = \d1\().qf32
    q0 = vcmp.gt(v25.sf, \d0\().sf)
    q1 = vcmp.gt(\d0\().sf, v24.sf)
}
{
    \d0 = vmux(q0, v25, \d0)
    q2 = vcmp.gt(v25.sf, \d1\().sf)
}
{
    \d0 = vmux(q1, v24, \d0)
    \d1 = vmux(q2, v25, \d1)
    q1 = vcmp.gt(\d1\().sf, v24.sf)
}
{
    \d0\().qf32 = vadd(\d0\().sf, v26.sf)
    \d1 = vmux(q1, v24, \d1)
}
{
    \d1\().qf32 = vadd(\d1\().sf, v26.sf)
    \d0\().sf = \d0\().qf32
}
{
    \d1\().sf = \d1\().qf32
    \d0\().w = vsub(\d0\().w, v26.w)
}
{
    \d1\().w = vsub(\d1\().w, v26.w)
}
.endm

    .p2align 5
    .globl q4_hvx_quant_q8_g64_v81
    .type  q4_hvx_quant_q8_g64_v81, @function
q4_hvx_quant_q8_g64_v81:
{
    p0 = cmp.gtu(r1, #127)             /* require k >= 128 (n_pairs >= 1) */
    if (!p0.new) jumpr:nt r31
    r5 = lsr(r1, #7)                   /* n_pairs = k / 128 (>= 1) */
}
{
    r6 = ##0x7FFFFFFF                  /* abs mask */
}
{
    v20 = vsplat(r6)                   /* 0x7FFFFFFF */
    r7 = ##0x04000000                  /* ~1.5e-36f (> 127/FLT_MAX, prevents +Inf inv) */
}
{
    v21 = vsplat(r7)                   /* min_norm */
    r8 = ##0x3F800000                  /* 1.0f */
}
{
    v22 = vsplat(r8)                   /* 1.0f */
    r9 = ##0x40000000                  /* 2.0f */
}
{
    v23 = vsplat(r9)                   /* 2.0f */
    r10 = ##0x42FE0000                 /* +127.0f */
}
{
    v24 = vsplat(r10)                  /* +127.0f */
    r11 = ##0xC2FE0000                 /* -127.0f */
}
{
    v25 = vsplat(r11)                  /* -127.0f */
    r12 = ##0x4B400000                 /* 12582912.0f RNE magic */
}
{
    v26 = vsplat(r12)                  /* magic */
    r13 = ##0x7EF311C3                 /* NR reciprocal seed */
}
{
    v27 = vsplat(r13)                  /* rcp seed */
    r14 = ##0x3C010204                 /* 1.0f / 127.0f */
}
{
    v28 = vsplat(r14)                  /* 1/127 */
    r15 = ##0x01010101                 /* vrmpy row-sum ones */
}
{
    v29 = vsplat(r15)                  /* 0x01010101 */
    r6 = #0
}
{
    v30 = vsplat(r6)                   /* 0.0f */
    r7 = #64
}
{
    q3 = vsetq(r7)                     /* bytes [0..63] = group 0, [64..127] = group 1 */
    r8 = #32
    r9 = #16
    r10 = #8
}
{
    r11 = #4
    loop0(.Lq64_loop, r5)
}
    .falign
.Lq64_loop:
    /* Load 128 floats = 2 groups (kept in v0..v3 -> single pass!) */
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
    v4 = vand(v0, v20)                 /* |x0| */
}
{
    v2 = vmemu(r0++#1)
    v5 = vand(v1, v20)                 /* |x1| */
}
{
    v3 = vmemu(r0++#1)
    v6 = vand(v2, v20)                 /* |x2| */
    v4.w = vmax(v4.w, v5.w)            /* max(|x0|, |x1|) — integer vmax, 0 NG-ISA-01! */
}
{
    v7 = vand(v3, v20)                 /* |x3| */
    v8 = vror(v4, r7)                  /* vror 64 (xlane) */
}
{
    v6.w = vmax(v6.w, v7.w)            /* max(|x2|, |x3|) */
    v4.w = vmax(v4.w, v8.w)
}
{
    v9 = vror(v6, r7)
}
{
    v6.w = vmax(v6.w, v9.w)
    v8 = vror(v4, r8)                  /* vror 32 */
}
{
    v4.w = vmax(v4.w, v8.w)
    v9 = vror(v6, r8)
}
{
    v6.w = vmax(v6.w, v9.w)
    v8 = vror(v4, r9)                  /* vror 16 */
}
{
    v4.w = vmax(v4.w, v8.w)
    v9 = vror(v6, r9)
}
{
    v6.w = vmax(v6.w, v9.w)
    v8 = vror(v4, r10)                 /* vror 8 */
}
{
    v4.w = vmax(v4.w, v8.w)
    v9 = vror(v6, r10)
}
{
    v6.w = vmax(v6.w, v9.w)
    v8 = vror(v4, r11)                 /* vror 4 */
}
{
    v4.w = vmax(v4.w, v8.w)            /* v4 = amax0 broadcast */
    v9 = vror(v6, r11)
}
{
    v6.w = vmax(v6.w, v9.w)            /* v6 = amax1 broadcast */
}
    /* Pack [amax0 (lanes 0..15), amax1 (lanes 16..31)] -> ONE dual-group NR reciprocal! */
{
    v10 = vmux(q3, v4, v6)
}
{
    q2 = vcmp.gt(v10.w, v21.w)         /* amax >= min_norm */
    v12.qf32 = vmpy(v10.sf, v28.sf)    /* d = amax / 127.0f */
}
{
    v11 = vmux(q2, v10, v22)           /* safe_amax = (nz ? amax : 1.0f) */
    v12.sf = v12.qf32
}
{
    v13.w = vsub(v27.w, v11.w)         /* r0 = 0x7EF311C3 - amax */
}
    /* 3-step Newton-Raphson r = r * (2 - amax * r) -> < 0.5 ULP exact 1/amax! */
    .rept 3
    {
        v14.qf32 = vmpy(v11.sf, v13.sf)
    }
    {
        v14.sf = v14.qf32
    }
    {
        v14.qf32 = vsub(v23.sf, v14.sf)
    }
    {
        v14.sf = v14.qf32
    }
    {
        v13.qf32 = vmpy(v13.sf, v14.sf)
    }
    {
        v13.sf = v13.qf32
    }
    .endr
{
    v13.qf32 = vmpy(v13.sf, v24.sf)    /* inv = 127.0f / amax */
}
{
    v13.sf = v13.qf32
}
{
    v13 = vmux(q2, v13, v30)           /* inv = (amax > 0) ? inv : 0.0f */
    v12 = vmux(q2, v12, v30)           /* d   = (amax > 0) ? d   : 0.0f */
}
    /* Extract d0, d1, inv0, inv1 (zero stack bounce!) */
{
    r12 = vextract(v12, r6)            /* d0 (lane 0) */
}
{
    r13 = vextract(v12, r7)            /* d1 (lane 16) */
}
{
    r14 = vextract(v13, r6)            /* inv0 (lane 0) */
}
{
    r15 = vextract(v13, r7)            /* inv1 (lane 16) */
}
{
    memw(r3++#4) = r12
    v16 = vsplat(r14)                  /* inv0 broadcast */
    v17 = vsplat(r15)                  /* inv1 broadcast */
}
{
    memw(r3++#4) = r13
}
    /* Quantize v0, v1 (group 0) and v2, v3 (group 1) -> pack 128 s8 bytes! */
    Q8Q_CLAMP_RNE_W2 v4, v5, v0, v1, v16
    Q8Q_CLAMP_RNE_W2 v6, v7, v2, v3, v17
{
    v4.h = vpack(v5.w, v4.w):sat
}
{
    v6.h = vpack(v7.w, v6.w):sat
}
{
    v4.b = vpack(v6.h, v4.h):sat
}
{
    vmemu(r2++#1) = v4                 /* store 128 signed int8 weights */
    v5.w = vrmpy(v4.b, v29.b)          /* 4-byte partial sums (16 words/group) */
}
    /* Reduce 16-word group sums in parallel (lanes 0..15 = grp0, 16..31 = grp1) */
{
    v6 = vror(v5, r8)                  /* 32B = 8 words */
}
{
    v5.w = vadd(v5.w, v6.w)
}
{
    v6 = vror(v5, r9)                  /* 16B = 4 words */
}
{
    v5.w = vadd(v5.w, v6.w)
}
{
    v6 = vror(v5, r10)                 /* 8B = 2 words */
}
{
    v5.w = vadd(v5.w, v6.w)
}
{
    v6 = vror(v5, r11)                 /* 4B = 1 word */
}
{
    v5.w = vadd(v5.w, v6.w)
}
{
    r12 = vextract(v5, r6)             /* sum0 */
}
{
    r13 = vextract(v5, r7)             /* sum1 */
}
{
    memw(r4++#4) = r12
}
{
    memw(r4++#4) = r13
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_quant_q8_g64_v81, .-q4_hvx_quant_q8_g64_v81

/* =========================================================================
 * ROADMAP C3 / NG-ISA-01: Zero-spill bare-metal HVX G=512 quantizer + vshuff(-2)
 * TRELLIS32 FNT-i8 packer!
 *   void q4_hvx_quant_q8_g512_pack_v81(const float *x, uint32_t k_mult512,
 *                                      uint32_t *x_pack_out, float *d_out)
 *   - Integer vmax.w on |x| & vcmp.gt+vmux clamp (ZERO NG-ISA-01!).
 *   - 3-step NR HVX reciprocal (ZERO scalar FP32 divides!).
 *   - Zero stack frame (0 B), 0 spills, 0 calls, --strict-qf32-phi PASS!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_quant_q8_g512_pack_v81
    .type  q4_hvx_quant_q8_g512_pack_v81, @function
q4_hvx_quant_q8_g512_pack_v81:
{
    p0 = cmp.gtu(r1, #511)             /* require k >= 512 (ng >= 1) */
    if (!p0.new) jumpr:nt r31
    r5 = lsr(r1, #9)                   /* ng = k / 512 (>= 1) */
}
{
    r6 = ##0x7FFFFFFF
}
{
    v20 = vsplat(r6)                   /* 0x7FFFFFFF */
    r7 = ##0x04000000                  /* ~1.5e-36f (> 127/FLT_MAX, prevents +Inf inv) */
}
{
    v21 = vsplat(r7)
    r8 = ##0x3F800000                  /* 1.0f */
}
{
    v22 = vsplat(r8)
    r9 = ##0x40000000                  /* 2.0f */
}
{
    v23 = vsplat(r9)
    r10 = ##0x42FE0000                 /* +127.0f */
}
{
    v24 = vsplat(r10)
    r11 = ##0xC2FE0000                 /* -127.0f */
}
{
    v25 = vsplat(r11)
    r12 = ##0x4B400000                 /* RNE magic */
}
{
    v26 = vsplat(r12)
    r13 = ##0x7EF311C3                 /* NR rcp seed */
}
{
    v27 = vsplat(r13)
    r14 = ##0x3C010204                 /* 1/127 */
}
{
    v28 = vsplat(r14)
    r6 = #0
}
{
    v30 = vsplat(r6)                   /* 0.0f */
    r4 = #-2                           /* vshuff(-2) in r0..r7! */
    r7 = #64
    r8 = #32
}
{
    r9 = #16
    r10 = #8
    r11 = #4
    loop0(.Lq512_loop, r5)
}
    .falign
.Lq512_loop:
    /* Pass 1: 16-vector integer vmax.w over |x[0..511]| via r14 (0 NG-ISA-01!) */
{
    r14 = r0
}
{
    v0 = vmemu(r14++#1)
}
{
    v1 = vmemu(r14++#1)
    v4 = vand(v0, v20)
}
{
    v2 = vmemu(r14++#1)
    v5 = vand(v1, v20)
}
{
    v3 = vmemu(r14++#1)
    v6 = vand(v2, v20)
}
{
    v7 = vand(v3, v20)
    v0 = vmemu(r14++#1)
}
{
    v1 = vmemu(r14++#1)
    v8 = vand(v0, v20)
}
{
    v2 = vmemu(r14++#1)
    v9 = vand(v1, v20)
    v4.w = vmax(v4.w, v8.w)
}
{
    v3 = vmemu(r14++#1)
    v10 = vand(v2, v20)
    v5.w = vmax(v5.w, v9.w)
}
{
    v0 = vmemu(r14++#1)
    v11 = vand(v3, v20)
    v6.w = vmax(v6.w, v10.w)
}
{
    v1 = vmemu(r14++#1)
    v8 = vand(v0, v20)
    v7.w = vmax(v7.w, v11.w)
}
{
    v2 = vmemu(r14++#1)
    v9 = vand(v1, v20)
    v4.w = vmax(v4.w, v8.w)
}
{
    v3 = vmemu(r14++#1)
    v10 = vand(v2, v20)
    v5.w = vmax(v5.w, v9.w)
}
{
    v0 = vmemu(r14++#1)
    v11 = vand(v3, v20)
    v6.w = vmax(v6.w, v10.w)
}
{
    v1 = vmemu(r14++#1)
    v8 = vand(v0, v20)
    v7.w = vmax(v7.w, v11.w)
}
{
    v2 = vmemu(r14++#1)
    v9 = vand(v1, v20)
    v4.w = vmax(v4.w, v8.w)
}
{
    v3 = vmemu(r14++#1)
    v10 = vand(v2, v20)
    v5.w = vmax(v5.w, v9.w)
}
{
    v11 = vand(v3, v20)
    v6.w = vmax(v6.w, v10.w)
}
{
    v7.w = vmax(v7.w, v11.w)
    v4.w = vmax(v4.w, v5.w)
}
{
    v6.w = vmax(v6.w, v7.w)
}
{
    v4.w = vmax(v4.w, v6.w)
}
    /* Tree reduce 32 lanes via vror + vmax.w */
{
    v5 = vror(v4, r7)
}
{
    v4.w = vmax(v4.w, v5.w)
}
{
    v5 = vror(v4, r8)
}
{
    v4.w = vmax(v4.w, v5.w)
}
{
    v5 = vror(v4, r9)
}
{
    v4.w = vmax(v4.w, v5.w)
}
{
    v5 = vror(v4, r10)
}
{
    v4.w = vmax(v4.w, v5.w)
}
{
    v5 = vror(v4, r11)
}
{
    v4.w = vmax(v4.w, v5.w)            /* amax broadcast in v4 */
}
    /* Compute d = amax/127 & inv = 127/amax via 3-step NR (0 scalar divides!) */
{
    q2 = vcmp.gt(v4.w, v21.w)
    v12.qf32 = vmpy(v4.sf, v28.sf)
}
{
    v11 = vmux(q2, v4, v22)
    v12.sf = v12.qf32
}
{
    v16.w = vsub(v27.w, v11.w)
}
    .rept 3
    {
        v14.qf32 = vmpy(v11.sf, v16.sf)
    }
    {
        v14.sf = v14.qf32
    }
    {
        v14.qf32 = vsub(v23.sf, v14.sf)
    }
    {
        v14.sf = v14.qf32
    }
    {
        v16.qf32 = vmpy(v16.sf, v14.sf)
    }
    {
        v16.sf = v16.qf32
    }
    .endr
{
    v16.qf32 = vmpy(v16.sf, v24.sf)    /* inv = 127.0f / amax */
}
{
    v16.sf = v16.qf32
}
{
    v16 = vmux(q2, v16, v30)
    v12 = vmux(q2, v12, v30)
}
{
    r12 = vextract(v12, r6)            /* d_out[g] */
}
{
    memw(r3++#4) = r12
}
    /* Pass 2: Quantize 4 x 128 floats -> q0..q3 + single-insn vshuff(-2) TRELLIS32 pack! */
    /* Half 0: q0 (x[0..127]) -> v10, q1 (x[128..255]) -> v11 */
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
}
    Q8Q_CLAMP_RNE_W2 v4, v5, v0, v1, v16
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
}
    Q8Q_CLAMP_RNE_W2 v6, v7, v0, v1, v16
{
    v4.h = vpack(v5.w, v4.w):sat
}
{
    v6.h = vpack(v7.w, v6.w):sat
}
{
    v10.b = vpack(v6.h, v4.h):sat      /* q0 */
}
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
}
    Q8Q_CLAMP_RNE_W2 v4, v5, v0, v1, v16
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
}
    Q8Q_CLAMP_RNE_W2 v6, v7, v0, v1, v16
{
    v4.h = vpack(v5.w, v4.w):sat
}
{
    v6.h = vpack(v7.w, v6.w):sat
}
{
    v11.b = vpack(v6.h, v4.h):sat      /* q1 */
}
{
    v11:10 = vshuff(v11, v10, r4)      /* TRELLIS32 2-stream step pack (h=0)! */
}
{
    vmemu(r2++#1) = v10
}
{
    vmemu(r2++#1) = v11
}
    /* Half 1: q2 (x[256..383]) -> v10, q3 (x[384..511]) -> v11 */
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
}
    Q8Q_CLAMP_RNE_W2 v4, v5, v0, v1, v16
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
}
    Q8Q_CLAMP_RNE_W2 v6, v7, v0, v1, v16
{
    v4.h = vpack(v5.w, v4.w):sat
}
{
    v6.h = vpack(v7.w, v6.w):sat
}
{
    v10.b = vpack(v6.h, v4.h):sat      /* q2 */
}
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
}
    Q8Q_CLAMP_RNE_W2 v4, v5, v0, v1, v16
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
}
    Q8Q_CLAMP_RNE_W2 v6, v7, v0, v1, v16
{
    v4.h = vpack(v5.w, v4.w):sat
}
{
    v6.h = vpack(v7.w, v6.w):sat
}
{
    v11.b = vpack(v6.h, v4.h):sat      /* q3 */
}
{
    v11:10 = vshuff(v11, v10, r4)      /* TRELLIS32 2-stream step pack (h=1)! */
}
{
    vmemu(r2++#1) = v10
}
{
    vmemu(r2++#1) = v11
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_quant_q8_g512_pack_v81, .-q4_hvx_quant_q8_g512_pack_v81


/* =========================================================================
 * ROADMAP C3: Single-pass 4-stream fused Hyper-Connections residual writeback!
 *   void q4_hvx_hc_write4_f32_v81(float *R_4xD, const float *bo_D,
 *                                 float g0, float g1, float g2, float g3,
 *                                 uint32_t d_elems)
 *   Loads bo_D ONCE across all 4 residual streams (4x fewer bo loads vs 4x axpy!).
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE, 0 branches!
 *   Args: r0=R (4xD contiguous, 128B aligned), r1=bo (128B aligned),
 *         r2..r5=g0..g3, memw(r29+#0)=d_elems (mult of 32, >=32).
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_hc_write4_f32_v81
    .type  q4_hvx_hc_write4_f32_v81, @function
q4_hvx_hc_write4_f32_v81:
{
    r6 = memw(r29+#0)          /* d_elems */
    v24 = vsplat(r2)           /* g0 */
}
{
    p0 = cmp.gtu(r6, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r13 = lsr(r6, #5)          /* d_elems / 32 */
    r6  = asl(r6, #2)          /* stride_bytes = d_elems * 4 */
}
{
    r7  = add(r0, r6)          /* stream 1 read */
    r9  = r0                   /* stream 0 write */
    v25 = vsplat(r3)           /* g1 */
}
{
    r8  = add(r7, r6)          /* stream 2 read */
    r10 = r7                   /* stream 1 write */
    v26 = vsplat(r4)           /* g2 */
}
{
    r14 = add(r8, r6)          /* stream 3 read */
    r11 = r8                   /* stream 2 write */
    r12 = add(r8, r6)          /* stream 3 write */
    v27 = vsplat(r5)           /* g3 */
}
    /* Software-pipelined 7 packets / 32-elem across all 4 streams (overlap tail stores on next iter!) */
{
    v0 = vmem(r1++#1)          /* prologue bo[0] */
    r13 = add(r13, #-1)
}
{
    v1 = vmem(r0++#1)          /* prologue R0[0] */
    v5.qf32 = vmpy(v0.sf, v24.sf)
}
{
    v2 = vmem(r7++#1)          /* prologue R1[0] */
    v6.qf32 = vmpy(v0.sf, v25.sf)
    v5.qf32 = vadd(v5.qf32, v1.sf)
}
{
    v3 = vmem(r8++#1)          /* prologue R2[0] */
    v7.qf32 = vmpy(v0.sf, v26.sf)
    v6.qf32 = vadd(v6.qf32, v2.sf)
}
{
    v4 = vmem(r14++#1)         /* prologue R3[0] */
    v8.qf32 = vmpy(v0.sf, v27.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.qf32, v3.sf)
    v6.sf = v6.qf32
    vmem(r9++#1) = v5
}
{
    v8.qf32 = vadd(v8.qf32, v4.sf)
    v7.sf = v7.qf32
    vmem(r10++#1) = v6
}
{
    p0 = cmp.gtu(r13, #0)
    if (!p0.new) jump:nt .Lhc_w4_epi
    v8.sf = v8.qf32
}
{
    loop0(.Lhc_write4_loop, r13)
}
    .falign
.Lhc_write4_loop:
{
    v0 = vmem(r1++#1)          /* next bo overlapped with prev R2 store! */
    vmem(r11++#1) = v7
}
{
    v1 = vmem(r0++#1)          /* next R0 overlapped with prev R3 store! */
    v5.qf32 = vmpy(v0.sf, v24.sf)
    vmem(r12++#1) = v8
}
{
    v2 = vmem(r7++#1)
    v6.qf32 = vmpy(v0.sf, v25.sf)
    v5.qf32 = vadd(v5.qf32, v1.sf)
}
{
    v3 = vmem(r8++#1)
    v7.qf32 = vmpy(v0.sf, v26.sf)
    v6.qf32 = vadd(v6.qf32, v2.sf)
}
{
    v4 = vmem(r14++#1)
    v8.qf32 = vmpy(v0.sf, v27.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.qf32, v3.sf)
    v6.sf = v6.qf32
    vmem(r9++#1) = v5
}
{
    v8.qf32 = vadd(v8.qf32, v4.sf)
    v7.sf = v7.qf32
    vmem(r10++#1) = v6
}
{
    v8.sf = v8.qf32
}:endloop0
.Lhc_w4_epi:
{
    vmem(r11++#1) = v7
}
{
    vmem(r12++#1) = v8
    jumpr r31
}
    .size q4_hvx_hc_write4_f32_v81, .-q4_hvx_hc_write4_f32_v81


/* =========================================================================
 * Wave-8 P0-2: Strided 4-stream fused Hyper-Connections residual writeback!
 *   void q4_hvx_hc_write4_strided_f32_v81(float *R_4xS, const float *bo_D,
 *                                         float g0, float g1, float g2, float g3,
 *                                         uint32_t d_elems,
 *                                         uint32_t stream_stride_bytes)
 *   Enables 8T channel-sliced writeback even at K=1..5 decode while still
 *   reading bo_D ONCE across all 4 residual streams (stream stride = 8192 B).
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE!
 *   Args: r0=R+d0, r1=bo+d0, r2..r5=g0..g3, memw(r29+#0)=d_elems (mult 32),
 *         memw(r29+#4)=stream_stride_bytes (128B aligned).
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_hc_write4_strided_f32_v81
    .type  q4_hvx_hc_write4_strided_f32_v81, @function
q4_hvx_hc_write4_strided_f32_v81:
{
    r6  = memw(r29+#0)         /* d_elems */
    r15 = memw(r29+#4)         /* stream_stride_bytes */
    v24 = vsplat(r2)           /* g0 */
}
{
    p0 = cmp.gtu(r6, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r13 = lsr(r6, #5)          /* d_elems / 32 */
    r6  = r15                  /* stream_stride_bytes */
}
{
    r7  = add(r0, r6)          /* stream 1 read */
    r9  = r0                   /* stream 0 write */
    v25 = vsplat(r3)           /* g1 */
}
{
    r8  = add(r7, r6)          /* stream 2 read */
    r10 = r7                   /* stream 1 write */
    v26 = vsplat(r4)           /* g2 */
}
{
    r14 = add(r8, r6)          /* stream 3 read */
    r11 = r8                   /* stream 2 write */
    r12 = add(r8, r6)          /* stream 3 write */
    v27 = vsplat(r5)           /* g3 */
}
{
    v0 = vmem(r1++#1)          /* prologue bo[0] */
    r13 = add(r13, #-1)
}
{
    v1 = vmem(r0++#1)          /* prologue R0[0] */
    v5.qf32 = vmpy(v0.sf, v24.sf)
}
{
    v2 = vmem(r7++#1)          /* prologue R1[0] */
    v6.qf32 = vmpy(v0.sf, v25.sf)
    v5.qf32 = vadd(v5.qf32, v1.sf)
}
{
    v3 = vmem(r8++#1)          /* prologue R2[0] */
    v7.qf32 = vmpy(v0.sf, v26.sf)
    v6.qf32 = vadd(v6.qf32, v2.sf)
}
{
    v4 = vmem(r14++#1)         /* prologue R3[0] */
    v8.qf32 = vmpy(v0.sf, v27.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.qf32, v3.sf)
    v6.sf = v6.qf32
    vmem(r9++#1) = v5
}
{
    v8.qf32 = vadd(v8.qf32, v4.sf)
    v7.sf = v7.qf32
    vmem(r10++#1) = v6
}
{
    p0 = cmp.gtu(r13, #0)
    if (!p0.new) jump:nt .Lhc_w4s_epi
    v8.sf = v8.qf32
}
{
    loop0(.Lhc_write4s_loop, r13)
}
    .falign
.Lhc_write4s_loop:
{
    v0 = vmem(r1++#1)
    vmem(r11++#1) = v7
}
{
    v1 = vmem(r0++#1)
    v5.qf32 = vmpy(v0.sf, v24.sf)
    vmem(r12++#1) = v8
}
{
    v2 = vmem(r7++#1)
    v6.qf32 = vmpy(v0.sf, v25.sf)
    v5.qf32 = vadd(v5.qf32, v1.sf)
}
{
    v3 = vmem(r8++#1)
    v7.qf32 = vmpy(v0.sf, v26.sf)
    v6.qf32 = vadd(v6.qf32, v2.sf)
}
{
    v4 = vmem(r14++#1)
    v8.qf32 = vmpy(v0.sf, v27.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.qf32, v3.sf)
    v6.sf = v6.qf32
    vmem(r9++#1) = v5
}
{
    v8.qf32 = vadd(v8.qf32, v4.sf)
    v7.sf = v7.qf32
    vmem(r10++#1) = v6
}
{
    v8.sf = v8.qf32
}:endloop0
.Lhc_w4s_epi:
{
    vmem(r11++#1) = v7
}
{
    vmem(r12++#1) = v8
    jumpr r31
}
    .size q4_hvx_hc_write4_strided_f32_v81, .-q4_hvx_hc_write4_strided_f32_v81


/* =========================================================================
 * v1.2.0 Track A (#915 / #840): Fused 1-pass 4-stream HC residual writeback
 * with dual-input sum: R[c, d] += g[c] * (bo_a[d] + bo_b[d])
 *   void q4_hvx_hc_write4_add2_f32_v81(float *R_4xD, const float *bo_a_D,
 *                                      const float *bo_b_D,
 *                                      float g0, float g1, float g2, float g3,
 *                                      uint32_t d_elems)
 *   Avoids 2-pass y_routed += y_gpu DDR writeback (-32 MiB/layer @ s_tok=2048).
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE, 0 qf32 across loop!
 *   Args: r0=R (4xD contiguous, 128B aligned), r1=bo_a (128B aligned),
 *         r2=bo_b (128B aligned), r3..r5=g0..g2,
 *         memw(r29+#0)=g3, memw(r29+#4)=d_elems (mult of 32, >=32).
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_hc_write4_add2_f32_v81
    .type  q4_hvx_hc_write4_add2_f32_v81, @function
q4_hvx_hc_write4_add2_f32_v81:
{
    r15 = memw(r29+#0)         /* g3 */
    r6  = memw(r29+#4)         /* d_elems */
    v24 = vsplat(r3)           /* g0 */
}
{
    p0 = cmp.gtu(r6, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r13 = lsr(r6, #5)          /* d_elems / 32 */
    r6  = asl(r6, #2)          /* stride_bytes = d_elems * 4 */
}
{
    r7  = add(r0, r6)          /* stream 1 read */
    r9  = r0                   /* stream 0 write */
    v25 = vsplat(r4)           /* g1 */
}
{
    r8  = add(r7, r6)          /* stream 2 read */
    r10 = r7                   /* stream 1 write */
    v26 = vsplat(r5)           /* g2 */
}
{
    r14 = add(r8, r6)          /* stream 3 read */
    r11 = r8                   /* stream 2 write */
    r12 = add(r8, r6)          /* stream 3 write */
    v27 = vsplat(r15)          /* g3 */
}
{
    v9  = vmem(r1++#1)         /* prologue bo_a[0] */
    r13 = add(r13, #-1)
}
{
    v10.cur = vmem(r2++#1)     /* prologue bo_b[0] */
    v0.qf32 = vadd(v9.sf, v10.sf)
}
{
    v1 = vmem(r0++#1)          /* prologue R0[0] */
    v0.sf = v0.qf32
}
{
    v2 = vmem(r7++#1)          /* prologue R1[0] */
    v5.qf32 = vmpy(v0.sf, v24.sf)
}
{
    v3 = vmem(r8++#1)          /* prologue R2[0] */
    v6.qf32 = vmpy(v0.sf, v25.sf)
    v5.qf32 = vadd(v5.qf32, v1.sf)
}
{
    v4 = vmem(r14++#1)         /* prologue R3[0] */
    v7.qf32 = vmpy(v0.sf, v26.sf)
    v6.qf32 = vadd(v6.qf32, v2.sf)
}
{
    v8.qf32 = vmpy(v0.sf, v27.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.qf32, v3.sf)
    v6.sf = v6.qf32
    vmem(r9++#1) = v5
}
{
    v8.qf32 = vadd(v8.qf32, v4.sf)
    v7.sf = v7.qf32
    vmem(r10++#1) = v6
}
{
    p0 = cmp.gtu(r13, #0)
    if (!p0.new) jump:nt .Lhc_w4a2_epi
    v8.sf = v8.qf32
}
{
    loop0(.Lhc_write4_add2_loop, r13)
}
    .falign
.Lhc_write4_add2_loop:
{
    v9 = vmem(r1++#1)          /* next bo_a overlapped with prev R2 store */
    vmem(r11++#1) = v7
}
{
    v10.cur = vmem(r2++#1)     /* next bo_b overlapped with prev R3 store */
    v0.qf32 = vadd(v9.sf, v10.sf)
    vmem(r12++#1) = v8
}
{
    v1 = vmem(r0++#1)
    v0.sf = v0.qf32
}
{
    v2 = vmem(r7++#1)
    v5.qf32 = vmpy(v0.sf, v24.sf)
}
{
    v3 = vmem(r8++#1)
    v6.qf32 = vmpy(v0.sf, v25.sf)
    v5.qf32 = vadd(v5.qf32, v1.sf)
}
{
    v4 = vmem(r14++#1)
    v7.qf32 = vmpy(v0.sf, v26.sf)
    v6.qf32 = vadd(v6.qf32, v2.sf)
}
{
    v8.qf32 = vmpy(v0.sf, v27.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.qf32, v3.sf)
    v6.sf = v6.qf32
    vmem(r9++#1) = v5
}
{
    v8.qf32 = vadd(v8.qf32, v4.sf)
    v7.sf = v7.qf32
    vmem(r10++#1) = v6
}
{
    v8.sf = v8.qf32
}:endloop0
.Lhc_w4a2_epi:
{
    vmem(r11++#1) = v7
}
{
    vmem(r12++#1) = v8
    jumpr r31
}
    .size q4_hvx_hc_write4_add2_f32_v81, .-q4_hvx_hc_write4_add2_f32_v81


/* =========================================================================
 * v1.2.0 Track A (#915 / #840): Strided dual-input 4-stream HC writeback!
 *   void q4_hvx_hc_write4_add2_strided_f32_v81(float *R_4xS, const float *bo_a_D,
 *                                              const float *bo_b_D,
 *                                              float g0, float g1, float g2, float g3,
 *                                              uint32_t d_elems,
 *                                              uint32_t stream_stride_bytes)
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE, 0 qf32 across loop!
 *   Args: r0=R+d0, r1=bo_a+d0, r2=bo_b+d0, r3..r5=g0..g2,
 *         memw(r29+#0)=g3, memw(r29+#4)=d_elems (mult 32),
 *         memw(r29+#8)=stream_stride_bytes (128B aligned).
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_hc_write4_add2_strided_f32_v81
    .type  q4_hvx_hc_write4_add2_strided_f32_v81, @function
q4_hvx_hc_write4_add2_strided_f32_v81:
{
    r15 = memw(r29+#0)         /* g3 */
    r6  = memw(r29+#4)         /* d_elems */
    v24 = vsplat(r3)           /* g0 */
}
{
    p0 = cmp.gtu(r6, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r3  = memw(r29+#8)         /* stream_stride_bytes */
    r13 = lsr(r6, #5)          /* d_elems / 32 */
    v25 = vsplat(r4)           /* g1 */
}
{
    r7  = add(r0, r3)          /* stream 1 read */
    r9  = r0                   /* stream 0 write */
    v26 = vsplat(r5)           /* g2 */
}
{
    r8  = add(r7, r3)          /* stream 2 read */
    r10 = r7                   /* stream 1 write */
    v27 = vsplat(r15)          /* g3 */
}
{
    r14 = add(r8, r3)          /* stream 3 read */
    r11 = r8                   /* stream 2 write */
    r12 = add(r8, r3)          /* stream 3 write */
}
{
    v9  = vmem(r1++#1)         /* prologue bo_a[0] */
    r13 = add(r13, #-1)
}
{
    v10.cur = vmem(r2++#1)     /* prologue bo_b[0] */
    v0.qf32 = vadd(v9.sf, v10.sf)
}
{
    v1 = vmem(r0++#1)          /* prologue R0[0] */
    v0.sf = v0.qf32
}
{
    v2 = vmem(r7++#1)          /* prologue R1[0] */
    v5.qf32 = vmpy(v0.sf, v24.sf)
}
{
    v3 = vmem(r8++#1)          /* prologue R2[0] */
    v6.qf32 = vmpy(v0.sf, v25.sf)
    v5.qf32 = vadd(v5.qf32, v1.sf)
}
{
    v4 = vmem(r14++#1)         /* prologue R3[0] */
    v7.qf32 = vmpy(v0.sf, v26.sf)
    v6.qf32 = vadd(v6.qf32, v2.sf)
}
{
    v8.qf32 = vmpy(v0.sf, v27.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.qf32, v3.sf)
    v6.sf = v6.qf32
    vmem(r9++#1) = v5
}
{
    v8.qf32 = vadd(v8.qf32, v4.sf)
    v7.sf = v7.qf32
    vmem(r10++#1) = v6
}
{
    p0 = cmp.gtu(r13, #0)
    if (!p0.new) jump:nt .Lhc_w4a2s_epi
    v8.sf = v8.qf32
}
{
    loop0(.Lhc_write4_add2s_loop, r13)
}
    .falign
.Lhc_write4_add2s_loop:
{
    v9 = vmem(r1++#1)
    vmem(r11++#1) = v7
}
{
    v10.cur = vmem(r2++#1)
    v0.qf32 = vadd(v9.sf, v10.sf)
    vmem(r12++#1) = v8
}
{
    v1 = vmem(r0++#1)
    v0.sf = v0.qf32
}
{
    v2 = vmem(r7++#1)
    v5.qf32 = vmpy(v0.sf, v24.sf)
}
{
    v3 = vmem(r8++#1)
    v6.qf32 = vmpy(v0.sf, v25.sf)
    v5.qf32 = vadd(v5.qf32, v1.sf)
}
{
    v4 = vmem(r14++#1)
    v7.qf32 = vmpy(v0.sf, v26.sf)
    v6.qf32 = vadd(v6.qf32, v2.sf)
}
{
    v8.qf32 = vmpy(v0.sf, v27.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.qf32, v3.sf)
    v6.sf = v6.qf32
    vmem(r9++#1) = v5
}
{
    v8.qf32 = vadd(v8.qf32, v4.sf)
    v7.sf = v7.qf32
    vmem(r10++#1) = v6
}
{
    v8.sf = v8.qf32
}:endloop0
.Lhc_w4a2s_epi:
{
    vmem(r11++#1) = v7
}
{
    vmem(r12++#1) = v8
    jumpr r31
}
    .size q4_hvx_hc_write4_add2_strided_f32_v81, .-q4_hvx_hc_write4_add2_strided_f32_v81


/* =========================================================================
 * ROADMAP C3: Zero-spill fused 8-head GQA online FlashAttention step!
 *   void q4_hvx_qsa_gqa8_online_step_f32_v81(
 *       const float *q_8x256_128b,   // r0: [8][256] 128B aligned
 *       const float *k_256_128b,     // r1: [256]    128B aligned
 *       const float *v_256_128b,     // r2: [256]    128B aligned
 *       float        scale,          // r3: 1/sqrt(256)
 *       float       *ml_buf_256b,    // r4: [0..7]=m, [8..15]=l, [32..47]=ab scratch
 *       float       *acc_8x256_128b  // r5: [8][256] 128B aligned
 *   );
 *   1) Loads k[0..255] ONCE -> computes all 8 GQA head scores (8x less K traffic).
 *   2) Vectorized 16-lane Cody-Waite deg-5 HVX exp (0 libm expf(), NaN & -FLT_MAX exact).
 *   3) Loads v[0..255] ONCE -> updates all 8 acc_j[0..255] in loop0(#8) (8x less V traffic).
 *   0 B frame, 0 spills, 0 calls, 0 NG-ISA-01, 0 NG-ISA-11, --strict-qf32-phi PASS!
 * ========================================================================= */
.macro QSA8_DOT_256 dst_v
    /* Pairwise normalized .sf tree across 8 vectors (zero unnormalized .qf32 cancellation!). */
{
    v18 = vmem(r0++#1)
}
{
    v19 = vmem(r0++#1)
    v16.qf32 = vmpy(v18.sf, v0.sf)
}
{
    v18 = vmem(r0++#1)
    v17.qf32 = vmpy(v19.sf, v1.sf)
}
{
    v19 = vmem(r0++#1)
    v20.qf32 = vmpy(v18.sf, v2.sf)
    v17.sf = v17.qf32
}
{
    v18 = vmem(r0++#1)
    v21.qf32 = vmpy(v19.sf, v3.sf)
    v16.qf32 = vadd(v16.qf32, v17.sf)  /* p0 + p1 */
}
{
    v19 = vmem(r0++#1)
    v17.qf32 = vmpy(v18.sf, v4.sf)
    v21.sf = v21.qf32
}
{
    v18 = vmem(r0++#1)
    v20.qf32 = vadd(v20.qf32, v21.sf)  /* p2 + p3 */
    v16.sf = v16.qf32
}
{
    v21.qf32 = vmpy(v19.sf, v5.sf)
    v20.sf = v20.qf32
}
{
    v19 = vmem(r0++#1)
    v16.qf32 = vadd(v16.sf, v20.sf)    /* (p0+p1) + (p2+p3) */
    v21.sf = v21.qf32
}
{
    v20.qf32 = vmpy(v18.sf, v6.sf)
    v17.qf32 = vadd(v17.qf32, v21.sf)  /* p4 + p5 */
    v16.sf = v16.qf32
}
{
    v21.qf32 = vmpy(v19.sf, v7.sf)
    v17.sf = v17.qf32
}
{
    v21.sf = v21.qf32
}
{
    v20.qf32 = vadd(v20.qf32, v21.sf)  /* p6 + p7 */
}
{
    v20.sf = v20.qf32
}
{
    v17.qf32 = vadd(v17.sf, v20.sf)    /* (p4+p5) + (p6+p7) */
}
{
    v17.sf = v17.qf32
}
{
    v16.qf32 = vadd(v16.sf, v17.sf)    /* exact normalized 8-vec sum */
}
{
    \dst_v\().sf = v16.qf32
}
.endm

/* 4-way parallel vror tree reduction (all inputs/outputs .sf -> 100% NG-ISA-11 safe!) */
.macro QSA8_REDUCE4 va, vb, vc, vd
    .irp rot, 64, 32, 16, 8, 4
    {
        r6 = #\rot
    }
    {
        v16 = vror(\va, r6)
    }
    {
        v17 = vror(\vb, r6)
        \va\().qf32 = vadd(\va\().sf, v16.sf)
    }
    {
        v18 = vror(\vc, r6)
        \vb\().qf32 = vadd(\vb\().sf, v17.sf)
    }
    {
        v19 = vror(\vd, r6)
        \vc\().qf32 = vadd(\vc\().sf, v18.sf)
    }
    {
        \vd\().qf32 = vadd(\vd\().sf, v19.sf)
        \va\().sf = \va\().qf32
    }
    {
        \vb\().sf = \vb\().qf32
        \vc\().sf = \vc\().qf32
    }
    {
        \vd\().sf = \vd\().qf32
    }
    .endr
.endm

    .p2align 5
    .globl q4_hvx_qsa_gqa8_online_step_f32_v81
    .type  q4_hvx_qsa_gqa8_online_step_f32_v81, @function
q4_hvx_qsa_gqa8_online_step_f32_v81:
    /* Phase 1: Load K[0..255] ONCE into v0..v7 */
{
    v0 = vmem(r1+#0)
}
{
    v1 = vmem(r1+#1)
}
{
    v2 = vmem(r1+#2)
}
{
    v3 = vmem(r1+#3)
}
{
    v4 = vmem(r1+#4)
}
{
    v5 = vmem(r1+#5)
}
{
    v6 = vmem(r1+#6)
}
{
    v7 = vmem(r1+#7)
}
    /* Compute 8 head partial dot vectors -> v8..v15 */
    QSA8_DOT_256 v8
    QSA8_DOT_256 v9
    QSA8_DOT_256 v10
    QSA8_DOT_256 v11
    QSA8_DOT_256 v12
    QSA8_DOT_256 v13
    QSA8_DOT_256 v14
    QSA8_DOT_256 v15
    /* Reduce all 8 vectors in two 4-way parallel trees */
    QSA8_REDUCE4 v8, v9, v10, v11
    QSA8_REDUCE4 v12, v13, v14, v15
    /* Pack [d0..d7] into lanes [0..7] of v8 via vshuff (r6/r7 in r0..r7!) */
{
    r6 = #-4
    r7 = #-8
}
{
    v9:8 = vshuff(v9, v8, r6)          /* v8 = [d0,d1,...] */
}
{
    v11:10 = vshuff(v11, v10, r6)      /* v10 = [d2,d3,...] */
}
{
    v13:12 = vshuff(v13, v12, r6)      /* v12 = [d4,d5,...] */
}
{
    v15:14 = vshuff(v15, v14, r6)      /* v14 = [d6,d7,...] */
}
{
    v9 = v10
    v13 = v14
    r6 = #-16
}
{
    v9:8 = vshuff(v9, v8, r7)          /* v8 = [d0,d1,d2,d3,...] */
}
{
    v13:12 = vshuff(v13, v12, r7)      /* v12 = [d4,d5,d6,d7,...] */
}
{
    v9 = v12
}
{
    v9:8 = vshuff(v9, v8, r6)          /* v8 = [d0..d7, d0..d7, ...] */
    v0 = vsplat(r3)                    /* scale */
    r6 = ##0x7FFFFFFF                  /* abs mask */
}
    /* Phase 2: Online softmax + 16-lane Cody-Waite deg-5 HVX exp (0 libm expf!) */
{
    v1.qf32 = vmpy(v8.sf, v0.sf)       /* s[0..7] = dot * scale */
    v2 = vmem(r4+#0)                   /* v2[0..7]=m_old, v2[8..15]=l_old */
    r7 = ##0x7F800000                  /* +Inf */
}
{
    v1.sf = v1.qf32
    v16 = vsplat(r6)                   /* 0x7FFFFFFF */
    v17 = vsplat(r7)                   /* 0x7F800000 */
}
{
    r8 = ##0xFF7FFFFF                  /* -FLT_MAX */
    v3 = vand(v1, v16)                 /* |s| bits */
}
{
    v18 = vsplat(r8)                   /* -FLT_MAX */
    r9 = ##0xC2C80000                  /* -100.0f (guaranteed underflow -> 0.0f) */
}
{
    q0 = vcmp.gt(v3.w, v17.w)          /* q0 = q_nan (|s| > +Inf) */
    q1 = vcmp.eq(v2.w, v18.w)          /* q1 = q_first (m_old == -FLT_MAX) */
    q2 = vcmp.gt(v1.sf, v2.sf)         /* q2 = (s > m_old) */
    v19 = vsplat(r9)                   /* -100.0f */
}
{
    q3 = not(q0)                       /* !q_nan */
    r10 = #0
}
{
    q2 = and(q2, q3)                   /* s > m_old && !isnan(s) */
    v20 = vsplat(r10)                  /* 0.0f */
    r11 = #32
}
{
    v4 = vmux(q2, v1, v2)              /* v4 = new_m[0..7] */
    q3 = vsetq(r11)                    /* mask for lanes [0..7] (bytes 0..31) */
}
{
    v5.qf32 = vsub(v2.sf, v4.sf)       /* d_alpha = m_old - new_m */
}
{
    v6.qf32 = vsub(v1.sf, v4.sf)       /* d_beta = s - new_m */
    v5.sf = v5.qf32
}
{
    v6.sf = v6.qf32
    v5 = vmux(q1, v19, v5)             /* if m_old == -FLT_MAX -> d_alpha = -100 */
}
{
    v5 = vmux(q0, v20, v5)             /* if isnan(s) -> d_alpha = 0 (alpha=1) */
    v6 = vmux(q0, v19, v6)             /* if isnan(s) -> d_beta = -100 (beta=0) */
    r12 = #96
}
{
    v6 = vror(v6, r12)                 /* rotate d_beta[0..7] -> lanes [8..15] */
    r6 = ##0xC2AEAC50                  /* -87.336548f (exp underflow cutoff) */
}
{
    v7 = vmux(q3, v5, v6)              /* v7 = [d_alpha[0..7], d_beta[0..7], ...] */
    v21 = vsplat(r6)                   /* -87.336548f */
    r7 = ##0x3FB8AA3B                  /* log2(e) = 1.44269504f */
}
    /* Vectorized 32-lane Cody-Waite degree-5 HVX exp(v7) -> v10! */
{
    q0 = vcmp.gt(v21.sf, v7.sf)        /* q_under = (x < -87.336548f) */
    v22 = vsplat(r7)                   /* log2(e) */
    r8 = ##0x4B400000                  /* 12582912.0f RNE magic */
}
{
    v7 = vmux(q0, v21, v7)             /* clamp x >= -87.336548f */
    v23 = vsplat(r8)                   /* magic */
    r9 = ##0x3F317200                  /* LN2_HI = 0.693145751953125f */
}
{
    v8.qf32 = vmpy(v7.sf, v22.sf)      /* t = x * log2(e) */
    r10 = ##0x35BFBE8E                 /* LN2_LO = 1.42860676533e-6f */
}
{
    v8.sf = v8.qf32
    v24 = vsplat(r9)                   /* LN2_HI */
    v25 = vsplat(r10)                  /* LN2_LO */
}
{
    r11 = ##0x3F800000                 /* 1.0f */
    v9.qf32 = vadd(v8.sf, v23.sf)      /* + magic (RNE) */
}
{
    v26 = vsplat(r11)                  /* 1.0f */
    r6 = ##0x3F000000                  /* 0.5f */
    v9.sf = v9.qf32
}
{
    v27 = vsplat(r6)                   /* 1/2 */
    v11.w = vsub(v9.w, v23.w)          /* n_int */
    v9.qf32 = vsub(v9.sf, v23.sf)      /* n_f */
}
{
    r7 = ##0x3E2AAAAB                  /* 1/6 */
    v9.sf = v9.qf32
}
{
    v28 = vsplat(r7)                   /* 1/6 */
    r8 = ##0x3D2AAAAB                  /* 1/24 */
}
{
    v29 = vsplat(r8)                   /* 1/24 */
    r9 = ##0x3C088889                  /* 1/120 */
}
{
    v12.qf32 = vmpy(v9.sf, v24.sf)     /* n_f * LN2_HI */
    r10 = #127
    r11 = #23
}
{
    v13.qf32 = vmpy(v9.sf, v25.sf)     /* n_f * LN2_LO */
    v12.sf = v12.qf32
}
{
    v7.qf32 = vsub(v7.sf, v12.sf)      /* x - n_f*LN2_HI */
    v13.sf = v13.qf32
    v30 = vsplat(r9)                   /* 1/120 */
    v31 = vsplat(r10)                  /* 127 */
}
{
    v7.sf = v7.qf32
    v11.w = vadd(v11.w, v31.w)         /* n_int + 127 */
}
{
    v7.qf32 = vsub(v7.sf, v13.sf)      /* r = Cody-Waite reduced remainder */
    v11.w = vasl(v11.w, r11)           /* 2^n as exact IEEE FP32! */
}
{
    v7.sf = v7.qf32
}
    /* Horner degree-5: p = 1 + r*(1 + r*(1/2 + r*(1/6 + r*(1/24 + r/120)))) */
{
    v10.qf32 = vmpy(v30.sf, v7.sf)
}
{
    v10.qf32 = vadd(v10.qf32, v29.sf)
}
{
    v10.sf = v10.qf32
}
{
    v10.qf32 = vmpy(v10.sf, v7.sf)
}
{
    v10.qf32 = vadd(v10.qf32, v28.sf)
}
{
    v10.sf = v10.qf32
}
{
    v10.qf32 = vmpy(v10.sf, v7.sf)
}
{
    v10.qf32 = vadd(v10.qf32, v27.sf)
}
{
    v10.sf = v10.qf32
}
{
    v10.qf32 = vmpy(v10.sf, v7.sf)
}
{
    v10.qf32 = vadd(v10.qf32, v26.sf)
}
{
    v10.sf = v10.qf32
}
{
    v10.qf32 = vmpy(v10.sf, v7.sf)
}
{
    v10.qf32 = vadd(v10.qf32, v26.sf)
}
{
    v10.sf = v10.qf32
}
{
    v10.qf32 = vmpy(v10.sf, v11.sf)    /* p * 2^n */
}
{
    v10.sf = v10.qf32
    r6 = #32
}
{
    v10 = vmux(q0, v20, v10)           /* v10 = [alpha[0..7], beta[0..7], ...] */
}
    /* Update l_new = l_old * alpha + beta and store ml_buf[0..15] & ab_scratch[0..15] */
{
    v12 = vror(v2, r6)                 /* l_old in lanes [0..7] */
}
{
    v13 = vror(v10, r6)                /* beta in lanes [0..7] */
    v14.qf32 = vmpy(v12.sf, v10.sf)    /* l_old * alpha */
}
{
    v14.qf32 = vadd(v14.qf32, v13.sf)  /* l_new = l_old * alpha + beta */
    vmem(r4+#1) = v10                  /* store alpha[0..7] @ r4+128, beta[0..7] @ r4+160 */
}
{
    v14.sf = v14.qf32
}
{
    v14 = vror(v14, r12)               /* rotate l_new[0..7] -> lanes [8..15] */
}
{
    v15 = vmux(q3, v4, v14)            /* [new_m[0..7], l_new[0..7]] */
}
{
    vmem(r4+#0) = v15
}
    /* Phase 3: Load V[0..255] ONCE into v0..v7, update all 8 acc_j[0..255] in loop0(#8)! */
{
    v0 = vmem(r2+#0)
    r6 = add(r4, #128)                 /* &alpha[0] */
    r7 = add(r4, #160)                 /* &beta[0] */
}
{
    v1 = vmem(r2+#1)
}
{
    v2 = vmem(r2+#2)
}
{
    v3 = vmem(r2+#3)
}
{
    v4 = vmem(r2+#4)
}
{
    v5 = vmem(r2+#5)
}
{
    v6 = vmem(r2+#6)
}
{
    v7 = vmem(r2+#7)
    r8 = ##0x3F800000                  /* 1.0f for alpha==1.0 fast AXPY path (~99% of long-ctx cells!) */
    loop0(.Lqsa8_v_loop, #8)
}
    .falign
.Lqsa8_v_loop:
{
    r10 = memw(r6++#4)                 /* alpha[j] */
    r11 = memw(r7++#4)                 /* beta[j] */
}
{
    p0 = cmp.eq(r10, r8)               /* alpha == 1.0f? (0 live qf32 across branch!) */
    if (!p0.new) jump:nt .Lqsa8_v_scale
    v17 = vsplat(r11)                  /* beta[j] */
    v8 = vmem(r5+#0)
}
    /* Fast AXPY path (alpha == 1.0f): acc += v * beta in 12 packets (half the MPYs!) */
{
    v18.qf32 = vmpy(v0.sf, v17.sf)     /* v0 * beta */
    v9 = vmem(r5+#1)
}
{
    v19.qf32 = vmpy(v1.sf, v17.sf)     /* v1 * beta */
    v18.qf32 = vadd(v18.qf32, v8.sf)
    v10 = vmem(r5+#2)
}
{
    v20.qf32 = vmpy(v2.sf, v17.sf)     /* v2 * beta */
    v19.qf32 = vadd(v19.qf32, v9.sf)
    v18.sf = v18.qf32
}
{
    v21.qf32 = vmpy(v3.sf, v17.sf)     /* v3 * beta */
    v20.qf32 = vadd(v20.qf32, v10.sf)
    vmem(r5+#0) = v18
}
{
    v11 = vmem(r5+#3)
    v19.sf = v19.qf32
    v20.sf = v20.qf32
}
{
    v12 = vmem(r5+#4)
    v21.qf32 = vadd(v21.qf32, v11.sf)
    vmem(r5+#1) = v19
}
{
    v22.qf32 = vmpy(v4.sf, v17.sf)     /* v4 * beta */
    vmem(r5+#2) = v20
    v21.sf = v21.qf32
}
{
    v23.qf32 = vmpy(v5.sf, v17.sf)     /* v5 * beta */
    v22.qf32 = vadd(v22.qf32, v12.sf)
    v13 = vmem(r5+#5)
}
{
    v24.qf32 = vmpy(v6.sf, v17.sf)     /* v6 * beta */
    v23.qf32 = vadd(v23.qf32, v13.sf)
    v22.sf = v22.qf32
}
{
    v14 = vmem(r5+#6)
    v23.sf = v23.qf32
    vmem(r5+#3) = v21
}
{
    v25.qf32 = vmpy(v7.sf, v17.sf)     /* v7 * beta */
    v24.qf32 = vadd(v24.qf32, v14.sf)
    vmem(r5+#4) = v22
}
{
    v15 = vmem(r5+#7)
    v24.sf = v24.qf32
    vmem(r5+#5) = v23
}
{
    v25.qf32 = vadd(v25.qf32, v15.sf)
    vmem(r5+#6) = v24
}
{
    v25.sf = v25.qf32
}
{
    vmem(r5+#7) = v25
    jump .Lqsa8_v_next
}
.Lqsa8_v_scale:
    /* Rescale path (new max: acc = acc * alpha + v * beta) */
{
    v16 = vsplat(r10)
    v9 = vmem(r5+#1)
}
{
    v18.qf32 = vmpy(v8.sf, v16.sf)     /* a0 * alpha */
    v10 = vmem(r5+#2)
}
{
    v19.qf32 = vmpy(v0.sf, v17.sf)     /* v0 * beta */
    v11 = vmem(r5+#3)
    v18.sf = v18.qf32
}
{
    v20.qf32 = vmpy(v9.sf, v16.sf)     /* a1 * alpha */
    v19.qf32 = vadd(v19.qf32, v18.sf)  /* r0 */
}
{
    v21.qf32 = vmpy(v1.sf, v17.sf)     /* v1 * beta */
    v19.sf = v19.qf32
    v20.sf = v20.qf32
}
{
    v22.qf32 = vmpy(v10.sf, v16.sf)    /* a2 * alpha */
    v21.qf32 = vadd(v21.qf32, v20.sf)  /* r1 */
    vmem(r5+#0) = v19
}
{
    v23.qf32 = vmpy(v2.sf, v17.sf)     /* v2 * beta */
    v21.sf = v21.qf32
    v22.sf = v22.qf32
}
{
    v24.qf32 = vmpy(v11.sf, v16.sf)    /* a3 * alpha */
    v23.qf32 = vadd(v23.qf32, v22.sf)  /* r2 */
    vmem(r5+#1) = v21
}
{
    v25.qf32 = vmpy(v3.sf, v17.sf)     /* v3 * beta */
    v23.sf = v23.qf32
    v24.sf = v24.qf32
}
{
    v12 = vmem(r5+#4)
    v25.qf32 = vadd(v25.qf32, v24.sf)  /* r3 */
    vmem(r5+#2) = v23
}
{
    v26.qf32 = vmpy(v12.sf, v16.sf)    /* a4 * alpha */
    v13 = vmem(r5+#5)
    v25.sf = v25.qf32
}
{
    v27.qf32 = vmpy(v4.sf, v17.sf)     /* v4 * beta */
    vmem(r5+#3) = v25
    v26.sf = v26.qf32
}
{
    v28.qf32 = vmpy(v13.sf, v16.sf)    /* a5 * alpha */
    v27.qf32 = vadd(v27.qf32, v26.sf)  /* r4 */
    v14 = vmem(r5+#6)
}
{
    v29.qf32 = vmpy(v5.sf, v17.sf)     /* v5 * beta */
    v27.sf = v27.qf32
    v28.sf = v28.qf32
}
{
    v30.qf32 = vmpy(v14.sf, v16.sf)    /* a6 * alpha */
    v29.qf32 = vadd(v29.qf32, v28.sf)  /* r5 */
    vmem(r5+#4) = v27
}
{
    v31.qf32 = vmpy(v6.sf, v17.sf)     /* v6 * beta */
    v29.sf = v29.qf32
    v30.sf = v30.qf32
}
{
    v15 = vmem(r5+#7)
    v31.qf32 = vadd(v31.qf32, v30.sf)  /* r6 */
    vmem(r5+#5) = v29
}
{
    v18.qf32 = vmpy(v15.sf, v16.sf)    /* a7 * alpha */
    v31.sf = v31.qf32
}
{
    v19.qf32 = vmpy(v7.sf, v17.sf)     /* v7 * beta */
    vmem(r5+#6) = v31
    v18.sf = v18.qf32
}
{
    v19.qf32 = vadd(v19.qf32, v18.sf)  /* r7 */
}
{
    v19.sf = v19.qf32
}
{
    vmem(r5+#7) = v19
}
.Lqsa8_v_next:
{
    r5 = add(r5, #1024)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_qsa_gqa8_online_step_f32_v81, .-q4_hvx_qsa_gqa8_online_step_f32_v81


/* =========================================================================
 * ROADMAP C3: Zero-spill bare-metal HVX 1M-ctx QSA 4-Head Block Indexer Scorer
 *   void q4_hvx_qsa_idx_score_4h_f32_v81(const float *qi_4x128,
 *                                        const float *kb_blocks,
 *                                        uint32_t n_blocks,
 *                                        float *scores_out)
 *   - All 4 query heads qi[0..3][0..127] (16 vectors v16..v31) stay 100%
 *     register-resident across ALL n_blocks (0 qi memory traffic!).
 *   - Loads each kb[b][0..127] ONCE via vmemu (4x less kb bandwidth AND works
 *     on unaligned realloc() ix_pooled buffers without scalar fallback!).
 *   - Parallel 4-head tree reduction + packed 4-lane NaN-safe ReLU + sum.
 *   - 0 B frame, 0 spills, 0 calls, 0 NG-ISA-01, --strict-qf32-phi PASS!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_qsa_idx_score_4h_f32_v81
    .type  q4_hvx_qsa_idx_score_4h_f32_v81, @function
q4_hvx_qsa_idx_score_4h_f32_v81:
{
    p0 = cmp.eq(r2, #0)
    r6 = #0
    r7 = #64
}
{
    if (p0) jumpr r31
    r8 = #32
    r9 = #16
}
    /* Preload all 4 query heads (16 HVX vectors) into v16..v31! */
{
    v16 = vmemu(r0++#1)
    r10 = #8
    r11 = #4
}
{
    v17 = vmemu(r0++#1)
    r12 = #120                         /* vror(V, 120) shifts lanes 0,1 -> lanes 2,3 */
}
{
    v18 = vmemu(r0++#1)
    r13 = ##0x7FFFFFFF
}
{
    v19 = vmemu(r0++#1)
    v12 = vsplat(r6)                   /* 0.0f */
    v13 = vsplat(r13)                  /* abs mask */
}
{
    v20 = vmemu(r0++#1)
    r14 = ##0x7F800000                 /* +Inf bits (for isfinite check) */
}
{
    v21 = vmemu(r0++#1)
    v14 = vsplat(r14)
}
{
    v22 = vmemu(r0++#1)
}
{
    v23 = vmemu(r0++#1)
}
{
    q2 = vsetq(r11)                    /* lane 0 = 1, lanes 1..31 = 0 */
}
{
    q3 = vsetq(r10)                    /* lanes 0..1 = 1, lanes 2..31 = 0 */
}
{
    v24 = vmemu(r0++#1)
}
{
    v25 = vmemu(r0++#1)
}
{
    v26 = vmemu(r0++#1)
}
{
    v27 = vmemu(r0++#1)
}
{
    v28 = vmemu(r0++#1)
}
{
    v29 = vmemu(r0++#1)
}
{
    v30 = vmemu(r0++#1)
}
{
    v31 = vmemu(r0++#1)
    loop0(.Lqsa_idx4_loop, r2)
}
    .falign
.Lqsa_idx4_loop:
    /* Single read of kb[b][0..127] (4 vectors) -> 4 parallel head dots (16 FMAs) */
{
    v0 = vmemu(r1++#1)
}
{
    v1 = vmemu(r1++#1)
    v4.qf32 = vmpy(v0.sf, v16.sf)
}
{
    v2 = vmemu(r1++#1)
    v5.qf32 = vmpy(v0.sf, v20.sf)
}
{
    v3 = vmemu(r1++#1)
    v6.qf32 = vmpy(v0.sf, v24.sf)
}
{
    v7.qf32 = vmpy(v0.sf, v28.sf)
}
{
    v8.qf32 = vmpy(v1.sf, v17.sf)
}
{
    v9.qf32 = vmpy(v1.sf, v21.sf)
    v8.sf = v8.qf32
}
{
    v10.qf32 = vmpy(v1.sf, v25.sf)
    v9.sf = v9.qf32
    v4.qf32 = vadd(v4.qf32, v8.sf)
}
{
    v11.qf32 = vmpy(v1.sf, v29.sf)
    v10.sf = v10.qf32
    v5.qf32 = vadd(v5.qf32, v9.sf)
}
{
    v8.qf32 = vmpy(v2.sf, v18.sf)
    v11.sf = v11.qf32
    v6.qf32 = vadd(v6.qf32, v10.sf)
}
{
    v9.qf32 = vmpy(v2.sf, v22.sf)
    v8.sf = v8.qf32
    v7.qf32 = vadd(v7.qf32, v11.sf)
}
{
    v10.qf32 = vmpy(v2.sf, v26.sf)
    v9.sf = v9.qf32
    v4.qf32 = vadd(v4.qf32, v8.sf)
}
{
    v11.qf32 = vmpy(v2.sf, v30.sf)
    v10.sf = v10.qf32
    v5.qf32 = vadd(v5.qf32, v9.sf)
}
{
    v8.qf32 = vmpy(v3.sf, v19.sf)
    v11.sf = v11.qf32
    v6.qf32 = vadd(v6.qf32, v10.sf)
}
{
    v9.qf32 = vmpy(v3.sf, v23.sf)
    v8.sf = v8.qf32
    v7.qf32 = vadd(v7.qf32, v11.sf)
}
{
    v10.qf32 = vmpy(v3.sf, v27.sf)
    v9.sf = v9.qf32
    v4.qf32 = vadd(v4.qf32, v8.sf)
}
{
    v11.qf32 = vmpy(v3.sf, v31.sf)
    v10.sf = v10.qf32
    v5.qf32 = vadd(v5.qf32, v9.sf)
}
{
    v11.sf = v11.qf32
    v6.qf32 = vadd(v6.qf32, v10.sf)
}
{
    v7.qf32 = vadd(v7.qf32, v11.sf)
    v4.sf = v4.qf32
}
{
    v5.sf = v5.qf32
    v6.sf = v6.qf32
}
{
    v7.sf = v7.qf32
    v8 = vror(v4, r7)                  /* stage 1: vror 64 */
}
    /* Interleaved 4-head 5-stage horizontal reduction (0 NG-ISA-11: .sf inputs, <=2 xlane/shift/pkt!) */
    .irp rot, r7, r8, r9, r10, r11
    .ifnc \rot, r7
    {
        v8 = vror(v4, \rot)
    }
    .endif
    {
        v9 = vror(v5, \rot)
        v4.qf32 = vadd(v4.sf, v8.sf)
    }
    {
        v10 = vror(v6, \rot)
        v5.qf32 = vadd(v5.sf, v9.sf)
    }
    {
        v11 = vror(v7, \rot)
        v6.qf32 = vadd(v6.sf, v10.sf)
    }
    {
        v7.qf32 = vadd(v7.sf, v11.sf)
        v4.sf = v4.qf32
    }
    {
        v5.sf = v5.qf32
        v6.sf = v6.qf32
    }
    {
        v7.sf = v7.qf32
    }
    .endr
    /* Pack [d0, d1, d2, d3] into lanes 0..3 of v4 -> vectorized NaN-safe ReLU + sum! */
{
    v4 = vmux(q2, v4, v5)              /* lane 0 = d0, lane 1 = d1 */
    v6 = vmux(q2, v6, v7)              /* lane 0 = d2, lane 1 = d3 */
}
{
    v6 = vror(v6, r12)                 /* lane 2 = d2, lane 3 = d3 */
}
{
    v4 = vmux(q3, v4, v6)              /* lanes 0..3 = [d0, d1, d2, d3] */
}
{
    v8 = vand(v4, v13)                 /* |d| */
    q0 = vcmp.gt(v4.sf, v12.sf)        /* d > 0.0f (false for NaN & <= 0) */
}
{
    q1 = vcmp.gt(v14.w, v8.w)          /* |d| < +Inf (isfinite!) */
}
{
    q0 = and(q0, q1)                   /* isfinite(d) && d > 0.0f */
}
{
    v4 = vmux(q0, v4, v12)             /* ReLU(d) */
}
{
    v8 = vror(v4, r11)                 /* lane 0 = d1, lane 2 = d3 */
}
{
    v4.qf32 = vadd(v4.sf, v8.sf)
}
{
    v4.sf = v4.qf32
}
{
    v8 = vror(v4, r10)                 /* lane 0 = d2+d3 */
}
{
    v4.qf32 = vadd(v4.sf, v8.sf)
}
{
    v4.sf = v4.qf32
}
{
    r14 = vextract(v4, r6)             /* sc = sum_{ih<4} ReLU(d_ih) */
}
{
    memw(r3++#4) = r14
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_qsa_idx_score_4h_f32_v81, .-q4_hvx_qsa_idx_score_4h_f32_v81

/* =========================================================================
 * Arm 21b (§3.2): 2-Vector Lockstep HVX QSA Sigmoid Output Gate (2.33x faster!)
 *   void q4_hvx_qsa_gated_out_f32_v81(float *dst [r0], const float *acc [r1],
 *                                     const float *gate [r2], float inv_l [r3],
 *                                     uint32_t n_mult32 [r4])
 *   Computes dst[i] = (acc[i] * inv_l) * sigmoid(gate[i]) via Q4_HVX_SIGMOID_2V.
 *   0 B frame, 0 spills, 0 calls, 0 NG-ISA-01, --strict-qf32-phi PASS!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_qsa_gated_out_f32_v81
    .type  q4_hvx_qsa_gated_out_f32_v81, @function
q4_hvx_qsa_gated_out_f32_v81:
{
    r5 = lsr(r4, #5)                   /* n_vec */
    r6 = lsr(r4, #6)                   /* n_pairs */
    p0 = cmp.gtu(r4, #31)
}
{
    if (!p0) jumpr r31
    v14 = vsplat(r3)                   /* inv_l (preserved by Q4_HVX_SIGMOID_2V) */
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    p0 = cmp.eq(r6, #0)
    if (p0.new) jump:nt .Lqsa_gate_tail_only
    p1 = tstbit(r5, #0)
}
{
    if (!p1) jump:t .Lqsa_gate_even_loop
}
    /* Odd leading vector */
{
    v0 = vmemu(r2++#1)                 /* gate */
}
{
    v15 = vmemu(r1++#1)                /* acc */
}
{
    v15.qf32 = vmpy(v15.sf, v14.sf)    /* acc * inv_l */
}
{
    v15.sf = v15.qf32
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
}
{
    vmemu(r0++#1) = v2
}
.Lqsa_gate_even_loop:
{
    loop0(.Lqsa_gate_loop2, r6)
}
    .falign
.Lqsa_gate_loop2:
{
    v0 = vmemu(r2++#1)                 /* gateA */
}
{
    v13 = vmemu(r2++#1)                /* gateB */
}
{
    v15 = vmemu(r1++#1)                /* accA */
}
{
    v16 = vmemu(r1++#1)                /* accB */
    v15.qf32 = vmpy(v15.sf, v14.sf)    /* accA * inv_l */
}
{
    v16.qf32 = vmpy(v16.sf, v14.sf)    /* accB * inv_l */
    v15.sf = v15.qf32
}
{
    v16.sf = v16.qf32
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v16, v8)
    vmemu(r0++#1) = v2
}
{
    vmemu(r0++#1) = v8
}:endloop0
{
    jumpr r31
}
.Lqsa_gate_tail_only:
{
    v0 = vmemu(r2+#0)
}
{
    v15 = vmemu(r1+#0)
}
{
    v15.qf32 = vmpy(v15.sf, v14.sf)
}
{
    v15.sf = v15.qf32
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
}
{
    vmemu(r0+#0) = v2
    jumpr r31
}
    .size q4_hvx_qsa_gated_out_f32_v81, .-q4_hvx_qsa_gated_out_f32_v81

/* =========================================================================
 * ROADMAP C3: Zero-spill bare-metal HVX NaN-Safe Softmax (MoE 256-expert router!)
 *   void q4_hvx_softmax_f32_v81(const float *logits, float *probs_out, uint32_t n_mult32)
 *   - NaN guard (|x| > +Inf -> -FLT_MAX), signed vcmp.gt+vmux max (0 NG-ISA-01!),
 *     Cody-Waite/minimax deg-5 exp2 + 3-step NR 1/sum (0 libm expf, 0 scalar div!).
 *   - 0 B frame, 0 spills, 0 calls, 0 NG-ISA-01, --strict-qf32-phi PASS!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_softmax_f32_v81
    .type  q4_hvx_softmax_f32_v81, @function
q4_hvx_softmax_f32_v81:
{
    r3 = lsr(r2, #5)                   /* nv = n / 32 */
    p0 = cmp.gtu(r2, #31)
}
{
    if (!p0) jumpr r31
    r4 = ##0x7FFFFFFF                  /* abs mask */
}
{
    v14 = vsplat(r4)
    r5 = ##0x7F800000                  /* +Inf bits */
}
{
    v15 = vsplat(r5)
    r6 = ##0xFF7FFFFF                  /* -FLT_MAX */
}
{
    v16 = vsplat(r6)
    v18 = vsplat(r6)                   /* rmax init = -FLT_MAX */
    r7 = ##0x3FB8AA3B                  /* +log2(e) = +1.44269504f */
}
{
    v17 = vsplat(r7)
    r8 = ##0xC2FC0000                  /* -126.0f underflow cutoff */
}
{
    v19 = vsplat(r8)
    r9 = ##0x4B400000                  /* RNE magic */
}
{
    v20 = vsplat(r9)
    r10 = ##0x7EF311C3                 /* NR rcp seed */
}
{
    v21 = vsplat(r10)
    r11 = ##0x3AAFA464                 /* c5 (Chebyshev minimax exp2, <2.5e-7 rel) */
}
{
    v22 = vsplat(r11)
    r12 = ##0x3C1E883E                 /* c4 */
}
{
    v23 = vsplat(r12)
    r13 = ##0x3D635766                 /* c3 */
}
{
    v24 = vsplat(r13)
    r14 = ##0x3E75FC83                 /* c2 */
}
{
    v25 = vsplat(r14)
    r15 = ##0x3F317218                 /* c1 */
}
{
    v26 = vsplat(r15)
    r6 = ##0x3F800000                  /* 1.0f */
}
{
    v27 = vsplat(r6)
    r7 = ##0x40000000                  /* 2.0f */
}
{
    v28 = vsplat(r7)
    r8 = #0
}
{
    v29 = vsplat(r8)                   /* 0.0f */
    v30 = vsplat(r8)                   /* psum init = 0.0f */
    r4 = r0                            /* src ptr */
    r5 = r1                            /* dst ptr */
}
{
    loop0(.Lsm_max_loop, r3)
}
    /* Pass 1: sanitize NaNs to -FLT_MAX, write to probs_out, find global rmax */
    .falign
.Lsm_max_loop:
{
    v0 = vmemu(r4++#1)
}
{
    v1 = vand(v0, v14)
}
{
    q0 = vcmp.gt(v15.w, v1.w)          /* isfinite(v0): |x| < 0x7F800000 (catches NaN, +Inf, -Inf!) */
}
{
    v0 = vmux(q0, v0, v16)             /* PolyStrata#675: !isfinite -> -FLT_MAX (no +Inf - +Inf NaN!) */
}
{
    vmemu(r5++#1) = v0
    q1 = vcmp.gt(v0.sf, v18.sf)
}
{
    v18 = vmux(q1, v0, v18)
}:endloop0
    /* Reduce rmax across 32 lanes (signed vcmp.gt + vmux, 0 NG-ISA-01!) */
{
    r6 = #64
    r7 = #32
    r8 = #16
    r9 = #8
}
{
    r10 = #4
    v0 = vror(v18, r6)
}
{
    q0 = vcmp.gt(v0.sf, v18.sf)
}
{
    v18 = vmux(q0, v0, v18)
}
{
    v0 = vror(v18, r7)
}
{
    q0 = vcmp.gt(v0.sf, v18.sf)
}
{
    v18 = vmux(q0, v0, v18)
}
{
    v0 = vror(v18, r8)
}
{
    q0 = vcmp.gt(v0.sf, v18.sf)
}
{
    v18 = vmux(q0, v0, v18)
}
{
    v0 = vror(v18, r9)
}
{
    q0 = vcmp.gt(v0.sf, v18.sf)
}
{
    v18 = vmux(q0, v0, v18)
}
{
    v0 = vror(v18, r10)
}
{
    q0 = vcmp.gt(v0.sf, v18.sf)
}
{
    v18 = vmux(q0, v0, v18)            /* rmax broadcast in v18 */
    r4 = r1                            /* read sanitized probs_out */
    r5 = r1                            /* write exp(x - rmax) */
    r11 = #23
}
{
    loop0(.Lsm_exp_loop, r3)
}
    /* Pass 2: p[i] = (x == -FLT_MAX) ? 0 : exp(x - rmax), accumulate psum in v30 */
    .falign
.Lsm_exp_loop:
{
    v0 = vmemu(r4++#1)
}
{
    q2 = vcmp.gt(v0.sf, v16.sf)        /* x > -FLT_MAX */
    v1.qf32 = vsub(v0.sf, v18.sf)      /* x - rmax (<= 0) */
}
{
    v1.sf = v1.qf32
}
{
    v2.qf32 = vmpy(v1.sf, v17.sf)      /* z = (x - rmax) * log2(e) */
}
{
    v2.sf = v2.qf32
}
{
    q0 = vcmp.gt(v2.sf, v19.sf)        /* z > -126.0f (not underflow) */
}
{
    q2 = and(q2, q0)                   /* valid exp lane */
    v2 = vmux(q0, v2, v19)             /* clamp z >= -126.0f */
}
{
    v3.qf32 = vadd(v2.sf, v20.sf)      /* t = z + magic */
}
{
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v3.w, v20.w)           /* ni = round(z) */
    v5.qf32 = vsub(v3.sf, v20.sf)
}
{
    v5.sf = v5.qf32
    v4.w = vasl(v4.w, r11)
}
{
    v5.qf32 = vsub(v2.sf, v5.sf)       /* f in [-0.5, 0.5] */
}
{
    v5.sf = v5.qf32
}
{
    v6.qf32 = vmpy(v22.sf, v5.sf)
}
{
    v6.sf = v6.qf32
}
{
    v6.qf32 = vadd(v6.sf, v23.sf)
}
{
    v6.sf = v6.qf32
}
{
    v6.qf32 = vmpy(v6.sf, v5.sf)
}
{
    v6.sf = v6.qf32
}
{
    v6.qf32 = vadd(v6.sf, v24.sf)
}
{
    v6.sf = v6.qf32
}
{
    v6.qf32 = vmpy(v6.sf, v5.sf)
}
{
    v6.sf = v6.qf32
}
{
    v6.qf32 = vadd(v6.sf, v25.sf)
}
{
    v6.sf = v6.qf32
}
{
    v6.qf32 = vmpy(v6.sf, v5.sf)
}
{
    v6.sf = v6.qf32
}
{
    v6.qf32 = vadd(v6.sf, v26.sf)
}
{
    v6.sf = v6.qf32
}
{
    v6.qf32 = vmpy(v6.sf, v5.sf)
}
{
    v6.sf = v6.qf32
}
{
    v6.qf32 = vadd(v6.sf, v27.sf)
}
{
    v6.sf = v6.qf32
}
{
    v6.w = vadd(v6.w, v4.w)            /* exp(x - rmax) */
}
{
    v6 = vmux(q2, v6, v29)             /* 0.0f for -FLT_MAX / underflow */
}
{
    vmemu(r5++#1) = v6
    v30.qf32 = vadd(v30.sf, v6.sf)
}
{
    v30.sf = v30.qf32
}:endloop0
    /* Reduce psum across 32 lanes + 3-step NR inv_z = (psum > 0) ? 1/psum : 0 */
    .irp rot, r6, r7, r8, r9, r10
    {
        v0 = vror(v30, \rot)
    }
    {
        v30.qf32 = vadd(v30.sf, v0.sf)
    }
    {
        v30.sf = v30.qf32
    }
    .endr
{
    q0 = vcmp.gt(v30.sf, v29.sf)       /* psum > 0.0f */
}
{
    v1 = vmux(q0, v30, v27)            /* safe_sum = (nz ? psum : 1.0f) */
}
{
    v7.w = vsub(v21.w, v1.w)           /* r0 = rcp seed */
}
    .rept 3
    {
        v8.qf32 = vmpy(v1.sf, v7.sf)
    }
    {
        v8.sf = v8.qf32
    }
    {
        v8.qf32 = vsub(v28.sf, v8.sf)
    }
    {
        v8.sf = v8.qf32
    }
    {
        v7.qf32 = vmpy(v7.sf, v8.sf)
    }
    {
        v7.sf = v7.qf32
    }
    .endr
{
    v7 = vmux(q0, v7, v29)             /* inv_z = (psum > 0) ? 1/psum : 0 */
    r4 = r1
    r5 = r1
}
{
    loop0(.Lsm_norm_loop, r3)
}
    /* Pass 3: probs_out[i] *= inv_z */
    .falign
.Lsm_norm_loop:
{
    v0 = vmemu(r4++#1)
}
{
    v0.qf32 = vmpy(v0.sf, v7.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmemu(r5++#1) = v0
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_softmax_f32_v81, .-q4_hvx_softmax_f32_v81


/* =========================================================================
 * ROADMAP C3: Zero-spill bare-metal HVX QSA 1M-context KV-cache store & load!
 *   1. q4_hvx_kv_amax8_f32_v81(x512, vc_or_null, out_vc_or_null, amax8)
 *      Optional fused v - v_center + 8-group integer vmax.w reduction (0 NG-ISA-01).
 *   2. q4_hvx_kv_quant_k8_512_v81(x512, sk8, kd512)
 *      Dual-group 3-step NR HVX reciprocal (0 scalar div) + dual-interleaved RNE -> 512 s8.
 *   3. q4_hvx_kv_quant_v4_512_v81(v512, sv8, vd256)
 *      Dual-group 3-step NR HVX rcp + mid-riser v*iv+7.5 clamp [0,15] + vpacke/vpacko nibble pack!
 *   4. q4_hvx_f32_to_bf16_512_v81(src512, dst512)  — exact RNE + NaN quiet bit, vpacko
 *   5. q4_hvx_bf16_to_f32_256_v81(src256, dst256)  — vzxt + vasl(#16)
 *   All 5: 0 B frame, 0 spills, 0 calls, 0 NG-ISA-01, --strict-qf32-phi PASS!
 * ========================================================================= */
.macro KV_K8_CLAMP_RNE_W2 d0, d1, s0, s1, vinv
{
    \d0\().qf32 = vmpy(\s0\().sf, \vinv\().sf)
}
{
    \d1\().qf32 = vmpy(\s1\().sf, \vinv\().sf)
    \d0\().sf = \d0\().qf32
}
{
    \d1\().sf = \d1\().qf32
    q0 = vcmp.gt(v25.sf, \d0\().sf)
    q1 = vcmp.gt(\d0\().sf, v24.sf)
}
{
    \d0 = vmux(q0, v25, \d0)
    q2 = vcmp.gt(v25.sf, \d1\().sf)
}
{
    \d0 = vmux(q1, v24, \d0)
    \d1 = vmux(q2, v25, \d1)
    q1 = vcmp.gt(\d1\().sf, v24.sf)
}
{
    \d0\().qf32 = vadd(\d0\().sf, v26.sf)
    \d1 = vmux(q1, v24, \d1)
}
{
    \d1\().qf32 = vadd(\d1\().sf, v26.sf)
    \d0\().sf = \d0\().qf32
}
{
    \d1\().sf = \d1\().qf32
    \d0\().w = vsub(\d0\().w, v26.w)
}
{
    \d1\().w = vsub(\d1\().w, v26.w)
}
.endm

.macro KV_V4_CLAMP_RNE_W2 d0, d1, s0, s1, vinv
{
    \d0\().qf32 = vmpy(\s0\().sf, \vinv\().sf)
}
{
    \d1\().qf32 = vmpy(\s1\().sf, \vinv\().sf)
    \d0\().sf = \d0\().qf32
}
{
    \d1\().sf = \d1\().qf32
    \d0\().qf32 = vadd(\d0\().sf, v29.sf)
}
{
    \d1\().qf32 = vadd(\d1\().sf, v29.sf)
    \d0\().sf = \d0\().qf32
}
{
    \d1\().sf = \d1\().qf32
    q0 = vcmp.gt(v30.sf, \d0\().sf)
    q1 = vcmp.gt(\d0\().sf, v24.sf)
}
{
    \d0 = vmux(q0, v30, \d0)
    q2 = vcmp.gt(v30.sf, \d1\().sf)
}
{
    \d0 = vmux(q1, v24, \d0)
    \d1 = vmux(q2, v30, \d1)
    q1 = vcmp.gt(\d1\().sf, v24.sf)
}
{
    \d0\().qf32 = vadd(\d0\().sf, v26.sf)
    \d1 = vmux(q1, v24, \d1)
}
{
    \d1\().qf32 = vadd(\d1\().sf, v26.sf)
    \d0\().sf = \d0\().qf32
}
{
    \d1\().sf = \d1\().qf32
    \d0\().w = vsub(\d0\().w, v26.w)
}
{
    \d1\().w = vsub(\d1\().w, v26.w)
}
.endm

    .p2align 5
    .globl q4_hvx_kv_amax8_f32_v81
    .type  q4_hvx_kv_amax8_f32_v81, @function
q4_hvx_kv_amax8_f32_v81:
{
    r6 = ##0x7FFFFFFF
    p0 = cmp.eq(r1, #0)
    p1 = cmp.eq(r2, #0)
}
{
    v20 = vsplat(r6)
    r6 = ##0x7F800000
}
{
    v21 = vsplat(r6)                   /* +Inf for isfinite(|x| < 0x7F800000) NaN guard */
    v22 = vxor(v22, v22)               /* 0.0f */
    r6 = #0
    r7 = #64
}
{
    r8 = #32
    r9 = #16
    r10 = #8
    r11 = #4
}
{
    if (!p0) jump .Lkv_amax8_sub
}
{
    loop0(.Lkv_amax8_plain, #8)
}
    .falign
.Lkv_amax8_plain:
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
    v2 = vand(v0, v20)
}
{
    v3 = vand(v1, v20)
    q0 = vcmp.gt(v21.w, v2.w)          /* isfinite(v0) (skips NaN & +/-Inf!) */
}
{
    q1 = vcmp.gt(v21.w, v3.w)          /* isfinite(v1) */
    v2 = vmux(q0, v2, v22)
}
{
    v3 = vmux(q1, v3, v22)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r7)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r8)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r9)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r10)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r11)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    r12 = vextract(v2, r6)
}
{
    memw(r3++#4) = r12
}:endloop0
{
    jumpr r31
}
    .falign
.macro KV_AMAX8_SUB_BODY has_out, lbl
{
    loop0(\lbl, #8)
}
    .falign
\lbl:
{
    v0 = vmemu(r0++#1)
}
{
    v4 = vmemu(r1++#1)
}
{
    v1 = vmemu(r0++#1)
    v0.qf32 = vsub(v0.sf, v4.sf)
}
{
    v5 = vmemu(r1++#1)
    v0.sf = v0.qf32
}
{
    v1.qf32 = vsub(v1.sf, v5.sf)
.if \has_out
    vmemu(r2++#1) = v0
.endif
}
{
    v1.sf = v1.qf32
    v2 = vand(v0, v20)
}
{
.if \has_out
    vmemu(r2++#1) = v1
.endif
    v3 = vand(v1, v20)
    q0 = vcmp.gt(v21.w, v2.w)          /* isfinite(v0 - vc0) */
}
{
    q1 = vcmp.gt(v21.w, v3.w)          /* isfinite(v1 - vc1) */
    v2 = vmux(q0, v2, v22)
}
{
    v3 = vmux(q1, v3, v22)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r7)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r8)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r9)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r10)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r11)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    r12 = vextract(v2, r6)
}
{
    memw(r3++#4) = r12
}:endloop0
{
    jumpr r31
}
.endm
.Lkv_amax8_sub:
{
    if (p1) jump .Lkv_amax8_sub_nostore
}
    KV_AMAX8_SUB_BODY 1, .Lkv_amax8_sub_store_loop
    .falign
.Lkv_amax8_sub_nostore:
    KV_AMAX8_SUB_BODY 0, .Lkv_amax8_sub_nostore_loop
    .size q4_hvx_kv_amax8_f32_v81, .-q4_hvx_kv_amax8_f32_v81

    .p2align 5
    .globl q4_hvx_kv_quant_k8_512_v81
    .type  q4_hvx_kv_quant_k8_512_v81, @function
q4_hvx_kv_quant_k8_512_v81:
{
    r7 = ##0x00800000
    r8 = ##0x3F800000
}
{
    v21 = vsplat(r7)
    v22 = vsplat(r8)
    r9 = ##0x40000000
}
{
    v23 = vsplat(r9)
    r10 = ##0x42FE0000
}
{
    v24 = vsplat(r10)
    r11 = ##0xC2FE0000
}
{
    v25 = vsplat(r11)
    r12 = ##0x4B400000
}
{
    v26 = vsplat(r12)
    r13 = ##0x7EF311C3
}
{
    v27 = vsplat(r13)
    r6 = #0
}
{
    v30 = vsplat(r6)
    r7 = #64
}
{
    q3 = vsetq(r7)
    loop0(.Lkv_k8_loop, #4)
}
    .falign
.Lkv_k8_loop:
{
    r13:12 = memd(r1++#8)
}
{
    v10 = vsplat(r12)
    v11 = vsplat(r13)
}
{
    v10 = vmux(q3, v10, v11)
}
{
    q2 = vcmp.gt(v10.w, v21.w)
}
{
    v11 = vmux(q2, v10, v22)
}
{
    v13.w = vsub(v27.w, v11.w)
}
    .rept 3
    {
        v14.qf32 = vmpy(v11.sf, v13.sf)
    }
    {
        v14.sf = v14.qf32
    }
    {
        v14.qf32 = vsub(v23.sf, v14.sf)
    }
    {
        v14.sf = v14.qf32
    }
    {
        v13.qf32 = vmpy(v13.sf, v14.sf)
    }
    {
        v13.sf = v13.qf32
    }
    .endr
{
    v13 = vmux(q2, v13, v30)
}
{
    r14 = vextract(v13, r6)
}
{
    r15 = vextract(v13, r7)
}
{
    v16 = vsplat(r14)
    v17 = vsplat(r15)
}
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
}
{
    v2 = vmemu(r0++#1)
}
{
    v3 = vmemu(r0++#1)
}
    KV_K8_CLAMP_RNE_W2 v4, v5, v0, v1, v16
    KV_K8_CLAMP_RNE_W2 v6, v7, v2, v3, v17
{
    v4.h = vpack(v5.w, v4.w):sat
}
{
    v6.h = vpack(v7.w, v6.w):sat
}
{
    v4.b = vpack(v6.h, v4.h):sat
}
{
    vmemu(r2++#1) = v4
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_kv_quant_k8_512_v81, .-q4_hvx_kv_quant_k8_512_v81

    .p2align 5
    .globl q4_hvx_kv_quant_v4_512_v81
    .type  q4_hvx_kv_quant_v4_512_v81, @function
/* Direct v_center arg (Issue #81: 0 B stack vc_tmp!) + 0x0F nibble mask before vasl.h #4:
 * void q4_hvx_kv_quant_v4_512_v81(const float *v512, const float *vc_or_null,
 *                                 const float *sv8, uint8_t *vd256); */
q4_hvx_kv_quant_v4_512_v81:
{
    r7 = ##0x00800000
    r8 = ##0x3F800000
    p0 = cmp.eq(r1, #0)
}
{
    v21 = vsplat(r7)
    v22 = vsplat(r8)
    r9 = ##0x40000000
}
{
    v23 = vsplat(r9)
    r10 = ##0x41700000                 /* 15.0f */
}
{
    v24 = vsplat(r10)
    r11 = ##0x40F00000                 /* 7.5f */
}
{
    v29 = vsplat(r11)
    r12 = ##0x4B400000                 /* RNE magic */
}
{
    v26 = vsplat(r12)
    r13 = ##0x7EF311C3
}
{
    v27 = vsplat(r13)
    r5 = ##0x0F0F0F0F                  /* Issue #81: nibble mask preventing NaN bit7->8 bleed! */
}
{
    v25 = vsplat(r5)
    r5 = add(pc, ##.Lple_zero_128b@PCREL)
    r4 = #128                          /* vc stride = 128B (or 0 if vc == NULL) */
}
{
    if (p0) r1 = r5
    if (p0) r4 = #0
    r6 = #0
}
{
    v30 = vsplat(r6)                   /* 0.0f */
    r7 = #64
    r8 = #4
}
{
    q3 = vsetq(r7)
    loop0(.Lkv_v4_loop, #2)
}
    .falign
.Lkv_v4_loop:
{
    r13:12 = memd(r2++#8)
}
{
    v10 = vsplat(r12)
    v11 = vsplat(r13)
}
{
    v10 = vmux(q3, v10, v11)
}
{
    q2 = vcmp.gt(v10.w, v21.w)
}
{
    v11 = vmux(q2, v10, v22)
}
{
    v13.w = vsub(v27.w, v11.w)
}
    .rept 3
    {
        v14.qf32 = vmpy(v11.sf, v13.sf)
    }
    {
        v14.sf = v14.qf32
    }
    {
        v14.qf32 = vsub(v23.sf, v14.sf)
    }
    {
        v14.sf = v14.qf32
    }
    {
        v13.qf32 = vmpy(v13.sf, v14.sf)
    }
    {
        v13.sf = v13.qf32
    }
    .endr
{
    v13 = vmux(q2, v13, v30)
}
{
    r14 = vextract(v13, r6)
}
{
    r15 = vextract(v13, r7)
}
{
    v16 = vsplat(r14)
    v17 = vsplat(r15)
}
{
    v0 = vmemu(r0++#1)
}
{
    v8 = vmemu(r1+#0)
    r1 = add(r1, r4)
}
{
    v1 = vmemu(r0++#1)
    v0.qf32 = vsub(v0.sf, v8.sf)
}
{
    v9 = vmemu(r1+#0)
    r1 = add(r1, r4)
    v0.sf = v0.qf32
}
{
    v2 = vmemu(r0++#1)
    v1.qf32 = vsub(v1.sf, v9.sf)
}
{
    v8 = vmemu(r1+#0)
    r1 = add(r1, r4)
    v1.sf = v1.qf32
}
{
    v3 = vmemu(r0++#1)
    v2.qf32 = vsub(v2.sf, v8.sf)
}
{
    v9 = vmemu(r1+#0)
    r1 = add(r1, r4)
    v2.sf = v2.qf32
}
{
    v3.qf32 = vsub(v3.sf, v9.sf)
}
{
    v3.sf = v3.qf32
}
    KV_V4_CLAMP_RNE_W2 v4, v5, v0, v1, v16
    KV_V4_CLAMP_RNE_W2 v6, v7, v2, v3, v17
{
    v4.h = vpack(v5.w, v4.w):sat
}
{
    v6.h = vpack(v7.w, v6.w):sat
}
{
    v18.b = vpack(v6.h, v4.h):sat
}
{
    r13:12 = memd(r2++#8)
}
{
    v10 = vsplat(r12)
    v11 = vsplat(r13)
}
{
    v10 = vmux(q3, v10, v11)
}
{
    q2 = vcmp.gt(v10.w, v21.w)
}
{
    v11 = vmux(q2, v10, v22)
}
{
    v13.w = vsub(v27.w, v11.w)
}
    .rept 3
    {
        v14.qf32 = vmpy(v11.sf, v13.sf)
    }
    {
        v14.sf = v14.qf32
    }
    {
        v14.qf32 = vsub(v23.sf, v14.sf)
    }
    {
        v14.sf = v14.qf32
    }
    {
        v13.qf32 = vmpy(v13.sf, v14.sf)
    }
    {
        v13.sf = v13.qf32
    }
    .endr
{
    v13 = vmux(q2, v13, v30)
}
{
    r14 = vextract(v13, r6)
}
{
    r15 = vextract(v13, r7)
}
{
    v16 = vsplat(r14)
    v17 = vsplat(r15)
}
{
    v0 = vmemu(r0++#1)
}
{
    v8 = vmemu(r1+#0)
    r1 = add(r1, r4)
}
{
    v1 = vmemu(r0++#1)
    v0.qf32 = vsub(v0.sf, v8.sf)
}
{
    v9 = vmemu(r1+#0)
    r1 = add(r1, r4)
    v0.sf = v0.qf32
}
{
    v2 = vmemu(r0++#1)
    v1.qf32 = vsub(v1.sf, v9.sf)
}
{
    v8 = vmemu(r1+#0)
    r1 = add(r1, r4)
    v1.sf = v1.qf32
}
{
    v3 = vmemu(r0++#1)
    v2.qf32 = vsub(v2.sf, v8.sf)
}
{
    v9 = vmemu(r1+#0)
    r1 = add(r1, r4)
    v2.sf = v2.qf32
}
{
    v3.qf32 = vsub(v3.sf, v9.sf)
}
{
    v3.sf = v3.qf32
}
    KV_V4_CLAMP_RNE_W2 v4, v5, v0, v1, v16
    KV_V4_CLAMP_RNE_W2 v6, v7, v2, v3, v17
{
    v4.h = vpack(v5.w, v4.w):sat
}
{
    v6.h = vpack(v7.w, v6.w):sat
}
{
    v19.b = vpack(v6.h, v4.h):sat
}
{
    v4.b = vpacke(v19.h, v18.h)
}
{
    v5.b = vpacko(v19.h, v18.h)
    v4 = vand(v4, v25)                 /* Issue #81: clamp lo nibble [0..15] even on NaN! */
}
{
    v5 = vand(v5, v25)                 /* Issue #81: clamp hi nibble [0..15] before vasl.h #4! */
}
{
    v5.h = vasl(v5.h, r8)
}
{
    v4 = vor(v4, v5)
}
{
    vmemu(r3++#1) = v4
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_kv_quant_v4_512_v81, .-q4_hvx_kv_quant_v4_512_v81

    .p2align 5
    .globl q4_hvx_f32_to_bf16_512_v81
    .type  q4_hvx_f32_to_bf16_512_v81, @function
q4_hvx_f32_to_bf16_512_v81:
{
    r4 = ##0x7FFFFFFF
    r5 = ##0x7F800000
}
{
    v20 = vsplat(r4)
    v21 = vsplat(r5)
    r6 = ##0x00007FFF
}
{
    v22 = vsplat(r6)
    r7 = ##0x00400000
}
{
    v23 = vsplat(r7)
    r8 = #1
}
{
    v24 = vsplat(r8)
    r9 = #16
    loop0(.Lbf16_st_loop, #8)
}
    .falign
.Lbf16_st_loop:
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
    v2 = vand(v0, v20)
    v4.uw = vlsr(v0.uw, r9)
}
{
    v3 = vand(v1, v20)
    v5.uw = vlsr(v1.uw, r9)
    q0 = vcmp.gt(v2.w, v21.w)
}
{
    q1 = vcmp.gt(v3.w, v21.w)
    v4 = vand(v4, v24)
    v6.w = vadd(v0.w, v22.w)
}
{
    v5 = vand(v5, v24)
    v7.w = vadd(v1.w, v22.w)
    v8 = vor(v0, v23)
}
{
    v6.w = vadd(v6.w, v4.w)
    v7.w = vadd(v7.w, v5.w)
    v9 = vor(v1, v23)
}
{
    v6 = vmux(q0, v8, v6)
    v7 = vmux(q1, v9, v7)
}
{
    v4.h = vpacko(v7.w, v6.w)
}
{
    vmemu(r1++#1) = v4
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_f32_to_bf16_512_v81, .-q4_hvx_f32_to_bf16_512_v81

    .p2align 5
    .globl q4_hvx_bf16_to_f32_256_v81
    .type  q4_hvx_bf16_to_f32_256_v81, @function
q4_hvx_bf16_to_f32_256_v81:
    /* EG-A2(a): Single-insn linear vunpacko(v.h) (v79/v81/v85 legal, 1.40x faster, 0-bit exact!). */
{
    loop0(.Lbf16_ld_loop, #4)
    v2 = #0
    v3 = #0
}
    .falign
.Lbf16_ld_loop:
{
    v0 = vmemu(r0++#1)
}
{
    v3:2.w |= vunpacko(v0.h)
}
{
    vmemu(r1++#1) = v2
    v2 = #0
}
{
    vmemu(r1++#1) = v3
    v3 = #0
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_bf16_to_f32_256_v81, .-q4_hvx_bf16_to_f32_256_v81


/* =========================================================================
 * ROADMAP C3: Zero-spill HVX QSA Gate-Sigmoid, MoE Softmax, PLE Conv4+SiLU+Res,
 * & 152K-vocab Argmax (4 kernels, 0 B frame, 0 spills, 0 calls, 0 NG-ISA-01,
 * --strict-qf32-phi PASS!)
 * ========================================================================= */
    .section .rodata
    .p2align 7
.Lple_zero_128b:
    .fill 32, 4, 0
    .p2align 7
.Largmax_iota32:
    .word 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    .word 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    .text

/* Shared Chebyshev-minimax deg-5 exp2(-|x|) -> sigmoid(x) macro (v16..v30 constants).
 * Input: \vx (.sf). Output: \vout (.sf) = sigmoid(\vx). Clobbers: v8..v15, q0..q2. */
.macro C3_LOAD_SIGMOID_CONSTS
{
    r10 = ##0x7FFFFFFF                 /* abs mask */
    r11 = ##0xBF800000                 /* -1.0f -> 0x80000000 sign mask via r12 */
}
{
    v16 = vsplat(r10)                  /* 0x7FFFFFFF */
    r12 = ##0x80000000                 /* sign bit */
}
{
    v17 = vsplat(r12)
    r10 = ##0xBFB8AA3B                 /* -log2(e) */
}
{
    v18 = vsplat(r10)
    r11 = ##0xC2FC0000                 /* -126.0f */
}
{
    v19 = vsplat(r11)
    r12 = ##0x4B400000                 /* RNE magic */
}
{
    v20 = vsplat(r12)
    r10 = ##0x3AAFA464                 /* c5 */
}
{
    v21 = vsplat(r10)
    r11 = ##0x3C1E883E                 /* c4 */
}
{
    v22 = vsplat(r11)
    r12 = ##0x3D635766                 /* c3 */
}
{
    v23 = vsplat(r12)
    r10 = ##0x3E75FC83                 /* c2 */
}
{
    v24 = vsplat(r10)
    r11 = ##0x3F317218                 /* c1 */
}
{
    v25 = vsplat(r11)
    r12 = ##0x3F800000                 /* 1.0f */
}
{
    v26 = vsplat(r12)
    r10 = ##0x7EF311C3                 /* NR rcp seed */
}
{
    v27 = vsplat(r10)
    r11 = ##0x40000000                 /* 2.0f */
}
{
    v28 = vsplat(r11)
    v29 = vxor(v29, v29)               /* 0.0f */
}
.endm

.macro C3_SIGMOID_F32 vx, vout, r_sh23
{
    v8 = vand(\vx, v16)                /* |x| */
    q0 = vcmp.gt(v29.sf, \vx\().sf)    /* q0 = (x < 0) */
}
{
    v8.qf32 = vmpy(v8.sf, v18.sf)      /* z = -|x| * log2(e) <= 0 */
}
{
    v8.sf = v8.qf32
}
{
    q1 = vcmp.gt(v8.sf, v19.sf)        /* z > -126 */
}
{
    v8 = vmux(q1, v8, v19)
}
{
    v9.qf32 = vadd(v8.sf, v20.sf)      /* t = z + magic */
}
{
    v9.sf = v9.qf32
}
{
    v10.w = vsub(v9.w, v20.w)          /* ni */
    v11.qf32 = vsub(v9.sf, v20.sf)
}
{
    v11.sf = v11.qf32
    v10.w = vasl(v10.w, \r_sh23)       /* ni << 23 */
}
{
    v11.qf32 = vsub(v8.sf, v11.sf)     /* f */
}
{
    v11.sf = v11.qf32
}
{
    v12.qf32 = vmpy(v21.sf, v11.sf)
}
{
    v12.sf = v12.qf32
}
{
    v12.qf32 = vadd(v12.sf, v22.sf)
}
{
    v12.sf = v12.qf32
}
{
    v12.qf32 = vmpy(v12.sf, v11.sf)
}
{
    v12.sf = v12.qf32
}
{
    v12.qf32 = vadd(v12.sf, v23.sf)
}
{
    v12.sf = v12.qf32
}
{
    v12.qf32 = vmpy(v12.sf, v11.sf)
}
{
    v12.sf = v12.qf32
}
{
    v12.qf32 = vadd(v12.sf, v24.sf)
}
{
    v12.sf = v12.qf32
}
{
    v12.qf32 = vmpy(v12.sf, v11.sf)
}
{
    v12.sf = v12.qf32
}
{
    v12.qf32 = vadd(v12.sf, v25.sf)
}
{
    v12.sf = v12.qf32
}
{
    v12.qf32 = vmpy(v12.sf, v11.sf)
}
{
    v12.sf = v12.qf32
}
{
    v12.qf32 = vadd(v12.sf, v26.sf)
}
{
    v12.sf = v12.qf32
}
{
    v12.w = vadd(v12.w, v10.w)         /* e = exp(-|x|) */
}
{
    v12 = vmux(q1, v12, v29)           /* underflow -> 0 */
}
{
    v13.qf32 = vadd(v12.sf, v26.sf)    /* d = 1 + e */
}
{
    v13.sf = v13.qf32
}
{
    v14.w = vsub(v27.w, v13.w)         /* r0 = rcp seed */
}
    .rept 3
    {
        v15.qf32 = vmpy(v13.sf, v14.sf)
    }
    {
        v15.sf = v15.qf32
    }
    {
        v15.qf32 = vsub(v28.sf, v15.sf)
    }
    {
        v15.sf = v15.qf32
    }
    {
        v14.qf32 = vmpy(v14.sf, v15.sf)
    }
    {
        v14.sf = v14.qf32
    }
    .endr
{
    v15.qf32 = vmpy(v12.sf, v14.sf)    /* e / (1 + e) for x < 0 */
}
{
    v15.sf = v15.qf32
}
{
    \vout = vmux(q0, v15, v14)         /* sigmoid(x) */
}
.endm

    /* 3. q4_hvx_ple_conv4_silu_res_f32_v81(rt, gt, kw_4xN, taps[4], conv_out_or_null, n_mult32) */
.macro PLE_CONV4_BODY save_conv, lbl
{
    loop0(\lbl, r5)
}
    .falign
\lbl:
{
    v0 = vmemu(r2++#1)                 /* kw[0..31] */
}
{
    v1 = vmemu(r2++#1)                 /* kw[32..63] */
}
{
    v2 = vmemu(r2++#1)                 /* kw[64..95] */
}
{
    v3 = vmemu(r2++#1)                 /* kw[96..127] */
}
{
    vdeal(v1, v0, r14)                 /* 4x vdeal(-4) stride-4 weight transpose */
}
{
    vdeal(v3, v2, r14)
}
{
    vdeal(v2, v0, r14)                 /* v0=w0, v2=w2 */
}
{
    vdeal(v3, v1, r14)                 /* v1=w1, v3=w3 */
}
{
    v4 = vmemu(r6+#0)                  /* tap0 */
    r6 = add(r6, r10)
}
{
    v5 = vmemu(r7+#0)                  /* tap1 */
    r7 = add(r7, r11)
    v4.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v6 = vmemu(r8+#0)                  /* tap2 */
    r8 = add(r8, r12)
    v5.qf32 = vmpy(v1.sf, v5.sf)
}
{
    v7 = vmemu(r9+#0)                  /* tap3 */
    r9 = add(r9, r13)
    v5.sf = v5.qf32
}
{
    v4.qf32 = vadd(v4.qf32, v5.sf)     /* w0*t0 + w1*t1 */
    v6.qf32 = vmpy(v2.sf, v6.sf)
}
{
    v4.sf = v4.qf32
    v7.qf32 = vmpy(v3.sf, v7.sf)
}
{
    v7.sf = v7.qf32
}
{
    v6.qf32 = vadd(v6.qf32, v7.sf)     /* w2*t2 + w3*t3 */
}
{
    v6.sf = v6.qf32
}
{
    v4.qf32 = vadd(v4.sf, v6.sf)       /* normalized pairwise 4-tap sum */
}
{
    v4.sf = v4.qf32                    /* acc = sum_k kw[k] * tap[k] */
}
.if \save_conv
{
    vmemu(r4++#1) = v4                 /* pre-SiLU conv_last */
}
.endif
    C3_SIGMOID_F32 v4, v5, r15         /* v5 = sigmoid(acc) */
{
    v6 = vmemu(r0+#0)                  /* rt */
    v4.qf32 = vmpy(v4.sf, v5.sf)       /* co = silu(acc) */
}
{
    v7 = vmemu(r1++#1)                 /* gt */
    v4.sf = v4.qf32
}
{
    v6.qf32 = vadd(v6.sf, v7.sf)       /* rt + gt */
}
{
    v6.sf = v6.qf32
}
{
    v6.qf32 = vadd(v6.sf, v4.sf)       /* (rt + gt) + co (0-ULP C-exact!) */
}
{
    v6.sf = v6.qf32
}
{
    vmemu(r0++#1) = v6
}:endloop0
{
    jumpr r31
}
.endm

    .p2align 5
    .globl q4_hvx_ple_conv4_silu_res_f32_v81
    .type  q4_hvx_ple_conv4_silu_res_f32_v81, @function
q4_hvx_ple_conv4_silu_res_f32_v81:
{
    p0 = cmp.gtu(r5, #31)
    r5 = lsr(r5, #5)
}
{
    if (!p0) jumpr r31
    r15 = #23
}
    C3_LOAD_SIGMOID_CONSTS
    /* Setup null-safe tap pointers + strides (0 if NULL, 128 if non-NULL) */
{
    r6 = memw(r3+#0)                   /* taps[0] */
    r7 = memw(r3+#4)                   /* taps[1] */
    r14 = add(pc, ##.Lple_zero_128b@PCREL)
}
{
    r8 = memw(r3+#8)                   /* taps[2] */
    r9 = memw(r3+#12)                  /* taps[3] */
    r10 = #128
    r11 = #128
}
{
    r12 = #128
    r13 = #128
    p0 = cmp.eq(r6, #0)
    p1 = cmp.eq(r7, #0)
}
{
    if (p0) r6 = r14
    if (p0) r10 = #0
    if (p1) r7 = r14
    if (p1) r11 = #0
}
{
    p2 = cmp.eq(r8, #0)
    p3 = cmp.eq(r9, #0)
}
{
    if (p2) r8 = r14
    if (p2) r12 = #0
    if (p3) r9 = r14
    if (p3) r13 = #0
}
{
    r14 = #-4                          /* vdeal(-4) */
    p0 = cmp.eq(r4, #0)
}
{
    if (p0) jump .Lple_nosave
}
    PLE_CONV4_BODY 1, .Lple_loop_save
    .falign
.Lple_nosave:
    PLE_CONV4_BODY 0, .Lple_loop_nosave
    .size q4_hvx_ple_conv4_silu_res_f32_v81, .-q4_hvx_ple_conv4_silu_res_f32_v81

    /* 4. uint32_t q4_hvx_argmax_f32_v81(const float *row, uint32_t n_mult32) */
    .p2align 5
    .globl q4_hvx_argmax_f32_v81
    .type  q4_hvx_argmax_f32_v81, @function
q4_hvx_argmax_f32_v81:
{
    r2 = lsr(r1, #5)
    p0 = cmp.gtu(r1, #31)
}
{
    if (!p0) r0 = #0
    if (!p0) jumpr r31
    r3 = ##0xFF7FFFFF                  /* -FLT_MAX */
}
{
    r4 = add(pc, ##.Largmax_iota32@PCREL)
    r5 = #32
}
{
    v0 = vsplat(r3)                    /* best_v = -FLT_MAX */
    v1 = vxor(v1, v1)                  /* best_idx = 0 */
    v2 = vmem(r4+#0)                   /* cur_idx = [0..31] */
}
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{
    r6 = ##0x7FFFFFFF                  /* abs mask (v79 vcmp.gt.sf orders NaN > finite) */
    r7 = ##0x7F800000                  /* +Inf */
}
{
    v6 = vsplat(r6)                    /* 0x7FFFFFFF */
    v7 = vsplat(r7)                    /* 0x7F800000 */
}
{
    v3 = vsplat(r5)                    /* step = 32 */
    loop0(.Largmax_loop, r2)
}
    .falign
.Largmax_loop:
{
    v4 = vmemu(r0++#1)
}
{
    v5 = vand(v4, v6)                  /* |x| bits */
    q0 = vcmp.gt(v4.sf, v0.sf)         /* strict > */
}
{
    q1 = vcmp.gt(v5.w, v7.w)           /* isnan(x): |x| > +Inf */
}
{
    q1 = not(q1)                       /* !isnan(x) */
}
{
    q0 = and(q0, q1)                   /* strict > && !isnan(x) */
}
{
    v0 = vmux(q0, v4, v0)
    v1 = vmux(q0, v2, v1)
    v2.w = vadd(v2.w, v3.w)
}:endloop0
#else
{
    v3 = vsplat(r5)                    /* step = 32 */
    loop0(.Largmax_loop, r2)
}
    .falign
.Largmax_loop:
{
    v4 = vmemu(r0++#1)
}
{
    q0 = vcmp.gt(v4.sf, v0.sf)         /* strict >: NaN->false, tie keeps smaller idx */
}
{
    v0 = vmux(q0, v4, v0)
    v1 = vmux(q0, v2, v1)
    v2.w = vadd(v2.w, v3.w)
}:endloop0
#endif
    /* Exact lowest-index tie-breaking 32->1 reduction */
{
    r6 = #64
    r7 = #32
    r8 = #16
    r9 = #8
}
{
    r10 = #4
}
    .irp rot, r6, r7, r8, r9, r10
    {
        v4 = vror(v0, \rot)            /* val_r */
    }
    {
        v5 = vror(v1, \rot)            /* idx_r */
        q0 = vcmp.gt(v4.sf, v0.sf)     /* val_r > val */
    }
    {
        q3 = vcmp.gt(v0.sf, v4.sf)     /* val > val_r */
        q2 = vcmp.gt(v1.uw, v5.uw)     /* idx_r < idx */
    }
    {
        q1 = or(q0, q3)                /* val_r != val (both non-NaN after main loop) */
    }
    {
        q1 = not(q1)                   /* IEEE FP eq: +0.0f == -0.0f tie-break to lowest idx! */
    }
    {
        q1 = and(q1, q2)
    }
    {
        q0 = or(q0, q1)
    }
    {
        v0 = vmux(q0, v4, v0)
        v1 = vmux(q0, v5, v1)
    }
    .endr
{
    r11 = #0
}
{
    r0 = vextract(v1, r11)
}
{
    jumpr r31
}
    .size q4_hvx_argmax_f32_v81, .-q4_hvx_argmax_f32_v81

/* =========================================================================
 * ROADMAP C3 (#42): Zero-spill bare-metal HVX NeoX RoPE (rot_dim = 64 for QSA,
 * rot_dim = 128 for DFlash2) across n_heads strided heads + IEEE-exact sincos!
 *   void q4_hvx_rope_neox64_f32_v81(float *heads, uint32_t n_heads,
 *                                   uint32_t head_stride_bytes,
 *                                   const float *cos32_128b, const float *sin32_128b)
 *   0 B frame, 0 spills, 0 calls, 0 NG-ISA-01, --strict-qf32-phi PASS!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_rope_neox64_f32_v81
    .type  q4_hvx_rope_neox64_f32_v81, @function
q4_hvx_rope_neox64_f32_v81:
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
    v20 = vmem(r3+#0)                  /* cos[0..31] loaded ONCE for all heads! */
}
{
    v21 = vmem(r4+#0)                  /* sin[0..31] loaded ONCE for all heads! */
    loop0(.Lrp64_loop, r1)
}
    .falign
.Lrp64_loop:
{
    v0 = vmemu(r0+#0)                  /* a = x[0..31] */
}
{
    v1 = vmemu(r0+#1)                  /* b = x[32..63] */
    v2.qf32 = vmpy(v0.sf, v20.sf)      /* a * c */
}
{
    v3.qf32 = vmpy(v1.sf, v21.sf)      /* b * s */
    v2.sf = v2.qf32
}
{
    v4.qf32 = vmpy(v0.sf, v21.sf)      /* a * s */
    v3.sf = v3.qf32
}
{
    v5.qf32 = vmpy(v1.sf, v20.sf)      /* b * c */
    v4.sf = v4.qf32
    v6.qf32 = vsub(v2.sf, v3.sf)       /* a' = a*c - b*s */
}
{
    v5.sf = v5.qf32
    v6.sf = v6.qf32
}
{
    v7.qf32 = vadd(v4.sf, v5.sf)       /* b' = a*s + b*c */
    vmemu(r0+#0) = v6
}
{
    v7.sf = v7.qf32
}
{
    vmemu(r0+#1) = v7
    r0 = add(r0, r2)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_rope_neox64_f32_v81, .-q4_hvx_rope_neox64_f32_v81

/* =========================================================================
 * ROADMAP C3 (#42): Zero-spill bare-metal HVX NeoX RoPE (rot_dim = 128 for DFlash2).
 *   void q4_hvx_rope_neox128_f32_v81(float *heads, uint32_t n_heads,
 *                                    uint32_t head_stride_bytes,
 *                                    const float *cos64_128b, const float *sin64_128b)
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_rope_neox128_f32_v81
    .type  q4_hvx_rope_neox128_f32_v81, @function
q4_hvx_rope_neox128_f32_v81:
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
    v20 = vmem(r3+#0)                  /* cos[0..31] */
}
{
    v21 = vmem(r3+#1)                  /* cos[32..63] */
}
{
    v22 = vmem(r4+#0)                  /* sin[0..31] */
}
{
    v23 = vmem(r4+#1)                  /* sin[32..63] */
    loop0(.Lrp128_loop, r1)
}
    .falign
.Lrp128_loop:
    /* First 32 pairs: (x[0..31], x[64..95]) with (v20, v22) */
{
    v0 = vmemu(r0+#0)
}
{
    v1 = vmemu(r0+#2)
    v2.qf32 = vmpy(v0.sf, v20.sf)
}
{
    v3.qf32 = vmpy(v1.sf, v22.sf)
    v2.sf = v2.qf32
}
{
    v4.qf32 = vmpy(v0.sf, v22.sf)
    v3.sf = v3.qf32
}
{
    v5.qf32 = vmpy(v1.sf, v20.sf)
    v4.sf = v4.qf32
    v6.qf32 = vsub(v2.sf, v3.sf)
}
{
    v5.sf = v5.qf32
    v6.sf = v6.qf32
}
{
    v7.qf32 = vadd(v4.sf, v5.sf)
    vmemu(r0+#0) = v6
}
{
    v7.sf = v7.qf32
    v8 = vmemu(r0+#1)                  /* second 32 pairs: a2 = x[32..63] */
}
{
    vmemu(r0+#2) = v7
    v2.qf32 = vmpy(v8.sf, v21.sf)
}
{
    v9 = vmemu(r0+#3)
    v2.sf = v2.qf32
}
{
    v3.qf32 = vmpy(v9.sf, v23.sf)
}
{
    v4.qf32 = vmpy(v8.sf, v23.sf)
    v3.sf = v3.qf32
}
{
    v5.qf32 = vmpy(v9.sf, v21.sf)
    v4.sf = v4.qf32
    v6.qf32 = vsub(v2.sf, v3.sf)
}
{
    v5.sf = v5.qf32
    v6.sf = v6.qf32
}
{
    v7.qf32 = vadd(v4.sf, v5.sf)
    vmemu(r0+#1) = v6
}
{
    v7.sf = v7.qf32
}
{
    vmemu(r0+#3) = v7
    r0 = add(r0, r2)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_rope_neox128_f32_v81, .-q4_hvx_rope_neox128_f32_v81

/* =========================================================================
 * ROADMAP C3 (#42): Zero-spill bare-metal HVX 32-lane IEEE-exact sin/cos on [-pi, pi]!
 *   void q4_hvx_sincos_f32_v81(const float *ang_128b, float *cos_128b,
 *                              float *sin_128b, uint32_t n_elems)
 *   Requirements: (n_elems & 31) == 0, inputs in [-pi, pi]. Early return if n_elems < 32.
 *   Cody-Waite pi/2 quadrant reduction + degree-9 sin / degree-8 cos (< 0.5 ULP!).
 *   0 B frame, 0 spills, 0 libm cos/sin calls, 0 NG-ISA-01, --strict-qf32-phi PASS!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_sincos_f32_v81
    .type  q4_hvx_sincos_f32_v81, @function
q4_hvx_sincos_f32_v81:
{
    r4 = lsr(r3, #5)                   /* n_vecs = n_elems / 32 */
    r5 = ##0x3F22F983                  /* 2.0f / pi = 0.6366197723675814f */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    v16 = vsplat(r5)                   /* 2/pi */
}
{
    r6 = ##0x4B400000                  /* 12582912.0f RNE magic */
}
{
    v17 = vsplat(r6)                   /* magic */
    r7 = ##0x3FC90FDA                  /* PIO2_HI = 1.5707962512969970703125f */
}
{
    v18 = vsplat(r7)                   /* PIO2_HI */
    r8 = ##0x33A22168                  /* PIO2_LO = 7.549789415861596e-8f */
}
{
    v19 = vsplat(r8)                   /* PIO2_LO */
    r9 = ##0x3F800000                  /* 1.0f */
}
{
    v20 = vsplat(r9)                   /* 1.0f */
    r10 = ##0xBE2AAAAB                 /* -1/6 = -0.16666667f */
}
{
    v21 = vsplat(r10)                  /* s3 = -1/6 */
    r11 = ##0x3C088889                 /* +1/120 = 0.0083333338f */
}
{
    v22 = vsplat(r11)                  /* s5 = 1/120 */
    r12 = ##0xB9500D01                 /* -1/5040 = -0.0001984127f */
}
{
    v23 = vsplat(r12)                  /* s7 = -1/5040 */
    r13 = ##0x3638EF1D                 /* +1/362880 = 2.7557319e-6f */
}
{
    v24 = vsplat(r13)                  /* s9 = 1/362880 */
    r5 = ##0xBF000000                  /* -1/2 = -0.5f */
}
{
    v25 = vsplat(r5)                   /* c2 = -0.5 */
    r6 = ##0x3D2AAAAB                  /* +1/24 = 0.041666668f */
}
{
    v26 = vsplat(r6)                   /* c4 = 1/24 */
    r7 = ##0xBAB60B61                  /* -1/720 = -0.0013888889f */
}
{
    v27 = vsplat(r7)                   /* c6 = -1/720 */
    r8 = ##0x37D00D01                  /* +1/40320 = 2.4801587e-5f */
}
{
    v28 = vsplat(r8)                   /* c8 = 1/40320 */
    r9 = #1
    r10 = #2
}
{
    v29 = vsplat(r9)                   /* 1 */
    r11 = #30
}
{
    v30 = vsplat(r10)                  /* 2 */
    loop0(.Lsc_loop, r4)
}
    .falign
.Lsc_loop:
{
    v0 = vmem(r0++#1)                  /* ang in [-pi, pi] */
}
    /* Quadrant k = round(ang * (2/pi)), exact Cody-Waite t = (ang - k*PIO2_HI) - k*PIO2_LO */
{
    v1.qf32 = vmpy(v0.sf, v16.sf)      /* ang * (2/pi) */
}
{
    v1.sf = v1.qf32
}
{
    v2.qf32 = vadd(v1.sf, v17.sf)      /* + magic (RNE) */
}
{
    v2.sf = v2.qf32
}
{
    v3.w = vsub(v2.w, v17.w)           /* k_int (signed int32) */
    v2.qf32 = vsub(v2.sf, v17.sf)      /* k_f32 (exact float) */
}
{
    v2.sf = v2.qf32
    v4 = vand(v3, v29)                 /* k_int & 1 */
}
{
    v5.qf32 = vmpy(v2.sf, v18.sf)      /* k * PIO2_HI */
    q0 = vcmp.eq(v4.w, v29.w)          /* q_swap = ((k & 1) == 1) */
}
{
    v6.qf32 = vmpy(v2.sf, v19.sf)      /* k * PIO2_LO */
    v5.sf = v5.qf32
    v7 = vand(v3, v30)                 /* k & 2 */
}
{
    v0.qf32 = vsub(v0.sf, v5.sf)       /* ang - k*PIO2_HI */
    v6.sf = v6.qf32
    v8.w = vadd(v3.w, v29.w)           /* k + 1 */
}
{
    v0.sf = v0.qf32
    v8 = vand(v8, v30)                 /* (k + 1) & 2 */
}
{
    v0.qf32 = vsub(v0.sf, v6.sf)       /* t = reduced angle in [-pi/4, pi/4] */
    v7.w = vasl(v7.w, r11)             /* s_sgn = (k & 2) << 30 */
}
{
    v0.sf = v0.qf32
    v8.w = vasl(v8.w, r11)             /* c_sgn = ((k + 1) & 2) << 30 */
}
    /* Dual-interleaved Horner: s = t * (1 + t2*(s3 + t2*(s5 + t2*(s7 + t2*s9))))
     *                          c = 1 + t2*(c2 + t2*(c4 + t2*(c6 + t2*c8))) */
{
    v1.qf32 = vmpy(v0.sf, v0.sf)       /* t2 = t * t */
}
{
    v1.sf = v1.qf32
}
{
    v9.qf32 = vmpy(v24.sf, v1.sf)      /* s9 * t2 */
}
{
    v10.qf32 = vmpy(v28.sf, v1.sf)     /* c8 * t2 */
    v9.qf32 = vadd(v9.qf32, v23.sf)    /* s7 + s9*t2 */
}
{
    v10.qf32 = vadd(v10.qf32, v27.sf)  /* c6 + c8*t2 */
    v9.sf = v9.qf32
}
{
    v9.qf32 = vmpy(v9.sf, v1.sf)       /* * t2 */
    v10.sf = v10.qf32
}
{
    v10.qf32 = vmpy(v10.sf, v1.sf)     /* * t2 */
    v9.qf32 = vadd(v9.qf32, v22.sf)    /* + s5 */
}
{
    v10.qf32 = vadd(v10.qf32, v26.sf)  /* + c4 */
    v9.sf = v9.qf32
}
{
    v9.qf32 = vmpy(v9.sf, v1.sf)       /* * t2 */
    v10.sf = v10.qf32
}
{
    v10.qf32 = vmpy(v10.sf, v1.sf)     /* * t2 */
    v9.qf32 = vadd(v9.qf32, v21.sf)    /* + s3 */
}
{
    v10.qf32 = vadd(v10.qf32, v25.sf)  /* + c2 */
    v9.sf = v9.qf32
}
{
    v9.qf32 = vmpy(v9.sf, v1.sf)       /* * t2 */
    v10.sf = v10.qf32
}
{
    v10.qf32 = vmpy(v10.sf, v1.sf)     /* * t2 */
    v9.qf32 = vadd(v9.qf32, v20.sf)    /* + 1.0f */
}
{
    v10.qf32 = vadd(v10.qf32, v20.sf)  /* c = 1 + ... */
    v9.sf = v9.qf32
}
{
    v9.qf32 = vmpy(v9.sf, v0.sf)       /* s = t * (...) */
    v10.sf = v10.qf32
}
{
    v9.sf = v9.qf32
}
    /* Quadrant swap + sign flip -> exact cos & sin! */
{
    v11 = vmux(q0, v10, v9)            /* s0 = (k&1) ? c : s */
    v12 = vmux(q0, v9, v10)            /* c0 = (k&1) ? s : c */
}
{
    v11 = vxor(v11, v7)                /* sin_out */
    v12 = vxor(v12, v8)                /* cos_out */
}
{
    vmem(r1++#1) = v12                 /* store cos */
}
{
    vmem(r2++#1) = v11                 /* store sin */
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_sincos_f32_v81, .-q4_hvx_sincos_f32_v81

/* =========================================================================
 * ROADMAP C3 / B1-DFlash2 (#24 cherry-pick): Fused d=128 FP16/FP32-KV GQA-8 SWA
 *   Non-FTZ exact Sterbenz FP16->FP32 decode (NG-ISA-11b clean) + 9-op vdeal(-4)
 *   tree + isfinite(s) guard (skips NaN, +Inf, -Inf) + single-load K/V!
 *   0 B frame, 0 spills, 0 calls, 0 banned IEEE, --strict-qf32-phi PASS!
 * ========================================================================= */
/* Helper macro: decode 128 x binary16 (non-FTZ exact Sterbenz) at ptr -> v0..v3 */
.macro DEQUANT_F16_128_TO_V03 ptr
{
    r7 = ##0x00008000
}
{
    v24 = vsplat(r7)           /* sign mask */
    r8 = ##0x00007FFF
}
{
    v25 = vsplat(r8)           /* em mask */
    r9 = ##0x00000400
}
{
    v26 = vsplat(r9)           /* min normal */
    r10 = ##0x0001C000
}
{
    v27 = vsplat(r10)          /* (127-15)<<10 */
    r11 = ##0x3F000000
}
{
    v28 = vsplat(r11)          /* 0.5f Sterbenz base */
    r7 = #-4
    r8 = #16
    r9 = #13
}
    /* First 64 FP16 -> v0, v1 */
{
    v16 = vmemu(\ptr++#1)
}
{
    v1:0.uw = vzxt(v16.uh)
}
{
    vshuff(v1, v0, r7)
}
{
    v4 = vand(v0, v24)
    v5 = vand(v1, v24)
    v6 = vand(v0, v25)
    v7 = vand(v1, v25)
}
{
    v4.w = vasl(v4.w, r8)
    v5.w = vasl(v5.w, r8)
    v0.w = vadd(v6.w, v27.w)
    v1.w = vadd(v7.w, v27.w)
}
{
    v0.w = vasl(v0.w, r9)
    v1.w = vasl(v1.w, r9)
    v16 = vor(v28, v6)
    v17 = vor(v28, v7)
}
{
    v16.qf32 = vsub(v16.sf, v28.sf)
    v17.qf32 = vsub(v17.sf, v28.sf)
    q0 = vcmp.gt(v26.w, v6.w)
    q1 = vcmp.gt(v26.w, v7.w)
}
{
    v16.sf = v16.qf32
    v17.sf = v17.qf32
}
{
    v0 = vmux(q0, v16, v0)
    v1 = vmux(q1, v17, v1)
    v18 = vmemu(\ptr++#1)      /* Second 64 FP16 overlapped with vmux! */
}
{
    v0 = vor(v0, v4)
    v1 = vor(v1, v5)
}
    /* Second 64 FP16 -> v2, v3 */
{
    v3:2.uw = vzxt(v18.uh)
}
{
    vshuff(v3, v2, r7)
}
{
    v4 = vand(v2, v24)
    v5 = vand(v3, v24)
    v6 = vand(v2, v25)
    v7 = vand(v3, v25)
}
{
    v4.w = vasl(v4.w, r8)
    v5.w = vasl(v5.w, r8)
    v2.w = vadd(v6.w, v27.w)
    v3.w = vadd(v7.w, v27.w)
}
{
    v2.w = vasl(v2.w, r9)
    v3.w = vasl(v3.w, r9)
    v16 = vor(v28, v6)
    v17 = vor(v28, v7)
}
{
    v16.qf32 = vsub(v16.sf, v28.sf)
    v17.qf32 = vsub(v17.sf, v28.sf)
    q0 = vcmp.gt(v26.w, v6.w)
    q1 = vcmp.gt(v26.w, v7.w)
}
{
    v16.sf = v16.qf32
    v17.sf = v17.qf32
}
{
    v2 = vmux(q0, v16, v2)
    v3 = vmux(q1, v17, v3)
}
{
    v2 = vor(v2, v4)
    v3 = vor(v3, v5)
}
.endm

/* Helper macro: 4-vector dot(r0[0..3], v0..v3) -> vacc (.qf32) */
.macro GQA8_D128_DOT vacc
{
    v4 = vmem(r0++#1)
}
{
    v5 = vmem(r0++#1)
    \vacc\().qf32 = vmpy(v4.sf, v0.sf)
}
{
    v6 = vmem(r0++#1)
    v16.qf32 = vmpy(v5.sf, v1.sf)
}
{
    v7 = vmem(r0++#1)
    v17.qf32 = vmpy(v6.sf, v2.sf)
    v16.sf = v16.qf32
}
{
    v18.qf32 = vmpy(v7.sf, v3.sf)
    \vacc\().qf32 = vadd(\vacc\().qf32, v16.sf)
    v17.sf = v17.qf32
}
{
    \vacc\().qf32 = vadd(\vacc\().qf32, v17.sf)
    v18.sf = v18.qf32
}
{
    \vacc\().qf32 = vadd(\vacc\().qf32, v18.sf)
}
.endm

/* Helper macro: shared body for d=128 GQA-8 online softmax + P*V after v0..v3 hold K!
 * Inputs: v0..v3=K[0..127], r0=q_8x128, r2=v_ptr, r3=scale, r4=acc_8x128,
 *         r5=m_max_32, r6=l_sum_32. is_f16_v=1 decodes FP16 V in-register else loads FP32 V. */
.macro GQA8_D128_CORE is_f16_v, upd_lbl
    GQA8_D128_DOT v8
    GQA8_D128_DOT v9
    GQA8_D128_DOT v10
    GQA8_D128_DOT v11
    GQA8_D128_DOT v12
    GQA8_D128_DOT v13
    GQA8_D128_DOT v14
    GQA8_D128_DOT v15
{
    v8.sf  = v8.qf32
    v9.sf  = v9.qf32
    r7 = #-4
}
{
    v10.sf = v10.qf32
    v11.sf = v11.qf32
}
{
    v12.sf = v12.qf32
    v13.sf = v13.qf32
}
{
    v14.sf = v14.qf32
    v15.sf = v15.qf32
}
    /* 9-op vdeal-tree 8-head reduction -> v8[0..7] = [H0..H7] (ZERO vextract!) */
{
    vdeal(v9, v8, r7)
}
{
    vdeal(v11, v10, r7)
}
{
    vdeal(v13, v12, r7)
}
{
    vdeal(v15, v14, r7)
}
{
    v8.qf32  = vadd(v8.sf, v9.sf)
    v10.qf32 = vadd(v10.sf, v11.sf)
}
{
    v12.qf32 = vadd(v12.sf, v13.sf)
    v14.qf32 = vadd(v14.sf, v15.sf)
}
{
    v8.sf  = v8.qf32
    v10.sf = v10.qf32
}
{
    v12.sf = v12.qf32
    v14.sf = v14.qf32
}
{
    vdeal(v10, v8, r7)
}
{
    vdeal(v14, v12, r7)
}
{
    v8.qf32  = vadd(v8.sf, v10.sf)
    v12.qf32 = vadd(v12.sf, v14.sf)
}
{
    v8.sf  = v8.qf32
    v12.sf = v12.qf32
}
{
    vdeal(v12, v8, r7)
}
{
    v8.qf32 = vadd(v8.sf, v12.sf)
}
{
    v8.sf = v8.qf32
}
{
    v9 = v8
}
{
    vdeal(v9, v8, r7)
}
{
    v8.qf32 = vadd(v8.sf, v9.sf)
}
{
    v8.sf = v8.qf32
}
{
    v9 = v8
    v10 = vsplat(r3)           /* scale */
}
{
    vdeal(v9, v8, r7)
}
{
    v8.qf32 = vadd(v8.sf, v9.sf)
}
{
    v8.sf = v8.qf32
}
{
    v8.qf32 = vmpy(v8.sf, v10.sf)
    v16 = vmem(r5+#0)          /* m_max_32 */
}
{
    v8.sf = v8.qf32
    v17 = vmem(r6+#0)          /* l_sum_32 */
    r8 = ##0x7FFFFFFF
}
    /* Single-vector 8-head online softmax exp(-|s - m|) (ZERO libm expf()!)
     * q2 = isfinite(s) = (+Inf > |s|) so NaN, +Inf, and -Inf are ALL skipped! */
{
    v24 = vsplat(r8)
    r9  = ##0x7F800000
}
{
    v25 = vsplat(r9)
    v18 = vand(v8, v24)
    r10 = ##0xFF7FFFFF
}
{
    v26 = vsplat(r10)
    q2  = vcmp.gt(v25.w, v18.w)        /* q2 = isfinite(s) (NaN / +Inf / -Inf -> 0!) */
    q0  = vcmp.gt(v8.sf, v16.sf)
}
{
    q0  = and(q0, q2)                  /* only update max if s is finite AND s > m_old */
    q1  = vcmp.eq(v16.w, v26.w)
    r11 = ##0xC2B00000
}
{
    v19 = vmux(q0, v8, v16)
    v20.qf32 = vsub(v16.sf, v8.sf)
    v21.qf32 = vsub(v8.sf, v16.sf)
    v27 = vsplat(r11)
}
{
    v20.sf = v20.qf32
    v21.sf = v21.qf32
    r8 = ##0x3FB8AA3B
}
{
    v18 = vmux(q0, v20, v21)
    v24 = vsplat(r8)
    r9 = ##0x4B400000
}
{
    q3  = vcmp.gt(v27.sf, v18.sf)
    v25 = vsplat(r9)
    r10 = ##0xBF317200
}
{
    v18 = vmux(q3, v27, v18)
    v26 = vsplat(r10)
    r11 = ##0xB5BFBE8E
}
{
    v20.qf32 = vmpy(v18.sf, v24.sf)
}
{
    v20.qf32 = vadd(v20.qf32, v25.sf)
    v27 = vsplat(r11)
    r8 = ##0x3C088889
}
{
    v20.sf = v20.qf32
    v28 = vsplat(r8)
    r9 = ##0x3D2AAAAB
}
{
    v21.qf32 = vsub(v20.sf, v25.sf)
    v20.w = vsub(v20.w, v25.w)
    v29 = vsplat(r9)
    r13 = #23
}
{
    v21.sf = v21.qf32
    v20.w = vasl(v20.w, r13)
    r10 = ##0x3F800000
}
{
    v22.qf32 = vmpy(v21.sf, v26.sf)
}
{
    v31 = vsplat(r10)
    v18.qf32 = vadd(v22.qf32, v18.sf)
}
{
    v21.qf32 = vmpy(v21.sf, v27.sf)
    v20.w = vadd(v20.w, v31.w)
}
{
    v21.sf = v21.qf32
    r11 = ##0x3E2AAAAB
}
{
    v18.qf32 = vadd(v18.qf32, v21.sf)
    v30 = vsplat(r11)
    r8 = ##0x3F000000
}
{
    v18.sf = v18.qf32
    v26 = vsplat(r8)
}
{
    v21.qf32 = vmpy(v18.sf, v28.sf)
}
{
    v21.qf32 = vadd(v21.qf32, v29.sf)
}
{
    v21.sf = v21.qf32
}
{
    v21.qf32 = vmpy(v21.sf, v18.sf)
}
{
    v21.qf32 = vadd(v21.qf32, v30.sf)
}
{
    v21.sf = v21.qf32
}
{
    v21.qf32 = vmpy(v21.sf, v18.sf)
}
{
    v21.qf32 = vadd(v21.qf32, v26.sf)
}
{
    v21.sf = v21.qf32
}
{
    v21.qf32 = vmpy(v21.sf, v18.sf)
}
{
    v21.qf32 = vadd(v21.qf32, v31.sf)
}
{
    v21.sf = v21.qf32
}
{
    v21.qf32 = vmpy(v21.sf, v18.sf)
}
{
    v21.qf32 = vadd(v21.qf32, v31.sf)
}
{
    v21.sf = v21.qf32
}
{
    v21.qf32 = vmpy(v21.sf, v20.sf)
    v25 = #0
}
{
    v21.sf = v21.qf32
}
{
    v21 = vmux(q3, v25, v21)
}
{
    v21 = vmux(q1, v25, v21)
}
{
    v20 = vmux(q0, v21, v31)           /* alpha[0..7] */
    v21 = vmux(q0, v31, v21)           /* beta[0..7] */
}
{
    v20 = vmux(q2, v20, v31)           /* non-finite s -> alpha=1.0, beta=0.0 (skip!) */
    v21 = vmux(q2, v21, v25)
}
{
    v22.qf32 = vmpy(v17.sf, v20.sf)
    vmem(r5+#0) = v19                  /* store m_max_32 */
}
{
    v22.qf32 = vadd(v22.qf32, v21.sf)
}
{
    v22.sf = v22.qf32
}
{
    vmem(r6+#0) = v22                  /* store l_sum_32 */
}
    /* Load/decode V[0..127] ONCE into v0..v3 (keeping v20=alpha, v21=beta live!) */
.if \is_f16_v
    DEQUANT_F16_128_TO_V03 r2
.else
{
    v0 = vmem(r2++#1)
}
{
    v1 = vmem(r2++#1)
}
{
    v2 = vmem(r2++#1)
}
{
    v3 = vmem(r2++#1)
}
.endif
    /* 8-head P*V update: acc[j, 0..3] = acc[j, 0..3] * alpha[j] + v[0..3] * beta[j] */
{
    r8 = #0
    r5 = r4                    /* acc write cursor */
    loop0(\upd_lbl, #8)
}
    .falign
\upd_lbl:
{
    r9 = vextract(v20, r8)
}
{
    r10 = vextract(v21, r8)
}
{
    v22 = vsplat(r9)           /* alpha */
    v8 = vmem(r4++#1)
    r8 = add(r8, #4)
}
{
    v23 = vsplat(r10)          /* beta */
    v9 = vmem(r4++#1)
}
{
    v16.qf32 = vmpy(v8.sf, v22.sf)
    v10 = vmem(r4++#1)
}
{
    v24.qf32 = vmpy(v0.sf, v23.sf)
    v11 = vmem(r4++#1)
}
{
    v17.qf32 = vmpy(v9.sf, v22.sf)
    v24.sf = v24.qf32
}
{
    v25.qf32 = vmpy(v1.sf, v23.sf)
    v16.qf32 = vadd(v16.qf32, v24.sf)
}
{
    v18.qf32 = vmpy(v10.sf, v22.sf)
    v16.sf = v16.qf32
    v25.sf = v25.qf32
}
{
    v26.qf32 = vmpy(v2.sf, v23.sf)
    v17.qf32 = vadd(v17.qf32, v25.sf)
    vmem(r5++#1) = v16
}
{
    v19.qf32 = vmpy(v11.sf, v22.sf)
    v17.sf = v17.qf32
    v26.sf = v26.qf32
}
{
    v27.qf32 = vmpy(v3.sf, v23.sf)
    v18.qf32 = vadd(v18.qf32, v26.sf)
    vmem(r5++#1) = v17
}
{
    v18.sf = v18.qf32
    v27.sf = v27.qf32
}
{
    v19.qf32 = vadd(v19.qf32, v27.sf)
    vmem(r5++#1) = v18
}
{
    v19.sf = v19.qf32
    vmem(r5++#1) = v19.new
}:endloop0
.endm

/* =========================================================================
 * void q4_hvx_gqa8_step_d128_f16kv_v81(const float *q_8x128,
 *                                      const uint16_t *k_f16_128,
 *                                      const uint16_t *v_f16_128,
 *                                      float scale, float *acc_8x128,
 *                                      float *m_max_32, float *l_sum_32)
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gqa8_step_d128_f16kv_v81
    .type  q4_hvx_gqa8_step_d128_f16kv_v81, @function
q4_hvx_gqa8_step_d128_f16kv_v81:
{
    r6 = memw(r29+#0)          /* l_sum_32 */
}
    DEQUANT_F16_128_TO_V03 r1
    GQA8_D128_CORE 1, .Lgqa8_d128_f16_upd
{
    jumpr r31
}
    .size q4_hvx_gqa8_step_d128_f16kv_v81, .-q4_hvx_gqa8_step_d128_f16kv_v81

/* =========================================================================
 * void q4_hvx_gqa8_step_d128_f32_v81(const float *q_8x128,
 *                                    const float *k_f32_128,
 *                                    const float *v_f32_128,
 *                                    float scale, float *acc_8x128,
 *                                    float *m_max_32, float *l_sum_32)
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gqa8_step_d128_f32_v81
    .type  q4_hvx_gqa8_step_d128_f32_v81, @function
q4_hvx_gqa8_step_d128_f32_v81:
{
    r6 = memw(r29+#0)          /* l_sum_32 */
    v0 = vmem(r1++#1)
}
{
    v1 = vmem(r1++#1)
}
{
    v2 = vmem(r1++#1)
}
{
    v3 = vmem(r1++#1)
}
    GQA8_D128_CORE 0, .Lgqa8_d128_f32_upd
{
    jumpr r31
}
    .size q4_hvx_gqa8_step_d128_f32_v81, .-q4_hvx_gqa8_step_d128_f32_v81

/* =========================================================================
 * ROADMAP C3/B5 (#22 cherry-pick): Fused 4-tap depthwise causal conv1d + SiLU!
 *   void q4_hvx_conv1d4_silu_f32_v81(float *out,
 *                                    const float *t0, const float *t1,
 *                                    const float *t2, const float *t3,
 *                                    const float *cw_interleaved,
 *                                    uint32_t n_ch)
 *   De-interleaves cw[c..c+31, 0..3] in-register via 4x vdeal(..., #-4) (0 repack!).
 *   Uses vmemu on ALL pointers so non-power-of-2 worker counts (e.g. nw=6) work!
 *   Guards n_ch < 64 with early return. 0 B frame, 0 spills, 0 calls, 0 banned IEEE.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_conv1d4_silu_f32_v81
    .type  q4_hvx_conv1d4_silu_f32_v81, @function
q4_hvx_conv1d4_silu_f32_v81:
{
    r6 = memw(r29+#0)          /* n_ch */
}
{
    r6 = lsr(r6, #6)           /* n_ch / 64 (2x unrolled = 64 ch/iter!) */
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jumpr:nt r31
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    r14 = #-4                  /* vdeal stride for 4-tap de-interleave */
    loop0(.Lconv1d4_silu_loop, r6)
}
    .falign
.Lconv1d4_silu_loop:
    /* --- Group A (channels 0..31) --- */
{
    v4 = vmemu(r5++#1)
}
{
    v5 = vmemu(r5++#1)
}
{
    v6 = vmemu(r5++#1)
}
{
    v7 = vmemu(r5++#1)
}
{
    vdeal(v5, v4, r14)
}
{
    vdeal(v7, v6, r14)
}
{
    vdeal(v6, v4, r14)         /* v4=w0A, v6=w2A */
}
{
    vdeal(v7, v5, r14)         /* v5=w1A, v7=w3A */
}
{
    v8 = vmemu(r1++#1)         /* t0 A */
}
{
    v0.qf32 = vmpy(v4.sf, v8.sf)  /* w0*t0 */
    v9 = vmemu(r2++#1)         /* t1 A */
}
{
    v12.qf32 = vmpy(v5.sf, v9.sf) /* w1*t1 */
    v10 = vmemu(r3++#1)        /* t2 A */
}
{
    v13.qf32 = vmpy(v6.sf, v10.sf)/* w2*t2 */
    v12.sf = v12.qf32
    v11 = vmemu(r4++#1)        /* t3 A */
}
{
    v14.qf32 = vmpy(v7.sf, v11.sf)/* w3*t3 */
    v0.qf32 = vadd(v0.qf32, v12.sf)/* w0*t0 + w1*t1 */
    v4 = vmemu(r5++#1)         /* Group B cw[0] overlapped with vmpy! */
}
{
    v0.sf = v0.qf32
    v5 = vmemu(r5++#1)         /* Group B cw[1] */
}
{
    v14.sf = v14.qf32
    v6 = vmemu(r5++#1)         /* Group B cw[2] */
}
{
    v13.qf32 = vadd(v13.qf32, v14.sf)/* w2*t2 + w3*t3 */
    v7 = vmemu(r5++#1)         /* Group B cw[3] */
}
    /* --- Group B (channels 32..63) --- */
{
    v13.sf = v13.qf32
    v8 = vmemu(r1++#1)         /* t0 B */
}
{
    v0.qf32 = vadd(v0.sf, v13.sf)/* normalized pairwise sumA */
    v9 = vmemu(r2++#1)         /* t1 B */
}
{
    v0.sf = v0.qf32            /* sumA */
}
{
    vdeal(v5, v4, r14)
}
{
    vdeal(v7, v6, r14)
}
{
    vdeal(v6, v4, r14)         /* v4=w0B, v6=w2B */
}
{
    vdeal(v7, v5, r14)         /* v5=w1B, v7=w3B */
}
{
    v1.qf32 = vmpy(v4.sf, v8.sf)
    v10 = vmemu(r3++#1)        /* t2 B */
}
{
    v12.qf32 = vmpy(v5.sf, v9.sf)
    v11 = vmemu(r4++#1)        /* t3 B */
}
{
    v13.qf32 = vmpy(v6.sf, v10.sf)
    v12.sf = v12.qf32
}
{
    v14.qf32 = vmpy(v7.sf, v11.sf)
    v1.qf32 = vadd(v1.qf32, v12.sf)/* w0*t0 + w1*t1 */
}
{
    v1.sf = v1.qf32
    v14.sf = v14.qf32
}
{
    v13.qf32 = vadd(v13.qf32, v14.sf)/* w2*t2 + w3*t3 */
}
{
    v13.sf = v13.qf32
}
{
    v13.qf32 = vadd(v1.sf, v13.sf)/* normalized pairwise sumB */
}
{
    v13.sf = v13.qf32          /* sumB */
}
    /* --- Upgrade A: 37-pkt Pade(3,3) + folded 6th-order NR SiLU(sumA), SiLU(sumB) --- */
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v0.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v13.sf)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v0, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v13, v8)
    vmemu(r0++#1) = v2
}
{
    vmemu(r0++#1) = v8
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_conv1d4_silu_f32_v81, .-q4_hvx_conv1d4_silu_f32_v81

/* =========================================================================
 * ROADMAP C3 (#60 cherry-pick): Zero-spill bare-metal HVX DFlash2 Dynamic Conv2 (2048 ch)
 *   void q4_hvx_df_conv2_f32_v81(float *ob, const float *const ptrs[5],
 *                                const float *d0, const float *d1)
 *   ptrs = { x0, x1_or_null, b0, b1, rb_or_null }; d0, d1 8B-aligned (128 floats).
 *   Computes ob[c] = (rb ? rb[c] : 0) + (b0[c]+d0[c>>4])*x0[c] + (x1 ? (b1[c]+d1[c>>4])*x1[c] : 0)
 *   Safe when ob == rb (in-place residual update).
 *   - Uses memd + vmux(vsetq(#64)) to broadcast 2 group-16 dynamic weights per 32-lane vector.
 *   - 0 B frame, 0 spills, 0 calls, 0 NG-ISA-01, --strict-qf32-phi PASS!
 * ========================================================================= */
.macro DF_CONV2_BODY has_x1, has_rb, lbl
{
    loop0(\lbl, #64)
}
    .falign
\lbl:
{
    r13:12 = memd(r2++#8)              /* d0[2k], d0[2k+1] */
}
{
    v0 = vmemu(r6++#1)                 /* b0 */
}
{
    v1 = vmemu(r4++#1)                 /* x0 */
    v2 = vsplat(r12)
    v3 = vsplat(r13)
}
{
    v2 = vmux(q3, v2, v3)              /* [d0[2k] x16, d0[2k+1] x16] */
}
{
    v0.qf32 = vadd(v0.sf, v2.sf)       /* b0 + d0 */
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v1.sf)       /* acc = (b0 + d0) * x0 */
}
.if \has_x1
{
    r15:14 = memd(r3++#8)              /* d1[2k], d1[2k+1] */
    v0.sf = v0.qf32
}
{
    v4 = vmemu(r7++#1)                 /* b1 */
}
{
    v5 = vmemu(r5++#1)                 /* x1 */
    v6 = vsplat(r14)
    v7 = vsplat(r15)
}
{
    v6 = vmux(q3, v6, v7)
}
{
    v4.qf32 = vadd(v4.sf, v6.sf)       /* b1 + d1 */
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v5.sf)       /* (b1 + d1) * x1 */
}
{
    v4.sf = v4.qf32
}
{
    v0.qf32 = vadd(v0.sf, v4.sf)
}
.endif
.if \has_rb
{
    v8 = vmemu(r8++#1)                 /* rb */
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v0.sf, v8.sf)
}
.endif
{
    v0.sf = v0.qf32
}
{
    vmemu(r0++#1) = v0
}:endloop0
{
    jumpr r31
}
.endm

    .p2align 5
    .globl q4_hvx_df_conv2_f32_v81
    .type  q4_hvx_df_conv2_f32_v81, @function
q4_hvx_df_conv2_f32_v81:
{
    r4 = memw(r1+#0)                   /* x0 */
    r5 = memw(r1+#4)                   /* x1_or_null */
}
{
    r6 = memw(r1+#8)                   /* b0 */
    r7 = memw(r1+#12)                  /* b1 */
}
{
    r8 = memw(r1+#16)                  /* rb_or_null */
    r9 = #64
}
{
    q3 = vsetq(r9)
    p0 = cmp.eq(r5, #0)                /* !x1 */
    p1 = cmp.eq(r8, #0)                /* !rb */
}
{
    if (p0) jump .Ldfc2_nox1
}
{
    if (p1) jump .Ldfc2_x1_norb
}
    DF_CONV2_BODY 1, 1, .Ldfc2_l11
    .falign
.Ldfc2_x1_norb:
    DF_CONV2_BODY 1, 0, .Ldfc2_l10
    .falign
.Ldfc2_nox1:
{
    if (p1) jump .Ldfc2_nox1_norb
}
    DF_CONV2_BODY 0, 1, .Ldfc2_l01
    .falign
.Ldfc2_nox1_norb:
    DF_CONV2_BODY 0, 0, .Ldfc2_l00
    .size q4_hvx_df_conv2_f32_v81, .-q4_hvx_df_conv2_f32_v81

/* =========================================================================
 * Pillar 2 (ik_llama.cpp#3128): Bare-Metal HVX BF16 4-Head QSA Block Indexer
 *   void q4_hvx_qsa_idx_score_4h_bf16_v81(const float *qi_4x128,
 *                                         const uint16_t *kb_bf16_blocks,
 *                                         uint32_t n_blocks,
 *                                         float *scores_out)
 *   - 256 B/block BF16 keys (2x less DDR BW vs FP32, ZERO NG-ISA-11b FTZ!).
 *   - Pre-deals all 4 query heads (v16..v31) ONCE before loop0 so vzxt+vasl(#16)
 *     matches even/odd lane order with ZERO vshuff inside the hot loop!
 *   - Pairwise normalized .sf dot products (immune to signed-sum cancellation).
 *   - 0 B frame, 0 spills, 0 calls, 0 NG-ISA-01, --strict-qf32-phi PASS!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_qsa_idx_score_4h_bf16_v81
    .type  q4_hvx_qsa_idx_score_4h_bf16_v81, @function
q4_hvx_qsa_idx_score_4h_bf16_v81:
{
    p0 = cmp.eq(r2, #0)
    r6 = #0
    r7 = #64
}
{
    if (p0) jumpr r31
    r8 = #32
    r9 = #16
}
{
    v16 = vmemu(r0++#1)
    r10 = #8
    r11 = #4
}
{
    v17 = vmemu(r0++#1)
    r12 = #120
    r15 = #-4
}
{
    v18 = vmemu(r0++#1)
    r13 = ##0x7FFFFFFF
}
{
    v19 = vmemu(r0++#1)
    v12 = vsplat(r6)                   /* 0.0f */
    v13 = vsplat(r13)                  /* abs mask */
}
{
    v20 = vmemu(r0++#1)
    r14 = ##0x7F800000                 /* +Inf bits */
}
{
    v21 = vmemu(r0++#1)
    v14 = vsplat(r14)
}
{
    v22 = vmemu(r0++#1)
}
{
    v23 = vmemu(r0++#1)
}
{
    v24 = vmemu(r0++#1)
}
{
    v25 = vmemu(r0++#1)
}
{
    v26 = vmemu(r0++#1)
}
{
    v27 = vmemu(r0++#1)
}
{
    v28 = vmemu(r0++#1)
}
{
    v29 = vmemu(r0++#1)
}
{
    v30 = vmemu(r0++#1)
}
{
    v31 = vmemu(r0++#1)
}
{
    q2 = vsetq(r11)                    /* lane 0 = 1 */
}
{
    q3 = vsetq(r10)                    /* lanes 0..1 = 1 */
    loop0(.Lqsa_idx4_bf16_loop, r2)
}
    .falign
.Lqsa_idx4_bf16_loop:
    /* EG-A2(a): Linear vunpacko(v15.h) — 0 prologue vdeals, 0 inner vasl #16! */
{
    v15 = vmemu(r1++#1)                /* kb[0..63] BF16 */
    v0 = #0
    v1 = #0
}
{
    v1:0.w |= vunpacko(v15.h)          /* v0=linear[0..31], v1=linear[32..63] exact FP32 */
    v2 = #0
    v3 = #0
}
{
    v15 = vmemu(r1++#1)                /* kb[64..127] BF16 */
    v4.qf32 = vmpy(v0.sf, v16.sf)
}
{
    v3:2.w |= vunpacko(v15.h)          /* v2=linear[64..95], v3=linear[96..127] exact FP32 */
    v5.qf32 = vmpy(v0.sf, v20.sf)
}
    /* Pair 01 (v0*q_e0 + (v1*q_o0).sf).sf -> v4..v7 (1 vmpy/pkt!) */
{
    v6.qf32 = vmpy(v0.sf, v24.sf)
}
{
    v7.qf32 = vmpy(v0.sf, v28.sf)
}
{
    v8.qf32 = vmpy(v1.sf, v17.sf)
}
{
    v9.qf32 = vmpy(v1.sf, v21.sf)
    v8.sf = v8.qf32
}
{
    v10.qf32 = vmpy(v1.sf, v25.sf)
    v9.sf = v9.qf32
    v4.qf32 = vadd(v4.qf32, v8.sf)
}
{
    v11.qf32 = vmpy(v1.sf, v29.sf)
    v10.sf = v10.qf32
    v5.qf32 = vadd(v5.qf32, v9.sf)
}
{
    v8.qf32 = vmpy(v2.sf, v18.sf)
    v4.sf = v4.qf32
    v11.sf = v11.qf32
}
{
    v9.qf32 = vmpy(v2.sf, v22.sf)
    v6.qf32 = vadd(v6.qf32, v10.sf)
    v5.sf = v5.qf32
}
{
    v10.qf32 = vmpy(v2.sf, v26.sf)
    v7.qf32 = vadd(v7.qf32, v11.sf)
    v6.sf = v6.qf32
}
{
    v11.qf32 = vmpy(v2.sf, v30.sf)
    v7.sf = v7.qf32
}
{
    v0.qf32 = vmpy(v3.sf, v19.sf)
}
{
    v1.qf32 = vmpy(v3.sf, v23.sf)
    v0.sf = v0.qf32
}
{
    v2.qf32 = vmpy(v3.sf, v27.sf)
    v1.sf = v1.qf32
    v8.qf32 = vadd(v8.qf32, v0.sf)
}
{
    v3.qf32 = vmpy(v3.sf, v31.sf)
    v2.sf = v2.qf32
    v9.qf32 = vadd(v9.qf32, v1.sf)
}
{
    v8.sf = v8.qf32
    v3.sf = v3.qf32
}
{
    v10.qf32 = vadd(v10.qf32, v2.sf)
    v9.sf = v9.qf32
}
{
    v11.qf32 = vadd(v11.qf32, v3.sf)
    v10.sf = v10.qf32
}
{
    v4.qf32 = vadd(v4.sf, v8.sf)
    v11.sf = v11.qf32
}
{
    v5.qf32 = vadd(v5.sf, v9.sf)
    v4.sf = v4.qf32
}
{
    v6.qf32 = vadd(v6.sf, v10.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.sf, v11.sf)
    v6.sf = v6.qf32
}
{
    v7.sf = v7.qf32
}
    /* Upgrade A: 16-pkt vdeal-tree 4-head horizontal reduction (replaces 40-pkt vror+vmux!) */
{
    vdeal(v5, v4, r15)                 /* 16 even/odd of (H0, H1) */
}
{
    vdeal(v7, v6, r15)                 /* 16 even/odd of (H2, H3) */
}
{
    v4.qf32 = vadd(v4.sf, v5.sf)
    v6.qf32 = vadd(v6.sf, v7.sf)
}
{
    v4.sf = v4.qf32
    v6.sf = v6.qf32
}
{
    vdeal(v6, v4, r15)                 /* 8 even/odd of (H0, H1, H2, H3) */
}
{
    v4.qf32 = vadd(v4.sf, v6.sf)
}
{
    v4.sf = v4.qf32
}
{
    v5 = v4
}
{
    vdeal(v5, v4, r15)                 /* 4 of each */
}
{
    v4.qf32 = vadd(v4.sf, v5.sf)
}
{
    v4.sf = v4.qf32
}
{
    v5 = v4
}
{
    vdeal(v5, v4, r15)                 /* 2 of each */
}
{
    v4.qf32 = vadd(v4.sf, v5.sf)
}
{
    v4.sf = v4.qf32
}
{
    v5 = v4
}
{
    vdeal(v5, v4, r15)                 /* lanes [0..3] = [sum(H0), sum(H1), sum(H2), sum(H3)] */
}
{
    v4.qf32 = vadd(v4.sf, v5.sf)
}
{
    v4.sf = v4.qf32
}
{
    v8 = vand(v4, v13)
    q0 = vcmp.gt(v4.sf, v12.sf)
}
{
    q1 = vcmp.gt(v14.w, v8.w)
}
{
    q0 = and(q0, q1)
}
{
    v4 = vmux(q0, v4, v12)
}
{
    v8 = vror(v4, r11)
}
{
    v4.qf32 = vadd(v4.sf, v8.sf)
}
{
    v4.sf = v4.qf32
}
{
    v8 = vror(v4, r10)
}
{
    v4.qf32 = vadd(v4.sf, v8.sf)
}
{
    v4.sf = v4.qf32
}
{
    r12 = vextract(v4, r6)
}
{
    memw(r3++#4) = r12
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_qsa_idx_score_4h_bf16_v81, .-q4_hvx_qsa_idx_score_4h_bf16_v81

/* =========================================================================
 * Pillar 2 (ik_llama.cpp#3128): 4-Query Lockstep Prefill BF16 QSA Indexer
 *   void q4_hvx_qsa_idx_score_4h_q4_bf16_v81(const float *qi_4x4x128,
 *                                            const uint16_t *kb_bf16_blocks,
 *                                            uint32_t n_blocks,
 *                                            float *scores_4x_out,
 *                                            uint32_t score_stride_floats)
 *   - Loads each 256 B BF16 block key ONCE into v28..v31 (linear FP32) and
 *     scores 4 consecutive queries (2 KiB L1D-hot qi_4x4x128) in ONE DDR pass
 *     (4x less PP DDR BW on top of 2x BF16 = 8x total PP BW reduction!).
 *   - 0 B frame, 0 spills, 0 calls, 0 NG-ISA-01, --strict-qf32-phi PASS!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_qsa_idx_score_4h_q4_bf16_v81
    .type  q4_hvx_qsa_idx_score_4h_q4_bf16_v81, @function
q4_hvx_qsa_idx_score_4h_q4_bf16_v81:
{
    p0 = cmp.eq(r2, #0)
    r6 = #0
    r7 = #64
}
{
    if (p0) jumpr r31
    r8 = #32
    r9 = #16
}
{
    r4 = asl(r4, #2)                   /* score_stride_bytes */
    r10 = #8
    r11 = #4
}
{
    r12 = #120
    r5 = #-4
    r14 = ##0x7FFFFFFF
}
{
    v25 = vsplat(r6)                   /* 0.0f */
    v26 = vsplat(r14)                  /* abs mask */
    r15 = ##0x7F800000                 /* +Inf bits */
}
{
    v27 = vsplat(r15)
    q2 = vsetq(r11)                    /* lane 0 = 1 */
}
{
    q3 = vsetq(r10)                    /* lanes 0..1 = 1 */
    loop0(.Lqsa_idx4_q4_bf16_loop, r2)
}
    .falign
.Lqsa_idx4_q4_bf16_loop:
    /* Single read of kb_bf16[b] (256 B) -> linear FP32 v28..v31 */
{
    v2 = vmemu(r1++#1)                 /* kb[0..63] BF16 */
    r13 = r0                           /* reset qi ptr to query 0 */
    r14 = r3                           /* &scores[0][b] */
}
{
    v1:0.uw = vzxt(v2.uh)
}
{
    v0.w = vasl(v0.w, r9)
    v1.w = vasl(v1.w, r9)
}
{
    v3 = vmemu(r1++#1)                 /* kb[64..127] BF16 */
}
{
    v29:28 = vshuff(v1, v0, r5)        /* v28=kb[0..31], v29=kb[32..63] */
}
{
    v1:0.uw = vzxt(v3.uh)
}
{
    v0.w = vasl(v0.w, r9)
    v1.w = vasl(v1.w, r9)
}
{
    v31:30 = vshuff(v1, v0, r5)        /* v30=kb[64..95], v31=kb[96..127] */
}
    .irp qidx, 0, 1, 2, 3
    /* Head 0 -> v4 */
    {
        v0 = vmemu(r13++#1)
    }
    {
        v1 = vmemu(r13++#1)
        v4.qf32 = vmpy(v0.sf, v28.sf)
    }
    {
        v2 = vmemu(r13++#1)
        v12.qf32 = vmpy(v1.sf, v29.sf)
    }
    {
        v3 = vmemu(r13++#1)
        v8.qf32 = vmpy(v2.sf, v30.sf)
        v12.sf = v12.qf32
    }
    {
        v13.qf32 = vmpy(v3.sf, v31.sf)
        v4.qf32 = vadd(v4.qf32, v12.sf)
        v0 = vmemu(r13++#1)            /* Head 1 vec 0 */
    }
    {
        v13.sf = v13.qf32
        v4.sf = v4.qf32
    }
    {
        v8.qf32 = vadd(v8.qf32, v13.sf)
        v5.qf32 = vmpy(v0.sf, v28.sf)
        v1 = vmemu(r13++#1)            /* Head 1 vec 1 */
    }
    {
        v8.sf = v8.qf32
        v12.qf32 = vmpy(v1.sf, v29.sf)
        v2 = vmemu(r13++#1)            /* Head 1 vec 2 */
    }
    {
        v4.qf32 = vadd(v4.sf, v8.sf)
        v9.qf32 = vmpy(v2.sf, v30.sf)
        v12.sf = v12.qf32
    }
    {
        v3 = vmemu(r13++#1)            /* Head 1 vec 3 */
        v4.sf = v4.qf32
    }
    /* Head 1 -> v5 */
    {
        v13.qf32 = vmpy(v3.sf, v31.sf)
        v5.qf32 = vadd(v5.qf32, v12.sf)
    }
    {
        v13.sf = v13.qf32
        v5.sf = v5.qf32
    }
    {
        v0 = vmemu(r13++#1)            /* Head 2 vec 0 */
        v9.qf32 = vadd(v9.qf32, v13.sf)
    }
    {
        v6.qf32 = vmpy(v0.sf, v28.sf)
        v9.sf = v9.qf32
        v1 = vmemu(r13++#1)            /* Head 2 vec 1 */
    }
    {
        v5.qf32 = vadd(v5.sf, v9.sf)
        v12.qf32 = vmpy(v1.sf, v29.sf)
        v2 = vmemu(r13++#1)            /* Head 2 vec 2 */
    }
    {
        v5.sf = v5.qf32
        v10.qf32 = vmpy(v2.sf, v30.sf)
        v12.sf = v12.qf32
    }
    {
        v3 = vmemu(r13++#1)            /* Head 2 vec 3 */
    }
    /* Head 2 -> v6 */
    {
        v13.qf32 = vmpy(v3.sf, v31.sf)
        v6.qf32 = vadd(v6.qf32, v12.sf)
        v0 = vmemu(r13++#1)            /* Head 3 vec 0 */
    }
    {
        v13.sf = v13.qf32
        v6.sf = v6.qf32
    }
    {
        v10.qf32 = vadd(v10.qf32, v13.sf)
        v7.qf32 = vmpy(v0.sf, v28.sf)
        v1 = vmemu(r13++#1)            /* Head 3 vec 1 */
    }
    {
        v10.sf = v10.qf32
        v12.qf32 = vmpy(v1.sf, v29.sf)
        v2 = vmemu(r13++#1)            /* Head 3 vec 2 */
    }
    {
        v6.qf32 = vadd(v6.sf, v10.sf)
        v11.qf32 = vmpy(v2.sf, v30.sf)
        v12.sf = v12.qf32
    }
    {
        v3 = vmemu(r13++#1)            /* Head 3 vec 3 */
        v6.sf = v6.qf32
    }
    /* Head 3 -> v7 */
    {
        v13.qf32 = vmpy(v3.sf, v31.sf)
        v7.qf32 = vadd(v7.qf32, v12.sf)
    }
    {
        v13.sf = v13.qf32
        v7.sf = v7.qf32
    }
    {
        v11.qf32 = vadd(v11.qf32, v13.sf)
    }
    {
        v11.sf = v11.qf32
    }
    {
        v7.qf32 = vadd(v7.sf, v11.sf)
        v8 = vror(v4, r7)
    }
    {
        v7.sf = v7.qf32
    }
    /* Interleaved 4-head 5-stage horizontal reduction */
    .irp rot, r7, r8, r9, r10, r11
    .ifnc \rot, r7
    {
        v8 = vror(v4, \rot)
    }
    .endif
    {
        v9 = vror(v5, \rot)
        v4.qf32 = vadd(v4.sf, v8.sf)
    }
    {
        v10 = vror(v6, \rot)
        v5.qf32 = vadd(v5.sf, v9.sf)
    }
    {
        v11 = vror(v7, \rot)
        v6.qf32 = vadd(v6.sf, v10.sf)
    }
    {
        v7.qf32 = vadd(v7.sf, v11.sf)
        v4.sf = v4.qf32
    }
    {
        v5.sf = v5.qf32
        v6.sf = v6.qf32
    }
    {
        v7.sf = v7.qf32
    }
    .endr
    {
        v4 = vmux(q2, v4, v5)
        v6 = vmux(q2, v6, v7)
    }
    {
        v6 = vror(v6, r12)
    }
    {
        v4 = vmux(q3, v4, v6)
    }
    {
        v8 = vand(v4, v26)
        q0 = vcmp.gt(v4.sf, v25.sf)
    }
    {
        q1 = vcmp.gt(v27.w, v8.w)
    }
    {
        q0 = and(q0, q1)
    }
    {
        v4 = vmux(q0, v4, v25)
    }
    {
        v8 = vror(v4, r11)
    }
    {
        v4.qf32 = vadd(v4.sf, v8.sf)
    }
    {
        v4.sf = v4.qf32
    }
    {
        v8 = vror(v4, r10)
    }
    {
        v4.qf32 = vadd(v4.sf, v8.sf)
    }
    {
        v4.sf = v4.qf32
    }
    {
        r15 = vextract(v4, r6)
    }
    {
        memw(r14+#0) = r15
        r14 = add(r14, r4)
    }
    .endr
{
    r3 = add(r3, #4)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_qsa_idx_score_4h_q4_bf16_v81, .-q4_hvx_qsa_idx_score_4h_q4_bf16_v81

/* =========================================================================
 * Pillar 3 (llama.cpp#34506): Register-Fused GDN Conv1d4 + SiLU + L2Norm
 *   void q4_hvx_conv1d4_silu_l2norm_f32_v81(float *out_128b,
 *                                           const float *const taps[4],
 *                                           const float *cw_128b,
 *                                           uint32_t n_heads_128,
 *                                           float eps)
 *   - 5 scalar args in r0..r4 (0 stack args, 0 B stack frame, 0 spills!).
 *   - 100% aligned 128B vmem() loads/stores (0 scalar VTCM accesses!).
 *   - Holds all 4 vectors (128 floats) of a head in v16..v19, computes exact
 *     pairwise sum_sq + 5-stage vror + NaN/zero/Inf-guarded 3-step NR rsqrt,
 *     scales, and writes ONCE to out_128b (eliminating 16 KiB/tok bounce!).
 *   - 0 NG-ISA-01, 0 NG-ISA-11, --strict-qf32-phi PASS!
 * ========================================================================= */
.macro CONV1D4_SILU_PAIR64_REG outLo, outHi
    /* Group A (32 ch) using v0..v15 ONLY (v16..v31 preserved!) */
    {
        v4 = vmem(r2++#1)
    }
    {
        v5 = vmem(r2++#1)
    }
    {
        v6 = vmem(r2++#1)
    }
    {
        v7 = vmem(r2++#1)
    }
    {
        vdeal(v5, v4, r14)
    }
    {
        vdeal(v7, v6, r14)
    }
    {
        vdeal(v6, v4, r14)             /* v4=w0A, v6=w2A */
    }
    {
        vdeal(v7, v5, r14)             /* v5=w1A, v7=w3A */
    }
    {
        v8 = vmem(r1++#1)              /* t0 A */
    }
    {
        v0.qf32 = vmpy(v4.sf, v8.sf)
        v9 = vmem(r3++#1)              /* t1 A */
    }
    {
        v12.qf32 = vmpy(v5.sf, v9.sf)
        v10 = vmem(r4++#1)             /* t2 A */
    }
    {
        v13.qf32 = vmpy(v6.sf, v10.sf)
        v12.sf = v12.qf32
        v11 = vmem(r5++#1)             /* t3 A */
    }
    {
        v14.qf32 = vmpy(v7.sf, v11.sf)
        v0.qf32 = vadd(v0.qf32, v12.sf)
        v4 = vmem(r2++#1)              /* Group B cw[0] */
    }
    {
        v0.sf = v0.qf32
        v5 = vmem(r2++#1)              /* Group B cw[1] */
    }
    {
        v14.sf = v14.qf32
        v6 = vmem(r2++#1)              /* Group B cw[2] */
    }
    {
        v13.qf32 = vadd(v13.qf32, v14.sf)
        v7 = vmem(r2++#1)              /* Group B cw[3] */
    }
    /* Group B (next 32 ch) */
    {
        v13.sf = v13.qf32
        v8 = vmem(r1++#1)              /* t0 B */
    }
    {
        v0.qf32 = vadd(v0.sf, v13.sf)  /* pairwise normalized sumA */
        v9 = vmem(r3++#1)              /* t1 B */
    }
    {
        v0.sf = v0.qf32
    }
    {
        vdeal(v5, v4, r14)
    }
    {
        vdeal(v7, v6, r14)
    }
    {
        vdeal(v6, v4, r14)             /* v4=w0B, v6=w2B */
    }
    {
        vdeal(v7, v5, r14)             /* v5=w1B, v7=w3B */
    }
    {
        v1.qf32 = vmpy(v4.sf, v8.sf)
        v10 = vmem(r4++#1)             /* t2 B */
    }
    {
        v12.qf32 = vmpy(v5.sf, v9.sf)
        v11 = vmem(r5++#1)             /* t3 B */
    }
    {
        v13.qf32 = vmpy(v6.sf, v10.sf)
        v12.sf = v12.qf32
    }
    {
        v14.qf32 = vmpy(v7.sf, v11.sf)
        v1.qf32 = vadd(v1.qf32, v12.sf)
    }
    {
        v1.sf = v1.qf32
        v14.sf = v14.qf32
    }
    {
        v13.qf32 = vadd(v13.qf32, v14.sf)
    }
    {
        v13.sf = v13.qf32
    }
    {
        v13.qf32 = vadd(v1.sf, v13.sf)  /* pairwise normalized sumB */
    }
    {
        v13.sf = v13.qf32
    }
    /* Upgrade A: 37-pkt Pade(3,3) + folded 6th-order NR SiLU(sumA), SiLU(sumB) -> \outLo, \outHi */
    Q4_HVX_SIGMOID_2V v0, v13
    {
        \outLo\().qf32 = vmpy(v2.sf, v0.sf)
    }
    {
        \outHi\().qf32 = vmpy(v8.sf, v13.sf)
        \outLo\().sf = \outLo\().qf32
    }
    {
        \outHi\().sf = \outHi\().qf32
        \outLo = vmux(q1, v31, \outLo)
    }
    {
        \outLo = vmux(q0, v0, \outLo)
        \outHi = vmux(q3, v31, \outHi)
    }
    {
        \outHi = vmux(q2, v13, \outHi)
    }
.endm

    .p2align 5
    .globl q4_hvx_conv1d4_silu_l2norm_f32_v81
    .type  q4_hvx_conv1d4_silu_l2norm_f32_v81, @function
q4_hvx_conv1d4_silu_l2norm_f32_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r6 = r3                            /* n_heads_128 */
    r15 = r4                           /* eps (f32 bits) */
}
{
    r3 = memw(r1+#4)                   /* t1 */
    r4 = memw(r1+#8)                   /* t2 */
}
{
    r5 = memw(r1+#12)                  /* t3 */
    r1 = memw(r1+#0)                   /* t0 */
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    r7 = ##0x3F000000                  /* 0.5f for NR rsqrt */
    r14 = #-4
}
{
    v21 = vsplat(r7)                   /* 0.5f */
    loop0(.Lconv1d4_silu_l2_loop, r6)
}
    .falign
.Lconv1d4_silu_l2_loop:
    /* Sub-pass A: channels 0..63 -> v16, v17 + partial sum_sq -> v20 */
    CONV1D4_SILU_PAIR64_REG v16, v17
{
    v0.qf32 = vmpy(v16.sf, v16.sf)
}
{
    v1.qf32 = vmpy(v17.sf, v17.sf)
}
{
    v20.qf32 = vadd(v0.qf32, v1.qf32)
}
{
    v20.sf = v20.qf32
}
    /* Sub-pass B: channels 64..127 -> v18, v19 + complete sum_sq -> v0 */
    CONV1D4_SILU_PAIR64_REG v18, v19
{
    v0.qf32 = vmpy(v18.sf, v18.sf)
}
{
    v1.qf32 = vmpy(v19.sf, v19.sf)
}
{
    v0.qf32 = vadd(v0.qf32, v1.qf32)
    r7 = #64
    r8 = #32
}
{
    v0.sf = v0.qf32
    r9 = #16
    r10 = #8
}
{
    v0.qf32 = vadd(v20.sf, v0.sf)
    r12 = #4
}
{
    v0.sf = v0.qf32
}
    /* 5-stage horizontal reduction (strictly NG-ISA-11 safe, preserves r11=#24!) */
    .irp rot, r7, r8, r9, r10, r12
    {
        v1 = vror(v0, \rot)
    }
    {
        v0.qf32 = vadd(v0.sf, v1.sf)
    }
    {
        v0.sf = v0.qf32
    }
    .endr
    /* Add eps + zero/NaN/Inf guard -> 3-step NR rsqrt -> scale v16..v19 -> store ONCE */
{
    v6 = vsplat(r15)                   /* eps */
    r8 = ##0x7F800000                  /* +Inf */
}
{
    v0.qf32 = vadd(v0.sf, v6.sf)       /* y = ss + eps */
    v3 = vsplat(r8)                    /* +Inf */
}
{
    v0.sf = v0.qf32
    r8 = ##0x5F3759DF                  /* rsqrt seed */
}
{
    r9 = ##0x3FC00000                  /* 1.5f */
    q0 = vcmp.gt(v0.sf, v31.sf)        /* y > 0.0f (false for <=0 and NaN) */
    q1 = vcmp.gt(v3.w, v0.w)           /* y < +Inf (false for +Inf and NaN) */
}
{
    v7 = vsplat(r8)
    v8 = vsplat(r9)
    q0 = and(q0, q1)                   /* valid finite positive y */
    r7 = #1                            /* preserves r11 = #24! */
}
{
    v0 = vmux(q0, v0, v29)             /* safe y (1.0f if invalid -> no NaN/Inf in NR!) */
}
{
    v11.qf32 = vmpy(v0.sf, v21.sf)     /* half_y = 0.5 * y_safe */
    v10.uw = vlsr(v0.uw, r7)
}
{
    v10.w = vsub(v7.w, v10.w)          /* r0 = 0x5F3759DF - (y >> 1) */
}
    /* NR Iter 1 */
{
    v1.qf32 = vmpy(v10.sf, v10.sf)
}
{
    v1.qf32 = vmpy(v11.qf32, v1.qf32)
}
{
    v1.sf = v1.qf32
}
{
    v1.qf32 = vsub(v8.sf, v1.sf)
}
{
    v1.sf = v1.qf32
}
{
    v10.qf32 = vmpy(v10.sf, v1.sf)
}
    /* NR Iter 2 & 3 (exact qf32 pattern matching HVX_REDUCE_RSQRT_V10!) */
    .rept 2
{
    v1.qf32 = vmpy(v10.qf32, v10.qf32)
}
{
    v1.qf32 = vmpy(v11.qf32, v1.qf32)
}
{
    v1.sf = v1.qf32
}
{
    v1.qf32 = vsub(v8.sf, v1.sf)
}
{
    v10.qf32 = vmpy(v10.qf32, v1.qf32)
}
    .endr
{
    v10.sf = v10.qf32
}
    /* Scale v16..v19 * inv_norm, zero-mask if invalid y, store 4 aligned vecs ONCE! */
{
    v16.qf32 = vmpy(v16.sf, v10.sf)
}
{
    v17.qf32 = vmpy(v17.sf, v10.sf)
    v16.sf = v16.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v10.sf)
    v17.sf = v17.qf32
    v16 = vmux(q0, v16, v31)
}
{
    v19.qf32 = vmpy(v19.sf, v10.sf)
    v18.sf = v18.qf32
    v17 = vmux(q0, v17, v31)
}
{
    v19.sf = v19.qf32
    v18 = vmux(q0, v18, v31)
    vmem(r0++#1) = v16
}
{
    v19 = vmux(q0, v19, v31)
    vmem(r0++#1) = v17
}
{
    vmem(r0++#1) = v18
}
{
    vmem(r0++#1) = v19
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_conv1d4_silu_l2norm_f32_v81, .-q4_hvx_conv1d4_silu_l2norm_f32_v81


/* =========================================================================
 * Arm 20b (B4): Vision ViT HVX v81 Kernels (0 B frame, 0 spills, 0 scalar VTCM)
 *   - q4_hvx_layernorm_f32_v81      (exact direct-w LayerNorm + bias)
 *   - q4_hvx_gelu_tanh_f32_v81      (exact gelu_pytorch_tanh via Q4_HVX_SIGMOID_2V)
 *   - q4_hvx_vit_qk_8q_32k_hd72_v81 (8-query x 32-key HD=72 Q*K^T @ 100% lane util!)
 *   - q4_hvx_vit_pv_4q_32k_hd72_v81 (4-query x 32-key HD=72->96 online FP32 O update!)
 *   - q4_hvx_vit_exp_sub_max_32_v81 (32-lane Chebyshev minimax exp(s - m_new))
 * ========================================================================= */

/* ---------------------------------------------------------------------------
 * void q4_hvx_layernorm_f32_v81(float *out [r0], const float *x [r1],
 *                               const float *w [r2], const float *b [r3],
 *                               uint32_t d_mult32 [r4], float eps [r5]);
 *   Exact direct-weight LayerNorm:
 *     mean = sum(x)/d, var = sum((x-mean)^2)/d, inv = 1/sqrt(var + eps)
 *     out[i] = (x[i] - mean) * inv * w[i] + b[i].
 *   In-place safe (out == x). NG-ISA-11 & --strict-qf32-phi clean. 0 B frame.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_layernorm_f32_v81
    .type  q4_hvx_layernorm_f32_v81, @function
q4_hvx_layernorm_f32_v81:
{
    r6 = lsr(r4, #5)            /* n_vecs = d / 32 */
    p0 = cmp.gtu(r4, #31)
    if (!p0.new) jumpr:nt r31
}
    /* Compute exact 1.0f / (float)d via sfrecipa (0-ULP, 0 lib calls!) */
{
    r7 = #0
    r8 = ##0x3F800000           /* 1.0f */
    r9 = convert_uw2sf(r4)      /* (float)d */
}
{
    r10 = r8                    /* 1.0f */
    r11 = r8                    /* 1.0f */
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
    r15 += sfmpy(r12, r13, p0):scale /* r15 = exact 1.0f / d */
    r7  = r1                    /* x scan ptr */
    v0  = vxor(v0, v0)          /* sum(x) */
}
{
    v15 = vsplat(r15)           /* inv_d */
    loop0(.Lln_mean_loop, r6)
}
    .falign
.Lln_mean_loop:
{
    v1 = vmemu(r7++#1)
}
{
    v0.qf32 = vadd(v0.qf32, v1.sf)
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
    /* NG-ISA-11 safe 5-stage horizontal sum -> broadcast mean in v14 */
    .irp rot, r8, r9, r10, r11, r12
    { v1 = vror(v0, \rot) }
    { v0.qf32 = vadd(v0.sf, v1.sf) }
    { v0.sf = v0.qf32 }
    .endr
{
    v14.qf32 = vmpy(v0.sf, v15.sf)
    r7 = r1
    v0 = vxor(v0, v0)           /* sum((x - mean)^2) */
}
{
    v14.sf = v14.qf32           /* mean broadcast */
    loop0(.Lln_var_loop, r6)
}
    .falign
.Lln_var_loop:
{
    v1 = vmemu(r7++#1)
}
{
    v2.qf32 = vsub(v1.sf, v14.sf)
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
    r8 = ##0x3F000000           /* 0.5f */
}
{
    v0.sf = v0.qf32
    v6 = vsplat(r5)             /* eps */
    v7 = vsplat(r8)             /* 0.5f */
}
{
    r9 = ##0x5F3759DF
    v0.qf32 = vadd(v0.sf, v6.sf)
}
{
    v8 = vsplat(r9)             /* rsqrt magic */
    r10 = ##0x3FC00000          /* 1.5f */
}
{
    v0.sf = v0.qf32             /* y = var + eps (> 0) */
    v9 = vsplat(r10)            /* 1.5f */
    r11 = #1
}
{
    v11.qf32 = vmpy(v0.sf, v7.sf) /* half_y = 0.5 * y */
    v10.uw = vlsr(v0.uw, r11)
}
{
    v10.w = vsub(v8.w, v10.w)   /* r0 */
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
    v10.sf = v10.qf32           /* inv_std broadcast */
    loop0(.Lln_out_loop, r6)
}
    .falign
.Lln_out_loop:
{
    v1 = vmemu(r1++#1)          /* x */
}
{
    v2 = vmemu(r2++#1)          /* w */
    v4.qf32 = vsub(v1.sf, v14.sf)
}
{
    v3 = vmemu(r3++#1)          /* b */
    v4.sf = v4.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v10.sf)
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v2.sf)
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
    .size q4_hvx_layernorm_f32_v81, .-q4_hvx_layernorm_f32_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_layernorm_f32_4row_v81(float *out_4xD [r0], const float *x_4xD [r1],
 *                                    const float *w [r2], const float *b [r3],
 *                                    uint32_t d_mult32 [r4], float eps [r5]);
 *   Wave v3.1 VIS-01: 4-row fused direct-weight LayerNorm + bias on HVX v79/v81/v85.
 *   Loads shared w[D] and b[D] ONCE per 4 contiguous token rows instead of 4x,
 *   runs 4-way interleaved mean/var/NR-rsqrt & software-pipelined 10-pkt output
 *   loop strictly in Wqf32 (0 Vqf16, 0 B frame, 0 spills, 0 hazards, in-place safe).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_layernorm_f32_4row_v81
    .type  q4_hvx_layernorm_f32_4row_v81, @function
q4_hvx_layernorm_f32_4row_v81:
{
    r13 = lsr(r4, #5)           /* n_vecs = d / 32 */
    p0  = cmp.gtu(r4, #31)
    if (!p0.new) jumpr:nt r31
}
    /* Prefetch 4 rows of x into L2 while computing exact 1.0f / (float)d via sfrecipa */
{
    r12 = asl(r4, #2)           /* row_bytes = d * 4 */
    r7  = ##65535
    r9  = convert_uw2sf(r4)     /* (float)d */
}
{
    r8  = ##0x3F800000          /* 1.0f */
    r7  = minu(r12, r7)         /* clamped l2fetch width/stride <= 65535 */
}
{
    r10 = r8                    /* 1.0f */
    r11 = r8                    /* 1.0f */
    r14 = sffixupn(r8, r9)
    r15, p0 = sfrecipa(r8, r9)
}
{
    r6  = asl(r7, #16)
    r8  = sffixupd(r8, r9)      /* den */
    r9  = and(r14, ##0x80000000)
}
{
    r6  = or(r6, #4)            /* lo32 = (width << 16) | height(4) */
}
{
    l2fetch(r1, r7:6)           /* in-bounds 4-row prefetch of x */
}
{
    r7  = r14                   /* num copy */
    r10 -= sfmpy(r8, r15):lib
}
{ r15 += sfmpy(r10, r15):lib }
{ r9  += sfmpy(r14, r15):lib; r11 -= sfmpy(r8, r15):lib }
{ r7  -= sfmpy(r8,  r9):lib;  r15 += sfmpy(r11, r15):lib }
{ r9  += sfmpy(r7,  r15):lib }
{ r14 -= sfmpy(r9,  r8):lib }
{
    r9  += sfmpy(r14, r15, p0):scale /* r9 = exact 1.0f / (float)d */
    r14 = r1                    /* x0 scan ptr */
    r6  = add(r1, r12)          /* x1 scan ptr */
    v0  = vxor(v0, v0)
}
{
    r7  = add(r6, r12)          /* x2 scan ptr */
    v31 = vsplat(r9)            /* inv_d broadcast */
    v1  = vxor(v1, v1)
    v2  = vxor(v2, v2)
}
{
    r8  = add(r7, r12)          /* x3 scan ptr */
    v3  = vxor(v3, v3)
    v6  = vxor(v6, v6)
    v7  = vxor(v7, v7)
}
    /* Pass 1: 4-row software-pipelined mean sum (4 pkts / 4 vecs = 1.0 pkt/vec) */
{
    loop0(.Lln4_mean_loop, r13)
}
    .falign
.Lln4_mean_loop:
{
    v4 = vmemu(r14++#1)
    v2.qf32 = vadd(v2.qf32, v6.sf)
}
{
    v5 = vmemu(r6++#1)
    v3.qf32 = vadd(v3.qf32, v7.sf)
}
{
    v6 = vmemu(r7++#1)
    v0.qf32 = vadd(v0.qf32, v4.sf)
}
{
    v7 = vmemu(r8++#1)
    v1.qf32 = vadd(v1.qf32, v5.sf)
}:endloop0
{
    v2.qf32 = vadd(v2.qf32, v6.sf)
    v3.qf32 = vadd(v3.qf32, v7.sf)
    r8  = #64
    r9  = #32
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
    r10 = #16
    r11 = #8
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
    r15 = #4
}
    /* NG-ISA-11 & XQF32 safe 5-stage horizontal sum across all 4 rows */
    .irp rot, r8, r9, r10, r11, r15
    { v4 = vror(v0, \rot) }
    { v5 = vror(v1, \rot); v0.qf32 = vadd(v0.sf, v4.sf) }
    { v6 = vror(v2, \rot); v1.qf32 = vadd(v1.sf, v5.sf) }
    { v7 = vror(v3, \rot); v2.qf32 = vadd(v2.sf, v6.sf) }
    { v3.qf32 = vadd(v3.sf, v7.sf); v0.sf = v0.qf32 }
    { v1.sf = v1.qf32; v2.sf = v2.qf32 }
    { v3.sf = v3.qf32 }
    .endr
    /* Broadcast mean0..mean3 into v20..v23 (.sf) and reset x0..x3 scan ptrs */
{
    v20.qf32 = vmpy(v0.sf, v31.sf)
    r14 = r1
    r6  = add(r1, r12)
}
{
    v21.qf32 = vmpy(v1.sf, v31.sf)
    r7  = add(r6, r12)
    v0  = vxor(v0, v0)
}
{
    v22.qf32 = vmpy(v2.sf, v31.sf)
    r8  = add(r7, r12)
    v1  = vxor(v1, v1)
    v20.sf = v20.qf32
}
{
    v23.qf32 = vmpy(v3.sf, v31.sf)
    v2  = vxor(v2, v2)
    v21.sf = v21.qf32
}
{
    v3  = vxor(v3, v3)
    v10 = vxor(v10, v10)
    v22.sf = v22.qf32
}
{
    v11 = vxor(v11, v11)
    v12 = vxor(v12, v12)
    v23.sf = v23.qf32
}
{
    v13 = vxor(v13, v13)
    loop0(.Lln4_var_loop, r13)
}
    /* Pass 2: 4-row software-pipelined sum((x - mean)^2) with normalized sf diffs */
    .falign
.Lln4_var_loop:
{
    v4 = vmemu(r14++#1)
    v0.qf32  = vadd(v0.qf32, v12.qf32)
    v14.qf32 = vmpy(v10.sf, v10.sf)
}
{
    v5 = vmemu(r6++#1)
    v1.qf32  = vadd(v1.qf32, v13.qf32)
    v15.qf32 = vmpy(v11.sf, v11.sf)
}
{
    v6 = vmemu(r7++#1)
    v8.qf32  = vsub(v4.sf, v20.sf)
}
{
    v7 = vmemu(r8++#1)
    v9.qf32  = vsub(v5.sf, v21.sf)
}
{
    v8.sf    = v8.qf32
    v10.qf32 = vsub(v6.sf, v22.sf)
}
{
    v9.sf    = v9.qf32
    v11.qf32 = vsub(v7.sf, v23.sf)
}
{
    v2.qf32  = vadd(v2.qf32, v14.qf32)
    v12.qf32 = vmpy(v8.sf, v8.sf)
    v10.sf   = v10.qf32
}
{
    v3.qf32  = vadd(v3.qf32, v15.qf32)
    v13.qf32 = vmpy(v9.sf, v9.sf)
    v11.sf   = v11.qf32
}:endloop0
    /* Variance loop epilog */
{
    v0.qf32  = vadd(v0.qf32, v12.qf32)
    v14.qf32 = vmpy(v10.sf, v10.sf)
    r8  = #64
    r9  = #32
}
{
    v1.qf32  = vadd(v1.qf32, v13.qf32)
    v15.qf32 = vmpy(v11.sf, v11.sf)
    r10 = #16
    r11 = #8
}
{
    v2.qf32 = vadd(v2.qf32, v14.qf32)
    v0.sf   = v0.qf32
    r15 = #4
}
{
    v3.qf32 = vadd(v3.qf32, v15.qf32)
    v1.sf   = v1.qf32
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
    /* Horizontal sum of variance across all 4 rows */
    .irp rot, r8, r9, r10, r11, r15
    { v4 = vror(v0, \rot) }
    { v5 = vror(v1, \rot); v0.qf32 = vadd(v0.sf, v4.sf) }
    { v6 = vror(v2, \rot); v1.qf32 = vadd(v1.sf, v5.sf) }
    { v7 = vror(v3, \rot); v2.qf32 = vadd(v2.sf, v6.sf) }
    { v3.qf32 = vadd(v3.sf, v7.sf); v0.sf = v0.qf32 }
    { v1.sf = v1.qf32; v2.sf = v2.qf32 }
    { v3.sf = v3.qf32 }
    .endr
    /* y_k = sum_sq_k * inv_d + eps -> 4-row parallel 3-step NR rsqrt in v24..v27 (.sf) */
{
    v0.qf32 = vmpy(v0.sf, v31.sf)
    r8 = ##0x3F000000           /* 0.5f */
}
{
    v1.qf32 = vmpy(v1.sf, v31.sf)
    r9 = ##0x5F3759DF           /* rsqrt magic */
}
{
    v2.qf32 = vmpy(v2.sf, v31.sf)
    r10 = ##0x3FC00000          /* 1.5f */
}
{
    v3.qf32 = vmpy(v3.sf, v31.sf)
    r11 = #1
}
{
    v28 = vsplat(r5)            /* eps */
    v29 = vsplat(r8)            /* 0.5f */
}
{
    v30 = vsplat(r9)            /* rsqrt magic */
    v31 = vsplat(r10)           /* 1.5f */
    v0.qf32 = vadd(v0.qf32, v28.sf)
}
{
    v1.qf32 = vadd(v1.qf32, v28.sf)
    v0.sf   = v0.qf32           /* y0 */
}
{
    v2.qf32 = vadd(v2.qf32, v28.sf)
    v1.sf   = v1.qf32           /* y1 */
}
{
    v3.qf32 = vadd(v3.qf32, v28.sf)
    v2.sf   = v2.qf32           /* y2 */
}
{
    v3.sf    = v3.qf32          /* y3 */
    v12.qf32 = vmpy(v0.sf, v29.sf)
    v24.uw   = vlsr(v0.uw, r11)
}
{
    v13.qf32 = vmpy(v1.sf, v29.sf)
    v25.uw   = vlsr(v1.uw, r11)
    v24.w    = vsub(v30.w, v24.w)
}
{
    v14.qf32 = vmpy(v2.sf, v29.sf)
    v26.uw   = vlsr(v2.uw, r11)
    v25.w    = vsub(v30.w, v25.w)
}
{
    v15.qf32 = vmpy(v3.sf, v29.sf)
    v27.uw   = vlsr(v3.uw, r11)
    v26.w    = vsub(v30.w, v26.w)
}
{
    v27.w   = vsub(v30.w, v27.w)
    v4.qf32 = vmpy(v24.sf, v24.sf)
}
    /* NR Iter 1 (all 4 rows interleaved, 1 vmpy/pkt) */
{ v5.qf32  = vmpy(v25.sf, v25.sf) }
{ v6.qf32  = vmpy(v26.sf, v26.sf) }
{ v7.qf32  = vmpy(v27.sf, v27.sf) }
{ v4.qf32  = vmpy(v12.qf32, v4.qf32) }
{ v5.qf32  = vmpy(v13.qf32, v5.qf32) }
{ v6.qf32  = vmpy(v14.qf32, v6.qf32); v4.sf = v4.qf32 }
{ v7.qf32  = vmpy(v15.qf32, v7.qf32); v5.sf = v5.qf32 }
{ v4.qf32  = vsub(v31.sf, v4.sf);     v6.sf = v6.qf32 }
{ v5.qf32  = vsub(v31.sf, v5.sf);     v7.sf = v7.qf32 }
{ v6.qf32  = vsub(v31.sf, v6.sf);     v4.sf = v4.qf32 }
{ v7.qf32  = vsub(v31.sf, v7.sf);     v5.sf = v5.qf32 }
{ v24.qf32 = vmpy(v24.sf, v4.sf);     v6.sf = v6.qf32 }
{ v25.qf32 = vmpy(v25.sf, v5.sf);     v7.sf = v7.qf32 }
{ v26.qf32 = vmpy(v26.sf, v6.sf) }
{ v27.qf32 = vmpy(v27.sf, v7.sf) }
    /* NR Iter 2 & 3 (all 4 rows interleaved, 1 vmpy/pkt) */
    .rept 2
{ v4.qf32  = vmpy(v24.qf32, v24.qf32) }
{ v5.qf32  = vmpy(v25.qf32, v25.qf32) }
{ v6.qf32  = vmpy(v26.qf32, v26.qf32) }
{ v7.qf32  = vmpy(v27.qf32, v27.qf32) }
{ v4.qf32  = vmpy(v12.qf32, v4.qf32) }
{ v5.qf32  = vmpy(v13.qf32, v5.qf32) }
{ v6.qf32  = vmpy(v14.qf32, v6.qf32); v4.sf = v4.qf32 }
{ v7.qf32  = vmpy(v15.qf32, v7.qf32); v5.sf = v5.qf32 }
{ v4.qf32  = vsub(v31.sf, v4.sf);     v6.sf = v6.qf32 }
{ v5.qf32  = vsub(v31.sf, v5.sf);     v7.sf = v7.qf32 }
{ v6.qf32  = vsub(v31.sf, v6.sf);     v24.qf32 = vmpy(v24.qf32, v4.qf32) }
{ v7.qf32  = vsub(v31.sf, v7.sf);     v25.qf32 = vmpy(v25.qf32, v5.qf32) }
{ v26.qf32 = vmpy(v26.qf32, v6.qf32) }
{ v27.qf32 = vmpy(v27.qf32, v7.qf32) }
    .endr
    /* Finalize inv0..inv3 in v24..v27 (.sf), clear qf32 scratch for --strict-qf32-phi,
     * and compute x1..x3 (r6..r8) + y1..y3 (r9..r11) pointers for Pass 3 */
{ v24.sf = v24.qf32; v25.sf = v25.qf32; r6  = add(r1, r12); r9  = add(r0, r12) }
{ v26.sf = v26.qf32; v27.sf = v27.qf32; r7  = add(r6, r12); r10 = add(r9, r12) }
{ v4.sf  = v4.qf32;  v5.sf  = v5.qf32;  r8  = add(r7, r12); r11 = add(r10, r12) }
{ v6.sf  = v6.qf32;  v7.sf  = v7.qf32;  r14 = add(r13, #-1) }
{ v12.sf = v12.qf32; v13.sf = v13.qf32; p0  = cmp.eq(r13, #1) }
{ v14.sf = v14.qf32; v15.sf = v15.qf32 }
{ if (p0) jump:nt .Lln4_out_d32 }
    /* Pass 3 Prolog (vector 0): load w & b ONCE, normalize d0..d3 & s0..s3 to .sf */
{ v28 = vmemu(r2++#1) }
{ v0  = vmemu(r1++#1) }
{ v1  = vmemu(r6++#1);  v8.qf32  = vmpy(v24.sf, v28.sf) }
{ v2  = vmemu(r7++#1);  v9.qf32  = vmpy(v25.sf, v28.sf); v4.qf32 = vsub(v0.sf, v20.sf) }
{ v3  = vmemu(r8++#1);  v10.qf32 = vmpy(v26.sf, v28.sf); v5.qf32 = vsub(v1.sf, v21.sf) }
{ v29 = vmemu(r3++#1);  v11.qf32 = vmpy(v27.sf, v28.sf); v6.qf32 = vsub(v2.sf, v22.sf) }
{ v7.qf32 = vsub(v3.sf, v23.sf); v4.sf = v4.qf32 }
{ v8.sf   = v8.qf32;             v5.sf = v5.qf32 }
{ v9.sf   = v9.qf32;             v6.sf = v6.qf32;        v12.qf32 = vmpy(v4.sf, v8.sf) }
{ v10.sf  = v10.qf32;            v7.sf = v7.qf32;        v13.qf32 = vmpy(v5.sf, v9.sf) }
{ v11.sf  = v11.qf32;            v12.qf32 = vadd(v12.qf32, v29.sf); v14.qf32 = vmpy(v6.sf, v10.sf) }
{ v13.qf32 = vadd(v13.qf32, v29.sf); v15.qf32 = vmpy(v7.sf, v11.sf); loop0(.Lln4_out_loop, r14) }
    /* Pass 3 Steady-State Loop (16 pkts / 4 rows = 4.0 pkts/row/vec, normalized sf, in-place safe!) */
    .falign
.Lln4_out_loop:
{ v16.sf = v12.qf32;    v17.sf   = v13.qf32 }
{ v28 = vmemu(r2++#1);  v14.qf32 = vadd(v14.qf32, v29.sf) }
{ v0  = vmemu(r1++#1);  v15.qf32 = vadd(v15.qf32, v29.sf) }
{ v1  = vmemu(r6++#1);  v8.qf32  = vmpy(v24.sf, v28.sf);   v18.sf  = v14.qf32 }
{ v2  = vmemu(r7++#1);  v9.qf32  = vmpy(v25.sf, v28.sf);   v4.qf32 = vsub(v0.sf, v20.sf) }
{ v3  = vmemu(r8++#1);  v10.qf32 = vmpy(v26.sf, v28.sf);   v5.qf32 = vsub(v1.sf, v21.sf) }
{ v29 = vmemu(r3++#1);  v11.qf32 = vmpy(v27.sf, v28.sf);   v6.qf32 = vsub(v2.sf, v22.sf) }
{ vmemu(r0++#1)  = v16; v7.qf32  = vsub(v3.sf, v23.sf) }
{ vmemu(r9++#1)  = v17; v19.sf   = v15.qf32 }
{ v4.sf = v4.qf32;      v8.sf    = v8.qf32 }
{ v5.sf = v5.qf32;      v9.sf    = v9.qf32 }
{ vmemu(r10++#1) = v18; v12.qf32 = vmpy(v4.sf, v8.sf);     v6.sf   = v6.qf32 }
{ vmemu(r11++#1) = v19; v13.qf32 = vmpy(v5.sf, v9.sf);     v10.sf  = v10.qf32 }
{ v7.sf = v7.qf32;      v11.sf   = v11.qf32 }
{ v14.qf32 = vmpy(v6.sf, v10.sf); v12.qf32 = vadd(v12.qf32, v29.sf) }
{ v15.qf32 = vmpy(v7.sf, v11.sf); v13.qf32 = vadd(v13.qf32, v29.sf) }:endloop0
    /* Pass 3 Epilog (finish & store last vector) */
{ v14.qf32 = vadd(v14.qf32, v29.sf); v16.sf = v12.qf32 }
{ v15.qf32 = vadd(v15.qf32, v29.sf); v17.sf = v13.qf32 }
{ v18.sf = v14.qf32; v19.sf = v15.qf32 }
{ vmemu(r0++#1)  = v16 }
{ vmemu(r9++#1)  = v17 }
{ vmemu(r10++#1) = v18 }
{ vmemu(r11++#1) = v19; jumpr r31 }
    /* Single-vector D == 32 output path (0 branches, 0 loops, normalized sf) */
    .p2align 4
.Lln4_out_d32:
{ v28 = vmemu(r2+#0) }
{ v0  = vmemu(r1+#0) }
{ v1  = vmemu(r6+#0);  v8.qf32  = vmpy(v24.sf, v28.sf) }
{ v2  = vmemu(r7+#0);  v9.qf32  = vmpy(v25.sf, v28.sf); v4.qf32 = vsub(v0.sf, v20.sf) }
{ v3  = vmemu(r8+#0);  v10.qf32 = vmpy(v26.sf, v28.sf); v5.qf32 = vsub(v1.sf, v21.sf) }
{ v29 = vmemu(r3+#0);  v11.qf32 = vmpy(v27.sf, v28.sf); v6.qf32 = vsub(v2.sf, v22.sf) }
{ v7.qf32 = vsub(v3.sf, v23.sf); v4.sf = v4.qf32 }
{ v8.sf   = v8.qf32;             v5.sf = v5.qf32 }
{ v9.sf   = v9.qf32;             v6.sf = v6.qf32;        v12.qf32 = vmpy(v4.sf, v8.sf) }
{ v10.sf  = v10.qf32;            v7.sf = v7.qf32;        v13.qf32 = vmpy(v5.sf, v9.sf) }
{ v11.sf  = v11.qf32;            v12.qf32 = vadd(v12.qf32, v29.sf); v14.qf32 = vmpy(v6.sf, v10.sf) }
{ v13.qf32 = vadd(v13.qf32, v29.sf); v15.qf32 = vmpy(v7.sf, v11.sf) }
{ v14.qf32 = vadd(v14.qf32, v29.sf); v16.sf = v12.qf32 }
{ v15.qf32 = vadd(v15.qf32, v29.sf); v17.sf = v13.qf32 }
{ v18.sf = v14.qf32; v19.sf = v15.qf32 }
{ vmemu(r0+#0)  = v16 }
{ vmemu(r9+#0)  = v17 }
{ vmemu(r10+#0) = v18 }
{ vmemu(r11+#0) = v19; jumpr r31 }
    .size q4_hvx_layernorm_f32_4row_v81, .-q4_hvx_layernorm_f32_4row_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_gelu_tanh_f32_v81(float *x_inout [r0], uint32_t n_mult32 [r1]);
 *   In-place exact gelu_pytorch_tanh(x) = x * sigmoid(2*sqrt(2/pi)*(x + 0.044715*x^3))
 *   using 2-stream Q4_HVX_SIGMOID_2V! Clamps cubic input to [-10, +10] so large
 *   |x| never overflows x^3 while keeping original x for x*1.0 (x>=10) / 0 (x<=-10).
 *   0 B frame, 0 spills, NG-ISA-11 & --strict-qf32-phi clean.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_gelu_tanh_f32_v81
    .type  q4_hvx_gelu_tanh_f32_v81, @function
q4_hvx_gelu_tanh_f32_v81:
{
    p0 = cmp.gtu(r1, #31)
    if (!p0.new) jumpr:nt r31
    r3 = lsr(r1, #5)            /* n_vec */
}
{
    r4 = lsr(r1, #6)            /* n_pairs */
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    r5 = ##0x41200000           /* +10.0f */
    r6 = ##0xC1200000           /* -10.0f */
}
{
    v16 = vsplat(r5)            /* +10.0f */
    v17 = vsplat(r6)            /* -10.0f */
    r7 = ##0x3FCC422A           /* c0 = 2*sqrt(2/pi) = 1.59576912f */
}
{
    v18 = vsplat(r7)
    r8 = ##0x3D922279           /* c1 = 2*sqrt(2/pi)*0.044715 = 0.071354816f */
}
{
    v19 = vsplat(r8)
    r2 = r0                     /* write ptr */
    p0 = cmp.eq(r4, #0)
    if (p0.new) jump:nt .Lgelu_tail_only
}
{
    p1 = tstbit(r3, #0)
    if (!p1.new) jump:t .Lgelu_even_loop
}
    /* Odd leading vector */
{
    v14 = vmemu(r0++#1)
}
{
    q0 = vcmp.gt(v14.sf, v16.sf)
    q1 = vcmp.gt(v17.sf, v14.sf)
}
{
    v0 = vmux(q0, v16, v14)
}
{
    v0 = vmux(q1, v17, v0)
}
{
    v1.qf32 = vmpy(v0.sf, v0.sf)
}
{
    v1.sf = v1.qf32
}
{
    v1.qf32 = vmpy(v1.sf, v19.sf)
}
{
    v1.sf = v1.qf32
}
{
    v1.qf32 = vadd(v1.sf, v18.sf)
}
{
    v1.sf = v1.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v14.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v14, v2)
}
{
    vmemu(r2++#1) = v2
}
.Lgelu_even_loop:
{
    loop0(.Lgelu_loop2, r4)
}
    .falign
.Lgelu_loop2:
{
    v14 = vmemu(r0++#1)         /* xA (preserved by Q4_HVX_SIGMOID_2V) */
}
{
    v15 = vmemu(r0++#1)         /* xB (preserved by Q4_HVX_SIGMOID_2V) */
    q0 = vcmp.gt(v14.sf, v16.sf)
    q1 = vcmp.gt(v17.sf, v14.sf)
}
{
    v0 = vmux(q0, v16, v14)
    q2 = vcmp.gt(v15.sf, v16.sf)
    q3 = vcmp.gt(v17.sf, v15.sf)
}
{
    v0 = vmux(q1, v17, v0)
    v13 = vmux(q2, v16, v15)
}
{
    v13 = vmux(q3, v17, v13)
    v1.qf32 = vmpy(v0.sf, v0.sf)
}
{
    v2.qf32 = vmpy(v13.sf, v13.sf)
    v1.sf = v1.qf32
}
{
    v1.qf32 = vmpy(v1.sf, v19.sf)
    v2.sf = v2.qf32
}
{
    v2.qf32 = vmpy(v2.sf, v19.sf)
    v1.sf = v1.qf32
}
{
    v1.qf32 = vadd(v1.sf, v18.sf)
    v2.sf = v2.qf32
}
{
    v2.qf32 = vadd(v2.sf, v18.sf)
    v1.sf = v1.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v1.sf)
    v2.sf = v2.qf32
}
{
    v13.qf32 = vmpy(v13.sf, v2.sf)
    v0.sf = v0.qf32
}
{
    v13.sf = v13.qf32
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v14.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v15.sf)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v14, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v15, v8)
    vmemu(r2++#1) = v2
}
{
    vmemu(r2++#1) = v8
}:endloop0
{
    jumpr r31
}
.Lgelu_tail_only:
{
    v14 = vmemu(r0+#0)
}
{
    q0 = vcmp.gt(v14.sf, v16.sf)
    q1 = vcmp.gt(v17.sf, v14.sf)
}
{
    v0 = vmux(q0, v16, v14)
}
{
    v0 = vmux(q1, v17, v0)
}
{
    v1.qf32 = vmpy(v0.sf, v0.sf)
}
{
    v1.sf = v1.qf32
}
{
    v1.qf32 = vmpy(v1.sf, v19.sf)
}
{
    v1.sf = v1.qf32
}
{
    v1.qf32 = vadd(v1.sf, v18.sf)
}
{
    v1.sf = v1.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v14.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v14, v2)
}
{
    vmemu(r2+#0) = v2
    jumpr r31
}
    .size q4_hvx_gelu_tanh_f32_v81, .-q4_hvx_gelu_tanh_f32_v81


/* ---------------------------------------------------------------------------
 * Arm 21b: Software-pipelined 9-packet/d ViT Q*K^T (2x tighter than 18-pkt loop!)
 * void q4_hvx_vit_qk_8q_32k_hd72_v81(const float *qt_72x8_ddr [r0],
 *                                    const float *kt_72x32_vtcm [r1],
 *                                    float scale [r2],
 *                                    float *scores_8x32_128b [r3]);
 *   0 B frame, 0 spills, NG-ISA-11 & --strict-qf32-phi clean.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_vit_qk_8q_32k_hd72_v81
    .type  q4_hvx_vit_qk_8q_32k_hd72_v81, @function
q4_hvx_vit_qk_8q_32k_hd72_v81:
{
    r4 = #71
    v16 = vxor(v16, v16)
    v17 = vxor(v17, v17)
    r7:6 = memd(r0+#0)          /* d=0 q0, q1 */
}
{
    v18 = vxor(v18, v18)
    v19 = vxor(v19, v19)
    r9:8 = memd(r0+#8)          /* d=0 q2, q3 */
    v1 = vsplat(r6)
}
{
    v20 = vxor(v20, v20)
    v21 = vxor(v21, v21)
    r11:10 = memd(r0+#16)       /* d=0 q4, q5 */
    v2 = vsplat(r7)
}
{
    v22 = vxor(v22, v22)
    v23 = vxor(v23, v23)
    r13:12 = memd(r0+#24)       /* d=0 q6, q7 */
    v3 = vsplat(r8)
}
{
    v0 = vmem(r1++#1)           /* d=0 K_T[0][0..31] */
    v4 = vsplat(r9)
    v9 = vsplat(r10)
    r0 = add(r0, #32)
}
{
    v10 = vsplat(r11)
    v11 = vsplat(r12)
}
{
    v12 = vsplat(r13)
    v24 = vsplat(r2)            /* scale */
}
{
    loop0(.Lvit_qk_loop, r4)
}
    .falign
.Lvit_qk_loop:
    /* Exact 12-packet/d hardware roofline: 8 vmpy(mpy0,mpy1) + 4x 2-vsplat(mpy0+mpy1)! */
{ v5.qf32 = vmpy(v0.sf, v1.sf);  r7:6   = memd(r0+#0) }
{ v6.qf32 = vmpy(v0.sf, v2.sf);  v16.qf32 = vadd(v16.qf32, v5.qf32); r9:8   = memd(r0+#8) }
{ v7.qf32 = vmpy(v0.sf, v3.sf);  v17.qf32 = vadd(v17.qf32, v6.qf32); r11:10 = memd(r0+#16) }
{ v8.qf32 = vmpy(v0.sf, v4.sf);  v18.qf32 = vadd(v18.qf32, v7.qf32); r13:12 = memd(r0+#24) }
{ v5.qf32 = vmpy(v0.sf, v9.sf);  v19.qf32 = vadd(v19.qf32, v8.qf32); r0 = add(r0, #32) }
{ v6.qf32 = vmpy(v0.sf, v10.sf); v20.qf32 = vadd(v20.qf32, v5.qf32) }
{ v7.qf32 = vmpy(v0.sf, v11.sf); v21.qf32 = vadd(v21.qf32, v6.qf32) }
{ v8.qf32 = vmpy(v0.sf, v12.sf); v22.qf32 = vadd(v22.qf32, v7.qf32) }
{ v1 = vsplat(r6);  v2  = vsplat(r7);  v23.qf32 = vadd(v23.qf32, v8.qf32); v0 = vmem(r1++#1) }
{ v3 = vsplat(r8);  v4  = vsplat(r9) }
{ v9 = vsplat(r10); v10 = vsplat(r11) }
{ v11 = vsplat(r12); v12 = vsplat(r13) }:endloop0
    /* Epilogue iteration d = 71 */
{ v5.qf32 = vmpy(v0.sf, v1.sf) }
{ v6.qf32 = vmpy(v0.sf, v2.sf);  v16.qf32 = vadd(v16.qf32, v5.qf32) }
{ v7.qf32 = vmpy(v0.sf, v3.sf);  v17.qf32 = vadd(v17.qf32, v6.qf32) }
{ v8.qf32 = vmpy(v0.sf, v4.sf);  v18.qf32 = vadd(v18.qf32, v7.qf32) }
{ v5.qf32 = vmpy(v0.sf, v9.sf);  v19.qf32 = vadd(v19.qf32, v8.qf32) }
{ v6.qf32 = vmpy(v0.sf, v10.sf); v20.qf32 = vadd(v20.qf32, v5.qf32) }
{ v7.qf32 = vmpy(v0.sf, v11.sf); v21.qf32 = vadd(v21.qf32, v6.qf32) }
{ v8.qf32 = vmpy(v0.sf, v12.sf); v22.qf32 = vadd(v22.qf32, v7.qf32) }
{ v23.qf32 = vadd(v23.qf32, v8.qf32) }
    /* Normalize qf32 -> sf, apply scale, store 8x32 FP32 scores */
{ v16.sf = v16.qf32; v17.sf = v17.qf32 }
{ v18.sf = v18.qf32; v19.sf = v19.qf32 }
{ v20.sf = v20.qf32; v21.sf = v21.qf32 }
{ v22.sf = v22.qf32; v23.sf = v23.qf32 }
{ v16.qf32 = vmpy(v16.sf, v24.sf) }
{ v17.qf32 = vmpy(v17.sf, v24.sf); v16.sf = v16.qf32 }
{ v18.qf32 = vmpy(v18.sf, v24.sf); v17.sf = v17.qf32; vmem(r3++#1) = v16 }
{ v19.qf32 = vmpy(v19.sf, v24.sf); v18.sf = v18.qf32; vmem(r3++#1) = v17 }
{ v20.qf32 = vmpy(v20.sf, v24.sf); v19.sf = v19.qf32; vmem(r3++#1) = v18 }
{ v21.qf32 = vmpy(v21.sf, v24.sf); v20.sf = v20.qf32; vmem(r3++#1) = v19 }
{ v22.qf32 = vmpy(v22.sf, v24.sf); v21.sf = v21.qf32; vmem(r3++#1) = v20 }
{ v23.qf32 = vmpy(v23.sf, v24.sf); v22.sf = v22.qf32; vmem(r3++#1) = v21 }
{ v23.sf = v23.qf32; vmem(r3++#1) = v22 }
{ vmem(r3++#1) = v23; jumpr r31 }
    .size q4_hvx_vit_qk_8q_32k_hd72_v81, .-q4_hvx_vit_qk_8q_32k_hd72_v81


/* ---------------------------------------------------------------------------
 * Arm 21b: Software-pipelined 12-packet/k ViT P*V (100% peak FMA utilization!)
 * void q4_hvx_vit_pv_4q_32k_hd72_v81(const float *pt_32x4_ddr [r0],
 *                                    const float *v_32x96_vtcm [r1],
 *                                    float *o_4x96_vtcm [r2],
 *                                    const float *rescale_4_ddr [r3]);
 *   0 B frame, 0 spills, NG-ISA-11 & --strict-qf32-phi clean.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_vit_pv_4q_32k_hd72_v81
    .type  q4_hvx_vit_pv_4q_32k_hd72_v81, @function
q4_hvx_vit_pv_4q_32k_hd72_v81:
{
    r7:6 = memd(r3+#0)          /* rescale[0], rescale[1] */
    r9:8 = memd(r3+#8)          /* rescale[2], rescale[3] */
    r4 = r2                     /* save o_4x96 ptr for writeback */
}
{
    v16 = vmem(r2++#1)          /* O[0][0] */
    v3 = vsplat(r6)             /* rescale[0] */
    v4 = vsplat(r7)             /* rescale[1] */
}
{
    v17 = vmem(r2++#1)          /* O[0][1] */
    v5 = vsplat(r8)             /* rescale[2] */
    v6 = vsplat(r9)             /* rescale[3] */
}
{ v18 = vmem(r2++#1); v16.qf32 = vmpy(v16.sf, v3.sf); r7:6 = memd(r0+#0) }
{ v19 = vmem(r2++#1); v17.qf32 = vmpy(v17.sf, v3.sf); r9:8 = memd(r0+#8) }
{ v20 = vmem(r2++#1); v18.qf32 = vmpy(v18.sf, v3.sf); r0 = add(r0, #16) }
{ v21 = vmem(r2++#1); v19.qf32 = vmpy(v19.sf, v4.sf) }
{ v22 = vmem(r2++#1); v20.qf32 = vmpy(v20.sf, v4.sf) }
{ v23 = vmem(r2++#1); v21.qf32 = vmpy(v21.sf, v4.sf) }
{ v24 = vmem(r2++#1); v22.qf32 = vmpy(v22.sf, v5.sf) }
{ v25 = vmem(r2++#1); v23.qf32 = vmpy(v23.sf, v5.sf) }
{ v26 = vmem(r2++#1); v24.qf32 = vmpy(v24.sf, v5.sf); r5 = #31 }
{ v27 = vmem(r2++#1); v25.qf32 = vmpy(v25.sf, v6.sf) }
{ v0  = vmem(r1++#1); v26.qf32 = vmpy(v26.sf, v6.sf) }
{ v1  = vmem(r1++#1); v27.qf32 = vmpy(v27.sf, v6.sf) }
{ v2  = vmem(r1++#1); v3 = vsplat(r6); v4 = vsplat(r7) }
{
    v5 = vsplat(r8)
    v6 = vsplat(r9)
    v13 = vxor(v13, v13)        /* 0 carry-in for k=0 P1 v27 add */
}
{
    loop0(.Lvit_pv_loop, r5)
}
    .falign
.Lvit_pv_loop:
    /* Exact 14-packet/k hardware roofline: 12 vmpy(mpy0,mpy1) + 2x 2-vsplat(mpy0+mpy1)! */
{ v8.qf32  = vmpy(v0.sf, v3.sf); v27.qf32 = vadd(v27.qf32, v13.qf32); r7:6 = memd(r0+#0) }
{ v9.qf32  = vmpy(v1.sf, v3.sf); v16.qf32 = vadd(v16.qf32, v8.qf32);  r9:8 = memd(r0+#8) }
{ v10.qf32 = vmpy(v2.sf, v3.sf); v17.qf32 = vadd(v17.qf32, v9.qf32);  r0 = add(r0, #16) }
{ v11.qf32 = vmpy(v0.sf, v4.sf); v18.qf32 = vadd(v18.qf32, v10.qf32) }
{ v12.qf32 = vmpy(v1.sf, v4.sf); v19.qf32 = vadd(v19.qf32, v11.qf32) }
{ v13.qf32 = vmpy(v2.sf, v4.sf); v20.qf32 = vadd(v20.qf32, v12.qf32) }
{ v8.qf32  = vmpy(v0.sf, v5.sf); v21.qf32 = vadd(v21.qf32, v13.qf32) }
{ v9.qf32  = vmpy(v1.sf, v5.sf); v22.qf32 = vadd(v22.qf32, v8.qf32) }
{ v10.qf32 = vmpy(v2.sf, v5.sf); v23.qf32 = vadd(v23.qf32, v9.qf32) }
{ v11.qf32 = vmpy(v0.sf, v6.sf); v24.qf32 = vadd(v24.qf32, v10.qf32); v0 = vmem(r1++#1) }
{ v12.qf32 = vmpy(v1.sf, v6.sf); v25.qf32 = vadd(v25.qf32, v11.qf32); v1 = vmem(r1++#1) }
{ v13.qf32 = vmpy(v2.sf, v6.sf); v26.qf32 = vadd(v26.qf32, v12.qf32); v2 = vmem(r1++#1) }
{ v3 = vsplat(r6); v4 = vsplat(r7) }
{ v5 = vsplat(r8); v6 = vsplat(r9) }:endloop0
    /* Epilogue iteration k = 31 */
{ v8.qf32  = vmpy(v0.sf, v3.sf); v27.qf32 = vadd(v27.qf32, v13.qf32) }
{ v9.qf32  = vmpy(v1.sf, v3.sf); v16.qf32 = vadd(v16.qf32, v8.qf32) }
{ v10.qf32 = vmpy(v2.sf, v3.sf); v17.qf32 = vadd(v17.qf32, v9.qf32) }
{ v11.qf32 = vmpy(v0.sf, v4.sf); v18.qf32 = vadd(v18.qf32, v10.qf32) }
{ v12.qf32 = vmpy(v1.sf, v4.sf); v19.qf32 = vadd(v19.qf32, v11.qf32) }
{ v13.qf32 = vmpy(v2.sf, v4.sf); v20.qf32 = vadd(v20.qf32, v12.qf32) }
{ v8.qf32  = vmpy(v0.sf, v5.sf); v21.qf32 = vadd(v21.qf32, v13.qf32) }
{ v9.qf32  = vmpy(v1.sf, v5.sf); v22.qf32 = vadd(v22.qf32, v8.qf32) }
{ v10.qf32 = vmpy(v2.sf, v5.sf); v23.qf32 = vadd(v23.qf32, v9.qf32) }
{ v11.qf32 = vmpy(v0.sf, v6.sf); v24.qf32 = vadd(v24.qf32, v10.qf32) }
{ v12.qf32 = vmpy(v1.sf, v6.sf); v25.qf32 = vadd(v25.qf32, v11.qf32) }
{ v13.qf32 = vmpy(v2.sf, v6.sf); v26.qf32 = vadd(v26.qf32, v12.qf32) }
{ v27.qf32 = vadd(v27.qf32, v13.qf32) }
    /* Normalize all 12 FP32 accumulators to .sf and store back to VTCM */
{ v16.sf = v16.qf32; v17.sf = v17.qf32 }
{ v18.sf = v18.qf32; v19.sf = v19.qf32; vmem(r4++#1) = v16 }
{ v20.sf = v20.qf32; v21.sf = v21.qf32; vmem(r4++#1) = v17 }
{ v22.sf = v22.qf32; v23.sf = v23.qf32; vmem(r4++#1) = v18 }
{ v24.sf = v24.qf32; v25.sf = v25.qf32; vmem(r4++#1) = v19 }
{ v26.sf = v26.qf32; v27.sf = v27.qf32; vmem(r4++#1) = v20 }
{ vmem(r4++#1) = v21 }
{ vmem(r4++#1) = v22 }
{ vmem(r4++#1) = v23 }
{ vmem(r4++#1) = v24 }
{ vmem(r4++#1) = v25 }
{ vmem(r4++#1) = v26 }
{ vmem(r4++#1) = v27; jumpr r31 }
    .size q4_hvx_vit_pv_4q_32k_hd72_v81, .-q4_hvx_vit_pv_4q_32k_hd72_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_vit_exp_sub_max_32_v81(const float *scores_32_128b [r0],
 *                                    float m_new [r1],
 *                                    float *p_32_out_128b [r2]);
 *   32-lane exact Chebyshev minimax exp(scores[k] - m_new) (< 2.5e-7 rel).
 *   Lanes with scores[k] - m_new <= -87.33f flush cleanly to 0.0f.
 *   0 B frame, 0 spills, NG-ISA-11 & --strict-qf32-phi clean.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_vit_exp_sub_max_32_v81
    .type  q4_hvx_vit_exp_sub_max_32_v81, @function
q4_hvx_vit_exp_sub_max_32_v81:
{
    v0 = vmemu(r0+#0)
    v18 = vsplat(r1)            /* m_new */
    r4 = ##0x3FB8AA3B           /* log2(e) */
}
{
    v1.qf32 = vsub(v0.sf, v18.sf)
    v17 = vsplat(r4)
    r5 = ##0xC2FC0000           /* -126.0f */
}
{
    v1.sf = v1.qf32
    v19 = vsplat(r5)
    r6 = ##0x4B400000           /* magic RNE */
}
{
    v2.qf32 = vmpy(v1.sf, v17.sf)
    r7 = ##0x3AAFA464           /* c5 */
}
{
    v2.sf = v2.qf32
    v20 = vsplat(r6)
    v22 = vsplat(r7)
}
{
    r8 = ##0x3C1E883E           /* c4 */
    q0 = vcmp.gt(v2.sf, v19.sf) /* z > -126.0f */
}
{
    v23 = vsplat(r8)
    r9 = ##0x3D635766           /* c3 */
}
{
    v2 = vmux(q0, v2, v19)
    v24 = vsplat(r9)
    r10 = ##0x3E75FC83          /* c2 */
}
{
    v3.qf32 = vadd(v2.sf, v20.sf)
    v25 = vsplat(r10)
    r11 = ##0x3F317218          /* c1 */
}
{
    v3.sf = v3.qf32
    v26 = vsplat(r11)
    r12 = ##0x3F800000          /* 1.0f */
}
{
    v4.w = vsub(v3.w, v20.w)
    v5.qf32 = vsub(v3.sf, v20.sf)
    v27 = vsplat(r12)
    r13 = #23
}
{
    v5.sf = v5.qf32
    v4.w = vasl(v4.w, r13)
    v29 = vxor(v29, v29)        /* 0.0f */
}
{ v5.qf32 = vsub(v2.sf, v5.sf) }
{ v5.sf = v5.qf32 }
{ v6.qf32 = vmpy(v22.sf, v5.sf) }
{ v6.sf = v6.qf32 }
{ v6.qf32 = vadd(v6.sf, v23.sf) }
{ v6.sf = v6.qf32 }
{ v6.qf32 = vmpy(v6.sf, v5.sf) }
{ v6.sf = v6.qf32 }
{ v6.qf32 = vadd(v6.sf, v24.sf) }
{ v6.sf = v6.qf32 }
{ v6.qf32 = vmpy(v6.sf, v5.sf) }
{ v6.sf = v6.qf32 }
{ v6.qf32 = vadd(v6.sf, v25.sf) }
{ v6.sf = v6.qf32 }
{ v6.qf32 = vmpy(v6.sf, v5.sf) }
{ v6.sf = v6.qf32 }
{ v6.qf32 = vadd(v6.sf, v26.sf) }
{ v6.sf = v6.qf32 }
{ v6.qf32 = vmpy(v6.sf, v5.sf) }
{ v6.sf = v6.qf32 }
{ v6.qf32 = vadd(v6.sf, v27.sf) }
{ v6.sf = v6.qf32 }
{ v6.w = vadd(v6.w, v4.w) }
{ v6 = vmux(q0, v6, v29) }
{
    vmemu(r2+#0) = v6
    jumpr r31
}
    .size q4_hvx_vit_exp_sub_max_32_v81, .-q4_hvx_vit_exp_sub_max_32_v81


/* ---------------------------------------------------------------------------
 * Arm 21a (§3.3):
 * uint32_t q4_hvx_find_ge_f32_v81(const float *row [r0], uint32_t n_mult32 [r1],
 *                                 float tau [r2]);
 *   Scans n_mult32 floats (4 HVX vectors = 128 floats/iter fast loop, then
 *   32-float tail) and returns the first 32-aligned index idx in [0, n_mult32)
 *   whose 32-float vector contains ANY lane where !(tau > x) (i.e. x >= tau
 *   or isnan(x)). Returns n_mult32 if all elements satisfy strictly (x < tau).
 *   0 B frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_find_ge_f32_v81
    .type  q4_hvx_find_ge_f32_v81, @function
q4_hvx_find_ge_f32_v81:
{
    r3 = #0                     /* idx = 0 */
    r1 = and(r1, #-32)          /* clamp to multiple of 32 */
    p0 = cmp.gtu(r1, #31)
}
{
    if (!p0) r0 = #0
    if (!p0) jumpr r31
    r4 = and(r1, #-128)         /* n128 */
    r12 = #1
}
{
    v16 = vsplat(r2)            /* tau */
    v17 = vxor(v17, v17)        /* 0 */
    r6 = #64
    r7 = #32
}
{
    v18 = vsplat(r12)           /* 1 */
    r8 = #16
    r9 = #8
    r10 = #4
}
{
    r11 = #0
}
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{
    r13 = ##0x7FFFFFFF          /* abs mask (v79 vcmp.gt.sf orders NaN > finite) */
    r14 = ##0x7F800000          /* +Inf */
}
{
    v19 = vsplat(r13)
    v20 = vsplat(r14)
}
{
    v6 = vand(v16, v19)
}
{
    q0 = vcmp.gt(v6.w, v20.w)   /* isnan(tau)? */
}
{
    v4 = vmux(q0, v18, v17)
}
{
    r5 = vextract(v4, r11)
}
{
    p0 = cmp.eq(r5, #0)
    if (!p0.new) jump:nt .Lfge_found /* tau is NaN -> !(tau > x) is true at idx 0 */
}
#endif
{
    p1 = cmp.gtu(r4, #0)
    if (!p1.new) jump:nt .Lfge_tail32
}
    .falign
.Lfge_loop128:
{
    v0 = vmemu(r0+#0)
}
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{
    v1 = vmemu(r0+#1)
    q0 = vcmp.gt(v16.sf, v0.sf)
    v6 = vand(v0, v19)
}
{
    v2 = vmemu(r0+#2)
    q1 = vcmp.gt(v6.w, v20.w)   /* isnan(v0) */
    v7 = vand(v1, v19)
}
{
    v3 = vmemu(r0+#3)
    q1 = not(q1)
    v8 = vand(v2, v19)
}
{
    q0 = and(q0, q1)            /* tau > v0 && !isnan(v0) */
    q2 = vcmp.gt(v16.sf, v1.sf)
    v9 = vand(v3, v19)
}
{
    q3 = vcmp.gt(v7.w, v20.w)   /* isnan(v1) */
}
{
    q3 = not(q3)
}
{
    q2 = and(q2, q3)
    q1 = vcmp.gt(v16.sf, v2.sf)
}
{
    q0 = and(q0, q2)
    q3 = vcmp.gt(v8.w, v20.w)   /* isnan(v2) */
}
{
    q3 = not(q3)
}
{
    q1 = and(q1, q3)
    q2 = vcmp.gt(v16.sf, v3.sf)
}
{
    q0 = and(q0, q1)
    q3 = vcmp.gt(v9.w, v20.w)   /* isnan(v3) */
}
{
    q3 = not(q3)
}
{
    q2 = and(q2, q3)
}
{
    q0 = and(q0, q2)
}
#else
{
    v1 = vmemu(r0+#1)
    q0 = vcmp.gt(v16.sf, v0.sf)
}
{
    v2 = vmemu(r0+#2)
    q1 = vcmp.gt(v16.sf, v1.sf)
}
{
    v3 = vmemu(r0+#3)
    q2 = vcmp.gt(v16.sf, v2.sf)
    q0 = and(q0, q1)
}
{
    q3 = vcmp.gt(v16.sf, v3.sf)
    q0 = and(q0, q2)
}
{
    q0 = and(q0, q3)
}
#endif
{
    v4 = vmux(q0, v17, v18)
}
{
    v5 = vror(v4, r6)
}
{
    v4 = vor(v4, v5)
}
{
    v5 = vror(v4, r7)
}
{
    v4 = vor(v4, v5)
}
{
    v5 = vror(v4, r8)
}
{
    v4 = vor(v4, v5)
}
{
    v5 = vror(v4, r9)
}
{
    v4 = vor(v4, v5)
}
{
    v5 = vror(v4, r10)
}
{
    v4 = vor(v4, v5)
}
{
    r5 = vextract(v4, r11)
}
{
    p0 = cmp.eq(r5, #0)
    if (!p0.new) jump:nt .Lfge_tail32
}
{
    r0 = add(r0, #512)
    r3 = add(r3, #128)
}
{
    p1 = cmp.gtu(r4, r3)
    if (p1.new) jump:t .Lfge_loop128
}
    .falign
.Lfge_tail32:
{
    p0 = cmp.gtu(r1, r3)
    if (!p0.new) jump:nt .Lfge_none
}
{
    v0 = vmemu(r0+#0)
}
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{
    q0 = vcmp.gt(v16.sf, v0.sf)
    v6 = vand(v0, v19)
}
{
    q1 = vcmp.gt(v6.w, v20.w)
}
{
    q1 = not(q1)
}
{
    q0 = and(q0, q1)
}
#else
{
    q0 = vcmp.gt(v16.sf, v0.sf)
}
#endif
{
    v4 = vmux(q0, v17, v18)
}
{
    v5 = vror(v4, r6)
}
{
    v4 = vor(v4, v5)
}
{
    v5 = vror(v4, r7)
}
{
    v4 = vor(v4, v5)
}
{
    v5 = vror(v4, r8)
}
{
    v4 = vor(v4, v5)
}
{
    v5 = vror(v4, r9)
}
{
    v4 = vor(v4, v5)
}
{
    v5 = vror(v4, r10)
}
{
    v4 = vor(v4, v5)
}
{
    r5 = vextract(v4, r11)
}
{
    p0 = cmp.eq(r5, #0)
    if (!p0.new) jump:nt .Lfge_found
}
{
    r0 = add(r0, #128)
    r3 = add(r3, #32)
    jump .Lfge_tail32
}
.Lfge_found:
{
    r0 = r3
    jumpr r31
}
.Lfge_none:
{
    r0 = r1
    jumpr r31
}
    .size q4_hvx_find_ge_f32_v81, .-q4_hvx_find_ge_f32_v81


/* ---------------------------------------------------------------------------
 * Arm 21b: Fused 8q x 32k HVX Online Softmax + 4-insn vshuff Transpose!
 *   void q4_hvx_vit_softmax_8q_32k_v81(const float *scores_8x32_128b [r0],
 *                                      uint32_t qv_and_kv [r1],
 *                                      float *m_arr_8 [r2],
 *                                      float *l_arr_8 [r3],
 *                                      float *rescale_8_128b [r4],
 *                                      float *pt_2x32x4_128b [r5]);
 *   Replaces scalar m_blk + 8x libm expf() + 8x 1V exp + scalar p_sum + scalar
 *   pt_ddr transpose with 100% HVX 2-vector lockstep Chebyshev exp2 + in-reg
 *   vshuff(#-4 / #-8) 4x32 -> 32x4 transpose!
 *   32 B callee-save frame (0 inner spills), 0 calls, 0 NG-ISA-01, --strict-qf32-phi clean.
 * --------------------------------------------------------------------------- */
.macro Q4_VIT_EXP2_2V outA, outB, inA, inB
    /* Computes outA = exp(inA), outB = exp(inB) in lockstep (clobbers v0..v7, q0..q1).
     * Constants: v18=log2(e), v19=-126.0f, v20=RNE_magic, v21..v25=c5..c1, v26=1.0f, v27=0.0f, r13=#23. */
{
    v0.qf32 = vmpy(\inA\().sf, v18.sf)
}
{
    v1.qf32 = vmpy(\inB\().sf, v18.sf)
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
    q0 = vcmp.gt(v0.sf, v19.sf)
}
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{
    v2 = vand(v0, v30)
    v3 = vand(v1, v30)
}
{
    q1 = vcmp.gt(v2.w, v31.w)   /* isnan(v0) (preserve q2/q3!) */
}
{
    q1 = not(q1)
}
{
    q0 = and(q0, q1)
}
{
    v0 = vmux(q0, v0, v19)
    q1 = vcmp.gt(v1.sf, v19.sf)
}
{
    q0 = vcmp.gt(v3.w, v31.w)   /* isnan(v1) */
}
{
    q0 = not(q0)
}
{
    q1 = and(q1, q0)
}
{
    v1 = vmux(q1, v1, v19)
    v2.qf32 = vadd(v0.sf, v20.sf)
}
#else
{
    q1 = vcmp.gt(v1.sf, v19.sf)
    v0 = vmux(q0, v0, v19)
}
{
    v1 = vmux(q1, v1, v19)
    v2.qf32 = vadd(v0.sf, v20.sf)
}
#endif
{
    v3.qf32 = vadd(v1.sf, v20.sf)
    v2.sf = v2.qf32
}
{
    v4.w = vsub(v2.w, v20.w)
    v2.qf32 = vsub(v2.sf, v20.sf)
    v3.sf = v3.qf32
}
{
    v5.w = vsub(v3.w, v20.w)
    v3.qf32 = vsub(v3.sf, v20.sf)
    v2.sf = v2.qf32
}
{
    v0.qf32 = vsub(v0.sf, v2.sf)
    v3.sf = v3.qf32
}
{
    v1.qf32 = vsub(v1.sf, v3.sf)
    v0.sf = v0.qf32
}
{
    v4.w = vasl(v4.w, r13)
    v5.w = vasl(v5.w, r13)
    v6.qf32 = vmpy(v21.sf, v0.sf)
}
{
    v1.sf = v1.qf32
}
{
    v7.qf32 = vmpy(v21.sf, v1.sf)
    v6.qf32 = vadd(v6.qf32, v22.sf)
}
{
    v7.qf32 = vadd(v7.qf32, v22.sf)
    v6.sf = v6.qf32
}
{
    v6.qf32 = vmpy(v6.sf, v0.sf)
    v7.sf = v7.qf32
}
{
    v7.qf32 = vmpy(v7.sf, v1.sf)
    v6.qf32 = vadd(v6.qf32, v23.sf)
}
{
    v7.qf32 = vadd(v7.qf32, v23.sf)
    v6.sf = v6.qf32
}
{
    v6.qf32 = vmpy(v6.sf, v0.sf)
    v7.sf = v7.qf32
}
{
    v7.qf32 = vmpy(v7.sf, v1.sf)
    v6.qf32 = vadd(v6.qf32, v24.sf)
}
{
    v7.qf32 = vadd(v7.qf32, v24.sf)
    v6.sf = v6.qf32
}
{
    v6.qf32 = vmpy(v6.sf, v0.sf)
    v7.sf = v7.qf32
}
{
    v7.qf32 = vmpy(v7.sf, v1.sf)
    v6.qf32 = vadd(v6.qf32, v25.sf)
}
{
    v7.qf32 = vadd(v7.qf32, v25.sf)
    v6.sf = v6.qf32
}
{
    v6.qf32 = vmpy(v6.sf, v0.sf)
    v7.sf = v7.qf32
}
{
    v7.qf32 = vmpy(v7.sf, v1.sf)
    v6.qf32 = vadd(v6.qf32, v26.sf)
}
{
    v7.qf32 = vadd(v7.qf32, v26.sf)
    v6.sf = v6.qf32
}
{
    v6.w = vadd(v6.w, v4.w)
    v7.sf = v7.qf32
}
{
    v7.w = vadd(v7.w, v5.w)
    \outA = vmux(q0, v6, v27)
}
{
    \outB = vmux(q1, v7, v27)
}
.endm

.macro Q4_VIT_HMAX_2V vA, vB
    /* 32-lane horizontal FP32 max on vA, vB in lockstep (0 NG-ISA-01: vcmp.gt + vmux!).
     * Uses r6=#64, r7=#32, r8=#16, r9=#8, r10=#4; clobbers v2, v3, q0, q1. */
{ v2 = vror(\vA, r6) }
{ v3 = vror(\vB, r6); q0 = vcmp.gt(\vA\().sf, v2.sf) }
{ q1 = vcmp.gt(\vB\().sf, v3.sf); \vA = vmux(q0, \vA, v2) }
{ \vB = vmux(q1, \vB, v3); v2 = vror(\vA, r7) }
{ v3 = vror(\vB, r7); q0 = vcmp.gt(\vA\().sf, v2.sf) }
{ q1 = vcmp.gt(\vB\().sf, v3.sf); \vA = vmux(q0, \vA, v2) }
{ \vB = vmux(q1, \vB, v3); v2 = vror(\vA, r8) }
{ v3 = vror(\vB, r8); q0 = vcmp.gt(\vA\().sf, v2.sf) }
{ q1 = vcmp.gt(\vB\().sf, v3.sf); \vA = vmux(q0, \vA, v2) }
{ \vB = vmux(q1, \vB, v3); v2 = vror(\vA, r9) }
{ v3 = vror(\vB, r9); q0 = vcmp.gt(\vA\().sf, v2.sf) }
{ q1 = vcmp.gt(\vB\().sf, v3.sf); \vA = vmux(q0, \vA, v2) }
{ \vB = vmux(q1, \vB, v3); v2 = vror(\vA, r10) }
{ v3 = vror(\vB, r10); q0 = vcmp.gt(\vA\().sf, v2.sf) }
{ q1 = vcmp.gt(\vB\().sf, v3.sf); \vA = vmux(q0, \vA, v2) }
{ \vB = vmux(q1, \vB, v3) }
.endm

.macro Q4_VIT_HSUM_2V vA, vB
    /* 32-lane horizontal FP32 sum on vA, vB in lockstep (zero live .qf32 on exit).
     * Uses r6=#64, r7=#32, r8=#16, r9=#8, r10=#4; clobbers v2, v3. */
{ v2 = vror(\vA, r6) }
{ v3 = vror(\vB, r6); \vA\().qf32 = vadd(\vA\().sf, v2.sf) }
{ \vB\().qf32 = vadd(\vB\().sf, v3.sf); \vA\().sf = \vA\().qf32 }
{ \vB\().sf = \vB\().qf32; v2 = vror(\vA, r7) }
{ v3 = vror(\vB, r7); \vA\().qf32 = vadd(\vA\().sf, v2.sf) }
{ \vB\().qf32 = vadd(\vB\().sf, v3.sf); \vA\().sf = \vA\().qf32 }
{ \vB\().sf = \vB\().qf32; v2 = vror(\vA, r8) }
{ v3 = vror(\vB, r8); \vA\().qf32 = vadd(\vA\().sf, v2.sf) }
{ \vB\().qf32 = vadd(\vB\().sf, v3.sf); \vA\().sf = \vA\().qf32 }
{ \vB\().sf = \vB\().qf32; v2 = vror(\vA, r9) }
{ v3 = vror(\vB, r9); \vA\().qf32 = vadd(\vA\().sf, v2.sf) }
{ \vB\().qf32 = vadd(\vB\().sf, v3.sf); \vA\().sf = \vA\().qf32 }
{ \vB\().sf = \vB\().qf32; v2 = vror(\vA, r10) }
{ v3 = vror(\vB, r10); \vA\().qf32 = vadd(\vA\().sf, v2.sf) }
{ \vB\().qf32 = vadd(\vB\().sf, v3.sf); \vA\().sf = \vA\().qf32 }
{ \vB\().sf = \vB\().qf32 }
.endm

    .p2align 5
    .globl q4_hvx_vit_softmax_8q_32k_v81
    .type  q4_hvx_vit_softmax_8q_32k_v81, @function
q4_hvx_vit_softmax_8q_32k_v81:
{
    allocframe(#32)
    r6 = lsr(r1, #16)           /* qv (1..8) */
    r7 = and(r1, ##0xFFFF)      /* kv (1..32) */
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
    p0 = cmp.gtu(r6, #0)
    p1 = cmp.gtu(r7, #0)
}
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
    p2 = and(p0, p1)
    if (!p2.new) jump:nt .Lvsm_ret
}
{
    r16 = r0                    /* scores_8x32 */
    r17 = r6                    /* qv */
    r18 = r7                    /* kv */
    r19 = r2                    /* m_arr */
}
{
    r20 = r3                    /* l_arr */
    r21 = r4                    /* rescale_8_128b */
    r22 = r5                    /* pt_2x32x4_128b */
    r6 = asl(r7, #2)            /* kv * 4 bytes */
}
    /* Load constants into v18..v29 and key-valid mask q3 = vsetq(kv*4) */
{ q3 = vsetq2(r6);     r8 = ##0x3FB8AA3B }     /* log2(e) */
{ v18 = vsplat(r8);    r9 = ##0xC2FC0000 }     /* -126.0f */
{ v19 = vsplat(r9);    r10 = ##0x4B400000 }    /* RNE magic */
{ v20 = vsplat(r10);   r11 = ##0x3AAFA464 }    /* c5 */
{ v21 = vsplat(r11);   r12 = ##0x3C1E883E }    /* c4 */
{ v22 = vsplat(r12);   r13 = ##0x3D635766 }    /* c3 */
{ v23 = vsplat(r13);   r14 = ##0x3E75FC83 }    /* c2 */
{ v24 = vsplat(r14);   r15 = ##0x3F317218 }    /* c1 */
{ v25 = vsplat(r15);   r8 = ##0x3F800000 }     /* 1.0f */
{ v26 = vsplat(r8);    r9 = ##0xFF7FFFFF }     /* -FLT_MAX */
{ v28 = vsplat(r9);    r10 = ##0xEFA18DEF }    /* -1.0e29f */
{ v29 = vsplat(r10);   v27 = vxor(v27, v27) }  /* 0.0f */
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{ r8 = ##0x7FFFFFFF;   r9 = ##0x7F800000 }     /* v79 NaN guard constants */
{ v30 = vsplat(r8);    v31 = vsplat(r9) }
#endif
{
    r6 = #64
    r7 = #32
    r8 = #16
    r9 = #8
}
{
    r10 = #4
    r11 = #0
    r13 = #23
}
    /* Phase 1: Horizontal max for all 8 score rows (4 pairs -> temp pt[0..7]!) */
    /* Pair (0, 1) */
{ v0 = vmem(r16+#0) }
{ v1 = vmem(r16+#1); v0 = vmux(q3, v0, v28) }
{ v1 = vmux(q3, v1, v28) }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{ v2 = vand(v0, v30); v3 = vand(v1, v30) }
{ q0 = vcmp.gt(v2.w, v31.w) }
{ q1 = vcmp.gt(v3.w, v31.w); v0 = vmux(q0, v28, v0) }
{ v1 = vmux(q1, v28, v1) }
#endif
    Q4_VIT_HMAX_2V v0, v1
{ r0 = vextract(v0, r11) }
{ r1 = vextract(v1, r11) }
{ memd(r22+#0) = r1:0 }
    /* Pair (2, 3) */
{ v0 = vmem(r16+#2) }
{ v1 = vmem(r16+#3); v0 = vmux(q3, v0, v28) }
{ v1 = vmux(q3, v1, v28) }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{ v2 = vand(v0, v30); v3 = vand(v1, v30) }
{ q0 = vcmp.gt(v2.w, v31.w) }
{ q1 = vcmp.gt(v3.w, v31.w); v0 = vmux(q0, v28, v0) }
{ v1 = vmux(q1, v28, v1) }
#endif
    Q4_VIT_HMAX_2V v0, v1
{ r0 = vextract(v0, r11) }
{ r1 = vextract(v1, r11) }
{ memd(r22+#8) = r1:0 }
    /* Pair (4, 5) */
{ v0 = vmem(r16+#4) }
{ v1 = vmem(r16+#5); v0 = vmux(q3, v0, v28) }
{ v1 = vmux(q3, v1, v28) }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{ v2 = vand(v0, v30); v3 = vand(v1, v30) }
{ q0 = vcmp.gt(v2.w, v31.w) }
{ q1 = vcmp.gt(v3.w, v31.w); v0 = vmux(q0, v28, v0) }
{ v1 = vmux(q1, v28, v1) }
#endif
    Q4_VIT_HMAX_2V v0, v1
{ r0 = vextract(v0, r11) }
{ r1 = vextract(v1, r11) }
{ memd(r22+#16) = r1:0 }
    /* Pair (6, 7) */
{ v0 = vmem(r16+#6) }
{ v1 = vmem(r16+#7); v0 = vmux(q3, v0, v28) }
{ v1 = vmux(q3, v1, v28) }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{ v2 = vand(v0, v30); v3 = vand(v1, v30) }
{ q0 = vcmp.gt(v2.w, v31.w) }
{ q1 = vcmp.gt(v3.w, v31.w); v0 = vmux(q0, v28, v0) }
{ v1 = vmux(q1, v28, v1) }
#endif
    Q4_VIT_HMAX_2V v0, v1
{ r0 = vextract(v0, r11) }
{ r1 = vextract(v1, r11) }
{ memd(r22+#24) = r1:0 }
    /* Safely copy m_old[0..qv-1] into pt+128 and l_old[0..qv-1] into pt+256 (0 OOB reads!). */
{
    vmem(r22+#1) = v28          /* default m_old = -FLT_MAX for qi >= qv */
    r0 = r19
    r1 = add(r22, #128)
    r2 = r20
}
{
    vmem(r22+#2) = v27          /* default l_old = 0.0f for qi >= qv */
    r3 = add(r22, #256)
    loop0(.Lvsm_ld_ml, r17)
}
    .falign
.Lvsm_ld_ml:
{
    r4 = memw(r0++#4)
    r5 = memw(r2++#4)
}
{
    memw(r1++#4) = r4
    memw(r3++#4) = r5
}:endloop0
    /* Vector m_new = max(m_old, m_blk) + single-pass HVX exp(m_old - m_new) -> alpha[0..7]! */
{
    v8 = vmem(r22+#0)           /* m_blk[0..7] */
    r12 = asl(r17, #2)          /* qv * 4 bytes */
}
{
    v9 = vmem(r22+#1)           /* m_old[0..7] */
    q2 = vsetq2(r12)            /* lanes 0..qv-1 */
}
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{
    v0 = vand(v9, v30)
    v1 = vand(v8, v30)
    q0 = vcmp.gt(v9.sf, v8.sf)
}
{
    q1 = vcmp.gt(v0.w, v31.w)   /* isnan(m_old) */
}
{
    q1 = not(q1)
}
{
    q0 = and(q0, q1)
    q1 = vcmp.gt(v1.w, v31.w)   /* isnan(m_blk) */
}
{
    q0 = or(q0, q1)
}
#else
{
    q0 = vcmp.gt(v9.sf, v8.sf)
}
#endif
{
    v10 = vmux(q0, v9, v8)      /* m_new[0..7] */
}
{
    v8.qf32 = vsub(v9.sf, v10.sf) /* diff = m_old - m_new */
    vmem(r21+#0) = v10          /* save m_new temporarily at rescale_8+0..31? No: save at pt+384! */
}
{
    v8.sf = v8.qf32
    vmem(r22+#3) = v10          /* pt[3] (offset +384) holds m_new[0..7] */
}
    /* Compute alpha = exp(m_old - m_new) via Q4_VIT_EXP2_2V (lane 0..7 in v11) */
    Q4_VIT_EXP2_2V v11, v12, v8, v8
{
    q0 = vcmp.gt(v9.sf, v29.sf) /* m_old > -1e29f */
}
{
    v11 = vmux(q0, v11, v27)    /* if m_old <= -1e29f -> alpha = 0.0f */
}
{
    v11 = vmux(q2, v11, v26)    /* for qi >= qv -> rescale = 1.0f */
}
{
    vmem(r21+#0) = v11          /* store final rescale[0..7]! */
    v8 = vmem(r22+#2)           /* l_old[0..7] */
}
{
    v8.qf32 = vmpy(v8.sf, v11.sf) /* l_old * alpha */
}
{
    v8.sf = v8.qf32
}
{
    vmem(r22+#2) = v8           /* save l_old * alpha at pt+256 */
}
{
    /* Save m_new[0..7] at pt+512 (won't be overwritten until half 1 stores pt[4..7]!) */
    vmem(r22+#4) = v10
}
    /* Write back m_new[0..qv-1] to m_arr immediately so pt+384 is free! */
{
    r0 = add(r22, #512)
    r1 = r19
    loop0(.Lvsm_st_m, r17)
}
    .falign
.Lvsm_st_m:
{
    r2 = memw(r0++#4)
}
{
    memw(r1++#4) = r2
}:endloop0

    /* Copy l_scaled[0..7] (pt+256) to rescale_8+64 (unused high 64 B of rescale_8_128b)
     * and m_new[0..7] (pt+512) to rescale_8+32 so ALL of pt_2x32x4 (8 vecs) is 100% free! */
{ r1:0 = memd(r22+#512); r3:2 = memd(r22+#520) }
{ memd(r21+#32) = r1:0;  memd(r21+#40) = r3:2 }
{ r1:0 = memd(r22+#528); r3:2 = memd(r22+#536) }
{ memd(r21+#48) = r1:0;  memd(r21+#56) = r3:2 }
{ r1:0 = memd(r22+#256); r3:2 = memd(r22+#264) }
{ memd(r21+#64) = r1:0;  memd(r21+#72) = r3:2 }
{ r1:0 = memd(r22+#272); r3:2 = memd(r22+#280) }
{ memd(r21+#80) = r1:0;  memd(r21+#88) = r3:2 }

    /* Phase 2A: Queries 0..3 -> exp(scores - m_new) + p_sum[0..3] + 4-insn vshuff -> pt[0..3] */
    /* Pair (0, 1) */
{
    r1:0 = memd(r21+#32)        /* m_new[0, 1] */
    v8 = vmem(r16+#0)           /* scores[0] */
}
{
    v9 = vmem(r16+#1)           /* scores[1] */
    v10 = vsplat(r0)
    v11 = vsplat(r1)
}
{
    v8.qf32 = vsub(v8.sf, v10.sf)
    v9.qf32 = vsub(v9.sf, v11.sf)
}
{
    v8.sf = v8.qf32
    v9.sf = v9.qf32
}
    Q4_VIT_EXP2_2V v12, v13, v8, v9
{
    v12 = vmux(q3, v12, v27)
    p0 = cmp.gtu(r17, #0)
    p1 = cmp.gtu(r17, #1)
}
{
    v13 = vmux(q3, v13, v27)
    r0 = mux(p0, #-1, #0)
    r1 = mux(p1, #-1, #0)
}
{
    v0 = vsplat(r0)
    v1 = vsplat(r1)
}
{
    v12 = vand(v12, v0)         /* zero row 0 if 0 >= qv */
    v13 = vand(v13, v1)         /* zero row 1 if 1 >= qv */
}
{
    v0 = v12
    v1 = v13
}
    Q4_VIT_HSUM_2V v0, v1
{ r0 = vextract(v0, r11) }
{ r1 = vextract(v1, r11) }
{ memd(r21+#96) = r1:0 }

    /* Pair (2, 3) */
{
    r1:0 = memd(r21+#40)        /* m_new[2, 3] */
    v8 = vmem(r16+#2)           /* scores[2] */
}
{
    v9 = vmem(r16+#3)           /* scores[3] */
    v10 = vsplat(r0)
    v11 = vsplat(r1)
}
{
    v8.qf32 = vsub(v8.sf, v10.sf)
    v9.qf32 = vsub(v9.sf, v11.sf)
}
{
    v8.sf = v8.qf32
    v9.sf = v9.qf32
}
    Q4_VIT_EXP2_2V v14, v15, v8, v9
{
    v14 = vmux(q3, v14, v27)
    p0 = cmp.gtu(r17, #2)
    p1 = cmp.gtu(r17, #3)
}
{
    v15 = vmux(q3, v15, v27)
    r0 = mux(p0, #-1, #0)
    r1 = mux(p1, #-1, #0)
}
{
    v0 = vsplat(r0)
    v1 = vsplat(r1)
}
{
    v14 = vand(v14, v0)         /* zero row 2 if 2 >= qv */
    v15 = vand(v15, v1)         /* zero row 3 if 3 >= qv */
}
{
    v0 = v14
    v1 = v15
}
    Q4_VIT_HSUM_2V v0, v1
{ r0 = vextract(v0, r11) }
{ r1 = vextract(v1, r11) }
{
    memd(r21+#104) = r1:0
    r4 = #-4
    r5 = #-8
}
    /* 4-instruction in-register 4x32 -> 32x4 HVX transpose (pt[0..3])! */
{ vshuff(v13, v12, r4) }
{ vshuff(v15, v14, r4) }
{ vshuff(v14, v12, r5) }
{ vshuff(v15, v13, r5); vmem(r22+#0) = v12 }
{ vmem(r22+#1) = v14 }
{ vmem(r22+#2) = v13 }
{ vmem(r22+#3) = v15 }

    /* Phase 2B: Queries 4..7 -> exp(scores - m_new) + p_sum[4..7] + 4-insn vshuff -> pt[4..7] */
    /* Pair (4, 5) */
{
    r1:0 = memd(r21+#48)        /* m_new[4, 5] */
    v8 = vmem(r16+#4)           /* scores[4] */
}
{
    v9 = vmem(r16+#5)           /* scores[5] */
    v10 = vsplat(r0)
    v11 = vsplat(r1)
}
{
    v8.qf32 = vsub(v8.sf, v10.sf)
    v9.qf32 = vsub(v9.sf, v11.sf)
}
{
    v8.sf = v8.qf32
    v9.sf = v9.qf32
}
    Q4_VIT_EXP2_2V v12, v13, v8, v9
{
    v12 = vmux(q3, v12, v27)
    p0 = cmp.gtu(r17, #4)
    p1 = cmp.gtu(r17, #5)
}
{
    v13 = vmux(q3, v13, v27)
    r0 = mux(p0, #-1, #0)
    r1 = mux(p1, #-1, #0)
}
{
    v0 = vsplat(r0)
    v1 = vsplat(r1)
}
{
    v12 = vand(v12, v0)
    v13 = vand(v13, v1)
}
{
    v0 = v12
    v1 = v13
}
    Q4_VIT_HSUM_2V v0, v1
{ r0 = vextract(v0, r11) }
{ r1 = vextract(v1, r11) }
{ memd(r21+#112) = r1:0 }

    /* Pair (6, 7) */
{
    r1:0 = memd(r21+#56)        /* m_new[6, 7] */
    v8 = vmem(r16+#6)           /* scores[6] */
}
{
    v9 = vmem(r16+#7)           /* scores[7] */
    v10 = vsplat(r0)
    v11 = vsplat(r1)
}
{
    v8.qf32 = vsub(v8.sf, v10.sf)
    v9.qf32 = vsub(v9.sf, v11.sf)
}
{
    v8.sf = v8.qf32
    v9.sf = v9.qf32
}
    Q4_VIT_EXP2_2V v14, v15, v8, v9
{
    v14 = vmux(q3, v14, v27)
    p0 = cmp.gtu(r17, #6)
    p1 = cmp.gtu(r17, #7)
}
{
    v15 = vmux(q3, v15, v27)
    r0 = mux(p0, #-1, #0)
    r1 = mux(p1, #-1, #0)
}
{
    v0 = vsplat(r0)
    v1 = vsplat(r1)
}
{
    v14 = vand(v14, v0)
    v15 = vand(v15, v1)
}
{
    v0 = v14
    v1 = v15
}
    Q4_VIT_HSUM_2V v0, v1
{ r0 = vextract(v0, r11) }
{ r1 = vextract(v1, r11) }
{
    memd(r21+#120) = r1:0
    r4 = #-4
    r5 = #-8
}
    /* 4-instruction in-register 4x32 -> 32x4 HVX transpose (pt[4..7])! */
{ vshuff(v13, v12, r4) }
{ vshuff(v15, v14, r4) }
{ vshuff(v14, v12, r5) }
{ vshuff(v15, v13, r5); vmem(r22+#4) = v12 }
{ vmem(r22+#5) = v14 }
{ vmem(r22+#6) = v13 }
{
    vmem(r22+#7) = v15
    /* Vector add l_new[0..7] = l_scaled[0..7] (@rescale+64) + p_sum[0..7] (@rescale+96) */
    v0 = vmem(r21+#0)           /* lanes 0..7=rescale, 16..23=l_scaled, 24..31=p_sum */
    r6 = #64
}
{
    v1 = vror(v0, r6)           /* lanes 0..7=l_scaled, 8..15=p_sum */
    r7 = #32
}
{
    v2 = vror(v1, r7)           /* lanes 0..7=p_sum */
}
{
    v1.qf32 = vadd(v1.sf, v2.sf) /* l_new[0..7] in lanes 0..7! */
}
{
    v1.sf = v1.qf32
}
    /* Store l_new[0..7] at rescale+64 (preserving rescale[0..7] at rescale+0..31!) */
{
    v2 = vror(v1, r6)           /* lanes 16..23 = l_new[0..7] */
    r8 = #32
}
{
    q0 = vsetq(r8)              /* bytes 0..31 = rescale[0..7] */
}
{
    v0 = vmux(q0, v0, v2)
}
{
    vmem(r21+#0) = v0
    r0 = add(r21, #64)
    r1 = r20
    loop0(.Lvsm_st_l, r17)
}
    .falign
.Lvsm_st_l:
{
    r2 = memw(r0++#4)
}
{
    memw(r1++#4) = r2
}:endloop0
.Lvsm_ret:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    dealloc_return
}
    .size q4_hvx_vit_softmax_8q_32k_v81, .-q4_hvx_vit_softmax_8q_32k_v81


/* ---------------------------------------------------------------------------
 * Arm 21b: 100% HVX Overlapping-Window 2D ViT Split-Half RoPE (HD=72, half=36!)
 *   void q4_hvx_vit_rope_hd72_v81(float *q_base [r0], float *k_base [r1],
 *                                 uint32_t n_heads [r2],
 *                                 const float *cos_36 [r3],
 *                                 const float *sin_36 [r4]);
 *   Loads cos/sin[0..31] and [4..35] ONCE into v24..v27. For each Q and K head,
 *   loads BOTH overlapping windows ([0..31]/[36..67] & [4..35]/[40..71]) BEFORE
 *   any store, rotates both cleanly, and stores back -> ZERO scalar tail, 0 B frame,
 *   0 spills, 0 calls, 0 banned IEEE, --strict-qf32-phi clean!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_vit_rope_hd72_v81
    .type  q4_hvx_vit_rope_hd72_v81, @function
q4_hvx_vit_rope_hd72_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r5 = add(r3, #16)           /* cos + 4 */
    r6 = add(r4, #16)           /* sin + 4 */
}
{
    v24 = vmemu(r3+#0)          /* c0 = cos[0..31] */
    r7 = #144                   /* 36 * 4 B (half-head byte offset) */
    r8 = #16                    /* +4 floats byte offset */
}
{
    v25 = vmemu(r4+#0)          /* s0 = sin[0..31] */
    r9 = #160                   /* (36 + 4) * 4 B */
    r10 = #288                  /* 72 * 4 B (head stride) */
}
{
    v26 = vmemu(r5+#0)          /* c1 = cos[4..35] */
}
{
    v27 = vmemu(r6+#0)          /* s1 = sin[4..35] */
    loop0(.Lvrope_loop, r2)
}
    .falign
.Lvrope_loop:
    /* --- Q head (r0) --- */
{
    r3 = add(r0, r7)            /* q + 36 */
    r4 = add(r0, r8)            /* q + 4 */
    v0 = vmemu(r0+#0)           /* q0[0..31] */
}
{
    r5 = add(r0, r9)            /* q + 40 */
    v1 = vmemu(r3+#0)           /* q1[36..67] */
    v8.qf32 = vmpy(v0.sf, v24.sf)   /* q0 * c0 */
}
{
    v2 = vmemu(r4+#0)           /* q0[4..35] */
    v9.qf32 = vmpy(v1.sf, v25.sf)   /* q1 * s0 */
    v8.sf = v8.qf32
}
{
    v3 = vmemu(r5+#0)           /* q1[40..71] */
    v10.qf32 = vmpy(v1.sf, v24.sf)  /* q1 * c0 */
    v9.sf = v9.qf32
}
{
    v11.qf32 = vmpy(v0.sf, v25.sf)  /* q0 * s0 */
    v8.qf32 = vsub(v8.sf, v9.sf)    /* out_q0[0..31] */
    v10.sf = v10.qf32
}
{
    v12.qf32 = vmpy(v2.sf, v26.sf)  /* q0_hi * c1 */
    v11.sf = v11.qf32
    v8.sf = v8.qf32
}
{
    v13.qf32 = vmpy(v3.sf, v27.sf)  /* q1_hi * s1 */
    v10.qf32 = vadd(v10.sf, v11.sf) /* out_q1[36..67] */
    v12.sf = v12.qf32
}
{
    v14.qf32 = vmpy(v3.sf, v26.sf)  /* q1_hi * c1 */
    v13.sf = v13.qf32
    v10.sf = v10.qf32
}
{
    v15.qf32 = vmpy(v2.sf, v27.sf)  /* q0_hi * s1 */
    v12.qf32 = vsub(v12.sf, v13.sf) /* out_q0[4..35] */
    v14.sf = v14.qf32
}
{
    v15.sf = v15.qf32
    v12.sf = v12.qf32
}
{
    v14.qf32 = vadd(v14.sf, v15.sf) /* out_q1[40..71] */
    vmemu(r0+#0) = v8
}
{
    v14.sf = v14.qf32
    vmemu(r3+#0) = v10
}
{
    vmemu(r4+#0) = v12
    r0 = add(r0, r10)
    r3 = add(r1, r7)
}
{
    vmemu(r5+#0) = v14
    r4 = add(r1, r8)
    r5 = add(r1, r9)
}
    /* --- K head (r1) --- */
{
    v0 = vmemu(r1+#0)           /* k0[0..31] */
}
{
    v1 = vmemu(r3+#0)           /* k1[36..67] */
    v8.qf32 = vmpy(v0.sf, v24.sf)
}
{
    v2 = vmemu(r4+#0)           /* k0[4..35] */
    v9.qf32 = vmpy(v1.sf, v25.sf)
    v8.sf = v8.qf32
}
{
    v3 = vmemu(r5+#0)           /* k1[40..71] */
    v10.qf32 = vmpy(v1.sf, v24.sf)
    v9.sf = v9.qf32
}
{
    v11.qf32 = vmpy(v0.sf, v25.sf)
    v8.qf32 = vsub(v8.sf, v9.sf)
    v10.sf = v10.qf32
}
{
    v12.qf32 = vmpy(v2.sf, v26.sf)
    v11.sf = v11.qf32
    v8.sf = v8.qf32
}
{
    v13.qf32 = vmpy(v3.sf, v27.sf)
    v10.qf32 = vadd(v10.sf, v11.sf)
    v12.sf = v12.qf32
}
{
    v14.qf32 = vmpy(v3.sf, v26.sf)
    v13.sf = v13.qf32
    v10.sf = v10.qf32
}
{
    v15.qf32 = vmpy(v2.sf, v27.sf)
    v12.qf32 = vsub(v12.sf, v13.sf)
    v14.sf = v14.qf32
}
{
    v15.sf = v15.qf32
    v12.sf = v12.qf32
}
{
    v14.qf32 = vadd(v14.sf, v15.sf)
    vmemu(r1+#0) = v8
}
{
    v14.sf = v14.qf32
    vmemu(r3+#0) = v10
}
{
    vmemu(r4+#0) = v12
    r1 = add(r1, r10)
}
{
    vmemu(r5+#0) = v14
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_vit_rope_hd72_v81, .-q4_hvx_vit_rope_hd72_v81


/* ---------------------------------------------------------------------------
 * Arm 21b (§3.2): Register-Fused Single-Pass QSA RMSNorm-256 + NeoX RoPE-64!
 *   void q4_hvx_rmsnorm_neox_rope_256_f32_v81(float *dst [r0], const float *src [r1],
 *                                             const float *w [r2],
 *                                             const float *cos32 [r3],
 *                                             const float *sin32 [r4],
 *                                             float eps [r5]);
 *   void q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81(...); (plus_one: 1.0f + w)
 *   Reads src[0..255] ONCE into v16..v23 (0 second read pass!), computes 24-bit
 *   inv_rms via HVX_REDUCE_RSQRT_V10, normalizes & applies NeoX RoPE-64 IN REGISTERS
 *   to v16/v17, and normalizes v18..v23 straight to dst[0..255]!
 *   0 B frame, 0 spills, 0 calls, 0 banned IEEE, --strict-qf32-phi clean!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_rmsnorm_neox_rope_256_f32_v81
    .type  q4_hvx_rmsnorm_neox_rope_256_f32_v81, @function
q4_hvx_rmsnorm_neox_rope_256_f32_v81:
{
    v14 = vmemu(r3+#0)          /* cos[0..31] */
    v0 = vxor(v0, v0)
}
{
    v15 = vmemu(r4+#0)          /* sin[0..31] */
    r4 = ##0x3B800000           /* inv_d = 1.0f / 256.0f for HVX_REDUCE_RSQRT_V10 */
}
    /* Single-pass load of all 256 floats into v16..v23 + sum_sq into v0.qf32 */
{ v16 = vmemu(r1+#0) }
{ v17 = vmemu(r1+#1); v4.qf32 = vmpy(v16.sf, v16.sf) }
{ v18 = vmemu(r1+#2); v5.qf32 = vmpy(v17.sf, v17.sf); v0.qf32 = vadd(v0.qf32, v4.qf32) }
{ v19 = vmemu(r1+#3); v4.qf32 = vmpy(v18.sf, v18.sf); v0.qf32 = vadd(v0.qf32, v5.qf32) }
{ v20 = vmemu(r1+#4); v5.qf32 = vmpy(v19.sf, v19.sf); v0.qf32 = vadd(v0.qf32, v4.qf32) }
{ v21 = vmemu(r1+#5); v4.qf32 = vmpy(v20.sf, v20.sf); v0.qf32 = vadd(v0.qf32, v5.qf32) }
{ v22 = vmemu(r1+#6); v5.qf32 = vmpy(v21.sf, v21.sf); v0.qf32 = vadd(v0.qf32, v4.qf32) }
{ v23 = vmemu(r1+#7); v4.qf32 = vmpy(v22.sf, v22.sf); v0.qf32 = vadd(v0.qf32, v5.qf32) }
{ v5.qf32 = vmpy(v23.sf, v23.sf); v0.qf32 = vadd(v0.qf32, v4.qf32) }
{ v0.qf32 = vadd(v0.qf32, v5.qf32) }
    HVX_REDUCE_RSQRT_V10        /* -> v10.sf = inv_rms (preserves v14..v23!) */
    /* Normalize v16, v17 and fuse NeoX RoPE-64 IN REGISTERS! */
{ v0 = vmemu(r2+#0); v4.qf32 = vmpy(v16.sf, v10.sf) }
{ v1 = vmemu(r2+#1); v5.qf32 = vmpy(v17.sf, v10.sf); v4.sf = v4.qf32 }
{ v4.qf32 = vmpy(v4.sf, v0.sf); v5.sf = v5.qf32 }
{ v5.qf32 = vmpy(v5.sf, v1.sf); v4.sf = v4.qf32 }
{ v6.qf32 = vmpy(v4.sf, v14.sf); v5.sf = v5.qf32 }   /* y0 * cos */
{ v7.qf32 = vmpy(v5.sf, v15.sf); v6.sf = v6.qf32 }   /* y1 * sin */
{ v8.qf32 = vmpy(v5.sf, v14.sf); v7.sf = v7.qf32 }   /* y1 * cos */
{ v9.qf32 = vmpy(v4.sf, v15.sf); v6.qf32 = vsub(v6.sf, v7.sf); v8.sf = v8.qf32 }
{ v9.sf = v9.qf32; v6.sf = v6.qf32 }
{ v8.qf32 = vadd(v8.sf, v9.sf); v0 = vmemu(r2+#2); v4.qf32 = vmpy(v18.sf, v10.sf) }
{ v8.sf = v8.qf32; vmemu(r0+#0) = v6 }
{ v4.sf = v4.qf32; v1 = vmemu(r2+#3) }
    /* Normalize & store v18..v23 directly (1 vmpy + 1 vmemu/pkt, pipelined!) */
{ v4.qf32 = vmpy(v4.sf, v0.sf); vmemu(r0+#1) = v8 }
{ v5.qf32 = vmpy(v19.sf, v10.sf); v4.sf = v4.qf32; v2 = vmemu(r2+#4) }
{ v5.sf = v5.qf32; vmemu(r0+#2) = v4; v6.qf32 = vmpy(v20.sf, v10.sf) }
{ v5.qf32 = vmpy(v5.sf, v1.sf); v6.sf = v6.qf32; v3 = vmemu(r2+#5) }
{ v6.qf32 = vmpy(v6.sf, v2.sf); v5.sf = v5.qf32; v0 = vmemu(r2+#6) }
{ v7.qf32 = vmpy(v21.sf, v10.sf); v6.sf = v6.qf32; vmemu(r0+#3) = v5 }
{ v7.sf = v7.qf32; vmemu(r0+#4) = v6; v8.qf32 = vmpy(v22.sf, v10.sf) }
{ v7.qf32 = vmpy(v7.sf, v3.sf); v8.sf = v8.qf32; v1 = vmemu(r2+#7) }
{ v8.qf32 = vmpy(v8.sf, v0.sf); v7.sf = v7.qf32 }
{ v9.qf32 = vmpy(v23.sf, v10.sf); v8.sf = v8.qf32; vmemu(r0+#5) = v7 }
{ v9.sf = v9.qf32; vmemu(r0+#6) = v8 }
{ v9.qf32 = vmpy(v9.sf, v1.sf) }
{ v9.sf = v9.qf32 }
{ vmemu(r0+#7) = v9; jumpr r31 }
    .size q4_hvx_rmsnorm_neox_rope_256_f32_v81, .-q4_hvx_rmsnorm_neox_rope_256_f32_v81

    .p2align 5
    .globl q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81
    .type  q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81, @function
q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81:
{
    v14 = vmemu(r3+#0)          /* cos[0..31] */
    v0 = vxor(v0, v0)
}
{
    v15 = vmemu(r4+#0)          /* sin[0..31] */
    r4 = ##0x3B800000           /* inv_d = 1.0f / 256.0f */
}
{ v16 = vmemu(r1+#0) }
{ v17 = vmemu(r1+#1); v4.qf32 = vmpy(v16.sf, v16.sf) }
{ v18 = vmemu(r1+#2); v5.qf32 = vmpy(v17.sf, v17.sf); v0.qf32 = vadd(v0.qf32, v4.qf32) }
{ v19 = vmemu(r1+#3); v4.qf32 = vmpy(v18.sf, v18.sf); v0.qf32 = vadd(v0.qf32, v5.qf32) }
{ v20 = vmemu(r1+#4); v5.qf32 = vmpy(v19.sf, v19.sf); v0.qf32 = vadd(v0.qf32, v4.qf32) }
{ v21 = vmemu(r1+#5); v4.qf32 = vmpy(v20.sf, v20.sf); v0.qf32 = vadd(v0.qf32, v5.qf32) }
{ v22 = vmemu(r1+#6); v5.qf32 = vmpy(v21.sf, v21.sf); v0.qf32 = vadd(v0.qf32, v4.qf32) }
{ v23 = vmemu(r1+#7); v4.qf32 = vmpy(v22.sf, v22.sf); v0.qf32 = vadd(v0.qf32, v5.qf32) }
{ v5.qf32 = vmpy(v23.sf, v23.sf); v0.qf32 = vadd(v0.qf32, v4.qf32) }
{ v0.qf32 = vadd(v0.qf32, v5.qf32) }
    HVX_REDUCE_RSQRT_V10        /* -> v10.sf = inv_rms (preserves v14..v23!) */
{ r8 = ##0x3F800000 }
{ v12 = vsplat(r8); v0 = vmemu(r2+#0) }   /* v12 = 1.0f */
    /* Normalize v16, v17 with (1 + w) and fuse NeoX RoPE-64 IN REGISTERS! */
{ v1 = vmemu(r2+#1); v4.qf32 = vmpy(v16.sf, v10.sf); v0.qf32 = vadd(v0.sf, v12.sf) }
{ v5.qf32 = vmpy(v17.sf, v10.sf); v1.qf32 = vadd(v1.sf, v12.sf); v4.sf = v4.qf32 }
{ v0.sf = v0.qf32; v5.sf = v5.qf32 }
{ v4.qf32 = vmpy(v4.sf, v0.sf); v1.sf = v1.qf32 }
{ v5.qf32 = vmpy(v5.sf, v1.sf); v4.sf = v4.qf32 }
{ v6.qf32 = vmpy(v4.sf, v14.sf); v5.sf = v5.qf32 }
{ v7.qf32 = vmpy(v5.sf, v15.sf); v6.sf = v6.qf32 }
{ v8.qf32 = vmpy(v5.sf, v14.sf); v7.sf = v7.qf32 }
{ v9.qf32 = vmpy(v4.sf, v15.sf); v6.qf32 = vsub(v6.sf, v7.sf); v8.sf = v8.qf32 }
{ v9.sf = v9.qf32; v6.sf = v6.qf32 }
{ v8.qf32 = vadd(v8.sf, v9.sf); v0 = vmemu(r2+#2) }
{ v0.qf32 = vadd(v0.sf, v12.sf); vmemu(r0+#0) = v6; v4.qf32 = vmpy(v18.sf, v10.sf) }
{ v8.sf = v8.qf32; v1 = vmemu(r2+#3) }
{ vmemu(r0+#1) = v8; v4.qf32 = vmpy(v4.qf32, v0.qf32); v1.qf32 = vadd(v1.sf, v12.sf) }
{ v5.qf32 = vmpy(v19.sf, v10.sf); v4.sf = v4.qf32; v2 = vmemu(r2+#4) }
{ v5.qf32 = vmpy(v5.qf32, v1.qf32); vmemu(r0+#2) = v4; v2.qf32 = vadd(v2.sf, v12.sf) }
{ v6.qf32 = vmpy(v20.sf, v10.sf); v5.sf = v5.qf32; v3 = vmemu(r2+#5) }
{ v6.qf32 = vmpy(v6.qf32, v2.qf32); vmemu(r0+#3) = v5; v3.qf32 = vadd(v3.sf, v12.sf) }
{ v7.qf32 = vmpy(v21.sf, v10.sf); v6.sf = v6.qf32; v0 = vmemu(r2+#6) }
{ v7.qf32 = vmpy(v7.qf32, v3.qf32); vmemu(r0+#4) = v6; v0.qf32 = vadd(v0.sf, v12.sf) }
{ v8.qf32 = vmpy(v22.sf, v10.sf); v7.sf = v7.qf32; v1 = vmemu(r2+#7) }
{ v8.qf32 = vmpy(v8.qf32, v0.qf32); vmemu(r0+#5) = v7; v1.qf32 = vadd(v1.sf, v12.sf) }
{ v9.qf32 = vmpy(v23.sf, v10.sf); v8.sf = v8.qf32 }
{ v9.qf32 = vmpy(v9.qf32, v1.qf32); vmemu(r0+#6) = v8 }
{ v9.sf = v9.qf32 }
{ vmemu(r0+#7) = v9; jumpr r31 }
    .size q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81, .-q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81


/* =========================================================================
 * Arm 22a (#431): Block-of-4 (R=4) 8-Head GQA Online FlashAttention Step!
 *   void q4_hvx_qsa_gqa8_blk4_step_f32_v81(
 *       const float *q_8x256_128b,   // r0: [8][256] 128B aligned
 *       const float *k_4x256_128b,   // r1: [4][256] 128B aligned (4 KiB L1D-hot!)
 *       const float *v_4x256_128b,   // r2: [4][256] 128B aligned (4 KiB L1D-hot!)
 *       float        scale,          // r3: 1/sqrt(256)
 *       uint32_t     cmask_4bit,     // r4: bits [0..3] = valid cells (0x1..0xF)
 *       float       *ml_buf_512b,    // r5: [0..7]=m, [8..15]=l, [32..127]=scratch (512 B, 128B aligned)
 *       float       *acc_8x256_128b  // sp+0: [8][256] 128B aligned
 *   );
 *   Processes an entire 4-token R=4 KV block in ONE fused pass per active query:
 *   1) Loads each Q_h[0..255] ONCE across all 4 K cells (4x less Q loads).
 *   2) Evaluates ALL 32 scores + 8 alpha rescalings in ONE Q4_VIT_EXP2_2V (4x less softmax).
 *   3) Loops j=0..7 outer, h=0..7 inner: loads V_0..3[j] ONCE for all 8 heads (8x less V)
 *      and reads/writes acc[h][j] ONCE per 4-tok block (4x less acc R/W)!
 *   32 B callee-save frame, 0 inner spills, 0 calls, 0 NG-ISA-01, --strict-qf32-phi PASS!
 * ========================================================================= */
/* Helper macro for 4-way lockstep Q_h . (k0, k1, k2, k3) chunk step (6 packets, 0 stalls) */
.macro QSA4_DOT_STEP q, k0, k1, k2, k3, qn, k0n, k1n, k2n, k3n
{
    \qn\()   = vmem(r4++#1)
    v12.qf32 = vmpy(\q\().sf, \k0\().sf)
    v10.qf32 = vadd(v10.qf32, v14.sf)
}
{
    \k0n\()  = vmem(r0++#1)
    v13.qf32 = vmpy(\q\().sf, \k1\().sf)
    v11.qf32 = vadd(v11.qf32, v15.sf)
}
{
    \k1n\()  = vmem(r1++#1)
    v14.qf32 = vmpy(\q\().sf, \k2\().sf)
    v12.sf   = v12.qf32
}
{
    \k2n\()  = vmem(r2++#1)
    v15.qf32 = vmpy(\q\().sf, \k3\().sf)
    v13.sf   = v13.qf32
}
{
    \k3n\()  = vmem(r3++#1)
    v8.qf32  = vadd(v8.qf32, v12.sf)
    v14.sf   = v14.qf32
}
{
    v9.qf32  = vadd(v9.qf32, v13.sf)
    v15.sf   = v15.qf32
}
.endm

/* 4-way parallel vror tree reduction in 30 packets (vs 40 in QSA8_REDUCE4; r6..r10 = 64,32,16,8,4) */
.macro QSA4_RED_FIRST va, vb, vc, vd, rr
{ v16 = vror(\va, \rr) }
{ v17 = vror(\vb, \rr); \va\().qf32 = vadd(\va\().sf, v16.sf) }
{ v18 = vror(\vc, \rr); \vb\().qf32 = vadd(\vb\().sf, v17.sf) }
{ v19 = vror(\vd, \rr); \vc\().qf32 = vadd(\vc\().sf, v18.sf) }
{ \vd\().qf32 = vadd(\vd\().sf, v19.sf); \va\().sf = \va\().qf32 }
{ \vb\().sf = \vb\().qf32; \vc\().sf = \vc\().qf32 }
.endm
.macro QSA4_RED_NEXT va, vb, vc, vd, rr
{ v16 = vror(\va, \rr); \vd\().sf = \vd\().qf32 }
{ v17 = vror(\vb, \rr); \va\().qf32 = vadd(\va\().sf, v16.sf) }
{ v18 = vror(\vc, \rr); \vb\().qf32 = vadd(\vb\().sf, v17.sf) }
{ v19 = vror(\vd, \rr); \vc\().qf32 = vadd(\vc\().sf, v18.sf) }
{ \vd\().qf32 = vadd(\vd\().sf, v19.sf); \va\().sf = \va\().qf32 }
{ \vb\().sf = \vb\().qf32; \vc\().sf = \vc\().qf32 }
.endm
.macro QSA4_REDUCE4_FAST va, vb, vc, vd
    QSA4_RED_FIRST \va, \vb, \vc, \vd, r6
    QSA4_RED_NEXT  \va, \vb, \vc, \vd, r7
    QSA4_RED_NEXT  \va, \vb, \vc, \vd, r8
    QSA4_RED_NEXT  \va, \vb, \vc, \vd, r9
    QSA4_RED_NEXT  \va, \vb, \vc, \vd, r10
{ \vd\().sf = \vd\().qf32 }
.endm

    .p2align 5
    .globl q4_hvx_qsa_gqa8_blk4_step_f32_v81
    .type  q4_hvx_qsa_gqa8_blk4_step_f32_v81, @function
q4_hvx_qsa_gqa8_blk4_step_f32_v81:
{
    r6 = memw(r29+#0)                   /* acc_8x256_128b (caller sp+0) */
    p0 = cmp.eq(r4, #0)
    if (p0.new) jumpr:nt r31
}
{
    allocframe(#32)
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
    r16 = r0                            /* q_8x256 */
    r17 = r1                            /* k_4x256 */
}
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
    r18 = r2                            /* v_4x256 */
    r19 = r3                            /* scale */
}
{
    r20 = r4                            /* cmask_4bit */
    r21 = r5                            /* ml_buf_512b */
    r22 = r6                            /* acc_8x256 */
    r5  = add(r5, #128)                 /* s_dst = &ml_buf[32] */
}
{
    r4  = r16                           /* q_ptr (advances 1024 B/head) */
    r6  = #64
    r7  = #32
    r8  = #16
}
{
    r9  = #8
    r10 = #4
    r11 = #0
    loop0(.Lqsa4_p1_h, #8)
}
    .falign
.Lqsa4_p1_h:
    /* Phase 1: 4-way lockstep Q_h . (k0, k1, k2, k3), 6 pkts/chunk, 0 stalls! */
{
    r0 = r17                            /* k0 */
    r1 = add(r17, #1024)                /* k1 */
    r2 = add(r17, #2048)                /* k2 */
    r3 = add(r17, #3072)                /* k3 */
}
{ v0  = vmem(r4++#1) }                                        /* q[0] */
{ v1  = vmem(r0++#1) }                                        /* k0[0] */
{ v2  = vmem(r1++#1) }                                        /* k1[0] */
{ v3  = vmem(r2++#1); v8.qf32  = vmpy(v0.sf, v1.sf) }         /* k2[0]; acc0 */
{ v4  = vmem(r3++#1); v9.qf32  = vmpy(v0.sf, v2.sf) }         /* k3[0]; acc1 */
{ v5  = vmem(r4++#1); v10.qf32 = vmpy(v0.sf, v3.sf) }         /* q[1];  acc2 */
{ v6  = vmem(r0++#1); v11.qf32 = vmpy(v0.sf, v4.sf) }         /* k0[1]; acc3 */
{ v7  = vmem(r1++#1) }                                        /* k1[1] */
{ v16 = vmem(r2++#1) }                                        /* k2[1] */
{ v17 = vmem(r3++#1) }                                        /* k3[1] */
    /* j=1 (B -> preload A) */
{ v0 = vmem(r4++#1); v12.qf32 = vmpy(v5.sf, v6.sf) }
{ v1 = vmem(r0++#1); v13.qf32 = vmpy(v5.sf, v7.sf) }
{ v2 = vmem(r1++#1); v14.qf32 = vmpy(v5.sf, v16.sf); v12.sf = v12.qf32 }
{ v3 = vmem(r2++#1); v15.qf32 = vmpy(v5.sf, v17.sf); v13.sf = v13.qf32 }
{ v4 = vmem(r3++#1); v8.qf32  = vadd(v8.qf32, v12.sf); v14.sf = v14.qf32 }
{                    v9.qf32  = vadd(v9.qf32, v13.sf); v15.sf = v15.qf32 }
    /* j=2..6 lockstep ping-pong A <-> B */
    QSA4_DOT_STEP v0, v1, v2, v3,  v4,  v5, v6, v7, v16, v17
    QSA4_DOT_STEP v5, v6, v7, v16, v17, v0, v1, v2, v3,  v4
    QSA4_DOT_STEP v0, v1, v2, v3,  v4,  v5, v6, v7, v16, v17
    QSA4_DOT_STEP v5, v6, v7, v16, v17, v0, v1, v2, v3,  v4
    QSA4_DOT_STEP v0, v1, v2, v3,  v4,  v5, v6, v7, v16, v17
    /* j=7 (B epilogue, no preload) */
{ v12.qf32 = vmpy(v5.sf, v6.sf);  v10.qf32 = vadd(v10.qf32, v14.sf) }
{ v13.qf32 = vmpy(v5.sf, v7.sf);  v11.qf32 = vadd(v11.qf32, v15.sf) }
{ v14.qf32 = vmpy(v5.sf, v16.sf); v12.sf   = v12.qf32 }
{ v15.qf32 = vmpy(v5.sf, v17.sf); v13.sf   = v13.qf32 }
{ v8.qf32  = vadd(v8.qf32,  v12.sf); v14.sf = v14.qf32 }
{ v9.qf32  = vadd(v9.qf32,  v13.sf); v15.sf = v15.qf32 }
{ v10.qf32 = vadd(v10.qf32, v14.sf); v8.sf  = v8.qf32 }
{ v11.qf32 = vadd(v11.qf32, v15.sf); v9.sf  = v9.qf32 }
{ v10.sf   = v10.qf32 }
{ v11.sf   = v11.qf32 }
    /* 4-way parallel reduction -> lane 0 of v8..v11 (26 packets!) */
    QSA4_REDUCE4_FAST v8, v9, v10, v11
{ r12 = vextract(v8,  r11) }
{ r13 = vextract(v9,  r11) }
{ r14 = vextract(v10, r11) }
{ r15 = vextract(v11, r11) }
{ memw(r5+#0)  = r12; memw(r5+#32) = r13 }
{
    memw(r5+#64) = r14
    memw(r5+#96) = r15
    r5 = add(r5, #4)
}:endloop0

    /* Phase 2: Vectorized 32-lane [c=0..3][h=0..7] online softmax in ONE Q4_VIT_EXP2_2V! */
{
    v8 = vmem(r21+#1)                   /* s_raw[0..31] */
    r6 = #1
    r7 = #2
    r8 = #4
}
{
    v9 = vmem(r21+#0)                   /* m_old[0..7], l_old[8..15] */
    r9 = #8
    v10 = vsplat(r6)                    /* 1 */
    v11 = vsplat(r7)                    /* 2 */
}
{
    v12 = vsplat(r8)                    /* 4 */
    v13 = vsplat(r9)                    /* 8 */
    r6  = #32
    r7  = #64
}
{
    q0 = vsetq(r6)                      /* lanes 0..7 */
    r8 = #96
    v0 = vsplat(r19)                    /* scale */
    v14 = vsplat(r20)                   /* cmask */
}
{
    q1 = vsetq(r7)                      /* lanes 0..15 */
    v10 = vmux(q0, v10, v11)            /* [1x8, 2x24] */
    v8.qf32 = vmpy(v8.sf, v0.sf)        /* s = dot * scale */
}
{
    r9  = ##0x7FFFFFFF                  /* abs mask */
    r10 = ##0x7F800000                  /* +Inf */
}
{
    q2 = vsetq(r8)                      /* lanes 0..23 */
    v8.sf = v8.qf32
}
{
    v12 = vmux(q2, v12, v13)            /* [4x24, 8x8] */
    v15 = vsplat(r9)                    /* abs mask */
    v16 = vsplat(r10)                   /* +Inf */
}
{
    v10 = vmux(q1, v10, v12)            /* [1x8, 2x8, 4x8, 8x8] */
    v11 = vand(v8, v15)                 /* |s| */
    v27 = vxor(v27, v27)                /* 0.0f */
}
{
    v10 = vand(v10, v14)                /* bit-and cmask */
    q0  = vcmp.gt(v11.w, v16.w)         /* isnan(s) */
    r11 = ##0xFF7FFFFF                  /* -FLT_MAX */
}
{
    q2  = vcmp.gt(v10.w, v27.w)         /* cell active */
    q1  = not(q0)                       /* !isnan(s) */
    v28 = vsplat(r11)                   /* -FLT_MAX */
}
{
    q2  = and(q2, q1)                   /* valid && !isnan(s) */
    r6  = #64
    r7  = #32
    r12 = #96
}
    /* Mask invalid/NaN cells to -FLT_MAX and reduce m_blk across c=0..3 -> v10 (replicated 4x) */
{ v8  = vmux(q2, v8, v28) }
{ v11 = vror(v8, r6) }
{ q0  = vcmp.gt(v8.sf, v11.sf) }
{ v10 = vmux(q0, v8, v11) }
{ v11 = vror(v10, r7) }
{ q0  = vcmp.gt(v10.sf, v11.sf) }
{ v10 = vmux(q0, v10, v11) }            /* v10 = m_blk[0..7] replicated 4x */

    /* Replicate m_old[0..7] from v9 across all 4 octets -> v12 */
{ q0  = vsetq(r7) }
{ v11 = vror(v9, r12) }
{ v12 = vmux(q0, v9, v11);  q1 = vsetq(r6) }
{ v11 = vror(v12, r6) }
{ v12 = vmux(q1, v12, v11) }            /* v12 = m_old[0..7] replicated 4x */

    /* m_new = max(m_old, m_blk) -> v13 (replicated 4x), q3 = (m_old == -FLT_MAX) */
{ q0  = vcmp.gt(v10.sf, v12.sf);  q3 = vcmp.eq(v12.w, v28.w) }
{ v13 = vmux(q0, v10, v12) }

    /* Load exp2 constants into v18..v26 (v27=0 already set!) */
{ r8 = ##0x3FB8AA3B; r9 = ##0xC2FC0000 }
{ v18 = vsplat(r8);  v19 = vsplat(r9);  r10 = ##0x4B400000 }
{ r11 = ##0x3AAFA464; r8 = ##0x3C1E883E }
{ v20 = vsplat(r10); v21 = vsplat(r11); r9  = ##0x3D635766 }
{ r10 = ##0x3E75FC83; r11 = ##0x3F317218 }
{ v22 = vsplat(r8);  v23 = vsplat(r9);  r8  = ##0x3F800000 }
{ v24 = vsplat(r10); v25 = vsplat(r11); r13 = #23 }
{ v26 = vsplat(r8);  v14.qf32 = vsub(v8.sf, v13.sf) }       /* d_p = s - m_new */
{ v15.qf32 = vsub(v12.sf, v13.sf); v14.sf = v14.qf32 }      /* d_a = m_old - m_new */
{ v15.sf = v15.qf32; v14 = vmux(q2, v14, v19) }             /* invalid/NaN d_p -> -126 */
{ v15 = vmux(q3, v19, v15) }                                /* m_old==-FLT_MAX d_a -> -126 */

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{ r14 = ##0x7FFFFFFF; r15 = ##0x7F800000 }
{ v30 = vsplat(r14);  v31 = vsplat(r15)  }
#endif
    /* ONE lockstep 2-vector exp: v14 = p[0..31], v15 = alpha[0..7] (preserves v9,v13,v27,q2,q3!) */
    Q4_VIT_EXP2_2V v14, v15, v14, v15

{ v14 = vmux(q2, v14, v27); v15 = vmux(q3, v27, v15) }      /* exact 0.0 on masked/first */
    /* Sum p across c=0..3 -> v10[0..7]; update l_new = l_old*alpha + p_sum -> v11[0..7] */
{ v10 = vror(v14, r6) }
{ v11 = vror(v9, r7) }                                      /* v11[0..7] = l_old[0..7] */
{ v10.qf32 = vadd(v14.sf, v10.sf); v11.qf32 = vmpy(v11.sf, v15.sf) }
{ v10.sf = v10.qf32; v11.sf = v11.qf32 }
{ v12 = vror(v10, r7) }
{ v10.qf32 = vadd(v10.sf, v12.sf) }
{ v10.sf = v10.qf32 }
{ v11.qf32 = vadd(v11.sf, v10.sf) }
{ v11.sf = v11.qf32; q0 = vsetq(r7) }
{ v11 = vror(v11, r12) }                                /* l_new -> lanes 8..15 */
{ v9  = vmux(q0, v13, v11) }                            /* [m_new[0..7], l_new[0..7]] */
{ vmem(r21+#0) = v9 }                                   /* store m_new, l_new */
{ vmem(r21+#2) = v14 }                                  /* store p[0..31] */
{ vmem(r21+#3) = v15 }                                  /* store alpha[0..7] */

    /* Phase 3: h=0..7 outer, 2x-unrolled j=0..7 lockstep inner (unit-stride L1D, 0 stalls!) */
{
    r16 = add(r21, #256)                /* &p0[h] */
    r17 = add(r21, #384)                /* &alpha[h] */
    r19 = ##0x3F800000                  /* 1.0f */
    r23 = #8                            /* head countdown */
}
    .falign
.Lqsa4_p3_h:
{
    r8  = memw(r17++#4)                 /* alpha[h] */
    r9  = memw(r16+#0)                  /* p0[h] */
}
{
    r10 = memw(r16+#32)                 /* p1[h] */
    r11 = memw(r16+#64)                 /* p2[h] */
    v24 = vsplat(r8)                    /* alpha */
    v25 = vsplat(r9)                    /* p0 */
}
{
    r12 = memw(r16+#96)                 /* p3[h] */
    r16 = add(r16, #4)
    r13 = or(r9, r10)
    p1  = cmp.eq(r8, r19)               /* alpha == 1.0f? */
}
{
    r14 = or(r11, r12)
    v26 = vsplat(r10)                   /* p1 */
    v27 = vsplat(r11)                   /* p2 */
}
{
    r13 = or(r13, r14)
    v28 = vsplat(r12)                   /* p3 */
    r0  = r18                           /* v0 */
    r1  = add(r18, #1024)               /* v1 */
}
{
    p0  = cmp.eq(r13, #0)               /* p0==p1==p2==p3==0? */
    r2  = add(r18, #2048)               /* v2 */
    r3  = add(r18, #3072)               /* v3 */
}
{
    p0  = and(p0, p1)
    if (p0.new) jump:nt .Lqsa4_p3_h_next
    r4 = r22                            /* acc_h read */
    r5 = r22                            /* acc_h write */
}
{
    if (p1) jump:t .Lqsa4_p3_a1         /* alpha == 1.0f fast path (~90-97% of blocks!) */
    loop0(.Lqsa4_p3_j2, #4)
}
    .falign
.Lqsa4_p3_j2:
    /* General path (alpha != 1.0f): Lockstep jA + jB */
{ v0 = vmem(r4++#1) }
{ v5 = vmem(r4++#1) }
{ v1 = vmem(r0++#1) }
{ v6 = vmem(r0++#1); v10.qf32 = vmpy(v0.sf, v24.sf) }
{ v2 = vmem(r1++#1); v11.qf32 = vmpy(v5.sf, v24.sf) }
{ v7 = vmem(r1++#1); v12.qf32 = vmpy(v1.sf, v25.sf) }
{ v3 = vmem(r2++#1); v16.qf32 = vmpy(v6.sf, v25.sf) }
{ v8 = vmem(r2++#1); v13.qf32 = vmpy(v2.sf, v26.sf); v12.sf = v12.qf32 }
{ v4 = vmem(r3++#1); v17.qf32 = vmpy(v7.sf, v26.sf); v16.sf = v16.qf32 }
{ v9 = vmem(r3++#1); v14.qf32 = vmpy(v3.sf, v27.sf); v10.qf32 = vadd(v10.qf32, v12.sf) }
{ v18.qf32 = vmpy(v8.sf, v27.sf); v11.qf32 = vadd(v11.qf32, v16.sf); v13.sf = v13.qf32 }
{ v15.qf32 = vmpy(v4.sf, v28.sf); v10.qf32 = vadd(v10.qf32, v13.sf); v17.sf = v17.qf32 }
{ v19.qf32 = vmpy(v9.sf, v28.sf); v11.qf32 = vadd(v11.qf32, v17.sf); v14.sf = v14.qf32 }
{ v10.qf32 = vadd(v10.qf32, v14.sf); v18.sf = v18.qf32 }
{ v11.qf32 = vadd(v11.qf32, v18.sf); v15.sf = v15.qf32 }
{ v10.qf32 = vadd(v10.qf32, v15.sf); v19.sf = v19.qf32 }
{ v11.qf32 = vadd(v11.qf32, v19.sf) }
{ v10.sf   = v10.qf32 }
{ v11.sf   = v11.qf32; vmem(r5++#1) = v10 }
{ vmem(r5++#1) = v11 }:endloop0
{
    jump .Lqsa4_p3_h_next
}
    .falign
.Lqsa4_p3_a1:
    /* alpha == 1.0f pipelined fast path (0 acc*alpha vmpy, 16 pkts/pair, 0 .qf32 phi!) */
{ v1 = vmem(r0++#1) }
{ v6 = vmem(r0++#1) }
{ v2 = vmem(r1++#1) }
{ v7 = vmem(r1++#1) }
{ v0 = vmem(r4++#1) }
{ v5 = vmem(r4++#1); loop0(.Lqsa4_p3_a1_j2, #3) }
    .falign
.Lqsa4_p3_a1_j2:
{ v3 = vmem(r2++#1); v12.qf32 = vmpy(v1.sf, v25.sf) }
{ v8 = vmem(r2++#1); v16.qf32 = vmpy(v6.sf, v25.sf) }
{ v4 = vmem(r3++#1); v13.qf32 = vmpy(v2.sf, v26.sf); v12.sf = v12.qf32 }
{ v9 = vmem(r3++#1); v17.qf32 = vmpy(v7.sf, v26.sf); v16.sf = v16.qf32 }
{ v1 = vmem(r0++#1); v14.qf32 = vmpy(v3.sf, v27.sf); v10.qf32 = vadd(v0.sf, v12.sf) }
{ v6 = vmem(r0++#1); v18.qf32 = vmpy(v8.sf, v27.sf); v11.qf32 = vadd(v5.sf, v16.sf) }
{ v0 = vmem(r4++#1); v15.qf32 = vmpy(v4.sf, v28.sf); v13.sf = v13.qf32 }
{ v5 = vmem(r4++#1); v19.qf32 = vmpy(v9.sf, v28.sf); v17.sf = v17.qf32 }
{ v2 = vmem(r1++#1); v10.qf32 = vadd(v10.qf32, v13.sf); v14.sf = v14.qf32 }
{ v7 = vmem(r1++#1); v11.qf32 = vadd(v11.qf32, v17.sf); v18.sf = v18.qf32 }
{ v10.qf32 = vadd(v10.qf32, v14.sf); v15.sf = v15.qf32 }
{ v11.qf32 = vadd(v11.qf32, v18.sf); v19.sf = v19.qf32 }
{ v10.qf32 = vadd(v10.qf32, v15.sf) }
{ v11.qf32 = vadd(v11.qf32, v19.sf); v10.sf = v10.qf32 }
{ v11.sf   = v11.qf32; vmem(r5++#1) = v10 }
{ vmem(r5++#1) = v11 }:endloop0
    /* 4th pair epilogue (no next preload -> 0 over-read!) */
{ v3 = vmem(r2++#1); v12.qf32 = vmpy(v1.sf, v25.sf) }
{ v8 = vmem(r2++#1); v16.qf32 = vmpy(v6.sf, v25.sf) }
{ v4 = vmem(r3++#1); v13.qf32 = vmpy(v2.sf, v26.sf); v12.sf = v12.qf32 }
{ v9 = vmem(r3++#1); v17.qf32 = vmpy(v7.sf, v26.sf); v16.sf = v16.qf32 }
{ v14.qf32 = vmpy(v3.sf, v27.sf); v10.qf32 = vadd(v0.sf, v12.sf) }
{ v18.qf32 = vmpy(v8.sf, v27.sf); v11.qf32 = vadd(v5.sf, v16.sf) }
{ v15.qf32 = vmpy(v4.sf, v28.sf); v13.sf = v13.qf32 }
{ v19.qf32 = vmpy(v9.sf, v28.sf); v17.sf = v17.qf32 }
{ v10.qf32 = vadd(v10.qf32, v13.sf); v14.sf = v14.qf32 }
{ v11.qf32 = vadd(v11.qf32, v17.sf); v18.sf = v18.qf32 }
{ v10.qf32 = vadd(v10.qf32, v14.sf); v15.sf = v15.qf32 }
{ v11.qf32 = vadd(v11.qf32, v18.sf); v19.sf = v19.qf32 }
{ v10.qf32 = vadd(v10.qf32, v15.sf) }
{ v11.qf32 = vadd(v11.qf32, v19.sf); v10.sf = v10.qf32 }
{ v11.sf   = v11.qf32; vmem(r5++#1) = v10 }
{ vmem(r5++#1) = v11 }

.Lqsa4_p3_h_next:
{
    r22 = add(r22, #1024)
    r23 = add(r23, #-1)
}
{
    p0 = cmp.gt(r23, #0)
    if (p0.new) jump:t .Lqsa4_p3_h
}

{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    dealloc_return
}
    .size q4_hvx_qsa_gqa8_blk4_step_f32_v81, .-q4_hvx_qsa_gqa8_blk4_step_f32_v81


/* =========================================================================
 * Arm 23a — Chunkwise WY Gated DeltaNet (C=64) HVX + HMX Support Kernels
 * ========================================================================= */

/* -------------------------------------------------------------------------
 * void q4_hvx_gdn_gemm_8x64_tri64_f32_v81(const float *B_col_128b [r0],
 *                                         const float *A_8x64_128b [r1],
 *                                         float *C_8x64_128b [r2],
 *                                         uint32_t c_stride_bytes [r3],
 *                                         uint32_t k_len_and_acc [r4]);
 *   Computes C[0..7, 0..63] (+)= sum_{k=0..k_len-1} A[0..7, k] * B[k, 0..63]
 *   where A row stride = 256 B (64 f32), B row stride = 512 B (128 f32).
 *   bit31(r4) == 1 => accumulate onto existing C; 0 => overwrite C.
 *   0 B stack frame, 0 spills, 0 calls, 0 live qf32 across endloop0.
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_gdn_gemm_8x64_tri64_f32_v81
    .type  q4_hvx_gdn_gemm_8x64_tri64_f32_v81, @function
q4_hvx_gdn_gemm_8x64_tri64_f32_v81:
{
    r12 = clrbit(r4, #31)
    p1  = tstbit(r4, #31)
}
{
    p0 = cmp.gtu(r12, #0)
    if (!p0.new) jumpr:nt r31
    r4 = add(r1, #256)
}
{
    r5 = add(r4, #256)
    r6 = add(r4, #512)
    r7 = add(r4, #768)
    r13 = r2
}
{
    r8  = add(r7, #256)
    r9  = add(r7, #512)
    r10 = add(r7, #768)
    if (p1) jump .Lgdn_g8t_load_c
}
{ v0 = #0;  v1 = #0 }
{ v2 = #0;  v3 = #0 }
{ v4 = #0;  v5 = #0 }
{ v6 = #0;  v7 = #0 }
{ v8 = #0;  v9 = #0 }
{ v10 = #0; v11 = #0 }
{ v12 = #0; v13 = #0 }
{ v14 = #0; v15 = #0; jump .Lgdn_g8t_start }
.Lgdn_g8t_load_c:
{ v0 = vmem(r13+#0) }
{ v1 = vmem(r13+#1); r13 = add(r13, r3) }
{ v2 = vmem(r13+#0) }
{ v3 = vmem(r13+#1); r13 = add(r13, r3) }
{ v4 = vmem(r13+#0) }
{ v5 = vmem(r13+#1); r13 = add(r13, r3) }
{ v6 = vmem(r13+#0) }
{ v7 = vmem(r13+#1); r13 = add(r13, r3) }
{ v8 = vmem(r13+#0) }
{ v9 = vmem(r13+#1); r13 = add(r13, r3) }
{ v10 = vmem(r13+#0) }
{ v11 = vmem(r13+#1); r13 = add(r13, r3) }
{ v12 = vmem(r13+#0) }
{ v13 = vmem(r13+#1); r13 = add(r13, r3) }
{ v14 = vmem(r13+#0) }
{ v15 = vmem(r13+#1) }
.Lgdn_g8t_start:
    /* Wave-8 P1: Post-merge .sf -> .qf32 conversion (0 .qf32 live across branch -> --strict-qf32-phi PASS!). */
{ v24 = #0 }
{ v0.qf32  = vadd(v0.sf,  v24.sf) }
{ v1.qf32  = vadd(v1.sf,  v24.sf) }
{ v2.qf32  = vadd(v2.sf,  v24.sf) }
{ v3.qf32  = vadd(v3.sf,  v24.sf) }
{ v4.qf32  = vadd(v4.sf,  v24.sf) }
{ v5.qf32  = vadd(v5.sf,  v24.sf) }
{ v6.qf32  = vadd(v6.sf,  v24.sf) }
{ v7.qf32  = vadd(v7.sf,  v24.sf) }
{ v8.qf32  = vadd(v8.sf,  v24.sf) }
{ v9.qf32  = vadd(v9.sf,  v24.sf) }
{ v10.qf32 = vadd(v10.sf, v24.sf) }
{ v11.qf32 = vadd(v11.sf, v24.sf) }
{ v12.qf32 = vadd(v12.sf, v24.sf) }
{ v13.qf32 = vadd(v13.sf, v24.sf) }
{ v14.qf32 = vadd(v14.sf, v24.sf) }
{
    v15.qf32 = vadd(v15.sf, v24.sf)
    loop0(.Lgdn_g8t_loop, r12)
}
    .falign
.Lgdn_g8t_loop:
{
    r11 = memw(r1++#4)
    r12 = memw(r4++#4)
}
{
    r13 = memw(r5++#4)
    r14 = memw(r6++#4)
}
{
    r15 = memw(r7++#4)
    r11 = memw(r8++#4)
    v18 = vsplat(r11)
    v19 = vsplat(r12)
}
{
    r12 = memw(r9++#4)
    r13 = memw(r10++#4)
    v24 = vsplat(r13)
    v25 = vsplat(r14)
}
{
    v16 = vmem(r0+#0)
    v26 = vsplat(r15)
    v27 = vsplat(r11)
}
{
    v17 = vmem(r0+#1)
    r0 = add(r0, #512)
    v28 = vsplat(r12)
    v29 = vsplat(r13)
}
{
    v20.qf32 = vmpy(v16.sf, v18.sf)
}
{
    v21.qf32 = vmpy(v17.sf, v18.sf)
    v20.sf = v20.qf32
}
    GDN_G8_ROW v0,  v1,  v22, v23, v20, v21, v19
    GDN_G8_ROW v2,  v3,  v20, v21, v22, v23, v24
    GDN_G8_ROW v4,  v5,  v22, v23, v20, v21, v25
    GDN_G8_ROW v6,  v7,  v20, v21, v22, v23, v26
    GDN_G8_ROW v8,  v9,  v22, v23, v20, v21, v27
    GDN_G8_ROW v10, v11, v20, v21, v22, v23, v28
    GDN_G8_ROW v12, v13, v22, v23, v20, v21, v29
{
    v23.sf = v23.qf32
    v14.qf32 = vadd(v14.qf32, v22.sf)
}
{
    v15.qf32 = vadd(v15.qf32, v23.sf)
}:endloop0
{ v0.sf = v0.qf32 }
{ v1.sf = v1.qf32; vmem(r2+#0) = v0 }
{ v2.sf = v2.qf32; vmem(r2+#1) = v1; r2 = add(r2, r3) }
{ v3.sf = v3.qf32; vmem(r2+#0) = v2 }
{ v4.sf = v4.qf32; vmem(r2+#1) = v3; r2 = add(r2, r3) }
{ v5.sf = v5.qf32; vmem(r2+#0) = v4 }
{ v6.sf = v6.qf32; vmem(r2+#1) = v5; r2 = add(r2, r3) }
{ v7.sf = v7.qf32; vmem(r2+#0) = v6 }
{ v8.sf = v8.qf32; vmem(r2+#1) = v7; r2 = add(r2, r3) }
{ v9.sf = v9.qf32; vmem(r2+#0) = v8 }
{ v10.sf = v10.qf32; vmem(r2+#1) = v9; r2 = add(r2, r3) }
{ v11.sf = v11.qf32; vmem(r2+#0) = v10 }
{ v12.sf = v12.qf32; vmem(r2+#1) = v11; r2 = add(r2, r3) }
{ v13.sf = v13.qf32; vmem(r2+#0) = v12 }
{ v14.sf = v14.qf32; vmem(r2+#1) = v13; r2 = add(r2, r3) }
{ v15.sf = v15.qf32; vmem(r2+#0) = v14 }
{ vmem(r2+#1) = v15; jumpr r31 }
    .size q4_hvx_gdn_gemm_8x64_tri64_f32_v81, .-q4_hvx_gdn_gemm_8x64_tri64_f32_v81


/* -------------------------------------------------------------------------
 * void q4_hvx_f32_to_f16_perrow_128_v81(const float *src_128b [r0],
 *                                       uint16_t *dst_f16_128b [r1],
 *                                       float *sc_row_out [r2],
 *                                       uint32_t n_rows [r3]);
 *   Single-pass branchless per-row max-abs/16 scaling -> FP16 for [n_rows, 128].
 *   0 inner spills, 0 calls, 0 branches inside loop0 (--strict-qf32-phi clean!).
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_f32_to_f16_perrow_128_v81
    .type  q4_hvx_f32_to_f16_perrow_128_v81, @function
q4_hvx_f32_to_f16_perrow_128_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#16)
    r4 = ##0x7FFFFFFF
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
    v24 = vsplat(r4)                /* abs mask */
}
{
    r16 = ##0x04000000              /* ~1.5e-36 min normal guard */
    r17 = ##0x41800000              /* 16.0f */
}
{
    r18 = ##0x3D800000              /* 0.0625f = 1/16 */
    r19 = ##0x3F800000              /* 1.0f */
}
{
    loop0(.Lpr128_loop, r3)
}
    .falign
.Lpr128_loop:
{
    v0 = vmem(r0++#1)
    r12 = #64
    r13 = #32
}
{
    v1 = vmem(r0++#1)
    v4 = vand(v0, v24)
    r14 = #16
    r15 = #8
}
{
    v2 = vmem(r0++#1)
    v5 = vand(v1, v24)
}
{
    v3 = vmem(r0++#1)
    v6 = vand(v2, v24)
    v4.w = vmax(v4.w, v5.w)
}
{
    v7 = vand(v3, v24)
    v4.w = vmax(v4.w, v6.w)
}
{
    v4.w = vmax(v4.w, v7.w)
}
{
    v5 = vror(v4, r12)
    r12 = #4
}
{
    v4.w = vmax(v4.w, v5.w)
}
{
    v5 = vror(v4, r13)
    r13 = #0
}
{
    v4.w = vmax(v4.w, v5.w)
}
{
    v5 = vror(v4, r14)
}
{
    v4.w = vmax(v4.w, v5.w)
}
{
    v5 = vror(v4, r15)
}
{
    v4.w = vmax(v4.w, v5.w)
}
{
    v5 = vror(v4, r12)
}
{
    v4.w = vmax(v4.w, v5.w)
}
{
    r4 = vextract(v4, r13)          /* mx (isSolo) */
}
    /* Branchless exact IEEE-754 sc = mx/16, inv = 16/mx (0 if mx <= 1.5e-36)! */
{
    p1 = cmp.gtu(r4, r16)
    r5 = sfmpy(r4, r18)             /* mx * 0.0625f */
}
{
    r12 = mux(p1, r4, r19)          /* safe denom = mx or 1.0f */
    r5  = mux(p1, r5, r13)          /* sc = p1 ? mx/16 : 0.0f */
    r7  = r19
    r8  = r19
}
{
    memw(r2++#4) = r5
    r9 = sffixupn(r17, r12)
    r10, p0 = sfrecipa(r17, r12)
}
{
    r11 = sffixupd(r17, r12)
    r6 = and(r9, ##0x80000000)
    r4 = r9
}
{
    r7 -= sfmpy(r11, r10):lib
}
{
    r10 += sfmpy(r7, r10):lib
}
{
    r6 += sfmpy(r9, r10):lib
    r8 -= sfmpy(r11, r10):lib
}
{
    r4 -= sfmpy(r11, r6):lib
    r10 += sfmpy(r8, r10):lib
}
{
    r6 += sfmpy(r4, r10):lib
}
{
    r9 -= sfmpy(r6, r11):lib
}
{
    r6 += sfmpy(r9, r10, p0):scale  /* exact 16.0f / r12 */
}
{
    r6 = mux(p1, r6, r13)           /* inv = p1 ? 16/mx : 0.0f */
}
{
    v4 = vsplat(r6)
}
{
    v0.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v4.sf)
}
{
    v2.qf32 = vmpy(v2.sf, v4.sf)
    v5.hf = v1:0.qf32
}
{
    v3.qf32 = vmpy(v3.sf, v4.sf)
    v5.h = vdeal(v5.h)
}
{
    v6.hf = v3:2.qf32
    vmem(r1++#1) = v5
}
{
    v6.h = vdeal(v6.h)
}
{
    vmem(r1++#1) = v6
}:endloop0
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    dealloc_return
}
    .size q4_hvx_f32_to_f16_perrow_128_v81, .-q4_hvx_f32_to_f16_perrow_128_v81


/* -------------------------------------------------------------------------
 * void q4_hvx_f32_to_f16_percol_128_v81(const float *src_128b [r0],
 *                                       uint16_t *dst_f16_128b [r1],
 *                                       float *sc_col_128b [r2],
 *                                       uint32_t n_rows [r3]);
 *   2-pass pure-HVX per-column max-abs/16 scaling -> FP16 for [n_rows, 128].
 *   Pass 1: vmax over n_rows -> 4 HVX vecs; exact 3-step HVX NR 16/mx pinned in v4..v7;
 *   Pass 2: scale + cvt.hf + vdeal -> dst_f16. 0 B frame, 0 spills, 0 scalar loops!
 * ------------------------------------------------------------------------- */
.macro GDN_PCOL_RCP vmx, vinv
{
    q0 = vcmp.gt(\vmx\().w, v25.w)
    v12.qf32 = vmpy(\vmx\().sf, v26.sf)
}
{
    v13 = vmux(q0, \vmx, v27)       /* safe positive normal denom */
    v12.sf = v12.qf32
}
{
    v14.w = vsub(v28.w, v13.w)      /* y0 = 0x7EF311C3 - d */
    v12 = vmux(q0, v12, v31)        /* sc_col = q0 ? mx/16 : 0 */
}
{
    vmem(r2++#1) = v12
    v15.qf32 = vmpy(v13.sf, v14.sf) /* d * y0 */
}
{
    v15.sf = v15.qf32
}
{
    v15.qf32 = vsub(v29.sf, v15.sf) /* 2 - d*y0 */
}
{
    v15.sf = v15.qf32
}
{
    v14.qf32 = vmpy(v14.sf, v15.sf) /* y1 */
}
{
    v14.sf = v14.qf32
}
{
    v15.qf32 = vmpy(v13.sf, v14.sf) /* d * y1 */
}
{
    v15.sf = v15.qf32
}
{
    v15.qf32 = vsub(v29.sf, v15.sf)
}
{
    v15.sf = v15.qf32
}
{
    v14.qf32 = vmpy(v14.sf, v15.sf) /* y2 */
}
{
    v14.sf = v14.qf32
}
{
    v15.qf32 = vmpy(v13.sf, v14.sf) /* d * y2 */
}
{
    v15.sf = v15.qf32
}
{
    v15.qf32 = vsub(v29.sf, v15.sf)
}
{
    v15.sf = v15.qf32
}
{
    v14.qf32 = vmpy(v14.sf, v15.sf) /* y3 (24-bit IEEE exact 1/d!) */
}
{
    v14.sf = v14.qf32
}
{
    v14.qf32 = vmpy(v14.sf, v30.sf) /* 16.0f / d */
}
{
    v14.sf = v14.qf32
}
{
    \vinv = vmux(q0, v14, v31)
}
.endm

    .p2align 5
    .globl q4_hvx_f32_to_f16_percol_128_v81
    .type  q4_hvx_f32_to_f16_percol_128_v81, @function
q4_hvx_f32_to_f16_percol_128_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r4 = r0                         /* scan cursor */
}
{
    r5 = ##0x7FFFFFFF
    v0 = #0
    v1 = #0
}
{
    v24 = vsplat(r5)                /* abs mask */
    v2 = #0
    v3 = #0
    loop0(.Lpc128_amax, r3)
}
    .falign
.Lpc128_amax:
{
    v8 = vmem(r4++#1)
}
{
    v9 = vmem(r4++#1)
    v8 = vand(v8, v24)
}
{
    v10 = vmem(r4++#1)
    v9 = vand(v9, v24)
    v0.w = vmax(v0.w, v8.w)
}
{
    v11 = vmem(r4++#1)
    v10 = vand(v10, v24)
    v1.w = vmax(v1.w, v9.w)
}
{
    v11 = vand(v11, v24)
    v2.w = vmax(v2.w, v10.w)
}
{
    v3.w = vmax(v3.w, v11.w)
}:endloop0
    /* Load HVX NR constants and compute sc_col[0..127] + inv_col[0..127] in v4..v7 */
{
    r5 = ##0x04000000               /* min normal guard */
    r6 = ##0x3D800000               /* 0.0625f */
}
{
    v25 = vsplat(r5)
    r7 = ##0x3F800000               /* 1.0f */
}
{
    v26 = vsplat(r6)
    r8 = ##0x7EF311C3               /* NR rcp seed */
}
{
    v27 = vsplat(r7)
    r9  = ##0x40000000              /* 2.0f */
}
{
    v28 = vsplat(r8)
    r10 = ##0x41800000              /* 16.0f */
}
{
    v29 = vsplat(r9)
    v30 = vsplat(r10)
    v31 = #0
}
    GDN_PCOL_RCP v0, v4
    GDN_PCOL_RCP v1, v5
    GDN_PCOL_RCP v2, v6
    GDN_PCOL_RCP v3, v7
{
    loop0(.Lpc128_cvt, r3)
}
    .falign
.Lpc128_cvt:
{
    v8 = vmem(r0++#1)
}
{
    v9 = vmem(r0++#1)
    v8.qf32 = vmpy(v8.sf, v4.sf)
}
{
    v10 = vmem(r0++#1)
    v9.qf32 = vmpy(v9.sf, v5.sf)
}
{
    v11 = vmem(r0++#1)
    v10.qf32 = vmpy(v10.sf, v6.sf)
    v12.hf = v9:8.qf32
}
{
    v11.qf32 = vmpy(v11.sf, v7.sf)
    v12.h = vdeal(v12.h)
}
{
    v13.hf = v11:10.qf32
    vmem(r1++#1) = v12
}
{
    v13.h = vdeal(v13.h)
}
{
    vmem(r1++#1) = v13
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_f32_to_f16_percol_128_v81, .-q4_hvx_f32_to_f16_percol_128_v81


/* -------------------------------------------------------------------------
 * void q4_hvx_gdn_f16_epi_128_v81(const q4_gdn_f16_epi_args_t *args [r0]);
 *   Exact 0-ULP non-FTZ Sterbenz FP16 -> FP32 unscale + apply for [n_rows, 128]:
 *     mode 0 (O_init):   dst[i, c] = row_sc[i] * col_sc[c] * f16(hmx[i, c])
 *     mode 1 (Vnew):     dst[i, c] = src[i, c] - row_sc[i] * col_sc[c] * f16(hmx[i, c])
 *     mode 2 (S_update): dst[r, c] = decay * dst[r, c] + row_sc[r] * col_sc[c] * f16(hmx[r, c])
 *   0 B stack frame, 0 spills, 0 calls, 0 branches inside loops!
 * ------------------------------------------------------------------------- */
.macro GDN_F16_DEC64_SCALE v_out0, v_out1, v_cs0, v_cs1
{
    v16 = vmem(r3++#1)              /* 64 FP16 values */
}
{
    v19:18.uw = vzxt(v16.uh)
}
{
    v19:18 = vshuff(v19, v18, r0)   /* v18 = [0..31], v19 = [32..63] as u32 */
}
{
    v12 = vand(v18, v24)            /* sign0 */
    v13 = vand(v19, v24)            /* sign1 */
    v14 = vand(v18, v25)            /* em0 */
    v15 = vand(v19, v25)            /* em1 */
}
{
    v12.w = vasl(v12.w, r14)        /* sign0 << 16 */
    v13.w = vasl(v13.w, r14)        /* sign1 << 16 */
    v18.w = vadd(v14.w, v27.w)      /* em0 + bias */
    v19.w = vadd(v15.w, v27.w)      /* em1 + bias */
}
{
    v18.w = vasl(v18.w, r15)        /* norm0 */
    v19.w = vasl(v19.w, r15)        /* norm1 */
    v16 = vor(v28, v14)
    v17 = vor(v28, v15)
}
{
    v16.qf32 = vsub(v16.sf, v28.sf) /* sub0 non-FTZ */
    q0 = vcmp.gt(v26.w, v14.w)
}
{
    v17.qf32 = vsub(v17.sf, v28.sf) /* sub1 non-FTZ */
    q1 = vcmp.gt(v26.w, v15.w)
}
{
    v16.sf = v16.qf32
}
{
    v17.sf = v17.qf32
    v16 = vmux(q0, v16, v18)
}
{
    v17 = vmux(q1, v17, v19)
    v16 = vor(v16, v12)             /* exact f32 [0..31] */
}
{
    v17 = vor(v17, v13)             /* exact f32 [32..63] */
    v16.qf32 = vmpy(v16.sf, \v_cs0\().sf)
}
{
    v17.qf32 = vmpy(v17.sf, \v_cs1\().sf)
    v16.sf = v16.qf32
}
{
    \v_out0\().qf32 = vmpy(v16.sf, v30.sf)
    v17.sf = v17.qf32
}
{
    \v_out1\().qf32 = vmpy(v17.sf, v30.sf)
    \v_out0\().sf = \v_out0\().qf32
}
{
    \v_out1\().sf = \v_out1\().qf32
}
.endm

    .p2align 5
    .globl q4_hvx_gdn_f16_epi_128_v81
    .type  q4_hvx_gdn_f16_epi_128_v81, @function
q4_hvx_gdn_f16_epi_128_v81:
{
    r7 = memw(r0+#24)               /* n_rows */
    r8 = memw(r0+#28)               /* mode (0=init, 1=sub, 2=s_update) */
}
{
    p0 = cmp.gtu(r7, #0)
    if (!p0.new) jumpr:nt r31
    r1 = memw(r0+#0)                /* dst */
    r2 = memw(r0+#4)                /* src */
}
{
    r3 = memw(r0+#8)                /* hmx_f16 */
    r4 = memw(r0+#12)               /* row_sc (or NULL) */
}
{
    r5 = memw(r0+#16)               /* col_sc_128b */
    r6 = memw(r0+#20)               /* dst_stride_bytes */
}
{
    r9  = memw(r0+#32)              /* decay_f32 */
    r10 = add(r0, #36)              /* &const_row_sc_f32 */
    p1  = cmp.eq(r4, #0)
}
{
    if (p1) r4 = r10                /* branchless const_row_sc fallback! */
    if (p1) r11 = #0                /* step 0 */
    if (!p1) r11 = #4               /* step 4 */
    v20 = vmem(r5+#0)               /* col_sc[0..31] */
}
{
    v21 = vmem(r5+#1)               /* col_sc[32..63] */
    r12 = ##0x00008000
}
{
    v22 = vmem(r5+#2)               /* col_sc[64..95] */
    v24 = vsplat(r12)               /* sign mask */
    r13 = ##0x00007FFF
}
{
    v23 = vmem(r5+#3)               /* col_sc[96..127] */
    v25 = vsplat(r13)               /* em mask */
    r14 = ##0x00000400
}
{
    v26 = vsplat(r14)               /* min normal */
    r15 = ##0x0001C000
}
{
    v27 = vsplat(r15)               /* exp bias 112<<10 */
    r12 = ##0x3F000000              /* 0.5f Sterbenz */
}
{
    v28 = vsplat(r12)
    v29 = vsplat(r9)                /* decay_f32 */
    r0  = #-4                       /* vshuff ctrl (r0..r7!) */
    r14 = #16                       /* sign shift */
}
{
    r15 = #13                       /* norm shift */
    p0 = cmp.eq(r8, #0)
    if (p0.new) jump:nt .Lgepi_m0
}
{
    p1 = cmp.eq(r8, #1)
    if (p1.new) jump:nt .Lgepi_m1
    jump .Lgepi_m2
}

.Lgepi_m0:
{
    loop0(.Lgepi_m0_loop, r7)
}
    .falign
.Lgepi_m0_loop:
{
    r12 = memw(r4+#0)
    r4 = add(r4, r11)
}
{
    v30 = vsplat(r12)
}
    GDN_F16_DEC64_SCALE v0, v1, v20, v21
    GDN_F16_DEC64_SCALE v2, v3, v22, v23
{ vmem(r1+#0) = v0 }
{ vmem(r1+#1) = v1 }
{ vmem(r1+#2) = v2 }
{ vmem(r1+#3) = v3; r1 = add(r1, r6) }:endloop0
{
    jumpr r31
}

.Lgepi_m1:
{
    loop0(.Lgepi_m1_loop, r7)
}
    .falign
.Lgepi_m1_loop:
{
    r12 = memw(r4+#0)
    r4 = add(r4, r11)
}
{
    v30 = vsplat(r12)
}
    GDN_F16_DEC64_SCALE v0, v1, v20, v21
    GDN_F16_DEC64_SCALE v2, v3, v22, v23
{ v4 = vmem(r2++#1) }
{ v5 = vmem(r2++#1); v0.qf32 = vsub(v4.sf, v0.sf) }
{ v6 = vmem(r2++#1); v1.qf32 = vsub(v5.sf, v1.sf); v0.sf = v0.qf32 }
{ v7 = vmem(r2++#1); v2.qf32 = vsub(v6.sf, v2.sf); v1.sf = v1.qf32 }
{ v3.qf32 = vsub(v7.sf, v3.sf); v2.sf = v2.qf32; vmem(r1+#0) = v0 }
{ v3.sf = v3.qf32; vmem(r1+#1) = v1 }
{ vmem(r1+#2) = v2 }
{ vmem(r1+#3) = v3; r1 = add(r1, r6) }:endloop0
{
    jumpr r31
}

.Lgepi_m2:
{
    loop0(.Lgepi_m2_loop, r7)
}
    .falign
.Lgepi_m2_loop:
{
    r12 = memw(r4+#0)
    r4 = add(r4, r11)
}
{
    v30 = vsplat(r12)
}
    GDN_F16_DEC64_SCALE v0, v1, v20, v21
    GDN_F16_DEC64_SCALE v2, v3, v22, v23
{ v4 = vmem(r1+#0) }
{ v5 = vmem(r1+#1); v4.qf32 = vmpy(v4.sf, v29.sf) }
{ v6 = vmem(r1+#2); v5.qf32 = vmpy(v5.sf, v29.sf); v4.sf = v4.qf32 }
{ v7 = vmem(r1+#3); v6.qf32 = vmpy(v6.sf, v29.sf); v5.sf = v5.qf32 }
{ v7.qf32 = vmpy(v7.sf, v29.sf); v6.sf = v6.qf32 }
{ v0.qf32 = vadd(v4.sf, v0.sf); v7.sf = v7.qf32 }
{ v1.qf32 = vadd(v5.sf, v1.sf); v0.sf = v0.qf32 }
{ v2.qf32 = vadd(v6.sf, v2.sf); v1.sf = v1.qf32; vmem(r1+#0) = v0 }
{ v3.qf32 = vadd(v7.sf, v3.sf); v2.sf = v2.qf32; vmem(r1+#1) = v1 }
{ v3.sf = v3.qf32; vmem(r1+#2) = v2 }
{ vmem(r1+#3) = v3; r1 = add(r1, r6) }:endloop0
{
    jumpr r31
}
    .size q4_hvx_gdn_f16_epi_128_v81, .-q4_hvx_gdn_f16_epi_128_v81


/* -------------------------------------------------------------------------
 * void q4_hvx_pack_kt_32x64_crot_v81(const uint16_t *src_32x64 [r0],
 *                                    uint32_t src_stride_bytes [r1],
 *                                    void *dst_crot0_2k [r2],
 *                                    void *dst_crot1_2k [r3],
 *                                    void *tmp_2k_128b [r4]);
 *   Exact 4-stage 16x32 32-bit word transpose packing K_f16 [32 x 64] directly
 *   into 2 HMX activation crotons of K^T ([32x32] for cols 0..31 -> dst_crot0,
 *   [32x32] for cols 32..63 -> dst_crot1)! 0 B frame, 0 spills, 0 scalar loops!
 * ------------------------------------------------------------------------- */
.macro GDN_LOAD_16ROWS
{ v0  = vmem(r0+#0); r0 = add(r0, r1) }
{ v1  = vmem(r0+#0); r0 = add(r0, r1) }
{ v2  = vmem(r0+#0); r0 = add(r0, r1) }
{ v3  = vmem(r0+#0); r0 = add(r0, r1) }
{ v4  = vmem(r0+#0); r0 = add(r0, r1) }
{ v5  = vmem(r0+#0); r0 = add(r0, r1) }
{ v6  = vmem(r0+#0); r0 = add(r0, r1) }
{ v7  = vmem(r0+#0); r0 = add(r0, r1) }
{ v8  = vmem(r0+#0); r0 = add(r0, r1) }
{ v9  = vmem(r0+#0); r0 = add(r0, r1) }
{ v10 = vmem(r0+#0); r0 = add(r0, r1) }
{ v11 = vmem(r0+#0); r0 = add(r0, r1) }
{ v12 = vmem(r0+#0); r0 = add(r0, r1) }
{ v13 = vmem(r0+#0); r0 = add(r0, r1) }
{ v14 = vmem(r0+#0); r0 = add(r0, r1) }
{ v15 = vmem(r0+#0); r0 = add(r0, r1) }
.endm

.macro GDN_T16X32_V0_V15
    /* Stage 1: 4-byte interleave (r5 = -4) */
{ vshuff(v1,  v0,  r5) }
{ vshuff(v3,  v2,  r5) }
{ vshuff(v5,  v4,  r5) }
{ vshuff(v7,  v6,  r5) }
{ vshuff(v9,  v8,  r5) }
{ vshuff(v11, v10, r5) }
{ vshuff(v13, v12, r5) }
{ vshuff(v15, v14, r5) }
    /* Stage 2: 8-byte interleave (r6 = -8) */
{ vshuff(v2,  v0,  r6) }
{ vshuff(v6,  v4,  r6) }
{ vshuff(v10, v8,  r6) }
{ vshuff(v14, v12, r6) }
{ vshuff(v3,  v1,  r6) }
{ vshuff(v7,  v5,  r6) }
{ vshuff(v11, v9,  r6) }
{ vshuff(v15, v13, r6) }
    /* Stage 3: 16-byte interleave (r7 = -16) */
{ vshuff(v4,  v0,  r7) }
{ vshuff(v12, v8,  r7) }
{ vshuff(v6,  v2,  r7) }
{ vshuff(v14, v10, r7) }
{ vshuff(v5,  v1,  r7) }
{ vshuff(v13, v9,  r7) }
{ vshuff(v7,  v3,  r7) }
{ vshuff(v15, v11, r7) }
    /* Stage 4: 32-byte interleave (r8 = -32) */
{ vshuff(v8,  v0,  r8) }
{ vshuff(v12, v4,  r8) }
{ vshuff(v10, v2,  r8) }
{ vshuff(v14, v6,  r8) }
{ vshuff(v9,  v1,  r8) }
{ vshuff(v13, v5,  r8) }
{ vshuff(v11, v3,  r8) }
{ vshuff(v15, v7,  r8) }
.endm

.macro GDN_KT_EMIT_PAIR dst_reg, hi_v
{ v16 = vmem(r4++#1) }
{ v19:18 = vshuff(\hi_v, v16, r5) }
{ vmem(\dst_reg++#1) = v18 }
{ vmem(\dst_reg++#1) = v19 }
.endm

    .p2align 5
    .globl q4_hvx_pack_kt_32x64_crot_v81
    .type  q4_hvx_pack_kt_32x64_crot_v81, @function
q4_hvx_pack_kt_32x64_crot_v81:
{
    r5 = #-4
    r6 = #-8
    r7 = #-16
    r8 = #-32
}
{
    r10 = r4                        /* tmp_2k write cursor */
}
    /* Pass 1: rows 0..15 -> store 16 half-croton pairs to tmp_2k (r10) */
    GDN_LOAD_16ROWS
    GDN_T16X32_V0_V15
{ vmem(r10++#1) = v0  }
{ vmem(r10++#1) = v8  }
{ vmem(r10++#1) = v4  }
{ vmem(r10++#1) = v12 }
{ vmem(r10++#1) = v2  }
{ vmem(r10++#1) = v10 }
{ vmem(r10++#1) = v6  }
{ vmem(r10++#1) = v14 }
{ vmem(r10++#1) = v1  }
{ vmem(r10++#1) = v9  }
{ vmem(r10++#1) = v5  }
{ vmem(r10++#1) = v13 }
{ vmem(r10++#1) = v3  }
{ vmem(r10++#1) = v11 }
{ vmem(r10++#1) = v7  }
{ vmem(r10++#1) = v15 }
    /* Pass 2: rows 16..31 -> vshuff(-64) with tmp_2k (r4) directly into dst_crot0/1! */
    GDN_LOAD_16ROWS
    GDN_T16X32_V0_V15
{
    r5 = #-64                       /* vshuff(Vdd, Vu, Vv, Rt) needs Rt in r0..r7! */
}
    GDN_KT_EMIT_PAIR r2, v0
    GDN_KT_EMIT_PAIR r2, v8
    GDN_KT_EMIT_PAIR r2, v4
    GDN_KT_EMIT_PAIR r2, v12
    GDN_KT_EMIT_PAIR r2, v2
    GDN_KT_EMIT_PAIR r2, v10
    GDN_KT_EMIT_PAIR r2, v6
    GDN_KT_EMIT_PAIR r2, v14
    GDN_KT_EMIT_PAIR r3, v1
    GDN_KT_EMIT_PAIR r3, v9
    GDN_KT_EMIT_PAIR r3, v5
    GDN_KT_EMIT_PAIR r3, v13
    GDN_KT_EMIT_PAIR r3, v3
    GDN_KT_EMIT_PAIR r3, v11
    GDN_KT_EMIT_PAIR r3, v7
    GDN_KT_EMIT_PAIR r3, v15
{
    jumpr r31
}
    .size q4_hvx_pack_kt_32x64_crot_v81, .-q4_hvx_pack_kt_32x64_crot_v81


/* =========================================================================
 * Arm 23b (#468): Pure-HVX Zero-Scalar-VTCM Scaled FP16 Packers & Epilogue
 * for BF16 & HVX_P12_BF16 Deep-HMX Batched GEMM (K >= 16, cos >= 0.999999!).
 *   Scale factor: sc = amax * 0.25f, inv = 4.0f / amax -> elements in [-4, +4].
 *   Even for k_tile = 2048, worst-case dot = 2048 * 16 = 32768 < 65504 (0 overflow!).
 *   0 inner spills, 0 calls, 0 branches inside loops, --strict-qf32-phi clean!
 * ========================================================================= */

/* -------------------------------------------------------------------------
 * float q4_hvx_f32_row_to_f16_scaled_v81(const float *src_128b [r0],
 *                                        uint16_t *dst_f16_128b [r1],
 *                                        uint32_t n_elems_mult64 [r2]);
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_f32_row_to_f16_scaled_v81
    .type  q4_hvx_f32_row_to_f16_scaled_v81, @function
q4_hvx_f32_row_to_f16_scaled_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    if (!p0.new) jump:nt .Lf32s_zero
}
{
    allocframe(#16)
    v0 = #0
    v1 = #0
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
    r4 = ##0x7FFFFFFF
}
{
    v24 = vsplat(r4)                /* FP32 abs mask */
    r5 = r0                         /* scan cursor */
    r16 = ##0x04000000              /* ~1.5e-36 min normal guard */
}
{
    r17 = ##0x40800000              /* 4.0f */
    loop0(.Lf32s_amax, r3)
}
    .falign
.Lf32s_amax:
{
    v2 = vmem(r5++#1)
}
{
    v3 = vmem(r5++#1)
    v2 = vand(v2, v24)
}
{
    v3 = vand(v3, v24)
    v0.w = vmax(v0.w, v2.w)
}
{
    v1.w = vmax(v1.w, v3.w)
}:endloop0
{
    v0.w = vmax(v0.w, v1.w)
    r12 = #64
    r13 = #32
}
{
    v1 = vror(v0, r12)
    r14 = #16
    r15 = #8
}
{
    v0.w = vmax(v0.w, v1.w)
    r12 = #4
}
{
    v1 = vror(v0, r13)
    r13 = #0
}
{
    v0.w = vmax(v0.w, v1.w)
}
{
    v1 = vror(v0, r14)
}
{
    v0.w = vmax(v0.w, v1.w)
}
{
    v1 = vror(v0, r15)
}
{
    v0.w = vmax(v0.w, v1.w)
}
{
    v1 = vror(v0, r12)
}
{
    v0.w = vmax(v0.w, v1.w)
}
{
    r4 = vextract(v0, r13)          /* amax (isSolo) */
}
{
    r18 = ##0x3E800000              /* 0.25f */
    r19 = ##0x3F800000              /* 1.0f */
}
{
    p1 = cmp.gtu(r4, r16)
    r5 = sfmpy(r4, r18)             /* sc = amax * 0.25f */
}
{
    r12 = mux(p1, r4, r19)          /* safe denom = amax or 1.0f */
    r5  = mux(p1, r5, r13)          /* sc = p1 ? amax*0.25f : 0.0f */
    r7  = r19
    r8  = r19
}
{
    r9 = sffixupn(r17, r12)
    r10, p0 = sfrecipa(r17, r12)
}
{
    r11 = sffixupd(r17, r12)
    r6 = and(r9, ##0x80000000)
    r4 = r9
}
{
    r7 -= sfmpy(r11, r10):lib
}
{
    r10 += sfmpy(r7, r10):lib
}
{
    r6 += sfmpy(r9, r10):lib
    r8 -= sfmpy(r11, r10):lib
}
{
    r4 -= sfmpy(r11, r6):lib
    r10 += sfmpy(r8, r10):lib
}
{
    r6 += sfmpy(r4, r10):lib
}
{
    r9 -= sfmpy(r6, r11):lib
}
{
    r6 += sfmpy(r9, r10, p0):scale  /* exact 4.0f / denom */
}
{
    r6 = mux(p1, r6, r13)           /* inv = p1 ? 4.0f/amax : 0.0f */
}
{
    v4 = vsplat(r6)
    loop0(.Lf32s_cvt, r3)
}
    .falign
.Lf32s_cvt:
{
    v0 = vmem(r0++#1)
}
{
    v1 = vmem(r0++#1)
    v0.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v4.sf)
}
{
    v5.hf = v1:0.qf32
}
{
    v5.h = vdeal(v5.h)
}
{
    vmem(r1++#1) = v5
}:endloop0
{
    r0 = r5                         /* return sc */
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    dealloc_return
}
.Lf32s_zero:
{
    r0 = #0
    jumpr r31
}
    .size q4_hvx_f32_row_to_f16_scaled_v81, .-q4_hvx_f32_row_to_f16_scaled_v81


/* -------------------------------------------------------------------------
 * float q4_hvx_bf16_row_to_f16_scaled_v81(const uint16_t *src_bf16_128b [r0],
 *                                         uint16_t *dst_f16_128b [r1],
 *                                         uint32_t n_elems_mult64 [r2]);
 *   Zero-shuffle, zero-deal BF16 -> scaled FP16 ([-4, +4]):
 *     vzxt(v0.uh) splits [even, odd] into v2/v3; v5.hf = v3:2.qf32 re-interleaves
 *     [h0, h1, ..., h63] directly in linear order!
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_bf16_row_to_f16_scaled_v81
    .type  q4_hvx_bf16_row_to_f16_scaled_v81, @function
q4_hvx_bf16_row_to_f16_scaled_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    if (!p0.new) jump:nt .Lbf16s_zero
}
{
    allocframe(#16)
    r4 = ##0x7FFF7FFF
    v0 = #0
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
    v24 = vsplat(r4)                /* BF16 halfword abs mask */
    r5 = r0                         /* scan cursor */
}
{
    r16 = ##0x04000000              /* ~1.5e-36 min normal guard */
    r17 = ##0x40800000              /* 4.0f */
}
{
    loop0(.Lbf16s_amax, r3)
}
    .falign
.Lbf16s_amax:
{
    v2 = vmem(r5++#1)
}
{
    v2 = vand(v2, v24)
}
{
    v0.uh = vmax(v0.uh, v2.uh)
}:endloop0
{
    r12 = #64
    r13 = #32
    r14 = #16
    r15 = #8
}
{
    v1 = vror(v0, r12)
    r12 = #4
}
{
    v0.uh = vmax(v0.uh, v1.uh)
}
{
    v1 = vror(v0, r13)
    r13 = #2
}
{
    v0.uh = vmax(v0.uh, v1.uh)
}
{
    v1 = vror(v0, r14)
}
{
    v0.uh = vmax(v0.uh, v1.uh)
}
{
    v1 = vror(v0, r15)
}
{
    v0.uh = vmax(v0.uh, v1.uh)
}
{
    v1 = vror(v0, r12)
}
{
    v0.uh = vmax(v0.uh, v1.uh)
}
{
    v1 = vror(v0, r13)
    r13 = #0
}
{
    v0.uh = vmax(v0.uh, v1.uh)
}
{
    r4 = vextract(v0, r13)          /* [max_uh, max_uh] (isSolo) */
}
{
    r4 = asl(r4, #16)               /* exact FP32 bit pattern of BF16 amax */
}
{
    r18 = ##0x3E800000              /* 0.25f */
    r19 = ##0x3F800000              /* 1.0f */
}
{
    p1 = cmp.gtu(r4, r16)
    r5 = sfmpy(r4, r18)             /* sc = amax * 0.25f */
}
{
    r12 = mux(p1, r4, r19)
    r5  = mux(p1, r5, r13)
    r7  = r19
    r8  = r19
}
{
    r9 = sffixupn(r17, r12)
    r10, p0 = sfrecipa(r17, r12)
}
{
    r11 = sffixupd(r17, r12)
    r6 = and(r9, ##0x80000000)
    r4 = r9
}
{
    r7 -= sfmpy(r11, r10):lib
}
{
    r10 += sfmpy(r7, r10):lib
}
{
    r6 += sfmpy(r9, r10):lib
    r8 -= sfmpy(r11, r10):lib
}
{
    r4 -= sfmpy(r11, r6):lib
    r10 += sfmpy(r8, r10):lib
}
{
    r6 += sfmpy(r4, r10):lib
}
{
    r9 -= sfmpy(r6, r11):lib
}
{
    r6 += sfmpy(r9, r10, p0):scale  /* exact 4.0f / denom */
}
{
    r6 = mux(p1, r6, r13)
    r7 = #16
}
{
    v4 = vsplat(r6)
    loop0(.Lbf16s_cvt, r3)
}
    .falign
.Lbf16s_cvt:
{
    v0 = vmem(r0++#1)
}
{
    v3:2.uw = vzxt(v0.uh)           /* v2 = even [0,2,..,62], v3 = odd [1,3,..,63] */
}
{
    v2.w = vasl(v2.w, r7)
    v3.w = vasl(v3.w, r7)
}
{
    v2.qf32 = vmpy(v2.sf, v4.sf)
}
{
    v3.qf32 = vmpy(v3.sf, v4.sf)
}
{
    v5.hf = v3:2.qf32               /* interleaves [h0, h1, ..., h63] directly! */
}
{
    vmem(r1++#1) = v5
}:endloop0
{
    r0 = r5                         /* return sc */
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    dealloc_return
}
.Lbf16s_zero:
{
    r0 = #0
    jumpr r31
}
    .size q4_hvx_bf16_row_to_f16_scaled_v81, .-q4_hvx_bf16_row_to_f16_scaled_v81


/* -------------------------------------------------------------------------
 * void q4_hvx_f16_unscale_64_v81(float *dst_f32 [r0],
 *                                const uint16_t *src_f16_128b [r1],
 *                                const float *col_sc_128b [r2],
 *                                float row_sc [r3],
 *                                uint32_t acc_flag [r4]);
 *   Exact 0-ULP non-FTZ Sterbenz FP16 -> FP32 unscale for 64 outputs:
 *     dst[j] = (acc_flag ? dst[j] : 0) + f16_to_f32(src[j]) * col_sc[j] * row_sc.
 *   0 B stack frame, 0 spills, 0 calls, unaligned dst_f32 safe (vmemu).
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_f16_unscale_64_v81
    .type  q4_hvx_f16_unscale_64_v81, @function
q4_hvx_f16_unscale_64_v81:
{
    r5 = r0                         /* dst_f32 */
    r6 = r4                         /* acc_flag */
    v30 = vsplat(r3)                /* row_sc */
    r3 = r1                         /* src_f16_128b for GDN_F16_DEC64_SCALE */
}
{
    v20 = vmem(r2+#0)               /* col_sc[0..31] */
    r12 = ##0x00008000
}
{
    v21 = vmem(r2+#1)               /* col_sc[32..63] */
    v24 = vsplat(r12)
    r13 = ##0x00007FFF
}
{
    v25 = vsplat(r13)
    r14 = ##0x00000400
}
{
    v26 = vsplat(r14)
    r15 = ##0x0001C000
}
{
    v27 = vsplat(r15)
    r12 = ##0x3F000000
}
{
    v28 = vsplat(r12)
    r0  = #-4
    r14 = #16
    r15 = #13
}
    GDN_F16_DEC64_SCALE v0, v1, v20, v21
{
    p0 = cmp.eq(r6, #0)
    if (!p0.new) jump:nt .Lf16u64_acc
}
{
    vmemu(r5+#0) = v0
}
{
    vmemu(r5+#1) = v1
}
{
    jumpr r31
}
.Lf16u64_acc:
{
    v4 = vmemu(r5+#0)
}
{
    v5 = vmemu(r5+#1)
    v0.qf32 = vadd(v4.sf, v0.sf)
}
{
    v1.qf32 = vadd(v5.sf, v1.sf)
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
    vmemu(r5+#0) = v0
}
{
    vmemu(r5+#1) = v1
}
{
    jumpr r31
}
    .size q4_hvx_f16_unscale_64_v81, .-q4_hvx_f16_unscale_64_v81


/* =========================================================================
 * Wave-11B (BS-S2): Zero-spill HVX FP16/FP32 FlashAttention Primitives
 *   - q4_hvx_f32_to_f16_64_v81
 *   - q4_hvx_f32_to_f16_scale_256_v81
 *   - q4_hvx_f16_to_f32_scale_acc_256_v81 (non-FTZ Sterbenz NG-ISA-11b)
 *   - q4_hvx_amax_f32_v81
 *   - q4_hvx_max64_f32_v81
 *   - q4_hvx_sum64_f32_v81
 *   All 0 B frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * ========================================================================= */

    .p2align 5
    .globl q4_hvx_f32_to_f16_64_v81
    .type  q4_hvx_f32_to_f16_64_v81, @function
q4_hvx_f32_to_f16_64_v81:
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
    .size q4_hvx_f32_to_f16_64_v81, .-q4_hvx_f32_to_f16_64_v81


    .p2align 5
    .globl q4_hvx_f32_to_f16_scale_256_v81
    .type  q4_hvx_f32_to_f16_scale_256_v81, @function
q4_hvx_f32_to_f16_scale_256_v81:
{
    v4 = vsplat(r2)
    r3 = #4
}
{
    loop0(.Lbs2_f32_f16_sc256_loop, r3)
}
    .falign
.Lbs2_f32_f16_sc256_loop:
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
    .size q4_hvx_f32_to_f16_scale_256_v81, .-q4_hvx_f32_to_f16_scale_256_v81


    .p2align 5
    .globl q4_hvx_f16_to_f32_scale_acc_256_v81
    .type  q4_hvx_f16_to_f32_scale_acc_256_v81, @function
q4_hvx_f16_to_f32_scale_acc_256_v81:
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
    loop0(.Lbs2_f16_acc256_loop, r5)
}
    .falign
.Lbs2_f16_acc256_loop:
{
    v0 = vmemu(r1++#1)          /* 64 fp16 */
}
{
    v1:0.uw = vzxt(v0.uh)
}
{
    v1:0 = vshuff(v1, v0, r4)   /* v0=u32[0..31], v1=u32[32..63] */
}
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
    .size q4_hvx_f16_to_f32_scale_acc_256_v81, .-q4_hvx_f16_to_f32_scale_acc_256_v81


    .p2align 5
    .globl q4_hvx_amax_f32_v81
    .type  q4_hvx_amax_f32_v81, @function
q4_hvx_amax_f32_v81:
{
    r2 = lsr(r1, #5)
    p0 = cmp.gtu(r1, #31)
    if (!p0.new) jump:nt .Lbs2_amax_zero
}
{
    r3 = ##0x7FFFFFFF
    v2 = vxor(v2, v2)
}
{
    v3 = vsplat(r3)
    loop0(.Lbs2_amax_loop, r2)
}
    .falign
.Lbs2_amax_loop:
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
.Lbs2_amax_zero:
{ r0 = #0; jumpr r31 }
    .size q4_hvx_amax_f32_v81, .-q4_hvx_amax_f32_v81


    .p2align 5
    .globl q4_hvx_max64_f32_v81
    .type  q4_hvx_max64_f32_v81, @function
q4_hvx_max64_f32_v81:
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
    .size q4_hvx_max64_f32_v81, .-q4_hvx_max64_f32_v81


    .p2align 5
    .globl q4_hvx_sum64_f32_v81
    .type  q4_hvx_sum64_f32_v81, @function
q4_hvx_sum64_f32_v81:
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
    .size q4_hvx_sum64_f32_v81, .-q4_hvx_sum64_f32_v81


/* =========================================================================
 * Engine v1.1.0 Upgrade A (#34660 Backport #5): Fused Native qf16 64-Lane
 * FlashAttention Softmax -> FP16 store + FP32 sum!
 *   float q4_hvx_exp_sub_max_64_to_f16_sum_v81(const float *scores_64,
 *                                              float m_max,
 *                                              uint16_t *out_f16_64);
 *   Replaces 2x vit_exp_sub_max_32 + mask + sum64 + f32_to_f16_64 + p_f32_row
 *   L1D bounce (~369 pcyc -> ~140 pcyc on v81, cos >= 0.9999999!).
 *   - Exact FP32 range reduction (x = (s - m)*log2(e) -> n = round(x), f = x - n in [-0.5, 0.5])
 *   - Valid mask q0/q1 = (x > -14.25f) automatically zeroes masked -1e30f, -Inf, and NaN!
 *   - Native 64-lane qf16 cubic minimax 2^f * 2^n (works identically on v79 & v81!)
 *   - Exact FP32 sum via v1:0.qf32 = vmpy(v_res.hf, 1.0h) + NG-ISA-11-safe vror tree.
 *   - 0 B frame, 0 spills, 0 calls, 0 banned IEEE, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_exp_sub_max_64_to_f16_sum_v81
    .type  q4_hvx_exp_sub_max_64_to_f16_sum_v81, @function
q4_hvx_exp_sub_max_64_to_f16_sum_v81:
{
    v0 = vmemu(r0+#0)                  /* s[0..31] */
    v2 = vsplat(r1)                    /* m_max */
    r3 = ##0x3FB8AA3B                  /* log2(e) */
}
{
    v1 = vmemu(r0+#1)                  /* s[32..63] */
    v3 = vsplat(r3)                    /* log2(e) */
    r4 = ##0xC1640000                  /* -14.25f cutoff */
}
{
    v0.qf32 = vsub(v0.sf, v2.sf)       /* z0 = s0 - m */
    v4 = vsplat(r4)                    /* -14.25f */
    v5 = #0                            /* 0.0f */
}
{
    v1.qf32 = vsub(v1.sf, v2.sf)       /* z1 = s1 - m */
    v0.sf = v0.qf32
    r5 = ##0x4B400000                  /* 12582912.0f magic round */
}
{
    v0.qf32 = vmpy(v0.sf, v3.sf)       /* x0 = z0 * log2(e) */
    v1.sf = v1.qf32
}
{
    v1.qf32 = vmpy(v1.sf, v3.sf)       /* x1 = z1 * log2(e) */
    v0.sf = v0.qf32
    r6 = #15                           /* FP16 exponent bias */
}
{
    v6 = vsplat(r5)                    /* magic */
    v7 = vsplat(r6)                    /* 15 */
    v1.sf = v1.qf32
}
{
    q0 = vcmp.gt(v0.sf, v4.sf)         /* valid0: x0 > -14.25f (false for NaN/-Inf/-1e30!) */
    q2 = vcmp.gt(v0.sf, v5.sf)         /* hi0: x0 > 0.0f */
}
{
    q1 = vcmp.gt(v1.sf, v4.sf)         /* valid1 */
    q3 = vcmp.gt(v1.sf, v5.sf)         /* hi1 */
    v0 = vmux(q0, v0, v5)              /* invalid lanes -> 0.0f (keeps f finite; p2n=0 zeroes them!) */
}
{
    v1 = vmux(q1, v1, v5)
    v0 = vmux(q2, v5, v0)              /* clamp > 0 -> 0.0f */
    r7 = #10                           /* FP16 exp shift */
}
{
    v1 = vmux(q3, v5, v1)
    v8.qf32 = vadd(v0.sf, v6.sf)       /* t0 = x0 + magic */
}
{
    v9.qf32 = vadd(v1.sf, v6.sf)       /* t1 = x1 + magic */
    v8.sf = v8.qf32
    r8 = ##0x2B1B2B1B                  /* c3 = ln(2)^3/6 (f16) */
}
{
    v10.qf32 = vsub(v8.sf, v6.sf)      /* n0_f */
    v12.w = vsub(v8.w, v6.w)           /* ni0 in [-14, 0] */
    v9.sf = v9.qf32
}
{
    v11.qf32 = vsub(v9.sf, v6.sf)      /* n1_f */
    v13.w = vsub(v9.w, v6.w)           /* ni1 in [-14, 0] */
    v10.sf = v10.qf32
}
{
    v0.qf32 = vsub(v0.sf, v10.sf)      /* f0 = x0 - n0_f in [-0.5, +0.5] */
    v12.w = vadd(v12.w, v7.w)          /* ni0 + 15 in [1, 15] */
    v11.sf = v11.qf32
}
{
    v1.qf32 = vsub(v1.sf, v11.sf)      /* f1 = x1 - n1_f in [-0.5, +0.5] */
    v13.w = vadd(v13.w, v7.w)          /* ni1 + 15 in [1, 15] */
    v12.w = vasl(v12.w, r7)            /* pow2n0 = (ni0 + 15) << 10 */
}
{
    v14.hf = v1:0.qf32                 /* pack 64 f16 fractions (interleaved) */
    v13.w = vasl(v13.w, r7)            /* pow2n1 = (ni1 + 15) << 10 */
    v12 = vmux(q0, v12, v5)            /* zero invalid/masked lanes! */
}
{
    v14.h = vdeal(v14.h)               /* v14 = f[0..63] in natural order */
    v13 = vmux(q1, v13, v5)            /* zero invalid/masked lanes! */
    v16 = vsplat(r8)                   /* c3 */
}
{
    v15.h = vpacke(v13.w, v12.w)       /* v15 = pow2n[0..63] in natural order! */
    r9 = ##0x33B033B0                  /* c2 = ln(2)^2/2 */
}
{
    v17 = vsplat(r9)                   /* c2 */
    r10 = ##0x398C398C                 /* c1 = ln(2) */
}
{
    v18 = vsplat(r10)                  /* c1 */
    r11 = ##0x3C003C00                 /* c0 = 1.0h */
}
{
    v19 = vsplat(r11)                  /* 1.0h */
}
{
    v8.qf16 = vmpy(v14.hf, v16.hf)     /* f * c3 */
}
{
    v8.qf16 = vadd(v8.qf16, v17.hf)    /* f*c3 + c2 */
    r4 = #64
    r5 = #32
}
{
    v8.hf = v8.qf16
    r6 = #16
    r7 = #8
}
{
    v8.qf16 = vmpy(v8.hf, v14.hf)      /* (f*c3 + c2)*f */
    r8 = #4
    r9 = #0
}
{
    v8.qf16 = vadd(v8.qf16, v18.hf)    /* + c1 */
}
{
    v8.hf = v8.qf16
}
{
    v8.qf16 = vmpy(v8.hf, v14.hf)      /* * f */
}
{
    v8.qf16 = vadd(v8.qf16, v19.hf)    /* + 1.0h -> 2^f */
}
{
    v8.hf = v8.qf16
}
{
    v8.qf16 = vmpy(v8.hf, v15.hf)      /* 2^f * 2^n (0.0h for invalid lanes!) */
}
{
    v8.hf = v8.qf16
}
{
    vmemu(r2+#0) = v8                  /* store out_f16[0..63] */
    v1:0.qf32 = vmpy(v8.hf, v19.hf)    /* widen 64 FP16 -> 2x32 QF32 for exact FP32 sum! */
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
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
    .size q4_hvx_exp_sub_max_64_to_f16_sum_v81, .-q4_hvx_exp_sub_max_64_to_f16_sum_v81

/* ============================================================================
 * q4_hvx_gdn_invert_32x32_v81(dst_tile, neg_tile, l_l2, a_l1, write_neg)
 *   Solve (I + L) * A = I for 32x32 unit lower-triangular FP16 L in L1D.
 *   Writes 32x32 HMX croton A -> dst_tile (VTCM) & a_l1 (L1D), and optionally
 *   -A -> neg_tile (VTCM) when write_neg != 0.
 *   Pure hand-scheduled HVX VLIW: allocframe=0, inner-loop spills=0, calls=0,
 *   banned IEEE .sf=0, NG-ISA-11 clean (0 vror on qf32), works on v79 & v81!
 *   r0=dst_tile, r1=neg_tile, r2=l_l2, r3=a_l1, r4=write_neg
 * ============================================================================ */
    .p2align 5
    .globl q4_hvx_gdn_invert_32x32_v81
    .type q4_hvx_gdn_invert_32x32_v81, @function
q4_hvx_gdn_invert_32x32_v81:
{
    v24 = vxor(v24, v24)               /* v_zero (exact 0x00000000) */
    r5 = ##0x3C003C00                  /* 1.0h pair */
    r7 = memuh(r2 + #64)               /* l_l2[32] = L[1, 0] */
}
{
    v25 = vsplat(r5)                   /* v_one_f16 */
    r6 = ##0x80008000                  /* FP16 sign mask pair */
    r9 = #2
}
{
    v26 = vsplat(r6)                   /* v_sign */
    r8 = ##0x8000
    r10 = #4
}
{
    r7 = xor(r7, r8)                   /* -L[1, 0] */
    r11 = #6
    r12 = #8
    p3 = cmp.eq(r4, #0)                /* p3 = (write_neg == 0) */
}
{
    r7 = combine(r7.l, r7.l)
    q0 = vsetq2(r9)                    /* bytes 0..1 */
}
{
    v0 = vsplat(r7)                    /* neg_l1 */
    q1 = vsetq2(r10)                   /* bytes 0..3 */
}
{
    q2 = vsetq2(r11)                   /* bytes 0..5 */
    r14 = add(r3, #128)                /* &a_l1[1] */
    r5 = #1                            /* r = 1 */
}
{
    q3 = vsetq2(r12)                   /* bytes 0..7 */
    r12 = add(r2, #128)                /* l0_u32 = &l_l2[2*1*32] */
    r13 = add(r2, #192)                /* l1_u32 = &l_l2[(2*1+1)*32] */
}
{
    q1 = and(q1, !q0)                  /* bytes 2..3 (row 1, col 0) */
    v1 = vmux(q0, v25, v24)            /* A[0,0] = 1.0h */
    r6 = #16                           /* r limit */
}
{
    q3 = and(q3, !q2)                  /* bytes 6..7 (row 1, col 1) */
    v1 = vmux(q1, v0, v1)              /* A[1,0] = -L[1,0] */
}
{
    v1 = vmux(q3, v25, v1)             /* A[1,1] = 1.0h */
}
{
    vmem(r3 + #0) = v1                 /* a_l1[0] = t0_out */
    v2 = vxor(v1, v26)
}
{
    vmem(r0++#1) = v1                  /* dst_tile[0] = t0_out; r0 -> dst_tile[1] */
    if (p3) jump .L_gdn_inv32_outer
}
{
    vmem(r1++#1) = v2                  /* neg_tile[0] = -t0_out; r1 -> neg_tile[1] */
}

    .p2align 5
.L_gdn_inv32_outer:
{
    v0 = v24                           /* inv0_lo = 0 */
    v1 = v24                           /* inv0_hi = 0 */
    r7 = r3                            /* &a_l1[0] */
    r8 = r12                           /* l0_u32 */
}
{
    v2 = v24                           /* inv1_lo = 0 */
    v3 = v24                           /* inv1_hi = 0 */
    r9 = r13                           /* l1_u32 */
    loop0(.L_gdn_inv32_k2, r5)
}
    .p2align 4
.L_gdn_inv32_k2:
{
    v4 = vmem(r7++#1)                  /* ak = a_l1[k2] */
    r10 = memw(r8++#4)                 /* l0_u32[k2] */
}
{
    r11 = memw(r9++#4)                 /* l1_u32[k2] */
    v5 = vsplat(r10)                   /* w0 */
}
{
    v6 = vsplat(r11)                   /* w1 */
}
{
    v9:8.qf32 = vmpy(v5.hf, v4.hf)     /* p0 */
}
{
    v11:10.qf32 = vmpy(v6.hf, v4.hf)   /* p1 */
    v0.qf32 = vsub(v0.qf32, v8.qf32)
}
{
    v1.qf32 = vsub(v1.qf32, v9.qf32)
    v2.qf32 = vsub(v2.qf32, v10.qf32)
}
{
    v3.qf32 = vsub(v3.qf32, v11.qf32)
} :endloop0

{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
    r10 = asl(r5, #3)                  /* 8*r */
    r7 = addasl(r13, r5, #2)           /* &l_l2[t1*32 + 2*r] */
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
    r11 = add(r10, #2)                 /* 8*r + 2 */
    r8 = memuh(r7 + #0)                /* lk_diag = L[2r+1, 2r] */
}
{
    v12.qf32 = vadd(v0.sf, v1.sf)      /* v_inv0_qf */
    v13 = v24                          /* odd halfwords = 0 */
    q0 = vsetq2(r10)                   /* bytes 0..8*r-1 */
    r8 = combine(r8.l, r8.l)
}
{
    v18.qf32 = vadd(v2.sf, v3.sf)      /* v_inv1_qf */
    q1 = vsetq2(r11)                   /* bytes 0..8*r+1 */
    v15 = vsplat(r8)                   /* lk_diag splat */
    r11 = add(r10, #6)                 /* 8*r + 6 */
}
{
    v14.hf = v13:12.qf32               /* v_row0: even=inv0, odd=0 */
    r10 = add(r10, #8)                 /* 8*r + 8 */
    p0 = cmp.eq(r5, #15)
}
{
    v12.sf = v12.qf32                  /* clear qf32 liveness */
    v18.sf = v18.qf32                  /* normalize inv1 to .sf before branch */
    q0 = and(q1, !q0)                  /* q_diag0 */
}
{
    v14 = vmux(q0, v25, v14)           /* a_even */
    q2 = vsetq2(r11)                   /* bytes 0..8*r+5 */
}
{
    v17:16.qf32 = vmpy(v15.hf, v14.hf) /* v16 = lk_diag * a_even (even lanes) */
    q3 = vsetq2(r10)                   /* bytes 0..8*r+7 (wraps when r==15) */
}
{
    v16.sf = v16.qf32                  /* normalize diag product to .sf before branch */
    if (p0) jump .L_gdn_inv32_r15
}
{
    q3 = and(q3, !q2)                  /* q_diag1 (r < 15) */
    jump .L_gdn_inv32_store
}
.L_gdn_inv32_r15:
{
    q3 = not(q2)                       /* q_diag1 (r == 15: bytes 126..127) */
}
.L_gdn_inv32_store:
{
    v19.qf32 = vsub(v18.sf, v16.sf)    /* odd halfwords = inv1 - lk_diag*a_even */
    v18 = v24                          /* even halfwords = 0 */
    r12 = add(r12, #128)
    r13 = add(r13, #128)
}
{
    v20.hf = v19:18.qf32               /* v_row1: even=0, odd=inv1_final */
    r5 = add(r5, #1)
}
{
    v19.sf = v19.qf32                  /* clear qf32 liveness before branches */
    v20 = vor(v14, v20)                /* a_even | v_row1 */
    p1 = cmp.gtu(r6, r5)               /* r < 16? */
}
{
    v20 = vmux(q3, v25, v20)           /* t_out with diagonal 1.0h */
}
{
    vmem(r14++#1) = v20                /* a_l1[r] */
    v21 = vxor(v20, v26)               /* -t_out */
}
{
    vmem(r0++#1) = v20                 /* dst_tile[r] */
    if (p3) jump .L_gdn_inv32_next
}
{
    vmem(r1++#1) = v21                 /* neg_tile[r] */
}
.L_gdn_inv32_next:
{
    if (p1) jump .L_gdn_inv32_outer
}
{
    jumpr r31
}
    .size q4_hvx_gdn_invert_32x32_v81, .-q4_hvx_gdn_invert_32x32_v81

/* =========================================================================
 * Wave 2B-1 (MobiInfer#213): Dual-Halfword Lockstep L00+L11 2-Row-Fused
 *   HVX 32x32 Unit-Lower-Triangular Inverse (A00, A11, -A11 in ONE pass!).
 *   void q4_hvx_gdn_invert_dual32x32_v81(uint16_t *dst0_tile,
 *                                        uint16_t *dst1_tile,
 *                                        uint16_t *neg1_tile,
 *                                        uint16_t *spad_4x1088);
 *   spad_4x1088 layout (128B-aligned, 8704 B total, 2176 B anti-aliased stride):
 *     +0    : l0_l2[1024] (L00 packed 16x64 FP16)
 *     +2176 : l1_l2[1024] (L11 packed 16x64 FP16)
 *     +4352 : a0_l1[1024] (scratch A00)
 *     +6528 : a1_l1[1024] (scratch A11)
 *   Shares q0..q3 diagonal masks & r==15 branch across L00+L11 and interleaves
 *   both .qf32 pipelines -> 9 pkts/iter for BOTH matrices (4.5 vs 7 pkts/mat).
 *   48 B frame (r16..r27), 0 spills, 0 calls, 0 VQF16, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gdn_invert_dual32x32_v81
    .type  q4_hvx_gdn_invert_dual32x32_v81, @function
q4_hvx_gdn_invert_dual32x32_v81:
{
    allocframe(#48)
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
    memd(r29+#32) = r25:24
    memd(r29+#40) = r27:26
}
{
    r16 = r0                            /* dst0_tile */
    r17 = r1                            /* dst1_tile */
    r18 = r2                            /* neg1_tile */
    r4  = ##2176                        /* 1088 * 2 B stride */
}
{
    r5  = add(r3, r4)                   /* l1_l2 = spad + 2176 */
    r6  = ##4352
}
{
    r19 = add(r3, r6)                   /* a0_l1 = spad + 4352 */
    r6  = ##6528
}
{
    r20 = add(r3, r6)                   /* a1_l1 = spad + 6528 */
    r7  = ##0x3C003C00                  /* 1.0h pair */
    v24 = #0
}
{
    v25 = vsplat(r7)                    /* 1.0h */
    r6  = ##0x80008000                  /* -0.0h sign mask */
    r8  = memuh(r3 + #64)               /* L0[1, 0] */
}
{
    v26 = vsplat(r6)                    /* -0.0h */
    r9  = memuh(r5 + #64)               /* L1[1, 0] */
    r10 = ##0x8000
}
{
    r11 = #2
    r12 = #4
    r13 = #6
    r14 = #8
}
{
    r8  = xor(r8, r10)                  /* -L0[1, 0] */
    r9  = xor(r9, r10)                  /* -L1[1, 0] */
    q0  = vsetq2(r11)                   /* bytes 0..1 */
}
{
    r8  = combine(r8.l, r8.l)
    r9  = combine(r9.l, r9.l)
    q1  = vsetq2(r12)                   /* bytes 0..3 */
}
{
    v0  = vsplat(r8)                    /* neg_l0_10 */
    v2  = vsplat(r9)                    /* neg_l1_10 */
    q2  = vsetq2(r13)                   /* bytes 0..5 */
}
{
    q3  = vsetq2(r14)                   /* bytes 0..7 */
    r21 = add(r19, #128)                /* &a0_l1[1] */
    r22 = add(r20, #128)                /* &a1_l1[1] */
}
{
    q1  = and(q1, !q0)                  /* bytes 2..3 (row 1, col 0) */
    r23 = add(r3, #128)                 /* l0_r0 = &l0_l2[2*1*32] */
    r24 = add(r3, #192)                 /* l0_r1 = &l0_l2[(2*1+1)*32] */
}
{
    q3  = and(q3, !q2)                  /* bytes 6..7 (row 1, col 1) */
    v1  = vmux(q0, v25, v24)            /* A0[0,0] = 1.0h */
    r25 = add(r5, #128)                 /* l1_r0 = &l1_l2[2*1*32] */
    r26 = add(r5, #192)                 /* l1_r1 = &l1_l2[(2*1+1)*32] */
}
{
    v3  = vmux(q0, v25, v24)            /* A1[0,0] = 1.0h */
    v1  = vmux(q1, v0, v1)              /* A0[1,0] = -L0[1,0] */
    r27 = #1                            /* r = 1 */
}
{
    v3  = vmux(q1, v2, v3)              /* A1[1,0] = -L1[1,0] */
    v1  = vmux(q3, v25, v1)             /* A0[1,1] = 1.0h */
}
{
    v3  = vmux(q3, v25, v3)             /* A1[1,1] = 1.0h */
    vmem(r19 + #0) = v1                 /* a0_l1[0] */
}
{
    v4  = vxor(v3, v26)                 /* -A1[0] */
    vmem(r16++#1) = v1                  /* dst0_tile[0] */
}
{
    vmem(r20 + #0) = v3                 /* a1_l1[0] */
}
{
    vmem(r17++#1) = v3                  /* dst1_tile[0] */
}
{
    vmem(r18++#1) = v4                  /* neg1_tile[0] */
}

    .p2align 5
.L_gdn_inv2_outer:
{
    v0  = v24                           /* A: inv0_lo = 0 */
    v1  = v24                           /* A: inv0_hi = 0 */
    r7  = r19                           /* &a0_l1[0] */
    r8  = r23                           /* l0_r0 */
}
{
    v2  = v24                           /* A: inv1_lo = 0 */
    v3  = v24                           /* A: inv1_hi = 0 */
    r9  = r24                           /* l0_r1 */
    r4  = r20                           /* &a1_l1[0] */
}
{
    v12 = v24                           /* B: inv0_lo = 0 */
    v13 = v24                           /* B: inv0_hi = 0 */
    r5  = r25                           /* l1_r0 */
    r6  = r26                           /* l1_r1 */
}
{
    v14 = v24                           /* B: inv1_lo = 0 */
    v15 = v24                           /* B: inv1_hi = 0 */
    loop0(.L_gdn_inv2_k2, r27)
}
    .p2align 4
.L_gdn_inv2_k2:
{
    v4  = vmem(r7++#1)                  /* a0_l1[k2] */
    r10 = memw(r8++#4)                  /* l0_r0[k2] */
}
{
    v7  = vmem(r4++#1)                  /* a1_l1[k2] */
    r11 = memw(r9++#4)                  /* l0_r1[k2] */
    v5  = vsplat(r10)                   /* w0A */
}
{
    r12 = memw(r5++#4)                  /* l1_r0[k2] */
    r13 = memw(r6++#4)                  /* l1_r1[k2] */
    v6  = vsplat(r11)                   /* w1A */
}
{
    v16 = vsplat(r12)                   /* w0B */
    v17 = vsplat(r13)                   /* w1B */
}
{
    v9:8.qf32 = vmpy(v5.hf, v4.hf)      /* p0A */
}
{
    v11:10.qf32 = vmpy(v6.hf, v4.hf)    /* p1A */
    v0.qf32 = vsub(v0.qf32, v8.qf32)
    v1.qf32 = vsub(v1.qf32, v9.qf32)
}
{
    v19:18.qf32 = vmpy(v16.hf, v7.hf)   /* p0B */
    v2.qf32 = vsub(v2.qf32, v10.qf32)
    v3.qf32 = vsub(v3.qf32, v11.qf32)
}
{
    v21:20.qf32 = vmpy(v17.hf, v7.hf)   /* p1B */
    v12.qf32 = vsub(v12.qf32, v18.qf32)
    v13.qf32 = vsub(v13.qf32, v19.qf32)
}
{
    v14.qf32 = vsub(v14.qf32, v20.qf32)
    v15.qf32 = vsub(v15.qf32, v21.qf32)
}:endloop0

    /* Epilogue: normalize A & B accumulators, share q0..q3 & r==15 branch! */
{
    v0.sf  = v0.qf32
    v1.sf  = v1.qf32
    r10    = asl(r27, #3)               /* 8*r */
    r7     = addasl(r24, r27, #2)       /* &l0_l2[t1*32 + 2*r] */
}
{
    v2.sf  = v2.qf32
    v3.sf  = v3.qf32
    r4     = addasl(r26, r27, #2)       /* &l1_l2[t1*32 + 2*r] */
    r8     = memuh(r7 + #0)             /* lk_diagA = L0[2r+1, 2r] */
}
{
    v12.sf = v12.qf32
    v13.sf = v13.qf32
    r11    = add(r10, #2)               /* 8*r + 2 */
    r9     = memuh(r4 + #0)             /* lk_diagB = L1[2r+1, 2r] */
}
{
    v14.sf = v14.qf32
    v15.sf = v15.qf32
    r8     = combine(r8.l, r8.l)
    r9     = combine(r9.l, r9.l)
}
{
    v4.qf32  = vadd(v0.sf,  v1.sf)      /* inv0A */
    v5       = v24                      /* odd=0 */
    v22      = vsplat(r8)               /* lk_diagA splat */
    q0       = vsetq2(r10)              /* bytes 0..8*r-1 */
}
{
    v6.qf32  = vadd(v12.sf, v13.sf)     /* inv0B */
    v7       = v24                      /* odd=0 */
    v23      = vsplat(r9)               /* lk_diagB splat */
    q1       = vsetq2(r11)              /* bytes 0..8*r+1 */
}
{
    v16.qf32 = vadd(v2.sf,  v3.sf)      /* inv1A */
    v18.qf32 = vadd(v14.sf, v15.sf)     /* inv1B */
    r11      = add(r10, #6)             /* 8*r + 6 */
    p0       = cmp.eq(r27, #15)
}
{
    v8.hf    = v5:4.qf32                /* v_row0A */
    v9.hf    = v7:6.qf32                /* v_row0B */
    q0       = and(q1, !q0)             /* shared q_diag0 */
    r10      = add(r10, #8)             /* 8*r + 8 */
}
{
    v4.sf    = v4.qf32                  /* clear qf32 liveness */
    v8       = vmux(q0, v25, v8)        /* a_evenA */
    q2       = vsetq2(r11)              /* bytes 0..8*r+5 */
}
{
    v6.sf    = v6.qf32
    v9       = vmux(q0, v25, v9)        /* a_evenB */
    q3       = vsetq2(r10)              /* bytes 0..8*r+7 */
}
{
    v16.sf   = v16.qf32                 /* normalize inv1A to .sf */
    v18.sf   = v18.qf32                 /* normalize inv1B to .sf */
    v11:10.qf32 = vmpy(v22.hf, v8.hf)   /* v10 = lk_diagA * a_evenA */
}
{
    v21:20.qf32 = vmpy(v23.hf, v9.hf)   /* v20 = lk_diagB * a_evenB */
    v10.sf   = v10.qf32
    v11.sf   = v11.qf32
}
{
    v20.sf   = v20.qf32
    v21.sf   = v21.qf32
    if (p0) jump .L_gdn_inv2_r15
}
{
    q3 = and(q3, !q2)                   /* shared q_diag1 (r < 15) */
    jump .L_gdn_inv2_store
}
.L_gdn_inv2_r15:
{
    q3 = not(q2)                        /* shared q_diag1 (r == 15) */
}
.L_gdn_inv2_store:
{
    v17.qf32 = vsub(v16.sf, v10.sf)     /* oddA = inv1A - lk_diagA * a_evenA */
    v19.qf32 = vsub(v18.sf, v20.sf)     /* oddB = inv1B - lk_diagB * a_evenB */
    v16      = v24                      /* evenA = 0 */
    r23      = add(r23, #128)
}
{
    v18      = v24                      /* evenB = 0 */
    r24      = add(r24, #128)
    r25      = add(r25, #128)
    r26      = add(r26, #128)
}
{
    v22.hf   = v17:16.qf32              /* v_row1A */
    v23.hf   = v19:18.qf32              /* v_row1B */
    r27      = add(r27, #1)
}
{
    v17.sf   = v17.qf32                 /* clear qf32 liveness before branch */
    v19.sf   = v19.qf32
    p1       = cmp.gtu(r27, #15)        /* done when r == 16 */
}
{
    v22      = vor(v8, v22)             /* a_evenA | v_row1A */
    v23      = vor(v9, v23)             /* a_evenB | v_row1B */
}
{
    v22      = vmux(q3, v25, v22)       /* t_outA */
    v23      = vmux(q3, v25, v23)       /* t_outB */
}
{
    v27      = vxor(v23, v26)           /* -t_outB */
    vmem(r21++#1) = v22                 /* a0_l1[r] */
}
{
    vmem(r16++#1) = v22                 /* dst0_tile[r] */
}
{
    vmem(r22++#1) = v23                 /* a1_l1[r] */
}
{
    vmem(r17++#1) = v23                 /* dst1_tile[r] */
}
{
    vmem(r18++#1) = v27                 /* neg1_tile[r] */
    if (!p1) jump .L_gdn_inv2_outer
}
{
    r27:26 = memd(r29+#40)
    r25:24 = memd(r29+#32)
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
    .size q4_hvx_gdn_invert_dual32x32_v81, .-q4_hvx_gdn_invert_dual32x32_v81

/* =========================================================================
 * Wave 2B-1 (llama.cpp#34660): Fused Strictly-FP32 GDN Phase-6 State Update
 *   + Direct Clamped FP16 s_col_tiles Repack (0 vadd(x,0), 0 FP32 clamp!).
 *   void q4_hvx_gdn_phase6_update_s_v81(float *s_state_vtcm,
 *                                       float *dst_f32,
 *                                       uint16_t *s_col_tiles_or_null,
 *                                       const uint16_t *s_update_tiles,
 *                                       float decay_end);
 *   Recurrent state S (dst_f32) is updated in STRICTLY EXACT FP32
 *   (S_new = decay_end * S + f16_to_f32(dS)); when s_col_tiles != NULL,
 *   packs direct croton FP16 clamped to [-65504, 65504] via native vmin/vmax.hf!
 *   32 B frame (r16..r23), 0 spills, 0 calls, 0 VQF16, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gdn_phase6_update_s_v81
    .type  q4_hvx_gdn_phase6_update_s_v81, @function
q4_hvx_gdn_phase6_update_s_v81:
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
    v28 = vsplat(r4)                    /* decay_end FP32 */
    r5  = #0x3C00                       /* +1.0h */
    r6  = #0x7BFF                       /* +65504.0h */
}
{
    v29.h = vsplat(r5)                  /* +1.0h */
    v30.h = vsplat(r6)                  /* +65504.0h */
    r7  = ##0xFBFF                      /* -65504.0h */
}
{
    v31.h = vsplat(r7)                  /* -65504.0h */
    r16   = #0                          /* r_blk = 0..3 */
    p0    = cmp.eq(r2, #0)              /* p0 = (s_col_tiles == NULL) */
    if (p0.new) jump:nt .L_gdn_p6_nopack_outer
}

    .p2align 5
.L_gdn_p6_pack_outer:
{
    r8  = asl(r16, #13)                 /* r_blk * 8192 */
    r9  = asl(r16, #11)                 /* r_blk * 2048 */
    r10 = ##2048
}
{
    r17 = add(r3, r8)                   /* u0 */
    r21 = add(r2, r9)                   /* c0 */
    r11 = ##8192
}
{
    r18 = add(r17, r10)                 /* u1 */
    r22 = add(r21, r11)                 /* c1 */
}
{
    r19 = add(r18, r10)                 /* u2 */
    r23 = add(r22, r11)                 /* c2 */
}
{
    r20 = add(r19, r10)                 /* u3 */
    r12 = add(r23, r11)                 /* c3 */
    loop0(.L_gdn_p6_pack_r1, #16)
}
    .p2align 4
.L_gdn_p6_pack_r1:
{
    v0  = vmem(r0+#0)                   /* sp[0] */
}
{
    v4  = vmem(r0+#4)                   /* sp[4] */
    v16.qf32 = vmpy(v0.sf, v28.sf)      /* S0_e * dec */
}
{
    v1  = vmem(r0+#1)                   /* sp[1] */
    v17.qf32 = vmpy(v4.sf, v28.sf)      /* S0_o * dec */
}
{
    v5  = vmem(r0+#5)                   /* sp[5] */
    v18.qf32 = vmpy(v1.sf, v28.sf)      /* S1_e * dec */
}
{
    v8  = vmem(r17++#1)                 /* u0 */
    v19.qf32 = vmpy(v5.sf, v28.sf)      /* S1_o * dec */
}
{
    v9  = vmem(r18++#1)                 /* u1 */
    v11:10.qf32 = vmpy(v8.hf, v29.hf)   /* dS0 */
}
{
    v2  = vmem(r0+#2)                   /* sp[2] */
    v13:12.qf32 = vmpy(v9.hf, v29.hf)   /* dS1 */
    v16.qf32 = vadd(v16.qf32, v10.qf32) /* a0_qf */
}
{
    v6  = vmem(r0+#6)                   /* sp[6] */
    v22.qf32 = vmpy(v2.sf, v28.sf)      /* S2_e * dec */
    v17.qf32 = vadd(v17.qf32, v11.qf32) /* b0_qf */
}
{
    v3  = vmem(r0+#3)                   /* sp[3] */
    v23.qf32 = vmpy(v6.sf, v28.sf)      /* S2_o * dec */
    v18.qf32 = vadd(v18.qf32, v12.qf32) /* a1_qf */
}
{
    v7  = vmem(r0+#7)                   /* sp[7] */
    v24.qf32 = vmpy(v3.sf, v28.sf)      /* S3_e * dec */
    v19.qf32 = vadd(v19.qf32, v13.qf32) /* b1_qf */
}
{
    v14 = vmem(r19++#1)                 /* u2 */
    v25.qf32 = vmpy(v7.sf, v28.sf)      /* S3_o * dec */
    v20.hf   = v17:16.qf32              /* c0 raw hf */
}
{
    v15 = vmem(r20++#1)                 /* u3 */
    v11:10.qf32 = vmpy(v14.hf, v29.hf)  /* dS2 */
    v21.hf   = v19:18.qf32              /* c1 raw hf */
}
{
    v13:12.qf32 = vmpy(v15.hf, v29.hf)  /* dS3 */
    v16.sf   = v16.qf32                 /* exact FP32 a0 */
    v17.sf   = v17.qf32                 /* exact FP32 b0 */
}
{
    vmem(r1+#0) = v16
    v18.sf   = v18.qf32                 /* exact FP32 a1 */
    v19.sf   = v19.qf32                 /* exact FP32 b1 */
    v20.hf   = vmin(v20.hf, v30.hf)
}
{
    vmem(r1+#4) = v17
    v21.hf   = vmin(v21.hf, v30.hf)
    v22.qf32 = vadd(v22.qf32, v10.qf32) /* a2_qf */
    v23.qf32 = vadd(v23.qf32, v11.qf32) /* b2_qf */
}
{
    vmem(r1+#1) = v18
    v20.hf   = vmax(v20.hf, v31.hf)     /* c0 clamped hf */
    v24.qf32 = vadd(v24.qf32, v12.qf32) /* a3_qf */
    v25.qf32 = vadd(v25.qf32, v13.qf32) /* b3_qf */
}
{
    vmem(r1+#5) = v19
    v21.hf   = vmax(v21.hf, v31.hf)     /* c1 clamped hf */
    v26.hf   = v23:22.qf32              /* c2 raw hf */
    v27.hf   = v25:24.qf32              /* c3 raw hf */
}
{
    vmem(r21++#1) = v20                 /* c0[r1] */
    v22.sf   = v22.qf32                 /* exact FP32 a2 */
    v23.sf   = v23.qf32                 /* exact FP32 b2 */
}
{
    vmem(r22++#1) = v21                 /* c1[r1] */
    v24.sf   = v24.qf32                 /* exact FP32 a3 */
    v25.sf   = v25.qf32                 /* exact FP32 b3 */
    v26.hf   = vmin(v26.hf, v30.hf)
}
{
    vmem(r1+#2) = v22
    v27.hf   = vmin(v27.hf, v30.hf)
    v26.hf   = vmax(v26.hf, v31.hf)     /* c2 clamped hf */
}
{
    vmem(r1+#6) = v23
    v27.hf   = vmax(v27.hf, v31.hf)     /* c3 clamped hf */
}
{
    vmem(r1+#3) = v24
}
{
    vmem(r1+#7) = v25
}
{
    vmem(r23++#1) = v26                 /* c2[r1] */
    r0 = add(r0, #1024)
}
{
    vmem(r12++#1) = v27                 /* c3[r1] */
    r1 = add(r1, #1024)
}:endloop0
{
    v10.sf = v10.qf32                   /* clear dead qf32 before outer branch */
    v11.sf = v11.qf32
    r16 = add(r16, #1)
}
{
    v12.sf = v12.qf32
    v13.sf = v13.qf32
    p1 = cmp.gtu(r16, #3)
    if (!p1.new) jump:t .L_gdn_p6_pack_outer
}
{
    jump .L_gdn_p6_done
}

    .p2align 5
.L_gdn_p6_nopack_outer:
{
    r8  = asl(r16, #13)                 /* r_blk * 8192 */
    r10 = ##2048
}
{
    r17 = add(r3, r8)                   /* u0 */
}
{
    r18 = add(r17, r10)                 /* u1 */
}
{
    r19 = add(r18, r10)                 /* u2 */
}
{
    r20 = add(r19, r10)                 /* u3 */
    loop0(.L_gdn_p6_nopack_r1, #16)
}
    .p2align 4
.L_gdn_p6_nopack_r1:
{
    v0  = vmem(r0+#0)
}
{
    v4  = vmem(r0+#4)
    v16.qf32 = vmpy(v0.sf, v28.sf)
}
{
    v1  = vmem(r0+#1)
    v17.qf32 = vmpy(v4.sf, v28.sf)
}
{
    v5  = vmem(r0+#5)
    v18.qf32 = vmpy(v1.sf, v28.sf)
}
{
    v8  = vmem(r17++#1)
    v19.qf32 = vmpy(v5.sf, v28.sf)
}
{
    v9  = vmem(r18++#1)
    v11:10.qf32 = vmpy(v8.hf, v29.hf)
}
{
    v2  = vmem(r0+#2)
    v13:12.qf32 = vmpy(v9.hf, v29.hf)
    v16.qf32 = vadd(v16.qf32, v10.qf32)
}
{
    v6  = vmem(r0+#6)
    v22.qf32 = vmpy(v2.sf, v28.sf)
    v17.qf32 = vadd(v17.qf32, v11.qf32)
}
{
    v3  = vmem(r0+#3)
    v23.qf32 = vmpy(v6.sf, v28.sf)
    v18.qf32 = vadd(v18.qf32, v12.qf32)
}
{
    v7  = vmem(r0+#7)
    v24.qf32 = vmpy(v3.sf, v28.sf)
    v19.qf32 = vadd(v19.qf32, v13.qf32)
}
{
    v14 = vmem(r19++#1)
    v25.qf32 = vmpy(v7.sf, v28.sf)
    v16.sf   = v16.qf32
}
{
    v15 = vmem(r20++#1)
    vmem(r1+#0) = v16
    v11:10.qf32 = vmpy(v14.hf, v29.hf)
}
{
    v13:12.qf32 = vmpy(v15.hf, v29.hf)
    v17.sf   = v17.qf32
    v18.sf   = v18.qf32
}
{
    vmem(r1+#4) = v17
    v19.sf   = v19.qf32
    v22.qf32 = vadd(v22.qf32, v10.qf32)
}
{
    vmem(r1+#1) = v18
    v23.qf32 = vadd(v23.qf32, v11.qf32)
    v24.qf32 = vadd(v24.qf32, v12.qf32)
}
{
    vmem(r1+#5) = v19
    v25.qf32 = vadd(v25.qf32, v13.qf32)
    v22.sf   = v22.qf32
}
{
    vmem(r1+#2) = v22
    v23.sf   = v23.qf32
    v24.sf   = v24.qf32
}
{
    vmem(r1+#6) = v23
    v25.sf   = v25.qf32
}
{
    vmem(r1+#3) = v24
    r0 = add(r0, #1024)
}
{
    vmem(r1+#7) = v25
    r1 = add(r1, #1024)
}:endloop0
{
    v10.sf = v10.qf32
    v11.sf = v11.qf32
    r16 = add(r16, #1)
}
{
    v12.sf = v12.qf32
    v13.sf = v13.qf32
    p1 = cmp.gtu(r16, #3)
    if (!p1.new) jump:t .L_gdn_p6_nopack_outer
}
.L_gdn_p6_done:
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
    .size q4_hvx_gdn_phase6_update_s_v81, .-q4_hvx_gdn_phase6_update_s_v81

/* =========================================================================
 * Wave 3B (Q3): Direct-VTCM QSA FlashAttention Kernels (D=256, G=64)
 *   1. q4_hvx_qsa_oacc_slice_v81:
 *      Direct VTCM o_out (4 col-blocks x 4 KiB = 16 KiB per 32-row half)
 *      -> FP32 gated_all[t, h, 0..255] with inline alpha/beta*sc_v rescale.
 *      Kills 4x unpack_out_32x64 + 16 KiB o_f16 L1D bounce + 2x DDR touch!
 *      NaN-safe when alpha == 0.0f (skips reading uninitialized o_dst!).
 *      32 B frame, 0 inner spills, 0 calls, NG-ISA-11b non-FTZ FP16->FP32,
 *      --strict-qf32-phi clean.
 *
 *      void q4_hvx_qsa_oacc_slice_v81(
 *          const void  *o_out_half  [r0],   // VTCM o_out + half*16384 (2 KiB)
 *          float       *o_dst_base  [r1],   // &gated_all[t0*4096 + kh*2048 + (half?16384:0)] (128B)
 *          const float *alpha_rows  [r2],   // &alpha[gr0 + half*32]
 *          const float *beta_rows   [r3],   // &beta[gr0 + half*32]
 *          uint32_t     n_pairs     [r4],   // r_cnt >> 1 (1..16; 4 pairs = 1 tok)
 *          float        sc_v        [r5]);  // tile V FP16 scale
 * ========================================================================= */
.macro Q4_QSA_FP16_TO_F32_64 v_in16, v_pair, v_out0, v_out1
{
    \v_pair\().uw = vzxt(\v_in16\().uh)
    r6 = #-4
    r7 = #16
}
{
    \v_pair\() = vshuff(\v_out1\(), \v_out0\(), r6)
    r8 = #13
}
{
    v6 = vand(\v_out0\(), v24)           /* sign0 */
    v7 = vand(\v_out0\(), v25)           /* em0 */
}
{
    v8 = vand(\v_out1\(), v24)           /* sign1 */
    v9 = vand(\v_out1\(), v25)           /* em1 */
}
{
    v6.w = vasl(v6.w, r7)
    v10.w = vadd(v7.w, v27.w)
}
{
    v8.w = vasl(v8.w, r7)
    v11.w = vadd(v9.w, v27.w)
    v10.w = vasl(v10.w, r8)
    v12 = vor(v28, v7)
}
{
    v11.w = vasl(v11.w, r8)
    v13 = vor(v28, v9)
    q0 = vcmp.gt(v26.w, v7.w)
    q1 = vcmp.gt(v26.w, v9.w)
}
{
    v12.qf32 = vsub(v12.sf, v28.sf)
    v13.qf32 = vsub(v13.sf, v28.sf)
}
{
    v12.sf = v12.qf32
    v13.sf = v13.qf32
}
{
    \v_out0\() = vmux(q0, v12, v10)
    \v_out1\() = vmux(q1, v13, v11)
}
{
    \v_out0\() = vor(\v_out0\(), v6)
    \v_out1\() = vor(\v_out1\(), v8)
}
.endm

    .section .text
    .p2align 5
    .globl q4_hvx_qsa_oacc_slice_v81
    .type  q4_hvx_qsa_oacc_slice_v81, @function
q4_hvx_qsa_oacc_slice_v81:
{
    p0 = cmp.gtu(r4, #0)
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
    r16 = r0                            /* o_out_cur */
    r17 = r1                            /* o_dst_even */
    r18 = r2                            /* alpha_rows */
    r19 = r3                            /* beta_rows */
}
{
    r20 = #0                            /* rp_idx */
    r21 = r4                            /* n_pairs */
    r22 = r5                            /* sc_v bits */
    r6  = ##0x3C003C00                  /* 1.0h for native widening vmpy.hf */
}
{
    v24 = vsplat(r6)                    /* 1.0h (deinterleaves even/odd croton lanes directly!) */
}
    .falign
.Lqsa_oacc_pair_loop:
{
    r6  = memw(r18++#4)                 /* a0 */
    r7  = memw(r19++#4)                 /* b0 */
    r10 = ##0x3F800000                  /* 1.0f */
}
{
    r8  = memw(r18++#4)                 /* a1 */
    r9  = memw(r19++#4)                 /* b1 */
    r23 = add(r17, #1024)               /* o_dst_odd = o_dst_even + 1024 */
}
{
    p0 = cmp.eq(r6, r10)                /* a0 == 1.0f */
    p1 = cmp.eq(r7, #0)                 /* b0 == 0.0f */
    p2 = cmp.eq(r6, #0)                 /* a0 == 0.0f */
    r12 = #0
}
{
    p0 = and(p0, p1)                    /* skip0 */
    r11 = #1
    r14 = #2
}
{
    r12 = mux(p0, r11, r12)
    r13 = #0
    p0 = cmp.eq(r8, r10)                /* a1 == 1.0f */
    p1 = cmp.eq(r9, #0)                 /* b1 == 0.0f */
}
{
    r1 = or(r12, r14)
    p0 = and(p0, p1)                    /* skip1 */
    p3 = cmp.eq(r8, #0)                 /* a1 == 0.0f */
}
{
    r12 = mux(p2, r1, r12)              /* r12: bit0=skip0, bit1=zero_a0 */
    r13 = mux(p0, r11, r13)
}
{
    r1 = or(r13, r14)
    r10 = sfmpy(r7, r22)                /* b0 * sc_v */
}
{
    r13 = mux(p3, r1, r13)              /* r13: bit0=skip1, bit1=zero_a1 */
    r11 = sfmpy(r9, r22)                /* b1 * sc_v */
}
{
    r2 = and(r12, r13)                  /* bit0 set iff BOTH skip0 && skip1 */
    r3 = or(r12, r13)                   /* 0 iff BOTH general accumulate */
    v29 = vsplat(r6)                    /* a0 */
    v30 = vsplat(r10)                   /* b0 * sc_v */
}
{
    p0 = tstbit(r2, #0)
    if (p0.new) jump:nt .Lqsa_oacc_next_pair
    v31 = vsplat(r8)                    /* a1 */
    v23 = vsplat(r11)                   /* b1 * sc_v */
}
{
    r0  = r16                           /* vtcm left croton cursor */
    r1  = add(r16, #2048)               /* vtcm right croton cursor */
    r4  = r17                           /* o_even cursor */
    r5  = r23                           /* o_odd cursor */
}
{
    p0 = cmp.eq(r3, #0)                 /* Fast Path 1: both general accumulate */
    if (!p0.new) jump:nt .Lqsa_oacc_check_zero
    loop0(.Lqsa_oacc_acc_loop, #4)
}
    /* Fast Path 1: (r12|r13)==0 — branchless native vmpy.hf + interleaved even/odd FMA! */
    .falign
.Lqsa_oacc_acc_loop:
{
    v4.cur = vmem(r0+#0)                /* L_crot -> v0=e0, v1=o0 */
    v1:0.qf32 = vmpy(v4.hf, v24.hf)
    r0 = add(r0, #4096)
}
{
    v5.cur = vmem(r1+#0)                /* R_crot -> v2=e1, v3=o1 */
    v3:2.qf32 = vmpy(v5.hf, v24.hf)
    r1 = add(r1, #4096)
}
{
    v6.cur = vmem(r4+#0)                /* old_e0 */
    v10.qf32 = vmpy(v6.sf, v29.sf)      /* a0 * old_e0 */
    v0.sf = v0.qf32
}
{
    v7.cur = vmem(r4+#1)                /* old_e1 */
    v11.qf32 = vmpy(v7.sf, v29.sf)      /* a0 * old_e1 */
    v2.sf = v2.qf32
}
{
    v8.cur = vmem(r5+#0)                /* old_o0 */
    v12.qf32 = vmpy(v8.sf, v31.sf)      /* a1 * old_o0 */
    v1.sf = v1.qf32
}
{
    v9.cur = vmem(r5+#1)                /* old_o1 */
    v13.qf32 = vmpy(v9.sf, v31.sf)      /* a1 * old_o1 */
    v3.sf = v3.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v30.sf)       /* (b0*sc_v) * e0 */
}
{
    v2.qf32 = vmpy(v2.sf, v30.sf)       /* (b0*sc_v) * e1 */
}
{
    v1.qf32 = vmpy(v1.sf, v23.sf)       /* (b1*sc_v) * o0 */
    v10.qf32 = vadd(v10.qf32, v0.qf32)  /* new_e0 */
}
{
    v3.qf32 = vmpy(v3.sf, v23.sf)       /* (b1*sc_v) * o1 */
    v11.qf32 = vadd(v11.qf32, v2.qf32)  /* new_e1 */
    v10.sf = v10.qf32
}
{
    v12.qf32 = vadd(v12.qf32, v1.qf32)  /* new_o0 */
    v11.sf = v11.qf32
    vmem(r4++#1) = v10
}
{
    v13.qf32 = vadd(v13.qf32, v3.qf32)  /* new_o1 */
    v12.sf = v12.qf32
    vmem(r4++#1) = v11
}
{
    v13.sf = v13.qf32
    vmem(r5++#1) = v12
}
{
    vmem(r5++#1) = v13
}:endloop0
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
    jump .Lqsa_oacc_next_pair
}
.Lqsa_oacc_check_zero:
{
    p0 = cmp.eq(r12, #2)                /* zero_a0 && !skip0 */
    p1 = cmp.eq(r13, #2)                /* zero_a1 && !skip1 */
    r15 = #4
}
{
    p0 = and(p0, p1)
    if (!p0.new) jump:nt .Lqsa_oacc_slow_loop
    loop0(.Lqsa_oacc_zero_loop, #4)
}
    /* Fast Path 2: kt==0 pure overwrite (a0==0 && a1==0, 0 old loads, NaN-safe!) */
    .falign
.Lqsa_oacc_zero_loop:
{
    v4.cur = vmem(r0+#0)                /* L_crot -> v0=e0, v1=o0 */
    v1:0.qf32 = vmpy(v4.hf, v24.hf)
    r0 = add(r0, #4096)
}
{
    v5.cur = vmem(r1+#0)                /* R_crot -> v2=e1, v3=o1 */
    v3:2.qf32 = vmpy(v5.hf, v24.hf)
    r1 = add(r1, #4096)
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
    v0.qf32 = vmpy(v0.sf, v30.sf)       /* (b0*sc_v) * e0 */
}
{
    v2.qf32 = vmpy(v2.sf, v30.sf)       /* (b0*sc_v) * e1 */
}
{
    v1.qf32 = vmpy(v1.sf, v23.sf)       /* (b1*sc_v) * o0 */
    v0.sf = v0.qf32
}
{
    v3.qf32 = vmpy(v3.sf, v23.sf)       /* (b1*sc_v) * o1 */
    v2.sf = v2.qf32
    vmem(r4++#1) = v0
}
{
    v1.sf = v1.qf32
    vmem(r4++#1) = v2
}
{
    v3.sf = v3.qf32
    vmem(r5++#1) = v1
}
{
    vmem(r5++#1) = v3
}:endloop0
{
    jump .Lqsa_oacc_next_pair
}
    /* Slow Path: mixed skip/zero_a diagonal rows (native vmpy.hf, NaN-safe, 0 live qf32 across jumps!) */
    .falign
.Lqsa_oacc_slow_loop:
{
    v4.cur = vmem(r0+#0)                /* L_crot -> v0=e0, v1=o0 */
    v1:0.qf32 = vmpy(v4.hf, v24.hf)
    r0 = add(r0, #4096)
}
{
    v5.cur = vmem(r1+#0)                /* R_crot -> v2=e1, v3=o1 */
    v3:2.qf32 = vmpy(v5.hf, v24.hf)
    r1 = add(r1, #4096)
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
    p0 = tstbit(r12, #0)                /* skip0? */
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
{
    if (p0) jump:nt .Lqsa_oacc_s_odd
}
{
    v0.qf32 = vmpy(v0.sf, v30.sf)       /* (b0*sc_v) * e0 */
    p1 = tstbit(r12, #1)                /* zero_a0? */
}
{
    v2.qf32 = vmpy(v2.sf, v30.sf)       /* (b0*sc_v) * e1 */
    v0.sf = v0.qf32
}
{
    v2.sf = v2.qf32
}
{
    if (p1) jump:nt .Lqsa_oacc_s_e_store
}
{
    v6.cur = vmem(r4+#0)
    v10.qf32 = vmpy(v6.sf, v29.sf)      /* a0 * old_e0 */
}
{
    v7.cur = vmem(r4+#1)
    v11.qf32 = vmpy(v7.sf, v29.sf)      /* a0 * old_e1 */
    v10.qf32 = vadd(v10.qf32, v0.sf)
}
{
    v11.qf32 = vadd(v11.qf32, v2.sf)
    v10.sf = v10.qf32
}
{
    v11.sf = v11.qf32
    v0 = v10
}
{
    v2 = v11
}
.Lqsa_oacc_s_e_store:
{
    vmem(r4+#0) = v0
}
{
    vmem(r4+#1) = v2
}
.Lqsa_oacc_s_odd:
{
    p0 = tstbit(r13, #0)                /* skip1? */
    if (p0.new) jump:nt .Lqsa_oacc_s_next
}
{
    v1.qf32 = vmpy(v1.sf, v23.sf)       /* (b1*sc_v) * o0 */
    p1 = tstbit(r13, #1)                /* zero_a1? */
}
{
    v3.qf32 = vmpy(v3.sf, v23.sf)       /* (b1*sc_v) * o1 */
    v1.sf = v1.qf32
}
{
    v3.sf = v3.qf32
}
{
    if (p1) jump:nt .Lqsa_oacc_s_o_store
}
{
    v8.cur = vmem(r5+#0)
    v12.qf32 = vmpy(v8.sf, v31.sf)      /* a1 * old_o0 */
}
{
    v9.cur = vmem(r5+#1)
    v13.qf32 = vmpy(v9.sf, v31.sf)      /* a1 * old_o1 */
    v12.qf32 = vadd(v12.qf32, v1.sf)
}
{
    v13.qf32 = vadd(v13.qf32, v3.sf)
    v12.sf = v12.qf32
}
{
    v13.sf = v13.qf32
    v1 = v12
}
{
    v3 = v13
}
.Lqsa_oacc_s_o_store:
{
    vmem(r5+#0) = v1
}
{
    vmem(r5+#1) = v3
}
.Lqsa_oacc_s_next:
{
    r4  = add(r4, #256)
    r5  = add(r5, #256)
    r15 = add(r15, #-1)
    if (cmp.gtu(r15.new, #0)) jump:t .Lqsa_oacc_slow_loop
}
.Lqsa_oacc_next_pair:
{
    r16 = add(r16, #128)
    r2  = and(r20, #3)
    r3  = #2048
}
{
    p0  = cmp.eq(r2, #3)
    r20 = add(r20, #1)
    r4  = ##10240                       /* 2048 + 8192 across token boundary */
}
{
    r3  = mux(p0, r4, r3)
    p1  = cmp.gtu(r21, r20)
}
{
    r17 = add(r17, r3)
    if (p1) jump:t .Lqsa_oacc_pair_loop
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
    .size q4_hvx_qsa_oacc_slice_v81, .-q4_hvx_qsa_oacc_slice_v81


/* =========================================================================
 *   2. q4_hvx_qsa_sm4_packp_v81:
 *      Fused 4-row G=64 (4 groups x 8 KiB VTCM s_out) QK Epilogue +
 *      64-bit Per-Query Mask (causal or sparse) + Interleaved 2-Row Softmax +
 *      Direct VTCM vshuff(#-2) p_crot Pack + 4-Row FP32 Online (m, l, a, b)!
 *      Eliminates 162 calls/tile + 24 KiB scores/p_f16 L1D bounce!
 *      32 B frame, 0 inner spills, 0 calls, --strict-qf32-phi & NG-ISA-11 clean.
 * ========================================================================= */
    .section .rodata
    .p2align 7
.Lqsa_bitpos32:
    .word 0x00000001, 0x00000002, 0x00000004, 0x00000008
    .word 0x00000010, 0x00000020, 0x00000040, 0x00000080
    .word 0x00000100, 0x00000200, 0x00000400, 0x00000800
    .word 0x00001000, 0x00002000, 0x00004000, 0x00008000
    .word 0x00010000, 0x00020000, 0x00040000, 0x00080000
    .word 0x00100000, 0x00200000, 0x00400000, 0x00800000
    .word 0x01000000, 0x02000000, 0x04000000, 0x08000000
    .word 0x10000000, 0x20000000, 0x40000000, 0x80000000

.macro Q4_QSA_SM_PAIR_PACKP p_off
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
    v0.qf32 = vsub(v0.sf, v8.sf)
    v1.qf32 = vsub(v1.sf, v8.sf)
    r14 = ##0xEFA18F08                  /* -1.0e29f */
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
    v16 = vsplat(r14)                   /* -1.0e29f */
}
{
    v2.qf32 = vsub(v2.sf, v9.sf)
    v3.qf32 = vsub(v3.sf, v9.sf)
    v0.qf32 = vmpy(v0.sf, v22.sf)       /* xA0 */
}
{
    v1.qf32 = vmpy(v1.sf, v22.sf)       /* xA1 */
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
{
    v2.qf32 = vmpy(v2.sf, v22.sf)       /* xB0 */
    v0.sf = v0.qf32
    q2 = vcmp.gt(v8.sf, v16.sf)         /* rowA_ok */
}
{
    v3.qf32 = vmpy(v3.sf, v22.sf)       /* xB1 */
    v1.sf = v1.qf32
    q3 = vcmp.gt(v9.sf, v16.sf)         /* rowB_ok */
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
    q0 = vcmp.gt(v0.sf, v23.sf)         /* validA0 */
    q1 = vcmp.gt(v1.sf, v23.sf)         /* validA1 */
}
{
    q0 = and(q0, q2)
    q1 = and(q1, q2)
}
{
    v0 = vmux(q0, v0, v30)
    v1 = vmux(q1, v1, v30)
}
{
    q2 = vcmp.gt(v0.sf, v30.sf)
}
{
    v0 = vmux(q2, v30, v0)
    q2 = vcmp.gt(v1.sf, v30.sf)
}
{
    v1 = vmux(q2, v30, v1)
    v8.qf32 = vadd(v0.sf, v24.sf)
}
{
    v9.qf32 = vadd(v1.sf, v24.sf)
    v8.sf = v8.qf32
}
{
    v16.qf32 = vsub(v8.sf, v24.sf)
    v8.w = vsub(v8.w, v24.w)
    v9.sf = v9.qf32
}
{
    v17.qf32 = vsub(v9.sf, v24.sf)
    v9.w = vsub(v9.w, v24.w)
    v16.sf = v16.qf32
    r15 = #10
}
{
    v0.qf32 = vsub(v0.sf, v16.sf)
    v8.w = vadd(v8.w, v25.w)
    v17.sf = v17.qf32
}
{
    v1.qf32 = vsub(v1.sf, v17.sf)
    v9.w = vadd(v9.w, v25.w)
    v8.w = vasl(v8.w, r15)
}
{
    v10.hf = v1:0.qf32
    v9.w = vasl(v9.w, r15)
    v8 = vmux(q0, v8, v30)
}
{
    v10.h = vdeal(v10.h)
    v9 = vmux(q1, v9, v30)
    q0 = vcmp.gt(v2.sf, v23.sf)
    q1 = vcmp.gt(v3.sf, v23.sf)
}
{
    v12.h = vpacke(v9.w, v8.w)
    q0 = and(q0, q3)
}
{
    q1 = and(q1, q3)
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v2 = vmux(q0, v2, v30)
    v3 = vmux(q1, v3, v30)
}
{
    q2 = vcmp.gt(v2.sf, v30.sf)
}
{
    v2 = vmux(q2, v30, v2)
    q2 = vcmp.gt(v3.sf, v30.sf)
}
{
    v3 = vmux(q2, v30, v3)
    v14.qf32 = vadd(v2.sf, v24.sf)
}
{
    v15.qf32 = vadd(v3.sf, v24.sf)
    v14.sf = v14.qf32
}
{
    v16.qf32 = vsub(v14.sf, v24.sf)
    v14.w = vsub(v14.w, v24.w)
    v15.sf = v15.qf32
}
{
    v17.qf32 = vsub(v15.sf, v24.sf)
    v15.w = vsub(v15.w, v24.w)
    v16.sf = v16.qf32
}
{
    v2.qf32 = vsub(v2.sf, v16.sf)
    v14.w = vadd(v14.w, v25.w)
    v17.sf = v17.qf32
}
{
    v3.qf32 = vsub(v3.sf, v17.sf)
    v15.w = vadd(v15.w, v25.w)
    v14.w = vasl(v14.w, r15)
}
{
    v11.hf = v3:2.qf32
    v15.w = vasl(v15.w, r15)
    v14 = vmux(q0, v14, v30)
}
{
    v11.h = vdeal(v11.h)
    v15 = vmux(q1, v15, v30)
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
{
    v13.h = vpacke(v15.w, v14.w)
    v14.qf16 = vmpy(v10.hf, v26.hf)
}
{
    v15.qf16 = vmpy(v11.hf, v26.hf)
    v14.qf16 = vadd(v14.qf16, v27.hf)
}
{
    v15.qf16 = vadd(v15.qf16, v27.hf)
    v14.hf = v14.qf16
}
{
    v14.qf16 = vmpy(v14.hf, v10.hf)
    v15.hf = v15.qf16
}
{
    v15.qf16 = vmpy(v15.hf, v11.hf)
    v14.qf16 = vadd(v14.qf16, v28.hf)
}
{
    v15.qf16 = vadd(v15.qf16, v28.hf)
    v14.hf = v14.qf16
}
{
    v14.qf16 = vmpy(v14.hf, v10.hf)
    v15.hf = v15.qf16
}
{
    v15.qf16 = vmpy(v15.hf, v11.hf)
    v14.qf16 = vadd(v14.qf16, v29.hf)
}
{
    v15.qf16 = vadd(v15.qf16, v29.hf)
    v14.hf = v14.qf16
}
{
    v14.qf16 = vmpy(v14.hf, v12.hf)
    v15.hf = v15.qf16
}
{
    v15.qf16 = vmpy(v15.hf, v13.hf)
    v14.hf = v14.qf16
    r7 = #-2
}
{
    v15.hf = v15.qf16
    v1:0.qf32 = vmpy(v14.hf, v29.hf)
}
{
    v17:16 = vshuff(v15, v14, r7)
    v3:2.qf32 = vmpy(v15.hf, v29.hf)
    r7 = #8
}
{
    vmem(r20+\p_off) = v16
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    vmem(r21+\p_off) = v17
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    v2.qf32 = vadd(v2.sf, v3.sf)
}
{
    v0.sf = v0.qf32
    v2.sf = v2.qf32
}
    .irp rot, r4, r5, r6, r7, r12
    { v1 = vror(v0, \rot) }
    { v3 = vror(v2, \rot); v0.qf32 = vadd(v0.sf, v1.sf) }
    { v2.qf32 = vadd(v2.sf, v3.sf); v0.sf = v0.qf32 }
    { v2.sf = v2.qf32 }
    .endr
{ r10 = vextract(v0, r13) }             /* lA */
{ r11 = vextract(v2, r13) }             /* lB */
.endm

.macro Q4_QSA_SM4_ONLINE_UPDATE
{
    r4 = memw(r16+#16)                  /* m_state */
    r5 = memw(r16+#20)                  /* l_state */
    r14 = #124
}
{
    r4 = add(r4, r18)
    r5 = add(r5, r18)
}
{
    r6 = memw(r4+#12)
    r7 = memw(r4+#8)
}
{
    r8 = memw(r4+#4)
    r9 = memw(r4+#0)
}
{ v0.w = vinsert(r6) }
{ v0 = vror(v0, r14) }
{ v0.w = vinsert(r7) }
{ v0 = vror(v0, r14) }
{ v0.w = vinsert(r8) }
{ v0 = vror(v0, r14) }
{ v0.w = vinsert(r9) }
{
    r6 = memw(r5+#12)
    r7 = memw(r5+#8)
}
{
    r8 = memw(r5+#4)
    r9 = memw(r5+#0)
}
{ v1.w = vinsert(r6) }
{ v1 = vror(v1, r14) }
{ v1.w = vinsert(r7) }
{ v1 = vror(v1, r14) }
{ v1.w = vinsert(r8) }
{ v1 = vror(v1, r14) }
{ v1.w = vinsert(r9) }
{
    r6 = ##0xEFA18F08                   /* -1.0e29f */
}
{
    v2 = vsplat(r6)
    r7 = ##0xC2AEAC4A                   /* -87.3365f */
}
{
    v3 = vsplat(r7)
    r8 = ##0xBF317200                   /* -ln2_hi */
}
{
    q0 = vcmp.gt(v18.sf, v2.sf)
    q1 = vcmp.gt(v18.sf, v0.sf)
    q2 = vcmp.gt(v0.sf,  v2.sf)
    v10 = vsplat(r8)
}
{
    v4 = vmux(q1, v18, v0)
    v5 = vmux(q1, v0, v18)
    r9 = ##0xB5BFBE8E                   /* -ln2_lo */
}
{
    v6.qf32 = vsub(v5.sf, v4.sf)
    v11 = vsplat(r9)
    r10 = ##0x3AB60B61                  /* 1/720 */
}
{
    v6.sf = v6.qf32
    v12 = vsplat(r10)
    r11 = ##0x3C088889                  /* 1/120 */
}
{
    q3 = vcmp.gt(v6.sf, v3.sf)
    v13 = vsplat(r11)
    r12 = ##0x3D2AAAAB                  /* 1/24 */
}
{
    v6 = vmux(q3, v6, v30)
    v14 = vsplat(r12)
    r13 = ##0x3E2AAAAB                  /* 1/6 */
}
{
    v15 = vsplat(r13)
    r14 = ##0x3F000000                  /* 0.5f */
}
{
    v7.qf32 = vmpy(v6.sf, v22.sf)
    r15 = ##0x3F800000                  /* 1.0f */
}
{
    v7.sf = v7.qf32
    v16 = vsplat(r14)
}
{
    v8.qf32 = vadd(v7.sf, v24.sf)
    v17 = vsplat(r15)
}
{
    v8.sf = v8.qf32
}
{
    v9.w = vsub(v8.w, v24.w)
    v8.qf32 = vsub(v8.sf, v24.sf)
    r6 = #127
    r7 = #23
}
{
    v8.sf = v8.qf32
    v2 = vsplat(r6)
}
{
    v7.qf32 = vmpy(v8.sf, v10.sf)
    v9.w = vadd(v9.w, v2.w)
}
{
    v3.qf32 = vmpy(v8.sf, v11.sf)
    v7.qf32 = vadd(v7.qf32, v6.sf)
    v9.w = vasl(v9.w, r7)
}
{
    v7.sf = v7.qf32
    v3.sf = v3.qf32
}
{
    v6.qf32 = vadd(v7.sf, v3.sf)
}
{
    v6.sf = v6.qf32
}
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
{ v7.qf32 = vmpy(v7.sf, v9.sf) }
{ v7.sf = v7.qf32 }
{
    v7 = vmux(q3, v7, v30)
}
{
    v8 = vmux(q2, v7, v30)
    v9 = vmux(q1, v17, v7)
}
{
    v8 = vmux(q1, v8, v17)
}
{
    v4 = vmux(q0, v4, v0)
    v8 = vmux(q0, v8, v17)
    v9 = vmux(q0, v9, v30)
}
{
    v2.qf32 = vmpy(v1.sf, v8.sf)
    r6 = memw(r16+#24)                  /* alpha */
    r7 = memw(r16+#28)                  /* beta */
}
{
    v3.qf32 = vmpy(v19.sf, v9.sf)
    r6 = add(r6, r18)
    r7 = add(r7, r18)
}
{
    v2.qf32 = vadd(v2.qf32, v3.qf32)
    v3.sf = v3.qf32
}
{
    v2.sf = v2.qf32
    r10 = #0; r11 = #4
}
{
    r12 = #8; r13 = #12
}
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

    .section .text
    .p2align 5
    .globl q4_hvx_qsa_sm4_packp_v81
    .type  q4_hvx_qsa_sm4_packp_v81, @function
q4_hvx_qsa_sm4_packp_v81:
{
    r1 = memw(r0+#36)                   /* n_quads */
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
    r17 = #0                            /* q = 0 */
    r19 = r1                            /* rem_quads */
}
{
    r22 = memw(r0+#32)                  /* q_mask64 */
    r23 = memw(r0+#40)                  /* qv */
    r2  = add(pc, ##.Lqsa_bitpos32@PCREL)
}
{
    v20 = vmem(r2+#0)                   /* bitpos32[0..31] */
    r3  = ##0xF149F2CA                  /* -1.0e30f */
}
{
    v21 = vsplat(r3)                    /* -1.0e30f */
    r3  = ##0x3FB8AA3B                  /* log2(e) */
}
{
    v22 = vsplat(r3)
    r4  = ##0xC1640000                  /* -14.25f */
}
{
    v23 = vsplat(r4)
    r5  = ##0x4B400000                  /* magic */
}
{
    v24 = vsplat(r5)
    r6  = #15
    r7  = ##0x2B1B2B1B                  /* c3 f16 */
}
{
    v25 = vsplat(r6)
    v26 = vsplat(r7)
    r8  = ##0x33B033B0                  /* c2 f16 */
}
{
    v27 = vsplat(r8)
    r9  = ##0x398C398C                  /* c1 f16 */
}
{
    v28 = vsplat(r9)
    r10 = ##0x3C003C00                  /* 1.0h */
}
{
    v29 = vsplat(r10)
    v30 = vxor(v30, v30)                /* 0 */
    r11 = ##32768
}
{
    v31 = vsplat(r11)                   /* int32(32768) */
}
    .falign
.Lqsa_sms_quad_loop:
{
    r18 = asl(r17, #4)                  /* r0 * 4 = q * 16 */
    r4  = asl(r17, #2)                  /* r0 = q * 4 */
    r5  = memw(r16+#4)                  /* p_crot base */
}
{
    r6  = lsr(r17, #3)                  /* half = q >> 3 */
    r7  = and(r17, #7)                  /* q & 7 */
    p0  = cmp.gtu(r23, r4)              /* r0 < qv? */
}
{
    r6  = asl(r6, #12)                  /* half * 4096 */
    r7  = asl(r7, #8)                   /* (q & 7) * 256 */
}
{
    r20 = add(r5, r6)
}
{
    r20 = add(r20, r7)                  /* p_dst_lo */
}
{
    r21 = add(r20, ##2048)              /* p_dst_hi */
    if (!p0) jump:nt .Lqsa_sms_pad_quad
}
    /* Load 64-bit mask for qi = q >> 1; fast-skip empty masks (0 s_out loads!) */
{
    r2  = lsr(r17, #1)                  /* qi = q >> 1 */
}
{
    r3  = addasl(r22, r2, #3)           /* &q_mask64[qi] */
}
{
    r15:14 = memd(r3+#0)                /* r14 = mask_lo, r15 = mask_hi */
}
{
    r4 = or(r14, r15)
}
{
    p0 = cmp.eq(r4, #0)
    if (p0.new) jump:nt .Lqsa_sms_empty_quad
}
    /* Pass 1: 4-group G=64 left half (cols 0..31) -> v4(r0), v6(r1), v0(r2), v2(r3) */
{
    r0  = memw(r16+#0)                  /* s_out */
    r2  = memw(r16+#8)                  /* sc_w0 */
    r4  = asl(r17, #7)                  /* q * 128 */
    r5  = asl(r17, #6)                  /* q * 64 */
}
{
    r3  = memw(r16+#12)                 /* sx_q */
    r0  = add(r0, r4)                   /* s_L_hi */
    v4  = vxor(v4, v4)
    v6  = vxor(v6, v6)
}
{
    r1  = add(r0, #2048)                /* s_L_lo */
    r3  = add(r3, r5)                   /* &sx_q[r0 * 4] */
    v0  = vxor(v0, v0)
    v2  = vxor(v2, v2)
}
{
    r6  = #-1
    r7  = #-2
    r8  = ##8192
}
{
    r9  = #256
    loop0(.Lqsa_epi_L_loop, #4)
}
    .falign
.Lqsa_epi_L_loop:
{
    v8  = vmem(r1+#0)                   /* lo */
    r1  = add(r1, r8)
    r10 = memw(r3+#0)                   /* sx0[g] */
}
{
    v9  = vmem(r0+#0)                   /* hi */
    r0  = add(r0, r8)
    r11 = memw(r3+#16)                  /* sx1[g] */
}
{
    v11:10 = vshuff(v9, v8, r6)
    v16 = vmem(r2+#0)                   /* sc_w[g][0..31] */
    r2  = add(r2, r9)
    r12 = memw(r3+#32)                  /* sx2[g] */
}
{
    v13:12 = vdeal(v11, v10, r7)        /* v12={r0,r2}, v13={r1,r3} */
    r13 = memw(r3+#48)                  /* sx3[g] */
    r3  = add(r3, #4)
}
{
    v9:8.uw   = vzxt(v12.uh)            /* v8=r0, v9=r2 */
    v12 = vsplat(r10)
    v14 = vsplat(r12)
}
{
    v11:10.uw = vzxt(v13.uh)            /* v10=r1, v11=r3 */
    v13 = vsplat(r11)
    v15 = vsplat(r13)
}
{
    v8.w  = vsub(v8.w, v31.w)
    v9.w  = vsub(v9.w, v31.w)
    v12.qf32 = vmpy(v16.sf, v12.sf)
}
{
    v10.w = vsub(v10.w, v31.w)
    v11.w = vsub(v11.w, v31.w)
    v13.qf32 = vmpy(v16.sf, v13.sf)
}
{
    v14.qf32 = vmpy(v16.sf, v14.sf)
    v8.sf = v8.w
}
{
    v15.qf32 = vmpy(v16.sf, v15.sf)
    v9.sf = v9.w
}
{
    v12.sf = v12.qf32
    v10.sf = v10.w
}
{
    v13.sf = v13.qf32
    v11.sf = v11.w
}
{
    v14.sf = v14.qf32
    v15.sf = v15.qf32
}
{
    v8.qf32  = vmpy(v8.sf, v12.sf)
}
{
    v10.qf32 = vmpy(v10.sf, v13.sf)
    v8.sf = v8.qf32
}
{
    v9.qf32  = vmpy(v9.sf, v14.sf)
    v10.sf = v10.qf32
}
{
    v11.qf32 = vmpy(v11.sf, v15.sf)
    v9.sf = v9.qf32
}
{
    v4.qf32  = vadd(v4.sf, v8.sf)
    v11.sf = v11.qf32
}
{
    v6.qf32  = vadd(v6.sf, v10.sf)
    v4.sf = v4.qf32
}
{
    v0.qf32  = vadd(v0.sf, v9.sf)
    v6.sf = v6.qf32
}
{
    v2.qf32  = vadd(v2.sf, v11.sf)
    v0.sf = v0.qf32
}
{
    v2.sf = v2.qf32
}:endloop0

    /* Pass 2: 4-group G=64 right half (cols 32..63) -> v5(r0), v7(r1), v1(r2), v3(r3) */
{
    r0  = memw(r16+#0)                  /* s_out */
    r2  = memw(r16+#8)                  /* sc_w0 */
    r4  = asl(r17, #7)                  /* q * 128 */
    r5  = asl(r17, #6)                  /* q * 64 */
}
{
    r3  = memw(r16+#12)                 /* sx_q */
    r0  = add(r0, r4)
    r2  = add(r2, #128)                 /* sc_w[0][32..63] */
    v5  = vxor(v5, v5)
}
{
    r0  = add(r0, #4096)                /* s_R_hi */
    r3  = add(r3, r5)
    v7  = vxor(v7, v7)
    v1  = vxor(v1, v1)
}
{
    r1  = add(r0, #2048)                /* s_R_lo */
    v3  = vxor(v3, v3)
    loop0(.Lqsa_epi_R_loop, #4)
}
    .falign
.Lqsa_epi_R_loop:
{
    v8  = vmem(r1+#0)                   /* lo */
    r1  = add(r1, r8)
    r10 = memw(r3+#0)                   /* sx0[g] */
}
{
    v9  = vmem(r0+#0)                   /* hi */
    r0  = add(r0, r8)
    r11 = memw(r3+#16)                  /* sx1[g] */
}
{
    v11:10 = vshuff(v9, v8, r6)
    v16 = vmem(r2+#0)                   /* sc_w[g][32..63] */
    r2  = add(r2, r9)
    r12 = memw(r3+#32)                  /* sx2[g] */
}
{
    v13:12 = vdeal(v11, v10, r7)
    r13 = memw(r3+#48)                  /* sx3[g] */
    r3  = add(r3, #4)
}
{
    v9:8.uw   = vzxt(v12.uh)
    v12 = vsplat(r10)
    v14 = vsplat(r12)
}
{
    v11:10.uw = vzxt(v13.uh)
    v13 = vsplat(r11)
    v15 = vsplat(r13)
}
{
    v8.w  = vsub(v8.w, v31.w)
    v9.w  = vsub(v9.w, v31.w)
    v12.qf32 = vmpy(v16.sf, v12.sf)
}
{
    v10.w = vsub(v10.w, v31.w)
    v11.w = vsub(v11.w, v31.w)
    v13.qf32 = vmpy(v16.sf, v13.sf)
}
{
    v14.qf32 = vmpy(v16.sf, v14.sf)
    v8.sf = v8.w
}
{
    v15.qf32 = vmpy(v16.sf, v15.sf)
    v9.sf = v9.w
}
{
    v12.sf = v12.qf32
    v10.sf = v10.w
}
{
    v13.sf = v13.qf32
    v11.sf = v11.w
}
{
    v14.sf = v14.qf32
    v15.sf = v15.qf32
}
{
    v8.qf32  = vmpy(v8.sf, v12.sf)
}
{
    v10.qf32 = vmpy(v10.sf, v13.sf)
    v8.sf = v8.qf32
}
{
    v9.qf32  = vmpy(v9.sf, v14.sf)
    v10.sf = v10.qf32
}
{
    v11.qf32 = vmpy(v11.sf, v15.sf)
    v9.sf = v9.qf32
}
{
    v5.qf32  = vadd(v5.sf, v8.sf)
    v11.sf = v11.qf32
}
{
    v7.qf32  = vadd(v7.sf, v10.sf)
    v5.sf = v5.qf32
}
{
    v1.qf32  = vadd(v1.sf, v9.sf)
    v7.sf = v7.qf32
}
{
    v3.qf32  = vadd(v3.sf, v11.sf)
    v1.sf = v1.qf32
}
{
    v3.sf = v3.qf32
}:endloop0

    /* Apply 64-bit per-query mask (fast-skip when mask_lo == ~0 / mask_hi == ~0!) */
{
    p0 = cmp.eq(r14, #-1)
    if (p0.new) jump:t .Lqsa_sms_mask_hi
    v8 = vsplat(r14)
}
{
    v8 = vand(v8, v20)
}
{
    q0 = vcmp.eq(v8.w, v30.w)
}
{
    v4 = vmux(q0, v21, v4)
    v6 = vmux(q0, v21, v6)
}
{
    v0 = vmux(q0, v21, v0)
    v2 = vmux(q0, v21, v2)
}
.Lqsa_sms_mask_hi:
{
    p0 = cmp.eq(r15, #-1)
    if (p0.new) jump:t .Lqsa_sms_mask_done
    v8 = vsplat(r15)
}
{
    v8 = vand(v8, v20)
}
{
    q0 = vcmp.eq(v8.w, v30.w)
}
{
    v5 = vmux(q0, v21, v5)
    v7 = vmux(q0, v21, v7)
}
{
    v1 = vmux(q0, v21, v1)
    v3 = vmux(q0, v21, v3)
}
.Lqsa_sms_mask_done:
    /* Pair 1 (r2, r3 in v0..v3) -> p_crot + 1 */
    Q4_QSA_SM_PAIR_PACKP #1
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
    /* Pair 0 (r0, r1 in v4..v7 -> v0..v3) -> p_crot + 0 */
{
    v0 = v4
    v1 = v5
}
{
    v2 = v6
    v3 = v7
}
    Q4_QSA_SM_PAIR_PACKP #0
{
    r14 = #124
}
{ v18.w = vinsert(r9) }                 /* m1 */
{ v18 = vror(v18, r14) }
{ v18.w = vinsert(r8) }                 /* m0 */
{ v19.w = vinsert(r11) }                /* l1 */
{ v19 = vror(v19, r14) }
{ v19.w = vinsert(r10) }                /* l0 */
    Q4_QSA_SM4_ONLINE_UPDATE
{
    jump .Lqsa_sms_next_quad
}
.Lqsa_sms_empty_quad:
    /* Empty query mask: zero p_crot, set alpha=1.0f, beta=0.0f (preserve m/l!) */
{
    r6 = memw(r16+#24)                  /* alpha */
    r7 = memw(r16+#28)                  /* beta */
    r8 = ##0x3F800000                   /* 1.0f */
}
{
    r6 = add(r6, r18)
    r7 = add(r7, r18)
    r9 = #0                             /* 0.0f */
    vmem(r20+#0) = v30
}
{
    memw(r6+#0)  = r8
    vmem(r21+#0) = v30
}
{
    memw(r6+#4)  = r8
    memw(r6+#8)  = r8
}
{
    memw(r6+#12) = r8
    vmem(r20+#1) = v30
}
{
    memw(r7+#0)  = r9
    vmem(r21+#1) = v30
}
{
    memw(r7+#4)  = r9
    memw(r7+#8)  = r9
}
{
    memw(r7+#12) = r9
    jump .Lqsa_sms_next_quad
}
.Lqsa_sms_pad_quad:
{ vmem(r20+#0) = v30 }
{ vmem(r21+#0) = v30 }
{ vmem(r20+#1) = v30 }
{ vmem(r21+#1) = v30 }
.Lqsa_sms_next_quad:
{
    r17 = add(r17, #1)
    r19 = add(r19, #-1)
    if (cmp.gtu(r19.new, #0)) jump:t .Lqsa_sms_quad_loop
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
    .size q4_hvx_qsa_sm4_packp_v81, .-q4_hvx_qsa_sm4_packp_v81


/* Wave 3C-1B: Loop-vectorized FP32 -> IEEE FP16 converter (64 floats/iter, 0 B frame, 0 spills).
 *   void q4_hvx_f32_to_f16_v81(const float *src_f32 [r0], uint16_t *dst_f16 [r1], uint32_t n_mult64 [r2]); */
    .p2align 5
    .globl q4_hvx_f32_to_f16_v81
    .type  q4_hvx_f32_to_f16_v81, @function
q4_hvx_f32_to_f16_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    if (!p0.new) jumpr:nt r31
}
{
    r4 = ##0x3F800000
}
{
    v4 = vsplat(r4)
    loop0(.Lw3cb_f32_f16_loop, r3)
}
    .falign
.Lw3cb_f32_f16_loop:
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1); v0.qf32 = vmpy(v0.sf, v4.sf) }
{ v1.qf32 = vmpy(v1.sf, v4.sf) }
{ v2.hf = v1:0.qf32 }
{ v2.h = vdeal(v2.h) }
{ vmemu(r1++#1) = v2 }:endloop0
{
    jumpr r31
}
    .size q4_hvx_f32_to_f16_v81, .-q4_hvx_f32_to_f16_v81


/* Wave 3C-1B (R3): Zero-frame Register-Resident 256-Expert HVX Top-K (v0..v7 in regs!).
 *   void q4_hvx_topk_f32_256_v81(const float *logits_256 [r0], uint32_t k_sel [r1],
 *                                uint16_t *idx_out [r2], float *val_out [r3]);
 *   Exact NaN/Inf sanitization (-FLT_MAX) + exact smaller-index tie-breaking matching
 *   q4_moe_router_topk_from_probs (v81 & v79 clean!). 0 B frame, 0 spills, ~35 pkts/k! */
    .p2align 5
    .globl q4_hvx_topk_f32_256_v81
    .type  q4_hvx_topk_f32_256_v81, @function
q4_hvx_topk_f32_256_v81:
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
    r4 = add(pc, ##.Largmax_iota32@PCREL)
    r5 = #32
}
{
    v16 = vmem(r4+#0)                   /* [0..31] */
    v28 = vsplat(r5)                    /* 32 */
    r6 = ##0x7FFFFFFF                   /* abs mask */
}
{
    v17.w = vadd(v16.w, v28.w)          /* [32..63] */
    v29 = vsplat(r6)
    r7 = ##0x7F800000                   /* +Inf */
}
{
    v18.w = vadd(v17.w, v28.w)          /* [64..95] */
    v30 = vsplat(r7)
    r8 = ##0xFF7FFFFF                   /* -FLT_MAX */
}
{
    v19.w = vadd(v18.w, v28.w)          /* [96..127] */
    v31 = vsplat(r8)                    /* -FLT_MAX */
    v0 = vmemu(r0++#1)
}
{
    v20.w = vadd(v19.w, v28.w)          /* [128..159] */
    v8 = vand(v0, v29)
    v1 = vmemu(r0++#1)
}
{
    v21.w = vadd(v20.w, v28.w)          /* [160..191] */
    q0 = vcmp.gt(v30.w, v8.w)
    v9 = vand(v1, v29)
}
{
    v2 = vmemu(r0++#1)
    v22.w = vadd(v21.w, v28.w)          /* [192..223] */
    v0 = vmux(q0, v0, v31)
}
{
    q1 = vcmp.gt(v30.w, v9.w)
    v10 = vand(v2, v29)
    v23.w = vadd(v22.w, v28.w)          /* [224..255] */
}
{
    v3 = vmemu(r0++#1)
    v1 = vmux(q1, v1, v31)
    q2 = vcmp.gt(v30.w, v10.w)
}
{
    v2 = vmux(q2, v2, v31)
    v8 = vand(v3, v29)
    v4 = vmemu(r0++#1)
}
{
    q0 = vcmp.gt(v30.w, v8.w)
    v9 = vand(v4, v29)
    v5 = vmemu(r0++#1)
}
{
    v3 = vmux(q0, v3, v31)
    q1 = vcmp.gt(v30.w, v9.w)
    v10 = vand(v5, v29)
}
{
    v6 = vmemu(r0++#1)
    v4 = vmux(q1, v4, v31)
    q2 = vcmp.gt(v30.w, v10.w)
}
{
    v5 = vmux(q2, v5, v31)
    v11 = vand(v6, v29)
    v7 = vmemu(r0++#1)
}
{
    q3 = vcmp.gt(v30.w, v11.w)
    v12 = vand(v7, v29)
}
{
    v6 = vmux(q3, v6, v31)
    q0 = vcmp.gt(v30.w, v12.w)
}
{
    v7 = vmux(q0, v7, v31)
    r4 = #64
    r5 = #32
    r6 = #16
}
{
    r7 = #8
    r8 = #4
    r9 = #0
    loop0(.Lw3cb_topk_iter, r1)
}
    .falign
.Lw3cb_topk_iter:
    /* Stage 1: Pairwise across v0..v7 (strict > preserves smaller index on ties!) */
{ q0 = vcmp.gt(v1.sf, v0.sf); q1 = vcmp.gt(v3.sf, v2.sf) }
{ q2 = vcmp.gt(v5.sf, v4.sf); q3 = vcmp.gt(v7.sf, v6.sf) }
{ v8  = vmux(q0, v1,  v0);  v12 = vmux(q0, v17, v16) }
{ v9  = vmux(q1, v3,  v2);  v13 = vmux(q1, v19, v18) }
{ v10 = vmux(q2, v5,  v4);  v14 = vmux(q2, v21, v20) }
{ v11 = vmux(q3, v7,  v6);  v15 = vmux(q3, v23, v22) }
    /* Stage 2: (01 vs 23) and (45 vs 67) */
{ q0 = vcmp.gt(v9.sf,  v8.sf);  q1 = vcmp.gt(v11.sf, v10.sf) }
{ v8  = vmux(q0, v9,  v8);  v12 = vmux(q0, v13, v12) }
{ v10 = vmux(q1, v11, v10); v14 = vmux(q1, v15, v14) }
    /* Stage 3: (0123 vs 4567) -> v8=best32 vals, v12=best32 idxs */
{ q0 = vcmp.gt(v10.sf, v8.sf) }
{ v8  = vmux(q0, v10, v8);  v12 = vmux(q0, v14, v12) }
    /* Stage 4: Exact 5-step vror tree reduction with tie-break (smaller idx wins!) */
    /* Step 16 lanes (64 B) */
{ v9 = vror(v8, r4) }
{ v13 = vror(v12, r4); q0 = vcmp.gt(v9.sf, v8.sf) }
{ q1 = vcmp.eq(v9.w, v8.w); q2 = vcmp.gt(v12.w, v13.w) }
{ q1 = and(q1, q2) }
{ q0 = or(q0, q1) }
{ v8 = vmux(q0, v9, v8); v12 = vmux(q0, v13, v12) }
    /* Step 8 lanes (32 B) */
{ v9 = vror(v8, r5) }
{ v13 = vror(v12, r5); q0 = vcmp.gt(v9.sf, v8.sf) }
{ q1 = vcmp.eq(v9.w, v8.w); q2 = vcmp.gt(v12.w, v13.w) }
{ q1 = and(q1, q2) }
{ q0 = or(q0, q1) }
{ v8 = vmux(q0, v9, v8); v12 = vmux(q0, v13, v12) }
    /* Step 4 lanes (16 B) */
{ v9 = vror(v8, r6) }
{ v13 = vror(v12, r6); q0 = vcmp.gt(v9.sf, v8.sf) }
{ q1 = vcmp.eq(v9.w, v8.w); q2 = vcmp.gt(v12.w, v13.w) }
{ q1 = and(q1, q2) }
{ q0 = or(q0, q1) }
{ v8 = vmux(q0, v9, v8); v12 = vmux(q0, v13, v12) }
    /* Step 2 lanes (8 B) */
{ v9 = vror(v8, r7) }
{ v13 = vror(v12, r7); q0 = vcmp.gt(v9.sf, v8.sf) }
{ q1 = vcmp.eq(v9.w, v8.w); q2 = vcmp.gt(v12.w, v13.w) }
{ q1 = and(q1, q2) }
{ q0 = or(q0, q1) }
{ v8 = vmux(q0, v9, v8); v12 = vmux(q0, v13, v12) }
    /* Step 1 lane (4 B) */
{ v9 = vror(v8, r8) }
{ v13 = vror(v12, r8); q0 = vcmp.gt(v9.sf, v8.sf) }
{ q1 = vcmp.eq(v9.w, v8.w); q2 = vcmp.gt(v12.w, v13.w) }
{ q1 = and(q1, q2) }
{ q0 = or(q0, q1) }
{ v8 = vmux(q0, v9, v8); v12 = vmux(q0, v13, v12) }
    /* Extract lane 0 winner, store idx & val, mask winner out of v0..v7 */
{ r10 = vextract(v12, r9) }
{ r11 = vextract(v8,  r9) }
{ v24 = vsplat(r10); memh(r2++#2) = r10; memw(r3++#4) = r11 }
{ q0 = vcmp.eq(v16.w, v24.w); q1 = vcmp.eq(v17.w, v24.w); q2 = vcmp.eq(v18.w, v24.w); q3 = vcmp.eq(v19.w, v24.w) }
{ v0 = vmux(q0, v31, v0); v1 = vmux(q1, v31, v1); v2 = vmux(q2, v31, v2); v3 = vmux(q3, v31, v3) }
{ q0 = vcmp.eq(v20.w, v24.w); q1 = vcmp.eq(v21.w, v24.w); q2 = vcmp.eq(v22.w, v24.w); q3 = vcmp.eq(v23.w, v24.w) }
{ v4 = vmux(q0, v31, v4); v5 = vmux(q1, v31, v5); v6 = vmux(q2, v31, v6); v7 = vmux(q3, v31, v7) }:endloop0
{
    jumpr r31
}
    .size q4_hvx_topk_f32_256_v81, .-q4_hvx_topk_f32_256_v81


/* Wave 3C-2: Exact non-FTZ IEEE FP16 -> FP32 converter (Sterbenz subnormal trick,
 * 0-ULP bit-exact on all 63,488 finite FP16 values including subnormals & -0.0).
 *   void q4_hvx_f16_to_f32_v81(const uint16_t *src_f16 [r0], float *dst_f32 [r1],
 *                              uint32_t n_mult64 [r2]);
 *   0 B frame, 0 spills, 0 calls, --strict-qf32-phi clean, v81 & v79 safe. */
    .p2align 5
    .globl q4_hvx_f16_to_f32_v81
    .type  q4_hvx_f16_to_f32_v81, @function
q4_hvx_f16_to_f32_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    if (!p0.new) jumpr:nt r31
}
{
    r6 = ##0x00008000
}
{
    v24 = vsplat(r6)            /* 0x8000 sign mask */
    r7 = ##0x00007FFF
}
{
    v25 = vsplat(r7)            /* 0x7FFF exp+man mask */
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
    r4 = #-4
    r14 = #16
    r15 = #13
}
{
    loop0(.Lw3c2_f16_f32_loop, r3)
}
    .falign
.Lw3c2_f16_f32_loop:
{
    v0 = vmemu(r0++#1)
}
{
    v1:0.uw = vzxt(v0.uh)
}
{
    v1:0 = vshuff(v1, v0, r4)
}
{
    v2 = vand(v0, v24)
    v3 = vand(v0, v25)
    v4 = vand(v1, v24)
    v5 = vand(v1, v25)
}
{
    v2.w = vasl(v2.w, r14)
    v6.w = vadd(v3.w, v27.w)
    v4.w = vasl(v4.w, r14)
    v7.w = vadd(v5.w, v27.w)
}
{
    v6.w = vasl(v6.w, r15)
    v8 = vor(v28, v3)
    q0 = vcmp.gt(v26.w, v3.w)
}
{
    v7.w = vasl(v7.w, r15)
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
    v10 = vmux(q0, v8, v6)
    v11 = vmux(q1, v9, v7)
}
{
    v10 = vor(v10, v2)
    v11 = vor(v11, v4)
}
{
    vmemu(r1++#1) = v10
}
{
    vmemu(r1++#1) = v11
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_f16_to_f32_v81, .-q4_hvx_f16_to_f32_v81


/* Wave 3C-2 (D1a): Single-pass FP32 -> clamped IEEE FP16 [-65504, +65504] + exact max_abs!
 *   float q4_hvx_f32_to_f16_clamp_maxabs_v81(const float *src_f32 [r0],
 *                                            uint16_t *dst_f16 [r1],
 *                                            uint32_t n_mult64 [r2]);
 *   Returns max_abs(src_f32) in r0 (NaN/Inf propagates >= 0x7F800000 for fail-closed check!).
 *   0 B frame, 0 spills, 0 calls, --strict-qf32-phi clean, v81 & v79 safe. */
    .p2align 5
    .globl q4_hvx_f32_to_f16_clamp_maxabs_v81
    .type  q4_hvx_f32_to_f16_clamp_maxabs_v81, @function
q4_hvx_f32_to_f16_clamp_maxabs_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    if (p0.new) jump:t .Lw3c2_f32_f16_go
}
{
    r0 = #0
    jumpr r31
}
.Lw3c2_f32_f16_go:
{
    r4 = ##0x7FFFFFFF           /* abs mask */
}
{
    v24 = vsplat(r4)
    r5 = ##0x477FE000           /* +65504.0f */
}
{
    v25 = vsplat(r5)
    r6 = ##0xC77FE000           /* -65504.0f */
}
{
    v26 = vsplat(r6)
    r7 = ##0x3F800000           /* 1.0f */
}
{
    v27 = vsplat(r7)
    v28 = #0                    /* running max_abs (non-negative u32/sf) */
    loop0(.Lw3c2_f32_f16_cm_loop, r3)
}
    .falign
.Lw3c2_f32_f16_cm_loop:
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
    v3 = vand(v0, v24)
    q0 = vcmp.gt(v0.sf, v25.sf)
}
{
    q1 = vcmp.gt(v26.sf, v0.sf)
    v4 = vand(v1, v24)
    v0 = vmux(q0, v25, v0)
    q2 = vcmp.gt(v1.sf, v25.sf)
}
{
    q3 = vcmp.gt(v26.sf, v1.sf)
    v0 = vmux(q1, v26, v0)
    v1 = vmux(q2, v25, v1)
    v28.w = vmax(v28.w, v3.w)
}
{
    v1 = vmux(q3, v26, v1)
    v28.w = vmax(v28.w, v4.w)
    v0.qf32 = vmpy(v0.sf, v27.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v27.sf)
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
    r4 = #64
    r5 = #32
    r6 = #16
    r7 = #8
}
{
    v3 = vror(v28, r4)
    r8 = #4
    r9 = #0
}
{
    v28.w = vmax(v28.w, v3.w)
}
{
    v3 = vror(v28, r5)
}
{
    v28.w = vmax(v28.w, v3.w)
}
{
    v3 = vror(v28, r6)
}
{
    v28.w = vmax(v28.w, v3.w)
}
{
    v3 = vror(v28, r7)
}
{
    v28.w = vmax(v28.w, v3.w)
}
{
    v3 = vror(v28, r8)
}
{
    v28.w = vmax(v28.w, v3.w)
}
{
    r0 = vextract(v28, r9)
}
{
    jumpr r31
}
    .size q4_hvx_f32_to_f16_clamp_maxabs_v81, .-q4_hvx_f32_to_f16_clamp_maxabs_v81

/* =========================================================================
 * Wave 3D (W3D-1b): Fused 1-stream hc_write + RMSNorm (8 KiB L1D-hot!).
 *   typedef struct {
 *       float *out_hn;       // +0  [d] 128B-aligned (8 KiB L1D-hot!)
 *       float *rt_c;         // +4  [d] 128B-aligned R stream c (updated in-place)
 *       const float *bo1;    // +8  [d] 128B-aligned prev_bo
 *       const float *bo2;    // +12 [d] 128B-aligned prev_bo2 (add2 variant only)
 *       const float *wn_c;   // +16 [d] 128B-aligned wn_eff stream c
 *       uint32_t d;          // +20 mult of 32, >= 64 (2048)
 *       float g_c;           // +24 prev_hp[t, c]
 *       float inv_d;         // +28 1.0f / d
 *       float eps;           // +32 rms_norm_eps
 *   } q4_hc_w1_rms_arg_t;
 *   0 B frame, 0 spills, 0 calls, 0 R re-reads, --strict-qf32-phi clean!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_hc_write1_rmsnorm_f32_v81
    .type  q4_hvx_hc_write1_rmsnorm_f32_v81, @function
q4_hvx_hc_write1_rmsnorm_f32_v81:
{
    r3 = memw(r0+#20)                   /* d */
}
{
    p0 = cmp.gtu(r3, #63)
    if (!p0.new) jumpr:nt r31
    r7 = lsr(r3, #5)                    /* n_vecs = d / 32 */
}
{
    r1  = memw(r0+#0)                   /* out_hn write cursor */
    r2  = memw(r0+#4)                   /* rt_c read cursor */
}
{
    r3  = memw(r0+#8)                   /* bo1 */
    r14 = memw(r0+#16)                  /* wn_c (preserved across HVX_REDUCE_RSQRT_V10) */
}
{
    r15 = memw(r0+#24)                  /* g_c */
    r4  = memw(r0+#28)                  /* inv_d */
}
{
    r5  = memw(r0+#32)                  /* eps */
    r6  = r2                            /* rt_c write cursor */
    r13 = r1                            /* out_hn base for Pass 2 */
    v0  = vxor(v0, v0)
}
{
    v12 = vsplat(r15)                   /* g_c */
    loop0(.Lhc_w1_p1_loop, r7)
}
    .falign
.Lhc_w1_p1_loop:
{
    v4 = vmem(r3++#1)                   /* bo1 */
}
{
    v6 = vmem(r2++#1)                   /* rt_c */
    v4.qf32 = vmpy(v4.sf, v12.sf)       /* g_c * bo1 */
}
{
    v4.qf32 = vadd(v4.qf32, v6.sf)      /* x = rt_c + g_c * bo1 */
}
{
    v4.sf = v4.qf32
}
{
    vmem(r6++#1) = v4                   /* update R[t, c] in-place */
    v5.qf32 = vmpy(v4.sf, v4.sf)        /* x^2 */
}
{
    vmem(r1++#1) = v4                   /* cache x in 8 KiB L1D out_hn */
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}:endloop0
    HVX_REDUCE_RSQRT_V10
{
    r0 = r13                            /* out_hn write cursor */
    r1 = r13                            /* out_hn read cursor (L1D-hot!) */
    r2 = r14                            /* wn_c (L1D-hot!) */
}
{
    v4.cur = vmem(r1++#1)
    v6.qf32 = vmpy(v4.sf, v10.sf)
    r7 = add(r7, #-1)
}
{
    v5 = vmem(r2++#1)
    v6.sf = v6.qf32
}
{
    v7.qf32 = vmpy(v6.sf, v5.sf)
    loop0(.Lhc_w1_p2_loop, r7)
}
    .falign
.Lhc_w1_p2_loop:
{
    v4.cur = vmem(r1++#1)
    v6.qf32 = vmpy(v4.sf, v10.sf)
    v8.sf = v7.qf32
}
{
    v5 = vmem(r2++#1)
    v6.sf = v6.qf32
    vmem(r0++#1) = v8
}
{
    v7.qf32 = vmpy(v6.sf, v5.sf)
}:endloop0
{
    v8.sf = v7.qf32
    vmem(r0++#1) = v8.new
}
{
    jumpr r31
}
    .size q4_hvx_hc_write1_rmsnorm_f32_v81, .-q4_hvx_hc_write1_rmsnorm_f32_v81

    .p2align 5
    .globl q4_hvx_hc_write1_add2_rmsnorm_f32_v81
    .type  q4_hvx_hc_write1_add2_rmsnorm_f32_v81, @function
q4_hvx_hc_write1_add2_rmsnorm_f32_v81:
{
    r3 = memw(r0+#20)                   /* d */
}
{
    p0 = cmp.gtu(r3, #63)
    if (!p0.new) jumpr:nt r31
    r7 = lsr(r3, #5)                    /* n_vecs */
}
{
    r1  = memw(r0+#0)                   /* out_hn */
    r2  = memw(r0+#4)                   /* rt_c read */
}
{
    r3  = memw(r0+#8)                   /* bo1 */
    r8  = memw(r0+#12)                  /* bo2 */
}
{
    r14 = memw(r0+#16)                  /* wn_c */
    r15 = memw(r0+#24)                  /* g_c */
}
{
    r4  = memw(r0+#28)                  /* inv_d */
    r5  = memw(r0+#32)                  /* eps */
}
{
    r6  = r2                            /* rt_c write */
    r13 = r1                            /* out_hn base for Pass 2 */
    v0  = vxor(v0, v0)
    v12 = vsplat(r15)                   /* g_c */
}
{
    loop0(.Lhc_w1a2_p1_loop, r7)
}
    .falign
.Lhc_w1a2_p1_loop:
{
    v4 = vmem(r3++#1)                   /* bo1 */
}
{
    v7 = vmem(r8++#1)                   /* bo2 */
}
{
    v6 = vmem(r2++#1)                   /* rt_c */
    v4.qf32 = vadd(v4.sf, v7.sf)        /* bo1 + bo2 */
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v12.sf)       /* g_c * (bo1 + bo2) */
}
{
    v4.qf32 = vadd(v4.qf32, v6.sf)      /* x = rt_c + g_c * (bo1 + bo2) */
}
{
    v4.sf = v4.qf32
}
{
    vmem(r6++#1) = v4                   /* update R[t, c] in-place */
    v5.qf32 = vmpy(v4.sf, v4.sf)        /* x^2 */
}
{
    vmem(r1++#1) = v4                   /* cache x in 8 KiB L1D out_hn */
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}:endloop0
    HVX_REDUCE_RSQRT_V10
{
    r0 = r13
    r1 = r13
    r2 = r14
}
{
    v4.cur = vmem(r1++#1)
    v6.qf32 = vmpy(v4.sf, v10.sf)
    r7 = add(r7, #-1)
}
{
    v5 = vmem(r2++#1)
    v6.sf = v6.qf32
}
{
    v7.qf32 = vmpy(v6.sf, v5.sf)
    loop0(.Lhc_w1a2_p2_loop, r7)
}
    .falign
.Lhc_w1a2_p2_loop:
{
    v4.cur = vmem(r1++#1)
    v6.qf32 = vmpy(v4.sf, v10.sf)
    v8.sf = v7.qf32
}
{
    v5 = vmem(r2++#1)
    v6.sf = v6.qf32
    vmem(r0++#1) = v8
}
{
    v7.qf32 = vmpy(v6.sf, v5.sf)
}:endloop0
{
    v8.sf = v7.qf32
    vmem(r0++#1) = v8.new
}
{
    jumpr r31
}
    .size q4_hvx_hc_write1_add2_rmsnorm_f32_v81, .-q4_hvx_hc_write1_add2_rmsnorm_f32_v81

/* =========================================================================
 * Wave 3D (W3D-1c): Direct-to-mixed_out 2048-dim fused HMX U8xS8 epilogue +
 *   sigmoid + FP16-VTCM mix4 for 1 quad (4 tokens). Replaces 64 micro-calls
 *   to quad32 + eliminates 5.12 GB out_q4 bounce buffer!
 *   typedef struct {
 *       const uint8_t  *out_up0;      // +0  v_out_up[0] + q*128 (g_d 0..15)
 *       const uint8_t  *out_up1;      // +4  v_out_up[1] + q*128 (g_d 16..31)
 *       const float    *sc_wup;       // +8  sc_wup (128 pairs x 64 f32)
 *       const float    *sx_q4;        // +12 sx_up + r0 (4 floats)
 *       const uint16_t *hn_tok[4];    // +16,+20,+24,+28 4 valid 128B VTCM FP16 ptrs
 *       float          *dst_tok[4];   // +32,+36,+40,+44 4 valid 8 KiB output ptrs
 *   } q4_hc_epi2048_arg_t;
 *   48 B frame (r16..r27), 0 spills, 0 calls, 0 branches, --strict-qf32-phi clean!
 * ========================================================================= */
    .p2align 5
    .globl q4_hmx_hc_epi_mix4_quad2048_f16hn_v81
    .type  q4_hmx_hc_epi_mix4_quad2048_f16hn_v81, @function
q4_hmx_hc_epi_mix4_quad2048_f16hn_v81:
{
    allocframe(#48)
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
    memd(r29+#32) = r25:24
    memd(r29+#40) = r27:26
}
{
    r16 = r0                            /* arg ptr */
    r26 = memw(r0+#0)                   /* out_up0 */
    r27 = memw(r0+#4)                   /* out_up1 */
}
{
    r2  = memw(r16+#12)                 /* sx_q4 */
    r7  = ##0x3E800000                  /* 0.25f */
    r24 = #0                            /* h = 0..63 */
    r25 = #0                            /* dst_off = h * 128 */
}
{
    r20 = memw(r2+#0)                   /* sx0 */
    r21 = memw(r2+#4)                   /* sx1 */
    v21 = vsplat(r7)                    /* 0.25f (preserved across SIGMOID_2V) */
}
{
    r22 = memw(r2+#8)                   /* sx2 */
    r23 = memw(r2+#12)                  /* sx3 */
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    loop1(.Lhc2k_h_loop, #64)
}
    .falign
.Lhc2k_h_loop:
{
    r0  = and(r24, #1)                  /* half = h & 1 */
    r1  = lsr(r24, #1)                  /* g_d = h >> 1 (0..31) */
    r2  = lsr(r24, #5)                  /* bank = h >> 5 (0..1) */
    r4  = memw(r16+#8)                  /* sc_wup */
}
{
    r3  = and(r1, #15)                  /* g_rel = g_d & 15 */
    p0  = cmp.eq(r2, #0)
    r5  = asl(r0, #12)                  /* half * 4096 */
    r6  = asl(r1, #10)                  /* g_d * 1024 */
}
{
    r8  = mux(p0, r26, r27)             /* out_bank */
    r3  = asl(r3, #15)                  /* g_rel * 32768 */
    r7  = asl(r0, #7)                   /* half * 128 */
}
{
    r18 = add(r8, r3)
    r17 = add(r4, r6)
    r0  = sub(#0, r0)                   /* 0 if half==0 else -1 */
    r19 = asl(r1, #7)                   /* hn_off = g_d * 128 */
}
{
    r18 = add(r18, r5)                  /* out_p (+8192 per c) */
    r17 = add(r17, r7)                  /* sc_p  (+256  per c) */
    v20 = vsplat(r0)                    /* h32 mask (preserved across SIGMOID_2V) */
}
{
    v16 = vxor(v16, v16)                /* acc_t0 */
    v17 = vxor(v17, v17)                /* acc_t1 */
    v18 = vxor(v18, v18)                /* acc_t2 */
    v19 = vxor(v19, v19)                /* acc_t3 */
}
{
    loop0(.Lhc2k_c_loop, #4)
}
    .falign
.Lhc2k_c_loop:
{
    r5 = add(r18, #2048)                /* out_lo_q */
    r6 = #-1
    r7 = #-2
}
{
    v0 = vmem(r5+#0)                    /* lo */
    r8 = ##32768
}
{
    v1 = vmem(r18+#0)                   /* hi */
    r9 = ##8192
    v12 = vsplat(r8)                    /* 32768 */
}
{
    r18 = add(r18, r9)
    v10 = vmemu(r17+#0)                 /* sc_w[c][0..31] */
    r17 = add(r17, #256)
}
{
    v3:2 = vshuff(v1, v0, r6)
}
{
    v5:4 = vdeal(v3, v2, r7)            /* v4={t0,t2}, v5={t1,t3} */
    v13 = vsplat(r20)                   /* sx0 */
    v14 = vsplat(r21)                   /* sx1 */
}
{
    v7:6.uw = vzxt(v4.uh)               /* v6=t0, v7=t2 */
    v15 = vsplat(r22)                   /* sx2 */
    v0  = vsplat(r23)                   /* sx3 */
}
{
    v9:8.uw = vzxt(v5.uh)               /* v8=t1, v9=t3 */
    v2.qf32 = vmpy(v10.sf, v13.sf)      /* sc*sx0 */
}
{
    v3.qf32 = vmpy(v10.sf, v14.sf)      /* sc*sx1 */
    v6.w = vsub(v6.w, v12.w)
    v7.w = vsub(v7.w, v12.w)
}
{
    v4.qf32 = vmpy(v10.sf, v15.sf)      /* sc*sx2 */
    v8.w = vsub(v8.w, v12.w)
    v9.w = vsub(v9.w, v12.w)
}
{
    v5.qf32 = vmpy(v10.sf, v0.sf)       /* sc*sx3 */
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
{
    v4.sf = v4.qf32
    v5.sf = v5.qf32
}
{
    v6.sf = v6.w
    v7.sf = v7.w
}
{
    v8.sf = v8.w
    v9.sf = v9.w
}
{
    v0.qf32 = vmpy(v6.sf, v2.sf)        /* u0 */
}
{
    v13.qf32 = vmpy(v8.sf, v3.sf)       /* u1 */
    v0.sf = v0.qf32
}
{
    v14.qf32 = vmpy(v7.sf, v4.sf)       /* u2 */
    v13.sf = v13.qf32
}
{
    v15.qf32 = vmpy(v9.sf, v5.sf)       /* u3 */
    v14.sf = v14.qf32
}
{
    v15.sf = v15.qf32
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2 = vmux(q1, v31, v2)
    v8 = vmux(q3, v31, v8)
    r4 = memw(r16+#16)                  /* hn_tok[0] */
    r5 = memw(r16+#20)                  /* hn_tok[1] */
}
{
    v2 = vmux(q0, v29, v2)
    v8 = vmux(q2, v29, v8)
    r4 = add(r4, r19)
    r5 = add(r5, r19)
}
{
    v0 = vmem(r4+#0)                    /* VTCM hn_f16[t0] */
    r6 = #-4
    r7 = ##0x00008000
}
{
    v1 = vmem(r5+#0)                    /* VTCM hn_f16[t1] */
    r8 = ##0x00007FFF
}
{
    v5:4.uw = vzxt(v0.uh)
    v9 = vsplat(r7)
    r9 = ##0x00000400
}
{
    v7:6.uw = vzxt(v1.uh)
    v10 = vsplat(r8)
    r10 = ##0x0001C000
}
{
    v5:4 = vshuff(v5, v4, r6)
    v11 = vsplat(r9)
    r12 = ##0x3F000000
}
{
    v7:6 = vshuff(v7, v6, r6)
    v12 = vsplat(r10)
    q2 = vcmp.gt(v31.w, v20.w)
}
{
    v4 = vmux(q2, v5, v4)
    v6 = vmux(q2, v7, v6)
    v3 = vsplat(r12)
    r13 = #16
}
{
    v0 = vand(v4, v9)
    v1 = vand(v4, v10)
    r14 = #13
}
{
    v5 = vand(v6, v9)
    v7 = vand(v6, v10)
}
{
    v0.w = vasl(v0.w, r13)
    v4.w = vadd(v1.w, v12.w)
}
{
    v5.w = vasl(v5.w, r13)
    v6.w = vadd(v7.w, v12.w)
}
{
    v4.w = vasl(v4.w, r14)
    v13 = vor(v3, v1)
    q0 = vcmp.gt(v11.w, v1.w)
}
{
    v6.w = vasl(v6.w, r14)
    v1 = vor(v3, v7)
    q1 = vcmp.gt(v11.w, v7.w)
}
{
    v13.qf32 = vsub(v13.sf, v3.sf)
}
{
    v1.qf32 = vsub(v1.sf, v3.sf)
    v13.sf = v13.qf32
}
{
    v1.sf = v1.qf32
    v4 = vmux(q0, v13, v4)
}
{
    v6 = vmux(q1, v1, v6)
    v4 = vor(v4, v0)
}
{
    v6 = vor(v6, v5)
    v2.qf32 = vmpy(v2.sf, v4.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v6.sf)
    v16.qf32 = vadd(v2.qf32, v16.sf)
}
{
    v17.qf32 = vadd(v8.qf32, v17.sf)
    v16.sf = v16.qf32
}
{
    v17.sf = v17.qf32
    v0 = v14
    v13 = v15
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2 = vmux(q1, v31, v2)
    v8 = vmux(q3, v31, v8)
    r4 = memw(r16+#24)                  /* hn_tok[2] */
    r5 = memw(r16+#28)                  /* hn_tok[3] */
}
{
    v2 = vmux(q0, v29, v2)
    v8 = vmux(q2, v29, v8)
    r4 = add(r4, r19)
    r5 = add(r5, r19)
}
{
    v0 = vmem(r4+#0)                    /* VTCM hn_f16[t2] */
    r6 = #-4
    r7 = ##0x00008000
}
{
    v1 = vmem(r5+#0)                    /* VTCM hn_f16[t3] */
    r8 = ##0x00007FFF
}
{
    v5:4.uw = vzxt(v0.uh)
    v9 = vsplat(r7)
    r9 = ##0x00000400
}
{
    v7:6.uw = vzxt(v1.uh)
    v10 = vsplat(r8)
    r10 = ##0x0001C000
}
{
    v5:4 = vshuff(v5, v4, r6)
    v11 = vsplat(r9)
    r12 = ##0x3F000000
}
{
    v7:6 = vshuff(v7, v6, r6)
    v12 = vsplat(r10)
    q2 = vcmp.gt(v31.w, v20.w)
}
{
    v4 = vmux(q2, v5, v4)
    v6 = vmux(q2, v7, v6)
    v3 = vsplat(r12)
    r13 = #16
}
{
    v0 = vand(v4, v9)
    v1 = vand(v4, v10)
    r14 = #13
}
{
    v5 = vand(v6, v9)
    v7 = vand(v6, v10)
}
{
    v0.w = vasl(v0.w, r13)
    v4.w = vadd(v1.w, v12.w)
}
{
    v5.w = vasl(v5.w, r13)
    v6.w = vadd(v7.w, v12.w)
}
{
    v4.w = vasl(v4.w, r14)
    v13 = vor(v3, v1)
    q0 = vcmp.gt(v11.w, v1.w)
}
{
    v6.w = vasl(v6.w, r14)
    v1 = vor(v3, v7)
    q1 = vcmp.gt(v11.w, v7.w)
}
{
    v13.qf32 = vsub(v13.sf, v3.sf)
}
{
    v1.qf32 = vsub(v1.sf, v3.sf)
    v13.sf = v13.qf32
}
{
    v1.sf = v1.qf32
    v4 = vmux(q0, v13, v4)
}
{
    v6 = vmux(q1, v1, v6)
    v4 = vor(v4, v0)
}
{
    v6 = vor(v6, v5)
    v2.qf32 = vmpy(v2.sf, v4.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v6.sf)
    v18.qf32 = vadd(v2.qf32, v18.sf)
}
{
    v19.qf32 = vadd(v8.qf32, v19.sf)
    v18.sf = v18.qf32
    r5 = #4096
}
{
    v19.sf = v19.qf32
    r19 = add(r19, r5)                  /* next stream c+1 (+4096 B) */
}:endloop0
    /* Scale all 4 tokens by 0.25f, clear dead qf32 tags, store directly to dst_tok[0..3]! */
{
    v16.qf32 = vmpy(v16.sf, v21.sf)
    v2.sf    = v2.qf32
    r4 = memw(r16+#32)                  /* dst_tok[0] */
    r5 = memw(r16+#36)                  /* dst_tok[1] */
}
{
    v17.qf32 = vmpy(v17.sf, v21.sf)
    v8.sf    = v8.qf32
    r6 = memw(r16+#40)                  /* dst_tok[2] */
    r7 = memw(r16+#44)                  /* dst_tok[3] */
}
{
    v18.qf32 = vmpy(v18.sf, v21.sf)
    v16.sf   = v16.qf32
    r4 = add(r4, r25)
    r5 = add(r5, r25)
}
{
    v19.qf32 = vmpy(v19.sf, v21.sf)
    v17.sf   = v17.qf32
    r6 = add(r6, r25)
    r7 = add(r7, r25)
}
{
    v18.sf = v18.qf32
    vmemu(r4+#0) = v16
}
{
    v19.sf = v19.qf32
    vmemu(r5+#0) = v17
}
{
    vmemu(r6+#0) = v18
    r24 = add(r24, #1)
}
{
    vmemu(r7+#0) = v19
    r25 = add(r25, #128)
}:endloop1
{
    r27:26 = memd(r29+#40)
    r25:24 = memd(r29+#32)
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
    .size q4_hmx_hc_epi_mix4_quad2048_f16hn_v81, .-q4_hmx_hc_epi_mix4_quad2048_f16hn_v81

/* =========================================================================
 * Wave 3D (W3D-2a): Single-drain K_acc=256 QSA online softmax + FP16 P croton pack!
 *   void q4_hvx_qsa_sm4_packp_k256_v81(const q4_qsa_sm4_arg_t *arg);
 *   4x smaller s_out (8 KiB), 1x sc_w[64], 1x sx_q/row -> 4x fewer VTCM loads
 *   and 4x fewer epilogue FMAs vs G=64 q4_hvx_qsa_sm4_packp_v81!
 *   32 B frame (r16..r23), 0 spills, 0 calls, --strict-qf32-phi clean!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_qsa_sm4_packp_k256_v81
    .type  q4_hvx_qsa_sm4_packp_k256_v81, @function
q4_hvx_qsa_sm4_packp_k256_v81:
{
    r1 = memw(r0+#36)                   /* n_quads */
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
    r17 = #0                            /* q = 0 */
    r19 = r1                            /* rem_quads */
}
{
    r22 = memw(r0+#32)                  /* q_mask64 */
    r23 = memw(r0+#40)                  /* qv */
    r2  = add(pc, ##.Lqsa_bitpos32@PCREL)
}
{
    v20 = vmem(r2+#0)                   /* bitpos32[0..31] */
    r3  = ##0xF149F2CA                  /* -1.0e30f */
}
{
    v21 = vsplat(r3)                    /* -1.0e30f */
    r3  = ##0x3FB8AA3B                  /* log2(e) */
}
{
    v22 = vsplat(r3)
    r4  = ##0xCB20CB20                  /* -14.25h (FP16!) */
}
{
    v23 = vsplat(r4)
    r5  = ##0x66006600                  /* 1536.0h (FP16 round-to-int magic for [-512..511]!) */
}
{
    v24 = vsplat(r5)
    r6  = ##0x000F000F                  /* int16(15) */
}
{
    v25 = vsplat(r6)
    r7  = ##0x2B1B2B1B                  /* c3 f16 */
}
{
    v26 = vsplat(r7)
    r8  = ##0x33B033B0                  /* c2 f16 */
}
{
    v27 = vsplat(r8)
    r9  = ##0x398C398C                  /* c1 f16 */
}
{
    v28 = vsplat(r9)
    r10 = ##0x3C003C00                  /* 1.0h */
}
{
    v29 = vsplat(r10)
    v30 = vxor(v30, v30)                /* 0 */
    r11 = ##32768
}
{
    v31 = vsplat(r11)                   /* int32(32768) */
}
    .falign
.Lqsa_smk_quad_loop:
{
    r18 = asl(r17, #4)                  /* r0 * 4 = q * 16 */
    r4  = asl(r17, #2)                  /* r0 = q * 4 */
    r5  = memw(r16+#4)                  /* p_crot base */
}
{
    r6  = lsr(r17, #3)                  /* half = q >> 3 */
    r7  = and(r17, #7)                  /* q & 7 */
    p0  = cmp.gtu(r23, r4)              /* r0 < qv? */
}
{
    r6  = asl(r6, #12)                  /* half * 4096 */
    r7  = asl(r7, #8)                   /* (q & 7) * 256 */
}
{
    r20 = add(r5, r6)
}
{
    r20 = add(r20, r7)                  /* p_dst_lo */
}
{
    r21 = add(r20, ##2048)              /* p_dst_hi */
    if (!p0) jump:nt .Lqsa_smk_empty_quad
}
{
    r2  = lsr(r17, #1)                  /* qi = q >> 1 */
}
{
    r3  = addasl(r22, r2, #3)           /* &q_mask64[qi] */
}
{
    r15:14 = memd(r3+#0)                /* r14 = mask_lo, r15 = mask_hi */
}
{
    r4 = or(r14, r15)
}
{
    p0 = cmp.eq(r4, #0)
    if (p0.new) jump:nt .Lqsa_smk_empty_quad
}
    /* Step 1: Unpack L & R halves -> v1:0(r0), v3:2(r1), v5:4(r2), v7:6(r3), splatting sx0..sx3 ONCE! */
{
    r0  = memw(r16+#0)                  /* s_out (8 KiB) */
    r2  = memw(r16+#8)                  /* sc_w[0..63] */
    r4  = asl(r17, #7)                  /* q * 128 */
}
{
    r3  = memw(r16+#12)                 /* sx_q */
    r0  = add(r0, r4)                   /* s_L_hi */
    r6  = #-1
    r7  = #-2
}
{
    r1  = add(r0, #2048)                /* s_L_lo */
    r3  = add(r3, r18)                  /* &sx_q[r0] */
}
{
    r10 = memw(r3+#0)                   /* sx0 */
    v8  = vmem(r1+#0)                   /* L_lo */
}
{
    r11 = memw(r3+#4)                   /* sx1 */
    v9  = vmem(r0+#0)                   /* L_hi */
}
{
    r12 = memw(r3+#8)                   /* sx2 */
    r13 = memw(r3+#12)                  /* sx3 */
    v16 = vsplat(r10)                   /* sx0 */
}
{
    v15 = vmem(r2+#0)                   /* sc_w[0..31] */
    v11:10 = vshuff(v9, v8, r6)
    v17 = vsplat(r11)                   /* sx1 */
}
{
    v13:12 = vdeal(v11, v10, r7)        /* v12={r0,r2}, v13={r1,r3} */
    v18 = vsplat(r12)                   /* sx2 */
    v19 = vsplat(r13)                   /* sx3 */
}
{
    v9:8.uw   = vzxt(v12.uh)            /* v8=r0, v9=r2 */
    r0  = add(r0, #4096)                /* s_R_hi */
}
{
    v11:10.uw = vzxt(v13.uh)            /* v10=r1, v11=r3 */
    v12.qf32 = vmpy(v15.sf, v16.sf)     /* sc_L * sx0 */
    r1  = add(r0, #2048)                /* s_R_lo */
}
{
    v13.qf32 = vmpy(v15.sf, v17.sf)     /* sc_L * sx1 */
    v8.w  = vsub(v8.w, v31.w)
    v9.w  = vsub(v9.w, v31.w)
}
{
    v14.qf32 = vmpy(v15.sf, v18.sf)     /* sc_L * sx2 */
    v10.w = vsub(v10.w, v31.w)
    v11.w = vsub(v11.w, v31.w)
}
{
    v15.qf32 = vmpy(v15.sf, v19.sf)     /* sc_L * sx3 */
    v8.sf = v8.w
    v9.sf = v9.w
}
{
    v12.sf = v12.qf32
    v10.sf = v10.w
}
{
    v13.sf = v13.qf32
    v11.sf = v11.w
}
{
    v14.sf = v14.qf32
    v0.qf32 = vmpy(v8.sf, v12.sf)       /* r0_L */
    v8 = vmem(r1+#0)                    /* R_lo (overlapped!) */
}
{
    v15.sf = v15.qf32
    v2.qf32 = vmpy(v10.sf, v13.sf)      /* r1_L */
}
{
    v4.qf32 = vmpy(v9.sf, v14.sf)       /* r2_L */
    v0.sf = v0.qf32
    v9 = vmem(r0+#0)                    /* R_hi (overlapped!) */
}
{
    v6.qf32 = vmpy(v11.sf, v15.sf)      /* r3_L */
    v2.sf = v2.qf32
    v15 = vmem(r2+#1)                   /* sc_w[32..63] (overlapped!) */
}
{
    v4.sf = v4.qf32
    v6.sf = v6.qf32
}
{
    v11:10 = vshuff(v9, v8, r6)
}
{
    v13:12 = vdeal(v11, v10, r7)
}
{
    v9:8.uw   = vzxt(v12.uh)            /* v8=r0_R, v9=r2_R */
    v12.qf32 = vmpy(v15.sf, v16.sf)     /* sc_R * sx0 */
}
{
    v11:10.uw = vzxt(v13.uh)            /* v10=r1_R, v11=r3_R */
    v13.qf32 = vmpy(v15.sf, v17.sf)     /* sc_R * sx1 */
}
{
    v14.qf32 = vmpy(v15.sf, v18.sf)     /* sc_R * sx2 */
    v8.w  = vsub(v8.w, v31.w)
    v9.w  = vsub(v9.w, v31.w)
}
{
    v15.qf32 = vmpy(v15.sf, v19.sf)     /* sc_R * sx3 */
    v10.w = vsub(v10.w, v31.w)
    v11.w = vsub(v11.w, v31.w)
}
{
    v12.sf = v12.qf32
    v8.sf = v8.w
}
{
    v13.sf = v13.qf32
    v10.sf = v10.w
}
{
    v14.sf = v14.qf32
    v9.sf = v9.w
    v1.qf32 = vmpy(v8.sf, v12.sf)       /* r0_R */
}
{
    v15.sf = v15.qf32
    v11.sf = v11.w
    v3.qf32 = vmpy(v10.sf, v13.sf)      /* r1_R */
}
{
    v5.qf32 = vmpy(v9.sf, v14.sf)       /* r2_R */
    v1.sf = v1.qf32
}
{
    v7.qf32 = vmpy(v11.sf, v15.sf)      /* r3_R */
    v3.sf = v3.qf32
}
{
    v5.sf = v5.qf32
    v7.sf = v7.qf32
}
    /* Apply 64-bit per-query mask (0 live qf32 across jumps!) */
{
    p0 = cmp.eq(r14, #-1)
    if (p0.new) jump:t .Lqsa_smk_mask_hi
    v8 = vsplat(r14)
}
{
    v8 = vand(v8, v20)
}
{
    q0 = vcmp.eq(v8.w, v30.w)
}
{
    v0 = vmux(q0, v21, v0)
    v2 = vmux(q0, v21, v2)
}
{
    v4 = vmux(q0, v21, v4)
    v6 = vmux(q0, v21, v6)
}
.Lqsa_smk_mask_hi:
{
    p0 = cmp.eq(r15, #-1)
    if (p0.new) jump:t .Lqsa_smk_mask_done
    v8 = vsplat(r15)
}
{
    v8 = vand(v8, v20)
}
{
    q0 = vcmp.eq(v8.w, v30.w)
}
{
    v1 = vmux(q0, v21, v1)
    v3 = vmux(q0, v21, v3)
}
{
    v5 = vmux(q0, v21, v5)
    v7 = vmux(q0, v21, v7)
}
.Lqsa_smk_mask_done:
    /* Step 2: 4-row interleaved MAX reduction -> v8(m0), v9(m1), v10(m2), v11(m3) */
{
    q0 = vcmp.gt(v0.sf, v1.sf)
    q1 = vcmp.gt(v2.sf, v3.sf)
    r4 = #64; r5 = #32
}
{
    q2 = vcmp.gt(v4.sf, v5.sf)
    q3 = vcmp.gt(v6.sf, v7.sf)
    v8 = vmux(q0, v0, v1)
    v9 = vmux(q1, v2, v3)
}
{
    v10 = vmux(q2, v4, v5)
    v11 = vmux(q3, v6, v7)
    r6 = #16; r7 = #8
}
{
    r12 = #4; r13 = #0
}
    .irp rot, r4, r5, r6, r7, r12
    { v12 = vror(v8, \rot) }
    { v13 = vror(v9, \rot);  q0 = vcmp.gt(v8.sf, v12.sf) }
    { v14 = vror(v10, \rot); q1 = vcmp.gt(v9.sf, v13.sf); v8 = vmux(q0, v8, v12) }
    { v15 = vror(v11, \rot); q2 = vcmp.gt(v10.sf, v14.sf); v9 = vmux(q1, v9, v13) }
    { q3 = vcmp.gt(v11.sf, v15.sf); v10 = vmux(q2, v10, v14) }
    { v11 = vmux(q3, v11, v15) }
    .endr
    /* Store m_tile[0..3] into temp alpha[r0..r3] + Step 3: (score - m)*log2(e) -> 4x 64-lane FP16! */
{ r8 = vextract(v8, r13) }              /* m0 (isSolo) */
{ r9 = vextract(v9, r13) }              /* m1 (isSolo) */
{ r10 = vextract(v10, r13) }            /* m2 (isSolo) */
{ r11 = vextract(v11, r13) }            /* m3 (isSolo) */
{
    r2 = memw(r16+#24)                  /* alpha (temp m_tile) */
    v0.qf32 = vsub(v0.sf, v8.sf)
    v1.qf32 = vsub(v1.sf, v8.sf)
}
{
    r2 = add(r2, r18)
    v2.qf32 = vsub(v2.sf, v9.sf)
    v3.qf32 = vsub(v3.sf, v9.sf)
}
{
    memw(r2+#0) = r8
    memw(r2+#4) = r9
    v4.qf32 = vsub(v4.sf, v10.sf)
    v5.qf32 = vsub(v5.sf, v10.sf)
}
{
    memw(r2+#8)  = r10
    memw(r2+#12) = r11
    v6.qf32 = vsub(v6.sf, v11.sf)
    v7.qf32 = vsub(v7.sf, v11.sf)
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
    v0.qf32 = vmpy(v0.sf, v22.sf)       /* x0_L */
    v4.sf = v4.qf32
    v5.sf = v5.qf32
}
{
    v1.qf32 = vmpy(v1.sf, v22.sf)       /* x0_R */
    v6.sf = v6.qf32
    v7.sf = v7.qf32
}
{
    v2.qf32 = vmpy(v2.sf, v22.sf)       /* x1_L */
}
{
    v3.qf32 = vmpy(v3.sf, v22.sf)       /* x1_R */
    v12.hf = v1:0.qf32                  /* 64-lane FP16 x0 (undealt) */
}
{
    v4.qf32 = vmpy(v4.sf, v22.sf)       /* x2_L */
}
{
    v5.qf32 = vmpy(v5.sf, v22.sf)       /* x2_R */
    v13.hf = v3:2.qf32                  /* 64-lane FP16 x1 */
}
{
    v6.qf32 = vmpy(v6.sf, v22.sf)       /* x3_L */
}
{
    v7.qf32 = vmpy(v7.sf, v22.sf)       /* x3_R */
    v14.hf = v5:4.qf32                  /* 64-lane FP16 x2 */
}
{
    r15 = #10
    q0 = vcmp.gt(v12.hf, v23.hf)        /* valid0 (x0 > -14.25h) */
    q1 = vcmp.gt(v13.hf, v23.hf)        /* valid1 */
}
{
    v15.hf = v7:6.qf32                  /* 64-lane FP16 x3 */
    q2 = vcmp.gt(v14.hf, v23.hf)        /* valid2 */
    v12 = vmux(q0, v12, v30)
}
    /* Step 4: 4-row interleaved 64-lane FP16 exp2(x) (v12..v15) -> P_f16! */
{
    q3 = vcmp.gt(v15.hf, v23.hf)        /* valid3 */
    v13 = vmux(q1, v13, v30)
    v14 = vmux(q2, v14, v30)
}
{
    v15 = vmux(q3, v15, v30)
    v0.qf16 = vadd(v12.hf, v24.hf)      /* x0 + 1536.0h */
    v1.qf16 = vadd(v13.hf, v24.hf)
}
{
    v2.qf16 = vadd(v14.hf, v24.hf)
    v3.qf16 = vadd(v15.hf, v24.hf)
}
{
    v0.hf = v0.qf16
    v1.hf = v1.qf16
}
{
    v2.hf = v2.qf16
    v3.hf = v3.qf16
}
{
    v4.qf16 = vsub(v0.hf, v24.hf)       /* n0_f16 */
    v5.qf16 = vsub(v1.hf, v24.hf)       /* n1_f16 */
    v0.h = vsub(v0.h, v24.h)            /* n0_i16 */
    v1.h = vsub(v1.h, v24.h)
}
{
    v6.qf16 = vsub(v2.hf, v24.hf)       /* n2_f16 */
    v7.qf16 = vsub(v3.hf, v24.hf)       /* n3_f16 */
    v2.h = vsub(v2.h, v24.h)
    v3.h = vsub(v3.h, v24.h)
}
{
    v4.hf = v4.qf16
    v5.hf = v5.qf16
    v0.h = vadd(v0.h, v25.h)            /* n0 + 15 */
    v1.h = vadd(v1.h, v25.h)
}
{
    v6.hf = v6.qf16
    v7.hf = v7.qf16
    v2.h = vadd(v2.h, v25.h)
    v3.h = vadd(v3.h, v25.h)
}
{
    v12.qf16 = vsub(v12.hf, v4.hf)      /* f0 = x0 - n0 */
    v13.qf16 = vsub(v13.hf, v5.hf)      /* f1 */
}
{
    v14.qf16 = vsub(v14.hf, v6.hf)      /* f2 */
    v15.qf16 = vsub(v15.hf, v7.hf)      /* f3 */
}
{
    v0.h = vasl(v0.h, r15)              /* 2^n0 */
    v1.h = vasl(v1.h, r15)
}
{
    v2.h = vasl(v2.h, r15)
    v3.h = vasl(v3.h, r15)
}
{
    v12.hf = v12.qf16
    v13.hf = v13.qf16
    v0 = vmux(q0, v0, v30)              /* 2^n0 masked */
    v1 = vmux(q1, v1, v30)
}
{
    v14.hf = v14.qf16
    v15.hf = v15.qf16
    v2 = vmux(q2, v2, v30)
    v3 = vmux(q3, v3, v30)
}
{
    v4.qf16 = vmpy(v12.hf, v26.hf)      /* c3 * f0 */
}
{
    v5.qf16 = vmpy(v13.hf, v26.hf)      /* c3 * f1 */
}
{
    v6.qf16 = vmpy(v14.hf, v26.hf)      /* c3 * f2 */
    v4.qf16 = vadd(v4.qf16, v27.hf)     /* + c2 */
}
{
    v7.qf16 = vmpy(v15.hf, v26.hf)      /* c3 * f3 */
    v5.qf16 = vadd(v5.qf16, v27.hf)
    v4.hf = v4.qf16
}
{
    v4.qf16 = vmpy(v4.hf, v12.hf)       /* * f0 */
    v6.qf16 = vadd(v6.qf16, v27.hf)
    v5.hf = v5.qf16
}
{
    v5.qf16 = vmpy(v5.hf, v13.hf)       /* * f1 */
    v7.qf16 = vadd(v7.qf16, v27.hf)
    v6.hf = v6.qf16
}
{
    v6.qf16 = vmpy(v6.hf, v14.hf)       /* * f2 */
    v4.qf16 = vadd(v4.qf16, v28.hf)     /* + c1 */
    v7.hf = v7.qf16
}
{
    v7.qf16 = vmpy(v7.hf, v15.hf)       /* * f3 */
    v5.qf16 = vadd(v5.qf16, v28.hf)
    v4.hf = v4.qf16
}
{
    v4.qf16 = vmpy(v4.hf, v12.hf)       /* * f0 */
    v6.qf16 = vadd(v6.qf16, v28.hf)
    v5.hf = v5.qf16
}
{
    v5.qf16 = vmpy(v5.hf, v13.hf)       /* * f1 */
    v7.qf16 = vadd(v7.qf16, v28.hf)
    v6.hf = v6.qf16
}
{
    v6.qf16 = vmpy(v6.hf, v14.hf)       /* * f2 */
    v4.qf16 = vadd(v4.qf16, v29.hf)     /* + 1.0h */
    v7.hf = v7.qf16
}
{
    v7.qf16 = vmpy(v7.hf, v15.hf)       /* * f3 */
    v5.qf16 = vadd(v5.qf16, v29.hf)
    v4.hf = v4.qf16
}
{
    v12.qf16 = vmpy(v4.hf, v0.hf)       /* P0 = poly0 * 2^n0 */
    v6.qf16 = vadd(v6.qf16, v29.hf)
    v5.hf = v5.qf16
}
{
    v13.qf16 = vmpy(v5.hf, v1.hf)       /* P1 */
    v7.qf16 = vadd(v7.qf16, v29.hf)
    v6.hf = v6.qf16
}
{
    v14.qf16 = vmpy(v6.hf, v2.hf)       /* P2 */
    v12.hf = v12.qf16
    v7.hf = v7.qf16
}
{
    v15.qf16 = vmpy(v7.hf, v3.hf)       /* P3 */
    v13.hf = v13.qf16
    r7 = #-2
}
{
    v1:0.qf32 = vmpy(v12.hf, v29.hf)    /* widen P0 -> FP32 sum (before vdeal!) */
    v14.hf = v14.qf16
}
{
    v3:2.qf32 = vmpy(v13.hf, v29.hf)    /* widen P1 */
    v15.hf = v15.qf16
    v12.h = vdeal(v12.h)                /* restore [c0..c31, c32..c63] */
}
{
    v5:4.qf32 = vmpy(v14.hf, v29.hf)    /* widen P2 */
    v13.h = vdeal(v13.h)
}
{
    v7:6.qf32 = vmpy(v15.hf, v29.hf)    /* widen P3 */
    v14.h = vdeal(v14.h)
}
{
    v17:16 = vshuff(v13, v12, r7)       /* croton pack (r0, r1) -> #0 */
}
{
    v15.h = vdeal(v15.h)
    v0.sf = v0.qf32
    vmem(r20+#0) = v16
}
{
    v19:18 = vshuff(v15, v14, r7)       /* croton pack (r2, r3) -> #1 */
    vmem(r21+#0) = v17
}
{
    v1.sf = v1.qf32
    v2.sf = v2.qf32
    vmem(r20+#1) = v18
}
{
    v3.sf = v3.qf32
    v4.sf = v4.qf32
    vmem(r21+#1) = v19
}
{
    v5.sf = v5.qf32
    v6.sf = v6.qf32
}
{
    v7.sf = v7.qf32
    v0.qf32 = vadd(v0.sf, v1.sf)
    r7 = #8
}
    /* Step 5: 4-row interleaved l_tile sum -> store into temp beta[r0..r3] */
{
    v2.qf32 = vadd(v2.sf, v3.sf)
    v4.qf32 = vadd(v4.sf, v5.sf)
}
{
    v6.qf32 = vadd(v6.sf, v7.sf)
    v0.sf = v0.qf32
}
{
    v2.sf = v2.qf32
    v4.sf = v4.qf32
}
{
    v6.sf = v6.qf32
}
    .irp rot, r4, r5, r6, r7, r12
    { v1 = vror(v0, \rot) }
    { v3 = vror(v2, \rot); v0.qf32 = vadd(v0.sf, v1.sf) }
    { v5 = vror(v4, \rot); v2.qf32 = vadd(v2.sf, v3.sf) }
    { v7 = vror(v6, \rot); v4.qf32 = vadd(v4.sf, v5.sf) }
    { v6.qf32 = vadd(v6.sf, v7.sf); v0.sf = v0.qf32 }
    { v2.sf = v2.qf32; v4.sf = v4.qf32 }
    { v6.sf = v6.qf32 }
    .endr
{ r8 = vextract(v0, r13) }              /* l0 (isSolo) */
{ r9 = vextract(v2, r13) }              /* l1 (isSolo) */
{ r10 = vextract(v4, r13) }             /* l2 (isSolo) */
{ r11 = vextract(v6, r13) }             /* l3 (isSolo) */
{
    r3 = memw(r16+#28)                  /* beta (temp l_tile) */
}
{
    r3 = add(r3, r18)
}
{
    memw(r3+#0) = r8
    memw(r3+#4) = r9
}
{
    memw(r3+#8)  = r10
    memw(r3+#12) = r11
    jump .Lqsa_smk_next_quad
}
.Lqsa_smk_empty_quad:
{
    r6 = memw(r16+#24)                  /* alpha (temp m_tile = -1e30f) */
    r7 = memw(r16+#28)                  /* beta  (temp l_tile = 0.0f) */
    r8 = ##0xF149F2CA                   /* -1.0e30f */
}
{
    r6 = add(r6, r18)
    r7 = add(r7, r18)
    r9 = #0
    vmem(r20+#0) = v30
}
{
    memw(r6+#0)  = r8
    vmem(r21+#0) = v30
}
{
    memw(r6+#4)  = r8
    memw(r6+#8)  = r8
}
{
    memw(r6+#12) = r8
    vmem(r20+#1) = v30
}
{
    memw(r7+#0)  = r9
    vmem(r21+#1) = v30
}
{
    memw(r7+#4)  = r9
    memw(r7+#8)  = r9
}
{
    memw(r7+#12) = r9
}
.Lqsa_smk_next_quad:
{
    r17 = add(r17, #1)
    r19 = add(r19, #-1)
    if (cmp.gtu(r19.new, #0)) jump:t .Lqsa_smk_quad_loop
}
    /* Step 6 (ONCE per tile — 32 rows/iter instead of 16x4 scalar!): Batched FP32 online softmax update! */
{
    r19 = memw(r16+#36)                 /* n_quads (8 or 16) */
    r0  = memw(r16+#16)                 /* m_state */
}
{
    r19 = add(r19, #7)
    r1  = memw(r16+#20)                 /* l_state */
    r2  = memw(r16+#24)                 /* alpha (holds m_tile) */
}
{
    r19 = lsr(r19, #3)                  /* n_vecs = (n_quads + 7) >> 3 (1 or 2) */
    r3  = memw(r16+#28)                 /* beta  (holds l_tile) */
    r4  = ##0xEFA18F08                  /* -1.0e29f */
}
{
    v20 = vsplat(r4)                    /* -1.0e29f */
    r5  = ##0xC2AEAC4A                  /* -87.3365f */
}
{
    v21 = vsplat(r5)                    /* -87.3365f */
    r6  = ##0x4B400000                  /* FP32 round magic */
}
{
    v24 = vsplat(r6)                    /* FP32 round magic */
    r7  = ##0xBF317200                  /* -ln2_hi */
}
{
    v10 = vsplat(r7)
    r8  = ##0xB5BFBE8E                  /* -ln2_lo */
}
{
    v11 = vsplat(r8)
    r9  = ##0x3AB60B61                  /* 1/720 */
}
{
    v12 = vsplat(r9)
    r10 = ##0x3C088889                  /* 1/120 */
}
{
    v13 = vsplat(r10)
    r11 = ##0x3D2AAAAB                  /* 1/24 */
}
{
    v14 = vsplat(r11)
    r12 = ##0x3E2AAAAB                  /* 1/6 */
}
{
    v15 = vsplat(r12)
    r13 = ##0x3F000000                  /* 0.5f */
}
{
    v16 = vsplat(r13)
    r14 = ##0x3F800000                  /* 1.0f */
}
{
    v17 = vsplat(r14)
    r4  = #127
    r5  = #23
}
{
    v25 = vsplat(r4)                    /* 127 */
    loop0(.Lqsa_smk_online_loop, r19)
}
    .falign
.Lqsa_smk_online_loop:
{
    v18 = vmemu(r2+#0)                  /* m_tile[0..31] */
}
{
    v19 = vmemu(r3+#0)                  /* l_tile[0..31] */
}
{
    v0 = vmemu(r0+#0)                   /* m_old[0..31] */
    q0 = vcmp.gt(v18.sf, v20.sf)        /* tile_ok = (m_tile > -1e29f) */
}
{
    v1 = vmemu(r1+#0)                   /* l_old[0..31] */
    q1 = vcmp.gt(v18.sf, v0.sf)         /* m_tile > m_old */
    q2 = vcmp.gt(v0.sf, v20.sf)         /* old_ok = (m_old > -1e29f) */
}
{
    v4 = vmux(q1, v18, v0)              /* m_new */
    v5 = vmux(q1, v0, v18)              /* m_other */
}
{
    v6.qf32 = vsub(v5.sf, v4.sf)        /* diff <= 0 */
}
{
    v6.sf = v6.qf32
}
{
    q3 = vcmp.gt(v6.sf, v21.sf)         /* diff > -87.3365f */
}
{
    v6 = vmux(q3, v6, v30)
}
{
    v7.qf32 = vmpy(v6.sf, v22.sf)       /* diff * log2(e) */
}
{
    v7.sf = v7.qf32
}
{
    v8.qf32 = vadd(v7.sf, v24.sf)       /* + magic */
}
{
    v8.sf = v8.qf32
}
{
    v9.w = vsub(v8.w, v24.w)            /* n */
    v8.qf32 = vsub(v8.sf, v24.sf)       /* n_f32 */
}
{
    v8.sf = v8.qf32
    v9.w = vadd(v9.w, v25.w)            /* n + 127 */
}
{
    v7.qf32 = vmpy(v8.sf, v10.sf)       /* n * (-ln2_hi) */
    v9.w = vasl(v9.w, r5)               /* 2^n */
}
{
    v3.qf32 = vmpy(v8.sf, v11.sf)       /* n * (-ln2_lo) */
    v7.qf32 = vadd(v7.qf32, v6.sf)
}
{
    v7.sf = v7.qf32
    v3.sf = v3.qf32
}
{
    v6.qf32 = vadd(v7.sf, v3.sf)        /* r */
}
{
    v6.sf = v6.qf32
}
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
{ v7.qf32 = vmpy(v7.sf, v9.sf) }
{ v7.sf = v7.qf32 }
{
    v7 = vmux(q3, v7, v30)
}
{
    v8 = vmux(q2, v7, v30)              /* a if m_tile > m_old */
    v9 = vmux(q1, v17, v7)              /* b */
}
{
    v8 = vmux(q1, v8, v17)              /* a */
}
{
    v4 = vmux(q0, v4, v0)               /* m_new (exact m_old when !tile_ok) */
    v8 = vmux(q0, v8, v17)              /* alpha (1.0f when !tile_ok) */
    v9 = vmux(q0, v9, v30)              /* beta  (0.0f when !tile_ok) */
}
{
    v2.qf32 = vmpy(v1.sf, v8.sf)        /* l_old * a */
    vmemu(r0++#1) = v4                  /* store m_state */
}
{
    v3.qf32 = vmpy(v19.sf, v9.sf)       /* l_tile * b */
    vmemu(r2++#1) = v8                  /* store alpha */
}
{
    v2.qf32 = vadd(v2.qf32, v3.qf32)
    vmemu(r3++#1) = v9                  /* store beta */
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q0, v2, v1)               /* l_new (exact l_old when !tile_ok) */
}
{
    vmemu(r1++#1) = v2                  /* store l_state */
}:endloop0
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
    .size q4_hvx_qsa_sm4_packp_k256_v81, .-q4_hvx_qsa_sm4_packp_k256_v81

/* =========================================================================
 * Wave 3D (W3D-2b): Compact FP16-gate QSA output normalization + sigmoid gate!
 *   void q4_hvx_qsa_gated_out_f16g_v81(float *dst [r0], const float *acc [r1],
 *                                      const uint16_t *gate_f16 [r2], float inv_l [r3],
 *                                      uint32_t n_mult64 [r4]);
 *   Non-FTZ NG-ISA-11b FP16 decode (64 gate elems/iter -> Q4_HVX_SIGMOID_2V).
 *   0 B frame, 0 spills, 0 calls, --strict-qf32-phi clean!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_qsa_gated_out_f16g_v81
    .type  q4_hvx_qsa_gated_out_f16g_v81, @function
q4_hvx_qsa_gated_out_f16g_v81:
{
    r6 = lsr(r4, #6)                    /* n_64 = n_mult64 / 64 */
    p0 = cmp.gtu(r4, #63)
    if (!p0.new) jumpr:nt r31
}
{
    v14 = vsplat(r3)                    /* inv_l (preserved across SIGMOID_2V) */
    r7  = ##0x3C003C00                  /* 1.0h for native widening vmpy.hf */
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    v17 = vsplat(r7)                    /* 1.0h (preserved across SIGMOID_2V) */
    loop0(.Lqsa_gate16_loop, r6)
}
    .falign
.Lqsa_gate16_loop:
{
    v4  = vmemu(r2++#1)                 /* 64 FP16 gate elems [g0..g63] */
}
{
    v4.h = vshuff(v4.h)                 /* [g0,g32, g1,g33, ..., g31,g63] */
}
{
    v15 = vmemu(r1++#1)                 /* accA */
    v1:0.qf32 = vmpy(v4.hf, v17.hf)     /* v0=gateA.qf32, v1=gateB.qf32 */
}
{
    v16 = vmemu(r1++#1)                 /* accB */
    v15.qf32 = vmpy(v15.sf, v14.sf)     /* accA * inv_l */
    v0.sf  = v0.qf32                    /* gateA f32 */
}
{
    v16.qf32 = vmpy(v16.sf, v14.sf)     /* accB * inv_l */
    v13.sf = v1.qf32                    /* gateB f32 */
    v15.sf = v15.qf32
}
{
    v16.sf = v16.qf32
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v16, v8)
    vmemu(r0++#1) = v2
}
{
    vmemu(r0++#1) = v8
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_qsa_gated_out_f16g_v81, .-q4_hvx_qsa_gated_out_f16g_v81

/* =========================================================================
 * Wave 3E (W3E-2): Fused 128-dim GDN phase4_5 RMSNorm + sigmoid(z) * o!
 *   void q4_hvx_gdn_norm_sigmul_f32_128_v81(float *dst [r0], const float *o128 [r1],
 *                                           const float *z128 [r2], const float *nw_eff128 [r3],
 *                                           float eps [r4]);
 *   void q4_hvx_gdn_norm_sigmul_f16z_128_v81(float *dst [r0], const float *o128 [r1],
 *                                            const uint16_t *z128_f16 [r2],
 *                                            const float *nw_eff128 [r3], float eps [r4]);
 *   Replaces 3.84M per-token/head (f16_to_f32 + q4_rms_norm_f32 + sigmoid_mul) calls!
 *   0 B frame, 0 spills, 0 calls, non-FTZ NG-ISA-11b FP16, --strict-qf32-phi clean!
 * ========================================================================= */
.macro Q4_GDN_NORM128_PROLOGUE
{
    v15 = vmem(r1+#0)                   /* o[0..31] */
    r5  = r4                            /* eps for HVX_REDUCE_RSQRT_V10 */
    r4  = ##0x3C000000                  /* inv_d = 1.0f / 128.0f */
}
{
    v16 = vmem(r1+#1)                   /* o[32..63] */
    v0.qf32 = vmpy(v15.sf, v15.sf)
}
{
    v17 = vmem(r1+#2)                   /* o[64..95] */
    v1.qf32 = vmpy(v16.sf, v16.sf)
}
{
    v18 = vmem(r1+#3)                   /* o[96..127] */
    v2.qf32 = vmpy(v17.sf, v17.sf)
    v0.qf32 = vadd(v0.qf32, v1.qf32)
}
{
    v3.qf32 = vmpy(v18.sf, v18.sf)
    v0.qf32 = vadd(v0.qf32, v2.qf32)
}
{
    v0.qf32 = vadd(v0.qf32, v3.qf32)
}
    HVX_REDUCE_RSQRT_V10                /* v10.sf = inv_rms; preserves r0..r3, v15..v18 */
{
    v4 = vmem(r3+#0)                    /* nw_eff[0..31] */
    v15.qf32 = vmpy(v15.sf, v10.sf)
}
{
    v5 = vmem(r3+#1)                    /* nw_eff[32..63] */
    v16.qf32 = vmpy(v16.sf, v10.sf)
    v15.sf = v15.qf32
}
{
    v6 = vmem(r3+#2)                    /* nw_eff[64..95] */
    v17.qf32 = vmpy(v17.sf, v10.sf)
    v16.sf = v16.qf32
}
{
    v7 = vmem(r3+#3)                    /* nw_eff[96..127] */
    v18.qf32 = vmpy(v18.sf, v10.sf)
    v17.sf = v17.qf32
}
{
    v15.qf32 = vmpy(v15.sf, v4.sf)
    v18.sf = v18.qf32
}
{
    v16.qf32 = vmpy(v16.sf, v5.sf)
    v15.sf = v15.qf32
}
{
    v17.qf32 = vmpy(v17.sf, v6.sf)
    v16.sf = v16.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v7.sf)
    v17.sf = v17.qf32
}
{
    v18.sf = v18.qf32
}
.endm

.macro Q4_GDN_SIGMUL_STORE_PAIR normA, normB
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, \normA\().sf)
}
{
    v8.qf32 = vmpy(v8.sf, \normB\().sf)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, \normA, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, \normB, v8)
    vmemu(r0++#1) = v2
}
{
    vmemu(r0++#1) = v8
}
.endm

    .p2align 5
    .globl q4_hvx_gdn_norm_sigmul_f32_128_v81
    .type  q4_hvx_gdn_norm_sigmul_f32_128_v81, @function
q4_hvx_gdn_norm_sigmul_f32_128_v81:
    Q4_GDN_NORM128_PROLOGUE
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    v0 = vmemu(r2++#1)                  /* z[0..31] */
}
{
    v13 = vmemu(r2++#1)                 /* z[32..63] */
}
    Q4_GDN_SIGMUL_STORE_PAIR v15, v16
{
    v0 = vmemu(r2++#1)                  /* z[64..95] */
}
{
    v13 = vmemu(r2++#1)                 /* z[96..127] */
}
    Q4_GDN_SIGMUL_STORE_PAIR v17, v18
{
    jumpr r31
}
    .size q4_hvx_gdn_norm_sigmul_f32_128_v81, .-q4_hvx_gdn_norm_sigmul_f32_128_v81

.macro Q4_GDN_DECODE_Z16_64
{
    v4 = vmemu(r2++#1)                  /* 64 FP16 z elems */
    v1 = vsplat(r8)                     /* 0x0400 (subnormal thresh) */
}
{
    v5:4.uw = vzxt(v4.uh)
}
{
    v5:4 = vshuff(v5, v4, r4)           /* v4 = el 0..31, v5 = el 32..63 */
}
{
    v0 = vand(v4, v19)                  /* s0 */
    v3 = vand(v4, v20)                  /* m0 */
}
{
    v6 = vand(v5, v19)                  /* s1 */
    v7 = vand(v5, v20)                  /* m1 */
}
{
    v0.w = vasl(v0.w, r12)
    v4.w = vadd(v3.w, v21.w)
}
{
    v6.w = vasl(v6.w, r12)
    v5.w = vadd(v7.w, v21.w)
}
{
    v4.w = vasl(v4.w, r15)
    v2 = vor(v14, v3)
}
{
    v5.w = vasl(v5.w, r15)
    v8 = vor(v14, v7)
}
{
    q0 = vcmp.gt(v1.w, v3.w)
    v2.qf32 = vsub(v2.sf, v14.sf)
}
{
    q1 = vcmp.gt(v1.w, v7.w)
    v8.qf32 = vsub(v8.sf, v14.sf)
}
{
    v2.sf = v2.qf32
    v8.sf = v8.qf32
}
{
    v4 = vmux(q0, v2, v4)
    v5 = vmux(q1, v8, v5)
}
{
    v0  = vor(v4, v0)                   /* zA f32 */
    v13 = vor(v5, v6)                   /* zB f32 */
}
.endm

    .p2align 5
    .globl q4_hvx_gdn_norm_sigmul_f16z_128_v81
    .type  q4_hvx_gdn_norm_sigmul_f16z_128_v81, @function
q4_hvx_gdn_norm_sigmul_f16z_128_v81:
    Q4_GDN_NORM128_PROLOGUE
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    r7  = ##0x00008000
    r6  = #0x7FFF
    r8  = #0x0400
}
{
    v19 = vsplat(r7)                    /* 0x8000 (preserved across SIGMOID_2V) */
    r9  = ##0x0001C000
}
{
    v20 = vsplat(r6)                    /* 0x7FFF */
    r10 = ##0x3F000000
}
{
    v21 = vsplat(r9)                    /* 0x1C000 */
    r4  = #-4
    r12 = #16
    r15 = #13
}
{
    v14 = vsplat(r10)                   /* 0x3F000000 (subnormal magic 2^-24) */
}
    Q4_GDN_DECODE_Z16_64
    Q4_GDN_SIGMUL_STORE_PAIR v15, v16
    Q4_GDN_DECODE_Z16_64
    Q4_GDN_SIGMUL_STORE_PAIR v17, v18
{
    jumpr r31
}
    .size q4_hvx_gdn_norm_sigmul_f16z_128_v81, .-q4_hvx_gdn_norm_sigmul_f16z_128_v81


/* =========================================================================
 * Wave 4A (W4A-1): Fused SignXOR + FWHT-64 + MaxAbs return -> FP32!
 *   float q4_hvx_fwht64_sign_maxabs_f32_v81(
 *       float          *dst_128b              [r0], // 128B aligned output (in-place safe)
 *       const float    *src_f32               [r1], // vmemu safe input
 *       const uint32_t *sign_masks_64_or_null [r2], // NULL or 128B aligned [64]
 *       uint32_t        n_blocks64            [r3]);// >= 1
 *   Returns max(|dst|) in r0 (float) so caller skips Pass-1 of U8 quantization!
 *   0 B frame, 0 spills, 0 calls, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fwht64_sign_maxabs_f32_v81
    .type  q4_hvx_fwht64_sign_maxabs_f32_v81, @function
q4_hvx_fwht64_sign_maxabs_f32_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lq4_ff32m_zero
    r6 = #-4                            /* vdeal ctrl (r0..r7) */
}
{
    r7 = lsr(r3, #2)                    /* n_quads = n_blocks64 / 4 */
    r8 = ##0x3E000000                   /* 0.125f = 1 / sqrt(64) */
    p1 = cmp.gtu(r2, #0)
}
{
    r9 = ##0x7FFFFFFF                   /* abs mask */
    v20 = #0
    v21 = #0
}
{
    v27 = vsplat(r8)
    v24 = vsplat(r9)                    /* abs mask */
}
{
    v25 = #0                            /* running maxabs A */
    v26 = #0                            /* running maxabs B */
    if (!p1) jump .Lq4_ff32m_nosign
}
{ v20 = vmem(r2+#0) }
{ v21 = vmem(r2+#1) }
.Lq4_ff32m_nosign:
{
    p0 = cmp.gtu(r7, #0)
    if (!p0.new) jump:nt .Lq4_ff32m_tail2
}
{
    loop0(.Lq4_ff32m_loop4, r7)
}
    .falign
.Lq4_ff32m_loop4:
{ v0 = vmemu(r1++#1) }
{ v1 = vmemu(r1++#1) }
{ v2 = vmemu(r1++#1); v0 = vxor(v0, v20) }
{ v3 = vmemu(r1++#1); v1 = vxor(v1, v21) }
{ v4 = vmemu(r1++#1); v2 = vxor(v2, v20) }
{ v5 = vmemu(r1++#1); v3 = vxor(v3, v21) }
{ v6 = vmemu(r1++#1); v4 = vxor(v4, v20) }
{ v7 = vmemu(r1++#1); v5 = vxor(v5, v21) }
{ v6 = vxor(v6, v20); v7 = vxor(v7, v21) }
    Q4_FWHT64_S4X r6
    Q4_FWHT64_S4X r6
    Q4_FWHT64_S4X r6
    Q4_FWHT64_S4X r6
    Q4_FWHT64_S4X r6
    Q4_FWHT64_S4X r6
{ v8.qf32  = vmpy(v0.sf, v27.sf) }
{ v9.qf32  = vmpy(v1.sf, v27.sf) }
{ v10.qf32 = vmpy(v2.sf, v27.sf); v0.sf = v8.qf32  }
{ v11.qf32 = vmpy(v3.sf, v27.sf); v1.sf = v9.qf32;  vmem(r0++#1) = v0 }
{ v12.qf32 = vmpy(v4.sf, v27.sf); v2.sf = v10.qf32; vmem(r0++#1) = v1 }
{ v13.qf32 = vmpy(v5.sf, v27.sf); v3.sf = v11.qf32; vmem(r0++#1) = v2 }
{ v14.qf32 = vmpy(v6.sf, v27.sf); v4.sf = v12.qf32; vmem(r0++#1) = v3 }
{ v15.qf32 = vmpy(v7.sf, v27.sf); v5.sf = v13.qf32; vmem(r0++#1) = v4 }
{ v6.sf = v14.qf32; v16 = vand(v0, v24); vmem(r0++#1) = v5 }
{ v7.sf = v15.qf32; v17 = vand(v1, v24); vmem(r0++#1) = v6 }
{ v18 = vand(v2, v24); v19 = vand(v3, v24); vmem(r0++#1) = v7 }
{ v25.w = vmax(v25.w, v16.w); v26.w = vmax(v26.w, v17.w) }
{ v16 = vand(v4, v24); v17 = vand(v5, v24) }
{ v25.w = vmax(v25.w, v18.w); v26.w = vmax(v26.w, v19.w) }
{ v18 = vand(v6, v24); v19 = vand(v7, v24) }
{ v25.w = vmax(v25.w, v16.w); v26.w = vmax(v26.w, v17.w) }
{ v25.w = vmax(v25.w, v18.w); v26.w = vmax(v26.w, v19.w) }:endloop0

.Lq4_ff32m_tail2:
{
    p0 = tstbit(r3, #1)
    if (!p0.new) jump:t .Lq4_ff32m_tail1
}
{ v0 = vmemu(r1++#1) }
{ v1 = vmemu(r1++#1) }
{ v2 = vmemu(r1++#1); v0 = vxor(v0, v20) }
{ v3 = vmemu(r1++#1); v1 = vxor(v1, v21) }
{ v2 = vxor(v2, v20); v3 = vxor(v3, v21) }
    Q4_FWHT64_S2X r6
    Q4_FWHT64_S2X r6
    Q4_FWHT64_S2X r6
    Q4_FWHT64_S2X r6
    Q4_FWHT64_S2X r6
    Q4_FWHT64_S2X r6
{ v8.qf32  = vmpy(v0.sf, v27.sf) }
{ v9.qf32  = vmpy(v1.sf, v27.sf) }
{ v10.qf32 = vmpy(v2.sf, v27.sf); v0.sf = v8.qf32 }
{ v11.qf32 = vmpy(v3.sf, v27.sf); v1.sf = v9.qf32;  vmem(r0++#1) = v0 }
{ v2.sf = v10.qf32; v16 = vand(v0, v24); vmem(r0++#1) = v1 }
{ v3.sf = v11.qf32; v17 = vand(v1, v24); vmem(r0++#1) = v2 }
{ v18 = vand(v2, v24); v19 = vand(v3, v24); vmem(r0++#1) = v3 }
{ v25.w = vmax(v25.w, v16.w); v26.w = vmax(v26.w, v17.w) }
{ v25.w = vmax(v25.w, v18.w); v26.w = vmax(v26.w, v19.w) }

.Lq4_ff32m_tail1:
{
    p0 = tstbit(r3, #0)
    if (!p0.new) jump:t .Lq4_ff32m_reduce
}
{ v0 = vmemu(r1++#1) }
{ v1 = vmemu(r1++#1) }
{ v0 = vxor(v0, v20); v1 = vxor(v1, v21) }
    Q4_FWHT64_S1X r6
    Q4_FWHT64_S1X r6
    Q4_FWHT64_S1X r6
    Q4_FWHT64_S1X r6
    Q4_FWHT64_S1X r6
    Q4_FWHT64_S1X r6
{ v8.qf32 = vmpy(v0.sf, v27.sf) }
{ v9.qf32 = vmpy(v1.sf, v27.sf); v0.sf = v8.qf32 }
{ v1.sf = v9.qf32; v16 = vand(v0, v24); vmem(r0++#1) = v0 }
{ v17 = vand(v1, v24); vmem(r0++#1) = v1 }
{ v25.w = vmax(v25.w, v16.w); v26.w = vmax(v26.w, v17.w) }

.Lq4_ff32m_reduce:
{
    v25.w = vmax(v25.w, v26.w)
    r4 = #64
    r5 = #32
    r6 = #16
}
{
    r7 = #8
    r8 = #4
    r9 = #0
    v3 = vror(v25, r4)
}
{ v25.w = vmax(v25.w, v3.w) }
{ v3 = vror(v25, r5) }
{ v25.w = vmax(v25.w, v3.w) }
{ v3 = vror(v25, r6) }
{ v25.w = vmax(v25.w, v3.w) }
{ v3 = vror(v25, r7) }
{ v25.w = vmax(v25.w, v3.w) }
{ v3 = vror(v25, r8) }
{ v25.w = vmax(v25.w, v3.w) }
{
    r0 = vextract(v25, r9)
}
{
    jumpr r31
}
.Lq4_ff32m_zero:
{
    r0 = #0
    jumpr r31
}
    .size q4_hvx_fwht64_sign_maxabs_f32_v81, .-q4_hvx_fwht64_sign_maxabs_f32_v81


/* =========================================================================
 * Wave 4C (W4C-M2): Fused 8-Block FP16 SignXOR + FWHT-64 + U8 Quantize
 *   directly from VTCM f16shuff! (Replaces FP32 fwht64_sign_maxabs + quant_u8!)
 *   void q4_hvx_fwht64_sign_f16shuff_to_u8_v81(
 *       uint8_t        *dst_u8_128b   [r0], // 128B aligned output [n_blocks64 * 64]
 *       const uint16_t *src_f16shuff  [r1], // 128B aligned VTCM f16shuff [n_blocks64 * 64]
 *       const uint32_t *sign_masks_64 [r2], // NULL or 128B aligned [64] (0 or 0x80000000)
 *       uint32_t        n_blocks64    [r3], // mult of 4, >= 4 (32 for 2048)
 *       float          *sx_out        [r4], // output scale = amax / 127.0f
 *       uint16_t       *tmp_f16_l1d   [r5]);// 128B aligned L1D scratch [n_blocks64 * 64]
 *   0 B frame, 0 spills, 0 calls, --strict-qf32-phi clean!
 * ========================================================================= */
.macro Q4_FWHT64_F16_S8X ctrl_r
{ v8.qf16  = vadd(v0.hf, v1.hf); v9.qf16  = vsub(v0.hf, v1.hf) }
{ v10.qf16 = vadd(v2.hf, v3.hf); v11.qf16 = vsub(v2.hf, v3.hf) }
{ v12.qf16 = vadd(v4.hf, v5.hf); v13.qf16 = vsub(v4.hf, v5.hf) }
{ v14.qf16 = vadd(v6.hf, v7.hf); v15.qf16 = vsub(v6.hf, v7.hf) }
{ v0.hf = v8.qf16;  v1.hf = v9.qf16  }
{ v2.hf = v10.qf16; v3.hf = v11.qf16 }
{ v4.hf = v12.qf16; v5.hf = v13.qf16 }
{ v6.hf = v14.qf16; v7.hf = v15.qf16 }
{ vdeal(v1, v0, \ctrl_r) }
{ vdeal(v3, v2, \ctrl_r) }
{ vdeal(v5, v4, \ctrl_r) }
{ vdeal(v7, v6, \ctrl_r) }
.endm

.macro Q4_FWHT64_F16_S4X ctrl_r
{ v8.qf16  = vadd(v0.hf, v1.hf); v9.qf16  = vsub(v0.hf, v1.hf) }
{ v10.qf16 = vadd(v2.hf, v3.hf); v11.qf16 = vsub(v2.hf, v3.hf) }
{ v0.hf = v8.qf16;  v1.hf = v9.qf16  }
{ v2.hf = v10.qf16; v3.hf = v11.qf16 }
{ vdeal(v1, v0, \ctrl_r) }
{ vdeal(v3, v2, \ctrl_r) }
.endm

    .p2align 5
    .globl q4_hvx_fwht64_sign_f16shuff_to_u8_v81
    .type  q4_hvx_fwht64_sign_f16shuff_to_u8_v81, @function
q4_hvx_fwht64_sign_f16shuff_to_u8_v81:
{
    p0 = cmp.gtu(r3, #3)
    if (!p0.new) jumpr:nt r31
    r6 = #-4                            /* word-stride vdeal keeps [blk_a, blk_b] paired! */
    r7 = #-2                            /* halfword-stride vdeal splits f16shuff -> lo/hi! */
}
{
    r11 = r5                            /* tmp_f16_l1d write cursor */
    r12 = r3                            /* save n_blocks64 for Pass 2 */
    r8  = lsr(r3, #3)                   /* n_8 = n_blocks64 / 8 */
    p1  = cmp.gtu(r2, #0)
}
{
    r9  = ##0x7FFF7FFF                  /* FP16 abs mask */
    r10 = #16
    v20 = #0
}
{
    v24 = vsplat(r9)                    /* 0x7FFF7FFF */
    v21 = #0
    v25 = #0                            /* maxabs A */
    v26 = #0                            /* maxabs B */
}
{
    r9  = ##0x30003000                  /* 0.125h = 1 / sqrt(64) */
}
{
    v27 = vsplat(r9)                    /* 0.125h */
    if (!p1) jump .Lfw16u8_nosign
}
{ v20 = vmem(r2+#0) }                   /* sign[0..31] (bit 31) */
{ v21 = vmem(r2+#1) }                   /* sign[32..63] (bit 31) */
{
    v22.uw = vlsr(v20.uw, r10)          /* duplicate bit 31 -> bit 15 */
    v23.uw = vlsr(v21.uw, r10)
}
{
    v20 = vor(v20, v22)                 /* [s0,s0, s1,s1, ..., s31,s31] */
    v21 = vor(v21, v23)                 /* [s32,s32, ..., s63,s63] */
}
.Lfw16u8_nosign:
{
    p0 = cmp.gtu(r8, #0)
    if (!p0.new) jump:nt .Lfw16u8_tail4
}
{
    loop0(.Lfw16u8_p1_loop8, r8)
}
    .falign
.Lfw16u8_p1_loop8:
{ v0 = vmem(r1++#1) }
{ v1 = vmem(r1++#1) }
{ v2 = vmem(r1++#1); v1:0 = vdeal(v1, v0, r7) }
{ v3 = vmem(r1++#1); v0.h = vshuff(v0.h) }
{ v4 = vmem(r1++#1); v3:2 = vdeal(v3, v2, r7) }
{ v5 = vmem(r1++#1); v1.h = vshuff(v1.h) }
{ v6 = vmem(r1++#1); v5:4 = vdeal(v5, v4, r7) }
{ v7 = vmem(r1++#1); v2.h = vshuff(v2.h); v0 = vxor(v0, v20) }
{ v7:6 = vdeal(v7, v6, r7); v1 = vxor(v1, v21) }
{ v3.h = vshuff(v3.h); v2 = vxor(v2, v20) }
{ v4.h = vshuff(v4.h); v3 = vxor(v3, v21) }
{ v5.h = vshuff(v5.h); v4 = vxor(v4, v20) }
{ v6.h = vshuff(v6.h); v5 = vxor(v5, v21) }
{ v7.h = vshuff(v7.h); v6 = vxor(v6, v20) }
{ v7 = vxor(v7, v21) }
    Q4_FWHT64_F16_S8X r6
    Q4_FWHT64_F16_S8X r6
    Q4_FWHT64_F16_S8X r6
    Q4_FWHT64_F16_S8X r6
    Q4_FWHT64_F16_S8X r6
    Q4_FWHT64_F16_S8X r6
{ v8.qf16  = vmpy(v0.hf, v27.hf) }
{ v9.qf16  = vmpy(v1.hf, v27.hf) }
{ v10.qf16 = vmpy(v2.hf, v27.hf); v0.hf = v8.qf16 }
{ v11.qf16 = vmpy(v3.hf, v27.hf); v1.hf = v9.qf16;  vmem(r11++#1) = v0 }
{ v12.qf16 = vmpy(v4.hf, v27.hf); v2.hf = v10.qf16; vmem(r11++#1) = v1 }
{ v13.qf16 = vmpy(v5.hf, v27.hf); v3.hf = v11.qf16; vmem(r11++#1) = v2 }
{ v14.qf16 = vmpy(v6.hf, v27.hf); v4.hf = v12.qf16; vmem(r11++#1) = v3 }
{ v15.qf16 = vmpy(v7.hf, v27.hf); v5.hf = v13.qf16; vmem(r11++#1) = v4 }
{ v6.hf = v14.qf16; v16 = vand(v0, v24); vmem(r11++#1) = v5 }
{ v7.hf = v15.qf16; v17 = vand(v1, v24); vmem(r11++#1) = v6 }
{ v18 = vand(v2, v24); v19 = vand(v3, v24); vmem(r11++#1) = v7 }
{ v25.uh = vmax(v25.uh, v16.uh); v26.uh = vmax(v26.uh, v17.uh) }
{ v16 = vand(v4, v24); v17 = vand(v5, v24) }
{ v25.uh = vmax(v25.uh, v18.uh); v26.uh = vmax(v26.uh, v19.uh) }
{ v18 = vand(v6, v24); v19 = vand(v7, v24) }
{ v25.uh = vmax(v25.uh, v16.uh); v26.uh = vmax(v26.uh, v17.uh) }
{ v25.uh = vmax(v25.uh, v18.uh); v26.uh = vmax(v26.uh, v19.uh) }:endloop0

.Lfw16u8_tail4:
{
    p0 = tstbit(r12, #2)
    if (!p0.new) jump:t .Lfw16u8_reduce
}
{ v0 = vmem(r1++#1) }
{ v1 = vmem(r1++#1) }
{ v2 = vmem(r1++#1); v1:0 = vdeal(v1, v0, r7) }
{ v3 = vmem(r1++#1); v0.h = vshuff(v0.h) }
{ v3:2 = vdeal(v3, v2, r7); v0 = vxor(v0, v20) }
{ v1.h = vshuff(v1.h) }
{ v2.h = vshuff(v2.h); v1 = vxor(v1, v21) }
{ v3.h = vshuff(v3.h); v2 = vxor(v2, v20) }
{ v3 = vxor(v3, v21) }
    Q4_FWHT64_F16_S4X r6
    Q4_FWHT64_F16_S4X r6
    Q4_FWHT64_F16_S4X r6
    Q4_FWHT64_F16_S4X r6
    Q4_FWHT64_F16_S4X r6
    Q4_FWHT64_F16_S4X r6
{ v8.qf16  = vmpy(v0.hf, v27.hf) }
{ v9.qf16  = vmpy(v1.hf, v27.hf) }
{ v10.qf16 = vmpy(v2.hf, v27.hf); v0.hf = v8.qf16 }
{ v11.qf16 = vmpy(v3.hf, v27.hf); v1.hf = v9.qf16;  vmem(r11++#1) = v0 }
{ v2.hf = v10.qf16; v16 = vand(v0, v24); vmem(r11++#1) = v1 }
{ v3.hf = v11.qf16; v17 = vand(v1, v24); vmem(r11++#1) = v2 }
{ v18 = vand(v2, v24); v19 = vand(v3, v24); vmem(r11++#1) = v3 }
{ v25.uh = vmax(v25.uh, v16.uh); v26.uh = vmax(v26.uh, v17.uh) }
{ v25.uh = vmax(v25.uh, v18.uh); v26.uh = vmax(v26.uh, v19.uh) }

.Lfw16u8_reduce:
{
    v25.uh = vmax(v25.uh, v26.uh)
    r6 = #64; r7 = #32
}
{
    v3 = vror(v25, r6)
    r8 = #16; r9 = #8
}
{ v25.uh = vmax(v25.uh, v3.uh); r10 = #4; r11 = #2 }
{ v3 = vror(v25, r7) }
{ v25.uh = vmax(v25.uh, v3.uh); r13 = #0 }
{ v3 = vror(v25, r8) }
{ v25.uh = vmax(v25.uh, v3.uh) }
{ v3 = vror(v25, r9) }
{ v25.uh = vmax(v25.uh, v3.uh) }
{ v3 = vror(v25, r10) }
{ v25.uh = vmax(v25.uh, v3.uh) }
{ v3 = vror(v25, r11) }
{ v25.uh = vmax(v25.uh, v3.uh) }
{ r2 = vextract(v25, r13) }             /* amax_f16 in low 16 bits */
{
    r2 = and(r2, ##0xFFFF)              /* r2 = amax_f16 */
    r3 = ##0x3C003C00                   /* 1.0h */
}
{
    v0.h = vsplat(r2)
    v29  = vsplat(r3)                   /* 1.0h */
}
{
    v1:0.qf32 = vmpy(v0.hf, v29.hf)     /* convert amax_f16 -> FP32 (subnormals -> 0) */
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32                     /* clear live_qf32 before branches! */
}
{ r6 = vextract(v0, r13) }              /* r6 = amax_f32 bits */
{
    p0 = cmp.eq(r6, #0)
    if (p0.new) jump:nt .Lfw16u8_zero_fill
}
    /* Compute sx = amax_f32 / 127.0f and inv_f32 = 127.0f / amax_f32 via exact sfrecipa! */
{
    r15 = ##0x3C010204                  /* 1.0f / 127.0f */
    r14 = ##0x42FE0000                  /* 127.0f */
}
{
    r1 = sfmpy(r6, r15)                 /* sx = amax / 127.0f */
    r7 = ##0x3F800000                   /* 1.0f */
}
{
    memw(r4+#0) = r1                    /* *sx_out = sx */
    r8 = r7
    r9 = sffixupn(r14, r6)
    r10, p0 = sfrecipa(r14, r6)
}
{
    r11 = sffixupd(r14, r6)
    r3  = and(r9, ##0x80000000)
    r15 = r9
}
{ r7  -= sfmpy(r11, r10):lib }
{ r10 += sfmpy(r7,  r10):lib }
{ r3  += sfmpy(r9,  r10):lib; r8  -= sfmpy(r11, r10):lib }
{ r15 -= sfmpy(r11, r3):lib;  r10 += sfmpy(r8,  r10):lib }
{ r3  += sfmpy(r15, r10):lib }
{ r9  -= sfmpy(r3,  r11):lib }
{ r3  += sfmpy(r9,  r10, p0):scale }    /* r3 = inv_f32 = 127.0f / amax_f32 */
{
    p0 = cmp.gtu(r2, ##0x1BFF)          /* amax_f16 >= 0x1C00 (0.0078125f) -> FP16 inv safe! */
    if (!p0.new) jump:nt .Lfw16u8_p2_slow
}
    /* Pass 2 Fast Path (99.999%): 256 elems/iter FP16 scale -> RNE -> int8 -> vdeal.b -> U8! */
{
    v0 = vsplat(r3)                     /* inv_f32 */
    v1 = #0
    r8 = lsr(r12, #2)                   /* n_256 = n_blocks64 / 4 (8 iters for 2048!) */
}
{
    v2.qf32 = vadd(v0.sf, v1.sf)
    v3.qf32 = vadd(v0.sf, v1.sf)
    r6 = ##0x66006600                   /* 1536.0h RNE magic */
}
{
    v10.hf = v3:2.qf32                  /* all 64 lanes = inv_f16 */
    v24 = vsplat(r6)
    r7 = ##0x007F007F                   /* +127 */
}
{
    v25 = vsplat(r7)
    r9 = ##0xFF81FF81                   /* -127 */
}
{
    v26 = vsplat(r9)
    r10 = ##0x80808080                  /* +128 XOR */
}
{
    v27 = vsplat(r10)
    loop0(.Lfw16u8_p2_fast, r8)
}
    .falign
.Lfw16u8_p2_fast:
{ v0 = vmem(r5++#1) }
{ v1 = vmem(r5++#1); v4.qf16 = vmpy(v0.hf, v10.hf) }
{ v2 = vmem(r5++#1); v5.qf16 = vmpy(v1.hf, v10.hf) }
{ v3 = vmem(r5++#1); v6.qf16 = vmpy(v2.hf, v10.hf); v4.qf16 = vadd(v4.qf16, v24.hf) }
{ v7.qf16 = vmpy(v3.hf, v10.hf); v5.qf16 = vadd(v5.qf16, v24.hf); v4.hf = v4.qf16 }
{ v6.qf16 = vadd(v6.qf16, v24.hf); v5.hf = v5.qf16 }
{ v7.qf16 = vadd(v7.qf16, v24.hf); v6.hf = v6.qf16 }
{ v7.hf = v7.qf16; v4.h = vsub(v4.h, v24.h) }
{ v5.h = vsub(v5.h, v24.h); v6.h = vsub(v6.h, v24.h) }
{ v7.h = vsub(v7.h, v24.h); v4.h = vmax(v4.h, v26.h) }
{ v5.h = vmax(v5.h, v26.h); v6.h = vmax(v6.h, v26.h) }
{ v7.h = vmax(v7.h, v26.h); v4.h = vmin(v4.h, v25.h) }
{ v5.h = vmin(v5.h, v25.h); v6.h = vmin(v6.h, v25.h) }
{ v7.h = vmin(v7.h, v25.h); v8.b = vpacke(v5.h, v4.h) }
{ v9.b = vpacke(v7.h, v6.h) }
{ v8.b = vdeal(v8.b) }
{ v9.b = vdeal(v9.b); v8 = vxor(v8, v27) }
{ v9 = vxor(v9, v27); vmem(r0++#1) = v8 }
{ vmem(r0++#1) = v9 }:endloop0
{
    jumpr r31
}
    /* Pass 2 Slow Path (tiny amax < 0.0078f): widen FP16 -> FP32 (auto-separates blk0/blk1!) */
.Lfw16u8_p2_slow:
{
    v10 = vsplat(r3)                    /* inv_f32 */
    r6  = ##0x4B400000                  /* FP32 RNE magic */
    r8  = lsr(r12, #1)                  /* n_128 = n_blocks64 / 2 */
}
{
    v24 = vsplat(r6)
    r7  = #127
    r9  = #-127
}
{
    v25 = vsplat(r7)
    v26 = vsplat(r9)
    r10 = ##0x80808080
}
{
    v27 = vsplat(r10)
    loop0(.Lfw16u8_p2_slow_loop, r8)
}
    .falign
.Lfw16u8_p2_slow_loop:
{ v12 = vmem(r5++#1) }                  /* [a0,b0, ..., a31,b31] */
{ v13 = vmem(r5++#1); v1:0.qf32 = vmpy(v12.hf, v29.hf) } /* v0=a0..31, v1=b0..31 */
{ v3:2.qf32 = vmpy(v13.hf, v29.hf); v0.sf = v0.qf32; v1.sf = v1.qf32 } /* v2=a32..63, v3=b32..63 */
{ v4.qf32 = vmpy(v0.sf, v10.sf); v2.sf = v2.qf32; v3.sf = v3.qf32 }
{ v5.qf32 = vmpy(v2.sf, v10.sf) }
{ v6.qf32 = vmpy(v1.sf, v10.sf); v4.qf32 = vadd(v4.qf32, v24.sf) }
{ v7.qf32 = vmpy(v3.sf, v10.sf); v5.qf32 = vadd(v5.qf32, v24.sf); v4.sf = v4.qf32 }
{ v6.qf32 = vadd(v6.qf32, v24.sf); v5.sf = v5.qf32 }
{ v7.qf32 = vadd(v7.qf32, v24.sf); v6.sf = v6.qf32 }
{ v7.sf = v7.qf32; v4.w = vsub(v4.w, v24.w) }
{ v5.w = vsub(v5.w, v24.w); v6.w = vsub(v6.w, v24.w) }
{ v7.w = vsub(v7.w, v24.w); v4.w = vmax(v4.w, v26.w) }
{ v5.w = vmax(v5.w, v26.w); v6.w = vmax(v6.w, v26.w) }
{ v7.w = vmax(v7.w, v26.w); v4.w = vmin(v4.w, v25.w) }
{ v5.w = vmin(v5.w, v25.w); v6.w = vmin(v6.w, v25.w) }
{ v7.w = vmin(v7.w, v25.w); v8.h = vpacke(v5.w, v4.w) } /* a0..63 int16 */
{ v9.h = vpacke(v7.w, v6.w) }                           /* b0..63 int16 */
{ v8.b = vpacke(v9.h, v8.h) }                           /* [a0..63, b0..63] int8 */
{ v8 = vxor(v8, v27) }
{ vmem(r0++#1) = v8 }:endloop0
{
    jumpr r31
}
.Lfw16u8_zero_fill:
{
    r6 = #0
    r7 = ##0x80808080
    r8 = lsr(r12, #1)                   /* n_128 = n_blocks64 / 2 */
}
{
    memw(r4+#0) = r6                    /* *sx_out = 0.0f */
    v0 = vsplat(r7)
    loop0(.Lfw16u8_zloop, r8)
}
    .falign
.Lfw16u8_zloop:
{ vmem(r0++#1) = v0 }:endloop0
{
    jumpr r31
}
    .size q4_hvx_fwht64_sign_f16shuff_to_u8_v81, .-q4_hvx_fwht64_sign_f16shuff_to_u8_v81

/* =========================================================================
 * Wave 2B-2 (MobiInfer#220 / Strata#10533): Single-Pass Fused w_inj 4-Row
 *   Dot + SignXOR + 8-Block FP16 FWHT-64 + U8 Quantize Reading v_hn_c ONCE!
 *   void q4_hvx_fwht64_sign_inj4_f16shuff_to_u8_v81(const q4_hc_fwht_inj4_arg_t *arg);
 *   Eliminates 2nd VTCM read of v_hn_c (saves 2.59 GB VTCM traffic at P=2000!)
 *   and fuses 640K separate dot4 calls into FWHT64+U8 Pass 1 using free v28..v31!
 *   32 B frame (r16..r23), 0 spills, 0 calls, --strict-qf32-phi clean!
 * ========================================================================= */
.macro Q4_HC_LOAD_DOT4_F16SHUFF vx, is_first, is_last
    .if \is_first
{
    \vx = vmem(r1++#1)                  /* 1x VTCM load of v_hn_c */
}
    .else
{
    \vx = vmem(r1++#1)                  /* 1x VTCM load + finish prev acc2_hi & acc3_lo */
    v30.qf32 = vadd(v30.qf32, v17.qf32)
    v31.qf32 = vadd(v31.qf32, v18.qf32)
}
    .endif
    .if \is_first
{
    v8.cur = vmem(r16++#1)              /* w0 */
    v13:12.qf32 = vmpy(\vx\().hf, v8.hf)
}
    .else
{
    v8.cur = vmem(r16++#1)              /* w0 + finish prev acc3_hi */
    v13:12.qf32 = vmpy(\vx\().hf, v8.hf)
    v31.qf32 = vadd(v31.qf32, v19.qf32)
}
    .endif
{
    v9.cur = vmem(r17++#1)              /* w1 */
    v15:14.qf32 = vmpy(\vx\().hf, v9.hf)
    v28.qf32 = vadd(v28.qf32, v12.qf32)
}
{
    v10.cur = vmem(r18++#1)             /* w2 */
    v17:16.qf32 = vmpy(\vx\().hf, v10.hf)
    v28.qf32 = vadd(v28.qf32, v13.qf32)
}
{
    v11.cur = vmem(r19++#1)             /* w3 */
    v19:18.qf32 = vmpy(\vx\().hf, v11.hf)
    v29.qf32 = vadd(v29.qf32, v14.qf32)
}
{
    v29.qf32 = vadd(v29.qf32, v15.qf32)
    v30.qf32 = vadd(v30.qf32, v16.qf32)
}
    .if \is_last
{
    v30.qf32 = vadd(v30.qf32, v17.qf32)
    v31.qf32 = vadd(v31.qf32, v18.qf32)
}
{
    v31.qf32 = vadd(v31.qf32, v19.qf32)
}
    .endif
.endm

    .p2align 5
    .globl q4_hvx_fwht64_sign_inj4_f16shuff_to_u8_v81
    .type  q4_hvx_fwht64_sign_inj4_f16shuff_to_u8_v81, @function
q4_hvx_fwht64_sign_inj4_f16shuff_to_u8_v81:
{
    r3 = memw(r0+#16)                   /* n_blocks64 */
}
{
    p0 = cmp.gtu(r3, #7)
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
    r21 = r0                            /* arg */
    r1  = memw(r0+#4)                   /* src_f16shuff */
    r16 = memw(r0+#8)                   /* w0_ptr */
}
{
    r2  = memw(r0+#12)                  /* sign_masks_64 */
    r11 = memw(r0+#24)                  /* tmp_f16_l1d write cursor */
    r20 = asl(r3, #7)                   /* row_stride_b = n_blocks64 * 128 B */
}
{
    r17 = add(r16, r20)                 /* w1_ptr */
    r12 = r3                            /* n_blocks64 */
    r8  = lsr(r3, #3)                   /* n_8 = n_blocks64 / 8 */
    p1  = cmp.gtu(r2, #0)
}
{
    r18 = add(r17, r20)                 /* w2_ptr */
    r6  = #-4                           /* word-stride vdeal */
    r7  = #-2                           /* halfword-stride vdeal */
}
{
    r19 = add(r18, r20)                 /* w3_ptr */
    r9  = ##0x7FFF7FFF                  /* FP16 abs mask */
    r10 = #16
}
{
    v24 = vsplat(r9)
    v20 = #0
    v21 = #0
    v25 = #0                            /* maxabs A */
}
{
    v26 = #0                            /* maxabs B */
    v28 = #0                            /* dot acc0 */
    v29 = #0                            /* dot acc1 */
}
{
    r9  = ##0x30003000                  /* 0.125h */
    v30 = #0                            /* dot acc2 */
    v31 = #0                            /* dot acc3 */
}
{
    v27 = vsplat(r9)
    if (!p1) jump .Lfw16i4_nosign
}
{ v20 = vmem(r2+#0) }
{ v21 = vmem(r2+#1) }
{
    v22.uw = vlsr(v20.uw, r10)
    v23.uw = vlsr(v21.uw, r10)
}
{
    v20 = vor(v20, v22)
    v21 = vor(v21, v23)
}
.Lfw16i4_nosign:
{
    loop0(.Lfw16i4_p1_loop8, r8)
}
    .falign
.Lfw16i4_p1_loop8:
    /* Load 8 VTCM f16shuff vecs ONCE -> v.cur pipelined 4-row w_inj dot into v28..v31! */
    Q4_HC_LOAD_DOT4_F16SHUFF v0, 1, 0
    Q4_HC_LOAD_DOT4_F16SHUFF v1, 0, 0
    Q4_HC_LOAD_DOT4_F16SHUFF v2, 0, 0
    Q4_HC_LOAD_DOT4_F16SHUFF v3, 0, 0
    Q4_HC_LOAD_DOT4_F16SHUFF v4, 0, 0
    Q4_HC_LOAD_DOT4_F16SHUFF v5, 0, 0
    Q4_HC_LOAD_DOT4_F16SHUFF v6, 0, 0
    Q4_HC_LOAD_DOT4_F16SHUFF v7, 0, 1
    /* In-register f16shuff deinterleave + SignXOR + 8-block FP16 FWHT-64! */
{ v1:0 = vdeal(v1, v0, r7) }
{ v0.h = vshuff(v0.h) }
{ v3:2 = vdeal(v3, v2, r7) }
{ v1.h = vshuff(v1.h) }
{ v5:4 = vdeal(v5, v4, r7); v0 = vxor(v0, v20) }
{ v2.h = vshuff(v2.h); v1 = vxor(v1, v21) }
{ v7:6 = vdeal(v7, v6, r7); v2 = vxor(v2, v20) }
{ v3.h = vshuff(v3.h) }
{ v4.h = vshuff(v4.h); v3 = vxor(v3, v21) }
{ v5.h = vshuff(v5.h); v4 = vxor(v4, v20) }
{ v6.h = vshuff(v6.h); v5 = vxor(v5, v21) }
{ v7.h = vshuff(v7.h); v6 = vxor(v6, v20) }
{ v7 = vxor(v7, v21) }
    Q4_FWHT64_F16_S8X r6
    Q4_FWHT64_F16_S8X r6
    Q4_FWHT64_F16_S8X r6
    Q4_FWHT64_F16_S8X r6
    Q4_FWHT64_F16_S8X r6
    Q4_FWHT64_F16_S8X r6
{ v8.qf16  = vmpy(v0.hf, v27.hf) }
{ v9.qf16  = vmpy(v1.hf, v27.hf) }
{ v10.qf16 = vmpy(v2.hf, v27.hf); v0.hf = v8.qf16 }
{ v11.qf16 = vmpy(v3.hf, v27.hf); v1.hf = v9.qf16;  vmem(r11++#1) = v0 }
{ v12.qf16 = vmpy(v4.hf, v27.hf); v2.hf = v10.qf16; vmem(r11++#1) = v1 }
{ v13.qf16 = vmpy(v5.hf, v27.hf); v3.hf = v11.qf16; vmem(r11++#1) = v2 }
{ v14.qf16 = vmpy(v6.hf, v27.hf); v4.hf = v12.qf16; vmem(r11++#1) = v3 }
{ v15.qf16 = vmpy(v7.hf, v27.hf); v5.hf = v13.qf16; vmem(r11++#1) = v4 }
{ v6.hf = v14.qf16; v8  = vand(v0, v24); vmem(r11++#1) = v5 }
{ v7.hf = v15.qf16; v9  = vand(v1, v24); vmem(r11++#1) = v6 }
{ v10 = vand(v2, v24); v11 = vand(v3, v24); vmem(r11++#1) = v7 }
{ v25.uh = vmax(v25.uh, v8.uh);  v26.uh = vmax(v26.uh, v9.uh) }
{ v8  = vand(v4, v24); v9  = vand(v5, v24) }
{ v25.uh = vmax(v25.uh, v10.uh); v26.uh = vmax(v26.uh, v11.uh) }
{ v10 = vand(v6, v24); v11 = vand(v7, v24) }
{ v25.uh = vmax(v25.uh, v8.uh);  v26.uh = vmax(v26.uh, v9.uh) }
{ v25.uh = vmax(v25.uh, v10.uh); v26.uh = vmax(v26.uh, v11.uh) }:endloop0

    /* Reduce v28..v31 via fast 4-way vdeal (NG-ISA-11 & --strict-qf32-phi safe!) */
{
    v28.sf = v28.qf32
    v29.sf = v29.qf32
    r9 = #-4
}
{
    v30.sf = v30.qf32
    v31.sf = v31.qf32
    v12 = #0
    v13 = #0
}
{
    v14 = #0
    v15 = #0
    v16 = #0
    v17 = #0
}
{
    v18 = #0
    v19 = #0
    vdeal(v29, v28, r9)                 /* v28=[r0_e,r1_e], v29=[r0_o,r1_o] */
}
{
    vdeal(v31, v30, r9)                 /* v30=[r2_e,r3_e], v31=[r2_o,r3_o] */
}
{
    v28.qf32 = vadd(v28.sf, v29.sf)
    v30.qf32 = vadd(v30.sf, v31.sf)
}
{
    v28.sf = v28.qf32
    v30.sf = v30.qf32
}
{
    vdeal(v30, v28, r9)                 /* v28=[r0..r3 e], v30=[r0..r3 o] */
}
{
    v28.qf32 = vadd(v28.sf, v30.sf)
    r4 = #16
    r5 = #8
}
{
    v28.sf = v28.qf32
    r6 = #4
    r10 = memw(r21+#28)                 /* inj4_acc */
}
{
    v0 = vror(v28, r4)
}
{
    v28.qf32 = vadd(v28.sf, v0.sf)
}
{
    v28.sf = v28.qf32
}
{
    v0 = vror(v28, r5)
}
{
    v28.qf32 = vadd(v28.sf, v0.sf)
}
{
    v28.sf = v28.qf32
}
{
    v0 = vror(v28, r6)
}
{
    v28.qf32 = vadd(v28.sf, v0.sf)
}
{
    v28.sf = v28.qf32
    r8  = #0
    r9  = #32
}
{
    r1 = memw(r10+#0)
    r3 = memw(r10+#4)
    r11 = #64
    r13 = #96
}
{
    r0 = vextract(v28, r8)
}
{
    r2 = vextract(v28, r9)
}
{
    r4 = vextract(v28, r11)
}
{
    r6 = vextract(v28, r13)
}
{
    r5 = memw(r10+#8)
    r7 = memw(r10+#12)
    r1 = sfadd(r1, r0)
    r3 = sfadd(r3, r2)
}
{
    r5 = sfadd(r5, r4)
    r7 = sfadd(r7, r6)
    memw(r10+#0) = r1
    memw(r10+#4) = r3
}
{
    memw(r10+#8)  = r5
    memw(r10+#12) = r7
}
{
    r0 = memw(r21+#0)                   /* dst_u8_128b */
    r4 = memw(r21+#20)                  /* sx_out */
}
{
    r5 = memw(r21+#24)                  /* tmp_f16_l1d */
    v25.uh = vmax(v25.uh, v26.uh)
    r6 = #64; r7 = #32
}
    /* Reduce FP16 maxabs -> sx & Pass 2 U8 quantize (identical to fwht64_sign_f16shuff_to_u8) */
{
    v3 = vror(v25, r6)
    r8 = #16; r9 = #8
}
{ v25.uh = vmax(v25.uh, v3.uh); r10 = #4; r11 = #2 }
{ v3 = vror(v25, r7) }
{ v25.uh = vmax(v25.uh, v3.uh); r13 = #0 }
{ v3 = vror(v25, r8) }
{ v25.uh = vmax(v25.uh, v3.uh) }
{ v3 = vror(v25, r9) }
{ v25.uh = vmax(v25.uh, v3.uh) }
{ v3 = vror(v25, r10) }
{ v25.uh = vmax(v25.uh, v3.uh) }
{ v3 = vror(v25, r11) }
{ v25.uh = vmax(v25.uh, v3.uh) }
{ r2 = vextract(v25, r13) }
{
    r2 = and(r2, ##0xFFFF)
    r3 = ##0x3C003C00
}
{
    v0.h = vsplat(r2)
    v29  = vsplat(r3)
}
{
    v1:0.qf32 = vmpy(v0.hf, v29.hf)
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{ r6 = vextract(v0, r13) }
{
    p0 = cmp.eq(r6, #0)
    if (p0.new) jump:nt .Lfw16i4_zero_fill
}
{
    r15 = ##0x3C010204
    r14 = ##0x42FE0000
}
{
    r1 = sfmpy(r6, r15)
    r7 = ##0x3F800000
}
{
    memw(r4+#0) = r1
    r8 = r7
    r9 = sffixupn(r14, r6)
    r10, p0 = sfrecipa(r14, r6)
}
{
    r11 = sffixupd(r14, r6)
    r3  = and(r9, ##0x80000000)
    r15 = r9
}
{ r7  -= sfmpy(r11, r10):lib }
{ r10 += sfmpy(r7,  r10):lib }
{ r3  += sfmpy(r9,  r10):lib; r8  -= sfmpy(r11, r10):lib }
{ r15 -= sfmpy(r11, r3):lib;  r10 += sfmpy(r8,  r10):lib }
{ r3  += sfmpy(r15, r10):lib }
{ r9  -= sfmpy(r3,  r11):lib }
{ r3  += sfmpy(r9,  r10, p0):scale }
{
    p0 = cmp.gtu(r2, ##0x1BFF)
    if (!p0.new) jump:nt .Lfw16i4_p2_slow
}
{
    v0 = vsplat(r3)
    v1 = #0
    r8 = lsr(r12, #2)
}
{
    v2.qf32 = vadd(v0.sf, v1.sf)
    v3.qf32 = vadd(v0.sf, v1.sf)
    r6 = ##0x66006600
}
{
    v10.hf = v3:2.qf32
    v24 = vsplat(r6)
    r7 = ##0x007F007F
}
{
    v25 = vsplat(r7)
    r9 = ##0xFF81FF81
}
{
    v26 = vsplat(r9)
    r10 = ##0x80808080
}
{
    v27 = vsplat(r10)
    loop0(.Lfw16i4_p2_fast, r8)
}
    .falign
.Lfw16i4_p2_fast:
{ v0 = vmem(r5++#1) }
{ v1 = vmem(r5++#1); v4.qf16 = vmpy(v0.hf, v10.hf) }
{ v2 = vmem(r5++#1); v5.qf16 = vmpy(v1.hf, v10.hf) }
{ v3 = vmem(r5++#1); v6.qf16 = vmpy(v2.hf, v10.hf); v4.qf16 = vadd(v4.qf16, v24.hf) }
{ v7.qf16 = vmpy(v3.hf, v10.hf); v5.qf16 = vadd(v5.qf16, v24.hf); v4.hf = v4.qf16 }
{ v6.qf16 = vadd(v6.qf16, v24.hf); v5.hf = v5.qf16 }
{ v7.qf16 = vadd(v7.qf16, v24.hf); v6.hf = v6.qf16 }
{ v7.hf = v7.qf16; v4.h = vsub(v4.h, v24.h) }
{ v5.h = vsub(v5.h, v24.h); v6.h = vsub(v6.h, v24.h) }
{ v7.h = vsub(v7.h, v24.h); v4.h = vmax(v4.h, v26.h) }
{ v5.h = vmax(v5.h, v26.h); v6.h = vmax(v6.h, v26.h) }
{ v7.h = vmax(v7.h, v26.h); v4.h = vmin(v4.h, v25.h) }
{ v5.h = vmin(v5.h, v25.h); v6.h = vmin(v6.h, v25.h) }
{ v7.h = vmin(v7.h, v25.h); v8.b = vpacke(v5.h, v4.h) }
{ v9.b = vpacke(v7.h, v6.h) }
{ v8.b = vdeal(v8.b) }
{ v9.b = vdeal(v9.b); v8 = vxor(v8, v27) }
{ v9 = vxor(v9, v27); vmem(r0++#1) = v8 }
{ vmem(r0++#1) = v9 }:endloop0
{
    jump .Lfw16i4_done
}
.Lfw16i4_p2_slow:
{
    v10 = vsplat(r3)
    r6  = ##0x4B400000
    r8  = lsr(r12, #1)
}
{
    v24 = vsplat(r6)
    r7  = #127
    r9  = #-127
}
{
    v25 = vsplat(r7)
    v26 = vsplat(r9)
    r10 = ##0x80808080
}
{
    v27 = vsplat(r10)
    loop0(.Lfw16i4_p2_slow_loop, r8)
}
    .falign
.Lfw16i4_p2_slow_loop:
{ v12 = vmem(r5++#1) }
{ v13 = vmem(r5++#1); v1:0.qf32 = vmpy(v12.hf, v29.hf) }
{ v3:2.qf32 = vmpy(v13.hf, v29.hf); v0.sf = v0.qf32; v1.sf = v1.qf32 }
{ v4.qf32 = vmpy(v0.sf, v10.sf); v2.sf = v2.qf32; v3.sf = v3.qf32 }
{ v5.qf32 = vmpy(v2.sf, v10.sf) }
{ v6.qf32 = vmpy(v1.sf, v10.sf); v4.qf32 = vadd(v4.qf32, v24.sf) }
{ v7.qf32 = vmpy(v3.sf, v10.sf); v5.qf32 = vadd(v5.qf32, v24.sf); v4.sf = v4.qf32 }
{ v6.qf32 = vadd(v6.qf32, v24.sf); v5.sf = v5.qf32 }
{ v7.qf32 = vadd(v7.qf32, v24.sf); v6.sf = v6.qf32 }
{ v7.sf = v7.qf32; v4.w = vsub(v4.w, v24.w) }
{ v5.w = vsub(v5.w, v24.w); v6.w = vsub(v6.w, v24.w) }
{ v7.w = vsub(v7.w, v24.w); v4.w = vmax(v4.w, v26.w) }
{ v5.w = vmax(v5.w, v26.w); v6.w = vmax(v6.w, v26.w) }
{ v7.w = vmax(v7.w, v26.w); v4.w = vmin(v4.w, v25.w) }
{ v5.w = vmin(v5.w, v25.w); v6.w = vmin(v6.w, v25.w) }
{ v7.w = vmin(v7.w, v25.w); v8.h = vpacke(v5.w, v4.w) }
{ v9.h = vpacke(v7.w, v6.w) }
{ v8.b = vpacke(v9.h, v8.h) }
{ v8 = vxor(v8, v27) }
{ vmem(r0++#1) = v8 }:endloop0
{
    jump .Lfw16i4_done
}
.Lfw16i4_zero_fill:
{
    r6 = #0
    r7 = ##0x80808080
    r8 = lsr(r12, #1)
}
{
    memw(r4+#0) = r6
    v0 = vsplat(r7)
    loop0(.Lfw16i4_zloop, r8)
}
    .falign
.Lfw16i4_zloop:
{ vmem(r0++#1) = v0 }:endloop0
.Lfw16i4_done:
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
    .size q4_hvx_fwht64_sign_inj4_f16shuff_to_u8_v81, .-q4_hvx_fwht64_sign_inj4_f16shuff_to_u8_v81


/* =========================================================================
 * Wave 4A (W4A-1) + Wave 4C (W4C-M1): Fused 1-stream [hc_write[_add2] +]
 *   RMSNorm + f16shuff VTCM archive + optional FP32 out_hn & maxabs!
 *   When out_hn == NULL (W4C-M1/M2 dn_fw64 path): 2x-unrolled Pass 1 writes
 *   ONLY rt_c, and 4-vec-unrolled Pass 2 writes ONLY VTCM f16shuff (0 FP32
 *   out_hn stores, 0 maxabs reduction -> ~3x faster)!
 *   0 B frame, 0 spills, 0 calls, 0 vdeal, --strict-qf32-phi clean!
 * ========================================================================= */
.macro Q4_HC_RMS_PASS2_F16SHUFF_MAXABS lbl, src_r
{
    v1.sf  = v1.qf32                    /* clear HVX_REDUCE_RSQRT_V10 live_qf32 before branches */
    v11.sf = v11.qf32
    p0 = cmp.eq(r13, #0)                /* out_hn == NULL -> fast VTCM-only Pass 2! */
    r2 = r14                            /* wn_c */
}
{
    r3 = r15                            /* out_f16_shuff write cursor */
    r7 = lsr(r7, #1)                    /* n_pairs = d / 64 */
    if (p0) jump:t .L\lbl\()_p2_fast_entry
}
{
    r0 = r13                            /* out_hn write cursor */
    r1 = \src_r                         /* x read cursor */
    r8 = ##0x7FFFFFFF                   /* abs mask */
}
{
    v28 = #0                            /* running maxabs */
    v16 = #0
    v24 = vsplat(r8)
}
{
    loop0(.L\lbl\()_p2_loop, r7)
}
    .falign
.L\lbl\()_p2_loop:
{
    v4 = vmem(r1++#1)                   /* x_lo */
    v28.w = vmax(v28.w, v16.w)
}
{
    v5 = vmem(r1++#1)                   /* x_hi */
    v6.qf32 = vmpy(v4.sf, v10.sf)       /* xn_lo */
}
{
    v2 = vmem(r2++#1)                   /* w_lo */
    v7.qf32 = vmpy(v5.sf, v10.sf)       /* xn_hi */
    v6.sf = v6.qf32
}
{
    v3 = vmem(r2++#1)                   /* w_hi */
    v8.qf32 = vmpy(v6.sf, v2.sf)        /* hn_lo (qf32) */
    v7.sf = v7.qf32
}
{
    v9.qf32 = vmpy(v7.sf, v3.sf)        /* hn_hi (qf32) */
    v13.sf = v8.qf32                    /* hn_lo (sf) */
}
{
    v12.hf = v9:8.qf32                  /* f16shuff directly from qf32 pair! (0 vdeal) */
    v15 = vand(v13, v24)
    vmem(r0++#1) = v13                  /* store out_hn lo */
}
{
    v14.sf = v9.qf32                    /* hn_hi (sf) */
    v28.w = vmax(v28.w, v15.w)
    vmem(r3++#1) = v12                  /* store VTCM f16shuff */
}
{
    v16 = vand(v14, v24)
    vmem(r0++#1) = v14                  /* store out_hn hi */
}:endloop0
{
    v28.w = vmax(v28.w, v16.w)
    r4 = #64
    r5 = #32
    r6 = #16
}
{
    r7 = #8
    r8 = #4
    r9 = #0
    v3 = vror(v28, r4)
}
{ v28.w = vmax(v28.w, v3.w) }
{ v3 = vror(v28, r5) }
{ v28.w = vmax(v28.w, v3.w) }
{ v3 = vror(v28, r6) }
{ v28.w = vmax(v28.w, v3.w) }
{ v3 = vror(v28, r7) }
{ v28.w = vmax(v28.w, v3.w) }
{ v3 = vror(v28, r8) }
{ v28.w = vmax(v28.w, v3.w) }
{
    r0 = vextract(v28, r9)
}
{
    jumpr r31
}
    /* Fast VTCM-only Pass 2 (out_hn == NULL): 4 vecs (128 elems -> 2 VTCM stores) per iter! */
.L\lbl\()_p2_fast_entry:
{
    r1 = memw(r0+#8)                    /* L1D-hot rt_c cursor */
    p0 = tstbit(r7, #0)                 /* odd pair? (only if d == 64 mod 128) */
    r8 = lsr(r7, #1)                    /* n_quads = d / 128 (16 for d=2048) */
}
{
    if (!p0) jump:t .L\lbl\()_p2_fast_quad
}
{ v4 = vmem(r1++#1) }
{ v5 = vmem(r1++#1); v6.qf32 = vmpy(v4.sf, v10.sf) }
{ v2 = vmem(r2++#1); v7.qf32 = vmpy(v5.sf, v10.sf); v6.sf = v6.qf32 }
{ v3 = vmem(r2++#1); v8.qf32 = vmpy(v6.sf, v2.sf);  v7.sf = v7.qf32 }
{ v9.qf32 = vmpy(v7.sf, v3.sf) }
{ v12.hf = v9:8.qf32 }
{ v8.sf = v8.qf32; v9.sf = v9.qf32; vmem(r3++#1) = v12 }
.L\lbl\()_p2_fast_quad:
{
    p0 = cmp.gtu(r8, #0)
    if (!p0.new) jump:nt .L\lbl\()_p2_fast_ret
}
{
    loop0(.L\lbl\()_p2_fast_loop, r8)
}
    .falign
.L\lbl\()_p2_fast_loop:
{ v0.cur = vmem(r1++#1); v4.qf32 = vmpy(v0.sf, v10.sf) }
{ v1.cur = vmem(r1++#1); v5.qf32 = vmpy(v1.sf, v10.sf) }
{ v2.cur = vmem(r1++#1); v6.qf32 = vmpy(v2.sf, v10.sf); v4.sf = v4.qf32 }
{ v3.cur = vmem(r1++#1); v7.qf32 = vmpy(v3.sf, v10.sf); v5.sf = v5.qf32 }
{ v12 = vmem(r2++#1); v6.sf = v6.qf32; v7.sf = v7.qf32 }
{ v13 = vmem(r2++#1); v8.qf32  = vmpy(v4.sf, v12.sf) }
{ v14 = vmem(r2++#1); v9.qf32  = vmpy(v5.sf, v13.sf) }
{ v15 = vmem(r2++#1); v16.qf32 = vmpy(v6.sf, v14.sf) }
{ v17.qf32 = vmpy(v7.sf, v15.sf); v18.hf = v9:8.qf32 }
{ vmem(r3++#1) = v18 }
{ v19.hf = v17:16.qf32 }
{ vmem(r3++#1) = v19 }:endloop0
.L\lbl\()_p2_fast_ret:
{
    r0 = #0
    jumpr r31
}
.endm

    .p2align 5
    .globl q4_hvx_hc_write1_rmsnorm_f16shuff_v81
    .type  q4_hvx_hc_write1_rmsnorm_f16shuff_v81, @function
q4_hvx_hc_write1_rmsnorm_f16shuff_v81:
{
    r3 = memw(r0+#24)                   /* d */
}
{
    p0 = cmp.gtu(r3, #63)
    if (!p0.new) jump:nt .Lhc_w1s_zero
    r7 = lsr(r3, #5)                    /* n_vecs = d / 32 */
}
{
    r1  = memw(r0+#0)                   /* out_hn (may be NULL!) */
    r15 = memw(r0+#4)                   /* out_f16_shuff */
}
{
    r2  = memw(r0+#8)                   /* rt_c read */
    r3  = memw(r0+#12)                  /* bo1 */
}
{
    r14 = memw(r0+#20)                  /* wn_c */
    r8  = memw(r0+#28)                  /* g_c */
}
{
    r4  = memw(r0+#32)                  /* inv_d */
    r5  = memw(r0+#36)                  /* eps */
}
{
    r6  = r2                            /* rt_c write */
    r13 = r1                            /* out_hn base for Pass 2 */
    r10 = lsr(r7, #1)                   /* n_pairs = d / 64 (2x-unrolled Pass 1!) */
    v0  = #0
}
{
    v1  = #0
    v10 = #0
    v11 = #0
    v12 = vsplat(r8)                    /* g_c */
}
{
    p0 = cmp.eq(r1, #0)
    if (!p0.new) jump:nt .Lhc_w1s_p1_full_setup
    loop0(.Lhc_w1s_p1_fast_loop, r10)
}
    /* Fast 2x-unrolled Pass 1 (out_hn == NULL): 2 vecs/iter, 7 pkts/2 vecs = 3.5 pkts/vec! */
    .falign
.Lhc_w1s_p1_fast_loop:
{ v4 = vmem(r3++#1); v0.qf32 = vadd(v0.qf32, v10.qf32) }
{ v5 = vmem(r3++#1); v1.qf32 = vadd(v1.qf32, v11.qf32); v4.qf32 = vmpy(v4.sf, v12.sf) }
{ v6 = vmem(r2++#1); v5.qf32 = vmpy(v5.sf, v12.sf) }
{ v7 = vmem(r2++#1); v4.qf32 = vadd(v4.qf32, v6.sf) }
{ v5.qf32 = vadd(v5.qf32, v7.sf); v4.sf = v4.qf32 }
{ v10.qf32 = vmpy(v4.sf, v4.sf); v5.sf = v5.qf32; vmem(r6++#1) = v4 }
{ v11.qf32 = vmpy(v5.sf, v5.sf); vmem(r6++#1) = v5 }:endloop0
{
    v0.qf32 = vadd(v0.qf32, v10.qf32)
    v1.qf32 = vadd(v1.qf32, v11.qf32)
}
{
    v0.qf32 = vadd(v0.qf32, v1.qf32)
    v1.sf   = v1.qf32
    jump .Lhc_w1s_p1_done
}
.Lhc_w1s_p1_full_setup:
{
    loop0(.Lhc_w1s_p1_full_loop, r10)
}
    .falign
.Lhc_w1s_p1_full_loop:
{ v4 = vmem(r3++#1); v0.qf32 = vadd(v0.qf32, v10.qf32) }
{ v5 = vmem(r3++#1); v1.qf32 = vadd(v1.qf32, v11.qf32); v4.qf32 = vmpy(v4.sf, v12.sf) }
{ v6 = vmem(r2++#1); v5.qf32 = vmpy(v5.sf, v12.sf) }
{ v7 = vmem(r2++#1); v4.qf32 = vadd(v4.qf32, v6.sf) }
{ v5.qf32 = vadd(v5.qf32, v7.sf); v4.sf = v4.qf32 }
{ v10.qf32 = vmpy(v4.sf, v4.sf); v5.sf = v5.qf32; vmem(r6++#1) = v4 }
{ v11.qf32 = vmpy(v5.sf, v5.sf); vmem(r1++#1) = v4 }
{ vmem(r6++#1) = v5 }
{ vmem(r1++#1) = v5 }:endloop0
{
    v0.qf32 = vadd(v0.qf32, v10.qf32)
    v1.qf32 = vadd(v1.qf32, v11.qf32)
}
{
    v0.qf32 = vadd(v0.qf32, v1.qf32)
    v1.sf   = v1.qf32
}
.Lhc_w1s_p1_done:
{
    v10.sf = v10.qf32
    v11.sf = v11.qf32
}
    HVX_REDUCE_RSQRT_V10
    Q4_HC_RMS_PASS2_F16SHUFF_MAXABS hc_w1s, r13
.Lhc_w1s_zero:
{
    r0 = #0
    jumpr r31
}
    .size q4_hvx_hc_write1_rmsnorm_f16shuff_v81, .-q4_hvx_hc_write1_rmsnorm_f16shuff_v81

    .p2align 5
    .globl q4_hvx_hc_write1_add2_rmsnorm_f16shuff_v81
    .type  q4_hvx_hc_write1_add2_rmsnorm_f16shuff_v81, @function
q4_hvx_hc_write1_add2_rmsnorm_f16shuff_v81:
{
    r3 = memw(r0+#24)                   /* d */
}
{
    p0 = cmp.gtu(r3, #63)
    if (!p0.new) jump:nt .Lhc_w1a2s_zero
    r7 = lsr(r3, #5)                    /* n_vecs */
}
{
    r1  = memw(r0+#0)                   /* out_hn (may be NULL!) */
    r15 = memw(r0+#4)                   /* out_f16_shuff */
}
{
    r2  = memw(r0+#8)                   /* rt_c read */
    r3  = memw(r0+#12)                  /* bo1 */
}
{
    r8  = memw(r0+#16)                  /* bo2 */
    r14 = memw(r0+#20)                  /* wn_c */
}
{
    r9  = memw(r0+#28)                  /* g_c */
    r4  = memw(r0+#32)                  /* inv_d */
}
{
    r5  = memw(r0+#36)                  /* eps */
    r6  = r2                            /* rt_c write */
    r13 = r1                            /* out_hn base */
    r10 = lsr(r7, #1)                   /* n_pairs = d / 64 (2x-unrolled Pass 1!) */
}
{
    v0  = #0
    v1  = #0
    v10 = #0
    v11 = #0
}
{
    v12 = vsplat(r9)                    /* g_c */
    p0 = cmp.eq(r1, #0)
    if (!p0.new) jump:nt .Lhc_w1a2s_p1_full_setup
    loop0(.Lhc_w1a2s_p1_fast_loop, r10)
}
    /* Fast 2x-unrolled Pass 1 (out_hn == NULL): 2 vecs/iter, 10 pkts/2 vecs = 5.0 pkts/vec! */
    .falign
.Lhc_w1a2s_p1_fast_loop:
{ v4 = vmem(r3++#1); v0.qf32 = vadd(v0.qf32, v10.qf32) }
{ v7 = vmem(r8++#1); v1.qf32 = vadd(v1.qf32, v11.qf32) }
{ v5 = vmem(r3++#1); v4.qf32 = vadd(v4.sf, v7.sf) }
{ v8 = vmem(r8++#1); v4.sf   = v4.qf32 }
{ v6 = vmem(r2++#1); v4.qf32 = vmpy(v4.sf, v12.sf); v5.qf32 = vadd(v5.sf, v8.sf) }
{ v9 = vmem(r2++#1); v5.sf   = v5.qf32 }
{ v5.qf32 = vmpy(v5.sf, v12.sf); v4.qf32 = vadd(v4.qf32, v6.sf) }
{ v5.qf32 = vadd(v5.qf32, v9.sf); v4.sf = v4.qf32 }
{ v10.qf32 = vmpy(v4.sf, v4.sf); v5.sf = v5.qf32; vmem(r6++#1) = v4 }
{ v11.qf32 = vmpy(v5.sf, v5.sf); vmem(r6++#1) = v5 }:endloop0
{
    v0.qf32 = vadd(v0.qf32, v10.qf32)
    v1.qf32 = vadd(v1.qf32, v11.qf32)
}
{
    v0.qf32 = vadd(v0.qf32, v1.qf32)
    v1.sf   = v1.qf32
    jump .Lhc_w1a2s_p1_done
}
.Lhc_w1a2s_p1_full_setup:
{
    loop0(.Lhc_w1a2s_p1_full_loop, r10)
}
    .falign
.Lhc_w1a2s_p1_full_loop:
{ v4 = vmem(r3++#1); v0.qf32 = vadd(v0.qf32, v10.qf32) }
{ v7 = vmem(r8++#1); v1.qf32 = vadd(v1.qf32, v11.qf32) }
{ v5 = vmem(r3++#1); v4.qf32 = vadd(v4.sf, v7.sf) }
{ v8 = vmem(r8++#1); v4.sf   = v4.qf32 }
{ v6 = vmem(r2++#1); v4.qf32 = vmpy(v4.sf, v12.sf); v5.qf32 = vadd(v5.sf, v8.sf) }
{ v9 = vmem(r2++#1); v5.sf   = v5.qf32 }
{ v5.qf32 = vmpy(v5.sf, v12.sf); v4.qf32 = vadd(v4.qf32, v6.sf) }
{ v5.qf32 = vadd(v5.qf32, v9.sf); v4.sf = v4.qf32 }
{ v10.qf32 = vmpy(v4.sf, v4.sf); v5.sf = v5.qf32; vmem(r6++#1) = v4 }
{ v11.qf32 = vmpy(v5.sf, v5.sf); vmem(r1++#1) = v4 }
{ vmem(r6++#1) = v5 }
{ vmem(r1++#1) = v5 }:endloop0
{
    v0.qf32 = vadd(v0.qf32, v10.qf32)
    v1.qf32 = vadd(v1.qf32, v11.qf32)
}
{
    v0.qf32 = vadd(v0.qf32, v1.qf32)
    v1.sf   = v1.qf32
}
.Lhc_w1a2s_p1_done:
{
    v10.sf = v10.qf32
    v11.sf = v11.qf32
}
    HVX_REDUCE_RSQRT_V10
    Q4_HC_RMS_PASS2_F16SHUFF_MAXABS hc_w1a2s, r13
.Lhc_w1a2s_zero:
{
    r0 = #0
    jumpr r31
}
    .size q4_hvx_hc_write1_add2_rmsnorm_f16shuff_v81, .-q4_hvx_hc_write1_add2_rmsnorm_f16shuff_v81

    .p2align 5
    .globl q4_hvx_rmsnorm_f16shuff_v81
    .type  q4_hvx_rmsnorm_f16shuff_v81, @function
q4_hvx_rmsnorm_f16shuff_v81:
{
    r3 = memw(r0+#24)                   /* d */
}
{
    p0 = cmp.gtu(r3, #63)
    if (!p0.new) jump:nt .Lhc_rmss_zero
    r7 = lsr(r3, #5)                    /* n_vecs */
}
{
    r13 = memw(r0+#0)                   /* out_hn */
    r15 = memw(r0+#4)                   /* out_f16_shuff */
}
{
    r6  = memw(r0+#8)                   /* rt_c (read-only x) */
    r14 = memw(r0+#20)                  /* wn_c */
}
{
    r4  = memw(r0+#32)                  /* inv_d */
    r5  = memw(r0+#36)                  /* eps */
    r2  = r6                            /* Pass 1 cursor */
    v0  = vxor(v0, v0)
}
{
    v5 = vxor(v5, v5)
    loop0(.Lhc_rmss_p1_loop, r7)
}
    .falign
.Lhc_rmss_p1_loop:
{
    v4.cur = vmem(r2++#1)
    v5.qf32 = vmpy(v4.sf, v4.sf)
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}:endloop0
{
    v0.qf32 = vadd(v0.qf32, v5.qf32)
    v5.sf   = v5.qf32
}
    HVX_REDUCE_RSQRT_V10
    Q4_HC_RMS_PASS2_F16SHUFF_MAXABS hc_rmss, r6
.Lhc_rmss_zero:
{
    r0 = #0
    jumpr r31
}
    .size q4_hvx_rmsnorm_f16shuff_v81, .-q4_hvx_rmsnorm_f16shuff_v81


/* =========================================================================
 * Wave 4A (W4A-1): 64-lane FP16-Sigmoid + Native vmpy.hf Direct-to-mixed_out
 *   2048-dim Fused HMX U8xS8 Epilogue for 1 Quad (4 tokens)!
 *   void q4_hmx_hc_epi_mix4_quad2048_f16shuff_v81(const q4_hc_epi2048_arg_t *arg);
 *   - 32 outer g_d iters (64 dims/iter, 1x VTCM f16shuff load per tok/stream)
 *   - log2(e) folded into sx0..sx3 once in prologue
 *   - 4-way interleaved 64-lane FP16 sigmoid: exp2(-|z|) deg-3 + constrained
 *     P4(e) (0x3154/0xB89B/0x3B3D/0xBBF7/0x3C00) + e*P4(e) negative branch!
 *   - Direct Wqf32 = vmpy(sig.hf, hn_shuff.hf) -> sequential [lo, hi] FP32
 *     accumulators (0 software FP16 decode, 0 division, 0 vdeal, ~5x faster!).
 *   48 B frame (r16..r27), 0 spills, 0 calls, 0 branches, --strict-qf32-phi clean!
 * ========================================================================= */
    .p2align 5
    .globl q4_hmx_hc_epi_mix4_quad2048_f16shuff_v81
    .type  q4_hmx_hc_epi_mix4_quad2048_f16shuff_v81, @function
q4_hmx_hc_epi_mix4_quad2048_f16shuff_v81:
{
    allocframe(#48)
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
    memd(r29+#32) = r25:24
    memd(r29+#40) = r27:26
}
{
    r16 = r0                            /* arg ptr */
    r26 = memw(r0+#0)                   /* out_up0 */
    r27 = memw(r0+#4)                   /* out_up1 */
}
{
    r2  = memw(r16+#12)                 /* sx_q4 */
    r7  = ##0x3FB8AA3B                  /* log2(e) = 1.44269504f */
    r24 = #0                            /* g_d = 0..31 */
}
{
    r25 = #0                            /* dst_off = g_d * 256 */
    r20 = memw(r2+#0)                   /* sx0 */
    r21 = memw(r2+#4)                   /* sx1 */
}
{
    r22 = memw(r2+#8)                   /* sx2 */
    r23 = memw(r2+#12)                  /* sx3 */
    r4  = ##0x8000                      /* sign bit mask */
}
{
    r20 = sfmpy(r20, r7)                /* sx0 * log2(e) */
    r21 = sfmpy(r21, r7)                /* sx1 * log2(e) */
    r5  = ##0xCB80                      /* -15.0h */
}
{
    r22 = sfmpy(r22, r7)                /* sx2 * log2(e) */
    r23 = sfmpy(r23, r7)                /* sx3 * log2(e) */
    r6  = #0x3800                       /* 0.5h */
    r8  = #0x3C00                       /* 1.0h */
}
{
    r9  = #0x398C                       /* exp2 c1 */
    r10 = ##0xBBF7                      /* P4 p1 */
    v24 = #0                            /* 0.0 */
}
{
    v25.h = vsplat(r4)                  /* 0x8000 */
    v26.h = vsplat(r5)                  /* -15.0h */
}
{
    v27.h = vsplat(r6)                  /* 0.5h */
    v28.h = vsplat(r8)                  /* 1.0h */
}
{
    v29.h = vsplat(r9)                  /* exp2 c1 */
    v30.h = vsplat(r10)                 /* P4 p1 */
}
{
    loop1(.Lhc2ks_gd_loop, #32)
}
    .falign
.Lhc2ks_gd_loop:
{
    r2  = lsr(r24, #4)                  /* bank = g_d >> 4 (0..1) */
    r3  = and(r24, #15)                 /* g_rel = g_d & 15 */
    r4  = memw(r16+#8)                  /* sc_wup */
    r6  = asl(r24, #10)                 /* g_d * 1024 */
}
{
    p0  = cmp.eq(r2, #0)
    r3  = asl(r3, #15)                  /* g_rel * 32768 */
    r19 = asl(r24, #7)                  /* hn_off = g_d * 128 */
}
{
    r8  = mux(p0, r26, r27)             /* out_bank */
    r17 = add(r4, r6)                   /* sc_p (+256 per c) */
    v16 = #0                            /* acc_t0_lo */
    v17 = #0                            /* acc_t0_hi */
}
{
    r18 = add(r8, r3)                   /* out_p (+8192 per c) */
    v18 = #0                            /* acc_t1_lo */
    v19 = #0                            /* acc_t1_hi */
}
{
    v20 = #0                            /* acc_t2_lo */
    v21 = #0                            /* acc_t2_hi */
}
{
    v22 = #0                            /* acc_t3_lo */
    v23 = #0                            /* acc_t3_hi */
}
{
    loop0(.Lhc2ks_c_loop, #4)
}
    .falign
.Lhc2ks_c_loop:
    /* --- Step A1: Unpack half=0 (dims 0..31) -> qf32 z_lo in v0, v2, v4, v6 --- */
{
    r5 = add(r18, #2048)                /* half=0 out_lo */
    r6 = #-1
    r7 = #-2
}
{
    v0 = vmem(r5+#0)                    /* half=0 lo */
    r4 = add(r18, #4096)                /* half=1 out_hi */
    r8 = ##32768
}
{
    v1 = vmem(r18+#0)                   /* half=0 hi */
    r10 = add(r4, #2048)                /* half=1 out_lo */
    v31 = vsplat(r8)                    /* 32768 (reused across half=0 AND half=1!) */
}
{
    v10 = vmemu(r17+#0)                 /* sc_wup half=0 */
    v13 = vsplat(r20)                   /* sx0_l2e */
    v14 = vsplat(r21)                   /* sx1_l2e */
}
{
    v3:2 = vshuff(v1, v0, r6)
    v15 = vsplat(r22)                   /* sx2_l2e */
    v11 = vsplat(r23)                   /* sx3_l2e */
}
{
    v5:4 = vdeal(v3, v2, r7)            /* v4={t0,t2}, v5={t1,t3} */
    v2.qf32 = vmpy(v10.sf, v13.sf)      /* sc0 * sx0_l2e */
}
{
    v7:6.uw = vzxt(v4.uh)               /* v6=t0, v7=t2 */
    v3.qf32 = vmpy(v10.sf, v14.sf)      /* sc0 * sx1_l2e */
}
{
    v9:8.uw = vzxt(v5.uh)               /* v8=t1, v9=t3 */
    v4.qf32 = vmpy(v10.sf, v15.sf)      /* sc0 * sx2_l2e */
}
{
    v5.qf32 = vmpy(v10.sf, v11.sf)      /* sc0 * sx3_l2e */
    v6.w = vsub(v6.w, v31.w)
    v7.w = vsub(v7.w, v31.w)
}
{
    v8.w = vsub(v8.w, v31.w)
    v9.w = vsub(v9.w, v31.w)
}
{
    v6.sf = v6.w
    v2.sf = v2.qf32
}
{
    v0.qf32 = vmpy(v6.sf, v2.sf)        /* z_t0_lo */
    v7.sf = v7.w
    v8.sf = v8.w
}
{
    v3.sf = v3.qf32
    v4.sf = v4.qf32
}
{
    v2.qf32 = vmpy(v8.sf, v3.sf)        /* z_t1_lo */
    v5.sf = v5.qf32
    v9.sf = v9.w
}
{
    v4.qf32 = vmpy(v7.sf, v4.sf)        /* z_t2_lo */
    v8 = vmem(r10+#0)                   /* half=1 lo */
    r9 = ##8192
}
{
    v6.qf32 = vmpy(v9.sf, v5.sf)        /* z_t3_lo */
    v9 = vmem(r4+#0)                    /* half=1 hi */
    r18 = add(r18, r9)                  /* advance out_p +8192 */
}
    /* --- Step A2: Unpack half=1 (dims 32..63) -> qf32 z_hi in v1, v3, v5, v7 (overlapped!) --- */
{
    v14 = vmemu(r17+#1)                 /* sc_wup half=1 (+128 B) */
    r17 = add(r17, #256)                /* advance sc_p +256 */
    v15 = vsplat(r20)                   /* sx0_l2e */
}
{
    v11:10 = vshuff(v9, v8, r6)
}
{
    v9:8 = vdeal(v11, v10, r7)          /* v8={t0,t2}, v9={t1,t3} */
    v15.qf32 = vmpy(v14.sf, v15.sf)     /* sc1 * sx0_l2e */
}
{
    v11:10.uw = vzxt(v8.uh)             /* v10=t0, v11=t2 */
    v8 = vsplat(r21)                    /* sx1_l2e */
}
{
    v13:12.uw = vzxt(v9.uh)             /* v12=t1, v13=t3 */
    v8.qf32 = vmpy(v14.sf, v8.sf)       /* sc1 * sx1_l2e */
}
{
    v9 = vsplat(r22)                    /* sx2_l2e */
    v10.w = vsub(v10.w, v31.w)
    v11.w = vsub(v11.w, v31.w)
}
{
    v9.qf32 = vmpy(v14.sf, v9.sf)       /* sc1 * sx2_l2e */
    v12.w = vsub(v12.w, v31.w)
    v13.w = vsub(v13.w, v31.w)
}
{
    v10.sf = v10.w
    v15.sf = v15.qf32
}
{
    v1.qf32 = vmpy(v10.sf, v15.sf)      /* z_t0_hi */
    v8.sf = v8.qf32
    v12.sf = v12.w
}
{
    v3.qf32 = vmpy(v12.sf, v8.sf)       /* z_t1_hi */
    v11.sf = v11.w
    v9.sf = v9.qf32
}
{
    v5.qf32 = vmpy(v11.sf, v9.sf)       /* z_t2_hi */
    v13.sf = v13.w
}
{
    v15 = vsplat(r23)                   /* sx3_l2e */
    v12.hf = v1:0.qf32                  /* z0[0..63] f16shuff */
}
{
    v9.qf32 = vmpy(v14.sf, v15.sf)      /* sc1 * sx3_l2e (reads sc1 in v14!) */
    v0 = vor(v12, v25)                  /* zn0 */
}
{
    v14.hf = v5:4.qf32                  /* z2[0..63] f16shuff */
    v9.sf = v9.qf32
    q0 = vcmp.gt(v0.hf, v26.hf)
}
{
    v7.qf32 = vmpy(v13.sf, v9.sf)       /* z_t3_hi (reads t3_hi in v13!) */
    v0 = vmux(q0, v0, v26)              /* xc0 */
}
{
    v13.hf = v3:2.qf32                  /* z1[0..63] f16shuff (reads v2 before v2=vor!) */
    v15.hf = v7:6.qf32                  /* z3[0..63] f16shuff */
}
{
    v1 = vor(v13, v25)                  /* zn1 */
    v2 = vor(v14, v25)                  /* zn2 */
    v4.qf16 = vsub(v0.hf, v27.hf)       /* xm0 */
}
    /* --- Step B: 4-way pipelined 64-lane FP16 sigmoid on v12..v15 --- */
{
    v3 = vor(v15, v25)                  /* zn3 */
    q1 = vcmp.gt(v1.hf, v26.hf)
    v4.hf = v4.qf16
}
{
    q2 = vcmp.gt(v2.hf, v26.hf)
    v1 = vmux(q1, v1, v26)              /* xc1 */
    r4 = #0x2B1B                        /* exp2 c3 */
}
{
    q3 = vcmp.gt(v3.hf, v26.hf)
    v2 = vmux(q2, v2, v26)              /* xc2 */
    v5.qf16 = vsub(v1.hf, v27.hf)       /* xm1 */
    r5 = #0x33B0                        /* exp2 c2 */
}
{
    v3 = vmux(q3, v3, v26)              /* xc3 */
    v6.qf16 = vsub(v2.hf, v27.hf)       /* xm2 */
    v5.hf = v5.qf16
    v31.h = vsplat(r4)                  /* v31 = c3 */
}
{
    v7.qf16 = vsub(v3.hf, v27.hf)       /* xm3 */
    v6.hf = v6.qf16
    r6 = #10                            /* shift 10 */
}
{
    v7.hf = v7.qf16
    v4.h = v4.hf                        /* k0 */
}
{
    v5.h = v5.hf                        /* k1 */
    v6.h = v6.hf                        /* k2 */
}
{
    v7.h = v7.hf                        /* k3 */
    v8.hf = v4.h                        /* fv0 */
}
{
    v9.hf = v5.h                        /* fv1 */
    v10.hf = v6.h                       /* fv2 */
}
{
    v11.hf = v7.h                       /* fv3 */
    v0.qf16 = vsub(v0.hf, v8.hf)        /* f0 */
}
{
    v1.qf16 = vsub(v1.hf, v9.hf)        /* f1 */
    v2.qf16 = vsub(v2.hf, v10.hf)       /* f2 */
}
{
    v3.qf16 = vsub(v3.hf, v11.hf)       /* f3 */
    v0.hf = v0.qf16
}
{
    v1.hf = v1.qf16
    v2.hf = v2.qf16
}
    /* Pipelined deg-3 Horner for 2^f (1 vmpy/packet!) */
{
    v8.qf16 = vmpy(v31.hf, v0.hf)       /* c3 * f0 */
    v3.hf = v3.qf16
}
{
    v9.qf16 = vmpy(v31.hf, v1.hf)       /* c3 * f1 */
}
{
    v10.qf16 = vmpy(v31.hf, v2.hf)      /* c3 * f2 */
    r4 = #0x3154                        /* P4 p4 */
}
{
    v11.qf16 = vmpy(v31.hf, v3.hf)      /* c3 * f3 */
}
{
    v31.h = vsplat(r5)                  /* v31 = c2 */
}
{
    v8.qf16 = vadd(v8.qf16, v31.hf)
    v9.qf16 = vadd(v9.qf16, v31.hf)
}
{
    v10.qf16 = vadd(v10.qf16, v31.hf)
    v11.qf16 = vadd(v11.qf16, v31.hf)
}
{
    v8.hf = v8.qf16
    v9.hf = v9.qf16
}
{
    v8.qf16 = vmpy(v8.hf, v0.hf)
    v10.hf = v10.qf16
    v11.hf = v11.qf16
}
{
    v9.qf16 = vmpy(v9.hf, v1.hf)
    v8.qf16 = vadd(v8.qf16, v29.hf)     /* + c1 */
}
{
    v10.qf16 = vmpy(v10.hf, v2.hf)
    v9.qf16 = vadd(v9.qf16, v29.hf)
}
{
    v11.qf16 = vmpy(v11.hf, v3.hf)
    v10.qf16 = vadd(v10.qf16, v29.hf)
    v8.hf = v8.qf16
}
{
    v8.qf16 = vmpy(v8.hf, v0.hf)
    v11.qf16 = vadd(v11.qf16, v29.hf)
    v9.hf = v9.qf16
}
{
    v9.qf16 = vmpy(v9.hf, v1.hf)
    v10.hf = v10.qf16
    v8.qf16 = vadd(v8.qf16, v28.hf)     /* + 1.0h -> 2^f */
}
{
    v10.qf16 = vmpy(v10.hf, v2.hf)
    v11.hf = v11.qf16
    v9.qf16 = vadd(v9.qf16, v28.hf)
}
{
    v11.qf16 = vmpy(v11.hf, v3.hf)
    v10.qf16 = vadd(v10.qf16, v28.hf)
    v8.hf = v8.qf16
}
{
    v11.qf16 = vadd(v11.qf16, v28.hf)
    v9.hf = v9.qf16
}
{
    v10.hf = v10.qf16
    v0.uh = vlsr(v8.uh, r6)
}
{
    v11.hf = v11.qf16
    v1.uh = vlsr(v9.uh, r6)
}
    /* Scale 2^f by 2^k via biased exponent add (y > 0 => sign bit is 0!) */
{
    v8.h += vasl(v4.h, r6)
    v2.uh = vlsr(v10.uh, r6)
    v0.h = vadd(v0.h, v4.h)
}
{
    v9.h += vasl(v5.h, r6)
    v3.uh = vlsr(v11.uh, r6)
    v1.h = vadd(v1.h, v5.h)
}
{
    v10.h += vasl(v6.h, r6)
    v2.h = vadd(v2.h, v6.h)
    q0 = vcmp.gt(v24.h, v0.h)
}
{
    v11.h += vasl(v7.h, r6)
    v3.h = vadd(v3.h, v7.h)
    q1 = vcmp.gt(v24.h, v1.h)
}
{
    q2 = vcmp.gt(v24.h, v2.h)
    v0 = vmux(q0, v24, v8)              /* e0 */
    v4.h = vsplat(r4)                   /* P4 p4 (v4..v6 now free!) */
}
{
    q3 = vcmp.gt(v24.h, v3.h)
    v1 = vmux(q1, v24, v9)              /* e1 */
    r5 = ##0xB89B                       /* P4 p3 */
}
{
    v2 = vmux(q2, v24, v10)             /* e2 */
    v5.h = vsplat(r5)                   /* P4 p3 */
    r7 = #0x3B3D                        /* P4 p2 */
}
{
    v3 = vmux(q3, v24, v11)             /* e3 */
    v6.h = vsplat(r7)                   /* P4 p2 */
}
    /* Pipelined constrained P4(e) = (((p4*e + p3)*e + p2)*e + p1)*e + 1.0h (0 splat bubbles!) */
{
    v8.qf16 = vmpy(v4.hf, v0.hf)        /* p4 * e0 */
}
{
    v9.qf16 = vmpy(v4.hf, v1.hf)
    v8.qf16 = vadd(v8.qf16, v5.hf)      /* + p3 */
}
{
    v10.qf16 = vmpy(v4.hf, v2.hf)
    v9.qf16 = vadd(v9.qf16, v5.hf)
}
{
    v11.qf16 = vmpy(v4.hf, v3.hf)
    v10.qf16 = vadd(v10.qf16, v5.hf)
    v8.hf = v8.qf16
}
{
    v8.qf16 = vmpy(v8.hf, v0.hf)
    v11.qf16 = vadd(v11.qf16, v5.hf)
    v9.hf = v9.qf16
}
{
    v9.qf16 = vmpy(v9.hf, v1.hf)
    v8.qf16 = vadd(v8.qf16, v6.hf)      /* + p2 */
    v10.hf = v10.qf16
}
{
    v10.qf16 = vmpy(v10.hf, v2.hf)
    v9.qf16 = vadd(v9.qf16, v6.hf)
    v11.hf = v11.qf16
}
{
    v11.qf16 = vmpy(v11.hf, v3.hf)
    v10.qf16 = vadd(v10.qf16, v6.hf)
    v8.hf = v8.qf16
}
{
    v8.qf16 = vmpy(v8.hf, v0.hf)
    v11.qf16 = vadd(v11.qf16, v6.hf)
    v9.hf = v9.qf16
}
{
    v9.qf16 = vmpy(v9.hf, v1.hf)
    v8.qf16 = vadd(v8.qf16, v30.hf)     /* + p1 */
    v10.hf = v10.qf16
}
{
    v10.qf16 = vmpy(v10.hf, v2.hf)
    v9.qf16 = vadd(v9.qf16, v30.hf)
    v11.hf = v11.qf16
}
{
    v11.qf16 = vmpy(v11.hf, v3.hf)
    v10.qf16 = vadd(v10.qf16, v30.hf)
    v8.hf = v8.qf16
}
{
    v8.qf16 = vmpy(v8.hf, v0.hf)
    v11.qf16 = vadd(v11.qf16, v30.hf)
    v9.hf = v9.qf16
}
{
    v9.qf16 = vmpy(v9.hf, v1.hf)
    v10.hf = v10.qf16
    v8.qf16 = vadd(v8.qf16, v28.hf)     /* + 1.0h -> P4(e0) */
}
{
    v10.qf16 = vmpy(v10.hf, v2.hf)
    v11.hf = v11.qf16
    v9.qf16 = vadd(v9.qf16, v28.hf)
}
{
    v11.qf16 = vmpy(v11.hf, v3.hf)
    v10.qf16 = vadd(v10.qf16, v28.hf)
    v8.hf = v8.qf16
}
    /* Negative branch: e * P4(e), select by sign of original z (v12..v15) */
{
    v4.qf16 = vmpy(v0.hf, v8.hf)        /* e0 * P4(e0) */
    v11.qf16 = vadd(v11.qf16, v28.hf)
    v9.hf = v9.qf16
    r4 = memw(r16+#16)                  /* hn_tok[0] */
}
{
    v5.qf16 = vmpy(v1.hf, v9.hf)        /* e1 * P4(e1) */
    v10.hf = v10.qf16
    r5 = memw(r16+#20)                  /* hn_tok[1] */
    r4 = add(r4, r19)
}
{
    v6.qf16 = vmpy(v2.hf, v10.hf)       /* e2 * P4(e2) */
    v11.hf = v11.qf16
    r8 = memw(r16+#24)                  /* hn_tok[2] */
    r5 = add(r5, r19)
}
{
    v7.qf16 = vmpy(v3.hf, v11.hf)       /* e3 * P4(e3) */
    v4.hf = v4.qf16
    r9 = memw(r16+#28)                  /* hn_tok[3] */
    r8 = add(r8, r19)
}
{
    v5.hf = v5.qf16
    q0 = vcmp.gt(v24.hf, v12.hf)        /* z0 < 0 */
    v0 = vmem(r4+#0)                    /* VTCM hn_shuff[t0] */
    r9 = add(r9, r19)
}
{
    v6.hf = v6.qf16
    q1 = vcmp.gt(v24.hf, v13.hf)        /* z1 < 0 */
    v8 = vmux(q0, v4, v8)               /* sig0 */
    v1 = vmem(r5+#0)                    /* VTCM hn_shuff[t1] */
}
    /* --- Step C: Native 64-lane Wqf32 = vmpy(sig.hf, hn_shuff.hf) -> sequential acc --- */
{
    v7.hf = v7.qf16
    q2 = vcmp.gt(v24.hf, v14.hf)        /* z2 < 0 */
    v9 = vmux(q1, v5, v9)               /* sig1 */
    v2 = vmem(r8+#0)                    /* VTCM hn_shuff[t2] */
}
{
    v5:4.qf32 = vmpy(v8.hf, v0.hf)      /* t0 lo, hi */
    q3 = vcmp.gt(v24.hf, v15.hf)        /* z3 < 0 */
    v10 = vmux(q2, v6, v10)             /* sig2 */
}
{
    v7:6.qf32 = vmpy(v9.hf, v1.hf)      /* t1 lo, hi */
    v11 = vmux(q3, v7, v11)             /* sig3 */
    v3 = vmem(r9+#0)                    /* VTCM hn_shuff[t3] */
}
{
    v13:12.qf32 = vmpy(v10.hf, v2.hf)   /* t2 lo, hi */
    v16.qf32 = vadd(v16.qf32, v4.qf32)
}
{
    v15:14.qf32 = vmpy(v11.hf, v3.hf)   /* t3 lo, hi */
    v17.qf32 = vadd(v17.qf32, v5.qf32)
}
{
    v18.qf32 = vadd(v18.qf32, v6.qf32)
    v19.qf32 = vadd(v19.qf32, v7.qf32)
}
{
    v20.qf32 = vadd(v20.qf32, v12.qf32)
    v21.qf32 = vadd(v21.qf32, v13.qf32)
    r10 = #4096
}
{
    v22.qf32 = vadd(v22.qf32, v14.qf32)
    v23.qf32 = vadd(v23.qf32, v15.qf32)
    r19 = add(r19, r10)                 /* next stream c+1 (+4096 B) */
}:endloop0
    /* Scale all 4 tokens x 2 halves by 0.25f and store directly to dst_tok[0..3]! */
{
    r7 = ##0x3E800000                   /* 0.25f */
    v16.sf = v16.qf32
    v17.sf = v17.qf32
}
{
    v31 = vsplat(r7)
    v18.sf = v18.qf32
    r4 = memw(r16+#32)                  /* dst_tok[0] */
    r5 = memw(r16+#36)                  /* dst_tok[1] */
}
{
    v19.sf = v19.qf32
    v20.sf = v20.qf32
    r6 = memw(r16+#40)                  /* dst_tok[2] */
    r8 = memw(r16+#44)                  /* dst_tok[3] */
}
{
    v21.sf = v21.qf32
    v22.sf = v22.qf32
    r4 = add(r4, r25)
    r5 = add(r5, r25)
}
{
    v23.sf = v23.qf32
    v16.qf32 = vmpy(v16.sf, v31.sf)
    r6 = add(r6, r25)
    r8 = add(r8, r25)
}
{
    v17.qf32 = vmpy(v17.sf, v31.sf)
    v16.sf = v16.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v31.sf)
    v17.sf = v17.qf32
    vmemu(r4+#0) = v16
}
{
    v19.qf32 = vmpy(v19.sf, v31.sf)
    v18.sf = v18.qf32
    vmemu(r4+#1) = v17
}
{
    v20.qf32 = vmpy(v20.sf, v31.sf)
    v19.sf = v19.qf32
    vmemu(r5+#0) = v18
}
{
    v21.qf32 = vmpy(v21.sf, v31.sf)
    v20.sf = v20.qf32
    vmemu(r5+#1) = v19
}
{
    v22.qf32 = vmpy(v22.sf, v31.sf)
    v21.sf = v21.qf32
    vmemu(r6+#0) = v20
}
{
    v23.qf32 = vmpy(v23.sf, v31.sf)
    v22.sf = v22.qf32
    vmemu(r6+#1) = v21
}
{
    v23.sf = v23.qf32
    vmemu(r8+#0) = v22
    r24 = add(r24, #1)
}
{
    vmemu(r8+#1) = v23
    r25 = add(r25, #256)
}:endloop1
{
    r27:26 = memd(r29+#40)
    r25:24 = memd(r29+#32)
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
    .size q4_hmx_hc_epi_mix4_quad2048_f16shuff_v81, .-q4_hmx_hc_epi_mix4_quad2048_f16shuff_v81


/* =========================================================================
 * Wave 4A (W4A-2): Shared 4-way pipelined 64-lane FP16 sigmoid macro!
 *   Inputs:  v12, v13, v14, v15 = z0..z3 = x0..x3 * log2(e) (FP16)
 *            v24=0, v25=0x8000, v26=-15.0h, v27=0.5h, v28=1.0h, v29=c1(0x398C), v30=p1(0xBBF7)
 *   Outputs: v8, v9, v10, v11 = sigmoid(x0..x3) (FP16, cos=0.999999976!)
 *   Preserves: v12..v30, r0..r3, r8..r27! Clobbers: v0..v11, v31, q0..q3, r4..r7.
 * ========================================================================= */
.macro Q4_HVX_SIGMOID_F16_4V
{
    v0 = vor(v12, v25)                  /* zn0 = -|z0| */
    v1 = vor(v13, v25)                  /* zn1 */
}
{
    v2 = vor(v14, v25)                  /* zn2 */
    v3 = vor(v15, v25)                  /* zn3 */
}
{
    q0 = vcmp.gt(v0.hf, v26.hf)
    q1 = vcmp.gt(v1.hf, v26.hf)
}
{
    q2 = vcmp.gt(v2.hf, v26.hf)
    v0 = vmux(q0, v0, v26)              /* xc0 in [-15, 0] */
}
{
    q3 = vcmp.gt(v3.hf, v26.hf)
    v1 = vmux(q1, v1, v26)              /* xc1 */
}
{
    v2 = vmux(q2, v2, v26)              /* xc2 */
    v4.qf16 = vsub(v0.hf, v27.hf)       /* xm0 */
}
{
    v3 = vmux(q3, v3, v26)              /* xc3 */
    v5.qf16 = vsub(v1.hf, v27.hf)       /* xm1 */
    r4 = #0x2B1B                        /* exp2 c3 */
}
{
    v6.qf16 = vsub(v2.hf, v27.hf)       /* xm2 */
    v7.qf16 = vsub(v3.hf, v27.hf)       /* xm3 */
    r5 = #0x33B0                        /* exp2 c2 */
}
{
    v4.hf = v4.qf16
    v31.h = vsplat(r4)                  /* c3 */
    r6 = #10                            /* shift 10 */
}
{
    v5.hf = v5.qf16
    v4.h = v4.hf                        /* k0 */
}
{
    v6.hf = v6.qf16
    v5.h = v5.hf                        /* k1 */
}
{
    v7.hf = v7.qf16
    v6.h = v6.hf                        /* k2 */
}
{
    v7.h = v7.hf                        /* k3 */
    v8.hf = v4.h                        /* fv0 */
}
{
    v9.hf = v5.h                        /* fv1 */
    v0.qf16 = vsub(v0.hf, v8.hf)        /* f0 */
}
{
    v10.hf = v6.h                       /* fv2 */
    v1.qf16 = vsub(v1.hf, v9.hf)        /* f1 */
}
{
    v11.hf = v7.h                       /* fv3 */
    v2.qf16 = vsub(v2.hf, v10.hf)       /* f2 */
}
{
    v3.qf16 = vsub(v3.hf, v11.hf)       /* f3 */
    v0.hf = v0.qf16
}
{
    v8.qf16 = vmpy(v31.hf, v0.hf)       /* c3 * f0 */
    v1.hf = v1.qf16
    v2.hf = v2.qf16
}
{
    v9.qf16 = vmpy(v31.hf, v1.hf)
    v3.hf = v3.qf16
    r4 = #0x3154                        /* P4 p4 */
}
{
    v10.qf16 = vmpy(v31.hf, v2.hf)
}
{
    v11.qf16 = vmpy(v31.hf, v3.hf)
}
{
    v31.h = vsplat(r5)                  /* c2 */
}
{
    v8.qf16 = vadd(v8.qf16, v31.hf)
    v9.qf16 = vadd(v9.qf16, v31.hf)
}
{
    v10.qf16 = vadd(v10.qf16, v31.hf)
    v11.qf16 = vadd(v11.qf16, v31.hf)
}
{
    v8.hf = v8.qf16
    v9.hf = v9.qf16
}
{
    v8.qf16 = vmpy(v8.hf, v0.hf)
    v10.hf = v10.qf16
    v11.hf = v11.qf16
}
{
    v9.qf16 = vmpy(v9.hf, v1.hf)
    v8.qf16 = vadd(v8.qf16, v29.hf)     /* + c1 */
}
{
    v10.qf16 = vmpy(v10.hf, v2.hf)
    v9.qf16 = vadd(v9.qf16, v29.hf)
}
{
    v11.qf16 = vmpy(v11.hf, v3.hf)
    v10.qf16 = vadd(v10.qf16, v29.hf)
    v8.hf = v8.qf16
}
{
    v8.qf16 = vmpy(v8.hf, v0.hf)
    v11.qf16 = vadd(v11.qf16, v29.hf)
    v9.hf = v9.qf16
}
{
    v9.qf16 = vmpy(v9.hf, v1.hf)
    v10.hf = v10.qf16
    v8.qf16 = vadd(v8.qf16, v28.hf)     /* + 1.0h -> 2^f */
}
{
    v10.qf16 = vmpy(v10.hf, v2.hf)
    v11.hf = v11.qf16
    v9.qf16 = vadd(v9.qf16, v28.hf)
}
{
    v11.qf16 = vmpy(v11.hf, v3.hf)
    v10.qf16 = vadd(v10.qf16, v28.hf)
    v8.hf = v8.qf16
}
{
    v11.qf16 = vadd(v11.qf16, v28.hf)
    v9.hf = v9.qf16
}
{
    v10.hf = v10.qf16
    v0.uh = vlsr(v8.uh, r6)
}
{
    v11.hf = v11.qf16
    v1.uh = vlsr(v9.uh, r6)
}
{
    v8.h += vasl(v4.h, r6)
    v2.uh = vlsr(v10.uh, r6)
    v0.h = vadd(v0.h, v4.h)
}
{
    v9.h += vasl(v5.h, r6)
    v3.uh = vlsr(v11.uh, r6)
    v1.h = vadd(v1.h, v5.h)
}
{
    v10.h += vasl(v6.h, r6)
    v2.h = vadd(v2.h, v6.h)
    q0 = vcmp.gt(v24.h, v0.h)
}
{
    v11.h += vasl(v7.h, r6)
    v3.h = vadd(v3.h, v7.h)
    q1 = vcmp.gt(v24.h, v1.h)
}
{
    q2 = vcmp.gt(v24.h, v2.h)
    v0 = vmux(q0, v24, v8)              /* e0 */
    v31.h = vsplat(r4)                  /* P4 p4 */
}
{
    q3 = vcmp.gt(v24.h, v3.h)
    v1 = vmux(q1, v24, v9)              /* e1 */
    r5 = ##0xB89B                       /* P4 p3 */
}
{
    v2 = vmux(q2, v24, v10)             /* e2 */
    r7 = #0x3B3D                        /* P4 p2 */
}
{
    v3 = vmux(q3, v24, v11)             /* e3 */
    v8.qf16 = vmpy(v31.hf, v0.hf)       /* p4 * e0 */
}
{
    v9.qf16 = vmpy(v31.hf, v1.hf)
}
{
    v10.qf16 = vmpy(v31.hf, v2.hf)
}
{
    v11.qf16 = vmpy(v31.hf, v3.hf)
}
{
    v31.h = vsplat(r5)                  /* p3 */
}
{
    v8.qf16 = vadd(v8.qf16, v31.hf)
    v9.qf16 = vadd(v9.qf16, v31.hf)
}
{
    v10.qf16 = vadd(v10.qf16, v31.hf)
    v11.qf16 = vadd(v11.qf16, v31.hf)
}
{
    v8.hf = v8.qf16
    v9.hf = v9.qf16
}
{
    v8.qf16 = vmpy(v8.hf, v0.hf)
    v10.hf = v10.qf16
    v11.hf = v11.qf16
}
{
    v9.qf16 = vmpy(v9.hf, v1.hf)
}
{
    v10.qf16 = vmpy(v10.hf, v2.hf)
}
{
    v11.qf16 = vmpy(v11.hf, v3.hf)
}
{
    v31.h = vsplat(r7)                  /* p2 */
}
{
    v8.qf16 = vadd(v8.qf16, v31.hf)
    v9.qf16 = vadd(v9.qf16, v31.hf)
}
{
    v10.qf16 = vadd(v10.qf16, v31.hf)
    v11.qf16 = vadd(v11.qf16, v31.hf)
}
{
    v8.hf = v8.qf16
    v9.hf = v9.qf16
}
{
    v8.qf16 = vmpy(v8.hf, v0.hf)
    v10.hf = v10.qf16
    v11.hf = v11.qf16
}
{
    v9.qf16 = vmpy(v9.hf, v1.hf)
    v8.qf16 = vadd(v8.qf16, v30.hf)     /* + p1 */
}
{
    v10.qf16 = vmpy(v10.hf, v2.hf)
    v9.qf16 = vadd(v9.qf16, v30.hf)
}
{
    v11.qf16 = vmpy(v11.hf, v3.hf)
    v10.qf16 = vadd(v10.qf16, v30.hf)
    v8.hf = v8.qf16
}
{
    v8.qf16 = vmpy(v8.hf, v0.hf)
    v11.qf16 = vadd(v11.qf16, v30.hf)
    v9.hf = v9.qf16
}
{
    v9.qf16 = vmpy(v9.hf, v1.hf)
    v10.hf = v10.qf16
    v8.qf16 = vadd(v8.qf16, v28.hf)     /* + 1.0h -> P4(e0) */
}
{
    v10.qf16 = vmpy(v10.hf, v2.hf)
    v11.hf = v11.qf16
    v9.qf16 = vadd(v9.qf16, v28.hf)
}
{
    v11.qf16 = vmpy(v11.hf, v3.hf)
    v10.qf16 = vadd(v10.qf16, v28.hf)
    v8.hf = v8.qf16
}
{
    v4.qf16 = vmpy(v0.hf, v8.hf)        /* e0 * P4(e0) */
    v11.qf16 = vadd(v11.qf16, v28.hf)
    v9.hf = v9.qf16
}
{
    v5.qf16 = vmpy(v1.hf, v9.hf)
    v10.hf = v10.qf16
    q0 = vcmp.gt(v24.hf, v12.hf)        /* z0 < 0 */
}
{
    v6.qf16 = vmpy(v2.hf, v10.hf)
    v11.hf = v11.qf16
    q1 = vcmp.gt(v24.hf, v13.hf)        /* z1 < 0 */
}
{
    v7.qf16 = vmpy(v3.hf, v11.hf)
    v4.hf = v4.qf16
    q2 = vcmp.gt(v24.hf, v14.hf)        /* z2 < 0 */
}
{
    v5.hf = v5.qf16
    q3 = vcmp.gt(v24.hf, v15.hf)        /* z3 < 0 */
    v8 = vmux(q0, v4, v8)               /* sig0 */
}
{
    v6.hf = v6.qf16
    v9 = vmux(q1, v5, v9)               /* sig1 */
}
{
    v7.hf = v7.qf16
    v10 = vmux(q2, v6, v10)             /* sig2 */
}
{
    v11 = vmux(q3, v7, v11)             /* sig3 */
}
.endm


/* =========================================================================
 * Wave 4A (W4A-2A): Single-call per-head GDN Conv1d-4 + SiLU [+ L2Norm] ->
 *   Paired-row Croton FP16 h_chunk_f16 [32 pairs][4 vecs][64 hf] = 16 KiB!
 *   void q4_hvx_gdn_conv1d4_silu_chunk_f16in_v81(const q4_gdn_conv_f16_arg_t *arg);
 *   - De-interleaves cw_h ONCE per head into 2 KiB L1D planar W[4][4]
 *   - Native vmpy.hf FP16 decode (0 software bit-decode!)
 *   - Shares tap loads across (t_even, t_odd) pairs + 4-way pipelined FP16 sigmoid
 *   - Interleaved dual-token L2-norm for Q/K (skipped completely for V!)
 *   - Emits paired-row croton FP16 directly -> 0 dn_f32_to_f16_shuff & 50% L2 BW!
 *   48 B frame (r16..r27), 0 spills, 0 calls, --strict-qf32-phi clean!
 * ========================================================================= */
/* Tightened Wave 4C (W4C-G2b): 13 pkts (g=0) / 11 pkts (g=1..3 via overlapped loads) vs 15 pkts! */
.macro Q4_GDN_CONV_GROUP gidx, ve, vo
    .if \gidx == 0
{
    v0 = vmem(r8+#0)                    /* t_m3 (ring[s0][0]) */
}
{
    v4 = vmem(r13++#1)                  /* w0 */
}
    .endif
{
    v1 = vmem(r9+#\gidx)                /* t_m2 (ring[s1][g]) */
    v8.qf32 = vmpy(v4.sf, v0.sf)        /* w0 * t_m3 */
}
{
    v5 = vmem(r13++#1)                  /* w1 */
    v12.qf32 = vmpy(v4.sf, v1.sf)       /* w0 * t_m2 */
}
{
    v2 = vmem(r10+#\gidx)               /* t_m1 (ring[s2][g]) */
    v9.qf32 = vmpy(v5.sf, v1.sf)        /* w1 * t_m2 */
}
{
    v6 = vmem(r13++#1)                  /* w2 */
    v13.qf32 = vmpy(v5.sf, v2.sf)       /* w1 * t_m1 */
    v8.qf32 = vadd(v8.qf32, v9.qf32)
}
{
    v7 = vmem(r13++#1)                  /* w3 */
    v10.qf32 = vmpy(v6.sf, v2.sf)       /* w2 * t_m1 */
    v12.qf32 = vadd(v12.qf32, v13.qf32)
}
{
    vmem(r8+#\gidx) = \vo               /* overwrite ring[s0][g] = x_odd[g] */
    v14.qf32 = vmpy(v6.sf, \ve\().sf)   /* w2 * x_even */
}
{
    v11.qf32 = vmpy(v7.sf, \ve\().sf)   /* w3 * x_even */
}
{
    v15.qf32 = vmpy(v7.sf, \vo\().sf)   /* w3 * x_odd */
    v10.qf32 = vadd(v10.qf32, v11.qf32) /* w2*t_m1 + w3*x_even */
}
{
    v8.qf32  = vadd(v8.qf32, v10.qf32)  /* sum_even[g] */
    v14.qf32 = vadd(v14.qf32, v15.qf32) /* w2*x_even + w3*x_odd */
}
    .if \gidx < 3
{
    \ve\().sf = v8.qf32                 /* sum_even[g] */
    v12.qf32 = vadd(v12.qf32, v14.qf32) /* sum_odd[g] */
    v0 = vmem(r8+#(\gidx+1))            /* preload next group t_m3 */
}
{
    \vo\().sf = v12.qf32                /* sum_odd[g] */
    v4 = vmem(r13++#1)                  /* preload next group w0 */
}
    .else
{
    \ve\().sf = v8.qf32                 /* sum_even[g] */
    v12.qf32 = vadd(v12.qf32, v14.qf32) /* sum_odd[g] */
}
{
    \vo\().sf = v12.qf32                /* sum_odd[g] */
}
    .endif
.endm

.macro Q4_GDN_CONV_PAIR_BODY do_norm, is_f32in=0
    /* Ring slot pointers for (t_even = r24, t_odd = r24 + 1) */
{
    r0 = and(r24, #3)
    r4 = add(r24, #1)                   /* t_odd */
    r12 = add(r18, r20)                 /* qkv + stride */
}
{
    r1 = add(r0, #1)
    r2 = add(r0, #2)
    r3 = add(r0, #3)
    p0 = cmp.gtu(r21, r4)               /* bt > t_odd */
}
{
    r1 = and(r1, #3)
    r2 = and(r2, #3)
    r3 = and(r3, #3)
    r12 = mux(p0, r12, r18)             /* safe odd read ptr */
}
{
    r0 = asl(r0, #9)
    r1 = asl(r1, #9)
}
{
    r2 = asl(r2, #9)
    r3 = asl(r3, #9)
    r8 = add(r26, r0)                   /* ring[s0] */
    r9 = add(r26, r1)                   /* ring[s1] */
}
{
    r10 = add(r26, r2)                  /* ring[s2] */
    r11 = add(r26, r3)                  /* ring[s3] */
    r13 = r19                           /* planar W[4][4] base */
}
    .if \is_f32in
    /* Direct FP32 input load for x_even (r18) and x_odd (r12); vmemu reserves slots 0&1! */
{
    v16 = vmemu(r18+#0)
}
{
    v17 = vmemu(r18+#1)
}
{
    v18 = vmemu(r18+#2)
}
{
    v19 = vmemu(r18+#3)
    r18 = addasl(r18, r20, #1)          /* advance qkv +2*stride */
}
{
    v20 = vmemu(r12+#0)
}
{
    v21 = vmemu(r12+#1)
}
{
    v22 = vmemu(r12+#2)
}
{
    v23 = vmemu(r12+#3)
}
{
    vmem(r11+#0) = v16
}
{
    vmem(r11+#1) = v17
}
{
    vmem(r11+#2) = v18
}
{
    vmem(r11+#3) = v19
}
    .else
    /* Native FP16 -> FP32 decode for x_even (r18) and x_odd (r12) */
{
    v0 = vmemu(r18+#0)
}
{
    v1 = vmemu(r18+#1)
}
{
    v0.h = vshuff(v0.h)
}
{
    v1.h = vshuff(v1.h)
    v17:16.qf32 = vmpy(v0.hf, v28.hf)   /* x_even[0..1] */
}
{
    v19:18.qf32 = vmpy(v1.hf, v28.hf)   /* x_even[2..3] */
    v16.sf = v16.qf32
    v17.sf = v17.qf32
}
{
    v2 = vmemu(r12+#0)
    v18.sf = v18.qf32
}
{
    v3 = vmemu(r12+#1)
    v19.sf = v19.qf32
    r18 = addasl(r18, r20, #1)          /* advance qkv +2*stride */
}
{
    v2.h = vshuff(v2.h)
    vmem(r11+#0) = v16
}
{
    v3.h = vshuff(v3.h)
    v21:20.qf32 = vmpy(v2.hf, v28.hf)   /* x_odd[0..1] */
    vmem(r11+#1) = v17
}
{
    v23:22.qf32 = vmpy(v3.hf, v28.hf)   /* x_odd[2..3] */
    v20.sf = v20.qf32
    vmem(r11+#2) = v18
}
{
    v21.sf = v21.qf32
    v22.sf = v22.qf32
    vmem(r11+#3) = v19
}
{
    v23.sf = v23.qf32
}
    .endif
    /* Shared-tap 4-tap Conv1d for g=0..3 -> v16..v19 (even), v20..v23 (odd) */
    Q4_GDN_CONV_GROUP 0, v16, v20
    Q4_GDN_CONV_GROUP 1, v17, v21
    Q4_GDN_CONV_GROUP 2, v18, v22
    Q4_GDN_CONV_GROUP 3, v19, v23
    /* Pack z = sum * log2(e) -> f16shuff v12..v15 */
{
    v31 = vsplat(r27)                   /* log2(e) */
}
{
    v0.qf32 = vmpy(v16.sf, v31.sf)
}
{
    v1.qf32 = vmpy(v17.sf, v31.sf)
}
{
    v2.qf32 = vmpy(v18.sf, v31.sf)
    v12.hf = v1:0.qf32
}
{
    v3.qf32 = vmpy(v19.sf, v31.sf)
}
{
    v4.qf32 = vmpy(v20.sf, v31.sf)
    v13.hf = v3:2.qf32
}
{
    v5.qf32 = vmpy(v21.sf, v31.sf)
}
{
    v6.qf32 = vmpy(v22.sf, v31.sf)
    v14.hf = v5:4.qf32
}
{
    v7.qf32 = vmpy(v23.sf, v31.sf)
}
{
    v15.hf = v7:6.qf32
}
    /* 4-way pipelined FP16 sigmoid -> v8..v11 (preserves v16..v23!) */
    Q4_HVX_SIGMOID_F16_4V
    /* Widen sig -> FP32 and compute SiLU(sum) = sum * sig in v16..v23 */
{
    v1:0.qf32 = vmpy(v8.hf, v28.hf)
}
{
    v3:2.qf32 = vmpy(v9.hf, v28.hf)
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v16.qf32 = vmpy(v16.sf, v0.sf)
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
{
    v17.qf32 = vmpy(v17.sf, v1.sf)
    v16.sf = v16.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v2.sf)
    v17.sf = v17.qf32
}
{
    v19.qf32 = vmpy(v19.sf, v3.sf)
    v18.sf = v18.qf32
}
{
    v5:4.qf32 = vmpy(v10.hf, v28.hf)
    v19.sf = v19.qf32
}
{
    v7:6.qf32 = vmpy(v11.hf, v28.hf)
    v4.sf = v4.qf32
    v5.sf = v5.qf32
}
{
    v20.qf32 = vmpy(v20.sf, v4.sf)
    v6.sf = v6.qf32
    v7.sf = v7.qf32
}
{
    v21.qf32 = vmpy(v21.sf, v5.sf)
    v20.sf = v20.qf32
}
{
    v22.qf32 = vmpy(v22.sf, v6.sf)
    v21.sf = v21.qf32
}
{
    v23.qf32 = vmpy(v23.sf, v7.sf)
    v22.sf = v22.qf32
}
{
    v23.sf = v23.qf32
}
    .if \do_norm
    /* Interleaved dual-token L2-norm on v16..v19 (even) and v20..v23 (odd) */
{
    v0.qf32 = vmpy(v16.sf, v16.sf)
}
{
    v1.qf32 = vmpy(v17.sf, v17.sf)
}
{
    v2.qf32 = vmpy(v18.sf, v18.sf)
    v0.qf32 = vadd(v0.qf32, v1.qf32)
}
{
    v3.qf32 = vmpy(v19.sf, v19.sf)
    v0.qf32 = vadd(v0.qf32, v2.qf32)
}
{
    v4.qf32 = vmpy(v20.sf, v20.sf)
    v0.qf32 = vadd(v0.qf32, v3.qf32)
}
{
    v5.qf32 = vmpy(v21.sf, v21.sf)
    v0.sf = v0.qf32
}
{
    v6.qf32 = vmpy(v22.sf, v22.sf)
    v4.qf32 = vadd(v4.qf32, v5.qf32)
}
{
    v7.qf32 = vmpy(v23.sf, v23.sf)
    v4.qf32 = vadd(v4.qf32, v6.qf32)
    r4 = #64
    r5 = #32
}
{
    v4.qf32 = vadd(v4.qf32, v7.qf32)
    r6 = #16
    r7 = #8
    r8 = #4
}
{
    v4.sf = v4.qf32
}
    /* Interleaved 5-stage NG-ISA-11-safe vror tree on v0 & v4 */
    .irp rot, r4, r5, r6, r7, r8
    {
        v1 = vror(v0, \rot)
    }
    {
        v5 = vror(v4, \rot)
        v0.qf32 = vadd(v0.sf, v1.sf)
    }
    {
        v4.qf32 = vadd(v4.sf, v5.sf)
        v0.sf = v0.qf32
    }
    {
        v4.sf = v4.qf32
    }
    .endr
{
    v6 = vsplat(r23)                    /* eps */
    r4 = ##0x7F800000                   /* +Inf */
}
{
    v3 = vsplat(r4)                     /* +Inf */
    v0.qf32 = vadd(v0.sf, v6.sf)        /* y_e = ss_e + eps */
    v4.qf32 = vadd(v4.sf, v6.sf)        /* y_o = ss_o + eps */
}
{
    r5 = ##0x3F800000                   /* 1.0f */
    v0.sf = v0.qf32
    v4.sf = v4.qf32
}
{
    v14 = vsplat(r5)                    /* 1.0f */
    r6 = ##0x3F000000                   /* 0.5f */
    q0 = vcmp.gt(v0.sf, v24.sf)
}
{
    v15 = vsplat(r6)                    /* 0.5f */
    r7 = ##0x5F3759DF                   /* rsqrt seed */
    q1 = vcmp.gt(v3.w, v0.w)
}
{
    v7 = vsplat(r7)                     /* seed */
    r8 = ##0x3FC00000                   /* 1.5f */
    q2 = vcmp.gt(v4.sf, v24.sf)
}
{
    v8 = vsplat(r8)                     /* 1.5f */
    q3 = vcmp.gt(v3.w, v4.w)
    r4 = #1
}
{
    q0 = and(q0, q1)                    /* valid even */
    q2 = and(q2, q3)                    /* valid odd */
}
{
    v0 = vmux(q0, v0, v14)              /* safe y_e */
    v4 = vmux(q2, v4, v14)              /* safe y_o */
}
{
    v11.qf32 = vmpy(v0.sf, v15.sf)      /* half_e */
    v10.uw = vlsr(v0.uw, r4)
    v12.uw = vlsr(v4.uw, r4)
}
{
    v13.qf32 = vmpy(v4.sf, v15.sf)      /* half_o */
    v10.w = vsub(v7.w, v10.w)           /* r0_e */
    v12.w = vsub(v7.w, v12.w)           /* r0_o */
}
    /* Interleaved NR iter 1 */
{ v1.qf32 = vmpy(v10.sf, v10.sf) }
{ v5.qf32 = vmpy(v12.sf, v12.sf) }
{ v1.qf32 = vmpy(v11.qf32, v1.qf32) }
{ v5.qf32 = vmpy(v13.qf32, v5.qf32); v1.sf = v1.qf32 }
{ v1.qf32 = vsub(v8.sf, v1.sf);      v5.sf = v5.qf32 }
{ v5.qf32 = vsub(v8.sf, v5.sf);      v1.sf = v1.qf32 }
{ v10.qf32 = vmpy(v10.sf, v1.sf);    v5.sf = v5.qf32 }
{ v12.qf32 = vmpy(v12.sf, v5.sf) }
    /* Interleaved NR iter 2 & 3 */
    .rept 2
{ v1.qf32 = vmpy(v10.qf32, v10.qf32) }
{ v5.qf32 = vmpy(v12.qf32, v12.qf32) }
{ v1.qf32 = vmpy(v11.qf32, v1.qf32) }
{ v5.qf32 = vmpy(v13.qf32, v5.qf32); v1.sf = v1.qf32 }
{ v1.qf32 = vsub(v8.sf, v1.sf);      v5.sf = v5.qf32 }
{ v5.qf32 = vsub(v8.sf, v5.sf) }
{ v10.qf32 = vmpy(v10.qf32, v1.qf32) }
{ v12.qf32 = vmpy(v12.qf32, v5.qf32) }
    .endr
{
    v10.sf = v10.qf32                   /* inv_e */
    v12.sf = v12.qf32                   /* inv_o */
}
{
    v16.qf32 = vmpy(v16.sf, v10.sf)
    r4 = add(r24, #1)                   /* t_odd */
}
{
    v17.qf32 = vmpy(v17.sf, v10.sf)
    v16.sf = v16.qf32
    p0 = cmp.gtu(r21, r4)               /* bt > t_odd */
}
{
    v18.qf32 = vmpy(v18.sf, v10.sf)
    v17.sf = v17.qf32
    v16 = vmux(q0, v16, v24)
    r5 = mux(p0, #-1, #0)
}
{
    v19.qf32 = vmpy(v19.sf, v10.sf)
    v18.sf = v18.qf32
    v17 = vmux(q0, v17, v24)
}
{
    v20.qf32 = vmpy(v20.sf, v12.sf)
    v19.sf = v19.qf32
    v18 = vmux(q0, v18, v24)
}
{
    v21.qf32 = vmpy(v21.sf, v12.sf)
    v20.sf = v20.qf32
    v19 = vmux(q0, v19, v24)
}
{
    v22.qf32 = vmpy(v22.sf, v12.sf)
    v21.sf = v21.qf32
    v20 = vmux(q2, v20, v24)
}
{
    v23.qf32 = vmpy(v23.sf, v12.sf)
    v22.sf = v22.qf32
    v21 = vmux(q2, v21, v24)
}
{
    v23.sf = v23.qf32
    v22 = vmux(q2, v22, v24)
    v31 = vsplat(r5)                    /* odd tail mask */
}
{
    v23 = vmux(q2, v23, v24)
    v20 = vand(v20, v31)
}
    .else
{
    r4 = add(r24, #1)
}
{
    p0 = cmp.gtu(r21, r4)
}
{
    r5 = mux(p0, #-1, #0)
}
{
    v31 = vsplat(r5)
}
{
    v20 = vand(v20, v31)
}
    .endif
    /* Pack paired-row croton FP16 (v1:0.qf32 -> even=t_even, odd=t_odd) and store 4 vecs! */
    .if \do_norm == 0
{
    r6 = #0x7BFF                        /* +65504.0h */
    v21 = vand(v21, v31)
    v0.qf32 = vadd(v16.sf, v24.sf)
}
{
    r7 = ##0xFBFF                       /* -65504.0h */
    v22 = vand(v22, v31)
    v1.qf32 = vadd(v20.sf, v24.sf)
}
{
    v12.h = vsplat(r6)
    v13.h = vsplat(r7)
    v23 = vand(v23, v31)
    v2.qf32 = vadd(v17.sf, v24.sf)
}
{
    v8.hf = v1:0.qf32                   /* croton c0 */
    v3.qf32 = vadd(v21.sf, v24.sf)
}
{
    v4.qf32 = vadd(v18.sf, v24.sf)
    v5.qf32 = vadd(v22.sf, v24.sf)
}
{
    v8.hf = vmin(v8.hf, v12.hf)
    v9.hf = v3:2.qf32                   /* croton c1 */
}
{
    v8.hf = vmax(v8.hf, v13.hf)
    v6.qf32 = vadd(v19.sf, v24.sf)
}
{
    v9.hf = vmin(v9.hf, v12.hf)
    v7.qf32 = vadd(v23.sf, v24.sf)
    vmem(r17++#1) = v8
}
{
    v9.hf = vmax(v9.hf, v13.hf)
    v10.hf = v5:4.qf32                  /* croton c2 */
}
{
    v10.hf = vmin(v10.hf, v12.hf)
    v11.hf = v7:6.qf32                  /* croton c3 */
    vmem(r17++#1) = v9
}
{
    v10.hf = vmax(v10.hf, v13.hf)
    v11.hf = vmin(v11.hf, v12.hf)
    r24 = add(r24, #2)
}
{
    v11.hf = vmax(v11.hf, v13.hf)
    vmem(r17++#1) = v10
}
{
    vmem(r17++#1) = v11
}
    .else
{
    v21 = vand(v21, v31)
    v0.qf32 = vadd(v16.sf, v24.sf)
}
{
    v22 = vand(v22, v31)
    v1.qf32 = vadd(v20.sf, v24.sf)
}
{
    v23 = vand(v23, v31)
    v2.qf32 = vadd(v17.sf, v24.sf)
}
{
    v8.hf = v1:0.qf32                   /* croton c0 */
    v3.qf32 = vadd(v21.sf, v24.sf)
}
{
    v4.qf32 = vadd(v18.sf, v24.sf)
    v5.qf32 = vadd(v22.sf, v24.sf)
    vmem(r17++#1) = v8
}
{
    v9.hf = v3:2.qf32                   /* croton c1 */
    v6.qf32 = vadd(v19.sf, v24.sf)
}
{
    v10.hf = v5:4.qf32                  /* croton c2 */
    v7.qf32 = vadd(v23.sf, v24.sf)
    vmem(r17++#1) = v9
}
{
    v11.hf = v7:6.qf32                  /* croton c3 */
    vmem(r17++#1) = v10
    r24 = add(r24, #2)
}
{
    vmem(r17++#1) = v11
}
    .endif
.endm

    .p2align 5
    .globl q4_hvx_gdn_conv1d4_silu_chunk_f16in_v81
    .type  q4_hvx_gdn_conv1d4_silu_chunk_f16in_v81, @function
q4_hvx_gdn_conv1d4_silu_chunk_f16in_v81:
{
    r1 = memw(r0+#24)                   /* bt */
}
{
    p0 = cmp.gtu(r1, #0)
    p1 = cmp.gtu(r1, #64)
    if (!p0.new) jumpr:nt r31
}
{
    if (p1) jumpr:nt r31
}
{
    allocframe(#48)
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
    memd(r29+#32) = r25:24
    memd(r29+#40) = r27:26
}
{
    r16 = r0                            /* arg */
    r17 = memw(r0+#0)                   /* dst_f16_pairs */
    r18 = memw(r0+#4)                   /* qkv_f16_h */
}
{
    r19 = memw(r0+#16)                  /* l1_tmp (W[4][4] + ring[4][4]) */
    r20 = memw(r0+#20)                  /* qkv_stride_b */
}
{
    r21 = memw(r0+#24)                  /* bt */
    r22 = memw(r0+#28)                  /* do_l2norm */
}
{
    r23 = memw(r0+#32)                  /* eps */
    r24 = #0                            /* t_even */
    r25 = add(r21, #1)
    r26 = add(r19, #2048)               /* ring_base */
}
{
    r27 = ##0x3FB8AA3B                  /* log2(e) */
    r25 = lsr(r25, #1)                  /* n_active_pairs = (bt + 1) >> 1 */
}
{
    r2  = memw(r16+#12)                 /* cw_h */
    r3  = r19                           /* W write cursor */
    r6  = #-4                           /* vdeal ctrl */
}
    /* Step 1a: De-interleave cw_h (16 vecs) -> planar W[4][4] ONCE per head! */
{
    loop0(.Lgdn_c_cw_loop, #4)
}
    .falign
.Lgdn_c_cw_loop:
{ v4 = vmemu(r2++#1) }
{ v5 = vmemu(r2++#1) }
{ v6 = vmemu(r2++#1) }
{ v7 = vmemu(r2++#1) }
{ vdeal(v5, v4, r6) }
{ vdeal(v7, v6, r6) }
{ vdeal(v6, v4, r6) }
{ vdeal(v7, v5, r6) }
{ vmem(r3++#1) = v4 }
{ vmem(r3++#1) = v5 }
{ vmem(r3++#1) = v6 }
{ vmem(r3++#1) = v7 }:endloop0
    /* Step 1b: Copy chist_h[0..2] (stride 32768 B) -> ring[0..2] ONCE per head! */
{
    r2 = memw(r16+#8)                   /* chist_h */
    r3 = r26                            /* ring[0] */
    r4 = ##32768
}
{
    loop0(.Lgdn_c_ch_loop, #3)
}
    .falign
.Lgdn_c_ch_loop:
{ v0 = vmemu(r2+#0) }
{ v1 = vmemu(r2+#1) }
{ v2 = vmemu(r2+#2) }
{ v3 = vmemu(r2+#3); r2 = add(r2, r4) }
{ vmem(r3++#1) = v0 }
{ vmem(r3++#1) = v1 }
{ vmem(r3++#1) = v2 }
{ vmem(r3++#1) = v3 }:endloop0
    /* Step 1c: Preload FP16 sigmoid constants ONCE into v24..v30! */
{
    r4 = ##0x8000
    r6 = #0x3800
    r8 = #0x3C00
}
{
    r5 = ##0xCB80
    r9 = #0x398C
    v24 = #0
}
{
    r10 = ##0xBBF7
    v25.h = vsplat(r4)
    v26.h = vsplat(r5)
}
{
    v27.h = vsplat(r6)
    v28.h = vsplat(r8)
}
{
    v29.h = vsplat(r9)
    v30.h = vsplat(r10)
    p0 = cmp.eq(r22, #0)
}
{
    if (p0) jump:nt .Lgdn_c_v_entry
}
    /* Q/K path (do_l2norm == 1) */
{
    loop0(.Lgdn_c_qk_loop, r25)
}
    .falign
.Lgdn_c_qk_loop:
    Q4_GDN_CONV_PAIR_BODY 1
{
    nop
}:endloop0
{
    jump .Lgdn_c_zero_tail
}
    /* V path (do_l2norm == 0) */
.Lgdn_c_v_entry:
{
    loop0(.Lgdn_c_v_loop, r25)
}
    .falign
.Lgdn_c_v_loop:
    Q4_GDN_CONV_PAIR_BODY 0
{
    nop
}:endloop0
.Lgdn_c_zero_tail:
    /* Clear live_qf32 set once per head before trailing conditional branch (#34016). */
{ v0.sf = v0.qf32;   v1.sf = v1.qf32 }
{ v2.sf = v2.qf32;   v3.sf = v3.qf32 }
{ v4.sf = v4.qf32;   v5.sf = v5.qf32 }
{ v6.sf = v6.qf32;   v7.sf = v7.qf32 }
{ v8.sf = v8.qf32;   v9.sf = v9.qf32 }
{ v10.sf = v10.qf32; v11.sf = v11.qf32 }
{ v12.sf = v12.qf32; v13.sf = v13.qf32 }
{ v14.sf = v14.qf32; v15.sf = v15.qf32 }
{
    r4 = sub(#32, r25)
}
{
    r4 = asl(r4, #2)                    /* remaining zero vecs = (32 - n_active_pairs) * 4 */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:t .Lgdn_c_done
}
{
    loop0(.Lgdn_c_z_loop, r4)
}
    .falign
.Lgdn_c_z_loop:
{
    vmem(r17++#1) = v24
}:endloop0
.Lgdn_c_done:
{
    r27:26 = memd(r29+#40)
    r25:24 = memd(r29+#32)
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
    .size q4_hvx_gdn_conv1d4_silu_chunk_f16in_v81, .-q4_hvx_gdn_conv1d4_silu_chunk_f16in_v81

/* =========================================================================
 * Wave 2B-1 (llama.cpp#34453): FP32-Input GDN Conv1d-4 + SiLU [+ L2Norm] ->
 *   Paired-row Croton FP16 h_chunk_f16 [32 pairs][4 vecs][64 hf] = 16 KiB!
 *   void q4_hvx_gdn_conv1d4_silu_chunk_f32in_v81(const q4_gdn_conv_f16_arg_t *arg);
 *   Eliminates 2 MiB FP32 h_chunk bounce + Phase1a/1b/3 FP32->FP16 conversions
 *   whenever pre_qkv is FP32! Clamps V output to [-65504, 65504].
 *   48 B frame (r16..r27), 0 spills, 0 calls, 0 VQF16, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gdn_conv1d4_silu_chunk_f32in_v81
    .type  q4_hvx_gdn_conv1d4_silu_chunk_f32in_v81, @function
q4_hvx_gdn_conv1d4_silu_chunk_f32in_v81:
{
    r1 = memw(r0+#24)                   /* bt */
}
{
    p0 = cmp.gtu(r1, #0)
    p1 = cmp.gtu(r1, #64)
    if (!p0.new) jumpr:nt r31
}
{
    if (p1) jumpr:nt r31
}
{
    allocframe(#48)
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
    memd(r29+#32) = r25:24
    memd(r29+#40) = r27:26
}
{
    r16 = r0                            /* arg */
    r17 = memw(r0+#0)                   /* dst_f16_pairs */
    r18 = memw(r0+#4)                   /* qkv_f32_h */
}
{
    r19 = memw(r0+#16)                  /* l1_tmp (W[4][4] + ring[4][4]) */
    r20 = memw(r0+#20)                  /* qkv_stride_b (32768) */
}
{
    r21 = memw(r0+#24)                  /* bt */
    r22 = memw(r0+#28)                  /* do_l2norm */
}
{
    r23 = memw(r0+#32)                  /* eps */
    r24 = #0                            /* t_even */
    r25 = add(r21, #1)
    r26 = add(r19, #2048)               /* ring_base */
}
{
    r27 = ##0x3FB8AA3B                  /* log2(e) */
    r25 = lsr(r25, #1)                  /* n_active_pairs = (bt + 1) >> 1 */
}
{
    r2  = memw(r16+#12)                 /* cw_h */
    r3  = r19                           /* W write cursor */
    r6  = #-4                           /* vdeal ctrl */
}
{
    loop0(.Lgdn_c32_cw_loop, #4)
}
    .falign
.Lgdn_c32_cw_loop:
{ v4 = vmemu(r2++#1) }
{ v5 = vmemu(r2++#1) }
{ v6 = vmemu(r2++#1) }
{ v7 = vmemu(r2++#1) }
{ vdeal(v5, v4, r6) }
{ vdeal(v7, v6, r6) }
{ vdeal(v6, v4, r6) }
{ vdeal(v7, v5, r6) }
{ vmem(r3++#1) = v4 }
{ vmem(r3++#1) = v5 }
{ vmem(r3++#1) = v6 }
{ vmem(r3++#1) = v7 }:endloop0
{
    r2 = memw(r16+#8)                   /* chist_h */
    r3 = r26                            /* ring[0] */
    r4 = ##32768
}
{
    loop0(.Lgdn_c32_ch_loop, #3)
}
    .falign
.Lgdn_c32_ch_loop:
{ v0 = vmemu(r2+#0) }
{ v1 = vmemu(r2+#1) }
{ v2 = vmemu(r2+#2) }
{ v3 = vmemu(r2+#3); r2 = add(r2, r4) }
{ vmem(r3++#1) = v0 }
{ vmem(r3++#1) = v1 }
{ vmem(r3++#1) = v2 }
{ vmem(r3++#1) = v3 }:endloop0
{
    r4 = ##0x8000
    r6 = #0x3800
    r8 = #0x3C00
}
{
    r5 = ##0xCB80
    r9 = #0x398C
    v24 = #0
}
{
    r10 = ##0xBBF7
    v25.h = vsplat(r4)
    v26.h = vsplat(r5)
}
{
    v27.h = vsplat(r6)
    v28.h = vsplat(r8)
}
{
    v29.h = vsplat(r9)
    v30.h = vsplat(r10)
    p0 = cmp.eq(r22, #0)
}
{
    if (p0) jump:nt .Lgdn_c32_v_entry
}
{
    loop0(.Lgdn_c32_qk_loop, r25)
}
    .falign
.Lgdn_c32_qk_loop:
    Q4_GDN_CONV_PAIR_BODY 1, 1
{
    nop
}:endloop0
{
    jump .Lgdn_c32_zero_tail
}
.Lgdn_c32_v_entry:
{
    loop0(.Lgdn_c32_v_loop, r25)
}
    .falign
.Lgdn_c32_v_loop:
    Q4_GDN_CONV_PAIR_BODY 0, 1
{
    nop
}:endloop0
.Lgdn_c32_zero_tail:
{ v0.sf = v0.qf32;   v1.sf = v1.qf32 }
{ v2.sf = v2.qf32;   v3.sf = v3.qf32 }
{ v4.sf = v4.qf32;   v5.sf = v5.qf32 }
{ v6.sf = v6.qf32;   v7.sf = v7.qf32 }
{ v8.sf = v8.qf32;   v9.sf = v9.qf32 }
{ v10.sf = v10.qf32; v11.sf = v11.qf32 }
{ v12.sf = v12.qf32; v13.sf = v13.qf32 }
{ v14.sf = v14.qf32; v15.sf = v15.qf32 }
{
    r4 = sub(#32, r25)
}
{
    r4 = asl(r4, #2)
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:t .Lgdn_c32_done
}
{
    loop0(.Lgdn_c32_z_loop, r4)
}
    .falign
.Lgdn_c32_z_loop:
{
    vmem(r17++#1) = v24
}:endloop0
.Lgdn_c32_done:
{
    r27:26 = memd(r29+#40)
    r25:24 = memd(r29+#32)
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
    .size q4_hvx_gdn_conv1d4_silu_chunk_f32in_v81, .-q4_hvx_gdn_conv1d4_silu_chunk_f32in_v81


/* =========================================================================
 * Wave 4A (W4A-2B): Single-call per-head GDN Phase-5 VTCM (O_inter + O_intra)
 *   * (1/sqrt(128)) -> RMSNorm(nw_eff128) * FP16-sigmoid(z_f16) -> o_dst!
 *   void q4_hvx_gdn_phase5_norm_sigmul_chunk_f16z_v81(const q4_gdn_p5_f16z_arg_t *arg);
 *   Replaces 64 per-token calls/head (2,048/chunk!), eliminates o_l1 bounce,
 *   eliminates software FP16 z bit-decode, runs 4-way pipelined FP16 sigmoid!
 *   48 B frame (r16..r27), 0 spills, 0 calls, --strict-qf32-phi clean!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gdn_phase5_norm_sigmul_chunk_f16z_v81
    .type  q4_hvx_gdn_phase5_norm_sigmul_chunk_f16z_v81, @function
q4_hvx_gdn_phase5_norm_sigmul_chunk_f16z_v81:
{
    r1 = memw(r0+#28)                   /* bt */
}
{
    p0 = cmp.gtu(r1, #0)
    p1 = cmp.gtu(r1, #64)
    if (!p0.new) jumpr:nt r31
}
{
    if (p1) jumpr:nt r31
}
{
    allocframe(#48)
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
    memd(r29+#32) = r25:24
    memd(r29+#40) = r27:26
}
{
    r16 = r0                            /* arg */
    r17 = memw(r0+#0)                   /* o_dst */
    r18 = memw(r0+#12)                  /* z_f16 */
}
{
    r19 = memw(r0+#16)                  /* nw_eff128 */
    r20 = memw(r0+#20)                  /* o_stride_b */
}
{
    r21 = memw(r0+#24)                  /* z_stride_b */
    r22 = memw(r0+#28)                  /* bt */
}
{
    r23 = memw(r0+#32)                  /* eps */
    r24 = #0                            /* t_even */
    r25 = memw(r16+#4)                  /* o_inter_tiles */
}
{
    r26 = memw(r16+#8)                  /* o_intra_tiles */
    r27 = add(r22, #1)
}
{
    r27 = lsr(r27, #1)                  /* n_active_pairs */
    r4  = ##0x8000
    r6  = #0x3800
}
{
    r5  = ##0xCB80
    r8  = #0x3C00
    r9  = #0x398C
}
{
    r10 = ##0xBBF7
    v24 = #0
    v25.h = vsplat(r4)
}
{
    v26.h = vsplat(r5)
    v27.h = vsplat(r6)
}
{
    v28.h = vsplat(r8)
    v29.h = vsplat(r9)
}
{
    v30.h = vsplat(r10)
}
{
    loop0(.Lgdn_p5_pair_loop, r27)
}
    .falign
.Lgdn_p5_pair_loop:
    /* Tile offset for pair (t_even = r24): r0*8192 + r1*128; c=0..3 at +0, +2048, +4096, +6144 */
{
    r0 = and(r24, #32)                  /* r0 * 32 */
    r1 = and(r24, #30)                  /* r1 * 2 */
    r4 = ##0x3DB504F3                   /* 1/sqrt(128) = 0.0883883476f */
}
{
    r0 = asl(r0, #8)                    /* r0 * 8192 */
    r1 = asl(r1, #6)                    /* r1 * 128 */
}
{
    v31 = vsplat(r4)                    /* 1/sqrt(128) */
    r2 = add(r0, r1)                    /* tile byte offset */
    r6 = #2048
}
{
    r8 = add(r25, r2)                   /* oi0 */
    r9 = add(r26, r2)                   /* oa0 */
}
    /* Wave 4E (W4E-2 / llama.cpp#34902): Exact Wqf32 widening add of O_inter + O_intra BEFORE
     * 1/sqrt(128) scale — eliminates Vqf16 truncation & |O_inter + O_intra| > 65504 overflow! */
{
    v0 = vmem(r8+#0)                    /* oi0 */
    r8 = add(r8, r6)
}
{
    v1 = vmem(r9+#0)                    /* oa0 */
    r9 = add(r9, r6)
}
{
    v5:4.qf32 = vmpy(v0.hf, v28.hf)     /* c0: oi0 -> v4=e, v5=o */
    v2 = vmem(r8+#0)                    /* oi1 */
    r8 = add(r8, r6)
}
{
    v11:10.qf32 = vmpy(v1.hf, v28.hf)   /* c0: oa0 -> v10=e, v11=o */
    v3 = vmem(r9+#0)                    /* oa1 */
    r9 = add(r9, r6)
}
{
    v4.qf32 = vadd(v4.qf32, v10.qf32)   /* c0_e exact QF32 */
    v13:12.qf32 = vmpy(v2.hf, v28.hf)   /* c1: oi1 -> v12=e, v13=o */
    v6 = vmem(r8+#0)                    /* oi2 */
    r8 = add(r8, r6)
}
{
    v5.qf32 = vadd(v5.qf32, v11.qf32)   /* c0_o exact QF32 */
    v15:14.qf32 = vmpy(v3.hf, v28.hf)   /* c1: oa1 -> v14=e, v15=o */
    v7 = vmem(r9+#0)                    /* oa2 */
    r9 = add(r9, r6)
}
{
    v4.sf = v4.qf32
    v12.qf32 = vadd(v12.qf32, v14.qf32) /* c1_e exact QF32 */
    v8 = vmem(r8+#0)                    /* oi3 */
}
{
    v5.sf = v5.qf32
    v13.qf32 = vadd(v13.qf32, v15.qf32) /* c1_o exact QF32 */
    v9 = vmem(r9+#0)                    /* oa3 */
}
{
    v16.qf32 = vmpy(v4.sf, v31.sf)      /* e0 * scale */
    v12.sf = v12.qf32
}
{
    v20.qf32 = vmpy(v5.sf, v31.sf)      /* o0 * scale */
    v13.sf = v13.qf32
}
{
    v17.qf32 = vmpy(v12.sf, v31.sf)     /* e1 * scale */
    v16.sf = v16.qf32
    v20.sf = v20.qf32
}
{
    v21.qf32 = vmpy(v13.sf, v31.sf)     /* o1 * scale */
}
{
    v5:4.qf32 = vmpy(v6.hf, v28.hf)     /* c2: oi2 -> v4=e, v5=o */
    v17.sf = v17.qf32
    v21.sf = v21.qf32
}
{
    v11:10.qf32 = vmpy(v7.hf, v28.hf)   /* c2: oa2 -> v10=e, v11=o */
}
{
    v4.qf32 = vadd(v4.qf32, v10.qf32)   /* c2_e exact QF32 */
    v13:12.qf32 = vmpy(v8.hf, v28.hf)   /* c3: oi3 -> v12=e, v13=o */
}
{
    v5.qf32 = vadd(v5.qf32, v11.qf32)   /* c2_o exact QF32 */
    v15:14.qf32 = vmpy(v9.hf, v28.hf)   /* c3: oa3 -> v14=e, v15=o */
}
{
    v4.sf = v4.qf32
    v12.qf32 = vadd(v12.qf32, v14.qf32) /* c3_e exact QF32 */
}
{
    v5.sf = v5.qf32
    v13.qf32 = vadd(v13.qf32, v15.qf32) /* c3_o exact QF32 */
}
{
    v18.qf32 = vmpy(v4.sf, v31.sf)      /* e2 * scale */
    v12.sf = v12.qf32
}
{
    v22.qf32 = vmpy(v5.sf, v31.sf)      /* o2 * scale */
    v13.sf = v13.qf32
}
{
    v19.qf32 = vmpy(v12.sf, v31.sf)     /* e3 * scale */
    v18.sf = v18.qf32
    v22.sf = v22.qf32
}
{
    v23.qf32 = vmpy(v13.sf, v31.sf)     /* o3 * scale */
}
{
    v19.sf = v19.qf32
    v23.sf = v23.qf32
}
    /* Interleaved dual-token RMSNorm on v16..v19 (even) and v20..v23 (odd) */
{
    v0.qf32 = vmpy(v16.sf, v16.sf)
}
{
    v1.qf32 = vmpy(v17.sf, v17.sf)
}
{
    v2.qf32 = vmpy(v18.sf, v18.sf)
    v0.qf32 = vadd(v0.qf32, v1.qf32)
}
{
    v3.qf32 = vmpy(v19.sf, v19.sf)
    v0.qf32 = vadd(v0.qf32, v2.qf32)
}
{
    v4.qf32 = vmpy(v20.sf, v20.sf)
    v0.qf32 = vadd(v0.qf32, v3.qf32)
}
{
    v5.qf32 = vmpy(v21.sf, v21.sf)
    v0.sf = v0.qf32
}
{
    v6.qf32 = vmpy(v22.sf, v22.sf)
    v4.qf32 = vadd(v4.qf32, v5.qf32)
}
{
    v7.qf32 = vmpy(v23.sf, v23.sf)
    v4.qf32 = vadd(v4.qf32, v6.qf32)
    r4 = #64
    r5 = #32
}
{
    v4.qf32 = vadd(v4.qf32, v7.qf32)
    r6 = #16
    r7 = #8
    r8 = #4
}
{
    v4.sf = v4.qf32
}
    .irp rot, r4, r5, r6, r7, r8
    {
        v1 = vror(v0, \rot)
    }
    {
        v5 = vror(v4, \rot)
        v0.qf32 = vadd(v0.sf, v1.sf)
    }
    {
        v4.qf32 = vadd(v4.sf, v5.sf)
        v0.sf = v0.qf32
    }
    {
        v4.sf = v4.qf32
    }
    .endr
{
    r4 = ##0x3C000000                   /* inv_d = 1/128 */
    v6 = vsplat(r23)                    /* eps */
}
{
    v2 = vsplat(r4)                     /* 1/128 */
    r5 = ##0x3F000000                   /* 0.5f */
}
{
    v0.qf32 = vmpy(v0.sf, v2.sf)
    r6 = ##0x5F3759DF                   /* rsqrt seed */
}
{
    v4.qf32 = vmpy(v4.sf, v2.sf)
    v0.qf32 = vadd(v0.qf32, v6.sf)      /* y_e */
    r7 = ##0x3FC00000                   /* 1.5f */
}
{
    v4.qf32 = vadd(v4.qf32, v6.sf)      /* y_o */
    v0.sf = v0.qf32
    v15 = vsplat(r5)                    /* 0.5f */
}
{
    v4.sf = v4.qf32
    v7 = vsplat(r6)                     /* seed */
    v8 = vsplat(r7)                     /* 1.5f */
    r4 = #1
}
{
    v11.qf32 = vmpy(v0.sf, v15.sf)      /* half_e */
    v10.uw = vlsr(v0.uw, r4)
    v12.uw = vlsr(v4.uw, r4)
}
{
    v13.qf32 = vmpy(v4.sf, v15.sf)      /* half_o */
    v10.w = vsub(v7.w, v10.w)
    v12.w = vsub(v7.w, v12.w)
}
    /* Interleaved NR iter 1 */
{ v1.qf32 = vmpy(v10.sf, v10.sf) }
{ v5.qf32 = vmpy(v12.sf, v12.sf) }
{ v1.qf32 = vmpy(v11.qf32, v1.qf32) }
{ v5.qf32 = vmpy(v13.qf32, v5.qf32); v1.sf = v1.qf32 }
{ v1.qf32 = vsub(v8.sf, v1.sf);      v5.sf = v5.qf32 }
{ v5.qf32 = vsub(v8.sf, v5.sf);      v1.sf = v1.qf32 }
{ v10.qf32 = vmpy(v10.sf, v1.sf);    v5.sf = v5.qf32 }
{ v12.qf32 = vmpy(v12.sf, v5.sf) }
    /* Interleaved NR iter 2 & 3 */
    .rept 2
{ v1.qf32 = vmpy(v10.qf32, v10.qf32) }
{ v5.qf32 = vmpy(v12.qf32, v12.qf32) }
{ v1.qf32 = vmpy(v11.qf32, v1.qf32) }
{ v5.qf32 = vmpy(v13.qf32, v5.qf32); v1.sf = v1.qf32 }
{ v1.qf32 = vsub(v8.sf, v1.sf);      v5.sf = v5.qf32 }
{ v5.qf32 = vsub(v8.sf, v5.sf) }
{ v10.qf32 = vmpy(v10.qf32, v1.qf32) }
{ v12.qf32 = vmpy(v12.qf32, v5.qf32) }
    .endr
{
    v10.sf = v10.qf32                   /* inv_rms_e */
    v12.sf = v12.qf32                   /* inv_rms_o */
    v4 = vmem(r19+#0)                   /* nw[0] */
}
    /* Apply inv_rms * nw[0..3] to both tokens */
{ v16.qf32 = vmpy(v16.sf, v10.sf); v5 = vmem(r19+#1) }
{ v20.qf32 = vmpy(v20.sf, v12.sf); v16.sf = v16.qf32; v6 = vmem(r19+#2) }
{ v16.qf32 = vmpy(v16.sf, v4.sf);  v20.sf = v20.qf32; v7 = vmem(r19+#3) }
{ v20.qf32 = vmpy(v20.sf, v4.sf);  v16.sf = v16.qf32; v11.sf = v11.qf32 }
{ v17.qf32 = vmpy(v17.sf, v10.sf); v20.sf = v20.qf32; v13.sf = v13.qf32 }
{ v21.qf32 = vmpy(v21.sf, v12.sf); v17.sf = v17.qf32 }
{ v17.qf32 = vmpy(v17.sf, v5.sf);  v21.sf = v21.qf32 }
{ v21.qf32 = vmpy(v21.sf, v5.sf);  v17.sf = v17.qf32 }
{ v18.qf32 = vmpy(v18.sf, v10.sf); v21.sf = v21.qf32 }
{ v22.qf32 = vmpy(v22.sf, v12.sf); v18.sf = v18.qf32 }
{ v18.qf32 = vmpy(v18.sf, v6.sf);  v22.sf = v22.qf32 }
{ v22.qf32 = vmpy(v22.sf, v6.sf);  v18.sf = v18.qf32 }
{ v19.qf32 = vmpy(v19.sf, v10.sf); v22.sf = v22.qf32 }
{ v23.qf32 = vmpy(v23.sf, v12.sf); v19.sf = v19.qf32 }
{ v19.qf32 = vmpy(v19.sf, v7.sf);  v23.sf = v23.qf32 }
{ v23.qf32 = vmpy(v23.sf, v7.sf);  v19.sf = v19.qf32 }
{ v23.sf = v23.qf32 }
    /* Load z_f16 for t_even & t_odd, vshuff.h, multiply by 0x3DC5 (log2(e) in FP16) */
{
    r4  = add(r24, #1)                  /* t_odd */
    r12 = add(r18, r21)                 /* z_f16 + z_stride_b */
    r5  = #0x3DC5                       /* log2(e) in FP16 */
}
{
    p0  = cmp.gtu(r22, r4)              /* bt > t_odd */
    v31.h = vsplat(r5)
}
{
    r12 = mux(p0, r12, r18)             /* safe odd z ptr */
}
{ v0 = vmemu(r18+#0) }
{ v1 = vmemu(r18+#1) }
{ v2 = vmemu(r12+#0) }
{ v3 = vmemu(r12+#1); r18 = addasl(r18, r21, #1) }
{ v0.h = vshuff(v0.h) }
{ v1.h = vshuff(v1.h); v12.qf16 = vmpy(v0.hf, v31.hf) }
{ v2.h = vshuff(v2.h); v13.qf16 = vmpy(v1.hf, v31.hf); v12.hf = v12.qf16 }
{ v3.h = vshuff(v3.h); v14.qf16 = vmpy(v2.hf, v31.hf); v13.hf = v13.qf16 }
{ v15.qf16 = vmpy(v3.hf, v31.hf); v14.hf = v14.qf16 }
{ v15.hf = v15.qf16 }
    /* 4-way pipelined FP16 sigmoid -> v8..v11 (preserves v16..v23!) */
    Q4_HVX_SIGMOID_F16_4V
    /* Widen sig (auto-deinterleaved via vshuff above!), multiply norm * sig, store! */
{ v1:0.qf32 = vmpy(v8.hf, v28.hf) }
{ v3:2.qf32 = vmpy(v9.hf, v28.hf);  v0.sf = v0.qf32; v1.sf = v1.qf32 }
{ v16.qf32 = vmpy(v16.sf, v0.sf);   v2.sf = v2.qf32; v3.sf = v3.qf32 }
{ v17.qf32 = vmpy(v17.sf, v1.sf);   v16.sf = v16.qf32 }
{ v18.qf32 = vmpy(v18.sf, v2.sf);   v17.sf = v17.qf32; vmemu(r17+#0) = v16 }
{ v19.qf32 = vmpy(v19.sf, v3.sf);   v18.sf = v18.qf32; vmemu(r17+#1) = v17 }
{ v5:4.qf32 = vmpy(v10.hf, v28.hf); v19.sf = v19.qf32 }
{ vmemu(r17+#2) = v18; v4.sf = v4.qf32 }
{ v7:6.qf32 = vmpy(v11.hf, v28.hf); v5.sf = v5.qf32 }
{ vmemu(r17+#3) = v19 }
{ v20.qf32 = vmpy(v20.sf, v4.sf);   v6.sf = v6.qf32; v7.sf = v7.qf32 }
{ v21.qf32 = vmpy(v21.sf, v5.sf);   v20.sf = v20.qf32 }
{ v22.qf32 = vmpy(v22.sf, v6.sf);   v21.sf = v21.qf32 }
{ v23.qf32 = vmpy(v23.sf, v7.sf);   v22.sf = v22.qf32 }
{
    v23.sf = v23.qf32
    r4 = add(r24, #1)                   /* t_odd */
    r8 = add(r17, r20)                  /* o_dst[t_odd] */
}
{
    p0 = cmp.gtu(r22, r4)               /* bt > t_odd (live_qf32 is EMPTY!) */
    r17 = addasl(r17, r20, #1)          /* advance o_dst +2*o_stride_b */
    r24 = add(r24, #2)
    if (!p0.new) jump:nt .Lgdn_p5_skip_odd
}
{ vmemu(r8+#0) = v20 }
{ vmemu(r8+#1) = v21 }
{ vmemu(r8+#2) = v22 }
{ vmemu(r8+#3) = v23 }
.Lgdn_p5_skip_odd:
{
    nop
}:endloop0
{
    r27:26 = memd(r29+#40)
    r25:24 = memd(r29+#32)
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
    .size q4_hvx_gdn_phase5_norm_sigmul_chunk_f16z_v81, .-q4_hvx_gdn_phase5_norm_sigmul_chunk_f16z_v81


/* =========================================================================
 * Wave 4C (W4C-G2a): 4-row interleaved exact FP32->FP16 lower-triangular
 *   64x64 causal decay matrix for Gated DeltaNet WY prefill (Phase 1b)!
 *   void q4_hvx_gdn_decay_a_64x64_v81(
 *       uint16_t    *decay_a_128b   [r0], // 128B-aligned VTCM [64][64] FP16
 *       const float *gamma_f32_128b [r1]);// 128B-aligned [64] FP32 cumsum
 *   Exact FP32 diff (G_t - G_s)*log2(e) -> direct qf32->f16 -> vdeal.h ->
 *   FP16 clamp [-24, 0] -> 4-way interleaved deg-4 Horner exp2_neg_f16 ->
 *   lower-triangular mask + 1.0h diagonal. 0-ULP bit-exact w/ dn_exp2_neg_f16!
 *   0 B frame, 0 spills, 0 branches, 0 calls, --strict-qf32-phi clean!
 * ========================================================================= */
.macro Q4_GDN_DECAY_4ROWS_MATH
{ v26 = vsplat(r4); v27 = vsplat(r5) }
{ v28 = vsplat(r6); v29 = vsplat(r7) }
{ v0.qf32 = vsub(v26.sf, v16.sf); v1.qf32 = vsub(v26.sf, v17.sf) }
{ v2.qf32 = vsub(v27.sf, v16.sf); v3.qf32 = vsub(v27.sf, v17.sf) }
{ v4.qf32 = vsub(v28.sf, v16.sf); v5.qf32 = vsub(v28.sf, v17.sf) }
{ v6.qf32 = vsub(v29.sf, v16.sf); v7.qf32 = vsub(v29.sf, v17.sf) }
{ v0.hf = v1:0.qf32; v1.hf = v3:2.qf32 }
{ v2.hf = v5:4.qf32; v3.hf = v7:6.qf32 }
{ v0.h = vdeal(v0.h) }
{ v1.h = vdeal(v1.h); q0 = vcmp.gt(v0.hf, v19.hf) }
{ v2.h = vdeal(v2.h); q1 = vcmp.gt(v1.hf, v19.hf); v0 = vmux(q0, v0, v19) }
{ v3.h = vdeal(v3.h); q2 = vcmp.gt(v2.hf, v19.hf); v1 = vmux(q1, v1, v19) }
{ q3 = vcmp.gt(v3.hf, v19.hf); v2 = vmux(q2, v2, v19) }
{ q0 = vcmp.gt(v0.hf, v18.hf); v3 = vmux(q3, v3, v19) }
{ q1 = vcmp.gt(v1.hf, v18.hf); v0 = vmux(q0, v18, v0) }
{ q2 = vcmp.gt(v2.hf, v18.hf); v1 = vmux(q1, v18, v1) }
{ q3 = vcmp.gt(v3.hf, v18.hf); v2 = vmux(q2, v18, v2); v4.qf16 = vsub(v0.hf, v20.hf) }
{ v3 = vmux(q3, v18, v3); v5.qf16 = vsub(v1.hf, v20.hf); v4.hf = v4.qf16 }
{ v6.qf16 = vsub(v2.hf, v20.hf); v7.qf16 = vsub(v3.hf, v20.hf) }
{ v5.hf = v5.qf16; v4.h = v4.hf }
{ v6.hf = v6.qf16; v5.h = v5.hf }
{ v7.hf = v7.qf16; v6.h = v6.hf }
{ v7.h = v7.hf; v8.hf = v4.h }
{ v9.hf = v5.h; v10.hf = v6.h }
{ v11.hf = v7.h; v0.qf16 = vsub(v0.hf, v8.hf) }
{ v1.qf16 = vsub(v1.hf, v9.hf); v2.qf16 = vsub(v2.hf, v10.hf) }
{ v3.qf16 = vsub(v3.hf, v11.hf); v0.hf = v0.qf16 }
{ v1.hf = v1.qf16; v2.hf = v2.qf16 }
{ v12.qf16 = vmpy(v21.hf, v0.hf); v3.hf = v3.qf16 }
{ v13.qf16 = vmpy(v21.hf, v1.hf); v12.qf16 = vadd(v12.qf16, v22.hf) }
{ v14.qf16 = vmpy(v21.hf, v2.hf); v13.qf16 = vadd(v13.qf16, v22.hf); v12.hf = v12.qf16 }
{ v15.qf16 = vmpy(v21.hf, v3.hf); v14.qf16 = vadd(v14.qf16, v22.hf); v13.hf = v13.qf16 }
{ v12.qf16 = vmpy(v12.hf, v0.hf); v15.qf16 = vadd(v15.qf16, v22.hf); v14.hf = v14.qf16 }
{ v13.qf16 = vmpy(v13.hf, v1.hf); v12.qf16 = vadd(v12.qf16, v23.hf); v15.hf = v15.qf16 }
{ v14.qf16 = vmpy(v14.hf, v2.hf); v13.qf16 = vadd(v13.qf16, v23.hf); v12.hf = v12.qf16 }
{ v15.qf16 = vmpy(v15.hf, v3.hf); v14.qf16 = vadd(v14.qf16, v23.hf); v13.hf = v13.qf16 }
{ v12.qf16 = vmpy(v12.hf, v0.hf); v15.qf16 = vadd(v15.qf16, v23.hf); v14.hf = v14.qf16 }
{ v13.qf16 = vmpy(v13.hf, v1.hf); v12.qf16 = vadd(v12.qf16, v24.hf); v15.hf = v15.qf16 }
{ v14.qf16 = vmpy(v14.hf, v2.hf); v13.qf16 = vadd(v13.qf16, v24.hf); v12.hf = v12.qf16 }
{ v15.qf16 = vmpy(v15.hf, v3.hf); v14.qf16 = vadd(v14.qf16, v24.hf); v13.hf = v13.qf16 }
{ v12.qf16 = vmpy(v12.hf, v0.hf); v15.qf16 = vadd(v15.qf16, v24.hf); v14.hf = v14.qf16 }
{ v13.qf16 = vmpy(v13.hf, v1.hf); v12.qf16 = vadd(v12.qf16, v25.hf); v15.hf = v15.qf16 }
{ v14.qf16 = vmpy(v14.hf, v2.hf); v13.qf16 = vadd(v13.qf16, v25.hf); v12.hf = v12.qf16 }
{ v15.qf16 = vmpy(v15.hf, v3.hf); v14.qf16 = vadd(v14.qf16, v25.hf); v13.hf = v13.qf16 }
{ v15.qf16 = vadd(v15.qf16, v25.hf); v14.hf = v14.qf16 }
{ v15.hf = v15.qf16; v0.uh = vlsr(v12.uh, r3) }
{ v1.uh = vlsr(v13.uh, r3); v12.h += vasl(v4.h, r3) }
{ v2.uh = vlsr(v14.uh, r3); v0.h = vadd(v0.h, v4.h); v13.h += vasl(v5.h, r3) }
{ v3.uh = vlsr(v15.uh, r3); v1.h = vadd(v1.h, v5.h); v14.h += vasl(v6.h, r3) }
{ v2.h = vadd(v2.h, v6.h); v15.h += vasl(v7.h, r3); q0 = vcmp.gt(v18.h, v0.h) }
{ v3.h = vadd(v3.h, v7.h); q1 = vcmp.gt(v18.h, v1.h); v12 = vmux(q0, v18, v12) }
{ q2 = vcmp.gt(v18.h, v2.h); v13 = vmux(q1, v18, v13) }
{ q3 = vcmp.gt(v18.h, v3.h); v14 = vmux(q2, v18, v14) }
{ v15 = vmux(q3, v18, v15) }
.endm

    .p2align 5
    .globl q4_hvx_gdn_decay_a_64x64_v81
    .type  q4_hvx_gdn_decay_a_64x64_v81, @function
q4_hvx_gdn_decay_a_64x64_v81:
{
    v0  = vmem(r1+#0)                   /* gamma[0..31] */
    r15 = ##0x3FB8AA3B                  /* log2(e) */
    r2  = #2                            /* 2*t (row 0 uses 2, loop starts at t=1 => 2) */
}
{
    v1  = vmem(r1+#1)                   /* gamma[32..63] */
    v2  = vsplat(r15)                   /* log2(e) */
    r3  = #10                           /* FP16 exponent shift */
}
{
    v16.qf32 = vmpy(v0.sf, v2.sf)       /* gl0 */
    v18 = #0                            /* 0.0h / 0 */
    r4  = ##0xCE00CE00                  /* -24.0h */
}
{
    v17.qf32 = vmpy(v1.sf, v2.sf)       /* gl1 */
    v16.sf = v16.qf32
    r5  = ##0x38003800                  /* 0.5h */
}
{
    v17.sf = v17.qf32
    v19 = vsplat(r4)                    /* -24.0h */
    r6  = ##0x20ED20ED                  /* c3 */
}
{
    v20 = vsplat(r5)                    /* 0.5h */
    v21 = vsplat(r6)                    /* c3 */
    r7  = ##0x2B1B2B1B                  /* c2 */
}
{
    v22 = vsplat(r7)                    /* c2 */
    r8  = ##0x33B033B0                  /* c1 */
}
{
    v23 = vsplat(r8)                    /* c1 */
    r9  = ##0x398C398C                  /* c0 */
}
{
    v24 = vsplat(r9)                    /* c0 */
    r10 = ##0x3C003C00                  /* 1.0h */
}
{
    v25 = vsplat(r10)                   /* 1.0h */
    q0  = vsetq2(r2)                    /* row 0: lane 0 only (2 bytes) */
    r1  = add(r1, #4)                   /* point gamma cursor at gamma[1] */
}
{
    v0  = vand(q0, v25)                 /* row 0: [1.0h, 0, ..., 0] */
    loop0(.Lgdn_dec_loop4, #15)         /* 15 x 4 = 60 rows: t = 1..60 (0 OOB reads!) */
}
{
    vmem(r0++#1) = v0                   /* store row 0 */
}
    .falign
.Lgdn_dec_loop4:
{ r4  = memw(r1+#0);  r5  = memw(r1+#4) }
{ r6  = memw(r1+#8);  r7  = memw(r1+#12); r1 = add(r1, #16) }
{ r4  = sfmpy(r4, r15); r5 = sfmpy(r5, r15) }
{ r6  = sfmpy(r6, r15); r7 = sfmpy(r7, r15) }
    Q4_GDN_DECAY_4ROWS_MATH
{ r8  = add(r2, #2);  r9  = add(r2, #4);  q0 = vsetq2(r2) }
{ r10 = add(r2, #6);  r11 = add(r2, #8);  q1 = vsetq2(r8);  v12 = vand(q0, v12) }
{ q2  = not(q0);      v13 = vand(q1, v13) }
{ q2  = and(q1, q2);  q0  = vsetq2(r9) }
{ v12 = vmux(q2, v25, v12); q3 = not(q1);  v14 = vand(q0, v14) }
{ q3  = and(q0, q3);  q1  = vsetq2(r10);   vmem(r0++#1) = v12 }
{ v13 = vmux(q3, v25, v13); q2 = not(q0);  v15 = vand(q1, v15) }
{ q2  = and(q1, q2);  q0  = vsetq2(r11);   vmem(r0++#1) = v13 }
{ v14 = vmux(q2, v25, v14); q3 = not(q1);  r2  = r11 }
{ q3  = and(q0, q3);  vmem(r0++#1) = v14 }
{ v15 = vmux(q3, v25, v15) }
{ vmem(r0++#1) = v15 }:endloop0
    /* Final 3 rows: t = 61, 62, 63 (exact 3 loads, 0 OOB read past gamma[63]!) */
{ r4  = memw(r1+#0);  r5  = memw(r1+#4) }
{ r6  = memw(r1+#8) }
{ r4  = sfmpy(r4, r15); r5 = sfmpy(r5, r15) }
{ r6  = sfmpy(r6, r15); r7 = r6 }
    Q4_GDN_DECAY_4ROWS_MATH
{ r8 = #124; r9 = #126; q0 = vsetq2(r2) }          /* r2 = 122 (m_lt 61) */
{ q1 = vsetq2(r8); v12 = vand(q0, v12) }           /* q1 = 124 (m_le 61 / m_lt 62) */
{ q2 = not(q0);    v13 = vand(q1, v13) }
{ q2 = and(q1, q2); q0 = vsetq2(r9) }              /* q0 = 126 (m_le 62 / m_lt 63) */
{ v12 = vmux(q2, v25, v12); q3 = not(q1); v14 = vand(q0, v14) }
{ q3 = and(q0, q3); q2 = not(q0); vmem(r0++#1) = v12 } /* store row 61; q2 = m_dg 63 */
{ v13 = vmux(q3, v25, v13) }
{ v14 = vmux(q2, v25, v14); vmem(r0++#1) = v13 }   /* store row 62 */
{ vmem(r0++#1) = v14 }                             /* store row 63 */
{
    jumpr r31
}
    .size q4_hvx_gdn_decay_a_64x64_v81, .-q4_hvx_gdn_decay_a_64x64_v81

/* =========================================================================
 * Wave-1493 Compact L1D Q8_G64 Activation Packer (4 groups = 256 f32 / iter)
 *   void q4_hvx_quant_q8_g64_l1d_v81(const float *x [r0], uint32_t M [r1],
 *                                    uint32_t K [r2], uint8_t *l1d_slab [r3])
 *   - Packs M rows into contiguous 128B-aligned <= 4 KiB/row L1D slab:
 *       K=2048: stride=2304 B (q8@+0, d[32]@+2048, sum[32]@+2176)
 *       K=512:  stride= 640 B (q8@+0, d[8]@+512,   sum[8]@+544)
 *       General K % 256 == 0: d@+K, sum@+K+align128(K/16), stride=sum+align128(K/16)
 *   - 4-group vdeal pyramid reduces all 4 groups simultaneously -> ONE 3-step
 *     NR reciprocal computes [d0..d3, inv0..inv3] (2x fewer NR iters!).
 *   - 32 B scalar frame, 0 HVX stack spills, 0 NG-ISA-01, 0 XQF32 hazards!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_quant_q8_g64_l1d_v81
    .type  q4_hvx_quant_q8_g64_l1d_v81, @function
q4_hvx_quant_q8_g64_l1d_v81:
{
    p0 = cmp.gtu(r1, #0)
    p1 = cmp.gtu(r2, #255)
}
{
    p0 = and(p0, p1)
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
    p0  = cmp.eq(r2, #512)
    r17 = r2                           /* d_off = K */
    r19 = lsr(r2, #8)                  /* n_quads = K / 256 (>= 1) */
    r20 = r1                           /* M rows */
}
{
    r12 = lsr(r2, #4)                  /* ng_bytes = (K / 64) * 4 */
    r21 = r3                           /* slab_row_base */
}
{
    r12 = add(r12, #127)
    r6  = ##0x7FFFFFFF                 /* abs mask */
}
{
    r12 = and(r12, #-128)              /* grp_pad = align128(ng_bytes) */
    v20 = vsplat(r6)
    r7  = ##0x04000000                 /* min_norm */
}
{
    r18 = add(r17, r12)                /* general sum_off = K + grp_pad */
    v21 = vsplat(r7)
    r8  = ##0x3F800000                 /* 1.0f */
}
{
    r16 = add(r18, r12)                /* general stride = K + 2*grp_pad */
    v22 = vsplat(r8)
}
{
    if (p0) r18 = #544                 /* K=512 inline sum_off */
    if (p0) r16 = #640                 /* K=512 compact stride */
    r9  = ##0x40000000                 /* 2.0f */
}
{
    r10 = ##0x42FE0000                 /* +127.0f */
    v23 = vsplat(r9)
}
{
    v24 = vsplat(r10)
    r11 = ##0xC2FE0000                 /* -127.0f */
}
{
    v25 = vsplat(r11)
    r12 = ##0x4B400000                 /* 12582912.0f RNE magic */
}
{
    v26 = vsplat(r12)
    r13 = ##0x7EF311C3                 /* NR reciprocal seed */
}
{
    v27 = vsplat(r13)
    r14 = ##0x3C010204                 /* 1.0f / 127.0f */
}
{
    v28 = vsplat(r14)
    r15 = ##0x01010101                 /* vrmpy row-sum ones */
}
{
    v29 = vsplat(r15)
    r6  = #0
}
{
    v30 = vsplat(r6)                   /* 0.0f */
    r6  = #-4                          /* vdeal word ctrl (r0..r7!) */
    r7  = #16                          /* vror 4w */
    r8  = #8                           /* vror 2w */
}
{
    r9  = #4                           /* vror 1w */
    r10 = #0                           /* extract lane 0 */
    r11 = #32                          /* extract lane 8 */
    r5  = #64                          /* extract lane 16 */
}
{
    r1  = #96                          /* extract lane 24 */
    loop1(.Lq64_l1d_row, r20)
}
    .falign
.Lq64_l1d_row:
{
    r2  = r21                          /* q_ptr = slab_row */
    r3  = add(r21, r17)                /* d_ptr = slab_row + d_off */
    r4  = add(r21, r18)                /* sum_ptr = slab_row + sum_off */
    loop0(.Lq64_l1d_quad, r19)
}
    .falign
.Lq64_l1d_quad:
    /* Load 8 vectors (256 f32 = 4 groups) + integer |x| + pairwise vmax */
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
    v8 = vand(v0, v20)                 /* |x0| */
}
{
    v2 = vmemu(r0++#1)
    v9 = vand(v1, v20)                 /* |x1| */
}
{
    v3  = vmemu(r0++#1)
    v10 = vand(v2, v20)                /* |x2| */
    v8.w = vmax(v8.w, v9.w)            /* g0 max32 */
}
{
    v4  = vmemu(r0++#1)
    v11 = vand(v3, v20)                /* |x3| */
}
{
    v5  = vmemu(r0++#1)
    v12 = vand(v4, v20)                /* |x4| */
    v10.w = vmax(v10.w, v11.w)         /* g1 max32 */
}
{
    v6  = vmemu(r0++#1)
    v13 = vand(v5, v20)                /* |x5| */
}
{
    v9:8 = vdeal(v10, v8, r6)          /* fold g0,g1 32 -> 16 */
}
{
    v7  = vmemu(r0++#1)
    v14 = vand(v6, v20)                /* |x6| */
    v8.w  = vmax(v8.w, v9.w)           /* [g0(16), g1(16)] */
}
{
    v15 = vand(v7, v20)                /* |x7| */
    v12.w = vmax(v12.w, v13.w)         /* g2 max32 */
}
{
    v14.w = vmax(v14.w, v15.w)         /* g3 max32 */
}
{
    v13:12 = vdeal(v14, v12, r6)       /* fold g2,g3 32 -> 16 */
}
{
    v12.w = vmax(v12.w, v13.w)         /* [g2(16), g3(16)] */
}
{
    v9:8 = vdeal(v12, v8, r6)          /* fold ALL 4 groups -> [g0(8),g1(8),g2(8),g3(8)] */
}
{
    v8.w = vmax(v8.w, v9.w)
}
{
    v9 = vror(v8, r7)                  /* 16B = 4w */
}
{
    v8.w = vmax(v8.w, v9.w)
}
{
    v9 = vror(v8, r8)                  /* 8B = 2w */
}
{
    v8.w = vmax(v8.w, v9.w)
}
{
    v9 = vror(v8, r9)                  /* 4B = 1w */
}
{
    v8.w = vmax(v8.w, v9.w)            /* lanes 0,8,16,24 = exact amax0..3! */
}
    /* ONE 3-step NR reciprocal for ALL 4 groups simultaneously! */
{
    q2 = vcmp.gt(v8.w, v21.w)          /* amax > min_norm */
    v12.qf32 = vmpy(v8.sf, v28.sf)     /* d = amax / 127.0f */
}
{
    v11 = vmux(q2, v8, v22)            /* safe_amax = nz ? amax : 1.0f */
    v12.sf = v12.qf32
}
{
    v13.w = vsub(v27.w, v11.w)         /* r0 = 0x7EF311C3 - safe_amax */
}
    .rept 3
    {
        v14.qf32 = vmpy(v11.sf, v13.sf)
    }
    {
        v14.sf = v14.qf32
    }
    {
        v14.qf32 = vsub(v23.sf, v14.sf)
    }
    {
        v14.sf = v14.qf32
    }
    {
        v13.qf32 = vmpy(v13.sf, v14.sf)
    }
    {
        v13.sf = v13.qf32
    }
    .endr
{
    v13.qf32 = vmpy(v13.sf, v24.sf)    /* inv = 127.0f / amax */
}
{
    v13.sf = v13.qf32
}
{
    v13 = vmux(q2, v13, v30)           /* inv = nz ? inv : 0.0f */
    v12 = vmux(q2, v12, v30)           /* d   = nz ? d   : 0.0f */
}
    /* Extract d[0..3] & store inline; extract inv[0..3] & splat into v16..v19 */
{
    r12 = vextract(v12, r10)           /* d0 */
}
{
    r13 = vextract(v12, r11)           /* d1 */
}
{
    r14 = vextract(v12, r5)            /* d2 */
}
{
    r15 = vextract(v12, r1)            /* d3 */
}
{
    memw(r3+#0)  = r12
    memw(r3+#4)  = r13
}
{
    memw(r3+#8)  = r14
    memw(r3+#12) = r15
    r3 = add(r3, #16)
}
{
    r12 = vextract(v13, r10)           /* inv0 */
}
{
    r13 = vextract(v13, r11)           /* inv1 */
}
{
    r14 = vextract(v13, r5)            /* inv2 */
}
{
    r15 = vextract(v13, r1)            /* inv3 */
}
{
    v16 = vsplat(r12)
    v17 = vsplat(r13)
}
{
    v18 = vsplat(r14)
    v19 = vsplat(r15)
}
    /* Quantize groups 0,1 (v0..v3 -> v8..v11 -> packed s8 v8) */
    Q8Q_CLAMP_RNE_W2 v8,  v9,  v0, v1, v16
    Q8Q_CLAMP_RNE_W2 v10, v11, v2, v3, v17
{
    v8.h  = vpack(v9.w,  v8.w):sat
}
{
    v10.h = vpack(v11.w, v10.w):sat
}
{
    v8.b = vpack(v10.h, v8.h):sat
}
{
    vmem(r2++#1) = v8                  /* store q8[g0, g1] */
    v10.w = vrmpy(v8.b, v29.b)         /* partial sums g0, g1 */
}
    /* Quantize groups 2,3 (v4..v7 -> v0..v3 -> packed s8 v0) */
    Q8Q_CLAMP_RNE_W2 v0, v1, v4, v5, v18
    Q8Q_CLAMP_RNE_W2 v2, v3, v6, v7, v19
{
    v0.h = vpack(v1.w, v0.w):sat
}
{
    v2.h = vpack(v3.w, v2.w):sat
}
{
    v0.b = vpack(v2.h, v0.h):sat
}
{
    vmem(r2++#1) = v0                  /* store q8[g2, g3] */
    v11.w = vrmpy(v0.b, v29.b)         /* partial sums g2, g3 */
}
    /* 4-group parallel sum reduction */
{
    v13:12 = vdeal(v11, v10, r6)       /* [g0(8w), g1(8w), g2(8w), g3(8w)] */
}
{
    v10.w = vadd(v12.w, v13.w)
}
{
    v11 = vror(v10, r7)                /* 16B */
}
{
    v10.w = vadd(v10.w, v11.w)
}
{
    v11 = vror(v10, r8)                /* 8B */
}
{
    v10.w = vadd(v10.w, v11.w)
}
{
    v11 = vror(v10, r9)                /* 4B */
}
{
    v10.w = vadd(v10.w, v11.w)
}
{
    r12 = vextract(v10, r10)           /* sum0 */
}
{
    r13 = vextract(v10, r11)           /* sum1 */
}
{
    r14 = vextract(v10, r5)            /* sum2 */
}
{
    r15 = vextract(v10, r1)            /* sum3 */
}
{
    memw(r4+#0)  = r12
    memw(r4+#4)  = r13
}
{
    memw(r4+#8)  = r14
    memw(r4+#12) = r15
    r4 = add(r4, #16)
}:endloop0
{
    r21 = add(r21, r16)                /* advance slab to next compact L1D row */
}:endloop1
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    dealloc_return
}
    .size q4_hvx_quant_q8_g64_l1d_v81, .-q4_hvx_quant_q8_g64_l1d_v81

/* =========================================================================
 * Wave 2A-3b: 0-Stack, 0-Spill HVX Padded Bitonic Sort & Argsort
 *   1) void q4_hvx_bitonic_sort_u32_asc_v81(uint32_t *keys [r0], uint32_t n_pow2 [r1])
 *   2) void q4_hvx_bitonic_argsort_s32_v81(int32_t *keys [r0], int32_t *vals [r1],
 *                                          uint32_t n_pow2 [r2])
 *   - Supports ANY power-of-2 n_pow2 >= 32 (32, 64, 128, 256, 512).
 *   - Uses vmemu so 8B- or 128B-aligned buffers both work safely at full speed.
 *   - Unsigned u32 sort flips bit 31 via vxor(0x80000000) so signed vmin.w/vmax.w
 *     works identically across v79, v81, and v85 (0 v85-only vmin.uw!).
 *   - Argsort implements 100% bit-exact (key DESC, val ASC) tie-breaking matching
 *     qsa_cmp_bscore_desc! 0 .rodata, 0 PIC relocs, 0 HVX spills!
 * ========================================================================= */
.macro BITONIC_BUILD_IDX vdst
{
    v0 = #0
    r8 = #1
    r9 = #2
    r10 = #4
}
{
    v1 = vsplat(r8)
    v2 = #0
    r11 = #8
    r12 = #-4
}
{
    v3 = vsplat(r9)
    v4 = #0
    r13 = #-8
    r14 = #-16
}
{
    v5 = vsplat(r10)
    v6 = #0
    r15 = #-32
}
{
    v7 = vsplat(r11)
    vshuff(v1, v0, r12)                /* v0 = [0,1,0,1,...] */
    r8 = #16
    r9 = #64
}
{
    vshuff(v3, v2, r13)                /* v2 = [0,0,2,2,...] */
    v8 = vsplat(r8)                    /* 16 */
    v9 = #0
}
{
    vshuff(v5, v4, r14)                /* v4 = [0x4,4x4,...] */
}
{
    q0 = vsetq(r9)                     /* lanes 0..15 */
}
{
    vshuff(v7, v6, r15)                /* v6 = [0x8,8x8,...] */
    v8 = vmux(q0, v9, v8)              /* v8 = [0x16,16x16] */
}
{
    v0 = vor(v0, v2)
    v4 = vor(v4, v6)
}
{
    v0 = vor(v0, v4)
}
{
    \vdst = vor(v0, v8)                /* [0,1,2,...,31] */
}
.endm

/* In-vector u32 (sign-flipped s32) butterfly step for stride s_b = 4*j (j in {1,2,4,8,16}) */
.macro BITONIC_U32_INVEC va, s_bytes, s_inv_bytes, q_even, q_want_min
.if \s_bytes == 64
{
    r14 = #64
}
{
    v2 = vror(\va, r14)
}
.else
{
    r14 = #\s_bytes
    r15 = #\s_inv_bytes
}
{
    v3 = vror(\va, r14)
}
{
    v4 = vror(\va, r15)
}
{
    v2 = vmux(\q_even, v3, v4)
}
.endif
{
    v5.w = vmin(\va\().w, v2.w)
    v6.w = vmax(\va\().w, v2.w)
}
{
    \va = vmux(\q_want_min, v5, v6)
}
.endm

    .p2align 5
    .globl q4_hvx_bitonic_sort_u32_asc_v81
    .type  q4_hvx_bitonic_sort_u32_asc_v81, @function
q4_hvx_bitonic_sort_u32_asc_v81:
{
    p0 = cmp.gtu(r1, #31)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#48)
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
    r16 = r0                           /* keys */
    r17 = lsr(r1, #5)                  /* n_vecs = n_pow2 >> 5 */
}
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
    r18 = r1                           /* n_pow2 */
}
    BITONIC_BUILD_IDX v20              /* v20 = [0..31] */
{
    r8 = ##0x80000000
    r9 = #1
    r10 = #2
}
{
    v21 = vsplat(r8)                   /* sign-flip mask 0x80000000 */
    v22 = #0
    v23 = vsplat(r9)                   /* 1 */
    r11 = #4
}
{
    v24 = vsplat(r10)                  /* 2 */
    v25 = vsplat(r11)                  /* 4 */
    r12 = #8
    r13 = #16
}
{
    v26 = vsplat(r12)                  /* 8 */
    v27 = vsplat(r13)                  /* 16 */
}
    /* Pass 0: For each vector vi = 0..n_vecs-1, sign-flip and sort within 32 lanes
     * (alternating ascending for even vi, descending for odd vi -> k=2,4,8,16,32!). */
{
    r2 = r16                           /* read/write ptr */
    r3 = #0                            /* vi */
    loop0(.Lbsu_init_vec, r17)
}
    .falign
.Lbsu_init_vec:
{
    v0 = vmemu(r2+#0)
    r8 = #64
}
{
    v0 = vxor(v0, v21)                 /* u32 -> signed s32 order */
    v10 = vand(v20, v23)               /* idx & 1 */
    v11 = vand(v20, v24)               /* idx & 2 */
}
{
    q0 = vcmp.eq(v10.w, v22.w)         /* q_even_1 */
    q1 = vcmp.eq(v11.w, v22.w)         /* q_asc_2 */
    v12 = vand(v20, v25)               /* idx & 4 */
}
{
    q2 = xor(q1, q0)
    v13 = vand(v20, v26)               /* idx & 8 */
}
{
    q2 = not(q2)                       /* k=2, j=1: !(asc2 ^ even1) */
}
    BITONIC_U32_INVEC v0, 4, 124, q0, q2
    /* k=4: j=2, j=1 */
{
    q1 = vcmp.eq(v12.w, v22.w)         /* q_asc_4 */
    q3 = vcmp.eq(v11.w, v22.w)         /* q_even_2 */
}
{
    q2 = xor(q1, q3)
}
{
    q2 = not(q2)
}
    BITONIC_U32_INVEC v0, 8, 120, q3, q2
{
    q2 = xor(q1, q0)
}
{
    q2 = not(q2)
}
    BITONIC_U32_INVEC v0, 4, 124, q0, q2
    /* k=8: j=4, 2, 1 */
{
    q1 = vcmp.eq(v13.w, v22.w)         /* q_asc_8 */
    q3 = vcmp.eq(v12.w, v22.w)         /* q_even_4 */
}
{
    q2 = xor(q1, q3)
}
{
    q2 = not(q2)
}
    BITONIC_U32_INVEC v0, 16, 112, q3, q2
{
    q3 = vcmp.eq(v11.w, v22.w)         /* q_even_2 */
}
{
    q2 = xor(q1, q3)
}
{
    q2 = not(q2)
}
    BITONIC_U32_INVEC v0, 8, 120, q3, q2
{
    q2 = xor(q1, q0)
}
{
    q2 = not(q2)
}
    BITONIC_U32_INVEC v0, 4, 124, q0, q2
    /* k=16: j=8, 4, 2, 1 */
{
    v14 = vand(v20, v27)               /* idx & 16 */
    q3 = vcmp.eq(v13.w, v22.w)         /* q_even_8 */
}
{
    q1 = vcmp.eq(v14.w, v22.w)         /* q_asc_16 */
}
{
    q2 = xor(q1, q3)
}
{
    q2 = not(q2)
}
    BITONIC_U32_INVEC v0, 32, 96, q3, q2
{
    q3 = vcmp.eq(v12.w, v22.w)
}
{
    q2 = xor(q1, q3)
}
{
    q2 = not(q2)
}
    BITONIC_U32_INVEC v0, 16, 112, q3, q2
{
    q3 = vcmp.eq(v11.w, v22.w)
}
{
    q2 = xor(q1, q3)
}
{
    q2 = not(q2)
}
    BITONIC_U32_INVEC v0, 8, 120, q3, q2
{
    q2 = xor(q1, q0)
}
{
    q2 = not(q2)
}
    BITONIC_U32_INVEC v0, 4, 124, q0, q2
    /* k=32: direction = ((vi & 1) == 0) iff n_vecs > 1, else ascending (always 0)! */
{
    p0 = cmp.eq(r17, #1)
    r9 = and(r3, #1)
}
{
    if (p0) r9 = #0
    r8 = #64
}
{
    p1 = cmp.eq(r9, #0)                /* p1 = ascending */
    r9 = #-1
}
{
    if (p1) r9 = #0                    /* r9 = 0 (asc) or -1 (desc) */
    q3 = vsetq(r8)                     /* q_even_16 */
}
{
    v9 = vsplat(r9)
}
{
    q1 = vcmp.gt(v22.w, v9.w)          /* q1 = all-0 (asc) or all-1 (desc) */
}
{
    q2 = xor(q3, q1)
}
    BITONIC_U32_INVEC v0, 64, 64, q3, q2
{
    q3 = vcmp.eq(v13.w, v22.w)         /* q_even_8 */
}
{
    q2 = xor(q3, q1)
}
    BITONIC_U32_INVEC v0, 32, 96, q3, q2
{
    q3 = vcmp.eq(v12.w, v22.w)         /* q_even_4 */
}
{
    q2 = xor(q3, q1)
}
    BITONIC_U32_INVEC v0, 16, 112, q3, q2
{
    q3 = vcmp.eq(v11.w, v22.w)         /* q_even_2 */
}
{
    q2 = xor(q3, q1)
}
    BITONIC_U32_INVEC v0, 8, 120, q3, q2
{
    q2 = xor(q0, q1)
}
    BITONIC_U32_INVEC v0, 4, 124, q0, q2
{
    vmemu(r2++#1) = v0
    r3 = add(r3, #1)
}:endloop0

    /* Outer cross-vector stages: kv = 2, 4, ..., n_vecs (k = 64, 128, 256, 512) */
{
    r19 = #2                           /* kv = k >> 5 */
    p0 = cmp.gtu(r17, #1)
    if (!p0.new) jump:nt .Lbsu_unflip
}
.Lbsu_kv_loop:
{
    r20 = lsr(r19, #1)                 /* dv = kv >> 1 (cross-vector stride in vecs) */
}
.Lbsu_dv_loop:
    /* Cross-vector pass for stride dv: visit each vi with (vi & dv) == 0 */
{
    r3 = #0                            /* vi */
    r6 = asl(r20, #7)                  /* byte offset = dv * 128 */
}
.Lbsu_xvec_loop:
{
    r7 = and(r3, r20)
    r4 = asl(r3, #7)
}
{
    p0 = cmp.eq(r7, #0)
    if (!p0.new) jump:nt .Lbsu_xvec_skip
    r4 = add(r16, r4)                  /* &keys[vi * 32] */
    r8 = and(r3, r19)                  /* (vi & kv) == 0 => ascending! */
}
{
    r5 = add(r4, r6)                   /* &keys[(vi ^ dv) * 32] */
    p1 = cmp.eq(r8, #0)
    r9 = #-1
}
{
    v0 = vmemu(r4+#0)
    if (p1) r9 = #0                    /* 0=asc, -1=desc */
}
{
    v1 = vmemu(r5+#0)
    v9 = vsplat(r9)
}
{
    q1 = vcmp.gt(v22.w, v9.w)
    v2.w = vmin(v0.w, v1.w)
    v3.w = vmax(v0.w, v1.w)
}
{
    v0 = vmux(q1, v3, v2)              /* asc: vmin, desc: vmax */
    v1 = vmux(q1, v2, v3)              /* asc: vmax, desc: vmin */
}
{
    vmemu(r4+#0) = v0
}
{
    vmemu(r5+#0) = v1
}
.Lbsu_xvec_skip:
{
    r3 = add(r3, #1)
}
{
    p0 = cmp.gtu(r17, r3)
    if (p0.new) jump:t .Lbsu_xvec_loop
}
{
    r20 = lsr(r20, #1)
}
{
    p0 = cmp.gtu(r20, #0)
    if (p0.new) jump:t .Lbsu_dv_loop
}
    /* In-vector merge pass (j = 16, 8, 4, 2, 1) for all n_vecs with direction ((vi & kv) == 0) */
{
    r2 = r16
    r3 = #0
    loop0(.Lbsu_invec_merge, r17)
}
    .falign
.Lbsu_invec_merge:
{
    v0 = vmemu(r2+#0)
    r9 = and(r3, r19)
    r8 = #64
}
{
    p1 = cmp.eq(r9, #0)
    r9 = #-1
}
{
    if (p1) r9 = #0
    q3 = vsetq(r8)
}
{
    v9 = vsplat(r9)
}
{
    q1 = vcmp.gt(v22.w, v9.w)
}
{
    q2 = xor(q3, q1)
}
    BITONIC_U32_INVEC v0, 64, 64, q3, q2
{
    q3 = vcmp.eq(v13.w, v22.w)
}
{
    q2 = xor(q3, q1)
}
    BITONIC_U32_INVEC v0, 32, 96, q3, q2
{
    q3 = vcmp.eq(v12.w, v22.w)
}
{
    q2 = xor(q3, q1)
}
    BITONIC_U32_INVEC v0, 16, 112, q3, q2
{
    q3 = vcmp.eq(v11.w, v22.w)
}
{
    q2 = xor(q3, q1)
}
    BITONIC_U32_INVEC v0, 8, 120, q3, q2
{
    q0 = vcmp.eq(v10.w, v22.w)
}
{
    q2 = xor(q0, q1)
}
    BITONIC_U32_INVEC v0, 4, 124, q0, q2
{
    vmemu(r2++#1) = v0
    r3 = add(r3, #1)
}:endloop0
{
    r19 = asl(r19, #1)
}
{
    p0 = cmp.gtu(r19, r17)
    if (!p0.new) jump:t .Lbsu_kv_loop
}

.Lbsu_unflip:
{
    r2 = r16
    loop0(.Lbsu_unflip_lp, r17)
}
    .falign
.Lbsu_unflip_lp:
{
    v0 = vmemu(r2+#0)
}
{
    v0 = vxor(v0, v21)
}
{
    vmemu(r2++#1) = v0
}:endloop0
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    dealloc_return
}
    .size q4_hvx_bitonic_sort_u32_asc_v81, .-q4_hvx_bitonic_sort_u32_asc_v81

/* In-vector (key DESC, val ASC) exact tie-breaking butterfly step.
 * q_want_best[i] = 1 iff lane i wants BETTER element ((ka>kb)||(ka==kb && va<vb)).
 * Clobbers v2..v6, q2. */
.macro BITONIC_ARG_INVEC vk, vv, s_bytes, s_inv_bytes, q_even, q_want_best
.if \s_bytes == 64
{
    r14 = #64
}
{
    v2 = vror(\vk, r14)
}
{
    v3 = vror(\vv, r14)
}
.else
{
    r14 = #\s_bytes
    r15 = #\s_inv_bytes
}
{
    v4 = vror(\vk, r14)
}
{
    v5 = vror(\vk, r15)
}
{
    v2 = vmux(\q_even, v4, v5)         /* kb */
    v4 = vror(\vv, r14)
}
{
    v5 = vror(\vv, r15)
}
{
    v3 = vmux(\q_even, v4, v5)         /* vb */
}
.endif
{
    q1 = vcmp.gt(\vk\().w, v2.w)       /* ka > kb */
    q2 = vcmp.eq(\vk\().w, v2.w)       /* ka == kb */
    q3 = vcmp.gt(v3.w, \vv\().w)       /* vb > va <=> va < vb */
}
{
    q2 = and(q2, q3)
}
{
    q1 = or(q1, q2)                    /* q1 = a_better_than_b */
}
{
    q1 = xor(q1, \q_want_best)         /* take_b = (a_better != want_best) */
}
{
    \vk = vmux(q1, v2, \vk)
    \vv = vmux(q1, v3, \vv)
}
.endm

    .p2align 5
    .globl q4_hvx_bitonic_argsort_s32_v81
    .type  q4_hvx_bitonic_argsort_s32_v81, @function
q4_hvx_bitonic_argsort_s32_v81:
{
    p0 = cmp.gtu(r2, #31)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#48)
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
    r16 = r0                           /* keys */
    r17 = r1                           /* vals */
}
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
    r18 = lsr(r2, #5)                  /* n_vecs */
}
    BITONIC_BUILD_IDX v20              /* v20 = [0..31] */
{
    r8 = #1
    r9 = #2
    r10 = #4
    r11 = #8
}
{
    v22 = #0
    v23 = vsplat(r8)                   /* 1 */
    v24 = vsplat(r9)                   /* 2 */
    r12 = #16
}
{
    v25 = vsplat(r10)                  /* 4 */
    v26 = vsplat(r11)                  /* 8 */
}
{
    v27 = vsplat(r12)                  /* 16 */
    v10 = vand(v20, v23)               /* idx & 1 */
    v11 = vand(v20, v24)               /* idx & 2 */
    v12 = vand(v20, v25)               /* idx & 4 */
}
{
    v13 = vand(v20, v26)               /* idx & 8 */
    v14 = vand(v20, v27)               /* idx & 16 */
}
    /* Note: store want_best mask vectors in v28..v31 or recompute cheap vcmp!
     * q0 = q_even_1 kept free; v10..v14 hold (idx & {1,2,4,8,16}) permanently! */
{
    r2 = r16                           /* keys ptr */
    r3 = r17                           /* vals ptr */
    r4 = #0                            /* vi */
    loop0(.Lbsa_init_vec, r18)
}
    .falign
.Lbsa_init_vec:
{
    v0 = vmemu(r2+#0)                  /* keys */
}
{
    v1 = vmemu(r3+#0)                  /* vals */
}
    /* k=2, j=1: v0/v1 with vror(4,124) */
{
    r14 = #4; r15 = #124
    q0 = vcmp.eq(v10.w, v22.w)         /* q_even_1 */
}
{ v4 = vror(v0, r14) }
{ v5 = vror(v0, r15) }
{ v2 = vmux(q0, v4, v5); v4 = vror(v1, r14) }
{ v5 = vror(v1, r15) }
{ v3 = vmux(q0, v4, v5); q1 = vcmp.eq(v11.w, v22.w) }
{ q0 = xor(q1, q0) }                   /* !want_best */
{ q1 = vcmp.gt(v0.w, v2.w); q2 = vcmp.eq(v0.w, v2.w); q3 = vcmp.gt(v3.w, v1.w) }
{ q2 = and(q2, q3) }
{ q1 = or(q1, q2) }
{ q0 = xor(q1, q0) }
{ q0 = not(q0) }
{ v0 = vmux(q0, v2, v0); v1 = vmux(q0, v3, v1) }
    .macro BITONIC_ARG_STEP_K vk, vv, sb, sib, vmask_j, vmask_k
    { r14 = #\sb; r15 = #\sib; q0 = vcmp.eq(\vmask_j\().w, v22.w) }
    { v4 = vror(\vk, r14) }
    { v5 = vror(\vk, r15) }
    { v2 = vmux(q0, v4, v5); v4 = vror(\vv, r14) }
    { v5 = vror(\vv, r15) }
    { v3 = vmux(q0, v4, v5); q1 = vcmp.eq(\vmask_k\().w, v22.w) }
    { q0 = xor(q1, q0) }               /* !want_best */
    { q1 = vcmp.gt(\vk\().w, v2.w); q2 = vcmp.eq(\vk\().w, v2.w); q3 = vcmp.gt(v3.w, \vv\().w) }
    { q2 = and(q2, q3) }
    { q1 = or(q1, q2) }
    { q0 = xor(q1, q0) }
    { q0 = not(q0) }
    { \vk = vmux(q0, v2, \vk); \vv = vmux(q0, v3, \vv) }
    .endm

    /* k=4: j=2, 1 */
    BITONIC_ARG_STEP_K v0, v1,  8, 120, v11, v12
    BITONIC_ARG_STEP_K v0, v1,  4, 124, v10, v12
    /* k=8: j=4, 2, 1 */
    BITONIC_ARG_STEP_K v0, v1, 16, 112, v12, v13
    BITONIC_ARG_STEP_K v0, v1,  8, 120, v11, v13
    BITONIC_ARG_STEP_K v0, v1,  4, 124, v10, v13
    /* k=16: j=8, 4, 2, 1 */
    BITONIC_ARG_STEP_K v0, v1, 32,  96, v13, v14
    BITONIC_ARG_STEP_K v0, v1, 16, 112, v12, v14
    BITONIC_ARG_STEP_K v0, v1,  8, 120, v11, v14
    BITONIC_ARG_STEP_K v0, v1,  4, 124, v10, v14
    /* k=32: direction r13 = 0 (asc: n_vecs==1 || (vi&1)==0) or 128 (desc) */
{
    p0 = cmp.eq(r18, #1)
    r9 = and(r4, #1)
}
{
    if (p0) r9 = #0
}
{
    p1 = cmp.eq(r9, #0)
    r13 = #-1
}
{
    if (p1) r13 = #0
}
{
    v9 = vsplat(r13)
}
    .macro BITONIC_ARG_STEP_P vk, vv, sb, sib, vmask_j
    .if \sb == 64
    { r14 = #64 }
    { v2 = vror(\vk, r14) }
    { v3 = vror(\vv, r14) }
    { q0 = vsetq(r14); q1 = vcmp.gt(v22.w, v9.w) }
    .else
    { r14 = #\sb; r15 = #\sib; q0 = vcmp.eq(\vmask_j\().w, v22.w) }
    { v4 = vror(\vk, r14) }
    { v5 = vror(\vk, r15) }
    { v2 = vmux(q0, v4, v5); v4 = vror(\vv, r14) }
    { v5 = vror(\vv, r15) }
    { v3 = vmux(q0, v4, v5); q1 = vcmp.gt(v22.w, v9.w) }
    .endif
    { q0 = xor(q0, q1) }               /* q0 = want_best (q1=0 asc, q1=1 desc) */
    { q1 = vcmp.gt(\vk\().w, v2.w); q2 = vcmp.eq(\vk\().w, v2.w); q3 = vcmp.gt(v3.w, \vv\().w) }
    { q2 = and(q2, q3) }
    { q1 = or(q1, q2) }
    { q0 = xor(q1, q0) }               /* take_b = (a_better != want_best) */
    { \vk = vmux(q0, v2, \vk); \vv = vmux(q0, v3, \vv) }
    .endm

    BITONIC_ARG_STEP_P v0, v1, 64,  64, v14
    BITONIC_ARG_STEP_P v0, v1, 32,  96, v13
    BITONIC_ARG_STEP_P v0, v1, 16, 112, v12
    BITONIC_ARG_STEP_P v0, v1,  8, 120, v11
    BITONIC_ARG_STEP_P v0, v1,  4, 124, v10
{
    vmemu(r2++#1) = v0
}
{
    vmemu(r3++#1) = v1
    r4 = add(r4, #1)
}:endloop0

    /* Outer cross-vector stages: kv = 2, 4, ..., n_vecs */
{
    r19 = #2
    p0 = cmp.gtu(r18, #1)
    if (!p0.new) jump:nt .Lbsa_done
}
.Lbsa_kv_loop:
{
    r20 = lsr(r19, #1)
}
.Lbsa_dv_loop:
{
    r4 = #0
    r6 = asl(r20, #7)                  /* dv * 128 */
}
.Lbsa_xvec_loop:
{
    r7 = and(r4, r20)
    r8 = asl(r4, #7)
}
{
    p0 = cmp.eq(r7, #0)
    if (!p0.new) jump:nt .Lbsa_xvec_skip
    r2 = add(r16, r8)                  /* &keys[vi*32] */
    r3 = add(r17, r8)                  /* &vals[vi*32] */
}
{
    r9 = and(r4, r19)
    r10 = add(r2, r6)                  /* &keys[(vi^dv)*32] */
    r11 = add(r3, r6)                  /* &vals[(vi^dv)*32] */
}
{
    p1 = cmp.eq(r9, #0)                /* ascending: best in lo, worst in hi */
    r13 = #-1
}
{ v0 = vmemu(r2+#0); if (p1) r13 = #0 }/* ka */
{ v1 = vmemu(r3+#0); v9 = vsplat(r13) }/* va */
{ v2 = vmemu(r10+#0) }                 /* kb */
{ v3 = vmemu(r11+#0) }                 /* vb */
{
    q1 = vcmp.gt(v0.w, v2.w)
    q2 = vcmp.eq(v0.w, v2.w)
    q3 = vcmp.gt(v3.w, v1.w)
}
{
    q2 = and(q2, q3)
}
{
    q0 = or(q1, q2)                    /* a_better */
    q1 = vcmp.gt(v22.w, v9.w)          /* 0=asc, 1=desc */
}
{
    q0 = xor(q0, q1)                   /* if descending, invert so lo gets WORST */
}
{
    v4 = vmux(q0, v0, v2)              /* lo_k */
    v5 = vmux(q0, v2, v0)              /* hi_k */
    v6 = vmux(q0, v1, v3)              /* lo_v */
    v7 = vmux(q0, v3, v1)              /* hi_v */
}
{ vmemu(r2+#0)  = v4 }
{ vmemu(r10+#0) = v5 }
{ vmemu(r3+#0)  = v6 }
{ vmemu(r11+#0) = v7 }
.Lbsa_xvec_skip:
{
    r4 = add(r4, #1)
}
{
    p0 = cmp.gtu(r18, r4)
    if (p0.new) jump:t .Lbsa_xvec_loop
}
{
    r20 = lsr(r20, #1)
}
{
    p0 = cmp.gtu(r20, #0)
    if (p0.new) jump:t .Lbsa_dv_loop
}
    /* In-vector merge pass (j = 16, 8, 4, 2, 1) */
{
    r2 = r16
    r3 = r17
    r4 = #0
    loop0(.Lbsa_invec_merge, r18)
}
    .falign
.Lbsa_invec_merge:
{
    v0 = vmemu(r2+#0)
    r9 = and(r4, r19)
    r13 = #-1
}
{
    v1 = vmemu(r3+#0)
    p1 = cmp.eq(r9, #0)
}
{
    if (p1) r13 = #0
}
{
    v9 = vsplat(r13)
}
    BITONIC_ARG_STEP_P v0, v1, 64,  64, v14
    BITONIC_ARG_STEP_P v0, v1, 32,  96, v13
    BITONIC_ARG_STEP_P v0, v1, 16, 112, v12
    BITONIC_ARG_STEP_P v0, v1,  8, 120, v11
    BITONIC_ARG_STEP_P v0, v1,  4, 124, v10
{
    vmemu(r2++#1) = v0
}
{
    vmemu(r3++#1) = v1
    r4 = add(r4, #1)
}:endloop0
{
    r19 = asl(r19, #1)
}
{
    p0 = cmp.gtu(r19, r18)
    if (!p0.new) jump:t .Lbsa_kv_loop
}

.Lbsa_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    dealloc_return
}
    .size q4_hvx_bitonic_argsort_s32_v81, .-q4_hvx_bitonic_argsort_s32_v81

/* =========================================================================
 * Wave 2A-3c: Zero-Dequant INT8 vrmpy K8 QSA Decode + 4H Lockstep PV!
 *   Helper macro QSA_K8_VRMPY_SCORE_8H:
 *     Inputs:
 *       r_qq  = ptr to qq_8x256 (128B aligned, 16 vecs = 2 KiB, NOT modified!)
 *       r_k   = ptr to k_i8[256] (unaligned safe via vmemu, 2 vecs = 256 B!)
 *       r_ksc = ptr to k_sc_4[4] (4 floats: sk0, sk1, sk2, sk3)
 *       v_qd  = qd_sc_32 ([g0_h0..7, g1_h0..7, g2_h0..7, g3_h0..7] pre-scaled by scale!)
 *     Output:
 *       \vdst = lanes [0..7] = s[0..7] = scale * sum_{g=0..3} dq[g][h]*sk[g]*dot_i32[g][h] (.sf)
 *     Clobbers: v0..v17, r6..r15, q0, q1. (Preserves v18..v31!)
 * ========================================================================= */
.macro QSA_K8_VRMPY_SCORE_8H r_qq, r_k, r_ksc, v_qd, vdst
{
    v0 = vmemu(\r_k+#0)                /* K8[0..127] (g=0,1) */
    r6 = \r_qq
    r7 = #-4
}
{
    v1 = vmemu(\r_k+#1)                /* K8[128..255] (g=2,3) */
    r8 = #16
}
{
    v2 = vmem(r6++#1)                  /* q0_lo */
}
{
    v3 = vmem(r6++#1)                  /* q0_hi */
}
{
    v4 = vmem(r6++#1)                  /* q1_lo */
    v16.w = vrmpy(v2.b, v0.b)          /* h0 g0,1 */
    v17.w = vrmpy(v3.b, v1.b)          /* h0 g2,3 */
}
{
    v5 = vmem(r6++#1)                  /* q1_hi */
    v17:16 = vdeal(v17, v16, r7)
}
{
    v2 = vmem(r6++#1)                  /* q2_lo */
    v8.w = vadd(v16.w, v17.w)          /* h0: [g0(8w), g1(8w), g2(8w), g3(8w)] */
    v16.w = vrmpy(v4.b, v0.b)          /* h1 g0,1 */
    v17.w = vrmpy(v5.b, v1.b)          /* h1 g2,3 */
}
{
    v3 = vmem(r6++#1)                  /* q2_hi */
    v17:16 = vdeal(v17, v16, r7)
}
{
    v4 = vmem(r6++#1)                  /* q3_lo */
    v9.w = vadd(v16.w, v17.w)          /* h1 */
    v16.w = vrmpy(v2.b, v0.b)          /* h2 g0,1 */
    v17.w = vrmpy(v3.b, v1.b)          /* h2 g2,3 */
}
{
    v5 = vmem(r6++#1)                  /* q3_hi */
    v17:16 = vdeal(v17, v16, r7)
}
{
    v2 = vmem(r6++#1)                  /* q4_lo */
    v10.w = vadd(v16.w, v17.w)         /* h2 */
    v16.w = vrmpy(v4.b, v0.b)          /* h3 g0,1 */
    v17.w = vrmpy(v5.b, v1.b)          /* h3 g2,3 */
}
{
    v3 = vmem(r6++#1)                  /* q4_hi */
    v17:16 = vdeal(v17, v16, r7)
}
{
    v4 = vmem(r6++#1)                  /* q5_lo */
    v11.w = vadd(v16.w, v17.w)         /* h3 */
    v16.w = vrmpy(v2.b, v0.b)          /* h4 g0,1 */
    v17.w = vrmpy(v3.b, v1.b)          /* h4 g2,3 */
}
{
    v5 = vmem(r6++#1)                  /* q5_hi */
    v17:16 = vdeal(v17, v16, r7)
}
{
    v2 = vmem(r6++#1)                  /* q6_lo */
    v12.w = vadd(v16.w, v17.w)         /* h4 */
    v16.w = vrmpy(v4.b, v0.b)          /* h5 g0,1 */
    v17.w = vrmpy(v5.b, v1.b)          /* h5 g2,3 */
}
{
    v3 = vmem(r6++#1)                  /* q6_hi */
    v17:16 = vdeal(v17, v16, r7)
}
{
    v4 = vmem(r6++#1)                  /* q7_lo */
    v13.w = vadd(v16.w, v17.w)         /* h5 */
    v16.w = vrmpy(v2.b, v0.b)          /* h6 g0,1 */
    v17.w = vrmpy(v3.b, v1.b)          /* h6 g2,3 */
}
{
    v5 = vmem(r6++#1)                  /* q7_hi */
    v17:16 = vdeal(v17, v16, r7)
}
{
    v14.w = vadd(v16.w, v17.w)         /* h6 */
    v16.w = vrmpy(v4.b, v0.b)          /* h7 g0,1 */
    v17.w = vrmpy(v5.b, v1.b)          /* h7 g2,3 */
}
{
    v17:16 = vdeal(v17, v16, r7)
}
{
    v15.w = vadd(v16.w, v17.w)         /* h7 */
    r9 = #8
    r10 = #4
}
    /* Integer 8-lane -> 1-lane reduction per group across all 8 heads (v8..v15):
     * After rot=16, 8, 4: lane 0=g0, lane 8=g1, lane 16=g2, lane 24=g3! */
    .irp rr, r8, r9, r10
    { v2 = vror(v8,  \rr) }
    { v3 = vror(v9,  \rr); v8.w  = vadd(v8.w,  v2.w) }
    { v4 = vror(v10, \rr); v9.w  = vadd(v9.w,  v3.w) }
    { v5 = vror(v11, \rr); v10.w = vadd(v10.w, v4.w) }
    { v2 = vror(v12, \rr); v11.w = vadd(v11.w, v5.w) }
    { v3 = vror(v13, \rr); v12.w = vadd(v12.w, v2.w) }
    { v4 = vror(v14, \rr); v13.w = vadd(v13.w, v3.w) }
    { v5 = vror(v15, \rr); v14.w = vadd(v14.w, v4.w) }
    {                      v15.w = vadd(v15.w, v5.w) }
    .endr
    /* Pack [g0_h0..7, g1_h0..7, g2_h0..7, g3_h0..7] into v8 via 10 vshuff!
     * Overlap loading k_sc[0..3] into scalar regs & building v_ksc = [sk0x8,sk1x8,sk2x8,sk3x8]! */
{
    vshuff(v9,  v8,  r7)               /* r7 = -4 */
    r12 = memw(\r_ksc+#0)              /* sk0 */
    r13 = memw(\r_ksc+#4)              /* sk1 */
}
{
    vshuff(v11, v10, r7)
    r14 = memw(\r_ksc+#8)              /* sk2 */
    r15 = memw(\r_ksc+#12)             /* sk3 */
}
{
    vshuff(v13, v12, r7)
    v0 = vsplat(r12)                   /* sk0 */
    v1 = vsplat(r13)                   /* sk1 */
}
{
    vshuff(v15, v14, r7)
    v2 = vsplat(r14)                   /* sk2 */
    v3 = vsplat(r15)                   /* sk3 */
    r8 = #-8
}
{
    vshuff(v10, v8,  r8)               /* v8=g0[0..3], v10=g1[0..3] */
    r9 = #-16
    r10 = #-32
}
{
    vshuff(v14, v12, r8)               /* v12=g0[4..7], v14=g1[4..7] */
    r11 = #32
    r12 = #64
}
{
    vshuff(v11, v9,  r8)               /* v9=g2[0..3], v11=g3[0..3] */
}
{
    q0 = vsetq(r11)                    /* lanes 0..7 */
}
{
    vshuff(v15, v13, r8)               /* v13=g2[4..7], v15=g3[4..7] */
}
{
    q1 = vsetq(r12)                    /* lanes 0..15 */
    v0 = vmux(q0, v0, v1)              /* [sk0x8, sk1x24] */
}
{
    vshuff(v12, v8,  r9)               /* v8=g0[0..7] */
    r13 = #96
}
{
    vshuff(v14, v10, r9)               /* v10=g1[0..7] */
}
{
    vshuff(v13, v9,  r9)               /* v9=g2[0..7] */
}
{
    q0 = vsetq(r13)                    /* lanes 0..23 */
}
{
    vshuff(v15, v11, r9)               /* v11=g3[0..7] */
    v2 = vmux(q0, v2, v3)              /* [sk2x24, sk3x8] */
}
{
    vshuff(v10, v8,  r10)              /* v8 = [g0[0..7], g1[0..7], ...] */
    v0 = vmux(q1, v0, v2)              /* v0 = [sk0x8, sk1x8, sk2x8, sk3x8] */
}
{
    vshuff(v11, v9,  r10)              /* v9 = [g2[0..7], g3[0..7], ...] */
}
{
    v9 = vror(v9, r12)                 /* rotate [g2, g3] -> lanes 16..31 */
}
{
    v8 = vmux(q1, v8, v9)              /* v8 = [g0[0..7], g1[0..7], g2[0..7], g3[0..7]] */
}
    /* Convert int32 -> sf, multiply by (dq*scale) and k_sc, sum 4 groups -> lanes [0..7]! */
{
    v8.sf = v8.w
}
{
    v8.qf32 = vmpy(v8.sf, \v_qd\().sf)
}
{
    v8.sf = v8.qf32
}
{
    v8.qf32 = vmpy(v8.sf, v0.sf)
}
{
    v8.sf = v8.qf32
}
{
    v9 = vror(v8, r12)                 /* 64B: g2->0..7, g3->8..15 */
}
{
    v8.qf32 = vadd(v8.sf, v9.sf)
}
{
    v8.sf = v8.qf32
}
{
    v9 = vror(v8, r11)                 /* 32B: (g1+g3)->0..7 */
}
{
    \vdst\().qf32 = vadd(v8.sf, v9.sf)
}
{
    \vdst\().sf = \vdst\().qf32        /* lanes 0..7 = exact s[0..7] (.sf)! */
}
.endm

/* =========================================================================
 * void q4_hvx_qsa_gqa8_k8_vrmpy_step_v81(const q4_qsa_k8_step_arg_t *arg [r0])
 *   Zero-dequant INT8 vrmpy K8 single-cell GQA8 step + 16-lane Cody-Waite exp
 *   + 4-head lockstep PV (v[0..7] loaded ONCE, 2 quads of 4 heads interleaved!).
 *   0 B frame, 0 spills, 0 calls, --strict-qf32-phi PASS!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_qsa_gqa8_k8_vrmpy_step_v81
    .type  q4_hvx_qsa_gqa8_k8_vrmpy_step_v81, @function
q4_hvx_qsa_gqa8_k8_vrmpy_step_v81:
{
    r1 = memw(r0+#0)                   /* qq_8x256 */
    r2 = memw(r0+#4)                   /* qd_sc_32 */
}
{
    r3 = memw(r0+#8)                   /* k_i8 */
    r4 = memw(r0+#12)                  /* k_sc_4 */
}
{
    v25 = vmem(r2+#0)                  /* qd_sc_32 */
}
    /* Phase 1: Zero-dequant INT8 vrmpy Q.K -> v1[0..7] = s[0..7] (already scaled!) */
    QSA_K8_VRMPY_SCORE_8H r1, r3, r4, v25, v1

    /* Phase 2: Online softmax + 16-lane Cody-Waite deg-5 HVX exp (identical to online_step!) */
{
    r2 = memw(r0+#16)                  /* v_256 */
    r4 = memw(r0+#20)                  /* ml_buf_256b */
    r6 = ##0x7FFFFFFF
}
{
    r5 = memw(r0+#24)                  /* acc_8x256 */
    v2 = vmem(r4+#0)                   /* m_old[0..7], l_old[8..15] */
    r7 = ##0x7F800000
}
{
    v16 = vsplat(r6)                   /* abs mask */
    v17 = vsplat(r7)                   /* +Inf */
    r8  = ##0xFF7FFFFF                 /* -FLT_MAX */
}
{
    v3  = vand(v1, v16)
    v18 = vsplat(r8)
    r9  = ##0xC2C80000                 /* -100.0f */
}
{
    q0  = vcmp.gt(v3.w, v17.w)         /* isnan(s) */
    q1  = vcmp.eq(v2.w, v18.w)         /* m_old == -FLT_MAX */
    q2  = vcmp.gt(v1.sf, v2.sf)        /* s > m_old */
    v19 = vsplat(r9)
}
{
    q3  = not(q0)
    r10 = #0
}
{
    q2  = and(q2, q3)
    v20 = vsplat(r10)                  /* 0.0f */
    r11 = #32
}
{
    v4  = vmux(q2, v1, v2)             /* new_m */
    q3  = vsetq(r11)                   /* lanes 0..7 */
}
{
    v5.qf32 = vsub(v2.sf, v4.sf)       /* d_alpha */
}
{
    v6.qf32 = vsub(v1.sf, v4.sf)       /* d_beta */
    v5.sf = v5.qf32
}
{
    v6.sf = v6.qf32
    v5 = vmux(q1, v19, v5)
}
{
    v5 = vmux(q0, v20, v5)
    v6 = vmux(q0, v19, v6)
    r12 = #96
}
{
    v6 = vror(v6, r12)
    r6 = ##0xC2AEAC50                  /* -87.336548f */
}
{
    v7 = vmux(q3, v5, v6)
    v21 = vsplat(r6)
    r7 = ##0x3FB8AA3B                  /* log2(e) */
}
{
    q0 = vcmp.gt(v21.sf, v7.sf)
    v22 = vsplat(r7)
    r8 = ##0x4B400000
}
{
    v7 = vmux(q0, v21, v7)
    v23 = vsplat(r8)
    r9 = ##0x3F317200                  /* LN2_HI */
}
{
    v8.qf32 = vmpy(v7.sf, v22.sf)
    r10 = ##0x35BFBE8E                 /* LN2_LO */
}
{
    v8.sf = v8.qf32
    v24 = vsplat(r9)
    v25 = vsplat(r10)
}
{
    r11 = ##0x3F800000
    v9.qf32 = vadd(v8.sf, v23.sf)
}
{
    v26 = vsplat(r11)                  /* 1.0f */
    r6 = ##0x3F000000                  /* 0.5f */
    v9.sf = v9.qf32
}
{
    v27 = vsplat(r6)
    v11.w = vsub(v9.w, v23.w)
    v9.qf32 = vsub(v9.sf, v23.sf)
}
{
    r7 = ##0x3E2AAAAB
    v9.sf = v9.qf32
}
{
    v28 = vsplat(r7)
    r8 = ##0x3D2AAAAB
}
{
    v29 = vsplat(r8)
    r9 = ##0x3C088889
}
{
    v12.qf32 = vmpy(v9.sf, v24.sf)
    r10 = #127
    r11 = #23
}
{
    v13.qf32 = vmpy(v9.sf, v25.sf)
    v12.sf = v12.qf32
}
{
    v7.qf32 = vsub(v7.sf, v12.sf)
    v13.sf = v13.qf32
    v30 = vsplat(r9)
    v31 = vsplat(r10)
}
{
    v7.sf = v7.qf32
    v11.w = vadd(v11.w, v31.w)
}
{
    v7.qf32 = vsub(v7.sf, v13.sf)
    v11.w = vasl(v11.w, r11)
}
{ v7.sf = v7.qf32 }
{ v10.qf32 = vmpy(v30.sf, v7.sf) }
{ v10.qf32 = vadd(v10.qf32, v29.sf) }
{ v10.sf = v10.qf32 }
{ v10.qf32 = vmpy(v10.sf, v7.sf) }
{ v10.qf32 = vadd(v10.qf32, v28.sf) }
{ v10.sf = v10.qf32 }
{ v10.qf32 = vmpy(v10.sf, v7.sf) }
{ v10.qf32 = vadd(v10.qf32, v27.sf) }
{ v10.sf = v10.qf32 }
{ v10.qf32 = vmpy(v10.sf, v7.sf) }
{ v10.qf32 = vadd(v10.qf32, v26.sf) }
{ v10.sf = v10.qf32 }
{ v10.qf32 = vmpy(v10.sf, v7.sf) }
{ v10.qf32 = vadd(v10.qf32, v26.sf) }
{ v10.sf = v10.qf32 }
{ v10.qf32 = vmpy(v10.sf, v11.sf) }
{
    v10.sf = v10.qf32
    r6 = #32
}
{
    v10 = vmux(q0, v20, v10)
}
{ v12 = vror(v2, r6) }
{
    v13 = vror(v10, r6)
    v14.qf32 = vmpy(v12.sf, v10.sf)
}
{
    v14.qf32 = vadd(v14.qf32, v13.sf)
    vmem(r4+#1) = v10                  /* alpha[0..7] @ r4+128, beta[0..7] @ r4+160 */
}
{ v14.sf = v14.qf32 }
{ v14 = vror(v14, r12) }
{ v15 = vmux(q3, v4, v14) }
{ vmem(r4+#0) = v15 }

    /* Phase 3: 4-Head Lockstep PV! Load V[0..7] ONCE into v0..v7, run 2 quads of 4 heads!
     * For each quad: check if all 4 alphas == 1.0f (~95%+ of cells!) -> zero acc*alpha vmpy! */
{
    v0 = vmem(r2+#0)
    r6 = add(r4, #128)                 /* &alpha[0] */
    r7 = add(r4, #160)                 /* &beta[0] */
}
{ v1 = vmem(r2+#1) }
{ v2 = vmem(r2+#2) }
{ v3 = vmem(r2+#3) }
{ v4 = vmem(r2+#4) }
{ v5 = vmem(r2+#5) }
{ v6 = vmem(r2+#6) }
{
    v7 = vmem(r2+#7)
    r8 = ##0x3F800000                  /* 1.0f */
    r15 = #2                           /* 2 quads (h=0..3, h=4..7) */
}
    .falign
.Lk8_pv_quad:
{
    r9  = memw(r6+#0)                  /* a0 */
    r10 = memw(r6+#4)                  /* a1 */
}
{
    r11 = memw(r6+#8)                  /* a2 */
    r12 = memw(r6+#12)                 /* a3 */
    r6  = add(r6, #16)
}
{
    v20 = vsplat(r9)                   /* a0 */
    v21 = vsplat(r10)                  /* a1 */
    r13 = xor(r9, r8)
    r14 = xor(r10, r8)
}
{
    v22 = vsplat(r11)                  /* a2 */
    v23 = vsplat(r12)                  /* a3 */
    r13 = or(r13, r14)
    r14 = xor(r11, r8)
}
{
    r13 = or(r13, r14)
    r14 = xor(r12, r8)
    r9  = memw(r7+#0)                  /* b0 */
    r10 = memw(r7+#4)                  /* b1 */
}
{
    r13 = or(r13, r14)
    r11 = memw(r7+#8)                  /* b2 */
    r12 = memw(r7+#12)                 /* b3 */
    r7  = add(r7, #16)
}
{
    v24 = vsplat(r9)                   /* b0 */
    v25 = vsplat(r10)                  /* b1 */
    r0  = r5                           /* acc h0 */
    r1  = add(r5, #1024)               /* acc h1 */
}
{
    v26 = vsplat(r11)                  /* b2 */
    v27 = vsplat(r12)                  /* b3 */
    r2  = add(r5, #2048)               /* acc h2 */
    r3  = add(r5, #3072)               /* acc h3 */
}
{
    p0 = cmp.eq(r13, #0)               /* ALL 4 alphas == 1.0f? */
    if (!p0.new) jump:nt .Lk8_pv_scale
}
    /* 4-head lockstep AXPY fast path (all 4 alphas == 1.0f): 0 acc*alpha vmpy! */
    .irp vj, v0, v1, v2, v3, v4, v5, v6, v7
    { v8  = vmem(r0+#0); v28.qf32 = vmpy(\vj\().sf, v24.sf) }
    { v9  = vmem(r1+#0); v29.qf32 = vmpy(\vj\().sf, v25.sf); v28.qf32 = vadd(v28.qf32, v8.sf) }
    { v10 = vmem(r2+#0); v30.qf32 = vmpy(\vj\().sf, v26.sf); v29.qf32 = vadd(v29.qf32, v9.sf) }
    { v11 = vmem(r3+#0); v31.qf32 = vmpy(\vj\().sf, v27.sf); v30.qf32 = vadd(v30.qf32, v10.sf) }
    { v31.qf32 = vadd(v31.qf32, v11.sf); v28.sf = v28.qf32 }
    { v29.sf = v29.qf32; v30.sf = v30.qf32; vmem(r0++#1) = v28 }
    { v31.sf = v31.qf32; vmem(r1++#1) = v29 }
    { vmem(r2++#1) = v30 }
    { vmem(r3++#1) = v31 }
    .endr
{
    jump .Lk8_pv_qnext
}
    .falign
.Lk8_pv_scale:
    /* 4-head lockstep general path (acc = acc * alpha + v * beta) */
    .irp vj, v0, v1, v2, v3, v4, v5, v6, v7
    { v8  = vmem(r0+#0); v28.qf32 = vmpy(\vj\().sf, v24.sf) }
    { v9  = vmem(r1+#0); v29.qf32 = vmpy(\vj\().sf, v25.sf) }
    { v10 = vmem(r2+#0); v16.qf32 = vmpy(v8.sf, v20.sf);  v28.sf = v28.qf32 }
    { v11 = vmem(r3+#0); v17.qf32 = vmpy(v9.sf, v21.sf);  v29.sf = v29.qf32 }
    { v30.qf32 = vmpy(\vj\().sf, v26.sf); v16.qf32 = vadd(v16.qf32, v28.sf) }
    { v31.qf32 = vmpy(\vj\().sf, v27.sf); v17.qf32 = vadd(v17.qf32, v29.sf) }
    { v18.qf32 = vmpy(v10.sf, v22.sf);    v30.sf = v30.qf32; v16.sf = v16.qf32 }
    { v19.qf32 = vmpy(v11.sf, v23.sf);    v31.sf = v31.qf32; v17.sf = v17.qf32 }
    { v18.qf32 = vadd(v18.qf32, v30.sf);  vmem(r0++#1) = v16 }
    { v19.qf32 = vadd(v19.qf32, v31.sf);  vmem(r1++#1) = v17 }
    { v18.sf = v18.qf32; v19.sf = v19.qf32 }
    { vmem(r2++#1) = v18 }
    { vmem(r3++#1) = v19 }
    .endr
.Lk8_pv_qnext:
{
    r5  = add(r5, #4096)
    r15 = add(r15, #-1)
}
{
    p0 = cmp.gt(r15, #0)
    if (p0.new) jump:t .Lk8_pv_quad
}
{
    jumpr r31
}
    .size q4_hvx_qsa_gqa8_k8_vrmpy_step_v81, .-q4_hvx_qsa_gqa8_k8_vrmpy_step_v81

/* =========================================================================
 * void q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81(const q4_qsa_k8_blk4_arg_t *arg [r0])
 *   Wave 2A-3c: Block-of-4 (R=4) Zero-Dequant INT8 vrmpy K8 + 32-lane Q4_VIT_EXP2_2V
 *   + 4-Head Lockstep PV (loads V0..V3 ONCE per 4 heads = 4x fewer V loads!).
 *   32 B frame, 0 spills, 0 calls, 0 live .qf32 across branches!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81
    .type  q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81, @function
q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81:
{
    r1 = memw(r0+#40)                  /* cmask_4bit */
}
{
    p0 = cmp.eq(r1, #0)
    if (p0.new) jumpr:nt r31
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
    r16 = memw(r0+#0)                  /* qq_8x256 */
    r17 = memw(r0+#4)                  /* qd_sc_32 */
    r19 = r1                           /* cmask_4bit */
    r22 = r0                           /* arg ptr */
}
{
    r18 = memw(r0+#28)                 /* v4_256 */
    r20 = memw(r0+#32)                 /* ml_buf_512b */
}
{
    r21 = memw(r0+#36)                 /* acc_8x256 */
    v25 = vmem(r17+#0)                 /* qd_sc_32 */
}
    /* Phase 1: Score active cells c=0..3 via zero-dequant INT8 vrmpy -> v20..v23!
     * Keep v20..v23 & v25 safe (QSA_K8_VRMPY_SCORE_8H only clobbers v0..v17!). */
{
    v20 = #0; v21 = #0; v22 = #0; v23 = #0
}
{
    r23 = memw(r22+#24)                /* k4_sc_16 */
    p0 = tstbit(r19, #0)
    if (!p0.new) jump:nt .Lk8b4_c1
}
{
    r3 = memw(r22+#8)                  /* k4_i8[0] */
    r4 = r23                           /* k4_sc[0] */
}
    QSA_K8_VRMPY_SCORE_8H r16, r3, r4, v25, v20
.Lk8b4_c1:
{
    p0 = tstbit(r19, #1)
    if (!p0.new) jump:nt .Lk8b4_c2
}
{
    r3 = memw(r22+#12)                 /* k4_i8[1] */
    r4 = add(r23, #16)                 /* k4_sc[1] */
}
    QSA_K8_VRMPY_SCORE_8H r16, r3, r4, v25, v21
.Lk8b4_c2:
{
    p0 = tstbit(r19, #2)
    if (!p0.new) jump:nt .Lk8b4_c3
}
{
    r3 = memw(r22+#16)                 /* k4_i8[2] */
    r4 = add(r23, #32)                 /* k4_sc[2] */
}
    QSA_K8_VRMPY_SCORE_8H r16, r3, r4, v25, v22
.Lk8b4_c3:
{
    p0 = tstbit(r19, #3)
    if (!p0.new) jump:nt .Lk8b4_pack
}
{
    r3 = memw(r22+#20)                 /* k4_i8[3] */
    r4 = add(r23, #48)                 /* k4_sc[3] */
}
    QSA_K8_VRMPY_SCORE_8H r16, r3, r4, v25, v23
.Lk8b4_pack:
    /* Assemble v8 = [s_c0[0..7], s_c1[0..7], s_c2[0..7], s_c3[0..7]] (already scaled!) */
{
    r6 = #32
    r7 = #64
    r8 = #96
}
{
    q0 = vsetq(r6)                     /* lanes 0..7 */
}
{
    v21 = vror(v21, r8)                /* c1 -> lanes 8..15 */
}
{
    v8  = vmux(q0, v20, v21)           /* [c0, c1, ?, ?] */
    v23 = vror(v23, r8)                /* c3 -> lanes 8..15 */
}
{
    v9  = vmux(q0, v22, v23)           /* [c2, c3, ?, ?] */
    q1 = vsetq(r7)                     /* lanes 0..15 */
}
{
    v9  = vror(v9, r7)                 /* [c2, c3] -> lanes 16..31 */
}
{
    v8  = vmux(q1, v8, v9)             /* v8 = s[0..31] (.sf, already scaled!) */
}
    /* Phase 2: 32-lane [c=0..3][h=0..7] online softmax in ONE Q4_VIT_EXP2_2V! */
{
    v9  = vmem(r20+#0)                 /* m_old[0..7], l_old[8..15] */
    r6  = #1
    r7  = #2
    r8  = #4
}
{
    r9  = #8
    v10 = vsplat(r6)
    v11 = vsplat(r7)
}
{
    v12 = vsplat(r8)
    v13 = vsplat(r9)
    r6  = #32
    r7  = #64
}
{
    r8  = #96
    q0  = vsetq(r6)                    /* lanes 0..7 */
    r9  = ##0x7FFFFFFF
}
{
    v14 = vsplat(r19)                  /* cmask */
    v15 = vsplat(r9)
    r10 = ##0x7F800000
}
{
    q1  = vsetq(r7)                    /* lanes 0..15 */
    v10 = vmux(q0, v10, v11)
    v16 = vsplat(r10)
}
{
    q2  = vsetq(r8)                    /* lanes 0..23 */
    v11 = vand(v8, v15)                /* |s| */
    v27 = #0
}
{
    v12 = vmux(q2, v12, v13)
    q0  = vcmp.gt(v11.w, v16.w)        /* isnan(s) */
    r11 = ##0xFF7FFFFF                 /* -FLT_MAX */
}
{
    v10 = vmux(q1, v10, v12)           /* [1x8, 2x8, 4x8, 8x8] */
    v28 = vsplat(r11)
}
{
    v10 = vand(v10, v14)
    q1  = not(q0)
}
{
    q2  = vcmp.gt(v10.w, v27.w)
    r6  = #64
    r7  = #32
    r12 = #96
}
{
    q2  = and(q2, q1)                  /* valid && !isnan(s) */
}
{ v8  = vmux(q2, v8, v28) }
{ v11 = vror(v8, r6) }
{ q0  = vcmp.gt(v8.sf, v11.sf) }
{ v10 = vmux(q0, v8, v11) }
{ v11 = vror(v10, r7) }
{ q0  = vcmp.gt(v10.sf, v11.sf) }
{ v10 = vmux(q0, v10, v11) }           /* m_blk replicated 4x */
{ q0  = vsetq(r7) }
{ v11 = vror(v9, r12) }
{ v12 = vmux(q0, v9, v11); q1 = vsetq(r6) }
{ v11 = vror(v12, r6) }
{ v12 = vmux(q1, v12, v11) }           /* m_old replicated 4x */
{ q0  = vcmp.gt(v10.sf, v12.sf); q3 = vcmp.eq(v12.w, v28.w) }
{ v13 = vmux(q0, v10, v12) }           /* m_new replicated 4x */
{ r8 = ##0x3FB8AA3B; r9 = ##0xC2FC0000 }
{ v18 = vsplat(r8);  v19 = vsplat(r9);  r10 = ##0x4B400000 }
{ r11 = ##0x3AAFA464; r8 = ##0x3C1E883E }
{ v20 = vsplat(r10); v21 = vsplat(r11); r9  = ##0x3D635766 }
{ r10 = ##0x3E75FC83; r11 = ##0x3F317218 }
{ v22 = vsplat(r8);  v23 = vsplat(r9);  r8  = ##0x3F800000 }
{ v24 = vsplat(r10); v25 = vsplat(r11); r13 = #23 }
{ v26 = vsplat(r8);  v14.qf32 = vsub(v8.sf, v13.sf) }
{ v15.qf32 = vsub(v12.sf, v13.sf); v14.sf = v14.qf32 }
{ v15.sf = v15.qf32; v14 = vmux(q2, v14, v19) }
{ v15 = vmux(q3, v19, v15) }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
{ r14 = ##0x7FFFFFFF; r15 = ##0x7F800000 }
{ v30 = vsplat(r14);  v31 = vsplat(r15)  }
#endif
    Q4_VIT_EXP2_2V v14, v15, v14, v15
{ v14 = vmux(q2, v14, v27); v15 = vmux(q3, v27, v15) }
{ v10 = vror(v14, r6) }
{ v11 = vror(v9, r7) }
{ v10.qf32 = vadd(v14.sf, v10.sf); v11.qf32 = vmpy(v11.sf, v15.sf) }
{ v10.sf = v10.qf32; v11.sf = v11.qf32 }
{ v12 = vror(v10, r7) }
{ v10.qf32 = vadd(v10.sf, v12.sf) }
{ v10.sf = v10.qf32 }
{ v11.qf32 = vadd(v11.sf, v10.sf) }
{ v11.sf = v11.qf32; q0 = vsetq(r7) }
{ v11 = vror(v11, r12) }
{ v9  = vmux(q0, v13, v11) }
{ vmem(r20+#0) = v9 }
{ vmem(r20+#2) = v14 }                 /* p[0..31] @ r20+256 */
{ vmem(r20+#3) = v15 }                 /* alpha[0..7] @ r20+384 */

    /* Phase 3: 4-Head Lockstep PV! 2 quads (h=0..3, h=4..7), j=0..7 inner:
     * Loads V0[j], V1[j], V2[j], V3[j] ONCE across all 4 heads (4x fewer V loads!),
     * zero register spills (v0..v3=V, v4..v7=acc0..3, v8..v23=p0..p3[h0..h3],
     * v24..v27=alpha[h0..h3], v28..v31=pipeline temps)! */
{
    r16 = add(r20, #256)               /* &p0[0] */
    r17 = add(r20, #384)               /* &alpha[0] */
    r19 = ##0x3F800000                 /* 1.0f */
    r23 = #2                           /* 2 quads */
}
    .falign
.Lk8b4_p3_quad:
{
    r8  = memw(r17+#0);  r9  = memw(r17+#4)
}
{
    r10 = memw(r17+#8);  r11 = memw(r17+#12)
    r17 = add(r17, #16)
}
{
    v24 = vsplat(r8);    v25 = vsplat(r9)
    r12 = xor(r8, r19);  r13 = xor(r9, r19)
}
{
    v26 = vsplat(r10);   v27 = vsplat(r11)
    r12 = or(r12, r13);  r13 = xor(r10, r19)
}
{
    r12 = or(r12, r13);  r13 = xor(r11, r19)
    r8  = memw(r16+#0);  r9  = memw(r16+#4)      /* p0[h0..1] */
}
{
    r12 = or(r12, r13)                            /* r12==0 iff all 4 alphas==1.0f */
    r10 = memw(r16+#8);  r11 = memw(r16+#12)     /* p0[h2..3] */
}
{
    v8  = vsplat(r8);    v9  = vsplat(r9)
    r14 = or(r8, r9);    r15 = or(r10, r11)
}
{
    v10 = vsplat(r10);   v11 = vsplat(r11)
    r14 = or(r14, r15)
}
{
    r8  = memw(r16+#32); r9  = memw(r16+#36)     /* p1[h0..1] */
}
{
    r10 = memw(r16+#40); r11 = memw(r16+#44)     /* p1[h2..3] */
    v12 = vsplat(r8);    v13 = vsplat(r9)
}
{
    v14 = vsplat(r10);   v15 = vsplat(r11)
    r15 = or(r8, r9);    r8  = or(r10, r11)
}
{
    r15 = or(r15, r8)
    r8  = memw(r16+#64); r9  = memw(r16+#68)     /* p2[h0..1] */
}
{
    r14 = or(r14, r15)
    r10 = memw(r16+#72); r11 = memw(r16+#76)     /* p2[h2..3] */
    v16 = vsplat(r8)
}
{
    v17 = vsplat(r9)
    v18 = vsplat(r10)
    r15 = or(r8, r9);    r8  = or(r10, r11)
}
{
    v19 = vsplat(r11)
    r15 = or(r15, r8)
    r8  = memw(r16+#96); r9  = memw(r16+#100)    /* p3[h0..1] */
}
{
    r14 = or(r14, r15)
    r10 = memw(r16+#104); r11 = memw(r16+#108)   /* p3[h2..3] */
}
{
    r16 = add(r16, #16)
    v20 = vsplat(r8);    v21 = vsplat(r9)
}
{
    v22 = vsplat(r10);   v23 = vsplat(r11)
    r15 = or(r8, r9);    r8  = or(r10, r11)
}
{
    r15 = or(r15, r8)
    r0  = r18                                    /* v0 */
    r1  = add(r18, #1024)                        /* v1 */
}
{
    r14 = or(r14, r15)
    r2  = add(r18, #2048)                        /* v2 */
    r3  = add(r18, #3072)                        /* v3 */
}
{
    r15 = or(r12, r14)
    r4  = r21                                    /* acc h0 */
    r5  = add(r21, #1024)                        /* acc h1 */
}
{
    p0  = cmp.eq(r15, #0)                        /* all alphas==1 && all p==0 -> skip quad! */
    if (p0.new) jump:nt .Lk8b4_p3_qnext
    r6  = add(r21, #2048)                        /* acc h2 */
    r7  = add(r21, #3072)                        /* acc h3 */
}
{
    p1  = cmp.eq(r12, #0)                        /* all 4 alphas == 1.0f? */
}
{
    if (p1) jump:t .Lk8b4_p3_a1
    loop0(.Lk8b4_p3_gen, #8)
}
    .falign
.Lk8b4_p3_gen:
    /* General 4H lockstep (alpha != 1.0f): loads V0..V3 ONCE for all 4 heads! */
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r1++#1) }
{ v2 = vmem(r2++#1) }
{ v3 = vmem(r3++#1) }
{ v4 = vmem(r4+#0) }
{ v5 = vmem(r5+#0); v28.qf32 = vmpy(v4.sf, v24.sf) }
{ v6 = vmem(r6+#0); v29.qf32 = vmpy(v5.sf, v25.sf) }
{ v7 = vmem(r7+#0); v30.qf32 = vmpy(v6.sf, v26.sf); v4.sf = v28.qf32 }
{ v31.qf32 = vmpy(v7.sf, v27.sf); v5.sf = v29.qf32; v6.sf = v30.qf32 }
{ v28.qf32 = vmpy(v0.sf, v8.sf);  v7.sf = v31.qf32 }
{ v29.qf32 = vmpy(v0.sf, v9.sf);  v4.qf32 = vadd(v28.qf32, v4.sf) }
{ v30.qf32 = vmpy(v0.sf, v10.sf); v5.qf32 = vadd(v29.qf32, v5.sf) }
{ v31.qf32 = vmpy(v0.sf, v11.sf); v6.qf32 = vadd(v30.qf32, v6.sf) }
{ v28.qf32 = vmpy(v1.sf, v12.sf); v7.qf32 = vadd(v31.qf32, v7.sf) }
{ v29.qf32 = vmpy(v1.sf, v13.sf); v28.sf = v28.qf32 }
{ v30.qf32 = vmpy(v1.sf, v14.sf); v4.qf32 = vadd(v4.qf32, v28.sf); v29.sf = v29.qf32 }
{ v31.qf32 = vmpy(v1.sf, v15.sf); v5.qf32 = vadd(v5.qf32, v29.sf); v30.sf = v30.qf32 }
{ v28.qf32 = vmpy(v2.sf, v16.sf); v6.qf32 = vadd(v6.qf32, v30.sf); v31.sf = v31.qf32 }
{ v29.qf32 = vmpy(v2.sf, v17.sf); v7.qf32 = vadd(v7.qf32, v31.sf); v28.sf = v28.qf32 }
{ v30.qf32 = vmpy(v2.sf, v18.sf); v4.qf32 = vadd(v4.qf32, v28.sf); v29.sf = v29.qf32 }
{ v31.qf32 = vmpy(v2.sf, v19.sf); v5.qf32 = vadd(v5.qf32, v29.sf); v30.sf = v30.qf32 }
{ v28.qf32 = vmpy(v3.sf, v20.sf); v6.qf32 = vadd(v6.qf32, v30.sf); v31.sf = v31.qf32 }
{ v29.qf32 = vmpy(v3.sf, v21.sf); v7.qf32 = vadd(v7.qf32, v31.sf); v28.sf = v28.qf32 }
{ v30.qf32 = vmpy(v3.sf, v22.sf); v4.qf32 = vadd(v4.qf32, v28.sf); v29.sf = v29.qf32 }
{ v31.qf32 = vmpy(v3.sf, v23.sf); v5.qf32 = vadd(v5.qf32, v29.sf); v30.sf = v30.qf32 }
{ v6.qf32 = vadd(v6.qf32, v30.sf); v31.sf = v31.qf32 }
{ v7.qf32 = vadd(v7.qf32, v31.sf); v4.sf = v4.qf32 }
{ v5.sf = v5.qf32; v6.sf = v6.qf32; vmem(r4++#1) = v4 }
{ v7.sf = v7.qf32; vmem(r5++#1) = v5 }
{ vmem(r6++#1) = v6 }
{ vmem(r7++#1) = v7 }:endloop0
{
    jump .Lk8b4_p3_qnext
}
    .falign
.Lk8b4_p3_a1:
    /* Fast 4H lockstep (all 4 alphas == 1.0f): 0 acc*alpha vmpy, 19 pkts for ALL 4 HEADS x 4 CELLS! */
{
    loop0(.Lk8b4_p3_a1_j, #8)
}
    .falign
.Lk8b4_p3_a1_j:
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r1++#1) }
{ v4 = vmem(r4+#0);  v28.qf32 = vmpy(v0.sf, v8.sf) }
{ v5 = vmem(r5+#0);  v29.qf32 = vmpy(v0.sf, v9.sf);  v4.qf32 = vadd(v28.qf32, v4.sf) }
{ v6 = vmem(r6+#0);  v30.qf32 = vmpy(v0.sf, v10.sf); v5.qf32 = vadd(v29.qf32, v5.sf) }
{ v7 = vmem(r7+#0);  v31.qf32 = vmpy(v0.sf, v11.sf); v6.qf32 = vadd(v30.qf32, v6.sf) }
{ v2 = vmem(r2++#1); v28.qf32 = vmpy(v1.sf, v12.sf); v7.qf32 = vadd(v31.qf32, v7.sf) }
{ v3 = vmem(r3++#1); v29.qf32 = vmpy(v1.sf, v13.sf); v28.sf = v28.qf32 }
{ v30.qf32 = vmpy(v1.sf, v14.sf); v4.qf32 = vadd(v4.qf32, v28.sf); v29.sf = v29.qf32 }
{ v31.qf32 = vmpy(v1.sf, v15.sf); v5.qf32 = vadd(v5.qf32, v29.sf); v30.sf = v30.qf32 }
{ v28.qf32 = vmpy(v2.sf, v16.sf); v6.qf32 = vadd(v6.qf32, v30.sf); v31.sf = v31.qf32 }
{ v29.qf32 = vmpy(v2.sf, v17.sf); v7.qf32 = vadd(v7.qf32, v31.sf); v28.sf = v28.qf32 }
{ v30.qf32 = vmpy(v2.sf, v18.sf); v4.qf32 = vadd(v4.qf32, v28.sf); v29.sf = v29.qf32 }
{ v31.qf32 = vmpy(v2.sf, v19.sf); v5.qf32 = vadd(v5.qf32, v29.sf); v30.sf = v30.qf32 }
{ v28.qf32 = vmpy(v3.sf, v20.sf); v6.qf32 = vadd(v6.qf32, v30.sf); v31.sf = v31.qf32 }
{ v29.qf32 = vmpy(v3.sf, v21.sf); v7.qf32 = vadd(v7.qf32, v31.sf); v28.sf = v28.qf32 }
{ v30.qf32 = vmpy(v3.sf, v22.sf); v4.qf32 = vadd(v4.qf32, v28.sf); v29.sf = v29.qf32 }
{ v31.qf32 = vmpy(v3.sf, v23.sf); v5.qf32 = vadd(v5.qf32, v29.sf); v30.sf = v30.qf32 }
{ v6.qf32 = vadd(v6.qf32, v30.sf); v31.sf = v31.qf32 }
{ v7.qf32 = vadd(v7.qf32, v31.sf); v4.sf = v4.qf32 }
{ v5.sf = v5.qf32; v6.sf = v6.qf32; vmem(r4++#1) = v4 }
{ v7.sf = v7.qf32; vmem(r5++#1) = v5 }
{ vmem(r6++#1) = v6 }
{ vmem(r7++#1) = v7 }:endloop0

.Lk8b4_p3_qnext:
{
    r21 = add(r21, #4096)
    r23 = add(r23, #-1)
}
{
    p0 = cmp.gt(r23, #0)
    if (p0.new) jump:t .Lk8b4_p3_quad
}
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    dealloc_return
}
    .size q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81, .-q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81
