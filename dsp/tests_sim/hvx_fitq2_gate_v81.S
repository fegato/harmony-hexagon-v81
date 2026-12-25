/*
 * hvx_fitq2_gate_v81.S — Standalone Rule-1 Hexagon v81 HVX cycle-gate prototype
 * kernels for FITQ 2.0.0 candidate codes (fq1p5, fq2, fq2p5, fq3), FP32 s_row
 * epilogue, and block-128 dynamic A8 quantization + swizzled accumulation.
 *
 * Strictly standalone under dsp/tests_sim/ (not linked into production skel).
 * Clean-room Apache-2.0 implementation derived from the normative FITQ 2.0
 * format specification (Morrowmake/fitq, Apache-2.0).
 *
 * Properties:
 *   - 0 LUTs, 0 vgather, 0 inner-loop stack spills, 0 l2fetch (NG-HW-08 safe).
 *   - 0 banned -mhvx-ieee-fp ops, 0 XQF32 hazards, 0 .cur->.qf32 hazards.
 *   - 0 XOR across all 4 prototyped codes (q <= 45 <= 127, naturally signed i8).
 *   - Exact FITQ 2.0 shared hash constants:
 *       K0 = { 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 }
 *       K1 = { 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 }
 *
 * SPDX-License-Identifier: Apache-2.0
 */

    .text

/* =========================================================================
 * 1. fq1p5 (1.50 bpw, V=8, Q2, L=32, kS_c=12, W=12 u32 = 1,536 B/TILE32)
 *    q in [0..30], 0 XOR, 2 muls per 8 weights = 0.25 mul/wt.
 *
 *    k=1 kernel: 2-pass (even rows 0,2..14 using ph 0,1; odd rows 1,3..15
 *    using ph 2,3). 0 B stack frame, 0 spills, all 16 accs (v16..v31) resident,
 *    5.00 packets / step (256w) = 2.50 packets / 128w!
 *
 *    Regs: v0 = 0x0F0F0F0F, v1,v2 = K0[p],K1[p], v3,v4 = K0[p+1],K1[p+1],
 *          v5,v6,v7 = sliding words, v8,v9 = s_cur/s_next, v10..v15 = pipe,
 *          v16..v31 = 16 accumulators.
 *          r0 = word cursor, r1 = a_s8, r2 = acc_out, r3 = n_ktiles,
 *          r4..r7 = a0..a3, r8=#4, r9=#8, r10=#12, r11=#16, r12=#20,
 *          r13=#24, r14=#28, r15 = current k-tile base.
 * ========================================================================= */
.macro FQ1P5_K1_STEP k0, k1, s_cur, s_next, pA, pB, pAh, pBh, tA, tB, vacc_p, ap0, ap1, has_p, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
{
.if \has_p
    \pA\().w  = vadd(\pA\().w, \pAh\().w)
    \pB\().w  = vadd(\pB\().w, \pBh\().w)
.endif
    \pAh\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \pBh\().w = vmpyieo(\s_cur\().h, \k1\().h)
}
{
    \pAh\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
.if \do_ld
    \lddst = vmem(r0++#1)
.endif
}
{
    \pBh\().w += vmpyie(\s_cur\().w, \k1\().uh)
    \tA\().uw  = vlsr(\pAh\().uw, r8)
    \pAh       = vand(\pAh, v0)
}
{
.if \has_p
    \vacc_p\().w += vrmpy(\pA\().ub, \ap0\().b)
    \pA\().w      = vrmpy(\pB\().ub, \ap1\().b)
.endif
    \tB\().uw     = vlsr(\pBh\().uw, r8)
    \pBh          = vand(\pBh, v0)
}
{
    \tA = vand(\tA, v0)
    \tB = vand(\tB, v0)
.if \has_p
    \vacc_p\().w = vadd(\vacc_p\().w, \pA\().w)
.endif
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
}
.endm

    .p2align 5
    .globl fitq2_hvx_fq1p5_tile32_k1_v81
    .type  fitq2_hvx_fq1p5_tile32_k1_v81, @function
fitq2_hvx_fq1p5_tile32_k1_v81:
{ r4 = ##0x0F0F0F0F; v16 = #0; v17 = #0 }
{ v0 = vsplat(r4);   v18 = #0; v19 = #0; v20 = #0 }
{ v21 = #0; v22 = #0; v23 = #0; v24 = #0 }
{ v25 = #0; v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r8 = #4 }
{ r9 = #8; r10 = #12; r11 = #16; r12 = #20 }
{ r13 = #24; r14 = #28; r15 = r0 }
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lfq1p5_k1_store
}
{
    loop0(.Lfq1p5_k1_loop, r3)
}
    .falign
.Lfq1p5_k1_loop:
    /* Load Pass 0 constants: K0[0], K1[0], K0[1], K1[1] + w[11], w[0], w[1] */
{ r4 = ##0xA4B0A0D3; r5 = ##0xCA260199 }
{ v1 = vsplat(r4);   r6 = ##0x56A38BFB; r0 = add(r15, #1408) }
{ v2 = vsplat(r5);   r7 = ##0xE0A3BAE7; v5 = vmem(r0+#0) }
{ v3 = vsplat(r6);   r0 = r15 }
{ v4 = vsplat(r7);   v6 = vmem(r0++#1) }
{ v7 = vmem(r0++#1); r4 = memw(r1+#0) }
{ r5 = memw(r1+#4);  r6 = memw(r1+#8);  v8.uw = vlsr(v6.uw, r12) }
{ r7 = memw(r1+#12); v8.w += vasl(v5.w, r10) }

    /* Pass 0: Even rows 0, 2, 4, 6, 8, 10, 12, 14 (16 steps, 4 groups of 4) */
    /* Group 0: rows 0, 2 */
    FQ1P5_K1_STEP v1,v2, v8,v9, v10,v11, v12,v13, v14,v15, v16,r4,r5, 0, 1, v5,v6, r13,r9,  0, v5
    FQ1P5_K1_STEP v3,v4, v9,v8, v12,v13, v14,v15, v10,v11, v16,r4,r5, 1, 1, v6,v7, r14,r8,  1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v14,v15, v10,v11, v12,v13, v16,r6,r7, 1, 1, v7,v5, r9, r13, 1, v6
    FQ1P5_K1_STEP v3,v4, v9,v8, v10,v11, v12,v13, v14,v15, v18,r4,r5, 1, 1, v5,v6, r10,r12, 1, v7
    /* Group 1: rows 4, 6 */
    FQ1P5_K1_STEP v1,v2, v8,v9, v12,v13, v14,v15, v10,v11, v18,r6,r7, 1, 1, v5,v6, r13,r9,  0, v5
    FQ1P5_K1_STEP v3,v4, v9,v8, v14,v15, v10,v11, v12,v13, v20,r4,r5, 1, 1, v6,v7, r14,r8,  1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v10,v11, v12,v13, v14,v15, v20,r6,r7, 1, 1, v7,v5, r9, r13, 1, v6
    FQ1P5_K1_STEP v3,v4, v9,v8, v12,v13, v14,v15, v10,v11, v22,r4,r5, 1, 1, v5,v6, r10,r12, 1, v7
    /* Group 2: rows 8, 10 */
    FQ1P5_K1_STEP v1,v2, v8,v9, v14,v15, v10,v11, v12,v13, v22,r6,r7, 1, 1, v5,v6, r13,r9,  0, v5
    FQ1P5_K1_STEP v3,v4, v9,v8, v10,v11, v12,v13, v14,v15, v24,r4,r5, 1, 1, v6,v7, r14,r8,  1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v12,v13, v14,v15, v10,v11, v24,r6,r7, 1, 1, v7,v5, r9, r13, 1, v6
    FQ1P5_K1_STEP v3,v4, v9,v8, v14,v15, v10,v11, v12,v13, v26,r4,r5, 1, 1, v5,v6, r10,r12, 1, v7
    /* Group 3: rows 12, 14 */
    FQ1P5_K1_STEP v1,v2, v8,v9, v10,v11, v12,v13, v14,v15, v26,r6,r7, 1, 1, v5,v6, r13,r9,  0, v5
    FQ1P5_K1_STEP v3,v4, v9,v8, v12,v13, v14,v15, v10,v11, v28,r4,r5, 1, 1, v6,v7, r14,r8,  1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v14,v15, v10,v11, v12,v13, v28,r6,r7, 1, 1, v7,v5, r9, r13, 0, v6
    FQ1P5_K1_STEP v3,v4, v9,v8, v10,v11, v12,v13, v14,v15, v30,r4,r5, 1, 0, v5,v6, r10,r12, 0, v7
    /* Drain row 14 step 1 (lo=v12,v13; hi=v14,v15) + load Pass 1 K0[2..3], K1[2..3] + w[0..1] */
{
    v12.w = vadd(v12.w, v14.w)
    v13.w = vadd(v13.w, v15.w)
    r0 = r15
}
{
    v30.w += vrmpy(v12.ub, r6.b)
    v12.w  = vrmpy(v13.ub, r7.b)
    v5 = vmem(r0++#1)
}
{
    v30.w = vadd(v30.w, v12.w)
    v6 = vmem(r0++#1)
}
{ r4 = ##0x67BC822D; r5 = ##0x30541CA5 }
{ v1 = vsplat(r4); r6 = ##0xED744423; v8.uw = vlsr(v6.uw, r14) }
{ v2 = vsplat(r5); r7 = ##0x6764AA37; v8.w += vasl(v5.w, r8) }
{ v3 = vsplat(r6); r4 = memw(r1+#0);  r5 = memw(r1+#4) }
{ v4 = vsplat(r7); r6 = memw(r1+#8);  r7 = memw(r1+#12) }

    /* Pass 1: Odd rows 1, 3, 5, 7, 9, 11, 13, 15 (16 steps, 4 groups of 4) */
    /* Group 0: rows 1, 3 */
    FQ1P5_K1_STEP v1,v2, v8,v9, v10,v11, v12,v13, v14,v15, v17,r4,r5, 0, 1, v5,v6, r11,r11, 1, v7
    FQ1P5_K1_STEP v3,v4, v9,v8, v12,v13, v14,v15, v10,v11, v17,r4,r5, 1, 1, v6,v7, r12,r10, 1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v14,v15, v10,v11, v12,v13, v17,r6,r7, 1, 0, v6,v7, r12,r10, 1, v6
    FQ1P5_K1_STEP v3,v4, v7,v8, v10,v11, v12,v13, v14,v15, v19,r4,r5, 1, 1, v5,v6, r8, r14, 0, v7
    /* Group 1: rows 5, 7 */
    FQ1P5_K1_STEP v1,v2, v8,v9, v12,v13, v14,v15, v10,v11, v19,r6,r7, 1, 1, v5,v6, r11,r11, 1, v7
    FQ1P5_K1_STEP v3,v4, v9,v8, v14,v15, v10,v11, v12,v13, v21,r4,r5, 1, 1, v6,v7, r12,r10, 1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v10,v11, v12,v13, v14,v15, v21,r6,r7, 1, 0, v6,v7, r12,r10, 1, v6
    FQ1P5_K1_STEP v3,v4, v7,v8, v12,v13, v14,v15, v10,v11, v23,r4,r5, 1, 1, v5,v6, r8, r14, 0, v7
    /* Group 2: rows 9, 11 */
    FQ1P5_K1_STEP v1,v2, v8,v9, v14,v15, v10,v11, v12,v13, v23,r6,r7, 1, 1, v5,v6, r11,r11, 1, v7
    FQ1P5_K1_STEP v3,v4, v9,v8, v10,v11, v12,v13, v14,v15, v25,r4,r5, 1, 1, v6,v7, r12,r10, 1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v12,v13, v14,v15, v10,v11, v25,r6,r7, 1, 0, v6,v7, r12,r10, 1, v6
    FQ1P5_K1_STEP v3,v4, v7,v8, v14,v15, v10,v11, v12,v13, v27,r4,r5, 1, 1, v5,v6, r8, r14, 0, v7
    /* Group 3: rows 13, 15 */
    FQ1P5_K1_STEP v1,v2, v8,v9, v10,v11, v12,v13, v14,v15, v27,r6,r7, 1, 1, v5,v6, r11,r11, 1, v7
    FQ1P5_K1_STEP v3,v4, v9,v8, v12,v13, v14,v15, v10,v11, v29,r4,r5, 1, 1, v6,v7, r12,r10, 0, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v14,v15, v10,v11, v12,v13, v29,r6,r7, 1, 0, v6,v7, r12,r10, 0, v6
    FQ1P5_K1_STEP v3,v4, v7,v8, v10,v11, v12,v13, v14,v15, v31,r4,r5, 1, 0, v5,v6, r8, r14, 0, v7
    /* Drain row 15 step 1 (lo=v12,v13; hi=v14,v15) + advance k-tile */
{
    v12.w = vadd(v12.w, v14.w)
    v13.w = vadd(v13.w, v15.w)
    r15 = r0                   /* r0 == tiles + 1536 == next k-tile! */
}
{
    v31.w += vrmpy(v12.ub, r6.b)
    v12.w  = vrmpy(v13.ub, r7.b)
    r1 = add(r1, #16)
}
{
    v31.w = vadd(v31.w, v12.w)
}:endloop0

.Lfq1p5_k1_store:
{ vmem(r2++#1) = v16 }
{ vmem(r2++#1) = v17 }
{ vmem(r2++#1) = v18 }
{ vmem(r2++#1) = v19 }
{ vmem(r2++#1) = v20 }
{ vmem(r2++#1) = v21 }
{ vmem(r2++#1) = v22 }
{ vmem(r2++#1) = v23 }
{ vmem(r2++#1) = v24 }
{ vmem(r2++#1) = v25 }
{ vmem(r2++#1) = v26 }
{ vmem(r2++#1) = v27 }
{ vmem(r2++#1) = v28 }
{ vmem(r2++#1) = v29 }
{ vmem(r2++#1) = v30 }
{ vmem(r2++#1) = v31; jumpr r31 }
    .size fitq2_hvx_fq1p5_tile32_k1_v81, .-fitq2_hvx_fq1p5_tile32_k1_v81

/* =========================================================================
 * 2. fq1p5 k=4 (1.50 bpw, V=8, Q2, kS_c=12, W=12, lockstep 4 tokens)
 *    Single-pass row-major across all 16 rows (32 steps).
 *    Ping-pong accumulators (v16..v19) <-> (v20..v23); 0 spills, 48 B frame.
 *    a0..3[0] cached in r24..r27; r1,r8..r13 = #4,#8,#12,#16,#20,#24,#28.
 *    Even step (step 0 of row): runs prev row's step 1 (cols 8..15 -> a[2],a[3])
 *    and loads cur row's accs (v_ac0..3); Odd step (step 1 of row): runs cur
 *    row's step 0 (cols 0..7 -> cached r24..27, a[1]) and stores prev row's accs!
 *    7.5-8.5 packets/step = 16.0 packets/row = 1.00 packets / 128w-MAC!
 * ========================================================================= */
.macro FQ1P5_K4_STEP k0, k1, s_cur, s_next, pA, pB, cA, cB, ap0, ap1, ap2, ap3, ac0, ac1, ac2, ac3, is_odd, has_p, has_st, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
.if \is_odd
    /* Odd step: prev step was step 0 of cur row -> pA uses cached r24..r27, pB needs a[1] (+4) */
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
.if \has_st
    vmem(r20++#1) = \ac0       /* store prev row tok0 */
.endif
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
.if \has_st
    vmem(r21++#1) = \ac1       /* store prev row tok1 */
.endif
    r4 = memw(r16+#4)          /* a0[1] */
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
    r5 = memw(r17+#4)          /* a1[1] */
}
{
    \ap0\().w += vrmpy(\pA\().ub, r24.b)
    \ap1\().w += vrmpy(\pA\().ub, r25.b)
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
    \ap2\().w += vrmpy(\pA\().ub, r26.b)
    \ap3\().w += vrmpy(\pA\().ub, r27.b)
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
}
{
    r6 = memw(r18+#4)          /* a2[1] */
    r7 = memw(r19+#4)          /* a3[1] */
}
.if \do_ld
{
    \lddst = vmem(r0++#1)
}
.endif
{
    \ap0\().w += vrmpy(\pB\().ub, r4.b)
    \ap1\().w += vrmpy(\pB\().ub, r5.b)
    \cA\().w = vadd(\cA\().w, v28.w)
.if \has_st
    vmem(r22++#1) = \ac2       /* store prev row tok2 */
.endif
}
{
    \ap2\().w += vrmpy(\pB\().ub, r6.b)
    \ap3\().w += vrmpy(\pB\().ub, r7.b)
    \cB\().w = vadd(\cB\().w, v29.w)
.if \has_st
    vmem(r23++#1) = \ac3       /* store prev row tok3 */
.endif
}
.else
    /* Even step: prev step was step 1 of prev row -> pA uses a[2] (+8), pB uses a[3] (+12) */
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
    \ac0 = vmem(r2++#1)        /* load cur row tok0 */
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
    \ac1 = vmem(r3++#1)        /* load cur row tok1 */
    r4 = memw(r16+#8)          /* a0[2] */
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
    r5 = memw(r17+#8)          /* a1[2] */
}
.if \has_p
{
    r6 = memw(r18+#8)          /* a2[2] */
    r7 = memw(r19+#8)          /* a3[2] */
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
    \ap0\().w += vrmpy(\pA\().ub, r4.b)
    \ap1\().w += vrmpy(\pA\().ub, r5.b)
    r4 = memw(r16+#12)         /* a0[3] */
    r5 = memw(r17+#12)         /* a1[3] */
}
{
    \ap2\().w += vrmpy(\pA\().ub, r6.b)
    \ap3\().w += vrmpy(\pA\().ub, r7.b)
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
}
{
    r6 = memw(r18+#12)         /* a2[3] */
    r7 = memw(r19+#12)         /* a3[3] */
}
.if \do_ld
{
    \lddst = vmem(r0++#1)
}
.endif
{
    \ap0\().w += vrmpy(\pB\().ub, r4.b)
    \ap1\().w += vrmpy(\pB\().ub, r5.b)
    \cA\().w = vadd(\cA\().w, v28.w)
    \ac2 = vmem(r14++#1)       /* load cur row tok2 */
}
{
    \ap2\().w += vrmpy(\pB\().ub, r6.b)
    \ap3\().w += vrmpy(\pB\().ub, r7.b)
    \cB\().w = vadd(\cB\().w, v29.w)
    \ac3 = vmem(r15++#1)       /* load cur row tok3 */
}
.else
{
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
    \ac2   = vmem(r14++#1)
}
{
    v28  = vand(v28, v0)
    v29  = vand(v29, v0)
    \ac3 = vmem(r15++#1)
}
{
    \cA\().w = vadd(\cA\().w, v28.w)
    \cB\().w = vadd(\cB\().w, v29.w)
}
.endif
.endif
.endm

    .p2align 5
    .globl fitq2_hvx_fq1p5_tile32_k4_v81
    .type  fitq2_hvx_fq1p5_tile32_k4_v81, @function
fitq2_hvx_fq1p5_tile32_k4_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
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
    loop0(.Lfq1p5_k4_zero, #64)
}
    .falign
.Lfq1p5_k4_zero:
{
    vmem(r6++#1) = v0
}:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 write/base */
    r21 = add(r3, #2048)       /* acc_tok1 write/base */
}
{
    r18 = add(r17, r2)         /* a_tok2 */
    r22 = add(r21, #2048)      /* acc_tok2 write/base */
}
{
    r19 = add(r18, r2)         /* a_tok3 */
    r23 = add(r22, #2048)      /* acc_tok3 write/base */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq1p5_k4_done
    r28 = r4                   /* n_ktiles */
}
{ r4 = ##0x0F0F0F0F; r5 = ##0xA4B0A0D3 }
{ v0 = vsplat(r4);   r4 = ##0x56A38BFB }
{ v1 = vsplat(r5);   r5 = ##0x67BC822D }
{ v2 = vsplat(r4);   r4 = ##0xED744423 }
{ v3 = vsplat(r5);   r5 = ##0xCA260199 }
{ v4 = vsplat(r4);   r4 = ##0xE0A3BAE7 }
{ v5 = vsplat(r5);   r5 = ##0x30541CA5 }
{ v6 = vsplat(r4);   r4 = ##0x6764AA37 }
{ v7 = vsplat(r5);   r1 = #4;  r8 = #8 }
{ v8 = vsplat(r4);   r9 = #12; r10 = #16 }
{ r11 = #20; r12 = #24; r13 = #28; loop0(.Lfq1p5_k4_loop, r28) }
    .falign
.Lfq1p5_k4_loop:
{
    r14 = add(r0, #1408)       /* &w[11] */
    r2  = r20
    r3  = r21
}
{
    v9  = vmem(r14+#0)         /* v9  = w[11] */
    r14 = r22
    r15 = r23
    r24 = memw(r16+#0)         /* cache a0[0] */
}
{
    v10 = vmem(r0++#1)         /* v10 = w[0] */
    r25 = memw(r17+#0)         /* cache a1[0] */
}
{
    v12.uw = vlsr(v10.uw, r11) /* w[0] >> 20 */
    r26 = memw(r18+#0)         /* cache a2[0] */
    r27 = memw(r19+#0)         /* cache a3[0] */
}
{
    v12.w += vasl(v9.w, r9)    /* s0 = (w[11]<<12)|(w[0]>>20) */
}

    /* 4 groups of 4 rows (8 steps/group, 32 steps total).
     * Each group enters with (v9, v10) = (w[3g-1], w[3g]), s0 ready in v12,
     * and exits with (v9, v10) = (w[3g+2], w[3g+3]) ready for next group! */
    /* Group 0: rows 0..3 */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 0, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 0, 0, v10,v11, r1, r13, 1, v11
    /* v11 = w[1] now loaded -> build s2=(v10<<4)|(v11>>28) */
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    /* v9 = w[2] now loaded! (v10=w[0], v11=w[1], v9=w[2]) */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    /* v10 = w[3] now loaded! (v9=w[2], v10=w[3]) */
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 1: rows 4..7 (v9=w[2], v10=w[3], s8 ready in v12) */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 2: rows 8..11 (v9=w[5], v10=w[6], s16 ready in v12) */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 3: rows 12..15 (v9=w[8], v10=w[9], s24 ready in v12) */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11

    /* Drain final step (row 15 step 1: v26, v27 -> v20..v23 with a[2], a[3]) + store + rewind */
{ r4 = memw(r16+#8);  r5 = memw(r17+#8) }
{ r6 = memw(r18+#8);  r7 = memw(r19+#8) }
{
    v20.w += vrmpy(v26.ub, r4.b)
    v21.w += vrmpy(v26.ub, r5.b)
    r4 = memw(r16+#12)
    r5 = memw(r17+#12)
}
{
    v22.w += vrmpy(v26.ub, r6.b)
    v23.w += vrmpy(v26.ub, r7.b)
    r6 = memw(r18+#12)
    r7 = memw(r19+#12)
}
{
    v20.w += vrmpy(v27.ub, r4.b)
    v21.w += vrmpy(v27.ub, r5.b)
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}
{
    v22.w += vrmpy(v27.ub, r6.b)
    v23.w += vrmpy(v27.ub, r7.b)
    r18 = add(r18, #16)
    r19 = add(r19, #16)
}
{ vmem(r20+#0) = v20; r20 = add(r20, #-1920) }
{ vmem(r21+#0) = v21; r21 = add(r21, #-1920) }
{ vmem(r22+#0) = v22; r22 = add(r22, #-1920) }
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }:endloop0

.Lfq1p5_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size fitq2_hvx_fq1p5_tile32_k4_v81, .-fitq2_hvx_fq1p5_tile32_k4_v81

/* =========================================================================
 * 3. fq2 (2.00 bpw, V=4, Q3, L=32, kS_c=8, W=16 u32 = 2,048 B/TILE32)
 *    q in [0..45], 0 XOR, 2 muls / 4 weights = 0.50 mul/wt.
 *
 *    k=1 kernel: 1-pass row-major, 0 B stack frame, 0 spills, all 16 accs
 *    (v16..v31) resident, EXACTLY 4.00 packets / step (16 pkts/row = 4.00/128w)!
 *    Regs: v0=0x0F0F0F0F, v1..v4=K0[0..3], v5..v8=K1[0..3], v9,v10=(wp,wc),
 *          v11..v15 = 5-reg rotating pipeline, v16..v31 = 16 accs.
 *          r4..r7 = a0..a3, r8=#8, r9=#16, r10=#24, r11=#4.
 * ========================================================================= */
.macro FQ2_K1_STEP k0, k1, vs_in, cAh_out, pAl, pAh, pB, cB_out, vacc_p, a_p, has_p, nmode, wpa, wcb, rsh, rshr, lddst
{
.if \has_p
    \pAl\().w = vadd(\pAl\().w, \pAh\().w)
    \pB       = vand(\pB, v0)
.endif
    \pAh\().w    = vmpyieo(\vs_in\().h, \k0\().h)
    \cB_out\().w = vmpyieo(\vs_in\().h, \k1\().h)
}
{
    \pAh\().w += vmpyie(\vs_in\().w, \k0\().uh)
.if \has_p
    \pAl\().w  = vadd(\pAl\().w, \pB\().w)
.endif
.if \nmode == 1
    \pB\().uw  = vlsr(\wcb\().uw, \rshr)
.elseif \nmode == 2
    \lddst     = vmem(r0++#1)
.endif
}
{
    \cB_out\().w += vmpyie(\vs_in\().w, \k1\().uh)
    \cAh_out\().uw = vlsr(\pAh\().uw, r11)
    \pAh           = vand(\pAh, v0)
}
{
.if \has_p
    \vacc_p\().w += vrmpy(\pAl\().ub, \a_p\().b)
.endif
    \cAh_out      = vand(\cAh_out, v0)
.if \nmode == 1
    \pB\().w     += vasl(\wpa\().w, \rsh)
.endif
}
.endm

    .p2align 5
    .globl fitq2_hvx_fq2_tile32_k1_v81
    .type  fitq2_hvx_fq2_tile32_k1_v81, @function
fitq2_hvx_fq2_tile32_k1_v81:
{ r4 = ##0x0F0F0F0F; v16 = #0; v17 = #0 }
{ r5 = ##0xA4B0A0D3; v0 = vsplat(r4); v18 = #0 }
{ r6 = ##0x56A38BFB; v1 = vsplat(r5); v19 = #0 }
{ r7 = ##0x67BC822D; v2 = vsplat(r6); v20 = #0 }
{ r8 = ##0xED744423; v3 = vsplat(r7); v21 = #0 }
{ r9 = ##0xCA260199; v4 = vsplat(r8); v22 = #0 }
{ r10 = ##0xE0A3BAE7; v5 = vsplat(r9); v23 = #0 }
{ r11 = ##0x30541CA5; v6 = vsplat(r10); v24 = #0 }
{ r12 = ##0x6764AA37; v7 = vsplat(r11); v25 = #0 }
{ v8 = vsplat(r12); v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r8 = #8 }
{ r9 = #16; r10 = #24; r11 = #4 }
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lfq2_k1_store
}
{
    loop0(.Lfq2_k1_loop, r3)
}
    .falign
.Lfq2_k1_loop:
{ r14 = add(r0, #1920); r4 = memw(r1+#0); r5 = memw(r1+#4) }
{ v9  = vmem(r14+#0);   r6 = memw(r1+#8) }
{ v10 = vmem(r0++#1);   r7 = memw(r1+#12); r1 = add(r1, #16) }

/* 5-reg tuple rotation across 4 steps (order: s3, s0, s1, s2).
 * Each row shifts the 5-reg tuple (rA,rB,rC,rD,rE) by 4 mod 5 (i.e. -1 mod 5).
 * Macro FQ2_K1_ROW executes 4 steps = 16 packets = 512w! */
.macro FQ2_K1_ROW wp, wc, vprev, vcur, rA, rB, rC, rD, rE, has_p, do_ld
    /* Step 3 (wc): uses rB=pAl, rC=pAh, rD=pB, rE=cB_out, cAh_out=rA; builds s0 in rD */
    FQ2_K1_STEP v4,v8, \wc, \rA, \rB,\rC,\rD,\rE, \vprev,r6, \has_p, 1, \wp,\wc, r8, r10, \wp
    /* Step 0 (rD): pAl=rC, pAh=rA, pB=rE, cB_out=rB, cAh_out=rD; builds s1 in rE */
    FQ2_K1_STEP v1,v5, \rD, \rD, \rC,\rA,\rE,\rB, \vcur, r7, 1,      1, \wp,\wc, r9, r9,  \wp
    /* Step 1 (rE): pAl=rA, pAh=rD, pB=rB, cB_out=rC, cAh_out=rE; builds s2 in rB */
    FQ2_K1_STEP v2,v6, \rE, \rE, \rA,\rD,\rB,\rC, \vcur, r4, 1,      1, \wp,\wc, r10,r8,  \wp
    /* Step 2 (rB): pAl=rD, pAh=rE, pB=rC, cB_out=rA, cAh_out=rB; if do_ld: load wp=vmem(r0++#1) */
.if \do_ld
    FQ2_K1_STEP v3,v7, \rB, \rB, \rD,\rE,\rC,\rA, \vcur, r5, 1,      2, \wp,\wc, r8, r10, \wp
.else
    FQ2_K1_STEP v3,v7, \rB, \rB, \rD,\rE,\rC,\rA, \vcur, r5, 1,      0, \wp,\wc, r8, r10, \wp
.endif
    /* Exit state: pAl=rE, pAh=rB, pB=rA, cB_out=rD, free_cAh=rC => tuple (rC, rE, rB, rA, rD)! */
.endm

    /* Row 0..15 (16 rows, 256 packets total = 4.00 pkts/128w!) */
    FQ2_K1_ROW v9, v10, v16, v16, v15,v11,v13,v12,v14, 0, 1
    FQ2_K1_ROW v10,v9,  v16, v17, v13,v14,v11,v15,v12, 1, 1
    FQ2_K1_ROW v9, v10, v17, v18, v11,v12,v14,v13,v15, 1, 1
    FQ2_K1_ROW v10,v9,  v18, v19, v14,v15,v12,v11,v13, 1, 1
    FQ2_K1_ROW v9, v10, v19, v20, v12,v13,v15,v14,v11, 1, 1
    FQ2_K1_ROW v10,v9,  v20, v21, v15,v11,v13,v12,v14, 1, 1
    FQ2_K1_ROW v9, v10, v21, v22, v13,v14,v11,v15,v12, 1, 1
    FQ2_K1_ROW v10,v9,  v22, v23, v11,v12,v14,v13,v15, 1, 1
    FQ2_K1_ROW v9, v10, v23, v24, v14,v15,v12,v11,v13, 1, 1
    FQ2_K1_ROW v10,v9,  v24, v25, v12,v13,v15,v14,v11, 1, 1
    FQ2_K1_ROW v9, v10, v25, v26, v15,v11,v13,v12,v14, 1, 1
    FQ2_K1_ROW v10,v9,  v26, v27, v13,v14,v11,v15,v12, 1, 1
    FQ2_K1_ROW v9, v10, v27, v28, v11,v12,v14,v13,v15, 1, 1
    FQ2_K1_ROW v10,v9,  v28, v29, v14,v15,v12,v11,v13, 1, 1
    FQ2_K1_ROW v9, v10, v29, v30, v12,v13,v15,v14,v11, 1, 1
    FQ2_K1_ROW v10,v9,  v30, v31, v15,v11,v13,v12,v14, 1, 0
    /* Drain row 15 step 2: pAl=v14, pAh=v11, pB=v15 -> v31 with r6 (a2) */
{ v14.w = vadd(v14.w, v11.w); v15 = vand(v15, v0) }
{ v14.w = vadd(v14.w, v15.w) }
{ v31.w += vrmpy(v14.ub, r6.b) }:endloop0

.Lfq2_k1_store:
{ vmem(r2++#1) = v16 }
{ vmem(r2++#1) = v17 }
{ vmem(r2++#1) = v18 }
{ vmem(r2++#1) = v19 }
{ vmem(r2++#1) = v20 }
{ vmem(r2++#1) = v21 }
{ vmem(r2++#1) = v22 }
{ vmem(r2++#1) = v23 }
{ vmem(r2++#1) = v24 }
{ vmem(r2++#1) = v25 }
{ vmem(r2++#1) = v26 }
{ vmem(r2++#1) = v27 }
{ vmem(r2++#1) = v28 }
{ vmem(r2++#1) = v29 }
{ vmem(r2++#1) = v30 }
{ vmem(r2++#1) = v31; jumpr r31 }
    .size fitq2_hvx_fq2_tile32_k1_v81, .-fitq2_hvx_fq2_tile32_k1_v81

/* =========================================================================
 * 4. fq2 k=4 (2.00 bpw, V=4, Q3, kS_c=8, W=16, lockstep 4 tokens)
 *    EXACT 100.0% MPY CEILING: 5 pkts/step = 20 pkts/row = 1.25 pkts/128w-MAC!
 *    a0..3[0] cached in r24..r27; a0..3[1] cached in r1,r12,r13,r28;
 *    a0..3[2] & a0..3[3] loaded free in P1/P2 scalar slots of vmpyie packets!
 *    Ping-pong accs (v16..v19) <-> (v20..v23); 0 spills, 48 B frame.
 * ========================================================================= */
.macro FQ2_K4_STEP k0, k1, vs_in, sn_out, pAl, pAh, pB, cA, cAh, cB, ap0, ap1, ap2, ap3, a0, a1, a2, a3, has_p, nmode, wpa, wcb, rsh, rshr, lddst, ra0, rp0, ra1, rp1, aoff, mmode, mv0, mr0, mv1, mr1
{
.if \has_p
    \pAl\().w = vadd(\pAl\().w, \pAh\().w)
    \pB       = vand(\pB, v0)
.endif
    \cA\().w  = vmpyieo(\vs_in\().h, \k0\().h)
    \cB\().w  = vmpyieo(\vs_in\().h, \k1\().h)
}
{
    \cA\().w += vmpyie(\vs_in\().w, \k0\().uh)
.if \has_p
    \pAl\().w = vadd(\pAl\().w, \pB\().w)
.endif
.if \nmode == 1
    \sn_out\().uw = vlsr(\wcb\().uw, \rshr)
.elseif \nmode == 2
    \lddst = vmem(r0++#1)
.endif
    \ra0 = memw(\rp0+#\aoff)
}
{
    \cB\().w += vmpyie(\vs_in\().w, \k1\().uh)
    \cAh\().uw = vlsr(\cA\().uw, r11)
    \cA        = vand(\cA, v0)
    \ra1 = memw(\rp1+#\aoff)
}
{
.if \has_p
    \ap0\().w += vrmpy(\pAl\().ub, \a0\().b)
    \ap1\().w += vrmpy(\pAl\().ub, \a1\().b)
.endif
    \cAh       = vand(\cAh, v0)
.if \mmode == 1
    \mv0 = vmem(\mr0++#1)
.elseif \mmode == 2
    vmem(\mr0++#1) = \mv0
.endif
}
{
.if \has_p
    \ap2\().w += vrmpy(\pAl\().ub, \a2\().b)
    \ap3\().w += vrmpy(\pAl\().ub, \a3\().b)
.endif
.if \nmode == 1
    \sn_out\().w += vasl(\wpa\().w, \rsh)
.endif
.if \mmode == 1
    \mv1 = vmem(\mr1++#1)
.elseif \mmode == 2
    vmem(\mr1++#1) = \mv1
.endif
}
.endm

/* Interleaved step order (s3, s0, s2, s1) = EXACT 20 packets/row = 1.250 pkts/128w-MAC! */
.macro FQ2_K4_ROW_OPT wp, wc, vp0, vp1, vp2, vp3, vc0, vc1, vc2, vc3, has_p, do_ld
    /* Step A: decode s3=wc, MAC prev s1 (r1,r12,r13,r28) -> vp0..3, build s0 in v11, load a0..1[3], load vc2,vc3 */
    FQ2_K4_STEP v4,v8, \wc, v11, v24,v25,v26, v27,v28,v29, \vp0,\vp1,\vp2,\vp3, r1,r12,r13,r28, \has_p, 1, \wp,\wc, r8,r10, \wp, r4,r16, r5,r17, 12, 1, \vc2,r14, \vc3,r15
    /* Step B: decode s0=v11, MAC cur s3 (r4..r7=a[3]) -> vc0..3, build s2 in v12, load a2..3[3], store vp0,vp1 */
.if \has_p
    FQ2_K4_STEP v1,v5, v11, v12, v27,v28,v29, v24,v25,v26, \vc0,\vc1,\vc2,\vc3, r4,r5,r6,r7, 1, 1, \wp,\wc, r10,r8, \wp, r6,r18, r7,r19, 12, 2, \vp0,r20, \vp1,r21
.else
    FQ2_K4_STEP v1,v5, v11, v12, v27,v28,v29, v24,v25,v26, \vc0,\vc1,\vc2,\vc3, r4,r5,r6,r7, 1, 1, \wp,\wc, r10,r8, \wp, r6,r18, r7,r19, 12, 0, \vp0,r20, \vp1,r21
.endif
    /* Step C: decode s2=v12, MAC cur s0 (r24..r27=a[0]) -> vc0..3, build s1 in v11, load a0..1[2], store vp2,vp3 */
.if \has_p
    FQ2_K4_STEP v3,v7, v12, v11, v24,v25,v26, v27,v28,v29, \vc0,\vc1,\vc2,\vc3, r24,r25,r26,r27, 1, 1, \wp,\wc, r9,r9, \wp, r4,r16, r5,r17, 8, 2, \vp2,r22, \vp3,r23
.else
    FQ2_K4_STEP v3,v7, v12, v11, v24,v25,v26, v27,v28,v29, \vc0,\vc1,\vc2,\vc3, r24,r25,r26,r27, 1, 1, \wp,\wc, r9,r9, \wp, r4,r16, r5,r17, 8, 0, \vp2,r22, \vp3,r23
.endif
    /* Step D: decode s1=v11, MAC cur s2 (r4..r7=a[2]) -> vc0..3, load next wp, load a2..3[2], preload next row's tok0,tok1 into vp0,vp1 */
.if \do_ld
    FQ2_K4_STEP v2,v6, v11, v12, v27,v28,v29, v24,v25,v26, \vc0,\vc1,\vc2,\vc3, r4,r5,r6,r7, 1, 2, \wp,\wc, r8,r10, \wp, r6,r18, r7,r19, 8, 1, \vp0,r2, \vp1,r3
.else
    FQ2_K4_STEP v2,v6, v11, v12, v27,v28,v29, v24,v25,v26, \vc0,\vc1,\vc2,\vc3, r4,r5,r6,r7, 1, 0, \wp,\wc, r8,r10, \wp, r6,r18, r7,r19, 8, 0, \vp0,r2, \vp1,r3
.endif
.endm

    .p2align 5
    .globl fitq2_hvx_fq2_tile32_k4_v81
    .type  fitq2_hvx_fq2_tile32_k4_v81, @function
fitq2_hvx_fq2_tile32_k4_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq2_k4_zero, #64) }
    .falign
.Lfq2_k4_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 write/base */
    r21 = add(r3, #2048)       /* acc_tok1 write/base */
}
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq2_k4_done
    r1 = r4
}
{ r4 = ##0x0F0F0F0F; r5 = ##0xA4B0A0D3 }
{ v0 = vsplat(r4);   r4 = ##0x56A38BFB }
{ v1 = vsplat(r5);   r5 = ##0x67BC822D }
{ v2 = vsplat(r4);   r4 = ##0xED744423 }
{ v3 = vsplat(r5);   r5 = ##0xCA260199 }
{ v4 = vsplat(r4);   r4 = ##0xE0A3BAE7 }
{ v5 = vsplat(r5);   r5 = ##0x30541CA5 }
{ v6 = vsplat(r4);   r4 = ##0x6764AA37 }
{ v7 = vsplat(r5);   r8 = #8; r9 = #16 }
{ v8 = vsplat(r4);   r10 = #24; r11 = #4 }
{ loop0(.Lfq2_k4_loop, r1) }
    .falign
.Lfq2_k4_loop:
{ r14 = add(r0, #1920); r2 = r20; r3 = r21 }
{ v9  = vmem(r14+#0); r14 = r22; r15 = r23; r24 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r25 = memw(r17+#0) }
{ v16 = vmem(r2++#1); r26 = memw(r18+#0) }
{ v17 = vmem(r3++#1); r27 = memw(r19+#0) }
{ r1  = memw(r16+#4); r12 = memw(r17+#4) }
{ r13 = memw(r18+#4); r28 = memw(r19+#4) }

    FQ2_K4_ROW_OPT v9, v10, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1
    FQ2_K4_ROW_OPT v10,v9,  v16,v17,v18,v19, v20,v21,v22,v23, 1, 1
    FQ2_K4_ROW_OPT v9, v10, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1
    FQ2_K4_ROW_OPT v10,v9,  v16,v17,v18,v19, v20,v21,v22,v23, 1, 1
    FQ2_K4_ROW_OPT v9, v10, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1
    FQ2_K4_ROW_OPT v10,v9,  v16,v17,v18,v19, v20,v21,v22,v23, 1, 1
    FQ2_K4_ROW_OPT v9, v10, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1
    FQ2_K4_ROW_OPT v10,v9,  v16,v17,v18,v19, v20,v21,v22,v23, 1, 1
    FQ2_K4_ROW_OPT v9, v10, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1
    FQ2_K4_ROW_OPT v10,v9,  v16,v17,v18,v19, v20,v21,v22,v23, 1, 1
    FQ2_K4_ROW_OPT v9, v10, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1
    FQ2_K4_ROW_OPT v10,v9,  v16,v17,v18,v19, v20,v21,v22,v23, 1, 1
    FQ2_K4_ROW_OPT v9, v10, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1
    FQ2_K4_ROW_OPT v10,v9,  v16,v17,v18,v19, v20,v21,v22,v23, 1, 1
    FQ2_K4_ROW_OPT v9, v10, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1
    FQ2_K4_ROW_OPT v10,v9,  v16,v17,v18,v19, v20,v21,v22,v23, 1, 0

    /* Drain row 15 step 1 (v24,v25,v26 -> v20..v23 with cached r1,r12,r13,r28) + store + rewind */
{ v24.w = vadd(v24.w, v25.w); v26 = vand(v26, v0); r16 = add(r16, #16); r17 = add(r17, #16) }
{ v24.w = vadd(v24.w, v26.w); r18 = add(r18, #16); r19 = add(r19, #16) }
{ v20.w += vrmpy(v24.ub, r1.b);  v21.w += vrmpy(v24.ub, r12.b) }
{ v22.w += vrmpy(v24.ub, r13.b); v23.w += vrmpy(v24.ub, r28.b) }
{ vmem(r20+#0) = v20; r20 = add(r20, #-1920) }
{ vmem(r21+#0) = v21; r21 = add(r21, #-1920) }
{ vmem(r22+#0) = v22; r22 = add(r22, #-1920) }
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }:endloop0

.Lfq2_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size fitq2_hvx_fq2_tile32_k4_v81, .-fitq2_hvx_fq2_tile32_k4_v81

/* =========================================================================
 * 5. fq2p5 k=1 (2.50 bpw, V=4, Q3, L=32, kS_c=10, W=20 u32 = 2,560 B/TILE32)
 *    q in [0..45], 0 XOR, 0 B stack frame, 0 spills, all 16 accs resident!
 *    Shift immediates hide 100% FREE inside P1/P2 scalar slots of vmpyie!
 *    17.00 packets / row = 4.25 packets / 128w!
 * ========================================================================= */
.macro FQ2P5_K1_STEP k0, k1, vs_in, cAh_out, pAl, pAh, pB, cB_out, vacc_p, a_p, has_p, nmode, wpa, wcb, imm_sh, imm_shr_next, ld_after, lddst
{
.if \has_p
    \pAl\().w = vadd(\pAl\().w, \pAh\().w)
    \pB       = vand(\pB, v0)
.endif
    \pAh\().w    = vmpyieo(\vs_in\().h, \k0\().h)
    \cB_out\().w = vmpyieo(\vs_in\().h, \k1\().h)
}
{
    \pAh\().w += vmpyie(\vs_in\().w, \k0\().uh)
.if \has_p
    \pAl\().w  = vadd(\pAl\().w, \pB\().w)
.endif
.if \nmode == 1
    \pB\().uw  = vlsr(\wcb\().uw, r9)      /* r9 = shr for THIS step's s_next (loaded in prev P2!) */
    r8 = #\imm_sh                          /* r8 = sh for THIS step's P3 vaslacc! */
.elseif \nmode == 2
    \lddst = vmem(r0++#1)
.endif
}
{
    \cB_out\().w  += vmpyie(\vs_in\().w, \k1\().uh)
    \cAh_out\().uw = vlsr(\pAh\().uw, r11)
    \pAh           = vand(\pAh, v0)
.if \imm_shr_next != 0
    r9 = #\imm_shr_next                    /* preload r9 for NEXT step's P1 vlsr! */
.endif
}
{
.if \has_p
    \vacc_p\().w += vrmpy(\pAl\().ub, \a_p\().b)
.endif
    \cAh_out      = vand(\cAh_out, v0)
.if \nmode == 1
    \pB\().w     += vasl(\wpa\().w, r8)
.endif
}
.if \ld_after
{
    \lddst = vmem(r0++#1)
}
.endif
.endm

    .p2align 5
    .globl fitq2_hvx_fq2p5_tile32_k1_v81
    .type  fitq2_hvx_fq2p5_tile32_k1_v81, @function
fitq2_hvx_fq2p5_tile32_k1_v81:
{ r4 = ##0x0F0F0F0F; v16 = #0; v17 = #0 }
{ r5 = ##0xA4B0A0D3; v0 = vsplat(r4); v18 = #0 }
{ r6 = ##0x56A38BFB; v1 = vsplat(r5); v19 = #0 }
{ r7 = ##0x67BC822D; v2 = vsplat(r6); v20 = #0 }
{ r8 = ##0xED744423; v3 = vsplat(r7); v21 = #0 }
{ r9 = ##0xCA260199; v4 = vsplat(r8); v22 = #0 }
{ r10 = ##0xE0A3BAE7; v5 = vsplat(r9); v23 = #0 }
{ r11 = ##0x30541CA5; v6 = vsplat(r10); v24 = #0 }
{ r12 = ##0x6764AA37; v7 = vsplat(r11); v25 = #0 }
{ v8 = vsplat(r12); v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r11 = #4 }
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lfq2p5_k1_store
}
{
    loop0(.Lfq2p5_k1_loop, r3)
}
    .falign
.Lfq2p5_k1_loop:
{ r14 = add(r0, #2432); r4 = memw(r1+#0); r5 = memw(r1+#4) }
{ v9  = vmem(r14+#0);   r6 = memw(r1+#8) }
{ v10 = vmem(r0++#1);   r7 = memw(r1+#12); r1 = add(r1, #16); r8 = #10 }
{ r9 = #22 }
{ v15.uw = vlsr(v10.uw, r9); r9 = #12 }
{ v15.w += vasl(v9.w, r8) }

/* 4-row periodic group (rows 4g+0..4g+3, 16 steps = 5 words loaded).
 * Enters with (wa, wb) = (w[5g-1], w[5g]), s0 = (wa<<10)|(wb>>22) ready in rS,
 * r9 = #12 (shr for step 4g+0's s1).
 * Because 16 steps % 5 == 1, the 5-reg tuple rotates by 1 each group!
 * We define a 1-group macro taking the 5-reg tuple (rS, rA, rB, rC, rD):
 *   entry: vs_in=rS, pAl=rA, pAh=rB, pB=rC, free=rD.
 *   after 1 step: new (rS,rA,rB,rC,rD) = (rC, rB, rS, rD, rA) -> period 5!
 *   Let's apply the exact rotation explicitly across all 16 steps of the group! */
.macro FQ2P5_K1_GRP wa, wb, vr0, vr1, vr2, vr3, r0_p, r1_p, r2_p, r3_p, r4_p, is_first, is_last, vprev_g
    /* Row 4g+0 (sw=3): p0=(wa<<10|wb>>22), p1=(wa<<20|wb>>12), p2=(wa<<30|wb>>2), ld wa, p3=(wb<<8|wa>>24) */
    /* s0 (r0_p): build s1=(wa<<20|wb>>12) in r3_p, preload r9=#2 (for s2) */
    FQ2P5_K1_STEP v1,v5, \r0_p,\r0_p, \r1_p,\r2_p,\r3_p,\r4_p, \vprev_g,r7, \is_first, 1, \wa,\wb, 20, 2,  0, \wa
    /* s1 (r3_p): build s2=(wa<<30|wb>>2) in r4_p, preload r9=#24 (for s3), then ld wa = w[5g+1]! */
    FQ2P5_K1_STEP v2,v6, \r3_p,\r3_p, \r2_p,\r0_p,\r4_p,\r1_p, \vr0,r4, 1, 1, \wa,\wb, 30, 24, 1, \wa
    /* s2 (r4_p): build s3=(wb<<8|wa>>24) in r1_p, preload r9=#14 (for row+1 s0) */
    FQ2P5_K1_STEP v3,v7, \r4_p,\r4_p, \r0_p,\r3_p,\r1_p,\r2_p, \vr0,r5, 1, 1, \wb,\wa,  8, 14, 0, \wa
    /* s3 (r1_p): build r+1 s0=(wb<<18|wa>>14) in r2_p, preload r9=#4 (for r+1 s1) */
    FQ2P5_K1_STEP v4,v8, \r1_p,\r1_p, \r3_p,\r4_p,\r2_p,\r0_p, \vr0,r6, 1, 1, \wb,\wa, 18,  4, 0, \wa

    /* Row 4g+1 (sw=2): cur=(wb, wa) = (w[5g], w[5g+1]) */
    /* s0 (r2_p): build s1=(wb<<28|wa>>4) in r0_p, preload r9=#26, then ld wb = w[5g+2]! */
    FQ2P5_K1_STEP v1,v5, \r2_p,\r2_p, \r4_p,\r1_p,\r0_p,\r3_p, \vr0,r7, 1, 1, \wb,\wa, 28, 26, 1, \wb
    /* s1 (r0_p): build s2=(wa<<6|wb>>26) in r3_p, preload r9=#16 */
    FQ2P5_K1_STEP v2,v6, \r0_p,\r0_p, \r1_p,\r2_p,\r3_p,\r4_p, \vr1,r4, 1, 1, \wa,\wb,  6, 16, 0, \wb
    /* s2 (r3_p): build s3=(wa<<16|wb>>16) in r4_p, preload r9=#6 */
    FQ2P5_K1_STEP v3,v7, \r3_p,\r3_p, \r2_p,\r0_p,\r4_p,\r1_p, \vr1,r5, 1, 1, \wa,\wb, 16,  6, 0, \wb
    /* s3 (r4_p): build r+2 s0=(wa<<26|wb>>6) in r1_p, preload r9=#28, then ld wa = w[5g+3]! */
    FQ2P5_K1_STEP v4,v8, \r4_p,\r4_p, \r0_p,\r3_p,\r1_p,\r2_p, \vr1,r6, 1, 1, \wa,\wb, 26, 28, 1, \wa

    /* Row 4g+2 (sw=1): cur=(wb, wa) = (w[5g+2], w[5g+3]) */
    /* s0 (r1_p): build s1=(wb<<4|wa>>28) in r2_p, preload r9=#18 */
    FQ2P5_K1_STEP v1,v5, \r1_p,\r1_p, \r3_p,\r4_p,\r2_p,\r0_p, \vr1,r7, 1, 1, \wb,\wa,  4, 18, 0, \wb
    /* s1 (r2_p): build s2=(wb<<14|wa>>18) in r0_p, preload r9=#8 */
    FQ2P5_K1_STEP v2,v6, \r2_p,\r2_p, \r4_p,\r1_p,\r0_p,\r3_p, \vr2,r4, 1, 1, \wb,\wa, 14,  8, 0, \wb
    /* s2 (r0_p): build s3=(wb<<24|wa>>8) in r3_p, preload r9=#30, then ld wb = w[5g+4]! */
    FQ2P5_K1_STEP v3,v7, \r0_p,\r0_p, \r1_p,\r2_p,\r3_p,\r4_p, \vr2,r5, 1, 1, \wb,\wa, 24, 30, 1, \wb
    /* s3 (r3_p): build r+3 s0=(wa<<2|wb>>30) in r4_p, preload r9=#20 */
    FQ2P5_K1_STEP v4,v8, \r3_p,\r3_p, \r2_p,\r0_p,\r4_p,\r1_p, \vr2,r6, 1, 1, \wa,\wb,  2, 20, 0, \wb

    /* Row 4g+3 (sw=4): cur=(wa, wb) = (w[5g+3], w[5g+4]) */
    /* s0 (r4_p): build s1=(wa<<12|wb>>20) in r1_p, preload r9=#10 */
    FQ2P5_K1_STEP v1,v5, \r4_p,\r4_p, \r0_p,\r3_p,\r1_p,\r2_p, \vr2,r7, 1, 1, \wa,\wb, 12, 10, 0, \wa
    /* s1 (r1_p): build s2=(wa<<22|wb>>10) in r2_p, preload r9=#0 */
    FQ2P5_K1_STEP v2,v6, \r1_p,\r1_p, \r3_p,\r4_p,\r2_p,\r0_p, \vr3,r4, 1, 1, \wa,\wb, 22,  0, 0, \wa
    /* s2 (r2_p): s3 = wb directly (0 shifts! nmode=2 loads wa = w[5g+5] free in P1 if !is_last!), preload r9=#22 */
.if \is_last == 0
    FQ2P5_K1_STEP v3,v7, \r2_p,\r2_p, \r4_p,\r1_p,\r0_p,\r3_p, \vr3,r5, 1, 2, \wa,\wb,  0, 22, 0, \wa
    /* s3 (wb): cAh_out=r0_p (unused by s2!), build next grp s0=(wb<<10|wa>>22) in r3_p, preload r9=#12 */
    FQ2P5_K1_STEP v4,v8, \wb,  \r0_p, \r1_p,\r2_p,\r3_p,\r4_p, \vr3,r6, 1, 1, \wb,\wa, 10, 12, 0, \wa
.else
    FQ2P5_K1_STEP v3,v7, \r2_p,\r2_p, \r4_p,\r1_p,\r0_p,\r3_p, \vr3,r5, 1, 0, \wa,\wb,  0,  0, 0, \wa
    FQ2P5_K1_STEP v4,v8, \wb,  \r0_p, \r1_p,\r2_p,\r3_p,\r4_p, \vr3,r6, 1, 0, \wb,\wa,  0,  0, 0, \wa
.endif
    /* Exit tuple: vs_in=r3_p, pAl=r2_p, pAh=r0_p, pB=r4_p, free=r1_p; words swapped (wb, wa)! */
.endm

    FQ2P5_K1_GRP v9, v10, v16,v17,v18,v19, v15,v11,v12,v13,v14, 0, 0, v16
    FQ2P5_K1_GRP v10,v9,  v20,v21,v22,v23, v13,v12,v15,v14,v11, 1, 0, v19
    FQ2P5_K1_GRP v9, v10, v24,v25,v26,v27, v14,v15,v13,v11,v12, 1, 0, v23
    FQ2P5_K1_GRP v10,v9,  v28,v29,v30,v31, v11,v13,v14,v12,v15, 1, 1, v27
    /* Drain row 15 step 3: pAl=v14, pAh=v11, pB=v15 -> v31 with r7 (a3) */
{ v14.w = vadd(v14.w, v11.w); v15 = vand(v15, v0) }
{ v14.w = vadd(v14.w, v15.w) }
{ v31.w += vrmpy(v14.ub, r7.b) }:endloop0

.Lfq2p5_k1_store:
{ vmem(r2++#1) = v16 }
{ vmem(r2++#1) = v17 }
{ vmem(r2++#1) = v18 }
{ vmem(r2++#1) = v19 }
{ vmem(r2++#1) = v20 }
{ vmem(r2++#1) = v21 }
{ vmem(r2++#1) = v22 }
{ vmem(r2++#1) = v23 }
{ vmem(r2++#1) = v24 }
{ vmem(r2++#1) = v25 }
{ vmem(r2++#1) = v26 }
{ vmem(r2++#1) = v27 }
{ vmem(r2++#1) = v28 }
{ vmem(r2++#1) = v29 }
{ vmem(r2++#1) = v30 }
{ vmem(r2++#1) = v31; jumpr r31 }
    .size fitq2_hvx_fq2p5_tile32_k1_v81, .-fitq2_hvx_fq2p5_tile32_k1_v81

/* =========================================================================
 * 6. fq3 (3.00 bpw, V=4, Q2+1f, L=32, kS_c=8, f_bits=1, delta=8, W=24 u32)
 *    16 coarse + 8 fine = 3,072 B/TILE32 (same DDR bytes as FITQ 1.0 t3!),
 *    q in [0..38], 0 XOR, ONLY 1 mul / 4 weights = 0.25 mul/wt!
 *
 *    k=1 kernel: 0 B stack frame, 0 spills, all 16 accs (v16..v31) resident,
 *    2-mask planar fine unpack (v5=0x01010101 <<3, v6=0x02020202 <<2, fw>>=2),
 *    13.00 packets / row = 3.25 packets / 128w!
 * ========================================================================= */
.macro FQ3_K1_STEP k0, vs_in, sn_out, pAl, pAh, pf, p2q, vacc_p2, a_p2, has_p2, has_p1, r_fsh_p1, vm_cur, nmode, wpa, wcb, rsh, rshr, lddst, do_fw_shr
{
    \p2q\().w = vmpyieo(\vs_in\().h, \k0\().h)
.if \has_p2
    \vacc_p2\().w += vrmpy(\p2q\().ub, \a_p2\().b)
.endif
.if \has_p1
    \pAh = vand(\pAh, v4)
.endif
.if \nmode == 1
    \sn_out\().uw = vlsr(\wcb\().uw, \rshr)
.elseif \nmode == 2
    \lddst = vmem(r0++#1)
.endif
}
{
    \p2q\().w += vmpyie(\vs_in\().w, \k0\().uh)
.if \has_p1
    \pAl\().w = vadd(\pAl\().w, \pAh\().w)
.endif
.if \nmode == 1
    \sn_out\().w += vasl(\wpa\().w, \rsh)
.elseif \do_fw_shr
    v11.uw = vlsr(v11.uw, r13)
.endif
}
{
.if \has_p1
    \pAl\().w += vasl(\pf\().w, \r_fsh_p1)
.endif
    \pAh\().uw = vlsr(\p2q\().uw, r11)
    \p2q       = vand(\p2q, v4)
    \pf        = vand(v11, \vm_cur)
}
.endm

/* 1 row of fq3 k=1 (4 steps in chronological order 0,1,2,3 -> 13 packets/row).
 * Enters with s0 ready in v7, pAl=v12, pAh=v13, pf=v14, p2q=v15, fw ready in v11!
 * For even row (is_odd=0): ends with fw >>= 2 (prepping bits 4..5 for odd row).
 * For odd  row (is_odd=1): ends with fw = vmem(r14++#1) (if do_ld_f=1). */
.macro FQ3_K1_ROW wp, wc, vprev, vcur, has_p, is_odd, do_ld_c, do_ld_f
    /* Step 0 (s0=v7): MAC prev s2 (r6), finish prev s3 (r13=#2), cur fine v5 (bit 0), build s1 in v8 */
    FQ3_K1_STEP v0, v7, v8, v12,v13,v14,v15, \vprev,r6, \has_p, \has_p, r13, v5, 1, \wp,\wc, r9, r9,  \wp, 0
    /* Step 1 (s1=v8): MAC prev s3 (r7), finish cur s0 (r12=#3), cur fine v6 (bit 1), build s2 in v7 */
    FQ3_K1_STEP v1, v8, v7, v15,v13,v14,v12, \vprev,r7, \has_p, 1,      r12, v6, 1, \wp,\wc, r10,r8,  \wp, 0
    /* Step 2 (s2=v7): MAC cur s0 (r4), finish cur s1 (r13=#2), ld next wp in P0, fw>>=2 in P1, cur fine v5 (bit 2) */
.if \do_ld_c
    FQ3_K1_STEP v2, v7, v8, v12,v13,v14,v15, \vcur, r4, 1,      1,      r13, v5, 2, \wp,\wc, r8, r10, \wp, 1
.else
    FQ3_K1_STEP v2, v7, v8, v12,v13,v14,v15, \vcur, r4, 1,      1,      r13, v5, 0, \wp,\wc, r8, r10, \wp, 1
.endif
    /* Step 3 (s3=wc): MAC cur s1 (r5), finish cur s2 (r12=#3), cur fine v6 (bit 3), build next s0=(wc<<8|wp_new>>24) in v7 */
.if \do_ld_c
    FQ3_K1_STEP v3, \wc, v7, v15,v13,v14,v12, \vcur, r5, 1,     1,      r12, v6, 1, \wc,\wp, r8, r10, \wp, 0
.else
    FQ3_K1_STEP v3, \wc, v7, v15,v13,v14,v12, \vcur, r5, 1,     1,      r12, v6, 0, \wc,\wp, r8, r10, \wp, 0
.endif
    /* Advance fine state for next row: +1 packet -> 13 pkts/row total! */
.if \is_odd == 0
{ v11.uw = vlsr(v11.uw, r13) }
.elseif \do_ld_f
{ v11 = vmem(r14++#1) }
.endif
.endm

    .p2align 5
    .globl fitq2_hvx_fq3_tile32_k1_v81
    .type  fitq2_hvx_fq3_tile32_k1_v81, @function
fitq2_hvx_fq3_tile32_k1_v81:
{ r4 = ##0xA4B0A0D3; v16 = #0; v17 = #0 }
{ r5 = ##0x56A38BFB; v0 = vsplat(r4); v18 = #0 }
{ r6 = ##0x67BC822D; v1 = vsplat(r5); v19 = #0 }
{ r7 = ##0xED744423; v2 = vsplat(r6); v20 = #0 }
{ r8 = ##0x0F0F0F0F; v3 = vsplat(r7); v21 = #0 }
{ r9 = ##0x01010101; v4 = vsplat(r8); v22 = #0 }
{ r10 = ##0x02020202; v5 = vsplat(r9); v23 = #0 }
{ v6 = vsplat(r10); v24 = #0; v25 = #0; v26 = #0 }
{ v27 = #0; v28 = #0; v29 = #0; v30 = #0 }
{ v31 = #0; r8 = #8; r9 = #16; r10 = #24 }
{ r11 = #4; r12 = #3; r13 = #2 }
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lfq3_k1_store
}
{
    loop0(.Lfq3_k1_loop, r3)
}
    .falign
.Lfq3_k1_loop:
{ r15 = add(r0, #1920); r14 = add(r0, #2048); r4 = memw(r1+#0); r5 = memw(r1+#4) }
{ v9  = vmem(r15+#0);   r6 = memw(r1+#8) }
{ v10 = vmem(r0++#1);   r7 = memw(r1+#12); r1 = add(r1, #16) }
{ v11 = vmem(r14++#1);  v7.uw = vlsr(v10.uw, r10) }
{ v7.w += vasl(v9.w, r8) }

    FQ3_K1_ROW v9, v10, v16, v16, 0, 0, 1, 1
    FQ3_K1_ROW v10,v9,  v16, v17, 1, 1, 1, 1
    FQ3_K1_ROW v9, v10, v17, v18, 1, 0, 1, 1
    FQ3_K1_ROW v10,v9,  v18, v19, 1, 1, 1, 1
    FQ3_K1_ROW v9, v10, v19, v20, 1, 0, 1, 1
    FQ3_K1_ROW v10,v9,  v20, v21, 1, 1, 1, 1
    FQ3_K1_ROW v9, v10, v21, v22, 1, 0, 1, 1
    FQ3_K1_ROW v10,v9,  v22, v23, 1, 1, 1, 1
    FQ3_K1_ROW v9, v10, v23, v24, 1, 0, 1, 1
    FQ3_K1_ROW v10,v9,  v24, v25, 1, 1, 1, 1
    FQ3_K1_ROW v9, v10, v25, v26, 1, 0, 1, 1
    FQ3_K1_ROW v10,v9,  v26, v27, 1, 1, 1, 1
    FQ3_K1_ROW v9, v10, v27, v28, 1, 0, 1, 1
    FQ3_K1_ROW v10,v9,  v28, v29, 1, 1, 1, 1
    FQ3_K1_ROW v9, v10, v29, v30, 1, 0, 1, 1
    FQ3_K1_ROW v10,v9,  v30, v31, 1, 1, 0, 0
    /* Drain final 2 steps of row 15: p2q=v15 (row15 s2 ready!), pAl=v12, pAh=v13, pf=v14 (row15 s3!) */
{
    v31.w += vrmpy(v15.ub, r6.b)
    v13 = vand(v13, v4)
    r0  = r14                  /* advance r0 past 8 fine words to next k-tile! */
}
{ v12.w = vadd(v12.w, v13.w) }
{ v12.w += vasl(v14.w, r13) }
{ v31.w += vrmpy(v12.ub, r7.b) }:endloop0

.Lfq3_k1_store:
{ vmem(r2++#1) = v16 }
{ vmem(r2++#1) = v17 }
{ vmem(r2++#1) = v18 }
{ vmem(r2++#1) = v19 }
{ vmem(r2++#1) = v20 }
{ vmem(r2++#1) = v21 }
{ vmem(r2++#1) = v22 }
{ vmem(r2++#1) = v23 }
{ vmem(r2++#1) = v24 }
{ vmem(r2++#1) = v25 }
{ vmem(r2++#1) = v26 }
{ vmem(r2++#1) = v27 }
{ vmem(r2++#1) = v28 }
{ vmem(r2++#1) = v29 }
{ vmem(r2++#1) = v30 }
{ vmem(r2++#1) = v31; jumpr r31 }
    .size fitq2_hvx_fq3_tile32_k1_v81, .-fitq2_hvx_fq3_tile32_k1_v81

/* =========================================================================
 * 7. fq3 k=4 (3.00 bpw, V=4, Q2+1f, kS_c=8, f_bits=1, delta=8, W=24)
 *    Paired-row 2-row lockstep 4-token GEMV (natural 1 fine word = 2 rows!).
 *    34 packets / 2 rows = 17.00 packets / row = 1.0625 pkts/128w-MAC
 *    (beats shipped FITQ 1.0 t3_k4's 17.50 pkts/row = 1.094 pkts/128w-MAC!).
 *    Regs: v0..v3=K0[0..3], v4=0x0F0F0F0F, v5..v8=0x01,0x02,0x04,0x08,
 *          v9,v10=(wp,wc), v11=fw, v12..v15=temps,
 *          v16..v19=even accs, v20..v23=odd accs,
 *          v24..v27=even q0..q3, v28..v31=odd q0..q3.
 *          r16..r19=a_tok0..3, r20..r23=acc_w0..3, r2,r3,r14,r15=acc_r0..3,
 *          r24..r27=cached a0..3[0], r1,r12,r13,r28=cached a0..3[1].
 *          Scalar shifts: r8=#8, r9=#16, r10=#24, r11=#4 (fine shifts loaded
 *          or fixed: use 2-mask v5=0x01 (<<3), v6=0x02 (<<2) + fw>>=2 so only
 *          2 shift regs needed? Wait: r4..r7 hold a[2]/a[3] transiently, and
 *          during decode P0..P19 r4,r5,r6 are free -> put r4=#3, r5=#2, r6=#1?
 *          Even cleaner: use 4-mask v5..v8 with fixed r4..r7 reloaded ONLY
 *          when needed, OR save fine ptr in r29? NO! 0 inner spills!
 *          Look: r0=coarse ptr; fine ptr is ALWAYS r0 + offset? Wait: coarse ptr
 *          advances +128/row while fine ptr advances +128/2rows.
 *          Even simpler: use r12/r13? No, r1,r12,r13,r28 cache a[1].
 *          Put fine ptr in r30? Never touch r30!
 *          Put fine ptr in r28 and load a3[1] from memw(r19+#4) once per 2 rows!
 *          AND put #3,#2,#1 in r8..r11? No, r8=#8,r9=#16,r10=#24,r11=#4 ->
 *          use 1-mask v5=0x08080808? No, use 2-mask v5=0x01,v6=0x02 with
 *          fw>>=2 (only needs #3 and #2! Load r7=#3, r6=#2 once in P0, free!).
 *          Wait: checking exact free scalar regs in paired 2-row:
 *          In Half 0 & Half 1 (first 20 packets), r4..r7 hold a0..3[3] for prev
 *          q3 vrmpy (consumed in P0..P11!). Then we need fine shifts ONLY in
 *          P16..P33! Look: P22..P33 don't need r8, r9, r10 (#8,#16,#24) at all!
 *          No — keep r8=#8, r9=#16, r10=#24, r11=#4 PERMANENT, and use
 *          4-mask (v5=0x01, v6=0x02, v7=0x04, v8=0x08) with r4=#3, r5=#2, r6=#1
 *          loaded in 1 packet? Wait: in Half 0 & Half 1 we compute Q2 ONLY
 *          (only needs r11=#4!), and add ALL 8 fine terms in P20..P33 using
 *          r8=#3, r9=#2, r10=#1 (then restore r8=#8, r9=#16, r10=#24 in P32..P33
 *          for FREE inside scalar slots!!)!
 *          CHECK THAT: r8, r9, r10 are ONLY used in Half 0 & Half 1 (window
 *          extracts) and COMPLETELY UNUSED in P20..P33 (dual-vrmpy)!
 *          Zero extra registers, 4-mask (only ONE fw>>=4 per 2 rows!), 0 spills!
 * ========================================================================= */
.macro FQ3_K4_2ROW wp, wc, has_prev, do_ld_c
    /* --- Half 0: Even row (2p) -> v24=q3, v25=q0, v26=q1, v27=q2; finish prev even q2 (v27) --- */
{
    v24.w = vmpyieo(\wc\().h, v3.h)            /* even A3 hi */
.if \has_prev
    v16.w += vrmpy(v27.ub, r4.b)               /* prev even q2 tok0 */
.endif
    v12.uw = vlsr(\wc\().uw, r10)              /* wc >> 24 */
    v13.uw = vlsr(\wc\().uw, r9)               /* wc >> 16 */
}
{
    v24.w += vmpyie(\wc\().w, v3.uh)           /* even A3 */
    v12.w += vasl(\wp\().w, r8)                /* even s0 */
    v13.w += vasl(\wp\().w, r9)                /* even s1 */
.if \has_prev
    r5 = memw(r17+#8)                          /* a1[2] for prev q2 */
.endif
}
{
    v25.w = vmpyieo(v12.h, v0.h)               /* even A0 hi */
.if \has_prev
    v17.w += vrmpy(v27.ub, r5.b)               /* prev even q2 tok1 */
.endif
    v14.uw = vlsr(\wc\().uw, r8)               /* wc >> 8 */
    v11    = vmem(r28++#1)                     /* load fine word wf[p] for BOTH rows! */
}
{
    v25.w += vmpyie(v12.w, v0.uh)              /* even A0 */
    v14.w += vasl(\wp\().w, r10)               /* even s2 */
    v15.uw = vlsr(v24.uw, r11)                 /* even A3 >> 4 */
.if \has_prev
    r6 = memw(r18+#8)                          /* a2[2] for prev q2 */
.endif
}
{
    v26.w = vmpyieo(v13.h, v1.h)               /* even A1 hi */
.if \has_prev
    v18.w += vrmpy(v27.ub, r6.b)               /* prev even q2 tok2 */
.endif
    v24 = vand(v24, v4)                        /* even A3_lo */
    v15 = vand(v15, v4)                        /* even A3_hi */
}
{
    v26.w += vmpyie(v13.w, v1.uh)              /* even A1 */
    v24.w = vadd(v24.w, v15.w)                 /* even c3! */
    \wp = vmem(r0++#1)                         /* load words[2p+1] */
.if \has_prev
    r7 = memw(r19+#8)                          /* a3[2] for prev q2 */
.endif
}
{
    v27.w = vmpyieo(v14.h, v2.h)               /* even A2 hi (reads OLD v27 before write!) */
.if \has_prev
    v19.w += vrmpy(v27.ub, r7.b)               /* prev even q2 tok3 */
.endif
    v15.uw = vlsr(v25.uw, r11)                 /* even A0 >> 4 */
    v25    = vand(v25, v4)                     /* even A0_lo */
}
{
    v27.w += vmpyie(v14.w, v2.uh)              /* even A2 */
    v15 = vand(v15, v4)                        /* even A0_hi */
.if \has_prev
    vmem(r20++#1) = v16                        /* store prev even tok0 */
.endif
}
    /* --- Half 1: Odd row (2p+1) -> v28=q3, v29=q0, v30=q1, v31=q2; finish prev odd q2 (v31) --- */
{
    v28.w = vmpyieo(\wp\().h, v3.h)            /* odd A3 hi */
.if \has_prev
    v20.w += vrmpy(v31.ub, r4.b)               /* prev odd q2 tok0 */
.endif
    v12.uw = vlsr(\wp\().uw, r10)
    v13.uw = vlsr(\wp\().uw, r9)
}
{
    v28.w += vmpyie(\wp\().w, v3.uh)           /* odd A3 */
    v12.w += vasl(\wc\().w, r8)                /* odd s0 */
    v13.w += vasl(\wc\().w, r9)                /* odd s1 */
    r4 = memw(r16+#12)                         /* shared a0[3] for BOTH even & odd q3! */
}
{
    v29.w = vmpyieo(v12.h, v0.h)               /* odd A0 hi */
.if \has_prev
    v21.w += vrmpy(v31.ub, r5.b)               /* prev odd q2 tok1 */
.endif
    v25.w = vadd(v25.w, v15.w)                 /* even c0! */
    v14.uw = vlsr(\wp\().uw, r8)
}
{
    v29.w += vmpyie(v12.w, v0.uh)              /* odd A0 */
    v14.w += vasl(\wc\().w, r10)               /* odd s2 */
.if \has_prev
    vmem(r21++#1) = v17                        /* store prev even tok1 */
.endif
    r5 = memw(r17+#12)                         /* shared a1[3] */
}
{
    v30.w = vmpyieo(v13.h, v1.h)               /* odd A1 hi */
.if \has_prev
    v22.w += vrmpy(v31.ub, r6.b)               /* prev odd q2 tok2 */
.endif
    v15.uw = vlsr(v26.uw, r11)                 /* even A1 >> 4 */
    v26    = vand(v26, v4)                     /* even A1_lo */
}
{
    v30.w += vmpyie(v13.w, v1.uh)              /* odd A1 */
    v15 = vand(v15, v4)                        /* even A1_hi */
.if \has_prev
    vmem(r22++#1) = v18                        /* store prev even tok2 */
.endif
    r6 = memw(r18+#12)                         /* shared a2[3] */
}
{
    v31.w = vmpyieo(v14.h, v2.h)               /* odd A2 hi (reads OLD v31 before write!) */
.if \has_prev
    v23.w += vrmpy(v31.ub, r7.b)               /* prev odd q2 tok3 */
.endif
    v26.w = vadd(v26.w, v15.w)                 /* even c1! */
    v12   = vand(v11, v5)                      /* even f0 */
}
{
    v31.w += vmpyie(v14.w, v2.uh)              /* odd A2 */
    v13   = vand(v11, v6)                      /* even f1 */
.if \has_prev
    vmem(r23++#1) = v19                        /* store prev even tok3 */
.endif
    r8 = #3                                    /* switch r8,r9,r10 -> fine shifts 3,2,1! */
}
    /* --- Finish even & odd Q2+1f + 12 dual-vrmpy (q3, q0, q1 for BOTH even & odd)! --- */
{
    v25.w += vasl(v12.w, r8)                   /* even q0 READY! */
    v15.uw = vlsr(v27.uw, r11)                 /* even A2 >> 4 */
    v27    = vand(v27, v4)                     /* even A2_lo */
    r9 = #2
}
{
    v26.w += vasl(v13.w, r9)                   /* even q1 READY! */
    v15    = vand(v15, v4)                     /* even A2_hi */
    v12    = vand(v11, v7)                     /* even f2 */
    r10 = #1
}
{
    v27.w  = vadd(v27.w, v15.w)                /* even c2 */
    v13    = vand(v11, v8)                     /* even f3 (no shift!) */
    v11.uw = vlsr(v11.uw, r11)                 /* fw >>= 4 for ODD row! */
    v16    = vmem(r2++#1)                      /* load cur even tok0 */
}
{
    v27.w += vasl(v12.w, r10)                  /* even q2 READY for next P0! */
    v24.w  = vadd(v24.w, v13.w)                /* even q3 READY! */
    v15.uw = vlsr(v28.uw, r11)                 /* odd A3 >> 4 */
    v17    = vmem(r3++#1)                      /* load cur even tok1 */
}
{
    v16.w += vrmpy(v24.ub, r4.b)               /* even q3 tok0 */
    v17.w += vrmpy(v24.ub, r5.b)               /* even q3 tok1 */
    v28    = vand(v28, v4)                     /* odd A3_lo */
.if \has_prev
    vmem(r20++#1) = v20                        /* store prev odd tok0 */
.endif
}
{
    v16.w += vrmpy(v25.ub, r24.b)              /* even q0 tok0 */
    v17.w += vrmpy(v25.ub, r25.b)              /* even q0 tok1 */
    v18    = vmem(r14++#1)                     /* load cur even tok2 */
.if \has_prev
    vmem(r21++#1) = v21                        /* store prev odd tok1 */
.endif
}
{
    v18.w += vrmpy(v24.ub, r6.b)               /* even q3 tok2 */
    v19    = vmem(r15++#1)                     /* load cur even tok3 */
    v15    = vand(v15, v4)                     /* odd A3_hi */
    r7     = memw(r19+#12)                     /* shared a3[3] */
}
{
    v19.w += vrmpy(v24.ub, r7.b)               /* even q3 tok3 */
    v18.w += vrmpy(v25.ub, r26.b)              /* even q0 tok2 */
    v28.w  = vadd(v28.w, v15.w)                /* odd c3 */
.if \has_prev
    vmem(r22++#1) = v22                        /* store prev odd tok2 */
.endif
}
{
    v19.w += vrmpy(v25.ub, r27.b)              /* even q0 tok3 */
    v13    = vand(v11, v8)                     /* odd f3 */
    v20    = vmem(r2++#1)                      /* load cur odd tok0 */
.if \has_prev
    vmem(r23++#1) = v23                        /* store prev odd tok3 */
.endif
}
{
    v16.w += vrmpy(v26.ub, r1.b)               /* even q1 tok0 */
    v17.w += vrmpy(v26.ub, r12.b)              /* even q1 tok1 */
    v28.w  = vadd(v28.w, v13.w)                /* odd q3 READY! */
    v21    = vmem(r3++#1)                      /* load cur odd tok1 */
}
{
    v20.w += vrmpy(v28.ub, r4.b)               /* odd q3 tok0 */
    v21.w += vrmpy(v28.ub, r5.b)               /* odd q3 tok1 */
    v15.uw = vlsr(v29.uw, r11)                 /* odd A0 >> 4 */
    v22    = vmem(r14++#1)                     /* load cur odd tok2 */
}
{
    v22.w += vrmpy(v28.ub, r6.b)               /* odd q3 tok2 */
    v23    = vmem(r15++#1)                     /* load cur odd tok3 */
    v29    = vand(v29, v4)                     /* odd A0_lo */
    v12    = vand(v11, v5)                     /* odd f0 */
}
{
    v23.w += vrmpy(v28.ub, r7.b)               /* odd q3 tok3 */
    v18.w += vrmpy(v26.ub, r13.b)              /* even q1 tok2 */
    v15    = vand(v15, v4)                     /* odd A0_hi */
    r7     = memw(r19+#4)                      /* shared a3[1] (reads OLD r7 in vrmpy!) */
}
{
    v19.w += vrmpy(v26.ub, r7.b)               /* even q1 tok3 */
    v29.w  = vadd(v29.w, v15.w)                /* odd c0 */
    v15.uw = vlsr(v30.uw, r11)                 /* odd A1 >> 4 */
    v30    = vand(v30, v4)                     /* odd A1_lo */
}
{
    v29.w += vasl(v12.w, r8)                   /* odd q0 READY! */
    v15    = vand(v15, v4)                     /* odd A1_hi */
    v12    = vand(v11, v6)                     /* odd f1 */
    v13    = vand(v11, v7)                     /* odd f2 */
}
{
    v20.w += vrmpy(v29.ub, r24.b)              /* odd q0 tok0 */
    v21.w += vrmpy(v29.ub, r25.b)              /* odd q0 tok1 */
    v30.w  = vadd(v30.w, v15.w)                /* odd c1 */
    v15.uw = vlsr(v31.uw, r11)                 /* odd A2 >> 4 */
}
{
    v22.w += vrmpy(v29.ub, r26.b)              /* odd q0 tok2 */
    v23.w += vrmpy(v29.ub, r27.b)              /* odd q0 tok3 */
    v30.w += vasl(v12.w, r9)                   /* odd q1 READY! */
    v31    = vand(v31, v4)                     /* odd A2_lo */
}
{
    v20.w += vrmpy(v30.ub, r1.b)               /* odd q1 tok0 */
    v21.w += vrmpy(v30.ub, r12.b)              /* odd q1 tok1 */
    v15    = vand(v15, v4)                     /* odd A2_hi */
    r8     = #8                                /* restore r8=#8 */
}
{
    v22.w += vrmpy(v30.ub, r13.b)              /* odd q1 tok2 */
    v23.w += vrmpy(v30.ub, r7.b)               /* odd q1 tok3 */
    v31.w  = vadd(v31.w, v15.w)                /* odd c2 */
    r9     = #16                               /* restore r9=#16 */
}
{
    v31.w += vasl(v13.w, r10)                  /* odd q2 READY for next P8! */
    r4     = memw(r16+#8)                      /* a0[2] for next P0! */
.if \do_ld_c
    \wc    = vmem(r0++#1)                      /* words[2p+2] */
.endif
    r10    = #24                               /* restore r10=#24 (after vasl reads old r10!) */
}
.endm

    .p2align 5
    .globl fitq2_hvx_fq3_tile32_k4_v81
    .type  fitq2_hvx_fq3_tile32_k4_v81, @function
fitq2_hvx_fq3_tile32_k4_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq3_k4_zero, #64) }
    .falign
.Lfq3_k4_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 write/base */
    r21 = add(r3, #2048)       /* acc_tok1 write/base */
}
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq3_k4_done
    r1 = r4
}
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D }
{ v1 = vsplat(r5);   r5 = ##0xED744423 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F }
{ v3 = vsplat(r5);   r5 = ##0x01010101 }
{ v4 = vsplat(r4);   r4 = ##0x02020202 }
{ v5 = vsplat(r5);   r5 = ##0x04040404 }
{ v6 = vsplat(r4);   r4 = ##0x08080808 }
{ v7 = vsplat(r5);   r8 = #8; r9 = #16 }
{ v8 = vsplat(r4);   r10 = #24; r11 = #4 }
{ loop0(.Lfq3_k4_loop, r1) }
    .falign
.Lfq3_k4_loop:
{ r14 = add(r0, #1920); r28 = add(r0, #2048); r2 = r20; r3 = r21 }
{ v9  = vmem(r14+#0); r14 = r22; r15 = r23; r24 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r25 = memw(r17+#0) }
{ r26 = memw(r18+#0); r27 = memw(r19+#0) }
{ r1  = memw(r16+#4); r12 = memw(r17+#4) }
{ r13 = memw(r18+#4) }

    FQ3_K4_2ROW v9, v10, 0, 1
    FQ3_K4_2ROW v9, v10, 1, 1
    FQ3_K4_2ROW v9, v10, 1, 1
    FQ3_K4_2ROW v9, v10, 1, 1
    FQ3_K4_2ROW v9, v10, 1, 1
    FQ3_K4_2ROW v9, v10, 1, 1
    FQ3_K4_2ROW v9, v10, 1, 1
    FQ3_K4_2ROW v9, v10, 1, 0

    /* Epilogue: finish final pair (rows 14 & 15) q2 (v27, v31) + store + advance r0=r28 + rewind */
{ r5 = memw(r17+#8); r6 = memw(r18+#8); r0 = r28 }
{ v16.w += vrmpy(v27.ub, r4.b); v17.w += vrmpy(v27.ub, r5.b); r7 = memw(r19+#8) }
{ v18.w += vrmpy(v27.ub, r6.b); v19.w += vrmpy(v27.ub, r7.b); vmem(r20++#1) = v16 }
{ v20.w += vrmpy(v31.ub, r4.b); v21.w += vrmpy(v31.ub, r5.b); vmem(r21++#1) = v17 }
{ v22.w += vrmpy(v31.ub, r6.b); v23.w += vrmpy(v31.ub, r7.b); vmem(r22++#1) = v18 }
{ vmem(r23++#1) = v19; r16 = add(r16, #16); r17 = add(r17, #16) }
{ vmem(r20+#0) = v20; r20 = add(r20, #-1920); r18 = add(r18, #16); r19 = add(r19, #16) }
{ vmem(r21+#0) = v21; r21 = add(r21, #-1920) }
{ vmem(r22+#0) = v22; r22 = add(r22, #-1920) }
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }:endloop0

.Lfq3_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size fitq2_hvx_fq3_tile32_k4_v81, .-fitq2_hvx_fq3_tile32_k4_v81

/* =========================================================================
 * 8. FITQ 2.0 FP32 s_row Epilogue (512 rows, 0 B frame, 0 spills, 0 hazards)
 *    void fitq2_hvx_epilogue_f32_512_v81(const int32_t *acc_swz [r0],
 *                                        const float   *s_row_f32 [r1],
 *                                        float          scale_mul [r2],
 *                                        int32_t        bias_q [r3],
 *                                        float          bias_r [r4],
 *                                        float         *y_out [r5])
 *    Drops ALL non-FTZ Sterbenz FP16 decode ops vs FITQ 1.0 epilogue!
 * ========================================================================= */
.macro FITQ2_EPI_F32_STAGE0 vlo, vhi
{ v16 = vmem(r0++#1) }
{ v17 = vmem(r0++#1); \vlo\().w = vsub(v16.w, v31.w) }
{ \vhi\().w = vsub(v17.w, v31.w) }
{ vshuff(\vhi, \vlo, r6) }
.endm

.macro FITQ2_EPI_F32_STAGE3 vlo, vhi
{ vshuff(\vhi, \vlo, r9) }
{ \vlo\().sf = \vlo\().w; v18 = vmemu(r1++#1) }
{ \vhi\().sf = \vhi\().w; v19 = vmemu(r1++#1) }
{ \vlo\().qf32 = vsub(\vlo\().sf, v24.sf); \vhi\().qf32 = vsub(\vhi\().sf, v24.sf) }
{ \vlo\().sf = \vlo\().qf32; \vhi\().sf = \vhi\().qf32 }
{ \vlo\().qf32 = vmpy(\vlo\().sf, v25.sf) }
{ \vhi\().qf32 = vmpy(\vhi\().sf, v25.sf); \vlo\().sf = \vlo\().qf32 }
{ \vlo\().qf32 = vmpy(\vlo\().sf, v18.sf); \vhi\().sf = \vhi\().qf32 }
{ \vhi\().qf32 = vmpy(\vhi\().sf, v19.sf); \vlo\().sf = \vlo\().qf32; vmem(r5++#1) = \vlo\().new }
{ \vhi\().sf = \vhi\().qf32; vmem(r5++#1) = \vhi\().new }
.endm

    .p2align 5
    .globl fitq2_hvx_epilogue_f32_512_v81
    .type  fitq2_hvx_epilogue_f32_512_v81, @function
fitq2_hvx_epilogue_f32_512_v81:
{ v31 = vsplat(r3); r6 = #-4; r7 = #-8; r8 = #-16 }
{ r9 = #-32; v24 = vsplat(r4); v25 = vsplat(r2) }
    FITQ2_EPI_F32_STAGE0 v0, v8
    FITQ2_EPI_F32_STAGE0 v1, v9
    FITQ2_EPI_F32_STAGE0 v2, v10
    FITQ2_EPI_F32_STAGE0 v3, v11
    FITQ2_EPI_F32_STAGE0 v4, v12
    FITQ2_EPI_F32_STAGE0 v5, v13
    FITQ2_EPI_F32_STAGE0 v6, v14
    FITQ2_EPI_F32_STAGE0 v7, v15
{ vshuff(v1, v0, r7) }
{ vshuff(v3, v2, r7) }
{ vshuff(v5, v4, r7) }
{ vshuff(v7, v6, r7) }
{ vshuff(v9, v8, r7) }
{ vshuff(v11, v10, r7) }
{ vshuff(v13, v12, r7) }
{ vshuff(v15, v14, r7) }
{ vshuff(v2, v0, r8) }
{ vshuff(v6, v4, r8) }
{ vshuff(v3, v1, r8) }
{ vshuff(v7, v5, r8) }
{ vshuff(v10, v8, r8) }
{ vshuff(v14, v12, r8) }
{ vshuff(v11, v9, r8) }
{ vshuff(v15, v13, r8) }
    FITQ2_EPI_F32_STAGE3 v0,  v4
    FITQ2_EPI_F32_STAGE3 v2,  v6
    FITQ2_EPI_F32_STAGE3 v1,  v5
    FITQ2_EPI_F32_STAGE3 v3,  v7
    FITQ2_EPI_F32_STAGE3 v8,  v12
    FITQ2_EPI_F32_STAGE3 v10, v14
    FITQ2_EPI_F32_STAGE3 v9,  v13
    FITQ2_EPI_F32_STAGE3 v11, v15
{ jumpr r31 }
    .size fitq2_hvx_epilogue_f32_512_v81, .-fitq2_hvx_epilogue_f32_512_v81

/* =========================================================================
 * 9. FITQ 2.0 Normative Block-128 Dynamic A8 Quantizer + exact sum_a[b]
 *    void fitq2_hvx_quant_blk128_i8_sum_v81(const float *x [r0],
 *                                           uint32_t     n_blocks [r1],
 *                                           int8_t      *q_out [r2],
 *                                           float       *scale_out [r3],
 *                                           int32_t     *sum_a_out [r4])
 *    Single-pass register-resident (4 HVX vecs = 128 floats stay in v0..v3!).
 *    Exact FITQ 2.0 floor max(amax, 1e-8f), RNE ties-to-even, clamp [-127,127].
 *    0 spills, 0 hazards, --strict-qf32-phi clean.
 * ========================================================================= */
.macro FQ2_SFRECIPA_127 r_amax, r_inv
{ r14 = ##0x42FE0000 }                     /* 127.0f */
{ r5  = ##0x3F800000 }                     /* 1.0f */
{ r9 = sffixupn(r14, \r_amax); r10, p0 = sfrecipa(r14, \r_amax) }
{ r7 = r5; r8 = r5; r11 = sffixupd(r14, \r_amax) }
{ \r_inv = and(r9, ##0x80000000); r6 = r9; r7 -= sfmpy(r11, r10):lib }
{ r10 += sfmpy(r7, r10):lib }
{ \r_inv += sfmpy(r9, r10):lib; r8 -= sfmpy(r11, r10):lib }
{ r6 -= sfmpy(r11, \r_inv):lib; r10 += sfmpy(r8, r10):lib }
{ \r_inv += sfmpy(r6, r10):lib }
{ r9 -= sfmpy(\r_inv, r11):lib }
{ \r_inv += sfmpy(r9, r10, p0):scale }
.endm

    .p2align 5
    .globl fitq2_hvx_quant_blk128_i8_sum_v81
    .type  fitq2_hvx_quant_blk128_i8_sum_v81, @function
fitq2_hvx_quant_blk128_i8_sum_v81:
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
}
{ r5 = ##0x7FFFFFFF; r6 = ##0x4B400000 }   /* abs mask, 1.5 * 2^23 RNE magic */
{ v24 = vsplat(r5); r7 = #127; r8 = #-127 }
{ v25 = vsplat(r6); v26 = vsplat(r7); r9 = ##0x01010101 }
{ v27 = vsplat(r8); v28 = vsplat(r9); r15 = ##0x322BCC77 } /* 1e-8f floor */
{ loop0(.Lfq2_q128_loop, r1) }
    .falign
.Lfq2_q128_loop:
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r0++#1); v4 = vand(v0, v24) }
{ v2 = vmem(r0++#1); v5 = vand(v1, v24) }
{ v3 = vmem(r0++#1); v6 = vand(v2, v24); v4.w = vmax(v4.w, v5.w) }
{ v7 = vand(v3, v24); r5 = #64; r6 = #32; r7 = #16 }
{ v6.w = vmax(v6.w, v7.w); r8 = #8; r9 = #4; r13 = #0 }
{ v4.w = vmax(v4.w, v6.w) }
{ v5 = vror(v4, r5) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r6) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r7) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r8) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r9) }
{ v4.w = vmax(v4.w, v5.w) }
{ r12 = vextract(v4, r13) }
{ r12 = max(r12, r15); r14 = ##0x3C010204 } /* max(amax, 1e-8f), 1/127.0f */
{ r5 = sfmpy(r12, r14); memw(r3++#4) = r5.new }
    FQ2_SFRECIPA_127 r12, r13
{ v29 = vsplat(r13); v30 = #0 }
    /* Quantize v0..v3 in-register (zero 2nd load pass!) */
{ v4.qf32 = vmpy(v0.sf, v29.sf) }
{ v5.qf32 = vmpy(v1.sf, v29.sf); v4.qf32 = vadd(v4.qf32, v25.sf) }
{ v6.qf32 = vmpy(v2.sf, v29.sf); v5.qf32 = vadd(v5.qf32, v25.sf); v4.sf = v4.qf32 }
{ v7.qf32 = vmpy(v3.sf, v29.sf); v6.qf32 = vadd(v6.qf32, v25.sf); v5.sf = v5.qf32 }
{ v7.qf32 = vadd(v7.qf32, v25.sf); v6.sf = v6.qf32; v4.w = vsub(v4.w, v25.w) }
{ v7.sf = v7.qf32; v5.w = vsub(v5.w, v25.w); v4.w = vmin(v4.w, v26.w) }
{ v6.w = vsub(v6.w, v25.w); v5.w = vmin(v5.w, v26.w); v4.w = vmax(v4.w, v27.w) }
{ v7.w = vsub(v7.w, v25.w); v6.w = vmin(v6.w, v26.w); v5.w = vmax(v5.w, v27.w) }
{ v7.w = vmin(v7.w, v26.w); v6.w = vmax(v6.w, v27.w) }
{ v7.w = vmax(v7.w, v27.w); v4.h = vpacke(v5.w, v4.w) }
{ v6.h = vpacke(v7.w, v6.w); r5 = #64; r6 = #32; r7 = #16 }
{ v4.b = vpacke(v6.h, v4.h); r8 = #8; r9 = #4; r13 = #0 }
{ v30.w += vrmpy(v4.b, v28.b); vmem(r2++#1) = v4 }
{ v5 = vror(v30, r5) }
{ v30.w = vadd(v30.w, v5.w) }
{ v5 = vror(v30, r6) }
{ v30.w = vadd(v30.w, v5.w) }
{ v5 = vror(v30, r7) }
{ v30.w = vadd(v30.w, v5.w) }
{ v5 = vror(v30, r8) }
{ v30.w = vadd(v30.w, v5.w) }
{ v5 = vror(v30, r9) }
{ v30.w = vadd(v30.w, v5.w) }
{ r5 = vextract(v30, r13) }
{ memw(r4++#4) = r5 }:endloop0
{ jumpr r31 }
    .size fitq2_hvx_quant_blk128_i8_sum_v81, .-fitq2_hvx_quant_blk128_i8_sum_v81

/* =========================================================================
 * 10. Block-128 Swizzled FP32 Block-Accumulate + Single Final Transpose Epilogue
 *     void fitq2_hvx_blk128_accum_512_v81(float *y_swz [r0],
 *                                         const int32_t *acc_swz [r1],
 *                                         float scale_b [r2],
 *                                         float bias_b [r3],
 *                                         uint32_t is_first [r4])
 *     Computes (16 HVX vecs = 512 swizzled rows, NO transpose per block!):
 *       val = ((float)acc_swz[i] - bias_b) * scale_b
 *       y_swz[i] = is_first ? val : (y_swz[i] + val)
 *     0 B stack frame, 0 spills, 0 hazards, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl fitq2_hvx_blk128_accum_512_v81
    .type  fitq2_hvx_blk128_accum_512_v81, @function
fitq2_hvx_blk128_accum_512_v81:
{
    v24 = vsplat(r2)                       /* scale_b */
    v25 = vsplat(r3)                       /* bias_b */
    p0 = cmp.eq(r4, #0)
    if (p0.new) jump:t .Lfq2_blk_acc_add
}
{ loop0(.Lfq2_blk_first_loop, #8) }
    .falign
.Lfq2_blk_first_loop:
{ v0 = vmem(r1++#1) }
{ v1 = vmem(r1++#1); v0.sf = v0.w }
{ v1.sf = v1.w; v0.qf32 = vsub(v0.sf, v25.sf) }
{ v1.qf32 = vsub(v1.sf, v25.sf); v0.sf = v0.qf32 }
{ v0.qf32 = vmpy(v0.sf, v24.sf); v1.sf = v1.qf32 }
{ v1.qf32 = vmpy(v1.sf, v24.sf); v0.sf = v0.qf32; vmem(r0++#1) = v0.new }
{ v1.sf = v1.qf32; vmem(r0++#1) = v1.new }:endloop0
{ jumpr r31 }

.Lfq2_blk_acc_add:
{ r5 = r0; loop0(.Lfq2_blk_add_loop, #8) }
    .falign
.Lfq2_blk_add_loop:
{ v0 = vmem(r1++#1) }
{ v1 = vmem(r1++#1); v0.sf = v0.w }
{ v2 = vmem(r5++#1); v1.sf = v1.w; v0.qf32 = vsub(v0.sf, v25.sf) }
{ v3 = vmem(r5++#1); v1.qf32 = vsub(v1.sf, v25.sf); v0.sf = v0.qf32 }
{ v0.qf32 = vmpy(v0.sf, v24.sf); v1.sf = v1.qf32 }
{ v1.qf32 = vmpy(v1.sf, v24.sf); v0.qf32 = vadd(v0.qf32, v2.sf) }
{ v1.qf32 = vadd(v1.qf32, v3.sf); v0.sf = v0.qf32; vmem(r0++#1) = v0.new }
{ v1.sf = v1.qf32; vmem(r0++#1) = v1.new }:endloop0
{ jumpr r31 }
    .size fitq2_hvx_blk128_accum_512_v81, .-fitq2_hvx_blk128_accum_512_v81

/* =========================================================================
 * 11. Block-128 Final Deswizzle + unit * s_row_f32 Epilogue (512 rows)
 *     void fitq2_hvx_blk128_finish_f32_512_v81(const float *y_swz [r0],
 *                                              const float *s_row_f32 [r1],
 *                                              float        unit_f32 [r2],
 *                                              float       *y_out [r3])
 *     0 B stack frame, 0 spills, 0 hazards.
 * ========================================================================= */
.macro FITQ2_BLK_FIN_S0 vlo, vhi
{ \vlo = vmem(r0++#1) }
{ \vhi = vmem(r0++#1) }
{ vshuff(\vhi, \vlo, r6) }
.endm

.macro FITQ2_BLK_FIN_S3 vlo, vhi
{ vshuff(\vhi, \vlo, r9) }
{ v18 = vmemu(r1++#1); \vlo\().qf32 = vmpy(\vlo\().sf, v25.sf) }
{ v19 = vmemu(r1++#1); \vhi\().qf32 = vmpy(\vhi\().sf, v25.sf); \vlo\().sf = \vlo\().qf32 }
{ \vlo\().qf32 = vmpy(\vlo\().sf, v18.sf); \vhi\().sf = \vhi\().qf32 }
{ \vhi\().qf32 = vmpy(\vhi\().sf, v19.sf); \vlo\().sf = \vlo\().qf32; vmem(r3++#1) = \vlo\().new }
{ \vhi\().sf = \vhi\().qf32; vmem(r3++#1) = \vhi\().new }
.endm

    .p2align 5
    .globl fitq2_hvx_blk128_finish_f32_512_v81
    .type  fitq2_hvx_blk128_finish_f32_512_v81, @function
fitq2_hvx_blk128_finish_f32_512_v81:
{ v25 = vsplat(r2); r6 = #-4; r7 = #-8; r8 = #-16 }
{ r9 = #-32 }
    FITQ2_BLK_FIN_S0 v0, v8
    FITQ2_BLK_FIN_S0 v1, v9
    FITQ2_BLK_FIN_S0 v2, v10
    FITQ2_BLK_FIN_S0 v3, v11
    FITQ2_BLK_FIN_S0 v4, v12
    FITQ2_BLK_FIN_S0 v5, v13
    FITQ2_BLK_FIN_S0 v6, v14
    FITQ2_BLK_FIN_S0 v7, v15
{ vshuff(v1, v0, r7) }
{ vshuff(v3, v2, r7) }
{ vshuff(v5, v4, r7) }
{ vshuff(v7, v6, r7) }
{ vshuff(v9, v8, r7) }
{ vshuff(v11, v10, r7) }
{ vshuff(v13, v12, r7) }
{ vshuff(v15, v14, r7) }
{ vshuff(v2, v0, r8) }
{ vshuff(v6, v4, r8) }
{ vshuff(v3, v1, r8) }
{ vshuff(v7, v5, r8) }
{ vshuff(v10, v8, r8) }
{ vshuff(v14, v12, r8) }
{ vshuff(v11, v9, r8) }
{ vshuff(v15, v13, r8) }
    FITQ2_BLK_FIN_S3 v0,  v4
    FITQ2_BLK_FIN_S3 v2,  v6
    FITQ2_BLK_FIN_S3 v1,  v5
    FITQ2_BLK_FIN_S3 v3,  v7
    FITQ2_BLK_FIN_S3 v8,  v12
    FITQ2_BLK_FIN_S3 v10, v14
    FITQ2_BLK_FIN_S3 v9,  v13
    FITQ2_BLK_FIN_S3 v11, v15
{ jumpr r31 }
    .size fitq2_hvx_blk128_finish_f32_512_v81, .-fitq2_hvx_blk128_finish_f32_512_v81
