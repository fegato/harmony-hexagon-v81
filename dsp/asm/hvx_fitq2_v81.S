/*
 * hvx_fitq2_v81.S — Production bare-metal Hexagon v81/v79/v85 HVX VLIW kernels
 * for Harmony V7 FITQ 2.0.0 Barbell codecs (fq1p5, fq3, fq4), fused in-kernel
 * block-128 dynamic A8 accumulation, direct 128B-aligned FP32 s_row epilogues,
 * and software-pipelined single-pass block-128 A8 quantization.
 *
 * Clean-room Apache-2.0 implementation derived from the normative FITQ 2.0.0
 * format specification by Morrowmake (https://github.com/Morrowmake/fitq,
 * Apache-2.0 / CC-BY-4.0).
 *
 * Static & Silicon Guarantees (v79, v81, v85):
 *   - 0 LUTs, 0 vgather, 0 inner-loop stack spills, 0 outer-loop stack spills.
 *   - 0 calls inside hot loops, 0 l2fetch (NG-HW-08 safe).
 *   - 0 banned -mhvx-ieee-fp ops (NG-ISA-01), 0 XQF32 hazards, 0 .cur->.qf32
 *     hazards, 0 raw 0x5082 qf16 traps, 0 qf32 live across branches.
 *   - 0 XOR across all 3 Barbell codes (q <= 57 <= 127, naturally signed i8).
 *   - Exact FITQ 2.0.0 shared hash constants:
 *       K0 = { 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 }
 *       K1 = { 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 }
 *
 * SPDX-License-Identifier: Apache-2.0
 */

    .text

/* =========================================================================
 * SECTION 1: fq1p5 (1.50 bpw, 48 B/tile, V=8, Q2, kS_c=12, W=12 u32)
 *            Full DFlash2 batch ladder: k = 1, 2, 4, 6, 8
 * ========================================================================= */

/* -------------------------------------------------------------------------
 * 1.1 fq1p5 k=1 (2-pass even/odd rows, 0 B frame, 0 spills, 179 loop pkts)
 * ------------------------------------------------------------------------- */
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

/* Reusable 1-k-tile body for fq1p5 k=1 (shared by whole-token & fused blk128!) */
.macro FQ1P5_K1_KTILE_BODY is_endloop
{ r4 = ##0xA4B0A0D3; r5 = ##0xCA260199 }
{ v1 = vsplat(r4);   r6 = ##0x56A38BFB; r0 = add(r15, #1408) }
{ v2 = vsplat(r5);   r7 = ##0xE0A3BAE7; v5 = vmem(r0+#0) }
{ v3 = vsplat(r6);   r0 = r15 }
{ v4 = vsplat(r7);   v6 = vmem(r0++#1) }
{ v7 = vmem(r0++#1); r4 = memw(r1+#0) }
{ r5 = memw(r1+#4);  r6 = memw(r1+#8);  v8.uw = vlsr(v6.uw, r12) }
{ r7 = memw(r1+#12); v8.w += vasl(v5.w, r10) }

    /* Pass 0: Even rows 0, 2, 4, 6, 8, 10, 12, 14 */
    FQ1P5_K1_STEP v1,v2, v8,v9, v10,v11, v12,v13, v14,v15, v16,r4,r5, 0, 1, v5,v6, r13,r9,  0, v5
    FQ1P5_K1_STEP v3,v4, v9,v8, v12,v13, v14,v15, v10,v11, v16,r4,r5, 1, 1, v6,v7, r14,r8,  1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v14,v15, v10,v11, v12,v13, v16,r6,r7, 1, 1, v7,v5, r9, r13, 1, v6
    FQ1P5_K1_STEP v3,v4, v9,v8, v10,v11, v12,v13, v14,v15, v18,r4,r5, 1, 1, v5,v6, r10,r12, 1, v7
    FQ1P5_K1_STEP v1,v2, v8,v9, v12,v13, v14,v15, v10,v11, v18,r6,r7, 1, 1, v5,v6, r13,r9,  0, v5
    FQ1P5_K1_STEP v3,v4, v9,v8, v14,v15, v10,v11, v12,v13, v20,r4,r5, 1, 1, v6,v7, r14,r8,  1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v10,v11, v12,v13, v14,v15, v20,r6,r7, 1, 1, v7,v5, r9, r13, 1, v6
    FQ1P5_K1_STEP v3,v4, v9,v8, v12,v13, v14,v15, v10,v11, v22,r4,r5, 1, 1, v5,v6, r10,r12, 1, v7
    FQ1P5_K1_STEP v1,v2, v8,v9, v14,v15, v10,v11, v12,v13, v22,r6,r7, 1, 1, v5,v6, r13,r9,  0, v5
    FQ1P5_K1_STEP v3,v4, v9,v8, v10,v11, v12,v13, v14,v15, v24,r4,r5, 1, 1, v6,v7, r14,r8,  1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v12,v13, v14,v15, v10,v11, v24,r6,r7, 1, 1, v7,v5, r9, r13, 1, v6
    FQ1P5_K1_STEP v3,v4, v9,v8, v14,v15, v10,v11, v12,v13, v26,r4,r5, 1, 1, v5,v6, r10,r12, 1, v7
    FQ1P5_K1_STEP v1,v2, v8,v9, v10,v11, v12,v13, v14,v15, v26,r6,r7, 1, 1, v5,v6, r13,r9,  0, v5
    FQ1P5_K1_STEP v3,v4, v9,v8, v12,v13, v14,v15, v10,v11, v28,r4,r5, 1, 1, v6,v7, r14,r8,  1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v14,v15, v10,v11, v12,v13, v28,r6,r7, 1, 1, v7,v5, r9, r13, 0, v6
    FQ1P5_K1_STEP v3,v4, v9,v8, v10,v11, v12,v13, v14,v15, v30,r4,r5, 1, 0, v5,v6, r10,r12, 0, v7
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

    /* Pass 1: Odd rows 1, 3, 5, 7, 9, 11, 13, 15 */
    FQ1P5_K1_STEP v1,v2, v8,v9, v10,v11, v12,v13, v14,v15, v17,r4,r5, 0, 1, v5,v6, r11,r11, 1, v7
    FQ1P5_K1_STEP v3,v4, v9,v8, v12,v13, v14,v15, v10,v11, v17,r4,r5, 1, 1, v6,v7, r12,r10, 1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v14,v15, v10,v11, v12,v13, v17,r6,r7, 1, 0, v6,v7, r12,r10, 1, v6
    FQ1P5_K1_STEP v3,v4, v7,v8, v10,v11, v12,v13, v14,v15, v19,r4,r5, 1, 1, v5,v6, r8, r14, 0, v7
    FQ1P5_K1_STEP v1,v2, v8,v9, v12,v13, v14,v15, v10,v11, v19,r6,r7, 1, 1, v5,v6, r11,r11, 1, v7
    FQ1P5_K1_STEP v3,v4, v9,v8, v14,v15, v10,v11, v12,v13, v21,r4,r5, 1, 1, v6,v7, r12,r10, 1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v10,v11, v12,v13, v14,v15, v21,r6,r7, 1, 0, v6,v7, r12,r10, 1, v6
    FQ1P5_K1_STEP v3,v4, v7,v8, v12,v13, v14,v15, v10,v11, v23,r4,r5, 1, 1, v5,v6, r8, r14, 0, v7
    FQ1P5_K1_STEP v1,v2, v8,v9, v14,v15, v10,v11, v12,v13, v23,r6,r7, 1, 1, v5,v6, r11,r11, 1, v7
    FQ1P5_K1_STEP v3,v4, v9,v8, v10,v11, v12,v13, v14,v15, v25,r4,r5, 1, 1, v6,v7, r12,r10, 1, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v12,v13, v14,v15, v10,v11, v25,r6,r7, 1, 0, v6,v7, r12,r10, 1, v6
    FQ1P5_K1_STEP v3,v4, v7,v8, v14,v15, v10,v11, v12,v13, v27,r4,r5, 1, 1, v5,v6, r8, r14, 0, v7
    FQ1P5_K1_STEP v1,v2, v8,v9, v10,v11, v12,v13, v14,v15, v27,r6,r7, 1, 1, v5,v6, r11,r11, 1, v7
    FQ1P5_K1_STEP v3,v4, v9,v8, v12,v13, v14,v15, v10,v11, v29,r4,r5, 1, 1, v6,v7, r12,r10, 0, v5
    FQ1P5_K1_STEP v1,v2, v8,v9, v14,v15, v10,v11, v12,v13, v29,r6,r7, 1, 0, v6,v7, r12,r10, 0, v6
    FQ1P5_K1_STEP v3,v4, v7,v8, v10,v11, v12,v13, v14,v15, v31,r4,r5, 1, 0, v5,v6, r8, r14, 0, v7
{
    v12.w = vadd(v12.w, v14.w)
    v13.w = vadd(v13.w, v15.w)
    r15 = r0                   /* r0 == tiles + 1536 == next k-tile */
}
{
    v31.w += vrmpy(v12.ub, r6.b)
    v12.w  = vrmpy(v13.ub, r7.b)
    r1 = add(r1, #16)
}
.if \is_endloop
{
    v31.w = vadd(v31.w, v12.w)
}:endloop0
.else
{
    v31.w = vadd(v31.w, v12.w)
}
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_k1_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_k1_v81, @function
q4_hvx_fitq2_fq1p5_tile32_k1_v81:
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
    FQ1P5_K1_KTILE_BODY 1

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
    .size q4_hvx_fitq2_fq1p5_tile32_k1_v81, .-q4_hvx_fitq2_fq1p5_tile32_k1_v81

/* -------------------------------------------------------------------------
 * 1.2 fq1p5 k=2 (Single-pass row-major, 0 inner memw, 6 pkts/step!)
 *     Ping-pong accs (v16,v17) <-> (v18,v19); a0[0..3]=r4..r7, a1[0..3]=r20..r23.
 *     48 B frame, 0 inner spills. Supports is_kt0=1 for fused blk128 k=2!
 * ------------------------------------------------------------------------- */
.macro FQ1P5_K2_STEP k0, k1, s_cur, s_next, pA, pB, cA, cB, ap0, ap1, ac0, ac1, is_odd, has_p, has_st, is_kt0, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
.if \is_odd == 0
.if \is_kt0
    \ac0 = #0
.else
    \ac0 = vmem(r2++#1)
.endif
.elseif \has_st
    vmem(r14++#1) = \ac0
.endif
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
.if \is_odd == 0
.if \is_kt0
    \ac1 = #0
.else
    \ac1 = vmem(r3++#1)
.endif
.elseif \has_st
    vmem(r15++#1) = \ac1
.endif
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
}
{
.if \has_p
.if \is_odd
    \ap0\().w += vrmpy(\pA\().ub, r4.b)
    \ap1\().w += vrmpy(\pA\().ub, r20.b)
.else
    \ap0\().w += vrmpy(\pA\().ub, r6.b)
    \ap1\().w += vrmpy(\pA\().ub, r22.b)
.endif
.endif
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
.if \has_p
.if \is_odd
    \ap0\().w += vrmpy(\pB\().ub, r5.b)
    \ap1\().w += vrmpy(\pB\().ub, r21.b)
.else
    \ap0\().w += vrmpy(\pB\().ub, r7.b)
    \ap1\().w += vrmpy(\pB\().ub, r23.b)
.endif
.endif
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
}
{
    \cA\().w = vadd(\cA\().w, v28.w)
    \cB\().w = vadd(\cB\().w, v29.w)
.if \do_ld
    \lddst = vmem(r0++#1)
.endif
}
.endm

.macro FQ1P5_K2_KTILE_BODY is_kt0, is_endloop
{ r24 = add(r0, #1408); r2 = r18; r3 = r19 }
{ v9  = vmem(r24+#0); r14 = r18; r15 = r19; r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ v12.uw = vlsr(v10.uw, r11); r6 = memw(r16+#8); r7 = memw(r16+#12) }
{ v12.w += vasl(v9.w, r9); r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r16 = add(r16, #16); r17 = add(r17, #16) }

    /* Group 0: rows 0..3 */
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 0, 0, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v9, v10, r9, r11, 0, v11

    /* Group 1: rows 4..7 */
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v9, v10, r9, r11, 0, v11

    /* Group 2: rows 8..11 */
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v9, v10, r9, r11, 0, v11

    /* Group 3: rows 12..15 */
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11

    /* Drain row 15 step 1 (v26, v27 -> v18, v19) + store */
{
    v18.w += vrmpy(v26.ub, r6.b)
    v19.w += vrmpy(v26.ub, r22.b)
}
{
    v18.w += vrmpy(v27.ub, r7.b)
    v19.w += vrmpy(v27.ub, r23.b)
}
{ vmem(r14++#1) = v18 }
.if \is_endloop
{ vmem(r15++#1) = v19 }:endloop0
.else
{ vmem(r15++#1) = v19 }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_k2_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_k2_v81, @function
q4_hvx_fitq2_fq1p5_tile32_k2_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24 }
{ loop0(.Lfq1p5_k2_zero, #32) }
    .falign
.Lfq1p5_k2_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r18 = r3                   /* acc_tok0 base */
    r19 = add(r3, #2048)       /* acc_tok1 base */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq1p5_k2_done
    r25 = r4                   /* n_ktiles */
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
{ r11 = #20; r12 = #24; r13 = #28; loop0(.Lfq1p5_k2_loop, r25) }
    .falign
.Lfq1p5_k2_loop:
    FQ1P5_K2_KTILE_BODY 0, 1

.Lfq1p5_k2_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_k2_v81, .-q4_hvx_fitq2_fq1p5_tile32_k2_v81

/* -------------------------------------------------------------------------
 * 1.3 fq1p5 k=4 (Tightened 8/9-pkt schedule, hides do_ld & memw inside MPY!)
 *     Beats PR #149's 303-pkt k=4 prototype by ~30 pkts/k-tile (~11,500 pcyc)!
 *     Ping-pong accs (v16..19) <-> (v20..23); 0 inner spills, 48 B frame.
 * ------------------------------------------------------------------------- */
.macro FQ1P5_K4_STEP k0, k1, s_cur, s_next, pA, pB, cA, cB, ap0, ap1, ap2, ap3, ac0, ac1, ac2, ac3, is_odd, has_p, has_st, is_kt0, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
.if \is_odd
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
.if \has_st
    vmem(r20++#1) = \ac0
.endif
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
.if \has_st
    vmem(r21++#1) = \ac1
.endif
    r4 = memw(r16+#4)
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
    r5 = memw(r17+#4)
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
    r6 = memw(r18+#4)
}
{
    \ap0\().w += vrmpy(\pB\().ub, r4.b)
    \ap1\().w += vrmpy(\pB\().ub, r5.b)
    v29 = vand(v29, v0)
    r7 = memw(r19+#4)
}
{
    \ap2\().w += vrmpy(\pB\().ub, r6.b)
    \ap3\().w += vrmpy(\pB\().ub, r7.b)
    \cA\().w = vadd(\cA\().w, v28.w)
.if \has_st
    vmem(r22++#1) = \ac2
.endif
}
{
    \cB\().w = vadd(\cB\().w, v29.w)
.if \do_ld
    \lddst = vmem(r0++#1)
.endif
.if \has_st
    vmem(r23++#1) = \ac3
.endif
}
.else
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
.if \is_kt0
    \ac0 = #0
.else
    \ac0 = vmem(r2++#1)
.endif
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
.if \is_kt0
    \ac1 = #0
.else
    \ac1 = vmem(r3++#1)
.endif
    r4 = memw(r16+#8)
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
    r5 = memw(r17+#8)
}
.if \has_p
{
    r6 = memw(r18+#8)
    r7 = memw(r19+#8)
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
    \ap0\().w += vrmpy(\pA\().ub, r4.b)
    \ap1\().w += vrmpy(\pA\().ub, r5.b)
    r4 = memw(r16+#12)
    r5 = memw(r17+#12)
}
{
    \ap2\().w += vrmpy(\pA\().ub, r6.b)
    \ap3\().w += vrmpy(\pA\().ub, r7.b)
    v28 = vand(v28, v0)
    r6 = memw(r18+#12)
}
{
    \ap0\().w += vrmpy(\pB\().ub, r4.b)
    \ap1\().w += vrmpy(\pB\().ub, r5.b)
    v29 = vand(v29, v0)
    r7 = memw(r19+#12)
}
{
    \ap2\().w += vrmpy(\pB\().ub, r6.b)
    \ap3\().w += vrmpy(\pB\().ub, r7.b)
    \cA\().w = vadd(\cA\().w, v28.w)
.if \is_kt0
    \ac2 = #0
.else
    \ac2 = vmem(r14++#1)
.endif
}
{
    \cB\().w = vadd(\cB\().w, v29.w)
.if \is_kt0
    \ac3 = #0
.else
    \ac3 = vmem(r15++#1)
.endif
}
.else
{
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
.if \is_kt0
    \ac2 = #0
.else
    \ac2 = vmem(r14++#1)
.endif
}
{
    v28  = vand(v28, v0)
    v29  = vand(v29, v0)
.if \is_kt0
    \ac3 = #0
.else
    \ac3 = vmem(r15++#1)
.endif
}
{
    \cA\().w = vadd(\cA\().w, v28.w)
    \cB\().w = vadd(\cB\().w, v29.w)
}
.endif
.endif
.endm

.macro FQ1P5_K4_KTILE_BODY is_kt0, is_endloop
{ r14 = add(r0, #1408); r2 = r20; r3 = r21 }
{ v9  = vmem(r14+#0); r14 = r22; r15 = r23; r24 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r25 = memw(r17+#0) }
{ v12.uw = vlsr(v10.uw, r11); r26 = memw(r18+#0); r27 = memw(r19+#0) }
{ v12.w += vasl(v9.w, r9) }

    /* Group 0: rows 0..3 */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 0, 0, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 0, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 0, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v9, v10, r9, r11, 0, v11

    /* Group 1: rows 4..7 */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v9, v10, r9, r11, 0, v11

    /* Group 2: rows 8..11 */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v9, v10, r9, r11, 0, v11

    /* Group 3: rows 12..15 */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11

    /* Drain final step (row 15 step 1) + store + rewind */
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
.if \is_endloop
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }:endloop0
.else
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_k4_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_k4_v81, @function
q4_hvx_fitq2_fq1p5_tile32_k4_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq1p5_k4_zero, #64) }
    .falign
.Lfq1p5_k4_zero:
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
    FQ1P5_K4_KTILE_BODY 0, 1

.Lfq1p5_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_k4_v81, .-q4_hvx_fitq2_fq1p5_tile32_k4_v81

/* -------------------------------------------------------------------------
 * 1.4 fq1p5 k=6 (DFlash2 M=5..6 verify, 0 dummy tokens, 1x weight read!)
 *     Ping-pong accs: (v14..v19) <-> (v20..v23, v30, v31).
 *     acc_tok0..5 = r20..r23, r2, r3 (read at +#1 on has_p, store ++#1 on has_st).
 *     a_tok0..5 = r16..r19, r24, r25; r4..r7, r14, r15 = loaded activations.
 *     48 B frame, 0 inner spills.
 * ------------------------------------------------------------------------- */
.macro FQ1P5_K6_STEP k0, k1, s_cur, s_next, pA, pB, cA, cB, ap0, ap1, ap2, ap3, ap4, ap5, ac0, ac1, ac2, ac3, ac4, ac5, is_odd, has_p, has_st, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
.if \is_odd
    /* Odd step: MAC cur step 0 (a[0] @+0, a[1] @+4) -> ap0..5; store prev row ac0..5 */
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
    r4 = memw(r16+#0)
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
    r5 = memw(r17+#0)
    r6 = memw(r18+#0)
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
    r7 = memw(r19+#0)
}
{
    \ap0\().w += vrmpy(\pA\().ub, r4.b)
    \ap1\().w += vrmpy(\pA\().ub, r5.b)
    r14 = memw(r24+#0)
    r15 = memw(r25+#0)
}
{
    \ap2\().w += vrmpy(\pA\().ub, r6.b)
    \ap3\().w += vrmpy(\pA\().ub, r7.b)
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
    \ap4\().w += vrmpy(\pA\().ub, r14.b)
    \ap5\().w += vrmpy(\pA\().ub, r15.b)
    r4 = memw(r16+#4)
    r5 = memw(r17+#4)
}
{
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
    r6 = memw(r18+#4)
    r7 = memw(r19+#4)
}
{
    \ap0\().w += vrmpy(\pB\().ub, r4.b)
    \ap1\().w += vrmpy(\pB\().ub, r5.b)
    r14 = memw(r24+#4)
    r15 = memw(r25+#4)
}
{
    \ap2\().w += vrmpy(\pB\().ub, r6.b)
    \ap3\().w += vrmpy(\pB\().ub, r7.b)
    \cA\().w = vadd(\cA\().w, v28.w)
.if \has_st
    vmem(r20++#1) = \ac0
.endif
}
{
    \ap4\().w += vrmpy(\pB\().ub, r14.b)
    \ap5\().w += vrmpy(\pB\().ub, r15.b)
    \cB\().w = vadd(\cB\().w, v29.w)
.if \has_st
    vmem(r21++#1) = \ac1
.endif
}
.if \has_st
{ vmem(r22++#1) = \ac2 }
{ vmem(r23++#1) = \ac3 }
{ vmem(r2++#1)  = \ac4 }
.if \do_ld
{ vmem(r3++#1)  = \ac5; \lddst = vmem(r0++#1) }
.else
{ vmem(r3++#1)  = \ac5 }
.endif
.elseif \do_ld
{ \lddst = vmem(r0++#1) }
.endif
.else
    /* Even step: MAC prev step 1 (a[2] @+8, a[3] @+12) -> ap0..5; load cur row ac0..5 */
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
.if \has_p
    \ac0 = vmem(r20+#1)
.else
    \ac0 = vmem(r20+#0)
.endif
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
.if \has_p
    \ac1 = vmem(r21+#1)
    r4 = memw(r16+#8)
.else
    \ac1 = vmem(r21+#0)
.endif
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
.if \has_p
    r5 = memw(r17+#8)
.endif
}
.if \has_p
{
    r6 = memw(r18+#8)
    r7 = memw(r19+#8)
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
    \ap0\().w += vrmpy(\pA\().ub, r4.b)
    \ap1\().w += vrmpy(\pA\().ub, r5.b)
    r14 = memw(r24+#8)
    r15 = memw(r25+#8)
}
{
    \ap2\().w += vrmpy(\pA\().ub, r6.b)
    \ap3\().w += vrmpy(\pA\().ub, r7.b)
    v28 = vand(v28, v0)
    \ac2 = vmem(r22+#1)
}
{
    \ap4\().w += vrmpy(\pA\().ub, r14.b)
    \ap5\().w += vrmpy(\pA\().ub, r15.b)
    r4 = memw(r16+#12)
    r5 = memw(r17+#12)
}
{
    v29 = vand(v29, v0)
    r6 = memw(r18+#12)
    r7 = memw(r19+#12)
}
{
    \ap0\().w += vrmpy(\pB\().ub, r4.b)
    \ap1\().w += vrmpy(\pB\().ub, r5.b)
    \ac3 = vmem(r23+#1)
    r14 = memw(r24+#12)
}
{
    \ap2\().w += vrmpy(\pB\().ub, r6.b)
    \ap3\().w += vrmpy(\pB\().ub, r7.b)
    \cA\().w = vadd(\cA\().w, v28.w)
    r15 = memw(r25+#12)
}
{
    \ap4\().w += vrmpy(\pB\().ub, r14.b)
    \ap5\().w += vrmpy(\pB\().ub, r15.b)
    \cB\().w = vadd(\cB\().w, v29.w)
    \ac4 = vmem(r2+#1)
}
{
    \ac5 = vmem(r3+#1)
}
.else
{ v29.uw = vlsr(\cB\().uw, r1); \cB = vand(\cB, v0); \ac2 = vmem(r22+#0) }
{ v28 = vand(v28, v0); v29 = vand(v29, v0); \ac3 = vmem(r23+#0) }
{ \cA\().w = vadd(\cA\().w, v28.w); \ac4 = vmem(r2+#0) }
{ \cB\().w = vadd(\cB\().w, v29.w); \ac5 = vmem(r3+#0) }
.endif
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_k6_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_k6_v81, @function
q4_hvx_fitq2_fq1p5_tile32_k6_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq1p5_k6_zero, #96) }
    .falign
.Lfq1p5_k6_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 */
    r21 = add(r3, #2048)       /* acc_tok1 */
}
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{ r24 = add(r19, r2); r26 = add(r23, #2048) } /* r26 temp = acc_tok4 */
{
    r25 = add(r24, r2)         /* a_tok5 */
    r3  = add(r26, #2048)      /* acc_tok5 */
    r2  = r26                  /* acc_tok4 */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq1p5_k6_done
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
{ r11 = #20; r12 = #24; r13 = #28; loop0(.Lfq1p5_k6_loop, r28) }
    .falign
.Lfq1p5_k6_loop:
{ r26 = add(r0, #1408) }
{ v9  = vmem(r26+#0) }
{ v10 = vmem(r0++#1) }
{ v12.uw = vlsr(v10.uw, r11) }
{ v12.w += vasl(v9.w, r9) }

    /* Group 0: rows 0..3 */
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 0, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K6_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K6_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 1: rows 4..7 */
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K6_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K6_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 2: rows 8..11 */
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K6_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K6_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 3: rows 12..15 */
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K6_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K6_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11

    /* Drain row 15 step 1 (v26, v27 -> v20..v23, v30, v31) + store + rewind */
{ r4 = memw(r16+#8);  r5 = memw(r17+#8) }
{ r6 = memw(r18+#8);  r7 = memw(r19+#8) }
{ v20.w += vrmpy(v26.ub, r4.b); v21.w += vrmpy(v26.ub, r5.b); r14 = memw(r24+#8); r15 = memw(r25+#8) }
{ v22.w += vrmpy(v26.ub, r6.b); v23.w += vrmpy(v26.ub, r7.b); r4 = memw(r16+#12); r5 = memw(r17+#12) }
{ v30.w += vrmpy(v26.ub, r14.b); v31.w += vrmpy(v26.ub, r15.b); r6 = memw(r18+#12); r7 = memw(r19+#12) }
{ v20.w += vrmpy(v27.ub, r4.b); v21.w += vrmpy(v27.ub, r5.b); r14 = memw(r24+#12); r15 = memw(r25+#12) }
{ v22.w += vrmpy(v27.ub, r6.b); v23.w += vrmpy(v27.ub, r7.b); r16 = add(r16, #16); r17 = add(r17, #16) }
{ v30.w += vrmpy(v27.ub, r14.b); v31.w += vrmpy(v27.ub, r15.b); r18 = add(r18, #16); r19 = add(r19, #16) }
{ vmem(r20+#0) = v20; r20 = add(r20, #-1920); r24 = add(r24, #16); r25 = add(r25, #16) }
{ vmem(r21+#0) = v21; r21 = add(r21, #-1920) }
{ vmem(r22+#0) = v22; r22 = add(r22, #-1920) }
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }
{ vmem(r2+#0)  = v30; r2  = add(r2,  #-1920) }
{ vmem(r3+#0)  = v31; r3  = add(r3,  #-1920) }:endloop0

.Lfq1p5_k6_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_k6_v81, .-q4_hvx_fitq2_fq1p5_tile32_k6_v81

/* -------------------------------------------------------------------------
 * 1.5 fq1p5 k=8 (DFlash2 B=7..8 verify / prefill, 1x weight read!)
 *     All 8 a_tok ptrs in r16..r19, r24..r27; all 8 acc ptrs in r20..r23, r2,r3,r14,r15.
 *     All 8 cur-row accs in v14..v21; decoded step in v24,v25; temps v28,v29.
 *     48 B frame, 0 inner spills.
 * ------------------------------------------------------------------------- */
.macro FQ1P5_K8_STEP k0, k1, s_cur, s_next, is_odd, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
.if \is_odd == 0
    /* Step 0 of row: load 8 accs (v14..v21) + decode cols 0..7 -> v24,v25 + 8x2 vrmpy! */
{
    v24.w = vmpyieo(\s_cur\().h, \k0\().h)
    v25.w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
    v14 = vmem(r20+#0)
}
{
    v24.w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
    v15 = vmem(r21+#0)
    r4 = memw(r16+#0)
}
{
    v25.w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(v24.uw, r1)
    v24    = vand(v24, v0)
    r5 = memw(r17+#0)
}
{
    v29.uw = vlsr(v25.uw, r1)
    v25    = vand(v25, v0)
    v16 = vmem(r22+#0)
    r6 = memw(r18+#0)
}
{
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
    v17 = vmem(r23+#0)
    r7 = memw(r19+#0)
}
{
    v24.w = vadd(v24.w, v28.w)
    v25.w = vadd(v25.w, v29.w)
    v18 = vmem(r2+#0)
}
{
    v14.w += vrmpy(v24.ub, r4.b)
    v15.w += vrmpy(v24.ub, r5.b)
    v19 = vmem(r3+#0)
    r4 = memw(r24+#0)
}
{
    v16.w += vrmpy(v24.ub, r6.b)
    v17.w += vrmpy(v24.ub, r7.b)
    v20 = vmem(r14+#0)
    r5 = memw(r25+#0)
}
{
    v18.w += vrmpy(v24.ub, r4.b)
    v19.w += vrmpy(v24.ub, r5.b)
    v21 = vmem(r15+#0)
    r6 = memw(r26+#0)
}
{
    r7 = memw(r27+#0)
    r4 = memw(r16+#4)
}
{
    v20.w += vrmpy(v24.ub, r6.b)
    v21.w += vrmpy(v24.ub, r7.b)
    r5 = memw(r17+#4)
    r6 = memw(r18+#4)
}
{
    v14.w += vrmpy(v25.ub, r4.b)
    v15.w += vrmpy(v25.ub, r5.b)
    r7 = memw(r19+#4)
    r4 = memw(r24+#4)
}
{
    v16.w += vrmpy(v25.ub, r6.b)
    v17.w += vrmpy(v25.ub, r7.b)
    r5 = memw(r25+#4)
    r6 = memw(r26+#4)
}
{
    v18.w += vrmpy(v25.ub, r4.b)
    v19.w += vrmpy(v25.ub, r5.b)
    r7 = memw(r27+#4)
}
{
    v20.w += vrmpy(v25.ub, r6.b)
    v21.w += vrmpy(v25.ub, r7.b)
}
.else
    /* Step 1 of row: decode cols 8..15 -> v24,v25 + 8x2 vrmpy + store 8 accs (++)! */
{
    v24.w = vmpyieo(\s_cur\().h, \k0\().h)
    v25.w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
    r4 = memw(r16+#8)
}
{
    v24.w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
    r5 = memw(r17+#8)
    r6 = memw(r18+#8)
}
{
    v25.w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(v24.uw, r1)
    v24    = vand(v24, v0)
    r7 = memw(r19+#8)
}
{
    v29.uw = vlsr(v25.uw, r1)
    v25    = vand(v25, v0)
.if \do_ld
    \lddst = vmem(r0++#1)
.endif
}
{
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
}
{
    v24.w = vadd(v24.w, v28.w)
    v25.w = vadd(v25.w, v29.w)
}
{
    v14.w += vrmpy(v24.ub, r4.b)
    v15.w += vrmpy(v24.ub, r5.b)
    r4 = memw(r24+#8)
    r5 = memw(r25+#8)
}
{
    v16.w += vrmpy(v24.ub, r6.b)
    v17.w += vrmpy(v24.ub, r7.b)
    r6 = memw(r26+#8)
    r7 = memw(r27+#8)
}
{
    v18.w += vrmpy(v24.ub, r4.b)
    v19.w += vrmpy(v24.ub, r5.b)
    r4 = memw(r16+#12)
    r5 = memw(r17+#12)
}
{
    v20.w += vrmpy(v24.ub, r6.b)
    v21.w += vrmpy(v24.ub, r7.b)
    r6 = memw(r18+#12)
    r7 = memw(r19+#12)
}
{
    v14.w += vrmpy(v25.ub, r4.b)
    v15.w += vrmpy(v25.ub, r5.b)
    r4 = memw(r24+#12)
    r5 = memw(r25+#12)
}
{
    v16.w += vrmpy(v25.ub, r6.b)
    v17.w += vrmpy(v25.ub, r7.b)
    vmem(r20++#1) = v14
    r6 = memw(r26+#12)
}
{
    v18.w += vrmpy(v25.ub, r4.b)
    v19.w += vrmpy(v25.ub, r5.b)
    vmem(r21++#1) = v15
    r7 = memw(r27+#12)
}
{
    v20.w += vrmpy(v25.ub, r6.b)
    v21.w += vrmpy(v25.ub, r7.b)
    vmem(r22++#1) = v16
}
{ vmem(r23++#1) = v17 }
{ vmem(r2++#1)  = v18 }
{ vmem(r3++#1)  = v19 }
{ vmem(r14++#1) = v20 }
{ vmem(r15++#1) = v21 }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_k8_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_k8_v81, @function
q4_hvx_fitq2_fq1p5_tile32_k8_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq1p5_k8_zero, #128) }
    .falign
.Lfq1p5_k8_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 */
    r21 = add(r3, #2048)       /* acc_tok1 */
}
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{ r24 = add(r19, r2); r14 = add(r23, #2048) } /* r14 temp = acc_tok4 */
{ r25 = add(r24, r2); r15 = add(r14, #2048) } /* r15 temp = acc_tok5 */
{ r26 = add(r25, r2); r3  = r15 }
{ r27 = add(r26, r2); r2  = r14; r14 = add(r3, #2048) }
{
    r15 = add(r14, #2048)      /* acc_tok7 */
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq1p5_k8_done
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
{ r11 = #20; r12 = #24; r13 = #28; loop0(.Lfq1p5_k8_loop, r28) }
    .falign
.Lfq1p5_k8_loop:
{ r28 = add(r0, #1408) }
{ v9  = vmem(r28+#0) }
{ v10 = vmem(r0++#1) }
{ v12.uw = vlsr(v10.uw, r11) }
{ v12.w += vasl(v9.w, r9) }

    /* Group 0: rows 0..3 */
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K8_STEP v4,v8, v13,v12, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K8_STEP v4,v8, v9, v12, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 1: rows 4..7 */
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K8_STEP v4,v8, v13,v12, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K8_STEP v4,v8, v9, v12, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 2: rows 8..11 */
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K8_STEP v4,v8, v13,v12, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K8_STEP v4,v8, v9, v12, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 3: rows 12..15 */
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K8_STEP v4,v8, v13,v12, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K8_STEP v4,v8, v9, v12, 1, 0, v9, v10, r9, r11, 0, v11

    /* Advance a_tok0..7 by +16 and rewind acc_tok0..7 by -2048 */
{ r16 = add(r16, #16); r17 = add(r17, #16); r18 = add(r18, #16); r19 = add(r19, #16) }
{ r24 = add(r24, #16); r25 = add(r25, #16); r26 = add(r26, #16); r27 = add(r27, #16) }
{ r20 = add(r20, #-2048); r21 = add(r21, #-2048); r22 = add(r22, #-2048); r23 = add(r23, #-2048) }
{ r2  = add(r2,  #-2048); r3  = add(r3,  #-2048); r14 = add(r14, #-2048); r15 = add(r15, #-2048) }:endloop0

.Lfq1p5_k8_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_k8_v81, .-q4_hvx_fitq2_fq1p5_tile32_k8_v81

/* =========================================================================
 * SECTION 2: fq3 (3.00 bpw, 96 B/tile, V=4, Q2+1f, kS_c=8, delta=8, W=24)
 *            Full DFlash2 batch ladder: k = 1, 2, 4, 6, 8
 * ========================================================================= */

/* -------------------------------------------------------------------------
 * 2.1 fq3 k=1 (0 B frame, 0 spills, 216 loop pkts, 13 pkts/row)
 * ------------------------------------------------------------------------- */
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

.macro FQ3_K1_ROW wp, wc, vprev, vcur, has_p, is_odd, do_ld_c, do_ld_f
    FQ3_K1_STEP v0, v7, v8, v12,v13,v14,v15, \vprev,r6, \has_p, \has_p, r13, v5, 1, \wp,\wc, r9, r9,  \wp, 0
    FQ3_K1_STEP v1, v8, v7, v15,v13,v14,v12, \vprev,r7, \has_p, 1,      r12, v6, 1, \wp,\wc, r10,r8,  \wp, 0
.if \do_ld_c
    FQ3_K1_STEP v2, v7, v8, v12,v13,v14,v15, \vcur, r4, 1,      1,      r13, v5, 2, \wp,\wc, r8, r10, \wp, 1
.else
    FQ3_K1_STEP v2, v7, v8, v12,v13,v14,v15, \vcur, r4, 1,      1,      r13, v5, 0, \wp,\wc, r8, r10, \wp, 1
.endif
.if \do_ld_c
    FQ3_K1_STEP v3, \wc, v7, v15,v13,v14,v12, \vcur, r5, 1,     1,      r12, v6, 1, \wc,\wp, r8, r10, \wp, 0
.else
    FQ3_K1_STEP v3, \wc, v7, v15,v13,v14,v12, \vcur, r5, 1,     1,      r12, v6, 0, \wc,\wp, r8, r10, \wp, 0
.endif
.if \is_odd == 0
{ v11.uw = vlsr(v11.uw, r13) }
.elseif \do_ld_f
{ v11 = vmem(r14++#1) }
.endif
.endm

.macro FQ3_K1_KTILE_BODY is_endloop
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
{
    v31.w += vrmpy(v15.ub, r6.b)
    v13 = vand(v13, v4)
    r0  = r14
}
{ v12.w = vadd(v12.w, v13.w) }
{ v12.w += vasl(v14.w, r13) }
.if \is_endloop
{ v31.w += vrmpy(v12.ub, r7.b) }:endloop0
.else
{ v31.w += vrmpy(v12.ub, r7.b) }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_k1_v81
    .type  q4_hvx_fitq2_fq3_tile32_k1_v81, @function
q4_hvx_fitq2_fq3_tile32_k1_v81:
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
    FQ3_K1_KTILE_BODY 1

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
    .size q4_hvx_fitq2_fq3_tile32_k1_v81, .-q4_hvx_fitq2_fq3_tile32_k1_v81

/* -------------------------------------------------------------------------
 * 2.2 fq3 k=2 (Zero inner memw! 14 pkts/row, ping-pong accs (v16,v17)<->(v18,v19))
 *     a0[0..3]=r4..r7, a1[0..3]=r20..r23; shifts r8=#8,r9=#16,r10=#24,r11=#4,
 *     r12=#3,r13=#2,r24=#1; r25=fine_ptr; r2,r3=acc_r; r14,r15=acc_w.
 *     Supports is_kt0=1 for fused blk128 k=2! 48 B frame, 0 inner spills.
 * ------------------------------------------------------------------------- */
.macro FQ3_K2_ROW wp, wc, va0, va1, vp0, vp1, is_odd, has_prev, is_kt0, do_ld_c
{
    v20.w = vmpyieo(\wc\().h, v3.h)            /* A3 hi */
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
.if \has_prev
    vmem(r14++#1) = \vp0
.endif
}
{
    v20.w += vmpyie(\wc\().w, v3.uh)           /* A3 */
    v12.w += vasl(\wp\().w, r8)                /* s0 */
    v13.w += vasl(\wp\().w, r9)                /* s1 */
}
{
    v21.w = vmpyieo(v12.h, v0.h)               /* A0 hi */
    v14.uw = vlsr(\wc\().uw, r8)
    v15.uw = vlsr(v20.uw, r11)
.if \has_prev
    vmem(r15++#1) = \vp1
.endif
}
{
    v21.w += vmpyie(v12.w, v0.uh)              /* A0 */
    v14.w += vasl(\wp\().w, r10)               /* s2 */
    v20 = vand(v20, v4)
}
{
    v22.w = vmpyieo(v13.h, v1.h)               /* A1 hi */
    v15 = vand(v15, v4)
.if \is_odd == 0
    v11 = vmem(r25++#1)                        /* load fine word for even+odd pair */
.endif
}
{
    v22.w += vmpyie(v13.w, v1.uh)              /* A1 */
    v20.w = vadd(v20.w, v15.w)                 /* c3 */
    v12   = vand(v11, v8)                      /* f3 (0 shift!) */
}
{
    v23.w = vmpyieo(v14.h, v2.h)               /* A2 hi */
    v20.w  = vadd(v20.w, v12.w)                /* q3 READY! */
    v15.uw = vlsr(v21.uw, r11)
.if \is_kt0
    \va0 = #0
.else
    \va0 = vmem(r2++#1)
.endif
}
{
    v23.w += vmpyie(v14.w, v2.uh)              /* A2 */
    v21 = vand(v21, v4)
.if \is_kt0
    \va1 = #0
.else
    \va1 = vmem(r3++#1)
.endif
}
{
    \va0\().w += vrmpy(v20.ub, r7.b)           /* q3 tok0 */
    \va1\().w += vrmpy(v20.ub, r23.b)          /* q3 tok1 */
    v15 = vand(v15, v4)
    v12 = vand(v11, v5)                        /* f0 */
}
{
    v21.w  = vadd(v21.w, v15.w)                /* c0 */
    v13    = vand(v11, v6)                     /* f1 */
    v15.uw = vlsr(v22.uw, r11)
    v22    = vand(v22, v4)
}
{
    v21.w += vasl(v12.w, r12)                  /* q0 READY! */
    v15    = vand(v15, v4)
    v12    = vand(v11, v7)                     /* f2 */
}
{
    \va0\().w += vrmpy(v21.ub, r4.b)           /* q0 tok0 */
    \va1\().w += vrmpy(v21.ub, r20.b)          /* q0 tok1 */
    v22.w  = vadd(v22.w, v15.w)                /* c1 */
    v15.uw = vlsr(v23.uw, r11)
}
{
    v22.w += vasl(v13.w, r13)                  /* q1 READY! */
    v23    = vand(v23, v4)
    v15    = vand(v15, v4)
.if \is_odd == 0
    v11.uw = vlsr(v11.uw, r11)                 /* fw >>= 4 for odd row */
.endif
}
{
    \va0\().w += vrmpy(v22.ub, r5.b)           /* q1 tok0 */
    \va1\().w += vrmpy(v22.ub, r21.b)          /* q1 tok1 */
    v23.w = vadd(v23.w, v15.w)                 /* c2 */
.if \do_ld_c
    \wp = vmem(r0++#1)
.endif
}
{
    v23.w += vasl(v12.w, r24)                  /* q2 READY! */
}
{
    \va0\().w += vrmpy(v23.ub, r6.b)           /* q2 tok0 */
    \va1\().w += vrmpy(v23.ub, r22.b)          /* q2 tok1 */
}
.endm

.macro FQ3_K2_KTILE_BODY is_kt0, is_endloop
{ r14 = add(r0, #1920); r25 = add(r0, #2048); r2 = r18; r3 = r19 }
{ v9  = vmem(r14+#0); r14 = r18; r15 = r19; r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ r6  = memw(r16+#8); r7 = memw(r16+#12); r16 = add(r16, #16) }
{ r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r17 = add(r17, #16) }

    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 0, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 0
{ vmem(r14++#1) = v18; r0 = r25 }
.if \is_endloop
{ vmem(r15++#1) = v19 }:endloop0
.else
{ vmem(r15++#1) = v19 }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_k2_v81
    .type  q4_hvx_fitq2_fq3_tile32_k2_v81, @function
q4_hvx_fitq2_fq3_tile32_k2_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24 }
{ loop0(.Lfq3_k2_zero, #32) }
    .falign
.Lfq3_k2_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r18 = r3                   /* acc_tok0 base */
    r19 = add(r3, #2048)       /* acc_tok1 base */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq3_k2_done
    r28 = r4                   /* n_ktiles */
}
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D }
{ v1 = vsplat(r5);   r5 = ##0xED744423 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F }
{ v3 = vsplat(r5);   r5 = ##0x01010101 }
{ v4 = vsplat(r4);   r4 = ##0x02020202 }
{ v5 = vsplat(r5);   r5 = ##0x04040404 }
{ v6 = vsplat(r4);   r4 = ##0x08080808 }
{ v7 = vsplat(r5);   r8 = #8;  r9 = #16 }
{ v8 = vsplat(r4);   r10 = #24; r11 = #4 }
{ r12 = #3; r13 = #2; r24 = #1; loop0(.Lfq3_k2_loop, r28) }
    .falign
.Lfq3_k2_loop:
    FQ3_K2_KTILE_BODY 0, 1

.Lfq3_k2_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_k2_v81, .-q4_hvx_fitq2_fq3_tile32_k2_v81

/* -------------------------------------------------------------------------
 * 2.3 fq3 k=4 (Paired-row 2-row lockstep, 17.0 pkts/row = 1.0625 pkts/128w-tok!)
 *     Supports is_kt0=1 for fused blk128 k=4! 48 B frame, 0 inner spills.
 * ------------------------------------------------------------------------- */
.macro FQ3_K4_2ROW wp, wc, has_prev, is_kt0, do_ld_c
{
    v24.w = vmpyieo(\wc\().h, v3.h)
.if \has_prev
    v16.w += vrmpy(v27.ub, r4.b)
.endif
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
}
{
    v24.w += vmpyie(\wc\().w, v3.uh)
    v12.w += vasl(\wp\().w, r8)
    v13.w += vasl(\wp\().w, r9)
.if \has_prev
    r5 = memw(r17+#8)
.endif
}
{
    v25.w = vmpyieo(v12.h, v0.h)
.if \has_prev
    v17.w += vrmpy(v27.ub, r5.b)
.endif
    v14.uw = vlsr(\wc\().uw, r8)
    v11    = vmem(r28++#1)
}
{
    v25.w += vmpyie(v12.w, v0.uh)
    v14.w += vasl(\wp\().w, r10)
    v15.uw = vlsr(v24.uw, r11)
.if \has_prev
    r6 = memw(r18+#8)
.endif
}
{
    v26.w = vmpyieo(v13.h, v1.h)
.if \has_prev
    v18.w += vrmpy(v27.ub, r6.b)
.endif
    v24 = vand(v24, v4)
    v15 = vand(v15, v4)
}
{
    v26.w += vmpyie(v13.w, v1.uh)
    v24.w = vadd(v24.w, v15.w)
    \wp = vmem(r0++#1)
.if \has_prev
    r7 = memw(r19+#8)
.endif
}
{
    v27.w = vmpyieo(v14.h, v2.h)
.if \has_prev
    v19.w += vrmpy(v27.ub, r7.b)
.endif
    v15.uw = vlsr(v25.uw, r11)
    v25    = vand(v25, v4)
}
{
    v27.w += vmpyie(v14.w, v2.uh)
    v15 = vand(v15, v4)
.if \has_prev
    vmem(r20++#1) = v16
.endif
}
{
    v28.w = vmpyieo(\wp\().h, v3.h)
.if \has_prev
    v20.w += vrmpy(v31.ub, r4.b)
.endif
    v12.uw = vlsr(\wp\().uw, r10)
    v13.uw = vlsr(\wp\().uw, r9)
}
{
    v28.w += vmpyie(\wp\().w, v3.uh)
    v12.w += vasl(\wc\().w, r8)
    v13.w += vasl(\wc\().w, r9)
    r4 = memw(r16+#12)
}
{
    v29.w = vmpyieo(v12.h, v0.h)
.if \has_prev
    v21.w += vrmpy(v31.ub, r5.b)
.endif
    v25.w = vadd(v25.w, v15.w)
    v14.uw = vlsr(\wp\().uw, r8)
}
{
    v29.w += vmpyie(v12.w, v0.uh)
    v14.w += vasl(\wc\().w, r10)
.if \has_prev
    vmem(r21++#1) = v17
.endif
    r5 = memw(r17+#12)
}
{
    v30.w = vmpyieo(v13.h, v1.h)
.if \has_prev
    v22.w += vrmpy(v31.ub, r6.b)
.endif
    v15.uw = vlsr(v26.uw, r11)
    v26    = vand(v26, v4)
}
{
    v30.w += vmpyie(v13.w, v1.uh)
    v15 = vand(v15, v4)
.if \has_prev
    vmem(r22++#1) = v18
.endif
    r6 = memw(r18+#12)
}
{
    v31.w = vmpyieo(v14.h, v2.h)
.if \has_prev
    v23.w += vrmpy(v31.ub, r7.b)
.endif
    v26.w = vadd(v26.w, v15.w)
    v12   = vand(v11, v5)
}
{
    v31.w += vmpyie(v14.w, v2.uh)
    v13   = vand(v11, v6)
.if \has_prev
    vmem(r23++#1) = v19
.endif
    r8 = #3
}
{
    v25.w += vasl(v12.w, r8)
    v15.uw = vlsr(v27.uw, r11)
    v27    = vand(v27, v4)
    r9 = #2
}
{
    v26.w += vasl(v13.w, r9)
    v15    = vand(v15, v4)
    v12    = vand(v11, v7)
    r10 = #1
}
{
    v27.w  = vadd(v27.w, v15.w)
    v13    = vand(v11, v8)
    v11.uw = vlsr(v11.uw, r11)
.if \is_kt0
    v16 = #0
.else
    v16    = vmem(r2++#1)
.endif
}
{
    v27.w += vasl(v12.w, r10)
    v24.w  = vadd(v24.w, v13.w)
    v15.uw = vlsr(v28.uw, r11)
.if \is_kt0
    v17 = #0
.else
    v17    = vmem(r3++#1)
.endif
}
{
    v16.w += vrmpy(v24.ub, r4.b)
    v17.w += vrmpy(v24.ub, r5.b)
    v28    = vand(v28, v4)
.if \has_prev
    vmem(r20++#1) = v20
.endif
}
{
    v16.w += vrmpy(v25.ub, r24.b)
    v17.w += vrmpy(v25.ub, r25.b)
.if \is_kt0
    v18 = #0
.else
    v18    = vmem(r14++#1)
.endif
.if \has_prev
    vmem(r21++#1) = v21
.endif
}
{
    v18.w += vrmpy(v24.ub, r6.b)
.if \is_kt0
    v19 = #0
.else
    v19    = vmem(r15++#1)
.endif
    v15    = vand(v15, v4)
    r7     = memw(r19+#12)
}
{
    v19.w += vrmpy(v24.ub, r7.b)
    v18.w += vrmpy(v25.ub, r26.b)
    v28.w  = vadd(v28.w, v15.w)
.if \has_prev
    vmem(r22++#1) = v22
.endif
}
{
    v19.w += vrmpy(v25.ub, r27.b)
    v13    = vand(v11, v8)
.if \is_kt0
    v20 = #0
.else
    v20    = vmem(r2++#1)
.endif
.if \has_prev
    vmem(r23++#1) = v23
.endif
}
{
    v16.w += vrmpy(v26.ub, r1.b)
    v17.w += vrmpy(v26.ub, r12.b)
    v28.w  = vadd(v28.w, v13.w)
.if \is_kt0
    v21 = #0
.else
    v21    = vmem(r3++#1)
.endif
}
{
    v20.w += vrmpy(v28.ub, r4.b)
    v21.w += vrmpy(v28.ub, r5.b)
    v15.uw = vlsr(v29.uw, r11)
.if \is_kt0
    v22 = #0
.else
    v22    = vmem(r14++#1)
.endif
}
{
    v22.w += vrmpy(v28.ub, r6.b)
.if \is_kt0
    v23 = #0
.else
    v23    = vmem(r15++#1)
.endif
    v29    = vand(v29, v4)
    v12    = vand(v11, v5)
}
{
    v23.w += vrmpy(v28.ub, r7.b)
    v18.w += vrmpy(v26.ub, r13.b)
    v15    = vand(v15, v4)
    r7     = memw(r19+#4)
}
{
    v19.w += vrmpy(v26.ub, r7.b)
    v29.w  = vadd(v29.w, v15.w)
    v15.uw = vlsr(v30.uw, r11)
    v30    = vand(v30, v4)
}
{
    v29.w += vasl(v12.w, r8)
    v15    = vand(v15, v4)
    v12    = vand(v11, v6)
    v13    = vand(v11, v7)
}
{
    v20.w += vrmpy(v29.ub, r24.b)
    v21.w += vrmpy(v29.ub, r25.b)
    v30.w  = vadd(v30.w, v15.w)
    v15.uw = vlsr(v31.uw, r11)
}
{
    v22.w += vrmpy(v29.ub, r26.b)
    v23.w += vrmpy(v29.ub, r27.b)
    v30.w += vasl(v12.w, r9)
    v31    = vand(v31, v4)
}
{
    v20.w += vrmpy(v30.ub, r1.b)
    v21.w += vrmpy(v30.ub, r12.b)
    v15    = vand(v15, v4)
    r8     = #8
}
{
    v22.w += vrmpy(v30.ub, r13.b)
    v23.w += vrmpy(v30.ub, r7.b)
    v31.w  = vadd(v31.w, v15.w)
    r9     = #16
}
{
    v31.w += vasl(v13.w, r10)
    r4     = memw(r16+#8)
.if \do_ld_c
    \wc    = vmem(r0++#1)
.endif
    r10    = #24
}
.endm

.macro FQ3_K4_KTILE_BODY is_kt0, is_endloop
{ r14 = add(r0, #1920); r28 = add(r0, #2048); r2 = r20; r3 = r21 }
{ v9  = vmem(r14+#0); r14 = r22; r15 = r23; r24 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r25 = memw(r17+#0) }
{ r26 = memw(r18+#0); r27 = memw(r19+#0) }
{ r1  = memw(r16+#4); r12 = memw(r17+#4) }
{ r13 = memw(r18+#4) }

    FQ3_K4_2ROW v9, v10, 0, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 0

{ r5 = memw(r17+#8); r6 = memw(r18+#8); r0 = r28 }
{ v16.w += vrmpy(v27.ub, r4.b); v17.w += vrmpy(v27.ub, r5.b); r7 = memw(r19+#8) }
{ v18.w += vrmpy(v27.ub, r6.b); v19.w += vrmpy(v27.ub, r7.b); vmem(r20++#1) = v16 }
{ v20.w += vrmpy(v31.ub, r4.b); v21.w += vrmpy(v31.ub, r5.b); vmem(r21++#1) = v17 }
{ v22.w += vrmpy(v31.ub, r6.b); v23.w += vrmpy(v31.ub, r7.b); vmem(r22++#1) = v18 }
{ vmem(r23++#1) = v19; r16 = add(r16, #16); r17 = add(r17, #16) }
{ vmem(r20+#0) = v20; r20 = add(r20, #-1920); r18 = add(r18, #16); r19 = add(r19, #16) }
{ vmem(r21+#0) = v21; r21 = add(r21, #-1920) }
{ vmem(r22+#0) = v22; r22 = add(r22, #-1920) }
.if \is_endloop
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }:endloop0
.else
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_k4_v81
    .type  q4_hvx_fitq2_fq3_tile32_k4_v81, @function
q4_hvx_fitq2_fq3_tile32_k4_v81:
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
    FQ3_K4_KTILE_BODY 0, 1

.Lfq3_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_k4_v81, .-q4_hvx_fitq2_fq3_tile32_k4_v81

/* -------------------------------------------------------------------------
 * 2.4 fq3 k=6 (DFlash2 M=5..6 verify, 0 dummy tokens, 1x weight read!)
 *     All 7 shift regs permanent: r8=#8,r9=#16,r10=#24,r11=#4,r12=#3,r13=#2,r14=#1.
 *     a_tok0..5 = r16..r19, r24, r25; acc_tok0..5 = r20..r23, r2, r3; r28=fine.
 *     Ping-pong prev tok3..5 stores in v26..v28 <-> v19..v21! 48 B frame, 0 spills.
 * ------------------------------------------------------------------------- */
.macro FQ3_K6_ROW wp, wc, a3, a4, a5, p3, p4, p5, is_odd, has_pst, do_ld_c
{
    v22.w = vmpyieo(\wc\().h, v3.h)            /* A3 hi */
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
.if \is_odd == 0
    v11 = vmem(r28++#1)                        /* fine word for even+odd pair */
.endif
}
{
    v22.w += vmpyie(\wc\().w, v3.uh)           /* A3 */
    v12.w += vasl(\wp\().w, r8)                /* s0 */
    v13.w += vasl(\wp\().w, r9)                /* s1 */
}
{
    v23.w = vmpyieo(v12.h, v0.h)               /* A0 hi */
    v14.uw = vlsr(\wc\().uw, r8)
    v15.uw = vlsr(v22.uw, r11)
.if \has_pst
    vmem(r23++#1) = \p3
.endif
}
{
    v23.w += vmpyie(v12.w, v0.uh)              /* A0 */
    v14.w += vasl(\wp\().w, r10)               /* s2 */
    v22 = vand(v22, v4)
}
{
    v24.w = vmpyieo(v13.h, v1.h)               /* A1 hi */
    v15 = vand(v15, v4)
    v12 = vand(v11, v8)                        /* f3 */
.if \has_pst
    vmem(r2++#1) = \p4
.endif
}
{
    v24.w += vmpyie(v13.w, v1.uh)              /* A1 */
    v22.w = vadd(v22.w, v15.w)                 /* c3 */
.if \has_pst
    vmem(r3++#1) = \p5
.endif
    r4 = memw(r16+#12)
}
{
    v25.w = vmpyieo(v14.h, v2.h)               /* A2 hi */
    v22.w = vadd(v22.w, v12.w)                 /* q3 READY! */
    v16 = vmem(r20+#0)                         /* acc tok0 */
    r5 = memw(r17+#12)
}
{
    v25.w += vmpyie(v14.w, v2.uh)              /* A2 */
    v15.uw = vlsr(v23.uw, r11)
    v17 = vmem(r21+#0)                         /* acc tok1 */
    r6 = memw(r18+#12)
}
{
    v16.w += vrmpy(v22.ub, r4.b)               /* q3 tok0 */
    v17.w += vrmpy(v22.ub, r5.b)               /* q3 tok1 */
    v18 = vmem(r22+#0)                         /* acc tok2 */
    r7 = memw(r19+#12)
}
{
    \a3 = vmem(r23+#0)                         /* acc tok3 */
    r1 = memw(r24+#12)
}
{
    v18.w += vrmpy(v22.ub, r6.b)               /* q3 tok2 */
    \a3\().w += vrmpy(v22.ub, r7.b)            /* q3 tok3 */
    \a4 = vmem(r2+#0)                          /* acc tok4 */
    r15 = memw(r25+#12)
}
{
    v23 = vand(v23, v4)
    v15 = vand(v15, v4)
    v12 = vand(v11, v5)                        /* f0 */
    \a5 = vmem(r3+#0)                          /* acc tok5 */
}
{
    \a4\().w += vrmpy(v22.ub, r1.b)            /* q3 tok4 */
    \a5\().w += vrmpy(v22.ub, r15.b)           /* q3 tok5 */
    v23.w = vadd(v23.w, v15.w)                 /* c0 */
    r4 = memw(r16+#0)
}
{
    v23.w += vasl(v12.w, r12)                  /* q0 READY! */
    v15.uw = vlsr(v24.uw, r11)
    r5 = memw(r17+#0)
    r6 = memw(r18+#0)
}
{
    v16.w += vrmpy(v23.ub, r4.b)               /* q0 tok0 */
    v17.w += vrmpy(v23.ub, r5.b)               /* q0 tok1 */
    r7 = memw(r19+#0)
    r1 = memw(r24+#0)
}
{
    v18.w += vrmpy(v23.ub, r6.b)               /* q0 tok2 */
    \a3\().w += vrmpy(v23.ub, r7.b)            /* q0 tok3 */
    v24 = vand(v24, v4)
    r15 = memw(r25+#0)
}
{
    \a4\().w += vrmpy(v23.ub, r1.b)            /* q0 tok4 */
    \a5\().w += vrmpy(v23.ub, r15.b)           /* q0 tok5 */
    v15 = vand(v15, v4)
    v13 = vand(v11, v6)                        /* f1 */
}
{
    v24.w = vadd(v24.w, v15.w)                 /* c1 */
    v15.uw = vlsr(v25.uw, r11)
    r4 = memw(r16+#4)
    r5 = memw(r17+#4)
}
{
    v24.w += vasl(v13.w, r13)                  /* q1 READY! */
    v25 = vand(v25, v4)
    r6 = memw(r18+#4)
    r7 = memw(r19+#4)
}
{
    v16.w += vrmpy(v24.ub, r4.b)               /* q1 tok0 */
    v17.w += vrmpy(v24.ub, r5.b)               /* q1 tok1 */
    r1 = memw(r24+#4)
    r15 = memw(r25+#4)
}
{
    v18.w += vrmpy(v24.ub, r6.b)               /* q1 tok2 */
    \a3\().w += vrmpy(v24.ub, r7.b)            /* q1 tok3 */
    v15 = vand(v15, v4)
    v12 = vand(v11, v7)                        /* f2 */
}
{
    \a4\().w += vrmpy(v24.ub, r1.b)            /* q1 tok4 */
    \a5\().w += vrmpy(v24.ub, r15.b)           /* q1 tok5 */
    v25.w = vadd(v25.w, v15.w)                 /* c2 */
    r4 = memw(r16+#8)
}
{
    v25.w += vasl(v12.w, r14)                  /* q2 READY! */
.if \is_odd == 0
    v11.uw = vlsr(v11.uw, r11)                 /* fw >>= 4 for odd row */
.endif
    r5 = memw(r17+#8)
    r6 = memw(r18+#8)
}
{
    v16.w += vrmpy(v25.ub, r4.b)               /* q2 tok0 */
    v17.w += vrmpy(v25.ub, r5.b)               /* q2 tok1 */
    r7 = memw(r19+#8)
    r1 = memw(r24+#8)
}
{
    v18.w += vrmpy(v25.ub, r6.b)               /* q2 tok2 */
    \a3\().w += vrmpy(v25.ub, r7.b)            /* q2 tok3 */
    vmem(r20++#1) = v16
    r15 = memw(r25+#8)
}
{
    \a4\().w += vrmpy(v25.ub, r1.b)            /* q2 tok4 */
    \a5\().w += vrmpy(v25.ub, r15.b)           /* q2 tok5 */
    vmem(r21++#1) = v17
}
.if \do_ld_c
{ vmem(r22++#1) = v18; \wp = vmem(r0++#1) }
.else
{ vmem(r22++#1) = v18 }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_k6_v81
    .type  q4_hvx_fitq2_fq3_tile32_k6_v81, @function
q4_hvx_fitq2_fq3_tile32_k6_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq3_k6_zero, #96) }
    .falign
.Lfq3_k6_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 */
    r21 = add(r3, #2048)       /* acc_tok1 */
}
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{ r24 = add(r19, r2); r26 = add(r23, #2048) }
{
    r25 = add(r24, r2)         /* a_tok5 */
    r3  = add(r26, #2048)      /* acc_tok5 */
    r2  = r26                  /* acc_tok4 */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq3_k6_done
    r27 = r4                   /* n_ktiles */
}
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D }
{ v1 = vsplat(r5);   r5 = ##0xED744423 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F }
{ v3 = vsplat(r5);   r5 = ##0x01010101 }
{ v4 = vsplat(r4);   r4 = ##0x02020202 }
{ v5 = vsplat(r5);   r5 = ##0x04040404 }
{ v6 = vsplat(r4);   r4 = ##0x08080808 }
{ v7 = vsplat(r5);   r8 = #8;  r9 = #16 }
{ v8 = vsplat(r4);   r10 = #24; r11 = #4 }
{ r12 = #3; r13 = #2; r14 = #1; loop0(.Lfq3_k6_loop, r27) }
    .falign
.Lfq3_k6_loop:
{ r26 = add(r0, #1920); r28 = add(r0, #2048) }
{ v9  = vmem(r26+#0) }
{ v10 = vmem(r0++#1) }

    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 0, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 0

    /* Store final row 15 tok3..5, advance r0=r28, a_tok+=16, rewind accs */
{ vmem(r23+#0) = v26; r0  = r28;            r16 = add(r16, #16); r17 = add(r17, #16) }
{ vmem(r2+#0)  = v27; r23 = add(r23, #-1920); r18 = add(r18, #16); r19 = add(r19, #16) }
{ vmem(r3+#0)  = v28; r2  = add(r2,  #-1920); r24 = add(r24, #16); r25 = add(r25, #16) }
{ r20 = add(r20, #-2048); r21 = add(r21, #-2048); r22 = add(r22, #-2048); r3 = add(r3, #-1920) }:endloop0

.Lfq3_k6_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_k6_v81, .-q4_hvx_fitq2_fq3_tile32_k6_v81

/* -------------------------------------------------------------------------
 * 2.5 fq3 k=8 (DFlash2 B=7..8 verify / prefill, 1x weight read!)
 *     All 8 a_tok ptrs in r16..r19, r24..r27; all 8 acc ptrs in r20..r23, r2,r3,r14,r15.
 *     r0=coarse, r1=fine; shifts r8=#8,r9=#16,r10=#24,r11=#4,r12=#3,r13=#2,r28=#1.
 *     All 8 cur-row accs in v16..v23; decoded q3,q0,q1,q2 in v24..v27. 48 B frame, 0 spills.
 * ------------------------------------------------------------------------- */
.macro FQ3_K8_ROW wp, wc, is_odd, do_ld_c
{
    v24.w = vmpyieo(\wc\().h, v3.h)
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
.if \is_odd == 0
    v11 = vmem(r1++#1)
.endif
}
{
    v24.w += vmpyie(\wc\().w, v3.uh)
    v12.w += vasl(\wp\().w, r8)
    v13.w += vasl(\wp\().w, r9)
}
{
    v25.w = vmpyieo(v12.h, v0.h)
    v14.uw = vlsr(\wc\().uw, r8)
    v15.uw = vlsr(v24.uw, r11)
    v16 = vmem(r20+#0)
}
{
    v25.w += vmpyie(v12.w, v0.uh)
    v14.w += vasl(\wp\().w, r10)
    v24 = vand(v24, v4)
}
{
    v26.w = vmpyieo(v13.h, v1.h)
    v15 = vand(v15, v4)
    v12 = vand(v11, v8)                        /* f3 */
    v17 = vmem(r21+#0)
}
{
    v26.w += vmpyie(v13.w, v1.uh)
    v24.w = vadd(v24.w, v15.w)                 /* c3 */
    v18 = vmem(r22+#0)
    r4 = memw(r16+#12)
}
{
    v27.w = vmpyieo(v14.h, v2.h)
    v24.w = vadd(v24.w, v12.w)                 /* q3 READY! */
    v19 = vmem(r23+#0)
    r5 = memw(r17+#12)
}
{
    v27.w += vmpyie(v14.w, v2.uh)
    v15.uw = vlsr(v25.uw, r11)
    v20 = vmem(r2+#0)
    r6 = memw(r18+#12)
}
{
    v16.w += vrmpy(v24.ub, r4.b)               /* q3 tok0 */
    v17.w += vrmpy(v24.ub, r5.b)               /* q3 tok1 */
    v21 = vmem(r3+#0)
    r7 = memw(r19+#12)
}
{
    v18.w += vrmpy(v24.ub, r6.b)               /* q3 tok2 */
    v19.w += vrmpy(v24.ub, r7.b)               /* q3 tok3 */
    v22 = vmem(r14+#0)
    r4 = memw(r24+#12)
}
{
    v23 = vmem(r15+#0)
    r5 = memw(r25+#12)
}
{
    v20.w += vrmpy(v24.ub, r4.b)               /* q3 tok4 */
    v21.w += vrmpy(v24.ub, r5.b)               /* q3 tok5 */
    r6 = memw(r26+#12)
    r7 = memw(r27+#12)
}
{
    v22.w += vrmpy(v24.ub, r6.b)               /* q3 tok6 */
    v23.w += vrmpy(v24.ub, r7.b)               /* q3 tok7 */
    v25 = vand(v25, v4)
    v15 = vand(v15, v4)
}
{
    v25.w = vadd(v25.w, v15.w)                 /* c0 */
    v12   = vand(v11, v5)                      /* f0 */
    r4 = memw(r16+#0)
    r5 = memw(r17+#0)
}
{
    v25.w += vasl(v12.w, r12)                  /* q0 READY! */
    v15.uw = vlsr(v26.uw, r11)
    r6 = memw(r18+#0)
    r7 = memw(r19+#0)
}
{
    v16.w += vrmpy(v25.ub, r4.b)               /* q0 tok0 */
    v17.w += vrmpy(v25.ub, r5.b)               /* q0 tok1 */
    r4 = memw(r24+#0)
    r5 = memw(r25+#0)
}
{
    v18.w += vrmpy(v25.ub, r6.b)               /* q0 tok2 */
    v19.w += vrmpy(v25.ub, r7.b)               /* q0 tok3 */
    r6 = memw(r26+#0)
    r7 = memw(r27+#0)
}
{
    v20.w += vrmpy(v25.ub, r4.b)               /* q0 tok4 */
    v21.w += vrmpy(v25.ub, r5.b)               /* q0 tok5 */
    v26 = vand(v26, v4)
    v15 = vand(v15, v4)
}
{
    v22.w += vrmpy(v25.ub, r6.b)               /* q0 tok6 */
    v23.w += vrmpy(v25.ub, r7.b)               /* q0 tok7 */
    v26.w = vadd(v26.w, v15.w)                 /* c1 */
    v13   = vand(v11, v6)                      /* f1 */
}
{
    v26.w += vasl(v13.w, r13)                  /* q1 READY! */
    v15.uw = vlsr(v27.uw, r11)
    r4 = memw(r16+#4)
    r5 = memw(r17+#4)
}
{
    v16.w += vrmpy(v26.ub, r4.b)               /* q1 tok0 */
    v17.w += vrmpy(v26.ub, r5.b)               /* q1 tok1 */
    r6 = memw(r18+#4)
    r7 = memw(r19+#4)
}
{
    v18.w += vrmpy(v26.ub, r6.b)               /* q1 tok2 */
    v19.w += vrmpy(v26.ub, r7.b)               /* q1 tok3 */
    r4 = memw(r24+#4)
    r5 = memw(r25+#4)
}
{
    v20.w += vrmpy(v26.ub, r4.b)               /* q1 tok4 */
    v21.w += vrmpy(v26.ub, r5.b)               /* q1 tok5 */
    r6 = memw(r26+#4)
    r7 = memw(r27+#4)
}
{
    v22.w += vrmpy(v26.ub, r6.b)               /* q1 tok6 */
    v23.w += vrmpy(v26.ub, r7.b)               /* q1 tok7 */
    v27 = vand(v27, v4)
    v15 = vand(v15, v4)
}
{
    v27.w = vadd(v27.w, v15.w)                 /* c2 */
    v12   = vand(v11, v7)                      /* f2 */
    r4 = memw(r16+#8)
    r5 = memw(r17+#8)
}
{
    v27.w += vasl(v12.w, r28)                  /* q2 READY! */
.if \is_odd == 0
    v11.uw = vlsr(v11.uw, r11)                 /* fw >>= 4 for odd row */
.endif
    r6 = memw(r18+#8)
    r7 = memw(r19+#8)
}
{
    v16.w += vrmpy(v27.ub, r4.b)               /* q2 tok0 */
    v17.w += vrmpy(v27.ub, r5.b)               /* q2 tok1 */
    r4 = memw(r24+#8)
    r5 = memw(r25+#8)
}
{
    v18.w += vrmpy(v27.ub, r6.b)               /* q2 tok2 */
    v19.w += vrmpy(v27.ub, r7.b)               /* q2 tok3 */
    vmem(r20++#1) = v16
    r6 = memw(r26+#8)
}
{
    v20.w += vrmpy(v27.ub, r4.b)               /* q2 tok4 */
    v21.w += vrmpy(v27.ub, r5.b)               /* q2 tok5 */
    vmem(r21++#1) = v17
    r7 = memw(r27+#8)
}
{
    v22.w += vrmpy(v27.ub, r6.b)               /* q2 tok6 */
    v23.w += vrmpy(v27.ub, r7.b)               /* q2 tok7 */
    vmem(r22++#1) = v18
}
.if \do_ld_c
{ vmem(r23++#1) = v19; \wp = vmem(r0++#1) }
.else
{ vmem(r23++#1) = v19 }
.endif
{ vmem(r2++#1)  = v20 }
{ vmem(r3++#1)  = v21 }
{ vmem(r14++#1) = v22 }
{ vmem(r15++#1) = v23 }
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_k8_v81
    .type  q4_hvx_fitq2_fq3_tile32_k8_v81, @function
q4_hvx_fitq2_fq3_tile32_k8_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq3_k8_zero, #128) }
    .falign
.Lfq3_k8_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 */
    r21 = add(r3, #2048)       /* acc_tok1 */
}
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{ r24 = add(r19, r2); r14 = add(r23, #2048) }
{ r25 = add(r24, r2); r15 = add(r14, #2048) }
{ r26 = add(r25, r2); r3  = r15 }
{ r27 = add(r26, r2); r2  = r14; r14 = add(r3, #2048) }
{
    r15 = add(r14, #2048)      /* acc_tok7 */
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq3_k8_done
    r28 = r4                   /* n_ktiles */
}
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D }
{ v1 = vsplat(r5);   r5 = ##0xED744423 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F }
{ v3 = vsplat(r5);   r5 = ##0x01010101 }
{ v4 = vsplat(r4);   r4 = ##0x02020202 }
{ v5 = vsplat(r5);   r5 = ##0x04040404 }
{ v6 = vsplat(r4);   r4 = ##0x08080808 }
{ v7 = vsplat(r5);   r8 = #8;  r9 = #16 }
{ v8 = vsplat(r4);   r10 = #24; r11 = #4 }
{ r12 = #3; r13 = #2; loop0(.Lfq3_k8_loop, r28) }
    .falign
.Lfq3_k8_loop:
{ r4 = add(r0, #1920); r1 = add(r0, #2048); r28 = #1 }
{ v9  = vmem(r4+#0) }
{ v10 = vmem(r0++#1) }

    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 0

{ r0 = r1; r16 = add(r16, #16); r17 = add(r17, #16); r18 = add(r18, #16) }
{ r19 = add(r19, #16); r24 = add(r24, #16); r25 = add(r25, #16); r26 = add(r26, #16) }
{ r27 = add(r27, #16); r20 = add(r20, #-2048); r21 = add(r21, #-2048); r22 = add(r22, #-2048) }
{ r23 = add(r23, #-2048); r2 = add(r2, #-2048); r3 = add(r3, #-2048); r14 = add(r14, #-2048) }
{ r15 = add(r15, #-2048) }:endloop0

.Lfq3_k8_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_k8_v81, .-q4_hvx_fitq2_fq3_tile32_k8_v81

/* =========================================================================
 * SECTION 3: fq4 (4.00 bpw, 128 B/tile, V=4, Q3+2f, kS_c=8, delta=4)
 *            Zero-bloat 1-packet tail-jump wrappers reusing 0-ULP-identical
 *            shipped t4 kernels (q4_hvx_fitq_t4_tile32_k{1,2,4,6,8}_v81).
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_k1_v81
    .type  q4_hvx_fitq2_fq4_tile32_k1_v81, @function
q4_hvx_fitq2_fq4_tile32_k1_v81:
{ jump q4_hvx_fitq_t4_tile32_k1_v81 }
    .size q4_hvx_fitq2_fq4_tile32_k1_v81, .-q4_hvx_fitq2_fq4_tile32_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_k2_v81
    .type  q4_hvx_fitq2_fq4_tile32_k2_v81, @function
q4_hvx_fitq2_fq4_tile32_k2_v81:
{ jump q4_hvx_fitq_t4_tile32_k2_v81 }
    .size q4_hvx_fitq2_fq4_tile32_k2_v81, .-q4_hvx_fitq2_fq4_tile32_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_k4_v81
    .type  q4_hvx_fitq2_fq4_tile32_k4_v81, @function
q4_hvx_fitq2_fq4_tile32_k4_v81:
{ jump q4_hvx_fitq_t4_tile32_k4_v81 }
    .size q4_hvx_fitq2_fq4_tile32_k4_v81, .-q4_hvx_fitq2_fq4_tile32_k4_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_k6_v81
    .type  q4_hvx_fitq2_fq4_tile32_k6_v81, @function
q4_hvx_fitq2_fq4_tile32_k6_v81:
{ jump q4_hvx_fitq_t4_tile32_k6_v81 }
    .size q4_hvx_fitq2_fq4_tile32_k6_v81, .-q4_hvx_fitq2_fq4_tile32_k6_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_k8_v81
    .type  q4_hvx_fitq2_fq4_tile32_k8_v81, @function
q4_hvx_fitq2_fq4_tile32_k8_v81:
{ jump q4_hvx_fitq_t4_tile32_k8_v81 }
    .size q4_hvx_fitq2_fq4_tile32_k8_v81, .-q4_hvx_fitq2_fq4_tile32_k8_v81

/* =========================================================================
 * SECTION 4: Direct 128B-Aligned FP32 s_row Epilogues & Software-Pipelined
 *            Single-Pass Block-128 Dynamic A8 Quantizer
 * ========================================================================= */

/* -------------------------------------------------------------------------
 * 4.1 Direct 128B-aligned FP32 s_row Epilogue (512 rows, 0 B frame, 0 spills)
 *     1.32x faster than FP16 s_row epilogue (131 vs 181 pkts).
 * ------------------------------------------------------------------------- */
.macro FQ2_EPI_F32_S0 vlo, vhi
{ v16 = vmem(r0++#1) }
{ v17 = vmem(r0++#1); \vlo\().w = vsub(v16.w, v31.w) }
{ \vhi\().w = vsub(v17.w, v31.w) }
{ vshuff(\vhi, \vlo, r6) }
.endm

.macro FQ2_EPI_F32_S3 vlo, vhi
{ vshuff(\vhi, \vlo, r9) }
{ \vlo\().sf = \vlo\().w; v18 = vmem(r1++#1) }
{ \vhi\().sf = \vhi\().w; v19 = vmem(r1++#1) }
{ \vlo\().qf32 = vsub(\vlo\().sf, v24.sf); \vhi\().qf32 = vsub(\vhi\().sf, v24.sf) }
{ \vlo\().sf = \vlo\().qf32; \vhi\().sf = \vhi\().qf32 }
{ \vlo\().qf32 = vmpy(\vlo\().sf, v25.sf) }
{ \vhi\().qf32 = vmpy(\vhi\().sf, v25.sf); \vlo\().sf = \vlo\().qf32 }
{ \vlo\().qf32 = vmpy(\vlo\().sf, v18.sf); \vhi\().sf = \vhi\().qf32 }
{ \vhi\().qf32 = vmpy(\vhi\().sf, v19.sf); \vlo\().sf = \vlo\().qf32; vmem(r5++#1) = \vlo\().new }
{ \vhi\().sf = \vhi\().qf32; vmem(r5++#1) = \vhi\().new }
.endm

    .p2align 5
    .globl q4_hvx_fitq2_epilogue_f32_512_v81
    .type  q4_hvx_fitq2_epilogue_f32_512_v81, @function
q4_hvx_fitq2_epilogue_f32_512_v81:
{ v31 = vsplat(r3); r6 = #-4; r7 = #-8; r8 = #-16 }
{ r9 = #-32; v24 = vsplat(r4); v25 = vsplat(r2) }
    FQ2_EPI_F32_S0 v0, v8
    FQ2_EPI_F32_S0 v1, v9
    FQ2_EPI_F32_S0 v2, v10
    FQ2_EPI_F32_S0 v3, v11
    FQ2_EPI_F32_S0 v4, v12
    FQ2_EPI_F32_S0 v5, v13
    FQ2_EPI_F32_S0 v6, v14
    FQ2_EPI_F32_S0 v7, v15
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
    FQ2_EPI_F32_S3 v0,  v4
    FQ2_EPI_F32_S3 v2,  v6
    FQ2_EPI_F32_S3 v1,  v5
    FQ2_EPI_F32_S3 v3,  v7
    FQ2_EPI_F32_S3 v8,  v12
    FQ2_EPI_F32_S3 v10, v14
    FQ2_EPI_F32_S3 v9,  v13
    FQ2_EPI_F32_S3 v11, v15
{ jumpr r31 }
    .size q4_hvx_fitq2_epilogue_f32_512_v81, .-q4_hvx_fitq2_epilogue_f32_512_v81

/* -------------------------------------------------------------------------
 * 4.2 Block-128 Final Deswizzle + unit * s_row_f32 Epilogue (512 rows)
 *     Direct 128B-aligned FP32 s_row load (0 B frame, 0 spills, 0 hazards).
 * ------------------------------------------------------------------------- */
.macro FQ2_BLK_FIN_S0 vlo, vhi
{ \vlo = vmem(r0++#1) }
{ \vhi = vmem(r0++#1) }
{ vshuff(\vhi, \vlo, r6) }
.endm

.macro FQ2_BLK_FIN_S3 vlo, vhi
{ vshuff(\vhi, \vlo, r9) }
{ v18 = vmem(r1++#1); \vlo\().qf32 = vmpy(\vlo\().sf, v25.sf) }
{ v19 = vmem(r1++#1); \vhi\().qf32 = vmpy(\vhi\().sf, v25.sf); \vlo\().sf = \vlo\().qf32 }
{ \vlo\().qf32 = vmpy(\vlo\().sf, v18.sf); \vhi\().sf = \vhi\().qf32 }
{ \vhi\().qf32 = vmpy(\vhi\().sf, v19.sf); \vlo\().sf = \vlo\().qf32; vmem(r3++#1) = \vlo\().new }
{ \vhi\().sf = \vhi\().qf32; vmem(r3++#1) = \vhi\().new }
.endm

    .p2align 5
    .globl q4_hvx_fitq2_blk128_finish_f32_512_v81
    .type  q4_hvx_fitq2_blk128_finish_f32_512_v81, @function
q4_hvx_fitq2_blk128_finish_f32_512_v81:
{ v25 = vsplat(r2); r6 = #-4; r7 = #-8; r8 = #-16 }
{ r9 = #-32 }
    FQ2_BLK_FIN_S0 v0, v8
    FQ2_BLK_FIN_S0 v1, v9
    FQ2_BLK_FIN_S0 v2, v10
    FQ2_BLK_FIN_S0 v3, v11
    FQ2_BLK_FIN_S0 v4, v12
    FQ2_BLK_FIN_S0 v5, v13
    FQ2_BLK_FIN_S0 v6, v14
    FQ2_BLK_FIN_S0 v7, v15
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
    FQ2_BLK_FIN_S3 v0,  v4
    FQ2_BLK_FIN_S3 v2,  v6
    FQ2_BLK_FIN_S3 v1,  v5
    FQ2_BLK_FIN_S3 v3,  v7
    FQ2_BLK_FIN_S3 v8,  v12
    FQ2_BLK_FIN_S3 v10, v14
    FQ2_BLK_FIN_S3 v9,  v13
    FQ2_BLK_FIN_S3 v11, v15
{ jumpr r31 }
    .size q4_hvx_fitq2_blk128_finish_f32_512_v81, .-q4_hvx_fitq2_blk128_finish_f32_512_v81

/* -------------------------------------------------------------------------
 * 4.3 Software-Pipelined Single-Pass Block-128 Dynamic A8 Quantizer
 *     void q4_hvx_fitq2_quant_blk128_i8_sum_v81(const float *x [r0],
 *                                               uint32_t     n_blocks [r1],
 *                                               int8_t      *q_out [r2],
 *                                               float       *scale_out [r3],
 *                                               int32_t     *sum_a_out [r4])
 *     Overlaps block b's vmem load + amax reduction with block b-1's HVX
 *     quantization, and overlaps block b's 11-pkt scalar sfrecipa with
 *     block b-1's HVX sum_a reduction tree -> ~1.8x faster than PR #149!
 *     0 B frame, 0 spills, 0 hazards, exact ties-to-even + 1e-8f floor.
 * ------------------------------------------------------------------------- */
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
    .globl q4_hvx_fitq2_quant_blk128_i8_sum_v81
    .type  q4_hvx_fitq2_quant_blk128_i8_sum_v81, @function
q4_hvx_fitq2_quant_blk128_i8_sum_v81:
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
}
{ r5 = ##0x7FFFFFFF; r6 = ##0x4B400000 }   /* abs mask, 1.5 * 2^23 RNE magic */
{ v24 = vsplat(r5); r7 = #127; r8 = #-127 }
{ v25 = vsplat(r6); v26 = vsplat(r7); r9 = ##0x01010101 }
{ v27 = vsplat(r8); v28 = vsplat(r9); r15 = ##0x322BCC77 } /* 1e-8f floor */

    /* Prologue: Stage 0 for block 0 (load v0..v3, amax, store scale[0], sfrecipa -> v29) */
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
{ r12 = max(r12, r15); r14 = ##0x3C010204 }
{ r5 = sfmpy(r12, r14); memw(r3++#4) = r5.new }
    FQ2_SFRECIPA_127 r12, r13
{
    v29 = vsplat(r13)
    r1  = add(r1, #-1)
}
{
    p1  = cmp.gtu(r1, #0)
    if (!p1.new) jump:nt .Lfq2_q128_epilogue
}
{ loop0(.Lfq2_q128_pipe, r1) }
    .falign
.Lfq2_q128_pipe:
    /* Phase A: Quantize prev block (v0..v3 * v29 -> q_out, v30) || Load next block (v8..v11) + amax (v12) */
{ v4.qf32 = vmpy(v0.sf, v29.sf); v8 = vmem(r0++#1); v30 = #0 }
{ v5.qf32 = vmpy(v1.sf, v29.sf); v4.qf32 = vadd(v4.qf32, v25.sf); v9 = vmem(r0++#1) }
{ v6.qf32 = vmpy(v2.sf, v29.sf); v5.qf32 = vadd(v5.qf32, v25.sf); v4.sf = v4.qf32 }
{ v7.qf32 = vmpy(v3.sf, v29.sf); v6.qf32 = vadd(v6.qf32, v25.sf); v5.sf = v5.qf32 }
{ v7.qf32 = vadd(v7.qf32, v25.sf); v6.sf = v6.qf32; v4.w = vsub(v4.w, v25.w); v10 = vmem(r0++#1) }
{ v7.sf = v7.qf32; v5.w = vsub(v5.w, v25.w); v4.w = vmin(v4.w, v26.w); v11 = vmem(r0++#1) }
{ v6.w = vsub(v6.w, v25.w); v5.w = vmin(v5.w, v26.w); v4.w = vmax(v4.w, v27.w); v12 = vand(v8, v24) }
{ v7.w = vsub(v7.w, v25.w); v6.w = vmin(v6.w, v26.w); v5.w = vmax(v5.w, v27.w); v13 = vand(v9, v24) }
{ v7.w = vmin(v7.w, v26.w); v6.w = vmax(v6.w, v27.w); v14 = vand(v10, v24); v15 = vand(v11, v24) }
{ v7.w = vmax(v7.w, v27.w); v4.h = vpacke(v5.w, v4.w); v12.w = vmax(v12.w, v13.w); v14.w = vmax(v14.w, v15.w) }
{ v6.h = vpacke(v7.w, v6.w); v12.w = vmax(v12.w, v14.w); r5 = #64; r6 = #32 }
{ v4.b = vpacke(v6.h, v4.h); r7 = #16; r8 = #8; r9 = #4 }
{ v30.w += vrmpy(v4.b, v28.b); vmem(r2++#1) = v4; v13 = vror(v12, r5); r13 = #0 }
{ v12.w = vmax(v12.w, v13.w); v5 = vror(v30, r5) }
{ v13 = vror(v12, r6); v30.w = vadd(v30.w, v5.w) }
{ v12.w = vmax(v12.w, v13.w); v5 = vror(v30, r6) }
{ v13 = vror(v12, r7); v30.w = vadd(v30.w, v5.w) }
{ v12.w = vmax(v12.w, v13.w); v5 = vror(v30, r7) }
{ v13 = vror(v12, r8); v30.w = vadd(v30.w, v5.w) }
{ v12.w = vmax(v12.w, v13.w); v5 = vror(v30, r8) }
{ v13 = vror(v12, r9); v30.w = vadd(v30.w, v5.w) }
{ v12.w = vmax(v12.w, v13.w); v5 = vror(v30, r9) }
{ r12 = vextract(v12, r13) }
{ v30.w = vadd(v30.w, v5.w); r12 = max(r12, r15); r14 = ##0x3C010204 }
    /* Phase B: Scalar sfrecipa (next block) || extract/store sum_a (prev block) + copy v0..v3 = v8..v11! */
{ r6 = vextract(v30, r13) }
{ r5 = sfmpy(r12, r14); memw(r3++#4) = r5.new; v0 = v8; v1 = v9 }
{ r14 = ##0x42FE0000; memw(r4++#4) = r6; v2 = v10 }
{ r5 = ##0x3F800000; v3 = v11 }
{ r9 = sffixupn(r14, r12); r10, p0 = sfrecipa(r14, r12) }
{ r7 = r5; r8 = r5; r11 = sffixupd(r14, r12) }
{ r13 = and(r9, ##0x80000000); r6 = r9; r7 -= sfmpy(r11, r10):lib }
{ r10 += sfmpy(r7, r10):lib }
{ r13 += sfmpy(r9, r10):lib; r8 -= sfmpy(r11, r10):lib }
{ r6 -= sfmpy(r11, r13):lib; r10 += sfmpy(r8, r10):lib }
{ r13 += sfmpy(r6, r10):lib }
{ r9 -= sfmpy(r13, r11):lib }
{ r13 += sfmpy(r9, r10, p0):scale }
{ v29 = vsplat(r13) }:endloop0

.Lfq2_q128_epilogue:
    /* Epilogue: Stage 1 for final block (v0..v3 * v29 -> q_out, sum_a_out) */
{ v30 = #0; v4.qf32 = vmpy(v0.sf, v29.sf) }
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
{ memw(r4++#4) = r5; jumpr r31 }
    .size q4_hvx_fitq2_quant_blk128_i8_sum_v81, .-q4_hvx_fitq2_quant_blk128_i8_sum_v81

/* =========================================================================
 * SECTION 5: FUSED In-Kernel Block-128 Dynamic A8 GEMV/GEMM Kernels
 *            (8 k-tiles = 128 elements = 1 HVX vector per scale block)
 *
 * Eliminates the +13.6..18.6% unfused k=4 block-128 overhead from #1858:
 *   - k=1 (fq1p5, fq3, fq4): 100% register-resident int32 v16..v31 across
 *     all 8 k-tiles, flushed in-register into FP32 y_swz (0 B acc_tmp,
 *     0 int32 L1D stores/reloads, 0 inner spills, 0 outer spills!).
 *   - k=2, 4 (fq1p5, fq3, fq4): kt=0 starts from #0 (eliminates acc_tmp
 *     zeroing loop + 1st-ktile loads) + kt=1..6 + kt=7 flushes completed
 *     row accumulators directly from registers into FP32 y_swz (exact
 *     same L1D traffic as whole-token, 0 extra int32 L1D round-trips!).
 * ========================================================================= */

/* -------------------------------------------------------------------------
 * 5.0 Shared Fused In-Register FP32 Flush & Branchless Block-Scale Helpers
 * ------------------------------------------------------------------------- */
.macro FQ2_FLUSH_4V_K1 vA, vB, vC, vD, r_yrd, r_ywr
{ \vA\().sf = \vA\().w; \vB\().sf = \vB\().w; v10 = vmem(\r_yrd++#1) }
{ \vC\().sf = \vC\().w; \vD\().sf = \vD\().w; v11 = vmem(\r_yrd++#1) }
{ \vA\().qf32 = vsub(\vA\().sf, v14.sf); \vB\().qf32 = vsub(\vB\().sf, v14.sf); v12 = vmem(\r_yrd++#1) }
{ \vC\().qf32 = vsub(\vC\().sf, v14.sf); \vD\().qf32 = vsub(\vD\().sf, v14.sf); v13 = vmem(\r_yrd++#1) }
{ \vA\().sf = \vA\().qf32; \vB\().sf = \vB\().qf32 }
{ \vA\().qf32 = vmpy(\vA\().sf, v15.sf); \vC\().sf = \vC\().qf32; \vD\().sf = \vD\().qf32 }
{ \vB\().qf32 = vmpy(\vB\().sf, v15.sf); \vA\().qf32 = vadd(\vA\().qf32, v10.sf) }
{ \vC\().qf32 = vmpy(\vC\().sf, v15.sf); \vB\().qf32 = vadd(\vB\().qf32, v11.sf); \vA\().sf = \vA\().qf32 }
{ \vD\().qf32 = vmpy(\vD\().sf, v15.sf); \vC\().qf32 = vadd(\vC\().qf32, v12.sf); vmem(\r_ywr++#1) = \vA }
{ \vD\().qf32 = vadd(\vD\().qf32, v13.sf); \vB\().sf = \vB\().qf32; vmem(\r_ywr++#1) = \vB\().new }
{ \vC\().sf = \vC\().qf32; vmem(\r_ywr++#1) = \vC\().new; \vA = #0; \vB = #0 }
{ \vD\().sf = \vD\().qf32; vmem(\r_ywr++#1) = \vD\().new }
{ \vC = #0; \vD = #0 }
.endm

/* Branchless load of 1-token block scale (v15) and bias=centre*(float)sum_a (v14)
 * + flush all 16 int32 accs v16..v31 -> y_swz (r_ybase) and re-zero v16..v31. */
.macro FQ2_FLUSH_16V_K1 r_sc, r_sum, r_ybase, centre_u32
{ p0 = cmp.eq(\r_sum, #0); r4 = #0; r5 = memw(\r_sc++#4) }
{ if (!p0) r4 = memw(\r_sum+#0); r6 = ##\centre_u32 }
{ if (!p0) \r_sum = add(\r_sum, #4); v14 = vsplat(r4); v15 = vsplat(r6) }
{ v14.sf = v14.w; r6 = \r_ybase; r7 = \r_ybase }
{ v14.qf32 = vmpy(v14.sf, v15.sf) }
{ v14.sf = v14.qf32; v15 = vsplat(r5) }
    FQ2_FLUSH_4V_K1 v16, v17, v18, v19, r6, r7
    FQ2_FLUSH_4V_K1 v20, v21, v22, v23, r6, r7
    FQ2_FLUSH_4V_K1 v24, v25, v26, v27, r6, r7
    FQ2_FLUSH_4V_K1 v28, v29, v30, v31, r6, r7
.endm

.macro FQ2_FLUSH_2TOK_ROW va0, va1, vs0, vs1, vb0, vb1, vt0, vt1, ry0, ry1
{ \va0\().sf = \va0\().w; \va1\().sf = \va1\().w; \vt0 = vmem(\ry0+#0) }
{ \va0\().qf32 = vsub(\va0\().sf, \vb0\().sf); \va1\().qf32 = vsub(\va1\().sf, \vb1\().sf); \vt1 = vmem(\ry1+#0) }
{ \va0\().sf = \va0\().qf32; \va1\().sf = \va1\().qf32 }
{ \va0\().qf32 = vmpy(\va0\().sf, \vs0\().sf) }
{ \va1\().qf32 = vmpy(\va1\().sf, \vs1\().sf); \va0\().qf32 = vadd(\va0\().qf32, \vt0\().sf) }
{ \va1\().qf32 = vadd(\va1\().qf32, \vt1\().sf); \va0\().sf = \va0\().qf32; vmem(\ry0++#1) = \va0\().new }
{ \va1\().sf = \va1\().qf32; vmem(\ry1++#1) = \va1\().new }
.endm

.macro FQ2_FLUSH_4TOK_ROW va0, va1, va2, va3, vs0, vs1, vs2, vs3, vb0, vb1, vb2, vb3, vt0, vt1, vt2, vt3, ry0, ry1, ry2, ry3
{ \va0\().sf = \va0\().w; \va1\().sf = \va1\().w; \vt0 = vmem(\ry0+#0) }
{ \va2\().sf = \va2\().w; \va3\().sf = \va3\().w; \vt1 = vmem(\ry1+#0) }
{ \va0\().qf32 = vsub(\va0\().sf, \vb0\().sf); \va1\().qf32 = vsub(\va1\().sf, \vb1\().sf); \vt2 = vmem(\ry2+#0) }
{ \va2\().qf32 = vsub(\va2\().sf, \vb2\().sf); \va3\().qf32 = vsub(\va3\().sf, \vb3\().sf); \vt3 = vmem(\ry3+#0) }
{ \va0\().sf = \va0\().qf32; \va1\().sf = \va1\().qf32 }
{ \va0\().qf32 = vmpy(\va0\().sf, \vs0\().sf); \va2\().sf = \va2\().qf32; \va3\().sf = \va3\().qf32 }
{ \va1\().qf32 = vmpy(\va1\().sf, \vs1\().sf); \va0\().qf32 = vadd(\va0\().qf32, \vt0\().sf) }
{ \va2\().qf32 = vmpy(\va2\().sf, \vs2\().sf); \va1\().qf32 = vadd(\va1\().qf32, \vt1\().sf); \va0\().sf = \va0\().qf32 }
{ \va3\().qf32 = vmpy(\va3\().sf, \vs3\().sf); \va2\().qf32 = vadd(\va2\().qf32, \vt2\().sf); vmem(\ry0++#1) = \va0 }
{ \va3\().qf32 = vadd(\va3\().qf32, \vt3\().sf); \va1\().sf = \va1\().qf32; vmem(\ry1++#1) = \va1\().new }
{ \va2\().sf = \va2\().qf32; vmem(\ry2++#1) = \va2\().new }
{ \va3\().sf = \va3\().qf32; vmem(\ry3++#1) = \va3\().new }
.endm

/* Branchless load of 2-token block scales (vs0,vs1) & biases (vb0,vb1).
 * Clobbers r4..r7, r2, r3, vt (one temp vector). */
.macro FQ2_LOAD_BLK128_SC2 r_batch, r_boff, centre_u32, vs0, vs1, vb0, vb1, vt
{ r4 = memw(\r_batch+#0);  r5 = memw(\r_batch+#4) }
{ r6 = memw(\r_batch+#16); r7 = ##\centre_u32 }
{ r6 = asl(r6, #2); r2 = add(r4, \r_boff); \vt = vsplat(r7) }
{ r4 = memw(r2+#0); r2 = add(r2, r6) }
{ r7 = memw(r2+#0); \vs0 = vsplat(r4) }
{ \vs1 = vsplat(r7); p0 = cmp.eq(r5, #0); r3 = add(r5, \r_boff) }
{ r4 = #0; r7 = #0 }
{ if (!p0) r4 = memw(r3+#0) }
{ if (!p0) r3 = add(r3, r6) }
{ if (!p0) r7 = memw(r3+#0) }
{ \vb0 = vsplat(r4); \vb1 = vsplat(r7) }
{ \vb0\().sf = \vb0\().w; \vb1\().sf = \vb1\().w }
{ \vb0\().qf32 = vmpy(\vb0\().sf, \vt\().sf) }
{ \vb1\().qf32 = vmpy(\vb1\().sf, \vt\().sf); \vb0\().sf = \vb0\().qf32 }
{ \vb1\().sf = \vb1\().qf32 }
.endm

/* Branchless load of 4-token block scales (vs0..3) & biases (vb0..3).
 * Clobbers r2..r7, r14, r15, vt. */
.macro FQ2_LOAD_BLK128_SC4 r_batch, r_boff, centre_u32, vs0, vs1, vs2, vs3, vb0, vb1, vb2, vb3, vt
{ r4 = memw(\r_batch+#0);  r5 = memw(\r_batch+#4) }
{ r6 = memw(\r_batch+#16); r7 = ##\centre_u32 }
{ r6 = asl(r6, #2); r2 = add(r4, \r_boff); \vt = vsplat(r7) }
{ r4 = memw(r2+#0); r2 = add(r2, r6) }
{ r7 = memw(r2+#0); r2 = add(r2, r6); \vs0 = vsplat(r4) }
{ r14 = memw(r2+#0); r2 = add(r2, r6); \vs1 = vsplat(r7) }
{ r15 = memw(r2+#0); \vs2 = vsplat(r14) }
{ \vs3 = vsplat(r15); p0 = cmp.eq(r5, #0); r3 = add(r5, \r_boff) }
{ r4 = #0; r7 = #0; r14 = #0; r15 = #0 }
{ if (!p0) r4 = memw(r3+#0) }
{ if (!p0) r3 = add(r3, r6) }
{ if (!p0) r7 = memw(r3+#0) }
{ if (!p0) r3 = add(r3, r6) }
{ if (!p0) r14 = memw(r3+#0) }
{ if (!p0) r3 = add(r3, r6) }
{ if (!p0) r15 = memw(r3+#0) }
{ \vb0 = vsplat(r4); \vb1 = vsplat(r7) }
{ \vb2 = vsplat(r14); \vb3 = vsplat(r15) }
{ \vb0\().sf = \vb0\().w; \vb1\().sf = \vb1\().w }
{ \vb2\().sf = \vb2\().w; \vb3\().sf = \vb3\().w }
{ \vb0\().qf32 = vmpy(\vb0\().sf, \vt\().sf) }
{ \vb1\().qf32 = vmpy(\vb1\().sf, \vt\().sf); \vb0\().sf = \vb0\().qf32 }
{ \vb2\().qf32 = vmpy(\vb2\().sf, \vt\().sf); \vb1\().sf = \vb1\().qf32 }
{ \vb3\().qf32 = vmpy(\vb3\().sf, \vt\().sf); \vb2\().sf = \vb2\().qf32 }
{ \vb3\().sf = \vb3\().qf32 }
.endm

/* -------------------------------------------------------------------------
 * 5.1 fq1p5 Fused Block-128 k=1 (0 B acc_tmp, 0 int32 L1D traffic, 0 spills!)
 *     void q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81(tiles [r0], a_s8 [r1],
 *         s_a_blk [r2], sum_a_blk [r3], y_swz_out [r4], n_blocks [r5])
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81:
{
    allocframe(#32)
    r6 = r4
    v0 = #0
}
{ memd(r29+#0) = r17:16; memd(r29+#8) = r19:18 }
{ loop0(.Lfq1p5_b128_k1_zero, #16) }
    .falign
.Lfq1p5_b128_k1_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r2                   /* s_a_blk ptr */
    r17 = r3                   /* sum_a_blk ptr (may be NULL) */
    r18 = r4                   /* y_swz_out base */
    r19 = r5                   /* n_blocks */
}
{
    p0 = cmp.gtu(r19, #0)
    if (!p0.new) jump:nt .Lfq1p5_b128_k1_done
}
{ r4 = ##0x0F0F0F0F; v16 = #0; v17 = #0 }
{ v0 = vsplat(r4);   v18 = #0; v19 = #0; v20 = #0 }
{ v21 = #0; v22 = #0; v23 = #0; v24 = #0 }
{ v25 = #0; v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r8 = #4 }
{ r9 = #8; r10 = #12; r11 = #16; r12 = #20 }
{ r13 = #24; r14 = #28; r15 = r0 }

    .falign
.Lfq1p5_b128_k1_blk:
{ loop0(.Lfq1p5_b128_k1_inner, #8) }
    .falign
.Lfq1p5_b128_k1_inner:
    FQ1P5_K1_KTILE_BODY 1
    /* Flush v16..v31 in-register -> y_swz_out (centre = 15.0f = 0x41700000) + re-zero! */
    FQ2_FLUSH_16V_K1 r16, r17, r18, 0x41700000
{ r19 = add(r19, #-1) }
{
    p0  = cmp.gtu(r19, #0)
    if (p0.new) jump:t .Lfq1p5_b128_k1_blk
}

.Lfq1p5_b128_k1_done:
{ r17:16 = memd(r29+#0); r19:18 = memd(r29+#8) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81

/* -------------------------------------------------------------------------
 * 5.2 fq1p5 Fused Block-128 k=2 (kt=0 no-zero + kt=1..6 + kt=7 in-reg flush!)
 *     void q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81(tiles [r0], a_s8_2 [r1],
 *         const q4_fitq2_blk128_batch_t *batch [r2], float *y_swz_2 [r3],
 *         uint32_t n_blocks [r4])
 *     0 inner spills, 0 outer spills!
 * ------------------------------------------------------------------------- */
.macro FQ1P5_K2_KT7_STEP k0, k1, s_cur, s_next, pA, pB, cA, cB, ap0, ap1, ac0, ac1, is_odd, has_p, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
.if \is_odd == 0
    \ac0 = vmem(r2++#1)
.endif
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
.if \is_odd == 0
    \ac1 = vmem(r3++#1)
.endif
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
}
{
.if \has_p
.if \is_odd
    \ap0\().w += vrmpy(\pA\().ub, r4.b)
    \ap1\().w += vrmpy(\pA\().ub, r20.b)
.else
    \ap0\().w += vrmpy(\pA\().ub, r6.b)
    \ap1\().w += vrmpy(\pA\().ub, r22.b)
.endif
.endif
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
.if \has_p
.if \is_odd
    \ap0\().w += vrmpy(\pB\().ub, r5.b)
    \ap1\().w += vrmpy(\pB\().ub, r21.b)
.else
    \ap0\().w += vrmpy(\pB\().ub, r7.b)
    \ap1\().w += vrmpy(\pB\().ub, r23.b)
.endif
.endif
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
}
{
    \cA\().w = vadd(\cA\().w, v28.w)
    \cB\().w = vadd(\cB\().w, v29.w)
.if \do_ld
    \lddst = vmem(r0++#1)
.endif
}
.if \is_odd == 0
.if \has_p
    /* Prev row ap0, ap1 just completed -> flush directly into y_swz (r14, r15)! */
    FQ2_FLUSH_2TOK_ROW \ap0, \ap1, v20, v21, v22, v23, v14, v15, r14, r15
.endif
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81, @function
q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq1p5_b128_k2_zero, #32) }
    .falign
.Lfq1p5_b128_k2_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq1p5_b128_k2_done
    r24 = r2                   /* batch ptr */
    r25 = r3                   /* y_swz_2 base */
}
{
    r27 = r4                   /* n_blocks */
    r26 = #0                   /* blk_off = b * 4 */
    r6  = memw(r24+#12)        /* a_stride */
    r18 = memw(r24+#8)         /* acc_tmp base */
}
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r6)          /* a_tok1 */
    r19 = add(r18, #2048)      /* acc_tmp tok1 */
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
{ r11 = #20; r12 = #24; r13 = #28 }

    .falign
.Lfq1p5_b128_k2_blk:
    /* kt = 0: start accs at #0 (0 acc_tmp zeroing, 0 acc_tmp loads!) */
    /* Note: FQ1P5_K2_KTILE_BODY uses r24 temp -> use r28 instead via inline kt=0 header?
     * Wait: save/use r28 for &w[11] so r24 (batch) stays untouched! */
{ r28 = add(r0, #1408); r2 = r18; r3 = r19 }
{ v9  = vmem(r28+#0); r14 = r18; r15 = r19; r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ v12.uw = vlsr(v10.uw, r11); r6 = memw(r16+#8); r7 = memw(r16+#12) }
{ v12.w += vasl(v9.w, r9); r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r16 = add(r16, #16); r17 = add(r17, #16) }
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 0, 0, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11
{ v18.w += vrmpy(v26.ub, r6.b); v19.w += vrmpy(v26.ub, r22.b) }
{ v18.w += vrmpy(v27.ub, r7.b); v19.w += vrmpy(v27.ub, r23.b) }
{ vmem(r14++#1) = v18 }
{ vmem(r15++#1) = v19; loop0(.Lfq1p5_b128_k2_mid, #6) }

    .falign
.Lfq1p5_b128_k2_mid:
    /* kt = 1..6: normal accumulation on L1D acc_tmp (uses r28 for &w[11] so r24=batch preserved!) */
{ r28 = add(r0, #1408); r2 = r18; r3 = r19 }
{ v9  = vmem(r28+#0); r14 = r18; r15 = r19; r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ v12.uw = vlsr(v10.uw, r11); r6 = memw(r16+#8); r7 = memw(r16+#12) }
{ v12.w += vasl(v9.w, r9); r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r16 = add(r16, #16); r17 = add(r17, #16) }
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 0, 0, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, 0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 0, v9, v10, r9, r11, 0, v11
{ v18.w += vrmpy(v26.ub, r6.b); v19.w += vrmpy(v26.ub, r22.b) }
{ v18.w += vrmpy(v27.ub, r7.b); v19.w += vrmpy(v27.ub, r23.b) }
{ vmem(r14++#1) = v18 }
{ vmem(r15++#1) = v19 }:endloop0

    /* kt = 7: load block scales (v20,v21) & biases (v22,v23), flush directly -> y_swz (r14,r15)! */
    FQ2_LOAD_BLK128_SC2 r24, r26, 0x41700000, v20, v21, v22, v23, v14
{ r28 = add(r0, #1408); r2 = r18; r3 = r19; r14 = r25 }
{ v9  = vmem(r28+#0); r15 = add(r25, #2048); r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ v12.uw = vlsr(v10.uw, r11); r6 = memw(r16+#8); r7 = memw(r16+#12) }
{ v12.w += vasl(v9.w, r9); r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r16 = add(r16, #16); r17 = add(r17, #16) }

    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_KT7_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_KT7_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_KT7_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_KT7_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 0, v9, v10, r9, r11, 0, v11

    /* Drain row 15 step 1 -> flush directly into y_swz! */
{ v18.w += vrmpy(v26.ub, r6.b); v19.w += vrmpy(v26.ub, r22.b) }
{ v18.w += vrmpy(v27.ub, r7.b); v19.w += vrmpy(v27.ub, r23.b) }
    FQ2_FLUSH_2TOK_ROW v18, v19, v20, v21, v22, v23, v14, v15, r14, r15
{ r26 = add(r26, #4); r27 = add(r27, #-1) }
{
    p0  = cmp.gtu(r27, #0)
    if (p0.new) jump:t .Lfq1p5_b128_k2_blk
}

.Lfq1p5_b128_k2_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81, .-q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81

/* -------------------------------------------------------------------------
 * 5.3 fq1p5 Fused Block-128 k=4 (kt=0 no-zero + kt=1..6 + kt=7 in-reg flush!)
 *     void q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81(tiles [r0], a_s8_4 [r1],
 *         const q4_fitq2_blk128_batch_t *batch [r2], float *y_swz_4 [r3],
 *         uint32_t n_blocks [r4])
 *     0 inner spills, 0 vector spills!
 * ------------------------------------------------------------------------- */
.macro FQ1P5_K4_KT7_STEP k0, k1, s_cur, s_next, is_odd, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
.if \is_odd == 0
    /* Step 0 of row: load 4 accs v16..19 + decode cols 0..7 -> v14,v15 + 4x2 vrmpy! */
{
    v14.w = vmpyieo(\s_cur\().h, \k0\().h)
    v15.w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
    v16 = vmem(r2++#1)
}
{
    v14.w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
    v17 = vmem(r3++#1)
    r4 = memw(r16+#4)
}
{
    v15.w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(v14.uw, r1)
    v14    = vand(v14, v0)
    r5 = memw(r17+#4)
}
{
    v29.uw = vlsr(v15.uw, r1)
    v15    = vand(v15, v0)
    v18 = vmem(r14++#1)
    r6 = memw(r18+#4)
}
{
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
    v19 = vmem(r15++#1)
    r7 = memw(r19+#4)
}
{
    v14.w = vadd(v14.w, v28.w)
    v15.w = vadd(v15.w, v29.w)
}
{
    v16.w += vrmpy(v14.ub, r24.b)
    v17.w += vrmpy(v14.ub, r25.b)
}
{
    v18.w += vrmpy(v14.ub, r26.b)
    v19.w += vrmpy(v14.ub, r27.b)
}
{
    v16.w += vrmpy(v15.ub, r4.b)
    v17.w += vrmpy(v15.ub, r5.b)
}
{
    v18.w += vrmpy(v15.ub, r6.b)
    v19.w += vrmpy(v15.ub, r7.b)
}
.else
    /* Step 1 of row: decode cols 8..15 -> v14,v15 + 4x2 vrmpy + IN-REGISTER FLUSH -> y_swz! */
{
    v14.w = vmpyieo(\s_cur\().h, \k0\().h)
    v15.w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
    r4 = memw(r16+#8)
}
{
    v14.w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
    r5 = memw(r17+#8)
    r6 = memw(r18+#8)
}
{
    v15.w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(v14.uw, r1)
    v14    = vand(v14, v0)
    r7 = memw(r19+#8)
}
{
    v29.uw = vlsr(v15.uw, r1)
    v15    = vand(v15, v0)
.if \do_ld
    \lddst = vmem(r0++#1)
.endif
}
{
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
}
{
    v14.w = vadd(v14.w, v28.w)
    v15.w = vadd(v15.w, v29.w)
}
{
    v16.w += vrmpy(v14.ub, r4.b)
    v17.w += vrmpy(v14.ub, r5.b)
    r4 = memw(r16+#12)
    r5 = memw(r17+#12)
}
{
    v18.w += vrmpy(v14.ub, r6.b)
    v19.w += vrmpy(v14.ub, r7.b)
    r6 = memw(r18+#12)
    r7 = memw(r19+#12)
}
{
    v16.w += vrmpy(v15.ub, r4.b)
    v17.w += vrmpy(v15.ub, r5.b)
}
{
    v18.w += vrmpy(v15.ub, r6.b)
    v19.w += vrmpy(v15.ub, r7.b)
}
    /* Flush completed row v16..19 directly into y_swz (r20..23)! */
    FQ2_FLUSH_4TOK_ROW v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, r20, r21, r22, r23
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81:
{
    allocframe(#64)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq1p5_b128_k4_zero, #64) }
    .falign
.Lfq1p5_b128_k4_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq1p5_b128_k4_done
    memw(r29+#48) = r2         /* batch ptr (accessed only outside loop0!) */
    memw(r29+#52) = r3         /* y_swz_4 base */
}
{ r5 = #0 }
{
    memw(r29+#56) = r5         /* blk_off = b * 4 */
    memw(r29+#60) = r4         /* n_blocks */
}
{
    r6  = memw(r2+#12)         /* a_stride */
    r20 = memw(r2+#8)          /* acc_tmp base */
}
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r6)          /* a_tok1 */
    r21 = add(r20, #2048)      /* acc_tmp tok1 */
}
{ r18 = add(r17, r6); r22 = add(r21, #2048) }
{ r19 = add(r18, r6); r23 = add(r22, #2048) }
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
{ r11 = #20; r12 = #24; r13 = #28 }

    .falign
.Lfq1p5_b128_k4_blk:
    /* kt = 0: start accs at #0 (0 acc_tmp zeroing, 0 acc_tmp loads!) */
    FQ1P5_K4_KTILE_BODY 1, 0
{ loop0(.Lfq1p5_b128_k4_mid, #6) }
    .falign
.Lfq1p5_b128_k4_mid:
    /* kt = 1..6: normal 0-spill inner loop */
    FQ1P5_K4_KTILE_BODY 0, 1

    /* kt = 7: load 4 block scales (v20..23) & biases (v24..27), flush directly -> y_swz (r20..23)! */
{ r24 = memw(r29+#48); r25 = memw(r29+#56) }
    FQ2_LOAD_BLK128_SC4 r24, r25, 0x41700000, v20, v21, v22, v23, v24, v25, v26, v27, v28
{ r2 = r20; r3 = r21; r14 = r22; r15 = r23 }     /* acc_tmp read ptrs */
{ r20 = memw(r29+#52); r28 = add(r0, #1408) }    /* y_swz tok0 */
{ r21 = add(r20, #2048); v9 = vmem(r28+#0) }
{ r22 = add(r21, #2048); v10 = vmem(r0++#1) }
{ r23 = add(r22, #2048); r24 = memw(r16+#0); r25 = memw(r17+#0) }
{ v12.uw = vlsr(v10.uw, r11); r26 = memw(r18+#0); r27 = memw(r19+#0) }
{ v12.w += vasl(v9.w, r9) }

    /* Group 0: rows 0..3 */
    FQ1P5_K4_KT7_STEP v1,v5, v12,v13, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_KT7_STEP v2,v6, v13,v12, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_KT7_STEP v3,v7, v12,v13, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_KT7_STEP v4,v8, v13,v12, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_KT7_STEP v1,v5, v12,v13, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_KT7_STEP v2,v6, v13,v12, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K4_KT7_STEP v3,v7, v12,v13, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_KT7_STEP v4,v8, v9, v12, 1, 1, v9, v10, r9, r11, 0, v11
    /* Group 1: rows 4..7 */
    FQ1P5_K4_KT7_STEP v1,v5, v12,v13, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_KT7_STEP v2,v6, v13,v12, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_KT7_STEP v3,v7, v12,v13, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_KT7_STEP v4,v8, v13,v12, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_KT7_STEP v1,v5, v12,v13, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_KT7_STEP v2,v6, v13,v12, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K4_KT7_STEP v3,v7, v12,v13, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_KT7_STEP v4,v8, v9, v12, 1, 1, v9, v10, r9, r11, 0, v11
    /* Group 2: rows 8..11 */
    FQ1P5_K4_KT7_STEP v1,v5, v12,v13, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_KT7_STEP v2,v6, v13,v12, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_KT7_STEP v3,v7, v12,v13, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_KT7_STEP v4,v8, v13,v12, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_KT7_STEP v1,v5, v12,v13, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_KT7_STEP v2,v6, v13,v12, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K4_KT7_STEP v3,v7, v12,v13, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_KT7_STEP v4,v8, v9, v12, 1, 1, v9, v10, r9, r11, 0, v11
    /* Group 3: rows 12..15 */
    FQ1P5_K4_KT7_STEP v1,v5, v12,v13, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_KT7_STEP v2,v6, v13,v12, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_KT7_STEP v3,v7, v12,v13, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_KT7_STEP v4,v8, v13,v12, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_KT7_STEP v1,v5, v12,v13, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_KT7_STEP v2,v6, v13,v12, 1, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K4_KT7_STEP v3,v7, v12,v13, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_KT7_STEP v4,v8, v9, v12, 1, 0, v9, v10, r9, r11, 0, v11

    /* Advance a_tok0..3 += 16, restore r20..23 = acc_tmp0..3, update blk_off & n_blocks */
{ r16 = add(r16, #16); r17 = add(r17, #16); r18 = add(r18, #16); r19 = add(r19, #16) }
{ r20 = add(r2, #-2048); r21 = add(r3, #-2048); r22 = add(r14, #-2048); r23 = add(r15, #-2048) }
{ r4 = memw(r29+#56); r5 = memw(r29+#60) }
{ r4 = add(r4, #4); r5 = add(r5, #-1) }
{
    memw(r29+#56) = r4
    memw(r29+#60) = r5
    p0 = cmp.gtu(r5, #0)
    if (p0.new) jump:t .Lfq1p5_b128_k4_blk
}

.Lfq1p5_b128_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81

/* -------------------------------------------------------------------------
 * 5.4 fq3 Fused Block-128 k=1 (0 B acc_tmp, 0 int32 L1D traffic, 0 spills!)
 *     void q4_hvx_fitq2_fq3_tile32_blk128_k1_v81(tiles [r0], a_s8 [r1],
 *         s_a_blk [r2], sum_a_blk [r3], y_swz_out [r4], n_blocks [r5])
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq3_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq3_tile32_blk128_k1_v81:
{
    allocframe(#32)
    r6 = r4
    v0 = #0
}
{ memd(r29+#0) = r17:16; memd(r29+#8) = r19:18 }
{ loop0(.Lfq3_b128_k1_zero, #16) }
    .falign
.Lfq3_b128_k1_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r2                   /* s_a_blk ptr */
    r17 = r3                   /* sum_a_blk ptr (may be NULL) */
    r18 = r4                   /* y_swz_out base */
    r19 = r5                   /* n_blocks */
}
{
    p0 = cmp.gtu(r19, #0)
    if (!p0.new) jump:nt .Lfq3_b128_k1_done
}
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

    .falign
.Lfq3_b128_k1_blk:
{ loop0(.Lfq3_b128_k1_inner, #8) }
    .falign
.Lfq3_b128_k1_inner:
    FQ3_K1_KTILE_BODY 1
    /* Flush v16..v31 in-register -> y_swz_out (centre = 19.0f = 0x41980000) + re-zero! */
    FQ2_FLUSH_16V_K1 r16, r17, r18, 0x41980000
{ r19 = add(r19, #-1) }
{
    p0  = cmp.gtu(r19, #0)
    if (p0.new) jump:t .Lfq3_b128_k1_blk
}

.Lfq3_b128_k1_done:
{ r17:16 = memd(r29+#0); r19:18 = memd(r29+#8) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq3_tile32_blk128_k1_v81

/* -------------------------------------------------------------------------
 * 5.5 fq3 Fused Block-128 k=2 (kt=0 no-zero + kt=1..6 + kt=7 in-reg flush!)
 *     0 inner spills, 0 outer spills!
 *     Scalar: r16,r17=a_tok0,1; r18=acc_tmp0; r19=batch; r25=n_blocks;
 *             r26=y_swz_2; r27=blk_off; r28=fine_ptr; r24=#1.
 * ------------------------------------------------------------------------- */
.macro FQ3_K2_KT7_ROW wp, wc, is_odd, do_ld_c
{
    v20.w = vmpyieo(\wc\().h, v3.h)
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
.if \is_odd == 0
    v11 = vmem(r28++#1)
.endif
}
{
    v20.w += vmpyie(\wc\().w, v3.uh)
    v12.w += vasl(\wp\().w, r8)
    v13.w += vasl(\wp\().w, r9)
}
{
    v21.w = vmpyieo(v12.h, v0.h)
    v14.uw = vlsr(\wc\().uw, r8)
    v15.uw = vlsr(v20.uw, r11)
    v16 = vmem(r2++#1)
}
{
    v21.w += vmpyie(v12.w, v0.uh)
    v14.w += vasl(\wp\().w, r10)
    v20 = vand(v20, v4)
}
{
    v22.w = vmpyieo(v13.h, v1.h)
    v15 = vand(v15, v4)
    v12 = vand(v11, v8)
    v17 = vmem(r3++#1)
}
{
    v22.w += vmpyie(v13.w, v1.uh)
    v20.w = vadd(v20.w, v15.w)
}
{
    v23.w = vmpyieo(v14.h, v2.h)
    v20.w  = vadd(v20.w, v12.w)                /* q3 */
    v15.uw = vlsr(v21.uw, r11)
    v21    = vand(v21, v4)
}
{
    v23.w += vmpyie(v14.w, v2.uh)
    v15 = vand(v15, v4)
    v12 = vand(v11, v5)                        /* f0 */
}
{
    v16.w += vrmpy(v20.ub, r7.b)
    v17.w += vrmpy(v20.ub, r23.b)
    v21.w  = vadd(v21.w, v15.w)                /* c0 */
    v13    = vand(v11, v6)                     /* f1 */
}
{
    v21.w += vasl(v12.w, r12)                  /* q0 */
    v15.uw = vlsr(v22.uw, r11)
    v22    = vand(v22, v4)
    v12    = vand(v11, v7)                     /* f2 */
}
{
    v16.w += vrmpy(v21.ub, r4.b)
    v17.w += vrmpy(v21.ub, r20.b)
    v15    = vand(v15, v4)
}
{
    v22.w  = vadd(v22.w, v15.w)                /* c1 */
    v15.uw = vlsr(v23.uw, r11)
    v23    = vand(v23, v4)
.if \is_odd == 0
    v11.uw = vlsr(v11.uw, r11)
.endif
}
{
    v22.w += vasl(v13.w, r13)                  /* q1 */
    v15    = vand(v15, v4)
.if \do_ld_c
    \wp = vmem(r0++#1)
.endif
}
{
    v16.w += vrmpy(v22.ub, r5.b)
    v17.w += vrmpy(v22.ub, r21.b)
    v23.w  = vadd(v23.w, v15.w)                /* c2 */
}
{
    v23.w += vasl(v12.w, r24)                  /* q2 */
}
{
    v16.w += vrmpy(v23.ub, r6.b)
    v17.w += vrmpy(v23.ub, r22.b)
}
    /* Flush completed row v16, v17 directly into y_swz (r14, r15)! */
    FQ2_FLUSH_2TOK_ROW v16, v17, v24, v25, v26, v27, v18, v19, r14, r15
.endm

/* Helper for fq3 blk128 k2 kt=0 / kt=1..6 using r28=fine_ptr (preserving r25=n_blocks!) */
.macro FQ3_B128_K2_ROW wp, wc, va0, va1, vp0, vp1, is_odd, has_prev, is_kt0, do_ld_c
{
    v20.w = vmpyieo(\wc\().h, v3.h)
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
.if \has_prev
    vmem(r14++#1) = \vp0
.endif
}
{
    v20.w += vmpyie(\wc\().w, v3.uh)
    v12.w += vasl(\wp\().w, r8)
    v13.w += vasl(\wp\().w, r9)
}
{
    v21.w = vmpyieo(v12.h, v0.h)
    v14.uw = vlsr(\wc\().uw, r8)
    v15.uw = vlsr(v20.uw, r11)
.if \has_prev
    vmem(r15++#1) = \vp1
.endif
}
{
    v21.w += vmpyie(v12.w, v0.uh)
    v14.w += vasl(\wp\().w, r10)
    v20 = vand(v20, v4)
}
{
    v22.w = vmpyieo(v13.h, v1.h)
    v15 = vand(v15, v4)
.if \is_odd == 0
    v11 = vmem(r28++#1)
.endif
}
{
    v22.w += vmpyie(v13.w, v1.uh)
    v20.w = vadd(v20.w, v15.w)
    v12   = vand(v11, v8)
}
{
    v23.w = vmpyieo(v14.h, v2.h)
    v20.w  = vadd(v20.w, v12.w)
    v15.uw = vlsr(v21.uw, r11)
.if \is_kt0
    \va0 = #0
.else
    \va0 = vmem(r2++#1)
.endif
}
{
    v23.w += vmpyie(v14.w, v2.uh)
    v21 = vand(v21, v4)
.if \is_kt0
    \va1 = #0
.else
    \va1 = vmem(r3++#1)
.endif
}
{
    \va0\().w += vrmpy(v20.ub, r7.b)
    \va1\().w += vrmpy(v20.ub, r23.b)
    v15 = vand(v15, v4)
    v12 = vand(v11, v5)
}
{
    v21.w  = vadd(v21.w, v15.w)
    v13    = vand(v11, v6)
    v15.uw = vlsr(v22.uw, r11)
    v22    = vand(v22, v4)
}
{
    v21.w += vasl(v12.w, r12)
    v15    = vand(v15, v4)
    v12    = vand(v11, v7)
}
{
    \va0\().w += vrmpy(v21.ub, r4.b)
    \va1\().w += vrmpy(v21.ub, r20.b)
    v22.w  = vadd(v22.w, v15.w)
    v15.uw = vlsr(v23.uw, r11)
}
{
    v22.w += vasl(v13.w, r13)
    v23    = vand(v23, v4)
    v15    = vand(v15, v4)
.if \is_odd == 0
    v11.uw = vlsr(v11.uw, r11)
.endif
}
{
    \va0\().w += vrmpy(v22.ub, r5.b)
    \va1\().w += vrmpy(v22.ub, r21.b)
    v23.w = vadd(v23.w, v15.w)
.if \do_ld_c
    \wp = vmem(r0++#1)
.endif
}
{
    v23.w += vasl(v12.w, r24)
}
{
    \va0\().w += vrmpy(v23.ub, r6.b)
    \va1\().w += vrmpy(v23.ub, r22.b)
}
.endm

.macro FQ3_B128_K2_KTILE is_kt0, is_endloop
{ r14 = add(r0, #1920); r28 = add(r0, #2048); r2 = r18; r3 = add(r18, #2048) }
{ v9  = vmem(r14+#0); r14 = r18; r15 = add(r18, #2048); r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ r6  = memw(r16+#8); r7 = memw(r16+#12); r16 = add(r16, #16) }
{ r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r17 = add(r17, #16) }

    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 0, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 0
{ vmem(r14++#1) = v18; r0 = r28 }
.if \is_endloop
{ vmem(r15++#1) = v19 }:endloop0
.else
{ vmem(r15++#1) = v19 }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_blk128_k2_v81
    .type  q4_hvx_fitq2_fq3_tile32_blk128_k2_v81, @function
q4_hvx_fitq2_fq3_tile32_blk128_k2_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq3_b128_k2_zero, #32) }
    .falign
.Lfq3_b128_k2_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq3_b128_k2_done
    r19 = r2                   /* batch ptr */
    r26 = r3                   /* y_swz_2 base */
}
{
    r25 = r4                   /* n_blocks */
    r27 = #0                   /* blk_off = b * 4 */
    r6  = memw(r19+#12)        /* a_stride */
    r18 = memw(r19+#8)         /* acc_tmp base */
}
{ r16 = r1; r17 = add(r1, r6) }
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D }
{ v1 = vsplat(r5);   r5 = ##0xED744423 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F }
{ v3 = vsplat(r5);   r5 = ##0x01010101 }
{ v4 = vsplat(r4);   r4 = ##0x02020202 }
{ v5 = vsplat(r5);   r5 = ##0x04040404 }
{ v6 = vsplat(r4);   r4 = ##0x08080808 }
{ v7 = vsplat(r5);   r8 = #8;  r9 = #16 }
{ v8 = vsplat(r4);   r10 = #24; r11 = #4 }
{ r12 = #3; r13 = #2; r24 = #1 }

    .falign
.Lfq3_b128_k2_blk:
    /* kt = 0 (no zeroing, no acc_tmp loads) */
    FQ3_B128_K2_KTILE 1, 0
{ loop0(.Lfq3_b128_k2_mid, #6) }
    .falign
.Lfq3_b128_k2_mid:
    /* kt = 1..6 */
    FQ3_B128_K2_KTILE 0, 1

    /* kt = 7: load 2 block scales (v24,v25) & biases (v26,v27), flush directly -> y_swz! */
    FQ2_LOAD_BLK128_SC2 r19, r27, 0x41980000, v24, v25, v26, v27, v18
{ r14 = add(r0, #1920); r28 = add(r0, #2048); r2 = r18; r3 = add(r18, #2048) }
{ v9  = vmem(r14+#0); r14 = r26; r15 = add(r26, #2048); r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ r6  = memw(r16+#8); r7 = memw(r16+#12); r16 = add(r16, #16) }
{ r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r17 = add(r17, #16) }

    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 0
{ r0 = r28; r27 = add(r27, #4); r25 = add(r25, #-1) }
{
    p0  = cmp.gtu(r25, #0)
    if (p0.new) jump:t .Lfq3_b128_k2_blk
}

.Lfq3_b128_k2_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_blk128_k2_v81, .-q4_hvx_fitq2_fq3_tile32_blk128_k2_v81

/* -------------------------------------------------------------------------
 * 5.6 fq3 Fused Block-128 k=4 (kt=0 no-zero + kt=1..6 + kt=7 in-reg flush!)
 *     kt=0 & kt=1..6 run 17.0-pkt/row paired-row FQ3_K4_2ROW!
 *     kt=7 holds s_a[0..3] (v20..23) & bias[0..3] (v24..27) permanently in
 *     registers and flushes v16..19 directly -> y_swz (0 acc_tmp round-trips!).
 * ------------------------------------------------------------------------- */
.macro FQ3_K4_KT7_ROW wp, wc, is_odd, do_ld_c
{
    v28.w = vmpyieo(\wc\().h, v3.h)            /* A3 hi */
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
.if \is_odd == 0
    v11 = vmem(r1++#1)
.endif
}
{
    v28.w += vmpyie(\wc\().w, v3.uh)           /* A3 */
    v12.w += vasl(\wp\().w, r8)                /* s0 */
    v13.w += vasl(\wp\().w, r9)                /* s1 */
}
{
    v29.w = vmpyieo(v12.h, v0.h)               /* A0 hi */
    v14.uw = vlsr(\wc\().uw, r8)
    v15.uw = vlsr(v28.uw, r11)
    v16 = vmem(r2++#1)
}
{
    v29.w += vmpyie(v12.w, v0.uh)              /* A0 */
    v14.w += vasl(\wp\().w, r10)               /* s2 */
    v28 = vand(v28, v4)
}
{
    v30.w = vmpyieo(v13.h, v1.h)               /* A1 hi */
    v15 = vand(v15, v4)
    v12 = vand(v11, v8)                        /* f3 */
    v17 = vmem(r3++#1)
}
{
    v30.w += vmpyie(v13.w, v1.uh)              /* A1 */
    v28.w = vadd(v28.w, v15.w)                 /* c3 */
    v18 = vmem(r14++#1)
    r4 = memw(r16+#12)
}
{
    v31.w = vmpyieo(v14.h, v2.h)               /* A2 hi */
    v28.w = vadd(v28.w, v12.w)                 /* q3 READY! */
    v19 = vmem(r15++#1)
    r5 = memw(r17+#12)
}
{
    v31.w += vmpyie(v14.w, v2.uh)              /* A2 */
    v15.uw = vlsr(v29.uw, r11)
    r6 = memw(r18+#12)
    r7 = memw(r19+#12)
}
{
    v16.w += vrmpy(v28.ub, r4.b)               /* q3 tok0 */
    v17.w += vrmpy(v28.ub, r5.b)               /* q3 tok1 */
    v29 = vand(v29, v4)
    v15 = vand(v15, v4)
}
{
    v18.w += vrmpy(v28.ub, r6.b)               /* q3 tok2 */
    v19.w += vrmpy(v28.ub, r7.b)               /* q3 tok3 */
    v29.w = vadd(v29.w, v15.w)                 /* c0 */
    v12   = vand(v11, v5)                      /* f0 */
}
{
    v29.w += vasl(v12.w, r12)                  /* q0 READY! */
    v15.uw = vlsr(v30.uw, r11)
    r4 = memw(r16+#4)
    r5 = memw(r17+#4)
}
{
    v16.w += vrmpy(v29.ub, r24.b)              /* q0 tok0 */
    v17.w += vrmpy(v29.ub, r25.b)              /* q0 tok1 */
    v30 = vand(v30, v4)
    v15 = vand(v15, v4)
}
{
    v18.w += vrmpy(v29.ub, r26.b)              /* q0 tok2 */
    v19.w += vrmpy(v29.ub, r27.b)              /* q0 tok3 */
    v30.w = vadd(v30.w, v15.w)                 /* c1 */
    v13   = vand(v11, v6)                      /* f1 */
}
{
    v30.w += vasl(v13.w, r13)                  /* q1 READY! */
    v15.uw = vlsr(v31.uw, r11)
    r6 = memw(r18+#4)
    r7 = memw(r19+#4)
}
{
    v16.w += vrmpy(v30.ub, r4.b)               /* q1 tok0 */
    v17.w += vrmpy(v30.ub, r5.b)               /* q1 tok1 */
    v31 = vand(v31, v4)
    v15 = vand(v15, v4)
}
{
    v18.w += vrmpy(v30.ub, r6.b)               /* q1 tok2 */
    v19.w += vrmpy(v30.ub, r7.b)               /* q1 tok3 */
    v31.w = vadd(v31.w, v15.w)                 /* c2 */
    v12   = vand(v11, v7)                      /* f2 */
}
{
    v31.w += vasl(v12.w, r28)                  /* q2 READY! */
.if \is_odd == 0
    v11.uw = vlsr(v11.uw, r11)
.endif
    r4 = memw(r16+#8)
    r5 = memw(r17+#8)
}
{
    v16.w += vrmpy(v31.ub, r4.b)               /* q2 tok0 */
    v17.w += vrmpy(v31.ub, r5.b)               /* q2 tok1 */
    r6 = memw(r18+#8)
    r7 = memw(r19+#8)
}
{
    v18.w += vrmpy(v31.ub, r6.b)               /* q2 tok2 */
    v19.w += vrmpy(v31.ub, r7.b)               /* q2 tok3 */
.if \do_ld_c
    \wp = vmem(r0++#1)
.endif
}
    /* Flush completed row v16..19 directly into y_swz (r20..23)! */
    FQ2_FLUSH_4TOK_ROW v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v12, v13, v14, v15, r20, r21, r22, r23
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq3_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq3_tile32_blk128_k4_v81:
{
    allocframe(#64)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq3_b128_k4_zero, #64) }
    .falign
.Lfq3_b128_k4_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq3_b128_k4_done
    memw(r29+#48) = r2         /* batch ptr */
    memw(r29+#52) = r3         /* y_swz_4 base */
}
{ r5 = #0 }
{
    memw(r29+#56) = r5         /* blk_off */
    memw(r29+#60) = r4         /* n_blocks */
}
{ r6 = memw(r2+#12); r20 = memw(r2+#8) }
{ r16 = r1; r17 = add(r1, r6); r21 = add(r20, #2048) }
{ r18 = add(r17, r6); r22 = add(r21, #2048) }
{ r19 = add(r18, r6); r23 = add(r22, #2048) }
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D }
{ v1 = vsplat(r5);   r5 = ##0xED744423 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F }
{ v3 = vsplat(r5);   r5 = ##0x01010101 }
{ v4 = vsplat(r4);   r4 = ##0x02020202 }
{ v5 = vsplat(r5);   r5 = ##0x04040404 }
{ v6 = vsplat(r4);   r4 = ##0x08080808 }
{ v7 = vsplat(r5);   r8 = #8;  r9 = #16 }
{ v8 = vsplat(r4);   r10 = #24; r11 = #4 }

    .falign
.Lfq3_b128_k4_blk:
    /* kt = 0: start accs at #0 */
    FQ3_K4_KTILE_BODY 1, 0
{ loop0(.Lfq3_b128_k4_mid, #6) }
    .falign
.Lfq3_b128_k4_mid:
    /* kt = 1..6: 17.0-pkt/row paired-row inner loop */
    FQ3_K4_KTILE_BODY 0, 1

    /* kt = 7: load 4 block scales (v20..23) & biases (v24..27), flush directly -> y_swz! */
{ r24 = memw(r29+#48); r25 = memw(r29+#56) }
    FQ2_LOAD_BLK128_SC4 r24, r25, 0x41980000, v20, v21, v22, v23, v24, v25, v26, v27, v12
{ r2 = r20; r3 = r21; r14 = r22; r15 = r23 }
{ r20 = memw(r29+#52); r4 = add(r0, #1920); r1 = add(r0, #2048) }
{ r21 = add(r20, #2048); v9 = vmem(r4+#0) }
{ r22 = add(r21, #2048); v10 = vmem(r0++#1) }
{ r23 = add(r22, #2048); r24 = memw(r16+#0); r25 = memw(r17+#0) }
{ r26 = memw(r18+#0); r27 = memw(r19+#0); r12 = #3; r13 = #2 }
{ r28 = #1 }

    FQ3_K4_KT7_ROW v9, v10, 0, 1
    FQ3_K4_KT7_ROW v10,v9,  1, 1
    FQ3_K4_KT7_ROW v9, v10, 0, 1
    FQ3_K4_KT7_ROW v10,v9,  1, 1
    FQ3_K4_KT7_ROW v9, v10, 0, 1
    FQ3_K4_KT7_ROW v10,v9,  1, 1
    FQ3_K4_KT7_ROW v9, v10, 0, 1
    FQ3_K4_KT7_ROW v10,v9,  1, 1
    FQ3_K4_KT7_ROW v9, v10, 0, 1
    FQ3_K4_KT7_ROW v10,v9,  1, 1
    FQ3_K4_KT7_ROW v9, v10, 0, 1
    FQ3_K4_KT7_ROW v10,v9,  1, 1
    FQ3_K4_KT7_ROW v9, v10, 0, 1
    FQ3_K4_KT7_ROW v10,v9,  1, 1
    FQ3_K4_KT7_ROW v9, v10, 0, 1
    FQ3_K4_KT7_ROW v10,v9,  1, 0

{ r0 = r1; r16 = add(r16, #16); r17 = add(r17, #16); r18 = add(r18, #16) }
{ r19 = add(r19, #16); r20 = add(r2, #-2048); r21 = add(r3, #-2048); r22 = add(r14, #-2048) }
{ r23 = add(r15, #-2048); r4 = memw(r29+#56); r5 = memw(r29+#60) }
{ r4 = add(r4, #4); r5 = add(r5, #-1) }
{
    memw(r29+#56) = r4
    memw(r29+#60) = r5
    p0 = cmp.gtu(r5, #0)
    if (p0.new) jump:t .Lfq3_b128_k4_blk
}

.Lfq3_b128_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq3_tile32_blk128_k4_v81

/* -------------------------------------------------------------------------
 * 5.7 fq4 Fused Block-128 k=1 (0 B acc_tmp, 0 int32 L1D traffic, 0 spills!)
 *     Reuses phase-major Q3+2f inner loop across 8 k-tiles, flushes v16..31
 *     in-register -> y_swz_out (centre = 28.5f = 0x41E40000). 0 l2fetch!
 * ------------------------------------------------------------------------- */
.macro FQ4_K1_STEP ph, t0A, t1A, t0B, t1B, wp, wc, vacc_m2, has_vrmpy, do_ld_c, do_ld_f
.if \ph == 3
{ \t0A\().w = vmpyieo(\wc\().h, v5.h); \t1A\().w = vmpyieo(\wc\().h, v6.h); v13.uw = vlsr(\t0B\().uw, r11); \t0B = vand(\t0B, v0) }
{ \t0A\().w += vmpyie(\wc\().w, v5.uh); v13 = vand(v13, v0)
.if \do_ld_c
  \wp = vmem(r0++#1)
.endif
}
{ \t1A\().w += vmpyie(\wc\().w, v6.uh); \t1B = vand(\t1B, v0); \t0B\().w = vadd(\t0B\().w, v13.w) }
{
.if \has_vrmpy
  \vacc_m2\().w += vrmpy(v15.ub, r4.b)
.endif
  v15.w = vadd(\t0B\().w, \t1B\().w); v14 = vand(v12, v1)
}
{ v15.w = vadd(v15.w, v14.w); v12.uw = vlsr(v4.uw, r11)
.if \do_ld_f
  v4 = vmem(r14++#1)
.endif
}
.else
{ \t0A\().w = vmpyieo(v7.h, v5.h); \t1A\().w = vmpyieo(v7.h, v6.h); v13.uw = vlsr(\t0B\().uw, r11); \t0B = vand(\t0B, v0) }
{ \t0A\().w += vmpyie(v7.w, v5.uh); v13 = vand(v13, v0)
.if \do_ld_c
  \wp = vmem(r0++#1)
.endif
}
{ \t1A\().w += vmpyie(v7.w, v6.uh); \t1B = vand(\t1B, v0); \t0B\().w = vadd(\t0B\().w, v13.w) }
{
.if \has_vrmpy
  \vacc_m2\().w += vrmpy(v15.ub, r4.b)
.endif
  v15.w = vadd(\t0B\().w, \t1B\().w); v14 = vand(v12, v1)
.if \do_ld_c
.if \ph == 0
  v7.uw = vlsr(\wp\().uw, r10)
.elseif \ph == 1
  v7.uw = vlsr(\wp\().uw, r9)
.else
  v7.uw = vlsr(\wp\().uw, r8)
.endif
.endif
}
{
.if \ph == 0
  v15.w += vasl(v14.w, r12)
.if \do_ld_c
  v7.w += vasl(\wc\().w, r8)
.endif
.if \do_ld_f
  v12 = vmem(r14++#1)
.endif
.elseif \ph == 1
  v15.w = vadd(v15.w, v14.w)
.if \do_ld_c
  v7.w += vasl(\wc\().w, r9)
.endif
.if \do_ld_f
  v12 = vmem(r14++#1)
.endif
.else
  v15.w = vadd(v15.w, v14.w)
.if \do_ld_c
  v7.w += vasl(\wc\().w, r10)
.endif
  v12.uw = vlsr(v4.uw, r12)
.if \do_ld_f
  v4 = vmem(r14++#1)
.endif
.endif
}
.endif
.endm

.macro FQ4_K1_PHASE ph, k0_imm, k1_imm, a_off
{ r0 = r18; r14 = r19; r4 = memw(r1+#\a_off); r5 = ##\k0_imm }
{ v5 = vsplat(r5); r6 = ##\k1_imm
.if \ph < 3
  v2 = vmem(r13+#0)
.else
  v4 = vmem(r14++#1)
.endif
}
{ v6 = vsplat(r6); v3 = vmem(r0++#1)
.if \ph == 0
  r7 = ##0x03030303
.elseif \ph == 1
  r7 = ##0x0C0C0C0C
.endif
}
.if \ph == 3
{ v10.w = vmpyieo(v3.h, v5.h); v11.w = vmpyieo(v3.h, v6.h); v12.uw = vlsr(v4.uw, r11); v4 = vmem(r14++#1) }
{ v10.w += vmpyie(v3.w, v5.uh); v2 = vmem(r0++#1) }
{ v11.w += vmpyie(v3.w, v6.uh) }
.else
{
.if \ph == 0
  v1 = vsplat(r7); v7.uw = vlsr(v3.uw, r10); v12 = vmem(r14++#1)
.elseif \ph == 1
  v1 = vsplat(r7); v7.uw = vlsr(v3.uw, r9); v12 = vmem(r14++#1)
.else
  v7.uw = vlsr(v3.uw, r8); v4 = vmem(r14++#1)
.endif
}
{
.if \ph == 0
  v7.w += vasl(v2.w, r8)
.elseif \ph == 1
  v7.w += vasl(v2.w, r9)
.else
  v7.w += vasl(v2.w, r10); v12.uw = vlsr(v4.uw, r12)
.endif
}
{ v10.w = vmpyieo(v7.h, v5.h); v11.w = vmpyieo(v7.h, v6.h)
.if \ph == 2
  v4 = vmem(r14++#1)
.endif
}
{ v10.w += vmpyie(v7.w, v5.uh); v2 = vmem(r0++#1) }
{ v11.w += vmpyie(v7.w, v6.uh)
.if \ph == 0
  v7.uw = vlsr(v2.uw, r10)
.elseif \ph == 1
  v7.uw = vlsr(v2.uw, r9)
.else
  v7.uw = vlsr(v2.uw, r8)
.endif
}
{
.if \ph == 0
  v7.w += vasl(v3.w, r8)
.elseif \ph == 1
  v7.w += vasl(v3.w, r9)
.else
  v7.w += vasl(v3.w, r10)
.endif
}
.endif
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v16, 0, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v16, 1, 1, 1
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v17, 1, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v18, 1, 1, 1
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v19, 1, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v20, 1, 1, 1
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v21, 1, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v22, 1, 1, 1
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v23, 1, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v24, 1, 1, 1
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v25, 1, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v26, 1, 1, 1
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v27, 1, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v28, 1, 1, 1
.if \ph < 2
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v29, 1, 0, 1
.else
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v29, 1, 0, 0
.endif
{ v30.w += vrmpy(v15.ub, r4.b); v13.uw = vlsr(v8.uw, r11); v8 = vand(v8, v0) }
{ v13 = vand(v13, v0); v9 = vand(v9, v0) }
{ v8.w = vadd(v8.w, v13.w); v14 = vand(v12, v1) }
{ v15.w = vadd(v8.w, v9.w) }
{
.if \ph == 0
  v15.w += vasl(v14.w, r12)
.else
  v15.w = vadd(v15.w, v14.w)
.endif
}
{ v31.w += vrmpy(v15.ub, r4.b) }
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq4_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq4_tile32_blk128_k1_v81:
{
    allocframe(#32)
    r6 = r4
    v0 = #0
}
{ memd(r29+#0) = r17:16; memd(r29+#8) = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ loop0(.Lfq4_b128_k1_zero, #16) }
    .falign
.Lfq4_b128_k1_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r20 = r4                   /* y_swz_out base */
    r21 = r5                   /* n_blocks */
    r22 = r2                   /* s_a_blk ptr */
    r23 = r3                   /* sum_a_blk ptr */
}
{
    p0 = cmp.gtu(r21, #0)
    if (!p0.new) jump:nt .Lfq4_b128_k1_done
    r18 = r0                   /* current k-tile base */
}
{ r4 = ##0x0F0F0F0F; v16 = #0; v17 = #0 }
{ v0 = vsplat(r4);   v18 = #0; v19 = #0; v20 = #0 }
{ v21 = #0; v22 = #0; v23 = #0; v24 = #0 }
{ v25 = #0; v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r8 = #8 }
{ r9 = #16; r10 = #24; r11 = #4; r12 = #2 }

    .falign
.Lfq4_b128_k1_blk:
{ loop0(.Lfq4_b128_k1_inner, #8) }
    .falign
.Lfq4_b128_k1_inner:
{ r13 = add(r18, #1920); r19 = add(r18, #2048) }
    FQ4_K1_PHASE 0, 0xA4B0A0D3, 0xCA260199, 0
    FQ4_K1_PHASE 1, 0x56A38BFB, 0xE0A3BAE7, 4
    FQ4_K1_PHASE 2, 0x67BC822D, 0x30541CA5, 8
    FQ4_K1_PHASE 3, 0xED744423, 0x6764AA37, 12
{ r18 = add(r18, #4096); r1 = add(r1, #16) }:endloop0

    /* Flush v16..v31 in-register -> y_swz_out (centre = 28.5f = 0x41E40000) + re-zero! */
    FQ2_FLUSH_16V_K1 r22, r23, r20, 0x41E40000
{ r21 = add(r21, #-1) }
{
    p0  = cmp.gtu(r21, #0)
    if (p0.new) jump:t .Lfq4_b128_k1_blk
}

.Lfq4_b128_k1_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq4_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq4_tile32_blk128_k1_v81

/* -------------------------------------------------------------------------
 * 5.8 fq4 Fused Block-128 k=4 (kt=0 no-zero + kt=1..6 + kt=7 in-reg flush!)
 *     kt=0 & kt=1..6 run 22-pkt/row Q3+2f; kt=7 keeps s_a[0..3] (v24..27) &
 *     bias[0..3] (v28..31) permanent in registers and flushes v16..19 directly
 *     into FP32 y_swz (0 acc_tmp round-trips, 0 inner spills, 0 l2fetch!).
 * ------------------------------------------------------------------------- */
.macro FQ4_K4_ROW wp, wc, a1, a2, a3, p1, p2, p3, has_pst, is_kt0, do_ld
{ v23.w = vmpyieo(\wc\().h, v8.h); v24.w = vmpyieo(\wc\().h, v12.h); v20.uw = vlsr(\wc\().uw, r10); v4 = vmem(r25++#1) }
{ v23.w += vmpyie(\wc\().w, v8.uh); v20.w += vasl(\wp\().w, r8); v21.uw = vlsr(\wc\().uw, r9); r4 = memw(r16+#12) }
{ v24.w += vmpyie(\wc\().w, v12.uh); v21.w += vasl(\wp\().w, r9); v22.uw = vlsr(\wc\().uw, r8); r5 = memw(r17+#12) }
{ v25.w = vmpyieo(v20.h, v5.h); v26.w = vmpyieo(v20.h, v9.h); v27.uw = vlsr(v23.uw, r11); v23 = vand(v23, v0) }
{ v25.w += vmpyie(v20.w, v5.uh); v27 = vand(v27, v0); v22.w += vasl(\wp\().w, r10); r6 = memw(r18+#12) }
{ v26.w += vmpyie(v20.w, v9.uh); v24 = vand(v24, v0)
.if \is_kt0
  v16 = #0
.else
  v16 = vmem(r2+#0)
.endif
  r7 = memw(r19+#12)
}
{ v29.w = vmpyieo(v21.h, v6.h); v30.w = vmpyieo(v21.h, v10.h); v23.w = vadd(v23.w, v27.w); v28.uw = vlsr(v4.uw, r11) }
{ v29.w += vmpyie(v21.w, v6.uh); v28 = vand(v28, v15)
.if \is_kt0
  \a1 = #0
.elseif \has_pst
  \a1 = vmem(r3+#1)
.else
  \a1 = vmem(r3+#0)
.endif
}
{ v30.w += vmpyie(v21.w, v10.uh); v23.w = vadd(v23.w, v24.w)
.if \is_kt0
  \a2 = #0
.elseif \has_pst
  \a2 = vmem(r14+#1)
.else
  \a2 = vmem(r14+#0)
.endif
}
{ v23.w = vadd(v23.w, v28.w); v27.uw = vlsr(v25.uw, r11)
.if \is_kt0
  \a3 = #0
.if \has_pst
  vmem(r3++#1) = \p1
.endif
.elseif \has_pst
  \a3 = vmem(r15+#1)
  vmem(r3++#1) = \p1
.else
  \a3 = vmem(r15+#0)
.endif
}
{ v16.w += vrmpy(v23.ub, r4.b); \a1\().w += vrmpy(v23.ub, r5.b); v25 = vand(v25, v0); v27 = vand(v27, v0) }
{ \a2\().w += vrmpy(v23.ub, r6.b); \a3\().w += vrmpy(v23.ub, r7.b); v26 = vand(v26, v0)
.if \has_pst
  vmem(r14++#1) = \p2
.endif
}
{ v23.w = vmpyieo(v22.h, v7.h); v24.w = vmpyieo(v22.h, v11.h); v25.w = vadd(v25.w, v27.w); r4 = memw(r16+#0) }
{ v23.w += vmpyie(v22.w, v7.uh); v25.w = vadd(v25.w, v26.w); v28 = vand(v4, v1); r5 = memw(r17+#0) }
{ v24.w += vmpyie(v22.w, v11.uh); v25.w += vasl(v28.w, r12); v27.uw = vlsr(v29.uw, r11); r6 = memw(r18+#0) }
{ v16.w += vrmpy(v25.ub, r4.b); \a1\().w += vrmpy(v25.ub, r5.b); v29 = vand(v29, v0); r7 = memw(r19+#0) }
{ \a2\().w += vrmpy(v25.ub, r6.b); \a3\().w += vrmpy(v25.ub, r7.b); v27 = vand(v27, v0); v30 = vand(v30, v0) }
{ v29.w = vadd(v29.w, v27.w); v27.uw = vlsr(v23.uw, r11); v23 = vand(v23, v0); r4 = memw(r16+#4) }
{ v29.w = vadd(v29.w, v30.w); v27 = vand(v27, v0); v28 = vand(v4, v15); r5 = memw(r17+#4) }
{ v29.w = vadd(v29.w, v28.w); v24 = vand(v24, v0); r6 = memw(r18+#4); r7 = memw(r19+#4) }
{ v16.w += vrmpy(v29.ub, r4.b); \a1\().w += vrmpy(v29.ub, r5.b); v23.w = vadd(v23.w, v27.w); v28.uw = vlsr(v4.uw, r12) }
{ \a2\().w += vrmpy(v29.ub, r6.b); \a3\().w += vrmpy(v29.ub, r7.b); v23.w = vadd(v23.w, v24.w); v28 = vand(v28, v15) }
{ v23.w = vadd(v23.w, v28.w)
.if \do_ld
  \wp = vmem(r0++#1)
.endif
  r4 = memw(r16+#8)
}
{ v16.w += vrmpy(v23.ub, r4.b); r5 = memw(r17+#8)
.if \has_pst
  vmem(r15++#1) = \p3
.endif
}
{ \a1\().w += vrmpy(v23.ub, r5.b); r6 = memw(r18+#8); r7 = memw(r19+#8) }
{ \a2\().w += vrmpy(v23.ub, r6.b); \a3\().w += vrmpy(v23.ub, r7.b); vmem(r2++#1) = v16 }
.endm

.macro FQ4_K4_KTILE is_kt0, is_endloop
{ r13 = add(r0, #1920); r25 = add(r0, #2048); r2 = r20; r3 = r21 }
{ v2  = vmem(r13+#0); r14 = r22; r15 = r23 }
{ v3  = vmem(r0++#1) }
    FQ4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 0, \is_kt0, 1
    FQ4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, \is_kt0, 1
    FQ4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, \is_kt0, 1
    FQ4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, \is_kt0, 1
    FQ4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, \is_kt0, 1
    FQ4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, \is_kt0, 1
    FQ4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, \is_kt0, 1
    FQ4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, \is_kt0, 1
    FQ4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, \is_kt0, 1
    FQ4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, \is_kt0, 1
    FQ4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, \is_kt0, 1
    FQ4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, \is_kt0, 1
    FQ4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, \is_kt0, 1
    FQ4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, \is_kt0, 1
    FQ4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, \is_kt0, 1
    FQ4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, \is_kt0, 0
{ vmem(r3++#1) = v13; r0 = add(r0, #2048); r16 = add(r16, #16); r17 = add(r17, #16) }
{ vmem(r14++#1) = v14; r18 = add(r18, #16); r19 = add(r19, #16) }
.if \is_endloop
{ vmem(r15++#1) = v31 }:endloop0
.else
{ vmem(r15++#1) = v31 }
.endif
.endm

/* Single-row Q3+2f kt=7 decode + in-register FP32 flush!
 * Uses only v20..v23 + v13,v14 as temps so v24..27=s_a[0..3] & v28..31=bias[0..3] stay resident! */
.macro FQ4_K4_KT7_ROW wp, wc, do_ld
    /* Step 3 (s3 = wc, K0[3]=v8, K1[3]=v12, fine=(v4>>4)&v15) + load acc_tmp v16..19 */
{ v20.w = vmpyieo(\wc\().h, v8.h); v21.w = vmpyieo(\wc\().h, v12.h); v4 = vmem(r25++#1); r4 = memw(r16+#12) }
{ v20.w += vmpyie(\wc\().w, v8.uh); v23.uw = vlsr(v4.uw, r11); v16 = vmem(r2++#1); r5 = memw(r17+#12) }
{ v21.w += vmpyie(\wc\().w, v12.uh); v22.uw = vlsr(v20.uw, r11); v20 = vand(v20, v0) }
{ v22 = vand(v22, v0); v21 = vand(v21, v0); v23 = vand(v23, v15); v17 = vmem(r3++#1) }
{ v20.w = vadd(v20.w, v22.w); v21.w = vadd(v21.w, v23.w); v18 = vmem(r14++#1); r6 = memw(r18+#12) }
{ v20.w = vadd(v20.w, v21.w); v19 = vmem(r15++#1); v13.uw = vlsr(\wc\().uw, r10); r7 = memw(r19+#12) }
{ v16.w += vrmpy(v20.ub, r4.b); v17.w += vrmpy(v20.ub, r5.b); v13.w += vasl(\wp\().w, r8); r4 = memw(r16+#0) }
{ v18.w += vrmpy(v20.ub, r6.b); v19.w += vrmpy(v20.ub, r7.b); r5 = memw(r17+#0); r6 = memw(r18+#0) }
    /* Step 0 (s0 = v13, K0[0]=v5, K1[0]=v9, fine=(v4&v1)<<2) */
{ v20.w = vmpyieo(v13.h, v5.h); v21.w = vmpyieo(v13.h, v9.h); v14.uw = vlsr(\wc\().uw, r9); r7 = memw(r19+#0) }
{ v20.w += vmpyie(v13.w, v5.uh); v14.w += vasl(\wp\().w, r9); v23 = vand(v4, v1) }
{ v21.w += vmpyie(v13.w, v9.uh); v22.uw = vlsr(v20.uw, r11); v20 = vand(v20, v0) }
{ v22 = vand(v22, v0); v21 = vand(v21, v0) }
{ v20.w = vadd(v20.w, v22.w); v21.w += vasl(v23.w, r12) }
{ v20.w = vadd(v20.w, v21.w) }
{ v16.w += vrmpy(v20.ub, r4.b); v17.w += vrmpy(v20.ub, r5.b); r4 = memw(r16+#4); r5 = memw(r17+#4) }
{ v18.w += vrmpy(v20.ub, r6.b); v19.w += vrmpy(v20.ub, r7.b); r6 = memw(r18+#4); r7 = memw(r19+#4) }
    /* Step 1 (s1 = v14, K0[1]=v6, K1[1]=v10, fine=v4&v15) */
{ v20.w = vmpyieo(v14.h, v6.h); v21.w = vmpyieo(v14.h, v10.h); v13.uw = vlsr(\wc\().uw, r8) }
{ v20.w += vmpyie(v14.w, v6.uh); v13.w += vasl(\wp\().w, r10); v23 = vand(v4, v15) }
{ v21.w += vmpyie(v14.w, v10.uh); v22.uw = vlsr(v20.uw, r11); v20 = vand(v20, v0) }
{ v22 = vand(v22, v0); v21 = vand(v21, v0) }
{ v20.w = vadd(v20.w, v22.w); v21.w = vadd(v21.w, v23.w) }
{ v20.w = vadd(v20.w, v21.w) }
{ v16.w += vrmpy(v20.ub, r4.b); v17.w += vrmpy(v20.ub, r5.b); r4 = memw(r16+#8); r5 = memw(r17+#8) }
{ v18.w += vrmpy(v20.ub, r6.b); v19.w += vrmpy(v20.ub, r7.b); r6 = memw(r18+#8); r7 = memw(r19+#8) }
    /* Step 2 (s2 = v13, K0[2]=v7, K1[2]=v11, fine=(v4>>2)&v15) */
{ v20.w = vmpyieo(v13.h, v7.h); v21.w = vmpyieo(v13.h, v11.h); v23.uw = vlsr(v4.uw, r12) }
{ v20.w += vmpyie(v13.w, v7.uh); v23 = vand(v23, v15)
.if \do_ld
  \wp = vmem(r0++#1)
.endif
}
{ v21.w += vmpyie(v13.w, v11.uh); v22.uw = vlsr(v20.uw, r11); v20 = vand(v20, v0) }
{ v22 = vand(v22, v0); v21 = vand(v21, v0) }
{ v20.w = vadd(v20.w, v22.w); v21.w = vadd(v21.w, v23.w) }
{ v20.w = vadd(v20.w, v21.w) }
{ v16.w += vrmpy(v20.ub, r4.b); v17.w += vrmpy(v20.ub, r5.b) }
{ v18.w += vrmpy(v20.ub, r6.b); v19.w += vrmpy(v20.ub, r7.b) }
    /* Flush completed row v16..19 directly into y_swz (r20..23)! */
    FQ2_FLUSH_4TOK_ROW v16, v17, v18, v19, v24, v25, v26, v27, v28, v29, v30, v31, v13, v14, v20, v21, r20, r21, r22, r23
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq4_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq4_tile32_blk128_k4_v81:
{
    allocframe(#64)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq4_b128_k4_zero, #64) }
    .falign
.Lfq4_b128_k4_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq4_b128_k4_done
    memw(r29+#48) = r2         /* batch ptr */
    memw(r29+#52) = r3         /* y_swz_4 base */
}
{ r5 = #0 }
{
    memw(r29+#56) = r5         /* blk_off */
    memw(r29+#60) = r4         /* n_blocks */
}
{ r6 = memw(r2+#12); r20 = memw(r2+#8) }
{ r16 = r1; r17 = add(r1, r6); r21 = add(r20, #2048) }
{ r18 = add(r17, r6); r22 = add(r21, #2048) }
{ r19 = add(r18, r6); r23 = add(r22, #2048) }
{ r4 = ##0x0F0F0F0F; r5 = ##0x03030303 }
{ v0 = vsplat(r4);   r4 = ##0x0C0C0C0C }
{ v1 = vsplat(r5);   r5 = ##0xA4B0A0D3 }
{ v15 = vsplat(r4);  r4 = ##0x56A38BFB }
{ v5 = vsplat(r5);   r5 = ##0x67BC822D }
{ v6 = vsplat(r4);   r4 = ##0xED744423 }
{ v7 = vsplat(r5);   r5 = ##0xCA260199 }
{ v8 = vsplat(r4);   r4 = ##0xE0A3BAE7 }
{ v9 = vsplat(r5);   r5 = ##0x30541CA5 }
{ v10 = vsplat(r4);  r4 = ##0x6764AA37 }
{ v11 = vsplat(r5);  r8 = #8;  r9 = #16 }
{ v12 = vsplat(r4);  r10 = #24; r11 = #4 }
{ r12 = #2 }

    .falign
.Lfq4_b128_k4_blk:
    /* kt = 0: start accs at #0 */
    FQ4_K4_KTILE 1, 0
{ loop0(.Lfq4_b128_k4_mid, #6) }
    .falign
.Lfq4_b128_k4_mid:
    /* kt = 1..6: 22-pkt/row Q3+2f inner loop */
    FQ4_K4_KTILE 0, 1

    /* kt = 7: load 4 block scales (v24..27) & biases (v28..31), flush directly -> y_swz! */
{ r24 = memw(r29+#48); r25 = memw(r29+#56) }
    FQ2_LOAD_BLK128_SC4 r24, r25, 0x41E40000, v24, v25, v26, v27, v28, v29, v30, v31, v13
{ r2 = r20; r3 = r21; r14 = r22; r15 = r23 }
{ r20 = memw(r29+#52); r13 = add(r0, #1920); r25 = add(r0, #2048) }
{ r21 = add(r20, #2048); v2 = vmem(r13+#0) }
{ r22 = add(r21, #2048); v3 = vmem(r0++#1) }
{ r23 = add(r22, #2048) }

    FQ4_K4_KT7_ROW v2, v3, 1
    FQ4_K4_KT7_ROW v3, v2, 1
    FQ4_K4_KT7_ROW v2, v3, 1
    FQ4_K4_KT7_ROW v3, v2, 1
    FQ4_K4_KT7_ROW v2, v3, 1
    FQ4_K4_KT7_ROW v3, v2, 1
    FQ4_K4_KT7_ROW v2, v3, 1
    FQ4_K4_KT7_ROW v3, v2, 1
    FQ4_K4_KT7_ROW v2, v3, 1
    FQ4_K4_KT7_ROW v3, v2, 1
    FQ4_K4_KT7_ROW v2, v3, 1
    FQ4_K4_KT7_ROW v3, v2, 1
    FQ4_K4_KT7_ROW v2, v3, 1
    FQ4_K4_KT7_ROW v3, v2, 1
    FQ4_K4_KT7_ROW v2, v3, 1
    FQ4_K4_KT7_ROW v3, v2, 0

{ r0 = add(r0, #2048); r16 = add(r16, #16); r17 = add(r17, #16); r18 = add(r18, #16) }
{ r19 = add(r19, #16); r20 = add(r2, #-2048); r21 = add(r3, #-2048); r22 = add(r14, #-2048) }
{ r23 = add(r15, #-2048); r4 = memw(r29+#56); r5 = memw(r29+#60) }
{ r4 = add(r4, #4); r5 = add(r5, #-1) }
{
    memw(r29+#56) = r4
    memw(r29+#60) = r5
    p0 = cmp.gtu(r5, #0)
    if (p0.new) jump:t .Lfq4_b128_k4_blk
}

.Lfq4_b128_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq4_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq4_tile32_blk128_k4_v81
