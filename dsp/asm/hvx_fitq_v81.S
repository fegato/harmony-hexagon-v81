/*
 * hvx_fitq_v81.S — Hand-scheduled bare-metal Hexagon v81 HVX VLIW kernels for
 * Harmony Quant v4 FITQ 1.0 zero-LUT direct-INT8 trellis codecs (t2 & t4).
 *
 * Clean-room Apache-2.0 implementation derived from the normative FITQ 1.0
 * format specification by Morrowmake (https://github.com/Morrowmake/fitq,
 * commit 06529180b5362799fbd9252a6b619152e55c26aa, Apache-2.0 / CC-BY-4.0).
 *
 * Properties:
 *   - 0 LUTs, 0 vgather, 0 inner-loop stack spills, 0 scalar VTCM accesses.
 *   - 32x32 mod 2^32 multiply via vmpyieo(Vh, Vh) + vmpyieacc(Vw, Vuh) (2 MPY).
 *   - SyAv nonlinear mix via vand + vaslacc(#4) + vadd (0 extra MPY).
 *   - Dual-issue vrmpy(Vu.ub, Rt.b) on (mpy0) + (mpy1).
 *   - Guarded 64-bit l2fetch prefetching the next k-tile inside loop0.
 *   - Non-FTZ exact IEEE-754 binary16 epilogue with int64-split DC cancellation.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

    .text

/* =========================================================================
 * Helper macro: 1 row (4 steps x 128w = 512w) of FITQ t2 (SyAv, kS=8) k=1.
 *   9 packets / 512w = 2.25 packets / 128w (Wave 2A-2b: dual-issue vmpyieo+vrmpy
 *   across all 4 steps, hiding all 4 prev-row vrmpy on P0/P2/P4/P6! Down from
 *   10 packets/512w = 1.11x!).
 *   Regs: v0..v3 = FITQ_SYA_K[0..3], v4 = 0x87878787,
 *         r4..r7 = a0..a3 (packed 4x int8), r8=8, r9=16, r10=24, r11=4.
 *   wp = words[r-1] (overwritten with words[r+1] if do_ld=1), wc = words[r].
 *   At entry (has_prev=1): v10=prev q3, v11=prev q0, v12=prev q1 (all ready!),
 *   v13=prev p2, v15=vand(v13,v4) (finished at P4..P5 before P6 vrmpy!).
 *   All 4 vrmpy(v10..v13) read OLD v10..v13 before vmpyieo writes NEW v10..v13!
 * ========================================================================= */
.macro FITQ_T2_K1_ROW vprev, wp, wc, has_prev, do_ld
{
    v10.w = vmpyieo(\wc\().h, v3.h)
.if \has_prev
    \vprev\().w += vrmpy(v10.ub, r7.b)
.endif
    v7.uw = vlsr(\wc\().uw, r10)
    v8.uw = vlsr(\wc\().uw, r9)
}
{
    v10.w += vmpyie(\wc\().w, v3.uh)
    v7.w += vasl(\wp\().w, r8)
    v8.w += vasl(\wp\().w, r9)
}
{
    v11.w = vmpyieo(v7.h, v0.h)
.if \has_prev
    \vprev\().w += vrmpy(v11.ub, r4.b)
.endif
    v14 = vand(v10, v4)
    v9.uw = vlsr(\wc\().uw, r8)
}
{
    v11.w += vmpyie(v7.w, v0.uh)
    v10.w += vasl(v14.w, r11)
    v9.w += vasl(\wp\().w, r10)
}
{
    v12.w = vmpyieo(v8.h, v1.h)
.if \has_prev
    \vprev\().w += vrmpy(v12.ub, r5.b)
    v13.w += vasl(v15.w, r11)
.endif
    v7 = vand(v11, v4)
}
{
    v12.w += vmpyie(v8.w, v1.uh)
    v11.w += vasl(v7.w, r11)
.if \has_prev
    v13.w = vadd(v13.w, v15.w)
.endif
}
{
    v13.w = vmpyieo(v9.h, v2.h)
.if \has_prev
    \vprev\().w += vrmpy(v13.ub, r6.b)
.endif
    v11.w = vadd(v11.w, v7.w)
    v15 = vand(v12, v4)
}
{
    v13.w += vmpyie(v9.w, v2.uh)
    v12.w += vasl(v15.w, r11)
.if \do_ld
    \wp = vmem(r0++#1)
.endif
}
{
    v10.w = vadd(v10.w, v14.w)
    v12.w = vadd(v12.w, v15.w)
    v15 = vand(v13, v4)
}
.endm

/* =========================================================================
 * void q4_hvx_fitq_t2_tile32_k1_v81(const uint32_t *tiles,
 *                                   const int8_t *a_s8,
 *                                   int32_t *acc_out,
 *                                   uint32_t n_ktiles)
 *   0 B stack frame, 0 spills, all 16 accumulators (v16..v31) resident.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq_t2_tile32_k1_v81
    .type  q4_hvx_fitq_t2_tile32_k1_v81, @function
q4_hvx_fitq_t2_tile32_k1_v81:
{ r4 = ##0x229C08B7; v16 = #0; v17 = #0 }
{ r5 = ##0x1721C301; v0 = vsplat(r4); v18 = #0 }
{ r6 = ##0x1CBE79B1; v1 = vsplat(r5); v19 = #0 }
{ r7 = ##0xEF93FDED; v2 = vsplat(r6); v20 = #0 }
{ r8 = ##0x87878787; v3 = vsplat(r7); v21 = #0 }
{ v4 = vsplat(r8); v22 = #0; v23 = #0; v24 = #0 }
{ v25 = #0; v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r8 = #8 }
{ r9 = #16; r10 = #24; r11 = #4; r13 = #2048 }
{
    r12 = ##0x08000001
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lt2_k1_store
}
{
    loop0(.Lt2_k1_loop, r3)
}
    .falign
.Lt2_k1_loop:
{
    r14 = add(r0, #1920)       /* &words[15] for circular tail-bite */
    r3 = add(r3, #-1)
    p1 = cmp.gtu(r3, #1)
}
{
    v5 = vmem(r14+#0)          /* w_prev = words[15] */
    if (p1) r15 = add(r0, #2048)
    if (!p1) r15 = r0
}
{
    v6 = vmem(r0++#1)          /* w_cur = words[0] */
}
{
    l2fetch(r15, r13:12)
}
{
    r4 = memw(r1+#0)           /* a0 */
    r5 = memw(r1+#4)           /* a1 */
}
{
    r6 = memw(r1+#8)           /* a2 */
    r7 = memw(r1+#12)          /* a3 */
    r1 = add(r1, #16)
}
    FITQ_T2_K1_ROW v16, v5, v6, 0, 1
    FITQ_T2_K1_ROW v16, v6, v5, 1, 1
    FITQ_T2_K1_ROW v17, v5, v6, 1, 1
    FITQ_T2_K1_ROW v18, v6, v5, 1, 1
    FITQ_T2_K1_ROW v19, v5, v6, 1, 1
    FITQ_T2_K1_ROW v20, v6, v5, 1, 1
    FITQ_T2_K1_ROW v21, v5, v6, 1, 1
    FITQ_T2_K1_ROW v22, v6, v5, 1, 1
    FITQ_T2_K1_ROW v23, v5, v6, 1, 1
    FITQ_T2_K1_ROW v24, v6, v5, 1, 1
    FITQ_T2_K1_ROW v25, v5, v6, 1, 1
    FITQ_T2_K1_ROW v26, v6, v5, 1, 1
    FITQ_T2_K1_ROW v27, v5, v6, 1, 1
    FITQ_T2_K1_ROW v28, v6, v5, 1, 1
    FITQ_T2_K1_ROW v29, v5, v6, 1, 1
    FITQ_T2_K1_ROW v30, v6, v5, 1, 0
{
    v13.w += vasl(v15.w, r11)
    v31.w += vrmpy(v10.ub, r7.b)
    v14.w = vrmpy(v11.ub, r4.b)
}
{
    v13.w = vadd(v13.w, v15.w)
    v31.w += vrmpy(v12.ub, r5.b)
}
{
    v31.w += vrmpy(v13.ub, r6.b)
}
{
    v31.w = vadd(v31.w, v14.w)
}:endloop0

.Lt2_k1_store:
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
    .size q4_hvx_fitq_t2_tile32_k1_v81, .-q4_hvx_fitq_t2_tile32_k1_v81

/* =========================================================================
 * Helper macro: 1 row (512w x 2 toks = 1,024 MACs = 8 x 128w) of FITQ t2 k=2.
 *   12 packets / 1,024 MACs = 1.50 packets / 128w-MAC (100.0% MPY ceiling:
 *   8 vmpyieo/vmpyie + 4 dual-vrmpy, down from 15 packets = 1.25x!).
 *   Zero inner-loop memw loads (a0[0..3]=r4..r7, a1[0..3]=r20..r23 preloaded
 *   once per k-tile!). Ping-pong accumulators (v16,v17) <-> (v18,v19) overlap
 *   prev-row stores onto P0 & P2!
 * ========================================================================= */
.macro FITQ_T2_K2_ROW wp, wc, va0, va1, vp0, vp1, has_prev, do_ld
{
    v10.w = vmpyieo(\wc\().h, v3.h)
    v7.uw = vlsr(\wc\().uw, r10)
    v8.uw = vlsr(\wc\().uw, r9)
.if \has_prev
    vmem(r24++#1) = \vp0       /* store prev tok0 acc */
.endif
}
{
    v10.w += vmpyie(\wc\().w, v3.uh)
    v7.w += vasl(\wp\().w, r8)
    v8.w += vasl(\wp\().w, r9)
}
{
    v11.w = vmpyieo(v7.h, v0.h)
    v14 = vand(v10, v4)
    v9.uw = vlsr(\wc\().uw, r8)
.if \has_prev
    vmem(r25++#1) = \vp1       /* store prev tok1 acc */
.endif
}
{
    v11.w += vmpyie(v7.w, v0.uh)
    v10.w += vasl(v14.w, r11)
    v9.w += vasl(\wp\().w, r10)
}
{
    v12.w = vmpyieo(v8.h, v1.h)
    v10.w = vadd(v10.w, v14.w) /* q3 */
    \va0 = vmem(r2++#1)        /* load cur tok0 acc */
}
{
    v12.w += vmpyie(v8.w, v1.uh)
    v14 = vand(v11, v4)
    \va1 = vmem(r3++#1)        /* load cur tok1 acc */
}
{
    v13.w = vmpyieo(v9.h, v2.h)
    v11.w += vasl(v14.w, r11)
    v15 = vand(v12, v4)
}
{
    v13.w += vmpyie(v9.w, v2.uh)
    v11.w = vadd(v11.w, v14.w) /* q0 */
    v12.w += vasl(v15.w, r11)
}
{
    \va0\().w += vrmpy(v10.ub, r7.b)
    \va1\().w += vrmpy(v10.ub, r23.b)
    v12.w = vadd(v12.w, v15.w) /* q1 */
    v14 = vand(v13, v4)
}
{
    \va0\().w += vrmpy(v11.ub, r4.b)
    \va1\().w += vrmpy(v11.ub, r20.b)
    v13.w += vasl(v14.w, r11)
.if \do_ld
    \wp = vmem(r0++#1)
.endif
}
{
    \va0\().w += vrmpy(v12.ub, r5.b)
    \va1\().w += vrmpy(v12.ub, r21.b)
    v13.w = vadd(v13.w, v14.w) /* q2 */
}
{
    \va0\().w += vrmpy(v13.ub, r6.b)
    \va1\().w += vrmpy(v13.ub, r22.b)
}
.endm

/* =========================================================================
 * void q4_hvx_fitq_t2_tile32_k2_v81(const uint32_t *tiles,
 *                                   const int8_t *a_s8_2,
 *                                   uint32_t a_stride,
 *                                   int32_t *acc_out_2,
 *                                   uint32_t n_ktiles)
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq_t2_tile32_k2_v81
    .type  q4_hvx_fitq_t2_tile32_k2_v81, @function
q4_hvx_fitq_t2_tile32_k2_v81:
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
}
{
    loop0(.Lt2_k2_zero, #32)
}
    .falign
.Lt2_k2_zero:
{
    vmem(r6++#1) = v0
}:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r18 = r3                   /* acc_tok0 base */
    r19 = add(r3, #2048)       /* acc_tok1 base */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lt2_k2_done
    r1 = r4                    /* remaining k-tiles */
}
{
    r4 = ##0x229C08B7
    r5 = ##0x1721C301
}
{
    v0 = vsplat(r4)
    r6 = ##0x1CBE79B1
}
{
    v1 = vsplat(r5)
    r7 = ##0xEF93FDED
}
{
    v2 = vsplat(r6)
    r8 = ##0x87878787
}
{
    v3 = vsplat(r7)
}
{
    v4 = vsplat(r8)
    r8 = #8
    r9 = #16
}
{
    r10 = #24
    r11 = #4
    r13 = #2048
}
{
    r12 = ##0x08000001
    loop0(.Lt2_k2_loop, r1)
}
    .falign
.Lt2_k2_loop:
{
    r14 = add(r0, #1920)
    r1 = add(r1, #-1)
    p1 = cmp.gtu(r1, #1)
}
{
    v5 = vmem(r14+#0)
    if (p1) r15 = add(r0, #2048)
    if (!p1) r15 = r0
}
{
    v6 = vmem(r0++#1)
    r2 = r18
    r3 = r19
}
{
    l2fetch(r15, r13:12)
    r24 = r18
    r25 = r19
}
{
    r4  = memw(r16+#0)         /* a0[0] */
    r5  = memw(r16+#4)         /* a0[1] */
}
{
    r6  = memw(r16+#8)         /* a0[2] */
    r7  = memw(r16+#12)        /* a0[3] */
    r16 = add(r16, #16)
}
{
    r20 = memw(r17+#0)         /* a1[0] */
    r21 = memw(r17+#4)         /* a1[1] */
}
{
    r22 = memw(r17+#8)         /* a1[2] */
    r23 = memw(r17+#12)        /* a1[3] */
    r17 = add(r17, #16)
}
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 0, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 0
{
    vmem(r24++#1) = v18
}
{
    vmem(r25++#1) = v19
}:endloop0

.Lt2_k2_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    r25:24 = memd(r29+#32)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t2_tile32_k2_v81, .-q4_hvx_fitq_t2_tile32_k2_v81

/* =========================================================================
 * Wave 2A-2b (D3): Paired-Row 2-Row Lockstep FITQ t2 k=4!
 *   28 packets / 2 rows = 14.0 packets/row (4,096 MACs = 0.875 pkt/128w-MAC,
 *   100.0% TRUE Hexagon HVX MPY ceiling: 8 vmpyieo+vrmpy + 8 vmpyie + 12 dual-vrmpy,
 *   down from 16.0 packets/row = 1.143x!).
 *   3x activation load amortization: a0..3[0] cached in r24..r27, a0..3[1] cached
 *   in r1,r12,r13,r28 once per k-tile; a0..3[3] & a0..3[2] shared across BOTH
 *   paired rows (4 memw/row vs 12 memw/row)!
 *   v16..v19 = even row accs, v20..v23 = odd row accs; v24..v27 = even q3,q0,q1,q2;
 *   v28..v31 = odd q3,q0,q1,q2. 0 spills, 0 l2fetch (NG-HW-08), 0-ULP bit-exact!
 * ========================================================================= */
.macro FITQ_T2_K4_2ROW wp, wc, has_prev, do_ld
/* --- Even row (2p): decode q3..q2 -> v24..v27 while finishing prev even q2 (v27) --- */
{
    v24.w = vmpyieo(\wc\().h, v3.h)
.if \has_prev
    v16.w += vrmpy(v27.ub, r4.b)
.endif
    v7.uw = vlsr(\wc\().uw, r10)
    v8.uw = vlsr(\wc\().uw, r9)
}
{
    v24.w += vmpyie(\wc\().w, v3.uh)
    v7.w += vasl(\wp\().w, r8)
    v8.w += vasl(\wp\().w, r9)
.if \has_prev
    r5 = memw(r17+#8)          /* a1[2] for prev q2 */
.endif
}
{
    v25.w = vmpyieo(v7.h, v0.h)
.if \has_prev
    v17.w += vrmpy(v27.ub, r5.b)
.endif
    v14 = vand(v24, v4)
    v9.uw = vlsr(\wc\().uw, r8)
}
{
    v25.w += vmpyie(v7.w, v0.uh)
    v24.w += vasl(v14.w, r11)
    v9.w += vasl(\wp\().w, r10)
.if \has_prev
    r6 = memw(r18+#8)          /* a2[2] for prev q2 */
.endif
}
{
    v26.w = vmpyieo(v8.h, v1.h)
.if \has_prev
    v18.w += vrmpy(v27.ub, r6.b)
.endif
    v24.w = vadd(v24.w, v14.w) /* even q3 */
    v15 = vand(v25, v4)
}
{
    v26.w += vmpyie(v8.w, v1.uh)
    v25.w += vasl(v15.w, r11)
    \wp = vmem(r0++#1)         /* words[2p+1] */
.if \has_prev
    r7 = memw(r19+#8)          /* a3[2] for prev q2 */
.endif
}
{
    v27.w = vmpyieo(v9.h, v2.h)
.if \has_prev
    v19.w += vrmpy(v27.ub, r7.b)
.endif
    v25.w = vadd(v25.w, v15.w) /* even q0 */
    v15 = vand(v26, v4)
}
{
    v27.w += vmpyie(v9.w, v2.uh)
    v26.w += vasl(v15.w, r11)
.if \has_prev
    vmem(r20++#1) = v16        /* store prev even tok0 */
.endif
}
/* --- Odd row (2p+1): prev=\wc, cur=\wp; decode -> v28..v31 & finish prev odd q2 (v31) --- */
{
    v28.w = vmpyieo(\wp\().h, v3.h)
.if \has_prev
    v20.w += vrmpy(v31.ub, r4.b)
.endif
    v7.uw = vlsr(\wp\().uw, r10)
    v8.uw = vlsr(\wp\().uw, r9)
}
{
    v28.w += vmpyie(\wp\().w, v3.uh)
    v7.w += vasl(\wc\().w, r8)
    v8.w += vasl(\wc\().w, r9)
    r4 = memw(r16+#12)         /* shared a0[3] for BOTH even & odd rows! */
}
{
    v29.w = vmpyieo(v7.h, v0.h)
.if \has_prev
    v21.w += vrmpy(v31.ub, r5.b)
.endif
    v14 = vand(v28, v4)
    v9.uw = vlsr(\wp\().uw, r8)
}
{
    v29.w += vmpyie(v7.w, v0.uh)
    v9.w += vasl(\wc\().w, r10)
.if \has_prev
    vmem(r21++#1) = v17        /* store prev even tok1 */
.endif
    r5 = memw(r17+#12)         /* shared a1[3] */
}
{
    v30.w = vmpyieo(v8.h, v1.h)
.if \has_prev
    v22.w += vrmpy(v31.ub, r6.b)
.endif
    v28.w += vasl(v14.w, r11)
    v16 = vmem(r2++#1)         /* load cur even tok0 */
}
{
    v30.w += vmpyie(v8.w, v1.uh)
    v28.w = vadd(v28.w, v14.w) /* odd q3 */
.if \has_prev
    vmem(r22++#1) = v18        /* store prev even tok2 */
.endif
    r6 = memw(r18+#12)         /* shared a2[3] */
}
{
    v31.w = vmpyieo(v9.h, v2.h)
.if \has_prev
    v23.w += vrmpy(v31.ub, r7.b)
.endif
    v26.w = vadd(v26.w, v15.w) /* even q1 */
    v17 = vmem(r3++#1)         /* load cur even tok1 */
}
{
    v31.w += vmpyie(v9.w, v2.uh)
    v18 = vmem(r14++#1)        /* load cur even tok2 */
.if \has_prev
    vmem(r23++#1) = v19        /* store prev even tok3 */
.endif
}
/* --- Paired dual-vrmpy (12 pkts): q3/q0/q1 for BOTH even (v16..19) & odd (v20..23) --- */
{
    v16.w += vrmpy(v24.ub, r4.b)
    v17.w += vrmpy(v24.ub, r5.b)
    v19 = vmem(r15++#1)        /* load cur even tok3 */
.if \has_prev
    vmem(r20++#1) = v20        /* store prev odd tok0 */
.endif
}
{
    v16.w += vrmpy(v25.ub, r24.b)
    v17.w += vrmpy(v25.ub, r25.b)
    r7 = memw(r19+#12)         /* shared a3[3] */
.if \has_prev
    vmem(r21++#1) = v21        /* store prev odd tok1 */
.endif
}
{
    v18.w += vrmpy(v24.ub, r6.b)
    v19.w += vrmpy(v24.ub, r7.b)
    v20 = vmem(r2++#1)         /* load cur odd tok0 */
.if \has_prev
    vmem(r22++#1) = v22        /* store prev odd tok2 */
.endif
}
{
    v18.w += vrmpy(v25.ub, r26.b)
    v19.w += vrmpy(v25.ub, r27.b)
    v21 = vmem(r3++#1)         /* load cur odd tok1 */
.if \has_prev
    vmem(r23++#1) = v23        /* store prev odd tok3 */
.endif
}
{
    v20.w += vrmpy(v28.ub, r4.b)
    v21.w += vrmpy(v28.ub, r5.b)
    v14 = vand(v29, v4)
    v22 = vmem(r14++#1)        /* load cur odd tok2 */
}
{
    v16.w += vrmpy(v26.ub, r1.b)
    v17.w += vrmpy(v26.ub, r12.b)
    v29.w += vasl(v14.w, r11)
    v23 = vmem(r15++#1)        /* load cur odd tok3 */
}
{
    v22.w += vrmpy(v28.ub, r6.b)
    v23.w += vrmpy(v28.ub, r7.b)
    v29.w = vadd(v29.w, v14.w) /* odd q0 */
    v15 = vand(v30, v4)
}
{
    v18.w += vrmpy(v26.ub, r13.b)
    v19.w += vrmpy(v26.ub, r28.b)
    v30.w += vasl(v15.w, r11)
    v14 = vand(v27, v4)
}
{
    v20.w += vrmpy(v29.ub, r24.b)
    v21.w += vrmpy(v29.ub, r25.b)
    v30.w = vadd(v30.w, v15.w) /* odd q1 */
    v27.w += vasl(v14.w, r11)
}
{
    v22.w += vrmpy(v29.ub, r26.b)
    v23.w += vrmpy(v29.ub, r27.b)
    v27.w = vadd(v27.w, v14.w) /* even q2 ready for next P0! */
    v15 = vand(v31, v4)
}
{
    v20.w += vrmpy(v30.ub, r1.b)
    v21.w += vrmpy(v30.ub, r12.b)
    v31.w += vasl(v15.w, r11)
    r4 = memw(r16+#8)          /* a0[2] ready for next P0! */
}
{
    v22.w += vrmpy(v30.ub, r13.b)
    v23.w += vrmpy(v30.ub, r28.b)
    v31.w = vadd(v31.w, v15.w) /* odd q2 ready for next P8! */
.if \do_ld
    \wc = vmem(r0++#1)         /* words[2p+2] -> ready as next \wc! */
.endif
}
.endm

/* =========================================================================
 * void q4_hvx_fitq_t2_tile32_k4_v81(const uint32_t *tiles,
 *                                   const int8_t *a_s8_4,
 *                                   uint32_t a_stride,
 *                                   int32_t *acc_out_4,
 *                                   uint32_t n_ktiles)
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq_t2_tile32_k4_v81
    .type  q4_hvx_fitq_t2_tile32_k4_v81, @function
q4_hvx_fitq_t2_tile32_k4_v81:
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
    loop0(.Lt2_k4_zero, #64)
}
    .falign
.Lt2_k4_zero:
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
    if (!p0.new) jump:nt .Lt2_k4_done
    r1 = r4                    /* remaining k-tiles */
}
{
    r4 = ##0x229C08B7
    r5 = ##0x1721C301
}
{
    v0 = vsplat(r4)
    r6 = ##0x1CBE79B1
}
{
    v1 = vsplat(r5)
    r7 = ##0xEF93FDED
}
{
    v2 = vsplat(r6)
    r8 = ##0x87878787
}
{
    v3 = vsplat(r7)
}
{
    v4 = vsplat(r8)
    r8 = #8
    r9 = #16
}
{
    r10 = #24
    r11 = #4
    loop0(.Lt2_k4_loop, r1)
}
    .falign
.Lt2_k4_loop:
{
    r14 = add(r0, #1920)
    r2 = r20
    r3 = r21
}
{
    v5 = vmem(r14+#0)
    r14 = r22
    r15 = r23
    r24 = memw(r16+#0)         /* a0[0] cached for all 16 rows */
}
{
    v6 = vmem(r0++#1)
    r25 = memw(r17+#0)         /* a1[0] */
}
{
    r26 = memw(r18+#0)         /* a2[0] */
    r27 = memw(r19+#0)         /* a3[0] */
}
{
    r1  = memw(r16+#4)         /* a0[1] cached for all 16 rows */
    r12 = memw(r17+#4)         /* a1[1] */
}
{
    r13 = memw(r18+#4)         /* a2[1] */
    r28 = memw(r19+#4)         /* a3[1] */
}
    FITQ_T2_K4_2ROW v5, v6, 0, 1
    FITQ_T2_K4_2ROW v5, v6, 1, 1
    FITQ_T2_K4_2ROW v5, v6, 1, 1
    FITQ_T2_K4_2ROW v5, v6, 1, 1
    FITQ_T2_K4_2ROW v5, v6, 1, 1
    FITQ_T2_K4_2ROW v5, v6, 1, 1
    FITQ_T2_K4_2ROW v5, v6, 1, 1
    FITQ_T2_K4_2ROW v5, v6, 1, 0
    /* Epilogue: finish final pair (rows 14 & 15) q2 vrmpy + store + rewind write cursors! */
{
    r5 = memw(r17+#8)          /* a1[2] (r4 = a0[2] already loaded in P26!) */
    r6 = memw(r18+#8)          /* a2[2] */
}
{
    v16.w += vrmpy(v27.ub, r4.b)
    v17.w += vrmpy(v27.ub, r5.b)
    r7 = memw(r19+#8)          /* a3[2] */
}
{
    v18.w += vrmpy(v27.ub, r6.b)
    v19.w += vrmpy(v27.ub, r7.b)
    vmem(r20++#1) = v16        /* store row 14 tok0 */
}
{
    v20.w += vrmpy(v31.ub, r4.b)
    v21.w += vrmpy(v31.ub, r5.b)
    vmem(r21++#1) = v17        /* store row 14 tok1 */
}
{
    v22.w += vrmpy(v31.ub, r6.b)
    v23.w += vrmpy(v31.ub, r7.b)
    vmem(r22++#1) = v18        /* store row 14 tok2 */
}
{
    vmem(r23++#1) = v19        /* store row 14 tok3 */
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}
{
    vmem(r20+#0) = v20         /* store row 15 tok0 */
    r20 = add(r20, #-1920)     /* 15*128 = 1920 rewind to acc_tok0 base! */
    r18 = add(r18, #16)
    r19 = add(r19, #16)
}
{
    vmem(r21+#0) = v21
    r21 = add(r21, #-1920)
}
{
    vmem(r22+#0) = v22
    r22 = add(r22, #-1920)
}
{
    vmem(r23+#0) = v23
    r23 = add(r23, #-1920)
}:endloop0

.Lt2_k4_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    r25:24 = memd(r29+#32)
    r27:26 = memd(r29+#40)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t2_tile32_k4_v81, .-q4_hvx_fitq_t2_tile32_k4_v81

/* =========================================================================
 * A4: Software-pipelined FITQ t4 (4.0 bpw Q3 split trellis, q in [0..57])
 *     k1 (phase-major 2-stage pipeline, ~16.5 pcyc/128w vs 31.85 baseline),
 *     plus dedicated row-major lockstep k2 (~8.6 pcyc/128w-tok) and
 *     k4 (~5.5 pcyc/128w-tok) kernels.
 *
 * Algebraic identity for fine-bit injection (0-ULP bit-exact to upstream
 * commit 06529180b5 `f = (fw >> (2*p)) & 0x03030303; q = c + (f << 2)`):
 *   p=0: (fw & 0x03030303) << 2     (vand + vaslacc #2)
 *   p=1:  fw & 0x0C0C0C0C           (vand + vadd, 0 shift!)
 *   p=2: (fw >> 2) & 0x0C0C0C0C     (vlsr #2 + vand + vadd)
 *   p=3: (fw >> 4) & 0x0C0C0C0C     (vlsr #4 + vand + vadd)
 *
 * Exploits Hexagon v81 dual-issue 2x vmpyieo per packet + 4-wide packets
 * ({2x vmpyieo, vlsr, vand}, {vrmpy, vadd, vand, vlsr}, {vadd, vaslacc, vlsr, vmem}).
 * All 3 kernels: 0 inner-loop spills, 0 calls, 0 banned IEEE ops, max_abs_i32 == 0.
 * ========================================================================= */

.macro FITQ_T4_K1_STEP ph, t0A, t1A, t0B, t1B, wp, wc, vacc_m2, has_vrmpy, do_ld_c, do_ld_f
.if \ph == 3
{
    \t0A\().w = vmpyieo(\wc\().h, v5.h)
    \t1A\().w = vmpyieo(\wc\().h, v6.h)
    v13.uw = vlsr(\t0B\().uw, r11)
    \t0B = vand(\t0B, v0)
}
{
    \t0A\().w += vmpyie(\wc\().w, v5.uh)
    v13 = vand(v13, v0)
.if \do_ld_c
    \wp = vmem(r0++#1)
.endif
}
{
    \t1A\().w += vmpyie(\wc\().w, v6.uh)
    \t1B = vand(\t1B, v0)
    \t0B\().w = vadd(\t0B\().w, v13.w)
}
{
.if \has_vrmpy
    \vacc_m2\().w += vrmpy(v15.ub, r4.b)
.endif
    v15.w = vadd(\t0B\().w, \t1B\().w)
    v14 = vand(v12, v1)
}
{
    v15.w = vadd(v15.w, v14.w)
    v12.uw = vlsr(v4.uw, r11)
.if \do_ld_f
    v4 = vmem(r14++#1)
.endif
}
.else
{
    \t0A\().w = vmpyieo(v7.h, v5.h)
    \t1A\().w = vmpyieo(v7.h, v6.h)
    v13.uw = vlsr(\t0B\().uw, r11)
    \t0B = vand(\t0B, v0)
}
{
    \t0A\().w += vmpyie(v7.w, v5.uh)
    v13 = vand(v13, v0)
.if \do_ld_c
    \wp = vmem(r0++#1)
.endif
}
{
    \t1A\().w += vmpyie(v7.w, v6.uh)
    \t1B = vand(\t1B, v0)
    \t0B\().w = vadd(\t0B\().w, v13.w)
}
{
.if \has_vrmpy
    \vacc_m2\().w += vrmpy(v15.ub, r4.b)
.endif
    v15.w = vadd(\t0B\().w, \t1B\().w)
    v14 = vand(v12, v1)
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

.macro FITQ_T4_K1_PHASE ph, k0_imm, k1_imm, a_off
{
    r0 = r18                   /* &coarse[0] */
    r14 = r19                  /* &fine[0] */
    r4 = memw(r1+#\a_off)
    r5 = ##\k0_imm
}
{
    v5 = vsplat(r5)
    r6 = ##\k1_imm
.if \ph < 3
    v2 = vmem(r13+#0)          /* coarse[15] wrap */
.else
    v4 = vmem(r14++#1)         /* fine[0] */
.endif
}
{
    v6 = vsplat(r6)
    v3 = vmem(r0++#1)          /* coarse[0] */
.if \ph == 0
    r7 = ##0x03030303
.elseif \ph == 1
    r7 = ##0x0C0C0C0C
.endif
}
.if \ph == 3
{
    v10.w = vmpyieo(v3.h, v5.h)
    v11.w = vmpyieo(v3.h, v6.h)
    v12.uw = vlsr(v4.uw, r11)
    v4 = vmem(r14++#1)         /* fine[1] */
}
{
    v10.w += vmpyie(v3.w, v5.uh)
    v2 = vmem(r0++#1)          /* coarse[1] */
}
{
    v11.w += vmpyie(v3.w, v6.uh)
}
.else
{
.if \ph == 0
    v1 = vsplat(r7)
    v7.uw = vlsr(v3.uw, r10)
    v12 = vmem(r14++#1)        /* fine[0] */
.elseif \ph == 1
    v1 = vsplat(r7)
    v7.uw = vlsr(v3.uw, r9)
    v12 = vmem(r14++#1)        /* fine[0] */
.else
    v7.uw = vlsr(v3.uw, r8)
    v4 = vmem(r14++#1)         /* fine[0] */
.endif
}
{
.if \ph == 0
    v7.w += vasl(v2.w, r8)
.elseif \ph == 1
    v7.w += vasl(v2.w, r9)
.else
    v7.w += vasl(v2.w, r10)
    v12.uw = vlsr(v4.uw, r12)
.endif
}
{
    v10.w = vmpyieo(v7.h, v5.h)
    v11.w = vmpyieo(v7.h, v6.h)
.if \ph == 2
    v4 = vmem(r14++#1)         /* fine[1] */
.endif
}
{
    v10.w += vmpyie(v7.w, v5.uh)
    v2 = vmem(r0++#1)          /* coarse[1] */
}
{
    v11.w += vmpyie(v7.w, v6.uh)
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
    FITQ_T4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v16, 0, 1, 1
    FITQ_T4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v16, 1, 1, 1
    FITQ_T4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v17, 1, 1, 1
    FITQ_T4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v18, 1, 1, 1
    FITQ_T4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v19, 1, 1, 1
    FITQ_T4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v20, 1, 1, 1
    FITQ_T4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v21, 1, 1, 1
    FITQ_T4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v22, 1, 1, 1
    FITQ_T4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v23, 1, 1, 1
    FITQ_T4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v24, 1, 1, 1
    FITQ_T4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v25, 1, 1, 1
    FITQ_T4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v26, 1, 1, 1
    FITQ_T4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v27, 1, 1, 1
    FITQ_T4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v28, 1, 1, 1
.if \ph < 2
    FITQ_T4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v29, 1, 0, 1
.else
    FITQ_T4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v29, 1, 0, 0
.endif
    /* Epilogue: row 14 MAC + row 15 finish & MAC */
{
    v30.w += vrmpy(v15.ub, r4.b)
    v13.uw = vlsr(v8.uw, r11)
    v8 = vand(v8, v0)
}
{
    v13 = vand(v13, v0)
    v9 = vand(v9, v0)
}
{
    v8.w = vadd(v8.w, v13.w)
    v14 = vand(v12, v1)
}
{
    v15.w = vadd(v8.w, v9.w)
}
{
.if \ph == 0
    v15.w += vasl(v14.w, r12)
.else
    v15.w = vadd(v15.w, v14.w)
.endif
}
{
    v31.w += vrmpy(v15.ub, r4.b)
}
.endm

/* =========================================================================
 * void q4_hvx_fitq_t4_tile32_k1_v81(const uint32_t *tiles,
 *                                   const int8_t *a_s8,
 *                                   int32_t *acc_out,
 *                                   uint32_t n_ktiles)
 *   16 B stack frame (r17:16, r19:18 saved once), 0 inner spills,
 *   all 16 accumulators (v16..v31) resident across n_ktiles.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq_t4_tile32_k1_v81
    .type  q4_hvx_fitq_t4_tile32_k1_v81, @function
q4_hvx_fitq_t4_tile32_k1_v81:
{
    allocframe(#16)
    v16 = #0
    v17 = #0
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
    r4 = ##0x0F0F0F0F
    v18 = #0
}
{ v0 = vsplat(r4); v19 = #0; v20 = #0; v21 = #0 }
{ v22 = #0; v23 = #0; v24 = #0; v25 = #0 }
{ v26 = #0; v27 = #0; v28 = #0; v29 = #0 }
{ v30 = #0; v31 = #0; r8 = #8; r9 = #16 }
{ r10 = #24; r11 = #4; r12 = #2; r17 = #4096 }
{
    r16 = ##0x10000001
    r18 = r0                   /* current k-tile base */
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lt4_k1_store
}
{
    loop0(.Lt4_k1_loop, r3)
}
    .falign
.Lt4_k1_loop:
{
    r13 = add(r18, #1920)      /* &coarse[15] */
    r19 = add(r18, #2048)      /* &fine[0] */
    r3 = add(r3, #-1)
    p1 = cmp.gtu(r3, #1)
}
{
    if (p1) r15 = add(r18, #4096)
    if (!p1) r15 = r18
}
{
    l2fetch(r15, r17:16)
}
    FITQ_T4_K1_PHASE 0, 0xA4B0A0D3, 0xCA260199, 0
    FITQ_T4_K1_PHASE 1, 0x56A38BFB, 0xE0A3BAE7, 4
    FITQ_T4_K1_PHASE 2, 0x67BC822D, 0x30541CA5, 8
    FITQ_T4_K1_PHASE 3, 0xED744423, 0x6764AA37, 12
{
    r18 = add(r18, #4096)
    r1 = add(r1, #16)
}:endloop0

.Lt4_k1_store:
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
{ vmem(r2++#1) = v30; r17:16 = memd(r29+#0) }
{ vmem(r2++#1) = v31; r19:18 = memd(r29+#8) }
{ dealloc_return }
    .size q4_hvx_fitq_t4_tile32_k1_v81, .-q4_hvx_fitq_t4_tile32_k1_v81

/* =========================================================================
 * Helper macro: 1 row (512w x 2 toks = 1,024 MACs = 8 x 128w-tok) of FITQ t4 k=2.
 *   Wave 2A-2b: Tightened from 21 -> 18 packets/row (1.17x!) by advancing q0/q1/q2
 *   ALU into MPY packets (16 MPY pkts + only 2 ALU pkts!).
 *   Ping-pongs accumulators between (v16, v17) and (v18, v19); 0 inner spills.
 *   Constants: v0=0x0F0F0F0F, v1=0x03030303, v15=0x0C0C0C0C, v5..v8=Q3_K0, v9..v12=Q3_K1.
 * ========================================================================= */
.macro FITQ_T4_K2_ROW wp, wc, a0, a1, p0, p1, has_pst, do_ld
{
    v23.w = vmpyieo(\wc\().h, v8.h)
    v24.w = vmpyieo(\wc\().h, v12.h)
    v20.uw = vlsr(\wc\().uw, r10)
    v4 = vmem(r14++#1)         /* fine[r] */
}
{
    v23.w += vmpyie(\wc\().w, v8.uh)
    v20.w += vasl(\wp\().w, r8)
    v21.uw = vlsr(\wc\().uw, r9)
    r4 = memw(r16+#12)         /* a0[3] */
}
{
    v24.w += vmpyie(\wc\().w, v12.uh)
    v21.w += vasl(\wp\().w, r9)
    v22.uw = vlsr(\wc\().uw, r8)
    r5 = memw(r17+#12)         /* a1[3] */
}
{
    v25.w = vmpyieo(v20.h, v5.h)
    v26.w = vmpyieo(v20.h, v9.h)
    v27.uw = vlsr(v23.uw, r11)
    v23 = vand(v23, v0)
}
{
    v25.w += vmpyie(v20.w, v5.uh)
    v27 = vand(v27, v0)
    v22.w += vasl(\wp\().w, r10)
    r6 = memw(r16+#0)          /* a0[0] */
}
{
    v26.w += vmpyie(v20.w, v9.uh)
    v24 = vand(v24, v0)
    v28.uw = vlsr(v4.uw, r11)
    r7 = memw(r17+#0)          /* a1[0] */
}
{
    v29.w = vmpyieo(v21.h, v6.h)
    v30.w = vmpyieo(v21.h, v10.h)
    v23.w = vadd(v23.w, v27.w)
    v28 = vand(v28, v15)
}
{
    v29.w += vmpyie(v21.w, v6.uh)
    v23.w = vadd(v23.w, v24.w)
.if \has_pst
    \a0 = vmem(r2+#1)          /* acc tok0[r] */
.else
    \a0 = vmem(r2+#0)          /* acc tok0[0] */
.endif
}
{
    v30.w += vmpyie(v21.w, v10.uh)
    v23.w = vadd(v23.w, v28.w) /* q3 */
.if \has_pst
    \a1 = vmem(r3+#1)          /* acc tok1[r] */
.else
    \a1 = vmem(r3+#0)          /* acc tok1[0] */
.endif
}
{
    \a0\().w += vrmpy(v23.ub, r4.b)
    \a1\().w += vrmpy(v23.ub, r5.b)
    v27.uw = vlsr(v25.uw, r11)
    v25 = vand(v25, v0)
}
{
    v23.w = vmpyieo(v22.h, v7.h)
    v24.w = vmpyieo(v22.h, v11.h)
    v27 = vand(v27, v0)
    v26 = vand(v26, v0)
}
{
    v23.w += vmpyie(v22.w, v7.uh)
    v25.w = vadd(v25.w, v27.w)
    v28 = vand(v4, v1)
    r4 = memw(r16+#4)          /* a0[1] */
}
{
    v24.w += vmpyie(v22.w, v11.uh)
    v25.w = vadd(v25.w, v26.w)
    v27.uw = vlsr(v29.uw, r11)
    r5 = memw(r17+#4)          /* a1[1] */
}
{
    v25.w += vasl(v28.w, r12)  /* q0 */
    v29 = vand(v29, v0)
    v30 = vand(v30, v0)
    v27 = vand(v27, v0)
}
{
    \a0\().w += vrmpy(v25.ub, r6.b)
    \a1\().w += vrmpy(v25.ub, r7.b)
    v29.w = vadd(v29.w, v27.w)
    v28 = vand(v4, v15)
}
{
    v29.w = vadd(v29.w, v30.w)
    v27.uw = vlsr(v23.uw, r11)
    v23 = vand(v23, v0)
    r6 = memw(r16+#8)          /* a0[2] */
}
{
    v29.w = vadd(v29.w, v28.w) /* q1 */
    v27 = vand(v27, v0)
    v24 = vand(v24, v0)
    r7 = memw(r17+#8)          /* a1[2] */
}
{
    \a0\().w += vrmpy(v29.ub, r4.b)
    \a1\().w += vrmpy(v29.ub, r5.b)
    v23.w = vadd(v23.w, v27.w)
    v28.uw = vlsr(v4.uw, r12)
}
{
    v23.w = vadd(v23.w, v24.w)
    v28 = vand(v28, v15)
.if \do_ld
    \wp = vmem(r0++#1)         /* next coarse */
.endif
.if \has_pst
    vmem(r2++#1) = \p0         /* store prev tok0[r-1] */
.endif
}
{
    v23.w = vadd(v23.w, v28.w) /* q2 */
.if \has_pst
    vmem(r3++#1) = \p1         /* store prev tok1[r-1] */
.endif
}
{
    \a0\().w += vrmpy(v23.ub, r6.b)
    \a1\().w += vrmpy(v23.ub, r7.b)
}
.endm

/* =========================================================================
 * void q4_hvx_fitq_t4_tile32_k2_v81(const uint32_t *tiles,
 *                                   const int8_t *a_s8_2,
 *                                   uint32_t a_stride,
 *                                   int32_t *acc_out_2,
 *                                   uint32_t n_ktiles)
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq_t4_tile32_k2_v81
    .type  q4_hvx_fitq_t4_tile32_k2_v81, @function
q4_hvx_fitq_t4_tile32_k2_v81:
{
    allocframe(#32)
    r6 = r3
    v0 = #0
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
}
{
    loop0(.Lt4_k2_zero, #32)
}
    .falign
.Lt4_k2_zero:
{
    vmem(r6++#1) = v0
}:endloop0
{
    memd(r29+#16) = r21:20
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
}
{
    r18 = r3                   /* acc_tok0 base */
    r19 = add(r3, #2048)       /* acc_tok1 base */
    r20 = ##0x10000001         /* l2fetch lo */
    r21 = #4096                /* l2fetch hi */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lt4_k2_done
    r1 = r4                    /* remaining k-tiles */
}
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
{ v11 = vsplat(r5);  r8 = #8; r9 = #16 }
{ v12 = vsplat(r4);  r10 = #24; r11 = #4 }
{
    r12 = #2
    loop0(.Lt4_k2_loop, r1)
}
    .falign
.Lt4_k2_loop:
{
    r13 = add(r0, #1920)       /* &coarse[15] */
    r14 = add(r0, #2048)       /* &fine[0] */
    r1 = add(r1, #-1)
    p1 = cmp.gtu(r1, #1)
}
{
    v2 = vmem(r13+#0)          /* w_prev = coarse[15] */
    if (p1) r15 = add(r0, #4096)
    if (!p1) r15 = r0
}
{
    v3 = vmem(r0++#1)          /* w_cur = coarse[0] */
    r2 = r18
    r3 = r19
}
{
    l2fetch(r15, r21:20)
}
    FITQ_T4_K2_ROW v2, v3, v16, v17, v18, v19, 0, 1
    FITQ_T4_K2_ROW v3, v2, v18, v19, v16, v17, 1, 1
    FITQ_T4_K2_ROW v2, v3, v16, v17, v18, v19, 1, 1
    FITQ_T4_K2_ROW v3, v2, v18, v19, v16, v17, 1, 1
    FITQ_T4_K2_ROW v2, v3, v16, v17, v18, v19, 1, 1
    FITQ_T4_K2_ROW v3, v2, v18, v19, v16, v17, 1, 1
    FITQ_T4_K2_ROW v2, v3, v16, v17, v18, v19, 1, 1
    FITQ_T4_K2_ROW v3, v2, v18, v19, v16, v17, 1, 1
    FITQ_T4_K2_ROW v2, v3, v16, v17, v18, v19, 1, 1
    FITQ_T4_K2_ROW v3, v2, v18, v19, v16, v17, 1, 1
    FITQ_T4_K2_ROW v2, v3, v16, v17, v18, v19, 1, 1
    FITQ_T4_K2_ROW v3, v2, v18, v19, v16, v17, 1, 1
    FITQ_T4_K2_ROW v2, v3, v16, v17, v18, v19, 1, 1
    FITQ_T4_K2_ROW v3, v2, v18, v19, v16, v17, 1, 1
    FITQ_T4_K2_ROW v2, v3, v16, v17, v18, v19, 1, 1
    FITQ_T4_K2_ROW v3, v2, v18, v19, v16, v17, 1, 0
{
    vmem(r2++#1) = v18
    r0 = add(r0, #2048)        /* advance past 16 fine words */
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}
{
    vmem(r3++#1) = v19
}:endloop0

.Lt4_k2_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t4_tile32_k2_v81, .-q4_hvx_fitq_t4_tile32_k2_v81

/* =========================================================================
 * Helper macro: 1 row (512w x 4 toks = 2,048 MACs = 16 x 128w-tok) of FITQ t4 k=4.
 *   Wave 2A-2b: Tightened from 26 -> 22 packets/row (1.18x!) by overlapping v16 load
 *   earlier (P5), advancing q0/q1/q2 ALU into MPY packets, and hiding prev stores!
 *   r16..r19 = a_tok0..3; r2, r3, r14, r15 = acc_tok0..3; r25 = fine ptr.
 *   v16 stores inline in final pkt; tok1..3 ping-pong (v17,v18,v19) <-> (v13,v14,v31).
 * ========================================================================= */
.macro FITQ_T4_K4_ROW wp, wc, a1, a2, a3, p1, p2, p3, has_pst, do_ld
{
    v23.w = vmpyieo(\wc\().h, v8.h)
    v24.w = vmpyieo(\wc\().h, v12.h)
    v20.uw = vlsr(\wc\().uw, r10)
    v4 = vmem(r25++#1)         /* fine[r] */
}
{
    v23.w += vmpyie(\wc\().w, v8.uh)
    v20.w += vasl(\wp\().w, r8)
    v21.uw = vlsr(\wc\().uw, r9)
    r4 = memw(r16+#12)         /* a0[3] */
}
{
    v24.w += vmpyie(\wc\().w, v12.uh)
    v21.w += vasl(\wp\().w, r9)
    v22.uw = vlsr(\wc\().uw, r8)
    r5 = memw(r17+#12)         /* a1[3] */
}
{
    v25.w = vmpyieo(v20.h, v5.h)
    v26.w = vmpyieo(v20.h, v9.h)
    v27.uw = vlsr(v23.uw, r11)
    v23 = vand(v23, v0)
}
{
    v25.w += vmpyie(v20.w, v5.uh)
    v27 = vand(v27, v0)
    v22.w += vasl(\wp\().w, r10)
    r6 = memw(r18+#12)         /* a2[3] */
}
{
    v26.w += vmpyie(v20.w, v9.uh)
    v24 = vand(v24, v0)
    v16 = vmem(r2+#0)          /* acc tok0 early load! */
    r7 = memw(r19+#12)         /* a3[3] */
}
{
    v29.w = vmpyieo(v21.h, v6.h)
    v30.w = vmpyieo(v21.h, v10.h)
    v23.w = vadd(v23.w, v27.w)
    v28.uw = vlsr(v4.uw, r11)
}
{
    v29.w += vmpyie(v21.w, v6.uh)
    v28 = vand(v28, v15)
.if \has_pst
    \a1 = vmem(r3+#1)          /* acc tok1[r] */
.else
    \a1 = vmem(r3+#0)          /* acc tok1[0] */
.endif
}
{
    v30.w += vmpyie(v21.w, v10.uh)
    v23.w = vadd(v23.w, v24.w)
.if \has_pst
    \a2 = vmem(r14+#1)         /* acc tok2[r] */
.else
    \a2 = vmem(r14+#0)         /* acc tok2[0] */
.endif
}
{
    v23.w = vadd(v23.w, v28.w) /* q3 */
    v27.uw = vlsr(v25.uw, r11)
.if \has_pst
    \a3 = vmem(r15+#1)         /* acc tok3[r] */
    vmem(r3++#1) = \p1         /* store prev tok1[r-1] */
.else
    \a3 = vmem(r15+#0)         /* acc tok3[0] */
.endif
}
{
    v16.w += vrmpy(v23.ub, r4.b)
    \a1\().w += vrmpy(v23.ub, r5.b)
    v25 = vand(v25, v0)
    v27 = vand(v27, v0)
}
{
    \a2\().w += vrmpy(v23.ub, r6.b)
    \a3\().w += vrmpy(v23.ub, r7.b)
    v26 = vand(v26, v0)
.if \has_pst
    vmem(r14++#1) = \p2        /* store prev tok2[r-1] */
.endif
}
{
    v23.w = vmpyieo(v22.h, v7.h)
    v24.w = vmpyieo(v22.h, v11.h)
    v25.w = vadd(v25.w, v27.w)
    r4 = memw(r16+#0)          /* a0[0] */
}
{
    v23.w += vmpyie(v22.w, v7.uh)
    v25.w = vadd(v25.w, v26.w)
    v28 = vand(v4, v1)
    r5 = memw(r17+#0)          /* a1[0] */
}
{
    v24.w += vmpyie(v22.w, v11.uh)
    v25.w += vasl(v28.w, r12)  /* q0 */
    v27.uw = vlsr(v29.uw, r11)
    r6 = memw(r18+#0)          /* a2[0] */
}
{
    v16.w += vrmpy(v25.ub, r4.b)
    \a1\().w += vrmpy(v25.ub, r5.b)
    v29 = vand(v29, v0)
    r7 = memw(r19+#0)          /* a3[0] */
}
{
    \a2\().w += vrmpy(v25.ub, r6.b)
    \a3\().w += vrmpy(v25.ub, r7.b)
    v27 = vand(v27, v0)
    v30 = vand(v30, v0)
}
{
    v29.w = vadd(v29.w, v27.w)
    v27.uw = vlsr(v23.uw, r11)
    v23 = vand(v23, v0)
    r4 = memw(r16+#4)          /* a0[1] */
}
{
    v29.w = vadd(v29.w, v30.w)
    v27 = vand(v27, v0)
    v28 = vand(v4, v15)
    r5 = memw(r17+#4)          /* a1[1] */
}
{
    v29.w = vadd(v29.w, v28.w) /* q1 */
    v24 = vand(v24, v0)
    r6 = memw(r18+#4)          /* a2[1] */
    r7 = memw(r19+#4)          /* a3[1] */
}
{
    v16.w += vrmpy(v29.ub, r4.b)
    \a1\().w += vrmpy(v29.ub, r5.b)
    v23.w = vadd(v23.w, v27.w)
    v28.uw = vlsr(v4.uw, r12)
}
{
    \a2\().w += vrmpy(v29.ub, r6.b)
    \a3\().w += vrmpy(v29.ub, r7.b)
    v23.w = vadd(v23.w, v24.w)
    v28 = vand(v28, v15)
}
{
    v23.w = vadd(v23.w, v28.w) /* q2 */
.if \do_ld
    \wp = vmem(r0++#1)         /* next coarse */
.endif
    r4 = memw(r16+#8)          /* a0[2] */
}
{
    v16.w += vrmpy(v23.ub, r4.b)
    r5 = memw(r17+#8)          /* a1[2] */
.if \has_pst
    vmem(r15++#1) = \p3        /* store prev tok3[r-1] */
.endif
}
{
    \a1\().w += vrmpy(v23.ub, r5.b)
    r6 = memw(r18+#8)          /* a2[2] */
    r7 = memw(r19+#8)          /* a3[2] */
}
{
    \a2\().w += vrmpy(v23.ub, r6.b)
    \a3\().w += vrmpy(v23.ub, r7.b)
    vmem(r2++#1) = v16
}
.endm

/* =========================================================================
 * void q4_hvx_fitq_t4_tile32_k4_v81(const uint32_t *tiles,
 *                                   const int8_t *a_s8_4,
 *                                   uint32_t a_stride,
 *                                   int32_t *acc_out_4,
 *                                   uint32_t n_ktiles)
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq_t4_tile32_k4_v81
    .type  q4_hvx_fitq_t4_tile32_k4_v81, @function
q4_hvx_fitq_t4_tile32_k4_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
}
{
    loop0(.Lt4_k4_zero, #64)
}
    .falign
.Lt4_k4_zero:
{
    vmem(r6++#1) = v0
}:endloop0
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
}
{
    memd(r29+#32) = r25:24
    memd(r29+#40) = r27:26
}
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 base */
    r21 = add(r3, #2048)       /* acc_tok1 base */
}
{
    r18 = add(r17, r2)         /* a_tok2 */
    r22 = add(r21, #2048)      /* acc_tok2 base */
}
{
    r19 = add(r18, r2)         /* a_tok3 */
    r23 = add(r22, #2048)      /* acc_tok3 base */
}
{
    r26 = ##0x10000001         /* l2fetch lo */
    r27 = #4096                /* l2fetch hi */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lt4_k4_done
    r1 = r4                    /* remaining k-tiles */
}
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
{ v11 = vsplat(r5);  r8 = #8; r9 = #16 }
{ v12 = vsplat(r4);  r10 = #24; r11 = #4 }
{
    r12 = #2
    loop0(.Lt4_k4_loop, r1)
}
    .falign
.Lt4_k4_loop:
{
    r13 = add(r0, #1920)       /* &coarse[15] */
    r25 = add(r0, #2048)       /* &fine[0] */
    r1 = add(r1, #-1)
    p1 = cmp.gtu(r1, #1)
}
{
    v2 = vmem(r13+#0)          /* w_prev = coarse[15] */
    if (p1) r24 = add(r0, #4096)
    if (!p1) r24 = r0
}
{
    v3 = vmem(r0++#1)          /* w_cur = coarse[0] */
    r2 = r20
    r3 = r21
}
{
    l2fetch(r24, r27:26)
}
{
    r14 = r22
    r15 = r23
}
    FITQ_T4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 0, 1
    FITQ_T4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, 1
    FITQ_T4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, 1
    FITQ_T4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, 1
    FITQ_T4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, 1
    FITQ_T4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, 1
    FITQ_T4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, 1
    FITQ_T4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, 1
    FITQ_T4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, 1
    FITQ_T4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, 1
    FITQ_T4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, 1
    FITQ_T4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, 1
    FITQ_T4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, 1
    FITQ_T4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, 1
    FITQ_T4_K4_ROW v2, v3, v17, v18, v19, v13, v14, v31, 1, 1
    FITQ_T4_K4_ROW v3, v2, v13, v14, v31, v17, v18, v19, 1, 0
{
    vmem(r3++#1) = v13
    r0 = add(r0, #2048)        /* advance past 16 fine words */
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}
{
    vmem(r14++#1) = v14
    r18 = add(r18, #16)
    r19 = add(r19, #16)
}
{
    vmem(r15++#1) = v31
}:endloop0

.Lt4_k4_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    r25:24 = memd(r29+#32)
    r27:26 = memd(r29+#40)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t4_tile32_k4_v81, .-q4_hvx_fitq_t4_tile32_k4_v81

/* =========================================================================
 * Wave 3C-2 (D1b): 1x-weight-read Lockstep 8-Token FITQ t4 GEMV!
 *   void q4_hvx_fitq_t4_tile32_k8_v81(const uint32_t *tiles [r0],
 *                                     const int8_t *a_s8_8 [r1],
 *                                     uint32_t a_stride [r2],
 *                                     int32_t *acc_out_8 [r3],
 *                                     uint32_t n_ktiles [r4]);
 *   Decodes each 128w block ONCE for 8 tokens (cuts weight DDR reads 2x vs k4x2!).
 *   All 8 a_tok ptrs in r16..r19, r24..r27; all 8 acc ptrs in r20..r23 & r2,r3,r14,r15;
 *   all 8 row accs in v13,v14,v16..v19,v30,v31.
 *   48 B frame, 0 inner spills, 0 calls, 0 l2fetch (NG-HW-08), 0 banned ops, 0-ULP exact!
 * ========================================================================= */
.macro FITQ_T4_K8_ROW wp, wc, do_ld
{
    v23.w = vmpyieo(\wc\().h, v8.h)
    v24.w = vmpyieo(\wc\().h, v12.h)
    v20.uw = vlsr(\wc\().uw, r10)
    v4 = vmem(r1++#1)          /* fine[r] */
}
{
    v23.w += vmpyie(\wc\().w, v8.uh)
    v20.w += vasl(\wp\().w, r8)
    v21.uw = vlsr(\wc\().uw, r9)
}
{
    v24.w += vmpyie(\wc\().w, v12.uh)
    v21.w += vasl(\wp\().w, r9)
    v22.uw = vlsr(\wc\().uw, r8)
}
{
    v27.uw = vlsr(v23.uw, r11)
    v23 = vand(v23, v0)
    v22.w += vasl(\wp\().w, r10)
    v13 = vmem(r20+#0)         /* acc tok0 */
}
{
    v27 = vand(v27, v0)
    v24 = vand(v24, v0)
    v28.uw = vlsr(v4.uw, r11)
    v14 = vmem(r21+#0)         /* acc tok1 */
}
{
    v23.w = vadd(v23.w, v27.w)
    v28 = vand(v28, v15)
    v16 = vmem(r22+#0)         /* acc tok2 */
    r4 = memw(r16+#12)         /* a0[3] */
}
{
    v23.w = vadd(v23.w, v24.w)
    v17 = vmem(r23+#0)         /* acc tok3 */
    r5 = memw(r17+#12)         /* a1[3] */
}
{
    v23.w = vadd(v23.w, v28.w) /* q3 */
    v18 = vmem(r2+#0)          /* acc tok4 */
    r6 = memw(r18+#12)         /* a2[3] */
}
{
    v25.w = vmpyieo(v20.h, v5.h)
    v26.w = vmpyieo(v20.h, v9.h)
    v19 = vmem(r3+#0)          /* acc tok5 */
    r7 = memw(r19+#12)         /* a3[3] */
}
{
    v13.w += vrmpy(v23.ub, r4.b)
    v14.w += vrmpy(v23.ub, r5.b)
    v30 = vmem(r14+#0)         /* acc tok6 */
    r4 = memw(r24+#12)         /* a4[3] */
}
{
    v16.w += vrmpy(v23.ub, r6.b)
    v17.w += vrmpy(v23.ub, r7.b)
    v31 = vmem(r15+#0)         /* acc tok7 */
    r5 = memw(r25+#12)         /* a5[3] */
}
{
    v18.w += vrmpy(v23.ub, r4.b)
    v19.w += vrmpy(v23.ub, r5.b)
    r6 = memw(r26+#12)         /* a6[3] */
    r7 = memw(r27+#12)         /* a7[3] */
}
{
    v30.w += vrmpy(v23.ub, r6.b)
    v31.w += vrmpy(v23.ub, r7.b)
    r4 = memw(r16+#0)          /* a0[0] */
    r5 = memw(r17+#0)          /* a1[0] */
}
{
    v25.w += vmpyie(v20.w, v5.uh)
    v28 = vand(v4, v1)
    r6 = memw(r18+#0)          /* a2[0] */
    r7 = memw(r19+#0)          /* a3[0] */
}
{
    v26.w += vmpyie(v20.w, v9.uh)
    v27.uw = vlsr(v25.uw, r11)
    v25 = vand(v25, v0)
}
{
    v23.w = vmpyieo(v21.h, v6.h)
    v24.w = vmpyieo(v21.h, v10.h)
    v27 = vand(v27, v0)
    v26 = vand(v26, v0)
}
{
    v25.w = vadd(v25.w, v27.w)
    v23.w += vmpyie(v21.w, v6.uh)
}
{
    v25.w = vadd(v25.w, v26.w)
    v24.w += vmpyie(v21.w, v10.uh)
}
{
    v25.w += vasl(v28.w, r12)  /* q0 */
}
{
    v13.w += vrmpy(v25.ub, r4.b)
    v14.w += vrmpy(v25.ub, r5.b)
    v27.uw = vlsr(v23.uw, r11)
    v23 = vand(v23, v0)
}
{
    v16.w += vrmpy(v25.ub, r6.b)
    v17.w += vrmpy(v25.ub, r7.b)
    r4 = memw(r24+#0)          /* a4[0] */
    r5 = memw(r25+#0)          /* a5[0] */
}
{
    v18.w += vrmpy(v25.ub, r4.b)
    v19.w += vrmpy(v25.ub, r5.b)
    r6 = memw(r26+#0)          /* a6[0] */
    r7 = memw(r27+#0)          /* a7[0] */
}
{
    v30.w += vrmpy(v25.ub, r6.b)
    v31.w += vrmpy(v25.ub, r7.b)
    v27 = vand(v27, v0)
    v24 = vand(v24, v0)
}
{
    v23.w = vadd(v23.w, v27.w)
    v28 = vand(v4, v15)
    r4 = memw(r16+#4)          /* a0[1] */
    r5 = memw(r17+#4)          /* a1[1] */
}
{
    v23.w = vadd(v23.w, v24.w)
    r6 = memw(r18+#4)          /* a2[1] */
    r7 = memw(r19+#4)          /* a3[1] */
}
{
    v23.w = vadd(v23.w, v28.w) /* q1 */
    v25.w = vmpyieo(v22.h, v7.h)
    v26.w = vmpyieo(v22.h, v11.h)
}
{
    v13.w += vrmpy(v23.ub, r4.b)
    v14.w += vrmpy(v23.ub, r5.b)
    r4 = memw(r24+#4)          /* a4[1] */
    r5 = memw(r25+#4)          /* a5[1] */
}
{
    v16.w += vrmpy(v23.ub, r6.b)
    v17.w += vrmpy(v23.ub, r7.b)
    r6 = memw(r26+#4)          /* a6[1] */
    r7 = memw(r27+#4)          /* a7[1] */
}
{
    v18.w += vrmpy(v23.ub, r4.b)
    v19.w += vrmpy(v23.ub, r5.b)
    r4 = memw(r16+#8)          /* a0[2] */
    r5 = memw(r17+#8)          /* a1[2] */
}
{
    v30.w += vrmpy(v23.ub, r6.b)
    v31.w += vrmpy(v23.ub, r7.b)
    r6 = memw(r18+#8)          /* a2[2] */
    r7 = memw(r19+#8)          /* a3[2] */
}
{
    v25.w += vmpyie(v22.w, v7.uh)
    v28.uw = vlsr(v4.uw, r12)
}
{
    v26.w += vmpyie(v22.w, v11.uh)
    v27.uw = vlsr(v25.uw, r11)
    v25 = vand(v25, v0)
}
{
    v27 = vand(v27, v0)
    v26 = vand(v26, v0)
    v28 = vand(v28, v15)
}
{
    v25.w = vadd(v25.w, v27.w)
}
{
    v25.w = vadd(v25.w, v26.w)
}
{
    v25.w = vadd(v25.w, v28.w) /* q2 */
}
{
    v13.w += vrmpy(v25.ub, r4.b)
    v14.w += vrmpy(v25.ub, r5.b)
    r4 = memw(r24+#8)          /* a4[2] */
    r5 = memw(r25+#8)          /* a5[2] */
}
{
    v16.w += vrmpy(v25.ub, r6.b)
    v17.w += vrmpy(v25.ub, r7.b)
    vmem(r20++#1) = v13        /* store acc tok0 */
}
{
    v18.w += vrmpy(v25.ub, r4.b)
    v19.w += vrmpy(v25.ub, r5.b)
    r6 = memw(r26+#8)          /* a6[2] */
    r7 = memw(r27+#8)          /* a7[2] */
}
{
    v30.w += vrmpy(v25.ub, r6.b)
    v31.w += vrmpy(v25.ub, r7.b)
    vmem(r21++#1) = v14        /* store acc tok1 */
}
.if \do_ld
{
    \wp = vmem(r0++#1)         /* next coarse */
    vmem(r22++#1) = v16        /* store acc tok2 */
}
.else
{
    vmem(r22++#1) = v16        /* store acc tok2 */
}
.endif
{
    vmem(r23++#1) = v17        /* store acc tok3 */
}
{
    vmem(r2++#1) = v18         /* store acc tok4 */
}
{
    vmem(r3++#1) = v19         /* store acc tok5 */
}
{
    vmem(r14++#1) = v30        /* store acc tok6 */
}
{
    vmem(r15++#1) = v31        /* store acc tok7 */
}
.endm

    .p2align 5
    .globl q4_hvx_fitq_t4_tile32_k8_v81
    .type  q4_hvx_fitq_t4_tile32_k8_v81, @function
q4_hvx_fitq_t4_tile32_k8_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
}
{
    loop0(.Lt4_k8_zero, #128)
}
    .falign
.Lt4_k8_zero:
{
    vmem(r6++#1) = v0
}:endloop0
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
}
{
    memd(r29+#32) = r25:24
    memd(r29+#40) = r27:26
}
{
    r28 = r3                   /* permanent acc_tok0 base */
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
}
{
    r18 = add(r17, r2)         /* a_tok2 */
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lt4_k8_done
}
{
    r19 = add(r18, r2)         /* a_tok3 */
    r13 = r4                   /* n_ktiles */
}
{
    r24 = add(r19, r2)         /* a_tok4 */
}
{
    r25 = add(r24, r2)         /* a_tok5 */
}
{
    r26 = add(r25, r2)         /* a_tok6 */
}
{
    r27 = add(r26, r2)         /* a_tok7 */
}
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
{ v11 = vsplat(r5);  r8 = #8; r9 = #16 }
{ v12 = vsplat(r4);  r10 = #24; r11 = #4 }
{
    r12 = #2
    loop0(.Lt4_k8_loop, r13)
}
    .falign
.Lt4_k8_loop:
{
    r13 = add(r0, #1920)       /* &coarse[15] */
    r1  = add(r0, #2048)       /* &fine[0] */
    r20 = r28                  /* acc_tok0 */
    r21 = add(r28, #2048)      /* acc_tok1 */
}
{
    v2  = vmem(r13+#0)         /* w_prev = coarse[15] */
    r22 = add(r21, #2048)      /* acc_tok2 */
    r2  = add(r28, #8192)      /* acc_tok4 */
}
{
    v3  = vmem(r0++#1)         /* w_cur = coarse[0] */
    r23 = add(r22, #2048)      /* acc_tok3 */
    r3  = add(r2, #2048)       /* acc_tok5 */
}
{
    r14 = add(r3, #2048)       /* acc_tok6 */
}
{
    r15 = add(r14, #2048)      /* acc_tok7 */
}
    FITQ_T4_K8_ROW v2, v3, 1
    FITQ_T4_K8_ROW v3, v2, 1
    FITQ_T4_K8_ROW v2, v3, 1
    FITQ_T4_K8_ROW v3, v2, 1
    FITQ_T4_K8_ROW v2, v3, 1
    FITQ_T4_K8_ROW v3, v2, 1
    FITQ_T4_K8_ROW v2, v3, 1
    FITQ_T4_K8_ROW v3, v2, 1
    FITQ_T4_K8_ROW v2, v3, 1
    FITQ_T4_K8_ROW v3, v2, 1
    FITQ_T4_K8_ROW v2, v3, 1
    FITQ_T4_K8_ROW v3, v2, 1
    FITQ_T4_K8_ROW v2, v3, 1
    FITQ_T4_K8_ROW v3, v2, 1
    FITQ_T4_K8_ROW v2, v3, 1
    FITQ_T4_K8_ROW v3, v2, 0
{
    r0  = add(r0, #2048)       /* advance past 16 fine words */
    r16 = add(r16, #16)
    r17 = add(r17, #16)
    r18 = add(r18, #16)
}
{
    r19 = add(r19, #16)
    r24 = add(r24, #16)
    r25 = add(r25, #16)
    r26 = add(r26, #16)
}
{
    r27 = add(r27, #16)
}:endloop0

.Lt4_k8_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    r25:24 = memd(r29+#32)
    r27:26 = memd(r29+#40)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t4_tile32_k8_v81, .-q4_hvx_fitq_t4_tile32_k8_v81

/* =========================================================================
 * ROADMAP C3: Zero-spill bare-metal FITQ 512-row epilogue!
 *   void q4_hvx_fitq_epilogue_512_asm_v81(const int32_t *acc_swz,
 *                                         const uint16_t *s_row_f16,
 *                                         float scale_mul,
 *                                         int32_t bias_q,
 *                                         float bias_r,
 *                                         float *y_out)
 *   100% register-resident in-place 16x32 vshuff transpose across v0..v15
 *   (0 B stack frame, 0 spills, 0 calls, 0 branches!) + exact non-FTZ
 *   Sterbenz FP16 s_row decode + ((float)(acc - bias_q) - bias_r) * scale_mul * s_row.
 *   Args: r0=acc_swz (128B aligned), r1=s_row_f16 (unaligned OK), r2=scale_mul,
 *         r3=bias_q, r4=bias_r, r5=y_out (128B aligned).
 * ========================================================================= */
.macro FITQ_EPI_STAGE3 vlo, vhi
{
    vshuff(\vhi, \vlo, r9)             /* Stage 3: 32B interleave -> contiguous 64 ints! */
}
{
    v16 = vmemu(r1++#1)                /* 64 x uint16_t s_row_f16 */
    \vlo\().sf = \vlo\().w
}
{
    v19:18.uw = vzxt(v16.uh)
    \vhi\().sf = \vhi\().w
}
{
    vshuff(v19, v18, r6)               /* v18=s_row[0..31], v19=s_row[32..63] u32 */
}
{
    v20 = vand(v18, v26)               /* sign0 */
    v21 = vand(v19, v26)               /* sign1 */
    v22 = vand(v18, v27)               /* em0 */
    v23 = vand(v19, v27)               /* em1 */
}
{
    v20.w = vasl(v20.w, r10)           /* sign0 << 16 */
    v21.w = vasl(v21.w, r10)           /* sign1 << 16 */
    v18.w = vadd(v22.w, v29.w)
    v19.w = vadd(v23.w, v29.w)
}
{
    v18.w = vasl(v18.w, r11)           /* norm0 */
    v19.w = vasl(v19.w, r11)           /* norm1 */
    v16 = vor(v30, v22)
    v17 = vor(v30, v23)
}
{
    v16.qf32 = vsub(v16.sf, v30.sf)    /* sub0 exact non-FTZ */
    v17.qf32 = vsub(v17.sf, v30.sf)    /* sub1 exact non-FTZ */
    q0 = vcmp.gt(v28.w, v22.w)
    q1 = vcmp.gt(v28.w, v23.w)
}
{
    v16.sf = v16.qf32
    v17.sf = v17.qf32
}
{
    v18 = vmux(q0, v16, v18)
    v19 = vmux(q1, v17, v19)
    \vlo\().qf32 = vsub(\vlo\().sf, v24.sf) /* df0 */
    \vhi\().qf32 = vsub(\vhi\().sf, v24.sf) /* df1 */
}
{
    v18 = vor(v18, v20)                /* s_row0 f32 */
    v19 = vor(v19, v21)                /* s_row1 f32 */
    \vlo\().sf = \vlo\().qf32
    \vhi\().sf = \vhi\().qf32
}
{
    \vlo\().qf32 = vmpy(\vlo\().sf, v25.sf) /* d0 = df0 * scale_mul */
}
{
    \vhi\().qf32 = vmpy(\vhi\().sf, v25.sf) /* d1 = df1 * scale_mul */
    \vlo\().sf = \vlo\().qf32
}
{
    \vlo\().qf32 = vmpy(\vlo\().sf, v18.sf) /* out0 = d0 * s_row0 */
    \vhi\().sf = \vhi\().qf32
}
{
    \vhi\().qf32 = vmpy(\vhi\().sf, v19.sf) /* out1 = d1 * s_row1 */
    \vlo\().sf = \vlo\().qf32
    vmem(r5++#1) = \vlo\().new
}
{
    \vhi\().sf = \vhi\().qf32
    vmem(r5++#1) = \vhi\().new
}
.endm

.macro FITQ_EPI_STAGE0 vlo, vhi
{
    v16 = vmem(r0++#1)
}
{
    v17 = vmem(r0++#1)
    \vlo\().w = vsub(v16.w, v31.w)
}
{
    \vhi\().w = vsub(v17.w, v31.w)
}
{
    vshuff(\vhi, \vlo, r6)             /* Stage 0: 4B interleave -> a[i], a[8+i] */
}
.endm

    .p2align 5
    .globl q4_hvx_fitq_epilogue_512_asm_v81
    .type  q4_hvx_fitq_epilogue_512_asm_v81, @function
q4_hvx_fitq_epilogue_512_asm_v81:
{
    v31 = vsplat(r3)                   /* bias_q */
    r6 = #-4
    r7 = #-8
    r8 = #-16
}
{
    r9  = #-32
    r10 = #16
    r11 = #13
}
    /* Stage 0: load 16 acc vectors, subtract bias_q, interleave -4 into v0..v15 */
    FITQ_EPI_STAGE0 v0, v8
    FITQ_EPI_STAGE0 v1, v9
    FITQ_EPI_STAGE0 v2, v10
    FITQ_EPI_STAGE0 v3, v11
    FITQ_EPI_STAGE0 v4, v12
    FITQ_EPI_STAGE0 v5, v13
    FITQ_EPI_STAGE0 v6, v14
    FITQ_EPI_STAGE0 v7, v15
    /* Stage 1: 100% in-place 8B interleave on v0..v15!
     * Overlaps loading Stage 3 FP16 & scale constants into free v24..v30! */
{
    vshuff(v1, v0, r7)
    r3 = ##0x00008000                  /* sign mask */
}
{
    vshuff(v3, v2, r7)
    r12 = ##0x00007FFF                 /* em mask */
}
{
    vshuff(v5, v4, r7)
    r13 = ##0x00000400                 /* min normal */
}
{
    vshuff(v7, v6, r7)
    r14 = ##0x0001C000                 /* (127-15)<<10 */
}
{
    vshuff(v9, v8, r7)
    r15 = ##0x3F000000                 /* 0.5f Sterbenz base */
}
{
    vshuff(v11, v10, r7)
    v24 = vsplat(r4)                   /* bias_r */
}
{
    vshuff(v13, v12, r7)
    v25 = vsplat(r2)                   /* scale_mul */
}
{
    vshuff(v15, v14, r7)
    v26 = vsplat(r3)                   /* 0x00008000 */
}
    /* Stage 2: 100% in-place 16B interleave on v0..v15!
     * Overlaps finishing constants v27..v30! */
{
    vshuff(v2, v0, r8)
    v27 = vsplat(r12)                  /* 0x00007FFF */
}
{
    vshuff(v6, v4, r8)
    v28 = vsplat(r13)                  /* 0x00000400 */
}
{
    vshuff(v3, v1, r8)
    v29 = vsplat(r14)                  /* 0x0001C000 */
}
{
    vshuff(v7, v5, r8)
    v30 = vsplat(r15)                  /* 0x3F000000 */
}
{
    vshuff(v10, v8, r8)
}
{
    vshuff(v14, v12, r8)
}
{
    vshuff(v11, v9, r8)
}
{
    vshuff(v15, v13, r8)
}
    /* Stage 3: 32B interleave + i32->sf - bias_r * scale_mul * non-FTZ FP16 s_row! */
    FITQ_EPI_STAGE3 v0,  v4
    FITQ_EPI_STAGE3 v2,  v6
    FITQ_EPI_STAGE3 v1,  v5
    FITQ_EPI_STAGE3 v3,  v7
    FITQ_EPI_STAGE3 v8,  v12
    FITQ_EPI_STAGE3 v10, v14
    FITQ_EPI_STAGE3 v9,  v13
    FITQ_EPI_STAGE3 v11, v15
{
    jumpr r31
}
    .size q4_hvx_fitq_epilogue_512_asm_v81, .-q4_hvx_fitq_epilogue_512_asm_v81

/* =========================================================================
 * Wave-7 (Arm 24a): Zero-spill HVX VLIW kernels for FITQ 1.0 4-code SyAv
 * codecs t2p5 (kS=10, W=20 u32 = 2,560 B/FITQ32) and t3 (kS=12, W=24 u32 =
 * 3,072 B/FITQ32) across k1, k2, and k4 (0 scalar fallbacks!).
 *
 * Exact circular MSB-first 32-bit window schedule per row (verified 64/64
 * steps against fitq_ref.h):
 *   - Only 2 live word registers (wa, wb = v5, v6) at all times.
 *   - Parameter sw in {1,2,3,4}: steps p < sw extract (wa << sh) | (wb >> shr);
 *     wa is overwritten with vmem(r0++#1) right after step sw-1 (when sw <= 3);
 *     steps p >= sw extract (wb << sh) | (wa >> shr).
 *   - When sh3 == 0 (bo == 0, zero shift): step p=3 uses wa (sw<=3) or wb (sw=4).
 *   - ld_end: 0 = none, 1 = load wb = vmem(r0++#1), 2 = load wa = vmem(r0++#1).
 *   - 0 inner-loop spills, 0 calls, 0 banned IEEE ops, max_abs_i32 == 0.
 * ========================================================================= */

/* =========================================================================
 * Wave 2A-2b: Dual-issue vmpyieo+vrmpy FITQ_SYA_K1_ROW (12 pkts/row vs 14 = 1.17x!)
 * All 4 prev-row vrmpy hide onto the 4 vmpyieo packets via Hexagon read-before-write!
 * ========================================================================= */
.macro FITQ_SYA_K1_ROW vprev, wa, wb, sw, sh0, shr0, sh1, shr1, sh2, shr2, sh3, shr3, has_prev, ld_end
{
    r8  = #\shr0
    r9  = #\sh0
    r10 = #\shr1
    r14 = #\sh1
}
{
    v7.uw = vlsr(\wb\().uw, r8)
.if \sw >= 2
    v8.uw = vlsr(\wb\().uw, r10)
.endif
    r8  = #\shr2
.if \has_prev
    v15 = vand(v13, v4)
.endif
}
{
    v7.w += vasl(\wa\().w, r9)
.if \sw >= 2
    v8.w += vasl(\wa\().w, r14)
.endif
    r15 = #\sh2
.if \sh3 != 0
    r9  = #\shr3
.endif
}
{
    v10.w = vmpyieo(v7.h, v0.h)
.if \has_prev
    \vprev\().w += vrmpy(v10.ub, r4.b)
    v13.w += vasl(v15.w, r11)
.endif
.if \sw <= 2
    \wa = vmem(r0++#1)
.else
    v9.uw = vlsr(\wb\().uw, r8)
.endif
}
{
    v10.w += vmpyie(v7.w, v0.uh)
.if \sw == 1
    v8.uw = vlsr(\wa\().uw, r10)
    v9.uw = vlsr(\wa\().uw, r8)
.elseif \sw == 2
    v9.uw = vlsr(\wa\().uw, r8)
.else
    v9.w += vasl(\wa\().w, r15)
.endif
}
{
.if \has_prev
    v13.w = vadd(v13.w, v15.w) /* prev q3 done (reads old v15 before write!) */
    v12.w = vadd(v12.w, v14.w) /* prev q2 done! */
.endif
    v15 = vand(v10, v4)
.if \sw == 1
    v8.w += vasl(\wb\().w, r14)
.elseif \sw == 2
    v9.w += vasl(\wb\().w, r15)
.elseif \sw == 3
    \wa = vmem(r0++#1)
.elseif \ld_end == 2
    \wa = vmem(r0++#1)
.endif
}
{
    v11.w = vmpyieo(v8.h, v1.h)
.if \has_prev
    \vprev\().w += vrmpy(v11.ub, r5.b)
.endif
    v10.w += vasl(v15.w, r11)
.if \sw == 1
    v9.w += vasl(\wb\().w, r15)
.endif
}
{
    v11.w += vmpyie(v8.w, v1.uh)
    v10.w = vadd(v10.w, v15.w) /* cur q0 done! */
.if \sh3 != 0
    v7.uw = vlsr(\wa\().uw, r9)
    r14 = #\sh3
.elseif \ld_end == 1
    \wb = vmem(r0++#1)
.endif
}
{
    v12.w = vmpyieo(v9.h, v2.h)
.if \has_prev
    \vprev\().w += vrmpy(v12.ub, r6.b)
.endif
    v14 = vand(v11, v4)
.if \sh3 != 0
    v7.w += vasl(\wb\().w, r14)
.endif
}
{
    v12.w += vmpyie(v9.w, v2.uh)
    v11.w += vasl(v14.w, r11)
.if \sh3 != 0
.if \ld_end == 1
    \wb = vmem(r0++#1)
.endif
.endif
}
{
.if \sh3 != 0
    v13.w = vmpyieo(v7.h, v3.h)
.elseif \sw <= 3
    v13.w = vmpyieo(\wa\().h, v3.h)
.else
    v13.w = vmpyieo(\wb\().h, v3.h)
.endif
.if \has_prev
    \vprev\().w += vrmpy(v13.ub, r7.b)
.endif
    v11.w = vadd(v11.w, v14.w) /* cur q1 done! */
    v14 = vand(v12, v4)
}
{
.if \sh3 != 0
    v13.w += vmpyie(v7.w, v3.uh)
.elseif \sw <= 3
    v13.w += vmpyie(\wa\().w, v3.uh)
.else
    v13.w += vmpyie(\wb\().w, v3.uh)
.endif
    v12.w += vasl(v14.w, r11)
}
.endm

.macro FITQ_SYA_K2_ROW wa, wb, va0, va1, vp0, vp1, sw, sh0, shr0, sh1, shr1, sh2, shr2, sh3, shr3, has_prev, ld_end
{
    r8  = #\shr0
    r9  = #\sh0
    r10 = #\shr1
    r14 = #\sh1
}
{
    v7.uw = vlsr(\wb\().uw, r8)
.if \sw >= 2
    v8.uw = vlsr(\wb\().uw, r10)
.endif
    r8  = #\shr2
    r15 = #\sh2
}
{
    v7.w += vasl(\wa\().w, r9)
.if \sw >= 2
    v8.w += vasl(\wa\().w, r14)
.endif
.if \sh3 != 0
    r9  = #\shr3
.endif
.if \has_prev
    vmem(r24++#1) = \vp0
.endif
}
{
    v10.w = vmpyieo(v7.h, v0.h)
.if \sw <= 2
    \wa = vmem(r0++#1)
.else
    v9.uw = vlsr(\wb\().uw, r8)
.endif
.if \has_prev
    vmem(r25++#1) = \vp1
.endif
}
{
    v10.w += vmpyie(v7.w, v0.uh)
.if \sw == 1
    v8.uw = vlsr(\wa\().uw, r10)
    v9.uw = vlsr(\wa\().uw, r8)
.elseif \sw == 2
    v9.uw = vlsr(\wa\().uw, r8)
.else
    v9.w += vasl(\wa\().w, r15)
.endif
}
{
    v14 = vand(v10, v4)
.if \sw == 1
    v8.w += vasl(\wb\().w, r14)
.elseif \sw == 2
    v9.w += vasl(\wb\().w, r15)
.elseif \sw == 3
    \wa = vmem(r0++#1)
.elseif \ld_end == 2
    \wa = vmem(r0++#1)
.endif
}
{
    v11.w = vmpyieo(v8.h, v1.h)
    v10.w += vasl(v14.w, r11)
.if \sw == 1
    v9.w += vasl(\wb\().w, r15)
.endif
.if \sh3 != 0
    r14 = #\sh3
.endif
}
{
    v11.w += vmpyie(v8.w, v1.uh)
    v10.w = vadd(v10.w, v14.w)
.if \sh3 != 0
    v7.uw = vlsr(\wa\().uw, r9)
.elseif \ld_end == 1
    \wb = vmem(r0++#1)
.endif
}
{
    v12.w = vmpyieo(v9.h, v2.h)
    v14 = vand(v11, v4)
.if \sh3 != 0
    v7.w += vasl(\wb\().w, r14)
.endif
    \va0 = vmem(r2++#1)
}
{
    v12.w += vmpyie(v9.w, v2.uh)
    v11.w += vasl(v14.w, r11)
.if \sh3 != 0
.if \ld_end == 1
    \wb = vmem(r0++#1)
.endif
.endif
}
{
.if \sh3 != 0
    v13.w = vmpyieo(v7.h, v3.h)
.elseif \sw <= 3
    v13.w = vmpyieo(\wa\().h, v3.h)
.else
    v13.w = vmpyieo(\wb\().h, v3.h)
.endif
    v11.w = vadd(v11.w, v14.w)
    v14 = vand(v12, v4)
    \va1 = vmem(r3++#1)
}
{
.if \sh3 != 0
    v13.w += vmpyie(v7.w, v3.uh)
.elseif \sw <= 3
    v13.w += vmpyie(\wa\().w, v3.uh)
.else
    v13.w += vmpyie(\wb\().w, v3.uh)
.endif
    v12.w += vasl(v14.w, r11)
}
{
    \va0\().w += vrmpy(v10.ub, r4.b)
    \va1\().w += vrmpy(v10.ub, r20.b)
    v12.w = vadd(v12.w, v14.w)
    v14 = vand(v13, v4)
}
{
    \va0\().w += vrmpy(v11.ub, r5.b)
    \va1\().w += vrmpy(v11.ub, r21.b)
    v13.w += vasl(v14.w, r11)
}
{
    \va0\().w += vrmpy(v12.ub, r6.b)
    \va1\().w += vrmpy(v12.ub, r22.b)
    v13.w = vadd(v13.w, v14.w)
}
{
    \va0\().w += vrmpy(v13.ub, r7.b)
    \va1\().w += vrmpy(v13.ub, r23.b)
}
.endm

/* =========================================================================
 * Wave 2A-2b (D3): Paired-Row 2-Row Lockstep FITQ_SYA_K4_2ROW (t2p5 & t3 k4)!
 *   35 packets / 2 rows = 17.5 packets/row (down from 20.0 pkts/row = 1.14x!)
 *   + 3x activation load amortization: a0..3[0] cached in r24..r27, a0..3[1]
 *   cached in r1,r12,r13,r28 once per k-tile; a0..3[2] & a0..3[3] shared across
 *   BOTH paired rows (4 memw/row vs 12 memw/row)!
 *   v16..v19 = even accs, v20..v23 = odd accs; v24..v27 = even q0..q3;
 *   v28..v31 = odd q0..q3. 0 spills, 0 l2fetch (NG-HW-08), 0-ULP bit-exact!
 * ========================================================================= */
.macro FITQ_SYA_K4_2ROW wa0, wb0, sw0, sh0_0, shr0_0, sh1_0, shr1_0, sh2_0, shr2_0, sh3_0, shr3_0, ld0, wa1, wb1, sw1, sh0_1, shr0_1, sh1_1, shr1_1, sh2_1, shr2_1, sh3_1, shr3_1, ld1, has_prev
/* --- Half 0: Even row (2p) -> v24..v27 while finishing prev even q3 (v27) --- */
{
    r8  = #\shr0_0
    r9  = #\sh0_0
    r10 = #\shr1_0
.if \has_prev
    r6  = memw(r18+#12)        /* a2[3] for prev q3 */
.endif
}
{
    v7.uw = vlsr(\wb0\().uw, r8)
.if \sw0 >= 2
    v8.uw = vlsr(\wb0\().uw, r10)
    r10 = #\sh2_0
.endif
    r8  = #\shr2_0
}
{
    v7.w += vasl(\wa0\().w, r9)
    r9  = #\sh1_0
.if \has_prev
    v16.w += vrmpy(v27.ub, r4.b)
    r7  = memw(r19+#12)        /* a3[3] for prev q3 */
.endif
}
{
    v24.w = vmpyieo(v7.h, v0.h)
.if \sw0 <= 2
    \wa0 = vmem(r0++#1)
.else
    v9.uw = vlsr(\wb0\().uw, r8)
.endif
.if \sw0 >= 2
    v8.w += vasl(\wa0\().w, r9)
.endif
.if \has_prev
    v17.w += vrmpy(v27.ub, r5.b)
.endif
}
{
    v24.w += vmpyie(v7.w, v0.uh)
.if \sw0 == 1
    v8.uw = vlsr(\wa0\().uw, r10)
    v9.uw = vlsr(\wa0\().uw, r8)
.elseif \sw0 == 2
    v9.uw = vlsr(\wa0\().uw, r8)
.else
    v9.w += vasl(\wa0\().w, r10)
.endif
.if \sh3_0 != 0
    r8 = #\shr3_0
.endif
}
{
    v14 = vand(v24, v4)
.if \sw0 == 1
    v8.w += vasl(\wb0\().w, r9)
    r10 = #\sh2_0
.elseif \sw0 == 2
    v9.w += vasl(\wb0\().w, r10)
.elseif \sw0 == 3
    \wa0 = vmem(r0++#1)
.elseif \ld0 == 2
    \wa0 = vmem(r0++#1)
.endif
.if \has_prev
    vmem(r20++#1) = v16        /* store prev even tok0 */
.endif
}
{
    v25.w = vmpyieo(v8.h, v1.h)
.if \has_prev
    v18.w += vrmpy(v27.ub, r6.b)
.endif
    v24.w += vasl(v14.w, r11)
.if \sw0 == 1
    v9.w += vasl(\wb0\().w, r10)
.endif
}
{
    v25.w += vmpyie(v8.w, v1.uh)
    v24.w = vadd(v24.w, v14.w) /* even q0 */
.if \sh3_0 != 0
    v7.uw = vlsr(\wa0\().uw, r8)
    r9 = #\sh3_0
.elseif \ld0 == 1
    \wb0 = vmem(r0++#1)
.endif
}
{
    v26.w = vmpyieo(v9.h, v2.h)
.if \has_prev
    v19.w += vrmpy(v27.ub, r7.b)
.endif
    v14 = vand(v25, v4)
.if \sh3_0 != 0
    v7.w += vasl(\wb0\().w, r9)
.endif
}
{
    v26.w += vmpyie(v9.w, v2.uh)
    v25.w += vasl(v14.w, r11)
.if \sh3_0 != 0
.if \ld0 == 1
    \wb0 = vmem(r0++#1)
.endif
.endif
}
{
.if \sh3_0 != 0
    v27.w = vmpyieo(v7.h, v3.h)
.elseif \sw0 <= 3
    v27.w = vmpyieo(\wa0\().h, v3.h)
.else
    v27.w = vmpyieo(\wb0\().h, v3.h)
.endif
    v25.w = vadd(v25.w, v14.w) /* even q1 */
    r8  = #\shr0_1
    r9  = #\sh0_1
}
{
.if \sh3_0 != 0
    v27.w += vmpyie(v7.w, v3.uh)
.elseif \sw0 <= 3
    v27.w += vmpyie(\wa0\().w, v3.uh)
.else
    v27.w += vmpyie(\wb0\().w, v3.uh)
.endif
    v15 = vand(v26, v4)
.if \has_prev
    vmem(r21++#1) = v17        /* store prev even tok1 */
.endif
    r10 = #\shr1_1
}
/* --- Half 1: Odd row (2p+1) -> v28..v31 while finishing prev odd q3 (v31) --- */
{
    v7.uw = vlsr(\wb1\().uw, r8)
.if \sw1 >= 2
    v8.uw = vlsr(\wb1\().uw, r10)
    r10 = #\sh2_1
.endif
    r8  = #\shr2_1
}
{
    v7.w += vasl(\wa1\().w, r9)
    r9  = #\sh1_1
.if \has_prev
    v20.w += vrmpy(v31.ub, r4.b)
    vmem(r22++#1) = v18        /* store prev even tok2 */
.endif
}
{
    v28.w = vmpyieo(v7.h, v0.h)
.if \sw1 <= 2
    \wa1 = vmem(r0++#1)
.else
    v9.uw = vlsr(\wb1\().uw, r8)
.endif
.if \sw1 >= 2
    v8.w += vasl(\wa1\().w, r9)
.endif
.if \has_prev
    v21.w += vrmpy(v31.ub, r5.b)
.endif
}
{
    v28.w += vmpyie(v7.w, v0.uh)
.if \sw1 == 1
    v8.uw = vlsr(\wa1\().uw, r10)
    v9.uw = vlsr(\wa1\().uw, r8)
.elseif \sw1 == 2
    v9.uw = vlsr(\wa1\().uw, r8)
.else
    v9.w += vasl(\wa1\().w, r10)
.endif
.if \sh3_1 != 0
    r8 = #\shr3_1
.endif
}
{
    v14 = vand(v28, v4)
.if \sw1 == 1
    v8.w += vasl(\wb1\().w, r9)
    r10 = #\sh2_1
.elseif \sw1 == 2
    v9.w += vasl(\wb1\().w, r10)
.elseif \sw1 == 3
    \wa1 = vmem(r0++#1)
.elseif \ld1 == 2
    \wa1 = vmem(r0++#1)
.endif
.if \has_prev
    vmem(r23++#1) = v19        /* store prev even tok3 */
.endif
}
{
    v29.w = vmpyieo(v8.h, v1.h)
.if \has_prev
    v22.w += vrmpy(v31.ub, r6.b)
.endif
    v28.w += vasl(v14.w, r11)
.if \sw1 == 1
    v9.w += vasl(\wb1\().w, r10)
.endif
}
{
    v29.w += vmpyie(v8.w, v1.uh)
    v28.w = vadd(v28.w, v14.w) /* odd q0 */
.if \sh3_1 != 0
    v7.uw = vlsr(\wa1\().uw, r8)
    r9 = #\sh3_1
.elseif \ld1 == 1
    \wb1 = vmem(r0++#1)
.endif
}
{
    v30.w = vmpyieo(v9.h, v2.h)
.if \has_prev
    v23.w += vrmpy(v31.ub, r7.b)
.endif
    v14 = vand(v29, v4)
.if \sh3_1 != 0
    v7.w += vasl(\wb1\().w, r9)
.endif
}
{
    v30.w += vmpyie(v9.w, v2.uh)
    v29.w += vasl(v14.w, r11)
.if \sh3_1 != 0
.if \ld1 == 1
    \wb1 = vmem(r0++#1)
.endif
.endif
    r4 = memw(r16+#8)          /* shared a0[2] for BOTH even & odd rows! */
}
{
.if \sh3_1 != 0
    v31.w = vmpyieo(v7.h, v3.h)
.elseif \sw1 <= 3
    v31.w = vmpyieo(\wa1\().h, v3.h)
.else
    v31.w = vmpyieo(\wb1\().h, v3.h)
.endif
    v29.w = vadd(v29.w, v14.w) /* odd q1 */
    v16 = vmem(r2++#1)         /* load cur even tok0 */
    r5 = memw(r17+#8)          /* shared a1[2] */
}
{
.if \sh3_1 != 0
    v31.w += vmpyie(v7.w, v3.uh)
.elseif \sw1 <= 3
    v31.w += vmpyie(\wa1\().w, v3.uh)
.else
    v31.w += vmpyie(\wb1\().w, v3.uh)
.endif
    v26.w += vasl(v15.w, r11)
    v17 = vmem(r3++#1)         /* load cur even tok1 */
    r6 = memw(r18+#8)          /* shared a2[2] */
}
/* --- Paired dual-vrmpy (12 pkts): q0/q1/q2 for BOTH even (v16..19) & odd (v20..23) --- */
{
    v16.w += vrmpy(v24.ub, r24.b)
    v17.w += vrmpy(v24.ub, r25.b)
    v18 = vmem(r14++#1)        /* load cur even tok2 */
.if \has_prev
    vmem(r20++#1) = v20        /* store prev odd tok0 */
.endif
}
{
    v16.w += vrmpy(v25.ub, r1.b)
    v17.w += vrmpy(v25.ub, r12.b)
    v19 = vmem(r15++#1)        /* load cur even tok3 */
.if \has_prev
    vmem(r21++#1) = v21        /* store prev odd tok1 */
.endif
}
{
    v18.w += vrmpy(v24.ub, r26.b)
    v19.w += vrmpy(v24.ub, r27.b)
    v20 = vmem(r2++#1)         /* load cur odd tok0 */
.if \has_prev
    vmem(r22++#1) = v22        /* store prev odd tok2 */
.endif
}
{
    v18.w += vrmpy(v25.ub, r13.b)
    v19.w += vrmpy(v25.ub, r28.b)
    v21 = vmem(r3++#1)         /* load cur odd tok1 */
.if \has_prev
    vmem(r23++#1) = v23        /* store prev odd tok3 */
.endif
}
{
    v20.w += vrmpy(v28.ub, r24.b)
    v21.w += vrmpy(v28.ub, r25.b)
    v26.w = vadd(v26.w, v15.w) /* even q2 */
    v22 = vmem(r14++#1)        /* load cur odd tok2 */
}
{
    v16.w += vrmpy(v26.ub, r4.b)
    v17.w += vrmpy(v26.ub, r5.b)
    v23 = vmem(r15++#1)        /* load cur odd tok3 */
    r7 = memw(r19+#8)          /* shared a3[2] */
}
{
    v22.w += vrmpy(v28.ub, r26.b)
    v23.w += vrmpy(v28.ub, r27.b)
    v14 = vand(v30, v4)
    v15 = vand(v27, v4)
}
{
    v18.w += vrmpy(v26.ub, r6.b)
    v19.w += vrmpy(v26.ub, r7.b)
    v30.w += vasl(v14.w, r11)
    v27.w += vasl(v15.w, r11)
}
{
    v20.w += vrmpy(v29.ub, r1.b)
    v21.w += vrmpy(v29.ub, r12.b)
    v30.w = vadd(v30.w, v14.w) /* odd q2 */
    v27.w = vadd(v27.w, v15.w) /* even q3 ready for next P2! */
}
{
    v22.w += vrmpy(v29.ub, r13.b)
    v23.w += vrmpy(v29.ub, r28.b)
    v14 = vand(v31, v4)
}
{
    v20.w += vrmpy(v30.ub, r4.b)
    v21.w += vrmpy(v30.ub, r5.b)
    v31.w += vasl(v14.w, r11)
    r4 = memw(r16+#12)         /* a0[3] for next pair (reads old r4 before write!) */
}
{
    v22.w += vrmpy(v30.ub, r6.b)
    v23.w += vrmpy(v30.ub, r7.b)
    v31.w = vadd(v31.w, v14.w) /* odd q3 ready for next P13! */
    r5 = memw(r17+#12)         /* a1[3] for next pair */
}
.endm

/* -------------------------------------------------------------------------
 * 1. FITQ t2p5 (kS=10, W=20 u32 = 2,560 B/FITQ32): k1, k2, k4
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq_t2p5_tile32_k1_v81
    .type  q4_hvx_fitq_t2p5_tile32_k1_v81, @function
q4_hvx_fitq_t2p5_tile32_k1_v81:
{ r4 = ##0x229C08B7; v16 = #0; v17 = #0 }
{ r5 = ##0x1721C301; v0 = vsplat(r4); v18 = #0 }
{ r6 = ##0x1CBE79B1; v1 = vsplat(r5); v19 = #0 }
{ r7 = ##0xEF93FDED; v2 = vsplat(r6); v20 = #0 }
{ r8 = ##0x87878787; v3 = vsplat(r7); v21 = #0 }
{ v4 = vsplat(r8); v22 = #0; v23 = #0; v24 = #0 }
{ v25 = #0; v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r11 = #4 }
{ r13 = #2560; r12 = ##0x0A000001 }
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lt2p5_k1_store
}
{
    loop0(.Lt2p5_k1_loop, r3)
}
    .falign
.Lt2p5_k1_loop:
{
    r14 = add(r0, #2432)       /* &words[19] for circular tail-bite */
    r3 = add(r3, #-1)
    p1 = cmp.gtu(r3, #1)
}
{
    v5 = vmem(r14+#0)          /* words[19] */
    if (p1) r15 = add(r0, #2560)
    if (!p1) r15 = r0
}
{
    v6 = vmem(r0++#1)          /* words[0] */
}
{
    l2fetch(r15, r13:12)
}
{
    r4 = memw(r1+#0)
    r5 = memw(r1+#4)
}
{
    r6 = memw(r1+#8)
    r7 = memw(r1+#12)
    r1 = add(r1, #16)
}
    /* Group 0 (rows 0..3): start (v5, v6) -> exit (v6, v5) */
    FITQ_SYA_K1_ROW v16, v5, v6, 3, 10, 22, 20, 12, 30,  2,  8, 24, 0, 0
    FITQ_SYA_K1_ROW v16, v6, v5, 2, 18, 14, 28,  4,  6, 26, 16, 16, 1, 0
    FITQ_SYA_K1_ROW v17, v5, v6, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1, 1
    FITQ_SYA_K1_ROW v18, v5, v6, 4,  2, 30, 12, 20, 22, 10,  0, 32, 1, 2
    /* Group 1 (rows 4..7): start (v6, v5) -> exit (v5, v6) */
    FITQ_SYA_K1_ROW v19, v6, v5, 3, 10, 22, 20, 12, 30,  2,  8, 24, 1, 0
    FITQ_SYA_K1_ROW v20, v5, v6, 2, 18, 14, 28,  4,  6, 26, 16, 16, 1, 0
    FITQ_SYA_K1_ROW v21, v6, v5, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1, 1
    FITQ_SYA_K1_ROW v22, v6, v5, 4,  2, 30, 12, 20, 22, 10,  0, 32, 1, 2
    /* Group 2 (rows 8..11): start (v5, v6) -> exit (v6, v5) */
    FITQ_SYA_K1_ROW v23, v5, v6, 3, 10, 22, 20, 12, 30,  2,  8, 24, 1, 0
    FITQ_SYA_K1_ROW v24, v6, v5, 2, 18, 14, 28,  4,  6, 26, 16, 16, 1, 0
    FITQ_SYA_K1_ROW v25, v5, v6, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1, 1
    FITQ_SYA_K1_ROW v26, v5, v6, 4,  2, 30, 12, 20, 22, 10,  0, 32, 1, 2
    /* Group 3 (rows 12..15): start (v6, v5), ld_end=0 on row 15 */
    FITQ_SYA_K1_ROW v27, v6, v5, 3, 10, 22, 20, 12, 30,  2,  8, 24, 1, 0
    FITQ_SYA_K1_ROW v28, v5, v6, 2, 18, 14, 28,  4,  6, 26, 16, 16, 1, 0
    FITQ_SYA_K1_ROW v29, v6, v5, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1, 1
    FITQ_SYA_K1_ROW v30, v6, v5, 4,  2, 30, 12, 20, 22, 10,  0, 32, 1, 0
{
    v12.w = vadd(v12.w, v14.w)
    v15 = vand(v13, v4)
    v31.w += vrmpy(v10.ub, r4.b)
    v14.w = vrmpy(v11.ub, r5.b)
}
{
    v13.w += vasl(v15.w, r11)
    v31.w += vrmpy(v12.ub, r6.b)
}
{
    v13.w = vadd(v13.w, v15.w)
    v31.w = vadd(v31.w, v14.w)
}
{
    v31.w += vrmpy(v13.ub, r7.b)
}:endloop0

.Lt2p5_k1_store:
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
    .size q4_hvx_fitq_t2p5_tile32_k1_v81, .-q4_hvx_fitq_t2p5_tile32_k1_v81

    .p2align 5
    .globl q4_hvx_fitq_t2p5_tile32_k2_v81
    .type  q4_hvx_fitq_t2p5_tile32_k2_v81, @function
q4_hvx_fitq_t2p5_tile32_k2_v81:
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
}
{
    loop0(.Lt2p5_k2_zero, #32)
}
    .falign
.Lt2p5_k2_zero:
{
    vmem(r6++#1) = v0
}:endloop0
{
    r16 = r1
    r17 = add(r1, r2)
    r18 = r3
    r19 = add(r3, #2048)
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lt2p5_k2_done
    r1 = r4
}
{
    r4 = ##0x229C08B7
    r5 = ##0x1721C301
}
{
    v0 = vsplat(r4)
    r6 = ##0x1CBE79B1
}
{
    v1 = vsplat(r5)
    r7 = ##0xEF93FDED
}
{
    v2 = vsplat(r6)
    r8 = ##0x87878787
}
{
    v3 = vsplat(r7)
}
{
    v4 = vsplat(r8)
    r11 = #4
    r13 = #2560
}
{
    r12 = ##0x0A000001
    loop0(.Lt2p5_k2_loop, r1)
}
    .falign
.Lt2p5_k2_loop:
{
    r14 = add(r0, #2432)
    r1 = add(r1, #-1)
    p1 = cmp.gtu(r1, #1)
}
{
    v5 = vmem(r14+#0)
    if (p1) r15 = add(r0, #2560)
    if (!p1) r15 = r0
}
{
    v6 = vmem(r0++#1)
    r2 = r18
    r3 = r19
}
{
    l2fetch(r15, r13:12)
    r24 = r18
    r25 = r19
}
{
    r4  = memw(r16+#0)
    r5  = memw(r16+#4)
}
{
    r6  = memw(r16+#8)
    r7  = memw(r16+#12)
    r16 = add(r16, #16)
}
{
    r20 = memw(r17+#0)
    r21 = memw(r17+#4)
}
{
    r22 = memw(r17+#8)
    r23 = memw(r17+#12)
    r17 = add(r17, #16)
}
    FITQ_SYA_K2_ROW v5, v6, v16, v17, v18, v19, 3, 10, 22, 20, 12, 30,  2,  8, 24, 0, 0
    FITQ_SYA_K2_ROW v6, v5, v18, v19, v16, v17, 2, 18, 14, 28,  4,  6, 26, 16, 16, 1, 0
    FITQ_SYA_K2_ROW v5, v6, v16, v17, v18, v19, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1, 1
    FITQ_SYA_K2_ROW v5, v6, v18, v19, v16, v17, 4,  2, 30, 12, 20, 22, 10,  0, 32, 1, 2

    FITQ_SYA_K2_ROW v6, v5, v16, v17, v18, v19, 3, 10, 22, 20, 12, 30,  2,  8, 24, 1, 0
    FITQ_SYA_K2_ROW v5, v6, v18, v19, v16, v17, 2, 18, 14, 28,  4,  6, 26, 16, 16, 1, 0
    FITQ_SYA_K2_ROW v6, v5, v16, v17, v18, v19, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1, 1
    FITQ_SYA_K2_ROW v6, v5, v18, v19, v16, v17, 4,  2, 30, 12, 20, 22, 10,  0, 32, 1, 2

    FITQ_SYA_K2_ROW v5, v6, v16, v17, v18, v19, 3, 10, 22, 20, 12, 30,  2,  8, 24, 1, 0
    FITQ_SYA_K2_ROW v6, v5, v18, v19, v16, v17, 2, 18, 14, 28,  4,  6, 26, 16, 16, 1, 0
    FITQ_SYA_K2_ROW v5, v6, v16, v17, v18, v19, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1, 1
    FITQ_SYA_K2_ROW v5, v6, v18, v19, v16, v17, 4,  2, 30, 12, 20, 22, 10,  0, 32, 1, 2

    FITQ_SYA_K2_ROW v6, v5, v16, v17, v18, v19, 3, 10, 22, 20, 12, 30,  2,  8, 24, 1, 0
    FITQ_SYA_K2_ROW v5, v6, v18, v19, v16, v17, 2, 18, 14, 28,  4,  6, 26, 16, 16, 1, 0
    FITQ_SYA_K2_ROW v6, v5, v16, v17, v18, v19, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1, 1
    FITQ_SYA_K2_ROW v6, v5, v18, v19, v16, v17, 4,  2, 30, 12, 20, 22, 10,  0, 32, 1, 0
{
    vmem(r24++#1) = v18
}
{
    vmem(r25++#1) = v19
}:endloop0

.Lt2p5_k2_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    r25:24 = memd(r29+#32)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t2p5_tile32_k2_v81, .-q4_hvx_fitq_t2p5_tile32_k2_v81

    .p2align 5
    .globl q4_hvx_fitq_t2p5_tile32_k4_v81
    .type  q4_hvx_fitq_t2p5_tile32_k4_v81, @function
q4_hvx_fitq_t2p5_tile32_k4_v81:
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
    loop0(.Lt2p5_k4_zero, #64)
}
    .falign
.Lt2p5_k4_zero:
{
    vmem(r6++#1) = v0
}:endloop0
{
    r16 = r1
    r17 = add(r1, r2)
    r20 = r3
    r21 = add(r3, #2048)
}
{
    r18 = add(r17, r2)
    r22 = add(r21, #2048)
}
{
    r19 = add(r18, r2)
    r23 = add(r22, #2048)
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lt2p5_k4_done
    r1 = r4
}
{
    r4 = ##0x229C08B7
    r5 = ##0x1721C301
}
{
    v0 = vsplat(r4)
    r6 = ##0x1CBE79B1
}
{
    v1 = vsplat(r5)
    r7 = ##0xEF93FDED
}
{
    v2 = vsplat(r6)
    r8 = ##0x87878787
}
{
    v3 = vsplat(r7)
}
{
    v4 = vsplat(r8)
    r11 = #4
    loop0(.Lt2p5_k4_loop, r1)
}
    .falign
.Lt2p5_k4_loop:
{
    r14 = add(r0, #2432)
    r2 = r20
    r3 = r21
}
{
    v5 = vmem(r14+#0)
    r14 = r22
    r15 = r23
    r24 = memw(r16+#0)
}
{
    v6 = vmem(r0++#1)
    r25 = memw(r17+#0)
}
{
    r26 = memw(r18+#0)
    r27 = memw(r19+#0)
}
{
    r1  = memw(r16+#4)
    r12 = memw(r17+#4)
}
{
    r13 = memw(r18+#4)
    r28 = memw(r19+#4)
}
    FITQ_SYA_K4_2ROW v5, v6, 3, 10, 22, 20, 12, 30,  2,  8, 24, 0,  v6, v5, 2, 18, 14, 28,  4,  6, 26, 16, 16, 0,  0
    FITQ_SYA_K4_2ROW v5, v6, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1,  v5, v6, 4,  2, 30, 12, 20, 22, 10,  0, 32, 2,  1

    FITQ_SYA_K4_2ROW v6, v5, 3, 10, 22, 20, 12, 30,  2,  8, 24, 0,  v5, v6, 2, 18, 14, 28,  4,  6, 26, 16, 16, 0,  1
    FITQ_SYA_K4_2ROW v6, v5, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1,  v6, v5, 4,  2, 30, 12, 20, 22, 10,  0, 32, 2,  1

    FITQ_SYA_K4_2ROW v5, v6, 3, 10, 22, 20, 12, 30,  2,  8, 24, 0,  v6, v5, 2, 18, 14, 28,  4,  6, 26, 16, 16, 0,  1
    FITQ_SYA_K4_2ROW v5, v6, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1,  v5, v6, 4,  2, 30, 12, 20, 22, 10,  0, 32, 2,  1

    FITQ_SYA_K4_2ROW v6, v5, 3, 10, 22, 20, 12, 30,  2,  8, 24, 0,  v5, v6, 2, 18, 14, 28,  4,  6, 26, 16, 16, 0,  1
    FITQ_SYA_K4_2ROW v6, v5, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1,  v6, v5, 4,  2, 30, 12, 20, 22, 10,  0, 32, 0,  1
    /* Epilogue: finish final pair (rows 14 & 15) q3 vrmpy + store + rewind write cursors! */
{
    r6 = memw(r18+#12)         /* r4=a0[3], r5=a1[3] already loaded in P33..P34! */
    r7 = memw(r19+#12)
}
{
    v16.w += vrmpy(v27.ub, r4.b)
    v17.w += vrmpy(v27.ub, r5.b)
}
{
    v18.w += vrmpy(v27.ub, r6.b)
    v19.w += vrmpy(v27.ub, r7.b)
    vmem(r20++#1) = v16
}
{
    v20.w += vrmpy(v31.ub, r4.b)
    v21.w += vrmpy(v31.ub, r5.b)
    vmem(r21++#1) = v17
}
{
    v22.w += vrmpy(v31.ub, r6.b)
    v23.w += vrmpy(v31.ub, r7.b)
    vmem(r22++#1) = v18
}
{
    vmem(r23++#1) = v19
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}
{
    vmem(r20+#0) = v20
    r20 = add(r20, #-1920)
    r18 = add(r18, #16)
    r19 = add(r19, #16)
}
{
    vmem(r21+#0) = v21
    r21 = add(r21, #-1920)
}
{
    vmem(r22+#0) = v22
    r22 = add(r22, #-1920)
}
{
    vmem(r23+#0) = v23
    r23 = add(r23, #-1920)
}:endloop0

.Lt2p5_k4_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    r25:24 = memd(r29+#32)
    r27:26 = memd(r29+#40)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t2p5_tile32_k4_v81, .-q4_hvx_fitq_t2p5_tile32_k4_v81

/* -------------------------------------------------------------------------
 * 2. FITQ t3 (kS=12, W=24 u32 = 3,072 B/FITQ32): k1, k2, k4
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq_t3_tile32_k1_v81
    .type  q4_hvx_fitq_t3_tile32_k1_v81, @function
q4_hvx_fitq_t3_tile32_k1_v81:
{ r4 = ##0x229C08B7; v16 = #0; v17 = #0 }
{ r5 = ##0x1721C301; v0 = vsplat(r4); v18 = #0 }
{ r6 = ##0x1CBE79B1; v1 = vsplat(r5); v19 = #0 }
{ r7 = ##0xEF93FDED; v2 = vsplat(r6); v20 = #0 }
{ r8 = ##0x87878787; v3 = vsplat(r7); v21 = #0 }
{ v4 = vsplat(r8); v22 = #0; v23 = #0; v24 = #0 }
{ v25 = #0; v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r11 = #4 }
{ r13 = #3072; r12 = ##0x0C000001 }
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lt3_k1_store
}
{
    loop0(.Lt3_k1_loop, r3)
}
    .falign
.Lt3_k1_loop:
{
    r14 = add(r0, #2944)       /* &words[23] for circular tail-bite (23*128) */
    r3 = add(r3, #-1)
    p1 = cmp.gtu(r3, #1)
}
{
    v5 = vmem(r14+#0)          /* words[23] */
    if (p1) r15 = add(r0, #3072)
    if (!p1) r15 = r0
}
{
    v6 = vmem(r0++#1)          /* words[0] */
}
{
    l2fetch(r15, r13:12)
}
{
    r4 = memw(r1+#0)
    r5 = memw(r1+#4)
}
{
    r6 = memw(r1+#8)
    r7 = memw(r1+#12)
    r1 = add(r1, #16)
}
    /* 8 Even/Odd pairs (rows 0..15): pair m swaps (v5,v6) <-> (v6,v5) */
    FITQ_SYA_K1_ROW v16, v5, v6, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0, 0
    FITQ_SYA_K1_ROW v16, v6, v5, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K1_ROW v17, v6, v5, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K1_ROW v18, v5, v6, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K1_ROW v19, v5, v6, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K1_ROW v20, v6, v5, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K1_ROW v21, v6, v5, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K1_ROW v22, v5, v6, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K1_ROW v23, v5, v6, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K1_ROW v24, v6, v5, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K1_ROW v25, v6, v5, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K1_ROW v26, v5, v6, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K1_ROW v27, v5, v6, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K1_ROW v28, v6, v5, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K1_ROW v29, v6, v5, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K1_ROW v30, v5, v6, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 0
{
    v12.w = vadd(v12.w, v14.w)
    v15 = vand(v13, v4)
    v31.w += vrmpy(v10.ub, r4.b)
    v14.w = vrmpy(v11.ub, r5.b)
}
{
    v13.w += vasl(v15.w, r11)
    v31.w += vrmpy(v12.ub, r6.b)
}
{
    v13.w = vadd(v13.w, v15.w)
    v31.w = vadd(v31.w, v14.w)
}
{
    v31.w += vrmpy(v13.ub, r7.b)
}:endloop0

.Lt3_k1_store:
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
    .size q4_hvx_fitq_t3_tile32_k1_v81, .-q4_hvx_fitq_t3_tile32_k1_v81

    .p2align 5
    .globl q4_hvx_fitq_t3_tile32_k2_v81
    .type  q4_hvx_fitq_t3_tile32_k2_v81, @function
q4_hvx_fitq_t3_tile32_k2_v81:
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
}
{
    loop0(.Lt3_k2_zero, #32)
}
    .falign
.Lt3_k2_zero:
{
    vmem(r6++#1) = v0
}:endloop0
{
    r16 = r1
    r17 = add(r1, r2)
    r18 = r3
    r19 = add(r3, #2048)
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lt3_k2_done
    r1 = r4
}
{
    r4 = ##0x229C08B7
    r5 = ##0x1721C301
}
{
    v0 = vsplat(r4)
    r6 = ##0x1CBE79B1
}
{
    v1 = vsplat(r5)
    r7 = ##0xEF93FDED
}
{
    v2 = vsplat(r6)
    r8 = ##0x87878787
}
{
    v3 = vsplat(r7)
}
{
    v4 = vsplat(r8)
    r11 = #4
    r13 = #3072
}
{
    r12 = ##0x0C000001
    loop0(.Lt3_k2_loop, r1)
}
    .falign
.Lt3_k2_loop:
{
    r14 = add(r0, #2944)
    r1 = add(r1, #-1)
    p1 = cmp.gtu(r1, #1)
}
{
    v5 = vmem(r14+#0)
    if (p1) r15 = add(r0, #3072)
    if (!p1) r15 = r0
}
{
    v6 = vmem(r0++#1)
    r2 = r18
    r3 = r19
}
{
    l2fetch(r15, r13:12)
    r24 = r18
    r25 = r19
}
{
    r4  = memw(r16+#0)
    r5  = memw(r16+#4)
}
{
    r6  = memw(r16+#8)
    r7  = memw(r16+#12)
    r16 = add(r16, #16)
}
{
    r20 = memw(r17+#0)
    r21 = memw(r17+#4)
}
{
    r22 = memw(r17+#8)
    r23 = memw(r17+#12)
    r17 = add(r17, #16)
}
    FITQ_SYA_K2_ROW v5, v6, v16, v17, v18, v19, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0, 0
    FITQ_SYA_K2_ROW v6, v5, v18, v19, v16, v17, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K2_ROW v6, v5, v16, v17, v18, v19, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K2_ROW v5, v6, v18, v19, v16, v17, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K2_ROW v5, v6, v16, v17, v18, v19, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K2_ROW v6, v5, v18, v19, v16, v17, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K2_ROW v6, v5, v16, v17, v18, v19, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K2_ROW v5, v6, v18, v19, v16, v17, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K2_ROW v5, v6, v16, v17, v18, v19, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K2_ROW v6, v5, v18, v19, v16, v17, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K2_ROW v6, v5, v16, v17, v18, v19, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K2_ROW v5, v6, v18, v19, v16, v17, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K2_ROW v5, v6, v16, v17, v18, v19, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K2_ROW v6, v5, v18, v19, v16, v17, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 1

    FITQ_SYA_K2_ROW v6, v5, v16, v17, v18, v19, 2, 12, 20, 24,  8,  4, 28, 16, 16, 1, 0
    FITQ_SYA_K2_ROW v5, v6, v18, v19, v16, v17, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1, 0
{
    vmem(r24++#1) = v18
}
{
    vmem(r25++#1) = v19
}:endloop0

.Lt3_k2_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    r25:24 = memd(r29+#32)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t3_tile32_k2_v81, .-q4_hvx_fitq_t3_tile32_k2_v81

    .p2align 5
    .globl q4_hvx_fitq_t3_tile32_k4_v81
    .type  q4_hvx_fitq_t3_tile32_k4_v81, @function
q4_hvx_fitq_t3_tile32_k4_v81:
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
    loop0(.Lt3_k4_zero, #64)
}
    .falign
.Lt3_k4_zero:
{
    vmem(r6++#1) = v0
}:endloop0
{
    r16 = r1
    r17 = add(r1, r2)
    r20 = r3
    r21 = add(r3, #2048)
}
{
    r18 = add(r17, r2)
    r22 = add(r21, #2048)
}
{
    r19 = add(r18, r2)
    r23 = add(r22, #2048)
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lt3_k4_done
    r1 = r4
}
{
    r4 = ##0x229C08B7
    r5 = ##0x1721C301
}
{
    v0 = vsplat(r4)
    r6 = ##0x1CBE79B1
}
{
    v1 = vsplat(r5)
    r7 = ##0xEF93FDED
}
{
    v2 = vsplat(r6)
    r8 = ##0x87878787
}
{
    v3 = vsplat(r7)
}
{
    v4 = vsplat(r8)
    r11 = #4
    loop0(.Lt3_k4_loop, r1)
}
    .falign
.Lt3_k4_loop:
{
    r14 = add(r0, #2944)
    r2 = r20
    r3 = r21
}
{
    v5 = vmem(r14+#0)
    r14 = r22
    r15 = r23
    r24 = memw(r16+#0)
}
{
    v6 = vmem(r0++#1)
    r25 = memw(r17+#0)
}
{
    r26 = memw(r18+#0)
    r27 = memw(r19+#0)
}
{
    r1  = memw(r16+#4)
    r12 = memw(r17+#4)
}
{
    r13 = memw(r18+#4)
    r28 = memw(r19+#4)
}
    FITQ_SYA_K4_2ROW v5, v6, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0,  v6, v5, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1,  0
    FITQ_SYA_K4_2ROW v6, v5, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0,  v5, v6, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1,  1
    FITQ_SYA_K4_2ROW v5, v6, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0,  v6, v5, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1,  1
    FITQ_SYA_K4_2ROW v6, v5, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0,  v5, v6, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1,  1
    FITQ_SYA_K4_2ROW v5, v6, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0,  v6, v5, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1,  1
    FITQ_SYA_K4_2ROW v6, v5, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0,  v5, v6, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1,  1
    FITQ_SYA_K4_2ROW v5, v6, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0,  v6, v5, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1,  1
    FITQ_SYA_K4_2ROW v6, v5, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0,  v5, v6, 1, 28,  4,  8, 24, 20, 12,  0, 32, 0,  1
    /* Epilogue: finish final pair (rows 14 & 15) q3 vrmpy + store + rewind write cursors! */
{
    r6 = memw(r18+#12)
    r7 = memw(r19+#12)
}
{
    v16.w += vrmpy(v27.ub, r4.b)
    v17.w += vrmpy(v27.ub, r5.b)
}
{
    v18.w += vrmpy(v27.ub, r6.b)
    v19.w += vrmpy(v27.ub, r7.b)
    vmem(r20++#1) = v16
}
{
    v20.w += vrmpy(v31.ub, r4.b)
    v21.w += vrmpy(v31.ub, r5.b)
    vmem(r21++#1) = v17
}
{
    v22.w += vrmpy(v31.ub, r6.b)
    v23.w += vrmpy(v31.ub, r7.b)
    vmem(r22++#1) = v18
}
{
    vmem(r23++#1) = v19
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}
{
    vmem(r20+#0) = v20
    r20 = add(r20, #-1920)
    r18 = add(r18, #16)
    r19 = add(r19, #16)
}
{
    vmem(r21+#0) = v21
    r21 = add(r21, #-1920)
}
{
    vmem(r22+#0) = v22
    r22 = add(r22, #-1920)
}
{
    vmem(r23+#0) = v23
    r23 = add(r23, #-1920)
}:endloop0

.Lt3_k4_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    r25:24 = memd(r29+#32)
    r27:26 = memd(r29+#40)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t3_tile32_k4_v81, .-q4_hvx_fitq_t3_tile32_k4_v81

/* =========================================================================
 * Wave-1493: 1x-weight-read Lockstep 6-Token FITQ t4 GEMV (M=5..6 verify!)
 *   void q4_hvx_fitq_t4_tile32_k6_v81(const uint32_t *tiles [r0],
 *                                     const int8_t *a_s8_6 [r1],
 *                                     uint32_t a_stride [r2],
 *                                     int32_t *acc_out_6 [r3],
 *                                     uint32_t n_ktiles [r4]);
 *   - Decodes each 128w block ONCE for 6 tokens (eliminates 25% dead dummy
 *     tokens vs k8 on M=6 speculative verify + overlaps tok3..5 stores with
 *     next row via ping-pong v17..19 <-> v29..31!).
 *   - 48 B frame, 0 inner spills, 0 calls, 0 l2fetch (NG-HW-08), 0-ULP exact!
 * ========================================================================= */
.macro FITQ_T4_K6_ROW wp, wc, a3, a4, a5, p3, p4, p5, has_pst, do_ld
{
    v23.w = vmpyieo(\wc\().h, v8.h)
    v24.w = vmpyieo(\wc\().h, v12.h)
    v20.uw = vlsr(\wc\().uw, r10)
    v4 = vmem(r1++#1)          /* fine[r] */
}
{
    v23.w += vmpyie(\wc\().w, v8.uh)
    v20.w += vasl(\wp\().w, r8)
    v21.uw = vlsr(\wc\().uw, r9)
}
{
    v24.w += vmpyie(\wc\().w, v12.uh)
    v21.w += vasl(\wp\().w, r9)
    v22.uw = vlsr(\wc\().uw, r8)
}
{
    v27.uw = vlsr(v23.uw, r11)
    v23 = vand(v23, v0)
    v13 = vmem(r20+#0)         /* acc tok0 */
.if \has_pst
    vmem(r23++#1) = \p3        /* prev tok3[r-1], advances r23 -> r */
.endif
}
{
    v27 = vand(v27, v0)
    v22.w += vasl(\wp\().w, r10)
    v14 = vmem(r21+#0)         /* acc tok1 */
.if \has_pst
    vmem(r2++#1) = \p4         /* prev tok4[r-1], advances r2 -> r */
.endif
}
{
    v23.w = vadd(v23.w, v27.w)
    v28.uw = vlsr(v4.uw, r11)
    v16 = vmem(r22+#0)         /* acc tok2 */
.if \has_pst
    vmem(r3++#1) = \p5         /* prev tok5[r-1], advances r3 -> r */
.endif
}
{
    v24 = vand(v24, v0)
    v28 = vand(v28, v15)
    \a3 = vmem(r23+#0)         /* acc tok3 */
    r4 = memw(r16+#12)         /* a0[3] */
}
{
    v23.w = vadd(v23.w, v24.w)
    \a4 = vmem(r2+#0)          /* acc tok4 */
    r5 = memw(r17+#12)         /* a1[3] */
}
{
    v23.w = vadd(v23.w, v28.w) /* q3 */
    \a5 = vmem(r3+#0)          /* acc tok5 */
    r6 = memw(r18+#12)         /* a2[3] */
}
{
    v25.w = vmpyieo(v20.h, v5.h)
    v26.w = vmpyieo(v20.h, v9.h)
    r7 = memw(r19+#12)         /* a3[3] */
}
{
    v13.w += vrmpy(v23.ub, r4.b)
    v14.w += vrmpy(v23.ub, r5.b)
    r4 = memw(r24+#12)         /* a4[3] */
    r5 = memw(r25+#12)         /* a5[3] */
}
{
    v16.w += vrmpy(v23.ub, r6.b)
    \a3\().w += vrmpy(v23.ub, r7.b)
    r6 = memw(r16+#0)          /* a0[0] */
    r7 = memw(r17+#0)          /* a1[0] */
}
{
    \a4\().w += vrmpy(v23.ub, r4.b)
    \a5\().w += vrmpy(v23.ub, r5.b)
    r4 = memw(r18+#0)          /* a2[0] */
    r5 = memw(r19+#0)          /* a3[0] */
}
{
    v25.w += vmpyie(v20.w, v5.uh)
    v28 = vand(v4, v1)
}
{
    v26.w += vmpyie(v20.w, v9.uh)
    v27.uw = vlsr(v25.uw, r11)
    v25 = vand(v25, v0)
}
{
    v23.w = vmpyieo(v21.h, v6.h)
    v24.w = vmpyieo(v21.h, v10.h)
    v27 = vand(v27, v0)
    v26 = vand(v26, v0)
}
{
    v25.w = vadd(v25.w, v27.w)
    v23.w += vmpyie(v21.w, v6.uh)
}
{
    v25.w = vadd(v25.w, v26.w)
    v24.w += vmpyie(v21.w, v10.uh)
}
{
    v25.w += vasl(v28.w, r12)  /* q0 */
}
{
    v13.w += vrmpy(v25.ub, r6.b)
    v14.w += vrmpy(v25.ub, r7.b)
    v27.uw = vlsr(v23.uw, r11)
    v23 = vand(v23, v0)
}
{
    v16.w += vrmpy(v25.ub, r4.b)
    \a3\().w += vrmpy(v25.ub, r5.b)
    r4 = memw(r24+#0)          /* a4[0] */
    r5 = memw(r25+#0)          /* a5[0] */
}
{
    \a4\().w += vrmpy(v25.ub, r4.b)
    \a5\().w += vrmpy(v25.ub, r5.b)
    v27 = vand(v27, v0)
    v24 = vand(v24, v0)
}
{
    v23.w = vadd(v23.w, v27.w)
    v28 = vand(v4, v15)
    r4 = memw(r16+#4)          /* a0[1] */
    r5 = memw(r17+#4)          /* a1[1] */
}
{
    v23.w = vadd(v23.w, v24.w)
    r6 = memw(r18+#4)          /* a2[1] */
    r7 = memw(r19+#4)          /* a3[1] */
}
{
    v23.w = vadd(v23.w, v28.w) /* q1 */
    v25.w = vmpyieo(v22.h, v7.h)
    v26.w = vmpyieo(v22.h, v11.h)
}
{
    v13.w += vrmpy(v23.ub, r4.b)
    v14.w += vrmpy(v23.ub, r5.b)
    r4 = memw(r24+#4)          /* a4[1] */
    r5 = memw(r25+#4)          /* a5[1] */
}
{
    v16.w += vrmpy(v23.ub, r6.b)
    \a3\().w += vrmpy(v23.ub, r7.b)
    r6 = memw(r16+#8)          /* a0[2] */
    r7 = memw(r17+#8)          /* a1[2] */
}
{
    \a4\().w += vrmpy(v23.ub, r4.b)
    \a5\().w += vrmpy(v23.ub, r5.b)
    r4 = memw(r18+#8)          /* a2[2] */
    r5 = memw(r19+#8)          /* a3[2] */
}
{
    v25.w += vmpyie(v22.w, v7.uh)
    v28.uw = vlsr(v4.uw, r12)
}
{
    v26.w += vmpyie(v22.w, v11.uh)
    v27.uw = vlsr(v25.uw, r11)
    v25 = vand(v25, v0)
}
{
    v27 = vand(v27, v0)
    v26 = vand(v26, v0)
    v28 = vand(v28, v15)
}
{
    v25.w = vadd(v25.w, v27.w)
}
{
    v25.w = vadd(v25.w, v26.w)
}
{
    v25.w = vadd(v25.w, v28.w) /* q2 */
}
{
    v13.w += vrmpy(v25.ub, r6.b)
    v14.w += vrmpy(v25.ub, r7.b)
    r6 = memw(r24+#8)          /* a4[2] */
    r7 = memw(r25+#8)          /* a5[2] */
}
{
    v16.w += vrmpy(v25.ub, r4.b)
    \a3\().w += vrmpy(v25.ub, r5.b)
    vmem(r20++#1) = v13        /* store acc tok0 */
}
{
    \a4\().w += vrmpy(v25.ub, r6.b)
    \a5\().w += vrmpy(v25.ub, r7.b)
    vmem(r21++#1) = v14        /* store acc tok1 */
}
.if \do_ld
{
    \wp = vmem(r0++#1)         /* next coarse */
    vmem(r22++#1) = v16        /* store acc tok2 */
}
.else
{
    vmem(r22++#1) = v16        /* store acc tok2 */
}
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq_t4_tile32_k6_v81
    .type  q4_hvx_fitq_t4_tile32_k6_v81, @function
q4_hvx_fitq_t4_tile32_k6_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
}
{
    loop0(.Lt4_k6_zero, #96)   /* 6 * 16 = 96 vectors (12,288 B) */
}
    .falign
.Lt4_k6_zero:
{
    vmem(r6++#1) = v0
}:endloop0
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
}
{
    memd(r29+#32) = r25:24
    memd(r29+#40) = r27:26
}
{
    r28 = r3                   /* permanent acc_tok0 base */
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
}
{
    r18 = add(r17, r2)         /* a_tok2 */
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lt4_k6_done
}
{
    r19 = add(r18, r2)         /* a_tok3 */
    r13 = r4                   /* n_ktiles */
}
{
    r24 = add(r19, r2)         /* a_tok4 */
}
{
    r25 = add(r24, r2)         /* a_tok5 */
}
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
{ v11 = vsplat(r5);  r8 = #8; r9 = #16 }
{ v12 = vsplat(r4);  r10 = #24; r11 = #4 }
{
    r12 = #2
    loop0(.Lt4_k6_loop, r13)
}
    .falign
.Lt4_k6_loop:
{
    r13 = add(r0, #1920)       /* &coarse[15] */
    r1  = add(r0, #2048)       /* &fine[0] */
    r20 = r28                  /* acc_tok0 */
    r21 = add(r28, #2048)      /* acc_tok1 */
}
{
    v2 = vmem(r13+#0)          /* w_prev = coarse[15] */
    r22 = add(r21, #2048)      /* acc_tok2 */
    r23 = add(r21, #4096)      /* acc_tok3 */
}
{
    v3 = vmem(r0++#1)          /* w_cur = coarse[0] */
    r2 = add(r23, #2048)       /* acc_tok4 */
    r3 = add(r23, #4096)       /* acc_tok5 */
}
    FITQ_T4_K6_ROW v2, v3, v17, v18, v19, v29, v30, v31, 0, 1
    FITQ_T4_K6_ROW v3, v2, v29, v30, v31, v17, v18, v19, 1, 1
    FITQ_T4_K6_ROW v2, v3, v17, v18, v19, v29, v30, v31, 1, 1
    FITQ_T4_K6_ROW v3, v2, v29, v30, v31, v17, v18, v19, 1, 1
    FITQ_T4_K6_ROW v2, v3, v17, v18, v19, v29, v30, v31, 1, 1
    FITQ_T4_K6_ROW v3, v2, v29, v30, v31, v17, v18, v19, 1, 1
    FITQ_T4_K6_ROW v2, v3, v17, v18, v19, v29, v30, v31, 1, 1
    FITQ_T4_K6_ROW v3, v2, v29, v30, v31, v17, v18, v19, 1, 1
    FITQ_T4_K6_ROW v2, v3, v17, v18, v19, v29, v30, v31, 1, 1
    FITQ_T4_K6_ROW v3, v2, v29, v30, v31, v17, v18, v19, 1, 1
    FITQ_T4_K6_ROW v2, v3, v17, v18, v19, v29, v30, v31, 1, 1
    FITQ_T4_K6_ROW v3, v2, v29, v30, v31, v17, v18, v19, 1, 1
    FITQ_T4_K6_ROW v2, v3, v17, v18, v19, v29, v30, v31, 1, 1
    FITQ_T4_K6_ROW v3, v2, v29, v30, v31, v17, v18, v19, 1, 1
    FITQ_T4_K6_ROW v2, v3, v17, v18, v19, v29, v30, v31, 1, 1
    FITQ_T4_K6_ROW v3, v2, v29, v30, v31, v17, v18, v19, 1, 0
{
    vmem(r23++#1) = v29
    r0  = add(r0, #2048)       /* advance past 16 fine words */
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}
{
    vmem(r2++#1) = v30
    r18 = add(r18, #16)
    r19 = add(r19, #16)
}
{
    vmem(r3++#1) = v31
    r24 = add(r24, #16)
    r25 = add(r25, #16)
}:endloop0

.Lt4_k6_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    r25:24 = memd(r29+#32)
    r27:26 = memd(r29+#40)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t4_tile32_k6_v81, .-q4_hvx_fitq_t4_tile32_k6_v81
