/* SPDX-License-Identifier: Apache-2.0 */
/* v5a_hmx_kernels.S - Zero-spill Hexagon v81/v79 HVX + HMX kernels for
 * Harmony V5-A Rule #1 Pre-Gate: Native FITQ-t4 (Q3, 4.0 bpw) Dense +
 * Full-K Chained U8xS8 & W8A16 Deep-HMX.
 *
 * Strictly complies with all Harmony Hexagon v81/v79 rules:
 *   - 0 stack spills inside hardware loops
 *   - 0 function calls inside hardware loops
 *   - 0 banned experimental -mhvx-ieee-fp opcodes (NG-ISA-01)
 *   - All qf32 normalized to .sf before every conditional branch (--strict-qf32-phi)
 *   - u8 >= 1 activation clamp (NG-ISA-12)
 */

    .text

/* ============================================================================
 * Zero-Transpose FITQ-t4 (Q3, 4.0 bpw) -> Direct HMX weight.b Crotons
 *   + Fused swizzled sum_w[16][32] & l2_w[16][32] = sum(w^2)
 *
 * Emits all 16 32-col HMX tiles T_0..T_15 (512 output rows) directly in HMX
 * weight.b croton format (tile_stride = n_kt * 512 B = K * 32 B) in a single
 * DDR pass with ZERO transpose, ZERO vdeal/vshuff, ZERO intermediate staging!
 *
 * HVX resource budget:
 *   v0  = 0x0F0F0F0F,  v1  = fine mask,  v16 = 0x1D1D1D1D (29), v17 = 0x01010101
 *   v2,v3 = coarse ping-pong,  v4 = fine prefetch,  v5,v6 = K0,K1,  v7 = win32
 *   v8..v11 = t0A,t1A,t0B,t1B, v12 = fine_cur, v13,v14 = temps, v15 = decoded q
 *   v18 = sum_w[r-2], v19 = l2_w[r-2], v20 = q_fin[r-2]
 * ============================================================================ */

.macro V5A_T4_EMIT_ROW is_sym
{
.if \is_sym
    v20.b = vsub(v15.b, v16.b)
.else
    v20 = v15
.endif
    v18 = vmem(r2+#0)
}
{
    v19 = vmem(r3+#0)
    v18.w += vrmpy(v20.b, v17.b)
}
{
    v19.w += vrmpy(v20.b, v20.b)
    vmem(r1+#0) = v20
}
{
    r1 = add(r1, r21)
    vmem(r2++#1) = v18
}
{
    vmem(r3++#1) = v19
}
.endm

.macro V5A_T4_UNPACK_STEP is_sym, ph, t0A, t1A, t0B, t1B, wp, wc, has_prev, do_ld_c, do_ld_f
    /* P0: Dual vmpyieo (mpy0+mpy1) + vlsr (shift) + vand (xlane) */
{
.if \ph == 3
    \t0A\().w = vmpyieo(\wc\().h, v5.h)
    \t1A\().w = vmpyieo(\wc\().h, v6.h)
.else
    \t0A\().w = vmpyieo(v7.h, v5.h)
    \t1A\().w = vmpyieo(v7.h, v6.h)
.endif
    v13.uw = vlsr(\t0B\().uw, r11)
    \t0B = vand(\t0B, v0)
}
    /* P1: vmpyie K0 (mpy0+mpy1) + vand (shift/xlane) + load coarse (xlane/ld) */
{
.if \ph == 3
    \t0A\().w += vmpyie(\wc\().w, v5.uh)
.else
    \t0A\().w += vmpyie(v7.w, v5.uh)
.endif
    v13 = vand(v13, v0)
.if \do_ld_c
    \wp = vmem(r0++#1)
.endif
}
    /* P2: vmpyie K1 (mpy0+mpy1) + vand + vadd (shift+xlane) */
{
.if \ph == 3
    \t1A\().w += vmpyie(\wc\().w, v6.uh)
.else
    \t1A\().w += vmpyie(v7.w, v6.uh)
.endif
    \t1B = vand(\t1B, v0)
    \t0B\().w = vadd(\t0B\().w, v13.w)
}
    /* P3: capture prev row (optional -29) + v15=t0B+t1B + fine mask + load sum_w */
{
.if \has_prev
.if \is_sym
    v20.b = vsub(v15.b, v16.b)
.else
    v20 = v15
.endif
.endif
    v15.w = vadd(\t0B\().w, \t1B\().w)
    v14 = vand(v12, v1)
.if \has_prev
    v18 = vmem(r2+#0)
.endif
}
    /* P4: sum_w vrmpy + fine inject into v15 + load l2_w + store wgt_crot */
{
.if \has_prev
    v18.w += vrmpy(v20.b, v17.b)
.endif
.if \ph == 0
    v15.w += vasl(v14.w, r12)
.else
    v15.w = vadd(v15.w, v14.w)
.endif
.if \has_prev
    v19 = vmem(r3+#0)
    vmem(r1+#0) = v20
.endif
}
    /* P5: l2_w vrmpy + store sum_w + advance crot ptr + optional load fine (ph<2) / v7 vlsr */
{
.if \has_prev
    v19.w += vrmpy(v20.b, v20.b)
    vmem(r2++#1) = v18
    r1 = add(r1, r21)
.endif
.if \do_ld_f
.if \ph < 2
    v12 = vmem(r14++#1)
.endif
.endif
}
    /* P6: store l2_w + v7 vlsr (ph<3) + v12 shift (ph>=2) */
{
.if \has_prev
    vmem(r3++#1) = v19
.endif
.if \do_ld_c
.if \ph == 0
    v7.uw = vlsr(\wp\().uw, r10)
.elseif \ph == 1
    v7.uw = vlsr(\wp\().uw, r9)
.elseif \ph == 2
    v7.uw = vlsr(\wp\().uw, r8)
.endif
.endif
.if \ph == 2
    v12.uw = vlsr(v4.uw, r12)
.elseif \ph == 3
    v12.uw = vlsr(v4.uw, r11)
.endif
}
    /* P7 (only when ph<3 and do_ld_c, or ph>=2 and do_ld_f): finish v7 vasl + load fine (ph>=2) */
.if \do_ld_c
.if \ph < 3
{
.if \ph == 0
    v7.w += vasl(\wc\().w, r8)
.elseif \ph == 1
    v7.w += vasl(\wc\().w, r9)
.else
    v7.w += vasl(\wc\().w, r10)
.endif
.if \do_ld_f
.if \ph == 2
    v4 = vmem(r14++#1)
.endif
.endif
}
.else
.if \do_ld_f
{
    v4 = vmem(r14++#1)
}
.endif
.endif
.else
.if \do_ld_f
.if \ph >= 2
{
    v4 = vmem(r14++#1)
}
.endif
.endif
.endif
.endm

.macro V5A_T4_UNPACK_PHASE is_sym, ph, k0_imm, k1_imm, crot_off
{
    r0  = r18                   /* &coarse[0] */
    r14 = r19                   /* &fine[0] */
    r1  = add(r20, #\crot_off)  /* &wgt_crot[T_0][4*kt + ph] */
    r5  = ##\k0_imm
}
{
    v5 = vsplat(r5)
    r6 = ##\k1_imm
    r2 = r22                    /* &sum_w_512[0] */
    r3 = r23                    /* &l2_w_512[0] */
}
{
    v6 = vsplat(r6)
.if \ph < 3
    v2 = vmem(r13+#0)           /* coarse[15] tail-bite wrap */
.else
    v4 = vmem(r14++#1)          /* fine[0] */
.endif
.if \ph == 0
    r7 = ##0x03030303
.elseif \ph == 1
    r7 = ##0x0C0C0C0C
.endif
}
{
    v3 = vmem(r0++#1)           /* coarse[0] */
.if \ph == 0
    v1 = vsplat(r7)
.elseif \ph == 1
    v1 = vsplat(r7)
.endif
}
.if \ph == 3
{
    v10.w = vmpyieo(v3.h, v5.h)
    v11.w = vmpyieo(v3.h, v6.h)
    v12.uw = vlsr(v4.uw, r11)
    v4 = vmem(r14++#1)          /* fine[1] */
}
{
    v10.w += vmpyie(v3.w, v5.uh)
    v2 = vmem(r0++#1)           /* coarse[1] */
}
{
    v11.w += vmpyie(v3.w, v6.uh)
}
.else
{
.if \ph == 0
    v7.uw = vlsr(v3.uw, r10)
    v12 = vmem(r14++#1)         /* fine[0] */
.elseif \ph == 1
    v7.uw = vlsr(v3.uw, r9)
    v12 = vmem(r14++#1)         /* fine[0] */
.else
    v7.uw = vlsr(v3.uw, r8)
    v4 = vmem(r14++#1)          /* fine[0] */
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
    v4 = vmem(r14++#1)          /* fine[1] */
.endif
}
{
    v10.w += vmpyie(v7.w, v5.uh)
    v2 = vmem(r0++#1)           /* coarse[1] */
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
    V5A_T4_UNPACK_STEP \is_sym, \ph, v8,  v9,  v10, v11, v3, v2, 0, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v8,  v9,  v10, v11, v3, v2, 1, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v8,  v9,  v10, v11, v3, v2, 1, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v8,  v9,  v10, v11, v3, v2, 1, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v8,  v9,  v10, v11, v3, v2, 1, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v8,  v9,  v10, v11, v3, v2, 1, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v8,  v9,  v10, v11, v3, v2, 1, 1, 1
    V5A_T4_UNPACK_STEP \is_sym, \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
.if \ph < 2
    V5A_T4_UNPACK_STEP \is_sym, \ph, v8,  v9,  v10, v11, v3, v2, 1, 0, 1
.else
    V5A_T4_UNPACK_STEP \is_sym, \ph, v8,  v9,  v10, v11, v3, v2, 1, 0, 0
.endif
    /* Epilogue: emit row 14 + finish & emit row 15 */
    V5A_T4_EMIT_ROW \is_sym
{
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
    V5A_T4_EMIT_ROW \is_sym
.endm

.macro V5A_DEFINE_T4_UNPACK_FN fname, is_sym
    .p2align 5
    .globl \fname
    .type  \fname, @function
\fname:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#40)
    r6 = #16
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
    r18 = r0                    /* tiles base */
    r20 = r1                    /* wgt_crot base */
}
{
    r21 = asl(r2, #9)           /* tile_stride = n_kt * 512 B = K * 32 B */
    r22 = r3                    /* sum_w_512 */
    r23 = r4                    /* l2_w_512 */
    r24 = r2                    /* n_kt loop counter */
}
    /* Zero sum_w_512 and l2_w_512 (16 vectors each = 2 KiB each) */
{
    v0 = vxor(v0, v0)
    r0 = r22
    r1 = r23
    loop0(.Lzero_\fname, r6)
}
    .falign
.Lzero_\fname:
{
    vmem(r0++#1) = v0
}
{
    vmem(r1++#1) = v0
}:endloop0
{
    r4  = ##0x01010101          /* ones for signed byte sum vrmpy */
    r5  = ##0x0F0F0F0F
}
{
    r6  = ##0x1D1D1D1D          /* 29 splat for centered q_sym = q - 29 */
    v0  = vsplat(r5)
    v17 = vsplat(r4)
}
{
    v16 = vsplat(r6)
    r8  = #8
    r9  = #16
    r10 = #24
}
{
    r11 = #4
    r12 = #2
    r17 = #4096
}
{
    r16 = ##0x10000001          /* l2fetch 1 x 4096 B */
    loop0(.Lkt_\fname, r24)
}
    .falign
.Lkt_\fname:
{
    r13 = add(r18, #1920)       /* &coarse[15] */
    r19 = add(r18, #2048)       /* &fine[0] */
    r24 = add(r24, #-1)
    p1  = cmp.gtu(r24, #1)
}
{
    if (p1) r15 = add(r18, #4096)
    if (!p1) r15 = r18
}
{
    l2fetch(r15, r17:16)
}
    V5A_T4_UNPACK_PHASE \is_sym, 0, 0xA4B0A0D3, 0xCA260199, 0
    V5A_T4_UNPACK_PHASE \is_sym, 1, 0x56A38BFB, 0xE0A3BAE7, 128
    V5A_T4_UNPACK_PHASE \is_sym, 2, 0x67BC822D, 0x30541CA5, 256
    V5A_T4_UNPACK_PHASE \is_sym, 3, 0xED744423, 0x6764AA37, 384
{
    r18 = add(r18, #4096)
    r20 = add(r20, #512)
}:endloop0
{
    r25:24 = memd(r29+#32)
    r23:22 = memd(r29+#24)
}
{
    r21:20 = memd(r29+#16)
    r19:18 = memd(r29+#8)
}
{
    r17:16 = memd(r29+#0)
}
{
    dealloc_return
}
    .size \fname, .-\fname
.endm

    V5A_DEFINE_T4_UNPACK_FN v5a_hvx_fitq_t4_unpack_crot_raw_v81, 0
    V5A_DEFINE_T4_UNPACK_FN v5a_hvx_fitq_t4_unpack_crot_sym_v81, 1


/* ============================================================================
 * void v5a_hmx_gemm_64xK_u8s8_full_v81(const void *act_crot [r0],
 *                                      const void *wgt_crot [r1],
 *                                      void *out_hi_2k [r2],
 *                                      void *out_lo_2k [r3],
 *                                      const void *bias_512b [r4],
 *                                      uint32_t k_dim [r5]);
 *   Chains K/1024 consecutive [64 x 1024] U8 * [1024 x 32] S8 :deep MACs
 *   with ZERO intermediate accumulator resets, then executes a SINGLE exact
 *   16-bit hi+lo drain (2x cvt.ub) across all K=2048 or K=4096!
 *   0 B stack frame, 0 spills, pure HMX (ZERO HVX instructions!).
 * ============================================================================ */
    .p2align 5
    .globl v5a_hmx_gemm_64xK_u8s8_full_v81
    .type  v5a_hmx_gemm_64xK_u8s8_full_v81, @function
v5a_hmx_gemm_64xK_u8s8_full_v81:
{
    r6 = lsr(r5, #10)           /* n_chunks = K / 1024 (2 for 2048, 4 for 4096) */
    p0 = cmp.gtu(r5, #1023)
    if (!p0.new) jumpr:nt r31
}
{
    r7  = ##0x0001007C          /* act_ctrl: 64 KiB (64 rows x 1024 K u8) | 0x7C */
    mxclracc
}
{
    r8  = ##0x00007FFF          /* wgt_ctrl: 32 KiB - 1 (1024 K x 32 cols s8) */
    r9  = ##0x00010000          /* act stride = 64 KiB */
}
{
    r10 = ##0x00008000          /* wgt stride = 32 KiB */
    loop0(.Lv5a_u8s8_chain, r6)
}
    .falign
.Lv5a_u8s8_chain:
{
    activation.ub = mxmem(r0, r7):deep
    weight.b = mxmem(r1, r8)
    r0 = add(r0, r9)
    r1 = add(r1, r10)
}:endloop0
{
    r11 = #1                    /* cvt.ub RETAIN_ACC */
    r12 = #2                    /* cvt.ub MOD256 + CLEAR_ACC */
    r13 = #0                    /* out_ctrl */
    r14 = add(r4, #256)         /* bias_lo */
}
{
    bias = mxmem2(r4)           /* bias_hi */
}
{
    cvt.ub = acc(r11)           /* hi byte, retain acc */
}
{
    mxmem(r2, r13) = cvt        /* store out_hi_2k */
}
{
    bias = mxmem2(r14)          /* bias_lo */
}
{
    cvt.ub = acc(r12)           /* lo byte (mod 256), clear acc */
}
{
    mxmem(r3, r13) = cvt        /* store out_lo_2k */
}
{
    jumpr r31
}
    .size v5a_hmx_gemm_64xK_u8s8_full_v81, .-v5a_hmx_gemm_64xK_u8s8_full_v81


/* ============================================================================
 * void v5a_hmx_quant_act_u8_full_v81(const float *src_f32 [r0],
 *                                    uint32_t k_mult128 [r1],
 *                                    uint8_t *dst_u8 [r2],
 *                                    float *sx_out [r3],
 *                                    int32_t *sum_a_out [r4],
 *                                    uint32_t *l2_a_out [r5]);
 *   Global per-row U8 [1..255] quantizer over full K (mult 128) + exact
 *   int32 sum_a and uint32 l2_a = sum(a_q^2) for Cauchy-Schwarz shift sizing.
 *   24 B frame, 0 inner spills, 0 calls, 0 banned IEEE ops.
 * ============================================================================ */
    .p2align 5
    .globl v5a_hmx_quant_act_u8_full_v81
    .type  v5a_hmx_quant_act_u8_full_v81, @function
v5a_hmx_quant_act_u8_full_v81:
{
    p0 = cmp.gtu(r1, #127)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#24)
    r6 = lsr(r1, #7)            /* n128 = K / 128 */
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
}
{
    memd(r29+#16) = r21:20
    r16 = r0                    /* src_f32 */
    r17 = r6                    /* n128 */
    r18 = r2                    /* dst_u8 */
}
{
    r19 = r3                    /* sx_out */
    r20 = r4                    /* sum_a_out */
    r21 = r5                    /* l2_a_out */
    r7  = ##0x7FFFFFFF
}
    /* Pass 1: global amax over all K floats (4 vectors = 128 floats/iter) */
{
    v24 = vsplat(r7)
    v2  = vxor(v2, v2)
    r0  = r16
    loop0(.Lqu8_amax_loop, r17)
}
    .falign
.Lqu8_amax_loop:
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1); v3 = vand(v0, v24) }
{ v4 = vand(v1, v24); v2.w = vmax(v2.w, v3.w) }
{ v0 = vmemu(r0++#1); v2.w = vmax(v2.w, v4.w) }
{ v1 = vmemu(r0++#1); v3 = vand(v0, v24) }
{ v4 = vand(v1, v24); v2.w = vmax(v2.w, v3.w) }
{ v2.w = vmax(v2.w, v4.w) }:endloop0
{ r4 = #64; r5 = #32; r6 = #16; r7 = #8 }
{ v3 = vror(v2, r4); r8 = #4; r13 = #0 }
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
    r4  = vextract(v2, r13)     /* amax */
}
{
    r14 = ##0x42FE0000          /* 127.0f */
    r15 = ##0x3C010204          /* 1.0f / 127.0f */
}
{
    p1  = cmp.eq(r4, #0)
    r5  = ##0x3F800000          /* 1.0f */
    r12 = sfmpy(r4, r15)        /* sx = amax / 127.0f */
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
    r6  = and(r9, ##0x80000000)
    r4  = r9
}
{ r7  -= sfmpy(r11, r10):lib }
{ r10 += sfmpy(r7,  r10):lib }
{ r6  += sfmpy(r9,  r10):lib; r8  -= sfmpy(r11, r10):lib }
{ r4  -= sfmpy(r11, r6):lib;  r10 += sfmpy(r8,  r10):lib }
{ r6  += sfmpy(r4,  r10):lib }
{ r9  -= sfmpy(r6,  r11):lib }
{ r6  += sfmpy(r9,  r10, p0):scale }
{
    r6 = mux(p1, r13, r6)       /* inv = (amax == 0) ? 0.0f : (127.0f / amax) */
    memw(r19+#0) = r12          /* *sx_out = sx */
}
    /* Pass 2: quantize 128 floats -> 128 u8 [1..255] + accumulate sum_a & l2_a */
{
    v4  = vsplat(r6)            /* inv */
    r5  = #127
    r6  = #-127
}
{
    r7  = ##0x4B400000          /* 1.5 * 2^23 (RNE magic) */
    r8  = ##0x80808080
}
{
    v25 = vsplat(r5)            /* +127 */
    v26 = vsplat(r6)            /* -127 (u8 >= 1 clamp!) */
    r9  = ##0x01010101          /* ones */
}
{
    v27 = vsplat(r7)
    v28 = vsplat(r8)            /* zero-point 128 */
    v22 = vxor(v22, v22)        /* sum_a acc (32 x i32) */
    v23 = vxor(v23, v23)        /* l2_a  acc (32 x i32) */
}
{
    v29 = vsplat(r9)            /* ones vector for vrmpy(v7.b, v29.b) */
    r0  = r16
    loop0(.Lqu8_pass2_loop, r17)
}
    .falign
.Lqu8_pass2_loop:
    /* First 64 floats -> v16.h */
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1); v5.qf32 = vmpy(v0.sf, v4.sf) }
{ v6.qf32 = vmpy(v1.sf, v4.sf) }
{ v5.qf32 = vadd(v5.qf32, v27.sf); v6.qf32 = vadd(v6.qf32, v27.sf) }
{ v5.sf = v5.qf32; v6.sf = v6.qf32 }
{ v5.w = vsub(v5.w, v27.w); v6.w = vsub(v6.w, v27.w) }
{ v5.w = vmax(v5.w, v26.w); v6.w = vmax(v6.w, v26.w) }
{ v5.w = vmin(v5.w, v25.w); v6.w = vmin(v6.w, v25.w) }
{ v16.h = vpack(v6.w, v5.w):sat }
    /* Next 64 floats -> v17.h */
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1); v5.qf32 = vmpy(v0.sf, v4.sf) }
{ v6.qf32 = vmpy(v1.sf, v4.sf) }
{ v5.qf32 = vadd(v5.qf32, v27.sf); v6.qf32 = vadd(v6.qf32, v27.sf) }
{ v5.sf = v5.qf32; v6.sf = v6.qf32 }
{ v5.w = vsub(v5.w, v27.w); v6.w = vsub(v6.w, v27.w) }
{ v5.w = vmax(v5.w, v26.w); v6.w = vmax(v6.w, v26.w) }
{ v5.w = vmin(v5.w, v25.w); v6.w = vmin(v6.w, v25.w) }
{ v17.h = vpack(v6.w, v5.w):sat }
    /* Pack 128 x s8, accumulate sum_a & l2_a, XOR 0x80 -> u8 [1..255], store */
{ v7.b = vpack(v17.h, v16.h):sat }
{
    v22.w += vrmpy(v7.b, v29.b)
    v8 = vxor(v7, v28)
}
{
    v23.w += vrmpy(v7.b, v7.b)
    vmemu(r18++#1) = v8
}:endloop0
    /* Horizontal tree sum of v22 (sum_a) & v23 (l2_a) across 32 lanes (1 vror/pkt) */
{ r4 = #64; r5 = #32; r6 = #16; r7 = #8 }
{ r8 = #4; r13 = #0; v0 = vror(v22, r4) }
{ v22.w = vadd(v22.w, v0.w); v1 = vror(v23, r4) }
{ v23.w = vadd(v23.w, v1.w); v0 = vror(v22, r5) }
{ v22.w = vadd(v22.w, v0.w); v1 = vror(v23, r5) }
{ v23.w = vadd(v23.w, v1.w); v0 = vror(v22, r6) }
{ v22.w = vadd(v22.w, v0.w); v1 = vror(v23, r6) }
{ v23.w = vadd(v23.w, v1.w); v0 = vror(v22, r7) }
{ v22.w = vadd(v22.w, v0.w); v1 = vror(v23, r7) }
{ v23.w = vadd(v23.w, v1.w); v0 = vror(v22, r8) }
{ v22.w = vadd(v22.w, v0.w); v1 = vror(v23, r8) }
{ v23.w = vadd(v23.w, v1.w) }
{ r4 = vextract(v22, r13) }
{ r5 = vextract(v23, r13) }
{ memw(r20+#0) = r4; memw(r21+#0) = r5 }
{ r21:20 = memd(r29+#16); r19:18 = memd(r29+#8) }
{ r17:16 = memd(r29+#0) }
{ dealloc_return }
    .size v5a_hmx_quant_act_u8_full_v81, .-v5a_hmx_quant_act_u8_full_v81


/* ============================================================================
 * void v5a_hmx_quant_act_u16_full_v81(const float *src_f32 [r0],
 *                                     uint32_t k_mult128 [r1],
 *                                     uint16_t *dst_u16 [r2],
 *                                     float *sx_out [r3],
 *                                     int32_t *sum_a16_out [r4],
 *                                     float *l2_a_f32_out [r5]);
 *   Global per-row U16 [1..65535] quantizer for W8A16 (:2x1) over full K +
 *   exact int32 sum_a16 and float l2_a = sum((a16/256)^2).
 *   24 B frame, 0 inner spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * ============================================================================ */
    .p2align 5
    .globl v5a_hmx_quant_act_u16_full_v81
    .type  v5a_hmx_quant_act_u16_full_v81, @function
v5a_hmx_quant_act_u16_full_v81:
{
    p0 = cmp.gtu(r1, #127)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#24)
    r6 = lsr(r1, #6)            /* n64 = K / 64 */
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
}
{
    memd(r29+#16) = r21:20
    r16 = r0                    /* src_f32 */
    r17 = r6                    /* n64 */
    r18 = r2                    /* dst_u16 */
}
{
    r19 = r3                    /* sx_out */
    r20 = r4                    /* sum_a16_out */
    r21 = r5                    /* l2_a_f32_out */
    r7  = ##0x7FFFFFFF
}
{
    v24 = vsplat(r7)
    v2  = vxor(v2, v2)
    r0  = r16
    loop0(.Lqu16_amax_loop, r17)
}
    .falign
.Lqu16_amax_loop:
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1); v3 = vand(v0, v24) }
{ v4 = vand(v1, v24); v2.w = vmax(v2.w, v3.w) }
{ v2.w = vmax(v2.w, v4.w) }:endloop0
{ r4 = #64; r5 = #32; r6 = #16; r7 = #8 }
{ v3 = vror(v2, r4); r8 = #4; r13 = #0 }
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
    r4  = vextract(v2, r13)     /* amax */
}
{
    r14 = ##0x46FFFE00          /* 32767.0f */
    r15 = ##0x3C000100          /* 256.0f / 32767.0f */
}
{
    p1  = cmp.eq(r4, #0)
    r5  = ##0x3F800000
    r12 = sfmpy(r4, r15)        /* sx = amax * (256.0f / 32767.0f) */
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
    r6  = and(r9, ##0x80000000)
    r4  = r9
}
{ r7  -= sfmpy(r11, r10):lib }
{ r10 += sfmpy(r7,  r10):lib }
{ r6  += sfmpy(r9,  r10):lib; r8  -= sfmpy(r11, r10):lib }
{ r4  -= sfmpy(r11, r6):lib;  r10 += sfmpy(r8,  r10):lib }
{ r6  += sfmpy(r4,  r10):lib }
{ r9  -= sfmpy(r6,  r11):lib }
{ r6  += sfmpy(r9,  r10, p0):scale }
{
    r6 = mux(p1, r13, r6)
    memw(r19+#0) = r12          /* *sx_out */
}
{
    v4  = vsplat(r6)            /* inv = 32767 / amax */
    r5  = ##32767
}
{
    r6  = ##-32767
    r7  = ##0x4B400000          /* 1.5 * 2^23 */
}
{
    v25 = vsplat(r5)
    r8  = ##0x80008000
}
{
    v26 = vsplat(r6)
    r9  = ##0x3B800000          /* 1.0f / 256.0f */
}
{
    v27 = vsplat(r7)
    v28 = vsplat(r8)            /* u16 zero-point 32768 */
    v22 = vxor(v22, v22)        /* sum_a16 (32 x i32) */
    v23 = vxor(v23, v23)        /* l2_a_f32 (32 x sf) */
}
{
    v29 = vsplat(r9)            /* 1/256 */
    r0  = r16
    loop0(.Lqu16_pass2_loop, r17)
}
    .falign
.Lqu16_pass2_loop:
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1); v5.qf32 = vmpy(v0.sf, v4.sf) }
{ v6.qf32 = vmpy(v1.sf, v4.sf) }
{ v5.qf32 = vadd(v5.qf32, v27.sf); v6.qf32 = vadd(v6.qf32, v27.sf) }
{ v5.sf = v5.qf32; v6.sf = v6.qf32 }
{ v5.w = vsub(v5.w, v27.w); v6.w = vsub(v6.w, v27.w) }
{ v5.w = vmax(v5.w, v26.w); v6.w = vmax(v6.w, v26.w) }
{ v5.w = vmin(v5.w, v25.w); v6.w = vmin(v6.w, v25.w) }
{
    v22.w = vadd(v22.w, v5.w)
    v16.h = vpack(v6.w, v5.w):sat
}
{
    v22.w = vadd(v22.w, v6.w)
    v16 = vxor(v16, v28)        /* +32768 -> u16 [1..65535] */
    v5.sf = v5.w
    v6.sf = v6.w
}
{
    vmemu(r18++#1) = v16
    v5.qf32 = vmpy(v5.sf, v29.sf)
}
{
    v6.qf32 = vmpy(v6.sf, v29.sf)
    v5.sf = v5.qf32
}
{
    v5.qf32 = vmpy(v5.sf, v5.sf)
    v6.sf = v6.qf32
}
{
    v6.qf32 = vmpy(v6.sf, v6.sf)
    v5.sf = v5.qf32
}
{
    v23.qf32 = vadd(v23.sf, v5.sf)
    v6.sf = v6.qf32
}
{
    v23.qf32 = vadd(v23.qf32, v6.sf)
}
{
    v23.sf = v23.qf32
}:endloop0
    /* Horizontal tree sum of v22 (i32) & v23 (sf) (1 vror/pkt) */
{ r4 = #64; r5 = #32; r6 = #16; r7 = #8 }
{ r8 = #4; r13 = #0; v0 = vror(v22, r4) }
{ v22.w = vadd(v22.w, v0.w); v1 = vror(v23, r4) }
{ v23.qf32 = vadd(v23.sf, v1.sf); v0 = vror(v22, r5) }
{ v23.sf = v23.qf32; v22.w = vadd(v22.w, v0.w) }
{ v1 = vror(v23, r5) }
{ v23.qf32 = vadd(v23.sf, v1.sf); v0 = vror(v22, r6) }
{ v23.sf = v23.qf32; v22.w = vadd(v22.w, v0.w) }
{ v1 = vror(v23, r6) }
{ v23.qf32 = vadd(v23.sf, v1.sf); v0 = vror(v22, r7) }
{ v23.sf = v23.qf32; v22.w = vadd(v22.w, v0.w) }
{ v1 = vror(v23, r7) }
{ v23.qf32 = vadd(v23.sf, v1.sf); v0 = vror(v22, r8) }
{ v23.sf = v23.qf32; v22.w = vadd(v22.w, v0.w) }
{ v1 = vror(v23, r8) }
{ v23.qf32 = vadd(v23.sf, v1.sf) }
{ v23.sf = v23.qf32 }
{ r4 = vextract(v22, r13) }
{ r5 = vextract(v23, r13) }
{ memw(r20+#0) = r4; memw(r21+#0) = r5 }
{ r21:20 = memd(r29+#16); r19:18 = memd(r29+#8) }
{ r17:16 = memd(r29+#0) }
{ dealloc_return }
    .size v5a_hmx_quant_act_u16_full_v81, .-v5a_hmx_quant_act_u16_full_v81


/* ============================================================================
 * void v5a_hmx_epi_fitq_u8s8_tile_v81(const uint8_t *out_hi_2k [r0],
 *                                     const uint8_t *out_lo_2k [r1],
 *                                     const float *sc_eff_32 [r2],
 *                                     const float *dc_eff_32 [r3],
 *                                     const v5a_epi_args_t *args [r4]);
 *   Single-drain 64-row x 32-col U8xS8 FITQ-t4 epilogue for tile T_r:
 *     y[t, r, lane] = (float((hi<<8|lo)-32768) * sc_eff + dc[t] * dc_eff) * sx[t]
 *   16 quads x 4 tokens = 64 tokens. 16 B frame, 0 inner spills, 0 calls.
 * ============================================================================ */
    .p2align 5
    .globl v5a_hmx_epi_fitq_u8s8_tile_v81
    .type  v5a_hmx_epi_fitq_u8s8_tile_v81, @function
v5a_hmx_epi_fitq_u8s8_tile_v81:
{
    allocframe(#16)
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
}
{
    r8  = memw(r4+#0)           /* sx[64] */
    r9  = memw(r4+#4)           /* dc[64] */
}
{
    r10 = memw(r4+#8)           /* dst_swz */
    r11 = memw(r4+#12)          /* tile_r (0..15) */
}
{
    r11 = asl(r11, #7)          /* tile_r * 128 B */
    r5  = ##32768
    r6  = #-1                   /* vshuff ctrl (must be r0..r7!) */
}
{
    r7  = #-2                   /* vdeal ctrl (must be r0..r7!) */
    r16 = add(r10, r11)         /* dst cursor for tok 0, tile_r */
    r17 = #2048                 /* token stride (512 floats) */
    r18 = #16                   /* 16 quads = 64 tokens */
}
{
    v28 = vsplat(r5)            /* int32(32768) */
    v30 = vmemu(r2+#0)          /* sc_eff[0..31] */
}
{
    v31 = vmemu(r3+#0)          /* dc_eff[0..31] */
    loop0(.Lv5a_eu8_loop, r18)
}
    .falign
.Lv5a_eu8_loop:
{ v0 = vmem(r1++#1); r12 = memw(r8+#0) }
{ v1 = vmem(r0++#1); r13 = memw(r8+#4) }
{ r14 = memw(r8+#8); r15 = memw(r8+#12); v3:2 = vshuff(v1, v0, r6) }
{ r8 = add(r8, #16); v5:4 = vdeal(v3, v2, r7); v20 = vsplat(r12); v21 = vsplat(r13) }
{ v7:6.uw = vzxt(v4.uh); r12 = memw(r9+#0); r13 = memw(r9+#4); v22 = vsplat(r14) }
{ v9:8.uw = vzxt(v5.uh); r14 = memw(r9+#8); r15 = memw(r9+#12); v23 = vsplat(r15) }
{
    v6.w = vsub(v6.w, v28.w)
    v7.w = vsub(v7.w, v28.w)
    r9 = add(r9, #16)
    v24 = vsplat(r12)
}
{
    v8.w = vsub(v8.w, v28.w)
    v9.w = vsub(v9.w, v28.w)
    v25 = vsplat(r13)
    v26 = vsplat(r14)
}
{ v6.sf = v6.w; v7.sf = v7.w; v27 = vsplat(r15) }
{ v8.sf = v8.w; v9.sf = v9.w }
    /* tok 0..3 interleaved (1 qf32 vmpy per packet, clean slots) */
{ v6.qf32  = vmpy(v6.sf,  v30.sf) }
{ v10.qf32 = vmpy(v24.sf, v31.sf) }
{ v8.qf32  = vmpy(v8.sf,  v30.sf); v6.qf32 = vadd(v6.qf32, v10.qf32) }
{ v11.qf32 = vmpy(v25.sf, v31.sf); v6.sf = v6.qf32 }
{ v6.qf32  = vmpy(v6.sf,  v20.sf); v8.qf32 = vadd(v8.qf32, v11.qf32) }
{ v7.qf32  = vmpy(v7.sf,  v30.sf); v8.sf = v8.qf32; v6.sf = v6.qf32 }
{ v8.qf32  = vmpy(v8.sf,  v21.sf); vmemu(r16+#0) = v6; r16 = add(r16, r17) }
{ v12.qf32 = vmpy(v26.sf, v31.sf); v8.sf = v8.qf32 }
{ v7.qf32  = vadd(v7.qf32, v12.qf32); vmemu(r16+#0) = v8; r16 = add(r16, r17) }
{ v9.qf32  = vmpy(v9.sf,  v30.sf); v7.sf = v7.qf32 }
{ v13.qf32 = vmpy(v27.sf, v31.sf) }
{ v7.qf32  = vmpy(v7.sf,  v22.sf); v9.qf32 = vadd(v9.qf32, v13.qf32) }
{ v9.sf = v9.qf32; v7.sf = v7.qf32 }
{ v9.qf32  = vmpy(v9.sf,  v23.sf); vmemu(r16+#0) = v7; r16 = add(r16, r17) }
{ v9.sf = v9.qf32 }
{ vmemu(r16+#0) = v9; r16 = add(r16, r17) }:endloop0
{
    r19:18 = memd(r29+#8)
    r17:16 = memd(r29+#0)
}
{
    dealloc_return
}
    .size v5a_hmx_epi_fitq_u8s8_tile_v81, .-v5a_hmx_epi_fitq_u8s8_tile_v81


/* ============================================================================
 * void v5a_hmx_epi_fitq_w8a16_tile_v81(const uint16_t *out_u16_2k [r0],
 *                                      const float *sc_eff_32 [r1],
 *                                      const float *dc_eff_32 [r2],
 *                                      const v5a_epi_args_t *args [r3]);
 *   Single-drain 32-row x 32-col W8A16 (:2x1) FITQ-t4 epilogue for tile T_r.
 *   16 row-pairs x 2 tokens = 32 tokens. 16 B frame, 0 inner spills, 0 calls.
 * ============================================================================ */
    .p2align 5
    .globl v5a_hmx_epi_fitq_w8a16_tile_v81
    .type  v5a_hmx_epi_fitq_w8a16_tile_v81, @function
v5a_hmx_epi_fitq_w8a16_tile_v81:
{
    allocframe(#16)
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
}
{
    r4 = memw(r3+#0)            /* sx[32] */
    r5 = memw(r3+#4)            /* dc[32] */
}
{
    r6 = memw(r3+#8)            /* dst_swz */
    r7 = memw(r3+#12)           /* tile_r */
}
{
    r7  = asl(r7, #7)
    r8  = ##32768
    r17 = #2048
}
{
    r18 = #16
    r16 = add(r6, r7)
    v28 = vsplat(r8)
}
{
    v30 = vmemu(r1+#0)          /* sc_eff[0..31] */
}
{
    v31 = vmemu(r2+#0)          /* dc_eff[0..31] */
    loop0(.Lv5a_ea16_loop, r18)
}
    .falign
.Lv5a_ea16_loop:
{ v0 = vmem(r0++#1); r10 = memw(r4+#0) }
{ r11 = memw(r4+#4); r12 = memw(r5+#0); v3:2.uw = vzxt(v0.uh) }
{ r13 = memw(r5+#4); r4 = add(r4, #8); r5 = add(r5, #8) }
{
    v2.w = vsub(v2.w, v28.w)
    v3.w = vsub(v3.w, v28.w)
    v20 = vsplat(r10)
    v21 = vsplat(r11)
}
{
    v2.sf = v2.w
    v3.sf = v3.w
    v22 = vsplat(r12)
    v23 = vsplat(r13)
}
{ v2.qf32 = vmpy(v2.sf, v30.sf) }
{ v4.qf32 = vmpy(v22.sf, v31.sf) }
{ v3.qf32 = vmpy(v3.sf, v30.sf); v2.qf32 = vadd(v2.qf32, v4.qf32) }
{ v5.qf32 = vmpy(v23.sf, v31.sf); v2.sf = v2.qf32 }
{ v2.qf32 = vmpy(v2.sf, v20.sf); v3.qf32 = vadd(v3.qf32, v5.qf32) }
{ v3.sf = v3.qf32; v2.sf = v2.qf32 }
{ v3.qf32 = vmpy(v3.sf, v21.sf); vmemu(r16+#0) = v2; r16 = add(r16, r17) }
{ v3.sf = v3.qf32 }
{ vmemu(r16+#0) = v3; r16 = add(r16, r17) }:endloop0
{
    r19:18 = memd(r29+#8)
    r17:16 = memd(r29+#0)
}
{
    dealloc_return
}
    .size v5a_hmx_epi_fitq_w8a16_tile_v81, .-v5a_hmx_epi_fitq_w8a16_tile_v81


/* ============================================================================
 * void v5a_hvx_deswizzle_512_f32_v81(const float *src_swz [r0],
 *                                    float *dst_512 [r1]);
 *   Exact 16x32 HVX vshuff transpose: src_swz[r*32 + lane] -> dst[lane*16 + r].
 *   0 B frame, 0 spills, 0 calls (matches q4_hvx_fitq_epilogue_512_asm_v81).
 * ============================================================================ */
.macro V5A_DESWIZ_S0 vlo, vhi
{ \vlo = vmemu(r0++#1) }
{ \vhi = vmemu(r0++#1) }
{ vshuff(\vhi, \vlo, r6) }
.endm

.macro V5A_DESWIZ_S3 vlo, vhi
{ vshuff(\vhi, \vlo, r9) }
{ vmemu(r1++#1) = \vlo }
{ vmemu(r1++#1) = \vhi }
.endm

    .p2align 5
    .globl v5a_hvx_deswizzle_512_f32_v81
    .type  v5a_hvx_deswizzle_512_f32_v81, @function
v5a_hvx_deswizzle_512_f32_v81:
{ r6 = #-4; r7 = #-8; r8 = #-16; r9 = #-32 }
    V5A_DESWIZ_S0 v0, v8
    V5A_DESWIZ_S0 v1, v9
    V5A_DESWIZ_S0 v2, v10
    V5A_DESWIZ_S0 v3, v11
    V5A_DESWIZ_S0 v4, v12
    V5A_DESWIZ_S0 v5, v13
    V5A_DESWIZ_S0 v6, v14
    V5A_DESWIZ_S0 v7, v15
{ vshuff(v1,  v0,  r7) }
{ vshuff(v3,  v2,  r7) }
{ vshuff(v5,  v4,  r7) }
{ vshuff(v7,  v6,  r7) }
{ vshuff(v9,  v8,  r7) }
{ vshuff(v11, v10, r7) }
{ vshuff(v13, v12, r7) }
{ vshuff(v15, v14, r7) }
{ vshuff(v2,  v0,  r8) }
{ vshuff(v6,  v4,  r8) }
{ vshuff(v3,  v1,  r8) }
{ vshuff(v7,  v5,  r8) }
{ vshuff(v10, v8,  r8) }
{ vshuff(v14, v12, r8) }
{ vshuff(v11, v9,  r8) }
{ vshuff(v15, v13, r8) }
    V5A_DESWIZ_S3 v0,  v4
    V5A_DESWIZ_S3 v2,  v6
    V5A_DESWIZ_S3 v1,  v5
    V5A_DESWIZ_S3 v3,  v7
    V5A_DESWIZ_S3 v8,  v12
    V5A_DESWIZ_S3 v10, v14
    V5A_DESWIZ_S3 v9,  v13
    V5A_DESWIZ_S3 v11, v15
{ jumpr r31 }
    .size v5a_hvx_deswizzle_512_f32_v81, .-v5a_hvx_deswizzle_512_f32_v81
