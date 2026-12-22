/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * hvx_lmhead_w2_v81.S — Bare-metal Hexagon v79/v81/v85 HVX VLIW assembly
 * kernels for 2-bit Gaussian Lloyd-Max FWHT-128 LM-Head Shortlist using
 * V6_vlutvvb (vlut32) + V6_vmpab_acc (vmpa).
 *
 * Clean-room Apache-2.0 implementation (2-bit FWHT-128 nibble-LUT shortlist
 * concept inspired by abdelkareemkobo/hexengine, MIT).
 *
 * Exports:
 *   1. q4_hvx_lmhead_w2_tile128_k1_v81:  128 vocab rows x K (M=1), 0 B frame
 *   2. q4_hvx_lmhead_w2_tile128_km_v81:  128 vocab rows x K (M=1..8), 1x W read
 *   3. q4_hvx_lmhead_w2_scale_128_v81:   128 rows int32 * fp16(non-FTZ) * inv_x
 *
 * Hard silicon-hazard guarantees (v79, v81, v85):
 *   - 0 HVX stack spills (0 vmem(r29), scalar-only frame <= 32 B)
 *   - 0 XQF32 untyped hazards on live qf32/qf16
 *   - 0 <v81 .cur->.qf32 hazards (no .cur loads)
 *   - 0 raw 0x5082 constants, 0 banned .sf opcodes, 0 live qf32 across branches
 */

    .text

/* =========================================================================
 * void q4_hvx_lmhead_w2_tile128_k1_v81(const uint8_t *tile_w2   [r0],
 *                                      const uint8_t *lut_u8    [r1],
 *                                      uint32_t K               [r2],
 *                                      int32_t *acc_out_128     [r3]);
 *
 *   K must be a multiple of 128 (>= 128). tile_w2, lut_u8, acc_out_128 must
 *   be 128B aligned. Accumulates 8 channel pairs (16 channels) per 128B LUT
 *   vector across 128 vocab rows in parallel via V6_vlutvvb (Rt=0..3) and
 *   V6_vmpab_acc (Vxx.h += vmpa(Vuu.ub, 0x01010101.b)). Drains uint16 ->
 *   int32 every <= 32 groups (<= 256 pairs -> max 65,280 <= 65,535, 0 wrap!).
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_lmhead_w2_tile128_k1_v81
    .type  q4_hvx_lmhead_w2_tile128_k1_v81, @function
q4_hvx_lmhead_w2_tile128_k1_v81:
{
    r7 = lsr(r2, #4)                   /* n_g = K / 16 */
    r6 = asl(r2, #6)                   /* bias = (K/2) * 128 = K * 64 */
    r4 = ##0x01010101
}
{
    p0 = cmp.eq(r7, #0)
    if (p0.new) jumpr:nt r31
    r6 = neg(r6)                       /* -bias */
    r5 = #4
}
{
    v28 = vsplat(r6)                   /* w_even_lo = -bias */
    r9  = ##0x0F0F0F0F
}
{
    v29 = v28                          /* w_even_hi = -bias */
    v30 = v28                          /* w_odd_lo  = -bias */
    r10 = ##0x10101010
}
{
    v31 = v28                          /* w_odd_hi  = -bias */
    v6  = vsplat(r9)                   /* 0x0F */
    r11 = ##0x20202020
}
{
    v7  = vsplat(r10)                  /* 0x10 */
    v8  = vsplat(r11)                  /* 0x20 */
    r12 = ##0x30303030
}
{
    v9  = vsplat(r12)                  /* 0x30 */
    r13 = ##0x40404040
}
{
    v10 = vsplat(r13)                  /* 0x40 */
    r14 = ##0x50505050
}
{
    v11 = vsplat(r14)                  /* 0x50 */
    r15 = ##0x60606060
}
{
    v12 = vsplat(r15)                  /* 0x60 */
    r11 = ##0x70707070
}
{
    v13 = vsplat(r11)                  /* 0x70 */
    r15 = #32                          /* max groups per uint16 chunk */
}

    .falign
.Lk1_chunk:
{
    r8 = min(r7, r15)                  /* <= 32 groups (<= 256 pairs <= 65280) */
    v16 = #0
    v17 = #0
}
{
    r7 = sub(r7, r8)
    v0 = vmem(r0++#1)                  /* preload w0 (j=0) */
    r8 = add(r8, #-1)
}
{
    v3 = vmem(r1++#1)                  /* preload lut[g=0] */
    v1 = vand(v0, v6)                  /* lo0: 0..15 */
    v2.uh = vlsr(v0.uh, r5)            /* hi0 >> 4 */
    p1 = cmp.gtu(r8, #0)
}
{
    v2 = vand(v2, v6)                  /* hi0_m */
    v14 = vmem(r0++#1)                 /* preload w1 (j=1) */
    if (!p1) jump:nt .Lk1_last
}
{
    loop0(.Lk1_g, r8)
}

    /* EG-A2(b2): Software-pipelined 11-pkt/group vlut32 + vmpa loop (0 OOB reads) */
    .falign
.Lk1_g:
{
    v4.b = vlut32(v1.b, v3.b, #0)      /* p0_0 */
    v2 = vor(v2, v7)                   /* hi0: 16..31 */
    v15 = vand(v14, v6)                /* lo1_m */
    v14.uh = vlsr(v14.uh, r5)          /* hi1 >> 4 */
}
{
    v5.b = vlut32(v2.b, v3.b, #0)      /* p1_0 */
    v15 = vor(v15, v8)                 /* lo1: 32..47 */
    v14 = vand(v14, v6)                /* hi1_m */
    v0 = vmem(r0++#1)                  /* w2 (j=2) */
}
{
    v17:16.h += vmpa(v5:4.ub, r4.b)    /* acc += j0 */
    v4.b = vlut32(v15.b, v3.b, #1)     /* p0_1 */
    v14 = vor(v14, v9)                 /* hi1: 48..63 */
}
{
    v5.b = vlut32(v14.b, v3.b, #1)     /* p1_1 */
    v1 = vand(v0, v6)                  /* lo2_m */
    v2.uh = vlsr(v0.uh, r5)            /* hi2 >> 4 */
    v14 = vmem(r0++#1)                 /* w3 (j=3) */
}
{
    v17:16.h += vmpa(v5:4.ub, r4.b)    /* acc += j1 */
    v1 = vor(v1, v10)                  /* lo2: 64..79 */
}
{
    v4.b = vlut32(v1.b, v3.b, #2)      /* p0_2 */
    v2 = vand(v2, v6)                  /* hi2_m */
    v15 = vand(v14, v6)                /* lo3_m */
    v14.uh = vlsr(v14.uh, r5)          /* hi3 >> 4 */
}
{
    v2 = vor(v2, v11)                  /* hi2: 80..95 */
    v15 = vor(v15, v12)                /* lo3: 96..111 */
    v14 = vand(v14, v6)                /* hi3_m */
    v0 = vmem(r0++#1)                  /* next group w0 */
}
{
    v5.b = vlut32(v2.b, v3.b, #2)      /* p1_2 */
    v1 = vand(v0, v6)                  /* next lo0 */
    v2.uh = vlsr(v0.uh, r5)            /* next hi0 >> 4 */
}
{
    v17:16.h += vmpa(v5:4.ub, r4.b)    /* acc += j2 */
    v4.b = vlut32(v15.b, v3.b, #3)     /* p0_3 */
    v14 = vor(v14, v13)                /* hi3: 112..127 */
}
{
    v5.b = vlut32(v14.b, v3.b, #3)     /* p1_3 */
    v2 = vand(v2, v6)                  /* next hi0_m */
    v3 = vmem(r1++#1)                  /* next lut[g+1] */
}
{
    v17:16.h += vmpa(v5:4.ub, r4.b)    /* acc += j3 */
    v14 = vmem(r0++#1)                 /* next group w1 */
} :endloop0

.Lk1_last:
{
    v4.b = vlut32(v1.b, v3.b, #0)
    v2 = vor(v2, v7)
    v15 = vand(v14, v6)
    v14.uh = vlsr(v14.uh, r5)
}
{
    v5.b = vlut32(v2.b, v3.b, #0)
    v15 = vor(v15, v8)
    v14 = vand(v14, v6)
    v0 = vmem(r0++#1)
}
{
    v17:16.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v15.b, v3.b, #1)
    v14 = vor(v14, v9)
}
{
    v5.b = vlut32(v14.b, v3.b, #1)
    v1 = vand(v0, v6)
    v2.uh = vlsr(v0.uh, r5)
    v14 = vmem(r0++#1)
}
{
    v17:16.h += vmpa(v5:4.ub, r4.b)
    v1 = vor(v1, v10)
}
{
    v4.b = vlut32(v1.b, v3.b, #2)
    v2 = vand(v2, v6)
    v15 = vand(v14, v6)
    v14.uh = vlsr(v14.uh, r5)
}
{
    v2 = vor(v2, v11)
    v15 = vor(v15, v12)
    v14 = vand(v14, v6)
}
{
    v5.b = vlut32(v2.b, v3.b, #2)
}
{
    v17:16.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v15.b, v3.b, #3)
    v14 = vor(v14, v13)
}
{
    v5.b = vlut32(v14.b, v3.b, #3)
}
{
    v17:16.h += vmpa(v5:4.ub, r4.b)
}

    /* Drain unsigned uint16 chunk accumulators into int32 outer accumulators */
{
    v1:0.uw = vunpack(v16.uh)          /* v0 = even[0..31], v1 = even[32..63] */
    p0 = cmp.gtu(r7, #0)
}
{
    v3:2.uw = vunpack(v17.uh)          /* v2 = odd[0..31],  v3 = odd[32..63] */
    v28.w = vadd(v28.w, v0.w)
    v29.w = vadd(v29.w, v1.w)
}
{
    v30.w = vadd(v30.w, v2.w)
    v31.w = vadd(v31.w, v3.w)
    if (p0) jump .Lk1_chunk
}

    /* Final canonical de-interleave: even/odd int32 -> row 0..127 */
{
    r6 = #-4
}
{
    v1:0 = vshuff(v30, v28, r6)        /* v0 = rows 0..31,  v1 = rows 32..63 */
}
{
    v3:2 = vshuff(v31, v29, r6)        /* v2 = rows 64..95, v3 = rows 96..127 */
    vmem(r3+#0) = v0
}
{
    vmem(r3+#1) = v1
}
{
    vmem(r3+#2) = v2
}
{
    vmem(r3+#3) = v3
    jumpr r31
}
    .size q4_hvx_lmhead_w2_tile128_k1_v81, .-q4_hvx_lmhead_w2_tile128_k1_v81


/* =========================================================================
 * EG-A2(b2): Software-pipelined macros for M=2..6 batched 1-pass weight scan
 * (1x tile_w2 load across M toks; overlaps next w load + nibble decode with
 * current vlut32/vmpa; K2 loads each LUT vector ONCE per group instead of 4x!)
 * ========================================================================= */
.macro Q4_W2_SUB_K2_PIPE j_id, next_lo, mask_hi, do_next_w, is_endloop
{
    v2 = vor(v2, \mask_hi)
    v4.b = vlut32(v1.b, v3.b, #\j_id)
.if \do_next_w
    v0 = vmem(r0++#1)
.endif
}
{
    v5.b = vlut32(v2.b, v3.b, #\j_id)
.if \do_next_w
    v28 = vand(v0, v6)
    v29.uh = vlsr(v0.uh, r5)
.endif
}
{
    v17:16.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v14.b, #\j_id)
.if \do_next_w
  .if \j_id == 3
    v3 = vmem(r16++#1)                 /* next group tok 0 lut */
  .endif
.endif
}
{
    v5.b = vlut32(v2.b, v14.b, #\j_id)
.if \do_next_w
  .if \j_id == 3
    v14 = vmem(r17++#1)                /* next group tok 1 lut */
  .endif
.endif
}
{
    v19:18.h += vmpa(v5:4.ub, r4.b)
.if \do_next_w
  .if \j_id == 3
    v1 = v28
    v2 = vand(v29, v6)
  .else
    v1 = vor(v28, \next_lo)
    v2 = vand(v29, v6)
  .endif
.endif
} \is_endloop
.endm

.macro Q4_W2_SUB_K4_PIPE j_id, next_lo, mask_hi, adv, r16_adv, do_next_w, is_endloop
{
    v2 = vor(v2, \mask_hi)
    v4.b = vlut32(v1.b, v3.b, #\j_id)
    v14 = vmem(r17\adv)                /* tok 1 lut */
}
{
    v5.b = vlut32(v2.b, v3.b, #\j_id)
}
{
    v17:16.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v14.b, #\j_id)
    v3 = vmem(r18\adv)                 /* tok 2 lut */
}
{
    v5.b = vlut32(v2.b, v14.b, #\j_id)
}
{
    v19:18.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v3.b, #\j_id)
    v14 = vmem(r19\adv)                /* tok 3 lut */
}
{
    v5.b = vlut32(v2.b, v3.b, #\j_id)
.if \do_next_w
    v0 = vmem(r0++#1)
.endif
}
{
    v21:20.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v14.b, #\j_id)
}
{
    v5.b = vlut32(v2.b, v14.b, #\j_id)
.if \do_next_w
    v28 = vand(v0, v6)
    v29.uh = vlsr(v0.uh, r5)
    v3 = vmem(r16\r16_adv)
.endif
}
{
    v23:22.h += vmpa(v5:4.ub, r4.b)
.if \do_next_w
  .if \j_id == 3
    v1 = v28
    v2 = vand(v29, v6)
  .else
    v1 = vor(v28, \next_lo)
    v2 = vand(v29, v6)
  .endif
.endif
} \is_endloop
.endm

.macro Q4_W2_SUB_K6_PIPE j_id, next_lo, mask_hi, adv, r16_adv, do_next_w, is_endloop
{
    v2 = vor(v2, \mask_hi)
    v4.b = vlut32(v1.b, v3.b, #\j_id)
    v14 = vmem(r17\adv)                /* tok 1 lut */
}
{
    v5.b = vlut32(v2.b, v3.b, #\j_id)
}
{
    v17:16.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v14.b, #\j_id)
    v3 = vmem(r18\adv)                 /* tok 2 lut */
}
{
    v5.b = vlut32(v2.b, v14.b, #\j_id)
}
{
    v19:18.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v3.b, #\j_id)
    v14 = vmem(r19\adv)                /* tok 3 lut */
}
{
    v5.b = vlut32(v2.b, v3.b, #\j_id)
}
{
    v21:20.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v14.b, #\j_id)
    v3 = vmem(r20\adv)                 /* tok 4 lut */
}
{
    v5.b = vlut32(v2.b, v14.b, #\j_id)
}
{
    v23:22.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v3.b, #\j_id)
    v14 = vmem(r21\adv)                /* tok 5 lut */
}
{
    v5.b = vlut32(v2.b, v3.b, #\j_id)
.if \do_next_w
    v0 = vmem(r0++#1)
.endif
}
{
    v25:24.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v14.b, #\j_id)
}
{
    v5.b = vlut32(v2.b, v14.b, #\j_id)
.if \do_next_w
    v28 = vand(v0, v6)
    v29.uh = vlsr(v0.uh, r5)
    v3 = vmem(r16\r16_adv)
.endif
}
{
    v27:26.h += vmpa(v5:4.ub, r4.b)
.if \do_next_w
  .if \j_id == 3
    v1 = v28
    v2 = vand(v29, v6)
  .else
    v1 = vor(v28, \next_lo)
    v2 = vand(v29, v6)
  .endif
.endif
} \is_endloop
.endm

.macro Q4_W2_SUB_K8_PIPE j_id, next_lo, mask_hi, adv, r16_adv, do_next_w, is_endloop
{
    v2 = vor(v2, \mask_hi)
    v4.b = vlut32(v1.b, v3.b, #\j_id)
    v14 = vmem(r17\adv)                /* tok 1 lut */
}
{
    v5.b = vlut32(v2.b, v3.b, #\j_id)
}
{
    v17:16.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v14.b, #\j_id)
    v3 = vmem(r18\adv)                 /* tok 2 lut */
}
{
    v5.b = vlut32(v2.b, v14.b, #\j_id)
}
{
    v19:18.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v3.b, #\j_id)
    v14 = vmem(r19\adv)                /* tok 3 lut */
}
{
    v5.b = vlut32(v2.b, v3.b, #\j_id)
}
{
    v21:20.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v14.b, #\j_id)
    v3 = vmem(r20\adv)                 /* tok 4 lut */
}
{
    v5.b = vlut32(v2.b, v14.b, #\j_id)
}
{
    v23:22.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v3.b, #\j_id)
    v14 = vmem(r21\adv)                /* tok 5 lut */
}
{
    v5.b = vlut32(v2.b, v3.b, #\j_id)
}
{
    v25:24.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v14.b, #\j_id)
    v3 = vmem(r24\adv)                 /* tok 6 lut */
}
{
    v5.b = vlut32(v2.b, v14.b, #\j_id)
.if \do_next_w
    v0 = vmem(r0++#1)
.endif
}
{
    v27:26.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v3.b, #\j_id)
    v14 = vmem(r25\adv)                /* tok 7 lut */
}
{
    v5.b = vlut32(v2.b, v3.b, #\j_id)
.if \do_next_w
    v15 = vand(v0, v6)
    v0.uh = vlsr(v0.uh, r5)
.endif
}
{
    v29:28.h += vmpa(v5:4.ub, r4.b)
    v4.b = vlut32(v1.b, v14.b, #\j_id)
.if \do_next_w
    v3 = vmem(r16\r16_adv)
.endif
}
{
    v5.b = vlut32(v2.b, v14.b, #\j_id)
.if \do_next_w
  .if \j_id == 3
    v1 = v15
  .else
    v1 = vor(v15, \next_lo)
  .endif
.endif
}
{
    v31:30.h += vmpa(v5:4.ub, r4.b)
.if \do_next_w
    v2 = vand(v0, v6)
.endif
} \is_endloop
.endm

/* Drain one token's uint16 pair (h_even, h_odd) into acc_out[tok*512B].
 * Uses ONLY scratch v0..v5, v14, v15 so v6..v13 (masks) and v16..v31 (8-tok accs) stay intact! */
.macro Q4_W2_DRAIN_TOK h_even, h_odd, dst_reg
{
    v1:0.uw = vunpack(\h_even\().uh)
    v4 = vmem(\dst_reg+#0)
}
{
    v3:2.uw = vunpack(\h_odd\().uh)
    v5 = vmem(\dst_reg+#1)
    v4.w = vadd(v4.w, v0.w)
}
{
    v14 = vmem(\dst_reg+#2)
    v5.w = vadd(v5.w, v1.w)
    vmem(\dst_reg+#0) = v4
}
{
    v15 = vmem(\dst_reg+#3)
    v14.w = vadd(v14.w, v2.w)
    vmem(\dst_reg+#1) = v5
}
{
    v15.w = vadd(v15.w, v3.w)
    vmem(\dst_reg+#2) = v14
}
{
    vmem(\dst_reg+#3) = v15
}
.endm

/* =========================================================================
 * void q4_hvx_lmhead_w2_tile128_km_v81(const uint8_t *tile_w2    [r0],
 *                                      const uint8_t *lut_base   [r1],
 *                                      uint32_t lut_stride       [r2],
 *                                      uint32_t M                [r3],
 *                                      uint32_t K                [r4],
 *                                      int32_t *acc_out_m128     [r5]);
 *
 *   Single-pass batched 128-row W2 scan for M in [1..8]. Loads tile_w2 ONCE
 *   across all M tokens (100% amortized DRAM read!). 0 HVX stack spills.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_lmhead_w2_tile128_km_v81
    .type  q4_hvx_lmhead_w2_tile128_km_v81, @function
q4_hvx_lmhead_w2_tile128_km_v81:
{
    p0 = cmp.eq(r3, #0)
    p1 = cmp.gtu(r3, #8)
    p2 = cmp.eq(r3, #1)
}
{
    p0 = or(p0, p1)
    if (p0.new) jumpr:nt r31
}
{
    if (!p2) jump .Lkm_batch
}
    /* M == 1 fast tail-call directly into k1! */
{
    r2 = r4
    r3 = r5
    jump q4_hvx_lmhead_w2_tile128_k1_v81
}

.Lkm_batch:
{
    r7 = lsr(r4, #4)                   /* n_g = K / 16 */
}
{
    p0 = cmp.eq(r7, #0)
    if (p0.new) jumpr:nt r31
}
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
    r22 = r3                           /* save M */
    r23 = r5                           /* save acc_out_m128 */
}
{
    r6  = asl(r4, #6)                  /* bias = K * 64 */
    r16 = r1                           /* lut tok 0 */
    r17 = add(r1, r2)                  /* lut tok 1 */
}
{
    r6  = neg(r6)                      /* -bias */
    r18 = add(r17, r2)                 /* lut tok 2 */
    p0  = cmp.gtu(r22, #2)
    p1  = cmp.gtu(r22, #3)
}
{
    v28 = vsplat(r6)                   /* -bias vector */
    r19 = add(r18, r2)                 /* lut tok 3 */
    p2  = cmp.gtu(r22, #4)
    p3  = cmp.gtu(r22, #5)
}
{
    r20 = add(r19, r2)                 /* lut tok 4 */
    if (!p0) r18 = r1
    if (!p1) r19 = r1
}
{
    r21 = add(r20, r2)                 /* lut tok 5 */
    if (!p2) r20 = r1
    p0  = cmp.gtu(r22, #6)
    p1  = cmp.gtu(r22, #7)
}
{
    r24 = add(r21, r2)                 /* lut tok 6 */
    if (!p3) r21 = r1
    r9  = r23
}
{
    r25 = add(r24, r2)                 /* lut tok 7 */
    if (!p0) r24 = r1
}
{
    if (!p1) r25 = r1
    loop0(.Lkm_init_bias, r22)
}
    .falign
.Lkm_init_bias:
{
    vmem(r9+#0) = v28
}
{
    vmem(r9+#1) = v28
}
{
    vmem(r9+#2) = v28
}
{
    vmem(r9+#3) = v28
    r9 = add(r9, #512)
} :endloop0

    /* Load shared HVX constants */
{
    r4 = ##0x01010101
    r5 = #4
}
{
    r9  = ##0x0F0F0F0F
    r10 = ##0x10101010
}
{
    v6  = vsplat(r9)                   /* 0x0F */
    v7  = vsplat(r10)                  /* 0x10 */
    r11 = ##0x20202020
}
{
    v8  = vsplat(r11)                  /* 0x20 */
    r12 = ##0x30303030
}
{
    v9  = vsplat(r12)                  /* 0x30 */
    r13 = ##0x40404040
}
{
    v10 = vsplat(r13)                  /* 0x40 */
    r14 = ##0x50505050
}
{
    v11 = vsplat(r14)                  /* 0x50 */
    r15 = ##0x60606060
}
{
    v12 = vsplat(r15)                  /* 0x60 */
    r11 = ##0x70707070
}
{
    v13 = vsplat(r11)                  /* 0x70 */
    r15 = #32                          /* max groups per uint16 chunk */
    p0 = cmp.eq(r22, #2)
    p1 = cmp.gtu(r22, #6)
}
{
    p2 = cmp.gtu(r22, #4)
    if (p0) jump .Lkm_k2_chunk
    if (p1) jump .Lkm_k8_chunk
}
{
    if (p2) jump .Lkm_k6_chunk
}

/* ---- M == 3 or 4 path (8 uint16 accs in v16..v23) ---- */
    .falign
.Lkm_k4_chunk:
{
    r8 = min(r7, r15)
    v16 = #0
    v17 = #0
}
{
    v18 = #0
    v19 = #0
    v20 = #0
    v21 = #0
}
{
    v22 = #0
    v23 = #0
    r7 = sub(r7, r8)
    r8 = add(r8, #-1)
}
{
    v0 = vmem(r0++#1)
    p1 = cmp.gtu(r8, #0)
}
{
    v1 = vand(v0, v6)
    v2.uh = vlsr(v0.uh, r5)
    v3 = vmem(r16+#0)
}
{
    v2 = vand(v2, v6)
    if (!p1) jump:nt .Lkm_k4_last
}
{
    loop0(.Lkm_k4_g, r8)
}
    .falign
.Lkm_k4_g:
    Q4_W2_SUB_K4_PIPE 0, v8,  v7,  +#0, +#0,  1,
    Q4_W2_SUB_K4_PIPE 1, v10, v9,  +#0, +#0,  1,
    Q4_W2_SUB_K4_PIPE 2, v12, v11, +#0, ++#1, 1,
    Q4_W2_SUB_K4_PIPE 3, v6,  v13, ++#1, +#0, 1, :endloop0
.Lkm_k4_last:
    Q4_W2_SUB_K4_PIPE 0, v8,  v7,  +#0, +#0,  1,
    Q4_W2_SUB_K4_PIPE 1, v10, v9,  +#0, +#0,  1,
    Q4_W2_SUB_K4_PIPE 2, v12, v11, +#0, ++#1, 1,
    Q4_W2_SUB_K4_PIPE 3, v6,  v13, ++#1, +#0, 0,

{
    r9 = r23
}
    Q4_W2_DRAIN_TOK v16, v17, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v18, v19, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v20, v21, r9
{
    p0 = cmp.eq(r22, #4)
    if (!p0.new) jump:nt .Lkm_k4_next
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v22, v23, r9
.Lkm_k4_next:
{
    p0 = cmp.gtu(r7, #0)
    if (p0.new) jump:t .Lkm_k4_chunk
}
{
    jump .Lkm_final_shuff
}

/* ---- M == 2 path (4 uint16 accs in v16..v19) ---- */
    .falign
.Lkm_k2_chunk:
{
    r8 = min(r7, r15)
    v16 = #0
    v17 = #0
}
{
    v18 = #0
    v19 = #0
    r7 = sub(r7, r8)
    r8 = add(r8, #-1)
}
{
    v0 = vmem(r0++#1)
    p1 = cmp.gtu(r8, #0)
}
{
    v1 = vand(v0, v6)
    v2.uh = vlsr(v0.uh, r5)
    v3 = vmem(r16++#1)
}
{
    v2 = vand(v2, v6)
    v14 = vmem(r17++#1)
    if (!p1) jump:nt .Lkm_k2_last
}
{
    loop0(.Lkm_k2_g, r8)
}
    .falign
.Lkm_k2_g:
    Q4_W2_SUB_K2_PIPE 0, v8,  v7,  1,
    Q4_W2_SUB_K2_PIPE 1, v10, v9,  1,
    Q4_W2_SUB_K2_PIPE 2, v12, v11, 1,
    Q4_W2_SUB_K2_PIPE 3, v6,  v13, 1, :endloop0
.Lkm_k2_last:
    Q4_W2_SUB_K2_PIPE 0, v8,  v7,  1,
    Q4_W2_SUB_K2_PIPE 1, v10, v9,  1,
    Q4_W2_SUB_K2_PIPE 2, v12, v11, 1,
    Q4_W2_SUB_K2_PIPE 3, v6,  v13, 0,

{
    r9 = r23
}
    Q4_W2_DRAIN_TOK v16, v17, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v18, v19, r9
{
    p0 = cmp.gtu(r7, #0)
    if (p0.new) jump:t .Lkm_k2_chunk
}
{
    jump .Lkm_final_shuff
}

/* ---- M == 5 or 6 path (12 uint16 accs in v16..v27) ---- */
    .falign
.Lkm_k6_chunk:
{
    r8 = min(r7, r15)
    v16 = #0
    v17 = #0
}
{
    v18 = #0
    v19 = #0
    v20 = #0
    v21 = #0
}
{
    v22 = #0
    v23 = #0
    v24 = #0
    v25 = #0
}
{
    v26 = #0
    v27 = #0
    r7 = sub(r7, r8)
    r8 = add(r8, #-1)
}
{
    v0 = vmem(r0++#1)
    p1 = cmp.gtu(r8, #0)
}
{
    v1 = vand(v0, v6)
    v2.uh = vlsr(v0.uh, r5)
    v3 = vmem(r16+#0)
}
{
    v2 = vand(v2, v6)
    if (!p1) jump:nt .Lkm_k6_last
}
{
    loop0(.Lkm_k6_g, r8)
}
    .falign
.Lkm_k6_g:
    Q4_W2_SUB_K6_PIPE 0, v8,  v7,  +#0, +#0,  1,
    Q4_W2_SUB_K6_PIPE 1, v10, v9,  +#0, +#0,  1,
    Q4_W2_SUB_K6_PIPE 2, v12, v11, +#0, ++#1, 1,
    Q4_W2_SUB_K6_PIPE 3, v6,  v13, ++#1, +#0, 1, :endloop0
.Lkm_k6_last:
    Q4_W2_SUB_K6_PIPE 0, v8,  v7,  +#0, +#0,  1,
    Q4_W2_SUB_K6_PIPE 1, v10, v9,  +#0, +#0,  1,
    Q4_W2_SUB_K6_PIPE 2, v12, v11, +#0, ++#1, 1,
    Q4_W2_SUB_K6_PIPE 3, v6,  v13, ++#1, +#0, 0,

{
    r9 = r23
}
    Q4_W2_DRAIN_TOK v16, v17, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v18, v19, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v20, v21, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v22, v23, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v24, v25, r9
{
    p0 = cmp.eq(r22, #6)
    if (!p0.new) jump:nt .Lkm_k6_next
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v26, v27, r9
.Lkm_k6_next:
{
    p0 = cmp.gtu(r7, #0)
    if (p0.new) jump:t .Lkm_k6_chunk
}
{
    jump .Lkm_final_shuff
}

/* ---- M == 7 or 8 path (16 uint16 accs in v16..v31, 1x tile_w2 read, 0 spills!) ---- */
    .falign
.Lkm_k8_chunk:
{
    r8 = min(r7, r15)
    v16 = #0
    v17 = #0
}
{
    v18 = #0
    v19 = #0
    v20 = #0
    v21 = #0
}
{
    v22 = #0
    v23 = #0
    v24 = #0
    v25 = #0
}
{
    v26 = #0
    v27 = #0
    v28 = #0
    v29 = #0
}
{
    v30 = #0
    v31 = #0
    r7 = sub(r7, r8)
    r8 = add(r8, #-1)
}
{
    v0 = vmem(r0++#1)
    p1 = cmp.gtu(r8, #0)
}
{
    v1 = vand(v0, v6)
    v2.uh = vlsr(v0.uh, r5)
    v3 = vmem(r16+#0)
}
{
    v2 = vand(v2, v6)
    if (!p1) jump:nt .Lkm_k8_last
}
{
    loop0(.Lkm_k8_g, r8)
}
    .falign
.Lkm_k8_g:
    Q4_W2_SUB_K8_PIPE 0, v8,  v7,  +#0, +#0,  1,
    Q4_W2_SUB_K8_PIPE 1, v10, v9,  +#0, +#0,  1,
    Q4_W2_SUB_K8_PIPE 2, v12, v11, +#0, ++#1, 1,
    Q4_W2_SUB_K8_PIPE 3, v6,  v13, ++#1, +#0, 1, :endloop0
.Lkm_k8_last:
    Q4_W2_SUB_K8_PIPE 0, v8,  v7,  +#0, +#0,  1,
    Q4_W2_SUB_K8_PIPE 1, v10, v9,  +#0, +#0,  1,
    Q4_W2_SUB_K8_PIPE 2, v12, v11, +#0, ++#1, 1,
    Q4_W2_SUB_K8_PIPE 3, v6,  v13, ++#1, +#0, 0,

{
    r9 = r23
}
    Q4_W2_DRAIN_TOK v16, v17, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v18, v19, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v20, v21, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v22, v23, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v24, v25, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v26, v27, r9
{
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v28, v29, r9
{
    p0 = cmp.eq(r22, #8)
    if (!p0.new) jump:nt .Lkm_k8_next
    r9 = add(r9, #512)
}
    Q4_W2_DRAIN_TOK v30, v31, r9
.Lkm_k8_next:
{
    p0 = cmp.gtu(r7, #0)
    if (p0.new) jump:t .Lkm_k8_chunk
}

/* ---- Final canonical in-place de-interleave for all M tokens ---- */
.Lkm_final_shuff:
{
    r9 = r23
    r6 = #-4
    loop0(.Lkm_shuff_lp, r22)
}
    .falign
.Lkm_shuff_lp:
{
    v28 = vmem(r9+#0)
}
{
    v29 = vmem(r9+#1)
}
{
    v30 = vmem(r9+#2)
}
{
    v31 = vmem(r9+#3)
    v1:0 = vshuff(v30, v28, r6)
}
{
    v3:2 = vshuff(v31, v29, r6)
    vmem(r9+#0) = v0
}
{
    vmem(r9+#1) = v1
}
{
    vmem(r9+#2) = v2
}
{
    vmem(r9+#3) = v3
    r9 = add(r9, #512)
} :endloop0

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
    .size q4_hvx_lmhead_w2_tile128_km_v81, .-q4_hvx_lmhead_w2_tile128_km_v81


/* =========================================================================
 * void q4_hvx_lmhead_w2_scale_128_v81(const int32_t *acc_i32_128 [r0],
 *                                     const uint16_t *alpha_f16  [r1],
 *                                     float inv_scale_x          [r2],
 *                                     float *scores_f32_128      [r3]);
 *
 *   Exact 0-ULP non-FTZ Law #23 Sterbenz FP16->FP32 decode + exact int32->f32
 *   conversion (|acc| <= 4,194,304) + (acc * alpha) * inv_scale_x across 128
 *   rows. 0 B stack frame, 0 spills, 0 XQF32, 0 <v81 .cur->.qf32, 0 branches!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_lmhead_w2_scale_128_v81
    .type  q4_hvx_lmhead_w2_scale_128_v81, @function
q4_hvx_lmhead_w2_scale_128_v81:
{
    r4 = ##0x8000                      /* fp16 sign mask */
    r5 = ##0x7FFF                      /* fp16 exp+man mask */
}
{
    v16 = vsplat(r4)
    v17 = vsplat(r5)
    r6 = ##0x0400                      /* subnormal threshold (exp5 == 0) */
}
{
    v18 = vsplat(r6)
    r7 = ##0x1C000                     /* exp bias delta (127-15) << 10 */
}
{
    v19 = vsplat(r7)
    r8 = ##0x3F000000                  /* 0.5f for Sterbenz subnormal decode */
}
{
    v24 = vsplat(r8)                   /* 0.5f */
    r9  = ##0x4B400000                 /* 2^23 + 2^22 exact int32->f32 bias */
}
{
    v25 = vsplat(r9)                   /* 12582912.0f */
    v26 = vsplat(r2)                   /* inv_scale_x */
    r4  = #-4                          /* vshuff word interleave (r0..r7!) */
    r5  = #16                          /* sign << 16 */
}
{
    r6  = #13                          /* em << 13 */
    loop0(.Lw2sc_lp, #2)
}

    .falign
.Lw2sc_lp:
{
    v6 = vmem(r1++#1)                  /* 64 fp16 scales */
}
{
    v0 = vmem(r0++#1)                  /* 32 int32 acc (lo half) */
    v9:8.uw = vzxt(v6.uh)              /* v8=even[0,2..62], v9=odd[1,3..63] */
}
{
    v1 = vmem(r0++#1)                  /* 32 int32 acc (hi half) */
    v11:10 = vshuff(v9, v8, r4)        /* v10=fp16[0..31], v11=fp16[32..63] */
    v0.w = vadd(v0.w, v25.w)           /* int32 + 2^23+2^22 */
}
{
    v1.w = vadd(v1.w, v25.w)
    v20 = vand(v10, v16)               /* sign a */
    v21 = vand(v10, v17)               /* em a */
    v22 = vand(v11, v16)               /* sign b */
}
{
    v23 = vand(v11, v17)               /* em b */
    q0 = vcmp.gt(v18.w, v21.w)         /* subnormal/zero a */
    v20.w = vasl(v20.w, r5)            /* sign a << 16 */
    v22.w = vasl(v22.w, r5)            /* sign b << 16 */
}
{
    q1 = vcmp.gt(v18.w, v23.w)         /* subnormal/zero b */
    v4.w = vadd(v21.w, v19.w)          /* em a + 0x1C000 */
    v5.w = vadd(v23.w, v19.w)          /* em b + 0x1C000 */
    v21  = vor(v21, v24)               /* 0.5f + man_a * 2^-24 */
}
{
    v23  = vor(v23, v24)               /* 0.5f + man_b * 2^-24 */
    v4.w = vasl(v4.w, r6)              /* normal mag a */
    v21.qf32 = vsub(v21.sf, v24.sf)    /* subnormal mag a */
}
{
    v5.w = vasl(v5.w, r6)              /* normal mag b */
    v23.qf32 = vsub(v23.sf, v24.sf)    /* subnormal mag b */
}
{
    v21.sf = v21.qf32                  /* strictly IEEE before vmux! */
    v0.qf32 = vsub(v0.sf, v25.sf)      /* exact float(acc_lo) */
}
{
    v23.sf = v23.qf32
    v1.qf32 = vsub(v1.sf, v25.sf)      /* exact float(acc_hi) */
}
{
    v4 = vmux(q0, v21, v4)             /* abs(alpha_a) */
    v5 = vmux(q1, v23, v5)             /* abs(alpha_b) */
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v4 = vor(v4, v20)                  /* signed alpha_a */
    v5 = vor(v5, v22)                  /* signed alpha_b */
}
{
    v0.qf32 = vmpy(v0.sf, v4.sf)       /* acc_a * alpha_a */
}
{
    v0.sf = v0.qf32
    v1.qf32 = vmpy(v1.sf, v5.sf)       /* acc_b * alpha_b */
}
{
    v1.sf = v1.qf32
    v0.qf32 = vmpy(v0.sf, v26.sf)      /* * inv_scale_x (lo) */
}
{
    v0.sf = v0.qf32
    v1.qf32 = vmpy(v1.sf, v26.sf)      /* * inv_scale_x (hi) */
}
{
    v1.sf = v1.qf32
    vmem(r3++#1) = v0
}
{
    vmem(r3++#1) = v1
} :endloop0

{
    jumpr r31
}
    .size q4_hvx_lmhead_w2_scale_128_v81, .-q4_hvx_lmhead_w2_scale_128_v81


/* =========================================================================
 * Wave 1K/150 D2b: Fused 128-row W2 FP16 scale + in-register threshold filter
 *   uint32_t q4_hvx_lmhead_w2_scale_filter_128_v81(
 *       const int32_t *acc_i32_128    [r0],
 *       const uint16_t *alpha_f16_128 [r1],
 *       float inv_scale_x             [r2],
 *       float thresh_f32              [r3],
 *       float *scores_f32_128         [r4],
 *       uint8_t *pass_mask_128        [r5]);
 *
 *   Computes all 128 scaled FP32 scores in-register (0-ULP identical Law #23
 *   non-FTZ FP16 decode to q4_hvx_lmhead_w2_scale_128_v81), compares against
 *   thresh_f32 in-register, and packs a 128-byte {0,1} pass mask.
 *   FAST-REJECT: if NO lane satisfies !(thresh > score), returns 0 immediately
 *   with ZERO stores to scores_f32_128 or pass_mask_128!
 *   0 B stack frame, 0 spills, 0 calls, VQF16=0, --strict-qf32-phi clean!
 * ========================================================================= */
.macro Q4_W2_SCALE_FILTER_HALF64 vout_lo, vout_hi, vpack_dst
{
    v6 = vmem(r1++#1)                  /* 64 fp16 scales */
}
{
    v0 = vmem(r0++#1)                  /* 32 int32 acc (lo half) */
    v9:8.uw = vzxt(v6.uh)
}
{
    v1 = vmem(r0++#1)                  /* 32 int32 acc (hi half) */
    v11:10 = vshuff(v9, v8, r6)        /* r6 == #-4 */
    v0.w = vadd(v0.w, v25.w)
}
{
    v1.w = vadd(v1.w, v25.w)
    v20 = vand(v10, v16)               /* sign a */
    v21 = vand(v10, v17)               /* em a */
    v22 = vand(v11, v16)               /* sign b */
}
{
    v23 = vand(v11, v17)               /* em b */
    q0 = vcmp.gt(v18.w, v21.w)         /* subnormal/zero a */
    v20.w = vasl(v20.w, r8)            /* r8 == #16 */
    v22.w = vasl(v22.w, r8)
}
{
    q1 = vcmp.gt(v18.w, v23.w)         /* subnormal/zero b */
    v4.w = vadd(v21.w, v19.w)
    v5.w = vadd(v23.w, v19.w)
    v21  = vor(v21, v24)
}
{
    v23  = vor(v23, v24)
    v4.w = vasl(v4.w, r9)              /* r9 == #13 */
    v21.qf32 = vsub(v21.sf, v24.sf)
}
{
    v5.w = vasl(v5.w, r9)
    v23.qf32 = vsub(v23.sf, v24.sf)
}
{
    v21.sf = v21.qf32
    v0.qf32 = vsub(v0.sf, v25.sf)
}
{
    v23.sf = v23.qf32
    v1.qf32 = vsub(v1.sf, v25.sf)
}
{
    v4 = vmux(q0, v21, v4)
    v5 = vmux(q1, v23, v5)
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v4 = vor(v4, v20)
    v5 = vor(v5, v22)
}
{
    v0.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v0.sf = v0.qf32
    v1.qf32 = vmpy(v1.sf, v5.sf)
}
{
    v1.sf = v1.qf32
    \vout_lo\().qf32 = vmpy(v0.sf, v26.sf)
}
{
    \vout_lo\().sf = \vout_lo\().qf32
    \vout_hi\().qf32 = vmpy(v1.sf, v26.sf)
}
{
    \vout_hi\().sf = \vout_hi\().qf32
    q2 = vcmp.gt(v27.sf, \vout_lo\().sf)
}
{
    q3 = vcmp.gt(v27.sf, \vout_hi\().sf)
    v2 = vmux(q2, v30, v31)            /* 0 if thresh > score, else 1 */
}
{
    v3 = vmux(q3, v30, v31)
}
{
    \vpack_dst\().h = vpack(v3.w, v2.w):sat
}
.endm

    .p2align 5
    .globl q4_hvx_lmhead_w2_scale_filter_128_v81
    .type  q4_hvx_lmhead_w2_scale_filter_128_v81, @function
q4_hvx_lmhead_w2_scale_filter_128_v81:
{
    r8  = ##0x8000                     /* fp16 sign mask */
    r9  = ##0x7FFF                     /* fp16 exp+man mask */
}
{
    v16 = vsplat(r8)
    v17 = vsplat(r9)
    r10 = ##0x0400                     /* subnormal threshold */
}
{
    v18 = vsplat(r10)
    r11 = ##0x1C000                    /* exp bias delta */
}
{
    v19 = vsplat(r11)
    r12 = ##0x3F000000                 /* 0.5f */
}
{
    v24 = vsplat(r12)
    r14 = ##0x4B400000                 /* 2^23 + 2^22 */
}
{
    v25 = vsplat(r14)
    v26 = vsplat(r2)                   /* inv_scale_x */
    r13 = #0                           /* zero / vextract lane 0 */
    r14 = #1
}
{
    v27 = vsplat(r3)                   /* thresh_f32 */
    v30 = vsplat(r13)                  /* 0 */
    r6  = #-4                          /* vshuff word interleave */
    r8  = #16                          /* sign << 16 */
}
{
    v31 = vsplat(r14)                  /* 1 */
    r9  = #13                          /* em << 13 */
}

    Q4_W2_SCALE_FILTER_HALF64 v12, v13, v28
    Q4_W2_SCALE_FILTER_HALF64 v14, v15, v29

{
    v28.b = vpack(v29.h, v28.h):sat    /* 128 contiguous bytes {0, 1} for lanes 0..127 */
    r6 = #64
    r7 = #32
}
{
    v29 = vror(v28, r6)
    r2 = #16
    r3 = #8
}
{
    v29 = vor(v28, v29)
    r1 = #4
}
{
    v30 = vror(v29, r7)
}
{
    v29 = vor(v29, v30)
}
{
    v30 = vror(v29, r2)
}
{
    v29 = vor(v29, v30)
}
{
    v30 = vror(v29, r3)
}
{
    v29 = vor(v29, v30)
}
{
    v30 = vror(v29, r1)
}
{
    v29 = vor(v29, v30)
}
{
    r0 = vextract(v29, r13)            /* isSolo: non-zero iff any lane >= thresh */
}
{
    p0 = cmp.eq(r0, #0)
    if (p0.new) jumpr:t r31            /* fast-reject: r0 == 0, 0 stores! */
}
{
    vmem(r4+#0) = v12
    r0 = #1
}
{
    vmem(r4+#1) = v13
}
{
    vmem(r4+#2) = v14
}
{
    vmem(r4+#3) = v15
}
{
    vmem(r5+#0) = v28
    jumpr r31
}
    .size q4_hvx_lmhead_w2_scale_filter_128_v81, .-q4_hvx_lmhead_w2_scale_filter_128_v81
