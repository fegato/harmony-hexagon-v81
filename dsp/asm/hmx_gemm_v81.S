/* SPDX-License-Identifier: Apache-2.0 */
/* hmx_gemm_v81.S - Raw Hexagon v81 Deep-HMX (:deep) matrix-matrix multiply
 * and HVX croton pack/unpack kernels (26.97 TFLOPS chained K=2048 verified on SM8850!).
 *
 * CRITICAL SM8850 SILICON RULE (hw-gate #25):
 *   wgt_ctrl is 16-bit byte length (max 65,535 B = 32 crotons = K=1024 FP16 per op!).
 *   Single-op K=2048 truncates wgt_ctrl and errors (max_err=64).
 *   q4_hmx_gemm_32xK_hf_v81() chains K=1024 chunks + optional tail before cvt.hf = acc(#2).
 */

    .text

/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32x32_hf_v81(act, act_ctrl, wgt, wgt_ctrl, out, out_ctrl, bias);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32x32_hf_v81
    .type  q4_hmx_gemm_32x32_hf_v81, @function
q4_hmx_gemm_32x32_hf_v81:
{
    activation.hf = mxmem(r0, r1):deep
    weight.hf = mxmem(r2, r3)
}
{
    r6 = #2
    r7 = memw(r29+#0)
}
{
    bias = mxmem2(r7)
}
{
    cvt.hf = acc(r6)
}
{
    mxmem(r4, r5) = cvt
}
{
    jumpr r31
}
    .size q4_hmx_gemm_32x32_hf_v81, .-q4_hmx_gemm_32x32_hf_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32xK_hf_v81(act, wgt, out, bias, k_dim);
 *   Chains K=1024 (64 KiB, wgt_ctrl=0xFFFF) :deep MAC chunks in hardware loop0.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32xK_hf_v81
    .type  q4_hmx_gemm_32xK_hf_v81, @function
q4_hmx_gemm_32xK_hf_v81:
{
    r5 = lsr(r4, #5)
    p0 = cmp.gtu(r4, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r6 = lsr(r5, #5)
    r7 = and(r5, #31)
    mxclracc.hf
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jump:nt .Lhmx_tail
    r8 = ##0x0001007C
}
{
    r9  = ##0x0000FFFF
    r10 = #1
}
{
    r10 = asl(r10, #16)
    loop0(.Lhmx_k1024_loop, r6)
}
    .falign
.Lhmx_k1024_loop:
{
    activation.hf = mxmem(r0, r8):deep
    weight.hf = mxmem(r1, r9)
    r0 = add(r0, r10)
    r1 = add(r1, r10)
}:endloop0
.Lhmx_tail:
{
    p0 = cmp.gtu(r7, #0)
    if (!p0.new) jump:nt .Lhmx_cvt
    r10 = asl(r7, #11)
}
{
    r8 = or(r10, #0x7C)
    r9 = add(r10, #-1)
}
{
    activation.hf = mxmem(r0, r8):deep
    weight.hf = mxmem(r1, r9)
}
.Lhmx_cvt:
{
    r6 = #2
    r5 = #0
    bias = mxmem2(r3)
}
{
    cvt.hf = acc(r6)
}
{
    mxmem(r2, r5) = cvt
}
{
    jumpr r31
}
    .size q4_hmx_gemm_32xK_hf_v81, .-q4_hmx_gemm_32xK_hf_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32xK_hf_nop_v81(act, wgt, out, bias, k_dim);
 *   Conservative NOP-padded variant for Q4_STEP_FLAG_NOP_PERTURB hazard checking (#23 3d).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32xK_hf_nop_v81
    .type  q4_hmx_gemm_32xK_hf_nop_v81, @function
q4_hmx_gemm_32xK_hf_nop_v81:
{
    r5 = lsr(r4, #5)
    p0 = cmp.gtu(r4, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r6 = lsr(r5, #5)
    r7 = and(r5, #31)
    mxclracc.hf
}
{
    nop
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jump:nt .Lhmx_nop_tail
    r8 = ##0x0001007C
}
{
    r9  = ##0x0000FFFF
    r10 = #1
}
{
    r10 = asl(r10, #16)
    loop0(.Lhmx_nop_loop, r6)
}
    .falign
.Lhmx_nop_loop:
{
    activation.hf = mxmem(r0, r8):deep
    weight.hf = mxmem(r1, r9)
}
{
    nop
}
{
    r0 = add(r0, r10)
    r1 = add(r1, r10)
}:endloop0
.Lhmx_nop_tail:
{
    p0 = cmp.gtu(r7, #0)
    if (!p0.new) jump:nt .Lhmx_nop_cvt
    r10 = asl(r7, #11)
}
{
    r8 = or(r10, #0x7C)
    r9 = add(r10, #-1)
}
{
    activation.hf = mxmem(r0, r8):deep
    weight.hf = mxmem(r1, r9)
}
{
    nop
}
.Lhmx_nop_cvt:
{
    r6 = #2
    r5 = #0
    bias = mxmem2(r3)
}
{
    nop
}
{
    cvt.hf = acc(r6)
}
{
    nop
}
{
    mxmem(r2, r5) = cvt
}
{
    jumpr r31
}
    .size q4_hmx_gemm_32xK_hf_nop_v81, .-q4_hmx_gemm_32xK_hf_nop_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_grid_hf_v81(row_tiles, col_tiles, out_tiles, scales_1,
 *                              dims_pack, out_pack);
 *   Pure Deep-HMX FP16 [nr x nc] tile-grid GEMM (each tile [32x32] = 2048 B in VTCM).
 *   r0 = row_tiles (VTCM, 2KB aligned): [nr][nd] crotons (stride = nd * 2048 B)
 *   r1 = col_tiles (VTCM, 2KB aligned): [nc][nd] crotons (stride = nd * 2048 B)
 *   r2 = out_tiles (VTCM, 2KB aligned): tile (r,c) at out_tiles + (r*rs + c*cs)*2048 B
 *   r3 = scales_1  (VTCM, 256B aligned): vtcm->hmx_bias_id (32 x 0x00003C00 + 32 x 0)
 *   r4 = dims_pack: (nr & 0xFF) | ((nc & 0xFF) << 8) | ((nd & 0xFF) << 16)
 *   r5 = out_pack:  (rs & 0xFF) | ((cs & 0xFF) << 8) | ((use_nop & 1) << 16)
 *   Executes Qualcomm v73+/v81 mandatory sequence (NG-ISA-04) on EVERY tile:
 *     mxclracc.hf -> activation.hf:deep + weight.hf -> bias=mxmem2 -> cvt.hf=acc(#2)
 *     -> mxmem=cvt -> pointer-update packet (0 back-to-back HMX hazards, 0 HVX, r0..r15 only!).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_grid_hf_v81
    .type  q4_hmx_gemm_grid_hf_v81, @function
q4_hmx_gemm_grid_hf_v81:
{
    r6  = and(r4, #0xFF)             /* nr */
    r15 = extractu(r4, #8, #8)       /* nc */
    r10 = extractu(r4, #8, #16)      /* nd */
}
{
    p0  = cmp.gtu(r6, #0)
    p1  = cmp.gtu(r15, #0)
    p2  = cmp.gtu(r10, #0)
    r13 = and(r5, #0xFF)             /* out_rs_tiles */
}
{
    p0  = and(p0, p1)
    r14 = extractu(r5, #8, #8)       /* out_cs_tiles */
}
{
    p0  = and(p0, p2)
    if (!p0.new) jumpr:nt r31
}
{
    p3  = tstbit(r5, #16)            /* use_nop */
    r13 = asl(r13, #11)              /* out_rs_bytes */
    p1  = cmp.eq(r10, #64)           /* K=2048 -> 2x32-croton (64 KiB) bursts! */
}
{
    r14 = asl(r14, #11)              /* out_cs_bytes */
    if (p1) jump:nt .Lhmx_grid64
    r10 = asl(r10, #11)              /* dot_bytes = nd * 2048 (nd <= 32) */
}
{
    r8  = or(r10, #0x7C)             /* act_ctrl = (nd << 11) | 0x7C */
    r9  = add(r10, #-1)              /* wgt_ctrl = (nd << 11) - 1 */
    r4  = #2                         /* cvt_ctrl = 2 (signed linear + clear acc) */
    r5  = #0                         /* out_ctrl = 0 */
}
{
    if (p3) jump:nt .Lhmx_grid_nop
}
{
    loop1(.Lhmx_grid_outer, r6)
}
    .falign
.Lhmx_grid_outer:
{
    r11 = r1
    r12 = r2
    loop0(.Lhmx_grid_inner, r15)
}
    .falign
.Lhmx_grid_inner:
{
    mxclracc.hf
}
{
    activation.hf = mxmem(r0, r8):deep
    weight.hf     = mxmem(r11, r9)
}
{
    bias = mxmem2(r3)
}
{
    cvt.hf = acc(r4)
}
{
    mxmem(r12, r5) = cvt
}
{
    r11 = add(r11, r10)
    r12 = add(r12, r14)
}:endloop0
{
    r0 = add(r0, r10)
    r2 = add(r2, r13)
}:endloop1
{
    jumpr r31
}
    .falign
.Lhmx_grid_nop:
{
    loop1(.Lhmx_grid_nop_outer, r6)
}
    .falign
.Lhmx_grid_nop_outer:
{
    r11 = r1
    r12 = r2
    loop0(.Lhmx_grid_nop_inner, r15)
}
    .falign
.Lhmx_grid_nop_inner:
{
    mxclracc.hf
}
{
    nop
}
{
    activation.hf = mxmem(r0, r8):deep
    weight.hf     = mxmem(r11, r9)
}
{
    nop
}
{
    bias = mxmem2(r3)
}
{
    nop
}
{
    cvt.hf = acc(r4)
}
{
    nop
}
{
    mxmem(r12, r5) = cvt
}
{
    r11 = add(r11, r10)
    r12 = add(r12, r14)
}:endloop0
{
    r0 = add(r0, r10)
    r2 = add(r2, r13)
}:endloop1
{
    jumpr r31
}
    .falign
.Lhmx_grid64:
{
    r8  = ##0x0001007C               /* 32 crotons (64 KiB) act_ctrl */
    r7  = #1
}
{
    r9  = ##0x0000FFFF               /* 32 crotons (64 KiB) wgt_ctrl */
    r7  = asl(r7, #16)               /* 65536 = half of K=2048 (32 crotons) */
}
{
    r4  = #2
    r5  = #0
    if (p3) jump:nt .Lhmx_grid64_nop
}
{
    loop1(.Lhmx_grid64_outer, r6)
}
    .falign
.Lhmx_grid64_outer:
{
    r11 = r1
    r12 = r2
    r6  = add(r0, r7)                /* act + 64 KiB */
    loop0(.Lhmx_grid64_inner, r15)
}
    .falign
.Lhmx_grid64_inner:
{
    mxclracc.hf
    r10 = add(r11, r7)               /* wgt + 64 KiB */
}
{
    activation.hf = mxmem(r0, r8):deep
    weight.hf     = mxmem(r11, r9)
}
{
    activation.hf = mxmem(r6, r8):deep
    weight.hf     = mxmem(r10, r9)
}
{
    bias = mxmem2(r3)
}
{
    cvt.hf = acc(r4)
}
{
    mxmem(r12, r5) = cvt
}
{
    r11 = add(r10, r7)               /* wgt + 128 KiB */
    r12 = add(r12, r14)
}:endloop0
{
    r0  = add(r6, r7)                /* act + 128 KiB */
    r2  = add(r2, r13)
}:endloop1
{
    jumpr r31
}
    .falign
.Lhmx_grid64_nop:
{
    loop1(.Lhmx_grid64_nop_outer, r6)
}
    .falign
.Lhmx_grid64_nop_outer:
{
    r11 = r1
    r12 = r2
    r6  = add(r0, r7)
    loop0(.Lhmx_grid64_nop_inner, r15)
}
    .falign
.Lhmx_grid64_nop_inner:
{
    mxclracc.hf
    r10 = add(r11, r7)
}
{
    nop
}
{
    activation.hf = mxmem(r0, r8):deep
    weight.hf     = mxmem(r11, r9)
}
{
    nop
}
{
    activation.hf = mxmem(r6, r8):deep
    weight.hf     = mxmem(r10, r9)
}
{
    nop
}
{
    bias = mxmem2(r3)
}
{
    nop
}
{
    cvt.hf = acc(r4)
}
{
    nop
}
{
    mxmem(r12, r5) = cvt
}
{
    r11 = add(r10, r7)
    r12 = add(r12, r14)
}:endloop0
{
    r0  = add(r6, r7)
    r2  = add(r2, r13)
}:endloop1
{
    jumpr r31
}
    .size q4_hmx_gemm_grid_hf_v81, .-q4_hmx_gemm_grid_hf_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_pack_row_32xK_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm, uint32_t k_dim);
 *   Packs [32 x K] FP16 (K mult 64) into K/32 sequential 2KB HMX crotons.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_pack_row_32xK_hf_v81
    .type  q4_hmx_pack_row_32xK_hf_v81, @function
q4_hmx_pack_row_32xK_hf_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    if (!p0.new) jumpr:nt r31
}
{
    r4  = asl(r2, #1)
    r11 = asl(r2, #2)
    r5  = #16
    r6  = #-2
}
{
    r7 = #2048
    loop1(.Lpack_row_outer, r5)
}
    .falign
.Lpack_row_outer:
{
    r8  = r0
    r9  = add(r0, r4)
    r10 = r1
    loop0(.Lpack_row_inner, r3)
}
    .falign
.Lpack_row_inner:
{
    v0 = vmem(r8++#1)
}
{
    v1.cur = vmem(r9++#1)
    v3:2 = vshuff(v1, v0, r6)
}
{
    vmem(r10+#0) = v2
    r10 = add(r10, r7)
}
{
    vmem(r10+#0) = v3
    r10 = add(r10, r7)
}:endloop0
{
    r0 = add(r0, r11)
    r1 = add(r1, #128)
}:endloop1
{
    jumpr r31
}
    .size q4_hmx_pack_row_32xK_hf_v81, .-q4_hmx_pack_row_32xK_hf_v81

/* ---------------------------------------------------------------------------
 * Wave-9 Pillar 2: Multi-thread sliceable act_crot packer (8T/6T parallel!).
 * void q4_hmx_pack_row_32xK_hf_pairs_v81(const uint16_t *src_rp0,
 *                                        void *dst_rp0,
 *                                        uint32_t k_dim,
 *                                        uint32_t n_row_pairs);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_pack_row_32xK_hf_pairs_v81
    .type  q4_hmx_pack_row_32xK_hf_pairs_v81, @function
q4_hmx_pack_row_32xK_hf_pairs_v81:
{
    p0 = cmp.gtu(r2, #63)
    p1 = cmp.gtu(r3, #0)
    r5 = lsr(r2, #6)
}
{
    p0 = and(p0, p1)
    if (!p0.new) jumpr:nt r31
}
{
    r4  = asl(r2, #1)
    r11 = asl(r2, #2)
    r6  = #-2
    r7  = #2048
}
{
    loop1(.Lpack_rowp_outer, r3)
}
    .falign
.Lpack_rowp_outer:
{
    r8  = r0
    r9  = add(r0, r4)
    r10 = r1
    loop0(.Lpack_rowp_inner, r5)
}
    .falign
.Lpack_rowp_inner:
{
    v0 = vmem(r8++#1)
}
{
    v1.cur = vmem(r9++#1)
    v3:2 = vshuff(v1, v0, r6)
}
{
    vmem(r10+#0) = v2
    r10 = add(r10, r7)
}
{
    vmem(r10+#0) = v3
    r10 = add(r10, r7)
}:endloop0
{
    r0 = add(r0, r11)
    r1 = add(r1, #128)
}:endloop1
{
    jumpr r31
}
    .size q4_hmx_pack_row_32xK_hf_pairs_v81, .-q4_hmx_pack_row_32xK_hf_pairs_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_pack_col_Kx64_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm,
 *                                  uint32_t k_dim, uint32_t src_stride_elems);
 *   r0 = src_rowmajor [K x 64] FP16 (128B aligned), K mult 32
 *   r1 = dst_vtcm (2048B aligned): receives left [K x 32] crotons at dst_vtcm + 0,
 *        right [K x 32] crotons at dst_vtcm + K*64 bytes!
 *   r2 = k_dim (mult 32), r3 = src_stride_elems (mult 64)
 *   Single tight hardware loop0 of K/2 row pairs using vshuff(v1, v0, #-2)!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_pack_col_Kx64_hf_v81
    .type  q4_hmx_pack_col_Kx64_hf_v81, @function
q4_hmx_pack_col_Kx64_hf_v81:
{
    r4 = lsr(r2, #1)           /* n_pairs = K / 2 */
    p0 = cmp.gtu(r2, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r5 = asl(r2, #6)           /* right_off = K * 64 bytes (= K * 32 * 2) */
    r6 = asl(r3, #1)           /* src row stride bytes */
    r7 = #-2
}
{
    r8 = add(r1, r5)           /* dst_right cursor */
    r9 = add(r0, r6)           /* src odd row cursor */
    r10 = asl(r3, #2)          /* two-row stride bytes */
}
{
    loop0(.Lpack_col_loop, r4)
}
    .falign
.Lpack_col_loop:
{
    v0 = vmem(r0+#0)
    r0 = add(r0, r10)
}
{
    v1.cur = vmem(r9+#0)
    v3:2 = vshuff(v1, v0, r7)
    r9 = add(r9, r10)
}
{
    vmem(r1++#1) = v2
}
{
    vmem(r8++#1) = v3
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_pack_col_Kx64_hf_v81, .-q4_hmx_pack_col_Kx64_hf_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_unpack_out_32x64_hf_v81(const void *src_vtcm_2crotons,
 *                                     uint16_t *dst_rowmajor,
 *                                     uint32_t dst_stride_elems);
 *   Single HVX vdeal(vRight, vLeft, #-2) — 5x faster than qhl_hmx Benes!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_unpack_out_32x64_hf_v81
    .type  q4_hmx_unpack_out_32x64_hf_v81, @function
q4_hmx_unpack_out_32x64_hf_v81:
{
    r3 = add(r0, #2048)
    r4 = asl(r2, #1)
    r5 = #16
    r6 = #-2
}
{
    loop0(.Lunpack_64_loop, r5)
}
    .falign
.Lunpack_64_loop:
{
    v0 = vmem(r0++#1)
}
{
    v1.cur = vmem(r3++#1)
    v3:2 = vdeal(v1, v0, r6)
}
{
    vmem(r1+#0) = v2
    r1 = add(r1, r4)
}
{
    vmem(r1+#0) = v3
    r1 = add(r1, r4)
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_unpack_out_32x64_hf_v81, .-q4_hmx_unpack_out_32x64_hf_v81


/* ===========================================================================
 * Arm 5: Deep-HMX INT8 (W8A16 / U8xS8, :2x1) GEMM + HVX zero-scatter packers
 * Verified 0/1024 bit-exact on Hexagon v81 ISA simulator (SSR.XE2 = bit 26):
 *   act croton (2048 B per K=32): u16[(r>>1)*64 + k*2 + (r&1)]
 *     - W8A16 mode: a_u16 = clamp(round(x/sx), -32767, 32767) + 32768 in [1..65535]
 *     - U8xS8 mode: a_u16 = (uint16_t)(max(1, x_i8 + 128)) << 8
 *   wgt croton (1024 B per K=32, non-:deep weight.b): s8[(k>>2)*128 + c*4 + (k&3)]
 *   bias block (256 B, loaded via bias = mxmem2):
 *     - bw[0..31]  = 0x4000u - (p_c << 10)   [exact FP16 2^(1-p_c) per column]
 *     - bw[32..63] = (32768 << p_c) + half_ulp - (sum_w[c] << 7)
 *   out croton (2048 B): u16[(r>>1)*64 + c*2 + (r&1)] (same as FP16 croton!)
 * =========================================================================== */

/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32xK_w8a16_v81(act_vtcm, wgt_vtcm, out_vtcm, bias_256b, k_dim);
 *   Chains K=1024 chunks (act += 64 KiB, wgt += 32 KiB, wgt_ctrl=0x7FFF) + tail.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32xK_w8a16_v81
    .type  q4_hmx_gemm_32xK_w8a16_v81, @function
q4_hmx_gemm_32xK_w8a16_v81:
{
    r5 = lsr(r4, #5)            /* n_tiles = K / 32 */
    p0 = cmp.gtu(r4, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r6 = lsr(r5, #5)            /* n_chunks = n_tiles / 32 (K=1024 each) */
    r7 = and(r5, #31)           /* tail_tiles */
    mxclracc
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jump:nt .Lhmx_i8_tail
    r8 = ##0x0001007C
}
{
    r9  = ##0x00007FFF
    r10 = ##0x00010000          /* act stride = 64 KiB */
}
{
    r11 = ##0x00008000          /* wgt stride = 32 KiB */
    loop0(.Lhmx_i8_k1024_loop, r6)
}
    .falign
.Lhmx_i8_k1024_loop:
{
    activation.ub = mxmem(r0, r8):deep
    weight.b = mxmem(r1, r9)
    r0 = add(r0, r10)
    r1 = add(r1, r11)
}:endloop0
.Lhmx_i8_tail:
{
    p0 = cmp.gtu(r7, #0)
    if (!p0.new) jump:nt .Lhmx_i8_cvt
    r10 = asl(r7, #11)          /* act tail bytes = tail_tiles * 2048 */
    r11 = asl(r7, #10)          /* wgt tail bytes = tail_tiles * 1024 */
}
{
    r8 = or(r10, #0x7C)
    r9 = add(r11, #-1)
}
{
    activation.ub = mxmem(r0, r8):deep
    weight.b = mxmem(r1, r9)
}
.Lhmx_i8_cvt:
{
    r6 = #0
    bias = mxmem2(r3)
}
{
    cvt.uh = acc(r6):2x1
}
{
    mxmem(r2, r6) = cvt
}
{
    jumpr r31
}
    .size q4_hmx_gemm_32xK_w8a16_v81, .-q4_hmx_gemm_32xK_w8a16_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32x32_u8s8_deep_v81(act_2k, wgt_2k, out_2k, bias_256b);
 *   Dual-:deep (activation.ub:deep + weight.b:deep) single-croton probe kernel.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32x32_u8s8_deep_v81
    .type  q4_hmx_gemm_32x32_u8s8_deep_v81, @function
q4_hmx_gemm_32x32_u8s8_deep_v81:
{
    r4 = #0x87C
    r5 = #0x7FF
    mxclracc
}
{
    activation.ub = mxmem(r0, r4):deep
    weight.b = mxmem(r1, r5):deep
}
{
    r6 = #0
    bias = mxmem2(r3)
}
{
    cvt.uh = acc(r6):2x1
}
{
    mxmem(r2, r6) = cvt
}
{
    jumpr r31
}
    .size q4_hmx_gemm_32x32_u8s8_deep_v81, .-q4_hmx_gemm_32x32_u8s8_deep_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32x64_g64_dual_v81(act_ng4k, wgt_ng4k, out_ng4k, bias_ng512, n_groups);
 *   Executes n_groups consecutive G=64 dual-half ([32x64] x [64x64] -> [32x64])
 *   HMX multiplies with mxswapacc overlapping left drain with right MAC!
 *   Per group g: act=4096 B, wgt_L=2048 B + wgt_R=2048 B, out_L=2048 B + out_R=2048 B,
 *   bias_L=256 B + bias_R=256 B.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32x64_g64_dual_v81
    .type  q4_hmx_gemm_32x64_g64_dual_v81, @function
q4_hmx_gemm_32x64_g64_dual_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    r5 = #0x107C                /* act_ctrl: 4096 B (2 crotons = K=64) | 0x7C */
    r6 = #0x07FF                /* wgt_ctrl: 2048 B - 1 (2 x 1024 B = K=64) */
}
{
    r7  = #0
    r11 = #2048
    r12 = #4096
    loop0(.Lhmx_g64_dual_loop, r4)
}
    .falign
.Lhmx_g64_dual_loop:
{
    r8  = add(r1, r11)          /* wgt_R */
    r9  = add(r2, r11)          /* out_R */
    mxclracc
}
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r1, r6)
    r10 = add(r3, #256)         /* bias_R */
}
{
    bias = mxmem2(r3)
}
{
    cvt.uh = acc(r7):2x1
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
    cvt.uh = acc(r7):2x1
}
{
    mxmem(r9, r7) = cvt
    r2 = add(r2, r12)
    r3 = add(r3, #512)
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_gemm_32x64_g64_dual_v81, .-q4_hmx_gemm_32x64_g64_dual_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32x64_g64_dual_nop_v81(...);
 *   NOP-padded variant for Q4_STEP_FLAG_NOP_PERTURB hazard checking (#23 3d).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32x64_g64_dual_nop_v81
    .type  q4_hmx_gemm_32x64_g64_dual_nop_v81, @function
q4_hmx_gemm_32x64_g64_dual_nop_v81:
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
    loop0(.Lhmx_g64_dual_nop_loop, r4)
}
    .falign
.Lhmx_g64_dual_nop_loop:
{
    r8  = add(r1, r11)
    r9  = add(r2, r11)
    mxclracc
}
{
    nop
}
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r1, r6)
    r10 = add(r3, #256)
}
{
    nop
}
{
    bias = mxmem2(r3)
}
{
    nop
}
{
    cvt.uh = acc(r7):2x1
}
{
    nop
}
{
    mxmem(r2, r7) = cvt
}
{
    nop
}
{
    mxclracc
}
{
    nop
}
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r8, r6)
}
{
    nop
}
{
    bias = mxmem2(r10)
}
{
    nop
}
{
    cvt.uh = acc(r7):2x1
}
{
    nop
}
{
    mxmem(r9, r7) = cvt
}
{
    r0 = add(r0, r12)
    r1 = add(r1, r12)
    r2 = add(r2, r12)
    r3 = add(r3, #512)
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_gemm_32x64_g64_dual_nop_v81, .-q4_hmx_gemm_32x64_g64_dual_nop_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_u8_to_sym_s8_v81(int8_t *dst_128b, const uint8_t *src_128b,
 *                              int32_t bias_c, uint32_t n_vecs);
 *   Computes dst[i] = (int8_t)(2 * (int)src[i] - bias_c) for n_vecs * 128 bytes.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_u8_to_sym_s8_v81
    .type  q4_hvx_u8_to_sym_s8_v81, @function
q4_hvx_u8_to_sym_s8_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r2 = vsplatb(r2)
}
{
    v1 = vsplat(r2)
    loop0(.Lu8_sym_loop, r3)
}
    .falign
.Lu8_sym_loop:
{
    v0 = vmem(r1++#1)
}
{
    v0.b = vadd(v0.b, v0.b)
}
{
    v0.b = vsub(v0.b, v1.b)
}
{
    vmem(r0++#1) = v0
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_u8_to_sym_s8_v81, .-q4_hvx_u8_to_sym_s8_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_pack_wgt_32x64_s8_v81(const int8_t *src_32x64_128b,
 *                                   void *dst_2k_128b,
 *                                   int32_t *sum_32_128b,
 *                                   uint32_t *l1_32_128b);
 *   Zero-scatter 4-stage vdeal(#-4) transpose of [32 rows x 16 u32] -> [16 k4 x 32 cols]
 *   (exact HMX weight.b croton layout for K=64 = 2 x 1024 B!), fused with exact
 *   per-column signed sum_w[0..31] and unsigned l1_w[0..31] (exact for -128 -> +128!).
 *   Zero stack spills, zero vscatter, zero vextract!
 * --------------------------------------------------------------------------- */
.macro Q4_HMX_ACC_COL_STATS vsrc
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

.macro Q4_HMX_PACK_TRANSPOSE_32X64
    /* Stage 1: pair on p0 (stride 1, in-place) */
{ v1:0   = vdeal(v1,  v0,  r4) }
{ v3:2   = vdeal(v3,  v2,  r4) }
{ v5:4   = vdeal(v5,  v4,  r4) }
{ v7:6   = vdeal(v7,  v6,  r4) }
{ v9:8   = vdeal(v9,  v8,  r4) }
{ v11:10 = vdeal(v11, v10, r4) }
{ v13:12 = vdeal(v13, v12, r4) }
{ v15:14 = vdeal(v15, v14, r4) }
    /* Stage 2: pair on p1 (stride 2 -> v16..v31 with bits 0,1 swapped) */
{ v17:16 = vdeal(v2,  v0,  r4) }
{ v19:18 = vdeal(v3,  v1,  r4) }
{ v21:20 = vdeal(v6,  v4,  r4) }
{ v23:22 = vdeal(v7,  v5,  r4) }
{ v25:24 = vdeal(v10, v8,  r4) }
{ v27:26 = vdeal(v11, v9,  r4) }
{ v29:28 = vdeal(v14, v12, r4) }
{ v31:30 = vdeal(v15, v13, r4) }
    /* Stage 3: pair on p2 (stride 4 -> v0..v15) */
{ v1:0   = vdeal(v20, v16, r4) }
{ v3:2   = vdeal(v22, v18, r4) }
{ v5:4   = vdeal(v21, v17, r4) }
{ v7:6   = vdeal(v23, v19, r4) }
{ v9:8   = vdeal(v28, v24, r4) }
{ v11:10 = vdeal(v30, v26, r4) }
{ v13:12 = vdeal(v29, v25, r4) }
{ v15:14 = vdeal(v31, v27, r4) }
    /* Stage 4: pair on p3 (stride 8 -> v16..v31: k4 = (0,8),(1,9),(2,10),(3,11),(4,12),(5,13),(6,14),(7,15)) */
{ v17:16 = vdeal(v8,  v0,  r4) }
{ v19:18 = vdeal(v10, v2,  r4) }
{ v21:20 = vdeal(v12, v4,  r4) }
{ v23:22 = vdeal(v14, v6,  r4) }
{ v25:24 = vdeal(v9,  v1,  r4) }
{ v27:26 = vdeal(v11, v3,  r4) }
{ v29:28 = vdeal(v13, v5,  r4) }
{ v31:30 = vdeal(v15, v7,  r4) }
    /* Zero v0 (sum_w), v1 (l1_w), v2 (const 0), splat v4 = 0x01010101 */
{
    v0 = vxor(v0, v0)
    v1 = vxor(v1, v1)
}
{
    v2 = vxor(v2, v2)
    v4 = vsplat(r5)
}
    /* Store 16 transposed 128B vectors in k4=0..15 order + fuse exact sum_w & l1_w */
    Q4_HMX_ACC_COL_STATS v16
    Q4_HMX_ACC_COL_STATS v18
    Q4_HMX_ACC_COL_STATS v20
    Q4_HMX_ACC_COL_STATS v22
    Q4_HMX_ACC_COL_STATS v24
    Q4_HMX_ACC_COL_STATS v26
    Q4_HMX_ACC_COL_STATS v28
    Q4_HMX_ACC_COL_STATS v30
    Q4_HMX_ACC_COL_STATS v17
    Q4_HMX_ACC_COL_STATS v19
    Q4_HMX_ACC_COL_STATS v21
    Q4_HMX_ACC_COL_STATS v23
    Q4_HMX_ACC_COL_STATS v25
    Q4_HMX_ACC_COL_STATS v27
    Q4_HMX_ACC_COL_STATS v29
    Q4_HMX_ACC_COL_STATS v31
{
    vmem(r2+#0) = v0
}
{
    vmem(r3+#0) = v1
}
.endm

    .p2align 5
    .globl q4_hmx_pack_wgt_32x64_s8_v81
    .type  q4_hmx_pack_wgt_32x64_s8_v81, @function
q4_hmx_pack_wgt_32x64_s8_v81:
{
    r4 = #-4
    r5 = ##0x01010101
    v0 = vmem(r0++#1)
}
{ v1  = vmem(r0++#1) }
{ v2  = vmem(r0++#1) }
{ v3  = vmem(r0++#1) }
{ v4  = vmem(r0++#1) }
{ v5  = vmem(r0++#1) }
{ v6  = vmem(r0++#1) }
{ v7  = vmem(r0++#1) }
{ v8  = vmem(r0++#1) }
{ v9  = vmem(r0++#1) }
{ v10 = vmem(r0++#1) }
{ v11 = vmem(r0++#1) }
{ v12 = vmem(r0++#1) }
{ v13 = vmem(r0++#1) }
{ v14 = vmem(r0++#1) }
{ v15 = vmem(r0++#1) }
    Q4_HMX_PACK_TRANSPOSE_32X64
{
    jumpr r31
}
    .size q4_hmx_pack_wgt_32x64_s8_v81, .-q4_hmx_pack_wgt_32x64_s8_v81

/* ---------------------------------------------------------------------------
 * void q4_hmx_pack_wgt_32x64_s8_strided_v81(const int8_t *src_r0_c0_64b,
 *                                           uint32_t row_stride_bytes_128b,
 *                                           void *dst_2k_128b,
 *                                           int32_t *sum_32_128b,
 *                                           uint32_t *l1_32_128b);
 *   Direct strided TILE32 Q8_G64 [32 rows x 64B] -> HMX weight.b croton
 *   (zero memcpy(64), zero intermediate DDR w_blk scratch!).
 *   Handles both lo64 (bit6==0) and hi64 (bit6==1) strictly inside 128B aligned rows.
 * --------------------------------------------------------------------------- */
.macro Q4_HMX_LD_PAIR_LO64 vdst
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
    \vdst = valign(v17, v16, r6)
}
.endm

.macro Q4_HMX_LD_PAIR_HI64 vdst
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
    \vdst = valign(v17, v16, r6)
}
.endm

    .p2align 5
    .globl q4_hmx_pack_wgt_32x64_s8_strided_v81
    .type  q4_hmx_pack_wgt_32x64_s8_strided_v81, @function
q4_hmx_pack_wgt_32x64_s8_strided_v81:
{
    p0 = tstbit(r0, #6)
    r8 = clrbit(r0, #6)
    r10 = add(r1, r1)
}
{
    r9 = add(r8, r1)
    r1 = r2
    r2 = r3
    r3 = r4
}
{
    r4 = #-4
    r5 = ##0x01010101
    r6 = #64
}
{
    if (p0) jump .Lhmx_str_hi64
}
    Q4_HMX_LD_PAIR_LO64 v0
    Q4_HMX_LD_PAIR_LO64 v1
    Q4_HMX_LD_PAIR_LO64 v2
    Q4_HMX_LD_PAIR_LO64 v3
    Q4_HMX_LD_PAIR_LO64 v4
    Q4_HMX_LD_PAIR_LO64 v5
    Q4_HMX_LD_PAIR_LO64 v6
    Q4_HMX_LD_PAIR_LO64 v7
    Q4_HMX_LD_PAIR_LO64 v8
    Q4_HMX_LD_PAIR_LO64 v9
    Q4_HMX_LD_PAIR_LO64 v10
    Q4_HMX_LD_PAIR_LO64 v11
    Q4_HMX_LD_PAIR_LO64 v12
    Q4_HMX_LD_PAIR_LO64 v13
    Q4_HMX_LD_PAIR_LO64 v14
    Q4_HMX_LD_PAIR_LO64 v15
{
    jump .Lhmx_str_xpose
}
.Lhmx_str_hi64:
    Q4_HMX_LD_PAIR_HI64 v0
    Q4_HMX_LD_PAIR_HI64 v1
    Q4_HMX_LD_PAIR_HI64 v2
    Q4_HMX_LD_PAIR_HI64 v3
    Q4_HMX_LD_PAIR_HI64 v4
    Q4_HMX_LD_PAIR_HI64 v5
    Q4_HMX_LD_PAIR_HI64 v6
    Q4_HMX_LD_PAIR_HI64 v7
    Q4_HMX_LD_PAIR_HI64 v8
    Q4_HMX_LD_PAIR_HI64 v9
    Q4_HMX_LD_PAIR_HI64 v10
    Q4_HMX_LD_PAIR_HI64 v11
    Q4_HMX_LD_PAIR_HI64 v12
    Q4_HMX_LD_PAIR_HI64 v13
    Q4_HMX_LD_PAIR_HI64 v14
    Q4_HMX_LD_PAIR_HI64 v15
.Lhmx_str_xpose:
    Q4_HMX_PACK_TRANSPOSE_32X64
{
    jumpr r31
}
    .size q4_hmx_pack_wgt_32x64_s8_strided_v81, .-q4_hmx_pack_wgt_32x64_s8_strided_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_epilogue_rowpair_f32_v81(const uint16_t *out_g0_rp_left,
 *                                      const float *sc_w_g0_64,
 *                                      const float *sx_a_ng,
 *                                      const float *sx_b_ng,
 *                                      uint32_t ng_and_acc_flag,
 *                                      float *y_a_64,
 *                                      float *y_b_64_or_null);
 *   B2 software-pipelined 14-packet/group HVX v81 epilogue (down from 28 pkts/grp).
 *   Computes 0-ULP exact (float)((int32_t)u16 - 32768) via integer vsub.w + V6_vconv_sf_w
 *   (no Sterbenz unnormalized qf32 cancellation!) and normalized .sf * .sf vmpy,
 *   accumulating mixed acc.qf32 += prod.sf (NG-ISA-11 safe) and normalizing all qf32 regs
 *   to .sf before every conditional branch (--strict-qf32-phi clean).
 *   0 B stack frame, 0 inner spills, 0 banned IEEE ops.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_epilogue_rowpair_f32_v81
    .type  q4_hmx_epilogue_rowpair_f32_v81, @function
q4_hmx_epilogue_rowpair_f32_v81:
{
    r9 = memw(r29+#0)           /* y_b_64 (may be NULL) — loaded BEFORE loop0 */
    r10 = clrbit(r4, #31)       /* n_groups */
    p0 = tstbit(r4, #31)        /* accumulate? */
}
{
    p1 = cmp.gtu(r10, #0)
    if (!p1.new) jumpr:nt r31
    p2 = cmp.gtu(r9, #0)        /* have y_b? */
    r6 = #-2                    /* vdeal ctrl (r6 in r0..r7!) */
}
{
    r7 = #-4                    /* vshuff ctrl (r7 in r0..r7!) */
    r11 = ##32768               /* int32 zero-point 32768 (ext imm = 2 scalar slots) */
    r8 = add(r0, #2048)         /* out_g0_rp_right */
}
{
    r13 = #4096                 /* byte stride between groups */
    v28 = vsplat(r11)           /* int32(32768) */
    v24 = vxor(v24, v24)        /* qf32 zero accumulators (converted once after loop!) */
    v0 = vmem(r0+#0)            /* group 0 left */
}
{
    v25 = vxor(v25, v25)
    v26 = vxor(v26, v26)
    v1 = vmem(r8+#0)            /* group 0 right */
    r0 = add(r0, r13)
}
{
    v27 = vxor(v27, v27)
    v14 = vxor(v14, v14)        /* carry-in 0.0f for first iter v26/v27 add */
    v15 = vxor(v15, v15)
    r8 = add(r8, r13)
}
{
    v3:2 = vdeal(v1, v0, r6)    /* group 0 row_a, row_b u16 */
    v16 = vmem(r1++#1)          /* group 0 sc_w[0..31] */
    r11 = memw(r2++#4)          /* group 0 sx_a */
}
{
    v5:4.uw = vzxt(v2.uh)
    v17 = vmem(r1++#1)          /* group 0 sc_w[32..63] */
    r12 = memw(r3++#4)          /* group 0 sx_b */
}
{
    v5:4 = vshuff(v5, v4, r7)
    v18 = vsplat(r11)
    v19 = vsplat(r12)
}
{
    v7:6.uw = vzxt(v3.uh)
    v4.w = vsub(v4.w, v28.w)    /* exact signed int32 (u16 - 32768) */
    v5.w = vsub(v5.w, v28.w)
}
{
    v7:6 = vshuff(v7, v6, r7)
    r10 = add(r10, #-1)
}
{
    v6.w = vsub(v6.w, v28.w)
    v7.w = vsub(v7.w, v28.w)
    v4.sf = v4.w                /* 0-ULP exact IEEE-754 normalized .sf */
    v5.sf = v5.w
}
{
    v6.sf = v6.w
    v7.sf = v7.w
    p3 = cmp.gtu(r10, #0)
    if (!p3.new) jump:nt .Lepi_last_grp
}
{
    loop0(.Lepi_g64_loop, r10)
}
    .falign
.Lepi_g64_loop:
{
    v8.qf32 = vmpy(v16.sf, v18.sf)
    v26.qf32 = vadd(v26.qf32, v14.sf) /* finish prev group y_b lo */
    v0 = vmem(r0+#0)            /* next left */
    r0 = add(r0, r13)
}
{
    v9.qf32 = vmpy(v17.sf, v18.sf)
    v8.sf = v8.qf32
    v27.qf32 = vadd(v27.qf32, v15.sf) /* finish prev group y_b hi */
    r11 = memw(r2++#4)          /* next sx_a */
}
{
    v12.qf32 = vmpy(v16.sf, v19.sf)
    v9.sf = v9.qf32
    v1 = vmem(r8+#0)            /* next right */
    r8 = add(r8, r13)
}
{
    v13.qf32 = vmpy(v17.sf, v19.sf)
    v12.sf = v12.qf32
    v16 = vmem(r1++#1)          /* next sc_w[0..31] (v16 consumed in P03) */
    r12 = memw(r3++#4)          /* next sx_b */
}
{
    v10.qf32 = vmpy(v4.sf, v8.sf)
    v13.sf = v13.qf32
    v17 = vmem(r1++#1)          /* next sc_w[32..63] (v17 consumed in P04) */
}
{
    v11.qf32 = vmpy(v5.sf, v9.sf)
    v3:2 = vdeal(v1, v0, r6)    /* next u16 split */
}
{
    v14.qf32 = vmpy(v6.sf, v12.sf)
    v10.sf = v10.qf32
    v11.sf = v11.qf32
}
{
    v15.qf32 = vmpy(v7.sf, v13.sf)
    v5:4.uw = vzxt(v2.uh)       /* next u_a (v4,v5 consumed in P05-P06) */
}
{
    v14.sf = v14.qf32
    v15.sf = v15.qf32
    v7:6.uw = vzxt(v3.uh)       /* next u_b (v6,v7 consumed in P07-P08) */
}
{
    v5:4 = vshuff(v5, v4, r7)
    v18 = vsplat(r11)           /* next sx_a (v18 consumed in P02) */
    v19 = vsplat(r12)           /* next sx_b (v19 consumed in P04) */
}
{
    v7:6 = vshuff(v7, v6, r7)
    v4.w = vsub(v4.w, v28.w)
    v5.w = vsub(v5.w, v28.w)
}
{
    v24.qf32 = vadd(v24.qf32, v10.sf)
    v25.qf32 = vadd(v25.qf32, v11.sf)
    v6.w = vsub(v6.w, v28.w)
    v7.w = vsub(v7.w, v28.w)
}
{
    v4.sf = v4.w
    v5.sf = v5.w
}
{
    v6.sf = v6.w
    v7.sf = v7.w
}:endloop0

.Lepi_last_grp:
{
    v8.qf32 = vmpy(v16.sf, v18.sf)
    v26.qf32 = vadd(v26.qf32, v14.sf) /* finish penultimate group y_b lo (0 if ng==1) */
}
{
    v9.qf32 = vmpy(v17.sf, v18.sf)
    v8.sf = v8.qf32
    v27.qf32 = vadd(v27.qf32, v15.sf) /* finish penultimate group y_b hi (0 if ng==1) */
}
{
    v12.qf32 = vmpy(v16.sf, v19.sf)
    v9.sf = v9.qf32
}
{
    v13.qf32 = vmpy(v17.sf, v19.sf)
    v12.sf = v12.qf32
}
{
    v10.qf32 = vmpy(v4.sf, v8.sf)
    v13.sf = v13.qf32
}
{
    v11.qf32 = vmpy(v5.sf, v9.sf)
    v10.sf = v10.qf32
}
{
    v14.qf32 = vmpy(v6.sf, v12.sf)
    v11.sf = v11.qf32
}
{
    v15.qf32 = vmpy(v7.sf, v13.sf)
    v14.sf = v14.qf32
    v24.qf32 = vadd(v24.qf32, v10.sf)
}
{
    v15.sf = v15.qf32
    v25.qf32 = vadd(v25.qf32, v11.sf)
}
{
    v26.qf32 = vadd(v26.qf32, v14.sf)
    v27.qf32 = vadd(v27.qf32, v15.sf)
}
{
    v24.sf = v24.qf32
    v25.sf = v25.qf32
}
{
    v26.sf = v26.qf32
    v27.sf = v27.qf32
    if (!p0) jump .Lepi_store
}
{
    v0 = vmemu(r5+#0)
}
{
    v1 = vmemu(r5+#1)
    v24.qf32 = vadd(v24.sf, v0.sf)
}
{
    v25.qf32 = vadd(v25.sf, v1.sf)
    v24.sf = v24.qf32
}
{
    v25.sf = v25.qf32
    if (!p2) jump .Lepi_store
}
{
    v2 = vmemu(r9+#0)
}
{
    v3 = vmemu(r9+#1)
    v26.qf32 = vadd(v26.sf, v2.sf)
}
{
    v27.qf32 = vadd(v27.sf, v3.sf)
    v26.sf = v26.qf32
}
{
    v27.sf = v27.qf32
}
.Lepi_store:
{
    vmemu(r5+#0) = v24
}
{
    vmemu(r5+#1) = v25
    if (!p2) jumpr:nt r31
}
{
    vmemu(r9+#0) = v26
}
{
    vmemu(r9+#1) = v27
}
{
    jumpr r31
}
    .size q4_hmx_epilogue_rowpair_f32_v81, .-q4_hmx_epilogue_rowpair_f32_v81

/* ---------------------------------------------------------------------------
 * Arm 21b (ViT ki==0 && !add_res fused bias overwrite — eliminates vis_bias_init!):
 * void q4_hmx_epilogue_rowpair_bias_f32_v81(const uint16_t *out_rp_left [r0],
 *                                           const float *sc_w_64 [r1],
 *                                           const float *sx_a_ptr [r2],
 *                                           const float *sx_b_ptr [r3],
 *                                           const float *bias_64_or_null [r4],
 *                                           float *y_a_64 [r5],
 *                                           float *y_b_64_or_null [sp+0]);
 *   Single-chunk (ng=1) Mode D overwrite + optional fused bias_64 add.
 *   ZERO reads of y_a/y_b! 0 B frame, 0 spills, 0 calls, 0 banned IEEE,
 *   --strict-qf32-phi clean (all .qf32 normalized to .sf before every branch!).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_epilogue_rowpair_bias_f32_v81
    .type  q4_hmx_epilogue_rowpair_bias_f32_v81, @function
q4_hmx_epilogue_rowpair_bias_f32_v81:
{
    r9 = memw(r29+#0)           /* y_b_64_or_null */
    r6 = #-2                    /* vdeal ctrl */
    r7 = #-4                    /* vshuff ctrl */
    r8 = add(r0, #2048)         /* out_rp_right */
}
{
    p0 = cmp.gtu(r4, #0)        /* have bias? */
    p2 = cmp.gtu(r9, #0)        /* have y_b? */
    r11 = ##32768
}
{
    v28 = vsplat(r11)
    v0 = vmem(r0+#0)            /* left u16 */
    r11 = memw(r2+#0)           /* sx_a */
}
{
    v1 = vmem(r8+#0)            /* right u16 */
    r12 = memw(r3+#0)           /* sx_b */
    v18 = vsplat(r11)
}
{
    v3:2 = vdeal(v1, v0, r6)    /* row_a, row_b u16 */
    v16 = vmem(r1+#0)           /* sc_w[0..31] */
    v19 = vsplat(r12)
}
{
    v5:4.uw = vzxt(v2.uh)
    v17 = vmem(r1+#1)           /* sc_w[32..63] */
}
{
    v5:4 = vshuff(v5, v4, r7)
    v8.qf32 = vmpy(v16.sf, v18.sf)
}
{
    v7:6.uw = vzxt(v3.uh)
    v9.qf32 = vmpy(v17.sf, v18.sf)
}
{
    v7:6 = vshuff(v7, v6, r7)
    v12.qf32 = vmpy(v16.sf, v19.sf)
}
{
    v4.w = vsub(v4.w, v28.w)
    v5.w = vsub(v5.w, v28.w)
    v13.qf32 = vmpy(v17.sf, v19.sf)
}
{
    v6.w = vsub(v6.w, v28.w)
    v7.w = vsub(v7.w, v28.w)
    v8.sf = v8.qf32
    v9.sf = v9.qf32
}
{
    v4.sf = v4.w
    v5.sf = v5.w
}
{
    v12.sf = v12.qf32
    v13.sf = v13.qf32
    v24.qf32 = vmpy(v4.sf, v8.sf)
}
{
    v6.sf = v6.w
    v7.sf = v7.w
    v25.qf32 = vmpy(v5.sf, v9.sf)
}
{
    v26.qf32 = vmpy(v6.sf, v12.sf)
    v24.sf = v24.qf32
    v25.sf = v25.qf32
}
{
    v27.qf32 = vmpy(v7.sf, v13.sf)
    v26.sf = v26.qf32
}
{
    v27.sf = v27.qf32
    if (!p0) jump:nt .Lepib_store
}
{
    v0 = vmemu(r4+#0)           /* bias[0..31] */
}
{
    v1 = vmemu(r4+#1)           /* bias[32..63] */
    v24.qf32 = vadd(v24.sf, v0.sf)
}
{
    v25.qf32 = vadd(v25.sf, v1.sf)
    v24.sf = v24.qf32
}
{
    v26.qf32 = vadd(v26.sf, v0.sf)
    v25.sf = v25.qf32
}
{
    v27.qf32 = vadd(v27.sf, v1.sf)
    v26.sf = v26.qf32
}
{
    v27.sf = v27.qf32
}
.Lepib_store:
{
    vmemu(r5+#0) = v24
}
{
    vmemu(r5+#1) = v25
    if (!p2) jumpr:nt r31
}
{
    vmemu(r9+#0) = v26
}
{
    vmemu(r9+#1) = v27
}
{
    jumpr r31
}
    .size q4_hmx_epilogue_rowpair_bias_f32_v81, .-q4_hmx_epilogue_rowpair_bias_f32_v81

/* ---------------------------------------------------------------------------
 * void q4_hmx_fill_i8_bias_v81(uint32_t *dst_256b, const int32_t *sum_w,
 *                              const uint32_t *l1_w, float *sc_eff_32,
 *                              const uint32_t *h32_or_null,
 *                              uint32_t inv_sh_bits);
 *   B2: Branchless 32-lane HVX dynamic right-shift & zero-point bias emitter.
 *   Writes HMX 256B bias pair (dst[0..31]=exp, dst[32..63]=ib) from 128B-aligned
 *   sum_w/l1_w, and optionally converts 32 FP16 scales (h32) non-FTZ -> FP32 * inv_sh * 2^p.
 *   0 B frame, 0 spills, 0 banned IEEE ops.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_fill_i8_bias_v81
    .type  q4_hmx_fill_i8_bias_v81, @function
q4_hmx_fill_i8_bias_v81:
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
    v8 = vxor(v8, v8)           /* 0 */
    v9 = vsplat(r9)             /* 32768 */
    r10 = #16
}
{
    v11.w = vmax(v8.w, v7.w)    /* p = max(0, 17 - clz(mag)) */
    v10 = vsplat(r10)           /* 16 */
    p0 = cmp.gtu(r3, #0)
    p1 = cmp.gtu(r4, #0)
}
{
    v12.w = vsub(v10.w, v11.w)  /* 16 - p */
    v13.w = vasl(v4.w, v11.w)   /* 1 << p */
    v14.w = vasl(v9.w, v11.w)   /* 32768 << p */
    r11 = #10
}
{
    v15.w = vasl(v12.w, r11)    /* exp = (16 - p) << 10 = 0x4000 - (p << 10) */
    v13.w = vasr(v13.w, r8)     /* half_r = (1 << p) >> 1 */
    p2 = and(p0, p1)
    vmem(r0+#0) = v15.new
}
{
    v14.w = vadd(v14.w, v13.w)  /* (32768 << p) + half_r */
}
{
    v14.w = vsub(v14.w, v6.w)   /* ib = (32768 << p) + half_r - (sum_w << 7) */
    vmem(r0+#1) = v14.new
    if (!p2) jumpr:nt r31
}
    /* Optional: non-FTZ exact FP16 -> FP32 (NG-ISA-11b safe) * (inv_sh * 2^p) */
{
    v0 = vmem(r4+#0)            /* h32[0..31] */
    r6 = ##0x00008000
}
{
    v1 = vsplat(r6)             /* 0x8000 */
    r7 = ##0x00007FFF
}
{
    v2 = vsplat(r7)             /* 0x7FFF */
    r8 = ##0x00000400
}
{
    v3 = vand(v0, v1)           /* sign bit at bit 15 */
    v4 = vand(v0, v2)           /* em = exp|mant */
    r9 = ##0x0001C000
}
{
    v5 = vsplat(r8)             /* 0x0400 (min normal) */
    v6 = vsplat(r9)             /* 0x1C000 (112 << 10) */
    r12 = ##0x3F000000          /* 0.5f */
}
{
    r10 = #16
    r11 = #13
    v8 = vsplat(r12)            /* 0.5f */
}
{
    v3.w = vasl(v3.w, r10)      /* sign << 16 */
    v7.w = vadd(v4.w, v6.w)     /* em + (112 << 10) */
    r13 = ##0x3F800000          /* 1.0f */
}
{
    v7.w = vasl(v7.w, r11)      /* normal fp32 */
    v10 = vor(v8, v4)           /* 0.5f | em */
    q0 = vcmp.gt(v5.w, v4.w)    /* subnormal? (0x0400 > em) */
    v9 = vsplat(r13)            /* 1.0f */
}
{
    v10.qf32 = vsub(v10.sf, v8.sf) /* exact subnormal = mant * 2^-24 */
    r14 = #23
    v13 = vsplat(r5)            /* inv_sh */
}
{
    v10.sf = v10.qf32
    v12.w = vasl(v11.w, r14)    /* p << 23 */
}
{
    v14 = vmux(q0, v10, v7)
    v12.w = vadd(v12.w, v9.w)   /* 2^p as exact IEEE-754 f32 */
}
{
    v14 = vor(v14, v3)          /* signed fp32 scale */
    v15.qf32 = vmpy(v12.sf, v13.sf) /* exact power-of-2 * inv_sh */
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
{
    vmemu(r3+#0) = v14
    jumpr r31
}
    .size q4_hmx_fill_i8_bias_v81, .-q4_hmx_fill_i8_bias_v81


/* ---------------------------------------------------------------------------
 * Wave-8 P0-2: Pure-HVX TILE32 FP16 scale-table transposers (u16 -> u32).
 * Eliminates 420M scalar rd_u16_m scale gathers across hc, gdn, and qsa!
 * 0 B stack frame, 0 spills, 0 calls, 0 scalar memory loads!
 * --------------------------------------------------------------------------- */

/* void q4_hvx_sr_transpose_32x4_u16_to_u32_v81(uint32_t *dst_4x32_128b [r0],
 *                                              const uint8_t *src_256b [r1]); */
    .p2align 5
    .globl q4_hvx_sr_transpose_32x4_u16_to_u32_v81
    .type  q4_hvx_sr_transpose_32x4_u16_to_u32_v81, @function
q4_hvx_sr_transpose_32x4_u16_to_u32_v81:
{
    v0 = vmemu(r1+#0)
    r2 = #-2
}
{
    v1 = vmemu(r1+#1)
}
{
    v3:2 = vdeal(v1, v0, r2)       /* v2={g0,g2}, v3={g1,g3} across rows 0..31 */
}
{
    v5:4.uw = vzxt(v2.uh)          /* v4=g0[0..31], v5=g2[0..31] */
}
{
    v7:6.uw = vzxt(v3.uh)          /* v6=g1[0..31], v7=g3[0..31] */
    vmem(r0+#0) = v4
}
{
    vmem(r0+#1) = v6
}
{
    vmem(r0+#2) = v5
}
{
    vmem(r0+#3) = v7
    jumpr r31
}
    .size q4_hvx_sr_transpose_32x4_u16_to_u32_v81, .-q4_hvx_sr_transpose_32x4_u16_to_u32_v81


/* void q4_hvx_sr_transpose_32x8_u16_to_u32_v81(uint32_t *dst_8x32_128b [r0],
 *                                              const uint8_t *src_512b [r1]); */
    .p2align 5
    .globl q4_hvx_sr_transpose_32x8_u16_to_u32_v81
    .type  q4_hvx_sr_transpose_32x8_u16_to_u32_v81, @function
q4_hvx_sr_transpose_32x8_u16_to_u32_v81:
{
    v0 = vmemu(r1+#0)
    r2 = #-2
}
{ v1 = vmemu(r1+#1) }
{ v2 = vmemu(r1+#2) }
{ v3 = vmemu(r1+#3) }
{ v5:4   = vdeal(v1, v0, r2) }
{ v7:6   = vdeal(v3, v2, r2) }
{ v9:8   = vdeal(v6, v4, r2) }     /* v8={g0,g4}, v9={g2,g6} */
{ v11:10 = vdeal(v7, v5, r2) }     /* v10={g1,g5}, v11={g3,g7} */
{ v13:12.uw = vzxt(v8.uh) }        /* v12=g0, v13=g4 */
{ v15:14.uw = vzxt(v9.uh);  vmem(r0+#0) = v12 }
{ v17:16.uw = vzxt(v10.uh); vmem(r0+#4) = v13 }
{ v19:18.uw = vzxt(v11.uh); vmem(r0+#2) = v14 }
{ vmem(r0+#6) = v15 }
{ vmem(r0+#1) = v16 }
{ vmem(r0+#5) = v17 }
{ vmem(r0+#3) = v18 }
{ vmem(r0+#7) = v19; jumpr r31 }
    .size q4_hvx_sr_transpose_32x8_u16_to_u32_v81, .-q4_hvx_sr_transpose_32x8_u16_to_u32_v81


/* Helper macro: finish Stage 2..5 on 8 vectors (v0..v7 or v8..v15) of 4-row x 16-col u16
 * and store 16 output u32 vectors at dst + (col_par + 2*k) * 128! (r3 = #-2). */
.macro Q4_SR32_EMIT16 b0, b1, b2, b3, b4, b5, b6, b7, par
{ v17:16 = vdeal(\b1, \b0, r3) }
{ v19:18 = vdeal(\b3, \b2, r3) }
{ v21:20 = vdeal(\b5, \b4, r3) }
{ v23:22 = vdeal(\b7, \b6, r3) }
{ v25:24 = vdeal(v18, v16, r3) }   /* 0%8, 4%8 */
{ v27:26 = vdeal(v22, v20, r3) }
{ v29:28 = vdeal(v19, v17, r3) }   /* 2%8, 6%8 */
{ v31:30 = vdeal(v23, v21, r3) }
{ v17:16 = vdeal(v26, v24, r3) }   /* v16={0,16}, v17={8,24} */
{ v19:18 = vdeal(v27, v25, r3) }   /* v18={4,20}, v19={12,28} */
{ v21:20 = vdeal(v30, v28, r3) }   /* v20={2,18}, v21={10,26} */
{ v23:22 = vdeal(v31, v29, r3) }   /* v22={6,22}, v23={14,30} */
{ v25:24.uw = vzxt(v16.uh) }
{ v27:26.uw = vzxt(v17.uh); vmem(r0+#(0 + \par))  = v24 }
{ v29:28.uw = vzxt(v18.uh); vmem(r5+#(0 + \par))  = v25 }
{ v31:30.uw = vzxt(v19.uh); vmem(r4+#(0 + \par))  = v26 }
{ vmem(r6+#(0 + \par)) = v27 }
{ vmem(r0+#(4 + \par)) = v28 }
{ vmem(r5+#(4 + \par)) = v29 }
{ vmem(r4+#(4 + \par)) = v30 }
{ vmem(r6+#(4 + \par)) = v31 }
{ v25:24.uw = vzxt(v20.uh) }
{ v27:26.uw = vzxt(v21.uh); vmem(r0+#(2 + \par))  = v24 }
{ v29:28.uw = vzxt(v22.uh); vmem(r5+#(2 + \par))  = v25 }
{ v31:30.uw = vzxt(v23.uh); vmem(r4+#(2 + \par))  = v26 }
{ vmem(r6+#(2 + \par)) = v27 }
{ vmem(r0+#(6 + \par)) = v28 }
{ vmem(r5+#(6 + \par)) = v29 }
{ vmem(r4+#(6 + \par)) = v30 }
{ vmem(r6+#(6 + \par)) = v31 }
.endm

/* Load one 4-row strided pair (rows 4k..4k+3) into veven (g%2==0) and vodd (g%2==1).
 * r1=src cursor, r2=row_stride (>=128), r7=#-64, r3=#-2, q0=all-ones if take_hi_64b else all-zeros. */
.macro Q4_SR32_STRIDE_PAIR veven, vodd
{ v16 = vmemu(r1+#0); r1 = add(r1, r2) }
{ v17 = vmemu(r1+#0); r1 = add(r1, r2) }
{ v18 = vmemu(r1+#0); r1 = add(r1, r2) }
{ v19 = vmemu(r1+#0); r1 = add(r1, r2) }
{ v21:20 = vdeal(v17, v16, r7) }
{ v23:22 = vdeal(v19, v18, r7); v20 = vmux(q0, v21, v20) }
{ v22 = vmux(q0, v23, v22) }
{ v25:24 = vdeal(v22, v20, r3) }
{ \veven = v24; \vodd = v25 }
.endm

/* void q4_hvx_sr_transpose_32x32_u16_to_u32_v81(uint32_t *dst_32x32_128b [r0],
 *                                               const uint8_t *src_32x64b [r1],
 *                                               uint32_t row_stride_bytes [r2]);
 *   If row_stride_bytes == 64: fast contiguous 16-vec load (K=2048).
 *   If row_stride_bytes >= 128: strided 128B row load; bit 0 = select high 64B half
 *   (K=4096/8192/12288, ZERO out-of-bounds reads!). */
    .p2align 5
    .globl q4_hvx_sr_transpose_32x32_u16_to_u32_v81
    .type  q4_hvx_sr_transpose_32x32_u16_to_u32_v81, @function
q4_hvx_sr_transpose_32x32_u16_to_u32_v81:
{
    r3 = #-2
    r4 = add(r0, #1024)            /* dst[8..15] */
    r5 = add(r0, #2048)            /* dst[16..23] */
    p0 = cmp.eq(r2, #64)
}
{
    r6 = add(r5, #1024)            /* dst[24..31] */
    if (!p0) jump:nt .Lsr32_strided
}
    /* Fast contiguous path (row_stride_bytes == 64, 16 HVX loads -> v0..v7 even, v8..v15 odd) */
{ v16 = vmemu(r1++#1) }
{ v17 = vmemu(r1++#1) }
{ v21:20 = vdeal(v17, v16, r3) }
{ v18 = vmemu(r1++#1); v0 = v20; v8 = v21 }
{ v19 = vmemu(r1++#1) }
{ v23:22 = vdeal(v19, v18, r3) }
{ v16 = vmemu(r1++#1); v1 = v22; v9 = v23 }
{ v17 = vmemu(r1++#1) }
{ v21:20 = vdeal(v17, v16, r3) }
{ v18 = vmemu(r1++#1); v2 = v20; v10 = v21 }
{ v19 = vmemu(r1++#1) }
{ v23:22 = vdeal(v19, v18, r3) }
{ v16 = vmemu(r1++#1); v3 = v22; v11 = v23 }
{ v17 = vmemu(r1++#1) }
{ v21:20 = vdeal(v17, v16, r3) }
{ v18 = vmemu(r1++#1); v4 = v20; v12 = v21 }
{ v19 = vmemu(r1++#1) }
{ v23:22 = vdeal(v19, v18, r3) }
{ v16 = vmemu(r1++#1); v5 = v22; v13 = v23 }
{ v17 = vmemu(r1++#1) }
{ v21:20 = vdeal(v17, v16, r3) }
{ v18 = vmemu(r1++#1); v6 = v20; v14 = v21 }
{ v19 = vmemu(r1++#1) }
{ v23:22 = vdeal(v19, v18, r3) }
{ v7 = v22; v15 = v23; jump .Lsr32_butterfly }

    .falign
.Lsr32_strided:
{
    r8 = and(r2, #1)
    r2 = clrbit(r2, #0)
    r7 = #-64
}
{
    r8 = sub(#0, r8)               /* 0 or 0xFFFFFFFF */
}
{
    v28 = vsplat(r8)
    v29 = #0
}
{
    q0 = vcmp.gt(v29.w, v28.w)     /* true (all-1s) iff bit0 was 1 (-1 < 0)! */
}
    Q4_SR32_STRIDE_PAIR v0, v8
    Q4_SR32_STRIDE_PAIR v1, v9
    Q4_SR32_STRIDE_PAIR v2, v10
    Q4_SR32_STRIDE_PAIR v3, v11
    Q4_SR32_STRIDE_PAIR v4, v12
    Q4_SR32_STRIDE_PAIR v5, v13
    Q4_SR32_STRIDE_PAIR v6, v14
    Q4_SR32_STRIDE_PAIR v7, v15

.Lsr32_butterfly:
    Q4_SR32_EMIT16 v0, v1, v2, v3, v4, v5, v6, v7, 0
    Q4_SR32_EMIT16 v8, v9, v10, v11, v12, v13, v14, v15, 1
{
    jumpr r31
}
    .size q4_hvx_sr_transpose_32x32_u16_to_u32_v81, .-q4_hvx_sr_transpose_32x32_u16_to_u32_v81

/* ---------------------------------------------------------------------------
 * void q4_hmx_quant_act_i8_row_v81(const float *src_f32, uint32_t ng,
 *                                  uint16_t *dst_u16, float *sx_out);
 *   B2: Branchless, zero-spill HVX v81 activation quantizer (64 f32 -> 64 u16
 *   with zero-point 32768 and symmetric range [1..65535]) for INT8 Deep-HMX.
 *   Uses vextract (0 stack spills) + 0-ULP IEEE-754 sfrecipa divide + qf32 magic round.
 *   0 B stack frame, 0 inner spills, 0 calls, 0 banned IEEE ops.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_quant_act_i8_row_v81
    .type  q4_hmx_quant_act_i8_row_v81, @function
q4_hmx_quant_act_i8_row_v81:
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
    p2 = cmp.eq(r0, #0)
    r13 = #0                    /* zero / vextract lane 0 */
}
{
    r8 = ##0x80008000           /* u16 zero-point XOR */
}
{
    v28 = vsplat(r8)
    if (!p2) jump:t .Lqact_i8_nonnull
}
{
    loop0(.Lqact_i8_pad_loop, r1)
}
    .falign
.Lqact_i8_pad_loop:
{
    vmemu(r2++#1) = v28
}
{
    memw(r3++#4) = r13
}:endloop0
{
    jumpr r31
}
.Lqact_i8_nonnull:
{
    r4 = ##0x7FFFFFFF           /* abs mask */
}
{
    v24 = vsplat(r4)
    r5 = ##32767
}
{
    v25 = vsplat(r5)            /* +32767 */
    r6 = ##-32767
}
{
    v26 = vsplat(r6)            /* -32767 */
    r7 = ##0x4B400000           /* 12582912.0f = 1.5 * 2^23 */
}
{
    v27 = vsplat(r7)            /* magic round */
    r14 = ##0x46FFFE00          /* 32767.0f */
}
{
    r15 = ##0x3C000100          /* 256.0f / 32767.0f */
    loop0(.Lqact_i8_loop, r1)
}
    .falign
.Lqact_i8_loop:
{
    v0 = vmemu(r0++#1)          /* x[0..31] */
}
{
    v1 = vmemu(r0++#1)          /* x[32..63] */
    v2 = vand(v0, v24)          /* |x[0..31]| */
}
{
    v3 = vand(v1, v24)          /* |x[32..63]| */
    r4 = #64
    r5 = #32
}
{
    v2.w = vmax(v2.w, v3.w)     /* NG-ISA-01 safe signed int32 max on abs floats */
    r6 = #16
    r7 = #8
}
{
    v3 = vror(v2, r4)
    r8 = #4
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
    r4 = vextract(v2, r13)      /* amax (isSolo; 0 stack spills!) */
}
    /* Branchless exact IEEE-754 inv = 32767.0f / (amax ? amax : 1.0f), sx = amax * (256/32767) */
{
    p1 = cmp.eq(r4, #0)
    r5 = ##0x3F800000           /* 1.0f */
    r12 = sfmpy(r4, r15)        /* sx = amax * (256.0f / 32767.0f) */
}
{
    r6 = mux(p1, r5, r4)        /* safe denominator (1.0f if amax==0 -> 0*32767 = 0!) */
    r7 = r5                     /* 1.0f */
    r8 = r5                     /* 1.0f */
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
    r6 += sfmpy(r9, r10, p0):scale /* r6 = exact 32767.0f / safe_amax */
}
{
    v4 = vsplat(r6)
    memw(r3++#4) = r12          /* store sx[g] */
}
{
    v5.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v6.qf32 = vmpy(v1.sf, v4.sf)
}
{
    v5.qf32 = vadd(v5.qf32, v27.sf)
    v6.qf32 = vadd(v6.qf32, v27.sf)
}
{
    v5.sf = v5.qf32
    v6.sf = v6.qf32
}
{
    v5.w = vsub(v5.w, v27.w)
    v6.w = vsub(v6.w, v27.w)
}
{
    v5.w = vmax(v5.w, v26.w)
    v6.w = vmax(v6.w, v26.w)
}
{
    v5.w = vmin(v5.w, v25.w)
    v6.w = vmin(v6.w, v25.w)
}
{
    v7.h = vpack(v6.w, v5.w):sat /* [w0[0..31], w1[0..31]] contiguous! */
}
{
    v7 = vxor(v7, v28)          /* +32768 zero-point */
}
{
    vmemu(r2++#1) = v7
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_quant_act_i8_row_v81, .-q4_hmx_quant_act_i8_row_v81


/* ===========================================================================
 * Arm 20b (B2/B3/B4): Generalized multi-chunk INT8 Deep-HMX (K_chunk <= 1024),
 * zero-transpose FNT-i8 K=512 vshuffe/vshuffo packer, Q8_0 Q15 HVX rescaler,
 * chunked W8A16 activation quantizer, and 128B HVX VTCM copy helper.
 * All kernels: <= 24 B frame, 0 inner spills, 0 scalar VTCM accesses,
 * 0 banned IEEE ops, --strict-qf32-phi clean.
 * =========================================================================== */

/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32xK_dual_w8a16_v81(const void *act, const void *wgt,
 *                                      void *out, const void *bias,
 *                                      uint32_t n_chunks, uint32_t k_chunk);
 *   Executes n_chunks consecutive dual-half [32 x k_chunk] * [k_chunk x 64]
 *   -> [32 x 64] W8A16 / U8xS8 (:2x1) HMX GEMMs.
 *   Requires: 64 <= k_chunk <= 1024, (k_chunk % 64) == 0 (wgt_ctrl <= 0x7FFF).
 *   Per chunk: act += k_chunk * 64 B, wgt += k_chunk * 64 B (L+R halves),
 *              out += 4096 B (L+R 2 KiB crotons), bias += 512 B (L+R 256 B).
 *   0 B stack frame, 0 spills.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32xK_dual_w8a16_v81
    .type  q4_hmx_gemm_32xK_dual_w8a16_v81, @function
q4_hmx_gemm_32xK_dual_w8a16_v81:
{
    p0 = cmp.gtu(r4, #0)
    p1 = cmp.gtu(r5, #63)
}
{
    p2 = and(p0, p1)
    if (!p2.new) jumpr:nt r31
}
{
    r6  = asl(r5, #6)           /* act_bytes = k_chunk * 64 */
    r7  = asl(r5, #5)           /* wgt_half  = k_chunk * 32 */
    r11 = #0
    r12 = #2048
}
{
    r8  = or(r6, #0x7C)         /* act_ctrl */
    r9  = add(r7, #-1)          /* wgt_ctrl <= 0x7FFF <= 0xFFFF */
}
{
    r10 = add(r7, r7)           /* wgt_pair = 2 * wgt_half */
    r13 = #4096                 /* out_stride */
    loop0(.Lhmx_dual_kchunk_loop, r4)
}
    .falign
.Lhmx_dual_kchunk_loop:
{
    r14 = add(r1, r7)           /* wgt_R */
    r15 = add(r2, r12)          /* out_R */
    mxclracc
}
{
    activation.ub = mxmem(r0, r8):deep
    weight.b = mxmem(r1, r9)
}
{
    bias = mxmem2(r3)
}
{
    cvt.uh = acc(r11):2x1
}
{
    mxmem(r2, r11) = cvt
    r3 = add(r3, #256)          /* bias_R */
}
{
    mxclracc
}
{
    activation.ub = mxmem(r0, r8):deep
    weight.b = mxmem(r14, r9)
    r0 = add(r0, r6)
    r1 = add(r1, r10)
}
{
    bias = mxmem2(r3)
}
{
    cvt.uh = acc(r11):2x1
}
{
    mxmem(r15, r11) = cvt
    r2 = add(r2, r13)
    r3 = add(r3, #256)
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_gemm_32xK_dual_w8a16_v81, .-q4_hmx_gemm_32xK_dual_w8a16_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32xK_dual_w8a16_nop_v81(...);
 *   NOP-padded hazard-check variant for Q4_STEP_FLAG_NOP_PERTURB.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32xK_dual_w8a16_nop_v81
    .type  q4_hmx_gemm_32xK_dual_w8a16_nop_v81, @function
q4_hmx_gemm_32xK_dual_w8a16_nop_v81:
{
    p0 = cmp.gtu(r4, #0)
    p1 = cmp.gtu(r5, #63)
}
{
    p2 = and(p0, p1)
    if (!p2.new) jumpr:nt r31
}
{
    r6  = asl(r5, #6)
    r7  = asl(r5, #5)
    r11 = #0
    r12 = #2048
}
{
    r8  = or(r6, #0x7C)
    r9  = add(r7, #-1)
}
{
    r10 = add(r7, r7)
    r13 = #4096
    loop0(.Lhmx_dual_kchunk_nop_loop, r4)
}
    .falign
.Lhmx_dual_kchunk_nop_loop:
{
    r14 = add(r1, r7)
    r15 = add(r2, r12)
    mxclracc
}
{ nop }
{
    activation.ub = mxmem(r0, r8):deep
    weight.b = mxmem(r1, r9)
}
{ nop }
{
    bias = mxmem2(r3)
}
{ nop }
{
    cvt.uh = acc(r11):2x1
}
{ nop }
{
    mxmem(r2, r11) = cvt
    r3 = add(r3, #256)
}
{ nop }
{
    mxclracc
}
{ nop }
{
    activation.ub = mxmem(r0, r8):deep
    weight.b = mxmem(r14, r9)
}
{ nop }
{
    bias = mxmem2(r3)
}
{ nop }
{
    cvt.uh = acc(r11):2x1
}
{ nop }
{
    mxmem(r15, r11) = cvt
    r0 = add(r0, r6)
    r1 = add(r1, r10)
    r2 = add(r2, r13)
}
{
    r3 = add(r3, #256)
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_gemm_32xK_dual_w8a16_nop_v81, .-q4_hmx_gemm_32xK_dual_w8a16_nop_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_pack_wgt_32x64_s8_acc_v81(const int8_t *src_32x64_128b,
 *                                       void *dst_2k_128b,
 *                                       int32_t *sum_32_inout,
 *                                       uint32_t *l1_32_inout);
 *   Accumulating 4-stage vdeal(#-4) [32x64] s8 -> HMX weight.b croton packer:
 *   adds per-column sum_w and l1_w into *sum_32_inout / *l1_32_inout across
 *   arbitrary K_chunk / 64 sub-blocks. 0 B frame, 0 spills, 0 scalar VTCM.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_pack_wgt_32x64_s8_acc_v81
    .type  q4_hmx_pack_wgt_32x64_s8_acc_v81, @function
q4_hmx_pack_wgt_32x64_s8_acc_v81:
{
    r4 = #-4
    r5 = ##0x01010101
    v0 = vmem(r0++#1)
}
{ v1  = vmem(r0++#1) }
{ v2  = vmem(r0++#1) }
{ v3  = vmem(r0++#1) }
{ v4  = vmem(r0++#1) }
{ v5  = vmem(r0++#1) }
{ v6  = vmem(r0++#1) }
{ v7  = vmem(r0++#1) }
{ v8  = vmem(r0++#1) }
{ v9  = vmem(r0++#1) }
{ v10 = vmem(r0++#1) }
{ v11 = vmem(r0++#1) }
{ v12 = vmem(r0++#1) }
{ v13 = vmem(r0++#1) }
{ v14 = vmem(r0++#1) }
{ v15 = vmem(r0++#1) }
    /* Stage 1 */
{ v1:0   = vdeal(v1,  v0,  r4) }
{ v3:2   = vdeal(v3,  v2,  r4) }
{ v5:4   = vdeal(v5,  v4,  r4) }
{ v7:6   = vdeal(v7,  v6,  r4) }
{ v9:8   = vdeal(v9,  v8,  r4) }
{ v11:10 = vdeal(v11, v10, r4) }
{ v13:12 = vdeal(v13, v12, r4) }
{ v15:14 = vdeal(v15, v14, r4) }
    /* Stage 2 */
{ v17:16 = vdeal(v2,  v0,  r4) }
{ v19:18 = vdeal(v3,  v1,  r4) }
{ v21:20 = vdeal(v6,  v4,  r4) }
{ v23:22 = vdeal(v7,  v5,  r4) }
{ v25:24 = vdeal(v10, v8,  r4) }
{ v27:26 = vdeal(v11, v9,  r4) }
{ v29:28 = vdeal(v14, v12, r4) }
{ v31:30 = vdeal(v15, v13, r4) }
    /* Stage 3 */
{ v1:0   = vdeal(v20, v16, r4) }
{ v3:2   = vdeal(v22, v18, r4) }
{ v5:4   = vdeal(v21, v17, r4) }
{ v7:6   = vdeal(v23, v19, r4) }
{ v9:8   = vdeal(v28, v24, r4) }
{ v11:10 = vdeal(v30, v26, r4) }
{ v13:12 = vdeal(v29, v25, r4) }
{ v15:14 = vdeal(v31, v27, r4) }
    /* Stage 4 */
{ v17:16 = vdeal(v8,  v0,  r4) }
{ v19:18 = vdeal(v10, v2,  r4) }
{ v21:20 = vdeal(v12, v4,  r4) }
{ v23:22 = vdeal(v14, v6,  r4) }
{ v25:24 = vdeal(v9,  v1,  r4) }
{ v27:26 = vdeal(v11, v3,  r4) }
{ v29:28 = vdeal(v13, v5,  r4) }
{ v31:30 = vdeal(v15, v7,  r4) }
    /* Load existing sum_w / l1_w accumulators instead of zeroing */
{
    v0 = vmem(r2+#0)
    v2 = vxor(v2, v2)
}
{
    v1 = vmem(r3+#0)
    v4 = vsplat(r5)
}
    Q4_HMX_ACC_COL_STATS v16
    Q4_HMX_ACC_COL_STATS v18
    Q4_HMX_ACC_COL_STATS v20
    Q4_HMX_ACC_COL_STATS v22
    Q4_HMX_ACC_COL_STATS v24
    Q4_HMX_ACC_COL_STATS v26
    Q4_HMX_ACC_COL_STATS v28
    Q4_HMX_ACC_COL_STATS v30
    Q4_HMX_ACC_COL_STATS v17
    Q4_HMX_ACC_COL_STATS v19
    Q4_HMX_ACC_COL_STATS v21
    Q4_HMX_ACC_COL_STATS v23
    Q4_HMX_ACC_COL_STATS v25
    Q4_HMX_ACC_COL_STATS v27
    Q4_HMX_ACC_COL_STATS v29
    Q4_HMX_ACC_COL_STATS v31
{
    vmem(r2+#0) = v0
}
{
    vmem(r3+#0) = v1
    jumpr r31
}
    .size q4_hmx_pack_wgt_32x64_s8_acc_v81, .-q4_hmx_pack_wgt_32x64_s8_acc_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_pack_fnt_512_s8_v81(const int8_t *h0_8k, const int8_t *h1_8k,
 *                                 void *dst_16k_crot, int32_t *sum_32,
 *                                 uint32_t *l1_32);
 *   Zero-transpose, zero-scalar FNT-i8 [32x512] -> HMX weight.b croton packer!
 *   Replaces 4,096 scalar memuh/memh ops + 4x 32x64 vdeal transposes with
 *   exact vshuffe.h / vshuffo.h + fused sum_w/l1_w over ALL 512 columns.
 *   0 B frame, 0 spills, 0 scalar VTCM accesses.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_pack_fnt_512_s8_v81
    .type  q4_hmx_pack_fnt_512_s8_v81, @function
q4_hmx_pack_fnt_512_s8_v81:
{
    r5 = add(r2, ##4096)        /* dst_h0_hi (k=128..255) */
    r8 = ##0x01010101
}
{
    r6 = add(r2, ##8192)        /* dst_h1_lo (k=256..383) */
    r9 = #32
}
{
    r7 = add(r2, ##12288)       /* dst_h1_hi (k=384..511) */
    v0 = vxor(v0, v0)           /* sum_w[0..31] */
    v1 = vxor(v1, v1)           /* l1_w[0..31] */
}
{
    v2 = vxor(v2, v2)           /* const 0 */
    v4 = vsplat(r8)             /* 0x01010101 */
    loop0(.Lfnt512_h0_loop, r9)
}
    .falign
.Lfnt512_h0_loop:
{
    v6 = vmem(r0++#1)           /* step[2q] */
}
{
    v7 = vmem(r0++#1)           /* step[2q+1] */
}
{
    v8.h = vshuffe(v7.h, v6.h)  /* k = 4q..4q+3 across r=0..31 */
    v9.h = vshuffo(v7.h, v6.h)  /* k = 128+4q..128+4q+3 across r=0..31 */
}
{
    v0.w += vrmpy(v8.b, v4.b)
    v3.b = vsub(v2.b, v8.b)
    q0 = vcmp.gt(v2.b, v8.b)
    vmem(r2++#1) = v8
}
{
    v3 = vmux(q0, v3, v8)
    v0.w += vrmpy(v9.b, v4.b)
    v10.b = vsub(v2.b, v9.b)
    q1 = vcmp.gt(v2.b, v9.b)
}
{
    v1.uw += vrmpy(v3.ub, r8.ub)
    v10 = vmux(q1, v10, v9)
    vmem(r5++#1) = v9
}
{
    v1.uw += vrmpy(v10.ub, r8.ub)
}:endloop0
{
    loop0(.Lfnt512_h1_loop, r9)
}
    .falign
.Lfnt512_h1_loop:
{
    v6 = vmem(r1++#1)           /* step[2q] (half 1) */
}
{
    v7 = vmem(r1++#1)           /* step[2q+1] (half 1) */
}
{
    v8.h = vshuffe(v7.h, v6.h)  /* k = 256+4q..4q+3 */
    v9.h = vshuffo(v7.h, v6.h)  /* k = 384+4q..4q+3 */
}
{
    v0.w += vrmpy(v8.b, v4.b)
    v3.b = vsub(v2.b, v8.b)
    q0 = vcmp.gt(v2.b, v8.b)
    vmem(r6++#1) = v8
}
{
    v3 = vmux(q0, v3, v8)
    v0.w += vrmpy(v9.b, v4.b)
    v10.b = vsub(v2.b, v9.b)
    q1 = vcmp.gt(v2.b, v9.b)
}
{
    v1.uw += vrmpy(v3.ub, r8.ub)
    v10 = vmux(q1, v10, v9)
    vmem(r7++#1) = v9
}
{
    v1.uw += vrmpy(v10.ub, r8.ub)
}:endloop0
{
    vmem(r3+#0) = v0
}
{
    vmem(r4+#0) = v1
    jumpr r31
}
    .size q4_hmx_pack_fnt_512_s8_v81, .-q4_hmx_pack_fnt_512_s8_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_fill_i8_bias_f32sc_v81(uint32_t *dst_256b, const int32_t *sum_w,
 *                                    const uint32_t *l1_w, float *sc_eff_32,
 *                                    const float *sc_f32_32);
 *   Branchless 32-lane HVX dynamic right-shift + zero-point bias emitter taking
 *   pre-decoded FP32 column scales sc_f32_32 -> writes dst_256b (VTCM) and
 *   sc_eff_32[c] = sc_f32_32[c] * 2^p[c]. 0 B frame, 0 spills, 0 scalar VTCM.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_fill_i8_bias_f32sc_v81
    .type  q4_hmx_fill_i8_bias_f32sc_v81, @function
q4_hmx_fill_i8_bias_f32sc_v81:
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
    v8 = vxor(v8, v8)           /* 0 */
    v9 = vsplat(r9)             /* 32768 */
    r10 = #16
}
{
    v11.w = vmax(v8.w, v7.w)    /* p = max(0, 17 - clz(mag)) */
    v10 = vsplat(r10)           /* 16 */
    r11 = #10
    r12 = #23
}
{
    v12.w = vsub(v10.w, v11.w)  /* 16 - p */
    v13.w = vasl(v4.w, v11.w)   /* 1 << p */
    v14.w = vasl(v9.w, v11.w)   /* 32768 << p */
}
{
    r13 = ##0x3F800000          /* 1.0f */
    v15.w = vasl(v12.w, r11)    /* exp = (16 - p) << 10 */
    v13.w = vasr(v13.w, r8)     /* half_r = (1 << p) >> 1 */
}
{
    vmem(r0+#0) = v15
    v14.w = vadd(v14.w, v13.w)
    v7 = vsplat(r13)            /* 1.0f */
}
{
    v0 = vmemu(r4+#0)           /* sc_f32_32[0..31] */
    v12.w = vasl(v11.w, r12)    /* p << 23 */
    v14.w = vsub(v14.w, v6.w)   /* ib = (32768 << p) + half_r - (sum_w << 7) */
}
{
    vmem(r0+#1) = v14
    v12.w = vadd(v12.w, v7.w)   /* exact IEEE-754 2^p */
}
{
    v14.qf32 = vmpy(v0.sf, v12.sf)
}
{
    v14.sf = v14.qf32
}
{
    vmemu(r3+#0) = v14
    jumpr r31
}
    .size q4_hmx_fill_i8_bias_f32sc_v81, .-q4_hmx_fill_i8_bias_f32sc_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_quant_act_i8_chunk_v81(const float *src_f32, uint32_t k_chunk,
 *                                    uint32_t n_chunks, uint16_t *dst_u16,
 *                                    float *sx_out);
 *   Generalized W8A16 activation quantizer for arbitrary k_chunk (multiple of 64).
 *   Computes 1 amax and 1 sx = amax * (256.0f / 32767.0f) per k_chunk floats and
 *   writes k_chunk symmetric u16[1..65535] (zero-point 32768). If src_f32==NULL,
 *   writes zero-point 32768 and sx=0.0f for padded rows.
 *   24 B frame, 0 inner spills, 0 calls, 0 banned IEEE ops.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_quant_act_i8_chunk_v81
    .type  q4_hmx_quant_act_i8_chunk_v81, @function
q4_hmx_quant_act_i8_chunk_v81:
{
    allocframe(#24)
    p0 = cmp.gtu(r2, #0)
    p1 = cmp.gtu(r1, #63)
    r5 = lsr(r1, #6)            /* n64 = k_chunk / 64 */
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
    p2 = and(p0, p1)
    if (!p2.new) jump:nt .Lqchk_done_early
}
{
    memd(r29+#16) = r21:20
    r16 = r0                    /* src_f32 (or NULL) */
    r17 = r5                    /* n64 */
    r18 = r2                    /* n_chunks */
}
{
    r19 = r3                    /* dst_u16 */
    r20 = r4                    /* sx_out */
    r21 = #0                    /* zero / lane 0 */
    r8  = ##0x80008000          /* u16 zero-point */
}
{
    v28 = vsplat(r8)
    p2 = cmp.eq(r16, #0)
    if (!p2.new) jump:t .Lqchk_nonnull
}
    /* NULL row padding: fill n_chunks * n64 128B vectors with 0x8000 and sx=0 */
.Lqchk_pad_outer:
{
    loop0(.Lqchk_pad_inner, r17)
}
    .falign
.Lqchk_pad_inner:
{
    vmemu(r19++#1) = v28
}:endloop0
{
    memw(r20++#4) = r21
    r18 = add(r18, #-1)
}
{
    p0 = cmp.gtu(r18, #0)
    if (p0.new) jump:t .Lqchk_pad_outer
}
{
    jump .Lqchk_done
}
.Lqchk_nonnull:
{
    r4 = ##0x7FFFFFFF
}
{
    v24 = vsplat(r4)            /* abs mask */
    r5 = ##32767
}
{
    v25 = vsplat(r5)            /* +32767 */
    r6 = ##-32767
}
{
    v26 = vsplat(r6)            /* -32767 */
    r7 = ##0x4B400000           /* 12582912.0f */
}
{
    v27 = vsplat(r7)
    r14 = ##0x46FFFE00          /* 32767.0f */
}
{
    r15 = ##0x3C000100          /* 256.0f / 32767.0f */
}
.Lqchk_outer:
{
    r0 = r16                    /* pass-1 scan ptr */
    v2 = vxor(v2, v2)           /* running vector amax */
    loop0(.Lqchk_amax_loop, r17)
}
    .falign
.Lqchk_amax_loop:
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
    v3 = vand(v0, v24)
}
{
    v4 = vand(v1, v24)
    v2.w = vmax(v2.w, v3.w)
}
{
    v2.w = vmax(v2.w, v4.w)
}:endloop0
    /* Reduce 32-lane int32 abs-float max (NG-ISA-01 safe) */
{
    r4 = #64
    r5 = #32
    r6 = #16
    r7 = #8
}
{
    v3 = vror(v2, r4)
    r8 = #4
}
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
    r4 = vextract(v2, r21)      /* amax */
}
{
    p1 = cmp.eq(r4, #0)
    r5 = ##0x3F800000           /* 1.0f */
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
    memw(r20++#4) = r12         /* store sx */
    loop0(.Lqchk_quant_loop, r17)
}
    .falign
.Lqchk_quant_loop:
{
    v0 = vmemu(r16++#1)
}
{
    v1 = vmemu(r16++#1)
    v5.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v6.qf32 = vmpy(v1.sf, v4.sf)
}
{
    v5.qf32 = vadd(v5.qf32, v27.sf)
    v6.qf32 = vadd(v6.qf32, v27.sf)
}
{
    v5.sf = v5.qf32
    v6.sf = v6.qf32
}
{
    v5.w = vsub(v5.w, v27.w)
    v6.w = vsub(v6.w, v27.w)
}
{
    v5.w = vmax(v5.w, v26.w)
    v6.w = vmax(v6.w, v26.w)
}
{
    v5.w = vmin(v5.w, v25.w)
    v6.w = vmin(v6.w, v25.w)
}
{
    v7.h = vpack(v6.w, v5.w):sat
}
{
    v7 = vxor(v7, v28)
}
{
    vmemu(r19++#1) = v7
}:endloop0
{
    r18 = add(r18, #-1)
}
{
    p0 = cmp.gtu(r18, #0)
    if (p0.new) jump:t .Lqchk_outer
}
.Lqchk_done:
{
    r21:20 = memd(r29+#16)
}
.Lqchk_done_early:
{
    r19:18 = memd(r29+#8)
    r17:16 = memd(r29+#0)
}
{
    dealloc_return
}
    .size q4_hmx_quant_act_i8_chunk_v81, .-q4_hmx_quant_act_i8_chunk_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_q8_0_rescale_128_v81(const int8_t *src_128, const int16_t *r_q15_4,
 *                                  int8_t *dst_128);
 *   Rescales 4 consecutive Q8_0 blocks (128 int8 weights) by 4 Q15 ratios
 *   r_q15_4[0..3] in [-32767, +32767] using vmpy.h:<<1:rnd:sat + vshuff + vpack:sat.
 *   Exact to +/-0.5 LSB, 0 B frame, 0 spills.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_q8_0_rescale_128_v81
    .type  q4_hvx_q8_0_rescale_128_v81, @function
q4_hvx_q8_0_rescale_128_v81:
{
    v2 = vmemu(r0+#0)
}
{
    r8 = memh(r1+#0)
    r9 = memh(r1+#2)
    v1:0.h = vsxt(v2.b)         /* v0=even bytes, v1=odd bytes (both 4x16 halfs!) */
}
{
    r10 = memh(r1+#4)
    r11 = memh(r1+#6)
    r8 = combine(r8.l, r8.l)
    r9 = combine(r9.l, r9.l)
}
{
    r10 = combine(r10.l, r10.l)
    r11 = combine(r11.l, r11.l)
    v4 = vsplat(r8)
    v5 = vsplat(r9)
}
{
    v6 = vsplat(r10)
    v7 = vsplat(r11)
    r4 = #96                    /* Rt32 in r0..r7 for valign */
    r5 = #64                    /* Rt32 in r0..r7 for vror/valign */
}
{
    v8 = valign(v5, v4, r4)     /* [16*r0, 48*r1] */
    r6 = #-2                    /* Rt32 in r0..r7 for vshuff */
}
{
    v9 = valign(v7, v6, r4)     /* [16*r2, 48*r3] */
}
{
    v8 = vror(v8, r5)           /* [16*r0, 16*r1] now in bytes [64..127] */
}
{
    v3 = valign(v9, v8, r5)     /* [16*r0, 16*r1, 16*r2, 16*r3] exact! */
}
{
    v0.h = vmpy(v0.h, v3.h):<<1:rnd:sat
}
{
    v1.h = vmpy(v1.h, v3.h):<<1:rnd:sat
}
{
    v1:0 = vshuff(v1, v0, r6)   /* restore contiguous [0..63] in v0, [64..127] in v1 */
}
{
    v2.b = vpack(v1.h, v0.h):sat
}
{
    vmemu(r2+#0) = v2
    jumpr r31
}
    .size q4_hvx_q8_0_rescale_128_v81, .-q4_hvx_q8_0_rescale_128_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_copy_vecs_v81(void *dst_128b, const void *src_128b, uint32_t n_vecs);
 *   Zero-scalar 128B HVX vmem copy (safe for VTCM <-> DDR staging without
 *   triggering NG-HW-VTCM-SCALAR). 0 B frame, 0 spills.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_copy_vecs_v81
    .type  q4_hvx_copy_vecs_v81, @function
q4_hvx_copy_vecs_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
}
{
    loop0(.Lcopy_vecs_loop, r2)
}
    .falign
.Lcopy_vecs_loop:
{
    v0 = vmemu(r1++#1)
}
{
    vmemu(r0++#1) = v0
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_copy_vecs_v81, .-q4_hvx_copy_vecs_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_q8_0_prep_rowpair_v81(const uint8_t *rp_e, const uint8_t *rp_o,
 *                                   uint32_t nb_val_and_n64,
 *                                   int8_t *w_s8_pair, float *sc_pair_out,
 *                                   void *tmp_512b_128b);
 *   Arm 20c (2A): Bare-metal HVX v81 fused 2-row Q8_0 block unpack, exact
 *   0-ULP non-FTZ FP16 scale decode (NG-ISA-11b safe), d_max reduction,
 *   IEEE-754 sfrecipa Q15 ratio quantize, Q15 vmpy.h:<<1:rnd:sat rescale,
 *   and direct 128B aligned write into w_s8[g][2p..2p+1][0..63] (+2048 B/g).
 *   Eliminates scalar q4_f16_to_f32_bits, memcpy(32), qs_tmp, and 64-bit
 *   scatter bounces completely!
 *   24 B frame, 0 inner spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * --------------------------------------------------------------------------- */
    .macro Q4_Q8_DECODE_SCALES src_slot, dst_slot, sc_off
{
    v0 = vmem(r21+#\src_slot)   /* h32[0..31] */
    r10 = #16
    r11 = #13
    r13 = #0
}
{
    v3 = vand(v0, v20)          /* sign bit at bit 15 */
    v4 = vand(v0, v21)          /* em = exp|mant */
}
{
    v3.w = vasl(v3.w, r10)      /* sign << 16 */
    v7.w = vadd(v4.w, v23.w)    /* em + (112 << 10) */
}
{
    v7.w = vasl(v7.w, r11)      /* normal fp32 */
    v10 = vor(v24, v4)          /* 0.5f | em */
    q0 = vcmp.gt(v22.w, v4.w)   /* subnormal? (0x0400 > em) */
}
{
    v10.qf32 = vsub(v10.sf, v24.sf) /* exact subnormal = mant * 2^-24 */
}
{
    v10.sf = v10.qf32
}
{
    v14 = vmux(q0, v10, v7)
}
{
    v14 = vor(v14, v3)          /* signed 0-ULP non-FTZ fp32 d[0..31] */
}
{
    v15 = vand(v14, v25)        /* |d[0..31]| */
    r4 = #64
    r5 = #32
    r6 = #16
}
{
    v3 = vror(v15, r4)
    r7 = #8
    r8 = #4
}
{ v15.w = vmax(v15.w, v3.w) }
{ v3 = vror(v15, r5) }
{ v15.w = vmax(v15.w, v3.w) }
{ v3 = vror(v15, r6) }
{ v15.w = vmax(v15.w, v3.w) }
{ v3 = vror(v15, r7) }
{ v15.w = vmax(v15.w, v3.w) }
{ v3 = vror(v15, r8) }
{ v15.w = vmax(v15.w, v3.w) }
{
    r6 = vextract(v15, r13)     /* d_max (isSolo) */
}
{
    memw(r22+#\sc_off) = r6     /* store sc_pair_out[row] */
    p1 = cmp.eq(r6, #0)
    r5 = ##0x3F800000           /* 1.0f */
}
{
    r7 = r5
    r8 = r5
    r12 = ##0x46FFFE00          /* 32767.0f */
}
{
    r6 = mux(p1, r5, r6)        /* safe_dmax = d_max ? d_max : 1.0f */
}
{
    r9 = sffixupn(r12, r6)
    r10, p0 = sfrecipa(r12, r6)
}
{
    r11 = sffixupd(r12, r6)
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
    r6 = mux(p1, r13, r6)       /* inv_d = 0.0f if d_max == 0 */
}
{
    v4 = vsplat(r6)
}
{
    v5.qf32 = vmpy(v14.sf, v4.sf)
}
{
    v5.qf32 = vadd(v5.qf32, v26.sf)
}
{
    v5.sf = v5.qf32
}
{
    v5.w = vsub(v5.w, v26.w)
}
{
    v5.w = vmax(v5.w, v28.w)
}
{
    v5.w = vmin(v5.w, v27.w)
}
{
    vmem(r21+#\dst_slot) = v5   /* rq[0..31] in [-32767, +32767] */
}
    .endm

    .p2align 5
    .globl q4_hvx_q8_0_prep_rowpair_v81
    .type  q4_hvx_q8_0_prep_rowpair_v81, @function
q4_hvx_q8_0_prep_rowpair_v81:
{
    allocframe(#32)
    r6 = and(r2, ##0xFFFF)      /* nb_val */
    r7 = lsr(r2, #16)           /* n64 */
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
    if (!p2.new) jump:nt .Lq8pr_done
}
{
    r16 = r0                    /* rp_e */
    r17 = r1                    /* rp_o */
    r18 = r6                    /* nb_val */
    r19 = r7                    /* n64 */
}
{
    r20 = r3                    /* w_s8_pair */
    r21 = r5                    /* tmp_512b_128b */
    r22 = r4                    /* sc_pair_out */
    v0 = vxor(v0, v0)
}
    /* Zero h32_e [0..127] and h32_o [128..255] so padding blocks decode to 0.0f */
{
    vmem(r21+#0) = v0
    r8 = r21
    r9 = add(r21, #128)
    r12 = #34
}
{
    vmem(r21+#1) = v0
    r6 = r16
    r7 = r17
    loop0(.Lq8pr_gather_h16, r18)
}
    .falign
.Lq8pr_gather_h16:
{
    r10 = memuh(r6+#0)
    r11 = memuh(r7+#0)
    r6 = add(r6, r12)
    r7 = add(r7, r12)
}
{
    memw(r8++#4) = r10
    memw(r9++#4) = r11
}:endloop0
    /* Load shared HVX constants for both rows' non-FTZ FP16 decode + Q15 quant */
{ r6 = ##0x00008000 }
{ v20 = vsplat(r6);  r7 = ##0x00007FFF }
{ v21 = vsplat(r7);  r8 = ##0x00000400 }
{ v22 = vsplat(r8);  r9 = ##0x0001C000 }
{ v23 = vsplat(r9);  r10 = ##0x3F000000 }
{ v24 = vsplat(r10); r11 = ##0x7FFFFFFF }
{ v25 = vsplat(r11); r12 = ##0x4B400000 }
{ v26 = vsplat(r12); r13 = ##32767 }
{ v27 = vsplat(r13); r14 = ##-32767 }
{ v28 = vsplat(r14) }
    /* Decode row even -> sc[0], tmp[2]; decode row odd -> sc[1], tmp[3] */
    Q4_Q8_DECODE_SCALES 0, 2, 0
    Q4_Q8_DECODE_SCALES 1, 3, 4
    /* Build 3 constant byte-mask predicates for 2-row 4-block extraction & ratio mux */
{
    r4 = #32
    r5 = #64
    r6 = #96
}
{
    q0 = vsetq(r4)              /* bytes 0..31  (halfwords 0..15) */
    r0 = add(r16, #2)           /* rp_e + 2 (qs[0]) */
    r1 = add(r17, #2)           /* rp_o + 2 (qs[0]) */
}
{
    q1 = vsetq(r5)              /* bytes 0..63  (halfwords 0..31) */
    r2 = add(r21, #256)         /* rq_e[0..31] */
    r3 = add(r21, #384)         /* rq_o[0..31] */
}
{
    q2 = vsetq(r6)              /* bytes 0..95  (halfwords 0..47) */
    r4 = #2                     /* vror by 2 B (r4 in r0..r7) */
    r6 = #-2                    /* vshuff ctrl (r6 in r0..r7) */
    r7 = #68                    /* 2 * 34 B stride per g-group */
}
    /* Arm 23a Guard-Tail Hardening: vmemu(r0+#0) reads 128 B; strictly inside row iff
     * (nb_val - 2*g) * 34 - 2 >= 128 <=> nb_val - 2*g >= 4 <=> n_safe = (nb_val - 2) >> 1.
     * Remaining 1-2 tail groups use zero-OOB vmemu(row_end - 128) + vror (pure HVX, 0 OOB)! */
{
    r14 = #2048                 /* w_s8_pair stride per g-group */
    r15 = add(r18, #-2)         /* nb_val - 2 */
    p0 = cmp.gtu(r18, #3)       /* nb_val >= 4? */
}
{
    r15 = lsr(r15, #1)          /* n_safe = (nb_val - 2) >> 1 */
}
{
    if (!p0) r15 = #0
}
{
    r15 = min(r15, r19)         /* clamp n_safe <= n64 */
}
{
    p0 = cmp.gtu(r15, #0)
    if (!p0.new) jump:nt .Lq8pr_tail_prep
}
{
    loop0(.Lq8pr_body, r15)
}
    .falign
.Lq8pr_body:
{
    v0 = vmemu(r0+#0)           /* rp_e: qs[2g][0..31] @ 0..31, qs[2g+1][0..31] @ 34..65 */
    r0 = add(r0, r7)
}
{
    v1 = vmemu(r1+#0)           /* rp_o: qs[2g][0..31] @ 0..31, qs[2g+1][0..31] @ 34..65 */
    r1 = add(r1, r7)
}
{
    v2 = vror(v0, r4)           /* v2[32..63] = qs_e[2g+1][0..31] */
    r8 = memw(r2+#0)            /* rq_e[2g] */
    r9 = memw(r2+#4)            /* rq_e[2g+1] */
    r2 = add(r2, #8)
}
{
    v3 = vror(v1, r4)           /* v3[32..63] = qs_o[2g+1][0..31] */
    v0 = vmux(q0, v0, v2)       /* v0[0..63]  = [qs_e[2g], qs_e[2g+1]] */
    r10 = memw(r3+#0)           /* rq_o[2g] */
    r11 = memw(r3+#4)           /* rq_o[2g+1] */
}
{
    v1 = vmux(q0, v1, v3)       /* v1[0..63]  = [qs_o[2g], qs_o[2g+1]] */
    r3 = add(r3, #8)
    r8 = combine(r8.l, r8.l)
    r9 = combine(r9.l, r9.l)
}
{
    v1 = vror(v1, r5)           /* v1[64..127] = [qs_o[2g], qs_o[2g+1]] */
    r10 = combine(r10.l, r10.l)
    r11 = combine(r11.l, r11.l)
}
{
    v0 = vmux(q1, v0, v1)       /* v0 = [qs_e[2g] | qs_e[2g+1] | qs_o[2g] | qs_o[2g+1]] */
    v4 = vsplat(r8)
}
{
    v9:8.h = vsxt(v0.b)         /* 128 signed weights -> even/odd int16 vectors */
    v5 = vsplat(r9)
}
{
    v6 = vsplat(r10)
    v12 = vmux(q0, v4, v5)      /* halfwords 0..15=rq_e0, 16..63=rq_e1 */
}
{
    v7 = vsplat(r11)
}
{
    v13 = vmux(q2, v6, v7)      /* halfwords 0..47=rq_o0, 48..63=rq_o1 */
}
{
    v12 = vmux(q1, v12, v13)    /* [16*rq_e0, 16*rq_e1, 16*rq_o0, 16*rq_o1] */
}
{
    v8.h = vmpy(v8.h, v12.h):<<1:rnd:sat
}
{
    v9.h = vmpy(v9.h, v12.h):<<1:rnd:sat
}
{
    v9:8 = vshuff(v9, v8, r6)
}
{
    v10.b = vpack(v9.h, v8.h):sat
}
{
    vmem(r20+#0) = v10          /* direct 128B aligned store to w_s8[g][2p..2p+1][0..63]! */
    r20 = add(r20, r14)
}:endloop0

.Lq8pr_tail_prep:
{
    r23 = sub(r19, r15)         /* n_tail = n64 - n_safe (0, 1, or 2) */
    p0 = cmp.gtu(r19, r15)
    if (!p0.new) jump:nt .Lq8pr_done
}
{
    p1 = cmp.gtu(r18, #3)       /* nb_val >= 4 -> row_bytes >= 136 -> pure HVX vmemu(end-128)! */
    if (!p1.new) jump:nt .Lq8pr_tiny_tail
    r12 = mpyi(r18, #34)        /* row_bytes = nb_val * 34 */
}
{
    r12 = add(r12, #-128)       /* end - 128 offset from rp_e / rp_o (>= 8) */
}
{
    r16 = add(r16, r12)         /* base_e = rp_e + row_bytes - 128 */
    r17 = add(r17, r12)         /* base_o = rp_o + row_bytes - 128 */
    loop0(.Lq8pr_tail_loop, r23)
}
    .falign
.Lq8pr_tail_loop:
{
    r12 = sub(r0, r16)          /* rot in {28, 62, 96}: exact offset of qs[2g] inside [end-128..end) */
    v0 = vmemu(r16+#0)          /* ZERO OOB read! strictly inside [rp_e, rp_e + nb_val*34) */
    r0 = add(r0, r7)
}
{
    v1 = vmemu(r17+#0)          /* ZERO OOB read! strictly inside [rp_o, rp_o + nb_val*34) */
    r1 = add(r1, r7)
}
{
    v0 = vror(v0, r12)          /* align qs_e[2g] -> bytes 0..31, qs_e[2g+1] -> bytes 34..65 */
    r8 = memw(r2+#0)
    r9 = memw(r2+#4)
}
{
    v1 = vror(v1, r12)          /* align qs_o[2g] -> bytes 0..31, qs_o[2g+1] -> bytes 34..65 */
    r10 = memw(r3+#0)
    r11 = memw(r3+#4)
}
{
    v2 = vror(v0, r4)
}
{
    v3 = vror(v1, r4)
    v0 = vmux(q0, v0, v2)
}
{
    v1 = vmux(q0, v1, v3)
    r2 = add(r2, #8)
    r3 = add(r3, #8)
    r8 = combine(r8.l, r8.l)
}
{
    v1 = vror(v1, r5)
    r9 = combine(r9.l, r9.l)
    r10 = combine(r10.l, r10.l)
    r11 = combine(r11.l, r11.l)
}
{
    v0 = vmux(q1, v0, v1)
    v4 = vsplat(r8)
}
{
    v9:8.h = vsxt(v0.b)
    v5 = vsplat(r9)
}
{
    v6 = vsplat(r10)
    v12 = vmux(q0, v4, v5)
}
{
    v7 = vsplat(r11)
}
{
    v13 = vmux(q2, v6, v7)
}
{
    v12 = vmux(q1, v12, v13)
}
{
    v8.h = vmpy(v8.h, v12.h):<<1:rnd:sat
}
{
    v9.h = vmpy(v9.h, v12.h):<<1:rnd:sat
}
{
    v9:8 = vshuff(v9, v8, r6)
}
{
    v10.b = vpack(v9.h, v8.h):sat
}
{
    vmem(r20+#0) = v10
    r20 = add(r20, r14)
}:endloop0
{
    jump .Lq8pr_done
}
    /* Tiny synthetic row fallback (nb_val in {1,2,3}, row_bytes < 128): stage valid bytes
     * into dead tmp_512b[0..255] via scalar word copies (0 OOB reads!). */
.Lq8pr_tiny_tail:
{
    r15 = #0                    /* g = 0 */
    v14 = #0
}
.Lq8pr_tiny_grp:
{
    vmem(r21+#0) = v14
    r12 = asl(r15, #1)          /* 2*g */
}
{
    vmem(r21+#1) = v14
    r8 = r21                    /* dst_e */
    r9 = add(r21, #128)         /* dst_o */
}
    /* Copy qs[2g] (32 B) if 2*g < nb_val */
{
    p0 = cmp.gtu(r18, r12)
    if (!p0.new) jump:nt .Lq8pr_tiny_b1
    r10 = r0
    r11 = r1
}
{
    loop0(.Lq8pr_cp0, #32)
}
.Lq8pr_cp0:
{
    r13 = memub(r10++#1)
    r22 = memub(r11++#1)
}
{
    memb(r8++#1) = r13
    memb(r9++#1) = r22
}:endloop0
.Lq8pr_tiny_b1:
{
    r12 = add(r12, #1)          /* 2*g + 1 */
}
{
    p0 = cmp.gtu(r18, r12)
    if (!p0.new) jump:nt .Lq8pr_tiny_run
    r10 = add(r0, #34)
    r11 = add(r1, #34)
}
{
    r8 = add(r21, #34)
    r9 = add(r21, #162)
    loop0(.Lq8pr_cp1, #32)
}
.Lq8pr_cp1:
{
    r13 = memub(r10++#1)
    r22 = memub(r11++#1)
}
{
    memb(r8++#1) = r13
    memb(r9++#1) = r22
}:endloop0
.Lq8pr_tiny_run:
{
    v0 = vmem(r21+#0)
    r0 = add(r0, r7)
    r1 = add(r1, r7)
}
{
    v1 = vmem(r21+#1)
    v2 = vror(v0, r4)
    r8 = memw(r2+#0)
}
{
    v3 = vror(v1, r4)
    v0 = vmux(q0, v0, v2)
    r9 = memw(r2+#4)
    r10 = memw(r3+#0)
}
{
    v1 = vmux(q0, v1, v3)
    r11 = memw(r3+#4)
    r2 = add(r2, #8)
    r3 = add(r3, #8)
}
{
    v1 = vror(v1, r5)
    r8 = combine(r8.l, r8.l)
    r9 = combine(r9.l, r9.l)
    r10 = combine(r10.l, r10.l)
}
{
    v0 = vmux(q1, v0, v1)
    v4 = vsplat(r8)
    r11 = combine(r11.l, r11.l)
}
{
    v9:8.h = vsxt(v0.b)
    v5 = vsplat(r9)
}
{
    v6 = vsplat(r10)
    v12 = vmux(q0, v4, v5)
}
{
    v7 = vsplat(r11)
}
{
    v13 = vmux(q2, v6, v7)
}
{
    v12 = vmux(q1, v12, v13)
}
{
    v8.h = vmpy(v8.h, v12.h):<<1:rnd:sat
}
{
    v9.h = vmpy(v9.h, v12.h):<<1:rnd:sat
}
{
    v9:8 = vshuff(v9, v8, r6)
}
{
    v10.b = vpack(v9.h, v8.h):sat
}
{
    vmem(r20+#0) = v10
    r20 = add(r20, r14)
    r15 = add(r15, #1)
}
{
    p0 = cmp.gtu(r19, r15)
    if (p0.new) jump:t .Lq8pr_tiny_grp
}
.Lq8pr_done:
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
    .size q4_hvx_q8_0_prep_rowpair_v81, .-q4_hvx_q8_0_prep_rowpair_v81


/* =========================================================================
 * Wave-11B (BS-S2): 64-Row Hybrid U8xS8 HMX QSA FlashAttention Kernels
 *   - q4_hmx_quant_act_u8_row_v81 (u8 >= 1 NG-ISA-12 safe)
 *   - q4_hmx_pack_act_64xK_u8_v81
 *   - q4_hmx_fill_i8_bias_hilo_v81 (dual hi+lo 16-bit exact bias + non-FTZ scale)
 *   - q4_hmx_gemm_64x64_g64_u8s8_dual_v81 (PURE HMX — 0 HVX instructions!)
 *   - q4_hmx_gemm_64x64_g64_u8s8_dual_nop_v81 (PURE HMX --nop-perturb-check)
 *   - q4_hmx_epi_u8s8_quad_half_f32_v81 (exact 16-bit pure-HVX quad epilogue)
 * ========================================================================= */

    .p2align 5
    .globl q4_hmx_quant_act_u8_row_v81
    .type  q4_hmx_quant_act_u8_row_v81, @function
q4_hmx_quant_act_u8_row_v81:
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
    p2 = cmp.eq(r0, #0)
    r13 = #0
}
{
    r8 = ##0x80808080           /* u8 zero-point 128 */
    r9 = lsr(r1, #1)            /* n_pairs = ng / 2 (128 B per pair) */
}
{
    v28 = vsplat(r8)
    if (!p2) jump:t .Lbs2_qact_u8_nonnull
}
{
    p1 = cmp.gtu(r9, #0)
    if (!p1.new) jumpr:nt r31
}
{
    loop0(.Lbs2_qact_u8_pad_loop, r9)
}
    .falign
.Lbs2_qact_u8_pad_loop:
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

.Lbs2_qact_u8_nonnull:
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
    r15 = ##0x3C010204          /* 1.0f / 127.0f */
    loop0(.Lbs2_qact_u8_pair_loop, r9)
}
    .falign
.Lbs2_qact_u8_pair_loop:
    /* ---- Group A (even, 64 floats -> v16.h) ---- */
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
    v16.h = vpack(v6.w, v5.w):sat
}
    /* ---- Group B (odd, 64 floats -> v17.h) ---- */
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
    v17.h = vpack(v6.w, v5.w):sat
}
{
    v7.b = vpack(v17.h, v16.h):sat
}
{
    v7 = vxor(v7, v28)          /* +128 -> u8 in [1..255] */
}
{
    vmemu(r2++#1) = v7
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_quant_act_u8_row_v81, .-q4_hmx_quant_act_u8_row_v81


    .p2align 5
    .globl q4_hmx_pack_act_64xK_u8_v81
    .type  q4_hmx_pack_act_64xK_u8_v81, @function
q4_hmx_pack_act_64xK_u8_v81:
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
    loop1(.Lbs2_pack_u8_outer, #16)
}
    .falign
.Lbs2_pack_u8_outer:
{
    r8  = r0
    r9  = add(r0, r4)
    r12 = r1
}
{
    r10 = add(r9, r4)
}
{
    r11 = add(r10, r4)
    loop0(.Lbs2_pack_u8_inner, r3)
}
    .falign
.Lbs2_pack_u8_inner:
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
    r0 = add(r0, r5)
    r1 = add(r1, #128)
}:endloop1
{
    jumpr r31
}
    .size q4_hmx_pack_act_64xK_u8_v81, .-q4_hmx_pack_act_64xK_u8_v81


    .p2align 5
    .globl q4_hmx_fill_i8_bias_hilo_v81
    .type  q4_hmx_fill_i8_bias_hilo_v81, @function
q4_hmx_fill_i8_bias_hilo_v81:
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
    .size q4_hmx_fill_i8_bias_hilo_v81, .-q4_hmx_fill_i8_bias_hilo_v81


    .p2align 5
    .globl q4_hmx_gemm_64x64_g64_u8s8_dual_v81
    .type  q4_hmx_gemm_64x64_g64_u8s8_dual_v81, @function
q4_hmx_gemm_64x64_g64_u8s8_dual_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    r5 = #0x107C                /* act_ctrl: 4,096 B (64 rows x 64 K U8) | 0x7C */
    r6 = #0x07FF                /* wgt_ctrl: 2,048 B - 1 (64 K x 32 cols S8) */
}
{
    r7  = #0
    r11 = #2048
    r12 = #4096
    r13 = #1                    /* cvt.ub RETAIN_ACC */
}
{
    r14 = #2                    /* cvt.ub MOD256 + CLEAR_ACC */
    loop0(.Lbs2_hmx_u8s8_64_loop, r4)
}
    .falign
.Lbs2_hmx_u8s8_64_loop:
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
    cvt.ub = acc(r13)
}
{
    mxmem(r2, r7) = cvt         /* out_L_hi */
}
{
    bias = mxmem2(r10)          /* bias_L_lo */
    r3 = add(r3, #512)          /* bias_R_hi */
}
{
    cvt.ub = acc(r14)
}
{
    mxmem(r9, r7) = cvt         /* out_L_lo */
    r2 = add(r2, r12)           /* out_R_hi */
}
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
    cvt.ub = acc(r13)
}
{
    mxmem(r2, r7) = cvt         /* out_R_hi */
}
{
    bias = mxmem2(r10)          /* bias_R_lo */
    r3 = add(r3, #512)          /* next group bias_L_hi */
}
{
    cvt.ub = acc(r14)
}
{
    mxmem(r9, r7) = cvt         /* out_R_lo */
    r2 = add(r2, r12)           /* next group out_L_hi */
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_gemm_64x64_g64_u8s8_dual_v81, .-q4_hmx_gemm_64x64_g64_u8s8_dual_v81


    .p2align 5
    .globl q4_hmx_gemm_64x64_g64_u8s8_dual_nop_v81
    .type  q4_hmx_gemm_64x64_g64_u8s8_dual_nop_v81, @function
q4_hmx_gemm_64x64_g64_u8s8_dual_nop_v81:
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
    r13 = #1
}
{
    r14 = #2
    loop0(.Lbs2_hmx_u8s8_64_nop_loop, r4)
}
    .falign
.Lbs2_hmx_u8s8_64_nop_loop:
{
    r8  = add(r1, r11)
    r9  = add(r2, r11)
    mxclracc
}
{ nop }
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r1, r6)
    r10 = add(r3, #256)
}
{ nop }
{ bias = mxmem2(r3) }
{ nop }
{ cvt.ub = acc(r13) }
{ nop }
{ mxmem(r2, r7) = cvt }
{ nop }
{
    bias = mxmem2(r10)
    r3 = add(r3, #512)
}
{ nop }
{ cvt.ub = acc(r14) }
{ nop }
{
    mxmem(r9, r7) = cvt
    r2 = add(r2, r12)
}
{ nop }
{
    r9  = add(r2, r11)
    r10 = add(r3, #256)
    mxclracc
}
{ nop }
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r8, r6)
    r0 = add(r0, r12)
    r1 = add(r1, r12)
}
{ nop }
{ bias = mxmem2(r3) }
{ nop }
{ cvt.ub = acc(r13) }
{ nop }
{ mxmem(r2, r7) = cvt }
{ nop }
{
    bias = mxmem2(r10)
    r3 = add(r3, #512)
}
{ nop }
{ cvt.ub = acc(r14) }
{ nop }
{
    mxmem(r9, r7) = cvt
    r2 = add(r2, r12)
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_gemm_64x64_g64_u8s8_dual_nop_v81, .-q4_hmx_gemm_64x64_g64_u8s8_dual_nop_v81


    .p2align 5
    .globl q4_hmx_epi_u8s8_quad_half_f32_v81
    .type  q4_hmx_epi_u8s8_quad_half_f32_v81, @function
q4_hmx_epi_u8s8_quad_half_f32_v81:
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
    v24 = vxor(v24, v24)
    v25 = vxor(v25, v25)
}
{
    v26 = vxor(v26, v26)
    v27 = vxor(v27, v27)
    loop0(.Lbs2_epi_q_loop, r10)
}
    .falign
.Lbs2_epi_q_loop:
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
    v18 = vsplat(r11)
    v19 = vsplat(r12)
}
{
    v7:6.uw = vzxt(v4.uh)       /* v6 = r0[0..31], v7 = r2[0..31] */
    v20 = vsplat(r13)
    v21 = vsplat(r14)
}
{
    v9:8.uw = vzxt(v5.uh)       /* v8 = r1[0..31], v9 = r3[0..31] */
    v10.qf32 = vmpy(v16.sf, v18.sf)
}
{
    v11.qf32 = vmpy(v16.sf, v19.sf)
    v6.w = vsub(v6.w, v28.w)
    v7.w = vsub(v7.w, v28.w)
}
{
    v12.qf32 = vmpy(v16.sf, v20.sf)
    v8.w = vsub(v8.w, v28.w)
    v9.w = vsub(v9.w, v28.w)
}
{
    v13.qf32 = vmpy(v16.sf, v21.sf)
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

{
    v24.sf = v24.qf32
    v25.sf = v25.qf32
}
{
    v26.sf = v26.qf32
    v27.sf = v27.qf32
    if (!p0) jump .Lbs2_epi_q_store
}
{
    p1 = cmp.gtu(r20, #0)
    if (!p1.new) jump:nt .Lbs2_epi_q_acc1
}
{ v0 = vmemu(r20+#0) }
{ v24.qf32 = vadd(v24.sf, v0.sf) }
{ v24.sf = v24.qf32 }
.Lbs2_epi_q_acc1:
{
    p1 = cmp.gtu(r21, #0)
    if (!p1.new) jump:nt .Lbs2_epi_q_acc2
}
{ v1 = vmemu(r21+#0) }
{ v25.qf32 = vadd(v25.sf, v1.sf) }
{ v25.sf = v25.qf32 }
.Lbs2_epi_q_acc2:
{
    p1 = cmp.gtu(r22, #0)
    if (!p1.new) jump:nt .Lbs2_epi_q_acc3
}
{ v2 = vmemu(r22+#0) }
{ v26.qf32 = vadd(v26.sf, v2.sf) }
{ v26.sf = v26.qf32 }
.Lbs2_epi_q_acc3:
{
    p1 = cmp.gtu(r23, #0)
    if (!p1.new) jump:nt .Lbs2_epi_q_store
}
{ v3 = vmemu(r23+#0) }
{ v27.qf32 = vadd(v27.sf, v3.sf) }
{ v27.sf = v27.qf32 }

.Lbs2_epi_q_store:
{
    p1 = cmp.gtu(r20, #0)
    if (!p1.new) jump:nt .Lbs2_epi_q_st1
}
{ vmemu(r20+#0) = v24 }
.Lbs2_epi_q_st1:
{
    p1 = cmp.gtu(r21, #0)
    if (!p1.new) jump:nt .Lbs2_epi_q_st2
}
{ vmemu(r21+#0) = v25 }
.Lbs2_epi_q_st2:
{
    p1 = cmp.gtu(r22, #0)
    if (!p1.new) jump:nt .Lbs2_epi_q_st3
}
{ vmemu(r22+#0) = v26 }
.Lbs2_epi_q_st3:
{
    p1 = cmp.gtu(r23, #0)
    if (!p1.new) jump:nt .Lbs2_epi_q_ret
}
{ vmemu(r23+#0) = v27 }
.Lbs2_epi_q_ret:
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
    .size q4_hmx_epi_u8s8_quad_half_f32_v81, .-q4_hmx_epi_u8s8_quad_half_f32_v81


/* ============================================================================
 * Wave-12 (Arm 30a, Harmony V5-A): Native FITQ-t4 (Q3, 4.0 bpw) Dense +
 *   Full-K Chained W8A16 (:2x1) Deep-HMX Kernels (v81 & v79, 0 inner spills!)
 *
 *   1. q4_hvx_fitq_t4_unpack_crot_sym_v81  (zero-transpose croton + sum_w/l2_w,
 *                                           supports 8T K-split via n_kt_packed)
 *   2. q4_hmx_quant_act_u16_full_v81       (global U16 [1..65535] + sum_a16 + l2_a)
 *   3. q4_hmx_build_fitq_bias_w8a16_v81    (32-row HVX CS p_cs + W8A16 bias + non-FTZ s_row)
 *   4. q4_hmx_epi_fitq_w8a16_tile_v81      (single-drain 32x32 W8A16 epilogue)
 *   5. q4_hvx_deswizzle_512_f32_v81        (16x32 HVX vshuff deswizzle)
 * ============================================================================ */

.macro Q4_V5A_T4_EMIT_ROW_SYM
{
    v20.b = vsub(v15.b, v16.b)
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

.macro Q4_V5A_T4_UNPACK_STEP_SYM ph, t0A, t1A, t0B, t1B, wp, wc, has_prev, do_ld_c, do_ld_f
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
{
.if \ph == 3
    \t1A\().w += vmpyie(\wc\().w, v6.uh)
.else
    \t1A\().w += vmpyie(v7.w, v6.uh)
.endif
    \t1B = vand(\t1B, v0)
    \t0B\().w = vadd(\t0B\().w, v13.w)
}
{
.if \has_prev
    v20.b = vsub(v15.b, v16.b)
.endif
    v15.w = vadd(\t0B\().w, \t1B\().w)
    v14 = vand(v12, v1)
.if \has_prev
    v18 = vmem(r2+#0)
.endif
}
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

.macro Q4_V5A_T4_UNPACK_PHASE_SYM ph, k0_imm, k1_imm, crot_off
{
    r0  = r18
    r14 = r19
    r1  = add(r20, #\crot_off)
    r5  = ##\k0_imm
}
{
    v5 = vsplat(r5)
    r6 = ##\k1_imm
    r2 = r22
    r3 = r23
}
{
    v6 = vsplat(r6)
.if \ph < 3
    v2 = vmem(r13+#0)
.else
    v4 = vmem(r14++#1)
.endif
.if \ph == 0
    r7 = ##0x03030303
.elseif \ph == 1
    r7 = ##0x0C0C0C0C
.endif
}
{
    v3 = vmem(r0++#1)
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
    v4 = vmem(r14++#1)
}
{
    v10.w += vmpyie(v3.w, v5.uh)
    v2 = vmem(r0++#1)
}
{
    v11.w += vmpyie(v3.w, v6.uh)
}
.else
{
.if \ph == 0
    v7.uw = vlsr(v3.uw, r10)
    v12 = vmem(r14++#1)
.elseif \ph == 1
    v7.uw = vlsr(v3.uw, r9)
    v12 = vmem(r14++#1)
.else
    v7.uw = vlsr(v3.uw, r8)
    v4 = vmem(r14++#1)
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
    v4 = vmem(r14++#1)
.endif
}
{
    v10.w += vmpyie(v7.w, v5.uh)
    v2 = vmem(r0++#1)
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
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v8,  v9,  v10, v11, v3, v2, 0, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v8,  v9,  v10, v11, v3, v2, 1, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v8,  v9,  v10, v11, v3, v2, 1, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v8,  v9,  v10, v11, v3, v2, 1, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v8,  v9,  v10, v11, v3, v2, 1, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v8,  v9,  v10, v11, v3, v2, 1, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v8,  v9,  v10, v11, v3, v2, 1, 1, 1
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v10, v11, v8,  v9,  v2, v3, 1, 1, 1
.if \ph < 2
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v8,  v9,  v10, v11, v3, v2, 1, 0, 1
.else
    Q4_V5A_T4_UNPACK_STEP_SYM \ph, v8,  v9,  v10, v11, v3, v2, 1, 0, 0
.endif
    Q4_V5A_T4_EMIT_ROW_SYM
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
    Q4_V5A_T4_EMIT_ROW_SYM
.endm

/* void q4_hvx_fitq_t4_unpack_crot_sym_v81(const uint32_t *tiles [r0],
 *                                         uint8_t *wgt_crot [r1],
 *                                         uint32_t n_kt_packed [r2],
 *                                         int32_t *sum_w_512 [r3],
 *                                         uint32_t *l2_w_512 [r4]);
 *   n_kt_packed = n_kt_slice | (n_kt_tot << 16); if n_kt_tot == 0, uses n_kt_slice. */
    .p2align 5
    .globl q4_hvx_fitq_t4_unpack_crot_sym_v81
    .type  q4_hvx_fitq_t4_unpack_crot_sym_v81, @function
q4_hvx_fitq_t4_unpack_crot_sym_v81:
{
    r6 = and(r2, ##0xFFFF)      /* n_kt_slice */
    r7 = lsr(r2, #16)           /* n_kt_tot (0 => n_kt_slice) */
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.eq(r7, #0)
}
{
    allocframe(#40)
    r7 = mux(p1, r6, r7)        /* effective n_kt_tot */
    r5 = #16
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
    r21 = asl(r7, #9)           /* tile_stride = n_kt_tot * 512 B = K_in * 32 B */
    r22 = r3                    /* sum_w_512 */
    r23 = r4                    /* l2_w_512 */
    r24 = r6                    /* n_kt_slice loop counter */
}
{
    v0 = vxor(v0, v0)
    r0 = r22
    r1 = r23
    loop0(.Lv5a_zero_t4_sym, r5)
}
    .falign
.Lv5a_zero_t4_sym:
{
    vmem(r0++#1) = v0
}
{
    vmem(r1++#1) = v0
}:endloop0
{
    r4  = ##0x01010101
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
    loop0(.Lv5a_kt_t4_sym, r24)
}
    .falign
.Lv5a_kt_t4_sym:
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
    Q4_V5A_T4_UNPACK_PHASE_SYM 0, 0xA4B0A0D3, 0xCA260199, 0
    Q4_V5A_T4_UNPACK_PHASE_SYM 1, 0x56A38BFB, 0xE0A3BAE7, 128
    Q4_V5A_T4_UNPACK_PHASE_SYM 2, 0x67BC822D, 0x30541CA5, 256
    Q4_V5A_T4_UNPACK_PHASE_SYM 3, 0xED744423, 0x6764AA37, 384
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
    .size q4_hvx_fitq_t4_unpack_crot_sym_v81, .-q4_hvx_fitq_t4_unpack_crot_sym_v81


/* void q4_hmx_quant_act_u16_full_v81(const float *src_f32 [r0],
 *                                    uint32_t k_mult128 [r1],
 *                                    uint16_t *dst_u16 [r2],
 *                                    float *sx_out [r3],
 *                                    int32_t *sum_a16_out [r4],
 *                                    float *l2_a_f32_out [r5]);
 *   Global per-row U16 [1..65535] quantizer for W8A16 (:2x1) over full K +
 *   exact int32 sum_a16 and float l2_a = sum((a16/256)^2). 24 B frame, 0 spills. */
    .p2align 5
    .globl q4_hmx_quant_act_u16_full_v81
    .type  q4_hmx_quant_act_u16_full_v81, @function
q4_hmx_quant_act_u16_full_v81:
{
    p0 = cmp.gtu(r1, #127)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#24)
    r6 = lsr(r1, #6)
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
}
{
    memd(r29+#16) = r21:20
    r16 = r0
    r17 = r6
    r18 = r2
}
{
    r19 = r3
    r20 = r4
    r21 = r5
    r7  = ##0x7FFFFFFF
}
{
    v24 = vsplat(r7)
    v2  = vxor(v2, v2)
    r0  = r16
    loop0(.Lv5a_qu16_amax, r17)
}
    .falign
.Lv5a_qu16_amax:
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
{ r4 = vextract(v2, r13) }
{
    r14 = ##0x46FFFE00          /* 32767.0f */
    r15 = ##0x3C000100          /* 256.0f / 32767.0f */
}
{
    p1  = cmp.eq(r4, #0)
    r5  = ##0x3F800000
    r12 = sfmpy(r4, r15)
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
    memw(r19+#0) = r12
}
{
    v4  = vsplat(r6)
    r5  = ##32767
}
{
    r6  = ##-32767
    r7  = ##0x4B400000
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
    v28 = vsplat(r8)
    v22 = vxor(v22, v22)
    v23 = vxor(v23, v23)
}
{
    v29 = vsplat(r9)
    r0  = r16
    loop0(.Lv5a_qu16_p2, r17)
}
    .falign
.Lv5a_qu16_p2:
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
    v16 = vxor(v16, v28)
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
    .size q4_hmx_quant_act_u16_full_v81, .-q4_hmx_quant_act_u16_full_v81


/* ============================================================================
 * void q4_hmx_build_fitq_bias_w8a16_v81(uint32_t *bias_256b [r0],
 *                                       const int32_t *sum_w_32 [r1],
 *                                       const uint32_t *l2_w_32 [r2],
 *                                       const uint32_t *srow_h32 [r3],
 *                                       float *sc_dc_64 [r4],
 *                                       const float *params_2 [r5]);
 *   32-row HVX W8A16 Cauchy-Schwarz bias + non-FTZ FP16 s_row scale builder!
 *   params_2[0] = 1.0001f * max_norm_a, params_2[1] = hdr->unit_f32.
 *   sc_dc_64[0..31] = sc_eff = ldexp(s_row * unit, p),
 *   sc_dc_64[32..63] = dc_eff = s_row * unit.
 *   0 B frame, 0 spills, 0 branches, 0 libm, overflow-proof IEEE-754 shift p!
 * ============================================================================ */
    .p2align 5
    .globl q4_hmx_build_fitq_bias_w8a16_v81
    .type  q4_hmx_build_fitq_bias_w8a16_v81, @function
q4_hmx_build_fitq_bias_w8a16_v81:
{
    v0 = vmem(r2+#0)            /* l2_w[0..31] (exact u32 < 2^22) */
    r6 = memw(r5+#0)            /* c_norm = 1.0001f * max_norm_a */
    r8 = #1
}
{
    v1 = vmem(r1+#0)            /* sum_w[0..31] */
    r7 = memw(r5+#4)            /* unit_f32 */
    v2.sf = v0.w                /* x = (float)l2_w */
    v15 = vxor(v15, v15)        /* zero vector */
}
{
    q0 = vcmp.gt(v0.w, v15.w)   /* l2_w > 0 */
    v3.uw = vlsr(v2.uw, r8)     /* bits(x) >> 1 */
    r9  = ##0x5F375A86          /* Quake III rsqrt magic */
}
{
    r10 = ##0x3F000000          /* 0.5f */
    v4 = vsplat(r9)
}
{
    r11 = ##0x3FC00000          /* 1.5f */
    v5 = vsplat(r10)            /* 0.5f */
}
{
    v6 = vsplat(r11)            /* 1.5f */
    v3.w = vsub(v4.w, v3.w)     /* y0 */
}
{ v4.qf32 = vmpy(v2.sf, v5.sf) } /* xh = 0.5f * x */
{ v4.sf = v4.qf32; v7.qf32 = vmpy(v3.sf, v3.sf) } /* NR1: y0*y0 */
{ v7.sf = v7.qf32 }
{ v7.qf32 = vmpy(v4.sf, v7.sf) } /* xh*y0*y0 */
{ v7.sf = v7.qf32 }
{ v7.qf32 = vsub(v6.sf, v7.sf) } /* 1.5 - xh*y0*y0 */
{ v7.sf = v7.qf32 }
{ v3.qf32 = vmpy(v3.sf, v7.sf) } /* y1 */
{ v3.sf = v3.qf32 }
{ v7.qf32 = vmpy(v3.sf, v3.sf) } /* NR2: y1*y1 */
{ v7.sf = v7.qf32 }
{ v7.qf32 = vmpy(v4.sf, v7.sf) } /* xh*y1*y1 */
{ v7.sf = v7.qf32 }
{ v7.qf32 = vsub(v6.sf, v7.sf) } /* 1.5 - xh*y1*y1 */
{ v7.sf = v7.qf32 }
{ v3.qf32 = vmpy(v3.sf, v7.sf) } /* y2 */
{ v3.sf = v3.qf32; v4 = vsplat(r6) } /* v4 = c_norm */
{ v3.qf32 = vmpy(v2.sf, v3.sf); r12 = ##0x40C00000 } /* sqrt_l2 = x*y2; r12 = 6.0f */
{ v3.sf = v3.qf32; v5 = vsplat(r12) } /* v5 = 6.0f */
{ v3 = vmux(q0, v3, v15) }      /* exact 0 when l2_w == 0 */
{ v3.qf32 = vmpy(v3.sf, v4.sf); r13 = #23; r14 = #141 } /* prod = c_norm * sqrt_l2 */
{ v3.qf32 = vadd(v3.qf32, v5.sf); r15 = #15; v4 = vsplat(r14) } /* f = prod + 6.0f */
{ v3.sf = v3.qf32; v5 = vsplat(r15) }
{ v3.uw = vlsr(v3.uw, r13) }    /* IEEE-754 biased exponent of (prod + 6.0f) */
{ v3.w = vsub(v3.w, v4.w) }     /* exp_biased - 141 = floor(log2(f)) - 14 */
{ v3.w = vmax(v3.w, v15.w) }
{ v11.w = vmin(v3.w, v5.w); r6 = #16; r9 = ##32768 } /* v11 = p in [0..15] */
{ v2 = vsplat(r6); v4 = vsplat(r8); r10 = #7; r11 = #10 }
{ v5 = vsplat(r9); v6.w = vsub(v2.w, v11.w); v7.w = vasl(v1.w, r10) }
{ v6.w = vasl(v6.w, r11); v8.w = vasl(v4.w, v11.w) }
{ v9.w = vasl(v5.w, v11.w); v8.w = vasr(v8.w, r8) }
{
    vmem(r0+#0) = v6            /* bias[0..31] = (16 - p) << 10 */
    v9.w = vadd(v9.w, v8.w)     /* (32768 << p) + half_r */
    v0 = vmem(r3+#0)            /* srow_h32[0..31] */
}
{
    v9.w = vsub(v9.w, v7.w)     /* ib = (32768 << p) + half_r - (sum_w << 7) */
    r6 = ##0x00008000
}
{
    vmem(r0+#1) = v9            /* bias[32..63] */
    v1 = vsplat(r6)
    r8 = ##0x00007FFF
}
    /* Exact non-FTZ IEEE-754 FP16 -> FP32 decode (NG-ISA-11b) + dc_eff & sc_eff */
{ v2 = vsplat(r8); r9 = ##0x00000400 }
{ v3 = vand(v0, v1); v4 = vand(v0, v2); r10 = ##0x0001C000 }
{ v5 = vsplat(r9); r12 = ##0x3F000000 }
{ v6 = vsplat(r10); r6 = #16; r11 = #13 }
{ v8 = vsplat(r12); r14 = ##0x3F800000 }
{ v3.w = vasl(v3.w, r6); v7.w = vadd(v4.w, v6.w) }
{ v7.w = vasl(v7.w, r11); v10 = vor(v8, v4) }
{ q0 = vcmp.gt(v5.w, v4.w); v9 = vsplat(r14) }
{ v10.qf32 = vsub(v10.sf, v8.sf); v13 = vsplat(r7) } /* v13 = unit_f32 */
{ v10.sf = v10.qf32; v12.w = vasl(v11.w, r13) }      /* p << 23 */
{ v14 = vmux(q0, v10, v7); v12.w = vadd(v12.w, v9.w) } /* v12 = 2^p as IEEE-754 f32 */
{ v14 = vor(v14, v3) }                               /* exact non-FTZ s_row f32 */
{ v14.qf32 = vmpy(v14.sf, v13.sf) }                  /* dc_eff = s_row * unit_f32 */
{ v14.sf = v14.qf32 }
{ v15.qf32 = vmpy(v14.sf, v12.sf); vmemu(r4+#1) = v14 } /* sc_eff = dc_eff * 2^p; store dc_eff */
{ v15.sf = v15.qf32 }
{
    vmemu(r4+#0) = v15          /* store sc_eff[0..31] */
    jumpr r31
}
    .size q4_hmx_build_fitq_bias_w8a16_v81, .-q4_hmx_build_fitq_bias_w8a16_v81


/* void q4_hmx_epi_fitq_w8a16_tile_v81(const uint16_t *out_u16_2k [r0],
 *                                     const float *sc_eff_32 [r1],
 *                                     const float *dc_eff_32 [r2],
 *                                     const q4_fitq_epi_args_t *args [r3]);
 *   Single-drain 32-row x 32-col W8A16 (:2x1) FITQ-t4 epilogue for tile T_r.
 *   16 row-pairs x 2 tokens = 32 tokens. 16 B frame, 0 inner spills, 0 calls. */
    .p2align 5
    .globl q4_hmx_epi_fitq_w8a16_tile_v81
    .type  q4_hmx_epi_fitq_w8a16_tile_v81, @function
q4_hmx_epi_fitq_w8a16_tile_v81:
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
    r7 = memw(r3+#12)           /* tile_r (0..15) */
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
    .size q4_hmx_epi_fitq_w8a16_tile_v81, .-q4_hmx_epi_fitq_w8a16_tile_v81


/* void q4_hmx_epi_fitq_w8a16_rowpair_v81(const uint16_t *out_rp_tr0 [r0],
 *                                        const float    *sc_dc_band [r1],
 *                                        const float    *sx_pair    [r2],
 *                                        const float    *dc_pair    [r3],
 *                                        float          *dst_swz_2  [r4]);
 *   Fused single-row-pair (2 tokens x 512 cols across tr=0..15) W8A16 (:2x1) FITQ-t4
 *   epilogue writing directly into a 4 KiB L1D-hot dst_swz_2[2][512] (ZERO dst_swz DDR
 *   bounce, eliminates inter-epi1/epi2 barrier!). 0 B stack frame, 0 spills, 0 calls. */
    .p2align 5
    .globl q4_hmx_epi_fitq_w8a16_rowpair_v81
    .type  q4_hmx_epi_fitq_w8a16_rowpair_v81, @function
q4_hmx_epi_fitq_w8a16_rowpair_v81:
{
    r10 = memw(r2+#0)           /* sx[0] */
    r11 = memw(r2+#4)           /* sx[1] */
    r8  = ##32768
}
{
    r12 = memw(r3+#0)           /* dc[0] */
    r13 = memw(r3+#4)           /* dc[1] */
    r5  = add(r4, #2048)        /* dst_swz_2[1] */
    r6  = #2048                 /* out_crot stride between tr and tr+1 */
}
{
    v20 = vsplat(r10)           /* sx0 */
    v21 = vsplat(r11)           /* sx1 */
    r7  = #16                   /* 16 tiles tr=0..15 */
}
{
    v22 = vsplat(r12)           /* dc0 */
    v23 = vsplat(r13)           /* dc1 */
}
{
    v28 = vsplat(r8)            /* 32768 */
    loop0(.Lv5a_earp_loop, r7)
}
    .falign
.Lv5a_earp_loop:
{ v0 = vmem(r0+#0); r0 = add(r0, r6) }
{ v30 = vmem(r1++#1); v3:2.uw = vzxt(v0.uh) }
{ v31 = vmem(r1++#1); v2.w = vsub(v2.w, v28.w); v3.w = vsub(v3.w, v28.w) }
{ v2.sf = v2.w; v3.sf = v3.w }
{ v2.qf32 = vmpy(v2.sf, v30.sf) }
{ v4.qf32 = vmpy(v22.sf, v31.sf) }
{ v3.qf32 = vmpy(v3.sf, v30.sf); v2.qf32 = vadd(v2.qf32, v4.qf32) }
{ v5.qf32 = vmpy(v23.sf, v31.sf); v2.sf = v2.qf32 }
{ v2.qf32 = vmpy(v2.sf, v20.sf); v3.qf32 = vadd(v3.qf32, v5.qf32) }
{ v3.sf = v3.qf32; v2.sf = v2.qf32 }
{ v3.qf32 = vmpy(v3.sf, v21.sf); vmem(r4++#1) = v2 }
{ v3.sf = v3.qf32 }
{ vmem(r5++#1) = v3 }:endloop0
{
    jumpr r31
}
    .size q4_hmx_epi_fitq_w8a16_rowpair_v81, .-q4_hmx_epi_fitq_w8a16_rowpair_v81


/* void q4_hvx_deswizzle_512_f32_v81(const float *src_swz [r0], float *dst_512 [r1]);
 *   Exact 16x32 HVX vshuff transpose: src_swz[r*32 + lane] -> dst[lane*16 + r].
 *   0 B frame, 0 spills, 0 calls. */
.macro Q4_V5A_DESWIZ_S0 vlo, vhi
{ \vlo = vmemu(r0++#1) }
{ \vhi = vmemu(r0++#1) }
{ vshuff(\vhi, \vlo, r6) }
.endm

.macro Q4_V5A_DESWIZ_S3 vlo, vhi
{ vshuff(\vhi, \vlo, r9) }
{ vmemu(r1++#1) = \vlo }
{ vmemu(r1++#1) = \vhi }
.endm

    .p2align 5
    .globl q4_hvx_deswizzle_512_f32_v81
    .type  q4_hvx_deswizzle_512_f32_v81, @function
q4_hvx_deswizzle_512_f32_v81:
{ r6 = #-4; r7 = #-8; r8 = #-16; r9 = #-32 }
    Q4_V5A_DESWIZ_S0 v0, v8
    Q4_V5A_DESWIZ_S0 v1, v9
    Q4_V5A_DESWIZ_S0 v2, v10
    Q4_V5A_DESWIZ_S0 v3, v11
    Q4_V5A_DESWIZ_S0 v4, v12
    Q4_V5A_DESWIZ_S0 v5, v13
    Q4_V5A_DESWIZ_S0 v6, v14
    Q4_V5A_DESWIZ_S0 v7, v15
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
    Q4_V5A_DESWIZ_S3 v0,  v4
    Q4_V5A_DESWIZ_S3 v2,  v6
    Q4_V5A_DESWIZ_S3 v1,  v5
    Q4_V5A_DESWIZ_S3 v3,  v7
    Q4_V5A_DESWIZ_S3 v8,  v12
    Q4_V5A_DESWIZ_S3 v10, v14
    Q4_V5A_DESWIZ_S3 v9,  v13
    Q4_V5A_DESWIZ_S3 v11, v15
{ jumpr r31 }
    .size q4_hvx_deswizzle_512_f32_v81, .-q4_hvx_deswizzle_512_f32_v81


/* ============================================================================
 * Wave-13 (Arm 31a, Harmony V5-B): Zero-Transpose FITQ SyAv (t2, t2p5, t3) ->
 * Hexagon W8A16 Deep-HMX weight.b Croton Unpack + Fused sum_w / l2_w Kernels
 *   - Unified K-split ABI matching q4_hvx_fitq_t4_unpack_crot_sym_v81:
 *       void q4_hvx_fitq_{t2,t2p5,t3}_unpack_crot_s8_v81(
 *           const uint32_t *tiles [r0], uint8_t *wgt_crot [r1],
 *           uint32_t n_kt_packed [r2], int32_t *sum_w_512 [r3],
 *           uint32_t *l2_w_512 [r4]);
 *     where n_kt_packed = n_kt_slice | (n_kt_tot << 16); if n_kt_tot == 0, uses n_kt_slice.
 *   - Decodes u8 SyAv weights q in [0..255], converts to centered s8 = q ^ 0x80 = q - 128,
 *     stores 4 contiguous 128B HMX weight.b croton vectors per row (512 B/tile/kt),
 *     and accumulates exact int32 sum_w[512] & uint32 l2_w[512].
 *   - 32 B frame, 0 inner spills, 0 calls, 0 banned IEEE ops.
 * ============================================================================ */

.macro Q4_V5B_T2_CROT_ROW wp, wc, do_ld
{
    v10.w = vmpyieo(\wc\().h, v3.h)
    v7.uw = vlsr(\wc\().uw, r10)
    v8.uw = vlsr(\wc\().uw, r9)
    v18 = vmem(r21+#0)              /* load sum_w[r] */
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
    v19 = vmem(r22+#0)              /* load l2_w[r] */
}
{
    v11.w += vmpyie(v7.w, v0.uh)
    v10.w += vasl(v14.w, r11)
    v9.w += vasl(\wp\().w, r10)
}
{
    v12.w = vmpyieo(v8.h, v1.h)
    v10.w = vadd(v10.w, v14.w)      /* u8 q3 */
    v14 = vand(v11, v4)
}
{
    v12.w += vmpyie(v8.w, v1.uh)
    v11.w += vasl(v14.w, r11)
    v10 = vxor(v10, v16)            /* s8 q3 = q3 ^ 0x80 */
}
{
    v13.w = vmpyieo(v9.h, v2.h)
    v11.w = vadd(v11.w, v14.w)      /* u8 q0 */
    v15 = vand(v12, v4)
.if \do_ld
    \wp = vmem(r0++#1)
.endif
}
{
    v13.w += vmpyie(v9.w, v2.uh)
    v12.w += vasl(v15.w, r11)
    v11 = vxor(v11, v16)            /* s8 q0 = q0 ^ 0x80 */
}
{
    v12.w = vadd(v12.w, v15.w)      /* u8 q1 */
    v14 = vand(v13, v4)
    vmem(r20+#0) = v11              /* store HMX croton k+0..3 */
}
{
    v18.w += vrmpy(v11.b, v17.b)
    v12 = vxor(v12, v16)            /* s8 q1 */
    v13.w += vasl(v14.w, r11)
}
{
    v19.w += vrmpy(v11.b, v11.b)
    v13.w = vadd(v13.w, v14.w)      /* u8 q2 */
    vmem(r20+#1) = v12              /* store HMX croton k+4..7 */
}
{
    v18.w += vrmpy(v12.b, v17.b)
    v13 = vxor(v13, v16)            /* s8 q2 */
}
{
    v19.w += vrmpy(v12.b, v12.b)
    vmem(r20+#2) = v13              /* store HMX croton k+8..11 */
}
{
    v18.w += vrmpy(v13.b, v17.b)
    vmem(r20+#3) = v10              /* store HMX croton k+12..15 */
}
{
    v19.w += vrmpy(v13.b, v13.b)
    r20 = add(r20, r16)             /* advance to tile T_{r+1} */
}
{
    v18.w += vrmpy(v10.b, v17.b)
}
{
    v19.w += vrmpy(v10.b, v10.b)
    vmem(r21++#1) = v18             /* store sum_w[r] */
}
{
    vmem(r22++#1) = v19             /* store l2_w[r] */
}
.endm

    .p2align 5
    .globl q4_hvx_fitq_t2_unpack_crot_s8_v81
    .type  q4_hvx_fitq_t2_unpack_crot_s8_v81, @function
q4_hvx_fitq_t2_unpack_crot_s8_v81:
{
    r6 = and(r2, ##0xFFFF)          /* n_kt_slice */
    r7 = lsr(r2, #16)               /* n_kt_tot (0 => n_kt_slice) */
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.eq(r7, #0)
}
{
    allocframe(#32)
    r7 = mux(p1, r6, r7)            /* effective n_kt_tot */
    r5 = r3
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
    v18 = vxor(v18, v18)
    r16 = asl(r7, #9)               /* tile_stride = n_kt_tot * 512 B */
    r17 = r1                        /* dst_base cursor (+512 per kt) */
    r18 = r3                        /* sum_w base */
}
{
    r19 = r4                        /* l2_w base */
    r23 = r6                        /* kt remaining */
    r2  = r6                        /* loop count */
    r6  = r4                        /* zero cursor */
}
{
    loop0(.Lv5b_zero_t2, #16)
}
    .falign
.Lv5b_zero_t2:
{
    vmem(r5++#1) = v18
}
{
    vmem(r6++#1) = v18
}:endloop0
{ r4 = ##0x229C08B7; r5 = ##0x1721C301 }
{ r6 = ##0x1CBE79B1; r7 = ##0xEF93FDED }
{ v0 = vsplat(r4); v1 = vsplat(r5); r8 = ##0x87878787 }
{ v2 = vsplat(r6); v3 = vsplat(r7); r9 = ##0x80808080 }
{ v4 = vsplat(r8); v16 = vsplat(r9); r10 = ##0x01010101 }
{ v17 = vsplat(r10); r8 = #8; r9 = #16; r10 = #24 }
{ r11 = #4; r13 = #2048; r12 = ##0x08000001 }
{
    loop0(.Lv5b_t2_kt, r2)
}
    .falign
.Lv5b_t2_kt:
{
    r14 = add(r0, #1920)            /* &words[15] tail-bite */
    r23 = add(r23, #-1)
    p1  = cmp.gtu(r23, #1)
}
{
    v5 = vmem(r14+#0)               /* wp = words[15] */
    if (p1) r15 = add(r0, #2048)
    if (!p1) r15 = r0
}
{
    v6 = vmem(r0++#1)               /* wc = words[0] */
    r20 = r17                       /* dst_r = dst_base */
    r21 = r18                       /* sum_w[0] */
    r22 = r19                       /* l2_w[0] */
}
{
    l2fetch(r15, r13:12)
    r17 = add(r17, #512)            /* next kt offset */
}
    Q4_V5B_T2_CROT_ROW v5, v6, 1
    Q4_V5B_T2_CROT_ROW v6, v5, 1
    Q4_V5B_T2_CROT_ROW v5, v6, 1
    Q4_V5B_T2_CROT_ROW v6, v5, 1
    Q4_V5B_T2_CROT_ROW v5, v6, 1
    Q4_V5B_T2_CROT_ROW v6, v5, 1
    Q4_V5B_T2_CROT_ROW v5, v6, 1
    Q4_V5B_T2_CROT_ROW v6, v5, 1
    Q4_V5B_T2_CROT_ROW v5, v6, 1
    Q4_V5B_T2_CROT_ROW v6, v5, 1
    Q4_V5B_T2_CROT_ROW v5, v6, 1
    Q4_V5B_T2_CROT_ROW v6, v5, 1
    Q4_V5B_T2_CROT_ROW v5, v6, 1
    Q4_V5B_T2_CROT_ROW v6, v5, 1
    Q4_V5B_T2_CROT_ROW v5, v6, 1
    Q4_V5B_T2_CROT_ROW v6, v5, 0
    { nop }:endloop0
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
    .size q4_hvx_fitq_t2_unpack_crot_s8_v81, .-q4_hvx_fitq_t2_unpack_crot_s8_v81


/* General SyAv sliding-window row macro for t2p5 (kS=10, W=20) & t3 (kS=12, W=24).
 * Exact 16-row shift schedules match FITQ_SYA_K1_ROW in hvx_fitq_v81.S.
 * Emits q0..q3 in natural column order k+0..3, k+4..7, k+8..11, k+12..15. */
.macro Q4_V5B_SYA_CROT_ROW wa, wb, sw, sh0, shr0, sh1, shr1, sh2, shr2, sh3, shr3, ld_end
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
    v18 = vmem(r21+#0)              /* load sum_w[r] */
}
{
    v10.w = vmpyieo(v7.h, v0.h)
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
    v14 = vand(v10, v4)
.if \sw == 1
    v8.w += vasl(\wb\().w, r14)
    v19 = vmem(r22+#0)              /* load l2_w[r] */
.elseif \sw == 2
    v9.w += vasl(\wb\().w, r15)
    v19 = vmem(r22+#0)              /* load l2_w[r] */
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
    v10.w = vadd(v10.w, v14.w)      /* u8 q0 */
.if \sh3 != 0
    v7.uw = vlsr(\wa\().uw, r9)
.elseif \ld_end == 1
    \wb = vmem(r0++#1)
.endif
}
{
    v12.w = vmpyieo(v9.h, v2.h)
    v14 = vand(v11, v4)
    v10 = vxor(v10, v16)            /* s8 q0 = q0 ^ 0x80 */
.if \sh3 != 0
    v7.w += vasl(\wb\().w, r14)
.endif
}
{
    v12.w += vmpyie(v9.w, v2.uh)
    v11.w += vasl(v14.w, r11)
.if \sw >= 3
    v19 = vmem(r22+#0)              /* load l2_w[r] (ld_end != 1 whenever sw >= 3) */
.elseif \sh3 != 0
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
    v11.w = vadd(v11.w, v14.w)      /* u8 q1 */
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
    v11 = vxor(v11, v16)            /* s8 q1 */
    v12.w += vasl(v14.w, r11)
}
{
    v18.w += vrmpy(v10.b, v17.b)
    v12.w = vadd(v12.w, v14.w)      /* u8 q2 */
    v14 = vand(v13, v4)
    vmem(r20+#0) = v10              /* store HMX croton k+0..3 */
}
{
    v19.w += vrmpy(v10.b, v10.b)
    v12 = vxor(v12, v16)            /* s8 q2 */
    v13.w += vasl(v14.w, r11)
    vmem(r20+#1) = v11              /* store HMX croton k+4..7 */
}
{
    v18.w += vrmpy(v11.b, v17.b)
    v13.w = vadd(v13.w, v14.w)      /* u8 q3 */
    vmem(r20+#2) = v12              /* store HMX croton k+8..11 */
}
{
    v19.w += vrmpy(v11.b, v11.b)
    v13 = vxor(v13, v16)            /* s8 q3 */
}
{
    v18.w += vrmpy(v12.b, v17.b)
    vmem(r20+#3) = v13              /* store HMX croton k+12..15 */
}
{
    v19.w += vrmpy(v12.b, v12.b)
    r20 = add(r20, r16)             /* advance to tile T_{r+1} */
}
{
    v18.w += vrmpy(v13.b, v17.b)
}
{
    v19.w += vrmpy(v13.b, v13.b)
    vmem(r21++#1) = v18             /* store sum_w[r] */
}
{
    vmem(r22++#1) = v19             /* store l2_w[r] */
}
.endm

    .p2align 5
    .globl q4_hvx_fitq_t2p5_unpack_crot_s8_v81
    .type  q4_hvx_fitq_t2p5_unpack_crot_s8_v81, @function
q4_hvx_fitq_t2p5_unpack_crot_s8_v81:
{
    r6 = and(r2, ##0xFFFF)          /* n_kt_slice */
    r7 = lsr(r2, #16)               /* n_kt_tot (0 => n_kt_slice) */
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.eq(r7, #0)
}
{
    allocframe(#32)
    r7 = mux(p1, r6, r7)            /* effective n_kt_tot */
    r5 = r3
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
    v18 = vxor(v18, v18)
    r16 = asl(r7, #9)               /* tile_stride = n_kt_tot * 512 B */
    r17 = r1                        /* dst_base cursor (+512 per kt) */
    r18 = r3                        /* sum_w base */
}
{
    r19 = r4                        /* l2_w base */
    r23 = r6                        /* kt remaining */
    r2  = r6                        /* loop count */
    r6  = r4                        /* zero cursor */
}
{
    loop0(.Lv5b_zero_t2p5, #16)
}
    .falign
.Lv5b_zero_t2p5:
{
    vmem(r5++#1) = v18
}
{
    vmem(r6++#1) = v18
}:endloop0
{ r4 = ##0x229C08B7; r5 = ##0x1721C301 }
{ r6 = ##0x1CBE79B1; r7 = ##0xEF93FDED }
{ v0 = vsplat(r4); v1 = vsplat(r5); r8 = ##0x87878787 }
{ v2 = vsplat(r6); v3 = vsplat(r7); r9 = ##0x80808080 }
{ v4 = vsplat(r8); v16 = vsplat(r9); r10 = ##0x01010101 }
{ v17 = vsplat(r10); r11 = #4 }
{ r13 = #2560; r12 = ##0x0A000001 }
{
    loop0(.Lv5b_t2p5_kt, r2)
}
    .falign
.Lv5b_t2p5_kt:
{
    r14 = add(r0, #2432)            /* &words[19] tail-bite (19*128) */
    r23 = add(r23, #-1)
    p1  = cmp.gtu(r23, #1)
}
{
    v5 = vmem(r14+#0)               /* words[19] */
    if (p1) r15 = add(r0, #2560)
    if (!p1) r15 = r0
}
{
    v6 = vmem(r0++#1)               /* words[0] */
    r20 = r17                       /* dst_r = dst_base */
    r21 = r18                       /* sum_w[0] */
    r22 = r19                       /* l2_w[0] */
}
{
    l2fetch(r15, r13:12)
    r17 = add(r17, #512)            /* next kt offset */
}
    /* Group 0 (rows 0..3): start (v5, v6) -> exit (v6, v5) */
    Q4_V5B_SYA_CROT_ROW v5, v6, 3, 10, 22, 20, 12, 30,  2,  8, 24, 0
    Q4_V5B_SYA_CROT_ROW v6, v5, 2, 18, 14, 28,  4,  6, 26, 16, 16, 0
    Q4_V5B_SYA_CROT_ROW v5, v6, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1
    Q4_V5B_SYA_CROT_ROW v5, v6, 4,  2, 30, 12, 20, 22, 10,  0, 32, 2
    /* Group 1 (rows 4..7): start (v6, v5) -> exit (v5, v6) */
    Q4_V5B_SYA_CROT_ROW v6, v5, 3, 10, 22, 20, 12, 30,  2,  8, 24, 0
    Q4_V5B_SYA_CROT_ROW v5, v6, 2, 18, 14, 28,  4,  6, 26, 16, 16, 0
    Q4_V5B_SYA_CROT_ROW v6, v5, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1
    Q4_V5B_SYA_CROT_ROW v6, v5, 4,  2, 30, 12, 20, 22, 10,  0, 32, 2
    /* Group 2 (rows 8..11): start (v5, v6) -> exit (v6, v5) */
    Q4_V5B_SYA_CROT_ROW v5, v6, 3, 10, 22, 20, 12, 30,  2,  8, 24, 0
    Q4_V5B_SYA_CROT_ROW v6, v5, 2, 18, 14, 28,  4,  6, 26, 16, 16, 0
    Q4_V5B_SYA_CROT_ROW v5, v6, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1
    Q4_V5B_SYA_CROT_ROW v5, v6, 4,  2, 30, 12, 20, 22, 10,  0, 32, 2
    /* Group 3 (rows 12..15): start (v6, v5), ld_end=0 on row 15 */
    Q4_V5B_SYA_CROT_ROW v6, v5, 3, 10, 22, 20, 12, 30,  2,  8, 24, 0
    Q4_V5B_SYA_CROT_ROW v5, v6, 2, 18, 14, 28,  4,  6, 26, 16, 16, 0
    Q4_V5B_SYA_CROT_ROW v6, v5, 1, 26,  6,  4, 28, 14, 18, 24,  8, 1
    Q4_V5B_SYA_CROT_ROW v6, v5, 4,  2, 30, 12, 20, 22, 10,  0, 32, 0
    { nop }:endloop0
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
    .size q4_hvx_fitq_t2p5_unpack_crot_s8_v81, .-q4_hvx_fitq_t2p5_unpack_crot_s8_v81


    .p2align 5
    .globl q4_hvx_fitq_t3_unpack_crot_s8_v81
    .type  q4_hvx_fitq_t3_unpack_crot_s8_v81, @function
q4_hvx_fitq_t3_unpack_crot_s8_v81:
{
    r6 = and(r2, ##0xFFFF)          /* n_kt_slice */
    r7 = lsr(r2, #16)               /* n_kt_tot (0 => n_kt_slice) */
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.eq(r7, #0)
}
{
    allocframe(#32)
    r7 = mux(p1, r6, r7)            /* effective n_kt_tot */
    r5 = r3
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
    v18 = vxor(v18, v18)
    r16 = asl(r7, #9)               /* tile_stride = n_kt_tot * 512 B */
    r17 = r1                        /* dst_base cursor (+512 per kt) */
    r18 = r3                        /* sum_w base */
}
{
    r19 = r4                        /* l2_w base */
    r23 = r6                        /* kt remaining */
    r2  = r6                        /* loop count */
    r6  = r4                        /* zero cursor */
}
{
    loop0(.Lv5b_zero_t3, #16)
}
    .falign
.Lv5b_zero_t3:
{
    vmem(r5++#1) = v18
}
{
    vmem(r6++#1) = v18
}:endloop0
{ r4 = ##0x229C08B7; r5 = ##0x1721C301 }
{ r6 = ##0x1CBE79B1; r7 = ##0xEF93FDED }
{ v0 = vsplat(r4); v1 = vsplat(r5); r8 = ##0x87878787 }
{ v2 = vsplat(r6); v3 = vsplat(r7); r9 = ##0x80808080 }
{ v4 = vsplat(r8); v16 = vsplat(r9); r10 = ##0x01010101 }
{ v17 = vsplat(r10); r11 = #4 }
{ r13 = #3072; r12 = ##0x0C000001 }
{
    loop0(.Lv5b_t3_kt, r2)
}
    .falign
.Lv5b_t3_kt:
{
    r14 = add(r0, #2944)            /* &words[23] tail-bite (23*128) */
    r23 = add(r23, #-1)
    p1  = cmp.gtu(r23, #1)
}
{
    v5 = vmem(r14+#0)               /* words[23] */
    if (p1) r15 = add(r0, #3072)
    if (!p1) r15 = r0
}
{
    v6 = vmem(r0++#1)               /* words[0] */
    r20 = r17                       /* dst_r = dst_base */
    r21 = r18                       /* sum_w[0] */
    r22 = r19                       /* l2_w[0] */
}
{
    l2fetch(r15, r13:12)
    r17 = add(r17, #512)            /* next kt offset */
}
    /* 8 Even/Odd pairs (rows 0..15): pair m swaps (v5,v6) <-> (v6,v5) */
    Q4_V5B_SYA_CROT_ROW v5, v6, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0
    Q4_V5B_SYA_CROT_ROW v6, v5, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1
    Q4_V5B_SYA_CROT_ROW v6, v5, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0
    Q4_V5B_SYA_CROT_ROW v5, v6, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1
    Q4_V5B_SYA_CROT_ROW v5, v6, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0
    Q4_V5B_SYA_CROT_ROW v6, v5, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1
    Q4_V5B_SYA_CROT_ROW v6, v5, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0
    Q4_V5B_SYA_CROT_ROW v5, v6, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1
    Q4_V5B_SYA_CROT_ROW v5, v6, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0
    Q4_V5B_SYA_CROT_ROW v6, v5, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1
    Q4_V5B_SYA_CROT_ROW v6, v5, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0
    Q4_V5B_SYA_CROT_ROW v5, v6, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1
    Q4_V5B_SYA_CROT_ROW v5, v6, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0
    Q4_V5B_SYA_CROT_ROW v6, v5, 1, 28,  4,  8, 24, 20, 12,  0, 32, 1
    Q4_V5B_SYA_CROT_ROW v6, v5, 2, 12, 20, 24,  8,  4, 28, 16, 16, 0
    Q4_V5B_SYA_CROT_ROW v5, v6, 1, 28,  4,  8, 24, 20, 12,  0, 32, 0
    { nop }:endloop0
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
    .size q4_hvx_fitq_t3_unpack_crot_s8_v81, .-q4_hvx_fitq_t3_unpack_crot_s8_v81


/* ============================================================================
 * Wave-v2.0 (C2/M2 + BS-S3): Full-K Chained 64x64 W8A8 (U8xS8, 54.8 TOPS!)
 * Deep-HMX FITQ Kernels (reuses existing 32*K S8 wgt_crot with 0 weight repack!)
 *
 *   1. q4_hmx_gemm_64x64_k_u8s8_dual_v81   (Pure HMX, 0 HVX, 0 spills, r0..r15)
 *   2. q4_hmx_quant_act_u8_full_v81        (Global U8 [1..255], NG-ISA-12, exact vrmpy l2)
 *   3. q4_hmx_pack_act_quad_u8_v81         (4-row L1D-hot quad croton packer)
 *   4. q4_hmx_build_fitq_bias_w8a8_v81     (512B HI+LO Cauchy-Schwarz bias + non-FTZ FP16)
 *   5. q4_hmx_epi_fitq_w8a8_quad_v81       (1-pass L1D 4-tok x 512-col epilogue)
 * ============================================================================ */

/* void q4_hmx_gemm_64x64_k_u8s8_dual_v81(
 *     const void *act_64xK_u8_vtcm [r0],  // [K/32][64x32] U8 crotons (64*K B)
 *     const void *wgt_Kx64_s8_vtcm [r1],  // 2 contiguous [32*K B] S8 weight tiles
 *     void       *out_8k_vtcm      [r2],  // L_hi (+0), L_lo (+2K), R_hi (+4K), R_lo (+6K)
 *     const void *bias_1k_vtcm     [r3],  // L_hi (+0), L_lo (+256), R_hi (+512), R_lo (+768)
 *     uint32_t    k_dim            [r4]); // multiple of 64 (>= 64)
 * Pure Deep-HMX (0 HVX, 0 spills, 0 stack frame; mxclracc isolated from branches). */
    .p2align 5
    .globl q4_hmx_gemm_64x64_k_u8s8_dual_v81
    .type  q4_hmx_gemm_64x64_k_u8s8_dual_v81, @function
q4_hmx_gemm_64x64_k_u8s8_dual_v81:
{
    p0 = cmp.gtu(r4, #63)
    if (!p0.new) jumpr:nt r31
    r5 = lsr(r4, #10)                   /* k_chunks = k_dim / 1024 */
}
{
    r6 = and(r4, #1023)                 /* k_rem    = k_dim % 1024 */
    r7 = asl(r4, #5)                    /* wgt_half_bytes = k_dim * 32 */
}
{
    r8  = add(r1, r7)                   /* wgt_R = wgt_L + wgt_half_bytes */
    r12 = asl(r6, #6)                   /* k_rem * 64 */
    r13 = asl(r6, #5)                   /* k_rem * 32 */
    p0  = cmp.gtu(r5, #0)
}
{
    r9  = ##32768                       /* wgt_step = 32768 B (1024 * 32) */
    p1  = cmp.gtu(r6, #0)
    r12 = or(r12, #0x7C)                /* act_ctrl_tail */
}
{
    r7  = add(r9, r9)                   /* act_step = 65536 B (1024 * 64) */
    r11 = add(r9, #-1)                  /* wgt_ctrl_1024 = 0x7FFF */
    r13 = add(r13, #-1)                 /* wgt_ctrl_tail */
    r6  = #0                            /* out_ctrl = 0 */
}
{
    r10 = or(r7, #0x7C)                 /* act_ctrl_1024 = 0x0001007C */
    r4  = r0                            /* act_cur = act_base */
    r14 = #1                            /* cvt.ub RETAIN_ACC */
    r15 = #2                            /* cvt.ub MOD256 + CLEAR_ACC */
}
    /* ---- Left 32 output columns ---- */
{
    mxclracc
}
{
    if (!p0) jump:nt .Lq4_u8s8_L_tail
}
{
    loop0(.Lq4_u8s8_L_loop, r5)
}
    .falign
.Lq4_u8s8_L_loop:
{
    activation.ub = mxmem(r4, r10):deep
    weight.b      = mxmem(r1, r11)
    r4 = add(r4, r7)
    r1 = add(r1, r9)
}:endloop0
.Lq4_u8s8_L_tail:
{
    if (!p1) jump:nt .Lq4_u8s8_L_cvt
}
{
    activation.ub = mxmem(r4, r12):deep
    weight.b      = mxmem(r1, r13)
}
.Lq4_u8s8_L_cvt:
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
    /* ---- Right 32 output columns ---- */
{
    r4 = r0                             /* act_cur = act_base */
    mxclracc
}
{
    if (!p0) jump:nt .Lq4_u8s8_R_tail
}
{
    loop0(.Lq4_u8s8_R_loop, r5)
}
    .falign
.Lq4_u8s8_R_loop:
{
    activation.ub = mxmem(r4, r10):deep
    weight.b      = mxmem(r8, r11)
    r4 = add(r4, r7)
    r8 = add(r8, r9)
}:endloop0
.Lq4_u8s8_R_tail:
{
    if (!p1) jump:nt .Lq4_u8s8_R_cvt
}
{
    activation.ub = mxmem(r4, r12):deep
    weight.b      = mxmem(r8, r13)
}
.Lq4_u8s8_R_cvt:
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
    .size q4_hmx_gemm_64x64_k_u8s8_dual_v81, .-q4_hmx_gemm_64x64_k_u8s8_dual_v81


/* void q4_hmx_quant_act_u8_full_v81(const float *src_f32 [r0], uint32_t k_mult128 [r1],
 *                                   uint8_t *dst_u8 [r2], float *sx_out [r3],
 *                                   int32_t *sum_a8_out [r4], float *l2_a_f32_out [r5]);
 * Global per-row U8 activation quantizer (q in [-127..127] -> u8 in [1..255], NG-ISA-12!)
 * + exact int32 sum_a8 & exact vrmpy l2_a (converted to FP32 once). 24 B frame, 0 spills. */
    .p2align 5
    .globl q4_hmx_quant_act_u8_full_v81
    .type  q4_hmx_quant_act_u8_full_v81, @function
q4_hmx_quant_act_u8_full_v81:
{
    p0 = cmp.gtu(r1, #127)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#24)
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
}
{
    memd(r29+#16) = r21:20
    r16 = r0
    r17 = lsr(r1, #7)                   /* n_128 = k_mult128 / 128 */
}
{
    r18 = r2
    r19 = r3
    r20 = r4
    r21 = r5
}
{
    r6  = ##0x7FFFFFFF
    v20 = vxor(v20, v20)
}
{
    v24 = vsplat(r6)
    loop0(.Lv20_qu8_p1, r17)
}
    .falign
.Lv20_qu8_p1:
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1); v2 = vand(v0, v24) }
{ v0 = vmemu(r0++#1); v3 = vand(v1, v24); v20.w = vmax(v20.w, v2.w) }
{ v1 = vmemu(r0++#1); v2 = vand(v0, v24); v20.w = vmax(v20.w, v3.w) }
{ v3 = vand(v1, v24); v20.w = vmax(v20.w, v2.w) }
{ v20.w = vmax(v20.w, v3.w) }:endloop0
{ r4 = #64; r5 = #32; r6 = #16; r7 = #8 }
{ r8 = #4;  r13 = #0; v2 = vror(v20, r4) }
{ v20.w = vmax(v20.w, v2.w) }
{ v2 = vror(v20, r5) }
{ v20.w = vmax(v20.w, v2.w) }
{ v2 = vror(v20, r6) }
{ v20.w = vmax(v20.w, v2.w) }
{ v2 = vror(v20, r7) }
{ v20.w = vmax(v20.w, v2.w) }
{ v2 = vror(v20, r8) }
{ v20.w = vmax(v20.w, v2.w) }
{
    r4  = vextract(v20, r13)            /* amax bits */
}
{
    r15 = ##0x3C010204                  /* 1.0f / 127.0f */
    r14 = ##0x42FE0000                  /* 127.0f */
}
{
    p1  = cmp.eq(r4, #0)
    r5  = ##0x3F800000
    r12 = sfmpy(r4, r15)                /* sx = amax * (1/127) */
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
    r6 = mux(p1, r13, r6)               /* inv_sx = 127/amax (0 if amax==0) */
    memw(r19+#0) = r12                  /* store *sx_out */
}
{
    v4 = vsplat(r6)
    r5 = #127
    r6 = #-127
}
{
    r7 = ##0x4B400000                   /* RNE magic */
    r8 = ##0x80808080                   /* +128 byte XOR */
}
{
    v25 = vsplat(r5)                    /* +127 */
    v26 = vsplat(r6)                    /* -127 */
    r9  = ##0x01010101                  /* ones for vrmpy sum_a8 */
}
{
    v27 = vsplat(r7)
    v28 = vsplat(r8)
    v22 = vxor(v22, v22)                /* sum_a8 */
    v23 = vxor(v23, v23)                /* l2_a (int32 exact!) */
}
{
    v29 = vsplat(r9)
    r0  = r16
    loop0(.Lv20_qu8_p2, r17)
}
    .falign
.Lv20_qu8_p2:
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1); v5.qf32 = vmpy(v0.sf, v4.sf) }
{ v2 = vmemu(r0++#1); v6.qf32 = vmpy(v1.sf, v4.sf) }
{ v3 = vmemu(r0++#1); v5.qf32 = vadd(v5.qf32, v27.sf) }
{ v7.qf32 = vmpy(v2.sf, v4.sf); v6.qf32 = vadd(v6.qf32, v27.sf); v5.sf = v5.qf32 }
{ v8.qf32 = vmpy(v3.sf, v4.sf); v6.sf = v6.qf32; v5.w = vsub(v5.w, v27.w) }
{ v7.qf32 = vadd(v7.qf32, v27.sf); v6.w = vsub(v6.w, v27.w); v5.w = vmax(v5.w, v26.w) }
{ v8.qf32 = vadd(v8.qf32, v27.sf); v7.sf = v7.qf32; v6.w = vmax(v6.w, v26.w); v5.w = vmin(v5.w, v25.w) }
{ v8.sf = v8.qf32; v7.w = vsub(v7.w, v27.w); v6.w = vmin(v6.w, v25.w) }
{ v8.w = vsub(v8.w, v27.w); v16.h = vpack(v6.w, v5.w):sat }
{ v7.w = vmax(v7.w, v26.w); v8.w = vmax(v8.w, v26.w) }
{ v7.w = vmin(v7.w, v25.w); v8.w = vmin(v8.w, v25.w) }
{ v17.h = vpack(v8.w, v7.w):sat }
{ v18.b = vpack(v17.h, v16.h):sat }
{ v22.w += vrmpy(v18.b, v29.b); v19 = vxor(v18, v28) }
{ v23.w += vrmpy(v18.b, v18.b); vmemu(r18++#1) = v19 }:endloop0
{ r4 = #64; r5 = #32; r6 = #16; r7 = #8 }
{ r8 = #4;  r13 = #0; v0 = vror(v22, r4) }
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
{ v23.sf = v23.w }
{ r4 = vextract(v22, r13) }
{ r5 = vextract(v23, r13) }
{ memw(r20+#0) = r4; memw(r21+#0) = r5 }
{ r21:20 = memd(r29+#16); r19:18 = memd(r29+#8) }
{ r17:16 = memd(r29+#0) }
{ dealloc_return }
    .size q4_hmx_quant_act_u8_full_v81, .-q4_hmx_quant_act_u8_full_v81


/* void q4_hmx_pack_act_quad_u8_v81(const uint8_t *src_4xK [r0], void *dst_q [r1],
 *                                  uint32_t k_dim_mult128 [r2]);
 * Packs 4 rows [4][K] U8 into one 4-row quad slice of a 64xK U8 HMX activation croton
 * (dst_q = act_crot + q * 128, croton stride = 2048 B). 0 B frame, 0 spills. */
    .p2align 5
    .globl q4_hmx_pack_act_quad_u8_v81
    .type  q4_hmx_pack_act_quad_u8_v81, @function
q4_hmx_pack_act_quad_u8_v81:
{
    r3 = lsr(r2, #7)                    /* n_k128 = K / 128 */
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
    loop0(.Lv20_pack_q_u8, r3)
}
    .falign
.Lv20_pack_q_u8:
{ v0 = vmem(r8++#1) }
{ v1.cur = vmem(r9++#1);  v5:4 = vshuff(v1, v0, r6) }
{ v2 = vmem(r10++#1) }
{ v3.cur = vmem(r11++#1); v7:6 = vshuff(v3, v2, r6) }
{ v9:8   = vshuff(v6, v4, r7) }
{ v11:10 = vshuff(v7, v5, r7); vmem(r1+#0) = v8; r1 = add(r1, r14) }
{ vmem(r1+#0) = v9;  r1 = add(r1, r14) }
{ vmem(r1+#0) = v10; r1 = add(r1, r14) }
{ vmem(r1+#0) = v11; r1 = add(r1, r14) }:endloop0
{
    jumpr r31
}
    .size q4_hmx_pack_act_quad_u8_v81, .-q4_hmx_pack_act_quad_u8_v81


/* void q4_hmx_build_fitq_bias_w8a8_v81(uint32_t *bias_512b [r0],
 *                                      const int32_t *sum_w_32 [r1],
 *                                      const uint32_t *l2_w_32 [r2],
 *                                      const uint32_t *srow_h32 [r3],
 *                                      float *sc_dc_64 [r4],
 *                                      const float *params_2 [r5]);
 * 32-row HVX W8A8 (HI+LO 512 B) Cauchy-Schwarz bias + non-FTZ FP16 s_row builder.
 *   bias_hi[0..31] = (16 - p) << 10, bias_hi[32..63] = (32768 << p) + half_r - (sum_w << 7)
 *   bias_lo[0..31] = (24 - p) << 10, bias_lo[32..63] = ib
 *   sc_dc_64[0..31] = s_row * unit_f32 * 2^p, sc_dc_64[32..63] = s_row * unit_f32.
 * 0 B frame, 0 spills, 0 branches. */
    .p2align 5
    .globl q4_hmx_build_fitq_bias_w8a8_v81
    .type  q4_hmx_build_fitq_bias_w8a8_v81, @function
q4_hmx_build_fitq_bias_w8a8_v81:
{
    v0 = vmem(r2+#0)                    /* l2_w[0..31] */
    r6 = memw(r5+#0)                    /* c_norm = 1.0001f * max_norm_a8 */
    r8 = #1
}
{
    v1 = vmem(r1+#0)                    /* sum_w[0..31] */
    r7 = memw(r5+#4)                    /* unit_f32 */
    v2.sf = v0.w                        /* x = (float)l2_w */
    v15 = vxor(v15, v15)
}
{
    q0 = vcmp.gt(v0.w, v15.w)
    v3.uw = vlsr(v2.uw, r8)
    r9 = ##0x5F375A86
}
{ r10 = ##0x3F000000; v4 = vsplat(r9) }
{ r11 = ##0x3FC00000; v5 = vsplat(r10) }
{ v6 = vsplat(r11);   v3.w = vsub(v4.w, v3.w) }
{ v4.qf32 = vmpy(v2.sf, v5.sf) }
{ v4.sf = v4.qf32; v7.qf32 = vmpy(v3.sf, v3.sf) }
{ v7.sf = v7.qf32 }
{ v7.qf32 = vmpy(v4.sf, v7.sf) }
{ v7.sf = v7.qf32 }
{ v7.qf32 = vsub(v6.sf, v7.sf) }
{ v7.sf = v7.qf32 }
{ v3.qf32 = vmpy(v3.sf, v7.sf) }
{ v3.sf = v3.qf32 }
{ v7.qf32 = vmpy(v3.sf, v3.sf) }
{ v7.sf = v7.qf32 }
{ v7.qf32 = vmpy(v4.sf, v7.sf) }
{ v7.sf = v7.qf32 }
{ v7.qf32 = vsub(v6.sf, v7.sf) }
{ v7.sf = v7.qf32 }
{ v3.qf32 = vmpy(v3.sf, v7.sf) }
{ v3.sf = v3.qf32; v4 = vsplat(r6) }
{ v3.qf32 = vmpy(v2.sf, v3.sf); r12 = ##0x40C00000 }
{ v3.sf = v3.qf32; v5 = vsplat(r12) }
{ v3 = vmux(q0, v3, v15) }
{ v3.qf32 = vmpy(v3.sf, v4.sf); r13 = #23; r14 = #141 }
{ v3.qf32 = vadd(v3.qf32, v5.sf); r15 = #15; v4 = vsplat(r14) }
{ v3.sf = v3.qf32; v5 = vsplat(r15) }
{ v3.uw = vlsr(v3.uw, r13) }
{ v3.w = vsub(v3.w, v4.w) }
{ v3.w = vmax(v3.w, v15.w) }
{ v11.w = vmin(v3.w, v5.w); r6 = #16; r9 = ##32768 } /* v11 = p in [0..15] */
{ v2 = vsplat(r6); v4 = vsplat(r8); r10 = #7; r11 = #10 }
{ v5 = vsplat(r9); v6.w = vsub(v2.w, v11.w); v7.w = vasl(v1.w, r10); r12 = #24 }
{ v6.w = vasl(v6.w, r11); v8.w = vasl(v4.w, v11.w); v16 = vsplat(r12) }
{ v9.w = vasl(v5.w, v11.w); v8.w = vasr(v8.w, r8); v17.w = vsub(v16.w, v11.w) }
{
    vmem(r0+#0) = v6                    /* bias_hi[0..31] = (16 - p) << 10 */
    v9.w = vadd(v9.w, v8.w)             /* (32768 << p) + half_r */
    v17.w = vasl(v17.w, r11)            /* bias_lo[0..31] = (24 - p) << 10 */
    v0 = vmem(r3+#0)                    /* srow_h32[0..31] */
}
{
    vmem(r0+#2) = v17                   /* bias_lo[0..31] */
    v9.w = vsub(v9.w, v7.w)             /* ib = (32768 << p) + half_r - (sum_w << 7) */
    r6 = ##0x00008000
}
{
    vmem(r0+#1) = v9                    /* bias_hi[32..63] */
    v1 = vsplat(r6)
    r8 = ##0x00007FFF
}
{
    vmem(r0+#3) = v9                    /* bias_lo[32..63] */
    v2 = vsplat(r8)
    r9 = ##0x00000400
}
{ v3 = vand(v0, v1); v4 = vand(v0, v2); r10 = ##0x0001C000 }
{ v5 = vsplat(r9);   r12 = ##0x3F000000 }
{ v6 = vsplat(r10);  r6 = #16; r11 = #13 }
{ v8 = vsplat(r12);  r14 = ##0x3F800000 }
{ v3.w = vasl(v3.w, r6); v7.w = vadd(v4.w, v6.w) }
{ v7.w = vasl(v7.w, r11); v10 = vor(v8, v4) }
{ q0 = vcmp.gt(v5.w, v4.w); v9 = vsplat(r14) }
{ v10.qf32 = vsub(v10.sf, v8.sf); v13 = vsplat(r7) }
{ v10.sf = v10.qf32; v12.w = vasl(v11.w, r13) }
{ v14 = vmux(q0, v10, v7); v12.w = vadd(v12.w, v9.w) }
{ v14 = vor(v14, v3) }
{ v14.qf32 = vmpy(v14.sf, v13.sf) }
{ v14.sf = v14.qf32 }
{ v15.qf32 = vmpy(v14.sf, v12.sf); vmemu(r4+#1) = v14 }
{ v15.sf = v15.qf32 }
{
    vmemu(r4+#0) = v15
    jumpr r31
}
    .size q4_hmx_build_fitq_bias_w8a8_v81, .-q4_hmx_build_fitq_bias_w8a8_v81


/* void q4_hmx_epi_fitq_w8a8_quad_v81(const uint8_t *out_q_tr0 [r0],
 *                                    const float   *sc_dc_band [r1],
 *                                    const float   *sx_quad    [r2],
 *                                    const float   *dc_quad    [r3],
 *                                    float         *dst_swz_4  [r4]);
 * Fused 1-pass L1D 4-token x 512-col W8A8 (HI+LO u8) FITQ epilogue across tr=0..15
 * (out_q_tr0 points to out_hi + q*128, out_lo at +2048, stride 4096 B/tile).
 * Writes dst_swz_4[4][512] (8 KiB L1D-hot, 0 DDR bounce!). 16 B frame, 0 inner spills. */
    .p2align 5
    .globl q4_hmx_epi_fitq_w8a8_quad_v81
    .type  q4_hmx_epi_fitq_w8a8_quad_v81, @function
q4_hmx_epi_fitq_w8a8_quad_v81:
{
    allocframe(#16)
    r8 = ##32768
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
}
{
    r10 = memw(r2+#0)                   /* sx[0] */
    r11 = memw(r2+#4)                   /* sx[1] */
    r16 = r4                            /* dst[0] */
}
{
    r12 = memw(r2+#8)                   /* sx[2] */
    r13 = memw(r2+#12)                  /* sx[3] */
    r17 = add(r4, #2048)                /* dst[1] */
}
{
    v20 = vsplat(r10)                   /* sx0 */
    v21 = vsplat(r11)                   /* sx1 */
    r18 = add(r4, #4096)                /* dst[2] */
    r19 = add(r4, #6144)                /* dst[3] */
}
{
    v22 = vsplat(r12)                   /* sx2 */
    v23 = vsplat(r13)                   /* sx3 */
    r10 = memw(r3+#0)                   /* dc[0] */
    r11 = memw(r3+#4)                   /* dc[1] */
}
{
    r12 = memw(r3+#8)                   /* dc[2] */
    r13 = memw(r3+#12)                  /* dc[3] */
    r5  = add(r0, #2048)                /* out_lo_tr0 */
}
{
    v24 = vsplat(r10)                   /* dc0 */
    v25 = vsplat(r11)                   /* dc1 */
    r6  = #-1                           /* vshuff ctrl */
    r7  = #-2                           /* vdeal ctrl */
}
{
    v26 = vsplat(r12)                   /* dc2 */
    v27 = vsplat(r13)                   /* dc3 */
    r9  = #4096                         /* tile stride (hi+lo = 4096 B) */
    r14 = #16                           /* 16 tiles tr=0..15 */
}
{
    v28 = vsplat(r8)                    /* 32768 */
    loop0(.Lv20_ea8_loop, r14)
}
    .falign
.Lv20_ea8_loop:
{ v0 = vmem(r5+#0); r5 = add(r5, r9) }
{ v1 = vmem(r0+#0); r0 = add(r0, r9) }
{ v3:2 = vshuff(v1, v0, r6); v30 = vmem(r1++#1) } /* v30 = sc_eff[tr] */
{ v5:4 = vdeal(v3, v2, r7);  v31 = vmem(r1++#1) } /* v31 = dc_eff[tr] */
{ v7:6.uw = vzxt(v4.uh) }                         /* v6=r0, v7=r2 */
{ v9:8.uw = vzxt(v5.uh) }                         /* v8=r1, v9=r3 */
{ v6.w = vsub(v6.w, v28.w); v7.w = vsub(v7.w, v28.w) }
{ v8.w = vsub(v8.w, v28.w); v9.w = vsub(v9.w, v28.w) }
{ v6.sf = v6.w; v7.sf = v7.w }
{ v8.sf = v8.w; v9.sf = v9.w }
{ v6.qf32 = vmpy(v6.sf, v30.sf) }
{ v10.qf32 = vmpy(v24.sf, v31.sf) }
{ v8.qf32 = vmpy(v8.sf, v30.sf); v6.qf32 = vadd(v6.qf32, v10.qf32) }
{ v11.qf32 = vmpy(v25.sf, v31.sf); v6.sf = v6.qf32 }
{ v7.qf32 = vmpy(v7.sf, v30.sf); v8.qf32 = vadd(v8.qf32, v11.qf32) }
{ v12.qf32 = vmpy(v26.sf, v31.sf); v8.sf = v8.qf32 }
{ v9.qf32 = vmpy(v9.sf, v30.sf); v7.qf32 = vadd(v7.qf32, v12.qf32) }
{ v13.qf32 = vmpy(v27.sf, v31.sf); v7.sf = v7.qf32 }
{ v6.qf32 = vmpy(v6.sf, v20.sf); v9.qf32 = vadd(v9.qf32, v13.qf32) }
{ v8.qf32 = vmpy(v8.sf, v21.sf); v9.sf = v9.qf32; v6.sf = v6.qf32 }
{ v7.qf32 = vmpy(v7.sf, v22.sf); v8.sf = v8.qf32; vmem(r16++#1) = v6 }
{ v9.qf32 = vmpy(v9.sf, v23.sf); v7.sf = v7.qf32; vmem(r17++#1) = v8 }
{ v9.sf = v9.qf32; vmem(r18++#1) = v7 }
{ vmem(r19++#1) = v9 }:endloop0
{
    r19:18 = memd(r29+#8)
    r17:16 = memd(r29+#0)
}
{
    dealloc_return
}
    .size q4_hmx_epi_fitq_w8a8_quad_v81, .-q4_hmx_epi_fitq_w8a8_quad_v81


/* ============================================================================
 * Wave 3C (W3C-1 + W3C-2): Full-K Chained W8A8 TILE32 Rescale & HMX Kernels
 *   1. q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81   (NOP-padded hazard check mirror)
 *   2. q4_hmx_fill_i8_bias_hilo_f32sc_v81      (512B HI+LO bias from FP32 D_blk)
 *   3. q4_hvx_sr_blk_ratios_q15_v81            (Non-FTZ FP16 sr -> D_blk + Q15 ratios)
 *   4. q4_hvx_t32_rescale_s8_32x64_v81         (In-place L1D [32x64] shift+Q15 rescale)
 *   5. q4_hvx_t32_q8_rescale_32x128_strided_v81 (2-group 128B aligned Q8_G64 rescale)
 * All kernels: 0 inner spills, 0 scalar VTCM, NG-ISA-11b & --strict-qf32-phi clean.
 * ============================================================================ */

    .p2align 5
    .globl q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81
    .type  q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81, @function
q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81:
{
    p0 = cmp.gtu(r4, #63)
    if (!p0.new) jumpr:nt r31
    r5 = lsr(r4, #10)
}
{
    r6 = and(r4, #1023)
    r7 = asl(r4, #5)
}
{
    r8  = add(r1, r7)
    r12 = asl(r6, #6)
    r13 = asl(r6, #5)
    p0  = cmp.gtu(r5, #0)
}
{
    r9  = ##32768
    p1  = cmp.gtu(r6, #0)
    r12 = or(r12, #0x7C)
}
{
    r7  = add(r9, r9)
    r11 = add(r9, #-1)
    r13 = add(r13, #-1)
    r6  = #0
}
{
    r10 = or(r7, #0x7C)
    r4  = r0
    r14 = #1
    r15 = #2
}
{
    mxclracc
}
{ nop }
{
    if (!p0) jump:nt .Lq4_u8s8n_L_tail
}
{
    loop0(.Lq4_u8s8n_L_loop, r5)
}
    .falign
.Lq4_u8s8n_L_loop:
{
    activation.ub = mxmem(r4, r10):deep
    weight.b      = mxmem(r1, r11)
    r4 = add(r4, r7)
    r1 = add(r1, r9)
}
{ nop }:endloop0
.Lq4_u8s8n_L_tail:
{
    if (!p1) jump:nt .Lq4_u8s8n_L_cvt
}
{
    activation.ub = mxmem(r4, r12):deep
    weight.b      = mxmem(r1, r13)
}
{ nop }
.Lq4_u8s8n_L_cvt:
{
    r1 = add(r2, #2048)
    r4 = add(r3, #256)
}
{
    bias = mxmem2(r3)
}
{ nop }
{
    cvt.ub = acc(r14)
}
{ nop }
{
    mxmem(r2, r6) = cvt
}
{ nop }
{
    bias = mxmem2(r4)
    r3 = add(r3, #512)
}
{ nop }
{
    cvt.ub = acc(r15)
}
{ nop }
{
    mxmem(r1, r6) = cvt
    r2 = add(r2, #4096)
}
{ nop }
{
    r4 = r0
    mxclracc
}
{ nop }
{
    if (!p0) jump:nt .Lq4_u8s8n_R_tail
}
{
    loop0(.Lq4_u8s8n_R_loop, r5)
}
    .falign
.Lq4_u8s8n_R_loop:
{
    activation.ub = mxmem(r4, r10):deep
    weight.b      = mxmem(r8, r11)
    r4 = add(r4, r7)
    r8 = add(r8, r9)
}
{ nop }:endloop0
.Lq4_u8s8n_R_tail:
{
    if (!p1) jump:nt .Lq4_u8s8n_R_cvt
}
{
    activation.ub = mxmem(r4, r12):deep
    weight.b      = mxmem(r8, r13)
}
{ nop }
.Lq4_u8s8n_R_cvt:
{
    r8 = add(r2, #2048)
    r4 = add(r3, #256)
}
{
    bias = mxmem2(r3)
}
{ nop }
{
    cvt.ub = acc(r14)
}
{ nop }
{
    mxmem(r2, r6) = cvt
}
{ nop }
{
    bias = mxmem2(r4)
}
{ nop }
{
    cvt.ub = acc(r15)
}
{ nop }
{
    mxmem(r8, r6) = cvt
}
{
    jumpr r31
}
    .size q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81, .-q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81


/* void q4_hmx_fill_i8_bias_hilo_f32sc_v81(uint32_t *dst_512b [r0],
 *                                         const int32_t *sum_w_32 [r1],
 *                                         const uint32_t *l1_w_32 [r2],
 *                                         float *sc_eff_32 [r3],
 *                                         const float *sc_f32_32 [r4]);
 * 32-col HVX 512 B HI+LO L1-safe shift + zero-point bias emitter taking FP32
 * column scales sc_f32_32 -> dst_512b (VTCM) and sc_eff_32[c] = sc_f32_32[c] * 2^p[c].
 * 0 B frame, 0 spills, 0 scalar VTCM. */
    .p2align 5
    .globl q4_hmx_fill_i8_bias_hilo_f32sc_v81
    .type  q4_hmx_fill_i8_bias_hilo_f32sc_v81, @function
q4_hmx_fill_i8_bias_hilo_f32sc_v81:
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
    v11.w = vmax(v8.w, v7.w)            /* p >= 0 */
    v10 = vsplat(r10)                   /* 16 */
    r12 = #15
    r13 = #24
}
{
    v18 = vsplat(r12)                   /* 15 */
    v16 = vsplat(r13)                   /* 24 */
    r11 = #10
    r14 = #23
}
{
    v11.w = vmin(v11.w, v18.w)          /* p in [0..15] */
    p0 = cmp.gtu(r3, #0)
    p1 = cmp.gtu(r4, #0)
}
{
    v12.w = vsub(v10.w, v11.w)          /* 16 - p */
    v13.w = vasl(v4.w, v11.w)           /* 1 << p */
    v14.w = vasl(v9.w, v11.w)           /* 32768 << p */
    p2 = and(p0, p1)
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
    r15 = ##0x3F800000
}
{
    vmem(r0+#1) = v14                   /* bias_hi[32..63] */
    v7 = vsplat(r15)                    /* 1.0f */
}
{
    vmem(r0+#3) = v14                   /* bias_lo[32..63] */
    if (!p2) jumpr:nt r31
}
{
    v0 = vmemu(r4+#0)                   /* sc_f32_32[0..31] */
    v12.w = vasl(v11.w, r14)            /* p << 23 */
}
{
    v12.w = vadd(v12.w, v7.w)           /* exact IEEE-754 2^p */
}
{
    v14.qf32 = vmpy(v0.sf, v12.sf)
}
{
    v14.sf = v14.qf32
}
{
    vmemu(r3+#0) = v14
    jumpr r31
}
    .size q4_hmx_fill_i8_bias_hilo_f32sc_v81, .-q4_hmx_fill_i8_bias_hilo_f32sc_v81


/* void q4_hvx_sr_blk_ratios_q15_v81(const uint32_t *sr_h32_ng [r0],
 *                                   uint32_t ng_acc_even      [r1],
 *                                   uint32_t scale_mul_bits   [r2],
 *                                   float   *sc_f32_32        [r3],
 *                                   int16_t *r_q15_ng_x32     [r4],
 *                                   float   *tmp_f32_ng_x32   [r5]);
 * Decodes ng_acc (even, >= 2) transposed 32-lane FP16 scale vectors (0-ULP non-FTZ),
 * computes per-row D_blk[0..31] = max_g |d_g|, stores sc_f32_32[r] = D_blk[r] * scale_mul,
 * and packs Q15 ratios r_q15[g][0..31] = clamp(round(32767 * d_g / D_blk), -32767, +32767).
 * 160 B frame, 0 spills, 0 scalar VTCM (all inputs/outputs in L1D DDR!). */
    .p2align 5
    .globl q4_hvx_sr_blk_ratios_q15_v81
    .type  q4_hvx_sr_blk_ratios_q15_v81, @function
q4_hvx_sr_blk_ratios_q15_v81:
{
    p0 = cmp.gtu(r1, #1)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#160)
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
    r16 = r1                            /* ng_acc */
    r17 = r2                            /* scale_mul_bits */
    r18 = r3                            /* sc_f32_32 */
    r19 = r4                            /* r_q15_ng_x32 */
}
{
    r20 = r5                            /* tmp_f32_ng_x32 base */
    r6  = ##0x00008000
}
{ v20 = vsplat(r6);  r7  = ##0x00007FFF }
{ v21 = vsplat(r7);  r8  = ##0x00000400 }
{ v22 = vsplat(r8);  r9  = ##0x0001C000 }
{ v23 = vsplat(r9);  r10 = ##0x3F000000 }
{ v24 = vsplat(r10); r11 = ##0x7FFFFFFF }
{
    v25 = vsplat(r11)                   /* abs mask */
    v19 = vxor(v19, v19)                /* D_blk[0..31] */
    r10 = #16
    r11 = #13
}
{
    r21 = r20                           /* cursor into tmp_f32 */
    loop0(.Lw3c_sr_p1, r16)
}
    .falign
.Lw3c_sr_p1:
{ v0 = vmemu(r0++#1) }
{ v3 = vand(v0, v20); v4 = vand(v0, v21) }
{ v3.w = vasl(v3.w, r10); v7.w = vadd(v4.w, v23.w) }
{ v7.w = vasl(v7.w, r11); v10 = vor(v24, v4); q0 = vcmp.gt(v22.w, v4.w) }
{ v10.qf32 = vsub(v10.sf, v24.sf) }
{ v10.sf = v10.qf32 }
{ v14 = vmux(q0, v10, v7) }
{ v14 = vor(v14, v3) }
{ v15 = vand(v14, v25); vmem(r21++#1) = v14 }
{ v19.w = vmax(v19.w, v15.w) }:endloop0
    /* Temporarily store D_blk[0..31] in sc_f32_32 and compute exact inv_d[0..31] on stack. */
{
    vmemu(r18+#0) = v19
    r22 = r18                           /* read ptr = D_blk */
    r23 = add(r29, #32)                 /* write ptr = stack inv_d[0..31] */
}
{
    r14 = ##0x46FFFE00                  /* 32767.0f */
    r15 = ##0x3F800000                  /* 1.0f */
}
{
    r13 = #0
    loop0(.Lw3c_sr_rcp, #32)
}
    .falign
.Lw3c_sr_rcp:
{
    r6 = memw(r22++#4)                  /* D_blk[i] */
}
{
    p1 = cmp.eq(r6, #0)
    r7 = r15
    r8 = r15
}
{
    r6 = mux(p1, r15, r6)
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
    r6 = mux(p1, r13, r6)
}
{
    memw(r23++#4) = r6
}:endloop0
    /* Finalize sc_f32_32 = D_blk * scale_mul, load v4 = inv_d[0..31], pack Q15 pairs! */
{
    r23 = add(r29, #32)
    v5 = vsplat(r17)                    /* scale_mul */
    r12 = ##0x4B400000                  /* RNE magic */
}
{
    v4 = vmemu(r23+#0)                  /* inv_d[0..31] */
    v19.qf32 = vmpy(v19.sf, v5.sf)
    r13 = ##32767
}
{
    v19.sf = v19.qf32
    v26 = vsplat(r12)
    r14 = ##-32767
}
{
    vmemu(r18+#0) = v19                 /* store sc_f32_32[0..31] */
    v27 = vsplat(r13)                   /* +32767 */
    r16 = lsr(r16, #1)                  /* ng_pairs = ng_acc / 2 */
}
{
    v28 = vsplat(r14)                   /* -32767 */
    r21 = r20                           /* reset tmp_f32 ptr */
    loop0(.Lw3c_sr_p2, r16)
}
    .falign
.Lw3c_sr_p2:
{ v0 = vmem(r21++#1) }
{ v1 = vmem(r21++#1); v5.qf32 = vmpy(v0.sf, v4.sf) }
{ v6.qf32 = vmpy(v1.sf, v4.sf); v5.qf32 = vadd(v5.qf32, v26.sf) }
{ v6.qf32 = vadd(v6.qf32, v26.sf); v5.sf = v5.qf32 }
{ v6.sf = v6.qf32; v5.w = vsub(v5.w, v26.w) }
{ v6.w = vsub(v6.w, v26.w); v5.w = vmax(v5.w, v28.w) }
{ v6.w = vmax(v6.w, v28.w); v5.w = vmin(v5.w, v27.w) }
{ v6.w = vmin(v6.w, v27.w) }
{ v7.h = vpack(v6.w, v5.w):sat }
{ vmemu(r19++#1) = v7 }:endloop0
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
    .size q4_hvx_sr_blk_ratios_q15_v81, .-q4_hvx_sr_blk_ratios_q15_v81


/* void q4_hvx_t32_rescale_s8_32x64_v81(int8_t *w_32x64_inout [r0],
 *                                      const int16_t *r_q15_32 [r1],
 *                                      uint32_t shift_left [r2]);
 * In-place L1D rescaler for [32 rows x 64 cols] int8_t:
 *   w_new[r, k] = sat_s8(round((w[r, k] << shift_left) * r_q15_32[r] / 32768)).
 * 0 B frame, 0 spills, 100% branchless. */
    .p2align 5
    .globl q4_hvx_t32_rescale_s8_32x64_v81
    .type  q4_hvx_t32_rescale_s8_32x64_v81, @function
q4_hvx_t32_rescale_s8_32x64_v81:
{
    r5 = #64
    r6 = #-2
}
{
    q1 = vsetq(r5)
    loop0(.Lw3c_rs_loop, #16)
}
    .falign
.Lw3c_rs_loop:
{
    v0  = vmem(r0+#0)
    r10 = memw(r1++#4)
}
{
    v3:2.h = vsxt(v0.b)
    r8 = combine(r10.l, r10.l)
    r9 = combine(r10.h, r10.h)
}
{
    v4 = vsplat(r8)
    v2.h = vasl(v2.h, r2)
}
{
    v5 = vsplat(r9)
    v3.h = vasl(v3.h, r2)
}
{
    v6 = vmux(q1, v4, v5)
}
{
    v2.h = vmpy(v2.h, v6.h):<<1:rnd:sat
}
{
    v3.h = vmpy(v3.h, v6.h):<<1:rnd:sat
}
{
    v3:2 = vshuff(v3, v2, r6)
}
{
    v0.b = vpack(v3.h, v2.h):sat
}
{
    vmem(r0++#1) = v0
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_t32_rescale_s8_32x64_v81, .-q4_hvx_t32_rescale_s8_32x64_v81


/* void q4_hvx_t32_q8_rescale_32x128_strided_v81(const int8_t *src_r0 [r0],
 *                                               uint32_t stride_bytes [r1],
 *                                               const int16_t *r_q15_g0 [r2],
 *                                               const int16_t *r_q15_g1 [r3],
 *                                               int8_t *dst_g0_2k [r4],
 *                                               int8_t *dst_g1_2k [r5]);
 * Reads 32 rows x 128 contiguous Q8_G64 bytes (2 groups g0, g1; 128B aligned),
 * rescales in-register with r_q15_g0 / r_q15_g1, and writes two [32x64] L1D tiles.
 * 0 B frame, 0 spills, 0 scalar VTCM (safe on both VTCM and DDR src!). */
    .p2align 5
    .globl q4_hvx_t32_q8_rescale_32x128_strided_v81
    .type  q4_hvx_t32_q8_rescale_32x128_strided_v81, @function
q4_hvx_t32_q8_rescale_32x128_strided_v81:
{
    r6 = #-2
    r7 = #64
}
{
    q1 = vsetq(r7)
    loop0(.Lw3c_q8rs_loop, #16)
}
    .falign
.Lw3c_q8rs_loop:
{
    r12 = add(r0, r1)
    v0  = vmem(r0+#0)
    r8  = memw(r2++#4)
}
{
    v1  = vmem(r12+#0)
    r0  = add(r12, r1)
    r9  = memw(r3++#4)
}
{
    v3:2.h = vsxt(v0.b)
    r10 = combine(r8.h, r8.h)
    r8  = combine(r8.l, r8.l)
}
{
    v5:4.h = vsxt(v1.b)
    r11 = combine(r9.h, r9.h)
    r9  = combine(r9.l, r9.l)
}
{
    v6 = vsplat(r8)
    v7 = vsplat(r9)
}
{
    v8  = vsplat(r10)
    v9  = vsplat(r11)
    v16 = vmux(q1, v6, v7)
}
{
    v17 = vmux(q1, v8, v9)
    v2.h = vmpy(v2.h, v16.h):<<1:rnd:sat
}
{
    v3.h = vmpy(v3.h, v16.h):<<1:rnd:sat
}
{
    v4.h = vmpy(v4.h, v17.h):<<1:rnd:sat
}
{
    v5.h = vmpy(v5.h, v17.h):<<1:rnd:sat
}
{
    v3:2 = vshuff(v3, v2, r6)
}
{
    v5:4 = vshuff(v5, v4, r6)
}
{
    v10.b = vpack(v3.h, v2.h):sat
}
{
    v11.b = vpack(v5.h, v4.h):sat
}
{
    v13 = vror(v10, r7)
}
{
    v12 = vror(v11, r7)
}
{
    v14 = vmux(q1, v10, v12)
    v15 = vmux(q1, v13, v11)
}
{
    vmem(r4++#1) = v14
}
{
    vmem(r5++#1) = v15
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_t32_q8_rescale_32x128_strided_v81, .-q4_hvx_t32_q8_rescale_32x128_strided_v81


/* ============================================================================
 * Wave 3C-1B: Lean Full-K U8 Quantizer (0 vrmpy sum/l2) + Zero-Frame ng=1 Epilogue!
 *   1. q4_hmx_quant_act_u8_nosum_v81            (16 B frame, 0 spills, 0 vrmpy)
 *   2. q4_hmx_epi_u8s8_quad_half_ng1_f32_v81    ( 0 B frame, 0 spills, ng=1 + acc_flag)
 * ============================================================================ */

/* void q4_hmx_quant_act_u8_nosum_v81(const float *src_f32 [r0], uint32_t k_mult128 [r1],
 *                                    uint8_t *dst_u8 [r2], float *sx_out [r3]);
 * Per-row U8 activation quantizer (q in [-127..+127] -> u8 in [1..255], NG-ISA-12!)
 * without unused sum_a8/l2_a vrmpy reductions. 16 B frame, 0 spills. */
    .p2align 5
    .globl q4_hmx_quant_act_u8_nosum_v81
    .type  q4_hmx_quant_act_u8_nosum_v81, @function
q4_hmx_quant_act_u8_nosum_v81:
{
    p0 = cmp.gtu(r1, #127)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#16)
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
}
{
    r16 = r0
    r17 = lsr(r1, #7)                   /* n_128 = k_mult128 / 128 */
    r18 = r2
    r19 = r3
}
{
    r6  = ##0x7FFFFFFF
    v20 = vxor(v20, v20)
}
{
    v24 = vsplat(r6)
    loop0(.Lw3cb_qu8_p1, r17)
}
    .falign
.Lw3cb_qu8_p1:
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1); v2 = vand(v0, v24) }
{ v0 = vmemu(r0++#1); v3 = vand(v1, v24); v20.w = vmax(v20.w, v2.w) }
{ v1 = vmemu(r0++#1); v2 = vand(v0, v24); v20.w = vmax(v20.w, v3.w) }
{ v3 = vand(v1, v24); v20.w = vmax(v20.w, v2.w) }
{ v20.w = vmax(v20.w, v3.w) }:endloop0
{ r4 = #64; r5 = #32; r6 = #16; r7 = #8 }
{ r8 = #4;  r13 = #0; v2 = vror(v20, r4) }
{ v20.w = vmax(v20.w, v2.w) }
{ v2 = vror(v20, r5) }
{ v20.w = vmax(v20.w, v2.w) }
{ v2 = vror(v20, r6) }
{ v20.w = vmax(v20.w, v2.w) }
{ v2 = vror(v20, r7) }
{ v20.w = vmax(v20.w, v2.w) }
{ v2 = vror(v20, r8) }
{ v20.w = vmax(v20.w, v2.w) }
{
    r4  = vextract(v20, r13)
}
{
    r15 = ##0x3C010204                  /* 1.0f / 127.0f */
    r14 = ##0x42FE0000                  /* 127.0f */
}
{
    p1  = cmp.eq(r4, #0)
    r5  = ##0x3F800000
    r12 = sfmpy(r4, r15)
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
    memw(r19+#0) = r12
}
{
    v4 = vsplat(r6)
    r5 = #127
    r6 = #-127
}
{
    r7 = ##0x4B400000                   /* RNE magic */
    r8 = ##0x80808080                   /* +128 byte XOR */
}
{
    v25 = vsplat(r5)
    v26 = vsplat(r6)
}
{
    v27 = vsplat(r7)
    v28 = vsplat(r8)
    r0  = r16
}
{
    loop0(.Lw3cb_qu8_p2, r17)
}
    .falign
.Lw3cb_qu8_p2:
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1); v5.qf32 = vmpy(v0.sf, v4.sf) }
{ v2 = vmemu(r0++#1); v6.qf32 = vmpy(v1.sf, v4.sf) }
{ v3 = vmemu(r0++#1); v5.qf32 = vadd(v5.qf32, v27.sf) }
{ v7.qf32 = vmpy(v2.sf, v4.sf); v6.qf32 = vadd(v6.qf32, v27.sf); v5.sf = v5.qf32 }
{ v8.qf32 = vmpy(v3.sf, v4.sf); v6.sf = v6.qf32; v5.w = vsub(v5.w, v27.w) }
{ v7.qf32 = vadd(v7.qf32, v27.sf); v6.w = vsub(v6.w, v27.w); v5.w = vmax(v5.w, v26.w) }
{ v8.qf32 = vadd(v8.qf32, v27.sf); v7.sf = v7.qf32; v6.w = vmax(v6.w, v26.w); v5.w = vmin(v5.w, v25.w) }
{ v8.sf = v8.qf32; v7.w = vsub(v7.w, v27.w); v6.w = vmin(v6.w, v25.w) }
{ v8.w = vsub(v8.w, v27.w); v16.h = vpack(v6.w, v5.w):sat }
{ v7.w = vmax(v7.w, v26.w); v8.w = vmax(v8.w, v26.w) }
{ v7.w = vmin(v7.w, v25.w); v8.w = vmin(v8.w, v25.w) }
{ v17.h = vpack(v8.w, v7.w):sat }
{ v18.b = vpack(v17.h, v16.h):sat }
{ v19 = vxor(v18, v28) }
{ vmemu(r18++#1) = v19 }:endloop0
{
    r19:18 = memd(r29+#8)
    r17:16 = memd(r29+#0)
}
{
    dealloc_return
}
    .size q4_hmx_quant_act_u8_nosum_v81, .-q4_hmx_quant_act_u8_nosum_v81


/* void q4_hmx_epi_u8s8_quad_half_ng1_f32_v81(const uint8_t *out_hi_q [r0],
 *                                            const float   *sc_w_32  [r1],
 *                                            const float   *sx_q4    [r2],
 *                                            float         *y_t0     [r3],
 *                                            uint32_t       y_stride_b [r4],
 *                                            uint32_t       nt_and_acc [r5]);
 * Zero-frame single-group (n_kblk == 1) quad-half HMX U8xS8 epilogue:
 *   nt_q = nt_and_acc & 0x7FFFFFFF (1..4); bit 31 = acc_flag (1 -> y += val).
 *   0 B frame, 0 spills, 0 scalar VTCM, 0 pointer-array indirection! */
    .p2align 5
    .globl q4_hmx_epi_u8s8_quad_half_ng1_f32_v81
    .type  q4_hmx_epi_u8s8_quad_half_ng1_f32_v81, @function
q4_hmx_epi_u8s8_quad_half_ng1_f32_v81:
{
    r15 = clrbit(r5, #31)               /* nt_q (1..4) */
    p0  = tstbit(r5, #31)               /* acc_flag */
    r6  = add(r0, #2048)                /* out_lo_q */
}
{
    p1 = cmp.gtu(r15, #0)
    if (!p1.new) jumpr:nt r31
    r11 = memw(r2+#0)                   /* sx0 */
    r12 = memw(r2+#4)                   /* sx1 */
}
{
    v0  = vmem(r6+#0)                   /* lo */
    r13 = memw(r2+#8)                   /* sx2 */
}
{
    v1  = vmem(r0+#0)                   /* hi */
    r14 = memw(r2+#12)                  /* sx3 */
    r6  = #-1
    r7  = #-2
}
{
    v16 = vmemu(r1+#0)                  /* sc_w[0..31] */
    r8  = ##32768
}
{
    v3:2 = vshuff(v1, v0, r6)
    v28 = vsplat(r8)                    /* 32768 */
}
{
    v5:4 = vdeal(v3, v2, r7)            /* v4={r0,r2}, v5={r1,r3} */
    v18 = vsplat(r11)
    v19 = vsplat(r12)
}
{
    v7:6.uw = vzxt(v4.uh)               /* v6=r0, v7=r2 */
    v20 = vsplat(r13)
    v21 = vsplat(r14)
}
{
    v9:8.uw = vzxt(v5.uh)               /* v8=r1, v9=r3 */
    v10.qf32 = vmpy(v16.sf, v18.sf)
}
{
    v11.qf32 = vmpy(v16.sf, v19.sf)
    v6.w = vsub(v6.w, v28.w)
    v7.w = vsub(v7.w, v28.w)
}
{
    v12.qf32 = vmpy(v16.sf, v20.sf)
    v8.w = vsub(v8.w, v28.w)
    v9.w = vsub(v9.w, v28.w)
}
{
    v13.qf32 = vmpy(v16.sf, v21.sf)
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
}
{
    v24.qf32 = vmpy(v6.sf, v10.sf)
    r9  = add(r3, r4)                   /* y1 */
}
{
    v25.qf32 = vmpy(v8.sf, v11.sf)
    r10 = add(r9, r4)                   /* y2 */
}
{
    v26.qf32 = vmpy(v7.sf, v12.sf)
    r11 = add(r10, r4)                  /* y3 */
}
{
    v27.qf32 = vmpy(v9.sf, v13.sf)
    p1 = cmp.gtu(r15, #1)
    p2 = cmp.gtu(r15, #2)
    p3 = cmp.gtu(r15, #3)
}
{
    v24.sf = v24.qf32
    v25.sf = v25.qf32
}
{
    v26.sf = v26.qf32
    v27.sf = v27.qf32
}
{
    if (p0) jump:nt .Lw3cb_ng1_acc
}
{
    vmemu(r3+#0) = v24
    if (!p1) jumpr:nt r31
}
{
    vmemu(r9+#0) = v25
    if (!p2) jumpr:nt r31
}
{
    vmemu(r10+#0) = v26
    if (!p3) jumpr:nt r31
}
{
    vmemu(r11+#0) = v27
    jumpr r31
}
    .falign
.Lw3cb_ng1_acc:
{
    r9  = mux(p1, r9,  r3)
    r10 = mux(p2, r10, r3)
    r11 = mux(p3, r11, r3)
}
{
    v0 = vmemu(r3+#0)
}
{
    v1 = vmemu(r9+#0)
}
{
    v2 = vmemu(r10+#0)
    v24.qf32 = vadd(v0.sf, v24.sf)
}
{
    v3 = vmemu(r11+#0)
    v25.qf32 = vadd(v1.sf, v25.sf)
}
{
    v26.qf32 = vadd(v2.sf, v26.sf)
    v24.sf = v24.qf32
}
{
    v27.qf32 = vadd(v3.sf, v27.sf)
    v25.sf = v25.qf32
}
{
    v26.sf = v26.qf32
    v27.sf = v27.qf32
}
{
    vmemu(r3+#0) = v24
    if (!p1) jumpr:nt r31
}
{
    vmemu(r9+#0) = v25
    if (!p2) jumpr:nt r31
}
{
    vmemu(r10+#0) = v26
    if (!p3) jumpr:nt r31
}
{
    vmemu(r11+#0) = v27
    jumpr r31
}
    .size q4_hmx_epi_u8s8_quad_half_ng1_f32_v81, .-q4_hmx_epi_u8s8_quad_half_ng1_f32_v81


/* ============================================================================
 * Wave 4A (W4A-1): Single-pass U8 activation quantizer given precomputed amax!
 *   void q4_hmx_quant_act_u8_given_amax_v81(const float *src_f32 [r0],
 *                                           uint32_t k_mult128   [r1],
 *                                           uint8_t *dst_u8      [r2],
 *                                           float *sx_out        [r3],
 *                                           float amax           [r4]);
 *   Skips Pass-1 maxabs scan completely! u8 in [1..255] (NG-ISA-12 safe).
 *   0 B frame, 0 spills, 0 calls, --strict-qf32-phi clean!
 * ============================================================================ */
    .p2align 5
    .globl q4_hmx_quant_act_u8_given_amax_v81
    .type  q4_hmx_quant_act_u8_given_amax_v81, @function
q4_hmx_quant_act_u8_given_amax_v81:
{
    p0 = cmp.gtu(r1, #127)
    if (!p0.new) jumpr:nt r31
    r4 = clrbit(r4, #31)                /* ensure non-negative |amax| */
}
{
    r1  = lsr(r1, #7)                   /* n_128 = k_mult128 / 128 */
    r15 = ##0x3C010204                  /* 1.0f / 127.0f */
}
{
    r14 = ##0x42FE0000                  /* 127.0f */
    p1  = cmp.eq(r4, #0)
    r12 = sfmpy(r4, r15)                /* sx = amax / 127.0f */
}
{
    r5  = ##0x3F800000
    r13 = #0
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
    memw(r3+#0) = r12
}
{
    v4 = vsplat(r6)
    r5 = #127
    r6 = #-127
}
{
    r7 = ##0x4B400000                   /* RNE magic */
    r8 = ##0x80808080                   /* +128 byte XOR */
}
{
    v25 = vsplat(r5)
    v26 = vsplat(r6)
}
{
    v27 = vsplat(r7)
    v28 = vsplat(r8)
}
{
    loop0(.Lw4a_qu8_ga_loop, r1)
}
    .falign
.Lw4a_qu8_ga_loop:
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r0++#1); v5.qf32 = vmpy(v0.sf, v4.sf) }
{ v2 = vmemu(r0++#1); v6.qf32 = vmpy(v1.sf, v4.sf) }
{ v3 = vmemu(r0++#1); v5.qf32 = vadd(v5.qf32, v27.sf) }
{ v7.qf32 = vmpy(v2.sf, v4.sf); v6.qf32 = vadd(v6.qf32, v27.sf); v5.sf = v5.qf32 }
{ v8.qf32 = vmpy(v3.sf, v4.sf); v6.sf = v6.qf32; v5.w = vsub(v5.w, v27.w) }
{ v7.qf32 = vadd(v7.qf32, v27.sf); v6.w = vsub(v6.w, v27.w); v5.w = vmax(v5.w, v26.w) }
{ v8.qf32 = vadd(v8.qf32, v27.sf); v7.sf = v7.qf32; v6.w = vmax(v6.w, v26.w); v5.w = vmin(v5.w, v25.w) }
{ v8.sf = v8.qf32; v7.w = vsub(v7.w, v27.w); v6.w = vmin(v6.w, v25.w) }
{ v8.w = vsub(v8.w, v27.w); v16.h = vpack(v6.w, v5.w):sat }
{ v7.w = vmax(v7.w, v26.w); v8.w = vmax(v8.w, v26.w) }
{ v7.w = vmin(v7.w, v25.w); v8.w = vmin(v8.w, v25.w) }
{ v17.h = vpack(v8.w, v7.w):sat }
{ v18.b = vpack(v17.h, v16.h):sat }
{ v19 = vxor(v18, v28) }
{ vmemu(r2++#1) = v19 }:endloop0
{
    jumpr r31
}
    .size q4_hmx_quant_act_u8_given_amax_v81, .-q4_hmx_quant_act_u8_given_amax_v81
