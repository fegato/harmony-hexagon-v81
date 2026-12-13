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
