/* SPDX-License-Identifier: Apache-2.0 */
/* hvx_dequant_iq.S - Hand-scheduled Hexagon v81 HVX 128B VLIW assembly kernels.
 *
 * Conventions:
 *   - Targeted at: -mv81 -mhvx -mhvx-length=128B (standard qf32/qf16, NO -mhvx-ieee-fp!)
 *   - Zero inner-loop stack spills, zero calls, zero frame bytes.
 *   - All v0..v31 and r0..r15 are caller-saved.
 *   - Max 1 vmem load + 1 vmem store per packet; vextract is isSolo; vmpy.sf->qf32 uses (mpy0,mpy1).
 */

    .text

/* ---------------------------------------------------------------------------
 * uint32_t q4_hvx_stream_read_v81(const void *ptr, uint32_t n_bytes);
 *   r0 = 128B-aligned pointer, r1 = byte count (multiple of 512)
 *   Streaming read with l2fetch 4 KB ahead. Zero stack spills.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_stream_read_v81
    .type  q4_hvx_stream_read_v81, @function
q4_hvx_stream_read_v81:
{
    r2 = lsr(r1, #9)
    p0 = cmp.gtu(r1, #511)
    v0 = #0
    v1 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
    v2 = #0
    v3 = #0
}
{
    r3 = add(r0, #4096)
    r4 = ##0x02000001          /* width=512 (bits 31:16), height=1 (bits 15:0) */
    r5 = #512                  /* stride=512 */
}
{
    loop0(.Lstream_loop, r2)
}
    .falign
.Lstream_loop:
{
    v4 = vmem(r0+#0)
}
{
    v5 = vmem(r0+#1)
    v0 = vxor(v0, v4)
}
{
    v6 = vmem(r0+#2)
    v1 = vxor(v1, v5)
}
{
    v7 = vmem(r0+#3)
    v2 = vxor(v2, v6)
}
{
    r0 = add(r0, #512)
    l2fetch(r3, r5:4)
}
{
    r3 = add(r3, #512)
    v3 = vxor(v3, v7)
}:endloop0
{
    v0 = vxor(v0, v1)
    v2 = vxor(v2, v3)
    r6 = #0
}
{
    v0 = vxor(v0, v2)
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_stream_read_v81, .-q4_hvx_stream_read_v81


/* ---------------------------------------------------------------------------
 * uint32_t q4_hvx_stream_read_nt_v81(const void *ptr, uint32_t n_bytes);
 *   Non-temporal HVX streaming read (vmem:nt, NO l2fetch — 50.18 GB/s vs 44.4 GB/s).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_stream_read_nt_v81
    .type  q4_hvx_stream_read_nt_v81, @function
q4_hvx_stream_read_nt_v81:
{
    r2 = lsr(r1, #9)
    p0 = cmp.gtu(r1, #511)
    v0 = #0
    v1 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
    v2 = #0
    v3 = #0
}
{
    loop0(.Lstream_nt_loop, r2)
}
    .falign
.Lstream_nt_loop:
{
    v4 = vmem(r0+#0):nt
}
{
    v5 = vmem(r0+#1):nt
    v0 = vxor(v0, v4)
}
{
    v6 = vmem(r0+#2):nt
    v1 = vxor(v1, v5)
}
{
    v7 = vmem(r0+#3):nt
    v2 = vxor(v2, v6)
    r0 = add(r0, #512)
}
{
    v3 = vxor(v3, v7)
}:endloop0
{
    v0 = vxor(v0, v1)
    v2 = vxor(v2, v3)
    r6 = #0
}
{
    v0 = vxor(v0, v2)
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_stream_read_nt_v81, .-q4_hvx_stream_read_nt_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_vgather_u32_v81(uint32_t *dst_vtcm, const uint32_t *lut_vtcm,
 *                             uint32_t lut_mask_bytes, const uint32_t *byte_offsets,
 *                             uint32_t n_vecs);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_vgather_u32_v81
    .type  q4_hvx_vgather_u32_v81, @function
q4_hvx_vgather_u32_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    m0 = r2
}
{
    loop0(.Lvg_loop, r4)
}
    .falign
.Lvg_loop:
{
    v4 = vmem(r3++#1)
}
{
    vtmp.w = vgather(r1, m0, v4.w).w
    vmem(r0++#1) = vtmp.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_vgather_u32_v81, .-q4_hvx_vgather_u32_v81


/* ---------------------------------------------------------------------------
 * int32_t q4_hvx_dot_i8_i8_v81(const int8_t *a, const int8_t *b, uint32_t n_bytes);
 *   r0 = a (128B aligned), r1 = b (128B aligned), r2 = n_bytes (multiple of 128)
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_i8_i8_v81
    .type  q4_hvx_dot_i8_i8_v81, @function
q4_hvx_dot_i8_i8_v81:
{
    r3 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    v0 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    v4 = vmem(r0++#1)
    r3 = add(r3, #-1)
}
{
    v5 = vmem(r1++#1)
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Ldi8_tail
}
{
    loop0(.Ldi8_loop, r3)
}
    .falign
.Ldi8_loop:
{
    v6 = vmem(r0++#1)
    v0.w += vrmpy(v4.b, v5.b)
}
{
    v5 = vmem(r1++#1)
    v4 = v6
}:endloop0
.Ldi8_tail:
{
    v0.w += vrmpy(v4.b, v5.b)
    r6 = #64
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_dot_i8_i8_v81, .-q4_hvx_dot_i8_i8_v81


/* ---------------------------------------------------------------------------
 * int32_t q4_hvx_dot_i8_i8_nop_v81(const int8_t *a, const int8_t *b, uint32_t n_bytes);
 *   Conservative NOP-padded variant for Q4_STEP_FLAG_NOP_PERTURB hazard checking (#23 3d).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_i8_i8_nop_v81
    .type  q4_hvx_dot_i8_i8_nop_v81, @function
q4_hvx_dot_i8_i8_nop_v81:
{
    r3 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    v0 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    loop0(.Ldi8_nop_loop, r3)
}
    .falign
.Ldi8_nop_loop:
{
    v4 = vmem(r0++#1)
}
{
    nop
}
{
    v5 = vmem(r1++#1)
}
{
    nop
}
{
    v0.w += vrmpy(v4.b, v5.b)
}
{
    nop
}:endloop0
{
    r6 = #64
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_dot_i8_i8_nop_v81, .-q4_hvx_dot_i8_i8_nop_v81


/* ---------------------------------------------------------------------------
 * int32_t q4_hvx_dot_u8_i8_v81(const uint8_t *a_u8, const int8_t *b_i8, uint32_t n_bytes);
 *   r0 = a_u8 (128B aligned), r1 = b_i8 (128B aligned), r2 = n_bytes (multiple of 128)
 *   Zero-bias unsigned-by-signed vrmpy(Vu.ub, Vv.b) -> INT32 dot product.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_u8_i8_v81
    .type  q4_hvx_dot_u8_i8_v81, @function
q4_hvx_dot_u8_i8_v81:
{
    r3 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    v0 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    v4 = vmem(r0++#1)
    r3 = add(r3, #-1)
}
{
    v5 = vmem(r1++#1)
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Ldu8_tail
}
{
    loop0(.Ldu8_loop, r3)
}
    .falign
.Ldu8_loop:
{
    v6 = vmem(r0++#1)
    v0.w += vrmpy(v4.ub, v5.b)
}
{
    v5 = vmem(r1++#1)
    v4 = v6
}:endloop0
.Ldu8_tail:
{
    v0.w += vrmpy(v4.ub, v5.b)
    r6 = #64
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_dot_u8_i8_v81, .-q4_hvx_dot_u8_i8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_i8_g64_pairs_v81(const int8_t *w, const int8_t *x,
 *                                  uint32_t n_vecs, int32_t *out_dots);
 *   For each 128B vector k in 0..n_vecs-1, computes TWO exact group-64 int32 dots:
 *     out_dots[2*k+0] = dot(w[128k .. +63], x[128k .. +63])
 *     out_dots[2*k+1] = dot(w[128k+64 .. +127], x[128k+64 .. +127])
 *   Stops horizontal reduction at #32 (before #64) and extracts offsets 0 & 64!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_i8_g64_pairs_v81
    .type  q4_hvx_dot_i8_g64_pairs_v81, @function
q4_hvx_dot_i8_g64_pairs_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #32
    r5 = #16
}
{
    r6 = #8
    r7 = #4
    r8 = #0
    r9 = #64
}
{
    r14 = lsr(r2, #1)
    p0 = cmp.gtu(r2, #1)
    if (!p0.new) jump:nt .Ldi8_g64_odd
}
{
    loop0(.Ldi8_g64_loop2, r14)
}
    .falign
.Ldi8_g64_loop2:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v0.w = vrmpy(v4.b, v5.b)
}
{
    v6 = vmem(r0++#1)
    v1 = vror(v0, r4)
}
{
    v7.cur = vmem(r1++#1)
    v2.w = vrmpy(v6.b, v7.b)
    v0.w = vadd(v0.w, v1.w)
}
{
    v3 = vror(v2, r4)
}
{
    v2.w = vadd(v2.w, v3.w)
    v1 = vror(v0, r5)
}
{
    v0.w = vadd(v0.w, v1.w)
    v3 = vror(v2, r5)
}
{
    v2.w = vadd(v2.w, v3.w)
    v1 = vror(v0, r6)
}
{
    v0.w = vadd(v0.w, v1.w)
    v3 = vror(v2, r6)
}
{
    v2.w = vadd(v2.w, v3.w)
    v1 = vror(v0, r7)
}
{
    v0.w = vadd(v0.w, v1.w)
    v3 = vror(v2, r7)
}
{
    v2.w = vadd(v2.w, v3.w)
}
{
    r10 = vextract(v0, r8)
}
{
    r11 = vextract(v0, r9)
}
{
    r12 = vextract(v2, r8)
}
{
    r13 = vextract(v2, r9)
}
{
    memw(r3+#0) = r10
    memw(r3+#4) = r11
}
{
    memw(r3+#8) = r12
    memw(r3+#12) = r13
    r3 = add(r3, #16)
}:endloop0
.Ldi8_g64_odd:
{
    p0 = tstbit(r2, #0)
    if (!p0.new) jumpr:t r31
}
{
    v4 = vmem(r0+#0)
}
{
    v5.cur = vmem(r1+#0)
    v0.w = vrmpy(v4.b, v5.b)
}
{
    v1 = vror(v0, r4)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r5)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r7)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r10 = vextract(v0, r8)
}
{
    r11 = vextract(v0, r9)
}
{
    memw(r3+#0) = r10
    memw(r3+#4) = r11
    jumpr r31
}
    .size q4_hvx_dot_i8_g64_pairs_v81, .-q4_hvx_dot_i8_g64_pairs_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_u8_g64_pairs_v81(const uint8_t *w_u8, const int8_t *x_i8,
 *                                  uint32_t n_vecs, int32_t *out_dots);
 *   Same paired group-64 reduction with unsigned weights x signed activations.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_u8_g64_pairs_v81
    .type  q4_hvx_dot_u8_g64_pairs_v81, @function
q4_hvx_dot_u8_g64_pairs_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #32
    r5 = #16
}
{
    r6 = #8
    r7 = #4
    r8 = #0
    r9 = #64
}
{
    loop0(.Ldu8_g64_loop, r2)
}
    .falign
.Ldu8_g64_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v0.w = vrmpy(v4.ub, v5.b)
}
{
    v1 = vror(v0, r4)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r5)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r7)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r10 = vextract(v0, r8)
}
{
    r11 = vextract(v0, r9)
}
{
    memw(r3+#0) = r10
    memw(r3+#4) = r11
    r3 = add(r3, #8)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_u8_g64_pairs_v81, .-q4_hvx_dot_u8_g64_pairs_v81


/* ---------------------------------------------------------------------------
 * float q4_hvx_dot_f16_f16_v81(const uint16_t *a, const uint16_t *b, uint32_t n_elems);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_f16_f16_v81
    .type  q4_hvx_dot_f16_f16_v81, @function
q4_hvx_dot_f16_f16_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    v0 = #0
    v1 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    loop0(.Ldf16_loop, r3)
}
    .falign
.Ldf16_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v7:6.qf32 = vmpy(v4.hf, v5.hf)
}
{
    v0.qf32 = vadd(v0.qf32, v6.qf32)
    v1.qf32 = vadd(v1.qf32, v7.qf32)
}:endloop0
    /* NG-ISA-11: normalize both qf32 accumulators to sf BEFORE merge & vror tree! */
{
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    r6 = #64
}
{
    v0.sf = v0.qf32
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
    .size q4_hvx_dot_f16_f16_v81, .-q4_hvx_dot_f16_f16_v81


/* ---------------------------------------------------------------------------
 * float q4_hvx_dot_bf16_bf16_v81(const uint16_t *a, const uint16_t *b, uint32_t n_elems);
 *   EG-A2(a): Single-insn vunpackoor (Vxx.w |= vunpacko(Vu.h)) BF16->F32 unpack
 *   with software-pipelined 2x loads + strict --strict-qf32-phi CFG cleanliness.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_bf16_bf16_v81
    .type  q4_hvx_dot_bf16_bf16_v81, @function
q4_hvx_dot_bf16_bf16_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    v0 = #0
    v1 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    v4 = vmem(r0++#1)
    v6 = #0
    v7 = #0
}
{
    v5 = vmem(r1++#1)
    v7:6.w |= vunpacko(v4.h)
    v8 = #0
}
{
    v9 = #0
    r3 = add(r3, #-1)
}
{
    v9:8.w |= vunpacko(v5.h)
    p1 = cmp.gtu(r3, #0)
    if (!p1.new) jump:nt .Ldbf16_single
}
{
    loop0(.Ldbf16_loop, r3)
}
    .falign
.Ldbf16_loop:
{
    v12.qf32 = vmpy(v6.sf, v8.sf)
    v4 = vmem(r0++#1)
    v10 = #0
}
{
    v13.qf32 = vmpy(v7.sf, v9.sf)
    v0.qf32 = vadd(v0.qf32, v12.qf32)
    v11 = #0
}
{
    v11:10.w |= vunpacko(v4.h)
    v5 = vmem(r1++#1)
    v8 = #0
}
{
    v1.qf32 = vadd(v1.qf32, v13.qf32)
    v9 = #0
    v6 = v10
    v7 = v11
}
{
    v9:8.w |= vunpacko(v5.h)
}:endloop0
{
    v12.qf32 = vmpy(v6.sf, v8.sf)
}
{
    v13.qf32 = vmpy(v7.sf, v9.sf)
    v0.qf32 = vadd(v0.qf32, v12.qf32)
}
{
    v1.qf32 = vadd(v1.qf32, v13.qf32)
}
    /* NG-ISA-11: normalize both qf32 accumulators to sf BEFORE merge & vror tree! */
{
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
    jump .Ldbf16_reduce
}
.Ldbf16_single:
{
    v0.qf32 = vmpy(v6.sf, v8.sf)
}
{
    v1.qf32 = vmpy(v7.sf, v9.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
}
.Ldbf16_reduce:
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    r6 = #64
}
{
    v0.sf = v0.qf32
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
    .size q4_hvx_dot_bf16_bf16_v81, .-q4_hvx_dot_bf16_bf16_v81


/* ---------------------------------------------------------------------------
 * float q4_hvx_dot_f32_f32_v81(const float *a, const float *b, uint32_t n_elems);
 *   r0 = a (128B aligned), r1 = b (128B aligned), r2 = n_elems (multiple of 32)
 *   Software-pipelined standard qf32 dot product (32 FP32 MACs / 2 cycles!).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_f32_f32_v81
    .type  q4_hvx_dot_f32_f32_v81, @function
q4_hvx_dot_f32_f32_v81:
{
    r3 = lsr(r2, #5)
    p0 = cmp.gtu(r2, #31)
    v0 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    v4 = vmem(r0++#1)
    p0 = cmp.gtu(r3, #1)
}
{
    v5 = vmem(r1++#1)
    if (!p0) jump:nt .Ldf32_1vec
}
{
    p0 = cmp.gtu(r3, #2)
    r3 = add(r3, #-2)
    if (!p0.new) jump:nt .Ldf32_2vec
}
{
    v6.qf32 = vmpy(v4.sf, v5.sf)
    v4 = vmem(r0++#1)
}
{
    v5 = vmem(r1++#1)
    loop0(.Ldf32_loop, r3)
}
    .falign
.Ldf32_loop:
{
    v0.qf32 = vadd(v0.qf32, v6.qf32)
    v6.qf32 = vmpy(v4.sf, v5.sf)
    v4 = vmem(r0++#1)
}
{
    v5 = vmem(r1++#1)
}:endloop0
{
    v0.qf32 = vadd(v0.qf32, v6.qf32)
}
{
    v6.qf32 = vmpy(v4.sf, v5.sf)
}
{
    v0.qf32 = vadd(v0.qf32, v6.qf32)
}
{
    v0.sf = v0.qf32
    jump .Ldf32_reduce
}
    .falign
.Ldf32_2vec:
{
    v6.qf32 = vmpy(v4.sf, v5.sf)
    v4 = vmem(r0++#1)
}
{
    v5 = vmem(r1++#1)
}
{
    v0.qf32 = vmpy(v4.sf, v5.sf)
}
{
    v0.qf32 = vadd(v0.qf32, v6.qf32)
}
{
    v0.sf = v0.qf32
    jump .Ldf32_reduce
}
    .falign
.Ldf32_1vec:
{
    v0.qf32 = vmpy(v4.sf, v5.sf)
}
{
    v0.sf = v0.qf32
}
.Ldf32_reduce:
    /* NG-ISA-11: normalize qf32 -> sf BEFORE horizontal vror tree! */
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
    .size q4_hvx_dot_f32_f32_v81, .-q4_hvx_dot_f32_f32_v81


/* ---------------------------------------------------------------------------
 * int32_t q4_hvx_xnor_popcnt_w1_v81(const uint8_t *w_bits, const uint8_t *x_bits,
 *                                   uint32_t n_bytes);
 *   r0 = w_bits (128B aligned), r1 = x_bits (128B aligned), r2 = n_bytes (mult 128)
 *   Returns (n_bytes * 8) - 2 * popcount(w_bits ^ x_bits) for 63.6 MB 1-bit lm_head!
 *   1,024 binary weights per iteration via vxor + vpopcount(v.h) + vdmpy(v.h, #1).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_xnor_popcnt_w1_v81
    .type  q4_hvx_xnor_popcnt_w1_v81, @function
q4_hvx_xnor_popcnt_w1_v81:
{
    r3 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    v0 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
    r4 = ##0x00010001
}
{
    r5 = asl(r2, #3)           /* total_bits = n_bytes * 8 */
    v2 = vsplat(r4)            /* 0x00010001: sums adjacent hword popcounts */
}
{
    loop0(.Lw1_loop, r3)
}
    .falign
.Lw1_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v6 = vxor(v4, v5)
}
{
    v7.h = vpopcount(v6.h)
}
{
    v0.w += vrmpy(v7.ub, v2.b) /* hi byte of each hword popcount [0..16] is 0! */
}:endloop0
{
    r6 = #64
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r7 = vextract(v0, r6)
}
{
    r7 = asl(r7, #1)
}
{
    r0 = sub(r5, r7)
    jumpr r31
}
    .size q4_hvx_xnor_popcnt_w1_v81, .-q4_hvx_xnor_popcnt_w1_v81


/* ---------------------------------------------------------------------------
 * Arm 21b (DFlash2 LmMode::Q1):
 * void q4_hvx_xnor_popcnt_w1_k2048_b8_v81(const uint8_t *w1_rows_128b [r0],
 *                                         const uint8_t *x_bits_8x256_128b [r1],
 *                                         uint32_t n_vocab [r2],
 *                                         int16_t *corr_out_nx8 [r3]);
 *   Computes corr[v * 8 + q] = 2048 - 2 * popcount(w1[v] ^ x_bits[q]) for
 *   v in [0, n_vocab), q in [0, 8), K == 2048 (256 B/row = 2 HVX vectors).
 *   Pins all 8 query bit-vectors (16 HVX regs v16..v31) ONCE across n_vocab rows,
 *   reads each 256 B weight row ONCE, and packs 2 queries/vector via vpacke for
 *   4-vector simultaneous horizontal reduction.
 *   0 B frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_xnor_popcnt_w1_k2048_b8_v81
    .type  q4_hvx_xnor_popcnt_w1_k2048_b8_v81, @function
q4_hvx_xnor_popcnt_w1_k2048_b8_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r4 = ##0x00010001
}
{
    v15 = vsplat(r4)            /* sums adjacent hword popcounts via vrmpy.ub.b */
    v16 = vmem(r1++#1)          /* x0 lo */
    r5 = #64
    r6 = #32
}
{
    v17 = vmem(r1++#1)          /* x0 hi */
    r7 = #16
    r8 = #8
}
{
    v18 = vmem(r1++#1)          /* x1 lo */
    r9 = #4
    r10 = #0
}
{
    v19 = vmem(r1++#1)          /* x1 hi */
    r11 = ##0x08000800          /* { 2048, 2048 } packed int16 */
}
{ v20 = vmem(r1++#1) }          /* x2 lo */
{ v21 = vmem(r1++#1) }          /* x2 hi */
{ v22 = vmem(r1++#1) }          /* x3 lo */
{ v23 = vmem(r1++#1) }          /* x3 hi */
{ v24 = vmem(r1++#1) }          /* x4 lo */
{ v25 = vmem(r1++#1) }          /* x4 hi */
{ v26 = vmem(r1++#1) }          /* x5 lo */
{ v27 = vmem(r1++#1) }          /* x5 hi */
{ v28 = vmem(r1++#1) }          /* x6 lo */
{ v29 = vmem(r1++#1) }          /* x6 hi */
{ v30 = vmem(r1++#1) }          /* x7 lo */
{
    v31 = vmem(r1+#0)           /* x7 hi */
    loop0(.Lw1_b8_loop, r2)
}
    .falign
.Lw1_b8_loop:
    /* Load 256 B vocab row ONCE */
{
    v0 = vmem(r0++#1)           /* w_lo */
}
{
    v1 = vmem(r0++#1)           /* w_hi */
    v2 = vxor(v0, v16)          /* q0 lo */
    v4 = vxor(v0, v18)          /* q1 lo */
}
    /* Pair (q0, q1) -> v8 */
{
    v2.h = vpopcount(v2.h)
    v3 = vxor(v1, v17)          /* q0 hi */
    v5 = vxor(v1, v19)          /* q1 hi */
}
{
    v3.h = vpopcount(v3.h)
    v6 = vxor(v0, v20)          /* q2 lo (prefetch XOR) */
    v7 = vxor(v1, v21)          /* q2 hi */
}
{
    v4.h = vpopcount(v4.h)
    v2.h = vadd(v2.h, v3.h)     /* q0 hword sum [0..32] */
}
{
    v5.h = vpopcount(v5.h)
    v2.w = vrmpy(v2.ub, v15.b)  /* q0 32-word sums [0..64] */
}
{
    v6.h = vpopcount(v6.h)      /* q2 lo */
    v4.h = vadd(v4.h, v5.h)     /* q1 hword sum [0..32] */
}
{
    v7.h = vpopcount(v7.h)      /* q2 hi */
    v4.w = vrmpy(v4.ub, v15.b)  /* q1 32-word sums [0..64] */
}
    /* Pair (q2, q3) -> v9 */
{
    v8.h = vshuffe(v4.h, v2.h)  /* v8 = interleaved (q0, q1) int16 */
    v4 = vxor(v0, v22)          /* q3 lo */
    v5 = vxor(v1, v23)          /* q3 hi */
}
{
    v4.h = vpopcount(v4.h)      /* q3 lo */
    v6.h = vadd(v6.h, v7.h)     /* q2 hword sum */
}
{
    v5.h = vpopcount(v5.h)      /* q3 hi */
    v6.w = vrmpy(v6.ub, v15.b)  /* q2 32-word sums */
}
{
    v2 = vxor(v0, v24)          /* q4 lo */
    v3 = vxor(v1, v25)          /* q4 hi */
    v4.h = vadd(v4.h, v5.h)     /* q3 hword sum */
}
    /* Pair (q4, q5) -> v10 */
{
    v2.h = vpopcount(v2.h)      /* q4 lo */
    v4.w = vrmpy(v4.ub, v15.b)  /* q3 32-word sums */
}
{
    v3.h = vpopcount(v3.h)      /* q4 hi */
    v9.h = vshuffe(v4.h, v6.h)  /* v9 = interleaved (q2, q3) int16 */
}
{
    v4 = vxor(v0, v26)          /* q5 lo */
    v5 = vxor(v1, v27)          /* q5 hi */
    v2.h = vadd(v2.h, v3.h)     /* q4 hword sum */
}
{
    v4.h = vpopcount(v4.h)      /* q5 lo */
    v2.w = vrmpy(v2.ub, v15.b)  /* q4 32-word sums */
}
{
    v5.h = vpopcount(v5.h)      /* q5 hi */
    v6 = vxor(v0, v28)          /* q6 lo */
    v7 = vxor(v1, v29)          /* q6 hi */
}
    /* Pair (q6, q7) -> v11 */
{
    v6.h = vpopcount(v6.h)      /* q6 lo */
    v4.h = vadd(v4.h, v5.h)     /* q5 hword sum */
}
{
    v7.h = vpopcount(v7.h)      /* q6 hi */
    v4.w = vrmpy(v4.ub, v15.b)  /* q5 32-word sums */
}
{
    v10.h = vshuffe(v4.h, v2.h) /* v10 = interleaved (q4, q5) int16 */
    v4 = vxor(v0, v30)          /* q7 lo */
    v5 = vxor(v1, v31)          /* q7 hi */
}
{
    v4.h = vpopcount(v4.h)      /* q7 lo */
    v6.h = vadd(v6.h, v7.h)     /* q6 hword sum */
}
{
    v5.h = vpopcount(v5.h)      /* q7 hi */
    v6.w = vrmpy(v6.ub, v15.b)  /* q6 32-word sums */
}
{
    v4.h = vadd(v4.h, v5.h)     /* q7 hword sum */
    v12 = vror(v8, r5)          /* start 5-stage horizontal reduction on v8 */
}
{
    v4.w = vrmpy(v4.ub, v15.b)  /* q7 32-word sums */
    v13 = vror(v9, r5)
    v8.h = vadd(v8.h, v12.h)
}
{
    v11.h = vshuffe(v4.h, v6.h) /* v11 = interleaved (q6, q7) int16 */
    v9.h = vadd(v9.h, v13.h)
}
{
    v14 = vror(v10, r5)
}
    /* Stage 1 (64B) finish + Stage 2 (32B) */
{
    v12 = vror(v11, r5)
    v10.h = vadd(v10.h, v14.h)
}
{
    v13 = vror(v8, r6)
    v11.h = vadd(v11.h, v12.h)
}
{
    v14 = vror(v9, r6)
    v8.h = vadd(v8.h, v13.h)
}
{
    v12 = vror(v10, r6)
    v9.h = vadd(v9.h, v14.h)
}
{
    v13 = vror(v11, r6)
    v10.h = vadd(v10.h, v12.h)
}
    /* Stage 3 (16B) */
{
    v14 = vror(v8, r7)
    v11.h = vadd(v11.h, v13.h)
}
{
    v12 = vror(v9, r7)
    v8.h = vadd(v8.h, v14.h)
}
{
    v13 = vror(v10, r7)
    v9.h = vadd(v9.h, v12.h)
}
{
    v14 = vror(v11, r7)
    v10.h = vadd(v10.h, v13.h)
}
    /* Stage 4 (8B) */
{
    v12 = vror(v8, r8)
    v11.h = vadd(v11.h, v14.h)
}
{
    v13 = vror(v9, r8)
    v8.h = vadd(v8.h, v12.h)
}
{
    v14 = vror(v10, r8)
    v9.h = vadd(v9.h, v13.h)
}
{
    v12 = vror(v11, r8)
    v10.h = vadd(v10.h, v14.h)
}
    /* Stage 5 (4B) */
{
    v13 = vror(v8, r9)
    v11.h = vadd(v11.h, v12.h)
}
{
    v14 = vror(v9, r9)
    v8.h = vadd(v8.h, v13.h)
}
{
    v12 = vror(v10, r9)
    v9.h = vadd(v9.h, v14.h)
}
{
    v13 = vror(v11, r9)
    v10.h = vadd(v10.h, v12.h)
}
{
    v11.h = vadd(v11.h, v13.h)
}
{
    r12 = vextract(v8, r10)     /* { m0, m1 } (isSolo) */
}
{
    r13 = vextract(v9, r10)     /* { m2, m3 } (isSolo) */
}
{
    r14 = vextract(v10, r10)    /* { m4, m5 } (isSolo) */
}
{
    r15 = vextract(v11, r10)    /* { m6, m7 } (isSolo) */
}
{
    r12 = vaddh(r12, r12)
    r13 = vaddh(r13, r13)
    r14 = vaddh(r14, r14)
    r15 = vaddh(r15, r15)
}
{
    r12 = vsubh(r11, r12)       /* { corr0, corr1 } */
    r13 = vsubh(r11, r13)       /* { corr2, corr3 } */
    r14 = vsubh(r11, r14)       /* { corr4, corr5 } */
    r15 = vsubh(r11, r15)       /* { corr6, corr7 } */
}
{
    memw(r3+#0)  = r12
    memw(r3+#4)  = r13
}
{
    memw(r3+#8)  = r14
    memw(r3+#12) = r15
    r3 = add(r3, #16)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_xnor_popcnt_w1_k2048_b8_v81, .-q4_hvx_xnor_popcnt_w1_k2048_b8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_q4_0_i8_v81(int8_t *dst_i8, const uint8_t *src_qs, uint32_t n_bytes_in);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_q4_0_i8_v81
    .type  q4_hvx_unpack_q4_0_i8_v81, @function
q4_hvx_unpack_q4_0_i8_v81:
{
    r3 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    if (!p0.new) jumpr:nt r31
}
{
    r4 = ##0x0F0F0F0F
    r6 = #4
}
{
    r5 = ##0x08080808
    v2 = vsplat(r4)
}
{
    v3 = vsplat(r5)
    loop0(.Lq4_loop, r3)
}
    .falign
.Lq4_loop:
{
    v4 = vmem(r1++#1)
}
{
    v5 = vand(v4, v2)
    v6.uh = vlsr(v4.uh, r6)
}
{
    v6 = vand(v6, v2)
    v5.b = vsub(v5.b, v3.b)
}
{
    v6.b = vsub(v6.b, v3.b)
    vmem(r0++#1) = v5
}
{
    vmem(r0++#1) = v6
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_q4_0_i8_v81, .-q4_hvx_unpack_q4_0_i8_v81


/* ---------------------------------------------------------------------------
 * Zero-vshuff Zero-vgather TILE32 Unpackers (Q4_LAYOUT_HVX_TILE32)
 *   W4: 128B -> 256 uint8 (v0=lo[0..127], v1=hi[0..127])
 *   W2: 128B -> 512 uint8 (v0..v3 = 2-bit slices 0,2,4,6)
 *   W3: 128B lo + 128B hi -> 512 uint8 (odd_row shifts hi >> 4)
 *   W6: 256B lo4 + 128B hi2 -> 512 uint8
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_tile32_w4_u8_v81
    .type  q4_hvx_unpack_tile32_w4_u8_v81, @function
q4_hvx_unpack_tile32_w4_u8_v81:
{
    v4 = vmem(r1+#0)
    r2 = ##0x0F0F0F0F
    r3 = #4
}
{
    v2 = vsplat(r2)
    v6.uh = vlsr(v4.uh, r3)
}
{
    v5 = vand(v4, v2)
    v6 = vand(v6, v2)
}
{
    vmem(r0+#0) = v5
}
{
    vmem(r0+#1) = v6
    jumpr r31
}
    .size q4_hvx_unpack_tile32_w4_u8_v81, .-q4_hvx_unpack_tile32_w4_u8_v81


    .p2align 5
    .globl q4_hvx_unpack_tile32_w2_u8_v81
    .type  q4_hvx_unpack_tile32_w2_u8_v81, @function
q4_hvx_unpack_tile32_w2_u8_v81:
{
    v4 = vmem(r1+#0)
    r2 = ##0x03030303
    r3 = #2
}
{
    v2 = vsplat(r2)
    r4 = #4
    r5 = #6
}
{
    v5 = vand(v4, v2)
    v6.uh = vlsr(v4.uh, r3)
}
{
    v7.uh = vlsr(v4.uh, r4)
    v6 = vand(v6, v2)
    vmem(r0+#0) = v5
}
{
    v8.uh = vlsr(v4.uh, r5)
    v7 = vand(v7, v2)
    vmem(r0+#1) = v6
}
{
    v8 = vand(v8, v2)
    vmem(r0+#2) = v7
}
{
    vmem(r0+#3) = v8
    jumpr r31
}
    .size q4_hvx_unpack_tile32_w2_u8_v81, .-q4_hvx_unpack_tile32_w2_u8_v81


/* void q4_hvx_unpack_tile32_w3_u8_v81(uint8_t *dst_512u8, const uint8_t *src_lo_128b,
 *                                     const uint8_t *src_hi_128b, uint32_t odd_row); */
    .p2align 5
    .globl q4_hvx_unpack_tile32_w3_u8_v81
    .type  q4_hvx_unpack_tile32_w3_u8_v81, @function
q4_hvx_unpack_tile32_w3_u8_v81:
{
    v4 = vmem(r1+#0)
    r4 = ##0x03030303
    p0 = cmp.gtu(r3, #0)
}
{
    v10 = vmem(r2+#0)
    r5 = ##0x04040404
    r6 = #4
}
{
    v2 = vsplat(r4)            /* mask 0x03 */
    v3 = vsplat(r5)            /* mask 0x04 */
    r7 = #2
    r8 = #1
}
{
    if (!p0) jump .Lw3_even
}
{
    v10.uh = vlsr(v10.uh, r6)  /* odd row: shift hi nibble down into bits [3:0] */
}
.Lw3_even:
{
    r9 = #6
    v5 = vand(v4, v2)          /* seg0 lo */
    v11.h = vasl(v10.h, r7)    /* bit0 -> bit2 */
}
{
    v11 = vand(v11, v3)
    v6.uh = vlsr(v4.uh, r7)    /* seg1 lo */
    v12.h = vasl(v10.h, r8)    /* bit1 -> bit2 */
}
{
    v5 = vor(v5, v11)
    v6 = vand(v6, v2)
    v12 = vand(v12, v3)
}
{
    v6 = vor(v6, v12)
    v7.uh = vlsr(v4.uh, r6)    /* seg2 lo */
    v13 = vand(v10, v3)        /* bit2 already at bit2 */
    vmem(r0+#0) = v5
}
{
    v7 = vand(v7, v2)
    v8.uh = vlsr(v4.uh, r9)    /* seg3 lo */
    v14.uh = vlsr(v10.uh, r8)  /* bit3 -> bit2 */
    vmem(r0+#1) = v6
}
{
    v7 = vor(v7, v13)
    v8 = vand(v8, v2)
    v14 = vand(v14, v3)
}
{
    v8 = vor(v8, v14)
    vmem(r0+#2) = v7
}
{
    vmem(r0+#3) = v8
    jumpr r31
}
    .size q4_hvx_unpack_tile32_w3_u8_v81, .-q4_hvx_unpack_tile32_w3_u8_v81


/* void q4_hvx_unpack_tile32_w6_u8_v81(uint8_t *dst_512u8, const uint8_t *src_lo_256b,
 *                                     const uint8_t *src_hi_128b); */
    .p2align 5
    .globl q4_hvx_unpack_tile32_w6_u8_v81
    .type  q4_hvx_unpack_tile32_w6_u8_v81, @function
q4_hvx_unpack_tile32_w6_u8_v81:
{
    v4 = vmem(r1+#0)           /* lo4 for seg 0, 1 */
    r3 = ##0x0F0F0F0F
    r5 = #4
}
{
    v5 = vmem(r1+#1)           /* lo4 for seg 2, 3 */
    r4 = ##0x30303030
    r6 = #2
}
{
    v10 = vmem(r2+#0)          /* hi2 for seg 0..3 */
    v2 = vsplat(r3)            /* 0x0F */
    v3 = vsplat(r4)            /* 0x30 */
}
{
    v6 = vand(v4, v2)          /* seg0 lo */
    v11.h = vasl(v10.h, r5)    /* hi[1:0] -> [5:4] */
    v7.uh = vlsr(v4.uh, r5)    /* seg1 lo */
}
{
    v11 = vand(v11, v3)
    v7 = vand(v7, v2)
    v12.h = vasl(v10.h, r6)    /* hi[3:2] -> [5:4] */
}
{
    v6 = vor(v6, v11)
    v12 = vand(v12, v3)
    v8 = vand(v5, v2)          /* seg2 lo */
}
{
    v7 = vor(v7, v12)
    v13 = vand(v10, v3)        /* hi[5:4] already at [5:4] */
    v9.uh = vlsr(v5.uh, r5)    /* seg3 lo */
    vmem(r0+#0) = v6
}
{
    v8 = vor(v8, v13)
    v9 = vand(v9, v2)
    v14.uh = vlsr(v10.uh, r6)  /* hi[7:6] -> [5:4] */
    vmem(r0+#1) = v7
}
{
    v14 = vand(v14, v3)
    vmem(r0+#2) = v8
}
{
    v9 = vor(v9, v14)
}
{
    vmem(r0+#3) = v9
    jumpr r31
}
    .size q4_hvx_unpack_tile32_w6_u8_v81, .-q4_hvx_unpack_tile32_w6_u8_v81


/* ---------------------------------------------------------------------------
 * Wave-8 P1: Fused 32-row HVX unpack + symmetric s8 (2*u - bias) + 64B-group
 * scatter directly into w_blk[s][32][64] (128B aligned via 2-row lockstep
 * vdeal(#-64)! Eliminates 256/128 scalar q4_copy_64b_u64 + u_tmp/s_tmp!).
 * 0 B stack frame, 0 spills, 0 calls, 0 scalar loads/stores.
 * --------------------------------------------------------------------------- */

/* void q4_hvx_unpack_scatter_w6_s8_32x512_v81(int8_t *w_blk_8x2048_128b [r0],
 *                                             const uint8_t *src_lo_base [r1],
 *                                             const uint8_t *src_hi_base [r2],
 *                                             uint32_t k_cols [r3]); */
.macro Q4_UNP_W6_SYM_ROW vd0, vd1, vd2, vd3
{
    v4 = vmem(r1+#0)
}
{
    v5 = vmem(r1+#1)
    r1 = add(r1, r14)
    \vd0 = vand(v4, v0)
}
{
    v10 = vmem(r2+#0)
    r2 = add(r2, r15)
    \vd1\().uh = vlsr(v4.uh, r4)
    \vd2 = vand(v5, v0)
}
{
    v11.h = vasl(v10.h, r4)
    v12.h = vasl(v10.h, r5)
    \vd1 = vand(\vd1, v0)
    v13 = vand(v10, v1)
}
{
    v11 = vand(v11, v1)
    v12 = vand(v12, v1)
    \vd3\().uh = vlsr(v5.uh, r4)
    v14.uh = vlsr(v10.uh, r5)
}
{
    \vd0 = vor(\vd0, v11)
    \vd1 = vor(\vd1, v12)
    \vd2 = vor(\vd2, v13)
    \vd3 = vand(\vd3, v0)
}
{
    v14 = vand(v14, v1)
    \vd0\().b = vadd(\vd0\().b, \vd0\().b)
    \vd1\().b = vadd(\vd1\().b, \vd1\().b)
    \vd2\().b = vadd(\vd2\().b, \vd2\().b)
}
{
    \vd3 = vor(\vd3, v14)
    \vd0\().b = vsub(\vd0\().b, v2.b)
    \vd1\().b = vsub(\vd1\().b, v2.b)
    \vd2\().b = vsub(\vd2\().b, v2.b)
}
{
    \vd3\().b = vadd(\vd3\().b, \vd3\().b)
}
{
    \vd3\().b = vsub(\vd3\().b, v2.b)
}
.endm

    .p2align 5
    .globl q4_hvx_unpack_scatter_w6_s8_32x512_v81
    .type  q4_hvx_unpack_scatter_w6_s8_32x512_v81, @function
q4_hvx_unpack_scatter_w6_s8_32x512_v81:
{
    r14 = lsr(r3, #1)              /* lo_stride = k_cols / 2 */
    r15 = lsr(r3, #2)              /* hi_stride = k_cols / 4 */
    r6  = add(r0, #2048)           /* s=1 */
    r7  = add(r0, #4096)           /* s=2 */
}
{
    r8  = add(r6, #4096)           /* s=3 */
    r9  = add(r7, #4096)           /* s=4 */
    r13 = ##0x0F0F0F0F
}
{
    v0  = vsplat(r13)              /* 0x0F mask */
    r10 = add(r8, #4096)           /* s=5 */
    r11 = add(r9, #4096)           /* s=6 */
}
{
    r13 = ##0x30303030
    r12 = add(r10, #4096)          /* s=7 */
    r3  = #-64                     /* vdeal Rt in r0..r7 */
}
{
    v1  = vsplat(r13)              /* 0x30 mask */
    r13 = ##0x3F3F3F3F
    r4  = #4
}
{
    v2  = vsplat(r13)              /* 63 bias */
    r5  = #2
    loop0(.Lunp_scat_w6_loop, #16)
}
    .falign
.Lunp_scat_w6_loop:
    Q4_UNP_W6_SYM_ROW v16, v17, v18, v19
    Q4_UNP_W6_SYM_ROW v20, v21, v22, v23
{
    v25:24 = vdeal(v20, v16, r3)   /* s0=[r2p|r2p+1], s1=[r2p|r2p+1] */
}
{
    v27:26 = vdeal(v21, v17, r3)   /* s2, s3 */
    vmem(r0++#1) = v24
}
{
    v29:28 = vdeal(v22, v18, r3)   /* s4, s5 */
    vmem(r6++#1) = v25
}
{
    v31:30 = vdeal(v23, v19, r3)   /* s6, s7 */
    vmem(r7++#1) = v26
}
{ vmem(r8++#1)  = v27 }
{ vmem(r9++#1)  = v28 }
{ vmem(r10++#1) = v29 }
{ vmem(r11++#1) = v30 }
{ vmem(r12++#1) = v31 }:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_scatter_w6_s8_32x512_v81, .-q4_hvx_unpack_scatter_w6_s8_32x512_v81


/* void q4_hvx_unpack_scatter_w2_s8_32x512_v81(int8_t *w_blk_8x2048_128b [r0],
 *                                             const uint8_t *src_base [r1],
 *                                             uint32_t k_cols [r2]);
 * Fused 32x512 W2_G64 / SPLIT_W6_hi2 unpack + symmetric s8 (2*u - 3) + 64B-group scatter
 * directly into w_blk[s][32][64] via 2-row lockstep vdeal(#-64). 0 spills, 0 scalar VTCM. */
.macro Q4_UNP_W2_SYM_ROW vd0, vd1, vd2, vd3
{
    v4 = vmem(r1+#0)
    r1 = add(r1, r14)
}
{
    \vd0 = vand(v4, v0)
    \vd1\().uh = vlsr(v4.uh, r4)
    \vd2\().uh = vlsr(v4.uh, r5)
}
{
    \vd3\().uh = vlsr(v4.uh, r15)
    \vd1 = vand(\vd1, v0)
    \vd2 = vand(\vd2, v0)
    \vd0\().b = vadd(\vd0\().b, \vd0\().b)
}
{
    \vd3 = vand(\vd3, v0)
    \vd1\().b = vadd(\vd1\().b, \vd1\().b)
    \vd2\().b = vadd(\vd2\().b, \vd2\().b)
    \vd0\().b = vsub(\vd0\().b, v0.b)
}
{
    \vd3\().b = vadd(\vd3\().b, \vd3\().b)
    \vd1\().b = vsub(\vd1\().b, v0.b)
    \vd2\().b = vsub(\vd2\().b, v0.b)
}
{
    \vd3\().b = vsub(\vd3\().b, v0.b)
}
.endm

    .p2align 5
    .globl q4_hvx_unpack_scatter_w2_s8_32x512_v81
    .type  q4_hvx_unpack_scatter_w2_s8_32x512_v81, @function
q4_hvx_unpack_scatter_w2_s8_32x512_v81:
{
    r14 = lsr(r2, #2)              /* hi_stride = k_cols / 4 */
    r6  = add(r0, #2048)           /* s=1 */
    r7  = add(r0, #4096)           /* s=2 */
}
{
    r8  = add(r6, #4096)           /* s=3 */
    r9  = add(r7, #4096)           /* s=4 */
    r13 = ##0x03030303
}
{
    v0  = vsplat(r13)              /* 0x03 mask AND bias 3 */
    r10 = add(r8, #4096)           /* s=5 */
    r11 = add(r9, #4096)           /* s=6 */
}
{
    r12 = add(r10, #4096)          /* s=7 */
    r3  = #-64                     /* vdeal Rt in r0..r7 */
    r4  = #2
    r5  = #4
}
{
    r15 = #6
    loop0(.Lunp_scat_w2_loop, #16)
}
    .falign
.Lunp_scat_w2_loop:
    Q4_UNP_W2_SYM_ROW v16, v17, v18, v19
    Q4_UNP_W2_SYM_ROW v20, v21, v22, v23
{
    v25:24 = vdeal(v20, v16, r3)   /* s0, s1 */
}
{
    v27:26 = vdeal(v21, v17, r3)   /* s2, s3 */
    vmem(r0++#1) = v24
}
{
    v29:28 = vdeal(v22, v18, r3)   /* s4, s5 */
    vmem(r6++#1) = v25
}
{
    v31:30 = vdeal(v23, v19, r3)   /* s6, s7 */
    vmem(r7++#1) = v26
}
{ vmem(r8++#1)  = v27 }
{ vmem(r9++#1)  = v28 }
{ vmem(r10++#1) = v29 }
{ vmem(r11++#1) = v30 }
{ vmem(r12++#1) = v31 }:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_scatter_w2_s8_32x512_v81, .-q4_hvx_unpack_scatter_w2_s8_32x512_v81


/* void q4_hvx_unpack_scatter_w4_s8_32x256_v81(int8_t *w_blk_4x2048_128b [r0],
 *                                             const uint8_t *src_base [r1],
 *                                             uint32_t k_cols [r2]); */
    .p2align 5
    .globl q4_hvx_unpack_scatter_w4_s8_32x256_v81
    .type  q4_hvx_unpack_scatter_w4_s8_32x256_v81, @function
q4_hvx_unpack_scatter_w4_s8_32x256_v81:
{
    r14 = lsr(r2, #1)              /* lo_stride = k_cols / 2 */
    r6  = add(r0, #2048)           /* s=1 */
    r7  = add(r0, #4096)           /* s=2 */
}
{
    r9  = ##0x0F0F0F0F
    r8  = add(r6, #4096)           /* s=3 */
    r3  = #-64                     /* vdeal Rt in r0..r7 */
}
{
    v0  = vsplat(r9)               /* 0x0F mask AND bias 15 */
    r4  = #4
    loop0(.Lunp_scat_w4_loop, #16)
}
    .falign
.Lunp_scat_w4_loop:
{
    v4 = vmem(r1+#0)               /* row 2p */
    r1 = add(r1, r14)
}
{
    v5 = vmem(r1+#0)               /* row 2p+1 */
    r1 = add(r1, r14)
    v16 = vand(v4, v0)
    v17.uh = vlsr(v4.uh, r4)
}
{
    v17 = vand(v17, v0)
    v20 = vand(v5, v0)
    v21.uh = vlsr(v5.uh, r4)
    v16.b = vadd(v16.b, v16.b)
}
{
    v21 = vand(v21, v0)
    v17.b = vadd(v17.b, v17.b)
    v20.b = vadd(v20.b, v20.b)
    v16.b = vsub(v16.b, v0.b)
}
{
    v21.b = vadd(v21.b, v21.b)
    v17.b = vsub(v17.b, v0.b)
    v20.b = vsub(v20.b, v0.b)
}
{
    v21.b = vsub(v21.b, v0.b)
    v25:24 = vdeal(v20, v16, r3)   /* s0, s1 */
}
{
    v27:26 = vdeal(v21, v17, r3)   /* s2, s3 */
    vmem(r0++#1) = v24
}
{ vmem(r6++#1) = v25 }
{ vmem(r7++#1) = v26 }
{ vmem(r8++#1) = v27 }:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_scatter_w4_s8_32x256_v81, .-q4_hvx_unpack_scatter_w4_s8_32x256_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_tile32_w4_f16_magic_v81(uint16_t *dst_256f16, const uint8_t *src_128b);
 *   0-ULP IEEE binary16 magic-bias unpack for uniform scale_exp_bias = +7 (128x):
 *     FP16(0x4801 | (q << 1)) + (-8.125h [0xC810]) == (2*q - 15) / 128.0f EXACTLY!
 *   r0 = dst_256f16 (512B, 128B aligned), r1 = src_128b (128B aligned)
 *   Outputs linear order: [0..127] from low nibbles, [128..255] from high nibbles!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_tile32_w4_f16_magic_v81
    .type  q4_hvx_unpack_tile32_w4_f16_magic_v81, @function
q4_hvx_unpack_tile32_w4_f16_magic_v81:
{
    v4 = vmem(r1+#0)
    r2 = ##0x0F0F0F0F
    r6 = #4
}
{
    r3 = ##0x48014801          /* Q4_MAGIC_W4_OR = 0x4801 (exp=18 -> 8.0, LSB=1) */
    v2 = vsplat(r2)
    r7 = #1
}
{
    r4 = ##0xC810C810          /* Q4_MAGIC_W4_SUB_F16 = -8.125h (0-ULP Sterbenz!) */
    v14 = vsplat(r3)
    r5 = #-2                   /* interleave halfwords after vzxt (r0..r7 reg class) */
}
{
    v15 = vsplat(r4)
    v5 = vand(v4, v2)          /* lo nibbles [0..127] */
    v6.uh = vlsr(v4.uh, r6)
}
{
    v6 = vand(v6, v2)          /* hi nibbles [128..255] */
    v9:8.uh = vzxt(v5.ub)      /* v8=even bytes, v9=odd bytes */
}
{
    v11:10.uh = vzxt(v6.ub)    /* v10=even bytes, v11=odd bytes */
    v8.h = vasl(v8.h, r7)
    v9.h = vasl(v9.h, r7)
}
{
    v10.h = vasl(v10.h, r7)
    v11.h = vasl(v11.h, r7)
    v8 = vor(v8, v14)
    v9 = vor(v9, v14)
}
{
    v10 = vor(v10, v14)
    v11 = vor(v11, v14)
    v8.qf16 = vadd(v8.hf, v15.hf)
    v9.qf16 = vadd(v9.hf, v15.hf)
}
{
    v10.qf16 = vadd(v10.hf, v15.hf)
    v11.qf16 = vadd(v11.hf, v15.hf)
}
{
    v8.hf = v8.qf16
    v9.hf = v9.qf16
}
{
    v10.hf = v10.qf16
    v11.hf = v11.qf16
}
{
    v13:12 = vshuff(v9, v8, r5)   /* linear [0..63] in v12, [64..127] in v13 */
}
{
    v9:8 = vshuff(v11, v10, r5)   /* linear [128..191] in v8, [192..255] in v9 */
    vmem(r0+#0) = v12
}
{
    vmem(r0+#1) = v13
}
{
    vmem(r0+#2) = v8
}
{
    vmem(r0+#3) = v9
    jumpr r31
}
    .size q4_hvx_unpack_tile32_w4_f16_magic_v81, .-q4_hvx_unpack_tile32_w4_f16_magic_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_iq4nl_i8_v81(int8_t *dst_256i8, const uint8_t *src_128b,
 *                                 const int8_t *lut_128b);
 *   Zero-VTCM-gather register LUT unpack for GGML IQ4_NL / IQ4_XS (16 entries).
 *   r2 points to a 128B-aligned vector repeating kvalues_iq4nl[16] as int8 bytes
 *   packed for vlut32 (each byte repeated or 32-entry table in low 32 bytes).
 *   Uses vshuff/vlut32: Vd.b = vlut32(Vu.b, Vv.b, Rt) -> 128 lookups in 1 cycle!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_iq4nl_i8_v81
    .type  q4_hvx_unpack_iq4nl_i8_v81, @function
q4_hvx_unpack_iq4nl_i8_v81:
{
    v4 = vmem(r1+#0)
    r3 = ##0x0F0F0F0F
    r4 = #4
}
{
    v3 = vmem(r2+#0)           /* plain 16B-replicated kvalues_iq4nl[128] */
    v2 = vsplat(r3)
    r5 = #0
    r6 = #-1
}
{
    v1:0 = vshuff(v3, v3, r6)  /* duplicate bytes [k0,k0,k1,k1,...] for vlut32 even/odd banks */
    v5 = vand(v4, v2)
}
{
    v6.uh = vlsr(v4.uh, r4)
    v7.b = vlut32(v5.b, v0.b, r5)
}
{
    v6 = vand(v6, v2)
    vmem(r0+#0) = v7
}
{
    v8.b = vlut32(v6.b, v0.b, r5)
}
{
    vmem(r0+#1) = v8
    jumpr r31
}
    .size q4_hvx_unpack_iq4nl_i8_v81, .-q4_hvx_unpack_iq4nl_i8_v81


/* ===========================================================================
 * Legacy GGML / HVX_PLANAR Vectorized Dots & Unpackers (#103 — 0 spills!)
 * =========================================================================== */

/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_i8_g32_quads_v81(const int8_t *w, const int8_t *x,
 *                                  uint32_t n_vecs, int32_t *out_dots);
 *   For each 128B vector k in 0..n_vecs-1, writes 4 exact group-32 int32 dots.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_i8_g32_quads_v81
    .type  q4_hvx_dot_i8_g32_quads_v81, @function
q4_hvx_dot_i8_g32_quads_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #16
    r5 = #8
}
{
    r6 = #4
    r7 = #0
    r8 = #32
    r9 = #64
}
{
    r10 = #96
    loop0(.Ldi8_g32_loop, r2)
}
    .falign
.Ldi8_g32_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v0.w = vrmpy(v4.b, v5.b)
}
{
    v1 = vror(v0, r4)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r5)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r12 = vextract(v0, r7)
}
{
    r13 = vextract(v0, r8)
}
{
    r14 = vextract(v0, r9)
}
{
    r15 = vextract(v0, r10)
}
{
    memw(r3+#0) = r12
    memw(r3+#4) = r13
}
{
    memw(r3+#8)  = r14
    memw(r3+#12) = r15
    r3 = add(r3, #16)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_i8_g32_quads_v81, .-q4_hvx_dot_i8_g32_quads_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_u8_g32_quads_v81(const uint8_t *w_u8, const int8_t *x_i8,
 *                                  uint32_t n_vecs, int32_t *out_dots);
 *   Unsigned-weight x signed-act variant (Q4_K, Q5_K).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_u8_g32_quads_v81
    .type  q4_hvx_dot_u8_g32_quads_v81, @function
q4_hvx_dot_u8_g32_quads_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #16
    r5 = #8
}
{
    r6 = #4
    r7 = #0
    r8 = #32
    r9 = #64
}
{
    r10 = #96
    loop0(.Ldu8_g32_loop, r2)
}
    .falign
.Ldu8_g32_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v0.w = vrmpy(v4.ub, v5.b)
}
{
    v1 = vror(v0, r4)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r5)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r12 = vextract(v0, r7)
}
{
    r13 = vextract(v0, r8)
}
{
    r14 = vextract(v0, r9)
}
{
    r15 = vextract(v0, r10)
}
{
    memw(r3+#0) = r12
    memw(r3+#4) = r13
}
{
    memw(r3+#8)  = r14
    memw(r3+#12) = r15
    r3 = add(r3, #16)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_u8_g32_quads_v81, .-q4_hvx_dot_u8_g32_quads_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_i8_g16_octs_v81(const int8_t *w, const int8_t *x,
 *                                 uint32_t n_vecs, int32_t *out_dots);
 *   For each 128B vector k in 0..n_vecs-1, writes 8 exact group-16 int32 dots
 *   (Q6_K, IQ2_S, IQ2_XS, IQ1_M).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_i8_g16_octs_v81
    .type  q4_hvx_dot_i8_g16_octs_v81, @function
q4_hvx_dot_i8_g16_octs_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #8
    r5 = #4
}
{
    r6 = #0
    r7 = #16
    r8 = #32
    r9 = #48
}
{
    r10 = #64
    r11 = #80
    loop0(.Ldi8_g16_loop, r2)
}
    .falign
.Ldi8_g16_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v0.w = vrmpy(v4.b, v5.b)
}
{
    v1 = vror(v0, r4)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r5)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r12 = vextract(v0, r6)
}
{
    r13 = vextract(v0, r7)
}
{
    r14 = vextract(v0, r8)
}
{
    r15 = vextract(v0, r9)
}
{
    memw(r3+#0) = r12
    memw(r3+#4) = r13
}
{
    memw(r3+#8)  = r14
    memw(r3+#12) = r15
    r14 = #96
    r15 = #112
}
{
    r12 = vextract(v0, r10)
}
{
    r13 = vextract(v0, r11)
}
{
    r14 = vextract(v0, r14)
}
{
    r15 = vextract(v0, r15)
}
{
    memw(r3+#16) = r12
    memw(r3+#20) = r13
}
{
    memw(r3+#24) = r14
    memw(r3+#28) = r15
    r3 = add(r3, #32)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_i8_g16_octs_v81, .-q4_hvx_dot_i8_g16_octs_v81


/* ---------------------------------------------------------------------------
 * float q4_hvx_dot_bf16_f32_v81(const uint16_t *w_bf16, const float *x_f32,
 *                               uint32_t n_elems);
 *   Exact FP32 qf32 dot product of BF16 weights with FP32 activations (0 act loss!).
 *   EG-A2(a): Single-insn vunpackoor (Vxx.w |= vunpacko(Vu.h)) eliminates
 *   vzxt + 2x vasl #16 + vshuff #-4 (~1.60x faster, 0-ULP linear order).
 *   r0 = w_bf16 (128B aligned), r1 = x_f32 (128B aligned), r2 = n_elems (mult 64).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_bf16_f32_v81
    .type  q4_hvx_dot_bf16_f32_v81, @function
q4_hvx_dot_bf16_f32_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    v0 = #0
    v1 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    v4 = vmem(r0++#1)
    v6 = #0
    v7 = #0
}
{
    v8 = vmem(r1++#1)
    v7:6.w |= vunpacko(v4.h)
    r3 = add(r3, #-1)
}
{
    p1 = cmp.gtu(r3, #0)
    if (!p1.new) jump:nt .Ldbf32_single
    v9 = vmem(r1++#1)
}
{
    loop0(.Ldbf32_loop, r3)
}
    .falign
.Ldbf32_loop:
{
    v12.qf32 = vmpy(v6.sf, v8.sf)
    v4 = vmem(r0++#1)
    v10 = #0
}
{
    v13.qf32 = vmpy(v7.sf, v9.sf)
    v0.qf32 = vadd(v0.qf32, v12.qf32)
    v11 = #0
}
{
    v11:10.w |= vunpacko(v4.h)
    v8 = vmem(r1++#1)
}
{
    v1.qf32 = vadd(v1.qf32, v13.qf32)
    v9 = vmem(r1++#1)
    v6 = v10
    v7 = v11
}:endloop0
{
    v12.qf32 = vmpy(v6.sf, v8.sf)
}
{
    v13.qf32 = vmpy(v7.sf, v9.sf)
    v0.qf32 = vadd(v0.qf32, v12.qf32)
}
{
    v1.qf32 = vadd(v1.qf32, v13.qf32)
}
    /* NG-ISA-11: normalize both qf32 accumulators to sf BEFORE merge & vror tree! */
{
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
    jump .Ldbf32_reduce
}
.Ldbf32_single:
{
    v0.qf32 = vmpy(v6.sf, v8.sf)
}
{
    v1.qf32 = vmpy(v7.sf, v9.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
}
.Ldbf32_reduce:
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    r6 = #64
}
{
    v0.sf = v0.qf32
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
    .size q4_hvx_dot_bf16_f32_v81, .-q4_hvx_dot_bf16_f32_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_q4_0_blk_i8_v81(int8_t *dst_i8, const uint8_t *qs_128b,
 *                                    uint32_t n_blks);
 *   Each block = 128B qs (8 x 32-elem GGML Q4_0 blocks) -> 256 linear int8 (q-8).
 *   Deinterleaves 16B lo/hi halves per 32-elem block via vshuff(#-16)!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_q4_0_blk_i8_v81
    .type  q4_hvx_unpack_q4_0_blk_i8_v81, @function
q4_hvx_unpack_q4_0_blk_i8_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r3 = ##0x0F0F0F0F
    r4 = #4
}
{
    r5 = ##0x08080808
    r6 = #-16
    v2 = vsplat(r3)
}
{
    v3 = vsplat(r5)
    loop0(.Lq40b_loop, r2)
}
    .falign
.Lq40b_loop:
{
    v4 = vmem(r1++#1)
}
{
    v5 = vand(v4, v2)
    v6.uh = vlsr(v4.uh, r4)
}
{
    v6 = vand(v6, v2)
    v5.b = vsub(v5.b, v3.b)
}
{
    v6.b = vsub(v6.b, v3.b)
}
{
    v9:8 = vshuff(v6, v5, r6)      /* [lo0,hi0,lo1,hi1,lo2,hi2,lo3,hi3] | [lo4..hi7] */
}
{
    vmem(r0++#1) = v8
}
{
    vmem(r0++#1) = v9
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_q4_0_blk_i8_v81, .-q4_hvx_unpack_q4_0_blk_i8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_q4_k_u8_v81(uint8_t *dst_u8, const uint8_t *qs_128b,
 *                                uint32_t n_blks);
 *   Each block = 128B qs (1 GGML Q4_K super-block of 256 elems) -> 256 linear u8 [0..15].
 *   Interleaves 32B lo/hi halves per 64-elem group via vshuff(#-32)!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_q4_k_u8_v81
    .type  q4_hvx_unpack_q4_k_u8_v81, @function
q4_hvx_unpack_q4_k_u8_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r3 = ##0x0F0F0F0F
    r4 = #4
}
{
    r5 = #-32
    v2 = vsplat(r3)
    loop0(.Lq4k_loop, r2)
}
    .falign
.Lq4k_loop:
{
    v4 = vmem(r1++#1)
}
{
    v5 = vand(v4, v2)
    v6.uh = vlsr(v4.uh, r4)
}
{
    v6 = vand(v6, v2)
}
{
    v9:8 = vshuff(v6, v5, r5)      /* [lo0,hi0,lo1,hi1] | [lo2,hi2,lo3,hi3] */
}
{
    vmem(r0++#1) = v8
}
{
    vmem(r0++#1) = v9
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_q4_k_u8_v81, .-q4_hvx_unpack_q4_k_u8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_q5_k_u8_v81(uint8_t *dst_u8, const uint8_t *qs_128b,
 *                                const uint8_t *qh_128b, uint32_t n_blks);
 *   Unpacks n_blks (1..4) contiguous GGML Q5_K super-blocks from ONE 128B aligned
 *   qh vector (4 x 32B) + n_blks x 128B qs vectors -> n_blks x 256 linear u8 [0..31].
 *   100% PIC-clean: all bitmask vectors constructed in registers (zero .rodata loads).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_q5_k_u8_v81
    .type  q4_hvx_unpack_q5_k_u8_v81, @function
q4_hvx_unpack_q5_k_u8_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #4
    r5 = #-32
}
{
    r6 = #-64
    r7 = #32
    r8 = ##0x01010101
}
{
    r9 = ##0x02020202
    r10 = ##0x04040404
}
{
    r11 = ##0x08080808
    v20 = vsplat(r8)
    v21 = vsplat(r9)
}
{
    r12 = ##0x0F0F0F0F
    r13 = ##0x10101010
}
{
    v22 = vsplat(r10)
    v23 = vsplat(r11)
}
{
    v25:24 = vshuff(v21, v20, r5)  /* v24 = [0x01x32, 0x02x32, ...] */
    v2 = vmem(r2+#0)               /* qh[0..127] (4 blocks x 32B) */
}
{
    v27:26 = vshuff(v23, v22, r5)  /* v26 = [0x04x32, 0x08x32, ...] */
    v22 = vsplat(r12)              /* 0x0F */
    v23 = vsplat(r13)              /* 0x10 */
}
{
    v21:20 = vshuff(v26, v24, r6)  /* v20 = [0x01x32, 0x02x32, 0x04x32, 0x08x32] */
    v0 = #0
}
{
    v21.h = vasl(v20.h, r4)        /* v21 = [0x10x32, 0x20x32, 0x40x32, 0x80x32] */
    loop0(.Lq5k_loop, r3)
}
    .falign
.Lq5k_loop:
{
    v4 = vmem(r1++#1)
    v11:10 = vshuff(v2, v2, r5)    /* v10 = [q0, q0, q1, q1] */
}
{
    v5 = vand(v4, v22)
    v13:12 = vshuff(v10, v10, r6)  /* v12 = [q0 x 4] */
}
{
    v6.uh = vlsr(v4.uh, r4)
    v14 = vand(v12, v20)
    v15 = vand(v12, v21)
    v2 = vror(v2, r7)              /* advance next 32B qh block into [0..31] */
}
{
    v6 = vand(v6, v22)
    q0 = vcmp.gt(v14.ub, v0.ub)
}
{
    v9:8 = vshuff(v6, v5, r5)      /* low 4 bits: [lo0,hi0,lo1,hi1] | [lo2,hi2,lo3,hi3] */
    q1 = vcmp.gt(v15.ub, v0.ub)
    v14 = vmux(q0, v23, v0)
}
{
    v15 = vmux(q1, v23, v0)
    v8 = vor(v8, v14)
}
{
    v9 = vor(v9, v15)
    vmem(r0++#1) = v8
}
{
    vmem(r0++#1) = v9
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_q5_k_u8_v81, .-q4_hvx_unpack_q5_k_u8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_q6_k_i8_v81(int8_t *dst_i8, const uint8_t *ql_128b,
 *                                const uint8_t *qh_128b, uint32_t n_blks);
 *   Unpacks n_blks (1..2) contiguous GGML Q6_K super-blocks from ONE 128B aligned
 *   qh vector (2 x 64B) + n_blks x 128B ql vectors -> n_blks x 256 signed i8 [-32..31].
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_q6_k_i8_v81
    .type  q4_hvx_unpack_q6_k_i8_v81, @function
q4_hvx_unpack_q6_k_i8_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #4
    r5 = #-32
}
{
    r6 = #-64
    r7 = #64
    r8 = ##0x01010101
}
{
    r9 = ##0x04040404
    r10 = ##0x10101010
}
{
    r11 = ##0x40404040
    v20 = vsplat(r8)
    v21 = vsplat(r9)
}
{
    r12 = ##0x0F0F0F0F
    r13 = ##0x20202020
}
{
    v22 = vsplat(r10)
    v23 = vsplat(r11)
}
{
    v25:24 = vshuff(v21, v20, r5)  /* v24 = [0x01x32, 0x04x32, ...] */
    v2 = vmem(r2+#0)               /* qh[0..127] (2 blocks x 64B) */
    r14 = #1
}
{
    v27:26 = vshuff(v23, v22, r5)  /* v26 = [0x10x32, 0x40x32, ...] */
    v22 = vsplat(r12)              /* 0x0F */
    v23 = vsplat(r10)              /* 0x10 */
}
{
    v21:20 = vshuff(v26, v24, r6)  /* v20 = [0x01x32, 0x04x32, 0x10x32, 0x40x32] */
    v24 = vsplat(r13)              /* 0x20 (also = 32 for signed subtraction!) */
    v0 = #0
}
{
    v21.h = vasl(v20.h, r14)       /* v21 = [0x02x32, 0x08x32, 0x20x32, 0x80x32] */
    loop0(.Lq6k_loop, r3)
}
    .falign
.Lq6k_loop:
{
    v4 = vmem(r1++#1)
    v11:10 = vshuff(v2, v2, r5)    /* v10 = [h0, h0, h1, h1] */
}
{
    v5 = vand(v4, v22)
    v13:12 = vshuff(v10, v10, r6)  /* v12 = [h0 x 4], v13 = [h1 x 4] */
}
{
    v6.uh = vlsr(v4.uh, r4)
    v14 = vand(v12, v20)
    v15 = vand(v12, v21)
    v2 = vror(v2, r7)              /* advance next 64B qh block into [0..63] */
}
{
    v6 = vand(v6, v22)
    v16 = vand(v13, v20)
    v17 = vand(v13, v21)
    q0 = vcmp.gt(v14.ub, v0.ub)
}
{
    v9:8 = vshuff(v6, v5, r6)      /* v8 = [lo(a0),lo(c0),hi(a0),hi(c0)], v9 = n=1 */
    q1 = vcmp.gt(v15.ub, v0.ub)
    v14 = vmux(q0, v23, v0)
}
{
    q2 = vcmp.gt(v16.ub, v0.ub)
    v15 = vmux(q1, v24, v0)
    v8 = vor(v8, v14)
}
{
    q3 = vcmp.gt(v17.ub, v0.ub)
    v16 = vmux(q2, v23, v0)
    v8 = vor(v8, v15)
}
{
    v17 = vmux(q3, v24, v0)
    v8.b = vsub(v8.b, v24.b)       /* q - 32 */
    v9 = vor(v9, v16)
}
{
    v9 = vor(v9, v17)
    vmem(r0++#1) = v8
}
{
    v9.b = vsub(v9.b, v24.b)       /* q - 32 */
}
{
    vmem(r0++#1) = v9
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_q6_k_i8_v81, .-q4_hvx_unpack_q6_k_i8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_iq4_xs_i8_v81(int8_t *dst_i8, const uint8_t *qs_128b,
 *                                  const int8_t *lut_128b, uint32_t n_blks);
 *   Zero-vgather vlut32 unpack for GGML IQ4_XS (1 super-block=128B qs) & IQ4_NL (8x16B).
 *   Deinterleaves 16B lo/hi halves per 32-elem sub-block via vshuff(#-16)!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_iq4_xs_i8_v81
    .type  q4_hvx_unpack_iq4_xs_i8_v81, @function
q4_hvx_unpack_iq4_xs_i8_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r4 = ##0x0F0F0F0F
    r5 = #4
}
{
    v3 = vmem(r2+#0)               /* 16B-replicated kvalues_iq4nl[128] */
    v2 = vsplat(r4)
    r6 = #-1
    r7 = #-16
}
{
    v1:0 = vshuff(v3, v3, r6)      /* duplicate bytes for vlut32 even/odd banks */
    r4 = #0
    loop0(.Liq4xs_loop, r3)
}
    .falign
.Liq4xs_loop:
{
    v4 = vmem(r1++#1)
}
{
    v5 = vand(v4, v2)
    v6.uh = vlsr(v4.uh, r5)
}
{
    v6 = vand(v6, v2)
    v7.b = vlut32(v5.b, v0.b, r4)
}
{
    v8.b = vlut32(v6.b, v0.b, r4)
}
{
    v11:10 = vshuff(v8, v7, r7)    /* linear 16B lo/hi interleaved per 32-elem group */
}
{
    vmem(r0++#1) = v10
}
{
    vmem(r0++#1) = v11
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_iq4_xs_i8_v81, .-q4_hvx_unpack_iq4_xs_i8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_apply_signs_256_v81(int8_t *dst_256i8, const uint8_t *signs_128b,
 *                                 uint32_t signs_byte_off);
 *   In-place sign negation of 256 unsigned magnitude bytes (<= 127) using 32 packed
 *   sign bytes at signs_128b + signs_byte_off (bit j of signs[k] => negate dst[8k+j]).
 *   r0 = dst_256i8 (128B aligned), r1 = signs_128b (128B aligned), r2 = byte_off (0..96).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_apply_signs_256_v81
    .type  q4_hvx_apply_signs_256_v81, @function
q4_hvx_apply_signs_256_v81:
{
    v10 = vmem(r1+#0)
    r3 = #-1
    r4 = #-2
    r5 = #-4
}
{
    v10 = vror(v10, r2)            /* signs[0..31] now in bytes [0..31] */
    r6 = ##0x08040201
    v0 = #0
}
{
    r7 = ##0x80402010
    v13:12 = vshuff(v10, v10, r3)  /* repeat x2 */
    v20 = vsplat(r6)
}
{
    v21 = vsplat(r7)
    v15:14 = vshuff(v12, v12, r4)  /* repeat x4 */
    v4 = vmem(r0+#0)
}
{
    v17:16 = vshuff(v14, v14, r5)  /* v16 = signs[0..15] x8, v17 = signs[16..31] x8 */
    v5 = vmem(r0+#1)
}
{
    v23:22 = vshuff(v21, v20, r5)  /* v22 = [0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80] x16 */
    v8.b = vsub(v0.b, v4.b)
    v9.b = vsub(v0.b, v5.b)
}
{
    v6 = vand(v16, v22)
    v7 = vand(v17, v22)
}
{
    q0 = vcmp.gt(v6.ub, v0.ub)
}
{
    q1 = vcmp.gt(v7.ub, v0.ub)
    v4 = vmux(q0, v8, v4)
}
{
    v5 = vmux(q1, v9, v5)
    vmem(r0+#0) = v4
}
{
    vmem(r0+#1) = v5
    jumpr r31
}
    .size q4_hvx_apply_signs_256_v81, .-q4_hvx_apply_signs_256_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_iq3_s_i8_v81(int8_t *dst_256i8_vtcm, const uint32_t *lut_vtcm,
 *                                 const uint8_t *qs_128b, uint32_t qs_byte_off,
 *                                 uint32_t qh_lo_u32, uint32_t qh_hi_u32);
 *   VTCM vgather.w unpack of 64 u32 grid entries (256 magnitude bytes) for BOTH:
 *     - IQ3_S:   lut=vtcm->luts.iq3s (512 x u32), qh = 8 bytes packed in (r4, r5)
 *     - IQ3_XXS: lut=vtcm->luts.iq3xxs (256 x u32), r4=0, r5=0 (m0 auto-clamped to 1023!)
 *   Zero scalar byte loops! dst_256i8_vtcm MUST reside in VTCM (128B aligned).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_iq3_s_i8_v81
    .type  q4_hvx_unpack_iq3_s_i8_v81, @function
q4_hvx_unpack_iq3_s_i8_v81:
{
    v4 = vmem(r2+#0)
    r6 = #-4
    r7 = #-1
    r8 = or(r4, r5)
}
{
    v10 = vsplat(r4)               /* qh[0..3] */
    v11 = vsplat(r5)               /* qh[4..7] */
    p0 = cmp.eq(r8, #0)
    r9 = #2047
}
{
    if (p0) r9 = #1023             /* tight 1024B VTCM mask whenever qh==0 (IQ3_XXS!) */
    v13:12 = vshuff(v11, v10, r6)  /* v12[0..7] = qh[0..7] */
    r10 = ##0x08040201
}
{
    m0 = r9
    r11 = ##0x80402010
    v4 = vror(v4, r3)              /* v4[0..63] = qs[0..63] */
}
{
    v20 = vsplat(r10)
    v21 = vsplat(r11)
    v15:14 = vshuff(v12, v12, r7)  /* qh repeat x2 */
}
{
    r2 = #-2                       /* r2 dead after vmem; keep vshuff Rt in r0..r7 */
    r13 = ##0x01010101
    v0 = #0
}
{
    v17:16 = vshuff(v14, v14, r2)  /* qh repeat x4 */
    v24 = vsplat(r13)              /* 0x01 */
    r14 = #8
    r15 = #2
}
{
    v13:12 = vshuff(v16, v16, r6)  /* v12[0..63] = qh[ib32] repeated x8 */
    v7:6.uh = vzxt(v4.ub)          /* qs even/odd u16 */
}
{
    v9:8 = vshuff(v7, v6, r2)      /* v8 = linear qs[0..63] as u16 (1 permute/pkt) */
}
{
    v23:22 = vshuff(v21, v20, r6)  /* v22 = [0x01..0x80] x16 */
}
{
    v12 = vand(v12, v22)
}
{
    q0 = vcmp.gt(v12.ub, v0.ub)
}
{
    v12 = vmux(q0, v24, v0)        /* hi_bit[0..63] in {0, 1} */
}
{
    v7:6.uh = vzxt(v12.ub)
}
{
    v11:10 = vshuff(v7, v6, r2)    /* v10 = linear hi_bit[0..63] as u16 */
}
{
    v10.h = vasl(v10.h, r14)       /* hi_bit << 8 (0 or 256) */
}
{
    v8 = vor(v8, v10)              /* idx[0..63] in [0..511] */
}
{
    v8.h = vasl(v8.h, r15)         /* byte_off[0..63] = idx * 4 */
}
{
    v7:6.uw = vzxt(v8.uh)
}
{
    v9:8 = vshuff(v7, v6, r6)      /* v8 = off[0..31] u32, v9 = off[32..63] u32 */
}
{
    vtmp.w = vgather(r1, m0, v8.w).w
    vmem(r0+#0) = vtmp.new
}
{
    vtmp.w = vgather(r1, m0, v9.w).w
    vmem(r0+#1) = vtmp.new
}
{
    jumpr r31
}
    .size q4_hvx_unpack_iq3_s_i8_v81, .-q4_hvx_unpack_iq3_s_i8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_vgather_u64_i8_v81(int8_t *dst_256i8_vtcm, const uint32_t *lut_lo_vtcm,
 *                                const uint32_t *lut_hi_vtcm, uint32_t lut_mask,
 *                                const uint32_t *off_32_u32, uint32_t *tmp_256_vtcm);
 *   Gathers 32 split-u32 64-bit IQ grid entries -> 256 linear bytes (IQ2_S/XS/XXS, IQ1_M/S).
 *   Both dst_256i8_vtcm and tmp_256_vtcm MUST be 128B aligned in VTCM!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_vgather_u64_i8_v81
    .type  q4_hvx_vgather_u64_i8_v81, @function
q4_hvx_vgather_u64_i8_v81:
{
    m0 = r3
    v4 = vmem(r4+#0)               /* 32 x u32 byte offsets */
    r6 = #-4
}
{
    vtmp.w = vgather(r1, m0, v4.w).w
    vmem(r5+#0) = vtmp.new
}
{
    vtmp.w = vgather(r2, m0, v4.w).w
    vmem(r5+#1) = vtmp.new
}
{
    v6 = vmem(r5+#0)
}
{
    v7 = vmem(r5+#1)
}
{
    v9:8 = vshuff(v7, v6, r6)      /* interleave [lo0, hi0, lo1, hi1, ...] */
}
{
    vmem(r0+#0) = v8
}
{
    vmem(r0+#1) = v9
    jumpr r31
}
    .size q4_hvx_vgather_u64_i8_v81, .-q4_hvx_vgather_u64_i8_v81


/* ===========================================================================
 * Stage-4 Fused Full-Row Harmony TILE32 HVX Kernels (#136 #1 — 0 spills!)
 *   Eliminates per-256B call overhead, VTCM scratch round-trips, AND scalar
 *   FP16 scale decodes on W4_G64, W6_G64, Q8_G64, W3_G64, W2_G64!
 * =========================================================================== */

/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_t32_w4_g64_v81(const uint8_t *qr_128b, const int8_t *xq_128b,
 *                                uint32_t n_chunks256, int32_t *out_dots);
 *   In-register W4 unpack + paired interleaved vrmpy & g64 reduction (0 scratch I/O!).
 *   Writes 4 * n_chunks256 exact int32 group-64 unsigned-by-signed dot products.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_t32_w4_g64_v81
    .type  q4_hvx_dot_t32_w4_g64_v81, @function
q4_hvx_dot_t32_w4_g64_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r8 = ##0x0F0F0F0F
}
{
    v2 = vsplat(r8)
    r4 = #32
    r5 = #16
    r6 = #8
}
{
    r7 = #4
    r8 = #0
    r9 = #64
}
{
    loop0(.Lt32_w4_loop, r2)
}
    .falign
.Lt32_w4_loop:
{
    v4 = vmem(r0++#1)              /* 128B packed nibbles (256 W4 weights) */
}
{
    v12 = vmem(r1++#1)             /* x[0..127] */
    v5 = vand(v4, v2)              /* lo nibbles [0..127] */
    v6.uh = vlsr(v4.uh, r7)        /* hi nibbles >> 4 */
}
{
    v13 = vmem(r1++#1)             /* x[128..255] */
    v6 = vand(v6, v2)              /* hi nibbles [128..255] */
    v8.w = vrmpy(v5.ub, v12.b)     /* g0 (0..15) & g1 (16..31) */
}
{
    v9.w = vrmpy(v6.ub, v13.b)     /* g2 (0..15) & g3 (16..31) */
    v10 = vror(v8, r4)
}
{
    v8.w = vadd(v8.w, v10.w)
    v11 = vror(v9, r4)
}
{
    v9.w = vadd(v9.w, v11.w)
    v10 = vror(v8, r5)
}
{
    v8.w = vadd(v8.w, v10.w)
    v11 = vror(v9, r5)
}
{
    v9.w = vadd(v9.w, v11.w)
    v10 = vror(v8, r6)
}
{
    v8.w = vadd(v8.w, v10.w)
    v11 = vror(v9, r6)
}
{
    v9.w = vadd(v9.w, v11.w)
    v10 = vror(v8, r7)
}
{
    v8.w = vadd(v8.w, v10.w)
    v11 = vror(v9, r7)
}
{
    v9.w = vadd(v9.w, v11.w)
}
{
    r10 = vextract(v8, r8)
}
{
    r11 = vextract(v8, r9)
}
{
    r12 = vextract(v9, r8)
}
{
    r13 = vextract(v9, r9)
}
{
    memw(r3+#0) = r10
    memw(r3+#4) = r11
}
{
    memw(r3+#8) = r12
    memw(r3+#12) = r13
    r3 = add(r3, #16)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_w4_g64_v81, .-q4_hvx_dot_t32_w4_g64_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_t32_w6_g64_v81(const uint8_t *l4_128b, const uint8_t *h2_128b,
 *                                const int8_t *xq_128b, uint32_t n_chunks512,
 *                                int32_t *out_dots);
 *   In-register W6 unpack (256B lo4 + 128B hi2 -> 512 weights = 8 g64 dots).
 *   0 VTCM scratch stores/loads, 0 spills, 0 frame bytes!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_t32_w6_g64_v81
    .type  q4_hvx_dot_t32_w6_g64_v81, @function
q4_hvx_dot_t32_w6_g64_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r8 = ##0x0F0F0F0F
}
{
    r14 = r4                       /* r14 = out_dots (free r4..r7 for vror!) */
    v2 = vsplat(r8)                /* 0x0F */
    r9 = ##0x30303030
}
{
    v3 = vsplat(r9)                /* 0x30 */
    r4 = #32
    r5 = #16
    r6 = #8
}
{
    r7 = #4
    r8 = #0
    r9 = #64
    r15 = #2
}
{
    loop0(.Lt32_w6_loop, r3)
}
    .falign
.Lt32_w6_loop:
{
    v4 = vmem(r0++#1)              /* lo4 seg 0, 1 */
}
{
    v5 = vmem(r0++#1)              /* lo4 seg 2, 3 */
}
{
    v10 = vmem(r1++#1)             /* hi2 seg 0..3 */
}
{
    v16 = vand(v4, v2)             /* seg0 lo */
    v20.h = vasl(v10.h, r7)        /* hi[1:0] -> [5:4] */
    v17.uh = vlsr(v4.uh, r7)       /* seg1 lo */
    v12 = vmem(r2++#1)             /* x0 */
}
{
    v20 = vand(v20, v3)
    v17 = vand(v17, v2)
    v21.h = vasl(v10.h, r15)       /* hi[3:2] -> [5:4] */
    v13 = vmem(r2++#1)             /* x1 */
}
{
    v16 = vor(v16, v20)            /* seg0 complete */
    v21 = vand(v21, v3)
    v18 = vand(v5, v2)             /* seg2 lo */
}
{
    v17 = vor(v17, v21)            /* seg1 complete */
    v22 = vand(v10, v3)            /* hi[5:4] */
    v19.uh = vlsr(v5.uh, r7)       /* seg3 lo */
    v8.w = vrmpy(v16.ub, v12.b)    /* g0, g1 */
}
{
    v18 = vor(v18, v22)            /* seg2 complete */
    v19 = vand(v19, v2)
    v23.uh = vlsr(v10.uh, r15)     /* hi[7:6] -> [5:4] */
    v9.w = vrmpy(v17.ub, v13.b)    /* g2, g3 */
}
{
    v23 = vand(v23, v3)
    v24 = vror(v8, r4)
    v12 = vmem(r2++#1)             /* x2 */
}
{
    v19 = vor(v19, v23)            /* seg3 complete */
    v8.w = vadd(v8.w, v24.w)
    v25 = vror(v9, r4)
    v13 = vmem(r2++#1)             /* x3 */
}
{
    v9.w = vadd(v9.w, v25.w)
    v24 = vror(v8, r5)
}
{
    v8.w = vadd(v8.w, v24.w)
    v25 = vror(v9, r5)
}
{
    v9.w = vadd(v9.w, v25.w)
    v24 = vror(v8, r6)
}
{
    v8.w = vadd(v8.w, v24.w)
    v25 = vror(v9, r6)
}
{
    v9.w = vadd(v9.w, v25.w)
    v24 = vror(v8, r7)
}
{
    v8.w = vadd(v8.w, v24.w)
    v25 = vror(v9, r7)
}
{
    v9.w = vadd(v9.w, v25.w)
    v26.w = vrmpy(v18.ub, v12.b)   /* g4, g5 */
}
{
    r10 = vextract(v8, r8)
}
{
    r11 = vextract(v8, r9)
}
{
    r12 = vextract(v9, r8)
}
{
    r13 = vextract(v9, r9)
}
{
    memw(r14+#0) = r10
    memw(r14+#4) = r11
    v27.w = vrmpy(v19.ub, v13.b)   /* g6, g7 */
    v24 = vror(v26, r4)
}
{
    memw(r14+#8) = r12
    memw(r14+#12) = r13
    v26.w = vadd(v26.w, v24.w)
    v25 = vror(v27, r4)
}
{
    v27.w = vadd(v27.w, v25.w)
    v24 = vror(v26, r5)
}
{
    v26.w = vadd(v26.w, v24.w)
    v25 = vror(v27, r5)
}
{
    v27.w = vadd(v27.w, v25.w)
    v24 = vror(v26, r6)
}
{
    v26.w = vadd(v26.w, v24.w)
    v25 = vror(v27, r6)
}
{
    v27.w = vadd(v27.w, v25.w)
    v24 = vror(v26, r7)
}
{
    v26.w = vadd(v26.w, v24.w)
    v25 = vror(v27, r7)
}
{
    v27.w = vadd(v27.w, v25.w)
}
{
    r10 = vextract(v26, r8)
}
{
    r11 = vextract(v26, r9)
}
{
    r12 = vextract(v27, r8)
}
{
    r13 = vextract(v27, r9)
}
{
    memw(r14+#16) = r10
    memw(r14+#20) = r11
}
{
    memw(r14+#24) = r12
    memw(r14+#28) = r13
    r14 = add(r14, #32)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_w6_g64_v81, .-q4_hvx_dot_t32_w6_g64_v81


/* ---------------------------------------------------------------------------
 * float q4_hvx_scale_dot_g64_32_v81(const int32_t *dots_128b, const int32_t *xsum_128b,
 *                                   const uint16_t *sr_128b, const float *xd_128b,
 *                                   int32_t bias_c, uint32_t n_vec32_and_hi);
 *   Vectorized 0-ULP NON-FTZ IEEE-754 FP16-scale decode (0x3F000000 Sterbenz subnormals,
 *   no vmpy.hf FTZ!) + 0-ULP magic int32->f32 (|v| < 2^22) + NG-ISA-11-safe .sf accum/reduce!
 *   - r0 = dots_128b (32*n int32, 128B aligned)
 *   - r1 = xsum_128b (32*n int32, 128B aligned; ignored when bias_c == 0)
 *   - r2 = sr_128b   (128B-aligned FP16 scale vector base)
 *   - r3 = xd_128b   (32*n float, 128B aligned)
 *   - r4 = bias_c    (0 => dots, else 2*dots - bias_c*xsum; e.g. 3,7,15,63)
 *   - r5 = (sr_hi_half << 31) | n_vec32  (n_vec32 == 1 w/ hi in {0,1}, or even n_vec32 w/ hi==0)
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_scale_dot_g64_32_v81
    .type  q4_hvx_scale_dot_g64_32_v81, @function
q4_hvx_scale_dot_g64_32_v81:
{
    r8 = clrbit(r5, #31)           /* n_vec32 */
    p2 = tstbit(r5, #31)           /* sr_hi_half */
    p1 = cmp.gtu(r4, #0)           /* bias_c != 0 */
    v0 = #0                        /* IEEE-754 +0.0f (.sf accumulator — NG-ISA-11 safe!) */
}
{
    p0 = cmp.gtu(r8, #0)
    if (!p0.new) jumpr:nt r31
    if (!p0.new) r0 = #0
    r9 = ##0x4B400000              /* 12582912.0f = 1.5 * 2^23 (0-ULP |i32| < 2^22) */
}
{
    v15 = vsplat(r9)               /* magic int32->sf bias */
    r10 = ##0x00008000             /* FP16 sign mask */
    r6 = #-4                       /* vshuff word interleave (r0..r7) */
}
{
    v16 = vsplat(r10)
    r12 = ##0x00007FFF             /* FP16 exp+man mask */
    r7 = #16                       /* sign shift 15 -> 31 */
}
{
    v17 = vsplat(r12)
    r13 = ##0x00000400             /* FP16 min normal exp_man */
    r9 = #13                       /* normal shift 10 -> 23 */
}
{
    v18 = vsplat(r13)
    r14 = ##0x0001C000             /* (127 - 15) << 10 = 112 << 10 */
}
{
    v19 = vsplat(r14)
    r15 = ##0x3F000000             /* 0.5f: LSB = 2^-24 (0-ULP Sterbenz FP16 subnormal!) */
}
{
    v20 = vsplat(r15)
    r11 = lsr(r8, #1)              /* n_pairs of 32 groups (64 groups = 128B sr) */
}
{
    v14 = vsplat(r4)               /* low/even halfword == bias_c */
    p0 = cmp.gtu(r11, #0)
    if (!p0.new) jump:nt .Lsd_tail1
}
{
    loop0(.Lsd_pair_loop, r11)
}
    .falign
.Lsd_pair_loop:
{
    v2 = vmem(r2++#1)              /* 64 FP16 scales */
}
{
    v4 = vmem(r0++#1)              /* dots[0..31] */
    v9:8.uw = vzxt(v2.uh)          /* v8 = even h, v9 = odd h */
}
{
    v5 = vmem(r0++#1)              /* dots[32..63] */
    v11:10 = vshuff(v9, v8, r6)    /* v10 = h[0..31], v11 = h[32..63] (u32) */
}
    /* Exact 0-ULP non-FTZ FP16->FP32 decode for BOTH v10 (lo 32) and v11 (hi 32) */
{
    v21 = vand(v10, v16)           /* sign lo */
    v22 = vand(v10, v17)           /* em lo */
    v25 = vand(v11, v16)           /* sign hi */
    v26 = vand(v11, v17)           /* em hi */
}
{
    q0 = vcmp.gt(v18.w, v22.w)     /* subnormal/zero lo */
    q1 = vcmp.gt(v18.w, v26.w)     /* subnormal/zero hi */
    v21.w = vasl(v21.w, r7)        /* sign lo << 16 */
    v25.w = vasl(v25.w, r7)        /* sign hi << 16 */
}
{
    v23.w = vadd(v22.w, v19.w)     /* em lo + 0x1C000 */
    v27.w = vadd(v26.w, v19.w)     /* em hi + 0x1C000 */
    v24 = vor(v22, v20)            /* 0.5f + man_lo * 2^-24 */
    v28 = vor(v26, v20)            /* 0.5f + man_hi * 2^-24 */
}
{
    v23.w = vasl(v23.w, r9)        /* norm lo << 13 */
    v27.w = vasl(v27.w, r9)        /* norm hi << 13 */
}
{
    v24.qf32 = vsub(v24.sf, v20.sf)
    v28.qf32 = vsub(v28.sf, v20.sf)
}
{
    v24.sf = v24.qf32
}
{
    v28.sf = v28.qf32
    v10 = vmux(q0, v24, v23)
}
{
    v11 = vmux(q1, v28, v27)
    v10 = vor(v10, v21)            /* exact IEEE sw[0..31] */
}
{
    v11 = vor(v11, v25)            /* exact IEEE sw[32..63] */
    if (!p1) jump .Lsd_pair_nobias
}
{
    v6 = vmem(r1++#1)              /* xsum[0..31] */
    v4.w = vadd(v4.w, v4.w)
    v5.w = vadd(v5.w, v5.w)
}
{
    v7 = vmem(r1++#1)              /* xsum[32..63] */
    v6.w = vmpyie(v6.w, v14.uh)
}
{
    v7.w = vmpyie(v7.w, v14.uh)
    v4.w = vsub(v4.w, v6.w)
}
{
    v5.w = vsub(v5.w, v7.w)
}
.Lsd_pair_nobias:
{
    v12 = vmem(r3++#1)             /* xd[0..31] */
    v4.w = vadd(v4.w, v15.w)
    v5.w = vadd(v5.w, v15.w)
}
{
    v13 = vmem(r3++#1)             /* xd[32..63] */
    v4.qf32 = vsub(v4.sf, v15.sf)
    v5.qf32 = vsub(v5.sf, v15.sf)
}
{
    v4.sf = v4.qf32
    v10.qf32 = vmpy(v10.sf, v12.sf)
}
{
    v5.sf = v5.qf32
    v11.qf32 = vmpy(v11.sf, v13.sf)
}
{
    v10.sf = v10.qf32
}
{
    v11.sf = v11.qf32
    v12.qf32 = vmpy(v10.sf, v4.sf)
}
{
    v12.sf = v12.qf32
    v13.qf32 = vmpy(v11.sf, v5.sf)
}
{
    v13.sf = v13.qf32
    v21.qf32 = vadd(v0.sf, v12.sf) /* NG-ISA-11 safe pure-.sf accumulation! */
}
{
    v0.sf = v21.qf32
}
{
    v21.qf32 = vadd(v0.sf, v13.sf)
}
{
    v0.sf = v21.qf32
}:endloop0
.Lsd_tail1:
{
    p0 = tstbit(r8, #0)
    if (!p0.new) jump:nt .Lsd_reduce
}
{
    v2 = vmem(r2+#0)               /* 64 FP16 scales */
}
{
    v4 = vmem(r0+#0)               /* dots[0..31] */
    v9:8.uw = vzxt(v2.uh)
}
{
    v12 = vmem(r3+#0)              /* xd[0..31] */
    v11:10 = vshuff(v9, v8, r6)    /* v10 = lo h[0..31], v11 = hi h[32..63] */
}
{
    if (!p2) jump .Lsd_t1_sel_done
}
{
    v10 = v11                      /* select hi 32 halfwords if odd K=2048 row */
}
.Lsd_t1_sel_done:
    /* Exact 0-ULP non-FTZ FP16->FP32 decode for single selected 32-lane vector v10 */
{
    v21 = vand(v10, v16)           /* sign */
    v22 = vand(v10, v17)           /* exp+man */
}
{
    q0 = vcmp.gt(v18.w, v22.w)     /* subnormal/zero mask */
    v21.w = vasl(v21.w, r7)        /* sign << 16 */
    v23.w = vadd(v22.w, v19.w)     /* em + 0x1C000 */
    v24 = vor(v22, v20)            /* 0.5f + man * 2^-24 */
}
{
    v23.w = vasl(v23.w, r9)        /* norm << 13 */
    v24.qf32 = vsub(v24.sf, v20.sf)
}
{
    v24.sf = v24.qf32
}
{
    v10 = vmux(q0, v24, v23)
}
{
    v10 = vor(v10, v21)            /* exact IEEE sw[0..31] */
    if (!p1) jump .Lsd_t1_nobias
}
{
    v6 = vmem(r1+#0)               /* xsum[0..31] */
    v4.w = vadd(v4.w, v4.w)
}
{
    v6.w = vmpyie(v6.w, v14.uh)
}
{
    v4.w = vsub(v4.w, v6.w)
}
.Lsd_t1_nobias:
{
    v4.w = vadd(v4.w, v15.w)
    v10.qf32 = vmpy(v10.sf, v12.sf)
}
{
    v4.qf32 = vsub(v4.sf, v15.sf)
    v10.sf = v10.qf32
}
{
    v4.sf = v4.qf32
}
{
    v12.qf32 = vmpy(v10.sf, v4.sf)
}
{
    v12.sf = v12.qf32
}
{
    v21.qf32 = vadd(v0.sf, v12.sf)
}
{
    v0.sf = v21.qf32
}
.Lsd_reduce:
    /* v0 is ALREADY normalized IEEE-754 .sf (NG-ISA-11 safe: zero 0x400000e9 sentinel!). */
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
    .size q4_hvx_scale_dot_g64_32_v81, .-q4_hvx_scale_dot_g64_32_v81


/* ===========================================================================
 * Stage-4b Zero-vextract 4-Row vdeal-Pyramid TILE32 Kernels (#177 — 0 spills!)
 *   - Reuses x_q8 4x across 4 rows of Q8_G64 (lm_head, gdn, qsa, hc_down, shared).
 *   - Collapses 4x32 group-64 int32 dots via vdeal(#-4) + vdeal(#-8) (ZERO vextract!).
 *   - Fuses 4-row non-FTZ IEEE-754 FP16 scale-dot (shares 9 vsplats, xd, xsum, and
 *     2x 128B sr vectors across 4 rows; pure-.sf vdeal+vror tree -> NG-ISA-11 safe!).
 * =========================================================================== */

.macro Q4_Q8_4ROWS_VEC128 dst_v
{
    v4 = vmem(r2++#1)              /* xq[128B] shared across 4 rows! */
}
{
    v0 = vmem(r0++#1)              /* row 0 */
}
{
    v1 = vmem(r8++#1)              /* row 1 */
    v8.w = vrmpy(v0.b, v4.b)
}
{
    v2 = vmem(r9++#1)              /* row 2 */
    v9.w = vrmpy(v1.b, v4.b)
}
{
    v3 = vmem(r10++#1)             /* row 3 */
    v10.w = vrmpy(v2.b, v4.b)
    v13:12 = vdeal(v9, v8, r6)     /* r6 = #-4: even/odd words of (r0, r1) */
}
{
    v11.w = vrmpy(v3.b, v4.b)
    v12.w = vadd(v12.w, v13.w)     /* r0.g0(8), r0.g1(8), r1.g0(8), r1.g1(8) */
}
{
    v15:14 = vdeal(v11, v10, r6)   /* even/odd words of (r2, r3) */
}
{
    v14.w = vadd(v14.w, v15.w)     /* r2.g0(8), r2.g1(8), r3.g0(8), r3.g1(8) */
}
{
    v13:12 = vdeal(v14, v12, r6)   /* merge all 4 rows -> 4 lanes/grp */
}
{
    \dst_v\().w = vadd(v12.w, v13.w)
}
.endm

.macro Q4_Q8_4ROWS_512 dst_v
    Q4_Q8_4ROWS_VEC128 v16         /* g0, g1 */
    Q4_Q8_4ROWS_VEC128 v17         /* g2, g3 */
{
    v13:12 = vdeal(v17, v16, r6)   /* merge g0..g3 -> 2 lanes/grp */
}
{
    v16.w = vadd(v12.w, v13.w)
}
    Q4_Q8_4ROWS_VEC128 v18         /* g4, g5 */
    Q4_Q8_4ROWS_VEC128 v19         /* g6, g7 */
{
    v13:12 = vdeal(v19, v18, r6)   /* merge g4..g7 -> 2 lanes/grp */
}
{
    v18.w = vadd(v12.w, v13.w)
}
{
    v13:12 = vdeal(v18, v16, r6)   /* merge g0..g7 -> 1 exact int32 lane/grp! */
}
{
    \dst_v\().w = vadd(v12.w, v13.w)
}
.endm

/* void q4_hvx_dot_t32_q8_2048_4rows_v81(const int8_t *qr0, uint32_t row_stride,
 *                                       const int8_t *xq, uint32_t n_blocks_2048,
 *                                       int32_t *out_4x_ng);
 *   Writes 4 contiguous row arrays of (32 * n_blocks_2048) int32 dots each!
 *   qr0, xq, out_4x_ng MUST be 128B aligned; row_stride % 128 == 0. */
    .p2align 5
    .globl q4_hvx_dot_t32_q8_2048_4rows_v81
    .type  q4_hvx_dot_t32_q8_2048_4rows_v81, @function
q4_hvx_dot_t32_q8_2048_4rows_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r8 = add(r0, r1)               /* row 1 ptr */
    r14 = asl(r3, #7)              /* out stride = n_blocks_2048 * 128 B */
}
{
    r9 = add(r8, r1)               /* row 2 ptr */
    r11 = add(r4, r14)             /* out row 1 */
    r6 = #-4                       /* vdeal word size (must be r0..r7!) */
    r7 = #-8                       /* vdeal dword size (must be r0..r7!) */
}
{
    r10 = add(r9, r1)              /* row 3 ptr */
    r12 = add(r11, r14)            /* out row 2 */
}
{
    r13 = add(r12, r14)            /* out row 3 */
    loop0(.Lq8_4r_2k_loop, r3)
}
    .falign
.Lq8_4r_2k_loop:
    Q4_Q8_4ROWS_512 v20            /* groups 0..7 */
    Q4_Q8_4ROWS_512 v21            /* groups 8..15 */
    Q4_Q8_4ROWS_512 v22            /* groups 16..23 */
    Q4_Q8_4ROWS_512 v23            /* groups 24..31 */
    /* Transpose 4x16 64-bit (g_{2j}, g_{2j+1}) pairs into 4 linear 32-group vectors! */
{
    v25:24 = vdeal(v21, v20, r7)   /* v24={r0,r2}[0..15], v25={r1,r3}[0..15] */
}
{
    v27:26 = vdeal(v23, v22, r7)   /* v26={r0,r2}[16..31], v27={r1,r3}[16..31] */
}
{
    v29:28 = vdeal(v26, v24, r7)   /* v28=r0[0..31], v29=r2[0..31] */
}
{
    v31:30 = vdeal(v27, v25, r7)   /* v30=r1[0..31], v31=r3[0..31] */
    vmem(r4++#1) = v28
}
{
    vmem(r11++#1) = v30
}
{
    vmem(r12++#1) = v29
}
{
    vmem(r13++#1) = v31
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_q8_2048_4rows_v81, .-q4_hvx_dot_t32_q8_2048_4rows_v81


/* Helper macro for q4_hvx_scale_dot_g64_k2048_4rows_v81:
 *   Loads 1x 128B sr vector (2 rows x 32 FP16 scales) + 2x 128B int32 dots vectors,
 *   performs exact 0-ULP non-FTZ IEEE-754 decode + optional (2*d - bias_c*xsum) +
 *   magic int32->sf + multiply by shared xd (v12), outputting normalized .sf dst_a, dst_b! */
.macro Q4_SD4_PAIR dst_a, dst_b, lbl_nb
{
    v6 = vmem(r2++#1)              /* 64 FP16 scales = (row a [0..31], row b [32..63]) */
}
{
    v4 = vmem(r0++#1)              /* dots row a */
    v9:8.uw = vzxt(v6.uh)
}
{
    v5 = vmem(r0++#1)              /* dots row b */
    v11:10 = vshuff(v9, v8, r6)    /* v10=h_a[0..31], v11=h_b[0..31] */
}
{
    v21 = vand(v10, v16)           /* sign a */
    v22 = vand(v10, v17)           /* em a */
    v25 = vand(v11, v16)           /* sign b */
    v26 = vand(v11, v17)           /* em b */
}
{
    q0 = vcmp.gt(v18.w, v22.w)     /* subnormal/zero a */
    q1 = vcmp.gt(v18.w, v26.w)     /* subnormal/zero b */
    v21.w = vasl(v21.w, r7)        /* sign a << 16 */
    v25.w = vasl(v25.w, r7)        /* sign b << 16 */
}
{
    v23.w = vadd(v22.w, v19.w)     /* em a + 0x1C000 */
    v27.w = vadd(v26.w, v19.w)     /* em b + 0x1C000 */
    v24 = vor(v22, v20)            /* 0.5f + man_a * 2^-24 */
    v28 = vor(v26, v20)            /* 0.5f + man_b * 2^-24 */
}
{
    v23.w = vasl(v23.w, r9)        /* norm a << 13 */
    v27.w = vasl(v27.w, r9)        /* norm b << 13 */
}
{
    v24.qf32 = vsub(v24.sf, v20.sf)
    v28.qf32 = vsub(v28.sf, v20.sf)
}
{
    v24.sf = v24.qf32
    v28.sf = v28.qf32
}
{
    v10 = vmux(q0, v24, v23)
    v11 = vmux(q1, v28, v27)
}
{
    v10 = vor(v10, v21)            /* exact IEEE sw_a[0..31] */
    v11 = vor(v11, v25)            /* exact IEEE sw_b[0..31] */
    if (!p1) jump \lbl_nb
}
{
    v4.w = vadd(v4.w, v4.w)
    v5.w = vadd(v5.w, v5.w)
}
{
    v4.w = vsub(v4.w, v13.w)       /* 2*dots_a - bias_c*xsum (precomputed once in v13!) */
    v5.w = vsub(v5.w, v13.w)
}
\lbl_nb\():
{
    v4.w = vadd(v4.w, v15.w)
    v5.w = vadd(v5.w, v15.w)
    v10.qf32 = vmpy(v10.sf, v12.sf) /* sw_a * xd */
}
{
    v4.qf32 = vsub(v4.sf, v15.sf)
    v10.sf = v10.qf32
    v11.qf32 = vmpy(v11.sf, v12.sf) /* sw_b * xd */
}
{
    v5.qf32 = vsub(v5.sf, v15.sf)
    v4.sf = v4.qf32
}
{
    v5.sf = v5.qf32
    v11.sf = v11.qf32
    \dst_a\().qf32 = vmpy(v10.sf, v4.sf)
}
{
    \dst_a\().sf = \dst_a\().qf32
    \dst_b\().qf32 = vmpy(v11.sf, v5.sf)
}
{
    \dst_b\().sf = \dst_b\().qf32
}
.endm

/* void q4_hvx_scale_dot_g64_k2048_4rows_v81(const int32_t *dots_4x32_128b,
 *                                           const int32_t *xsum_32_128b,
 *                                           const uint16_t *sr0_256b_128b,
 *                                           const float *xd_32_128b,
 *                                           int32_t bias_c, float *out4);
 *   Works for ALL TILE32 formats at K=2048 (Q8_G64, W4_G64, W6_G64, W3_G64, W2_G64)!
 *   0-ULP non-FTZ Law #23, pure-.sf vdeal+vror tree (NG-ISA-11 safe), 0 spills! */
    .p2align 5
    .globl q4_hvx_scale_dot_g64_k2048_4rows_v81
    .type  q4_hvx_scale_dot_g64_k2048_4rows_v81, @function
q4_hvx_scale_dot_g64_k2048_4rows_v81:
{
    p1 = cmp.gtu(r4, #0)
    r8 = ##0x4B400000              /* 12582912.0f magic int32->sf bias */
    v12 = vmem(r3+#0)              /* xd[0..31] shared across ALL 4 rows! */
}
{
    v15 = vsplat(r8)
    r10 = ##0x00008000             /* FP16 sign mask */
    r6 = #-4                       /* vshuff/vdeal word ctrl (r0..r7!) */
}
{
    v16 = vsplat(r10)
    r11 = ##0x00007FFF             /* FP16 exp+man mask */
    r7 = #16                       /* sign shift 15 -> 31 */
}
{
    v17 = vsplat(r11)
    r12 = ##0x00000400             /* FP16 min normal */
    r9 = #13                       /* normal shift 10 -> 23 */
}
{
    v18 = vsplat(r12)
    r13 = ##0x0001C000             /* 112 << 10 */
}
{
    v19 = vsplat(r13)
    r14 = ##0x3F000000             /* 0.5f Sterbenz subnormal */
}
{
    v20 = vsplat(r14)
    if (!p1) jump .Lsd4_no_xsum
}
{
    v13 = vmem(r1+#0)              /* xsum[0..31] loaded & scaled ONCE for 4 rows! */
    v14 = vsplat(r4)
}
{
    v13.w = vmpyie(v13.w, v14.uh)
}
.Lsd4_no_xsum:
    Q4_SD4_PAIR v0, v1, .Lsd4_p0_nb
    Q4_SD4_PAIR v2, v3, .Lsd4_p1_nb
    /* 4-row parallel pure-.sf vdeal + vror reduction (NG-ISA-11 safe!) */
{
    v25:24 = vdeal(v1, v0, r6)     /* (r0, r1): 32 -> 16 lanes each */
}
{
    v27:26 = vdeal(v3, v2, r6)     /* (r2, r3): 32 -> 16 lanes each */
}
{
    v0.qf32 = vadd(v24.sf, v25.sf)
    v2.qf32 = vadd(v26.sf, v27.sf)
}
{
    v0.sf = v0.qf32
    v2.sf = v2.qf32
}
{
    v25:24 = vdeal(v2, v0, r6)     /* all 4 rows in 1 vector: 8 lanes each! */
}
{
    v0.qf32 = vadd(v24.sf, v25.sf)
    r8 = #16
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r8)
    r8 = #8
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r8)
    r8 = #4
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r8)
    r8 = #0
    r9 = #32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    r10 = #64
    r11 = #96
}
{
    v0.sf = v0.qf32
}
{
    r12 = vextract(v0, r8)
}
{
    r13 = vextract(v0, r9)
}
{
    r14 = vextract(v0, r10)
}
{
    r15 = vextract(v0, r11)
}
{
    memw(r5+#0) = r12
    memw(r5+#4) = r13
}
{
    memw(r5+#8)  = r14
    memw(r5+#12) = r15
    jumpr r31
}
    .size q4_hvx_scale_dot_g64_k2048_4rows_v81, .-q4_hvx_scale_dot_g64_k2048_4rows_v81


/* ===========================================================================
 * Arm 4 Extended Zero-vextract 4-Row vdeal-Pyramid Kernels (#190 — 0 spills!)
 *   - Q8_G64 K=256/512 (hc_up [8192,256] 81x/tok + shared/moe down_proj [2048,512])
 *   - W4_G64 K=256/512/2048..12288 (routed MoE, shared, gdn, qsa, hc_w4, DFlash2)
 *   - W6_G64 K=2048..12288 (A_iq lm_head/gdn/qsa, W4_max lm_head_w6)
 * =========================================================================== */

/* void q4_hvx_dot_t32_q8_k256_4rows_v81(const int8_t *qr0, uint32_t row_stride,
 *                                       const int8_t *xq, int32_t *out_32i32_128b);
 *   Stores 16 exact int32 group-64 dots into out[0..15]:
 *     row i (0..3): g0=out[2*i], g1=out[2*i+1], g2=out[8+2*i], g3=out[8+2*i+1]. */
    .p2align 5
    .globl q4_hvx_dot_t32_q8_k256_4rows_v81
    .type  q4_hvx_dot_t32_q8_k256_4rows_v81, @function
q4_hvx_dot_t32_q8_k256_4rows_v81:
{
    r8 = add(r0, r1)               /* row 1 */
    r6 = #-4                       /* vdeal word ctrl (r0..r7!) */
}
{
    r9 = add(r8, r1)               /* row 2 */
}
{
    r10 = add(r9, r1)              /* row 3 */
}
    Q4_Q8_4ROWS_VEC128 v16         /* g0, g1 (4 lanes/grp) */
    Q4_Q8_4ROWS_VEC128 v17         /* g2, g3 (4 lanes/grp) */
{
    v13:12 = vdeal(v17, v16, r6)   /* 2 lanes/grp across g0..g3 */
}
{
    v16.w = vadd(v12.w, v13.w)
}
{
    v13:12 = vdeal(v16, v16, r6)   /* 1 exact int32/grp in words [0..15] */
}
{
    v16.w = vadd(v12.w, v13.w)
}
{
    vmem(r3+#0) = v16
    jumpr r31
}
    .size q4_hvx_dot_t32_q8_k256_4rows_v81, .-q4_hvx_dot_t32_q8_k256_4rows_v81


/* Macro: 4 rows x 256 W4 weights (128B packed nibbles/row), constant v26=0x0F0F0F0F, r15=#4, r6=#-4.
 * Outputs 2 partial int32 lanes per (row, group) across g0..g3 into dst_v! */
.macro Q4_W4_4ROWS_256 dst_v
{
    v4 = vmem(r2++#1)              /* x[0..127] shared across 4 rows! */
}
{
    v5 = vmem(r2++#1)              /* x[128..255] shared across 4 rows! */
}
{
    v0 = vmem(r0++#1)              /* row 0 packed nibbles */
}
{
    v1 = vmem(r8++#1)              /* row 1 packed nibbles */
    v6 = vand(v0, v26)             /* r0 lo */
}
{
    v2 = vmem(r9++#1)              /* row 2 packed nibbles */
    v7 = vand(v1, v26)             /* r1 lo */
    v8.w = vrmpy(v6.ub, v4.b)      /* r0 g0, g1 */
}
{
    v3 = vmem(r10++#1)             /* row 3 packed nibbles */
    v6 = vand(v2, v26)             /* r2 lo */
    v9.w = vrmpy(v7.ub, v4.b)      /* r1 g0, g1 */
}
{
    v7 = vand(v3, v26)             /* r3 lo */
    v10.w = vrmpy(v6.ub, v4.b)     /* r2 g0, g1 */
    v13:12 = vdeal(v9, v8, r6)
}
{
    v11.w = vrmpy(v7.ub, v4.b)     /* r3 g0, g1 */
    v12.w = vadd(v12.w, v13.w)
    v0.uh = vlsr(v0.uh, r15)       /* r0 hi >> 4 */
}
{
    v15:14 = vdeal(v11, v10, r6)
}
{
    v14.w = vadd(v14.w, v15.w)
    v1.uh = vlsr(v1.uh, r15)       /* r1 hi >> 4 */
    v2.uh = vlsr(v2.uh, r15)       /* r2 hi >> 4 */
}
{
    v3.uh = vlsr(v3.uh, r15)       /* r3 hi >> 4 */
    v0 = vand(v0, v26)             /* r0 hi */
    v1 = vand(v1, v26)             /* r1 hi */
}
{
    v13:12 = vdeal(v14, v12, r6)
    v2 = vand(v2, v26)             /* r2 hi */
    v3 = vand(v3, v26)             /* r3 hi */
}
{
    v16.w = vadd(v12.w, v13.w)     /* lo: g0, g1 (4 lanes/grp, all 4 rows) */
    v8.w = vrmpy(v0.ub, v5.b)      /* r0 g2, g3 */
}
{
    v9.w = vrmpy(v1.ub, v5.b)      /* r1 g2, g3 */
}
{
    v10.w = vrmpy(v2.ub, v5.b)     /* r2 g2, g3 */
    v13:12 = vdeal(v9, v8, r6)
}
{
    v11.w = vrmpy(v3.ub, v5.b)     /* r3 g2, g3 */
    v12.w = vadd(v12.w, v13.w)
}
{
    v15:14 = vdeal(v11, v10, r6)
}
{
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    v17.w = vadd(v12.w, v13.w)     /* hi: g2, g3 (4 lanes/grp, all 4 rows) */
}
{
    v13:12 = vdeal(v17, v16, r6)   /* merge g0..g3 -> 2 lanes/grp */
}
{
    \dst_v\().w = vadd(v12.w, v13.w)
}
.endm

.macro Q4_W4_4ROWS_512 dst_v
    Q4_W4_4ROWS_256 v18            /* g0..g3 */
    Q4_W4_4ROWS_256 v19            /* g4..g7 */
{
    v13:12 = vdeal(v19, v18, r6)   /* merge g0..g7 -> 1 exact int32/grp! */
}
{
    \dst_v\().w = vadd(v12.w, v13.w)
}
.endm

/* void q4_hvx_dot_t32_w4_k256_4rows_v81(const uint8_t *qr0, uint32_t row_stride,
 *                                       const int8_t *xq, int32_t *out_32i32_128b);
 *   Same exact 16-word layout in out[0..15] as q4_hvx_dot_t32_q8_k256_4rows_v81! */
    .p2align 5
    .globl q4_hvx_dot_t32_w4_k256_4rows_v81
    .type  q4_hvx_dot_t32_w4_k256_4rows_v81, @function
q4_hvx_dot_t32_w4_k256_4rows_v81:
{
    r8 = add(r0, r1)
    r6 = #-4
    r14 = ##0x0F0F0F0F
}
{
    r9 = add(r8, r1)
    v26 = vsplat(r14)
    r15 = #4
}
{
    r10 = add(r9, r1)
}
    Q4_W4_4ROWS_256 v18
{
    v13:12 = vdeal(v18, v18, r6)
}
{
    v18.w = vadd(v12.w, v13.w)
}
{
    vmem(r3+#0) = v18
    jumpr r31
}
    .size q4_hvx_dot_t32_w4_k256_4rows_v81, .-q4_hvx_dot_t32_w4_k256_4rows_v81


/* void q4_hvx_dot_t32_w4_2048_4rows_v81(const uint8_t *qr0, uint32_t row_stride,
 *                                       const int8_t *xq, uint32_t n_blocks_2048,
 *                                       int32_t *out_4x_ng);
 *   Zero-vextract 4-row W4_G64 dot for K = 2048 * n_blocks_2048 (2048..12288)! */
    .p2align 5
    .globl q4_hvx_dot_t32_w4_2048_4rows_v81
    .type  q4_hvx_dot_t32_w4_2048_4rows_v81, @function
q4_hvx_dot_t32_w4_2048_4rows_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r8 = add(r0, r1)               /* row 1 */
    r14 = asl(r3, #7)              /* out stride = nb2k * 128 B */
}
{
    r9 = add(r8, r1)               /* row 2 */
    r11 = add(r4, r14)             /* out row 1 */
    r6 = #-4                       /* vdeal word ctrl (r0..r7!) */
    r7 = #-8                       /* vdeal dword ctrl (r0..r7!) */
}
{
    r10 = add(r9, r1)              /* row 3 */
    r12 = add(r11, r14)            /* out row 2 */
    r15 = ##0x0F0F0F0F
}
{
    r13 = add(r12, r14)            /* out row 3 */
    v26 = vsplat(r15)              /* 0x0F preserved across loop0! */
}
{
    r15 = #4
    loop0(.Lw4_4r_2k_loop, r3)
}
    .falign
.Lw4_4r_2k_loop:
    Q4_W4_4ROWS_512 v20            /* g0..g7 */
    Q4_W4_4ROWS_512 v21            /* g8..g15 */
    Q4_W4_4ROWS_512 v22            /* g16..g23 */
    Q4_W4_4ROWS_512 v23            /* g24..g31 */
    /* Transpose into v4..v7 (preserves v26=0x0F across loop iterations!) */
{
    v1:0 = vdeal(v21, v20, r7)     /* v0={r0,r2}[0..15], v1={r1,r3}[0..15] */
}
{
    v3:2 = vdeal(v23, v22, r7)     /* v2={r0,r2}[16..31], v3={r1,r3}[16..31] */
}
{
    v5:4 = vdeal(v2, v0, r7)       /* v4=r0[0..31], v5=r2[0..31] */
}
{
    v7:6 = vdeal(v3, v1, r7)       /* v6=r1[0..31], v7=r3[0..31] */
    vmem(r4++#1) = v4
}
{
    vmem(r11++#1) = v6
}
{
    vmem(r12++#1) = v5
}
{
    vmem(r13++#1) = v7
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_w4_2048_4rows_v81, .-q4_hvx_dot_t32_w4_2048_4rows_v81


/* Macro: 4 rows x 512 W6 weights (256B lo4 + 128B hi2 per row; v26=0x0F, v27=0x30,
 * r14=#4, r5=#2, r6=#-4). Keeps 4 rows' hi2 resident in v28..v31 across all 4 segments! */
.macro Q4_W6_4ROWS_512 dst_v
    /* Load 4 rows' hi2 (128B each, reused across seg 0,1,2,3!) */
{
    v28 = vmem(r1++#1)             /* r0 hi2 */
}
{
    v29 = vmem(r11++#1)            /* r1 hi2 */
}
{
    v30 = vmem(r12++#1)            /* r2 hi2 */
}
{
    v31 = vmem(r13++#1)            /* r3 hi2 */
}
    /* --- seg 0 & seg 1 (lo4 first 128B per row) --- */
{
    v4 = vmem(r2++#1)              /* x0 [0..127] */
}
{
    v5 = vmem(r2++#1)              /* x1 [128..255] */
}
{
    v0 = vmem(r0++#1)              /* r0 lo4_a */
}
{
    v1 = vmem(r8++#1)              /* r1 lo4_a */
    v6 = vand(v0, v26)             /* r0 seg0 lo */
    v7.h = vasl(v28.h, r14)        /* r0 seg0 hi << 4 */
}
{
    v2 = vmem(r9++#1)              /* r2 lo4_a */
    v7 = vand(v7, v27)
    v8 = vand(v1, v26)             /* r1 seg0 lo */
    v9.h = vasl(v29.h, r14)        /* r1 seg0 hi << 4 */
}
{
    v3 = vmem(r10++#1)             /* r3 lo4_a */
    v6 = vor(v6, v7)               /* r0 seg0 */
    v9 = vand(v9, v27)
    v10 = vand(v2, v26)            /* r2 seg0 lo */
}
{
    v8 = vor(v8, v9)               /* r1 seg0 */
    v11.h = vasl(v30.h, r14)       /* r2 seg0 hi << 4 */
    v12 = vand(v3, v26)            /* r3 seg0 lo */
    v6.w = vrmpy(v6.ub, v4.b)      /* r0 g0,g1 */
}
{
    v11 = vand(v11, v27)
    v13.h = vasl(v31.h, r14)       /* r3 seg0 hi << 4 */
    v8.w = vrmpy(v8.ub, v4.b)      /* r1 g0,g1 */
}
{
    v10 = vor(v10, v11)            /* r2 seg0 */
    v13 = vand(v13, v27)
    v15:14 = vdeal(v8, v6, r6)     /* (r0, r1) seg0 */
}
{
    v12 = vor(v12, v13)            /* r3 seg0 */
    v10.w = vrmpy(v10.ub, v4.b)    /* r2 g0,g1 */
    v14.w = vadd(v14.w, v15.w)
}
{
    v12.w = vrmpy(v12.ub, v4.b)    /* r3 g0,g1 */
    v0.uh = vlsr(v0.uh, r14)       /* r0 seg1 lo >> 4 */
    v1.uh = vlsr(v1.uh, r14)       /* r1 seg1 lo >> 4 */
}
{
    v9:8 = vdeal(v12, v10, r6)     /* (r2, r3) seg0 */
}
{
    v8.w = vadd(v8.w, v9.w)
    v2.uh = vlsr(v2.uh, r14)       /* r2 seg1 lo >> 4 */
    v3.uh = vlsr(v3.uh, r14)       /* r3 seg1 lo >> 4 */
}
{
    v0 = vand(v0, v26)
    v1 = vand(v1, v26)
}
{
    v15:14 = vdeal(v8, v14, r6)    /* all 4 rows seg0 */
    v2 = vand(v2, v26)
    v3 = vand(v3, v26)
}
{
    v16.w = vadd(v14.w, v15.w)     /* seg0: g0,g1 (4 lanes/grp) */
    v7.h = vasl(v28.h, r5)         /* r0 seg1 hi << 2 */
    v9.h = vasl(v29.h, r5)         /* r1 seg1 hi << 2 */
}
{
    v7 = vand(v7, v27)
    v9 = vand(v9, v27)
    v11.h = vasl(v30.h, r5)        /* r2 seg1 hi << 2 */
    v13.h = vasl(v31.h, r5)        /* r3 seg1 hi << 2 */
}
{
    v0 = vor(v0, v7)               /* r0 seg1 */
    v1 = vor(v1, v9)               /* r1 seg1 */
    v11 = vand(v11, v27)
    v13 = vand(v13, v27)
}
{
    v2 = vor(v2, v11)              /* r2 seg1 */
    v3 = vor(v3, v13)              /* r3 seg1 */
    v6.w = vrmpy(v0.ub, v5.b)      /* r0 g2,g3 */
}
{
    v8.w = vrmpy(v1.ub, v5.b)      /* r1 g2,g3 */
}
{
    v10.w = vrmpy(v2.ub, v5.b)     /* r2 g2,g3 */
    v15:14 = vdeal(v8, v6, r6)
}
{
    v12.w = vrmpy(v3.ub, v5.b)     /* r3 g2,g3 */
    v14.w = vadd(v14.w, v15.w)
}
{
    v9:8 = vdeal(v12, v10, r6)
}
{
    v8.w = vadd(v8.w, v9.w)
}
{
    v15:14 = vdeal(v8, v14, r6)
}
{
    v17.w = vadd(v14.w, v15.w)     /* seg1: g2,g3 (4 lanes/grp) */
}
{
    v15:14 = vdeal(v17, v16, r6)
}
{
    v18.w = vadd(v14.w, v15.w)     /* g0..g3 (2 lanes/grp) */
}
    /* --- seg 2 & seg 3 (lo4 second 128B per row) --- */
{
    v4 = vmem(r2++#1)              /* x2 [256..383] */
}
{
    v5 = vmem(r2++#1)              /* x3 [384..511] */
}
{
    v0 = vmem(r0++#1)              /* r0 lo4_b */
}
{
    v1 = vmem(r8++#1)              /* r1 lo4_b */
    v6 = vand(v0, v26)             /* r0 seg2 lo */
    v7 = vand(v28, v27)            /* r0 seg2 hi [5:4] */
}
{
    v2 = vmem(r9++#1)              /* r2 lo4_b */
    v6 = vor(v6, v7)               /* r0 seg2 */
    v8 = vand(v1, v26)
    v9 = vand(v29, v27)
}
{
    v3 = vmem(r10++#1)             /* r3 lo4_b */
    v8 = vor(v8, v9)               /* r1 seg2 */
    v10 = vand(v2, v26)
    v11 = vand(v30, v27)
}
{
    v10 = vor(v10, v11)            /* r2 seg2 */
    v12 = vand(v3, v26)
    v13 = vand(v31, v27)
    v6.w = vrmpy(v6.ub, v4.b)      /* r0 g4,g5 */
}
{
    v12 = vor(v12, v13)            /* r3 seg2 */
    v8.w = vrmpy(v8.ub, v4.b)      /* r1 g4,g5 */
    v0.uh = vlsr(v0.uh, r14)       /* r0 seg3 lo */
}
{
    v10.w = vrmpy(v10.ub, v4.b)    /* r2 g4,g5 */
    v15:14 = vdeal(v8, v6, r6)
}
{
    v12.w = vrmpy(v12.ub, v4.b)    /* r3 g4,g5 */
    v14.w = vadd(v14.w, v15.w)
    v1.uh = vlsr(v1.uh, r14)       /* r1 seg3 lo */
    v2.uh = vlsr(v2.uh, r14)       /* r2 seg3 lo */
}
{
    v9:8 = vdeal(v12, v10, r6)
}
{
    v8.w = vadd(v8.w, v9.w)
    v3.uh = vlsr(v3.uh, r14)       /* r3 seg3 lo */
    v28.uh = vlsr(v28.uh, r5)      /* r0 seg3 hi >> 2 */
}
{
    v29.uh = vlsr(v29.uh, r5)      /* r1 seg3 hi >> 2 */
    v30.uh = vlsr(v30.uh, r5)      /* r2 seg3 hi >> 2 */
}
{
    v31.uh = vlsr(v31.uh, r5)      /* r3 seg3 hi >> 2 */
}
{
    v15:14 = vdeal(v8, v14, r6)
    v0 = vand(v0, v26)
    v1 = vand(v1, v26)
}
{
    v16.w = vadd(v14.w, v15.w)     /* seg2: g4,g5 (4 lanes/grp) */
    v2 = vand(v2, v26)
    v3 = vand(v3, v26)
}
{
    v28 = vand(v28, v27)
    v29 = vand(v29, v27)
    v30 = vand(v30, v27)
    v31 = vand(v31, v27)
}
{
    v0 = vor(v0, v28)              /* r0 seg3 */
    v1 = vor(v1, v29)              /* r1 seg3 */
    v2 = vor(v2, v30)              /* r2 seg3 */
    v3 = vor(v3, v31)              /* r3 seg3 */
}
{
    v6.w = vrmpy(v0.ub, v5.b)      /* r0 g6,g7 */
}
{
    v8.w = vrmpy(v1.ub, v5.b)      /* r1 g6,g7 */
}
{
    v10.w = vrmpy(v2.ub, v5.b)     /* r2 g6,g7 */
    v15:14 = vdeal(v8, v6, r6)
}
{
    v12.w = vrmpy(v3.ub, v5.b)     /* r3 g6,g7 */
    v14.w = vadd(v14.w, v15.w)
}
{
    v9:8 = vdeal(v12, v10, r6)
}
{
    v8.w = vadd(v8.w, v9.w)
}
{
    v15:14 = vdeal(v8, v14, r6)
}
{
    v17.w = vadd(v14.w, v15.w)     /* seg3: g6,g7 (4 lanes/grp) */
}
{
    v15:14 = vdeal(v17, v16, r6)
}
{
    v19.w = vadd(v14.w, v15.w)     /* g4..g7 (2 lanes/grp) */
}
{
    v15:14 = vdeal(v19, v18, r6)
}
{
    \dst_v\().w = vadd(v14.w, v15.w) /* g0..g7 exact int32! */
}
.endm

/* void q4_hvx_dot_t32_w6_2048_4rows_v81(const uint8_t *l4_0, const uint8_t *h2_0,
 *                                       const int8_t *xq, uint32_t n_blocks_2048,
 *                                       int32_t *out_4x_ng);
 *   Assumes full-row TILE32 strides: l4_stride = nb2k*1024, h2_stride = nb2k*512.
 *   Uses strictly caller-saved r0..r15 -> 0 stack frame, 0 spills, 0 vextract! */
    .p2align 5
    .globl q4_hvx_dot_t32_w6_2048_4rows_v81
    .type  q4_hvx_dot_t32_w6_2048_4rows_v81, @function
q4_hvx_dot_t32_w6_2048_4rows_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r14 = asl(r3, #10)             /* l4_stride = nb2k * 1024 */
}
{
    r15 = asl(r3, #9)              /* h2_stride = nb2k * 512 */
}
{
    r8 = add(r0, r14)              /* l4 row 1 */
    r11 = add(r1, r15)             /* h2 row 1 */
    r6 = #-4                       /* vdeal word ctrl (r0..r7!) */
    r7 = #-8                       /* vdeal dword ctrl (r0..r7!) */
}
{
    r9 = add(r8, r14)              /* l4 row 2 */
    r12 = add(r11, r15)            /* h2 row 2 */
    r5 = ##0x0F0F0F0F
}
{
    r10 = add(r9, r14)             /* l4 row 3 */
    r13 = add(r12, r15)            /* h2 row 3 */
    v26 = vsplat(r5)               /* 0x0F */
}
{
    r5 = ##0x30303030
    r15 = asl(r3, #7)              /* out_stride = nb2k * 128 B */
}
{
    v27 = vsplat(r5)               /* 0x30 */
    r5 = #2                        /* seg1/seg3 shift */
    r14 = #4                       /* seg0/lo4 shift */
    loop0(.Lw6_4r_2k_loop, r3)
}
    .falign
.Lw6_4r_2k_loop:
    Q4_W6_4ROWS_512 v20            /* g0..g7 */
    Q4_W6_4ROWS_512 v21            /* g8..g15 */
    Q4_W6_4ROWS_512 v22            /* g16..g23 */
    Q4_W6_4ROWS_512 v23            /* g24..g31 */
{
    v1:0 = vdeal(v21, v20, r7)
}
{
    v3:2 = vdeal(v23, v22, r7)
}
{
    v5:4 = vdeal(v2, v0, r7)       /* v4=r0, v5=r2 */
}
{
    v7:6 = vdeal(v3, v1, r7)       /* v6=r1, v7=r3 */
    vmem(r4+#0) = v4               /* store row 0 */
    r4 = add(r4, r15)
}
{
    vmem(r4+#0) = v6               /* store row 1 */
    r4 = add(r4, r15)
}
{
    vmem(r4+#0) = v5               /* store row 2 */
    r4 = add(r4, r15)
}
{
    vmem(r4+#0) = v7               /* store row 3 */
    r4 = sub(r4, r15)
}
{
    r4 = sub(r4, r15)
}
{
    r4 = sub(r4, r15)
}
{
    r4 = add(r4, #128)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_w6_2048_4rows_v81, .-q4_hvx_dot_t32_w6_2048_4rows_v81

/* ===========================================================================
 * ROADMAP C1: Zero-vextract 4-row lockstep TILE32 W2_G64 & W3_G64 (K=2048*N)
 *   - q4_hvx_dot_t32_w2_2048_4rows_v81(lo4_0, xq, nb2k, out_4x_ng)
 *   - q4_hvx_dot_t32_w3_2048_4rows_v81(lo4_0, hi2_0, xq, nb2k, out_4x_ng)
 *   4x less xq traffic, 2x less W3 hi-plane traffic (shared even+odd pairs),
 *   0 VTCM scratch I/O, 0 vextract, 0 B frame, 0 spills!
 * =========================================================================== */
.macro Q4_4ROW_SEG_PYRAMID dst_seg
{
    v15:14 = vdeal(v8, v6, r6)
}
{
    v14.w = vadd(v14.w, v15.w)
}
{
    v9:8 = vdeal(v12, v10, r6)
}
{
    v8.w = vadd(v8.w, v9.w)
}
{
    v15:14 = vdeal(v8, v14, r6)
}
{
    \dst_seg\().w = vadd(v14.w, v15.w)
}
.endm

.macro Q4_W2_4ROWS_512 dst_v
    /* Load 4 rows of 128B packed 2-bit weights (512 weights/row) into v0..v3 */
{
    v0 = vmem(r0++#1)
}
{
    v1 = vmem(r8++#1)
}
{
    v2 = vmem(r9++#1)
}
{
    v3 = vmem(r10++#1)
}
    /* seg 0 (bits 1:0) */
{
    v4 = vmem(r1++#1)              /* x seg 0 */
    v6 = vand(v0, v26)
    v8 = vand(v1, v26)
    v10 = vand(v2, v26)
}
{
    v12 = vand(v3, v26)
    v6.w = vrmpy(v6.ub, v4.b)
}
{
    v8.w = vrmpy(v8.ub, v4.b)
    v0.uh = vlsr(v0.uh, r5)        /* r5 = #2 */
}
{
    v10.w = vrmpy(v10.ub, v4.b)
    v1.uh = vlsr(v1.uh, r5)
}
{
    v12.w = vrmpy(v12.ub, v4.b)
    v2.uh = vlsr(v2.uh, r5)
    v3.uh = vlsr(v3.uh, r5)
}
    Q4_4ROW_SEG_PYRAMID v16
    /* seg 1 (shifted >>2, bits 1:0) */
{
    v4 = vmem(r1++#1)              /* x seg 1 */
    v6 = vand(v0, v26)
    v8 = vand(v1, v26)
    v10 = vand(v2, v26)
}
{
    v12 = vand(v3, v26)
    v6.w = vrmpy(v6.ub, v4.b)
}
{
    v8.w = vrmpy(v8.ub, v4.b)
    v0.uh = vlsr(v0.uh, r5)
}
{
    v10.w = vrmpy(v10.ub, v4.b)
    v1.uh = vlsr(v1.uh, r5)
}
{
    v12.w = vrmpy(v12.ub, v4.b)
    v2.uh = vlsr(v2.uh, r5)
    v3.uh = vlsr(v3.uh, r5)
}
    Q4_4ROW_SEG_PYRAMID v17
{
    v15:14 = vdeal(v17, v16, r6)
}
{
    v18.w = vadd(v14.w, v15.w)     /* g0..g3 */
}
    /* seg 2 (shifted >>4, bits 1:0) */
{
    v4 = vmem(r1++#1)              /* x seg 2 */
    v6 = vand(v0, v26)
    v8 = vand(v1, v26)
    v10 = vand(v2, v26)
}
{
    v12 = vand(v3, v26)
    v6.w = vrmpy(v6.ub, v4.b)
}
{
    v8.w = vrmpy(v8.ub, v4.b)
    v0.uh = vlsr(v0.uh, r5)
}
{
    v10.w = vrmpy(v10.ub, v4.b)
    v1.uh = vlsr(v1.uh, r5)
}
{
    v12.w = vrmpy(v12.ub, v4.b)
    v2.uh = vlsr(v2.uh, r5)
    v3.uh = vlsr(v3.uh, r5)
}
    Q4_4ROW_SEG_PYRAMID v16
    /* seg 3 (shifted >>6, bits 1:0) */
{
    v4 = vmem(r1++#1)              /* x seg 3 */
    v6 = vand(v0, v26)
    v8 = vand(v1, v26)
    v10 = vand(v2, v26)
}
{
    v12 = vand(v3, v26)
    v6.w = vrmpy(v6.ub, v4.b)
}
{
    v8.w = vrmpy(v8.ub, v4.b)
}
{
    v10.w = vrmpy(v10.ub, v4.b)
}
{
    v12.w = vrmpy(v12.ub, v4.b)
}
    Q4_4ROW_SEG_PYRAMID v17
{
    v15:14 = vdeal(v17, v16, r6)
}
{
    v19.w = vadd(v14.w, v15.w)     /* g4..g7 */
}
{
    v15:14 = vdeal(v19, v18, r6)
}
{
    \dst_v\().w = vadd(v14.w, v15.w)
}
.endm

/* EG-A2(b1): Shift-free 4-mask 2-bit HVX unpack (0 vlsr; masks 0x03/0x0C/0x30/0xC0,
 * deferring exact arithmetic shifts >>2/>>4/>>6 to the reduced 32-bit group totals). */
.macro Q4_W2_4ROWS_512_SF dst_v, is_first, is_last
    .if \is_first
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r8++#1) }
{ v2 = vmem(r9++#1) }
{ v3 = vmem(r10++#1) }
    .endif
    /* Seg 0 (0x03) + pre-mask Seg 1 (0x0C -> v7,v9,v11,v13) */
{ v4 = vmem(r1++#1); v6 = vand(v0, v26); v8 = vand(v1, v26); v10 = vand(v2, v26) }
{ v12 = vand(v3, v26); v6.w = vrmpy(v6.ub, v4.b); v7 = vand(v0, v27); v9 = vand(v1, v27) }
{ v8.w = vrmpy(v8.ub, v4.b); v11 = vand(v2, v27); v13 = vand(v3, v27) }
{ v10.w = vrmpy(v10.ub, v4.b); v5 = vmem(r1++#1) }
{ v12.w = vrmpy(v12.ub, v4.b); v15:14 = vdeal(v8, v6, r6) }
    /* Seg 1 (0x0C) + reduce Seg 0 -> v16 */
{ v6.w = vrmpy(v7.ub, v5.b); v14.w = vadd(v14.w, v15.w); v25:24 = vdeal(v12, v10, r6) }
{ v8.w = vrmpy(v9.ub, v5.b); v24.w = vadd(v24.w, v25.w); v7 = vand(v0, v28); v9 = vand(v1, v28) }
{ v10.w = vrmpy(v11.ub, v5.b); v15:14 = vdeal(v24, v14, r6); v11 = vand(v2, v28) }
{ v12.w = vrmpy(v13.ub, v5.b); v16.w = vadd(v14.w, v15.w); v13 = vand(v3, v28); v4 = vmem(r1++#1) }
    /* Seg 2 (0x30) + reduce Seg 1 -> v17 (then vasr #2) */
{ v15:14 = vdeal(v8, v6, r6); v6.w = vrmpy(v7.ub, v4.b); v7 = vand(v0, v29) }
{ v14.w = vadd(v14.w, v15.w); v25:24 = vdeal(v12, v10, r6); v8.w = vrmpy(v9.ub, v4.b) }
{ v24.w = vadd(v24.w, v25.w); v10.w = vrmpy(v11.ub, v4.b); v9 = vand(v1, v29); v11 = vand(v2, v29) }
{ v15:14 = vdeal(v24, v14, r6); v12.w = vrmpy(v13.ub, v4.b); v13 = vand(v3, v29) }
{ v17.w = vadd(v14.w, v15.w); v5 = vmem(r1++#1); v15:14 = vdeal(v8, v6, r6) }
    /* Seg 3 (0xC0) + vasr Seg 1 -> v17 + reduce Seg 2 -> v19 (then vasr #4) */
{ v17.w = vasr(v17.w, r5); v14.w = vadd(v14.w, v15.w); v6.w = vrmpy(v7.ub, v5.b) }
{ v25:24 = vdeal(v12, v10, r6); v8.w = vrmpy(v9.ub, v5.b) }
{ v24.w = vadd(v24.w, v25.w); v10.w = vrmpy(v11.ub, v5.b) }
{ v15:14 = vdeal(v24, v14, r6); v12.w = vrmpy(v13.ub, v5.b) }
    .if \is_last
{ v19.w = vadd(v14.w, v15.w); v15:14 = vdeal(v17, v16, r6) }
{ v19.w = vasr(v19.w, r11); v18.w = vadd(v14.w, v15.w) }
{ v15:14 = vdeal(v8, v6, r6) }
{ v14.w = vadd(v14.w, v15.w); v25:24 = vdeal(v12, v10, r6) }
{ v24.w = vadd(v24.w, v25.w) }
{ v15:14 = vdeal(v24, v14, r6) }
{ v17.w = vadd(v14.w, v15.w) }
{ v17.w = vasr(v17.w, r12) }
{ v15:14 = vdeal(v17, v19, r6) }
    .else
{ v19.w = vadd(v14.w, v15.w); v15:14 = vdeal(v17, v16, r6); v0 = vmem(r0++#1) }
{ v19.w = vasr(v19.w, r11); v18.w = vadd(v14.w, v15.w); v1 = vmem(r8++#1) }
{ v15:14 = vdeal(v8, v6, r6); v2 = vmem(r9++#1) }
{ v14.w = vadd(v14.w, v15.w); v25:24 = vdeal(v12, v10, r6); v3 = vmem(r10++#1) }
{ v24.w = vadd(v24.w, v25.w) }
{ v15:14 = vdeal(v24, v14, r6) }
{ v17.w = vadd(v14.w, v15.w) }
{ v17.w = vasr(v17.w, r12) }
{ v15:14 = vdeal(v17, v19, r6) }
    .endif
{ v19.w = vadd(v14.w, v15.w) }
{ v15:14 = vdeal(v19, v18, r6) }
{ \dst_v\().w = vadd(v14.w, v15.w) }
.endm

    .p2align 5
    .globl q4_hvx_dot_t32_w2_2048_4rows_v81
    .type  q4_hvx_dot_t32_w2_2048_4rows_v81, @function
q4_hvx_dot_t32_w2_2048_4rows_v81:
    /* (const uint8_t *qr0, const int8_t *xq, uint32_t nb2k, int32_t *out_4x_ng) */
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r14 = asl(r2, #9)              /* row_stride = nb2k * 512 */
}
{
    r8 = add(r0, r14)              /* row 1 */
    r6 = #-4
    r7 = #-8
}
{
    r5 = ##0x03030303
    r9 = add(r8, r14)              /* row 2 */
}
{
    v26 = vsplat(r5)               /* 0x03 */
    r5 = ##0x0C0C0C0C
    r10 = add(r9, r14)             /* row 3 */
}
{
    v27 = vsplat(r5)               /* 0x0C */
    r5 = ##0x30303030
    r15 = asl(r2, #7)              /* out_stride = nb2k * 128 B */
}
{
    v28 = vsplat(r5)               /* 0x30 */
    r5 = ##0xC0C0C0C0
}
{
    v29 = vsplat(r5)               /* 0xC0 */
    r5 = #2
    r11 = #4
    r12 = #6
}
{
    loop0(.Lw2_4r_2k_loop, r2)
}
    .falign
.Lw2_4r_2k_loop:
    Q4_W2_4ROWS_512_SF v20, 1, 0   /* g0..g7 */
    Q4_W2_4ROWS_512_SF v21, 0, 0   /* g8..g15 */
    Q4_W2_4ROWS_512_SF v22, 0, 0   /* g16..g23 */
    Q4_W2_4ROWS_512_SF v23, 0, 1   /* g24..g31 */
{
    v1:0 = vdeal(v21, v20, r7)
}
{
    v3:2 = vdeal(v23, v22, r7)
}
{
    v5:4 = vdeal(v2, v0, r7)       /* v4=r0, v5=r2 */
}
{
    v7:6 = vdeal(v3, v1, r7)       /* v6=r1, v7=r3 */
    vmem(r3+#0) = v4
    r3 = add(r3, r15)
}
{
    vmem(r3+#0) = v6
    r3 = add(r3, r15)
}
{
    vmem(r3+#0) = v5
    r3 = add(r3, r15)
}
{
    vmem(r3+#0) = v7
    r3 = sub(r3, r15)
}
{
    r3 = sub(r3, r15)
}
{
    r3 = sub(r3, r15)
}
{
    r3 = add(r3, #128)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_w2_2048_4rows_v81, .-q4_hvx_dot_t32_w2_2048_4rows_v81

/* ===========================================================================
 * Wave 4C (W4C-L1): Ultra-Tight Fused Tile32 W2_G64 (K=2048) Dot + Scale + Reduce
 *   void q4_hvx_dot_scale_t32_w2_2048_tile_v81(
 *       const uint8_t *tile_18432b [r0], // 128B aligned SPLIT_W6_hi2 tile (32 rows + sr @ +16384)
 *       const int8_t  *xq_2048     [r1], // 128B aligned quantized int8 activation [2048]
 *       const int32_t *xsum_32     [r2], // 128B aligned group sums [32]
 *       const float   *xd_32       [r3], // 128B aligned group scales [32]
 *       float         *out_f32     [r4], // output scores [n_quads * 4]
 *       uint32_t       n_quads     [r5]);// 1..8 (8 = full 32-row tile)
 *   Overlaps vrmpy || vdeal + preloads next 512B/sr + eliminates dots4 L1D bounce +
 *   hoists 3*xsum/xd/1.0h ONCE per 32 rows + native v.sf=v.w + native widening FP16 sr!
 *   0 B frame, 0 spills, 0 calls, --strict-qf32-phi clean!
 * =========================================================================== */
.macro Q4_W2_4ROWS_512_PIPE dst_v, is_first, is_last
    .if \is_first
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r8++#1) }
{ v2 = vmem(r9++#1) }
{ v3 = vmem(r10++#1) }
    .endif
    /* Seg 0 (bits 1:0) */
{ v4 = vmem(r1++#1); v6 = vand(v0, v26); v8 = vand(v1, v26); v10 = vand(v2, v26) }
{ v12 = vand(v3, v26); v6.w = vrmpy(v6.ub, v4.b); v0.uh = vlsr(v0.uh, r5) }
{ v8.w = vrmpy(v8.ub, v4.b); v1.uh = vlsr(v1.uh, r5); v2.uh = vlsr(v2.uh, r5) }
{ v10.w = vrmpy(v10.ub, v4.b); v3.uh = vlsr(v3.uh, r5) }
{ v12.w = vrmpy(v12.ub, v4.b); v15:14 = vdeal(v8, v6, r6) }
    /* Seg 1 (bits 3:2) overlapped w/ Seg 0 pyramid -> v16 */
{ v14.w = vadd(v14.w, v15.w); v25:24 = vdeal(v12, v10, r6); v5 = vmem(r1++#1) }
{ v24.w = vadd(v24.w, v25.w); v6 = vand(v0, v26); v8 = vand(v1, v26); v10 = vand(v2, v26) }
{ v12 = vand(v3, v26); v15:14 = vdeal(v24, v14, r6) }
{ v6.w = vrmpy(v6.ub, v5.b); v16.w = vadd(v14.w, v15.w); v0.uh = vlsr(v0.uh, r5) }
{ v8.w = vrmpy(v8.ub, v5.b); v1.uh = vlsr(v1.uh, r5); v2.uh = vlsr(v2.uh, r5) }
{ v10.w = vrmpy(v10.ub, v5.b); v3.uh = vlsr(v3.uh, r5) }
{ v12.w = vrmpy(v12.ub, v5.b); v15:14 = vdeal(v8, v6, r6) }
    /* Seg 2 (bits 5:4) overlapped w/ Seg 1 pyramid -> v17 */
{ v14.w = vadd(v14.w, v15.w); v25:24 = vdeal(v12, v10, r6); v4 = vmem(r1++#1) }
{ v24.w = vadd(v24.w, v25.w); v6 = vand(v0, v26); v8 = vand(v1, v26); v10 = vand(v2, v26) }
{ v12 = vand(v3, v26); v15:14 = vdeal(v24, v14, r6) }
{ v6.w = vrmpy(v6.ub, v4.b); v17.w = vadd(v14.w, v15.w); v0.uh = vlsr(v0.uh, r5) }
{ v8.w = vrmpy(v8.ub, v4.b); v1.uh = vlsr(v1.uh, r5); v2.uh = vlsr(v2.uh, r5) }
{ v10.w = vrmpy(v10.ub, v4.b); v3.uh = vlsr(v3.uh, r5) }
{ v12.w = vrmpy(v12.ub, v4.b); v15:14 = vdeal(v8, v6, r6) }
    /* Seg 3 (bits 7:6) overlapped w/ Seg 2 pyramid -> v16 & (v17,v16_old)->v18 */
{ v14.w = vadd(v14.w, v15.w); v25:24 = vdeal(v12, v10, r6); v5 = vmem(r1++#1) }
{ v24.w = vadd(v24.w, v25.w); v6 = vand(v0, v26); v8 = vand(v1, v26); v10 = vand(v2, v26) }
{ v12 = vand(v3, v26); v25:24 = vdeal(v24, v14, r6) }
{ v6.w = vrmpy(v6.ub, v5.b); v15:14 = vdeal(v17, v16, r6) }
{ v8.w = vrmpy(v8.ub, v5.b); v16.w = vadd(v24.w, v25.w); v18.w = vadd(v14.w, v15.w) }
    .if \is_last
{ v10.w = vrmpy(v10.ub, v5.b) }
{ v12.w = vrmpy(v12.ub, v5.b); v15:14 = vdeal(v8, v6, r6) }
{ v14.w = vadd(v14.w, v15.w); v25:24 = vdeal(v12, v10, r6) }
{ v24.w = vadd(v24.w, v25.w) }
{ v15:14 = vdeal(v24, v14, r6) }
{ v17.w = vadd(v14.w, v15.w); v30 = vmem(r2++#1) }
{ v15:14 = vdeal(v17, v16, r6); v31 = vmem(r2++#1) }
    .else
{ v10.w = vrmpy(v10.ub, v5.b); v0 = vmem(r0++#1) }
{ v12.w = vrmpy(v12.ub, v5.b); v15:14 = vdeal(v8, v6, r6) }
{ v14.w = vadd(v14.w, v15.w); v25:24 = vdeal(v12, v10, r6); v1 = vmem(r8++#1) }
{ v24.w = vadd(v24.w, v25.w); v2 = vmem(r9++#1) }
{ v15:14 = vdeal(v24, v14, r6); v3 = vmem(r10++#1) }
{ v17.w = vadd(v14.w, v15.w) }
{ v15:14 = vdeal(v17, v16, r6) }
    .endif
{ v19.w = vadd(v14.w, v15.w) }
{ v15:14 = vdeal(v19, v18, r6) }
{ \dst_v\().w = vadd(v14.w, v15.w) }
.endm

    .p2align 5
    .globl q4_hvx_dot_scale_t32_w2_2048_tile_v81
    .type  q4_hvx_dot_scale_t32_w2_2048_tile_v81, @function
q4_hvx_dot_scale_t32_w2_2048_tile_v81:
{
    p0 = cmp.gtu(r5, #0)
    if (!p0.new) jumpr:nt r31
    r12 = ##0x03030303
}
{
    v0  = vmem(r2+#0)                  /* xsum[0..31] */
    v26 = vsplat(r12)                  /* 0x03 mask */
    r13 = ##0x3C003C00                 /* 1.0h for native widening vmpy.hf */
}
{
    v28 = vmem(r3+#0)                  /* xd[0..31] hoisted ONCE per tile! */
    v29 = vsplat(r13)                  /* 1.0h hoisted ONCE per tile! */
    v27.w = vadd(v0.w, v0.w)           /* 2 * xsum */
}
{
    v27.w = vadd(v27.w, v0.w)          /* 3 * xsum hoisted ONCE per tile! */
    r2 = add(r0, #16384)               /* sr cursor (+16384 B in tile) */
    r6 = #-4                           /* vdeal word ctrl */
    r7 = #-8                           /* vdeal dword ctrl */
}
{
    loop0(.Lw2ts_quad_loop, r5)
    r5 = #2                            /* 2-bit shift */
}
    .falign
.Lw2ts_quad_loop:
{
    r8  = add(r0, #512)                /* row 1 */
    r9  = add(r0, #1024)               /* row 2 */
}
{
    r10 = add(r0, #1536)               /* row 3 */
}
    Q4_W2_4ROWS_512_PIPE v20, 1, 0     /* g0..g7 */
    Q4_W2_4ROWS_512_PIPE v21, 0, 0     /* g8..g15 */
    Q4_W2_4ROWS_512_PIPE v22, 0, 0     /* g16..g23 */
    Q4_W2_4ROWS_512_PIPE v23, 0, 1     /* g24..g31 (+ preloads v30, v31 sr!) */
    /* De-interleave 4 rows into v4(r0), v6(r1), v5(r2), v7(r3) & fuse scale+reduce IN REGISTERS! */
{ v1:0 = vdeal(v21, v20, r7) }
{ v3:2 = vdeal(v23, v22, r7) }
{ v5:4 = vdeal(v2, v0, r7) }
{ v7:6 = vdeal(v3, v1, r7); v4.w = vadd(v4.w, v4.w); v5.w = vadd(v5.w, v5.w) }
{ v6.w = vadd(v6.w, v6.w);  v7.w = vadd(v7.w, v7.w); v4.w = vsub(v4.w, v27.w); v5.w = vsub(v5.w, v27.w) }
{ v6.w = vsub(v6.w, v27.w); v7.w = vsub(v7.w, v27.w); v30.h = vshuff(v30.h); v4.sf = v4.w }
{ v9:8.qf32 = vmpy(v30.hf, v29.hf); v5.sf = v5.w; v6.sf = v6.w }
{ v31.h = vshuff(v31.h); v7.sf = v7.w }
{ v11:10.qf32 = vmpy(v31.hf, v29.hf); v8.sf = v8.qf32; v9.sf = v9.qf32 }
{ v8.qf32  = vmpy(v8.sf,  v28.sf); v10.sf = v10.qf32; v11.sf = v11.qf32 }
{ v9.qf32  = vmpy(v9.sf,  v28.sf); v8.sf  = v8.qf32 }
{ v10.qf32 = vmpy(v10.sf, v28.sf); v9.sf  = v9.qf32 }
{ v11.qf32 = vmpy(v11.sf, v28.sf); v10.sf = v10.qf32 }
{ v0.qf32  = vmpy(v8.sf,  v4.sf);  v11.sf = v11.qf32 }
{ v1.qf32  = vmpy(v9.sf,  v6.sf);  v0.sf  = v0.qf32 }
{ v2.qf32  = vmpy(v10.sf, v5.sf);  v1.sf  = v1.qf32 }
{ v3.qf32  = vmpy(v11.sf, v7.sf);  v2.sf  = v2.qf32 }
{ v3.sf    = v3.qf32 }
    /* 4-row parallel pure-.sf vdeal + vror reduction -> 4 scalar floats! */
{ v15:14 = vdeal(v1, v0, r6) }
{ v25:24 = vdeal(v3, v2, r6) }
{ v0.qf32 = vadd(v14.sf, v15.sf); v2.qf32 = vadd(v24.sf, v25.sf) }
{ v0.sf = v0.qf32; v2.sf = v2.qf32 }
{ v15:14 = vdeal(v2, v0, r6); r11 = #16; r12 = #8 }
{ v0.qf32 = vadd(v14.sf, v15.sf); r13 = #4; r14 = #0 }
{ v0.sf = v0.qf32; r15 = #32 }
{ v1 = vror(v0, r11) }
{ v0.qf32 = vadd(v0.sf, v1.sf) }
{ v0.sf = v0.qf32 }
{ v1 = vror(v0, r12) }
{ v0.qf32 = vadd(v0.sf, v1.sf) }
{ v0.sf = v0.qf32 }
{ v1 = vror(v0, r13) }
{ v0.qf32 = vadd(v0.sf, v1.sf); r1 = add(r1, #-2048); r0 = add(r0, #1536) }
{ v0.sf = v0.qf32; r11 = #64; r12 = #96 }
{ r3 = vextract(v0, r14) }
{ r13 = vextract(v0, r15) }
{ r14 = vextract(v0, r11) }
{ r15 = vextract(v0, r12) }
{ memw(r4+#0) = r3;  memw(r4+#4) = r13 }
{ memw(r4+#8) = r14; memw(r4+#12) = r15; r4 = add(r4, #16) }:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_scale_t32_w2_2048_tile_v81, .-q4_hvx_dot_scale_t32_w2_2048_tile_v81

.macro Q4_W3_4ROWS_512 dst_v
    /* Load 4 lo2 vectors (v0..v3) + ONLY 2 shared hi1 vectors (v28=r0+r1, v29=r2+r3)! */
{
    v0 = vmem(r0++#1)              /* r0 lo2 */
}
{
    v1 = vmem(r8++#1)              /* r1 lo2 */
}
{
    v2 = vmem(r9++#1)              /* r2 lo2 */
}
{
    v3 = vmem(r10++#1)             /* r3 lo2 */
}
{
    v28 = vmem(r1++#1)             /* hi pair 0: lo nib = r0, hi nib = r1 */
}
{
    v29 = vmem(r11++#1)            /* hi pair 1: lo nib = r2, hi nib = r3 */
    v30.uh = vlsr(v28.uh, r14)     /* r1 hi bits -> [3:0] (r14 = #4) */
}
{
    v31.uh = vlsr(v29.uh, r14)     /* r3 hi bits -> [3:0] */
}
    /* seg 0: lo & 0x03 | ((hi << 2) & 0x04) */
{
    v4 = vmem(r2++#1)              /* x seg 0 */
    v6 = vand(v0, v26)
    v7.h = vasl(v28.h, r5)         /* r5 = #2 */
}
{
    v8 = vand(v1, v26)
    v9.h = vasl(v30.h, r5)
    v7 = vand(v7, v27)
}
{
    v10 = vand(v2, v26)
    v11.h = vasl(v29.h, r5)
    v9 = vand(v9, v27)
    v6 = vor(v6, v7)
}
{
    v12 = vand(v3, v26)
    v13.h = vasl(v31.h, r5)
    v11 = vand(v11, v27)
    v8 = vor(v8, v9)
}
{
    v13 = vand(v13, v27)
    v10 = vor(v10, v11)
    v6.w = vrmpy(v6.ub, v4.b)
}
{
    v12 = vor(v12, v13)
    v8.w = vrmpy(v8.ub, v4.b)
    v0.uh = vlsr(v0.uh, r5)
}
{
    v10.w = vrmpy(v10.ub, v4.b)
    v1.uh = vlsr(v1.uh, r5)
}
{
    v12.w = vrmpy(v12.ub, v4.b)
    v2.uh = vlsr(v2.uh, r5)
    v3.uh = vlsr(v3.uh, r5)
}
    Q4_4ROW_SEG_PYRAMID v16
    /* seg 1: (lo>>2 & 0x03) | ((hi << 1) & 0x04) (r12 = #1) */
{
    v4 = vmem(r2++#1)              /* x seg 1 */
    v6 = vand(v0, v26)
    v7.h = vasl(v28.h, r12)
}
{
    v8 = vand(v1, v26)
    v9.h = vasl(v30.h, r12)
    v7 = vand(v7, v27)
}
{
    v10 = vand(v2, v26)
    v11.h = vasl(v29.h, r12)
    v9 = vand(v9, v27)
    v6 = vor(v6, v7)
}
{
    v12 = vand(v3, v26)
    v13.h = vasl(v31.h, r12)
    v11 = vand(v11, v27)
    v8 = vor(v8, v9)
}
{
    v13 = vand(v13, v27)
    v10 = vor(v10, v11)
    v6.w = vrmpy(v6.ub, v4.b)
}
{
    v12 = vor(v12, v13)
    v8.w = vrmpy(v8.ub, v4.b)
    v0.uh = vlsr(v0.uh, r5)
}
{
    v10.w = vrmpy(v10.ub, v4.b)
    v1.uh = vlsr(v1.uh, r5)
}
{
    v12.w = vrmpy(v12.ub, v4.b)
    v2.uh = vlsr(v2.uh, r5)
    v3.uh = vlsr(v3.uh, r5)
}
    Q4_4ROW_SEG_PYRAMID v17
{
    v15:14 = vdeal(v17, v16, r6)
}
{
    v18.w = vadd(v14.w, v15.w)     /* g0..g3 */
}
    /* seg 2: (lo>>4 & 0x03) | (hi & 0x04) */
{
    v4 = vmem(r2++#1)              /* x seg 2 */
    v6 = vand(v0, v26)
    v7 = vand(v28, v27)
    v8 = vand(v1, v26)
}
{
    v9 = vand(v30, v27)
    v10 = vand(v2, v26)
    v11 = vand(v29, v27)
    v6 = vor(v6, v7)
}
{
    v12 = vand(v3, v26)
    v13 = vand(v31, v27)
    v8 = vor(v8, v9)
    v10 = vor(v10, v11)
}
{
    v12 = vor(v12, v13)
    v6.w = vrmpy(v6.ub, v4.b)
    v0.uh = vlsr(v0.uh, r5)
}
{
    v8.w = vrmpy(v8.ub, v4.b)
    v1.uh = vlsr(v1.uh, r5)
}
{
    v10.w = vrmpy(v10.ub, v4.b)
    v2.uh = vlsr(v2.uh, r5)
    v3.uh = vlsr(v3.uh, r5)
}
{
    v12.w = vrmpy(v12.ub, v4.b)
    v28.uh = vlsr(v28.uh, r12)     /* bit3 -> bit2 */
    v30.uh = vlsr(v30.uh, r12)
}
{
    v29.uh = vlsr(v29.uh, r12)
    v31.uh = vlsr(v31.uh, r12)
}
    Q4_4ROW_SEG_PYRAMID v16
    /* seg 3: (lo>>6 & 0x03) | ((hi>>1) & 0x04) */
{
    v4 = vmem(r2++#1)              /* x seg 3 */
    v6 = vand(v0, v26)
    v7 = vand(v28, v27)
    v8 = vand(v1, v26)
}
{
    v9 = vand(v30, v27)
    v10 = vand(v2, v26)
    v11 = vand(v29, v27)
    v6 = vor(v6, v7)
}
{
    v12 = vand(v3, v26)
    v13 = vand(v31, v27)
    v8 = vor(v8, v9)
    v10 = vor(v10, v11)
}
{
    v12 = vor(v12, v13)
    v6.w = vrmpy(v6.ub, v4.b)
}
{
    v8.w = vrmpy(v8.ub, v4.b)
}
{
    v10.w = vrmpy(v10.ub, v4.b)
}
{
    v12.w = vrmpy(v12.ub, v4.b)
}
    Q4_4ROW_SEG_PYRAMID v17
{
    v15:14 = vdeal(v17, v16, r6)
}
{
    v19.w = vadd(v14.w, v15.w)     /* g4..g7 */
}
{
    v15:14 = vdeal(v19, v18, r6)
}
{
    \dst_v\().w = vadd(v14.w, v15.w)
}
.endm

    .p2align 5
    .globl q4_hvx_dot_t32_w3_2048_4rows_v81
    .type  q4_hvx_dot_t32_w3_2048_4rows_v81, @function
q4_hvx_dot_t32_w3_2048_4rows_v81:
    /* (const uint8_t *lo0, const uint8_t *hi_pair0, const int8_t *xq,
     *  uint32_t nb2k, int32_t *out_4x_ng)
     * Assumes tr % 4 == 0: rows (0,1) share hi_pair0, rows (2,3) share hi_pair0 + nb2k*512. */
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r14 = asl(r3, #9)              /* stride = nb2k * 512 (both lo row & hi pair!) */
}
{
    r8 = add(r0, r14)              /* lo row 1 */
    r11 = add(r1, r14)             /* hi pair 1 (rows 2 & 3) */
    r6 = #-4
    r7 = #-8
}
{
    r9 = add(r8, r14)              /* lo row 2 */
    r5 = ##0x03030303
}
{
    r10 = add(r9, r14)             /* lo row 3 */
    v26 = vsplat(r5)               /* 0x03 */
    r5 = ##0x04040404
}
{
    v27 = vsplat(r5)               /* 0x04 */
    r15 = asl(r3, #7)              /* out_stride = nb2k * 128 B */
    r5 = #2
    r12 = #1
}
{
    r14 = #4
    loop0(.Lw3_4r_2k_loop, r3)
}
    .falign
.Lw3_4r_2k_loop:
    Q4_W3_4ROWS_512 v20            /* g0..g7 */
    Q4_W3_4ROWS_512 v21            /* g8..g15 */
    Q4_W3_4ROWS_512 v22            /* g16..g23 */
    Q4_W3_4ROWS_512 v23            /* g24..g31 */
{
    v1:0 = vdeal(v21, v20, r7)
}
{
    v3:2 = vdeal(v23, v22, r7)
}
{
    v5:4 = vdeal(v2, v0, r7)       /* v4=r0, v5=r2 */
}
{
    v7:6 = vdeal(v3, v1, r7)       /* v6=r1, v7=r3 */
    vmem(r4+#0) = v4
    r4 = add(r4, r15)
}
{
    vmem(r4+#0) = v6
    r4 = add(r4, r15)
}
{
    vmem(r4+#0) = v5
    r4 = add(r4, r15)
}
{
    vmem(r4+#0) = v7
    r4 = sub(r4, r15)
}
{
    r4 = sub(r4, r15)
}
{
    r4 = sub(r4, r15)
}
{
    r4 = add(r4, #128)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_w3_2048_4rows_v81, .-q4_hvx_dot_t32_w3_2048_4rows_v81



/* ===========================================================================
 * Arm 6 + Engine v1.1.0 Upgrade A: Native v79+/v81+ vmpy.hf FP16 x FP32 dot!
 *   float q4_hvx_dot_f16_f32_v81(const uint16_t *wh_128b,
 *                                const float *xf_128b,
 *                                uint32_t k_mult64);
 *   Uses native v9:8.qf32 = vmpy(v2.hf, 1.0h) + vdeal(v5, v4, #-4) to match
 *   even/odd halfword lane order in 9 packets/64 elems (~2.7x faster than
 *   21-packet bit-decode!), 0 B frame, 0 spills, 0 banned IEEE, NG-ISA-11 &
 *   --strict-qf32-phi clean (0 live .qf32 across loop0 back-edge).
 * =========================================================================== */
    .p2align 5
    .globl q4_hvx_dot_f16_f32_v81
    .type  q4_hvx_dot_f16_f32_v81, @function
q4_hvx_dot_f16_f32_v81:
{
    r8 = lsr(r2, #6)
    v0 = #0
    v1 = #0
}
{
    p0 = cmp.gtu(r8, #0)
    if (!p0.new) jumpr:nt r31
    if (!p0.new) r0 = #0
    r6 = #-4
}
{
    r10 = ##0x3C003C00             /* 1.0h in all 64 halfwords */
}
{
    v16 = vsplat(r10)
    loop0(.Lf16_f32_dot_loop, r8)
}
    .falign
.Lf16_f32_dot_loop:
{
    v2 = vmem(r0++#1)              /* 64 FP16 weights */
}
{
    v4 = vmem(r1++#1)              /* xf[0..31] */
    v9:8.qf32 = vmpy(v2.hf, v16.hf)/* v8=w_even[0,2..62], v9=w_odd[1,3..63] */
}
{
    v5 = vmem(r1++#1)              /* xf[32..63] */
    v8.sf = v8.qf32
    v9.sf = v9.qf32
}
{
    vdeal(v5, v4, r6)              /* v4=x_even[0,2..62], v5=x_odd[1,3..63] */
}
{
    v6.qf32 = vmpy(v8.sf, v4.sf)
}
{
    v7.qf32 = vmpy(v9.sf, v5.sf)
    v6.sf = v6.qf32
}
{
    v0.qf32 = vadd(v0.sf, v6.sf)
    v7.sf = v7.qf32
}
{
    v1.qf32 = vadd(v1.sf, v7.sf)
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
}:endloop0
    /* Merge v0 + v1 (both normalized .sf!) then 5-step NG-ISA-11-safe vror tree */
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    r6 = #64
}
{
    v0.sf = v0.qf32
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
    .size q4_hvx_dot_f16_f32_v81, .-q4_hvx_dot_f16_f32_v81


/* ===========================================================================
 * Engine v1.1.0 Upgrade A: 4-Row Fused Native vmpy.hf FP16 x FP32 GEMV!
 *   void q4_hvx_dot4_f16_f32_v81(const uint16_t *w4_rows,
 *                                const float *xf,
 *                                uint32_t k_mult64,
 *                                float *out4);
 *   Loads shared xf[64] ONCE (4x less L1D activation traffic!) for 4 contiguous
 *   FP16 rows (hc w_inj [4x8192] and gdn w_beta/w_alp [32x2048]) + vdeal-tree
 *   4-row horizontal reduction. 0 B frame, 0 spills, 0 banned IEEE, NG-ISA-11 &
 *   --strict-qf32-phi clean.
 * =========================================================================== */
    .p2align 5
    .globl q4_hvx_dot4_f16_f32_v81
    .type  q4_hvx_dot4_f16_f32_v81, @function
q4_hvx_dot4_f16_f32_v81:
{
    r8 = lsr(r2, #6)               /* n_iter = k_mult64 / 64 */
    r4 = add(r2, r2)               /* row stride bytes = k * 2 */
    v20 = #0
    v21 = #0
}
{
    p0 = cmp.gtu(r8, #0)
    if (!p0.new) jump:nt .Ldot4_f16_f32_zero
    v22 = #0
    v23 = #0
}
{
    r5 = add(r0, r4)               /* w1 */
    r9 = #-4                       /* vdeal stride */
    r10 = ##0x3C003C00             /* 1.0h */
}
{
    r6 = add(r5, r4)               /* w2 */
    v28 = vsplat(r10)
}
{
    r7 = add(r6, r4)               /* w3 */
    loop0(.Ldot4_f16_f32_loop, r8)
}
    .falign
.Ldot4_f16_f32_loop:
{
    v4 = vmem(r1++#1)              /* xf[0..31] */
}
{
    v5 = vmem(r1++#1)              /* xf[32..63] */
}
{
    v2 = vmem(r0++#1)              /* w0[0..63] */
    vdeal(v5, v4, r9)              /* v4=x_even, v5=x_odd */
}
{
    v3 = vmem(r5++#1)              /* w1[0..63] */
    v9:8.qf32 = vmpy(v2.hf, v28.hf)
}
{
    v11:10.qf32 = vmpy(v3.hf, v28.hf)
    v8.sf = v8.qf32
}
{
    v6.qf32 = vmpy(v8.sf, v4.sf)
    v9.sf = v9.qf32
    v10.sf = v10.qf32
}
{
    v7.qf32 = vmpy(v9.sf, v5.sf)
    v6.sf = v6.qf32
    v11.sf = v11.qf32
}
{
    v12.qf32 = vmpy(v10.sf, v4.sf)
    v20.qf32 = vadd(v20.sf, v6.sf)
    v7.sf = v7.qf32
}
{
    v13.qf32 = vmpy(v11.sf, v5.sf)
    v20.qf32 = vadd(v20.qf32, v7.sf)
    v12.sf = v12.qf32
}
{
    v2 = vmem(r6++#1)              /* w2[0..63] */
    v21.qf32 = vadd(v21.sf, v12.sf)
    v20.sf = v20.qf32
}
{
    v3 = vmem(r7++#1)              /* w3[0..63] */
    v9:8.qf32 = vmpy(v2.hf, v28.hf)
    v13.sf = v13.qf32
}
{
    v11:10.qf32 = vmpy(v3.hf, v28.hf)
    v21.qf32 = vadd(v21.qf32, v13.sf)
    v8.sf = v8.qf32
}
{
    v6.qf32 = vmpy(v8.sf, v4.sf)
    v9.sf = v9.qf32
    v21.sf = v21.qf32
}
{
    v7.qf32 = vmpy(v9.sf, v5.sf)
    v10.sf = v10.qf32
    v6.sf = v6.qf32
}
{
    v12.qf32 = vmpy(v10.sf, v4.sf)
    v22.qf32 = vadd(v22.sf, v6.sf)
    v11.sf = v11.qf32
}
{
    v13.qf32 = vmpy(v11.sf, v5.sf)
    v7.sf = v7.qf32
    v12.sf = v12.qf32
}
{
    v22.qf32 = vadd(v22.qf32, v7.sf)
    v13.sf = v13.qf32
}
{
    v23.qf32 = vadd(v23.sf, v12.sf)
    v22.sf = v22.qf32
}
{
    v23.qf32 = vadd(v23.qf32, v13.sf)
}
{
    v23.sf = v23.qf32
}:endloop0
    /* 16-pkt vdeal-tree 4-row horizontal reduction (all .sf, 0 NG-ISA-11!) */
{
    vdeal(v21, v20, r9)            /* 16 even/odd of (r0, r1) */
}
{
    vdeal(v23, v22, r9)            /* 16 even/odd of (r2, r3) */
}
{
    v20.qf32 = vadd(v20.sf, v21.sf)
    v22.qf32 = vadd(v22.sf, v23.sf)
}
{
    v20.sf = v20.qf32
    v22.sf = v22.qf32
}
{
    vdeal(v22, v20, r9)            /* 8 even/odd of (r0, r1, r2, r3) */
}
{
    v20.qf32 = vadd(v20.sf, v22.sf)
}
{
    v20.sf = v20.qf32
}
{
    v21 = v20
}
{
    vdeal(v21, v20, r9)            /* 4 of each */
}
{
    v20.qf32 = vadd(v20.sf, v21.sf)
}
{
    v20.sf = v20.qf32
}
{
    v21 = v20
}
{
    vdeal(v21, v20, r9)            /* 2 of each */
}
{
    v20.qf32 = vadd(v20.sf, v21.sf)
}
{
    v20.sf = v20.qf32
}
{
    v21 = v20
}
{
    vdeal(v21, v20, r9)            /* 1 of each -> lanes [0..3] = [r0, r1, r2, r3] */
}
{
    v20.qf32 = vadd(v20.sf, v21.sf)
    r4 = #0
    r5 = #4
}
{
    v20.sf = v20.qf32
    r6 = #8
    r7 = #12
}
{
    r8 = vextract(v20, r4)
}
{
    r9 = vextract(v20, r5)
}
{
    r10 = vextract(v20, r6)
}
{
    r11 = vextract(v20, r7)
}
{
    memw(r3+#0) = r8
    memw(r3+#4) = r9
}
{
    memw(r3+#8) = r10
    memw(r3+#12) = r11
    jumpr r31
}
.Ldot4_f16_f32_zero:
{
    r4 = #0
}
{
    memw(r3+#0) = r4
    memw(r3+#4) = r4
}
{
    memw(r3+#8) = r4
    memw(r3+#12) = r4
    jumpr r31
}
    .size q4_hvx_dot4_f16_f32_v81, .-q4_hvx_dot4_f16_f32_v81


/* ===========================================================================
 * Arm 6: Fused 32-row TILE32 Q8_G64 K=256 full-tile GEMV (for hc w_up!)
 *   void q4_hvx_gemv_t32_q8_k256_32rows_v81(const int8_t *tile_q0_128b,
 *                                           const uint16_t *tile_sr0_128b,
 *                                           const int8_t *xq_256_128b,
 *                                           const float *xd_4,
 *                                           float inv_sh,
 *                                           float *out_32f);
 *   - Pins xq[0..255] in v28:29 and xd[0..3]*inv_sh in v30 for all 32 rows!
 *   - 0-ULP non-FTZ FP16->FP32 decode of all 128 scales in 2 vector loads!
 *   - Zero scalar loop, zero spills, single vmemu store of all 32 floats!
 *   - NG-ISA-11 safe (immediate .qf32 -> .sf normalization).
 * =========================================================================== */
.macro Q4_K256_4ROWS_CONTIG vdst
{
    v0 = vmem(r0+#0)
}
{
    v1 = vmem(r0+#2)
    v8.w = vrmpy(v0.b, v28.b)
}
{
    v2 = vmem(r0+#4)
    v9.w = vrmpy(v1.b, v28.b)
}
{
    v3 = vmem(r0+#6)
    v10.w = vrmpy(v2.b, v28.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v11.w = vrmpy(v3.b, v28.b)
    v12.w = vadd(v12.w, v13.w)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v0 = vmem(r0+#1)
}
{
    v14.w = vadd(v14.w, v15.w)
    v1 = vmem(r0+#3)
    v8.w = vrmpy(v0.b, v29.b)
}
{
    v13:12 = vdeal(v14, v12, r6)
    v2 = vmem(r0+#5)
    v9.w = vrmpy(v1.b, v29.b)
}
{
    v16.w = vadd(v12.w, v13.w)     /* g01 (4 lanes/grp) */
    v3 = vmem(r0+#7)
    v10.w = vrmpy(v2.b, v29.b)
    r0 = add(r0, #1024)
}
{
    v11.w = vrmpy(v3.b, v29.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v15:14 = vdeal(v11, v10, r6)
}
{
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    v17.w = vadd(v12.w, v13.w)     /* g23 (4 lanes/grp) */
}
{
    v13:12 = vdeal(v17, v16, r6)   /* 2 lanes/grp */
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v13:12 = vdeal(v12, v12, r6)   /* words 0..7=g01, 8..15=g23 */
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v13 = vror(v12, r15)           /* r15=#32: words 0..7=g23 */
}
{
    v15:14 = vshuff(v13, v12, r7)  /* r7=#-8: words 0..15=[r0.g0..3 .. r3.g0..3] */
}
{
    \vdst = v14
}
.endm

/* Decode 64 FP16 scales in v2 (rows 0..15), scale int32 v20 (r0..7) & v21 (r8..15)
 * by sw * xd_inv (v30), reduce 4 groups -> 2 partial sums/row into vdst (32 floats). */
.macro Q4_K256_SCALE_REDUCE16 vdst
{
    v9:8.uw = vzxt(v2.uh)
    r8 = ##0x00008000
}
{
    v11:10 = vshuff(v9, v8, r6)
    v12 = vsplat(r8)
    r9 = ##0x00007FFF
}
{
    v13 = vsplat(r9)
    r10 = ##0x00000400
}
{
    v14 = vsplat(r10)
    r11 = ##0x0001C000
}
{
    v15 = vsplat(r11)
    r12 = ##0x3F000000
}
{
    v16 = vsplat(r12)
    r13 = ##0x4B400000
}
{
    v17 = vsplat(r13)
    r8 = #16
    r9 = #13
}
{
    v0 = vand(v10, v12)            /* sign lo */
    v1 = vand(v10, v13)            /* em lo */
    v3 = vand(v11, v12)            /* sign hi */
    v4 = vand(v11, v13)            /* em hi */
}
{
    q0 = vcmp.gt(v14.w, v1.w)
    q1 = vcmp.gt(v14.w, v4.w)
    v0.w = vasl(v0.w, r8)
    v3.w = vasl(v3.w, r8)
}
{
    v5.w = vadd(v1.w, v15.w)
    v6.w = vadd(v4.w, v15.w)
    v7 = vor(v1, v16)
    v8 = vor(v4, v16)
}
{
    v5.w = vasl(v5.w, r9)
    v6.w = vasl(v6.w, r9)
    v20.w = vadd(v20.w, v17.w)     /* 0-ULP int32->sf bias lo */
    v21.w = vadd(v21.w, v17.w)     /* 0-ULP int32->sf bias hi */
}
{
    v7.qf32 = vsub(v7.sf, v16.sf)
    v8.qf32 = vsub(v8.sf, v16.sf)
}
{
    v7.sf = v7.qf32
    v20.qf32 = vsub(v20.sf, v17.sf)
}
{
    v8.sf = v8.qf32
    v10 = vmux(q0, v7, v5)
    v21.qf32 = vsub(v21.sf, v17.sf)
}
{
    v11 = vmux(q1, v8, v6)
    v10 = vor(v10, v0)             /* exact sw[0..31] */
    v20.sf = v20.qf32
}
{
    v11 = vor(v11, v3)             /* exact sw[32..63] */
    v21.sf = v21.qf32
    v10.qf32 = vmpy(v10.sf, v30.sf)
}
{
    v11.qf32 = vmpy(v11.sf, v30.sf)
    v10.sf = v10.qf32
}
{
    v11.sf = v11.qf32
    v20.qf32 = vmpy(v20.sf, v10.sf)
}
{
    v21.qf32 = vmpy(v21.sf, v11.sf)
    v20.sf = v20.qf32
}
{
    v21.sf = v21.qf32
}
{
    v13:12 = vdeal(v21, v20, r6)   /* even=(g0,g2), odd=(g1,g3) */
}
{
    \vdst\().qf32 = vadd(v12.sf, v13.sf)
}
{
    \vdst\().sf = \vdst\().qf32
}
.endm

    .p2align 5
    .globl q4_hvx_gemv_t32_q8_k256_32rows_v81
    .type  q4_hvx_gemv_t32_q8_k256_32rows_v81, @function
q4_hvx_gemv_t32_q8_k256_32rows_v81:
{
    v28 = vmem(r2+#0)              /* xq[0..127] pinned */
    r8 = memw(r3+#0)               /* xd[0] */
}
{
    v29 = vmem(r2+#1)              /* xq[128..255] pinned */
    r9 = memw(r3+#4)               /* xd[1] */
}
{
    r10 = memw(r3+#8)              /* xd[2] */
    r11 = memw(r3+#12)             /* xd[3] */
}
{
    v0 = vsplat(r8)
    v1 = vsplat(r9)
    r6 = #-4
    r7 = #-8
}
{
    v2 = vsplat(r10)
    v3 = vsplat(r11)
    r14 = #64
    r15 = #32
}
{
    v5:4 = vshuff(v1, v0, r6)      /* [xd0, xd1] x 16 */
    v0 = vsplat(r4)                /* inv_sh */
}
{
    v7:6 = vshuff(v3, v2, r6)      /* [xd2, xd3] x 16 */
}
{
    v31:30 = vshuff(v6, v4, r7)    /* [xd0, xd1, xd2, xd3] x 8 */
}
{
    v30.qf32 = vmpy(v30.sf, v0.sf)
}
{
    v30.sf = v30.qf32
    r4 = #64                       /* valign requires Rt in r0..r7! */
}
    /* First 16 rows (0..15) */
    Q4_K256_4ROWS_CONTIG v18
    Q4_K256_4ROWS_CONTIG v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)     /* rows 0..7 dots */
}
    Q4_K256_4ROWS_CONTIG v18
    Q4_K256_4ROWS_CONTIG v19
{
    v18 = vror(v18, r4)
    v2 = vmem(r1++#1)              /* sr[0..63] = rows 0..15 */
}
{
    v21 = valign(v19, v18, r4)     /* rows 8..15 dots */
}
    Q4_K256_SCALE_REDUCE16 v22
    /* Second 16 rows (16..31) */
    Q4_K256_4ROWS_CONTIG v18
    Q4_K256_4ROWS_CONTIG v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)     /* rows 16..23 dots */
}
    Q4_K256_4ROWS_CONTIG v18
    Q4_K256_4ROWS_CONTIG v19
{
    v18 = vror(v18, r4)
    v2 = vmem(r1++#1)              /* sr[64..127] = rows 16..31 */
}
{
    v21 = valign(v19, v18, r4)     /* rows 24..31 dots */
}
    Q4_K256_SCALE_REDUCE16 v23
    /* Final merge: [r0.(g0+g1), r0.(g2+g3), ...] -> [r0..r31] exact FP32! */
{
    v13:12 = vdeal(v23, v22, r6)
}
{
    v0.qf32 = vadd(v12.sf, v13.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmemu(r5+#0) = v0
    jumpr r31
}
    .size q4_hvx_gemv_t32_q8_k256_32rows_v81, .-q4_hvx_gemv_t32_q8_k256_32rows_v81


/* ---------------------------------------------------------------------------
 * Wave-8 P0-2: Batched K=2 & K=4 Q8_G64 K=256 32-row GEMV for hc w_up decode!
 *   Reads each 8 KiB weight tile + 256 B FP16 scale table ONCE across 2 or 4
 *   tokens, writing each token's 32 FP32 outputs to out + t*out_stride_bytes.
 *   0-ULP bit-exact to q4_hvx_gemv_t32_q8_k256_32rows_v81!
 *   0 B stack frame, 0 spills, 0 calls, 0 branches.
 * --------------------------------------------------------------------------- */

/* Decode 64 FP16 scales from vmem(r1++#1) -> exact non-FTZ FP32 v10 (0..31), v11 (32..63).
 * Uses ONLY v0..v11 and r8..r15 (r6 == #-4); preserves v12..v31! */
.macro Q4_K256_DEC_SR16_V10_V11
{
    v2 = vmem(r1++#1)
    r8 = ##0x00008000
}
{
    v1:0.uw = vzxt(v2.uh)
    v2 = vsplat(r8)
    r9 = ##0x00007FFF
}
{
    v11:10 = vshuff(v1, v0, r6)
    v3 = vsplat(r9)
    r10 = ##0x00000400
}
{
    v0 = vand(v10, v2)             /* sign lo */
    v1 = vand(v10, v3)             /* em lo */
    v4 = vand(v11, v2)             /* sign hi */
    v5 = vand(v11, v3)             /* em hi */
}
{
    v6 = vsplat(r10)               /* 0x0400 */
    r11 = ##0x0001C000
}
{
    q0 = vcmp.gt(v6.w, v1.w)
    q1 = vcmp.gt(v6.w, v5.w)
    v6 = vsplat(r11)               /* 112 << 10 */
}
{
    r12 = ##0x3F000000
    r8 = #16
    r9 = #13
}
{
    v7 = vsplat(r12)               /* 0.5f */
    v2.w = vadd(v1.w, v6.w)
    v3.w = vadd(v5.w, v6.w)
}
{
    v0.w = vasl(v0.w, r8)
    v4.w = vasl(v4.w, r8)
    v8 = vor(v1, v7)
    v9 = vor(v5, v7)
}
{
    v2.w = vasl(v2.w, r9)
    v3.w = vasl(v3.w, r9)
}
{
    v8.qf32 = vsub(v8.sf, v7.sf)
    v9.qf32 = vsub(v9.sf, v7.sf)
}
{
    v8.sf = v8.qf32
    v9.sf = v9.qf32
}
{
    v10 = vmux(q0, v8, v2)
    v11 = vmux(q1, v9, v3)
}
{
    v10 = vor(v10, v0)
    v11 = vor(v11, v4)
}
.endm

/* Scale & reduce 16-row int32 dots (va=rows 0..7, vb=rows 8..15) for one token
 * using FP32 scales in v10/v11 and xd[t][0..3] at r3+#xd_off, inv_sh in r4.
 * Writes finished 16 FP32 outputs into vdst[0..15] AND vdst[16..31]!
 * Uses ONLY v0..v9, r8..r13 (r6 == #-4, r7 == #-8); preserves v10..v31! */
.macro Q4_K256_SCALE_TOK16 va, vb, vdst, xd_off
{
    r8  = memw(r3+#(\xd_off + 0))
    r9  = memw(r3+#(\xd_off + 4))
}
{
    r10 = memw(r3+#(\xd_off + 8))
    r11 = memw(r3+#(\xd_off + 12))
    v0  = vsplat(r8)
    v1  = vsplat(r9)
}
{
    v2  = vsplat(r10)
    v3  = vsplat(r11)
    r12 = ##0x4B400000
}
{
    v5:4 = vshuff(v1, v0, r6)
    v8   = vsplat(r4)              /* inv_sh */
    v9   = vsplat(r12)             /* 0x4B400000 */
}
{
    v7:6 = vshuff(v3, v2, r6)
}
{
    v5:4 = vshuff(v6, v4, r7)      /* v4 = [xd0, xd1, xd2, xd3] x 8 */
}
{
    v4.qf32 = vmpy(v4.sf, v8.sf)
    v0.w = vadd(\va\().w, v9.w)
    v1.w = vadd(\vb\().w, v9.w)
}
{
    v4.sf = v4.qf32
    v0.qf32 = vsub(v0.sf, v9.sf)
}
{
    v1.qf32 = vsub(v1.sf, v9.sf)
    v0.sf = v0.qf32
    v2.qf32 = vmpy(v10.sf, v4.sf)
}
{
    v1.sf = v1.qf32
    v3.qf32 = vmpy(v11.sf, v4.sf)
    v2.sf = v2.qf32
}
{
    v3.sf = v3.qf32
    v0.qf32 = vmpy(v0.sf, v2.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v3.sf)
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
}
{
    v3:2 = vdeal(v1, v0, r6)       /* even=(g0,g2), odd=(g1,g3) */
}
{
    v0.qf32 = vadd(v2.sf, v3.sf)
}
{
    v0.sf = v0.qf32
}
{
    v3:2 = vdeal(v0, v0, r6)       /* [0..15] == [16..31]: (g0+g1) and (g2+g3) */
}
{
    \vdst\().qf32 = vadd(v2.sf, v3.sf)
}
{
    \vdst\().sf = \vdst\().qf32
}
.endm

/* 1 weight row (256B) x 4 tokens (v24..v31) -> vdst[0..15]==vdst[16..31]=[t0..3.g0..3].
 * Co-issues vadd.w with next vdeal -> 15 packets/row! Uses v0..v9 (r6 == #-4); preserves v10..v31! */
.macro Q4_K256_1ROW_K4 vdst
{
    v0 = vmem(r0++#1)
}
{
    v1 = vmem(r0++#1)
    v2.w = vrmpy(v0.b, v24.b)
    v4.w = vrmpy(v0.b, v26.b)
}
{
    v3.w = vrmpy(v1.b, v25.b)
    v5.w = vrmpy(v1.b, v27.b)
}
{
    v6.w = vrmpy(v0.b, v28.b)
    v8.w = vrmpy(v0.b, v30.b)
}
{
    v7.w = vrmpy(v1.b, v29.b)
    v9.w = vrmpy(v1.b, v31.b)
}
{ v1:0 = vdeal(v3, v2, r6) }
{ v3:2 = vdeal(v5, v4, r6); v0.w = vadd(v0.w, v1.w) }
{ v5:4 = vdeal(v7, v6, r6); v2.w = vadd(v2.w, v3.w) }
{ v7:6 = vdeal(v9, v8, r6); v4.w = vadd(v4.w, v5.w) }
{ v1:0 = vdeal(v2, v0, r6); v6.w = vadd(v6.w, v7.w) }
{ v5:4 = vdeal(v6, v4, r6); v0.w = vadd(v0.w, v1.w) }
{ v4.w = vadd(v4.w, v5.w) }
{ v1:0 = vdeal(v4, v0, r6) }
{ v0.w = vadd(v0.w, v1.w) }
{ v1:0 = vdeal(v0, v0, r6) }
{ \vdst\().w = vadd(v0.w, v1.w) }
.endm

/* 4 rows x 4 tokens -> v2=t0, v6=t1, v3=t2, v7=t3 (each [0..15]==[16..31]=4 rows x 4 grps).
 * Uses v0..v11 (r2==#64, r6==#-4, r7==#-16). */
.macro Q4_K256_4ROWS_K4
    Q4_K256_1ROW_K4 v10
    Q4_K256_1ROW_K4 v11
{ v10 = valign(v11, v10, r2) }
    Q4_K256_1ROW_K4 v11
    Q4_K256_1ROW_K4 v9
{ v11 = valign(v9, v11, r2) }
{ v5:4 = vdeal(v11, v10, r7) }
{ v3:2 = vdeal(v4, v4, r7) }
{ v7:6 = vdeal(v5, v5, r7) }
.endm

/* 16 rows x 4 tokens -> v16/17=t0, v18/19=t1, v20/21=t2, v22/23=t3. */
.macro Q4_K256_16ROWS_K4
    Q4_K256_4ROWS_K4
{ v16 = v2; v18 = v6; v20 = v3; v22 = v7 }
    Q4_K256_4ROWS_K4
{ v16 = valign(v2, v16, r2) }
{ v18 = valign(v6, v18, r2) }
{ v20 = valign(v3, v20, r2) }
{ v22 = valign(v7, v22, r2) }
    Q4_K256_4ROWS_K4
{ v17 = v2; v19 = v6; v21 = v3; v23 = v7 }
    Q4_K256_4ROWS_K4
{ v17 = valign(v2, v17, r2) }
{ v19 = valign(v6, v19, r2) }
{ v21 = valign(v3, v21, r2) }
{ v23 = valign(v7, v23, r2) }
.endm

    .p2align 5
    .globl q4_hvx_gemv_t32_q8_k256_32rows_k4_v81
    .type  q4_hvx_gemv_t32_q8_k256_32rows_k4_v81, @function
q4_hvx_gemv_t32_q8_k256_32rows_k4_v81:
{ v24 = vmem(r2+#0) }
{ v25 = vmem(r2+#1) }
{ v26 = vmem(r2+#2) }
{ v27 = vmem(r2+#3) }
{ v28 = vmem(r2+#4) }
{ v29 = vmem(r2+#5) }
{ v30 = vmem(r2+#6) }
{
    v31 = vmem(r2+#7)
    r2  = #64
    r6  = #-4
    r7  = #-16
}
    /* Half 0: rows 0..15 -> finished FP32 in v12..v15 ([0..15]==[16..31]) */
    Q4_K256_16ROWS_K4
    Q4_K256_DEC_SR16_V10_V11
{ r7 = #-8 }
    Q4_K256_SCALE_TOK16 v16, v17, v12, 0
    Q4_K256_SCALE_TOK16 v18, v19, v13, 16
    Q4_K256_SCALE_TOK16 v20, v21, v14, 32
    Q4_K256_SCALE_TOK16 v22, v23, v15, 48
    /* Half 1: rows 16..31 -> finished FP32 in v16, v18, v20, v22 */
{ r7 = #-16 }
    Q4_K256_16ROWS_K4
    Q4_K256_DEC_SR16_V10_V11
{ r7 = #-8 }
    Q4_K256_SCALE_TOK16 v16, v17, v16, 0
    Q4_K256_SCALE_TOK16 v18, v19, v18, 16
    Q4_K256_SCALE_TOK16 v20, v21, v20, 32
    Q4_K256_SCALE_TOK16 v22, v23, v22, 48
{
    r8 = memw(r29+#0)              /* out_stride_bytes */
    v0 = valign(v16, v12, r2)
}
{ v1 = valign(v18, v13, r2) }
{ v2 = valign(v20, v14, r2) }
{ v3 = valign(v22, v15, r2) }
{ vmemu(r5+#0) = v0; r5 = add(r5, r8) }
{ vmemu(r5+#0) = v1; r5 = add(r5, r8) }
{ vmemu(r5+#0) = v2; r5 = add(r5, r8) }
{ vmemu(r5+#0) = v3; jumpr r31 }
    .size q4_hvx_gemv_t32_q8_k256_32rows_k4_v81, .-q4_hvx_gemv_t32_q8_k256_32rows_k4_v81


/* 2 weight rows (512B) x 2 tokens (v24..v27) -> vdst[0..15]==vdst[16..31]=[rA.t0, rA.t1, rB.t0, rB.t1]. */
.macro Q4_K256_2ROWS_K2 vdst
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r0++#1); v2.w = vrmpy(v0.b, v24.b); v4.w = vrmpy(v0.b, v26.b) }
{ v6 = vmem(r0++#1); v3.w = vrmpy(v1.b, v25.b); v5.w = vrmpy(v1.b, v27.b) }
{ v7 = vmem(r0++#1); v8.w = vrmpy(v6.b, v24.b); v9.w = vrmpy(v6.b, v26.b) }
{ v0.w = vrmpy(v7.b, v25.b); v1.w = vrmpy(v7.b, v27.b) }
{ v7:6 = vdeal(v3, v2, r6) }
{ v3:2 = vdeal(v5, v4, r6); v6.w = vadd(v6.w, v7.w) }
{ v5:4 = vdeal(v0, v8, r6); v2.w = vadd(v2.w, v3.w) }
{ v9:8 = vdeal(v1, v9, r6); v4.w = vadd(v4.w, v5.w) }
{ v1:0 = vdeal(v2, v6, r6); v8.w = vadd(v8.w, v9.w) }
{ v5:4 = vdeal(v8, v4, r6); v0.w = vadd(v0.w, v1.w) }
{ v4.w = vadd(v4.w, v5.w) }
{ v1:0 = vdeal(v4, v0, r6) }
{ v0.w = vadd(v0.w, v1.w) }
{ v1:0 = vdeal(v0, v0, r6) }
{ \vdst\().w = vadd(v0.w, v1.w) }
.endm

/* 4 rows x 2 tokens -> v2=t0, v3=t1 (each [0..15]==[16..31]=4 rows x 4 grps). */
.macro Q4_K256_4ROWS_K2
    Q4_K256_2ROWS_K2 v10
    Q4_K256_2ROWS_K2 v11
{ v10 = valign(v11, v10, r2) }     /* [r0.t0, r0.t1, r1.t0, r1.t1, r2.t0, r2.t1, r3.t0, r3.t1] */
{ v3:2 = vdeal(v10, v10, r7) }     /* v2[0..15]==[16..31]=r0..3.t0, v3[0..15]==[16..31]=r0..3.t1 */
.endm

/* 16 rows x 2 tokens -> v16/17=t0, v18/19=t1. */
.macro Q4_K256_16ROWS_K2
    Q4_K256_4ROWS_K2
{ v16 = v2; v18 = v3 }
    Q4_K256_4ROWS_K2
{ v16 = valign(v2, v16, r2) }
{ v18 = valign(v3, v18, r2) }
    Q4_K256_4ROWS_K2
{ v17 = v2; v19 = v3 }
    Q4_K256_4ROWS_K2
{ v17 = valign(v2, v17, r2) }
{ v19 = valign(v3, v19, r2) }
.endm

    .p2align 5
    .globl q4_hvx_gemv_t32_q8_k256_32rows_k2_v81
    .type  q4_hvx_gemv_t32_q8_k256_32rows_k2_v81, @function
q4_hvx_gemv_t32_q8_k256_32rows_k2_v81:
{ v24 = vmem(r2+#0) }
{ v25 = vmem(r2+#1) }
{ v26 = vmem(r2+#2) }
{
    v27 = vmem(r2+#3)
    r2  = #64
    r6  = #-4
    r7  = #-16
}
    /* Half 0: rows 0..15 -> v12, v13 */
    Q4_K256_16ROWS_K2
    Q4_K256_DEC_SR16_V10_V11
{ r7 = #-8 }
    Q4_K256_SCALE_TOK16 v16, v17, v12, 0
    Q4_K256_SCALE_TOK16 v18, v19, v13, 16
    /* Half 1: rows 16..31 -> v16, v18 */
{ r7 = #-16 }
    Q4_K256_16ROWS_K2
    Q4_K256_DEC_SR16_V10_V11
{ r7 = #-8 }
    Q4_K256_SCALE_TOK16 v16, v17, v16, 0
    Q4_K256_SCALE_TOK16 v18, v19, v18, 16
{
    r8 = memw(r29+#0)              /* out_stride_bytes */
    v0 = valign(v16, v12, r2)
}
{ v1 = valign(v18, v13, r2) }
{ vmemu(r5+#0) = v0; r5 = add(r5, r8) }
{ vmemu(r5+#0) = v1; jumpr r31 }
    .size q4_hvx_gemv_t32_q8_k256_32rows_k2_v81, .-q4_hvx_gemv_t32_q8_k256_32rows_k2_v81


/* ===========================================================================
 * Arm 7: Harmony v3 Table-Free Integer Trellis `fnt-hvx-i8-v1` (Q4_LAYOUT_HVX_TRELLIS32)
 *   Clean-room Apache-2.0 — bit-exact 0-ULP match to hw_quant/v3/fnt_ref.h!
 *   - 4x vmpyi.h + 3x native signed vavg.b:rnd -> 128 signed int8 weights in 1 HVX reg!
 *   - Dual-half lockstep (h=0 + h=1 = 256w/step, zero-shuffle vrmpy accumulation directly
 *     into 32 row int32 accumulators v22 (h=0) and v23 (h=1); |acc| <= 4,161,536 < 2^22
 *     guarantees 0-ULP Sterbenz int32->f32 conversion!).
 *   - Uniform 4-step tail-biting warmup p=60..63 (mathematically exact for ALL k in 4..8!).
 *   - Uses vmemu on tile reads (tile size = 64 + 1024*k is 64B-aligned, not always 128B!).
 *   - Zero LUT / zero vgather / zero spills / NG-ISA-11 safe!
 * =========================================================================== */

/* Unpack 128B lo4 (4 consecutive steps x 64 lanes x 4b) into 4 u16 HVX vectors:
 *   v18 = 0x0F0F0F0F, r1 = #4, r2 = #-1, r3 = #-2 (all in r0..r7 for vshuff!).
 *   Clobbers v8..v11. */
.macro Q4_FNT_UNPACK_LO4_4STEPS ptr_reg, n0, n1, n2, n3
{
    v8 = vmemu(\ptr_reg\()++#1)
}
{
    v9 = vand(v8, v18)              /* even lanes q0 */
    v10.uh = vlsr(v8.uh, r1)        /* >> 4 */
}
{
    v10 = vand(v10, v18)            /* odd lanes q1 */
}
{
    v11:10 = vshuff(v10, v9, r2)    /* r2=-1: v10=step0|step1 (u8), v11=step2|step3 (u8) */
}
{
    v\n1\():\n0\().uh = vzxt(v10.ub)
}
{
    v\n3\():\n2\().uh = vzxt(v11.ub)
    v\n1\():\n0 = vshuff(v\n1, v\n0, r3) /* r3=-2: s0=step0[0..63] u16, s1=step1[0..63] u16 */
}
{
    v\n3\():\n2 = vshuff(v\n3, v\n2, r3) /* s2=step2[0..63] u16, s3=step3[0..63] u16 */
}
.endm

/* ROADMAP C1: Dual-half lockstep lo4 unpack (h0 -> v0..v3, h1 -> v4..v7) in 9 packets
 * (vs 16 packets sequential — co-issues vzxt with vshuff & vmemu with vand/vlsr!). */
.macro Q4_FNT_UNPACK_LO4_4STEPS_DUAL ptr0, ptr1
{
    v8 = vmemu(\ptr0\()++#1)
}
{
    v9 = vand(v8, v18)
    v10.uh = vlsr(v8.uh, r1)
    v12 = vmemu(\ptr1\()++#1)
}
{
    v10 = vand(v10, v18)
    v13 = vand(v12, v18)
    v14.uh = vlsr(v12.uh, r1)
}
{
    v11:10 = vshuff(v10, v9, r2)
    v14 = vand(v14, v18)
}
{
    v1:0.uh = vzxt(v10.ub)
    v15:14 = vshuff(v14, v13, r2)
}
{
    v3:2.uh = vzxt(v11.ub)
    v1:0 = vshuff(v1, v0, r3)
}
{
    v5:4.uh = vzxt(v14.ub)
    v3:2 = vshuff(v3, v2, r3)
}
{
    v7:6.uh = vzxt(v15.ub)
    v5:4 = vshuff(v5, v4, r3)
}
{
    v7:6 = vshuff(v7, v6, r3)
}
.endm

/* Arm 8: Pure-HVX 4-step hi-bit plane expander — ZERO scalar memuh VTCM loads!
 * Loads 128B chunk via vmemu(bp_chunk+#0) (strictly inside 512B plane -> 0 OOB read!),
 * rotates active 32B (4 steps x 8B) to bytes [0..31], replicates every byte x16 via
 * 4 vshuff stages (#-1, #-2, #-4, #-8), masks against v19 = [0x01..0x80] x 8 (u16),
 * and muxes vbit into s0..s3 in 12 packets (= 3.00 pkt/128w vs 10.9 pkt scalar!).
 * Clobbers v8..v15, q0..q3. */
.macro Q4_FNT_OR_HIBITS_4STEPS bp_chunk_reg, rot_reg, s0, s1, s2, s3, vbit
{
    v12 = vmemu(\bp_chunk_reg\()+#0)
}
{
    v12 = vror(v12, \rot_reg)       /* bytes [0..31] = 4 steps x 8B (64 bits/step) */
}
{
    v13:12 = vshuff(v12, v12, r2)   /* r2=-1: x2 byte replicate (64B payload) */
}
{
    v13:12 = vshuff(v12, v12, r3)   /* r3=-2: x4 replicate (128B = all 4 steps) */
}
{
    v13:12 = vshuff(v12, v12, r6)   /* r6=-4: x8 replicate (v12=s0|s1, v13=s2|s3) */
    v10 = vor(\s2, \vbit)
    v11 = vor(\s3, \vbit)
}
{
    v15:14 = vshuff(v12, v12, r7)   /* r7=-8: x16 replicate (v14=s0, v15=s1) */
    v8 = vor(\s0, \vbit)
    v9 = vor(\s1, \vbit)
}
{
    v13:12 = vshuff(v13, v13, r7)   /* r7=-8: x16 replicate (v12=s2, v13=s3) */
    v14 = vand(v14, v19)
    v15 = vand(v15, v19)
}
{
    q0 = vcmp.eq(v14.h, v19.h)
    q1 = vcmp.eq(v15.h, v19.h)
    v12 = vand(v12, v19)
    v13 = vand(v13, v19)
}
{
    q2 = vcmp.eq(v12.h, v19.h)
    q3 = vcmp.eq(v13.h, v19.h)
    \s0 = vmux(q0, v8, \s0)
    \s1 = vmux(q1, v9, \s1)
}
{
    \s2 = vmux(q2, v10, \s2)
    \s3 = vmux(q3, v11, \s3)
}
.endm

/* ROADMAP C1: Dual-half lockstep hi-bit plane expander (h0 -> v0..v3, h1 -> v4..v7) in 18 packets
 * (vs 24 packets baseline — overlaps h1 vmemu + vror directly into h0 q2/q3 + vmux!). */
.macro Q4_FNT_OR_HIBITS_4STEPS_DUAL bp0, bp1, rot_reg, vbit
{
    v12 = vmemu(\bp0\()+#0)
}
{
    v12 = vror(v12, \rot_reg)
}
{
    v13:12 = vshuff(v12, v12, r2)
}
{
    v13:12 = vshuff(v12, v12, r3)
}
{
    v13:12 = vshuff(v12, v12, r6)
    v10 = vor(v2, \vbit)
    v11 = vor(v3, \vbit)
}
{
    v15:14 = vshuff(v12, v12, r7)
    v8 = vor(v0, \vbit)
    v9 = vor(v1, \vbit)
}
{
    v13:12 = vshuff(v13, v13, r7)
    v14 = vand(v14, v19)
    v15 = vand(v15, v19)
}
{
    q0 = vcmp.eq(v14.h, v19.h)
    q1 = vcmp.eq(v15.h, v19.h)
    v12 = vand(v12, v19)
    v13 = vand(v13, v19)
}
{
    q2 = vcmp.eq(v12.h, v19.h)
    q3 = vcmp.eq(v13.h, v19.h)
    v0 = vmux(q0, v8, v0)
    v1 = vmux(q1, v9, v1)
}
{
    v12 = vmemu(\bp1\()+#0)
    v2 = vmux(q2, v10, v2)
    v3 = vmux(q3, v11, v3)
}
{
    v12 = vror(v12, \rot_reg)
}
{
    v13:12 = vshuff(v12, v12, r2)
}
{
    v13:12 = vshuff(v12, v12, r3)
}
{
    v13:12 = vshuff(v12, v12, r6)
    v10 = vor(v6, \vbit)
    v11 = vor(v7, \vbit)
}
{
    v15:14 = vshuff(v12, v12, r7)
    v8 = vor(v4, \vbit)
    v9 = vor(v5, \vbit)
}
{
    v13:12 = vshuff(v13, v13, r7)
    v14 = vand(v14, v19)
    v15 = vand(v15, v19)
}
{
    q0 = vcmp.eq(v14.h, v19.h)
    q1 = vcmp.eq(v15.h, v19.h)
    v12 = vand(v12, v19)
    v13 = vand(v13, v19)
}
{
    q2 = vcmp.eq(v12.h, v19.h)
    q3 = vcmp.eq(v13.h, v19.h)
    v4 = vmux(q0, v8, v4)
    v5 = vmux(q1, v9, v5)
}
{
    v6 = vmux(q2, v10, v6)
    v7 = vmux(q3, v11, v7)
}
.endm

/* Load all 8 16-bit FNT-i8 hash constants into v24..v31. */
.macro Q4_FNT_LOAD_HASH_CONSTS
{
    r10 = ##0x9E379E37
}
{
    v24 = vsplat(r10)
    r10 = ##0xC2B5C2B5
}
{
    v25 = vsplat(r10)
    r10 = ##0x85EB85EB
}
{
    v26 = vsplat(r10)
    r10 = ##0xB4C9B4C9
}
{
    v27 = vsplat(r10)
    r10 = ##0x7F4A7F4A
}
{
    v28 = vsplat(r10)
    r10 = ##0x517D517D
}
{
    v29 = vsplat(r10)
    r10 = ##0x27D527D5
}
{
    v30 = vsplat(r10)
    r10 = ##0x369B369B
}
{
    v31 = vsplat(r10)
}
.endm

/* ROADMAP C1: 4-stream quad-interleaved `fnt_hvx_i8_4mpy` + `vrmpy` (512 weights =
 * 2 consecutive steps x 2 halves: A=h0[p], B=h1[p], C=h0[p+1], D=h1[p+1])!
 * 31 packets / 512w = 15.5 pkts / 256w (vs 23.0 pkts/256w dual-step -> 1.48x faster!).
 * Inputs: v20=w0, v21=w1, s0=sym0[p], s1=sym0[p+1], t0=sym1[p], t1=sym1[p+1],
 *   r15=k, r14=#8, r4=x_pack0++, r5=x_pack1++. Updates v20=w0[p+1], v21=w1[p+1].
 * Clobbers s0, s1, t0, t1, v8..v17, r10, r11. Preserves v18, v19, v24..v31! */
.macro Q4_FNT_I8_QUAD_STEP s0, s1, t0, t1, end_tag=
{
    v20.h = vasl(v20.h, r15)
    v21.h = vasl(v21.h, r15)
}
{
    \s0 = vor(v20, \s0)             /* A = w0[p] */
    \t0 = vor(v21, \t0)             /* B = w1[p] */
}
{
    v20.h = vasl(\s0\().h, r15)
    v21.h = vasl(\t0\().h, r15)
}
{
    \s1 = vor(v20, \s1)             /* C = w0[p+1] */
    \t1 = vor(v21, \t1)             /* D = w1[p+1] */
    v16.uh = vlsr(\s0\().uh, r14)
    v17.uh = vlsr(\t0\().uh, r14)
}
{
    v20 = \s1                       /* advance sliding window h0 -> w0[p+1] */
    v21 = \t1                       /* advance sliding window h1 -> w1[p+1] */
    \s0 = vxor(\s0, v16)
    \t0 = vxor(\t0, v17)
}
    /* Round 0: vmpyi(*, v24) + v28 -> v8, v9, v10, v11 */
{
    v8.h = vmpyi(\s0\().h, v24.h)
    v16.uh = vlsr(\s1\().uh, r14)
    v17.uh = vlsr(\t1\().uh, r14)
}
{
    v9.h = vmpyi(\t0\().h, v24.h)
    v8.h = vadd(v8.h, v28.h)
    \s1 = vxor(\s1, v16)
}
{
    v10.h = vmpyi(\s1\().h, v24.h)
    v9.h = vadd(v9.h, v28.h)
    \t1 = vxor(\t1, v17)
}
{
    v11.h = vmpyi(\t1\().h, v24.h)
    v10.h = vadd(v10.h, v28.h)
    v16.uh = vlsr(v8.uh, r14)
}
{
    \s0 = vxor(v8, v16)
    v11.h = vadd(v11.h, v28.h)
    v17.uh = vlsr(v9.uh, r14)
    v16.uh = vlsr(v10.uh, r14)
}
    /* Round 1: vmpyi(*, v25) + v29 -> s0, t0, s1, t1 */
{
    \s0\().h = vmpyi(\s0\().h, v25.h)
    \t0 = vxor(v9, v17)
    v17.uh = vlsr(v11.uh, r14)
}
{
    \t0\().h = vmpyi(\t0\().h, v25.h)
    \s0\().h = vadd(\s0\().h, v29.h)
    \s1 = vxor(v10, v16)
}
{
    \s1\().h = vmpyi(\s1\().h, v25.h)
    \t0\().h = vadd(\t0\().h, v29.h)
    \t1 = vxor(v11, v17)
}
{
    \t1\().h = vmpyi(\t1\().h, v25.h)
    \s1\().h = vadd(\s1\().h, v29.h)
    v16.uh = vlsr(\s0\().uh, r14)
}
{
    v12 = vxor(\s0, v16)
    \t1\().h = vadd(\t1\().h, v29.h)
    v17.uh = vlsr(\t0\().uh, r14)
    v16.uh = vlsr(\s1\().uh, r14)
}
    /* Round 2: vmpyi(*, v26) + v30 -> v12..v15, fold v8..v11 = vavg(r0, r1) */
{
    v12.h = vmpyi(v12.h, v26.h)
    v13 = vxor(\t0, v17)
    v8.b = vavg(v8.b, \s0\().b):rnd
}
{
    v13.h = vmpyi(v13.h, v26.h)
    v12.h = vadd(v12.h, v30.h)
    v17.uh = vlsr(\t1\().uh, r14)
}
{
    v14 = vxor(\s1, v16)
    v15 = vxor(\t1, v17)
    v9.b = vavg(v9.b, \t0\().b):rnd
    v10.b = vavg(v10.b, \s1\().b):rnd
}
{
    v14.h = vmpyi(v14.h, v26.h)
    v13.h = vadd(v13.h, v30.h)
    v11.b = vavg(v11.b, \t1\().b):rnd
}
{
    v15.h = vmpyi(v15.h, v26.h)
    v14.h = vadd(v14.h, v30.h)
    v16.uh = vlsr(v12.uh, r14)
}
{
    \s0 = vxor(v12, v16)
    v15.h = vadd(v15.h, v30.h)
    v17.uh = vlsr(v13.uh, r14)
    v16.uh = vlsr(v14.uh, r14)
}
    /* Round 3: vmpyi(*, v27) + v31 -> s0, t0, s1, t1 + fold vavg + vrmpy! */
{
    \s0\().h = vmpyi(\s0\().h, v27.h)
    \t0 = vxor(v13, v17)
    v17.uh = vlsr(v15.uh, r14)
}
{
    \t0\().h = vmpyi(\t0\().h, v27.h)
    \s0\().h = vadd(\s0\().h, v31.h)
    \s1 = vxor(v14, v16)
}
{
    \s1\().h = vmpyi(\s1\().h, v27.h)
    \t0\().h = vadd(\t0\().h, v31.h)
    \t1 = vxor(v15, v17)
    r10 = memw(r4++#4)
}
{
    \t1\().h = vmpyi(\t1\().h, v27.h)
    \s1\().h = vadd(\s1\().h, v31.h)
    \s0\().b = vavg(v12.b, \s0\().b):rnd
    r11 = memw(r5++#4)
}
{
    \t1\().h = vadd(\t1\().h, v31.h)
    \t0\().b = vavg(v13.b, \t0\().b):rnd
    \s1\().b = vavg(v14.b, \s1\().b):rnd
    v16 = vsplat(r10)
}
{
    \s0\().b = vavg(v8.b, \s0\().b):rnd
    \t1\().b = vavg(v15.b, \t1\().b):rnd
    v17 = vsplat(r11)
    r10 = memw(r4++#4)
}
{
    v22.w += vrmpy(\s0\().b, v16.b)
    \t0\().b = vavg(v9.b, \t0\().b):rnd
    \s1\().b = vavg(v10.b, \s1\().b):rnd
    r11 = memw(r5++#4)
}
{
    v23.w += vrmpy(\t0\().b, v17.b)
    \t1\().b = vavg(v11.b, \t1\().b):rnd
    v16 = vsplat(r10)
}
{
    v22.w += vrmpy(\s1\().b, v16.b)
    v17 = vsplat(r11)
}
{
    v23.w += vrmpy(\t1\().b, v17.b)
}\end_tag
.endm

/* ---------------------------------------------------------------------------
 * void q4_hvx_gemv_trellis32_fnti8_v81(const uint8_t *tile_ptr,
 *                                      uint32_t k,
 *                                      const uint32_t *x_pack_128,
 *                                      float dx_inv_sh,
 *                                      float *out_32f_acc,
 *                                      const uint16_t *bmask_64_128b);
 *   Decodes ONE 32x512 TRELLIS32 tile (k in 4..8) and ACCUMULATES its 32 exact
 *   scaled FP32 dot products into out_32f_acc[0..31] (non-FTZ 0-ULP FP16 scales!).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_gemv_trellis32_fnti8_v81
    .type  q4_hvx_gemv_trellis32_fnti8_v81, @function
q4_hvx_gemv_trellis32_fnti8_v81:
{
    allocframe(#32)
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
    r16 = r0                        /* tile_ptr (h=0 lo4) */
    r15 = r1                        /* k in 4..8 */
}
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
    r18 = r3                        /* dx_inv_sh (f32) */
}
{
    v19 = vmem(r5+#0)               /* bmask_64_128b (arg5!) */
    r19 = r4                        /* out_32f_acc */
    r4 = r2                         /* x_pack0 (h=0) */
}
{
    r5 = add(r2, #256)              /* x_pack1 (h=1) */
    r17 = asl(r15, #9)              /* half_bytes = 512 * k */
}
{
    r20 = add(r16, r17)             /* h=1 lo4 */
    r21 = add(r17, r17)             /* 2 * half_bytes */
    r10 = ##0x0F0F0F0F
}
{
    r21 = add(r16, r21)             /* sc_ptr (32 x fp16 = 64 B) */
    v18 = vsplat(r10)               /* 0x0F0F0F0F nibble mask */
    r1 = #4                         /* vlsr nibble shift */
    r2 = #-1                        /* vshuff byte ctrl */
}
{
    r3 = #-2                        /* vshuff halfword ctrl */
    r6 = #-4                        /* vshuff word ctrl (Arm 8 pure-HVX hi-bit!) */
    r7 = #-8                        /* vshuff dword ctrl */
    r14 = #8                        /* hash xor shift */
}
    Q4_FNT_LOAD_HASH_CONSTS
    /* Zero state w0 (v20), w1 (v21), acc0 (v22), acc1 (v23) */
{
    v20 = vxor(v20, v20)
    v21 = vxor(v21, v21)
    r0 = add(r16, #1920)            /* warmup h=0 lo4[60..63] */
    r8 = add(r20, #1920)            /* warmup h=1 lo4[60..63] */
}
{
    v22 = vxor(v22, v22)
    v23 = vxor(v23, v23)
    p0 = cmp.eq(r15, #4)            /* fast zero-branch k==4 path? */
}
    /* Uniform 4-step tail-biting warmup p=60..63 (exact for ALL k in 4..8!) */
    Q4_FNT_UNPACK_LO4_4STEPS r0, 0, 1, 2, 3
    Q4_FNT_UNPACK_LO4_4STEPS r8, 4, 5, 6, 7
{
    r0 = r16                        /* reset h=0 lo4[0..] */
    r8 = r20                        /* reset h=1 lo4[0..] */
    if (p0) jump .Lfnt_warm_shift
}
    /* Hi-bit warmup planes b=0..k-5: last 128B chunk at +2048+384=+2432, vror(#96) -> p=60..63! */
{
    r22 = add(r16, ##2432)          /* h=0 hi_base + 384 (strictly in-bounds!) */
    r13 = #96                       /* rotate bytes [96..127] -> [0..31] */
    p2 = cmp.gtu(r15, #5)
}
{
    r23 = add(r20, ##2432)          /* h=1 hi_base + 384 */
    p3 = cmp.gtu(r15, #6)
}
{
    r9 = ##0x00100010               /* bit 4 */
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS r22, r13, v0, v1, v2, v3, v16
    Q4_FNT_OR_HIBITS_4STEPS r23, r13, v4, v5, v6, v7, v16
{
    if (!p2) jump .Lfnt_warm_shift
    r22 = add(r22, #512)
    r23 = add(r23, #512)
}
{
    r9 = ##0x00200020               /* bit 5 */
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS r22, r13, v0, v1, v2, v3, v16
    Q4_FNT_OR_HIBITS_4STEPS r23, r13, v4, v5, v6, v7, v16
{
    if (!p3) jump .Lfnt_warm_shift
    r22 = add(r22, #512)
    r23 = add(r23, #512)
}
{
    r9 = ##0x00400040               /* bit 6 */
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS r22, r13, v0, v1, v2, v3, v16
    Q4_FNT_OR_HIBITS_4STEPS r23, r13, v4, v5, v6, v7, v16
{
    p1 = cmp.eq(r15, #8)
    if (!p1.new) jump:t .Lfnt_warm_shift
    r22 = add(r22, #512)
    r23 = add(r23, #512)
}
{
    r9 = ##0x00800080               /* bit 7 */
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS r22, r13, v0, v1, v2, v3, v16
    Q4_FNT_OR_HIBITS_4STEPS r23, r13, v4, v5, v6, v7, v16
.Lfnt_warm_shift:
{
    v20 = v0
    v21 = v4
}
{
    v20.h = vasl(v20.h, r15)
    v21.h = vasl(v21.h, r15)
}
{
    v20 = vor(v20, v1)
    v21 = vor(v21, v5)
}
{
    v20.h = vasl(v20.h, r15)
    v21.h = vasl(v21.h, r15)
}
{
    v20 = vor(v20, v2)
    v21 = vor(v21, v6)
}
{
    v20.h = vasl(v20.h, r15)
    v21.h = vasl(v21.h, r15)
}
{
    v20 = vor(v20, v3)
    v21 = vor(v21, v7)
    if (!p0) jump .Lfnt_start_k58
}
    /* Fast zero-branch k==4 loop (16 iters x 4 steps x 256w = 16,384 weights!) */
{
    loop0(.Lfnt_k4_loop, #16)
}
    .falign
.Lfnt_k4_loop:
    Q4_FNT_UNPACK_LO4_4STEPS_DUAL r0, r8
    Q4_FNT_I8_QUAD_STEP v0, v1, v4, v5
    Q4_FNT_I8_QUAD_STEP v2, v3, v6, v7, :endloop0
{
    jump .Lfnt_epilogue
}

.Lfnt_start_k58:
{
    r22 = add(r16, #2048)           /* h=0 hi_base[0] */
    r23 = add(r20, #2048)           /* h=1 hi_base[0] */
    p2 = cmp.gtu(r15, #5)
    p3 = cmp.gtu(r15, #6)
}
{
    r17 = #0                        /* byte offset inside 512B plane (0,32,..,480) */
    loop0(.Lfnt_k58_loop, #16)
}
    .falign
.Lfnt_k58_loop:
    Q4_FNT_UNPACK_LO4_4STEPS_DUAL r0, r8
{
    r12 = and(r17, #-128)           /* 0, 128, 256, 384 (strictly in-bounds!) */
    r13 = and(r17, #96)             /* 0, 32, 64, 96 (vror shift) */
    r9 = ##0x00100010               /* bit 4 (always present for k in 5..8) */
}
{
    r16 = add(r22, r12)
    r20 = add(r23, r12)
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS_DUAL r16, r20, r13, v16
{
    if (!p2) jump .Lfnt_k58_hash
    r16 = add(r16, #512)
    r20 = add(r20, #512)
}
{
    r9 = ##0x00200020               /* bit 5 */
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS_DUAL r16, r20, r13, v16
{
    if (!p3) jump .Lfnt_k58_hash
    r16 = add(r16, #512)
    r20 = add(r20, #512)
}
{
    r9 = ##0x00400040               /* bit 6 */
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS_DUAL r16, r20, r13, v16
{
    p1 = cmp.eq(r15, #8)
    if (!p1.new) jump:t .Lfnt_k58_hash
    r16 = add(r16, #512)
    r20 = add(r20, #512)
}
{
    r9 = ##0x00800080               /* bit 7 */
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS_DUAL r16, r20, r13, v16
.Lfnt_k58_hash:
    Q4_FNT_I8_QUAD_STEP v0, v1, v4, v5
    Q4_FNT_I8_QUAD_STEP v2, v3, v6, v7
{
    r17 = add(r17, #32)
}:endloop0

    /* Epilogue: read 32 trailing FP16 scales via vmemu(sc_ptr - 64) [ZERO OOB read!],
     * 0-ULP non-FTZ decode, 0-ULP Sterbenz int32->f32 on v22 & v23 (|v| < 2^22!), accumulate! */
.Lfnt_epilogue:
{
    r10 = add(r21, #-64)
    r6 = #-4
}
{
    v2 = vmemu(r10+#0)              /* upper 64B = sc[0..31] fp16 */
}
{
    v9:8.uw = vzxt(v2.uh)
    r8 = ##0x00008000
}
{
    v11:10 = vshuff(v9, v8, r6)     /* v11 = sc[0..31] as u32 */
    v12 = vsplat(r8)
    r9 = ##0x00007FFF
}
{
    v13 = vsplat(r9)
    r10 = ##0x00000400
}
{
    v14 = vsplat(r10)
    r11 = ##0x0001C000
}
{
    v15 = vsplat(r11)
    r12 = ##0x3F000000
}
{
    v16 = vsplat(r12)
    r13 = ##0x4B400000
}
{
    v17 = vsplat(r13)
    v24 = vsplat(r18)               /* dx_inv_sh */
    r8 = #16
    r9 = #13
}
{
    v0 = vand(v11, v12)             /* sign */
    v1 = vand(v11, v13)             /* em */
    v22.w = vadd(v22.w, v17.w)      /* 0-ULP Sterbenz bias h=0 */
    v23.w = vadd(v23.w, v17.w)      /* 0-ULP Sterbenz bias h=1 */
}
{
    q0 = vcmp.gt(v14.w, v1.w)
    v0.w = vasl(v0.w, r8)
    v5.w = vadd(v1.w, v15.w)
    v7 = vor(v1, v16)
}
{
    v5.w = vasl(v5.w, r9)
    v7.qf32 = vsub(v7.sf, v16.sf)
}
{
    v22.qf32 = vsub(v22.sf, v17.sf)
    v23.qf32 = vsub(v23.sf, v17.sf)
}
{
    v7.sf = v7.qf32
    v22.sf = v22.qf32
}
{
    v10 = vmux(q0, v7, v5)
    v23.sf = v23.qf32
}
{
    v10 = vor(v10, v0)              /* exact IEEE sw[0..31] */
    v22.qf32 = vadd(v22.sf, v23.sf) /* exact float(dot_h0 + dot_h1) */
}
{
    v22.sf = v22.qf32
    v10.qf32 = vmpy(v10.sf, v24.sf) /* sw * dx_inv_sh */
}
{
    v10.sf = v10.qf32
    v3 = vmemu(r19+#0)              /* existing out_32f_acc[0..31] */
}
{
    v22.qf32 = vmpy(v22.sf, v10.sf)
}
{
    v22.sf = v22.qf32
}
{
    v3.qf32 = vadd(v3.sf, v22.sf)
}
{
    v3.sf = v3.qf32
}
{
    vmemu(r19+#0) = v3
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
    .size q4_hvx_gemv_trellis32_fnti8_v81, .-q4_hvx_gemv_trellis32_fnti8_v81


/* ROADMAP C1: 4-stream quad-interleaved `fnt_hvx_i8_4mpy` unpack + store 512 signed int8!
 * Computes all 4 steps w[p..p+3] and hashes all 4 in lockstep (29 packets / 512w vs 44 pkts!).
 * Updates v20 = w[p+3]. Clobbers s0..s3, v8..v17. Preserves v18, v19, v24..v31! */
.macro Q4_FNT_I8_QUAD_UNPACK s0, s1, s2, s3, end_tag=
{
    v20.h = vasl(v20.h, r15)
}
{
    \s0 = vor(v20, \s0)             /* A = w[p] */
}
{
    v20.h = vasl(\s0\().h, r15)
    v16.uh = vlsr(\s0\().uh, r14)
}
{
    \s1 = vor(v20, \s1)             /* B = w[p+1] */
    \s0 = vxor(\s0, v16)
}
    /* Round 0: vmpyi(*, v24) + v28 -> v8..v11 (overlaps window shift of C & D!) */
{
    v8.h = vmpyi(\s0\().h, v24.h)
    v20.h = vasl(\s1\().h, r15)
    v17.uh = vlsr(\s1\().uh, r14)
}
{
    \s2 = vor(v20, \s2)             /* C = w[p+2] */
    \s1 = vxor(\s1, v17)
    v8.h = vadd(v8.h, v28.h)
}
{
    v9.h = vmpyi(\s1\().h, v24.h)
    v20.h = vasl(\s2\().h, r15)
    v16.uh = vlsr(\s2\().uh, r14)
}
{
    \s3 = vor(v20, \s3)             /* D = w[p+3] */
    \s2 = vxor(\s2, v16)
    v9.h = vadd(v9.h, v28.h)
}
{
    v10.h = vmpyi(\s2\().h, v24.h)
    v20 = \s3                       /* advance sliding window -> w[p+3] */
    v17.uh = vlsr(\s3\().uh, r14)
}
{
    \s3 = vxor(\s3, v17)
    v10.h = vadd(v10.h, v28.h)
    v16.uh = vlsr(v8.uh, r14)
    v17.uh = vlsr(v9.uh, r14)
}
{
    v11.h = vmpyi(\s3\().h, v24.h)
    \s0 = vxor(v8, v16)
    v16.uh = vlsr(v10.uh, r14)
}
    /* Round 1: vmpyi(*, v25) + v29 -> s0..s3 */
{
    \s0\().h = vmpyi(\s0\().h, v25.h)
    \s1 = vxor(v9, v17)
    v11.h = vadd(v11.h, v28.h)
}
{
    \s1\().h = vmpyi(\s1\().h, v25.h)
    \s0\().h = vadd(\s0\().h, v29.h)
    v17.uh = vlsr(v11.uh, r14)
}
{
    \s2 = vxor(v10, v16)
    \s3 = vxor(v11, v17)
    \s1\().h = vadd(\s1\().h, v29.h)
    v16.uh = vlsr(\s0\().uh, r14)
}
{
    \s2\().h = vmpyi(\s2\().h, v25.h)
    v12 = vxor(\s0, v16)
    v17.uh = vlsr(\s1\().uh, r14)
}
{
    \s3\().h = vmpyi(\s3\().h, v25.h)
    \s2\().h = vadd(\s2\().h, v29.h)
    v8.b = vavg(v8.b, \s0\().b):rnd
}
    /* Round 2: vmpyi(*, v26) + v30 -> v12..v15, fold v8..v11 = vavg(r0, r1) */
{
    v12.h = vmpyi(v12.h, v26.h)
    v13 = vxor(\s1, v17)
    \s3\().h = vadd(\s3\().h, v29.h)
}
{
    v13.h = vmpyi(v13.h, v26.h)
    v12.h = vadd(v12.h, v30.h)
    v16.uh = vlsr(\s2\().uh, r14)
}
{
    v14 = vxor(\s2, v16)
    v17.uh = vlsr(\s3\().uh, r14)
    v9.b = vavg(v9.b, \s1\().b):rnd
    v10.b = vavg(v10.b, \s2\().b):rnd
}
{
    v14.h = vmpyi(v14.h, v26.h)
    v15 = vxor(\s3, v17)
    v13.h = vadd(v13.h, v30.h)
}
{
    v15.h = vmpyi(v15.h, v26.h)
    v14.h = vadd(v14.h, v30.h)
    v11.b = vavg(v11.b, \s3\().b):rnd
}
{
    v16.uh = vlsr(v12.uh, r14)
    v17.uh = vlsr(v13.uh, r14)
    v15.h = vadd(v15.h, v30.h)
}
{
    \s0 = vxor(v12, v16)
    \s1 = vxor(v13, v17)
    v16.uh = vlsr(v14.uh, r14)
    v17.uh = vlsr(v15.uh, r14)
}
    /* Round 3: vmpyi(*, v27) + v31 -> s0..s3 + fold vavg + overlapped vmem stores! */
{
    \s0\().h = vmpyi(\s0\().h, v27.h)
    \s2 = vxor(v14, v16)
    \s3 = vxor(v15, v17)
}
{
    \s1\().h = vmpyi(\s1\().h, v27.h)
    \s0\().h = vadd(\s0\().h, v31.h)
}
{
    \s2\().h = vmpyi(\s2\().h, v27.h)
    \s1\().h = vadd(\s1\().h, v31.h)
    \s0\().b = vavg(v12.b, \s0\().b):rnd
}
{
    \s3\().h = vmpyi(\s3\().h, v27.h)
    \s2\().h = vadd(\s2\().h, v31.h)
    \s1\().b = vavg(v13.b, \s1\().b):rnd
}
{
    \s3\().h = vadd(\s3\().h, v31.h)
    \s0\().b = vavg(v8.b, \s0\().b):rnd
    \s2\().b = vavg(v14.b, \s2\().b):rnd
    \s1\().b = vavg(v9.b, \s1\().b):rnd
}
{
    vmem(r4++#1) = \s0
    \s3\().b = vavg(v15.b, \s3\().b):rnd
    \s2\().b = vavg(v10.b, \s2\().b):rnd
}
{
    vmem(r4++#1) = \s1
    \s3\().b = vavg(v11.b, \s3\().b):rnd
}
{
    vmem(r4++#1) = \s2
}
{
    vmem(r4++#1) = \s3
}\end_tag
.endm

/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_trellis32_fnti8_half_s8_v81(const uint8_t *half_ptr,
 *                                                uint32_t k,
 *                                                int8_t *out_step_8k_128b,
 *                                                const uint16_t *bmask_64_128b);
 *   Unpacks ONE 64-stream TRELLIS32 half (8,192 signed int8 weights, k in 4..8)
 *   into 64 contiguous 128B step vectors [p=0..63][lane=0..63][2 s8].
 *   Arm 8: pure-HVX hi-bits (0 scalar VTCM loads!) + dual-step lockstep hash!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_trellis32_fnti8_half_s8_v81
    .type  q4_hvx_unpack_trellis32_fnti8_half_s8_v81, @function
q4_hvx_unpack_trellis32_fnti8_half_s8_v81:
{
    allocframe(#16)
}
{
    memd(r29+#0) = r17:16
    r16 = r0                        /* half_ptr */
    r15 = r1                        /* k in 4..8 */
    r4 = r2                         /* out_step_8k_128b */
}
{
    v19 = vmem(r3+#0)               /* bmask8_64_128b */
    r10 = ##0x0F0F0F0F
}
{
    v18 = vsplat(r10)
    r1 = #4
    r2 = #-1
    r3 = #-2
}
{
    r6 = #-4
    r7 = #-8
    r14 = #8
}
    Q4_FNT_LOAD_HASH_CONSTS
{
    v20 = vxor(v20, v20)
    r0 = add(r16, #1920)
    p0 = cmp.eq(r15, #4)
}
    Q4_FNT_UNPACK_LO4_4STEPS r0, 0, 1, 2, 3
{
    r0 = r16
    if (p0) jump .Lfntu_warm_shift
}
{
    r17 = add(r16, ##2432)          /* hi_base + 384 (strictly in-bounds!) */
    r13 = #96                       /* rotate [96..127] -> [0..31] */
    p2 = cmp.gtu(r15, #5)
}
{
    p3 = cmp.gtu(r15, #6)
    r9 = ##0x00100010
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS r17, r13, v0, v1, v2, v3, v16
{
    if (!p2) jump .Lfntu_warm_shift
    r17 = add(r17, #512)
}
{
    r9 = ##0x00200020
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS r17, r13, v0, v1, v2, v3, v16
{
    if (!p3) jump .Lfntu_warm_shift
    r17 = add(r17, #512)
}
{
    r9 = ##0x00400040
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS r17, r13, v0, v1, v2, v3, v16
{
    p1 = cmp.eq(r15, #8)
    if (!p1.new) jump:t .Lfntu_warm_shift
    r17 = add(r17, #512)
}
{
    r9 = ##0x00800080
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS r17, r13, v0, v1, v2, v3, v16
.Lfntu_warm_shift:
{
    v20 = v0
}
{
    v20.h = vasl(v20.h, r15)
}
{
    v20 = vor(v20, v1)
}
{
    v20.h = vasl(v20.h, r15)
}
{
    v20 = vor(v20, v2)
}
{
    v20.h = vasl(v20.h, r15)
}
{
    v20 = vor(v20, v3)
    if (!p0) jump .Lfntu_start_k58
}
    /* Fast zero-branch k==4 unpack loop (16 iters x 4 steps x 128w = 8,192w!) */
{
    loop0(.Lfntu_k4_loop, #16)
}
    .falign
.Lfntu_k4_loop:
    Q4_FNT_UNPACK_LO4_4STEPS r0, 0, 1, 2, 3
    Q4_FNT_I8_QUAD_UNPACK v0, v1, v2, v3, :endloop0
{
    jump .Lfntu_done
}
.Lfntu_start_k58:
{
    r16 = add(r16, #2048)           /* hi_base[0] */
    p2 = cmp.gtu(r15, #5)
    p3 = cmp.gtu(r15, #6)
}
{
    r17 = #0                        /* off in 0,32,..,480 */
    loop0(.Lfntu_loop, #16)
}
    .falign
.Lfntu_loop:
    Q4_FNT_UNPACK_LO4_4STEPS r0, 0, 1, 2, 3
{
    r12 = and(r17, #-128)
    r13 = and(r17, #96)
    r9 = ##0x00100010
}
{
    r5 = add(r16, r12)
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS r5, r13, v0, v1, v2, v3, v16
{
    if (!p2) jump .Lfntu_hash
    r5 = add(r5, #512)
}
{
    r9 = ##0x00200020
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS r5, r13, v0, v1, v2, v3, v16
{
    if (!p3) jump .Lfntu_hash
    r5 = add(r5, #512)
}
{
    r9 = ##0x00400040
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS r5, r13, v0, v1, v2, v3, v16
{
    p1 = cmp.eq(r15, #8)
    if (!p1.new) jump:t .Lfntu_hash
    r5 = add(r5, #512)
}
{
    r9 = ##0x00800080
}
{
    v16 = vsplat(r9)
}
    Q4_FNT_OR_HIBITS_4STEPS r5, r13, v0, v1, v2, v3, v16
.Lfntu_hash:
    Q4_FNT_I8_QUAD_UNPACK v0, v1, v2, v3
{
    r17 = add(r17, #32)
}:endloop0
.Lfntu_done:
{
    r17:16 = memd(r29+#0)
}
{
    dealloc_return
}
    .size q4_hvx_unpack_trellis32_fnti8_half_s8_v81, .-q4_hvx_unpack_trellis32_fnti8_half_s8_v81


/* ===========================================================================
 * Arm 9: Shared-decode FNT-i8 unpacked tile dot (2.00 pkt/128w per token!)
 *   void q4_hvx_dot_fnt_unpacked_tile_v81(const int8_t *unp_h0_8k_128b,
 *                                         const int8_t *unp_h1_8k_128b,
 *                                         const uint8_t *sc_ptr_64b,
 *                                         const uint32_t *x_pack_128,
 *                                         float dx_inv_sh,
 *                                         float *out_32f_acc);
 *   Eliminates redundant trellis hashing on nt=2..15 (pp=128/512, MTP, DFlash2)!
 *   0-ULP bit-exact match to q4_hvx_gemv_trellis32_fnti8_v81, 0 stack, 0 spills.
 * =========================================================================== */
    .p2align 5
    .globl q4_hvx_dot_fnt_unpacked_tile_v81
    .type  q4_hvx_dot_fnt_unpacked_tile_v81, @function
q4_hvx_dot_fnt_unpacked_tile_v81:
{
    v22 = vxor(v22, v22)
    v23 = vxor(v23, v23)
    r7 = add(r3, #256)              /* x_pack1 (h=1) */
    r6 = #-4
}
    /* C1: 100% MPY-saturated 2-packet software-pipelined loop0 (1.00 pkt/vrmpy, 0 OOB reads!) */
{
    v0 = vmem(r0++#1)               /* h0[0] */
    r10 = memw(r3++#4)              /* x0_h0[0] */
}
{
    v1 = vmem(r1++#1)               /* h1[0] */
    r11 = memw(r7++#4)              /* x0_h1[0] */
    v14 = vsplat(r10)
    loop0(.Lfnt_udot_loop, #63)
}
    .falign
.Lfnt_udot_loop:
{
    v22.w += vrmpy(v0.b, v14.b)
    v0 = vmem(r0++#1)
    r10 = memw(r3++#4)
    v15 = vsplat(r11)
}
{
    v23.w += vrmpy(v1.b, v15.b)
    v1 = vmem(r1++#1)
    r11 = memw(r7++#4)
    v14 = vsplat(r10)
}:endloop0
{
    v22.w += vrmpy(v0.b, v14.b)
    v15 = vsplat(r11)
}
{
    v23.w += vrmpy(v1.b, v15.b)
    r10 = add(r2, #-64)             /* strictly in-bounds: upper 64B = sc[0..31] fp16 */
}
{
    v2 = vmemu(r10+#0)
}
{
    v9:8.uw = vzxt(v2.uh)
    r8 = ##0x00008000
}
{
    v11:10 = vshuff(v9, v8, r6)     /* v11 = sc[0..31] u32 */
    v12 = vsplat(r8)
    r9 = ##0x00007FFF
}
{
    v13 = vsplat(r9)
    r10 = ##0x00000400
}
{
    v14 = vsplat(r10)
    r11 = ##0x0001C000
}
{
    v15 = vsplat(r11)
    r12 = ##0x3F000000
}
{
    v16 = vsplat(r12)
    r13 = ##0x4B400000
}
{
    v17 = vsplat(r13)
    v24 = vsplat(r4)                /* dx_inv_sh */
    r8 = #16
    r9 = #13
}
{
    v0 = vand(v11, v12)
    v1 = vand(v11, v13)
    v22.w = vadd(v22.w, v17.w)
    v23.w = vadd(v23.w, v17.w)
}
{
    q0 = vcmp.gt(v14.w, v1.w)
    v0.w = vasl(v0.w, r8)
    v5.w = vadd(v1.w, v15.w)
    v7 = vor(v1, v16)
}
{
    v5.w = vasl(v5.w, r9)
    v7.qf32 = vsub(v7.sf, v16.sf)
}
{
    v22.qf32 = vsub(v22.sf, v17.sf)
    v23.qf32 = vsub(v23.sf, v17.sf)
}
{
    v7.sf = v7.qf32
    v22.sf = v22.qf32
}
{
    v10 = vmux(q0, v7, v5)
    v23.sf = v23.qf32
}
{
    v10 = vor(v10, v0)
    v22.qf32 = vadd(v22.sf, v23.sf)
}
{
    v22.sf = v22.qf32
    v10.qf32 = vmpy(v10.sf, v24.sf)
}
{
    v10.sf = v10.qf32
    v3 = vmemu(r5+#0)
}
{
    v22.qf32 = vmpy(v22.sf, v10.sf)
}
{
    v22.sf = v22.qf32
}
{
    v3.qf32 = vadd(v3.sf, v22.sf)
}
{
    v3.sf = v3.qf32
}
{
    vmemu(r5+#0) = v3
    jumpr r31
}
    .size q4_hvx_dot_fnt_unpacked_tile_v81, .-q4_hvx_dot_fnt_unpacked_tile_v81

/* ===========================================================================
 * ROADMAP C1/B1: 4-token lockstep 100% MPY-saturated TRELLIS32 FNT-i8 unpacked
 * tile dot (4x less VTCM weight reads & 4x less FP16 scale decode on B=4..32!)
 *   void q4_hvx_dot_fnt_unpacked_tile_m4_v81(const int8_t *unp_h0_8k_128b,
 *                                            const int8_t *unp_h1_8k_128b,
 *                                            const uint8_t *sc_ptr_64b,
 *                                            const uint32_t *const xp4[4],
 *                                            const float dx4[4],
 *                                            float *const y4[4]);
 *   8 vrmpyacc in 8 packets/iter = 100.0% MPY ceiling, 0 B frame, 0 spills,
 *   0 NG-ISA-01, --strict-qf32-phi PASS, 0-ULP bit-exact vs 1T kernel!
 * =========================================================================== */
    .p2align 5
    .globl q4_hvx_dot_fnt_unpacked_tile_m4_v81
    .type  q4_hvx_dot_fnt_unpacked_tile_m4_v81, @function
q4_hvx_dot_fnt_unpacked_tile_m4_v81:
{
    r8  = memw(r3+#0)               /* xp[0] */
    r9  = memw(r3+#4)               /* xp[1] */
    v20 = vxor(v20, v20)            /* tok0 h0 */
    v21 = vxor(v21, v21)            /* tok1 h0 */
}
{
    r10 = memw(r3+#8)               /* xp[2] */
    r11 = memw(r3+#12)              /* xp[3] */
    v22 = vxor(v22, v22)            /* tok2 h0 */
    v23 = vxor(v23, v23)            /* tok3 h0 */
}
{
    v24 = vxor(v24, v24)            /* tok0 h1 */
    v25 = vxor(v25, v25)            /* tok1 h1 */
    v26 = vxor(v26, v26)            /* tok2 h1 */
    v27 = vxor(v27, v27)            /* tok3 h1 */
}
    /* Prologue: prime iter 0 (h0[0], x0_h0[0], x1_h0[0], x2_h0[0]) */
{
    v0  = vmem(r0++#1)              /* unp_h0[0] */
    r12 = memw(r8++#4)              /* x0_h0[0] */
}
{
    v12 = vsplat(r12)               /* splat(x0_h0[0]) */
    r13 = memw(r9++#4)              /* x1_h0[0] */
    r14 = memw(r10++#4)             /* x2_h0[0] */
    loop0(.Lfnt_m4_loop, #63)
}
    .falign
.Lfnt_m4_loop:
{
    v20.w += vrmpy(v0.b, v12.b)     /* tok0 h0[k] */
    v13 = vsplat(r13)               /* x1_h0[k] */
    r15 = memw(r11++#4)             /* x3_h0[k] */
    r6  = memw(r8+#252)             /* x0_h1[k] (r8 already +4!) */
}
{
    v21.w += vrmpy(v0.b, v13.b)     /* tok1 h0[k] */
    v14 = vsplat(r14)               /* x2_h0[k] */
    r7  = memw(r9+#252)             /* x1_h1[k] */
    r12 = memw(r10+#252)            /* x2_h1[k] */
}
{
    v22.w += vrmpy(v0.b, v14.b)     /* tok2 h0[k] */
    v15 = vsplat(r15)               /* x3_h0[k] */
    v1  = vmem(r1++#1)              /* unp_h1[k] */
    r13 = memw(r11+#252)            /* x3_h1[k] */
}
{
    v23.w += vrmpy(v0.b, v15.b)     /* tok3 h0[k] */
    v12 = vsplat(r6)                /* x0_h1[k] */
    v0  = vmem(r0++#1)              /* unp_h0[k+1] */
    r6  = memw(r8++#4)              /* x0_h0[k+1] */
}
{
    v24.w += vrmpy(v1.b, v12.b)     /* tok0 h1[k] */
    v13 = vsplat(r7)                /* x1_h1[k] */
    r7  = memw(r9++#4)              /* x1_h0[k+1] */
    r14 = memw(r10++#4)             /* x2_h0[k+1] */
}
{
    v25.w += vrmpy(v1.b, v13.b)     /* tok1 h1[k] */
    v14 = vsplat(r12)               /* x2_h1[k] */
}
{
    v26.w += vrmpy(v1.b, v14.b)     /* tok2 h1[k] */
    v15 = vsplat(r13)               /* x3_h1[k] */
    r13 = r7                        /* x1_h0[k+1] -> r13 */
}
{
    v27.w += vrmpy(v1.b, v15.b)     /* tok3 h1[k] */
    v12 = vsplat(r6)                /* x0_h0[k+1] */
}:endloop0
    /* Epilogue iter 63 (0 OOB reads!) */
{
    v20.w += vrmpy(v0.b, v12.b)
    v13 = vsplat(r13)
    r15 = memw(r11++#4)
    r6  = memw(r8+#252)
}
{
    v21.w += vrmpy(v0.b, v13.b)
    v14 = vsplat(r14)
    r7  = memw(r9+#252)
    r12 = memw(r10+#252)
}
{
    v22.w += vrmpy(v0.b, v14.b)
    v15 = vsplat(r15)
    v1  = vmem(r1++#1)
    r13 = memw(r11+#252)
}
{
    v23.w += vrmpy(v0.b, v15.b)
    v12 = vsplat(r6)
    r10 = add(r2, #-64)             /* strictly in-bounds: upper 64B = sc[0..31] fp16 */
}
{
    v24.w += vrmpy(v1.b, v12.b)
    v13 = vsplat(r7)
}
{
    v25.w += vrmpy(v1.b, v13.b)
    v14 = vsplat(r12)
    r6  = #-4
}
{
    v26.w += vrmpy(v1.b, v14.b)
    v15 = vsplat(r13)
}
{
    v27.w += vrmpy(v1.b, v15.b)
    v2 = vmemu(r10+#0)              /* load 32 FP16 scales ONCE for all 4 tokens! */
}
    /* Shared 0-ULP non-FTZ FP16 scale decode -> v10 (done ONCE for all 4 tokens!) */
{
    v9:8.uw = vzxt(v2.uh)
    r8 = ##0x00008000
}
{
    v11:10 = vshuff(v9, v8, r6)     /* v11 = sc[0..31] u32 */
    v12 = vsplat(r8)
    r9 = ##0x00007FFF
}
{
    v13 = vsplat(r9)
    r10 = ##0x00000400
}
{
    v14 = vsplat(r10)
    r11 = ##0x0001C000
}
{
    v15 = vsplat(r11)
    r12 = ##0x3F000000
}
{
    v16 = vsplat(r12)
    r13 = ##0x4B400000
}
{
    v17 = vsplat(r13)
    r8 = #16
    r9 = #13
}
{
    v0 = vand(v11, v12)
    v1 = vand(v11, v13)
}
{
    q0 = vcmp.gt(v14.w, v1.w)
    v0.w = vasl(v0.w, r8)
    v5.w = vadd(v1.w, v15.w)
    v7 = vor(v1, v16)
}
{
    v5.w = vasl(v5.w, r9)
    v7.qf32 = vsub(v7.sf, v16.sf)
}
{
    v7.sf = v7.qf32
}
{
    v10 = vmux(q0, v7, v5)
}
{
    v10 = vor(v10, v0)              /* v10 = 32 decoded FP32 scales! */
}
    /* Accumulate all 4 tokens onto y4[0..3] using shared v10 & v17 (0x4B400000)! */
.macro FNT_M4_ACC_TOK vh0, vh1, off_b
{
    r6 = memw(r4+#\off_b)           /* dx4[t] */
    r7 = memw(r5+#\off_b)           /* y4[t] */
    \vh0\().w = vadd(\vh0\().w, v17.w)
    \vh1\().w = vadd(\vh1\().w, v17.w)
}
{
    v28 = vsplat(r6)
    \vh0\().qf32 = vsub(\vh0\().sf, v17.sf)
    \vh1\().qf32 = vsub(\vh1\().sf, v17.sf)
}
{
    \vh0\().sf = \vh0\().qf32
    v29.qf32 = vmpy(v10.sf, v28.sf) /* sc * dx[t] */
}
{
    \vh1\().sf = \vh1\().qf32
    v29.sf = v29.qf32
}
{
    \vh0\().qf32 = vadd(\vh0\().sf, \vh1\().sf)
    v3 = vmemu(r7+#0)
}
{
    \vh0\().sf = \vh0\().qf32
}
{
    \vh0\().qf32 = vmpy(\vh0\().sf, v29.sf)
}
{
    \vh0\().sf = \vh0\().qf32
}
{
    v3.qf32 = vadd(v3.sf, \vh0\().sf)
}
{
    v3.sf = v3.qf32
}
{
    vmemu(r7+#0) = v3
}
.endm
    FNT_M4_ACC_TOK v20, v24, 0
    FNT_M4_ACC_TOK v21, v25, 4
    FNT_M4_ACC_TOK v22, v26, 8
    FNT_M4_ACC_TOK v23, v27, 12
{
    jumpr r31
}
    .size q4_hvx_dot_fnt_unpacked_tile_m4_v81, .-q4_hvx_dot_fnt_unpacked_tile_m4_v81


/* ===========================================================================
 * Arm 9: Fused 32-row TILE32 Q8_G64 K=512 full-tile GEMV (shared w_down + Q8 outliers!)
 *   void q4_hvx_gemv_t32_q8_k512_32rows_v81(const int8_t *tile_q0_128b,
 *                                           const uint16_t *tile_sr0_128b,
 *                                           const int8_t *xq_512_128b,
 *                                           const float *xd_8,
 *                                           float inv_sh,
 *                                           float *out_32f);
 *   Eliminates 100% of scalar VTCM memuh loads on shared w_down [2048x512] Q8_G64
 *   (31.5M serialized scalar-VTCM stalls -> 0! Same design that sped hc up 5.00x!).
 *   NG-ISA-11 safe, 0-ULP non-FTZ FP16 scales, zero inner spills.
 * =========================================================================== */
.macro Q4_K512_4ROWS_CONTIG vdst
{
    v0 = vmem(r0+#0)                /* row 0, seg[0..127] */
}
{
    v1 = vmem(r0+#4)                /* row 1, seg[0..127] */
    v8.w = vrmpy(v0.b, v28.b)
}
{
    v2 = vmem(r0+#1)                /* row 0, seg[128..255] */
    v9.w = vrmpy(v1.b, v28.b)
}
{
    v3 = vmem(r0+#5)                /* row 1, seg[128..255] */
    r0 = add(r0, #1024)             /* advance to row 2 (keeps imm in [-8..+7]!) */
    v13:12 = vdeal(v9, v8, r6)
}
{
    v0 = vmem(r0+#0)                /* row 2, seg[0..127] */
    v12.w = vadd(v12.w, v13.w)      /* r0,r1 g01 */
    v8.w = vrmpy(v2.b, v29.b)       /* row 0 g23 */
}
{
    v1 = vmem(r0+#4)                /* row 3, seg[0..127] */
    v9.w = vrmpy(v3.b, v29.b)       /* row 1 g23 */
}
{
    v10.w = vrmpy(v0.b, v28.b)      /* row 2 g01 */
    v15:14 = vdeal(v9, v8, r6)
}
{
    v11.w = vrmpy(v1.b, v28.b)      /* row 3 g01 */
    v14.w = vadd(v14.w, v15.w)      /* r0,r1 g23 (saved in v17 below) */
    v2 = vmem(r0+#1)                /* row 2, seg[128..255] */
}
{
    v17 = v14
    v15:14 = vdeal(v11, v10, r6)
    v3 = vmem(r0+#5)                /* row 3, seg[128..255] */
    r0 = add(r0, #1024)             /* advance to next 4 rows (+2048 total) */
}
{
    v14.w = vadd(v14.w, v15.w)      /* r2,r3 g01 */
    v10.w = vrmpy(v2.b, v29.b)      /* row 2 g23 */
}
{
    v13:12 = vdeal(v14, v12, r6)
    v11.w = vrmpy(v3.b, v29.b)      /* row 3 g23 */
}
{
    v16.w = vadd(v12.w, v13.w)      /* r0..3 g01 (4 lanes/grp) */
    v15:14 = vdeal(v11, v10, r6)
}
{
    v14.w = vadd(v14.w, v15.w)      /* r2,r3 g23 */
}
{
    v13:12 = vdeal(v14, v17, r6)
}
{
    v17.w = vadd(v12.w, v13.w)      /* r0..3 g23 (4 lanes/grp) */
}
{
    v13:12 = vdeal(v17, v16, r6)
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v13:12 = vdeal(v12, v12, r6)
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v13 = vror(v12, r15)            /* r15=#32 */
}
{
    v15:14 = vshuff(v13, v12, r7)   /* r7=#-8 */
}
{
    \vdst = v14
}
.endm

    .p2align 5
    .globl q4_hvx_gemv_t32_q8_k512_32rows_v81
    .type  q4_hvx_gemv_t32_q8_k512_32rows_v81, @function
q4_hvx_gemv_t32_q8_k512_32rows_v81:
{
    allocframe(#16)
}
{
    memd(r29+#0) = r17:16
    r16 = r4                        /* inv_sh */
    r17 = r3                        /* xd_8 */
}
    /* ---- Pass A: cols 0..255 (groups 0..3) ---- */
{
    v28 = vmem(r2+#0)               /* xq[0..127] */
    r8 = memw(r17+#0)               /* xd[0] */
}
{
    v29 = vmem(r2+#1)               /* xq[128..255] */
    r9 = memw(r17+#4)               /* xd[1] */
}
{
    r10 = memw(r17+#8)              /* xd[2] */
    r11 = memw(r17+#12)             /* xd[3] */
}
{
    v0 = vsplat(r8)
    v1 = vsplat(r9)
    r6 = #-4
    r7 = #-8
}
{
    v2 = vsplat(r10)
    v3 = vsplat(r11)
    r15 = #32
    r4 = #64                        /* valign requires Rt in r0..r7 */
}
{
    v5:4 = vshuff(v1, v0, r6)
    v0 = vsplat(r16)                /* inv_sh */
}
{
    v7:6 = vshuff(v3, v2, r6)
}
{
    v31:30 = vshuff(v6, v4, r7)     /* [xd0, xd1, xd2, xd3] x 8 */
}
{
    v30.qf32 = vmpy(v30.sf, v0.sf)
}
{
    v30.sf = v30.qf32
}
    /* Rows 0..15 lo */
    Q4_K512_4ROWS_CONTIG v18
    Q4_K512_4ROWS_CONTIG v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_K512_4ROWS_CONTIG v18
    Q4_K512_4ROWS_CONTIG v19
{
    v18 = vror(v18, r4)
    v0 = vmem(r1+#0)                /* sr rows 0..7 (8 fp16 each) */
}
{
    v21 = valign(v19, v18, r4)
    v1 = vmem(r1+#1)                /* sr rows 8..15 */
}
{
    v3:2 = vdeal(v1, v0, r7)        /* v2=sr_lo[0..15], v3=sr_hi[0..15] */
}
{
    v24 = v3                        /* save sr_hi[0..15] across Pass A */
}
    Q4_K256_SCALE_REDUCE16 v22
    /* Rows 16..31 lo */
    Q4_K512_4ROWS_CONTIG v18
    Q4_K512_4ROWS_CONTIG v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_K512_4ROWS_CONTIG v18
    Q4_K512_4ROWS_CONTIG v19
{
    v18 = vror(v18, r4)
    v0 = vmem(r1+#2)                /* sr rows 16..23 */
}
{
    v21 = valign(v19, v18, r4)
    v1 = vmem(r1+#3)                /* sr rows 24..31 */
}
{
    v3:2 = vdeal(v1, v0, r7)        /* v2=sr_lo[16..31], v3=sr_hi[16..31] */
}
{
    v25 = v3                        /* save sr_hi[16..31] across Pass A */
}
    Q4_K256_SCALE_REDUCE16 v23
{
    v13:12 = vdeal(v23, v22, r6)
    r0 = add(r0, ##-16128)          /* reset to tile_q0 + 256 (cols 256..511!) */
}
{
    v26.qf32 = vadd(v12.sf, v13.sf)
}
{
    v26.sf = v26.qf32               /* rows 0..31 partial sum (cols 0..255) */
}
    /* ---- Pass B: cols 256..511 (groups 4..7) ---- */
{
    v28 = vmem(r2+#2)               /* xq[256..383] */
    r8 = memw(r17+#16)              /* xd[4] */
}
{
    v29 = vmem(r2+#3)               /* xq[384..511] */
    r9 = memw(r17+#20)              /* xd[5] */
}
{
    r10 = memw(r17+#24)             /* xd[6] */
    r11 = memw(r17+#28)             /* xd[7] */
}
{
    v0 = vsplat(r8)
    v1 = vsplat(r9)
}
{
    v2 = vsplat(r10)
    v3 = vsplat(r11)
}
{
    v5:4 = vshuff(v1, v0, r6)
    v0 = vsplat(r16)                /* inv_sh */
}
{
    v7:6 = vshuff(v3, v2, r6)
}
{
    v31:30 = vshuff(v6, v4, r7)     /* [xd4, xd5, xd6, xd7] x 8 */
}
{
    v30.qf32 = vmpy(v30.sf, v0.sf)
}
{
    v30.sf = v30.qf32
}
    /* Rows 0..15 hi */
    Q4_K512_4ROWS_CONTIG v18
    Q4_K512_4ROWS_CONTIG v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_K512_4ROWS_CONTIG v18
    Q4_K512_4ROWS_CONTIG v19
{
    v18 = vror(v18, r4)
    v2 = v24                        /* cached sr_hi[0..15] (0 reload!) */
}
{
    v21 = valign(v19, v18, r4)
}
    Q4_K256_SCALE_REDUCE16 v22
    /* Rows 16..31 hi */
    Q4_K512_4ROWS_CONTIG v18
    Q4_K512_4ROWS_CONTIG v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_K512_4ROWS_CONTIG v18
    Q4_K512_4ROWS_CONTIG v19
{
    v18 = vror(v18, r4)
    v2 = v25                        /* cached sr_hi[16..31] (0 reload!) */
}
{
    v21 = valign(v19, v18, r4)
}
    Q4_K256_SCALE_REDUCE16 v23
{
    v13:12 = vdeal(v23, v22, r6)
}
{
    v0.qf32 = vadd(v12.sf, v13.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v0.sf, v26.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmemu(r5+#0) = v0
}
{
    r17:16 = memd(r29+#0)
}
{
    dealloc_return
}
    .size q4_hvx_gemv_t32_q8_k512_32rows_v81, .-q4_hvx_gemv_t32_q8_k512_32rows_v81



/* ===========================================================================
 * C1: Lockstep K=2 (2rows x 2toks) & K=4 (2rows x 4toks) TILE32 Dense Trunk
 *     Kernels for Q8_G64, W4_G64, and W6_G64 (0 inner spills, 0 vextract).
 *
 * Output layout: token-major 4-row `dots4[t * 4 * ng + r * ng]` so callers run
 * `2rows_k{2,4}` twice for `(r0, r1)` and `(r2, r3)` and feed each token directly
 * into existing `q4_hvx_scale_dot_g64_k2048_4rows_v81` (0-ULP bit-exact!).
 *   - row_off = nb2k << 7 (nb2k * 128 B)
 *   - tok_off = nb2k << 9 (4 * nb2k * 128 B)
 * Exploits Hexagon v81 dual-issue 2x vrmpy(V, V) + 4-wide packets.
 * =========================================================================== */

/* --- K=2 core: 2 rows (w0, w1) x 2 tokens (v4, v5) -> 4-stream vdeal dst_v --- */
.macro Q4_2R2T_DOT128_S8 w0, w1, dst_v
{
    v8.w  = vrmpy(\w0\().b, v4.b)
    v9.w  = vrmpy(\w0\().b, v5.b)
}
{
    v10.w = vrmpy(\w1\().b, v4.b)
    v11.w = vrmpy(\w1\().b, v5.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
}
{
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    \dst_v\().w = vadd(v12.w, v13.w)
}
.endm

.macro Q4_2R2T_DOT128_U8 w0, w1, dst_v
{
    v8.w  = vrmpy(\w0\().ub, v4.b)
    v9.w  = vrmpy(\w0\().ub, v5.b)
}
{
    v10.w = vrmpy(\w1\().ub, v4.b)
    v11.w = vrmpy(\w1\().ub, v5.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
}
{
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    \dst_v\().w = vadd(v12.w, v13.w)
}
.endm

/* --- Q8 2rows x 2toks (0 B frame, 0 spills, pipelined 6 pkts/128w!) --- */
.macro Q4_Q8_2R2T_VEC128 dst_v, do_ld
{
    v8.w  = vrmpy(v0.b, v4.b)
    v9.w  = vrmpy(v0.b, v5.b)
.if \do_ld
    v0 = vmem(r0++#1)              /* next w_r0 (reads old v0 for vrmpy!) */
.endif
}
{
    v10.w = vrmpy(v1.b, v4.b)
    v11.w = vrmpy(v1.b, v5.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
.if \do_ld
    v1 = vmem(r8++#1)              /* next w_r1 */
.endif
}
{
    v14.w = vadd(v14.w, v15.w)
.if \do_ld
    v4 = vmem(r2++#1)              /* next x_t0 */
.endif
}
{
    v13:12 = vdeal(v14, v12, r6)
.if \do_ld
    v5 = vmem(r9++#1)              /* next x_t1 */
.endif
}
{
    \dst_v\().w = vadd(v12.w, v13.w)
}
.endm

.macro Q4_Q8_2R2T_512 dst_v, ld_last
    Q4_Q8_2R2T_VEC128 v16, 1
    Q4_Q8_2R2T_VEC128 v17, 1
{
    v13:12 = vdeal(v17, v16, r6)
}
{
    v16.w = vadd(v12.w, v13.w)
}
    Q4_Q8_2R2T_VEC128 v18, 1
    Q4_Q8_2R2T_VEC128 v19, \ld_last
{
    v13:12 = vdeal(v19, v18, r6)
}
{
    v18.w = vadd(v12.w, v13.w)
}
{
    v13:12 = vdeal(v18, v16, r6)
}
{
    \dst_v\().w = vadd(v12.w, v13.w)
}
.endm

/* void q4_hvx_dot_t32_q8_2048_2rows_k2_v81(const int8_t *qr0, uint32_t row_stride,
 *                                          const int8_t *xq0, uint32_t xq_stride,
 *                                          uint32_t nb2k, int32_t *out_base); */
    .p2align 5
    .globl q4_hvx_dot_t32_q8_2048_2rows_k2_v81
    .type  q4_hvx_dot_t32_q8_2048_2rows_k2_v81, @function
q4_hvx_dot_t32_q8_2048_2rows_k2_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    r8 = add(r0, r1)               /* qr1 */
    r9 = add(r2, r3)               /* xq_t1 */
}
{
    r14 = asl(r4, #7)              /* row_off = nb2k * 128 B */
    r15 = asl(r4, #9)              /* tok_off = 4 * nb2k * 128 B */
    r6 = #-4
    r7 = #-8
}
{
    r10 = r5                       /* out r0_t0 */
    r11 = add(r5, r14)             /* out r1_t0 */
    r12 = add(r5, r15)             /* out r0_t1 */
}
{
    r13 = add(r12, r14)            /* out r1_t1 */
    loop0(.Lq8_2r2t_loop, r4)
}
    .falign
.Lq8_2r2t_loop:
{ v4 = vmem(r2++#1) }
{ v5 = vmem(r9++#1) }
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r8++#1) }
    Q4_Q8_2R2T_512 v20, 1
    Q4_Q8_2R2T_512 v21, 1
    Q4_Q8_2R2T_512 v22, 1
    Q4_Q8_2R2T_512 v23, 0
{
    v1:0 = vdeal(v21, v20, r7)
}
{
    v3:2 = vdeal(v23, v22, r7)
}
{
    v5:4 = vdeal(v2, v0, r7)       /* v4=r0_t0, v5=r1_t0 */
}
{
    v7:6 = vdeal(v3, v1, r7)       /* v6=r0_t1, v7=r1_t1 */
    vmem(r10++#1) = v4
}
{
    vmem(r12++#1) = v6
}
{
    vmem(r11++#1) = v5
}
{
    vmem(r13++#1) = v7
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_q8_2048_2rows_k2_v81, .-q4_hvx_dot_t32_q8_2048_2rows_k2_v81

/* --- W4 2rows x 2toks (0 B frame, 0 spills, v26=0x0F, r15=#4) --- */
.macro Q4_W4_2R2T_256 dst_v
{
    v0 = vmem(r0++#1)              /* r0 packed lo/hi nibbles */
}
{
    v1 = vmem(r8++#1)              /* r1 packed lo/hi nibbles */
    v2 = vand(v0, v26)             /* r0 lo */
}
{
    v4 = vmem(r2++#1)              /* x_t0 lo128 */
    v3 = vand(v1, v26)             /* r1 lo */
    v0.uh = vlsr(v0.uh, r15)       /* r0 hi >> 4 */
}
{
    v5 = vmem(r9++#1)              /* x_t1 lo128 */
    v1.uh = vlsr(v1.uh, r15)       /* r1 hi >> 4 */
}
{
    v8.w  = vrmpy(v2.ub, v4.b)
    v9.w  = vrmpy(v2.ub, v5.b)
    v0 = vand(v0, v26)             /* r0 hi */
    v1 = vand(v1, v26)             /* r1 hi */
}
{
    v10.w = vrmpy(v3.ub, v4.b)
    v11.w = vrmpy(v3.ub, v5.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
    v4 = vmem(r2++#1)              /* x_t0 hi128 */
}
{
    v14.w = vadd(v14.w, v15.w)
    v5 = vmem(r9++#1)              /* x_t1 hi128 */
}
{
    v13:12 = vdeal(v14, v12, r6)
    v8.w  = vrmpy(v0.ub, v4.b)
    v9.w  = vrmpy(v0.ub, v5.b)
}
{
    v16.w = vadd(v12.w, v13.w)     /* lo128: g0,g1 */
    v10.w = vrmpy(v1.ub, v4.b)
    v11.w = vrmpy(v1.ub, v5.b)
}
{
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
}
{
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    v17.w = vadd(v12.w, v13.w)     /* hi128: g2,g3 */
}
{
    v13:12 = vdeal(v17, v16, r6)
}
{
    \dst_v\().w = vadd(v12.w, v13.w)
}
.endm

.macro Q4_W4_2R2T_512 dst_v
    Q4_W4_2R2T_256 v18
    Q4_W4_2R2T_256 v19
{
    v13:12 = vdeal(v19, v18, r6)
}
{
    \dst_v\().w = vadd(v12.w, v13.w)
}
.endm

/* void q4_hvx_dot_t32_w4_2048_2rows_k2_v81(const uint8_t *qr0, uint32_t row_stride,
 *                                          const int8_t *xq0, uint32_t xq_stride,
 *                                          uint32_t nb2k, int32_t *out_base); */
    .p2align 5
    .globl q4_hvx_dot_t32_w4_2048_2rows_k2_v81
    .type  q4_hvx_dot_t32_w4_2048_2rows_k2_v81, @function
q4_hvx_dot_t32_w4_2048_2rows_k2_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    r8 = add(r0, r1)               /* qr1 */
    r9 = add(r2, r3)               /* xq_t1 */
}
{
    r14 = asl(r4, #7)              /* row_off */
    r15 = asl(r4, #9)              /* tok_off */
    r6 = #-4
    r7 = #-8
}
{
    r10 = r5                       /* out r0_t0 */
    r11 = add(r5, r14)             /* out r1_t0 */
    r12 = add(r5, r15)             /* out r0_t1 */
}
{
    r13 = add(r12, r14)            /* out r1_t1 */
    r15 = ##0x0F0F0F0F
}
{
    v26 = vsplat(r15)
    r15 = #4
    loop0(.Lw4_2r2t_loop, r4)
}
    .falign
.Lw4_2r2t_loop:
    Q4_W4_2R2T_512 v20
    Q4_W4_2R2T_512 v21
    Q4_W4_2R2T_512 v22
    Q4_W4_2R2T_512 v23
{
    v1:0 = vdeal(v21, v20, r7)
}
{
    v3:2 = vdeal(v23, v22, r7)
}
{
    v5:4 = vdeal(v2, v0, r7)       /* v4=r0_t0, v5=r1_t0 */
}
{
    v7:6 = vdeal(v3, v1, r7)       /* v6=r0_t1, v7=r1_t1 */
    vmem(r10++#1) = v4
}
{
    vmem(r12++#1) = v6
}
{
    vmem(r11++#1) = v5
}
{
    vmem(r13++#1) = v7
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_w4_2048_2rows_k2_v81, .-q4_hvx_dot_t32_w4_2048_2rows_k2_v81

/* --- W6 2rows x 2toks (0 B frame, 0 spills, v26=0x0F, v27=0x30, r14=#4, r3=#2) --- */
.macro Q4_W6_2R2T_512 dst_v
{
    v28 = vmem(r1++#1)             /* r0 hi2 */
}
{
    v29 = vmem(r9++#1)             /* r1 hi2 */
}
    /* --- seg 0 & seg 1 (lo4_a) --- */
{
    v0 = vmem(r0++#1)              /* r0 lo4_a */
    v6.h = vasl(v28.h, r14)        /* r0 seg0 hi << 4 */
    v7.h = vasl(v29.h, r14)        /* r1 seg0 hi << 4 */
}
{
    v1 = vmem(r8++#1)              /* r1 lo4_a */
    v2 = vand(v0, v26)             /* r0 seg0 lo */
    v6 = vand(v6, v27)
    v7 = vand(v7, v27)
}
{
    v4 = vmem(r2++#1)              /* x_t0 seg0 */
    v3 = vand(v1, v26)             /* r1 seg0 lo */
    v2 = vor(v2, v6)               /* r0 seg0 */
}
{
    v5 = vmem(r10++#1)             /* x_t1 seg0 */
    v3 = vor(v3, v7)               /* r1 seg0 */
    v0.uh = vlsr(v0.uh, r14)       /* r0 seg1 lo >> 4 */
    v1.uh = vlsr(v1.uh, r14)       /* r1 seg1 lo >> 4 */
}
{
    v8.w  = vrmpy(v2.ub, v4.b)
    v9.w  = vrmpy(v2.ub, v5.b)
    v6.h = vasl(v28.h, r3)         /* r0 seg1 hi << 2 */
    v7.h = vasl(v29.h, r3)         /* r1 seg1 hi << 2 */
}
{
    v10.w = vrmpy(v3.ub, v4.b)
    v11.w = vrmpy(v3.ub, v5.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
    v4 = vmem(r2++#1)              /* x_t0 seg1 */
}
{
    v14.w = vadd(v14.w, v15.w)
    v0 = vand(v0, v26)
    v1 = vand(v1, v26)
    v5 = vmem(r10++#1)             /* x_t1 seg1 */
}
{
    v13:12 = vdeal(v14, v12, r6)
    v6 = vand(v6, v27)
    v7 = vand(v7, v27)
}
{
    v16.w = vadd(v12.w, v13.w)     /* seg0: g0,g1 */
    v2 = vor(v0, v6)               /* r0 seg1 */
    v3 = vor(v1, v7)               /* r1 seg1 */
}
{
    v8.w  = vrmpy(v2.ub, v4.b)
    v9.w  = vrmpy(v2.ub, v5.b)
    v0 = vmem(r0++#1)              /* r0 lo4_b */
}
{
    v10.w = vrmpy(v3.ub, v4.b)
    v11.w = vrmpy(v3.ub, v5.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
    v1 = vmem(r8++#1)              /* r1 lo4_b */
}
{
    v14.w = vadd(v14.w, v15.w)
    v2 = vand(v0, v26)             /* r0 seg2 lo */
    v6 = vand(v28, v27)            /* r0 seg2 hi */
    v4 = vmem(r2++#1)              /* x_t0 seg2 */
}
{
    v13:12 = vdeal(v14, v12, r6)
    v3 = vand(v1, v26)             /* r1 seg2 lo */
    v7 = vand(v29, v27)            /* r1 seg2 hi */
}
{
    v17.w = vadd(v12.w, v13.w)     /* seg1: g2,g3 */
    v2 = vor(v2, v6)               /* r0 seg2 */
    v3 = vor(v3, v7)               /* r1 seg2 */
    v5 = vmem(r10++#1)             /* x_t1 seg2 */
}
{
    v13:12 = vdeal(v17, v16, r6)
    v8.w  = vrmpy(v2.ub, v4.b)
    v9.w  = vrmpy(v2.ub, v5.b)
}
{
    v18.w = vadd(v12.w, v13.w)     /* g0..g3 (2 lanes/grp) */
    v0.uh = vlsr(v0.uh, r14)       /* r0 seg3 lo >> 4 */
    v1.uh = vlsr(v1.uh, r14)       /* r1 seg3 lo >> 4 */
}
{
    v10.w = vrmpy(v3.ub, v4.b)
    v11.w = vrmpy(v3.ub, v5.b)
    v28.uh = vlsr(v28.uh, r3)      /* r0 seg3 hi >> 2 */
    v29.uh = vlsr(v29.uh, r3)      /* r1 seg3 hi >> 2 */
}
{
    v13:12 = vdeal(v9, v8, r6)
    v0 = vand(v0, v26)
    v1 = vand(v1, v26)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
    v4 = vmem(r2++#1)              /* x_t0 seg3 */
}
{
    v14.w = vadd(v14.w, v15.w)
    v28 = vand(v28, v27)
    v29 = vand(v29, v27)
    v5 = vmem(r10++#1)             /* x_t1 seg3 */
}
{
    v13:12 = vdeal(v14, v12, r6)
    v2 = vor(v0, v28)              /* r0 seg3 */
    v3 = vor(v1, v29)              /* r1 seg3 */
}
{
    v16.w = vadd(v12.w, v13.w)     /* seg2: g4,g5 */
    v8.w  = vrmpy(v2.ub, v4.b)
    v9.w  = vrmpy(v2.ub, v5.b)
}
{
    v10.w = vrmpy(v3.ub, v4.b)
    v11.w = vrmpy(v3.ub, v5.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
}
{
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    v17.w = vadd(v12.w, v13.w)     /* seg3: g6,g7 */
}
{
    v13:12 = vdeal(v17, v16, r6)
}
{
    v19.w = vadd(v12.w, v13.w)     /* g4..g7 */
}
{
    v13:12 = vdeal(v19, v18, r6)
}
{
    \dst_v\().w = vadd(v12.w, v13.w)
}
.endm

/* void q4_hvx_dot_t32_w6_2048_2rows_k2_v81(const uint8_t *l4_0, const uint8_t *h2_0,
 *                                          const int8_t *xq0, uint32_t xq_stride,
 *                                          uint32_t nb2k, int32_t *out_base); */
    .p2align 5
    .globl q4_hvx_dot_t32_w6_2048_2rows_k2_v81
    .type  q4_hvx_dot_t32_w6_2048_2rows_k2_v81, @function
q4_hvx_dot_t32_w6_2048_2rows_k2_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    r14 = asl(r4, #10)             /* l4_stride = nb2k * 1024 */
}
{
    r15 = asl(r4, #9)              /* h2_stride = tok_off = nb2k * 512 */
    r8 = add(r0, r14)              /* l4 row 1 */
    r10 = add(r2, r3)              /* xq_t1 */
}
{
    r9 = add(r1, r15)              /* h2 row 1 */
    r14 = asl(r4, #7)              /* row_off = nb2k * 128 */
    r11 = r5                       /* out r0_t0 */
    r13 = add(r5, r15)             /* out r0_t1 */
}
{
    r12 = add(r5, r14)             /* out r1_t0 */
    r15 = add(r13, r14)            /* out r1_t1 */
    r6 = #-4
    r7 = #-8
}
{
    r5 = ##0x0F0F0F0F
    r14 = #4
    r3 = #2
}
{
    v26 = vsplat(r5)
    r5 = ##0x30303030
}
{
    v27 = vsplat(r5)
    loop0(.Lw6_2r2t_loop, r4)
}
    .falign
.Lw6_2r2t_loop:
    Q4_W6_2R2T_512 v20
    Q4_W6_2R2T_512 v21
    Q4_W6_2R2T_512 v22
    Q4_W6_2R2T_512 v23
{
    v1:0 = vdeal(v21, v20, r7)
}
{
    v3:2 = vdeal(v23, v22, r7)
}
{
    v5:4 = vdeal(v2, v0, r7)       /* v4=r0_t0, v5=r1_t0 */
}
{
    v7:6 = vdeal(v3, v1, r7)       /* v6=r0_t1, v7=r1_t1 */
    vmem(r11++#1) = v4
}
{
    vmem(r13++#1) = v6
}
{
    vmem(r12++#1) = v5
}
{
    vmem(r15++#1) = v7
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_w6_2048_2rows_k2_v81, .-q4_hvx_dot_t32_w6_2048_2rows_k2_v81


/* ===========================================================================
 * K=4 Core Macros: 2 rows x 4 tokens (8 streams, exact 32-vector allocation)
 *   v4..v7 = x_t0..3; r2, r10, r11, r12 = xq_t0..3 ptrs
 *   r16..r19 = out_r0_t0..3, r20..r23 = out_r1_t0..3 (32 B frame, 0 spills!)
 * =========================================================================== */
.macro Q4_2R4T_DOT128_S8 w0, w1, dst_r0, dst_r1
{
    v8.w  = vrmpy(\w0\().b, v4.b)
    v9.w  = vrmpy(\w0\().b, v5.b)
}
{
    v10.w = vrmpy(\w0\().b, v6.b)
    v11.w = vrmpy(\w0\().b, v7.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v8.w  = vrmpy(\w1\().b, v4.b)
    v9.w  = vrmpy(\w1\().b, v5.b)
    v15:14 = vdeal(v11, v10, r6)
}
{
    v10.w = vrmpy(\w1\().b, v6.b)
    v11.w = vrmpy(\w1\().b, v7.b)
    v12.w = vadd(v12.w, v13.w)
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    \dst_r0\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
}
{
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    \dst_r1\().w = vadd(v12.w, v13.w)
}
.endm

/* Same core, loading next chunk's x_t0..3 (v4..v7) in P6..P9 for 0-overhead L1D streaming! */
.macro Q4_2R4T_DOT128_U8_LDX w0, w1, dst_r0, dst_r1, do_ldx
{
    v8.w  = vrmpy(\w0\().ub, v4.b)
    v9.w  = vrmpy(\w0\().ub, v5.b)
}
{
    v10.w = vrmpy(\w0\().ub, v6.b)
    v11.w = vrmpy(\w0\().ub, v7.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v8.w  = vrmpy(\w1\().ub, v4.b)
    v9.w  = vrmpy(\w1\().ub, v5.b)
    v15:14 = vdeal(v11, v10, r6)
}
{
    v10.w = vrmpy(\w1\().ub, v6.b)
    v11.w = vrmpy(\w1\().ub, v7.b)
    v12.w = vadd(v12.w, v13.w)
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
.if \do_ldx
    v4 = vmem(r2++#1)              /* next x_t0 */
.endif
}
{
    \dst_r0\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(v9, v8, r6)
.if \do_ldx
    v5 = vmem(r10++#1)             /* next x_t1 */
.endif
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
.if \do_ldx
    v6 = vmem(r11++#1)             /* next x_t2 */
.endif
}
{
    v14.w = vadd(v14.w, v15.w)
.if \do_ldx
    v7 = vmem(r12++#1)             /* next x_t3 */
.endif
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    \dst_r1\().w = vadd(v12.w, v13.w)
}
.endm

.macro Q4_2R4T_MERGE_PAIR a0, b0, a1, b1
{
    v13:12 = vdeal(\b0, \a0, r6)
}
{
    \a0\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(\b1, \a1, r6)
}
{
    \a1\().w = vadd(v12.w, v13.w)
}
.endm

/* --- Q8 2rows x 4toks (32 B frame, 0 spills, 10 pkts/128w!) --- */
.macro Q4_Q8_2R4T_VEC128 dst_r0, dst_r1, do_ldx
{
    v8.w  = vrmpy(v0.b, v4.b)
    v9.w  = vrmpy(v0.b, v5.b)
}
{
    v10.w = vrmpy(v0.b, v6.b)
    v11.w = vrmpy(v0.b, v7.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v8.w  = vrmpy(v1.b, v4.b)
    v9.w  = vrmpy(v1.b, v5.b)
    v15:14 = vdeal(v11, v10, r6)
}
{
    v10.w = vrmpy(v1.b, v6.b)
    v11.w = vrmpy(v1.b, v7.b)
    v12.w = vadd(v12.w, v13.w)
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
.if \do_ldx
    v4 = vmem(r2++#1)
.endif
}
{
    \dst_r0\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(v9, v8, r6)
.if \do_ldx
    v5 = vmem(r10++#1)
.endif
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
.if \do_ldx
    v6 = vmem(r11++#1)
.endif
}
{
    v14.w = vadd(v14.w, v15.w)
.if \do_ldx
    v7 = vmem(r12++#1)
.endif
}
{
    v13:12 = vdeal(v14, v12, r6)
.if \do_ldx
    v0 = vmem(r0++#1)
.endif
}
{
    \dst_r1\().w = vadd(v12.w, v13.w)
.if \do_ldx
    v1 = vmem(r8++#1)
.endif
}
.endm

.macro Q4_Q8_2R4T_512 dst_r0, dst_r1, ld_last
    Q4_Q8_2R4T_VEC128 v16, v18, 1
    Q4_Q8_2R4T_VEC128 v17, v19, 1
    Q4_2R4T_MERGE_PAIR v16, v17, v18, v19
    Q4_Q8_2R4T_VEC128 v17, v19, 1
    Q4_Q8_2R4T_VEC128 \dst_r0, \dst_r1, \ld_last
    Q4_2R4T_MERGE_PAIR v17, \dst_r0, v19, \dst_r1
{
    v13:12 = vdeal(v17, v16, r6)
}
{
    \dst_r0\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(v19, v18, r6)
}
{
    \dst_r1\().w = vadd(v12.w, v13.w)
}
.endm

.macro Q4_2R4T_STORE_7
{
    v1:0 = vdeal(v21, v20, r7)
}
{
    v3:2 = vdeal(v23, v22, r7)
}
{
    v5:4 = vdeal(v2, v0, r7)       /* v4=r0_t0, v5=r0_t2 */
}
{
    v7:6 = vdeal(v3, v1, r7)       /* v6=r0_t1, v7=r0_t3 */
    vmem(r16++#1) = v4
}
{
    v9:8 = vdeal(v25, v24, r7)
    vmem(r17++#1) = v6
}
{
    v11:10 = vdeal(v27, v26, r7)
    vmem(r18++#1) = v5
}
{
    v13:12 = vdeal(v10, v8, r7)    /* v12=r1_t0, v13=r1_t2 */
    vmem(r19++#1) = v7
}
{
    v15:14 = vdeal(v11, v9, r7)    /* v14=r1_t1, v15=r1_t3 */
    vmem(r20++#1) = v12
}
{
    vmem(r21++#1) = v14
}
{
    vmem(r22++#1) = v13
}
.endm

/* void q4_hvx_dot_t32_q8_2048_2rows_k4_v81(const int8_t *qr0, uint32_t row_stride,
 *                                          const int8_t *xq0, uint32_t xq_stride,
 *                                          uint32_t nb2k, int32_t *out_base); */
    .p2align 5
    .globl q4_hvx_dot_t32_q8_2048_2rows_k4_v81
    .type  q4_hvx_dot_t32_q8_2048_2rows_k4_v81, @function
q4_hvx_dot_t32_q8_2048_2rows_k4_v81:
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
    r8  = add(r0, r1)              /* qr1 */
    r10 = add(r2, r3)              /* xq_t1 */
    r14 = asl(r4, #7)              /* row_off */
    r15 = asl(r4, #9)              /* tok_off */
}
{
    r11 = add(r10, r3)             /* xq_t2 */
    r16 = r5                       /* out r0_t0 */
    r17 = add(r5, r15)             /* out r0_t1 */
    r20 = add(r5, r14)             /* out r1_t0 */
}
{
    r12 = add(r11, r3)             /* xq_t3 */
    r18 = add(r17, r15)            /* out r0_t2 */
    r21 = add(r17, r14)            /* out r1_t1 */
    r6 = #-4
}
{
    r19 = add(r18, r15)            /* out r0_t3 */
    r22 = add(r18, r14)            /* out r1_t2 */
    r7 = #-8
}
{
    r23 = add(r19, r14)            /* out r1_t3 */
    loop0(.Lq8_2r4t_loop, r4)
}
    .falign
.Lq8_2r4t_loop:
{ v4 = vmem(r2++#1) }
{ v5 = vmem(r10++#1) }
{ v6 = vmem(r11++#1) }
{ v7 = vmem(r12++#1) }
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r8++#1) }
    Q4_Q8_2R4T_512 v20, v24, 1
    Q4_Q8_2R4T_512 v21, v25, 1
    Q4_Q8_2R4T_512 v22, v26, 1
    Q4_Q8_2R4T_512 v23, v27, 0
    Q4_2R4T_STORE_7
{
    vmem(r23++#1) = v15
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
    .size q4_hvx_dot_t32_q8_2048_2rows_k4_v81, .-q4_hvx_dot_t32_q8_2048_2rows_k4_v81

/* --- W4 2rows x 4toks (32 B frame, 0 spills, v30=0x0F, r14=#4, zero-stall preload) --- */
.macro Q4_W4_2R4T_256 dst_r0, dst_r1, ld_last
{
    v8.w  = vrmpy(v2.ub, v4.b)
    v9.w  = vrmpy(v2.ub, v5.b)
    v0 = vand(v0, v30)             /* r0 hi */
    v1 = vand(v1, v30)             /* r1 hi */
}
{
    v10.w = vrmpy(v2.ub, v6.b)
    v11.w = vrmpy(v2.ub, v7.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v8.w  = vrmpy(v3.ub, v4.b)
    v9.w  = vrmpy(v3.ub, v5.b)
    v15:14 = vdeal(v11, v10, r6)
}
{
    v10.w = vrmpy(v3.ub, v6.b)
    v11.w = vrmpy(v3.ub, v7.b)
    v12.w = vadd(v12.w, v13.w)
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
    v4 = vmem(r2++#1)              /* hi128 x_t0 */
}
{
    v16.w = vadd(v12.w, v13.w)     /* r0 lo128 */
    v13:12 = vdeal(v9, v8, r6)
    v5 = vmem(r10++#1)             /* hi128 x_t1 */
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
    v6 = vmem(r11++#1)             /* hi128 x_t2 */
}
{
    v14.w = vadd(v14.w, v15.w)
    v7 = vmem(r12++#1)             /* hi128 x_t3 */
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    v18.w = vadd(v12.w, v13.w)     /* r1 lo128 */
    v8.w  = vrmpy(v0.ub, v4.b)
    v9.w  = vrmpy(v0.ub, v5.b)
}
{
    v10.w = vrmpy(v0.ub, v6.b)
    v11.w = vrmpy(v0.ub, v7.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v8.w  = vrmpy(v1.ub, v4.b)
    v9.w  = vrmpy(v1.ub, v5.b)
    v15:14 = vdeal(v11, v10, r6)
}
{
    v10.w = vrmpy(v1.ub, v6.b)
    v11.w = vrmpy(v1.ub, v7.b)
    v12.w = vadd(v12.w, v13.w)
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
.if \ld_last
    v0 = vmem(r0++#1)              /* next r0 packed */
.endif
}
{
    v17.w = vadd(v12.w, v13.w)     /* r0 hi128 */
    v13:12 = vdeal(v9, v8, r6)
.if \ld_last
    v1 = vmem(r8++#1)              /* next r1 packed */
.endif
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
.if \ld_last
    v4 = vmem(r2++#1)              /* next lo128 x_t0 */
.endif
}
{
    v14.w = vadd(v14.w, v15.w)
.if \ld_last
    v2 = vand(v0, v30)             /* next r0 lo */
    v0.uh = vlsr(v0.uh, r14)       /* next r0 hi >> 4 */
    v5 = vmem(r10++#1)             /* next lo128 x_t1 */
.endif
}
{
    v13:12 = vdeal(v14, v12, r6)
.if \ld_last
    v6 = vmem(r11++#1)             /* next lo128 x_t2 */
.endif
}
{
    v19.w = vadd(v12.w, v13.w)     /* r1 hi128 */
.if \ld_last
    v3 = vand(v1, v30)             /* next r1 lo */
    v1.uh = vlsr(v1.uh, r14)       /* next r1 hi >> 4 */
    v7 = vmem(r12++#1)             /* next lo128 x_t3 */
.endif
}
{
    v13:12 = vdeal(v17, v16, r6)
}
{
    \dst_r0\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(v19, v18, r6)
}
{
    \dst_r1\().w = vadd(v12.w, v13.w)
}
.endm

.macro Q4_W4_2R4T_512 dst_r0, dst_r1, ld_last
    Q4_W4_2R4T_256 v28, v29, 1
    Q4_W4_2R4T_256 \dst_r0, \dst_r1, \ld_last
{
    v13:12 = vdeal(\dst_r0, v28, r6)
}
{
    \dst_r0\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(\dst_r1, v29, r6)
}
{
    \dst_r1\().w = vadd(v12.w, v13.w)
}
.endm

/* void q4_hvx_dot_t32_w4_2048_2rows_k4_v81(const uint8_t *qr0, uint32_t row_stride,
 *                                          const int8_t *xq0, uint32_t xq_stride,
 *                                          uint32_t nb2k, int32_t *out_base); */
    .p2align 5
    .globl q4_hvx_dot_t32_w4_2048_2rows_k4_v81
    .type  q4_hvx_dot_t32_w4_2048_2rows_k4_v81, @function
q4_hvx_dot_t32_w4_2048_2rows_k4_v81:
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
    r8  = add(r0, r1)              /* qr1 */
    r10 = add(r2, r3)              /* xq_t1 */
    r14 = asl(r4, #7)              /* row_off */
    r15 = asl(r4, #9)              /* tok_off */
}
{
    r11 = add(r10, r3)             /* xq_t2 */
    r16 = r5                       /* out r0_t0 */
    r17 = add(r5, r15)             /* out r0_t1 */
    r20 = add(r5, r14)             /* out r1_t0 */
}
{
    r12 = add(r11, r3)             /* xq_t3 */
    r18 = add(r17, r15)            /* out r0_t2 */
    r21 = add(r17, r14)            /* out r1_t1 */
    r6 = #-4
}
{
    r19 = add(r18, r15)            /* out r0_t3 */
    r22 = add(r18, r14)            /* out r1_t2 */
    r7 = #-8
}
{
    r23 = add(r19, r14)            /* out r1_t3 */
    r5 = ##0x0F0F0F0F
    r14 = #4
}
{
    v30 = vsplat(r5)
    loop0(.Lw4_2r4t_loop, r4)
}
    .falign
.Lw4_2r4t_loop:
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r8++#1); v2 = vand(v0, v30); v0.uh = vlsr(v0.uh, r14) }
{ v4 = vmem(r2++#1); v3 = vand(v1, v30); v1.uh = vlsr(v1.uh, r14) }
{ v5 = vmem(r10++#1) }
{ v6 = vmem(r11++#1) }
{ v7 = vmem(r12++#1) }
    Q4_W4_2R4T_512 v20, v24, 1
    Q4_W4_2R4T_512 v21, v25, 1
    Q4_W4_2R4T_512 v22, v26, 1
    Q4_W4_2R4T_512 v23, v27, 0
    Q4_2R4T_STORE_7
{
    vmem(r23++#1) = v15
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
    .size q4_hvx_dot_t32_w4_2048_2rows_k4_v81, .-q4_hvx_dot_t32_w4_2048_2rows_k4_v81

/* --- W6 2rows x 4toks (32 B frame, 0 spills, v28=hi2_r0, v29=hi2_r1, v30=0x0F, v31=0x30) --- */
.macro Q4_W6_2R4T_512 dst_r0, dst_r1, ld_last
{
    v28 = vmem(r1++#1)             /* r0 hi2 */
}
{
    v29 = vmem(r9++#1)             /* r1 hi2 */
}
    /* --- seg 0 --- */
{
    v0 = vmem(r0++#1)              /* r0 lo4_a */
    v8.h = vasl(v28.h, r14)        /* r0 seg0 hi << 4 */
    v9.h = vasl(v29.h, r14)        /* r1 seg0 hi << 4 */
}
{
    v1 = vmem(r8++#1)              /* r1 lo4_a */
    v2 = vand(v0, v30)
    v8 = vand(v8, v31)
    v9 = vand(v9, v31)
}
{
    v3 = vand(v1, v30)
    v2 = vor(v2, v8)               /* r0 seg0 */
    v0.uh = vlsr(v0.uh, r14)       /* r0 seg1 lo >> 4 */
    v1.uh = vlsr(v1.uh, r14)       /* r1 seg1 lo >> 4 */
}
{
    v3 = vor(v3, v9)               /* r1 seg0 */
    v0 = vand(v0, v30)             /* r0 seg1 lo */
    v1 = vand(v1, v30)             /* r1 seg1 lo */
}
    Q4_2R4T_DOT128_U8_LDX v2, v3, v16, v18, 1
    /* --- seg 1 --- */
{
    v8.h = vasl(v28.h, r3)         /* r0 seg1 hi << 2 */
    v9.h = vasl(v29.h, r3)         /* r1 seg1 hi << 2 */
}
{
    v8 = vand(v8, v31)
    v9 = vand(v9, v31)
}
{
    v2 = vor(v0, v8)               /* r0 seg1 */
    v3 = vor(v1, v9)               /* r1 seg1 */
    v0 = vmem(r0++#1)              /* prefetch r0 lo4_b */
}
    Q4_2R4T_DOT128_U8_LDX v2, v3, v17, v19, 1
    Q4_2R4T_MERGE_PAIR v16, v17, v18, v19
    /* --- seg 2 --- */
{
    v1 = vmem(r8++#1)              /* r1 lo4_b */
    v2 = vand(v0, v30)
    v8 = vand(v28, v31)            /* r0 seg2 hi */
    v9 = vand(v29, v31)            /* r1 seg2 hi */
}
{
    v3 = vand(v1, v30)
    v2 = vor(v2, v8)               /* r0 seg2 */
    v0.uh = vlsr(v0.uh, r14)       /* r0 seg3 lo >> 4 */
    v1.uh = vlsr(v1.uh, r14)       /* r1 seg3 lo >> 4 */
}
{
    v3 = vor(v3, v9)               /* r1 seg2 */
    v28.uh = vlsr(v28.uh, r3)      /* r0 seg3 hi >> 2 */
    v29.uh = vlsr(v29.uh, r3)      /* r1 seg3 hi >> 2 */
}
    Q4_2R4T_DOT128_U8_LDX v2, v3, v17, v19, 1
    /* --- seg 3 --- */
{
    v0 = vand(v0, v30)
    v1 = vand(v1, v30)
}
{
    v28 = vand(v28, v31)
    v29 = vand(v29, v31)
}
{
    v2 = vor(v0, v28)              /* r0 seg3 */
    v3 = vor(v1, v29)              /* r1 seg3 */
}
    Q4_2R4T_DOT128_U8_LDX v2, v3, \dst_r0, \dst_r1, \ld_last
    Q4_2R4T_MERGE_PAIR v17, \dst_r0, v19, \dst_r1
{
    v13:12 = vdeal(v17, v16, r6)
}
{
    \dst_r0\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(v19, v18, r6)
}
{
    \dst_r1\().w = vadd(v12.w, v13.w)
}
.endm

/* void q4_hvx_dot_t32_w6_2048_2rows_k4_v81(const uint8_t *l4_0, const uint8_t *h2_0,
 *                                          const int8_t *xq0, uint32_t xq_stride,
 *                                          uint32_t nb2k, int32_t *out_base); */
    .p2align 5
    .globl q4_hvx_dot_t32_w6_2048_2rows_k4_v81
    .type  q4_hvx_dot_t32_w6_2048_2rows_k4_v81, @function
q4_hvx_dot_t32_w6_2048_2rows_k4_v81:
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
    r14 = asl(r4, #10)             /* l4_stride = nb2k * 1024 */
    r15 = asl(r4, #9)              /* h2_stride = tok_off = nb2k * 512 */
    r10 = add(r2, r3)              /* xq_t1 */
}
{
    r8  = add(r0, r14)             /* l4 row 1 */
    r9  = add(r1, r15)             /* h2 row 1 */
    r11 = add(r10, r3)             /* xq_t2 */
    r14 = asl(r4, #7)              /* row_off = nb2k * 128 */
}
{
    r12 = add(r11, r3)             /* xq_t3 */
    r16 = r5                       /* out r0_t0 */
    r17 = add(r5, r15)             /* out r0_t1 */
    r20 = add(r5, r14)             /* out r1_t0 */
}
{
    r18 = add(r17, r15)            /* out r0_t2 */
    r21 = add(r17, r14)            /* out r1_t1 */
    r6 = #-4
    r7 = #-8
}
{
    r19 = add(r18, r15)            /* out r0_t3 */
    r22 = add(r18, r14)            /* out r1_t2 */
    r5 = ##0x0F0F0F0F
}
{
    r23 = add(r19, r14)            /* out r1_t3 */
    v30 = vsplat(r5)
    r14 = #4
    r3 = #2
}
{
    r5 = ##0x30303030
}
{
    v31 = vsplat(r5)
    loop0(.Lw6_2r4t_loop, r4)
}
    .falign
.Lw6_2r4t_loop:
{ v4 = vmem(r2++#1) }
{ v5 = vmem(r10++#1) }
{ v6 = vmem(r11++#1) }
{ v7 = vmem(r12++#1) }
    Q4_W6_2R4T_512 v20, v24, 1
    Q4_W6_2R4T_512 v21, v25, 1
    Q4_W6_2R4T_512 v22, v26, 1
    Q4_W6_2R4T_512 v23, v27, 0
    Q4_2R4T_STORE_7
{
    vmem(r23++#1) = v15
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
    .size q4_hvx_dot_t32_w6_2048_2rows_k4_v81, .-q4_hvx_dot_t32_w6_2048_2rows_k4_v81


/* ===========================================================================
 * ROADMAP C1: Full-tile 32-row fused TILE32 W4_G64 K=256 & K=512 GEMV
 *   (Default 4-bit Qwen4-35B MoE down_proj [2048 x 512]: 320 calls/token!)
 *   - Pins xq, xd*inv_sh, 15*xsum, and 0x0F nibble mask in HVX regs across all 32 rows
 *   - Zero dots4 L1D/VTCM bounce, zero scalar FP16/FMA scale loops, 0-ULP non-FTZ FP16
 *   - Single vmemu store of 32 FP32 outputs, 0 spills, 0 calls, --strict-qf32-phi clean!
 *   void q4_hvx_gemv_t32_w4_k{256,512}_32rows_v81(
 *       const uint8_t *q0, const uint16_t *sr0, const int8_t *xq,
 *       const void *const xds_2ptrs[2], float inv_sh, float *y_out_32);
 * =========================================================================== */
.macro Q4_W4_4ROWS_STRIDE vdst, r1_off, r2_off, r3_off, adv_bytes
{
    v0 = vmem(r0+#0)
}
{
    v1 = vmem(r0+#\r1_off)
    v2 = vand(v0, v31)              /* r0 lo4 (cols 0..127) */
    v3.uh = vlsr(v0.uh, r14)        /* r14 = #4 */
}
{
    v3 = vand(v3, v31)              /* r0 hi4 (cols 128..255) */
    v4.w = vrmpy(v2.ub, v28.b)      /* r0 g01 */
    v2 = vand(v1, v31)              /* r1 lo4 */
}
{
    v8.w = vrmpy(v3.ub, v29.b)      /* r0 g23 */
    v3.uh = vlsr(v1.uh, r14)
    v0 = vmem(r0+#\r2_off)
}
{
    v3 = vand(v3, v31)              /* r1 hi4 */
    v5.w = vrmpy(v2.ub, v28.b)      /* r1 g01 */
    v1 = vmem(r0+#\r3_off)
    r0 = add(r0, #\adv_bytes)
}
{
    v9.w = vrmpy(v3.ub, v29.b)      /* r1 g23 */
    v2 = vand(v0, v31)              /* r2 lo4 */
    v3.uh = vlsr(v0.uh, r14)
}
{
    v3 = vand(v3, v31)              /* r2 hi4 */
    v6.w = vrmpy(v2.ub, v28.b)      /* r2 g01 */
    v13:12 = vdeal(v5, v4, r6)
}
{
    v10.w = vrmpy(v3.ub, v29.b)     /* r2 g23 */
    v12.w = vadd(v12.w, v13.w)      /* r0,r1 g01 */
    v2 = vand(v1, v31)              /* r3 lo4 */
    v3.uh = vlsr(v1.uh, r14)
}
{
    v3 = vand(v3, v31)              /* r3 hi4 */
    v7.w = vrmpy(v2.ub, v28.b)      /* r3 g01 */
    v15:14 = vdeal(v9, v8, r6)
}
{
    v11.w = vrmpy(v3.ub, v29.b)     /* r3 g23 */
    v14.w = vadd(v14.w, v15.w)      /* r0,r1 g23 */
}
{
    v17 = v14
    v15:14 = vdeal(v7, v6, r6)
}
{
    v14.w = vadd(v14.w, v15.w)      /* r2,r3 g01 */
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    v16.w = vadd(v12.w, v13.w)      /* r0..3 g01 */
    v15:14 = vdeal(v11, v10, r6)
}
{
    v14.w = vadd(v14.w, v15.w)      /* r2,r3 g23 */
}
{
    v13:12 = vdeal(v14, v17, r6)
}
{
    v17.w = vadd(v12.w, v13.w)      /* r0..3 g23 */
}
{
    v13:12 = vdeal(v17, v16, r6)
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v13:12 = vdeal(v12, v12, r6)
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v13 = vror(v12, r15)            /* r15 = #32 */
}
{
    v15:14 = vshuff(v13, v12, r7)   /* r7 = #-8 */
}
{
    \vdst = v14
}
.endm

.macro Q4_W4_LOAD_XD_XSUM xd_off, xs_off
    /* Builds v30 = [xd0..xd3]*inv_sh x 8, v27 = [15*xs0..15*xs3] x 8, v31 = 0x0F0F0F0F */
{
    r8 = memw(r17+#\xd_off)
    r9 = memw(r17+#\xd_off+4)
}
{
    r10 = memw(r17+#\xd_off+8)
    r11 = memw(r17+#\xd_off+12)
}
{
    v0 = vsplat(r8)
    v1 = vsplat(r9)
    r8 = memw(r18+#\xs_off)
    r9 = memw(r18+#\xs_off+4)
}
{
    v2 = vsplat(r10)
    v3 = vsplat(r11)
    r10 = memw(r18+#\xs_off+8)
    r11 = memw(r18+#\xs_off+12)
}
{
    v5:4 = vshuff(v1, v0, r6)
    v0 = vsplat(r16)                /* inv_sh */
    r8 = mpyi(r8, #15)
}
{
    v7:6 = vshuff(v3, v2, r6)
    r9 = mpyi(r9, #15)
    r10 = mpyi(r10, #15)
}
{
    v31:30 = vshuff(v6, v4, r7)
    r11 = mpyi(r11, #15)
}
{
    v30.qf32 = vmpy(v30.sf, v0.sf)
}
{
    v30.sf = v30.qf32
    v0 = vsplat(r8)
    v1 = vsplat(r9)
}
{
    v2 = vsplat(r10)
    v3 = vsplat(r11)
}
{
    v5:4 = vshuff(v1, v0, r6)
    r8 = ##0x0F0F0F0F
}
{
    v7:6 = vshuff(v3, v2, r6)
    v31 = vsplat(r8)                /* 0x0F nibble mask */
}
{
    v1:0 = vshuff(v6, v4, r7)
}
{
    v27 = v0                        /* [15*xs0, 15*xs1, 15*xs2, 15*xs3] x 8 */
}
.endm

    .p2align 5
    .globl q4_hvx_gemv_t32_w4_k256_32rows_v81
    .type  q4_hvx_gemv_t32_w4_k256_32rows_v81, @function
q4_hvx_gemv_t32_w4_k256_32rows_v81:
{
    allocframe(#16)
}
{
    memd(r29+#0) = r17:16
    r16 = r4                        /* inv_sh */
    r17 = memw(r3+#0)               /* xd_4 */
}
{
    memd(r29+#8) = r19:18
    r18 = memw(r3+#4)               /* xsum_4 */
}
{
    v28 = vmem(r2+#0)               /* xq[0..127] pinned */
    r6 = #-4
    r7 = #-8
    r14 = #4
}
{
    v29 = vmem(r2+#1)               /* xq[128..255] pinned */
    r15 = #32
    r4 = #64                        /* valign Rt in r0..r7 */
}
    Q4_W4_LOAD_XD_XSUM 0, 0
    /* Rows 0..15 */
    Q4_W4_4ROWS_STRIDE v18, 1, 2, 3, 512
    Q4_W4_4ROWS_STRIDE v19, 1, 2, 3, 512
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W4_4ROWS_STRIDE v18, 1, 2, 3, 512
    Q4_W4_4ROWS_STRIDE v19, 1, 2, 3, 512
{
    v18 = vror(v18, r4)
    v2 = vmem(r1++#1)               /* sr[0..63] = rows 0..15 */
    v20.w = vadd(v20.w, v20.w)      /* 2 * dot */
}
{
    v21 = valign(v19, v18, r4)
    v20.w = vsub(v20.w, v27.w)      /* 2 * dot - 15 * xsum */
}
{
    v21.w = vadd(v21.w, v21.w)
}
{
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v22
    /* Rows 16..31 */
    Q4_W4_4ROWS_STRIDE v18, 1, 2, 3, 512
    Q4_W4_4ROWS_STRIDE v19, 1, 2, 3, 512
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W4_4ROWS_STRIDE v18, 1, 2, 3, 512
    Q4_W4_4ROWS_STRIDE v19, 1, 2, 3, 512
{
    v18 = vror(v18, r4)
    v2 = vmem(r1++#1)               /* sr[64..127] = rows 16..31 */
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v20.w = vsub(v20.w, v27.w)
}
{
    v21.w = vadd(v21.w, v21.w)
}
{
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v23
{
    v13:12 = vdeal(v23, v22, r6)
}
{
    v0.qf32 = vadd(v12.sf, v13.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmemu(r5+#0) = v0
}
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    dealloc_return
}
    .size q4_hvx_gemv_t32_w4_k256_32rows_v81, .-q4_hvx_gemv_t32_w4_k256_32rows_v81

/* ---------------------------------------------------------------------------
 * Wave 1K/150 BUG-1: Batched K=4 & K=2 TILE32 W4_G64 K=256 32-row GEMV
 *   for hc_*_up decode! Reads each 4 KiB W4 tile + 256 B FP16 scale table
 *   ONCE across 4 or 2 tokens (unpacking nibbles once), writing each token's
 *   32 FP32 outputs to y_out_0 + t * out_stride_bytes.
 *   0-ULP bit-exact to q4_hvx_gemv_t32_w4_k256_32rows_v81!
 *   0 B stack frame, 0 spills, 0 calls, 0 branches, VQF16=0.
 *   void q4_hvx_gemv_t32_w4_k256_32rows_k{4,2}_v81(
 *       const uint8_t *q0 [r0], const uint16_t *sr0 [r1],
 *       const int8_t *xq [r2], const void *const xds_2ptrs[2] [r3],
 *       float inv_sh [r4], float *y_out_0 [r5], uint32_t out_stride_bytes [sp+0]);
 * --------------------------------------------------------------------------- */
.macro Q4_W4_K256_SCALE_TOK16 va, vb, vdst, tok_off
{
    r8  = memw(r13+#(\tok_off + 0))
    r9  = memw(r13+#(\tok_off + 4))
}
{
    r10 = memw(r13+#(\tok_off + 8))
    r11 = memw(r13+#(\tok_off + 12))
    r8  = mpyi(r8, #15)
    r9  = mpyi(r9, #15)
}
{
    r10 = mpyi(r10, #15)
    r11 = mpyi(r11, #15)
}
{
    v0  = vsplat(r8)
    v1  = vsplat(r9)
    r8  = memw(r3+#(\tok_off + 0))
    r9  = memw(r3+#(\tok_off + 4))
}
{
    v2  = vsplat(r10)
    v3  = vsplat(r11)
    r10 = memw(r3+#(\tok_off + 8))
    r11 = memw(r3+#(\tok_off + 12))
}
{
    v5:4 = vshuff(v1, v0, r6)
    v0   = vsplat(r8)
    v1   = vsplat(r9)
}
{
    v7:6 = vshuff(v3, v2, r6)
    v2   = vsplat(r10)
    v3   = vsplat(r11)
}
{
    v9:8 = vshuff(v6, v4, r7)          /* v8 = [15*xs0, 15*xs1, 15*xs2, 15*xs3] x 8 */
}
{
    v5:4 = vshuff(v1, v0, r6)
    r12  = ##0x4B400000
}
{
    v7:6 = vshuff(v3, v2, r6)
    v0.w = vadd(\va\().w, \va\().w)    /* 2 * dot_lo */
    v1.w = vadd(\vb\().w, \vb\().w)    /* 2 * dot_hi */
}
{
    v5:4 = vshuff(v6, v4, r7)          /* v4 = [xd0, xd1, xd2, xd3] x 8 */
    v0.w = vsub(v0.w, v8.w)            /* 2 * dot_lo - 15 * xsum */
    v1.w = vsub(v1.w, v8.w)            /* 2 * dot_hi - 15 * xsum */
}
{
    v8   = vsplat(r4)                  /* inv_sh */
    v9   = vsplat(r12)                 /* 0x4B400000 */
}
{
    v4.qf32 = vmpy(v4.sf, v8.sf)
    v0.w = vadd(v0.w, v9.w)
    v1.w = vadd(v1.w, v9.w)
}
{
    v4.sf = v4.qf32
    v0.qf32 = vsub(v0.sf, v9.sf)
}
{
    v1.qf32 = vsub(v1.sf, v9.sf)
    v0.sf = v0.qf32
    v2.qf32 = vmpy(v10.sf, v4.sf)
}
{
    v1.sf = v1.qf32
    v3.qf32 = vmpy(v11.sf, v4.sf)
    v2.sf = v2.qf32
}
{
    v3.sf = v3.qf32
    v0.qf32 = vmpy(v0.sf, v2.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v3.sf)
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
}
{
    v3:2 = vdeal(v1, v0, r6)           /* even=(g0,g2), odd=(g1,g3) */
}
{
    v0.qf32 = vadd(v2.sf, v3.sf)
}
{
    v0.sf = v0.qf32
}
{
    v3:2 = vdeal(v0, v0, r6)           /* [0..15] == [16..31] */
}
{
    \vdst\().qf32 = vadd(v2.sf, v3.sf)
}
{
    \vdst\().sf = \vdst\().qf32
}
.endm

/* 1 W4 row (128B) x 4 tokens (v24..v31) -> vdst[0..15]==vdst[16..31]=[t0..3.g0..3].
 * Uses v0..v9 (r6==-4, r14==#4, r15==0x0F0F0F0F); preserves v10..v31! */
.macro Q4_W4_K256_1ROW_K4 vdst
{
    v0 = vmem(r0++#1)
    v2 = vsplat(r15)                   /* 0x0F0F0F0F */
}
{
    v1.uh = vlsr(v0.uh, r14)           /* hi4 unmasked */
    v0 = vand(v0, v2)                  /* lo4 = cols 0..127 */
}
{
    v1 = vand(v1, v2)                  /* hi4 = cols 128..255 */
    v2.w = vrmpy(v0.ub, v24.b)         /* t0 g01 */
    v4.w = vrmpy(v0.ub, v26.b)         /* t1 g01 */
}
{
    v3.w = vrmpy(v1.ub, v25.b)         /* t0 g23 */
    v5.w = vrmpy(v1.ub, v27.b)         /* t1 g23 */
}
{
    v6.w = vrmpy(v0.ub, v28.b)         /* t2 g01 */
    v8.w = vrmpy(v0.ub, v30.b)         /* t3 g01 */
}
{
    v7.w = vrmpy(v1.ub, v29.b)         /* t2 g23 */
    v9.w = vrmpy(v1.ub, v31.b)         /* t3 g23 */
}
{ v1:0 = vdeal(v3, v2, r6) }
{ v3:2 = vdeal(v5, v4, r6); v0.w = vadd(v0.w, v1.w) }
{ v5:4 = vdeal(v7, v6, r6); v2.w = vadd(v2.w, v3.w) }
{ v7:6 = vdeal(v9, v8, r6); v4.w = vadd(v4.w, v5.w) }
{ v1:0 = vdeal(v2, v0, r6); v6.w = vadd(v6.w, v7.w) }
{ v5:4 = vdeal(v6, v4, r6); v0.w = vadd(v0.w, v1.w) }
{ v4.w = vadd(v4.w, v5.w) }
{ v1:0 = vdeal(v4, v0, r6) }
{ v0.w = vadd(v0.w, v1.w) }
{ v1:0 = vdeal(v0, v0, r6) }
{ \vdst\().w = vadd(v0.w, v1.w) }
.endm

.macro Q4_W4_K256_4ROWS_K4
    Q4_W4_K256_1ROW_K4 v10
    Q4_W4_K256_1ROW_K4 v11
{ v10 = valign(v11, v10, r2) }
    Q4_W4_K256_1ROW_K4 v11
    Q4_W4_K256_1ROW_K4 v9
{ v11 = valign(v9, v11, r2) }
{ v5:4 = vdeal(v11, v10, r7) }
{ v3:2 = vdeal(v4, v4, r7) }
{ v7:6 = vdeal(v5, v5, r7) }
.endm

.macro Q4_W4_K256_16ROWS_K4
    Q4_W4_K256_4ROWS_K4
{ v16 = v2; v18 = v6; v20 = v3; v22 = v7 }
    Q4_W4_K256_4ROWS_K4
{ v16 = valign(v2, v16, r2) }
{ v18 = valign(v6, v18, r2) }
{ v20 = valign(v3, v20, r2) }
{ v22 = valign(v7, v22, r2) }
    Q4_W4_K256_4ROWS_K4
{ v17 = v2; v19 = v6; v21 = v3; v23 = v7 }
    Q4_W4_K256_4ROWS_K4
{ v17 = valign(v2, v17, r2) }
{ v19 = valign(v6, v19, r2) }
{ v21 = valign(v3, v21, r2) }
{ v23 = valign(v7, v23, r2) }
.endm

    .p2align 5
    .globl q4_hvx_gemv_t32_w4_k256_32rows_k4_v81
    .type  q4_hvx_gemv_t32_w4_k256_32rows_k4_v81, @function
q4_hvx_gemv_t32_w4_k256_32rows_k4_v81:
{
    v24 = vmem(r2+#0)
    r13 = memw(r3+#4)                  /* xsum_4x4 */
}
{
    v25 = vmem(r2+#1)
    r3  = memw(r3+#0)                  /* xd_4x4 */
}
{ v26 = vmem(r2+#2) }
{ v27 = vmem(r2+#3) }
{ v28 = vmem(r2+#4) }
{ v29 = vmem(r2+#5) }
{
    v30 = vmem(r2+#6)
    r14 = #4
    r15 = ##0x0F0F0F0F
}
{
    v31 = vmem(r2+#7)
    r2  = #64
    r6  = #-4
    r7  = #-16
}
    /* Half 0: rows 0..15 -> finished FP32 in v12..v15 ([0..15]==[16..31]) */
    Q4_W4_K256_16ROWS_K4
    Q4_K256_DEC_SR16_V10_V11
{ r7 = #-8 }
    Q4_W4_K256_SCALE_TOK16 v16, v17, v12, 0
    Q4_W4_K256_SCALE_TOK16 v18, v19, v13, 16
    Q4_W4_K256_SCALE_TOK16 v20, v21, v14, 32
    Q4_W4_K256_SCALE_TOK16 v22, v23, v15, 48
    /* Half 1: rows 16..31 -> finished FP32 in v16, v18, v20, v22 */
{ r7 = #-16 }
    Q4_W4_K256_16ROWS_K4
    Q4_K256_DEC_SR16_V10_V11
{ r7 = #-8 }
    Q4_W4_K256_SCALE_TOK16 v16, v17, v16, 0
    Q4_W4_K256_SCALE_TOK16 v18, v19, v18, 16
    Q4_W4_K256_SCALE_TOK16 v20, v21, v20, 32
    Q4_W4_K256_SCALE_TOK16 v22, v23, v22, 48
{
    r8 = memw(r29+#0)                  /* out_stride_bytes */
    v0 = valign(v16, v12, r2)
}
{ v1 = valign(v18, v13, r2) }
{ v2 = valign(v20, v14, r2) }
{ v3 = valign(v22, v15, r2) }
{ vmemu(r5+#0) = v0; r5 = add(r5, r8) }
{ vmemu(r5+#0) = v1; r5 = add(r5, r8) }
{ vmemu(r5+#0) = v2; r5 = add(r5, r8) }
{ vmemu(r5+#0) = v3; jumpr r31 }
    .size q4_hvx_gemv_t32_w4_k256_32rows_k4_v81, .-q4_hvx_gemv_t32_w4_k256_32rows_k4_v81


/* 2 W4 rows (256B) x 2 tokens (v24..v27, v31=0x0F0F0F0F pinned) ->
 * vdst[0..15]==vdst[16..31]=[rA.t0, rA.t1, rB.t0, rB.t1]. */
.macro Q4_W4_K256_2ROWS_K2 vdst
{
    v0 = vmem(r0++#1)                  /* row A */
}
{
    v6 = vmem(r0++#1)                  /* row B */
    v1.uh = vlsr(v0.uh, r14)           /* row A hi4 */
    v0 = vand(v0, v31)                 /* row A lo4 */
}
{
    v1 = vand(v1, v31)
    v7.uh = vlsr(v6.uh, r14)           /* row B hi4 */
    v2.w = vrmpy(v0.ub, v24.b)         /* rA t0 g01 */
    v4.w = vrmpy(v0.ub, v26.b)         /* rA t1 g01 */
}
{
    v6 = vand(v6, v31)                 /* row B lo4 */
    v7 = vand(v7, v31)                 /* row B hi4 */
    v3.w = vrmpy(v1.ub, v25.b)         /* rA t0 g23 */
    v5.w = vrmpy(v1.ub, v27.b)         /* rA t1 g23 */
}
{
    v8.w = vrmpy(v6.ub, v24.b)         /* rB t0 g01 */
    v9.w = vrmpy(v6.ub, v26.b)         /* rB t1 g01 */
}
{
    v0.w = vrmpy(v7.ub, v25.b)         /* rB t0 g23 */
    v1.w = vrmpy(v7.ub, v27.b)         /* rB t1 g23 */
}
{ v7:6 = vdeal(v3, v2, r6) }
{ v3:2 = vdeal(v5, v4, r6); v6.w = vadd(v6.w, v7.w) }
{ v5:4 = vdeal(v0, v8, r6); v2.w = vadd(v2.w, v3.w) }
{ v9:8 = vdeal(v1, v9, r6); v4.w = vadd(v4.w, v5.w) }
{ v1:0 = vdeal(v2, v6, r6); v8.w = vadd(v8.w, v9.w) }
{ v5:4 = vdeal(v8, v4, r6); v0.w = vadd(v0.w, v1.w) }
{ v4.w = vadd(v4.w, v5.w) }
{ v1:0 = vdeal(v4, v0, r6) }
{ v0.w = vadd(v0.w, v1.w) }
{ v1:0 = vdeal(v0, v0, r6) }
{ \vdst\().w = vadd(v0.w, v1.w) }
.endm

.macro Q4_W4_K256_4ROWS_K2
    Q4_W4_K256_2ROWS_K2 v10
    Q4_W4_K256_2ROWS_K2 v11
{ v10 = valign(v11, v10, r2) }
{ v3:2 = vdeal(v10, v10, r7) }
.endm

.macro Q4_W4_K256_16ROWS_K2
    Q4_W4_K256_4ROWS_K2
{ v16 = v2; v18 = v3 }
    Q4_W4_K256_4ROWS_K2
{ v16 = valign(v2, v16, r2) }
{ v18 = valign(v3, v18, r2) }
    Q4_W4_K256_4ROWS_K2
{ v17 = v2; v19 = v3 }
    Q4_W4_K256_4ROWS_K2
{ v17 = valign(v2, v17, r2) }
{ v19 = valign(v3, v19, r2) }
.endm

    .p2align 5
    .globl q4_hvx_gemv_t32_w4_k256_32rows_k2_v81
    .type  q4_hvx_gemv_t32_w4_k256_32rows_k2_v81, @function
q4_hvx_gemv_t32_w4_k256_32rows_k2_v81:
{
    v24 = vmem(r2+#0)
    r13 = memw(r3+#4)                  /* xsum_2x4 */
}
{
    v25 = vmem(r2+#1)
    r3  = memw(r3+#0)                  /* xd_2x4 */
}
{
    v26 = vmem(r2+#2)
    r14 = #4
    r15 = ##0x0F0F0F0F
}
{
    v27 = vmem(r2+#3)
    v31 = vsplat(r15)                  /* pinned 0x0F0F0F0F */
    r2  = #64
    r6  = #-4
}
{ r7 = #-16 }
    /* Half 0: rows 0..15 -> v12, v13 */
    Q4_W4_K256_16ROWS_K2
    Q4_K256_DEC_SR16_V10_V11
{ r7 = #-8 }
    Q4_W4_K256_SCALE_TOK16 v16, v17, v12, 0
    Q4_W4_K256_SCALE_TOK16 v18, v19, v13, 16
    /* Half 1: rows 16..31 -> v16, v18 */
{ r7 = #-16 }
    Q4_W4_K256_16ROWS_K2
    Q4_K256_DEC_SR16_V10_V11
{ r7 = #-8 }
    Q4_W4_K256_SCALE_TOK16 v16, v17, v16, 0
    Q4_W4_K256_SCALE_TOK16 v18, v19, v18, 16
{
    r8 = memw(r29+#0)                  /* out_stride_bytes */
    v0 = valign(v16, v12, r2)
}
{ v1 = valign(v18, v13, r2) }
{ vmemu(r5+#0) = v0; r5 = add(r5, r8) }
{ vmemu(r5+#0) = v1; jumpr r31 }
    .size q4_hvx_gemv_t32_w4_k256_32rows_k2_v81, .-q4_hvx_gemv_t32_w4_k256_32rows_k2_v81

    .p2align 5
    .globl q4_hvx_gemv_t32_w4_k512_32rows_v81
    .type  q4_hvx_gemv_t32_w4_k512_32rows_v81, @function
q4_hvx_gemv_t32_w4_k512_32rows_v81:
{
    allocframe(#16)
}
{
    memd(r29+#0) = r17:16
    r16 = r4                        /* inv_sh */
    r17 = memw(r3+#0)               /* xd_8 */
}
{
    memd(r29+#8) = r19:18
    r18 = memw(r3+#4)               /* xsum_8 */
}
{
    v28 = vmem(r2+#0)               /* xq[0..127] */
    r6 = #-4
    r7 = #-8
    r14 = #4
}
{
    v29 = vmem(r2+#1)               /* xq[128..255] */
    r15 = #32
    r4 = #64                        /* valign Rt in r0..r7 */
}
    /* ---- Pass A: cols 0..255 (groups 0..3) ---- */
    Q4_W4_LOAD_XD_XSUM 0, 0
    /* Rows 0..15 lo */
    Q4_W4_4ROWS_STRIDE v18, 2, 4, 6, 1024
    Q4_W4_4ROWS_STRIDE v19, 2, 4, 6, 1024
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W4_4ROWS_STRIDE v18, 2, 4, 6, 1024
    Q4_W4_4ROWS_STRIDE v19, 2, 4, 6, 1024
{
    v18 = vror(v18, r4)
    v0 = vmem(r1+#0)                /* sr rows 0..7 (8 fp16 each) */
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v1 = vmem(r1+#1)                /* sr rows 8..15 */
    v20.w = vsub(v20.w, v27.w)
}
{
    v3:2 = vdeal(v1, v0, r7)        /* v2=sr_lo[0..15], v3=sr_hi[0..15] */
    v21.w = vadd(v21.w, v21.w)
}
{
    v24 = v3                        /* save sr_hi[0..15] across Pass A */
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v22
    /* Rows 16..31 lo */
    Q4_W4_4ROWS_STRIDE v18, 2, 4, 6, 1024
    Q4_W4_4ROWS_STRIDE v19, 2, 4, 6, 1024
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W4_4ROWS_STRIDE v18, 2, 4, 6, 1024
    Q4_W4_4ROWS_STRIDE v19, 2, 4, 6, 1024
{
    v18 = vror(v18, r4)
    v0 = vmem(r1+#2)                /* sr rows 16..23 */
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v1 = vmem(r1+#3)                /* sr rows 24..31 */
    v20.w = vsub(v20.w, v27.w)
}
{
    v3:2 = vdeal(v1, v0, r7)        /* v2=sr_lo[16..31], v3=sr_hi[16..31] */
    v21.w = vadd(v21.w, v21.w)
}
{
    v25 = v3                        /* save sr_hi[16..31] across Pass A */
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v23
{
    v13:12 = vdeal(v23, v22, r6)
    r0 = add(r0, ##-8064)           /* reset to tile_q0 + 128 (cols 256..511!) */
}
{
    v26.qf32 = vadd(v12.sf, v13.sf)
}
{
    v26.sf = v26.qf32               /* rows 0..31 partial sum (cols 0..255) */
}
    /* ---- Pass B: cols 256..511 (groups 4..7) ---- */
{
    v28 = vmem(r2+#2)               /* xq[256..383] */
}
{
    v29 = vmem(r2+#3)               /* xq[384..511] */
}
    Q4_W4_LOAD_XD_XSUM 16, 16
    /* Rows 0..15 hi */
    Q4_W4_4ROWS_STRIDE v18, 2, 4, 6, 1024
    Q4_W4_4ROWS_STRIDE v19, 2, 4, 6, 1024
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W4_4ROWS_STRIDE v18, 2, 4, 6, 1024
    Q4_W4_4ROWS_STRIDE v19, 2, 4, 6, 1024
{
    v18 = vror(v18, r4)
    v2 = v24                        /* cached sr_hi[0..15] (0 reload!) */
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v20.w = vsub(v20.w, v27.w)
}
{
    v21.w = vadd(v21.w, v21.w)
}
{
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v22
    /* Rows 16..31 hi */
    Q4_W4_4ROWS_STRIDE v18, 2, 4, 6, 1024
    Q4_W4_4ROWS_STRIDE v19, 2, 4, 6, 1024
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W4_4ROWS_STRIDE v18, 2, 4, 6, 1024
    Q4_W4_4ROWS_STRIDE v19, 2, 4, 6, 1024
{
    v18 = vror(v18, r4)
    v2 = v25                        /* cached sr_hi[16..31] (0 reload!) */
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v20.w = vsub(v20.w, v27.w)
}
{
    v21.w = vadd(v21.w, v21.w)
}
{
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v23
{
    v13:12 = vdeal(v23, v22, r6)
}
{
    v0.qf32 = vadd(v12.sf, v13.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v0.sf, v26.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmemu(r5+#0) = v0
}
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    dealloc_return
}
    .size q4_hvx_gemv_t32_w4_k512_32rows_v81, .-q4_hvx_gemv_t32_w4_k512_32rows_v81


/* ===========================================================================
 * ROADMAP C1: Full-tile 32-row fused TILE32 W2_G64, W3_G64, & W6_G64 K=512 GEMV
 *   (Completes 100% TILE32 full-tile 32-row coverage for MoE down_proj [2048x512]!)
 *   - Pins xq, xd*inv_sh, (2^b-1)*xsum, and bitmasks across all 32 rows
 *   - W3 shares hi1 across even+odd pairs (2x less hi-plane BW)
 *   - Reuses Q4_K256_SCALE_REDUCE16 (0-ULP non-FTZ FP16, caches sr_hi Pass A->B)
 *   - Single vmemu store of 32 FP32 outputs, 0 spills, 0 calls, --strict-qf32-phi clean!
 * =========================================================================== */
.macro Q4_T32_4ROW_PYRAMID_CONTIG vdst
    /* Inputs: v4..v7 = r0..r3 g01 vrmpy; v8..v11 = r0..r3 g23 vrmpy.
     * Output: \vdst = [r0g0..r0g3, r1g0..r1g3, r2g0..r2g3, r3g0..r3g3] in lo 64B. */
{
    v13:12 = vdeal(v5, v4, r6)
}
{
    v12.w = vadd(v12.w, v13.w)      /* r0,r1 g01 */
    v15:14 = vdeal(v9, v8, r6)
}
{
    v14.w = vadd(v14.w, v15.w)      /* r0,r1 g23 */
}
{
    v17 = v14
    v15:14 = vdeal(v7, v6, r6)
}
{
    v14.w = vadd(v14.w, v15.w)      /* r2,r3 g01 */
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    v16.w = vadd(v12.w, v13.w)      /* r0..3 g01 */
    v15:14 = vdeal(v11, v10, r6)
}
{
    v14.w = vadd(v14.w, v15.w)      /* r2,r3 g23 */
}
{
    v13:12 = vdeal(v14, v17, r6)
}
{
    v17.w = vadd(v12.w, v13.w)      /* r0..3 g23 */
}
{
    v13:12 = vdeal(v17, v16, r6)
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v13:12 = vdeal(v12, v12, r6)
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v13 = vror(v12, r15)            /* r15 = #32 */
}
{
    v15:14 = vshuff(v13, v12, r7)   /* r7 = #-8 */
}
{
    \vdst = v14
}
.endm

.macro Q4_T32_LOAD_XD_XSUM_MASK xd_off, xs_off, xsum_mul, lo_mask_imm
    /* Builds v30 = [xd0..xd3]*inv_sh x 8, v27 = [xsum_mul*xs0..3] x 8, v31 = vsplat(lo_mask_imm) */
{
    r8 = memw(r17+#\xd_off)
    r9 = memw(r17+#\xd_off+4)
}
{
    r10 = memw(r17+#\xd_off+8)
    r11 = memw(r17+#\xd_off+12)
}
{
    v0 = vsplat(r8)
    v1 = vsplat(r9)
    r8 = memw(r18+#\xs_off)
    r9 = memw(r18+#\xs_off+4)
}
{
    v2 = vsplat(r10)
    v3 = vsplat(r11)
    r10 = memw(r18+#\xs_off+8)
    r11 = memw(r18+#\xs_off+12)
}
{
    v5:4 = vshuff(v1, v0, r6)
    v0 = vsplat(r16)                /* inv_sh */
    r8 = mpyi(r8, #\xsum_mul)
}
{
    v7:6 = vshuff(v3, v2, r6)
    r9 = mpyi(r9, #\xsum_mul)
    r10 = mpyi(r10, #\xsum_mul)
}
{
    v31:30 = vshuff(v6, v4, r7)
    r11 = mpyi(r11, #\xsum_mul)
}
{
    v30.qf32 = vmpy(v30.sf, v0.sf)
}
{
    v30.sf = v30.qf32
    v0 = vsplat(r8)
    v1 = vsplat(r9)
}
{
    v2 = vsplat(r10)
    v3 = vsplat(r11)
}
{
    v5:4 = vshuff(v1, v0, r6)
    r8 = ##\lo_mask_imm
}
{
    v7:6 = vshuff(v3, v2, r6)
    v31 = vsplat(r8)
}
{
    v1:0 = vshuff(v6, v4, r7)
}
{
    v27 = v0
}
.endm

/* ---- W2_G64 K=512 (32 rows, 128B/row lo2, affine 2*dot - 3*xsum) ---- */
.macro Q4_W2_K512_4ROWS_PA vdst
{
    v0 = vmem(r0++#1)               /* r0 */
}
{
    v1 = vmem(r0++#1)               /* r1 */
    v2 = vand(v0, v31)              /* r0 seg0 */
    v3.uh = vlsr(v0.uh, r14)        /* r14 = #2 */
}
{
    v3 = vand(v3, v31)              /* r0 seg1 */
    v4.w = vrmpy(v2.ub, v28.b)
    v2 = vand(v1, v31)              /* r1 seg0 */
}
{
    v8.w = vrmpy(v3.ub, v29.b)
    v3.uh = vlsr(v1.uh, r14)
    v0 = vmem(r0++#1)               /* r2 */
}
{
    v3 = vand(v3, v31)              /* r1 seg1 */
    v5.w = vrmpy(v2.ub, v28.b)
    v1 = vmem(r0++#1)               /* r3 */
}
{
    v9.w = vrmpy(v3.ub, v29.b)
    v2 = vand(v0, v31)              /* r2 seg0 */
    v3.uh = vlsr(v0.uh, r14)
}
{
    v3 = vand(v3, v31)              /* r2 seg1 */
    v6.w = vrmpy(v2.ub, v28.b)
    v2 = vand(v1, v31)              /* r3 seg0 */
}
{
    v10.w = vrmpy(v3.ub, v29.b)
    v3.uh = vlsr(v1.uh, r14)
}
{
    v3 = vand(v3, v31)              /* r3 seg1 */
    v7.w = vrmpy(v2.ub, v28.b)
}
{
    v11.w = vrmpy(v3.ub, v29.b)
}
    Q4_T32_4ROW_PYRAMID_CONTIG \vdst
.endm

.macro Q4_W2_K512_4ROWS_PB vdst
    /* Pass B: seg2 = (lo>>4)&3 (r20=#4), seg3 = (lo>>6)&3 (r21=#6) */
{
    v0 = vmem(r0++#1)
}
{
    v1 = vmem(r0++#1)
    v2.uh = vlsr(v0.uh, r20)
    v3.uh = vlsr(v0.uh, r21)
}
{
    v2 = vand(v2, v31)
    v3 = vand(v3, v31)
}
{
    v4.w = vrmpy(v2.ub, v28.b)
    v2.uh = vlsr(v1.uh, r20)
}
{
    v8.w = vrmpy(v3.ub, v29.b)
    v3.uh = vlsr(v1.uh, r21)
    v0 = vmem(r0++#1)
}
{
    v2 = vand(v2, v31)
    v3 = vand(v3, v31)
    v1 = vmem(r0++#1)
}
{
    v5.w = vrmpy(v2.ub, v28.b)
    v2.uh = vlsr(v0.uh, r20)
}
{
    v9.w = vrmpy(v3.ub, v29.b)
    v3.uh = vlsr(v0.uh, r21)
}
{
    v2 = vand(v2, v31)
    v3 = vand(v3, v31)
}
{
    v6.w = vrmpy(v2.ub, v28.b)
    v2.uh = vlsr(v1.uh, r20)
}
{
    v10.w = vrmpy(v3.ub, v29.b)
    v3.uh = vlsr(v1.uh, r21)
}
{
    v2 = vand(v2, v31)
    v3 = vand(v3, v31)
}
{
    v7.w = vrmpy(v2.ub, v28.b)
}
{
    v11.w = vrmpy(v3.ub, v29.b)
}
    Q4_T32_4ROW_PYRAMID_CONTIG \vdst
.endm

    .p2align 5
    .globl q4_hvx_gemv_t32_w2_k512_32rows_v81
    .type  q4_hvx_gemv_t32_w2_k512_32rows_v81, @function
q4_hvx_gemv_t32_w2_k512_32rows_v81:
{
    allocframe(#24)
}
{
    memd(r29+#0) = r17:16
    r16 = r4                        /* inv_sh */
    r17 = memw(r3+#0)               /* xd_8 */
}
{
    memd(r29+#8) = r19:18
    r18 = memw(r3+#4)               /* xsum_8 */
}
{
    memd(r29+#16) = r21:20
    r20 = #4
    r21 = #6
}
{
    v28 = vmem(r2+#0)
    r6 = #-4
    r7 = #-8
    r14 = #2
}
{
    v29 = vmem(r2+#1)
    r15 = #32
    r4 = #64
}
    /* ---- Pass A: cols 0..255 ---- */
    Q4_T32_LOAD_XD_XSUM_MASK 0, 0, 3, 0x03030303
    Q4_W2_K512_4ROWS_PA v18
    Q4_W2_K512_4ROWS_PA v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W2_K512_4ROWS_PA v18
    Q4_W2_K512_4ROWS_PA v19
{
    v18 = vror(v18, r4)
    v0 = vmem(r1+#0)
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v1 = vmem(r1+#1)
    v20.w = vsub(v20.w, v27.w)
}
{
    v3:2 = vdeal(v1, v0, r7)
    v21.w = vadd(v21.w, v21.w)
}
{
    v24 = v3
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v22
    Q4_W2_K512_4ROWS_PA v18
    Q4_W2_K512_4ROWS_PA v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W2_K512_4ROWS_PA v18
    Q4_W2_K512_4ROWS_PA v19
{
    v18 = vror(v18, r4)
    v0 = vmem(r1+#2)
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v1 = vmem(r1+#3)
    v20.w = vsub(v20.w, v27.w)
}
{
    v3:2 = vdeal(v1, v0, r7)
    v21.w = vadd(v21.w, v21.w)
}
{
    v25 = v3
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v23
{
    v13:12 = vdeal(v23, v22, r6)
    r0 = add(r0, ##-4096)           /* rewind to tile_q0 */
}
{
    v26.qf32 = vadd(v12.sf, v13.sf)
}
{
    v26.sf = v26.qf32
}
    /* ---- Pass B: cols 256..511 ---- */
{
    v28 = vmem(r2+#2)
}
{
    v29 = vmem(r2+#3)
}
    Q4_T32_LOAD_XD_XSUM_MASK 16, 16, 3, 0x03030303
    Q4_W2_K512_4ROWS_PB v18
    Q4_W2_K512_4ROWS_PB v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W2_K512_4ROWS_PB v18
    Q4_W2_K512_4ROWS_PB v19
{
    v18 = vror(v18, r4)
    v2 = v24
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v20.w = vsub(v20.w, v27.w)
}
{
    v21.w = vadd(v21.w, v21.w)
}
{
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v22
    Q4_W2_K512_4ROWS_PB v18
    Q4_W2_K512_4ROWS_PB v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W2_K512_4ROWS_PB v18
    Q4_W2_K512_4ROWS_PB v19
{
    v18 = vror(v18, r4)
    v2 = v25
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v20.w = vsub(v20.w, v27.w)
}
{
    v21.w = vadd(v21.w, v21.w)
}
{
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v23
{
    v13:12 = vdeal(v23, v22, r6)
}
{
    v0.qf32 = vadd(v12.sf, v13.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v0.sf, v26.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmemu(r5+#0) = v0
}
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
    .size q4_hvx_gemv_t32_w2_k512_32rows_v81, .-q4_hvx_gemv_t32_w2_k512_32rows_v81

/* ---- W3_G64 K=512 (32 rows, 128B/row lo2 + 128B/2-row shared hi1, affine 2*dot - 7*xsum) ---- */
/* v31 = 0x03030303, v23 = 0x04040404, r14 = #4, r20 = #2, r21 = #1, r19 = hi_ptr */
.macro Q4_W3_K512_4ROWS_PA vdst
    /* Pair 0 (r0=even, r1=odd sharing v14=hi_pair0) */
{
    v0 = vmem(r0++#1)               /* r0 lo */
}
{
    v1 = vmem(r0++#1)               /* r1 lo */
}
{
    v14 = vmem(r19++#1)             /* hi pair 0 */
    v2 = vand(v0, v31)              /* r0 seg0 lo */
    v3.uh = vlsr(v0.uh, r20)        /* r0 seg1 lo (>>2) */
}
{
    v15.uh = vlsr(v14.uh, r14)      /* r1 hi -> [3:0] (>>4) */
    v3 = vand(v3, v31)
    v12.h = vasl(v14.h, r20)        /* r0 seg0 hi (<<2) */
}
{
    v13.h = vasl(v14.h, r21)        /* r0 seg1 hi (<<1) */
    v12 = vand(v12, v23)
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)               /* r0 seg0 */
}
{
    v3 = vor(v3, v13)               /* r0 seg1 */
    v4.w = vrmpy(v2.ub, v28.b)      /* r0 g01 */
    v2 = vand(v1, v31)              /* r1 seg0 lo */
}
{
    v8.w = vrmpy(v3.ub, v29.b)      /* r0 g23 */
    v3.uh = vlsr(v1.uh, r20)        /* r1 seg1 lo */
    v12.h = vasl(v15.h, r20)        /* r1 seg0 hi */
}
{
    v13.h = vasl(v15.h, r21)        /* r1 seg1 hi */
    v3 = vand(v3, v31)
    v12 = vand(v12, v23)
    v0 = vmem(r0++#1)               /* r2 lo */
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)               /* r1 seg0 */
    v1 = vmem(r0++#1)               /* r3 lo */
}
{
    v3 = vor(v3, v13)               /* r1 seg1 */
    v5.w = vrmpy(v2.ub, v28.b)      /* r1 g01 */
    v14 = vmem(r19++#1)             /* hi pair 1 */
}
{
    v9.w = vrmpy(v3.ub, v29.b)      /* r1 g23 */
    v2 = vand(v0, v31)              /* r2 seg0 lo */
    v3.uh = vlsr(v0.uh, r20)        /* r2 seg1 lo */
}
{
    v15.uh = vlsr(v14.uh, r14)      /* r3 hi -> [3:0] */
    v3 = vand(v3, v31)
    v12.h = vasl(v14.h, r20)        /* r2 seg0 hi */
}
{
    v13.h = vasl(v14.h, r21)        /* r2 seg1 hi */
    v12 = vand(v12, v23)
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)               /* r2 seg0 */
}
{
    v3 = vor(v3, v13)               /* r2 seg1 */
    v6.w = vrmpy(v2.ub, v28.b)      /* r2 g01 */
    v2 = vand(v1, v31)              /* r3 seg0 lo */
}
{
    v10.w = vrmpy(v3.ub, v29.b)     /* r2 g23 */
    v3.uh = vlsr(v1.uh, r20)        /* r3 seg1 lo */
    v12.h = vasl(v15.h, r20)        /* r3 seg0 hi */
}
{
    v13.h = vasl(v15.h, r21)        /* r3 seg1 hi */
    v3 = vand(v3, v31)
    v12 = vand(v12, v23)
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)               /* r3 seg0 */
}
{
    v3 = vor(v3, v13)               /* r3 seg1 */
    v7.w = vrmpy(v2.ub, v28.b)      /* r3 g01 */
}
{
    v11.w = vrmpy(v3.ub, v29.b)     /* r3 g23 */
}
    Q4_T32_4ROW_PYRAMID_CONTIG \vdst
.endm

.macro Q4_W3_K512_4ROWS_PB vdst
    /* Pass B: seg2 = ((lo>>4)&3) | (hi&4), seg3 = ((lo>>6)&3) | ((hi>>1)&4) */
{
    v0 = vmem(r0++#1)
}
{
    v1 = vmem(r0++#1)
    v2.uh = vlsr(v0.uh, r14)        /* r0 lo>>4 */
}
{
    v14 = vmem(r19++#1)             /* hi pair 0 */
    v3.uh = vlsr(v2.uh, r20)        /* r0 lo>>6 */
    v2 = vand(v2, v31)
}
{
    v15.uh = vlsr(v14.uh, r14)      /* r1 hi -> [3:0] */
    v3 = vand(v3, v31)
    v12 = vand(v14, v23)            /* r0 seg2 hi */
    v13.uh = vlsr(v14.uh, r21)      /* r0 hi>>1 */
}
{
    v13 = vand(v13, v23)            /* r0 seg3 hi */
    v2 = vor(v2, v12)               /* r0 seg2 */
}
{
    v3 = vor(v3, v13)               /* r0 seg3 */
    v4.w = vrmpy(v2.ub, v28.b)      /* r0 g45 */
    v2.uh = vlsr(v1.uh, r14)        /* r1 lo>>4 */
}
{
    v8.w = vrmpy(v3.ub, v29.b)      /* r0 g67 */
    v3.uh = vlsr(v2.uh, r20)        /* r1 lo>>6 */
    v2 = vand(v2, v31)
    v0 = vmem(r0++#1)               /* r2 lo */
}
{
    v3 = vand(v3, v31)
    v12 = vand(v15, v23)            /* r1 seg2 hi */
    v13.uh = vlsr(v15.uh, r21)      /* r1 hi>>1 */
    v1 = vmem(r0++#1)               /* r3 lo */
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)               /* r1 seg2 */
    v14 = vmem(r19++#1)             /* hi pair 1 */
}
{
    v3 = vor(v3, v13)               /* r1 seg3 */
    v5.w = vrmpy(v2.ub, v28.b)      /* r1 g45 */
    v2.uh = vlsr(v0.uh, r14)        /* r2 lo>>4 */
}
{
    v9.w = vrmpy(v3.ub, v29.b)      /* r1 g67 */
    v3.uh = vlsr(v2.uh, r20)        /* r2 lo>>6 */
    v2 = vand(v2, v31)
}
{
    v15.uh = vlsr(v14.uh, r14)      /* r3 hi -> [3:0] */
    v3 = vand(v3, v31)
    v12 = vand(v14, v23)            /* r2 seg2 hi */
    v13.uh = vlsr(v14.uh, r21)
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)               /* r2 seg2 */
}
{
    v3 = vor(v3, v13)               /* r2 seg3 */
    v6.w = vrmpy(v2.ub, v28.b)      /* r2 g45 */
    v2.uh = vlsr(v1.uh, r14)        /* r3 lo>>4 */
}
{
    v10.w = vrmpy(v3.ub, v29.b)     /* r2 g67 */
    v3.uh = vlsr(v2.uh, r20)        /* r3 lo>>6 */
    v2 = vand(v2, v31)
}
{
    v3 = vand(v3, v31)
    v12 = vand(v15, v23)            /* r3 seg2 hi */
    v13.uh = vlsr(v15.uh, r21)
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)               /* r3 seg2 */
}
{
    v3 = vor(v3, v13)               /* r3 seg3 */
    v7.w = vrmpy(v2.ub, v28.b)      /* r3 g45 */
}
{
    v11.w = vrmpy(v3.ub, v29.b)     /* r3 g67 */
}
    Q4_T32_4ROW_PYRAMID_CONTIG \vdst
.endm

    .p2align 5
    .globl q4_hvx_gemv_t32_w3_k512_32rows_v81
    .type  q4_hvx_gemv_t32_w3_k512_32rows_v81, @function
q4_hvx_gemv_t32_w3_k512_32rows_v81:
    /* (lo0, sr0, xq_512, p_hi_xd_xs[3], inv_sh, y_out_32) */
{
    allocframe(#24)
}
{
    memd(r29+#0) = r17:16
    r16 = r4                        /* inv_sh */
}
{
    memd(r29+#8) = r19:18
    r17 = memw(r3+#4)               /* xd_8 */
}
{
    memd(r29+#16) = r21:20
    r18 = memw(r3+#8)               /* xsum_8 */
}
{
    r19 = memw(r3+#0)               /* hi/h2 ptr */
}
{
    r20 = #2
    r21 = #1
    r6 = #-4
    r7 = #-8
}
{
    v28 = vmem(r2+#0)
    r14 = #4
}
{
    v29 = vmem(r2+#1)
    r15 = #32
    r4 = #64
}
    /* ---- Pass A: cols 0..255 ---- */
    Q4_T32_LOAD_XD_XSUM_MASK 0, 0, 7, 0x03030303
{
    r8 = ##0x04040404
}
{
    v23 = vsplat(r8)                /* survives all 32 rows until final REDUCE16 v23! */
}
    Q4_W3_K512_4ROWS_PA v18
    Q4_W3_K512_4ROWS_PA v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W3_K512_4ROWS_PA v18
    Q4_W3_K512_4ROWS_PA v19
{
    v18 = vror(v18, r4)
    v0 = vmem(r1+#0)
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v1 = vmem(r1+#1)
    v20.w = vsub(v20.w, v27.w)
}
{
    v3:2 = vdeal(v1, v0, r7)
    v21.w = vadd(v21.w, v21.w)
}
{
    v24 = v3
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v22
    Q4_W3_K512_4ROWS_PA v18
    Q4_W3_K512_4ROWS_PA v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W3_K512_4ROWS_PA v18
    Q4_W3_K512_4ROWS_PA v19
{
    v18 = vror(v18, r4)
    v0 = vmem(r1+#2)
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v1 = vmem(r1+#3)
    v20.w = vsub(v20.w, v27.w)
}
{
    v3:2 = vdeal(v1, v0, r7)
    v21.w = vadd(v21.w, v21.w)
}
{
    v25 = v3
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v23
{
    v13:12 = vdeal(v23, v22, r6)
    r0 = add(r0, ##-4096)
}
{
    v26.qf32 = vadd(v12.sf, v13.sf)
    r19 = add(r19, ##-2048)
}
{
    v26.sf = v26.qf32
}
    /* ---- Pass B: cols 256..511 ---- */
{
    v28 = vmem(r2+#2)
}
{
    v29 = vmem(r2+#3)
}
    Q4_T32_LOAD_XD_XSUM_MASK 16, 16, 7, 0x03030303
{
    r8 = ##0x04040404
}
{
    v23 = vsplat(r8)
}
    Q4_W3_K512_4ROWS_PB v18
    Q4_W3_K512_4ROWS_PB v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W3_K512_4ROWS_PB v18
    Q4_W3_K512_4ROWS_PB v19
{
    v18 = vror(v18, r4)
    v2 = v24
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v20.w = vsub(v20.w, v27.w)
}
{
    v21.w = vadd(v21.w, v21.w)
}
{
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v22
    Q4_W3_K512_4ROWS_PB v18
    Q4_W3_K512_4ROWS_PB v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W3_K512_4ROWS_PB v18
    Q4_W3_K512_4ROWS_PB v19
{
    v18 = vror(v18, r4)
    v2 = v25
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v20.w = vsub(v20.w, v27.w)
}
{
    v21.w = vadd(v21.w, v21.w)
}
{
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v23
{
    v13:12 = vdeal(v23, v22, r6)
}
{
    v0.qf32 = vadd(v12.sf, v13.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v0.sf, v26.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmemu(r5+#0) = v0
}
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
    .size q4_hvx_gemv_t32_w3_k512_32rows_v81, .-q4_hvx_gemv_t32_w3_k512_32rows_v81

/* ---- W6_G64 K=512 (32 rows, 256B/row l4 + 128B/row h2, affine 2*dot - 63*xsum) ---- */
/* v31 = 0x0F0F0F0F, v23 = 0x30303030, r14 = #4, r20 = #2, r19 = h2_ptr */
.macro Q4_W6_K512_4ROWS_PA vdst
    /* Pass A: l4 at r0+#0,#2,#4,#6 (r0+=1024); h2 at r19++#1 */
{
    v0 = vmem(r0+#0)
}
{
    v14 = vmem(r19++#1)
    v2 = vand(v0, v31)
    v3.uh = vlsr(v0.uh, r14)
}
{
    v3 = vand(v3, v31)
    v12.h = vasl(v14.h, r14)        /* h2<<4 -> [5:4] */
    v13.h = vasl(v14.h, r20)        /* h2<<2 -> [5:4] */
}
{
    v12 = vand(v12, v23)
    v13 = vand(v13, v23)
    v1 = vmem(r0+#2)
}
{
    v2 = vor(v2, v12)               /* r0 seg0 */
    v3 = vor(v3, v13)               /* r0 seg1 */
    v14 = vmem(r19++#1)
}
{
    v4.w = vrmpy(v2.ub, v28.b)      /* r0 g01 */
    v2 = vand(v1, v31)              /* r1 seg0 lo */
}
{
    v8.w = vrmpy(v3.ub, v29.b)      /* r0 g23 */
    v3.uh = vlsr(v1.uh, r14)        /* r1 seg1 lo */
    v12.h = vasl(v14.h, r14)
}
{
    v3 = vand(v3, v31)
    v13.h = vasl(v14.h, r20)
    v12 = vand(v12, v23)
    v0 = vmem(r0+#4)
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)               /* r1 seg0 */
    v1 = vmem(r0+#6)
    r0 = add(r0, #1024)
}
{
    v3 = vor(v3, v13)               /* r1 seg1 */
    v5.w = vrmpy(v2.ub, v28.b)      /* r1 g01 */
    v14 = vmem(r19++#1)
}
{
    v9.w = vrmpy(v3.ub, v29.b)      /* r1 g23 */
    v2 = vand(v0, v31)              /* r2 seg0 lo */
    v3.uh = vlsr(v0.uh, r14)
}
{
    v3 = vand(v3, v31)
    v12.h = vasl(v14.h, r14)
    v13.h = vasl(v14.h, r20)
}
{
    v12 = vand(v12, v23)
    v13 = vand(v13, v23)
}
{
    v2 = vor(v2, v12)               /* r2 seg0 */
    v3 = vor(v3, v13)               /* r2 seg1 */
    v14 = vmem(r19++#1)
}
{
    v6.w = vrmpy(v2.ub, v28.b)      /* r2 g01 */
    v2 = vand(v1, v31)              /* r3 seg0 lo */
}
{
    v10.w = vrmpy(v3.ub, v29.b)     /* r2 g23 */
    v3.uh = vlsr(v1.uh, r14)
    v12.h = vasl(v14.h, r14)
}
{
    v3 = vand(v3, v31)
    v13.h = vasl(v14.h, r20)
    v12 = vand(v12, v23)
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)               /* r3 seg0 */
}
{
    v3 = vor(v3, v13)               /* r3 seg1 */
    v7.w = vrmpy(v2.ub, v28.b)      /* r3 g01 */
}
{
    v11.w = vrmpy(v3.ub, v29.b)     /* r3 g23 */
}
    Q4_T32_4ROW_PYRAMID_CONTIG \vdst
.endm

.macro Q4_W6_K512_4ROWS_PB vdst
    /* Pass B: seg2 = (l4&0x0F)|(h2&0x30), seg3 = ((l4>>4)&0x0F)|((h2>>2)&0x30) */
{
    v0 = vmem(r0+#0)
}
{
    v14 = vmem(r19++#1)
    v2 = vand(v0, v31)
    v3.uh = vlsr(v0.uh, r14)
}
{
    v3 = vand(v3, v31)
    v12 = vand(v14, v23)            /* seg2 hi */
    v13.uh = vlsr(v14.uh, r20)      /* h2>>2 */
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)               /* r0 seg2 */
    v1 = vmem(r0+#2)
}
{
    v3 = vor(v3, v13)               /* r0 seg3 */
    v4.w = vrmpy(v2.ub, v28.b)
    v14 = vmem(r19++#1)
}
{
    v8.w = vrmpy(v3.ub, v29.b)
    v2 = vand(v1, v31)
    v3.uh = vlsr(v1.uh, r14)
}
{
    v3 = vand(v3, v31)
    v12 = vand(v14, v23)
    v13.uh = vlsr(v14.uh, r20)
    v0 = vmem(r0+#4)
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)
    v1 = vmem(r0+#6)
    r0 = add(r0, #1024)
}
{
    v3 = vor(v3, v13)
    v5.w = vrmpy(v2.ub, v28.b)
    v14 = vmem(r19++#1)
}
{
    v9.w = vrmpy(v3.ub, v29.b)
    v2 = vand(v0, v31)
    v3.uh = vlsr(v0.uh, r14)
}
{
    v3 = vand(v3, v31)
    v12 = vand(v14, v23)
    v13.uh = vlsr(v14.uh, r20)
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)
    v14 = vmem(r19++#1)
}
{
    v3 = vor(v3, v13)
    v6.w = vrmpy(v2.ub, v28.b)
}
{
    v10.w = vrmpy(v3.ub, v29.b)
    v2 = vand(v1, v31)
    v3.uh = vlsr(v1.uh, r14)
}
{
    v3 = vand(v3, v31)
    v12 = vand(v14, v23)
    v13.uh = vlsr(v14.uh, r20)
}
{
    v13 = vand(v13, v23)
    v2 = vor(v2, v12)
}
{
    v3 = vor(v3, v13)
    v7.w = vrmpy(v2.ub, v28.b)
}
{
    v11.w = vrmpy(v3.ub, v29.b)
}
    Q4_T32_4ROW_PYRAMID_CONTIG \vdst
.endm

    .p2align 5
    .globl q4_hvx_gemv_t32_w6_k512_32rows_v81
    .type  q4_hvx_gemv_t32_w6_k512_32rows_v81, @function
q4_hvx_gemv_t32_w6_k512_32rows_v81:
    /* (l4_0, sr0, xq_512, p_h2_xd_xs[3], inv_sh, y_out_32) */
{
    allocframe(#24)
}
{
    memd(r29+#0) = r17:16
    r16 = r4                        /* inv_sh */
}
{
    memd(r29+#8) = r19:18
    r17 = memw(r3+#4)               /* xd_8 */
}
{
    memd(r29+#16) = r21:20
    r18 = memw(r3+#8)               /* xsum_8 */
}
{
    r19 = memw(r3+#0)               /* h2_0 */
}
{
    r20 = #2
    r6 = #-4
    r7 = #-8
    r14 = #4
}
{
    v28 = vmem(r2+#0)
    r15 = #32
    r4 = #64
}
{
    v29 = vmem(r2+#1)
}
    /* ---- Pass A: cols 0..255 ---- */
    Q4_T32_LOAD_XD_XSUM_MASK 0, 0, 63, 0x0F0F0F0F
{
    r8 = ##0x30303030
}
{
    v23 = vsplat(r8)
}
    Q4_W6_K512_4ROWS_PA v18
    Q4_W6_K512_4ROWS_PA v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W6_K512_4ROWS_PA v18
    Q4_W6_K512_4ROWS_PA v19
{
    v18 = vror(v18, r4)
    v0 = vmem(r1+#0)
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v1 = vmem(r1+#1)
    v20.w = vsub(v20.w, v27.w)
}
{
    v3:2 = vdeal(v1, v0, r7)
    v21.w = vadd(v21.w, v21.w)
}
{
    v24 = v3
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v22
    Q4_W6_K512_4ROWS_PA v18
    Q4_W6_K512_4ROWS_PA v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W6_K512_4ROWS_PA v18
    Q4_W6_K512_4ROWS_PA v19
{
    v18 = vror(v18, r4)
    v0 = vmem(r1+#2)
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v1 = vmem(r1+#3)
    v20.w = vsub(v20.w, v27.w)
}
{
    v3:2 = vdeal(v1, v0, r7)
    v21.w = vadd(v21.w, v21.w)
}
{
    v25 = v3
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v23
{
    v13:12 = vdeal(v23, v22, r6)
    r0 = add(r0, ##-8064)           /* reset to l4_0 + 128 (cols 256..511!) */
}
{
    v26.qf32 = vadd(v12.sf, v13.sf)
    r19 = add(r19, ##-4096)         /* rewind h2_0 */
}
{
    v26.sf = v26.qf32
}
    /* ---- Pass B: cols 256..511 ---- */
{
    v28 = vmem(r2+#2)
}
{
    v29 = vmem(r2+#3)
}
    Q4_T32_LOAD_XD_XSUM_MASK 16, 16, 63, 0x0F0F0F0F
{
    r8 = ##0x30303030
}
{
    v23 = vsplat(r8)
}
    Q4_W6_K512_4ROWS_PB v18
    Q4_W6_K512_4ROWS_PB v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W6_K512_4ROWS_PB v18
    Q4_W6_K512_4ROWS_PB v19
{
    v18 = vror(v18, r4)
    v2 = v24
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v20.w = vsub(v20.w, v27.w)
}
{
    v21.w = vadd(v21.w, v21.w)
}
{
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v22
    Q4_W6_K512_4ROWS_PB v18
    Q4_W6_K512_4ROWS_PB v19
{
    v18 = vror(v18, r4)
}
{
    v20 = valign(v19, v18, r4)
}
    Q4_W6_K512_4ROWS_PB v18
    Q4_W6_K512_4ROWS_PB v19
{
    v18 = vror(v18, r4)
    v2 = v25
    v20.w = vadd(v20.w, v20.w)
}
{
    v21 = valign(v19, v18, r4)
    v20.w = vsub(v20.w, v27.w)
}
{
    v21.w = vadd(v21.w, v21.w)
}
{
    v21.w = vsub(v21.w, v27.w)
}
    Q4_K256_SCALE_REDUCE16 v23
{
    v13:12 = vdeal(v23, v22, r6)
}
{
    v0.qf32 = vadd(v12.sf, v13.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v0.sf, v26.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmemu(r5+#0) = v0
}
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
    .size q4_hvx_gemv_t32_w6_k512_32rows_v81, .-q4_hvx_gemv_t32_w6_k512_32rows_v81


/* ===========================================================================
 * Arm 23a (WAVE6_P12_AND_LOOPED_SPEC.md §1.2): Lossless 12-bit BF16 (LLM-Fold12
 * HVX_P12_BF16) 2x vlut32 + direct vshuff(-2) BF16->FP32 GEMV kernel!
 *
 * float q4_hvx_dot_p12_f32_v81(const uint8_t *sm_128b,     // r0: [K] sign|mant, sm==0 on code==15
 *                              const uint8_t *ex_128b,     // r1: [K/2] EX_SPLIT256 nibbles
 *                              const uint8_t *vlut_256b,   // r2: [0..127]=lut_hi_v128, [128..255]=lut_lo_v128
 *                              const float   *x_f32_128b,  // r3: [K] FP32 activations (128B aligned)
 *                              uint32_t       n_elems);    // r4: K (multiple of 256)
 *
 *   - 2 single vmem loads for pre-replicated vlut32 tables (0 runtime vshuff!).
 *   - EX_SPLIT256: lo nibble aligns 1:1 with sm[0..127], hi nibble 1:1 with sm[128..255]
 *     (0 even/odd vdeal/vshuff permutes!).
 *   - ZERO_SM_ON_15 + lut[15]==0: branchless exact +0.0f on escape lanes (0 vcmp/vmux!).
 *   - Direct lossless BF16->FP32 via vshuff(v_bf, v_zero, #-2) (2 ops vs 6 ops!).
 *   - 0 B stack frame, 0 spills, 0 calls, NG-ISA-01/11 & --strict-qf32-phi clean.
 * =========================================================================== */
    .p2align 5
    .globl q4_hvx_dot_p12_f32_v81
    .type  q4_hvx_dot_p12_f32_v81, @function
q4_hvx_dot_p12_f32_v81:
{
    r8 = lsr(r4, #8)                /* n_256 = n_elems / 256 */
    p0 = cmp.gtu(r4, #255)
    v0 = #0
    v1 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
    v2 = #0
    v3 = #0
}
{
    v24 = vmem(r2+#0)               /* pre-replicated lut_hi_v128 */
    r9 = ##0x0F0F0F0F
}
{
    v25 = vmem(r2+#1)               /* pre-replicated lut_lo_v128 */
    r10 = ##0x80808080
    v26 = vsplat(r9)                /* 0x0F mask */
}
{
    r11 = ##0x7F7F7F7F
    v27 = vsplat(r10)               /* 0x80 sign mask */
    v29 = #0                        /* zero vector for direct BF16->FP32 vshuff(-2) */
}
{
    v28 = vsplat(r11)               /* 0x7F mantissa mask */
    r4 = #4                         /* hi-nibble shift */
    r5 = #-1                        /* byte interleave (lo, hi -> BF16) */
    r6 = #-2                        /* halfword interleave (0, BF16 -> FP32) */
}
{
    r7 = #0                         /* vlut32 bank selector / vextract lane 0 */
    loop0(.Lp12_dot_loop, r8)
}
    .falign
.Lp12_dot_loop:
{
    v4 = vmem(r1++#1)               /* ex[0..127] (lo=c0[0..127], hi=c1[128..255]) */
}
{
    v5 = vmem(r0++#1)               /* sm0[0..127] */
    v6 = vand(v4, v26)              /* c0[0..127] */
    v7.uh = vlsr(v4.uh, r4)         /* c1 >> 4 */
}
{
    v8 = vmem(r3++#1)               /* x[0..31] */
    v7 = vand(v7, v26)              /* c1[128..255] */
    v10.b = vlut32(v6.b, v24.b, r7) /* ehi0[0..127] */
}
{
    v9 = vmem(r3++#1)               /* x[32..63] */
    v11.b = vlut32(v6.b, v25.b, r7) /* elo0[0..127] */
    v12 = vand(v5, v27)             /* sign0 */
    v13 = vand(v5, v28)             /* man0 */
}
{
    v14 = vmem(r3++#1)              /* x[64..95] */
    v12 = vor(v12, v10)             /* bf_hi0 */
    v13 = vor(v13, v11)             /* bf_lo0 */
}
{
    v15 = vmem(r3++#1)              /* x[96..127] */
    v17:16 = vshuff(v12, v13, r5)   /* v16=bf0[0..63], v17=bf0[64..127] */
}
{
    v5 = vmem(r0++#1)               /* sm1[128..255] */
    v19:18 = vshuff(v16, v29, r6)   /* v18=w[0..31], v19=w[32..63] FP32 */
}
{
    v21:20 = vshuff(v17, v29, r6)   /* v20=w[64..95], v21=w[96..127] FP32 */
    v22.qf32 = vmpy(v18.sf, v8.sf)
}
{
    v10.b = vlut32(v7.b, v24.b, r7) /* ehi1[128..255] */
    v23.qf32 = vmpy(v19.sf, v9.sf)
    v0.qf32 = vadd(v0.qf32, v22.qf32)
}
{
    v11.b = vlut32(v7.b, v25.b, r7) /* elo1[128..255] */
    v22.qf32 = vmpy(v20.sf, v14.sf)
    v1.qf32 = vadd(v1.qf32, v23.qf32)
}
{
    v8 = vmem(r3++#1)               /* x[128..159] */
    v23.qf32 = vmpy(v21.sf, v15.sf)
    v2.qf32 = vadd(v2.qf32, v22.qf32)
}
{
    v9 = vmem(r3++#1)               /* x[160..191] */
    v3.qf32 = vadd(v3.qf32, v23.qf32)
    v12 = vand(v5, v27)             /* sign1 */
    v13 = vand(v5, v28)             /* man1 */
}
{
    v14 = vmem(r3++#1)              /* x[192..223] */
    v12 = vor(v12, v10)             /* bf_hi1 */
    v13 = vor(v13, v11)             /* bf_lo1 */
}
{
    v15 = vmem(r3++#1)              /* x[224..255] */
    v17:16 = vshuff(v12, v13, r5)   /* v16=bf1[0..63], v17=bf1[64..127] */
}
{
    v19:18 = vshuff(v16, v29, r6)   /* v18=w[128..159], v19=w[160..191] FP32 */
}
{
    v21:20 = vshuff(v17, v29, r6)   /* v20=w[192..223], v21=w[224..255] FP32 */
    v22.qf32 = vmpy(v18.sf, v8.sf)
}
{
    v23.qf32 = vmpy(v19.sf, v9.sf)
    v0.qf32 = vadd(v0.qf32, v22.qf32)
}
{
    v22.qf32 = vmpy(v20.sf, v14.sf)
    v1.qf32 = vadd(v1.qf32, v23.qf32)
}
{
    v23.qf32 = vmpy(v21.sf, v15.sf)
    v2.qf32 = vadd(v2.qf32, v22.qf32)
}
{
    v3.qf32 = vadd(v3.qf32, v23.qf32)
}:endloop0
    /* Normalize all 4 qf32 accumulators to sf BEFORE merge & vror tree (NG-ISA-11)! */
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    r6 = #64
}
{
    v2.qf32 = vadd(v2.sf, v3.sf)
    v0.sf = v0.qf32
}
{
    v2.sf = v2.qf32
}
{
    v0.qf32 = vadd(v0.sf, v2.sf)
}
{
    v0.sf = v0.qf32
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
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    r0 = vextract(v0, r7)
}
{
    jumpr r31
}
    .size q4_hvx_dot_p12_f32_v81, .-q4_hvx_dot_p12_f32_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_p12_to_bf16_v81(uint16_t *dst_bf16_128b, const uint8_t *sm_128b,
 *                             const uint8_t *ex_128b, const uint8_t *vlut_256b,
 *                             uint32_t n_elems);
 *   Lossless 0-ULP HVX_P12_BF16 -> BF16 decode (EX_SPLIT256 + ZERO_SM_ON_15).
 *   0 B stack frame, 0 spills, 0 calls.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_p12_to_bf16_v81
    .type  q4_hvx_p12_to_bf16_v81, @function
q4_hvx_p12_to_bf16_v81:
{
    r8 = lsr(r4, #8)
    p0 = cmp.gtu(r4, #255)
    if (!p0.new) jumpr:nt r31
}
{
    v24 = vmem(r3+#0)               /* lut_hi_v128 */
    r9 = ##0x0F0F0F0F
}
{
    v25 = vmem(r3+#1)               /* lut_lo_v128 */
    r10 = ##0x80808080
    v26 = vsplat(r9)
}
{
    r11 = ##0x7F7F7F7F
    v27 = vsplat(r10)
    r4 = #4
}
{
    v28 = vsplat(r11)
    r5 = #-1
    r7 = #0
    loop0(.Lp12_bf16_loop, r8)
}
    .falign
.Lp12_bf16_loop:
{
    v4 = vmem(r2++#1)               /* ex[0..127] */
}
{
    v5 = vmem(r1++#1)               /* sm0[0..127] */
    v6 = vand(v4, v26)
    v7.uh = vlsr(v4.uh, r4)
}
{
    v10.b = vlut32(v6.b, v24.b, r7)
    v7 = vand(v7, v26)
    v12 = vand(v5, v27)
    v13 = vand(v5, v28)
}
{
    v11.b = vlut32(v6.b, v25.b, r7)
    v5 = vmem(r1++#1)               /* sm1[128..255] */
    v12 = vor(v12, v10)
}
{
    v13 = vor(v13, v11)
    v10.b = vlut32(v7.b, v24.b, r7)
}
{
    v17:16 = vshuff(v12, v13, r5)
    v12 = vand(v5, v27)
    v13 = vand(v5, v28)
}
{
    vmem(r0++#1) = v16
    v11.b = vlut32(v7.b, v25.b, r7)
    v12 = vor(v12, v10)
}
{
    vmem(r0++#1) = v17
    v13 = vor(v13, v11)
}
{
    v17:16 = vshuff(v12, v13, r5)
}
{
    vmem(r0++#1) = v16
}
{
    vmem(r0++#1) = v17
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_p12_to_bf16_v81, .-q4_hvx_p12_to_bf16_v81


/* =========================================================================
 * Wave-9 Pillar 2 (hc Phase-2): Zero-spill Q8_G64 TILE32 -> Scaled FP16 [-4,+4]
 *   float q4_hvx_t32_q8_g64_to_f16_scaled_v81(const int8_t *q_row_128b [r0],
 *                                             const uint16_t *sr_row_ddr [r1],
 *                                             uint16_t *dst_f16_128b [r2],
 *                                             uint32_t k_tile_mult128 [r3]);
 *   Computes sw = max_g(|sr[g]|) * 31.75f (127/4) strictly from ng = k_tile/64
 *   FP16 group scales (ZERO scan of q_row!), then converts 128 int8 (2 groups)
 *   per HVX iteration into exact scaled FP16 in [-4.0, +4.0] for Deep-HMX.
 *   q_row & dst_f16 use strictly HVX vmem (VTCM-safe); sr_row is L1D DDR.
 *   0 inner spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_t32_q8_g64_to_f16_scaled_v81
    .type  q4_hvx_t32_q8_g64_to_f16_scaled_v81, @function
q4_hvx_t32_q8_g64_to_f16_scaled_v81:
{
    p0 = cmp.gtu(r3, #127)
    if (!p0.new) jump:nt .Lq8f16_ret0
    r4 = lsr(r3, #6)                /* ng = k_tile / 64 (>= 2) */
}
{
    allocframe(#24)
    r5 = r1                         /* sr scan cursor */
    r6 = #0                         /* max_u16 */
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
    r7 = ##0x7FFF
}
{
    memd(r29+#16) = r21:20
    r20 = lsr(r3, #7)               /* n_pairs = k_tile / 128 (>= 1) */
    r8 = ##0x7BFF                   /* max finite FP16 magnitude */
}
{
    loop0(.Lq8f16_smax, r4)
}
    .falign
.Lq8f16_smax:
{
    r9 = memuh(r5++#2)
}
{
    r9 = and(r9, r7)
}
{
    r9 = minu(r9, r8)
}
{
    r6 = maxu(r6, r9)
}:endloop0
{
    p0 = cmp.eq(r6, #0)
    if (p0.new) jump:nt .Lq8f16_zero_dst
    r16 = ##0x38000000              /* 112 << 23 */
}
{
    r17 = ##0x33800000              /* 2^-24 exact */
    p1 = cmp.gtu(r6, ##0x03FF)
}
{
    r9  = asl(r6, #13)
    r10 = convert_w2sf(r6)
}
{
    r9  = add(r9, r16)
    r10 = sfmpy(r10, r17)
    r19 = ##0x41FE0000              /* 31.75f = 127.0f / 4.0f */
}
{
    r4 = mux(p1, r9, r10)           /* exact max_sr (FP32) */
    r14 = ##0x3F800000              /* 1.0f */
}
{
    r21 = sfmpy(r4, r19)            /* sw = max_sr * 31.75f (returned in r0) */
    r7 = r14
    r8 = r14
}
    /* Exact 0-ULP inv_sw = 1.0f / sw via Hexagon sfrecipa Newton-Raphson */
{
    r9 = sffixupn(r14, r21)
    r10, p0 = sfrecipa(r14, r21)
}
{
    r11 = sffixupd(r14, r21)
    r18 = and(r9, ##0x80000000)
    r4  = r9
}
{
    r7 -= sfmpy(r11, r10):lib
}
{
    r10 += sfmpy(r7, r10):lib
}
{
    r18 += sfmpy(r9, r10):lib
    r8  -= sfmpy(r11, r10):lib
}
{
    r4  -= sfmpy(r11, r18):lib
    r10 += sfmpy(r8, r10):lib
}
{
    r18 += sfmpy(r4, r10):lib
}
{
    r9  -= sfmpy(r18, r11):lib
}
{
    r18 += sfmpy(r9, r10, p0):scale /* inv_sw = 1.0f / sw */
    r19 = #64
}
{
    q0 = vsetq(r19)                 /* bytes 0..63 = group 2k, 64..127 = group 2k+1 */
    r5  = #-2                       /* vshuff halfword interleave ctrl (r0..r7!) */
    r12 = ##0x7FFF
}
{
    r13 = ##0x8000
    r14 = ##0x03FF
}
{
    loop0(.Lq8f16_loop, r20)
}
    .falign
.Lq8f16_loop:
{
    v0 = vmem(r0++#1)               /* 128 int8 = group 2k [0..63] | group 2k+1 [64..127] */
}
{
    v3:2.h = vsxt(v0.b)
    r6 = memuh(r1++#2)              /* sr[2k] */
}
{
    v5:4.w = vsxt(v2.h)
    r7 = memuh(r1++#2)              /* sr[2k+1] */
    r8 = and(r6, r12)
}
{
    v7:6.w = vsxt(v3.h)
    p0 = cmp.gtu(r8, r14)
    r9 = asl(r8, #13)
}
{
    v4.sf = v4.w
    r10 = convert_w2sf(r8)
    r6  = and(r6, r13)
}
{
    v5.sf = v5.w
    r9  = add(r9, r16)
    r10 = sfmpy(r10, r17)
    r6  = asl(r6, #16)
}
{
    v6.sf = v6.w
    r8  = mux(p0, r9, r10)
    r11 = and(r7, r12)
}
{
    v7.sf = v7.w
    r8 = or(r8, r6)
    p1 = cmp.gtu(r11, r14)
    r9 = asl(r11, #13)
}
{
    r8  = sfmpy(r8, r18)            /* g0_scale = sr[2k] * inv_sw */
    r10 = convert_w2sf(r11)
    r7  = and(r7, r13)
}
{
    r9  = add(r9, r16)
    r10 = sfmpy(r10, r17)
    r7  = asl(r7, #16)
}
{
    v16 = vsplat(r8)
    r11 = mux(p1, r9, r10)
}
{
    r11 = or(r11, r7)
}
{
    r11 = sfmpy(r11, r18)           /* g1_scale = sr[2k+1] * inv_sw */
}
{
    v17 = vsplat(r11)
}
{
    v16 = vmux(q0, v16, v17)        /* words 0..15 = g0_scale, words 16..31 = g1_scale */
}
{
    v4.qf32 = vmpy(v4.sf, v16.sf)
}
{
    v5.qf32 = vmpy(v5.sf, v16.sf)
}
{
    v6.qf32 = vmpy(v6.sf, v16.sf)
}
{
    v7.qf32 = vmpy(v7.sf, v16.sf)
}
{
    v8.hf = v5:4.qf32               /* even indices [0,2,4,...,126] */
}
{
    v9.hf = v7:6.qf32               /* odd  indices [1,3,5,...,127] */
}
{
    v11:10 = vshuff(v9, v8, r5)     /* v10=[0..63], v11=[64..127] linear FP16! */
}
{
    vmem(r2++#1) = v10
}
{
    vmem(r2++#1) = v11
}:endloop0
{
    r0 = r21                        /* return sw */
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
}
{
    dealloc_return
}
.Lq8f16_zero_dst:
{
    v0 = #0
    r4 = asl(r20, #1)
}
{
    loop0(.Lq8f16_zloop, r4)
}
    .falign
.Lq8f16_zloop:
{
    vmem(r2++#1) = v0
}:endloop0
{
    r0 = #0
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
}
{
    dealloc_return
}
.Lq8f16_ret0:
{
    r0 = #0
    jumpr r31
}
    .size q4_hvx_t32_q8_g64_to_f16_scaled_v81, .-q4_hvx_t32_q8_g64_to_f16_scaled_v81


/* =========================================================================
 * Wave-9 Pillar 2: Generalized 4-row HVX scale_dot for nb2k = 2, 4 (K = 4096, 8192)
 *   void q4_hvx_scale_dot_g64_k2048_4rows_nb_v81(const int32_t *dots_4xng_128b [r0],
 *                                                const int32_t *xsum_ng_128b [r1],
 *                                                const uint16_t *sr0_4xng_128b [r2],
 *                                                const float *xd_ng_128b [r3],
 *                                                uint32_t bias_and_nb2k [r4],
 *                                                float *out4 [r5]);
 *   bias_c = bias_and_nb2k & 0xFFFF, nb2k = bias_and_nb2k >> 16 (even >= 2).
 *   Loads xd & xsum ONCE per 64-group pair across ALL 4 rows -> 4x fewer loads/reduces!
 *   0 inner spills, 0 banned IEEE ops, --strict-qf32-phi & NG-ISA-11 clean.
 * ========================================================================= */
.macro Q4_SD4_NB_ROW acc_v, dptr_r, sptr_r, lbl_nb
{
    v6 = vmem(\sptr_r+#0)           /* 64 FP16 scales = [0..31] | [32..63] */
}
{
    v4 = vmem(\dptr_r++#1)          /* dots[0..31] */
    v9:8.uw = vzxt(v6.uh)
}
{
    v5 = vmem(\dptr_r++#1)          /* dots[32..63] */
    v11:10 = vshuff(v9, v8, r6)     /* v10=sr[0..31], v11=sr[32..63] */
}
{
    v21 = vand(v10, v16)
    v22 = vand(v10, v17)
}
{
    v25 = vand(v11, v16)
    v26 = vand(v11, v17)
}
{
    q0 = vcmp.gt(v18.w, v22.w)
    v21.w = vasl(v21.w, r7)
}
{
    q1 = vcmp.gt(v18.w, v26.w)
    v25.w = vasl(v25.w, r7)
}
{
    v23.w = vadd(v22.w, v19.w)
    v24 = vor(v22, v20)
}
{
    v27.w = vadd(v26.w, v19.w)
    v28 = vor(v26, v20)
}
{
    v23.w = vasl(v23.w, r9)
    v24.qf32 = vsub(v24.sf, v20.sf)
}
{
    v27.w = vasl(v27.w, r9)
    v28.qf32 = vsub(v28.sf, v20.sf)
}
{
    v24.sf = v24.qf32
}
{
    v28.sf = v28.qf32
}
{
    v10 = vmux(q0, v24, v23)
    v11 = vmux(q1, v28, v27)
}
{
    v10 = vor(v10, v21)             /* exact IEEE sr[0..31] */
    v11 = vor(v11, v25)             /* exact IEEE sr[32..63] */
    if (!p1) jump \lbl_nb
}
{
    v4.w = vadd(v4.w, v4.w)
    v5.w = vadd(v5.w, v5.w)
}
{
    v4.w = vsub(v4.w, v13.w)        /* 2*dots_a - bias_c*xsum_a */
    v5.w = vsub(v5.w, v15.w)        /* 2*dots_b - bias_c*xsum_b */
}
\lbl_nb\():
{
    v4.sf = v4.w
}
{
    v5.sf = v5.w
    v10.qf32 = vmpy(v10.sf, v12.sf) /* sr_a * xd_a */
}
{
    v11.qf32 = vmpy(v11.sf, v29.sf) /* sr_b * xd_b */
}
{
    v10.sf = v10.qf32
}
{
    v11.sf = v11.qf32
    v10.qf32 = vmpy(v10.sf, v4.sf)
}
{
    v11.qf32 = vmpy(v11.sf, v5.sf)
}
{
    v10.sf = v10.qf32
}
{
    v11.sf = v11.qf32
}
{
    v10.qf32 = vadd(v10.sf, v11.sf)
}
{
    v10.sf = v10.qf32
}
{
    \acc_v\().qf32 = vadd(\acc_v\().sf, v10.sf)
}
{
    \acc_v\().sf = \acc_v\().qf32
}
.endm

    .p2align 5
    .globl q4_hvx_scale_dot_g64_k2048_4rows_nb_v81
    .type  q4_hvx_scale_dot_g64_k2048_4rows_nb_v81, @function
q4_hvx_scale_dot_g64_k2048_4rows_nb_v81:
{
    r12 = lsr(r4, #16)              /* nb2k (even >= 2) */
    p0 = cmp.gtu(r4, ##0x0001FFFF)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#32)
    r4 = zxth(r4)                   /* bias_c */
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
    r16 = r12                       /* nb2k */
    r17 = lsr(r12, #1)              /* n_bp = nb2k / 2 */
}
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
    r18 = asl(r12, #7)              /* dots row stride = nb2k * 128 B */
    r19 = asl(r12, #6)              /* sr   row stride = nb2k *  64 B */
}
{
    r20 = r0
    r21 = add(r0, r18)
    p1 = cmp.gtu(r4, #0)
    r6 = #-4
}
{
    r22 = add(r21, r18)
    r10 = ##0x00008000
    r7  = #16
}
{
    r23 = add(r22, r18)
    v16 = vsplat(r10)
    r11 = ##0x00007FFF
}
{
    v17 = vsplat(r11)
    r12 = ##0x00000400
    r9  = #13
}
{
    v18 = vsplat(r12)
    r13 = ##0x0001C000
}
{
    v19 = vsplat(r13)
    r14 = ##0x3F000000
}
{
    v20 = vsplat(r14)
    v0 = #0
}
{
    v14 = vsplat(r4)
    v1 = #0
}
{
    v2 = #0
    v3 = #0
    loop0(.Lsd4nb_loop, r17)
}
    .falign
.Lsd4nb_loop:
{
    v12 = vmem(r3++#1)              /* xd_a[0..31] */
    if (!p1) jump .Lsd4nb_nox
}
{
    v29 = vmem(r3++#1)              /* xd_b[32..63] */
}
{
    v13 = vmem(r1++#1)              /* xsum_a */
}
{
    v15 = vmem(r1++#1)              /* xsum_b */
    v13.w = vmpyie(v13.w, v14.uh)
}
{
    v15.w = vmpyie(v15.w, v14.uh)
    jump .Lsd4nb_rows
}
.Lsd4nb_nox:
{
    v29 = vmem(r3++#1)              /* xd_b[32..63] */
}
.Lsd4nb_rows:
{
    r8 = r2
}
    Q4_SD4_NB_ROW v0, r20, r8, .Lsd4nb_r0
{
    r8 = add(r8, r19)
}
    Q4_SD4_NB_ROW v1, r21, r8, .Lsd4nb_r1
{
    r8 = add(r8, r19)
}
    Q4_SD4_NB_ROW v2, r22, r8, .Lsd4nb_r2
{
    r8 = add(r8, r19)
}
    Q4_SD4_NB_ROW v3, r23, r8, .Lsd4nb_r3
{
    r2 = add(r2, #128)
}:endloop0
    /* 4-row parallel pure-.sf vdeal + vror reduction (NG-ISA-11 safe!) */
{
    v25:24 = vdeal(v1, v0, r6)
}
{
    v27:26 = vdeal(v3, v2, r6)
}
{
    v0.qf32 = vadd(v24.sf, v25.sf)
}
{
    v2.qf32 = vadd(v26.sf, v27.sf)
}
{
    v0.sf = v0.qf32
}
{
    v2.sf = v2.qf32
}
{
    v25:24 = vdeal(v2, v0, r6)
}
{
    v0.qf32 = vadd(v24.sf, v25.sf)
    r8 = #16
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r8)
    r8 = #8
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r8)
    r8 = #4
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r8)
    r8 = #0
    r9 = #32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    r10 = #64
    r11 = #96
}
{
    v0.sf = v0.qf32
}
{
    r12 = vextract(v0, r8)
}
{
    r13 = vextract(v0, r9)
}
{
    r14 = vextract(v0, r10)
}
{
    r15 = vextract(v0, r11)
}
{
    memw(r5+#0) = r12
    memw(r5+#4) = r13
}
{
    memw(r5+#8)  = r14
    memw(r5+#12) = r15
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
    .size q4_hvx_scale_dot_g64_k2048_4rows_nb_v81, .-q4_hvx_scale_dot_g64_k2048_4rows_nb_v81


/* =========================================================================
 * v2.0 (#1241 V6E_lite mHC): Zero-spill W4_G64 TILE32 -> Scaled FP16 [-4,+4]
 *   float q4_hvx_t32_w4_g64_to_f16_scaled_v81(const uint8_t *q_row_128b [r0],
 *                                             const uint16_t *sr_row_ddr [r1],
 *                                             uint16_t *dst_f16_128b [r2],
 *                                             uint32_t k_tile_mult256 [r3]);
 *   Computes sw = max_g(|sr[g]|) * 3.75f (15/4) from ng = k_tile/64 FP16 scales
 *   (ZERO scan of q_row!), unpacks 128 B = 256 W4 nibbles -> signed (2*q - 15)
 *   in [-15..+15] and emits 256 scaled FP16 elements in [-4.0, +4.0] per iter.
 *   0 inner spills, 0 scalar VTCM accesses, --strict-qf32-phi clean.
 * ========================================================================= */
.macro Q4_W4F16_HALF src_v, end_flag
{
    v3:2.h = vsxt(\src_v\().b)
    r6 = memuh(r1++#2)              /* sr[g0] */
}
{
    v5:4.w = vsxt(v2.h)
    r7 = memuh(r1++#2)              /* sr[g1] */
    r8 = and(r6, r12)
}
{
    v7:6.w = vsxt(v3.h)
    p0 = cmp.gtu(r8, r14)
    r9 = asl(r8, #13)
}
{
    v4.sf = v4.w
    r10 = convert_w2sf(r8)
    r6  = and(r6, r13)
}
{
    v5.sf = v5.w
    r9  = add(r9, r16)
    r10 = sfmpy(r10, r17)
    r6  = asl(r6, #16)
}
{
    v6.sf = v6.w
    r8  = mux(p0, r9, r10)
    r11 = and(r7, r12)
}
{
    v7.sf = v7.w
    r8 = or(r8, r6)
    p1 = cmp.gtu(r11, r14)
    r9 = asl(r11, #13)
}
{
    r8  = sfmpy(r8, r18)            /* g0_scale = sr[g0] * inv_sw */
    r10 = convert_w2sf(r11)
    r7  = and(r7, r13)
}
{
    r9  = add(r9, r16)
    r10 = sfmpy(r10, r17)
    r7  = asl(r7, #16)
}
{
    v16 = vsplat(r8)
    r11 = mux(p1, r9, r10)
}
{
    r11 = or(r11, r7)
}
{
    r11 = sfmpy(r11, r18)           /* g1_scale = sr[g1] * inv_sw */
}
{
    v17 = vsplat(r11)
}
{
    v16 = vmux(q0, v16, v17)        /* words 0..15 = g0_scale, 16..31 = g1_scale */
}
{
    v4.qf32 = vmpy(v4.sf, v16.sf)
}
{
    v5.qf32 = vmpy(v5.sf, v16.sf)
}
{
    v6.qf32 = vmpy(v6.sf, v16.sf)
}
{
    v7.qf32 = vmpy(v7.sf, v16.sf)
}
{
    v8.hf = v5:4.qf32               /* even indices [0,2,...,126] */
}
{
    v9.hf = v7:6.qf32               /* odd  indices [1,3,...,127] */
}
{
    v11:10 = vshuff(v9, v8, r5)     /* v10=[0..63], v11=[64..127] linear FP16 */
}
{
    vmem(r2++#1) = v10
}
.if \end_flag
{
    vmem(r2++#1) = v11
}:endloop0
.else
{
    vmem(r2++#1) = v11
}
.endif
.endm

    .p2align 5
    .globl q4_hvx_t32_w4_g64_to_f16_scaled_v81
    .type  q4_hvx_t32_w4_g64_to_f16_scaled_v81, @function
q4_hvx_t32_w4_g64_to_f16_scaled_v81:
{
    p0 = cmp.gtu(r3, #255)
    if (!p0.new) jump:nt .Lw4f16_ret0
    r4 = lsr(r3, #6)                /* ng = k_tile / 64 (>= 4) */
}
{
    allocframe(#24)
    r5 = r1                         /* sr scan cursor */
    r6 = #0                         /* max_u16 */
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
    r7 = ##0x7FFF
}
{
    memd(r29+#16) = r21:20
    r20 = lsr(r3, #8)               /* n_256 = k_tile / 256 (>= 1) */
    r8 = ##0x7BFF                   /* max finite FP16 magnitude */
}
{
    loop0(.Lw4f16_smax, r4)
}
    .falign
.Lw4f16_smax:
{
    r9 = memuh(r5++#2)
}
{
    r9 = and(r9, r7)
}
{
    r9 = minu(r9, r8)
}
{
    r6 = maxu(r6, r9)
}:endloop0
{
    p0 = cmp.eq(r6, #0)
    if (p0.new) jump:nt .Lw4f16_zero_dst
    r16 = ##0x38000000              /* 112 << 23 */
}
{
    r17 = ##0x33800000              /* 2^-24 exact */
    p1 = cmp.gtu(r6, ##0x03FF)
}
{
    r9  = asl(r6, #13)
    r10 = convert_w2sf(r6)
}
{
    r9  = add(r9, r16)
    r10 = sfmpy(r10, r17)
    r19 = ##0x40700000              /* 3.75f = 15.0f / 4.0f */
}
{
    r4 = mux(p1, r9, r10)           /* exact max_sr (FP32) */
    r14 = ##0x3F800000              /* 1.0f */
}
{
    r21 = sfmpy(r4, r19)            /* sw = max_sr * 3.75f (returned in r0) */
    r7 = r14
    r8 = r14
}
    /* Exact 0-ULP inv_sw = 1.0f / sw via Hexagon sfrecipa Newton-Raphson */
{
    r9 = sffixupn(r14, r21)
    r10, p0 = sfrecipa(r14, r21)
}
{
    r11 = sffixupd(r14, r21)
    r18 = and(r9, ##0x80000000)
    r4  = r9
}
{ r7  -= sfmpy(r11, r10):lib }
{ r10 += sfmpy(r7,  r10):lib }
{ r18 += sfmpy(r9,  r10):lib; r8 -= sfmpy(r11, r10):lib }
{ r4  -= sfmpy(r11, r18):lib; r10 += sfmpy(r8, r10):lib }
{ r18 += sfmpy(r4,  r10):lib }
{ r9  -= sfmpy(r18, r11):lib }
{
    r18 += sfmpy(r9, r10, p0):scale /* inv_sw = 1.0f / sw */
    r19 = #64
}
{
    q0  = vsetq(r19)                /* bytes 0..63 = gA, 64..127 = gB */
    r5  = #-2                       /* vshuff halfword interleave ctrl */
    r12 = ##0x7FFF
}
{
    r13 = ##0x8000
    r14 = ##0x03FF
}
{
    r15 = ##0x0F0F0F0F
}
{
    v24 = vsplat(r15)               /* 0x0F mask AND 15 bias */
    r15 = #4                        /* hi-nibble shift */
    loop0(.Lw4f16_loop, r20)
}
    .falign
.Lw4f16_loop:
{
    v20 = vmem(r0++#1)              /* 128 B = 256 W4 nibbles (4 groups of 64) */
}
{
    v21    = vand(v20, v24)         /* lo nibbles [0..127] in [0..15] */
    v22.uh = vlsr(v20.uh, r15)
}
{
    v22  = vand(v22, v24)           /* hi nibbles [128..255] in [0..15] */
    v0.b = vadd(v21.b, v21.b)       /* 2*q_lo in [0..30] */
}
{
    v0.b  = vsub(v0.b,  v24.b)      /* signed 2*q_lo - 15 in [-15..+15] */
    v22.b = vadd(v22.b, v22.b)      /* 2*q_hi in [0..30] */
}
{
    v22.b = vsub(v22.b, v24.b)      /* signed 2*q_hi - 15 in [-15..+15] */
}
    Q4_W4F16_HALF v0,  0
    Q4_W4F16_HALF v22, 1
{
    r0 = r21                        /* return sw */
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
}
{
    dealloc_return
}
.Lw4f16_zero_dst:
{
    v0 = #0
    r4 = asl(r20, #2)               /* 4 vectors per 256 FP16 */
}
{
    loop0(.Lw4f16_zloop, r4)
}
    .falign
.Lw4f16_zloop:
{
    vmem(r2++#1) = v0
}:endloop0
{
    r0 = #0
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
}
{
    dealloc_return
}
.Lw4f16_ret0:
{
    r0 = #0
    jumpr r31
}
    .size q4_hvx_t32_w4_g64_to_f16_scaled_v81, .-q4_hvx_t32_w4_g64_to_f16_scaled_v81

/* ============================================================================
 * Wave 3E (W3E-1): Lockstep 2-Row x K={2,4} TILE32 W2_G64 (2-bit hi2) Kernels
 *   Eliminates 124,160 legacy G=64 HMX drains on DFlash2 B=2..8 lm_head!
 *   Reuses verified Q4_2R4T_DOT128_U8_LDX / Q4_2R4T_MERGE_PAIR / Q4_2R4T_STORE_7.
 *   0 spills, 0 calls, 0-ULP int32 exact vs q4_hvx_dot_t32_w2_2048_4rows_v81.
 * ============================================================================ */
.macro Q4_W2_2R2T_512 dst_v
{
    v0 = vmem(r0++#1)              /* r0 512x2b */
}
{
    v1 = vmem(r8++#1)              /* r1 512x2b */
    v2 = vand(v0, v26)             /* r0 seg0 */
    v0.uh = vlsr(v0.uh, r14)       /* >>2 */
}
{
    v4 = vmem(r2++#1)              /* x_t0 seg0 */
    v3 = vand(v1, v26)             /* r1 seg0 */
    v1.uh = vlsr(v1.uh, r14)       /* >>2 */
}
{
    v5 = vmem(r10++#1)             /* x_t1 seg0 */
}
{
    v8.w  = vrmpy(v2.ub, v4.b)
    v9.w  = vrmpy(v2.ub, v5.b)
    v2 = vand(v0, v26)             /* r0 seg1 */
    v0.uh = vlsr(v0.uh, r14)
}
{
    v10.w = vrmpy(v3.ub, v4.b)
    v11.w = vrmpy(v3.ub, v5.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
    v4 = vmem(r2++#1)              /* x_t0 seg1 */
}
{
    v14.w = vadd(v14.w, v15.w)
    v3 = vand(v1, v26)             /* r1 seg1 */
    v1.uh = vlsr(v1.uh, r14)
    v5 = vmem(r10++#1)             /* x_t1 seg1 */
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    v16.w = vadd(v12.w, v13.w)     /* seg0 */
    v8.w  = vrmpy(v2.ub, v4.b)
    v9.w  = vrmpy(v2.ub, v5.b)
}
{
    v10.w = vrmpy(v3.ub, v4.b)
    v11.w = vrmpy(v3.ub, v5.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
    v4 = vmem(r2++#1)              /* x_t0 seg2 */
}
{
    v14.w = vadd(v14.w, v15.w)
    v2 = vand(v0, v26)             /* r0 seg2 */
    v0.uh = vlsr(v0.uh, r14)
    v5 = vmem(r10++#1)             /* x_t1 seg2 */
}
{
    v13:12 = vdeal(v14, v12, r6)
    v3 = vand(v1, v26)             /* r1 seg2 */
}
{
    v17.w = vadd(v12.w, v13.w)     /* seg1 */
    v1.uh = vlsr(v1.uh, r14)
    v8.w  = vrmpy(v2.ub, v4.b)
    v9.w  = vrmpy(v2.ub, v5.b)
}
{
    v13:12 = vdeal(v17, v16, r6)
    v10.w = vrmpy(v3.ub, v4.b)
    v11.w = vrmpy(v3.ub, v5.b)
}
{
    v18.w = vadd(v12.w, v13.w)     /* g0..g3 */
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
    v4 = vmem(r2++#1)              /* x_t0 seg3 */
}
{
    v14.w = vadd(v14.w, v15.w)
    v2 = vand(v0, v26)             /* r0 seg3 */
    v3 = vand(v1, v26)             /* r1 seg3 */
    v5 = vmem(r10++#1)             /* x_t1 seg3 */
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    v16.w = vadd(v12.w, v13.w)     /* seg2 */
    v8.w  = vrmpy(v2.ub, v4.b)
    v9.w  = vrmpy(v2.ub, v5.b)
}
{
    v10.w = vrmpy(v3.ub, v4.b)
    v11.w = vrmpy(v3.ub, v5.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v15:14 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
}
{
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
}
{
    v17.w = vadd(v12.w, v13.w)     /* seg3 */
}
{
    v13:12 = vdeal(v17, v16, r6)
}
{
    v19.w = vadd(v12.w, v13.w)     /* g4..g7 */
}
{
    v13:12 = vdeal(v19, v18, r6)
}
{
    \dst_v\().w = vadd(v12.w, v13.w)
}
.endm

/* void q4_hvx_dot_t32_w2_2048_2rows_k2_v81(const uint8_t *qr0, const int8_t *xq0,
 *                                          uint32_t xq_stride, uint32_t nb2k,
 *                                          int32_t *out_base); */
    .p2align 5
    .globl q4_hvx_dot_t32_w2_2048_2rows_k2_v81
    .type  q4_hvx_dot_t32_w2_2048_2rows_k2_v81, @function
q4_hvx_dot_t32_w2_2048_2rows_k2_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r15 = asl(r3, #9)              /* row_stride = tok_off = nb2k * 512 */
}
{
    r8  = add(r0, r15)             /* qr1 */
    r10 = add(r1, r2)              /* xq_t1 */
    r2  = r1                       /* xq_t0 */
    r14 = asl(r3, #7)              /* row_off = nb2k * 128 */
}
{
    r11 = r4                       /* out r0_t0 */
    r13 = add(r4, r15)             /* out r0_t1 */
    r12 = add(r4, r14)             /* out r1_t0 */
    r6  = #-4
}
{
    r15 = add(r13, r14)            /* out r1_t1 */
    r5  = ##0x03030303
    r7  = #-8
}
{
    v26 = vsplat(r5)
    r14 = #2
    loop0(.Lw2_2r2t_loop, r3)
}
    .falign
.Lw2_2r2t_loop:
    Q4_W2_2R2T_512 v20
    Q4_W2_2R2T_512 v21
    Q4_W2_2R2T_512 v22
    Q4_W2_2R2T_512 v23
{
    v1:0 = vdeal(v21, v20, r7)
}
{
    v3:2 = vdeal(v23, v22, r7)
}
{
    v5:4 = vdeal(v2, v0, r7)       /* v4=r0_t0, v5=r1_t0 */
}
{
    v7:6 = vdeal(v3, v1, r7)       /* v6=r0_t1, v7=r1_t1 */
    vmem(r11++#1) = v4
}
{
    vmem(r13++#1) = v6
}
{
    vmem(r12++#1) = v5
}
{
    vmem(r15++#1) = v7
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_w2_2048_2rows_k2_v81, .-q4_hvx_dot_t32_w2_2048_2rows_k2_v81

.macro Q4_W2_2R4T_512 dst_r0, dst_r1, ld_last
{
    v0 = vmem(r0++#1)              /* r0 512x2b */
}
{
    v1 = vmem(r8++#1)              /* r1 512x2b */
    v2 = vand(v0, v30)             /* r0 seg0 */
    v0.uh = vlsr(v0.uh, r14)
}
{
    v3 = vand(v1, v30)             /* r1 seg0 */
    v1.uh = vlsr(v1.uh, r14)
}
    Q4_2R4T_DOT128_U8_LDX v2, v3, v16, v18, 1
{
    v2 = vand(v0, v30)             /* r0 seg1 */
    v0.uh = vlsr(v0.uh, r14)
    v3 = vand(v1, v30)             /* r1 seg1 */
    v1.uh = vlsr(v1.uh, r14)
}
    Q4_2R4T_DOT128_U8_LDX v2, v3, v17, v19, 1
    Q4_2R4T_MERGE_PAIR v16, v17, v18, v19
{
    v2 = vand(v0, v30)             /* r0 seg2 */
    v0.uh = vlsr(v0.uh, r14)
    v3 = vand(v1, v30)             /* r1 seg2 */
    v1.uh = vlsr(v1.uh, r14)
}
    Q4_2R4T_DOT128_U8_LDX v2, v3, v17, v19, 1
{
    v2 = vand(v0, v30)             /* r0 seg3 */
    v3 = vand(v1, v30)             /* r1 seg3 */
}
    Q4_2R4T_DOT128_U8_LDX v2, v3, \dst_r0, \dst_r1, \ld_last
    Q4_2R4T_MERGE_PAIR v17, \dst_r0, v19, \dst_r1
{
    v13:12 = vdeal(v17, v16, r6)
}
{
    \dst_r0\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(v19, v18, r6)
}
{
    \dst_r1\().w = vadd(v12.w, v13.w)
}
.endm

/* void q4_hvx_dot_t32_w2_2048_2rows_k4_v81(const uint8_t *qr0, const int8_t *xq0,
 *                                          uint32_t xq_stride, uint32_t nb2k,
 *                                          int32_t *out_base); */
    .p2align 5
    .globl q4_hvx_dot_t32_w2_2048_2rows_k4_v81
    .type  q4_hvx_dot_t32_w2_2048_2rows_k4_v81, @function
q4_hvx_dot_t32_w2_2048_2rows_k4_v81:
{
    p0 = cmp.gtu(r3, #0)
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
    r15 = asl(r3, #9)              /* row_stride = tok_off = nb2k * 512 */
    r14 = asl(r3, #7)              /* row_off = nb2k * 128 */
    r10 = add(r1, r2)              /* xq_t1 */
}
{
    r8  = add(r0, r15)             /* qr1 */
    r11 = add(r10, r2)             /* xq_t2 */
    r16 = r4                       /* out r0_t0 */
    r17 = add(r4, r15)             /* out r0_t1 */
}
{
    r12 = add(r11, r2)             /* xq_t3 */
    r20 = add(r4, r14)             /* out r1_t0 */
    r18 = add(r17, r15)            /* out r0_t2 */
    r21 = add(r17, r14)            /* out r1_t1 */
}
{
    r19 = add(r18, r15)            /* out r0_t3 */
    r22 = add(r18, r14)            /* out r1_t2 */
    r2  = r1                       /* xq_t0 */
    r6  = #-4
}
{
    r23 = add(r19, r14)            /* out r1_t3 */
    r5  = ##0x03030303
    r7  = #-8
}
{
    v30 = vsplat(r5)
    r14 = #2
    loop0(.Lw2_2r4t_loop, r3)
}
    .falign
.Lw2_2r4t_loop:
{ v4 = vmem(r2++#1) }
{ v5 = vmem(r10++#1) }
{ v6 = vmem(r11++#1) }
{ v7 = vmem(r12++#1) }
    Q4_W2_2R4T_512 v20, v24, 1
    Q4_W2_2R4T_512 v21, v25, 1
    Q4_W2_2R4T_512 v22, v26, 1
    Q4_W2_2R4T_512 v23, v27, 0
    Q4_2R4T_STORE_7
{
    vmem(r23++#1) = v15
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
    .size q4_hvx_dot_t32_w2_2048_2rows_k4_v81, .-q4_hvx_dot_t32_w2_2048_2rows_k4_v81


/* ===========================================================================
 * Wave 4A (W4A-1): Native 64-lane FP16-shuff x FP16-shuff 4-row dot product!
 *   void q4_hvx_dot4_f16_f16shuff_v81(const uint16_t *w4_rows_shuff [r0],
 *                                     const uint16_t *x_shuff       [r1],
 *                                     uint32_t        k_mult64      [r2],
 *                                     float          *out4          [r3]);
 *   Both w4_rows_shuff[4][k] and x_shuff[k] are 128B-aligned in f16shuff layout
 *   (matching V.hf = Vhi:Vlo.qf32 / vshuff(V.h)). Direct Wqf32 = vmpy(w.hf, x.hf)
 *   accumulates all 64 lanes into 4 qf32 vectors in 8 pkts/iter (~4.5x faster!).
 *   0 B frame, 0 spills, 0 calls, NG-ISA-11 & --strict-qf32-phi clean!
 * =========================================================================== */
    .p2align 5
    .globl q4_hvx_dot4_f16_f16shuff_v81
    .type  q4_hvx_dot4_f16_f16shuff_v81, @function
q4_hvx_dot4_f16_f16shuff_v81:
{
    r8 = lsr(r2, #6)                    /* n_iter = k_mult64 / 64 */
    r4 = add(r2, r2)                    /* row stride bytes = k * 2 */
    v20 = #0
    v21 = #0
}
{
    p0 = cmp.gtu(r8, #0)
    if (!p0.new) jump:nt .Ldot4_f16s_zero
    v22 = #0
    v23 = #0
}
{
    r5 = add(r0, r4)                    /* w1 */
    r9 = #-4                            /* vdeal stride */
}
{
    r6 = add(r5, r4)                    /* w2 */
}
{
    r7 = add(r6, r4)                    /* w3 */
    loop0(.Ldot4_f16s_loop, r8)
}
    .falign
.Ldot4_f16s_loop:
{
    v4 = vmem(r1++#1)                   /* x_shuff[0..63] */
}
{
    v0.cur = vmem(r0++#1)               /* w0_shuff[0..63] */
    v9:8.qf32 = vmpy(v0.hf, v4.hf)
}
{
    v1.cur = vmem(r5++#1)               /* w1_shuff[0..63] */
    v11:10.qf32 = vmpy(v1.hf, v4.hf)
}
{
    v2.cur = vmem(r6++#1)               /* w2_shuff[0..63] */
    v13:12.qf32 = vmpy(v2.hf, v4.hf)
    v20.qf32 = vadd(v20.qf32, v8.qf32)
}
{
    v3.cur = vmem(r7++#1)               /* w3_shuff[0..63] */
    v15:14.qf32 = vmpy(v3.hf, v4.hf)
    v21.qf32 = vadd(v21.qf32, v10.qf32)
}
{
    v20.qf32 = vadd(v20.qf32, v9.qf32)
    v22.qf32 = vadd(v22.qf32, v12.qf32)
}
{
    v21.qf32 = vadd(v21.qf32, v11.qf32)
    v23.qf32 = vadd(v23.qf32, v14.qf32)
}
{
    v22.qf32 = vadd(v22.qf32, v13.qf32)
    v23.qf32 = vadd(v23.qf32, v15.qf32)
}:endloop0
{
    v20.sf = v20.qf32
    v21.sf = v21.qf32
}
{
    v22.sf = v22.qf32
    v23.sf = v23.qf32
}
{
    vdeal(v21, v20, r9)
}
{
    vdeal(v23, v22, r9)
}
{
    v20.qf32 = vadd(v20.sf, v21.sf)
    v22.qf32 = vadd(v22.sf, v23.sf)
}
{
    v20.sf = v20.qf32
    v22.sf = v22.qf32
}
{
    vdeal(v22, v20, r9)
}
{
    v20.qf32 = vadd(v20.sf, v22.sf)
}
{
    v20.sf = v20.qf32
}
{
    v21 = v20
}
{
    vdeal(v21, v20, r9)
}
{
    v20.qf32 = vadd(v20.sf, v21.sf)
}
{
    v20.sf = v20.qf32
}
{
    v21 = v20
}
{
    vdeal(v21, v20, r9)
}
{
    v20.qf32 = vadd(v20.sf, v21.sf)
}
{
    v20.sf = v20.qf32
}
{
    v21 = v20
}
{
    vdeal(v21, v20, r9)
}
{
    v20.qf32 = vadd(v20.sf, v21.sf)
    r4 = #0
    r5 = #4
}
{
    v20.sf = v20.qf32
    r6 = #8
    r7 = #12
}
{
    r8 = vextract(v20, r4)
}
{
    r9 = vextract(v20, r5)
}
{
    r10 = vextract(v20, r6)
}
{
    r11 = vextract(v20, r7)
}
{
    memw(r3+#0) = r8
    memw(r3+#4) = r9
}
{
    memw(r3+#8) = r10
    memw(r3+#12) = r11
    jumpr r31
}
.Ldot4_f16s_zero:
{
    r4 = #0
}
{
    memw(r3+#0) = r4
    memw(r3+#4) = r4
}
{
    memw(r3+#8) = r4
    memw(r3+#12) = r4
    jumpr r31
}
    .size q4_hvx_dot4_f16_f16shuff_v81, .-q4_hvx_dot4_f16_f16shuff_v81

/* =========================================================================
 * Wave-1493 Compact L1D Q8 Activation Kernels (<= 4 KiB/row, M=1..6)
 *   1. q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81: 1x FP16 sr decode across M toks
 *   2. q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81:    1x W4 weight read across 6 toks
 *   3. q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81:    1x Q8 weight read across 6 toks
 *   All: 0 HVX stack spills, strictly IEEE Vsf across loops/branches, 0 XQF32!
 * ========================================================================= */

/* void q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81(const int32_t *dots4_base [r0],
 *                                                 const uint8_t *l1d_slab   [r1],
 *                                                 const uint16_t *sr0       [r2],
 *                                                 uint32_t m_and_bias_c     [r3],
 *                                                 float inv_sh              [r4],
 *                                                 float *out_m4             [r5]);
 *   Decodes all 4 rows of FP16 sr0 ONCE (0-ULP non-FTZ Law #23 Sterbenz) into
 *   v24..v27, then loops M tokens reading inline xd@+2048 & xsum@+2176 directly
 *   from compact L1D slab (2304 B/row, 0 pointer chasing, 0 B stack frame!). */
.macro Q4_L1D_DECODE_SR2 dst_a, dst_b
{
    v6 = vmem(r2++#1)                  /* 2 rows x 32 fp16 */
}
{
    v9:8.uw = vzxt(v6.uh)
}
{
    v11:10 = vshuff(v9, v8, r6)        /* v10=row_a[0..31], v11=row_b[0..31] */
}
{
    v20 = vand(v10, v16)               /* sign a */
    v21 = vand(v10, v17)               /* em a */
    v22 = vand(v11, v16)               /* sign b */
    v23 = vand(v11, v17)               /* em b */
}
{
    q0 = vcmp.gt(v18.w, v21.w)         /* subnormal/zero a */
    q1 = vcmp.gt(v18.w, v23.w)         /* subnormal/zero b */
    v20.w = vasl(v20.w, r7)            /* sign a << 16 */
    v22.w = vasl(v22.w, r7)            /* sign b << 16 */
}
{
    v4.w = vadd(v21.w, v19.w)          /* em a + 0x1C000 */
    v5.w = vadd(v23.w, v19.w)          /* em b + 0x1C000 */
    v21  = vor(v21, v31)               /* 0.5f + man_a * 2^-24 */
    v23  = vor(v23, v31)               /* 0.5f + man_b * 2^-24 */
}
{
    v4.w = vasl(v4.w, r9)              /* norm a << 13 */
    v5.w = vasl(v5.w, r9)              /* norm b << 13 */
}
{
    v21.qf32 = vsub(v21.sf, v31.sf)
    v23.qf32 = vsub(v23.sf, v31.sf)
}
{
    v21.sf = v21.qf32
    v23.sf = v23.qf32
}
{
    v10 = vmux(q0, v21, v4)
    v11 = vmux(q1, v23, v5)
}
{
    \dst_a = vor(v10, v20)             /* exact IEEE sw_a[0..31] */
    \dst_b = vor(v11, v22)             /* exact IEEE sw_b[0..31] */
}
.endm

    .p2align 5
    .globl q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81
    .type  q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81, @function
q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81:
{
    r8 = lsr(r3, #16)                  /* M */
    p0 = cmp.gtu(r3, ##0xFFFF)         /* M >= 1 */
    if (!p0.new) jumpr:nt r31
}
{
    r3 = and(r3, ##0xFFFF)             /* bias_c */
    r6 = #-4                           /* vshuff/vdeal word ctrl */
    r7 = #16                           /* sign shift / vror 16 */
}
{
    p1  = cmp.gtu(r3, #0)              /* has_bias */
    v29 = vsplat(r3)                   /* bias_c */
    v30 = vsplat(r4)                   /* inv_sh */
    r9  = #13                          /* normal shift */
}
{
    r10 = ##0x00008000                 /* FP16 sign mask */
    r1  = add(r1, ##2048)              /* point r1 directly at inline xd[0..31] @ +2048! */
}
{
    v16 = vsplat(r10)
    r11 = ##0x00007FFF                 /* FP16 em mask */
}
{
    v17 = vsplat(r11)
    r12 = ##0x00000400                 /* FP16 min normal */
}
{
    v18 = vsplat(r12)
    r13 = ##0x0001C000                 /* 112 << 10 */
}
{
    v19 = vsplat(r13)
    r14 = ##0x3F000000                 /* 0.5f Sterbenz */
}
{
    v31 = vsplat(r14)
    r15 = ##0x4B400000                 /* 12582912.0f int32->sf magic */
}
{
    v28 = vsplat(r15)
}
    /* Decode all 4 rows of FP16 weight scales ONCE into v24..v27! */
    Q4_L1D_DECODE_SR2 v24, v25
    Q4_L1D_DECODE_SR2 v26, v27
{
    r2  = #0                           /* extract lane 0 */
    r3  = #32                          /* extract lane 8 */
    r4  = #64                          /* extract lane 16 */
    r11 = #96                          /* extract lane 24 */
}
{
    r9  = #8                           /* vror 8 */
    r10 = #4                           /* vror 4 */
    loop0(.Lsdm_l1d_loop, r8)
}
    .falign
.Lsdm_l1d_loop:
{
    v12 = vmem(r1+#0)                  /* inline xd[0..31] @ +2048 */
}
{
    v0  = vmem(r0++#1)                 /* dots row 0 */
}
{
    v1  = vmem(r0++#1)                 /* dots row 1 */
    v4.qf32 = vmpy(v24.sf, v12.sf)     /* sw0 * xd */
}
{
    v2  = vmem(r0++#1)                 /* dots row 2 */
    v5.qf32 = vmpy(v25.sf, v12.sf)     /* sw1 * xd */
    v4.sf = v4.qf32
}
{
    v3  = vmem(r0++#1)                 /* dots row 3 */
    v6.qf32 = vmpy(v26.sf, v12.sf)     /* sw2 * xd */
    v5.sf = v5.qf32
}
{
    v7.qf32 = vmpy(v27.sf, v12.sf)     /* sw3 * xd */
    v6.sf = v6.qf32
}
{
    v7.sf = v7.qf32                    /* 0 live qf32 across cond-branch (#34016) */
    if (!p1) jump .Lsdm_l1d_cvt
}
{
    v13 = vmem(r1+#1)                  /* inline xsum[0..31] @ +2176 */
    v0.w = vadd(v0.w, v0.w)
    v1.w = vadd(v1.w, v1.w)
}
{
    v13.w = vmpyie(v13.w, v29.uh)      /* bias_c * xsum */
    v2.w  = vadd(v2.w, v2.w)
    v3.w  = vadd(v3.w, v3.w)
}
{
    v0.w = vsub(v0.w, v13.w)
    v1.w = vsub(v1.w, v13.w)
}
{
    v2.w = vsub(v2.w, v13.w)
    v3.w = vsub(v3.w, v13.w)
}
.Lsdm_l1d_cvt:
{
    v0.w = vadd(v0.w, v28.w)
    v1.w = vadd(v1.w, v28.w)
    r1 = add(r1, ##2304)               /* advance to next compact L1D row */
}
{
    v2.w = vadd(v2.w, v28.w)
    v3.w = vadd(v3.w, v28.w)
    v0.qf32 = vsub(v0.sf, v28.sf)
}
{
    v1.qf32 = vsub(v1.sf, v28.sf)
    v0.sf = v0.qf32
}
{
    v2.qf32 = vsub(v2.sf, v28.sf)
    v1.sf = v1.qf32
}
{
    v3.qf32 = vsub(v3.sf, v28.sf)
    v2.sf = v2.qf32
    v0.qf32 = vmpy(v4.sf, v0.sf)       /* row 0 scaled */
}
{
    v3.sf = v3.qf32
    v0.sf = v0.qf32
    v1.qf32 = vmpy(v5.sf, v1.sf)       /* row 1 scaled */
}
{
    v1.sf = v1.qf32
    v2.qf32 = vmpy(v6.sf, v2.sf)       /* row 2 scaled */
}
{
    v2.sf = v2.qf32
    v3.qf32 = vmpy(v7.sf, v3.sf)       /* row 3 scaled */
}
{
    v3.sf = v3.qf32
}
{
    v17:16 = vdeal(v1, v0, r6)         /* (r0, r1) 32 -> 16 */
}
{
    v19:18 = vdeal(v3, v2, r6)         /* (r2, r3) 32 -> 16 */
}
{
    v0.qf32 = vadd(v16.sf, v17.sf)
    v2.qf32 = vadd(v18.sf, v19.sf)
}
{
    v0.sf = v0.qf32
    v2.sf = v2.qf32
}
{
    v17:16 = vdeal(v2, v0, r6)         /* all 4 rows in 1 vector: 8 lanes each */
}
{
    v0.qf32 = vadd(v16.sf, v17.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r7)                  /* 16 B */
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r9)                  /* 8 B */
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r10)                 /* 4 B */
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v30.sf)      /* * inv_sh (exact match to out4[i] * inv_sh!) */
}
{
    v0.sf = v0.qf32
}
{
    r12 = vextract(v0, r2)
}
{
    r13 = vextract(v0, r3)
}
{
    r14 = vextract(v0, r4)
}
{
    r15 = vextract(v0, r11)
}
{
    memw(r5+#0) = r12
    memw(r5+#4) = r13
}
{
    memw(r5+#8)  = r14
    memw(r5+#12) = r15
    r5 = add(r5, #16)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81, .-q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81

/* --- W4 2rows x 6toks (uses ONLY v0..v15 as scratch; v28,v29,v31 untouched!) --- */
.macro Q4_W4_2R6T_256 dst_r0_03, dst_r1_03, dst_r0_45, dst_r1_45, ld_last
    /* lo128: v2=r0_lo, v3=r1_lo, v4..v7=x_t0..t3 */
{
    v8.w  = vrmpy(v2.ub, v4.b)
    v9.w  = vrmpy(v2.ub, v5.b)
    v0 = vand(v0, v30)                 /* r0 hi */
    v1 = vand(v1, v30)                 /* r1 hi */
}
{
    v10.w = vrmpy(v2.ub, v6.b)
    v11.w = vrmpy(v2.ub, v7.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v8.w  = vrmpy(v3.ub, v4.b)
    v9.w  = vrmpy(v3.ub, v5.b)
    v15:14 = vdeal(v11, v10, r6)
}
{
    v10.w = vrmpy(v3.ub, v6.b)
    v11.w = vrmpy(v3.ub, v7.b)
    v12.w = vadd(v12.w, v13.w)
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
    v4 = vmem(r13++#1)                 /* lo128 x_t4 */
}
{
    v14.w  = vadd(v12.w, v13.w)        /* lo128 r0 t0..3 */
    v13:12 = vdeal(v9, v8, r6)
    v5 = vmem(r15++#1)                 /* lo128 x_t5 */
}
{
    v7:6 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
}
{
    v6.w = vadd(v6.w, v7.w)
    v8.w = vrmpy(v2.ub, v4.b)          /* lo128 r0 t4 */
    v9.w = vrmpy(v2.ub, v5.b)          /* lo128 r0 t5 */
}
{
    v13:12 = vdeal(v6, v12, r6)
    v10.w = vrmpy(v3.ub, v4.b)         /* lo128 r1 t4 */
    v11.w = vrmpy(v3.ub, v5.b)         /* lo128 r1 t5 */
}
{
    v15.w = vadd(v12.w, v13.w)         /* lo128 r1 t0..3 */
    v3:2  = vdeal(v9, v8, r6)
    v4 = vmem(r2++#1)                  /* hi128 x_t0 */
}
{
    v2.w  = vadd(v2.w, v3.w)           /* lo128 r0 t4..5 */
    v13:12 = vdeal(v11, v10, r6)
    v5 = vmem(r10++#1)                 /* hi128 x_t1 */
}
{
    v3.w = vadd(v12.w, v13.w)          /* lo128 r1 t4..5 */
    v6 = vmem(r11++#1)                 /* hi128 x_t2 */
}
{
    v7 = vmem(r12++#1)                 /* hi128 x_t3 */
}
    /* hi128: v0=r0_hi, v1=r1_hi, v4..v7=x_t0..t3; live lo128: v14,v15 (t0..3), v2,v3 (t4..5) */
{
    v8.w  = vrmpy(v0.ub, v4.b)
    v9.w  = vrmpy(v0.ub, v5.b)
}
{
    v10.w = vrmpy(v0.ub, v6.b)
    v11.w = vrmpy(v0.ub, v7.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v8.w  = vrmpy(v1.ub, v4.b)
    v9.w  = vrmpy(v1.ub, v5.b)
    v12.w = vadd(v12.w, v13.w)
}
{
    v10.w = vrmpy(v1.ub, v6.b)
    v11.w = vrmpy(v1.ub, v7.b)
    v7:6  = vdeal(v11, v10, r6)
}
{
    v6.w  = vadd(v6.w, v7.w)
    v4 = vmem(r13++#1)                 /* hi128 x_t4 */
}
{
    v13:12 = vdeal(v6, v12, r6)
    v5 = vmem(r15++#1)                 /* hi128 x_t5 */
}
{
    v12.w = vadd(v12.w, v13.w)         /* hi128 r0 t0..3 */
    v7:6  = vdeal(v9, v8, r6)
}
{
    v13:12 = vdeal(v12, v14, r6)       /* merge lo128+hi128 r0 t0..3 */
    v6.w = vadd(v6.w, v7.w)
}
{
    \dst_r0_03\().w = vadd(v12.w, v13.w)
    v8.w  = vrmpy(v0.ub, v4.b)         /* hi128 r0 t4 */
    v9.w  = vrmpy(v0.ub, v5.b)         /* hi128 r0 t5 */
}
{
    v13:12 = vdeal(v11, v10, r6)
    v10.w = vrmpy(v1.ub, v4.b)         /* hi128 r1 t4 */
    v11.w = vrmpy(v1.ub, v5.b)         /* hi128 r1 t5 */
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v13:12 = vdeal(v12, v6, r6)
.if \ld_last
    v0 = vmem(r0++#1)                  /* next r0 packed */
.endif
}
{
    v12.w = vadd(v12.w, v13.w)         /* hi128 r1 t0..3 */
    v7:6  = vdeal(v9, v8, r6)
.if \ld_last
    v1 = vmem(r8++#1)                  /* next r1 packed */
.endif
}
{
    v13:12 = vdeal(v12, v15, r6)       /* merge lo128+hi128 r1 t0..3 */
    v6.w = vadd(v6.w, v7.w)            /* hi128 r0 t4..5 */
.if \ld_last
    v4 = vmem(r2++#1)                  /* next lo128 x_t0 */
.endif
}
{
    \dst_r1_03\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(v6, v2, r6)         /* merge lo128+hi128 r0 t4..5 */
.if \ld_last
    v5 = vmem(r10++#1)                 /* next lo128 x_t1 */
.endif
}
{
    \dst_r0_45\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(v11, v10, r6)
.if \ld_last
    v6 = vmem(r11++#1)                 /* next lo128 x_t2 */
.endif
}
{
    v12.w = vadd(v12.w, v13.w)         /* hi128 r1 t4..5 */
.if \ld_last
    v2 = vand(v0, v30)                 /* next r0 lo */
    v0.uh = vlsr(v0.uh, r14)           /* next r0 hi >> 4 */
    v7 = vmem(r12++#1)                 /* next lo128 x_t3 */
.endif
}
{
    v13:12 = vdeal(v12, v3, r6)        /* merge lo128+hi128 r1 t4..5 */
.if \ld_last
    v3 = vand(v1, v30)                 /* next r1 lo */
.endif
}
{
    \dst_r1_45\().w = vadd(v12.w, v13.w)
.if \ld_last
    v1.uh = vlsr(v1.uh, r14)           /* next r1 hi >> 4 */
.endif
}
.endm

/* Store all 12 vectors (r0/r1 x t0..t5) for a 2048-col block (exact 64-bit vdeal r7=#-8!) */
.macro Q4_2R6T_STORE_12
{
    v1:0 = vdeal(v21, v20, r7)
}
{
    v3:2 = vdeal(v23, v22, r7)
}
{
    v5:4 = vdeal(v2, v0, r7)           /* v4=r0_t0, v5=r0_t2 */
}
{
    v7:6 = vdeal(v3, v1, r7)           /* v6=r0_t1, v7=r0_t3 */
    vmem(r16++#1) = v4                 /* r0_t0 */
}
{
    v9:8 = vdeal(v25, v24, r7)
    vmem(r17++#1) = v6                 /* r0_t1 */
}
{
    v11:10 = vdeal(v27, v26, r7)
    vmem(r18++#1) = v5                 /* r0_t2 */
}
{
    v13:12 = vdeal(v10, v8, r7)        /* v12=r1_t0, v13=r1_t2 */
    vmem(r19++#1) = v7                 /* r0_t3 */
}
{
    v15:14 = vdeal(v11, v9, r7)        /* v14=r1_t1, v15=r1_t3 */
    vmem(r22++#1) = v12                /* r1_t0 */
}
{
    v1:0 = vdeal(v17, v16, r7)         /* v0=r0_t4, v1=r0_t5 */
    vmem(r23++#1) = v14                /* r1_t1 */
}
{
    v3:2 = vdeal(v19, v18, r7)         /* v2=r1_t4, v3=r1_t5 */
    vmem(r24++#1) = v13                /* r1_t2 */
}
{
    vmem(r25++#1) = v15                /* r1_t3 */
}
{
    vmem(r20++#1) = v0                 /* r0_t4 */
}
{
    vmem(r21++#1) = v1                 /* r0_t5 */
}
{
    vmem(r26++#1) = v2                 /* r1_t4 */
}
.endm

/* void q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81(const uint8_t *qr0 [r0], uint32_t row_stride [r1],
 *                                              const uint8_t *l1d_slab [r2], uint32_t x_stride [r3],
 *                                              uint32_t nb2k [r4], int32_t *out_base [r5]); */
    .p2align 5
    .globl q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81
    .type  q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81, @function
q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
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
    r8  = add(r0, r1)                  /* qr1 */
    r10 = add(r2, r3)                  /* x_t1 */
    r14 = asl(r4, #7)                  /* row_off = nb2k * 128 */
    r9  = asl(r4, #9)                  /* tok_off = nb2k * 512 */
}
{
    r11 = add(r10, r3)                 /* x_t2 */
    r16 = r5                           /* out r0_t0 */
    r17 = add(r5, r9)                  /* out r0_t1 */
    r22 = add(r5, r14)                 /* out r1_t0 */
}
{
    r12 = add(r11, r3)                 /* x_t3 */
    r18 = add(r17, r9)                 /* out r0_t2 */
    r23 = add(r17, r14)                /* out r1_t1 */
}
{
    r13 = add(r12, r3)                 /* x_t4 */
    r19 = add(r18, r9)                 /* out r0_t3 */
    r24 = add(r18, r14)                /* out r1_t2 */
}
{
    r15 = add(r13, r3)                 /* x_t5 */
    r20 = add(r19, r9)                 /* out r0_t4 */
    r25 = add(r19, r14)                /* out r1_t3 */
}
{
    r21 = add(r20, r9)                 /* out r0_t5 */
    r26 = add(r20, r14)                /* out r1_t4 */
    r6  = #-4
    r7  = #-8
}
{
    r27 = add(r21, r14)                /* out r1_t5 */
    r5  = ##0x0F0F0F0F
    r14 = #4
}
{
    r3  = #64                          /* valign Rt in r0..r7! */
    v30 = vsplat(r5)
    loop0(.Lw4_2r6t_loop, r4)
}
    .falign
.Lw4_2r6t_loop:
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r8++#1); v2 = vand(v0, v30); v0.uh = vlsr(v0.uh, r14) }
{ v4 = vmem(r2++#1); v3 = vand(v1, v30); v1.uh = vlsr(v1.uh, r14) }
{ v5 = vmem(r10++#1) }
{ v6 = vmem(r11++#1) }
{ v7 = vmem(r12++#1) }
    /* Chunk 0: cols 0..511 -> v20/v24 (t0..3), v16/v18 (t4..5) */
    Q4_W4_2R6T_256 v20, v24, v16, v18, 1
    Q4_W4_2R6T_256 v21, v25, v17, v19, 1
{ v13:12 = vdeal(v21, v20, r6) }
{ v20.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v25, v24, r6) }
{ v24.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v17, v16, r6) }
{ v16.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v19, v18, r6) }
{ v18.w  = vadd(v12.w, v13.w) }
    /* Chunk 1: cols 512..1023 -> v21/v25 (t0..3), merge t4..5 into v16/v18 (1024 cols!) */
    Q4_W4_2R6T_256 v21, v25, v17, v19, 1
    Q4_W4_2R6T_256 v22, v26, v28, v29, 1
{ v13:12 = vdeal(v22, v21, r6) }
{ v21.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v26, v25, r6) }
{ v25.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v28, v17, r6) }
{ v17.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v29, v19, r6) }
{ v19.w  = vadd(v12.w, v13.w) }
{ v13:12 = vdeal(v17, v16, r6) }
{ v16.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v19, v18, r6) }
{ v18.w  = vadd(v12.w, v13.w) }
    /* Chunk 2: cols 1024..1535 -> v22/v26 (t0..3), v17/v19 (t4..5) */
    Q4_W4_2R6T_256 v22, v26, v17, v19, 1
    Q4_W4_2R6T_256 v23, v27, v28, v29, 1
{ v13:12 = vdeal(v23, v22, r6) }
{ v22.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v27, v26, r6) }
{ v26.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v28, v17, r6) }
{ v17.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v29, v19, r6) }
{ v19.w  = vadd(v12.w, v13.w) }
    /* Chunk 3: cols 1536..2047 -> v23/v27 (t0..3), merge t4..5 into v17/v19 (cols 1024..2047!) */
    Q4_W4_2R6T_256 v23, v27, v28, v29, 1
    Q4_W4_2R6T_256 v14, v15, v2,  v3,  0
{ v13:12 = vdeal(v14, v23, r6) }
{ v23.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v15, v27, r6) }
{ v27.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v2, v28, r6) }
{ v28.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v3, v29, r6) }
{ v29.w  = vadd(v12.w, v13.w) }
{ v13:12 = vdeal(v28, v17, r6) }
{ v17.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v29, v19, r6) }
{ v19.w  = vadd(v12.w, v13.w) }
    Q4_2R6T_STORE_12
{
    vmem(r27++#1) = v3                 /* r1_t5 */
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
    r25:24 = memd(r29+#32)
    r27:26 = memd(r29+#40)
}
{
    dealloc_return
}
    .size q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81, .-q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81

/* =========================================================================
 * Wave 1K/150 2A-1: Single-Pass 1x-Weight-Read 2-Row x 8-Token W4_G64 Dot
 *   void q4_hvx_dot_t32_w4_2048_2rows_k8_v81(const uint8_t *qr0 [r0],
 *                                            uint32_t row_stride [r1],
 *                                            const int8_t *xq0   [r2],
 *                                            uint32_t x_stride   [r3],
 *                                            uint32_t nb2k       [r4],
 *                                            int32_t *out_base   [r5]);
 *   - Works for BOTH compact L1D slab (K=2048, x_stride=2304) AND multi-block
 *     non-L1D K=2048*nb2k (e.g., DFlash2 B=8 down_proj K=6144, x_stride=K)!
 *   - Uses ONLY v0..v13 as scratch so all 16 chunk outputs live in v16..v29,
 *     v31, v14 with v30=0x0F0F0F0F constant (0 HVX stack spills, 32 B frame!).
 * ========================================================================= */
.macro Q4_W4_2R8T_256 dst_r0_03, dst_r1_03, dst_r0_47, dst_r1_47, ld_last
    /* lo128 t0..3: v2=r0_lo, v3=r1_lo, v0=r0_hi>>4, v1=r1_hi>>4, v4..v7=x_t0..t3 -> r0:v12, r1:v13 */
{ v8.w   = vrmpy(v2.ub, v4.b); v9.w   = vrmpy(v2.ub, v5.b); v0 = vand(v0, v30); v1 = vand(v1, v30) }
{ v10.w  = vrmpy(v2.ub, v6.b); v11.w  = vrmpy(v2.ub, v7.b); v9:8   = vdeal(v9, v8, r6) }
{ v12.w  = vadd(v8.w, v9.w);   v11:10 = vdeal(v11, v10, r6) }
{ v13.w  = vadd(v10.w, v11.w); v8.w   = vrmpy(v3.ub, v4.b); v9.w   = vrmpy(v3.ub, v5.b) }
{ v13:12 = vdeal(v13, v12, r6); v10.w = vrmpy(v3.ub, v6.b); v11.w  = vrmpy(v3.ub, v7.b) }
{ v12.w  = vadd(v12.w, v13.w); v9:8   = vdeal(v9, v8, r6);  v4 = vmem(r13++#1) }
{ v13.w  = vadd(v8.w, v9.w);   v11:10 = vdeal(v11, v10, r6); v5 = vmem(r15++#1) }
{ v10.w  = vadd(v10.w, v11.w); v6 = vmem(r16++#1) }
{ v9:8   = vdeal(v10, v13, r6); v7 = vmem(r17++#1) }
{ v13.w  = vadd(v8.w, v9.w);   v8.w   = vrmpy(v2.ub, v4.b); v9.w   = vrmpy(v2.ub, v5.b) }
    /* lo128 t4..7: v2=r0_lo, v3=r1_lo, v4..v7=x_t4..t7 -> r0:v2, r1:v3 */
{ v10.w  = vrmpy(v2.ub, v6.b); v11.w  = vrmpy(v2.ub, v7.b); v9:8   = vdeal(v9, v8, r6) }
{ v2.w   = vadd(v8.w, v9.w);   v11:10 = vdeal(v11, v10, r6) }
{ v10.w  = vadd(v10.w, v11.w); v8.w   = vrmpy(v3.ub, v4.b); v9.w   = vrmpy(v3.ub, v5.b) }
{ v11:10 = vdeal(v10, v2, r6); v4 = vmem(r2++#1) }
{ v2.w   = vadd(v10.w, v11.w); v10.w  = vrmpy(v3.ub, v6.b); v11.w  = vrmpy(v3.ub, v7.b); v5 = vmem(r10++#1) }
{ v9:8   = vdeal(v9, v8, r6);  v6 = vmem(r11++#1) }
{ v3.w   = vadd(v8.w, v9.w);   v11:10 = vdeal(v11, v10, r6); v7 = vmem(r12++#1) }
{ v10.w  = vadd(v10.w, v11.w) }
{ v11:10 = vdeal(v10, v3, r6); v8.w   = vrmpy(v0.ub, v4.b); v9.w   = vrmpy(v0.ub, v5.b) }
{ v3.w   = vadd(v10.w, v11.w); v10.w  = vrmpy(v0.ub, v6.b); v11.w  = vrmpy(v0.ub, v7.b) }
{ v9:8   = vdeal(v9, v8, r6) }
    /* hi128 t0..3: v0=r0_hi, v1=r1_hi, v4..v7=x_t0..t3; live lo128: v12,v13,v2,v3 */
{ v15.w  = vadd(v8.w, v9.w);   v11:10 = vdeal(v11, v10, r6) }
{ v10.w  = vadd(v10.w, v11.w); v8.w   = vrmpy(v1.ub, v4.b); v9.w   = vrmpy(v1.ub, v5.b) }
{ v11:10 = vdeal(v10, v15, r6); v4 = vmem(r13++#1) }
{ v15.w  = vadd(v10.w, v11.w); v10.w  = vrmpy(v1.ub, v6.b); v11.w  = vrmpy(v1.ub, v7.b); v5 = vmem(r15++#1) }
{ v9:8   = vdeal(v9, v8, r6);  v6 = vmem(r16++#1) }
{ v8.w   = vadd(v8.w, v9.w);   v11:10 = vdeal(v11, v10, r6); v7 = vmem(r17++#1) }
{ v10.w  = vadd(v10.w, v11.w) }
{ v11:10 = vdeal(v10, v8, r6) }
{ v10.w  = vadd(v10.w, v11.w); v9:8   = vdeal(v15, v12, r6) }
.if \ld_last
{ \dst_r0_03\().w = vadd(v8.w, v9.w); v9:8 = vdeal(v10, v13, r6) }
{ \dst_r1_03\().w = vadd(v8.w, v9.w); v8.w = vrmpy(v0.ub, v4.b); v9.w = vrmpy(v0.ub, v5.b) }
.else
{ v15.w  = vadd(v8.w, v9.w);   v9:8   = vdeal(v10, v13, r6) }
{ v13:12 = vdeal(v15, \dst_r0_03, r6); v15.w = vadd(v8.w, v9.w) }
{ \dst_r0_03\().w = vadd(v12.w, v13.w); v13:12 = vdeal(v15, \dst_r1_03, r6) }
{ \dst_r1_03\().w = vadd(v12.w, v13.w); v8.w = vrmpy(v0.ub, v4.b); v9.w = vrmpy(v0.ub, v5.b) }
.endif
    /* hi128 t4..7 */
{ v10.w  = vrmpy(v0.ub, v6.b); v11.w  = vrmpy(v0.ub, v7.b); v9:8   = vdeal(v9, v8, r6) }
{ v12.w  = vadd(v8.w, v9.w);   v11:10 = vdeal(v11, v10, r6)
.if \ld_last
  v0 = vmem(r0++#1)
.endif
}
{ v10.w  = vadd(v10.w, v11.w); v8.w   = vrmpy(v1.ub, v4.b); v9.w   = vrmpy(v1.ub, v5.b) }
{ v11:10 = vdeal(v10, v12, r6)
.if \ld_last
  v4 = vmem(r2++#1)
.endif
}
{ v12.w  = vadd(v10.w, v11.w); v10.w  = vrmpy(v1.ub, v6.b); v11.w  = vrmpy(v1.ub, v7.b)
.if \ld_last
  v5 = vmem(r10++#1)
.endif
}
{ v9:8   = vdeal(v9, v8, r6)
.if \ld_last
  v1 = vmem(r8++#1)
.endif
}
{ v15.w  = vadd(v8.w, v9.w);   v11:10 = vdeal(v11, v10, r6)
.if \ld_last
  v6 = vmem(r11++#1)
.endif
}
{ v10.w  = vadd(v10.w, v11.w); v13:12 = vdeal(v12, v2, r6)
.if \ld_last
  v7 = vmem(r12++#1)
.endif
}
.if \ld_last
{ \dst_r0_47\().w = vadd(v12.w, v13.w); v9:8 = vdeal(v10, v15, r6); v2 = vand(v0, v30) }
{ v8.w   = vadd(v8.w, v9.w); v0.uh = vlsr(v0.uh, r14) }
{ v9:8   = vdeal(v8, v3, r6) }
{ \dst_r1_47\().w = vadd(v8.w, v9.w);   v3 = vand(v1, v30); v1.uh = vlsr(v1.uh, r14) }
.else
{ v15.w  = vadd(v12.w, v13.w); v9:8   = vdeal(v10, v15, r6) }
{ v13:12 = vdeal(v15, \dst_r0_47, r6); v8.w = vadd(v8.w, v9.w) }
{ \dst_r0_47\().w = vadd(v12.w, v13.w); v9:8 = vdeal(v8, v3, r6) }
{ v15.w  = vadd(v8.w, v9.w) }
{ v13:12 = vdeal(v15, \dst_r1_47, r6) }
{ \dst_r1_47\().w = vadd(v12.w, v13.w) }
.endif
.endm

/* Store 4 tokens (t_base..t_base+3) for one row from 4 chunk regs (c0..c3) */
.macro Q4_2R8T_STORE4 c0, c1, c2, c3, ptr_reg, stride_reg
{
    v1:0 = vdeal(\c1, \c0, r7)
}
{
    v3:2 = vdeal(\c3, \c2, r7)
}
{
    v5:4 = vdeal(v2, v0, r7)           /* v4 = t+0, v5 = t+2 */
}
{
    v7:6 = vdeal(v3, v1, r7)           /* v6 = t+1, v7 = t+3 */
    vmem(\ptr_reg+#0) = v4
    \ptr_reg = add(\ptr_reg, \stride_reg)
}
{
    vmem(\ptr_reg+#0) = v6
    \ptr_reg = add(\ptr_reg, \stride_reg)
}
{
    vmem(\ptr_reg+#0) = v5
    \ptr_reg = add(\ptr_reg, \stride_reg)
}
{
    vmem(\ptr_reg+#0) = v7
    \ptr_reg = add(\ptr_reg, \stride_reg)
}
.endm

    .p2align 5
    .globl q4_hvx_dot_t32_w4_2048_2rows_k8_v81
    .type  q4_hvx_dot_t32_w4_2048_2rows_k8_v81, @function
q4_hvx_dot_t32_w4_2048_2rows_k8_v81:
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
    r8  = add(r0, r1)                  /* qr1 */
    r10 = add(r2, r3)                  /* x_t1 */
    r19 = asl(r4, #7)                  /* row_off = nb2k * 128 */
    r20 = asl(r4, #9)                  /* tok_off = nb2k * 512 */
}
{
    r11 = add(r10, r3)                 /* x_t2 */
    r18 = r5                           /* out r0_t0 cursor */
    r21 = add(r5, r19)                 /* out r1_t0 cursor */
    r6  = #-4
}
{
    r12 = add(r11, r3)                 /* x_t3 */
    r7  = #-8
    r14 = #4
}
{
    r13 = add(r12, r3)                 /* x_t4 */
    r5  = ##0x0F0F0F0F
}
{
    r15 = add(r13, r3)                 /* x_t5 */
    v30 = vsplat(r5)
}
{
    r16 = add(r15, r3)                 /* x_t6 */
}
{
    r17 = add(r16, r3)                 /* x_t7 */
    loop0(.Lw4_2r8t_loop, r4)
}
    .falign
.Lw4_2r8t_loop:
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r8++#1); v2 = vand(v0, v30); v0.uh = vlsr(v0.uh, r14) }
{ v4 = vmem(r2++#1); v3 = vand(v1, v30); v1.uh = vlsr(v1.uh, r14) }
{ v5 = vmem(r10++#1) }
{ v6 = vmem(r11++#1) }
{ v7 = vmem(r12++#1) }
    /* Chunk 0: cols 0..511 -> (v16, v20, v24, v28) */
    Q4_W4_2R8T_256 v16, v20, v24, v28, 1
    Q4_W4_2R8T_256 v17, v21, v25, v29, 1
{ v13:12 = vdeal(v17, v16, r6) }
{ v16.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v21, v20, r6) }
{ v20.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v25, v24, r6) }
{ v24.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v29, v28, r6) }
{ v28.w  = vadd(v12.w, v13.w) }
    /* Chunk 1: cols 512..1023 -> (v17, v21, v25, v29) */
    Q4_W4_2R8T_256 v17, v21, v25, v29, 1
    Q4_W4_2R8T_256 v18, v22, v26, v31, 1
{ v13:12 = vdeal(v18, v17, r6) }
{ v17.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v22, v21, r6) }
{ v21.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v26, v25, r6) }
{ v25.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v31, v29, r6) }
{ v29.w  = vadd(v12.w, v13.w) }
    /* Chunk 2: cols 1024..1535 -> (v18, v22, v26, v31) */
    Q4_W4_2R8T_256 v18, v22, v26, v31, 1
    Q4_W4_2R8T_256 v19, v23, v27, v14, 1
{ v13:12 = vdeal(v19, v18, r6) }
{ v18.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v23, v22, r6) }
{ v22.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v27, v26, r6) }
{ v26.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v14, v31, r6) }
{ v31.w  = vadd(v12.w, v13.w) }
    /* Chunk 3: cols 1536..2047 -> (v19, v23, v27, v14); ld_last=0 folds directly into them! */
    Q4_W4_2R8T_256 v19, v23, v27, v14, 1
    Q4_W4_2R8T_256 v19, v23, v27, v14, 0
{ r9 = r18 }
    /* Store all 16 output vectors (r0 t0..7, r1 t0..7) */
    Q4_2R8T_STORE4 v16, v17, v18, v19, r9, r20
    Q4_2R8T_STORE4 v24, v25, v26, v27, r9, r20
{ r9 = r21; r18 = add(r18, #128) }
    Q4_2R8T_STORE4 v20, v21, v22, v23, r9, r20
    Q4_2R8T_STORE4 v28, v29, v31, v14, r9, r20
{
    r21 = add(r21, #128)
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
    .size q4_hvx_dot_t32_w4_2048_2rows_k8_v81, .-q4_hvx_dot_t32_w4_2048_2rows_k8_v81

/* --- Q8 2rows x 6toks (uses ONLY v0..v15 as scratch; v28,v29,v31 untouched!) --- */
.macro Q4_Q8_2R6T_256 dst_r0_03, dst_r1_03, dst_r0_45, dst_r1_45, ld_last
    /* lo128: v0=r0_lo, v1=r1_lo, v4..v7=x_t0..t3 */
{
    v8.w  = vrmpy(v0.b, v4.b)
    v9.w  = vrmpy(v0.b, v5.b)
}
{
    v10.w = vrmpy(v0.b, v6.b)
    v11.w = vrmpy(v0.b, v7.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v8.w  = vrmpy(v1.b, v4.b)
    v9.w  = vrmpy(v1.b, v5.b)
    v15:14 = vdeal(v11, v10, r6)
}
{
    v10.w = vrmpy(v1.b, v6.b)
    v11.w = vrmpy(v1.b, v7.b)
    v12.w = vadd(v12.w, v13.w)
    v14.w = vadd(v14.w, v15.w)
}
{
    v13:12 = vdeal(v14, v12, r6)
    v4 = vmem(r13++#1)                 /* lo128 x_t4 */
}
{
    v14.w  = vadd(v12.w, v13.w)        /* lo128 r0 t0..3 */
    v13:12 = vdeal(v9, v8, r6)
    v5 = vmem(r15++#1)                 /* lo128 x_t5 */
}
{
    v7:6 = vdeal(v11, v10, r6)
    v12.w = vadd(v12.w, v13.w)
}
{
    v6.w = vadd(v6.w, v7.w)
    v8.w = vrmpy(v0.b, v4.b)           /* lo128 r0 t4 */
    v9.w = vrmpy(v0.b, v5.b)           /* lo128 r0 t5 */
}
{
    v13:12 = vdeal(v6, v12, r6)
    v10.w = vrmpy(v1.b, v4.b)          /* lo128 r1 t4 */
    v11.w = vrmpy(v1.b, v5.b)          /* lo128 r1 t5 */
}
{
    v15.w = vadd(v12.w, v13.w)         /* lo128 r1 t0..3 */
    v3:2  = vdeal(v9, v8, r6)
    v0 = vmem(r0++#1)                  /* hi128 r0 */
}
{
    v2.w  = vadd(v2.w, v3.w)           /* lo128 r0 t4..5 */
    v13:12 = vdeal(v11, v10, r6)
    v1 = vmem(r8++#1)                  /* hi128 r1 */
}
{
    v3.w = vadd(v12.w, v13.w)          /* lo128 r1 t4..5 */
    v4 = vmem(r2++#1)                  /* hi128 x_t0 */
}
{
    v5 = vmem(r10++#1)                 /* hi128 x_t1 */
}
{
    v6 = vmem(r11++#1)                 /* hi128 x_t2 */
}
{
    v7 = vmem(r12++#1)                 /* hi128 x_t3 */
}
    /* hi128: v0=r0_hi, v1=r1_hi, v4..v7=x_t0..t3 */
{
    v8.w  = vrmpy(v0.b, v4.b)
    v9.w  = vrmpy(v0.b, v5.b)
}
{
    v10.w = vrmpy(v0.b, v6.b)
    v11.w = vrmpy(v0.b, v7.b)
    v13:12 = vdeal(v9, v8, r6)
}
{
    v8.w  = vrmpy(v1.b, v4.b)
    v9.w  = vrmpy(v1.b, v5.b)
    v12.w = vadd(v12.w, v13.w)
}
{
    v10.w = vrmpy(v1.b, v6.b)
    v11.w = vrmpy(v1.b, v7.b)
    v7:6  = vdeal(v11, v10, r6)
}
{
    v6.w  = vadd(v6.w, v7.w)
    v4 = vmem(r13++#1)                 /* hi128 x_t4 */
}
{
    v13:12 = vdeal(v6, v12, r6)
    v5 = vmem(r15++#1)                 /* hi128 x_t5 */
}
{
    v12.w = vadd(v12.w, v13.w)         /* hi128 r0 t0..3 */
    v7:6  = vdeal(v9, v8, r6)
}
{
    v13:12 = vdeal(v12, v14, r6)       /* merge lo128+hi128 r0 t0..3 */
    v6.w = vadd(v6.w, v7.w)
}
{
    \dst_r0_03\().w = vadd(v12.w, v13.w)
    v8.w  = vrmpy(v0.b, v4.b)          /* hi128 r0 t4 */
    v9.w  = vrmpy(v0.b, v5.b)          /* hi128 r0 t5 */
}
{
    v13:12 = vdeal(v11, v10, r6)
    v10.w = vrmpy(v1.b, v4.b)          /* hi128 r1 t4 */
    v11.w = vrmpy(v1.b, v5.b)          /* hi128 r1 t5 */
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v13:12 = vdeal(v12, v6, r6)
.if \ld_last
    v0 = vmem(r0++#1)                  /* next lo128 r0 */
.endif
}
{
    v12.w = vadd(v12.w, v13.w)         /* hi128 r1 t0..3 */
    v7:6  = vdeal(v9, v8, r6)
.if \ld_last
    v1 = vmem(r8++#1)                  /* next lo128 r1 */
.endif
}
{
    v13:12 = vdeal(v12, v15, r6)       /* merge lo128+hi128 r1 t0..3 */
    v6.w = vadd(v6.w, v7.w)            /* hi128 r0 t4..5 */
.if \ld_last
    v4 = vmem(r2++#1)                  /* next lo128 x_t0 */
.endif
}
{
    \dst_r1_03\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(v6, v2, r6)         /* merge lo128+hi128 r0 t4..5 */
.if \ld_last
    v5 = vmem(r10++#1)                 /* next lo128 x_t1 */
.endif
}
{
    \dst_r0_45\().w = vadd(v12.w, v13.w)
    v13:12 = vdeal(v11, v10, r6)
.if \ld_last
    v6 = vmem(r11++#1)                 /* next lo128 x_t2 */
.endif
}
{
    v12.w = vadd(v12.w, v13.w)         /* hi128 r1 t4..5 */
.if \ld_last
    v7 = vmem(r12++#1)                 /* next lo128 x_t3 */
.endif
}
{
    v13:12 = vdeal(v12, v3, r6)        /* merge lo128+hi128 r1 t4..5 */
}
{
    \dst_r1_45\().w = vadd(v12.w, v13.w)
}
.endm

/* void q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81(const int8_t *qr0 [r0], uint32_t row_stride [r1],
 *                                              const uint8_t *l1d_slab [r2], uint32_t x_stride [r3],
 *                                              uint32_t nb2k [r4], int32_t *out_base [r5]); */
    .p2align 5
    .globl q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81
    .type  q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81, @function
q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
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
    r8  = add(r0, r1)                  /* qr1 */
    r10 = add(r2, r3)                  /* x_t1 */
    r14 = asl(r4, #7)                  /* row_off = nb2k * 128 */
    r9  = asl(r4, #9)                  /* tok_off = nb2k * 512 */
}
{
    r11 = add(r10, r3)                 /* x_t2 */
    r16 = r5                           /* out r0_t0 */
    r17 = add(r5, r9)                  /* out r0_t1 */
    r22 = add(r5, r14)                 /* out r1_t0 */
}
{
    r12 = add(r11, r3)                 /* x_t3 */
    r18 = add(r17, r9)                 /* out r0_t2 */
    r23 = add(r17, r14)                /* out r1_t1 */
}
{
    r13 = add(r12, r3)                 /* x_t4 */
    r19 = add(r18, r9)                 /* out r0_t3 */
    r24 = add(r18, r14)                /* out r1_t2 */
}
{
    r15 = add(r13, r3)                 /* x_t5 */
    r20 = add(r19, r9)                 /* out r0_t4 */
    r25 = add(r19, r14)                /* out r1_t3 */
}
{
    r21 = add(r20, r9)                 /* out r0_t5 */
    r26 = add(r20, r14)                /* out r1_t4 */
    r6  = #-4
    r7  = #-8
}
{
    r27 = add(r21, r14)                /* out r1_t5 */
    r3  = #64                          /* valign Rt in r0..r7! */
    loop0(.Lq8_2r6t_loop, r4)
}
    .falign
.Lq8_2r6t_loop:
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r8++#1) }
{ v4 = vmem(r2++#1) }
{ v5 = vmem(r10++#1) }
{ v6 = vmem(r11++#1) }
{ v7 = vmem(r12++#1) }
    Q4_Q8_2R6T_256 v20, v24, v16, v18, 1
    Q4_Q8_2R6T_256 v21, v25, v17, v19, 1
{ v13:12 = vdeal(v21, v20, r6) }
{ v20.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v25, v24, r6) }
{ v24.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v17, v16, r6) }
{ v16.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v19, v18, r6) }
{ v18.w  = vadd(v12.w, v13.w) }
    Q4_Q8_2R6T_256 v21, v25, v17, v19, 1
    Q4_Q8_2R6T_256 v22, v26, v28, v29, 1
{ v13:12 = vdeal(v22, v21, r6) }
{ v21.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v26, v25, r6) }
{ v25.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v28, v17, r6) }
{ v17.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v29, v19, r6) }
{ v19.w  = vadd(v12.w, v13.w) }
{ v13:12 = vdeal(v17, v16, r6) }
{ v16.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v19, v18, r6) }
{ v18.w  = vadd(v12.w, v13.w) }
    Q4_Q8_2R6T_256 v22, v26, v17, v19, 1
    Q4_Q8_2R6T_256 v23, v27, v28, v29, 1
{ v13:12 = vdeal(v23, v22, r6) }
{ v22.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v27, v26, r6) }
{ v26.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v28, v17, r6) }
{ v17.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v29, v19, r6) }
{ v19.w  = vadd(v12.w, v13.w) }
    Q4_Q8_2R6T_256 v23, v27, v28, v29, 1
    Q4_Q8_2R6T_256 v14, v15, v2,  v3,  0
{ v13:12 = vdeal(v14, v23, r6) }
{ v23.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v15, v27, r6) }
{ v27.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v2, v28, r6) }
{ v28.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v3, v29, r6) }
{ v29.w  = vadd(v12.w, v13.w) }
{ v13:12 = vdeal(v28, v17, r6) }
{ v17.w  = vadd(v12.w, v13.w); v13:12 = vdeal(v29, v19, r6) }
{ v19.w  = vadd(v12.w, v13.w) }
    Q4_2R6T_STORE_12
{
    vmem(r27++#1) = v3                 /* r1_t5 */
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
    r25:24 = memd(r29+#32)
    r27:26 = memd(r29+#40)
}
{
    dealloc_return
}
    .size q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81, .-q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81

/* =========================================================================
 * Wave-1493 Compact L1D K=512 32-Row Multi-Token GEMV (M=1..6, 640 B/row!)
 *   - ZERO vextract, ZERO scalar sfadd, ZERO HVX stack spills!
 *   - 2-token lockstep: 1x weight load/unpack, 1x non-FTZ FP16 sr decode,
 *     2x vrmpy/pkt, 1x vmemu store of 32 floats/token!
 *   - 100% pure 128B HVX vmem on tile_q0 & sr0 (0 scalar VTCM reads!)
 *   - Strictly IEEE Vsf across loops/branches, 0 XQF32 hazards, 0-ULP exact!
 * ========================================================================= */

/* 4-row lockstep 2-token W4_512 dot (cols 0..255 or 256..511).
 * Pinned: v28:29=x_t0, v26:27=x_t1, v31=0x0F0F0F0F.
 * Outputs 16 exact group dots in bytes 0..63 of dst_t0 and dst_t1.
 * Clobbers ONLY v0..v17 (v18..v31 untouched!). */
.macro Q4_W4_4ROWS_K2_L1D dst_t0, dst_t1
{
    v0 = vmem(r0+#0)                   /* r0 packed (256 nibbles) */
}
{
    v1 = vmem(r0+#2)                   /* r1 packed */
    v2 = vand(v0, v31)                 /* r0 lo4 */
    v3.uh = vlsr(v0.uh, r14)           /* r14 = #4 */
}
{
    v3 = vand(v3, v31)                 /* r0 hi4 */
    v4.w  = vrmpy(v2.ub, v28.b)        /* t0 r0 g01 */
    v12.w = vrmpy(v2.ub, v26.b)        /* t1 r0 g01 */
}
{
    v8.w  = vrmpy(v3.ub, v29.b)        /* t0 r0 g23 */
    v16.w = vrmpy(v3.ub, v27.b)        /* t1 r0 g23 */
    v2 = vand(v1, v31)                 /* r1 lo4 */
    v3.uh = vlsr(v1.uh, r14)
}
{
    v0 = vmem(r0+#4)                   /* r2 packed */
    v3 = vand(v3, v31)                 /* r1 hi4 */
    v5.w  = vrmpy(v2.ub, v28.b)        /* t0 r1 g01 */
    v13.w = vrmpy(v2.ub, v26.b)        /* t1 r1 g01 */
}
{
    v1 = vmem(r0+#6)                   /* r3 packed */
    r0 = add(r0, #1024)                /* advance 4 rows */
    v9.w  = vrmpy(v3.ub, v29.b)        /* t0 r1 g23 */
    v17.w = vrmpy(v3.ub, v27.b)        /* t1 r1 g23 */
}
{
    v7:6 = vdeal(v5, v4, r6)           /* t0 r0,r1 g01 */
    v2 = vand(v0, v31)                 /* r2 lo4 */
}
{
    v4.w = vadd(v6.w, v7.w)
    v3.uh = vlsr(v0.uh, r14)
}
{
    v7:6 = vdeal(v9, v8, r6)           /* t0 r0,r1 g23 */
    v3 = vand(v3, v31)                 /* r2 hi4 */
}
{
    v8.w = vadd(v6.w, v7.w)
    v7:6 = vdeal(v13, v12, r6)         /* t1 r0,r1 g01 */
}
{
    v12.w = vadd(v6.w, v7.w)
    v5.w  = vrmpy(v2.ub, v28.b)        /* t0 r2 g01 */
    v13.w = vrmpy(v2.ub, v26.b)        /* t1 r2 g01 */
}
{
    v7:6  = vdeal(v17, v16, r6)        /* t1 r0,r1 g23 (reads old v17 before new write!) */
    v9.w  = vrmpy(v3.ub, v29.b)        /* t0 r2 g23 */
    v17.w = vrmpy(v3.ub, v27.b)        /* t1 r2 g23 */
}
{
    v16.w = vadd(v6.w, v7.w)
}
{
    v2 = vand(v1, v31)                 /* r3 lo4 */
    v3.uh = vlsr(v1.uh, r14)
}
{
    v3 = vand(v3, v31)                 /* r3 hi4 */
    v6.w  = vrmpy(v2.ub, v28.b)        /* t0 r3 g01 */
    v14.w = vrmpy(v2.ub, v26.b)        /* t1 r3 g01 */
}
{
    v10.w = vrmpy(v3.ub, v29.b)        /* t0 r3 g23 */
    v15.w = vrmpy(v3.ub, v27.b)        /* t1 r3 g23 */
    v1:0  = vdeal(v6, v5, r6)          /* t0 r2,r3 g01 */
}
{
    v0.w = vadd(v0.w, v1.w)
    v3:2 = vdeal(v10, v9, r6)          /* t0 r2,r3 g23 */
}
{
    v2.w = vadd(v2.w, v3.w)
    v5:4 = vdeal(v0, v4, r6)           /* t0 r0..3 g01 */
}
{
    v4.w = vadd(v4.w, v5.w)
    v9:8 = vdeal(v2, v8, r6)           /* t0 r0..3 g23 */
}
{
    v8.w = vadd(v8.w, v9.w)
    v1:0 = vdeal(v14, v13, r6)         /* t1 r2,r3 g01 */
}
{
    v0.w = vadd(v0.w, v1.w)
    v5:4 = vdeal(v8, v4, r6)           /* t0 merge g01+g23 */
}
{
    v4.w = vadd(v4.w, v5.w)
    v3:2 = vdeal(v15, v17, r6)         /* t1 r2,r3 g23 */
}
{
    v2.w = vadd(v2.w, v3.w)
    v5:4 = vdeal(v4, v4, r6)           /* t0 final 1w/grp */
}
{
    v4.w = vadd(v4.w, v5.w)
    v13:12 = vdeal(v0, v12, r6)        /* t1 r0..3 g01 */
}
{
    v12.w = vadd(v12.w, v13.w)
    v5 = vror(v4, r15)                 /* r15 = #32 */
}
{
    v7:6 = vshuff(v5, v4, r7)          /* r7 = #-8 -> v6 = t0 16 dots! */
}
{
    v17:16 = vdeal(v2, v16, r6)        /* t1 r0..3 g23 */
    \dst_t0 = v6
}
{
    v16.w = vadd(v16.w, v17.w)
}
{
    v13:12 = vdeal(v16, v12, r6)       /* t1 merge g01+g23 */
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v13:12 = vdeal(v12, v12, r6)       /* t1 final 1w/grp */
}
{
    v12.w = vadd(v12.w, v13.w)
}
{
    v13 = vror(v12, r15)
}
{
    v3:2 = vshuff(v13, v12, r7)
}
{
    \dst_t1 = v2
}
.endm

/* 4-row lockstep 2-token Q8_512 dot (cols 0..255 or 256..511, stride 512 B/row).
 * Pinned: v28:29=x_t0, v26:27=x_t1. Clobbers ONLY v0..v17. */
.macro Q4_Q8_4ROWS_K2_L1D dst_t0, dst_t1
{ v0 = vmem(r0+#0) }                   /* r0 lo128 */
{ v1 = vmem(r0+#1); v4.w = vrmpy(v0.b, v28.b); v12.w = vrmpy(v0.b, v26.b) }
{ v2 = vmem(r0+#4); v8.w = vrmpy(v1.b, v29.b); v16.w = vrmpy(v1.b, v27.b) }
{ v3 = vmem(r0+#5); r0 = add(r0, #1024); v5.w = vrmpy(v2.b, v28.b); v13.w = vrmpy(v2.b, v26.b) }
{ v0 = vmem(r0+#0); v9.w = vrmpy(v3.b, v29.b); v17.w = vrmpy(v3.b, v27.b) }
{ v1 = vmem(r0+#1); v7:6 = vdeal(v5, v4, r6) }
{ v2 = vmem(r0+#4); v4.w = vadd(v6.w, v7.w); v5.w = vrmpy(v0.b, v28.b); v14.w = vrmpy(v0.b, v26.b) }
{ v3 = vmem(r0+#5); r0 = add(r0, #1024); v7:6 = vdeal(v9, v8, r6) }
{ v8.w = vadd(v6.w, v7.w); v9.w = vrmpy(v1.b, v29.b); v15.w = vrmpy(v1.b, v27.b) }
{ v7:6 = vdeal(v13, v12, r6); v10.w = vrmpy(v2.b, v28.b); v13.w = vrmpy(v2.b, v26.b) }
{ v12.w = vadd(v6.w, v7.w); v11.w = vrmpy(v3.b, v29.b); v1:0 = vdeal(v17, v16, r6) }
{ v16.w = vadd(v0.w, v1.w); v17.w = vrmpy(v3.b, v27.b); v1:0 = vdeal(v10, v5, r6) }
{ v0.w = vadd(v0.w, v1.w); v3:2 = vdeal(v11, v9, r6) }
{ v2.w = vadd(v2.w, v3.w); v5:4 = vdeal(v0, v4, r6) }
{ v4.w = vadd(v4.w, v5.w); v9:8 = vdeal(v2, v8, r6) }
{ v8.w = vadd(v8.w, v9.w); v1:0 = vdeal(v13, v14, r6) }
{ v0.w = vadd(v0.w, v1.w); v5:4 = vdeal(v8, v4, r6) }
{ v4.w = vadd(v4.w, v5.w); v3:2 = vdeal(v17, v15, r6) }
{ v2.w = vadd(v2.w, v3.w); v5:4 = vdeal(v4, v4, r6) }
{ v4.w = vadd(v4.w, v5.w); v13:12 = vdeal(v0, v12, r6) }
{ v12.w = vadd(v12.w, v13.w); v5 = vror(v4, r15) }
{ v7:6 = vshuff(v5, v4, r7) }
{ v17:16 = vdeal(v2, v16, r6); \dst_t0 = v6 }
{ v16.w = vadd(v16.w, v17.w) }
{ v13:12 = vdeal(v16, v12, r6) }
{ v12.w = vadd(v12.w, v13.w) }
{ v13:12 = vdeal(v12, v12, r6) }
{ v12.w = vadd(v12.w, v13.w) }
{ v13 = vror(v12, r15) }
{ v3:2 = vshuff(v13, v12, r7) }
{ \dst_t1 = v2 }
.endm

/* Helper: load x_t inline vector v0 -> replicate 4-group d[0..3] (pass=0) or d[4..7] (pass=1)
 * into dst_d (* inv_sh in r22), and for is_w4=1 replicate 15*sum into dst_s!
 * Uses r3=#-16, r2=#-32, r4=#64 (wait: r4=#64 for valign, r5=#-64 for vshuff -64!). */
.macro Q4_K512_BUILD_XD_XS ptr_reg, is_w4, pass, dst_d, dst_s
{ v0 = vmem(\ptr_reg+#4) }             /* [dA(16B), dB(16B), sA(16B), sB(16B), pad(64B)] */
{ v1:0 = vshuff(v0, v0, r3) }          /* r3=-16 -> v0=[dA,dA,dB,dB, sA,sA,sB,sB] */
{ v3:2 = vshuff(v0, v0, r2) }          /* r2=-32 -> v2=[dA x4, dB x4], v3=[sA x4, sB x4] */
{ v5:4 = vshuff(v2, v2, r5); v0 = vsplat(r22) } /* r5=-64 -> v4=dA x8, v5=dB x8 */
.if \pass == 0
{ \dst_d\().qf32 = vmpy(v4.sf, v0.sf) }
.else
{ \dst_d\().qf32 = vmpy(v5.sf, v0.sf) }
.endif
{ \dst_d\().sf = \dst_d\().qf32 }
.if \is_w4
{ v7:6 = vshuff(v3, v3, r5); r10 = #15 }
{ v0 = vsplat(r10) }
.if \pass == 0
{ \dst_s\().w = vmpyie(v6.w, v0.uh) }
.else
{ \dst_s\().w = vmpyie(v7.w, v0.uh) }
.endif
.endif
.endm

/* Clean non-FTZ 16-row x 2-token scale+reduce (r2=-32, r3=-16, r4=#64, r5=-64, r6=-4, r7=-8). */
.macro Q4_K512_SCALE16_K2 is_w4, pass, out_t0, out_t1
.if \is_w4
    /* Build 15*sum_t1 in v1 from vmem(r9+#4) while adjusting t0 with v24 */
{ v0 = vmem(r9+#4); v20.w = vadd(v20.w, v20.w); v21.w = vadd(v21.w, v21.w) }
{ v1:0 = vshuff(v0, v0, r3); v20.w = vsub(v20.w, v24.w); v21.w = vsub(v21.w, v24.w) }
{ v5:4 = vshuff(v0, v0, r2); v22.w = vadd(v22.w, v22.w); v23.w = vadd(v23.w, v23.w) }
{ v7:6 = vshuff(v5, v5, r5); r10 = #15 }
{ v0 = vsplat(r10) }
.if \pass == 0
{ v0.w = vmpyie(v6.w, v0.uh) }
.else
{ v0.w = vmpyie(v7.w, v0.uh) }
.endif
{ v22.w = vsub(v22.w, v0.w); v23.w = vsub(v23.w, v0.w) }
.endif
    /* Decode 64 FP16 scales in v2 (rows 0..15) ONCE into v10 (r0..7) & v11 (r8..15)! */
{ v9:8.uw = vzxt(v2.uh); r10 = ##0x00008000 }
{ v11:10  = vshuff(v9, v8, r6); v12 = vsplat(r10); r11 = ##0x00007FFF }
{ v13 = vsplat(r11); r12 = ##0x00000400 }
{ v14 = vsplat(r12); r13 = ##0x0001C000 }
{ v15 = vsplat(r13); r10 = ##0x3F000000 }
{ v16 = vsplat(r10); r11 = ##0x4B400000 }
{ v17 = vsplat(r11); r10 = #16; r11 = #13 }
{ v0 = vand(v10, v12); v1 = vand(v10, v13); v3 = vand(v11, v12); v4 = vand(v11, v13) }
{ q0 = vcmp.gt(v14.w, v1.w); q1 = vcmp.gt(v14.w, v4.w); v0.w = vasl(v0.w, r10); v3.w = vasl(v3.w, r10) }
{ v5.w = vadd(v1.w, v15.w); v6.w = vadd(v4.w, v15.w); v7 = vor(v1, v16); v8 = vor(v4, v16) }
{ v5.w = vasl(v5.w, r11); v6.w = vasl(v6.w, r11); v20.w = vadd(v20.w, v17.w); v21.w = vadd(v21.w, v17.w) }
{ v7.qf32 = vsub(v7.sf, v16.sf); v8.qf32 = vsub(v8.sf, v16.sf); v22.w = vadd(v22.w, v17.w); v23.w = vadd(v23.w, v17.w) }
{ v7.sf = v7.qf32; v20.qf32 = vsub(v20.sf, v17.sf) }
{ v8.sf = v8.qf32; v10 = vmux(q0, v7, v5); v21.qf32 = vsub(v21.sf, v17.sf) }
{ v11 = vmux(q1, v8, v6); v10 = vor(v10, v0); v20.sf = v20.qf32; v22.qf32 = vsub(v22.sf, v17.sf) }
{ v11 = vor(v11, v3); v21.sf = v21.qf32; v23.qf32 = vsub(v23.sf, v17.sf) }
    /* Scale t0 (v20,v21 x v10,v11 x v30) AND t1 (v22,v23 x v10,v11 x v25) (1 vmpy.qf32 / pkt!) */
{ v22.sf = v22.qf32; v0.qf32 = vmpy(v10.sf, v30.sf) }
{ v23.sf = v23.qf32; v0.sf = v0.qf32; v1.qf32 = vmpy(v11.sf, v30.sf) }
{ v1.sf = v1.qf32; v20.qf32 = vmpy(v20.sf, v0.sf) }
{ v20.sf = v20.qf32; v21.qf32 = vmpy(v21.sf, v1.sf) }
{ v21.sf = v21.qf32; v0.qf32 = vmpy(v10.sf, v25.sf) }
{ v13:12 = vdeal(v21, v20, r6) }
{ v0.sf = v0.qf32; v1.qf32 = vmpy(v11.sf, v25.sf) }
{ \out_t0\().qf32 = vadd(v12.sf, v13.sf); v1.sf = v1.qf32; v22.qf32 = vmpy(v22.sf, v0.sf) }
{ \out_t0\().sf = \out_t0\().qf32; v22.sf = v22.qf32; v23.qf32 = vmpy(v23.sf, v1.sf) }
{ v23.sf = v23.qf32 }
{ v13:12 = vdeal(v23, v22, r6) }
{ \out_t1\().qf32 = vadd(v12.sf, v13.sf) }
{ \out_t1\().sf = \out_t1\().qf32 }
.endm

/* Process 16 rows (4 x 4 rows) into v20:v21 (t0) and v22:v23 (t1) */
.macro Q4_K512_16ROWS_K2 is_w4
.if \is_w4
    Q4_W4_4ROWS_K2_L1D v20, v22
    Q4_W4_4ROWS_K2_L1D v21, v23
.else
    Q4_Q8_4ROWS_K2_L1D v20, v22
    Q4_Q8_4ROWS_K2_L1D v21, v23
.endif
{ v20 = vror(v20, r4) }
{ v20 = valign(v21, v20, r4) }
{ v22 = vror(v22, r4) }
{ v22 = valign(v23, v22, r4) }
.if \is_w4
    Q4_W4_4ROWS_K2_L1D v21, v23
    Q4_W4_4ROWS_K2_L1D v4,  v2
.else
    Q4_Q8_4ROWS_K2_L1D v21, v23
    Q4_Q8_4ROWS_K2_L1D v4,  v2
.endif
{ v21 = vror(v21, r4) }
{ v21 = valign(v4, v21, r4) }
{ v23 = vror(v23, r4) }
{ v23 = valign(v2, v23, r4) }
.endm

/* Unified generator for zero-vextract W4_512 (is_w4=1) & Q8_512 (is_w4=0) M=1..6 L1D GEMV! */
.macro Q4_DEFINE_K512_32R_M_L1D fn_name, k1_tail_fn, is_w4, pfx
    .p2align 5
    .globl \fn_name
    .type  \fn_name, @function
\fn_name\():
{
    r12 = and(r3, #15)                 /* M */
}
{
    p0 = cmp.gtu(r12, #0)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#56)                    /* 48 B callee-saved + 8 B xds[2] for k1 tail */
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
    r16 = r0                           /* tile_q0 */
    r17 = r1                           /* sr0 */
    r18 = r2                           /* cur_x (l1d_slab, 640 B/row) */
    r19 = r5                           /* cur_y */
}
{
    r20 = r12                          /* rem M */
    r21 = lsr(r3, #4)                  /* y_stride_floats */
    r22 = r4                           /* inv_sh bits */
}
{
    r21 = asl(r21, #2)                 /* y_stride_bytes */
    r2  = #-32                         /* vshuff 32B (r0..7!) */
    r3  = #-16                         /* vshuff 16B (r0..7!) */
    r4  = #64                          /* valign 64B (r0..7!) */
}
{
    r5  = #-64                         /* vshuff 64B (r0..7!) */
    r6  = #-4                          /* vdeal/vshuff 4B (r0..7!) */
    r7  = #-8                          /* vdeal/vshuff 8B (r0..7!) */
    r14 = #4                           /* W4 shift */
}
{
    r15 = #32                          /* vror 32B */
    r10 = ##0x0F0F0F0F
}
{
    v31 = vsplat(r10)
}
.\pfx\()_k2_loop:
{
    p0 = cmp.gtu(r20, #1)              /* rem >= 2? */
    if (!p0.new) jump:nt .\pfx\()_k1_check
}
    /* ---- Pass A (cols 0..255, groups 0..3) for 2 tokens in lockstep ---- */
{
    r8 = r18                           /* x_t0 */
    r9 = add(r18, #640)                /* x_t1 */
    r0 = r16                           /* tile_q0 + 0 */
    r1 = r17                           /* sr0 */
}
{ v28 = vmem(r8+#0) }
{ v29 = vmem(r8+#1) }
{ v26 = vmem(r9+#0) }
{ v27 = vmem(r9+#1) }
    Q4_K512_BUILD_XD_XS r8, \is_w4, 0, v30, v24
    Q4_K512_BUILD_XD_XS r9, 0,      0, v25, v25
    /* Rows 0..15 Pass A */
    Q4_K512_16ROWS_K2 \is_w4
{ v0 = vmem(r1+#0) }
{ v1 = vmem(r1+#1) }
{ v3:2 = vdeal(v1, v0, r7) }           /* v2 = sr_lo[0..15] */
    Q4_K512_SCALE16_K2 \is_w4, 0, v18, v19
    /* Rows 16..31 Pass A */
    Q4_K512_16ROWS_K2 \is_w4
{ v0 = vmem(r1+#2) }
{ v1 = vmem(r1+#3) }
{ v3:2 = vdeal(v1, v0, r7) }           /* v2 = sr_lo[16..31] */
    Q4_K512_SCALE16_K2 \is_w4, 0, v20, v21
{ v13:12 = vdeal(v20, v18, r6); r24 = r19; r25 = add(r19, r21) }
{ v18.qf32 = vadd(v12.sf, v13.sf) }
{ v18.sf = v18.qf32 }
{ v13:12 = vdeal(v21, v19, r6) }
{ v19.qf32 = vadd(v12.sf, v13.sf); vmemu(r24+#0) = v18 }
{ v19.sf = v19.qf32 }
{ vmemu(r25+#0) = v19 }

    /* ---- Pass B (cols 256..511, groups 4..7) for 2 tokens in lockstep ---- */
.if \is_w4
{ r0 = add(r16, #128); r1 = r17 }
.else
{ r0 = add(r16, #256); r1 = r17 }
.endif
{ v28 = vmem(r8+#2) }
{ v29 = vmem(r8+#3) }
{ v26 = vmem(r9+#2) }
{ v27 = vmem(r9+#3) }
    Q4_K512_BUILD_XD_XS r8, \is_w4, 1, v30, v24
    Q4_K512_BUILD_XD_XS r9, 0,      1, v25, v25
    /* Rows 0..15 Pass B */
    Q4_K512_16ROWS_K2 \is_w4
{ v0 = vmem(r1+#0) }
{ v1 = vmem(r1+#1) }
{ v3:2 = vdeal(v1, v0, r7) }           /* v3 = sr_hi[0..15] */
{ v2 = v3 }
    Q4_K512_SCALE16_K2 \is_w4, 1, v18, v19
    /* Rows 16..31 Pass B */
    Q4_K512_16ROWS_K2 \is_w4
{ v0 = vmem(r1+#2) }
{ v1 = vmem(r1+#3) }
{ v3:2 = vdeal(v1, v0, r7) }           /* v3 = sr_hi[16..31] */
{ v2 = v3 }
    Q4_K512_SCALE16_K2 \is_w4, 1, v20, v21
{ v13:12 = vdeal(v20, v18, r6) }
{ v18.qf32 = vadd(v12.sf, v13.sf); v0 = vmemu(r24+#0) }
{ v18.sf = v18.qf32; v1 = vmemu(r25+#0) }
{ v13:12 = vdeal(v21, v19, r6) }
{ v19.qf32 = vadd(v12.sf, v13.sf); v0.qf32 = vadd(v0.sf, v18.sf) }
{ v19.sf = v19.qf32; v0.sf = v0.qf32 }
{ v1.qf32 = vadd(v1.sf, v19.sf); vmemu(r24+#0) = v0 }
{ v1.sf = v1.qf32 }
{
    vmemu(r25+#0) = v1
    r18 = add(r18, #1280)              /* cur_x += 2 * 640 */
    r20 = add(r20, #-2)
}
{
    r10 = asl(r21, #1)                 /* 2 * y_stride_b */
}
{
    r19 = add(r19, r10)
    jump .\pfx\()_k2_loop
}

.\pfx\()_k1_check:
{
    p0 = cmp.gtu(r20, #0)
    if (!p0.new) jump:nt .\pfx\()_done
}
    /* Single remaining token (M=1, 3, or 5) -> call existing single-token k512_32rows! */
{
    r0 = r16
    r1 = r17
    r2 = r18
    r4 = r22
}
.if \is_w4
{
    r8 = add(r18, #512)                /* xd */
    r9 = add(r18, #544)                /* xsum */
    r3 = add(r29, #48)                 /* &xds[0] */
    r5 = r19
}
{
    memw(r29+#48) = r8
    memw(r29+#52) = r9
}
{
    call \k1_tail_fn
}
.else
{
    r3 = add(r18, #512)                /* xd */
    r5 = r19
}
{
    call \k1_tail_fn
}
.endif

.\pfx\()_done:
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
    .size \fn_name, .-\fn_name
.endm

Q4_DEFINE_K512_32R_M_L1D q4_hvx_gemv_t32_w4_k512_32rows_m_l1d_v81, q4_hvx_gemv_t32_w4_k512_32rows_v81, 1, Lw4_512m
Q4_DEFINE_K512_32R_M_L1D q4_hvx_gemv_t32_q8_k512_32rows_m_l1d_v81, q4_hvx_gemv_t32_q8_k512_32rows_v81, 0, Lq8_512m
