/* SPDX-License-Identifier: Apache-2.0 */
/*
 * engram_neon.S - AArch64 NEON helpers for 0-RAM BF16 Engram/Embedding
 *                 conversion and fast 248K-vocab FP32 argmax.
 *
 * Targets ARMv8.4-A+ (Android NDK r29 aarch64-linux-android35-clang).
 * Zero stack spills, leaf functions only.
 */
#if defined(__aarch64__)

    .text
    .align 4

/*
 * void q4_bf16_to_fp32(const uint16_t *src [x0], float *dst [x1], size_t n [x2])
 * Unrolled 16 BF16 elements (32B load -> 64B store) via exact shll/shll2 #16.
 */
    .global q4_bf16_to_fp32
    .type   q4_bf16_to_fp32, %function
q4_bf16_to_fp32:
    cbz     x2, .Lbf32_done
    cmp     x2, #16
    b.lo    .Lbf32_tail4
.Lbf32_loop16:
    ldp     q0, q1, [x0], #32
    shll    v2.4s,  v0.4h, #16
    shll2   v3.4s,  v0.8h, #16
    shll    v4.4s,  v1.4h, #16
    shll2   v5.4s,  v1.8h, #16
    stp     q2, q3, [x1], #32
    stp     q4, q5, [x1], #32
    sub     x2, x2, #16
    cmp     x2, #16
    b.hs    .Lbf32_loop16

.Lbf32_tail4:
    cmp     x2, #4
    b.lo    .Lbf32_tail1
.Lbf32_loop4:
    ldr     d0, [x0], #8
    shll    v2.4s, v0.4h, #16
    str     q2, [x1], #16
    sub     x2, x2, #4
    cmp     x2, #4
    b.hs    .Lbf32_loop4

.Lbf32_tail1:
    cbz     x2, .Lbf32_done
.Lbf32_loop1:
    ldrh    w3, [x0], #2
    lsl     w3, w3, #16
    str     w3, [x1], #4
    subs    x2, x2, #1
    b.ne    .Lbf32_loop1
.Lbf32_done:
    ret
    .size   q4_bf16_to_fp32, .-q4_bf16_to_fp32

/*
 * void q4_bf16_to_fp16(const uint16_t *src [x0], uint16_t *dst [x1], size_t n [x2])
 * Uses exact IEEE-754 hardware fcvtn/fcvtn2 (BF16 -> FP32 -> FP16).
 */
    .global q4_bf16_to_fp16
    .type   q4_bf16_to_fp16, %function
q4_bf16_to_fp16:
    cbz     x2, .Lbf16_done
    cmp     x2, #8
    b.lo    .Lbf16_tail1
.Lbf16_loop8:
    ldr     q0, [x0], #16
    shll    v2.4s,  v0.4h, #16
    shll2   v3.4s,  v0.8h, #16
    fcvtn   v4.4h,  v2.4s
    fcvtn2  v4.8h,  v3.4s
    str     q4, [x1], #16
    sub     x2, x2, #8
    cmp     x2, #8
    b.hs    .Lbf16_loop8

.Lbf16_tail1:
    cbz     x2, .Lbf16_done
.Lbf16_loop1:
    ldrh    w3, [x0], #2
    lsl     w3, w3, #16
    fmov    s0, w3
    fcvt    h0, s0
    str     h0, [x1], #2
    subs    x2, x2, #1
    b.ne    .Lbf16_loop1
.Lbf16_done:
    ret
    .size   q4_bf16_to_fp16, .-q4_bf16_to_fp16

/*
 * int32_t q4_fp32_argmax_simd(const float *src [x0], size_t n [x1])
 * Exact lowest-index tie-breaking argmax over vocab logits.
 */
    .global q4_fp32_argmax_simd
    .type   q4_fp32_argmax_simd, %function
q4_fp32_argmax_simd:
    cbz     x1, .Larg_zero
    mov     x3, #0                  /* current index */
    mov     w5, #0xFF800000         /* -INFINITY (NaN-safe init) */
    fmov    s0, w5                  /* best_val = -inf */
    mov     w4, #0                  /* best_idx = 0 */

    cmp     x1, #16
    b.lo    .Larg_scalar

    sub     x5, x1, #15             /* limit for 16-wide step */
.Larg_loop16:
    ldp     q1, q2, [x0]
    ldp     q3, q4, [x0, #32]
    fmaxnm  v5.4s, v1.4s, v2.4s
    fmaxnm  v6.4s, v3.4s, v4.4s
    fmaxnm  v5.4s, v5.4s, v6.4s
    fmaxnmv s7, v5.4s
    fcmp    s7, s0
    b.le    .Larg_next16

    /* Rare path: new maximum inside this 16-element chunk; scan exact lowest id */
    mov     x6, #0
.Larg_scan16:
    ldr     s8, [x0, x6, lsl #2]
    fcmp    s8, s0
    b.le    .Larg_scan16_n
    fmov    s0, s8
    add     x7, x3, x6
    mov     w4, w7
.Larg_scan16_n:
    add     x6, x6, #1
    cmp     x6, #16
    b.lo    .Larg_scan16

.Larg_next16:
    add     x0, x0, #64
    add     x3, x3, #16
    cmp     x3, x5
    b.lo    .Larg_loop16

.Larg_scalar:
    cmp     x3, x1
    b.hs    .Larg_ret
.Larg_sloop:
    ldr     s8, [x0], #4
    fcmp    s8, s0
    b.le    .Larg_snext
    fmov    s0, s8
    mov     w4, w3
.Larg_snext:
    add     x3, x3, #1
    cmp     x3, x1
    b.lo    .Larg_sloop

.Larg_ret:
    mov     w0, w4
    ret
.Larg_zero:
    mov     w0, #0
    ret
    .size   q4_fp32_argmax_simd, .-q4_fp32_argmax_simd

/*
 * void q4_engram_i8_row_to_fp32_neon(const int8_t *q128 [x0],
 *                                    uint16_t scale_f16 [w1],
 *                                    float *dst_f32 [x2])
 * Exact dequant of 128 int8 lanes * IEEE FP16 scale -> 128 FP32 floats (512 B).
 * Uses hardware fcvt s0, h0 (exact non-FTZ subnormal support) + 32-elem/iter
 * unrolled dual-ldp sxtl -> scvtf -> fmul schedule.
 * Leaf function, caller-saved regs only (v0-v2, v4-v7, v16-v23), 0 stack spills.
 */
    .global q4_engram_i8_row_to_fp32_neon
    .type   q4_engram_i8_row_to_fp32_neon, %function
q4_engram_i8_row_to_fp32_neon:
    fmov    h0, w1                    /* exact 16-bit FP16 bits -> h0 */
    fcvt    s0, h0                    /* exact IEEE FP16 -> FP32 (handles subnormals!) */
    dup     v0.4s, v0.s[0]            /* broadcast scale to 4x FP32 lanes */
    mov     w3, #4                    /* 4 iters x 32 int8 = 128 elems */
.Le8_loop32:
    ldp     q1, q2, [x0], #32         /* 32 signed int8 (128B-aligned!) */
    sxtl    v4.8h,  v1.8b
    sxtl2   v5.8h,  v1.16b
    sxtl    v6.8h,  v2.8b
    sxtl2   v7.8h,  v2.16b
    /* First 16 elems -> 4 x FP32 vectors */
    sxtl    v16.4s, v4.4h
    sxtl2   v17.4s, v4.8h
    sxtl    v18.4s, v5.4h
    sxtl2   v19.4s, v5.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmul    v16.4s, v16.4s, v0.4s
    fmul    v17.4s, v17.4s, v0.4s
    fmul    v18.4s, v18.4s, v0.4s
    fmul    v19.4s, v19.4s, v0.4s
    stp     q16, q17, [x2], #32
    stp     q18, q19, [x2], #32
    /* Next 16 elems -> 4 x FP32 vectors */
    sxtl    v20.4s, v6.4h
    sxtl2   v21.4s, v6.8h
    sxtl    v22.4s, v7.4h
    sxtl2   v23.4s, v7.8h
    scvtf   v20.4s, v20.4s
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    fmul    v20.4s, v20.4s, v0.4s
    fmul    v21.4s, v21.4s, v0.4s
    fmul    v22.4s, v22.4s, v0.4s
    fmul    v23.4s, v23.4s, v0.4s
    stp     q20, q21, [x2], #32
    stp     q22, q23, [x2], #32
    subs    w3, w3, #1
    b.ne    .Le8_loop32
    ret
    .size   q4_engram_i8_row_to_fp32_neon, .-q4_engram_i8_row_to_fp32_neon

/*
 * void q4_engram_q4_lloyd_row_to_fp32_neon(const uint8_t *q64 [x0],
 *                                          uint16_t scale_f16 [w1],
 *                                          const float *lut16 [x2],
 *                                          float *dst_f32 [x3])
 * Exact 0-ULP dequant of 128 4-bit Lloyd-Max nibbles (64 B: lo=even, hi=odd)
 * via pre-scaled 16-entry FP32 LUT in v24..v27 + 4-register hardware tbl.
 * ZERO fmul inside loop, ZERO stack spills, ZERO callee-saved regs clobbered
 * (uses strictly x0-x5 and v0-v5, v16-v19, v22-v31; leaf function only).
 */
    .global q4_engram_q4_lloyd_row_to_fp32_neon
    .type   q4_engram_q4_lloyd_row_to_fp32_neon, %function
q4_engram_q4_lloyd_row_to_fp32_neon:
    fmov    h0, w1                    /* exact 16-bit FP16 bits -> h0 */
    fcvt    s0, h0                    /* exact IEEE FP16 -> FP32 (non-FTZ subnormal safe) */
    dup     v0.4s, v0.s[0]            /* v0 = {scale, scale, scale, scale} */
    ldp     q24, q25, [x2]            /* lut16[0..7] */
    ldp     q26, q27, [x2, #32]       /* lut16[8..15] */
    fmul    v24.4s, v24.4s, v0.4s     /* pre-scale LUT[0..3] ONCE */
    fmul    v25.4s, v25.4s, v0.4s     /* pre-scale LUT[4..7] ONCE */
    fmul    v26.4s, v26.4s, v0.4s     /* pre-scale LUT[8..11] ONCE */
    fmul    v27.4s, v27.4s, v0.4s     /* pre-scale LUT[12..15] ONCE */

    /* Build pure-immediate NEON masks (0 .rodata loads, 0 relocations):
     *   v28 = 0x0F x 16
     *   v29 = {0,1,2,3} x 4 (little-endian 0x03020100 per lane)
     *   v30 = {0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3}
     *   v31 = v30 + 4, v22 = v31 + 4, v23 = v22 + 4 */
    movi    v28.16b, #0x0f
    mov     w5, #0x0100
    movk    w5, #0x0302, lsl #16
    dup     v29.4s, w5
    mov     w5, wzr
    mov     v30.s[0], w5
    mov     w5, #0x0101
    movk    w5, #0x0101, lsl #16
    mov     v30.s[1], w5
    mov     w5, #0x0202
    movk    w5, #0x0202, lsl #16
    mov     v30.s[2], w5
    mov     w5, #0x0303
    movk    w5, #0x0303, lsl #16
    mov     v30.s[3], w5
    movi    v0.16b, #4
    add     v31.16b, v30.16b, v0.16b
    add     v22.16b, v31.16b, v0.16b
    add     v23.16b, v22.16b, v0.16b

    mov     w4, #4                    /* 4 iters x 16 B (32 nibbles) = 64 B (128 floats) */
.Le4_loop32:
    ldr     q1, [x0], #16             /* 16 packed bytes = 32 4-bit nibbles */
    and     v2.16b, v1.16b, v28.16b   /* 16 lo nibbles (even dims) */
    ushr    v3.16b, v1.16b, #4        /* 16 hi nibbles (odd dims) */
    shl     v2.16b, v2.16b, #2        /* byte offsets 4 * lo_nibble */
    shl     v3.16b, v3.16b, #2        /* byte offsets 4 * hi_nibble */
    zip1    v4.16b, v2.16b, v3.16b    /* first 16 floats: [4*lo0, 4*hi0, ..., 4*lo7, 4*hi7] */
    zip2    v5.16b, v2.16b, v3.16b    /* next  16 floats: [4*lo8, 4*hi8, ..., 4*lo15, 4*hi15] */

    /* First 16 floats -> 4 x 4-reg tbl -> 2 x stp (64 B) */
    tbl     v16.16b, {v4.16b}, v30.16b
    tbl     v17.16b, {v4.16b}, v31.16b
    tbl     v18.16b, {v4.16b}, v22.16b
    tbl     v19.16b, {v4.16b}, v23.16b
    orr     v16.16b, v16.16b, v29.16b
    orr     v17.16b, v17.16b, v29.16b
    orr     v18.16b, v18.16b, v29.16b
    orr     v19.16b, v19.16b, v29.16b
    tbl     v16.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v16.16b
    tbl     v17.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v17.16b
    tbl     v18.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v18.16b
    tbl     v19.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v19.16b
    stp     q16, q17, [x3], #32
    stp     q18, q19, [x3], #32

    /* Next 16 floats -> 4 x 4-reg tbl -> 2 x stp (64 B) */
    tbl     v16.16b, {v5.16b}, v30.16b
    tbl     v17.16b, {v5.16b}, v31.16b
    tbl     v18.16b, {v5.16b}, v22.16b
    tbl     v19.16b, {v5.16b}, v23.16b
    orr     v16.16b, v16.16b, v29.16b
    orr     v17.16b, v17.16b, v29.16b
    orr     v18.16b, v18.16b, v29.16b
    orr     v19.16b, v19.16b, v29.16b
    tbl     v16.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v16.16b
    tbl     v17.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v17.16b
    tbl     v18.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v18.16b
    tbl     v19.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v19.16b
    stp     q16, q17, [x3], #32
    stp     q18, q19, [x3], #32

    subs    w4, w4, #1
    b.ne    .Le4_loop32
    ret
    .size   q4_engram_q4_lloyd_row_to_fp32_neon, .-q4_engram_q4_lloyd_row_to_fp32_neon

    .section .note.GNU-stack,"",%progbits
#endif
