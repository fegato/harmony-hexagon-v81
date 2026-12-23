/* SPDX-License-Identifier: Apache-2.0
 *
 * arm64_img_neon.S — Hand-Scheduled ARM64 NEON/FP16 Assembly for Harmony Image Engine
 *
 * Targets ARMv8.2-A+FP16+DOTPROD (Android NDK r29 aarch64-linux-android35-clang).
 * All 8 exported routines are strict AAPCS64 leaf functions:
 *   - ZERO stack spills, ZERO callee-saved clobbers (x18..x30 & v8..v15 untouched!)
 *   - ZERO .rodata relocations (100% PIE / PIC / 16KB PT_LOAD safe)
 *   - Portable C11 fallbacks live in q4_img_math.c / q4_img_vae.c for non-aarch64 hosts.
 *
 * Exports:
 *   1. q4_arm64_wan_rmsnorm_chw_f32     — 16px-tiled WanRMS_norm (frsqrte + 2x NR)
 *   2. q4_arm64_silu_f32                — 8-wide Cody-Waite deg-6 NEON SiLU (< 1.3e-6 err)
 *   3. q4_arm64_im2col_3x3_f32          — 4px interior 3x3 im2col (3 stores/px)
 *   4. q4_arm64_im2col_3x3_f32_to_bf16  — 4px interior 3x3 im2col w/ RNE FP32->BF16
 *   5. q4_arm64_scatter_add_f32         — 4x4 NEON register-transposed CHW scatter+add
 *   6. q4_arm64_dequant_w4g64_dot_f32   — Direct HVX_W4_G64 nibble unpack + FP32 dot
 *   7. q4_arm64_fp8_e4m3_unpack_f32     — 16-wide 0-ULP bit-exact FP8_E4M3FN -> FP32
 *   8. q4_arm64_bf16_matvec_f32         — 4-row-unrolled 8-wide BF16 matvec (0-ULP shll)
 *   9. q4_img_sha256_blocks_arm64       — ARMv8-A +crypto hardware SHA-256 block compression
 */
#if defined(__aarch64__)

    .text
    .align 4

/* =========================================================================
 * 1. void q4_arm64_wan_rmsnorm_chw_f32(
 *        const float *x [x0], const float *gamma [x1], float *y [x2],
 *        uint32_t C [w3], size_t sp [x4], size_t p_begin [x5], size_t p_end [x6])
 *
 * Exact AutoencoderKLQwenImage WanRMS_norm:
 *   y[c, p] = x[c, p] * (sqrt(C) / max(sqrt(sum_c x[c, p]^2), 1e-12)) * gamma[c]
 * Cache-tiled in 16-pixel (64B cache-line) horizontal strips (c outer, pixel inner)
 * to eliminate power-of-2 L1D set aliasing at 256x256 and 512x512.
 * ========================================================================= */
    .global q4_arm64_wan_rmsnorm_chw_f32
    .type   q4_arm64_wan_rmsnorm_chw_f32, %function
q4_arm64_wan_rmsnorm_chw_f32:
    cbz     w3, .Lrms_done
    cmp     x5, x6
    b.hs    .Lrms_done

    lsl     x7, x4, #2                  /* x7  = sp * sizeof(float) */
    ucvtf   s28, w3
    fsqrt   s28, s28
    dup     v28.4s, v28.s[0]            /* v28 = sqrt((float)C) */

    mov     w15, #0xBE15
    movk    w15, #0x179A, lsl #16       /* 1.0e-24f -> sqrt = 1.0e-12f */
    dup     v29.4s, w15

    sub     x12, x6, x5                 /* x12 = remaining pixels */
    add     x13, x0, x5, lsl #2         /* x13 = &x[0 * sp + p] */
    add     x14, x2, x5, lsl #2         /* x14 = &y[0 * sp + p] */

    cmp     x12, #16
    b.lo    .Lrms_loop4_chk

.Lrms16_outer:
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    mov     x8, x13
    mov     w11, w3
.Lrms16_p1:
    ldp     q0, q1, [x8]
    ldp     q2, q3, [x8, #32]
    add     x8, x8, x7
    fmla    v16.4s, v0.4s, v0.4s
    fmla    v17.4s, v1.4s, v1.4s
    fmla    v18.4s, v2.4s, v2.4s
    fmla    v19.4s, v3.4s, v3.4s
    subs    w11, w11, #1
    b.ne    .Lrms16_p1

    /* Clamp sum_sq >= 1e-24 and compute 1/sqrt(sum_sq) via frsqrte + 2x NR */
    fmaxnm  v16.4s, v16.4s, v29.4s
    fmaxnm  v17.4s, v17.4s, v29.4s
    fmaxnm  v18.4s, v18.4s, v29.4s
    fmaxnm  v19.4s, v19.4s, v29.4s

    frsqrte v24.4s, v16.4s
    frsqrte v25.4s, v17.4s
    frsqrte v26.4s, v18.4s
    frsqrte v27.4s, v19.4s

    /* NR iteration 1 */
    fmul    v20.4s, v16.4s, v24.4s
    fmul    v21.4s, v17.4s, v25.4s
    fmul    v22.4s, v18.4s, v26.4s
    fmul    v23.4s, v19.4s, v27.4s
    frsqrts v20.4s, v20.4s, v24.4s
    frsqrts v21.4s, v21.4s, v25.4s
    frsqrts v22.4s, v22.4s, v26.4s
    frsqrts v23.4s, v23.4s, v27.4s
    fmul    v24.4s, v24.4s, v20.4s
    fmul    v25.4s, v25.4s, v21.4s
    fmul    v26.4s, v26.4s, v22.4s
    fmul    v27.4s, v27.4s, v23.4s

    /* NR iteration 2 (full 24-bit FP32 precision) */
    fmul    v20.4s, v16.4s, v24.4s
    fmul    v21.4s, v17.4s, v25.4s
    fmul    v22.4s, v18.4s, v26.4s
    fmul    v23.4s, v19.4s, v27.4s
    frsqrts v20.4s, v20.4s, v24.4s
    frsqrts v21.4s, v21.4s, v25.4s
    frsqrts v22.4s, v22.4s, v26.4s
    frsqrts v23.4s, v23.4s, v27.4s
    fmul    v24.4s, v24.4s, v20.4s
    fmul    v25.4s, v25.4s, v21.4s
    fmul    v26.4s, v26.4s, v22.4s
    fmul    v27.4s, v27.4s, v23.4s

    fmul    v16.4s, v24.4s, v28.4s      /* sc[0..3] */
    fmul    v17.4s, v25.4s, v28.4s      /* sc[4..7] */
    fmul    v18.4s, v26.4s, v28.4s      /* sc[8..11] */
    fmul    v19.4s, v27.4s, v28.4s      /* sc[12..15] */

    mov     x8, x13
    mov     x9, x14
    mov     x10, x1
    mov     w11, w3
.Lrms16_p2:
    ld1r    {v4.4s}, [x10], #4          /* gamma[c] broadcast */
    ldp     q0, q1, [x8]
    ldp     q2, q3, [x8, #32]
    add     x8, x8, x7
    fmul    v20.4s, v16.4s, v4.4s
    fmul    v21.4s, v17.4s, v4.4s
    fmul    v22.4s, v18.4s, v4.4s
    fmul    v23.4s, v19.4s, v4.4s
    fmul    v0.4s, v0.4s, v20.4s
    fmul    v1.4s, v1.4s, v21.4s
    fmul    v2.4s, v2.4s, v22.4s
    fmul    v3.4s, v3.4s, v23.4s
    stp     q0, q1, [x9]
    stp     q2, q3, [x9, #32]
    add     x9, x9, x7
    subs    w11, w11, #1
    b.ne    .Lrms16_p2

    add     x13, x13, #64
    add     x14, x14, #64
    sub     x12, x12, #16
    cmp     x12, #16
    b.hs    .Lrms16_outer

.Lrms_loop4_chk:
    cmp     x12, #4
    b.lo    .Lrms_loop1_chk
.Lrms4_outer:
    movi    v16.4s, #0
    mov     x8, x13
    mov     w11, w3
.Lrms4_p1:
    ldr     q0, [x8]
    add     x8, x8, x7
    fmla    v16.4s, v0.4s, v0.4s
    subs    w11, w11, #1
    b.ne    .Lrms4_p1

    fmaxnm  v16.4s, v16.4s, v29.4s
    frsqrte v24.4s, v16.4s
    fmul    v20.4s, v16.4s, v24.4s
    frsqrts v20.4s, v20.4s, v24.4s
    fmul    v24.4s, v24.4s, v20.4s
    fmul    v20.4s, v16.4s, v24.4s
    frsqrts v20.4s, v20.4s, v24.4s
    fmul    v24.4s, v24.4s, v20.4s
    fmul    v16.4s, v24.4s, v28.4s

    mov     x8, x13
    mov     x9, x14
    mov     x10, x1
    mov     w11, w3
.Lrms4_p2:
    ld1r    {v4.4s}, [x10], #4
    ldr     q0, [x8]
    add     x8, x8, x7
    fmul    v20.4s, v16.4s, v4.4s
    fmul    v0.4s, v0.4s, v20.4s
    str     q0, [x9]
    add     x9, x9, x7
    subs    w11, w11, #1
    b.ne    .Lrms4_p2

    add     x13, x13, #16
    add     x14, x14, #16
    sub     x12, x12, #4
    cmp     x12, #4
    b.hs    .Lrms4_outer

.Lrms_loop1_chk:
    cbz     x12, .Lrms_done
.Lrms1_outer:
    movi    v16.2s, #0
    mov     x8, x13
    mov     w11, w3
.Lrms1_p1:
    ldr     s0, [x8]
    add     x8, x8, x7
    fmadd   s16, s0, s0, s16
    subs    w11, w11, #1
    b.ne    .Lrms1_p1

    fmaxnm  s16, s16, s29
    fsqrt   s16, s16
    fdiv    s16, s28, s16

    mov     x8, x13
    mov     x9, x14
    mov     x10, x1
    mov     w11, w3
.Lrms1_p2:
    ldr     s4, [x10], #4
    ldr     s0, [x8]
    add     x8, x8, x7
    fmul    s20, s16, s4
    fmul    s0, s0, s20
    str     s0, [x9]
    add     x9, x9, x7
    subs    w11, w11, #1
    b.ne    .Lrms1_p2

    add     x13, x13, #4
    add     x14, x14, #4
    subs    x12, x12, #1
    b.ne    .Lrms1_outer

.Lrms_done:
    ret
    .size   q4_arm64_wan_rmsnorm_chw_f32, .-q4_arm64_wan_rmsnorm_chw_f32

/* =========================================================================
 * 2. void q4_arm64_silu_f32(float *x [x0], size_t n [x1])
 *
 * Vectorized x / (1 + exp(-x)) via Cody-Waite range reduction + degree-6
 * Horner polynomial on |r| <= ln(2)/2 (max_abs_err = 1.27e-6, max_rel = 1.16e-7).
 * Unrolled 8 floats/iter with ZERO .rodata loads and ZERO stack spills.
 * ========================================================================= */
    .global q4_arm64_silu_f32
    .type   q4_arm64_silu_f32, %function
q4_arm64_silu_f32:
    cbz     x1, .Lsilu_done

    /* Materialize exact IEEE-754 constants into v20..v31 */
    mov     w2, #0x999A
    movk    w2, #0x42AE, lsl #16        /* +87.3f */
    dup     v20.4s, w2
    mov     w2, #0x999A
    movk    w2, #0xC2AE, lsl #16        /* -87.3f */
    dup     v21.4s, w2
    mov     w2, #0xAA3B
    movk    w2, #0x3FB8, lsl #16        /* log2(e) = 1.44269504f */
    dup     v22.4s, w2
    mov     w2, #0x7200
    movk    w2, #0x3F31, lsl #16        /* ln2_hi  = 0.69314575f */
    dup     v23.4s, w2
    mov     w2, #0xBE8E
    movk    w2, #0x35BF, lsl #16        /* ln2_lo  = 1.42860677e-6f */
    dup     v24.4s, w2
    mov     w2, #0x0B61
    movk    w2, #0x3AB6, lsl #16        /* c6 = 1/720 */
    dup     v25.4s, w2
    mov     w2, #0x8889
    movk    w2, #0x3C08, lsl #16        /* c5 = 1/120 */
    dup     v26.4s, w2
    mov     w2, #0xAAAB
    movk    w2, #0x3D2A, lsl #16        /* c4 = 1/24 */
    dup     v27.4s, w2
    mov     w2, #0xAAAB
    movk    w2, #0x3E2A, lsl #16        /* c3 = 1/6 */
    dup     v28.4s, w2
    fmov    v29.4s, #0.5                /* c2 = 1/2 */
    fmov    v30.4s, #1.0                /* 1.0f */
    movi    v31.4s, #0x7f               /* FP32 exponent bias = 127 */

    cmp     x1, #8
    b.lo    .Lsilu_loop4_chk

.Lsilu_loop8:
    ldp     q0, q1, [x0]
    fneg    v2.4s, v0.4s
    fneg    v3.4s, v1.4s
    fmaxnm  v2.4s, v2.4s, v21.4s
    fmaxnm  v3.4s, v3.4s, v21.4s
    fminnm  v2.4s, v2.4s, v20.4s
    fminnm  v3.4s, v3.4s, v20.4s

    fmul    v4.4s, v2.4s, v22.4s
    fmul    v5.4s, v3.4s, v22.4s
    frintn  v4.4s, v4.4s
    frintn  v5.4s, v5.4s

    fmls    v2.4s, v4.4s, v23.4s
    fmls    v3.4s, v5.4s, v23.4s
    fmls    v2.4s, v4.4s, v24.4s
    fmls    v3.4s, v5.4s, v24.4s

    fcvtzs  v4.4s, v4.4s
    fcvtzs  v5.4s, v5.4s
    add     v4.4s, v4.4s, v31.4s
    add     v5.4s, v5.4s, v31.4s
    shl     v4.4s, v4.4s, #23
    shl     v5.4s, v5.4s, #23

    mov     v6.16b,  v26.16b
    mov     v7.16b,  v26.16b
    fmla    v6.4s,   v25.4s, v2.4s
    fmla    v7.4s,   v25.4s, v3.4s

    mov     v16.16b, v27.16b
    mov     v17.16b, v27.16b
    fmla    v16.4s,  v6.4s,  v2.4s
    fmla    v17.4s,  v7.4s,  v3.4s

    mov     v6.16b,  v28.16b
    mov     v7.16b,  v28.16b
    fmla    v6.4s,   v16.4s, v2.4s
    fmla    v7.4s,   v17.4s, v3.4s

    mov     v16.16b, v29.16b
    mov     v17.16b, v29.16b
    fmla    v16.4s,  v6.4s,  v2.4s
    fmla    v17.4s,  v7.4s,  v3.4s

    mov     v6.16b,  v30.16b
    mov     v7.16b,  v30.16b
    fmla    v6.4s,   v16.4s, v2.4s
    fmla    v7.4s,   v17.4s, v3.4s

    mov     v16.16b, v30.16b
    mov     v17.16b, v30.16b
    fmla    v16.4s,  v6.4s,  v2.4s
    fmla    v17.4s,  v7.4s,  v3.4s

    fmul    v16.4s,  v16.4s, v4.4s
    fmul    v17.4s,  v17.4s, v5.4s
    fadd    v16.4s,  v16.4s, v30.4s
    fadd    v17.4s,  v17.4s, v30.4s
    fdiv    v0.4s,   v0.4s,  v16.4s
    fdiv    v1.4s,   v1.4s,  v17.4s
    stp     q0, q1, [x0], #32

    sub     x1, x1, #8
    cmp     x1, #8
    b.hs    .Lsilu_loop8

.Lsilu_loop4_chk:
    cmp     x1, #4
    b.lo    .Lsilu_tail1_chk
.Lsilu_loop4:
    ldr     q0, [x0]
    fneg    v2.4s, v0.4s
    fmaxnm  v2.4s, v2.4s, v21.4s
    fminnm  v2.4s, v2.4s, v20.4s
    fmul    v4.4s, v2.4s, v22.4s
    frintn  v4.4s, v4.4s
    fmls    v2.4s, v4.4s, v23.4s
    fmls    v2.4s, v4.4s, v24.4s
    fcvtzs  v4.4s, v4.4s
    add     v4.4s, v4.4s, v31.4s
    shl     v4.4s, v4.4s, #23
    mov     v6.16b,  v26.16b
    fmla    v6.4s,   v25.4s, v2.4s
    mov     v16.16b, v27.16b
    fmla    v16.4s,  v6.4s,  v2.4s
    mov     v6.16b,  v28.16b
    fmla    v6.4s,   v16.4s, v2.4s
    mov     v16.16b, v29.16b
    fmla    v16.4s,  v6.4s,  v2.4s
    mov     v6.16b,  v30.16b
    fmla    v6.4s,   v16.4s, v2.4s
    mov     v16.16b, v30.16b
    fmla    v16.4s,  v6.4s,  v2.4s
    fmul    v16.4s,  v16.4s, v4.4s
    fadd    v16.4s,  v16.4s, v30.4s
    fdiv    v0.4s,   v0.4s,  v16.4s
    str     q0, [x0], #16
    sub     x1, x1, #4
    cmp     x1, #4
    b.hs    .Lsilu_loop4

.Lsilu_tail1_chk:
    cbz     x1, .Lsilu_done
.Lsilu_tail1:
    ld1r    {v0.4s}, [x0]
    fneg    v2.4s, v0.4s
    fmaxnm  v2.4s, v2.4s, v21.4s
    fminnm  v2.4s, v2.4s, v20.4s
    fmul    v4.4s, v2.4s, v22.4s
    frintn  v4.4s, v4.4s
    fmls    v2.4s, v4.4s, v23.4s
    fmls    v2.4s, v4.4s, v24.4s
    fcvtzs  v4.4s, v4.4s
    add     v4.4s, v4.4s, v31.4s
    shl     v4.4s, v4.4s, #23
    mov     v6.16b,  v26.16b
    fmla    v6.4s,   v25.4s, v2.4s
    mov     v16.16b, v27.16b
    fmla    v16.4s,  v6.4s,  v2.4s
    mov     v6.16b,  v28.16b
    fmla    v6.4s,   v16.4s, v2.4s
    mov     v16.16b, v29.16b
    fmla    v16.4s,  v6.4s,  v2.4s
    mov     v6.16b,  v30.16b
    fmla    v6.4s,   v16.4s, v2.4s
    mov     v16.16b, v30.16b
    fmla    v16.4s,  v6.4s,  v2.4s
    fmul    v16.4s,  v16.4s, v4.4s
    fadd    v16.4s,  v16.4s, v30.4s
    fdiv    v0.4s,   v0.4s,  v16.4s
    str     s0, [x0], #4
    subs    x1, x1, #1
    b.ne    .Lsilu_tail1

.Lsilu_done:
    ret
    .size   q4_arm64_silu_f32, .-q4_arm64_silu_f32

/* =========================================================================
 * 3. void q4_arm64_im2col_3x3_f32(
 *        const float *r0 [x0], const float *r1 [x1], const float *r2 [x2],
 *        float *dst [x3], size_t dst_stride_floats [x4], uint32_t count [w5])
 *
 * Interior 3x3 im2col: reads r0/r1/r2[-1..count], writes 9 floats/px to dst
 * with stride dst_stride_floats. 4-pixel unrolled NEON ext+ins -> 3 stores/px!
 * ========================================================================= */
.macro STORE_IM2COL_9F32 vA, vB, vC, dstreg
    mov     v16.16b, \vA\().16b
    ins     v16.s[3], \vB\().s[0]       /* [A0, A1, A2, B0] */
    ext     v17.16b, \vB\().16b, \vB\().16b, #4
    ins     v17.d[1], \vC\().d[0]       /* [B1, B2, C0, C1] */
    mov     s18, \vC\().s[2]            /* C2 */
    stp     q16, q17, [\dstreg]
    str     s18, [\dstreg, #32]
.endm

    .global q4_arm64_im2col_3x3_f32
    .type   q4_arm64_im2col_3x3_f32, %function
q4_arm64_im2col_3x3_f32:
    cbz     w5, .Lim32_done
    lsl     x4, x4, #2                  /* stride in bytes */
    cmp     w5, #4
    b.lo    .Lim32_tail1

.Lim32_loop4:
    ldr     q0, [x0, #-4]               /* r0[-1, 0, 1, 2] */
    ldr     d1, [x0, #12]               /* r0[3, 4] */
    ldr     q2, [x1, #-4]               /* r1[-1, 0, 1, 2] */
    ldr     d3, [x1, #12]               /* r1[3, 4] */
    ldr     q4, [x2, #-4]               /* r2[-1, 0, 1, 2] */
    ldr     d5, [x2, #12]               /* r2[3, 4] */

    add     x6, x3, x4
    add     x7, x6, x4
    add     x8, x7, x4

    /* Pixel 0 */
    STORE_IM2COL_9F32 v0, v2, v4, x3

    /* Pixel 1 */
    ext     v19.16b, v0.16b, v1.16b, #4
    ext     v20.16b, v2.16b, v3.16b, #4
    ext     v21.16b, v4.16b, v5.16b, #4
    STORE_IM2COL_9F32 v19, v20, v21, x6

    /* Pixel 2 */
    ext     v22.16b, v0.16b, v1.16b, #8
    ext     v23.16b, v2.16b, v3.16b, #8
    ext     v24.16b, v4.16b, v5.16b, #8
    STORE_IM2COL_9F32 v22, v23, v24, x7

    /* Pixel 3 */
    ext     v25.16b, v0.16b, v1.16b, #12
    ext     v26.16b, v2.16b, v3.16b, #12
    ext     v27.16b, v4.16b, v5.16b, #12
    STORE_IM2COL_9F32 v25, v26, v27, x8

    add     x0, x0, #16
    add     x1, x1, #16
    add     x2, x2, #16
    add     x3, x8, x4
    sub     w5, w5, #4
    cmp     w5, #4
    b.hs    .Lim32_loop4

.Lim32_tail1:
    cbz     w5, .Lim32_done
.Lim32_t1_loop:
    ldr     d0, [x0, #-4]
    ldr     s1, [x0, #4]
    ldr     d2, [x1, #-4]
    ldr     s3, [x1, #4]
    ldr     d4, [x2, #-4]
    ldr     s5, [x2, #4]
    ins     v0.s[2], v1.s[0]
    ins     v0.s[3], v2.s[0]
    ext     v17.16b, v2.16b, v3.16b, #4
    ins     v17.s[1], v3.s[0]
    ins     v17.d[1], v4.d[0]
    stp     q0, q17, [x3]
    str     s5, [x3, #32]
    add     x0, x0, #4
    add     x1, x1, #4
    add     x2, x2, #4
    add     x3, x3, x4
    subs    w5, w5, #1
    b.ne    .Lim32_t1_loop

.Lim32_done:
    ret
    .size   q4_arm64_im2col_3x3_f32, .-q4_arm64_im2col_3x3_f32

/* =========================================================================
 * 4. void q4_arm64_im2col_3x3_f32_to_bf16(
 *        const float *r0 [x0], const float *r1 [x1], const float *r2 [x2],
 *        uint16_t *dst [x3], size_t dst_stride_u16 [x4], uint32_t count [w5])
 *
 * Interior 3x3 im2col with exact IEEE-754 RNE FP32 -> BF16 conversion.
 * Writes 9 BF16 values (18 bytes) in just 2 stores (str q + str h) per pixel!
 * ========================================================================= */
.macro STORE_IM2COL_9BF16 vA, vB, vC, dstreg
    mov     v16.16b, \vA\().16b
    ins     v16.s[3], \vB\().s[0]
    ext     v17.16b, \vB\().16b, \vB\().16b, #4
    ins     v17.d[1], \vC\().d[0]

    ushr    v29.4s, v16.4s, #16
    and     v29.16b, v29.16b, v31.16b
    add     v29.4s, v29.4s, v30.4s
    add     v29.4s, v29.4s, v16.4s
    shrn    v28.4h, v29.4s, #16

    ushr    v29.4s, v17.4s, #16
    and     v29.16b, v29.16b, v31.16b
    add     v29.4s, v29.4s, v30.4s
    add     v29.4s, v29.4s, v17.4s
    shrn2   v28.8h, v29.4s, #16

    mov     w9, \vC\().s[2]
    lsr     w10, w9, #16
    and     w10, w10, #1
    add     w10, w10, w11
    add     w9, w9, w10
    lsr     w9, w9, #16

    str     q28, [\dstreg]
    strh    w9,  [\dstreg, #16]
.endm

    .global q4_arm64_im2col_3x3_f32_to_bf16
    .type   q4_arm64_im2col_3x3_f32_to_bf16, %function
q4_arm64_im2col_3x3_f32_to_bf16:
    cbz     w5, .Limbf_done
    lsl     x4, x4, #1                  /* stride in bytes (uint16_t) */
    mov     w11, #0x7FFF
    dup     v30.4s, w11
    movi    v31.4s, #1

    cmp     w5, #4
    b.lo    .Limbf_tail1

.Limbf_loop4:
    ldr     q0, [x0, #-4]
    ldr     d1, [x0, #12]
    ldr     q2, [x1, #-4]
    ldr     d3, [x1, #12]
    ldr     q4, [x2, #-4]
    ldr     d5, [x2, #12]

    add     x6, x3, x4
    add     x7, x6, x4
    add     x8, x7, x4

    STORE_IM2COL_9BF16 v0, v2, v4, x3

    ext     v19.16b, v0.16b, v1.16b, #4
    ext     v20.16b, v2.16b, v3.16b, #4
    ext     v21.16b, v4.16b, v5.16b, #4
    STORE_IM2COL_9BF16 v19, v20, v21, x6

    ext     v22.16b, v0.16b, v1.16b, #8
    ext     v23.16b, v2.16b, v3.16b, #8
    ext     v24.16b, v4.16b, v5.16b, #8
    STORE_IM2COL_9BF16 v22, v23, v24, x7

    ext     v25.16b, v0.16b, v1.16b, #12
    ext     v26.16b, v2.16b, v3.16b, #12
    ext     v27.16b, v4.16b, v5.16b, #12
    STORE_IM2COL_9BF16 v25, v26, v27, x8

    add     x0, x0, #16
    add     x1, x1, #16
    add     x2, x2, #16
    add     x3, x8, x4
    sub     w5, w5, #4
    cmp     w5, #4
    b.hs    .Limbf_loop4

.Limbf_tail1:
    cbz     w5, .Limbf_done
.Limbf_t1_loop:
    ldr     d0, [x0, #-4]
    ldr     s1, [x0, #4]
    ldr     d2, [x1, #-4]
    ldr     s3, [x1, #4]
    ldr     d4, [x2, #-4]
    ldr     s5, [x2, #4]
    ins     v0.s[2], v1.s[0]
    ins     v0.s[3], v2.s[0]
    ext     v17.16b, v2.16b, v3.16b, #4
    ins     v17.s[1], v3.s[0]
    ins     v17.d[1], v4.d[0]

    ushr    v29.4s, v0.4s, #16
    and     v29.16b, v29.16b, v31.16b
    add     v29.4s, v29.4s, v30.4s
    add     v29.4s, v29.4s, v0.4s
    shrn    v28.4h, v29.4s, #16

    ushr    v29.4s, v17.4s, #16
    and     v29.16b, v29.16b, v31.16b
    add     v29.4s, v29.4s, v30.4s
    add     v29.4s, v29.4s, v17.4s
    shrn2   v28.8h, v29.4s, #16

    fmov    w9, s5
    lsr     w10, w9, #16
    and     w10, w10, #1
    add     w10, w10, w11
    add     w9, w9, w10
    lsr     w9, w9, #16

    str     q28, [x3]
    strh    w9,  [x3, #16]

    add     x0, x0, #4
    add     x1, x1, #4
    add     x2, x2, #4
    add     x3, x3, x4
    subs    w5, w5, #1
    b.ne    .Limbf_t1_loop

.Limbf_done:
    ret
    .size   q4_arm64_im2col_3x3_f32_to_bf16, .-q4_arm64_im2col_3x3_f32_to_bf16

/* =========================================================================
 * 5. void q4_arm64_scatter_add_f32(
 *        const float *y_blk [x0], const float *res_chw [x1], float *y_chw [x2],
 *        size_t y_blk_stride [x3], size_t chw_stride [x4],
 *        uint32_t c_count [w5], uint32_t m_count [w6])
 *
 * 4x4 in-register NEON transpose [m_count, c_count] -> [c_count, m_count]
 * with optional residual add: y_chw[c, m] = y_blk[m, c] (+ res_chw[c, m]).
 * Uses strictly caller-saved x0..x17 and v0..v7 (ZERO x18+, ZERO stack).
 * ========================================================================= */
    .global q4_arm64_scatter_add_f32
    .type   q4_arm64_scatter_add_f32, %function
q4_arm64_scatter_add_f32:
    cbz     w5, .Lsc_done
    cbz     w6, .Lsc_done

    lsl     x3, x3, #2                  /* y_blk row stride in bytes */
    lsl     x4, x4, #2                  /* chw plane stride in bytes */

    cmp     w5, #4
    b.lo    .Lsc_c1_chk

.Lsc_c4_loop:
    mov     x7, x0                      /* yb_m = y_blk_c */
    mov     w8, w6                      /* m_rem = m_count */
    mov     x9, x2                      /* y0 */
    add     x10, x9,  x4                /* y1 */
    add     x11, x10, x4                /* y2 */
    add     x12, x11, x4                /* y3 */

    cbz     x1, .Lsc_c4_nores_m4_chk

    /* ---- Residual-add 4-channel path ---- */
    mov     x13, x1                     /* r0 */
    add     x14, x13, x4                /* r1 */
    add     x15, x14, x4                /* r2 */
    add     x16, x15, x4                /* r3 */

    cmp     w8, #4
    b.lo    .Lsc_c4_res_m1_chk
.Lsc_c4_res_m4:
    ldr     q0, [x7]
    add     x7, x7, x3
    ldr     q1, [x7]
    add     x7, x7, x3
    ldr     q2, [x7]
    add     x7, x7, x3
    ldr     q3, [x7]
    add     x7, x7, x3

    trn1    v4.4s, v0.4s, v1.4s
    trn2    v5.4s, v0.4s, v1.4s
    trn1    v6.4s, v2.4s, v3.4s
    trn2    v7.4s, v2.4s, v3.4s
    trn1    v0.2d, v4.2d, v6.2d         /* ch 0: m0..m3 */
    trn1    v1.2d, v5.2d, v7.2d         /* ch 1: m0..m3 */
    trn2    v2.2d, v4.2d, v6.2d         /* ch 2: m0..m3 */
    trn2    v3.2d, v5.2d, v7.2d         /* ch 3: m0..m3 */

    ldr     q4, [x13], #16
    ldr     q5, [x14], #16
    ldr     q6, [x15], #16
    ldr     q7, [x16], #16
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    str     q0, [x9],  #16
    str     q1, [x10], #16
    str     q2, [x11], #16
    str     q3, [x12], #16

    sub     w8, w8, #4
    cmp     w8, #4
    b.hs    .Lsc_c4_res_m4

.Lsc_c4_res_m1_chk:
    cbz     w8, .Lsc_c4_res_next
.Lsc_c4_res_m1:
    ldr     q0, [x7]
    add     x7, x7, x3
    ldr     s4, [x13], #4
    ldr     s5, [x14], #4
    ldr     s6, [x15], #4
    ldr     s7, [x16], #4
    mov     s1, v0.s[1]
    mov     s2, v0.s[2]
    mov     s3, v0.s[3]
    fadd    s0, s0, s4
    fadd    s1, s1, s5
    fadd    s2, s2, s6
    fadd    s3, s3, s7
    str     s0, [x9],  #4
    str     s1, [x10], #4
    str     s2, [x11], #4
    str     s3, [x12], #4
    subs    w8, w8, #1
    b.ne    .Lsc_c4_res_m1

.Lsc_c4_res_next:
    add     x1, x1, x4, lsl #2          /* res_chw += 4 * chw_stride */
    b       .Lsc_c4_advance

    /* ---- No-residual 4-channel path ---- */
.Lsc_c4_nores_m4_chk:
    cmp     w8, #4
    b.lo    .Lsc_c4_nores_m1_chk
.Lsc_c4_nores_m4:
    ldr     q0, [x7]
    add     x7, x7, x3
    ldr     q1, [x7]
    add     x7, x7, x3
    ldr     q2, [x7]
    add     x7, x7, x3
    ldr     q3, [x7]
    add     x7, x7, x3

    trn1    v4.4s, v0.4s, v1.4s
    trn2    v5.4s, v0.4s, v1.4s
    trn1    v6.4s, v2.4s, v3.4s
    trn2    v7.4s, v2.4s, v3.4s
    trn1    v0.2d, v4.2d, v6.2d
    trn1    v1.2d, v5.2d, v7.2d
    trn2    v2.2d, v4.2d, v6.2d
    trn2    v3.2d, v5.2d, v7.2d

    str     q0, [x9],  #16
    str     q1, [x10], #16
    str     q2, [x11], #16
    str     q3, [x12], #16

    sub     w8, w8, #4
    cmp     w8, #4
    b.hs    .Lsc_c4_nores_m4

.Lsc_c4_nores_m1_chk:
    cbz     w8, .Lsc_c4_advance
.Lsc_c4_nores_m1:
    ldr     q0, [x7]
    add     x7, x7, x3
    mov     s1, v0.s[1]
    mov     s2, v0.s[2]
    mov     s3, v0.s[3]
    str     s0, [x9],  #4
    str     s1, [x10], #4
    str     s2, [x11], #4
    str     s3, [x12], #4
    subs    w8, w8, #1
    b.ne    .Lsc_c4_nores_m1

.Lsc_c4_advance:
    add     x0, x0, #16                 /* y_blk += 4 floats */
    add     x2, x2, x4, lsl #2          /* y_chw += 4 * chw_stride */
    sub     w5, w5, #4
    cmp     w5, #4
    b.hs    .Lsc_c4_loop

.Lsc_c1_chk:
    cbz     w5, .Lsc_done
.Lsc_c1_loop:
    mov     x7, x0
    mov     w8, w6
    mov     x9, x2
    cbz     x1, .Lsc_c1_nores
    mov     x13, x1
.Lsc_c1_res:
    ldr     s0, [x7]
    add     x7, x7, x3
    ldr     s1, [x13], #4
    fadd    s0, s0, s1
    str     s0, [x9], #4
    subs    w8, w8, #1
    b.ne    .Lsc_c1_res
    add     x1, x1, x4
    b       .Lsc_c1_next
.Lsc_c1_nores:
    ldr     s0, [x7]
    add     x7, x7, x3
    str     s0, [x9], #4
    subs    w8, w8, #1
    b.ne    .Lsc_c1_nores
.Lsc_c1_next:
    add     x0, x0, #4
    add     x2, x2, x4
    subs    w5, w5, #1
    b.ne    .Lsc_c1_loop

.Lsc_done:
    ret
    .size   q4_arm64_scatter_add_f32, .-q4_arm64_scatter_add_f32

/* =========================================================================
 * 6. float q4_arm64_dequant_w4g64_dot_f32(
 *        const uint8_t *qr [x0], const uint16_t *sr_fp16 [x1],
 *        const float *x [x2], uint32_t K [w3], float inv_sh [s0])
 *
 * Direct HVX_W4_G64 4-group nibble interleave dot product (K multiple of 256):
 *   blk[0..63] lo  -> g0 (x[0..63])   * sr[0]
 *   blk[0..63] hi  -> g2 (x[128..191])* sr[2]
 *   blk[64..127] lo-> g1 (x[64..127]) * sr[1]
 *   blk[64..127] hi-> g3 (x[192..255])* sr[3]
 * Value = (2 * nibble - 15) * fp16(sr[g]) * inv_sh.
 * ========================================================================= */
.macro W4_DOT16_ACC vq8, xptr, acc
    sxtl    v16.8h, \vq8\().8b
    sxtl2   v17.8h, \vq8\().16b
    sxtl    v18.4s, v16.4h
    sxtl2   v19.4s, v16.8h
    sxtl    v20.4s, v17.4h
    sxtl2   v21.4s, v17.8h
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    scvtf   v20.4s, v20.4s
    scvtf   v21.4s, v21.4s
    ldp     q3, q4, [\xptr]
    ldp     q5, q6, [\xptr, #32]
    add     \xptr, \xptr, #64
    fmla    \acc\().4s, v18.4s, v3.4s
    fmla    \acc\().4s, v19.4s, v4.4s
    fmla    \acc\().4s, v20.4s, v5.4s
    fmla    \acc\().4s, v21.4s, v6.4s
.endm

    .global q4_arm64_dequant_w4g64_dot_f32
    .type   q4_arm64_dequant_w4g64_dot_f32, %function
q4_arm64_dequant_w4g64_dot_f32:
    dup     v29.4s, v0.s[0]             /* inv_sh */
    movi    v28.4s, #0                  /* total_acc */
    lsr     w4, w3, #8                  /* n_chunks = K / 256 */
    cbz     w4, .Lw4_ret

    movi    v30.16b, #0x0f              /* nibble mask */
    movi    v31.16b, #0xf1              /* -15 signed int8 */

.Lw4_chunk:
    ldr     d7, [x1], #8                /* 4 x FP16 scales */
    fcvtl   v7.4s, v7.4h
    fmul    v7.4s, v7.4s, v29.4s        /* {s0, s1, s2, s3} * inv_sh */

    /* Half A: blk[0..63] -> g0 (x[0..63]) + g2 (x[128..191]) */
    movi    v24.4s, #0
    movi    v25.4s, #0
    add     x5, x2, #512                /* x + 128 floats */
    mov     w6, #4
.Lw4_halfA:
    ldr     q0, [x0], #16
    and     v1.16b, v0.16b, v30.16b
    ushr    v2.16b, v0.16b, #4
    shl     v1.16b, v1.16b, #1
    shl     v2.16b, v2.16b, #1
    add     v1.16b, v1.16b, v31.16b
    add     v2.16b, v2.16b, v31.16b
    W4_DOT16_ACC v1, x2, v24
    W4_DOT16_ACC v2, x5, v25
    subs    w6, w6, #1
    b.ne    .Lw4_halfA
    fmla    v28.4s, v24.4s, v7.s[0]
    fmla    v28.4s, v25.4s, v7.s[2]

    /* Half B: blk[64..127] -> g1 (x[64..127]) + g3 (x[192..255]) */
    movi    v24.4s, #0
    movi    v25.4s, #0
    mov     w6, #4
.Lw4_halfB:
    ldr     q0, [x0], #16
    and     v1.16b, v0.16b, v30.16b
    ushr    v2.16b, v0.16b, #4
    shl     v1.16b, v1.16b, #1
    shl     v2.16b, v2.16b, #1
    add     v1.16b, v1.16b, v31.16b
    add     v2.16b, v2.16b, v31.16b
    W4_DOT16_ACC v1, x2, v24
    W4_DOT16_ACC v2, x5, v25
    subs    w6, w6, #1
    b.ne    .Lw4_halfB
    fmla    v28.4s, v24.4s, v7.s[1]
    fmla    v28.4s, v25.4s, v7.s[3]

    mov     x2, x5                      /* advance x to next 256-float chunk */
    subs    w4, w4, #1
    b.ne    .Lw4_chunk

.Lw4_ret:
    faddp   v28.4s, v28.4s, v28.4s
    faddp   s0, v28.2s
    ret
    .size   q4_arm64_dequant_w4g64_dot_f32, .-q4_arm64_dequant_w4g64_dot_f32

/* =========================================================================
 * 7. void q4_arm64_fp8_e4m3_unpack_f32(
 *        const uint8_t *src_fp8 [x0], float *dst_f32 [x1],
 *        uint32_t n [w2], float scale [s0])
 *
 * 16-wide 0-ULP bit-exact IEEE FP8_E4M3FN -> FP32 * scale unpack:
 *   - Normals (abs in 0x08..0x7E): ((abs << 20) + 0x3C000000) | (sign << 24)
 *   - Subnormals/Zero (abs < 8):   (float(abs) * 2^-9) | (sign << 24)
 *   - NaN (abs == 0x7F):           sanitized to +0.0f
 * ZERO LUT memory loads, ZERO stack spills, ZERO callee-saved clobbers.
 * ========================================================================= */
.macro FP8_UNPACK4 dst, src
    and     v16.16b, \src\().16b, v27.16b   /* abs = code & 0x7F */
    and     v17.16b, \src\().16b, v28.16b   /* sign = code & 0x80 */
    shl     v17.4s,  v17.4s, #24            /* sign << 24 */
    shl     v18.4s,  v16.4s, #20
    add     v18.4s,  v18.4s, v25.4s         /* normal FP32 bits */
    ucvtf   v19.4s,  v16.4s
    fmul    v19.4s,  v19.4s, v26.4s         /* subnormal float = abs * 2^-9 */
    cmhi    v20.4s,  v29.4s, v16.4s         /* mask = (8 > abs) */
    bsl     v20.16b, v19.16b, v18.16b       /* select subnormal vs normal */
    orr     v20.16b, v20.16b, v17.16b       /* apply sign */
    cmeq    v21.4s,  v16.4s, v27.4s         /* NaN mask (abs == 0x7F) */
    bic     v20.16b, v20.16b, v21.16b       /* sanitize NaN -> +0.0f */
    fmul    \dst\().4s, v20.4s, v24.4s      /* multiply by scale */
.endm

    .global q4_arm64_fp8_e4m3_unpack_f32
    .type   q4_arm64_fp8_e4m3_unpack_f32, %function
q4_arm64_fp8_e4m3_unpack_f32:
    cbz     w2, .Lfp8_done
    dup     v24.4s, v0.s[0]             /* scale */
    mov     w3, #0x3C00
    lsl     w3, w3, #16
    dup     v25.4s, w3                  /* 120 << 23 = 0x3C000000 */
    mov     w3, #0x3B00
    lsl     w3, w3, #16
    dup     v26.4s, w3                  /* 2^-9      = 0x3B000000 */
    movi    v27.4s, #0x7f               /* 0x0000007F */
    movi    v28.4s, #0x80               /* 0x00000080 */
    movi    v29.4s, #8                  /* subnormal threshold */

    cmp     w2, #16
    b.lo    .Lfp8_tail1

.Lfp8_loop16:
    ldr     q0, [x0], #16
    uxtl    v5.8h,  v0.8b
    uxtl2   v6.8h,  v0.16b
    uxtl    v1.4s,  v5.4h
    uxtl2   v2.4s,  v5.8h
    uxtl    v3.4s,  v6.4h
    uxtl2   v4.4s,  v6.8h

    FP8_UNPACK4 v1, v1
    FP8_UNPACK4 v2, v2
    FP8_UNPACK4 v3, v3
    FP8_UNPACK4 v4, v4

    stp     q1, q2, [x1], #32
    stp     q3, q4, [x1], #32

    sub     w2, w2, #16
    cmp     w2, #16
    b.hs    .Lfp8_loop16

.Lfp8_tail1:
    cbz     w2, .Lfp8_done
.Lfp8_t1_loop:
    ldrb    w3, [x0], #1
    dup     v1.4s, w3
    FP8_UNPACK4 v1, v1
    str     s1, [x1], #4
    subs    w2, w2, #1
    b.ne    .Lfp8_t1_loop

.Lfp8_done:
    ret
    .size   q4_arm64_fp8_e4m3_unpack_f32, .-q4_arm64_fp8_e4m3_unpack_f32

/* =========================================================================
 * 8. void q4_arm64_bf16_matvec_f32(
 *        const uint16_t *w_bf16 [x0], const float *x [x1],
 *        const float *bias_opt [x2], float *y [x3],
 *        uint32_t n_rows [w4], uint32_t K [w5], uint32_t accum [w6])
 *
 * 4-row-unrolled, 8-wide dual-accumulator BF16 -> FP32 matvec (shll #16):
 *   y[r] = (accum ? y[r] : 0) + (bias_opt ? bias_opt[r] : 0) + dot(W[r], x)
 * Targets M=1 adaLN_w (15360x256 BF16 on 8T Oryon ~0.08 ms) and FLUX.2 mods.
 * Strict AAPCS64 leaf: ZERO stack spills, ZERO x18..x30 / v8..v15 clobbers.
 * ========================================================================= */
    .global q4_arm64_bf16_matvec_f32
    .type   q4_arm64_bf16_matvec_f32, %function
q4_arm64_bf16_matvec_f32:
    cbz     w4, .Lbf_done
    uxtw    x7, w5
    lsl     x7, x7, #1                  /* x7 = row_bytes = K * 2 */

    cmp     w4, #4
    b.lo    .Lbf_r1_chk

.Lbf_r4_loop:
    mov     x8,  x0
    add     x9,  x8,  x7
    add     x10, x9,  x7
    add     x11, x10, x7
    add     x0,  x11, x7                /* advance W by 4 rows */
    mov     x12, x1                     /* xp = x */
    mov     w13, w5                     /* rem_k = K */

    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0

    cmp     w13, #8
    b.lo    .Lbf_r4_k4_chk

.Lbf_r4_k8:
    ldp     q0, q1, [x12], #32
    ldr     q2, [x8],  #16
    ldr     q3, [x9],  #16
    ldr     q4, [x10], #16
    ldr     q5, [x11], #16

    shll    v24.4s, v2.4h, #16
    shll2   v25.4s, v2.8h, #16
    shll    v26.4s, v3.4h, #16
    shll2   v27.4s, v3.8h, #16
    shll    v28.4s, v4.4h, #16
    shll2   v29.4s, v4.8h, #16
    shll    v30.4s, v5.4h, #16
    shll2   v31.4s, v5.8h, #16

    fmla    v16.4s, v24.4s, v0.4s
    fmla    v20.4s, v25.4s, v1.4s
    fmla    v17.4s, v26.4s, v0.4s
    fmla    v21.4s, v27.4s, v1.4s
    fmla    v18.4s, v28.4s, v0.4s
    fmla    v22.4s, v29.4s, v1.4s
    fmla    v19.4s, v30.4s, v0.4s
    fmla    v23.4s, v31.4s, v1.4s

    sub     w13, w13, #8
    cmp     w13, #8
    b.hs    .Lbf_r4_k8

.Lbf_r4_k4_chk:
    cmp     w13, #4
    b.lo    .Lbf_r4_reduce
    ldr     q0, [x12], #16
    ldr     d2, [x8],  #8
    ldr     d3, [x9],  #8
    ldr     d4, [x10], #8
    ldr     d5, [x11], #8
    shll    v24.4s, v2.4h, #16
    shll    v26.4s, v3.4h, #16
    shll    v28.4s, v4.4h, #16
    shll    v30.4s, v5.4h, #16
    fmla    v16.4s, v24.4s, v0.4s
    fmla    v17.4s, v26.4s, v0.4s
    fmla    v18.4s, v28.4s, v0.4s
    fmla    v19.4s, v30.4s, v0.4s
    sub     w13, w13, #4

.Lbf_r4_reduce:
    fadd    v16.4s, v16.4s, v20.4s
    fadd    v17.4s, v17.4s, v21.4s
    fadd    v18.4s, v18.4s, v22.4s
    fadd    v19.4s, v19.4s, v23.4s
    faddp   v24.4s, v16.4s, v17.4s
    faddp   v25.4s, v18.4s, v19.4s
    faddp   v16.4s, v24.4s, v25.4s      /* {sum0, sum1, sum2, sum3} */

    cbz     w13, .Lbf_r4_store
.Lbf_r4_k1:
    ld1r    {v0.4s}, [x12], #4
    ldrh    w14, [x8],  #2
    ldrh    w15, [x9],  #2
    ldrh    w16, [x10], #2
    ldrh    w17, [x11], #2
    lsl     w14, w14, #16
    lsl     w15, w15, #16
    lsl     w16, w16, #16
    lsl     w17, w17, #16
    fmov    s2, w14
    ins     v2.s[1], w15
    ins     v2.s[2], w16
    ins     v2.s[3], w17
    fmla    v16.4s, v2.4s, v0.4s
    subs    w13, w13, #1
    b.ne    .Lbf_r4_k1

.Lbf_r4_store:
    cbz     x2, .Lbf_r4_nobias
    ldr     q6, [x2], #16
    fadd    v16.4s, v16.4s, v6.4s
.Lbf_r4_nobias:
    cbz     w6, .Lbf_r4_noacc
    ldr     q7, [x3]
    fadd    v16.4s, v16.4s, v7.4s
.Lbf_r4_noacc:
    str     q16, [x3], #16

    sub     w4, w4, #4
    cmp     w4, #4
    b.hs    .Lbf_r4_loop

.Lbf_r1_chk:
    cbz     w4, .Lbf_done
.Lbf_r1_loop:
    mov     x8,  x0
    add     x0,  x0,  x7
    mov     x12, x1
    mov     w13, w5
    movi    v16.4s, #0
    movi    v20.4s, #0

    cmp     w13, #8
    b.lo    .Lbf_r1_k4_chk
.Lbf_r1_k8:
    ldp     q0, q1, [x12], #32
    ldr     q2, [x8], #16
    shll    v24.4s, v2.4h, #16
    shll2   v25.4s, v2.8h, #16
    fmla    v16.4s, v24.4s, v0.4s
    fmla    v20.4s, v25.4s, v1.4s
    sub     w13, w13, #8
    cmp     w13, #8
    b.hs    .Lbf_r1_k8

.Lbf_r1_k4_chk:
    cmp     w13, #4
    b.lo    .Lbf_r1_reduce
    ldr     q0, [x12], #16
    ldr     d2, [x8], #8
    shll    v24.4s, v2.4h, #16
    fmla    v16.4s, v24.4s, v0.4s
    sub     w13, w13, #4

.Lbf_r1_reduce:
    fadd    v16.4s, v16.4s, v20.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s

    cbz     w13, .Lbf_r1_store
.Lbf_r1_k1:
    ldr     s0, [x12], #4
    ldrh    w14, [x8], #2
    lsl     w14, w14, #16
    fmov    s2, w14
    fmadd   s16, s2, s0, s16
    subs    w13, w13, #1
    b.ne    .Lbf_r1_k1

.Lbf_r1_store:
    cbz     x2, .Lbf_r1_nobias
    ldr     s6, [x2], #4
    fadd    s16, s16, s6
.Lbf_r1_nobias:
    cbz     w6, .Lbf_r1_noacc
    ldr     s7, [x3]
    fadd    s16, s16, s7
.Lbf_r1_noacc:
    str     s16, [x3], #4

    subs    w4, w4, #1
    b.ne    .Lbf_r1_loop

.Lbf_done:
    ret
    .size   q4_arm64_bf16_matvec_f32, .-q4_arm64_bf16_matvec_f32

/* =========================================================================
 * 9. void q4_img_sha256_blocks_arm64(
 *        uint32_t       state[8] [x0],
 *        const uint8_t *data     [x1],
 *        size_t         nblocks  [x2],
 *        const uint32_t k_tbl[64][x3])
 *
 * ARMv8-A HW Crypto SHA-256 compression (guarded at runtime via HWCAP_SHA2).
 * Strict AAPCS64 leaf: ZERO stack spills, ZERO callee-saved clobbers.
 * ========================================================================= */
.macro IMG_SHA256_SCHED m0, m1, m2, m3, kreg
    add       v20.4s, \m0\().4s, \kreg\().4s
    mov       v21.16b, v0.16b
    sha256h   q0, q1, v20.4s
    sha256h2  q1, q21, v20.4s
    sha256su0 \m0\().4s, \m1\().4s
    sha256su1 \m0\().4s, \m2\().4s, \m3\().4s
.endm

.macro IMG_SHA256_FINAL m0, kreg
    add       v20.4s, \m0\().4s, \kreg\().4s
    mov       v21.16b, v0.16b
    sha256h   q0, q1, v20.4s
    sha256h2  q1, q21, v20.4s
.endm

    .arch armv8-a+crypto
    .align 4
    .global q4_img_sha256_blocks_arm64
    .type   q4_img_sha256_blocks_arm64, %function
q4_img_sha256_blocks_arm64:
    cbz     x2, .Limg_sha_done
    ldp     q0, q1, [x0]

    .p2align 4
.Limg_sha_loop:
    mov     x4, x3
    prfm    pldl1strm, [x1, #256]
    ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x1], #64
    mov     v2.16b, v0.16b
    mov     v3.16b, v1.16b
    rev32   v16.16b, v16.16b
    rev32   v17.16b, v17.16b
    rev32   v18.16b, v18.16b
    rev32   v19.16b, v19.16b

    /* Rounds 0..15 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    IMG_SHA256_SCHED v16, v17, v18, v19, v22
    IMG_SHA256_SCHED v17, v18, v19, v16, v23
    IMG_SHA256_SCHED v18, v19, v16, v17, v24
    IMG_SHA256_SCHED v19, v16, v17, v18, v25

    /* Rounds 16..31 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    IMG_SHA256_SCHED v16, v17, v18, v19, v22
    IMG_SHA256_SCHED v17, v18, v19, v16, v23
    IMG_SHA256_SCHED v18, v19, v16, v17, v24
    IMG_SHA256_SCHED v19, v16, v17, v18, v25

    /* Rounds 32..47 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    IMG_SHA256_SCHED v16, v17, v18, v19, v22
    IMG_SHA256_SCHED v17, v18, v19, v16, v23
    IMG_SHA256_SCHED v18, v19, v16, v17, v24
    IMG_SHA256_SCHED v19, v16, v17, v18, v25

    /* Rounds 48..63 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    IMG_SHA256_FINAL v16, v22
    IMG_SHA256_FINAL v17, v23
    IMG_SHA256_FINAL v18, v24
    IMG_SHA256_FINAL v19, v25

    add     v0.4s, v0.4s, v2.4s
    add     v1.4s, v1.4s, v3.4s

    subs    x2, x2, #1
    b.ne    .Limg_sha_loop

    stp     q0, q1, [x0]
.Limg_sha_done:
    ret
    .size   q4_img_sha256_blocks_arm64, .-q4_img_sha256_blocks_arm64

    .section .note.GNU-stack,"",%progbits
#endif
