/* SPDX-License-Identifier: Apache-2.0
 *
 * audio_gemm_aarch64.S — Hand-Scheduled ARM64 I8MM (SMMLA) & DOTPROD (SDOT)
 *                        Q8_0_g32 / Q4_0_g32 Tiled GEMM & GEMV Kernels
 *                        for Harmony Offline Bilingual Audio Engine
 *
 * Strictly AAPCS64 leaf functions:
 *   - ZERO stack frames, ZERO stack spills
 *   - ZERO callee-saved clobbers (x18..x30 and v8..v15 strictly untouched!)
 *   - ZERO .rodata relocations (100% PIE / PIC / 16KB PT_LOAD safe)
 *   - Runtime guarded via AT_HWCAP2 (HWCAP2_I8MM) and AT_HWCAP (HWCAP_ASIMDDP).
 *
 * Exports:
 *   1. q4aud_blk32_smmla_8x8_aarch64    — 8x8x32 SMMLA INT8 block tile (2048 MACs)
 *   2. q4aud_blk32_sdot_8x8_aarch64     — 8x8x32 SDOT INT8 block tile (2048 MACs)
 *   3. q4aud_gemv_q8_0_sdot_aarch64     — Q8_0_g32 SDOT + FP16 1-row dot product
 *   4. q4aud_gemv_q4_0_sdot_aarch64     — Q4_0_g32 nibble-unpack SDOT 1-row dot
 *   5. q4aud_gemv_q8_0_4row_sdot_aarch64 — Q8_0_g32 4-row parallel SDOT+ADDP GEMV
 *   6. q4aud_gemv_q4_0_4row_sdot_aarch64 — Q4_0_g32 4-row parallel SDOT+ADDP GEMV
 */
#if defined(__aarch64__)

    .text
    .align 4

/* =========================================================================
 * 1. void q4aud_blk32_smmla_8x8_aarch64(
 *        const int8_t *a_pack [x0],  // [4 k8-steps][4 row-pairs][16B] = 256 B
 *        const int8_t *b_pack [x1],  // [4 k8-steps][4 col-pairs][16B] = 256 B
 *        int32_t      *c_i32  [x2])  // [8][8] row-major INT32 exact dot sums
 * ========================================================================= */
    .arch armv8.2-a+dotprod+i8mm
    .global q4aud_blk32_smmla_8x8_aarch64
    .type   q4aud_blk32_smmla_8x8_aarch64, %function
q4aud_blk32_smmla_8x8_aarch64:
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0

    mov     w9, #4
    .p2align 4
.Lsmmla32_loop:
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32

    /* Row pair 0 (rows 0..1) x Cols 0..7 */
    smmla   v16.4s, v0.16b, v4.16b
    smmla   v17.4s, v0.16b, v5.16b
    smmla   v18.4s, v0.16b, v6.16b
    smmla   v19.4s, v0.16b, v7.16b

    /* Row pair 1 (rows 2..3) x Cols 0..7 */
    smmla   v20.4s, v1.16b, v4.16b
    smmla   v21.4s, v1.16b, v5.16b
    smmla   v22.4s, v1.16b, v6.16b
    smmla   v23.4s, v1.16b, v7.16b

    /* Row pair 2 (rows 4..5) x Cols 0..7 */
    smmla   v24.4s, v2.16b, v4.16b
    smmla   v25.4s, v2.16b, v5.16b
    smmla   v26.4s, v2.16b, v6.16b
    smmla   v27.4s, v2.16b, v7.16b

    /* Row pair 3 (rows 6..7) x Cols 0..7 */
    smmla   v28.4s, v3.16b, v4.16b
    smmla   v29.4s, v3.16b, v5.16b
    smmla   v30.4s, v3.16b, v6.16b
    smmla   v31.4s, v3.16b, v7.16b

    subs    w9, w9, #1
    b.ne    .Lsmmla32_loop

    /* Unpack 2x2 SMMLA accumulators into row-major c_i32[8][8] */
    trn1    v0.2d, v16.2d, v17.2d
    trn1    v1.2d, v18.2d, v19.2d
    trn2    v2.2d, v16.2d, v17.2d
    trn2    v3.2d, v18.2d, v19.2d
    stp     q0, q1, [x2], #32
    stp     q2, q3, [x2], #32

    trn1    v0.2d, v20.2d, v21.2d
    trn1    v1.2d, v22.2d, v23.2d
    trn2    v2.2d, v20.2d, v21.2d
    trn2    v3.2d, v22.2d, v23.2d
    stp     q0, q1, [x2], #32
    stp     q2, q3, [x2], #32

    trn1    v0.2d, v24.2d, v25.2d
    trn1    v1.2d, v26.2d, v27.2d
    trn2    v2.2d, v24.2d, v25.2d
    trn2    v3.2d, v26.2d, v27.2d
    stp     q0, q1, [x2], #32
    stp     q2, q3, [x2], #32

    trn1    v0.2d, v28.2d, v29.2d
    trn1    v1.2d, v30.2d, v31.2d
    trn2    v2.2d, v28.2d, v29.2d
    trn2    v3.2d, v30.2d, v31.2d
    stp     q0, q1, [x2], #32
    stp     q2, q3, [x2]
    ret
    .size q4aud_blk32_smmla_8x8_aarch64, . - q4aud_blk32_smmla_8x8_aarch64

/* =========================================================================
 * 2. void q4aud_blk32_sdot_8x8_aarch64(
 *        const int8_t *a_pack [x0],  // [8 k4-steps][2 row-groups][16B] = 256 B
 *        const int8_t *b_pack [x1],  // [8 k4-steps][2 col-groups][16B] = 256 B
 *        int32_t      *c_i32  [x2])  // [8][8] row-major INT32 exact dot sums
 * ========================================================================= */
    .arch armv8.2-a+dotprod
    .align 4
    .global q4aud_blk32_sdot_8x8_aarch64
    .type   q4aud_blk32_sdot_8x8_aarch64, %function
q4aud_blk32_sdot_8x8_aarch64:
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0

    mov     w9, #8
    .p2align 4
.Lsdot32_loop:
    ldp     q0, q1, [x0], #32
    ldp     q4, q5, [x1], #32

    sdot    v16.4s, v4.16b, v0.4b[0]
    sdot    v17.4s, v5.16b, v0.4b[0]
    sdot    v18.4s, v4.16b, v0.4b[1]
    sdot    v19.4s, v5.16b, v0.4b[1]
    sdot    v20.4s, v4.16b, v0.4b[2]
    sdot    v21.4s, v5.16b, v0.4b[2]
    sdot    v22.4s, v4.16b, v0.4b[3]
    sdot    v23.4s, v5.16b, v0.4b[3]

    sdot    v24.4s, v4.16b, v1.4b[0]
    sdot    v25.4s, v5.16b, v1.4b[0]
    sdot    v26.4s, v4.16b, v1.4b[1]
    sdot    v27.4s, v5.16b, v1.4b[1]
    sdot    v28.4s, v4.16b, v1.4b[2]
    sdot    v29.4s, v5.16b, v1.4b[2]
    sdot    v30.4s, v4.16b, v1.4b[3]
    sdot    v31.4s, v5.16b, v1.4b[3]

    subs    w9, w9, #1
    b.ne    .Lsdot32_loop

    stp     q16, q17, [x2], #32
    stp     q18, q19, [x2], #32
    stp     q20, q21, [x2], #32
    stp     q22, q23, [x2], #32
    stp     q24, q25, [x2], #32
    stp     q26, q27, [x2], #32
    stp     q28, q29, [x2], #32
    stp     q30, q31, [x2]
    ret
    .size q4aud_blk32_sdot_8x8_aarch64, . - q4aud_blk32_sdot_8x8_aarch64

/* =========================================================================
 * 3. float q4aud_gemv_q8_0_sdot_aarch64(
 *        const uint8_t *w_row [x0],  // nb * 34 B (fp16 d + int8 qs[32])
 *        const int8_t  *xq    [x1],  // nb * 32 B quantized activations
 *        const float   *xs    [x2],  // nb floats per-block act scales
 *        uint32_t       nb    [w3])  // number of 32-element blocks
 * ========================================================================= */
    .arch armv8.2-a+fp16+dotprod
    .align 4
    .global q4aud_gemv_q8_0_sdot_aarch64
    .type   q4aud_gemv_q8_0_sdot_aarch64, %function
q4aud_gemv_q8_0_sdot_aarch64:
    fmov    s16, wzr                    /* FP32 accumulator = 0.0f */
    cbz     w3, .Lq8_done

    .p2align 4
.Lq8_loop:
    prfm    pldl1keep, [x0, #136]
    prfm    pldl1keep, [x1, #128]
    ldr     h2, [x0], #2
    fcvt    s2, h2                      /* dw = fp16_to_f32(d) */
    ldp     q0, q1, [x0], #32           /* wq[0..15], wq[16..31] */
    ldp     q3, q4, [x1], #32           /* xq[0..15], xq[16..31] */
    ldr     s5, [x2], #4                /* dx = xs[b] */
    movi    v17.4s, #0
    movi    v18.4s, #0
    sdot    v17.4s, v0.16b, v3.16b
    sdot    v18.4s, v1.16b, v4.16b
    add     v17.4s, v17.4s, v18.4s
    addv    s17, v17.4s
    scvtf   s17, s17
    fmul    s2, s2, s5
    fmadd   s16, s2, s17, s16
    subs    w3, w3, #1
    b.ne    .Lq8_loop

.Lq8_done:
    fmov    s0, s16
    ret
    .size q4aud_gemv_q8_0_sdot_aarch64, . - q4aud_gemv_q8_0_sdot_aarch64

/* =========================================================================
 * 4. float q4aud_gemv_q4_0_sdot_aarch64(
 *        const uint8_t *w_row [x0],  // nb * 18 B (fp16 d + uint8 qs[16])
 *        const int8_t  *xq    [x1],  // nb * 32 B quantized activations
 *        const float   *xs    [x2],  // nb floats per-block act scales
 *        uint32_t       nb    [w3])  // number of 32-element blocks
 * ========================================================================= */
    .arch armv8.2-a+fp16+dotprod
    .align 4
    .global q4aud_gemv_q4_0_sdot_aarch64
    .type   q4aud_gemv_q4_0_sdot_aarch64, %function
q4aud_gemv_q4_0_sdot_aarch64:
    fmov    s16, wzr
    cbz     w3, .Lq4_done
    movi    v6.16b, #0x0f               /* low-nibble mask */
    movi    v7.16b, #8                  /* zero-point = 8 */

    .p2align 4
.Lq4_loop:
    prfm    pldl1keep, [x0, #72]
    prfm    pldl1keep, [x1, #128]
    ldr     h2, [x0], #2
    fcvt    s2, h2                      /* dw = fp16_to_f32(d) */
    ldr     q0, [x0], #16               /* 16 packed bytes = 32 nibbles */
    ldp     q3, q4, [x1], #32           /* xq[0..15], xq[16..31] */
    ldr     s5, [x2], #4                /* dx = xs[b] */
    and     v1.16b, v0.16b, v6.16b      /* lo4 = qs[0..15] & 0xF */
    ushr    v0.16b, v0.16b, #4          /* hi4 = qs[0..15] >> 4 */
    sub     v1.16b, v1.16b, v7.16b      /* lo4 - 8 */
    sub     v0.16b, v0.16b, v7.16b      /* hi4 - 8 */
    movi    v17.4s, #0
    movi    v18.4s, #0
    sdot    v17.4s, v1.16b, v3.16b
    sdot    v18.4s, v0.16b, v4.16b
    add     v17.4s, v17.4s, v18.4s
    addv    s17, v17.4s
    scvtf   s17, s17
    fmul    s2, s2, s5
    fmadd   s16, s2, s17, s16
    subs    w3, w3, #1
    b.ne    .Lq4_loop

.Lq4_done:
    fmov    s0, s16
    ret
    .size q4aud_gemv_q4_0_sdot_aarch64, . - q4aud_gemv_q4_0_sdot_aarch64

/* =========================================================================
 * 5. void q4aud_gemv_q8_0_4row_sdot_aarch64(
 *        const uint8_t *w0   [x0],   // nb * 34 B (fp16 d + int8 qs[32])
 *        const uint8_t *w1   [x1],
 *        const uint8_t *w2   [x2],
 *        const uint8_t *w3   [x3],
 *        const int8_t  *xq   [x4],   // nb * 32 B quantized activations
 *        const float   *xs   [x5],   // nb floats per-block act scales
 *        uint32_t       nb   [w6],   // number of 32-element blocks
 *        float         *out  [x7])   // out[4] FP32 dot results
 * ========================================================================= */
    .arch armv8.2-a+fp16+dotprod
    .align 4
    .global q4aud_gemv_q8_0_4row_sdot_aarch64
    .type   q4aud_gemv_q8_0_4row_sdot_aarch64, %function
q4aud_gemv_q8_0_4row_sdot_aarch64:
    movi    v31.4s, #0                  /* 4-row FP32 accumulators = 0.0f */
    cbz     w6, .Lq8_4r_done

    .p2align 4
.Lq8_4r_loop:
    prfm    pldl1strm, [x0, #272]
    prfm    pldl1strm, [x1, #272]
    prfm    pldl1strm, [x2, #272]
    prfm    pldl1strm, [x3, #272]
    prfm    pldl1keep, [x4, #128]

    /* Load shared xq[0..31] and xs[b] ONCE across all 4 rows */
    ldp     q0, q1, [x4], #32
    ld1r    {v2.4s}, [x5], #4

    /* Load 4 FP16 block scales -> widen to FP32 -> multiply by xs[b] */
    movi    v3.2d, #0
    ld1     {v3.h}[0], [x0], #2
    ld1     {v3.h}[1], [x1], #2
    ld1     {v3.h}[2], [x2], #2
    ld1     {v3.h}[3], [x3], #2
    fcvtl   v3.4s, v3.4h
    fmul    v3.4s, v3.4s, v2.4s

    /* Load 4 weight rows (32 int8s each) */
    ldp     q4,  q5,  [x0], #32
    ldp     q6,  q7,  [x1], #32
    ldp     q24, q25, [x2], #32
    ldp     q26, q27, [x3], #32

    /* 8 independent SDOTs for maximal ILP */
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    sdot    v16.4s, v4.16b,  v0.16b
    sdot    v17.4s, v5.16b,  v1.16b
    sdot    v18.4s, v6.16b,  v0.16b
    sdot    v19.4s, v7.16b,  v1.16b
    sdot    v20.4s, v24.16b, v0.16b
    sdot    v21.4s, v25.16b, v1.16b
    sdot    v22.4s, v26.16b, v0.16b
    sdot    v23.4s, v27.16b, v1.16b

    /* Combine halves & pairwise-reduce all 4 rows in parallel (0-ULP vs 1-row) */
    add     v16.4s, v16.4s, v17.4s
    add     v18.4s, v18.4s, v19.4s
    add     v20.4s, v20.4s, v21.4s
    add     v22.4s, v22.4s, v23.4s
    addp    v16.4s, v16.4s, v18.4s
    addp    v20.4s, v20.4s, v22.4s
    addp    v16.4s, v16.4s, v20.4s
    scvtf   v16.4s, v16.4s
    fmla    v31.4s, v3.4s, v16.4s

    subs    w6, w6, #1
    b.ne    .Lq8_4r_loop

.Lq8_4r_done:
    st1     {v31.4s}, [x7]
    ret
    .size q4aud_gemv_q8_0_4row_sdot_aarch64, . - q4aud_gemv_q8_0_4row_sdot_aarch64

/* =========================================================================
 * 6. void q4aud_gemv_q4_0_4row_sdot_aarch64(
 *        const uint8_t *w0   [x0],   // nb * 18 B (fp16 d + uint8 qs[16])
 *        const uint8_t *w1   [x1],
 *        const uint8_t *w2   [x2],
 *        const uint8_t *w3   [x3],
 *        const int8_t  *xq   [x4],   // nb * 32 B quantized activations
 *        const float   *xs   [x5],   // nb floats per-block act scales
 *        uint32_t       nb   [w6],   // number of 32-element blocks
 *        float         *out  [x7])   // out[4] FP32 dot results
 * ========================================================================= */
    .arch armv8.2-a+fp16+dotprod
    .align 4
    .global q4aud_gemv_q4_0_4row_sdot_aarch64
    .type   q4aud_gemv_q4_0_4row_sdot_aarch64, %function
q4aud_gemv_q4_0_4row_sdot_aarch64:
    movi    v31.4s, #0                  /* 4-row FP32 accumulators = 0.0f */
    cbz     w6, .Lq4_4r_done
    movi    v30.16b, #0x0f              /* low-nibble mask */
    movi    v29.16b, #8                 /* zero-point = 8 */

    .p2align 4
.Lq4_4r_loop:
    prfm    pldl1strm, [x0, #144]
    prfm    pldl1strm, [x1, #144]
    prfm    pldl1strm, [x2, #144]
    prfm    pldl1strm, [x3, #144]
    prfm    pldl1keep, [x4, #128]

    /* Load shared xq[0..31] and xs[b] ONCE across all 4 rows */
    ldp     q0, q1, [x4], #32
    ld1r    {v2.4s}, [x5], #4

    /* Load 4 FP16 block scales -> widen to FP32 -> multiply by xs[b] */
    movi    v3.2d, #0
    ld1     {v3.h}[0], [x0], #2
    ld1     {v3.h}[1], [x1], #2
    ld1     {v3.h}[2], [x2], #2
    ld1     {v3.h}[3], [x3], #2
    fcvtl   v3.4s, v3.4h
    fmul    v3.4s, v3.4s, v2.4s

    /* Load 16 packed nibble bytes for all 4 rows */
    ldr     q4,  [x0], #16
    ldr     q6,  [x1], #16
    ldr     q24, [x2], #16
    ldr     q26, [x3], #16

    /* Unpack lo4-8 & hi4-8 for all 4 rows */
    and     v5.16b,  v4.16b,  v30.16b
    ushr    v4.16b,  v4.16b,  #4
    sub     v5.16b,  v5.16b,  v29.16b
    sub     v4.16b,  v4.16b,  v29.16b

    and     v7.16b,  v6.16b,  v30.16b
    ushr    v6.16b,  v6.16b,  #4
    sub     v7.16b,  v7.16b,  v29.16b
    sub     v6.16b,  v6.16b,  v29.16b

    and     v25.16b, v24.16b, v30.16b
    ushr    v24.16b, v24.16b, #4
    sub     v25.16b, v25.16b, v29.16b
    sub     v24.16b, v24.16b, v29.16b

    and     v27.16b, v26.16b, v30.16b
    ushr    v26.16b, v26.16b, #4
    sub     v27.16b, v27.16b, v29.16b
    sub     v26.16b, v26.16b, v29.16b

    /* 8 independent SDOTs for maximal ILP */
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    sdot    v16.4s, v5.16b,  v0.16b
    sdot    v17.4s, v4.16b,  v1.16b
    sdot    v18.4s, v7.16b,  v0.16b
    sdot    v19.4s, v6.16b,  v1.16b
    sdot    v20.4s, v25.16b, v0.16b
    sdot    v21.4s, v24.16b, v1.16b
    sdot    v22.4s, v27.16b, v0.16b
    sdot    v23.4s, v26.16b, v1.16b

    /* Combine halves & pairwise-reduce all 4 rows in parallel (0-ULP vs 1-row) */
    add     v16.4s, v16.4s, v17.4s
    add     v18.4s, v18.4s, v19.4s
    add     v20.4s, v20.4s, v21.4s
    add     v22.4s, v22.4s, v23.4s
    addp    v16.4s, v16.4s, v18.4s
    addp    v20.4s, v20.4s, v22.4s
    addp    v16.4s, v16.4s, v20.4s
    scvtf   v16.4s, v16.4s
    fmla    v31.4s, v3.4s, v16.4s

    subs    w6, w6, #1
    b.ne    .Lq4_4r_loop

.Lq4_4r_done:
    st1     {v31.4s}, [x7]
    ret
    .size q4aud_gemv_q4_0_4row_sdot_aarch64, . - q4aud_gemv_q4_0_4row_sdot_aarch64

#endif /* __aarch64__ */
