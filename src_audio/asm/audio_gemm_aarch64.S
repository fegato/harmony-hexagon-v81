/* SPDX-License-Identifier: Apache-2.0
 *
 * audio_gemm_aarch64.S — Hand-Scheduled ARM64 I8MM (SMMLA), DOTPROD (SDOT) &
 *                        ARMv8 Crypto (SHA2) Kernels for Harmony Offline
 *                        Bilingual Audio Engine
 *
 * Strictly AAPCS64 leaf functions:
 *   - ZERO stack frames, ZERO stack spills
 *   - ZERO callee-saved clobbers (x18..x30 and v8..v15 strictly untouched!)
 *   - ZERO .rodata relocations (100% PIE / PIC / 16KB PT_LOAD safe)
 *   - Runtime guarded via AT_HWCAP2 (HWCAP2_I8MM) and AT_HWCAP (HWCAP_ASIMDDP, HWCAP_SHA2).
 *
 * Exports:
 *   1. q4aud_blk32_smmla_8x8_aarch64    — 8x8x32 SMMLA INT8 block tile (2048 MACs)
 *   2. q4aud_blk32_sdot_8x8_aarch64     — 8x8x32 SDOT INT8 block tile (2048 MACs)
 *   3. q4aud_gemv_q8_0_sdot_aarch64     — Q8_0_g32 SDOT + FP16 1-row dot product
 *   4. q4aud_gemv_q4_0_sdot_aarch64     — Q4_0_g32 nibble-unpack SDOT 1-row dot
 *   5. q4aud_gemv_q8_0_4row_sdot_aarch64 — Q8_0_g32 2x-unrolled 4-row SDOT+ADDP GEMV
 *   6. q4aud_gemv_q4_0_4row_sdot_aarch64 — Q4_0_g32 2x-unrolled 4-row SDOT+ADDP GEMV
 *   7. q4aud_gemm_smmla_8x8_nb_aarch64  — Fused nb-block 8x8 SMMLA GEMM (0 c_i32 spill)
 *   8. q4aud_gemm_sdot_8x8_nb_aarch64   — Fused nb-block 8x8 SDOT GEMM (0 c_i32 spill)
 *   9. q4aud_sha256_blocks_aarch64      — ARMv8 Crypto SHA-256 multi-block transform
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
    .arch armv8.2-a+dotprod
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
    .arch armv8.2-a+dotprod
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
 *
 * 2-block unrolled (68 B/row/iter -> 1 prefetch/cacheline) + independent FP16
 * scale loads with zip1 tree (breaks 4-deep ld1 lane-insert chain). 0-ULP exact!
 * ========================================================================= */
    .macro Q8_4ROW_ONE_BLOCK
    ldp     q0, q1, [x4], #32
    ld1r    {v2.4s}, [x5], #4

    ldr     h28, [x0], #2
    ldr     h29, [x1], #2
    ldr     h30, [x2], #2
    ldr     h3,  [x3], #2
    zip1    v28.4h, v28.4h, v29.4h
    zip1    v30.4h, v30.4h, v3.4h
    zip1    v3.2s,  v28.2s, v30.2s
    fcvtl   v3.4s,  v3.4h
    fmul    v3.4s,  v3.4s,  v2.4s

    ldp     q4,  q5,  [x0], #32
    ldp     q6,  q7,  [x1], #32
    ldp     q24, q25, [x2], #32
    ldp     q26, q27, [x3], #32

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

    add     v16.4s, v16.4s, v17.4s
    add     v18.4s, v18.4s, v19.4s
    add     v20.4s, v20.4s, v21.4s
    add     v22.4s, v22.4s, v23.4s
    addp    v16.4s, v16.4s, v18.4s
    addp    v20.4s, v20.4s, v22.4s
    addp    v16.4s, v16.4s, v20.4s
    scvtf   v16.4s, v16.4s
    fmla    v31.4s, v3.4s,  v16.4s
    .endm

    .arch armv8.2-a+dotprod
    .align 4
    .global q4aud_gemv_q8_0_4row_sdot_aarch64
    .type   q4aud_gemv_q8_0_4row_sdot_aarch64, %function
q4aud_gemv_q8_0_4row_sdot_aarch64:
    movi    v31.4s, #0                  /* 4-row FP32 accumulators = 0.0f */
    cmp     w6, #2
    b.lo    .Lq8_4r_tail

    .p2align 4
.Lq8_4r_loop2:
    prfm    pldl1strm, [x0, #272]
    prfm    pldl1strm, [x1, #272]
    prfm    pldl1strm, [x2, #272]
    prfm    pldl1strm, [x3, #272]
    prfm    pldl1keep, [x4, #192]

    Q8_4ROW_ONE_BLOCK
    Q8_4ROW_ONE_BLOCK

    subs    w6, w6, #2
    cmp     w6, #2
    b.hs    .Lq8_4r_loop2

.Lq8_4r_tail:
    cbz     w6, .Lq8_4r_done
    Q8_4ROW_ONE_BLOCK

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
    .macro Q4_4ROW_ONE_BLOCK
    ldp     q0, q1, [x4], #32
    ld1r    {v2.4s}, [x5], #4

    ldr     h16, [x0], #2
    ldr     h17, [x1], #2
    ldr     h18, [x2], #2
    ldr     h19, [x3], #2
    zip1    v16.4h, v16.4h, v17.4h
    zip1    v18.4h, v18.4h, v19.4h
    zip1    v3.2s,  v16.2s, v18.2s
    fcvtl   v3.4s,  v3.4h
    fmul    v3.4s,  v3.4s,  v2.4s

    ldr     q4,  [x0], #16
    ldr     q6,  [x1], #16
    ldr     q24, [x2], #16
    ldr     q26, [x3], #16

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

    add     v16.4s, v16.4s, v17.4s
    add     v18.4s, v18.4s, v19.4s
    add     v20.4s, v20.4s, v21.4s
    add     v22.4s, v22.4s, v23.4s
    addp    v16.4s, v16.4s, v18.4s
    addp    v20.4s, v20.4s, v22.4s
    addp    v16.4s, v16.4s, v20.4s
    scvtf   v16.4s, v16.4s
    fmla    v31.4s, v3.4s,  v16.4s
    .endm

    .arch armv8.2-a+dotprod
    .align 4
    .global q4aud_gemv_q4_0_4row_sdot_aarch64
    .type   q4aud_gemv_q4_0_4row_sdot_aarch64, %function
q4aud_gemv_q4_0_4row_sdot_aarch64:
    movi    v31.4s, #0                  /* 4-row FP32 accumulators = 0.0f */
    cbz     w6, .Lq4_4r_done
    movi    v30.16b, #0x0f              /* low-nibble mask */
    movi    v29.16b, #8                 /* zero-point = 8 */

    cmp     w6, #2
    b.lo    .Lq4_4r_tail

    .p2align 4
.Lq4_4r_loop2:
    prfm    pldl1strm, [x0, #144]
    prfm    pldl1strm, [x1, #144]
    prfm    pldl1strm, [x2, #144]
    prfm    pldl1strm, [x3, #144]
    prfm    pldl1keep, [x4, #192]

    Q4_4ROW_ONE_BLOCK
    Q4_4ROW_ONE_BLOCK

    subs    w6, w6, #2
    cmp     w6, #2
    b.hs    .Lq4_4r_loop2

.Lq4_4r_tail:
    cbz     w6, .Lq4_4r_done
    Q4_4ROW_ONE_BLOCK

.Lq4_4r_done:
    st1     {v31.4s}, [x7]
    ret
    .size q4aud_gemv_q4_0_4row_sdot_aarch64, . - q4aud_gemv_q4_0_4row_sdot_aarch64

/* =========================================================================
 * 7. void q4aud_gemm_smmla_8x8_nb_aarch64(
 *        const int8_t *a_pk [x0],    // nb * 256 B pre-packed A
 *        const float  *a_sc [x1],    // nb * 8 floats A scales
 *        const int8_t *b_pk [x2],    // nb * 256 B pre-packed B
 *        const float  *b_sc [x3],    // nb * 8 floats B scales
 *        uint32_t      nb   [w4],    // number of 32-element blocks
 *        float        *acc  [x5])    // [8][8] FP32 output (zeroed & accumulated)
 *
 * Fuses the entire nb loop in assembly: eliminates per-block bl/ret AND
 * eliminates c_i32[8][8] stack store+reload (32 128-bit memory ops/block!).
 * Strictly 0-ULP identical to per-block blk32_smmla + C float epilogue.
 * ========================================================================= */
    .arch armv8.2-a+dotprod+i8mm
    .align 4
    .global q4aud_gemm_smmla_8x8_nb_aarch64
    .type   q4aud_gemm_smmla_8x8_nb_aarch64, %function
q4aud_gemm_smmla_8x8_nb_aarch64:
    /* Zero acc[8][8] (256 B) */
    movi    v0.4s, #0
    mov     x6, x5
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6]
    cbz     w4, .Lsmmla_nb_done

    .p2align 4
.Lsmmla_nb_blk:
    prfm    pldl1keep, [x0, #512]
    prfm    pldl1keep, [x2, #512]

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
.Lsmmla_nb_k8:
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    ldp     q4, q5, [x2], #32
    ldp     q6, q7, [x2], #32

    smmla   v16.4s, v0.16b, v4.16b
    smmla   v17.4s, v0.16b, v5.16b
    smmla   v18.4s, v0.16b, v6.16b
    smmla   v19.4s, v0.16b, v7.16b

    smmla   v20.4s, v1.16b, v4.16b
    smmla   v21.4s, v1.16b, v5.16b
    smmla   v22.4s, v1.16b, v6.16b
    smmla   v23.4s, v1.16b, v7.16b

    smmla   v24.4s, v2.16b, v4.16b
    smmla   v25.4s, v2.16b, v5.16b
    smmla   v26.4s, v2.16b, v6.16b
    smmla   v27.4s, v2.16b, v7.16b

    smmla   v28.4s, v3.16b, v4.16b
    smmla   v29.4s, v3.16b, v5.16b
    smmla   v30.4s, v3.16b, v6.16b
    smmla   v31.4s, v3.16b, v7.16b

    subs    w9, w9, #1
    b.ne    .Lsmmla_nb_k8

    /* Direct in-register unpack + scale + fmla into acc[8][8] */
    ldp     q6, q7, [x3], #32           /* b_sc[0..3], b_sc[4..7] */
    mov     x6, x5

    /* Row pair 0 (rows 0..1) */
    trn1    v0.2d, v16.2d, v17.2d
    trn1    v1.2d, v18.2d, v19.2d
    trn2    v2.2d, v16.2d, v17.2d
    trn2    v3.2d, v18.2d, v19.2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v4.4s}, [x1], #4
    fmul    v5.4s, v6.4s, v4.4s
    fmul    v4.4s, v7.4s, v4.4s
    ldp     q16, q17, [x6]
    fmla    v16.4s, v5.4s, v0.4s
    fmla    v17.4s, v4.4s, v1.4s
    stp     q16, q17, [x6], #32
    ld1r    {v4.4s}, [x1], #4
    fmul    v5.4s, v6.4s, v4.4s
    fmul    v4.4s, v7.4s, v4.4s
    ldp     q18, q19, [x6]
    fmla    v18.4s, v5.4s, v2.4s
    fmla    v19.4s, v4.4s, v3.4s
    stp     q18, q19, [x6], #32

    /* Row pair 1 (rows 2..3) */
    trn1    v0.2d, v20.2d, v21.2d
    trn1    v1.2d, v22.2d, v23.2d
    trn2    v2.2d, v20.2d, v21.2d
    trn2    v3.2d, v22.2d, v23.2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v4.4s}, [x1], #4
    fmul    v5.4s, v6.4s, v4.4s
    fmul    v4.4s, v7.4s, v4.4s
    ldp     q20, q21, [x6]
    fmla    v20.4s, v5.4s, v0.4s
    fmla    v21.4s, v4.4s, v1.4s
    stp     q20, q21, [x6], #32
    ld1r    {v4.4s}, [x1], #4
    fmul    v5.4s, v6.4s, v4.4s
    fmul    v4.4s, v7.4s, v4.4s
    ldp     q22, q23, [x6]
    fmla    v22.4s, v5.4s, v2.4s
    fmla    v23.4s, v4.4s, v3.4s
    stp     q22, q23, [x6], #32

    /* Row pair 2 (rows 4..5) */
    trn1    v0.2d, v24.2d, v25.2d
    trn1    v1.2d, v26.2d, v27.2d
    trn2    v2.2d, v24.2d, v25.2d
    trn2    v3.2d, v26.2d, v27.2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v4.4s}, [x1], #4
    fmul    v5.4s, v6.4s, v4.4s
    fmul    v4.4s, v7.4s, v4.4s
    ldp     q24, q25, [x6]
    fmla    v24.4s, v5.4s, v0.4s
    fmla    v25.4s, v4.4s, v1.4s
    stp     q24, q25, [x6], #32
    ld1r    {v4.4s}, [x1], #4
    fmul    v5.4s, v6.4s, v4.4s
    fmul    v4.4s, v7.4s, v4.4s
    ldp     q26, q27, [x6]
    fmla    v26.4s, v5.4s, v2.4s
    fmla    v27.4s, v4.4s, v3.4s
    stp     q26, q27, [x6], #32

    /* Row pair 3 (rows 6..7) */
    trn1    v0.2d, v28.2d, v29.2d
    trn1    v1.2d, v30.2d, v31.2d
    trn2    v2.2d, v28.2d, v29.2d
    trn2    v3.2d, v30.2d, v31.2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v4.4s}, [x1], #4
    fmul    v5.4s, v6.4s, v4.4s
    fmul    v4.4s, v7.4s, v4.4s
    ldp     q28, q29, [x6]
    fmla    v28.4s, v5.4s, v0.4s
    fmla    v29.4s, v4.4s, v1.4s
    stp     q28, q29, [x6], #32
    ld1r    {v4.4s}, [x1], #4
    fmul    v5.4s, v6.4s, v4.4s
    fmul    v4.4s, v7.4s, v4.4s
    ldp     q30, q31, [x6]
    fmla    v30.4s, v5.4s, v2.4s
    fmla    v31.4s, v4.4s, v3.4s
    stp     q30, q31, [x6]

    subs    w4, w4, #1
    b.ne    .Lsmmla_nb_blk

.Lsmmla_nb_done:
    ret
    .size q4aud_gemm_smmla_8x8_nb_aarch64, . - q4aud_gemm_smmla_8x8_nb_aarch64

/* =========================================================================
 * 8. void q4aud_gemm_sdot_8x8_nb_aarch64(
 *        const int8_t *a_pk [x0],    // nb * 256 B pre-packed A (sdot layout)
 *        const float  *a_sc [x1],    // nb * 8 floats A scales
 *        const int8_t *b_pk [x2],    // nb * 256 B pre-packed B (sdot layout)
 *        const float  *b_sc [x3],    // nb * 8 floats B scales
 *        uint32_t      nb   [w4],    // number of 32-element blocks
 *        float        *acc  [x5])    // [8][8] FP32 output (zeroed & accumulated)
 * ========================================================================= */
    .macro SDOT_NB_ROW v_lo, v_hi, q_lo, q_hi
    scvtf   v0.4s, \v_lo\().4s
    scvtf   v1.4s, \v_hi\().4s
    ld1r    {v4.4s}, [x1], #4
    fmul    v5.4s, v6.4s, v4.4s
    fmul    v4.4s, v7.4s, v4.4s
    ldp     \q_lo, \q_hi, [x6]
    fmla    \v_lo\().4s, v5.4s, v0.4s
    fmla    \v_hi\().4s, v4.4s, v1.4s
    stp     \q_lo, \q_hi, [x6], #32
    .endm

    .arch armv8.2-a+dotprod
    .align 4
    .global q4aud_gemm_sdot_8x8_nb_aarch64
    .type   q4aud_gemm_sdot_8x8_nb_aarch64, %function
q4aud_gemm_sdot_8x8_nb_aarch64:
    movi    v0.4s, #0
    mov     x6, x5
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6], #32
    stp     q0, q0, [x6]
    cbz     w4, .Lsdot_nb_done

    .p2align 4
.Lsdot_nb_blk:
    prfm    pldl1keep, [x0, #512]
    prfm    pldl1keep, [x2, #512]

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
.Lsdot_nb_k4:
    ldp     q0, q1, [x0], #32
    ldp     q4, q5, [x2], #32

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
    b.ne    .Lsdot_nb_k4

    ldp     q6, q7, [x3], #32
    mov     x6, x5
    SDOT_NB_ROW v16, v17, q16, q17
    SDOT_NB_ROW v18, v19, q18, q19
    SDOT_NB_ROW v20, v21, q20, q21
    SDOT_NB_ROW v22, v23, q22, q23
    SDOT_NB_ROW v24, v25, q24, q25
    SDOT_NB_ROW v26, v27, q26, q27
    SDOT_NB_ROW v28, v29, q28, q29
    SDOT_NB_ROW v30, v31, q30, q31

    subs    w4, w4, #1
    b.ne    .Lsdot_nb_blk

.Lsdot_nb_done:
    ret
    .size q4aud_gemm_sdot_8x8_nb_aarch64, . - q4aud_gemm_sdot_8x8_nb_aarch64

/* =========================================================================
 * 9. void q4aud_sha256_blocks_aarch64(
 *        uint32_t       state[8] [x0],
 *        const uint8_t *data     [x1],
 *        size_t         n_blocks [x2],
 *        const uint32_t k_tab[64][x3])
 *
 * ARMv8 Crypto (HWCAP_SHA2) FIPS 180-4 SHA-256 multi-block transform.
 * Zero .rodata relocations, zero stack frame, zero callee-saved clobbers.
 * ========================================================================= */
    .macro SHA256_STEP_4R m0, m1, m2, m3, do_sched
    ld1     {v4.4s}, [x4], #16
    add     v4.4s, v4.4s, \m0\().4s
    mov     v20.16b, v18.16b
    sha256h q18, q19, v4.4s
    sha256h2 q19, q20, v4.4s
    .if \do_sched
    sha256su0 \m0\().4s, \m1\().4s
    sha256su1 \m0\().4s, \m2\().4s, \m3\().4s
    .endif
    .endm

    .arch armv8-a+crypto
    .align 4
    .global q4aud_sha256_blocks_aarch64
    .type   q4aud_sha256_blocks_aarch64, %function
q4aud_sha256_blocks_aarch64:
    cbz     x2, .Lsha256_done
    ld1     {v16.4s, v17.4s}, [x0]

    .p2align 4
.Lsha256_blk_loop:
    prfm    pldl1strm, [x1, #256]
    ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x1], #64
    rev32   v0.16b, v0.16b
    rev32   v1.16b, v1.16b
    rev32   v2.16b, v2.16b
    rev32   v3.16b, v3.16b

    mov     v18.16b, v16.16b
    mov     v19.16b, v17.16b
    mov     x4, x3

    /* Rounds 0..15 */
    SHA256_STEP_4R v0, v1, v2, v3, 1
    SHA256_STEP_4R v1, v2, v3, v0, 1
    SHA256_STEP_4R v2, v3, v0, v1, 1
    SHA256_STEP_4R v3, v0, v1, v2, 1

    /* Rounds 16..31 */
    SHA256_STEP_4R v0, v1, v2, v3, 1
    SHA256_STEP_4R v1, v2, v3, v0, 1
    SHA256_STEP_4R v2, v3, v0, v1, 1
    SHA256_STEP_4R v3, v0, v1, v2, 1

    /* Rounds 32..47 */
    SHA256_STEP_4R v0, v1, v2, v3, 1
    SHA256_STEP_4R v1, v2, v3, v0, 1
    SHA256_STEP_4R v2, v3, v0, v1, 1
    SHA256_STEP_4R v3, v0, v1, v2, 1

    /* Rounds 48..63 (no further message schedule needed) */
    SHA256_STEP_4R v0, v1, v2, v3, 0
    SHA256_STEP_4R v1, v2, v3, v0, 0
    SHA256_STEP_4R v2, v3, v0, v1, 0
    SHA256_STEP_4R v3, v0, v1, v2, 0

    add     v16.4s, v16.4s, v18.4s
    add     v17.4s, v17.4s, v19.4s
    subs    x2, x2, #1
    b.ne    .Lsha256_blk_loop

    st1     {v16.4s, v17.4s}, [x0]
.Lsha256_done:
    ret
    .size q4aud_sha256_blocks_aarch64, . - q4aud_sha256_blocks_aarch64

#endif /* __aarch64__ */
