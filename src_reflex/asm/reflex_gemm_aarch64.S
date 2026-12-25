/* SPDX-License-Identifier: Apache-2.0
 *
 * reflex_gemm_aarch64.S — Hand-Scheduled ARM64 I8MM (SMMLA) & DOTPROD (SDOT)
 *                         W4A8 / Q8 GEMM, GEMV & HW SHA-256 Microkernels
 *
 * Strictly AAPCS64 leaf functions:
 *   - ZERO stack frames, ZERO stack spills
 *   - ZERO callee-saved clobbers (x18..x30 and v8..v15 strictly untouched!)
 *   - ZERO .rodata relocations (100% PIE / PIC / 16KB PT_LOAD safe)
 *   - Runtime guarded via AT_HWCAP2 (HWCAP2_I8MM) and AT_HWCAP (HWCAP_ASIMDDP / HWCAP_SHA2).
 *
 * Exports:
 *   1. q4rf_gemm_i8_smmla_aarch64   — ARMv8.6-A +i8mm 8x8x8 SMMLA (512 MACs/iter, optional accum)
 *   2. q4rf_gemm_i8_sdot_aarch64    — ARMv8.2-A +dotprod 8x8x4 SDOT (256 MACs/iter, optional accum)
 *   3. q4rf_gemv_q8_sdot_aarch64    — Decode M=1 4-row-parallel Q8_ROW SDOT GEMV
 *   4. q4rf_gemv_w4g64_sdot_aarch64 — Decode M=1 4-row-parallel W4_G64 (group-64) W4A8 SDOT GEMV
 *   5. q4rf_gemv_q4_0_sdot_aarch64  — Decode M=1 4-row-parallel Q4_0 (group-32) W4A8 SDOT GEMV
 *   6. q4rf_sha256_blocks_arm64     — ARMv8-A +crypto hardware SHA-256 block compression
 */
#if defined(__aarch64__)

    .text
    .align 4

/* =========================================================================
 * 1. void q4rf_gemm_i8_smmla_aarch64(
 *        const int8_t *a_pack [x0],  // [k_blk8][4][16B]: 2x8 row-pairs
 *        const int8_t *b_pack [x1],  // [k_blk8][4][16B]: 2x8 col-pairs
 *        float        *c_out  [x2],  // [8, ldc_floats] FP32
 *        uint32_t      k_blk8 [w3],  // K_pad / 8
 *        size_t        ldc    [x4],  // row stride in floats
 *        const float  *a_sc   [x5],  // [8] per-row activation scale
 *        const float  *b_sc   [x6],  // [8] per-col weight scale
 *        uint32_t      accum  [w7])  // 0 = store, != 0 = add to existing c_out
 * ========================================================================= */
    .arch armv8.2-a+dotprod+i8mm
    .global q4rf_gemm_i8_smmla_aarch64
    .type   q4rf_gemm_i8_smmla_aarch64, %function
q4rf_gemm_i8_smmla_aarch64:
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

    cbz     w3, .Lrf_smmla_epi

    .p2align 4
.Lrf_smmla_kloop:
    prfm    pldl1keep, [x0, #256]
    prfm    pldl1keep, [x1, #256]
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

    subs    w3, w3, #1
    b.ne    .Lrf_smmla_kloop

.Lrf_smmla_epi:
    lsl     x9, x4, #2
    ldp     q4, q5, [x6]
    cbnz    w7, .Lrf_smmla_acc

    /* --- Store path (accum == 0) --- */
.macro RF_SMMLA_STORE_PAIR r0, r1, r2, r3, adv
    trn1    v0.2d, \r0\().2d, \r1\().2d
    trn1    v1.2d, \r2\().2d, \r3\().2d
    trn2    v2.2d, \r0\().2d, \r1\().2d
    trn2    v3.2d, \r2\().2d, \r3\().2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v6.4s}, [x5], #4
.if \adv
    ld1r    {v7.4s}, [x5], #4
.else
    ld1r    {v7.4s}, [x5]
.endif
    fmul    \r0\().4s, v4.4s, v6.4s
    fmul    \r1\().4s, v5.4s, v6.4s
    fmul    \r2\().4s, v4.4s, v7.4s
    fmul    \r3\().4s, v5.4s, v7.4s
    fmul    v0.4s, v0.4s, \r0\().4s
    fmul    v1.4s, v1.4s, \r1\().4s
    fmul    v2.4s, v2.4s, \r2\().4s
    fmul    v3.4s, v3.4s, \r3\().4s
    stp     q0, q1, [x2]
    add     x2, x2, x9
    stp     q2, q3, [x2]
    add     x2, x2, x9
.endm

    RF_SMMLA_STORE_PAIR v16, v17, v18, v19, 4
    RF_SMMLA_STORE_PAIR v20, v21, v22, v23, 4
    RF_SMMLA_STORE_PAIR v24, v25, v26, v27, 4
    RF_SMMLA_STORE_PAIR v28, v29, v30, v31, 0
    ret

.Lrf_smmla_acc:
    /* --- Accumulate path (accum != 0) --- */
.macro RF_SMMLA_ACC_PAIR r0, r1, r2, r3, adv
    trn1    v0.2d, \r0\().2d, \r1\().2d
    trn1    v1.2d, \r2\().2d, \r3\().2d
    trn2    v2.2d, \r0\().2d, \r1\().2d
    trn2    v3.2d, \r2\().2d, \r3\().2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v6.4s}, [x5], #4
.if \adv
    ld1r    {v7.4s}, [x5], #4
.else
    ld1r    {v7.4s}, [x5]
.endif
    fmul    \r0\().4s, v4.4s, v6.4s
    fmul    \r1\().4s, v5.4s, v6.4s
    fmul    \r2\().4s, v4.4s, v7.4s
    fmul    \r3\().4s, v5.4s, v7.4s
    ldp     q6, q7, [x2]
    fmla    v6.4s, v0.4s, \r0\().4s
    fmla    v7.4s, v1.4s, \r1\().4s
    stp     q6, q7, [x2]
    add     x2, x2, x9
    ldp     q6, q7, [x2]
    fmla    v6.4s, v2.4s, \r2\().4s
    fmla    v7.4s, v3.4s, \r3\().4s
    stp     q6, q7, [x2]
    add     x2, x2, x9
.endm

    RF_SMMLA_ACC_PAIR v16, v17, v18, v19, 4
    RF_SMMLA_ACC_PAIR v20, v21, v22, v23, 4
    RF_SMMLA_ACC_PAIR v24, v25, v26, v27, 4
    RF_SMMLA_ACC_PAIR v28, v29, v30, v31, 0
    ret
    .size q4rf_gemm_i8_smmla_aarch64, . - q4rf_gemm_i8_smmla_aarch64

/* =========================================================================
 * 2. void q4rf_gemm_i8_sdot_aarch64(
 *        const int8_t *a_pack [x0],  // [k_blk4][2][16B]: 4x4 row-groups
 *        const int8_t *b_pack [x1],  // [k_blk4][2][16B]: 4x4 col-groups
 *        float        *c_out  [x2],  // [8, ldc_floats] FP32
 *        uint32_t      k_blk4 [w3],  // K_pad / 4
 *        size_t        ldc    [x4],  // row stride in floats
 *        const float  *a_sc   [x5],  // [8] per-row activation scale
 *        const float  *b_sc   [x6],  // [8] per-col weight scale
 *        uint32_t      accum  [w7])  // 0 = store, != 0 = add to existing c_out
 * ========================================================================= */
    .arch armv8.2-a+dotprod
    .align 4
    .global q4rf_gemm_i8_sdot_aarch64
    .type   q4rf_gemm_i8_sdot_aarch64, %function
q4rf_gemm_i8_sdot_aarch64:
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

    cbz     w3, .Lrf_sdot_epi

    .p2align 4
.Lrf_sdot_kloop:
    prfm    pldl1keep, [x0, #128]
    prfm    pldl1keep, [x1, #128]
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

    subs    w3, w3, #1
    b.ne    .Lrf_sdot_kloop

.Lrf_sdot_epi:
    lsl     x9, x4, #2
    ldp     q4, q5, [x6]
    cbnz    w7, .Lrf_sdot_acc

.macro RF_SDOT_STORE_ROW ia, ib, adv
.if \adv
    ld1r    {v0.4s}, [x5], #4
.else
    ld1r    {v0.4s}, [x5]
.endif
    scvtf   v\ia\().4s, v\ia\().4s
    scvtf   v\ib\().4s, v\ib\().4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v\ia\().4s, v\ia\().4s, v1.4s
    fmul    v\ib\().4s, v\ib\().4s, v2.4s
    stp     q\ia, q\ib, [x2]
    add     x2, x2, x9
.endm

    RF_SDOT_STORE_ROW 16, 17, 4
    RF_SDOT_STORE_ROW 18, 19, 4
    RF_SDOT_STORE_ROW 20, 21, 4
    RF_SDOT_STORE_ROW 22, 23, 4
    RF_SDOT_STORE_ROW 24, 25, 4
    RF_SDOT_STORE_ROW 26, 27, 4
    RF_SDOT_STORE_ROW 28, 29, 4
    RF_SDOT_STORE_ROW 30, 31, 0
    ret

.Lrf_sdot_acc:
.macro RF_SDOT_ACC_ROW ra, rb, adv
.if \adv
    ld1r    {v0.4s}, [x5], #4
.else
    ld1r    {v0.4s}, [x5]
.endif
    scvtf   \ra\().4s, \ra\().4s
    scvtf   \rb\().4s, \rb\().4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    ldp     q6, q7, [x2]
    fmla    v6.4s, \ra\().4s, v1.4s
    fmla    v7.4s, \rb\().4s, v2.4s
    stp     q6, q7, [x2]
    add     x2, x2, x9
.endm

    RF_SDOT_ACC_ROW v16, v17, 4
    RF_SDOT_ACC_ROW v18, v19, 4
    RF_SDOT_ACC_ROW v20, v21, 4
    RF_SDOT_ACC_ROW v22, v23, 4
    RF_SDOT_ACC_ROW v24, v25, 4
    RF_SDOT_ACC_ROW v26, v27, 4
    RF_SDOT_ACC_ROW v28, v29, 4
    RF_SDOT_ACC_ROW v30, v31, 0
    ret
    .size q4rf_gemm_i8_sdot_aarch64, . - q4rf_gemm_i8_sdot_aarch64

/* =========================================================================
 * 3. void q4rf_gemv_q8_sdot_aarch64(
 *        const int8_t *w_base     [x0],  // row 0 base (4 rows at stride row_stride)
 *        size_t        row_stride [x1],  // stride between weight rows in bytes
 *        const int8_t *x_q8       [x2],  // quantized activation [k_blk16 * 16]
 *        uint32_t      k_blk16    [w3],  // K / 16 (multiple of 16)
 *        float         a_scale    [s0],  // activation scale
 *        const float  *b_scales4  [x4],  // [4] per-row weight scales
 *        float        *out4       [x5],  // [4] FP32 output
 *        uint32_t      accum      [w6])  // 0 = store, != 0 = add to out4
 * ========================================================================= */
    .arch armv8.2-a+dotprod
    .align 4
    .global q4rf_gemv_q8_sdot_aarch64
    .type   q4rf_gemv_q8_sdot_aarch64, %function
q4rf_gemv_q8_sdot_aarch64:
    mov     x9,  x0
    add     x10, x9,  x1
    add     x11, x10, x1
    add     x12, x11, x1

    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    dup     v24.4s, v0.s[0]             /* save a_scale across loop */

    cbz     w3, .Lrf_q8v_epi

    /* 2x K-unrolled fast loop: 32 bytes/row/iter via LDP (halves branch & prefetch overhead) */
    cmp     w3, #2
    b.lo    .Lrf_q8v_tail

    .p2align 4
.Lrf_q8v_loop32:
    prfm    pldl1strm, [x9,  #256]
    prfm    pldl1strm, [x10, #256]
    prfm    pldl1strm, [x11, #256]
    prfm    pldl1strm, [x12, #256]
    ldp     q0, q1, [x2],  #32
    ldp     q2, q3, [x9],  #32
    ldp     q4, q5, [x10], #32
    sdot    v16.4s, v2.16b, v0.16b
    sdot    v16.4s, v3.16b, v1.16b
    ldp     q6, q7, [x11], #32
    sdot    v17.4s, v4.16b, v0.16b
    sdot    v17.4s, v5.16b, v1.16b
    ldp     q2, q3, [x12], #32
    sdot    v18.4s, v6.16b, v0.16b
    sdot    v18.4s, v7.16b, v1.16b
    sdot    v19.4s, v2.16b, v0.16b
    sdot    v19.4s, v3.16b, v1.16b

    sub     w3, w3, #2
    cmp     w3, #2
    b.hs    .Lrf_q8v_loop32
    cbz     w3, .Lrf_q8v_epi

.Lrf_q8v_tail:
    ldr     q1, [x2],  #16
    ldr     q2, [x9],  #16
    ldr     q3, [x10], #16
    ldr     q4, [x11], #16
    ldr     q5, [x12], #16

    sdot    v16.4s, v2.16b, v1.16b
    sdot    v17.4s, v3.16b, v1.16b
    sdot    v18.4s, v4.16b, v1.16b
    sdot    v19.4s, v5.16b, v1.16b

.Lrf_q8v_epi:
    addp    v16.4s, v16.4s, v17.4s
    addp    v18.4s, v18.4s, v19.4s
    addp    v16.4s, v16.4s, v18.4s      /* [sum0, sum1, sum2, sum3] */
    scvtf   v16.4s, v16.4s
    ldr     q20, [x4]                   /* b_scales4[0..3] */
    fmul    v20.4s, v20.4s, v24.4s
    cbnz    w6, .Lrf_q8v_acc
    fmul    v16.4s, v16.4s, v20.4s
    str     q16, [x5]
    ret
.Lrf_q8v_acc:
    ldr     q21, [x5]
    fmla    v21.4s, v16.4s, v20.4s
    str     q21, [x5]
    ret
    .size q4rf_gemv_q8_sdot_aarch64, . - q4rf_gemv_q8_sdot_aarch64

/* =========================================================================
 * 4. void q4rf_gemv_w4g64_sdot_aarch64(
 *        const uint8_t *w_base           [x0], // 4 rows of W4_G64 (34B/grp)
 *        size_t         row_stride_bytes [x1], // n_groups64 * 34
 *        const int8_t  *x_q8             [x2], // [n_groups64 * 64] per-group Q8
 *        const float   *x_scales         [x3], // [n_groups64] per-group FP32 scale
 *        uint32_t       n_groups64       [w4], // K / 64
 *        float         *out4             [x5], // [4] FP32 output
 *        uint32_t       accum            [w6]) // 0 = store, != 0 = add to out4
 *
 * Unpacks 4 rows x 64 signed 4-bit weights purely in NEON registers (ZERO
 * scratch writes!) and dots via SDOT + single 4-lane FCVTL FP16 scale FMA.
 * ========================================================================= */
    .arch armv8.2-a+dotprod
    .align 4
    .global q4rf_gemv_w4g64_sdot_aarch64
    .type   q4rf_gemv_w4g64_sdot_aarch64, %function
q4rf_gemv_w4g64_sdot_aarch64:
    mov     x9,  x0
    add     x10, x9,  x1
    add     x11, x10, x1
    add     x12, x11, x1

    movi    v16.4s, #0                  /* FP32 accumulators [row0..row3] */
    movi    v6.16b, #0x0f               /* low-nibble mask */
    movi    v7.16b, #0x08               /* signed offset 8 */

    cbz     w4, .Lrf_w4g64_epi

    .p2align 4
.Lrf_w4g64_loop:
    prfm    pldl1strm, [x9,  #136]
    prfm    pldl1strm, [x10, #136]
    prfm    pldl1strm, [x11, #136]
    prfm    pldl1strm, [x12, #136]

    /* Preload scales & first two row payloads to overlap memory latency with ALU/SDOT
     * (uses strictly caller-saved v17..v19, v24..v25, v27; v8..v15 untouched!) */
    ldp     q0, q1, [x2], #32           /* x_q8[0..31] */
    ldp     q2, q3, [x2], #32           /* x_q8[32..63] */
    ld1r    {v26.4s}, [x3], #4          /* [a_sc, a_sc, a_sc, a_sc] */
    ldrh    w13, [x9],  #2
    ldrh    w14, [x10], #2
    ldrh    w15, [x11], #2
    ldrh    w16, [x12], #2
    ldp     q4,  q5,  [x9],  #32        /* Row 0 nibbles */
    ldp     q17, q18, [x10], #32        /* Row 1 nibbles (overlapped!) */
    ins     v20.h[0], w13
    ins     v20.h[1], w14
    ins     v20.h[2], w15
    ins     v20.h[3], w16

    /* Row 0 unpack + SDOT while Row 2 loads */
    movi    v28.4s, #0
    and     v22.16b, v4.16b, v6.16b
    and     v23.16b, v5.16b, v6.16b
    sub     v22.16b, v22.16b, v7.16b
    sub     v23.16b, v23.16b, v7.16b
    ldp     q24, q25, [x11], #32        /* Row 2 nibbles */
    sdot    v28.4s, v22.16b, v0.16b
    sdot    v28.4s, v23.16b, v1.16b
    ushr    v22.16b, v4.16b, #4
    ushr    v23.16b, v5.16b, #4
    sub     v22.16b, v22.16b, v7.16b
    sub     v23.16b, v23.16b, v7.16b
    sdot    v28.4s, v22.16b, v2.16b
    sdot    v28.4s, v23.16b, v3.16b

    /* Row 1 unpack + SDOT while Row 3 loads */
    movi    v29.4s, #0
    and     v22.16b, v17.16b, v6.16b
    and     v23.16b, v18.16b, v6.16b
    sub     v22.16b, v22.16b, v7.16b
    sub     v23.16b, v23.16b, v7.16b
    ldp     q4,  q5,  [x12], #32        /* Row 3 nibbles */
    sdot    v29.4s, v22.16b, v0.16b
    sdot    v29.4s, v23.16b, v1.16b
    ushr    v22.16b, v17.16b, #4
    ushr    v23.16b, v18.16b, #4
    sub     v22.16b, v22.16b, v7.16b
    sub     v23.16b, v23.16b, v7.16b
    sdot    v29.4s, v22.16b, v2.16b
    sdot    v29.4s, v23.16b, v3.16b

    /* Row 2 unpack + SDOT */
    movi    v30.4s, #0
    and     v22.16b, v24.16b, v6.16b
    and     v23.16b, v25.16b, v6.16b
    sub     v22.16b, v22.16b, v7.16b
    sub     v23.16b, v23.16b, v7.16b
    sdot    v30.4s, v22.16b, v0.16b
    sdot    v30.4s, v23.16b, v1.16b
    ushr    v22.16b, v24.16b, #4
    ushr    v23.16b, v25.16b, #4
    sub     v22.16b, v22.16b, v7.16b
    sub     v23.16b, v23.16b, v7.16b
    sdot    v30.4s, v22.16b, v2.16b
    sdot    v30.4s, v23.16b, v3.16b

    /* Row 3 unpack + SDOT */
    movi    v31.4s, #0
    and     v22.16b, v4.16b, v6.16b
    and     v23.16b, v5.16b, v6.16b
    sub     v22.16b, v22.16b, v7.16b
    sub     v23.16b, v23.16b, v7.16b
    sdot    v31.4s, v22.16b, v0.16b
    sdot    v31.4s, v23.16b, v1.16b
    ushr    v22.16b, v4.16b, #4
    ushr    v23.16b, v5.16b, #4
    sub     v22.16b, v22.16b, v7.16b
    sub     v23.16b, v23.16b, v7.16b
    sdot    v31.4s, v22.16b, v2.16b
    sdot    v31.4s, v23.16b, v3.16b

    /* Reduce 4 rows simultaneously -> 4-lane FP32 FMA */
    addp    v28.4s, v28.4s, v29.4s
    addp    v30.4s, v30.4s, v31.4s
    addp    v28.4s, v28.4s, v30.4s
    scvtf   v28.4s, v28.4s
    fcvtl   v21.4s, v20.4h              /* 4x fp16 weight scales -> 4x fp32 */
    fmul    v21.4s, v21.4s, v26.4s
    fmla    v16.4s, v28.4s, v21.4s

    subs    w4, w4, #1
    b.ne    .Lrf_w4g64_loop

.Lrf_w4g64_epi:
    cbnz    w6, .Lrf_w4g64_acc
    str     q16, [x5]
    ret
.Lrf_w4g64_acc:
    ldr     q17, [x5]
    fadd    v17.4s, v17.4s, v16.4s
    str     q17, [x5]
    ret
    .size q4rf_gemv_w4g64_sdot_aarch64, . - q4rf_gemv_w4g64_sdot_aarch64

/* =========================================================================
 * 5. void q4rf_gemv_q4_0_sdot_aarch64(
 *        const uint8_t *w_base           [x0], // 4 rows of Q4_0 (18B/grp)
 *        size_t         row_stride_bytes [x1], // n_groups32 * 18
 *        const int8_t  *x_q8             [x2], // [n_groups32 * 32] per-group Q8
 *        const float   *x_scales         [x3], // [n_groups32] per-group FP32 scale
 *        uint32_t       n_groups32       [w4], // K / 32
 *        float         *out4             [x5], // [4] FP32 output
 *        uint32_t       accum            [w6]) // 0 = store, != 0 = add to out4
 * ========================================================================= */
    .arch armv8.2-a+dotprod
    .align 4
    .global q4rf_gemv_q4_0_sdot_aarch64
    .type   q4rf_gemv_q4_0_sdot_aarch64, %function
q4rf_gemv_q4_0_sdot_aarch64:
    mov     x9,  x0
    add     x10, x9,  x1
    add     x11, x10, x1
    add     x12, x11, x1

    movi    v16.4s, #0
    movi    v6.16b, #0x0f
    movi    v7.16b, #0x08

    cbz     w4, .Lrf_q4_0_epi

    .p2align 4
.Lrf_q4_0_loop:
    prfm    pldl1strm, [x9,  #72]
    prfm    pldl1strm, [x10, #72]
    prfm    pldl1strm, [x11, #72]
    prfm    pldl1strm, [x12, #72]

    /* Preload all 4 scales & 4 row payloads up-front to hide load latency (v8..v15 untouched!) */
    ldp     q0, q1, [x2], #32           /* x_q8[0..15], x_q8[16..31] */
    ld1r    {v26.4s}, [x3], #4
    ldrh    w13, [x9],  #2
    ldrh    w14, [x10], #2
    ldrh    w15, [x11], #2
    ldrh    w16, [x12], #2
    ldr     q2,  [x9],  #16             /* Row 0 nibbles */
    ldr     q3,  [x10], #16             /* Row 1 nibbles */
    ldr     q4,  [x11], #16             /* Row 2 nibbles */
    ldr     q5,  [x12], #16             /* Row 3 nibbles */
    ins     v20.h[0], w13
    ins     v20.h[1], w14
    ins     v20.h[2], w15
    ins     v20.h[3], w16

    /* Row 0 */
    movi    v28.4s, #0
    and     v22.16b, v2.16b, v6.16b
    ushr    v23.16b, v2.16b, #4
    sub     v22.16b, v22.16b, v7.16b
    sub     v23.16b, v23.16b, v7.16b
    sdot    v28.4s, v22.16b, v0.16b
    sdot    v28.4s, v23.16b, v1.16b

    /* Row 1 */
    movi    v29.4s, #0
    and     v24.16b, v3.16b, v6.16b
    ushr    v25.16b, v3.16b, #4
    sub     v24.16b, v24.16b, v7.16b
    sub     v25.16b, v25.16b, v7.16b
    sdot    v29.4s, v24.16b, v0.16b
    sdot    v29.4s, v25.16b, v1.16b

    /* Row 2 */
    movi    v30.4s, #0
    and     v22.16b, v4.16b, v6.16b
    ushr    v23.16b, v4.16b, #4
    sub     v22.16b, v22.16b, v7.16b
    sub     v23.16b, v23.16b, v7.16b
    sdot    v30.4s, v22.16b, v0.16b
    sdot    v30.4s, v23.16b, v1.16b

    /* Row 3 */
    movi    v31.4s, #0
    and     v24.16b, v5.16b, v6.16b
    ushr    v25.16b, v5.16b, #4
    sub     v24.16b, v24.16b, v7.16b
    sub     v25.16b, v25.16b, v7.16b
    sdot    v31.4s, v24.16b, v0.16b
    sdot    v31.4s, v25.16b, v1.16b

    addp    v28.4s, v28.4s, v29.4s
    addp    v30.4s, v30.4s, v31.4s
    addp    v28.4s, v28.4s, v30.4s
    scvtf   v28.4s, v28.4s
    fcvtl   v21.4s, v20.4h
    fmul    v21.4s, v21.4s, v26.4s
    fmla    v16.4s, v28.4s, v21.4s

    subs    w4, w4, #1
    b.ne    .Lrf_q4_0_loop

.Lrf_q4_0_epi:
    cbnz    w6, .Lrf_q4_0_acc
    str     q16, [x5]
    ret
.Lrf_q4_0_acc:
    ldr     q17, [x5]
    fadd    v17.4s, v17.4s, v16.4s
    str     q17, [x5]
    ret
    .size q4rf_gemv_q4_0_sdot_aarch64, . - q4rf_gemv_q4_0_sdot_aarch64

/* =========================================================================
 * 6. void q4rf_sha256_blocks_arm64(
 *        uint32_t       state[8] [x0],
 *        const uint8_t *data     [x1],
 *        size_t         nblocks  [x2],
 *        const uint32_t k_tbl[64][x3])
 * ========================================================================= */
.macro RF_SHA256_SCHED m0, m1, m2, m3, kreg
    add       v20.4s, \m0\().4s, \kreg\().4s
    mov       v21.16b, v0.16b
    sha256h   q0, q1, v20.4s
    sha256h2  q1, q21, v20.4s
    sha256su0 \m0\().4s, \m1\().4s
    sha256su1 \m0\().4s, \m2\().4s, \m3\().4s
.endm

.macro RF_SHA256_FINAL m0, kreg
    add       v20.4s, \m0\().4s, \kreg\().4s
    mov       v21.16b, v0.16b
    sha256h   q0, q1, v20.4s
    sha256h2  q1, q21, v20.4s
.endm

    .arch armv8.2-a+crypto
    .align 4
    .global q4rf_sha256_blocks_arm64
    .type   q4rf_sha256_blocks_arm64, %function
q4rf_sha256_blocks_arm64:
    cbz     x2, .Lrf_sha_done
    ldp     q0, q1, [x0]

    .p2align 4
.Lrf_sha_loop:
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
    RF_SHA256_SCHED v16, v17, v18, v19, v22
    RF_SHA256_SCHED v17, v18, v19, v16, v23
    RF_SHA256_SCHED v18, v19, v16, v17, v24
    RF_SHA256_SCHED v19, v16, v17, v18, v25

    /* Rounds 16..31 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    RF_SHA256_SCHED v16, v17, v18, v19, v22
    RF_SHA256_SCHED v17, v18, v19, v16, v23
    RF_SHA256_SCHED v18, v19, v16, v17, v24
    RF_SHA256_SCHED v19, v16, v17, v18, v25

    /* Rounds 32..47 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    RF_SHA256_SCHED v16, v17, v18, v19, v22
    RF_SHA256_SCHED v17, v18, v19, v16, v23
    RF_SHA256_SCHED v18, v19, v16, v17, v24
    RF_SHA256_SCHED v19, v16, v17, v18, v25

    /* Rounds 48..63 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    RF_SHA256_FINAL v16, v22
    RF_SHA256_FINAL v17, v23
    RF_SHA256_FINAL v18, v24
    RF_SHA256_FINAL v19, v25

    add     v0.4s, v0.4s, v2.4s
    add     v1.4s, v1.4s, v3.4s

    subs    x2, x2, #1
    b.ne    .Lrf_sha_loop

    stp     q0, q1, [x0]
.Lrf_sha_done:
    ret
    .size q4rf_sha256_blocks_arm64, . - q4rf_sha256_blocks_arm64

#endif /* __aarch64__ */
