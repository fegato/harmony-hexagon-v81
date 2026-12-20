/* SPDX-License-Identifier: Apache-2.0
 *
 * ocr_gemm_aarch64.S — Hand-Scheduled ARM64 I8MM (SMMLA) & DOTPROD (SDOT)
 *                      8x8 Tiled INT8 GEMM Microkernels for Harmony OCR Engine
 *
 * Strictly AAPCS64 leaf functions:
 *   - ZERO stack frames, ZERO stack spills
 *   - ZERO callee-saved clobbers (x18..x30 and v8..v15 strictly untouched!)
 *   - ZERO .rodata relocations (100% PIE / PIC / 16KB PT_LOAD safe)
 *   - Runtime guarded via AT_HWCAP2 (HWCAP2_I8MM) and AT_HWCAP (HWCAP_ASIMDDP).
 *
 * Exports:
 *   1. q4ocr_gemm_i8_smmla_aarch64 — ARMv8.6-A +i8mm 8x8x8 SMMLA (512 MACs/iter)
 *   2. q4ocr_gemm_i8_sdot_aarch64  — ARMv8.2-A +dotprod 8x8x4 SDOT (256 MACs/iter)
 */
#if defined(__aarch64__)

    .text
    .align 4

/* =========================================================================
 * 1. void q4ocr_gemm_i8_smmla_aarch64(
 *        const int8_t *a_pack [x0],  // [k_blocks8][4][16B]: 2x8 row-pairs
 *        const int8_t *b_pack [x1],  // [k_blocks8][4][16B]: 2x8 col-pairs
 *        float        *c_out  [x2],  // [8, ldc_floats] FP32
 *        uint32_t      k_blk8 [w3],  // K_pad / 8
 *        size_t        ldc    [x4],  // row stride in floats
 *        const float  *a_sc   [x5],  // [8] per-row activation scale
 *        const float  *b_sc   [x6],  // [8] per-col weight scale
 *        const float  *bias   [x7])  // [8] optional bias (or NULL)
 * ========================================================================= */
    .arch armv8.2-a+dotprod+i8mm
    .global q4ocr_gemm_i8_smmla_aarch64
    .type   q4ocr_gemm_i8_smmla_aarch64, %function
q4ocr_gemm_i8_smmla_aarch64:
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

    cbz     w3, .Lsmmla_epilogue

    .p2align 4
.Lsmmla_kloop:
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
    b.ne    .Lsmmla_kloop

.Lsmmla_epilogue:
    lsl     x9, x4, #2                  /* x9 = ldc * sizeof(float) */
    ldp     q4, q5, [x6]                /* v4 = b_sc[0..3], v5 = b_sc[4..7] */
    cbz     x7, .Lsmmla_no_bias
    ldp     q6, q7, [x7]                /* v6 = bias[0..3], v7 = bias[4..7] */
    b       .Lsmmla_store
.Lsmmla_no_bias:
    movi    v6.4s, #0
    movi    v7.4s, #0

.Lsmmla_store:
    /* --- Row pair 0 (rows 0, 1) --- */
    trn1    v0.2d, v16.2d, v17.2d
    trn1    v1.2d, v18.2d, v19.2d
    trn2    v2.2d, v16.2d, v17.2d
    trn2    v3.2d, v18.2d, v19.2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v16.4s}, [x5], #4
    ld1r    {v17.4s}, [x5], #4
    fmul    v18.4s, v4.4s, v16.4s
    fmul    v19.4s, v5.4s, v16.4s
    fmul    v16.4s, v4.4s, v17.4s
    fmul    v17.4s, v5.4s, v17.4s
    fmul    v0.4s, v0.4s, v18.4s
    fmul    v1.4s, v1.4s, v19.4s
    fmul    v2.4s, v2.4s, v16.4s
    fmul    v3.4s, v3.4s, v17.4s
    fadd    v0.4s, v0.4s, v6.4s
    fadd    v1.4s, v1.4s, v7.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x2]
    add     x2, x2, x9
    stp     q2, q3, [x2]
    add     x2, x2, x9

    /* --- Row pair 1 (rows 2, 3) --- */
    trn1    v0.2d, v20.2d, v21.2d
    trn1    v1.2d, v22.2d, v23.2d
    trn2    v2.2d, v20.2d, v21.2d
    trn2    v3.2d, v22.2d, v23.2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v20.4s}, [x5], #4
    ld1r    {v21.4s}, [x5], #4
    fmul    v22.4s, v4.4s, v20.4s
    fmul    v23.4s, v5.4s, v20.4s
    fmul    v20.4s, v4.4s, v21.4s
    fmul    v21.4s, v5.4s, v21.4s
    fmul    v0.4s, v0.4s, v22.4s
    fmul    v1.4s, v1.4s, v23.4s
    fmul    v2.4s, v2.4s, v20.4s
    fmul    v3.4s, v3.4s, v21.4s
    fadd    v0.4s, v0.4s, v6.4s
    fadd    v1.4s, v1.4s, v7.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x2]
    add     x2, x2, x9
    stp     q2, q3, [x2]
    add     x2, x2, x9

    /* --- Row pair 2 (rows 4, 5) --- */
    trn1    v0.2d, v24.2d, v25.2d
    trn1    v1.2d, v26.2d, v27.2d
    trn2    v2.2d, v24.2d, v25.2d
    trn2    v3.2d, v26.2d, v27.2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v24.4s}, [x5], #4
    ld1r    {v25.4s}, [x5], #4
    fmul    v26.4s, v4.4s, v24.4s
    fmul    v27.4s, v5.4s, v24.4s
    fmul    v24.4s, v4.4s, v25.4s
    fmul    v25.4s, v5.4s, v25.4s
    fmul    v0.4s, v0.4s, v26.4s
    fmul    v1.4s, v1.4s, v27.4s
    fmul    v2.4s, v2.4s, v24.4s
    fmul    v3.4s, v3.4s, v25.4s
    fadd    v0.4s, v0.4s, v6.4s
    fadd    v1.4s, v1.4s, v7.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x2]
    add     x2, x2, x9
    stp     q2, q3, [x2]
    add     x2, x2, x9

    /* --- Row pair 3 (rows 6, 7) --- */
    trn1    v0.2d, v28.2d, v29.2d
    trn1    v1.2d, v30.2d, v31.2d
    trn2    v2.2d, v28.2d, v29.2d
    trn2    v3.2d, v30.2d, v31.2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v28.4s}, [x5], #4
    ld1r    {v29.4s}, [x5]
    fmul    v30.4s, v4.4s, v28.4s
    fmul    v31.4s, v5.4s, v28.4s
    fmul    v28.4s, v4.4s, v29.4s
    fmul    v29.4s, v5.4s, v29.4s
    fmul    v0.4s, v0.4s, v30.4s
    fmul    v1.4s, v1.4s, v31.4s
    fmul    v2.4s, v2.4s, v28.4s
    fmul    v3.4s, v3.4s, v29.4s
    fadd    v0.4s, v0.4s, v6.4s
    fadd    v1.4s, v1.4s, v7.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x2]
    add     x2, x2, x9
    stp     q2, q3, [x2]
    ret
    .size q4ocr_gemm_i8_smmla_aarch64, . - q4ocr_gemm_i8_smmla_aarch64

/* =========================================================================
 * 2. void q4ocr_gemm_i8_sdot_aarch64(
 *        const int8_t *a_pack [x0],  // [k_blocks4][2][16B]: 4x4 row-groups
 *        const int8_t *b_pack [x1],  // [k_blocks4][2][16B]: 4x4 col-groups
 *        float        *c_out  [x2],  // [8, ldc_floats] FP32
 *        uint32_t      k_blk4 [w3],  // K_pad / 4
 *        size_t        ldc    [x4],  // row stride in floats
 *        const float  *a_sc   [x5],  // [8] per-row activation scale
 *        const float  *b_sc   [x6],  // [8] per-col weight scale
 *        const float  *bias   [x7])  // [8] optional bias (or NULL)
 * ========================================================================= */
    .arch armv8.2-a+dotprod
    .align 4
    .global q4ocr_gemm_i8_sdot_aarch64
    .type   q4ocr_gemm_i8_sdot_aarch64, %function
q4ocr_gemm_i8_sdot_aarch64:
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

    cbz     w3, .Lsdot_epilogue

    .p2align 4
.Lsdot_kloop:
    prfm    pldl1keep, [x0, #128]
    prfm    pldl1keep, [x1, #128]
    ldp     q0, q1, [x0], #32           /* v0 = rows 0..3 x 4, v1 = rows 4..7 x 4 */
    ldp     q4, q5, [x1], #32           /* v4 = cols 0..3 x 4, v5 = cols 4..7 x 4 */

    sdot    v16.4s, v4.16b, v0.4b[0]    /* row 0, cols 0..3 */
    sdot    v17.4s, v5.16b, v0.4b[0]    /* row 0, cols 4..7 */
    sdot    v18.4s, v4.16b, v0.4b[1]    /* row 1, cols 0..3 */
    sdot    v19.4s, v5.16b, v0.4b[1]    /* row 1, cols 4..7 */
    sdot    v20.4s, v4.16b, v0.4b[2]    /* row 2, cols 0..3 */
    sdot    v21.4s, v5.16b, v0.4b[2]    /* row 2, cols 4..7 */
    sdot    v22.4s, v4.16b, v0.4b[3]    /* row 3, cols 0..3 */
    sdot    v23.4s, v5.16b, v0.4b[3]    /* row 3, cols 4..7 */

    sdot    v24.4s, v4.16b, v1.4b[0]    /* row 4, cols 0..3 */
    sdot    v25.4s, v5.16b, v1.4b[0]    /* row 4, cols 4..7 */
    sdot    v26.4s, v4.16b, v1.4b[1]    /* row 5, cols 0..3 */
    sdot    v27.4s, v5.16b, v1.4b[1]    /* row 5, cols 4..7 */
    sdot    v28.4s, v4.16b, v1.4b[2]    /* row 6, cols 0..3 */
    sdot    v29.4s, v5.16b, v1.4b[2]    /* row 6, cols 4..7 */
    sdot    v30.4s, v4.16b, v1.4b[3]    /* row 7, cols 0..3 */
    sdot    v31.4s, v5.16b, v1.4b[3]    /* row 7, cols 4..7 */

    subs    w3, w3, #1
    b.ne    .Lsdot_kloop

.Lsdot_epilogue:
    lsl     x9, x4, #2
    ldp     q4, q5, [x6]
    cbz     x7, .Lsdot_no_bias
    ldp     q6, q7, [x7]
    b       .Lsdot_store
.Lsdot_no_bias:
    movi    v6.4s, #0
    movi    v7.4s, #0

.Lsdot_store:
    /* Row 0 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v16.4s, v16.4s, v1.4s
    fmul    v17.4s, v17.4s, v2.4s
    fadd    v16.4s, v16.4s, v6.4s
    fadd    v17.4s, v17.4s, v7.4s
    stp     q16, q17, [x2]
    add     x2, x2, x9

    /* Row 1 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v18.4s, v18.4s, v1.4s
    fmul    v19.4s, v19.4s, v2.4s
    fadd    v18.4s, v18.4s, v6.4s
    fadd    v19.4s, v19.4s, v7.4s
    stp     q18, q19, [x2]
    add     x2, x2, x9

    /* Row 2 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v20.4s, v20.4s
    scvtf   v21.4s, v21.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v20.4s, v20.4s, v1.4s
    fmul    v21.4s, v21.4s, v2.4s
    fadd    v20.4s, v20.4s, v6.4s
    fadd    v21.4s, v21.4s, v7.4s
    stp     q20, q21, [x2]
    add     x2, x2, x9

    /* Row 3 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v22.4s, v22.4s, v1.4s
    fmul    v23.4s, v23.4s, v2.4s
    fadd    v22.4s, v22.4s, v6.4s
    fadd    v23.4s, v23.4s, v7.4s
    stp     q22, q23, [x2]
    add     x2, x2, x9

    /* Row 4 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v24.4s, v24.4s, v1.4s
    fmul    v25.4s, v25.4s, v2.4s
    fadd    v24.4s, v24.4s, v6.4s
    fadd    v25.4s, v25.4s, v7.4s
    stp     q24, q25, [x2]
    add     x2, x2, x9

    /* Row 5 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v26.4s, v26.4s, v1.4s
    fmul    v27.4s, v27.4s, v2.4s
    fadd    v26.4s, v26.4s, v6.4s
    fadd    v27.4s, v27.4s, v7.4s
    stp     q26, q27, [x2]
    add     x2, x2, x9

    /* Row 6 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v28.4s, v28.4s
    scvtf   v29.4s, v29.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v28.4s, v28.4s, v1.4s
    fmul    v29.4s, v29.4s, v2.4s
    fadd    v28.4s, v28.4s, v6.4s
    fadd    v29.4s, v29.4s, v7.4s
    stp     q28, q29, [x2]
    add     x2, x2, x9

    /* Row 7 */
    ld1r    {v0.4s}, [x5]
    scvtf   v30.4s, v30.4s
    scvtf   v31.4s, v31.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v30.4s, v30.4s, v1.4s
    fmul    v31.4s, v31.4s, v2.4s
    fadd    v30.4s, v30.4s, v6.4s
    fadd    v31.4s, v31.4s, v7.4s
    stp     q30, q31, [x2]
    ret
    .size q4ocr_gemm_i8_sdot_aarch64, . - q4ocr_gemm_i8_sdot_aarch64

/* =========================================================================
 * 3. void q4ocr_sha256_blocks_arm64(
 *        uint32_t       state[8] [x0],  // SHA-256 state H0..H7 (in/out)
 *        const uint8_t *data     [x1],  // 64-byte aligned/unaligned input blocks
 *        size_t         nblocks  [x2],  // number of 64-byte blocks
 *        const uint32_t k_tbl[64][x3])  // caller-passed FIPS 180-4 K[0..63]
 *
 * Strictly AAPCS64 leaf: uses ONLY x0..x4 and v0..v3, v16..v25 (ZERO stack,
 * ZERO callee-saved clobbers, ZERO .rodata relocations).
 * Runtime-guarded by AT_HWCAP & HWCAP_SHA2 (1 << 6).
 * ========================================================================= */
.macro SHA256_Q4_SCHED m0, m1, m2, m3, kreg
    add       v20.4s, \m0\().4s, \kreg\().4s
    mov       v21.16b, v0.16b
    sha256h   q0, q1, v20.4s
    sha256h2  q1, q21, v20.4s
    sha256su0 \m0\().4s, \m1\().4s
    sha256su1 \m0\().4s, \m2\().4s, \m3\().4s
.endm

.macro SHA256_Q4_FINAL m0, kreg
    add       v20.4s, \m0\().4s, \kreg\().4s
    mov       v21.16b, v0.16b
    sha256h   q0, q1, v20.4s
    sha256h2  q1, q21, v20.4s
.endm

    .arch armv8.2-a+crypto
    .align 4
    .global q4ocr_sha256_blocks_arm64
    .type   q4ocr_sha256_blocks_arm64, %function
q4ocr_sha256_blocks_arm64:
    cbz     x2, .Lsha_done
    ldp     q0, q1, [x0]

    .p2align 4
.Lsha_loop:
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
    SHA256_Q4_SCHED v16, v17, v18, v19, v22
    SHA256_Q4_SCHED v17, v18, v19, v16, v23
    SHA256_Q4_SCHED v18, v19, v16, v17, v24
    SHA256_Q4_SCHED v19, v16, v17, v18, v25

    /* Rounds 16..31 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    SHA256_Q4_SCHED v16, v17, v18, v19, v22
    SHA256_Q4_SCHED v17, v18, v19, v16, v23
    SHA256_Q4_SCHED v18, v19, v16, v17, v24
    SHA256_Q4_SCHED v19, v16, v17, v18, v25

    /* Rounds 32..47 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    SHA256_Q4_SCHED v16, v17, v18, v19, v22
    SHA256_Q4_SCHED v17, v18, v19, v16, v23
    SHA256_Q4_SCHED v18, v19, v16, v17, v24
    SHA256_Q4_SCHED v19, v16, v17, v18, v25

    /* Rounds 48..63 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    SHA256_Q4_FINAL v16, v22
    SHA256_Q4_FINAL v17, v23
    SHA256_Q4_FINAL v18, v24
    SHA256_Q4_FINAL v19, v25

    add     v0.4s, v0.4s, v2.4s
    add     v1.4s, v1.4s, v3.4s

    subs    x2, x2, #1
    b.ne    .Lsha_loop

    stp     q0, q1, [x0]
.Lsha_done:
    ret
    .size q4ocr_sha256_blocks_arm64, . - q4ocr_sha256_blocks_arm64

#endif /* __aarch64__ */
