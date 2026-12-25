/* SPDX-License-Identifier: Apache-2.0 */
// Extra HMX v81 ISA raw probes (INT8, FP8, INT4, legacy :after.hf)
    .text

// void hmx_mpy_hf_after(void *act, uint32_t act_ctrl, void *wgt, uint32_t wgt_ctrl, void *out, uint32_t out_ctrl)
    .p2align 4
    .globl hmx_mpy_hf_after
    .type hmx_mpy_hf_after, @function
hmx_mpy_hf_after:
{
    activation.hf = mxmem(R0, R1):deep
    weight.hf = mxmem(R2, R3)
}
{
    mxmem(R4, R5):after.hf = acc
}
{
    jumpr R31
}
    .size hmx_mpy_hf_after, .-hmx_mpy_hf_after

// void hmx_mpy_ub_b_sm(void *act, uint32_t act_ctrl, void *wgt, uint32_t wgt_ctrl, void *out, uint32_t out_ctrl, void *bias)
    .p2align 4
    .globl hmx_mpy_ub_b_sm
    .type hmx_mpy_ub_b_sm, @function
hmx_mpy_ub_b_sm:
{
    activation.ub = mxmem(R0, R1):deep
    weight.b = mxmem(R2, R3)
}
{
    R6 = #2
    R7 = memw(R29)
}
{
    bias = mxmem2(R7)
}
{
    cvt.ub = acc(R6)
}
{
    mxmem(R4, R5) = cvt
}
{
    jumpr R31
}
    .size hmx_mpy_ub_b_sm, .-hmx_mpy_ub_b_sm

// void hmx_mpy_f8_sm(void *act, uint32_t act_ctrl, void *wgt, uint32_t wgt_ctrl, void *out, uint32_t out_ctrl, void *bias)
    .p2align 4
    .globl hmx_mpy_f8_sm
    .type hmx_mpy_f8_sm, @function
hmx_mpy_f8_sm:
{
    activation.f8 = mxmem(R0, R1):deep
    weight.f8 = mxmem(R2, R3)
}
{
    R6 = #2
    R7 = memw(R29)
}
{
    bias = mxmem2(R7)
}
{
    cvt.hf = acc(R6)
}
{
    mxmem(R4, R5) = cvt
}
{
    jumpr R31
}
    .size hmx_mpy_f8_sm, .-hmx_mpy_f8_sm

// void hmx_mpy_ub_n_sm(void *act, uint32_t act_ctrl, void *wgt, uint32_t wgt_ctrl, void *out, uint32_t out_ctrl, void *bias)
    .p2align 4
    .globl hmx_mpy_ub_n_sm
    .type hmx_mpy_ub_n_sm, @function
hmx_mpy_ub_n_sm:
{
    activation.ub = mxmem(R0, R1):deep
    weight.n = mxmem(R2, R3)
}
{
    R6 = #2
    R7 = memw(R29)
}
{
    bias = mxmem2(R7)
}
{
    cvt.ub = acc(R6)
}
{
    mxmem(R4, R5) = cvt
}
{
    jumpr R31
}
    .size hmx_mpy_ub_n_sm, .-hmx_mpy_ub_n_sm

// void hmx_mpy_hf_chained(void *act, void *wgt, void *out, void *bias, uint32_t n_k1024_chunks)
// Chains n_k1024_chunks back-to-back K=1024 (64KB, n2k=32) :deep matmuls into acc, then cvt.hf+store.
    .p2align 4
    .globl hmx_mpy_hf_chained
    .type hmx_mpy_hf_chained, @function
hmx_mpy_hf_chained:
    // R0=act, R1=wgt, R2=out, R3=bias, R4=n_chunks (each chunk is K=1024 = 65536 bytes)
{
    R6 = ##0x0001007C            // act_ctrl = (32 << 11) | 0x7C
}
{
    R7 = ##0x0000FFFF            // wgt_ctrl = (32 << 11) - 1 = 65535
    loop0(.Lhmx_ch, R4)
}
    .falign
.Lhmx_ch:
{
    activation.hf = mxmem(R0, R6):deep
    weight.hf = mxmem(R1, R7)
}
{
    R0 = add(R0, ##65536)
}
{
    R1 = add(R1, ##65536)
}:endloop0
{
    bias = mxmem2(R3)
    R8 = #2
    R9 = #0
}
{
    cvt.hf = acc(R8)
}
{
    mxmem(R2, R9) = cvt
}
{
    jumpr R31
}
    .size hmx_mpy_hf_chained, .-hmx_mpy_hf_chained

// void hmx_mpy_hf_acc_loop(void *act, uint32_t act_ctrl, void *wgt, uint32_t wgt_ctrl, uint32_t iters)
// Pure accumulation step without cvt/store overhead (for peak MAC measurement)
    .p2align 4
    .globl hmx_mpy_hf_acc_loop
    .type hmx_mpy_hf_acc_loop, @function
hmx_mpy_hf_acc_loop:
    // R0=act, R1=act_ctrl, R2=wgt, R3=wgt_ctrl, R4=iters
{
    mxclracc.hf
    loop0(.Lhmx_acc, R4)
}
    .falign
.Lhmx_acc:
{
    activation.hf = mxmem(R0, R1):deep
    weight.hf = mxmem(R2, R3)
}:endloop0
{
    jumpr R31
}
    .size hmx_mpy_hf_acc_loop, .-hmx_mpy_hf_acc_loop
