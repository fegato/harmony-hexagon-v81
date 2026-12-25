/* SPDX-License-Identifier: Apache-2.0 */
// Hand-scheduled Hexagon v81 HVX 128B VLIW read-bandwidth & scalar-bandwidth kernels
// Correct Hexagon 64-bit l2fetch(Rs, Rtt) layout (from hvx_internal.h):
//   Rtt = HEXAGON_V64_CREATE_H(dir, stride, width, height)
//   -> r4 (lo32) = (width << 16) | height
//   -> r5 (hi32) = (dir << 16) | stride

    .text

// ---------------------------------------------------------------------------
// uint32_t hvx_read_stream_v81(const void *ptr, uint32_t n_bytes);
// R0 = ptr (128-byte aligned), R1 = n_bytes (multiple of 512)
// 128B vmem load per packet + clamped 4 KB ahead l2fetch (width=512, height=1, stride=512)
// ---------------------------------------------------------------------------
    .p2align 5
    .globl hvx_read_stream_v81
    .type hvx_read_stream_v81, @function
hvx_read_stream_v81:
{
    r2 = lsr(r1, #9)             // r2 = n_bytes / 512
    v0 = #0
    v1 = #0
    p0 = cmp.gtu(r1, #511)
}
{
    if (!p0) jumpr r31
    v2 = #0
    v3 = #0
    r7 = add(r0, r1)             // r7 = end_ptr
}
{
    r3 = add(r0, #4096)          // prefetch 4 KB ahead
    r7 = add(r7, #-512)          // max safe l2fetch start addr
    v4 = #0
    v5 = #0
}
{
    r4 = ##0x02000001            // width=512 (0x0200), height=1
    v6 = #0
}
{
    r5 = #512                    // stride=512, dir=0
    v7 = #0
    loop0(.Lloop_bw_pf, r2)
}
    .falign
.Lloop_bw_pf:
{
    v4 = vmem(r0++#1)
    v0 = vxor(v0, v4)
}
{
    v5 = vmem(r0++#1)
    v1 = vxor(v1, v5)
}
{
    v6 = vmem(r0++#1)
    v2 = vxor(v2, v6)
}
{
    v7 = vmem(r0++#1)
    v3 = vxor(v3, v7)
    r3 = minu(r3, r7)
}
{
    l2fetch(r3, r5:4)
    r3 = add(r3, #512)
}:endloop0
{
    v0 = vxor(v0, v4)
    v1 = vxor(v1, v5)
}
{
    v2 = vxor(v2, v6)
    v3 = vxor(v3, v7)
}
{
    v0 = vxor(v0, v1)
    v2 = vxor(v2, v3)
}
{
    v0 = vxor(v0, v2)
    r6 = #0
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size hvx_read_stream_v81, .-hvx_read_stream_v81

// ---------------------------------------------------------------------------
// uint32_t hvx_read_stream_v81_pf16k(const void *ptr, uint32_t n_bytes);
// Unrolled 1024 B/iter with clamped 16 KB ahead 1 KB l2fetch (or 4KB strip)
// R0 = ptr (128-byte aligned), R1 = n_bytes (multiple of 1024)
// ---------------------------------------------------------------------------
    .p2align 5
    .globl hvx_read_stream_v81_pf16k
    .type hvx_read_stream_v81_pf16k, @function
hvx_read_stream_v81_pf16k:
{
    r2 = lsr(r1, #10)            // r2 = n_bytes / 1024
    v0 = #0
    v1 = #0
}
{
    p0 = cmp.gtu(r2, #0)
    v2 = #0
    v3 = #0
    r7 = add(r0, r1)
}
{
    if (!p0) jumpr r31
    r7 = add(r7, #-1024)
}
{
    r3 = add(r0, ##16384)
    v4 = #0
}
{
    r4 = ##0x04000001            // width=1024 (0x0400), height=1
    v5 = #0
}
{
    v6 = #0
    v7 = #0
    r5 = #1024                   // stride=1024, dir=0
    loop0(.Lloop_bw_16k, r2)
}
    .falign
.Lloop_bw_16k:
{
    v4 = vmem(r0++#1)
    v0 = vxor(v0, v4)
}
{
    v5 = vmem(r0++#1)
    v1 = vxor(v1, v5)
}
{
    v6 = vmem(r0++#1)
    v2 = vxor(v2, v6)
}
{
    v7 = vmem(r0++#1)
    v3 = vxor(v3, v7)
}
{
    v4 = vmem(r0++#1)
    v0 = vxor(v0, v4)
}
{
    v5 = vmem(r0++#1)
    v1 = vxor(v1, v5)
}
{
    v6 = vmem(r0++#1)
    v2 = vxor(v2, v6)
}
{
    v7 = vmem(r0++#1)
    v3 = vxor(v3, v7)
    r3 = minu(r3, r7)
}
{
    l2fetch(r3, r5:4)
    r3 = add(r3, #1024)
}:endloop0
{
    v0 = vxor(v0, v4)
    v1 = vxor(v1, v5)
}
{
    v2 = vxor(v2, v6)
    v3 = vxor(v3, v7)
}
{
    v0 = vxor(v0, v1)
    v2 = vxor(v2, v3)
}
{
    v0 = vxor(v0, v2)
    r6 = #0
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size hvx_read_stream_v81_pf16k, .-hvx_read_stream_v81_pf16k

// ---------------------------------------------------------------------------
// uint32_t hvx_read_stream_v81_nopf(const void *ptr, uint32_t n_bytes);
// Pure HVX 128B loads, no l2fetch (128 B/pkt)
// ---------------------------------------------------------------------------
    .p2align 5
    .globl hvx_read_stream_v81_nopf
    .type hvx_read_stream_v81_nopf, @function
hvx_read_stream_v81_nopf:
{
    r2 = lsr(r1, #9)
    v0 = #0
    v1 = #0
    p0 = cmp.gtu(r1, #511)
}
{
    if (!p0) jumpr r31
    v2 = #0
    v3 = #0
}
{
    v4 = #0
    v5 = #0
    v6 = #0
    v7 = #0
}
{
    loop0(.Lloop_bw_nopf, r2)
}
    .falign
.Lloop_bw_nopf:
{
    v4 = vmem(r0++#1)
    v0 = vxor(v0, v4)
}
{
    v5 = vmem(r0++#1)
    v1 = vxor(v1, v5)
}
{
    v6 = vmem(r0++#1)
    v2 = vxor(v2, v6)
}
{
    v7 = vmem(r0++#1)
    v3 = vxor(v3, v7)
}:endloop0
{
    v0 = vxor(v0, v4)
    v1 = vxor(v1, v5)
}
{
    v2 = vxor(v2, v6)
    v3 = vxor(v3, v7)
}
{
    v0 = vxor(v0, v1)
    v2 = vxor(v2, v3)
}
{
    v0 = vxor(v0, v2)
    r6 = #0
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size hvx_read_stream_v81_nopf, .-hvx_read_stream_v81_nopf

// ---------------------------------------------------------------------------
// uint32_t hvx_read_stream_v81_nt(const void *ptr, uint32_t n_bytes);
// Non-temporal (:nt) HVX 128B loads + clamped 16 KB ahead 1 KB l2fetch
// ---------------------------------------------------------------------------
    .p2align 5
    .globl hvx_read_stream_v81_nt
    .type hvx_read_stream_v81_nt, @function
hvx_read_stream_v81_nt:
{
    r2 = lsr(r1, #10)
    v0 = #0
    v1 = #0
}
{
    p0 = cmp.gtu(r2, #0)
    v2 = #0
    v3 = #0
    r7 = add(r0, r1)
}
{
    if (!p0) jumpr r31
    r7 = add(r7, #-1024)
}
{
    r3 = add(r0, ##16384)
    v4 = #0
}
{
    r4 = ##0x04000001            // width=1024, height=1
    v5 = #0
}
{
    v6 = #0
    v7 = #0
    r5 = #1024
    loop0(.Lloop_bw_nt, r2)
}
    .falign
.Lloop_bw_nt:
{
    v4 = vmem(r0++#1):nt
    v0 = vxor(v0, v4)
}
{
    v5 = vmem(r0++#1):nt
    v1 = vxor(v1, v5)
}
{
    v6 = vmem(r0++#1):nt
    v2 = vxor(v2, v6)
}
{
    v7 = vmem(r0++#1):nt
    v3 = vxor(v3, v7)
}
{
    v4 = vmem(r0++#1):nt
    v0 = vxor(v0, v4)
}
{
    v5 = vmem(r0++#1):nt
    v1 = vxor(v1, v5)
}
{
    v6 = vmem(r0++#1):nt
    v2 = vxor(v2, v6)
}
{
    v7 = vmem(r0++#1):nt
    v3 = vxor(v3, v7)
    r3 = minu(r3, r7)
}
{
    l2fetch(r3, r5:4)
    r3 = add(r3, #1024)
}:endloop0
{
    v0 = vxor(v0, v4)
    v1 = vxor(v1, v5)
}
{
    v2 = vxor(v2, v6)
    v3 = vxor(v3, v7)
}
{
    v0 = vxor(v0, v1)
    v2 = vxor(v2, v3)
}
{
    v0 = vxor(v0, v2)
    r6 = #0
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size hvx_read_stream_v81_nt, .-hvx_read_stream_v81_nt

// ---------------------------------------------------------------------------
// uint32_t hvx_read_stream_v81_nt_nopf(const void *ptr, uint32_t n_bytes);
// Non-temporal (:nt) HVX 128B loads, NO l2fetch (pure HW stream prefetcher)
// ---------------------------------------------------------------------------
    .p2align 5
    .globl hvx_read_stream_v81_nt_nopf
    .type hvx_read_stream_v81_nt_nopf, @function
hvx_read_stream_v81_nt_nopf:
{
    r2 = lsr(r1, #9)
    v0 = #0
    v1 = #0
    p0 = cmp.gtu(r1, #511)
}
{
    if (!p0) jumpr r31
    v2 = #0
    v3 = #0
}
{
    v4 = #0
    v5 = #0
    v6 = #0
    v7 = #0
}
{
    loop0(.Lloop_bw_nt_nopf, r2)
}
    .falign
.Lloop_bw_nt_nopf:
{
    v4 = vmem(r0++#1):nt
    v0 = vxor(v0, v4)
}
{
    v5 = vmem(r0++#1):nt
    v1 = vxor(v1, v5)
}
{
    v6 = vmem(r0++#1):nt
    v2 = vxor(v2, v6)
}
{
    v7 = vmem(r0++#1):nt
    v3 = vxor(v3, v7)
}:endloop0
{
    v0 = vxor(v0, v4)
    v1 = vxor(v1, v5)
}
{
    v2 = vxor(v2, v6)
    v3 = vxor(v3, v7)
}
{
    v0 = vxor(v0, v1)
    v2 = vxor(v2, v3)
}
{
    v0 = vxor(v0, v2)
    r6 = #0
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size hvx_read_stream_v81_nt_nopf, .-hvx_read_stream_v81_nt_nopf

// ---------------------------------------------------------------------------
// uint32_t scalar_read_stream_v81(const void *ptr, uint32_t n_bytes);
// Scalar dual memd (16B/pkt) with clamped 4 KB ahead l2fetch (width=64, height=1, stride=64)
// ---------------------------------------------------------------------------
    .p2align 5
    .globl scalar_read_stream_v81
    .type scalar_read_stream_v81, @function
scalar_read_stream_v81:
{
    r2 = lsr(r1, #6)
    r7:6 = #0
    p0 = cmp.gtu(r1, #63)
}
{
    if (!p0) jumpr r31
    r9:8 = #0
    r14 = add(r0, r1)
}
{
    r3 = add(r0, #4096)
    r14 = add(r14, #-64)
}
{
    r4 = ##0x00400001            // width=64, height=1
    r5 = #64
}
{
    loop0(.Lloop_scalar, r2)
}
    .falign
.Lloop_scalar:
{
    r11:10 = memd(r0+#0)
    r13:12 = memd(r0+#8)
    r3 = minu(r3, r14)
}
{
    r7:6 = xor(r7:6, r11:10)
    r9:8 = xor(r9:8, r13:12)
    r11:10 = memd(r0+#16)
    r13:12 = memd(r0+#24)
}
{
    r7:6 = xor(r7:6, r11:10)
    r9:8 = xor(r9:8, r13:12)
    r11:10 = memd(r0+#32)
    r13:12 = memd(r0+#40)
}
{
    r7:6 = xor(r7:6, r11:10)
    r9:8 = xor(r9:8, r13:12)
    r11:10 = memd(r0+#48)
    r13:12 = memd(r0+#56)
}
{
    r7:6 = xor(r7:6, r11:10)
    r9:8 = xor(r9:8, r13:12)
    r0 = add(r0, #64)
}
{
    l2fetch(r3, r5:4)
    r3 = add(r3, #64)
}:endloop0
{
    r7:6 = xor(r7:6, r9:8)
}
{
    r0 = xor(r6, r7)
    jumpr r31
}
    .size scalar_read_stream_v81, .-scalar_read_stream_v81
