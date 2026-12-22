# Hexagon v81 (SM8850) HMX, HVX, uDMA & 8 MB VTCM Architecture Notes

> **Status:** Ground-truth hardware/ISA reference for `dsp/` bare-metal C + VLIW `.S` assembly kernels.
> **Target SoC:** Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850` / `canoe`, Redmagic 11 Pro `NX809J`).
> **Verified Against:** Hexagon SDK `6.7.0.0`, Hexagon Tools `21.0.04` (`hexagon-clang -mv81 -mhvx -mhvx-length=128B -mhmx`), `hmx_hexagon_protos.h`, `qhl_hmx` (`qhblas_hmx`), `qurt_hmx.h`, `qurt_user_dma.h`, `udma.h`, `HAP_compute_res.h`, `dspqueue.h`, `hexagon-sim -mv81`, and Qualcomm's host functional reference library `libnative.a` (`Tools/libnative/lib/libnative.a`).
> **Hardware Confirmation Policy:** Any undocumented bitfield behavior or throughput number must be confirmed on real SM8850 silicon via `probe/` (`hw-gate`). All cycle-level throughput numbers remain gated on on-device profiling.

---

## 1. Core Toolchain & Hardware Topology

| Property | Value | Source |
| :--- | :--- | :--- |
| Compiler (DSP) | `/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-clang` | Docker image `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` |
| Assembler / Disassembler | `hexagon-llvm-mc` / `hexagon-llvm-objdump` (**note:** legacy `hexagon-objdump` does not exist in Tools 21.0.04) | SDK 6.7.0.0 + `#14` |
| Required DSP compile flags | `-mv81 -mhvx -mhvx-length=128B -mhmx -O3` | `hmx_hexagon_protos.h` |
| Required `llvm-mc` attr | `-mcpu=hexagonv81 -mattr=+hvxv81,+hvx-length128b,+hmx` (`+hmx`, not `+hmxv81`) | Verified CLI |
| DSP ABI | **ILP32 little-endian** (`sizeof(void*) == 4`, `sizeof(size_t) == 4`, `sizeof(long) == 4`) | Hexagon ABI |
| Host Compiler (ARM64) | `/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang` | NDK r29 (`LP64`) |
| Architecture revision | `rev_id = 0x0000cc81` (`v81dgb_1`), ELF e_flags arch `0x81` | `hexagon-sim -mv81` |
| Hardware threads / HVX / HMX | **12 HW threads**, **8× 128B HVX**, **1 concurrent HMX** (`ARCH_VER=0x8081`, verified on live SM8850 silicon `#25`!) | Live SM8850 (`probe/HW_GATE_REPORT.md`) |
| HVX vector width | **128 bytes** (`1024 bits`: 128×`i8`/`u8`, 64×`fp16`/`bf16`/`i16`, 32×`fp32`/`i32`) | `-mhvx-length=128B` |
| VTCM size | **8.00 MiB (`8,388,608 B` = `8,192 KiB`) contiguous locked** in unsigned PD (live SM8850 `#25`!) | `HAP_compute_res_acquire` |
| Clocks (turbo locked) | Core **`2,112 MHz`**, HMX **`1,785 MHz`** via `DCVS_v3(MAX)` + `CENG_bus(MAX)` + `HMX_v2(EXP_MAX)` | Live SM8850 (`#25`) |
| Simultaneous 32-bit DSP VA cap | **`3.50 GiB` exact (`7 × 512 MiB`)** via `fastrpc_mmap(FASTRPC_MAP_FD)` + `HAP_mmap_get` (#8 fails `0x80000600`) | Live SM8850 (`#25`) |
| **Simultaneous 40-bit DSP VA** | **`7.50 GiB` PASS (`15 × 512 MiB`, `0x0100000000..0x02c0000000`)**, mixed **`2.0G 32b + 5.5G 40b`** via `DELAYED_EXTENDED=18` + `HAP_mem_request(EXTENDED_MAP=2)` (`desc_type=10` uDMA **`62.46 GB/s`**!) | Live SM8850 (`#129`) |
| Safe host `rpcmem_alloc2` | **`9.50 GiB`** max tested (`0` lmkd kills); target **`7.5–8.5 GiB`** prod (`11.0–12.2 GiB` post `[T2]` sweep) | Live SM8850 (`#25`, `#115`) |
| HLX extension | **NOT available on v81** (`hlx_hexagon_protos.h` guarded by `#if __HLX_ARCH__ >= 85`) | SDK 6.7.0.0 |
| FastRPC PD & QoS | **OPEN `rc=0x0`** Unsigned PD (**`2×` concurrent via `&_session=1` PASS**); **`RPC_POLL_QOS(1000 µs)` = `56.0 µs` p50** (`−40%` vs `93.7 µs`; `10000 µs` = `0xe`); `ASYNC=0`, `DSPQUEUE=0xe` | Live SM8850 (`#25`, `#129`) |

> **ABI Rule:** Because Hexagon v81 is **32-bit (`ILP32`)** and Android ARM64 is **64-bit (`LP64`)**, **never** place raw pointers (`void*`), `size_t`, `long`, `bool`, bitfields, or `enum`-typed fields inside shared headers ([q4_format.h](../include/q4_format.h), [q4_ipc.h](../include/q4_ipc.h)). Always pass `uint64_t` offsets/vaddrs and fixed-width `<stdint.h>` scalars.

---

## 2. Complete Hexagon v81 HMX Instruction Matrix

Verified directly from `/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/target/hexagon/include/hmx_hexagon_protos.h` (`__HMX_ARCH__ == 81`).

| Category | Mnemonic / Family | Min Arch | Supported on v81? | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **FP16 Act Load** | `activation.hf = mxmem(Rs, Rt)[:deep\|:dilate\|:single\|:above]` | v68 | **YES** | `:deep` streams contiguous `2 KB` (`32×32` FP16) crotons along `K` |
| **FP16 Wgt Load** | `weight.hf = mxmem(Rs, Rt)[:after\|:dilate\|:deep\|:drop\|:single]` | v68 | **YES** | Paired in same VLIW packet with `activation.hf` for MAC |
| **UINT8 Act Load** | `activation.ub = mxmem(Rs, Rt)[:cm][:deep\|:dilate\|:single\|:above]` | v68 | **YES** | Native quantized matmul (`u8` acts with zero-point bias) |
| **INT8 Wgt Load** | `weight.b = mxmem(Rs, Rt)[:after\|:dilate\|:deep\|:drop\|:single]` | v68 | **YES** | Native `u8 × i8` HMX GEMM |
| **INT4 Nibble Wgt** | `weight.n = mxmem(Rs, Rt)[:2x][:after\|:dilate\|:deep\|:drop\|:single]` | v68 / v73 (`:2x`) | **YES** | Packed 4-bit nibble weights (`u8 × i4`); `:2x` from v73+ |
| **Sub-byte / Sparse Wgt** | `weight.{ubit, sbit, c, sc, sm} = mxmem(Rs, Rt)[:mods]` | v68 | **YES** | 1-bit unsigned/signed & compressed/sparse weight streams |
| **FP8 Act & Wgt** | `activation.f8 = mxmem(...)`, `weight.f8 = mxmem(...)` | v79 | **YES** | Native FP8 matrix multiply |
| **FP8 Convert & Store** | `cvt.f8 = acc(Rs)`, `mxmem(Rs, Rt)[:deep].f8 = cvt` | **v81** | **YES (NEW)** | First available in v81 (`__HMX_ARCH__ >= 81`) |
| **BF16 HMX** | *(none)* | — | **NO** | Convert `BF16 → FP16` or `FP32` on HVX (`Vd32.bf = Vuu32.qf32` exists in HVX v81) |
| **Accumulator Ops** | `mxclracc`, `mxclracc.hf`, `mxswapacc`, `mxswapacc.hf`, `acc = mxshl(acc, #16)` | v68 | **YES** | `mxswapacc.hf` double-buffers accumulator banks |
| **Bias/Scale Load** | `bias = mxmem2(Rs)` / `mxmem2(Rs) = bias` | v73 | **YES** | Replaces legacy v68 `bias = mxmem(Rs)`; reads 256 B aligned VTCM block |
| **Convert Acc → Cvt** | `cvt.hf = acc(Rs)`, `cvt.ub = acc(Rs)[:sc0\|:sc1]`, `cvt.uh = acc(Rs):2x1\|:2x2` | v73 | **YES** | Required on arch ≥ v73 (replaces legacy `mxmem():after.hf = acc`) |
| **Store Cvt → VTCM** | `mxmem(Rs, Rt)[:deep\|:cm\|:2x2] = cvt` | v73 / v79 (`:deep`) | **YES** | `:deep` output store available from v79+ |
| **Scaled `uh` 2x1 Cvt** | `cvt.uh = acc(Rs):2x1:sc0\|:sc1` | v83 | **NO** | Guarded by `#if __HMX_ARCH__ >= 83` |
| **HLX** | `hlx_hexagon_protos.h` | v85 | **NO** | Guarded by `#if __HLX_ARCH__ >= 85` |

### Key HVX v81 Instructions & Critical Compiler/ISA Errata
- **CRITICAL — Avoid `-mhvx-ieee-fp` on v81 (`dsp-kernels` `#16`):** Experimental `-mhvx-ieee-fp` opcodes (`vadd.sf`, `vmpy.sf`, `vdmpy.hf->sf`) **silently return `0.0`** on `hexagon-sim -mv81` (`v81dgb_1`), and `hexagon-clang` itself lowers `Q6_Vsf_vadd_VsfVsf` to `qf32`. Use **standard released `qf32`** (`vmpy.sf->qf32`, `vmpy.hf->qf32`, `vadd.qf32`, `Vd.sf = Vu.qf32`) in all `.S` float kernels!
- **CRITICAL — `HEXAGON_Tools 21.0.04` `qf32` Branch-PHI Miscompile (`llama.cpp#34016` via `#20`):** Always convert **`qf32 → sf` before any branch or loop-exit PHI** in C intrinsic code; never carry a live `HVX_Vector` of `qf32` across conditional CFG joins (can yield `NaN` or `~1e31`).
- **CRITICAL — `NG-ISA-11` HVX `qf32` Zero-Accum Horizontal Reduction / Dual-Accum Merge Poison (`#147`, `#160` — v79, v81 sim & live SM8850 silicon):** Even via official C intrinsics (`Q6_V_vzero()` + `Q6_Vqf32_vmpy_VsfVsf` + `Q6_Vqf32_vadd_Vqf32Vqf32`), `vmpy(0.0f.sf, 0.0f.sf) = 0x00000080.qf32`, and adding into `0x00000000.qf32` emits **`0x400000e9`**. While single-lane loop accumulation followed directly by `v0.sf = v0.qf32` decodes cleanly to `0x00000000`, passing `0x400000e9` into `vror` + **`vadd(v0.qf32, v1.qf32)`** (or merging dual `qf32` accumulators!) loses zero status and swallows smaller nonzero lanes (`0x400000e9 → 0x400000ea → … → 0x400000ed`), converting via `v0.sf = v0.qf32` to **`0x76800001` (`1.2980742e+33`; `0x77000001` after 6 adds)** (`× 2^-7` for `scale_exp_bias=+7` = **`0x73000001` = `1.0141206e+31`**). **Rule:** **NEVER** apply `vadd(Va.qf32, Vb.qf32)` across `vror` trees or dual-accumulator merges; always normalize **`v.sf = v.qf32`** *before* rotating/merging and run the 5-step `vror` tree as **`v0.qf32 = vadd(v0.sf, v1.sf); v0.sf = v0.qf32`**. Enforced in `tests/check_asm.py` and verified by live `q4_dsp_bench_kernel` `kernel_id = 10` (`#160`).
- **CRITICAL — `NG-ISA-11b` HVX `vmpy(v.hf, 1.0h)` FP16 Subnormal FTZ (`#160`):** `vmpy(v.hf, 1.0h)` silently flushes all `2,046` IEEE-754 FP16 subnormals (`0x0001..0x03FF`) to `0.0`. Decode FP16 group scales with pure integer IEEE-754 bit math + **`0x3F000000` (`0.5f`, LSB `2^-24`) Sterbenz subtraction** for **`0.0` ULP exactness across all `63,488 / 63,488` finite FP16 values** (incl. `±0.0h` and all subnormals).
- **CRITICAL — HVX 128B Packet Slot Rules (`#16`):** Enforces at most **1 `vmem` load + 1 `vmem` store** per VLIW packet (not dual `vmem` loads); `vextract` is `isSolo`; `l2fetch` cannot share a packet with `vmem`.
- **Integer Dot Product:** `Vx32.w += vrmpy(Vu32.ub, Vv32.b)` / `.b,.b` / `.ub,.ub` (128×8-bit MACs per cycle — primary workhorse for `K=1` decode on `HVX_Q8_G64`, `HVX_W4_G64`, `HVX_W3_G64`, `HVX_W2_G64`, and `Q8_0`/`Q4_K`/`Q6_K`). **All 6 GGML IQ codebooks fit in signed `int8_t` (max magnitude `<= 62`: `iq2*` `8..43`, `iq3xxs` `4..62`, `iq3s` `1..15`, `iq1s` `-1..+1`)**, enabling direct sign negate + `vrmpy(b, b)` without overflow!
- **VTCM Gather (IQ codebooks):** `vgather(Rt32, Mu2, Vv32.h/.w).h/.w` — **requires VTCM residence** and base alignment (`2 KiB` / region power-of-2); note bank conflict penalty vs LUT-free planar unpack (`hw-gate` measures exact ratio).
- **16-entry Register LUT:** `vlut16` (`Q6_Vb_vlut16_VbVbI`) — ideal for `IQ4_NL` (`kvalues_iq4nl[16]`), `IQ4_XS`, and 4-bit sign/nibble tables **with zero VTCM gather latency**.
- **v81 New HVX helpers:** `Vd32.bf = Vuu32.qf32` (direct QF32 → BF16 conversion), `vilog2` (fast exponent / softmax / softplus approximation), `valign4`.
- **Subnormal FP16 Scale Boost Trick (`llama.cpp#33604` / Diamond v3):** Store boosted `fp16` scales `d' = d * 2^bias` (`scale_exp_bias = +7` or `+8`, e.g. `256×`) and fuse `2^-bias` (`0x1C00` for `2^-8`) into the HMX `bias = mxmem2` per-channel FP16 scale at **0 extra cycles** — prevents subnormal underflow on tiny `W2/W3/W4` groups!
- **Termux + Android 16 Caution (`#20`):** Do not blindly prepend `/vendor/lib64` to `LD_LIBRARY_PATH` when combining Adreno OpenCL + FastRPC (`err 114 / 0x72`). Avoid `HOSTBUF=1` (`llama.cpp#32994`) and clamp FP16 inputs below `±65504` (`llama.cpp#32198`).

---

## 3. Verified Deep-HMX FP16 Croton Layout & Assembly Sequence

Source: `libs/qhl_hmx/src/qhblas_hmx/{qhblas_hmx_matrix_matrix_mpy_hf_sm.S, qhblas_hmx_matrix_matrix_mpy_ahf.c, qhblas_hmx_transfer_row_ahf.c, qhblas_hmx_transfer_column_ahf.c}`.

### 3.1 Tile Dimensions & Alignment
- Atomic FP16 croton: **`32 × 32` FP16 = `1,024` halfwords = `2,048 bytes` (`2 KiB`)**.
- Required VTCM alignment:
  - `matrix_act` (`[32, K]` FP16): **2,048-byte aligned** in VTCM (`num_2K_blocks = K >> 5` contiguous 2 KiB crotons; `K` must be a multiple of 32).
  - `matrix_wgt` (`[K, 32]` FP16): **2,048-byte aligned** in VTCM (`num_2K_blocks = K >> 5` contiguous 2 KiB crotons). For a `[K, 64]` pair (`qhblas_hmx_matrix_matrix_mpy_ahf`), the two `[K, 32]` halves sit sequentially separated by `wgt_stride = (K >> 5) << 11 = K * 64` bytes.
  - `matrix_out` (`[32, 32]` FP16): **2,048-byte aligned** in VTCM (`out_stride = 2048` bytes between left and right halves of `[32, 64]`).
  - `vtcm_bias_shift_scale`: **256-byte aligned** in VTCM (`256 B` block).

### 3.2 Exact Control Words (`[32, K] × [K, 32] → [32, 32]`)
```c
const uint32_t num_2K_blocks = K >> 5;                      /* K must be multiple of 32 */
const uint32_t act_ctrl      = (num_2K_blocks << 11) | 0x7Cu; /* 32x1 spatial plane mask */
const uint32_t wgt_ctrl      = (num_2K_blocks << 11) - 1u;    /* weight stream bytes - 1 */
const uint32_t out_ctrl      = 0x00000000u;
```
> **CRITICAL SILICON LIMIT (`hw-gate` `#25`):** **`wgt_ctrl` is 16-bit (`max 65,535 B` = `K = 1,024` FP16 per single HMX op)!**
> - `K = 32`: `num_2K_blocks = 1`, `act_ctrl = 0x087C`, `wgt_ctrl = 0x07FF` (`2,047`).
> - `K = 1024` (**MAX per op**): `num_2K_blocks = 32`, `act_ctrl = 0x1007C`, `wgt_ctrl = 0xFFFF` (`65,535`, `64 KiB`).
> - `K = 2048`: Single-op `wgt_ctrl = 0x1FFFF` **FAILS silently (`max_err = 64`)** on live SM8850! **MUST chain `2 × K=1024` MAC packets before a single `cvt.hf = acc(#2)` -> `max_err = 0`, `26.89–26.97 TFLOPS` (`328.9 cyc`)!** (Acc-only `K=1024`: **`27.41 TFLOPS`**, 93.7% of 29.25 TFLOPS peak.)

### 3.3 Exact Raw v73+/v81 Assembly Sequence (`qhblas_hmx_matrix_matrix_mpy_hf_sm.S`)
```asm
// R0 = matrix_act (VTCM, 2KB aligned, [32 x K] FP16 crotons)
// R1 = act_ctrl   ((K>>5) << 11) | 0x7C
// R2 = matrix_wgt (VTCM, 2KB aligned, [K x 32] FP16 crotons)
// R3 = wgt_ctrl   ((K>>5) << 11) - 1
// R4 = matrix_out (VTCM, 2KB aligned, [32 x 32] FP16 croton)
// R5 = out_ctrl   0
// [R29 + 0] = vtcm_bias_shift_scale (VTCM, 256B aligned)
{
    activation.hf = mxmem(R0, R1):deep;
    weight.hf     = mxmem(R2, R3);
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
    mxmem(R4, R5) = cvt;
}
```
> **Multi-`K` Chunk Accumulation (verified on `libnative.a`):**
> `activation.hf` + `weight.hf` **accumulates** into the internal HMX accumulator across consecutive MAC packets without intermediate FP16 rounding. You can split large `K` (e.g. `K = 2048` into 2×1024 or `K = 8192` into 4×2048) to reduce VTCM weight footprint:
> 1. Ensure clean accumulator before chunk 0 (`mxclracc.hf`, or rely on the previous `cvt.hf = acc(#2)` having cleared it).
> 2. Issue `{ activation.hf = mxmem(a_t, act_ctrl):deep; weight.hf = mxmem(w_t, wgt_ctrl); }` for `t = 0 .. T-1`.
> 3. Issue `bias = mxmem2(R7)` → `cvt.hf = acc(#2)` → `mxmem(out, #0) = cvt` **once** after the final chunk.

### 3.4 Verified 256-Byte `bias = mxmem2(R7)` Layout & `R6` Control Bits
**Verified functionally on BOTH Qualcomm's `libnative.a` AND live SM8850 silicon (`hw-gate` `#25`: `max_err = 0`, `0/2048` mismatches on non-const AHF!):**

> **WARNING (silent-zero bug):** On arch ≥ v73 (including v81), leaving the 256 B `bias` block zero-filled sets `scale[c] = 0.0` for all 32 output channels and **silently zeroes the entire output tile!**

- For `[32, 32]` FP16 output (`cvt.hf = acc(R6)`), bytes `0x00..0x7F` hold **32 output channel descriptors** (`c = 0..31`), 4 bytes each (`uint16_t pair[2]`):
  ```c
  struct hmx_hf_bias_entry {
      uint16_t scale_fp16; /* byte 4*c + 0: IEEE-754 binary16 multiplier s[c] */
      uint16_t bias_fp16;  /* byte 4*c + 2: IEEE-754 binary16 additive bias b[c] */
  };
  ```
- Effective per-channel conversion formula (tested with `acc = -4, +4`, `s = 2.0`, `b = 3.0` → `-5.0, +11.0`):
  $$\text{out}[r, c] = \text{fp16}\!\left(s[c] \cdot \text{acc}[r, c] + b[c]\right)$$
- **Identity pass (`out = 1.0 * acc + 0.0`):**
  ```c
  uint32_t bias_id[64] __attribute__((aligned(256)));
  for (int c = 0; c < 32; ++c) bias_id[c] = 0x00003C00u; /* scale = 1.0 (0x3C00), bias = 0.0 */
  for (int c = 32; c < 64; ++c) bias_id[c] = 0x00000000u; /* bytes 0x80..0xFF unused for 32ch */
  ```
  *Bonus:* For dequantized groupwise tiles or output scaling (e.g., GDN/QSA `1/sqrt(d)` or per-channel post-scale!), `scale_fp16` fuses the multiply for free at 0 HVX cycles!
- **Observed `R6` control bits for `cvt.hf = acc(R6)` (`libnative.a`):**
  - `bit 0 (0x01)`: `RETAIN_ACC` — `0` clears accumulator after `cvt.hf`; `1` retains accumulator contents.
  - `bit 1 (0x02)`: `NO_RELU` — `0` applies ReLU clamp `max(0, s*acc + b)`; `1` emits signed `s*acc + b`.
  - Therefore **`R6 = 2` (`0b10`)** = *signed linear output + auto-clear accumulator* (matches `qhblas_hmx_matrix_matrix_mpy_hf_sm.S`).
  - Do **not** rely on undocumented upper bits (`r6 >= 4`) without silicon verification.

### 3.5 Spatial-Major Element Permutation Formula
Within each `32 × 32` FP16 croton (`uint16_t croton[1024]`), adjacent even/odd rows `(2p, 2p+1)` for `p = 0..15` are interleaved halfword-by-halfword across 16 HVX vectors (each 128 B vector holds 2 rows × 32 FP16 = 64 halfwords):
```c
/* Identical mapping for activation [m, k], weight [k, n], AND output [m, n] tiles: */
static inline uint32_t hmx_croton_idx_hf(uint32_t r, uint32_t c) {
    /* r in [0..31], c in [0..31] -> halfword index in [0..1023] */
    return 32u * (r & ~1u) + 2u * c + (r & 1u);
}
```
Verified on `libnative.a`: setting `act[m=0, k=5] = 2.0` (`idx = 10`) and `wgt[k=5, n=7] = 3.0` (`idx = 143`) yields `out[m=0, n=7] = 6.0` (`idx = 14`).

**Fast HVX Packing Path (`K % 64 == 0`, zero `vdelta`!):**
For any `32 × K` row block (`K` multiple of 64) or `K × 64` column block (`N` multiple of 64), pair consecutive row vectors `vRow1` (even row, 64 FP16) and `vRow2` (odd row, 64 FP16) with a single instruction:
```c
HVX_VectorPair vPair = Q6_W_vshuff_VVR(vRow2, vRow1, -2);
/* lo(vPair) -> croton k_blk+0 (cols 0..31 interleaved)
 * hi(vPair) -> croton k_blk+1 (cols 32..63 interleaved), stride = 16 HVX vecs (2 KiB) for act,
 *              or stride = K/2 HVX vecs (K*64 B) for [K, 64] weight halves. */
```
When our bare-metal `.S` dequantizers unpack `IQ*` or `HVX_W*_G64` weights straight into VTCM HMX crotons for batch `M >= 8` (prefill / DFlash2 8-token verify), they should emit **directly in spatial-major interleaved row pairs** via `vshuff(..., -2)` — eliminating any separate weight-transpose pass!

**Benes Permute Tables (verbatim from `qhl_hmx` for `K == 32` pack & output un-pack):**
```c
/* Input pack (row-major 32x32 pair [a0..a31, a32..a63] -> [a0,a32,a1,a33,...,a31,a63]) */
static const uint8_t vrdelta_ctrl_in[128] __attribute__((aligned(128))) = {
    0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,
    0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,
    0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,
    0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E
};
static const uint8_t vdelta_ctrl_in[128] __attribute__((aligned(128))) = {
    0x00,0x00,0x04,0x04,0x0A,0x0A,0x0E,0x0E,0x14,0x14,0x10,0x10,0x1E,0x1E,0x1A,0x1A,
    0x28,0x28,0x2C,0x2C,0x22,0x22,0x26,0x26,0x3C,0x3C,0x38,0x38,0x36,0x36,0x32,0x32,
    0x10,0x10,0x14,0x14,0x1A,0x1A,0x1E,0x1E,0x04,0x04,0x00,0x00,0x0E,0x0E,0x0A,0x0A,
    0x38,0x38,0x3C,0x3C,0x32,0x32,0x36,0x36,0x2C,0x2C,0x28,0x28,0x26,0x26,0x22,0x22,
    0x20,0x20,0x24,0x24,0x2A,0x2A,0x2E,0x2E,0x34,0x34,0x30,0x30,0x3E,0x3E,0x3A,0x3A,
    0x08,0x08,0x0C,0x0C,0x02,0x02,0x06,0x06,0x1C,0x1C,0x18,0x18,0x16,0x16,0x12,0x12,
    0x30,0x30,0x34,0x34,0x3A,0x3A,0x3E,0x3E,0x24,0x24,0x20,0x20,0x2E,0x2E,0x2A,0x2A,
    0x18,0x18,0x1C,0x1C,0x12,0x12,0x16,0x16,0x0C,0x0C,0x08,0x08,0x06,0x06,0x02,0x02
};

/* Output unpack (spatial-major -> [row 2p cols 0..31, row 2p+1 cols 0..31]) */
static const uint8_t vrdelta_ctrl_out[128] __attribute__((aligned(128))) = {
    0x00,0x00,0x40,0x40,0x42,0x42,0x02,0x02,0x44,0x44,0x04,0x04,0x06,0x06,0x46,0x46,
    0x48,0x48,0x08,0x08,0x0A,0x0A,0x4A,0x4A,0x0C,0x0C,0x4C,0x4C,0x4E,0x4E,0x0E,0x0E,
    0x50,0x50,0x10,0x10,0x12,0x12,0x52,0x52,0x14,0x14,0x54,0x54,0x56,0x56,0x16,0x16,
    0x18,0x18,0x58,0x58,0x5A,0x5A,0x1A,0x1A,0x5C,0x5C,0x1C,0x1C,0x1E,0x1E,0x5E,0x5E,
    0x20,0x20,0x60,0x60,0x62,0x62,0x22,0x22,0x64,0x64,0x24,0x24,0x26,0x26,0x66,0x66,
    0x68,0x68,0x28,0x28,0x2A,0x2A,0x6A,0x6A,0x2C,0x2C,0x6C,0x6C,0x6E,0x6E,0x2E,0x2E,
    0x70,0x70,0x30,0x30,0x32,0x32,0x72,0x72,0x34,0x34,0x74,0x74,0x76,0x76,0x36,0x36,
    0x38,0x38,0x78,0x78,0x7A,0x7A,0x3A,0x3A,0x7C,0x7C,0x3C,0x3C,0x3E,0x3E,0x7E,0x7E
};
static const uint8_t vdelta_ctrl_out[128] __attribute__((aligned(128))) = {
    0x00,0x00,0x3C,0x3C,0x38,0x38,0x04,0x04,0x30,0x30,0x0C,0x0C,0x08,0x08,0x34,0x34,
    0x20,0x20,0x1C,0x1C,0x18,0x18,0x24,0x24,0x10,0x10,0x2C,0x2C,0x28,0x28,0x14,0x14,
    0x00,0x00,0x3C,0x3C,0x38,0x38,0x04,0x04,0x30,0x30,0x0C,0x0C,0x08,0x08,0x34,0x34,
    0x20,0x20,0x1C,0x1C,0x18,0x18,0x24,0x24,0x10,0x10,0x2C,0x2C,0x28,0x28,0x14,0x14,
    0x3E,0x3E,0x02,0x02,0x06,0x06,0x3A,0x3A,0x0E,0x0E,0x32,0x32,0x36,0x36,0x0A,0x0A,
    0x1E,0x1E,0x22,0x22,0x26,0x26,0x1A,0x1A,0x2E,0x2E,0x12,0x12,0x16,0x16,0x2A,0x2A,
    0x3E,0x3E,0x02,0x02,0x06,0x06,0x3A,0x3A,0x0E,0x0E,0x32,0x32,0x36,0x36,0x0A,0x0A,
    0x1E,0x1E,0x22,0x22,0x26,0x26,0x1A,0x1A,0x2E,0x2E,0x12,0x12,0x16,0x16,0x2A,0x2A
};
/* Tip: for two adjacent [32x32] output tiles (N=64), you can also use Q6_W_vdeal_VVR(vHi, vLo, -2)
 * instead of 4x vrdelta/vdelta + vshuff(-64)! Verify exact pair ordering against libnative.a. */
```
*Optimization note for `[32, 64]` output unpack:* `qhl_hmx` calls `vrdelta` + `vdelta` on `vRow1` (left tile) and `vRow2` (right tile), then `Q6_W_vshuff_VVR(vRow2, vRow1, -64)`. Replacing both with a single `Q6_W_vdeal_VVR(vRow2, vRow1, -2)` separates even rows (`lo`) and odd rows (`hi`) across all 64 FP16 lanes in **1 HVX instruction instead of 5**!

---

## 4. QuRT HMX Locking, Power Votes & FastRPC / `dspqueue`

### 4.1 Critical `qurt_hmx.h` API Distinction
- `int qurt_hmx_lock(void);` — takes **NO arguments**! (Passing `QURT_HMX_NON_SHARED_LOCK` is a compile error; use `qurt_hmx_lock2` instead!)
- `int qurt_hmx_lock2(unsigned int type);` — `type` is `QURT_HMX_NON_SHARED_LOCK (0U)` or `QURT_HMX_SHARED_LOCK (1U)`.
- `int qurt_hmx_unlock2(unsigned int type);` — clears HMX accumulators on non-shared unlock (or last shared unlock).
- **Recommended SDK 6.7 / v81 path (`HAP_compute_res.h`):**
  - Acquire VTCM once via `HAP_compute_res_attr_set_vtcm_param_v2` + `HAP_compute_res_attr_set_cache_mode` + `HAP_compute_res_acquire()`.
  - Lock HMX directly around compute windows via `HAP_compute_res_hmx_lock3()` / `HAP_compute_res_hmx_unlock3()` (or `lock4` if supported by capability mask; fallback to `qurt_hmx_lock2(QURT_HMX_NON_SHARED_LOCK)`).
- **Thread Co-Residency Warning (`qurt_hmx.h` line 196):** `qurt_hmx_assign` explicitly notes *"If the target thread has HVX enabled, it cannot have HMX enabled"* under certain context modes. Verify on SM8850 silicon whether the same worker thread may lock both 128B HVX and HMX simultaneously, or dedicate 1 HMX-dispatch thread coordinating with HVX dequant/DMA threads via lock-free VTCM atomics (dedicated HMX thread is also cleaner for overlapping HVX dequant of tile `t+1` with HMX MAC of tile `t`!).

### 4.2 Power, Clock Votes & Android 16 Skel Link Recipe (Verified Live SM8850 `#25`)
- **Capability query quirk:** `HMX_SUPPORT_DEPTH` and `HMX_SUPPORT_SPATIAL` both read `0` on SM8850 even though HMX works — gate on `HAP_compute_res_attr_set_hmx_param(&attr, 1)` + `HAP_compute_res_hmx_lock()`!
- **Peak clock recipe:** `HAP_power_set_DCVS_v3(MAX)` + `CENG_bus(MAX)` + `HAP_power_set_HMX_v2(EXP_MAX)` locks **core `2,112 MHz`**, **HMX `1,785 MHz`**. **DO NOT call `HAP_power_set_mips_bw` without MIPS** — it drops core clock down to `1,824 MHz`! Relax to `NOM` when idle in server mode.
- **Working Android 16 skel link recipe (fixes `0x80000406`, zero `NEEDED` libs):**
  ```bash
  # Extract QuRT HMX/uDMA objects from SDK 6.7.0.0:
  ar x $HEXAGON_SDK_ROOT/rtos/qurt/computev81/lib/pic/libqurt.a qurt_hmx_asm.o qurt_user_dma.o
  hexagon-clang -mv81 -mhvx -mhvx-length=128B -mhmx -O3 -G0 -fPIC -shared \
    -nodefaultlibs -Wl,-Bsymbolic -Wl,--unresolved-symbols=ignore-all \
    *.o qurt_hmx_asm.o qurt_user_dma.o \
    $TOOLS/target/hexagon/lib/v81/G0/pic/libgcc.a $TOOLS/target/hexagon/lib/v81/G0/pic/libm.a \
    -o libq4_dsp_skel.so
  ```
  Host link: drop `-lpthread` (built into bionic), omit hard-linked `rpcmem_init/deinit`, and **always** append `&_dom=cdsp` to FastRPC URI!

### 4.3 `dspqueue` (`ERR 0xe` — N/A!) vs Time-Sliced Lock-Free RPCMEM Ring (`NG-FASTRPC-10S-WDOG`)
- **Live SM8850 note (`#25` / `#62` / `#91`):** `dspqueue` returns **`ERR 0xe`** and `ASYNC_FASTRPC = 0` on NX809J Android 16 unsigned PD — use the lock-free RPCMEM SPSC ring with **Two-Tier RAM** (`3.50 GiB` simultaneous DSP VA via `fastrpc_mmap(FASTRPC_MAP_FD)` + `4.5–5.5 GiB` warm host `posix_memalign` pool executed in-place by pinned `6T [2..7]` Oryon NEON `vdotq_s32` via `host_offload_bitmap`, saving `3×` copy amplification!).
- **Our architecture ([q4_ipc.h](../include/q4_ipc.h)):**
  - **CRITICAL `NG-FASTRPC-10S-WDOG` Rule (verified live SM8850 `#104`!):** SM8850 Android 16 CDSP **force-kills any single FastRPC call at exact `10.0 s` wall time** (`FASTRPC_USERPD_TIMEOUT` → `AEE_ECONNRESET = 0x8000040d`, freezes `dsp_state=3`, 0 tombstones, 0 SSR) — whether busy spinning (`10.01 s`) **or** idle sleeping with HVX unlocked (`10.04 s`)!
    - **Required pattern (`0` ABI change, verified 35/35 steps / `14.42 s` `rc=0x0`):** `q4_dsp_run_ring_loop` **self-returns `AEE_SUCCESS` every `4.0 s`** (`(HAP_perf_get_time_us() - loop_t0_us) >= 4000000ULL`, keeping `r->dsp_state = Q4_DSP_IDLE`; set `Q4_DSP_SHUTDOWN` **only** on `ring_stop`/`shutdown_req`). That gives a `2.5×` safety margin under `10.0 s` for just **1 re-entry (`~25 µs`) per 4 s = `0.0006%` overhead** (per-token ioctl overhead remains ~0 µs inside each 4 s burst!).
    - On the host, `dsp_ring_worker_fn` blocks on **`cond_wait` while idle** and re-enters `q4_dsp_run_ring_loop` on demand while `!ring_stop_req` (so `--serve` stays alive indefinitely with 0 wasted RPCs). Keep every individual `FORWARD_TRUNK` call `< 10 s`, and abort `q4_ipc_ring_submit_and_pump` **immediately** if `ring_loop_exited` / `ring_loop_rc != 0` (logging `ring_loop_rc=0x%x`).
  - Inside each active 4 s slice (including per-layer **MoE miss-wait mailbox**!), host and DSP poll 128B-aligned RPCMEM atomics with explicit DSP D-cache maintenance.
  - **CRITICAL Cache Coherency Rule (verified live SM8850 `#71`!):** `rpcmem_alloc2(..., RPCMEM_FLAG_UNCACHED)` **ONLY marks the ARM64 PTE uncached** — `fastrpc_mmap(FASTRPC_MAP_FD)` + `HAP_mmap_get` maps the page **WB-cached in Hexagon's non-snooped L1D/L2!** Bare `__atomic_load_n` on DSP spins forever on stale L1D/L2 lines (`Q4_OP_PING` timeout). DSP **MUST** call `qurt_mem_cache_clean(addr, sz, ..., QURT_MEM_DCACHE)` around every shared IPC boundary:
    - `q4_ipc_ring_t` (`52,096 B`) has **0 host/DSP 128B cacheline overlap**: `[0..127]` static hdr, `[128..255]` `host_ctrl` (host-only), `[256..383]` `dsp_ctrl` (DSP-only), `[384..2431]` `regions[32]` (host-written), `[2432..2687]` `state` (serialized), `[2688..2815]` `miss_mb` line 0 (DSP-only at runtime; host sets `cpu_{x_moe,y_out}` once before `Q4_OP_INIT` -> invalidate once on `INIT`!), `[2816..2943]` `miss_mb` line 1 (host-only during wait; if DSP zeroes before `dsp_req_seq++`, DSP must `FLUSH` line 1 before `dsp_req_seq++`!), `[2944..11135]` `miss_mb.entries[256]` (strict ping-pong: DSP `FLUSH`es before `dsp_req_seq++`, never writes during wait, `INVALIDATE`s after ready bit!), `[11136..27519]` `cmds[64]` (`256 B`/slot, host-only write), `[27520..52095]` `cpls[64]` (`384 B`/slot, DSP-only write).
    - `q4_exp_slot_t` (`32 B` each, 2 slots/64B line, 4 slots/128B line): `state` (host) & `ref_count` (DSP) share the same 32B entry — DSP MUST use **`QURT_MEM_CACHE_FLUSH_INVALIDATE`** (never bare `INVALIDATE` while a sibling `ref_count` may be dirty!) and flush immediately after updating `ref_count`.
    - For large weight/expert-cache buffers, keep `CENG_bus MAX` active (also boosts ARM64 CPU `6T [2..7]` NEON Path-3 up to **`72.98 GB/s`** per `#62`!), and read Tier-1 experts on DSP via **`uDMA srcbypass=1`** (`75.36 GB/s`, bypasses Hexagon L2). Note `fastrpc_mmap` CPU writes are hardware-coherent into DRAM without `dc cvac` (`#62`), though keeping `DMA_BUF_SYNC` default-on (`--no-dmabuf-sync` A/B flag) is safest.

---

## 5. QuRT User DMA (`uDMA`) Descriptor Contract

Source: `udma.h` + `hexagon_protos.h` + `qurt_user_dma.h`.

### 5.1 Type 0 (1D Transfer, 16 bytes on ILP32 DSP)
> **3 MANDATORY SM8850 uDMA SILICON RULES (`hw-gate` `#25` — `75.36 GB/s` DDR→VTCM!):**
> 1. Issuing thread **MUST hold `qurt_hvx_lock(128B)`** — otherwise faults with `0x8000040d`.
> 2. Descriptors **MUST reside in DDR (`memalign(64)`), NOT in VTCM** — VTCM descriptors fault with `0x8000040d`!
> 3. Before reusing a descriptor (`dstate = 0`), **MUST call `qurt_mem_cache_clean(desc, sz, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE)`** — L1-only `dccleaninva` leaves stale `dstate = 1` in L2/DDR and causes **silent DMA skip**!

```c
/* 64-byte aligned in DDR (NOT VTCM!) */
typedef struct hexagon_udma_descriptor_type0_s {
    void        *next;         /* 32-bit DSP VA of next descriptor, or NULL */
    unsigned int length    :24;/* transfer length in bytes (max 16 MiB - 1) */
    unsigned int desctype  :2; /* 0 = TYPE0 (1D), 1 = TYPE1 (2D ROI) */
    unsigned int dstcomp   :1; /* 0 = none, 1 = DLBC */
    unsigned int srccomp   :1; /* 0 = none, 1 = DLBC */
    unsigned int dstbypass :1; /* 1 = bypass L2 cache on destination write */
    unsigned int srcbypass :1; /* 1 = bypass L2 cache on source read (LPDDR -> VTCM!) */
    unsigned int order     :1; /* 1 = enforce completion ordering before next desc */
    unsigned int dstate    :1; /* set 0 before launch; HW sets 1 on completion */
    void        *src;          /* 32-bit DSP VA of source */
    void        *dst;          /* 32-bit DSP VA of destination */
} hexagon_udma_descriptor_type0_t;
```

### 5.2 Type 1 (2D ROI Transfer, 32 bytes on ILP32 DSP)
Same first 16 bytes with `desctype = 1`, followed by:
`allocation:28 | padding:4`, `roiwidth:16 | roiheight:16`, `srcstride:16 | dststride:16`, `srcwidthoffset:16 | dstwidthoffset:16`.

### 5.2B Verified 40-Bit Extended-VA User-DMA (`desc_type = 10` — Breaks `3.50 GiB` Wall! `#127` / `#129`)
SDK `6.7.0.0`'s `udma.h` only defines legacy `type0` (16 B) and pre-v75 `type1` (32-bit VAs). On live **SM8850 Hexagon v81 (`ARCH_VER=0x8081`)**, `dma40_qos_probe` (`#129`) verified **full 40-bit DMA addressing across `15 × 512 MiB = 7.50 GiB` simultaneous (`va = 0x0100000000..0x02c0000000`, `pa = 0x7fe0000000..0x7e20000000`, `3/3` sentinels MATCH, 0 aliasing)** across `NS|R`, `WB|R`, and `NS|RW`, plus mixed **`2.0 GiB` 32-bit `MAP_FD` + `5.5 GiB` 40-bit extended = `7.50 GiB`**!

- **Host mapping (`libcdsprpc.so`):** `fastrpc_mem_request` resolves **`NULL`** on device — use `fastrpc_mmap()` with **`FASTRPC_MAP_FD_DELAYED_EXTENDED` (`18`)** or **`FASTRPC_MAP_FD_EXTENDED` (`17`)**.
- **DSP mapping (`HAP_mem.h`):** Declare **`#pragma weak HAP_mem_request`** (resolved dynamically from `fastrpc_shell_unsigned_3` — absent from static `.a` libs!). Call `HAP_mem_request(&payload)` with `HAP_MEM_MAP (3)` and **`HAP_MEM_FLAGS_EXTENDED_MAP (2)`** (`HAP_MEM_CACHE_NON_SHARED = 0x20`, `HAP_PROT_READ = 0x01`). `512 MiB` `HAP_MEM_MAP + UNMAP` RTT = **`p50 = 225.7 µs`** (`26×` faster than 32-bit `5,941 µs`!).
- **Descriptor rules (32 B `dma_desc_2d_v81_t`, `memalign(64)` in DDR, NOT VTCM):**
  - 1D Type-0 descriptors are **32-bit only**. For contiguous 1D transfers > `4 GiB` (`size <= 15 MiB`), use the **32-byte 2D descriptor** with `desc_type = 10` (`9` = 2D 32-bit), `src_upper = (uint8_t)(src_va >> 32)`, `dst_upper = (uint8_t)(dst_va >> 32)`, `nrows = 1`, `row_size = size`, `src_bypass = 1`, `dst_bypass = 1`.
  - **NEVER dereference a 40-bit VA (`va >> 32 != 0`) as an ILP32 C/HVX pointer!** Stage exclusively into 32-bit VTCM via `desc_type = 10` `uDMA`.
  - Always issue `asm volatile(" release(%0):at" : : "r"(desc))` before `dmstart`/`dmlink`, step any `Q6_dccleaninva_A` loop by **`64 B`** (L1D line size on `v73+`, NOT `128 B`!), and flush+invalidate descriptors in DDR (`QURT_MEM_DCACHE`) before resetting `dstate = 0`.
- **Measured live sustained 1.0 GiB 40-bit BW (`slab[14]`):** **`62.46 GB/s`** (`srcbypass=1 dmlink-chain`, `EXACT`), `62.04 GB/s` (`cached dmstart`), `60.68 GB/s` (`srcbypass=1 dmstart`) — vs 32-bit control Type-0 `70.63`, Type-9 `71.42`, Type-10 `71.39 GB/s`. *(A/B-test 40-bit direct DSP `uDMA` `62.46 GB/s` vs Path-3 concurrent `uDMA+CPU 6T` `70.19 GB/s` on full `W4_max` decode & `M>=8` HMX verify!)*
- **FastRPC QoS (`remote.h`):** `FASTRPC_POLL_MODE` does **not** exist in SDK `6.7.0.0`. Use `remote_session_control(DSPRPC_CONTROL_LATENCY, &ctrl, sizeof(ctrl))` with `ctrl.enable = RPC_POLL_QOS (3)` and **`ctrl.latency = 1000` (`µs`)** → cuts RTT **`93.7 → 56.0 µs` (`−40%`, 1 ms idle `59.1 µs`)**. Do **not** pass `10000 µs` (rejected with `rc = 0xe`).

### 5.3 Instructions & Semantics
| Intrinsic | Assembly | Purpose |
| :--- | :--- | :--- |
| `Q6_dmstart_A(desc)` | `dmstart(Rs)` | Start asynchronous DMA chain from `desc` |
| `Q6_dmlink_AA(cur, next)` | `dmlink(Rs, Rt)` | Atomically append `next` to running chain (`cur`) |
| `Q6_R_dmwait()` | `Rd = dmwait` | Stall thread until active DMA chain completes; returns status |
| `Q6_R_dmpoll()` | `Rd = dmpoll` | Non-blocking check of DM0 status (`0=IDLE, 1=RUN, 2=ERROR`) |
| `Q6_R_dmsyncht()` / `qurt_user_dma_dmsyncht()` | `Rd = dmsyncht` | Full thread DMA memory barrier |

### 5.4 `uDMA` vs `l2fetch` Usage Rule
- **MoE Expert Streaming (LPDDR → VTCM):** Use **Type 0 `uDMA` with `srcbypass = 1, dstbypass = 1`** to avoid polluting cDSP L2 cache with cold 1.1–1.7 MiB routed experts! Chain `[gate, up, down]` or issue 1 single contiguous transfer of `expert.total_bytes` (`712 KiB – 1,728 KiB`) into VTCM ping-pong slot `buf[idx ^ 1]` while HVX/HMX computes `buf[idx]`.
- **Dense Projections & GDN/QSA Streaming:** Compare `uDMA` ping-pong (`64–256 KiB` slabs) vs `Q6_l2fetch_AP(addr, (stride<<32)|(width<<16)|height)` on silicon. For `K=1` decode where each weight byte is read once, `uDMA srcbypass=1` streams directly from DDR to VTCM at peak memory bandwidth without evicting hot activations/norm weights from L2.
- **DMA-vs-Host Coherency & `NG-ODIR-DMABUF` (verified live SM8850 `#91`):** With `srcbypass = 1`, `uDMA` reads straight from LPDDR/LLC. On Android 16 (kernel 6.12), `rpcmem_alloc2` DMA-BUF `system` heap mappings carry `VM_PFNMAP`/`VM_IO`, so **direct `O_DIRECT pread()` into an `rpcmem` mapping fails with `EFAULT (errno=14)`!** Use 4 KiB-aligned `posix_memalign` for Tier-2 host RAM (zero-copy `O_DIRECT`, reduces DMA-BUF usage `7.0 → 3.4 GiB`) and a per-worker 4 KiB-aligned `posix_memalign` bounce buffer + non-temporal copy (`0.09 ms/exp` @ `13.6 GB/s` 1T) + `DMA_BUF_IOCTL_SYNC` when populating Tier-1 DMA-BUF slots (`dmabuf_fd >= 0`).

---

## 6. Host Functional Simulation of HMX (`libnative.a`)

Qualcomm ships a complete x86_64 host functional simulator inside Docker at:
`/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/libnative/lib/libnative.a`

Compile unit tests verifying HMX croton packing, bias scaling, multi-`K` accumulation, and HVX permutations **without ADB**:
```bash
LN=/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/libnative
clang -no-pie -D__HMX__ -D__HMX_ARCH__=81 -D__HEXAGON_ARCH__=81 \
  -D__HVX__ -D__HVX_LENGTH__=128 -I"$LN/include" \
  my_hmx_test.c "$LN/lib/libnative.a" -lm -o my_hmx_test && ./my_hmx_test
```
> **Note:** `-no-pie` is required so static VTCM test arrays reside below `4 GiB` (because `Q6_mxmem_cvt_RR_HVXDBL` takes a 32-bit `Word32` address on x86_64). Use `libnative.a` strictly for **functional correctness**; performance and hardware exception rules (like VTCM address checks and locking) must be tested on real SM8850 silicon.

---

## 7. 8 MB (`8,192 KiB`) VTCM Static Memory-Map Plan

No dynamic heap allocation inside the token loop. All regions are carved once at `Q4_OP_INIT` with **2,048-byte alignment** (minimum 128 B for HVX vectors; 2 KiB for HMX crotons and `vgather` pools).

### 7.1 Permanent Pinned Region (`0x000000 .. 0x018000` = `96 KiB`, Always Resident)

| Offset (KiB) | Size (KiB) | Alignment | Contents |
| :---: | :---: | :---: | :--- |
| `0` | `2` | `2 KiB` | `iq2xxs_grid[256]` (`u64`, 2,048 B) |
| `2` | `4` | `2 KiB` | `iq2xs_grid[512]` (`u64`, 4,096 B) |
| `6` | `8` | `2 KiB` | `iq2s_grid[1024]` (`u64`, 8,192 B) |
| `14` | `2` | `2 KiB` | `iq3xxs_grid[256]` (`u32`, 1,024 B + pad) |
| `16` | `2` | `2 KiB` | `iq3s_grid[512]` (`u32`, 2,048 B) |
| `18` | `16` | `2 KiB` | `iq1s_grid[2048]` (`u64`, 16,384 B; shared by `IQ1_S` & `IQ1_M`) |
| `34` | `2` | `2 KiB` | `ksigns_iq2xs[128]` (128 B) + `ksigns64[128]` (1,024 B) + `kmask_iq2xs[8]` + `kvalues_iq4nl[16]` |
| `36` | `2` | `256 B` | HMX `bias_identity[64]` (`u32` = `0x00003C00`) + scratch dynamic scale `bias_dyn[64]` × 7 |
| `38` | `2` | `128 B` | `vrdelta_ctrl_in`, `vdelta_ctrl_in`, `vrdelta_ctrl_out`, `vdelta_ctrl_out` + FWHT sign tables |
| `40` | `16` | `128 B` | Free / extra scratch *(NOTE: `uDMA` descriptors MUST live in **DDR** `memalign(64)`, NOT VTCM — see Sec. 5.1!)* |
| `56` | `40` | `2 KiB` | Small LUTs (`exp2`/SiLU/softplus piecewise poly coeffs), thread barrier cachelines, HC `4×4` scratch |
| **Total Pinned** | **96 KiB** | | **1.17% of 8,192 KiB** |

*(When running a pure `Q4-RM11-HVX` pack with zero GGML `IQ*` tensors, offsets `0..36 KiB` may be reclaimed, though 36 KiB is negligible.)*

### 7.2 Overlay Mode A — Fused Routed MoE (`gate` + `up` + `SwiGLU` + `down`, `K_batch ∈ [1..64]`)

Every single routed expert in **both** `GSQ-RCO IQ3_XXS` (max trunk `1,320 KiB`, `blk.40` `Q4_K` `1,728 KiB`) and `Q4-RM11-HVX` (`W2=864 KiB`, `W3=1,248 KiB`, `W4=1,632 KiB`, mixed `W4/W4/Q8=2,144 KiB`) fits **entirely inside a single ping-pong staging buffer**!

| Offset (KiB) | Size (KiB) | Contents |
| :---: | :---: | :--- |
| `96` | `2,176` | **Expert DMA Slot A** (holds 1 complete compressed routed expert: `gate + up + down`; covers `IQ3_S` `1,320 KiB`, `blk.40 Q4_K` `1,728 KiB`, `HVX W4` `1,632 KiB`, AND `W4/W4/Q8` `2,144 KiB`! Note: rare single `Q8/Q8/Q8` expert `3,168 KiB` streams per-matrix) |
| `2,272` | `2,176` | **Expert DMA Slot B** (uDMA prefetches expert `e_{i+1}` with `srcbypass=1` while executing `e_i` from Slot A!) |
| `4,448` | `512` | Input activations `x_moe[K, 2048]` FP32 (`K<=64`) or dual FP16+Q8 (`K<=64`: `256 KiB` FP16 + `128 KiB` Q8_G64 + FWHT rotated `x_rot`) |
| `4,960` | `512` | Output accumulator `y_moe[K, 2048]` FP32 (weighted sum across top-8 routed + shared expert) |
| `5,472` | `384` | Intermediate `gate[K, 512]` FP32 (`128 KiB`) + `up[K, 512]` FP32 (`128 KiB`) + `act = silu(gate)*up` (`128 KiB`, quantized to FP16/Q8 for `down`) |
| `5,856` | `256` | **HMX Act Crotons** double-buffered: `2 × [32, 2048]` FP16 (`2 × 128 KiB`) |
| `6,112` | `512` | **HMX Wgt Crotons** double-buffered: `2 × [2048, 64]` FP16 (`2 × 256 KiB`) — HVX dequantizes next `64` cols straight into spatial-major crotons while HMX runs current `64` cols! |
| `6,624` | `16` | **HMX Out Crotons** double-buffered: `4 × [32, 64]` FP16 (`4 × 4 KiB`) |
| `6,640` | `256` | Per-thread HVX dequant/transpose scratch (`12 × 21 KiB`) |
| `6,896` | `1,296` | **Free Headroom / Residual `H[K, 4, 2048]` slice** (at `K=1..8`, full 4-stream residual `4×2048×4 B = 32 KiB/tok` stays right inside VTCM!) |
| **Total** | **8,192 KiB** | **Exact fit inside 8 MB VTCM** |

> **Why whole-expert VTCM fusion wins for `K=1` decode AND `K=8` DFlash2 verify:**
> `x_moe` (`8 KiB` at `K=1`, `64 KiB` at `K=8`) and `act[K, 512]` (`2 KiB` at `K=1`, `16 KiB` at `K=8`) **never touch LPDDR** between `gate`, `up`, `SwiGLU`, and `down`. For an 8-token DFlash2 verify step, **expert grouping** (sorting the `8 × 8 = 64` `(token, slot)` assignments by `expert_id`) loads each unique expert **once** into Slot A/B and multiplies all tokens routed to it together!

### 7.3 Overlay Mode B — Dense Projections & Chunked HMX Gated DeltaNet (`30` layers)

Reuses offset `96..8,192 KiB` while inside the token-mixer sub-block (before MoE routing):

| Offset (KiB) | Size (KiB) | Contents |
| :---: | :---: | :--- |
| `96` | `2,048` | **Full Single-Layer GDN State `S[32, 128, 128]` FP32** (`32 × 16,384 × 4 B = 2,048 KiB`) — **or** during decode/verify, double-buffer 8 heads at a time (`2 × 512 KiB = 1,024 KiB`) to overlap `uDMA` save/load with next layer's `S`! |
| `2,144` | `1,024` | **GDN Prefill WY Chunk Scratch (`C = 64`, 8 concurrent heads):** `K_c, Q_c, V_c` (`3 × 8×64×128×2 = 384 KiB`), `A[8,64,64]` FP32 (`128 KiB`), `T_wy[8,64,64]` (`128 KiB`), `W_wy, U_wy, V_new` (`384 KiB`) |
| `3,168` | `2,048` | **Dense Weight DMA Ping-Pong** (`2 × 1,024 KiB` slabs for `attn_qkv_gate`, `ssm_out`, `attn_q`, `attn_out`, `hc_*`, `lm_head` row strips) |
| `5,216` | `1,024` | Token-mixer activations: `mixed[K, 2048]` (`512 KiB` FP32), `qkvz` tile (`512 KiB` — for `K=64` stream in `16`-token or column strips) |
| `6,240` | `784` | **HMX Act / Wgt / Out Double-Buffered Crotons** (same `256 + 512 + 16 KiB` layout as Mode A — executes `Q@K^T`, `W@S`, `Q@S`, `K^T@V_new` at HMX speed during prefill!) |
| `7,024` | `1,168` | Conv1d causal state `conv_hist[3, 8192]` FP32 (`96 KiB`) + `PLE` layer-1 `conv_hist` + free headroom |
| **Total** | **8,192 KiB** | **Exact fit inside 8 MB VTCM** |

### 7.4 Overlay Mode C — QSA Sparse Attention (`10` trunk layers + `blk.40` MTP)

| Offset (KiB) | Size (KiB) | Contents |
| :---: | :---: | :--- |
| `96` | `2,048` | **KV Cache Ping-Pong Slab** (`2 × 1,024 KiB` — holds `256` tokens × `2` KV heads × `256` dim × `1 B` INT8 × `2` (K+V) = `256 KiB`, or `1,024` INT8 tokens per slab!) |
| `2,144` | `512` | **QSA Block Indexer Scratch:** `q_idx[K, 4, 128]`, compressed `k_idx` slab (`ceil(L/4)` blocks × 128), `scores[max_blocks]` FP32 (`max_blocks=8192` → `32 KiB`), top-`512` block-index heap/radix buffer (`32 KiB`) |
| `2,656` | `2,048` | **Dense Weight DMA Ping-Pong** (`attn_q`, `attn_k`, `attn_v`, `attn_out`) |
| `4,704` | `1,024` | `Q[K, 16, 256]`, gate `G[K, 16, 256]`, Flash online-softmax accumulators `O[16, 256]`, `m[16]`, `l[16]` FP32 |
| `5,728` | `784` | **HMX Crotons** (used during prefill `K>=16` and dense Q/K/V/O projections) |
| `6,512` | `1,680` | Headroom (allows keeping full `blk.l` `k_idx` cache resident for contexts up to `~32K` tokens!) |
| **Total** | **8,192 KiB** | |

### 7.5 If Unsigned-PD VTCM Quota < 8 MB
If `HAP_compute_res_acquire` returns e.g. `4 MB` instead of `8 MB` (checked by `hw-gate` and logged in `q4_init_resp_t.vtcm_bytes`):
- Mode A automatically falls back from whole-expert ping-pong (`2 × 2,176 KiB`) to **per-matrix ping-pong** (`2 × 800 KiB` for `gate`/`up`/`down` individually, fitting comfortably inside `4 MB` with `gate` & `up` still double-buffered!).
- Mode B streams GDN state **4 heads at a time** (`2 × 256 KiB = 512 KiB`).
- Keep `vtcm_bytes` runtime-parameterized via a simple offset calculator in `dsp/vtcm.c` rather than hardcoded addresses.

---

## 8. When to Use HVX vs HMX (Operating-Point Guide)

| Batch Size `M` (tokens per call) | Recommended GEMM Engine | Why |
| :---: | :---: | :--- |
| `M = 1` (pure AR decode) | **HVX `.S` (`vrmpy` / `vdmpy`)** | Strictly memory-BW bound. Padding `M=1` to `M=32` FP16 HMX croton wastes `31/32` of HMX MACs and forces writing full FP16 dequantized weights to VTCM. |
| `M = 2..4` (MTP-1..3 verify) | **HVX `.S` multi-row (`M`-way register tiling)** | Amortizes weight dequant `2–4×` across `M` activation vectors in HVX registers with zero croton pack overhead. Benchmark vs HMX `M=32` on silicon. |
| `M = 8` (DFlash2 block verify) | **A/B Benchmark HVX vs HMX** | At `M=8`, dense `attn_qkv_gate` (`2048×12288`) & `lm_head` (`2048×248320`) may cross into HMX territory once dequant is fused into croton emit! |
| `M = 16..64` (Prefill & WY GDN chunks) | **Deep-HMX FP16 (`activation.hf:deep` + `weight.hf`)** | Compute-bound: `32×32` HMX tiles unlock full SM8850 tensor TOPS. Always test `M=32` vs `M=64` chunk tiling on silicon. |
| `u8 × i8` / `u8 × i4` HMX (`HVX_Q8_G64` / `HVX_W4_G64`) | **Optional Phase-2 Upgrade** | Supported natively in v81 ISA (`activation.ub` + `weight.b` / `weight.n:2x`), eliminates FP16 dequant for group-wise/per-channel tiles; gate behind `hw-gate` silicon accuracy & speed probe! |

---

## 9. Planned Stage-4 Zero-ABI-Break `include/q4_ipc.h` Extensions *(Docs-Only Proposal — Pending v1 Run)*

> **Status:** Design note **only** (`#130`). **Do NOT modify `include/q4_ipc.h` until Verification finishes the active v1 live run!** Every field below is **100% additive with ZERO `sizeof` or `offsetof` changes** (`0` = legacy v1.0 behavior).

### 9.1 40-Bit Extended-VA Region Support
Because `q4_mem_region_t.dsp_vaddr`, `q4_exp_slot_t.dsp_vaddr`, and `q4_miss_entry_t.slot_dsp_vaddr` are **already `uint64_t`**, zero layout changes are needed to carry 40-bit VAs (`0x0100000000 .. 0x02c0000000`):
```c
/* New flag on q4_mem_region_t.flags (bit 4; existing bits 0..3 untouched): */
#define Q4_RGN_FLAG_EXT_VA40      (1u << 4) /* 40-bit VA from HAP_mem_request(EXTENDED_MAP=2);
                                             * NEVER cast to (void*); stage via uDMA desc_type=10! */

/* Optional region-kind alias (or reuse Q4_RGN_EXPERT_CACHE | Q4_RGN_FLAG_EXT_VA40): */
/* Q4_RGN_EXPERT_CACHE_EXT40 = 15 */
```
- **DSP dispatch rule:** In `q4_dma_copy_to_vtcm(uint64_t src_va, void *vtcm_dst, uint32_t bytes)`:
  - If `(src_va >> 32) == 0ULL`: emit 32-bit `Type-0` (`70.63–75.36 GB/s`) or `Type-9` (`71.42 GB/s`).
  - If `(src_va >> 32) != 0ULL`: emit 40-bit `dma_desc_2d_v81_t` with `desc_type = 10`, `src_upper = (uint8_t)(src_va >> 32)`, `nrows = 1`, `row_size = bytes` (`<= 15 MiB`, `62.46 GB/s` chained), preceded by `release(desc):at`.
- **Note on `O_DIRECT` (`NG-ODIR-DMABUF` `#91`):** 40-bit extended `rpcmem` slabs remain DMA-BUF `VM_PFNMAP`, so cold UFS refills into 40-bit slabs continue using the per-worker `posix_memalign` 4 KiB bounce buffer + non-temporal copy (`0.09 ms/exp`) + `DMA_BUF_IOCTL_SYNC`!

### 9.2 Layer-Range Slicing for `Q4_OP_FORWARD_TRUNK` (Eliminates `10.0 s` Prefill Watchdog Kills!)
In `#129`, a cold `K=32` prefill (`Paris`, 37 tok) on legacy `IQ3_XXS` ran `>10.0 s` inside a single `Q4_OP_FORWARD_TRUNK` call and hit SM8850's hard `FASTRPC_USERPD_TIMEOUT` at layer 14 (`NG-FASTRPC-10S-WDOG`). Slicing the 40-layer trunk across multiple FastRPC commands (e.g., `[0..9]`, `[10..19]`, `[20..29]`, `[30..39] + lm_head`, keeping residual `H[K, 4, 2048]` FP32 resident in DSP scratch between slices!) guarantees **every single RPC call completes in `< 4.0 s`** even for worst-case cold `K=64` prefill:
```c
/* New flag on q4_cmd_t.flags (bit 17; bits 0..16 untouched): */
#define Q4_STEP_FLAG_LAYER_RANGE  (1u << 17) /* Execute layers [start_layer .. end_layer] inclusive.
                                              * start_layer == 0 loads embd_in -> H[K,4,2048];
                                              * start_layer > 0 resumes from resident H scratch;
                                              * COMPUTE_LOGITS / SAVE_R_TRUNK runs only when end_layer == 39. */

/* Carved from q4_cmd_t.reserved[16] (bytes 240..255; sizeof(q4_cmd_t) stays 256 B!): */
uint16_t start_layer;  /* offset 240: 0..39 (inclusive; ignored unless LAYER_RANGE set) */
uint16_t end_layer;    /* offset 242: start_layer..39 (inclusive) */
uint8_t  reserved[12]; /* offset 244..255: must be zero */
```
- **Contract:** Between consecutive slices of the same `(pos_start, batch_k)` step, DSP preserves `ctx->buf_h[K, 4, 2048]` (`<= 2 MiB` at `K=64`, already allocated inside `dsp/` scratch), preserves `VERIFY_NOMUT` shadow state, and runs `output_hc + lm_head` + `r_trunk_save` strictly on the final slice (`end_layer == n_layers - 1`). Re-entry cost for 4 slices with `RPC_POLL_QOS(1000 µs)`: `4 × 56 µs = 0.22 ms` (**`<0.01%`** of a prefill step!).

### 9.3 Optional FastRPC QoS Telemetry (`q4_ipc_ring_t.pad_hdr`)
```c
/* Carved from q4_ipc_ring_t.pad_hdr[128 - 48] (bytes 48..55; cmd_head stays @ 128!): */
uint32_t fastrpc_qos_mode; /* offset 48: 0=DISABLE, 1=PM_QOS, 2=ADAPTIVE, 3=POLL_QOS */
uint32_t fastrpc_qos_us;   /* offset 52: e.g. 1000 (NEVER 10000 -> rc=0xe!) */
uint8_t  pad_hdr[128 - 56];
```
*(Plus reserve `uint32_t scalar_fallbacks; uint32_t tile32_scalar_fallbacks;` explicitly at `q4_prof_t.reserved[0..1]` matching `#123`!)*
