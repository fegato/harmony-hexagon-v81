<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Harmony Contributors
-->

# Wave-11 Specification: Vulkan 1.4 Tri-Silicon Co-Execution (`Hexagon v81/v79 NPU || Adreno 840/830 Vulkan || Oryon CPU`)

**Status:** Blueprint Ready for Implementation (`Wave-11A` Immediate Drop-In; `Wave-11B` Full-Layer Ping-Pong)  
**Target Models:** `Qwen/Qwen4-35B-A3B` (`40` trunk layers: `30` GDN + `10` QSA, `256` routed experts `top-8` + `1` shared expert, `4`-stream mHC, `1M` paged KV, `AlphaCentauri` 4-code `FITQ_TILE32` `{t2, t2p5, t3, t4}`)  
**Primary Silicon:** Snapdragon 8 Elite Gen 5 (`SM8850`: Hexagon `v81` `8×128B` HVX @ `2,112 MHz` + Deep-HMX @ `1,785 MHz` + `8 MiB` VTCM, Adreno `840` `0x44050a31` Vulkan `1.4.295+` + `14.24 MiB` exposed on-chip HPM, Oryon Gen 3 CPU)  
**Secondary Silicon:** Snapdragon 8 Elite (`SM8750`: Hexagon `v79` + Adreno `830` `0x44050001` Vulkan `1.3.284+` + `12 MB` HPM)  
**Compliance:** 100% Google Play Android 16 ABI compliant (`dlopen("libvulkan.so")` public NDK ABI, `0` private `/vendor/lib64/libOpenCL.so` dependency, `16 KiB` ELF `0x4000` page-aligned, zero runtime shader compiler binary)

---

## 0. Executive Summary & Rule #1 Real-Silicon Anchors

### 0.1 Why Move Tier-2 Co-Execution from OpenCL to Vulkan 1.4
Wave-10F OpenCL proved that tri-silicon co-execution works live on stock `SM8850`, reaching **`P=2000 = 82.44 tok/s`** (`24.26 s` wall time, `26.6 GB/s` incremental GPU bandwidth concurrent with `2,112 MHz` Hexagon `v81`, `0` fallbacks). However, profiling the `1,554` OpenCL calls (`4,495 ms` total = `2.89 ms/call`) revealed five structural OpenCL ceilings that Vulkan 1.4 eliminates simultaneously:

1. **Host enqueue & staging overhead (`1,986 ms` wasted):** Wave-10F OpenCL burns `932 ms` in `prep_ms` (`clEnqueueWriteBuffer` + `10–14` `clSetKernelArg`/`clEnqueueNDRangeKernel` calls + KGSL mutex overhead), `940 ms` in `submit_wait`, and `114 ms` in `rb_ms` (`d_fyout -> h_fyout` readback). Vulkan 1.4 eliminates **100%** of `wx`/`wm`/`rb` copies via persistent mapped `type[6]` UMA memory and replaces `14` OpenCL enqueues with **one single `VkCommandBuffer` submission** (`64 B` push constants, `0` descriptor sets).
2. **12-chunk branch & 2-barrier LDS weight staging:** OpenCL passes `12` separate `c0..c11` buffer pointers with a per-workgroup `fq_pick_chunk()` switch and copies full `2–3 KiB` weight tiles into LDS with `2` barriers per k-tile (`64` barriers/WG). Vulkan 1.4 passes direct 64-bit `VK_KHR_buffer_device_address` pointers (`tiles_bda`, `srow_bda`, `outsign_bda`) and uses a double-buffered **`1 KiB` `halo[2][4][32]`** that halves barriers (`64 -> 32`) and cuts LDS traffic `~5×`.
3. **LPDDR5X scratch bus contention with Hexagon `v81`:** OpenCL stores `d_fgu_part`, `d_fhq`, `d_fdown_i32`, and `d_fypair` in LPDDR5X, competing with Hexagon's DMA engine for LPDDR5X write-turnaround cycles. Vulkan 1.4 switches Gate/Up to **`K_SPLIT=1`** (verified faster than `K_SPLIT=4` on realistic Vulkan bursts in live Gate V5-A3, shrinking `d_fgu_i32` **`4×`** to `<= 2.00 MiB` and eliminating 4-way partial reduction!) and places **100%** of MoE intermediate scratch (`8.766 MiB` peak for full `cp=512` capacity via Phase-A/B aliasing) inside Adreno 840's on-chip **`VK_QCOM_tile_memory_heap` HPM SRAM at `178.05 GB/s`** (`2.53×` faster than LPDDR5X, **`0` bytes** of LPDDR5X scratch traffic).
4. **4-code `AlphaCentauri` coverage gap:** Wave-10F OpenCL only has pure-INT32 fast kernels for `t2` and falls back to slower float-epilogue `gu_gen`/`down_gen` kernels for `t2p5`, `t3`, and `t4` (`~25%` of matrices in Harmony's incoming 4-code `AlphaCentauri` champion). Wave-11A compiles pure-INT32 **`K_SPLIT=1` GU** and **4-Band Down** SPIR-V 1.6 pipelines for **all 4 codes (`t2, t2p5, t3, t4`)** with zero float fallback.
5. **Google Play Store shippability:** Android 16 restricts private vendor `libOpenCL.so` linkage in Play Store APKs. Public NDK `libvulkan.so` makes full tri-silicon co-execution 100% Play Store compliant across both `SM8850` and `SM8750`.

### 0.2 Verified Live `SM8850` Silicon Gate Measurements (Adreno 840, Vulkan `1.4.295`, Driver `05/29/26`)

| Gate | Capability Tested | Live `SM8850` Measurement | Rule #1/Rule #2 Engineering Consequence |
|---|---|---|---|
| **V1** | `rpcmem_alloc2(25, 1, 512 MiB)` → `VK_EXT_external_memory_dma_buf` | **PASS** (`DEV_LOCAL`, 64-bit BDA e.g. `0x4000100000`, `0` mismatches, `HW_IO_COHERENT`, **`0` `DMA_BUF_IOCTL_SYNC` ioctls**) | `+0 B` weight duplication across NPU/GPU/CPU; `0` coherency ioctls on read-only slabs. |
| **V2** | `VK_QCOM_tile_memory_heap` (`memoryHeaps[2]`) + `type[6]` UMA | **PASS** (`14.24 MiB` on-chip HPM `0x00e3d000`, `12 MiB` single-slab `VK_SUCCESS`, `0` mismatches; `type[6]` = `DEV_LOCAL\|HOST_VIS\|HOST_COH\|HOST_CACHED`) | All MoE intermediate buffers (`<= 8.766 MiB`) fit in one HPM slab; all host I/O (`1.105 MiB`) is zero-copy persistent mapped. |
| **V3** | `VK_KHR_cooperative_matrix` (`subgroupSize = 64`) | **PASS** (`18` configs: `64×{64,32,16}×32 SINT8→SINT32`, `64×64×16 FP16`, `64×64×8 FP32`) | Hardware matrix cores available natively for Wave-11B dense/GDN/QSA (`M >= 64`) and hot `nt >= 12` MoE. |
| **V4** | `vkQueueSetPerfHintQCOM(FREQUENCY_MAX)` RTT | **PASS** (**`162.3 µs` p50 / `194.2 µs` p99** vs OpenCL `185.8 µs` p50 / `377.8 µs` p99 — **`1.95×` tighter tail**) | Eliminates GPU governor ramp-up jitter during prefill bursts; reset to `DEFAULT` when idle. |
| **V5-A** | `FITQ_TILE32` BDA (`512 MiB` DMA-BUF) `0-ULP`, Pool BW & `21`-expert burst (`29.4°C`) | **UNANIMOUS STRONG GO (12/12 `0-ULP` PASS, `mism=0`):** Sustained `256 MiB` BW: `t2` `36.61`/`39.89`/`41.73 GB/s` (`nt=1,3,4`), `t4` **`49.24`/`46.45 GB/s`** (`nt=3,4`, **`1.03×` OpenCL!**). Realistic `21`-expert cold burst (`1` submit/call): `t2 nt=1 (KS=4)` **`0.636 ms` p50 (`24.43 GB/s` → `1.05 s` ×1554, `4.28×` faster than OpenCL!)**, `t2 nt=3 (KS=1)` **`0.721 ms` p50 (`22.42 GB/s` → `1.14 s`, `3.93×` faster!)**, `t2 nt=4 (KS=1)` **`0.915 ms` p50 (`16.30 GB/s` → `1.57 s`, `2.86×` faster!)**, `t4 nt=4 (KS=4, 33.03 MB)` **`1.085 ms` p50 (`29.34 GB/s` → `1.75 s`)**! | **`K_SPLIT=1` beats `KS=4` on `nt=3,4`** (`0.737` vs `0.783 ms`; `1.013` vs `1.033 ms`) — cuts `d_fgu` scratch **`4×`** (`<= 2.00 MiB`), kills 4-way partial reduction, and enables **`45–55%` GPU peel → `95–103+ tok/s` `P=2000`**! |
| **V5-B** | `VK_QCOM_tile_memory_heap` vs `DEV_LOCAL` `4 MiB` W+R BW | **PASS: `178.05 GB/s` HPM** vs `70.48 GB/s` LPDDR5X (**`2.53×` faster**, `0` mismatches); per-submit `208.3 µs` vs `307.3 µs` (**`-99.1 µs/submit`**) | Proves HPM scratch is both `2.53×` faster AND removes `100%` of GPU scratch bus traffic from LPDDR5X during NPU co-execution. |
| **V5-C** | `VK_KHR_cooperative_matrix` `512×2048×2048` GEMM + Peak ALU (`glslang 16.7.0`, **no `-O`**) | **PASS (`0` SIGSEGVs, `0` mismatches):** `INT8 64×64×32` = **`7.06 TOPS`** (`0.608 ms`, `8.58 TOPS` peak); `FP16 64×64×16` = **`4.12 TFLOPS`** (`1.042 ms`, `5.02` peak); `FP32 64×64×8` = **`1.18 TFLOPS`** (`2.44` peak) | Validates Adreno 840 matrix cores as a first-class Wave-11B compute engine (`GDN` WY + `QSA` FlashAttention + dense `M >= 64`). |

### 0.3 Two-Phase Roadmap & Throughput Targets (`P=2000`, Stock `SM8850`)

| Phase | Architectural Scope | `dsp/` ABI Impact | Target GPU MoE `ms/call` | Projected `P=2000` Prefill (`SM8850`) | Decode `K=1` (`SM8850`) |
|---|---|---|---|---|---|
| **Baseline (Wave-10F)** | OpenCL `t2`-only pure-INT32 + `gen` fallback, `K=64` | None | `2.89 ms` (`4.50 s` total) | `82.44 tok/s` (measured) | `18–24 tok/s` (preserved) |
| **Wave-11A-1 (Drop-In)** | `src/tier2_gpu_vk.c` behind `q4_tier2_gpu_t`: `512 MiB` DMA-BUF BDA + `12 MiB` HPM + `type[6]` I/O + all 4 FITQ codes + **`K_SPLIT=1` (`<= 2 MiB` `d_fgu_i32`)** + `1 KiB` halo + `6` driver guardrails (`K=64`, **`45–55%` peel**) | **Zero (`0` `dsp/` / JNI changes)** | **`1.15–1.55 ms`** (`1.8–2.4 s` total, **`0 ms` `moe_wait`**) | **`95–103+ tok/s`** | `18–24 tok/s` (strict `K>=16` guard) |
| **Wave-11A-2 (Macro-Batch)** | Raise `Q4_MAX_BATCH_K` `64 → 128` (optional `256`): cuts MoE LPDDR5X bytes `-43.4%` (`K=128`) to `-71.2%` (`K=256`); Stage-4 sub-batching keeps HPM fixed at `8.766 MiB` | Minor (`q4_ipc.h` + DSP scratch sizing) | `1.8–2.6 ms` (`2×–4×` fewer calls!) | **`102–115 tok/s`** | `18–24 tok/s` (unchanged) |
| **Wave-11B (Full-Layer Ping-Pong)** | Outer `B=256/512` → `128`-tok sub-chunks overlapping `Hexagon HMX(s+1) || Adreno Vulkan(s)` across `GDN` (`4.12 TFLOPS` WY in HPM) + `QSA` (`4.12 TFLOPS` over `1M` paged KV) + `mHC` + `MoE` (inspired by `ThinkOffApp/TensorFold v0.4.3`, Apache-2.0) | New `Q4_OP_FORWARD_SUBCHUNK` opcodes | Overlapped `~100%` behind NPU HMX | **`125–145+ tok/s`** | `18–24 tok/s` + **`1M` paged KV preserved** |

---

## PART I — WAVE-11A: DIRECT VULKAN 1.4 MoE DROP-IN (`src/tier2_gpu_vk.c`) & MACRO-BATCH CHUNKING

---

## 1. Zero-Copy 3-Silicon Memory Architecture (`+0 B` Weight Dup, `0` Sync Ioctls)

Wave-11A maintains **zero weight duplication** across Hexagon `v81` NPU, Adreno `840` GPU, and Oryon CPU by organizing GPU memory into three distinct Vulkan memory domains:

```mermaid
flowchart LR
    subgraph SLABS["Domain 1: Tier-2 Weight Slabs (10 x 512 MiB rpcmem DMA-BUF)"]
        D1["VK_EXT_external_memory_dma_buf<br/>HW_IO_COHERENT | DEV_LOCAL<br/>0 copies, 0 DMA_BUF_IOCTL_SYNC<br/>64-bit BDA: slab_bda[0..11]"]
    end

    subgraph RING["Domain 2: Persistent Host-Visible I/O (type[6] UMA)"]
        D2["DEV_LOCAL | HOST_VIS | HOST_COH | HOST_CACHED<br/>1.105 MiB/slot (K=64):<br/>d_fxin (512 KiB) | d_fmeta (108 KiB) | d_fyout (512 KiB)<br/>0 wx / 0 wm / 0 rb copy commands"]
    end

    subgraph HPM["Domain 3: On-Chip HPM Scratch (type[10] VK_QCOM_tile_memory_heap)"]
        D3["Single 12.0 MiB VkDeviceMemory (178.05 GB/s)<br/>Peak 8.766 MiB (cp=512, cx=256) w/ Phase A/B aliasing<br/>Bound via vkCmdBindTileMemoryQCOM (1 submit)<br/>0 LPDDR5X bytes; auto DEV_LOCAL fallback"]
    end

    CPU["Oryon Host Thread"] -->|"direct write x_in + fmeta"| RING
    RING -->|"BDA read"| HPM
    SLABS -->|"64-bit uvec4 BDA read"| HPM
    HPM -->|"Stage-4 final write"| RING
    RING -->|"direct NEON accum"| CPU
    NPU["Hexagon v81 NPU"] <-->|"DMA40 shared read"| SLABS
```

### 1.1 Domain 1 — Zero-Copy `10 × 512 MiB` `rpcmem` DMA-BUF Slabs (`VK_EXT_external_memory_dma_buf`)
When `q4_tier2_gpu_register_chunks(gpu, chunks, n_chunks)` is invoked with up to `12` `rpcmem_alloc2(25, 1, 512 MiB)` expert-cache chunks:
1. Create a `VkBuffer` per chunk with:
   - `usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`
   - Chained `VkExternalMemoryBufferCreateInfo { handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT }`.
2. Query `vkGetMemoryFdPropertiesKHR(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, chunk.fd, &fdProps)` and pick the highest-priority `DEV_LOCAL` memory type intersecting `memReqs.memoryTypeBits & fdProps.memoryTypeBits`.
3. Duplicate the file descriptor (`int import_fd = dup(chunk.fd)`) — **mandatory** because `vkAllocateMemory` takes ownership of `import_fd` on `VK_SUCCESS`, while `expert_cache.c` retains ownership of `chunk.fd`!
4. Allocate `VkDeviceMemory` chaining `VkImportMemoryFdInfoKHR { handleType = DMA_BUF, fd = import_fd }` + `VkMemoryDedicatedAllocateInfo { buffer = buf }` + `VkMemoryAllocateFlagsInfo { flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT }`.
5. Bind buffer at offset `0` and query `slab_bda[i] = vkGetBufferDeviceAddress(dev, &addrInfo)`.
6. **Direct 64-Bit BDA Addressing (Kills `fq_pick_chunk`):** Inside the O(1) eviction-safe expert metadata cache (`vk_fitq_exp_cache_entry_t`, keyed by `(ed, weights_ptr)`), precompute absolute 64-bit GPU addresses ONCE per cache miss:
   - `g_tiles_bda = slab_bda[ci] + base_off + ed->gate_off + hg.tiles_off`
   - `g_srow_bda  = slab_bda[ci] + base_off + ed->gate_off + hg.srow_off`
   - `g_ins_bda   = (hg.flags & Q4_FITQ_FLAG_IN_SIGNS) ? (slab_bda[ci] + base_off + ed->gate_off + hg.insign_off) : 0ULL`
   - `g_os_bda    = (hg.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (slab_bda[ci] + base_off + ed->gate_off + hg.outsign_off) : 0ULL`
   - (Identical for `u_*` and `d_*`.)
7. **Coherency (`0` `DMA_BUF_IOCTL_SYNC`):** Because Gate V1 verified `HW_IO_COHERENT` on `rpcmem` heap 25 (`0` mismatches without any sync ioctl) and Tier-2 resident slabs are read-only after load, `q4_tier2_gpu_is_iocoherent(gpu)` returns `true` (`ec_need_dmabuf_sync = false`). Only newly evicted/reloaded cold `O_DIRECT` slots (if ever routed to GPU) require a single CPU cache clean on write.

### 1.2 Domain 2 — Persistent Mapped Host-Visible I/O Ring (`type[6]` UMA, `0` Copy Commands)
Select memory type matching `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | HOST_VISIBLE_BIT | HOST_COHERENT_BIT | HOST_CACHED_BIT` (`type[6]` on Adreno 840; fallback to `HOST_VISIBLE | HOST_COHERENT` if `HOST_CACHED` is absent on any device) and `vkMapMemory` persistently once at init:

| Buffer | Capacity (`K=64`, `cp=512`, `cx=256`) | Capacity (`K=128`, `cp=512`, `cx=512`) | Access Pattern | Copies Eliminated vs OpenCL |
|---|---|---|---|---|
| `d_fxin` | `512 KiB` (`64 × 2048 × 4 B`) | `1,024 KiB` (`128 × 2048 × 4 B`) | Host NEON `memcpy` write → GPU Stage-0 read | Kills `clEnqueueWriteBuffer(d_fxin)` (`wx`) |
| `d_fmeta` | `108 KiB` (all 5 sub-arrays, 64 B aligned) | `212 KiB` | Host builds structs directly in mapped pointer → GPU Stages 0–4 read | Kills `h_fmeta` staging + `clEnqueueWriteBuffer(d_fmeta)` (`wm`) |
| `d_fyout` | `512 KiB` (`64 × 2048 × 4 B`) | `1,024 KiB` | GPU Stage-4 write → Host NEON `+=` accum into `y_out` | Kills `clEnqueueReadBuffer(d_fyout)` (`rb`, `-114 ms`!) + `h_fyout` |
| **Total (1-slot)** | **`1.105 MiB`** (`2.211 MiB` double-buffered) | **`2.207 MiB`** (`4.414 MiB` double-buffered) | `0` host staging copies, `0` Vulkan transfer barriers | **Saves `~240 ms` copy + readback time** |

> **Rule #2 Coherency Note:** Because `type[6]` has `HOST_COHERENT_BIT`, neither `vkFlushMappedMemoryRanges` nor `vkInvalidateMappedMemoryRanges` is required; `vkQueueSubmit2` guarantees host-write visibility to GPU reads, and waiting on the timeline semaphore guarantees GPU-write visibility to host reads. On any hypothetical non-coherent fallback memory type, call `vkFlushMappedMemoryRanges` before submit and `vkInvalidateMappedMemoryRanges` after wait.

### 1.3 Domain 3 — Single-Slab On-Chip HPM Scratch (`VK_QCOM_tile_memory_heap`, `178.05 GB/s`)
Per Khronos `VK_QCOM_tile_memory_heap` Rev 1 (`2025-05-05`) and Gate V2/V5-B verification:
- **Atomic Global Heap Rule:** Every `VkDeviceMemory` allocated from `VK_MEMORY_HEAP_TILE_MEMORY_BIT_QCOM` (`memoryHeaps[2] = 14.24 MiB`, `type[10]`) begins at physical HPM offset `0` and **aliases** all other tile-heap allocations. Therefore Wave-11A allocates **ONE single `VkDeviceMemory` (`9.0 MiB`–`12.0 MiB`)** and binds all intermediate `VkBuffer`s (`flags = 0`, `usage = STORAGE_BUFFER_BIT | SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TILE_MEMORY_BIT_QCOM`) at explicit `4 KiB`-aligned offsets inside that single slab.
- **Mandatory Requirements Query:** For every tile buffer, call `vkGetBufferMemoryRequirements2` chaining `VkTileMemoryRequirementsQCOM`. If `tileMemReqs.size == 0`, OR the extension is absent, OR `heapSize < requiredBytes`, allocate the exact same single-slab offset layout on standard `DEV_LOCAL` (`0` shader changes!).
- **Persistence Lifetime Rule (`queueSubmitBoundary == VK_FALSE`):** Contents survive **strictly within ONE single `VkCommandBuffer` submission on the same `VkQueue`** and are poisoned immediately upon batch end. Wave-11A binds the slab ONCE via `vkCmdBindTileMemoryQCOM(cmd, &bindInfo)` immediately after `vkBeginCommandBuffer` (outside any render pass), executes Stages 0 → 1 → 2 → 3 → 3f → 4 inside that single `VkCommandBuffer`, and writes final results out to `type[6]` `d_fyout` before `vkEndCommandBuffer`.

#### Exact Single-Slab HPM Offset Map (`cx = 256`, `cp = 512`, `K_SPLIT=1` — Full `K = 64` 100% Worst Case!)
Live Gate V5-A3 proved that **`K_SPLIT=1` beats `K_SPLIT=4` on `nt=3,4`** in Vulkan (`subgroupSize=64`), shrinking Stage-1 output `d_fgu_i32` **`4×`** from `8.000 MiB` down to **`2.000 MiB`** (`cp × 2 × 512 × 4 B`) and eliminating Stage-2's 4-way partial reduction completely! Combined with eliminating OpenCL's float `d_fgu` (`2 MiB`) and Phase-A/B lifetime aliasing (`d_fgu_i32` is **100% dead** after the Stage-2 barrier before `d_fdown_i32` + `d_fypair` begin), total single-slab HPM footprint is **`8.766 MiB` (`0x8c4000` bytes)** — leaving **`5.47 MiB`** of free HPM headroom on Adreno 840 AND fitting cleanly inside Adreno 830's `12 MB` HPM! *(Note: with `K_SPLIT=1`, even completely non-aliased placement is only `10.766 MiB <= 12.0 MiB`; aliasing saves `2.00 MiB` of extra HPM headroom for free!)*

| Region | Buffer | Byte Offset (Hex) | Size (`cx=256, cp=512`) | Live Stages | Physical Alias |
|---|---|---|---|---|---|
| **Permanent (0..0x0c4000)** | `d_fxq` (`int8[cx, 2048]`) | `0x000000` | `512 KiB` (`524,288 B`) | Stage 0 → Stage 1 | None |
| Permanent | `d_fxsc` (`float[cx]`) | `0x080000` | `4 KiB` (padded from `1 KiB`) | Stage 0 → Stage 2 | None |
| Permanent | `d_fxsum` (`int32[cx]`) | `0x081000` | `4 KiB` (padded from `1 KiB`) | Stage 0 → Stage 2 | None |
| Permanent | `d_fhq` (`int8[cp, 512]`) | `0x082000` | `256 KiB` (`262,144 B`) | Stage 2 → Stage 3 | None |
| Permanent | `d_fhsc` (`float[cp]`) | `0x0c2000` | `4 KiB` (padded from `2 KiB`) | Stage 2 → Stage 3f | None |
| Permanent | `d_fhsum` (`int32[cp]`) | `0x0c3000` | `4 KiB` (padded from `2 KiB`) | Stage 2 → Stage 3f | None |
| **Aliased Phase A** | `d_fgu_i32` (`int32[cp, 2, 512]`, **`K_SPLIT=1`**) | **`0x0c4000`** | **`2.000 MiB`** (`2,097,152 B`) | **Stage 1 → Stage 2** | Aliased with Phase B (`4×` smaller than `KS=4`!) |
| **Aliased Phase B-1** | `d_fdown_i32` (`int32[cp, 4, 512]`) | **`0x0c4000`** | **`4.000 MiB`** (`4,194,304 B`) | **Stage 3 → Stage 3f** | Overwrites `d_fgu_i32` (`[0x0c4000..0x4c4000)`) |
| **Aliased Phase B-2** | `d_fypair` (`float[cp, 2048]`) | **`0x4c4000`** | **`4.000 MiB`** (`4,194,304 B`) | **Stage 3f → Stage 4** | Contiguous Phase B (`[0x4c4000..0x8c4000)`) |
| **TOTAL PEAK SLAB** | — | End: **`0x8c4000`** | **`8.766 MiB` (`9,191,424 B`)** | Single `VkCommandBuffer` | **`<= 12.0 MiB` Gate V2 verified!** |

*(For `cx = 512, cp = 512` in `K = 128`, `d_fxq` grows to `1.00 MiB`, raising peak slab to **`9.266 MiB`**, still `2.73 MiB` below the `12.0 MiB` verified single-slab cap!)*

### 1.4 Descriptorless 64-Bit BDA ABI (`0` Descriptor Sets, `64 B` Push Constants)
Because every buffer across Domains 1, 2, and 3 exposes a 64-bit BDA (`VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`), **every Wave-11A compute pipeline uses `setLayoutCount = 0`** and ONE shared `VkPipelineLayout` with a `64 B` `VkPushConstantRange` (`VK_SHADER_STAGE_COMPUTE_BIT`):

```c
/* Shared C11 <-> GLSL push-constant ABI (64 bytes, 8-byte aligned; <= 128 B Vulkan min guarantee) */
typedef struct qvk_fitq_push_s {
    uint64_t meta_bda;   /* @0:  Sub-array base BDA in type[6] d_fmeta (pre-offset to bucket/table) */
    uint64_t buf0_bda;   /* @8:  Primary input BDA (d_fxin | d_fxq | d_fgu_i32 | d_fhq | d_fdown_i32 | d_fypair) */
    uint64_t buf1_bda;   /* @16: Primary output BDA (d_fxq | d_fgu_i32 | d_fhq | d_fdown_i32 | d_fypair | d_fyout) */
    uint64_t aux0_bda;   /* @24: Secondary BDA 0 (d_fxsc | d_fhsc) */
    uint64_t aux1_bda;   /* @32: Secondary BDA 1 (d_fxsum | d_fhsum) */
    uint64_t aux2_bda;   /* @40: Secondary BDA 2 (Stage-2 d_fhsc) */
    uint64_t aux3_bda;   /* @48: Secondary BDA 3 (Stage-2 d_fhsum) */
    uint32_t param0;     /* @56: batch_k (Stage-4) or n_tasks */
    uint32_t param1;     /* @60: accum_mode (Stage-4: 0=store, 1=add for multi-subbatch K>=128) */
} qvk_fitq_push_t;
_Static_assert(sizeof(qvk_fitq_push_t) == 64, "qvk_fitq_push_t must be 64 bytes");
```

#### Exact C11 / GLSL `scalar` Metadata Structs Inside `type[6]` `d_fmeta`
Eliminating `chunk_idx` and moving epilogue fields strictly to `qvk_fitq_pair_meta_t` shrinks GU/Down task structs by `1.5×–3×`:

```c
/* 32 bytes: Stage-0 (quant_x) descriptor */
typedef struct qvk_fitq_quant_x_desc_s {
    uint64_t insign_bda;  /* @0:  Direct BDA to 256B in_signs bitmask, or 0ULL if none */
    uint32_t tok;         /* @8:  Batch token index 0..batch_k-1 */
    uint32_t rot_in;      /* @12: FWHT block size (0/1=off, 32/64/128/256/512) */
    uint32_t flags;       /* @16: bit0 = has_insign */
    uint32_t pad[3];      /* @20..31 */
} qvk_fitq_quant_x_desc_t;
_Static_assert(sizeof(qvk_fitq_quant_x_desc_t) == 32, "32B");

/* 32 bytes: Stage-1 (pure-INT32 K_SPLIT=1 Gate/Up) task — ZERO epilogue fields! */
typedef struct qvk_fitq_gu_task_s {
    uint64_t tiles_bda;   /* @0:  Direct BDA to FITQ32 tiles base (16B aligned) */
    uint32_t pair_base;   /* @8:  First (expert, token) pair index */
    uint32_t meta;        /* @12: [1:0]=code_id, [3:2]=nt-1, [4]=is_up */
    uint32_t x_slot[4];   /* @16..31: Quantized input slot indices */
} qvk_fitq_gu_task_t;
_Static_assert(sizeof(qvk_fitq_gu_task_t) == 32, "32B");

/* 16 bytes: Stage-3 (pure-INT32 4-Band Down) task — ONE single uvec4 load! */
typedef struct qvk_fitq_down_task_s {
    uint64_t tiles_bda;   /* @0:  Direct BDA to FITQ32 Down tiles base (16B aligned) */
    uint32_t pair_base;   /* @8:  First pair index */
    uint32_t meta;        /* @12: [1:0]=code_id, [3:2]=nt-1 */
} qvk_fitq_down_task_t;
_Static_assert(sizeof(qvk_fitq_down_task_t) == 16, "16B");

/* 128 bytes: Stage-2 (SwiGLU+Quant) & Stage-3f (Down Epilogue) metadata */
typedef struct qvk_fitq_pair_meta_s {
    uint64_t g_srow_bda;   /* @0   FP16[512] Gate row scales */
    uint64_t g_os_bda;     /* @8   64B Gate out_signs or 0ULL */
    uint64_t u_srow_bda;   /* @16  FP16[512] Up row scales */
    uint64_t u_os_bda;     /* @24  64B Up out_signs or 0ULL */
    uint64_t d_insign_bda; /* @32  64B Down in_signs or 0ULL */
    uint64_t d_srow_bda;   /* @40  FP16[2048] Down row scales */
    uint64_t d_os_bda;     /* @48  256B Down out_signs or 0ULL */
    uint32_t g_xslot;      /* @56 */
    uint32_t u_xslot;      /* @60 */
    float    g_unit;       /* @64 */
    int32_t  g_c256_eff;   /* @68: code==T4 ? c256 : c256 - 32768 */
    float    u_unit;       /* @72 */
    int32_t  u_c256_eff;   /* @76 */
    float    d_unit;       /* @80 */
    int32_t  d_c256_eff;   /* @84 */
    float    router_w;     /* @88 */
    uint32_t rot_packed0;  /* @92: g_rot_out | (u_rot_out << 16) */
    uint32_t rot_packed1;  /* @96: d_rot_in  | (d_rot_out << 16) */
    uint32_t flags;        /* @100: [1:0]=g_code, [3:2]=u_code, [5:4]=d_code */
    uint32_t pad[6];       /* @104..127 */
} qvk_fitq_pair_meta_t;
_Static_assert(sizeof(qvk_fitq_pair_meta_t) == 128, "128B");
```

---

## 2. All-4-Code (`t2, t2p5, t3, t4`) Pure-INT32 Compute Shaders & Adreno 840 Guardrails

### 2.1 Mandatory Stock Qualcomm Adreno 830 / 840 Driver Guardrails (Non-Negotiable!)
Primary-source audit (`docs/research/VULKAN_ADRENO840_DEEP_DIVE_DEC13_2026.md`) identified **six verified stock `libllvm-qgl.so` / `vulkan.adreno.so` driver landmines**. Every Wave-11 shader and host path MUST enforce all six:

| # | Verified Stock Driver Bug | Exact Wave-11 Engineering Rule (Build + Runtime Gate) |
|---|---|---|
| **G1** | **`llama.cpp#30821` (Dec 2026):** `unpack8()` / `pack32()` on `i8vec4`/`u8vec4` silently miscompiles on Adreno 840/850/X1/X2 | **STRICT BAN** on `unpack8()` and `pack32(i8vec4/u8vec4)` in all `.comp` files (CI grep gate!). Use explicit `uint` shift/mask + `bitfieldExtract()` + raw packed `int(w), int(a)` into `dotPacked4x8AccSatEXT()`. |
| **G2** | **`ggml-vulkan.cpp:5288`:** `subgroupAdd()` returns **wrong sums after divergent control flow** on Qualcomm proprietary drivers | Guarantee **100% uniform control flow** (zero early `return` before any subgroup op; mask inactive lanes to `0`) AND implement reductions via explicit **`subgroupRotate` / `subgroupShuffleXor` butterfly chains** (never `subgroupAdd()`!). |
| **G3** | **`iree#25248` (Dec 2026):** Implicit `subgroupSize=64` assumptions corrupt reductions silently | Attach **`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo { requiredSubgroupSize = 64 }`** AND **`VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`** to EVERY compute pipeline (`local_size_x * local_size_y` strictly a multiple of `64`: `64` or `128`). |
| **G4** | **`llama.cpp#29952`:** `glslc -O` (`spirv-opt --ssa-rewrite`) crashes `libllvm-qgl.so` (`SIGSEGV`) on `VK_KHR_cooperative_matrix` | **NEVER pass `-O`** on any `coopmat` shader (verified `0` crashes & `0` mismatches in Gate V5-C!). Use `-O` strictly on `DP4A` / bandwidth shaders. |
| **G5** | **`ggml-vulkan.cpp:1344, 4034`:** `> 48` full GPRs spills to private memory (`~40×` slowdown); forced `[[unroll]]` on large loops miscompiles | Keep inner-loop GPRs `<= 48` (`NT=1..4` via specialization constant, `0` spill verified via **`VK_KHR_pipeline_executable_properties`** in unit tests!); avoid forced `[[unroll]]` on `kt=0..31` loops (only unroll `m=0..NT-1` tiny `1..4` loops). |
| **G6** | **`llama.cpp#30649` (Dec 2026):** `vkGetDeviceFaultInfoEXT` null-derefs inside `vulkan.adreno.so` on `VK_ERROR_DEVICE_LOST` | **NEVER call `vkGetDeviceFaultInfoEXT`** on Qualcomm drivers; on `VK_ERROR_DEVICE_LOST`, mark Vulkan backend disabled and fall back cleanly to OpenCL / `dma40` NPU. |

### 2.2 Complete 12-Shader Inventory & Specialization Strategy (`0` Float `gen` Fallback!)
Instead of OpenCL's 5-bucket split (`t2_nt1..4` + slow float `gen`), Wave-11A partitions Stage-1 (`GU`) and Stage-3 (`Down`) into **`16` pure-INT32 buckets** (`4 codes × 4 nt`), compiled from ONLY **`8` compact `.comp` files** via Vulkan specialization constant `layout(constant_id = 0) const uint NT = 1u;` — plus **`4` unified epilogue/prep `.comp` files** (`12` `.comp` sources total!):

| Stage | Shader Source (`.comp`) | Spec Constants / Variants | Grid (`gl_NumWorkGroups`) | Local Size (`Wave64`-aligned) | LDS Usage | Outputs (All Unified!) |
|---|---|---|---|---|---|---|
| **0** | `vk_fitq_quant_x.comp` | `_rot` (`subgroupRotate`) / `_xor` (`ShuffleXor`) | `{1, n_xs, 1}` | `{128, 1, 1}` (`2×W64`) | `8.0 KiB` (`sx[2048]`) | `d_fxq` (`int8`), `d_fxsc`, `d_fxsum` (in HPM) |
| **1** | `vk_fitq_gu_t2.comp` | `NT = 1, 2, 3, 4` (`K_SPLIT=1` default per V5-A3!) | `{n_tasks, 1, 1}` (`kt=0..127`) | `{32, 4, 1}` (`2×W64`) | **`1.0 KiB`** (`halo[2][4][32]`) | `d_fgu_i32[(p*2+u)*512 + sw]` (`<= 2 MiB`, `0` partial sum!) |
| **1** | `vk_fitq_gu_t2p5.comp` | `NT = 1, 2, 3, 4` (`K_SPLIT=1`) | `{n_tasks, 1, 1}` (`kt=0..127`) | `{32, 4, 1}` (`2×W64`) | **`1.0 KiB`** (`halo[2][4][32]`) | Exact same `d_fgu_i32` layout! |
| **1** | `vk_fitq_gu_t3.comp` | `NT = 1, 2, 3, 4` (`K_SPLIT=1`) | `{n_tasks, 1, 1}` (`kt=0..127`) | `{32, 4, 1}` (`2×W64`) | **`1.0 KiB`** (`halo[2][4][32]`) | Exact same `d_fgu_i32` layout! |
| **1** | `vk_fitq_gu_t4.comp` | `NT = 1, 2, 3, 4` (`K_SPLIT=1`) | `{n_tasks, 1, 1}` (`kt=0..127`) | `{32, 4, 1}` (`2×W64`) | **`1.0 KiB`** (`halo[2][4][32]`) | Exact same `d_fgu_i32` layout! |
| **2** | `vk_fitq_swiglu_quant.comp` | `_rot` / `_xor` | `{1, n_pairs, 1}` | `{128, 1, 1}` (`2×W64`) | `4.0 KiB` (`lg[512]+lu[512]`) | `d_fhq` (`int8`), `d_fhsc`, `d_fhsum` (in HPM) |
| **3** | `vk_fitq_down_t2.comp` | `NT = 1, 2, 3, 4` | `{n_tasks, 1, 4}` (`4` bands) | `{32, 4, 1}` (`2×W64`) | **`1.0 KiB`** (`halo[2][4][32]`) | `d_fdown_i32[(p*4+band)*512 + sw]` |
| **3** | `vk_fitq_down_t2p5.comp` | `NT = 1, 2, 3, 4` | `{n_tasks, 1, 4}` (`4` bands) | `{32, 4, 1}` (`2×W64`) | **`1.0 KiB`** (`halo[2][4][32]`) | Exact same `d_fdown_i32` layout! |
| **3** | `vk_fitq_down_t3.comp` | `NT = 1, 2, 3, 4` | `{n_tasks, 1, 4}` (`4` bands) | `{32, 4, 1}` (`2×W64`) | **`1.0 KiB`** (`halo[2][4][32]`) | Exact same `d_fdown_i32` layout! |
| **3** | `vk_fitq_down_t4.comp` | `NT = 1, 2, 3, 4` | `{n_tasks, 1, 4}` (`4` bands) | `{32, 4, 1}` (`2×W64`) | **`1.0 KiB`** (`halo[2][4][32]`) | Exact same `d_fdown_i32` layout! |
| **3f** | `vk_fitq_down_epilogue.comp` | `_rot` / `_xor` | `{1, n_pairs, 4}` (`4` bands) | `{128, 1, 1}` (`2×W64`) | `2.0 KiB` (`lw[512]`) | `d_fypair[p, 2048]` (in HPM, `vec4` store) |
| **4** | `vk_fitq_reduce_y.comp` | single | `{32, batch_k, 1}` (`32×64=2048`) | `{64, 1, 1}` (`1×W64`) | `0 B` | `d_fyout[tok, 2048]` (`type[6]` persistent!) |

### 2.3 Double-Buffered `1 KiB` Halo Optimization (`-50%` Barriers, `-80%` LDS Traffic)
In Wave-10F OpenCL, every `FITQ_TILE32` k-tile copies all `4–6` weight words per thread (`512–768 u32 = 2–3 KiB`) into LDS `lw[]` with **`2` `barrier()`s per k-tile** (`64` barriers per WG), strictly because row `r0` of `ty` needs ONE previous boundary word `wp` owned by `(ty + 3) & 3`.

In Wave-11A, across **all 4 codes (`t2, t2p5, t3, t4`)**, every `ty` only needs **1 single boundary word (`w_last`)** from `(ty + 3) & 3`! Using a double-buffered `shared uint halo[2][4][32]` (`1,024 B`, zero 32-bank conflict because `lid in 0..31` maps 1:1 to Adreno's 32 banks):

```glsl
// Verified bit-exact across ALL 4 codes (t2: W=16/4w, t2p5: W=20/5w, t3: W=24/6w, t4: W=32/4c+4f)
// Zero unpack8(), zero pack32(i8/u8), signed OpSDotAccSatKHR via dotPacked4x8AccSatEXT(int,int,int)!
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_integer_dot_product : require

uint fq_syav_s8(uint x, uint k) {
    uint r1 = x * k;
    uint y  = r1 & 0x87878787u;
    return (r1 + y + (y << 4)) ^ 0x80808080u;
}

uint fq_t4_s8(uint x, uint k0, uint k1, uint fw_shift) {
    uint A = x * k0;
    uint B = x * k1;
    uint c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    return c + ((fw_shift & 0x03030303u) << 2);
}

// CRITICAL SIGN DISCIPLINE: MUST cast to int() so GLSL selects signed OpSDotAccSatKHR!
// (uint operands would silently emit unsigned OpUDotAccSatKHR!)
int fq_dot4_ss(uint w_u32, uint a_u32, int acc) {
    return dotPacked4x8AccSatEXT(int(w_u32), int(a_u32), acc);
}

shared uint halo[2][4][32]; // 1 KiB LDS (double-buffered -> ONLY 1 barrier per k-tile!)

// Inner k-tile loop pattern (example: t2, W=16 words/lane, 4 words/ty; same for t2p5/t3/t4!):
// N_KT = 128u for Stage-1 GU (K_SPLIT=1 per Gate V5-A3!); N_KT = 32u for Stage-3 4-Band Down!
for (uint kt = 0u; kt < N_KT; kt++) {
    const uint kb = kt * 512u; // t2:512, t2p5:640, t3:768, t4:1024
    const uint p  = kt & 1u;
    // 1. Load ONLY w_last first (100% 128B coalesced across lid=0..31) & publish to double-buffered halo
    uint w_last = tiles.v[kb + (r0 + 3u) * 32u + lid]; // t2p5: b+4, t3: b+5, t4: r0+3
    halo[p][ty][lid] = w_last;
    memoryBarrierShared();
    barrier();
    // 2. Read previous ty's halo word & load activations via 128-bit uvec4 BDA from HPM d_fxq
    uint wp = halo[p][(ty + 3u) & 3u][lid];
    uvec4 a[NT];
    for (uint m = 0u; m < NT; m++) { a[m] = xq_v4.v[xoff_v4[m] + kt]; }
    // 3. Stream w0, w1, w2 directly from 64-bit BDA (1 GPR wc) and finally already-loaded w_last!
    //    t2/t2p5/t3 constants: k0=0x229C08B7u, k1=0x1721C301u, k2=0x1CBE79B1u, k3=0xEF93FDEDu
    //    t4 constants: (0xA4B0A0D3,0xCA260199), (0x56A38BFB,0xE0A3BAE7),
    //                  (0x67BC822D,0x30541CA5), (0xED744423,0x6764AA37) + fine word kb+(16+r)*32+lid
    //    (ZERO second barrier needed thanks to double-buffered halo[kt & 1]!)
}
```

#### Exact Circular Window Parameters Across All 4 `FITQ_TILE32` Codes
| Code | `code_id` | Words/Lane (`W`) | Tile Stride (`u32`) | `w_last` Index | Row Shift Schedule (`WIN32(wa, wb, bo) = (wa << bo) \| (wb >> (32 - bo))`) | `c256_eff` |
|---|---|---|---|---|---|---|
| **`t2`** | `0` | `16` (`4`/ty) | `512` (`2,048 B`) | `r0 + 3` | All 4 rows: `(wp,wc,8), (wp,wc,16), (wp,wc,24), wc` (`fq_syav_s8`) | `c256 - 32768` |
| **`t2p5`** | `1` | `20` (`5`/ty, `b=5*ty`) | `640` (`2,560 B`) | `b + 4` | `r0`: `(wm1,w0,10/20/30),(w0,w1,8)`; `r1`: `(w0,w1,18/28),(w1,w2,6/16)`; `r2`: `(w1,w2,26),(w2,w3,4/14/24)`; `r3`: `(w3,w4,2/12/22),w4` | `c256 - 32768` |
| **`t3`** | `2` | `24` (`6`/ty, `b=6*ty`) | `768` (`3,072 B`) | `b + 5` | `r0`: `(wm1,w0,12/24),(w0,w1,4/16)`; `r1`: `(w0,w1,28),(w1,w2,8/20),w2`; `r2`: `(w2,w3,12/24),(w3,w4,4/16)`; `r3`: `(w3,w4,28),(w4,w5,8/20),w5` | `c256 - 32768` |
| **`t4`** | `3` | `32` (`4`c + `4`f/ty) | `1,024` (`4,096 B`) | `r0 + 3` | Coarse identical to `t2` + direct BDA `fw = tiles[kb+(16+r)*32+lid]` (`fq_t4_s8`, `fw >> {0,2,4,6}`) | `c256` (no `-32768`!) |

#### GPR Occupancy Budget Verification (Guardrail G5: `<= 48` Full GPRs, `0` Spills)
- `NT = 1`: `4` acc + `4` `a0` + `3` weight (`w_last, wp, wc`) + `6` addr/loop = **`~17` full GPRs** (`16` resident Wave64s/SP).
- `NT = 2`: `8` acc + `8` `a` + `3` weight + `7` addr = **`~26` full GPRs** (`12+` resident Wave64s/SP).
- `NT = 3`: `12` acc + `12` `a` + `3` weight + `8` addr = **`~35` full GPRs** (`8+` resident Wave64s/SP).
- `NT = 4`: `16` acc + `16` `a` + `3` weight + `9` addr = **`~44` full GPRs** (strictly `<= 48`, `0` private spill! For `t2p5`/`t3` `NT=4`, stream `a[m]` per `m` or hold `a[0..3]` in `uvec4` and verify `spill == 0` via `VK_KHR_pipeline_executable_properties`; if `t3` `NT=4` ever exceeds `48` GPRs on any driver revision, split `a[m]` loads across two `m` pairs `0..1` / `2..3` to drop GPRs by `8`).

### 2.4 Lock-Free Subgroup FWHT-64 & `amax`/`sum` Reductions (Guardrail G2)
In Stages 0 (`quant_x`), 2 (`swiglu_quant`), and 3f (`down_epilogue`), `local_size = {128, 1, 1}` executes as **`2` full Wave64 subgroups** (`sg = gl_SubgroupID in {0, 1}`, `lane = gl_SubgroupInvocationID in 0..63`):
- **FWHT-64 / FWHT-128 / FWHT-512:** Stages `h = 1, 2, 4, 8, 16, 32` (the entire inner 64-element FWHT!) execute **100% in GPRs with `0` `barrier()` and `0` LDS bank traffic** via 6 butterfly exchanges:
  - Fast path (`_rot.spv`, `VK_KHR_shader_subgroup_rotate`, Core 1.4 / Adreno 840): `float peer = subgroupClusteredRotate(val, h, h << 1);` (compile-time constant offset `h`!).
  - Fallback path (`_xor.spv`, Vulkan 1.1 core for older `SM8750` BSPs): `float peer = subgroupShuffleXor(val, h);`.
  - Combine: `val = ((lane & h) == 0u) ? (val + peer) : (peer - val);`.
  - Only outer stages `h >= 64` (for `rot_in/out in {128, 256, 512}`) touch LDS (`1–3` barriers instead of `7–9`!).
- **Uniform `amax` & `int32 sum` Reductions (NO `subgroupAdd()`!):** Run 6 explicit butterfly steps (`for (s = 32; s > 0; s >>= 1) v = op(v, subgroupShuffleXor(v, s));`) across 100% uniform lanes, exchange the 2 subgroup totals through `shared float sg_tmp[2]` (`1` barrier), and broadcast to all `128` lanes. Zero divergence, 100% immune to `ggml-vulkan.cpp:5288`.

---

## 3. Single-Submit `VkCommandBuffer`, Queue Selection, Power Hygiene & Latency Budget

### 3.1 Queue Selection, `VK_QCOM_queue_perf_hint` & Timeline Semaphore Sync
1. **Queue Family Selection:** Scan `vkGetPhysicalDeviceQueueFamilyProperties`:
   - **Priority 1 (`qfam[1]` Async Compute):** Select a queue family with `(COMPUTE_BIT | TRANSFER_BIT)` and **NOT `GRAPHICS_BIT`** so prefill bursts do not serialize behind Android SurfaceFlinger/Compose UI rendering on `qfam[0]`.
   - **Priority 2 (Fallback):** If a device exposes only `qfam[0]` (`GFX|COMP|XFER`), use `qfam[0]`.
2. **`VK_QCOM_queue_perf_hint` Power Hygiene (Gate V4 Verified):**
   - On entering a prefill burst (`batch_k >= 16` after idle), call `vkQueueSetPerfHintQCOM(queue, VK_PERF_HINT_TYPE_FREQUENCY_MAX_QCOM)` (`162.3 µs` p50 / `194.2 µs` p99).
   - **Mandatory Battery Guard:** After the final prefill chunk completes (when switching to decode `batch_k < 16` or on idle timeout `> 150 ms` / `destroy`), call **`vkQueueSetPerfHintQCOM(queue, VK_PERF_HINT_TYPE_DEFAULT_QCOM)`** so the kernel GPU governor downclocks immediately!
   - If `VK_QCOM_queue_perf_hint` is absent (older `SM8750` BSPs), request `VK_KHR_global_priority` (`VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR` → `MEDIUM_KHR` fallback).
3. **Synchronization & Pipeline Cache:**
   - Use **Vulkan 1.2 Timeline Semaphores** (`VkSemaphoreTypeCreateInfo { VK_SEMAPHORE_TYPE_TIMELINE }`) incremented monotonically per submit (`tl_val++`). In `wait_and_accum`, perform a brief non-blocking `vkGetSemaphoreCounterValue` check (for already-completed overlaps while DSP finishes Tier-1 hits — `0` kernel syscalls when `moe_wait == 0`!), falling back to `vkWaitSemaphores` if still in flight.
   - Persist ONE `VkPipelineCache` blob (`q4_vk_pipe.cache`, validated against `vendorID`, `deviceID`, `driverVersion`, `pipelineCacheUUID`) inside app `no_backup/` storage so cold startup `vkCreateComputePipelines` takes `< 5 ms`.

### 3.2 Exact Single-Submit `VkCommandBuffer` & `vkCmdPipelineBarrier2` Graph
Every Wave-11A call records **1 `VkCommandBuffer`** and executes **1 `vkQueueSubmit2`** (zero transfer commands, zero transfer barriers, `5` narrow compute-to-compute memory barriers):

```mermaid
flowchart TD
    B0["vkBeginCommandBuffer (ONE_TIME_SUBMIT)<br/>vkCmdBindTileMemoryQCOM(hpm_12m_mem)"]
    S0["Stage 0: vk_fitq_quant_x<br/>grid={1, n_xs, 1} | type[6] d_fxin -> HPM d_fxq/sc/sum"]
    M0["vkCmdPipelineBarrier2: COMPUTE/WRITE -> COMPUTE/READ"]
    S1["Stage 1: vk_fitq_gu_{t2,t2p5,t3,t4}_nt{1..4}<br/>up to 16 non-empty buckets, grid={n_bkt, 1, 1} (K_SPLIT=1)<br/>512M BDA + HPM d_fxq -> HPM Phase-A d_fgu_i32 (<=2 MiB)"]
    M1["vkCmdPipelineBarrier2: COMPUTE/WRITE -> COMPUTE/READ"]
    S2["Stage 2: vk_fitq_swiglu_quant<br/>grid={1, n_pairs, 1} | HPM d_fgu_i32 (0 partial sum!) -> HPM d_fhq/sc/sum"]
    M2["vkCmdPipelineBarrier2: COMPUTE/WRITE -> COMPUTE/READ<br/>(LIFETIME FENCE: Phase-A d_fgu_i32 DEAD -> Phase-B alias SAFE!)"]
    S3["Stage 3: vk_fitq_down_{t2,t2p5,t3,t4}_nt{1..4}<br/>up to 16 non-empty buckets, grid={n_bkt, 1, 4}<br/>512M BDA + HPM d_fhq -> HPM Phase-B d_fdown_i32"]
    M3["vkCmdPipelineBarrier2: COMPUTE/WRITE -> COMPUTE/READ"]
    S3f["Stage 3f: vk_fitq_down_epilogue<br/>grid={1, n_pairs, 4} | HPM d_fdown_i32 -> HPM Phase-B d_fypair"]
    M4["vkCmdPipelineBarrier2: COMPUTE/WRITE -> COMPUTE/READ"]
    S4["Stage 4: vk_fitq_reduce_y<br/>grid={32, batch_k, 1} | HPM d_fypair -> type[6] d_fyout"]
    E0["vkEndCommandBuffer -> ONE vkQueueSubmit2 (signal timeline++)"]

    B0 --> S0 --> M0 --> S1 --> M1 --> S2 --> M2 --> S3 --> M3 --> S3f --> M4 --> S4 --> E0
```

Every `vkCmdPipelineBarrier2` uses a single global `VkMemoryBarrier2` (no per-buffer barriers needed!):
```c
const VkMemoryBarrier2 mb = {
    .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
    .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
};
```
*(Note: `M2` strictly enforces `SHADER_READ_BIT` completion of Stage-2 on `d_fgu_i32` before Stage-3 writes to aliased `d_fdown_i32`: set `srcAccessMask = SHADER_STORAGE_READ_BIT | SHADER_STORAGE_WRITE_BIT`, `dstAccessMask = SHADER_STORAGE_READ_BIT | SHADER_STORAGE_WRITE_BIT` on `M2` for strict Vulkan execution+memory aliasing safety!)*

### 3.3 Exact Per-Call Latency Budget (`Wave-10F OpenCL` vs `Wave-11A Vulkan`, `P=2000`, `1,554` Calls — Anchored to Live Gate V4/V5-A3/V5-B!)

| Pipeline Component | Wave-10F OpenCL (Measured) | Wave-11A Vulkan 1.4 (`45–55%` Peel Target) | Live Silicon Anchor / Savings Mechanism |
|---|---|---|---|
| **Host `prep_ms` + copy (`wx`/`wm`)** | `932 ms` (`0.600 ms/call`) | **`~110 ms`** (`0.070 ms/call`) | Direct `type[6]` write (`0` `wx`/`wm`, `12.8 µs` NEON `x_in` copy + `~35 µs` O(1) bucket + `~22 µs` cmdbuf record) |
| **Submit + Wait RTT (`submit_wait`)** | `940 ms` (`0.605 ms/call`) | **`~255 ms`** (`0.164 ms/call`) | Live Gate V4 `162.3 µs` p50 / `194.2 µs` p99 (`PERF_MAX`) + `0` syscall check when overlapped |
| **Readback (`rb_ms`)** | `114 ms` (`0.073 ms/call`) | **`0 ms`** (`0.000 ms/call`) | Direct NEON `+=` from `type[6]` `d_fyout` (`0` readback command!) |
| **GPU Kernel Exec (`S0..S4`)** | `2,509 ms` (`1.615 ms/call`) | **`~1,435–2,035 ms`** (`0.92–1.31 ms/call`) | Live Gate V5-A3 `21`-expert cold burst **`0.721–1.085 ms`** (`2.86×–4.28×` faster than OpenCL!) + V5-B **`178.05 GB/s`** HPM (`2.53×` scratch) + `K_SPLIT=1` (`0` partial sum) + `1 KiB` halo + all-4-code pure-INT32! |
| **TOTAL GPU MoE Time** | **`4,495 ms` (`2.89 ms/call`)** | **`1,800–2,400 ms` (`1.16–1.54 ms/call`)** | **`~2.1–2.7 s` eliminated → enables `45–55%` GPU peel at `0 ms` `moe_wait` → `95–103+ tok/s` `P=2000`!** |

### 3.4 Drop-In Integration Behind `q4_tier2_gpu_t` (`0` `dsp/` or JNI ABI Break)
Keep `src/q4_runtime.h`'s existing `q4_tier2_gpu_*` public C API **100% binary-unchanged**:
- Refactor `struct q4_tier2_gpu_s` to hold an internal vtable (`const q4_tier2_gpu_ops_t *ops;`) implemented by:
  1. `src/tier2_gpu_vk.c` (default on `SM8850` & `SM8750`, `dlopen("libvulkan.so")`).
  2. `src/tier2_gpu_cl.c` (existing Wave-10F OpenCL backend, retained strictly as runtime fallback).
- Runtime selector env var `HARMONY_GPU_BACKEND`: `auto` (default: Vulkan 1.4 → OpenCL fallback → NPU-only), `vulkan` (force Vulkan), `opencl` (force OpenCL for A/B benchmarking), `off`.
- Map `Q4_GPU_PROF_STAGES` (`17` stages) cleanly onto optional `VkQueryPool` (`VK_QUERY_TYPE_TIMESTAMP`, enabled only when `HARMONY_GPU_PROF=1`, `0` overhead when unset) so existing benchmark parsers work with zero changes.

---

## 4. Wave-11A-2: Macro-Batch Chunking (`K = 64 → 128 → 256`)

### 4.1 Real-Data Roofline Math (`Qwen4-35B-A3B`: `E = 256`, `top_k = 8`, `40` Layers, `810 KB` Avg 4-Code Expert)
Because routed MoE experts dominate prefill LPDDR5X traffic, increasing the outer prefill chunk size `K` dramatically multiplies expert weight reuse per LPDDR5X read ($E[\text{uniq}(K)] = 256 \cdot (1 - (248/256)^K)$):

| Batch `K` | Expected Unique Experts / Layer | Mean Tokens / Expert ($\bar{nt}$) | Chunks (`P=2000`) | Total MoE Weight Traffic (`40L`) | Reduction vs `K=64` | Recommended Execution Regime |
|---|---|---|---|---|---|---|
| `1` | `8.00` | `1.00` | `2,000` | `494.38 GB` | `+130%` | Decode (`NPU-only`, strict `K>=16` GPU guard) |
| `16` | `101.96` | `1.26` | `125.0` | `393.82 GB` | `+83%` | Min GPU co-exec threshold |
| **`64`** *(curr)* | **`222.44`** | **`2.30`** | **`31.25`** | **`214.79 GB`** | `baseline` | Wave-11A-1 (`0` ABI break; `DP4A` optimal) |
| **`128`** | **`251.60`** | **`4.07`** | **`15.63`** | **`121.47 GB`** | **`-43.4%`** | **Wave-11A-2 sweet spot (`1.77×` reuse; `DP4A` `nt=4` saturated!)** |
| **`256`** | **`255.92`** | **`8.00`** | **`7.81`** | **`61.78 GB`** | **`-71.2%` (`3.48×` reuse!)** | **Wave-11B outer batch (`2 × 128` ping-pong + `DP4A`/`coopmat`!)** |
| `512` | `256.00` | `16.00` | `3.91` | `30.90 GB` | `-85.6%` (`6.95×` reuse!) | Wave-11B long-prompt batch (`coopmat 64×16×32` `100%` full!) |

### 4.2 Exact Cost Accounting for `K = 128` / `K = 256` (Rule #2)
- **Zero HPM Expansion via Stage-4 Sub-Batching:** At `K = 128` with `30%` GPU peel (`~307` pairs `<= 512`), a single HPM pass fits inside the exact same **`9.266 MiB`** HPM slab! For higher peel % or `K = 256` (`512 < n_pairs <= 2048`), host splits pairs into `ceil(n_pairs / 512)` sub-batches inside the **SAME single `VkCommandBuffer`**, setting `push.param1 = (sb > 0) ? 1u : 0u` so Stage-4 accumulates `y_out[tok, d] += acc` directly into `type[6]` `d_fyout` while reusing the exact same `8.766 MiB` HPM slab!
- **IPC & RAM Delta for `K = 64 → 128`:**
  - `q4_ipc.h`: bump `Q4_MAX_BATCH_K` `64 → 128` (`Q4_IPC_ABI_VERSION` `v1.1`), replace `q4_miss_entry_t.token_mask_lo` (`uint32_t`) with `uint64_t token_mask[2]` (or rely solely on existing `cw[256][K]` float table in `Q4_RGN_IO_SCRATCH`!).
  - `Q4_RGN_IO_SCRATCH` RAM delta: `+64 KiB` (`cw`), `+512 KiB` (`x_in`/`y_out`), `+2.0 MiB` (`r_trunk_save` `[128,4,2048]` FP32) = **`+2.6 MiB` total RAM** (`0.016%` of 16 GB).
  - DSP `8 MiB` VTCM: **ZERO overflow** because Hexagon processes activations in `64`-token micro-tiles inside VTCM while amortizing each expert DMA load across all `nt` tokens in the `128`-token macro-batch!

---

## 5. Silicon-Aware 4-Code Placement, Peel Policy & `SM8750` Fallback Ladder

### 5.1 4-Code (`t2, t2p5, t3, t4`) Tier-1 vs Tier-2 Placement & Peel Policy
Harmony's incoming 4-code `AlphaCentauri` champion mixes `t2` (~2.0 bpw), `t2p5` (~2.5 bpw), `t3` (~3.0 bpw), and `t4` (~4.0 bpw) experts across all 40 layers:
1. **Tier-1 (Hexagon `v81` NPU-exclusive pinned hot cache, `~2.4 GiB`):** Pin the highest-activation-frequency experts **biased toward `t2`/`t2p5`** (more experts fit inside Hexagon's `3.50 GiB` DSP VA ceiling, maximizing hit rate for `K = 1` decode!).
2. **Tier-2 (`10 × 512 MiB` zero-copy `rpcmem` `dma40` slabs shared by NPU & Vulkan GPU):** Holds the remaining `~7,500+` resident experts across ALL 4 codes (`t2, t2p5, t3, t4`), with **`0` byte duplication**.
3. **Byte-Weighted Peel Policy (`moe_peel_t2_gpu_hits`):**
   - **Strict Decode Guard (`K < 16`):** **`gpu_peel = 0%`** (NEVER wake Adreno GPU during `K = 1` autoregressive decode or `K = 8` DFlash2 verify where single-expert GPU RTT `162 µs` loses to Hexagon `v81` + Oryon CPU `~41 µs` and wastes battery!).
   - **Prefill Peel (`K >= 16`):** Peel Tier-2 `dma40` hits prioritizing **highest `nt` AND heavier codes (`t4/t3`)** up to dynamic byte-share target **`pct_gpu`**:
     - `K = 64` (Wave-11A-1): `pct_gpu = 45–55%` of active Tier-2 bytes (unlocked by live Gate V5-A3 **`0.721–1.085 ms`** cold burst — keeps GPU `~1.2–1.5 ms` strictly below Hexagon's concurrent Tier-1 + shared + remaining Tier-2 window → **`0 ms` `moe_wait` → `95–103+ tok/s` `P=2000`**!).
     - `K = 128/256` (Wave-11A-2): `pct_gpu = 45–58%` (auto-tuned via EMA feedback on `wait_ns` vs `dsp_moe_ns`: if `gpu_wait_ms > 0.15 ms`, step `pct_gpu` down by `2%`; if `gpu_wait_ms == 0` and `gpu_idle_margin > 0.35 ms`, step up by `2%`, clamped to `[20%, 60%]`).
   - **Oryon Gen 3 CPU Role:** Runs `O_DIRECT` UFS miss loading (if any) + host `d_fmeta` packing + lightweight `type[6]` `d_fyout` NEON accumulation (`0` heavy matmuls competing with NPU/GPU LPDDR5X bandwidth during prefill; reserves CPU SME for `K = 1` cold misses only!).

### 5.2 `SM8750` (Adreno `830`) Compatibility & Graceful Fallback Ladder

| Capability / Extension | `SM8850` (Adreno `840`, Android 16) | `SM8750` (Adreno `830`, Android 15/16) | Runtime Fallback Behavior (Zero Crash Guarantee) |
|---|---|---|---|
| Public NDK `libvulkan.so` (`1.3+`) | **Verified (`1.4.295+`)** | **Verified (`1.3.284+`)** | `dlopen("libvulkan.so")`; if absent → OpenCL → NPU-only |
| Core 1.3 (`subgroupSize=64`, `DP4A`, `BDA`, `sync2`, `timeline_sem`) | **Verified** | **Verified (`#28635`)** | Hard Vulkan gate; if unmet → OpenCL fallback |
| `VK_EXT_external_memory_dma_buf` | **Verified PASS (`512 MiB`, Gate V1)** | **Supported** (verify on `SM8750` BSP) | If `DMA_BUF` import fails → OpenCL or NPU-only |
| `VK_QCOM_tile_memory_heap` (`HPM`) | **Verified PASS (`14.24 MiB`, Gate V2/V5-B)** | **BSP-dependent** (`12 MB` HW HPM; fits `8.766 MiB`!) | Probe ext + `tileMemReqs.size > 0`; if unavailable → allocate exact `8.766 MiB` slab on `DEV_LOCAL` (`0` shader changes!) |
| `VK_QCOM_queue_perf_hint` | **Verified PASS (`162 µs`, Gate V4)** | **BSP-dependent** (spec Feb 2026) | Probe `vkQueueSetPerfHintQCOM`; if absent → `VK_KHR_global_priority` (`HIGH`/`MEDIUM`) → default |
| `VK_KHR_shader_subgroup_rotate` | **Core 1.4 / Verified** | **BSP-dependent** (1.3 ext) | Select `_rot.spv` if `shaderSubgroupRotate == VK_TRUE`, else `_xor.spv` (`subgroupShuffleXor`, Vulkan 1.1 core) |
| `VK_KHR_cooperative_matrix` | **Verified (`7.06T INT8`, `4.12T FP16`, V5-C)** | **BSP-dependent** | **Not required for Wave-11A** (`DP4A` runs identically on `830` & `840`!); Wave-11B falls back to tiled `DP4A`/`FP16` ALU if absent |

---

## 6. Pre-Compiled Embedded SPIR-V Build Pipeline (`src/shaders/*.comp` → `src/vk_spirv_blobs.h`)

### 6.1 Critical Verified Toolchain Finding (`#591`)
Live Wave-11 Gate V5 compilation proved that **Android NDK r29's bundled `glslc` (`shaderc v2022.3`) is TOO OLD** — it lacks `GL_EXT_shader_integer_dot_product` (`dotPacked4x8AccSatEXT`) and `GL_KHR_cooperative_matrix`!

Therefore, Harmony's offline build script **`tools/compile_vk_shaders.sh`** MUST use **Khronos `glslangValidator` (`glslang >= 16.7.0`)** + **`spirv-val`** (`SPIRV-Tools`), generating deterministic C11 arrays into **`src/vk_spirv_blobs.h`** (checked into repo so Android APK/NDK builds need **ZERO** runtime or NDK shader compiler!):

```bash
#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Offline shader pipeline: src/shaders/*.comp -> src/vk_spirv_blobs.h
set -euo pipefail

# 1. Hard static guardrail checks BEFORE compiling (Guardrails G1, G2, G5)
if grep -rnE '\b(unpack8|pack32\s*\(\s*[iu]8vec4|subgroupAdd)\b' src/shaders/; then
    echo "ERROR: Forbidden Adreno 840 bug-triggering GLSL intrinsic detected (llama.cpp#30821 / ggml-vulkan:5288)!" >&2
    exit 1
fi

# 2. DP4A / bandwidth shaders (Wave-11A): compile WITH spirv-opt -O + hard spirv-val gate
#    Generates dual _rot.spv (VK_KHR_shader_subgroup_rotate) + _xor.spv (Vulkan 1.1 fallback)
#    for Stage-0/2/3f FWHT shaders so OpCapability GroupNonUniformRotateKHR is never declared on older BSPs!
glslangValidator -V --target-env vulkan1.3 -g0 --spirv-val -o build/spv/${name}.raw.spv "${src}"
spirv-opt -O --target-env=vulkan1.3 build/spv/${name}.raw.spv -o build/spv/${name}.spv
spirv-val --target-env vulkan1.3 build/spv/${name}.spv

# 3. Cooperative-matrix shaders (Wave-11B ONLY): STRICTLY NO -O (Guardrail G4: llama.cpp#29952!)
glslangValidator -V --target-env vulkan1.3 -g0 --spirv-val -o build/spv/${cm_name}.spv "${cm_src}"
spirv-val --target-env vulkan1.3 build/spv/${cm_name}.spv

# 4. Pack validated u32 word arrays into src/vk_spirv_blobs.h (total ~28-36 KiB .rodata!)
```

### 6.2 Mandatory On-Device GPR & Spill Audit Gate (`VK_KHR_pipeline_executable_properties`)
In `tests/test_vk_fitq_parity` (run on target Adreno 840/830 silicon), enable `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR` on every Wave-11 pipeline and assert:
- `Full Registers <= 48` (Guardrail G5 — prevents `40×` register-spill cliff!)
- `Private Memory Spill Bytes == 0`
- `0-ULP` (for pure-INT32 `d_fgu_part` & `d_fdown_i32`) and `<= 1e-4` max abs diff (for FP32 `SiLU`/`FWHT`) against `q4_tier2_gpu_fitq_eval_host_ref()` across **all 4 codes (`t2, t2p5, t3, t4`)** and **`nt = 1, 2, 3, 4`**.

---

## PART II — WAVE-11B: FULL-LAYER `128`-TOKEN `NPU HMX || ADRENO 840 VULKAN` PING-PONG PIPELINE (`125–145+ tok/s`)

---

## 7. Architectural Breakthrough: Overlapping 100% of Every Layer Across Both Chips

### 7.1 Attribution & Roofline Diagnosis of Post-Wave-11A Remaining Time
Even after Wave-11A cuts GPU MoE time in half (`4.50 s → 2.3 s`, eliminating `moe_wait`), Harmony's `P=2000` wall time (`~21 s`, `95 tok/s`) is still dominated by **sequential execution of non-MoE layer phases** where Adreno 840 sits **100% IDLE** while Hexagon `v81` executes both HMX dense GEMMs AND HVX vector/recurrence/attention ops back-to-back:

| Layer Component (`P=2000`, `40` Layers) | Current Sequential Time (`K=64`) | Current Silicon Usage | Wave-11B Dual-Chip Split (`128`-Tok Ping-Pong) |
|---|---|---|---|
| **GDN (`30` layers)** | `~7.5 s` | Hexagon HMX (dense) → Hexagon HVX (conv/recur) sequentially; **GPU 0%** | **HMX (`s+1`):** `in_proj_qkvz/ba` + `out_proj` **\|\|** **Vulkan GPU (`s`):** `conv1d` + **`4.12 TFLOPS` FP16 `coopmat` Chunkwise WY Recurrence in HPM!** |
| **QSA (`10` layers)** | `~7.5 s` | Hexagon HMX (QKV/O) → Hexagon HVX (indexer/SDPA) sequentially; **GPU 0%** | **HMX (`s+1`):** `q/k/v/o_proj` **\|\|** **Vulkan GPU (`s`):** `QK-norm/MRoPE` + `indexer` + **`4.12 TFLOPS` FP16 `coopmat` Sparse FlashAttention over `1M` Paged KV!** |
| **mHC + Norms + Router (`40L`)** | `~3.7 s` | Hexagon HVX sequentially; **GPU 0%** | **Vulkan GPU (`s`):** `hc_post_mix` + `hc_pre_mix` + `RMSNorm` + `router_top8` overlapped behind **HMX (`s+1`):** `out_proj` + `shared_expert`! |
| **MoE (`40L`)** | `~9.2 s` → `~4.5 s` (`K=128/256`) | Overlapped `NPU || GPU` | **HMX (`s+1`):** Tier-1 pinned experts + `shared` **\|\|** **Vulkan GPU (`s`):** Tier-2 `FITQ_TILE32` (`DP4A` + `7.06 TOPS` `coopmat` for hot `nt>=12`)! |

> **Clean-Room Attribution:** The `128`-token dual-stage `a2_hmx(s+1) || a3_gpu(s)` and `a4_hmx(s+1) || a5_gpu(s)` ping-pong pipeline structure is directly inspired by **`ThinkOffApp/TensorFold` `v0.4.3`** (`Apache-2.0`, commits `0473022a4`, `c3143e4db`, `64e7633a9`, `422ee7f17`, released Dec 13, 2026), which demonstrated `60 → 109 tok/s` prefill on `SM8850`. Harmony extends this architecture cleanly with: (1) **`178.05 GB/s` on-chip `VK_QCOM_tile_memory_heap` HPM** for GDN state + MoE scratch, (2) **`4.12 TFLOPS` FP16 / `7.06 TOPS` INT8 `VK_KHR_cooperative_matrix`** verified live in Gate V5-C, (3) **zero-copy `1M` paged KV compatibility** (vs `4K` context), and (4) **4-code `AlphaCentauri` `FITQ_TILE32` (`~21 GB` total vs `47 GB`)** while preserving Harmony's `18–24 tok/s` decode speed.

### 7.2 Exact Dependency-Free Ping-Pong Schedule (`Outer B = 256` or `512`, `Sub-Chunk S = 128`)

```mermaid
sequenceDiagram
    participant NPU as Hexagon v81 NPU (Deep-HMX + 8 MiB VTCM)
    participant GPU as Adreno 840 Vulkan (qfam[1] + 14.24 MiB HPM + 4.12T/7.06T CoopMat)

    Note over NPU,GPU: Layer L (Outer Batch B = 256 -> Sub-chunks s0=[0..127], s1=[128..255])
    Note over NPU,GPU: === Stage A: a2_hmx(s+1) || a3_gpu(s) ===
    NPU->>NPU: a2_hmx(s0): Dense QKV / in_proj_qkvz_ba (128 tok)
    par Sub-chunk s1 HMX || Sub-chunk s0 Attention/GDN
        NPU->>NPU: a2_hmx(s1): Dense QKV / in_proj_qkvz_ba (ZERO dep on S(s0)!)
    and
        GPU->>GPU: a3_gpu(s0): GDN conv1d + WY Recurrence (HPM) OR QSA Indexer + FlashAttn (1M KV)
    end
    Note over NPU,GPU: === Stage B: a4_hmx(s) || a3_gpu(s1) -> a4_hmx(s1) || a5_gpu(s0) ===
    par OutProj+Shared(s0) || GDN/QSA(s1) (causal state S(s0) now committed!)
        NPU->>NPU: a4_hmx(s0): out_proj + shared_expert + Tier-1 MoE hits (s0)
    and
        GPU->>GPU: a3_gpu(s1): GDN WY (reads S(s0)) OR QSA FlashAttn (reads KV(0..s0))
    end
    par OutProj+Shared+T1(s1) || mHC+Router+T2-MoE(s0)
        NPU->>NPU: a4_hmx(s1): out_proj + shared_expert + Tier-1 MoE hits (s1)
    and
        GPU->>GPU: a5_gpu(s0): hc_post/pre + RMSNorm + router + Tier-2 FITQ32 MoE (s0)
    end
    GPU->>GPU: a5_gpu(s1): hc_post/pre + RMSNorm + router + Tier-2 FITQ32 MoE (s1) (overlaps Layer L+1 a2_hmx(s0)!)
```

**Why Causal Correctness Is 100% Bit-Exact:**
- In **GDN layers (`30L`)**, `a2_hmx(s1)` (`in_proj_qkvz`, `in_proj_ba`) depends ONLY on the pre-attention hidden state `x[128..255]` — it has **zero dependency** on recurrent state $S(s_0)$! `a3_gpu(s1)` begins ONLY after `a3_gpu(s0)` signals its timeline semaphore committing $S(s_0)$ and `conv_hist(s0)` in exact causal order.
- In **QSA layers (`10L`)**, `a3_gpu(s0)` scatters `s0`'s quantized K/V blocks into Harmony's zero-copy `rpcmem` `Q4_RGN_KV_CACHE` ring (`14,336`-tok active ring + `1M` host spill pages) and signals completion before `a3_gpu(s1)` attends causally over `[0 .. pos_start + 255]`.
- **Cross-Layer Overlap:** `a5_gpu(s1)` of layer `L` overlaps directly with `a2_hmx(s0)` of layer `L+1` on the sub-chunk `s0` output that `a5_gpu(s0)` already completed — eliminating pipeline drain bubbles across all `40` layers!

### 7.3 Rule #1 / Rule #2 Evaluation of `VK_KHR_cooperative_matrix` (`7.06 INT8 TOPS`, `4.12 FP16 TFLOPS`)

| Workload | Matrix Shape (`M × N × K`) | Adreno 840 CoopMat Shape | Tile Utilization | Rule #1 / Rule #2 Verdict |
|---|---|---|---|---|
| **Wave-11A MoE (`K=64`, `nt=1..4`)** | `(512) × (1..4) × (2048)` | `64×16×32 SINT8` (narrowest!) | `6.25%–25%` (`75–94%` wasted!) | **`NO-GO` → Use Pure-INT32 `DP4A`!** Zero lane waste, `1 KiB` halo LDS, `0` weight-staging barrier, works on `SM8750` & `SM8850`. |
| **Wave-11A-2 Hot MoE (`K>=256`, `nt>=12`)** | `(512) × (12..16) × (2048)` | `64×16×32 SINT8→SINT32` (`7.06 TOPS`) | `75%–100%` | **`CONDITIONAL GO`:** Stage `64×32` decoded `int8` FITQ block in `QPITCH`-padded LDS (`+16 B` stride); ship ONLY if live A/B beats `DP4A` by `>= 1.15×` at `K=256`. |
| **Wave-11B GDN Chunkwise WY (`30L`, `S=128`)** | `32` heads × `64×128×128` FP16 | **`64×64×16 FP16` (`4.12 TFLOPS`)** | **`100%`** | **`STRONG GO`!** `S[32,128,128]` (`2.0 MiB` FP16 / `4.0 MiB` FP32) stays resident in `14.24 MiB` HPM (`178.05 GB/s`); `0.54 GFLOP/layer` = **`~0.13 ms` compute** (`~0.35 ms` total/layer — `100%` hidden behind HMX!). |
| **Wave-11B QSA Sparse FlashAttn (`10L`, `S=128`)** | `16Q:2KV`, `d=256`, `64×64` tiles | **`64×64×16 FP16` (`4.12 TFLOPS`)** | **`100%`** | **`STRONG GO`!** `Q[64,256] × K^T[256,64]` = `4` exact `64×64×16` tiles; reads Harmony's `Q4_RGN_KV_CACHE` `DMA_BUF` pages zero-copy (preserves `1M` paged KV!). |
| **Wave-11B Dense Overflow (`M>=64`)** | `128 × 2048 × 2048` INT8 | **`64×64×32 SINT8→SINT32` (`7.06 TOPS`)** | **`100%`** | **`STRONG GO`** if any layer's NPU HMX time exceeds GPU time (`0.608 ms` for `512×2048×2048` → `~0.15 ms` for `128×2048×2048`!). |

> **Remember Guardrail G4 (`llama.cpp#29952`):** EVERY Wave-11B `coopmat` shader MUST be compiled via `glslangValidator -V --target-env vulkan1.3 -g0 --spirv-val` **WITHOUT `-O`**, verified live in Gate V5-C (`0` SIGSEGVs, `0` mismatches across `INT8`, `FP16`, and `FP32`!).

---

## 8. Full-System Cost Accounting (Rule #2)

| Cost Dimension | Wave-11A (`K=64` Drop-In) | Wave-11A-2 (`K=128`) | Wave-11B (`B=256`, `128`-Tok Ping-Pong) |
|---|---|---|---|
| **Extra Weight RAM** | **`+0 B`** (`10 × 512 MiB` zero-copy `rpcmem` `DMA_BUF`) | **`+0 B`** | **`+0 B`** (dense + KV + Tier-2 slabs all shared zero-copy via `DMA_BUF`) |
| **Extra Host/GPU Scratch RAM** | **`+1.11 MiB`** (`type[6]` I/O) + **`0 B` LPDDR5X** (`8.766 MiB` on-chip HPM) | **`+4.8 MiB`** (`type[6]` + `q4_ipc.h` scratch) + `0 B` LPDDR5X (`9.27 MiB` HPM) | **`+14 MiB`** double-buffered `128`-tok ping-pong activation slabs (`rpcmem` `DMA_BUF`) + `<= 12 MiB` HPM |
| **LPDDR5X / NoC Contention** | **Lower than OpenCL!** Moving `d_fgu_i32/d_fhq/d_fdown_i32/d_fypair` to HPM removes `~100%` of GPU write-turnaround bus contention with Hexagon `v81`! | **-43.4% total MoE LPDDR5X bytes** (`214.8 GB → 121.5 GB`)! | **-71.2% MoE bytes** (`61.8 GB`); GDN `S` + QSA tiles live in HPM (`178.05 GB/s`), preventing DDR saturation during concurrent HMX + GPU execution! |
| **Sync & CPU Overhead** | `1` `vkQueueSubmit2` + `1` timeline check/layer (`< 70 µs` CPU, `0` `DMA_BUF_IOCTL_SYNC`, `0` `wx`/`wm`/`rb`) | `2×` fewer submits (`~777` calls vs `1,554` for `P=2000`) | `2` timeline handoffs per sub-chunk (`s0`/`s1`); `~160` submits per `P=2000` (`< 26 ms` total submit RTT!) |
| **Thermal / Power Hygiene** | `VK_PERF_HINT_TYPE_FREQUENCY_MAX_QCOM` strictly during `K >= 16` prefill bursts; **auto-reset to `DEFAULT`** on decode/idle; `K < 16` GPU `0%` active | Same + shorter prefill duration (`-20%` total Joules/prompt!) | Peak concurrent SoC power (`~10–13 W` burst) finishes `P=2000` in **`14–16 s`** (before thermal throttling onset on Redmagic 11 Pro active fan; monitor skin temp & step peel % down if `temp > 46°C`) |
| **1M Context & Decode Safety** | `100%` untouched (`18–24 tok/s` decode, `1M` paged KV) | `100%` untouched | `qsa_attn` reads `Q4_RGN_KV_CACHE` ring + Wave-9 Gather Arena zero-copy (`1M` KV preserved!); decode (`K=1`) bypasses Wave-11B completely! |

---

## 9. Verification Matrix & Acceptance Gates

Before merging any Wave-11A or Wave-11B implementation commit, ALL gates below MUST pass on idle silicon (`0%` competing GPU/DSP load):

1. **Gate W11-1 — Static & Build Hygiene:**
   - Zero occurrences of `unpack8`, `pack32(i8vec4/u8vec4)`, `subgroupAdd`, or `vkGetDeviceFaultInfoEXT` (`grep` gate).
   - Every SPIR-V module passes `spirv-val --target-env vulkan1.3`; zero `-O` flags on any `coopmat` module.
   - `aarch64-linux-android35-clang -std=c11 -Wall -Wextra -Werror -Wl,-z,max-page-size=16384`; `llvm-readelf -l` confirms all `LOAD` segments `0x4000`; `llvm-readelf -d` confirms **ZERO `libOpenCL.so` `NEEDED` entry**.
2. **Gate W11-2 — GPR / Spill & Bit-Exact Parity (`tests/test_vk_fitq_parity`):**
   - `VK_KHR_pipeline_executable_properties` reports `spill_bytes == 0` and `full_gprs <= 48` on all `36` Wave-11A pipelines.
   - **`0-ULP` exact match** on `d_fgu_i32` (`K_SPLIT=1`) and `d_fdown_i32` (integer dot sums) and `<= 1e-4` max abs diff on final `d_fyout` against `q4_tier2_gpu_fitq_eval_host_ref()` across **all 4 FITQ codes (`t2, t2p5, t3, t4`)**, **`nt = 1, 2, 3, 4`**, **`rot = {0, 64, 128, 512}`**, with/without `in_signs`/`out_signs`, AND multi-subbatch `K = 128` accumulation (`accum_mode = 0/1`).
   - Verified under BOTH HPM (`VK_QCOM_tile_memory_heap`) AND forced `DEV_LOCAL` fallback (`Q4_VK_FORCE_DEV_LOCAL=1`), AND BOTH `_rot.spv` AND forced `_xor.spv` (`Q4_VK_FORCE_XOR=1`).
3. **Gate W11-3 — Real-Model A/B Benchmark (`Qwen4-35B-A3B` `AlphaCentauri` 4-Code on `SM8850` & `SM8750`):**
   - **Wave-11A-1 Exit Bar:** `P=2000` >= **`95 tok/s`** on stock `SM8850` (vs `82.44 tok/s` Wave-10F OpenCL; `45–55%` peel), `gpu_ms/call < 1.6 ms`, `moe_wait_ms < 50 ms`, `0` fallbacks, greedy token-ID match `100%` vs Wave-10F, `K=1` decode regression `0%` (`18–24 tok/s`), GPU governor confirmed back at idle frequency after completion (`FREQUENCY_DEFAULT` reset).
   - **Wave-11A-2 Exit Bar (`K=128`):** `P=2000` >= **`102 tok/s`** on stock `SM8850`, `0` VTCM/HPM errors.
   - **Wave-11B Exit Bar (`128`-tok Ping-Pong):** `P=2000` >= **`125 tok/s`** on stock `SM8850`, `1M` paged KV smoke test PASS, `SM8750` (Adreno `830`) clean execution + Play Store APK (`com.harmony.qwen4`) smoke PASS.
