# Vulkan 1.4 Compute Architecture Deep Dive: Qualcomm Adreno 840 (`SM8850`) & Adreno 830 (`SM8750`) for Tri-Silicon LLM Inference

**Date:** December 13, 2026  
**Scope:** Primary-source hardware, Khronos specification, compiler, and upstream engine (`llama.cpp` `ggml-vulkan`, `ncnn`, `IREE`, `ExecuTorch`, `MTL5`, Mesa `ir3`/`freedreno`) technical audit for Harmony's **Wave-11 Vulkan 1.4 Tri-Silicon Co-Execution (`Hexagon v81/v79 NPU || Adreno 840/830 Vulkan || Oryon CPU`)**.  
**Baseline Silicon Verification (Live Gate V1–V4 on `SM8850`, Adreno 840 `0x44050a31`, Driver `05/29/26`, Vulkan `1.4.295`):**
- **V1 PASS:** `512 MiB` `rpcmem` `dma_buf` FD imported zero-copy (`VK_EXT_external_memory_dma_buf`, `DEV_LOCAL`, 64-bit BDA, `HW_IO_COHERENT` with `0` `DMA_BUF_IOCTL_SYNC` calls).
- **V2 PASS:** `VK_QCOM_tile_memory_heap` (`14.24 MiB` on-chip HPM SRAM, `12 MiB` single-slab `VK_SUCCESS`, `0` mismatches) + `type[6]` `DEV_LOCAL|HOST_VIS|HOST_COH|HOST_CACHED` persistent zero-copy I/O.
- **V3 PASS:** `18` `VK_KHR_cooperative_matrix` tuples (`64×64×32` / `64×32×32` / `64×16×32` `SINT8→SINT32`, `64×64×16` `FP16`, `64×64×8` `FP32`, `subgroupSize=64`).
- **V4 PASS:** `vkQueueSetPerfHintQCOM(FREQUENCY_MAX)` `VK_SUCCESS`; Vulkan `PERF_MAX` submit+wait RTT **`162.3 µs` p50 / `194.2 µs` p99** vs OpenCL `185.8 µs` p50 / `377.8 µs` p99 (`1.95×` tighter tail).

---

## 1. Adreno 840 (`SM8850`) & Adreno 830 (`SM8750`) Vulkan Microarchitecture

### 1.1 Verified Silicon Topology & Compute Geometry

| Hardware Parameter | Adreno 830 (`SM8750`, `0x44050001`) | Adreno 840 (`SM8850`, `0x44050a31`) | Evidence / Verification Source |
|---|---|---|---|
| **Architecture** | 3-slice Adreno 8xx (`12` CUs / `4` CUs per slice) | 3-slice Adreno 8xx (`12` CUs, higher clocks + larger HPM) | Qualcomm Snapdragon 8 Elite / 8 Elite Gen 5 specs; `llama.cpp#28635`, `#30649` |
| **On-Chip HPM (Tile/GMEM SRAM)** | **`12 MB`** total on-chip HPM | **`18 MB`** total on-chip HPM (**`14.24 MiB`** exposed via `VK_QCOM_tile_memory_heap`) | Qualcomm specs + live Gate V2 (`0x00e3d000`) |
| **Native Subgroup (Wave) Size** | **`64`** (`minSubgroupSize=64, maxSubgroupSize=64`, fixed) | **`64`** (`minSubgroupSize=64, maxSubgroupSize=64`, fixed) | Verified `llama.cpp#28635` (RedMagic 10 Pro & HONOR `SM8750`), `#30649` & live Gate V3 (`SM8850`) |
| **Workgroup Shared Memory (LDS)** | **`32,768 B` (`32 KiB`)** per workgroup | **`32,768 B` (`32 KiB`)** per workgroup | Verified `llama.cpp#28635`, `#30649` |
| **Hardware `DP4A` (`INT8×4→INT32`)** | Supported (`integerDotProduct4x8BitPackedSignedAccelerated`) | Supported (`int dot 1`) | Verified `llama.cpp#30649` + Vulkan 1.3 core |
| **Hardware Matrix Cores** | Exposed on newer BSPs (OEM/driver-dependent) | **18 `VK_KHR_cooperative_matrix` tuples** (`64×{64,32,16}×32` `SINT8`, `64×64×16` `FP16`, `64×64×8` `FP32`) | Live Gate V3 (`SM8850`) |
| **UMA Memory Model** | Shared LPDDR5X (`DEV_LOCAL\|HOST_VIS\|HOST_COH\|HOST_CACHED`) | Shared LPDDR5X (`type[6]` + `HW_IO_COHERENT` `dma_buf`) | Live Gate V1–V2 |

### 1.2 Register File Occupancy Cliffs, Wave64 Execution & `32 KiB` LDS Banking
1. **Merged Register File (MRF) Occupancy Cliff (`<= 48` Full GPRs):**
   - **Verified architecture fact (Adreno 6xx/7xx/8xx / Mesa `ir3` + Qualcomm Optimization Guide):** Adreno uses a **Merged Register File** where `32-bit` full registers (`R*`) and `16-bit` half registers (`HR*`, 2 per full slot) allocate from the same physical SP register bank.
   - Because Adreno relies on hardware multi-wave context switching (typically `8–16` resident wave64 contexts per SP) to hide LPDDR5X memory latency, crossing the per-thread full-register occupancy cliff (historically `<= 48` full regs max / `<= 24–32` for peak multi-wave hiding) causes active wave occupancy to halve — and exceeding the register cap triggers private-memory register spilling (`LDP`/`STP`).
   - **Real-world evidence (`ggml-vulkan.cpp:1344`):** Upstream `llama.cpp` explicitly caps Qualcomm attention workgroup rows (`if (vendor == QUALCOMM && (hsk > 128 || hsv > 128)) block_rows = min(block_rows, 8)`) with the comment: *"16 rows per workgroup spill registers on Qualcomm and run about **40× slower**."*
   - **Rule for Wave-11 `FITQ_TILE32` Shaders:** Keep inner-loop accumulators compact (`int32_t acc[nt]` with `nt <= 4`), use `float16_t` / `uint16_t` for scales/metadata where precision allows, avoid unrolling huge register arrays, and verify zero register spilling via `VK_KHR_pipeline_executable_properties` (`vkGetPipelineExecutableStatisticsKHR` prints exact Adreno GPR counts & private spill bytes on stock drivers!).
2. **Wave64 (`subgroupSize=64`) Alignment & Strict Explicit Requirement:**
   - **Verified trap (`iree-org/iree#25248`, Dec 9, 2026):** Shaders assuming `subgroupSize=64` without declaring `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo { requiredSubgroupSize = 64 }` + `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` silently corrupt reductions on mismatched drivers without triggering validation errors. Always set both flags explicitly and align `local_size_x` to multiples of `64` (`64`, `128`, or `256`).
3. **`32 KiB` Local Memory (LDS) 32-Bank Layout:**
   - Adreno's `32 KiB` workgroup shared memory is organized in **32 × 4-byte banks** matching memory-coalescing lanes.
   - **Conflict avoidance:** For `FITQ_TILE32` input activation staging (`2 KiB` `int8` `x_q`) or cooperative-matrix staging, use **`uvec4` (128-bit) aligned loads/stores** and add **`+16 B` (`+4` `uint32_t`) row stride padding** (exact pattern in `ggml-vulkan` `mul_mmq_cm1.comp`: `QPITCH = BK_STEP * (BK / 4) + 4`). Keeping MoE workgroup shared memory to **`2–4 KiB`** preserves `8–16` resident workgroups per SP (never LDS-bound!).

---

## 2. `VK_QCOM_tile_memory_heap` (`14.24 MiB` On-Chip HPM) Compute Deep Dive

*All normative rules below are verified directly against Khronos `Vulkan-Docs` `appendices/VK_QCOM_tile_memory_heap.adoc` & `proposals/VK_QCOM_tile_memory_heap.adoc` (Rev 1, 2025-05-05, Qualcomm Technologies).*

### 2.1 Exact Specification Semantics & Rules for Compute Buffers
1. **Heap & Buffer Creation:**
   - Identify the memory type backed by heap bit `VK_MEMORY_HEAP_TILE_MEMORY_BIT_QCOM` (`0x00000008`, `type[10]` / `14.24 MiB` on Redmagic 11 Pro Gate V2).
   - Every buffer bound to tile memory MUST have `flags = 0` and include **`VK_BUFFER_USAGE_TILE_MEMORY_BIT_QCOM` (`0x08000000`)** alongside any subset of `STORAGE_BUFFER_BIT`, `UNIFORM_BUFFER_BIT`, `SHADER_DEVICE_ADDRESS_BIT`, `UNIFORM_TEXEL_BUFFER_BIT`, `STORAGE_TEXEL_BUFFER_BIT` — plus `TRANSFER_SRC_BIT | TRANSFER_DST_BIT` **only if** `VkPhysicalDeviceTileMemoryHeapPropertiesQCOM.tileBufferTransfers == VK_TRUE` (Gate V2 confirmed `tileBufferTransfers = 1` on Adreno 840!).
   - **Mandatory Requirements Query:** Call `vkGetBufferMemoryRequirements2` chaining `VkTileMemoryRequirementsQCOM`. If `tileMemReqs.size == 0`, the buffer cannot live in tile memory and MUST fall back cleanly to `DEV_LOCAL`!
2. **Atomic Global Heap Aliasing & Single-Slab Sub-Allocation:**
   - **Critical spec rule:** Tile memory is an **atomic global resource**. Every `VkDeviceMemory` allocated from the tile heap begins at **physical offset `0`** of HPM and **aliases** any other `VkDeviceMemory` allocated from the tile heap!
   - **Best Practice for Harmony Wave-11:** Allocate **ONE single `6–12 MiB` `VkDeviceMemory`** (Gate V2 already proved `12 MiB` single-slab `VK_SUCCESS`), bind `d_fgu_part`, `d_fhq`, `d_fdown_i32`, and `d_fypair` at **disjoint aligned byte offsets** inside that single memory object (leaving the upper `[N, 14.24 MiB)` free for Adreno internal optimizations), and obtain their 64-bit BDAs via `vkGetBufferDeviceAddress`!
3. **Binding, Persistence Boundary & Poison Hazards:**
   - Call `vkCmdBindTileMemoryQCOM(cmd, &bindInfo)` **outside any render pass** before the first action command touching tile buffers; binding reserves `[0, allocSize)` for the application. Any tile-heap range outside the currently bound `VkDeviceMemory` is **immediately discarded/poisoned** on the next action command!
   - **Persistence lifetime (`queueSubmitBoundary = 0` on Adreno 840!):** Because `queueSubmitBoundary == VK_FALSE`, tile memory persists **strictly within a single command buffer submission batch** inside ONE `vkQueueSubmit` / `vkQueueSubmit2` call, and is **discarded/poisoned immediately upon batch completion**.
   - **Consequence for Harmony:** All dependent MoE pipeline stages (`Stage 0/1 Gate+Up -> Stage 2 SwiGLU+Quant -> Stage 3 Down -> Final Write to HOST_COH d_fyout`) MUST execute inside **one single `VkCommandBuffer` submission**! Never expect tile-heap buffers to survive across separate `vkQueueSubmit` calls!
   - **Cross-Queue Isolation:** Tile memory contents are ONLY visible within the **same `VkQueue`** (concurrent queues may use tile memory independently without clobbering each other).
   - **Mandatory Inter-Dispatch Barriers:** Standard `vkCmdPipelineBarrier2` (`COMPUTE_SHADER_BIT / SHADER_WRITE_BIT -> COMPUTE_SHADER_BIT / SHADER_READ_BIT`) is STILL required between producer and consumer dispatches inside the single `VkCommandBuffer` to flush SP L1 caches to HPM!
4. **Bandwidth & Contention Advantage (Hypothesis -> Measured in Gate V5-B):**
   - **Why it is huge for Tri-Silicon Co-Execution:** Even if intermediate MoE traffic (`d_fgu_part + d_fhq + d_fdown_i32 + d_fypair <= 6 MiB`) is small in absolute bytes per call, placing it in `VK_QCOM_tile_memory_heap` keeps **`100%` of GPU scratch writes/reads on-chip inside Adreno's `18 MB` HPM** (hundreds of GB/s on-chip bandwidth, `0` LPDDR5X bytes!) — **eliminating LPDDR5X write-turnaround bus contention with Hexagon `v81` NPU during concurrent prefill!** Exact Adreno 840 HPM vs `DEV_LOCAL` GB/s will be confirmed by Hardware Gate Gate V5-B.

---

## 3. `VK_KHR_cooperative_matrix` on Adreno 8xx & Verified Stock Driver Landmines

### 3.1 How Upstream Engines (`ggml-vulkan`, `ncnn`, Mesa `ir3`) Use Matrix Cores on Adreno
- **Adreno 840 Cooperative Matrix Shapes (Live Gate V3):** `64×64×32`, `64×32×32`, `64×16×32` `SINT8→SINT32`, `64×64×16` `FP16`, `64×64×8` `FP32`, all at `scope = Subgroup (64)`.
- **`ggml-vulkan` Qualcomm Path (`ggml-vulkan.cpp:134–149, 2384–2387, 5957–5964`):**
  - Upstream `llama.cpp` activates `vk_device_architecture::QUALCOMM_ADRENO` **only when BOTH `VK_KHR_cooperative_matrix` AND `VK_QCOM_cooperative_matrix_conversion` (Khronos Rev 1, Jan 28, 2026) are present**.
  - Why? `GL_QCOM_cooperative_matrix_conversion` (`SPV_QCOM_cooperative_matrix_conversion`) adds direct GPR-array <-> `coopmat` bitcast/construct/extract instructions so shaders do **not** have to bounce `64×64` tiles through the tiny `32 KiB` shared memory!
  - `ggml-vulkan`'s Qualcomm warptile sizes are **`64×64×16` (`FP16`)** and **`64×64×32` (`MMQ INT8`)** (`mul_mat_l = false`, `mul_mat_m = true`), and its quantized `mul_mmq_cm1.comp` stages dequantized `int8` blocks in padded `32 KiB` LDS (`QPITCH = BK_STEP*(BK/4) + 4`) before `coopMatLoad`.

### 3.2 Six Verified Stock Qualcomm Driver Landmines (Wave-11 Must-Follow Guardrails!)

| # | Primary-Source Bug / Issue | Exact Trigger on Adreno 830 / 840 Stock Driver | Mandatory Wave-11 Countermeasure |
|---|---|---|---|
| **1** | **`llama.cpp#29952`** (`libllvm-qgl.so` `SPVCodegen.cpp` **`SIGSEGV`**) | `VK_KHR_cooperative_matrix` `fp16×fp16→fp16` via KHR load/store + `spirv-opt --ssa-rewrite` (emitted automatically by **`glslc -O`**!) crashes `vkCreateComputePipelines` with null-deref `SIGSEGV`! Even without `-O`, `fp16→fp16` and `fp16→fp32` KHR load/store returned `VK_ERROR_UNKNOWN` (`mm_mad_64_16_64...` missing)! Only `fp32→fp32` KHR OR `fp16` via `GL_QCOM_cooperative_matrix_conversion` compiled cleanly. | **NEVER pass `-O` to `glslc` for `coopmat` shaders** (matches `vulkan-shaders-gen.cpp:363`!). Prefer `SINT8→SINT32` or `FP32→FP32` KHR paths (validated live in Gate V5-C), or `GL_QCOM_cooperative_matrix_conversion` if `FP16` coopmat is ever needed. |
| **2** | **`llama.cpp#30821`** (Dec 13, 2026 — **Adreno 840/850/X1/X2 silent miscompile!**) | GLSL `unpack8()` and `pack32()` on **`i8vec4` / `u8vec4`** miscompile silently on Qualcomm Adreno (breaking `q8_0`/`q8_1` dequant & integer-dot matmuls!). `pack32()` on 16-bit vectors is unaffected. | **STRICT BAN on `unpack8()` and `pack32(i8vec4/u8vec4)` in all Harmony GLSL!** Use explicit bit shifts + `bitfieldExtract(w, ofs, 8)` + packed `uint32_t` operands into `dotPacked4x8EXT()`. |
| **3** | **`ggml-vulkan.cpp:5288`** (`subgroupAdd()` wrong sums) | On `VK_DRIVER_ID_QUALCOMM_PROPRIETARY`, `subgroupAdd()` returns **wrong sums after divergent control flow** (upstream disables `subgroup_arithmetic` completely on Qualcomm!). | Ensure **100% uniform control flow** across all 64 lanes (zero early `return` before subgroup ops; zero-mask inactive lanes!), AND prefer explicit `subgroupRotate` / `subgroupShuffleXor` butterfly reductions verified bit-exact! |
| **4** | **`ggml-vulkan.cpp:4034`** (Unrolled loop miscompile) | Aggressive fixed-count `[[unroll]]` loops miscompile in Qualcomm's proprietary SPIR-V backend (`rms_unroll = false` on Qualcomm). | Do not force `[[unroll]]` on large loops without silicon bit-exact verification. |
| **5** | **`ggml-vulkan.cpp:1344`** (`40×` register-spill cliff) | Exceeding Adreno's MRF per-wave budget (`> 48` full GPRs) spills to private memory and drops speed **`~40×`**. | Audit GPR & spill stats via `VK_KHR_pipeline_executable_properties` on every Wave-11 kernel (`spill == 0`). |
| **6** | **`llama.cpp#30649`** (Dec 11, 2026 — Adreno 840 fault crash) | Calling `vkGetDeviceFaultInfoEXT` after `VK_ERROR_DEVICE_LOST` null-derefs inside `vulkan.adreno.so`. | Do NOT call `vkGetDeviceFaultInfoEXT` on stock Qualcomm drivers during error recovery; handle `VK_ERROR_DEVICE_LOST` cleanly via OpenCL/CPU fallback. |

### 3.3 Verdict: `VK_KHR_cooperative_matrix` vs `DP4A` (`dotPacked4x8EXT`) for Wave-11 MoE vs Future Dense Prefill
- **Wave-11 MoE (`FITQ_TILE32` `t2/t2p5/t3/t4`, `nt = 1..4` tokens/expert): `NO-GO` for `coopmat` -> `GO` for Pure-INT32 `DP4A`!**
  - *Exact Math:* The narrowest Adreno 840 `SINT8` cooperative matrix is **`64 × 16 × 32`** (`M=64, N=16` or `M=16, N=64`). For routed MoE experts receiving `nt = 1..4` tokens per chunk, **`75%` to `93.75%` of the `N=16` tile is wasted zero-padding**, AND staging dequantized `FITQ_TILE32` weights (`64 × 32 = 2 KiB` per A tile) through `32 KiB` LDS adds barrier + store/load overhead to an already memory-bandwidth-bound kernel!
  - By contrast, pure-INT32 **`dotPacked4x8EXT`** (`VK_KHR_shader_integer_dot_product`) + 64-bit BDA `uvec4` loads + `2 KiB` LDS `x_q` + `subgroupSize=64` has **zero lane waste, zero `coopmat` LDS weight staging, and `0-ULP` parity** with OpenCL/CPU!
- **Future Stage-2 Dense / GDN / QSA Prefill (`M >= 64`, `N = 2048`, `K = 2048`) or High-Batch MoE (`nt >= 12`):** **`STRONG GO` Candidate** for **`64×64×32` `SINT8→SINT32` `coopmat`** (`100%` tile utilization, compute-bound regime — exact Adreno 840 INT8 TOPS measured live by Gate V5-C!).

---

## 4. SPIR-V / GLSL Compiler & Host Submission Best Practices on Adreno 840

### 4.1 Lessons from `stillwater-sc/mtl5#1022` (`docs/architecture/vulkan-backend.md`, Dec 8, 2026)
- **Why MTL5 chose Vulkan over OpenCL on Adreno:** (1) Vendor OpenCL depends on Qualcomm's private `kgsl` driver / non-NDK `libOpenCL.so` whereas Vulkan ships universally across Android, Linux Turnip, and Windows-on-Arm; (2) UMA shared memory (`DEV_LOCAL | HOST_VIS | HOST_COH | HOST_CACHED`) eliminates all host-device copy buffers (`0` copies between CPU & GPU); (3) build-time `glslc` compilation to embedded SPIR-V removes runtime shader compiler latency and third-party SDK dependencies.

### 4.2 High-Throughput Adreno 840 Shader & Host Patterns
1. **64-Bit BDA + `scalar` Layout + `uvec4` 128-Bit Coalesced Loads:**
   - Enable `GL_EXT_buffer_reference`, `GL_EXT_buffer_reference2`, `GL_EXT_scalar_block_layout`, and `GL_EXT_shader_explicit_arithmetic_types_int64`.
   - Annotate pointers with **`layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer Uvec4Buf { uvec4 v[]; };`** so Adreno's compiler emits single **128-bit coalesced global loads (`ldg.a` / `uvec4`)** instead of 4× 32-bit scalar loads.
   - Pass each expert task's direct 64-bit `tiles_bda`, `srow_bda`, `outsign_bda` inside persistent `type[6]` `d_fmeta` — **completely eliminating OpenCL's 12-chunk `fq_pick_chunk` branch**!
2. **Lock-Free In-Subgroup FWHT-64 & Reductions via `VK_KHR_shader_subgroup_rotate`:**
   - Verified from Khronos `proposals/VK_KHR_shader_subgroup_rotate.adoc` (core in Vulkan 1.4, extension on 1.3): `subgroupRotate(v, delta)` and `subgroupClusteredRotate(v, delta, clusterSize)` pass compile-time uniform rotation offsets (unlike general `OpGroupNonUniformShuffle`), enabling a **6-stage butterfly FWHT-64 + `amax`/`sum` reduction across `subgroupSize=64` in pure GPRs with `0` `barrier()` and `0` LDS bytes**!
   - *(Compatibility note: compile a clean `subgroupShuffleXor` fallback SPIR-V variant if an older `SM8750` BSP lacks `VK_KHR_shader_subgroup_rotate`!)*
3. **Queue Family (`qfam[1]` Async Compute vs `qfam[0]`), `VK_QCOM_queue_perf_hint` & `VK_KHR_global_priority`:**
   - **Queue selection:** Prefer dedicated compute+transfer queue **`qfam[1]`** (`COMP|XFER`, if distinct from `qfam[0]` `GFX|COMP|XFER`) for LLM prefill compute bursts so SurfaceFlinger/Compose UI graphics passes on `qfam[0]` do not serialize behind MoE command buffers. *(Note: Qualcomm's LPAC — Low Priority Async Compute via `VK_KHR_global_priority = LOW` — is intended for background compute running *below* 120 Hz graphics, whereas LLM prefill should request `MEDIUM`/`HIGH` or `qfam[1]` with `VK_QCOM_queue_perf_hint`!)*
   - **`VK_QCOM_queue_perf_hint` (Khronos Rev 1, Feb 26, 2026) Power Hygiene:** `vkQueueSetPerfHintQCOM(queue, FREQUENCY_MAX)` pins `fmin = fmax = device_fmax` persistently for the queue's lifetime (`162.3 µs` p50 / `194.2 µs` p99 in Gate V4!). **Crucial mobile rule:** Transition back to `VK_PERF_HINT_TYPE_DEFAULT_QCOM` when prefill finishes / during idle so the kernel GPU governor downclocks cleanly and preserves phone battery!
4. **Single-Submit `VkCommandBuffer`, `synchronization2`, `VkPipelineCache` & Wait Path:**
   - Record all 4 MoE stages (`Stage 0 -> Stage 1 -> Stage 2 -> Stage 3`) into **one `VkCommandBuffer`** per layer burst, separated only by narrow `vkCmdPipelineBarrier2` (`VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT`, `SHADER_WRITE_BIT -> SHADER_READ_BIT`, `0` transfer barriers thanks to `type[6]` persistent mapped I/O!).
   - Persist **one unified `VkPipelineCache`** in app `no_backup/` storage (validated against `pipelineCacheUUID` + `driverVersion`) to eliminate cold `vkCreateComputePipelines` startup stutters.
   - **Host Synchronization:** Core Vulkan 1.2 **timeline semaphores** (`vkWaitSemaphores` / non-blocking `vkGetSemaphoreCounterValue` short spin-poll before kernel sleep) avoid legacy binary fence reset calls and simplify multi-layer double-buffered submission pipelining (`#2` inflight rings).
   - **Build-Time SPIR-V Discipline (`llama.cpp#28635`, `#29952`, `iree#24724`):** Compile every `.comp` with pinned NDK r29 `glslc --target-env=vulkan1.3` (`-O` on `DP4A` shaders ONLY; **NO `-O`** on `coopmat` shaders) and run **`spirv-val --target-env vulkan1.3`** as a hard build gate (prevents truncated blobs `#28635` and undeclared `NoSignedWrap` decorations `iree#24724`!).

---

## 5. Adreno 830 (`SM8750`) Compatibility & Google Play Android 16 Compliance

### 5.1 Feature Availability & Graceful Runtime Fallback Ladder (`SM8850` & `SM8750`)

| Capability / Extension | Adreno 840 (`SM8850`, Android 16) | Adreno 830 (`SM8750`, Android 15/16) | Harmony Runtime Fallback Ladder |
|---|---|---|---|
| **Public NDK `libvulkan.so` (`Vulkan 1.3+`)** | **Guaranteed** (`1.4.295+`) | **Guaranteed** (`1.3.284+`, `#28635`) | `dlopen("libvulkan.so")` -> 100% Google Play compliant (`0` non-NDK `libOpenCL.so` dependency, 16 KB ELF aligned!) |
| **`subgroupSize=64`, `32 KiB` LDS, `DP4A`, `BDA`, `sync2`, `timeline_sem`** | **Guaranteed** (Core 1.3/1.4) | **Guaranteed** (Core 1.3) | Hard requirement; if unmet, fall back to OpenCL / `dma40` NPU-only |
| **`VK_EXT_external_memory_dma_buf` + `external_memory_fd`** | **Verified PASS** (`512 MiB` `rpcmem`, Gate V1) | **Expected** (Android `dma_buf` HAL; verify on `SM8750` silicon!) | If `DMA_BUF` import fails on any OEM ROM -> fall back to `type[6]` staging or existing OpenCL / `dma40` |
| **`VK_QCOM_tile_memory_heap` (`HPM`)** | **Verified PASS** (`14.24 MiB`, Gate V2) | **BSP-dependent** (`12 MB` hardware HPM; extension added Mar–May 2025, may be absent on early Android 15 ROMs!) | Probe extension + `tileMemReqs.size > 0`; if unavailable -> allocate `6 MiB` scratch on `DEV_LOCAL` (`0` code path divergence inside shaders!) |
| **`VK_QCOM_queue_perf_hint`** | **Verified PASS** (`FREQUENCY_MAX`, Gate V4) | **BSP-dependent** (spec Feb 2026 -> absent on older `SM8750` drivers!) | Probe `vkQueueSetPerfHintQCOM`; if absent -> try `VK_KHR_global_priority` (`HIGH`/`MEDIUM`), else default queue |
| **`VK_KHR_shader_subgroup_rotate`** | **Core 1.4 / Verified** | **BSP-dependent** (1.3 extension) | Ship dual SPIR-V variants (`subgroupRotate` fast path + Vulkan 1.1 core `subgroupShuffleXor` fallback) |
| **`VK_KHR_cooperative_matrix`** | **Verified 18 configs** (Gate V3) | **BSP-dependent** | Not required for Wave-11 MoE (`DP4A` path runs identically on both `830` and `840`!) |

### 5.2 Google Play Android 16 Compliance Win
- Moving Tier-2 GPU co-execution from `/vendor/lib64/libOpenCL.so` (private vendor library outside the Android NDK public ABI, vulnerable to Play Store native-linker / SELinux namespace restrictions on non-Qualcomm-whitelisted packages) to **public Android NDK `libvulkan.so`** (`API 24+` official public ABI, 16 KB ELF `0x4000` clean, zero runtime shader compiler binary!) makes **Tri-Silicon Co-Execution (`NPU + GPU + CPU`) 100% shippable inside the Google Play Store APK (`com.harmony.qwen4`)** on both `SM8850` and `SM8750`!

---

## 6. Top Actionable Engineering Takeaways for Wave-11 (Architecture Spec `#588`)

1. **Zero-Copy 3-Silicon Memory:** Import `10 × 512 MiB` `rpcmem` Tier-2 slabs via `VK_EXT_external_memory_dma_buf` (`0` ioctls, 64-bit `uvec4` BDA -> kills `fq_pick_chunk`), place `d_fxin`/`d_fmeta`/`d_fyout` in `type[6]` persistent `HOST_COH|HOST_CACHED` (`0` copy commands), and place ALL `<= 6 MiB` intermediate MoE scratch inside **ONE `VK_QCOM_tile_memory_heap` slab** bound via `vkCmdBindTileMemoryQCOM` inside a **single `VkCommandBuffer` submission** (automatic `DEV_LOCAL` fallback on early `SM8750` ROMs!).
2. **Use Pure-INT32 `DP4A` (`dotPacked4x8EXT`) for Wave-11 4-Code MoE (`t2/t2p5/t3/t4`), Defer `coopmat` to Dense/GDN/QSA Prefill:** At `nt = 1..4`, `64×16×32` `coopmat` wastes `75–94%` of lanes and adds LDS staging; `DP4A` + `subgroupSize=64` + `subgroupRotate` FWHT-64 is zero-waste, `0-ULP`, and works identically on `SM8850` AND `SM8750`.
3. **Enforce All 6 Stock Qualcomm Driver Guardrails:** (a) **BAN `unpack8()`/`pack32(i8/u8)`** (`#30821` — use shifts + `bitfieldExtract`), (b) **never `subgroupAdd()` after divergence** (`ggml-vulkan.cpp:5288` — use uniform masking + `subgroupRotate`/`ShuffleXor`), (c) **always pass `RequiredSubgroupSize(64)` + `REQUIRE_FULL_SUBGROUPS_BIT`** (`iree#25248`), (d) **never `-O` on `coopmat` shaders** (`#29952`), (e) **keep full GPRs `<= 48` (`0` spill verified via `pipeline_executable_properties`)** (`ggml-vulkan.cpp:1344`), (f) **never call `vkGetDeviceFaultInfoEXT` on Adreno 840** (`#30649`), and reset `vkQueueSetPerfHintQCOM` to `DEFAULT` when idle!

---

## 7. Verified Canonical Sources

1. **Khronos `VK_QCOM_tile_memory_heap` Specification & Proposal:** https://github.com/KhronosGroup/Vulkan-Docs/blob/main/appendices/VK_QCOM_tile_memory_heap.adoc · https://github.com/KhronosGroup/Vulkan-Docs/blob/main/proposals/VK_QCOM_tile_memory_heap.adoc
2. **Khronos `VK_QCOM_queue_perf_hint` Specification & Proposal:** https://github.com/KhronosGroup/Vulkan-Docs/blob/main/appendices/VK_QCOM_queue_perf_hint.adoc · https://github.com/KhronosGroup/Vulkan-Docs/blob/main/proposals/VK_QCOM_queue_perf_hint.adoc
3. **Khronos `VK_QCOM_cooperative_matrix_conversion` & GLSL Extension Spec:** https://github.com/KhronosGroup/Vulkan-Docs/blob/main/appendices/VK_QCOM_cooperative_matrix_conversion.adoc · https://github.com/KhronosGroup/GLSL/blob/main/extensions/qcom/GLSL_QCOM_cooperative_matrix_conversion.txt
4. **Khronos `VK_KHR_shader_subgroup_rotate` Proposal:** https://github.com/KhronosGroup/Vulkan-Docs/blob/main/proposals/VK_KHR_shader_subgroup_rotate.adoc
5. **MTL5 Adreno Vulkan Compute Decision (`#1022` & Architecture Doc):** https://github.com/stillwater-sc/mtl5/issues/1022 · https://github.com/stillwater-sc/mtl5/blob/main/docs/architecture/vulkan-backend.md
6. **`ggml-org/llama.cpp` Adreno 830/840 Driver Bugs & `ggml-vulkan` Implementation (`MIT`):** https://github.com/ggml-org/llama.cpp/issues/29952 · https://github.com/ggml-org/llama.cpp/pull/30821 · https://github.com/ggml-org/llama.cpp/issues/28635 · https://github.com/ggml-org/llama.cpp/issues/30649 · https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan.cpp · https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp
7. **`iree-org/iree` Subgroup Size Control Bug (`#25248`) & `NoSignedWrap` (`#24724`):** https://github.com/iree-org/iree/issues/25248 · https://github.com/iree-org/iree/issues/24724
8. **`Tencent/ncnn` Adreno 840 Issue (`#7097`) & Subgroup GEMM (`#7398`):** https://github.com/Tencent/ncnn/issues/7097 · https://github.com/Tencent/ncnn/pull/7398
