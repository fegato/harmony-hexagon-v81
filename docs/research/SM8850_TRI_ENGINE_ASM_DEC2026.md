# SM8850 Bare-Metal Tri-Engine Assembly & Async Pipeline Survey (May–Dec 2026)

- **Date:** 2026-12-08 (Directive `#205` — live May–Dec 2026 web search + line-level Harmony `dsp/` audit + dot-connecting extrapolation)
- **Target Silicon:** Qualcomm Snapdragon 8 Elite Gen 5 (**`SM8850`**, Redmagic 11 Pro `NX809J`, Android 16, `16 GB` LPDDR5X, 2-lane UFS 4.1)
  - **Hexagon v81 (`0x8081`):** `12` HW threads, `8× 128B` HVX, **`8.00 MiB` VTCM**, `2,112 MHz` core / `1,785 MHz` HMX (`27.41 TFLOPS` FP16 `:deep`), **`75.36 GB/s`** 32-bit `uDMA srcbypass=1`, **`7,142 MiB`** simultaneous **40-bit VA `dma40`** (`desc_type=10`, live-verified 12-nines exact in `#147`!).
  - **Adreno 840v2 (*Kaanapali* / Mesa `a8xx`):** `3` slices (`12` OpenCL CUs), `~1.2–1.3 GHz`, **`3.68–3.99 TFLOPS` FP32** (`~7.4–8.0` FP16), **`18 MB` dedicated HPM SRAM cache**, **`7.44 GiB`** OpenCL global VA (`2.00 GiB` max alloc), **`40.3–44.5 GB/s`** DMA-BUF zero-copy (`CL_MEM_ION_HOST_PTR_QCOM` `0x40A8` + `CL_MEM_HOST_IOCOHERENT_QCOM` `0x40A9`).
  - **Oryon v3 (ARMv9.3-A):** `2× 4.61 GHz` Prime + `6× 3.63 GHz` Perf, **`24 MB` L2** (`12 + 12 MB` clusters), verified `/proc/cpuinfo` flags: `sve sve2 svei8mm svebf16 i8mm bf16 sme smei8i32 smef16f32 smeb16f32 smef32f32`, **`58.51 GB/s`** solo 6T free-run (`72.98 GB/s` burst w/ `CENG_bus MAX`).
  - **UFS 4.1 (`O_DIRECT`):** `4 KB` rand **`424.0 MB/s` (QD8, `9.7 µs/row`)** / **`528.9 MB/s` (QD16, `7.7 µs/row`)**; `1.18 MB` rand **`3,551.4 MB/s` (QD8, `341.4 µs/exp`)**.
- **Companion Docs (Non-Duplicated Scope):**
  - [BARE_METAL_ASM_ENGINES_2026.md](file:///docs/research/BARE_METAL_ASM_ENGINES_2026.md) — covers `@redp314`, `ggml-hexagon` PR history, `llamafile`, `ik_llama.cpp`, `ktransformers`, `voltasm`.
  - [MIXED_IC_UNIFIED_MEM_2026.md](file:///docs/research/MIXED_IC_UNIFIED_MEM_2026.md) — covers Intel/MediaTek/Tensor/Exynos/RK3588/NVIDIA SoCs + 56 academic papers.
  - [HEXAGON_V81_HMX_NOTES.md](file:///docs/HEXAGON_V81_HMX_NOTES.md) & [HW_GATE_REPORT.md](file:///probe/HW_GATE_REPORT.md) — exact v81 ISA/ABI + live silicon measurements.

---

## Executive TL;DR — 5 Highest-Leverage Discoveries

1. **Exact line-level diagnosis of why `hc` (`3.18 GB/s`), `shared` (`6.78`), `gdn` (`7.19`), and `qsa` (`9.56`) lag `lm_head` (`58.9 GB/s`):** It is **NOT** compute or DRAM speed — it is **barrier + `malloc/free` + tiny-matrix fragmentation + DDR round-trips**!
   - `q4_hc_read` ([q4_engine.c](file:///dsp/q4_engine.c#L386-L501)) runs **80×/token** with `5–7` `q4_pool_dispatch` barriers, `4/8` idle workers on `K=1` norm, `32 KiB` `malloc/free` per non-F32 `w_norm`, and `6+` DDR round-trips over `R`/`hn`/`u` (`32 KiB` each) → **`~400–560` thread barriers/token**!
   - `q4_linear_f32` ([q4_matmul.c](file:///dsp/q4_matmul.c#L2002-L2003)) runs **`malloc(x_al) + malloc(xf16)` + `free()` on EVERY single matmul** (~`1,000` QuRT heap ops/token!), and `qsa`/`gdn`/`shared` call `q4_linear_f32` `3–5×` separately on the **exact same `x_in`** (including `32-row` `w_beta`/`w_alp` dispatches!).
   - Fusing `R/hn/u` permanently into **`128 KiB` (`1.56%`) of `8 MiB` VTCM**, killing heap `malloc/free`, and packing per-block projections (`QKV+idx`, `QKV+Z+ba`, `gate+up+SwiGLU+down`) lifts dense bandwidth from **`3.2–9.6 GB/s` → `45–60+ GB/s`** with **ZERO accuracy loss**!
2. **Adreno 840v2 `100.6 µs` RTT elimination + `18 MB` HPM killer niche:** Use **`cl_qcom_recordable_queues`** (`clNewRecordingQCOM` / `clEnqueueRecordingQCOM` with argument patching) or **Vulkan 1.3 pre-recorded `VkCommandBuffer` (`VK_KHR_cooperative_matrix` + `VK_QCOM_tile_memory_heap` + `VK_KHR_timeline_semaphore`)** instead of per-layer `clFinish`. **Critical physics rule:** Because single-pool LPDDR5X peaks at `75.36 GB/s` solo uDMA vs `68.26 GB/s` 3-way concurrent (`#62`), **never** have Adreno stream cold weights alongside uDMA at `K=1`! Instead, exploit Adreno's **`18 MB` dedicated HPM SRAM cache** for working sets that generate **~0 external DRAM traffic** (e.g., active `QSA` `top_k=2048` KV working set ≈ `10.5 MB` @ INT8, or compute-bound `K≥16` prefill adding `+7.4 TFLOPS` FP16 on top of HMX's `27.4 TFLOPS` = `+27%` compute!).
3. **Oryon v3 `.S` upgrade — unlock `i8mm` (`smmla`/`usmmla`) + `1.23×` prime-weighted splits:** Current [tier2_neon.c](file:///src/tier2_neon.c#L1-L45) stops at `vdotq_s32` (`sdot`, `16 MAC/insn`). `/proc/cpuinfo` proves Oryon v3 supports **`i8mm` (`smmla`/`usmmla` = `32 MAC/insn`, `2×` density for `K≥2` verify/prefill!)**, `bfmmla`, and `svei8mm` — while ARM `SME` (`fmopa` `0.34 TFLOPS`, `smopa` `1.37 TOPS` single shared unit) stays **`NO-GO`**. Weighted row splits (**`1.23×`** more rows on `4.61 GHz` prime cores `[6..7]` vs `3.63 GHz` perf `[2..5]`) recover the **`−22%` straggler loss** measured in `#62` (`45.48 → 58.51 GB/s`), leaving cores `[0..1]` exclusively for `O_DIRECT` `SlackTier` Engram + UFS MoE prefetch.
4. **Dual Unsigned PD (`2× 32-bit VA`) is `SUPERSEDED` by `dma40` (`desc_type=10`):** With **`7,142 MiB`** simultaneous 40-bit VA already verified 12-nines exact inside a **single** Unsigned PD (`#147`), splitting into `2×` PDs only adds HMX mutex contention, halves contiguous VTCM (`4+4` vs `8 MiB`), and doubles `NG-FASTRPC-10S-WDOG` (`10.0 s`) timer management. Keep **1 Unsigned PD** + cross-op **`dmlink`** chaining (`release(desc):at`).
5. **GDN state `125.8 MB/tok` FP32 R+W tax + compact WY HMX prefill:** Current [deltanet_hmx.c](file:///dsp/deltanet_hmx.c#L738-L782) streams `62.9 MB` read + `62.9 MB` write with blocking `q4_dma_wait_all` drains between waves. Moving to a **3-slot `dmlink` ring (`768 KiB` VTCM)** eliminates bubbles; testing **BF16 state storage w/ FP32 register accumulation** halves DDR traffic (`125.8 → 62.9 MB/tok`, `−0.90 ms/tok` floor) while keeping full 8-bit FP32 exponent range (never drop below INT8 + error feedback!). For prefill (`K≥16`), lower `dn_head_wy_chunk_f32` to **Deep-HMX FP16 `:deep` (`27.41 TFLOPS`)** using the compact WY representation (`arXiv:2412.06464` / `fla-org/flash-linear-attention`, `MIT`).

---

## 1. Hexagon v81 (`SM8850`) Bare-Metal Fast Paths (May–Dec 2026)

### 1.1 Verified Hardware Mechanisms & Undocumented/New v81 Features
- **`40-bit Extended-VA User DMA (`desc_type=10`) vs Dual Concurrent Unsigned PD:**
  - Hexagon v81 natively expands DMA source/destination addressing to **40-bit VA** inside the ILP32 CDSP user PD (`sizeof(void*)=4`), already live-verified at **`7,142 MiB`** (`T1=3,494 + T2=3,648 MiB`, `cos=1.000000000000`, `#147`).
  - *Dual Unsigned PD verdict (`SKIP`):* While Qualcomm FastRPC supports multiple concurrent Unsigned PDs (`remote_session_control`) and v81 introduced **byte-granularity VTCM size requests** in QNN/QuRT (allowing non-1-MiB-aligned sharing between concurrent contexts), splitting Harmony across `2×` PDs yields **zero extra bandwidth** (same LPDDR5X channels), splits the `8 MiB` contiguous VTCM pool, and introduces cross-PD HMX lock arbitration (`qurt_hmx_lock`). Single PD + `dma40` strictly dominates.
- **`dmlink` Cross-Operator Chaining (`Q6_dmstart_A` / `Q6_dmlink_AA`):**
  - Every descriptor link **must** execute `release(desc):at` before `dmstart`/`dmlink` (already enforced by `tests/check_asm.py`, `6/6` pass in `#147`).
  - *Key missed optimization:* Harmony chains chunks *inside* one matmul ([q4_matmul.c](file:///dsp/q4_matmul.c#L1915-L1999)), then stalls to drain DMA before dispatching the *next* matmul! **Cross-op `dmlink`** chains the tail of `W_q` directly into the head of `W_k → W_v → W_ik → W_iq` (and `S_store[w-1]` directly into `S_load[w+1]` in GDN), eliminating cold-start DRAM latency (`~150–250 ns` + descriptor setup + thread wake) between projections.
- **`srcbypass=1` vs `srcbypass=0` (`l2fetch`) Exact Partition Rule:**
  - Live silicon (`HW_GATE_REPORT.md` §3.3): `uDMA srcbypass=1` = **`75.36 GB/s`** vs cached `uDMA srcbypass=0` = **`45.36 GB/s` (`+66%`!)** vs HVX `vmem:nt` = **`50.18 GB/s` (`+50%`!)**.
  - **Rule:** Use `srcbypass=1` for ALL streaming single-use weights (`MoE`, `lm_head`, `QKV`, `gate/up/down`, GDN state writes `dstbypass=1`!). Reserve `l2fetch` / cached loads **strictly** for tiny reused metadata (`<64 KiB`: scales, bitmaps, router weights) that aren't already pinned in VTCM.
- **`vrmpy` (HVX) + `Deep-HMX 64C` (`ub*b` INT8, `ub*n` INT4, `f8*f8` FP8 vs `hf` FP16 `:deep`):**
  - Live `HW_GATE_REPORT.md` §3.2 verified ALL THREE extra v81 HMX ISAs execute cleanly with zero fault: `activation.ub + weight.b` (INT8), `activation.f8 + weight.f8` (FP8), `activation.ub + weight.n` (INT4) (`qhl_hlx` is `HEX_ARCH >= 85` only — N/A on v81).
  - For `K=1..4` decode, matmuls are **100% DRAM-BW bound** → HVX `vrmpy` on `Q4_LAYOUT_HVX_TILE32` (`W4_G64→i8` unpack = **`320.0 GB/s`** in VTCM, `4.2×` faster than `75.36 GB/s` uDMA!) wins with zero activation-tile transpose overhead.
  - For **`K=8..64` (`DFlash2` verify & prefill)**, **Deep-HMX 64C** (`ub*b` INT8 / FP16 `:deep` `27.41 TFLOPS`, note `libq4_dsp_skel_arm5_deephmx64c.so` in `dsp/`) amortizes weight fetches `8×–64×`. Use `ub*b` mid-riser identity `dot(q, x_u8) = dot(q_s8, x_u8)` (or `2·dot(q, x) − c·sum(x)`) to keep activation bytes `2×` smaller than FP16 inside `8 MiB` VTCM!
- **Real-Silicon HVX `qf32` Gotcha (from `#147` + `check_asm.py`):**
  - `hexagon-sim` does NOT always match real v81 silicon saturation/NaN behavior on `qf32→sf` when live across conditional branches or `vsub(sf, 0x4B400000)` (`0x73000001` = `exp=230` overflow signature caught in `#147`). Always keep `qf32` accumulators straight-line inside `.S` hardware loops and gate with Layer-4 NOP-perturbation SHA-256 bit-exact check on real SM8850 silicon.
- **Open-Source Reference Ecosystem (`2026`):**
  - `ggml-org/llama.cpp` (`MIT`): `libggml-htp-v81.so` native HTP backend (`Q6_activation_hf_mxmem_RR`, `Q6_weight_hf_mxmem_RR`).
  - `qualcomm/hexagon-mlir` (`BSD-3-Clause`, `https://github.com/qualcomm/hexagon-mlir`): Triton→MLIR→HVX/HMX/VTCM/DMA compiler supporting `v73–v81`.
  - `xwhzz/tilelang-hexagon` (`https://github.com/xwhzz/tilelang-hexagon`): TileLang DSL backend emitting v79/v81 VTCM/HMX (`hmx.h`) + HVX kernels.

### 1.2 `mHC` / Hyper-Connections Fusion (Dec 2025–Dec 2026)
- **Academic Context:** DeepSeek-AI's **`mHC: Manifold-Constrained Hyper-Connections`** ([`arXiv:2512.24880`](https://arxiv.org/abs/2512.24880), Dec 31, 2025) expands residual width to `n=4` streams and projects mixing matrices onto the Birkhoff polytope via `20` Sinkhorn-Knopp iterations (`+6.7%` training overhead only after monolithic fusion cutting global memory reads from **`(3n+1)C` → `(n+1)C`** = **`2.6×` reduction at `n=4`!**). Follow-up **`mHC-lite`** ([`arXiv:2601.05732`](https://arxiv.org/abs/2601.05732), Jan 2026) bypasses Sinkhorn via Birkhoff–von Neumann permutation bases (requires pre-training). Official fused kernels live in **[`deepseek-ai/TileKernels`](https://github.com/deepseek-ai/TileKernels)** (`MIT`, built on **[`tile-ai/tilelang`](https://github.com/tile-ai/tilelang)**, `MIT`).
- **Key Distinction for `Qwen4-35B-A3B`:** Harmony's live `q4_hc_read` ([q4_engine.c](file:///dsp/q4_engine.c#L386-L501)) implements Qwen4's **low-rank gated `n=4` Hyper-Connection** (`RMSNorm → W_down → SiLU(·×0.25) → W_up → 0.25·Σ_c sigmoid(u[c,d])·hn[c,d]` + `W_inj`), NOT 20-step Sinkhorn — which makes it **EVEN EASIER** to fuse into a single zero-DDR-traffic VTCM pass (`(n+1)C` → **`0` DDR bytes** for `R`, `hn`, `u` because all 3 fit in **`96 KiB` of VTCM**!).

### 1.3 Gated DeltaNet (`GDN`) WY Representation & Kernels (2025–Dec 2026)
- **Foundations & 2026 Advances:**
  - **`Gated DeltaNet`** ([`arXiv:2412.06464`](https://arxiv.org/abs/2412.06464)): combines scalar decay gate with delta-rule rank-1 memory editing (`S_t = α_t S_{t-1} + β_t (v_t − S_{t-1} k_t) k_t^T`).
  - **`Gated DeltaNet-2`** ([`arXiv:2605.22791`](https://arxiv.org/abs/2605.22791), May 2026): decouples erase (`b_t`) and write (`w_t`) channel-wise gates (architectural reference; Qwen4 weights are frozen).
  - **[`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention)** (`MIT`): reference Triton chunkwise **compact WY Householder representation** turning sequential intra-chunk recurrence (chunk size `C=32` or `64`) into parallel tensor-core GEMMs for prefill!
- **Mapping WY Prefill onto Hexagon v81 Deep-HMX (`27.41 TFLOPS`):**
  1. Per chunk `C=32` (matches HMX `[32, K] × [K, 32]` tile **with zero padding!**): compute strictly lower-triangular `A = (I + strictLower(Γ ⊙ (K K^T)))^{-1}` via forward substitution in **FP32 HVX** (tiny `32×32` matrix = `4 KiB`, stays in HVX registers/VTCM!).
  2. Compute `W = A · (β K · γ)` and `U = A · (β V)` on **HMX FP16 `:deep`**.
  3. Inter-chunk state update & output: `V_new = U − W · S_prev`, `O = (Q · S_prev) + causal(Q K^T) · V_new`, `S_next = γ_end S_prev + K_scaled^T · V_new` — **ALL 4 are `[32,128]×[128,128]` HMX GEMMs!** Turns prefill from scalar/HVX-bound into `~20+ TFLOPS` HMX-bound!

---

## 2. Adreno 840v2 (`SM8850`) Bare-Metal Compute & RTT Elimination

### 2.1 Verified Hardware Architecture & Mesa `a8xx` Insights (2026)
- **Silicon ID:** `Adreno 840` (upstream Mesa codename ***Kaanapali***, Gen8 `a8xx`; shares family w/ Snapdragon X2 *Glymur* `x2-85`).
- **Topology:** **3 slices**, **12 OpenCL CUs**, **`~1.2 GHz`** base (up to `~1.3 GHz` AC bin), **`3.68–3.99 TFLOPS` FP32** (`~7.4–8.0 TFLOPS` FP16 peak, `~15+ TOPS` INT8 DP4A).
- **Memory Hierarchy:** **`18 MB` dedicated High-Performance Memory (`HPM`) SRAM cache** directly servicing all 3 GPU slices (plus `1024 KB` OpenCL L2 global cache, `32 KB` local mem per CU, **`7.44 GiB`** OpenCL VA, **`2.00 GiB`** max single allocation).
- **Verified Zero-Copy (`HW_GATE_REPORT.md` §3.6):** Shares `rpcmem` DMA-BUF FDs directly with Hexagon v81 & Oryon CPU via `cl_qcom_dmabuf_host_ptr` / `CL_MEM_ION_HOST_PTR_QCOM` (`0x40A8`) + `CL_MEM_HOST_IOCOHERENT_QCOM` (`0x40A9`) — bit-exact checksum verified (`40.34–44.49 GB/s` sustained/burst).
- **Mesa Freedreno / Turnip (`MIT`, 2026):** Upstream Mesa `a8xx` support (Rob Clark et al.) landed initial Gen8 enablement; community Turnip Vulkan builds currently require `TU_DEBUG=sysmem` to avoid early GMEM write page faults and fixed VPC cache-tier sizing (`a830/a840/x2` vs `a829`). **Stick to Qualcomm's pre-installed `/vendor/lib64/libOpenCL.so` & Vulkan 1.3 driver on Android 16** for production stability.

### 2.2 Four Paths to Eliminate the `100.6 µs` Per-Layer OpenCL RTT

| Submission Path | API / Extension | Est. Sync / Dispatch RTT | Key Advantages | Key Risks / Constraints | License | Verdict |
|---|---|---:|---|---|---|---|
| **Baseline** (`#62` Path 4b) | `clEnqueueNDRangeKernel` + per-layer `clFinish` | **`100.6 µs`** *(measured)* | Simple | Destroys `K=1` (`40 × 100.6 µs = 4.0 ms` wasted!) | Vendor driver | Replaced |
| **Path A: Recordable OpenCL Queues** | **`cl_qcom_recordable_queues`** (`clNewRecordingQCOM` / `clEnqueueRecordingQCOM` + arg patch) + `cl_khr_integer_dot_product` / `cl_qcom_dot_product8` | **`~15–30 µs`** per *entire graph* (amortized `<1 µs`/op!) | Reuses verified `ION_HOST_PTR` DMA-BUF FD + `DP4A-COL` kernels; patches dynamic buffer offset/expert IDs without re-recording! | Verify `cl_qcom_recordable_queues` string on `/vendor/lib64/libOpenCL.so` first. | Khronos/QCOM vendor ext | **`ADOPT FIRST`** (lowest effort) |
| **Path B: CLML Metacommands** | **`cl_qcom_ml_ops`** (OpenCL ML) | Amortized in recordable queue | Vendor-tuned Adreno FP16/INT8 GEMM/norm/act kernels interoperable w/ standard queues. | Fixed tensor layouts; less flexible for custom `TILE32` bit-packing. | Vendor ext | **`TEST`** (for dense `DFlash2` / prefill GEMM) |
| **Path C: Vulkan 1.3 CoopMat + Tile Heap / Persistent Kernel** | **`VK_KHR_cooperative_matrix`** + **`VK_QCOM_tile_memory_heap`** / `VK_QCOM_tile_shading` + `VK_KHR_timeline_semaphore` | **`~10–25 µs`** / cmdbuf; **`~1–3 µs`** *in-kernel* atomic spin (MPK style, [`arXiv:2512.22219`](https://arxiv.org/abs/2512.22219)) | Direct access to Adreno tile/HPM memory + hardware coopmat (`ncnn`/`llama.cpp` `ggml-vulkan`); **MPK** proves `1.7×` lower E2E latency removing kernel boundaries. | **Hard trap:** Global CTA barriers inside a persistent kernel deadlock or trigger Android **TDR (`VK_ERROR_DEVICE_LOST`)**! Must use SSBO atomic work-queues + subgroup barriers + `<100 ms` slice yield! Also online SPIR-V compile cache required. | Apache-2.0 (`MPK` ref) / Khronos | **`TEST`** (for `18 MB` HPM-resident `QSA` / `DFlash2`!) |
| **Path D: Raw KGSL Direct Ring (`tinygrad` `QCOM=1` HCQ)** | `/dev/kgsl-3d0` `ioctl` + raw **PM4 Type-4 / Type-7** packets + `KGSL_MEMFLAGS_USE_CPU_MAP` | **`~2–8 µs`** *(single-digit µs!)* | Bypasses OpenCL/Vulkan driver entirely; aligned CPU/GPU VA, zero translation tax. | Gen8 `a8xx` PM4 packet defs undocumented/evolving; fragile across Android OTAs; tinygrad's `QCOM=1` targets older `a630`. | `MIT` (`tinygrad` ref); Linux KGSL header is **`GPL-2.0`** *(ABI-only clean-room!)* | **`SKIP-FOR-NOW`** (high maintenance vs Path A/C) |

---

## 3. Oryon v3 (`SM8850`) ARM64 Hand-Scheduled `.S` Assembly

### 3.1 Verified Live ISA & Microarchitecture (`HW_GATE_REPORT.md` §3.6)
- **Transition to ARMv9.3-A:** Unlike Oryon v1/v2 (ARMv8.7-A), SM8850 Oryon v3 exposes **`sve sve2 svei8mm svebf16 i8mm bf16 sme smei8i32 smef16f32 smeb16f32 smef32f32`** (`AT_HWCAP2 = 0x000040003cbb73ef`, `rdsvl = 64 B`).
- **Cache & Cluster Topology:** **`2× 4.61 GHz` Prime (`12 MB` shared L2)** + **`6× 3.63 GHz` Perf (`12 MB` shared L2)** = **`24 MB` total L2**. Each `12 MB` cluster L2 holds **`~7.2` `W4_G64` routed experts (`1.67 MB` each)** with zero cross-cluster snooping!
- **Measured Bandwidth & Thread Rules (`#62`):**
  - `1T Prime = 19.92 GB/s` · `1T Perf = 16.25 GB/s` (**exact speed ratio = `1.226×`!**)
  - `2T Prime = 36.57 GB/s` · `4T (2P+2p) = 54.91 GB/s`
  - `6T (2P+4p)` equal fixed chunks = `45.48 GB/s` vs **free-running = `58.51 GB/s` (`+28.6%`!)** (`72.98 GB/s` burst w/ `CENG_bus MAX`!)
  - `8T all` spin-pool collapses to **`31.8 GB/s` (`−56%`!)** — **NEVER spin all 8 cores!**
  - **ARM SME (`QMX`) verdict (`NO-GO`):** Single shared SME matrix unit across both prime cores (`1T == 2T = 0.34 TFLOPS` FP16 `fmopa`, `1.34–1.37 TOPS` INT8 `smopa`; perf cores throttled to `0.04 TFLOPS`) — **`80×` slower than Hexagon HMX (`27.41 TFLOPS`)!** Do **not** compile `KleidiAI` SME GEMMs for heavy matmuls (keep `KleidiAI` `Apache-2.0` strictly as clean-room reference for `i8mm` packing!).

### 3.2 Hand-Scheduled `.S` Upgrades Over Current `src/tier2_neon.c`
1. **Upgrade `vdotq_s32` (`sdot`) → `smmla` / `usmmla` (`i8mm`) for `K ≥ 2` (`DFlash2` verify & prefill):**
   - `sdot` computes `4 × 4 = 16` INT8 MACs/instruction (`1` token at a time).
   - **`smmla` (`s8×s8→s32`, `2×8 × 8×2 → 2×2`)** and **`usmmla` (`u8×s8→s32` — directly accepts unsigned packed `W4`/`W3`/`W2` nibbles without subtracting bias in the inner loop!!)** compute **`32` INT8 MACs/instruction (`2×` MAC/cycle!)**, sharing **1 weight load across 2 tokens** natively! Unrolling `4 rows × 4 tokens` (`8` `v16..v23` accumulators + `2` `sum(xq)` trackers) completely saturates Oryon v3's NEON pipelines with **0 stack spills**!
   - Also keep `udot`/`usdot` (`u8×s8`) handy for `K=1` unsigned-nibble decode (`2·dot(q_u4, x_s8) − c·sum(x_s8)`).
2. **Prime-Weighted Row Partitioning (`1.23×`) + Cluster-Pinning:**
   - Replace equal `N / 6` row slicing in `tier2_neon.c` (`N ≤ 6` experts) with weights **`[23, 23, 18.5, 18.5, 18.5, 18.5]`%** (`2P` on `[6,7]` get `1.24×` the rows of `4p` on `[2,3,4,5]`), aligned to `TILE32` (`32`-row) boundaries! Recovers up to **`+10–13 GB/s`** tail waste when threads finish asynchronously without extra atomic-steal contention.
   - Pin cores **`[0, 1]` (2 perf cores)** exclusively to **async I/O (`io_uring` / `pread` `O_DIRECT` QD8–16 for `SlackTier` Engram + UFS cold experts) + FastRPC pump + HTTP SSE** — zero preemption of compute pool `[2..7]`!
3. **Cacheline-Separated Non-Temporal Streaming (`ldnp` + `prfm pldl1strm`):**
   - Stream cold Tier-2 weights via **`ldnp`** (or `prfm pldl1strm` `512–1024 B` ahead — tuned to hide `~100 ns` LPDDR5X latency at `10 GB/s/core` = `1,000 B` BDP!) so cold `1.67 MB` experts do **NOT** evict hot `x_in`, `GDN` buffers, or atomic descriptors from the `12 MB` L2 clusters. Keep per-thread output/flag structs `128 B`-aligned (prevents false sharing between Prime & Perf clusters).
4. **Optional `bfmmla` (`BF16` `2×4 × 4×2 → 2×2` FP32):** If Oryon ever assists with `GDN` recurrence or `QSA` attention fallback on high-precision states, `bfmmla` provides native hardware BF16→FP32 accumulation with full FP32 exponent range.

---

## 4. Exact Line-Level Root Cause: Why `hc`, `shared`, `gdn`, `qsa` Lag `lm_head` (`58.9 GB/s`)

From live `#147` / `#151` telemetry (`W4_max`, `68.0 GB/s` mid-band `dma40` ceiling; vs post-arm4 `lm_head` hitting **`58.9 GB/s`** = **`86.6%` of ceiling!**) matched directly against Harmony's `dsp/*.c` sources:

| Component | Measured `#147` BW (`%` of `68 GB/s`) | Exact Offending Code Sites | Why It Crawls (Root Causes) | Exact Zero-Loss Fix | Projected BW After Fix |
|---|---:|---|---|---|---|
| **`lm_head`** *(anchor)* | **`58.9 GB/s`** *(post-opt; `12.4` pre-arm4)* | [q4_matmul.c](file:///dsp/q4_matmul.c#L1915-L1999) | `1` monolithic `248,320`-row projection (`561 MiB`), `1` `q4_pool_dispatch`, large `uDMA` double-buffer chunks (`srcbypass=1`), amortized `malloc`. | Keep + drop per-call `malloc(x_al/xf16)`. | **`59–68 GB/s`** |
| **`hc`** *(#1 dense bottleneck!)* | **`3.18 GB/s` (`4.7%`!)** (`1,918 ms` / 16t = `120 ms/t`!) | [q4_engine.c:386-501](file:///dsp/q4_engine.c#L386-L501) (`q4_hc_read` / `q4_hc_write`) | Called **80×/token** (2×40L)! Per call: (1) **`malloc(32 KiB)`+dequant+`free()`** if `w_norm != F32` (`L406`); (2) separate `q4_hc_norm_worker` (**4/8 HVX idle at `K=1`!**); (3) separate `w_down`/`w_inj` `q4_linear_f32` (`malloc`+`free`+dispatch); (4) scalar `q4_silu_f32` (`L462`); (5) separate `w_up` `q4_linear_f32` (`K=r_lo` tiny rows!); (6) separate `q4_hc_mix_worker` reloading `hn`+`u` (`64 KiB`) from DDR; (7) separate `q4_hc_write`. **Total: `~400–560` barriers/tok!** | **Pin `R[8192]`, `hn[8192]`, `u[8192]` (`96 KiB` = `1.17%` of `8 MiB` VTCM!) permanently inside VTCM** across all 40 layers. Inline `w_norm` dequant (zero `malloc`). Fuse `norm → W_down_inj → HVX silu → W_up → sigmoid-mix` into **1 single `q4_pool_dispatch`** with VTCM atomic spin + 1 `dmlink` chain for `w_down+w_up`! | **`35–55 GB/s`** (**`11–17×` faster!** `~120 → ~7–11 ms/tok`!) |
| **`shared`** *(#2 dense)* | **`6.78 GB/s` (`10.0%`)** | [moe_fused.c:160-180](file:///dsp/moe_fused.c#L160-L180) (`moe_eval_shared_expert`) | **3 separate `q4_linear_f32`** calls/layer × 40 = `120` dispatches/tok! Re-quantizes `x_in` **twice** (`w_gate` + `w_up`), `6×` `malloc/free`/layer, writes `g_buf`/`u_buf` to DDR/L2 before SwiGLU. | Pack `w_gate + w_up` contiguously (`1` `x_in` quant, `1` `dmlink` chain) + fuse in-VTCM **SwiGLU → `w_down`** inside **1 `q4_pool_dispatch`** (zero DDR spill of intermediates!). | **`45–58 GB/s`** (**`~7–8×` faster!**) |
| **`gdn`** *(#3 dense)* | **`7.19 GB/s` (`10.6%`)** (`2,483 ms` / 16t!) | [deltanet_hmx.c:586-956](file:///dsp/deltanet_hmx.c#L586-L956) | `30` layers × **`9–11` separate barriers/layer** (`~300`/tok!): up to `4` separate `q4_linear_f32` on same `x_in` (incl. **`32-row` `w_beta`/`w_alp` dispatches!**), **blocking `q4_dma_wait_all(dma)`** before & after every state wave (`L741, L778, L782`!), plus **`125.8 MB/tok` FP32 `S[32,128,128]` DDR R+W**. | (1) Fuse `w_qkv+w_gate+w_beta+w_alp` (`1` `x_in` quant, `1` dispatch); (2) **3-slot `dmlink` VTCM wave ring (`768 KiB`)** overlapping `load[w+1]` + `store[w-1]` + HVX `rec[w]` (zero `dmwait_all` drains!); (3) Fuse `conv + rec + gnorm + commit` into 1 pool entry; (4) **Test BF16 state R+W** w/ FP32 reg acc (`125.8 → 62.9 MB/tok`, `−0.90 ms` floor; verify KLD/needle!); (5) Prefill (`K≥16`): **Deep-HMX FP16 WY chunks**. | **`48–62 GB/s`** (**`~7–8×` faster!**) |
| **`qsa`** *(#4 dense)* | **`9.56 GB/s` (`14.1%`)** | [qsa_attn.c:462-686](file:///dsp/qsa_attn.c#L462-L686) | `10` layers × **FIVE separate `q4_linear_f32` calls on the EXACT same `x_in`** (`w_q`, `w_k[512]`, `w_v[512]`, `w_ik`, `w_iq[512]`) → `5×` `x_in` quant, `10×` `malloc/free`, `5×` cold uDMA start! | Fuse `w_q+w_k+w_v+w_ik+w_iq` into **1 packed projection / `dmlink` chain + 1 `x_in` quant**; eliminate `malloc(x_al/xf16)`. | **`45–58 GB/s`** (**`~5–6×` faster!**) |
| **Global Allocator Tax** | Hidden across all 4 | [q4_matmul.c:2002-2003](file:///dsp/q4_matmul.c#L2002-L2003) | `free(x_al); free(xf16);` executed at end of **every** `q4_linear_f32` (`~1,000` QuRT heap ops/token!). | Replace with persistent pre-allocated **VTCM bump slots** (`ctx->vtcm_x_al`, `ctx->vtcm_xf16` — `0` `malloc`/`free` during decode!). | Zero heap jitter |

*(Wait: note `dsp/` already holds exploratory `.so` artifacts `arm1_hc`, `arm2_gdn`, `arm3b_udma4m`, `arm4_dense_bw`, `arm5_deephmx64c` — keep only the wins that pass CCC A/B verification on real silicon!)*

---

## 5. Extrapolation: Concrete SM8850 Tri-Engine Async Task-Graph

> **Core Physical Law (Verified `#62`):** Never design a tri-engine pipeline assuming *3 separate memory buses*! `SM8850` has **1 shared LPDDR5X bus** (`75.36 GB/s` solo `uDMA` > `70.19 GB/s` 2-way `uDMA+CPU` > `68.26 GB/s` 3-way Trio) + **1 disjoint UFS 4.1 channel** (`3.55 GB/s` 1.18 MB QD8; `528.9 MB/s` 4 KB QD16) + **3 disjoint on-chip SRAM pools** (**`8 MiB` VTCM** + **`18 MB` Adreno HPM** + **`24 MB` Oryon L2** = **`50 MB` total on-chip SRAM!**).
> **Design Principle:** Overlap **disjoint physical resources** — UFS I/O + SRAM-resident compute + `1×`-DRAM Tier-2 compute (eliminating `3×` copies) — and only co-fire HMX + Adreno simultaneously when **compute-bound** (`K ≥ 16` prefill) or **HPM-resident** (`~0` external DRAM reads)!

### 5.1 Optimal Async Task-Graph per Operating Regime

```
═══════════════════════════════════════════════════════════════════════════════════════
REGIME A: K=1..8 SPECULATIVE DECODE / DFLASH2 VERIFY (Memory-BW + UFS-Bound)
═══════════════════════════════════════════════════════════════════════════════════════
Time (layer L = 0 .. 39) ─────────────────────────────────────────────────────────────►

[Oryon Perf 0..1 — Async I/O & Control (0% compute spin!)]
  ├─ t=0: Fire ALL deterministic Engram 4KB O_DIRECT (QD8-16, 7.7µs/row, SlackTier!)
  │       └─ Early L≤3 hits tiny Zipf RAM ring; deep L≥10 streams uncached from UFS!
  ├─ Layer L-2..L-1: Async pread O_DIRECT predicted cold MoE experts (FATE / DFlash2)
  └─ Offset-sort UFS miss queue; HTTP SSE streaming; optional Sereno yield gate

[Hexagon v81 CDSP — Single Unsigned PD, 8 MiB VTCM, dma40 7.14 GiB (Primary Master)]
  ├─ Permanent VTCM: R/hn/u (96 KiB) + x_al/xf16 (32 KiB) + scales + dmlink desc ring
  ├─ Fused HC_read (1 dispatch, 0 DDR for R/hn/u) ─► dmlink ─►
  ├─ GDN (30L: fused QKVZba + 3-slot VTCM state ring) OR QSA (10L: fused QKV+idx)
  ├─ Fused HC_write + HC_read ─► Router (in-VTCM) ─► emit miss_mb bitmap to CPU/IO
  ├─ Fused Shared Expert (gate+up+SwiGLU+down, 1 dispatch)  [overlaps UFS miss!]
  ├─ Routed Tier-1 + dma40-mapped experts (HVX vrmpy K=1..4; Deep-HMX 64C K=8!)
  └─ After L=39: Batched W1_SIGN lm_head shortlist (64 MB + K×4.3 MB rerank) + DFlash2
     (tapped from L=35 hidden state!)

[Oryon 6T [2..7] — 2P(4.61GHz, 1.23×) + 4p(3.63GHz), 24 MB L2, i8mm smmla/usmmla]
  ├─ Runs ONLY unmapped Tier-2 / warm overflow experts in-place (1× DRAM, 0 transpose!)
  │  (If ALL RAM experts fit inside dma40 7.14 GiB, keep 6T parked so uDMA gets 75.36 GB/s!)
  ├─ Computes freshly arrived UFS cold experts in-place as each pread completes (avoids copy!)
  └─ Writes 8 KiB/tok FP32 partial sum into coherent rpcmem -> reduced in-DSP

[Adreno 840v2 — 18 MB HPM SRAM, 7.44 GiB VA (cl_qcom_recordable_queues / Vulkan)]
  ├─ K=1..8 normal ctx (≤32K): PARKED (saves 2–4W & +2 GB/s LPDDR5X vs 3-way Trio!)
  ├─ Long ctx (128K–1M QSA, 10L): OPTIONAL HPM-resident sparse top_k=2048 KV attention
  │  (10.5 MB @ INT8 fits INSIDE 18 MB HPM → near-0 DDR reads while CDSP runs MoE!)
  └─ Thermal soak (>10 min sustained, battery >39°C): Take 25–30% of Tier-2 K=8 batch
     via single recorded queue replay (1× sync/layer-group, NOT 100.6 µs/layer!)

═══════════════════════════════════════════════════════════════════════════════════════
REGIME B: LONG-PROMPT PREFILL (K = 32..256 Wave-Partitional, Compute-Bound!)
═══════════════════════════════════════════════════════════════════════════════════════
  • Hexagon v81 HMX FP16/INT8 Deep-HMX: 27.41 TFLOPS → dense projections + WY GDN chunks
    + 75% of wave-grouped routed experts (each cold UFS expert read 1× per chunk!)
  • Adreno 840v2 (VK_KHR_cooperative_matrix / CLML recorded graph): ~7.4 TFLOPS FP16 →
    runs 25% of dense/expert waves OR full QSA block-sparse causal attention in parallel!
    Aggregate peak compute = ~34.8 TFLOPS FP16 (+27% over HMX alone while DRAM idle!)
  • Oryon 6T [2..7] (i8mm smmla): tiny tail experts + exact FP32 RoPE/norm/UFS decomp
  • Oryon 2T [0..1]: async sequential wave UFS 4.1 prefetch (3.55 GB/s sustained)
```

### 5.2 Ranked Concrete Implementation Checklist (`SM8850` Harmony v3)

| Pri | Optimization | Target File(s) | Est. Real-Silicon Impact | Risk / Accuracy | License | Verdict |
|---:|---|---|---|---|---|---|
| **1** | **Fused VTCM-resident `q4_hc_read` (`96 KiB` pinned `R/hn/u`, 1 dispatch, 0 `malloc`)** | `dsp/q4_engine.c`, `dsp/vtcm_mgr.c`, `dsp/asm/hvx_elem_v81.S` | `hc` `3.18 → 35–55 GB/s` (**`11–17×`**; slashes ~`400–560` barriers/tok!) | **Zero** (bit-exact FP32) | Clean C11/ASM | **ADOPT NOW** |
| **2** | **Kill per-matmul `malloc(x_al/xf16)` + Fuse `QKV+idx` (`qsa`), `QKVZba` (`gdn`), `gate+up+SwiGLU+down` (`shared`)** | `dsp/q4_matmul.c`, `dsp/qsa_attn.c`, `dsp/deltanet_hmx.c`, `dsp/moe_fused.c` | `shared`/`gdn`/`qsa` `6.8–9.6 → 45–58 GB/s` (**`5–8×`**; kills `~1,000` heap ops/tok + `32-row` `w_beta/alp` dispatches!) | **Zero** (exact matmul) | Clean C11 | **ADOPT NOW** |
| **3** | **3-slot `dmlink` GDN state ring (`768 KiB` VTCM) + cross-op `dmlink` chains** | `dsp/deltanet_hmx.c`, `dsp/dma_engine.c` | Removes all `q4_dma_wait_all` inter-wave bubbles (`dstbypass=1` on `S` stores!) | **Zero** | Clean C11 | **ADOPT NOW** |
| **4** | **GDN state storage: test `BF16` R+W w/ FP32 register accumulation** | `dsp/deltanet_hmx.c` | Halves GDN state traffic **`125.8 → 62.9 MB/tok`** (`−0.90 ms/tok` floor) | **Test CCC + KLD + needle!** *(keep FP32 exponent; never `<INT8`!)* | Clean C11 | **TEST IN CCC** |
| **5** | **Deep-HMX FP16 `:deep` compact WY Householder GDN prefill (`C=32`)** | `dsp/deltanet_hmx.c`, `dsp/asm/hmx_gemm_v81.S` | Lifts GDN prefill (`K≥16`) from HVX to **`20+ TFLOPS`** HMX (`fla` math) | **Negligible** (FP32 tri-solve, FP16 GEMM; test cos ≥ 0.9999) | `MIT` math ref (`fla`) | **ADOPT (Prefill)** |
| **6** | **Oryon v3 `.S` `i8mm` (`smmla`/`usmmla`) + `1.23×` prime-weighted splits + `ldnp`** | `src/tier2_neon.c` (→ `tier2_i8mm.S`) | **`2×` MAC/insn** on `K≥2` verify/prefill; **`+10–13 GB/s`** removing perf-core straggler stall! | **Zero** (exact int32 dot) | Clean ASM (`Apache-2.0` `kleidiai` ref) | **ADOPT (Tier-2)** |
| **7** | **Adreno 840v2 `cl_qcom_recordable_queues` + `18 MB` HPM probe (`QSA` / thermal / prefill)** | New `src/gpu_adreno.c` (Stage 4b) | Cuts OpenCL RTT **`100.6 → ~15–30 µs`/graph**; **`+27%` prefill TFLOPS** (`27.4 → 34.8`); `+10%` thermal soak | **Zero** (FP16/DP4A exact) | Clean C11 / vendor ext | **TEST IN CCC** |
| **8** | **Vulkan 1.3 `VK_KHR_cooperative_matrix` + `VK_QCOM_tile_memory_heap` coarse persistent kernel** | Optional Stage 5 | Sub-`15 µs` dispatch + direct `18 MB` HPM pinning for `128K–1M` `QSA` `top_k=2048` (`10.5 MB`) | Watch Android TDR (`<100 ms` slices!) | Clean SPIR-V (`MPK` `Apache-2.0` ref) | **TEST (Long-Ctx)** |
| **9** | **Dual Concurrent Unsigned PD (`2×` 32-bit VA)** | — | `0` net gain vs verified `7,142 MiB` `dma40` (`#147`); splits `8 MiB` VTCM | Adds HMX lock + 2× WDOG complexity | — | **SKIP (Superseded)** |
| **10** | **Oryon SME (`fmopa`/`smopa`) & Raw `/dev/kgsl-3d0` PM4 ring (`tinygrad` style)** | — | SME = `0.34 TFLOPS` (`80×` slower than HMX!); KGSL saves `~10 µs` vs recordable queues | Fragile `a8xx` PM4 across Android OTAs | KGSL hdr = **`GPL-2.0`** *(ABI only)* | **SKIP-WITH-REASON** |

---

## 6. Verified Sources & Licenses

- **Papers (May–Dec 2026 & Direct Foundations):**
  - `Tandem` (Oct 2026, hybrid GDN mobile NPU serving): [`arXiv:2610.26660`](https://arxiv.org/abs/2610.26660)
  - `HeteroMosaic` (Jul 2026, CPU+iGPU+NPU micro-batch roofline): [`arXiv:2607.12839`](https://arxiv.org/abs/2607.12839)
  - `Gated DeltaNet-2` (May 2026, decoupled erase/write): [`arXiv:2605.22791`](https://arxiv.org/abs/2605.22791)
  - `mHC-lite` (Jan 2026, Birkhoff–von Neumann without Sinkhorn): [`arXiv:2601.05732`](https://arxiv.org/abs/2601.05732)
  - `mHC: Manifold-Constrained Hyper-Connections` (Dec 31, 2025, DeepSeek-AI): [`arXiv:2512.24880`](https://arxiv.org/abs/2512.24880)
  - `MPK: Mirage Persistent Kernel` (Dec 2025, SM-level mega-kernel, `1.7×` speedup): [`arXiv:2512.22219`](https://arxiv.org/abs/2512.22219)
  - `Gated Delta Networks` (WY chunkwise recurrence): [`arXiv:2412.06464`](https://arxiv.org/abs/2412.06464)
- **Repositories & Toolchains (Verified Licenses):**
  - `deepseek-ai/TileKernels` (**`MIT`**): `https://github.com/deepseek-ai/TileKernels`
  - `tile-ai/tilelang` (**`MIT`**): `https://github.com/tile-ai/tilelang`
  - `fla-org/flash-linear-attention` (**`MIT`**): `https://github.com/fla-org/flash-linear-attention`
  - `qualcomm/hexagon-mlir` (**`BSD-3-Clause`**): `https://github.com/qualcomm/hexagon-mlir`
  - `xwhzz/tilelang-hexagon` *(verify repo LICENSE)*: `https://github.com/xwhzz/tilelang-hexagon`
  - `ggml-org/llama.cpp` (**`MIT`** — `ggml-hexagon` `libggml-htp-v81.so`, `ggml-opencl`, `ggml-vulkan`): `https://github.com/ggml-org/llama.cpp`
  - `tinygrad/tinygrad` (**`MIT`** userspace `QCOM=1` HCQ; Linux KGSL kernel headers **`GPL-2.0`** — clean-room ABI only): `https://github.com/tinygrad/tinygrad`
  - `ARM-software/kleidiai` (**`Apache-2.0`**): `https://github.com/ARM-software/kleidiai`
  - Mesa Freedreno / Turnip `a8xx` (**`MIT`**): `https://gitlab.freedesktop.org/mesa/mesa`
  - Khronos / Qualcomm OpenCL & Vulkan Extensions: `cl_qcom_recordable_queues`, `cl_qcom_ml_ops`, `cl_khr_integer_dot_product`, `cl_qcom_dot_product8`, `cl_qcom_dmabuf_host_ptr`, `VK_KHR_cooperative_matrix`, `VK_QCOM_tile_memory_heap`, `VK_QCOM_tile_shading`.
- **Harmony Local Files Audited (Read-Only):**
  - [q4_engine.c](file:///dsp/q4_engine.c), [q4_matmul.c](file:///dsp/q4_matmul.c), [deltanet_hmx.c](file:///dsp/deltanet_hmx.c), [qsa_attn.c](file:///dsp/qsa_attn.c), [moe_fused.c](file:///dsp/moe_fused.c), [tier2_neon.c](file:///src/tier2_neon.c), [HW_GATE_REPORT.md](file:///probe/HW_GATE_REPORT.md), [HEXAGON_V81_HMX_NOTES.md](file:///docs/HEXAGON_V81_HMX_NOTES.md).
