# Apple Silicon, MLX, ANE, Metal 4 & AMX/SME Unified-Memory LLM Inference Survey (Through Dec 2026)

> **Target Architecture Context:** Harmony co-designed Hexagon v81 ASM + quantization engine (``) on Redmagic 11 Pro (`SM8850` / Snapdragon 8 Elite Gen 5).
> **Survey Date:** December 8, 2026
> **Scope:** Exhaustive live web research across **39 GitHub repositories**, **33 specific PRs/issues/commits**, **11 arXiv papers**, and Apple ML Research publications spanning M1–M5 Ultra silicon, `ml-explore/mlx`, `ml-explore/mlx-lm`, Metal 4 / NAX, ANE reverse-engineering, ARMv9 SME/SME2, SSD-to-UMA MoE streaming, and `ggml-org/llama.cpp` Metal backends.
> **Companion Docs:** Goes strictly deeper than the surface overview in [`HYPER_INFERENCE_RESEARCH_2026.md`](file:///docs/HYPER_INFERENCE_RESEARCH_2026.md) and anchors every transfer decision to real-silicon numbers from [`HW_GATE_REPORT.md`](file:///probe/HW_GATE_REPORT.md).

---

## Evidence Classification Legend

Every quantitative claim in this report carries an explicit provenance badge distinguishing verified measurements from vendor/community reports:

| Badge | Meaning |
| :--- | :--- |
| **`[VERIFIED-PAPER]`** | Peer-reviewed or arXiv technical preprint with documented methodology/testbed |
| **`[VERIFIED-REPO]`** | Directly confirmed GitHub repo, PR/issue number, commit hash, header path, or CI/release benchmark |
| **`[VENDOR-CLAIM]`** | Official Apple hardware specification or Apple ML Research blog headline |
| **`[COMMUNITY-BENCH]`** | Community reproduction/benchmark (e.g., `anemll-bench`, Reddit, independent blog) — treat as directional unless replicated |
| **`[DERIVED]`** | Roofline or bandwidth calculation derived from verified silicon numbers |

---

## Executive Summary: Top 7 Structural Takeaways for Harmony (`SM8850`)

1. **"Prefill, Not Decode" is a universal unified-memory theorem (`arXiv:2607.22785` FusionML).** Co-executing CPU+GPU on Apple Silicon yields **1.15×–1.38×** decoder-block prefill speedup (1.18×–1.25× TTFT on `Qwen2.5-7B`) *only* when lazy graph dependencies are broken with eager materialization boundaries (failing to do so collapses 1.38× into **0.66×**!). During memory-bound decode, co-execution fails flat due to shared LPDDR5X arbitration. This directly mirrors our measured SM8850 reality: solo `uDMA = 75.36 GB/s`, solo `CPU 6T = 72.98 GB/s`, concurrent `uDMA + CPU 6T = 70.19 GB/s` (**−6.9%** vs solo uDMA).
2. **M5 GPU Neural Accelerators (NAX) split Apple Silicon cleanly into prefill compute (`~3.5×–4.6×` TTFT) vs decode bandwidth (`+19%–27%`).** By embedding matrix engines inside every M5 GPU core (`Metal 4` `mpp::tensor_ops::matmul2d` + `cooperative_tensor`), Apple solved the GPU-side compute gap while leaving `M=1` decode pinned to LPDDR5X. Critically, **`Rigel` (`arXiv:2606.12765`)** proves Metal 4.1 FP8 `matmul2d` on pre-NAX M4 Max is *emulated* (**0.94×** FP16 speed), underscoring our user guardrail: never assume a vendor tensor API accelerates a narrow datatype without silicon microbenchmarking.
3. **Dual-path NPU rooflines (`arXiv:2611.19101`) explain why operator fusion beats standalone dispatches by >30× energy/byte.** On Apple's ANE (M1–M5), standalone activation dispatches crawl at **~24 GB/s** (**503 pJ/B**, ridge **424 FLOP/B**), whereas fused compiled weight-stream graphs hit **130–143 GB/s** (**~16.5 pJ/B**, ridge **71 FLOP/B**, amortizing the **~74 µs** dispatch floor across up to 128 fused ops). On Hexagon v81, keeping intermediate activations inside our **8 MiB VTCM** (analogous to ANE's **~24–32 MB SRAM** cliff measured by `maderix/ANE`) and fusing gate+up+SwiGLU inside one CDSP/FastRPC command eliminates round-trip DDR & RPC penalties.
4. **`gather_qmm_swiglu` (+7.9%–8.8% MoE decode) is NOT upstream MLX — and sorted `gather_qmm` lags dense matmul by 31%.** Upstream `ml-explore/mlx` provides `mx.gather_qmm`, which achieves only **~69%** of dense `quantized_matmul` throughput at ~43 rows/expert (`#4246`), and half the 4-bit bandwidth at `M=1` vs `M=4`. Fusing gate + up + SiLU + multiply into `gather_qmm_swiglu` (developed in **`Hmbown/ZMLX`**, MIT) gives **+7.9%** on `Qwen3-30B-A3B-4bit` (`106.6 → 115.0 tok/s`) and **+8.8%** on `GLM-4.7-Flash-4bit` (`76.8 → 83.5 tok/s`) on M4 Max. On Hexagon v81, fusing W4/W3 gate+up+SwiGLU in VTCM avoids double-loading the input activation vector and kills intermediate DDR writes.
5. **Hadamard-rotated low-bit weights + Distilled Weight Quantization (`DWQ`) dominate sub-4-bit quality without LUT gather overhead.** `ml-explore/mlx-lm` merged PR **`#1941`** (`prism_hadamard_qwen35`, 2-bit Qwen3.5, Sep 2026) and PR **`#2127`** (generic Hadamard-packed linears without model shims), paired with `mlx_lm.dwq` (teacher-student distillation tuning FP scales/biases). Meanwhile `arXiv:2508.08531` proves lower bit-width does *not* automatically run faster when dequant ALU overhead grows. For Hexagon v81, **offline FWHT/Hadamard rotation + LUT-free planar affine `W3_G64`/`W4_G64` + DWQ scale distillation** hits peak accuracy with zero `vgather` bottleneck.
6. **SSD-to-UMA MoE streaming relies on explicit `pread` + `F_NOCACHE` + persistent zero-copy buffers — NOT naive `mmap` — and beware license traps.** `danveloper/flash-moe` (`4.4 tok/s` on `Qwen3.5-397B-A17B`, 48 GB M3 Max) and `DeepInfer-Mac` (`arXiv:2610.36564`, `0.21–1.25 tok/s` on 750B-class MoE, 24 GB M4 Air) bypass OS page-cache thrashing with explicit parallel `pread` + temporal cross-token expert prefetch. For `Qwen4-35B-A3B`, **offloading the 20B Engram n-gram embedding table** via lazy/async NVMe reads (`llama.cpp` `#33626` `--lazy-mode on`) makes a 57B-total-parameter bundle fit comfortably in tight RAM. **CRITICAL LICENSE ALERT:** `danveloper/flash-moe`, `gorroai/flash-moe`, and `HallerPatrick/fla-mlx` have **no LICENSE file** (default all-rights-reserved); `basecompute/baseRT`'s engine binary is **proprietary**; `timoheimonen/macOS-memory-benchmark` is **GPL-3.0-or-later**.
7. **Block-diffusion speculation (`DFlash`/`DFlash2`) delivers 2.1×–3.6× lossless speedups on MLX (`bstnxbt/dflash-mlx`, Apache-2.0)** vs ~1.2×–1.4× for built-in autoregressive MTP (`--spec-type draft-mtp`). On SM8850, verifying `K=8` DFlash2 tokens increases arithmetic intensity `8×` (`4 → 32 FLOP/B` at W4) while still staying below Hexagon v81's compute ridge (`363.7 FLOP/B` for W16; `M ≈ 91` for W4).

---

## Architecture Comparison: Apple M4/M5 UMA vs. Qualcomm SM8850

```mermaid
flowchart LR
    subgraph APPLE["Apple M5 Max (UMA, up to 128 GiB LPDDR5X)"]
        A_RAM["LPDDR5X 512-bit - 614 GB/s Peak"]
        A_SLC["System Level Cache (SLC) - ~64+ MB Shared (Est.)"]
        A_GPU["40-Core GPU + Per-Core NAX - Metal 4 matmul2d / ~70 TFLOPS FP16 (Est.)"]
        A_ANE["16-Core ANE (~42 TOPS mktg) - 24-32 MB SRAM - 24 act / 130-143 wt GB/s"]
        A_CPU["18-Core CPU + SME2 - SVL=512b / ZA=4096B Cluster-Shared FMOPA"]
        A_SSD["Internal NVMe SSD - ~6+ GB/s seq - F_NOCACHE / pread / MTLIO"]
        A_SSD --> A_RAM
        A_RAM <--> A_SLC
        A_SLC <--> A_GPU
        A_SLC <--> A_ANE
        A_SLC <--> A_CPU
    end

    subgraph QCOM["Qualcomm SM8850 / Redmagic 11 Pro (Measured)"]
        Q_RAM["LPDDR5X Shared Pool - DSP VA Ceiling: 3.50 GiB"]
        Q_SLC["Shared NoC / SLC - uDMA srcbypass=1 - Concurrent Cap: 70.19 GB/s"]
        Q_NPU["Hexagon v81 CDSP + HMX - 27.41 TFLOPS FP16 - 8 MiB VTCM / 75.36 GB/s uDMA"]
        Q_GPU["Adreno 840v2 GPU - OpenCL 65.95 GB/s"]
        Q_CPU["Oryon Gen 3 CPU - 6T NEON 72.98 GB/s"]
        Q_UFS["UFS 4.1 Storage - 3.55 GB/s O_DIRECT"]
        Q_UFS --> Q_RAM
        Q_RAM <--> Q_SLC
        Q_SLC <--> Q_NPU
        Q_SLC <--> Q_GPU
        Q_SLC <--> Q_CPU
    end
```

### Silicon Specification & Roofline Matrix (Apple M3 Ultra / M4 / M5 vs. SM8850)

| SoC | Ship Date | Process / Pkg | CPU / Matrix Ext | GPU Cores / Matrix | NPU / ANE Peak | Peak UMA BW | Measured Solo / SLC | Max RAM | Status / Note |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M3 Ultra** | Mar 12, 2025 `[VENDOR-CLAIM]` | N3B + UltraFusion | 28–32C / AMX | 60–80C / `simdgroup_matrix` | 32C ANE (~120 GB/s `[COMMUNITY-BENCH]`) | **819 GB/s** `[VENDOR-CLAIM]` | 96 MB SLC (2×48 MB) | 512 GB | Paired w/ M4 Max Studio |
| **M4 (Base)** | May / Nov 2024 `[VENDOR-CLAIM]` | TSMC N3E | 10C / **SME + SME2** (SVL=512b) | 8–10C / `simdgroup_matrix` | 16C ANE (38 TOPS mktg; **~19 TFLOPS FP16** `[COMMUNITY-BENCH]`) | **120 GB/s** `[VENDOR-CLAIM]` | 32 MB SLC; ~100–115 GB/s GPU; 64 GB/s ANE | 32 GB | First commercial Arm SME |
| **M4 Pro** | Nov 2024 `[VENDOR-CLAIM]` | TSMC N3E | 12–14C / SME2 | 16–20C / `simdgroup_matrix` | 16C ANE (**126 GB/s** `[COMMUNITY-BENCH]`) | **273 GB/s** (256-bit LPDDR5X-8533) | ANE 46% bus util | 64 GB | Fixes M3 Pro 150 GB/s drop |
| **M4 Max** | Nov 2024 `[VENDOR-CLAIM]` | TSMC N3E | 14–16C / SME2 | 32C or 40C / `simdgroup_matrix` (FP8 emulated `[VERIFIED-PAPER]`) | 16C ANE (**119 GB/s** `[COMMUNITY-BENCH]`) | **410** (32C) / **546 GB/s** (40C, 512-bit) | ~64 MB SLC; ~480 GB/s STREAM Triad `[COMMUNITY-BENCH]` | 128 GB | **Lacks UltraFusion** |
| **M4 Ultra** | **NEVER SHIPPED** | — | — | — | — | — | — | — | **Skipped**; M4 Max has no UltraFusion bridge |
| **M5 (Base)** | Oct 2025 `[VENDOR-CLAIM]` | TSMC N3P | Up to 10C (4 super + 6 eff) / SME2 | 8–10C + **Per-Core NAX** | 16C ANE (42 TOPS mktg) | **153 GB/s** `[VENDOR-CLAIM]` | +27.5% BW vs M4 | 32 GB | Metal 4 NAX via macOS 26.2+ |
| **M5 Pro** | Mar 2026 `[VENDOR-CLAIM]` | N3P Fusion (dual-die) | Up to 18C (6 super + 12P) / SME2 | 16–20C + **Per-Core NAX** | 16C ANE (**130–143 GB/s** wt-stream `[VERIFIED-PAPER]`) | **307 GB/s** *(some tiers cited up to 460 GB/s — verify SKU)* | GPU GEMV 221 GB/s @ K>4096 `[VERIFIED-PAPER]` | 64 GB | `arXiv:2611.19101` validation |
| **M5 Max** | Mar 2026 `[VENDOR-CLAIM]` | N3P Fusion (dual-die) | 18C (6 super + 12P) / SME2 | 32C or 40C + **Per-Core NAX** (~70 TFLOPS FP16 `[COMMUNITY-BENCH]`) | 16C ANE | **460** (32C) / **614 GB/s** (40C) `[VENDOR-CLAIM]` | ~4× prefill AI compute vs M4 | 128 GB | Requires macOS 26.2+ for NAX |
| **M5 Ultra** | Sep 22, 2026 `[VENDOR-CLAIM]` | N3P + UltraFusion (dual Max) | Up to 36C (12 super + 24P) / SME2 | 64C or 80C + **Per-Core NAX** | 32C ANE (doubled) | **1,200–1,228 GB/s** (1.2 TB/s) `[VENDOR-CLAIM]` | 512 GB rolled out late Oct 2026 | 512 GB | Announced Aug 25, 2026 |
| **SM8850 (Harmony)** | Measured (`#25`/`#51`) | TSMC 3nm (mobile) | Oryon Gen 3 (`6T` = **72.98 GB/s** NEON) | Adreno 840v2 (**65.95 GB/s** OpenCL) | **Hexagon v81 HMX: 27.41 TFLOPS FP16** | **75.36 GB/s** uDMA (measured) | **8 MiB VTCM**; `uDMA+CPU 6T = 70.19 GB/s` | **3.50 GiB DSP VA** | Ridge: **363.7 FLOP/B** `[DERIVED]` |

> **Critical Roofline Comparison `[DERIVED]`:**
> - **Hexagon v81 compute/memory ridge:** `27,410 GFLOP/s ÷ 75.36 GB/s = 363.7 FLOP/byte`.
>   - FP16 weights (`2 B/wt`, `2 FLOP/wt/tok`): ridge at batch `M ≈ 364` tokens.
>   - **W4 weights (`0.5 B/wt`)**: arithmetic intensity `AI = 4 × M FLOP/B` → `K=1` decode is `4 FLOP/B` (**1.1%** of ridge), `K=8` DFlash2 verify is `32 FLOP/B` (**8.8%** of ridge), compute-bound crossover is **`M ≈ 91` tokens**!
>   - **W3 weights (`0.375 B/wt`)**: `AI = 5.33 × M FLOP/B` → compute-bound crossover at **`M ≈ 68` tokens**.
> - Compare against Apple M5 Pro (`arXiv:2611.19101` `[VERIFIED-PAPER]`): ANE fast weight-stream ridge is **71 FLOP/B**, ANE slow activation ridge is **424 FLOP/B**, and Apple GPU ridge is **134 FLOP/B**. Because SM8850 packs desktop-class **27.41 TFLOPS** HMX behind a mobile **75.36 GB/s** bus, its ridge (`363.7`) is **2.7× steeper** than M5 Pro's GPU — making **low-bit compression (`W3`/`W4`) and multi-token batch verification (`DFlash2 K=8`)** even *more* impactful on SM8850 than on M5 Max!

---

## 1. Deep Dive: `ml-explore/mlx` & `ml-explore/mlx-lm` (Metal 4, NAX, Quantization, Qwen4)

Both `https://github.com/ml-explore/mlx` and `https://github.com/ml-explore/mlx-lm` are distributed under the permissive **MIT License** `[VERIFIED-REPO]`.

### 1.1 M5 GPU Neural Accelerators (NAX) & Metal 4 Cooperative Tensors

#### Metal 4 / MSL 4.0–4.1 Programming Model
Introduced at WWDC 2025 and activated for M5 silicon in **macOS 26.2+** (`[VENDOR-CLAIM]` / `[VERIFIED-REPO]`), Metal 4 adds four primitives directly inside the GPU compute pipeline:
1. **First-class `tensor<...>` types (`MTLTensor` / `tensor_handle` / `tensor_inline`):** Multi-dimensional views carrying pointer, rank, extents, dtype, and strides.
2. **Metal Performance Primitives (`mpp::tensor_ops::matmul2d`):** Configured at compile time via `tensor_ops::matmul2d_descriptor(M, N, K)` (with `dynamic_extent` allowed on the inner contraction axis `K`). Replaces legacy `simdgroup_matrix` for M5+/A19+ Neural Accelerator dispatch.
3. **Register-backed `cooperative_tensor` fragments:** Note on naming — Apple's shipped MSL 4.0/4.1 API uses **`cooperative_tensor`** (distributed across SIMD-group or threadgroup registers), superseding legacy `simdgroup_matrix` (community discussions sometimes loosely refer to SIMD-group-scoped cooperative tensors as "simdgrouptensor"). Keeping accumulators in `cooperative_tensor` registers eliminates threadgroup/global memory round-trips for fused bias, scaling, and activation epilogues.
4. **`MTL4MachineLearningCommandEncoder`:** Runs Core ML compiled packages inline on the Metal GPU timeline alongside render/compute passes without CPU round-trips.

#### `ml-explore/mlx` Metal 4 / NAX Architecture & PR Trail

| Item | Type | Date / Version | Details & Kernel Paths | Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **`mlx#2693`** | Issue (Closed) | Oct 22, 2025 | *"Metal 4 / M5 support (Tensor APIs to program GPU Neural Accelerators)"* — `@awni` confirmed WIP | `[VERIFIED-REPO]` |
| **`mlx#2816`** | PR | Late 2025 / `v0.30.x` | Core Metal 4 / M5 GPU Neural Accelerator integration + runtime probe `mx.metal.is_nax_available()` | `[VERIFIED-REPO]` |
| **`steel/gemm/nax.h`** | Kernel Header | `v0.30+` | Hardware tensor-op wrappers (`gemm_nax.h`, `steel_gemm_splitk_nax.h`) for dense + split-K matmul | `[VERIFIED-REPO]` |
| **`steel/attn/nax.h`** | Kernel Header | `v0.30+` | NAX-accelerated tiled FlashAttention / SDPA headers bypassing threadgroup bottlenecks on long contexts | `[VERIFIED-REPO]` |
| **`quantized_nax.h`** | Kernel Header | Mid–Late 2025–2026 | NAX quantized GEMM & `gather_qmm_rhs_nax` paths for M5 prefill | `[VERIFIED-REPO]` |
| **`mlx#3887`** | Issue | 2026 | M5/NAX alignment bug when `K % 64 != 0` in `gather_qmm` | `[VERIFIED-REPO]` |
| **`mlx#4594`** | PR | 2026 | Aligned MSL address-space qualifiers for `cooperative_tensor` SDK compilation compatibility | `[VERIFIED-REPO]` |

#### Verified Apple M5 NAX Prefill vs. Decode Speedups (`mlx-lm`)
From Apple ML Research's *"Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU"* (`machinelearning.apple.com`, base M5 153 GB/s vs base M4 120 GB/s):

| Model | Precision | TTFT / Prefill Speedup (M5 vs M4) | Notes | Evidence |
| :--- | :--- | :--- | :--- | :--- |
| `Qwen3-1.7B` | BF16 | **~3.57×** | Compute-bound prefill routed to NAX | `[VENDOR-CLAIM]` / `[COMMUNITY-BENCH]` |
| `Qwen3-8B` | BF16 | **~3.62×** | Independent MLX branch reports **>570 tok/s** prompt processing | `[VENDOR-CLAIM]` / `[COMMUNITY-BENCH]` |
| `Qwen3-14B` | 4-bit affine | **~4.06×** | TTFT <10 s on long context loads | `[VENDOR-CLAIM]` / `[COMMUNITY-BENCH]` |
| `Qwen3-30B MoE` | 4-bit affine | **~3.52×** | TTFT <3 s on base M5 | `[VENDOR-CLAIM]` / `[COMMUNITY-BENCH]` |
| *Overall steady-state decode* | All above | **+19% to +27%** | Strictly tracks bandwidth ratio (`153 / 120 = 1.275×`) | `[VENDOR-CLAIM]` / `[VERIFIED-REPO]` |

#### Critical Independent Reverse-Engineering: `Rigel` & `BaseRT`
- **`Rigel` (`arXiv:2606.12765`, Jun 2026, Ramchand Kumaresan)** — *Reverse-Engineering the Metal 4.1 Tensor Compute Path on the Apple M4 Max GPU* `[VERIFIED-PAPER]`:
  - **FP8 (`E4M3`) is emulated on M4 Max:** Despite halving operand bytes vs FP16, `matmul2d(FP8)` sustains only **0.94×** the throughput of FP16 — strictly a memory-footprint/dynamic-range feature on pre-M5 GPUs.
  - **Execution target:** 3-signal triangulation (throughput ceiling, `simdgroup_matrix` parity, per-rail GPU power) proves M4 Max `matmul2d` runs on standard FP32 ALU / `simdgroup_matrix` shader cores — *zero* dedicated matrix unit and *zero* ANE offload.
  - **Accumulation precision:** Hostile cancellation probe (1 large + 127 tiny terms) yields exact `455.9375`, proving internal accumulation is **≥ FP32**.
  - **Opaque fragment layout recovery:** Reconstructed a unified **8×8 `cooperative_tensor` fragment** layout across threads. Using this layout for a hand-fused **GEMM + bias + GELU** epilogue beat decomposed Metal 4 by **+12.9%** at `1024³` and **+6.5%** at `2048³` (cache-resident).
- **`BaseRT` (`arXiv:2607.00501` & `arXiv:2607.19438`, Jul 2026; `https://github.com/basecompute/baseRT`)** `[VERIFIED-PAPER]` / `[VENDOR-CLAIM]`:
  - Framework-free native C++/Metal runtime with zero MLX/PyTorch/CoreML dependency and zero-allocation decode loops using custom `.base` format (`Q2`–`FP16`, AWQ).
  - **Reported M5 Pro speedups** (author-reported in `arXiv:2607.19438`, not independently audited at source level because engine binary is closed!):
    - Prefill: up to **6.4×** over `llama.cpp` and **3.9×** over MLX (widest margin on MoE models, where stock MLX `gather_qmm` loses efficiency).
    - Decode: up to **1.75×** over `llama.cpp` and **1.33×** over MLX.
  - **⚠️ LICENSE SPLIT:** CLI, Python/Node/Rust/Swift bindings, and `.base` format specs are **Apache-2.0**, **but the compiled inference engine binary is PROPRIETARY**.

---

### 1.2 Low-Bit Quantization Kernel Design in `ml-explore/mlx`

#### Kernel Dispatch Topology (`quantized.metal`, `quantized.h`, `fp_quantized.h`, `steel/`)

1. **Affine Fused Matrix-Vector (`qmv` / `qmv_fast`):**
   - Used for single-token / tiny-batch decode (`M = 1..8`). Maps output rows to independent threadgroups, dequantizing packed `uint32` words directly into registers on the fly (`w = scale * q + bias`).
   - **Small-$M$ weight-reuse cliff (`[VERIFIED-REPO]`):** In `ml-explore/mlx` issues tracking `qmv_fast` & `gather_qmm`, `M=1` 4-bit MoE decode achieves **~50% of `M=4` effective bandwidth** due to low threadgroup reuse and launch/scheduling overhead, and tiny `M` values trigger non-linear weight re-reads if tiles miss SLC/L2.
   - **All-negative group fix (`[VERIFIED-REPO]`):** MLX corrected affine scale/bias calculation edge cases where groups containing strictly negative weights erroneously clamped the lower bound to zero, inflating MSE.
2. **Sub-Byte `uint32` Packing & Non-Power-of-Two Bitwidths (2, 3, 4, 5, 6, 8-bit):**
   - Weights pack sequentially into 32-bit unsigned words (`uint32`) with separate FP16/BF16 `scales` and `biases` tensors.
   - Power-of-two bitwidths (`2, 4, 8`) extract with simple single-word shift+mask.
   - **Non-power-of-two bitwidths (`3, 5, 6`):** Cross `uint32` word boundaries (`gcd(bits, 32) = 1` for 3/5-bit → 3 words hold 32 × 3-bit weights, 5 words hold 32 × 5-bit weights; 3 words hold 16 × 6-bit weights). `quantized.h` uses specialized dual-word shift+mask extractors in `QuantizedBlockLoader`.
   - *Harmony contrast:* Unlike GPU SIMT scalar lanes, Hexagon HVX 1024-bit SIMD handles **planar bitplane layouts** (e.g., 2-bit base + 1-bit high plane for `W3_G64`) far faster than unaligned cross-word variable bit-extraction (`HW_GATE_REPORT.md §3.5`).
3. **Group Size Overhead Analysis (`32` vs `64` vs `128`) `[DERIVED]` + `[VERIFIED-REPO]`:**

   | Group Size | Affine Overhead (`FP16 scale + FP16 bias = 4 B`) | Effective bpw at W4 | Effective bpw at W3 | MXFP4 Overhead (`E8M0 1 B`) | Effective bpw (MXFP4) | MLX Kernel Behavior |
   | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
   | **32** | `1.000 bpw` | `5.00 bpw` | `4.00 bpw` | `0.250 bpw` | **`4.25 bpw`** | Noticeable Metal throughput penalty (extra scale/bias loads + loop freq) |
   | **64** | `0.500 bpw` | **`4.50 bpw`** | **`3.50 bpw`** | — | — | **MLX default sweet spot** (also Harmony `W4_G64`/`W3_G64` default!) |
   | **128** | `0.250 bpw` | `4.25 bpw` | `3.25 bpw` | — | — | Minimal memory footprint; higher outlier error without Hadamard/DWQ |

4. **Microscaling Floating-Point Formats & `qqmm` (`fp_quantized.h`):**
   - **PR `#2946` (`Metal/CPU nvfp4 and mxfp8`, MLX `v0.30.3+`, early 2026) `[VERIFIED-REPO]`:** Adds OCP **MXFP4** (`E2M1`, `group_size=32`, 8-bit `E8M0` power-of-two shared exponent), **MXFP8**, and **NVFP4** (`E2M1`, `group_size=16`, `E4M3` block scales + per-tensor global scale — MLX tracked signed vs unsigned `E4M3` block scale quirks). Companion `mlx-lm` PR **`#385`** enables `mxfp4` model loading (e.g., OpenAI `gpt-oss`).
   - **`qqmm` (Quantized-Quantized MatMul):** Computes with *both* quantized activations and quantized weights (`mxfp8`/`nvfp4`). PR **`#4796`** (Nov 2026) routes `qqmm` without global scales directly along the `quantized_matmul` path `[VERIFIED-REPO]`. MLX `v0.32.1+` further refined global scaling for `nvfp4` MoE layers.
5. **Grouped MoE Kernels: `gather_qmm` vs `gather_qmm_swiglu` vs `segmented_mm`:**
   - **`mx.gather_qmm` (upstream MLX, MIT):** Matrix-level gather + quantized matmul; backs `SwitchQuantizedLinear` in `mlx-lm`.
     - **Issue `#4246` `[VERIFIED-REPO]`:** With `sorted_indices=True` on large MoEs (~43 rows/expert for 384-expert top-8 prefill chunks), sorted `gather_qmm` attains only **~69%** of dense `quantized_matmul` throughput — explaining why `BaseRT` claims its biggest lead over MLX on MoE prefill.
     - **Issue `#4339` `[VERIFIED-REPO]`:** Cross-platform note — on NVIDIA GB10 CUDA, `gather_qmm` lagged equal-FLOPs `quantized_matmul` by ~24× prior to tuning.
     - **Bug fixes:** PR **`#3922`** (sorted indices row overflow), Issue **`#4055`** (non-contiguous row slice with `sorted_indices=True`), Issue **`#3887`** (`K % 64 != 0` alignment on M5/NAX).
   - **`segmented_mm` (upstream MLX, commit `6ca8622`):** Alternative contiguous segment GEMM for pre-sorted MoE tokens.
   - **`gather_qmm_swiglu` — NOT upstream MLX! (`Hmbown/ZMLX`, MIT) `[VERIFIED-REPO]`:**
     - Lives as an optional C++/Metal local patch (`mlx_local/python`) in **ZMLX** (`https://github.com/Hmbown/ZMLX`), a Triton-style fused Metal kernel incubator. Stock `pip install mlx` safely skips it.
     - Fuses **4 dispatches → 1** per expert step: (1) gate `gather_qmm`, (2) up `gather_qmm`, (3) `SiLU`, (4) elementwise `gate * up`.
     - **Measured M4 Max (36 GB, greedy, token-identical outputs) `[VERIFIED-REPO]`:**
       - `GLM-4.7-Flash-4bit` (15-config stress suite avg): `76.8 → 83.5 tok/s` (**+8.8%**).
       - `Qwen3-30B-A3B-Instruct-2507-4bit`: `106.6 → 115.0 tok/s` (**+7.9%**).
6. **LUT / Non-Uniform / Residual vs. Affine Dequant-in-Register:**
   - **MLX core bias:** Prefers **affine dequant-in-register** (no shared-memory LUT gather latency on Apple GPUs) plus compact `E2M1` microscaling decode (`fp_quantized.h`).
   - **Dual-weight residual request (`mlx#3357`) `[VERIFIED-REPO]`:** Tracks fused dual-weight quantized matmuls (e.g., 3-bit base + 2-bit residual for AQLM/VPTQ/nested bitplane refinement) — directly analogous to progressive `HOBBIT`/`Diamond` bitplane loading!
   - **Dequantization overhead warning (`arXiv:2508.08531`, Benazir & Lin, Aug 2025) `[VERIFIED-PAPER]`:** Across 5 testbeds (`M2 Ultra`, `M2 Max`, `M4 Pro`, 1×/multi-GPU `RTX A6000`), 5 scales (`8B`–`405B`), and **14 quantization formats**, lower bit-width does **not** universally yield faster inference on Apple Silicon because complex non-uniform/LUT/sub-byte dequantization burns ALU cycles that erase bandwidth savings.

---

### 1.3 Calibration & Rotation Quantization Pipelines in `ml-explore/mlx-lm`

| Method | Exact Name & Clarification | Repo / PR / Date | Mechanism | Cost vs. Quality | Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`DWQ`** | **Distilled Weight Quantization** *(often misnamed "Dynamic Weight Quantization"!)* | `mlx_lm.dwq` (`ml-explore/mlx-lm`, MIT) | Teacher (BF16/FP16) → Student (2/3/4-bit) calibration distillation; fine-tunes unquantized **scales & biases** so quantized layer outputs match teacher | High offline compute (requires `mlx-lm[train]`), major quality recovery at 2–4 bit, **0 runtime overhead** | `[VERIFIED-REPO]` |
| **`AWQ` / `GPTQ`** | Activation-aware Weight Quant / Hessian PTQ | `mlx-lm` PR **`#730`** (`@ericcurtin`) | `--q-method awq` / weight transformation utilities; per-channel salience scaling (AWQ) or second-order error compensation (GPTQ) | Moderate offline cost, **0 runtime overhead** (folded into scales/weights) | `[VERIFIED-REPO]` |
| **Hadamard Rotation (`Prism`)** | Hadamard-rotated 2-bit quantization (`prism_hadamard_qwen35`) | `mlx-lm` PR **`#1941`** (merged Sep 2026, shipped **`v0.32.0`** Oct 15, 2026) | Applies Fast Walsh-Hadamard Transform (`FWHT`) orthogonal rotation to suppress activation/weight outliers prior to 2-bit quantization | Tiny online FWHT activation rotation (`O(d log d)` add/sub); makes 2-bit MoE usable | `[VERIFIED-REPO]` |
| **Generic Hadamard Linears** | Model-agnostic Hadamard-packed linear loader | `mlx-lm` PR **`#2127`** (late 2026) | Loads generic Hadamard-packed linear layers directly without model-specific wrapper shims | Clean architectural pattern for weight pack specs | `[VERIFIED-REPO]` |
| **`SpinQuant` / `TurboQuant`** | Learned orthogonal rotation / data-oblivious KV rotation | `mlx-lm` Issue **`#1060`**, Discussion **`#1064`** | Explores rotating KV caches (drawing on *SpinQuant* / Google *TurboQuant* & *PolarQuant*) to reach ≤3-bit KV | Research/discussion stage in upstream `mlx-lm` | `[VERIFIED-REPO]` |
| **Mixed-Bit & `oQ4e`/`oQ8e`** | Per-layer dynamic bitwidth recipes | `mlx-lm` (`mixed_2_6`, `mixed_3_4`, `mixed_3_6`) & `oMLX` (`oQ4e`, `oQ8e`) | Keeps attention/router/embeddings/shared experts at 6–8 bit, routed experts at 2–4 bit using `--quant-predicate` / imatrix calibration | Standard recipe for `Qwen4-35B-A3B` & `Qwen3.5` | `[VERIFIED-REPO]` |

---

### 1.4 Qwen4 (`Qwen4-35B-A3B`), Gated DeltaNet, KV Caching & Speculative Decoding in MLX

#### `Qwen4-35B-A3B` Architecture & Upstream `mlx-lm` Support
Per HuggingFace model releases and upstream PRs (`[VERIFIED-REPO]`):
- **Parameter layout:** `35B` MoE backbone (**~3B active/token**), plus a **`20B` Engram n-gram embedding table** (`per_layer_token_embd` — offloaded to SSD via `mmap` / lazy loading), plus a **`2B` Multi-Token Prediction (MTP)** head, native **1M token context**.
- **Hybrid blocks:** **3:1 hybrid** alternating **Gated DeltaNet (GDN)** linear-attention layers with **Qwen Sparse Attention (QSA)** full-attention layers, **Hyper-Connections** / gated residuals, and sparse MoE FFN.
- **`ml-explore/mlx-lm` PRs (early Dec 2026):**
  - **PR `#2140`** (*"Add Qwen4 MoE"*, head commit `7b35ab57159442082a64f0a8282ea61b4940cd17`, active Dec 3–4, 2026): Text-only `qwen4_moe` architecture.
  - **PR `#2141`** (*"Add image input to Qwen4 MoE"*): Vision-language multimodal inputs.
- **Measured/Reported Apple Silicon `Qwen4-35B-A3B` Throughput `[COMMUNITY-BENCH]`:**
  - *Note: Community numbers span mixed quants (`oQ4e`, 4/5/6-bit MLX, `Q8_0` GGUF) and runtimes (`mlx-lm`, `oMLX`, `llama.cpp`, `superfluid`):*
  - **Mac Studio M5 Ultra (96/256 GB, 1.2 TB/s):** **220–280+ tok/s** decode.
  - **MacBook Pro M5 Max / M4 Max (128 GB, 546–614 GB/s):** **130–160+ tok/s** decode; adding MTP (`--spec-type draft-mtp`) yields **~1.2×–1.4×** additional speedup.
  - **48–64 GB MacBook Pro (4-bit quantized):** **~90–130+ tok/s** decode with Engram n-gram table lazily paged from NVMe.

#### Gated DeltaNet (GDN) Metal Kernels
- Naive Python/MLX sequential recurrence loops stall prefill and training.
- Custom shaders built via **`mx.fast.metal_kernel`** and community repo **`HallerPatrick/fla-mlx`** (`https://github.com/HallerPatrick/fla-mlx`, **⚠️ NO LICENSE FILE**) implement:
  - **Fused autoregressive recurrence (`M=1`):** Keeps per-head state matrix ($D_k \times D_v$, e.g. `128×128`) in registers/threadgroup memory with scalar data-dependent decay gate & delta-rule erase/write.
  - **Chunked parallel scan / WY-representation prefill:** Packs `D_k = 128` scalar-gate blocks to cast intra-chunk work into matrix multiplications (which ride M5 NAX!).
  - Backward-pass (VJP) custom kernels exist in forks to prevent fine-tuning from falling back to Python loops.

#### Prefix Caching & KV Quantization
- **`QuantizedKVCache` (`kv_bits`, `--kv-group-size`, `--quantized-kv-start`):** Quantizes KV in-place to 4-bit or 8-bit during generation.
- **`RotatingKVCache`:** Sliding-window capping; issues **`#1573`** and **`#1583`** add `to_quantized()` support (`RotatingQuantizedKVCache` + batch-merged variants).
- **Hybrid state snapshots (`ArraysCache`):** Because GDN layers hold constant-size recurrent state rather than growing KV lists, prefix caching requires checkpointing GDN recurrent state matrices at block boundaries alongside paged QSA KV blocks.

#### Speculative Decoding: MTP vs. `DFlash` / `DFlash2` Block-Diffusion in MLX
- **Built-in MTP (2B head):** Autoregressive multi-token draft head (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`); yields **~1.2×–1.4×** decode speedup on M4/M5 Max `[COMMUNITY-BENCH]`.
- **`DFlash` / `DFlash2` (`z-lab/dflash`, MIT; `bstnxbt/dflash-mlx`, Apache-2.0):** Lightweight (~1B) **block-diffusion** draft model tapping intermediate target hidden states to emit **7–16 draft tokens in parallel** in a single step, verified losslessly by one target forward pass `[VERIFIED-REPO]`.
  - **Representative MLX benchmarks (`[COMMUNITY-BENCH]` — hardware M3/M5 Max, 4/8-bit, code/math higher acceptance than prose):**
    - `Qwen3.5-4B`: up to **~188–189 tok/s** (**~3.5×** speedup).
    - `Qwen3.5-9B` / `Qwen3-8B`: ~88%–89%+ acceptance, **~113–140+ tok/s** (**~3.6×** speedup).
    - `Qwen3.5-27B` / `Qwen3.8-27B` (4-bit): `~19–30 → ~57–70+ tok/s` (**2.1×–2.4×** speedup).

#### Production MLX Serving Engines (2026 Ecosystem)

| Engine / Repo | URL | License | Language | Core Differentiator | Notable Metric |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`vllm-mlx`** | `waybarrios/vllm-mlx` | **Apache-2.0** | Python/MLX | Continuous batching, trie & multimodal content-based prefix caching, paged KV, `--ssd-cache-dir` spill, OpenAI+Anthropic APIs | Multi-request aggregate **400+ tok/s** reported (`docs/benchmarks/llm.md`) `[COMMUNITY-BENCH]` |
| **`oMLX`** | `jundot/omlx` | **Apache-2.0** | Python/Swift/MLX | Hot-RAM + cold-SSD block-paged KV prefix cache for coding agents; macOS menu bar + `/admin` bench; `oQ4e`/`oQ8e` quants | Cuts agent context-shift TTFT from **30–90 s → 1–3 s** `[COMMUNITY-BENCH]` |
| **`mlxcel`** | `lablup/mlxcel` | **Apache-2.0** | **Rust** + MLX C++ | Eliminates Python interpreter from request hot path; supports MLX + CUDA + ROCm | Matches/exceeds `mlx-lm` with lower dispatch jitter `[COMMUNITY-BENCH]` |
| **`superfluid`** | `basecompute/superfluid` | **Apache-2.0** | C++/Go/TS | Single-node & distributed local server over MLX + `llama.cpp` backends | Used in 220–280+ tok/s Qwen4 M5 Ultra runs `[COMMUNITY-BENCH]` |
| **`mlx-engine`** | `lmstudio-ai/mlx-engine` | **MIT** *(Outlines: Apache-2.0)* | Python/MLX | Powers LM Studio's Apple Silicon MLX backend (`lmstudio-community` checkpoints) | Speculative draft & structured output `[VERIFIED-REPO]` |
| **`mlx-swift-lm`** | `ml-explore/mlx-swift-lm` | **MIT** | Swift/Metal | Official Apple MLX Swift bindings for iOS/iPadOS/macOS app embedding | Mobile KV + wired-memory aware `[VERIFIED-REPO]` |

---

## 2. Apple Neural Engine (ANE) + GPU (Metal) + CPU (AMX/SME) Heterogeneous Split

### 2.1 Public & Reverse-Engineered ANE Projects

Apple's ANE is a fixed-function spatial matrix accelerator (`A11–A19`, `M1–M5`). Publicly it is locked behind **Core ML** (`apple/coremltools`, **BSD-3-Clause**), which acts as a black-box compiler imposing rigid static tensor shapes and disallowing dynamic on-device training. In 2026, a wave of reverse-engineering uncovered the exact hardware stack below Core ML:

- **Private Software Stack (`arXiv:2606.22283`, Bryngelson, Jun 2026 `[VERIFIED-PAPER]`):**
  - Decodes **28 compiler targets** across `A11–A18` and `M1–M5` via static decompilation of private frameworks.
  - Layers bypassed from an ordinary unentitled user process: `CoreML` → `Espresso` runtime → private Objective-C `AppleNeuralEngine.framework` (`_ANEClient`, `_ANEInMemoryModel`, `_ANECompiler`) → `IOKit` driver (`AppleH11ANEInterface`) → unencrypted firmware protocol.
  - **Zero-copy tensor transport:** Backed by **`IOSurface`**, allowing activations and dynamic weight buffers to be shared between CPU, Metal GPU, and ANE without copying physical pages.
  - **Reference Tensor Layout (`apple/ml-ane-transformers`, MIT):** Channels-first 4D **`(B, C, 1, S)`** (mapping linear projections to `1×1` convolutions aligned to ANE spatial/channel DMA bursts, plus split-head einsum to minimize SRAM reloads).
  - **Caveat:** Undocumented, OS-version-fragile, rejected by iOS App Store review.

#### ANE Ecosystem Matrix

| Project / Paper | Repo / ID | License | Access Path | Key Engineering Innovation | Verified Measured Numbers |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`maderix/ANE`** | `maderix/ANE` | **MIT** | Private `_ANEClient` / `_ANEInMemoryModel` + `IOSurface` | Direct forward+backward Transformer training on ANE (110M model) without CoreML/Metal | **Debunked M4 "38 TOPS" → ~19 TFLOPS FP16** (INT8 weights dequantized to FP16 pre-MAC); **~24–32 MB SRAM cliff** (96 MB spills to DRAM); **~119 compiles/process FD leak** requiring `exec()` restart `[VERIFIED-REPO]` |
| **`Orion`** | `mechramc/Orion` / `arXiv:2603.06728` | **MIT** | Private `_ANEClient` / `_ANECompiler` + custom **MIL compiler** | **Delta compilation:** unloads program, patches weight blobs on disk, reloads skipping `ANECCompile()`; **LoRA-as-Input** via `IOSurface` (hot-swap adapters w/o recompile) | Recompile latency **~4,200 ms → <500 ms** (~8.4× cut); **170+ tok/s** GPT-2 124M on M4 Max ANE; 1,000-step TinyStories 110M training w/o NaN `[VERIFIED-PAPER]` |
| **`autoresearch-ANE`** | `ncdrone/autoresearch-ANE` | **MIT** | Private Obj-C ANE API | Dynamic weight-input pipelines avoiding per-step kernel recompilation | Builds on `maderix/ANE` dynamic-weight layout `[VERIFIED-REPO]` |
| **`ane-infer`** | `thebasedcapital/ane-infer` | **MIT** | Rust + Obj-C + Metal + `_ANEClient` | Hybrid **ANE + GPU + CPU** engine compiling group-scaled ternary/VQ weights into fused ANE mega-kernels | **~32 tok/s** hybrid decode reported on Qwen `[COMMUNITY-BENCH]` |
| **`ANEMLL`** | `Anemll/Anemll` | **MIT** | Public **Core ML** (`.mlpackage`/`.mlmodelc`) | Chunked & monolithic exports, **LUT4/LUT6** palettization, **stateful KV cache**, embedded argmax; Qwen2.5/Qwen3/Llama3.x; `anemll-forge` targeting M5/M6 | Fits iOS ~1 GB memory constraints; chunked prefill `[VERIFIED-REPO]` |
| **`ANEMLL-Bench`** | `Anemll/anemll-bench` | **MIT** | Public Core ML (`anemll-bench`) | Multi-cluster ANE bandwidth probe (`M1–M6`) | Full M1–M4 GB/s table below `[COMMUNITY-BENCH]` |
| **`coremltools`** | `apple/coremltools` | **BSD-3-Clause** | Public Core ML | Multi-function `.mlpackage` sharing weights across fixed-shape prefill & decode functions; LUT4/6/8 palettization; block-wise INT4; `MLTensor` | Official iOS/macOS App-Store-safe path `[VERIFIED-REPO]` |
| **`ExecuTorch`** | `pytorch/executorch` | **BSD-style** | `CoreMLPartitioner` (`ComputeUnit.ALL`) | Automatic op-level delegation ANE → GPU → CPU; note **MPS LLM backend deprecated** in favor of CoreML/native Metal | Black-box graph split; poor manual layer-split control `[VERIFIED-REPO]` |
| **`measure_ane_capacity`** | `freedomtan/measure_ane_capacity` | **BSD-3-Clause** | MPSGraph + CoreML + SwiftUI | Profiles **live ANE PMU counters** (compute cycles, memory stalls, DMA traffic, ALU saturation) | Research/telemetry diagnostic tool `[VERIFIED-REPO]` |

---

### 2.2 Dual-Path ANE Rooflines & Measured Bandwidth Contention (ANE vs. GPU vs. CPU)

#### A. Measured `anemll-bench` ANE Solo Bandwidth Across M1–M4 (`[COMMUNITY-BENCH]`)
Unlike GPU memory bandwidth (which scales linearly with 128/256/512/1024-bit bus width), Apple's ANE fabric port stayed structurally pinned at **~55–64 GB/s** across M1–M3 before doubling to **~119–126 GB/s** on M3 Ultra (dual cluster) and M4 Pro/Max:

| Chip | ANE Measured BW (GB/s) | Total UMA BW (GB/s) | ANE Share of Bus |
| :--- | :---: | :---: | :---: |
| **M1** | 61 | 68 | **89%** |
| **M1 Pro / M1 Ultra** | 55 / 55 *(single cluster)* | 200 / 800 | 27% / 7% |
| **M2 / M2 Pro / M2 Max / M2 Ultra** | 60 / 62 / 62 / 62 | 100 / 200 / 400 / 800 | 60% / 31% / 16% / 8% |
| **M3** | 63 | 100 | 63% |
| **M3 Ultra** | **120** *(dual cluster)* | 819 | 15% |
| **M4** | 64 | 120 | 53% |
| **M4 Pro** | **126** | 273 | 46% |
| **M4 Max** | **119** | 546 | 22% |

#### B. Dual-Path ANE Roofline & Energy Accounting (`arXiv:2611.19101`, Bryngelson, Nov 2026, ACM TACO `[VERIFIED-PAPER]`)
Single-bandwidth roofline models mispredict ANE GEMV by up to **466%** because the ANE exposes **two physically distinct memory paths**:

| Engine / Path | Effective BW Ceiling | Roofline Ridge Point | Energy per Byte | Dispatch Floor / Notes |
| :--- | :---: | :---: | :---: | :--- |
| **ANE — Slow Activation Path** *(standalone op)* | **~24 GB/s** *(drops to ~14 GB/s)* | **~424 FLOP/byte** | **503 pJ/B** | Energy crossover vs GPU pushed to `AI★ ≈ 933` |
| **ANE — Fast Weight-Stream Path** *(fused compiled graph)* | **130–143 GB/s** *(M5 Pro)* | **~71 FLOP/byte** | **~16.5 pJ/B** *(30.5× lower!)* | GEMV achieves **78%** of weight-path roof; **~74 µs** dispatch floor covers 1 to 128 fused ops |
| **Apple GPU (M5 Pro)** | **221 GB/s** *(GEMV @ K>4096)* | **~134 FLOP/byte** | **36.3 pJ/B** | Single streaming byte tier; lower energy than standalone ANE ops |

- **M5 Pro `M=1` Decode GEMV Crossover `[VERIFIED-PAPER]`:**
  - `K ≤ 2048`: ANE **76 GB/s** beats GPU **32 GB/s** (dispatch-floor amortization).
  - `K = 4096`: ANE reaches **113.5 GB/s**, plateaus at **130–143 GB/s**.
  - `K > 4096`: GPU pulls far ahead at **221 GB/s** (and scales to ~480–550+ GB/s on M4/M5 Max, >1,000 GB/s on M5 Ultra).
- **Non-linear GEMM compute peak:** On M1 ANE (`arXiv:2606.22283`), direct compute is **~12 FP16 TFLOPS** (ridge `~141 FLOP/B`, `0.37 pJ/FLOP`, `~0.23 ms` dispatch floor, `2 MB` small working-set threshold). On larger matrices beyond `N = 2048`, ANE single-operand GEMM throughput *declines* rather than plateaus due to SRAM spilling.

#### C. Concurrent Multi-Engine Contention & Partitioning (`FusionML`, `arXiv:2607.22785` `[VERIFIED-PAPER]`)

| Workload Split | Phase | Measured Outcome | Root Cause |
| :--- | :--- | :--- | :--- |
| **CPU + GPU row-split matmul (lazy MLX graph)** | Prefill | **0.66×** *(34% SLOWER!)* | MLX lazy scheduler **serializes** cross-stream ops when CPU consumes an unmaterialized GPU tensor |
| **CPU + GPU row-split matmul (eager materialization)** | Prefill | **1.34×–1.38×** single-op; **1.15×–1.38×** 32-block | Explicit `mx.eval()` boundary breaks lazy serialization and unlocks parallel CPU SME + GPU compute |
| **End-to-end `Qwen2.5-7B` TTFT (`mlx-lm`)** | Prefill | **1.18×–1.25× faster** (token-identical) | Compute-bound regime absorbs modest sync barrier |
| **CPU + GPU co-execution** | **Decode (`M=1`)** | **≤1.0× (No win / regression)** | Both saturate the same LPDDR5X channels (`CPU_BW + GPU_BW ≤ Peak_BW`); SLC thrashing + barrier cost |
| **CPU + GPU co-execution (precision-matched)** | Training | **0.86×–0.97×** *(regression)* | Backward-pass gradient sync & memory traffic outweigh added FLOPs |
| **Fine-grained layer-level ANE + GPU split** | Per-layer | **Not viable** | ANE dispatch floor (`74 µs–230 µs`) dominates fine-grained splits; viable only at coarse stage/chunk granularity (e.g., disaggregated prefill on ANE/GPU or background vision/audio encoder on ANE, since ANE uses only 15%–22% of Max/Ultra bus!) |

- **System-Level Cache (SLC) Scaling (`[COMMUNITY-BENCH]` via `dougallj`, Locuza, Chips & Cheese):**
  - M1 / M2 / M3: **24 MB** (Base) → **48 MB** (Max) → **96 MB** (Ultra).
  - M4: **32 MB** (Base) → **~64 MB** (Max).
  - M5: Scales proportionally across dual-die Fusion (Pro/Max) and UltraFusion (Ultra); exact MB unpublished.
  - When CPU and GPU stream disjoint buffers exceeding SLC capacity, SLC displacement spikes DRAM queue latency; solo GPU hits **85%–92%** of theoretical pin bandwidth (e.g., ~480 / 546 GB/s = **87.9%** STREAM Triad on M4 Max).
- **Direct SM8850 Comparison:** On SM8850, solo `Hexagon uDMA = 75.36 GB/s`, solo `Oryon 6T = 72.98 GB/s`, solo `Adreno 840v2 = 65.95 GB/s`, and concurrent `uDMA (srcbypass=1) + CPU 6T = 70.19 GB/s` (**93.1%** of solo uDMA — **−6.9%** loss). Unlike M4 Max (where ANE consumes only 22% of the bus and leaves 78% for GPU), **SM8850's NPU (`75.36 GB/s`) alone saturates ~100% of the mobile LPDDR5X bus!** Therefore, on SM8850, concurrent CPU+NPU streaming *always* reduces per-engine bandwidth; Harmony uses `uDMA srcbypass=1` to protect CPU/SLC state from streaming weight eviction, and only invokes CPU/GPU during decode for **Tier-2 RAM capacity overflow** beyond the `3.50 GiB` DSP VA wall (or during compute-bound prefill `M > 91`).

---

### 2.3 CPU Matrix Engines: AMX → ARMv9 SME / SME2 & `llama.cpp` KleidiAI

- **Legacy AMX (M1–M3):** Undocumented proprietary matrix coprocessor reverse-engineered by **`corsix/amx`** (MIT) and `dougallj` (`aarch64_amx.py`). Officially accessible only via closed Apple **`Accelerate`** (`vDSP_mmul`, `BLAS`, `libBNNS`, `BNNSGraph`, `libLAPACK`).
- **Standardized ARMv9.2/9.4-A SME & SME2 (M4–M5) — `Hello SME!` (`arXiv:2409.18779`, Remke & Breuer, FSU Jena, Sep 2024 `[VERIFIED-PAPER]`):**
  - **Streaming Vector Length (`SVL`):** **512 bits** (64 bytes).
  - **`ZA` Tile Register:** `64 × 64 = 4,096 bytes` 2D outer-product accumulator array (`SMSTART` / `SMSTOP`).
  - **`FMOPA` Throughput:** Single FP32 `FMOPA` executes `16 × 16 × 2 = 512 FLOPs/cycle`. Measured peak exceeds **2.0–2.3+ FP32 TFLOPS** on the P-core SME unit `[VERIFIED-PAPER]`. Supports FP32, FP64, FP16, BF16, `I8I32`, `I16I32`.
  - **Cluster-Shared Topology (CRITICAL!):** SME units are **shared per CPU cluster**, *not* per core (one large SME unit for the P-core cluster, one smaller unit for E-cores).
- **`llama.cpp` KleidiAI Integration (`ARM-software/kleidiai`, Apache-2.0):**
  - **PR `#11390` `[VERIFIED-REPO]`:** Integrates KleidiAI SME/SME2/I8MM/DotProd microkernels (`-DGGML_CPU_KLEIDIAI=ON`).
  - **Prefill (`pp512`/`pp2048`):** **+30% to >2×** speedup vs NEON on CPU-only execution.
  - **Decode (`tg128`):** Flat — pinned by LPDDR5X bandwidth.
  - **⚠️ Cluster-Sharing & Silent Fallback Trap (`llama.cpp` Issue `#26547` `[VERIFIED-REPO]`):**
    - Because Apple's SME unit is shared across the P-core cluster, KleidiAI SME2 performance saturates at **1–2 threads** and flatlines beyond 2 threads!
    - `ggml-cpu/kleidiai/kleidiai.cpp` contains hardcoded brand-string-keyed thread caps (`detect_num_smcus()`). If `threads > cap` and `ne11 < 128` (single-token decode), it **silently falls back to NEON/DotProd** while the startup banner still prints `"SME2"`.
  - *Harmony relevance:* Always verify Oryon Gen 3 ARM SME dispatch counts & thread scaling explicitly (per `HW_GATE_REPORT.md §3.6`) — never trust startup banners without hardware microbenchmark verification!

---

## 3. SSD-to-Unified-Memory MoE Offloading, Distributed RDMA & `llama.cpp` Metal PRs

### 3.1 Foundational & 2026 Apple Silicon Flash/SSD Streaming Projects

#### `LLM in a Flash` (Apple, `arXiv:2312.11514`, Dec 2023 `[VERIFIED-PAPER]`)
- **Problem:** NVMe flash delivers >6 GiB/s *sequentially* but collapses on tiny random 4 KB reads.
- **Two Core Primitives:**
  1. **Windowing:** Tracks recently active FFN neurons across a sliding token window to amortize flash fetches via temporal activation locality.
  2. **Row-Column Bundling:** Co-locates an expert/neuron's up-projection row and down-projection column contiguously on disk, converting scattered small reads into single large sequential reads that saturate flash controller queues.
- **Reported Result:** Runs models **up to 2× DRAM capacity** with **4×–5× CPU** and **20×–25× GPU** speedup over naive demand-paged loading.

#### 2026 SSD-to-UMA MoE Streaming Engines (macOS / iOS)

| Project | GitHub Repo | License | Stack / I/O Mechanism | Model & Hardware | Measured Decode (`tok/s`) | License Caution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`flash-moe` (orig)** | `danveloper/flash-moe` | **⚠️ NONE (All Rights Reserved)** | Pure C + Metal; parallel `pread()` + OS page cache | `Qwen3.5-397B-A17B` (4-bit) on M3 Max 48 GB | **~4.4 tok/s** `[COMMUNITY-BENCH]` | **DO NOT COPY CODE** (no `LICENSE` file; open issue) |
| **`flash-moe` (gorroai)** | `gorroai/flash-moe` | **⚠️ NONE** | C + Metal; `F_NOCACHE`, `--cache-io-split` fanout, temporal cross-token expert prediction | Qwen MoE on M5 Max | **>20 tok/s** (M5 Max tuned) `[COMMUNITY-BENCH]` | **DO NOT COPY CODE** (inherits unlicensed base) |
| **`flash-moe` (tayoun)** | `tayoun/flash-moe` | **MIT** *(check provenance!)* | Pure C + Metal; parallel `pread()` + zero-copy Metal buffers | Qwen `35B-A3B` on M4 Mac mini | **~11.5 tok/s** `[COMMUNITY-BENCH]` | **Verify clean-room vs `danveloper` fork before reusing code** |
| **`DeepInfer-Mac`** | `haoruilee/DeepInfer-Mac` (`arXiv:2610.36564`) | **Apache-2.0** | Direct SSD-to-GPU buffer routing + next-layer prefetch | **750B-class `DeepSeek-V4.1-Flash`** on **24 GB M4 MacBook Air** | **0.21–0.72 tok/s** (paper); up to **1.25 tok/s** (later repo milestone) `[VERIFIED-PAPER]` | Clean Apache-2.0 (model MIT) |
| **`mlx-flash`** | `matt-k-wong/mlx-flash` | **MIT** | MLX execution interception proxy + predictive async IO prefetch | Memory-constrained base Macs | — | Clean MIT |
| **`SwiftLM`** | `SharpAI/SwiftLM` | **MIT** | Native Swift + Metal; persistent reusable `MTLBuffer` expert pool | macOS & iOS oversized MoE | — | Clean MIT |
| **`ssd-llm`** | `quantumnic/ssd-llm` | **MIT** | Layer streaming + hot-layer caching + adaptive pinning | 70B+ dense LLMs | — | Clean MIT |
| **`mlx-moe-offload`** | `huckiyang/mlx-moe-offload` | **MIT** | Repacks stacked MoE tensors into per-expert SSD stores + LRU RAM cache | Large MoE on MLX | — | Clean MIT |
| **`MoEShift`** | `davide-troiani/moeshift` | **MIT** | OpenAI-compatible server w/ SSD MoE streaming leaving desktop RAM free | Qwen4 / MoE checkpoints | — | Clean MIT |
| **`AirLLM`** | `lyogavin/airllm` | **Apache-2.0** | Python layer-by-layer load→compute→drop over MLX/MPS | 70B dense (100% disk read/tok) | **~2.5–3+ min/tok** (≪0.01 tok/s) `[COMMUNITY-BENCH]` | Dense layer streaming is unusable for interactive decode |

### 3.2 macOS/iOS Storage I/O & Wired Memory Primitives (Mapped to Linux/Android `SM8850`)

| macOS / iOS Mechanism | What It Does | Pitfall / Best Practice | Exact Android / Linux `SM8850` Equivalent |
| :--- | :--- | :--- | :--- |
| **`mmap` (demand paging)** | Maps weights lazily into VA space | Layout-blind page faults thrash OS page cache on sparse MoE routing (`~3–10×` worse latency tail) | `mmap` — avoid for cold MoE experts; use only for read-once/tiny tables |
| **`fcntl(fd, F_NOCACHE, 1)`** | Bypasses kernel unified buffer cache | Prevents streaming cold experts from evicting hot resident weights & app memory | **`open(..., O_DIRECT)`** (already measured at **3.55 GB/s** on UFS 4.1!) |
| **`fcntl(fd, F_RDADVISE, ...)`** | Hints byte range for async controller read-ahead | Effective for next-layer lookahead when buffered I/O is kept | `posix_fadvise(..., POSIX_FADV_WILLNEED)` / `io_uring` async `IORING_OP_READ` |
| **Parallel `pread()` fanout** | Multi-threaded page-aligned explicit reads into pre-allocated pool | Core engine of `flash-moe`; deterministic memory footprint, high queue depth | Parallel `pread()` / `io_uring` `O_DIRECT` into aligned `rpcmem` ring buffers |
| **`MTLIOCommandQueue`** | Apple Metal direct async file→`MTLBuffer` hardware queue | Minimal CPU involvement; overlaps compute & I/O via `MTLIOCommandBuffer` | Async I/O worker reading `O_DIRECT` straight into `rpcmem` ION/DMA-BUF staging pool → `uDMA` into VTCM |
| **`newBufferWithBytesNoCopy`** | Wraps page-aligned RAM directly as GPU `MTLBuffer` (0 copy) | Avoids duplicate staging buffer allocation inside tight decode loops | `rpcmem_alloc2` + `fastrpc_mmap` zero-copy shared DDR (within **3.50 GiB** DSP VA cap) |
| **`sysctl iogpu.wired_limit_mb` / `mx.set_wired_limit()`** | Overrides macOS default ~65%–75% GPU wired-RAM cap | Setting too high causes macOS watchdog hang / jetsam | Hard **3.50 GiB** Hexagon DSP VA ceiling (cannot be `sysctl`-raised without sliding/tiering!) |
| **`os_proc_available_memory()`** | Dynamic iOS/sandbox safe-allocation query before jetsam OOM | Must be polled before growing KV/LRU caches on iPhones | Android `/proc/meminfo` (`MemAvailable`) + `lmkd` pressure headroom budgeting |

### 3.3 Distributed Multi-Mac Inference: `exo` & `mlx.distributed` (`JACCL` RDMA)
- **`exo-explore/exo`** (`https://github.com/exo-explore/exo`, **Apache-2.0**): Peer-to-peer topology-aware tensor/pipeline sharding across Apple Silicon nodes (OpenAI/Claude/Ollama APIs).
- **`mlx.distributed` `JACCL` backend** (*Jack and Angelos' Collective Communication Library*, `macOS 26.2+`, `rdma_ctl enable`):
  - Uses **RDMA over Thunderbolt 5** to bypass TCP/IP stack (replacing legacy `ring` socket backend).
  - Delivers **~99% inter-device latency reduction** and sustains **~3.5–3.8 GB/s** memory transfer `[VERIFIED-REPO]` / `[COMMUNITY-BENCH]`.
  - Enables multi-Mac Studio clusters sharding massive checkpoints (`Qwen3-235B`, MiniMax) at **~15–25+ tok/s** interactive speeds `[COMMUNITY-BENCH]`.
  - *(Note for Harmony: single-device mobile target → `SKIP-WITH-REASON` for core phone runtime; only revisit if multi-phone USB4 clustering is ever scoped.)*

### 3.4 `ggml-org/llama.cpp` Metal (`ggml-metal`) PRs & Kernel Engineering (`MIT`)

| PR / Issue | Title / Component | Technical Detail & Relevance | Evidence |
| :--- | :--- | :--- | :--- |
| **`llama.cpp#27461`** | `metal: enable Metal 4.0 tensor API on M5+/A19+` (`JamesFranc`) | Enables MSL 4.0 `matmul2d` tensor ops targeting M5 & A19 GPU Neural Accelerators for prefill | `[VERIFIED-REPO]` |
| **`llama.cpp#27473`** | Metal compile-options silent fallback bug | Fixed bug where Metal tensor API stayed **silently inert** for external libraries because `MTLCompileOptions.languageVersion` wasn't set explicitly! | `[VERIFIED-REPO]` |
| **`llama.cpp#29570`** | `metal: add tensor API flash attention kernel for F16 KV` | Extends M5 Metal 4 tensor ops to `FLASH_ATTN_EXT` prefill with FP16 KV | `[VERIFIED-REPO]` |
| **`llama.cpp#27450`** | `metal: clamp K extent in tensor API mat-mat kernel` | Out-of-bounds correctness guard for tail `K` tiles under `matmul2d` | `[VERIFIED-REPO]` |
| **`llama.cpp#33626`** | `model: qwen4` *(builds `b12969`/`b13005`+)* | Full Qwen4 support including lazy loading (`--lazy-mode on`) for the 20B n-gram `per_layer_token_embd` table, `-ncmoe`, `--moe-cache-mib`, and MTP (`--spec-type draft-mtp`) | `[VERIFIED-REPO]` |
| **`llama.cpp#20334`** | `GATED_DELTA_NET` op support | Added `GGML_OP_GATED_DELTA_NET` (Vulkan PR cited; Metal carries both AR decode and **`fused_gdn_ch`** chunked prefill, addressing FP16 NaN hazards on older Apple GPUs!) | `[VERIFIED-REPO]` |
| **`llama.cpp#15095`** | Native `MXFP4` (`gpt-oss`) | Added OCP `E2M1` + `E8M0` `group_size=32` MXFP4 format across ggml/Metal | `[VERIFIED-REPO]` |
| **`llama.cpp#16016`** | Deterministic `mul_mat_id` *(CUDA PR; Metal uses `mul_mm_id`)* | MoE indirect-index routing; Metal stages expert indices in threadgroup shared memory to keep routing 100% GPU-resident | `[VERIFIED-REPO]` |
| **`llama.cpp#5590`** | `IQ4_NL` non-linear quant | 4-bit non-linear 16-entry LUT quant; `IQ2_XXS`/`IQ3_XXS` received **`INIT_SRC0_SHMEM_IQ*`** threadgroup-shared-memory dequant blocks to kill CPU prefill fallbacks | `[VERIFIED-REPO]` |
| **Ternary `TQ1_0`/`TQ2_0`** | Native Metal ternary kernels | `mm`, `mat-vec`, and `dequant` Metal shaders for 1.58-bit BitNet/Bonsai weights | `[VERIFIED-REPO]` |
| **Few-Row MMA & `ggml-metal-tuning`** | Small-batch decode & speculative verify | Dedicated few-row MMA kernels bridge the gap between `M=1` GEMV and full `M≥32` GEMM — **specifically optimizing speculative decoding (`K=4..16`)!** Community grid-sweep tuning tables optimize `FLASH_ATTN_EXT` per M-series die | `[VERIFIED-REPO]` |

---

## 4. Actionable Transfer Matrix to Harmony (`SM8850`)

> **Measured SM8850 Baseline Anchors (`HW_GATE_REPORT.md`):**
> - **Hexagon v81 HMX:** `27.41 TFLOPS` FP16 (`ridge = 363.7 FLOP/B`; W4 ridge `M ≈ 91`, W3 ridge `M ≈ 68`)
> - **VTCM:** `8 MiB` fast on-die scratchpad
> - **uDMA (DDR → VTCM):** `75.36 GB/s` solo (`srcbypass=1` protects SLC)
> - **DSP VA Ceiling:** `3.50 GiB` simultaneous `fastrpc_mmap`
> - **Oryon Gen 3 CPU (`6T` NEON):** `72.98 GB/s` solo
> - **Adreno 840v2 GPU (OpenCL):** `65.95 GB/s` solo
> - **Concurrent `uDMA + CPU 6T`:** **`70.19 GB/s`** (**−6.9%** vs solo uDMA!)
> - **UFS 4.1 (`O_DIRECT`):** **`3.55 GB/s`** (~59% of Apple M3/M4 Max NVMe ~6 GB/s)

### Verdict Legend
- **ADOPT** — Proven architectural match for SM8850; directly improves tok/s, quality, or memory envelope; license-clean to implement cleanly in Harmony ASM/C++.
- **TEST** — High upside but depends on SM8850-specific tile/accuracy/acceptance measurement before locking in (run real-data ceiling gate first!).
- **SKIP-WITH-REASON** — Fundamentally mismatched to SM8850 silicon, memory bus, DSP VA wall, or negative real-data ROI.

| # | Technique | Apple / MLX Origin | Target Phase | SM8850 Silicon Mapping & Quantitative Impact | Verdict | Impl Effort | License Clearance (Ideas vs Code) |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **Fused `gate + up + SiLU + mul` MoE Kernel** | `Hmbown/ZMLX` (`gather_qmm_swiglu`) | Decode `K=1` & `K=8` | Eliminates 3 dispatches/expert + second read of input activation + intermediate DDR write; keeps `gate`/`up` accumulators inside **8 MiB VTCM** before `down_proj`. Expected **+6%–10%** MoE step gain (mirrors +7.9%–8.8% on M4 Max). | **ADOPT** | Med | **MIT** (clean!) |
| 2 | **Dedicated Few-Row MMA Microkernel (`M=4..16`)** | `llama.cpp` `ggml-metal` few-row MMA + MLX `M=1` vs `M=4` cliff | **DFlash2 `K=8` Verify** | Avoids running 8× `M=1` GEMVs *or* padding `K=8` up to `M=32/64` prefill tiles (which wastes 75%–87.5% HMX cycles & spills VTCM). Lifts W4 `AI` from `4 → 32 FLOP/B` with single weight uDMA fetch! | **ADOPT** | Med | **MIT** (clean!) |
| 3 | **Single-Engine Decode + Phase Disaggregation** | `FusionML` (`arXiv:2607.22785`) | Decode vs Prefill | SM8850 concurrent `uDMA+CPU 6T = 70.19 GB/s < 75.36 GB/s` solo uDMA. **Keep `K=1` Tier-1 resident decode 100% on Hexagon v81**; only split to CPU/Adreno for Tier-2 overflow (`>3.50 GiB` DSP VA) or compute-bound prefill (`M > 91`). | **ADOPT** | Low | Paper concept (CC/open) |
| 4 | **Eager Barrier Boundaries for Prefill Co-Execution** | `FusionML` (`arXiv:2607.22785`, 0.66× → 1.38×) | Prefill (`M ≥ 128`) | When splitting long-context prefill row/block tiles across HMX (`27.41 TFLOPS`) + Oryon CPU / Adreno, emit **explicit double-buffered sync barriers** (`rpcmem` ping-pong) rather than lazy chained graph dependencies to avoid cross-engine serialization. | **TEST** | Med | Paper concept |
| 5 | **Mega-Fused CDSP Dispatch per Layer/Chunk** | `arXiv:2611.19101` (ANE 503 vs 16.5 pJ/B; 74 µs floor) | All | Never issue per-op FastRPC calls; fuse RMSNorm + QKV/GDN + Attention/Recurrence + Router + Experts + Residual inside **persistent Hexagon v81 VTCM command loops** so intermediate activations never touch LPDDR5X. | **ADOPT** | High | Paper concept |
| 6 | **Offline `DWQ` (Distilled Weight Quantization)** | `ml-explore/mlx-lm` (`mlx_lm.dwq`) | Offline Quant | Teacher-student fine-tuning of **FP16 scales & biases** for Harmony's `W3_G64` / `W4_G64` planar tensors. **Zero runtime Hexagon ASM change**; major perplexity gain on 3-bit routed experts. | **ADOPT** | Med | **MIT** (clean!) |
| 7 | **Hadamard / FWHT Rotation + Generic Packed Linear Header** | `mlx-lm` `#1941` (`prism_hadamard_qwen35`) & `#2127` | Offline + Online Activation | Online `FWHT` (`O(d log d)` add/sub in HVX vector registers, <1% of layer cost) wipes activation outliers so routed experts drop cleanly to **3-bit / 2-bit** without per-model shim hacks. Encode rotation flag directly in `PACK_FORMAT_SPEC.md`. | **ADOPT** | Med | **MIT** (clean!) |
| 8 | **Mixed-Bit Per-Layer Quant (`oQ4e`-style)** | `mlx-lm` (`mixed_3_6`), `oMLX` (`oQ4e`) | Offline Quant | Keep attention, GDN projections, router, shared expert, embeddings at **W6/W8** (fits easily inside **3.50 GiB** DSP VA); pack 128/256 routed experts at **W3_G64 / W4_G64** (with cold experts down to W2+Hadamard). | **ADOPT** | Low | **MIT / Apache-2.0** |
| 9 | **`AWQ` / `GPTQ` Calibration Transforms** | `mlx-lm` `#730` | Offline Quant | Fold per-channel AWQ salience into RMSNorm gamma + weight scales before planar packing. Zero DSP runtime cost; fast fallback before full DWQ. | **ADOPT** | Low | **MIT** (clean!) |
| 10 | **Lazy UFS 4.1 Streaming for 20B Engram N-Gram Table** | `llama.cpp#33626` (`--lazy-mode on`) + `mlx-lm#2140` | Decode & Prefill | Qwen4's 20B n-gram embedding table is huge in RAM (`~10–20 GiB`) yet reads only **tiny sparse rows per token**! Page via **`O_DIRECT` `pread` from UFS 4.1 (`3.55 GB/s`)** + small hot-RAM LRU hash cache; keeps 100% of DSP VA for active backbone. | **ADOPT** | Low | **MIT** (clean!) |
| 11 | **`O_DIRECT` Parallel `pread()` + Zero-Copy Staging Pool** | `flash-moe` / `DeepInfer-Mac` (`arXiv:2610.36564`) / `SwiftLM` | Tier-3 Cold Expert I/O | Replaces naive `mmap` page-fault thrashing (mirroring macOS `F_NOCACHE` + `pread` + `newBufferWithBytesNoCopy`). Use aligned `rpcmem` persistent ring buffers + multi-threaded `O_DIRECT` `pread` (or `io_uring`) overlapped with NPU layer `L`. | **ADOPT** | Med | **Apache-2.0 / MIT** *(clean-room; DO NOT copy `danveloper/flash-moe`!)* |
| 12 | **Row-Column Expert Bundling on UFS 4.1** | `LLM in a Flash` (`arXiv:2312.11514`) | Offline Pack + I/O | Store each expert's `(W_gate, W_up, W_down)` + scales as **one single contiguous 4 KB-aligned UFS blob** so 1 `O_DIRECT` read fetches the entire expert sequentially near the **3.55 GB/s** peak. | **ADOPT** | Low | Paper concept |
| 13 | **Temporal Cross-Token & Next-Layer Expert Prefetch** | `flash-moe` (temporal prediction) & `DeepInfer-Mac` | Tier-2/3 Decode | Exploit cross-token routing stickiness + speculative router projection (`h_L` → layer `L+1` gate) to issue async UFS 4.1 prefetch while Hexagon computes layer `L`. Test real hit-rate on Qwen4 traces *before* adding complexity! | **TEST** | Med | Paper concept / **Apache-2.0** (`DeepInfer-Mac`) |
| 14 | **Dual-Weight Nested Residual Bitplanes (e.g., `W2+W1` / `W3+W2`)** | `mlx#3357` (residual matmul request) | Tier-2/3 Decode | Store base low-bit plane + high-order residual plane separately on UFS/Tier-2 RAM; fetch base plane only for cold/low-weight experts, full planes for top-1/high-logit experts (aligns with `HOBBIT`/`Diamond` planar packing). | **TEST** | Med | Concept (open issue) |
| 15 | **DFlash2 Block-Diffusion Speculation (`K=8`)** | `z-lab/dflash` + `bstnxbt/dflash-mlx` (2.1×–3.6×) | Decode | 1-step parallel block draft outperforms built-in autoregressive MTP (`1.2×–1.4×`). Pin tiny draft weights inside the **3.50 GiB** DSP VA; verify `K=8` in one batched pass. Watch out for MoE union-of-experts bloat (**750 Tier-2 exp/step** per `HW_GATE_REPORT.md §5.4`!). | **ADOPT / TEST** | High | **MIT** / **Apache-2.0** (clean!) |
| 16 | **Chunked Gated DeltaNet (`fused_gdn_ch`) + FP32 State Acc** | `mlx-lm#2140`, `llama.cpp#20334`, `fla-mlx` | Prefill & Decode | Keep `D_k×D_v` (`128×128`) GDN recurrent state in **VTCM** during `M=1` / `K=8`; cast intra-chunk prefill into HMX FP16 matmuls using **FP32 accumulation** to avoid the FP16 NaN instabilities flagged in `llama.cpp` Metal GDN PRs. | **ADOPT** | High | **MIT** (`llama.cpp`/`mlx-lm`; *skip unlicensed `fla-mlx` code!*) |
| 17 | **Block-Paged Prefix Cache + GDN State Snapshots (RAM + UFS Spill)** | `oMLX` (`jundot/omlx`) + `vllm-mlx` (`waybarrios/vllm-mlx`) | Multi-turn / Agent | Store block-aligned QSA KV pages + periodic GDN recurrent state checkpoints in warm RAM / cold UFS 4.1. At `3.55 GB/s`, restoring 100 MB of prefix state takes **28 ms** vs seconds of prefill. | **TEST** | Med | **Apache-2.0** (clean!) |
| 18 | **4-Bit In-Place KV Quant + Rotated ≤3-Bit KV** | `mlx-lm` `QuantizedKVCache` + `#1060`/`#1583` (`TurboQuant`) | Long Context (128K–1M) | Essential to keep QSA KV cache inside phone RAM at 1M context. Test Hadamard/orthogonal KV rotation for 3-bit keys before committing. | **TEST** | Med | **MIT** (clean!) |
| 19 | **Weight-Only `MXFP4` (`E2M1` + `E8M0`, `G=32`)** | `mlx#2946`, `llama.cpp#15095` | Quant Format | Slightly tighter than affine `W4_G64` (`4.25` vs `4.50 bpw`) with zero bias tensor and cheap power-of-2 exponent shift; compare real Qwen4 perplexity & HVX unpack cycles vs planar affine `W4_G64` (`HW_GATE_REPORT.md §3.5`). | **TEST** | Low | **MIT** (clean!) |
| 20 | **Runtime Zero-Alloc Persistent Buffers & Memory Watermark** | `BaseRT` (`arXiv:2607.00501`) + iOS `os_proc_available_memory()` | Runtime | Pre-allocate all `rpcmem` & VTCM scratch pools once at init; poll Android `/proc/meminfo` (`MemAvailable`) to size Tier-2 warm-RAM LRU cache below `lmkd` kill threshold. | **ADOPT** | Low | Concept (`Apache-2.0` spec) |
| 21 | **Silent-Fallback Verification Guardrails** | `Rigel` (`arXiv:2606.12765` FP8 0.94×), `llama.cpp#26547` (SME2), `llama.cpp#27473` (MSL 4) | Validation / CI | Three independent 2026 bugs caused Apple runtimes to *silently* fall back to slow paths while printing fast-path banners. Harmony CI must assert **measured TFLOPS / GB/s + explicit kernel-id counters**, never capability flags alone! | **ADOPT** | Low | Engineering practice |
| 22 | **Sorted-Expert Prefill Packing (`gather_qmm` overhead mitigation)** | `mlx#4246` (69% of dense) + `segmented_mm` | Prefill | For `M ≥ 64` prefill, pre-sort token→expert assignments and pad active groups cleanly to HMX tile multiples (`K % 64 == 0`, per `mlx#3887` lesson) rather than scattered per-token expert uDMA fetches. | **ADOPT** | Med | **MIT** (clean!) |
| 23 | **Rust/C++ Zero-Python Request Hot Path** | `lablup/mlxcel` (Apache-2.0) | Serving | Pure C/C++ (or Rust) native Android binary over FastRPC eliminates Python/JNI per-token dispatch jitter. | **ADOPT** | Low | **Apache-2.0** (clean!) |
| 24 | **LUT4/LUT6 Non-Uniform Palettization / `IQ2_XXS` `vgather`** | `Anemll` (LUT4/6), `llama.cpp` `IQ2_XXS`/`IQ3_XXS`, `arXiv:2508.08531` | Decode / Prefill | Apple ANE has dedicated hardware LUT palettization; Metal GPUs hide LUT reads in threadgroup shmem (`INIT_SRC0_SHMEM_IQ*`). On Hexagon v81, `HW_GATE_REPORT.md §3.5` shows **LUT-free planar `W4_G64`/`W3_G64` unpack outperforms `vgather` LUT** (plus `arXiv:2508.08531` warns complex dequant hurts throughput). | **SKIP-WITH-REASON** | — | Hardware mismatch (use planar affine + Hadamard instead) |
| 25 | **Sequential `uint32` Cross-Word 3/5/6-Bit Packing** | `ml-explore/mlx` `quantized.h` | Weight Pack | Works on scalar GPU SIMT threads, but cross-word bit extraction stalls 1024-bit HVX SIMD lanes compared to **planar split-bitplane** (`2b+1b` for `W3_G64`). | **SKIP-WITH-REASON** | — | ISA mismatch (HVX prefers planar) |
| 26 | **Naive `AirLLM` Dense Layer-by-Layer Disk Streaming** | `lyogavin/airllm` | Decode | Streaming full dense/all-expert layers from UFS 4.1 (`3.55 GB/s`) caps 20 GB checkpoint at **0.18 tok/s** (`5.6 s/tok`). Use sparse per-expert LRU caching instead. | **SKIP-WITH-REASON** | — | Bandwidth math fails |
| 27 | **CPU SME/KleidiAI for Primary Decode on >2 Threads** | `llama.cpp` KleidiAI `#11390` / `#26547` | Decode | Oryon SME/NEON contends directly with Hexagon uDMA on the same 75 GB/s bus, and cluster-shared SME units saturate at low thread count during compute bursts. Keep primary decode on Hexagon HMX+uDMA; use `6T` NEON only for overflow Tier-2 experts (`HW_GATE_REPORT.md §5`). | **SKIP-WITH-REASON** | — | Bus saturation (`70.19 < 75.36 GB/s`) |
| 28 | **Delta Compilation / Private Framework Hooking (`_ANEClient`)** | `maderix/ANE`, `mechramc/Orion` | Compilation | Only needed because Apple's ANE bakes weights into static opaque compiled blobs (`~4.2 s` recompile, `119`-compile FD leak). Hexagon v81 runs **our own open dynamic CDSP ELF/ASM kernels** via official Qualcomm Hexagon SDK `6.7.0.0` Unsigned PD — weights are pure dynamic DDR pointers! | **SKIP-WITH-REASON** | — | Hexagon already has dynamic weight pointers |
| 29 | **`JACCL` RDMA Multi-Node Clustering** | `exo-explore/exo` + `mlx.distributed` | Distributed | Targets multi-Mac Thunderbolt 5 clusters (`3.5–3.8 GB/s` RDMA). Harmony is a single-phone `SM8850` inference engine. | **SKIP-WITH-REASON** | — | Out of scope (single-device) |
| 30 | **`qqmm` (`W4A4` / `NVFP4` Global-Scale Dual Quant)** | `mlx#2946` / `#4796` | Prefill | Hexagon v81 HMX excels at FP16 (`27.41 TFLOPS`) and INT8/16 rather than native hardware `NVFP4` `E2M1×E2M1` tensor ops; `NVFP4` dual-quant would require software emulation like M4 Max FP8 (`0.94×` in `Rigel`). | **SKIP-WITH-REASON** | — | No native FP4×FP4 HMX MAC |
| 31 | **Binary-Closed `BaseRT` / Proprietary CoreML Black Box** | `basecompute/baseRT` binary, `ExecuTorch` CoreML | Runtime | Closed proprietary engine binary incompatible with open Apache-2.0/MIT Harmony architecture; black-box compilers prevent explicit VTCM/uDMA scheduling. | **SKIP-WITH-REASON** | — | License & transparency blocker |

---

## 5. Master Repository & License Compliance Registry (39 Repositories)

> **Harmony Clean-Room Rule:** Only **MIT**, **Apache-2.0**, and **BSD-3-Clause** repos are code-compatible. Repos marked **`NO-LICENSE`**, **`PROPRIETARY`**, or **`GPL-3.0+`** may be cited solely for published concepts/benchmarks — **zero code copying permitted**.

| # | Repository | URL | License | Clean? | Category |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | `ml-explore/mlx` | https://github.com/ml-explore/mlx | **MIT** | YES | Core MLX framework + Metal 4 NAX |
| 2 | `ml-explore/mlx-lm` | https://github.com/ml-explore/mlx-lm | **MIT** | YES | LLM inference, DWQ/AWQ/GPTQ/Hadamard, Qwen4 |
| 3 | `ml-explore/mlx-swift-lm` | https://github.com/ml-explore/mlx-swift-lm | **MIT** | YES | Swift/iOS/macOS MLX LLM bindings |
| 4 | `Hmbown/ZMLX` | https://github.com/Hmbown/ZMLX | **MIT** | YES | Fused Metal kernels (`gather_qmm_swiglu`) |
| 5 | `waybarrios/vllm-mlx` | https://github.com/waybarrios/vllm-mlx | **Apache-2.0** | YES | Continuous batching, paged KV, prefix/SSD cache |
| 6 | `jundot/omlx` | https://github.com/jundot/omlx | **Apache-2.0** | YES | Hot-RAM/cold-SSD prefix cache, `oQ4e`/`oQ8e` |
| 7 | `lablup/mlxcel` | https://github.com/lablup/mlxcel | **Apache-2.0** | YES | Rust-native zero-Python MLX server |
| 8 | `basecompute/superfluid` | https://github.com/basecompute/superfluid | **Apache-2.0** | YES | Unified local/distributed MLX + llama.cpp server |
| 9 | `basecompute/baseRT` | https://github.com/basecompute/baseRT | **Apache-2.0 (CLI/spec) + Proprietary (engine bin)** | ⚠️ PARTIAL | Native Metal 4 runtime (closed engine binary!) |
| 10 | `lmstudio-ai/mlx-engine` | https://github.com/lmstudio-ai/mlx-engine | **MIT** *(Outlines: Apache-2.0)* | YES | LM Studio Apple MLX backend |
| 11 | `z-lab/dflash` | https://github.com/z-lab/dflash | **MIT** | YES | Upstream DFlash block-diffusion speculation |
| 12 | `bstnxbt/dflash-mlx` | https://github.com/bstnxbt/dflash-mlx | **Apache-2.0** | YES | Apple Silicon MLX DFlash/DFlash2 port |
| 13 | `HallerPatrick/fla-mlx` | https://github.com/HallerPatrick/fla-mlx | **UNSPECIFIED (No `LICENSE`)** | ❌ NO | Flash Linear Attention / GDN MLX kernels |
| 14 | `Anemll/Anemll` | https://github.com/Anemll/Anemll | **MIT** | YES | CoreML/ANE LLM converter + LUT4/6 + stateful KV |
| 15 | `Anemll/anemll-bench` | https://github.com/Anemll/anemll-bench | **MIT** | YES | ANE hardware bandwidth benchmark (`M1–M6`) |
| 16 | `maderix/ANE` | https://github.com/maderix/ANE | **MIT** | YES | Reverse-engineered `_ANEClient` training/inference |
| 17 | `mechramc/Orion` | https://github.com/mechramc/Orion | **MIT** | YES | Direct ANE MIL compiler + delta compilation |
| 18 | `ncdrone/autoresearch-ANE` | https://github.com/ncdrone/autoresearch-ANE | **MIT** | YES | Dynamic-weight ANE pipelines |
| 19 | `thebasedcapital/ane-infer` | https://github.com/thebasedcapital/ane-infer | **MIT** | YES | Rust/ObjC/Metal hybrid ANE+GPU+CPU runtime |
| 20 | `apple/ml-ane-transformers` | https://github.com/apple/ml-ane-transformers | **MIT** | YES | Official Apple 4D `(B,C,1,S)` ANE Transformer ref |
| 21 | `apple/coremltools` | https://github.com/apple/coremltools | **BSD-3-Clause** | YES | CoreML conversion, palettization, stateful KV |
| 22 | `pytorch/executorch` | https://github.com/pytorch/executorch | **BSD-style (BSD-3-Clause)** | YES | PyTorch mobile runtime (`CoreMLPartitioner`) |
| 23 | `freedomtan/measure_ane_capacity` | https://github.com/freedomtan/measure_ane_capacity | **BSD-3-Clause** | YES | Live ANE PMU counter profiler |
| 24 | `timoheimonen/macOS-memory-benchmark` | https://github.com/timoheimonen/macOS-memory-benchmark | **GPL-3.0-or-later** | ❌ COPYLEFT | Low-level CPU/Metal bandwidth & contention CLI |
| 25 | `carlosacchi/apple-silicon-bench` | https://github.com/carlosacchi/apple-silicon-bench | **MIT** | YES | Lightweight CPU/Metal/LPDDR benchmark |
| 26 | `corsix/amx` | https://github.com/corsix/amx | **MIT** | YES | Apple AMX ISA reverse-engineering & docs |
| 27 | `ARM-software/kleidiai` | https://github.com/ARM-software/kleidiai | **Apache-2.0** | YES | Arm SME/SME2/I8MM/DotProd CPU microkernels |
| 28 | `ggml-org/llama.cpp` | https://github.com/ggml-org/llama.cpp | **MIT** | YES | `ggml-metal`, Metal 4 tensor API, Qwen4, IQ quants |
| 29 | `danveloper/flash-moe` | https://github.com/danveloper/flash-moe | **UNSPECIFIED (No `LICENSE`)** | ❌ NO | Original pure C+Metal SSD MoE streaming engine |
| 30 | `gorroai/flash-moe` | https://github.com/gorroai/flash-moe | **UNSPECIFIED (No `LICENSE`)** | ❌ NO | M5 Max SSD MoE fork w/ temporal prediction |
| 31 | `tayoun/flash-moe` | https://github.com/tayoun/flash-moe | **MIT** *(⚠️ verify fork provenance)* | ⚠️ AUDIT | C+Metal SSD MoE engine (check ancestry vs #29) |
| 32 | `haoruilee/DeepInfer-Mac` | https://github.com/haoruilee/DeepInfer-Mac | **Apache-2.0** | YES | 750B-class MoE on 24 GB M4 MacBook Air |
| 33 | `lyogavin/airllm` | https://github.com/lyogavin/airllm | **Apache-2.0** | YES | Layer-by-layer dense model streaming |
| 34 | `matt-k-wong/mlx-flash` | https://github.com/matt-k-wong/mlx-flash | **MIT** | YES | Predictive async IO prefetch proxy for MLX |
| 35 | `SharpAI/SwiftLM` | https://github.com/SharpAI/SwiftLM | **MIT** | YES | Swift/Metal SSD MoE streaming w/ persistent pools |
| 36 | `quantumnic/ssd-llm` | https://github.com/quantumnic/ssd-llm | **MIT** | YES | Adaptive layer pinning + hot-layer SSD streaming |
| 37 | `huckiyang/mlx-moe-offload` | https://github.com/huckiyang/mlx-moe-offload | **MIT** | YES | Per-expert SSD store + LRU cache for MLX |
| 38 | `davide-troiani/moeshift` | https://github.com/davide-troiani/moeshift | **MIT** | YES | OpenAI-compatible server w/ SSD MoE streaming |
| 39 | `exo-explore/exo` | https://github.com/exo-explore/exo | **Apache-2.0** | YES | P2P multi-Mac clustering + TB5 RDMA (`JACCL`) |

*(Upstream model weight repos — `mlx-community/*`, `lmstudio-community/*`, `Qwen/*` — inherit their respective upstream checkpoint licenses such as Apache-2.0 / Qwen License.)*

---

## 6. Verified PR / Issue / Commit Index (33 Tracked Items)

### `ml-explore/mlx` (12 items)
- **`#2693`** (Issue, Oct 22, 2025): Metal 4 / M5 GPU Neural Accelerator Tensor APIs tracking.
- **`#2816`** (PR, late 2025): Metal 4 / M5 Neural Accelerator backend integration (`v0.30.x`).
- **`#2946`** (PR, early 2026): `Metal/CPU nvfp4 and mxfp8` (shipped in `v0.30.3+`).
- **`#3357`** (Issue): Fused dual-weight quantized matmuls for residual / AQLM / VPTQ quantization.
- **`#3887`** (Issue): M5/NAX alignment bug for `K % 64 != 0`.
- **`#3922`** (PR): `gather_qmm` sorted indices row overflow fix.
- **`#4055`** (Issue): `gather_qmm` non-contiguous row slice bug when `sorted_indices=True`.
- **`#4246`** (Issue): `gather_qmm (sorted): ~69% of dense quantized_matmul throughput` (~43 rows/expert prefill gap).
- **`#4339`** (Issue): `[CUDA] gather_qmm ~24x slower than equal-FLOPs quantized_matmul on GB10`.
- **`#4594`** (PR): Align address-space qualifiers for Metal 4 cooperative tensors in `steel/.../nax.h`.
- **`#4796`** (PR, Nov 2026): `Route qqmm without global scales like quantized_matmul`.
- **Commit `6ca8622`** (late 2024/2025): `segmented_mm` shape validation fix.

### `ml-explore/mlx-lm` (10 items)
- **`#385`** (PR): `mxfp4` model support.
- **`#730`** (PR, `@ericcurtin`): `Add AWQ/GPTQ weight transformation utilities`.
- **`#1060`** (Issue) & **`#1064`** (Discussion): Orthogonal rotation low-bit (≤3-bit) KV cache (`TurboQuant`/`PolarQuant`/`SpinQuant`).
- **`#1573`** & **`#1583`** (Issues): `RotatingQuantizedKVCache` (`to_quantized()` for rotating/batch-merged caches).
- **`#1941`** (PR, merged Sep 2026, `v0.32.0` Oct 15, 2026): Add `prism_hadamard_qwen35` (Hadamard-rotated 2-bit Qwen3.5).
- **`#2127`** (PR, late 2026): `feat: load Hadamard-packed linears without model-specific shims`.
- **`#2140`** (PR, commit `7b35ab57159442082a64f0a8282ea61b4940cd17`, Dec 3–4, 2026): `Add Qwen4 MoE` (text-only `qwen4_moe`).
- **`#2141`** (PR, early Dec 2026): `Add image input to Qwen4 MoE`.

### `ggml-org/llama.cpp` (11 items)
- **`#5590`** (PR): `IQ4_NL` non-linear importance-matrix quant.
- **`#11390`** (PR): Initial KleidiAI CPU backend integration (`-DGGML_CPU_KLEIDIAI=ON`).
- **`#15095`** (PR): Native `MXFP4` support (`gpt-oss`).
- **`#16016`** (PR): Deterministic inference mode including `mul_mat_id` (CUDA).
- **`#20334`** (PR): `GATED_DELTA_NET` op support (Vulkan; companion Metal AR & `fused_gdn_ch` paths in `ggml-metal`).
- **`#26547`** (Issue): Hardcoded `detect_num_smcus()` silent fallback to NEON in `kleidiai.cpp` when `ne11 < 128`.
- **`#27450`** (PR): `metal: clamp K extent in tensor API mat-mat kernel`.
- **`#27461`** (PR, `JamesFranc`): `metal: enable Metal 4.0 tensor API on M5+/A19+`.
- **`#27473`** (PR/Issue): `MTLCompileOptions.languageVersion` fix (Metal 4 tensor API silently inert on external libs).
- **`#29570`** (PR): `metal: add tensor API flash attention kernel for F16 KV`.
- **`#33626`** (PR, builds `b12969`/`b13005`+): `model: qwen4` (Qwen4-35B-A3B, lazy n-gram table, MTP `--spec-type draft-mtp`).

---

## 7. Academic & Vendor Bibliography (11 arXiv Papers + Apple ML Research)

1. **`arXiv:2312.11514`** — Alizadeh et al. (Apple, Dec 2023), *"LLM in a Flash: Efficient Large Language Model Inference with Limited Memory"*. https://arxiv.org/abs/2312.11514
2. **`arXiv:2409.18779`** — Stefan Remke & Alexander Breuer (FSU Jena, Sep 2024), *"Hello SME! Generating Fast Matrix Multiplication Kernels Using the Scalable Matrix Extension"*. https://arxiv.org/abs/2409.18779
3. **`arXiv:2508.08531`** — Afsara Benazir & Felix Xiaozhu Lin (Aug 2025), *"Profiling Large Language Model Inference on Apple Silicon: A Quantization Perspective"*. https://arxiv.org/abs/2508.08531
4. **`arXiv:2603.06728`** — `mechramc` (Mar 2026), *"Orion: Characterizing and Programming Apple's Neural Engine for LLM Training and Inference"*. https://arxiv.org/abs/2603.06728
5. **`arXiv:2606.12765`** — Ramchand Kumaresan (Jun 2026), *"Rigel: Reverse-Engineering the Metal 4.1 Tensor Compute Path on the Apple M4 Max GPU"*. https://arxiv.org/abs/2606.12765
6. **`arXiv:2606.22283`** — Spencer H. Bryngelson (Jun 2026), *"Apple Neural Engine: Architecture, Programming, and Performance"*. https://arxiv.org/abs/2606.22283
7. **`arXiv:2607.00501`** — Fabian Waschkowski et al. (Base Compute, Jul 2026), *"BaseRT: Best-in-Class LLM Inference on Apple Silicon via Native Metal"*. https://arxiv.org/abs/2607.00501
8. **`arXiv:2607.19438`** — Fabian Waschkowski, Prabod Rathnayaka & Lukas Wesemann (Base Compute, Jul 2026), *"BaseRT: Advancing Best-in-Class LLM Inference with Apple M5 Neural Accelerators"*. https://arxiv.org/abs/2607.19438
9. **`arXiv:2607.22785`** — (Jul 2026), *"FusionML: Prefill, Not Decode - Mechanism and Boundaries of CPU+GPU Co-Execution on Unified-Memory Apple Silicon"*. https://arxiv.org/abs/2607.22785
10. **`arXiv:2610.36564`** — `haoruilee` (Oct 2026), *"DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop"*. https://arxiv.org/abs/2610.36564
11. **`arXiv:2611.19101`** — Spencer H. Bryngelson (Nov 2026, *ACM TACO*), *"A predictive, per-engine energy roofline of the Apple Neural Engine"*. https://arxiv.org/abs/2611.19101
12. **Apple Machine Learning Research** — *"Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU"* (`machinelearning.apple.com`, late 2025/2026).

---

## 8. Gaps, Unverified Claims & Recommended Follow-Up Gates

- **Unverified / closed claims flagged explicitly:**
  - `BaseRT` (`arXiv:2607.19438`) headline speedups (`6.4×` vs `llama.cpp`, `3.9×` vs MLX prefill on M5 Pro) come from author benchmarks against a **closed-source engine binary**; treat as directional until independently audited.
  - Community `Qwen4-35B-A3B` M5 Ultra `220–280+ tok/s` and M4/M5 Max `130–160+ tok/s` ranges mix quants (`oQ4e`, 4/5/6-bit MLX, `Q8_0` GGUF) and early PR commits (`mlx-lm#2140` Dec 3–4, 2026).
  - Exact Apple M5 / M5 Pro / M5 Max / M5 Ultra SLC sizes (in MB) remain unpublished by Apple; M5 Pro bandwidth is quoted at `307 GB/s` in most official tables (check exact SKU before citing `460 GB/s`, which belongs to 32-core M5 Max).
- **Immediate Harmony Real-Data Preflight Gates (per Global Perf Rule):**
  1. Benchmark `W4_G64` planar affine vs `MXFP4` (`E2M1` + `E8M0`, `G=32`) vs `W3_G64 + FWHT Hadamard` perplexity on real `Qwen4-35B-A3B` layers before committing final `PACK_FORMAT_SPEC.md` bitplanes.
  2. Measure real `Qwen4-35B-A3B` cross-token and next-layer expert routing predictability on representative prompts (code, math, long-context prose) before implementing UFS 4.1 speculative expert prefetch.
  3. Add mandatory **measured-throughput / kernel-ID assertions** to Harmony's test suite to rule out silent fallback bugs (`Rigel` / `llama.cpp#26547` / `llama.cpp#27473` class).
