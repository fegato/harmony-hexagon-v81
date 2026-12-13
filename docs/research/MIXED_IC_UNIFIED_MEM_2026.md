# Mixed-IC Unified-Memory SoCs & 2025–Dec 2026 Heterogeneous LLM / MoE Inference Survey

- **Date:** 2026-12-08
- **Target Architecture:** Harmony (`Qwen4-35B-A3B` — hybrid Gated DeltaNet + QSA + HC + `41 GB` Engram + `40×256` MoE) on **Redmagic 11 Pro (`SM8850` / Hexagon v81, `16 GB` LPDDR5X, UFS 4.1)**
- **Companion Docs (Non-Duplicated Scope):**
  - [HYPER_INFERENCE_RESEARCH_2026.md](file:///docs/HYPER_INFERENCE_RESEARCH_2026.md) — already covers `NVIDIA/hyperflare-inference` internals, Apple M4/M5 + ANE, AMD Strix Halo, `Tandem` (`2610.26660`), `PhaseGate` (`2610.04537`), `Tideway` (`2611.14848`), `StrataFlux` (`2611.08363`), `Ripple` (`2611.01067`), `TileWeave` (`2611.00408`), `FATE` (`2502.12224`), `SP-MoE` (`2510.10302`), `Specter` (`2511.14102`), and `llama.cpp#25294`/`#33235`.
  - [HEXAGON_V81_QUANT_SURVEY.md](file:///docs/HEXAGON_V81_QUANT_SURVEY.md) — already covers Hugging Face Hexagon-v81 repo inventory, LPBQ byte math, SmoothQuant/SpinQuant/SeqMSE rounding, and layer sensitivity.
  - [HW_GATE_REPORT.md](file:///probe/HW_GATE_REPORT.md) — source of truth for all measured `SM8850` silicon constraints (`#25`, `#51`, `#62`).
- **This Document's Scope:** Deep live survey of **56 unique peer-reviewed/arXiv papers** (`53` unique arXiv IDs + `Sereno` OSDI'26, `ArkVale` OpenReview, `TwinPilots` ACM DOI) and **31 unique GitHub repositories** (plus exact PRs/issues) across **Intel Lunar/Arrow/Panther Lake**, **non-Apple mobile/edge SoCs** (Qualcomm, MediaTek, Google Tensor, Samsung Exynos, Rockchip), **NVIDIA unified-memory stacks beyond Hyperflare**, and **2025–Dec 2026 academic systems literature**, synthesized into **10 strictly novel transfer recommendations** (zero overlap with `HYPER_INFERENCE_RESEARCH_2026.md` §7).

---

## Executive TL;DR & Cross-SoC Unified-Memory Matrix

1. **Every single-pool LPDDR5X SoC obeys the same bandwidth-sharing law — heterogeneous compute avoids *copy amplification*, not the DRAM wall.** On Intel Lunar Lake (`136.5 GB/s`), concurrent iGPU+NPU hits `85–90%` (`115–125 GB/s`) with `20–40%` LLM decode drops (`Agent.xpu`, `arXiv:2506.24045`). On mobile NPUs, hardware QoS strongly favors NPU reads (`SM8850` measured: `uDMA srcbypass=1` claims **`78–83%`** in 2-way contention, totaling `70.19 GB/s` vs `75.36 GB/s` solo), which OSDI '26 (`Sereno`) shows causes **`+153%`** foreground UI jank if left unthrottled. Only **two-pool coherent C2C** machines (`GH200`/`GB200`, `900 GB/s` NVLink-C2C bridging `480 GB+` LPDDR5X to `HBM3e`) genuinely expand aggregate bandwidth when offloading.
2. **Biggest lossless win for `Qwen4-35B-A3B`'s `41 GB` Engram table — `SlackTier` (`arXiv:2611.13413`, Nov 2026):** Because $N$-gram hash indices depend strictly on input token IDs (never hidden states), issuing all Engram UFS 4.1 `O_DIRECT` reads at `t=0` and caching *only* tight-slack early layers (`L=1`) lets deep long-slack Engram tables (`L≥10`, `2–9 ms` window vs `7.7–9.7 µs` per `4 KB` QD8/16 UFS 4.1 read!) run **completely uncached on flash** with `≤1.4%` decode penalty (`212 → 34 GiB` host RAM saved in SGLang, `+36%` throughput).
3. **Biggest lossless wins for `SM8850`'s `3.50 GiB` DSP VA ceiling — `MoE-CORE` (`arXiv:2610.01950`, Oct 2026) + `llama.cpp#30966` (Nov 2026) + `DALI` (`arXiv:2602.03495`):** Replace uniform per-layer DSP VA budgets (`89.6 MiB/layer`) with **routing-entropy-weighted non-uniform layer allocation** (`MoE-CORE`), and apply explicit **promotion-amortization break-even math** (`llama.cpp#30966` `--moe-cache-cpu-share`): on `SM8850`, promoting a Tier-2 `W4_G64` expert into Tier-1 (`3×` DRAM copy = `~48 µs` overhead) only beats in-place Oryon `6T` (`24.8–29.4 µs`, `1×` DRAM) if reused **`R ≥ 7–18` decode steps** before eviction, or inside compute-bound prefill chunks (`M ≥ 32–64`).
4. **Biggest lossless speculative-decoding win — `HeteroSpec` (`arXiv:2505.13254`, ACL 2026) on `DFlash 2`:** On `SM8850`, verifying `K=8` `DFlash 2` tokens explodes unique Tier-2 experts from `144` (`K=1`, `3.6–4.2 ms`) to **`750`** (`5.2×`, `18.6–22.1 ms`). Dynamically modulating `K ∈ {0, 2, 4, 8}` via cumulative top-$K$ draft-logit entropy (`HeteroSpec`) eliminates wasted expert-union reads on unpredictable tokens while remaining **100% distribution-exact** (unlike lossy `MoE-Spec` `arXiv:2602.16052`).
5. **Biggest open-source compiler & mobile NPU KV discoveries:** Qualcomm open-sourced **`qualcomm/hexagon-mlir`** (`BSD-3-Clause`) targeting `HVX`/`HMX`/`VTCM`/`DMA` on `v73–v81` directly from Triton kernels, and **EuroSys 2027** (`Dynamic Flow, Static Graph`, `arXiv:2609.34727`) demonstrated `40–60%` TTFT reduction via tree-hash-semantic KV reuse + 2D pipeline directly on **SM8850 Hexagon v81** (`ExecuTorch`).

### Cross-SoC Unified-Memory & Storage Hardware Comparison

| SoC / Platform | Process | NPU / Accelerator | iGPU / dGPU | Memory Bus & Peak BW | Storage / Host Link | Relevant Software Stack |
|---|---|---|---|---|---|---|
| **Qualcomm `SM8850` (8 Elite Gen 5)** *(measured baseline)* | 3 nm | Hexagon **v81** (`12T`, `8×HVX`, `8 MiB` VTCM, **`27.41 TFLOPS`** HMX FP16, `3.50 GiB` DSP VA cap) | Adreno 840v2 (`40.3–44.5 GB/s` OpenCL) | 16 GB LPDDR5X (**`75.36 GB/s` uDMA**, `72.98` CPU 6T, `70.19` 2-way, `68.26` 3-way) | UFS 4.1 2-lane (**`3.55 GB/s`** 1.18 MB QD8; **`528.9 MB/s`** 4 KB QD16) | Custom ASM (`Harmony`), QNN/Genie, `hexagon-mlir`, ExecuTorch, LiteRT-LM, MNN |
| **Qualcomm Snapdragon X2 Elite** *(std / Extreme `X2E-96-100`)* | 3 nm | Hexagon **v81**, **80–85 TOPS** INT8 (INT2/4/8/16, FP8/16) | Adreno X2 | LPDDR5X-9523: `128-bit` **`152 GB/s`** / `192-bit` **`228 GB/s`** | NVMe PCIe Gen4 | QAIRT/Genie, ONNX Runtime QNN, `llama.cpp#12326`, NexaSDK |
| **Intel Lunar Lake** *(Core Ultra Series 2, e.g., 258V)* | TSMC N3B | **NPU 4** (`4000`, `~40–48 TOPS`) | Xe2 Arc 140V (XMX) | On-package LPDDR5X-8533 `128-bit` **`136.5 GB/s`** (`115–125 GB/s` eff.) | NVMe PCIe Gen4/5 | OpenVINO (NPUW), `llama.cpp` OV (`#15307`) & SYCL, `ipex-llm` |
| **Intel Arrow Lake** *(e.g., Core Ultra 9 285K / H)* | TSMC N3B | NPU 3 (13 TOPS) | Xe-LPG / Xe-LPG+ (XMX on H) | DDR5 / LPDDR5X SODIMM **`~96–120+ GB/s`** | NVMe PCIe Gen5 | OpenVINO, SYCL, Vulkan, `ipex-llm` |
| **Intel Panther Lake** *(Core Ultra Series 3)* | Intel 18A + TSMC | **NPU 5** (`5010`, ID `0xB03E`, **50 TOPS** INT8) | **Xe3** Arc B390 (up to 12 Xe-cores, **120 TOPS** XMX) | LPDDR5X-9600 `128-bit` **`153.6 GB/s`** *(+12.5% vs LNL)* | NVMe PCIe Gen5 | OpenVINO 2026 (NPUW `HOST_ROUTED`), `llama.cpp#15307`, LiteRT |
| **MediaTek Dimensity 9400** | TSMC N3E | **NPU 890** | Immortalis-G925 | LPDDR5X-10667 `64-bit` (`85.3 GB/s` theo.) | UFS 4.0 | NeuroPilot SDK, LiteRT NeuroPilot Accelerator |
| **MediaTek Dimensity 9500** | TSMC N3P (~30B tr.) | **NPU 990** dual-NPU + CiM, **100 TOPS**, **native BitNet 1.58b** | Arm Mali-G1 Ultra MC12 | LPDDR5X-10667 `64-bit` (`85.3 GB/s` theo.), `16 MB` L3 + `10 MB` SLC | **4-lane UFS 4.1** *(2× seq. BW, −40% load time!)* | NeuroPilot (GenAI Engine 2.0), LiteRT NeuroPilot |
| **Google Tensor G5** *(Pixel 10)* | TSMC 3 nm | **4th-gen Edge TPU** (Matryoshka + PLE HW opts) | **Imagination PowerVR DXT-48-1536** (Vulkan 1.4) | LPDDR5X | UFS 4.0/4.1 | LiteRT / LiteRT-LM (Gemini Nano, mostly closed) |
| **Samsung Exynos 2500** | 3 nm GAA | `24K MAC` (**59 TOPS**, General + Sync) | Xclipse 950 (AMD RDNA 3/3.5) | Quad-ch LPDDR5X | UFS 4.0/4.1 | Samsung ENN / LiteRT / Vulkan |
| **Samsung Exynos 2600** *(Thetis, Dec 2025)* | **2 nm GAA (SF2)** + **HPB** | `32K MAC` (`+113%` GenAI vs 2500) | Xclipse 960 (**AMD RDNA 4**, 1,792 shaders @ `980 MHz`) | Quad-ch LPDDR5X | UFS 4.1 | Samsung ENN / LiteRT / Vulkan (ENSS) |
| **Rockchip RK3588** *(SBC/Edge)* | 8 nm | RKNPU (**6 TOPS** INT8) | Mali-G610 MP4 | `64-bit` LPDDR4X/5 (`~34–51 GB/s`) | PCIe 3.0 x4 NVMe / eMMC | `rknn-llm` (closed blob), `ezrknn-llm`, Linux `rocket` + Mesa `Teflon` |
| **NVIDIA DGX Spark (`GB10`, `sm_121`)** | 3 nm | Blackwell Tensor Cores (**1 PFLOP** sparse FP4) | Integrated Blackwell (shared pool) | 128 GB LPDDR5X `256-bit` **`273 GB/s`** | NVMe + `200 Gbps` ConnectX-7 | vLLM (`#40082`), SGLang, TRT-LLM, `llama.cpp`, Hyperflare |
| **NVIDIA Jetson AGX Thor (`T5000`, `sm_110`)** | 4N/Blackwell | **2,070 FP4 TFLOPS** sparse (`96` 5th-gen TC, `40–130 W`) | Integrated Blackwell (`2,560` CUDA cores) | 128 GB LPDDR5X `256-bit` **`273 GB/s`** | NVMe PCIe Gen5 | `TensorRT-Edge-LLM`, vLLM, SGLang |
| **NVIDIA GH200 / GB200** *(datacenter ref.)* | 4N | Hopper / Blackwell Tensor Cores | Discrete HBM3e (`4–8 TB/s`) | Two-pool: HBM3e + **`480 GB+` Grace LPDDR5X** | **`NVLink-C2C` `900 GB/s`** bidir coherent | vLLM, SGLang (HiCache + `SlackTier`), TRT-LLM |

*(Note: Arithmetic checks applied across vendor marketing claims — e.g., Panther Lake `128-bit × 9.6 GT/s / 8 = 153.6 GB/s`, `+12.5%` over Lunar Lake's `136.5 GB/s`; mobile quad-channel 16-bit `64-bit × 10.667 GT/s / 8 = 85.3 GB/s` theoretical ceiling.)*

---

## 1. Intel Lunar Lake / Arrow Lake / Panther Lake (`NPU 4/5 + Xe2/Xe3 iGPU + CPU`)

### 1.1 Hardware & Unified Memory Topology
- **Lunar Lake (`Core Ultra Series 2`, e.g., Ultra 7 258V):** Places **LPDDR5X-8533** (`128-bit`, **`136.5 GB/s`** peak, `16/32 GB`) **on-package** beside the compute tile to minimize trace latency and pJ/bit. Pairs Lion Cove/Skymont CPU cores with **Xe2** iGPU (Arc 140V, XMX matrix engines) and **NPU 4** (`NPU 4000`, `~40–48 TOPS` INT8).
- **Arrow Lake (`Core Ultra Series 2` desktop/H, e.g., 285K):** Disaggregated tiles using motherboard DDR5/LPDDR5X (`~96–120+ GB/s`). Lower NPU 3 budget (`13 TOPS`); LLM workloads favor the Xe iGPU or CPU.
- **Panther Lake (`Core Ultra Series 3`, 2026):** Moves compute tile to Intel 18A with **NPU 5** (`NPU 5010`, PCI ID `0xB03E`, **50 TOPS** INT8 in a smaller die area and ~`2–3 W` always-on envelope), up to 12-core **Xe3** iGPU (`Arc B390`, **120 TOPS** XMX; `~180` total platform TOPS), and off-package **LPDDR5X-9600** (`128-bit`, **`153.6 GB/s`**, `+12.5%` headroom vs LNL).

### 1.2 OpenVINO, `openvino.genai`, and **NPUW** (`Apache-2.0`)
- **Repos:** `https://github.com/openvinotoolkit/openvino` (`Apache-2.0`), `https://github.com/openvinotoolkit/openvino.genai` (`Apache-2.0`), `https://github.com/openvinotoolkit/nncf` (`Apache-2.0`).
- **NPUW (NPU Wrapper / Partitioning Compiler Pipeline):** Because Intel NPUs require static compiled subgraphs and hit memory/op limits on full monolithic LLMs, OpenVINO wraps execution via **NPUW** across `HETERO:NPU,GPU,CPU` and `AUTO`:
  - **`HOST_ROUTED` MoE Subgraph Execution (PR `#49953`, commit `a241057`):** *"[NPUW] Enable MoE (GPT-OSS-20B) on NPU - HOST_ROUTED"* — transitions dynamic Mixture-of-Experts routing into host-routed partitioned subgraph dispatch so static NPU expert fragments execute cleanly alongside host-side routing and fallback experts without graph recompilation storms. **Directly mirrors Harmony's AP-orchestrated DSP + `host_offload_bitmap` Tier-2 design.**
  - **Key NPUW Configuration Knobs:**
    - `NPUW_WEIGHTS_BANK`: Centralized deduplicated parameter repository shared across host and NPU during online compilation; prevents `2×–3×` host RAM expansion when compiling partitioned group-quantized LLM weights (critical analog to keeping Harmony's `rpcmem` Tier-1/Tier-2 **strictly exclusive**).
    - `NPUW_FOLD`, `NPUW_DQ`, `NPUW_FUNCALL_FOR_ALL`: Function-call folding of repeated Transformer decoder layers! Compiles **1 unique decoder-layer subgraph** and invokes it `L` times with different bound weight bank pointers — slashes compilation time & binary memory bloat by `L×`.
    - `NPUW_ONLINE_PIPELINE`: Enables inline layout/fusion passes by default; setting `NPUW_ONLINE_PIPELINE=NONE` bypasses online passes to accept non-standard formats (e.g., `u2` 2-bit groupwise quantization) at lower raw `tok/s`.
    - **KV-Cache Management:** Block-based KV cache integrated into the NPUW LLM pipeline alongside compressed/quantized KV properties (`NPUW_QUANTIZE_Q`).
- **Dynamic Shapes vs Static NPUs:** `intel_cpu` and `intel_gpu` plugins JIT-compile dynamic shapes via OpenVINO *Snippets*, while the NPU plugin relies on padded/bucketed static shapes managed by `openvino_genai::LLMPipeline`.
- **Zero-Copy Remote Tensors (`ov::RemoteContext` / `ov::RemoteTensor`):** Eliminates hidden `std::memcpy` bounces across CPU/iGPU/NPU driver contexts by importing hardware handles directly over **Level Zero** / **OpenCL**: `DMA-BUF` FDs on Linux and `NT Handles` on Windows. Same concept as SM8850's `rpcmem_alloc2` + `FASTRPC_MAP_FD` (`ION_HOST_PTR` for Adreno OpenCL).

### 1.3 `NNCF` Quantization for Intel NPU (`Apache-2.0`)
- Standard NPU LLM path is **weight-only `W4A16`** (FP16/BF16 activations, no calibration set required for basic compression):
  - **`INT4` vs `NF4`:** Uniform 4-bit integer vs normal-quantile `NF4` lookup mapping.
  - **`SymW4` (`--sym`):** Symmetric quantization is required/strongly preferred for peak Intel NPU throughput (avoids zero-point subtraction overhead in MAC arrays — analogous to Harmony's LUT-free planar `W4_G64` symmetric unpack hitting `320 GB/s` vs `vgather` LUT `16.6–22.7 GB/s`).
  - **Channel-wise (`--group-size -1`) vs Group-wise (`--group-size 128`):** Channel-wise gives peak NPU speed on `≥7B` models; `g=128` is recommended for `≤4B–5B` models to avoid perplexity spikes (`optimum-cli export openvino --weight-format int4 --sym --group-size 128 --ratio 1.0`).

### 1.4 `llama.cpp` Backends (`MIT`) & `intel/ipex-llm` (`Apache-2.0`)
- **`ggml-org/llama.cpp` OpenVINO Backend — PR `#15307`** (*"Add OpenVINO backend"*, `ggml/src/ggml-openvino`, `-DGGML_OPENVINO=ON`): Translates GGML compute graphs into OpenVINO IR; selects device via `GGML_OPENVINO_DEVICE=CPU|GPU|NPU` (not `-dev`). Validated on self-hosted CI runners including **Lunar Lake (`Intel-LNL-U7-258V`)** and **Panther Lake**. First-run NPU compilation takes minutes unless compiled blob caching is enabled.
- **`ggml-org/llama.cpp` SYCL Backend (`ggml/src/ggml-sycl`):** Targets Xe2/Xe3 iGPUs via Intel oneAPI DPC++. Flag **`GGML_SYCL_FA_DPAS`** enables XMX (`DPAS`) FlashAttention kernels directly over quantized `q4_0`/`q8_0` KV caches. Preferred over OpenVINO for multi-device / aggressive iGPU offloading.
- **Panther Lake LLM Numbers (OpenVINO 2026):** Llama 3.2 1B INT4/INT8 on NPU 5 (`~2–3 W`) delivers `30–60+ tok/s`; heavier models switch to Xe3 12-core iGPU (`~15 W+`, `120 TOPS` XMX).
- **`intel/ipex-llm` (`https://github.com/intel/ipex-llm`, `Apache-2.0`):** Official portable zip releases froze around early/mid-2025; repo shifted to maintenance mode as Intel consolidated behind OpenVINO + upstream `llama.cpp` SYCL/OpenVINO. Measured reference numbers:
  - **Lunar Lake Core Ultra 7 258V (Arc 140V iGPU, 8B Q4):** **`90–100+ tok/s`** prefill, **`14–18 tok/s`** decode.
  - **Arrow Lake Core Ultra 9 285K (iGPU):** **`14.5 tok/s`** stock → **`16.6 tok/s`** OC (`~0.21 tok/J`).

### 1.5 Memory Bandwidth Contention Telemetry (`Agent.xpu`, `arXiv:2506.24045`)
- **Paper:** *Agent.xpu: Efficient Scheduling of Agentic LLM Workloads on Heterogeneous SoC* (Wei et al., `https://arxiv.org/abs/2506.24045`, Jun 2025).
- **Finding on Intel Core Ultra / Lunar Lake:** Running background proactive monitoring (e.g., NPU vision/embeddings) alongside interactive foreground LLM decode causes **asymmetric DDR memory bandwidth contention**. Aggregate utilization saturates **`85–90%`** of `136.5 GB/s` (`~115–125 GB/s`), while heavy concurrent iGPU 3D/video traffic degrades LLM decode `tok/s` by **`20–40%`** due to memory-controller queue backup and DRAM row-buffer page misses.
- **Mechanisms:** Heterogeneous Execution Graph (**HEG**) affinity mapping, decoupled prefill/decode elasticity across NPU/iGPU/CPU, and fine-grained kernel preemption.

---

## 2. Mobile & Edge SoCs (Non-Apple)

### 2.1 Qualcomm Snapdragon (`X Elite / X2 Elite / 8 Elite / 8 Elite Gen 5 SM8850`, Hexagon `v73/v79/v81`)

- **Snapdragon X2 Elite & X2 Elite Extreme (2025–2026 WoA AI PCs):** Scales Hexagon v81 to **80 TOPS** (up to **85 TOPS** INT8 on top SKUs) with native `INT2`, `INT4`, `INT8`, `INT16`, `FP8`, `FP16`. Standard X2E uses a `128-bit` LPDDR5X-9523 bus (**`152 GB/s`**); **X2 Elite Extreme (`X2E-96-100` / `X2E-94-100`)** widens to **`192-bit` LPDDR5X-9523 (`228 GB/s`)** — **`3.0×`** our smartphone `SM8850`'s measured `75.36 GB/s` uDMA ceiling! Harmony's Hexagon v81 ASM kernels transfer directly to `X2E` if an unsigned PD / Windows FastRPC shim exists.

#### Ecosystem Runtimes, Exact PRs & Licenses

| Project / Repo | Canonical URL | License | Key 2025–2026 PRs / Mechanics / Measured Numbers |
|---|---|---|---|
| **PyTorch ExecuTorch** | `https://github.com/pytorch/executorch` | `BSD-3-Clause` | QNN HTP backend added **`SM8850` → Hexagon `v81`** schema (`qc_schema.py`, commit `2ebed8855c10`, tracking issue `#15986`). Exports `.pte` + QNN context `.bin` via `torch.export` using `16a4w` & `16a4w_block` recipes. Foundation for EuroSys '27 KV-reuse paper (`arXiv:2609.34727`) on SM8850 v81. |
| **Google AI Edge LiteRT-LM** | `https://github.com/google-ai-edge/LiteRT-LM` | `Apache-2.0` *(NPU blobs proprietary, app-bound!)* | Successor to TFLite for GenAI; `.litertlm` model bundles across CPU/GPU/NPU. Uses QAIRT/QNN delegate on SM8850 and **LiteRT NeuroPilot Accelerator** on MediaTek (`20–40+ tok/s` on 1B–3B 4b/8b bundles). Note: Qualcomm & MediaTek dispatch libraries **cannot be redistributed standalone** — must be bundled inside an app. |
| **NexaSDK** | `https://github.com/NexaAI/nexa-sdk` | `Apache-2.0` core *(NPU plugin gated via `NEXA_TOKEN`)* | NPU-first wrapper targeting Hexagon, Apple ANE, Intel NPU. Commercial distribution of vendor NPU backend requires enterprise agreement. `40–92+ tok/s` on 350M–1B SLMs on 8 Elite. |
| **Cactus Compute** | `https://github.com/cactus-compute/cactus` | **Dual / Commercial threshold** *(check branch `LICENSE`!)* | Ultra-compact (`<30 MB`) C++ mobile/wearable engine with custom kernels down to 2-bit; free for small/individual use, paid commercial license above revenue/user thresholds (parts of companion tooling are `MIT`). |
| **Alibaba MNN** | `https://github.com/alibaba/MNN` | `Apache-2.0` | Dedicated QNN Hexagon backend (`-DMNN_HEXAGON=ON`), OpenCL/Vulkan GPU, hand-tuned ARMv8.2+ NEON/FP16 & RVV assembly, hybrid CPU+GPU+NPU scheduling. `30 to hundreds tok/s` on 0.3B–1.5B W4A16 QAT models. |
| **PowerInfer / PowerInfer-2 / SmallThinker** | `https://github.com/SJTU-IPADS/PowerInfer` | `MIT` *(engine)* | **PowerInfer-2** (`arXiv:2406.06282`): neuron-cluster NPU (dense) + CPU (sparse) + flash I/O pipelining → **`11.68 tok/s`** on **47B MoE** on smartphone! **SmallThinker** (`arXiv:2507.20984`): natively trained `4B-A0.6B` (~1 GB) & `21B-A3B` (~8 GB) with **pre-attention router** prefetching from storage during attention → **`>20 tok/s`** Q4_0 on consumer CPU. |
| **MLC-LLM** | `https://github.com/mlc-ai/mlc-llm` | `Apache-2.0` | TVM-compiled OpenCL/Vulkan targeting Adreno GPU (`20–40+ tok/s` 1–3B, `5–10 tok/s` 7–8B Q4 on flagship Snapdragon). No upstream bare-metal Hexagon v81 HMX ASM path. |
| **Qualcomm AI Hub Models** | `https://github.com/qualcomm/ai-hub-models` | `BSD-3-Clause` | Pre-compiled `SM8850` / `v81` recipes & **Genie / GenieX** sequential LLM streaming over QAIRT. |
| **Qualcomm AIMET** | `https://github.com/qualcomm/aimet` | `BSD-3-Clause` | **LPBQ**, **SeqMSE**, **SpinQuant**, ONNX `bfloat16` `QuantizationSimModel` (2025–2026 updates). |

#### Low-Level Hexagon / `libcdsprpc` / VTCM / HMX Compiler & Reverse-Engineering Repos

| Repository | URL | License | Significance for Harmony (`SM8850` v81) |
|---|---|---|---|
| **`qualcomm/hexagon-mlir`** *(NEW major find!)* | `https://github.com/qualcomm/hexagon-mlir` | **`BSD-3-Clause`** | Official open-source MLIR compiler lowering **Triton kernels & PyTorch** directly to **HVX, HMX, VTCM/TCM, and DMA** across **`v73, v75, v79, v81`**. Prime clean-room reference for v81 HMX/DMA lowering idioms! |
| **`xwhzz/tilelang-hexagon`** | `https://github.com/xwhzz/tilelang-hexagon` | Open-source *(verify repo `LICENSE`)* | Community TileLang DSL backend emitting Hexagon `v79`/`v81` explicit VTCM, HMX (`hmx.h`), and HVX kernel code with thread-locking contexts. |
| **`ggml-org/llama.cpp` Hexagon/FastRPC** | `https://github.com/ggml-org/llama.cpp` | `MIT` | **PR `#12326`** (Hexagon/QNN backend) + **Discussion `#26227`** (FastRPC AP–cDSP split RFC comparing shared `ion-mempool` vs per-buffer mapping overhead — validates Harmony's slab-mapped `rpcmem` architecture!). |
| **`qualcomm/toolchain_for_hexagon`** | `https://github.com/qualcomm/toolchain_for_hexagon` | Apache-2.0 w/ LLVM exceptions | Official open-source LLVM/Clang cross-toolchain (`hexagon-unknown-linux-musl`); containerized by `snapdragon-toolchain` (we already run `v0.8`). |
| **`qualcomm/fastrpc`** | `https://github.com/qualcomm/fastrpc` | `BSD-3-Clause` | Userspace AP↔cDSP transport (`libcdsprpc.so`, `cdsprpcd` daemon, unsigned PD launch & `FASTRPC_MAP_FD`). |
| **`geohot/open-hexagon`** | `https://github.com/geohot/open-hexagon` | Open-source *(historical)* | Early independent Clang/linker reverse-engineering effort outside Qualcomm's locked SDK. |

### 2.2 MediaTek Dimensity 9400 / 9500 (`NPU 890 / 990`, NeuroPilot)
- **Dimensity 9400 (`NPU 890`):** Rebranded from legacy "APU" to NPU; supported W4A8, LoRA on-device, and speculative decoding via NeuroPilot.
- **Dimensity 9500 (`TSMC N3P`, ~30B transistors, late 2025 / 2026 flagships):**
  - **CPU/Cache:** All-Big-Core (`1× C1-Ultra 4.21 GHz [2 MB L2]` + `3× C1-Premium 3.50 GHz [1 MB L2]` + `4× C1-Pro 2.70 GHz [512 KB L2]`, **`16 MB L3 + 10 MB SLC`**).
  - **NPU 990 (`Generative AI Engine 2.0`):** Dual-NPU architecture integrating **compute-in-memory (CiM)** for always-on low-power agentic AI, rated at **100 TOPS**. Introduces **native hardware BitNet 1.58-bit ($\{-1,0,+1\}$) acceleration**, slashing peak NPU power by **`33%`** (alongside standard **W4A8**). Reports **`+100%` faster 3B LLM output** over NPU 890 and `128K`-token context.
  - **Memory & Storage (Key Architectural Lesson vs `SM8850`!):** Pairs `LPDDR5X-10667` (`85.3 GB/s` theo.) with the **industry's first 4-lane UFS 4.1 interface**, **doubling** sequential read/write bandwidth over 2-lane UFS 4.1 (`~7 GB/s` class vs our Redmagic 11 Pro's `3.55 GB/s` 1.18 MB QD8!) and cutting large-model cold load time by **`40%`**. Future `4-lane UFS 4.1` Android flagships immediately halve cold MoE expert miss latency (`341 µs → ~170 µs`!).
  - **Software:** NeuroPilot SDK + **LiteRT NeuroPilot Accelerator** (unified ground-up AOT + on-device compiler replacing legacy TFLite delegates; app-bound proprietary blob license).

### 2.3 Google Tensor G4 / G5 (Edge TPU + Imagination DXT)
- **Tensor G5 (`TSMC 3 nm`, Pixel 10):** Migrated off Samsung Foundry & Arm Mali to **Imagination PowerVR DXT-48-1536** GPU (Vulkan 1.4 / OpenGL ES 3.2; efficiency-first, weaker raw compute than Adreno 840v2) + **4th-gen Google Edge TPU**.
- **Edge TPU Architectural Lesson:** Co-designed specifically for **Matryoshka Transformer Architecture** (nested sub-models) and **Per-Layer Embeddings (PLE)** (storing per-layer token lookup vectors off-accelerator — conceptually identical to **DeepSeek/Qwen4 Engram** conditional memory tables!) running Gemini Nano via LiteRT. Closed third-party compiler ecosystem makes custom bare-metal kernels impossible.

### 2.4 Samsung Exynos 2500 / 2600 (Xclipse RDNA + NPU)
- **Exynos 2500 (`3 nm GAA`):** Deca-core w/ Cortex-X925, **Xclipse 950** (AMD RDNA 3/3.5), `24K MAC` NPU (**59 TOPS**, split across General + Synchronous NPU pipelines).
- **Exynos 2600 (*Thetis*, announced Dec 2025, `2 nm GAA SF2`):**
  - Industry's first `2 nm` mobile SoC; introduces **Heat Path Block (HPB)** placed directly adjacent to PoP DRAM to lower thermal resistance during sustained memory-bound workloads — directly validating that sustained LPDDR5X bandwidth heating is a primary mobile LLM bottleneck!
  - Deca-core ARMv9.3 (`1× C1-Ultra 3.8 GHz + 3× C1-Pro 3.25 GHz + 6× C1-Pro 2.75 GHz`), **Xclipse 960** (**AMD RDNA 4**, 8 WGPs / `1,792` shaders @ `980 MHz`, `~2×` compute of Xclipse 950, ENSS neural supersampling), **`32K MAC` NPU** (`+113%` GenAI throughput over Exynos 2500), quad-channel LPDDR5X, UFS 4.1.

### 2.5 Rockchip RK3588 (and RK3576) — Low-Cost SBC Contrast
- **Hardware:** `6 TOPS` 3-core INT8 NPU (Orange Pi 5 / Radxa Rock 5).
- **Official (`https://github.com/airockchip/rknn-llm`) & Community (`https://github.com/Pelochus/ezrknn-llm`):** Compiles HF LLMs to `.rkllm` (`W8A8` fastest, `W4A16` tightest RAM). **Measured:** `1.5B–1.7B` models (`Qwen2.5-1.5B`) hit **`15–25+ tok/s`** decode on NPU vs slow CPU fallback. Userspace runtime (`librknnrt.so`) uses a **proprietary restrictive EULA**.
- **Open-Source Reverse Engineering:** Tomeu Vizoso et al. created the mainline Linux **`rocket` DRM accelerator driver** + **Mesa Gallium3D `Teflon`** (`libteflon.so` TFLite external delegate). Great for INT8 CNNs, but complex LLM transformer graphs still fall back to closed `rknn-llm` blobs due to operator coverage gaps — underscoring how fortunate `SM8850` is to support **unsigned CDSP PDs + bare-metal `hexagon-clang` HVX/HMX ASM**!

---

## 3. NVIDIA Unified-Memory & Beyond-Hyperflare Systems

*(Companion doc [HYPER_INFERENCE_RESEARCH_2026.md](file:///docs/HYPER_INFERENCE_RESEARCH_2026.md) §1 already dissected `NVIDIA/hyperflare-inference`. Below covers the rest of the NVIDIA unified-memory hardware and upstream serving PRs.)*

### 3.1 Single-Pool LPDDR5X: DGX Spark (`GB10`) & Jetson AGX Thor (`T5000`)
- **DGX Spark (`GB10`, `sm_121`, `$4,699–$6,950`):** `128 GB` unified LPDDR5X (`256-bit`, **`273 GB/s`**), **1 PFLOP** sparse FP4, dual `200 Gbps` ConnectX-7 NICs (up to 4-node cluster).
  - *Measured single-stream vs batched decode (NVFP4 / Q4):* Llama 3.1 8B **`40–43 tok/s`** (c=1; `500–2,000+` prefill; `900+ tok/s` batched); 27–35B dense **`10–12 tok/s`**; sparse **MoE NVFP4 w/ MTP** **`25–60+ tok/s`**; 70–80B NVFP4 **`4–6 tok/s`**; 120B+ (`gpt-oss-120b` / Mistral Large 123B) **`2–2.5 tok/s`**.
  - *Physics scaling check vs `SM8850`:* `GB10` has `273 / 75.36 = 3.62×` our `SM8850` uDMA bandwidth — its `~60 tok/s` NVFP4 A3B single-stream rate implies `~16.6 tok/s` *before* UFS misses / Tier-2 overhead on `SM8850`, closely matching our real-silicon roofline!
- **Jetson AGX Thor (`T5000`, `sm_110`, `40–130 W`):** `128 GB` LPDDR5X (`256-bit`, **`273 GB/s`**), **`2,070 FP4 TFLOPS`** sparse (`1,035 FP8`), `2,560` CUDA cores, `96` 5th-gen Tensor Cores, `14-core` Arm Neoverse-V3AE (`2.6 GHz`), JetPack 7.x.
  - **`NVIDIA/TensorRT-Edge-LLM`** (`https://github.com/NVIDIA/TensorRT-Edge-LLM`, **`Apache-2.0`**): Zero-Python C++ embedded runtime supporting **tree-based MTP, DFlash speculative decoding, NVFP4, and KV-cache reuse**.
  - *Measured Thor benchmarks:* Llama 3.1 8B **`~41 tok/s`** (c=1) / **`~150 tok/s`** (c=8); `Qwen3-30B-A3B` NVFP4 **`~61 tok/s`** (c=1) / **`226–242 tok/s`** (c=8); `Qwen3.6-27B` MLPerf Edge Agentic (23.5K multi-turn ctx, NVFP4 + KV reuse) **`52.33 tok/s`**; `gpt-oss-120b` (`llama.cpp`) **`9–21 tok/s`**.

### 3.2 Two-Pool Coherent C2C: `GH200` / `GB200` vs Single-Pool LPDDR5X
- **NVLink-C2C (`900 GB/s` bidirectional coherent)** links Grace CPU's **`480 GB+` LPDDR5X** directly to Hopper/Blackwell's **`4–8 TB/s` HBM3e** (`14×` faster than PCIe Gen5 x16 `~64 GB/s`!).
- **Why offloading behaves oppositely vs `SM8850`:** On `GH200`, offloading multi-turn KV caches to Grace LPDDR5X yields **`2×` faster TTFT with zero throughput loss** because HBM3e and Grace LPDDR5X have **disjoint memory controllers**. On `SM8850` (and `GB10`/`LNL`), Tier-1 DSP VA and Tier-2 host `rpcmem` sit on the **exact same physical LPDDR5X channels** — copying an expert from Tier-2 to Tier-1 costs `3×` physical DRAM traffic (`read T2 + write T1 + uDMA read T1`).

### 3.3 Exact Engine PRs & MoE Offloading Infrastructure (Beyond Hyperflare)
- **`ggml-org/llama.cpp` (`MIT`) — Landmark Host-RAM MoE Cache + Hybrid CPU-Miss PRs (`am17an`, Nov 2026):**
  - **PR `#29887`** (`llama: add a GPU cache for MoE experts kept in host memory`): Adds `--moe-cache-mib` (`moe_cache_size` in `llama_context_params`).
  - **PR `#30966`** (`llama_moe_cache: run missed experts on CPU, add tuning script`, build `b12191`+): Adds **`--moe-cache-cpu-share F`** (`moe_cache_cpu_share`) + **`scripts/moe-cache-tune.py`**. On a device cache miss, fraction **`F`** executes **in-place on CPU** while `1−F` is uploaded into the device cache! Community measurements: GTX 1080 Ti jumped **`21.0 → 49.7 tok/s` (`2.37×`)** vs no cache, and up to `~2×` over static `--n-cpu-moe` across RTX 3070/3090/5090.
- **`vllm-project/vllm` (`Apache-2.0`):**
  - **PR `#40082`** (*"Integrate flashinfer b12x MoE and FP4 GEMM kernels for SM120/121"*): Core Blackwell `GB10` NVFP4 MoE kernel support.
  - **Hybrid SSM+Attention Manager (`Qwen3-Next` / `LMCache`):** Tunes logical block sizes so full-attention KV blocks and Mamba/Gated-DeltaNet recurrent state snapshots share uniform physical memory partitions; **`--mamba-cache-mode align`** snaps recurrent state checkpoints strictly to KV block boundaries for zero-fragmentation multi-turn prefix caching.
- **`sgl-project/sglang` (`Apache-2.0`):** RadixAttention + **HiCache** (hierarchical multi-tier prefix store), **`SlackTier`** (`arXiv:2611.13413`) NVMe Engram offloading inside decode CUDA graphs. Expert-granular CPU-GPU MoE offloading tracked in **Issue `#11425`** (KTransformers RFC), **Issue `#14233`** (expert-granular offload RFC), and fork **`kvcache-ai/sglang#2139`**.
- **`NVIDIA/TensorRT-LLM` (`Apache-2.0` / NVAIE commercial):** **AutoDeploy** pattern-matches MoE/SSM/RoPE graphs without manual AOT engine building. *Caution noted in issues:* `--cpu-offload-gb` can trigger routing/tensor corruption when splitting fused NVFP4 MoE kernels across host/device boundaries; unified-memory single-pool execution avoids the bug.

---

## 4. 2025–Dec 2026 Academic Systems Literature

*(All arXiv IDs, DOIs, and OpenReview IDs verified directly via live search. Papers already dissected in `HYPER_INFERENCE_RESEARCH_2026.md` are cross-referenced concisely rather than repeated.)*

### 4.1 Heterogeneous NPU + GPU + CPU Unified-Memory LLM Inference

| Paper | ID / Venue | Core Mechanism | Measured Speedup / Efficiency | Harmony (`SM8850`) Relevance |
|---|---|---|---|---|
| **Dynamic Flow, Static Graph** *(Huang et al.)* | [`arXiv:2609.34727`](https://arxiv.org/abs/2609.34727) · **EuroSys 2027** | Reconciles dynamic KV reuse with static NPU graphs (**ExecuTorch** on **8 Elite v79 & SM8850 v81**!): intra-graph selective recomputation, DP chunk merging (min padding), tree-hash-semantic hybrid KV cache, **2D I/O-compute pipeline**. | **`40–60%` TTFT reduction** vs no-reuse / naive prefix caching on live SM8850 silicon. | **HIGH (`TEST`):** Directly validated on our exact v81 chip! |
| **Sereno** *(SJTU-IPADS)* | **OSDI '26** *(USENIX proceedings)* | Exposes mobile NPU hardware QoS hogging (`+153%` foreground UI jank, background LLM drops only `1–1.6%`). Repurposes **speculative decoding boundaries as fine-grained bandwidth yield points**. | **`−92.6%` max (`−58.5%` avg) UI jank**; **`+67.9%` max (`+26.4%` avg) throughput** from reduced thrashing (`6.2%` vs vanilla SD). | **HIGH (`TEST`):** Directly solves SM8850's measured `78–83%` uDMA priority hogging in `--serve` mode! |
| **ShadowNPU** | [`arXiv:2508.16703`](https://arxiv.org/abs/2508.16703) · **ACM MobiSys** | `shadowAttn`: NPU runs low-bit **pilot compute** for token importance; only top indices offload to CPU/GPU high-precision sparse attn. Graph bucketing + head-wise NPU–CPU/GPU pipeline + per-head sparsity ratios. | **`6.9×`** attention speedup, **`4.5×`** E2E speedup, **`7.7×`** energy cut (`~0.4 pp` acc loss). | **HIGH (`TEST`):** Maps naturally to Qwen4's native QSA indexer + HMX/CPU overlap! |
| **Agent.xpu** *(Wei et al.)* | [`arXiv:2506.24045`](https://arxiv.org/abs/2506.24045) · Jun 2025 | Heterogeneous Execution Graph (HEG) affinity mapping + bandwidth-aware preemption for concurrent agentic LLM tasks on Intel Lunar Lake (NPU+iGPU+CPU). | Eliminates severe foreground latency spikes under `85–90%` DDR saturation. | **MEDIUM:** Informs background agent throttling alongside `Sereno`. |
| **MobileMoE** *(Chen et al., Meta AI)* | [`arXiv:2605.27358`](https://arxiv.org/abs/2605.27358) · **NeurIPS 2026** | Sub-billion active-param on-device MoE scaling laws: moderate sparsity + fine-grained + shared experts (`MobileMoE-S`). | **`1.8–3.8×`** prefill, **`2.2–3.4×`** decode vs dense `MobileLLM-Pro` at equal INT4 RAM. | *Architecture reference* (frozen weights on Qwen4). |
| **NPUMoE** *(Benazir & Lin)* | [`arXiv:2604.18788`](https://arxiv.org/abs/2604.18788) · Apr 2026 | Bridges dynamic MoE routing with static Apple ANE shapes via offline capacity tiers, grouped expert execution, load-aware graph residency. | **`1.32–5.55×`** latency cut, **`1.81–7.37×`** energy, **`1.78–5.54×`** fewer CPU cycles. | *Lower priority:* Harmony's bare-metal ASM has **no** static graph limitation! |
| **HeteroLLM** *(Chen et al., SJTU/THU)* | [`arXiv:2501.14794`](https://arxiv.org/abs/2501.14794) · Jan/Oct 2025 | Layer- & tensor-level row-cutting and sequence-length cutting across mobile NPU + GPU (W4A16 on Snapdragon 8 Gen 3). | **`>1,000 tok/s`** float prefill; **`9.99×`** vs MLC, **`4.36×`** vs MNN. | *Prefill-only lesson:* `#62` proved Adreno 840v2 hurts decode (`68.26 < 70.19 GB/s`), only useful for compute-bound long prefill or thermal spreading. |
| **HybriMoE** | [`arXiv:2504.05897`](https://arxiv.org/abs/2504.05897) · **DAC 2025** | Built on `kTransformers`: dynamic intra-layer CPU–GPU scheduling, impact-driven inter-layer prefetching, score-based expert caching. | **`1.33×`** prefill, **`1.70×`** decode over hybrid MoE baselines. | **HIGH (`ADOPT` w/ DALI):** Dynamic intra-layer balance concept. |
| **CoServe** *(Suo et al.)* | [`arXiv:2503.02354`](https://arxiv.org/abs/2503.02354) · **ASPLOS 2025** | Collaboration-of-Experts (CoE) dependency-aware scheduling minimizing expert switches across CPU–GPU tiers under limited VRAM. | Cuts redundant multi-request expert swap thrashing. | *Multi-request serving reference.* |
| **MoE-Lightning** | [`arXiv:2411.11217`](https://arxiv.org/abs/2411.11217) · **ASPLOS 2025** | **CGOPipe** (CPU–GPU–I/O pipeline with paged weights) + **HRM** (Hierarchical Roofline Model) on memory-limited GPUs (T4 16 GB). | **`10.3×`** batch throughput on Mixtral 8×7B w/ `2–3×` less host RAM. | *Prefill/batch roofline modeling tool.* |
| **llm.npu / mllm-NPU** | [`arXiv:2407.05858`](https://arxiv.org/abs/2407.05858) · **ASPLOS** | *"Fast On-device LLM Inference with NPUs"*: chunk-level NPU graph execution + outlier mitigation on Snapdragon (`UbiquitousLearning/mllm`, `MIT`). | **`22.4×`** prefill (`>1,000 tok/s` Qwen1.5-1.8B), **`30.7×`** energy, **`32.8×`** app E2E. | *Baseline precursor* (superseded by Harmony's direct v81 ASM). |
| **Cambricon-LLM** | [`arXiv:2409.15654`](https://arxiv.org/abs/2409.15654) · **MICRO 2024** | Chiplet-based NPU + **in-flash computing NAND** for 70B on-device LLM inference. | Breaks external flash pin-bandwidth wall in custom silicon. | *Hardware-only* (future silicon horizon). |
| **HeteGen** *(Liu et al.)* | [`arXiv:2403.01164`](https://arxiv.org/abs/2403.01164) · **MLSys 2024** | Asynchronous heterogeneous CPU+GPU tensor parallelism overlapping I/O and compute. | Foundational async overlap baseline for edge offloading. | *Superseded by `HybriMoE`/`DALI`.* |
| **TwinPilots** | **SYSTOR '24** · DOI `10.1145/3688351.3689164` | Asymmetric CPU–GPU multiprocessing framework hiding data-loading overhead via balanced split execution. | Avoids idle-accelerator stalls during layer streaming. | *Conceptual precursor to Path 3.* |

*(Cross-references already in companion doc: `Tandem` `arXiv:2610.26660`, `HeteroMosaic` `arXiv:2607.12839`, `TileWeave` `arXiv:2611.00408`, `PhaseGate` `arXiv:2610.04537`, `EdgeAgent` `arXiv:2610.03394`, `Ripple` `arXiv:2611.01067`.)*

### 4.2 SSD/Flash + RAM MoE Offloading, Routing Prediction & Cache Policies

| Paper | ID / Venue | Core Mechanism | Measured Results | Intelligence Impact |
|---|---|---|---|---|
| **PagedMoE** *(Lin, Shan, Chen, Wu, Zhang)* | [`arXiv:2611.03173`](https://arxiv.org/abs/2611.03173) · Nov 2026 | **Cross-precision expert caching for SSD-resident MoE:** stores 1–8 bit precision levels as **nested prefixes of ONE shared progressive state** (binary-tree codebook). Zero cache fragmentation! Resident low-bit copy is "topped up" by reading *only* missing residual bits from SSD. | On `Qwen3.5-397B-A17B` (24 GiB cache): **`8.89` vs `6.67 tok/s`** (**`1.33×`** vs independent precision objects, **`1.56×`** vs uniform 4-bit). | **Lossless when topped up to W4**; at `2.5b` avg dynamic prefix matches GPTQ-INT4/MXFP4. |
| **MoE-CORE** | [`arXiv:2610.01950`](https://arxiv.org/abs/2610.01950) · Oct 2026 | **Non-uniform layer-wise cache capacity**, routing-history-aware replacement, and cross-layer prefetching for strict capacity caps (e.g., 84 GB appliance). | `DeepSeek-V4-Flash-W4A8`: TPOT **`38.0–44.8 ms`** vs `1,268.9 ms` baseline vLLM prefetch (`21.5 ms` w/ MTP+approx). `GLM-5.2-W4A8C8`: **`206.6–220.5 ms`** vs `5,941.5 ms`. | **Lossless** (non-uniform residency + prefetch mode); skip optional approx substitution. |
| **DALI** | [`arXiv:2602.03495`](https://arxiv.org/abs/2602.03495) · Feb 2026 | Workload-aware local-PC MoE offloading: **dynamic 0-1 integer greedy assignment**, residual-based prefetching, workload-aware cache replacement. | Decode: **`3.97×`** vs `llama.cpp`, **`2.16×`** vs `KTransformers`, **`1.48×`** vs `MoE-Lightning`, **`1.32×`** vs `HybriMoE`. Prefill: **`7.62×`**. | **100% lossless.** |
| **OLED-MoE** | [`arXiv:2609.33385`](https://arxiv.org/abs/2609.33385) · Sep 2026 | Inter-iteration locality-aware expert offloading for **diffusion LLMs (dLLMs)** using token-confidence routing stability (zero extra predictor). | Eliminates on-demand loading stalls across denoising iterations. | **100% lossless** *(niche unless Harmony runs MoE dLLM drafters)*. |
| **BuddyMoE** | [`arXiv:2511.10054`](https://arxiv.org/abs/2511.10054) · Nov 2025 | Exploits expert co-activation redundancy to substitute a **missing/unfetched expert with a resident "buddy" expert**. | Near-zero latency penalty on prefetch misses (avoids `~10 ms` PCIe stall). | **LOSSY** *(alters routing semantics → `SKIP` on strict zero-loss default!)*. |
| **MoEpic** | [`arXiv:2509.08342`](https://arxiv.org/abs/2509.08342) · Sep 2025 | **Adaptive vertical expert split:** slices experts into hot/cold neuron sub-blocks so hot segments stay pinned in scarce VRAM. | **`−37.51%` to `−65.73%` latency**; **`~50%` VRAM savings**. | **100% lossless** *(exact partial-sum reduction across slices!)*. |
| **SmallThinker** *(SJTU-IPADS)* | [`arXiv:2507.20984`](https://arxiv.org/abs/2507.20984) · Jul 2025 | Native on-device MoE (`4B-A0.6B`, `21B-A3B`) w/ **pre-attention router** triggering storage reads before attention ends. | **`>20 tok/s`** Q4_0 on consumer CPU (`~1 GB` / `~8 GB` RAM). | Lossless *only if pre-trained* (N/A to frozen Qwen4). |
| **Klotski** | [`arXiv:2502.06888`](https://arxiv.org/abs/2502.06888) · **ASPLOS** | Expert-aware multi-batch pipeline scheduling to pack heterogeneous expert compute and I/O tiles without bubbles. | Eliminates inter-batch pipeline stalls in offline/multi-stream serving. | **100% lossless.** |
| **FineMoE** | [`arXiv:2502.05370`](https://arxiv.org/abs/2502.05370) · Feb/Oct 2025 | Fine-grained expert offloading driven by prompt hints and skewed selection profiles. | **`−47%` latency**, **`+39%` expert hit rate**. | **100% lossless.** |
| **HOBBIT** | [`arXiv:2411.01433`](https://arxiv.org/abs/2411.01433) · Nov 2024 | 3-tier mixed-precision offloading (`llama.cpp` prototype, **source code never released!**): token-level low-bit (`W2`/`W4`) miss substitution by gate weight, layer-level prefetch, sequence-level multidimensional cache. | Up to **`9.93×`** decode speedup over reactive full-precision offloading. | **Slightly lossy** on low-bit cache misses; superseded structurally by `PagedMoE` (`2611.03173`)! |
| **ProMoE** | [`arXiv:2410.22134`](https://arxiv.org/abs/2410.22134) · Oct 2024 | Learned proactive expert predictor + proactive cache replacement overlapping prefetch with preceding layer compute. | **`2.20×`** avg (`3.21×` max) prefill; **`2.07×`** avg (`5.02×` max) decode. | **100% lossless** *(requires tiny per-layer predictor; compare against training-free `FATE` `2502.12224`)*. |
| **Read-ME** | [`arXiv:2410.19123`](https://arxiv.org/abs/2410.19123) · **NeurIPS** | Refactorizes dense LLMs into **router-decoupled MoE** with system co-design. | Pre-computable routing outside critical path. | *Requires model conversion / fine-tuning* (`SKIP`). |
| **AdapMoE** | [`arXiv:2408.10284`](https://arxiv.org/abs/2408.10284) · **ICCAD 2024** | Adaptive sensitivity-based dynamic `top-k` gating & caching for edge MoE. | Cuts on-demand expert load volume. | **LOSSY** *(drops routed experts → breaks JSON/tool calls; already `NO-GO`)*. |
| **PowerInfer-2** *(SJTU-IPADS)* | [`arXiv:2406.06282`](https://arxiv.org/abs/2406.06282) · Jun 2024 | Smartphone neuron-cluster I/O pipeline (dense→NPU, sparse→CPU, 4 KB flash alignment). | **`11.68 tok/s`** on 47B MoE on smartphone. | Lossless *for native ReLU/sparse models*. |
| **SiDA-MoE** | [`arXiv:2310.18859`](https://arxiv.org/abs/2310.18859) · **MLSys 2024** | Data-aware sparsity offline hash/routing oracle decoupling CPU RAM & GPU VRAM execution. | **`3.93×`** throughput, **`−72%` latency**, **`−80%` GPU VRAM** (`~1%` drop). | Minor offline-predictor miss risk if not verified exactly. |
| **SwapMoE** | [`arXiv:2308.15030`](https://arxiv.org/abs/2308.15030) · ACL 2024 | Compact pool of "virtual experts" under tunable memory budget; swaps cold experts dynamically. | `14.2 → 4.7 GiB` memory, **`~50%` latency cut** (Switch Transformer). | *Legacy baseline; superseded by `MoE-CORE`/`DALI`.* |
| **EdgeMoE** *(Yi et al.)* | [`arXiv:2308.14352`](https://arxiv.org/abs/2308.14352) · Aug 2023 | Early mobile bitwidth-tuned + prediction-pipelined MoE engine. | Foundational mobile MoE baseline. | *Superseded by `PagedMoE`/`StrataFlux`.* |
| **Pre-gated MoE** | [`arXiv:2308.12066`](https://arxiv.org/abs/2308.12066) · Aug 2023 | Moves router one layer earlier during training so expert fetch hides behind layer `L−1`. | Full overlap on single GPU. | *Impossible on frozen Qwen4* (`SKIP`). |

> **Citation Audit Note on `ELISE` / `ELIS`:** Exhaustive live arXiv search confirmed there is **no** MoE expert-caching/offloading paper named `ELISE` (the acronym refers to *ELIS: Efficient LLM Iterative Scheduling System with Response Length Predictor*, an iterative SRTF request scheduler, or the European AI network *ELISE/ELLIS*). We verified and substituted the real 2025–2026 MoE offloading works (`MoE-CORE`, `DALI`, `FineMoE`, `MoEpic`, `PagedMoE`, `OLED-MoE`).

### 4.3 Memory-Bandwidth, KV-Cache & Hybrid SSM+Attention / Engram Offloading

| Paper | ID / Venue | Core Mechanism | Measured Results | License / Repo |
|---|---|---|---|---|
| **SlackTier** *(Huang & Liu)* **★** | [`arXiv:2611.13413`](https://arxiv.org/abs/2611.13413) · Nov 2026 | *"Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines"* (**SGLang**). Exploits deterministic token-ID addressing of **Engram** tables (e.g., `203 GB` across L1 `~0.3 ms` slack vs L14 `~9.3 ms` slack). Issues *all* lookups at `t=0`, puts tiny row cache on short-slack L1, runs deep L14 **100% uncached on NVMe** inside decode CUDA graph! | **Bit-exact!** TPOT overhead **`≤1.4%`** on 4× NVMe; host RAM **`212 → 34 GiB`** (`−84%`!); reallocating saved RAM to KV cache gives **`+36%` median throughput** & p90 TTFT **`38s → 24s`**. | Built on `SGLang` (`Apache-2.0` design; clean C11 transfer). |
| **DeepSeek Engram** *(Cheng et al.)* | [`arXiv:2601.07372`](https://arxiv.org/abs/2601.07372) · Jan/Jul 2026 | *"Conditional Memory via Scalable Lookup"*: hashed $N$-gram embedding tables ($O(1)$ lookup + context-aware gating) paired with MoE. Deterministic addressing enables async prefetch over host RAM/CXL/NVMe. | Offloading `~100B`-param table to host DRAM/CXL incurs **`<3%` throughput overhead**. | [`deepseek-ai/Engram`](https://github.com/deepseek-ai/Engram) (**`Apache-2.0`** code; model license for weights). |
| **TF-Engram** *(Ma et al.)* | [`arXiv:2607.07388`](https://arxiv.org/abs/2607.07388) · Jul 2026 | Train-free SSD-backed Engram memory leveraging **Zipfian** natural-language $N$-gram hit skew (hot cache in HBM/DRAM, cold long-tail on NVMe). | Validates Zipf frequency-window caching over SSD for conditional memory. | arXiv preprint. |
| **DeltaS** | [`arXiv:2609.27470`](https://arxiv.org/abs/2609.27470) · Sep 2026 | Uses **Gated DeltaNet recurrent state drift** ($\|\Delta S\|$) as a query-agnostic signal to evict full-attention KV cache chunks in streaming video hybrids. | Training-free cooperative dual-memory eviction. | [`MaumAI-Company/DeltaS`](https://github.com/MaumAI-Company/DeltaS). *(Lossy for text → `SKIP`!)* |
| **Hybrid Dual-State PTQ Literature** *(2026)* | Multiple 2026 arXiv studies (`GDN-2`, `Stable GDN-2`, `Dual DeltaNet`, `Minima`) | Evaluates joint quantization of hybrid SSM/linear-attention (`Gated DeltaNet`/`Mamba-2`) + softmax KV. **Critical finding:** KV cache tolerates `4-bit`, whereas **linear recurrent states require `6–8 bit` (w/ error feedback) or FP16** to prevent catastrophic GSM8K/math degradation! | Preserves long-context reasoning; matches `Qwen3-Next` / `Qwen4` hybrid design. | Direct guardrail for Harmony's GDN state buffer! |
| **RetroInfer** | [`arXiv:2505.02922`](https://arxiv.org/abs/2505.02922) · **VLDB** | Treats KV cache as a vector database: attention-aware **`wave index`** + heterogeneous GPU–CPU **`wave buffer`**. | **`4.5×`** vs full attn in GPU; **`10.5–12.2×`** vs baselines out to **1M-token** CPU KV. | Clean sparse-retrieval complement to QSA indexer. |
| **KVLink** | [`arXiv:2502.16002`](https://arxiv.org/abs/2502.16002) · Feb 2025 | Precomputes independent RAG document KV caches and bridges positional shifts via **trainable "link tokens"**. | **`−96%` TTFT**, **`+4%`** avg QA accuracy. | *Needs fine-tuned link tokens* (`SKIP` on frozen Qwen4). |
| **ShadowKV** | [`arXiv:2410.21465`](https://arxiv.org/abs/2410.21465) · **ICML 2025 Spotlight** | Low-rank key cache + offloaded value cache with sparse chunk reconstruction. | **`6×`** larger batch, **`3.04×`** decode throughput on A100, lossless. | [`ByteDance-Seed/ShadowKV`](https://github.com/ByteDance-Seed/ShadowKV) (`Apache-2.0`). |
| **DuoAttention** *(MIT Han Lab)* | [`arXiv:2410.10819`](https://arxiv.org/abs/2410.10819) · Oct 2024 | Separates **Retrieval Heads** (full KV) from **Streaming Heads** (sink + constant window). | Memory **`2.55×`** (MHA) / **`1.67×`** (GQA); decode **`2.18×`** / **`1.50×`**; prefill **`1.73×`** / **`1.63×`**. | *Slightly lossy if head profile misclassifies needle task.* |
| **InfiniGen** | [`arXiv:2406.19707`](https://arxiv.org/abs/2406.19707) · **OSDI 2024** | Speculates layer `L` critical KV entries using layer `L−1` hidden states + partial SVD projections to prefetch from CPU. | **`5.28–5.79×`** over FlexGen/H2O CPU-offload baselines. | Already leveraged conceptually in Harmony KV prefetch (`#7`). |
| **Quest** | [`arXiv:2406.10774`](https://arxiv.org/abs/2406.10774) · **ICML 2024** | Query-aware page-level min/max key digests selecting critical KV pages at decode time. | **`7.03×`** self-attn, **`2.23×`** E2E latency reduction. | Qwen4's native QSA `top_k=2048` indexer provides exact trained version. |
| **ArkVale** *(Chen et al.)* | **NeurIPS 2024** · OpenReview [`4oAt5L4lYe`](https://openreview.net/forum?id=4oAt5L4lYe) *(no arXiv ID!)* | **Recallable** page-based GPU–CPU KV eviction using cuboid bounding-volume digests as landmarks; recalls evicted pages asynchronously when query shifts. | Preserves HotpotQA/NarrativeQA accuracy where permanent eviction fails. | [`PKU-SEC-Lab/ArkVale`](https://github.com/PKU-SEC-Lab/ArkVale). |
| **Samba / Jamba / Mamba** | [`2406.07522`](https://arxiv.org/abs/2406.07522) / [`2403.19887`](https://arxiv.org/abs/2403.19887) / [`2312.00752`](https://arxiv.org/abs/2312.00752) | Foundational hybrid SSM + sliding-window/full attention architectures motivating dual KV+state serving managers. | Sub-quadratic memory growth for unlimited context. | Direct lineage of `Qwen3-Next` → `Qwen4`. |

### 4.4 Speculative Decoding on Edge / Heterogeneous / MoE Hardware

| Paper | ID / Venue / Repo | Mechanism | Measured Speedup / Acceptance | Exact / Lossless? |
|---|---|---|---|---|
| **DFlash** *(Z Lab)* | [`arXiv:2602.06036`](https://arxiv.org/abs/2602.06036) · **ICML 2026** · [`z-lab/dflash`](https://github.com/z-lab/dflash) (`MIT`) | **Parallel block-diffusion drafter** conditioned on target internal hidden features — generates an entire token block in **1 forward pass** instead of `K` autoregressive steps! | **`>6×`** lossless speedup (`2.5×` over EAGLE-3 on GPU benchmarks). | **100% lossless** (standard target verification). |
| **DFlash 2** *(Inco AI + Z Lab)* | Aug 18, 2026 · [`inco.ai/blog/dflash2/`](https://inco.ai/blog/dflash2/) · `z-lab/dflash` | Adds **two-tap grouped dynamic convolutions** + **low-rank candidate path selector** to fix representation decay & token clashes at the tail of drafted blocks (e.g., `Qwen3.8-27B-DFlash2`). | **`+16–25%`** acceptance length over DFlash for `~1%` draft latency; **`3.0–3.43×`** lossless decode speedup. | **100% lossless.** |
| **EAGLE-3** | [`arXiv:2503.01840`](https://arxiv.org/abs/2503.01840) · **NeurIPS** · [`SafeAILab/EAGLE`](https://github.com/SafeAILab/EAGLE) (`Apache-2.0`) | Training-time test autoregressive feature-level drafter scaling with data; feeds multi-layer fused target features. | Up to **`6.5×`** over vanilla AR (`1.4×` over EAGLE-2). | **100% lossless.** |
| **HeteroSpec** | [`arXiv:2505.13254`](https://arxiv.org/abs/2505.13254) · **ACL 2026** | Quantifies real-time context predictability via **cumulative meta-path top-$K$ entropy**, partitioned via CART decision trees to **adapt draft depth/tree width dynamically per step**. | **`4.24–4.26×`** decoding speedup over baselines, training-free. | **100% lossless!** |
| **MoE-Spec** *(F&M + Meta Reality Labs)* | [`arXiv:2602.16052`](https://arxiv.org/abs/2602.16052) · Feb 2026 | Attacks **MoE verification expert explosion** by imposing a layer-wise **expert budget `B`** across the draft tree, ranking experts by aggregated routing probs and truncating/substituting tail experts. | **`+10–30%`** throughput (`15–45%` max) over EAGLE-3. | **LOSSY!** *(Alters target verification semantics!)* |
| **sd.npu** *(PKU/BUPT)* | [`arXiv:2510.15312`](https://arxiv.org/abs/2510.15312) · Oct 2025 | Pipelined mobile NPU execution hiding decode-graph load behind chunked prefill + NPU-centric speculative decoding for RAG workloads. | **`1.06–3.81×`** speedup, **`1.07–4.71×`** energy reduction. | **100% lossless.** |
| **QSpec** | [`arXiv:2410.11305`](https://arxiv.org/abs/2410.11305) · **EMNLP 2025** | Reuses same weights & KV cache across **low-bit joint quant draft (`W4A4`)** and **weight-only high-bit verify (`W4A16`)** with zero retraining. | **`1.64–1.80×`** vs high-precision baseline; **`1.55×`** in batching. | **100% lossless** *(target is `W4A16`)*. |
| **SpecExec** | [`arXiv:2406.02532`](https://arxiv.org/abs/2406.02532) · Jun 2024 | Massively parallel draft-tree cache validating up to **20 tokens/pass** to amortize DRAM/SSD weight-offloading transfers on consumer PCs. | **`4–6 tok/s`** (4-bit) / `2–3 tok/s` (16-bit) on 50B+ dense models w/ RAM offload. | **100% lossless** *(great for dense, watch MoE union explosion!)*. |
| **Lookahead Decoding** | [`arXiv:2402.02057`](https://arxiv.org/abs/2402.02057) · **ICML 2024** | Jacobi-iteration parallel n-gram drafting with **zero auxiliary draft model**. | **`2.66–6.26×`** on structured/repetitive code/math workloads. | **100% lossless** *(high FLOP/expert-union tax on MoE)*. |

#### Architectural Analysis: Draft/Verify Placement on `SM8850` (`Hexagon v81 + Oryon 6T + Adreno 840v2`)

| Split Pattern | Why It Wins or Loses on `SM8850` | Quantitative Reality Check (`#62` Silicon) | Verdict |
|---|---|---|---|
| **Draft on CPU (`6T`) / Verify on NPU** *(SD-HC style)* | Competes on the **same LPDDR5X bus** if overlapped with NPU verify (`70.19 < 75.36 GB/s`); `DFlash 2` is only 1 tiny parallel forward pass (`~1–2 ms` on HMX `27.41 TFLOPS` vs slower on NEON!). | Only worthwhile if `DFlash 2` weights don't fit in `3.50 GiB` DSP VA (or for serial **early-kickoff** starting after layer 35 while CPU finishes nothing else). | **Situational** *(keep DFlash2 on HMX if it fits in VA; else CPU early-kickoff)* |
| **Draft on Adreno GPU / Verify on NPU** | OpenCL queue sync adds **`100.6 µs`/call** RTT, drops 3-way bus to `68.26 GB/s`, requires separate GPU layout. | Strictly worse than HMX (`27.41 TFLOPS`, `0 µs` RTT) or Oryon `6T`. | **NO-GO** |
| **★ NPU Batched Verify (Tier-1) + CPU Cold Experts (Tier-2)** | **`K=8` verify reads Tier-1 dense+hot experts once on HMX (`27.41 TFLOPS` amortizes `8×` compute for free!) while Oryon `6T` NEON `sdot` computes Tier-2 misses in-place (`1×` DRAM, zero transpose, zero `3×` copy wall)!** | `#62`: `K=8` `750` T2 exp = **`18.6–20.3 ms`** vs `52.4–54.8 ms` Path 1 copy (**`−34 ms/step`!**). Paired w/ `HeteroSpec` adaptive `K ∈ {0,2,4,8}` prevents wasting `20 ms` when entropy is high! | **★ PRIMARY ARCHITECTURE** |

---

## 5. Actionable Transfer Matrix to Harmony (`SM8850`)

> **Strictly Novel vs. `HYPER_INFERENCE_RESEARCH_2026.md` §7:** None of the 10 items below repeat `#1–#10` from the companion doc (Path 3 CPU `6T`, `FATE` UFS prefetch, `#25294` wave prefill, pre-`<think>` checkpoint, exclusive SLRU + `fadvise`, `DCVS_v3`/`PhaseGate`, 64-tok QSA KV pages, `--no-dmabuf-sync`/`ldnp`, MTP-2/3 residual re-absorption, or dual-copy HOBBIT rank 6–8).
>
> **Hard `SM8850` Constraints:** `3.50 GiB` DSP VA (`7×512 MiB`) · `9.50 GiB` safe `rpcmem` · `75.36 GB/s` uDMA `srcbypass=1` · `72.98 GB/s` Oryon `6T` · `70.19 GB/s` concurrent 2-way · `27.41 TFLOPS` HMX FP16 · `8.00 MiB` VTCM · `3.55 GB/s` UFS 4.1 (`1.18 MB` QD8 = `341.4 µs`; `4 KB` QD16 = `7.7 µs`) · **Zero intelligence loss prioritized!**

### Top 10 Truly Novel Ideas Ranked for Harmony

| Rank | Novel Idea & Source | Exact Mechanism on `SM8850` (`Qwen4-35B-A3B`) | Expected Gain / Quantitative Bound | Intelligence Risk | License | Tag |
|---:|---|---|---|---|---|---|
| **1** | **`SlackTier` Per-Layer-Deadline Engram UFS Placement** (`arXiv:2611.13413` + `2601.07372` + `2607.07388`) | Issue **all** deterministic token-ID Engram `4 KB` `O_DIRECT` reads at `t=0` of every decode/verify step (QD8–16 = `7.7–9.7 µs/row`). Dedicate a tiny Zipf frequency RAM cache **only to tight-slack early Engram layers** (`~0.2–0.3 ms` slack); run deep Engram tables (`L≥10`, `2–8 ms` slack = `200–800×` read latency!) **100% uncached on UFS 4.1**, prioritizing early reads ahead of cold MoE prefetch. | **Frees `100%` of deep-Engram host RAM** (hundreds of MB–GB shifted directly to Tier-2 MoE expert cache, cutting UFS `341 µs` misses!) at **`≤1–1.4%` TPOT cost** (bit-exact `0` extra stalls). | **ZERO** *(bit-exact gather!)* | Clean C11 (`Apache-2.0` refs) | **ADOPT** |
| **2** | **`MoE-CORE` Non-Uniform Layer-Wise Tier-1 DSP VA Allocation** (`arXiv:2610.01950` + `FineMoE` `2502.05370`) | Replace equal `3.50 GiB / 40 = 89.6 MiB/layer` Tier-1 partitioning with **offline + online routing-entropy-weighted slot counts** per layer. Low-entropy/skewed layers hit `>85%` with far fewer slots, donating scarce DSP VA bytes to flat/high-miss layers and early low-slack layers (maximizing marginal hit-rate per MiB of `3.50 GiB` VA!). | **`+5–15%` Tier-1 DSP VA hit rate** at fixed `3.50 GiB` (each `+10%` shift of `320` exp from T2→T1 cuts CPU tail by **`~0.8–1.2 ms/tok`**; shifts from UFS→T2 save **`~10.9 ms`** per `32` avoided misses!). | **ZERO** *(exact weights, placement only)* | Clean C11 (`Apache-2.0`) | **ADOPT** |
| **3** | **Promotion-Amortized `moe_cache_cpu_share` + Per-Phase `F` Tuner** (`llama.cpp#30966` + `DALI` `2602.03495` + `HybriMoE` `2504.05897`) | Implement explicit break-even rule for Tier-2→Tier-1 promotion: because concurrent `70.19 < 75.36 GB/s` solo uDMA, **never offload a Tier-1 hit to CPU** (`−6.9%` BW!). On Tier-2 hits, compute in-place on CPU (`24.8–29.4 µs`, `1×` DRAM) by default; **only promote** (`~48 µs` `2×` extra copy) when predicted reuse before eviction satisfies **`R ≥ ⌈48 / (29.4 − 22.2)⌉ = 7–18` decode steps**, OR during prefill chunks with **`M ≥ 32–64`** tokens (HMX `27.41 TFLOPS` win). Ship an on-device sweep script modeled on `scripts/moe-cache-tune.py`. | Eliminates thrashing promotions (saves **`~48 µs`** per wasted copy) and optimizes `K=1` vs `K=8` vs prefill independently via `1` tiny lookup curve. | **ZERO** *(bit-exact integer dot)* | `MIT` concept / clean C11 | **ADOPT** |
| **4** | **`HeteroSpec` Entropy-Guided Adaptive `DFlash 2` Draft Width** (`arXiv:2505.13254`, ACL 2026) | Track **cumulative top-$K$ draft-logit entropy** on `DFlash 2`'s single parallel draft pass (plus recent acceptance EMA). Throttle verification width **`K ∈ {0, 2, 4, 8}`** per step before invoking MoE routers! Because `K=8` explodes unique Tier-2 experts **`144 → 750` (`5.2×`, `3.6 → 20.3 ms`)**, verifying `K=8` on high-entropy creative/branch tokens destroys `tok/s`. | **`+20–45%` higher realized `tok/s`** on mixed code+reasoning+chat workloads by refusing `K=8` expert-union blowups when predicted `E[accept] < 3`. | **ZERO** *(exact target verify distribution!)* | Clean C11 (`Apache-2.0`) | **ADOPT** |
| **5** | **`Dynamic Flow, Static Graph` Tree-Hash Chunked KV Reuse + 2D Pipeline** (`arXiv:2609.34727`, EuroSys 2027 — tested on **SM8850 v81!**) | Upgrade linear prefix caching to a **tree-hash multi-chunk DAG** (reusing shared tool outputs, system prompts, and RAG docs across turns) with DP chunk merging aligned to HMX FP16 tile multiples + 2D overlapped UFS-read / HMX-prefill pipeline. Start with **exact tree-hash match only** (keep semantic/selective recompute opt-in). | **`−40%` to `−60%` multi-turn / RAG TTFT** directly demonstrated on SM8850 Hexagon v81. | **ZERO** *(exact tree-hash mode)*; small if selective recompute enabled | Clean C11 (`Apache-2.0`) | **TEST** |
| **6** | **`Sereno` Speculative-Boundary Bandwidth Yield Points** (`OSDI '26` + `Agent.xpu` `2506.24045`) | When running `q4-npu --serve` with foreground Android apps active, optionally monitor display/UI contention (or `gpubusy` / frame deadline) and insert **`0.5–2 ms` yield points strictly between speculative verify / layer-group boundaries** (releasing the `78–83%` uDMA NoC dominance temporarily without dropping DSP VTCM/state). | Cuts foreground UI jank up to **`92.6%`** (`58.5%` avg) at **`~6%`** background LLM throughput cost when active (`0%` when screen idle / interactive foreground!). | **ZERO** *(timing only)* | Clean C11 (`Apache-2.0`) | **TEST** |
| **7** | **`PagedMoE` Single-Index Nested Progressive-Bitplane Cache** (`arXiv:2611.03173`, Nov 2026) | If Harmony ships v1.3 nested `W2_base + W2_res` (`HOBBIT`/`StrataFlux`) for ultra-cold UFS experts, store and index both bitplanes as **nested prefixes of ONE unified paged expert slot** instead of separate cache objects. Resident `W2_base` upgrades to full lossless `W4_G64` by streaming *only* the missing `2-bit` delta (`~0.83 MB` = `~235 µs` instead of `471 µs`). | **`1.33×`** faster than independent dual-precision cache (`zero` slot fragmentation / duplicate storage); halves UFS traffic on base→full upgrade. | **ZERO** when topped up to `W4_G64` *(opt-in if stopping at `W2`)* | Clean C11 (`Apache-2.0`) | **TEST** |
| **8** | **Asymmetric Hybrid Dual-State Precision Guardrail (`GDN ≥ INT8/FP16` vs `QSA KV INT4`) + `ShadowNPU` Pilot Pipeline** (`arXiv:2508.16703` + 2026 hybrid PTQ) | Enforce hard precision floor: **never quantize Gated DeltaNet recurrent states below `INT8` (w/ error feedback) or `FP16`**, even if QSA KV cache compresses to `4-bit`. At `>128K` context, overlap low-bit HMX/HVX QSA indexer pilot scoring with CPU/uDMA fetching exact `top_k=2048` sparse KV pages head-by-head (`ShadowNPU` pipeline + `RetroInfer` `wave buffer` page index). | Prevents catastrophic math/GSM8K collapse from GDN state drift while hiding sparse KV page gather latency inside the `40`-layer schedule. | **ZERO** *(actually **protects** reasoning quality!)* | Clean C11 (`Apache-2.0`) | **TEST** |
| **9** | **`MoEpic` Vertical Expert Slicing + `qualcomm/hexagon-mlir` Codegen Audit** (`arXiv:2509.08342` + `BSD-3-Clause` repo) | Prototype (a) **vertical neuron slicing** (`gate/up/down` paired intermediate rows) on borderline Tier-2 experts *only if* `d_ff=512` row activation shows skew inside hot topics (exact partial-sum accumulation across T1+T2, zero precision loss), and (b) inspect **`qualcomm/hexagon-mlir`** (`BSD-3-Clause`) passes for v81 DMA/HMX scheduling idioms (do *not* replace hand-tuned core ASM). | Potential **`+10–20%`** Tier-1 effective hit coverage if residual VA slack exists (`<1.67 MB` holes); zero-risk compiler audit. *(Skip slicing if metadata/dispatch > `2 µs/slice`.)* | **ZERO** *(exact partial-sum matmul)* | **`BSD-3-Clause`** (`hexagon-mlir`) | **TEST** |
| **10** | **Lossy Expert-Dropping & Substitution Families (`MoE-Spec` `2602.16052`, `BuddyMoE` `2511.10054`)** | `MoE-Spec` caps verify-tree union to top-`B` experts and drops/truncates out-of-budget routed experts; `BuddyMoE` substitutes an uncached cold expert with a co-activated resident "buddy" expert on prefetch miss. | `+10–30%` spec-decode speed (`MoE-Spec`) / avoids `341 µs` miss (`BuddyMoE`) — **NOT worth breaking exactness!** | **HIGH / UNACCEPTABLE** *(violates target verify math & exact router semantics; risks silent JSON/code/math errors)* | N/A | **SKIP-WITH-REASON** |

### Extended `SKIP-WITH-REASON` Audit (Prevent Wasted Engineering)

| System / Idea | Citation | Reason for Rejection on Harmony (`SM8850` / Frozen `Qwen4-35B-A3B`) |
|---|---|---|
| **Static-graph MoE padding (`NPUMoE`)** | `arXiv:2604.18788` | Designed solely to work around Apple ANE's closed static CoreML graph compiler; Harmony's bare-metal Hexagon v81 C/ASM has full dynamic branching & scatter/gather uDMA descriptors! |
| **Pre-attention router (`SmallThinker`) / `Pre-gated MoE`** | `arXiv:2507.20984` / `2308.12066` | Requires pre-training modification; impossible on frozen `Qwen4-35B-A3B` weights. Use training-free `FATE` (`2502.12224`) cross-layer gating + `DFlash 2` lookahead instead. |
| **Trainable link tokens (`KVLink`) / Router-decoupled refactor (`Read-ME`)** | `arXiv:2502.16002` / `2410.19123` | Requires fine-tuning/refactoring model checkpoints; violates frozen-checkpoint zero-loss requirement. |
| **Joint `W4A4` draft vs `W4A16` verify (`QSpec`)** | `arXiv:2410.11305` | Demands full target-size `W4A4` forward passes (`1` token/step) on memory-bound decode; **`DFlash 2`** drafts an entire parallel block in `1` tiny pass and already dominates! |
| **Jacobi draftless `Lookahead Decoding`** | `arXiv:2402.02057` | High extra FLOPs & severe MoE expert-union bandwidth inflation on `SM8850` compared to `DFlash 2` (`z-lab/dflash`). |
| **Streaming video GDN-drift KV eviction (`DeltaS`)** | `arXiv:2609.27470` | Permanent query-agnostic eviction designed for redundant video frames; breaks exact text needle-in-a-haystack retrieval (prefer lossless QSA `top_k=2048` + `ArkVale`-style recallable UFS pages!). |
| **Permanent streaming-head KV pruning (`DuoAttention`)** | `arXiv:2410.10819` | Qwen4 already uses 3:1 Gated DeltaNet:QSA hybrid layers (`30` linear + `10` sparse attn); pruning the few remaining QSA full-retrieval heads risks long-context reasoning loss. |
| **Proprietary vendor NPU blobs (`NexaSDK` plugin, `rknn-llm`, closed `Cactus` commercial tier, `LiteRT` app-bound QNN blobs)** | Various | Licensing encumbrance + static-graph overhead + slower than Harmony's unsigned-PD bare-metal Hexagon v81 ASM (`75.36 GB/s` uDMA, `27.41 TFLOPS` HMX). |
| **Row/seq-cut Adreno GPU co-decode (`HeteroLLM` decode split)** | `arXiv:2501.14794` | Validated **`NO-GO`** on `SM8850` `#62` (`68.26 GB/s` 3-way < `70.19 GB/s` 2-way < `75.36 GB/s` solo uDMA, plus `100.6 µs` OpenCL RTT + transposed copy). Consider Adreno *only* if compute-bound very-long prefill or sustained thermal distribution ever demands it. |
| **Two-pool `GH200` NVLink-C2C weight-streaming assumptions** | NVIDIA GH200 docs | `900 GB/s` C2C accesses *separate* memory controllers; copying Tier-2→Tier-1 on single-pool `SM8850` causes **`3×` DRAM amplification**. Always compute Tier-2 in-place on Oryon `6T` unless reuse `R ≥ 7–18`. |

---

## 6. Verified Canonical Source Index

### GitHub Repositories, PRs & Toolchains (`31` unique repos surveyed)
- **Intel Stack:**
  - `openvinotoolkit/openvino` (`Apache-2.0`): `https://github.com/openvinotoolkit/openvino` — NPUW `HOST_ROUTED` MoE **PR `#49953`** (commit `a241057`)
  - `openvinotoolkit/openvino.genai` (`Apache-2.0`): `https://github.com/openvinotoolkit/openvino.genai`
  - `openvinotoolkit/nncf` (`Apache-2.0`): `https://github.com/openvinotoolkit/nncf`
  - `intel/ipex-llm` (`Apache-2.0`, maintenance mode): `https://github.com/intel/ipex-llm`
- **`llama.cpp` (`MIT`):**
  - `ggml-org/llama.cpp`: `https://github.com/ggml-org/llama.cpp`
    - OpenVINO backend: `https://github.com/ggml-org/llama.cpp/pull/15307`
    - Hexagon/QNN backend: `https://github.com/ggml-org/llama.cpp/pull/12326` & FastRPC RFC Discussion `#26227`
    - Host-RAM MoE cache: `https://github.com/ggml-org/llama.cpp/pull/29887` (`--moe-cache-mib`)
    - CPU-miss fractional execution + tuner: `https://github.com/ggml-org/llama.cpp/pull/30966` (`--moe-cache-cpu-share`, `scripts/moe-cache-tune.py`)
- **Qualcomm & Mobile/Edge Stack:**
  - `qualcomm/hexagon-mlir` (`BSD-3-Clause`): `https://github.com/qualcomm/hexagon-mlir`
  - `xwhzz/tilelang-hexagon`: `https://github.com/xwhzz/tilelang-hexagon`
  - `qualcomm/toolchain_for_hexagon`: `https://github.com/qualcomm/toolchain_for_hexagon`
  - `qualcomm/fastrpc` (`BSD-3-Clause`): `https://github.com/qualcomm/fastrpc`
  - `qualcomm/aimet` (`BSD-3-Clause`): `https://github.com/qualcomm/aimet`
  - `qualcomm/ai-hub-models` (`BSD-3-Clause`): `https://github.com/qualcomm/ai-hub-models`
  - `geohot/open-hexagon`: `https://github.com/geohot/open-hexagon`
  - `pytorch/executorch` (`BSD-3-Clause`): `https://github.com/pytorch/executorch` (SM8850 v81 commit `2ebed8855c10`, issue `#15986`)
  - `google-ai-edge/LiteRT-LM` (`Apache-2.0` core; proprietary app-bound NPU blobs): `https://github.com/google-ai-edge/LiteRT-LM`
  - `NexaAI/nexa-sdk` (`Apache-2.0` core; gated `NEXA_TOKEN` NPU plugin): `https://github.com/NexaAI/nexa-sdk`
  - `cactus-compute/cactus` (check branch `LICENSE` for commercial threshold): `https://github.com/cactus-compute/cactus`
  - `alibaba/MNN` (`Apache-2.0`): `https://github.com/alibaba/MNN`
  - `SJTU-IPADS/PowerInfer` (`MIT`): `https://github.com/SJTU-IPADS/PowerInfer`
  - `mlc-ai/mlc-llm` (`Apache-2.0`): `https://github.com/mlc-ai/mlc-llm`
  - `airockchip/rknn-llm` (proprietary EULA): `https://github.com/airockchip/rknn-llm`
  - `Pelochus/ezrknn-llm`: `https://github.com/Pelochus/ezrknn-llm`
- **NVIDIA & Serving Engines:**
  - `NVIDIA/TensorRT-Edge-LLM` (`Apache-2.0`): `https://github.com/NVIDIA/TensorRT-Edge-LLM`
  - `NVIDIA/TensorRT-LLM` (`Apache-2.0` / NVAIE): `https://github.com/NVIDIA/TensorRT-LLM`
  - `vllm-project/vllm` (`Apache-2.0`): `https://github.com/vllm-project/vllm` — Blackwell `b12x` NVFP4 MoE **PR `#40082`**
  - `sgl-project/sglang` (`Apache-2.0`): `https://github.com/sgl-project/sglang` — Issues `#11425`, `#14233`; `kvcache-ai/sglang#2139`
- **Algorithm Reference Repos:**
  - `deepseek-ai/Engram` (`Apache-2.0` code): `https://github.com/deepseek-ai/Engram`
  - `z-lab/dflash` (`MIT`): `https://github.com/z-lab/dflash` · DFlash 2 blog: `https://inco.ai/blog/dflash2/`
  - `SafeAILab/EAGLE` (`Apache-2.0`): `https://github.com/SafeAILab/EAGLE`
  - `ByteDance-Seed/ShadowKV` (`Apache-2.0`): `https://github.com/ByteDance-Seed/ShadowKV`
  - `PKU-SEC-Lab/ArkVale`: `https://github.com/PKU-SEC-Lab/ArkVale`
  - `MaumAI-Company/DeltaS`: `https://github.com/MaumAI-Company/DeltaS`

### Academic Papers (`56` unique citations — `53` arXiv IDs + `3` direct conference proceedings)
- **2026–2027:**
  - `SlackTier`: `https://arxiv.org/abs/2611.13413`
  - `PagedMoE`: `https://arxiv.org/abs/2611.03173`
  - `MoE-CORE`: `https://arxiv.org/abs/2610.01950`
  - `Dynamic Flow, Static Graph` (EuroSys 2027): `https://arxiv.org/abs/2609.34727`
  - `OLED-MoE`: `https://arxiv.org/abs/2609.33385`
  - `DeltaS`: `https://arxiv.org/abs/2609.27470`
  - `TF-Engram`: `https://arxiv.org/abs/2607.07388`
  - `MobileMoE` (NeurIPS 2026): `https://arxiv.org/abs/2605.27358`
  - `NPUMoE`: `https://arxiv.org/abs/2604.18788`
  - `MoE-Spec`: `https://arxiv.org/abs/2602.16052`
  - `DFlash` (ICML 2026): `https://arxiv.org/abs/2602.06036`
  - `DALI`: `https://arxiv.org/abs/2602.03495`
  - `FlashMoE` (SSD ML cache): `https://arxiv.org/abs/2601.17063`
  - `DeepSeek Engram`: `https://arxiv.org/abs/2601.07372`
  - `Sereno` (**OSDI '26**, USENIX proceedings — no standalone arXiv ID): *"Inference in the Shadows: Taming Memory Bandwidth Contention in Mobile LLM Inference with Sereno"*
- **2025:**
  - `BuddyMoE`: `https://arxiv.org/abs/2511.10054`
  - `sd.npu`: `https://arxiv.org/abs/2510.15312`
  - `MoEpic`: `https://arxiv.org/abs/2509.08342`
  - `ShadowNPU` (ACM MobiSys): `https://arxiv.org/abs/2508.16703`
  - `SmallThinker`: `https://arxiv.org/abs/2507.20984`
  - `Agent.xpu`: `https://arxiv.org/abs/2506.24045`
  - `HeteroSpec` (ACL 2026): `https://arxiv.org/abs/2505.13254`
  - `RetroInfer` (VLDB): `https://arxiv.org/abs/2505.02922`
  - `HybriMoE` (DAC 2025): `https://arxiv.org/abs/2504.05897`
  - `CoServe` (ASPLOS 2025): `https://arxiv.org/abs/2503.02354`
  - `EAGLE-3` (NeurIPS): `https://arxiv.org/abs/2503.01840`
  - `KVLink`: `https://arxiv.org/abs/2502.16002`
  - `FATE` *(cross-ref)*: `https://arxiv.org/abs/2502.12224`
  - `Klotski` (ASPLOS): `https://arxiv.org/abs/2502.06888`
  - `FineMoE`: `https://arxiv.org/abs/2502.05370`
  - `HeteroLLM`: `https://arxiv.org/abs/2501.14794`
- **2023–2024 Foundational:**
  - `MoE-Lightning` (ASPLOS 2025): `https://arxiv.org/abs/2411.11217`
  - `HOBBIT`: `https://arxiv.org/abs/2411.01433`
  - `ProMoE`: `https://arxiv.org/abs/2410.22134`
  - `ShadowKV` (ICML 2025 Spotlight): `https://arxiv.org/abs/2410.21465`
  - `Read-ME` (NeurIPS): `https://arxiv.org/abs/2410.19123`
  - `QSpec` (EMNLP 2025): `https://arxiv.org/abs/2410.11305`
  - `DuoAttention`: `https://arxiv.org/abs/2410.10819`
  - `Cambricon-LLM` (MICRO 2024): `https://arxiv.org/abs/2409.15654`
  - `AdapMoE` (ICCAD 2024): `https://arxiv.org/abs/2408.10284`
  - `llm.npu` / `mllm-NPU` (ASPLOS): `https://arxiv.org/abs/2407.05858`
  - `InfiniGen` (OSDI 2024): `https://arxiv.org/abs/2406.19707`
  - `Quest` (ICML 2024): `https://arxiv.org/abs/2406.10774`
  - `Samba`: `https://arxiv.org/abs/2406.07522`
  - `PowerInfer-2`: `https://arxiv.org/abs/2406.06282`
  - `SpecExec`: `https://arxiv.org/abs/2406.02532`
  - `ArkVale` (NeurIPS 2024, OpenReview): `https://openreview.net/forum?id=4oAt5L4lYe`
  - `TwinPilots` (SYSTOR 2024, ACM DOI): `https://doi.org/10.1145/3688351.3689164`
  - `Jamba`: `https://arxiv.org/abs/2403.19887`
  - `HeteGen` (MLSys 2024): `https://arxiv.org/abs/2403.01164`
  - `Lookahead Decoding` (ICML 2024): `https://arxiv.org/abs/2402.02057`
  - `Mamba`: `https://arxiv.org/abs/2312.00752`
  - `SiDA-MoE` (MLSys 2024): `https://arxiv.org/abs/2310.18859`
  - `SwapMoE` (ACL 2024): `https://arxiv.org/abs/2308.15030`
  - `EdgeMoE`: `https://arxiv.org/abs/2308.14352`
  - `Pre-gated MoE`: `https://arxiv.org/abs/2308.12066`
