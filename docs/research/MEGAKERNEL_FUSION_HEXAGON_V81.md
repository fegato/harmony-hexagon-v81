# Megakernels, Persistent Kernel Fusion ("No Bubbles") & Zero-Bubble Pipelining for Harmony on Hexagon v81 (`SM8850`)

> **Date:** December 13, 2026 (2025–Dec 2026 literature, repo, and live codebase audit)  
> **Target System:** **Harmony** — bare-metal Qualcomm Hexagon `v81` (`SM8850` / Snapdragon 8 Elite Gen 5: `8×` 128B HVX, `1×` HMX, `8.00 MiB` unified VTCM, `1×` HW uDMA `75.36 GB/s` 32b / `62.46 GB/s` 40b `dma40`, `2.112 GHz` clock) running `100%` RAM-resident **`V4_fitq_10g.q4rm`** (`Qwen/Qwen4-35B-A3B`, 40L = 30 GDN + 10 QSA + `blk.1` PLE + 256E top-8 MoE + `DFlash2` / `MTP`, `0%` UFS misses).  
> **Triggered By:** Stanford Hazy Research ["Look Ma, No Bubbles!"](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) (`HazyResearch/Megakernels`, `ThunderKittens`), Wafer AI (`wafer.ai` / `KernelArena`), and 2025–Dec 2026 megakernel compilers (`Mirage MPK`, `MegaOps`, `MonoMoE`, `Weights That Stay`, `cuDNN Linear Attention`).  
> **License Gate:** Strict `Apache-2.0` / `MIT` audit across every external repo (§6). Unlicensed (`wafer-ai/*`) and proprietary (`kog.ai`) sources are concepts-only (zero code copying).

---

## Executive TL;DR — Why Harmony Already Won Half the Battle, and Where the Real Bubbles Hide

1. **Harmony already eliminates GPU-style host launch bubbles:** Unlike vLLM/SGLang launching ~100–400 CUDA kernels/token from the CPU (`2.1 µs` stream / `1.3 µs` CUDA Graph gap each), Harmony's persistent `q4_dsp_run_ring_loop` executes all 40 layers inside a single FastRPC call (`0` host launches/token; `~25 µs` slice rollover once per `1.5 s` per `NG-FASTRPC-10S-WDOG`), and already includes two intra-op persistent pipelines (`dn_rec_wave_pipe_worker` in `dsp/deltanet_hmx.c:838` and `q4_lin_udma_worker` in `dsp/q4_matmul.c:2124`).
2. **HOWEVER, once `V4_fitq_10g` eliminates UFS misses (`~28.9–33.7 ms` DDR roofline @ `K=1`; `~50.6 ms` @ `K=8` verify), internal DSP barriers and single-threaded epilogue gaps become `25–45%` of total runtime!** Our exact line-by-line audit of `arm20a`/`arm20b` (`dsp/`) counted:
   - **`K=1` decode:** **`1,600` `q4_pool_dispatch` global 8-thread barriers/token** (`640` in routed `FITQ` MoE, `404` in `q4_hc_read`, `300` in 30 GDN layers, `160` in MoE router/shared, `90` in 10 QSA layers) + **`320` single-threaded `FITQ` reduce/epilogue/SwiGLU/axpy serial gaps** + **`162` exposed `hc_read` `q4_dma_wait_all` stalls** + **`30` exposed GDN S-wave-3 write-back stalls** = **`~9–16 ms/tok` of eliminable bubbles (`25–40%` of step time)!**
   - **`K=8` `DFlash2` verify (`~48` unique experts/layer):** **`~4,861` `q4_pool_dispatch` global barriers/verify** — **`79.0%` (`~3,840` barriers!) come from `q4_fitq_gate_up_forward_f32` + `q4_fitq_mat_forward_f32` exiting and re-entering `q4_pool_dispatch` twice per expert** — plus **`~1,920` single-threaded `FITQ` gaps**, `8 × 18` single-threaded QSA norm/RoPE/KV-store loops, and a `1.99M`-element scalar `q4_extract_topk_row` scan = **`~20–35 ms/verify` of eliminable bubbles (`30–45%` of verify time)!**
   - **`P=512` Mode A2 HMX prefill (`q4_pipe_i8_worker`, `dsp/q4_matmul.c:3209-3239`):** Synchronous 1-deep `q4_session_hmx_submit` → `q4_session_hmx_wait` → 8T `q4_pipe_barrier` on **every single 64-row tile pair** (`128` handshakes per `8192`-row matrix!), leaving HMX idle during chunk boundaries and `prep(0)`/`epi(last)`.
3. **Critical 2026 Research Takeaway (`arXiv:2611.00495v1` & `2610.35336v1`):** **Do NOT build a single monolithic 40-layer bytecode-interpreter megakernel on Hexagon `v81`!** Both empirical studies prove that monolithic residency adds control/ordering overhead and underperforms **multiple specialized sub-megakernels** matched to distinct SRAM/VTCM footprints (`Mode A/B/C/A2/D`). On `SM8850`, replacing discrete `q4_pool_dispatch` calls with **4 specialized persistent sub-megakernels** (starting with **Persistent Layer-MoE `FITQ`**, **Persistent `q4_hc_read` + cross-block uDMA prefetch**, and **GDN/QSA zero-bubble handoffs**) captures **`~80–90%` of theoretical megakernel gains** (`+20–32%` `K=1` decode, `+30–48%` `K=8` `DFlash2` verify) with zero stack bloat, zero VTCM scalar traps, and zero ABI change!

---

## 1. Stanford Hazy Research "Look Ma, No Bubbles!" (`HazyResearch/Megakernels` & `ThunderKittens`)

- **Primary Sources:** [Blog (May 27, 2025)](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) (Benjamin Spector, Jordan Juravsky, Stuart Sul, Owen Dugan, Dylan Lim, Dan Fu, Simran Arora, Chris Ré), [`HazyResearch/Megakernels`](https://github.com/HazyResearch/Megakernels) (`MIT`, `893★`), [`HazyResearch/ThunderKittens`](https://github.com/HazyResearch/ThunderKittens) (`MIT`, `3,832★`, updated Sep 2026 for Vera Rubin `SM107`).
- **Core Bottleneck Diagnosed:** On batch=1 Llama-3.2-1B BF16 (`2.48 GB`), H100's `3.35 TB/s` memory roofline is `~1,350 tok/s`, yet vLLM/SGLang hit `<50%` BW because ~112 discrete kernel launches incur: (1) **wave-quantization tail stragglers** (`512` blocks on `148` B200 SMs → `80` idle SMs at tail), (2) **kernel launch/teardown gaps** (`2.1 µs` stream, `1.3 µs` CUDA Graph), and (3) **cold operand-load latency** after every global kernel boundary (even NVIDIA PDL's `cudaGridDependencySynchronize` stays coarse at whole-kernel granularity).
- **Exact Three-Pillar Megakernel Architecture:**
  1. **On-Device Persistent Instruction Interpreter:** Ahead-of-time Python scheduler emits a fixed per-SM instruction stream (`RMSNorm+QKV+RoPE`, `Attn`, `Attn-Reduce`, `O-proj+Res`, `RMSNorm+GateUp+SiLU`, `Down+Res`, `RMSNorm+LMHead`) reused across hundreds of decode steps. Every instruction implements a uniform `load / compute / store` warp-specialized template (`ThunderKittens`).
  2. **Paged On-Chip SRAM (`13 × 16 KiB = 208 KiB` pages on H100):** To overlap Instruction `i`'s global-memory store with Instruction `i+1`'s weight prefetch without SRAM collisions, instructions explicitly **acquire and release 16 KiB SRAM pages** from the interpreter, passing released pages immediately to the next instruction's loader warp.
  3. **Fine-Grained Dependency Counters (Sub-Tensor Producer-Consumer Sync):** Replaces global grid barriers with an array of zero-initialized global-memory atomic counters. Producers increment a counter per **output chunk** (e.g., splitting Llama-1B MLP intermediate into 4 chunks), allowing `down_proj` SMs to start as soon as their input chunk lands rather than waiting for the entire MLP gate/up pass.
- **Measured Results & Crucial Honest Breakdown (B200 `600 µs` total, `>78%` H100 BW, `1.5–3.5×` vs. SGLang/vLLM):**
  - `250 µs` (`41.7%`): activation store + dependency counter consistency + activation load (`~500 ns × 4` per instruction + global atomic contention).
  - `200 µs` (`33.3%`): actual RMSNorm + matvec compute (`95%` matvec; **notably, CUDA cores beat Hopper Tensor Cores at batch=1**, and Tensor Cores only marginally helped on Blackwell!).
  - `80 µs` (`13.3%`): interpreter / page-release / instruction-barrier overhead.
  - `40 µs` (`6.7%`): intra-warp CUDA `mbarrier` sync (`~60 ns` even when already satisfied).
  - `30 µs` (`5.0%`): exposed global-memory weight wait (proving cross-instruction pipelining hid 95% of weight latency!).
- **Key Extrapolation to Hexagon `v81`:** Notice the B200 breakdown! Even in the world's best GPU megakernel, **synchronization + activation handoff consumed `41.7% + 13.3% + 6.7% = 61.7%` of runtime** once weights were pipelined. On Hexagon `v81`, our `8` HVX workers share a **coherent L2/VTCM**, meaning fine-grained **sub-expert/sub-layer handoffs inside a single persistent worker function** (`L1/L2`-local atomic counters, zero global DRAM atomics, zero interpreter bytecode!) avoid B200's `250 µs` DRAM-consistency penalty!

---

## 2. 2025–Dec 2026 Frontier: Mirage MPK, Wafer AI, MoE, GDN & Spec-Decode Megakernels

### 2.1 Mirage Persistent Kernel (`MPK`) & Compiler-Generated Megakernels
- **[`MPK`](https://arxiv.org/abs/2512.22219) (`arXiv:2512.22219v2`, Dec 2025; [`mirage-project/mirage`](https://github.com/mirage-project/mirage), `Apache-2.0`, `2,661★`, active through Dec 2026):**
  - Compiles tensor graphs into an **SM-level task graph** executed by a decentralized in-kernel runtime (splitting SMs into persistent **workers** executing compute/DMA tasks and **schedulers** firing event triggers once dependency counters hit target), achieving **`1.0–1.7×` lower latency** than vLLM/SGLang+FlashInfer.
  - **Crucial late-2026 evolution (Nov 2026 commits `#799`, `#806`, `#813`, `#819`, `#821`, `#826`, `#838`):** `mirage` pivoted from dynamic in-kernel scheduling to **static megakernels** for **`GLM-5.3-Flash` FP8 MoE + DeepSeek Sparse Attention (`DSA`)** at `bs=1/2/4/64` in SGLang, explicitly fitting linear-kernel pipeline depth to SRAM budgets (`#813`) and adding per-producer prefetch terms (`#821`).
- **[`Ada-MK`](https://arxiv.org/abs/2605.11581) (`arXiv:2605.11581v1`, May 2026):** Proves dynamic in-kernel scheduling adds unacceptable branch latency on resource-constrained GPUs (L20); hoists DAG scheduling 100% to compile time + K-dimension splitting (`-50%` peak SRAM) → **`+23.6%` over TensorRT-LLM / `+50.2%` over vLLM** at `batch=1`.
- **[`Event Tensor`](https://arxiv.org/abs/2604.13327) (`arXiv:2604.13327v2`, Apr 2026):** Compiler abstraction encoding tile-level dynamic dependencies (dynamic shapes / MoE routing) into persistent kernels.
- **[`ForgeMegakernel`](https://arxiv.org/abs/2609.12379) (`arXiv:2609.12379v1`, Sep 2026):** Agentic synthesis of per-model autoregressive decode megakernels using 10 progressive milestones + mid-state test oracles.
- **[`PipeLink`](https://arxiv.org/abs/2610.37200) (`arXiv:2610.37200v1`, Oct 2026):** Contract-guided LTO linker composing independent loaders/mainloops/epilogues on one SM within `0.2%` of hand-written monoliths (`2.16×` linking CuTe attention into ThunderKittens decode).
- **[`MegaOps`](https://arxiv.org/abs/2611.16248) (`arXiv:2611.16248v1`, Nov 2026):** Proves **eliminating barriers does NOT require monolithic fusion** — launching modular kernels on separate streams synchronized on **individual output tiles** matches hand-tuned ThunderKittens megakernel throughput (`1.09–1.10×` decode vs. best baselines).

### 2.2 Wafer AI (`wafer.ai`) & Monokernels
- **Wafer AI ([`wafer.ai`](https://wafer.ai) / `KernelArena`, `wafer-ai` GitHub org — `lic=None`, concepts only):** Focuses on automated GPU performance engineering, trace-driven profiling, and benchmarked kernel generation (`KernelArena`: Blackwell NVFP4, AMD MI300X/MI355X HIP, anti-reward-hacking verification). Rather than shipping an open-source megakernel runtime (`wafer-ai` hosts `gpu-perf-engineering-resources` `4,561★` and `wafer-data` HIP traces, both unlicensed), their engineering thesis mirrors Harmony's Rule #1/#3: profile real hardware traces, eliminate launch/memory bubbles via fused persistent pipelines, and verify against strict numerical/timing oracles.
- **Kog AI Monokernel (`kog.ai`, proprietary concepts only):** Single-kernel persistent decode on MI300X/H200 hitting `3,000+ tok/s` on 2B models at `batch=1` by erasing inter-layer boundaries and keeping activations register/LDS-resident.

### 2.3 MoE, Gated DeltaNet (`GDN`) & Speculative-Verify Megakernels (2026)
- **Quantized MoE Decode (`batch=1..8`):**
  - **[`MonoMoE`](https://arxiv.org/abs/2609.04244) (`arXiv:2609.04244v1`, Aug 2026):** Diagnoses why token-major grouped GEMMs stall on small-batch quantized MoE (`tile padding + preprocessing + short-lived grid launches`), fusing quantized expert decode into a single weight-major persistent MoE megakernel! (Directly parallels our `FITQ` MoE diagnosis in §3.2!)
  - **Distributed EP MoE Megakernels (`NO-GO` on single-SoC `SM8850`, tile-scheduling concepts only):** [`Weave`](https://arxiv.org/abs/2611.27765) (`arXiv:2611.27765v1`, Nov 2026 — routing-adaptive warp specialization), [`MegaFlux`](https://arxiv.org/abs/2610.00671) (`arXiv:2610.00671v1`, Sep 2026), [`FuseFlow`](https://arxiv.org/abs/2612.16414) (`arXiv:2612.16414v1`, Dec 10, 2026 — fuses GEMM + AllReduce + RMSNorm via chunked producer-consumer pipeline), [`ExpertPlex`](https://arxiv.org/abs/2607.18002) (`arXiv:2607.18002v2`, Jul 2026), [`vllm#72606`](https://github.com/vllm-project/vllm/pull/72606) (`qwen4_mega_moe` CuTeDSL DEP2/4/8), [`flashinfer#9400`](https://github.com/flashinfer-ai/flashinfer/pull/9400) (`MOSCA MegaMoE`) & [`#10057`](https://github.com/flashinfer-ai/flashinfer/pull/10057).
  - **[`llama.cpp#33963`](https://github.com/ggml-org/llama.cpp/pull/33963) (`MIT`, merged Dec 2026):** Moves MoE cache lookup and copy inside the device graph for `ubatch <= 8`, eliminating per-layer host round-trips (Harmony ALREADY does on-DSP `lookup[layer_id * n_exp]`!).
- **Gated DeltaNet (`GDN`) Persistent Fusion:**
  - **[`cuDNN Linear Attention`](https://arxiv.org/abs/2611.36424) (`arXiv:2611.36424v2`, Nov 26, 2026):** Builds **one single persistent kernel per pass** for `Mamba-2`, `GDN`, `GDP`, `KDA`, and `GDN-2` on Blackwell (`SM100/103`), splitting across `d_v` when `B·H` underfills SMs and **fusing Q/K L2 normalization + gate (`g`) and write-strength (`beta`) transforms directly into the persistent delta-rule block** (`up to 7.1×` faster than Triton, `3.2×` faster than FlashQLA!).
  - **[`sglang#57182`](https://github.com/sgl-project/sglang/pull/57182) (`Apache-2.0`, merged Dec 2026):** Keeps linear-attention speculative-verify scratch (`intermediate_ssm`, conv windows) unified inside per-request entries.
- **Speculative Decoding Megakernels:**
  - **[`Weights That Stay`](https://arxiv.org/abs/2611.00506) (`arXiv:2611.00506v1`, Oct 31, 2026):** Keeps serial draft head weights resident on-chip across the entire multi-step draft walk (`11.6×` faster `DSpark` head walk, `+12.3%` E2E Qwen3-4B/8B in SGLang). *(Note for Harmony: `248,320 × 2048` `lm_head` is `388 MiB` `W6` / `64 MiB` `W1_SIGN`, which does NOT fit in `8 MiB` VTCM — however, `DFlash2`'s `512 × 2048` conv/selector projections DO fit in `8 MiB` VTCM across serial draft steps!)*

### 2.4 Crucial Counter-Evidence & Boundaries of Megakernels (2026 Empirical Warnings!)
Two late-2026 papers are essential **Rule #1 / Rule #2 guardrails** against over-fusing on Hexagon `v81`:
1. **[`Understanding GPU Megakernels: Why Residency Can Mislead`](https://arxiv.org/abs/2611.00495) (`arXiv:2611.00495v1`, Oct 31, 2026):** Reconstructed both `ThunderKittens` and `VDCores` megakernels as separate PDL kernels using identical operator code. **Result:** Separate PDL kernels beat the `ThunderKittens` megakernel by **`5.7%` lower decode latency** under whole-operator dependencies because the megakernel's runtime & completion-signal ordering overhead outweighed its prefetch win! Furthermore, **filling idle compute units yields zero gain once memory bandwidth is saturated**, and **reserving units exclusively for async tasks can induce extra compute waves**.
2. **[`One Megakernel is Not Enough: Predicting Where to Cut for Streaming Inference`](https://arxiv.org/abs/2610.35336) (`arXiv:2610.35336v1`, Oct 26, 2026):** Across 13 `(model, batch_size)` pairs (`Llama-1B`, `Qwen3-TTS`, `NH-TTS`), **zero of 13 achieved peak performance as a single monolith megakernel!** Composing **2–4 specialized region megakernels** beat a single monolith by **`21.4%` lower p95 TTFA and `+28%` higher throughput** (and `4.05×` faster TTFA vs. TensorRT graphs) because different phases have incompatible SRAM/register/parallelism shapes.

---

## 3. Deep Code Audit of Harmony's Live `dsp/` Engine (`arm20a`/`arm20b`, Hexagon `v81`)

### 3.1 Baseline Roofline & Exact `q4_pool_dispatch` Global Barrier Census (`100%` RAM-Resident `V4_fitq_10g`)
In Harmony's `dsp/q4_dsp_main.c:459-576`, every `q4_pool_dispatch()` executes:
- `atomic_store(job_done=0, release)` + `atomic_fetch_add(job_epoch, 1, seq_cst)` + `atomic_load(n_sleepers, seq_cst)`
- 7 workers wake from `pause(#16)` spin, run `fn(arg, wid, 8)`, execute `atomic_fetch_add(job_done, 1, release)`
- Thread 0 spins on `job_done < 7` with `pause(#8)` until the slowest straggler finishes.
- **Per-barrier cost on SM8850 (`2.112 GHz`):** `~1.0–1.9 µs` pure sync (`~2–4K pcycles`) + `~1.0–2.5 µs` 8-thread straggler tail (`~1.5–3.0 µs` conservative floor per barrier).

**Exact static call-graph census across all 40 trunk layers (`30 GDN + 10 QSA + blk.1 PLE + 40 MoE + lm_head`) on `100%` RAM-resident `V4_fitq_10g` (`W6_G64` dense, `Q8_G64` HC, `FITQ t2/t4` routed, `W1_SIGN` shortlist `lm_head`):**

| Subsystem | `K=1` Barriers (`%`) | `K=8` DFlash2 Barriers (`%`) | Exact Code Locations Audited |
|---|---:|---:|---|
| **Routed `FITQ` MoE (`40L`)** | **`640`** (`40.0%`) | **`~3,840`** (`79.0%`) | `moe_fused.c:269,370,1052-1097`; `q4_fitq_ops.c:644,746` (`2` barriers/expert × `8` or `~48` uniq E/L) |
| **Hyper-Connections (`81×`)** | **`404`** (`25.2%`) | **`404`** (`8.3%`) | `q4_engine.c:617,632,648,657,687` (`norm`+`inj`+`actq`+`w_down`+`up_mix`; `485` w/ FWHT64) |
| **Gated DeltaNet (`30L`)** | **`300`** (`18.8%`) | **`300`** (`6.2%`) | `deltanet_hmx.c:1446,1495,1651,1776,1926,1948`; `q4_matmul.c:2246,2411,3998-4003` (`10`/L) |
| **MoE Router + Shared (`40L`)** | **`160`** (`10.0%`) | **`200`** (`4.1%`) | `moe_fused.c:496-532,745` (`router`+`sh_g`+`sh_u`+`sh_d`, `+actq` at `K=8`) |
| **QSA Attention (`10L`)** | **`90`** (`5.6%`) | **`110–190`** (`2.3–3.9%`) | `qsa_attn.c:1342-1355,1441,1506,1627,1661` (`9`/L dense; `+idx`+per-tok attn when sparse) |
| **`PLE` (`L1`) + `lm_head`** | **`6`** (`0.3%`) | **`7`** (`0.1%`) | `q4_engine.c:1221-1222,1401,1430` |
| **TOTAL `q4_pool_dispatch`** | **`1,600`** (`100%`) | **`~4,861`** (`100%`) | **Pure sync tax @ `1.5–3.0 µs`: `2.4–4.8 ms` (`K=1`) / `7.3–14.6 ms` (`K=8`)** |

**Hard LPDDR5X Roofline (`V4_fitq_10g`, `62.5–75.4 GB/s`, `68 GB/s` nominal effective):**
- **`K=1` active bytes:** Dense+GDN-state `~1,606 MB` (`HC 350 + GDN 786 + S 120 + QSA 213 + Shared 98 + Router 40`) + `320` routed `FITQ` experts (`~294 MB` @ `~0.92 MB` avg) + `lm_head` (`66 MB` `W1_SIGN` / `388 MB` full `W6`) = **`1,966 MB` (`W1`) / `2,288 MB` (full)** → **Roofline = `28.9 ms` (`34.6 tok/s`) / `33.7 ms` (`29.7 tok/s`)**.
- **`K=8` verify active bytes (`~48` uniq E/L = `1,920` experts):** Dense+State `~1,606 MB` + Routed `~1,766 MB` + `W1` `lm_head` `66 MB` = **`3,438 MB`** → **Roofline = `50.6 ms/verify` (`~109 tok/s` ceiling @ `AL=5.5`)**.
- **At this zero-UFS roofline, eliminating `9–16 ms` (`K=1`) and `20–35 ms` (`K=8`) of barriers + serial gaps + exposed uDMA stalls is a direct `+20–48%` end-to-end throughput multiplier!**

### 3.2 Pinpointed Bubbles & Serialization Bottlenecks Across All 5 Audited `dsp/` Files

1. **Bubble #1 — Routed `FITQ` MoE Double-Barrier & Single-Threaded Inter-Matrix Gaps (`dsp/moe_fused.c:258-430, 1052-1097`; `dsp/q4_fitq_ops.c:523-768`):**
   - Harmony ALREADY overlaps expert `hi+1` uDMA (`expert_buf[nxt_buf]`) with expert `hi` compute (`L1073-1084`). **However, inside EVERY expert (`320×` @ `K=1`, `~1,920×` @ `K=8`):**
     - `q4_fitq_gate_up_forward_f32` enters & exits `q4_pool_dispatch` (`L746`), then **7 of 8 workers go idle** while Worker 0 serially runs `6×` `fitq_acc_add_512` (`L753-756`) + `2×` `q4_hvx_fitq_epilogue_512_v81` (`L759-760`) + `dn_base` header/sign copy (`L344,353`) + `q4_hvx_swiglu_fwht512_quant_i8_sum_v81` (`L363`) + **re-reads `dn_base` `hdr` & `insign0` a second time** inside `q4_fitq_mat_forward_f32` (`L538,561`)!
     - Then `q4_fitq_mat_forward_f32(down)` enters & exits a **second `q4_pool_dispatch`** (`L644`), after which **7 of 8 workers go idle again** while Worker 0 serially runs `4×` `fitq_acc_add_512` + `4×` `q4_hvx_fitq_epilogue_512_v81` (`L653-658`) + `q4_hvx_vec_axpy_f32_v81` (`L425`)!
     - Because a `FITQ t2` expert is only `~820 KiB`, `uDMA` transfers it in just **`~11–13 µs`**, so `2` barriers (`~4 µs`) + `2` serial Worker-0 gaps (`~6–10 µs`) eat **`40–55%` of each expert's latency**!
     - **Bonus bugs caught in `moe_fused.c`:** (a) `L337` guards fused `swiglu_fwht512_quant` with `nt <= 4u`, causing hot `nt > 4` experts during `K=8` verify / prefill to fall back to 2-pass unfused `silu_mul` + re-rotation! (b) `L899,903,1089,1091` execute `4×` `q4_dcache_flush_inv(sl)` per expert (`1,280` flushes @ `K=1`, `~7,680` @ `K=8`) even when all experts are permanently resident (`Q4_SLOT_PINNED` / static region) and `n_misses == 0`! (c) `L752` does `malloc(256 * sizeof(moe_group_t))` + `free` on every single layer (`40×/step`).
2. **Bubble #2 — `q4_hc_read` 5-Barrier Fragmentation & Idle uDMA Windows (`dsp/q4_engine.c:589-695, 790-815`):**
   - Runs `81×/token` (`404` barriers!). `q4_hc_norm_worker` (`L617`), `q4_hc_inj_worker` (`L632`), and `q4_act_quant_worker` (`L648`) run **3 separate global dispatches** over the exact same `32 KiB` `hn_use[8192]` buffer while `w_down` (`2.11 MiB`) uDMA is in flight.
   - `w_down` uDMA (`L607`) is NOT kicked until AFTER single-threaded `q4_hc_write` (`L790`, `80×/token`) finishes, and uDMA sits **100% idle** during `q4_hc_up_mix_worker` (`L687`) instead of pre-kicking the next operator (`w_qkv`, `w_q`, or `w_router`/`w_gate_shexp`)!
3. **Bubble #3 — GDN Wave-3 Write-Back Stall & `q4_linear_pair_shared_x` Double-Quantization (`dsp/deltanet_hmx.c:904-912, 1446-1563, 1918-1948`; `dsp/q4_matmul.c:3971-4006`):**
   - **Exposed `512 KiB` DMA drain (`deltanet_hmx.c:904-912`):** `dn_rec_wave_pipe_worker` blocks on `q4_dma_wait_all` (`L906`), kicks wave-3 `512 KiB` VTCM→DDR write-back (`L907`), and **blocks AGAIN (`L910`)** while all 8 HVX workers sit idle, instead of letting wave-3 write-back run asynchronously behind `dn_gnorm_worker` (`L1926`) + `w_out` act-quant (`L1948`)!
   - **Redundant act-quant + cold DMA boundary (`q4_matmul.c:3998-4003`):** `q4_linear_pair_shared_x(w_qkv, w_gate)` shares FWHT, but calls `q4_linear_dispatch` twice — executing **`q4_act_quant_worker` (`L2246`) TWICE** on identical `x_use` and exposing a cold-start `2 MiB` uDMA wait between `w_qkv` and `w_gate` (`30×/token`)!
   - **Late `s_wave0` prime (`deltanet_hmx.c:1511-1560`):** `s_wave0` (`512 KiB`) uDMA isn't kicked until AFTER `dn_ba_f16_worker` and the scalar `ssm_a/softplus/expf` loop (`L1511-1534`) — kicking it right after `w_gate` hides it completely! And `dn_gnorm_worker` (`L1926`) + `w_out` `q4_act_quant_worker` (`L1948`) bounce `o_buf[4096]` across two global barriers.
4. **Bubble #4 — QSA Serial Norm/RoPE/KV-Store, Redundant `x_in` Quant & Scalar `lm_head` Top-16 (`dsp/qsa_attn.c:1342-1484`; `dsp/q4_engine.c:1333-1385`):**
   - `qsa_attn.c:1342-1345`: `w_q` quantizes `x_in` inside `q4_linear_f32`, then `L1345` **re-quantizes identical `x_in`** for `w_k`/`w_v`/`w_ik`!
   - `qsa_attn.c:1393-1416`: `18` head RMSNorms + RoPE + `qsa_kv_store` run **100% single-threaded on Worker 0** (`144` norms + `8` KV stores @ `K=8` verify!), while 7 HVX workers spin idle; `L1474-1479` does `malloc`/`free` per layer when `n_kv > 2048`.
   - `q4_engine.c:1362-1379`: Whenever `TOP16_LOGITS` (`DFlash2` / sampling) is requested, `q4_extract_topk_row` skips HVX `q4_hvx_argmax_f32_v81` and runs a **single-threaded `248,320`-element scalar insertion-sort loop × `K` tokens** (`1.99M` scalar comparisons at `K=8`!).
5. **Bubble #5 — Non-Overlapped `shared_expert` → `routed_expert[0]` & Layer `L` → `L+1` uDMA Gaps (`dsp/moe_fused.c:528-565, 1047-1052`):**
   - During `moe_eval_shared_expert` (`L528-532`), `w_down` lives in `expert_buf[0]`, leaving `expert_buf[1]` and the uDMA channel **100% idle** across `w_down` compute (`L531`), `w_sg` gate dot (`L559`), and `moe_fitq_prepare_gu_cache` (`L265`) — instead of pre-kicking `hit_list[0]` routed expert into `expert_buf[1]`!
6. **Bubble #6 — Mode A2 HMX Prefill Synchronous 1-Pair Ping-Pong (`dsp/q4_matmul.c:3209-3251`):**
   - `q4_pipe_i8_worker` executes `q4_session_hmx_submit` (`L3214`) → `epi(pi-1)` + `prep(pi+1)` → `q4_session_hmx_wait` (`L3232`) → 8T `q4_pipe_barrier` (`L3237`) on **every single 64-row pair** (`128` full sync barriers on `8192`-row `w_qkv`/`w_q`!). Meanwhile, `q4-hmx-q` sits idle during `prep(0)`, `epi(last)`, chunk `uDMA wait` (`L3166`), and `q4_hmx_quant_act_i8_worker` (`L3372`). Batching `B_pairs = 2..4` pairs per HMX job (matching `vision_vit.c`'s `B_pairs=4` super-tile) with a 3-slot VTCM ring eliminates `50–75%` of HMX sync handshakes!

---

## 4. Ranked High-ROI "No Bubbles" Hexagon `v81` Fusion Roadmap (vs. `arm20a`/`arm20b`)

*Cycle/ms ceilings are computed against 100%-RAM-resident `V4_fitq_10g` (`2.112 GHz`, `62.5–75.4 GB/s` uDMA; `~28.9–33.7 ms` `K=1` roofline, `~50.6 ms` `K=8` verify roofline). Every candidate MUST pass Rule #1 (pre-implementation live `pcycles` bucket check on idle SM8850) and Rule #2 (0 scalar VTCM accesses, `< 4 KiB` FastRPC stack frame, 0-ULP parity).*

| Rank | Priority & Verdict | Fusion / Sub-Megakernel Upgrade | Barriers Cut (`K=1` / `K=8`) | Est. Live Ceiling Saving (`V4_fitq_10g`) | VTCM / Stack / Risk Cost |
|---:|---|---|---:|---:|---|
| **1** | **`P0 — GO`** | **Persistent Layer-MoE `FITQ` Sub-Megakernel (`moe_fitq_layer_pipe_worker`)** + parallel in-worker reduce/epilogue/SwiGLU/FWHT/axpy + `nt>4` strip loop + skip `q4_dcache_flush_inv(sl)` on static/pinned `n_misses==0` + pre-allocated `ctx->moe_groups` | **`−600`** (`K=1`) / **`−3,800`** (`K=8`) | **`−3.5 to −6.5 ms`** (`K=1`) / **`−14.0 to −24.0 ms`** (`K=8` verify!) | `0` extra VTCM (reuses `expert_buf[0/1]`; optional 2-expert coalesce in `2,176 KiB` slot for `t2`!); `<512 B` stack; low risk (mirrors `dn_rec_wave_pipe_worker`!). |
| **2** | **`P0 — GO`** | **Persistent `q4_hc_read` Sub-Megakernel** (`1` dispatch fusing `norm+inj+actq` → `w_down` → parallel `scale+silu+actq` → `w_up_mix`) + **pre-kick `hc.w_down` uDMA before `q4_hc_write`** + **pre-kick `w_qkv`/`w_q`/`w_router` during `w_up_mix`** | **`−323`** (`K=1` & `K=8`) | **`−2.0 to −3.8 ms`** (`K=1`) / **`−2.5 to −4.5 ms`** (`K=8`) | `0` extra VTCM (reuses `expert_buf[0/1]`, keeps `hn_use` in L1D per `NG-HW-VTCM-SCALAR`!); `<512 B` stack. |
| **3** | **`P1 — GO`** | **Zero-Bubble GDN & QSA Sequence-Mixer Pipelines:** (a) Async GDN S-wave-3 write-back behind fused `dn_gnorm + w_out act_quant`; (b) Kick `s_wave0` before `ssm_a/softplus`; (c) Chained single-quant `q4_linear_pair_shared_x(w_qkv, w_gate)`; (d) Reuse `w_q` `Q8` act across QSA `w_k/w_v/w_ik/w_iq` + **8T parallel QSA Q/K norm+RoPE+KV store** + pre-allocated `sel_buf/heap_buf` | **`−100`** (`K=1`) / **`−115`** (`K=8`) | **`−1.5 to −2.8 ms`** (`K=1`) / **`−2.0 to −3.5 ms`** (`K=8`) | `0` extra VTCM (`dn_gnorm` reads DDR `o_buf`, zero alias with `gdn.s_tile` write-back!); zero stack growth. |
| **4** | **`P1 — GO`** | **8T HVX `lm_head` Top-16 Filter** (`q4_extract_topk_row`, kills `1.99M`-elem scalar scan @ `K=8`) + **Super-Tiled `B_pairs=2..4` `q4_pipe_i8_worker`** (cuts Mode A2 prefill HMX sync barriers `2–4×` + overlaps `uDMA` with `epi(last)`!) | **`−64..96` HMX syncs/mat** (`P=512`) | **`−1.0 to −2.0 ms`** (`K=8` `lm_head` top-16) / **`+8–15%`** (`pp512` Mode A2 HMX prefill) | Uses existing Map 5.2A (`wgt_crot[0/1]` `2×512 KiB` holds `B_pairs=4` at `K_chunk=512`!); `<512 B` stack. |
| **5** | **`P2 — TEST-CEILING-FIRST`** | **Cross-Operator `shared_expert` → `routed_expert[0]` & Final Expert → Next-Layer `hc_attn.w_down` uDMA Pre-Kick** (re-order `shared` `w_down` into `slot 0` while `slot 1` fetches `hit_list[0]`; keep `hit_list[last]` in `cur_buf` while `nxt_buf` prefetches `L+1` `hc_attn.w_down`) | `0` barriers (hides **`80` cold-start uDMA stalls/tok**) | **`−0.8 to −1.8 ms`** (`K=1` & `K=8`) | Needs clean VTCM handoff token (`preloaded_slot`) between `moe_fused.c` & `q4_engine.c`; verify `prof->dma_wait_pcycles` delta first! |

**Combined Realistic Ceiling (`Ranks #1–#5` on `100%` RAM-resident `V4_fitq_10g`):**
- **Barriers eliminated:** `K=1`: **`1,600 → ~577` (`−64%`)**; `K=8` verify: **`~4,861 → ~623` (`−87%`)**!
- **Estimated end-to-end wall-time cut:** **`−8.8 to −16.9 ms/tok` at `K=1`** (`+22–35%` raw TG toward `~27–31 tok/s` `W1`), and **`−19.5 to −34.0 ms/verify` at `K=8` `DFlash2`** (`+30–48%` verify throughput toward `~75–95+ tok/s` effective @ `AL=5.5`)!

---

## 5. Explicit `NO-GO` Filters (Do NOT Build on Hexagon `v81`!)

| ID | Rejected Megakernel Idea | Why It Fails on `SM8850` Hexagon `v81` (Rule #1 / Rule #2 / Evidence) |
|---|---|---|
| **MK-NOGO-1** | **Single monolithic 40-layer bytecode-interpreter megakernel** (`HazyResearch/Megakernels` / `MPK` verbatim) | Harmony ALREADY has `0` host launches inside `q4_dsp_run_ring_loop`. Adding a per-thread opcode interpreter + dynamic VTCM page table adds scalar dispatch overhead, clashes with `Mode A/B/C/A2/D` VTCM overlays, risks `4 KiB` FastRPC stack overflow, and contradicts `arXiv:2610.35336v1` (2–4 specialized sub-megakernels beat monoliths by `21–28%`) and `arXiv:2611.00495v1` (ordering overhead can regress `−5.7%`). |
| **MK-NOGO-2** | **Using HMX (`32×64` crotons) during `K=1..8` decode / `DFlash2` verify** | At `K=1..8`, `32`-row HMX wastes `75–96.9%` of MAC lanes, adds HVX unpack + `5-stage vshuffvdd` transpose + `bias` overhead, and `K=1..8` is strictly LPDDR5X-bandwidth bound (`arXiv:2611.00495v1`: filling idle compute units gives `0%` gain when memory BW is saturated!). Reserve HMX strictly for `batch_k >= 16` prefill & 27L ViT. |
| **MK-NOGO-3** | **Unbounded spin loops or locking HVX on a 9th "DMA/HMX producer" thread** | Violates `NG-SYS-04` (watchdog/thermal lockup), `NG-FASTRPC-10S-WDOG` (10.0 s CDSP PD kill), and the live `#388` `arm20b` 9th-HVX-lock bug (SM8850 has strictly 8 hardware HVX units; Worker 0 already owns the single HW uDMA channel!). Keep `q4-hmx-q` pure-HMX (zero HVX lock) and guard every spin loop cleanly. |
| **MK-NOGO-4** | **Placing activation/intermediate scratch (`buf_hn`, `buf_moe_g`, `xq`) or uDMA descriptors in VTCM when touched by scalar C** | Violates `NG-HW-VTCM-SCALAR` (**`5.05×` live silicon slowdown** on uncacheable scalar-VTCM bridge, invisible in `hexagon-sim`!) and `NG-HW-04` (`0x8000040d` fault if uDMA descriptors sit in VTCM). Only pure `128 B` HVX `vmem()` / HMX `mxmem` arrays belong in VTCM. |
| **MK-NOGO-5** | **Per-tile uDMA on tiny matrices (`< 512 KiB`) or speculative mispredicted cross-layer expert prefetch** | Violates `NG-PERF-UDMA-SMALL` (`Arm3_udma` regressed `hc +16.7%`, `shared +47.8%`, `df2 +25.3%`!) and `NG-SYS-02` (wasted DDR/UFS BW on mispredicted experts). Only prefetch **deterministic** next weights (`hc.w_down`, `w_qkv`, `w_q`, `w_router`) or **post-router** confirmed `hit_list[]` experts. |
| **MK-NOGO-6** | **Multi-GPU EP/TP RDMA/NVLink megakernel schemes (`FlashDMoE`, `Weave`, `MegaFlux`, `FuseFlow`, `vllm#72606`, `flashinfer#9400`)** | Single-SoC `SM8850` has `0` inter-GPU communication; borrow only single-device producer-consumer tile pipelining. |

---

## 6. Strict License Audit & Verified Canonical Source Index

| Repo / Source | Verified License | Permitted Use in Harmony | Canonical URL |
|---|---|---|---|
| `HazyResearch/Megakernels` | **`MIT`** | Algorithm/design reference | [github.com/HazyResearch/Megakernels](https://github.com/HazyResearch/Megakernels) |
| `HazyResearch/ThunderKittens` | **`MIT`** | Algorithm/design reference | [github.com/HazyResearch/ThunderKittens](https://github.com/HazyResearch/ThunderKittens) |
| `mirage-project/mirage` (`MPK`) | **`Apache-2.0`** | Algorithm/design reference | [github.com/mirage-project/mirage](https://github.com/mirage-project/mirage) |
| `flashinfer-ai/flashinfer` | **`Apache-2.0`** | Algorithm/design reference | [github.com/flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) |
| `vllm-project/vllm`, `sgl-project/sglang` | **`Apache-2.0`** | Algorithm/design reference | [`vllm#72606`](https://github.com/vllm-project/vllm/pull/72606), [`sglang#57182`](https://github.com/sgl-project/sglang/pull/57182) |
| `ggml-org/llama.cpp` | **`MIT`** | Algorithm/design reference | [`llama.cpp#33963`](https://github.com/ggml-org/llama.cpp/pull/33963), [`#34506`](https://github.com/ggml-org/llama.cpp/pull/34506), [`#34467`](https://github.com/ggml-org/llama.cpp/pull/34467) |
| `wafer-ai/wafer-data`, `wafer-ai/gpu-perf-engineering-resources` | **`None` (Unlicensed)** | **QUARANTINED** — public blog/concepts only; **0 code copying** | [wafer.ai](https://wafer.ai) |
| `Kog AI` monokernel | **Proprietary** | **QUARANTINED** — concepts only; **0 code copying** | [kog.ai](https://kog.ai) |

**Canonical Blogs & arXiv Papers (Clean-Room Architectural References):**
- Stanford Hazy Research Blog: [Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B (May 27, 2025)](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- arXiv 2025–Dec 2026: [`2512.22219`](https://arxiv.org/abs/2512.22219) (`MPK`), [`2604.13327`](https://arxiv.org/abs/2604.13327) (`Event Tensor`), [`2605.11581`](https://arxiv.org/abs/2605.11581) (`Ada-MK`), [`2607.18002`](https://arxiv.org/abs/2607.18002) (`ExpertPlex`), [`2609.04244`](https://arxiv.org/abs/2609.04244) (`MonoMoE`), [`2609.12379`](https://arxiv.org/abs/2609.12379) (`ForgeMegakernel`), [`2610.00671`](https://arxiv.org/abs/2610.00671) (`MegaFlux`), [`2610.35336`](https://arxiv.org/abs/2610.35336) (*One Megakernel is Not Enough*), [`2610.37200`](https://arxiv.org/abs/2610.37200) (`PipeLink`), [`2611.00495`](https://arxiv.org/abs/2611.00495) (*Understanding GPU Megakernels: Why Residency Can Mislead*), [`2611.00506`](https://arxiv.org/abs/2611.00506) (*Weights That Stay*), [`2611.16248`](https://arxiv.org/abs/2611.16248) (`MegaOps`), [`2611.27765`](https://arxiv.org/abs/2611.27765) (`Weave`), [`2611.36424`](https://arxiv.org/abs/2611.36424) (`cuDNN Linear Attention` GDN/GDN-2), [`2612.16414`](https://arxiv.org/abs/2612.16414) (`FuseFlow`).
