# LLM Community Frontier Delta Sweep (Dec 10–13, 2026)

> **Date:** December 13, 2026 (strict **48–72 hour net-new delta**: Dec 10–13, 2026 UTC)  
> **Target System:** **Harmony** — bare-metal Qualcomm Hexagon `v81` (`SM8850` / Snapdragon 8 Elite Gen 5, `16 GB` LPDDR5X, Android 16, UFS 4.1 `~3.55 GB/s`, Adreno `840v2` `18 MB` HPM, Oryon `v3` `2P+6p`) running **`Qwen/Qwen4-35B-A3B`** (`Apache-2.0`: 40L × 256E top-8 MoE, 30 GDN + 10 QSA, `blk.1` Engram `PLE`, native MTP `blk.40`, `DFlash2` drafter, 27L ViT).  
> **Scope & Deduplication Rule:** Strictly **net-new** papers, PRs, commits, and Hugging Face releases from **Dec 10–13, 2026** not covered in [`BEYOND_DDR_AND_SM8850_DEC12_2026.md`](BEYOND_DDR_AND_SM8850_DEC12_2026.md) or [`EXTRAPOLATE_DEC13_USER_LINKS.md`](EXTRAPOLATE_DEC13_USER_LINKS.md). Dedicated Engram/PLE hardware quantization formats are tracked separately in `ENGRAM_HW_QUANT_DEC13_2026.md`.  
> **License Gate:** Every code/artifact recommendation is audited against Harmony's **`Apache-2.0` / `MIT`** policy. Unlicensed (`None`), `AGPL-3.0`, `CC-BY-NC-4.0`, and `other`-licensed repos are explicitly quarantined below (math concepts only where applicable; zero code copying).

---

## Executive TL;DR — Top 8 Net-New Dec 10–13 Breakthroughs & Immediate Harmony Alerts

1. **🚨 IMMEDIATE `P0` FOR `fitq v1.0.4` QUANTIZATION PIPELINE (`Morrowmake/fitq#31`, `#21`, `#28`, Dec 12, `Apache-2.0`):**
   - **`fitq#31` (open):** `_AttnMemo.__init__` holds strong references to the prior layer's attention & MLP modules during `run_auto_sensitivity`, keeping **2 layers' FP32 experts resident simultaneously** (`+27 GiB` host RAM leak → OOM on 64 GB SM80). Apply this patch before launching `v4` Colab sweeps.
   - **`fitq#21` & `#28` (closed, negative E2E A/B):** Speculative coupled Schur / fine-CD / hybrid dyadic MoE `H_out` experiments **regressed** in controlled end-to-end A/B and were dropped. Crucially, an isolated equal-bpw **4K vs. 2K calibration A/B on `Qwen4`** showed **4K shifted bit allocation without improving KL** (prior gains were confounded by `+0.30 bpw` + `58` leaked eval records in `fitq-4k-7domain-calib`). **Do not burn GPU hours chasing 4K calib or Schur/fine-CD.**
2. **🚨 `P0` SPECULATIVE DECODING WIN — Cumulative-Reach Draft Cutoff (`turboderp-org/exllamav3#641`, `v1.7.3`, Dec 12, `MIT`):**
   - `EXL3_ADAPTIVE_DRAFT` truncates `DFlash2` verification blocks by **cumulative acceptance probability** ($\prod_{i=1}^k p_i < \tau_{\text{reach}}$) rather than per-token thresholds. On MoE targets, each extra verified draft token activates additional unique experts across 40 layers, directly multiplying LPDDR5X traffic while yielding zero tokens once any earlier position rejects. **Direct `GO (P0)` for Harmony `DFlash2` verify.**
3. **🚨 `P0` HEXAGON `v81` KERNEL FUSIONS (`ggml-org/llama.cpp#34506`, `#34467`, `#34453`, Dec 12, `MIT`):**
   - **`#34506`:** Refactors Hexagon `SSM_CONV` to an in-place VTCM epilogue pipeline fusing downstream Q/K `RMS_NORM+SCALE` (`L2Norm`), eliminating DDR round-trips and `48` ops/pass on GDN models (`+1–5%` E2E on 4B+).
   - **`#34467` & `#34453`:** Generic `NORM + GLU + MM` HMX/HVX activation pipeline, paired `f32` `sigglu` (`-36.8%` HVX packets), and fast native `f16` `ssm-conv4` + in-place `f16` `silu` (`-18.21%` / `-6.95 ms` on `SSM_CONV`).
4. **🚨 `P0` QSA LONG-CONTEXT INDEXER `top_k` (`ikawrakow/ik_llama.cpp#3128`, Dec 12, `MIT`):**
   - Eliminating `4×` pre-`top_k` expansion of Qwen4's `R=4` compressed QSA indexer scores delivered **`+24%` TG and `+17%` PP at `32K` context** on `Qwen4-35B-A3B`. Audit Harmony's QSA indexer path to guarantee `top_k` operates in compressed block space before index expansion.
5. **🚨 `P0` HYBRID SPECULATIVE CORRECTNESS GUARDS (`ik_llama.cpp#3149`, `#3145`, `lxe/q4x@f6434addd9`, Dec 12, `MIT`):**
   - On hybrid/recurrent models (`Qwen4` GDN), rolling back on a rejected draft **must NOT restore the sampler RNG state** (`#3149`, `q4x@f6434addd9`), or rejections replay identical random draws and double-advance logit biases. Similarly, `#3145` enforces refusing partial KV trim / non-prefix prompt cache reuse when recurrent GDN state cannot be rewound.
6. **⚠️ `TEST-CEILING-FIRST` KV-ROTATION WARNING (`Trans-KV`, `arXiv:2612.16389v1`, Dec 10):**
   - Rotating K/V **raises** attention error on models with separate K/V projections and **lowers** it on shared-projection sparse MoEs; blockwise K/V alignment + prefix-query bit allocation cuts full-context attention NMSE by **`64.8%` / `81.2%`** vs. 2-bit KIVI (`384–448 B/tok/KV-head`). Run a real-KV A/B before adding WHT rotation to Harmony's 10 separate-projection `QSA` KV layers.
7. **Acceptance-Aware Draft Quantization (`OPQSpec`, `arXiv:2612.16478v1`, Dec 10) & Nested SSD-Residual MoE (`APRO-MoE`, `arXiv:2612.16084v1`, Dec 10):**
   - `OPQSpec` allocates draft bitwidths via activation-weighted reconstruction + cosine + feature-KL proxy (`5.76 → 6.48` accepted tokens; **clean-room math only — repo has no license**).
   - `APRO-MoE` keeps an executable low-bit base for every expert in RAM and streams *only* precision-refinement residuals from SSD for high-accumulated-weight experts (`10.0–20.9×` on 122B–397B MoEs) — blueprint for a future UFS 4.1 `t2→t4` upgrade tier on `SM8850`.
8. **Apple Metal / UMA & Mobile GPU Cross-Pollination (`PolyStrata@24cd977df5`, `lookatmyquant v0.8.1` + `#25`, `TensorFold@dfc9e456ce`, Dec 11–12):**
   - `PolyStrata` confirmed **read-only GDN/PLE verify (`RO-GDN`) is slower than inline snapshots on UMA** (now default OFF!), decoupled 8-row Hyper-Connection RMSNorm into persistent `512 KiB` scratch (`-33×` norm loads), and tightened Omni-Tree `SAM` override so short n-gram matches do not hijack stronger neural drafts.
   - `lookatmyquant#25` sized Qwen4 QSA `head_dim=256` into `48 KiB` SRAM via `16`-token tiles (`Q8=48 KiB`, `BF16=32 KiB`); `llama.cpp#34072` warns against holding `Q` in registers above `head_dim=64` on GPUs; `TensorFold` removed `metal::sign()` from the Qwen4 `PLE` gate kernel.

---

## 1. Brand-New arXiv Papers (Dec 10, 2026 Submission Batch)

*Note: arXiv publishes on weekdays; the `2026-12-10` batch (`2612.159xx–2612.173xx`) is the latest index drop prior to the Dec 12–13 weekend.*

### 1.1 `OPQSpec`: Outlier-Preserved Quantization for Speculative Decoding
- **Source:** Ziyang Ma, Zihong Zhang, Zuchao Li, Baoyuan Qi — [`arXiv:2612.16478v1`](https://arxiv.org/abs/2612.16478) (Dec 10, 2026). Companion repo `whucs21Mzy/OPQSpec` has **NO license (`lic=None`)** → **strictly clean-room math from paper only.**
- **Core Mechanism:** Quantizing a drafter via standard perplexity/MSE can depress acceptance rate $\alpha$ enough to erase draft-speed gains. `OPQSpec` scores mixed-precision sublayer allocations against the full-precision draft using a composite acceptance proxy: **activation-weighted reconstruction + cosine similarity + feature-distribution KL divergence**, paired with an empirical pre-verification window overlapping low-bit drafting with target verification.
- **Measured Results:** Improves mean accepted tokens from **`5.76 → 6.48`** on a 7B→70B PEARL pipeline, achieving up to **`6.06×`** E2E speedup over autoregressive target decoding.
- **Harmony Extrapolation (`GO — P1`):** When quantizing Harmony's next `DFlash2` `.q4d` drafter (currently paired with `toriset` live-target Hessian calibration), replace pure MSE sublayer bitwidth allocation with `OPQSpec`'s acceptance-weighted composite score (especially protecting `attention_conv`, `mlp_conv`, `candidate_selector` projections, and sensitive layers) so `W4`/`mixed-W4/W8` drafting preserves full acceptance length $\tau$.

### 1.2 `Trans-KV`: Geometry-Decoupled Dual-Regime Streaming KV Quantization
- **Source:** Qifei Wu — [`arXiv:2612.16389v1`](https://arxiv.org/abs/2612.16389) (Dec 10, 2026).
- **Core Finding (CRITICAL FOR `Qwen4` `QSA`):** In fixed-width comparisons on Gemma-4, **orthogonal rotation (Hadamard/WHT) of K/V *raises* attention error on models with separate K/V projections, while *lowering* it on sparse MoE models with shared projections.** `Trans-KV` avoids blind rotation via **blockwise K/V alignment** to choose representation geometry and **observed prefix-query-guided bit allocation** across key channels and value positions (zero external calibration).
- **Measured Results:** At `384 B/tok/KV-head`, cuts geometric-mean full-context attention-output NMSE by **`64.8%`** (dense) and **`81.2%`** (sparse) vs. 2-bit KIVI. At `448 B/tok/KV-head` up to `16,384` tokens, meets a `0.02` non-inferiority margin vs. `BF16` across six task groups.
- **Harmony Extrapolation (`TEST-CEILING-FIRST`):** `Qwen4-35B-A3B` has only `10` full-attention (`QSA`) layers (`head_dim=256`, separate K/V projections; Harmony Wave 2 already ships `K8V4_G64` / `INT8_SYM` HVX kernels). **Do NOT blindly turn on Hadamard K/V rotation** without first running a 5-minute real-activation A/B comparing unrotated vs. rotated `K8V4`/`Q4_0` attention output NMSE on `Qwen4` `QSA` layers. Also evaluate lightweight prefix-query channel weighting if pushing `QSA` KV below `K8V4` for `128K–256K` contexts.

### 1.3 `APRO-MoE`: Adaptive Precision Offloading for SSD-Backed MoE Serving
- **Source:** Wei Xiong, Jie Zhang, Zitao Wang, Yang Tian — [`arXiv:2612.16084v1`](https://arxiv.org/abs/2612.16084) (Dec 10, 2026).
- **Core Mechanism:** Instead of loading *whole* experts from SSD on demand (which stalls prefill and speculative verification when many experts fire at once), `APRO-MoE` uses a **nested weight representation**:
  1. Keep an executable **low-precision base** for *every* expert resident in RAM (zero SSD stall on cold experts).
  2. Track recent routing history by **accumulated gating weight** and stream **only missing precision-refinement residuals** from SSD for high-impact experts.
- **Measured Results:** **`10.0–20.9×`** request-level throughput gain over whole-expert SSD offloading on `Qwen3.5-122B-A10B` and `Qwen3.5-397B-A17B`.
- **Harmony Extrapolation (`HOLD` on 16 GB `Qwen4-35B`; `GO` blueprint for `V4` High-IQ tier / future 80B+ MoEs):** Harmony's `~10 GiB` `FITQ v4` (`t2`/`t4`) fits 100% in `16 GB` LPDDR5X already. However, `APRO-MoE`'s nested-residual concept maps cleanly to **`UFS 4.1` (`3.55 GB/s`)** if Harmony later adds either: (a) a "High-IQ UFS Residual" mode keeping all `10,240` experts in RAM at `t2` (`~8.5 GiB`) and streaming compact `2-bit` refinement residuals from UFS for the hottest ~15% experts during deep reasoning, or (b) scaling Harmony to `80B–122B` MoEs on `16 GB` phones.

### 1.4 Statistical Noise & Autonomous Optimization Guardrails (3 Papers, Dec 10)
- **`Your Research Loop Is Measuring Noise`** — Brian Jalaian, Venkat R. Dasari ([`arXiv:2612.15967v1`](https://arxiv.org/abs/2612.15967)): Re-executing 16 quantization/distillation conditions 30× (`480` runs, `7,680` trials) proves **4-bit quantization adds `0.21–0.89` acc-pt replicate SD of its own** (vs. `0.09–0.32` pre-quant), and single-run **best-of-1 accept rules retain `45.8%` of strictly neutral changes**.
- **`StackEvolve`** — Haoyu Zheng et al. ([`arXiv:2612.16914v1`](https://arxiv.org/abs/2612.16914)): Verification-first multi-agent systems optimization using **same-node interleaved AB/BA benchmarking**, small-sample sequential gating, evidence-only review, and whole-step rollback (`2.32×` whole-step speedup on `verl`, blocking timing false positives).
- **`Anytime-Valid LLM Evaluation`** ([`arXiv:2612.17256v1`](https://arxiv.org/abs/2612.17256)): Accounts for within-task clustering in sequential paired model comparisons.
- **Harmony Extrapolation (`GO — Process Reinforced`):** Directly validates Harmony's thermal-pinned interleaved A-B-B-A silicon discipline (which just caught a `-3.7%` Dekker-spin regression in `v41` on Oryon `v3`) and warns Quantization never to accept single-seed `±0.2` benchmark blips in `FITQ` sweeps.

### 1.5 Mobile Video Streaming & Other Dec 10 MoE Papers
- **`EfficientStream`** — Ahmed Heakl et al. ([`arXiv:2612.17232v1`](https://arxiv.org/abs/2612.17232)): Real-time mobile streaming video VLM on **hybrid** architectures — caches context once, **evicts old chunks *only* from attention layers to disk** (reloading without re-encoding frames when queried about the past), and applies rollout-based timing correction (`+7.8%` OVO-Timing F1). **`HOLD` (P2):** Directly applicable if extending Harmony's 27L ViT to continuous camera streaming over UFS 4.1.
- **`Stand Alone, Improve Together`** ([`arXiv:2612.16026v1`](https://arxiv.org/abs/2612.16026)): Collaborative external-device compensation for aggressively quantized edge LLMs (`NO-GO` for offline single-phone Harmony).
- **`GC-ECO`** ([`arXiv:2612.16465v1`](https://arxiv.org/abs/2612.16465)), **`Alcor`** ([`arXiv:2612.16088v1`](https://arxiv.org/abs/2612.16088)), **`Dual-Column TP`** ([`arXiv:2612.16928v1`](https://arxiv.org/abs/2612.16928)): Multi-GPU EP/TP MoE serving (`NO-GO` for single-SoC `SM8850`).
- **HBF Single-GPU MoE** ([`arXiv:2612.17137v1`](https://arxiv.org/abs/2612.17137)): High-Bandwidth Flash integration for future HBF hardware (`NO-GO` near-term; concept mirrors UFS prefetch).

---

## 2. `Morrowmake/fitq` (`Apache-2.0`) — Critical Post-`v1.0.4` (`5c79229ec6`) Delta

`Morrowmake/fitq` `main` remains at `5c79229ec6` (`v1.0.4`, `2026-12-12T07:55Z`, folding ROCm `#22`, default `--pack-mode single-doc`, `/dev/shm` RAM budget accounting, `--role-widths`, `--sim-tp`, and safe `#28` items: `conv1d` seam masking + opt-in auto seq/sens). **Between `08:10Z` and `21:52Z` on Dec 12, five PRs landed that directly impact Harmony's `v4` quantization pipeline:**

| PR / Release | Status (Dec 12 UTC) | Key Technical Finding | Action for Harmony (Quantization) |
|---|---|---|---|
| **[`Morrowmake/fitq#31`](https://github.com/Morrowmake/fitq/pull/31)** | **Open** (`20:17Z`) | **`_AttnMemo` strong-reference RAM leak in `run_auto_sensitivity`:** `_AttnMemo.__init__` holds references to the previous layer's attention & MLP modules, keeping **2 layers' FP32 experts resident simultaneously** (`+27 GiB` host RAM leak → OOM on 64 GB SM80). | **🚨 `GO (P0)`:** Cherry-pick/apply `#31` (release `_AttnMemo` with its layer) in `colab_v4_v104_driver.py` before running `v4` sensitivity sweeps. |
| **[`Morrowmake/fitq#21`](https://github.com/Morrowmake/fitq/pull/21) & [`#28`](https://github.com/Morrowmake/fitq/pull/28)** | **Closed** (`08:10Z` / `20:15Z`, unmerged) | **Two critical negative A/B results:** (1) Coupled Schur / fine-CD refit & hybrid dyadic MoE `H_out` **regressed** in controlled E2E A/B (`#28` dropped them). (2) Isolated equal-bpw **4K vs. 2K calibration A/B on `Qwen4`** showed **4K shifted bit allocation without improving KL** (earlier 3.20 vs. 3.50 win was confounded by `+0.30 bpw` + `58` leaked eval records in `fitq-4k-7domain-calib`, `4/84` in the 84-doc slice). | **🚨 `NO-GO` (Saves GPU hours!):** Stay on clean stock `v1.0.4` `default_calib.jsonl.gz` (2K `--pack-mode single-doc`) and **skip** Schur/fine-CD/dyadic `H_out` and 4K calib sweeps. Audit any custom calib set against `default_eval.jsonl.gz` for leakage! |
| **[`Morrowmake/fitq#30`](https://github.com/Morrowmake/fitq/pull/30)** | **Closed** (`21:44Z`, unmerged) | Reusing packed row scales across one-sided LDLQ blocks measured strictly neutral on RTX PRO 6000 (`1.0006×` gate/up, `0.9992×` down). | **`NO-GO`:** Do not bother porting. |
| **[`Morrowmake/fitq#32`](https://github.com/Morrowmake/fitq/pull/32)** | **Open** (`21:52Z`, supersedes `#29`) | Accelerates fused SyAv `t2` (`keep=2048`, 320-thread block + conservative integer pruning bound before FP32 scoring) and `t3` (`keep=128`, warp-distributed parent groups) **specifically on RTX Blackwell `SM120`/`SM121`**. | **`HOLD`:** No effect on Colab `A100` (`SM80`) / `H100` (`SM90`); useful only if building quants on `SM120`/GB10. |
| **[`Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake)** | **HF Updated** (`Dec 11`, `Apache-2.0`) | `v1.0.2` rebuild (`13.922 GiB` text + `~20.5 GB` `int8row` PLE) cut 84-doc `eval_v4` (`72×4K + 12×16K`) forward KL by **`-43.63%`** (`0.082501 → 0.046506`), Top-1 `91.18% → 93.26%`, high-confidence flips `424 → 178`, `ΔPPL +2.25% → +0.82%`. | **Baseline target:** Strong quality reference anchor for Harmony's `v1.0.4` `~10 GiB` mobile `t2`/`t4` budget. |

---

## 3. Hexagon `v81`, Adreno OpenCL, Vulkan, Apple Metal/MLX & Edge Engine Delta (Dec 11–13)

### 3.1 `ggml-org/llama.cpp` — Hexagon `v81`, Adreno OpenCL & Vulkan (`MIT`)
- **`ggml-hexagon` (4 commits, Dec 12):**
  - **[`#34506`](https://github.com/ggml-org/llama.cpp/pull/34506) (`8612d68197`):** Refactors token-major `SSM_CONV` into an **in-place VTCM epilogue pipeline** with segment-based output routing, fusing downstream Q/K `RMS_NORM+SCALE` (`L2Norm`) directly into `SSM_CONV`. Eliminates DDR round-trips and **`48` ops/pass** on GDN models (`+1–5%` on 4B+ models). **Direct `GO (P0)` for Harmony `dsp/deltanet_hmx.c`!**
  - **[`#34467`](https://github.com/ggml-org/llama.cpp/pull/34467) (`65c49a2e29`):** Adds `NORM + GLU + MM` fusion and a unified `MM` activation pipeline (`MUL_MAT`, `MUL_MAT_ID`, `MUL_MAT_NX` across HMX-W8A8, HMX-F16, HVX). **Validates Harmony's fused HVX/HMX epilogue direction.**
  - **[`#34453`](https://github.com/ggml-org/llama.cpp/pull/34453) (`8b80239087`):** Pairs `f32` `sigglu` sigmoid (`-36.8%` packets, `-2.26%` `SIGMOID+MUL`) and adds fast native `f16` `ssm-conv4` + in-place `f16` `silu` (`-18.21%` / `-6.95 ms` on `SSM_CONV`). **Direct `GO (P1)` check for Harmony's `hvx_elem_v81.S` / `conv1d4_silu`!**
  - **[`#34443`](https://github.com/ggml-org/llama.cpp/pull/34443) (`1f48d0c2df`):** Hexagon DMA pipeline cleanup.
- **`ggml-opencl` (7 commits, Dec 11–12 — Adreno-specific traps!):**
  - **[`#34505`](https://github.com/ggml-org/llama.cpp/pull/34505) (`b7eeced21d`):** Uses **32-bit indexing** in MoE activation reorder (fixes `ushort` overflow above `65,535` tokens×experts!).
  - **[`#34448`](https://github.com/ggml-org/llama.cpp/pull/34448) (`5b710994a2`) & [`#34447`](https://github.com/ggml-org/llama.cpp/pull/34447) (`a48159cd99`):** Adreno `850` FlashAttention older-compiler build fix + dropping legacy `cvt.cl` `printf` compiler workaround.
  - **[`#34337`](https://github.com/ggml-org/llama.cpp/pull/34337) (`d3178706c4`):** Do NOT fuse `q4_K` gate/up GLU when output overlaps input (aliasing hazard).
  - **[`#34339`](https://github.com/ggml-org/llama.cpp/pull/34339) (`cbd1574123`) & [`#34338`](https://github.com/ggml-org/llama.cpp/pull/34338) (`c47b51df19`):** Unflatten copy destination index once per work-item on Adreno; Taylor-series small-input `ELU` accuracy fix on Adreno.
- **`ggml-vulkan` (2 commits, Dec 11–12):**
  - **[`#34092`](https://github.com/ggml-org/llama.cpp/pull/34092) (`2fff9e6bad`):** Allows `RMS_NORM_MUL_ROPE` to overwrite the norm input in-place (zero extra buffer write!).
  - **[`#34072`](https://github.com/ggml-org/llama.cpp/pull/34072) (`a96a04da02`):** Disables FlashAttention `q_in_regs` above `head_dim=64` (register-spill cliff — directly relevant when sizing Adreno `840v2` Vulkan/OpenCL FA kernels for `Qwen4` `head_dim=256`).

### 3.2 `turboderp-org/exllamav3` (`MIT`, `v1.7.3`, Dec 12)
*(Note: repo lives under `turboderp-org/exllamav3`, `1,988★` — `turboderp/exllamav3` returns 404.)*
- **[`PR #641`](https://github.com/turboderp-org/exllamav3/pull/641) (`39cb74e7b0`, follow-up `4d762c55ae`):** Adds `EXL3_ADAPTIVE_DRAFT` (`DraftConfidenceCalibrator`) with **cumulative-reach draft cutoff (`reach_cut`)** and separate default thresholds for block (`DFlash2`) vs. AR drafters. Because MoE verification activates extra experts per draft position and discards everything after the first rejection, cutting blocks by cumulative chain probability $\prod p_i$ cuts wasted expert bandwidth immediately. **`GO (P0)` for Harmony!**
- **[`PR #490`](https://github.com/turboderp-org/exllamav3/pull/490) (`bfbda87870`, follow-up `2d8a9cd613`):** Flips `EXL3_DFLASH2_HOST_CB=1` ON by default — keeps `DFlash2` selector codebooks (`predecessor_codebook`/`successor_codebook`, `248,320 × 256`) in pinned host RAM accessed via zero-copy device alias with no speed loss. (Confirms selector codebooks are tiny-bandwidth point lookups — keep them out of precious VTCM/SRAM on `SM8850`!)

### 3.3 `ikawrakow/ik_llama.cpp` (`MIT`, Dec 11–12)
- **[`#3128`](https://github.com/ikawrakow/ik_llama.cpp/pull/3128):** **Grouped QSA indexer `top_k` on CPU (`+24%` TG, `+17%` PP at `32K` context on `Qwen4-35B-A3B`)** — stops expanding compressed `R=4` indexer scores `4×` before selecting `top_k=2051` entries. **🚨 `GO (P0)`:** Verify Harmony's Hexagon/CPU QSA indexer runs `top_k` on compressed `R=4` block scores before emitting KV indices.
- **[`#3147`](https://github.com/ikawrakow/ik_llama.cpp/pull/3147):** Fuses `qwen4exp` Hyper-Connection combine (`FMA`), grouped `rms_norm`, and `Q8_1` activation quantization for prompt batches — drops normalized-stream write-back and reuses saved scale + norm weight directly in `mix`. **`GO (P1)` for Harmony prefill (`M >= 8`).**
- **[`#3149`](https://github.com/ikawrakow/ik_llama.cpp/pull/3149):** **Hybrid speculative sampler-state fix** — on draft rejection, restore ONLY model/GDN state, **never** the sampler RNG state (prevents RNG replay & double-advancing expiring logit biases). Plus **`#3137`** (ignore special tokens when comparing MTP companion GGUFs). **`GO (P0)` correctness check!**
- **[`#3145`](https://github.com/ikawrakow/ik_llama.cpp/pull/3145):** **No stale recurrent state on hybrid models** — disables context shift, refuses `-spf`, and re-evaluates non-prefix `--prompt-cache` sessions from start on recurrent/hybrid models. **`GO (P0)` guardrail for Harmony session/prefix cache!**
- **[`#3141`](https://github.com/ikawrakow/ik_llama.cpp/pull/3141):** Fixes `Qwen4` QSA block construction. **[`#3142`](https://github.com/ikawrakow/ik_llama.cpp/pull/3142):** `IQ4_NT` exact columns with MoE expert cache.

### 3.4 `simplexai-labs/PolyStrata` (`MIT`, `2,566★`, Dec 12)
- **[`24cd977df5`](https://github.com/simplexai-labs/PolyStrata/commit/24cd977df5) (merged via `b67a665030`, Metal Track 3):**
  1. **Warp-split Gate/Up `NR=2` + 64-bit `uint2` loads:** Eliminated register spill, boosting `Q4_K`/`Q5_K` decode bandwidth by **`~50%`** (plus zero-barrier `lut_const` grouped `IQ2_XS`/`IQ2_S` fused Gate+Up+SwiGLU).
  2. **Persistent `512 KiB` GR RMSNorm scratch (rows 5–8):** Decoupled 8-row Hyper-Connection RMSNorm staging, **removing `33×` redundant norm loads**! **`GO (P1)` check for Harmony's 4-stream HC RMSNorm during multi-token verify/prefill!**
  3. **Opt-in read-only GDN/PLE verify (`RO-GDN`) — default OFF on UMA:** Explicitly notes that on unified memory architectures (Apple Silicon UMA, and by analogy `SM8850` unified LPDDR5X!), **inline state snapshots beat read-only verify**. Saves Harmony from wasting engineering effort on `RO-GDN`.
  4. **Tightened Omni-Tree `SAM` override (`STRATA_POLY_OMNI_TREE`):** Stops short suffix-automaton matches from hijacking stronger neural (`DFlash2`/MTP) drafts. **`GO (P1)` for Harmony hybrid `SAM + DFlash2` arbitration!**
- **[`88dcc0ab18`](https://github.com/simplexai-labs/PolyStrata/commit/88dcc0ab18):** Fixes **`DFlash2` L36 event race** (check Harmony's multi-layer tap/event synchronization on L36!).
- **[`1cd980983c`](https://github.com/simplexai-labs/PolyStrata/commit/1cd980983c):** Fixes `--vram-pool` post-prompt expert cache recovery.

### 3.5 `ShinMegamiBoson/lookatmyquant` (`MIT`, `1,087★`, Dec 12)
- **[`8401f0dd11`](https://github.com/ShinMegamiBoson/lookatmyquant/commit/8401f0dd11) (`v0.8.1`):** Fixed `Qwen4` Apple Silicon MLX `8K` prefill (**`5–8×`**) and decode/verify (**`2×`**) bottlenecks (dedicated GDN & MoE memory kernel paths).
- **[`PR #25`](https://github.com/ShinMegamiBoson/lookatmyquant/pull/25) (open):** Fits `Qwen4` QSA `head_dim=256` attention + scoring into **`48 KiB`** Pascal shared memory using **`16`-token tiles** (`Q8 = 48 KiB`, `BF16 = 32 KiB`, vs. `32`-token `80 KiB` OOM). Concrete SRAM tile-sizing reference for Adreno `840v2` LDS / Hexagon VTCM tiles!
- **[`PR #19`](https://github.com/ShinMegamiBoson/lookatmyquant/pull/19) & [`#16`](https://github.com/ShinMegamiBoson/lookatmyquant/pull/16) (merged via `#21`):** **`matmul RHT`** (batched matrix Hadamard for long prefill → **`3×`** faster), `BLOCK_T=64`, and **decode-once matvecs** for `DSpark` checks. **`GO (P1)`:** Consider HMX matrix-multiply WHT (`W @ H_128`) for long-prefill Hadamard rotations (`M >= 32`) instead of scalar/HVX butterfly passes!

### 3.6 Mobile/Edge & Framework Delta (`TensorFold`, `MTPLX`, `nefon`, `MLX`, `SpecForge`, `vLLM`)
- **`ThinkOffApp/TensorFold` (`Apache-2.0`):**
  - `phone-preview@`[`dfc9e456ce`](https://github.com/ThinkOffApp/TensorFold/commit/dfc9e456ce) (`Dec 11`): **`qwen4: avoid metal::sign() in PLE gate kernel`** — audit Harmony's `PLE` gate (`hvx_elem_v81.S` / `q4_hvx_ple_conv4_silu_res_f32_v81`) for signed-zero/NaN `sign()` edge cases!
  - [`PR #3`](https://github.com/ThinkOffApp/TensorFold/pull/3) (`open Dec 11`): Tunes 8 GB phone (`MemTotal < 9500 MB`) Vulkan expert cache (`1280 MB` cap, `1600 MB` base reserve, `384 MB` floor, skips `900 MB` HMX reserve) + live `TF_VK_CACHE_MB` reload.
- **`youssofal/MTPLX 3.0.1` (`Apache-2.0`, `3,021★`, Dec 11):** Qwen4 serving/correctness hardening (`0b39c14a33`, `25d26d6405`, `49da1ad2e3`, `fffffbf05f`): preserve quoted tool tags in Qwen4 reasoning without tools, fix unclosed `<think>` leak, prioritize RAM checkpoints over SSD, MTP exact/live-session parity, and warm context buckets before timed benchmark rows.
- **`catonooka/nefon v0.3.0` (`MIT`, Dec 11):** `901210e394` (`--no-ngram-draft` flag for bit-reproducible greedy testing), `ea7b8fa176` (refuse visuals outside user turns with HTTP 400), `a55bcc08f7` (interleaved A/B vision probe), `ad93bc334b` (1 OpenMP team + spin barrier for ViT — **note:** Harmony `#355` already proved on live Oryon `v3` that pure condvar beats Dekker spin by `+3.7%`!).
- **`ml-explore/mlx` & `mlx-lm` (`MIT`, Dec 11):** `mlx#5100` (avoid `qdot_safe` fallback for group-aligned `K` in `affine_qmv`), `mlx-lm#2149` (fix quadratic cost in `PromptTrie` — audit Harmony's `SAM`/prefix trie for $O(N^2)$ edge cases).
- **`sgl-project/SpecForge` (`MIT`, Dec 12):** `#1327` (`v4.1-moe`), `#1328` (`v4.1-attention`), `#1329` (`v4.1-dspark-options`: `context_window` + confidence head input/bias options — worth watching for future `DSpark` drafter weights).
- **`vllm-project/vllm` (`Apache-2.0`, Dec 12):** `#73426` (`ZAYA1.5-8B-Diffusion` single/double-forward self-SD), `#72578` (stop runtime JIT of `CombineTopkSwaIndicesKernel` at offset prefill chunks).

---

## 4. Hugging Face & Community `Qwen4-35B-A3B` Drops (Dec 11–13, 2026)

1. **[`lxe/Qwen4-35B-A3B-q4x`](https://huggingface.co/lxe/Qwen4-35B-A3B-q4x) (`Apache-2.0`) + [`lxe/q4x`](https://github.com/lxe/q4x) (`MIT`, `pushed 2026-12-12T22:50Z`):**
   - **`33d8abc4a2`:** Ships **calibrated top-16 MoE routing by default** in `q4x serve` (field-validating *Watch Your Norms* Eq. 4 on `Qwen4-35B-A3B` across an 88-trial Swift `xhigh` study!) + **`29e84e034c`** (`--attn-overlay` runtime attention overlays for `Swift-Qwen4-35B-A3B` without re-quantizing MoE experts!).
   - **`f6434addd9`:** Fixes seeded RNG advancement per `spec_step` (matching `ik_llama.cpp#3149`).
   - Ships `qwen4-best-v2.q4x` (`5.20 bpw` EXL3, `24.51 GB`, **`0.0189 KL`**), `qwen4-dflash2-w4-sel4.q4x` (`0.22 GB` INT4 DFlash2), `qwen4-mtp-1207-int4-q8d.q4x` (`0.49 GB`), `qwen4-ple-q8.q4x` (`22.78 GB`).
   - *Harmony check (`TEST-CEILING-FIRST`):* On `SM8850`, doubling `top-8 → top-16` would nearly double expert bandwidth (`~2×` slower decode), so keep `top-8` for default fast decode; optionally evaluate calibrated `top-12`/`top-16` ONLY as an opt-in "high-accuracy slow mode" if KL/coding ceiling justifies it.
2. **Notable `Apache-2.0` Community Quants & Fine-Tunes (Dec 11–12):**
   - [`Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake) (`v1.0.2`, `-43.63%` KL; see §2).
   - [`bartowski/ukisai_Swift-Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/ukisai_Swift-Qwen4-35B-A3B-GGUF) (`46,504` dl), [`AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF) (`35,068` dl).
   - [`RentedNoodle/Qwen4-35B-A3B-Uncensored-GSQ-RCO-Down6`](https://huggingface.co/RentedNoodle/Qwen4-35B-A3B-Uncensored-GSQ-RCO-Down6) (`Dec 12`): Community validation of pinning MoE `down_proj` at 6-bit for stability (echoing `down_proj` sensitivity in `FITQ` DP bit budgets).
   - [`Wa1k3r/Qwen4-35B-A3B-LexiSuite-AIO-Image`](https://huggingface.co/Wa1k3r/Qwen4-35B-A3B-LexiSuite-AIO-Image) (`Dec 12`, native Vulkan Rust engine bundle), [`dbstraffin/Swift-Qwen4-35B-A3B-Radiance`](https://huggingface.co/dbstraffin/Swift-Qwen4-35B-A3B-Radiance) (`Dec 12`), [`Austriani/Qwen4-35B-A3B-Unbound-v1.3-PaxOptima-ik_llama.cpp`](https://huggingface.co/Austriani/Qwen4-35B-A3B-Unbound-v1.3-PaxOptima-ik_llama.cpp) (`Dec 12`), [`akumaburn/Swift-Qwen4-35B-A3B-LiberShift-MACaQ-GGUF`](https://huggingface.co/akumaburn/Swift-Qwen4-35B-A3B-LiberShift-MACaQ-GGUF) (`Dec 12`).
3. **Quiet / Unchanged Watched Repos (Dec 11–13, `0` new commits on `main`):**
   - `IST-DASLab/RCO` (`Apache-2.0`), `IST-DASLab/GSQ` (`Apache-2.0`), `latrixlabs/flash-hadamard` (`Apache-2.0`), `Helldez/BigMoeOnEdge` (`Apache-2.0`, main quiet; fork `int3ks/BigMoeOnEdge-Snap` had UI-only commits), `Anemll/anemll-forge` (`MIT`), `Sylvan820/sglang-dmtp` (`Apache-2.0`), `llama.cpp` `ggml-metal` & `ggml-cpu/arch/arm`.

---

## 5. Strict License Audit & Quarantine Matrix (`Apache-2.0` / `MIT` Gate)

| Source / Artifact | Verified License | Status | Permitted Use in Harmony |
|---|---|---|---|
| `Morrowmake/fitq`, `ThinkOffApp/TensorFold`, `youssofal/MTPLX`, `vllm-project/vllm`, `Morrowmake/Qwen4-*-FITQ-*`, `lxe/Qwen4-35B-A3B-q4x` | **`Apache-2.0`** | **PERMITTED** | Direct algorithm/design reference & compatible tooling. |
| `ggml-org/llama.cpp`, `ikawrakow/ik_llama.cpp`, `turboderp-org/exllamav3`, `simplexai-labs/PolyStrata`, `ShinMegamiBoson/lookatmyquant`, `lxe/q4x`, `catonooka/nefon`, `ml-explore/mlx`, `ml-explore/mlx-lm`, `sgl-project/SpecForge` | **`MIT`** | **PERMITTED** | Direct algorithm/design reference & compatible tooling. |
| `whucs21Mzy/OPQSpec` (GitHub code for `arXiv:2612.16478v1`) | **`None` (No license)** | **QUARANTINED** | **ZERO code copying.** Clean-room re-implementation from published paper equations only. |
| `urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound`, `tirex2001/Qwen4-35B-A3B-Swift-DACAN` | **Unlisted (`[]`)** | **QUARANTINED** | Do not ingest/redistribute weights without explicit license confirmation. |
| `mmprotest/Qwen4-35B-A3B-Humanlike-Chat(-GGUF)` | **`license:other`** | **EXCLUDED** | Do not use. |
| `HwanChang0106/Qwen4-35B-A3B-value-grounded-*` | **`CC-BY-NC-4.0`** | **EXCLUDED** | Non-commercial; do not use. |
| `Andy-Xie-1145/worker-one-api`, `turboderp/tabbyAPI`, `turboderp/text-generation-webui` | **`AGPL-3.0`** | **EXCLUDED** | Copyleft; zero code or reference copying. |

---

## 6. Harmony `SM8850` Actionable Extrapolation Matrix

| Priority | Verdict | Item & Source | Concrete Harmony `SM8850` Action |
|---|---|---|---|
| **P0** | **`GO`** | `fitq#31` `_AttnMemo` leak fix + `#21/#28` negative results | Patch `_AttnMemo` cleanup in `colab_v4_v104_driver.py` immediately; stay on clean `v1.0.4` 2K `single-doc` calib; skip Schur/fine-CD/4K calib. |
| **P0** | **`GO`** | `exllamav3#641` cumulative-reach `reach_cut` for `DFlash2` | Truncate Harmony `DFlash2` verify block when $\prod_{i=1}^k p_i < \tau_{\text{reach}}$ to minimize unique routed experts per verify step on LPDDR5X. |
| **P0** | **`GO`** | `llama.cpp#34506` (`SSM_CONV` + Q/K `L2Norm` VTCM epilogue) + `#34453` (`sigglu`/`f16 conv4`) | Fuse Q/K L2Norm directly into Harmony's Hexagon `v81` `dn_conv_worker` VTCM epilogue (eliminates DDR round-trips across 30 GDN layers). |
| **P0** | **`GO`** | `ik_llama.cpp#3128` compressed `R=4` QSA indexer `top_k` | Confirm Harmony's QSA indexer selects `top_k` in compressed `R=4` block space before expanding KV indices (`+24%` TG / `+17%` PP at 32K in `ik_llama`). |
| **P0** | **`GO`** | `ik_llama.cpp#3149`, `#3145`, `q4x@f6434addd9` hybrid state/RNG safety | Verify Harmony never rolls back sampler RNG on rejected drafts and refuses partial KV trim without rewinding GDN recurrent state. |
| **P1** | **`TEST-CEILING-FIRST`** | `Trans-KV` (`arXiv:2612.16389v1`) K/V rotation warning | Run a 5-min real-KV A/B (unrotated vs. WHT-rotated `K8V4`/`Q4_0`) on `Qwen4` 10 separate-projection `QSA` layers before enabling KV rotation. |
| **P1** | **`GO`** | `OPQSpec` (`arXiv:2612.16478v1`, clean-room math) | Score next `DFlash2` `.q4d` mixed-precision allocation by activation-weighted reconstruction + cosine + feature-KL acceptance proxy. |
| **P1** | **`GO`** | `PolyStrata@24cd977df5` (GR scratch `-33×` loads; tight `SAM` override; `L36` race `88dcc0ab18`) + `ik_llama#3147` + `TensorFold@dfc9e456ce` | Fuse prefill HC combine+RMSNorm+quant; tighten `SAM` vs. `DFlash2` arbitration so short n-grams don't hijack neural drafts; audit `L36` tap sync & `PLE` gate `sign(0)` edge cases. |
| **P1** | **`TEST-CEILING-FIRST`** | `lookatmyquant#19` (`matmul RHT`) & `#25` (`16`-tok `48 KiB` QSA tile) | Test HMX matrix-multiply WHT (`W @ H_128`) for long prefill (`M >= 32`); use `16`-token tiles if writing Adreno `840v2` `head_dim=256` QSA kernels (`llama.cpp#34072`: avoid `q_in_regs`). |
| **P2** | **`HOLD`** | `APRO-MoE` (`arXiv:2612.16084v1`) nested UFS residual upgrades; `EfficientStream` (`2612.17232v1`) | Reserve nested `t2`-RAM + `t4`-UFS residual streaming for future high-IQ tier or 80B+ MoEs; reserve attention-only disk eviction for future streaming camera VLM. |
| **—** | **`NO-GO`** | `PolyStrata` `RO-GDN` on UMA; `fitq#21` Schur/fine-CD; `fitq#30` scale reuse; `nefon` ViT spin barrier; multi-GPU EP (`GC-ECO`/`Alcor`) | Empirically slower/neutral on UMA/A-B or inapplicable to single-SoC `SM8850` (note Harmony `#355` already proved condvar beats spin by `+3.7%` on Oryon `v3`). |

---

## 7. Verified Canonical Source Index

- **arXiv (Dec 10, 2026):** [`2612.16478`](https://arxiv.org/abs/2612.16478) (`OPQSpec`), [`2612.16389`](https://arxiv.org/abs/2612.16389) (`Trans-KV`), [`2612.16084`](https://arxiv.org/abs/2612.16084) (`APRO-MoE`), [`2612.15967`](https://arxiv.org/abs/2612.15967) (Noise/Accept Rules), [`2612.16914`](https://arxiv.org/abs/2612.16914) (`StackEvolve`), [`2612.17256`](https://arxiv.org/abs/2612.17256) (Anytime-Valid Eval), [`2612.17232`](https://arxiv.org/abs/2612.17232) (`EfficientStream`), [`2612.16465`](https://arxiv.org/abs/2612.16465) (`GC-ECO`), [`2612.16088`](https://arxiv.org/abs/2612.16088) (`Alcor`), [`2612.17137`](https://arxiv.org/abs/2612.17137) (HBF MoE), [`2612.16026`](https://arxiv.org/abs/2612.16026) (Collaborative Edge Quant).
- **GitHub PRs & Commits (Dec 11–12, 2026):**
  - `Morrowmake/fitq`: [`#31`](https://github.com/Morrowmake/fitq/pull/31), [`#32`](https://github.com/Morrowmake/fitq/pull/32), [`#30`](https://github.com/Morrowmake/fitq/pull/30), [`#28`](https://github.com/Morrowmake/fitq/pull/28), [`#21`](https://github.com/Morrowmake/fitq/pull/21).
  - `turboderp-org/exllamav3`: [`#641`](https://github.com/turboderp-org/exllamav3/pull/641), [`#490`](https://github.com/turboderp-org/exllamav3/pull/490).
  - `ggml-org/llama.cpp`: [`#34506`](https://github.com/ggml-org/llama.cpp/pull/34506), [`#34467`](https://github.com/ggml-org/llama.cpp/pull/34467), [`#34453`](https://github.com/ggml-org/llama.cpp/pull/34453), [`#34443`](https://github.com/ggml-org/llama.cpp/pull/34443), [`#34505`](https://github.com/ggml-org/llama.cpp/pull/34505), [`#34448`](https://github.com/ggml-org/llama.cpp/pull/34448), [`#34447`](https://github.com/ggml-org/llama.cpp/pull/34447), [`#34339`](https://github.com/ggml-org/llama.cpp/pull/34339), [`#34338`](https://github.com/ggml-org/llama.cpp/pull/34338), [`#34337`](https://github.com/ggml-org/llama.cpp/pull/34337), [`#34092`](https://github.com/ggml-org/llama.cpp/pull/34092), [`#34072`](https://github.com/ggml-org/llama.cpp/pull/34072).
  - `ikawrakow/ik_llama.cpp`: [`#3128`](https://github.com/ikawrakow/ik_llama.cpp/pull/3128), [`#3147`](https://github.com/ikawrakow/ik_llama.cpp/pull/3147), [`#3149`](https://github.com/ikawrakow/ik_llama.cpp/pull/3149), [`#3145`](https://github.com/ikawrakow/ik_llama.cpp/pull/3145), [`#3141`](https://github.com/ikawrakow/ik_llama.cpp/pull/3141), [`#3142`](https://github.com/ikawrakow/ik_llama.cpp/pull/3142), [`#3137`](https://github.com/ikawrakow/ik_llama.cpp/pull/3137).
  - `simplexai-labs/PolyStrata`: [`24cd977df5`](https://github.com/simplexai-labs/PolyStrata/commit/24cd977df5), [`88dcc0ab18`](https://github.com/simplexai-labs/PolyStrata/commit/88dcc0ab18), [`1cd980983c`](https://github.com/simplexai-labs/PolyStrata/commit/1cd980983c).
  - `ShinMegamiBoson/lookatmyquant`: [`8401f0dd11`](https://github.com/ShinMegamiBoson/lookatmyquant/commit/8401f0dd11), [`#25`](https://github.com/ShinMegamiBoson/lookatmyquant/pull/25), [`#19`](https://github.com/ShinMegamiBoson/lookatmyquant/pull/19), [`#16`](https://github.com/ShinMegamiBoson/lookatmyquant/pull/16).
  - `ThinkOffApp/TensorFold`: [`dfc9e456ce`](https://github.com/ThinkOffApp/TensorFold/commit/dfc9e456ce), [`#3`](https://github.com/ThinkOffApp/TensorFold/pull/3).
  - `lxe/q4x`: [`33d8abc4a2`](https://github.com/lxe/q4x/commit/33d8abc4a2), [`29e84e034c`](https://github.com/lxe/q4x/commit/29e84e034c), [`f6434addd9`](https://github.com/lxe/q4x/commit/f6434addd9).
  - Other: [`youssofal/MTPLX`](https://github.com/youssofal/MTPLX), [`catonooka/nefon`](https://github.com/catonooka/nefon), [`ml-explore/mlx#5100`](https://github.com/ml-explore/mlx/pull/5100), [`ml-explore/mlx-lm#2149`](https://github.com/ml-explore/mlx-lm/pull/2149), [`sgl-project/SpecForge#1329`](https://github.com/sgl-project/SpecForge/pull/1329), [`vllm-project/vllm#73426`](https://github.com/vllm-project/vllm/pull/73426), [`#72578`](https://github.com/vllm-project/vllm/pull/72578).
- **Hugging Face (Dec 11–12, 2026):** [`Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake), [`lxe/Qwen4-35B-A3B-q4x`](https://huggingface.co/lxe/Qwen4-35B-A3B-q4x), [`bartowski/ukisai_Swift-Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/ukisai_Swift-Qwen4-35B-A3B-GGUF), [`AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF), [`RentedNoodle/Qwen4-35B-A3B-Uncensored-GSQ-RCO-Down6`](https://huggingface.co/RentedNoodle/Qwen4-35B-A3B-Uncensored-GSQ-RCO-Down6), [`Wa1k3r/Qwen4-35B-A3B-LexiSuite-AIO-Image`](https://huggingface.co/Wa1k3r/Qwen4-35B-A3B-LexiSuite-AIO-Image).
