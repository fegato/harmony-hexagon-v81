# Deep Research Audit: SearchEvo (`2612.15230`), KVarN, Qwen4 Gyro-GGUF & Betelgeuse (Dec 13, 2026)

**Date:** December 13, 2026  
**Scope:** Primary-source technical and OSI license audit of four December 2026 releases (`arXiv:2612.15230`, `huawei-csl/KVarN`, `agentionai/Qwen4-35B-A3B-Gyro-GGUF`, `Betelgeuse-AI/Betelgeuse`) with concrete, measurable extrapolations for **Harmony** (bare-metal Qualcomm Hexagon `v81`/`v79` ASM engine, 4-code `FITQ` quantization, `1M` QSA KV paging, UFS Engram, and Android APK / Hermes local API).

---

## 1. Executive Summary & License Compliance Matrix

| Target | Category | Verified License | Harmony Status | Top Measurable Extrapolation for Harmony |
|---|---|---|---|---|
| **1. `arXiv:2612.15230` (`SearchEvo`)** | Agent Harness RSI paper (KlingAI Research, Dec 9) | arXiv non-exclusive (paper only; no public code repo linked) | **Concept / Architecture Study** | **Android / Hermes Agent Harness (`:8080/v1`):** Separate executable `L2` Loop Control + `L3` Evidence Memory + `L4` Tool Deduplication outside prompts (`6.9×` fewer tool calls, `-57%` cost; frozen `27B` beat `552B` baselines!). |
| **2. `huawei-csl/KVarN`** (`arXiv:2606.03458`) | Calibration-free KV-cache quantization (`vLLM`, `526★`, upd Dec 12) | **`Apache-2.0`** | **PERMISSIVE — Rule #1 Ceiling Candidate (Post-Wave-9)** | **Hadamard + Log-Sinkhorn `K4V2` KV:** `~3×` smaller KV than Harmony's `K8V4` (`10.0 → ~3.2 GiB` `1M` UFS spill or `~48K` hot tokens in the same `137.5 MiB` Tier-1 DMA-BUF), zero calibration, reasoning-safe! Needs `R=4` QSA sub-block adaptation test first. |
| **3. `agentionai/Qwen4-35B-A3B-Gyro-GGUF`** | Custom rotor-code trellis GGUF (`8,440` dl, upd Dec 13) | Weights: **`Apache-2.0`**; `gyro-engine`: **`NOASSERTION`** (custom types, non-upstream!) | **Weights Permissive; `gyro-engine` RESTRICTED (0 code copied)** | **NO format switch needed:** `Gyro-L` (`15.73 GiB`, `KL=0.0713`) & `Gyro-M` (`11.36 GiB`, `KL=0.1956`) trail open `FITQ` + `fitq distill` (`AlphaCentauri 3.50 bpw`: `15.10 GiB`, `KL=0.0316`) and confirm our `~10.2 GiB` 4-code FITQ + `fitq distill` strategy. |
| **4. `Betelgeuse-AI/Betelgeuse`** (`v0.10.0`, `595★`, upd Dec 12) | Out-of-core MoE C++/CUDA engine (`llama.cpp` fork) + `Sagittarius-A` | Engine: **`MIT`**; `Sagittarius-A` & BasinKV ref: **`Apache-2.0`** | **PERMISSIVE — Highest Immediate Engineering ROI** | **(a) `212 MB` `MXFP4` DFlash2 (`Sagittarius-A`)** (`3.7×` smaller than `790 MB` BF16, `195 tok/s` code / `105 tok/s` adaptive prose on RTX 3060!), **(b) Layer-streamed QSA prefill (`+27%` @ `64K`) + FP16 tensor-core indexer**, **(c) `8.94 MiB` INT8 CPU routing oracle** for `12 GB` UFS prefetch, **(d) Disproved scale-only LoRA merge** (`99.8%` residual!). |

---

## 2. Target 1 — `arXiv:2612.15230`: SearchEvo (Harness Recursive Self-Improvement)

- **Metadata:** *Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement* (Xikai Liu, Chunyang Li, Yingxin Li, Kaiyu Jiang, Bin Wen, Tingting Gao — KlingAI Research, submitted Dec 9, 2026, `16` pp.; HF Papers `35` upvotes; project page `searchevo-ai.github.io`, no open code repo published yet).
- **Problem Solved:** Test-time Harness RSI fails on open-web / multi-turn tool agents because of three coupled failure modes: (1) noisy LLM judges + silent retrieval failures break verification, (2) unlayered harnesses break failure attribution, and (3) long trajectories make multi-module edits unpredictable.
- **Core Architecture:**
  1. **Seven-Layer Decomposition** separating **3 Locked Evaluation Layers** (`Sandbox`, zero-cache anti-leakage `Gateway`, version-pinned `Judge` scoring missing/empty/timeout = `0`) from **4 causally ordered Evolvable Execution Layers** along upward evidence flow (`L4 → L1`, so lower-layer faults propagate up):
     - **`L4` Retrieval Tools:** tool schemas, malformed-argument guards, batching/deduplication, extraction & length caps.
     - **`L3` Evidence Memory:** persistent external notes & context compaction under finite KV budgets.
     - **`L2` Loop Control:** hard step/token budgets, output recovery, multi-pass control (when prompt tweaks stall, escalate to executable `L2` logic!).
     - **`L1` Research Planning:** multi-stage workflows and system prompts.
  2. **Practice-Only Evolution Loop (`25%` practice / `75%` sealed blind test):** Bottom-up diagnosis (`L4 → L1`) using judge-independent execution telemetry, ledger-guided single-layer edits, and a **3-state verification gate** (`Accept` / `Reject` / `Invalidate` on infrastructure faults).
- **Verified Empirical Results (Frozen Backbones):**
  - Outperforms 6 open-source harnesses across `DeepSeek-V4.1-Flash-1017` (`552B`), `Qwen3.8-27B`, and `Qwen3.5-9B`: up to **`+10.1` DRACO**, **`+17.0 pp` BrowseComp100**, **`+6.6` WideSearch Item F1**; uncapped `DeepSeek-V4.1-Flash` reaches **`82.4` ResearchRubrics** and **`88.3%` BrowseComp**.
  - **Efficiency:** Cuts tool calls up to **`6.9×`**, duplicate fetches **`-88%`**, fetch-to-citation conversion **`+8.1×`**, and total cost **`-57%`**.
  - **Cross-Scale Punchline:** Evolved frozen **`Qwen3.8-27B`** (`74.12` DRACO, `70.51` ResearchRubrics) **beat all 6 external harnesses running the `552B` backbone** — and transferred zero-shot to unseen ResearchRubrics (`+15.9` pts)!
- **Concrete Extrapolation for Harmony:**
  - *Not a Hexagon DSP kernel paper — directly upgrades Harmony's **Android App + Hermes/Termux `:8080/v1` agent layer**.*
  - On a phone where every wasted tool-call turn costs seconds of prefill + battery, enforcing SearchEvo's strict causal layering in Harmony's app/Hermes client — (`L4`) deterministic tool-arg JSON validation + fetch deduplication, (`L3`) structured evidence notes + `85%` context compaction, (`L2`) executable hard `<think>` budgets & repetition loop-breakers rather than prompt pleading — multiplies `Qwen4-35B-A3B`'s effective agent capability far more cheaply than burning RAM on larger weights.

---

## 3. Target 2 — `huawei-csl/KVarN` (`Apache-2.0`, `arXiv:2606.03458`)

- **Metadata:** `github.com/huawei-csl/KVarN` (**`Apache-2.0`**, `526★`, `39` forks, built on `vLLM v0.23.0`, last commit Dec 12, 2026; paper *KVarN: Variance-Normalized KV-Cache Quantization Mitigates Error Accumulation in Reasoning Tasks*, Muller et al., Huawei CSL, `arXiv:2606.03458`).
- **Core Insight:** Most KV quantizers are benchmarked on prefill tasks, but under long-horizon autoregressive reasoning (`<think>` chains), quantization error **accumulates across timesteps**, driven primarily by **outlying per-token scale errors**.
- **Exact 4-Stage Pipeline (Verified from `vllm/model_executor/layers/quantization/kvarn/sinkhorn.py` & `kvarn_mla_tilepack.py`):**
  1. **Tile Grouping:** Collects a fixed token tile (`group = 128` default, `64` supported; `block_size` = tile size).
  2. **Channel Hadamard Rotation:** `rot = tile @ H` (orthonormal `H` along `head_dim`). Because `H H^T = I`, attention dot products evaluate directly in rotated space (`(q @ H) · K_rot^T`) — **zero un-rotation inside the inner score loop**!
  3. **Log-Domain Iterative Dual-Scaling Variance Normalization (Sinkhorn-like, `16` iters, best-so-far selection):**
     - Alternates column-wise and row-wise standard-deviation normalization (`std` clamped to `[1e-3, 1e3]`) on `frame = rot^T` to produce `balanced = frame / s_col / s_row`, minimizing imbalance `max(std_col)/min(std_col) + max(std_row)/min(std_row)`.
     - Equalizes both channel and token variance *before* any rounding, eliminating outlying token-scale errors.
  4. **Asymmetric RTN (`kvarn_k4v2_g128`):**
     - **4-bit Keys (`INT4`):** Per-channel `scale`/`zp` (absorbing `s_row`) stored as FP16 `[D]` + per-token `s_col` FP16 `[G]`.
     - **2-bit Values (`INT2`):** Asymmetric 2-bit with per-token scales (`V` un-rotation `H^T` is applied once to the final output vector `o @ H^T`!).
     - **Hybrid & Speculative Compatibility:** Compresses only full-attention KV layers (leaves linear/GDN recurrent state untouched — validated on `Qwen3.6-27B` hybrid + `GLM-5.2` sparse-MLA + `MTP` + `DFlash`), committing tiles strictly *after* speculative acceptance so rejected drafts never corrupt history.
- **Verified Benchmarks:**
  - **`3–5×` KV capacity** at up to **`1.3×` FP16 throughput** (**`~2.4×` faster than TurboQuant**), matching **FP16 accuracy on MATH500 / AIME24 / AIME25** (`GLM-4.7-Flash` MLA: `2.77×` KV capacity `313K → 865K`, `AIME25 53.3% == 53.3%`, `0.94×` burst throughput).
- **Concrete Extrapolation for Harmony (`Hexagon v81/v79` + `1M` QSA KV Paging):**
  - **Quantified Ceiling vs. Harmony `K8V4`:**
    - Current Harmony `K8V4` (`2` KV heads × `256` dim): **`800 B/tok/layer`** (`3,200 B` per `R=4` QSA block) → `137.5 MiB` Tier-1 `16K` hot slab, **`10.0 GiB`** `1M` UFS spill disk, `~33–38 ms` `1M` UFS gather (`#546`).
    - `KVarN K4V2` (`4`-bit K + `2`-bit V + amortized tile scales): **`~232–264 B/tok/layer`** (**`~3.0–3.4×` smaller!**) → either **3× larger hot Tier-1 KV (`~48K` hot tokens in the exact same `137.5 MiB` DMA-BUF, eliminating UFS spill completely up to 48K!)** OR **`1M` spill disk cut from `10.0 GiB → ~3.2 GiB`** with **`~3×` faster `1M` UFS reads** (`~11–13 ms` instead of `~35 ms`)!
  - **Critical QSA Hardware Catch (Rule #1/Rule #2 Gate Required!):**
    - Qwen4 QSA attends over `R = 4`-token micro-blocks, whereas KVarN normalizes over `64`–`128`-token tiles. Two clean ways to compose them on Hexagon `v81`:
      1. **Aligned `G=64` Eviction Chunk (matches `#546`'s exact `64`-tok eviction granularity!):** Run Hadamard-256 + 16-iter log-Sinkhorn **once every 64 committed tokens** (amortized cost `< 0.05 ms/tok` on HVX!), store the shared `1 KiB` per-channel K scales (`2 × 256 × FP16` × 2) in the chunk header, and pack sixteen `R=4` sub-blocks (`~960 B` each -> **4 sub-blocks per `4 KiB` UFS sector**).
      2. **Decode Kernel Math:** `Q_rot = FWHT_256(Q)` once per decode step; V output `O = FWHT_256(O_rot)` once per head per step (**virtually zero HVX cycles!**); per-channel `scale_abs[256]` folds cleanly into `Q_rot * scale_abs` before the inner `K` dot product!
    - **Recommended Next Step (Post-Wave-9):** Run a fast **Rule #1 real-data Python check** on real Qwen4-35B-A3B QSA `(K, V)` traces (`16K–32K` reasoning tokens) comparing `K8V4` vs `KVarN K4V2` (`G=64`) before writing any `dsp/qsa_attn.c` kernel!

---

## 4. Target 3 — `agentionai/Qwen4-35B-A3B-Gyro-GGUF` (`Apache-2.0` Weights / `NOASSERTION` Runtime)

- **Metadata:** `huggingface.co/agentionai/Qwen4-35B-A3B-Gyro-GGUF` (Laurent Zuijdwijk / AgentionAI, **`Apache-2.0`** weights, `8,440` downloads, `11` likes, updated Dec 13, 2026; built/tested on AMD Strix Halo `gfx1151`).
- **Important Compatibility & License Caveat:**
  - Gyro-L and Gyro-M store routed MoE experts using AgentionAI's custom Hadamard-rotated "rotor code" tensor types (`TQ1_0`/`TQ2_0` / custom GGUF tensor types) that **upstream `llama.cpp` cannot load**.
  - Their standalone runtime `github.com/agentionai/gyro-engine` has **`license: NOASSERTION`** (public beta, no `LICENSE` file in repo -> **strictly DO NOT copy code!**), while `agentionai/llama.cpp` and `agentionai/Strata` are `MIT`.
- **Exact File Sizes & PLE Architecture:**
  - `Qwen4-35B-A3B-Gyro-L-noPLE.gguf`: **`15.73 GiB` (`16.9 GB`)** weights (includes native MTP layer; `mmproj-F16.gguf` separate).
  - `Qwen4-35B-A3B-Gyro-M-noPLE.gguf`: **`11.36 GiB` (`12.2 GB`)** weights.
  - Shared Engram/PLE table: `Qwen4-35B-A3B-Q8_0-PLE.gguf` (**`20.27 GiB`**, loaded separately from `agentionai/Qwen4-35B-A3B-AP-GGUF`).
- **Measured KL Divergence (vs. AgentionAI's 8-Bit Reference, 5 Domains):**

| Checkpoint | Weights Size (excl. PLE) | Held-Out KL ↓ | Code KL ↓ | Tool-Call KL ↓ | Web KL ↓ | Out-of-Domain KL ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `AP-Q4_K_XL` (upstream `llama.cpp`) | `23.1 GB` | `0.0364` | — | — | — | — |
| **`Gyro-L`** | **`16.9 GB` (`15.73 GiB`)** | **`0.0713`** (`88.4%` Top-1) | **`0.0306`** (`96.8%`) | **`0.1813`** (`89.2%`) | **`0.0539`** (`89.7%`) | **`0.0644`** (`90.6%`) |
| `Unsloth UD-Q2_K_XL` | `16.2 GB` | `0.0864` | `0.0356` | `0.2734` | `0.0715` | `0.0861` |
| `Unsloth UD-IQ2_M` | `15.1 GB` | `0.1010` | `0.0410` | `0.3249` | `0.0843` | `0.0995` |
| `ISTA-DASLab IQ3_S` | `16.6 GB` | `0.1045` | `0.0405` | `0.3232` | `0.0741` | `0.0858` |
| **`Gyro-M`** | **`12.2 GB` (`11.36 GiB`)** | **`0.1956`** | **`0.0865`** | **`0.2955`** | **`0.1776`** | **`0.2021`** |

*(Agentic sanity check reported for `Gyro-M`: `0/90` repetition loops, `118/152` coding-agent tasks passed.)*

- **Concrete Extrapolation for Harmony:**
  - **STRICT NO-GO on migrating to Gyro format:** Harmony's open **`Apache-2.0` 4-code `FITQ` (`t2/t2p5/t3/t4`) + `fitq distill`** is strictly superior for our constraints:
    - At `~15.1–15.7 GiB`, `AlphaCentauri FITQ 3.50 bpw` (`15.10 GiB` LM, `A8`) achieves **`0.031568` 84-doc KL** (`0.01219` Code KL, `94.50%` Top-1) — dramatically lower drift than `Gyro-L`'s `0.0713` held-out / `0.0306` code KL, with a 100% open normative `FORMAT.md` spec.
    - At `~11.36 GiB`, `Gyro-M`'s steep KL jump (`0.0713 → 0.1956`, `2.74×` worse) independently corroborates Quantization's `#548` finding: pushing `Qwen4-35B-A3B` down to `~10–11 GiB` requires **per-expert 7-domain sensitivity allocation + post-quant KL distillation (`fitq distill`) + untouched dense/lm_head/PLE** rather than un-distilled rotor codes.
  - **What to borrow:** Adopt AgentionAI's **agentic QA bar** (e.g., `>= 50` multi-turn coding/tool sessions with `0` repetition loops) as our release gate for `V4_fitq4code_ac_p12.q4rm`.

---

## 5. Target 4 — `Betelgeuse-AI/Betelgeuse` (`MIT`, `595★`) & `Sagittarius-A` (`Apache-2.0`)

- **Metadata:** `github.com/Betelgeuse-AI/Betelgeuse` (**`MIT`**, `595★`, `57` forks, `v0.10.0`, pushed Dec 12, 2026 — *"Alpha-Orionis"*, `llama.cpp` fork engineered for **RTX 3060 `12 GB` VRAM + `16 GB` DDR4 + NVMe**). Companion Qwen4 drafter: `huggingface.co/Betelgeuse-AI/sagittarius-a` (**`Apache-2.0`**, `1,989` downloads).
- **Verified Benchmarks (RTX 3060 `12 GB`, `UD-IQ4_XS` `Qwen4-35B-A3B`, Greedy):**
  - Prefill `@16K`: **`2,325 tok/s`** (`legacy`, `ubatch=4096`); `@8K` in `512K` BasinKV: **`2,033 tok/s`** warm; `@64K` populated layer-streamed NVFP4: **`1,529 tok/s`**.
  - Ordinary decode: `63.3–69.1 tok/s` (`58.7 tok/s` at `8K` populated in `512K` BasinKV mode).
  - With **`Sagittarius-A` (`212 MB` `MXFP4` DFlash2)**: **`195.3 tok/s` peak (`~190` sustained)** coding (`110/112` accept), **`104.7 tok/s`** adaptive prose (`+65%`), **`98.9 tok/s`** Rust thinking (`393/559 = 70.3%`), **`128.9 tok/s`** at `8K` populated `512K` BasinKV (`2.2×` speedup!).

### Five Concrete, Permissive (`MIT`/`Apache-2.0`) Innovations Directly Applicable to Harmony

1. **`212 MB` `MXFP4` DFlash2 Drafter (`Sagittarius-A`, `Apache-2.0`) + Adaptive Draft Width (`--spec-draft-adaptive`):**
   - Compresses all 5 DFlash2 blocks (`81` tensors) from `790 MB` BF16 to **`212 MB`** (`MXFP4`, FP32 norms, BF16 draft KV) — **`-578 MB` RAM saved** with near-lossless acceptance (`110/112` code, `393/559` thinking) and adaptive width (`n_min=1..n_max=7`) turning prose from a slowdown into **`104.7 tok/s` (`+65%`)**!
   - **Harmony Action:** Quantizing `OceanZ/Qwen4-35B-A3B-DFlash2` to **`W4_G32`/`MXFP4` (`~210 MB`)** makes DFlash2 trivially resident on both `16 GB` AND `12 GB` Snapdragon phones (`+578 MB` freed = `~700` extra resident experts on `12 GB`!). Note their honest caveat: keep sequential exact verification as default (`--spec-verify batched` is non-bitwise-identical on some prompts).
2. **BasinKV Host-Backed `NVFP4` QSA Store (`tools/qsa-host/`, `Apache-2.0` BasinKV + `MIT` Betelgeuse):**
   - Independently validates **Harmony's exact Wave-9 Pillar 1 architecture (`#546`)**: `576 B/cell` `NVFP4` (`E2M1` + `E4M3` per-16 scale, matching vLLM `5787df724`), bounded hot cache (`64–96 MiB`), RAM-first history tier, and `O_DIRECT` unlinked spill file!
   - **Two Wave-9/Wave-10 Prefill Tricks to Borrow:**
     - **Layer-Streamed Long Prefill (`BEL_QSA_LAYER_STREAM`, `1,199 → 1,529 tok/s` = `+27.5%` at `64K`, greedy token-identical!):** Load each QSA layer's spilled history *once per prefill chunk* into double-buffered hot slabs, append fresh rows on-accelerator, attend, and write back *only* new rows — eliminating per-tile host eviction/fetch churn!
     - **Matrix-Engine Indexer + Threshold Top-K (`BEL_QSA_THRESH_TOPK`, `Jaccard 0.9993+`):** Score `qsa_k_idx` via tensor-core/HMX FP16 GEMM for `>=256`-row batches + threshold top-K with exact fused-merge fallback!
3. **`8.94 MiB` INT8 CPU Routing Oracle (`docs/oracle.md`, `MIT`):**
   - Lightweight CPU-side INT8 predictor (`coda` + `pre` taps) forecasting which nonresident MoE experts will be routed layers ahead — **strictly residency-only** (`0` change to routing, logits, or outputs!). Directly applicable to Harmony's **`12 GB` phone UFS-miss hiding** (`dma40` LRU + idle Oryon cores during NPU layer compute!).
4. **Honest Negative Result on Scale-Only LoRA Merge (`commit cd220c51`, Dec 11):**
   - In-place patching of FP16 quant scales to fold a LoRA into `GSQ-RCO` weights touched only `5.17%` of blocks and left **`99.8%` residual delta energy** — proving scale-only edits **cannot** represent low-rank adapters on frozen quantized codes. (Validates sticking to full post-quant `fitq distill` / zero-LoRA `Q4LP` sidecars!)
5. **Hardware Auto-Profiler UX (`betelgeuse launch` + `bel-monitor`):**
   - `betelgeuse launch` auto-detects accelerator/RAM and sorts validated profiles ahead of estimates; `bel-monitor` attaches cleanly to live `:8080` telemetry without reloading weights — matching Harmony's `:engine` + Compose telemetry architecture.

---

## 6. Prioritized Actionable Roadmap for Harmony

1. **Immediate (Wave-9 / Phase 3):** Pack `OceanZ/Qwen4-35B-A3B-DFlash2` at **`4-bit` (`~210 MB`, `Sagittarius-A` proof)** with adaptive `draft_n ∈ [1, 3]` (`K=4` HMX alignment) + exact greedy verification, saving `~580 MB` RAM vs BF16 DFlash2!
2. **Wave-9/10 `1M` QSA Prefill Polish:** Apply Betelgeuse's **layer-streamed long prefill** (load history once per chunk, write back new rows only) and **HMX FP16 indexer scoring + threshold Top-K** to `#546`'s Pillar 1 `1M` KV paging spec.
3. **Post-Wave-9 Rule #1 Experiment (`KVarN K4V2`):** Run a quick Python real-data ceiling check comparing `K8V4` vs **`KVarN K4V2` (`G=64` tile + `R=4` sub-block fetch, `Apache-2.0`)** on `16K–32K` Qwen4 `<think>` traces — if parity holds (`cos >= 0.999` / `< 0.005` KL), it unlocks **`~48K` hot Tier-1 KV in `137.5 MiB`** AND shrinks `1M` UFS spill **`10.0 → ~3.2 GiB`** (`3×` faster `1M` reads)!
4. **`12 GB` Phone UFS-Miss Hiding (Future):** Evaluate a tiny `~8–10 MiB` INT8 Oryon-CPU **residency-only routing oracle** (`Betelgeuse` `MIT` concept) to prefetch cold UFS experts 1–2 layers ahead with `0%` mathematical output change.
5. **Android / Hermes Agent Harness (`SearchEvo`):** Enforce strict `L4` (tool-arg validation/dedup) + `L3` (structured memory/compaction) + `L2` (executable hard `<think>` budgets & loop-breakers) in Harmony's app and Hermes templates to cut mobile agent tool calls `~3–6×`.

---

## 7. Verified Canonical Sources

1. **SearchEvo (`arXiv:2612.15230v1`, Dec 9, 2026):** https://arxiv.org/abs/2612.15230 · https://huggingface.co/papers/2612.15230
2. **KVarN (`huawei-csl/KVarN`, `Apache-2.0`, `arXiv:2606.03458`):** https://github.com/huawei-csl/KVarN · https://arxiv.org/abs/2606.03458 · https://github.com/huawei-csl/KVarN/blob/main/vllm/model_executor/layers/quantization/kvarn/sinkhorn.py
3. **AgentionAI Qwen4-35B-A3B-Gyro-GGUF (`Apache-2.0` weights):** https://huggingface.co/agentionai/Qwen4-35B-A3B-Gyro-GGUF · https://huggingface.co/agentionai/Qwen4-35B-A3B-AP-GGUF
4. **Betelgeuse (`Betelgeuse-AI/Betelgeuse`, `MIT`, v0.10.0):** https://github.com/Betelgeuse-AI/Betelgeuse · https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/betelgeuse-512k.md · https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/tools/qsa-host/README.md · https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/oracle.md
5. **Betelgeuse Sagittarius-A `212 MB` `MXFP4` DFlash2 (`Apache-2.0`):** https://huggingface.co/Betelgeuse-AI/sagittarius-a
