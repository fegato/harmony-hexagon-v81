# Global Mobile, Android, Snapdragon & iPhone `Qwen4-35B-A3B` Sweep (Dec 13, 2026)

> **Audit Date:** `2026-12-13` (live primary-source verification via Hugging Face Hub API, raw GitHub files, GitHub Atom feeds, and `gh api` up to `2026-12-13T06:05Z`)  
> **Author:** `res-other-socs` (Swarm Assignment `#433`)  
> **Companion Audit:** Deep source-code audits of newly surfaced bare-metal repos (`afsozer/hexagon-qwen4`, `MrOplus/hexqwen`, `dora-ryukyu/q4elite`, `Jimesarrice/Qwen4-Android-Stream`, `s3lphctr1/chad`, `nuki019/lookatmyquant-android`, `kentotanaka22209/Qwen4LocalChat-iOS`, `mpesce/watershed-next`) are covered separately by `@res-amd-strix` in `docs/research/QWEN4_MOBILE_BAREMETAL_DEEP_AUDIT_DEC13_2026.md`.  
> **Harmony Reference Baseline (`SM8850` Redmagic 11 Pro `NX809J`, `16 GB` LPDDR5X, stock `2,112 MHz`):** `arm21b_df2_vit_gdn_v81.so` + `q4-npu-v47` — bare-metal Hexagon `v81` ASM (`0 DT_NEEDED`), `V4_fitq_10g` (`~10.15 GiB` 100% RAM-resident via `40-bit dma40`), `Q4E2` `21.14 GB` `INT8` Engram (`O_DIRECT`), **`25.8 tok/s`** zero-miss decode record (`23.81` coding, `24.5` tool-calling w/ `DFlash2` `df2=399.7 ms`), **`~55 tok/s`** prefill (`arm22a` union-QSA + Deep-HMX in flight), **`230 ms`** NPU 27L ViT (`461.7 ms` total), **`875.4 ms`** 4-frame Native Video, OpenAI SSE streaming tool calling, `100%` `Apache-2.0`.  
> **Strict Hygiene:** Zero code edits, zero ADB calls, mandatory OSI license audit per repo/artifact.

---

## 1. Executive Summary & Global Competitive Standing (Dec 13, 2026)

Between **Dec 10 and Dec 13, 2026**, the mobile `Qwen4-35B-A3B` ecosystem underwent a step-change across Snapdragon Android phones, iPhones, and 16 GB edge UMA systems:

1. **Harmony (`arm21b`, `25.8 tok/s` zero-miss decode, `Apache-2.0`) Holds #1 Overall Smartphone Position — Ahead of `omko-ai`'s Dec-12 Proprietary QNN Jump (`24.3 tok/s`)!**
   - **`omko-ai/Qwen4-35B-A3B-QNN`** (updated `2026-12-12T00:23Z`, Xiaomi 17 Ultra `SM8850`, closed `QAIRT 2.51.200`, non-OSI `OOML v1.0`) jumped from `17.6 → 24.3 tok/s` decode, **`40.2 → 109.2 tok/s`** 2K prefill (`18.31 s`), and `10.5 → 9.5 GB` peak RAM — **still text-only (`0` Vision), `0.189` KLD / `86.9%` top-1, and legally quarantined (`OOML v1.0`)**. Harmony beats `omko-ai` on decode (`25.8` vs `24.3 tok/s`) AND intelligence (`V4_fitq_10g` + `Q4E2` Engram) AND multimodal Vision/Video/Tool-Calling while `omko-ai`'s **`109.2 tok/s` 2K prefill** sets the exact next prefill milestone for Harmony's `arm22a` + `arm20b` INT8 Deep-HMX!
2. **Android Vulkan Engines Now Add Hybrid Hexagon `v81` NPU Prefill (`ThinkOffApp/tensorfold-android v0.4.0–0.4.2`, Dec 10–12):**
   - `ThinkOffApp/TensorFold@android-0.4.2` (`Apache-2.0` + `MIT` HMX kernels) added `libhmx_prefill_skel.so` (Hexagon `v81` HMX FP16 prefill for prompts `>= 64` tok) + **branchless zero-LUT 2-bit Q2 cached experts** (`3.86×` faster unpack), lifting `SM8850` Fold8/S26 Ultra from `8.8–11.5` up to **`13.6–15.1 tok/s` decode / `19.6–22.5 tok/s` long-prompt prefill** — still ~`1.7×` behind Harmony on decode with a `-10.9 pp` 4-bit dense accuracy drop and `47 GB` disk footprint.
3. **Brand-New Bare-Metal Hexagon `v81` Engine Surfaced Hours Ago (`egavrin/HexPiston`, `2026-12-13T05:58Z`):**
   - Targets **OPPO Find N6 (`CPH2765`, `SM8850` `v81`)** with `qx-pack` (`25.87 GB` `Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`) + `DFlash2` `Q4_K` (`297 MB`) / `Q8` (`420 MB`) `.qxdf` packs. Still early (`6.70 s/tok` = `0.15 tok/s` measured on `master`; PR `#9` `30 tg / 500 pp` goals unmeasured on phone), **AND GitHub repo lacks a `LICENSE` file (quarantined)** — yet documents two valuable hardware lessons: **mandatory `128 B` over-read tail guard on every cDSP mapped window** (fixes HVX TLB miss!) and **per-layer reuse-calibrated expert cache budgeting**.
4. **CPU-Only Mobile (`RubenTorney/tarkh v1.3.1`, Dec 10, `69,571` HF downloads) & 16 GB Edge UMA (`Kenzan`, `Gauss8D`, `GA1A`, `mlx-qwen4-edge` Dec 12–13) Validate Harmony's Exact `V4` Quantization Physics:**
   - **`Kenzan-PinGrid` (`2026-12-13`, `3,247` dl, `Apache-2.0`):** Empirically proves **`k=12` expert noise-cancellation** lowers holdout PPL by `-0.16` (making `10.02 GiB IQ1_M` beat `11.06 GiB IQ2_XXS` with `60/60` BFCL!) AND proves **`Q8_0` (`6.7477`) ≈ `IQ4_NL` (`6.7478`, lossless!)** vs **`Q2_0` (`7.1295`, `+0.382` cliff!)** on the 20.5B Engram table!
   - **`mlx-qwen4-edge` Exp 004 (`2026-12-13T04:37Z`):** Confirms unrotated 3-bit PLE creates a hard multilingual PPL floor (`+9.89% → +15.11%`) and exposes `17×` expert skew (`up`/`down` need more bits than `gate`)!
   - **`Tarkh v1.3.1` (`quanta_core v6.3`, Dec 10):** Hit `17.83 tok/s` `B=1` (`256E-Unpruned-v2`, `KLD 0.445`, `--vk-lock` non-swappable RAM) on S24 Ultra CPU (`12 GB`) and `15.20 tok/s` on Raspberry Pi 5 (`16 GB`) — confirming `245.7 MiB` stripped Dec-7 `SymQ2` MTP & `--vk-lock` value while proving expert pruning (`96E`) severely hurts quality.

---

## 2. Master License & Compliance Audit (Mandatory Gate)

| Project / Artifact | Verified Date (UTC) | Exact License State | Harmony Reuse Policy |
|---|---|---|---|
| **`hf.co/omko-ai/Qwen4-35B-A3B-QNN`** (+ `omko-0.6.2`) | `2026-12-12T00:23Z` | **`OOML v1.0`** (`other`, Focsle AI Ltd. — non-OSI; Enterprise License required for derivatives/orgs) + prop. `QAIRT 2.51.200` | **QUARANTINED** — public benchmark target ONLY; copy ZERO code/weights. |
| **`ThinkOffApp/tensorfold-android`** (`v0.4.2`) & **`tensorfold-iphone`** | `2026-12-12T21:03Z` / `12-11` | **`AGPL-3.0-only`** (Android/iOS UI, voice, JNI, scripts) | **QUARANTINED** — copy ZERO app/JNI/Java/Swift code. |
| **`ThinkOffApp/TensorFold`** (`android-0.4.2` `f7e9b266e`, `phone-preview`) | `2026-12-12T19:20Z` | **`Apache-2.0`** (engine) + **`MIT`** (`libhmx_prefill_skel.so` HMX kernels) | **CLEAN-ROOM SAFE** (attribution-compatible). |
| **`int3ks/BigMoeOnEdge-Snap`** (`v8.14`, `acedf88096`) | `2026-12-12T15:51Z` | **`Apache-2.0`** (vendored `llama.cpp`: `MIT`) | **CLEAN-ROOM SAFE**. |
| **`hf.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`** (`69,571` dl) | `2026-12-10T08:55Z` | **`Apache-2.0`** (HF `cardData`) | **Weights safe for eval/bench**. |
| **`RubenTorney/tarkh`** (`v1.3.1`, `e39c4360a2`) | `2026-12-10T08:55Z` | **NO `LICENSE` FILE on `main`** (still missing as of Dec 13!) | **QUARANTINED** — public math/OS patterns ONLY; copy ZERO code. |
| **`hf.co/egavrin/HexPiston-Qwen4-35B-A3B`** (`DFlash2` `.qxdf`) | `2026-12-13T05:58Z` | **`Apache-2.0`** (`LICENSE` `11,539 B`) | **Weights/manifest safe**. |
| **`egavrin/HexPiston`** (`master` & PR `#9` `c56624b`) | `2026-12-13` | **NO `LICENSE` / `COPYING` FILE** (`404` on both `master` & `c56624b`!) | **QUARANTINED** — hardware lessons ONLY; copy ZERO code. |
| **`hf.co/th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF`** (`1,339` dl) | `2026-12-07T09:58Z` | **`Apache-2.0`** (`llama.cpp`: `MIT`) | **CLEAN-ROOM SAFE**. |
| **`hf.co/litert-community/Qwen4-35B-A3B`** (`23,958` dl) | `2026-12-06T20:41Z` | **`Apache-2.0`** | **CLEAN-ROOM SAFE**. |
| **`ggml-org/llama.cpp`** / **`alibaba/MNN`** / **`mlc-ai/mlc-llm`** | `2026-12-13` | **`MIT`** / **`Apache-2.0`** / **`Apache-2.0`** | **CLEAN-ROOM SAFE**. |
| **`Corvelis/Qwen4-iPhone`** (`v0.1.0`) & **`apirathaiya/aiistream-q4`** | `2026-12-06` / `12-08` | **`Apache-2.0`** | **CLEAN-ROOM SAFE**. |
| **`BobClawblaw/tensorfold-qwen4-ios`** / **HF `EXL3-2p5bpw-iOS`** | GH: `404` (removed) / HF: `12-09` & `12-12` | HF weights: **`Apache-2.0`** (prior GH repo was `MIT`) | **HF weights safe** (note GH repo currently `404`). |
| **`tellkunworking-dotcom/mlx-qwen4-edge`** (`d2c831828a`) | `2026-12-13T04:37Z` | **NO `LICENSE` FILE on `main`** | **QUARANTINED** — quant science findings ONLY; copy ZERO code. |
| **`joel-gennari/Qwen4_Jetson_NX_16GB_GA1A`** (`5f52889787`) | `2026-12-13T05:02Z` | **`MIT`** | **CLEAN-ROOM SAFE**. |
| **`hf.co/kabcnd/Kenzan-Qwen4-35B-A3B-PinGrid-GGUF`** (`3,247` dl) | `2026-12-13T01:30Z` | **`Apache-2.0`** weights (Metal 4 runtime is **binary-only**) | **Weights/ablation data safe** (binary runtime non-source). |
| **`hf.co/InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M`** | `2026-12-12T19:47Z` | `.g8d` spec: **`Apache-2.0`**; `invram-run`: **`FSL-1.1`** (non-OSI!) | **Math/spec only; quarantine `invram-run` (`FSL-1.1`)**. |
| **`Anemll/Anemll`** (`v0.3.5`, Feb 2026) | `2026-02-14` | **No Qwen4 release; no root `LICENSE` found on `main`** | **N/A** (no Qwen4-35B-A3B support). |

---

## 3. Comprehensive Project-by-Project Audit (Dec 10–13 Fresh Deltas Highlighted)

### 3.1 Android & Snapdragon SoC Projects

1. **`omko-ai/Qwen4-35B-A3B-QNN` (`2026-12-12T00:23Z`, `cd2f8a9fc9`, `369` dl, `OOML v1.0` QUARANTINED):**
   - **What changed Dec 9 → Dec 12:** Upgraded to `omko-0.6.2-py3-none-any.whl` (`5.29 MB`) + `QAIRT 2.51.200` + `sm8850.bin` (`43.50 MB` compiled NPU code) + `weights.bin` (`24.31 GB` = `12.2 GB` 2-bit model + `11.5 GB` n-gram table).
   - **Measured on Xiaomi 17 Ultra (`SM8850` Hexagon `v81` NPU):**
     - **Decode:** **`24.3 tok/s`** (up `+38%` from Dec 9's `17.6 tok/s`!)
     - **Prefill (2,000-token prompt):** **`18.31 s` (`109.2 tok/s`)** (up `2.7×` from Dec 9's `49.7 s` / `40.2 tok/s`!)
     - **Memory & Context:** **`9.5 GB` peak RAM** (down `1.0 GB` from `10.5 GB`!), **`16,384`** ctx, **text-only** (no Vision).
     - **Quality (on 854,335 tokens, 600 prompts, top-1024 KLD):** **`86.9%` same top token**, **`0.189` mean KLD** (vs Unsloth `UD-IQ2_XS` `85.5%` / `0.223` @ `0.8 tok/s` CPU, and Unsloth `UD-IQ2_S` `86.8%` / `0.185`).
   - **vs. Harmony (`SM8850`):** Harmony's `arm21b` (`25.8 tok/s` zero-miss decode) **already surpasses `omko-2bit`'s `24.3 tok/s`** while supporting Native 27L ViT (`230 ms` DSP), Native 4-Frame Video, OpenAI SSE Tool Calling, `1M` QSA, `V4_fitq_10g` higher accuracy, and `Apache-2.0` zero-QAIRT portability. `omko`'s **`109.2 tok/s` 2K prefill** is Harmony's exact next target via `arm22a` (8-query union QSA) + `arm20b` (INT8 Deep-HMX).

2. **`ThinkOffApp/tensorfold-android` (`v0.4.0 → v0.4.2`, Dec 10–12) & `ThinkOffApp/TensorFold@android-0.4.2` (`f7e9b266e9`):**
   - **Major Dec 10–12 Architectural Upgrade:** Pivoted from pure Vulkan GPU to **hybrid Hexagon `v81` HMX prefill + Adreno 840 Vulkan decode**!
     - Added **`libhmx_prefill_skel.so`** (commit `73b8f74acc` replaced proprietary `qhblas_hmx` with **MIT-licensed `llama.cpp` HMX FP16** kernels; `6fb3adb255` chunks prompts `>= 64` / `> 128` tok into 128-row HMX blocks; NPU matched GPU on `64/64` teacher-forced tokens, `KL 0.0022`).
     - Added **Fast mode (`2-bit` cached experts)** with **branchless zero-LUT `q2_val()`** decode (`14e0cf4829` & `8515ef86ec`: **`3.86×` faster unpack**!) + grouped-by-expert batched Q2 MoE prefill shaders (`0ef5c1c880`).
     - Reserves **`900 MB`** for HMX weights on 8–12 GB phones (`3,584 MB` expert cache cap on 12 GB in Fast mode vs `4,608 MB` in Exact mode); added pre-reply **GPU self-check** (`v0.4.1`) and 16 KB Android page-size linking!
   - **Measured on Galaxy Z Fold8 & S26 Ultra (`SM8850`, 12 GB RAM, `47 GB` `RadixArk/Qwen4-35B-A3B-NVFP4`):**
     - **Fast mode (`2-bit` experts + HMX prefill + `MTP K=2` + `4-bit` dense):** Fold8 **`11.83–15.12 tok/s`** write / **`17.25–22.50 tok/s`** 551-tok prefill; S26 Ultra **`7.76–13.58 tok/s`** write / **`16.00–19.64 tok/s`** 551-tok prefill.
     - **Exact mode (`4-bit` experts, Vulkan only):** Fold8 `7.75–10.54 tok/s` write / `8.87 tok/s` long pp; S26 Ultra `6.68–11.26 tok/s` write / `9.36 tok/s` long pp.
     - **4-bit Dense Cliff (192 tokens vs 8-bit ref):** `97.9%` (8b) → `87.0%` (4b body / 8b head) → `85.9%` (4b both).

3. **`egavrin/HexPiston` (`master` + PR `#9` `c56624b`) & `hf.co/egavrin/HexPiston-Qwen4-35B-A3B` (`2026-12-13T05:58Z`):**
   - **Target:** Bare-metal Hexagon `v81` (`libqx_rpc_skel.so`, SDK `6.4.0.2` / Tools `19.0.02`, Rust tokenizer) on **OPPO Find N6 (`CPH2765`, `SM8850`)**, packing `ggml-org/Qwen4-35B-A3B-Q2_K` + `mtp-Q4_0` into a `25.87 GB` `.qxpack` (32-row tiled `Q2_K`/`Q3_K`/`Q4_K` experts, `Q5_K` head, `Q8_0` shared expert) + optional `DFlash2` `.qxdf` (`Q4_K` `297.0 MB` / `Q8` `420.2 MB`, `Apache-2.0` on HF; GitHub repo UNLICENSED).
   - **Measured Reality:** Early-stage `master` took **`6.70 s/tok` (`0.15 tok/s`)** on 1..6-row integer HVX decode vs **`14.27 s/tok` (`0.07 tok/s`)** on HMX decode; PR `#9`'s `throughput.md` explicitly notes its `30 tg / 500 pp` acceptance targets have **not yet been achieved on phone**.
   - **3 Valuable Clean-Room Engineering Patterns:** (a) **Mandatory `+128 B` mapped tail guard** after every `64 MiB` cDSP fixed weight window (preventing HVX 127-byte over-read TLB misses); (b) **Per-layer reuse-calibrated expert cache budgeting** (non-uniform layer allocation based on measured reuse, falling back to uniform split on map failure); (c) **Mixed `Q4_K`/`Q8_0` `DFlash2` pack (`-29.3%` size = `297 MB`)** + confidence-gated variable draft verify (`<= 6` rows) + default subset draft vocab (`--full-draft-head` opt-in).

4. **`RubenTorney/tarkh v1.3.1` (`2026-12-10`, `quanta_core v6.3`) & `RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF` (`69,571` dl, `Apache-2.0` HF / UNLICENSED GH):**
   - **Dec-10 `v1.3.1` Jump (CPU-only ARM64 `i8mm` + Vulkan `--vk-lock` non-swappable RAM; ZERO Hexagon NPU):**
     - **Galaxy S24 Ultra (`12 GB` `SM8650`, `256E-Unpruned-v2` `15.42 GiB`, `5.90 GiB` active RAM, `8.9/10` live, `KLD 0.445`):** **`17.83 tok/s`** CLI `B=1` (`98.7%` LRU, `0` majflt), **`16.30 tok/s`** exact `K=8` JSON SSE, **`16.68–17.06 tok/s`** SSE with lossy `--moe-hot-bias 0.50` (`+38.2%` Python / `+59.7%` Math), `31.29 tok/s` `pp256`.
     - **S24 Ultra (`96E-Turbo`, `62.5%` pruned, `KLD 0.850`, `4.74 GiB` RAM):** `67.02 tok/s` `pp128`, `32.34 tok/s` CLI MTP (`85.7%` acc), `25.73 tok/s` live DFlash2.
     - **Raspberry Pi 5 (`16 GB`, `256E-Unpruned-v2`):** `15.20 tok/s` CLI / `14.41` SSE (`0` swap), `2.93 s` `256×256` ViT.
   - **Quantization Highlights:** `TYPE_42` `SymQ2` (`2.25 bpw`, `{-3,-1,+1,+3}`) + `FWHT-128` + `PerBlockPV` post-quant scale distillation (`-33.5%` KLD) + **`245.7 MiB` stripped Dec-7 `SymQ2` MTP** (duplicate `tok_embd`/`output` & QSA indexers removed). Note `96E` pruning dropped live quality to `5.5/10` vs `8.9/10` unpruned.

5. **`int3ks/BigMoeOnEdge-Snap` (`v8.14`, `2026-12-12`, `Apache-2.0`):**
   - **Dec 10–12 (`v8.12 → v8.14`) Delta:** Added lenient tool-call argument parsing, Claude-style collapsible work blocks, Wake-on-LAN remote API fallback, and `docs/DECISIONS.md` confirming on `SM8850` (MagicPad 3 Pro, `16 GB`) that **CPU decode stays pinned to performance cores `0–5` because prime cores add heat** without sustained throughput gain.
   - **Unchanged Core Benchmarks (`SM8850` MagicPad 3 Pro):** `Qwen4-35B-A3B Mix-33G` (`3.9 GB` cache, `97–98%` hit, 5T CPU decode + `ggml-hexagon` `HTP0` prefill): **`10.0 tok/s` decode (`9.5–11.1`)**, **`62 tok/s` prefill** (`46 pp / 9.8 tg` on `UD-Q4_K_M`; `5.8 tg` on S25U `SM8750`). Best-in-class Android runtime cache (`O(1)` decayed-freq `H=8`, `25%` `MADV_FREE`, `CacheBrake`, `O_DIRECT` FUSE byte-verify self-test).

6. **`th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF` (`1,339` dl, `Apache-2.0`) & `litert-community/Qwen4-35B-A3B` (`23,958` dl, `Apache-2.0`):**
   - **`th0rgal` (no post-Dec 7 commits):** Still the cleanest proof that 100%-RAM-resident Hexagon HMX prefill hits **`102.98 tok/s` `pp512` at just `1.70 W`** even on folded `SM8750` (`v79`, `8.89 GiB` `Full40-HMX-Compact`, `6.91 tok/s` tg, `WT2 PPL ~5.55` due to lossy `40× Q1_0`).
   - **`litert-community/Qwen4-35B-A3B` (no post-Dec 6 commits):** Single `.litertlm` bundle still targets desktop/laptop **`24–36 GB` RAM** (`256K`–`1M` ctx, OpenAI parallel tool calling) — does **not** yet fit 12–16 GB phones.

7. **Upstream Frameworks (`ggml-org/llama.cpp`, `alibaba/MNN`, `mlc-ai/mlc-llm`, `pytorch/executorch` — Dec 10–13 Delta):**
   - **`ggml-org/llama.cpp` (`MIT`, live `gh api` Dec 10–13):**
     - **Hexagon (`v73..v81`):** `#34506` (VTCM `SSM_CONV + L2Norm` fusion, `-48` ops/pass), `#34467` (unified `NORM + GLU + MUL_MAT / MUL_MAT_ID / MUL_MAT_NX` W8A8/F16 pipeline), `#34453` (paired `f32 sigglu` `-36.8%` pkts + fast `f16` `ssm-conv4`/`silu`), `#34443` (`dma-pipeline` cleanup), **`#34516` (merged Dec 13: `GGML_HEXAGON_STUB` CPU CI runner)**, **`#29286` (merged Dec 13: `dflash` `n_embd_inp_enc` & `qwen4` `ple_n_heads` sanity check)**, **`#33963` (merged Dec 13: in-graph `moe-cache` lookup & fill)**!
     - **Adreno OpenCL & Vulkan (active Dec 13 PRs):** **`#30821` (CRITICAL ADRENO WARNING: avoid 8-bit vector pack/unpack in Vulkan — miscompiles on multiple Qualcomm Adreno GPUs!)**, `#30359`/`#30360`/`#30183`/`#30184` (OpenCL direct-cache GDN state read/write + chunkwise GDN prefill w/ row fold + fused `add + rms_norm`), `#34421` (Vulkan `ggml_internal_top_k_rows` for QSA), `#33327` (Vulkan `split_groups` MoE cache w/ `alloc_probe_limit`), `#34518` (OpenCL `q4_K` GLU fusion safety guard), `#34483` (OpenCL device alignment & `max_alloc_size`).
   - **`alibaba/MNN` (`v3.6.1/3.6.2`, `Apache-2.0`):** Direct `source/backend/hexagon/` backend + `MNNFusedGatedDelta` + recent PLE state-refresh fixes for multi-round inference (`skills/support-new-llm/SKILL.md`), but **no turnkey `Qwen4-35B-A3B` Android release yet**.
   - **`mlc-ai/mlc-llm` (`Apache-2.0`):** Issue `#3620` tracks POC `Qwen4-35B-A3B` (HC + PLE + QSA) on **Jetson AGX Orin**; no Android/Snapdragon Qwen4 release yet.
   - **`pytorch/executorch` (`BSD-3-Clause`):** Zero `Qwen4` PRs as of Dec 13 (QAIRT `v2.51` + `v81` schema exist, but static `.pte` graphs do not yet support dynamic 256E MoE + Engram).
   - **Snapdragon X2 Elite (`228 GB/s`, 48 GB RAM):** Runs `Qwen3.6/4-35B-A3B Q4_K_M` at **`31–53+ tok/s`** via `llama.cpp` / `qualcomm/GenieX` (and `JLuethe/S16-Qwen4-35B-A3B` `MIT`, audited in `@res-amd-strix`'s report).

---

### 3.2 iPhone / iOS & 16 GB Edge UMA Projects (Dec 10–13 Fresh Deltas)

1. **`ThinkOffApp/tensorfold-iphone` (`2026-12-11`, `AGPL-3.0` app QUARANTINED / `Apache-2.0` `TensorFold@phone-preview`):**
   - **Dec 11 Delta (`b6d50242e6`, `d838d54e35`, `062cc60acd`):** Added **Fast mode (`2-bit` experts + Apple Neural Engine [ANE] prompt reading + `2,560 MB` expert cache + `4`-expert read-ahead + `A20` PLE gate fix `dfc9e456c`)**! Earlier Dec 8–9 baseline on iPhone 16 Pro Max (`8 GB` RAM, `4.33 GiB` peak, `1,536 MB` cache, `46.9 GB` NVFP4): **`5.9–6.1 tok/s`** cool (`4.2–5.8` sustained voice chat), **`11.9 tok/s`** whole-prompt layer-major prefill (`+77.6%`, `-65.6%` flash reads vs 16-tok chunks), `4.5–4.8 s` cold start via pre-baked `tf-resident-q8.bin`.
2. **`BobClawblaw/tensorfold-qwen4-ios` (`404` on GitHub Dec 13) & HF `BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS` (`Apache-2.0`, `193` dl) + `Unfiltered-EXL3-4bpw` (Dec 12):**
   - Standalone `31.66 GiB` pack (`1.25 GiB` Q4 backbone, `0 GiB` RAM `pread()` `embed_tokens` + `19.07 GiB` FP8 PLE, `9.53 GiB` EXL3 `2.5 bpw` experts, **`~61 MiB` block-streamed 27L ViT**): **iPhone 17 Pro Max (`3.29 GiB` RAM cap)** hit **`44.6–52.2 pp / 12.0–13.3 tg`**; **M5 iPad Pro (`4.99 GiB` cap)** hit **`72.1–76.0 pp / 18.7–21.3 tg`** with `2,475/2,475` experts staying warm during photo turns!
3. **`Corvelis/Qwen4-iPhone` (`v0.1.0`, Dec 6, `Apache-2.0`):** Thin Flutter/Swift wrapper over `llama.cpp` Metal 4 (`31–37 GB` GGUF + `0.9 GB` `mmproj`, iPhone 17 Pro `increased-memory-limit`, `prepare()`/`release()` lifecycle; no post-Dec 6 updates).
4. **`apirathaiya/aiistream-q4` (Dec 8, `Apache-2.0`):** MacBook Air M5 `16 GB` (`<8 GB` model RAM, `32 GB` 4-bit MLX): **`22.7` peak / `15.7–16.9` sustained tok/s** (`+94.5%` vs naive streaming), **`405 tok/s`** 4K layer-pipelined bulk sequential prefill, verified **byte-identical SHA-256 across all ~250K logits**.
5. **`kabcnd/Kenzan-Qwen4-35B-A3B-PinGrid-GGUF` (`2026-12-13T01:30Z`, `3,247` dl, `Apache-2.0` weights, binary-only Metal 4):**
   - **16 GB Mac mini M6 (`1M` context zero-swap!):** **`10.02 GiB` `IQ1_M`** / **`11.00 GiB` `IQ2_XXS`** + `Q2_K` compact MTP (`-189 MiB` reinvested in trunk) + **`k=12` expert noise-cancellation** (`IQ1_M` PPL `6.9106 [k=8] → 6.7478 [k=12]`, beating `11.06 GiB IQ2_XXS [k=8]` `6.8180`, **`60/60` BFCL-Lite-60**!) + **maskless `QSA kv_rows v3`** (`0 B` dense mask up to `256K`, `-325 MiB` scratch, `64K` ctx @ `470.35 pp / 42.03 tg`; `784–934 pp512`, `67–71 tg` w/ `draft-mtp`).
   - **Critical Engram Compression Ablation (`wt2_holdout_128k`, `k=12`):** `Q8_0` (`20.27 GiB`, **`6.7477`**) vs **`IQ4_NL` (`10.73 GiB`, `6.7478` = LOSSLESS `+0.0001`!)** vs `Q2_0` (`5.36 GiB`, `7.1295` = `+0.382` cliff!) vs `Q1_0` (`2.68 GiB`, `7.1589` = `+0.411` cliff!).
6. **`InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M` (`2026-12-12T19:47Z`, `.g8d` `Apache-2.0` / runner `FSL-1.1` QUARANTINED):**
   - **`10.25 GiB` GPU-resident** (`2.129 bpw` **`Gauss8D-AbsVQ`**: `8 KB` L1-resident `[256, 8]` positive Gaussian codebook + `8` sign bits = `65,536` 8D codewords + `FWHT-64`), `1M` ctx on **12 GB RTX 3060 + 16 GB RAM** (`11.03 GiB` VRAM / `11.75 GiB` RAM via `K4V4`), `HumanEval 86.0% / HumanEval+ 81.1%`!
7. **`tellkunworking-dotcom/mlx-qwen4-edge` (`2026-12-13T04:37Z`, UNLICENSED QUARANTINED):**
   - **Experiment 004 (`2026-12-13`):** Layer-wise streaming `WHT + 128K-calib Cholesky GPTQ 3-bit` (`static_groups` actorder, `4.33 GiB` RSS!) cut all `30,720` MoE matrices' reconstruction error **`-42.46%`**, code KL **`-14.4%`**, JA KL **`-9.4%`**, eliminating simplified-Chinese bleed — **AND proved two critical facts:** (1) unrotated 3-bit PLE (`20.48B`) creates a hard multilingual PPL floor (`+9.89% → +15.11%`) vs 4-bit PLE; (2) `moe_activity` shows **`17×` activation skew** with `gate_proj` (`0.0124` err) far more compressible than `up_proj`/`down_proj` (`11,540` promotion recommendations). Also explicitly rejects tensor-level CPU/GPU UMA split (`ADR-002`)!
8. **`joel-gennari/Qwen4_Jetson_NX_16GB_GA1A` (`2026-12-13T05:02Z`, `MIT`):**
   - **16 GB UMA Jetson Orin NX (`IQ1_M`, `32K` ctx):** Lifted stock `llama.cpp` **`15.67 → 32.44 tok/s`** (`49.71` thinking off) via draft boost + prompt caching (`21,517/22,092` tok reused) + **"Draft while asking"** (speculatively generating the likely answer while waiting for user clarification: `19.49 → 7.40 s` perceived wait) + structured clarification (`15/20 → 18/20` coding tasks solved).
9. **`Anemll/Anemll`:** Last release `v0.3.5` (Feb 2026); **zero `Qwen4-35B-A3B` support**.

---

## 4. Master Cross-Platform Benchmark Comparison (Phones & 16 GB Edge)

| Platform & Engine | SoC / RAM | License | Model Pack & Size (+ Engram) | Decode (`tok/s`) | Prefill (`tok/s`) | Vision / Features | Quality Notes |
|---|---|---|---|---:|---:|---|---|
| **Harmony (`arm21b` + `v47`)** *(Our Engine)* | **Redmagic 11 Pro `SM8850` `v81`**, 16 GB | **`Apache-2.0`** | `V4_fitq_10g` (`~10.15 GiB` 100% RAM) + `21.14 GB` `Q4E2` `INT8` | **`25.8` peak / `23.8–24.5` live** (`DFlash2`) | **`~55`** (`arm22a` + `arm20b` HMX target `100–250+`) | **27L NPU ViT (`230 ms` DSP), 4f Video (`875 ms`), SSE Tools, `1M` QSA** | **High-prec dense (`cos=0.999955`), lossless `INT8` Engram** |
| **`omko-ai` (`omko 0.6.2`, Dec 12)** | Xiaomi 17 Ultra **`SM8850` `v81`**, 16 GB | **`OOML v1.0`** *(Non-OSI)* | `omko-2bit` `12.2 GB` (`+11.5 GB` Engram, `9.5 GB` peak RAM) | **`24.3`** | **`109.2`** (`2K` in `18.31s`) | Text-only, `16K` ctx, requires `QAIRT 2.51.200` | `86.9%` top-1, `0.189` KLD |
| **`TensorFold Android v0.4.2` (Dec 12)** | Fold8 / S26U **`SM8850`** (`Adreno 840` + `HMX`), 12 GB | `AGPL-3.0` app / `Apache-2.0`+`MIT` eng. | `NVFP4` `47 GB` (`2b` Fast / `4b` Exact cache + `MTP K=2`) | **`13.6–15.1`** Fast (`10.5–11.3` Exact) | **`19.6–22.5`** (`HMX` Fast, `8.9–9.4` Exact) | Voice + HTML Canvas + Android tools | `4b` dense drops top-1 `97.9%→85.9%` (`-10.9 pp`) |
| **`Tarkh v1.3.1` (`quanta_core v6.3`, Dec 10)** | Galaxy S24U `SM8650` (CPU `i8mm`), 12 GB | **UNLICENSED** GH / `Apache-2.0` HF | `256E-Unpruned` `15.4 GiB` (`5.9 GiB` `--vk-lock`) / `96E` `10.1 GiB` | **`16.3–17.8`** (`256E`) / **`25.7–32.3`** (`96E`!) | `31.3` (`256E`) / `67.0` (`96E`) | Text-only on phone (`Pi 5` ViT `2.93 s`), USB/BT bridge | `256E` `KLD 0.445` (`8.9/10`); `96E` `KLD 0.850` (`5.5/10`!) |
| **`BigMoeOnEdge-Snap v8.14` (Dec 12)** | MagicPad 3 Pro **`SM8850`** (`5T` CPU + `HTP0` pp), 16 GB | **`Apache-2.0`** | `Mix-33G` (`3.9 GB` cache, `97–98%` hit) | **`9.5–11.1`** (`10.0` med; `5.8` S25U) | **`46–62`** (`HTP0`) | On-demand `mmproj`, tool calls, WoL | Full `Q4`/`Q8` quality |
| **`th0rgal Full40-HMX-Compact`** | Razr 60 Ultra `SM8750` `v79`, 16 GB | **`Apache-2.0`** | `8.89 GiB` (`+10.73 GiB` `IQ4_NL`, `40× Q1_0`) | `6.91` (`10.98` peak tri) | **`102.98`** @ **`1.70 W`** | Text-only | `WT2 PPL ~5.55` (`Q1_0` degradation) |
| **`HexPiston` (Dec 13)** | OPPO Find N6 **`SM8850` `v81`**, 16 GB | **UNLICENSED** GH / `Apache-2.0` HF | `25.87 GB` `.qxpack` (`Q2_K`/`Q4_K`/`Q5_K`) + `DFlash2` | `0.15` (`6.70 s/tok` on `master`; PR `#9` unmeasured) | Unmeasured | Text-only, `4K` ctx | Early prototype |
| **`TensorFold iOS` (`BobClawblaw`)** | iPhone 17 Pro Max (`3.29 GiB` cap) / M5 iPad Pro (`4.99 GiB`) | `Apache-2.0` HF (GH `404`) | `31.66 GiB` (`EXL3 2.5bpw` + `19 GiB` FP8 PLE) | **`12.0–13.3`** (iPhone) / **`18.7–21.3`** (iPad) | **`44.6–52.2`** / **`72.1–76.0`** | **`~61 MiB` block-streamed ViT** | `1.25 GiB` `Q4` backbone |
| **`TensorFold iPhone` (`ThinkOffApp`, Dec 11)** | iPhone 16 Pro Max (`8 GB`, `4.3 GiB` peak) | `AGPL-3.0` app / `Apache-2.0` eng. | `46.9 GB` `NVFP4` (`1.5–2.5 GB` cache + `2b`/ANE Fast) | **`4.2–6.1`** (Dec 9 Exact; Fast Dec 11 TBD) | **`11.9`** (layer-major) | Hands-free offline voice chat | Full NVFP4 / 2b Fast |
| **`Kenzan-PinGrid` (Dec 13)** *(16 GB Ref)* | Mac mini M6 (`16 GB` UMA, Metal 4) | **`Apache-2.0`** weights | `10.02 GiB` `IQ1_M` (`k=12`) + `IQ4_NL`/`Q1_0` Engram | **`47.8–51.0`** (`67–71` `draft-mtp`) | **`784–934`** (`pp512`) | `1M` ctx (`64K` `42 t/s`), `60/60` BFCL | `k=12` lifts `IQ1_M` past `IQ2_XXS` |
| **`GA1A` (Dec 13)** *(16 GB Edge Ref)* | Jetson Orin NX (`16 GB` UMA) | **`MIT`** | `IQ1_M` (`32K` ctx) + draft boost | **`32.44`** (`49.71` no-think) | — | Prompt cache + "Draft while asking" | `15/20 → 18/20` coding solves |

---

## 5. Engine + Quantization Extrapolation Matrix for Harmony (`SM8850` Real-Data Ceiling Physics)

Ranked strictly by **Rule #1 (Real-Data Ceiling First)**, **Rule #2 (Full-System Cost Accounting)**, and **OSI License Compliance**:

| # | Category | Idea & Source | License | Verdict | SM8850 Real-Data Ceiling & Concrete Action for Harmony |
|---:|---|---|---|:---:|---|
| **1** | **Quant / Inference** | **`k=12` Expert Noise-Cancellation (`--moe-top-k 12 --moe-norm-cal token-alpha`) on `100%`-RAM `V4_fitq_10g`** (`Kenzan-PinGrid` Dec 13 + `arXiv:2612.13386`) | `Apache-2.0` | **`GO (P0)`** | On `100%`-RAM-resident `V4_fitq_10g` (`0%` UFS misses!), expanding `k=8 → k=12` adds only `+4` experts (`~1.2 MB` / layer = `+48 MB/tok` = `+0.7 ms/tok` at `62.5 GB/s` `dma40`, `-3%` speed!) while `Kenzan` proved **`-0.16` PPL & `60/60` BFCL** on `10 GiB` quants! Already wired in `arm20a`/`arm22a` — benchmark `k=8` vs `k=10` vs `k=12` on `V4_fitq_10g` immediately! |
| **2** | **Engine (Safety)** | **`+128 B` Over-Read Tail Guard on Every cDSP Mapped Weight Window** (`egavrin/HexPiston` hardware lesson, Dec 13) | Clean-room HW fact | **`GO (P0)`** | HVX 128-byte vector loads can touch up to `+127 B` past a tensor end; `HexPiston` hit a real `SM8850` cDSP TLB miss on the last record of a `64 MiB` window without `+128 B` tail padding. Audit `dsp/vtcm_mgr.c` / `src/fastrpc_bridge.c` `rpcmem` slab sizes (`+4 KiB` guard tail, `0` perf cost). |
| **3** | **Quant (Engram)** | **Keep `Q4E2` `INT8` (`21.14 GB`) / Optional `IQ4_NL`/`Q4` (`10.7 GB`) — REJECT `Q2`/`Q1` Engram!** (`Kenzan` Dec 13 + `mlx-qwen4-edge` Exp 004 Dec 13) | Clean-room ablation | **`GO (P0)`** | Two independent Dec-13 ablations prove `Q8_0` (`6.7477`) ≈ `IQ4_NL` (`6.7478`, lossless!) while `3-bit` unrotated PLE raises JA PPL `+5.2 pp` and `Q2_0`/`Q1_0` PLE jumps `+0.38–0.41` PPL. Confirms Harmony's `Q4E2` `INT8` (`+0` PPL) & optional `4-bit` (`~10.7 GB`) are optimal; **never ship `Q2`/`Q1` Engram**. |
| **4** | **Quant (Drafter)** | **Mixed `Q4_K`/`Q8_0` `DFlash2` Pack (`~297 MB`, `-29.3%` DDR!) + `245.7 MiB` Stripped `SymQ2` `blk.40` MTP** (`HexPiston` HF `Apache-2.0` + `Tarkh` HF `Apache-2.0` + `Kenzan`) | `Apache-2.0` | **`GO (P1)`** | Shrinking `DFlash2` linear layers `Q8 → Q4` (`420 → ~297 MB`) while keeping selector codebooks `Q8`/`FP16` directly cuts `DFlash2` DDR traffic `-29%` (shaving another `~80–110 ms` off `arm21b`'s `399.7 ms` `df2` time! Gate via `AL` A/B on `V4_fitq_10g`). Also confirm `blk.40` MTP strips duplicate `tok_embd`/`output` & QSA indexers (`-218 MiB`!). |
| **5** | **Quant (Asym MoE)** | **Asymmetric `gate_proj` vs `up_proj`/`down_proj` Bit Budget in `FITQ v4`** (`mlx-qwen4-edge` Exp 004 Dec 13: `17×` skew, `gate_proj` `0.0124` err) | Clean-room math | **`GO (P1)`** | Let `FITQ v4` sensitivity sweeps allocate lower bits (`t2`) to `gate_proj` and protect hot `up_proj`/`down_proj` at `t3`/`t4` inside the same `~10.15 GiB` 100%-RAM budget (zero DSP kernel change!). |
| **6** | **Engine (Prefill)** | **Close the Prefill Gap to `omko-ai` (`109.2 tok/s` 2K) & `th0rgal` (`102.98 tok/s` `pp512` @ `1.70 W`)** (`arm20b` INT8 Deep-HMX + `arm22a` 8Q Union-QSA) | Clean-room (`MIT` ref) | **`GO (P0)`** | Both `omko-ai` (`SM8850`) and `th0rgal` (`SM8750` `1.70 W`!) prove 100%-RAM-resident Hexagon HMX clears `100+ tok/s` prefill effortlessly once every layer executes on HMX with zero UFS re-reads. Harmony's `arm20b` (`~55 TOPS` INT8 Deep-HMX) + `arm22a` (8-query union QSA) + `V4_fitq_10g` targets **`150–300+ tok/s`**. |
| **7** | **Engine (Vision RAM)** | **`~61 MiB` Block-Streamed 27L ViT Ping-Pong Buffer** (`BobClawblaw` iOS/iPadOS) + **Pre-Reply NPU Self-Check** (`TensorFold Android v0.4.1`) | `Apache-2.0` | **`GO (P1)`** | Streaming 27L ViT blocks (`~30.5 MiB` × 2) instead of mapping the full `458 MiB` `.q4v` guarantees zero `MemAvailable` pressure on 12–16 GB phones during multimodal turns; a 1-token startup self-check catches silent driver/PD faults before user output. |
| **8** | **Engine (Adreno/GPU)** | **Track Dec 13 `llama.cpp` Adreno OpenCL GDN Cache Direct R/W (`#30359`/`#30360`) & Vulkan 8-bit Miscompile Guard (`#30821`)** | `MIT` | **`WATCH`** | Keep Adreno OpenCL/Vulkan as secondary/diagnostic paths; if reviving Adreno GPU kernels, NEVER emit Vulkan 8-bit vector pack/unpack (`#30821` miscompiles on Adreno!). |
| **9** | **UX / Agent** | **Interactive "Draft While Asking" (`GA1A` `MIT`, `19.49→7.40 s`) + `64t/128t/192t/256t` Vision Presets + `prepare()`/`release()` HTTP Control** | `MIT` / `Apache-2.0` | **`WATCH`** | Zero-DSP-cost `:8080` UX multipliers once `arm22a` + `V4_fitq_10g` land. |
| **10** | **Quant / Engine (Traps)** | **Expert Pruning (`96E`/`128E`), `Q1_0` Routed Experts (`th0rgal`), Lossy `--moe-hot-bias` (`Tarkh`), `4-bit` Dense Body (`TensorFold`), Runtime `EXL3`/`Gauss8D` LUT VQ on HVX, or Closed QNN/OOML** | — | **`NO-GO`** | Proven regressions: `96E` pruning collapses live score `8.9→5.5/10`; `4-bit` dense drops top-1 `-10.9 pp` (`97.9%→87.0%`); `Q1_0` pushes PPL `5.30→5.55`; `Gauss8D-AbsVQ` `[256,8]` `8 KB` codebook hits SM8850's VTCM `vgather` crossbar wall (`16.6–22.7 GB/s` at 8T, `4.5×` slower than `uDMA`, `probe/HW_GATE_REPORT.md` §3.5!); `omko-ai` `OOML` & `AGPL` apps are legally excluded. |
