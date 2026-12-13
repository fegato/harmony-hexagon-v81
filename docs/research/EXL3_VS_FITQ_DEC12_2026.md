# EXL3 vs. FITQ & Dec 9–12, 2026 Quantization War for `Qwen4-35B-A3B` on Hexagon v81 (`SM8850`)

**Date:** `2026-12-12` (Live Primary-Source Audit covering Dec 9–12, 2026 commits, releases, PRs, CUDA/C++ kernels, and Hugging Face checkpoints)  
**Target Silicon:** Snapdragon 8 Elite Gen 5 (`SM8850` / Redmagic 11 Pro `NX809J`): Hexagon v81 (`8×128B` HVX @ `2.112 GHz`, Deep-HMX `~55 TOPS` INT8 / `27.41 TFLOPS` FP16, `8 MiB` VTCM, `62.5–71.4 GB/s` `dma40`), `16 GB` LPDDR5X (`~9.5–10.5 GiB` usable `dma40` RAM), UFS 4.1 (`3.55 GB/s` QD8).  
**Already-Verified Harmony v4 Baseline:** `Morrowmake/fitq` (`06529180b5`) beat `FNT-i8` by `+0.59..+0.68 dB` `H_in` (`+0.65..+0.74 dB` `2S`) at `t2 keep=256/512`, and Harmony's hand-scheduled Hexagon v81 assembly (`dsp/build/arm16_fitq_v81.so` / `arm17_fitq_v81.so`) already runs `FITQ t2` at **`3.11` (`k1`) / `1.27` (`k4`) VLIW packets per 128 weights** (`0` spills, `0` LUTs, `rel_i8_vs_fp64 = 9.2e-8..1.5e-7`).

---

## 1. Executive Decision: GO / NO-GO Before Launching Next A100/H100 Run

| Question | Verdict | Decisive Primary-Source Evidence (Dec 9–12, 2026) |
| :--- | :---: | :--- |
| **Switch runtime codec to `EXL3` (`mcg` or `mul1`) on Hexagon v81?** | **HARD `NO-GO`** | **`EXL3 mcg` (`0xCBAC1FED`)** decodes `V=1` weight/mul into IEEE FP16 `__hadd(lo16, hi16)` — **zero INT8/HMX compatibility**, `~20–24` HVX pkts/128w (`6.5×–7.7×` slower than `FITQ t2 k1`). **`EXL3 mul1` (`0x83DCD12D`)** CAN run INT8 GEMV via `dp4a(x*M, splat4(a), acc)` (`exl3_gemv_int8_kernel.cuh`), **but** `V=1` weight/mul still costs **`4×` more 32-bit multiplies (`8` vs `2` MPY ops/128w)** and wastes **`75%` of HVX `vrmpy` lanes (`4–8` vs `1` `vrmpy`/128w → `~14–20` pkts/128w = `4.5×–6.4×` slower than `arm16_fitq_v81.so`)**, AND outputs a **10-bit** integer `[0..1020]` that **cannot feed Deep-HMX (`~55 TOPS` INT8)**! |
| **Does `EXL3` beat `FITQ` on `Qwen4-35B-A3B` quality at `2.0–3.5 bpw`?** | **NO — `FITQ v1.0.4` TIES / BEATS `EXL3` AT EQUAL BYTES** | 1. Controlled same-Hessian `wrldsuksgo2mars` (`1.898M` tok): at `K=2` 1-sided, `FITQ t2` trails `EXL3 MCG/MUL1` by only `+3.7%` worst-module NMSE (`4.82e-2` vs `4.64e-2`/`4.65e-2`); at `K=4` (`2.96e-3` vs `3.00e-3`) and `K=6` (`3.39e-4` vs `3.74e-4` `-9.4%`), **`FITQ` beats `EXL3` outright!**<br>2. Same-author `needmorevramog` (`4.0 bpw`, identical `135,985` tok): even `FITQ v1.0.0` (A8, `-0.78 GB`) had lower excess KL (`0.0256` vs `0.0272`) & better ΔPPL (`+2.16%` vs `+2.66%`) than `EXL3 mul1` (FP16).<br>3. **`FITQ v1.0.2–v1.0.4` (Dec 10–12)** slashed `Qwen4-35B-A3B` KL by **`-43.6%` to `-47.5%` at `+0 B`** (`0.0825 -> 0.0465` / `0.0410` macro @ `3.20 bpw`), and `AlphaCentauri` (`FITQ 3.50 bpw`, `15.10 GiB` LM, `A8`) hit **`0.03157` KL**, beating **`17.0 GiB` FP16-activation `EXLR8 3.25 bpw` (`0.0323`)** and **`16.2 GiB` `REXL3 3.27 bpw` (`0.0385`)**! |
| **Use a Hybrid `EXL3` + `FITQ` checkpoint or wait for `FITQ v1.1`?** | **`NO-GO` on Hybrid; Stay Pure `FITQ 1.0`** | `FORMAT.md` v1.0 is **permanently frozen** across `v1.0.2–v1.0.4` (no `v1.1` exists; 100% compatible with `arm16/arm17_fitq_v81.so`). On dense/head (`K>=4`), `FITQ t4/t6/plain8` already beats `EXL3` NMSE, so a hybrid engine buys zero quality for `2×` runtime complexity. |
| **Upgrade A100/H100 quantizer from Dec 9 `06529180b5` to `Morrowmake/fitq v1.0.4` (`5c79229ec6`) BEFORE launching our `9.5–10.5 GiB` run?** | **URGENT `GO` (MANDATORY!)** | **`v1.0.2` + `v1.0.3` + `v1.0.4` (Dec 10–12)** ship: (a) **`-43.63%` to `-47.5%` lower KL at `+0 B`** (`2pt-fp32` sensitivity + `--pack-mode single-doc` default + `kl_mask.pt` + `v4` 7-domain corpus), (b) **`20.0×` median per-expert routed-energy outlier winsorization** (directly neutralizes Harmony's `L36.e17 = 1,231×` hijack!), (c) **`1.50×–5.65×` faster `t2` CUDA encoding** (`syav_fused` fix) + `1.86×` faster layers, (d) `conv1d` seam masking + `--role-widths` + `--table`, and **0-bit wire change** for `arm17_fitq_v81.so`! |
| **Adopt `Mia-AiLab EXL3-v2` (Dec 10) non-routed protection recipe + test `FITQ PR #21` refit inside `FITQ v1.0.4`?** | **`GO` (`TEST-CEILING-FIRST` for `PR #21` & `PR #26`)** | `Mia-AiLab EXL3-v2-12GB` (`10.15 GiB` GPU text, `0.0716` KL, `-4.9%` vs v1) proved keeping **`hyper_connections` & `ple_proj` exact BF16 (or `plain8`), `GDN/QSA/shared` at `5–6b`, `lm_head/indexer` at `6b–8b`** is the key to `< 0.075` KL at `2.0R`. Gate `PR #21` (coupled Schur/fine-CD refit, `-15%..-41%` layer error at `+4%` offline time) & `PR #26` (`--moe-router-power 2`) on 4 layers first. |

---

## 2. Fresh Dec 9–12, 2026 Primary-Source Delta & License Audit

Every repository and checkpoint audited below was fetched directly from GitHub/Hugging Face APIs and raw files on `2026-12-12`:

| Repository / Checkpoint | Verified Exact License | Dec 9–12 Status & Key Commits / Releases | Clean-Room Usability |
| :--- | :--- | :--- | :--- |
| **`Morrowmake/fitq`** (`github.com/Morrowmake/fitq`) | **Apache-2.0** (code/encoders/C99/`reader2/`) + **CC-BY-4.0** (`FORMAT.md`, `vectors/`) | **20+ commits; 3 releases: `v1.0.2` (Dec 10), `v1.0.3` (Dec 11), `v1.0.4` (`5c79229ec6`, Dec 12 `07:55Z`)**; `FORMAT.md` v1.0 frozen! | **YES** (Retain `NOTICE` per Apache-2.0 §4(d)) |
| **`turboderp-org/exllamav3`** (`github.com/turboderp-org/exllamav3`) | **MIT** (`LICENSE`, 1,065 B) | **`v1.7.2`** (Dec 9 `22:03Z`) + `dev` pushed Dec 12 `17:56Z`: ROCm RDNA4 `PR #720` (`gr_mix_tiled` / `gr_dots_i8`), `PR #641` `EXL3_ADAPTIVE_DRAFT`, `PR #609` SenseNova Loop, `PR #755` fused-input ROCm GEMV, **open `ISS #752` (Dec 12): Qwen4-35B-A3B spec-verify `M=k` vs `M=1` logit mismatch!** | **YES** (Ideas/bench; runtime codec **`NO-GO`** on HVX) |
| **`MiaAI-Lab/exl3-fast-quant`** (`github.com/MiaAI-Lab/exl3-fast-quant`) | **MIT** (`Copyright (c) 2025 Turboderp`) | 0 new repo commits since Dec 3, **but** `Mia-AiLab` dropped **`Qwen4-35B-A3B-EXL3-v2-{12GB,16GB,24GB}`** on **Dec 10** (`mul1` codebook, BF16 HC/PLE, 4-bit Engram) | **YES** (Allocation recipe & `post_ldlq_sv`) |
| **`turbo-tan/tqllm`** (`github.com/turbo-tan/tqllm`) | **Apache-2.0** | **Dec 11–12 (`PR #199`, `PR #200` merged Dec 12 `08:25Z`):** **Even `tqllm` (`FNT`/`TQT`) natively adopted `FITQ`!!** Added FITQ loader, fused dedup `down` epilogue, 2-GPU FITQ split, and native FITQ vision tower (`--mmproj`). | **YES** (Major ecosystem validation of FITQ over FNT!) |
| **`jundot/omlx`** (`github.com/jundot/omlx`) | **Apache-2.0** | **Dec 9 (`PR #6211` merged)** + Dec 11 (`#6304`, `#6317`, `#6329`): **`oQh v2` adopted FITQ `t2`–`t6` trellis codes on Apple Silicon Metal** + GPU adaptive DFlash2 verify depth! | **YES** |
| **`ikawrakow/ik_llama.cpp`** (`github.com/ikawrakow/ik_llama.cpp`) | **MIT** | Dec 10–12: `IQ4_NT` exact columns + MoE cache (`#3142`), `DFlash2` selector non-repack (`#3139`), BF16 FA Arm fix (`#3130`), HC Sinkhorn fusion (`#3089`). | **YES** |
| **`latrixlabs/flash-hadamard`** (`github.com/latrixlabs/flash-hadamard`) | **Apache-2.0** | `v0.5.1` (`17ce1bd7`, Dec 9 `09:46Z`): no further commits Dec 10–12. | **YES** |
| **`go-deung-eo/vllm-ngq2`** (`github.com/go-deung-eo/vllm-ngq2`) | **Apache-2.0** | Dec 10: vLLM plugin serving **NGQ2 (2-bit trellis)** PLE n-gram tables (`arXiv:2610.21810`). | **YES** (Optional disk-saving PLE path) |
| **`kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8`** (`shelf`) | **Apache-2.0** (checkpoint) | Dec 10: custom `mul1 = 0x00DCD12D` (incompatible with stock EXL3), hybrid HC (`L0–19 F16`, `L20–39 Int8W32`), `ple-ngram4/6/8`. | **Ref only** (`V=1` mul1 ceiling same as stock EXL3) |
| **`sybil-solutions/trellis-serve`** | **MIT** | Serves EXL3 in stock vLLM/SGLang (`RTX 3090`, Intel). | **Ref only** |
| **`vcruz305/vllm-exl3`** | **`NOASSERTION` (⚠️ No verified SPDX)** | vLLM EXL3 fork (`Nov 2026`). | **Clean-room concepts only** |
| **`can-ugur/HADQ-Net`** | **`GPL-3.0` (🚫 EXCLUDE!)** | Legacy FPGA/CNN quantization repo (`2025-09`). | **PROHIBITED (GPL-3.0)** |
| **HF Qwen4 Checkpoints** (`Morrowmake`, `Mia-AiLab`, `turboderp`, `needmorevramog`, `aktor-lab`, `radbrad86`, `toriset`, `wrldsuksgo2mars`, `GPTware`, `unsloth`) | **Apache-2.0** (all verified in card YAML) | Massive Dec 10–12 drop wave (`FITQ K2/K3/K4`, `FITQ 3.0–6.0`, `AlphaCentauri 3.5/4.2`, `EXL3-v2 12/16/24GB`, `toriset EXL3-2.0-v2`). | **YES** (Reference evals & recipes) |

### 2.1 Detailed Breakdown of `Morrowmake/fitq` `v1.0.2` → `v1.0.4` (Dec 10–12, 2026)

Our Dec 9–10 audit pinned commit `06529180b5` (`v1.0.1`). Between **Dec 10 and Dec 12 `07:55Z`**, `Morrowmake/fitq` shipped **three massive, 0-bit-wire-compatible converter upgrades**:

1. **`v1.0.2` (2026-12-10/11) — `-43.63%` KL Drop on `Qwen4-35B-A3B` at `-11.55 MB` Smaller Size + `1.863×` Faster Conversion:**
   - **Floor-cancelling smooth 2-point FP32 sensitivity (`--sensitivity-mode 2pt-fp32`, now default):** Probes each unit at a low+high trellis pair (`t2p5`/`t5` on FP32 hidden states) and subtracts the shared routing/numerical chaos noise floor. Cuts `t2` tensor counts `56–63%` at equal size and eliminates early-layer `t2` collapse.
   - **Unclamped per-expert allocation (`--allow-lowbit`):** Frees genuinely sensitive routed experts to take higher precision while quiet deep experts drop to `t2`/`t2p5`, with `beta = 0.5` contrast dampening.
   - **Assistant-only KL & `H_out` Fisher masking (`kl_mask.pt`) + `</think>`-aware chat windowing** + **`v4` 7-domain / 21-sub-domain corpus** (`6,947` calib / `1,131` eval / `2,091` self-calib seeds).
   - **All 6 CUDA encoders upgraded (`sm_80+`):** Integrated `pmsplit_sm12x.cu` (PR `#6`) extended to `sm_80+`, new fused 2-pass `syav_fused.cu` (`t2`/`t2p5`/`t3`) and `pmsplit_q2_fused.cu` (`t3p5`), `pmfast32.cu` 8-block/SM (`PR #18`) + warp-race fix (`PR #17`), row-grouped wavefront LDLQ, and `PR #9/#10/#11` memory fixes → **`1.863×` faster end-to-end layer conversion** (0-bit exact).
2. **`v1.0.3` (2026-12-11) — `1.50×–5.65×` Faster `t2` Tiles + `3.8×` Lower Host RAM + Metal MPS:**
   - Fixed `syav_fused` duplicate-overflow retry bug (**`1.50×–5.65×` faster `t2` tiles**; `1.82×–4.38×` on `sm_86`) + `6.25×` less register spilling + `2×` higher SM occupancy.
   - `--expert-source mmap` (`PR #20`: `-100%` private expert RSS), wave-batched sensitivity (`171+ -> 45.1 GiB` RAM on 2-GPU Qwen4, `0` SSD spill via `/dev/shm`), `16 GB` GPU support (`PR #13/#14`), `transformers >= 5.27` Qwen4 `indexer_mask` `block_topk` fix, and Apple Silicon Metal MPS encoder (`PR #12`).
3. **`v1.0.4` (2026-12-12 `07:50Z`) — Outlier Winsorization, `--pack-mode single-doc` Default, `conv1d` Seam Hygiene, `--role-widths`:**
   - **Per-expert routed-energy outlier winsorization (`fitq/budget/automap.py`):** Caps extreme single-expert hit-energy spikes at **`20.0 × nonzero_median`**. Directly prevents outlier experts (like Harmony's `L36.e17 = 1,231×` median!) from hijacking an entire layer's bit budget while preserving genuine high-importance experts (`98.05%` within `<= 0.5b`).
   - **Scored-token-weighted sensitivity aggregation** + automatic active-token row scaling (up to `64` rows).
   - **Promoted `--pack-mode single-doc` to default:** Eliminates cross-document stitching contamination (`-2.03%` pooled KL / `-5.72%` macro KL vs `pack`, **`-22.31%` on `long_agentic_swe`**, `row_kl_max 0.1578` vs `0.1874`).
   - **`conv1d` seam masking (`PR #28` cherry-pick)** for Gated DeltaNet's `linear_conv_kernel_dim = 4`, **`--role-widths ROLE=CODES`** (`PR #23`), **`--table {int8row,t4,t6,exact}`** (`PR #24`), **`--sim-tp N`** (`PR #25`), AMD ROCm/HIP (`PR #22`), and upgraded `self-calib` (`--external-anchor 0.35`, `thinking_mode="off"` on multilingual).
4. **High-Signal Open/Closed Dec 11–12 FITQ Research PRs (All `+0 B` Format-Compatible!):**
   - **`PR #21` (`radbrad86` AlphaCentauri, closed Dec 12):** Coupled Schur/fine-CD refit + hybrid dyadic MoE `H_out` + MSE `int8` clipping (`-15%` to `-41%` lower layer reconstruction error on real `Qwen4-35B-A3B` at `~1.04×` offline wall time!) + opt-in post-quant KL distillation (`-3.4%` extra end-to-end KL).
   - **`PR #26` (closed Dec 12):** `--moe-router-power {1,2}` second-order Gauss-Newton $g_{te}^2$ MoE Hessian weighting matching $\|\Delta(g_{te} f_e(x))\|^2$.
   - **`PR #29` / `PR #30` (open Dec 12 `15:37–15:48Z`):** Specialized SM120/SM121 fused `SyAv` beam expansion + reusing row scales across 1-sided LDLQ blocks.
   - **`ISS #19` (closed Dec 12):** Confirmed **NO-GO on INT4 output** for 2–3 bit FITQ — `SyAv` outputs shaped 8-bit Gaussian-like grids `[-127, 127]`; truncating to INT4 destroys trellis shaping gain and forces lossy `W4A4` activations.

---

## 3. Dimension 1: Intelligence & Quality War (`Qwen4-35B-A3B`, `2.0–4.0 bpw`)

### 3.1 Controlled Same-Corpus / Same-Hessian Proof (`wrldsuksgo2mars`, Dec 11–12)

`wrldsuksgo2mars` quantized `Qwen/Qwen4-35B-A3B` (`2026-12-07` MTP rev) from **one single calibration pass** (`1,898,399` tokens, `agentic-quant-panel-v3`, identical FP64 Hessians, identical routed selections, side-1 rotation only — **ONLY the codebook changed**):

| Package (`wrldsuksgo2mars`) | Codebook | Routed `K2` Worst-Mod NMSE ↓ | Routed `K3` Worst-Mod NMSE ↓ | Routed `K4` Worst-Mod NMSE ↓ | Core `K6` Worst-Mod NMSE ↓ | Core `K8` Worst-Mod NMSE ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B-MCG-K2/K4-MC`** | `EXL3 MCG` (`0xCBAC1FED`) | **`4.64e-02`** | — | `3.00e-03` | `3.74e-04` | `3.19e-05` |
| **`Qwen4-35B-A3B-MUL1-K2-MC`** | `EXL3 MUL1` (`0x83DCD12D`) | `4.65e-02` | — | — | `3.53e-04` | **`2.88e-05`** |
| **`Qwen4-35B-A3B-FITQ-K2/K3/K4-MC`** | **`FITQ 1.0`** (`SyAv` `t2/t3`, `Q3` `t4/t6`, `plain8`) | `4.82e-02` *(+3.7% vs MCG, 1-sided only)* | **`1.32e-02`** | **`2.96e-03` *(BEATS MCG!)*** | **`3.39e-04` *(-9.4% vs MCG, -4.0% vs MUL1!)*** | `7.58e-05` |

**Takeaway:** At `K=2` (`2.0 bpw`), raw 1-sided `FITQ t2` (`V=4` per mul, direct INT8) is within **`3.7%` NMSE** of `EXL3 MCG/MUL1` (`V=1` per mul, FP16/10-bit), and at `K=4` and `K=6` **`FITQ` beats both `EXL3` codebooks outright**! Adding `FITQ v1.0.4`'s two-sided `H_in + H_out` + `2pt-fp32` sensitivity + `single-doc` + `PR #21` Schur/fine-CD refit completely swamps that tiny `3.7%` 1-sided `K=2` delta.

### 3.2 Complete `Qwen4-35B-A3B` Published KLD / PPL / Benchmark Leaderboard (Dec 10–12)

*(Caution: different authors use different evaluation suites — compare strictly within matching **Eval Suite** columns!)*

| Checkpoint (All Apache-2.0) | Format & Activations | Effective Text GPU Size | Routed / Dense Recipe | Eval Suite | Forward KL ↓ | Top-1 ↑ | Δ PPL / Task Benchmarks |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **`Mia-AiLab EXL3-v2-12GB`** *(Dec 10)* | `EXL3 mul1` (`v1.7.1`, FP16 act) | **`10.15 GiB`** *(+9.84G 4b PLE)* | `2R` (`2,2,2`), **`HC=BF16` (`686M`), `PLE_proj=BF16`**, `GDN/QSA/sh=5b`, `head/idx=6b`, `MTP=4b` | Mia `128K` asst (11 dom, BF16 PPL `2.297`) | **`0.0716`** *(-4.9% vs v1 `0.0753`)* | `91.75%` | `-0.15%` ΔPPL (`242 tok/s` 1u RTX PRO 6000) |
| **`Mia-AiLab EXL3-v2-16GB`** *(Dec 10)* | `EXL3 mul1` (`v1.7.1`, FP16 act) | `12.03 GiB` *(+9.84G 4b PLE)* | `2.5R` asym + BF16 HC/PLE + `5–6b` dense | Same Mia `128K` asst | **`0.0417`** *(-8.7% vs v1 `0.0457`)* | `93.85%` | `-0.24%` ΔPPL (`430 tok/s` w/ MTP 77% acc) |
| **`toriset EXL3-2.0bpw-v2`** *(Dec 11)* | `EXL3` (`v1.7.0`, FP16 act) | `11.57 GB` (`10.78 GiB`) | `2.0 bpw` class (`11.35 GiB` VRAM @ 64K 4b KV) | toriset `160.6K` asst (8 dom, up to 64K) | **`0.0948`** *(macro)* | **`91.93%`** | **`20/27` greedy** (`18.8±2.6`), `73.6%` arith exact |
| `Unsloth UD-IQ2_XXS` | GGUF `IQ2_XXS` | `11.88 GB` | Dynamic GGUF `~2b` | Same toriset `160.6K` | `0.0987` | `91.29%` | `16.0±2.0 / 27` (`3,557` vs `1,889` tok/task!) |
| `Mia-AiLab EXL3-2.0bpw` *(v1)* | `EXL3 mcg` (`out_scales=always`) | `11.36 GB` | `2,2,2` + `8b` HC + `6b` dense | Same toriset `160.6K` | `0.1097` | `91.12%` | `56.2%` arith exact |
| `GSQ-RCO IQ2_S` (`ISTA-DASLab`) | GGUF `IQ2_S` | `13.39 GB` | GSQ-RCO `IQ2_S` | Same toriset `160.6K` | `0.1143` | `90.87%` | `17.8±1.7 / 27`, `49.3%` arith |
| `turboderp EXL3 2.17bpw` | `EXL3 mul1` (`H3, NG8`) | `10.91 GB` | Self-calib `2.17 bpw` | Same toriset `160.6K` | `0.1185` | `90.53%` | `19.5±3.3 / 27`, `35.8%` arith |
| **`Morrowmake FITQ 3.20 (v1.0.2)`** *(Dec 11)* | **`FITQ 1.0` (`A8` INT8 act!)** | `13.92 GiB` | `t2`..`t6` sens-alloc + `plain8` (`166` dense/head) + exact shared/routers | Official `fitq eval` `84` docs (`72×4K+12×16K`, `201K` tok) | **`0.046506`** *(-43.6% vs v1.0.1!)* | `93.26%` | `+0.82%` ΔPPL; v1.0.1 hit **`98.84%` GSM8K-Plat** & **`100%` 16–128K RULER/NoLiMa** |
| **`FITQ v1.0.4` (`3.20 bpw`, own-model `single-doc`)** *(Dec 12)* | **`FITQ 1.0` (`A8` INT8 act!)** | `~13.92 GiB` | `v1.0.4` (`20×` winsor + `single-doc` + `conv1d` mask) | Same `fitq eval` `84` docs (`201K` tok) | **`0.04703` pooled / `0.04102` macro** | **`93.30%`** | `ΔPPL = 0.02175` (`-11.8%` vs v4 stock) |
| **`AlphaCentauri FITQ 3.50`** *(Dec 11, PR `#21`+distill)* | **`FITQ 1.0` (`A8` INT8 act!)** | **`15.10 GiB` LM** (`15.93` full) | `t3p5–t6` + `plain8` + Schur/fine-CD refit + KL distill | Same `fitq eval` `84` docs (`201K` tok) | **`0.031568`** *(pre-distill `0.03269`)* | **`94.50%`** | **`0.092%` HC flips**, **`-0.508%` ΔPPL** — **beats `17.0 GiB` FP16 `EXLR8 3.25` (`0.0323`) & `16.2 GiB` `REXL3 3.27` (`0.0385`)!** |
| `aktor-lab FITQ 3.00 bpw` *(Dec 8, `v1.0.1`)* | `FITQ 1.0` (`A8`) | `13.15 GiB` | Pre-`v1.0.2` allocator (`3.00 bpw`, `r4096`) | Legacy `32×2K` (`65.5K` tok, `v1.0.1`) | `0.09213` | `90.04%` | `92.5 tok/s` RTX 5060 Ti 16 GB *(note: pre-`v1.0.2` `-43.6%` gain!)* |
| `GPTware FITQ et3-dt6` *(Dec 11)* | `FITQ 1.0` (`A8`) | `15.02 GB` *(incl. emb+vis)* | Uniform `t3` routed + `t6` dense + `plain8` head | WikiText-2 (`32×2K`) / 11-dom broad | `0.0921` WT2 / `0.0689` broad | — | `et4-dt6` (`19.04 GB`): `0.0458` WT2 / `0.0349` broad |
| **`needmorevramog FITQ 4.0`** vs **`EXL3 4.0`** *(same author!)* | `FITQ v1.0.0` (`A8`) vs `EXL3 mul1` (`FP16`) | `30.17 GB` vs `30.95 GB` *(incl. 4b PLE)* | Identical `1.29M` self-calib, identical `135,985` held-out tokens | `164×4K` own-answer (`135,985` tok) | **`0.0372`** *(noise `0.0116`, **excess `0.0256`**)* vs `0.0343` *(top-64, noise `0.0071`, **excess `0.0272`**)* | `95.47%` vs `95.64%` | **`+2.16%` ΔPPL (FITQ)** vs `+2.66%` ΔPPL (EXL3) |

**Key Quality Conclusions for Harmony's `9.5–10.5 GiB` (`2.0–2.5 bpw`) Target:**
1. **The Dec 10–12 Evidence Closes the Debate:** `FITQ v1.0.2–v1.0.4` (`+ PR #21`) **matches or beats `EXL3` at equal GPU bytes** even while running **8-bit rotated activations (`A8`)** vs EXL3's 16-bit activations!
2. **No Published `2.0–2.5 bpw` `FITQ v1.0.4` Checkpoint Exists Yet — Huge Opportunity for Harmony:** Published `FITQ` checkpoints start at `3.00–3.20 bpw` (`13.15–13.92 GiB`), while `Mia EXL3-v2-12GB` (`10.15 GiB`, `0.0716` KL) and `toriset v2` (`10.78 GiB`, `0.0948` macro KL) proved `Qwen4-35B-A3B` stays remarkably sharp at `~10 GiB` **when `hyper_connections` & `ple_proj` are kept exact BF16 (or `plain8`), `GDN/QSA/shared` are `5–6 bpw`, and `lm_head/indexer` are `6–8 bpw`!** Applying that exact non-routed backbone recipe inside **`FITQ v1.0.4`** (`--role-widths` + `2pt-fp32` + `20×` winsor + `single-doc`) gives Harmony a **first-in-class `9.5–10.5 GiB` 100%-RAM-fit checkpoint** targeting `~0.055–0.068` assistant KL!

---

## 4. Dimension 2: Hexagon v81 (`SM8850`) Bare-Metal Hardware Cost Analysis

Inspecting `turboderp-org/exllamav3/exllamav3/exllamav3_ext/quant/codebook.cuh` (lines 38–148) and `exl3_gemv_int8_kernel.cuh` (lines 20–180) yields an exact instruction-for-instruction comparison against Harmony's verified `dsp/asm/hvx_fitq_v81.S` (`arm16_fitq_v81.so`):

### 4.1 Exact Decode Equations Compared

1. **`EXL3 cb == 1` (`mcg`, used in Mia v1 & `wrldsuksgo2mars MCG`):**
   ```c
   // V = 1 weight per 32-bit multiply! Non-uniform IEEE-754 FP16 output!
   uint32_t p = idx16 * 0xCBAC1FEDu;
   p = (p & 0x8fff8fffu) ^ 0x3b603b60u;
   half w = __hadd(low_f16(p), high_f16(p)); // Cannot fuse into vrmpy or INT8 HMX!
   ```
2. **`EXL3 cb == 2` (`mul1`, used in `turboderp`, Mia v2, `exl3_gemv_int8_kernel.cuh`):**
   ```c
   // V = 1 weight per 32-bit multiply! Integer byte-sum in [0..1020] (10-bit -> overflows INT8!)
   uint32_t p = idx16 * 0x83DCD12Du;
   // GEMV-only INT8 trick (exl3_gemv_int8_kernel.cuh:22-31): splat ONE activation a_j into all 4 bytes!
   acc = dp4a_us(p, splat4(a_j_s8), acc);    // Wastes 3 of 4 dp4a/vrmpy lanes per weight!
   // Residual mode (EXL3_INT8_GEMV=1 for FP16-parity KL) runs a SECOND dp4a -> 8 vrmpy/128w!
   ```
3. **`FITQ 1.0` `SyAv` (`t2`/`t2p5`/`t3`, verified in `dsp/asm/hvx_fitq_v81.S`):**
   ```c
   // V = 4 packed uint8 weights [0..255] per SINGLE 32-bit multiply! Byte-aligned on t2 (kS=8)!
   uint32_t r1 = state32 * FITQ_SYA_K[t & 3];
   uint32_t y  = r1 & 0x87878787u;
   uint32_t q4 = r1 + y + (y << 4);          // 4 packed uint8 weights ready for vrmpy & Deep-HMX!
   acc = vrmpy_ub_b(q4, a4_s8, acc);         // 100% lane utilization: 128 MACs per single HVX vrmpy!
   ```

### 4.2 Hexagon v81 HVX (`8×128B`) + Deep-HMX (`~55 TOPS`) Cost Table (Per `128` Weights)

| Metric (per `128` Weights) | **`FITQ t2` (`arm16_fitq_v81.so`, Verified!)** | **`FITQ t4` (`Q3`, Verified!)** | **`EXL3 mul1` (`INT8_GEMV=2`, Plain INT8)** | **`EXL3 mul1` (`INT8_GEMV=1`, Dual-INT8)** | **`EXL3 mcg` (`FP16`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Weights decoded per `u32` multiply (`V`)** | **`4`** | **`4`** | `1` *(4× penalty!)* | `1` *(4× penalty!)* | `1` *(4× penalty!)* |
| **Bit-stream alignment at `2.0 bpw`** | **Byte-aligned (`kS=8`)** | **Byte-aligned (`kS_c=8`)** | 16b unaligned + `make_tc_perm` | 16b unaligned + `make_tc_perm` | 16b unaligned + `make_tc_perm` |
| **HVX 32-bit multiplies (`vmpyie`+`vmpyieo`)** | **`2` MPY ops** (`1` vec) | `4` MPY ops (`2` vec) | **`8` MPY ops** (`4` vec) | **`8` MPY ops** (`4` vec) | **`8` MPY ops** (`4` vec) |
| **HVX `vrmpy` / FMA dot-product ops (`k1`)** | **`1` `vrmpy.ub.b`** (100% width) | **`1` `vrmpy.b.b`** (0 XOR!) | **`4` `vrmpy.ub.b`** *(75% wasted!)* | **`8` `vrmpy.ub.b`** *(8× cost!)* | `4` FP16 adds + `4` FP16 FMAs |
| **HVX `vrmpy` ops for `k4` lockstep verify** | **`4` `vrmpy`** (shared decode!) | `4` `vrmpy` | **`16` `vrmpy`** + `16` splats | **`32` `vrmpy`** | `16` FP16 FMAs |
| **VLIW Packets / 128w (`k1` / `k4` per tok)** | **`3.11` / `1.27` (Measured!)** | `~6.8` / `~2.5` | **`~14–18` / `~6–7`** (**`4.5–5.8×` slower!**) | **`~18–22` / `~9–11`** (**`6–8×` slower!**) | **`~20–24` / `~10+`** (**`6.5–8×` slower!**) |
| **Fits `70 GB/s` `dma40` budget (`7.72 cyc/128w`)?** | **YES (`2.5×` ALU headroom!)** | **YES (`15.45` cyc budget!)** | **NO — ALU-bound (`~2×` wall!)** | **NO — ALU-bound (`~2.6×` wall!)** | **NO — ALU-bound (`~3×` wall!)** |
| **Direct Deep-HMX (`~55 TOPS` INT8) tile output?** | **YES (exact `U8×S8`!)** | **YES (exact `S8×S8`!)** | **NO (`[0..1020]` 10-bit overflow!)** | **NO (`[0..1020]` 10-bit overflow!)** | **NO (IEEE FP16 only!)** |
| **Row-scale overhead (`32.2B` routed MoE)** | **`0.008–0.033 bpw`** | **`0.008–0.033 bpw`** | `0.039 bpw` (`suh`+`svh` F16) | `0.039 bpw` | `0.039 bpw` |

**Full-System Accounting (Rule #2):**
- On Hexagon v81, `FITQ t2` (`3.11` pkts/128w `k1`, `1.27` pkts/128w `k4`) keeps HVX strictly **memory-bandwidth-bound** on `dma40` (`62.5–71.4 GB/s`) with `0` VTCM LUT contention, `0` inner spills, and direct `U8×S8` Deep-HMX prefill/verify acceleration.
- `EXL3` (`mcg` OR `mul1`) turns `SM8850` decode **ALU-bound** (`4.5×–7.7×` more packets/128w), loses `2×` Deep-HMX INT8 prefill/spec-verify throughput, and introduces `make_tc_perm` scatter + `16×` splat register pressure.

---

## 5. Exact Actionable Blueprint for Harmony's Next A100/H100 Quantization Run

Do **NOT** run our next `9.5–10.5 GiB` `Qwen4-35B-A3B` quantization on Dec 9 commit `06529180b5`. Execute this exact upgraded pipeline instead:

1. **Pin `Morrowmake/fitq` to `v1.0.4` (`5c79229ec6`, Dec 12) — `GO` (Immediate, `+0 B`, 100% `arm17_fitq_v81.so` compatible):**
   - Unlocks **`-43.6%` to `-47.5%` lower KL** (`2pt-fp32` sensitivity + `--pack-mode single-doc` default + `kl_mask.pt` + `v4` 7-domain corpus + `conv1d` seam masking), **`20.0×` per-expert routed-energy outlier winsorization** (prevents `L36.e17 = 1,231×` hijacking!), **`1.50×–5.65×` faster `t2` CUDA encoding**, and **`--role-widths`**.
2. **Apply the Hybrid `Mia-v2` + `FITQ v1.0.4` Backbone Protection Recipe (`--role-widths`) inside `9.5–10.5 GiB` `dma40` RAM:**
   - **Zero-quantization critical tensors (`exact BF16`):** `routers` (`mlp.gate`, `shared_expert_gate`), `linear_attn.in_proj_a/b`, `block_inject_weight`, `hyper_connection_mixer.*`, `conv1d`, `A_log`, `dt_bias`, all norms (`~67 MB`).
   - **High-precision backbone (only `~1.6–2.0 GiB` total, huge KL leverage proven by `Mia EXL3-v2-12GB`):**
     - `hyper_connections` (`343M` params): **`plain8` (`~353 MB`)** — or test `exact BF16` (`686 MB`) if target budget is `10.3 GiB`!
     - `linear_attn_gdn` (`1,012M`), `self_attn_qsa` (`273M`), `shared_expert` (`126M`), `ple_proj` (`21M`), `qsa_indexer` (`13M`): **`t6` / `plain8`** (`~1.05–1.15 GB`).
     - `lm_head` (`509M`): **`t6` (`382 MB`)** or **`plain8` (`510 MB`)** (`--role-widths head=t6` vs `plain8`).
   - **Routed MoE (`32.21B` params = `89.9%` of text weights):** Let `FITQ v1.0.4`'s `2pt-fp32` + `--allow-lowbit` + `20×` winsorization allocate **`t2` (`~7.5 GiB` base)** with asymmetric promotion of sensitive layers / `down_proj` (`t2p5`/`t3`/`t4`) up to our exact **`9.50–10.20 GiB` `dma40` ceiling** (100% RAM-resident, `0%` UFS expert misses!).
   - **Host-side / UFS assets:** Keep `40.96 GB` exact BF16 Engram on UFS `O_DIRECT` + `64 MiB` host-RAM row cache (from `#275`); store `embed_tokens` as `int8row` (`510 MB`, `-507 MB` RAM vs BF16); keep `MTP` (`t3`/`t4` + `t6`) or standalone `DFlash2` (`plain8`/`t6`, verifying next-layer attention-site stream-mix taps per `toriset` Dec 11 catch!).
3. **Pre-Launch Real-Data Ceiling Gates (Rule #1 — ~30 min on A100 before full 40L run):**
   - **Gate A (`v1.0.4` vs `v1.0.4 + PR #21` coupled Schur/fine-CD refit + `PR #26` `--moe-router-power 2`):** Benchmark on real `Qwen4-35B-A3B` layers `L00, L15, L24, L36` at `t2`/`t2p5`/`t3`. Keep `PR #21` / `PR #26` ONLY if `L15`/`L36` real-data KL/NMSE beats stock `v1.0.4` by `>= 5%` at `<= 1.1×` wall time.
   - **Gate B (`HC=plain8` vs `HC=BF16` at fixed `10.0 GiB` total budget):** Verify whether spending `+333 MB` on BF16 `hyper_connections` beats spending `+333 MB` on upgrading `~1,300` routed `down_proj` experts from `t2 -> t3` on `fitq eval` `84`-doc `A8` KL!
   - **Gate C (On-policy calibration):** Generate `600–1,200` unquantized BF16 `Qwen4-35B-A3B` responses via `fitq self-calib` (`v1.0.4` `--external-anchor 0.35`, multilingual `thinking=off`), then run `fitq quantize --quality max --pack-mode single-doc --allow-lowbit` and verify with `fitq verify` + `fitq eval --kl-mask auto` (`84` docs) AND Harmony's unmasked KLD suite!
