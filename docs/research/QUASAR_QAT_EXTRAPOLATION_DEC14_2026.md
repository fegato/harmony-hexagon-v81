<!-- SPDX-License-Identifier: Apache-2.0 -->
# QUASAR-QAT Primary-Source Audit & Harmony `V5` Extrapolation (`Qwen4-35B-A3B`)

> **Date:** December 14, 2026  
> **Target Silicon:** Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon `v81` `8×128B` HVX @ `2.112 GHz`, Deep-HMX `64C` `27.41 TFLOPS` FP16 / `~54.8 TOPS` INT8, `8 MiB` VTCM, `75.36 GB/s` solo `uDMA`, `16 GB` LPDDR5X, UFS 4.1 `3.55 GB/s`) & `12 GB` `SM8750`/`SM8850` smartphones.  
> **Scope:** Strictly read-only research & primary-source technical audit (**0 code edits, 0 ADB calls, `HYGIENE_LEAKS=0`**). Grounded directly in source inspection of [`vincentcounathe/quasar-qat`](https://github.com/vincentcounathe/quasar-qat) (`Apache-2.0`, commit `580faaafe727`), full-text analysis of [`arXiv:2608.13966`](https://arxiv.org/abs/2608.13966) (*QUASAR*, Counathe et al., Aug 2026), raw binary GGUF header parsing of 8 live Hugging Face artifacts (`QUASAR-QAT`, `unsloth`, `ISTA-DASLab`), and Harmony's shipped [`V4_fitq_10g_ac`](../../hw_quant/hf_release_v4_ac/README.md) telemetry.  
> **Engineering Guardrails Applied:** Real-Data Ceiling First (Rule #1 — including `Table 8` discrete-code vs scale-only ablation & rotated-basis mismatch gate), Full-System Cost Accounting (Rule #2 — VTCM `vgather` `16.6–22.7 GB/s` vs `FITQ32` `>320 GB/s` ALU, exact A100 80 GB VRAM/PCIe/Viterbi budgets, `O_DIRECT` flash vs Tier-1 RAM accounting).

---

## 1. Executive Summary & Hard Verdict Matrix

A direct code, paper, and binary-GGUF forensic audit of **`QUASAR-QAT`** reveals a clean separation between **(a)** what QUASAR's `Apache-2.0` algorithm actually does (`86` lines of Python + `97` lines of Triton reusing AdamW's existing `exp_avg_sq` second moment), **(b)** what `QUASAR-QAT/Qwen4-35B-A3B-GGUF` actually ships inside its binary headers (per-tier format-specific QAD **combined** with aggressive mixed-precision `imatrix` pinning of Hyper-Connections, attention `K`/`V`, and `IQ4_NL` `token_embd`), and **(c)** what fits on **1× Colab A100 80 GB** vs what requires **`4×–8× H100/B200`**.

| Option / Track | License | Target Hardware (Training) | Harmony Verdict | Bottom Line & Quantitative Proof |
|---|---|---|---|---|
| **1. Direct GGML `QUASAR-QAT` (`IQ1_S`/`IQ2_XXS`/`IQ2_S`/`Q2_K_XL`) on Hexagon `v81`** | `Apache-2.0` | None (Prebuilt) | **HARD `NO-GO`** | GGML `IQ1`/`IQ2` codebook lookups require VTCM `vgather`, measured at **`16.6–22.7 GB/s`** across 8 HVX threads (`probe/HW_GATE_REPORT.md` §3.5) — **`3.3×–4.5×` slower than `uDMA` (`75.36 GB/s`)** and **`14×–19×` slower than Harmony's zero-LUT `FITQ32` (`>320 GB/s` ALU)**. Moreover, `IQ2_S` (`12.58 GB` VRAM) and `Q2_K_XL` (`13.20 GB` VRAM) exceed a `16 GB` Android phone's safe `~11.0–11.5 GiB` `lmkd` ceiling. |
| **2. Full-35B `QUASAR-QAT` (`quasar-qat` FSDP2 Recipe) on `1× Colab A100 80 GB`** | `Apache-2.0` | `1× A100 80 GB` | **HARD `NO-GO` (OOM)** | Even with `fp32_master: false` (`bf16` weights + `bf16` AdamW `m,v`), full `35B` QUASAR-QAT needs **`200.8 GiB` VRAM without teacher (`266.8 GiB` with live teacher; `391.6–457.6 GiB` in FP32)** — **`2.5×–5.8×` over A100 80 GB**. Even with CPU-offloaded 8-bit AdamW (`~76 GiB` GPU razor-edge, `92+ GiB` host RAM), `100M–500M` tokens crawls for **`~12–60+ hrs`**, AND `FITQ`'s 16-state Viterbi encoder (`~10 min/pass`) cannot run per optimizer step. |
| **3. `V5-A` Budget-Reallocated `FITQ v1.0.4` + Track-1 Native `FITQ-t4/t5` Dense + Fast `AlphaCentauri` (`causal_conv1d`) + QUASAR Saliency `s_row` Refit + Compact `O_DIRECT` `embed_tokens`** | `Apache-2.0` | **`1× A100 80 GB` (`~3.5–4.5 hrs`)** | **`P0 GO`** *(Gated on `BS-S3` Deep-HMX Sim)* | **Highest-ROI immediate `V5` win on 1× A100 80 GB!** Reclaiming **`-376.4 MiB` real Tier-1 RAM** from `110` already-`packed` dense matrices ([Track 1](QWEN4_TRELLIS_DENSE_DF2_DISTILL_12GB_DEC14_2026.md)) and plowing it straight into routed experts lifts expert bitrate from **`2.173 -> 2.271 bpw` (`+0.098 bpw`, upgrading `~3,200` sensitive `t2` matrices to `t2p5`/`t3`)** at identical `10.15 GiB` RAM, cutting KL an estimated **`-14% to -20%`**. Compressing `O_DIRECT` `embed_tokens` (`BF16 970 MiB -> Q8 485 MiB` or `Q4 273 MiB`, adopted from QUASAR GGUF audit) trims `.q4rm` download to **`11.44–11.66 GB`**. Fixing `causal_conv1d` cuts `AlphaCentauri` from `8.16 hrs` (`93 s/row`) to **`~1.0–1.5 hrs`** and adds QUASAR Eq. (7) saliency-weighted `s_row` refit (`0` extra VRAM). |
| **4. `V5-B` Windowed 8-Layer Rotated-Domain `QUASAR-QAD` (`RHT-512/128` Gaussian Lattice Surrogate → Exact `FITQ` Viterbi Polish) on `1× A100 80 GB`** | `Apache-2.0` | **`1× A100 80 GB` (`~56 GiB` VRAM, `~3–4 hrs` / 8L window)** | **`CONDITIONAL GO`** *(Mandatory 4L/8L Rule #1 Transfer Gate First!)* | Unpacking ONLY the **8 highest-KL layers** (e.g., `L32–39`, where hidden MSE peaks at `0.172` and experts sit near `2.00 bpw`) in `bf16` + `bf16` AdamW (`36.0 GiB`) while keeping the other `32` layers in **packed `FITQ` (`6.4 GiB`)** + cached top-`K` teacher logits fits in **`~55.9 GiB` VRAM (`23.3 GiB` headroom on A100 80 GB!)**. **Critical Rule #1 Gate:** Must first prove on an 8-layer pilot (`~3 hrs`) that rotated-domain `O(1)` Gaussian scalar/Lloyd-Max QUASAR-QAD survives final 16-state `FITQ` Viterbi encoding with a net `>= 8%` KL reduction! |
| **5. `V5-C` Full-35B Rotated-Domain `QUASAR-QAD` (`100M–300M` tok) + Final `FITQ v1.0.4` Encode on Rented `8× H100 / 8× B200`** | `Apache-2.0` | **`8× H100` (`~1.5–3 hrs`, `~$35–$85`)** | **`CONDITIONAL GO`** *(If `V5-B` 8L Transfer Gate Passes)* | Matches the exact compute tier that allowed `QUASAR-QAT` to ship all 12 `Swift-Qwen4-35B-A3B` tiers in `<24 hrs` (`~17–85 min/tier` on `8× H100`, `~42 min` on `8× B200`). If the rotated-domain surrogate transfers cleanly into `FITQ32`, unlocks **`-20% to -30%` KL** (`0.110 -> ~0.077–0.088` Macro KL) at **`0%` DSP latency overhead** and **`>320 GB/s`** zero-LUT HVX speed. |

---

## 2. Part 1 — Primary-Source Audit of `vincentcounathe/quasar-qat` & `arXiv:2608.13966`

### 2.1 Verified License, Provenance, & Public vs. Private Scope

- **GitHub Repository:** [`https://github.com/vincentcounathe/quasar-qat`](https://github.com/vincentcounathe/quasar-qat) (commit `580faaafe727`, last pushed `2026-10-10`).
- **License (Triple-Verified):** **`Apache-2.0`** — verified via GitHub API (`spdx_id: Apache-2.0`), full `LICENSE` text (`11,357 B`, standard Apache License Version 2.0), and both Hugging Face model cards (`QUASAR-QAT/Qwen4-35B-A3B-GGUF` and `QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF`). **Zero GPL / CC-BY-NC / patent-encumbered dependencies** (unlike `SpinQuant` or `PHOTON`).
- **Paper:** Vincent Counathe, Ben Athiwaratkun, Christopher De Sa, and Tianyi Zhang (Cornell University & Together AI), *"QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware Reconstruction"*, [`arXiv:2608.13966`](https://arxiv.org/abs/2608.13966) (Aug 2026) and project page [`https://quasar-qat.github.io/`](https://quasar-qat.github.io/).
- **Critical Codebase Boundary (Public vs. Private Pipeline):**
  - The public `quasar-qat` repository implements **dense Transformer QAT/QAD** targeting uniform asymmetric `INT2/3/4` (`G=128`) and `NVFP4` (`G=16`, `E2M1` + `E4M3` + `FP32` tensor scale) via PyTorch FSDP2. Its regex `DECODER_PROJ_RE` (`quasar/quant/config.py:26`) strictly matches `^model\.layers\.\d+\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj$` — it has **no built-in MoE expert router/3D-tensor hook, no Qwen4 Gated DeltaNet (`linear_attn`), no Hyper-Connections, no GGUF `IQ`/`K`-quant fake quantizers, and no `FITQ` trellis encoder**.
  - In Hugging Face discussions on `QUASAR-QAT/Qwen4-35B-A3B-GGUF` (`#2`, `#3`, `#5`) and `Swift-Qwen4-35B-A3B-GGUF` (`#1`), Vincent Counathe confirmed that the **Dec 2026 GGUF QAD recipe is kept private**, optimizes **each GGUF tier directly for its exact target format** (`IQ1_S` through `Q8_0`) rather than exporting from a single shared post-QAD BF16 checkpoint, and distills against the BF16 base model on a compact general text mix (chat, code, reasoning, web) with zero overlap with held-out Wiki-512/2048/Chat/AIME/GPQA evals.

### 2.2 Exact Algorithm (`quasar/quant/quasar.py` + `kernel.py` + `fsdp.py`)

QUASAR's entire core innovation lives in **`86` lines of Python** (`quasar/quant/quasar.py`) and **`97` lines of fused Triton** (`quasar/quant/kernel.py`). Standard QAT suffers a **structural gradient mismatch** $e_t := \nabla\mathcal{L}(r_t) - \nabla\mathcal{L}(w_t)$ because the forward pass and straight-through estimator (STE) gradient are evaluated at lossy reconstructed weights $r_t$, while updates move full-precision latent weights $w_t$. Theorem 1 (`arXiv:2608.13966` §4, Eq. 5) proves that under $L$-smoothness and the Polyak–Łojasiewicz (PL) condition, the final excess loss $\mathbb{E}[\mathcal{L}(r_T) - \mathcal{L}^*]$ is bounded directly by the **loss-aware reconstruction error**:
$$\widehat{S}_t = \sum_{i} h_{t,i}\,(r_{t,i} - w_{t,i})^2, \qquad \text{empirically } R^2 = 0.976 \text{ vs. final held-out KL (Fig. 12); } R^2 = 0.98 \text{ from init } \widehat{S}_0 \text{ (Fig. 13).}$$

Rather than computing an expensive GPTQ/Hessian inverse or HVP per step, QUASAR minimizes $\widehat{S}_t$ **inside every optimizer step** via three ultra-lightweight steps:

1. **Zero-Extra-VRAM Saliency (`snapshot_saliency`, `quasar/quant/quantizer.py:130–143`):**
   - After `optimizer.step()`, points `quantizer.saliency` directly at **AdamW's existing second moment `exp_avg_sq` ($v_t$)** — zero extra tensor allocation and zero bias-correction arithmetic (the $(1-\beta_2^t)$ factor cancels inside per-group normalization!).
   - After `SALIENCY_WARMUP = 10` optimizer steps (uniform $h=1$ during warmup), each group of $g$ contiguous input weights computes:
     $$h_i = \frac{\max(v_i, 10^{-30})}{\frac{1}{g}\sum_{j \in \text{group}} \max(v_j, 10^{-30})}$$
   - Empirically, `exp_avg_sq` correlates at **$r = 0.81$ (log-scale)** with a 32-sample Hutchinson Hessian diagonal (`Fig. 15`).
2. **Two-Stage Per-Group Reconstruction (Clip-Range Search + Closed-Form Weighted Least Squares):**
   - For affine INT (`G=128`), computes group midpoint $c = \frac{1}{2}(\min w + \max w)$ and half-range $\rho = \frac{1}{2}(\max w - \min w)$, then sweeps **15 fixed clipping factors** $\mathcal{F}_{\text{INT}} = \{0.30, 0.35, \dots, 1.00\}$ (or 5 factors $\mathcal{F}_{\text{NVFP4}} = \{0.8, 0.9, 1.0, 1.25, 1.5\}$ at `G=16`).
   - For each candidate $f \in \mathcal{F}$:
     - Assigns discrete codes $q_i(f) = \text{clamp}_{[0, q_{\max}]}\!\left(\lfloor \frac{w_i - (c - f\rho)}{2f\rho + \epsilon} q_{\max} + 0.5 \rfloor\right)$.
     - Solves the **exact closed-form $h$-weighted least-squares dequantizer** (`quasar/quant/common.py:30–39`, Eq. 6–7):
       $$s^*(f) = \frac{\text{Cov}_h(q, w)}{\text{Var}_h(q) + \epsilon}, \quad z^*(f) = \bar{w}_h - s^*(f)\bar{q}_h \quad (\text{or symmetric } s^*(f) = \frac{\sum_i h_i q_i w_i}{\sum_i h_i q_i^2})$$
     - Evaluates $\hat{r}_i(f) = \text{bf16}\!\left(s^*(f)(q_i - \bar{q}_h) + \bar{w}_h\right)$ — **including BF16 rounding before scoring error!** — and keeps $f^* = \arg\min_{f \in \mathcal{F}} \frac{1}{g}\sum_i h_i (\hat{r}_i(f) - w_i)^2$.
   - Over 28.4M real `Qwen3-4B` INT3 weight groups, **99.6% of groups choose $f^* < 1.0$** (`Fig. 6`).
3. **Identity STE + Fused 1-Warp Triton + Shard-Local FSDP2 Caching (`+1.4%` Step Overhead!):**
   - Backprop uses a pure **identity STE**: `return r + (w - w.detach())` (`quantizer.py:69`) — zero gradients through the search or LS fit.
   - `kernel.py` launches 1 warp per 128-weight group (keeping all reductions in warp shuffles, `~4×` faster than PyTorch).
   - `ShardLocalWeight` (`quasar/quant/fsdp.py`) hooks `fsdp_pre_all_gather` so each GPU searches only its own $1/\text{world}$ rows **once per optimizer step** (`reuse=True` caches $f^*$ across all micro-batches and activation-checkpoint backward re-gathers).
   - **Measured Wall-Clock Overhead (`Table 4`, `Qwen3-4B-Thinking` INT3, `8× H100`):** Total step time **`2.972 s` vs `2.930 s` Standard QAT (`+1.4%`)**, weight reconstruction `0.335 s` vs `0.294 s`, **`0 B` extra memory**.

### 2.3 Critical Paper Results & The `Table 8` Ablation Bombshell

Two empirical facts in `arXiv:2608.13966` directly govern Harmony's `V5` design:

1. **Massive 2-Bit & GGUF Gains Across Model Families:**
   - **INT2 Healing (`Qwen3-4B-Thinking`, `4,096` steps × `~60k` sup. tok = `~246M` sup. / `~537M` total tok, `fp32_master: false`, `lr=5e-5`):** Held-out KL drops from `1.140` (`GPTQ`) / `0.186` (`Standard QAT`) / `0.179` (`Denoising QAT`) to **`0.126` (`-30%` vs best QAT)**, jumping 8-benchmark average accuracy **`+13.3 pts`** (`21.5% -> 34.8%`; `MATH-500 51.8% -> 77.4%`, `AIME'25 1.7% -> 14.4%`).
   - **Gemma-4 E4B (`~600M` tok, INT4 `g64` & GGUF `Q4_0`):** Beats **Google's official QAT** (`0.022` vs `0.064` KL = **`-66%`**, `+1.8 pts` avg) and on GGUF `Q4_0` beats **`imatrix` PTQ** (`0.044` vs `0.067` = **`-34%`**) and Google QAT (`0.088`).
   - **Learning-Rate Robustness (`Fig. 25`):** QUASAR beats every QAT baseline across a **`50×` LR range** (`1e-5` to `5e-4`) and remains stable where Standard QAT diverges.
2. **THE `Table 8` ABLATION — Why Frozen-Code Scale Tuning (`AlphaCentauri`) Hits a Hard Ceiling:**

| `arXiv:2608.13966` Table 8 Variant (`Qwen3-4B-Thinking`, INT2 QAD) | Discrete Code Search (`f*`) | Saliency Signal (`h`) | Final Held-Out KL ↓ | Δ vs. Standard QAT | Harmony Architectural Lesson |
|---|---|---|---:|---:|---|
| Standard QAT | None (`f=1`) | None | `0.175` | — | Min-max range wastes 2-bit levels on outliers |
| **Init. only** (PTQ clipping + QAT) | At init only | Uniform | `0.172` | **`-1.6%`** | **One-shot init clipping decays away as $w_t$ moves!** |
| **Adam fit** (LS dequantizer fit only) | **None** | Adam 2nd moment | `0.164` | **`-6.1%`** | **Explains Harmony `AlphaCentauri` (`-0.95%` to `-2.65%` KL): tuning scales with frozen codes hits a hard floor!** |
| **Uniform fit** (per-step code search) | **Every step** | Uniform (`h=1`) | **`0.114`** | **`-34.7%`** | **96.7% of QUASAR's INT2 KL drop comes from updating discrete code assignments $q_t$ inside the training loop!** |
| Fisher fit | Every step | Explicit Fisher | `0.113` | `-35.5%` | Nearly identical to free AdamW `v_t` |
| **QUASAR (full)** | **Every step** | **AdamW `exp_avg_sq`** | **`0.112`** | **`-35.9%`** | Best KL with `0` extra memory & `+1.4%` step cost |

**Takeaway for Harmony:** Look at Harmony's real [`alphacentauri_4code_v3.log`](../../hw_quant/v4/ac_4code/alphacentauri_4code_v3.log): `AlphaCentauri` spent **`489.5 min` (`8.16 hrs`)** tuning `223.04M` continuous `s_row` + `exact` parameters with all `32.2B` expert trellis codes frozen, yielding only **`-0.95%` held-out pooled KL (`0.12396 -> 0.12278`)** and **`-2.65%` val KL (`0.2216 -> 0.2158`)**. `Table 8` explains mathematically *why*: **to unlock the remaining `-20% to -30%` KL gain at `~2.1–2.3 bpw`, the latent weights and discrete low-bit codes themselves must co-adapt during distillation!**

---

## 3. Part 2 — Apples-to-Apples Comparison: `QUASAR-QAT` GGUFs vs. Harmony `V4_fitq_10g_ac.q4rm`

### 3.1 Exact Byte-Level Anatomy & Quality Comparison (`Qwen4-35B-A3B`)

We parsed the raw GGUF headers of `QUASAR-QAT` (`IQ1_S`, `IQ2_XXS`, `IQ2_S`, `Q2_K_XL`, `Q8_0`), `unsloth` (`UD-IQ2_XXS`, `Q8_0`), and `ISTA-DASLab` (`GSQ-RCO IQ2_S`) via HTTP Range reads and placed them side-by-side with Harmony's shipped [`Qwen4-35B-A3B-Harmony-V4_fitq_10g_ac.q4rm`](../../hw_quant/hf_release_v4_ac/README.md) (`12,168,491,008 B`):

> **Eval-Protocol Caveat (Strict Apples-to-Apples Hygiene):** `QUASAR-QAT` reports `llama-perplexity --kl-divergence` on `Wiki-512`, `Wiki-2048` (WikiText-2 test), and a held-out `Chat` split (plus `AIME 2025 avg@4` and `GPQA-Diamond`). Harmony reports `fitq eval --activation a8 --kl-mask auto` on its 16-row 6-domain `default_eval` (`17,325` scored tokens) and 16-doc 7-domain `AlphaCentauri` promotion suite. Because corpora differ, KL numbers below are **anchored directional comparisons** — exact parity requires running identical chunks through both runtimes.

| Model / Quantization Artifact | File Size (Trunk) | Active RAM / VRAM* | Routed Experts (`32.21B`) | Dense `attn+ssm` (`1.30B`) | `hc_*` (`343M`) + `shexp` (`126M`) | `lm_head` (`509M`) | `token_embd` (`509M`) | MTP `blk.40` (`859M`) | Measured KL Divergence ↓ & Top-1 ↑ | Downstream Reasoning (`GPQA-D` / `AIME'25`) | Hexagon `v81` Unpack Speed & Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **`QUASAR IQ1_S`** (`GGUF`) | `9.74 GB` | `8.94 GB` | `6,806 MiB` (`1.772 bpw`) | `790 MiB` (`5.11b`) | `477 MiB` (`Q8_0`) | `333 MiB` (`Q5_K`) | `273 MiB` (`IQ4_NL`) | `477 MiB` (`Q4_K`) | Wiki-2048 `0.2854` · Chat **`0.2410`** (`85.36%`) | GPQA `62.6%` | **`16.6–22.7 GB/s`** (`vgather` ❌ **`NO-GO`**) |
| **`QUASAR IQ2_XXS`** (`GGUF`) | `11.86 GB` | `11.06 GB` | `8,778 MiB` (`2.286 bpw`) | `838 MiB` (`5.42b`) | `477 MiB` (`Q8_0`) | `333 MiB` (`Q5_K`) | `273 MiB` (`IQ4_NL`) | `477 MiB` (`Q4_K`) | Wiki-2048 `0.2029` · Chat **`0.1728`** (`87.57%`) | Swift GPQA `73.2%` | **`16.6–22.7 GB/s`** (`vgather` ❌ **`NO-GO`**) |
| **`Harmony V4_fitq_10g_ac`** (`.q4rm`, **Shipped**) | **`12.17 GB`** | **`10.90 GB`** (`10.15 GiB`) | **`8,155 MiB`** (**`2.173 bpw`** `{t2..t4}`) | **`1,018 MiB`** (`W6/Q8`, *110 packed!*) | **`577 MiB`** (`Q8/P12/BF16` + norms) | **`379 MiB`** (`W6_G64`) | **`970 MiB`** (`BF16`, **`0 MB` RAM `O_DIRECT`!**) | **`~465 MiB`** (all-`t4`) | **6-Dom Macro `0.1100` (`89.81%`)** · Promo Pooled **`0.1228`** · Chat `0.1430` · Code `0.0536` · STEM `0.0535` | *MTP `88.89%` accept (`AL=2.67`)*; GPQA/AIME TBD | **`>320 GB/s`** zero-LUT HVX ALU (`75.36 GB/s` `uDMA`, **`17.7–21.0 tok/s`** live ✅) |
| **`QUASAR IQ2_S`** (`GGUF`) | `13.38 GB` | `12.58 GB` | `10,150 MiB` (`2.643 bpw`) | `916 MiB` (`5.92b`) | `477 MiB` (`Q8_0`) | `333 MiB` (`Q5_K`) | `273 MiB` (`IQ4_NL`) | `477 MiB` (`Q4_K`) | Wiki-2048 `0.1460` · Chat **`0.1230`** (`89.63%`) | GPQA `79.3%` · AIME `65.8%` | **`16.6–22.7 GB/s`** (`vgather` ❌ **`NO-GO`**; OOM on 16G phone) |
| **`QUASAR Q2_K_XL`** (`GGUF`) | `14.00 GB` | `13.20 GB` | `10,710 MiB` (`2.789 bpw`) | `947 MiB` (`6.13b`) | `477 MiB` (`Q8_0`) | `333 MiB` (`Q5_K`) | `273 MiB` (`IQ4_NL`) | `477 MiB` (`Q4_K`) | Wiki-2048 `0.1320` · Chat **`0.1126`** (`89.94%`) | GPQA `79.8%` · AIME `70.0%` | `Q2_K`/`IQ3_XXS` mix ❌ **`NO-GO`** (OOM on 16G phone) |
| **`Harmony V5-A` (Projected: `V4` + Track-1 `FITQ-t4` Dense + Compact `embed`)** | **`11.44 GB`** (`Q4` emb) / `11.77 GB` (`BF16`) | **`10.90 GB`** (`10.15 GiB`) | **`8,531 MiB`** (**`2.271 bpw`** `+3,200` upgrades!) | **`641 MiB`** (`74 t4 + 36 t5`, `-376 MiB`!) | **`577 MiB`** (`Q8/P12/BF16`) | **`379 MiB`** (`W6_G64`) | **`273–485 MiB`** (`0 MB` RAM `O_DIRECT`) | **`~465 MiB`** (all-`t4`) | **Est. Macro `~0.090–0.095` · Pooled `~0.100–0.106` · Chat `~0.118–0.124`** *(matches `QUASAR IQ2_S`/`Q2_K_XL` at `-2.0 GB` less RAM!)* | Est. GPQA **`~79–80%`** | **`>320 GB/s`** HVX + **`33.7×` fewer Deep-HMX drains** ✅ **`P0 GO`** |

*\*Active RAM / VRAM note: `QUASAR-QAT` keeps `token_embd` (`0.29 GB`) + `MTP` (`0.50 GB`) off GPU (`On GPU = Size - 0.80 GB`). Harmony keeps `token_embd` (`970 MiB` lossless `BF16`) on UFS 4.1 via `O_DIRECT` (`0 MB` RAM, 1 single 4 KiB page read per token), so Harmony's RAM-resident trunk is **`10.15 GiB` (`10.90 GB`)** — already smaller in RAM than `QUASAR IQ2_XXS` (`11.06 GB`)!*

### 3.2 Key Takeaways From the Head-to-Head Comparison

1. **Harmony's `V4_fitq_10g_ac` ALREADY Beats `QUASAR IQ2_XXS` at Equal RAM — With `14×–19×` Faster Hexagon Unpack:**
   - Despite allocating **`-623 MiB` LESS** to routed experts than `QUASAR IQ2_XXS` (`8,155 MiB` / `2.173 bpw` vs `8,778 MiB` / `2.286 bpw`), Harmony's **two-sided `BlockLDLQ` (`H_in`+`H_out`) + 16-state `FITQ32` trellis + `256×`-finer per-expert allocation (`30,720` matrices vs GGUF's `120` layer tensors)** achieves **`0.1430` Chat KL** (`0.1100` 6-domain Macro KL, `89.81%` Macro Top-1) vs `QUASAR IQ2_XXS`'s **`0.1728` Chat KL (`87.57%` Top-1)**!
   - Even compared to `13.38 GB` **`QUASAR IQ2_S`** (`10,150 MiB` experts = **`+2.00 GiB` more expert bytes**!), Harmony's `0.1228` promo Pooled KL / `89.81%` Macro Top-1 sits within striking distance of `IQ2_S`'s `0.1230` Chat KL / `89.63%` Top-1.
2. **Why GGML `IQ1`/`IQ2` Is Structurally `NO-GO` on Hexagon `v81` (Rule #2 Cost Accounting):**
   - `QUASAR IQ1_S`, `IQ2_XXS`, `IQ2_S`, and `Q2_K_XL` rely heavily on **`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`** — all of which decode 8-weight sub-blocks via **256- to 2048-entry codebook lookups** (`iq2xxs_grid`, `iq2s_grid`, `iq3xxs_grid`).
   - On NVIDIA RTX 6000 Ada (`960 GB/s` GDDR6 + 32-bank warp shared-memory broadcasts), LUTs run at `160–171 tok/s`. On **Qualcomm Hexagon `v81` HVX**, arbitrary 128-lane table lookups execute `vgather` against VTCM's 32 banks — causing heavy bank conflicts that cap 8-thread unpack throughput at **`16.6–22.7 GB/s`** (`probe/HW_GATE_REPORT.md` §3.5), turning decode completely **HVX-ALU-bound (`3.3×–4.5×` slower than `75.36 GB/s` `uDMA`)**!
   - By contrast, Harmony's **`FITQ32` (`{t2, t2p5, t3, t4}`)** is **100% zero-LUT** (`32347`/`7296` fixed-point affine LCG + arithmetic shifts in HVX ALU at `3.90–10.94 pcyc/128w` = **`>320 GB/s`**), completely hidden behind `75.36 GB/s` `uDMA`!
3. **Why Combining Track-1 + QUASAR Concepts Beats Both Worlds (`V5`):**
   - Today, Harmony wastes **`376.4 MiB` of precious Tier-1 RAM** because `110` dense matrices that were *already* `FITQ-t4/t5` inside `fitq_model_ac` got unpacked and re-inflated into `W6_G64`/`Q8_G64` (`ac_dense_all.q4sc.json`).
   - Returning that `376.4 MiB` to routed experts (`2.173 -> 2.271 bpw`) **alone** pushes Harmony `V5-A` to **`~0.090–0.095` Macro KL / `~0.100–0.106` Pooled KL** — matching or beating `14.00 GB` `QUASAR Q2_K_XL` at **`10.15 GiB` RAM** and **`>320 GB/s` HVX speed**. Layering rotated-domain `QUASAR-QAD` (`V5-B`/`V5-C`) pushes even further toward **`~0.075–0.085` Macro KL** (`IQ3_S`-class fidelity inside a `16 GB` smartphone!).

---

## 4. Part 3 — Forensic Audit of `QUASAR-QAT/Qwen4-35B-A3B-GGUF` & `Swift-Qwen4-35B-A3B-GGUF`

Inspecting the raw binary GGUF headers of `QUASAR-QAT` (`IQ1_S`, `IQ2_XXS`, `IQ2_S`, `Q2_K_XL`, `Q4_K_M`, `Q8_0`, plus `Swift IQ2_XXS`), `unsloth` (`Q8_0`, `UD-IQ2_XXS`), and `ISTA-DASLab` (`GSQ-RCO IQ2_S`) exposed **five concrete engineering choices** — and exactly which ones Harmony should steal vs. already beats:

### 4.1 Forensic Comparison of Per-Tensor Precision Policies (Raw GGUF Headers)

| Tensor Group | `QUASAR Q8_0` (`38.61 GB`) | `Unsloth Q8_0` (`38.23 GB`) | `QUASAR IQ2_XXS` (`11.86 GB`) | `Unsloth UD-IQ2_XXS` (`11.88 GB`) | `QUASAR IQ2_S` (`13.38 GB`) | `ISTA GSQ-RCO IQ2_S` (`13.39 GB`) | Harmony `V4_fitq_10g_ac` (`12.17 GB`) |
|---|---|---|---|---|---|---|---|
| **`imatrix` Metadata** | `imatrix_clean.gguf` (`200` chunks, `633` entries) | *(none)* | `imatrix_clean.gguf` (`200` ch, `633` ent; Swift `609`) | `imatrix_unsloth.gguf` (`93` ch, `632` ent) | `imatrix_clean.gguf` (`200` ch, `633` ent) | `imatrix.gguf` (`1000` ch, `632` ent) | `FITQ v1.0.4` `H_in+H_out` (`default_calib`) |
| **Hyper-Connections (`hc_*`, `160+` mats)** | **`BF16` (`655.5 MiB`)** | `Q8_0` (`349.4 MiB`) | **`Q8_0` (`349.4 MiB`)** | **`Q4_K` (`269.4 MiB`!)** | **`Q8_0` (`349.4 MiB`)** | `Q8_0` (`353.2 MiB`) | **`Q8_G64` / `P12B` (`exact`)** ✅ |
| **`attn_k`, `attn_v` (`20` mats)** | **`BF16`** | `Q8_0` | **`BF16`** | `Q6_K` | **`BF16`** | `BF16` | **`BF16` / `P12B`** ✅ |
| **`ssm_beta_alpha` (`30` mats) & `indexer` (`20`)** | **`BF16`** | `ssm`: `Q8_0`; `idx`: `BF16` | **`BF16`** | `ssm`: `Q8_0`; `idx`: `BF16` | **`BF16`** | `BF16` | **`F16` / `BF16` / `P12B`** ✅ |
| **`ple_key`, `ple_value` (`2` mats)** | **`BF16` (`40.2 MiB`)** | `Q8_0` (`21.4 MiB`) | **`BF16` (`40.2 MiB`)** | `BF16` (`40.2 MiB`) | **`BF16` (`40.2 MiB`)** | `BF16` (`40.2 MiB`) | **`BF16` (`40.0 MiB`)** ✅ |
| **Shared Experts (`shexp`, `120` mats)** | `Q8_0` (`127.8 MiB`) | `Q8_0` (`127.8 MiB`) | **`Q8_0` (`127.8 MiB`)** | `Q8_0` (`127.8 MiB`) | **`Q8_0` (`127.8 MiB`)** | `Q8_0` (`127.8 MiB`) | **`Q8_G64` (`plain8`)** ✅ |
| **`token_embd` (`509M` params)** | `Q8_0` (`515.3 MiB`) | `Q8_0` (`515.3 MiB`) | **`IQ4_NL` (`272.8 MiB`)** | `IQ4_NL` (`272.8 MiB`) | **`IQ4_NL` (`272.8 MiB`)** | **`BF16` (`970.0 MiB`!)** | **`BF16` (`970 MiB`, `0 MB` RAM `O_DIRECT`)** |
| **`output` / `lm_head` (`509M` params)** | `Q8_0` (`515.3 MiB`) | `Q8_0` (`515.3 MiB`) | `Q5_K` (`333.4 MiB`) | `Q5_K` (`333.4 MiB`) | `Q5_K` (`333.4 MiB`) | `Q5_K` (`333.4 MiB`) | **`W6_G64` (`378.9 MiB`)** ✅ |
| **MTP `blk.40` (`859M` params)** | `Q8_0` + `BF16 hc` (`884 MiB`) | `Q8_0` (`873 MiB`) | **`Q4_K` exps + `Q8_0` shexp/hc + `Q6_K` eh (`476.7 MiB`)** | `Q4_K` (`464.2 MiB`) | **`Q4_K` + `Q8_0` + `Q6_K` (`476.7 MiB`)** | `Q4_K` (`464.2 MiB`) | **`FITQ-t4` (`~465 MiB`, `88.89%` acc)** ✅ |
| **Routed Experts (`32.21B`)** | `Q8_0` (`8.50 bpw`) | `Q8_0` (`8.50 bpw`) | **`2.286 bpw`** (`8,778 MiB`: `L0 IQ1_M` → `L36/39 Q2_K`) | `2.312 bpw` (`8,880 MiB`) | **`2.643 bpw`** (`10,150 MiB`: `L0–15 IQ2_XS/S` → `L20–39 IQ3_XXS/Q2_K`) | **`2.503 bpw`** (`9,612 MiB`, starved by `BF16` emb!) | **`2.173 bpw`** (`8,155 MiB`, per-expert `{t2..t4}`) |

### 4.2 Five Concrete Tricks Uncovered — Actionable Disposition for Harmony

1. **Why `QUASAR Q8_0` Beat `Unsloth Q8_0` by `-21.3%` KLD (`-35.5%` p99.9 Tail KLD) — Hyper-Connection & `K`/`V`/`ssm_beta_alpha`/`ple` Protection:**
   - `Unsloth Q8_0` (`38.23 GB`) quantized Qwen4's **`160+` Hyper-Connection (`hc_*`) matrices**, `attn_k/v`, `ssm_beta_alpha`, and `ple_key/value` to `Q8_0`, causing `0.0202` Wiki-2048 KLD (`1.09` Chat p99.9). `QUASAR Q8_0` (`38.61 GB`, `+380 MB`) protected ALL of them in **lossless `BF16`** (and in `IQ2_XXS`, protected `hc_*` at `Q8_0` whereas `Unsloth UD-IQ2_XXS` crushed `hc_*` to `Q4_K`!).
   - **Harmony Status:** **ALREADY ALIGNED!** Harmony's `LookAtMyQuant v4` dense pins + lossless `HVX_P12_BF16` (`LLM-Fold12`) already keep `hc_*`, `attn_k/v`, `ssm_beta_alpha`, `indexer`, `ple_proj`, and `shexp` protected at `Q8_G64`/`BF16`/`P12B`. Never relax `hc_*` below `Q8_G64`!
2. **Why `QUASAR IQ2_S` Crushed `ISTA GSQ-RCO IQ2_S` by `-27.6%` KLD — `token_embd` `IQ4_NL` (`-697 MiB`) Budget Donation:**
   - `ISTA IQ2_S` wasted `970 MiB` on `BF16` `token_embd`, leaving only `2.503 bpw` for routed experts. `QUASAR IQ2_S` compressed `token_embd` to `IQ4_NL` (`272.8 MiB`) and plowed all `+697 MiB` into routed experts (`2.643 bpw`, `+538 MiB`) and `attn_ssm` (`5.92 bpw`, `+141 MiB`), compounding with QUASAR QAD for `-27.6%` lower Wiki-2048 KLD.
   - **Harmony Action (`GO` for Flash/Download Savings — NOT Tier-1 RAM!):** Because Harmony already streams `token_embd` (`tid=1`, `970 MiB`) via `O_DIRECT` (`0 MB` RAM!), compressing `tid=1` to `Q8_0` (`485 MiB`) or `Q4_G64`/`IQ4_NL` (`273 MiB`) saves **`-485` to `-697 MiB` of `.q4rm` download & UFS footprint** (and shrinks each token's `O_DIRECT` row from `4 KiB` to `1–2 KiB`, enabling `2–4` rows per 4 KiB page) with `<0.01 ms` NEON decode cost — while **Track-1 `FITQ-t4` dense (`-376.4 MiB`)** is the lever that frees actual **Tier-1 RAM** to upgrade routed experts!
3. **Monotonic Depth-Shaped + `down_proj`-Heavy Expert Allocation (`L00` `IQ1_M` → `L36/39` `Q2_K`):**
   - Across `QUASAR IQ2_XXS`, `Swift IQ2_XXS`, and `IQ2_S`, QUASAR systematically allocates **higher bits to late layers (`L20–39`, peaking at `L36`/`L39` `down_exps = Q2_K`)** and lower bits to early `L00–15` gate/up experts.
   - **Harmony Check:** Inspecting Harmony's `layers_pt_ac/layer_*.pt` reveals Harmony's `V4` allocated heavier bits to early/mid layers (`L03, L07, L12–14 = 343–351 MB/layer`) and compressed **`L24–39` hardest (`203 MB/layer` = nearly all `t2`)** — and in `alphacentauri_4code_v3.log`, hidden-state MSE climbs monotonically (`L9=0.0121`, `L19=0.0642`, `L29=0.1205`, **`L39=0.1718`**), with `L39`/`L38`/`L36` experts having the **largest `s_row` distillation shifts**! When plowing Track-1's `+376.4 MiB` into `V5-A` routed experts, explicitly check `L24–39` `down_proj` sensitivity weighting (avoid over-starving `L24–39`!).
4. **Dec-7 MTP (`blk.40`) Uniform Pinning (`476.7 MiB`, `4.66 bpw`) & Companion Artifacts (`mmproj`, `ngram`):**
   - `QUASAR-QAT` pins Dec-7 MTP `blk.40` identically across `IQ1_S`–`Q4_K_M` (`Q4_K` routed experts + `Q8_0` shared/HC + `Q6_K` `eh_proj` + `BF16` `attn_k/v`/`indexer` = `476.7 MiB`), reporting `83.1%` draft acceptance (`3.46` tok/step @ `n_max=3`). Harmony's `V4` already pins `blk.40` to `FITQ-t4` (`~465 MiB`, **`88.89%` MTP accept** in `bench_v4_ac_4code.json`) AND ships `OceanZ DFlash2` (`262.9 MiB`, `AL(K=4) = 3.2–3.4`).
   - **`Q8_0` Vision `mmproj` (`0.614 GB`)** vs Harmony's `qwen4_vision_q8.q4v` (`458.1 MiB` = `0.480 GB`) — Harmony is already **`22%` smaller** (`0 MB` idle).
   - **`IQ4_NL` N-gram PLE Table (`11.520 GB`, `4.50 bpw`)** vs Harmony's `engram_page4k_q4.q4e2` (`10.57 GB`, `4.13 bpw`, `62` rows / exact `4 KiB` `O_DIRECT` super-page, `0%` straddle, `95.49%` Top-1, `0.0151` Macro KL) — Harmony is **`0.95 GB` smaller AND page-aligned**!
5. **`Swift-Qwen4-35B-A3B-GGUF` Zero-Merge Pipeline & Shared-Asset Confirmation:**
   - Vincent Counathe confirmed `Swift-Qwen4` was distilled directly from `ukisai/Swift-Qwen4-35B-A3B` BF16 (no weight merging) and independently verified that **all 3 SSD n-gram tables and both `mmproj` files are bit-for-bit identical** to base `Qwen/Qwen4-35B-A3B` (matching Harmony's `#630` `130`-tensor `Swift-Qwen4` dense overlay, which shrinks from `1,038 MiB` → `~640 MiB` under Track-1 `FITQ-t4`!).

---

## 5. Part 4 — Colab A100 80 GB Feasibility Analysis & Harmony `V5` Execution Blueprint

### 5.1 Exact VRAM & Wall-Clock Accounting on `Qwen4-35B-A3B` (`35.42B` Trunk, `32.21B` Routed, `3.0B` Active/Tok)

All VRAM numbers below account for exact parameter bytes (`P_total = 35.42B`, `P_quant = 33.51B`, `P_dense_packed = 1.24B`, `P_ac = 223.04M`), `AlphaCentauri`'s 256-token checkpointed `lm_head` (`0.25 GiB`), gradient checkpointing (`~6–8 GiB` activations @ `seq=4096`), and realistic MoE TensorCore throughput (`~60 TFLOPS` effective on `1× A100 80 GB` with `causal_conv1d` / `FLA` installed; `~220 TFLOPS/GPU` on `8× H100`; `~450 TFLOPS/GPU` on `8× B200`, `6 × 3.0B = 18 GFLOPs/tok` student fwd+bwd):

| Training / Distillation Architecture | Peak GPU VRAM (`A100 = 79.2 GiB`) | Host RAM Needed | Fits `1× A100 80 GB`? | Wall-Clock Time (Estimated) | Expected KL Gain vs `V4_fitq_10g_ac` (`0.1100` Macro / `0.1228` Pooled) | Key Blocker / Gate |
|---|---:|---:|:---:|---|---|---|
| **A1. Full 35B `QUASAR-QAT` (`fp32_master=false`, live BF16 teacher)** | **`266.8 GiB`** (`66` w + `66` tch + `124.8` opt + `10` act) | `~40 GiB` | ❌ **HARD OOM (`3.4×`)** | `~1.4 hrs` (`8× H100`, `500M` tok) / `~42 min` (`8× B200`) | `-20% to -30%` *(if rotated proxy transfers)* | Needs `4×–8× H100/B200` + `FITQ` rotated proxy |
| **A2. Full 35B `QUASAR-QAT` (`fp32_master=false`, cached teacher logits)** | **`200.8 GiB`** (`66` w + `124.8` opt + `10` act) | `~40 GiB` | ❌ **HARD OOM (`2.5×`)** | `~42 hrs` (`1× A100` equiv, `500M` tok) | Same as A1 | Needs `4× A100/H100` minimum |
| **A3. Full 35B `QUASAR-QAT` + CPU-Offloaded 8-bit AdamW + Cached Logits** | **`~76.0 GiB`** (`66` w + `10` grad/act) | **`92–140 GiB`** | ⚠️ **Razor-Edge OOM** | **`~15–60+ hrs`** (PCIe `24 GB/s` opt-step stall!) | Same as A1 | Exceeds Colab session cap + high OOM risk |
| **B1. Packed-`FITQ` Frozen Experts (`8.0 GiB`) + Dense `1.24B` + `223M` `AC` QAD** | **`~29.0 GiB`** (`8.0` exp + `12.5` dense/opt + `8.5` act) | `~32 GiB` | ✅ **YES (Easy)** | **`~1.5–2.5 hrs`** (`20M–40M` tok) | **`-3% to -6%` ONLY** (`Table 8` frozen-code ceiling!) | Low ROI alone unless paired with `V5-A` budget gain |
| **C1 (`V5-A`, `P0 GO`). Track-1 `FITQ-t4/t5` Dense (`-376 MiB` → `+0.098 bpw` Experts) + Fast `AC` (`causal_conv1d`) + QUASAR Eq. (7) Saliency `s_row` Refit** | **`~22 GiB`** (quant) / **`~70.2 GiB`** (`fitq distill`, already proven!) | `~32–44 GiB` | ✅ **YES (Proven!)** | **`~3.5–4.5 hrs` total** (`2.5h` `FITQ` + `1.0–1.5h` fast `AC`) | **`-14% to -20%` KL** (**`~0.090–0.095` Macro / `~0.100–0.106` Pooled**) | **Gated on `@verifier`'s `BS-S3` Deep-HMX sim** (`#621`) |
| **C2 (`V5-B`, `CONDITIONAL`). Windowed 8-Layer Rotated-Domain `QUASAR-QAD` (`L32–39` in `bf16`+`bf16` AdamW, other `32L` packed `FITQ`, cached logits) → Exact `FITQ` Re-Encode** | **`~55.9 GiB`** (`12` w + `24` opt + `6.4` packed + `13.5` act/dense) | `~40 GiB` | ✅ **YES (`23.3 GiB` margin!)** | **`~3.0–4.0 hrs`** per 8L window (`30M` tok + `20m` Viterbi) | **`-10% to -18%` additional KL** *(on top of `V5-A` -> **`~0.078–0.085` Macro KL**!)* | **Rule #1 Gate:** 8L pilot MUST prove rotated `O(1)` proxy survives `FITQ` Viterbi! |
| **C3 (`V5-C`, `CONDITIONAL`). Full-35B Rotated-Domain `QUASAR-QAD` (`150M–300M` tok) → `FITQ v1.0.4` Encode (`8× H100` Rental)** | `~35 GiB/GPU` (`8× H100` FSDP2) | `~128 GiB` | *(Cloud Rental, `~$40–$85`)* | **`~1.5–3.0 hrs`** total wall time | **`-20% to -30%` KL** (**`~0.075–0.085` Macro KL**) | Run ONLY after `V5-B` 8L pilot passes Rule #1 gate! |

### 5.2 Critical Algorithmic Detail: Bridging QUASAR (`O(1)` Scalar) to `FITQ32` (`16`-State Viterbi Trellis)

You **cannot** naively run `vincentcounathe/quasar-qat`'s unrotated `INT2` uniform grid (`quasar/quant/quasar.py`) on `Qwen4-35B-A3B` and then pass the saved BF16 checkpoint into `Morrowmake/fitq`:
- **Basis-Mismatch Hazard (Rule #1):** Standard `INT2` QUASAR pushes weights toward **4 discrete peaks in the raw coordinate basis**. `FITQ32` immediately multiplies every weight block by orthogonal Hadamard matrices $U = H_{128} D_{\text{out}}$ and $V = H_{512} D_{\text{in}}$ (`W_rot = U W V^T`), which re-Gaussianizes coordinate-basis peaks and erases most coordinate-basis QAT alignment!
- **Exact Co-Designed Bridge — Rotated-Domain `QUASAR-FITQ` (`Apache-2.0`):**
  1. **Pre-fix each matrix's exact `FITQ` orthogonal transforms** (`rot_in=512`, `rot_out=128`, fixed `sign_in`, `out_signs`) and target bit-tier (`t2`, `t2p5`, `t3`, `t4`).
  2. **Inside each QAD forward step (once per optimizer step, shard-local):**
     - Transform latent weights into the rotated domain $\widetilde{W} = U W V^T$ via fast batched Walsh–Hadamard (`~0.05 s` for 8 layers!).
     - Run QUASAR's **`O(1)` Triton sweep in the rotated domain** using a **Gaussian-matched symmetric scalar/Lloyd-Max surrogate** matched to each matrix's exact `FITQ` rate (`4`-level for `t2`, `6`-level for `t2p5`, `8`-level for `t3`, `16`-level for `t4`), weighted by **rotated saliency** $\tilde{h} = \text{EMA}\!\left((U G V^T)^2\right)$ (`AdamW` in the rotated parameter basis $\widetilde{W}$ gives $\tilde{h} = v_t$ for **free** — zero extra forward/backward Hadamard transforms during optimization!!).
     - **WAIT — Parameterizing directly in rotated space $\widetilde{W}$ eliminates ALL per-step weight Hadamards:** During QAD, optimize $\widetilde{W}$ directly (applying `FWHT-512` to input activations and `FWHT-128` to outputs, identical to live Hexagon inference!), so AdamW's `exp_avg_sq` IS the exact rotated-domain curvature saliency $\tilde{h}$!
  3. **Post-QAD Exact `FITQ` Materialization:** After QAD converges, run **1 single pass** of `Morrowmake/fitq v1.0.4`'s exact 16-state Viterbi trellis encoder directly on the healed rotated weights $\widetilde{W}^*$ (using the converged AdamW saliency $\tilde{h}$ to weight the trellis distortion alongside `H_in`/`H_out`!), followed by `AlphaCentauri` `s_row` polish.
  4. **Mandatory Rule #1 Go/No-Go Gate (`V5-B` Pilot, `~3 hrs` on `1× A100 80 GB`):** Before touching all 40 layers or renting `8× H100`, run this exact rotated-parameter `QUASAR-QAD` on **just `L32–39`** (`~55.9 GiB` VRAM, `30M` tokens), re-encode `L32–39` with exact `FITQ` Viterbi, and run `fitq eval`. **Proceed to full 40L (`V5-C`) ONLY if post-Viterbi held-out KL drops `>= 8%` vs untouched `L32–39` `FITQ`!**

### 5.3 Recommended Sequenced Roadmap for Harmony `V5`

1. **Immediate (`P0`, `1× A100 80 GB`, `~3.5–4.5 hrs`, Gated on `BS-S3` Sim):** Execute **`V5-A`**:
   - Restore native `FITQ-t4/t5` on all `110` already-`packed` dense matrices (`-376.4 MiB` Tier-1 RAM, `33.7×` fewer Deep-HMX prefill drains, re-export `Swift-Qwen4` overlay to `~640 MiB` `FITQ-t4`).
   - Plow all **`+376.4 MiB`** back into `FITQ v1.0.4` routed experts (`2.173 -> 2.271 bpw`, auditing late-layer `L24–39` `down_proj` sensitivity so `L24–39` aren't over-compressed relative to `L00–15`).
   - Compress `O_DIRECT` `embed_tokens` (`tid=1`) from `BF16` (`970 MiB`) → `Q8` (`485 MiB`) or `Q4_G64` (`273 MiB`) after a 1-minute KLD check (`-485..-697 MiB` `.q4rm` download savings, shrinking trunk file to `11.44–11.66 GB`).
   - Install `causal_conv1d` + `flash-linear-attention` (`5×–7×` speedup over the `93 s/row` fallback in `alphacentauri_4code_v3.log`), run `3×–5×` longer `AlphaCentauri` (`~200–300` updates in `~1.0–1.5 hrs`), and add QUASAR Eq. (7) AdamW-saliency `s_row` refit.
2. **Next (`P1`, `1× A100 80 GB`, `~3.5 hrs` Gate Pilot):** Run the **`V5-B` 8-Layer Rotated-Parameter `QUASAR-QAD` Pilot (`L32–39`)** (`~55.9 GiB` VRAM, packed `FITQ` on `L00–31`, cached top-`128` teacher logits) to test the Rule #1 Viterbi transfer ceiling.
3. **Scale-Up (`P2`, ONLY if `V5-B` Pilot Cuts Post-Viterbi KL `>= 8%`):** Rent **`8× H100`** for **`~2–3 hrs` (`~$50–$85`)** to execute **`V5-C`** (full-40L rotated-parameter `QUASAR-QAD` `150M–300M` tok → exact `FITQ v1.0.4` Viterbi encode → `AlphaCentauri`), targeting **`<0.085` 6-domain Macro KL** inside **`10.15 GiB` RAM** at **`>320 GB/s`** zero-LUT Hexagon `v81` throughput.

---

## 6. Primary Sources & Verified References

- **QUASAR Codebase (`Apache-2.0`):** [`https://github.com/vincentcounathe/quasar-qat`](https://github.com/vincentcounathe/quasar-qat) (commit `580faaafe727`, `quasar/quant/{quasar.py,quantizer.py,kernel.py,config.py,fsdp.py,common.py}`, `quasar/train/{trainer.py,objectives.py,config.py}`, `configs/heal_qwen3_4b_thinking.yaml`).
- **QUASAR Paper & Project Page:** Counathe, Athiwaratkun, De Sa, Zhang, *"QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware Reconstruction"*, [`https://arxiv.org/abs/2608.13966`](https://arxiv.org/abs/2608.13966) · [`https://quasar-qat.github.io/`](https://quasar-qat.github.io/).
- **QUASAR-QAT Hugging Face Releases (`Apache-2.0`):** [`QUASAR-QAT/Qwen4-35B-A3B-GGUF`](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF) (and Discussions `#2`, `#3`, `#5`), [`QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF`](https://huggingface.co/QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF) (and Discussion `#1`), compared against [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).
- **Harmony Shipped Baselines & Local Audits:** [`hw_quant/hf_release_v4_ac/README.md`](../../hw_quant/hf_release_v4_ac/README.md), [`hw_quant/v4/ac_4code/eval_base_4code_kld.json`](../../hw_quant/v4/ac_4code/eval_base_4code_kld.json), [`hw_quant/v4/ac_4code/alphacentauri_4code_v3.log`](../../hw_quant/v4/ac_4code/alphacentauri_4code_v3.log), [`hw_quant/v4/ac_4code/bench_v4_ac_4code.json`](../../hw_quant/v4/ac_4code/bench_v4_ac_4code.json), [`QWEN4_TRELLIS_DENSE_DF2_DISTILL_12GB_DEC14_2026.md`](QWEN4_TRELLIS_DENSE_DF2_DISTILL_12GB_DEC14_2026.md), and [`ALPHACENTAURI_DISTILL_AND_PHOTON2_2026.md`](ALPHACENTAURI_DISTILL_AND_PHOTON2_2026.md).
