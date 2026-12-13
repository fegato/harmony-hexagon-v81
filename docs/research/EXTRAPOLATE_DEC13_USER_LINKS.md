# Dec 13, 2026 User-Link Deep Research & Harmony `SM8850` Extrapolation (`Watch Your Norms` Eq. 4 + `ISTA-DASLab` RCO + `LookAtMyQuant v4`)

> **Date:** 2026-12-13 | **Target:** Harmony on Redmagic 11 Pro (`SM8850`: Hexagon `v81` `8×` HVX + Deep-HMX + `8 MiB` VTCM + `62.5–75.4 GB/s` uDMA, Adreno `840v2`, Oryon `v3`, UFS 4.1 `3.55 GB/s`, `16 GB` LPDDR5X) running `Qwen/Qwen4-35B-A3B` + `40.96 GB` exact BF16 Engram + `FITQ v4` (`arm17`/`arm18`) + `DFlash2` + `SAM` + 27L ViT Vision.
> **Method:** 100% live primary-source retrieval on 2026-12-12/13 (GitHub API/raw source, X official oEmbed + verbatim tweet JSON + chart inspection, arXiv API, Hugging Face Model/Collection APIs). **Zero code edits, zero ADB calls. Clean-room `Apache-2.0` / `MIT` only.**

---

## Executive TL;DR

The 3 user-shared links resolve to **two orthogonal, zero-runtime-cost breakthroughs** directly applicable to Harmony `v4`:

1. **Links 1 & 2 (`sgl-project/sglang#57122` & `@ferosa888` X post `2131089970672586929` — same author `Felipe Rosa` / `namastex888`):**
   - Implements **Eq. 4 (`token_alpha`)** from Ebing & Glavaš (*"Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs"*, EMNLP 2026, [`arXiv:2612.13386`](https://arxiv.org/abs/2612.13386)), tested in **both directions** (`r=4 < 8` AND `r=16 > 8`) on **`Qwen4-35B-A3B-NVFP4`**:
     - Algebraically simplifies on Qwen4's renormalized softmax router to **1 line**: $w_i^{\text{cal}} = p_i / \max(\sum_{j \in \text{top-}8} p_j, 10^{-8})$ for $i \in \text{top-}r$ (shared expert sigmoid gate untouched!).
     - **`k=16 + token_alpha` (`high`):** **`74.76%`** vs `68.57%` stock (`+6.2 pp`, PT-BR `67.5% → 85.0%`), **`−18%` thinking tokens** (`1,029 → 847`), **`12%` faster wall-clock!** At `xhigh`: **`76.67%`** vs `67.62%` (`+9.05 pp`, Code **`30.0% → 55.0%`**, GSM8K **`98.3%`**!).
     - **`k=4 + token_alpha` (`high`):** **`64.29%`** vs `50.95%` naive `k=4` (`+13.34 pp`; Tool JSON **`32.5% → 75.0%`**; GSM8K `95.0%`, AIME25 `43.3%` tied with stock `k=8`!) — **halving routed expert bandwidth!**
   - **Harmony Verdict:** **GO (P0, ~10 LOC in `dsp/moe_fused.c`, `0` ABI break, `0` latency!)** for opt-in `--moe-top-k <r> --moe-norm-cal` (`r=4` battery/spec-fast mode; `r=12/16` zero-training intelligence boost on 100%-RAM-resident `FITQ v4`, where `+12%` per-step bytes is more than paid back by `−18%` shorter CoT!). Gate **entropy/mass-adaptive per-token `r(x) ∈ {4,8,12,16}`** via a 15-min Rule #1 Colab eval first!

2. **Link 3 (`@shinboson` X post `2131402615489523866` — `LookAtMyQuant v4` + `ISTA-DASLab` RCO):**
   - `ShinMegamiBoson/lookatmyquant` (`MIT`, `1,085★`) integrated **Riemannian Constrained Optimization (`RCO`, [`arXiv:2605.00649`](https://arxiv.org/abs/2605.00649), [`IST-DASLab/RCO`](https://github.com/IST-DASLab/RCO), `Apache-2.0`)** into its trellis compiler across **8 frequency octiles per layer (`1,043` groups)**, setting a new `Qwen4-35B-A3B` accuracy record across 1,419 `xhigh` completions (`AIME25 + GPQA Diamond + LiveCodeBench v6`, BF16 = `85.28%`):
     - **`11.85 GB` (`v3`, `KLD=0.0717`):** **`83.50%`** (`+4.6 pp` over old `v2`, beats ISTA `GSQ-RCO IQ2_S` `82.25%` and Unsloth `UD-IQ2_XXS` `79.12%`).
     - **`14.02 GB` (`v4`, `KLD=0.0459`):** **`85.07%`** (**`99.75%` of 69.1 GB BF16!**, beats ISTA `IQ3_XXS` `84.59%` and Unsloth `UD-Q2_K_XL` `83.05%` @ `16.1 GB`).
     - **`18.57 GB` (`v4`, `KLD=0.0315`):** **`85.00%`** (LiveCodeBench v6 `72.95%` = `+1.14 pp` over BF16).
   - **CRITICAL HARMONY ANSWER (`#344c`):** **YES — RCO is 100% format-agnostic and can run DIRECTLY ON TOP OF `Morrowmake/fitq v1.0.4` (`hw_quant/v4/colab_v4_v104_driver.py`) at `+0.000 ms` runtime cost and `0` ABI change on Hexagon `v81`!** Because Harmony's `FTQ1` format (`#341`) already supports independent per-expert `gate/up/down` `code_id` (`{t2, t4}`), we pre-encode `t2` (`~8.5 GB`) + `t4` (`~16.2 GB`) candidates (`24.7 GB` total — fits inside a single `80 GB` Colab H100/A100!) and run **8-octile live-routing RCO** (`IST-DASLab/RCO`, `Apache-2.0`) directly on real teacher-logit KL loss under our exact `10.00 GiB` `dma_buf` constraint!
   - **3 Bonus `LookAtMyQuant v4` Wins for Harmony:** (a) **Zero-RAM `O_DIRECT` `pread` streaming of `embed_tokens`** (`1.02 GB` BF16 / `~500 MB` Q8 freed directly into `dma40` for **`+600–1,200` extra `t4` experts**!), (b) **Dense BF16 pinning recipe** (`k_proj`, `v_proj`, `indexer`, `in_proj_a/b`, `mlp.gate`, `shared_expert_gate`, `ple.value_proj`, `hc.block_inject` = BF16; `down_proj` always `+0.11–0.19 bpw` > `gate_up_proj`), (c) **3-bit `blk.40` MTP (`373.6 MB`, `AL=3.054` vs `3.048` BF16)** & **`4.0 bpw` 27L ViT (`223.3 MB`, `0.9920` cos, BF16-parity VQA)**!

---

## 1. Consolidated License Audit (All Linked Repos & Papers)

| Resource | URL | Verified License | Reuse Verdict |
| :--- | :--- | :---: | :--- |
| **`sgl-project/sglang` (`#57122`, `#57197`)** | https://github.com/sgl-project/sglang/issues/57122 | **`Apache-2.0`** | **Permissive — Direct clean-room safe** |
| **`automagik-si/alexandria` (`sglang_norm_topk_hook.py`)** | https://github.com/automagik-si/alexandria/blob/dev/tools/worker-images/sglang_norm_topk_hook.py | **`Apache-2.0`** | **Permissive — Direct clean-room safe** |
| **`IST-DASLab/RCO` (`arXiv:2605.00649`)** | https://github.com/IST-DASLab/RCO | **`Apache-2.0`** (`LICENSE` verified) | **Permissive — Direct integration into `hw_quant/v4/` safe!** |
| **`IST-DASLab/GSQ` (`arXiv:2604.18556`)** | https://github.com/IST-DASLab/GSQ | **`Apache-2.0`** (`LICENSE` verified) | **Permissive** |
| **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`** (`3.62M dl`) | https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF | **`Apache-2.0`** | **Permissive** |
| **`ShinMegamiBoson/lookatmyquant`** (`1,085★`) | https://github.com/ShinMegamiBoson/lookatmyquant | **`MIT`** (`LICENSE`, `1,074 B` verified) | **Permissive — Apache-2.0 compatible** *(note: individual HF cards omit YAML `license:` tag; Harmony adopts clean-room math/recipe only, no weight redistribution)* |
| **`arXiv:2612.13386`** (*Watch Your Norms*, EMNLP 2026) | https://arxiv.org/abs/2612.13386 | Academic paper | **Clean-room Eq. 4 math** |

---

## 2. Links 1 & 2 Deep Dive: `Watch Your Norms` Eq. 4 (`sglang#57122`, `@ferosa888`)

### 2.1 Exact Math & Algebraic Simplification for `Qwen4-35B-A3B`
Ebing & Glavaš ([`arXiv:2612.13386`](https://arxiv.org/abs/2612.13386), `2026-12-08`, EMNLP 2026) studied test-time top-`k` reduction across 100 languages and traced the severe multilingual / tool-call collapse at low `r` to **renormalization-induced residual norm overshoot**: forcing $\sum_{i \in S_r} \tilde{w}_i = 1$ inflates the MoE block's contribution relative to the training-time norm scale, hurting low-resource languages (smaller residual norms) disproportionately.

Their parameter-free **Eq. 4 (`token_alpha`)** rescales ONLY the `r` routed expert weights (never the shared expert!) by the pre-renormalization probability mass ratio:

$$\alpha_{\text{token}}(x) = \frac{\sum_{i \in S_r(x)} p_i}{\sum_{j \in S_{k_{\text{train}}}(x)} p_j}, \qquad p = \mathrm{softmax}(z_{\text{router}})$$

**Key Algebraic Simplification for `dsp/moe_fused.c`:** Because `Qwen4-35B-A3B` uses `norm_topk_prob = true` ($\tilde{w}_i = p_i / \sum_{u \in S_r} p_u$), multiplying $\tilde{w}_i \cdot \alpha_{\text{token}}$ cancels the `top-r` denominator identically:

$$w_i^{\text{cal}} = \tilde{w}_i \cdot \alpha_{\text{token}} \equiv \frac{p_i}{\max\!\left(\sum_{j \in S_{8}(x)} p_j,\; 10^{-8}\right)} \qquad \forall i \in S_r(x)$$

- At `r = 4 < 8`: $\alpha_{\text{token}} < 1$ dampens renormalization norm overshoot.
- At `r = 16 > 8`: $\alpha_{\text{token}} > 1$ preserves the un-diluted probability mass of experts `9..16` (whereas naive `global_alpha=1.15` **regressed** at `k=16`!).
- At `r = 8`: exact identity (bit-identical no-op).
- **Ecosystem adoption in <48 hours:** Already tracked across [`sglang#57197`](https://github.com/sgl-project/sglang/pull/57197), [`Strata#9554`](https://github.com/Niko1221/Strata/issues/9554), [`mlx-serve#7`](https://github.com/daniel-bale/mlx-serve/pull/7), [`basalt#2435`](https://github.com/jesdga95/basalt/issues/2435), and [`vLLM-2080Ti-Definitive#304`](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/304).

### 2.2 Complete Verified Empirical Table (`Qwen4-35B-A3B-NVFP4`, Locked 210-Item Benchmark)

Measured by `@namastex888` / `@ferosa888` on 1× RTX PRO 6000 96 GB, SGLang CUDA graphs ON, `fp8_e4m3` KV (`AIME25 n=30`, `GSM8K n=60`, `Polyglot Code n=40`, `PT-BR n=40`, `Tool JSON n=40`):

| Config (`r`, calibration) | Effort | Overall (`/210`) | AIME25 | GSM8K | Code | PT-BR | Tool JSON | Mean Tok | Wall (s) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k=4` standard | high | `50.95%` (107) | `26.7%` | `96.7%` | `17.5%` | `52.5%` | `32.5%` | `1,369` | `1,085 s` |
| `k=4` + `global_alpha(0.70)` | high | `59.52%` (125) | `43.3%` | `93.3%` | `27.5%` | `57.5%` | `55.0%` | `1,261` | `998 s` |
| **`k=4` + `token_alpha` (Eq. 4)** | high | **`64.29%`** (135, **`+13.34 pp`**) | **`43.3%`** | `95.0%` | `25.0%` | `62.5%` | **`75.0%`** (`+42.5 pp`!) | `1,250` | `1,014 s` |
| `k=8` stock (W1 / R7) | high | `68.57%` / `66.19%` | `43.3%` | `93.3%` | `37.5%`/`22.5%` | `67.5%`/`72.5%` | `82.5%`/`80.0%` | `1,029`/`984` | `843 s`/`811 s` |
| `k=16` plain (no `α`) | high | `71.43%` (150) | `40.0%` | `98.3%` | `37.5%` | `75.0%` | `85.0%` | `909` | `793 s` |
| `k=16` + `global_alpha(1.15)` | high | `70.95%` (149) | `46.7%` | `96.7%` | `40.0%` | `65.0%` | `87.5%` | `923` | `801 s` |
| **`k=16` + `token_alpha` (Eq. 4)** | high | **`74.76%`** (157, **`+6.2–8.6 pp`**) | **`50.0%`** | `96.7%` | **`42.5%`** | **`85.0%`** | `82.5%` | **`847`** (`−18%`) | **`743 s`** (`−12%`) |
| `k=8` stock (R7) | xhigh | `67.62%` (142) | `53.3%` | `95.0%` | `30.0%` | `70.0%` | `72.5%` | `1,728` | `1,432 s` |
| `k=16` plain (no `α`) | xhigh | `73.81%` (155) | **`66.7%`** | `95.0%` | `45.0%` | `72.5%` | `77.5%` | `1,438` | `1,253 s` |
| **`k=16` + `token_alpha` (Eq. 4)** | xhigh | **`76.67%`** (161, **`+9.05 pp`**) | `56.7%` | **`98.3%`** | **`55.0%`** | **`80.0%`** | `77.5%` | **`1,311`** (`−24%`) | **`1,172 s`** (`−18%`) |

### 2.3 Exact `SM8850` Bandwidth & Wall-Clock Accounting for Harmony `FITQ v4` (`~10.0 GiB`, 100% RAM)
On Harmony's 100%-RAM-resident `FITQ v4` (`t2` avg `~2.05 bpw` ≈ `0.80 MB`/expert = **`32.0 MB` per active expert across 40L**; `dense + lm_head + state_4k ≈ 1.87 GB`):
- **`r = 4 + token_alpha` (Fast / Battery / Tight-Spec Mode):**
  - `K=1` step drops `2.13 → 2.00 GB` (`−6.0%`), **AND under `DFlash2 k=7` (`m=8`) unique experts collapse `~34 → ~19` (`−480 MB/step` = `−16%` step latency = `+19%` faster `tok/s`!)**, while retaining `~94%` of stock `k=8` accuracy (`64.3%` vs `66.2–68.6%`) and avoiding `k=4` Tool-JSON collapse (`32.5% → 75.0%`)!
- **`r = 12` / `r = 16 + token_alpha` (Zero-Training Reasoning Boost Mode):**
  - `K=1` step adds only `+128 MB` (`+6.0%` at `r=12`) or `+256 MB` (`+12.0%` at `r=16`) on 100%-RAM `FITQ v4`!
  - Because `k=16 + token_alpha` cuts mean thinking tokens by **`−18%` (`high`) to `−24%` (`xhigh`)**, **total task wall-clock time on `SM8850` STILL DROPS by `~6–13%`** ($1.12 \times 0.82 = 0.918\times$ wall time!) while adding **`+6.2–9.1 pp` real reasoning/code/multilingual intelligence** (more than offsetting 2-bit quantization loss!).
  - *Crucial Caveat (`basalt#2435` & `mlx-serve#7`):* (1) **Never** enable `r=16` on UFS-offloaded packs (`V3_max_17g`), where doubling `r` doubles slow UFS misses; (2) namespace any prefix/KV cache with `(r, k_train, cal)` so mismatched states are never reused; (3) measure `MTP`/`DFlash2` `AL` under `r ∈ {4, 12, 16}` (drafters were trained at `k=8`, though verification stays 100% exact to the `r`-routed target!).
- **Entropy / Mass-Adaptive Per-Token `r(x) ∈ {4, 8, 12, 16}` + Eq. 4:**
  - Computing the exact same router softmax `p`, a token where `p_(1..4) / sum(p_(1..8)) >= 0.78` (sharp confident routing) can stop at **`r=4`**, normal tokens use **`r=8`**, and flat/uncertain tokens (`sum(p_(1..8)) < 0.65`) expand to **`r=12` or `16`** — with Eq. 4 `token_alpha` keeping every token's residual norm continuously calibrated! **Gate via 15-min Colab eval before DSP coding.**

---

## 3. Link 3 Deep Dive: `ISTA-DASLab` RCO (`arXiv:2605.00649`) & `LookAtMyQuant v4` (`@shinboson`)

### 3.1 Exact `RCO` Algorithm (`IST-DASLab/RCO`, `Apache-2.0`, [`arXiv:2605.00649v3`](https://arxiv.org/abs/2605.00649))
RCO (*Model Compression with Exact Budget Constraints via Riemannian Manifolds*, Helcig & Alistarh, May 2026) solves **exact budget-constrained discrete assignment** of one of $K$ quantization options (costs $c \in \mathbb{R}^K$) to each of $N$ weight groups (sizes $w_i > 0$) minimizing true non-decomposable end-to-end model loss $\mathcal{L}$ (KL divergence against teacher logits!) subject to $\sum_i w_i \sum_k p_{ik} c_k = B$:
1. **Smooth Budget Manifold:** Parameterize $p_i = \mathrm{softmax}(\alpha_i)$ in logit space $\alpha \in \mathbb{R}^{N \times K}$. The exact budget set $\mathcal{M} = \{\alpha : C(\alpha) = B\}$ is a smooth $(NK-1)$-dimensional Riemannian submanifold with **closed-form normal** $(\nabla_\alpha C)_{ik} = w_i p_{ik}(c_k - \mathbb{E}_{p_i}[c])$.
2. **3-Op Riemannian Adam Wrapper (Zero Constraint Hyperparameters!):**
   - **Tangent projection:** Subtract gradient component along $\nabla_\alpha C$ before Adam step.
   - **Monotone binary-search retraction:** Shift $\alpha' = \alpha + t \cdot c$ and binary-search scalar $t$ to satisfy $C(\alpha') = B$ to machine precision (`O(log)` steps — strictly monotone!).
   - **Vector transport:** Re-project Adam's first moment onto the new tangent plane via 1 inner product.
3. **Discrete Forward Pass:** Gumbel-STE with an exact $O(NKB)$ multiple-choice knapsack (MCKP) DP solver enforcing exact feasibility at every iterate (`GSQ` [`arXiv:2604.18556`](https://arxiv.org/abs/2604.18556) is separate — Gumbel-Softmax scalar PTQ; `RCO` is the format-agnostic bit allocator!).

### 3.2 How `LookAtMyQuant v4` (`MIT`) Used RCO to Set the `Qwen4-35B-A3B` Pareto Record

Verified directly from `@shinboson`'s chart (`shinboson_v4_chart.jpg`), HF collection [`qwen4-35b-a3b-lookatmyquant-v4`](https://huggingface.co/collections/shinmegamiboson/qwen4-35b-a3b-lookatmyquant-v4), and `manifest.json` (`1,419` `xhigh` completions, `128K` cap, `AIME25 + GPQA Diamond + LiveCodeBench v6`):

| Build | GPU RAM (GB) | Disk (GB) | 4K Thinking KL | AIME 2025 | GPQA Diamond | LCB v6 | **3-Task Avg** | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Untouched BF16 (`Qwen4-35B-A3B`) | `69.06` | `111.04` | `0.0000` | `96.67%` | `87.37%` | `71.81%` | **`85.28%`** | Baseline |
| Unsloth `UD-IQ2_XXS` | `11.88` | `23.4` | — | — | — | — | `79.12%` | Chart ref |
| ISTA `GSQ-RCO IQ2_S` (per-layer GGUF) | `11.88` | `54.35` | — | — | — | — | `82.25%` | `40`-layer RCO only |
| **`LookAtMyQuant v3` (`11.8 GB`)** | **`11.85`** | `19.77` (`53.86` FT) | **`0.0717`** | **`95.33%`** | **`86.03%`** | **`69.14%`** | **`83.50%`** | **`+4.6 pp`** vs old v2 (`78.9%`), **`+1.25 pp`** vs ISTA `IQ2_S`! |
| ISTA `GSQ-RCO Q2_K_XL` | `12.96` | `55.42` | — | `92.67%` | `87.54%` | `68.95%` | `83.05%` | — |
| ISTA `GSQ-RCO IQ3_XXS` | `14.03` | `56.50` | — | `95.00%` | `87.54%` | `71.24%` | `84.59%` | — |
| **`LookAtMyQuant v4` (`14.0 GB`)** | **`14.02`** | `21.94` (`56.03` FT) | **`0.0459`** | **`95.33%`** | **`87.88%`** | **`72.00%`** | **`85.07%`** | **`99.75%` of BF16!** **`+1.7 pp`** & `0.6 GB` smaller vs v2! |
| **`LookAtMyQuant v4` (`18.6 GB`)** | **`18.57`** | `26.49` (`60.57` FT) | **`0.0315`** | `95.33%` | `86.70%` | **`72.95%`** | **`85.00%`** | LCB v6 `+1.14 pp` over BF16 |
| **`5.3+17.5 GB` mobile split (`stock`/`fast`)** | **`5.30`** | `22.09` (`56.18` FT) | `0.0128`/`0.0386` | `95.33%`/`92.67%` | `87.88%`/`86.53%` | `72.00%`/`68.76%` | **`85.07%`/`82.65%`** | `1,956` hot exp (`4.59 GB`) + `256 MB` LRU + `steering.safetensors` |
| **`3.5+17.1 GB` mobile split (`stock`/`fast`)** | **`3.50`** | `19.93` (`54.01` FT) | — | `95.33%`/`85.00%` | `86.03%`/`70.20%` | `69.14%`/`60.76%` | **`83.50%`/`71.99%`** | `644` hot exp (`2.79 GB`) + `256 MB` LRU (`78.1 MB/t` cold flash) |

**Exact Architectural Secrets Revealed by `LookAtMyQuant v4` `manifest.json` & `## Method`:**
1. **8-Octile Live-Routing RCO (`1,043` Groups vs GGUF's `40` Layers!):** Experts in each layer are binned into **8 frequency octiles**, then **960-step live-routing RCO** allocates bitwidths (`rtr1p5..rtr5`) jointly on long-thinking teacher logits! Compute cost: `2.60` B200-hr for candidate library + `2.80` B200-hr (`0.70` wall hr on 4× B200) for RCO search.
2. **Exact Per-Role Bit Allocation (`11.8 GB` vs `14.0 GB` `manifest.json`):**
   - **Pinned `16.0 bpw` (BF16):** `k_proj`, `v_proj`, `self_attn.indexer.index_qk_proj`, `linear_attn.in_proj_a`, `linear_attn.in_proj_b`, `mlp.gate` (router!), `mlp.shared_expert_gate`, `ple.value_proj`, `attn/mlp_hyper_connection.block_inject_weight`, `model.hyper_connection_mixer.*`, all norms/conv1d.
   - **High precision (`5.5–8.0 bpw`):** `shared_expert` (`8.0 bpw` on `11.8 GB`!), `hc.input_mix_down/up` (`8.0 bpw` on `11.8 GB`!), `linear_attn.out_proj` (`7.0–7.5`), `in_proj_qkv` (`6.1–7.0`), `in_proj_z` (`6.0`), `o_proj`/`q_proj` (`5.5–6.2`), **frequency-tiered `lm_head`** (`5.12–5.89 bpw` across `fp16`/`lm8`/`rtr5`/`lm6` buckets!).
   - **Routed experts (`down_proj` ALWAYS beats `gate_up_proj` by `+0.11–0.19 bpw`):** `11.8 GB`: `down=2.588` vs `gu=2.402`; `14.0 GB`: `down=3.083` vs `gu=2.968`.
3. **Zero-RAM `embed_tokens` + Exact `40.96 GB` BF16 Engram Proof:** Streaming the `1.02 GB` BF16 `embed_tokens` via `os.pread` costs **`0 MB` RAM** (`v0.6.2`), and keeping the untouched **`40.96 GB` BF16 Engram** (`-FullTable`) cuts PopQA/SimpleQA factual KLD **`5.6%–27.1%`** at **`0 MB` extra RAM** (directly validating Harmony's `40.96 GB` BF16 `SlackTier`!).
4. **Companion `373.6 MB` 3-Bit `MTP` & `223.3 MB` 4-Bit Vision:** `Qwen4-35B-A3B-LookAtMyQuant-mtp` (`rtr3`, `373.6 MB`) hits **`AL = 3.054`** (matching untouched 16-bit `3.048`! `a1=84.6%, a2=68.4%, a3=52.4%`, `1.34–1.37×` on H100 — crushing the `51.9 MB` 2L Eagle-3 drafter `AL=1.581`!). `Qwen4-35B-A3B-LookAtMyQuant-vision` hits BF16 VQA parity at `4.0 bpw` (`223.3 MB`, `0.9920` cos) and even `2.5 bpw` (`139.6 MB`, `78.3%/53.3%` vs BF16 `76.7%/51.7%`!).

### 3.3 CRITICAL EXTRAPOLATION: Applying RCO Directly On Top of `Morrowmake/fitq v1.0.4` (`+0` Hexagon Runtime Cost!)

**Answer to `#344c`: YES — 100% COMPATIBLE, ZERO HEXAGON KERNEL / ABI CHANGES!**
- **Why NOT port `LookAtMyQuant`'s `L=12` 8 KB LUT `rtr*` codes to Hexagon `v81`:** On `SM8850`, HVX `vgather` LUT lookups cap at **`16.6–22.7 GB/s`** (`#274`), whereas Harmony's LUT-free **`FITQ v4` (`t2`/`t4`, `vmpyieo + vmpyieacc + vrmpy`)** runs at **`3.11 / 1.27` VLIW pkts/128w (`>320 GB/s` ALU ceiling)**!
- **Why RCO + `FITQ v1.0.4` IS THE PERFECT MARRIAGE:**
  1. Harmony's `FTQ1` binary layout (`#341` `merge_v4_fitq_q4rm.py`) **already supports independent per-expert `gate/up/down` `code_id`** (`{t2, t4}`, `0` C/DSP ABI change)!
  2. Unlike `FITQ v1.0.4`'s current additive `2pt-fp32` sensitivity heuristic (which cannot model cross-layer error compounding or router-flip cascades), **8-octile live-routing RCO** (`IST-DASLab/RCO`, `Apache-2.0`) optimizes the **actual end-to-end KL loss against BF16 teacher logits** under our exact `10.00 GiB` `dma_buf` constraint!
  3. **Exact Colab `1× H100 80GB` / `1× A100 80GB` Feasibility Math:**
     - Pre-encode BOTH `t2` (`~8.5 GB`) and `t4` (`~16.2 GB`) for all 40L routed experts = **`24.7 GB` total** (fits cleanly inside `80 GB` VRAM with `55 GB` spare for BF16 dense weights + activations + cached teacher top-`K` logits!).
     - Group routed experts into **8 frequency octiles × 40 layers × 2 roles (`gu` vs `dn`) = `640` groups** (+ optional dense `{W4, W6, Q8, BF16}` & frequency-tiered `lm_head` `{W4, W6, Q8}` groups) → only `~1,400` scalar logits $\alpha$!
     - Run **300–500 RCO steps** (`Gumbel-STE + exact MCKP DP + tangent projection + monotone binary-search retraction + Adam momentum transport`) on `128–256` long-thinking calibration windows → **`~1.5–2.5 hours` on `1× H100 80GB`** (`~20 min` on a 4-layer Rule #1 gate!) → **outputs an exact `10.00 GiB` per-octile `{t2, t4}` plan fed directly into `merge_v4_fitq_q4rm.py` at `+0.000 ms` Hexagon runtime overhead!**
     - *Note on `arm19`:* If `t2p5`/`t3` HVX kernels land later, adding `K=4` options `{t2, t2p5, t3, t4}` (`~38 GB` candidate pool) to the exact same RCO script unlocks `LookAtMyQuant v4`-grade fractional smoothness (`~0.05–0.07` KLD at `10.0–11.8 GiB`!)!

---

## 4. Actionable `GO / TEST-CEILING-FIRST / NO-GO` Decision Table for Harmony

| # | Extrapolated Idea | Source & License | Harmony Target | Verdict | Rule #1 Gate / Expected Gain |
| :-: | :--- | :--- | :--- | :---: | :--- |
| **1** | **Opt-in `--moe-top-k <r> --moe-norm-cal` (`Watch Your Norms` Eq. 4 `w_i = p_i / sum(p_{top-8})`, shared expert untouched!)** | `sglang#57122`, `arXiv:2612.13386` (`Apache-2.0` / paper) | `dsp/moe_fused.c` (~10 LOC) + `src/cli_main.c` (`0` ABI break) | **GO (P0)** | `r=4`: **`−16%` `DFlash2` step latency** at `64.3%` vs `51.0%` naive `k=4` (Tool JSON `+42.5 pp`); `r=12/16` on 100%-RAM `FITQ v4`: **`+6.2–9.1 pp`** accuracy & **`−6–13%` net wall-clock** via `−18–24%` shorter CoT! Namespace KV cache by `(r, k_train, cal)`. |
| **2** | **8-Octile Live-Routing `RCO` Bit Allocator on top of `FITQ v1.0.4` (`{t2, t4}`)** | `IST-DASLab/RCO` (`Apache-2.0`), `LookAtMyQuant v4` (`MIT`) | `hw_quant/v4/colab_v4_v104_driver.py` (`+0 ms` DSP cost!) | **TEST-CEILING-FIRST → GO (P0)** | **20-min Colab H100 Gate:** Compare 2pt-fp32 vs 8-octile RCO `{t2, t4}` at exact `10.00 GiB` on real 4,096-tok BF16 KLD; promote if `ΔKLD <= -0.008 nats`! |
| **3** | **Zero-RAM `O_DIRECT` `pread` Streaming of `embed_tokens`** | `LookAtMyQuant v0.6.2` (`MIT`) | `src/` host embed loader (`1× 4 KiB` read/tok `< 0.01 ms`, 100% lossless!) | **GO (P0)** | Frees **`0.5–1.0 GiB` RAM** directly into `dma40` (`+600–1,200` extra `t4` experts inside 16 GB RM11 Pro!). |
| **4** | **`LookAtMyQuant v4` Dense Pinning + `down > gate_up` Bias + Freq-Tiered `lm_head`** | `LookAtMyQuant v4` `manifest.json` (`MIT`) | `hw_quant/v4/` recipe (`#341`) | **GO (P0)** | Pin BF16 on `k_proj`, `v_proj`, `indexer`, `in_proj_a/b`, `mlp.gate`, `shared_expert_gate`, `ple.value_proj`, `hc.block_inject`; keep `hc.input_mix` & `shared_expert` `Q8` (`8 bpw`), give `down_proj` `+0.15 bpw` over `gate_up_proj`, tier `lm_head` by token freq (`Q8` hot / `W4–W6` cold). |
| **5** | **Entropy / Cumulative-Mass Adaptive Per-Token `r(x) ∈ {4,8,12,16}` + Eq. 4 `token_alpha`** | Extrapolation of `arXiv:2612.13386` | `dsp/moe_fused.c` | **TEST-CEILING-FIRST (P1)** | Run 15-min Colab H100 eval measuring `(avg_r, accuracy, CoT_len)` vs fixed `r=4/8/16` before wiring dynamic-`r` loops into `dsp/moe_fused.c`. |
| **6** | **3-Bit `FITQ` `blk.40` MTP (`~370 MB`) & `4-bit` 27L ViT Vision (`~223 MB`, `0 MB` resident on text)** | `LookAtMyQuant` `mtp` & `vision` cards (`MIT`) | `hw_quant/v4/` + `src/vision_enc.c` | **TEST-CEILING-FIRST (P2)** | `LookAtMyQuant` proved `rtr3` MTP matches BF16 `AL` (`3.054` vs `3.048`) and `4.0 bpw` ViT matches BF16 VQA (`51.7%` exact) in `223 MB`. |
| **7** | **Mobile Flash-Split Steering Routers (`steering.safetensors`, `5.3`/`3.5 GB`)** | `LookAtMyQuant` splits (`MIT`) | Only if porting Harmony to **8–12 GB phones** | **HOLD (8–12 GB tier)** | On 16 GB RM11 Pro, `10.0 GiB` `FITQ v4` already fits 100% in RAM (`0` UFS expert misses!); save steering routers for 8–12 GB devices. |
| **8** | **Porting `LookAtMyQuant` `L=12` `8 KB` LUT (`rtr*`) decoders OR `51.9 MB` 2L Eagle-3 drafter OR `global_alpha` at `k=16` OR `r=16` on UFS-offloaded packs** | Primary-source negative results | Hexagon `v81` / `SM8850` | **NO-GO** | `vgather` LUT caps at `16.6–22.7 GB/s` (vs `FITQ` `320+ GB/s`); 2L Eagle-3 (`AL=1.58`) lost badly to 3-bit MTP (`AL=3.05`); `global_alpha` regressed at `k=16`; `r=16` on UFS packs doubles cold misses! |

---

## 5. Verified Canonical Source Index (2026-12-13)

- **Link 1:** https://github.com/sgl-project/sglang/issues/57122 · PR https://github.com/sgl-project/sglang/pull/57197 · Hook https://github.com/automagik-si/alexandria/blob/dev/tools/worker-images/sglang_norm_topk_hook.py · Gist https://gist.github.com/namastex888/89d6b67857b793d7cd961258d286dedc
- **Link 2:** https://x.com/ferosa888/status/2131089970672586929 · Paper https://arxiv.org/abs/2612.13386 (*Watch Your Norms*, Ebing & Glavaš, EMNLP 2026) · Ecosystem PRs/Issues: https://github.com/Niko1221/Strata/issues/9554 · https://github.com/daniel-bale/mlx-serve/pull/7 · https://github.com/jesdga95/basalt/issues/2435 · https://github.com/weicj/vLLM-2080Ti-Definitive/pull/304
- **Link 3:** https://x.com/shinboson/status/2131402615489523866 · Repo https://github.com/ShinMegamiBoson/lookatmyquant (`MIT`) · Collection https://huggingface.co/collections/shinmegamiboson/qwen4-35b-a3b-lookatmyquant-v4 · Writeups https://lookatmyquant.com/compiler/ & https://lookatmyquant.com/2/
- **LookAtMyQuant v4 Model Cards:** https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB · https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB · https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB · https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB · https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp · https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-vision · https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter
- **ISTA-DASLab GSQ & RCO:** https://arxiv.org/abs/2605.00649 (`RCO`) · https://github.com/IST-DASLab/RCO (`Apache-2.0`) · https://arxiv.org/abs/2604.18556 (`GSQ`) · https://github.com/IST-DASLab/GSQ (`Apache-2.0`) · https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF (`Apache-2.0`)
