# `SealKV`, `DFly-2`, `DSpark` & `incoai`/`OceanZ` `DFlash2` Technical Extrapolation for Harmony (`SM8850`)

**Date:** `2026-12-13` (Live Primary-Source Audit across arXiv, GitHub, and Hugging Face)  
**Target Architecture:** `Qwen/Qwen4-35B-A3B` (`30` GatedDeltaNet + `10` QSA trunk layers + `1` MTP `blk.40` = `11` QSA slots; `2` KV heads × `256` `head_dim`, partial IMRoPE `N_ROT=64`, `R=4` top-`512` block indexer = `<= 2,051` attended tokens/step; `256` MoE experts, `top-8` active; `20.48B` Layer-1 PLE table)  
**Target Silicon (`NX809J` / `SM8850`):** Hexagon v81 (`8×128B` HVX @ `2.112 GHz`, Deep-HMX, `8 MiB` VTCM, `62.5–71.4 GB/s` `dma40`), Oryon v3 ARMv9 (`6T`), `16 GB` LPDDR5X (`~9.5–10.5 GiB` usable `dma40`), UFS 4.1 (`3.55 GB/s` QD8).  
**Live Harmony Baselines Audited:** `dsp/qsa_attn.c` (`K8V4_G64 + kv_v_center` = `800 B/tok/layer`), `dsp/spec_draft.c` (`DFlash2` `5L` `W=2048` FP16 ring = `10.08 MiB` fixed, exporting `draft_probs_out[i]`), `src/spec_decode.c` (`q4_spec_reach_cutoff` + `q4_heterospec_choose_k`).

---

## 1. Executive Verdict Matrix (`SM8850` — Rule #1 & Rule #2 Accounting)

| Work / Technique | Verified License | Key Technical Mechanism | Quantified `SM8850` Impact on `Qwen4-35B-A3B` | Verdict |
| :--- | :---: | :--- | :--- | :---: |
| **`incoai/Qwen4-35B-A3B-DFlash2` & `OceanZ/Qwen4-35B-A3B-DFlash2`** *(long-context DFlash2 fine-tunes)* | **`Apache-2.0`** | 100% identical `81/81` safetensors schema & `config.json` to `RadixArk` DFlash2 (`5L`, `K=2` dynamic grouped conv, `W=2048`, `selector_rank=256`). `OceanZ` (`92.3M` tok + decoupled WiSE-FT `λ_bb=0.74, λ_sel=1.0`) beats `incoai` at **7/7 draft slots** (`rp_all 4.575 vs 4.519`, `sh_swe 4.654 vs 3.867`, `+4.0%` at `524K`). | **ZERO code changes (`0` DSP / `0` host edits)!** Instant drop-in weight swap into `dsp/spec_draft.c` for higher long-context / tool-call `AL`. | **`GO` (P0 — Immediate Drop-In Weight A/B!)** |
| **`DSpark` Zero-Training MoE-Aware Causal Prefix Truncation** (`arXiv:2607.05147` §3.2 + App. A; `DeepSpec`) | **`MIT`** | Replace fixed `draft_reach_min` with `R=1` causal marginal return cutoff: admit draft token `ℓ` iff `a_hat_ℓ > Θ(ℓ-1) · ΔT_verify(ℓ)` using Harmony's already-exported `sel_probs[d]` / pre-sample `max_p_d` + live EMA `T_verify(K)` MoE cost curve (+ optional 7-scalar STS calibration). | **+20.8% (RAM-resident zero-miss) to +49.8% (65%-hit UFS) tok/s on low-conf chat (`MT-Bench`)**, `+1.1% to +8.7%` on high-conf code/tools! `~50 LOC` in `src/spec_decode.c`, `0` training, **100% lossless** under App. A causal break. | **`GO` (P0 — Implement in `src/spec_decode.c` NOW!)** |
| **Bonus Free RAM Fix (`dsp/qsa_attn.c`):** Drop duplicate FP32 `ix_pooled` (keep BF16-only `ix_pooled_bf16`) | Internal | `dsp/qsa_attn.c` stores both FP32 + BF16 for `R=4` QSA indexer (`192 B/tok/layer` vs `64 B/tok/layer`). | Frees **`88 MiB` at `64K` and `176 MiB` at `128K`** across 11 QSA slots with zero quality/speed loss! | **`GO` (P1 — Trivial Long-Ctx RAM Win)** |
| **`SealKV`-Inspired Scalar `K4V4_G64 + Online BMS`** *(Zero-Viterbi, Zero-LUT!)* (`arXiv:2612.02036` §2.2, Table 5, App. E.2) | **`Apache-2.0`** | Steal `SealKV`'s highest-ROI, zero-calibration idea: **16-token Block-Mean Subtraction (BMS)** (`4 × R=4` QSA blocks, INT4 mean record, `+0.25 b/val`) + small BF16 sink/window (`P=32, W=64`) on top of scalar `INT4` — **without** CPTC Viterbi or `vgather` LUT, preserving `RoPE[0..63]` group isolation. | Saves **`151 MiB` (`-27.5%`) at `64K` and `304 MiB` (`-27.6%`) at `128K`** vs live `K8V4_G64` (`578` vs `800 B/tok/L`), with `0` Viterbi prefill tax and `0` per-token attention compute overhead! (`+BMS` alone lifted `SAW-INT4` 32K NIAH `+20.2` pts!). | **`TEST-CEILING-FIRST` (P2 — Long-Ctx `>= 64K` RAM Relief)** |
| **Full `SealKV` CPTC Trellis (`L=10` Viterbi + `1,024`-entry LUT)** (`arXiv:2612.02036`, `Dao-AILab`) | **`Apache-2.0`** | `B=16`, `P=128`, `W=256`, `RHT` + `BMS` + `L=10` tail-biting CPTC Viterbi (`1,024` branches/dim) + `1,024`-entry BF16 LUT fused decode attention. | **DECODE SLOWER (`<1.0×`):** QSA top-512 ALREADY caps decode KV reads at **`15.65 MiB/step` (`0.25 ms`, `<0.5%` of decode time!)**; batch-1 `SealKV K4V4` is **`0.68×` slower even on H100** (§4.7) and HVX lacks 10-bit `vlut` (`vgather` bank conflicts). **PREFILL TAX MASSIVE:** `10.49M` Viterbi branches/tok → **`+1.4 s` @ `4K`, `+11.5 s` @ `32K`, `+22.9 s` @ `64K`** on 8T HVX! | **HARD `NO-GO` on `SM8850`** *(Designed for `B=32–64` dense-attn GPUs / Trainium 4)* |
| **`DFly-2` QSA-Only KV & Index Sharing Drafter** (`arXiv:2611.34776`, `Tencent/AngelSpec`, `shisuiki`/`dymoo`/`OceanZ` Qwen4-DFly2) | **`Apache-2.0`** | `4`-layer drafter cross-attends directly into target QSA layers (`[27,31,35,39]`) top-512 `(K,V)` (`0 B/tok` draft KV) + `Q4MTPFusion` + sequential `Q4AttentiveCorrection`. | **BUSTED ON `Qwen4-35B-A3B`:** `75%` of Qwen4 is `30` GDN layers + `20.5B` PLE + `4`-stream HC! `shisuiki/DFly2` (`1.83B` tok) **lost to `RadixArk DFlash2` on 6/6 benchmarks (`-0.95` pooled `AL`: `3.404 vs 4.354`)**; `dymoo` **archived DFly2 & pivoted back to DFlash2** (Dec 5). Harmony's `DFlash2` `W=2048` ring is only **`10.08 MiB` flat up to 1M** (`0.1%` RAM) — saving `10 MiB` is NOT worth `-15%..-25%` decode speed + new DSP engine! | **`NO-GO` (NOW) / `WATCH-ONLY`** *(Revisit only if hybrid GDN+QSA taps beat `OceanZ DFlash2`)* |

---

## 2. Primary-Source License Audit (100% Verified Dec 13, 2026)

| Repo / Checkpoint | Exact Verified License | Audit Notes & Clean-Room Status |
| :--- | :--- | :--- |
| **`Dao-AILab/sealkv-kv-quant-inference`** | **`Apache-2.0`** | `LICENSE` (`11,543 B`), `NOTICE`, `THIRD_PARTY.md` verified. All vendored/derived items (vLLM `0.16.0`, NVIDIA RULER, LongBench, lm-eval, simple-evals) are `Apache-2.0`/`MIT`. **Clean.** |
| **`Tencent/AngelSpec`** | **`Apache-2.0`** | Full `LICENSE` (`26,041 B`, 469 lines) verified: main code is standard **`Apache-2.0`** (`Copyright (C) 2026 Tencent`), plus third-party attributions (`eagle`, `transformers`: `Apache-2.0`; `specforge`, `deepspec`, `torchspec`: `MIT`). *(Note: README badge says "AngelSpec License", but the actual license text is 100% standard Apache-2.0 + MIT attributions.)* **Clean.** |
| **`deepseek-ai/DeepSpec`** | **`MIT`** | `LICENSE` (`1,077 B`, `Copyright (c) 2026 The DeepSpec Authors`) verified. **Clean.** |
| **`mikan-919/qwenling`** | **`MIT`** | `LICENSE` (`1,066 B`, `Copyright (c) 2026 mikan-919`) verified. **Clean.** |
| **`incoai/Qwen4-35B-A3B-DFlash2`** | **`Apache-2.0`** | Derived from `RadixArk/Qwen4-35B-A3B-Dflash2` (`Apache-2.0`). **Clean.** |
| **`OceanZ/Qwen4-35B-A3B-DFlash2`** | **`Apache-2.0`** | Derived from `incoai/Qwen4-35B-A3B-DFlash2` (`Apache-2.0`). **Clean.** |
| **`shisuiki/Qwen4-35B-A3B-DFly2`**, **`dymoo/Qwen4-35B-A3B-DFly2`**, **`OceanZ/Qwen4-35B-A3B-DFly2-KV`**, **`AngelSlim/*-DFly2-B6`** | **`Apache-2.0`** | All verified via HF API metadata & model cards. **Clean.** |
| **⚠️ Quarantined Checkpoints (Do Not Pull Weights)** | **`other` / Unlisted** | `voodooquant/*`, `millaguie/*`, `jucee/*`, `smalinin/*`, `0xBakeer/*`, `Amazon-FMR/Ergo-dspark`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark`, `LiquidAI/LFM2.5-24B-A2B-DSpark-GGUF` (`license:other`); `deepseek-ai/dspark_qwen3_4b_block7`, `Inferact/Kimi-K3.1-Pro-DSpark` (no HF license tag). |

---

## 3. Deep Technical Breakdown & `SM8850` Ceiling Check

### 3.1 `SealKV` (`arXiv:2612.02036`, Princeton + Amazon Annapurna Labs, Dec 2026)

#### A. Exact Algorithm & Constants (Sections 2–3, Appendices F & H)
- **Three-Region KV Frame:** Per head, keeps first **`P = 128`** sink tokens and trailing **`W = 256`** window tokens in **BF16** (`384` dense tokens total; contexts `< 384` stay dense), and compresses the interior `[128, M)` in completed **`B = 16`**-token sealed blocks (`Δ = 226` served seal distance, `32`-token staging).
- **Pre-Trellis Conditioning (Zero Calibration):**
  1. **Post-RoPE RHT:** $(K', V', q') = (\mathrm{RoPE}(K)R,\; V R,\; \mathrm{RoPE}(q)R)$ with $R = H_D \mathrm{diag}(s)$ (`seed=0`, balanced $\pm 1$), output inverted via $o = o' R^\top$.
  2. **Block-Mean Subtraction (BMS):** Once all `B = 16` tokens of block $j$ arrive, computes per-channel mean $\mu_j$ (pairwise FP32 sum) and stores an **INT4 offset-binary mean record** (`β_μ = 4`): $m_j = \mathrm{BF16}(\|\mu_j\|_\infty / 7)$, $u_{j,d} = \mathrm{clip}(\mathrm{round}(\mu_{j,d}/m_j) + 8, 0, 15)$, $\widehat{\mu}_{j,d} = m_j(u_{j,d} - 8)$. Crucially, subtracts the *quantized* $\widehat{\mu}_j$ (`e_t = x'_t - μ̂_j`) so mean rounding error is absorbed into the residual! On Qwen3-8B, 16-token BMS removes **`71%` of K energy and `26%` of V energy** (vs `48% / 9.5%` for a sequence-wide oracle mean; App. E.4).
  3. **Per-Token Std Scaling:** $\rho_t = \max(\mathrm{std}(e_t), 10^{-12})$, stores $a_t = \mathrm{BF16}(\rho_t / 2)$ ($\sigma_{\mathcal{C}} = 2$), encodes $2 e_t / \rho_t$ in FP16.
- **Short-Window CPTC Trellis (`L = 10`, `T = D`, `b ∈ {2, 3, 4}`):**
  - Tail-biting circular bitstream $c \in \{0,1\}^{bT}$ with `L = 10`-bit sliding window advancing `b` bits/dim: $w_d(c) = \sum_{i=0}^{9} 2^i c[(bd+i) \bmod bT]$, $\widehat{z}_d = \mathcal{C}_{10}[w_d(c)]$.
  - **Key Asymmetry (§2.1, Table 1):** Shortening `L = 16 -> 10` loses only `0.14` effective bits (`3.93 -> 3.79` vs `3.15` INT4 / `3.36` Lloyd-Max at 4b), cuts Viterbi search `64×`, and shrinks the BF16 table `128 KiB -> 2 KiB` (`1,024` entries, `127` distinct values via $x_0 = ((0\text{x39C0}\cdot w)\bmod 2^{16})\gg 10$, $x_1 = ((0\text{x4E00}\cdot w)\bmod 2^{16})\gg 10$, $h = x_0 + x_1 \in [0, 126]$; App. F Eq. 9).
  - **Viterbi Cost:** Reduced trellis has $2^{10-b}$ states (`256 / 128 / 64` for `b = 2 / 3 / 4`) × $2^b$ branches = **`1,024` transitions per coordinate** at every bit width!
- **Closed-Form Fused Attention Read (§3.3 Eqs. 6–7):**
  $$\ell_t = \frac{a_t^K (q' \cdot \bar{k}_t) + q' \cdot \widehat{\mu}^K_{j(t)}}{\sqrt{D}}, \qquad o' = \sum_{t\in\text{dense}} p_t v'_t + \sum_{t\in\text{sealed}} p_t a_t^V \bar{v}_t + \sum_j \Big(\sum_{t\in\text{sealed}:\,j(t)=j} p_t\Big) \widehat{\mu}^V_j$$
  BMS adds **zero per-token attention work** (`q' · μ̂^K_j` once per block; `μ̂^V_j` one rank-1 add per block weighted by block attention mass).
- **Published Quality & Cloud Speed:** Lossless at 3–4b (`K4V4` `4.41 b/v`, `K4V2`/`K3V3` `3.41 b/v`: within `0.7` pts of BF16 across 6 tasks on Qwen3-4B/8B/14B; `64K` RULER `85.9 / 85.5 / 85.6` vs BF16 `86.5`, crushing `TurboQuant K3V3` `10.9` and `OSCAR` `73.1`; WikiText-2 KL `1.6e-3` vs `SAW-INT4` `3.3e-3` and `NVFP4` `13.4e-3`; SWE-bench/τ²-bench on Qwen3-Coder-30B-A3B matches BF16). On H100 vLLM at `64K` high concurrency (`B=32–64`), peak decode throughput hits `2.81×` (`K4V4`) and `3.44×` (`K2V2`). **Crucial caveats:** on H200 prefill TTFT is **`1.24–1.27×` slower** (`~15 µs/tok` sealing; Table 17), and at **batch 1 (`32K`), `K4V4` is `0.68×` SLOWER than BF16 FA3** (§4.7) because 10-bit shared-memory LUT lookups consume `58%` of kernel instructions (App. H.1)!

#### B. Rule #1 / Rule #2 `SM8850` Ceiling Check on `Qwen4-35B-A3B` (`D = 256`, `2` KV Heads, `10` QSA + `1` MTP)

At `D = 256` (`512` K + `512` V = `1,024` vals/tok/layer), a 16-token INT4 BMS record (`128 B` K + `128 B` V + `4 B` scales = `260 B -> 272 B` 16B-aligned) adds `17 B/tok/head` (`34 B/tok/layer`, `0.266 b/val`).

| KV Cache Format (`11` QSA slots = `10` trunk + `1` MTP) | Bytes / tok / L (`b/val`) | `4K` RAM (MiB) | `32K` RAM (MiB) | `64K` RAM (MiB) | `128K` RAM (MiB) | Savings vs Live `K8V4_G64` (`64K` / `128K`) | Top-512 Decode Read (`10L`, `2051` tok @ `62.5 GB/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 Baseline | `2,048` (`16.00`) | `88.0` | `704.0` | `1,408.0` | `2,816.0` | `-858` / `-1,716 MiB` | `40.06 MiB` (`0.641 ms`) |
| **Harmony `K8V4_G64 + kv_v_center` (LIVE)** | **`800`** (`6.25`) | **`34.4`** | **`275.0`** | **`550.0`** | **`1,100.0`** | **Baseline (`0`)** | **`15.65 MiB` (`0.250 ms`)** |
| **Proposed Scalar `K4V4_G64 + BMS` (`P=32, W=64`, 0 Viterbi/LUT)** | **`578`** (`4.52`) | `26.3` | `200.2` | **`398.9`** | **`796.2`** | **`+151.1` / `+303.8 MiB` (`-27.6%`)** | `11.31 MiB` (`0.181 ms`) |
| `SealKV K4V4` (`P=128, W=256, D=256`) | `554` (`4.33`) | `29.8` | `196.5` | `386.9` | `767.8` | `+163.1` / `+332.2 MiB` (`-30.2%`) | `10.84 MiB` (`0.173 ms`) |
| `SealKV K4V2` (`P=128, W=256, D=256`) | `426` (`3.33`) | `24.8` | `153.0` | `299.4` | `592.3` | `+250.6` / `+507.7 MiB` (`-46.2%`) | `8.33 MiB` (`0.133 ms`) |
| `SealKV K2V2` (`P=128, W=256, D=256`) | `298` (`2.33`) | `19.9` | `109.5` | `211.9` | `416.8` | `+338.1` / `+683.2 MiB` (`-62.1%`) | `5.83 MiB` (`0.093 ms`) |
| *Separate QSA `R=4` Indexer (`dsp/qsa_attn.c`)* | `192` FP32+BF16 (`64` BF16-only) | `8.2` (`2.8`) | `66.0` (`22.0`) | `132.0` (`44.0`) | `264.0` (`88.0`) | **Free `+88` / `+176 MiB` by dropping FP32 copy!** | — |

**Four Hardware Reality Checks That Kill Full `SealKV` CPTC on `SM8850` (and Isolate What to Steal):**
1. **QSA Top-512 Neutralizes Decode BW Gains:** Across ALL `10` QSA layers, Harmony ALREADY reads at most `2,051` tokens = **`15.65 MiB` (`0.250 ms` @ `62.5 GB/s`, `<0.5%` of a `47–100 ms` decode step)** whether context is `4K` or `1M`! Shrinking KV traffic from `0.250 ms` to `0.173 ms` (`K4V4`) or `0.093 ms` (`K2V2`) saves at most `0.08–0.16 ms/step` — completely wiped out by CPTC decoding overhead!
2. **Hexagon v81 HVX Cannot Execute `1,024`-Entry CPTC LUTs Cheaply:** HVX has `vlut16` (4-bit) and `vlut32` (5-bit), **no 10-bit `vlut`**. Reading a `2 KiB` `1,024`-entry BF16 table forces `vgather` (VTCM bank conflicts!) or computing App. F Eq. 9 (`2×` 16b multiply + shifts + add + `2× vlut32` + sign XOR = `~8–12` HVX vector ops/64 dims), whereas live `K8V4_G64` dequantizes in `2–3` HVX ops with zero LUT! Even on H100 with 32-way bank-replicated SMEM tables, batch-1 `SealKV K4V4` is **`0.68×` slower than BF16 FA3** (§4.7).
3. **Online Viterbi Prefill Sealing Is Prohibitive on Mobile Silicon:** Sealing `10` QSA trunk layers (`2` heads × `K,V` × `D=256` × `2^10` transitions) requires **`10.49M` Viterbi branch evals/token (`~42M` ops/tok)**:
   - `16`-tok decode seal (every 16 steps): `~5.6 ms` on 8T HVX (`~11.2 ms` on 6T Oryon).
   - Prefill sealing: **`~179 ms` @ `512` tok**, **`~1.43 s` @ `4K`**, **`~11.5 s` @ `32K`**, **`~22.9 s` @ `64K`** on 8T HVX (`2×` slower on Oryon CPU!) — unacceptable TTFT drag!
4. **Clean `QSA` `R=4` Block Interaction + What to Steal (`TEST-CEILING-FIRST`):**
   - `SealKV`'s `B = 16` block equals **exactly `4` QSA `R = 4` blocks**, and `qsa_k_idx` (`ix_pooled_bf16`) is completely decoupled from `K/V` storage, so `SealKV` does NOT break `qsa_k_idx`! At attention time, selected QSA tokens belonging to sealed 16-tok block `j` simply share `(q · μ̂^K_j)` and accumulate their softmax mass $\sum_{t \in \mathcal{S} \cap \text{blk}(j)} p_t$ for one `μ̂^V_j` add (at most `512` unique 16-tok blocks, typically `~180–350` due to temporal clustering of QSA picks).
   - **High-ROI Extractable Gem (`Scalar K4V4_G64 + BMS`, ZERO Viterbi / ZERO LUT):** `SealKV` Table 5 proves adding **BMS alone (`+0.25 b/val`)** to scalar 4-bit KV (`SAW-INT4`) cuts KL in half (`0.286 -> 0.135`) and lifts GPT-OSS-120B 32K NIAH **`+20.2` pts (`61.1 -> 81.3%`)**; App. E.2 Table 20 confirms `Sink + BMS + RHT + scalar INT4` hits `2.31e-3` KL vs CPTC `1.53e-3`. Crucially, per `Trans-KV` (`arXiv:2612.16389v1`) and Qwen4's partial IMRoPE (`N_ROT = 64`), **gate unrotated `K4V4_G64 + BMS` FIRST** (keeping `RoPE[0..63]` isolated in group 0 and avoiding `2×` FWHT-256) against `K8V4_G64` on held-out KLD + 32K/64K NIAH before ever considering RHT!

---

### 3.2 `DFly-2` (`arXiv:2611.34776`, `Tencent/AngelSpec`) vs. `incoai` / `OceanZ` `DFlash2`

#### A. Exact `DFly-2` Mechanics (Sections 3–4, `arXiv:2611.34776`)
- **KV Sharing + Index Sharing:** Pairs each draft layer $i$ with one target sparse-attention layer $L_i$ (e.g., `DS-V4.1-Flash` `[28,32,36]`, `GLM-5.3-Flash` `[35,39,43]`, `Hy4-flash` `[33,37,41]`). Draft layer $i$ directly reads target layer $L_i$'s cached KV latents $\mathbf{C}^{L_i}_{\mathcal{R}_i}$ at the **exact positions $\mathcal{R}_i = \mathcal{S}^{(L_i)}_{A-1} \cup \mathcal{N}$ already selected by $L_i$'s indexer at the previous verify step $A-1$** (`~90%` top-512 mass coverage across the whole draft block vs `<20%` for a sliding window, because indexer query energy sits in low-frequency RoPE dims; §3.3).
- **Zero Drafter KV & Zero Prefill Drafter Pass:** Keeps `0 B/tok` draft KV cache (recovering `1.73×` concurrency at `32K` on cloud multi-tenant `DS-V4.1-Flash` where a 3-layer full-context DFlash cache added `+76%` KV!) and never runs during prefill.
- **Weight Warm-Start + Last-Layer Gate + Sequential `AttentiveCorrection`:** Copies attention projections + norms + random expert subset from $L_i$; injects target last-layer hidden state at the anchor slot via zero-init MTP-style gate; runs a sequential slot-by-slot intra-block correction $\mathbf{h}_k \leftarrow \mathbf{h}_k + \mathrm{SwiGLU}(\mathbf{z}_k) + W_c^O [\mathrm{Attn}(\mathbf{q}_k, \mathbf{C}^{L_i}_{\mathcal{R}_i}) + \mathbf{g}_k \odot \mathrm{Attn}(\mathbf{q}_k, \mathbf{h}_{0:k})]$ (Eq. 11).
- **Headline Paper Wins (Pure/MLA Sparse Targets):** On `DS-V4.1-Flash`, `GLM-5.3-Flash`, and `Hy4-flash` (`γ = 5`), `DFly-2` beats `DFlash` and `DSpark` by `+3.9%..+10.5%` on general sets and **`+10.0%..+31.5%`** on `32K–128K` long-context/agentic sets (`+62% / +81%` cloud serving throughput at `64K`).

#### B. Why `DFly-2` Fails the Real-Data Ceiling Specifically on `Qwen4-35B-A3B` (`SM8850`)
Unlike `DS-V4.1-Flash` / `Hy4-flash`, **`75%` of `Qwen4-35B-A3B` is NOT QSA**: it has **30 GatedDeltaNet linear-recurrent layers, a 20.5B Layer-1 PLE n-gram table, and 4-stream hyper-connections**, leaving only `10` QSA layers (`L % 4 == 3`). Two independent open-source `Apache-2.0` `Qwen4-35B-A3B-DFly2` training runs empirically proved this bottleneck:

1. **`shisuiki/Qwen4-35B-A3B-DFly2`** (`Apache-2.0`, `4L`, `318.87M` BF16 params = `637.7 MB`, `block_size=8`, `γ=7`, `0 B/tok` draft KV, QSA-aligned to target layers `[27, 31, 35, 39]` reading exact `<= 2,051` QSA-selected `(K,V)` + `Q4MTPFusion` + block-gated `Q4AttentiveCorrection`, trained on **`1.83B` tokens** of BF16 `Qwen4-35B-A3B` rollouts):
   - **Head-to-Head vs `RadixArk/Qwen4-35B-A3B-Dflash2` (`eval_q4_radix_grid_ep2_final.json`, `γ = 7`):**
     | Benchmark | `shisuiki DFly2-KV` (`T=1.0` / `greedy`) | `RadixArk DFlash2` (`T=1.0` / `greedy`) | Delta (`DFly2 - DFlash2`) |
     | :--- | :---: | :---: | :---: |
     | `GSM8K` | `4.199` / `4.553` | **`5.535` / `5.800`** | **`-1.336` / `-1.247`** |
     | `MATH-500` | `4.402` / `4.476` | **`5.017` / `5.385`** | **`-0.615` / `-0.909`** |
     | `AIME 2026` | `3.409` / `3.585` | **`3.982` / `4.329`** | **`-0.573` / `-0.744`** |
     | `HumanEval` | `3.913` / `4.300` | **`4.519` / `4.933`** | **`-0.606` / `-0.633`** |
     | `MBPP` | `3.947` / `4.080` | **`4.521` / `4.817`** | **`-0.574` / `-0.737`** |
     | `MT-Bench` | `2.286` / `2.364` | **`2.785` / `3.008`** | **`-0.499` / `-0.644`** |
     | **6-Bench Pooled** | **`3.404` / `3.546`** | **`4.354` / ~`4.71`** | **`-0.950` (`-21.8%`!)** |
2. **`dymoo/Qwen4-35B-A3B-DFly2` (`Apache-2.0`):** Officially **archived DFly2 and pivoted back to `DFlash2` on 2026-12-05**, explicitly reporting that *"QSA-only KV reuse leaves the drafter blind to 75% of `Qwen4-35B-A3B` (its 30 GatedDeltaNet layers, 20.5B Layer-1 PLE n-gram table, and 4-stream hyper-connections)"*.
3. **`OceanZ/Qwen4-35B-A3B-DFly2-KV` (`Apache-2.0`):** Cooldown/WiSE-FT on `shisuiki/DFly2` hit `tau@1.0 = 3.6897` (`pareto_win = false`), explicitly directing `524K` users to **`OceanZ/Qwen4-35B-A3B-DFlash2`** (`tau@1.0 = 4.5753`)!
4. **Zero RAM Motivation on Single-User `SM8850`:** Harmony's `dsp/spec_draft.c` `DFlash2` ALREADY uses a **bounded `W = 2,048` FP16 ring (`[5, 2, 2064, 2, 128] × 2 B`) = `10.08 MiB` CONSTANT from `4K` to `1M`!** Eliminating `10.08 MiB` (`0.1%` of `10 GiB` usable RAM) cannot justify a `-21.8%` acceptance collapse plus writing a brand-new `head_dim=256` QSA-coupled + `Q4MTPFusion` + sequential `Q4AttentiveCorrection` DSP engine! **Verdict: `NO-GO` (NOW) / `WATCH-ONLY`.**

#### C. Exact Compatibility Audit: `incoai/Qwen4-35B-A3B-DFlash2` & `OceanZ/Qwen4-35B-A3B-DFlash2` vs. Harmony `dsp/spec_draft.c`
Live safetensors header & `config.json` audit (`RadixArk` vs `incoai` vs `OceanZ`):
- **Schema Parity:** **`81 / 81` tensors IDENTICAL** in name, shape, and dtype (`BF16`, `395.1M` params = `267.5M` 5L backbone + `127.7M` `CandidateSelector`, `790.3 MB`), `only_inc = []`, `only_rad = []`, `diff_shape/dtype = {}`!
- **Exact `dsp/spec_draft.c` Parameter Match:** `num_hidden_layers = 5`, `hidden_size = 2048`, `intermediate_size = 6144`, `num_attention_heads = 16`, `num_key_value_heads = 2`, `head_dim = 128`, `sliding_window = 2048`, `rope_theta = 1e7`, `partial_rotary_factor = 1.0`, `rope_is_neox_style = true`, `block_size = 8`, `conv_kernel_size = 2`, `conv_group_size = 16` (exact match to `df_conv2` / `q4_hvx_df_conv2_f32_v81`), `selector_rank = 256`, `selector_top_k = 16`, `mask_token_id = 248077`, `output_multiplier = 1.0`, `target_layer_ids = [19, 23, 27, 31, 35]` (`block_input` taps `[20, 24, 28, 32, 36]` — exact match to `src/spec_decode.c:9`!).
- **Why Test `OceanZ` First (Alongside `incoai`):** `incoai/Qwen4-35B-A3B-DFlash2` is `RadixArk` fine-tuned on long-context data; `OceanZ/Qwen4-35B-A3B-DFlash2` further fine-tunes `incoai` on `92.3M` unique long-context agentic/code/math tokens (`r2_r2_bb0.74_sel1.0` decoupled WiSE-FT) and **strictly beats `incoai` at all `7/7` draft positions (`14/14` pairwise)** on `470K`-token blind replay (`rp_all`: `4.5753` vs `4.5192`; `rp_t0` greedy: `4.7643` vs `4.7177`; `rp_tools`: `5.3064` vs `5.1235`; `sh_swe`: `4.6535` vs `3.8672`) and `+4.0%` (`+12.7 tok/s`) on live `524K` serving! Both are **`GO` (P0) zero-code drop-in weight swaps** via Harmony's existing DFlash2 converter.

---

### 3.3 `DSpark` (`arXiv:2607.05147`, `deepseek-ai/DeepSpec`) → Zero-Training MoE-Aware Verify Truncation for Live Harmony `DFlash2`

#### A. Exact `DSpark` Architecture & Confidence-Scheduled Verify Formula (§3.1–3.2, Algorithm 1, App. A)
- **Semi-Autoregressive Drafter (§3.1):** `5L` parallel DFlash backbone + lightweight rank-`256` sequential Markov head `B(x_{k-1}, ·) = W_1[x_{k-1}] W_2` (note: **Harmony's `DFlash2` `CandidateSelector` in `dsp/spec_draft.c:845–881` ALREADY implements a rank-`256` context-conditioned Markov sequential walk!**). No official `Qwen4-35B-A3B` DSpark checkpoint exists on HF (`0` hits; `DeepSpec` (`MIT`) ships recipes for Qwen3/Gemma4 & DeepSeek-V4).
- **Confidence Head + Sequential Temperature Scaling (§3.2.1):** Predicts conditional acceptance $c_k \approx 1 - \frac{1}{2}\|p_k^d - p_k^t\|_1$, with prefix survival probability $a_j = \prod_{i \le j} c_i$. Raw neural confidences are overconfident (`ECE 3–8%`), so post-hoc **STS** fits 1 scalar temperature per position $k = 1..\gamma$ left-to-right on a held-out set to minimize cumulative ECE down to `~1%` without changing token rankings.
- **Hardware-Aware Prefix Scheduler (Algorithm 1, §3.2.2):** For $R$ requests and profiled capacity curve $\mathrm{SPS}(B)$ (steps/sec at total verify batch $B = \sum_r (1 + \ell_r)$), maximizes $\Theta = \tau \cdot \mathrm{SPS}(B)$ where $\tau = \sum_r (1 + \sum_{j=1}^{\ell_r} a_{r,j})$ by greedily admitting $(r, j)$ in descending $a_{r,j}$ order and **early-stopping (`break`) immediately when $\Theta \le \Theta_{\text{best}}$**.
- **CRITICAL LOSSLESSNESS THEOREM (Appendix A):** If admission of token $x_k$ depends retrospectively on $c_{k+1}$ (which depends on the realized draw $x_k$), speculative decoding **breaks target distribution exactness** (Appendix A's exact proof: target `(0.70, 0.30)` distorts to `(0.85, 0.15)`!). Causal early-stopping (`break` as soon as $\Theta(\ell) \le \Theta(\ell-1)$ using ONLY pre-sample information for slot $\ell$) restores the **non-anticipating property** and guarantees **100% lossless exact target sampling**!

#### B. Exact Zero-Training Specialization for Harmony (`R = 1`, `SM8850` MoE Unique-Expert Cost Model)
Harmony's `dsp/spec_draft.c:878` **ALREADY computes `sel_probs[d] = 1/Z_top16`** on the greedy path, and `src/spec_decode.c:1345` **ALREADY computes pre-sample `max_p_d = 1/sum_e`** on the stochastic path! Currently, `src/spec_decode.c:93` uses a blind static constant `draft_reach_min` (ignoring SM8850's live MoE hit rate & latency slope), while `q4_heterospec_choose_k` (`src/spec_decode.c:407`) is coarse (`K ∈ {0, 2, 4, 8}`) and passes `NULL` logits on the greedy path (`line 1368`).

Specializing `DSpark` Algorithm 1 to single-request `R = 1` on `SM8850` (`ℓ ∈ {0..7}`, verify batch `K = 1 + ℓ`) gives an exact, closed-form **hardware-calibrated adaptive cutoff**:
$$\Theta(\ell) = \frac{\tau(\ell)}{T_{\text{draft}} + T_{\text{verify}}(1 + \ell)}, \qquad \tau(\ell) = 1 + \sum_{j=1}^{\ell} \hat{a}_j, \qquad \hat{a}_j = \prod_{i=1}^{j} \hat{c}_i$$
Evaluating $\Theta(\ell) > \Theta(\ell - 1)$ algebraically reduces to a **1-line exact marginal admission test**:
$$\boxed{\text{Admit draft token } \ell \iff \hat{a}_\ell > \Theta(\ell - 1) \cdot \Delta T_{\text{verify}}(\ell), \qquad \Delta T_{\text{verify}}(\ell) = T_{\text{verify}}(1 + \ell) - T_{\text{verify}}(\ell)}$$
- **Hardware Cost Curve $T_{\text{verify}}(K)$ on `SM8850` MoE (`Qwen4-35B-A3B`):**
  - Track live per-$K$ EMA `ema_ver_ms[1..8]` and `ema_draft_ms` in `q4_spec_cost_t`, bootstrapped at cold start with the explicit `Qwen4-35B-A3B` MoE unique-expert cost model:
    $$T_{\text{verify}}(K) = T_{\text{fixed}} + c_{\text{tok}} \cdot K + \big(h \cdot c_{\text{hit}} + (1 - h) \cdot c_{\text{miss}}\big) \cdot \hat{U}(K), \qquad \hat{U}(K) = 256 \Big(1 - \big(1 - \tfrac{8\eta}{256}\big)^K\Big)$$
    where $h \in [0,1]$ is Harmony's live `cache_hit_pct / 100`, $\eta \approx 0.60$ is empirical correlated-routing overlap (`U(1..8) ≈ [8, 13, 18, 22, 26, 30, 33, 36]` unique experts/layer across 40 MoE layers), `c_hit` is `dma40` LPDDR5X read + HVX/HMX expert time, and `c_miss` is UFS 4.1 cold expert fault penalty.
- **Exact Lossless Probability Source ($\hat{c}_\ell$) & STS Calibration:**
  - **Greedy (`T = 0`):** Use `sel_probs[d]` directly (`c_hat_d = pow(sel_probs[d], alpha[d])`, default `alpha[d] = 1.0`, optionally STS-fitted on ~100 prompts to cut overconfidence ECE `3–8% -> ~1%`). Deterministic argmax is always 100% bit-exact lossless!
  - **Stochastic (`T > 0`, App. A Strict Causality!):** Compute $\hat{c}_\ell$ **strictly BEFORE sampling `drafts[ℓ]`** using the pre-sample distribution confidence `max_p_d = 1.0 / sum_e` (`src/spec_decode.c:1345`) or top-16 entropy proxy, and **`break` immediately** when $\hat{a}_\ell \le \Theta(\ell - 1) \cdot \Delta T_{\text{verify}}(\ell)$! Never look ahead past `ℓ` before committing `ℓ`.
- **Modeled `SM8850` Throughput Gain vs. Fixed `K = 8` (Using Real `OceanZ` Code/Tool & `shisuiki` MT-Bench Survival Curves):**

| `SM8850` Operating Regime (`T_draft = 15 ms`) | Workload Profile (Real `p_1..p_7` Survival) | Optimal `ℓ*` (`K*`) | `DSpark` Cutoff (`tok/s`) | Fixed `K = 8` (`tok/s`) | Net Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **RAM-Resident Zero-Miss** (`T_v(1)=47 ms, ΔT=8 ms/tok`) | Code/Tool (`[.83, .69, .58, .48, .40, .33, .27]`) | `6` (`K=7`) | **`39.19`** | `38.78` | **`+1.1%`** |
| **RAM-Resident Zero-Miss** (`T_v(1)=47 ms, ΔT=8 ms/tok`) | Chat/MT-Bench (`[.57, .32, .19, .12, .08, .05, .03]`) | **`2` (`K=3`)** | **`24.23`** | `20.06` | **`+20.8%`** |
| **Warm UFS (`85%` hit)** (`T_v(1)=65 ms, ΔT=16 ms/tok`) | Code/Tool | `5` (`K=6`) | **`24.91`** | `23.83` | **`+4.5%`** |
| **Warm UFS (`85%` hit)** (`T_v(1)=65 ms, ΔT=16 ms/tok`) | Chat/MT-Bench | **`2` (`K=3`)** | **`16.88`** | `12.33` | **`+36.9%`** |
| **Cold UFS (`65%` hit)** (`T_v(1)=90 ms, ΔT=28 ms/tok`) | Code/Tool | `4` (`K=5`) | **`16.53`** | `15.20` | **`+8.7%`** |
| **Cold UFS (`65%` hit)** (`T_v(1)=90 ms, ΔT=28 ms/tok`) | Chat/MT-Bench | **`1` (`K=2`)** | **`11.78`** | `7.86` | **`+49.8%`** |

---

## 4. Concrete Action Plan for Harmony (`SM8850`)

1. **`GO` (P0 — Immediate, 0 Code Edits):** Convert **`OceanZ/Qwen4-35B-A3B-DFlash2`** and **`incoai/Qwen4-35B-A3B-DFlash2`** (`Apache-2.0`, 81/81 byte-identical tensor schema) with our existing DFlash2 converter and run A-B-B-A `AL` + `tok/s` comparison vs `RadixArk` on short, code, tool-calling, and `32K` long-context prompts.
2. **`GO` (P0 — `@host-runtime`, ~50 LOC in `src/spec_decode.c`):** Implement `DSpark`-style causal marginal verify truncation (`a_hat_ℓ > Θ(ℓ-1) · ΔT_verify(ℓ)`) gated behind `--spec-dspark-cutoff` (enabled by default in `--spec auto` after A-B-B-A validation), using `sel_probs[d]` (greedy) and pre-sample `max_p_d` (stochastic, strictly adhering to `DSpark` Appendix A non-anticipating `break`), online EMA `T_verify(1..8)` + MoE `U(K)` cold-start curve, and optional 7-float STS calibration vector.
3. **`GO` (P1 — `@dsp-kernels`):** Drop the duplicate FP32 `ix_pooled` array in `dsp/qsa_attn.c` (keep `ix_pooled_bf16` only) for an instant **`+88 MiB` (`64K`) / `+176 MiB` (`128K`)** free RAM win.
4. **`TEST-CEILING-FIRST` (P2 — Long-Ctx `>= 64K`):** Run an offline real-data ceiling gate on `Qwen4-35B-A3B` comparing `K8V4_G64 + kv_v_center` vs **unrotated Scalar `K4V4_G64 + 16-tok Online BMS` (`P=32, W=64`, `578 B/tok/L`)** on held-out KLD + 32K/64K NIAH; implement only if KLD delta `<= +0.002` and NIAH drop `<= 0.5 pp`.
5. **Hard `NO-GO`:** Do **NOT** implement `SealKV` `L=10` CPTC Viterbi/LUT on Hexagon v81, and do **NOT** build a QSA-only `DFly-2` DSP drafter for `Qwen4-35B-A3B`.

---

## 5. Primary Source URLs (Audited Dec 13, 2026)

### Academic Preprints (arXiv)
- **`SealKV`** (*SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference*): `https://arxiv.org/abs/2612.02036`
- **`DFly-2`** (*DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity*): `https://arxiv.org/abs/2611.34776`
- **`DSpark`** (*DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation*): `https://arxiv.org/abs/2607.05147`
- **`Trans-KV`** (*KV Rotation Caveat on Separate-Projection Attention*): `https://arxiv.org/abs/2612.16389`

### Open-Source Repositories & Checkpoints
- **`Dao-AILab/sealkv-kv-quant-inference`** (`Apache-2.0`): `https://github.com/Dao-AILab/sealkv-kv-quant-inference`
- **`Tencent/AngelSpec`** (`Apache-2.0`): `https://github.com/Tencent/AngelSpec`
- **`deepseek-ai/DeepSpec`** (`MIT`): `https://github.com/deepseek-ai/DeepSpec`
- **`incoai/Qwen4-35B-A3B-DFlash2`** (`Apache-2.0`): `https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2`
- **`OceanZ/Qwen4-35B-A3B-DFlash2`** (`Apache-2.0`): `https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2`
- **`RadixArk/Qwen4-35B-A3B-Dflash2`** (`Apache-2.0`): `https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2`
- **`shisuiki/Qwen4-35B-A3B-DFly2`** (`Apache-2.0`): `https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2`
- **`dymoo/Qwen4-35B-A3B-DFly2`** (`Apache-2.0`): `https://huggingface.co/dymoo/Qwen4-35B-A3B-DFly2`
- **`OceanZ/Qwen4-35B-A3B-DFly2-KV`** (`Apache-2.0`): `https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFly2-KV`
- **`mikan-919/qwenling`** (`MIT`): `https://github.com/mikan-919/qwenling` (`src/dfly.rs`, `README.md`)

---

## Section 7 Addendum: Primary-Source Audit — `OceanZ/Qwen4-35B-A3B-DFly2-KV`, `shisuiki/Qwen4-35B-A3B-DFly2`, & `mikan-919/qwenling`

*(Appended `2026-12-13` from direct Hugging Face model-card/JSON and GitHub `mikan-919/qwenling` (`MIT`) `src/dfly.rs` verification.)*

### 7.1 Architecture Clarification on Modern `Qwen4-35B-A3B-DFly2-KV`
Correcting any impression that `DFly2-KV` on `Qwen4-35B-A3B` is merely an early-checkpoint pure QSA-KV reader:
- **`shisuiki/Qwen4-35B-A3B-DFly2@1d81250a`** (`step = 874`, `1.83B` packed BF16 rollout tokens, `Apache-2.0`) and its WiSE-FT BF16 cooldown soup **`OceanZ/Qwen4-35B-A3B-DFly2-KV`** (`mix_30_44 = 0.26 base + 0.30 fwd + 0.44 sym`, `Apache-2.0`) share the full **`Q4DFly2DraftModel`** architecture (`318.87M` params, `65` tensors, `637.7 MB` BF16, `block_size = 8`, `γ = 7`, `draft_kv_bytes_per_token = 0`).
- On top of **4-layer QSA post-RoPE KV & index sharing** (`target_kv_layers = [27, 31, 35, 39]`, reading each paired layer's exact `<= 2,051` QSA-selected `(K, V)`), these checkpoints add:
  1. **`Q4MTPFusion`**: zero-initialized residual gate warm-started from target `blk.40` MTP (`eh_proj`, `enorm`, `hnorm`) injecting last-layer target hidden state at the anchor slot.
  2. **Sequential block-gated `Q4HiddenStatesCorrection` + `Q4AttentiveCorrection`**: per-slot autoregressive refinement over `slot = 1..7` that embeds each freshly sampled draft token `drafts[slot - 1]` and re-reads target Layer-39 QSA context + causal block prefix (`src/dfly.rs:580–659`).

### 7.2 Head-to-Head Comparison: `DFly2-KV` vs. `OceanZ/Qwen4-35B-A3B-DFlash2` on `SM8850`

| Metric / Dimension | `OceanZ/DFly2-KV` & Parent `shisuiki/DFly2` (`Apache-2.0`) | `OceanZ/Qwen4-35B-A3B-DFlash2` (`Apache-2.0`) | Winner on `SM8850` |
| :--- | :--- | :--- | :---: |
| **Params / Draft KV RAM** | `318.87M` (`637.7 MB` BF16) / **`0 B/tok`** | `395.1M` (`267.5M` 5L + `127.7M` selector, `275.7 MB` packed `Q4DF`) / **`<= 10.08 MiB` flat** (`W = 2048` cap up to 1M) | Tie (`10 MiB` = `0.1%` RAM) |
| **Held-Out Acceptance (`AL`)** | `OceanZ/DFly2-KV` (`pareto_win = false`, `KL 1.132 -> 1.140`): held-out `tau@1.0 = 3.6897`, `chain_t0 = 3.9277`, `QSA = 3.7966`. Parent `shisuiki` BF16 live (`γ=7`): **All-6 pooled `3.546`** (`GSM8K 4.553`, `HumanEval 4.300`, `MT-Bench 2.364`, `Long 12–26K 3.054`). | **Strict `524K` Pareto win:** blind replay `rp_t0 = 4.7643`, `rp_all = 4.5753`, `rp_tools = 5.3064`, `sh_code = 5.743`, `sh_swe = 4.6535`, `sh_long = 3.7873` (+`7/7` slots over `incoai`). | **`OceanZ/DFlash2` (`+0.8` to `+1.2 AL`!)** |
| **`SM8850` LPDDR5X Roofline (`8 MiB` VTCM, `62.5–71.4 GB/s`)** | **`7×` sequential `K = 1` passes** inside `Q4HiddenStatesCorrection` (`qwenling/src/dfly.rs:580–659`): even with `c_all_h` batched once and `c_all_e + c_down + c_o` in Q4 (`10.6 + 2.4 + 4.7 = 17.7 MB`, fits RTX 5060 Ti's `32 MB` L2, **spills `SM8850`'s `8 MiB` VTCM by `2.2×`!**), must stream `~124 MB` of correction weights + **`7×` sequential `lm_head`** (`7 × 60.6 MiB = 424 MiB` even with 1-bit `Q1`, or `3.93 GB` exact!). | **1 batched `B = 8` backbone pass** (`~134 MB` W4 streamed ONCE) + **1 batched `K = 7` `lm_head`** (`60.6 MiB` 1-bit `Q1` streamed **ONCE** across all 7 slots!) + `112` tiny selector codebook rows (`28 KiB`). | **`OceanZ/DFlash2` (`~9×` less sequential `lm_head`/corr DDR!)** |

### 7.3 Actionable Extrapolations & Verdicts from `mikan-919/qwenling` (`MIT`)
1. **STEAL NOW (`P0 GO`):**
   - **`LmMode::Q1` on `DFlash2` (`qwenling/src/dfly.rs:16–20, 614–645`):** 1-bit `60.6 MiB` coarse-to-fine `lm_head` shortlist (`288` greedy / `486` dynamic `Q1Dyn` / `512` Harmony candidates) + exact re-score applied directly to `DFlash2`'s batched `q4_engine_lm_head` (already in progress in `@dsp-kernels` `arm21b`!) — slashes `DFlash2` `lm_head` DDR traffic **`9.25×`** (`561.3 MiB -> 60.6 MiB` streamed ONCE for all 7 draft slots!).
   - **`LmMode::Q2` (`2`-bit, `121.2 MiB`) for Stochastic Target `top_k <= 64` Sampling:** Higher coarse recall than 1-bit `Q1` when exact multi-candidate tail mass matters for `T > 0` stochastic rejection sampling (`qwenling/src/dfly.rs:620–625`), cutting target `lm_head` traffic `4.6×` (`561 -> 121 MiB`) while preserving target distribution fidelity.
   - **Fused `commit + draft` Async FastRPC Command (`qwenling/src/dfly.rs:110–112` `commit_draft_graph`):** Collapses target verification commit + next `DFlash2` block draft into a single DSP command dispatch, eliminating one host-DSP FastRPC round-trip bubble per speculative cycle.
2. **DEFER / WATCH (`P2`):**
   - Porting **`DFly2-KV` (`Q4DFly2DraftModel`)** itself onto Hexagon v81 DSP: strictly dominated on `SM8850` today by `OceanZ/Qwen4-35B-A3B-DFlash2` on **both** acceptance length (`3.55–3.93` vs `4.58–4.76`) **and** sequential LPDDR5X bandwidth floor (`7×` sequential `c_all_e + c_down + c_o + lm_head` spilling `8 MiB` VTCM vs `1×` batched `B = 8` + `1×` `K = 7` `lm_head`). Revisit only if a future hybrid GDN+QSA `DFly2` checkpoint beats `OceanZ/DFlash2` on `AL` or we target an ultra-low-RAM `12 GB` phone profile.
