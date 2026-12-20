<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Harmony Contributors
-->

# Harmony V6 Phase-2 Specification: Sustained `> 100 tok/s` Lossless Decode on `SM8850` (`Qwen4-35B-A3B`)

**Status:** Phase-2 Architectural Specification & Mandatory Rule #1 Feasibility Gate  
**Target Model:** `Qwen/Qwen4-35B-A3B` (`Harmony V6-B` `v6_b_sweet_spot_locked`: `40L` trunk [`30` GDN + `10` QSA], `256E` top-8 MoE, `100%` RAM-resident `10.22 GiB` Tier-1+Tier-2, `0%` UFS MoE misses, `SPLIT_W6_hi2` lossless `lm_head`, `-527.3 MiB/tok` active `B=1` DDR vs `V5-A`, `-8.60%` net KL)  
**Target Silicon:** Snapdragon 8 Elite Gen 5 (`SM8850`: Hexagon `v81` `8×128B` HVX @ `2,112 MHz` + Deep-HMX `54.8 TOPS` INT8 / `27.41 TFLOPS` FP16 @ `1,785 MHz` + `8.00 MiB` VTCM, `75.36 GB/s` 32-bit `uDMA srcbypass=1`, `62.46 GB/s` 40-bit `dma40 desc_type=10`)  
**Exactness Invariant:** **100% Lossless (`0.0` Total-Variation Distance)** — bit-identical greedy output and mathematically exact rejection sampling at `T > 0`. Zero lossy expert-dropping (`MoE-Spec`) in default paths.  
**License Hygiene:** Strictly `Apache-2.0` / `MIT` clean-room math and architectures.

---

## 0. Executive Summary & Rule #1 GO / NO-GO Verdicts

Applying **Rule #1 (Real-Data Ceiling First)** and **Rule #2 (Full-System Silicon Accounting)** to `Harmony V6-B` on `SM8850` exposes three sharp engineering truths that govern the path to sustained `> 100 tok/s` single-stream decode:

1. **`V6-B` + `v2.0` (`SPLIT_W6_hi2` + `OceanZ/DFlash2` `K=8`) ALREADY Crosses `100 tok/s` on Code/Math — and Crosses `100 tok/s` *Pooled* With One Trivial `32K` Draft-Vocab Trim (`0 B` Extra RAM):**
   - `V6-B` cuts single-token active DDR by **`-527.3 MiB/tok`** (`2,094.1 → 1,566.9 MiB`, `22.68 ms` raw DDR floor / `26.60 ms` realistic `v2.0` = **`37.6–41.9 tok/s` with ZERO speculation**).
   - Adding `v2.0` `DFlash2` (`FTQ1-t4 HMX20` `133.0 MiB` + `10.0 MiB` ring + `143.4 MiB` `SPLIT_W6_hi2` draft head = `286.4 MiB`) reaches **`97.8 tok/s` pooled (`107.7` peak)**, **`123.2 tok/s` code**, **`124.4 tok/s` math**, and **`58.9 tok/s` chat/prose**.
   - **Immediate `v2.0+` Quick Win (`GO — P0`):** Restricting ONLY the *draft* `lm_head` scan to the top-`32,768` frequent tokens (`18.0 MiB` `hi2` + `1.0 MiB` rerank = `19.0 MiB` vs `143.4 MiB`, 100% lossless since the target verifies full `248,320` vocab) saves **`-124.4 MiB` (`-1.92 ms/step`)**, lifting `K=8` chain to **`101.8 tok/s` pooled (`112.1` peak)** and **`128.4–129.8 tok/s` code/math** with zero new weights.

2. **VTCM-Resident `Astra Tier-0` (`<= 4.00 MiB` inside Hexagon `v81` `8 MiB` VTCM) — SPLIT VERDICT:**
   - **As a Standalone Replacement for `DFlash2` (`Astra-Shortlist`, inspired by ALDRISE V8's `3.19 MiB` L2 `Spancast`):** **HARD `NO-GO`.**
     - *Amdahl Proof:* Unlike small dense models on `273–936 GB/s` GPUs (where target verify is `5–8 ms` and a `4.4 ms` draft is `40–50%` of the step), `SM8850` `V6-B` `K=8` target verify takes **`42.1 ms` (`90.5%` of the step)** while `DFlash2(32K)` takes only **`2.50 ms` (`5.6%`)**. Cutting draft latency to `0.45 ms` (`0 B` DDR) saves at most **`-2.05 ms` (`-4.6%`)** vs `DFlash2(32K)` (or `-3.97 ms` / `-8.5%` vs `DFlash2(hi2)`). Thus a standalone VTCM drafter MUST hit **`>= 91.5%–95.4%` of `395M`-param `248K`-vocab `OceanZ/DFlash2`'s `AL`** just to break even — mathematically impossible for a `<= 4.00 MiB` (`~7M`-param, `4K`-vocab) model (`AL` collapses `-35% to -55%`, especially on Arabic/CJK/identifiers, causing a **net `-30% to -45%` slowdown**).
   - **As a Zero-DDR Tree Expander + Carry/SAM Router + Mid-Trunk Pruner (`Astra-Tree`, `<= 3.88 MiB` pinned in VTCM `[4.00..8.00 MiB)`):** **`CONDITIONAL GO` (P1 — Rule #1 Gated).**
     - Runs in **`0.32–0.38 ms`** (`0 B` DDR) on top of `DFlash2`'s already-computed `7 × 16` rank-256 `CandidateSelector` outputs, assembling an `Arbora`/`SpecFit`-optimal `K = 8..12` tree (`+15–25%` lossless `AL`) while reserving `[0..4.00 MiB)` for **zero-eviction** target whole-expert ping-pong (`2 × 1,600 KiB` fits 100% of `V6-B` trunk experts `<= 1,537 KiB`!).
     - **Strict VTCM Cap Correction:** The safe zero-eviction cap is **`4.00 MiB` (`4,096 KiB`), NOT `4.50 MiB`** (`4.50 MiB` starves `2 × 1,537 KiB` whole-expert ping-pong + `768 KiB` decode HMX/HVX scratch).

3. **1-Cut Early Tree Pruning at QSA Boundary (`L16` / `L20` — NOT Blind `L12`!) — `CONDITIONAL GO` (THE KEY THAT UNLOCKS WIDE `K=12..16` TREES ON `256E` MoE!):**
   - **100% Lossless (`0-TV`) Proof:** Pruning dead candidate subtrees mid-trunk under the **Ancestor-Closed Subtree Invariant** NEVER alters surviving nodes' target logits, requires **zero re-verification**, and preserves exact GDN recurrent state via accepted-prefix replay.
   - **Why Wide `K=12` Trees FAIL Without Pruning:** Expanding `K = 8 → 12` on `256E` MoE adds `+367 to +489 MiB` of unique routed experts (`+7.7 to +9.8 ms/step`), wiping out `100%` of `Arbora`'s `+18%` `AL` gain (`101.8 → 100.7 tok/s` pooled, `61.2 → 59.9 tok/s` chat!).
   - **What 1-Cut Pruning Unlocks:** Pruning `K = 12 → 5` right after QSA Layer 15 (`L16` boundary, `60%` MoE left) or QSA Layer 19 (`L20` boundary, `50%` MoE left — the exact first `DFlash2` tap!) eliminates **`404.5–539.3 MiB` of MoE reads (`-8.32 to -10.67 ms/step`)** using a **`0.50 MiB` VTCM-resident probe (`0 B` DDR, `0.12 ms`)**, lifting **`V6-B` sustained decode to `115.6–116.9 tok/s` pooled (`127–129` peak), `146–149 tok/s` code/math (`161–164` peak), and `69.4–70.5 tok/s` open chat/prose (`76–77` peak)** — provided empirical false-prune `AL` loss stays **`< 4%` at `L16` (or `< 2.5%` at `L20`)**!

| Component / Proposal | DDR / Step | VTCM Footprint | Latency Delta | Exactness | Rule #1 Verdict & Hard Gate |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`V6-B` + `SPLIT_W6_hi2` + `DF2-32K` (`K=8` chain)** | `-124.4 MiB` vs `hi2` | `0 B` new | `-1.92 ms` | **100% Lossless** | **`GO (P0)`** — hits `101.8 tok/s` pooled immediately! |
| **Standalone `Astra Tier-0` replacing `DFlash2`** | `-162..286 MiB` | `3.50 MiB` | `-2.05..-3.97 ms` | Lossless | **HARD `NO-GO`** — needs `>= 91.5–95.4%` of `DFlash2` `AL`; `4K`-vocab caps at `~45–55%`. |
| **Hybrid `Astra-Tree` (`Arbora` + `SAM`/`Carry` router)** | **`0 B`** | **`3.88 MiB`** (`<= 4.00 MiB`) | `+0.35 ms` | **100% Lossless** | **`CONDITIONAL GO (P1)`** — must yield `>= +5%` net `AL` at `K=8` or `>= +15%` at `K=12` (paired w/ 1-Cut). |
| **1-Cut Early Tree Pruning (`L16` or `L20`, `12→5`)** | **`-405..-539 MiB`** MoE | `0.50 MiB` (inside `Astra`) | **`-8.3..-10.7 ms`** | **100% Lossless (`0-TV`)** | **`CONDITIONAL GO (P1)`** — offline `V6-B` trace gate: `FP_loss < 4.0%` @ `L16` (or `< 2.5%` @ `L20`, `< 6.0%` @ `L12`). |

---

## 1. VTCM-Resident `Astra Tier-0` Speculative Architecture (`<= 4.00 MiB` Inside Hexagon `v81` `8 MiB` VTCM)

### 1.1 Exact `8.00 MiB` Hexagon `v81` VTCM Audit & Zero-Eviction Partition Proof

Inspecting `dsp/vtcm_mgr.c:87–201` and `dsp/q4_dsp_internal.h:187–438` shows how Harmony currently maps `8,192 KiB` (`8.00 MiB`) VTCM:
- **Permanent Pinned Core (`[0 .. 96 KiB)`):** IQ LUTs (`36 KiB`) + HMX bias blocks (`2 KiB`) + Benes permute tables (`2 KiB`) + reserved uDMA area (`16 KiB`) + per-thread pinned scratch (`40 KiB`).
- **Prefill Overlays (`[96 .. 8,192 KiB)` = `8,096 KiB`):**
  - `Mode A2` (`INT8 Deep-HMX` prefill, `K=64..128`): `2 × 2,176 KiB` `wgt_raw` + `2,560 KiB` crotons + `64 KiB` bias + `512 KiB` epilogue + `608 KiB` workers = **`8,096 KiB` (`100.0%` full)**.
  - `Mode A` (`MoE` general): `2 × 2,176 KiB` `expert_buf` + `2,432 KiB` scratch = **`6,784 KiB` (`1,312 KiB` free)**.
  - `Mode B` (`GDN` prefill): `2,048 KiB` `s_tile` + `1,024 KiB` `wy_scratch` + `2 × 1,024 KiB` `wgt_buf` + `1,024 KiB` `act` + `784 KiB` `hmx` + `1,168 KiB` `conv` = **`8,096 KiB` (`100.0%` full)**.

**Why `4.50 MiB` Causes Eviction/Split Penalties — and Why `4.00 MiB` (`4,096 KiB`) Is the Exact Zero-Contention Ceiling:**
Measured directly on the real `V5-A` / `V6-B` trunk (`10,240` experts in `Qwen4-35B-A3B-Harmony-V5A_fitq_10g_ac.q4rm`):
- Largest routed trunk expert (`t4` `gate+up+down`): **`1,536.9 KiB`** (`t2 = 790.5 KiB`, `t2p5 = 1,004.1 KiB`, `t3 = 1,191.3 KiB`).
- Whole-expert double-buffered `uDMA` ping-pong (`expert_buf[0]` || `expert_buf[1]`) therefore requires **`2 × 1,600 KiB = 3,200 KiB`** (`100%` whole-expert residency on ALL `10,240` `V6-B` trunk experts — zero per-matrix DMA splitting!).
- At **decode (`K <= 16`)**, active scratch shrinks dramatically vs `K = 64..128` prefill:
  - `x_moe[16, 2048]` FP32 = `128 KiB`, `y_moe[16, 2048]` FP32 = `128 KiB`, `inter[16, 512]` FP32 = `32 KiB`, `HMX W8A8` decode crotons (1 `32`-row tile) + bias + `8T` workers = `480 KiB` → **`768 KiB` total**.
  - During `GDN` (`30L`) and `QSA` (`10L`) decode (`K <= 16`), `wy_scratch = 0` (no `BT=64` prefill WY solve!), so `GDN` (`s_tile` `2,048 KiB` + `2 × 512 KiB` dense tile + `128 KiB` conv = `3,200 KiB`) and `QSA` (`2 × 1,024 KiB` KV + `2 × 512 KiB` dense tile + `128 KiB` idx = `3,200 KiB`) **alias cleanly inside the exact same `[96 .. 4,064 KiB)` Decode Arena!**
- **Total Target Decode Working Footprint = `96 + 3,200 + 768 = 4,064 KiB` (`3.969 MiB`)!**
- Attempting a `4.50 MiB` (`4,608 KiB`) VTCM drafter leaves only `3,488 KiB` (`< 3,200 + 768 = 3,968 KiB`), forcing `expert_buf` down to `1,360 KiB` and breaking whole-expert ping-pong on all `574` `t4` experts (plus `blk.40` `1,728 KiB` MTP experts!). Locking the **`Astra` partition to `[4,096 .. 8,192 KiB)` = exact `4,096 KiB` (`4.00 MiB`)** preserves **100% whole-expert ping-pong with `0` evictions and `0` contention** across all 40 trunk layers!

```mermaid
flowchart LR
    subgraph VTCM["Hexagon v81 8.00 MiB VTCM (Decode Mode, K <= 16)"]
        direction LR
        P0["[0..96 KiB)<br/>Pinned Core<br/>96 KiB<br/>(IQ LUTs, HMX bias,<br/>Benes, 12T scratch)"]
        P1["[96..3,296 KiB)<br/>3,200 KiB Dynamic Alias<br/>• MoE: 2x 1,600 KiB experts<br/>• GDN: 2,048K S + 2x512K wgt<br/>• QSA: 2x1,024K KV + 2x512K wgt"]
        P2["[3,296..4,096 KiB)<br/>800 KiB Decode Scratch<br/>(x/y/inter 288K +<br/>HMX W8A8 1-tile +<br/>8T worker + 32K pad)"]
        P3["[4,096..8,192 KiB)<br/>4,096 KiB (4.00 MiB)<br/>PERMANENT ASTRA TIER-0<br/>• 1.75 MiB Arbora Tree Scorer<br/>• 1.50 MiB Carry/SAM Fast-Path<br/>• 0.50 MiB L16/L20 Cut Probe<br/>• 0.25 MiB Tree State & Scratch"]
    end
```

- **Prefill ↔ Decode Transition Cost (`0.000 ms/tok` amortized):** During prefill (`K >= 64`), `Mode A2` uses all `8,096 KiB` unchanged (`0%` prefill impact). On the first decode step after prefill completes, ONE 1D `uDMA` (`srcbypass=1`) burst loads the `3.88 MiB` `Astra` blob from DDR into `[4,096 .. 8,192 KiB)` in **`0.054 ms` (`54 µs` @ `75.36 GB/s`)**; it then remains **100% pinned in VTCM for the entire response (`0 B` DDR per decode step!)**.

---

### 1.2 Rule #1 Analysis: Why Standalone `Spancast`-Style `Astra-Shortlist` Is a HARD `NO-GO` on `SM8850`

In `Spancast` (`arXiv:2612.05048`, `98.6M` params; ALDRISE V8 `3.19 MiB` L2-resident micro-drafter, `0.34 ms` 20-token tree), moving the drafter into SRAM/L2 delivers massive gains on desktop GPUs (`273–936 GB/s`) running smaller dense targets where target verification takes only `5–8 ms` and a `4.4 ms` Transformer drafter consumes `35–50%` of total step time.

**On `SM8850` running `Qwen4-35B-A3B` (`V6-B`), the Amdahl ratio is completely inverted:**

| Metric (`K = 8`, `V6-B`, `68/60 GB/s` Eff. uDMA) | `DFlash2 (hi2)` | `DFlash2 (32K head)` | Standalone `Astra` (`<= 4 MiB` VTCM) |
| :--- | :---: | :---: | :---: |
| Target verify time (`40L` dense + MoE + GDN + KV + `hi2`) | `42.19 ms` (`90.5%`) | `42.19 ms` (`94.5%`) | `42.19 ms` (`98.9%`) |
| Draft time (`DDR + compute`) | `4.42 ms` (`9.5%`) | **`2.50 ms` (`5.5%`)** | **`0.45 ms` (`1.1%`)** |
| **Total Step Latency (`Code`, `ρ=0.45`)** | `46.61 ms` | `44.69 ms` | `42.64 ms` |
| **Max Possible Speedup at Equal `AL`** | Baseline | `+4.3%` | **`+9.3%` vs `hi2` / `+4.8%` vs `32K`** |
| **Break-Even `AL` Required to Match `DFlash2`** | `100.0%` (`4.76` pooled) | `95.9%` (`4.56` pooled) | **`91.5%` (`4.35`) vs `hi2` / `95.4%` (`4.54`) vs `32K`** |

**Vocabulary & Capacity Wall (`V = 248,320`):**
- Projecting even a narrow `d = 256` draft state onto Qwen4's full `248,320` vocabulary at `W4_G64` costs **`32.2 MiB`** — `8×` larger than the entire `4.00 MiB` VTCM partition.
- Fitting inside `3.88 MiB` (`~7.5M` `W4` params) restricts any standalone proposer to a tiny `V_hot = 4,096` shortlist (`W_head [4096 × 256]` `Q8 = 1.03 MiB`, `E_emb` `W4 = 0.53 MiB`, `W_proj [2048→256]` `W4 = 0.27 MiB`, 2-layer GSC/MLP `W4 = 1.10 MiB`).
- Because top-`4,096` tokens cover only `~78–84%` of English/code tokens and **`~30–45%` of Arabic, CJK, rare factual entities, and code identifiers**, per-token `p_1` is hard-capped at `<= 0.65` → expected `AL ≈ 1.8–2.5` (`38–53%` of `OceanZ/DFlash2`'s `4.76` pooled / `5.74` code).
- **Result:** Standalone `Astra` drops throughput from **`101.8 → 52–59 tok/s` (`-42%` regression!)**. **Verdict: HARD `NO-GO`.**

---

### 1.3 Winning Design: Hybrid `Astra-Tree` (`3.88 MiB` VTCM) Augmenting `DFlash2(32K)` + `SAM` + `Prediction Carry`

Instead of replacing `DFlash2`'s `395M`-param `248K`-vocab semantic accuracy, **`Astra-Tree` (`3.88 MiB` pinned in VTCM `[4,096..8,192 KiB)`, `0 B` DDR, `< 0.38 ms`)** consumes what `DFlash2` (`dsp/spec_draft.c:1124–1180`) **already computes on every pass** (`7` hidden states `h_d[1..7]` + `7 × 16 = 112` `top-16` candidates + rank-`256` `CandidateSelector` vectors `e_pred[16]`, `e_succ[16]`) plus `SAM` / `Prediction Carry` state:

| VTCM Sub-Block (`[4,096..8,192 KiB)`) | Exact Shape & Quant | Size | Compute (`v81` HMX+HVX) | Exact Function |
| :--- | :--- | :---: | :---: | :--- |
| **1. `Arbora` Tree Path Scorer (`W_path`, `2L` Bilinear + GSC)** | `W_in [2048→256]` `W4` (`0.27M`) + `2×` GSC/FFN (`d=256, I=768`, `W4` `1.20M`) + bilinear `[256×256]` `Q8` (`0.06M`) + calibration bias (`0.22M`) | **`1.75 MiB`** | `18.4 MFLOP` (`~0.16 ms`) | Scores joint multi-slot transitions across `DFlash2`'s `7×16` candidates to build a **cost-calibrated ancestor-closed `K=8..12` tree** (`SpecFit` objective `max E[AL(T)] / T_verify(u(T))`), spending extra forks *only* on medium-entropy slots! |
| **2. `Tier-0` Carry / `SAM` Bypass Head** | `1L` residual `[2048→256→256]` `W4` (`0.35M`) + compact `64K`-entry hash bigram/suffix confidence table (`1.15M`) | **`1.50 MiB`** | `4.2 MFLOP` (`~0.08 ms`) | Detects high-confidence `SAM` suffix continuations (`L_match >= 4`) and `Prediction Carry` unconsumed verified branches (`p_hat >= 0.90`), **bypassing `DFlash2` (`-2.50..4.42 ms` DDR)** on `20–35%` of steps! |
| **3. `L16/L20` Early Tree-Pruning Verifier Probe** | `W_cut1 [2048→256]` `Q8` (`0.50 MiB`) + `W_cut2 [256→64]` `F16` (`0.03 MiB`) (operates on parent `h_{L}` vs candidate `e_succ` dot-product!) | **`0.53 MiB`** | `6.3 MFLOP` (`~0.12 ms`) | Computes calibrated per-branch acceptance probability $\hat{a}_v^{(L)}$ at Layer 15/19 QSA seam (`0 B` DDR!), pruning dead subtrees before Layers `16..39` MoE! |
| **4. Tree Topology, `SpecFit` Cost LUT & Scratch** | Ancestor masks (`K<=16`), `u(K)` EMA LUT, temp `h_256[16]` | **`0.22 MiB`** | `~0.02 ms` | Drives root-to-node GDN causal masks & `L16/L20` active-node compaction table. |
| **TOTAL `ASTRA TIER-0` PARTITION** | `0 B` LPDDR5X per step | **`4.00 MiB`** (`4,096 KiB`) | **`0.38 ms` total** (`< 0.45 ms`!) | **Zero VTCM eviction; `0` reload between steps!** |

**Why `Astra-Tree` Passes Rule #1 Easily (When Paired With `L16/L20` Pruning):**
- Extra draft latency is only **`+0.35 ms` (`0.78%` of a `44.7 ms` step)**.
- At fixed `K = 8` (converting a 7-token chain into a 1–2 fork `K=8` tree on medium-entropy chat/prose slots), `Astra-Tree` breaks even at just **`+0.8%` `AL` gain** (`+0.04` tokens!), whereas `Arbora` (`arXiv:2611.38735`) demonstrated **`+15% to +25.5%` lossless `AL`** over frozen `DFlash2` chains!
- **Explicit Rule #1 GO/NO-GO Gate:** Before writing Hexagon `.S` kernels, replay `1,000` real `V6-B` decode steps (code, math, tools, prose, Arabic) offline in Python using `OceanZ/DFlash2` `top-16` candidate dumps:
  - **GO for `K=8` `Astra-Tree`:** if offline lossless `AL` lift is **`>= +5.0%`** on prose/chat or pooled.
  - **GO for `K=12` `Astra-Tree` + 1-Cut:** if offline lossless `AL` lift at `K=12` is **`>= +15.0%`** AND 1-Cut false-prune loss passes §2.3's hard gate!

---

## 2. 1-Cut Early Tree Pruning at Mid-Trunk (`L12` vs `L16` vs `L20` QSA Seam)

### 2.1 Strict Mathematical Proof of 100% Lossless (`0-TV`) Exactness

**Theorem (Lossless Mid-Trunk Ancestor-Closed Pruning):**  
Let $\mathcal{T}$ be a rooted causal draft tree of $K$ nodes with root $r$ (anchor token, depth $0$), where every node $v \in \mathcal{T}$ has causal ancestor path $P(v) = (r = v_0, v_1, \dots, v_d = v)$. Suppose at intermediate layer $L^* \in \{12, 16, 20\}$, a deterministic or randomized pruner selects any **ancestor-closed** surviving subtree $\mathcal{T}_{\text{surv}} \subseteq \mathcal{T}$ satisfying:
1. $r \in \mathcal{T}_{\text{surv}}$ (the anchor token is NEVER pruned);
2. $\forall v \in \mathcal{T}_{\text{surv}}, \; P(v) \subseteq \mathcal{T}_{\text{surv}}$ (if node $v$ is pruned, ALL descendants of $v$ are pruned).

Then evaluating layers $L^* \dots 39$ and `lm_head` ONLY on $\mathcal{T}_{\text{surv}}$, followed by exact greedy matching or Leviathan/Chen tree rejection sampling over $\mathcal{T}_{\text{surv}}$, produces an output distribution with **exact `0.0` Total-Variation distance** from the full unpruned target model — with **ZERO re-verification required**.

**Proof:**
- **Attention & GDN Causality:** Because Qwen4's attention masks (QSA) and `LoopSeer`-style root-to-node causal GDN recurrences mask out all non-ancestors, every layer-$\ell$ hidden state $h^{(\ell)}_u$ for $u \in \mathcal{T}_{\text{surv}}$ depends **strictly** on $\{h^{(\ell-1)}_w : w \in P(u)\} \subseteq \{h^{(\ell-1)}_w : w \in \mathcal{T}_{\text{surv}}\}$. Removing $v \notin \mathcal{T}_{\text{surv}}$ after layer $L^*-1$ leaves $h^{(39)}_u$ and target logits $p_{\text{target}}(\cdot \mid P(u))$ **bit-for-bit identical** for every surviving node $u \in \mathcal{T}_{\text{surv}}$.
- **No Re-Verification Needed:** Speculative verification is valid for *any* draft proposal tree $\mathcal{T}'$ whose parent-child proposal distributions $q(v \mid P(\text{parent}(v)))$ are known (or greedy). Pruning $\mathcal{T} \to \mathcal{T}_{\text{surv}}$ at $L^*$ is equivalent to having submitted the smaller tree $\mathcal{T}_{\text{surv}}$ in the first place (with the bonus that $L^*$ can condition on target prefix representations $h^{(L^*)}_{P(v)}$, which is valid for greedy verification and valid for `T > 0` rejection sampling as long as the pruning decision for child $v$ uses ONLY $h^{(L^*)}_{\text{parent}(v)}$ and the candidate identity of $v$, NOT future sampler RNG draws — preserving the `ik_llama.cpp#3149` RNG-isolation rule!).
- **GDN Linear-State & PLE `conv1d` Safety:** Across layers `0 .. L*-1`, Harmony caches the tiny per-node `(q, k, v, α, β)` vectors (`<= 1.2 MiB` for `K=16`, keeping `S_0` untouched). Layers `L* .. 39` run and cache `(q, k, v, α, β)` ONLY for $u \in \mathcal{T}_{\text{surv}}$. After Layer 39 accepts prefix $(v_0, \dots, v_a) \subseteq \mathcal{T}_{\text{surv}}$, GDN state `S` and PLE `conv1d` replay strictly along $(v_0, \dots, v_a)$ across all 30 GDN layers — **0 extra rollback traffic, 0 sibling corruption**.

---

### 2.2 Exact Mechanism: Zero-DDR Bilinear Token-Agreement Probe (Inside `Astra` VTCM)

A naive `L12` early-exit `lm_head` (`[2048 × 248,320]`) would cost `136–379 MiB` DDR — completely defeating the speedup! Instead, because we only need to score the **`K - 1 <= 15` ALREADY-KNOWN draft candidate tokens** (not all `248,320` vocab rows!), the probe is **tiny and `0 B` DDR**:
1. For each candidate edge `(u = parent(v), v)` with drafted token ID `tok(v)`, `DFlash2` ALREADY fetched `tok(v)`'s `256`-dim `CandidateSelector` successor embedding $e_{\text{succ}}(\text{tok}(v)) \in \mathbb{R}^{256}$ (`0 B` extra DDR!).
2. At the cut seam $L^*$, project the parent's `2048`-dim mixed hidden state $h^{(L^*)}_u$ via VTCM-resident `W_cut1 [2048 → 256]` (`0.50 MiB` `Q8_G64`) and compute the **cosine alignment + margin score**:
   $$s_{L^*}(u \to v) = \sigma\!\Big(\alpha_{L^*} \cdot \langle \mathrm{RMSNorm}(W_{\text{cut1}} h^{(L^*)}_u),\; e_{\text{succ}}(\text{tok}(v)) \rangle + \beta_{L^*} \log q_{\text{draft}}(v \mid u) + \gamma_{L^*}\Big)$$
3. **Hard-Guaranteed Top-`K_surv` Selection:** Walk the tree greedily in descending cumulative reach probability $\prod_{w \in P(v)} s_{L^*}(w)$ to keep the highest-value ancestor-closed subtree $\mathcal{T}_{\text{surv}}$ of size $K_{\text{surv}}$ (e.g., `K=12 → 5` or `K=16 → 6`), compacting the active activation buffer (`5 × 8 KiB = 40 KiB` in VTCM) before Layer $L^*$!
4. **Cost:** `<= 16` rows × `[2048→256]` `Q8` in VTCM = **`6.3 MFLOP` (`0.12 ms` on Hexagon `v81`), `0 B` LPDDR5X!**

---

### 2.3 Quantified Savings vs. False-Prune Gate (`L12` vs `L16` vs `L20`)

**Crucial Rule #2 Accounting:** Mid-trunk pruning saves **ZERO bytes** on dense trunk weights (`1,004.4 MiB`), GDN state (`120.0 MiB`), QSA KV (`15.65 MiB`), or `SPLIT_W6_hi2` `lm_head` (`136.41 MiB`) — all of which stream `1×` regardless of `K`. **100% of bandwidth savings come from shrinking the unique routed MoE expert union in layers `L*..39`** (plus `(K - K_surv) × 1.0 MiB` `lo4` rerank and `0.30 ms/tok` compute overhead).

| Cut Seam (`QSA` Boundary) | Remaining MoE Layers | `K=8 → 4` Saved (`Code` / `Chat`) | `K=12 → 5` Saved (`Code` / `Chat`) | `K=16 → 6` Saved (`Code` / `Chat`) | Break-Even `FP` Loss (`K=12→5`) | Realistic `FP` Est. | **Net `tok/s` Gain (`K=12→5`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L12`** (after `L11` QSA, `30%` depth) | **`70%` (`28L`)** | `291.5 / 388.7 MiB` (`5.88 / 7.57 ms`) | `471.9 / 629.2 MiB` (**`9.71 / 12.45 ms`**) | `624.1 / 832.1 MiB` (`13.04 / 16.68 ms`) | `< 18.4% / < 21.0%` | `~6.0%` *(riskier!)* | `+15.2% / +19.0%` *(if `FP <= 6%`)* |
| **`L16` (RECOMMENDED)** (after `L15` QSA, `40%` depth) | **`60%` (`24L`)** | `249.9 / 333.2 MiB` (`5.03 / 6.48 ms`) | `404.5 / 539.3 MiB` (**`8.32 / 10.67 ms`**) | `534.9 / 713.2 MiB` (`11.18 / 14.30 ms`) | `< 15.8% / < 18.0%` | `~3.5%` | **`+14.6% / +17.7%`** |
| **`L20` (SAFEST)** (after `L19` QSA = **1st `DFlash2` tap!**, `50%` depth) | **`50%` (`20L`)** | `208.2 / 277.7 MiB` (`4.18 / 5.39 ms`) | `337.1 / 449.4 MiB` (**`6.93 / 8.89 ms`**) | `445.8 / 594.3 MiB` (`9.32 / 11.92 ms`) | `< 13.1% / < 15.0%` | `~1.5%` | **`+13.4% / +15.9%`** |

**Why `L16` / `L20` Beats Blind `L12`:**
- Layer 12 (`30%` depth) only gives `+1.39 ms` more savings than `L16` (`K=12→5` code), while mid-level syntax representations at `30%` depth suffer significantly higher false-prune rates on subtle reasoning/math/factual branches (`FP` loss jumping from `3.5% → 10%` wipes out the extra `1.39 ms` completely!).
- **Layer 20 (`L19` QSA seam) is ALREADY `DFlash2`'s own first tap (`target_layer_ids[0] = 19`)** — empirically proven to carry strong next-token semantic signal!
- **Mandatory Rule #1 Offline Gate (15 min on Colab/A100 before touching `dsp/`):** Train linear `W_cut1 [2048→256]` via ridge regression (`< 2 min` on `100K` `V6-B` hidden states) at `L ∈ {12, 16, 20}` and measure exact `(K_surv, FP_loss)` Pareto curve on real `V6-B` + `OceanZ/DFlash2` trees. Pick whichever `L* ∈ {16, 20}` maximizes `(1 - FP_loss) / (1 - ΔT/T)`; **abort 1-Cut (`NO-GO`) if `FP_loss > 0.5 × (ΔT/T)`**!

---

## 3. Complete End-to-End `Harmony V6-B` + `v2.0` + `Phase-2` Silicon Roofline Budget (`SM8850`)

### 3.1 Exact Byte-for-Byte Per-Step Memory Accounting (`V6-B_Sweet_Spot_Locked`, `4K`–`1M` Context)

All numbers are verified directly against `hw_quant/v6/v6_plan_report.json`, `hw_quant/v6/SPEC_HARMONY_V6.md`, and live `V5-A` `.q4rm` headers (`1 MiB = 1,048,576 B`; bandwidth conversions use exact SI `1 GB = 10^9 B` matching `SM8850` `uDMA` measurements):

| Component | Memory Tier & `uDMA` Path | `K = 1` (`MiB`) | `K = 4` (`MiB`) | `K = 8` (`MiB`) | `K = 12` (`MiB`) | `K = 16` (`MiB`) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Dense Trunk (`40L` `V6-B`, `157` demoted)** | Tier-1 32b `uDMA` (`75.36 GB/s` pk) | `1,004.38` | `1,004.38` | `1,004.38` | `1,004.38` | `1,004.38` | `-300.33 MiB` vs `V5-A` (`190` `FTQ1-t4` + `150` `W4_G64` + `38` protected `Q8`) |
| **GDN FP32 State `S` (`30L` R+W)** | Tier-1 32b `uDMA` | `120.00` | `120.00` | `120.00` | `120.00` | `120.00` | Constant `1×` R+W for all `K` via VTCM chunk-delta replay (`0` `K×` state bloat!) |
| **GDN + L1 PLE `conv1d` State** | Tier-1 32b `uDMA` | `3.09` | `3.09` | `3.09` | `3.09` | `3.09` | `2.81 MiB` (`30L` GDN) + `0.28 MiB` (`L1` PLE `d=3, hist=9`) |
| **QSA Sparse KV (`10L` top-512 `K8V4`)** | Tier-1 32b `uDMA` | `15.65` | `15.65` | `15.65` | `15.65` | `15.65` | Constant `<= 2,051` attended tokens/layer from `4K` up to `1M` ctx! |
| **Target `lm_head` (`SPLIT_W6_hi2`)** | Tier-1 32b `uDMA` | `136.41` | `136.41` | `136.41` | `136.41` | `136.41` | Streamed `1×` batched across all `K` tokens (`-242.5 MiB` vs full `W6`, `100%` Top-1!) |
| **Target `lm_head` `lo4` Top-1024 Rerank** | Tier-1 32b `uDMA` | `1.00` | `4.00` | `8.00` | `12.00` | `16.00` | `1.00 MiB` per verified position (`5.0 MiB` after `12→5` 1-Cut!) |
| **Subtotal — Tier-1 Non-MoE Target** | **Tier-1 32b `uDMA`** | **`1,280.53`** | **`1,283.53`** | **`1,287.53`** | **`1,291.53`** | **`1,295.53`** | Constant `~1.28 GiB` regardless of `K`! |
| **Routed MoE (`40L`, Code `ρ=0.45`)** | Tier-2 40b `dma40` (`62.46 GB/s` pk) | `289.43` (`8.0E`) | `638.4` (`18.1E`) | `1,054.9` (`30.2E`) | `1,421.7` (`40.9E`) | `1,744.8` (`50.3E`) | `926.2 KiB` hot `B=1` + `881.1 KiB` incremental `V6-B` avg |
| **Routed MoE (`40L`, Chat `ρ=0.60`)** | Tier-2 40b `dma40` (`62.46 GB/s` pk) | `289.43` (`8.0E`) | `754.7` (`21.5E`) | `1,310.0` (`37.7E`) | `1,799.1` (`51.9E`) | `2,229.9` (`64.4E`) | Higher routing entropy widens expert union `u(K)` |
| **Total Target DDR (Code / Chat)** | T1 + T2 Combined | **`1,570.0 / 1,570.0`** | **`1,921.9 / 2,038.3`** | **`2,342.4 / 2,597.6`** | **`2,713.2 / 3,090.6`** | **`3,040.3 / 3,525.4`** | Zero UFS MoE misses (`10.22 GiB` `V6-B` fits 100% RAM!) |
| **Raw Target DDR Floor (`75.36` / `62.46 GB/s`)** | Pure `uDMA` Physics Floor | **`22.68 / 22.68 ms`** | **`28.58 / 30.53 ms`** | **`35.62 / 39.91 ms`** | **`41.84 / 48.17 ms`** | **`47.32 / 55.46 ms`** | Absolute silicon lower bound (excl. drafter + non-overlapped ops) |
| *Optional Drafter:* `DFlash2 (hi2)` | Tier-1 32b `uDMA` | `0.0` | `286.4` (`4.42 ms`) | `286.4` (`4.42 ms`) | `286.4` (`4.42 ms`) | `286.4` (`4.42 ms`) | `133.0` body + `10.0` ring + `143.4` `hi2` head |
| *Optional Drafter:* `DFlash2 (32K)` | Tier-1 32b `uDMA` | `0.0` | `162.0` (`2.50 ms`) | `162.0` (`2.50 ms`) | `162.0` (`2.50 ms`) | `162.0` (`2.50 ms`) | `133.0` body + `10.0` ring + `19.0` `32K` `hi2` head (`-1.92 ms`!) |
| *Optional Drafter:* `Astra-Tree` / `SAM` | **VTCM `[4..8 MiB)`** | `0.0` | **`0.0` (`0.35 ms`)** | **`0.0` (`0.35 ms`)** | **`0.0` (`0.35 ms`)** | **`0.0` (`0.35 ms`)** | **`0 B` LPDDR5X traffic** |

*(UFS 4.1 `Q4E2` Engram `PLE` reads `64 KiB/tok` = `0.12 ms/tok` at QD16, batched for all `K` tokens at step start and hidden 100% behind Layer 0 DDR `uDMA` `~35 ms` / `~1.0 ms`!)*

---

### 3.2 End-to-End Sustained Throughput Matrix (`Harmony V6-B` on `SM8850`)

Models **Realistic Sustained `v2.0`** (`68.0 GB/s` T1 / `60.0 GB/s` T2 effective uDMA + `1.50 ms + 0.30·K_eff ms` non-overlapped HVX/sync tail) alongside **(Peak Hardware Ceiling)** (`75.36 GB/s` T1 / `62.46 GB/s` T2 + `1.00 + 0.20·K_eff ms`). Acceptance lengths (`AL`) are anchored directly to live `OceanZ/Qwen4-35B-A3B-DFlash2` (`470K` replay: `Code 5.74`, `GSM8K 5.80`, `Pooled 4.76`, `Chat 3.01`), `Arbora` (`+18%` conservative vs `+25.5%` paper peak at `K=12`), and `L16/L20` false-prune estimates (`3.5%` / `1.5%`):

| Decode Stack (`Harmony V6-B`, 100% Lossless) | Verify `K` | Step `ms` (`Code` / `Chat`) | `Code` (`tok/s`) | `GSM8K` (`tok/s`) | **6-Bench Pooled (`tok/s`)** | `Chat / Prose` (`tok/s`) | Status / Path |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B=1` Solo `V6-B` (No Speculation)** | `1` | `26.6 / 26.6` | `37.6` (`41.9`) | `37.6` (`41.9`) | `37.6` (`41.9`) | `37.6` (`41.9`) | Pure DDR baseline (`+33.6%` vs `V5-A`!) |
| **`v2.0` Shipped: `V6-B` + `DFlash2(hi2)`** | `8` | `46.6 / 51.1` | `123.2` (`136.0`) | `124.4` (`137.4`) | `97.8` (`107.7`) | `58.9` (`64.7`) | Active `v2.0` target (`0` new models) |
| **`v2.0+` Quick Win: `V6-B` + `DFlash2(32K)`** | `8` | `44.7 / 49.1` | **`128.4`** (`141.8`) | **`129.8`** (`143.3`) | **`101.8`** (`112.1`) | `61.2` (`67.2`) | **`GO (P0)` — `> 100 tok/s` pooled, `0 B` RAM!** |
| **`P2-A`: `+Astra-Tree` `K=12` *(NO Pruning)*** | `12` | `52.7 / 59.3` | `128.4` (`141.5`) | `129.8` (`143.0`) | `100.7` (`110.6`) | `59.9` (`65.5`) | **Stalls!** MoE union eats `+18%` `AL` gain! |
| **`P2-B`: `+Astra-Tree` + `1-Cut@L16 (12→5)`** | `12→5` | **`44.4 / 48.6`** | **`147.1`** (`162.3`) | **`148.7`** (`164.0`) | **`116.9`** (`128.6`) | **`70.5`** (`77.4`) | **PRIMARY PHASE-2 TARGET (`+19.5%` vs `v2.0`!)** |
| **`P2-C`: `+Astra-Tree` + `1-Cut@L20 (12→5)`** | `12→5` | **`45.8 / 50.4`** | **`145.7`** (`160.7`) | **`147.2`** (`162.4`) | **`115.6`** (`127.1`) | **`69.4`** (`76.2`) | Lowest-risk fallback (`L19` = 1st `DFlash2` tap!) |
| **`P2-D`: `+Astra-Tree` + `1-Cut@L16 (16→6)`** | `16→6` | `48.4 / 53.8` | `145.6` (`160.5`) | `147.0` (`162.1`) | `114.8` (`126.3`) | `68.4` (`75.0`) | Diminishing return past `K=12` on `256E` MoE |
| **`P2-E`: `SAM` Tier-0 Copy/Edit (`k=15`, `AL=11`)** | `16` | `56.8 / 65.3` | **`193.6`** (`213.3`) | **`193.6`** (`213.3`) | **`181.0`** (`198.7`) | **`168.5`** (`184.2`) | Lossless suffix bypass (`0 B` draft DDR!) |

---

## 4. Phased Implementation Sequence & Mandatory Rule #1 Verification Gates

No Hexagon assembly or C kernel is authorized until the preceding real-data gate passes:

1. **Gate 0 (`v2.0+` — Immediate, `0` Training, `1` Day):**
   - Implement top-`32,768` draft-vocab `SPLIT_W6_hi2` mask inside `dsp/spec_draft.c` (mapping top-`32K` token IDs to existing `lm_head` `W6` tiles, `0 B` extra weight RAM).
   - **Pass Gate:** `AL` delta vs full `248K` `DFlash2` draft head `<= -0.5%` on `strat60` + Arabic + code; live SM8850 step time drops `-1.5..-2.0 ms/step` → **`> 100 tok/s` pooled**!
2. **Gate 1 (Offline Real-Data Ceiling — `15 min` Python on `V6-B` + `OceanZ/DFlash2` Traces):**
   - Capture `1,000` real `V6-B` decode steps across Code, Math, Tools, Prose, and Arabic (`v6b_arabic_eval.jsonl.gz`), recording `DFlash2` `7×16` candidates + target hidden states at `L ∈ {12, 16, 20}` + true per-layer `u(K)` expert unions.
   - Measure: (a) `Arbora` `K=8` and `K=12` lossless `AL` lift, (b) ridge-regressed `0.50 MiB` `W_cut1` `(K_surv, FP_loss)` curve at `L12`, `L16`, `L20`.
   - **Hard Go/No-Go Bar:** Proceed to DSP implementation ONLY IF `(1 - FP_loss) × (AL_tree / AL_chain) / (T_cut / T_chain) >= 1.10` (`>= +10%` net `tok/s` on real traces) with `FP_loss < 4.0%` at `L16` (or `< 2.5%` at `L20`).
3. **Gate 2 (Hexagon `v81` VTCM Partition + `LoopSeer` Tree GDN Replay):**
   - Add `Mode A-Dec / B-Dec / C-Dec` (`[96..4,096 KiB)`) + permanent `Astra` partition (`[4,096..8,192 KiB)`) in `dsp/vtcm_mgr.c` (zero prefill Mode A2 impact; `54 µs` one-shot `uDMA` load on prefill→decode switch).
   - Add root-to-node causal GDN tree masking + `L16`/`L20` active-node compaction table in `dsp/deltanet_hmx.c`, `dsp/qsa_attn.c`, and `dsp/moe_fused.c`.
   - **Hard Correctness Bar:** `100%` bit-identical greedy parity (`0` token diffs across `1,000` generated tokens vs `--spec off`) and `0` VTCM evictions / `0` spills in `check_asm.py --strict-needed --strict-qf32-phi`.
