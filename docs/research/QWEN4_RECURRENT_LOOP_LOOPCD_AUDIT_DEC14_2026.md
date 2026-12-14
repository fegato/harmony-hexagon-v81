<!--
  Copyright (c) 2026 Harmony Contributors
  SPDX-License-Identifier: Apache-2.0
-->
# Rule #1 Real-Weight Audit: Recurrent-Depth Loop Sidecars (`.q4lp`) & `LoopCD` on `Qwen4-35B-A3B` (`SM8850`, Dec 14, 2026)

**Date:** December 14, 2026  
**Scope:** Primary-source literature/repo audit, **direct safetensors weight-level open-gate inspection** across all `8` published `Qwen4-35B-A3B` recurrent-depth checkpoints (`rapid-mlx` + `sliderforthewin`), `LoopCD` (`LoopCD-Hidden` vs `LoopCD-Logits`) mechanics, Harmony runtime interaction (`dsp/q4_engine.c`, `dsp/qsa_attn.c`, `src/spec_decode.c`, `tools/pack_loop_q4lp.py`, `DFlash2`, `Swift-Qwen4`, `1M` `4KVP`), OSI license verification, and Snapdragon `SM8850` mobile Pareto verdict vs compute-matched `T=1` (`R0_cm`) and `T=1 + RSI`.

---

## 1. Executive Verdict (Hard Gate Decision)

| Track / Artifact | OSI License | Open-Gate Bar (`mean\|tanh(g_s)\| >= 3%`, `eff_id <= 97%`) | Real Controlled Accuracy vs `T=1` | `SM8850` Mobile Verdict |
|---|---|---|---|---|
| **`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`** & **`-4bit-MLX`** (`23.9 MB`, `commit_p1`) | `Apache-2.0` | **FAIL — IDENTITY COLLAPSE!** `mean = 1.50%`, `max = 3.62%`, **`0.00% > 0.05`**, **`eff_id = 98.50%`**, `mixer.gamma RMS = 0.00190` | Uncapped `32k` AIME24 `T=3`: **`-2.22 pp`** (`90.0→87.8%`); `Auto` `+1/90` noise; GPQA `T=3` **`-3.53 pp`**; BigCodeBench-Hard **`-2.02 pp`** | **HARD `NO-GO`** *(collapsed worse than rejected `Qwen3.8 v3.1` `1.54%` + triggers live `2.0×` RMSNorm packer bug!)* |
| **`sliderforthewin/Looped-Qwen4-35B-A3B` `v2.2`** (`ckpt_best`, `loop/`, `mlx/default_t3`) | `MIT` | **PASS on `g_state` (`4.07%` `T=3` / `4.14%` `T=2`, `max = 24.77%`, `31.24% > 0.05`, `eff_id = 95.93%`)**; mixers remain `<1%` (`0.00% > 0.05`) | Own `4,305`-rollout controlled scorecard: **`T=3` TIED w/ `stock_t1`** (`82.57%` vs `81.98%`, **`p = 0.795`**); **`T=2` `-0.95 pp`** (`LCB v6 -8.33 pp`) | **`NO-GO` FOR DEFAULT BUNDLE** *(opt-in `--loop` experimental only; `72`-slot trained, not `commit_p1`; `2.0–2.8×` slower decode than `T=1+DFlash2`)* |
| **`LoopCD-Hidden`** (`ω = 0.15–0.30` at `L27` exit before Coda) | `MIT` / `Apache-2.0` | N/A (training-free) | Regressed `v2.2` **`-0.87 pp`** (`82.57% → 81.70%`); **null on `1,395` paired rows** on native LoopLM (`Inkling-2-Mini`); `cos(Δ_3, Δ_2) = -0.352`! | **HARD `NO-GO`** *(forward extrapolation hurts `99.76%` of Qwen4 tokens!)* |
| **`LoopCD-Logits`** (`ω = 0.25–0.50`, Pass-1 Coda + `lm_head` contrast) | `MIT` / `arXiv:2609.24196` / `2610.02185` | N/A (training-free) | Proven ONLY on natively pre-trained LoopLMs (`Ouro-2.6B`, `Huginn`, `Inkling-2-Mini`); unvalidated on retrofitted Qwen4 | **HARD `NO-GO` ON MOBILE** *(adds `+12L` Coda + `2nd` `248K` `lm_head` read = `+30%` trunk + `+4–6 ms/tok`)* |
| **`54rt1n/Qwen4-35B-A3B-Sparse-Looped`** (`front_taper_48`, training-free QSA-only) | `Apache-2.0` | N/A (0 trained weights) | Prose CE **worse** (`2.953 → 2.979`); 4-hop margin `+8.29 → +9.16` | **HARD `NO-GO`** *(`+16.5 KiB/tok` = `+16.5 GiB` @ `1M` ctx!)* |
| **Keep Harmony Opt-In Engine (`--loop`) + Fix `pack_loop_q4lp.py` `2.0×` Norm Bug** | `Apache-2.0` | Enforce `mean >= 3%` / `eff_id <= 97%` gate + norm auto-centering | Default flagship ships **`T=1` + `DFlash2` (`25.2 tok/s`) + `Swift-Qwen4` `.q4sc` + `BS-S1 Q4PC` + `T=1 ACE/GEPA RSI`** | **`STRONG GO`** *(dominates `.q4lp` on BOTH accuracy & `SM8850` wall-clock!)* |

---

## 2. Mandatory Rule #1 Real-Weight Gate Audit (All 8 Published `.safetensors` Blobs)

All `8` actual `.safetensors` files from `rapid-mlx` and `sliderforthewin` were downloaded into a scratch directory (zero blobs committed) and parsed bit-for-bit in IEEE-754 FP32 (`F32`/`BF16`) against the exact open-gate discipline that caught identity collapse on `sliderforthewin/Looped-Qwen3.8-27B` `v3.1` (`ckpt_200.safetensors`: `mean |tanh(g_state)| = 1.54%`, `eff_identity = 98.46%`, `% > 0.05 = 0.89%`, `mixer.gamma RMS = 0.00648`, threshold **`mean |tanh(g_state)| >= 3.0%` / `effective_identity_pct <= 97.0%`**).

| Checkpoint File (Exact SHA-256 Prefix) | Size / Params / LoRA | `mean \|tanh(g_s)\|` | `max \|tanh(g_s)\|` | `% g_s > 0.05` | **`eff_id %`** (`<=97%`?) | `mean \|tanh(g_m)\|` | `mixer.gamma` RMS (`>0.05%`) | `mixer.dkappa` RMS | `norm.weight` Mean (Centering!) | `pack_loop_q4lp.py` Compat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Ref: `Looped-Qwen3.8-27B v3.1` (Rejected)* | `251 MB` / LoRA | `1.54%` | — | `0.89%` | **`98.46%` FAIL** | — | `0.00648` | `0.0148` | — | *Baseline collapse bar* |
| **`rapid-mlx/-4bit-MLX` `loop_adapter_mlx.safetensors`** (`6f485715`) | `23.92 MB` / `11.75M` / **`lora=0`** | **`1.50%`** (`p1:1.46%`, `p2:1.53%`) | **`3.62%`** | **`0.00%`** (`0/16384`) | **`98.50%` FAIL** | `0.21%` (`max 0.78%`) | **`0.00190`** (`0.00%`) | `0.00172` | **`1.0000` (ONE-centered!)** | **BUG! `1.0+w` doubles norms to `~2.0`!** |
| **`rapid-mlx` `loop_sidecar.safetensors`** (`98d3d91d`, `46` ten.) | `24.91 MB` / `11.99M` / **`lora=0`** | **`1.50%`** (`0.0000` diff vs `-4bit`) | **`3.62%`** | **`0.00%`** | **`98.50%` FAIL** | `0.21%` | **`0.00190`** (`0.00%`) | `0.00172` | **`1.0000` (ONE-centered!)** | **BUG! `1.0+w` doubles norms to `~2.0`!** |
| **`rapid-mlx` `loop_sidecar_pt.safetensors`** (`109b59f3`, `26` ten.) | `23.92 MB` / `11.75M` / **`lora=0`** | **`1.50%`** (`0.0000` diff after `tanh`) | **`3.62%`** | **`0.00%`** | **`98.50%` FAIL** | `0.21%` | **`0.00190`** (`0.00%`) | `0.00172` | **`1.0000` (ONE-centered!)** | Unsupported keys (`*_t3`) |
| **`sliderforthewin v2.2` `loop/loop_adapter_mlx.safetensors`** (`0ea469a7`, `36` ten.) | `23.92 MB` / `11.75M` / **`lora=0`** | **`4.07%`** (`p1:4.00%`, `p2:4.14%`) | **`24.77%`** | **`31.24%`** (`S3: 46.6%`) | **`95.93%` PASS** | `0.73%` (`max 4.49%`) | `0.00802` (`0.00%`) | `0.00594` | **`0.0003` (ZERO-centered)** | **Exact match** (`1.0+w` right) |
| **`sliderforthewin v2.2` `mlx/default_t3/`** (`48a98257`, `54` ten.) | `24.52 MB` / `11.89M` / **`lora=0`** | **`4.07%`** (`0.0000` diff vs `loop/`) | **`24.77%`** | **`31.24%`** | **`95.93%` PASS** | `0.73%` | `0.00803` (`0.00%`) | `0.00594` | **`0.0003` (ZERO-centered)** | **Exact match** (`1.0+w` right) |
| **`sliderforthewin v2.2` `mlx/default_t2/`** (`29ad0883`, `35` ten.) | `23.89 MB` / `11.74M` / **`lora=0`** | **`4.14%`** | **`24.80%`** | **`32.18%`** (`S3: 46.8%`) | **`95.86%` PASS** | `0.81%` (`max 4.65%`) | `0.00938` (`0.00%`) | `0.00692` | **`0.0003` (ZERO-centered)** | **Exact match** (`T=2`) |
| **`sliderforthewin v2.2` `ckpt_best.safetensors`** (`c1c81ce7`, `46` ten.) | `51.25 MB` / `12.81M` / **`lora=0`** | **`4.07%`** (`T=3`) / **`4.14%`** (`T=2`) | **`24.77%`** / **`24.80%`** | **`31.24%`** / **`32.18%`** | **`95.93%` PASS** | `0.73%` / `0.81%` | `0.00803` / `0.00938` (`0.00%`) | `0.00594` | **`0.0003` (ZERO-centered)** | **Exact match** (Schema B) |
| **`sliderforthewin v2.2` `ckpt_best_alesha_v3.safetensors`** (`81018c42`, `46` ten.) | `51.25 MB` / `12.81M` / **`lora=0`** | **`4.07%`** (`0.0000` diff vs `ckpt_best`) | **`24.77%`** | **`31.24%`** | **`95.93%` PASS** | `0.73%` | `0.00803` (`0.00%`) | `0.00594` | **`1.0003` (ONE-centered!)** | Unsupported keys (`core_steps.*`) |
| *Legacy: `sliderforthewin` `v1_step40/ckpt_best_alesha_v3.safetensors`* | `104.6 MB` / `26.13M` / **`lora_rank=16`** | *Legacy `730`-tensor LoRA checkpoint* | — | — | — | — | — | — | — | **REJECTED** (`lora_rank=16 != 0`) |

### Three Critical Engineering Discoveries From Direct Weight Inspection

1. **`rapid-mlx` Collapsed Even Harder Than `Qwen3.8 v3.1` (`98.50%` Identity!):** All three `rapid-mlx` safetensors (`-4bit-MLX`, `loop_sidecar`, `loop_sidecar_pt`) hold identical weights (`max_diff = 0.000000` after `tanh`). While `entry_b` retains `cos = 0.9981` with `sliderforthewin`'s initialization (`RMS = 0.0883`), `g_state_base` is identically `0.00000`, `gs_tanh` has `cos = 0.034` with `sliderforthewin v2.2`, **not a single gate out of `16,384` exceeds `0.05` (`0.00%`)**, and `mixer.gamma` RMS (`0.00190`) is **`3.4×` smaller** than even collapsed `Qwen3.8 v3.1` (`0.00648`)! Passing `98.50%` of the anchor straight through while burning `1.36×–1.80×` Core compute is a textbook Rule #1 failure.
2. **LIVE `2.0×` RMSNorm Double-Offset Bug Caught in `tools/pack_loop_q4lp.py` AND `afsozer/hexagon-qwen4`:**
   - `rapid-mlx` (all 3 files) and `sliderforthewin`'s `ckpt_best_alesha_v3` store `workspace_entry.norm_{s,a}.weight` and `mixer.{15,19,23,27}.norm.weight` **ALREADY one-centered (`mean ≈ 1.0000`)**. Confirmed in `raullenchai/Rapid-MLX` `rapid_mlx/models/qwen4_loop.py:527–528` (`_norm` multiplies by `weight` directly, NO `1+`) AND `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B` `vllm_looped_qwen4_exp/modeling_looped_qwen4_exp.py` (which explicitly subtracts `- 1.0` before loading into `GroupedOnePlusRMSNorm`).
   - Conversely, `sliderforthewin`'s `loop/`, `mlx/default_t{2,3}/`, and `ckpt_best.safetensors` store them **zero-centered (`mean ≈ 0.0003`)**.
   - **Both Harmony's `tools/pack_loop_q4lp.py:343–348, 372` and `afsozer/hexagon-qwen4/scripts/pack_loop_sidecar.py:164–165, 187` UNCONDITIONALLY compute `1.0 + norm.weight`!** Packing `rapid-mlx` silently scales all 6 sidecar RMSNorm vectors to `~2.000` (`2×` distortion!). Any future packer update MUST auto-detect centering (`scale = w if abs(mean(w) - 1.0) < 0.25 else (1.0 + w)`) and log an explicit open-gate warning/fail-closed guard when `eff_identity_pct > 97.0%`.
3. **Sub-Gate Asymmetry in `sliderforthewin v2.2`:** Even in `v2.2` (the only checkpoint passing `>= 3.0%` on `g_state`), almost 100% of cross-pass coupling lives in `WorkspaceEntry` `gs_tanh` (`4.07%` mean, `24.77%` max, `31.24% > 0.05`, Stream 3 `46.6% > 0.05`), while `ws_gm` (`0.73%`), `mixer.gamma` (`RMS = 0.00803`, `0.00% > 0.05`), and `mixer.dkappa` (`RMS = 0.00594`, `0.00% > 0.05`) barely open — yet `v2.2` still pays `4 × 4 MiB = 16 MiB` of BF16 mixer GEMVs per extra pass!

---

## 3. Independent Controlled Accuracy Audit (Why SFT Retrofitted Looping Fails to Beat `T=1`)

Four independent December 2026 evaluations converge on the exact same negative-to-neutral conclusion for retrofitted loop adapters on frozen `Qwen4-35B-A3B`:

1. **`sliderforthewin/Looped-Qwen4-35B-A3B` Own `4,305`-Rollout Controlled Scorecard (`eval_v22/SCORECARD_QWEN4_35B.md`, Dec 7, 2026, `28,672` budget-forced + `avg@3`):**
   - **`v2.2 T=3` (`82.57%` / `80.11%` unforced) vs `stock_t1` (`81.98%` / `79.53%`):** **STATISTICALLY TIED (`+0.59 pp`, `W/L = +31/-28`, `p = 0.795`)** at `1.79×` lower throughput (`1,209.5` vs `2,164.5 tok/s`). Author explicitly retracts earlier `v1.0` single-seed `+18.3 pp` LiveCodeBench jump as sample variance + unforced truncation.
   - **`v2.2 T=2` (`81.03%`):** **REGRESSED `-0.95 pp` vs `stock_t1`**, with `LiveCodeBench v6` plunging **`-8.33 pp`** (`65.00% → 56.67%`).
   - **`v2.2 T=3 + LoopCD (ω=0.15)` (`81.70%`):** **REGRESSED `-0.87 pp` vs `v2.2 T=3`** and `-0.28 pp` vs `stock_t1` (`LCB v6 66.67→63.33%`, `BFCL 93.33→90.83%`, `LCB-DSV41 42.42→39.39%`).
   - **Only causal win:** `-48.9%` think tokens on `Agentic State Planner` (`p = 0.0011`) and `-45.8%` on `HumanEvalFix` (`p = 0.00018`); **zero mean savings on AIME / LiveCodeBench** (`~1.8×` slower wall-clock!).
2. **`bojieli/looped-qwen-controlled` (`MIT`, Dec 2026, matched no-loop twins across 8 models):**
   - **ZERO looped adapters improved accuracy over their matched no-loop twin on ANY model.**
   - On `Qwen4-35B-A3B` across 3 looped designs: **nothing separated from fine-tune-only across seeds** (stock Qwen4 already thinks `6–18×` less than Qwen3.6). Independent 3-repeat rerun of published Looped-Qwen4 scored **`60.0%` looped vs `61.1%` stock** on `LiveCodeBench v6`, and proved the viral `40% → 60%` `AIME 2024 @ 4K` gain was purely a truncation-cap artifact (`90%` vs `91%` uncapped).
3. **`SorcererOfPickles/qwen4-loop-adapter-results` (`MIT`, Dec 6–7, 2026) & `akhila_datta` (`n = 475`):**
   - Measured **`98.5%` identity pass-through**; GSM8K paired (`n = 200`, error-only CE + KL anchoring): `89.5%` vs `88.0%` (`8W/5L`, McNemar `p = 0.58`, NS); MBPP (`n = 30`): `60.0%` vs `60.0%` exact tie; `akhila_datta` (`n = 475`): **`368 vs 368` exact tie at `2×` wall time**. Core diagnosis: frozen `L12..27` is a non-iterable map `f`; `f∘f` sharpens logits (dropping teacher-forced NLL `-5.5%..-24%`!) without adding reasoning capability unless the base model is pre-trained/RLVR-trained to loop.
4. **`rapid-mlx` Dec 13, 2026 Update (`32k` Uncapped vs `8k–12k` Caps):**
   - Replicates the exact cap-truncation signature: strong apparent gains at tight `8k`/`12k` caps (`AIME 24 @ 8k +7.78 pp`), but at uncapped `32k` `AIME 24` **`T=3` drops `-2.22 pp`** (`90.00% → 87.78%`), `Auto` (`91.11%`) is `+1/90` noise, `GPQA-Diamond T=3` drops `-3.53 pp`, `IFEval T=3` drops `-2.00 pp`, and `BigCodeBench-Hard` drops `-2.02 pp`. (Single-seed `LCB v6 dev60` `44/60 → 47/60` is `+3` items — inside the `6–12/60` run-to-run variance measured by `bojieli`!)

---

## 4. `LoopCD` Audit (`arXiv:2609.24196` & `arXiv:2610.02185`) & Harmony System Interactions

### 4.1 Why `LoopCD` Fails on Retrofitted `Qwen4-35B-A3B` (`SM8850`)
- **Paper foundations:** `LoopCD` (`arXiv:2609.24196`, EMNLP 2026 Main; `arXiv:2610.02185`, Liu et al., Oct 2026) contrasts final-loop vs early-loop predictions via **LoopCD-Logits** ($\ell_{\text{cd}} = \ell_T + \omega(\ell_T - \ell_1)$) or **LoopCD-Hidden** ($h_{\text{cd}} = h_T + \omega(h_T - h_1)$). Big published gains (`Ouro-2.6B` AIME24 `61.9% → 73.3%`, `Huginn` HumanEval `22.6% → 31.7%`, `Maxrio9/loopcd-cortheon` `MIT` on `Inkling-2-Mini`: `-49.5%` Python REPL time) occur strictly on **natively pre-trained LoopLMs** using **`LoopCD-Logits` (`ω = 0.5`)**!
- **Why `LoopCD-Hidden` (`ω = 0.15–0.30`) is `NO-GO`:**
  1. **`HanaLLM/looped-qwen4-b2plus-notes` (`MIT`, Dec 6, 2026)** measured `cos(Δ_3, Δ_2) = -0.352` median (`-0.380` mean) across `17,077` tokens on `Looped-Qwen4-35B-A3B`: Pass 3 **oscillates backward** against Pass 2, so positive forward extrapolation (`h_2 + ω(h_2 - h_1)`) **increased state error relative to `h_3` on `99.76%` of general tokens (`99.94%` on AIME)**! (Even `B2+` negative pullback `c = [-0.381, -0.436, -0.400, -0.217]` was statistically tied vs `B3`, McNemar `p = 0.6476`.)
  2. Regressed `sliderforthewin v2.2` **`-0.87 pp`** (`82.57% → 81.70%` at `ω = 0.15`), proved **null across `1,395` paired rows** on `Inkling-2-Mini` (`Maxrio9` `docs/EXPERIMENTS_AND_DECISIONS.md` — explicitly rejected in favor of `LoopCD-Logits`), and on `Qwen3.8` (`R2`, `ω = 0.25`) remained statistically tied with `R0_cm` (`p_boot = 0.8439`, `p_McNemar = 1.0000`) while losing to `R3_base_rsi`.
- **Why `LoopCD-Logits` is `NO-GO` on `SM8850`:** Requires executing **Coda (`L28..39`, 12 MoE layers) + `248,320`-vocab `lm_head` twice per token** (`+30%` trunk + `+4–6 ms/tok` extra `lm_head` DDR), destroying mobile decode speed on top of `T=2/3` Core cost without any proven gain on retrofitted `Qwen4-35B-A3B`.

### 4.2 Exact Harmony Stack Interactions (`dsp/q4_engine.c`, `dsp/qsa_attn.c`, `src/spec_decode.c`)
1. **`DFlash2` Taps (`[19, 23, 27, 31, 35]` -> `block_input` at `L20, 24, 28, 32, 36`, `dsp/q4_engine.c:3269, 3612`):**
   - Two of the five taps (`L20`, `L24`) sit inside Core `[12..28)`. Harmony overwrites `df_taps` during extra passes (`dsp/q4_engine.c:3420`), **AND `src/spec_decode.c:770–775` hard-forces `Q4_SPEC_DFLASH2 -> Q4_SPEC_MTP (draft_n <= 2)` whenever `loop_mode != Q4_LOOP_OFF`** (because `DFlash2` was distilled on `T=1` hidden states — `"has_dflash_bridges": false` in `sliderforthewin` — and `dsp/q4_engine.c:3706` replays extra verify passes serially `K=1` per token with per-token `12`-layer GDN snapshot advance + `q4_dcache_clean`).
   - **Mobile `SM8850` Throughput Consequence:** Dropping from live `T=1 + DFlash2` (**`25.2 tok/s` zm**, `AL = 3.37`, `83%` accept) to `MTP (draft_n <= 2)` + `1.36×–1.80×` Core passes collapses decode to **`~10–13 tok/s` (`Auto`)** and **`~8–11 tok/s` (`T=3`)** — a **`2.0×–2.8×` mobile decode regression**! (Matches `afsozer/hexagon-qwen4` SM8750 C11 code measurements: `10.00 → 7.91 tok/s` `Auto`, `6.42 tok/s` `3x`, even when baseline is `MTP` rather than `DFlash2`!)
2. **`Swift-Qwen4-35B-A3B` 130-Matrix `.q4sc` Overlay (`Apache-2.0`, LIVE PASS on `SM8850`!):**
   - **Mutually Exclusive / Redundant — DO NOT STACK!** `Swift` modifies all 130 dense attention matrices (including all 16 Core layers `L12..27`), invalidating `L27` HC syndrome thresholds (`tau_p1 = 2.536153`, `tau_p2 = 2.607781`) calibrated on vanilla base weights. Worse, `Swift` **already delivers `-54.2%` thinking tokens + `+7.0 pp` coding at `T = 1` with `+0 B` RAM, `0%` decode loss, and HIGHER `DFlash2` acceptance (`89→90%` math, `72→75%` code)** — strictly dominating `sliderforthewin v2.2`'s only real win!
3. **`1M` `4KVP` Paged KV Cache (`commit_p1`, `dsp/qsa_attn.c:2749, 2815, 2852, 2977`):**
   - Harmony's `commit_p1` implementation is cleanly guarded by `!ctx->loop_extra_pass` (`0 B` extra QSA KV RAM at `1M`; total sidecar RAM = `22.81 MiB` `.q4lp` + `25.13 MiB` FP32 Core GDN snap = `+47.94 MiB`, `0 B` when `--loop` unset).
   - **Catch:** `sliderforthewin v2.2` (the only open-gate checkpoint) was trained for `72`-slot per-pass KV, not `commit_p1`, and `Maxrio9` Phase 2 proved shared-cache looping regressed `32K two_hop` retrieval (`20/20 → 18/20`) and broke prefill chunk invariance (`0/2`).

---

## 5. `SM8850` Mobile Pareto Tradeoff: `.q4lp` Loop vs `R0_cm` (`T=1`) vs `T=1 + Swift + RSI`

| Strategy on Redmagic 11 Pro (`SM8850`, `V4_fitq_10g_ac.q4rm`) | Extra RAM | Live Decode `tok/s` | Effective Task Wall-Clock | Expected Accuracy vs `T=1` Base (`R0`) | Verdict |
|---|---:|---:|---:|---|---|
| **`T=1` Base + `DFlash2` (`R0`)** | `0 MiB` | **`25.2 tok/s`** | `1.00×` | Baseline | Shipped baseline |
| **`T=1` + `Swift-Qwen4` `.q4sc` + `DFlash2` + `BS-S1 Q4PC`** | **`0 MiB`** (`434.6 tok/s` warm TTFT) | **`~25.5–26.0 tok/s`** *(higher `DF2` accept!)* | **`~0.46×–0.65×` (`1.5–2.2×` FASTER!)** | **`+7.0 pp` coding**, `-54.2%` think tokens | **TIER-S WINNER** |
| **`T=1` Compute-Matched (`R0_cm`, `2×` budget / voting) + `DFlash2`** | `0 MiB` | **`25.2 tok/s`** | `~2.0×` | Proven **`+5.00 pp`** macro (`Qwen3.8` `strat60`) | Beats closed-gate `T=2` loop |
| **`T=1` + Verifiable `ACE/GEPA RSI` (`R3_base_rsi`) + `Q4PC` + `DFlash2`** | `0 MiB` (`~83` tok rules) | **`~25.0 tok/s`** | **`~1.5–2.0×`** (`<100 ms` warm TTFT) | Proven **`+9.44 pp`** macro (`p = 0.0034`), **`+26.7 pp` Hard Reasoning** | **PARETO FRONTIER OWNER** |
| **`Q4LP` `rapid-mlx` (`Auto` / `T=3`, `98.50%` identity)** | `+47.9 MiB` | `~9–13 tok/s` (`MTP`) | `~1.8–2.5×` | **`-2.0 to -3.5 pp`** uncapped / `0` real lift | **HARD `NO-GO`** |
| **`Q4LP` `sliderforthewin v2.2` (`T=3` / `Auto`, `95.93%` id.)** | `+47.9 MiB` | `~8–12 tok/s` (`MTP`) | `~1.3–2.5×` (slower on math/code) | **Statistical tie (`+0.59 pp`, `p = 0.795`)**; `T=2` `-0.95 pp`; `+LoopCD` `-0.87 pp` | **`NO-GO` for default** *(opt-in CLI only)* |

### Concrete Action Items & Future Re-Entry Bar
1. **Do NOT bundle any `.q4lp` sidecar in the Harmony flagship release or Play APK**, and leave `loop_cd_omega = 0.0f` disabled. Keep Harmony's existing opt-in `--loop <path.q4lp>` engine code strictly behind opt-in CLI for researchers (`0 B` overhead when unset).
2. **One-line Hygiene Patch for `tools/pack_loop_q4lp.py` (when convenient, non-blocking):** Auto-detect one-centered (`mean ≈ 1.0`) vs zero-centered (`mean ≈ 0.0`) sidecar `norm.weight` tensors so `rapid-mlx` / `alesha_v3` inputs never suffer the `2.0×` double-offset norm bug, and print/enforce the `mean |tanh(g_state)| >= 3.0%` (`eff_identity <= 97.0%`) open-gate diagnostic!
3. **Re-Entry Trigger (Only Flip to `GO` If All 3 Hold):** An `Apache-2.0`/`MIT` **RLVR/GSPO-trained** (or natively looped) checkpoint that (a) passes **`mean |tanh(g_state)| >= 3.0%` AND open mixers**, (b) beats **both compute-matched `T=1` (`R0_cm`) and `T=1 + Swift + RSI`** on paired uncapped `32K` evals at `p < 0.05`, and (c) ships a **loop-compatible `DFlash2` bridge** so mobile decode stays `>= 18 tok/s` on `SM8850`.

---

## 6. Verified Canonical Primary Sources (All HTTP 200 & OSI-Audited)

1. **`sliderforthewin/Looped-Qwen4-35B-A3B` (`MIT` — `v2.2` weights + `4,305`-rollout scorecard):** https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B · https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/blob/main/eval_v22/SCORECARD_QWEN4_35B.md
2. **`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B` & `-4bit-MLX` (`Apache-2.0` — `commit_p1` weights & `32k` evals) + `raullenchai/Rapid-MLX` (`Apache-2.0`):** https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B · https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX · https://github.com/raullenchai/Rapid-MLX/blob/main/rapid_mlx/models/qwen4_loop.py
3. **`afsozer/hexagon-qwen4` (`MIT` — `qwen4_loop.h` & SM8750 `v1.1` benchmarks):** https://github.com/afsozer/hexagon-qwen4 · https://github.com/afsozer/hexagon-qwen4/blob/main/src/qwen4_loop.h · https://github.com/afsozer/hexagon-qwen4/blob/main/scripts/pack_loop_sidecar.py
4. **Independent Controlled Replications (`MIT`):** https://github.com/bojieli/looped-qwen-controlled · https://github.com/SorcererOfPickles/qwen4-loop-adapter-results/blob/master/README.en.md · https://github.com/HanaLLM/looped-qwen4-b2plus-notes
5. **`LoopCD` Papers & `LoopCD-Hidden` vs `LoopCD-Logits` Receipts (`MIT`):** https://arxiv.org/abs/2609.24196 · https://arxiv.org/abs/2610.02185 · https://github.com/Maxrio9/loopcd-cortheon/blob/main/docs/EXPERIMENTS_AND_DECISIONS.md
6. **Training-Free QSA-Only Looping (`Apache-2.0`):** https://huggingface.co/54rt1n/Qwen4-35B-A3B-Sparse-Looped
7. **Prior `Qwen3.8 v3.1` Reference Adapter (`MIT`):** https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B
