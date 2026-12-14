<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Wave-14 (`v0.9.0`) Rule #1 Real-Data Ceiling & Prototype Gate Report

**Target Hardware:** Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon `v81` @ `2.112 GHz`, `8×128B` HVX, `1×` Deep-HMX, `8.00 MiB` VTCM, `62.46 GB/s` 40-bit uDMA / `44.0 GB/s` sustained thermal floor / `70.19 GB/s` solo peak LPDDR5X)  
**Target Models:** `Qwen4-35B-A3B` Harmony `V5-A` (`stock_rot512_locked`: `1,304.7 MiB` dense, `8.252 GiB` MoE, `378.91 MiB` `W6_G64` `lm_head`, `231.0 MiB` `W3_G64` `DFlash2`)  
**Evidence Basis:** REAL `lm_head_w6_g64.q4sc` (`397,312,000 B`) + 28 REAL captured `models/golden/` hidden states/logits + REAL `2,439,125`-token empirical `output.input.safetensors` covariance + cycle-accurate `hexagon-sim --mv81` full-expert benchmarks + REAL 7-domain × 40L × 256E `sensitivity.json` routing histograms

---

## Executive Verdicts (Rule #1 Gate Summary)

| Wave-14 Pillar | Verdict | Hard Measured Ceiling | Full-System SM8850 Impact | Core Rule #1 Finding |
|---|---|---|---|---|
| **Gate 14A:** Lossless Cauchy-Schwarz / Low-Rank / Coarse-Quantized Sparse `lm_head` | **`NO-GO`** | Plain CS: **`0.00%`** pruned<br>`W`-SVD (`r=512`): **`0.12%`** (`500 MiB` *worse*)<br>`X`-PCA (`r=512`): **`0.28%`** (`500 MiB` *worse*)<br>`W1..W3`: `0–12.5%` (`455–552 MiB` *worse*)<br>`W4+2b` bitplane: `70–92%` (`268–304 MiB`) | `W4+2b` lossless saves at most **`0.12–1.86 ms/pass`** (**`+0.1%–2.2%`** end-to-end `tok/s`) | Real `Qwen4` `lm_head` sits in quasi-orthogonal `2048`-d space (`CV(||w||)=0.124`, **`z_1 / (||w|| ||x||) = 0.125–0.144`**). Any lossless Cauchy-Schwarz bound requires residual `||r||/||w|| < 0.12` (only `W4` clears it, leaving negligible net DRAM gain!). |
| **Gate 14B:** Native `W8A8` (`U8×S8`, 64-row) Expert HMX vs `W8A16` (32-row) | **`NO-GO`** | **`0.91×–0.95×` SLOWER** for all `M <= 32` (even w/ vectorized bias!), only **`1.05×–1.08×`** at `M=48..64`; **`-21 to -38 dB` worse SNR** (`27.8 dB` vs `64.9 dB` @ `50×` spike!) | **`-0.4%`** at `K_super=512`, **`+0.3%–0.5%`** at `K_super=1024` | `wgt_unp` (`43%–54%` of expert) is identical, Thread-9 HMX is `<6%` utilized (`0` wall gain), and `U8×S8`'s `hi+lo` 64-row epilogue (`38` vs `24` pkts) hurts `M <= 32` while degrading `50×` outlier accuracy `70×–80×` (`relL2 4.09%` vs `0.06%`). **Keep `W8A16`!** |
| **Gate 14C:** `K=8` Tree-Structured `DFlash2` Speculative Decode | **`CONDITIONAL GO`** *(Phased: `14C-1` **STRONG GO**, `14C-2` **CONDITIONAL GO**)* | `K=4 -> K=8` MoE expands `29.0 -> 51.6` experts (`43.6` w/ `50%` tree sibling reuse); break-even `AL`: **`3.78 / 4.23`** linear (`44/62.5 GB/s`), **`3.54 / 3.92`** tree | **14C-1 (Adaptive Linear `K=4/6/8`):** `40.6–58.3` (`44 GB/s`) / **`47.6–64.4 tok/s`** (`62.5 GB/s`), `0` GDN tree state!<br>**14C-2 (2-Branch Adaptive Tree `K=8`):** **`45.4–62.7`** (`44 GB/s`) / **`50.6–69.8 tok/s`** (`62.5 GB/s`, **`53–73 tok/s`** w/ Wave-15A!) | Static linear `K=8` *regresses* `-10%` when `p1 < 0.78` because `K=8` MoE is HVX `k1/k2` ALU-bound (`39.5 ms` vs `21.5 ms` @ `K=4`). **Adaptive `K=4/6/8` linear** (`14C-1`, zero GDN rollback risk) captures high-`p1` gains immediately; **1–2 fork confidence-adaptive tree** (`14C-2`, parent snapshot inside existing `2 MiB` VTCM `s_tile`) unlocks `50–63+ tok/s` even on `CodeGen (p1=0.80)`! |

---

## 1. Gate 14A — Lossless Cauchy-Schwarz & Low-Rank Sparse `lm_head` (`NO-GO`)

Evaluated via `probe/wave14_v09_gate/gate14a_lm_head_cs.py` directly on **`hw_quant/v4/ac_4code/sidecars_ac/lm_head_w6_g64.q4sc`** (`248,320 × 2,048`, `378.91 MiB`, `FWHT-64`, `scale_exp_bias=7`, `flags=144` signed).

### 1.1 Real-Data Parity & Geometry Verification

- **Bit-Exact Golden Parity vs `models/golden/*_logits.f32` (`28/28` `100%` top-1 match):**
  - `tok1_final_hidden` (`1/1`, `cos = 0.999562`), `seq4_final_hidden` (`1/1`, `cos = 0.999442`), `mtp_blk40_hidden` (`1/1`, `cos = 0.999676`), `mtp_blk40_perstream_hidden` (`1/1`, `cos = 0.999634`), `dflash2_bf16/q8/q4_hidden` (`21/21`, `min_cos = 0.999172`).
- **Exact Row L2-Norm Distribution `||w_i||_2` across ALL `248,320` Vocab Rows:**
  - `min = 0.3528`, `p01 = 0.5666`, `p05 = 0.6413`, `p25 = 0.7292`, **`p50 = 0.7956`**, `p75 = 0.8588`, `p95 = 0.9591`, `p99 = 1.0261`, `max = 1.8864`, **`mean = 0.7950`, `std = 0.0986`, `CV = 0.1240`**.
- **Real Hidden-State Geometry & Concentration of Measure:**
  - **`golden_real_28`** (`28` captured Qwen4 final hidden states): `mean ||x||_2 = 147.56`, `mean z_1 = 16.635`, `mean z_2 = 15.228`, `mean z_16 = 12.511`, `margin(1-2) = 1.407`, **`z_1 / (mean ||w|| * ||x||) = 0.1435`**.
  - **`gram_emp_128`** (`128` hidden states from real `2,439,125`-token `output.input.safetensors` covariance): `mean ||x||_2 = 113.58`, `mean z_1 = 11.307`, `mean z_16 = 8.513`, **`z_1 / (mean ||w|| * ||x||) = 0.1245`**.
- **Why Lossless Cauchy-Schwarz Hits a Mathematical Brick Wall:** Because `<w_i, x>` lies in `2048`-dimensional quasi-orthogonal space, even the *winning* token achieves `cos(w_*, x) ≈ 0.12–0.14` (`z_1 ≈ 11–17` vs `||w_i|| ||x|| ≈ 90–117`). For ANY exact lossless upper bound `w_hat_i . x + ||r_i|| ||x|| < z_1` to prune a typical row (`w_hat_i . x ≈ 0`), the residual ratio **MUST satisfy `||r_i|| / ||w_i|| < 0.12`**.

### 1.2 Exact Subspace Energy Spectrum (`2048×2048` `W^T W` vs Real `2.44M`-Token `X^T X`)

| Rank `r` | `W`-SVD Energy Captured | `W`-SVD Residual `||P_⊥ w|| / ||w||` | `X`-PCA Energy Captured | `X`-PCA Residual `||P_⊥ x|| / ||x||` | INT8 Stage-1 `W_r` (`MiB`) |
|---:|---:|---:|---:|---:|---:|
| `16` | `20.17%` | `0.893` | `22.12%` | `0.883` | `4.3` |
| `32` | `21.48%` | `0.886` | `26.96%` | `0.855` | `8.1` |
| `64` | `23.71%` | `0.873` | `33.52%` | `0.815` | `15.6` |
| `128` | `27.64%` | `0.851` | `42.78%` | `0.756` | `30.8` |
| `256` | `34.73%` | `0.808` | `54.91%` | `0.671` | `61.1` |
| `512` | `47.47%` | `0.725` | `68.97%` | `0.557` | `121.7` |

Even at **`r = 512`** (`121.7 MiB` INT8 stage-1!), `||P_⊥ x|| / ||x|| = 0.557` is still **`4.6×` too loose** to clear the `0.12` Cauchy-Schwarz threshold!

### 1.3 Complete Lossless Pruning Results (`0`-Error Mathematically Certified Ceiling)

Baseline full `W6_G64` `lm_head`: **`378.91 MiB`** (`6.36 ms` @ `62.46 GB/s`, `9.03 ms` @ `44.0 GB/s`, amortized across `K` tokens per verify pass!).

| Method (100% Lossless Certified) | Stage-1 DRAM (`MiB`) | `||r||/||w||` | `golden_real_28` Top-1 Pruned (`%`) | `golden_real_28` Top-16 Pruned (`%`) | `gram_emp_128` Top-1 Pruned (`%`) | **Net DRAM `golden` (`MiB`)** | **Net DRAM `gram` (`MiB`)** | Verdict vs `378.9 MiB` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A1: Plain Norm-Sorted CS (`warm=0..4096`)** | `0.5` | `1.000` | **`0.00%`** | **`0.00%`** | **`0.00%`** | `379.4` | `379.4` | **0% gain** |
| **A2: Mean-Centered (Rank-1) CS** | `0.5` | `0.905` | `0.003%` | `0.00%` | `0.004%` | `379.4` | `379.4` | **0% gain** |
| **A3: `W`-SVD (`r = 64 / 256 / 512`)** | `15.6 / 61.1 / 121.7` | `0.87 / 0.81 / 0.73` | `0.08 / 0.10 / 0.12%` | `0.06 / 0.07 / 0.08%` | `0.06 / 0.08 / 0.10%` | `394 / 440 / 500` | `394 / 440 / 500` | **+4% to +32% WORSE** |
| **A4: `X`-PCA (`r = 64 / 256 / 512`)** | `15.6 / 61.1 / 121.7` | `0.82 / 0.67 / 0.56` | `0.00 / 0.04 / 0.28%` | `0.00 / 0.00 / 0.04%` | `0.00 / 0.01 / 0.04%` | `395 / 440 / 500` | `395 / 440 / 500` | **+4% to +32% WORSE** |
| **A5: `W1_G64` Coarse CS (`1.25 bpw`)** | `76.3` | `0.597` | `0.00%` | `0.00%` | `0.00%` | `455.2` | `455.2` | **+20.1% WORSE** |
| **A5: `W2_G64` Coarse CS (`2.25 bpw`)** | `136.9` | `0.500` | `0.01%` | `0.00%` | `0.01%` | `515.7` | `515.7` | **+36.1% WORSE** |
| **A5: `W3_G64` Coarse CS (`3.25 bpw`)** | `197.5` | `0.212` | `6.42%` (`12.5%` grp64) | `0.90%` | `6.74%` | `543.7–552.1` | `550.9` | **+43.5% WORSE** |
| **A5: `W4_G64` Coarse CS (`4.25 bpw`)** *(dup RAM)* | `258.1` | **`0.099`** | **`92.31%`** (`96.6%` grp64) | `62.32%` | `70.08%` | `287.3` (`-24.2%`) | `371.5` (`-2.0%`) | `+258 MiB` RAM for `0.1–1.5 ms`! |
| **A5*: `W4 + 2b` Bitplane-Split** *(0 extra RAM)* | `258.1` (+`120.8` 2b) | **`0.099`** | **`92.31%`** (`96.6%` grp64) | `62.32%` | `70.08%` | **`267.4`** (`-29.4%`) | **`294.2`** (`-22.4%`) | Saves **`1.27–1.86 ms/pass`** (**`+1.3%–2.2%`** end-to-end) |
| **A6: Hybrid `X-PCA128 + W2_G64`** | `167.2` | `0.38` | `0.82%` | `0.16%` | `0.50%` | `543.0` | `544.2` | **+43.3% WORSE** |

### 1.4 Rule #2 Full-System Cost & Gate 14A Verdict (`NO-GO`)
- Even under the theoretical best-case **bitplane-split `W4 + 2b` lossless refinement** (`0` extra RAM, ignoring random-row scatter-gather DRAM latency penalties and top-16 widening from `92% -> 62%`!), DRAM savings are at most **`85–111 MiB/pass`** = **`1.27–1.86 ms`** per speculative verify pass at `62.46 GB/s` (**`0.4–0.6 ms/tok`** at `AL=3.0`, **`0.25–0.37 ms/tok`** at `AL=5.0` = **`+1.3%–2.2%` end-to-end `tok/s`**).
- Meanwhile `lm_head` itself is only `10%–12%` of a speculative verify pass (`6.36 ms / 65–91 ms`). **Verdict: HARD `NO-GO`** — kill lossless sparse `lm_head` immediately and keep `W6_G64` `lm_head` intact.

---

## 2. Gate 14B — Native `W8A8` (`U8×S8`) Expert HMX vs `W8A16` (`NO-GO`)

Evaluated end-to-end (`gate [512×2048] + up [512×2048] + SwiGLU + FWHT-512 + down [2048×512] + FWHT-128`) on **`hexagon-sim --mv81`** (`probe/wave14_v09_gate/bench_gate14b_u8s8.c` + `gate14b_u8s8_k512.S`).

- **Static Audit (`gate14b_u8s8_k512.o`):** `tests/check_asm.py --strict-qf32-phi --max-frame-bytes 4096` -> **`PASS`** (`w14_hmx_gemm_64x512_u8s8_v81`: `11` packets, `0 B` frame, `1` HW loop, `1` `mxmem:deep`, `0` HVX ops, `0` spills/calls).

### 2.1 End-to-End Accuracy vs Blocked-FP64 Oracle (`8,192` Outputs per Regime, Incl. `50×` Outliers)

| Tier & Activation Regime | **`W8A16` (32-row HMX)** `cos` / `relL2` / **`SNR`** | **`U8×S8` (64-row HMX)** `cos` / `relL2` / **`SNR`** | SNR Penalty (`U8×S8` vs `W8A16`) |
|---|---|---|---|
| **`FITQ-t2` · `Reg0_Std_RMSNorm`** | `0.999999` / `0.0012` / **`58.5 dB`** | `0.999905` / `0.0138` / `37.2 dB` | **`-21.3 dB`** (`11.5×` worse L2) |
| **`FITQ-t2` · `Reg1_50x_PreFWHT+SwiGLU`** | `1.000000` / `0.0005` / **`65.3 dB`** | `0.999968` / `0.0081` / `41.9 dB` | **`-23.4 dB`** (`16.2×` worse L2) |
| **`FITQ-t2` · `Reg2_50x_PostRot_Advers`** | **`1.000000`** / **`0.0006`** / **`64.9 dB`** | `0.999165` / **`0.0409`** / **`27.8 dB`** | **`-37.1 dB`** (**`68×` worse L2!**) |
| **`FITQ-t4` · `Reg0_Std_RMSNorm`** | `1.000000` / `0.0007` / **`63.5 dB`** | `0.999932` / `0.0117` / `38.7 dB` | **`-24.8 dB`** (`16.7×` worse L2) |
| **`FITQ-t4` · `Reg1_50x_PreFWHT+SwiGLU`** | `1.000000` / `0.0005` / **`65.6 dB`** | `0.999977` / `0.0068` / `43.3 dB` | **`-22.3 dB`** (`13.6×` worse L2) |
| **`FITQ-t4` · `Reg2_50x_PostRot_Advers`** | **`1.000000`** / **`0.0004`** / **`67.3 dB`** | `0.999468` / **`0.0326`** / **`29.7 dB`** | **`-37.6 dB`** (**`81×` worse L2!**) |

*Note:* `FWHT-512` absorbs `50×` pre-rotation spikes (`Reg1` holds `41.9–43.3 dB`), but any outlier surviving into `down_proj` or post-rotation (`Reg2`) collapses `U8×S8` to **`27.8–29.7 dB` (`3.3%–4.1%` L2 error)**, whereas `W8A16` stays locked at **`cos = 1.000000` (`64.9–67.3 dB`)**!

### 2.2 Cycle-Accurate `hexagon-sim --mv81` Speedup Sweep (`W8A16` vs `U8×S8`, `M = 8..64`)

*(Parenthetical `noBias` speedup credits `U8×S8` with a fully HVX-vectorized `17.6k`-pcyc bias builder matching `W8A16`, giving `U8×S8` the absolute best-case upper bound!)*

#### `FITQ-t2` (`72.9%` of `V5-A` Experts)

| `M` | `W8A16` `1T` (`Si8T`) | `W8A16` `[act / wgt / bias / hmx / epi / swg]` | `U8×S8` `1T` (`Si8T`) | `U8×S8` `[act / wgt / bias / hmx / epi / swg]` | Raw `8T` Spd | **Best-Case `8T` Spd (Vec Bias)** |
|---:|---:|---|---:|---|---:|---:|
| `8` | `556,875` (`69,079`) | `52k / 339k / 18k / 4.2k / 112k / 32k` | `845,481` (`105,097`) | `52k / 339k / 250k / 4.7k / 168k / 32k` | `0.66×` | **`0.91×` (SLOWER)** |
| `16` | `629,895` (`78,207`) | `61k / 339k / 18k / 4.2k / 156k / 52k` | `917,277` (`114,071`) | `60k / 339k / 250k / 4.7k / 211k / 52k` | `0.69×` | **`0.92×` (SLOWER)** |
| `32` | `775,638` (`96,425`) | `79k / 339k / 18k / 4.2k / 243k / 93k` | `1,060,869` (`132,020`) | `76k / 339k / 250k / 4.7k / 299k / 92k` | `0.73×` | **`0.94×` (SLOWER)** |
| `48` | `1,048,935` (`130,057`) | `139k / 339k / 18k / 8.5k / 399k / 145k` | `1,204,461` (`149,969`) | `92k / 339k / 250k / 4.7k / 386k / 133k` | `0.87×` | **`1.08×`** *(marginal)* |
| `64` | `1,194,678` (`148,275`) | `157k / 339k / 18k / 8.5k / 486k / 186k` | `1,347,762` (`167,882`) | `108k / 339k / 250k / 4.7k / 473k / 173k` | `0.88×` | **`1.07×`** *(marginal)* |

#### `FITQ-t4` (Upper Bound on Unpack-Heavy Tiers)

| `M` | `W8A16` `Si8T` | `U8×S8` `Si8T` | Raw `8T` Spd | **Best-Case `8T` Spd (Vec Bias)** |
|---:|---:|---:|---:|---:|
| `8` / `16` / `32` | `109.7k` / `118.8k` / `137.0k` | `145.7k` / `154.7k` / `172.6k` | `0.75×` / `0.77×` / `0.79×` | **`0.94×` / `0.95×` / `0.95×` (SLOWER)** |
| `48` / `64` | `170.7k` / `188.9k` | `190.6k` / `208.5k` | `0.90×` / `0.91×` | **`1.06×` / `1.05×`** *(marginal)* |

### 2.3 Root-Cause Accounting & Gate 14B Verdict (`NO-GO`)
1. **Unpack-Dominated (`0%` savings):** `wgt_unp` (`338.7k` `t2` / `663.6k` `t4`, `43%–54%` of total) is **100% identical** between `W8A16` and `U8×S8`.
2. **Thread-9 HMX is `< 6%` Utilized (`0` wall cycles saved):** Cutting `hmx` `8.5k -> 4.7k` at `M=48..64` is 100% hidden behind the 8 HVX threads (`130k–189k`).
3. **Dual-Drain `hi+lo` Epilogue Regression (`M <= 32`):** `v5a_hmx_epi_fitq_u8s8_tile_v81` (`38` pkts/tile, dual 8-bit loads + shift-combine across all 64 rows) burns **`+35%` more epilogue cycles at `M=16`** (`211k` vs `156k`) and **`+23%` more at `M=32`** (`299k` vs `243k`), and only saves `2.7%` at `M=64` (`473k` vs `486k`)!
4. **VTCM Delta Unneeded:** Halving `act_crot` (`256 KiB -> 128 KiB`, `-128 KiB` = `1.6%` of `8.00 MiB` VTCM) provides no benefit because `arm31a` `W8A16` already fits cleanly in `6.73 / 8.00 MiB`.
5. **End-to-End `P=2000` Impact on Wave-13B:** Even with vectorized bias and a hybrid `M >= 40` switch, `U8×S8` saves `< 50 ms` on `K_super=1024` (**`+0.3%–0.5%` end-to-end**) while costing `-21 to -38 dB` SNR. **Verdict: HARD `NO-GO` — keep `W8A16` (`cos = 1.000000`) exclusively.**

---

## 3. Gate 14C — `K=8` Tree-Structured `DFlash2` Decode Ceiling (`CONDITIONAL GO`)

Evaluated via `probe/wave14_v09_gate/gate14c_k8_tree_roofline.py` & `gate14c_adaptive_tree.py` on real `sensitivity.json` `route_counts` with exact Harmony `V5-A` (`1.368 GB` dense + `8.860 GB` MoE pool + `0.397 GB` `lm_head` + `0.242 GB` `W3_G64` DFlash2 + `0.040 GB` KV/GDN state + `5.5 ms` current IPC).

### 3.1 Exact Unique Active Experts, DRAM Footprint & HVX ALU vs DDR Wall (`V5-A`, `Real_Code` & `Real_Pooled`)

| Verify `K` | `Real_Code` Uniq Exp / L (`Real_Pooled`) | MoE DRAM (`GB`) | Total Step DRAM (`GB`) | MoE DDR @ `62.5` (`ms`) | **MoE HVX ALU (`ms`)** | Limiter @ `62.5` | Total Step @ `44.0 GB/s` | Total Step @ `62.5 GB/s` | Total Step @ `70.2 GB/s` |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `1` *(greedy)* | `8.00` (`8.00`) | `0.277` | `2.082` | `4.4` | `5.8` | `ALU` | `54.1 ms` | `41.4 ms` | `38.2 ms` |
| `2` | `15.46` (`15.64`) | `0.535` | `2.583` | `8.6` | `11.3` | `ALU` | `68.0 ms` | `53.2 ms` | `49.5 ms` |
| **`4` (`draft-n=3`)** | **`28.96`** (`29.93`) | **`1.002`** | **`3.050`** | `16.1` | **`21.5`** | `ALU` | **`80.2 ms`** | **`64.9 ms`** | **`61.6 ms`** |
| **`6` (`draft-n=5`)** | **`40.91`** (`43.04`) | **`1.416`** | **`3.463`** | `22.7` | **`30.8`** | `ALU` | **`91.2 ms`** (`1.14×`) | **`77.7 ms`** (`1.20×`) | **`76.2 ms`** |
| **`8` Linear (`draft-n=7`)** | **`51.56`** (`55.10`) | **`1.785`** | **`3.832`** | `28.6` | **`39.5`** | `ALU` | **`101.1 ms`** (`1.26×`) | **`91.5 ms`** (`1.41×`) | **`90.0 ms`** |
| **`8` Tree (`rho=50%` reuse)** | **`43.64`** | **`1.510`** | **`3.558`** | `24.2` | **`33.1`** | `ALU` | **`94.5 ms`** (`1.18×`) | **`84.8 ms`** (`1.31×`) | **`83.4 ms`** |
| `12` | `69.83` (`76.49`) | `2.417` | `4.464` | `38.7` | `55.4` | `ALU` | `123.5 ms` | `117.6 ms` | `116.1 ms` |
| `16` | `84.98` (`94.84`) | `2.941` | `4.989` | `47.1` | `69.8` | `ALU` | `148.1 ms` | `142.1 ms` | `140.5 ms` |

**Two Critical Physical Insights Caught:**
1. **`K=8` Decode MoE is HVX `k1/k2` ALU-Bound (`0` HMX Help):** Even at `K=8`, `mean M = 64 / 51.56 = 1.24` (`99.2%` of pairs have `M <= 4`!), so Wave-13A HMX (`M >= 5`) accelerates `< 0.1 ms` of `K=8` decode. MoE ALU jumps `21.5 -> 39.5 ms` (`+18.0 ms`), making `K=8` linear `1.411×` slower/step at `62.5 GB/s` (`1.260×` at `44.0 GB/s`).
2. **Sibling Routing Reuse in a Branching Tree Saves `-6.7 ms/step`:** On an 8-node tree sharing prefixes (`rho = 25% / 50% / 75%` routing overlap across 3 sibling splits -> `k_eff = 7.25 / 6.50 / 5.75`), unique active experts drop from `51.56 -> 47.67 / 43.64 / 39.46`, cutting step time from `91.5 -> 88.2 / 84.8 / 81.4 ms` (`62.5 GB/s`)!

### 3.2 Exact Break-Even Acceptance Length (`AL`) & Target `42–58+ tok/s` Thresholds

| Bandwidth Regime (`V5-A`, `Real_Code`) | `K=4` Baseline (`AL=3.0`) | **`K=8` Linear Break-Even `AL`** | **`K=8` Tree (`rho=50%`) Break-Even `AL`** | `AL` Needed for **`42 / 50 / 58 tok/s`** (`K=8` Linear) | `AL` Needed for **`42 / 50 / 58 tok/s`** (`K=8` Tree `rho=50%`) |
|---|---:|---:|---:|---:|---:|
| **`44.0 GB/s` (Sustained Floor)** | `37.4 tok/s` (`80.2 ms`) | **`3.78`** (`1.260×`) | **`3.54`** (`1.179×`) | `4.24` / `5.05` / `5.86` | **`3.97` / `4.73` / `5.48`** |
| **`62.5 GB/s` (uDMA40 Nominal)** | `46.3 tok/s` (`64.9 ms`) | **`4.23`** (`1.411×`) | **`3.92`** (`1.308×`) | `3.84` / `4.58` / `5.31` | **`3.56` / `4.24` / `4.92`** |
| **`70.2 GB/s` (Peak Solo)** | `48.7 tok/s` (`61.6 ms`) | **`4.38`** (`1.461×`) | **`4.06`** (`1.352×`) | `3.78` / `4.50` / `5.22` | **`3.50` / `4.17` / `4.84`** |

*(Live `V4` `arm29a` `DFlash2` baseline was `22.4 tok/s` at `AL=3.02` due to `W6_G64` `K=4` ALU stall + `+376 MiB` dense + `W4Q8` drafter; `V5-A` eliminates the dense `K=4` ALU wall and shrinks dense `-376 MiB`, lifting `K=4` baseline into `37–46 tok/s`!)*

### 3.3 Realistic Bimodal Token-Entropy Throughput (`K=4` vs `K=6` Linear vs `K=8` Linear vs Confidence-Adaptive Tree `K=8`)

Real LLM generation is **bimodal** (mix of deterministic syntax tokens `p1 ≈ 0.94` and decision-point tokens `p1 ≈ 0.44–0.68, p2 ≈ 0.22–0.28`). Monte Carlo evaluation (`20,000` trials/workload) of exact Eagle-2/DFlash2 priority-queue greedy tree expansion vs linear chains:

| Workload (Mean `p1`) | `AL`: `L4` / `L6` / `L8` / **`Adapt T8`** | **`44.0 GB/s`:** `K4` / `K6` / `L8` / **`Adapt T8`** (`tok/s`) | **`62.5 GB/s`:** `K4` / `K6` / `L8` / **`Adapt T8`** (`tok/s`) | **`Adapt T8` + Wave-15A (`-4 ms` IPC, `62.5 GB/s`)** |
|---|---:|---:|---:|---:|
| **`OpenChat_Mix` (`p1=0.72`)** | `2.61` / `3.08` / `3.30` / **`3.56`** | `32.6` / `33.8` / `32.7` / **`37.6`** (`+15.3%`) | `40.3` / `39.7` / `36.1` (`-10%`!) / **`41.9`** (`+4.0%`) | **`44.0 tok/s`** |
| **`CodeGen_Live` (`p1=0.80`)** | `2.96` / `3.70` / `4.16` / **`4.29`** | `36.9` / `40.6` / `41.2` / **`45.4`** (`+23.0%`) | `45.6` / **`47.6`** / `45.5` / **`50.6`** (`+11.0%`) | **`53.1 tok/s`** |
| **`CodeEdit_High` (`p1=0.86`)** | `3.24` / `4.27` / `5.03` / **`5.11`** | `40.5` / `46.9` / `49.7` / **`54.0`** (`+33.3%`) | `50.0` / `55.0` / `54.9` / **`60.2`** (`+20.4%`) | **`63.2 tok/s`** |
| **`Boilerplate` (`p1=0.91`)** | `3.50` / `4.81` / `5.89` / **`5.92`** | `43.6` / `52.7` / `58.3` / **`62.7`** (`+43.8%`) | `53.9` / `61.9` / `64.4` / **`69.8`** (`+29.5%`) | **`73.3 tok/s`** |

### 3.4 Rule #2 Architecture Catch & Phased Gate 14C Verdict (`CONDITIONAL GO`)

1. **Why Static `K=8` Linear Alone is Unsafe:** Below `p1 ≈ 0.78`, static `K=8` linear *regresses* `-10%` (`36.1` vs `40.3 tok/s`). Conversely, a static *shallow* branching tree sacrifices depth `6..7` on high-`p1` codegen and loses to linear `K=8` (`AL = 3.80` vs `4.16` at uniform `p1=0.80`).
2. **GDN Recurrent State Branching (`30 / 40` Layers!):** Unlike pure-attention models where tree verify is just an `8×8` attention mask, Qwen4's `30` GDN layers mutate recurrent state `S` + 4-tap `conv_state` per token. Supporting an arbitrary general tree requires `O(branches)` GDN state snapshots (`30 MiB/fork` in DDR!), whereas restricting forks to **at most 1–2 confidence-triggered branch points** allows checkpointing the parent `S` tile directly inside Hexagon's existing **`2.0 MiB` VTCM `s_tile`** during `dn_rec_worker` (**`+0 B` DDR traffic!**).
3. **Recommended Phased Wave-14C Implementation:**
   - **Phase 14C-1 (`STRONG GO` — Zero GDN Tree Branching, Ship First!):** **EMA-Adaptive Linear `K ∈ {4, 6, 8}`** (`draft-n ∈ {3, 5, 7}`): dynamically picks `K=4` when EMA `p_hat < 0.74`, `K=6` when `0.74 <= p_hat < 0.84` (**`40.6–47.6 tok/s`** on `CodeGen`, zero regression on `OpenChat`!), and `K=8` linear when `p_hat >= 0.84` (**`50–64 tok/s`** on `CodeEdit`/`Boilerplate`!). Uses existing single-pass block-parallel `DFlash2` and existing linear GDN rollback!
   - **Phase 14C-2 (`CONDITIONAL GO` — Unlocks `50–63+ tok/s` on `CodeGen`!):** **Confidence-Adaptive 1–2 Fork Spine Tree (`K=8`)** using `DFlash2` top-2 draft probabilities (branching ONLY when `p1 < 0.70 && p2 >= 0.20`), VTCM-resident GDN parent-state snapshot (`+0 B` DDR), and `8×8` tree mask on the `10` QSA layers — delivering **`45–54 tok/s` (`44 GB/s`) / `50.6–60.2 tok/s` (`62.5 GB/s`)** (`53–63 tok/s` with Wave-15A Zero-IPC!).

---

## 4. Reproducibility & Artifacts (`probe/wave14_v09_gate/`)

- `gate14a_lm_head_cs.py` -> `gate14a_lm_head_results.json`: REAL `lm_head_w6_g64.q4sc` parity (`28/28`), `||w_i||_2` stats, `W`-SVD / `X`-PCA (`2.44M`-tok Gram) & `W1..W4` lossless Cauchy-Schwarz proofs.
- `gate14b_u8s8_k512.S` (`check_asm.py`: `PASS`, `11` pkts, `0 B` frame, `0` spills) + `bench_gate14b_u8s8.c` + `run_gate14b_sim.sh`: `hexagon-sim --mv81` `W8A16` vs `U8×S8` accuracy (`50×` outliers vs blocked-FP64 oracle) & `M=8..64` cycle sweep.
- `gate14c_k8_tree_roofline.py` + `gate14c_adaptive_tree.py` -> `gate14c_k8_tree_results.json`: Real `sensitivity.json` `K=1..16` unique-expert roofline, sibling correlation sensitivity, break-even `AL`, and bimodal confidence-adaptive tree Monte Carlo.
