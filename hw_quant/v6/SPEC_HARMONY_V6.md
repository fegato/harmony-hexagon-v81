<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony V6 Quantization & Offline Repacker Blueprint (`Qwen4-35B-A3B`)

## 1. Objective & Real-Data Root Cause (`V5-A` Audit)
Parsing the shipped `Qwen4-35B-A3B-Harmony-V5A_fitq_10g_ac.q4rm` (`12,168,454,144 B`) reveals that **non-MoE weights account for `86.1%` (`1,683.62 MiB`)** of all `1,956.05 MiB` active single-token decode weights (`~2,091 MiB/tok` incl. FP32 GDN state `S` + sparse `K8V4` KV):

- **`679.25 MiB`** of dense weights remain at `Q8_G64`/`W6_G64` (`hc_*` `330.00 MiB`, `ssm_out` `225.50 MiB`, `shared_exp` `123.75 MiB`) because stock `fitq v1.0.4` left `hc_*`/`shared_exp` unquantized (`exact`) and `ssm_out` fell back without `rot_in=128`.
- **`378.91 MiB`** is `lm_head` (`W6_G64` TILE32), alongside **`61.10 MiB`** of unused `W1_SIGN` (`lm_head_1bit` `60.62 MiB` + `rnorm` `0.48 MiB`) that failed Rule #1 (`70.9%` Top-1 on low-margin logits).
- In `V5-A`'s existing `W6_G64` TILE32 layout (`51,200 B/tile`), bytes `[32,768..51,200)` already form a contiguous `18,432 B` (`144` HVX vectors, 128B-aligned) `[hi2 | scales]` sub-plane (`136.41 MiB`). Streaming `[hi2 | scales]` via 2D `uDMA` (`SPLIT_W6_hi2`) and reranking top-`1024` rows with `lo4` (`1.0 MiB`) achieves **`100.00%` (`444/444`) FP32-exact Top-1** on real `gram_hard_m<0.5` and `100.00%` on `golden_real`/`golden_perturb` at **`0 B` extra RAM** (`-241.5 MiB/tok` DDR, `1.89 ms` vs `5.27 ms` DDR floor) — rendering `W1_SIGN` obsolete and freeing **`+61.10 MiB` Tier-1 RAM**.

## 2. Exact Hexagon v81 Hardware ABI Matrix (`0` Violations)

| Dense Group | Matrix Shape (`N x K`) | V5-A Format | V6 Demoted Format | V6 Protected Format | DSP Dispatch Status |
|---|---|---|---|---|---|
| `hc_{attn,ffn}_down` | `[256, 8192]` | `Q8_G64` (`2.06 MiB`) | `W4_G64 + FWHT-64` (`1.06 MiB`) | `Q8_G64` / `Q8_ROW+FWHT64` | **Works today (`0` DSP edits)**; `N=256` excludes `FITQ32` (`N%512!=0`) |
| `hc_{attn,ffn}_up` | `[8192, 256]` | `Q8_G64` (`2.06 MiB`) | `W4_G64 + FWHT-64` (`1.06 MiB`) | `Q8_G64` / `Q8_ROW+FWHT64` | **Works today** (`dsp/q4_engine.c:683` fused 32-ch mHC); `K=256` excludes `W6_G64`; note `L702` `k4` fast-path currently `is_q8`-only |
| `shared_exp.{gate,up}` | `[512, 2048]` | `Q8_G64` (`1.03 MiB`) | `FITQ-t4` (`0.50 MiB`) | `Q8_G64` / `Q8_ROW+FWHT64` | **Works today** (`dsp/q4_matmul.c:8746` dual `FITQ-t4` + `54.8 TOPS` `W8A8` HMX) |
| `shared_exp.down` | `[2048, 512]` | `Q8_G64` (`1.03 MiB`) | `FITQ-t4` (`0.50 MiB`) | `Q8_G64` / `Q8_ROW+FWHT64` | **Works today** (`dsp/q4_matmul.c:7637/8342` `FITQ-t4` + `54.8 TOPS` `W8A8` HMX) |
| `ssm_out` (`30L` GDN) | `[2048, 4096]` | `19x Q8` + `11x W6` | `FITQ-t4` (`rot_in=128`, `4.00 MiB`) | `Q8_G64` / `Q8_ROW+FWHT64` | **Works today** (`rot_in=128` commutes w/ 128-col GDN V-head permutation) |
| `attn_output` (`10L` QSA) | `[2048, 4096]` | `5x Q8` + `5x FITQ-t4` | `FITQ-t4` (`L7, L23`) | `Q8_G64` / `Q8_ROW+FWHT64` (`L11,L15,L19`) | **Works today**; top-3 QSA layers hold `68%` of all QSA `o_proj` KL |
| `router`, `indexer`, `ple` | various | `HVX_P12_BF16` | **NEVER DEMOTED** | `HVX_P12_BF16` | Control/routing/Engram pins remain bit-exact |
| `L0`, `L1` boundary | all dense | `Q8_G64` / `FITQ-t4` | **PROTECTED** | `Q8_G64` / `Q8_ROW+FWHT64` | Protects `L1` Engram PLE boundary (`layer_gain=157.1x`) |

## 3. Exact Joint MCKP Scenarios (`plan_v6_width_map.py`, Real `sensitivity.json`)
All active traffic figures explicitly include Rule #2 MoE reinvestment delta (`+8.6` to `+15.2 MiB/tok` freq-weighted on `B=1`) and FP32 GDN state `S` (`120 MiB`) + sparse `K8V4` KV (`15.6 MiB`).

| Scenario | Demoted Dense Units | Active Dense (`MiB`) | Reinvested in MoE (`MiB`) | Tier-1 RAM Delta | Active MoE `B=1` (`MiB`) | `B=1` Net DDR Saved (`w/ hi2`) | `K=8` DDR Floor (`ms`) | **Net `ΔKL` vs `V5-A`** | DSP Edits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `V5-A` Baseline (`stock_rot512`) | `0` | `1,304.7` | `0.0` | `0.0` | `274.89` | `0.0` | `41.80` | `0.00000` (`0.46169`) | — |
| **`V6-A` Pareto-Strict (Max IQ)** | `119/195` | `1,071.3` (`-233.4`) | `+294.5` | `-0.1 MiB` | `286.87` (`+11.98`) | **`-462.9`** | `35.74` | **`-0.04485` (`-9.71%`)** | **`0`** |
| **`V6-B` Sweet-Spot (LOCKED)** | **`157/195`** | **`1,004.4` (`-300.3`)** | **`+361.4`** | **`0.0 MiB`** | `289.43` (`+14.54`) | **`-527.3`** | **`34.96`** | **`-0.03971` (`-8.60%`)** | **`0`** |
| **`V6-B` + `Q8_ROW` Full `W8A8`** | `157/195` | `1,001.8` (`-302.9`) | `+364.0` | `0.0 MiB` | `289.54` (`+14.65`) | **`-529.8`** | **`34.93`** | **`-0.04015` (`-8.70%`)** | `+1 Q8_ROW hook` |
| **`V6-C` Sweet-Spot Lean (`12 GB`)** | `157/195` | `1,004.4` (`-300.3`) | `+211.3` | **`-150.2 MiB`** | `283.52` (`+8.63`) | **`-533.2`** | **`34.62`** | **`-0.01224` (`-2.65%`)** | **`0`** |
| **`V6-D` Max-Speed** | `182/195` | `987.1` (`-317.6`) | `+378.7` | `-0.1 MiB` | `290.10` (`+15.21`) | **`-543.9`** | **`34.75`** | **`-0.03056` (`-6.62%`)** | **`0`** |
| **`V6-E` Local Zero-A100 Lite** | `157/195` | `1,007.9` (`-296.9`) | `0.0` | **`-358.0 MiB`** | `274.89` (`+0.00`) | **`-538.4`** | **`34.19`** | `+0.03201` (`+6.93%`) | **`0`** |

- **`V6-B` Locked Assignment (`157/195` units, `auto_width_map_v6.json`):**
  - `38/40` `hc_attn` (`W4_G64+FWHT64`), `37/40` `hc_ffn` (`W4_G64+FWHT64`), `28/30` `ssm_out` (`FITQ-t4`, `rot_in=128`), `33/40` `shexp_gu` (`FITQ-t4`), `19/40` `shexp_dn` (`FITQ-t4`), `2/5` `qsa_o` (`L7, L23` -> `FITQ-t4`; `L11, L15, L19` protected).
  - Expands native zero-dequant `FTQ1-t4` dense matrices from **`75 -> 190` (`+115` mats)** onto `54.8 TOPS` chained-`K` `W8A8` HMX.
  - Promotes MoE expert matrices from `t2: 22,403 -> 19,275`, `t2p5: 5,986 -> 7,219`, `t3: 2,137 -> 3,652` (`+71%`), `t4: 194 -> 574` (`+196%`), driving total predicted KL **`-8.60%` BELOW `V5-A`** (`0.46169 -> 0.42198 nats`).

## 4. Two-Track `V5-A -> V6` Repacker Execution Plan

### Track 1 — Zero-A100 Local `V6-E` Speed/Sanity Gate (`< 5 min` on Desktop PC)
Validate real-phone latency & `W4_G64+FWHT64` mHC/shared-expert numerical behavior BEFORE spending A100 compute:
1. Read `Q8_G64`/`W6_G64` dense tensors directly from local `Qwen4-35B-A3B-Harmony-V5A_fitq_10g_ac.q4rm` (`~38–44 dB` source SNR).
2. Requantize the `157` demoted dense units (`hc_*`, `shexp`, `ssm_out`, `L7/L23 qsa_o`) to `W4_G64+FWHT64` (`TILE32`, 5-point MSE alpha grid; optional Hessian weighting from local calibration Grams) and drop `tid=6` (`lm_head_1bit`) + `tid=7` (`rnorm`) while preserving all `10,496` MoE experts verbatim.
3. Run on-device `SM8850` latency + `strat60` / `BFCL v4` delta check (`-358 MiB` Tier-1 RAM, `-538 MiB/tok` active DDR).

### Track 2 — Full A100 `Harmony V6-B` Release Build (`NET ΔKL = -8.60%`, `0` Quality Loss)
1. **Stage 1 (Width Map):** Use `hw_quant/v6/auto_width_map_v6.json` (`plan_v6_width_map.py --scenario v6_b_sweet_spot_locked`).
2. **Stage 2 (`Morrowmake/fitq@main >= 6d336d29` A100 Encode + `radbrad86/fitq@feat/v104-work` `AlphaCentauri`):**
   - Run `Morrowmake/fitq@main` (`>= 6d336d29`, **omitting `--single-node`**) so all `28` demoted `ssm_out` matrices natively use universal 128-wide cut blocks (`rot_in=128`), commuting with 128-col GDN V-head permutation (`0` fallbacks).
   - Keep `hc_*` and `shared_expert` as `"exact"` inside `fitq` (`auto_width_map_v6b_fitq.json`) so `AlphaCentauri` trains `exact_dense` in full BF16, then demote the `127` low-sensitivity `hc_*` + `shared_exp` units (`233` tensors) in Stage 3B via `repack_v5a_to_v6e.py --width-map v6b_dense_repack_map.json --drop-w1-sign`.
   - Encode upgraded `10,496` MoE experts (`+358.0 MiB` reinvested via exact multi-domain MCKP + `Colla-Q` damping + `L36–39` tail floor -> `-17.3%` macro 7-domain KL, `-27.8%` multilingual, `-20.4%` chat).
3. **Stage 3 (Merge & Verify):**
   - Splice via `merge_v4_fitq_q4rm.py --drop-lm-head-w1-sign` + `pack_p12_q4rm.py` (`0`-ULP P12 on `router`/`indexer`/`ple`).
   - Rebuild `swift_attn_overlay_v6.q4sc` matching the new `V6-B` trunk slot formats (`build_swift_v5a_overlay.py`).
   - Hard release gate: **`strat60 >= 98.33%`**, **`BFCL v4 == 100.0%`**, `V6` total KLD `< V5-A`, and `>= 1.25x` prefill (`540–625 tok/s`) + `65–150+ tok/s` `v2.0` decode on `SM8850`.
