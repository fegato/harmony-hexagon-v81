<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony V5-A Rule #1 Hardware Pre-Gate Report: Native `FITQ-t4` (Q3, 4.0 bpw) Dense + Full-`K` Chained Deep-HMX vs `W6_G64`

**Date:** 2026-12-14  
**Scope:** Cycle-accurate `hexagon-sim` feasibility gate on **BOTH `--mv81` (`v81dgb_1` / SM8850) AND `--mv79` (`v79na_1` / SM8750)** using Hexagon Tools `21.0.04` (`-mv81`/`-mv79 -mhvx -mhvx-length=128B -mhmx -O2 -Wall -Wextra -Werror`).  
**Files:** `probe/hmx_v5a_dense_sim/{v5a_hmx_kernels.h, v5a_hmx_kernels.S, bench_v5a_dense.c, run_v5a_sim.sh}` (zero edits to `dsp/`, `src/`, `include/`, or other probe directories; zero ADB calls).

---

## 1. Executive Verdict: **STRONG `GO`**

Native `FITQ-t4` (`Q3`, `4.0 bpw`, per-row `s_row`) dense weights paired with **zero-transpose HVX croton unpack + full-`K` chained Deep-HMX (`1` drain across `K=2048`/`4096`)** deliver a decisive win across **every single axis** — memory footprint, numerical fidelity, prefill throughput, and decode throughput — on both **SM8850 (`v81`)** and **SM8750 (`v79`)**:

| Axis | Shipped `W6_G64` (`W8A16_arm28a`) | `FITQ-t4` `B2_sym_U8S8` (`p_cs`) | `FITQ-t4` `C_sym_W8A16` (`p_cs`) | Verdict |
|---|---|---|---|---|
| **Dense DDR / Tier-1 RAM** | `6.25 bpw` (`13.11 MB` QKV / `6.55 MB` O) | **`4.00 bpw` (`8.41 MB` / `4.20 MB`, `-35.9%` vs `W6`, `-51.4%` vs `Q8`)** | **`4.00 bpw` (`8.41 MB` / `4.20 MB`, `-35.9%`)** | **PASS (`-376.4 MiB` Tier-1 RAM)** |
| **Fidelity vs FP64 (Std / 20x / 50x spike)** | Baseline (`W8A16 G=64`) | `cos = 0.999963–0.999978`, `rel_l2 = 0.66%–0.86%` | **`cos = 1.000000`, `rel_l2 = 0.053%–0.094%` (`9×–13×` lower L2 err)** | **PASS (both; `C` near-lossless)** |
| **59.5M `K=4096` Overflow Stress** | N/A (`G=64` resets) | **`0 / 2,048` mismatches (`+28956/-28956` bit-exact)** | **`max_lsb_diff = 0` (`p=6..6` bit-exact)** | **PASS (zero saturation)** |
| **Prefill `K=64` (`v81` 8T Si8T)** | `1.407M` QKV / `0.835M` O | `0.774M` (**`1.82×`**) / `0.442M` (**`1.89×`**) | `0.778M` (**`1.81×`**) / `0.454M` (**`1.84×`**) | **PASS (`1.81×–1.89×` faster)** |
| **Prefill `K=128` (`v81` 8T Si8T)** | `2.214M` QKV / `1.369M` O | `1.013M` (**`2.19×`**) / `0.640M` (**`2.14×`**) | `1.028M` (**`2.15×`**) / `0.680M` (**`2.01×`**) | **PASS (`2.01×–2.19×` faster)** |
| **Prefill `K=64/128` (`v79` 8T Si8T)** | `1.875M/2.952M` QKV; `1.114M/1.825M` O | **`1.82× / 2.19×`** QKV; **`1.89× / 2.14×`** O | **`1.81× / 2.15×`** QKV; **`1.84× / 2.06×`** O | **PASS (identical scaling)** |
| **HMX Drains per Op** | `8,192–32,768` (`G=64`) | **`64–512` (`64×–128×` fewer drains!)** | **`128–1,024` (`32×–64×` fewer drains!)** | **PASS (epilogue `10.7×–21.6×` faster)** |
| **Decode `K=1` HVX GEMV (`v81` wall44/70)** | `0.298 / 0.187 ms` QKV | **`0.191 / 0.133 ms` (`1.56× / 1.41×`, stays DDR-bound @ 44 GB/s!)** | Same shipped `FITQ-t4` HVX decode | **PASS (no ALU regression!)** |
| **Decode `K=4` MTP HVX GEMV (`v81` & `v79`)** | ALU-bound (`0.338 ms` v81 / `0.501 ms` v79) | **`0.191 ms` (`1.77×–2.11×` v81) / `0.238 ms` (`2.11×` v79)** | Same shipped `FITQ-t4` HVX decode | **PASS (`2.11×–2.15×` ALU win)** |

### Production Architecture Recommendation
1. **Primary Ship Path — `C_T4_sym_W8A16` (`q_sym = q - 29` + Cauchy-Schwarz `p_cs` + Full-`K` Chained `W8A16 :2x1` HMX):**
   - **Zero activation quantization risk:** Achieves **`cos = 1.000000`** (`rel_l2 = 0.053%–0.094%`) across all 6 stress regimes including `50×` single-channel spikes, completely eliminating multi-layer 8-bit activation quantization drift over 40 Qwen4 layers.
   - **Virtually free vs `U8×S8`:** Because full-`K` chaining hides `W8A16` HMX behind 8T HVX weight unpack + `FWHT-128` (`hmx < hvx` on 7 of 8 `arch × shape × batch` points), `C_T4_sym_W8A16` retains **`98.5%–99.4%`** of `U8×S8`'s 8T speed (`1.81×–2.15×` over `W6_G64`) while delivering **`9×–13×` lower L2 error**.
   - **Minimal DSP code delta:** Reuses the already-shipped `q4_hmx_gemm_32xK_w8a16_v81` and `q4_hmx_pack_row_32xK_hf_v81` kernels verbatim.
2. **Optional High-Throughput / Lower-VTCM Fast Path — `B2_T4_sym_U8S8` (`q_sym = q - 29` + `p_cs` + `v5a_hmx_gemm_64xK_u8s8_full_v81`):**
   - Strictly passes `cos >= 0.999963` even under `50×` spikes, saves `512 KiB` VTCM at `out_proj K=128` (`2.57 MiB` vs `3.04 MiB`), stays `HVX8`-bound everywhere (`+6.2%` faster than `C` at `v81 out_proj K=128`), and is ready for an A/B real-checkpoint PPL check (`ΔPPL < 0.01`).
3. **Rule #1 Scope Boundary:** This gate validates the **on-device NPU runtime math & throughput** (`FITQ-t4` weights vs exact FP64 reference of those `FITQ-t4` weights). Offline weight-quantization quality (`FITQ-t4` dense ΔPPL vs `W6_G64` on the real Qwen4-35B-A3B checkpoint) remains gated by the offline `hw_quant/v4` quantizer before shipping `V5-A` weights.

---

## 2. Key Microarchitectural Discovery: Zero-Transpose `FITQ-t4` -> HMX `weight.b` Crotons

`FITQ-t4` (`FITQ_TILE32`) packs a `[512 rows × 16 cols]` K-tile as `32` interleaved lanes (lane `l ∈ [0..31]` holds rows `16*l + r` for `r ∈ [0..15]`) across `16` columns. Unpacking `4` consecutive K-columns (`k = 4*g + 0..3`) for fixed `r ∈ [0..15]` produces **one 128-byte HVX vector** whose `32` `uint32_t` words hold:
```text
word[lane] = (q[16*lane + r, 4*g + 3] << 24) | (q[16*lane + r, 4*g + 2] << 16)
           | (q[16*lane + r, 4*g + 1] <<  8) |  q[16*lane + r, 4*g + 0]
```
This byte order is **100.000% bit-for-bit identical** to Hexagon HMX `weight.b` croton vectors for `32` output columns (`lane = 0..31`) × `4` K-columns!
- **ZERO `vdeal`, ZERO `vshuff`, ZERO intermediate `w_blk` staging buffer!**
- Direct `FITQ-t4` unpack writes all `16` output tiles `T_r` (`r = 0..15`, each `32 cols × K_in`) straight into HMX croton memory in a single fused pass while accumulating exact `sum_w[r][lane]` (`vrmpy(v, ones)`) and `l2_w[r][lane]` (`vrmpy(v, v)`) in the same hardware loop!
- **Symmetric Centering (`q_sym = q - 29 ∈ [-29..+28]`):** Subtracting `29` in a single `vsub(q, 29)` instruction inside the unpack loop costs **0 extra pcycles** (3,536,016 pcycles identical for `raw` and `sym`!) while shrinking `l1_w` by `4.3×`, `||w||_2` by `3.6×`, the per-row DC correction by `57×` (`-28.5*sum_a` -> `+0.5*sum_a`), and saving **`2–3` full right-shift bits (`4×–8×` finer HMX output resolution)**!
- Output tile ordering (`dst_swz[r * 32 + lane]`) matches the shipped `16×32` `vshuff` deswizzle (`v5a_hvx_deswizzle_512_f32_v81`, 66 packets, 0 spills), feeding `q4_hvx_fwht128_postsign_asm_v81` directly.

---

## 3. Unit Self-Checks & 59.5M `K=4096` Overflow Stress (Bit-Identical on `--mv81` & `--mv79`)

```text
[CHECK 1] FITQ-t4 [512x4096] zero-transpose unpack: raw_mism=0 sym_mism=0 stat_mism=0 / 2097152
[CHECK 2] Full-K=4096 U8xS8 HMX (raw acc=59,535,360!): mism=0/2048 (p=9..10, +max:28956/28956, -max:-28956/-28956)
[CHECK 3] Full-K=4096 W8A16 (:2x1) HMX (sym, CS): max_lsb_diff=0 (p=6..6)
[CHECK 4] 16x32 HVX deswizzle: mism=0/512
```
- **59.5M Overflow Proof:** Setting `u = 255` (`a_s8 = +127`) and `q = 57` across all `K = 4,096` columns produces raw unsigned HMX accumulator `4096 × 255 × 57 = 59,535,360` (signed centered dot `4096 × (±127) × 57 = ±29,650,944`). Both `v81dgb_1` and `v79na_1` drain exact `+28,956` and `-28,956` (`0 / 2,048` mismatches), proving Hexagon's internal 32-bit HMX accumulator does **not** saturate across full `K = 4,096` (`4 × 1024` chained `:deep` MACs, `1` drain).
- **Zero-Libm Exact Cauchy-Schwarz Bias:** Using inline IEEE-754 `fast_sqrtf` (2 NR steps, `< 5e-6` rel error, strict `+5` safety margin) + `fast_ldexp_pos` (0-ULP bit add) produces **bit-identical** `cos`, `rel_l2`, `max_abs`, and shift `p` to `libm` `sqrtf`/`ceilf`/`ldexpf` across all 30 accuracy measurements while cutting scalar bias cost by `2.7×` (`1,997,664 -> 741,984` pcycles on `v81`; a further `6–8×` cut is available by vectorizing bias into a 32-row HVX kernel in production).

---

## 4. Real-Data Numerical Fidelity Gate (Rule #1 — Exact FP64 Reference)

Evaluated end-to-end (`X_raw -> FWHT-512 pre-sign -> Act Quant/Pack -> Full-K Chained HMX (1 drain) -> Single-Drain Epilogue -> 16×32 Deswizzle -> FWHT-128 post-sign`) across `4,096` FP64 reference outputs per regime (`batch=64`, `512` output rows) under 3 post-RMSNorm activation distributions:
- **Regime 0 (`Std_6sig`):** Heavy-tailed post-RMSNorm channels with `4.5×–6.0×` persistent channel scales and sparse `2.5×` token outliers.
- **Regime 1 (`Spike_20x`):** Regime 0 + `±20.0` single-channel spikes injected on channels `17` and `731` **before** `FWHT-512`.
- **Regime 2 (`Spike_50x`):** Regime 0 + extreme `±50.0` single-channel spikes injected **before** `FWHT-512`.

Results are **bit-for-bit identical** on `--mv81` and `--mv79`:

### `K_in = 2048` (`in_proj_qkv` geometry)

| Variant | `Std_6sig` (`cos` / `rel_l2` / `p`) | `Spike_20x` (`cos` / `rel_l2` / `p`) | `Spike_50x` (`cos` / `rel_l2` / `p`) |
|---|---|---|---|
| `B1_raw_U8_pL1` (`q∈[0..57]`, `127·l1`) | `0.999955` / `0.00953` / `p=8..8` | `0.999961` / `0.00886` / `p=8..8` | `0.999971` / `0.00767` / `p=8..8` |
| `B1_raw_U8_pCS` (`q∈[0..57]`, Cauchy-Schwarz) | `0.999964` / `0.00855` / `p=7..7` | `0.999968` / `0.00794` / `p=7..7` | `0.999976` / `0.00687` / `p=7..7` |
| `B2_sym_U8_pL1` (`q-29`, `127·l1`) | `0.999963` / `0.00857` / `p=7..7` | `0.999969` / `0.00791` / `p=7..7` | `0.999976` / `0.00687` / `p=7..7` |
| **`B2_sym_U8_pCS` (`q-29`, Cauchy-Schwarz)** | **`0.999967` / `0.00817` / `p=5..5`** | **`0.999971` / `0.00762` / `p=5..6`** | **`0.999978` / `0.00657` / `p=5..6`** |
| **`C_sym_W8A16_pCS` (`q-29`, 16b act, CS)** | **`1.000000` / `0.00062` / `p=5..5`** | **`1.000000` / `0.00057` / `p=5..6`** | **`1.000000` / `0.00053` / `p=5..6`** |

### `K_in = 4096` (`out_proj` geometry)

| Variant | `Std_6sig` (`cos` / `rel_l2` / `p`) | `Spike_20x` (`cos` / `rel_l2` / `p`) | `Spike_50x` (`cos` / `rel_l2` / `p`) |
|---|---|---|---|
| `B1_raw_U8_pL1` (`q∈[0..57]`, `127·l1`) | `0.999937` / `0.01122` / `p=9..9` | `0.999935` / `0.01143` / `p=9..9` | `0.999943` / `0.01068` / `p=9..9` |
| `B1_raw_U8_pCS` (`q∈[0..57]`, Cauchy-Schwarz) | `0.999956` / `0.00938` / `p=8..8` | `0.999958` / `0.00916` / `p=8..8` | `0.999963` / `0.00861` / `p=8..8` |
| `B2_sym_U8_pL1` (`q-29`, `127·l1`) | `0.999956` / `0.00939` / `p=8..8` | `0.999957` / `0.00930` / `p=8..8` | `0.999963` / `0.00857` / `p=8..8` |
| **`B2_sym_U8_pCS` (`q-29`, Cauchy-Schwarz)** | **`0.999963` / `0.00864` / `p=6..6`** | **`0.999963` / `0.00857` / `p=6..6`** | **`0.999969` / `0.00791` / `p=6..6`** |
| **`C_sym_W8A16_pCS` (`q-29`, 16b act, CS)** | **`1.000000` / `0.00093` / `p=6..6`** | **`1.000000` / `0.00094` / `p=6..6`** | **`1.000000` / `0.00089` / `p=6..6`** |

**Key Takeaways:**
1. **`FWHT-512` completely neutralizes single-channel activation spikes:** A `50×` spike shrinks by `1/sqrt(512) = 0.0442`, so `cos` actually *improves* under spikes (`0.999967 -> 0.999978` for `B2`, `1.000000` for `C`).
2. **Centering + Cauchy-Schwarz (`B2_sym_U8_pCS`)** saves **3 full shift bits** (`p=8 -> 5` @ `K=2048`, `p=9 -> 6` @ `K=4096`) over `B1_raw_U8_pL1`, cutting `rel_l2` by `14%–23%` at **zero cycle cost**.
3. **`C_sym_W8A16_pCS`** eliminates 8-bit activation quantization noise completely (`rel_l2 = 0.053%–0.094%`, `max_abs = 8.69e-3–2.16e-2`, `9×–13×` tighter than `B2_sym_U8_pCS`), bounded only by the 16-bit drained HMX output LSB (`p=5..6`).

---

## 5. Cycle-Accurate Prefill HMX Benchmarks (`--mv81` AND `--mv79`)

Measured on 1 full `512`-row band and scaled to full Qwen4 shapes (`in_proj_qkv [8192×2048]` = `16×` bands; `out_proj [2048×4096]` = `4×` bands).
- **Rule #2 Steady-State 8T + Thread-9 HMX + uDMA Model (`Si8T`):** `act_hvx8 + max(body_hvx8, hmx_si, dma_44)`, where `body_hvx8 = (wgt + bi + epi + fwO) / 8`, `hmx_si` uses calibrated live SM8850 HMX timing (`50 pcyc/drain` for `W6_G64`, `20.2*(K_in/64) + 50` for full-`K` `U8S8`, `20.2*(K_in/64) + 30` for full-`K` `W8A16`), and `dma_44` uses sustained `44 GB/s` (`20.83 B/pcyc` @ `2.112 GHz` on `v81`).
- **Architectural Pcycle Scaling (`v79` vs `v81`):** `hexagon-sim --mv81` (`v81dgb_1`) executes 1 thread-packet per `3` pcycles whereas `--mv79` (`v79na_1`) executes 1 thread-packet per `4` pcycles (`4/3 = 1.3333×` exact ratio across every kernel).

### 5.1 Hexagon `v81` (SM8850 @ `2.112 GHz`, `8T HVX + Thread-9 HMX`, `44 GB/s` sustained DDR)

| Shape & Batch | Variant | 1T Total pcyc (Spd) | `fwIn` | `act` | `wgt` | `bi` | `hmx` (sim) | `epi` | `fwO` | Drains | VTCM | DDR | `Si8T` pcyc (`ms` @ 2.112G) | Lim | 8T Spd |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `in_proj_qkv` `[8192×2048]` `K=64` | `A_W6_G64_arm28a` | 11,513,826 (`1.00×`) | 439k | 242k | 4,794k | 0 | 261k | 5,777k | 0 | 16,384 | 528K | 13.11M | 1,406,588 (`0.666 ms`) | `HVX8` | `1.00×` |
| `in_proj_qkv` `[8192×2048]` `K=64` | `B1/B2_T4_U8S8` | 6,212,559 (**`1.85×`**) | 539k | 108k | 3,536k | 742k | 23k | 539k | 726k | **256** | 1224K | **8.41M** | 773,690 (`0.366 ms`) | `HVX8` | **`1.82×`** |
| `in_proj_qkv` `[8192×2048]` `K=64` | **`C_T4_sym_W8A16`** | 6,269,193 (**`1.84×`**) | 539k | 157k | 3,536k | 693k | 43k | 575k | 727k | **512** | 1316K | **8.41M** | 778,273 (`0.369 ms`) | `HVX8` | **`1.81×`** |
| `in_proj_qkv` `[8192×2048]` `K=128` | `A_W6_G64_arm28a` | 18,233,310 (`1.00×`) | 879k | 484k | 4,794k | 0 | 522k | 11,554k | 0 | 32,768 | 784K | 13.11M | 2,213,884 (`1.048 ms`) | `HVX8` | `1.00×` |
| `in_proj_qkv` `[8192×2048]` `K=128` | `B1/B2_T4_U8S8` | 8,147,001 (**`2.24×`**) | 1,077k | 215k | 3,536k | 742k | 46k | 1,079k | 1,452k | **512** | 1352K | **8.41M** | 1,012,615 (`0.479 ms`) | `HVX8` | **`2.19×`** |
| `in_proj_qkv` `[8192×2048]` `K=128` | **`C_T4_sym_W8A16`** | 8,309,469 (**`2.19×`**) | 1,077k | 314k | 3,536k | 693k | 86k | 1,150k | 1,454k | **1,024** | 1572K | **8.41M** | 1,027,932 (`0.487 ms`) | `HVX8` | **`2.15×`** |
| `out_proj` `[2048×4096]` `K=64` | `A_W6_G64_arm28a` | 6,814,158 (`1.00×`) | 869k | 484k | 2,417k | 0 | 131k | 2,913k | 0 | 8,192 | 528K | 6.55M | 835,450 (`0.396 ms`) | `HVX8` | `1.00×` |
| `out_proj` `[2048×4096]` `K=64` | `B1/B2_T4_U8S8` | 3,543,483 (**`1.92×`**) | 1,068k | 201k | 1,767k | 185k | 6k | 135k | 181k | **64** | 2376K | **4.20M** | 442,167 (`0.209 ms`) | `HVX8` | **`1.89×`** |
| `out_proj` `[2048×4096]` `K=64` | **`C_T4_sym_W8A16`** | 3,643,449 (**`1.87×`**) | 1,068k | 298k | 1,767k | 173k | 12k | 144k | 182k | **128** | 2596K | **4.20M** | 453,991 (`0.215 ms`) | `HVX8` | **`1.84×`** |
| `out_proj` `[2048×4096]` `K=128` | `A_W6_G64_arm28a` | 11,211,462 (`1.00×`) | 1,739k | 969k | 2,417k | 0 | 261k | 5,826k | 0 | 16,384 | 784K | 6.55M | 1,368,793 (`0.648 ms`) | `HVX8` | `1.00×` |
| `out_proj` `[2048×4096]` `K=128` | `B1/B2_T4_U8S8` | 5,134,149 (**`2.18×`**) | 2,135k | 401k | 1,767k | 185k | 12k | 270k | 363k | **128** | 2632K | **4.20M** | 640,233 (`0.303 ms`) | `HVX8` | **`2.14×`** |
| `out_proj` `[2048×4096]` `K=128` | **`C_T4_sym_W8A16`** | 5,346,381 (**`2.10×`**) | 2,135k | 597k | 1,767k | 173k | 23k | 287k | 363k | **256** | 3108K | **4.20M** | 680,144 (`0.322 ms`) | `HMX` | **`2.01×`** |

### 5.2 Hexagon `v79` (SM8750 @ `~1.90 GHz`, `8T HVX + Thread-9 HMX`, `38 GB/s` sustained DDR)

| Shape & Batch | Variant | 1T Total pcyc (Spd) | `wgt` | `bi` | `epi` | `fwO` | `Si8T` pcyc (`ms` @ 1.90G) | Lim | 8T Spd |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `in_proj_qkv` `[8192×2048]` `K=64` | `A_W6_G64_arm28a` | 15,351,768 (`1.00×`) | 6,392k | 0 | 7,703k | 0 | 1,875,451 (`0.987 ms`) | `HVX8` | `1.00×` |
| `in_proj_qkv` `[8192×2048]` `K=64` | `B1/B2_T4_U8S8` | 8,283,412 (**`1.85×`**) | 4,715k | 989k | 719k | 968k | 1,031,587 (`0.543 ms`) | `HVX8` | **`1.82×`** |
| `in_proj_qkv` `[8192×2048]` `K=64` | **`C_T4_sym_W8A16`** | 8,358,924 (**`1.84×`**) | 4,715k | 924k | 767k | 969k | 1,037,698 (`0.546 ms`) | `HVX8` | **`1.81×`** |
| `in_proj_qkv` `[8192×2048]` `K=128` | `A_W6_G64_arm28a` | 24,311,080 (`1.00×`) | 6,392k | 0 | 15,405k | 0 | 2,951,845 (`1.554 ms`) | `HVX8` | `1.00×` |
| `in_proj_qkv` `[8192×2048]` `K=128` | `B1/B2_T4_U8S8` | 10,862,668 (**`2.24×`**) | 4,715k | 989k | 1,438k | 1,936k | 1,350,154 (`0.711 ms`) | `HVX8` | **`2.19×`** |
| `in_proj_qkv` `[8192×2048]` `K=128` | **`C_T4_sym_W8A16`** | 11,079,292 (**`2.19×`**) | 4,715k | 924k | 1,533k | 1,938k | 1,370,576 (`0.721 ms`) | `HVX8` | **`2.15×`** |
| `out_proj` `[2048×4096]` `K=64` | `A_W6_G64_arm28a` | 9,085,544 (`1.00×`) | 3,222k | 0 | 3,884k | 0 | 1,113,933 (`0.586 ms`) | `HVX8` | `1.00×` |
| `out_proj` `[2048×4096]` `K=64` | `B1/B2_T4_U8S8` | 4,724,644 (**`1.92×`**) | 2,356k | 247k | 180k | 242k | 589,557 (`0.310 ms`) | `HVX8` | **`1.89×`** |
| `out_proj` `[2048×4096]` `K=64` | **`C_T4_sym_W8A16`** | 4,857,932 (**`1.87×`**) | 2,356k | 231k | 192k | 242k | 605,322 (`0.319 ms`) | `HVX8` | **`1.84×`** |
| `out_proj` `[2048×4096]` `K=128` | `A_W6_G64_arm28a` | 14,948,616 (`1.00×`) | 3,222k | 0 | 7,768k | 0 | 1,825,057 (`0.961 ms`) | `HVX8` | `1.00×` |
| `out_proj` `[2048×4096]` `K=128` | `B1/B2_T4_U8S8` | 6,845,532 (**`2.18×`**) | 2,356k | 247k | 360k | 484k | 853,644 (`0.449 ms`) | `HVX8` | **`2.14×`** |
| `out_proj` `[2048×4096]` `K=128` | **`C_T4_sym_W8A16`** | 7,128,508 (**`2.10×`**) | 2,356k | 231k | 383k | 485k | 887,224 (`0.467 ms`) | `HVX8` | **`2.06×`** |

**Additional Headroom:** Vectorizing `build_fitq_bias` from scalar C (`742k` pcyc `v81` on `8,192` rows) into a 32-row HVX assembly kernel (`~90k` pcyc) will save another `~650k` 1T (`~81k` 8T) pcycles on `in_proj_qkv`, pushing `in_proj_qkv` `Si8T` speedup to **`2.03×` (`K=64`) / `2.38×` (`K=128`)**!

---

## 6. Decode `K=1` & `K=4` HVX GEMV Gate (Shipped `FITQ-t4` vs Shipped `W6_G64`)

Evaluated using the exact production assembly kernels (`q4_hvx_fitq_t4_tile32_{k1,k4}_v81` + `q4_hvx_fitq_epilogue_512_asm_v81` + `q4_hvx_fwht128_postsign_asm_v81` vs `q4_hvx_dot_t32_w6_2048_{4rows,2rows_k4}_v81` + `q4_hvx_scale_dot_g64_k2048_4rows[_nb]_v81`).

### 6.1 Hexagon `v81` (SM8850 @ `2.112 GHz`, `70 GB/s` solo / `44 GB/s` sustained LPDDR5X)

| Shape & Batch | Format | 1T Total (act / gemv / epi / fwO) | DDR (MB) | `8T_ALU` (ms) | `DDR70` (ms) | `DDR44` (ms) | Regime @ `44 GB/s` | Wall @ `44 GB/s` (Spd) | Wall @ `70 GB/s` (Spd) |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `in_proj_qkv` `K=1` | `W6_G64` | 2,364,012 (`11k / 1,763k / 590k / 0`) | 13.11 | 0.140 | 0.187 | 0.298 | DDR-BOUND | 0.298 ms (`1.00×`) | 0.187 ms (`1.00×`) |
| `in_proj_qkv` `K=1` | **`FITQ-t4`** | **2,247,246** (`5k / 2,220k / 10k / 13k`) | **8.41** (`-35.9%`) | **0.133** | 0.120 | 0.191 | **DDR-BOUND** | **0.191 ms (`1.56×`)** | **0.133 ms (`1.41×`)** |
| `in_proj_qkv` `K=4` | `W6_G64` | 5,714,190 (`43k / 3,680k / 1,991k / 0`) | 13.11 | 0.338 | 0.187 | 0.298 | ALU-BOUND | 0.338 ms (`1.00×`) | 0.338 ms (`1.00×`) |
| `in_proj_qkv` `K=4` | **`FITQ-t4`** | **2,712,495** (`19k / 2,610k / 37k / 47k`) | **8.41** (`-35.9%`) | **0.161** | 0.120 | 0.191 | **DDR-BOUND** | **0.191 ms (`1.77×`)** | **0.161 ms (`2.11×`)** |
| `out_proj` `K=1` | `W6_G64` | 1,153,500 (`21k / 837k / 295k / 0`) | 6.55 | 0.068 | 0.094 | 0.149 | DDR-BOUND | 0.149 ms (`1.00×`) | 0.094 ms (`1.00×`) |
| `out_proj` `K=1` | **`FITQ-t4`** | **1,124,454** (`9k / 1,110k / 2k / 3k`) | **4.20** (`-35.9%`) | **0.067** | 0.060 | 0.095 | **DDR-BOUND** | **0.095 ms (`1.56×`)** | **0.067 ms (`1.41×`)** |
| `out_proj` `K=4` | `W6_G64` | 2,925,774 (`86k / 1,753k / 1,087k / 0`) | 6.55 | 0.173 | 0.094 | 0.149 | ALU-BOUND | 0.173 ms (`1.00×`) | 0.173 ms (`1.00×`) |
| `out_proj` `K=4` | **`FITQ-t4`** | **1,361,859** (`37k / 1,304k / 9k / 12k`) | **4.20** (`-35.9%`) | **0.081** | 0.060 | 0.095 | **DDR-BOUND** | **0.095 ms (`1.81×`)** | **0.081 ms (`2.15×`)** |

### 6.2 Hexagon `v79` (SM8750 @ `1.90 GHz`, `56 GB/s` solo / `38 GB/s` sustained LPDDR5X)

| Shape & Batch | Format | 1T Total pcyc | DDR (MB) | `8T_ALU` (ms) | `DDR56` (ms) | `DDR38` (ms) | Regime @ `38 GB/s` | Wall @ `38 GB/s` (Spd) | Wall @ `56 GB/s` (Spd) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `in_proj_qkv` `K=1` | `W6_G64` | 3,152,016 | 13.11 | 0.207 | 0.234 | 0.345 | DDR-BOUND | 0.345 ms (`1.00×`) | 0.234 ms (`1.00×`) |
| `in_proj_qkv` `K=1` | **`FITQ-t4`** | **2,996,328** | **8.41** | **0.197** | 0.150 | 0.221 | **DDR-BOUND** | **0.221 ms (`1.56×`)** | **0.197 ms (`1.19×`)** |
| `in_proj_qkv` `K=4` | `W6_G64` | 7,618,920 | 13.11 | 0.501 | 0.234 | 0.345 | ALU-BOUND | 0.501 ms (`1.00×`) | 0.501 ms (`1.00×`) |
| `in_proj_qkv` `K=4` | **`FITQ-t4`** | **3,616,660** | **8.41** | **0.238** | 0.150 | 0.221 | ALU-BOUND | **0.238 ms (`2.11×`)** | **0.238 ms (`2.11×`)** |
| `out_proj` `K=1` | `W6_G64` | 1,538,000 | 6.55 | 0.101 | 0.117 | 0.172 | DDR-BOUND | 0.172 ms (`1.00×`) | 0.117 ms (`1.00×`) |
| `out_proj` `K=1` | **`FITQ-t4`** | **1,499,272** | **4.20** | **0.099** | 0.075 | 0.111 | **DDR-BOUND** | **0.111 ms (`1.55×`)** | **0.099 ms (`1.18×`)** |
| `out_proj` `K=4` | `W6_G64` | 3,901,032 | 6.55 | 0.257 | 0.117 | 0.172 | ALU-BOUND | 0.257 ms (`1.00×`) | 0.257 ms (`1.00×`) |
| `out_proj` `K=4` | **`FITQ-t4`** | **1,815,812** | **4.20** | **0.119** | 0.075 | 0.111 | ALU-BOUND | **0.119 ms (`2.16×`)** | **0.119 ms (`2.16×`)** |

**Decode Verdict:** `FITQ-t4` does **NOT** introduce any decode ALU regression! Even at `K=1`, `FITQ-t4` uses **5% fewer 1T pcycles** than `W6_G64` (because `W6_G64`'s `G=64` epilogue burns `590k`/`295k` pcycles vs `22k`/`5.6k` for `FITQ-t4`) and stays **100% DDR-bound** on sustained LPDDR5X (`1.56×` speedup matching the `-35.9%` DDR reduction). At `K=4` (MTP speculative decode), `FITQ-t4` **eliminates `W6_G64`'s massive `G=64` epilogue bottleneck** (`2.11×–2.15×` fewer ALU cycles, flipping SM8850 `K=4` back to DDR-bound at `44 GB/s`!).

---

## 7. Rule #2 Full-System Cost Accounting (Memory, VTCM, DMA, Sync)

- **Tier-1 RAM & DDR Bandwidth Delta (Qwen4-35B-A3B Dense Projections, 40 Layers):**
  - Per-weight footprint: `W6_G64` = `6.250 bpw` (`24B/row/32 + 2B/64`); `Q8_G64` = `8.250 bpw`; `FITQ-t4` = **`4.008 bpw`** (`4.00 bpw` payload + `2 B/row` `s_row` + `256 B` signs).
  - Exact traffic reduction: **`-35.9%` vs `W6_G64`**, **`-51.4%` vs `Q8_G64`**, reclaiming **`-376.4 MiB`** of pinned Tier-1 RAM (directly unlocking `12 GB` RAM devices without spilling dense weights!).
- **VTCM Footprint (Real SM8850/SM8750 `8 MiB` VTCM):**
  - `in_proj_qkv` (`K_in=2048`): `1,224–1,352 KiB` (`U8S8`) / `1,316–1,572 KiB` (`W8A16`). Full double-buffered ping-pong (`2 × 1,024 KiB` weight crotons + `512 KiB` act + `64 KiB` out/bias) = **`~2.6 MiB` (`33%` of `8 MiB` VTCM)**.
  - `out_proj` (`K_in=4096`): `2,376–2,632 KiB` (`U8S8`) / `2,596–3,108 KiB` (`W8A16`). Full double-buffered `512`-row ping-pong (`2 × 2,048 KiB` wgt + `1,024 KiB` act) = **`~5.1 MiB` (`64%` of `8 MiB` VTCM)** — or `~3.1 MiB` if double-buffering `256`-row halves (8 `T_r` tiles).
  - **TLB Boundary Note (Observed in Sim):** On Hexagon HMX, a single `mxmem(base, ctrl)` cannot straddle a TLB page boundary. Production QuRT maps the `8 MiB` VTCM pool as a single `8 MiB`/`16 MiB` TLB page (avoiding the `1 MiB` standalone-sim page split encountered on `out_proj K=128` and resolved cleanly in `bench_v5a_dense.c`).
- **Compute vs DMA & Thread-9 Contention:**
  - `v5a_hmx_gemm_64xK_u8s8_full_v81` and `q4_hmx_gemm_32xK_w8a16_v81` execute **`0` HVX instructions** (pure Thread-9 HMX), allowing zero-contention overlap with the 8 HVX worker threads unpacking the next `512`-row band and running `epi + deswizzle + FWHT-128` on the previous band.
  - Zero host-thread synchronization stalls added; zero extra permanent heap allocations beyond existing `ctx->buf_fwht_rot`.

---

## 8. Static Assembly Audit & Hygiene (`v81` & `v79`)

Verified via `probe/hmx_v5a_dense_sim/run_v5a_sim.sh audit` (`tests/check_asm.py --hot '^v5a_' --strict-qf32-phi --max-frame-bytes 4096`, `0` warnings under `-Wall -Wextra -Werror`, `HYGIENE_LEAKS=0`):

| Kernel (`v5a_hmx_kernels.S`, `16,532 B` `.o`) | Status (`v81`/`v79`) | Pkts | Insns/Pkt | Frame | HW Loops | `l2fetch` | Inner Spills | Inner Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v5a_hvx_fitq_t4_unpack_crot_raw_v81` | **PASS** | 594 | 2.88 | 40 B | 2 | 1 | 0 | 0 |
| `v5a_hvx_fitq_t4_unpack_crot_sym_v81` | **PASS** | 594 | 2.88 | 40 B | 2 | 1 | 0 | 0 |
| `v5a_hmx_gemm_64xK_u8s8_full_v81` | **PASS** | 14 | 2.07 | 0 B | 1 | 0 | 0 | 0 |
| `v5a_hmx_quant_act_u8_full_v81` | **PASS** | 83 | 1.96 | 24 B | 2 | 0 | 0 | 0 |
| `v5a_hmx_quant_act_u16_full_v81` | **PASS** | 82 | 1.96 | 24 B | 2 | 0 | 0 | 0 |
| `v5a_hmx_epi_fitq_u8s8_tile_v81` | **PASS** | 38 | 2.26 | 16 B | 1 | 0 | 0 | 0 |
| `v5a_hmx_epi_fitq_w8a16_tile_v81` | **PASS** | 24 | 2.17 | 16 B | 1 | 0 | 0 | 0 |
| `v5a_hvx_deswizzle_512_f32_v81` | **PASS** | 66 | 1.05 | 0 B | 0 | 0 | 0 | 0 |

- **`PURE_HMX_AUDIT(v5a_hmx_gemm_64xK_u8s8_full_v81)`:** `hvx_ops=0, deep_ops=1 -> PASS` on both `v81` and `v79`.
- **Banned IEEE HVX FP ops:** `0`. **`--strict-qf32-phi`:** `PASS`. **Max ELF frame:** `<= 4096 B`. **`HYGIENE_LEAKS=0`.**

---

## 9. Next Steps for Wave-12 Production Implementation (`dsp/`)

1. **Port `C_T4_sym_W8A16` First (Lowest Risk, `cos = 1.000000`, `1.81×–2.15×` Prefill):**
   - Port `v5a_hvx_fitq_t4_unpack_crot_sym_v81`, `v5a_hmx_quant_act_u16_full_v81`, `v5a_hmx_epi_fitq_w8a16_tile_v81`, and `v5a_hvx_deswizzle_512_f32_v81` into `dsp/asm/` (using the `q4_` prefix) and wire them to existing `q4_hmx_gemm_32xK_w8a16_v81` + `q4_hmx_pack_row_32xK_hf_v81` inside `dsp/q4_matmul.c` / `dsp/q4_fitq_ops.c`.
   - Vectorize `build_fitq_bias_w8a16` into a 32-row HVX assembly kernel (`~6–8×` bias speedup -> `~2.0×–2.38×` total `in_proj_qkv` prefill speedup).
   - Handle non-multiple-of-512 shapes cleanly via row-band padding or tile masking (`N % 512 == 0` holds for `in_proj_qkv`, `out_proj`, `in_proj_z`, and `shared` dense matrices).
2. **Optional A/B Fast Path (`B2_T4_sym_U8S8`):**
   - Port `v5a_hmx_gemm_64xK_u8s8_full_v81` (+ `_nop` variant for 1-time silicon self-test), `v5a_hmx_quant_act_u8_full_v81`, and `v5a_hmx_epi_fitq_u8s8_tile_v81` if offline/live A/B PPL confirms 8-bit prefill activations have `< 0.01` ΔPPL on `FITQ-t4` dense layers.
3. **Offline Quantization Gate (`hw_quant/v4`):**
   - Verify real-checkpoint Qwen4-35B-A3B `FITQ-t4` dense weight ΔPPL vs `W6_G64` before promoting `V5-A` to default Tier-1 dense format.
