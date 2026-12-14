<!-- SPDX-License-Identifier: Apache-2.0 -->
# Wave-11B/C Rule #1 Pre-Implementation `hexagon-sim` Prototype Gate Report (`BS-S2` & `BS-S3`)

**Scope:** Isolated pre-implementation feasibility gates inside `probe/hmx_bs_s2_s3_sim/` (zero edits to `dsp/`, `src/`, `include/`, or `tools/`; zero ADB calls) executed on Qualcomm Hexagon Tools `21.0.04` `hexagon-sim --mv81` (`v81dgb_1`) and `--mv79` (`v79na_1`) linking read-only against production `dsp/asm/{hmx_gemm_v81,hvx_elem_v81,hvx_dequant_iq}.S`.

---

## Executive Verdicts

| Gate | Proposal | Rule #1 Bar | Measured (`v81` / `v79`) | Accuracy vs FP64 / Base | Verdict |
|---|---|---|---:|---|---|
| **`BS-S2`** | **Hexagon HMX QSA FlashAttention (`C2_HYB_U8_AM` & `B2_HMX_F16_AM`)** on exact `K8V4_G64` (`seq_len=2000, K=64`) | `>= 4.0×` pcycle speedup, `<= 192 KiB` VTCM, `cos >= 0.9999` | **`8.16×` / `8.20×`** (`C2`, `128 KiB`); **`8.16×` / `8.17×`** (`B2`, `112 KiB`); **`5.74×` / `5.78×`** (`C1` per-tile) | `C2`: **`cos = 0.999998`** (`v81`) / **`0.999997`** (`v79` full 131K live `cvt.hf`); `B2`: **`cos = 0.999997–0.999998`** | **STRONG `GO`** (`C2_HYB_U8_AM` primary; `B2_HMX_F16_AM` alternative) |
| **`BS-S3`** | **Zero-Repack Chained `W8A8` (`64-row U8×S8`) `G=64` HMX Dense Prefill** (`W6_G64` & `Q8_G64` `[6144 × 2048]`, `K=64, 128`) | `>= 1.45×` end-to-end speedup over `W8A16`, `cos >= 0.9999` | **`0.87×–0.89×`** vs `arm28a W8A16` (`1.09×–1.11×` vs `arm27b` 2-pass; theoretical 0-cycle-HMX ceiling `<= 1.03×` 1T / `1.00×` 8T!) | `W8A8_exact16`: `cos = 0.999939–0.999945`, `max = 0.17–0.24` (`28×` worse than `W8A16` `0.006`); `hi8`-only: **`cos = 0.722–0.742` (COLLAPSE)** | **HARD `NO-GO`** on `G=64` (keep `W8A16`; reserve `64-row U8×S8` for full-`K` / small-`NG` paths like `BS-S2` or `V5-A` `s_row`) |

---

## 1. Ground-Truth Hexagon `v81`/`v79` 64-Row `U8×S8` ISA Findings

Before benchmarking, isolated ISA probes verified the exact hardware semantics of 64-row `U8×S8` HMX on both `--mv81` and `--mv79`:
1. **Activation Croton (`2×` MAC density, `-50%` VTCM):** `activation.ub = mxmem(act, 0x107C):deep` reads `4,096 B` (`2 × 2 KiB` crotons) holding `[64 rows × 64 K]` of `uint8_t` (`u8 >= 1` clamp per `NG-ISA-12`), interleaved 4 rows per 32-bit word: `croton[cb][(r>>2)*128 + (k&31)*4 + (r&3)]`. Packed via 2-stage `vshuff(#-1)` + `vshuff(#-2)` in `bs_hmx_pack_act_64xK_u8_v81` (`0/8,192` mismatches).
2. **Weight Croton (`0` repacking):** Non-`:deep` `weight.b = mxmem(wgt, 0x07FF)` consumes the **exact existing `2,048 B` `q4_hmx_pack_wgt_32x64_s8_v81` / `_strided_v81` croton** (`64 K × 32 cols` `int8_t`) identically on `v81` and `v79`. *(Note: `weight.b:deep` skips `wgt[1024..2047]` and steps by `2 KiB`; non-`:deep` `weight.b` is mandatory.)*
3. **Exact 0-LSB 16-Bit Output Recovery (`2× cvt.ub`):** `cvt.uh = acc(#0):2x1` only supports 32-row `:2x1` mode. For 64-row `U8×S8`, single-drain `cvt.ub` (8-bit `hi`-only) loses 8 bits and collapses `G=64` matmuls (`cos = 0.72–0.74`). Issuing two drains with shared zero-point bias `ib = (32768<<p) + half_r - (sum_w<<7)` — Pass 1 `bias_hi[0..31] = (16-p)<<10` + `cvt.ub = acc(#1)` (`RETAIN_ACC`), Pass 2 `bias_lo[0..31] = (24-p)<<10` + `cvt.ub = acc(#2)` (`MOD256 | CLEAR_ACC`) — reconstructs exact 16-bit signed `((hi<<8)|lo) - 32768 == (dot + half_r) >> p` with **`0/2,048` mismatches** on both `v81` and `v79`.
4. **Rule #2 Simulator Transparency:**
   - `hexagon-sim` (both default and `--timing`) models `activation.*`/`weight.*` HMX instructions as a fixed-cycle functional stub (`~22–27 pcyc/call`), independent of `K` depth or `W8A16` vs `U8×S8`. Every table below therefore pairs **exact measured `hexagon-sim` pcycles** with **live SM8850 silicon-calibrated HMX MAC cycles** (`27.41 TFLOPS` FP16/`W8A16`, `~54.8 TOPS` 64-row `U8×S8`, `2.112 GHz` core reference) and 8T HVX / Thread-9 HMX / uDMA overlapped modeling.
   - Tools `21.0.04` `hexagon-sim --mv81` (`v81dgb_1`) zeroes `cvt.hf = acc(#2)` outputs, whereas `--mv79` (`v79na_1`) executes `cvt.hf` **100% natively in hardware sim**. In `bench_bs_s2_qsa.c`, all timed passes run 100% real unmodified `q4_hmx_gemm_32xK_hf_v81` instructions, and `v79`'s live native `cvt.hf` outputs matched `v81`'s croton-exact FP16 parity check to the **7th decimal digit** (`cos = 0.9999991`, `max = 6.59e-3` on `pos=0..7`).

---

## 2. Gate `BS-S2`: HMX QSA FlashAttention vs HVX FP32 (`K8V4_G64`)

**Workload:** `1` KV head (`8` GQA query heads, `D = 256`, exact `Q4_KV_FMT_K8V4_G64` with non-zero heavy-tailed `v_center[256]`, `3.5×` channel outliers, attention sink at `pos=0,1`, and scattered needle tokens), `seq_len = 2000`, `pos_start = 1936..1999`, `K = 64` queries (`512` query rows × `256` D = `131,072` outputs), plus causal lower-triangle edge check (`pos = 0..7`, `seq_len = 64`).

### 2.1 Causal-Edge Parity (`pos = 0..7`, exact FP64 reference)
| Variant | `v81` `cos` | `v81` `max_abs` | `v79` (Live Native `cvt.hf`) `cos` | `v79` `max_abs` |
|---|---:|---:|---:|---:|
| `A_HVX_F32` (production `blk4_step`) | `1.0000000` | `7.60e-7` | `1.0000000` | `7.60e-7` |
| `B2_HMX_F16_AM` (`32×64×256` FP16 FA) | `0.9999991` | `6.59e-3` | `0.9999991` | `6.59e-3` |
| `C2_HYB_U8_AM` (`64×64×256` `U8×S8` QK + FP16 PV) | `0.9999949` | `2.37e-2` | `0.9999949` | `2.37e-2` |
| `C2_HYB_HI8_AM` (8-bit `hi`-only QK ablation) | `0.9985906` | `2.53e-1` | `0.9985906` | `2.53e-1` |

### 2.2 Main Benchmark (`seq_len = 2000, pos_start = 1936..1999, K = 64`, 1 KV head)

#### Hexagon `v81` (`--mv81`)
| Variant | Total pcyc | Speedup | `q_prep` | `kv_prep` | `qk` | `softmax` | `pv_hmx` | `o_acc` | VTCM | `cos` (vs FP64) | `max_abs` | HMX Calls (`QK+PV`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_HVX_F32` (baseline) | `150,361,458` | `1.00×` | `0` | `8,140,416` | `0` | `461,784` | `0` | `141,396,978` | `0.0 KiB` | `1.000000` | `1.16e-5` | `0` |
| `B1_HMX_F16_PT` (per-tile) | `48,096,759` | `3.13×` | `186,144` | `32,115,654` | `1,620,000` | `8,791,788` | `636,000` | `4,670,340` | `144.0 KiB` | `0.999997` | `1.38e-2` | `1000+4000` |
| **`B2_HMX_F16_AM` (KV-amort)** | **`18,428,532`** | **`8.16×`** | `185,181` | `2,041,209` | `2,019,000` | `8,796,288` | `636,000` | `4,667,265` | **`112.0 KiB`** | **`0.999997`** | `1.38e-2` | `1000+4000` |
| **`C1_HYB_U8_PT` (per-tile)** | **`26,180,814`** | **`5.74×`** | `306,966` | `9,024,501` | `2,561,250` | `8,766,288` | `636,000` | `4,747,296` | **`128.0 KiB`** | **`0.999998`** | `6.71e-3` | `2000+4000` |
| **`C2_HYB_U8_AM` (KV-amort)** | **`18,432,441`** | **`8.16×`** | `306,966` | **`1,147,101`** | `2,754,000` | `8,767,038` | `636,000` | `4,747,296` | **`128.0 KiB`** | **`0.999998`** | `6.71e-3` | `2000+4000` |
| `C2_HYB_HI8_AM` (`hi8` abl.) | `18,330,357` | `8.20×` | `306,966` | `1,147,101` | `2,651,250` | `8,767,038` | `636,000` | `4,747,962` | `112.0 KiB` | `0.997893` | `2.59e-1` | `2000+4000` |

#### Hexagon `v79` (`--mv79`, **100% Live Native `cvt.hf` Hardware Sim** across all `131,072` outputs)
| Variant | Total pcyc | Speedup | `kv_prep` | `qk` | `softmax` | `o_acc` | VTCM | `cos` (vs Base 131K) | `max_abs` (131K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_HVX_F32` (baseline) | `201,616,664` | `1.00×` | `10,853,888` | `0` | `615,712` | `189,664,024` | `0.0 KiB` | `1.000000` | `0.00e+00` |
| `B1_HMX_F16_PT` (per-tile) | `64,235,424` | `3.14×` | `42,820,872` | `2,160,000` | `11,722,384` | `6,333,532` | `144.0 KiB` | `0.999998` | `1.38e-2` |
| **`B2_HMX_F16_AM` (KV-amort)** | **`24,677,788`** | **`8.17×`** | `2,721,612` | `2,692,000` | `11,728,384` | `6,329,432` | **`112.0 KiB`** | **`0.999998`** | `1.38e-2` |
| **`C1_HYB_U8_PT` (per-tile)** | **`34,907,752`** | **`5.78×`** | `12,032,668` | `3,415,000` | `11,688,384` | `6,329,728` | **`128.0 KiB`** | **`0.999997`** | `2.87e-2` |
| **`C2_HYB_U8_AM` (KV-amort)** | **`24,576,588`** | **`8.20×`** | **`1,529,468`** | `3,672,000` | `11,689,384` | `6,329,728` | **`128.0 KiB`** | **`0.999997`** | `2.87e-2` |
| `C2_HYB_HI8_AM` (`hi8` abl.) | `24,440,476` | `8.25×` | `1,529,468` | `3,535,000` | `11,689,384` | `6,330,616` | `112.0 KiB` | `0.998302` | `3.25e-1` |

### 2.3 Full-System Silicon Projection & Key Engineering Insights (`BS-S2`)
1. **Silicon HMX MAC Overhead is Negligible (`< 0.45%`):** Live SM8850 HMX MAC work for `C2` (`2000` `U8×S8` `K=64` + `4000` `FP16` `K=64`) is only **`~60,600` core-pcyc (`0.33%` of `18.43M` total on `v81`; `0.25%` on `v79`)**, and for `B2` is only **`~80,800` core-pcyc (`0.44%`)** — so `hexagon-sim`'s HMX stub introduces `< 0.5%` timing uncertainty.
2. **CRITICAL Rule #2 Parallelism Requirement (`NG-PERF-GDN-HMX-SERIAL`):** Because `99.6%` of `C2`/`B2` is pure HVX (`softmax 47.6%` + `o_acc 25.8%` + `qk epilogue/copy 14.9%` + `kv_prep 6.2%`), **production integration MUST keep all 8 HVX threads busy** (e.g., dedicated HMX Thread-9 producer or short mutex around the `~60K` pcyc HMX bursts while 8 HVX threads execute KV prep, softmax, and `O` accumulation concurrently across the 2 KV heads × query tiles).
3. **Projected `P=2000` Wall-Clock Savings (`arm28a` baseline `qsa = 7.78 s`, spec baseline `7.40 s`):**
   - `A_HVX_F32` at `seq_len=2000` spends `94.0%` in `blk4_step` and scales across 8T HVX. On `P=2000`, dense QSA core attention is `~6.4–6.8 s` of the `7.40–7.78 s` `qsa` bucket (remainder: RMSNorm/RoPE/QKV/O-proj + index).
   - At **`8.16×`** core attention speedup (rising to **`~10×`** once scalar `expf(m_old-m_new)` / `expf(m_blk-m_new)` inside `softmax` `8.77M` is vectorized with HVX `q4_hvx_vit_exp_sub_max_32_v81`), core QSA attention drops from `~6.5 s` to **`~0.80 s` (`-5.7 s` saved on `P=2000`!)**, cutting total `P=2000` prefill time by **`~14%–15%`** and lifting live `SM8850` `P=2000` prefill from `~95 tok/s` to **`~111–115 tok/s`**.
4. **Honest `max_abs` Analysis & `C2` vs `B2` Trade-off:**
   - Our stress test used heavy-tailed `V` (`max|O| = 3.61`, `3.5×` channel outliers — `~4–6×` larger than post-RMSNorm Qwen4 `V`), so `max_abs = 6.71e-3..1.38e-2` corresponds to **`rel_max = 1.8e-3..3.8e-3`** (IEEE FP16 10-bit mantissa floor on `P·V`, two orders of magnitude below `K8V4` 4-bit quantization noise; at typical unit-RMSNorm Qwen4 `|O| <= 0.5`, `max_abs <= 1e-3`).
   - **`C2_HYB_U8_AM` vs `B2_HMX_F16_AM`:** Identical `8.16×` (`v81`) / `8.20×` (`v79`) in KV-amortized dense prefill; **`C2` wins `1.78×` on `kv_prep` (`1.15M` vs `2.04M`) and `1.84×` on unamortized/sparse per-tile (`5.74×` vs `3.13×`)**, while `B2` has `2×` tighter worst-case outlier-head `max_abs` across all 131K outputs (`1.38e-2` vs `2.87e-2`) and `16 KiB` smaller VTCM (`112 KiB` vs `128 KiB`). **`C2_HYB_HI8_AM` (`hi8`-only) is REJECTED (`cos = 0.9979, max = 0.325`)**.

---

## 3. Gate `BS-S3`: Zero-Repack `W8A8` (`64-row U8×S8`) `G=64` HMX Dense Prefill vs `W8A16`

**Workload:** Full `[6144 × 2048]` (`gdn_proj` `in_proj_qkv` geometry: `96` 64-row pairs × `32` `G=64` groups; 16 full pairs measured directly and scaled exact `×6` to 96 pairs, `act_prep` measured exact `1×`) on exact production `Q4_QT_HVX_W6_G64` (`0/131,072` `unpack_scatter` mismatches) and `Q4_QT_HVX_Q8_G64` at `K = 64` and `K = 128`, with heavy-tailed post-RMSNorm activations (`6σ` channel outliers).
Unit self-check: `quant_mism=0`, `pack_mism=0`, `hmx_g0_mism=0`, `epi_g0_max=1.19e-7` on both `v81` and `v79`.

### 3.1 Measured Pcycles & Accuracy (`v81` and `v79`)

#### Hexagon `v81` (`--mv81`)
| Matrix / `K` | Variant | Total 1T pcyc | vs `arm28a` | vs `arm27b` | `act_prep` | `wgt_prep` | `hmx` (sim) | `epilogue` | `act` VTCM | `cos` (FP64) | `max_abs` | SM8850 `Si8T` (Limiter) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `W6_G64` `K=64` | `W8A16_arm28a` | `8,376,783` | `1.00×` | `1.00×` | `242,223` | `3,606,048` | `195,840` | `4,332,672` | `256 KiB` | `1.000000` | `6.03e-3` | `1,022,618` (`HVX8: 992K > HMX 614K`) |
| `W6_G64` `K=64` | `W8A8_exact16` | `9,408,561` | **`0.89×`** | `0.89×` | `233,745` | `3,679,488` | `153,792` | `5,341,536` | `128 KiB` | `0.999945` | `1.72e-1` | `1,156,846` (`HVX8: 1.13M > HMX 430K`) |
| `W6_G64` `K=64` | `W8A8_hi8_abl` | `9,062,961` | `0.92×` | `0.92×` | `233,745` | `3,679,488` | `98,496` | `5,051,232` | `128 KiB` | **`0.740660`** | **`6.00e+0`** | `1,120,558` (`HVX8`) |
| `W6_G64` `K=128` | `W8A16_arm27b` (2-pass) | `16,753,566` | `0.78×` | `1.00×` | `484,446` | `7,212,096` | `391,680` | `8,665,344` | `256 KiB` | `1.000000` | `6.03e-3` | `2,045,236` (`HVX8`) |
| `W6_G64` `K=128` | `W8A16_arm28a` (1-pass) | `13,147,473` | `1.00×` | `1.27×` | `484,401` | `3,606,048` | `391,680` | `8,665,344` | `512 KiB` | `1.000000` | `6.03e-3` | `1,594,474` (`HVX8: 1.53M > HMX 1.23M`) |
| `W6_G64` `K=128` | `W8A8_exact16` | `15,137,589` | **`0.87×`** | `1.11×` | `467,445` | `3,679,488` | `307,584` | `10,683,072` | `256 KiB` | `0.999944` | `1.84e-1` | `1,853,751` (`HVX8: 1.80M > HMX 860K`) |
| `Q8_G64` `K=64` | `W8A16_arm28a` | `8,106,927` | `1.00×` | `1.00×` | `242,223` | `3,336,192` | `195,840` | `4,332,672` | `256 KiB` | `1.000000` | `7.03e-3` | `988,886` (`HVX8: 959K > DMA 624K`) |
| `Q8_G64` `K=64` | `W8A8_exact16` | `9,138,705` | **`0.89×`** | `0.89×` | `233,745` | `3,409,632` | `153,792` | `5,341,536` | `128 KiB` | `0.999939` | `2.37e-1` | `1,123,114` (`HVX8`) |
| `Q8_G64` `K=128` | `W8A16_arm27b` (2-pass) | `16,213,854` | `0.79×` | `1.00×` | `484,446` | `6,672,384` | `391,680` | `8,665,344` | `256 KiB` | `1.000000` | `7.03e-3` | `1,977,772` (`HVX8`) |
| `Q8_G64` `K=128` | `W8A16_arm28a` (1-pass) | `12,877,617` | `1.00×` | `1.26×` | `484,401` | `3,336,192` | `391,680` | `8,665,344` | `512 KiB` | `1.000000` | `7.03e-3` | `1,560,742` (`HVX8: 1.50M > HMX 1.23M`) |
| `Q8_G64` `K=128` | `W8A8_exact16` | `14,867,733` | **`0.87×`** | `1.09×` | `467,445` | `3,409,632` | `307,584` | `10,683,072` | `256 KiB` | `0.999941` | `2.37e-1` | `1,820,019` (`HVX8`) |

#### Hexagon `v79` (`--mv79`)
| Matrix / `K` | `W8A16_arm28a` | `W8A8_exact16` | Speedup vs `arm28a` | `W8A8_hi8_abl` (`cos`) |
|---|---:|---:|---:|---|
| `W6_G64` `K=64` | `11,169,044` | `12,544,748` | **`0.89×`** | `12,083,948` (`0.7407`) |
| `W6_G64` `K=128` | `17,529,964` | `20,183,452` | **`0.87×`** (`1.11×` vs `arm27b` `22.34M`) | `19,261,852` (`0.7416`) |
| `Q8_G64` `K=64` | `10,809,236` | `12,184,940` | **`0.89×`** | `11,724,140` (`0.7222`) |
| `Q8_G64` `K=128` | `17,170,156` | `19,823,644` | **`0.87×`** (`1.09×` vs `arm27b` `21.62M`) | `18,902,044` (`0.7242`) |

### 3.2 Fundamental Roofline Proof: Why `BS-S3` is a Hard `NO-GO` on `G=64`
1. **94%–97% HVX-Bound (`epilogue` + `wgt_prep`), NOT HMX-Bound:** Even on live SM8850 with 8 HVX threads (`HVX8`) overlapped against 1 HMX thread (`Thread 9`), `HVX8 = 992K` (`K=64`) / `1,534K` (`K=128`) ALREADY exceeds live HMX `614K` (`K=64`) / `1,229K` (`K=128`). On `v79` (6 HVX threads), HVX is even more dominant (`2.73M` vs `1.23M`).
2. **Impossible to Reach `1.45×` Even With Zero-Cycle HMX & Idealized Epilogue:** Because `G=64` forces `NG=32` separate drains and FP32 scale-accumulate reductions per `K=2048` row, even if HMX cost `0` pcycles and `W8A8` epilogue matched `W8A16` (`4.33M`/`8.67M`), the absolute mathematical speedup ceiling over `arm28a W8A16` is **`1.03×` (1T) / `1.00×` (8T overlapped)** — and even over old 2-pass `arm27b` at `K=128`, the ceiling is `1.31× < 1.45×` (with `arm28a` single-pass `W8A16` already capturing `1.27×` at `cos = 1.000000`, `max = 6e-3`).
3. **Why `W8A8` Loses `+23%` on `epilogue`:** Hexagon `v81`/`v79` has no single-drain 16-bit `cvt.uh` for 64-row `U8×S8`. Recovering exact 16-bit outputs requires `2× cvt.ub` (`hi` + `lo`) + `vshuff(#-1)` + `vdeal(#-2)` in HVX (`+23%` epilogue cycles) plus `2×` bias banks (`+2%` `wgt_prep`), while single-drain `hi8` collapses accuracy (`cos = 0.72–0.74`).
4. **Actionable Engineering Consequence:** Keep `W8A16` for all `G=64` dense prefill matrices. Reserve 64-row `U8×S8` strictly for **small-`NG` / full-`K` per-row-scale** workloads (`BS-S2` `Q·K^T` where `NG=4` and `K` is native `INT8`, or `V5-A` native `FITQ-t4` per-row `s_row` with `NG=1`!).

---

## 4. Static Assembly, Build & Hygiene Audit
- **`bs_hmx_kernels.S` (`13` exported HVX+HMX symbols, `3,944 B` `.o` on both `v81` & `v79`):** `0` compiler/assembler warnings, **`0` inner-loop stack spills**, **`0` inner-loop calls**, **`0` banned experimental IEEE FP opcodes (`NG-ISA-01`)**, max stack frame `32 B` (callee-save only), `--strict-qf32-phi` compliant, `u8 >= 1` clamp (`NG-ISA-12`) enforced.
- **`bench_bs_s2_qsa.c` & `bench_bs_s3_w8a8.c`:** `0` warnings under `-Wall -Wextra -std=gnu11` on both `-mv81` and `-mv79`.
- **Scope & Hygiene:** Strictly inside `probe/hmx_bs_s2_s3_sim/` (`0` edits to `dsp/`, `src/`, `include/`, `tools/`), `0` ADB calls, `HYGIENE_LEAKS=0`.
