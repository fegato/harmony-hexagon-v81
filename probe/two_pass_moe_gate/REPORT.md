<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Wave-13 Rule #1 Real-Data Ceiling Gate: Layer-Major Two-Pass (`K_super = 512 / 1024`) MoE Prefill on SM8850 (`Hexagon v81`)

**Target Hardware:** Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon `v81` @ `2.112 GHz`, `8×128B` HVX, `1×` Deep-HMX, `8.00 MiB` VTCM, `62.46 GB/s` 40-bit uDMA / `44 GB/s` sustained LPDDR5X floor, Adreno 840 Vulkan 1.4)  
**Target Models:** `Qwen4-35B-A3B` Harmony `V4` (`7.969 GiB` MoE) & `V5-A` (`stock_rot512_locked`, `8.252 GiB` MoE, `72.93% t2 / 19.49% t2.5 / 6.96% t3 / 0.63% t4`)  
**Evidence Basis:** Live SM8850 `arm29a` & Wave-8 `dsp_prof` baselines + exact 7-domain × 40-layer × 256-expert real routing histograms (`hw_quant/out_v4/shared_calib_sens/sensitivity/sensitivity.json`) + cycle-accurate `hexagon-sim --mv81` measurements (`probe/two_pass_moe_gate/bench_moe_m_scaling.c` + `moe_t2_hmx_kernels.S`)

---

## Executive Verdict (Split Decision — Rule #1 Gate)

| Architecture Option | Verdict | `P=2000` MoE DRAM (`V5-A`, `Real_Code`) | `P=2000` Solo NPU MoE Wall (`62.5 GB/s`) | Projected `arm30a V5-A` `P=2000` (`tok/s`) | Projected `arm29a V4` `P=2000` (`tok/s`) | Key Engineering Takeaway |
|---|---|---:|---:|---:|---:|---|
| **Baseline (`K=128` Chunk-Major, HVX `k4`)** | Shipped | `113.57 GB` | `6,212 ms` (`gpu=0%`) / `4,723 ms` (`gpu=55%`) | `113.7` Solo / `124.2` `gpu=55%` | **`105.63`** Solo / **`114.48`** `gpu=55%` *(live)* | Routed MoE is **`3.37×` ALU-bound** (`6,121 ms` HVX vs `1,818 ms` DRAM)! |
| **Option A: Two-Pass (`K_super=512/1024`) WITHOUT Expert HMX** *(HVX `k4` + Vulkan `NT=4` only)* | **`NO-GO`** | **`33.53 / 17.19 GB`** (`-70.5% / -84.9%`) | `5,412 / 5,267 ms` (`-12.9% / -15.2%`) | `119.0 / 120.1` Solo (`+4.6% / +5.6%`)<br>`127.2 / 128.1` `gpu=55%` (`+2.4% / +3.2%`) | `110.2 / 111.0` Solo (`+4.3% / +5.1%`) | **Anemll DRAM-only trap!** Both HVX `k4` & Vulkan `NT=4` flatline at `M >= 4`; `-85%` DRAM yields `< 6%` end-to-end gain. |
| **Option B0: Zero-Transpose Expert HMX at `K=128` ONLY** *(0 host refactor!)* | **`GO` (Step 13A)** | `113.57 GB` (`0%`) | `4,415 ms` (`1.41×` faster MoE) | **`126.1` Solo** (`+10.9%`, beats `gpu=55%`!)<br>`133.5` `gpu=35%` | **`116.5` Solo** (`+10.3%`, beats `gpu=55%`!) | `64.0%` of `Real_Code` pairs already exceed HMX crossover **`M >= 5`**. Instant drop-in DSP win! |
| **Option B1: Two-Pass (`K_super=512/1024`) + Zero-Transpose Expert HMX (`Solo NPU, gpu=0%`)** | **`STRONG GO` (Step 13B)** | **`33.53 / 17.19 GB`** (`-70.5% / -84.9%`) | **`2,020 / 1,381 ms`** (**`3.08× / 4.50×`** MoE!) | **`149.1 / 156.6` Solo** (**`+31.1% / +37.8%`** vs Solo, **`+20.0% / +26.1%`** vs `gpu=55%`!) | **`135.0 / 140.9` Solo** (**`+27.8% / +33.4%`** vs Solo, **`+17.9% / +23.1%`** vs `gpu=55%`!) | **`95.1% / 98.8%`** of pairs hit `W8A16` Deep-HMX (`3.66×–5.66×` ALU win). **Retires Adreno 840 GPU prefill completely!** |
| **Option C: Option B1 + Layer-Major Dense Weight Sharing (`K_super=512/1024`)** | **`STRONG GO` (Phase 2 / 13C)** | `33.53 / 17.19 GB` MoE + `-75% / -88%` Dense | `2,020 / 1,381 ms` MoE + `-1,575 / -1,838 ms` Dense | **`168.9 / 183.0` Solo** (**`+48.5% / +60.9%`** vs Solo, **`+36.0% / +47.3%`** vs `gpu=55%`!) | `149.5 / 161.2` Solo | Amortizes `50.9%` `wgt_unp+bias` overhead on `FITQ-t4` dense HMX projections `4×–8×` across `K_super`. |

### Why This Gate Matters
1. **Pure DRAM reduction (Option A) is a `NO-GO` on SM8850:** Unlike Apple ANE (`anemll-forge`), where MoE prefill is DRAM-bound and cutting `50.4 GB -> 20.2 GB` (`-60%`) directly scales wall time, Harmony's shipped `K=128` SM8850 Routed MoE is **`3.37×` ALU-bound** (`6,121 ms` live-calibrated 8T HVX ALU vs `1,818 ms` 40-bit uDMA DRAM). Both Hexagon `dsp/moe_fused.c` (`step = 4` HVX `k4`) and Adreno 840 `src/tier2_gpu_vk.c` (`QVK_FITQ_STRIP_MAX_T = 4u` `DP4A`) flatline per-token ALU at **`M >= 4`**.
2. **Pairing Layer-Major Two-Pass (`K_super = 512 / 1024`) with Zero-Transpose `FITQ -> W8A16` Deep-HMX (Option B1) is a `STRONG GO`:** Real `hexagon-sim --mv81` measurements prove our new `312`-packet `moe_hvx_fitq_t2_unpack_crot_s8_v81` kernel (`0` spills, `32 B` frame, **`0 / 1,048,576` bit-exact**, `cos = 0.999941` vs HVX `i8` with *higher* 16-bit activation precision) crosses over shipped HVX at **`M = 5`** (`1.06×–1.13×`) and accelerates full experts **`3.66×–3.90×` at `M = 32`** and **`4.75×–5.66×` at `M = 64`**. Raising `K_super = 128 -> 512 / 1024` pushes **`95.1%–98.8%`** of real routing pairs into Deep-HMX (`99.9%–100%` even under worst-case `Uniform` routing!), cutting Solo NPU MoE **`3.08×–4.50×`** (`6,212 -> 2,020 / 1,381 ms`) and lifting `arm30a V5-A` `P=2000` Solo NPU (`gpu=0%`) to **`149.1–156.6 tok/s`** — beating Tri-Silicon Vulkan `gpu=55%` by **`+20%–26%` with ZERO GPU usage**.

---

## 1. Live `arm29a` `P=2000` Stage Breakdown & Projected `arm30a_v5a` Baseline

### 1.1 Live SM8850 Silicon Measurements (`v0.6.0-arm29a`, `K=128`, `V4_fitq_10g_ac.q4rm`)

From live SM8850 (`NX809J`, stock `2.112 GHz`) `bench_summary.json` and Wave-8 roofline telemetry (`docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md`):

- **Live `arm29a` `P=2000` (`K=128`):**
  - Tri-Silicon (`gpu=55%`, Vulkan 1.4 + 9.27 MiB HPM): **`114.48 tok/s`** (**`17,470.7 ms`**)
  - Solo NPU (`gpu=0%`): **`105.63 tok/s`** (**`18,934.0 ms`**) — GPU peel saves **`1,463.3 ms`** (`7.7%` of wall time)
- **Live `arm29a` `P=512` (`K=128`):**
  - Tri-Silicon (`gpu=55%`): **`81.39 tok/s`** (`6,290.7 ms`; `83.09 tok/s` with DFlash2)
  - Solo NPU (`gpu=0%`): **`77.37 tok/s`** (`6,617.6 ms`) — GPU peel saves `326.9 ms`
- **Live `arm29a` Full-Session `dsp_prof_ms` (`P=512 + D=64 + P=2000 + D=64`, total `30,572.5 ms`):**
  - `hc = 3,747.1 ms`, `gdn = 7,825.5 ms`, `qsa = 2,522.2 ms`, `ple = 493.2 ms`, `router = 695.5 ms`, `shared = 680.2 ms`, `moe_hit = 2,917.4 ms`, `moe_wait = 4,458.0 ms` (100% prefill GPU peel + UFS wait), `moe_miss = 1,483.5 ms`, `lm_head = 729.9 ms`, `mtp = 1,952.5 ms`, `dma_wait = 245.4 ms` (sub-counter), `hmx = 4,306.6 ms` (sub-counter), unprofiled/host ring = `3,067.5 ms`.
  - Check: `P=512 (6,290.7) + P=2000 (17,470.7) = 23,761.4 ms`, leaving `6,811.1 ms` for `D=64+64` (`128` decode tokens @ `~18.8 tok/s`, including `lm_head = 729.9` + `mtp = 1,952.5` + `~4,129 ms` decode trunk).

### 1.2 Silicon-Calibrated `P=2000` Stage Breakdown (`arm29a V4` vs Projected `arm30a V5-A`)

Calibrating our exact `hexagon-sim --mv81` 8T HVX ALU integral against **two independent live SM8850 anchors**:
1. **Wave-8 Live Anchor (`K=64`, `2,512` prefill tok, Solo NPU `V4`):** Raw `hexagon-sim` 8T HVX ALU = `5,877.0 ms` vs live silicon `moe_hit = 7,813.8 ms` (`94.5–96.7%` hit -> `~8,050 ms` 100%-expert equiv) => **`1.37×` silicon-to-sim factor** (78% HVX efficiency + 8T barrier/gather/axpy overhead).
2. **`arm29a` Live Anchor (`K=128`, `P=2000`, `V4`):** Raw `hexagon-sim` 8T HVX ALU = `4,149.1 ms`; using a conservative **`1.45×` HVX silicon factor** (`1.35×` for HMX, which has `4×–8×` fewer worker barriers per expert) gives `6,016 ms` (`6,104 ms` wall w/ 5% non-overlapped uDMA tail) Solo NPU Routed MoE, matching both `arm29a` session residual (`~6.0–6.7 s`) and `gpu=0% -> gpu=55%` delta (`-1,463.3 ms` -> `4,641 ms` `gpu=55%` MoE).

| `P=2000` Stage (`K=128`, 40 Layers) | `arm29a V4` Solo (`gpu=0%`) | `arm29a V4` Tri-Silicon (`gpu=55%`) | Projected `arm30a V5-A` Solo (`gpu=0%`) | Projected `arm30a V5-A` Tri-Silicon (`gpu=55%`) | Notes / Source |
|---|---:|---:|---:|---:|---|
| **Routed MoE (`40L × 256E`, top-8)** | **`6,104 ms` (`32.2%`)** | **`4,641 ms` (`26.6%`)** | **`6,212 ms` (`35.3%`)** | **`4,723 ms` (`29.3%`)** | `V5-A` MoE `+3.5%` heavier mix (`8.252` vs `7.969 GiB`) |
| **GDN (`30L`: `in_proj_qkv/z`, `out_proj`, WY+conv)** | `5,450 ms` (`28.8%`) | `5,450 ms` (`31.2%`) | `4,250 ms` (`24.2%`) | `4,250 ms` (`26.4%`) | Gate V5-A: `2.01×–2.15×` on `60` native `FITQ-t4` GDN mats (`-1.20 s`) |
| **mHC (`40L` 4-stream `hc_down/up + mix4`)** | `2,750 ms` (`14.5%`) | `2,750 ms` (`15.7%`) | `2,750 ms` (`15.6%`) | `2,750 ms` (`17.1%`) | `Q8_G64` HMX (`2 × 64` pinned VTCM) |
| **QSA (`10L`: `q/k/v/o_proj` + BS-S2 HMX attn)** | `1,750 ms` (`9.2%`) | `1,750 ms` (`10.0%`) | `1,500 ms` (`8.5%`) | `1,500 ms` (`9.3%`) | Gate V5-A: `15` native `FITQ-t4` QSA mats (`-0.25 s`) |
| **Shared Expert (`40L` dense)** | `500 ms` (`2.6%`) | `500 ms` (`2.9%`) | `500 ms` (`2.8%`) | `500 ms` (`3.1%`) | `W6_G64`/`Q8_G64` dense HMX |
| **Router (`40L`, `256 × 2048`)** | `510 ms` (`2.7%`) | `510 ms` (`2.9%`) | `510 ms` (`2.9%`) | `510 ms` (`3.2%`) | Dense FP32/Q8 GEMM |
| **PLE (`L1`) + Host/Ring/Sync Overhead** | `1,870 ms` (`9.9%`) | `1,870 ms` (`10.7%`) | `1,870 ms` (`10.6%`) | `1,870 ms` (`11.6%`) | `~360 ms` PLE + `~1,510 ms` unprofiled/host |
| **TOTAL `P=2000` WALL TIME (`tok/s`)** | **`18,934 ms` (`105.63`)** | **`17,471 ms` (`114.48`)** | **`17,592 ms` (`113.69`)** | **`16,103 ms` (`124.20`)** | **Routed MoE is the #1 single bottleneck (`35.3%` Solo / `29.3%` GPU) on `arm30a V5-A`!** |

---

## 2. Real Routing Histogram & DRAM Traffic Ceiling (`sensitivity.json`)

Extracted directly from `hw_quant/out_v4/shared_calib_sens/sensitivity/sensitivity.json` (`226,966` real tokens/layer across 7 domains × 40 layers × 256 experts, top-8 routing) and evaluated via exact full Binomial PMFs (zero truncation at `M = 64`) in `probe/two_pass_moe_gate/analyze_real_routing.py` & `project_two_pass_ceiling.py`.

### 2.1 Real Single-Domain Skew vs `Real_Pooled` vs `Uniform` vs `Zipf(0.85)`

Real Qwen4-35B-A3B single-domain prompts are **substantially more concentrated** than `Uniform` (`E_eff = 256`):
- `Real_STEM`: `E_eff = 127.4 / 256` (top-25% experts carry `~70%` of tokens, `max/mean = 11.6×`)
- `Real_Code`: `E_eff = 162.7 / 256` (`max/mean = 6.9×`)
- `Real_LongCtx`: `E_eff = 168.5 / 256` (`max/mean = 5.2×`)
- `Real_Pooled` (all 7 domains mixed): `E_eff = 211.0 / 256`

| Regime | `K_chunk` | Active Exp / Layer (`%`) | Mean `M` (Active) | `p95 M` | `max E[M]` | Pairs `M=1..3` | Pairs `M=4..7` | Pairs `M=8..15` | **Pairs `M>=16`** | **Pairs `M>=32`** | **Pairs `M>=64`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Real_Code`** | `64` | `170.4` (`66.6%`) | `3.00` | `6.5` | `21.7` | `40.6%` | `36.4%` | `20.7%` | `2.3%` | `0.0%` | `0.0%` |
| **`Real_Code`** | `128` | `206.5` (`80.7%`) | `4.96` | `13.0` | `43.3` | `19.4%` | `29.1%` | `33.3%` | `18.2%` | `1.5%` | `0.0%` |
| **`Real_Code`** | `256` | `230.1` (`89.9%`) | `8.90` | `26.0` | `86.7` | `6.9%` | `17.1%` | `28.4%` | `47.6%` | `15.8%` | `1.3%` |
| **`Real_Code`** | **`512`** | `242.5` (`94.7%`) | **`16.89`** | `52.1` | `173.3` | `1.9%` | `6.5%` | `18.1%` | **`73.4%`** | **`45.8%`** | `14.7%` |
| **`Real_Code`** | **`1024`** | `248.5` (`97.1%`) | **`32.96`** | `104.1` | `346.7` | `0.4%` | `1.8%` | `7.0%` | **`90.8%`** | **`72.1%`** | **`45.0%`** |
| **`Real_Code`** | `2000` | `251.4` (`98.2%`) | `63.65` | `203.3` | `677.1` | `0.1%` | `0.4%` | `2.0%` | `97.5%` | `89.9%` | `70.5%` |
| **`Real_STEM`** | `512` / `1024` | `218.4` / `227.9` | `18.76` / `35.95` | `65.3` / `130.7` | `285.8` / `571.6` | `2.0%` / `0.6%` | `5.4%` / `1.7%` | `15.1%` / `5.6%` | **`77.6%` / `92.0%`** | **`53.2%` / `76.5%`** | `31.9%` / `52.4%` |
| **`Real_LongCtx`** | `512` / `1024` | `241.0` / `248.1` | `16.99` / `33.02` | `46.3` / `92.7` | `130.3` / `260.6` | `1.9%` / `0.5%` | `5.5%` / `1.7%` | `16.5%` / `5.7%` | **`76.2%` / `92.0%`** | **`40.3%` / `75.1%`** | `10.2%` / `38.7%` |
| **`Real_Pooled`** | `128` / `512` / `1024` | `230.9` / `251.4` / `253.9` | `4.43` / `16.29` / `32.26` | `8.4` / `33.6` / `67.2` | `40` / `160` / `320` | `21.2%` / `0.9%` / `0.2%` | `47.2%` / `4.4%` / `0.8%` | `27.3%` / `24.7%` / `4.5%` | `4.3%` / **`70.1%` / `94.5%`** | `0.4%` / **`19.7%` / `68.3%`** | `0%` / `3.1%` / `17.8%` |
| **`Uniform`** | `128` / `512` / `1024` | `251.6` / `256.0` / `256.0` | `4.07` / `16.00` / `32.00` | `4` / `16` / `32` | `4` / `16` / `32` | `23.8%` / `0.0%` / `0.0%` | `65.8%` / `0.4%` / `0.0%` | `10.4%` / `36.4%` / `0.0%` | `0.0%` / **`63.2%` / `100.0%`** | `0.0%` / `0.0%` / **`59.4%`** | `0%` / `0%` / `0%` |
| **`Zipf(0.85)`** | `128` / `512` / `1024` | `213.8` / `255.1` / `256.0` | `4.79` / `16.06` / `32.00` | `12.6` / `50.2` / `100.4` | `111` / `444` / `889` | `25.3%` / `1.9%` / `0.1%` | `21.4%` / `12.3%` / `1.9%` | `15.9%` / `19.6%` / `14.6%` | `37.4%` / **`66.2%` / `83.4%`** | `24.6%` / `49.9%` / `65.0%` | `13.3%` / `36.0%` / `49.4%` |

### 2.2 Exact `P=2000` MoE DRAM Weight Reads & Roofline Floors (`V4` `7.969 GiB` & `V5-A` `8.252 GiB`)

| `K_super` (`P=2000` Passes) | `V4` DRAM (`Real_Code`) | **`V5-A` DRAM (`Real_Code`)** | `V5-A` DRAM (`Real_Pooled`) | `V5-A` DRAM (`Uniform`) | `V5-A` vs `K=128` | Min Wall @ `44.0 GB/s` | Min Wall @ `62.46 GB/s` | Min Wall @ `70.19 GB/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `64` (`32` passes) | `179.43 GB` | `185.80 GB` | `215.48 GB` | `242.19 GB` | `+63.6%` | `4,223 ms` | `2,975 ms` | `2,647 ms` |
| **`128` (`16` passes — baseline)** | `109.68 GB` | **`113.57 GB`** | `127.18 GB` | `138.78 GB` | `0.0%` | `2,581 ms` | **`1,818 ms`** | `1,618 ms` |
| `256` (`8` passes) | `61.33 GB` | `63.50 GB` | `67.90 GB` | `70.85 GB` | `-44.1%` | `1,443 ms` | `1,017 ms` | `905 ms` |
| **`512` (`4` passes)** | `32.38 GB` | **`33.53 GB`** | `34.79 GB` | `35.44 GB` | **`-70.5%`** | `762 ms` | **`537 ms`** | `478 ms` |
| **`1024` (`2` passes)** | `16.60 GB` | **`17.19 GB`** | `17.57 GB` | `17.72 GB` | **`-84.9%`** | `391 ms` | **`275 ms`** | `245 ms` |
| `2000` (`1` pass) | `8.40 GB` | `8.70 GB` | `8.83 GB` | `8.86 GB` | `-92.3%` | `198 ms` | `139 ms` | `124 ms` |

**Key DRAM Insight:** At `K=128`, `V5-A` MoE DRAM floor (`1,818 ms` @ `62.46 GB/s`, `2,581 ms` @ `44 GB/s`) is **already `2.4×–3.4×` smaller** than live-calibrated HVX ALU (`6,121 ms`). Moving to `K_super = 512 / 1024` slashes LPDDR5X traffic by **`-70.5% / -84.9%`** (`537 / 275 ms`), freeing massive DRAM bandwidth and thermal power — **but ONLY translates into wall-clock speedup if expert compute scales down with `M` too!**

---

## 3. Hexagon `v81` HMX / HVX `M`-Scaling Micro-Ceiling (`hexagon-sim --mv81` + Code Audit)

### 3.1 Production Code Audit: Why Shipped NPU & Vulkan Both Flatline at `M >= 4`

1. **Hexagon NPU `FITQ` MoE (`dsp/moe_fused.c:1108-1527`, `dsp/q4_fitq_ops.c:653,818`):**
   - **Zero HMX instructions in shipped Routed MoE.** Both the 8-thread VTCM ping-pong hit pipeline (`moe_run_fitq_hit_pipe`) and the per-expert fallback (`q4_fitq_gate_up_forward_f32`, `q4_fitq_mat_forward_f32`) strictly loop `t0 += step_real` with **`step <= 4`** (`k4` HVX GEMV, padding `rem == 3 -> 4`).
   - Every 4 tokens, the 8 HVX threads **re-decode the entire `FITQ` expert weights from scratch** (`t2/t2.5/t3/t4` SyAv LUT/multiply-shift unpack + `vrmpy`), causing per-token ALU to flatline permanently for all `M >= 4`.
2. **Adreno 840 Vulkan 1.4 MoE (`src/tier2_gpu_vk.c:52,1594-1640`):**
   - Strictly strip-loops **`QVK_FITQ_STRIP_MAX_T = 4u`** (`NT = 1..4` `DP4A` shaders) inside `QVK_FITQ_CAP_PAIRS = 512u` (`9.27 MiB` HPM sub-batches).
   - Live `arm27b` telemetry (`bench_summary.json`): `50,665` experts (`40.56 GiB`) in `4,894.56 ms` = `96.6 µs/expert` (`8.90 GB/s` effective). Raising `M` above `4` on shipped Vulkan `NT=4` only removes `M=1..3` tail strips + improves L2 cache hit rate (`~15–20%` gain max); unlocking `M >= 16` scaling on Adreno 840 would require rewriting the Vulkan MoE path to `VK_KHR_cooperative_matrix` FP16 (`4.12 TFLOPS` peak in Gate V5-C).

### 3.2 Breakthrough: Zero-Transpose `FITQ -> W8A16` Deep-HMX Expert Kernel

All four Harmony MoE tiers (`t2`, `t2.5`, `t3`, `t4`) store `32`-row × `16`-col tiles whose unpacked `uint8` codes `q` sit in **exact Hexagon HMX `weight.b` croton layout** — zero matrix transpose required! Converting unsigned `q` -> signed `int8` via a single `vxor(q, 0x80)` (`q_s8 = q - 128`) shifts the exact FITQ DC offset to `+(32768 - 32347)/256 = +421/256 * sum_a`, directly reusing Wave-12 `arm30a_v5a`'s already-shipped `q4_hmx_build_fitq_bias_w8a16_v81`, `q4_hmx_quant_act_u16_full_v81`, `q4_hmx_gemm_32xK_w8a16_v81`, `q4_hmx_epi_fitq_w8a16_tile_v81`, and `q4_hvx_deswizzle_512_f32_v81`!

We authored and audited `probe/two_pass_moe_gate/moe_t2_hmx_kernels.S` (`moe_hvx_fitq_t2_unpack_crot_s8_v81`, fused `sum_w` + `l2_w`, `18` packets/row) and benchmarked full experts (`gate [512×2048] + up [512×2048] + SwiGLU + FWHT-512 + down [2048×512] + FWHT-128`) on `hexagon-sim --mv81`:

- **Static Audit (`tests/check_asm.py --strict-qf32-phi --max-frame-bytes 4096`):** **`PASS`** — `312` packets, `2.67` insns/pkt, **`32 B` frame**, `2` HW loops, `1` `l2fetch`, **`0` inner spills**, **`0` inner calls**, **`0` banned IEEE FP ops**.
- **Correctness (`[CHECK 1]`):** `FITQ-t2 [512×2048] zero-transpose s8 unpack`: **`mism = 0, stat_mism = 0 / 1,048,576`** (bit-exact across all weights and `sum_w`/`l2_w` accumulators).
- **End-to-End Accuracy (`[CHECK 2]`):** Full `FITQ-t2` expert (`gate + up + SwiGLU + down`) HMX `W8A16` vs shipped HVX `i8`: **`cos = 0.999941`** (note: HMX `W8A16` uses **16-bit** `uint16` activations vs HVX's 8-bit `int8`, matching Gate V5-A Dense `cos = 1.000000` vs FP64 — i.e., **strictly higher numerical accuracy** than shipped HVX MoE!).

### 3.3 Exact Measured `hexagon-sim --mv81` Per-`M` Cycle Tables (`M = 1..64`)

#### Table 1: Shipped HVX `FITQ` Full Expert (`gate+up+SwiGLU+down`, `1T` pcycles, `pad3->4`)

| `M` | `t2` Total (`pcyc/tok`) | `t2p5` Total (`pcyc/tok`) | `t3` Total (`pcyc/tok`) | `t4` Total (`pcyc/tok`) | Scaling Regime |
|---:|---:|---:|---:|---:|---|
| `1` | `205,599` (`205,599`) | `279,327` (`279,327`) | `279,327` (`279,327`) | `427,917` (`427,917`) | Single-token decode |
| `2` | `256,422` (`128,211`) | `330,132` (`165,066`) | `330,132` (`165,066`) | `417,756` (`208,878`) | `k2` amortizes decode |
| `3` | `342,021` (`114,007`) | `415,731` (`138,577`) | `415,731` (`138,577`) | `524,145` (`174,715`) | `pad3->4` (`arm27b`) |
| **`4`** | **`353,262` (`88,315`)** | **`426,972` (`106,743`)** | **`426,972` (`106,743`)** | **`535,386` (`133,846`)** | **`k4` ALU floor reached!** |
| `8` | `705,531` (`88,191`) | `852,951` (`106,618`) | `852,951` (`106,618`) | `1,069,779` (`133,722`) | **0.1% gain — flatlined!** |
| `16` | `1,410,069` (`88,129`) | `1,704,909` (`106,556`) | `1,704,909` (`106,556`) | `2,138,565` (`133,660`) | **0.2% gain — flatlined!** |
| `32` | `2,819,145` (`88,098`) | `3,408,825` (`106,525`) | `3,408,825` (`106,525`) | `4,276,137` (`133,629`) | **0.2% gain — flatlined!** |
| `64` | `5,644,785` (`88,199`) | `6,824,145` (`106,627`) | `6,824,145` (`106,627`) | `8,558,769` (`133,730`) | **0.1% gain — flatlined!** |

#### Table 2: Zero-Transpose `FITQ-t2` -> Full-`K` `W8A16` Deep-HMX Expert (`hexagon-sim --mv81`)

| `M` | HMX `1T` Total (`pcyc/tok`) | `act` | `wgt` | `bias` | `hmx` (sim) | `epi` | `swg` | `Si8T` Wall pcyc | **`8T` Speedup vs HVX8** | With Pre-Quant `X_u16` (`noAct`) | Limiter |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1` | `492,960` (`492,960`) | `44,502` | `338,748` | `17,604` | `4,236` | `74,112` | `13,758` | `61,091` | `0.42×` *(HVX)* | `0.46×` | `HVX8` |
| `4` | `520,302` (`130,075`) | `47,796` | `338,748` | `17,604` | `4,236` | `90,474` | `21,444` | `64,508` | `0.68×` *(HVX)* | `0.75×` | `HVX8` |
| **`5`** | `529,418` (`105,884`) | `48,894` | `338,748` | `17,604` | `4,236` | `95,928` | `24,006` | `65,648` | **`1.06×` *(CROSSOVER!)*** | **`1.07×`** | `HVX8` |
| **`8`** | `556,806` (`69,600`) | `52,212` | `338,748` | `17,604` | `4,236` | `112,290` | `31,716` | `69,071` | **`1.28×`** | **`1.41×`** | `HVX8` |
| **`12`** | `593,298` (`49,441`) | `56,622` | `338,748` | `17,604` | `4,236` | `134,106` | `41,982` | `73,633` | **`1.80×`** | **`1.99×`** | `HVX8` |
| **`16`** | `629,802` (`39,362`) | `61,038` | `338,748` | `17,604` | `4,236` | `155,922` | `52,254` | `78,196` | **`2.25×`** | **`2.50×`** | `HVX8` |
| **`24`** | `702,882` (`29,286`) | `69,906` | `338,748` | `17,604` | `4,236` | `199,554` | `72,834` | `87,331` | **`3.03×`** | **`3.36×`** | `HVX8` |
| **`32`** | `775,503` (`24,234`) | `78,546` | `338,748` | `17,604` | `4,236` | `243,186` | `93,183` | `96,408` | **`3.66×`** | **`4.07×`** | `HVX8` |
| **`48`** | `1,048,722` (`21,848`) | `139,491` | `338,748` | `17,604` | `8,472` | `399,108` | `145,299` | `130,031` | **`4.07×`** | **`4.70×`** | `HVX8` |
| **`64`** | `1,194,423` (`18,662`) | `156,999` | `338,748` | `17,604` | `8,472` | `486,372` | `186,228` | `148,244` | **`4.76×`** | **`5.49×`** | `HVX8` |
| `128` *(exact fit)* | `2,032,920` (`15,882`) | `314,160` | `338,748` | `17,604` | `16,944` | `972,744` | `372,720` | `251,997` | **`5.59×`** | **`6.01×`** | `HVX8` |

#### Table 3: Zero-Transpose `FITQ-t4` -> Full-`K` `W8A16` Deep-HMX Expert (`hexagon-sim --mv81`)

| `M` | HMX `1T` Total (`pcyc/tok`) | `wgt` | `Si8T` Wall pcyc | **`8T` Speedup vs HVX8** | With Pre-Quant `X_u16` (`noAct`) |
|---:|---:|---:|---:|---:|---:|
| `4` | `845,214` (`211,303`) | `663,660` | `105,122` | `0.64×` *(HVX)* | `0.67×` |
| **`5`** | `854,330` (`170,866`) | `663,660` | `106,262` | **`1.13×` *(CROSSOVER!)*** | **`1.14×`** |
| **`8`** | `881,718` (`110,214`) | `663,660` | `109,685` | **`1.22×`** | **`1.30×`** |
| **`16`** | `954,714` (`59,669`) | `663,660` | `118,810` | **`2.25×`** | **`2.40×`** |
| **`32`** | `1,100,415` (`34,387`) | `663,660` | `137,022` | **`3.90×`** | **`4.20×`** |
| **`64`** | `1,519,335` (`23,739`) | `663,660` | `188,858` | **`5.66×`** | **`6.32×`** |

**Critical Silicon Observations:**
- **Hybrid Dispatch Cutoff = `M >= 5`:** Because HVX jumps from 1 `k4` strip (`M=4`) to 2 strips (`k4 + k1` at `M=5`, decoding the full expert twice!), HMX `W8A16` ALREADY beats HVX at **`M = 5`** across every tier (`1.06×` `t2`, `1.13×` `t4`)! Using `M <= 4 -> HVX k4`, `M >= 5 -> HMX W8A16` guarantees **zero regressions** on small experts (and `0%` decode regression!).
- **Thread-9 HMX Duty Cycle is `< 6%`:** Across `M = 1..128`, `hmx_sim` (`4.2k–16.9k` pcyc, `8.5k–33.9k` silicon) is **`11×–16×` smaller** than the 8-thread HVX work (`61k–252k` pcyc), meaning Thread-9 HMX runs **100% hidden** behind the 8 HVX threads with zero compute contention!
- **Layer-Shared Pre-Quantized `X_u16`:** Just as `dsp/moe_fused.c:1065-1079` already pre-quantizes `gu_xq_all[K, 2048]` int8 ONCE per layer (all 256 experts share `m0->g_insign`), pre-quantizing `X_u16[K_super, 2048]` (`2 MiB` @ `512`, `4 MiB` @ `1024`) ONCE per layer removes `1,098 * M` pcyc/expert cleanly. *(Note: All headline projections below conservatively include per-expert `act_qp`; pre-quantized `X_u16` adds a further `+0.5–1.0 tok/s` upside.)*

---

## 4. End-to-End Multi-Regime Projections (`P=512`, `P=2000`, `P=4096`)

### 4.1 `arm30a V5-A` `P=2000` Solo NPU (`gpu=0%`) Across ALL Routing Regimes (Robustness Check)

| Routing Regime | `K=128` HVX *(Baseline)* | `K=128` HMX *(Step 13A)* | `K=512` HVX *(Opt A)* | **`K=512` HMX *(Opt B1)*** | **`K=1024` HMX *(Opt B1)*** | `K=2000` HMX | `HMX` Pair Share (`K=512 / 1024`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Real_Code`** | `113.69` | `126.62` (`+11.4%`) | `119.11` (`+4.8%`) | **`149.26`** (`+31.3%`) | **`156.73`** (`+37.9%`) | `161.14` | `95.1% / 98.8%` |
| **`Real_STEM`** | `114.54` | `130.48` (`+13.9%`) | `119.28` (`+4.1%`) | **`151.11`** (`+31.9%`) | **`157.66`** (`+37.6%`) | `161.56` | `95.5% / 98.6%` |
| **`Real_LongCtx`** | `113.79` | `125.80` (`+10.6%`) | `119.11` (`+4.7%`) | **`149.49`** (`+31.4%`) | **`156.81`** (`+37.8%`) | `161.15` | `95.5% / 98.7%` |
| **`Real_Pooled`** | `113.23` | `121.81` (`+7.6%`) | `119.07` (`+5.2%`) | **`148.12`** (`+30.8%`) | **`156.42`** (`+38.1%`) | `161.03` | `97.4% / 99.5%` |
| **`Uniform` *(adversarial)*** | `113.01` | `118.27` (`+4.7%`) | `119.05` (`+5.3%`) | **`147.31`** (`+30.4%`) | **`156.34`** (`+38.3%`) | `161.04` | **`99.9% / 100.0%`** |

*(Note: Table above excludes the `9–18 ms` FastRPC RTT; including `17.9 ms` / `9.0 ms` RTT changes `Real_Code` by `-0.20 / -0.11 tok/s` to `149.06 / 156.62 tok/s`.)*

**Zero Distribution Fragility:** At `K_super = 512 / 1024`, Option B1 delivers **`147.3–151.1 tok/s`** (`K=512`) and **`156.3–157.7 tok/s`** (`K=1024`) across **every single routing regime including adversarial `Uniform`** (within `< 0.9%` spread!).

### 4.2 Prompt-Length Impact (`P=512`, `P=2000`, `P=4096` on `arm30a V5-A`, `Real_Code`, Solo NPU)

| Prompt Length | Baseline `K=128` HVX | Opt A `K=512` HVX | **Opt B1 `K=512` HMX** | **Opt B1 `K=1024` HMX** | Opt C `K=512 / 1024` (+Dense Share) | MoE DRAM Reduction |
|---|---:|---:|---:|---:|---:|---:|
| **`P = 512`** | `82.78 tok/s` (`28.59 GB`) | `85.57` (`+3.4%`) | **`100.20 tok/s` (`+21.0%`)** | *(1 pass = `512`)* | **`108.71 tok/s`** (`+31.3%`) | `28.59 -> 8.39 GB` (**`-70.6%`**) |
| **`P = 2000`** | `113.69 tok/s` (`113.57 GB`) | `118.98` (`+4.6%`) | **`149.06 tok/s` (`+31.1%`)** | **`156.62 tok/s` (`+37.8%`)** | **`168.88 / 182.95 tok/s`** | `113.57 -> 33.53 / 17.19 GB` (**`-70.5% / -84.9%`**) |
| **`P = 4096`** | `112.69 tok/s` (`228.75 GB`) | `117.90` (`+4.6%`) | **`147.60 tok/s` (`+31.0%`)** | **`154.76 tok/s` (`+37.3%`)** | **`167.02 / 180.43 tok/s`** | `228.75 -> 67.15 / 34.40 GB` (**`-70.6% / -85.0%`**) |

### 4.3 Vulkan `gpu_split` Re-Evaluation Under Expert HMX (Option B2 vs Solo B1)

Once Hexagon NPU Expert HMX runs `3.08×–4.50×` faster (`2.02 s / 1.38 s` for 100% of `P=2000` experts), keeping the existing **`gpu=55%`** Vulkan `NT=4` peel (`~3.9 s`) would **actively slow down prefill by `~2×` (`moe_wait` regression!)**. Re-tuning the peel fraction gives:
- **Shipped Vulkan `NT=4` (`~20%` peel):** `153.7 tok/s` (`K=512`, `+3.1%` over Solo) / `160.1 tok/s` (`K=1024`, `+2.2%` over Solo).
- **Rewritten Vulkan `VK_KHR_cooperative_matrix` FP16 (`~35–40%` peel):** `157.4 tok/s` (`K=512`, `+5.6%`) / `162.8 tok/s` (`K=1024`, `+3.9%`).
- **Recommendation:** Ship **Solo NPU (`gpu=0%`) Option B1** as the default for `K_super >= 512` — eliminating Adreno 840 power/thermals, `9.27 MiB` HPM contention, Vulkan DMA-BUF import overhead, and cross-processor `moe_wait` jitter for only `2%–3%` vs `NT=4`!

---

## 5. Rule #2 Full-System Cost Accounting (Memory, VTCM, Heap, IPC, Watchdog, Thermal)

### 5.1 Host `dma_buf` / RPCMEM Activation Footprint (4-Stream mHC Explicitly Accounted!)

Qwen4-35B-A3B uses a **4-stream mHC residual (`R[K_super, 8192]` FP32 = `32 KiB/token`)**, NOT a 1-stream (`8 KiB/token`) residual! Note that `src/fastrpc_bridge.c:8587` (`q4_engine_run_layer_major`) **already allocates `H_all[total_tok, 8192]`** on the host, so placing `R_all` in a shared `dma_buf` eliminates the `memcpy` in/out per chunk too!

| Buffer (Shared Host `dma_buf`, Zero-Copy DSP VA) | Formula | `K_super = 512` | `K_super = 1024` | `K_super = 2000` | Notes |
|---|---|---:|---:|---:|---|
| **`R_all` (4-stream mHC residual)** | `K_super × 8,192 × 4 B` | **`16.00 MiB`** | **`32.00 MiB`** | `62.50 MiB` | Live across Pass A & Pass B of layer `l` |
| **`x_moe` (post-RMSNorm MoE input)** | `K_super × 2,048 × 4 B` | `4.00 MiB` | `8.00 MiB` | `15.63 MiB` | Written by Pass A (`4–8` sub-chunks), read by Pass B |
| **`y_routed` (pooled MoE output accum)** | `K_super × 2,048 × 4 B` | `4.00 MiB` | `8.00 MiB` | `15.63 MiB` | Replaces CDSP `y_slots`; added into `R_all` on next Pass A or fused epilogue |
| **`router_idx` + `router_w` (`top_k=8`)** | `K_super × 8 × (2 B + 4 B)` | `0.02 MiB` | `0.05 MiB` | `0.09 MiB` | Emitted by Pass A, consumed by Pass B CSR builder |
| **`X_u16` (optional layer-shared HMX act)** | `K_super × 2,048 × 2 B` | `2.00 MiB` | `4.00 MiB` | `7.81 MiB` | Pre-quantized once per layer for all 256 experts |
| **TOTAL EXTRA HOST `dma_buf` (Option B1)** | — | **`24.02 MiB`** (`26.02` w/ `X_u16`) | **`48.05 MiB`** (`52.05` w/ `X_u16`) | `93.85 MiB` (`101.66`) | **`0.22% / 0.44%` of `11.0 GiB` budget — 100% safe on `12 GB` & `16 GB` phones!** |
| *(Optional Option C `QKVZ_all` buffer)* | `K_super × 12,288 × 4 B` | `+24.00 MiB` | `+48.00 MiB` | `+93.75 MiB` | Only needed for full Phase-2 GDN `in_proj_qkv/z` sharing (not needed for `hc+shared+router` sharing!) |

### 5.2 CDSP `32 MiB` Heap & `4,096 B` Stack Feasibility (3 Mandatory Refactors Caught!)

Current hardened `K=128` CDSP heap is **`31.50 MiB`** (`docs/specs/DSP_K128_MACROBATCH_AUDIT.md:97`). Pass A continues running in `128`-token sub-chunks (`+0 B` heap in GDN/QSA/mHC!), while Pass B runs a single pooled `K_super`-token Routed MoE pass requiring **3 surgical fixes**:
1. **Eliminate `y_slots` (`-32 / -64 MiB` saved!):** `y_slots[K_super, 8, 2048]` would be `32 MiB` (`K=512`) / `64 MiB` (`K=1024`) — impossible in CDSP heap. Setting **`y_slots = NULL`** (already natively handled in `dsp/moe_fused.c:1437`!) accumulates directly into `y_routed[K_super, 2048]` (`4/8 MiB` in host `dma_buf`) via `q4_hvx_vec_axpy_f32_v81`. Because Solo NPU executes experts strictly in ascending `expert_id` (`0..255`), floating-point addition order is **100% deterministic & bit-exact** across runs!
2. **Replace Fixed `moe_group_t[256]` with Flat CSR (`-1.95 MiB` saved!):** `dsp/moe_fused.c:76-79` currently declares `uint8_t tok_idx[Q4_MAX_BATCH_K]` (`192 KiB` at `K=128`, would overflow `uint8_t` at `K > 256` and balloon to `2.0 MiB` at `K=1024`). Replacing with a flat CSR (`uint16_t csr_tok[K_super * 8]`, `float csr_w[K_super * 8]`, `uint32_t csr_off[257]`) uses **`25 KiB` @ `K=512` / `49 KiB` @ `K=1024`** — actually **`-143 KiB` SMALLER** than `K=128`!
3. **`4,096 B` Stack Headroom:** Zero stack growth (`moe_hvx_fitq_t2_unpack_crot_s8_v81` frame = **`32 B`**, `q4_moe_layer_forward` stays `<= 3,648 B`).
- **Net CDSP Heap Delta for Option B1 (`K_super = 512 / 1024`):** **`<= +0.1 MiB`** (stays **`~31.5 MiB`**, 100% safe on both `SM8850` `v81` and `SM8750` `v79`!).

### 5.3 `8.00 MiB` VTCM Budget (`SM8850` `v81` Mode A + HMX Expert Overlay)

| VTCM Region (Pass B Routed MoE) | Size (`KiB`) | Purpose |
|---|---:|---|
| Pinned constants (LUTs, bias banks, `12×2 KiB` thread scratch) | `96` | Existing `vtcm_mgr.c` pinned pool |
| Raw `FITQ` expert ping-pong (`2 × 1,664 KiB` — covers up to `t4` `1,634 KiB`!) | `3,328` | `uDMA40` loads expert `e+1` while HVX+HMX compute expert `e` |
| HMX `wgt_crot` (`16 × 64 KiB` `[512×2048]` `s8` — **double-buffered `2 × 1,024 KiB`**!) | `2,048` | Unpacks `up` / `down_band` on 8T HVX while Thread-9 HMX runs `gate` |
| HMX `act_crot` (`2 × 128 KiB` for `M <= 64`, streamed per `64`-tok tile for `M > 64`) | `256` | `32×2048` `uint16` activation crotons |
| HMX `out_crot` (`16 × 2 KiB`) + `bias_buf` (`16 × 256 B`) + worker scratch (`240 KiB`) | `276` | Epilogue + SwiGLU scratch |
| **TOTAL VTCM USED (Double-Buffered HMX MoE)** | **`6,004 KiB` (`5.86 MiB`)** | **`2.14 MiB` FREE inside `8.00 MiB` `v81` VTCM (`+0 B` VTCM expansion!)** |

*(Single-buffered `wgt_crot` uses only `4,980 KiB` = `4.86 MiB`, leaving `3.14 MiB` free; on `4.0 MiB` `v79` fallback, streaming `256`-row half-bands fits in `3.3 MiB`.)*

### 5.4 FastRPC Ring/IOCTL Overhead, Watchdog Safety & Thermal/DMA Contention

- **FastRPC IPC Overhead (`56.0 µs` p50 live SM8850 poll QoS):**
  - `K_super = 512` (`4` passes × `40` layers × `2` calls [Pass A + Pass B] = `320` ring dispatches): `320 × 0.056 ms = 17.9 ms` (**`0.13%`** of `13.42 s` `P=2000`!).
  - `K_super = 1024` (`2` passes × `40` layers × `2` calls = `160` ring dispatches): `160 × 0.056 ms = 9.0 ms` (**`0.07%`** of `12.77 s` `P=2000`!).
  - Even better: if Pass A (`K_super / 128` sub-chunks) + Pass B execute inside **ONE** `Q4_OP_LAYER_SUPERBATCH` FastRPC call per layer (`160` calls @ `512` / `80` calls @ `1024`), IPC drops to `9.0 / 4.5 ms` (`< 0.07%`)!
- **Watchdog Safety (`10.0 s` FastRPC PD kill / `1.5 s` ring self-return):**
  - Per-layer wall time on `P=2000`:
    - `K_super = 512`: Pass A = `~71 ms/layer`, Pass B (HMX MoE) = **`~12.6 ms/layer`**, combined = `~84 ms/layer` (**`119×` below** `10.0 s` PD kill!).
    - `K_super = 1024`: Pass A = `~142 ms/layer`, Pass B (HMX MoE) = **`~17.3 ms/layer`**, combined = `~159 ms/layer` (**`63×` below** `10.0 s` PD kill!).
  - Even with cold UFS misses on a first prompt, per-layer time stays `< 300 ms` (`> 33×` watchdog margin).
- **Compute vs DMA Contention & Sustained Thermal Scaling (`44 vs 62.5 vs 70 GB/s`):**
  - `uDMA40` uses `0%` HVX/HMX cycles; at `K_super = 512 / 1024`, DRAM floor even under heavy thermal throttling (`44 GB/s`) is only **`762 ms` / `391 ms`** vs `1,993 ms` / `1,367 ms` HMX ALU (**`2.6×–3.5×` bandwidth headroom** -> `< 1%` sensitivity to LPDDR5X frequency drops, AND `-70.5% / -84.9%` lower LPDDR5X dynamic energy!).

---

## 6. Recommended Wave-13 Implementation Roadmap

1. **Step 13A (`dsp/` ONLY — Zero Host/IPC Change, `+11%` Solo NPU Immediate Win):**
   - Port `moe_hvx_fitq_t2_unpack_crot_s8_v81` (already audited `PASS` in `probe/two_pass_moe_gate/moe_t2_hmx_kernels.S`) plus matching `t2p5` (`2.5 bpw`) and `t3` (`3.0 bpw`) zero-transpose `weight.b` croton unpack kernels (`t4` already shipped in `arm30a_v5a` as `q4_hvx_fitq_t4_unpack_crot_sym_v81`!).
   - Wire hybrid dispatch (`M <= 4 -> HVX k4`, `M >= 5 -> W8A16 Deep-HMX`) inside `dsp/moe_fused.c` using the existing `arm30a_v5a` `W8A16` HMX epilogue/deswizzle pipeline.
   - Verify bit-exact parity (`cos >= 0.9999`) and live SM8850 A/B (`P=2000` Solo NPU `113.7 -> 126.1 tok/s` on `V5-A`, `105.6 -> 116.5 tok/s` on `V4`, `0%` decode regression).
2. **Step 13B (Layer-Major Two-Pass `K_super = 512` default / `1024` opt-in — `+31%–38%` Solo NPU!):**
   - Extend `q4_engine_run_layer_major` (`src/fastrpc_bridge.c:8565`) to allocate shared `dma_buf` `R_all`, `x_moe`, `y_routed`, `router_top8` (`24.0 MiB` @ `K_super=512`, `48.1 MiB` @ `1024`) and run each layer as **Pass A** (`K_super/128` sub-chunks of `HC + GDN/QSA + post-mix + router + shared`) -> **Pass B** (1 pooled `K_super`-token Solo-NPU Routed MoE call with flat CSR `uint16_t` `tok_idx` and `y_slots = NULL`).
   - Disable Vulkan prefill peel automatically when `K_super >= 512` + Expert HMX is active (`gpu=0%`), retiring Adreno 840 prefill thermals while jumping `P=2000` to **`149.1–156.6 tok/s`** (`V5-A`) / **`135.0–140.9 tok/s`** (`V4`), and `P=512` to **`100.2 tok/s`**!
3. **Step 13C (Phase-2 Follow-On — Dense Weight Sharing across `K_super`):**
   - Reuse pinned `512`-row `wgt_crot` bands in VTCM across the `K_super/128` Pass-A sub-chunks (starting with zero-extra-buffer `hc_down/up + shared + router`, then optional `QKVZ_all` for `in_proj_qkv/z + out_proj + q/k/v/o`) to unlock **`168.9–183.0 tok/s`** Solo NPU on `arm30a V5-A`.

---

## 7. Reproducibility & Artifacts (`probe/two_pass_moe_gate/`)

- `analyze_real_routing.py` -> `real_routing_stats.json`: Exact 7-domain × 40L × 256E routing histograms & DRAM sweeps.
- `moe_t2_hmx_kernels.S`: Zero-transpose `FITQ-t2` -> HMX `weight.b` croton unpack + fused `sum_w/l2_w` (`check_asm.py`: `PASS`, `312` pkts, `32 B` frame, `0` spills/calls).
- `bench_moe_m_scaling.c` + `run_gate_sim.sh`: `hexagon-sim --mv81` bit-exact verifier (`0 / 1,048,576`) & `M = 1..64` HVX vs HMX benchmark.
- `project_two_pass_ceiling.py` -> `projection_summary.json`: Exact untruncated Binomial PMF + silicon-calibrated `P=512/2000/4096` end-to-end projections.
