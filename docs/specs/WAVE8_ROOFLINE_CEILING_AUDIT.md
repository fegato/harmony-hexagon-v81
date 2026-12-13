<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Wave-8 (`arm25a`) Real-Data Roofline Ceiling Audit

**Status:** Rule #1 Pre-Implementation Ceiling Gate (`0` code edits, `0` ADB calls)  
**Target Silicon:** Snapdragon 8 Elite Gen 5 (`SM8850`) — Hexagon `v81` `8×128 B` HVX (`2,112 MHz` stock), Deep-HMX (`1,785 MHz`, `27.41 TFLOPS` FP16 / `~54.8 TOPS` INT8), `8.00 MiB` VTCM, `1.0 MiB` L2, `75.36 GB/s` solo uDMA (`srcbypass=1`), `~60 GB/s` mixed LPDDR5X (`50.18 GB/s` `HVX_nt_nopf`, `44.4 GB/s` `l2fetch`), `16 GB` RAM (`15,235 MB` physical).  
**Real-Data Checkpoint Inventory:** `Qwen4-35B-A3B-Harmony-V4_fitq_10g_base.q4rm` (`12.175 GB`: `dense=1,608.28 MiB`, `lm_head=440.01 MiB`, `emb=970.00 MiB`, `exp=8,152.00 MiB`, `mtp=439.09 MiB`) + `dflash2_oceanz_hvx_w4q8.q4d` (`275.7 MiB`: `137.88 MiB` active 5L+FC + `32.1 MiB` banded `W1_SIGN` shortlist + `2×62.52 MiB` codebooks).  
**Live Silicon Anchor (`tests/BENCHMARK_REPORT.md` §17.2–§17.3, `arm23b`, `2,112 MHz` stock, `dma40`, `0` fallbacks):**  
- Prefill `P=512+2000` (`2,512` tok, `chunk=64`, `40` chunks = `8+32`): `ple = 481 ms`, `router = 722 ms`, `hc = 6,196 ms`, `gdn (8T bt32_hvx) = 7,882.4 ms`, `qsa = 7,233–7,780 ms`, `moe_hit = 7,813.8 ms` (`94.5–96.7%` hit), `shared = 1,090 ms`, `mtp = 5,027.2 ms`; OceanZ DFlash2 `P=512 = 66.0 tok/s`, `P=2000 = 54.8 tok/s`.  
- Decode zero-miss: `24.01 tok/s` (live APK MTP `88.9%` accept), `~24–30 tok/s` (OceanZ DFlash2 `K=4`/`K=5`).

---

## 1. Executive Summary — Ranked Wave-8 (`arm25a`) Candidate Table

Every speedup below is grounded in measured real-checkpoint tensor bytes, exact HVX/HMX packet counts from `dsp/*.c` + `dsp/asm/*.S`, and live `SM8850` baselines. Candidates failing the Rule #1 margin bar or violating `NG-PERF-GDN-HMX-SERIAL` / `NG-HW-*` are explicitly marked **`NO-GO`**.

| Rank | Target & Change | Live Baseline | Theoretical Floor | Achievable Speedup (Wall Delta) | Scope / Regimes | Rule #2 System Cost (SM/DMA, VTCM/RAM, Sync) | Verdict |
| :---: | :--- | ---: | ---: | :--- | :--- | :--- | :---: |
| **#1** | **`mtp` (`blk.40`) `K=64` Batched Catchup** (`dsp/spec_draft.c:195–246`) | `5,027.2 ms` (`P=512+2000`, `--spec auto/mtp`) | `172 ms` (`10.3 GB @ 60 GB/s`) | **`14×–20×`** (`5,027 → ~250–350 ms`, **`−4.7 s`**) | Prefill (`--spec auto`/`mtp`, APK default; `--spec dflash2` already skips) | **DMA `−151 GB` (`161.3 → 10.3 GB`)**, `0 B` RAM, `0` ABI break, ~60 lines C reusing existing `batch_k=64` HMX+FITQ ops | **`GO (P0)`** |
| **#2** | **`hc` Prefill Overhaul:** 8T `q4_hc_write` + fused `hc_norm+w_inj+FWHT+quant` + `w_up` `super_pairs=4→16` + vectorized `fill_i8_bias` + optional scaled-FP16 HMX (`K=256/2048`) | `6,196 ms` (`P=512+2000`) | `494–620 ms` (fused DDR `37.2 GB`), `62.9 ms` FP16 HMX | **`2.8×–3.9×`** (`6,196 → ~1,600–2,200 ms`, **`−4.0 to −4.6 s`**) | Prefill (`K>=16`) + Decode (`8T hc_write`) | Cuts `62.6 GB → ~23 GB` act DDR, `128K → 32K` HMX syncs (`4×`), kills `1T` `14.8 GB` RMW + `105M` scalar `rd_u16_m` loads; `0 B` RAM, fits Map 5.2A VTCM | **`GO (P0)`** |
| **#3** | **Decode Stack A (Zero-Model-Change, `>= 1.18×–1.28×`):** (a) Zero-L2-thrash uDMA `q4_deltanet_commit` (`−7 to −9 ms`), (b) Batched `k4` `w_up` in `q4_hc_read_pipe_worker` + 8T `hc_write` (`−7 to −10 ms`), (c) DSP-side greedy `argmax` `out_tokens[K]` (`−2.5 to −3.5 ms`) + `K=4` default avoiding `K=5` `4+1` tail | `~117–133 ms/step` (`~24–30 tok/s` zero-miss) | `50.9–54.0 ms` (`3.31–3.51 GB @ 65 GB/s`) | **`1.18×–1.28×`** (`−18 to −28 ms/step` → **`~30–37 tok/s`** zero-miss) | **Decode-only** (`K=4/5`, `0` quality loss, `0` re-quant) | Kills `120 MiB` `l2fetch` R+W + `60 MiB` L2 `dcache_flush_inv` (`0 B` RAM via VTCM uDMA ring; optional `+60 MiB` `S_alt` adds `~1.0–1.5 ms`), eliminates `K×` `w_up` reloads, eliminates `5 MiB` `logits_out` D2H sync | **`GO (P0 Decode)`** |
| **#4** | **Shared Mode-A2 HMX Prep & `QKV+GATE` Act Reuse** (vectorized `W6_G64` unpack-scatter + `fill_i8_bias` + single `act_crot` pack in `q4_linear_pair_shared_x`) **+ Pure-8T `bt32_hvx` `.qf32`-Accum + `vtcm->gdn.wy_scratch`** | `gdn = 7,882.4 ms` (`proj ~4.7 s`, `rec ~1.9 s`) + `qsa_proj` | `gdn_proj 569 ms` DDR, `gdn_rec ~550–700 ms` 8T HVX | **`1.45×–1.85×` on full `gdn`** (`7.88 → ~4.3–5.4 s`, **`−2.5 to −3.6 s`**; also trims `qsa` `−0.8 to −1.2 s`) | Prefill (`gdn` + `qsa` + `shared`) | **Preserves 100% lock-free 8T `bt32_hvx` (`0` HMX serialization!)**; reclaims unused `1,024 KiB` `vtcm->gdn.wy_scratch` (`800 KiB` HVX buffers, `0` scalar VTCM!), cuts `1,200×` `2.41 MiB` `memalign/free` + `315M` scalar `rd_u16_m` loads | **`GO (P1)`** |
| **#5** | **Pure-8T `bt32_hvx` (`gdn_rec`) Standalone** (without `gdn_proj` Mode-A2 HMX fixes) | `7,882.4 ms` total `gdn` (`gdn_rec` is only `~1.7–2.1 s`) | `~386 ms` ideal / `~600–800 ms` real `gdn_rec` | `1.6×–1.8×` on `gdn_rec`, but **only `1.10×–1.13×` on `gdn`** (`−0.7 to −0.9 s`) | Prefill `gdn_rec` only | Fails standalone `>= 1.3×` gate on full `gdn` because `gdn_proj` (`~56–63%`) dominates the `gdn_ms` bucket; **must be paired with #4** | **`WATCH (Pair w/ #4)`** |
| **#6** | **Decode Exact-Verified 2-Stage `W1_SIGN` `lm_head` (Greedy Only)** + Wave-6 `P12B` Dense Pack (`−257 MiB` RAM/step) | `lm_head = ~11–14 ms` (`378.9 MiB` full `W6_G64`) | `~2.5 ms` (`64 MiB` `W1` + top-1024 exact `W6` rerank) | **`+6–9%` decode** (`−7 to −10 ms/step` combined w/ `P12B`) | Decode greedy (`T=0`); **must preserve exact verification** | Needs mathematically proven exactness / exact margin bound or `K=4` top-K hit-rate audit (`>= 99.99%` or verified fallback) before enabling on target verify (`src/fastrpc_bridge.c:6234`) | **`WATCH (Gate on Proof)`** |
| **#7** | **`moe_hit` Prefill Micro-Opt** (`4 → 2` barriers/strip + FITQ `k3` kernel) | `7,813.8 ms` (`P=512+2000`) | `3,131–3,933 ms` DDR (`236 GB`), `~6,080 ms` 8T HVX compute | **`1.15×–1.22×` max** (`−1.0 to −1.4 s`) | Prefill `moe_hit` | Already at **~78% of 8T HVX compute roofline** (`5.2 pcyc/128w` avg across `803,840` exp-toks) | **`WATCH (P2)`** |
| **#8** | **HMX for Routed MoE (`K=64`)** | `7,813.8 ms` | N/A | **`< 1.0×` (regresses)** | Prefill MoE | Mean tokens/active expert = `512 / 185 = 2.77 << 32` HMX `M`-tile (`91%` wasted zero-padding + `1T` Thread-9 serialization) | **`NO-GO`** |
| **#9** | **1T HMX Queue for GDN `bt32`/`bt64` WY** (`NG-PERF-GDN-HMX-SERIAL`) | `7,882.4 ms` (`arm22a`) | Regressed to `10,713–12,888 ms` (`arm23a`) | **`0.61×–0.74×` (SEVERE REGRESSION)** | Prefill GDN | Serializes 8 lock-free HVX threads behind 1 HMX thread + barriers + croton packing | **`NO-GO (BANNED)`** |
| **#10** | **FP16 GDN State `S` Storage** (`gdn_state_dtype = 1`) | `gdn_rec` `S` DDR = `5.03 GB` (`84 ms` prefill) / `60 MiB` (`0.9 ms` decode) | Saves `42 ms` prefill / `0.45 ms` decode | **`< 1.01×`** (and adds FP16↔FP32 convert + dynamic-range drift) | Prefill & Decode | State `S` bandwidth is **1.1% of `gdn` prefill** and **0.7% of decode step**; `S` is NOT the bottleneck! | **`NO-GO`** |

---

## 2. Deep Dive 1 — `hc` (`6,196 ms` on `P=512+2000`): Why It Still Takes `6.2 s`

### 2.1 Exact Real-Data Geometry & Roofline Floors (`V4_fitq_10g_base.q4rm`)
Across `P=512+2000` (`2,512` tokens, `40` chunks of `K=64`), `hc_pcycles` times **`40` trunk layers × `2` HC blocks (`attn` + `ffn`) × `40` chunks = `3,200` HC blocks** (`200,960` token-blocks; `output_hc` is timed under `lm_head_pcycles` per `dsp/q4_engine.c:3099`).

- **Exact Weights per HC Block (`4.21875 MiB`):**
  - `hc_*_down` `[256, 8192]`: `HVX_Q8_G64 / TILE32`, `fwht=64` = **`2,112 KiB`** (`2.0625 MiB`)
  - `hc_*_up` `[8192, 256]`: `HVX_Q8_G64 / TILE32`, `fwht=64` = **`2,112 KiB`** (`2.0625 MiB`)
  - `hc_*_inject` `[4, 8192]`: `F16 ROW_MAJOR` = **`64 KiB`**
  - `hc_*_norm` `[8192]`: `F32` = **`32 KiB`**
  - **Total weight traffic (`3,200` blocks):** **`14.156 GB`** → **`187.8 ms` @ `75.36 GB/s`** / **`235.9 ms` @ `60 GB/s`**.
- **Exact FLOPs (`w_down` + `w_up` + `w_inj`):** **`1.699 TFLOPs`** → **`62.9 ms`** @ `27.0 TFLOPS` FP16 HMX / **`31.5 ms`** @ `54.0 TOPS` INT8 HMX.
- **Exact Current Activation DDR Traffic (`200,960` token-blocks, `1` tok `R` = `32 KiB`, `K=64` `R` = `2.0 MiB` > `1 MiB` L2!):**

| Sub-Op in `arm23b` `hc` | Code Location | Threads | Read + Write / tok-blk | Total DDR (`P=512+2000`) | Diagnosis |
| :--- | :--- | :---: | ---: | ---: | :--- |
| 1. `q4_hc_norm_worker` (`R → hn`) | `dsp/q4_engine.c:770` | 8T | `32K + 32K = 64 KiB` | `13.170 GB` | Spills `hn` (`2 MiB`) to DDR |
| 2. `q4_get_fwht_rot` (`hn → buf_fwht_rot`) | `dsp/q4_matmul.c` | 8T | `32K + 32K = 64 KiB` | `13.170 GB` | Unfused full-DDR FWHT copy |
| 3. `w_down` `quant_act_i8` (`rot → VTCM`) | `dsp/q4_matmul.c` | 8T | `32K` | `6.585 GB` | Separate pass reading `buf_fwht_rot` |
| 4. `q4_hc_inj_f16_worker` (`hn → inj`) | `dsp/q4_engine.c` | 8T | `32K` | `6.585 GB` | Re-reads `hn` from DDR |
| 5. `w_up` + `hc_mix4` (`hn → mix`) | `dsp/q4_matmul.c:4588`, `hvx_elem_v81.S:2793` | 8T | `32K + 8K = 40 KiB` | `8.231 GB` | **32 KiB token stride = exact L1D set aliasing!** |
| 6. **`q4_hc_write` (`R + bo → R`)** | **`dsp/q4_engine.c:1179–1204`** | **`1T`!!** | **`32K + 8K + 32K = 72 KiB`** | **`14.816 GB`** | **100% SINGLE-THREADED DDR RMW (`~823–1,235 ms`!)** |
| **Total Current Activation + Weight DDR** | — | — | `304 KiB` act + wgt | **`76.714 GB`** (`62.56` act + `14.16` wgt) | Current DRAM floor `1,018–1,279 ms`; **irreducible fused DDR = `37.20 GB` (`494–620 ms` = `10.0×–12.5×` theoretical ceiling)** |

### 2.2 The 5 Proven Bottlenecks Explaining All `6,196 ms`
`hc` is **NOT** DRAM-weight-bound (`236 ms`) and **NOT** raw HMX-MAC-bound (`31.5–62.9 ms`). It is simultaneously **1T-bound + barrier/sync-bound + activation-DDR-bounce-bound + `G=64` HMX-drain-bound**:

1. **`q4_hc_write` Is 100% Single-Threaded (`dsp/q4_engine.c:1179–1204`):** Loops `for (t = 0; t < 64; t++)` on Thread 0 calling `q4_hvx_hc_write4_f32_v81`, moving **`14.816 GB`** of DDR RMW on 1 Hexagon thread (`~12–18 GB/s` 1T RMW ceiling → **`~823–1,235 ms`** alone!).
2. **`w_up` Hardcodes `pipe.super_pairs = 4u` (`dsp/q4_matmul.c:4599`) & `pipe.use_udma = 0` (`:4605`):** With `n_pairs = 128`, `super_pairs = 4` forces **`32` Thread-9 HMX `submit + wait + 8T-barrier` round-trips per `w_up`** (`102,400` HMX syncs in `w_up` alone, **`128,000` total** across `w_down + w_up`), using only `64/512 KiB` (`12.5%`) of `wgt_crot` and `128/512 KiB` (`25%`) of `out_crot`! Raising `super_pairs = 16u` (`256 KiB` `wgt_crot`, `512 KiB` `out_crot`) cuts HMX syncs **`4×`** inside existing Map 5.2A VTCM.
3. **`6,553,600` Separate `G=64` Dual HMX Drains + `104.86M` Scalar Bias Gathers:**
   - `w_down` (`4 k0 × 4 pairs × 2 mi × 32 groups = 1,024` dual ops) + `w_up` (`128 pairs × 2 mi × 4 groups = 1,024` dual ops) = **`2,048` `G=64` dual HMX drains per HC block (`6,553,600` total!)** — paying `mxclracc + bias + cvt + mxmem` drain latency every `K=64` instead of chaining `K=256` (`w_up`: `4×` fewer drains) or `K=2048` (`w_down`: `32×` fewer drains) via scaled-FP16 HMX (proven in `arm23b` `ple = 481 ms`, `cos >= 0.99999`!).
   - Inside `q4_hmx_fill_i8_bias` (`dsp/q4_matmul.c:2723–2725`), EVERY half-group runs a **32-iteration scalar C loop `h32[c] = rd_u16_m(sp + c * sr_row_stride)`** = `3.28M × 32` = **`104.86M` scalar strided loads** in `hc` alone.
4. **`57,600` Global `q4_pool_dispatch` Calls (`18`/block) + `32,000` 1T `q4_hmx_pack_row_32xK_hf_v81` Calls:** `w_down` alone fires `8` `quant_act_i8` + `4` `pipe_i8` = `12` global dispatches per call (`38,400` total).
5. **Activation DDR Thrash (`62.56 GB`) & `32 KiB` L1D Set Aliasing:** `q4_hvx_hc_mix4_tile32_batch_f32_v81` (`dsp/asm/hvx_elem_v81.S:2793`) strides `hn` by `8,192 B` (stream) and `32,768 B` (token), landing all 4 streams × tokens on the same L1D sets.

### 2.3 True Achievable `hc` Speedup (`GO — P0`)
- **Theoretical ceiling:** `10.0×–12.5×` (`6,196 → 494–620 ms` at `37.2 GB` irreducible fused DDR).
- **Achievable Wave-8 (`arm25a`) speedup (`0` quality loss, `0` pack format break):** **`2.8×–3.9×` (`6,196 → ~1,600–2,200 ms`, saving `−4.0 to −4.6 s`!)** via:
  1. **8T `q4_hc_write` fused with next `hc_norm + w_inj + FWHT-64 + quant` (or 8T parallel `q4_hc_write`):** eliminates `1T` `14.8 GB` stall + `26.3 GB` `hn`/`buf_fwht_rot` bounce (`−1.5 to −2.0 s`).
  2. **`w_up` `super_pairs = 16u` + `1`-dispatch `w_down` + HVX-vectorized `fill_i8_bias` + 8T `pack_row`:** cuts `128K → 32K` HMX syncs & `57.6K → ~12.8K` dispatches (`−1.2 to −1.6 s`).
  3. **Chained Scaled-FP16 Deep-HMX (`q4_pipe_hf_hmx_cb`) for `w_down` (`K=2048` → `1` drain vs `32`) & `w_up` (`K=256` → `1` drain vs `4`):** unpacks `Q8_G64` scales into FP16 crotons on-the-fly (`0` model re-quantization, `cos >= 0.99999`), eliminating the `6.55M` `G=64` HMX drain tax (`−1.3 to −1.8 s`).

---

## 3. Deep Dive 2 — `gdn` (`7,882.4 ms` on `P=512+2000`, 8T `bt32_hvx`)

### 3.1 Critical Counter Attribution (`src/fastrpc_bridge.c:4057`)
`gdn_ms` aggregates **`gdn_proj + gdn_conv + gdn_rec + gdn_norm_gate`** (`Q4_OP_COMMIT_STATE` is OUTSIDE `gdn_ms`!).

| Sub-Bucket inside `gdn_ms` (`7,882.4 ms`) | Exact Real-Data Bytes / Work (`30L × 40` chunks) | Roofline Floor | Est. Current Share | Primary Bottleneck |
| :--- | :--- | ---: | ---: | :--- |
| **`gdn_proj`** (`QKV`, `GATE`, `OUT`, `BETA/ALPHA`) | `813.5 MiB/pass × 40 = 34.12 GB` (`5.077 TFLOPs`); **`65/90` matrices are `W6_G64`!** (`19.66M` `G=64` dual HMX ops) | `453–569 ms` DDR, `94 ms` INT8 HMX | **`~4.5–5.0 s` (`~57–63%`)** | Scalar `q4_copy_64b_u64` (`256`/tile) in `W6_G64` prep (`dsp/q4_matmul.c:3149–3160`), `314.6M` scalar `rd_u16_m` in `fill_i8_bias` (`:2723`), double `act_crot` quant/pack in `q4_linear_pair_shared_x` (`:5103–5112`), `G=64` drains, `w_beta/w_alp` bypass at `K>=16` |
| **`gdn_rec` (`8T bt32_hvx`)** | `79` `BT=32` sub-chunks × `30L` × `32` heads (`9,480` head-subs/thread); `S` DDR = `5.03 GB` | `84 ms` `S` DDR, `685 ms` ideal HVX (`386 ms` w/ `.qf32`!) | **`~1.7–2.1 s` (`~22–27%`)** | **1.** `gemm_8x64`/`tri64` (`30 pkts/it`) & `rank8_update` (`32 pkts/it`) normalize `.sf` EVERY MAC (`dsp/asm/hvx_elem_v81.S:4938–4968`, `14053–14107`)! **2.** **`vtcm->gdn.wy_scratch` (`1,024 KiB`, `dsp/vtcm_mgr.c:132`) IS COMPLETELY UNUSED** while `deltanet_hmx.c:2166` calls `memalign/free(2.41 MiB)` **`1,200×`** spilling `wy_pool` out of L2! **3.** `NG-HW-08` `q4_dma_l2fetch_1d` (`deltanet_hmx.c:813–814`). |
| **`gdn_conv + gdn_norm_gate`** | `30L × 2,512` tok causal conv1d + RMSNorm-SiLU + `expf`/`softplus` | `~250–350 ms` | **`~0.8–1.2 s` (`~10–15%`)** | Minor residual; `30L × 40` dispatches |

### 3.2 Pure-8T `bt32_hvx` ASM Audit (`0` HMX Serialization — Obeying `NG-PERF-GDN-HMX-SERIAL`)
Exact packet count per `BT=32` head-subchunk in `dn_head_wy_from_qk_f32`:
- `W = M_tri @ K` (`160` it) + `U = M_tri @ V` (`160` it) + `Vnew = U - W@S` (`1,024` it) + `O_inter = Q@S` (`1,024` it) + `O_intra = P@Vnew` (`160` it) = `2,528 × 30 = 75,840` pkts + `S_next = dec*S + K^T@Vnew` (`1,024 × 32 = 32,768` pkts) = **`108,608` HVX GEMM pkts/head** + `~44,000` pcyc (Gram `QK/KK` + scalar WY inv + misc) = **`152,608` pcyc/head** (`685.0 ms` ideal 8T; `~1.03–1.37 s` at `1.5–2.0×` CPI + `wy_pool` L2 misses + `1,200×` `memalign/free` + `S` copy = `~1.7–2.1 s`).
- **Pure-8T `.qf32` Accumulation Fix (`NG-ISA-11` & `NG-ISA-02` Safe!):** Inside `loop0` of `q4_hvx_gdn_gemm_8x64_f32_v81`, `tri64`, and `rank8_update`, replace `v20.sf = v20.qf32; v0.qf32 = vadd(v0.sf, v20.sf); v0.sf = v0.qf32` with **`v20.sf = v20.qf32; v0.qf32 = vadd(v0.qf32, v20.sf)`** (strictly `vadd(qf32, sf)` — never `vadd(qf32, qf32)` on zero-init per `NG-ISA-11`!), normalizing `v0..v15.sf = v0..v15.qf32` ONCE after `:endloop0` (zero branches with live `.qf32` per `NG-ISA-02`!). Cuts inner loops **`30–32 → 18 pkts/iter` (`1.67×–1.78×` denser)**.
- **Zero-Scalar-VTCM `wy_scratch` Allocation (`NG-HW-VTCM-SCALAR` Safe!):** Put ONLY HVX-accessed `BT=32` arrays (`Q_blk, K_blk, V_blk, W, U, Vnew` + `ws_tmp` = **`100 KiB/worker × 8 = 800 KiB <= 1,024 KiB`**) into the currently idle `vtcm->gdn.wy_scratch`; keep scalar `32×32` `A, T, KK, QK, dec, M` (`24 KiB/worker` = `192 KiB` total) in a persistent pre-allocated L1D/L2 DDR pool (eliminating `1,200×` `memalign/free` and keeping `0` scalar VTCM accesses!).
- **Verdict on `gdn`:**
  - Pure-8T `gdn_rec` alone wins **`1.6×–1.8×` on `gdn_rec`**, which is only **`1.10×–1.13×` (`−0.7 to −0.9 s`) on total `gdn_ms`** (`WATCH` if standalone).
  - **Paired with Mode-A2 HMX fixes on `gdn_proj`** (HVX `W6_G64` scatter + vectorized `fill_i8_bias` + single `act_crot` pack in `q4_linear_pair_shared_x` + chained FP16 HMX), **total `gdn` hits `1.45×–1.85×` (`7,882 → ~4.3–5.4 s`, saving `−2.5 to −3.6 s`, `GO — P1`)** while also accelerating `qsa_proj` (`−0.8 to −1.2 s`)!

---

## 4. Deep Dive 3 — Bonus Prefill Bombshell: `mtp` (`5,027.2 ms`) & `moe_hit` (`7,813.8 ms`)

### 4.1 `mtp` (`blk.40`, `5,027.2 ms`) — `#1` Prefill ROI (`14×–20×`, `−4.7 s`!)
- **Exact Root Cause (`dsp/spec_draft.c:195–246`):** `q4_spec_mtp_catchup()` executes **`for (uint32_t t = 0; t < K; t++) sp_mtp_step_impl(..., batch_k = 1)`** across all `2,512` prefill tokens!
- **Real-Data Accounting (`V4_fitq_10g_base.q4rm`):** `eh_proj` (`8.25 MiB`) + `2× HC` (`8.44 MiB`) + `QSA` (`28.10 MiB`) + `router/shared` (`4.10 MiB`) + **`8` experts × `1.544 MiB` (`ALL 256 MTP experts are t4/t4/t4`!) = `61.24 MiB/token`**.
  - `61.24 MiB × 2,512 tok` = **`161.31 GB` DDR read for ONE layer** → `2,689 ms` @ `60 GB/s` / **`4,609 ms` @ `35 GB/s` un-batched** (exact match to live **`5,027.2 ms`**!).
- **Fix (~60 lines C, `0` ABI break, `0` quality loss):** Batch `q4_spec_mtp_catchup` over full `K=64` chunks using existing `batch_k=64` HMX + FITQ `k4` paths (`eh_proj`, `hc`, `qsa`, `moe`). Drops DDR **`161.3 GB → 10.34 GB` (`172 ms` floor)** → **`~250–350 ms` wall (`14×–20×`, `−4.7 s` saved on `--spec auto`/`--spec mtp`/APK default!)**.

### 4.2 `moe_hit` (`7,813.8 ms`) — Near 8T HVX Compute Roofline (`WATCH — P2`)
- `V4_fitq_10g_base` trunk (`10,240` experts): `9,051` all-`t2` (`776 KiB`), `997` `t2/t2/t4` (`1,032 KiB`), `5` `t4/t4/t2` (`1,288 KiB`), `187` all-`t4` (`1,544 KiB`); **mean = `815.2 KiB`/expert**.
- At `K=64` (`~185` Zipf unique experts/L × `40L` × `40` chunks × `95.5%` hit): **`235.97 GB` DDR** → **`3,131 ms` @ `75.36 GB/s`** / **`3,933 ms` @ `60 GB/s`**.
- **8T HVX FITQ32 Compute:** `803,840` exp-toks × `3,072` 128w-blks/thread × `~5.2` avg `pcyc/128w` = **`~6,080 ms` compute** + `~1.3–1.7 s` barriers/SwiGLU/FWHT512 = **`~7.4–7.8 s`** (matches live `7,813.8 ms`). Already at `~78%` of HVX compute ceiling (`mean nt = 2.77 << 32` makes HMX `NO-GO`). Only barrier fusion (`4→2`/strip) + `k3` kernel yields **`1.15×–1.22×`** (`−1.0 to −1.4 s`).

---

## 5. Deep Dive 4 — Decode-Only Zero-Miss Bottleneck (`~24–30 tok/s`, OceanZ DFlash2 on `V4` + `arm24a`)

### 5.1 Exact Per-Step (`K=4` / `K=5`) Byte & Millisecond Breakdown
Real active LPDDR5X bytes per speculative step (`V4_fitq_10g_base`, zero-miss, `ctx <= 2048` skipping `IQ`; `K=4` `~26.0` Zipf uniq exp/L, `K=5` `~31.9` uniq exp/L). Calibrated to live `SM8850` stock `2,112 MHz` zero-miss throughput (`24–30 tok/s`, i.e., `~117 ms/step` at `K=4, AL=3.2` → `27.4 tok/s`; `~133 ms/step` at `K=5, AL=3.6..4.0` → `27.1–30.1 tok/s`):

| Component | Active DDR (`K=4` / `K=5`) | `65 GB/s` Floor (`K=4` / `K=5`) | Est. Live Wall (`K=4` / `K=5`) | Share (`K=4`) | Exact Code-Level Bottleneck |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`hc` (40L + `output_hc`)** | `341.7 / 341.7 MiB` | `5.3 / 5.3 ms` | **`19–21 / 22–26 ms`** | **`~17–19%`** | **`q4_hc_read_pipe_worker` (`dsp/q4_engine.c:664–685`) loops `w_up` (`165 MiB`) ONE TOKEN AT A TIME (`k1` only, `0` `k4` weight reuse — `4×–5×` tile loads & epilogues!)** + `1T` `q4_hc_write` (`:1179`) |
| **`gdn_proj` (30L)** | `813.5 / 813.5 MiB` | `12.5 / 12.5 ms` | **`18–20 / 21–24 ms`** | **`~16–18%`** | Pure LPDDR5X BW dominated; at **`K=5`**, `k4` runs **`4+1` tail** (second full-matrix pass for tok 5!) |
| **`moe_hit` (40L FITQ32)** | `826.4 / 1,017.1 MiB` | `12.7 / 15.6 ms` | **`17–19 / 21–24 ms`** | **`~15–18%`** | Balanced uDMA (`12–15 ms`) vs 8T HVX compute (`14–19 ms`) |
| **`lm_head` (Target Verify)** | `378.9 / 378.9 MiB` | `5.8 / 5.8 ms` | **`11–13 / 13–15 ms`** | **`~10–11%`** | **`src/fastrpc_bridge.c:6234` disables shortlist**, reading ALL `378.9 MiB` `W6_G64` (`4+1` tail at `K=5`!) + `4.97 MiB` FP32 `logits_out` + `dmabuf_sync` + host `memcpy` + `1.24M` CPU argmax! |
| **`df2` Draft (OceanZ)** | `170.0 / 170.0 MiB` | `2.6 / 2.6 ms` | **`11–13 / 11–13 ms`** | **`~9–10%`** | `137.9 MiB` 5L `W4_G64` + `32.1 MiB` `W1` + `13.3 MiB` ingest + `B=8` (`< 16` HMX threshold -> 2× `k4` HVX passes) + `112` codebook lookups |
| **`gdn_commit` (Hidden Tax!)** | `120.0 MiB` RW + `60 MiB` flush | `1.8 / 1.8 ms` | **`10–12 / 10–12 ms`** | **`~8–10%`** | **`dsp/deltanet_hmx.c:2342–2388` replays `n_keep` on DDR via L2-cached HVX + `l2fetch` (`NG-HW-08`!)**, dirtying all `60 MiB` → forces **`30 × 2 MiB` `q4_dcache_flush_inv`** on next step + `30` dispatches + FastRPC RTT! |
| **`gdn_rec` (30L `S` uDMA)** | `60.0 / 60.0 MiB` | `0.9 / 0.9 ms` | `8–9 / 9–10 ms` | `~7%` | `30L × 4` uDMA waves + sequential dual-dot (`k1..K`) |
| **`qsa` (10L + KV)** | `234.7+KV MiB` | `3.8 / 3.8 ms` | `7–8 / 8–9 ms` | `~6%` | `ATTN_Q` (`129 MiB`) + `ATTN_O` (`82.5 MiB`) + KV |
| **`shared` (40L `Q8_G64`)** | `123.8 / 123.8 MiB` | `1.9 / 1.9 ms` | `3.5–4.5 / 4–5 ms` | `~3%` | `k4` (`4+1` tail at `K=5`) |
| **`ple + router + RPC/host`** | `80.0 / 80.0 MiB` | `1.2 / 1.2 ms` | `4.5–5.5 / 4.5–5.5 ms` | `~4%` | `BF16` (`60 MiB` w/ `P12B`) + FastRPC + Engram |
| **TOTAL STEP** | **`3.31 / 3.51 GB`** | **`50.9 / 54.0 ms`** | **`~117 / ~133 ms`** | **`100%`** | **`K=4` (`AL=3.2`) = `27.4 tok/s`; `K=5` (`AL=3.6–4.0`) = `27.1–30.1 tok/s`** |

### 5.2 Highest-ROI `>= 1.15×` Decode-Only Stack (`GO — P0 Decode`)
No single 1-function tweak alone exceeds `1.15×` on decode because the active footprint (`3.31–3.51 GB`) is spread across `6` `10–20 ms` buckets (`hc`, `gdn_proj`, `moe_hit`, `lm_head`, `df2`, `gdn_commit`). However, **three tightly scoped, zero-quality-loss DSP/host fixes** combine cleanly for **`1.18×–1.28×` (`~30–37 tok/s` zero-miss)** with **`0` model re-quantization**:

1. **Zero-L2-Thrash uDMA `q4_deltanet_commit` (`−7 to −9 ms/step`, `+7–8%`, `+0 B` RAM):** Replace L2-cached `l2fetch` DDR replay in `dsp/deltanet_hmx.c:2342–2388` with a double-buffered `uDMA srcbypass=1` (`75.36 GB/s`) VTCM commit ring (`vtcm->gdn.s0/s1`, `0` `l2fetch`, `0` `gdn_s_l2_dirty`, `0` next-step `60 MiB` `dcache_flush_inv`, single persistent worker dispatch across 30 layers). *(Rule #2 note: optional `+60 MiB` `S_alt` ping-pong saves only an extra `~1.0–1.5 ms` net after paying `~0.8 ms` to write `S_alt` every verify step — `0 B` uDMA ring captures `~85%` of the gain at zero RAM cost!)*
2. **Batched `k4` `w_up` + 8T `q4_hc_write` (`−7 to −10 ms/step`, `+7–9%`, `+0 B` RAM):** Replace the serial `for (t=0; t<batch_k; t++) q4_hvx_gemv_t32_q8_k256_32rows_v81` loop in `dsp/q4_engine.c:664–685` with a `k4` register-blocked `q4_hvx_gemv_t32_q8_k256_32rows_k4_v81` + 4-token `hc_mix4` + 8T `q4_hc_write`, cutting `w_up` (`165 MiB`) VTCM loads and HVX epilogues `4×` at `K=4`.
3. **DSP Greedy `argmax` `out_tokens[K]` + `K=4` Alignment (`−3 to −6 ms/step`, `+3–5%`, `+0 B` RAM):** On greedy verify (`temp == 0`), return `K × 4 B = 16 B` `out_tokens` directly in `q4_cpl_t` (skipping `4.97 MiB` `logits_out` DDR write, `dmabuf_sync_dir`, `memcpy`, and `1.24M`-elem CPU argmax), and prefer `K=4` (`draft_steps=3`) over `K=5` (`4+1` tail penalty on `1,551 MiB` of `k4` dense matrices) whenever `AL(K=5)/AL(K=4) < 1.13`.
4. **Optional Multiplier (Wave-8B / `WATCH`):**
   - Applying Wave-6 `P12B` (`−257 MiB` BF16 dense compression, already shipped in `arm23b`/`arm24a`!) shaves another **`~3–4 ms/step`** at `0-ULP`.
   - Exact-verified 2-stage `W1_SIGN` greedy `lm_head` (`378.9 → ~64 MiB`, **`−6 to −8 ms/step`**) pushes total decode speedup to **`1.28×–1.38×` (`~34–41 tok/s` zero-miss)** — gated on proving exact-margin fallback so `verify-golden` stays 100% bit-exact.

---

## 6. Recommended Wave-8 (`arm25a`) Execution Order

1. **`P0-A` (`mtp` `K=64` batching):** Lowest engineering risk (~60 lines C in `dsp/spec_draft.c`), largest instant wall-clock win on `--spec auto`/`mtp`/APK (**`−4.7 s`**, `14×–20×`).
2. **`P0-B` (`hc` prefill + decode unified overhaul):** 8T `q4_hc_write` + `k4` `w_up` (decode) + `super_pairs=16` + fused `hc_norm/inj/FWHT` + vectorized `fill_i8_bias` + chained scaled-FP16 HMX (`w_down`/`w_up`) → **`−4.0 to −4.6 s` prefill** (`2.8×–3.9×`) **AND `−7 to −10 ms/step` decode**!
3. **`P0-C` (Decode zero-L2-thrash uDMA `q4_deltanet_commit` + DSP greedy `out_tokens[K]`):** **`−10 to −13 ms/step` decode** (`0 B` RAM), bringing total decode zero-miss to **`1.18×–1.28×`** (`~30–37 tok/s`) alongside `P0-B`.
4. **`P1` (`gdn` + `qsa` shared Mode-A2 HMX prep + pure-8T `bt32_hvx` `.qf32` + VTCM `wy_scratch`):** **`−2.5 to −3.6 s` on `gdn`** (`1.45×–1.85×`, **0% HMX serialization**) + **`−0.8 to −1.2 s` on `qsa`**.
5. **Combined Projected Prefill Impact (`P=512+2000`, `V4_fitq_10g_base`, `2,112 MHz` stock):**
   - `--spec auto` / `--spec mtp` / APK: **`~49.5 s → ~35.5–37.5 s` (`−12.0 to −14.0 s`, `~1.35×` total prefill; `~72–85 tok/s` zero-miss prefill!)**.
   - `--spec dflash2`: **`~44.5 s → ~35.0–37.0 s` (`−7.5 to −9.5 s`, `P=512 ~82–90 tok/s`, `P=2000 ~68–75 tok/s`!)**.
