# Harmony Roadmap — Engineering Master Plan & Research Continuation

> **Single Source of Truth:** [`README.md`](README.md) · **3-Pillar Ecosystem:** **Engine:** [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81) (`7e95f09`, `v0.4.0-arm24a` live; Wave-8 `arm25a` live-verified) · **Android App:** [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) (`bdaf59c`, `v0.1.0` live) · **Model Hub:** [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81)  
> **Agent & Contributor Rules:** [`AGENTS.md`](AGENTS.md) · **Live Checkpoint (`2026-12-13`):** [`HANDOFF.md`](HANDOFF.md) · **Wave-8 Audit:** [`docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md`](docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md) · **Workflow & Licensing:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · **HF Release Policy:** [`docs/HUGGINGFACE_POLICY.md`](docs/HUGGINGFACE_POLICY.md) · **Errata:** [`BUGS_AND_SILICON_ERRATA.md`](BUGS_AND_SILICON_ERRATA.md) · **Rejected Ideas:** [`docs/NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md) · **Wave-3+ Spec:** [`docs/specs/ARM20_BEYOND_DDR_SPEC.md`](docs/specs/ARM20_BEYOND_DDR_SPEC.md)  
> **Honesty Rule:** Every *measured* number below is tagged as live `SM8850` silicon, live Android 16 `untrusted_app` APK, offline `hexagon-sim` (1T simulator), or `A100` / Blackwell `G4` eval. Every forward speed/latency figure is an **engineering target or roofline hypothesis**, never a claimed benchmark.

---

## 1. End-to-End Progression

```mermaid
flowchart LR
    V1["v1 / v2 TILE32\n40-bit dma40, 0-RAM Engram\nKLD 0.065 (W4_max_v2)\nDONE"]
    V3["v3 / v3.5 FNT-i8 + Vision\narm12-arm19b, q4-npu v36-v42\n20.3 zm, 421ms ADPF ViT\nDONE"]
    PA["Phase A: Harmony v4 FITQ 1.0\nV4 4-code 0.11002 Macro KL + G4 AlphaCentauri\nWave-7 arm24a v81/v79 0-fallback SIM PASS\nDONE (SIM) / LIVE BENCH"]
    PB["Phase B: Deep-HMX & Prefill\narm23b ple 34.4x / router 4.3x / hc -26%\n66.0 r (P=512) / 54.8 r (P=2000)\nLIVE / EXPANDING"]
    PC["Phase C: Bare-Metal Wave-8 arm25a\nLive SM8850: 1.28x MTP, 1.60x GDN\n2.31x MTP catchup, 1.48x HMX, +19.6% DF2\nDONE (W8 LIVE)"]
    PD["Phase D: Beyond-DDR Spec\nOceanZ DFlash2 + MTP (56.8 r / 24.0 zm APK)\n195 HW loops 0 spills, 0 IDL changes\nLIVE / TUNING"]
    PE["Phase E: Decoupled 3-Pillar Releases\nv0.4.0-arm24a + harmony-android v0.1.0 LIVE\nQ4/I8 Engram 0.0151/0.0104 KL, 705/705 tests\nDONE (W8) / P1"]
    PF["Phase F: Vision & HTTP API\n421ms ADPF ViT, OpenAI API controls\nUI presets & tool loop\nIN PROGRESS P1"]
    PG["Phase G: Release & Multi-SoC\nHF bundle (held), v79 SM8750 silicon,\nOC sweep (held)\nHELD / P2"]

    V1 --> V3 --> PA --> PB --> PD --> PG
    PA --> PC --> PD
    PA --> PE --> PG
    PB --> PF --> PG
```

---

## 2. Bridge From Completed Repository Work (`main`)

| Generation / Milestone | Key Files Already in Repo | Verified Outcome | Status |
| :--- | :--- | :--- | :---: |
| **Foundation & Hardware Gate** | `probe/`, `include/q4_format.h`, `include/q4_ipc.h`, `BUGS_AND_SILICON_ERRATA.md` | Verified `SM8850` Hexagon v81 (`8.00 MiB` VTCM, `27.41 TFLOPS` FP16 `:deep` HMX, `75.36 GB/s` solo `uDMA`, `62.46 GB/s` 40-bit `dma40`, `3.55 GB/s` UFS 4.1 `O_DIRECT`, `NG-ISA-11`, `NG-HW-VTCM-SCALAR`) | **DONE** |
| **Zero-RAM 20.48B Engram + Core Engine** | `src/engram_ufs.c`, `dsp/q4_engine.c`, `dsp/deltanet_hmx.c`, `dsp/qsa_attn.c`, `src/kv_spill.c`, `src/http_server.c`, `web/index.html` | Full 40L `Qwen4-35B-A3B` (`30` GDN FP32 `S` + `10` QSA `K8V4_G64` + `4`-stream HC) + `40.96 GB` exact BF16 Engram at `0 MiB` RAM (`O_DIRECT` self-test) + embedded `127.0.0.1:8080` SSE server + `GET /health` | **DONE** |
| **Harmony v1 / v2 / v3 / v3.5 (`TILE32` + `FNT-i8`)** | `hw_quant/v3/`, `dsp/asm/hvx_dequant_iq.S`, `dsp/asm/hvx_elem_v81.S`, `dsp/moe_fused.c` | `V3_max_17g` `KLD = 0.05445` (**PASS**), `V3_iq_13g` `KLD = 0.11105` (**PASS**), `V3_bal_11g` `0.17727`. Wave 1+2 (`arm19b` + `v42`, `30` PRs): `20.3` zero-miss (`9.61 tok/s/GHz`), ADPF 27L ViT **`3,796.3 → 421.0 ms` (`9.02×`)**, `q4_fastpush.py` `25.44 MB/s` (`4.17×`), `q4_bench_norm.py` (`15.1% → 2.5%` variance) | **DONE** |
| **Wave 6 Pure-Engine + Deep-HMX + 16 KB JNI + `v79` Beta + Decoupled Android App (`arm23b` + `v50`)** | `dsp/build/arm23b_p12_loop_{v81,v79}.so`, `src/engram_neon.S`, `src/harmony_jni.c`, `src/harmony_jni.map`, `src/http_server.c`, `scripts/termux_*.sh`, [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) (`8599b13`) | **Live `SM8850` (`2,112 MHz`, `V4_fitq_10g_base`, OceanZ DFlash2):** `ple` **`16,541 → 481 ms` (`34.4×`)**, `router` **`3,078 → 722 ms` (`4.3×`)**, `hc` **`8,376 → 6,196 ms` (`−26.0%`)**, `moe_hit` **`1.92×`**, `mtp` **`2.32×`**, `UFS` **`3.5×` less** (`0` `rc=-8`), prefill **`P=512` `66.0 tok/s` / `P=2000` `54.8 tok/s`**. **Live Android 16 `untrusted_app` APK:** **`OK 2/2` (`11.6 s`)**, `read 29.58`, **`zero_miss 24.01 tok/s` (`11.37 tok/s/GHz`)**, `88.9%` MTP, `90.15%` warm hit, `mem_total 15,235 MB` isolated from `12,288 MB` OEM swap. **NEON `Q4_LLOYD` Engram:** `67` insns, `0` inner `fmul`, `0-ULP`, `906,876` rows in `64 MiB` (`1.865×` vs `I8`). **Play JNI + Sprint B HTTP (`v50`):** 16 KB `Align 0x4000`, 5 public NDK `NEEDED`, `705/705` unit tests PASS. **`v79` Beta:** `hexagon-sim --mv79` `fails=0`, `0`-byte `v81` impact. | **DONE** |
| **Wave 7 4-Code FITQ (`v0.4.0-arm24a` Published) + Real-Data A100 Engram Ceiling** | `dsp/build/arm24a_fitq4code_{v81,v79}.so`, `dsp/asm/hvx_fitq_v81.S`, `hw_quant/v4/*`, `tools/build_hf_release_bundle.py`, `docs/hf_release/` | Published `v0.4.0-arm24a` (`7e95f09`) + `midhatn/harmony-android` `v0.1.0` (`bdaf59c`, live zero-SDK fetch PASS). `arm24a_fitq4code_{v81,v79}.so` (`0` scalar fallbacks across `{t2, t2p5, t3, t4}`, `192` HW loops / `0` spills / `0 DT_NEEDED`, `hexagon-sim --mv81` & `--mv79` `fails=0`). `A100` 4-Code Champion (`0.11002` Macro KL, `89.81%` Top-1) + `G4` AlphaCentauri (`−6.06% val_fwd`, `−6.78% val_rev`, `−21.6% hc_flips`) + `A100` `16×2048` Engram Ceiling (`I8` `0.0104` KL / `96.02%` Top-1; `Q4` `0.0151` KL / `95.49%` Top-1). | **DONE** |
| **Wave 8 Bare-Metal Prefill & Decode Overhaul (`arm25a_wave8_{v81,v79}.so`)** | `docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md`, `dsp/build/arm25a_wave8_{v81,v79}.so`, `dsp/spec_draft.c`, `dsp/q4_engine.c`, `dsp/q4_matmul.c`, `dsp/deltanet_hmx.c`, `dsp/asm/*.S` | **LIVE `SM8850` Paired A/B Verified (`2,112 MHz` stock, `q4-npu-v52`, `V4_fitq_10g_base` + `engram_page4k_i8.q4e2`, `0` fallbacks, exact greedy & spec parity):** `--spec mtp` `dsp_prof total` **`71,116.1 → 55,594.7 ms` (`1.28×`, `−15.52 s`)**, `gdn` **`1.60×` (`−5.99 s`)**, `mtp` **`2.31×` (`−4.39 s`)**, `hmx` **`1.48×` (`−3.52 s`)**, `hc` **`1.16×` (`−1.20 s`)**, `P=512` prefill **`41.81 → 56.84 tok/s` (`+36.0%`)**, `P=2000` **`42.16 → 53.99 tok/s` (`+28.1%`)**, zm decode **`+14.2% / +16.7%`** (wall **`+29.2%`**); `--spec dflash2` `total` **`1.09×` (`−5.62 s`)**, `gdn` **`1.36×`**, `hmx` **`1.37×`**, `P=2000` **`+14.4%`**, `38-tok` zm **`14.3 → 17.1 tok/s` (`+19.6%`)**. `195` HW loops / `0` spills / `0 DT_NEEDED`, `hexagon-sim --mv81` & `--mv79` `fails=0`. | **DONE (LIVE)** |

---

## 3. Roofline Physics — Why the Phases Follow This Exact Order

On a retail 16 GB `SM8850` phone (`~11.0–15.2 GiB` usable physical RAM excluding OEM virtual swap, `62.5–75.4 GB/s` Hexagon `uDMA`, `8×128B` HVX @ `2.112 GHz`, `1×` HMX @ `1.785 GHz` [`27.41 TFLOPS` FP16 / `~55 TOPS` INT8], `3.55 GB/s` UFS 4.1):

1. **Why `FITQ 1.0` (`V4_fitq_10g`) shifted the game:**
   - Cuts routed MoE decode from `4` `vmpyi.h` (`FNT-i8`) to `2` MPY ops (`vmpyieo` + `vmpyieacc`) + `vrmpy`, fitting the full 40-layer trunk into **`10.28–10.54 GiB`** (cutting UFS misses by `3.5×` on `P=512+2000`, pushing `moe_hit` `1.92×` faster and `mtp` `2.32×` faster, and reaching **`24.01 tok/s` zero-miss / `11.37 tok/s/GHz`** live inside an unrooted Android 16 `untrusted_app` APK).
2. **Why `arm23b` Deep-HMX + 32-ch tiled mHC unlocked `66.0 tok/s` prefill:**
   - Moving `ple` onto Thread-9 scaled-FP16 Deep-HMX (`34.4×` faster: `16,541 → 481 ms`), accelerating `router` (`4.3×`), tiling `hc` in L1D/VTCM (`−26.0%`, `−320 MiB` DRAM/64-tok chunk), and keeping GDN lock-free 8T `bt32_hvx` (avoiding `NG-PERF-GDN-HMX-SERIAL`) drove stock-clock `2,112 MHz` prefill to **`66.0 tok/s` (`P=512`)** and **`54.8 tok/s` (`P=2000`)**.
3. **Why Wave-7 4-code `{t2, t2p5, t3, t4}` + `AlphaCentauri` is next:**
   - Adding intermediate `t2p5` (`kS=10`) and `t3` (`kS=12`) widths lowers Macro KL to **`0.11002`** (Top-1 `89.81%`, `Code 94.3%`, `Parallel Tools 97.8%`) within `10.28 GiB` (`p12`), and `G4` `AlphaCentauri` distillation cuts KL another **`−6.06%` `val_fwd` / `−6.78%` `val_rev`** (`−21.6%` `hc_flips`) at **`+0 B` RAM**.
4. **Beyond-DDR Speculative Decoding + Full INT8 Deep-HMX:**
   - Combining resident `FITQ` `blk.40` MTP (`88.9%` live accept), OceanZ `DFlash2`, and `O(1)` `SAM` suffix matching with tiled INT8 Deep-HMX prefill & ViT (`< 150 ms`) pushes sustained throughput past raw `K=1` LPDDR5X limits without sacrificing lossless greedy equivalence.

---

## 4. Detailed Roadmap by Phase

### Phase A — Harmony v4 (`FITQ 1.0`, 4-Code `{t2, t2p5, t3, t4}` + `AlphaCentauri`) ★ *Active Priority*

| ID | Item | Status | Builds On | Technical Plan & Acceptance Gate | Source / Hardware |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A1** | **Live `SM8850` `FITQ 1.0` (`arm19b → arm23b`) bring-up & `moe_fused` DMA fix** | `DONE (arm23b)` | `dsp/q4_fitq_ops.c`, `dsp/asm/hvx_fitq_v81.S`, `dsp/moe_fused.c` | Verified `V4_fitq_10g_base` live on `SM8850`: fixed `dma40 rc=-8` + silent 2× hit execution + `ref_count` underflow (`moe_hit 1.92×`, `mtp 2.32×`, `UFS 3.5×` less), `0` scalar fallbacks, live Android 16 APK `24.01 zm` (`11.37 tok/s/GHz`). | `SM8850` live silicon |
| **A2** | **4-Code `{t2, t2p5, t3, t4}` Champion + `G4` `AlphaCentauri` Distillation** | `EVAL VERIFIED` | `hw_quant/v4/*` | Verified 4-code `{t2: 16,141, t2p5: 3,476, t3: 840, t4: 637}` (`10.54 GiB` → `10.28 GiB` w/ `p12`): **Macro KL `0.11002`**, **Pooled KL `0.14998`**, **Top-1 `89.81%`** (`Code 94.3%`, `Agentic 94.4%`, `Parallel Tools 97.8%`). `G4` `AlphaCentauri` distillation (`+0 B` RAM): **`−6.06%` `val_fwd`**, **`−6.78%` `val_rev`**, **`−21.6%` `hc_flips`**. | `A100` + Blackwell `G4` |
| **A3** | **Wave-7 `arm24a` `t2p5` / `t3` HVX ASM (`v81` + `v79`) & Live Benchmark** | `SIM PASS / LIVE BENCH P0` | `dsp/build/arm24a_fitq4code_{v81,v79}.so`, `dsp/asm/hvx_fitq_v81.S` | **ASM & Offline Sim DONE:** `arm24a_fitq4code_{v81,v79}.so` (`0` fallbacks across `{t2, t2p5, t3, t4}`, `192` HW loops / `0` spills / `0 DT_NEEDED`, `t2p5`/`t3` `10.94 pcyc/128w` `k1`, `3.90` `k4` [`1.55×` vs `t4`], `hexagon-sim --mv81` & `--mv79` `fails=0`). **Next:** splice final 4-code `AlphaCentauri` `.q4rm` and run stock-clock `2,112 MHz` live `SM8850` A/B matrix. | Docker PASS · `SM8850` next |
| **A4** | **Wave 1–6 Trunk & `FITQ` HVX/HMX ASM (`arm18 → arm23b`)** | `DONE` | `dsp/asm/*.S`, `dsp/*.c` | Shipped 100% MPY-saturated `FITQ t2/t4`, `HVX_P12_BF16`, Thread-9 scaled-FP16 Deep-HMX `ple` (`34.4×`), fast `router` (`4.3×`), 32-ch L1D/VTCM-tiled mHC (`−26.0%`), `v79` beta (`fails=0`), `0 DT_NEEDED`, `0` spills across `538` funcs / `182` HW loops. | Docker + `SM8850` |

---

### Phase B — Hexagon v81 Deep-HMX (`~55 TOPS` INT8), Prefill & Ultra-Fast ViT

| ID | Item | Status | Builds On | Technical Plan & Acceptance Gate | Source / Hardware |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B1** | **Dedicated Thread-9 Deep-HMX `ple` (`BF16` & `HVX_P12_BF16`)** | `DONE (arm23b)` | `dsp/q4_dsp_main.c`, `dsp/asm/hmx_gemm_v81.S` | Shipped Thread-9 scaled-FP16 Deep-HMX `ple` cutting live `SM8850` `ple` **`16,541 → 481 ms` (`34.4×`)** (`cos = 1.0000000 / 0.9999999`), driving prefill to **`66.0 tok/s` (`P=512`)** / **`54.8 tok/s` (`P=2000`)** with `PURE_HMX_AUDIT_6_OF_6 = PASS`. | `SM8850` live silicon |
| **B2** | **INT8 Deep-HMX tiled `FITQ` / `FNT-i8` prompt prefill & `W8A8` shift** | `SPEC READY — P0` | `B1`, `docs/specs/ARM20_BEYOND_DDR_SPEC.md` §5, `dsp/moe_fused.c` | Fuse `v_sum_w`/`v_l1_w` into HVX→VTCM tile unpack for Mode A2 expert-major tiled INT8 Deep-HMX prefill (`< 4 KiB` stack, FP32 `O`). Target: **`100–250+ tok/s` prefill** on `pp128–pp512` at stock clocks (`cos >= 0.999` vs HVX). | Docker + `SM8850` |
| **B3** | **27L `Q8_0` Vision Tower: Oryon `i8mm` + ADPF (`DONE: 421 ms`) → INT8 Deep-HMX (`< 150 ms`)** | `CPU DONE / HMX SPEC READY` | `src/vision_enc.c`, `docs/specs/ARM20_BEYOND_DDR_SPEC.md` §5 | ARMv8.4 `smmla` + condvar `vis_pool_t` + 4× query-tiled NEON attention + Android 16 ADPF cut cold-start `golden_224.png` **`3,796.3 → 421.0 ms` (`9.02×`)**. Next: offload 4 GEMMs/block onto INT8 Deep-HMX targeting **`45–80 ms` @ 224 / `97–145 ms` @ 384** (`0 B` text-only RAM). | Docker + `SM8850` |
| **B4** | **8T Lock-Free GDN Prefill & Decode Commit (`arm25a`, respecting `NG-PERF-GDN-HMX-SERIAL`)** | `DONE (arm25a LIVE)` | `dsp/deltanet_hmx.c`, `dsp/q4_matmul.c`, `dsp/asm/*.S`, `docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md` | Shipped `.qf32` `bt32_hvx` (`gemm8x128 1.34×`, `rank8x128 1.79×`), vectorized `W6`/`W4` scatter (`7.00×`/`9.86×`), shared `act_crot`, Split VTCM `wy_scratch` (`0` scalar VTCM), and zero-L2-thrash `uDMA srcbypass=1` 3-slot VTCM `q4_deltanet_commit` — cutting live `SM8850` `gdn` **`15,947.7 → 9,962.2 ms` (`1.60×`, `−5.99 s`)** (`1.36×` on DF2) with `0` 1T HMX serialization and exact FP32 state `S`. | Live `SM8850` PASS |

---

### Phase C — Bare-Metal HVX/NEON Micro-Kernels, Lockstep `K=2/4` & Pipeline Fusion

| ID | Item | Status | Builds On | Technical Plan & Acceptance Gate | Source / Hardware |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **C1** | **Bare-metal AArch64 NEON `Q4_LLOYD` Engram (`src/engram_neon.S`)** | `DONE (v50)` | `src/engram_neon.S`, `src/engram_ufs.c`, `hw_quant/engram/` | Shipped `q4_engram_q4_lloyd_row_to_fp32_neon`: `67` insns, `4` pre-scale `fmul`, `0` inner `fmul`, `8` 4-reg `tbl`, `0` spills, `0-ULP` bit-exact (non-FTZ subnormal FP16), **`906,876` cached Q4 rows in `64 MiB` (`1.865×` vs `I8`)**. | `SM8850` + Host tests |
| **C2** | **Dedicated `K = 2` & `K = 4` lockstep trunk & `FITQ` kernels** | `PLANNED — P0` | `dsp/asm/hvx_fitq_v81.S`, `dsp/q4_matmul.c` | Extend lockstep `k2/k4` across remaining non-MoE trunk projections (`TILE32` dense, `HC`, `GDN`, `shared`, `router`) so `mtp d=1/3` verifies inside a single weight-load pass (`cos >= 0.99999`). | Docker + `SM8850` |
| **C3** | **Online `RMSNorm + FWHT-64/512 + int8 quant` & `SwiGLU` fusion** | `PLANNED — P1` | `dsp/q4_fitq_ops.c`, `dsp/asm/hvx_elem_v81.S` | Eliminate intermediate DDR bounce between `RMSNorm`, `FWHT`, `SwiGLU`, and `int8` activation quantization (`cos >= 0.99999`, `NG-ISA-11` safe). | Docker + `SM8850` |
| **C4** | **Dummy-push pointer-recycling `dma-pipeline` & `-Wl,-Bsymbolic`** | `PLANNED — P1` | `dsp/dma_engine.c`, `dsp/build_dsp.sh` | Recycle VTCM ping-pong pointers via hardware User-DMA FIFO pop, guard `dmpoll()` loops against LLVM 21 vectorization, and eliminate intra-`.so` PLT indirection while keeping `0 DT_NEEDED`. | Docker + `SM8850` |

---

### Phase D — Beyond-DDR Speculative Decoding

| ID | Item | Status | Builds On | Technical Plan & Acceptance Gate | Source / Hardware |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **D1** | **100%-RAM `FITQ` `blk.40` MTP (`88.9%` live accept) + OceanZ `DFlash2` + `HybridSpec`** | `LIVE / TUNING — P0` | `src/spec_decode.c`, `dsp/spec_draft.c`, `tools/pack_dflash2_hvx.py` | Verified live Android 16 APK `88.9%` MTP accept (`24.01` zm) and OceanZ DFlash2 `66.0 / 54.8 tok/s` prefill on `V4_fitq_10g_base`. Next: tune `HybridSpec` depth `m ∈ {1..7}` and accelerate DFlash2 5-layer GQA with INT8 Deep-HMX (`100%` lossless greedy identity). | `SM8850` |
| **D2** | **Chained `SAM` suffix lookup → `MTP` / `DFlash2` tuning** | `PLANNED — P1` | `src/spec_decode.c` | Benchmark and tune lossless `O(1)` suffix-automaton cascade across multi-turn code editing, refactoring, RAG, and JSON (`AL = 4–10+` on repetitive spans). | `SM8850` |
| **D3** | **MoE unique-expert-budgeted tree verification & Apache-2.0 drafters** | `RESEARCH / TEST-CEILING-FIRST` | `src/spec_decode.c`, `dsp/moe_fused.c` | Measure real unique-expert union size (`E=256, top-8`) at `K=2..12` on real prompts before implementing budgeted tree verification (strictly OSI-only drafters; exclude non-OSI `EAGLE-4`). | Real traces + `SM8850` |

---

### Phase E — 3-Pillar Decoupling, Host Runtime, Memory & Long-Context (`32K–1M`)

| ID | Item | Status | Builds On | Technical Plan & Acceptance Gate | Source / Hardware |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **E1** | **Decouple & publish standalone Android app ([`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) `v0.1.0`) & engine `v0.4.0-arm24a`** | `DONE (PUBLISHED)` | `src/harmony_jni.c`, `src/harmony_jni.map`, `stage_github_release.py` | Published pure-engine [`v0.4.0-arm24a`](https://github.com/midhatn/harmony-hexagon-v81/releases/tag/v0.4.0-arm24a) (`7e95f09`) and standalone [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) [`v0.1.0`](https://github.com/midhatn/harmony-android/releases/tag/v0.1.0) (`bdaf59c`, live zero-SDK GitHub Release fetch PASS, `25/25` dual-flavor tests, 16 KB `zipalign -c -P 16 4` PASS across APKs + Play `.aab`). Pure-engine repo excludes `android/`. | Published Releases |
| **E2** | **OpenAI `/v1/chat/completions` & CLI controls (`thinking_budget`, `enable_thinking`, `loop_guard`, `vision_max_pixels`)** | `DONE (705/705)` | `src/http_server.c`, `src/test_host_unit.c` | Wired top-level + `chat_template_kwargs` `thinking_budget` (`[0..32768]`), `enable_thinking`, `loop_guard` (`[0..64]`), and `vision_max_pixels` / `vision_max_tokens` (`[65536..1048576]`) with `705/705` host unit tests PASS. | Linux / Android |
| **E3** | **Multi-turn dual recurrent prefix checkpoints, `--lazy-preload`, & `32K–1M` QSA lightning indexer** | `PLANNED — P1` | `src/prefix_cache.c`, `src/expert_cache.c`, `dsp/qsa_attn.c`, `src/kv_spill.c` | Dual `.q4pc` checkpoints (system + latest turn, `rollback_max_abs_diff = 0`), `--lazy-preload` fast startup, `32×64` tiled QSA lightning indexer with 0-key sink clamp, and real long-context ceiling test comparing `Q4_0` KV vs `K8V4_G64`. | Linux + `SM8850` |

---

### Phase F — Vision Residency & Embedded `:8080` UX

| ID | Item | Status | Builds On | Technical Plan & Acceptance Gate | Source / Hardware |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **F1** | **Block-streamed `~61 MiB` ping-pong 27L ViT staging buffer** | `PLANNED — P1` | `src/vision_enc.c` | Replace whole-file `mmap` paging of `qwen4_vision_q8.q4v` (`458 MB`) with a bounded `~61 MiB` double buffer so multimodal turns never pressure OS page cache or evict warm `dma40` experts. | Linux + `SM8850` |
| **F2** | **Embedded `127.0.0.1:8080` Web UI & `POST /prepare` / `POST /release`** | `PLANNED — P1` | `web/index.html`, `src/http_server.c` | Photo token-budget preset selector (`64t / 128t / 192t / 256t`), explicit engine lifecycle endpoints, and incremental `<tool_call>` continuation inside live KV cache (zero-CDN offline HTML). | Linux |
| **F3** | **Multi-image & short-video clip streaming (`3D M-RoPE`)** | `PLANNED — P2` | `src/vision_enc.c` (`Q4V1`) | Expose multi-frame (`T > 1`) video patch pairing (`K_video = 1536`) end-to-end with strict pixel/frame anti-bomb caps. | Linux + `SM8850` |

---

### Phase G — Public Model Release, Multi-SoC (`v79` / `SM8750`), & Thermal Scaling

| ID | Item | Status | Builds On | Technical Plan & Acceptance Gate | Hardware / Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **G1** | **Companion Hugging Face bundle & release (`MidhatN/Qwen4-35B-A3B-HexagonV81`)** | `KIT VERIFIED / UPLOAD HELD` | `tools/build_hf_release_bundle.py`, `docs/hf_release/`, `docs/HUGGINGFACE_POLICY.md` | Release bundler & docs aligned 1:1 with `ModelCatalog.kt` (Q4+I8 Engram, `mirrors[]` allowlist, 13 recipe files, `--selftest` PASS, `hygiene=0`). **Public upload strictly gated on explicit maintainer approval.** | Explicit maintainer approval |
| **G2** | **Snapdragon `SM8750` (Hexagon `v79`) live silicon validation & multi-RAM scaling** | `BETA SIM PASS / SILICON P2` | `dsp/build/arm23b_p12_loop_v79.so`, `dsp/vtcm_mgr.c` | `arm23b_p12_loop_v79.so` (`V79_ELF_FLAGS=0x79`, `0 DT_NEEDED`, `0` spills) already passes `hexagon-sim --mv79` (`fails=0`, fixed `v79` `argmax` NaN bug). Validate on real `SM8750` silicon and scale auto-sizing across `12–24+ GB` devices. | Community / `SM8750` silicon |
| **G3** | **Active-cooled overclock & thermal-ceiling sweep** | `HELD — AFTER STOCK BASELINES` | `tests/BENCHMARK_REPORT.md`, `tools/q4_bench_norm.py` | *Only after stock-clock (`2,112 MHz` DSP) baselines on final 4-code `V4` are sealed:* measure sustained throughput, power (`W`), temperatures, and `tok/s/GHz` scaling; always display stock and overclocked rows separately. | Explicit maintainer approval + `SM8850` |

---

## 5. Already Rejected — Do NOT Re-Propose Without New Evidence

Full measurements and proofs live in [`docs/NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md). Do not open PRs re-attempting:
- **Single-HMX-thread `C=64` GDN WY prefill serialization (`NG-PERF-GDN-HMX-SERIAL`)** — won `1.36×` in 1T `hexagon-sim`, yet regressed live 8T `SM8850` `gdn` **`7.88 s → 10.71 s` (`+36%` slower)** vs lock-free 8T `bt32_hvx`.
- **Coarse 8-octile per-layer RCO (`NG-QUANT-RCO-8OCTILE`)** — lost to per-tensor `2pt-fp32` on every metric (`Macro KL 0.02840` vs `0.02488`).
- **Dual `vmpyi.h` per Hexagon v81 HVX packet** (`DUAL_VMPYI_LEGAL = NO`; both consume `(mpy0, mpy1)`).
- **LUT / `vgather` weight dequantization on HVX** (`16.6–22.7 GB/s`, `1.53×` 1T→8T scaling — `14×` slower than planar zero-LUT `W4_G64`).
- **Runtime `EXL3` `mcg`/`mul1` FP16 decode on HVX** (`~22` HVX ops/128w vs `6–9` for `FITQ SyAv`).
- **Shared `out_signs` on routed MoE `down_proj`** (`+2.24%` KL / `+7.96%` math regression; FITQ Issue `#1`).
- **`Q1_0` middle-layer routed experts**, **`96E`/`128E` static expert pruning**, or **2-bit / SVD / VQ Engram**.
- **BF16 / FP16 GDN recurrent state `S`** (`ΔKLD = 0.01553 / 0.00687`; keep FP32 `60.0 MiB`).
- **`mmap`-ing the `40.96 GB` Engram table** (VA/page-cache thrashing; keep Zero-VA `O_DIRECT` `pread` + optional `Q4E2` `I8`/`Q4` 4K super-pages).
- **Oryon SME matrix path** (`0.34 TFLOPS` on `SM8850`) and **`trio` heterogeneous mode as default for `K = 1..8`** (UMA contention).
- **`EAGLE-3 Tree-4`**, **non-OSI `EAGLE-4`**, **naive `65K` draft vocab**, and **`lm_head` SVD Cauchy-Schwarz pruning**.

---

## 6. Research Archive Index (`docs/research/`)

Every design decision above traces to audited primary sources stored inside the repo (with per-repo license verdicts):

- **Quantization & Formats:** `docs/HEXAGON_V81_QUANT_SURVEY.md`, `docs/PACK_FORMAT_SPEC.md`, `docs/PRIOR_WORK_DIAMOND_ASM.md`, `hw_quant/v3/SPEC_FNT_HVX_V3.md`, `hw_quant/v4/SPEC_FITQ_V4.md`, `docs/research/CO_DESIGNED_QUANT_FORMATS_2026.md`, `docs/research/TQLLM_TQT_FNT_ASSESSMENT_2026.md`, `docs/research/TRI_ENGINE_QUANT_V3_DEC2026.md`, `docs/research/EXTRAPOLATE_QUANT_DEC2026.md`, `docs/research/EXL3_VS_FITQ_DEC12_2026.md`, `docs/research/ENGRAM_HW_QUANT_DEC13_2026.md`
- **Hexagon v81/v79, Bare-Metal ASM & Other SoCs:** `docs/HEXAGON_V81_HMX_NOTES.md`, `docs/research/BARE_METAL_ASM_ENGINES_2026.md`, `docs/research/SM8850_TRI_ENGINE_ASM_DEC2026.md`, `docs/research/EXTRAPOLATE_GGML_HEXAGON_HRX_DEC2026.md`, `docs/research/HARMONY_V2_MASTER_SYNTHESIS.md`, `docs/research/APPLE_MLX_ANE_SURVEY_2026.md`, `docs/research/AMD_STRIX_XDNA2_SURVEY_2026.md`, `docs/research/MIXED_IC_UNIFIED_MEM_2026.md`, `docs/research/SYBIL_QWEN4_3090_USB_2026.md`
- **Speculative / Beyond-DDR Decoding & Qwen4 Ecosystem:** `docs/QWEN4_MATH_SPEC.md`, `docs/QWEN4_VISION_SPEC.md`, `docs/HYPER_INFERENCE_RESEARCH_2026.md`, `docs/ONLINE_RESEARCH_2026.md`, `docs/research/BEYOND_DDR_DECODING_DEC2026.md`, `docs/research/QWEN4_ECOSYSTEM_PRS_2026.md`, `docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md`
- **Dec 12–13 Frontier Extrapolation & Wave-3/Wave-8 Blueprints:** `docs/research/BEYOND_DDR_AND_SM8850_DEC12_2026.md`, `docs/research/EXL3_VS_FITQ_DEC12_2026.md`, `docs/research/QWEN4_EDGE_DELTA_DEC12_2026.md`, `docs/research/EXTRAPOLATE_DEC13_USER_LINKS.md`, `docs/research/ENGRAM_HW_QUANT_DEC13_2026.md`, `docs/research/LLM_COMMUNITY_DELTA_DEC11_13_2026.md`, `docs/specs/ARM20_BEYOND_DDR_SPEC.md`, **`docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md`**, `docs/reviews/PR_DISPOSITION_MASTER_40.md`

---

## 7. How to Pick Up an Item From This Roadmap

1. Read [`AGENTS.md`](AGENTS.md) and [`HANDOFF.md`](HANDOFF.md).
2. Check open GitHub Issues/PRs to confirm the item is not already claimed.
3. Open an Issue via `.github/ISSUE_TEMPLATE/agent_task.yml` referencing the roadmap ID, owned paths, and acceptance gate.
4. Branch off `main` (or fork), run the real-data ceiling check first for any `perf`/`quant` change, keep the diff focused, sign commits (`git commit -s`), run the privacy scan in [`CONTRIBUTING.md`](CONTRIBUTING.md) §7, and open a PR using `.github/pull_request_template.md`.
5. When a roadmap item merges or flips to `NO-GO`, update its status row here (and move rejected approaches into [`docs/NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md)).
