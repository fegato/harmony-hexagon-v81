<!-- SPDX-License-Identifier: Apache-2.0 -->
# Qwen4-35B-A3B Redmagic 11 Pro (`SM8850`) Engineering Scorecard

> **Purpose:** Single source of truth for **measured** real-hardware performance, accuracy, memory footprint, and verification gates across Stages 1, 2, and 3 (Pillar 4 of the 5-pillar co-design laws).
> **Policy:** **Zero fabricated or synthetic numbers.** Every performance cell MUST come from idle-hardware, thermally-preflighted, **ABBA-interleaved** on-device runs on real `Qwen4-35B-A3B` weights with `O_DIRECT` (page-cache bypassed). Unmeasured cells remain `TBD`.

---

## 1. Platform Baseline (Redmagic 11 Pro `NX809J`, SM8850 / Android 16, Battery `25.0 °C`)

| Hardware Metric | Measured Value | Condition / Command | Date |
| :--- | :--- | :--- | :--- |
| Usable RAM (`MemAvailable` idle) | `9.03–9.15 GiB` (16 GB SKU) | Pre-run check (`#25`) | 2026-12-08 |
| Safe `rpcmem_alloc2` host pool | **`9.50 GiB`** max tested (`19×512 MiB`, `0` lmkd kills; prod target `7.5–8.5 GiB`) | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| Max simultaneous 32-bit DSP VA | **`3.50 GiB` exact** (`7×512 MiB` `FASTRPC_MAP_FD`; #8=`0x80000600`) — *32b CPU/HVX ptr cap* | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| **Max simultaneous 40-bit DSP VA (NEW!)** | **`7.50 GiB` (`15×512 MiB` PASS, `0x0100000000..0x02c0000000`)**, mixed **`2.0G 32b + 5.5G 40b`** | `dma40_qos_probe` (`#129`) | 2026-12-08 |
| **40-bit `desc_type=10` uDMA BW (1 GiB)** | **`62.46 GB/s`** (`srcbypass=1 dmlink-chain`, `EXACT`); 32b ctrl Type-10: `71.39 GB/s` | `dma40_qos_probe` (`#129`) | 2026-12-08 |
| **2× Concurrent Unsigned PD (`&_session=1`)** | **SUPPORTED (`rc=0x0`, `echo=0xa55a1234`)** | `dma40_qos_probe` (`#129`) | 2026-12-08 |
| **FastRPC QoS (`RPC_POLL_QOS(1000 µs)`)** | **`p50 = 56.0 µs`** (`−40%` vs `93.7 µs` default; idle `59.1 µs`; `10000 µs` rejected `0xe`) | `dma40_qos_probe` (`#129`) | 2026-12-08 |
| Free UFS 4.1 storage | `~295 GB` | Pre-run check | 2026-12-08 |
| Unsigned PD / `dspqueue` | **OPEN `rc=0x0`** (`IDspService/default`) / `DSPQUEUE = ERR 0xe`, `ASYNC = 0` | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| Hexagon v81 rev / threads / HVX / HMX | `ARCH_VER=0x8081` / **`12` HW threads** / **`8× 128B` HVX** / **`1` HMX** | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| Unsigned-PD VTCM quota | **`8.00 MiB` (`8,192 KiB`) contiguous locked** | `HAP_compute_res_acquire` (`#25`) | 2026-12-08 |
| Clocks (turbo locked) | Core **`2,112 MHz`**, HMX **`1,785 MHz`** (`DCVS_v3+CENG+HMX_v2 MAX`) | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| HMX v81 FP16 `:deep` (`32×K × K×32`) | `K=512` **`24.97T`**, `K=1024` **`26.80T`**, chained `K=2048` **`26.97T`**, acc **`27.41 TFLOPS`** | `max_err=0` (`0/2048`, `#25`) | 2026-12-08 |
| HMX v81 `ub*b` / `f8*f8` / `ub*n` | **ALL execute fault-free (`rc=0x0`)** | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| **Solo NPU `uDMA srcbypass=1` (DDR→VTCM)** | **`75.36 GB/s`** (`512/512` byte-exact, `16.1 µs` / 1.18 MB expert; cached `45.36 GB/s`) | 1 MB chained (`#25`) | 2026-12-08 |
| Solo NPU HVX `vmem:nt` (no pf / `l2fetch`) | **`50.18 GB/s`** (4T inner; `41.1–43.1` incl. RPC) / `44.4 GB/s` (`l2fetch`) | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| Solo Adreno 840v2 LPDDR5X read BW | `40.3–40.9 GB/s` (`44.49` burst; `7.44 GiB` VA, zero-copy `ION_HOST_PTR` OK) | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| Solo Oryon CPU LPDDR5X read BW | `53.9–58.5 GB/s` (6T free-run; `54.91` 4T fixed `2P+2p`) | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| Concurrent NPU-HVX + GPU / + CPU / Trio | `62.3–64.5` / `59.2–64.5` / **`63.2–66.6 GB/s`** (`<` solo `uDMA` `75.36`!) | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| Oryon Gen 3 ARM SME (`SVL=64B`) | `1T=2T=0.34 TFLOPS` FP16 (`1.37 TOPS` INT8) — **NO-GO (80× slower than HMX)** | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| HVX `vgather` LUT (8T VTCM, 1.53× scale) | `vgather.w` **`22.7 GB/s` in** (`7.88 pcyc/256w`); `.h+XOR+vmpy` **`16.6 GB/s` in** (`10.79`) | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| HVX Planar zero-LUT (8T VTCM, ~7.5× scale) | **`W4_G64→i8` `320.0 GB/s` in (`0.77 pcyc/256w`)**; **`W3→i8` `163.1 GB/s` (`1.16`)**; **`W4→FP16` `75.4 GB/s` (`3.29`)** | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| UFS 4.1 `O_DIRECT` 4 KiB rand (Engram) | `40.3 MB/s` QD1 (`101.6 µs`), **`424.0` QD8 (`9.7 µs`)**, **`528.9 MB/s` QD16 (`7.7 µs`/row = `0.12 ms`/16 rows!)** | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| UFS 4.1 `O_DIRECT` 1.18 MiB rand (cold exp) | `2,064 MB/s` QD1 (`588 µs`), **`3,551.4 MB/s` QD8 (`341 µs`/exp)** (`4MB seq` `3,108 MB/s`) | `probe/HW_GATE_REPORT.md` (`#25`) | 2026-12-08 |
| Wi-Fi ADB push speed | `5.16 MB/s` (raw TCP `wifi_fast_push.py`: `8.5 MB/s`; **USB-C `--mode forward`: `39.0 MB/s`**, `adb push`: `34.8–36.8 MB/s`) | `probe/HW_GATE_REPORT.md` (`#25`, `#52`) | 2026-12-08 |
| **With `CENG_bus MAX` locked:** Solo CPU `6T` / GPU `uint4` | **`69.72–72.98 GB/s` CPU (`+25%`)** / **`61.47–62.27 GB/s` GPU (`65.95` burst, `+50%`)** | `tier2_hybrid_probe` (`#51`) | 2026-12-08 |
| CPU↔CDSP coherency / Adreno `5.0 GiB` ZC bind | **COHERENT** (no `dc cvac` on `MAP_FD`) / **`10×512 MiB = 5.0 GiB` PASS (`sentinel=MATCH`)** | `tier2_hybrid_probe` (`#51`) | 2026-12-08 |

### 1B. Tier-2 Warm-RAM (`~5.0 GiB`) Hybrid Offloading A/B Matrix (`#51`, Real `qwen4_iq3xxs.q4rm` Entropy, ABBA, `vbad=0`)

*(Geometry: `H=2048, I=512`, `W4_G64 = 1,671,168 B` [`1.594 MiB`]; nominal `1.18 MiB = 1,236,992 B`. All `sdot`/`DP4A` kernels verified `cos = 0.999901`, `max_abs = 0.01538` vs FP32 ref. Disjoint `384 MiB` CPU pool = `63.5 MB`/thread @ `6T`, zero SLC chasing. Temp: `28–33 °C`, `0.0 °C` delta inside Run 1 & Run 3.)*

| Tier-2 Path | DRAM Amp | Measured BW (`GB/s`) | `W4_G64` (`µs/exp`) | **`K=1` 144 exp (`ms`)** | **`K=8` 750 exp (`ms`)** | `1.18 MiB` (`µs/exp`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Path 1:** `stnp 6T` copy + `uDMA` (serial / overlapped floor) | `3×` | `33.41` payl (`71.74` phys) | `73.0` / `69.9` | `10.51` / `10.06` | `54.75` / `52.41` | `54.0` / `51.7` | Slow (`3×` DRAM wall) |
| **Path 2:** `fastrpc_mmap/munmap` (`2M` / `16M` / `512M` @ 3 GiB pin) | `1×` | — | `331.9` (`2M`) | `47.79` (`2M`) | `248.92` (`2M`) | `325.9` (`2M`) | **NO-GO** (`5.9 ms`/512M swap) |
| **★ Path 3a:** **Oryon CPU `6T` NEON `sdot` (burst / ABBA)** | **`1×`** | **`67.37` / `56.83`** | **`24.8` / `29.4`** | **`3.57` / `4.23`** | **`18.60` / `22.05`** | **`18.4` / `21.8`** | **★ DEFAULT WINNER** (0 transpose!) |
| **★ Path 3b:** **CPU `6T` per-layer sync (`N=4` / `N=19`)** | **`1×`** | **`40.58` / `61.66`** | **`41.2` / `27.1`** | **`5.93`** | **`20.33`** | **`30.5` / `20.1`** | **★ WINNER** (`<2 µs` barrier!) |
| **Path 4a:** Adreno `840v2` `DP4A-COL` (pipe / ABBA, ZC) | `1×` | `59.07` / `55.64` | `28.3` / `30.0` | `4.08` / `4.33` | `21.23` / `22.53` | `20.9` / `22.2` | Opt. Stage-3 (needs transpose) |
| **Path 4b:** Adreno `DP4A-COL` per-layer sync (`N=4` / `N=19`) | `1×` | `16.07` / `38.32` | `104.0` / `43.6` | `14.98` | `32.70` | RTT-bound | `100.6 µs` OpenCL RTT |
| **Path 4c:** Adreno `DP4A-ROW` (shared layout, `N=152`) | `1×` | `28.66` | `58.3` | `8.40` | `43.72` | `43.2` | `2×` slower than CPU `6T` |
| **Path 4d:** Adreno FP16 `convert_half4` *(TRAP!)* | `1×` | `3.69–4.06` | `411.6–453.4` | `59.27` | `308.70` | `304.7` | **NEVER USE** (`16×` slower!) |
| **Concurrent `uDMA` + `CPU 6T W4_G64`** *(Path 3)* | **`1×`** | **`58.13 + 12.05 = 70.19`** | — | **Full MoE: `7.73–8.22 ms`** | — | `5.72–6.09 ms` | **`1.8×` faster vs Path 1 (`14.16 ms`)!** |
| **Concurrent `uDMA` + `GPU DP4A-COL`** *(Path 4)* | `1×` | `55.94 + 13.10 = 69.04` | — | — | — | — | Matches `uDMA+GPU read_bw` (`69.58`) |
| **Concurrent `TRIO` (`uDMA + GPU DP4A + CPU 6T`)** | `1×` | `45.26 + 9.93 + 13.07 = 68.26` | `26.7` *(G+C `62.49`)* | Full MoE: `7.96 ms` | `20.06` *(G+C)* | — | Exact `66%/34%` lockstep ratio |

### 1C. Live 40-Bit Extended-VA User-DMA (`desc_type=10`) & FastRPC QoS Matrix (`#129`, USB-C `NX809J`, `30.0 °C`, `MemAvail = 9.20 GiB`)

*(Source: `tests/results/dma40_qos_probe_live.log`, bins `dma40_qos_probe` `91f3ee33...` / `libdma40_qos_probe_skel.so` `28ea12f2...`, `RC=0`. `HAP_mem_request = FOUND` dynamically in `fastrpc_shell_unsigned_3`; `fastrpc_mem_request = NULL` → use `fastrpc_mmap` with `FASTRPC_MAP_FD_DELAYED_EXTENDED = 18` or `FASTRPC_MAP_FD_EXTENDED = 17`.)*

| Test | Configuration | Measured Result | Notes / Status |
| :--- | :--- | :--- | :--- |
| Simultaneous 40-bit VA mapping | `15 × 512 MiB` (`NS\|R`, `WB\|R`, `NS\|RW`) | **`7.50 GiB` PASS** (`va=0x0100000000..0x02c0000000`, `pa=0x7fe0000000..0x7e20000000`) | `3/3` start/mid/end sentinels MATCH, 0 aliasing |
| Mixed 32-bit + 40-bit simultaneous | `4×512M` 32b `MAP_FD` + `11×512M` 40b ext | **`2.0 GiB + 5.5 GiB = 7.50 GiB` PASS** | Breaks `3.50 GiB` 32b VA ceiling! |
| Sustained 1.0 GiB 40-bit uDMA (`slab[14]`) | `desc_type=10`, `srcbypass=1 dmlink-chain` | **`62.46 GB/s` (`EXACT`)** | `cached dmstart`: `62.04 GB/s`; `srcbypass=1 dmstart`: `60.68 GB/s` |
| 32-bit VA control uDMA BW | `Type-0` / `Type-9` / `Type-10` | `70.63` / `71.42` / `71.39` (`71.28`) `GB/s` | Baseline comparison on same run |
| `512 MiB` `HAP_MEM_MAP + UNMAP` RTT | Dynamic 40-bit map/unmap | **`p50 = 225.7 µs`** (`223.5–228.5 µs`) | `26×` faster than 32-bit `512M` (`5,941 µs` `#62`!) |
| `2×` Concurrent Unsigned PD | `&_session=1` | **SUPPORTED (`rc=0x0`, `echo=0xa55a1234`)** | Fallback/isolation available |
| FastRPC QoS: `RPC_DISABLE_QOS (0)` | default | `p50 = 93.7 µs` (1 ms idle: `97.6 µs`) | Baseline |
| FastRPC QoS: `RPC_PM_QOS (1, 100 µs)` | PM latency vote | `p50 = 85.3 µs` (1 ms idle: `115.6 µs`) | Worse when idle |
| FastRPC QoS: `RPC_ADAPTIVE_QOS (2, 100 µs)` | Adaptive vote | `p50 = 95.5 µs` (1 ms idle: `123.6 µs`) | Worse when idle |
| **FastRPC QoS: `RPC_POLL_QOS (3, 1000 µs)`** | **Recommended** | **`p50 = 56.0 µs` (`−40%` RTT!)** | 1 ms idle: `59.1 µs`; spin50: `55.2 µs` |
| FastRPC QoS: `RPC_POLL_QOS (3, 5000 µs)` | Extended poll | `p50 = 55.2 µs` | Marginal vs `1000 µs` |
| FastRPC QoS: `RPC_POLL_QOS (3, 10000 µs)` | Over cap | **`rc = 0xe` (REJECTED)** | Logged in `NG-HW-16` |

---

## 2. Historical Day-0 Pack Inventory (Superseded by `v3.0.0` Live Matrix in §2B & §4D–§4F)

> **Historical Note:** Table §2 records the initial Day-0 `GSQ-RCO IQ3_XXS` bootstrap container sizing. Production `v3.0.0` ships **`Harmony V6-B AC`**, **`engram_page4k_q4.q4e2` / `i8`**, **`V6-B` `DFlash2` QAT**, **`DFly2` `Shisuiki v2`**, **`C2A W2` LM-Head**, **Vision**, **Waraqa OCR**, **Tier-0 Reflex**, **Ming Image**, and **Bilingual Voice** — all verified live on `SM8850` and live on Hugging Face (`MidhatN/Qwen4-35B-A3B-HexagonV81`; see §4D–§4F and `manifest.json`).

| Pack File | Format / Profile | Exact Disk Size | Resident RAM Budget | `max_abs_diff` vs Source | KLD vs BF16 | `Divergence-300@32` | SHA-256 (prefix) | Status |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `qwen4_iq3xxs.q4rm` | `GSQ-RCO IQ3_XXS` + `blk.40` MTP | `15,527,690,240 B` *(Day-0 bootstrap)* | `~1.83 GiB` dense+lm + `~5.8 GiB` exp cache | `0.0` | Ref (`100.2%` RCO) | Superseded | Superseded | Historical (superseded by `V6-B AC` §4D/§4F) |
| `engram_bf16.q4e` | `BF16` (`4KB` hdr + payload) | `40,960,921,600 B` | **`0 MiB`** (`O_DIRECT`) | `0.0` (4,096 rows) | `0.0000` (exact) | — | Matches HF GGUF | Shipped (superseded as default by `Q4E2` `q4`/`i8`) |
| `engram_iq4nl.q4e` *(opt)* | `IQ4_NL` (`72 B/row`) | `~11.52 GB` | **`0 MiB`** (`O_DIRECT`) | N/A | Superseded | — | Superseded | Superseded by `engram_page4k_q4.q4e2` (`10.57 GB`) |
| `dflash2_q8.q4d` | `Q8_0` (`268M` + codebooks) | `420,192,256 B` *(Day-0)* | `~401 MiB` | `cos=0.999925` (7/7 tok match) | Superseded | — | `1231cf73...` | Superseded by `V6-B` `DFlash2 W4Q8` & `DFly2` (§4F) |
| `dflash2_q4.q4d` | `Q4_0` | `222,666,752 B` *(Day-0)* | `~212 MiB` | `cos=0.982032` | Superseded | — | `70d572d6...` | Superseded by `V6-B` `DFlash2 W4Q8` & `DFly2` (§4F) |
| `tokenizer.q4t` | Binary Qwen4 BPE (`248,320` / `247,587`) | `5,807,872 B` | `~5.5 MiB` | 28/28 exact | — | — | `67139f61...` | **LIVE on HF** |
| `qwen4_hvx_a.q4rm` *(v1–v3)* | `Q4-RM11-HVX` Profile A (`~3.00 bpw` exp) | `16.339 GB` (`V3_iq_13g`) | `~1.6–1.8 GiB` + `~6.0–6.2 GiB` cache | N/A (from BF16) | `0.11105` | PASS | `d48d653e...` | Shipped (`V3_iq_13g` §2B; superseded by `V6-B AC`) |
| `qwen4_hvx_b.q4rm` *(v1–v6)* | `Q4-RM11-HVX` / `FITQ32` Profile B | `12.168 GB` (`V6-B AC`) | `~1.05 GiB` dense + `~9.5K` warm exp | N/A (from BF16) | `0.1787` (AR) | PASS | `10fb2aa6...` | **LIVE on HF (`V6-B AC`, §4D/§4F)** |

### 2B. Harmony Quant v1 / v2 / v3 True-BF16 Eval Matrix (`A100-80GB` / `V100`, `4,096` tok, Exact BF16 Engram)

*(Apples-to-apples `eval_corpus_16x256.npz`: 16×256 tokens across `code`, `general`, `math`, `multilingual`, `wikitext2`; `BF16 PPL = 7.9848`; exact `engram_bf16.q4e`. All v3 containers verified `[PASS]` by `tests/q4_format_verifier.py` — `hw_quant/out_v3/v3_eval_{bal11g,iq13g,max17g}_q8.json` & `v3_eval_max17g_bf16.json`.)*

| Pack / Generation | Codec / Layout | Exact Disk Size (`B` / `GB`) | Exp BPW | PPL (`BF16=7.9848`) | Mean KLD (`Δ` vs prev) | Top-1 | Top-5 | Sure Flips (`n=1,437`) | SHA-256 | Gate (`≤ 0.12`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`V3_max_17g` ★★★** *(v3)* | `FNT-i8` `TRELLIS32` + `Q8` dense | `20,360,888,320` (`20.361 GB`) | `4.066` | `8.1227` | **`0.05445` (`−16.0%` vs v2)** | **`90.58%`** | **`99.61%`** | **`3` (`0.21%`)** | `93680151...` | **PASS** |
| *`V3_max_17g` (`dense=bf16` abl.)* | `FNT-i8` + BF16 dense | *(ablation)* | `4.066` | `8.0532` | `0.05243` (`+0.00202` Q8 tax) | `90.67%` | `99.61%` | `4` (`0.28%`) | — | *(Ablation)* |
| **`V3_iq_13g` ★★** *(v3)* | `FNT-i8` `TRELLIS32` + `Q8` dense | `16,339,075,072` (`16.339 GB`) | `3.068` | `8.1640` | **`0.11105` (`−21.2%` vs v2)** | `86.77%` | `98.83%` | `12` (`0.84%`) | `d48d653e...` | **PASS** |
| **`V3_bal_11g` ★** *(v3)* | `FNT-i8` `TRELLIS32` + `Q8` dense | `14,290,419,712` (`14.290 GB`) | `2.559` | `8.2822` | `0.17727` (`−40.5%` vs `B_safe`) | `84.06%` | `98.24%` | `12` (`0.84%`) | `1750174e...` | Compact (`>0.12`) |
| `W4_max_v2` *(v2)* | `TILE32` `W4/Q8_G64` | `21,234,352,128` (`21.234 GB`) | `4.283` | `8.0711` | `0.06486` (`−4.3%` vs v1) | `89.67%` | `99.51%` | `7` (`0.49%`) | `ce50b6f6...` | **PASS** |
| `A_iq_v2` *(v2)* | `TILE32` `W3/W4/W6` | `16,789,569,536` (`16.790 GB`) | `3.268` | `8.2760` | `0.14100` (`−11.8%` vs v1) | `85.67%` | `98.41%` | `17` (`1.18%`) | `8b085649...` | `FAIL (>0.12)` |
| `W4_max` *(v1)* | `TILE32` `W4/Q8_G64` | `21,142,601,728` (`21.143 GB`) | `4.283` | `8.1490` | `0.06774` | `90.48%` | `99.41%` | `5` (`0.35%`) | `aee4c8df...` | **PASS** |
| `A_iq` *(v1)* | `TILE32` `W3/W4/W6` | `16,613,146,624` (`16.613 GB`) | `3.268` | `8.5254` | `0.15994` | `85.42%` | `98.49%` | `19` (`1.32%`) | `507a7fd9...` | `FAIL (>0.12)` |
| `B_safe` *(v1)* | `TILE32` `W2/W3/W4` | `13,661,798,400` (`13.662 GB`) | — | `8.8597` | `0.29768` | `79.91%` | `97.05%` | `23` (`1.60%`) | `5cf64c5f...` | Dropped |

*Domain highlights:* `V3_max_17g`: **`code KLD=0.01139` (`98.05%` top-1, `0/383` flips)**, **`math KLD=0.02512` (`95.12%`, `0/275` flips)**, `−0.87 GB` smaller than `W4_max_v2`; `V3_iq_13g`: **`0/801`** code+general+math sure flips, `−0.45 GB` smaller than `A_iq_v2`; `V3_bal_11g`: beats published `omko-ai QNN 0.189` with **`85.5%` live RAM hit** on SM8850 (`9.5 GiB` `dma40`).
*Full v3 SHA-256:* `V3_max_17g` = `93680151e45de89520f461dfaa9d695d8694e4f7f6e3c5f489b5325e68ed6b04` · `V3_iq_13g` = `d48d653eafaf76cedaef5aadf14b0d54fcb012d04cb8e4ebc6e4f60141dc0cc5` · `V3_bal_11g` = `1750174ea365b8c05603302f9546a80bb07140a583da0ddc63382d7eb7af2319`.

---

## 3. Staged Shipping Gates & Release Milestones

| Stage | Scope | Mandatory Gate | Release Milestone | Status |
| :---: | :--- | :--- | :---: | :---: |
| **Stage 0** | Specs + cross-ABI C11 headers + golden fixtures + HW probe | Dual-compiler `-std=c11 -Wall -Wextra -Werror -pedantic` PASS; SM8850 HW gate complete | `v0.1.0` | **DONE** |
| **Stage 1** | Scalar C ref packer + fallback dequant + basic GEMVs + **real-model intelligence eval** | Layer-by-layer parity (`cos >= 0.9999` F32/IQ), 0-byte-diff GDN rollback, manual check of eval prompts (incl. `thinking=off` & math formatting) | `v0.4.0` | **DONE** |
| **Stage 2** | Bare-metal HVX `.S` dequant/GEMV + fused Deep-HMX prefill mainloop | All 5 safety-net layers PASS (`check_asm.py`, `hexagon-sim`, live silicon parity, `<1s` watchdog); ABBA win vs Stage 1 | `v1.0.0` | **DONE** |
| **Stage 3** | Fused decode (`gate+up+SwiGLU+down` in VTCM, QKV+gate, 1-tile double-buffer) + `MTP-1/2` + `DFlash2` + `DFly2` + `C2A W2` `lm_head` + `K8V4`/`EG-B9` FP16 tail + Vulkan 1.4 INT8 CoopMat + CBMC formal gate | End-to-end ABBA win across `ctx ∈ {128..2000}`, needle `COBALT-FALCON-7492` PASS, zero `lmkd` kills, sustained thermal run, `CBMC 6.6.0` `10/10` + `3,524,285` assertions PASS | **`v3.0.0`** | **DONE (§4C–§4F)** |

---

## 4. End-to-End On-Device Benchmark Matrices (Chronological: `v0.x` → `v1.0.0` → `v3.0.0` → `v3.0.1`)

> **Note:** The initial Day-0 Stage 1–3 placeholder grid has been superseded by the measured chronological silicon matrices below: **`§4B`** (`arm8` `V3_bal_11g`), **`§4C`** (`v1.0.0` `V4 AC` + Community `IQ2_S`), **`§4D`** (`v3.0` `V5-A`/`V6-B` + Reflex + OCR + Voice), **`§4E`** (Wave `v3.1` offline/formal verification), **`§4F`** (Final `v3.0.0` Promotion Wave — `673.2 tok/s` prefill, `EG-B5` `DFly2`, `EG-B10`..`EG-B12`, `OCR-04`, `AUD-03`, `IMG-02`), **`§4G`** (`v3.0.0` Side-by-Side Intelligence Benchmarks), and **`§4H`** (`v3.0.1` `P0-4` Idle `SM8850` `A→B→B→A` Speed Parity vs `v3.0.0`).

### 4B. Live `arm8_fnti8_fast.so` (`766c15fa`) + `q4-npu` v3.2 (`e8a528b6`) SM8850 Showdown (`#241`, `2.112 GHz` Stock)

*(Ending battery `43%` / `41.0 °C`, `0` `rc=-13`, `0` fallbacks, `k10=0`, `k11=6.28479`, `engram_ram_mb=0.0`. Full report in `tests/BENCHMARK_REPORT.md` §1–§12.)*

| Pack / Mode | Workload | Cache Hit | `read` (`tok/s`) | `write` (`tok/s`, `/GHz`) | `zm` (`tok/s`) | Gain vs `arm7` / Notes |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| **`V3_bal_11g` `dma40 9.5G` (unp)** | `pp=4 tg=16 off` | **`85.5%`** | `4.32` | **`4.93` (`2.33`, `428M pcyc`)** | `6.49` | **`3.45×` w vs `arm7` (`1.43`) — new `pp4 tg16` record!** |
| `V3_bal_11g` `dma40 9.5G` (`-v`) | `pp=4 tg=16 off` | `85.5%` | `4.19` | `3.36` | `5.24` | `moe_hit 704.8→139.5 ms` (**`5.05×`!**), `moe_miss 4919→969 ms` (**`5.08×`!**) |
| **`V3_bal_11g` `pp=128 c64` (`7G`)** | `151 tok` | — | `4.7` | **`5.1` (`2.41`)** | **`9.5`** | **First `>5 tok/s` decode (`3.19×` w, UFS `10.1 GB` `−48%`)** |
| **`V3_bal_11g` Edit `mtp1+ngram`** | `351 tok` | — | `5.6` | **`4.5`** | `8.6` | **`AL=4.36 (76%)`, UFS `18.97 GB` (`−72.5%` vs `69.0`), byte-exact vs `W4_max_v2`!** |
| `V3_bal_11g` `hybrid-cpu 9.5G` | `pp=4 tg=16 off` | — | — | `1.46` (unp) / `1.20` (`-v`) | — | NEON **`0.27 GB/s` (`2.24×` vs `0.12`)** *(screen-off Doze throttled)* |
| `V3_bal_11g` `trio 9.5G` (`10/10` ION) | `pp=4 tg=16 off` | — | `2.24` | `1.08` (`-v`) | — | Adreno OpenCL **`0.15 GB/s` (`2.49×` vs `0.06`, `fallback=0`)** |
| `W4_max_v2` `dsp_prof` (`arm4 → arm8`) | `16` cmds | — | — | — | — | **`hc 1223→244.5 ms (5.00×)`**, **`lm_head 136.7 ms (61.4 GB/s)`**, `gdn 440.2 ms` |

- **Tri-engine `V3_bal_11g` exact parity (`tok1=760`, `rollback_exact=true`, `5/5` exact `[2614,220,328,1324,359]`):** `HVX↔NEON = 0.9999646`, `HVX↔CL = 0.9999707`, `NEON↔CL = 0.9999752`; `arm8 HVX` vs `arm7 HVX` = **`cos=1.0000000, max=0.0` (0-ULP bit-exact!)**.
- **Note:** `arm4→arm8→arm4` wall-clock CCC logged `VOID` due to screen-off battery Doze (`3.65–17.99%` host drift; DSP `arm4` C1/C2 control drift was `0.06–0.16%`). Re-run plugged-in for formal `ACCEPT` stamp. Live `:8080` dynamic `/v1/models` check **PASS (`RC=0`, `0` broken UTF-8)**.

### 4C. Live `v1.0.0-arm32c` Grand Finale `SM8850` Benchmark Matrix (`2026-12-14`, Stock `2,112 MHz`, `scalar_fallbacks=0`)

*(Measured on idle Redmagic 11 Pro `NX809J`, Android 16, stock `2,112 MHz` core / `1,785 MHz` HMX, zero overclock. Release binaries: `arm32c_v10_final_v81.so` `822ad015...` [`1,147,616 B`, `0 DT_NEEDED`, `HMX_DEEP_HVX0=11/11`, `MAX_ALLOCFRAME=3,656 B`], `arm32c_v10_final_v79.so` `abba4be2...` [`1,135,392 B`], `q4-npu` `953e7fe8...` [`1,252,232 B`, `963/963` unit tests PASS], `libharmony_engine.so` `bcfb5708...` [`1,238,072 B`, `4× LOAD 0x4000`, `5` NDK `NEEDED`, `JNI_EXPORT_COUNT=8`].)*

| Track / Workload | Configuration | Measured Result | Delta vs Baseline / Verification |
| :--- | :--- | :--- | :--- |
| **Track A · `P=2000` Warm Prefill** | `Harmony V4 AC FITQ32` + `Q4` Page-4K Engram, `--prefill-mode two-pass --k-super 1024`, **SOLO NPU (`0%` GPU)** | **`151.89 tok/s`** (`13.17 s`) | **`+26.5%`** vs `v0.6` (`120.06`) / **`+32.7%`** vs `v0.6` NPU+GPU (`114.48`) |
| **Track A · `P=512` Cold Prefill** | `Harmony V4 AC FITQ32`, **SOLO NPU (`0%` GPU)** + HMX Miss-Drain | **`99.37 tok/s`** (`5.15 s`) | **`+81.9%`** via HMX Miss-Drain, **`+19.2%`** vs `v0.6` NPU+GPU |
| **Track A · `P=1802` Cold `needle_1780`** | `Harmony V4 AC FITQ32`, **SOLO NPU (`0%` GPU)** + Live DFlash2 | **`115.0 tok/s`** (`15.68 s`), `AL=4.00` | Exact **`COBALT-FALCON-7492`** PASS |
| **Track A · Wave-15B `.q4state` v2 Resume** | `1,802`-tok UFS 4.0 `O_DIRECT` session resume (`--state-cache-dir`) | **`0.60 s`** (`2,981.9 tok/s` eff.) | **`31.6×` faster TTFT** (`0 B` wear on RAM-only `POST /api/prewarm`) |
| **Track A · Wave-15A-2 Fused `OP=19`** | `Q4_OP_SPEC_COMMIT_AND_DRAFT` + `128 KiB` `Q4_RGN_IO_CTRL` | **`-31%` to `-43%` FastRPC cmds** | **`-99.75%` cache-sync span** (`102 → 0.25 MiB`) |
| **Track A · Wave-14C-1 `--draft-adaptive`** | `K ∈ {4,6,8}`, SM8850-calibrated `0.86 / 0.92` thresholds | **`30.6 tok/s` zero-miss (`22.7 tok/s` wall, `AL=6.56`)** | Structured decode `+16.3%` zero-miss (`26.3 → 30.6`), `-39.9%` cmds, `0` CodeGen regression (`19.9 zm`) |
| **Track A · Wave-14C-2 `--draft-tree`** | `1–2` fork `K=8` spine tree (`+0 B` DDR via VTCM `s_tile`) | **`AL=7.11`**, **`29.3 tok/s` zm** (`22.9 tok/s` wall) | Capability-gated on `Q4_DSP_CAP_TREE_VERIFY_K8` |
| **Track A · Wave-13C `OP=25/26`** | Layer-major weight-stationary dense (`K_super=512/1024`) | Auto-gated to `fitq_dense > 0` | Ready for `Harmony V5-A`'s `75` native `FTQ1-t4` dense matrices |
| **Wave-15C · Tier-2 `v75`/`v73` Splitter** | `tools/split_hvx_dual_shift.py` (`hexagon-sim` offline gate) | **`3,141 → 0` ASM errors** | **`10/10`** bit-exact `hexagon-sim` FNV-1a parity |
| **Track B · Community Reference (`IQ2_S`)** | `ISTA-DASLab GSQ-RCO IQ2_S` + `Unsloth IQ4_NL` Engram (`8.74 GB` RAM) | **`0.8 tok/s` prefill / `0.4 tok/s` decode** (`hmx=0.0 ms`, `AL=2.46`, `0.03 ms` Engram `O_DIRECT`) | Coherent live output; proves **`190×` prefill / `61×` decode** hardware co-design gain of `FITQ32` on Hexagon `v81` |

### 4D. Live Engine `v3.0` `SM8850` Silicon Certification Matrix (`2026-12-21`, Stock `2,112 MHz`, `scalar_fallbacks=0`, `tile32_fallbacks=0`)

*(Measured live on stock-clock `SM8850` silicon. Certified `v3.0` wave binaries from `tests/run_v30_release_gate.py --fuzz-iters 2000` **`33/33 PASS`**; see §4F for the finalized `v3.0.0` promotion binaries and `EG-B2`/`EG-B5`/`EG-B9`..`EG-B12` live receipts. **`Harmony V6-B AC`** [`Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm` `12,168,450,048 B` `10fb2aa6...`, `lm_head_2bit_fwht128_v6b.q4sc` `127,636,480 B` `84a40e6f...`, `swift_attn_overlay_v6b.q4sc` `695,402,496 B` `12588c66...`], `V6-B` `DFlash2` QAT drafters, `DFly2`, `cohere_transcribe_2_nano_q4q8.q4aud` (`9ecae1ab...`), `cohere_transcribe_2_2b_q4q8.q4aud` (`11f683dd...`), `audar_tts_v1_flash_neucodec_q8.q4aud` (`32f37891...`), and `NOTICE` are **LIVE on Hugging Face `MidhatN/Qwen4-35B-A3B-HexagonV81`**.)*

| Track / Workload | Configuration | Live `SM8850` Measured Result | Delta / Verification |
| :--- | :--- | :--- | :--- |
| **LLM · `P=2000` Solo NPU Prefill** | `V5-A`, `--prefill-mode two-pass`, `767 MB` `MemAvail` headroom | **`514.62 tok/s`** (`3.886 s`) | `+30%` vs `v2.0.0` (`390–397`); `W2` cuts `P=2000+16` `lm_head` **`-38.3%`** (`103.4 -> 63.8 ms`) |
| **LLM · `P=2000` Vulkan 1.4 INT8 CoopMat (`EG-A1` ABBA)** | `V5-A`, `v2-int8` + `13.75 MiB` HPM SRAM, matched `7,995` warm experts | **`538.93 tok/s` mean (`539.02 tok/s` peak)** | **`+4.72%`** E2E wall vs Solo NPU (`514.63 tok/s`), `moe_hit+miss -381.4 ms`, `eff_tflops=1.28`, `0.03%` jitter, `vk_pb_v2_int8_selftest: cos=1.000000, max_diff=0`, `0` fallbacks |
| **LLM · `V6-B AC` First Silicon (`EG-B1`)** | `Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm` (`10fb2aa6...`), `9,500` warm experts (`98.5% hit`), `dense = 1,049.1 MiB` | `P=2000` **`538.3 tok/s`** Vulkan `v2-int8` / **`523.7 tok/s`** Solo NPU · `DFlash2 K=8` Code **`34.6 tok/s`** wall (w/ `V5` drafter) | Arabic eval **`kl 0.1808 -> 0.1787`**, **`hc_flips 160 -> 154`**; LIVE on HF (`MidhatN/Qwen4-35B-A3B-HexagonV81`) |
| **LLM · `DFlash2 K=8` 128t Code (`+ C2A W2`)** | `C2A` 2-bit FWHT-128 `W2` (`866572fb...`) VTCM `srcbypass=1` uDMA | **`33.9 tok/s` wall (`40.1 tok/s` zero-miss)** (`3.78 s`), **`90%` accept (`AL = 6.74`)** | `lm_head = 328.2 ms` (**`-21.9%`** vs `420.0 ms` NO-W2), `df2 = 536.1 ms`, `32.0 °C` battery / `54.9 °C` SoC |
| **LLM · `EG-A2..A5` Kernel & Grammar Wave** | `V5-A`, `vunpackoor` + shift-free `W2` + Radix-4 `FWHT-128` + `Wqf32` + `syncht` + on-DSP `31,040 B` Grammar FSM | `V5-A` zero-miss `40.1 ->` **`45.9 tok/s`** · `--grammar json/cua` **`100%` legal** | `EG-A3b` (`Q4_HMX_DENSE_LOW_M=1`) measured flat **`-0.8%`** on live silicon -> kept default OFF |
| **LLM · `EG-B3` `Astra-Tree K=8` Speculation** | `GO_K8_ASTRA_TREE_ONLY`, ancestor-closed `K=8` tree (`Q4_DSP_CAP_ASTRA_TREE_K8`, `0`-ULP lossless) | Code `27.9 ->` **`33.6 tok/s`** (**`+20.4%`**) · Arabic `8.7 ->` **`10.3 tok/s`** (**`+18.4%`**), **`AL 2.23`** (`+13.8%` vs `1.96`) · JSON **`AL 3.00`** (`+8.3%` vs `2.77`), zm `16.5 ->` **`17.8 tok/s`** | `1-Cut@L12/L16/L20` rejected by Rule-1 (`21.19%–21.98%` FP loss -> `NG-QUANT-1CUT-MIDTRUNK`); kept `K=8` `Astra-Tree` ONLY |
| **LLM · `EG-B4` Zero-Shot `hc_ffn` MoE Prefetch** | `GO_ZERO_SHOT_HC_FFN_PREFETCH`, 12 GB spill (`budget = 7200 MiB`), `<= 4` cold misses/layer, `0 B` extra RAM | Cold `recall@16` **`87.27%`** (**`91.82%`** LRU-filtered) · 12 GB spill `9.2 ->` **`10.2 tok/s`** (**`+10.9%`**) | `moe_wait -238.4 ms`, `0 B` RAM, `100%` dormant when full-RAM (`V6-B` 16 GB) |
| **LLM · `M=1` Solo Decode 64t (`+ C2A W2`)** | `C2A` 2-bit FWHT-128 `W2` VTCM `srcbypass=1` uDMA | **`15.5–16.1 tok/s` wall (`18.0–18.2 tok/s` zero-miss)** | `lm_head = 244.9 ms` (`3.77 ms/tok`, **`-40.3%` / `1.68×` faster** vs `410.2 ms` NO-W2) |
| **LLM · Coalesced Preload `DMA_BUF_IOCTL_SYNC`** | `q4-npu` (`8f9e3b92...`), 9,143-expert `10.45 GiB` warm startup + 128t | **`82` ioctls** (`21 s` total startup + 128t wall) | **`100×` fewer ioctls** vs `8,135` pre-coalesce |
| **Reflex · `Qwen3.5-0.8B` Tier-0 (`FIX-09` + `EG-A6`)** | `qwen35_0.8b_reflex_v1.q4rf` (`334.29 MB`, `a44079de...`), Oryon CPU `libharmony_reflex_engine.so` (`c371b947...`), `0%` NPU | Decode `6T` **`42.06 tok/s`** · Prefill `4T` **`49.90 tok/s`** | `0` hot-path allocs, `0%` NPU, `65,536` vocab (`100%` Arabic + ChatML/Reflex pins, `OOV=0`), Apache-2.0 |
| **OCR · `Waraqa Turath H=96` Pro Pack (`OCR-02`)** | `waraqa_turath_h96_q8.q4ocr` (`35.02 MB`, `6b8d8d60...`, Apache-2.0), ARM64 CPU & Hexagon HMX (`libq4_img_skel.so` `09c64927...`) | **`67.8 ms`** 2-line CPU · **`494 ms`** 30-line HMX · **`0.00% CER`** (`cos = 0.99995`) | `0`-byte diff across `--runs 3` HMX (`NG-QURT-DCINVA-FLUSH` fixed); `0`-byte diff across `--runs 5` Sage & FP16 on `waraqa_v1` |
| **Voice Ears · `Cohere Transcribe 2.0 Nano`** | `cohere_transcribe_2_nano_q4q8.q4aud` (`280.56 MiB`, `9ecae1ab...`), `6T` `arm64_i8mm_smmla`, `0%` NPU | EN `7.86 s ->` **`700.3 ms` (`RTF 0.0891`, `11.2×` RT)** · AR `10.34 s ->` **`992.3 ms` (`RTF 0.0960`, `10.4×` RT)** · `3.42 s` turn **`290.7 ms` (`11.8×` RT)** | LIVE on HF (`1b2ca5d0`); `2.34×–2.60×` speedup vs baseline; `0 MB` idle RAM on voice close |
| **Voice Mouth · `Audar-TTS-V1-Flash + NeuCodec Q8_0`** | `audar_tts_v1_flash_neucodec_q8.q4aud` (`752.35 MiB`, `45.26 dB` SQNR, `32f37891...`), `6T` `arm64_i8mm_smmla`, `0%` NPU | Warm EN **`70.0 Hz` (`1.40×` RT, `RTF 0.853`)**, Gulf/Saudi AR **`61.4 Hz` (`1.23×` RT, `RTF 0.932`)**, MSA AR **`69.4 Hz` (`1.39×` RT, `RTF 0.881`)** | LIVE on HF (`1b2ca5d0`); `6/6` ear-verified; `NeuCodec` **`9.1×–12.6×` RT**; `0.0 ms` warm voice-cache HIT |

### 4E. Wave `v3.1` Engine, Multi-Agent, Vision, Image, Voice & Universal MCP Verification Matrix (`2026-12-21`, `hexagon-sim` / ASan+LSan+UBSan / Go / Android Gates)

*(Offline simulator, sanitizer, unit-test, and packaging verification receipts for Wave `v3.1` implementations; live `SM8850` wall benchmarks for `VIS-01` remain optional follow-up. **`EG-B2` (`V6-B` `DFlash2` QAT)**, **`EG-B5` (`DFly2`)**, and **`EG-B9` (`W=128` FP16 QSA tail)** subsequently passed their real-data gates and were promoted into `v3.0.0` — see §4F below.)*

| Wave / Subsystem | Configuration & Certified Artifacts | Verified Result | Quality / Safety / Hygiene Gate |
| :--- | :--- | :--- | :--- |
| **`VIS-01` · 4-Row Fused HVX ViT LayerNorm** | `dsp/asm/hvx_elem_v81.S` (`q4_hvx_layernorm_f32_4row_v81`), `dsp/vision_vit.c`, `hexagon-sim` `v81`/`v79`/`v85` (`libq4_dsp_skel.so` `e1d75bcc...`, `v79` `2e64d534...`, `v85` `1329c5db...`) | **`2.45x`** cycle speedup on `D=1152`: `N=256` `555,423 ->` **`226,914 pcycles`** · `N=576` `1,249,506 ->` **`510,240 pcycles`** (`v79`: `740,564 -> 302,552` / `1,666,008 -> 680,320`, `2.45x`) | `err_fp64 = 6.09e-06`, `0 B` stack, `0` spills, `VQF16=0`, `0/0/0/0/0` hazards (`v81`/`v79`/`v85` `SIM fails=0`); live `SM8850` wall bench queued next |
| **`EG-B8` · Multi-Agent `q8_0` GDN State Compaction (`B >= 4`)** | `src/` (`q4-npu` `c9537b4d...`, `libharmony_engine.so` `56891bbd...`, `JNI_COUNT=11`), `--gdn-state-q8 [auto\|on\|off]`, strictly inactive slots (`B >= 4`) | `60.00 ->` **`15.9375 MiB/slot`** (**`3.765x`**), **`-176.25 MiB`** across 4 inactive slots, **`SQNR = 44.54 dB`** / **`cos = 0.999982`** | Active on-DSP + `B=1..3` GDN `S` strictly exact FP32 (`0`-byte diff); `1,640` CPU / `1,628` host-ref / **`1,642 ASan/LSan/UBSan PASS`** |
| **`IMG-01` · Stage-1 `Qwen2_5_ViT` + `Ming-Image-0.2-Design-Layer`** | `src_img/` (`libharmony_image_engine.so` `e246dce7...`, `q4-img` `e04f6908...`), `g_cnt` `1..8`, `cap_pad_token`/`x_pad_token`, additive `nativeImageGenerateLayered` (`5` JNI exports) | **`86/86 PASS`** ASan/LSan/UBSan (`0` leaks, `0` UB), `0 B` overhead when Stage-1 vision absent | `4` frozen Play JNI exports intact, `PT_LOAD 4/4 0x4000`, `0` vendor `DT_NEEDED`, `MING_IMAGE_02_LAYER_PACK` catalog entry |
| **`AUD-02` · `50 Hz` Streaming PCM16 + Timestamped Search + `Cohere 2B` Ready** | `src_audio/` (`libharmony_audio_engine.so` `7c190a9a...`, `q4-audio` `db6d7ec8...`) + Android (`nativeSynthesizePcm16Streaming`, `10` JNI exports) | True **`50 Hz`** (`20 ms`) PCM16 streaming (`0`-ULP parity vs batch, `<= 20 ms` barge-in abort) · **`65/65 PASS`** ASan/LSan/UBSan | `aux_ctc` Forced Viterbi (`40`/`80 ms`) + VAD-energy monotonic segments; header-driven `Cohere Transcribe 2.0 (2B)` (`48L/1280d/16H/8L-dec/8x`) 16 GB Pro Pack ready |
| **`MCP-04` · Universal `2026-07-28` MCP + Pure-Go WebP & Linux/macOS Drivers** | `harmony-android` (`app-play-release.aab` `87d23a98...`, `app-sideload-release-unsigned.apk` `bb814c77...`) + `harmony_mcp` (`0959e9f1`) | Android **`518/518 Play`** + **`521/521 Sideload PASS`** (`PLAY_PERMS=11`, `FORBIDDEN_PERMS_COUNT=0`) · `harmony_mcp` **`72/72 Go tests`** (`-race` `0` races, `5/5` OS/arch builds) | OAuth 2.1 PKCE `S256` + `SEP-991` CIMD + zero-dep Custom Tabs + TOFU LAN TLS + `Cf`/`Cc` sanitizer & taint escalation + Resources/Prompts/Elicitation/Tasks + OkHttp WebSocket + pure-Go RFC 9649 VP8L WebP (`>20x` UI compression, `3/3` `ffmpeg` bit-exact) |
| **`EG-B5` + `EG-B9` · Rule-1 Real-Data Gate Kits Ready** | `hw_quant/v6/kv_tail_ceiling_gate.py` (`4eb817dd...`) & `hw_quant/dflash2_v5/{dfly2_shortlist_gate.py,pack_dfly2_q4d.py}` (`4ffb0c96...`, `ce34a294...`) | `kv_tail_ceiling_gate` **`8/8 PASS`** · `dfly2` kit **`8/8 PASS`** (`24/24` self-contained `hw_quant` suites PASS) | Real-data `V6-B` Blackwell Rule-1 gates (`GO_FP16_TAIL` & `GO_DFLY2_LONGCTX`) — BOTH passed and promoted into `v3.0.0` (see §4F below) |

### 4F. Final `v3.0.0` Promotion Wave — Wave `1K/150` + `EG-B5`/`EG-B9`..`EG-B12` + `OCR-04` + `AUD-03` + `IMG-02` (`2026-12-22`, Stock `2,112 MHz`, `0` Fallbacks)

*(All engine waves below are live-verified on physical `SM8850` silicon at stock `2,112 MHz` with `0` scalar / `0` `tile32` fallbacks, or formally verified via `CBMC 6.6.0` + Clang `21.1.8` Static Analyzer. Final `v3.0.0` certified binaries: `libq4_dsp_skel.so` `1,814,688 B` [`813523f3...`], `libq4_dsp_skel_v79.so` `1,798,336 B` [`6826d34c...`], `libq4_dsp_skel_v85.so` `1,814,848 B` [`f31675cd...`], `libq4_img_skel.so` [`09c64927...`], `libq4_img_skel_v79.so` [`84e6f6af...`], `libharmony_engine.so` `2,653,008 B` [`0c4a3f07...`, `11 Java_* / 13 total`], `q4-npu` `2,692,032 B` [`6e6e413f...`], `libharmony_ocr_engine.so` `301,992 B` [`bee0f3e7...`, `7 Java_* / 9 total`], `libharmony_audio_engine.so` `210,288 B` [`498818a6...`, `11/11` JNI], `libharmony_image_engine.so` `370,208 B` [`fb10f872...`, `5 Java_* / 7 total`], `libharmony_reflex_engine.so` `89,512 B` [`c371b947...`, `17 Java_* / 19 total`]. `harmony_mcp v1.1.0` LIVE on GitHub Releases.)*

| Track / Wave | Configuration & Artifacts | Verified `SM8850` / Formal Gate Result | Delta / Verification |
| :--- | :--- | :--- | :--- |
| **Wave `1K/150` · `P=2000` Prefill** | `V6-B AC`, `K_super=2048`, Vulkan `v2-int8`, `--spec off`, `2,112 MHz`, `0` fallbacks | **`673.2 tok/s` NPU zero-miss** (`384.8 tok/s` wall under 60% spill; `2,971 ms` compute) | **`+24.9%`** above prior `539` peak (`hc=778.9, gdn=928.8, qsa=363.3, moe_hit=560.0, lm_head=3.7, dma_wait=111.5 ms`) |
| **Wave `1K/150` · Decode + HVX QSA Fix** | `V6-B AC` + `q4_qsa_quant_q8_g64_v81` (`177.52x` sim) + lazy-`EG-B9` `W=128` FP16 tail (`cos=1.0000000`, `-11.78%` KLD / `+0.403 pp` Top1) | Code **`36.0 tok/s` zm / `24.3 tok/s` wall** (`qsa 904.7 -> 393.6 ms`) · Coupled `T=0.7` **`24.9 tok/s` zm / `18.4 tok/s` wall** (`+44.9%`, `qsa 994.0 -> 337.2 ms`) · `M=1` solo **`20.7 tok/s` zm / `15.3 tok/s` wall** (`lm_head=3.75 ms/tok`) · Arabic **`12.0 tok/s` zm / `8.6 tok/s` wall** | Cut `qsa` **`2.30×–2.95×`** live on `SM8850`; `repetition_loop_guard.py` PASS EN+AR (`0` loops) |
| **`EG-B10` · Dual-Anchor Prefix Checkpointing** | `vllm#75424` fine `FP32` (`86 MiB`) + `q8_0` coarse@1024 (`38 MiB`, `2.26×` smaller), `V6-B` `1,409`-tok Cold Sibling A (`31.74 s`) | Divergent Sibling B **`6.35 s`** (**`5.00x`** faster TTFT, **`7.56x`** less UFS I/O `60.2 -> 7.97 GB`) | Exact answer parity on live `SM8850`; `1,776/1,776` ASan/LSan/UBSan PASS |
| **`EG-B11` · Adreno `VK_QCOM_tile_memory_heap` QSA** | `llama.cpp#34784`, `4` SPIR-V 1.6 shaders (`bad_ops=0`), `--vk-qsa-tile` (opt-in, default OFF) | Live `SM8850` **`22/22 PASS`** (`tile_heap_active=1`, `cos=0.999997..1.000000`, `1.01×–1.10×` vs dev-local Vulkan) | Kept opt-in (default OFF): Hexagon `v81` HMX QSA is **`7.97×` faster** on `M=2048` prefill (`363.3 ms` vs `2,895 ms`) |
| **`EG-B12` · `CBMC 6.6.0` + Clang `21.1.8` Formal Gate** | `tests/formal/cbmc_contracts.c` + `tests/run_static_analysis_gate.sh` | **`10/10` CBMC harnesses `VERIFICATION SUCCESSFUL`** (**`18,284 checked properties`**, `0` failed) · **`3,524,285 sanitizer assertions`** `0` failed · **`62/62 C11 TUs`** `0` compile errors | `0` critical bugs; all `3` defensive hardening items closed (`src_img/`, `src_reflex/`, `dsp/`) |
| **`OCR-04` · Pure-C11 Searchable Arabic PDF 1.4** | `waraqa#26`, `src_ocr/q4_ocr_pdf.c`, `libharmony_ocr_engine.so` (`bee0f3e7...`, `9/9` JNI exports) | Live `SM8850` **`81.07 ms`** (2L `21.5 KB` PDF) · **`324.20 ms`** (30L `290 KB` PDF) · **`112/112 ASan/UBSan PASS`** | Zero-dep lossless JPEG `/DCTDecode` + `/FlateDecode` + stacked Tashkeel `/Identity-H` `/ToUnicode` `/ActualText` |
| **`AUD-03` · `Cohere Transcribe 2.0 (2B)` Pro Pack** | `cohere_transcribe_2_2b_q4q8.q4aud` (`1.192 GiB`, `11f683dd...`, Apache-2.0, LIVE on HF), `6T` CPU | Live `SM8850` **`RTF 0.3174`** (**`3.15×` RT EN**) · **`RTF 0.1827`** (**`5.47×` RT AR**) | Word-perfect EN + AR; `Audar` incremental `16`/`25`-tok `NeuCodec` + `48`-sample Hann xfade + `<= 20 ms` `nativeTtsAbort` (`11/11` JNI) |
| **`IMG-02` · `Ming` Layer & Vision-TE Pro Packs** | LIVE on HF (`MidhatN/Qwen4-35B-A3B-HexagonV81`, MIT) | `ming_image_02_layer_dit_fp8.q4img` (`5.752 GiB`, `5fa457c0...`), `ming_bailing_vit_q8g64.q4img` (`846.75 MiB`, `a4d469c6...`), `ming_bailing_te_w4g64_vision.q4img` (`10.857 GiB`, `721741de...`) | `87/87` ASan/UBSan PASS (`fb10f872...`), exact SHA-256 pinned in `ImageModelCatalog.kt` |
| **`EG-B5` · `DFly2` `Shisuiki v2` Live `SM8850` (Primary `Q4DY`)** | `V6-B AC` + `dfly2_shisuiki_v2_hc3_w4.q4d` (`HC3-4L`, `variant=2`, `232.11 MiB`, `9c66febe...`, `M=64`, `w2_lm_head=yes`, `0 B` drafter KV), `Q4_MB_FLAG_EMBD_FETCH` + HVX v81 + 8T split-K Stage-C QSA | **64t matched A/B (`--think off`):** **`AL = 4.27`** (`56%` accept), **`20.9 tok/s` wall / `31.3 tok/s` zero-miss** (`3.07 s` vs `--spec off` `14.0` w / `20.7` zm `4.58 s` → **`+49.3%` wall / `+51.2%` zm**), `df2 = 407.0 ms` / 15 steps (**`27.1 ms/step`**, `2.7×` faster vs `73.3 ms`) · **128t C11 code:** **`AL = 3.28`** (`34%`), **`15.4 tok/s` wall / `20.7 tok/s` zm** (`8.32 s`, `cache=83.0%`, `50.3 °C` vs `--spec off` `14.9` w / `19.4` zm `8.58 s`) | `scalar_fallbacks=0`, `tile32_scalar_fallbacks=0`, `errs=0`; Rule-1 `GO_DFLY2_LONGCTX` retained **`100.00% AL`** at `M=64/128` on real `16K` `8×`-sparse QSA (`+28.83%..+36.69%` modeled `32K–128K`); **recommended primary `DFly2` pack for `v3.0.0`** |
| **`EG-B5` · `DFly2` `Aktor QSA-5L` Live `SM8850` (Secondary Experimental)** | `V6-B AC` + `dfly2_aktor_qsa_5l_w4.q4d` (`QSA-5L`, `variant=1`, `193.55 MiB`, `0c92587d...`, `M=64`, `w2_lm_head=yes`, `0 B` drafter KV) | **64t smoke (`M=64`):** **`AL = 1.28`** (`4%` accept), **`5.6 tok/s` wall / `7.3 tok/s` zero-miss**, `df2 = 2504.0 ms` (`~50.1 ms/step`) | Clean load/teardown (`errs=0`, `scalar_fallbacks=0`); historical experimental receipt (removed from HF hosting; `Shisuiki v2` is the primary `v3.0.0` `DFly2` pack) |

### 4G. Official Side-by-Side Intelligence & Quality Benchmarks (`Original Upstream` vs `Shipped Harmony v3.0.0`, All 7 Modalities, `2026-12-22`)

*(100% real-model, zero-synthetic side-by-side comparison of untouched upstream Hugging Face FP16/BF16/FP32 models against exact SHA-256-verified shipped Harmony `v3.0.0` packs. Execution backends by track: **ASR / TTS / OCR / Image** run Harmony's native C11 inference binaries (`q4-audio-host`, `q4-ocr-cpu`, `q4-img-cpu`); **Core 35B LLM** dequantizes packed `.q4rm`+`.q4e2` weights through Harmony's C11 `q4_dequant_bridge` into PyTorch FP16; **Vision 27L ViT** and **Reflex `0.8B`** evaluate Python-dequantized weights in NumPy/PyTorch — see [`tools/hf_intelligence_eval/README.md`](../tools/hf_intelligence_eval/README.md). Raw JSON receipts & charts hosted on [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/blob/main/eval_results/intelligence_benchmark_v300.json).)*

| Track / Modality | Benchmark & Sample Count | Original Upstream (FP16 / BF16 / FP32) | Shipped Harmony `v3.0.0` Pack | Delta / Retention |
| :--- | :--- | :--- | :--- | :--- |
| **Track A · Core 35B LLM (Macro)** | `lm_eval 0.4.13`, 9 EN+AR tasks (`12,063` Qs, 0-shot) | `68.72%` macro (`~111 GB`) | **`68.59%` macro** (`22.74 GB`, `4.9×` smaller) | **`99.81%` retention** (`EN 98.60%`, `AR 100.73%`) |
| **Track A · English MMLU + Math/CS** | `mmlu` (`57` subj × 50 = `2,850` Qs) | `81.96%` *(CS `82.00%`, Math `73.33%`)* | **`81.44%`** *(CS **`81.00%`**, Math **`70.67%`**)* | **`99.36%` retention** (`CS 98.78%`, `Math 96.36%`) |
| **Track A · Arabic-MMLU + Math/CS** | `arabic_leaderboard_arabic_mmlu` (`57` subj × 50 = `2,850` Qs) | `61.93%` *(CS `63.50%`, Math `53.00%`)* | **`59.47%`** *(CS **`62.00%`**, Math **`49.33%`**)* | **`96.03%` retention** (`CS 97.64%`, `Math 93.08%`) |
| **Track A · Full EN & AR Suites** | `WinoGrande` (`1,267`), `ARC-C` (`1,172`), `TruthfulQA` (`817`), `INCLUDE-AR` (`552`), `AR-ARC-C` (`1,160`), `AlGhafa MSA` (`895`), `AlGhafa Dialects` (`500`) | `71.19%` / `60.67%` / `54.20%` / `66.85%` / `83.28%` / `76.42%` / `62.00%` | **`71.35%`** / **`59.64%`** / **`51.80%`** / **`67.03%`** / **`82.93%`** / **`79.44%`** / **`64.20%`** | `100.22%` / `98.31%` / `95.57%` / `100.27%` / `99.59%` / `103.95%` / `103.55%` |
| **Track A · WikiText-2 & KLD** | Full `wikitext` (`62` docs) + 420-doc KLD (`1,148,260` tok) + 26-doc Arabic KLD (`66,503` tok) | `12.2247` PPL (`0.6754` bpb) · `KL 0.000` | **`12.3656` PPL** (`0.6785` bpb) · 420-doc **`KL 0.0839`** (`90.86%` Top-1, 7-dom macro `0.0791`) · Arabic **`KL 0.1787`** (`PPL 20.74 -> 20.14`) | `+0.1410` PPL · Packed `.q4rm+.q4e2` bilingual KL gate `0.1078` (`AR 0.0753`, `91.73%` Top-1) |
| **Track B · Voice ASR (`FLEURS`)** | `google/fleurs` full test (`en_us` 647 + `ar_eg` 428 WAVs) | Nano FP16: EN `4.66%` / AR `5.05%` · 2B FP16: EN `3.64%` / AR `3.95%` | **Nano C11 (`294 MB`): EN `4.64%` / AR `6.69%`** · **2B C11 (`1.28 GB`): EN `3.58%` / AR `5.62%`** | `3.6×` / `3.2×` smaller (`EN -0.02 pp / -0.07 pp`), `0` crashes (`1,075/1,075`) |
| **Track C · Bilingual Voice TTS** | `30` EN / Gulf-Saudi / MSA utterances (independent Cohere-2B FP16 oracle) | Strict FP32: EN `2.26%`, Gulf `0.82%` (`0.16%` CER), MSA `0.00%` | **C11 Q8 (`789 MB`): EN `4.51%`** *(10/10 exact; ITN digits)*, **Gulf `1.64%` (`0.48%` CER)**, MSA `8.87%` (`2.45%` CER) | `45.26 dB` SQNR; formal upstream human Arabic MOS forthcoming |
| **Track D · Arabic OCR Pro** | `arocrbench_arabicocr` (`50` real multi-line pages / `205` lines) | FP32 ONNX (`133.2 MB`): `0.063%` base CER, `0.506%` base WER, `80.0%` exact | **C11 Q8 (`35.0 MB`): `0.069%` base CER (`+0.006 pp`)**, **`0.539%` base WER**, `78.0%` exact | **`3.80×` smaller**, strict CER `0.097% -> 0.109%` |
| **Track E · Vision ViT & Reflex `0.8B`** | `9` real images (`27L ViT`) & `7` `lm_eval` EN+AR tasks (`12,024` Qs, `Qwen3.5-0.8B`) | ViT BF16 (`893 MB`, `1.000`) · Reflex FP32 AR-MMLU `28.63%`, MMLU `51.30%` | **ViT Q8 (`480 MB`): `0.99983` mean cos (`34.87 dB` SQNR)** · **Reflex Q4RF (`334 MB`): AR-MMLU `31.58%` (`+2.95 pp`)**, MMLU `43.44%` | ViT `1.86×` smaller · Reflex `5.1×` smaller (`65,536` AR-pinned vocab; honest `-7.86 pp` EN router trade-off) |
| **Track F · Image Studio `Ming-0.2`** | `1024×1024` edit, portrait & glass physics vs BF16 DiT + BF16 TE | BF16 ref (`1.000`, ArcFace `0.9126`) | **Edit PSNR `29.93 dB` / SSIM `0.9691` / LPIPS `0.0267`**, **ArcFace `0.9127`**, Portrait `24.03 dB / 0.9254`, Glass `22.08 dB / 0.9158` | Native HarfBuzz `F=2` RTL Arabic compositing (`0.0%` CER on white-card OCR guard) |

### 4H. Release `v3.0.1` Hardening Verification — `P0-4` Idle `SM8850` `A→B→B→A` Speed Parity (`v3.0.0` vs `v3.0.1`, `2026-12-25`)

*(Idle, thermally cool, unthrottled mirrored `A (v3.0.0) → B (v3.0.1) → B (v3.0.1) → A (v3.0.0)` verification on Redmagic 11 Pro `NX809J`, Snapdragon `SM8850`, stock `2,112 MHz` Hexagon `v81` / locked `3628800/3628800/4396800` kHz Oryon CPU `scaling_max_freq` at start & end of every leg, `0%` competing compute processes. Certified `v3.0.1` commit `9c08938` binaries (`15/15` SLSA-attested ELFs: `libq4_dsp_skel.so` `1,818,848 B` [`61476417...`], `libq4_dsp_skel_v79.so` `1,802,496 B` [`3f369da3...`], `libq4_dsp_skel_v85.so` `1,819,040 B` [`7c9c1a59...`], `libq4_img_skel.so` `700,056 B` [`4cfb594a...`], `libq4_img_skel_v79.so` `695,896 B` [`2dad024b...`], `libharmony_engine.so` `2,709,600 B` [`7907f642...`], `q4-npu` `2,728,584 B` [`c7a48815...`], `libharmony_image_engine.so` `392,240 B` [`694afba9...`], `libharmony_ocr_engine.so` `314,896 B` [`fc5fca55...`], `libharmony_reflex_engine.so` `108,360 B` [`2672599c...`], `libharmony_audio_engine.so` `232,496 B` [`1474fbc5...`]; `82/82` C11 TUs `0` HIGH, `3,904,092` formal contract assertions, `2,194` C11 unit tests, `617/617` Play + `623/623` Sideload Android tests, `harmony_mcp v1.2.0`). Thermal envelopes: Batch 1 (`q4-ocr` + `q4-reflex`) battery `30.0 °C` / `cpu-0-2-1` `32.0–33.2 °C` / `nsphvx-0` `31.1–31.9 °C`; Batch 2 (`q4-audio`, `15–25 s` cooldowns) start battery `29.0–30.0 °C` / `cpu-0-2-1` `31.2–34.3 °C`; Batch 3 (`q4-npu --ram-budget-mb 8500`, `25 s` cooldown) start battery `31.0 °C` / NPU `53.0–53.4 °C` / `MemAvailable` `9.6–10.6 GB`; Batch 4 (3x/leg precision confirm) battery `31.0 °C`.)*

| Workload & Metric | A1 (`v3.0.0`) | B1 (`v3.0.1`) | B2 (`v3.0.1`) | A2 (`v3.0.0`) | `v3.0.0` Mean | `v3.0.1` Mean | Delta vs `v3.0.0` | `<= 2%` Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`q4-npu` `P=2000` Prefill** (`V6-B AC`, `A→B→B→A` Wave 1) `tok/s` | — | — | — | — | `524.84 tok/s` | **`526.24 tok/s`** | **`+0.27%`** (faster) | **PASS** |
| **`q4-npu` `DFlash2 K=8` 128t Code** (`V6-B AC`, Wave 1) `zero_miss_tok_s` (`AL`) | — | — | — | — | `44.75 tok/s` (`AL = 6.25`) | **`44.35 tok/s`** (**`AL = 6.40`**) | **`-0.89%`** | **PASS** |
| **`q4-npu` Vision ViT NPU HTP** (`qwen4_vision_q8.q4v`, `arabic_page.png`, Wave 1) `dsp_ms` | — | — | — | — | `899.65 ms` | **`873.15 ms`** | **`-2.95%`** (faster) | **PASS** |
| **`q4-npu` Equal-VRAM (`--ram-budget-mb 8500`) `P=2000`** `read_tok_s` | `523.93` | `553.71` | `549.50` | `547.42` | `535.67 tok/s` | **`551.61 tok/s`** | **`+2.97%`** (faster) | **PASS** |
| **`q4-npu` Equal-VRAM (`8500`) 32t Solo** `write_tok_s` | `15.92` | `15.56` | `15.80` | `15.85` | `15.88 tok/s` | **`15.68 tok/s`** | **`-1.29%`** | **PASS** |
| **`q4-npu` Equal-VRAM (`8500`) 32t Solo** `zero_miss_tok_s` | `23.68` | `23.46` | `23.59` | `23.62` | `23.65 tok/s` | **`23.52 tok/s`** | **`-0.53%`** | **PASS** |
| **`q4-npu` Equal-VRAM (`8500`) `dsp_prof`** `total_ms` (`hmx_ms`) | `5470.8` (`1288.8`) | `5445.1` (`1265.7`) | `5440.0` (`1278.0`) | `5447.5` (`1290.1`) | `5459.15 ms` (`1289.45`) | **`5442.55 ms`** (`1271.85`) | **`-0.30%`** (`-1.36%`) | **PASS** |
| **`q4-ocr` 2-line CPU** (`waraqa_turath_h96_q8.q4ocr`, `arabic_page.png`, 4T, `--runs 3`) `elapsed_ms` | `78.76` | `67.95` | `64.17` | `61.33` | `70.05 ms` | **`66.06 ms`** | **`-5.69%`** (faster) | **PASS** |
| **`q4-ocr` 30-line DSP** (`waraqa_turath_h96_q8.q4ocr`, `arabic_30lines_page.png`, `--dsp`, 4T, `--runs 3`) `elapsed_ms` | `631.41` | `629.39` | `632.19` | `624.83` | `628.12 ms` | **`630.79 ms`** | **`+0.43%`** | **PASS** |
| **`q4-reflex` Exact CLI** (`qwen35_0.8b_reflex_v1.q4rf`, 4T; `v300`=63t, `v301`=13t loop-guard) `decode_tok_s` | `42.74` | `45.55` | `45.98` | `40.93` | `41.84 tok/s` | **`45.77 tok/s`** | **`+9.39%`** (faster) | **PASS** |
| **`q4-reflex` Matched 63t (3x/leg, 12 runs)** (`--no-loop-guard --ignore-eos`, 4T) `decode_tok_s` | `41.41` | `53.65` | `50.19` | `41.71` | `41.56 tok/s` | **`51.92 tok/s`** | **`+24.94%`** (faster) | **PASS** |
| **`q4-reflex` Matched 63t (3x/leg, 12 runs)** `prefill+decode total_ms` | `1777.43` | `1500.08` | `1573.60` | `1766.86` | `1772.14 ms` | **`1536.84 ms`** | **`-13.28%`** (faster) | **PASS** |
| **`q4-reflex` 4-token `prefill_ms`** (Exact CLI / 3x/leg matched) | `254.89` / `255.41` | `302.86` / `296.38` | `289.78` / `298.07` | `254.11` / `254.89` | `254.50` / `255.15 ms` | `296.32` / **`297.22 ms`** | `+16.43%` / **`+16.49%`** | **FLAG (`> 2%`, see note)** |
| **`q4-audio` ASR EN** (`cohere_transcribe_2_nano_q4q8.q4aud`, `audar_en_m1.wav`, 12.10s, 6T) `elapsed_ms` (`rtf`) | `1022.20` (`0.0845`) | `1041.08` (`0.0860`) | `1040.12` (`0.0860`) | `1025.75` (`0.0848`) | `1023.98 ms` (`0.0847`) | **`1040.60 ms`** (`0.0860`) | **`+1.62%`** | **PASS** |
| **`q4-audio` ASR AR** (`cohere_transcribe_2_nano_q4q8.q4aud`, `audar_ar_msa_f1.wav`, 4.54s, 6T, 3x/leg confirm) `elapsed_ms` (`rtf`) | `392.38` (`0.0864`) | `338.52` (`0.0746`) | `400.10` (`0.0881`) | `369.74` (`0.0814`) | `381.06 ms` (`0.0839`) | **`369.31 ms`** (`0.0813`) | **`-3.08%`** (faster) | **PASS** |
| **`q4-audio` TTS AR MSA** (`audar_tts_v1_flash_neucodec_q4q8.q4aud`*, `demo_female_1`, 217c / 4.34s, 6T) `elapsed_ms` (`rtf`) | `6472.35` (`1.4913`) | `6445.12` (`1.4850`) | `6379.34` (`1.4699`) | `6572.49` (`1.5144`) | `6522.42 ms` (`1.5029`) | **`6412.23 ms`** (`1.4775`) | **`-1.69%`** (faster) | **PASS** |
| **`q4-audio` TTS AR MSA** `llm` decode rate (`Hz`) | `72.8` | `73.2` | `75.0` | `70.8` | `71.80 Hz` | **`74.10 Hz`** | **`+3.20%`** (faster) | **PASS** |
| **`q4-audio` TTS EN** (`audar_tts_v1_flash_neucodec_q4q8.q4aud`*, `demo_male_1`, 6T; `v300`=761c/15.22s, `v301`=672c/13.44s) `elapsed_ms` | `18327.04` | `16559.78` | `16885.95` | `18136.31` | `18231.68 ms` | **`16722.86 ms`** | **`-8.28%`** (faster) | **PASS** |
| **`q4-audio` TTS EN** `llm` decode rate (`Hz`) | `58.5` | `59.4` | `57.3` | `59.7` | `59.10 Hz` | **`58.35 Hz`** | **`-1.27%`** | **PASS** |
| **`q4-audio` TTS EN** `decode+codec RTF` (excl. cold prefix) / `codec ms/code` | `1.0086` / `3.07` | `0.9907` / `2.98` | `1.0237` / `3.02` | `0.9925` / `3.09` | `1.0006` / `3.08` | **`1.0072`** / `3.00` | **`+0.66%`** / `-2.71%` | **PASS** |

- **Equal-VRAM `q4-npu --ram-budget-mb 8500` invariants (identical across all 4 legs):** `budget=8500.0 MiB` (`T1=3509.5 MiB`, `T2=4928.0 MiB`, `dma_buf=8437.8 MiB`), `preloaded 7,092 warm experts`, `cache_hit_pct=81.76%`, `ufs_mb=8652.61 MB`, `ple_cache_hit_pct=2.5% (400/15607)`, `dsp_prof cmds=266 clk=2112 MHz`, `scalar_fallbacks=0`, `tile32_scalar_fallbacks=0`.
- **`q4-reflex` Rule-2 cost & behavioral note (`v3.0.0` → `v3.0.1`):** `v3.0.1` enables the repetition loop-guard by default (halting synthetic `--tokens 1,2,3,4` at `13` tokens vs `v3.0.0`'s `63`); with matched `63` tokens (`--no-loop-guard --ignore-eos`, 12-run ABBA), `v3.0.1` decode is **`+24.94%` faster** (`41.56 → 51.92 tok/s`) and total wall time is **`-13.28%` faster** (`1772.14 → 1536.84 ms`), while 4-token `prefill_ms` honestly regressed `+42 ms` (`255.15 → 297.22 ms`, `+16.49%`) and `scratch_bytes` increased `+67.27 MiB` (`3,198,016 B → 73,732,288 B`; `state_bytes` unchanged `70,534,272 B`).
- **\*`q4-audio` TTS pack & cold-prefix note:** The `P0-4` TTS A/B legs exercised the local opt-in `--llm-qtype q4_0` CLI test pack (`audar_tts_v1_flash_neucodec_q4q8.q4aud`, logged in `NG-AUDIO-AUDAR-Q4`, which is not hosted on Hugging Face; the shipped HF flagship pack is `audar_tts_v1_flash_neucodec_q8.q4aud`, `sha256:32f37891`). Under `q4q8`, `v3.0.1` deterministically emits `672` codes (`13.440 s`) vs `v3.0.0` `761` codes (`15.220 s`), dividing the fixed cold `717`-tok voice-prefix miss (`2847.0 → 3030.7 ms`, `+6.45%`) over `11.7%` shorter audio (cold-prefix-inclusive RTF `1.1979 → 1.2443`, `+3.87%`), while LLM `Hz` (`-1.27%`), codec `ms/code` (`-2.71%`), decode+codec RTF (`1.0006 → 1.0072`, `+0.66%`), and wall time (`-8.28%`) all pass.

---

## 5. 5-Layer Safety-Net Verification Checklist (`v3.0.0` Verified)

- [x] **Layer 1 (Bit-Exact Scalar Ref):** C11 host reference (`src/test_host_unit.c`, `1,798/1,798` ASan / `1,799` CPU + `src_{img,ocr,audio,reflex}/` suites = `2,115` total) & Python packers match to 0 differing uint32 bits on exact paths (incl. `-0.0` and subnormal FP16 scales).
- [x] **Layer 2 (Static Binary Auditor):** `tests/check_asm.py` (`hexagon-llvm-objdump`, `26/26` self-test PASS) enforces ELF `0x81`/`0x79`/`0x85`, `0` hazards across all `5/5` DSP ELFs, `0` inner-loop stack spills, **0 `-mhvx-ieee-fp` opcodes**, **0 `qf32` branch PHIs**, single-`vmem`-load rule, solo `vextract`, and `--max-frame-bytes 4096`.
- [x] **Layer 3 (Instruction Emulator):** `hexagon-sim --mv81`/`--mv79`/`--mv85` 0-ULP kernel parity (`fails=0`) + `libnative.a` HMX functional tests.
- [x] **Layer 4 (Silicon Timing & Formal Verification):** Live `SM8850` bit-exact parity (`0` scalar / `0` `tile32` fallbacks) + `CBMC 6.6.0` `10/10` harnesses (`18,284` properties, `0` failed) + `3,524,285` Clang sanitizer assertions + `62/62` C11 Static Analyzer TUs (`0` critical bugs).
- [x] **Layer 5 (Watchdog & Abort Safety):** `FASTRPC_USERPD_TIMEOUT` `4.0 s` ring re-entry (`NG-FASTRPC-10S-WDOG`) + DSP spin-wait `watchdog_max_pcycles` clean exit without leaking HMX/VTCM locks (`0` `rc=-13`, `0` hung sessions).
