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

## 2. Pack Artifact Inventory & Lossless / Quality Gates

| Pack File | Format / Profile | Exact Disk Size | Resident RAM Budget | `max_abs_diff` vs Source | KLD vs BF16 | `Divergence-300@32` | SHA-256 (prefix) | Status |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `qwen4_iq3xxs.q4rm` | `GSQ-RCO IQ3_XXS` + `blk.40` MTP | `15,527,690,240 B` *(provisional `#18`; resync to final `q4_format.h`)* | `~1.83 GiB` dense+lm + `~5.8 GiB` exp cache | `0.0` (verified `#18`) | Ref (`100.2%` RCO) | `TBD` | `TBD` (post-resync) | Header resync pending |
| `engram_bf16.q4e` | `BF16` (`4KB` hdr + payload) | `40,960,921,600 B` | **`0 MiB`** (`O_DIRECT`) | `0.0` (4,096 rows, `#18`) | `0.0000` (exact) | — | Matches HF GGUF | Header resync pending |
| `engram_iq4nl.q4e` *(opt)* | `IQ4_NL` (`72 B/row`) | `~11.52 GB` | **`0 MiB`** (`O_DIRECT`) | N/A | `TBD` | — | `TBD` | Optional |
| `dflash2_q8.q4d` | `Q8_0` (`268M` + codebooks) | `420,192,256 B` *(prov `#18`)* | `~401 MiB` (or `~272 MiB` w/ `O_DIRECT` CB) | `cos=0.999925` (7/7 tok match) | `TBD` | — | `1231cf73...` | Header resync pending |
| `dflash2_q4.q4d` | `Q4_0` | `222,666,752 B` *(prov `#18`)* | `~212 MiB` | `cos=0.982032` | `TBD` | — | `70d572d6...` | Header resync pending |
| `tokenizer.q4t` | Binary Qwen4 BPE (`248,320` / `247,587`) | `5,807,872 B` *(prov `#18`)* | `~5.5 MiB` | 28/28 exact | — | — | `67139f61...` | Header resync pending |
| `qwen4_hvx_a.q4rm` *(Colab)* | `Q4-RM11-HVX` Profile A (`~3.00 bpw` exp) | `TBD` (~13.4–13.6 GB) | `~1.6–1.8 GiB` + `~6.0–6.2 GiB` cache | N/A (from BF16) | `TBD` | `TBD` | `TBD` | Planned |
| `qwen4_hvx_b.q4rm` *(Colab)* | `Q4-RM11-HVX` Profile B (`~2.60 bpw` exp) | `TBD` (~11.8–12.0 GB) | `~1.5–1.8 GiB` + `~6.1–6.3 GiB` cache | N/A (from BF16) | `TBD` | `TBD` | `TBD` | Planned |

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

## 3. Staged Shipping Gates & Rollback Tags

| Stage | Scope | Mandatory Gate | Rollback Git Tag | Status |
| :---: | :--- | :--- | :---: | :---: |
| **Stage 0** | Specs + cross-ABI C11 headers + golden fixtures + HW probe | Dual-compiler `-std=c11 -Wall -Wextra -Werror -pedantic` PASS; SM8850 HW gate complete | `TBD` | Headers DONE (`#22`); HW gate in flight |
| **Stage 1** | Scalar C ref packer + fallback dequant + basic GEMVs + **real-model intelligence eval** | Layer-by-layer parity (`cos >= 0.9999` F32/IQ), 0-byte-diff GDN rollback, manual check of eval prompts (incl. `thinking=off` & math formatting) | `TBD` | Pending |
| **Stage 2** | Bare-metal HVX `.S` dequant/GEMV + fused Deep-HMX prefill mainloop | All 5 safety-net layers PASS (`check_asm.py`, `hexagon-sim`, **live NOP-perturbation SHA-256 bit-exact check**, `<1s` watchdog); ABBA win vs Stage 1 | `TBD` | Pending |
| **Stage 3** | Fused decode (`gate+up+SwiGLU+down` in VTCM, QKV+gate, 1-tile double-buffer) + `MTP-1/2` + `DFlash2` + optional 1-bit `lm_head` shortlist / `K8V4` / GPU or SME hetero | End-to-end ABBA win across `ctx ∈ {128, 512, 1780, 4096}`, needle `COBALT-FALCON-7492` PASS, zero `lmkd` kills, sustained thermal run | `TBD` | Pending |

---

## 4. End-to-End On-Device Benchmark Matrix (ABBA Interleaved)

| Stage / Pack | Spec Mode | Context | Cache Hit % | Prefill (`tok/s`) | Decode Zero-Miss (`tok/s`) | Decode End-to-End (`tok/s`) | Spec Accept Len (AL) | Engram UFS (`ms/tok`) | Peak RSS (`GiB`) | Temp (`°C`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Stage 1 (`IQ3_XXS`) | `off` | `128` | `TBD` | `TBD` | `TBD` | `TBD` | `1.00` | `TBD` | `TBD` | `TBD` | — |
| Stage 2 (`IQ3_XXS`) | `off` | `512` | `TBD` | `TBD` | `TBD` | `TBD` | `1.00` | `TBD` | `TBD` | `TBD` | — |
| Stage 3 (`IQ3_XXS`) | `mtp` (`n=1..2`) | `512` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | — |
| Stage 3 (`IQ3_XXS`) | `dflash2` (`B=8`) | `512` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | — |
| Stage 3 (`IQ3_XXS`) | `auto` | `1780` (needle) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `COBALT-FALCON-7492` |
| Stage 3 (`IQ3_XXS`) | `auto` | `4096` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | — |
| Stage 3 (`Q4-RM11-HVX`) | `mtp` | `512` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | — |
| Stage 3 (`Q4-RM11-HVX`) | `dflash2` | `512` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | — |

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

---

## 5. 5-Layer Safety-Net Verification Checklist

- [ ] **Layer 1 (Bit-Exact Scalar Ref):** C ref matches `Strata/dequant.cpp` & Python ref to 0 differing uint32 bits (incl. `-0.0` and subnormal FP16 scales).
- [ ] **Layer 2 (Static Binary Auditor):** `tests/check_asm.py` (`hexagon-llvm-objdump`) enforces ELF `0x81`, hw loops, 0 inner-loop stack spills, **0 `-mhvx-ieee-fp` opcodes**, **0 `qf32` branch PHIs**, single-`vmem`-load rule, solo `vextract`.
- [ ] **Layer 3 (Instruction Emulator):** `hexagon-sim --mv81` 0-ULP kernel parity (`fails=0`) + `libnative.a` HMX functional tests.
- [ ] **Layer 4 (Conservative-Timing Perturbation Test on SM8850):** Re-assemble `.S` kernels with conservative NOP/barrier padding; assert **bit-exact SHA-256 identical output** vs aggressive VLIW build on real silicon.
- [ ] **Layer 5 (Watchdog & Abort Safety):** Inject simulated host stall on `miss_mb` and verify DSP exits cleanly with `Q4_ERR_WATCHDOG` / `Q4_ERR_TIMEOUT` in `< 1.0 s` without leaking HMX/VTCM locks.
