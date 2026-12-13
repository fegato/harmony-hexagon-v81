# Harmony — Bare-Metal Qualcomm Hexagon v81 Engine for `Qwen4-35B-A3B`

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Target: Hexagon v81](https://img.shields.io/badge/DSP-Hexagon%20v81%20(SM8850)-red.svg)](docs/HEXAGON_V81_HMX_NOTES.md)
[![Model: Qwen4-35B-A3B](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20(55.48B)-purple.svg)](docs/QWEN4_MATH_SPEC.md)
[![Status: Harmony Wave 2 Verified](https://img.shields.io/badge/Status-arm19b%20%2B%20v42%20%7C%2011.3%20w%20%2F%2020.3%20zm%20Live-brightgreen.svg)](tests/BENCHMARK_REPORT.md)

**Harmony** is a from-scratch, zero-framework, bare-metal **C11 + Hexagon v81 VLIW/HVX/HMX + ARM64 `i8mm` + Adreno `dp4a` assembly** inference engine and hardware co-designed **`TILE32` + `FNT-i8` (`TRELLIS32`) + `FITQ 1.0` (`FITQ32`) + `Q4E2` Engram quantization toolchain** built specifically to run the full **55.48B-parameter `Qwen4-35B-A3B`** architecture (including native 27-layer ViT Vision) on a retail **unrooted 16 GB Android 16 smartphone** (Redmagic 11 Pro `NX809J`, Qualcomm Snapdragon 8 Elite Gen 5 / `SM8850`, Hexagon v81, `8.00 MiB` contiguous VTCM, UFS 4.1).

> **Companion Weights Repository:** [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81) *(public HF upload held pending final sign-off; see [`docs/HUGGINGFACE_POLICY.md`](docs/HUGGINGFACE_POLICY.md)).*
>
> **Contributors & AI Agents (All Providers):** Read [**`AGENTS.md`**](AGENTS.md) first (single source of truth; mirrored by thin pointers in `CLAUDE.md`, `GEMINI.md`, and `.github/copilot-instructions.md`), check [**`HANDOFF.md`**](HANDOFF.md) for current `2026-12-13` verified status, browse [**`ROADMAP.md`**](ROADMAP.md) & [**`docs/specs/ARM20_BEYOND_DDR_SPEC.md`**](docs/specs/ARM20_BEYOND_DDR_SPEC.md) for the Wave-3 continuation plan, and follow [**`CONTRIBUTING.md`**](CONTRIBUTING.md) before opening an Issue or PR.
>
> **Flagship Errata Report:** Read [**`BUGS_AND_SILICON_ERRATA.md`**](BUGS_AND_SILICON_ERRATA.md) for the complete, reproducible engineering catalog of **every Hexagon v81 ISA/silicon erratum, Android 16 FastRPC/kernel trap, real-weight parity bug, `O(n²)` scaling defect, and negative result** discovered and fixed on real silicon — including **`NG-ISA-11`** (reproducible `vror + vadd.qf32` `0x400000e9 -> 0x76800001 / 0x73000001` corruption across Hexagon `v79` & `v81`, even through official C intrinsics).

---

## Live Status & Verified Records (`2026-12-13`)

Every number in this repository is strictly measured on real hardware or real `Qwen4-35B-A3B` weights — **zero synthetic benchmarks, zero fabricated estimates** (full tables in [`tests/BENCHMARK_REPORT.md`](tests/BENCHMARK_REPORT.md) §15–§16):

- **Unified Wave 1 + Wave 2 Bare-Metal Engine (`arm19b_w2_full_v81.so` `a280aea7` + `q4-npu-v42` `f6a79ef1` — `30` integrated PRs + Issue `#81`):**
  - Full 40-layer trunk (`30` Gated DeltaNet + `10` QSA sparse attention, `4`-stream Hyper-Connections, Layer-1 `40.96 GB` BF16 Engram at **`0 MiB` RAM**, `256` experts top-`8` + shared expert) + native **27L ViT Vision** + Dec 7, 2026 `blk.40` **MTP** + 5-layer **`DFlash2`** (`--draft-reach-min`) + lossless `O(1)` **`SAM`** + exact DeltaNet state rollback (`rollback_max_abs_diff = 0`).
  - **All-Time Live Records (Stock `2,112 MHz` HVX, Zero Overclock):**
    - **Real C11 Coding w/ `engram_bf16.q4e` (`V3_bal_11g`, `7 GiB`, `DFlash2`):** **`10.7 tok/s` write / `19.6–20.3 tok/s` zero-miss (`9.61 tok/s/GHz`!)** at `80%` acceptance (`AL = 5.33`), 100% token-identical across `dflash2`, `dflash2 --draft-reach-min 0.1`, and `mtp d=3`.
    - **`P=512, D=64` (`V3_bal_11g`):** MTP **`11.32` write / `14.28` zm / `8.82` read** (`+28.9% / +32.2% / +37.8%` vs `arm17`); `DFlash2 + --draft-reach-min 0.1` **`9.94` write / `11.74` zm** (`+87.5% / +94.7%` vs `arm17`).
    - **E2E Multimodal Vision (`shapes_384x256 p64`, `V3_bal_11g + engram_bf16.q4e`):** **3/3 PASS** (`red square, blue circle, green rectangle`) at **`9.5` r / `11.0` w / `18.3` zm (`8.66 tok/s/GHz`)**, `100%` MTP `AL = 2.50`.
    - **27L `Q8_0` ViT Cold-Start (`golden_224.png`):** Oryon ARMv8.4 `i8mm` (`24` `smmla`) + persistent condvar `vis_pool_t` + 4× query-tiled NEON attention + Android 16 `dlopen` ADPF cut latency **`3,796.3 ms → 421.0 ms` (`9.02×`)**, `V42_BIT_EXACT = TRUE`.
    - **Live `FITQ 1.0` Silicon Bring-Up (`L00`-replicated harness):** `FITQ_EXIT = 0`, `dsp_prof = 3,112.2 ms` (**`1.21×`** vs `arm17` `3,753 ms`, `0` scalar fallbacks); full 40L `FITQ v1.0.4` (`~10.16 GiB`, 100%-RAM-fit) Gate D RCO + encode actively running on Blackwell GPU.
  - **Strict ABI, Quality & Device Tooling:**
    - `arm19b`: `0 DT_NEEDED`, `0` spills, `banned_ieee = 0`, `--strict-qf32-phi` PASS, `q4_qsa_layer_forward` stack `8,320 → 512 B`, `--ref-c` parity **`cos = 0.9999991 (5/5)`**. `q4-npu-v42`: `382/382` host unit tests PASS, exact `4 NEEDED`, `160` `smmla`.
    - `tools/q4_fastpush.py` + `tools/q4_fastrecv.c`: multi-stream TCP pusher hitting **`25.44 MB/s` (`4.17×` vs `6.1 MB/s` wireless `adb push`)** with auto-USB / wireless fallback.
    - `tools/q4_bench_norm.py`: daily-driver contention-aware benchmark normalizer (`mWakefulness`, Adreno `gpubusy`, `other_cpu_pct`, per-cluster GHz, `ΔT`, `MemAvailable` `lmkd` guard; tightened live ViT clock-drift variance `15.1% → 2.5%`).
    - `hw_quant/engram/`: `ENGRAM_PAGE4K_I8` (`Q4E2`, `21.14 GB`, `0%` straddle, `1.91×` LRU) verified on 100K real BF16 Engram rows at **`mean_cos = 0.99997925` (`SQNR = 43.785 dB`)**, `C11 == Python` (`max_abs = 0.0`).
- **Held / Honesty Notes:**
  - Public Hugging Face weights upload (`MidhatN/Qwen4-35B-A3B-HexagonV81`) is **held** pending explicit maintainer go-ahead.
  - Overclocking / thermal-ceiling sweeps remain **held** until stock-clock normalized baselines on full `V4_fitq_10g.q4rm` are sealed.

---

## Architecture Overview

| Model / Runtime Component | Specification | Residency on 16 GB `SM8850` |
| :--- | :--- | :--- |
| **Trunk (`40` layers)** | `30` Gated DeltaNet (`sigmoid(z)` gate, FP32 state `S`) + `10` QSA sparse attention (`R=4` pool indexer, `1,048,576` native ctx) + `4`-stream Hyper-Connections (`hc_count=4`) | Resident in LPDDR5X (`~1.83 GiB` dense + `lm_head` + up to `7.50 GiB` Tier-1/2 experts via 40-bit DMA) |
| **Routed MoE + Shared** | `256` routed experts (`top-8`), `1` shared expert (`sigmoid` gate), `H=2048, I=512` | Hot/warm experts via 40-bit `dma40` (`62.46 GB/s`) or Path-3 CPU `6T [2..7]` NEON (`70.19 GB/s` concurrent); cold tail via UFS 4.1 `O_DIRECT` (`3.55 GB/s` QD8) |
| **20.48B Engram / PLE (`blk.1`)** | Exact `40.96 GB` **BF16** n-gram embedding table (`16` heads, `dilation=3, k=4 -> state_len=9` conv1d, signed-sqrt gate) | **`0 MiB` RAM** — streamed over UFS 4.1 `O_DIRECT` (`0.12 ms` / 16 rows at QD16) overlapped with `blk.0` (`SlackTier`) |
| **Speculative Decoding** | Dec 7, 2026 **`blk.40` MTP** (flat `8192` `hnorm`, `--mtp-window 4096`) **+** **`RadixArk/Qwen4-35B-A3B-Dflash2`** (`5` GQA layers, `block-input` taps `[20,24,28,32,36]`, post-`lm_head` rank-256 top-16 `CandidateSelector`) | Resident (`dflash2_hvx_w4q8.q4d` = `275.7 MB`), lossless exact target verification + dynamic `HeteroSpec` `K ∈ {0,2,4,8}` |
| **KV Cache (up to `1M` ctx)** | `K8V4_G64` (`RoPE [0..63]` / `NoPE [64..255]` + `20 KiB` `kv_v_center`), `64`-tok `51.2 KB` lazy spill pages (`pos = 1,048,575` exact) | Lazy page table (`0 B` eager KV RAM) + disk spill; isolated FP16 DFlash2 ring (`~10.5 MB`) |
| **Binary Containers (`include/q4_format.h`)** | Strict C11 (`<stdint.h>` only), `4096 B` aligned headers: `.q4rm`, `.q4e`, `.q4d`, `.q4t`, `.q4p` (`0 B` pad lossless GGML SoA **+** native zero-LUT `FWHT-64` `HVX_*_G64` / `TILE32`) | Zero-copy FastRPC + `O_DIRECT` aligned |
| **Host + Offline Web UI** | Single ARM64 C11 binary (`q4-npu`, Termux / ADB) + embedded `44.9 KB` offline dark mobile SSE Web UI (`http://127.0.0.1:8080`) | `web/index.html` embedded at build time |

---

## Verified Live `SM8850` Silicon Ceilings (`NX809J`, Android 16)

All measurements recorded on idle hardware (`probe/HW_GATE_REPORT.md`, `probe/tier2_hybrid_probe.c`, `probe/dma40_qos_host.c`, `docs/SCORECARD.md`):

| Hardware Metric | Measured Value | Condition / Notes |
| :--- | :--- | :--- |
| **Hexagon v81 Topology** | `ARCH_VER=0x8081`, `12` HW threads, `8×128B` HVX, `1` HMX, **`8.00 MiB` VTCM** | Unsigned PD `rc=0x0`; turbo `2,112 MHz` core / `1,785 MHz` HMX |
| **HMX v81 FP16 `:deep` GEMM** | **`27.41 TFLOPS`** acc (`26.97T` chained `K=2048`) | `max_err = 0`; `wgt_ctrl` is 16-bit (`max K = 1024`/op) |
| **Solo 32-bit `uDMA` (`srcbypass=1`)** | **`75.36 GB/s`** DDR → VTCM (`16.1 µs` / `1.18 MiB` expert) | `512/512` byte-exact; cached `45.36 GB/s` |
| **40-bit Extended-VA `uDMA` (`desc_type=10`)** | **`7.50 GiB` simultaneous VA** (`15×512 MiB`), **`62.46 GB/s`** sustained | Mixed `2.0 GiB 32b + 5.5 GiB 40b`; dynamic `512M` map/unmap **`225.7 µs`** (`26×` faster than 32-bit `5.94 ms`) |
| **FastRPC `RPC_POLL_QOS(1000 µs)`** | **`56.0 µs` p50 RTT** (`−40%` vs `93.7 µs` default) | `10,000 µs` rejected (`rc = 0xe`, `NG-HW-16`) |
| **HVX Planar Zero-LUT vs `vgather` (8T VTCM)** | **`W4_G64→i8`: `320.0 GB/s`** · **`W3→i8`: `163.1 GB/s`** · `vgather`: `16.6–22.7 GB/s` | `vgather` scales only `1.53×` 1T→8T (`14×` slower than planar `W4`!) |
| **SM8850 Bandwidth Inversion (`CENG_bus MAX`)** | NPU `uDMA` **`75.36`** > CPU `6T [2..7]` NEON **`72.98`** > Adreno `840v2` **`61.5–66.0 GB/s`** | Concurrent `uDMA + CPU 6T` (Path 3): **`70.19 GB/s`** (`1×` DRAM); Oryon SME `0.34 TFLOPS` (**NO-GO**) |
| **UFS 4.1 `O_DIRECT` (No Page Cache)** | `4 KiB` QD16: **`528.9 MB/s`** (`0.12 ms`/16 Engram rows) · `1.18 MiB` QD8: **`3,551.4 MB/s`** | `341 µs` / cold expert |

> **Why SM8850 differs from Apple M4/M5 and AMD Strix Halo:** Desktop/laptop UMA SoCs give the iGPU `3.5×–9×` *more* memory bandwidth than the NPU. On Snapdragon `SM8850`, the hierarchy is **inverted**: Hexagon `uDMA` (`75.36 GB/s`) is the fastest master on the SoC, capturing `78–83%` of bus arbitration under contention. See [`docs/research/HARMONY_V2_MASTER_SYNTHESIS.md`](docs/research/HARMONY_V2_MASTER_SYNTHESIS.md).

---

## Harmony v1 / v2 / v3 Quantization Quality (`4,096`-Token Real BF16 Eval)

Quantized strictly from original BF16 `Qwen/Qwen4-35B-A3B` (never double-quantized) with exact BF16 Engram `engram_bf16.q4e` (`16×256` tokens across `code`, `general`, `math`, `multilingual`, `wikitext2`). **Harmony v3** introduces our clean-room HVX-native 16-bit integer tail-biting trellis codec **`FNT-i8` (`Q4_LAYOUT_HVX_TRELLIS32`, `5` MPY/128w incl. `vrmpy.b.b`)**, which matches/beats verbatim FP16 trellis at **half the HVX MPY ops** and feeds `vrmpy` + INT8 `Deep-HMX 64C` directly:

| Profile | Gen / Codec | Exact Disk Size | PPL (`BF16 = 7.9848`) | Mean KLD | Top-1 Agree | Top-5 Contain | Sure Flips (`n=1,437`) | Gate (`KLD ≤ 0.12`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`V3_max_17g` ★★★** | **v3 `FNT-i8` (`4.066b`)** | `20.361 GB` | `8.1227` | **`0.05445` (`−16.0%` vs v2)** | **`90.58%`** | **`99.61%`** | **`3` (`0.21%`)** | **PASS** |
| *`V3_max_17g` (BF16 dense abl.)* | *v3 ablation* | — | *`8.0532`* | *`0.05243`* | *`90.67%`* | *`99.61%`* | *`4` (`0.28%`)* | *(Ablation)* |
| **`V3_iq_13g` ★★** | **v3 `FNT-i8` (`3.068b`)** | `16.339 GB` | `8.1640` | **`0.11105` (`−21.2%` vs v2)** | `86.77%` | `98.83%` | `12` (`0.84%`) | **PASS** |
| **`V3_bal_11g` ★** | **v3 `FNT-i8` (`2.559b`)** | `14.290 GB` | `8.2822` | `0.17727` (`−40.5%` vs `B_safe`) | `84.06%` | `98.24%` | `12` (`0.84%`) | Compact (`>0.12`) |
| `W4_max_v2` | v2 `TILE32` (`4.283b`) | `21.234 GB` | **`8.0711`** | `0.06486` (`−4.3%` vs v1) | `89.67%` | `99.51%` | `7` (`0.49%`) | **PASS** |
| `A_iq_v2` | v2 `TILE32` (`3.268b`) | `16.790 GB` | `8.2760` | `0.14100` (`−11.8%` vs v1) | `85.67%` | `98.41%` | `17` (`1.18%`) | `FAIL (>0.12)` |
| `W4_max` | v1 `TILE32` (`4.283b`) | `21.143 GB` | `8.1490` | `0.06774` | `90.48%` | `99.41%` | `5` (`0.35%`) | **PASS** |
| `A_iq` | v1 `TILE32` (`3.268b`) | `16.613 GB` | `8.5254` | `0.15994` | `85.42%` | `98.49%` | `19` (`1.32%`) | `FAIL (>0.12)` |
| `B_safe` | v1 `TILE32` (`W2/W3`) | `13.662 GB` | `8.8597` | `0.29768` | `79.91%` | `97.05%` | `23` (`1.60%`) | Dropped |

*Highlights:* `V3_max_17g` cuts `W4_max_v2` KLD by **`−16.0%`** while being **`0.87 GB` smaller** (`code KLD = 0.01139, 98.05% top-1, 0/383 flips`; `math KLD = 0.02512, 95.12%, 0/275 flips`; `Q8_G64` dense adds only `+0.00202` KLD!). `V3_iq_13g` cuts `A_iq_v2` KLD **`−21.2%`** into the **`≤ 0.12` PASS gate** (`0/801` code+general+math flips, `0.45 GB` smaller). `V3_bal_11g` achieves **`85.5%` live RAM hit** (`9.5 GiB` `dma40`). See `hw_quant/out_v3/v3_eval_*.json` and [`hw_quant/v3/SPEC_FNT_HVX_V3.md`](hw_quant/v3/SPEC_FNT_HVX_V3.md).

---

## Decode Roofline & Current Live Stage-4 `dsp_prof` Status

Theoretical zero-miss decode ceilings computed from exact `.q4rm` active byte counts (`68.0 GB/s` DMA40 mid-band / `75.36 GB/s` solo 32-bit uDMA, `4K` ctx, `.agents/skills/inference-optimisation/scripts/ceiling.py`):

| Pack | Active Bytes / Tok | No-Spec Ceiling (`tok/s`) | `MTP-1 + W1_SIGN` (`a=1.75`) | `DFlash2 k=7` (Batched `W1_SIGN`) | Pre-Stage-4 Live | Stage-4b Live CCC |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **`W4_max`** | `3.104 GB` | `21.9 / 24.3` | `31.8 / 35.3` | `40.8` (`53.1` corr.) | `0.87–1.02 t/s` | **`C1: 1.79 t/s` (`2.87` zm)** · *Arm1–3 running* |
| **`A_iq`** | `2.284 GB` | `29.8 / 33.0` | `42.5 / 47.1` | `53.4` (`69.8` corr.) | `1.05 t/s` | **`C1: 1.82 t/s` (`2.43` zm)** · *Arm1–3 running* |
| **`IQ3_XXS`** | `2.438 GB` | `27.9 / 30.9` | `36.4 / 40.3` | — | `0.58 t/s` | **`C1: 0.51 t/s` (`0.65` zm)** |

Live Stage-4 initial `dsp_prof` breakdown (`W4_max`, `prefill=4, decode=16`, `total = 11.93 s`, exposing exact Stage-4b CCC priorities):

| Component | Live `dsp_prof` (`ms` / 16 tok) | Achieved BW (`GB/s`) | `%` of `68.0 GB/s` | Root Cause & Stage-4b CCC Arm |
| :--- | ---: | ---: | ---: | :--- |
| **`hc` (Hyper-Connections)** | `1,918 ms` | **`3.18 GB/s`** | **`4.7%`** | **Arm 1:** `663,552` 1T scalar `expf()`/tok + `2.65M` `ng_x=4` scalar `f16→f32` decodes |
| **`shared` (Shared Expert)** | `326 ms` | `6.78 GB/s` | `10.0%` | **Arm 3:** Dense `uDMA` `srcbypass=1` ping-pong into VTCM |
| **`gdn` (30L Gated DeltaNet)** | `2,483 ms` | `7.19 GB/s` | `10.6%` | **Arm 2:** 100% scalar pass-2 reading FP32 state `S` (`62.9 MB`) twice/tok (`188.7 MB`) |
| **`qsa` (10L Sparse Attn)** | `524 ms` | `9.56 GB/s` | `14.1%` | **Arm 2/3:** `K=513` min-heap (removes `2 MiB` `malloc` at 1M ctx) + dense `uDMA` |
| **`lm_head` (`561 MiB` Q8)** | `676 ms` | `12.41 GB/s` | `18.3%` | **Arm 3:** Dense `uDMA` VTCM staging + opt-in draft `W1_SIGN` shortlist (`K=2048`) |
| **`moe_miss` / `moe_hit` / `dma_wait`** | `3,902 / 196 / 187 ms` | — | — | `7.50 GiB` `dma40` pool + `MoE-CORE` profile + `Harmony v2` |

*(Offline `hexagon-sim --mv81` microkernel parity: `row_T32_W4(2048)` = `2,310 → 651` pcycles [`3.55×`, `0.0` diff] with `NG-ISA-11` + `0`-ULP non-FTZ FP16 scale decode across all `63,488` finite FP16 values.)*

---

## Separate-Tree `O(n log n)` Scaling Verification (`bench_scaling/`)

Linking real unmodified C11 runtime code against real artifacts (`tokenizer.q4t`, `expert_freq_40x256.q4p`, `W4_max.q4rm`), mirrored interleaved 9-trial medians from `1x → 2x → 4x → 8x` with GNU `ld --wrap` heap profiling ([`bench_scaling/SCALING_REPORT.md`](bench_scaling/SCALING_REPORT.md)):

- **Post-fix verification (`17 PASS / 1 WARN / 5 cache-hierarchy FAIL` — ZERO quadratic bugs remaining!):**
  - `B6c_prefix_load_growM_miss` (`4K→32K`, `M=4..32` full misses): **`53.19×` (`p=1.91`, `5.43 ms`) → `8.23×` (`p=1.01`, `0.346 ms` — `15.7×` faster, `PASS`)** via single ascending streaming SHA-256 pass (`src/prefix_cache.c`).
  - `B7b_qsa_topk_score_sort_1m` (`1M` ctx): **`7.97×` (`p=1.00`, `80.21 ms`, `mem=1.00×`, `PASS`)** — eliminated `2.00 MiB/tok` `malloc` via reused `4,128 B` fixed-516 min-heap (`dsp/qsa_attn.c`).
  - `B7c_qsa_topk_qsort_ties_1m` (`50%` ReLU `0.0f` ties): **`9.59×` (`17.46 ms`) → `3.85×` (`p=0.62`, `0.292 ms` — `59.8×` faster, `514/514` bit-exact, `PASS`)**.

---

## Repository Map

| Path | Description |
| :--- | :--- |
| [**`BUGS_AND_SILICON_ERRATA.md`**](BUGS_AND_SILICON_ERRATA.md) | Complete catalog of all Hexagon v81 ISA/silicon errata, Android 16 FastRPC traps, parity bugs, scaling defects & negative results |
| [`include/`](include/) | Strict C11 (`<stdint.h>` only) cross-ABI headers: `q4_format.h` (container ABI) & `q4_ipc.h` (`52,096 B` cacheline-disjoint ring + 40-bit VA + `LAYER_RANGE`) |
| [`dsp/`](dsp/) | Bare-metal Hexagon v81 cDSP engine (`C11` + `dsp/asm/*.S`: `hmx_gemm_v81.S`, `hvx_dequant_iq.S`, `hvx_elem_v81.S`, `0 DT_NEEDED`) |
| [`src/`](src/) | ARM64 Android/Termux host runtime (`fastrpc_bridge.c`, `expert_cache.c`, `tier2_neon.c`, `engram_ufs.c`, `kv_spill.c`, `prefix_cache.c`, `spec_decode.c`, `http_server.c`, `197` unit tests) |
| [`web/index.html`](web/index.html) | Offline mobile dark-mode SSE Web UI (`44.9 KB`, zero external CDN dependencies) |
| [`probe/`](probe/) | Standalone live SM8850 hardware characterization probes (`HW_GATE_REPORT.md`, `tier2_hybrid_probe.c`, `dma40_qos_*`) |
| [`hw_quant/`](hw_quant/) | Co-designed `FWHT-64` / `TILE32` quantization spec (`SPEC_HVX_QUANT.md`), dual-V100 GPTQ v1/v2 scripts, reference C codec & verified JSON eval reports |
| [`tools/`](tools/) | Lossless GGML/HF packers (`pack_qwen4.c`, `pack_engram.c`, `pack_dflash2.py`, `export_tokenizer.py`), golden extractor & fast USB-C receiver (`q4_recv.c`, `39.0 MB/s`) |
| [`tests/`](tests/) | Static ELF/VLIW hazard auditor (`check_asm.py` incl. `NG-ISA-11`), Sybil CCC gate (`ccc_gate.py`), format verifier, parity & preset tests |
| [`bench_scaling/`](bench_scaling/) | Separate-tree `O(n log n)` `1x → 8x` scaling benchmark suite, `results.json` & `SCALING_REPORT.md` |
| [`docs/`](docs/) | [`plan_dag.md`](docs/plan_dag.md) (`make-no-mistakes` 3-level DAG), [`QWEN4_MATH_SPEC.md`](docs/QWEN4_MATH_SPEC.md), [`HEXAGON_V81_HMX_NOTES.md`](docs/HEXAGON_V81_HMX_NOTES.md), [`PACK_FORMAT_SPEC.md`](docs/PACK_FORMAT_SPEC.md), [`NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md), [`SCORECARD.md`](docs/SCORECARD.md) |
| **`docs/research/`** | **13 deep-research surveys (~850+ KiB):** Apple MLX/ANE, AMD Strix XDNA2, Mixed-IC UMA, Bare-Metal ASM, Co-Designed Quants, Qwen4 PRs, Android 16 OS, Master Synthesis, Sybil `inference-optimisation-skill` & `3090-USB`, `tqllm` `TQT/FNT`, Tri-Engine Quant v3, `SM8850` Tri-Engine ASM, Beyond-DDR Decoding (Dec 2026) |
| [`.agents/skills/inference-optimisation/`](.agents/skills/inference-optimisation/) | Patched **MIT** `sybil-solutions/inference-optimisation-skill` (7 upstream PR fixes + SM8850 `ceiling.py` JSON configs) |

---

## Quickstart (Build & Run)

### 1. Build Toolchain
Requires Qualcomm Hexagon SDK `6.7.0.0` (`HEXAGON_Tools 21.0.04`) and Android NDK `r29` (e.g. `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`):

```bash
# 1) Build bare-metal Hexagon v81 cDSP skeleton (0 DT_NEEDED)
bash dsp/build_dsp.sh

# 2) Run mandatory static ELF/VLIW hazard audit (incl. NG-ISA-11 detector)
python3 tests/check_asm.py --docker --strict-needed --strict-qf32-phi --max-frame-bytes 16384 dsp/build/libq4_dsp_skel.so

# 3) Build ARM64 host runtime + host unit tests (strict -MMD -MP header deps)
bash src/build_host.sh
```

### 2. Run on Redmagic 11 Pro (`SM8850`, Android 16)
Push `src/build/q4-npu`, `dsp/build/libq4_dsp_skel.so`, and packed weights (`.q4rm`, `engram_bf16.q4e`, `dflash2_hvx_w4q8.q4d`, `tokenizer.q4t`, `expert_freq_40x256.q4p`) to `/data/local/tmp/q4/` (avoid `/sdcard` FUSE for `O_DIRECT`):

```bash
export ADSP_LIBRARY_PATH="/data/local/tmp/q4;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp"

# CLI single-prompt decode (40-bit extended-VA DMA + expert frequency profile)
./q4-npu \
  --model qwen4_rm11_W4_max.q4rm \
  --engram engram_bf16.q4e \
  --dflash2 dflash2_hvx_w4q8.q4d \
  --tokenizer tokenizer.q4t \
  --expert-profile expert_freq_40x256.q4p \
  --tier2-mode dma40 \
  --kv-fmt auto \
  --spec auto \
  --think low \
  --mtp-window 4096 \
  --prompt "Explain why Snapdragon SM8850 exhibits bandwidth inversion vs desktop UMA SoCs."

# Local offline mobile SSE Web UI (http://127.0.0.1:8080)
./q4-npu --model qwen4_rm11_W4_max.q4rm --engram engram_bf16.q4e --tokenizer tokenizer.q4t \
  --tier2-mode dma40 --serve --host 127.0.0.1 --port 8080
```

### 3. Live Plan DAG Viewer & Scaling Suite
```bash
# Run standalone O(n log n) 1x -> 8x scaling suite (Linux/WSL2)
bash bench_scaling/build_and_run.sh

# Smoke-test SM8850 roofline ceiling calculator
python3 .agents/skills/inference-optimisation/scripts/ceiling.py \
  .agents/skills/inference-optimisation/examples/ceiling-sm8850-w4max.json
```

---

## Licensing & Attribution

- **Harmony Engine, Quantization Scripts, Probes, Specs & Research:** [Apache License 2.0](LICENSE) — see [NOTICE](NOTICE) for full attributions and clean-room boundaries.
- **`.agents/skills/inference-optimisation/`:** Patched derivative of [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) under the **MIT License** (verbatim license preserved inside that directory).
- **Upstream Model Weights (not stored in this repo):** `Qwen/Qwen4-35B-A3B`, `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, and `RadixArk/Qwen4-35B-A3B-Dflash2` remain subject to their respective Apache-2.0 licenses.
- All code in this repository is strictly free of GPL/AGPL/LGPL, CC-BY-NC, and proprietary third-party code (see license blocklist in `docs/research/HARMONY_V2_MASTER_SYNTHESIS.md` §5).
