# Harmony v2 Master Synthesis — Cross-SoC Research, Ranked Upgrades & License Gate

> **Executive Summary:** Synthesizes all **7 deep-research surveys** completed on `2026-12-08` (**`613 KiB`** total, `>400` canonical HTTPS URLs, `>140` papers/arXiv IDs, `>130` GitHub repos, `>200` PRs/issues) plus live **Redmagic 11 Pro (`SM8850`, Hexagon v81, Android 16)** silicon measurements (`#25`, `#62`, `#71`, `#91`, `#97`, `#104`) and completed **`Harmony v1` BF16-evaluated quant packs** (`#117`).
> **Scope:** Grounded strictly in verified primary sources and real-silicon measurements. Unmeasured end-to-end speedups are explicitly tagged `[ESTIMATED / GATE PENDING]` and require live ABBA verification before shipping.

### Source Survey Index

| # | Survey File | Size | Primary Scope | Coverage |
| :---: | :--- | ---: | :--- | :--- |
| 1 | [APPLE_MLX_ANE_SURVEY_2026.md](file:///d:/AI/qwen4-rm11-npu/docs/research/APPLE_MLX_ANE_SURVEY_2026.md) | `79.7 KB` | Apple M4/M5, MLX, Metal 4 NAX, ANE, SSD MoE | 39 repos, 33 PRs/issues, 11 arXiv papers |
| 2 | [AMD_STRIX_XDNA2_SURVEY_2026.md](file:///d:/AI/qwen4-rm11-npu/docs/research/AMD_STRIX_XDNA2_SURVEY_2026.md) | `73.9 KB` | AMD Strix Halo/Point, XDNA 2 (`AIE2P`), FastFlowLM, RDNA 3.5 | 28 software entries, 9 `llama.cpp` PRs, 7 papers |
| 3 | [MIXED_IC_UNIFIED_MEM_2026.md](file:///d:/AI/qwen4-rm11-npu/docs/research/MIXED_IC_UNIFIED_MEM_2026.md) | `72.9 KB` | Intel LNL/ARL/PTL, MediaTek D9500, NVIDIA GB10/Thor/GB200, OS/sched | 56 papers (53 arXiv + OSDI'26), 31 repos |
| 4 | [BARE_METAL_ASM_ENGINES_2026.md](file:///d:/AI/qwen4-rm11-npu/docs/research/BARE_METAL_ASM_ENGINES_2026.md) | `83.2 KB` | Hexagon v81 `ggml-hexagon`, HVX/HMX/uDMA ASM, CPU/GPU ASM | 24 repos, 40+ PRs, 3 papers, 87 URLs |
| 5 | [CO_DESIGNED_QUANT_FORMATS_2026.md](file:///d:/AI/qwen4-rm11-npu/docs/research/CO_DESIGNED_QUANT_FORMATS_2026.md) | `116.4 KB` | Sub-4-bit PTQ/QAT, GPTQ/QEP/Qronos/GSQ/RCO, KV quant, entropy | 61-row license matrix (`75+` methods), 70 arXiv IDs, 54 repos |
| 6 | [QWEN4_ECOSYSTEM_PRS_2026.md](file:///d:/AI/qwen4-rm11-npu/docs/research/QWEN4_ECOSYSTEM_PRS_2026.md) | `95.4 KB` | `Qwen4-35B-A3B` PRs, GDN, QSA, Engram, MTP, DFlash2, quants | 21 repos, 18+ HF repos, 175 PR URLs, 223 URLs |
| 7 | [ANDROID_OS_OPTIMIZATIONS_2026.md](file:///d:/AI/qwen4-rm11-npu/docs/research/ANDROID_OS_OPTIMIZATIONS_2026.md) | `91.8 KB` | Android 16 / Linux `6.12.38` GKI, FastRPC, F2FS, UFS 4.1, `lmkd` | 35 external sources, 7 arXiv papers, `[T1..T4]` tiers |
| *Ref* | [HYPER_INFERENCE_RESEARCH_2026.md](file:///d:/AI/qwen4-rm11-npu/docs/HYPER_INFERENCE_RESEARCH_2026.md) | — | `NVIDIA/hyperflare-inference` `v0.7.1`, prefix cache, 64-tok KV | Already shipped into Stage-3b (`#83`/`#84`/`#89`) |

---

## 1. Cross-SoC Unified-Memory Architecture & The SM8850 Bandwidth Inversion

Every single-pool LPDDR5X SoC obeys the same hardware law: **concurrent multi-IC execution does NOT expand the shared DRAM bus — it avoids *copy amplification* (or increases prefill compute when compute-bound).** Only two-pool coherent systems (`GH200`/`GB200`, `900 GB/s` NVLink-C2C bridging LPDDR5X to HBM3e) genuinely increase aggregate bandwidth during offload.

| Platform / SoC | Node | Primary NPU / Matrix Engine | Integrated GPU | CPU Matrix / SIMD | Shared RAM Pool & Peak / Eff. BW | Flash / Storage | Dominant Decode Engine |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qualcomm `SM8850` (Redmagic 11 Pro)** *(measured live)* | 3 nm | **Hexagon v81** (`12T`, `8×128B HVX`, `8 MiB` VTCM, **`27.41 TFLOPS`** FP16 HMX, `3.50 GiB` 32b VA cap) | Adreno 840v2 (`61.5–66.0 GB/s` burst under `CENG_bus MAX`) | Oryon Gen 3 (`6T [2..7]` NEON **`69.7–73.0 GB/s`**; SME `0.34T` NO-GO) | 16 GB LPDDR5X: **`75.36 GB/s` solo uDMA** (`70.19` 2-way, `68.26` 3-way) | UFS 4.1 2-lane: **`3.55 GB/s`** 1.18M QD8; **`528.9 MB/s`** 4K QD16 | **NPU `uDMA` (`75.36`)** + CPU `6T` for T2 overflow (`70.19`) |
| **Qualcomm Snapdragon X2 Elite** (`X2E-96-100`) | 3 nm | Hexagon v81 (`80–85 TOPS` INT8) | Adreno X2 | Oryon Gen 3 | LPDDR5X-9523 `128/192b`: **`152 / 228 GB/s`** | PCIe Gen4 NVMe | NPU / hybrid |
| **Apple M4 Max** *(note: M4 Ultra never shipped)* | N3E | 16C ANE (`~119 GB/s` wt-stream) | 32–40C (`simdgroup_matrix`; FP8 emulated `0.94×`!) | 14–16C / SME2 | Up to 128 GB: **`410 / 546 GB/s`** (`~480` STREAM) | NVMe (`~6 GB/s`) | **GPU (`4.6×` > ANE)** |
| **Apple M5 Pro / Max / Ultra** *(Sep 2026)* | N3P Fusion | 16C / 32C ANE (`130–143 GB/s` fused wt-stream; `~24 GB/s` standalone acts!) | Per-Core **NAX** (`~70T` FP16 on Max; `~4×` prefill vs M4) | 18C / 36C / SME2 | Up to 512 GB: **`307 / 460–614 / 1,228 GB/s`** | NVMe (`~6+ GB/s`) | **GPU + NAX (`4–9×` > ANE)** |
| **AMD Strix Halo** (`Ryzen AI Max`) | 4 nm | **XDNA 2 (`AIE2P`)**: Infinity Fabric capped at **`~62.7 GB/s`** (`47–57` eff.) | **RDNA 3.5 (`gfx1151`)**: **`~215 GB/s`** eff. | Zen 5 (AVX-512) | Up to 128 GB LPDDR5X `256b`: **`256 GB/s`** | PCIe Gen4/5 NVMe | **iGPU (`~3.8×` > NPU!)** |
| **Intel Lunar / Panther Lake** | N3B / 18A | NPU 4 (`40–48T`) / **NPU 5 (`50T`)** | Xe2 Arc 140V / **Xe3 Arc B390 (`120T` XMX)** | Lion Cove / Skymont | `128b` LPDDR5X: **`136.5 / 153.6 GB/s`** (`115–125` eff.) | PCIe Gen4/5 NVMe | **iGPU** (or `OpenVINO HETERO`) |
| **NVIDIA DGX Spark (`GB10`) / Jetson Thor (`T5000`)** | 3 nm / 4N | Blackwell Tensor Cores (`1,000 / 2,070` sparse FP4 TFLOPS) | Integrated Blackwell (`sm_121` / `sm_110`) | Grace ARM | 128 GB LPDDR5X `256b`: **`273 GB/s`** | Gen5 NVMe (`+200G` CX-7 on GB10) | **Unified GPU** (`Hyperflare`) |
| **MediaTek Dimensity 9500** | N3P | **NPU 990** dual-NPU + CiM (`100 TOPS`, native BitNet `1.58b`) | Mali-G1 Ultra MC12 | Armv9 | `64b` LPDDR5X-10667: **`85.3 GB/s`** theo. (`10 MB` SLC) | **4-lane UFS 4.1** (`2×` seq. BW!) | **NPU 990** |

### Why The Bandwidth Inversion Matters
- **Desktop/Laptop UMA (Apple M4/M5, AMD Strix Halo, Intel LNL/PTL):** The GPU owns `3.5×–9×` *more* memory bandwidth than the NPU (`215` vs `~57 GB/s` on Strix Halo leaves XDNA 2 tiles `97.6–99.2%` idle on decode; `614` vs `~143 GB/s` on M5 Max). That is why AMD OGA / FastFlowLM patterns use *NPU-prefill + iGPU-decode*.
- **Snapdragon `SM8850` is INVERTED:** **`NPU uDMA srcbypass=1` (`75.36 GB/s`) > `Oryon CPU 6T NEON` (`72.98 GB/s`) > `Adreno 840v2` (`65.95 GB/s` burst, `61.5–62.3` sustained)!** Moreover, under 2-way contention, hardware QoS assigns **`78–83%`** of the bus to Hexagon `uDMA` (`58.13 + 12.05 = 70.19 GB/s`).
  - Therefore **NPU-only `uDMA` is optimal for every weight addressable by Hexagon.**
  - **Path 3 (CPU `6T [2..7]` NEON `vdotq_s32`) exists *solely* to bypass the `3.50 GiB` 32-bit DSP VA wall without `3×` DRAM copy amplification** — already confirmed **`1.60×` faster live on SM8850** (`#104`: `6.136 s` vs `9.836 s` copy on `seq4`).
  - **Game-changer discovered in Survey #4:** If **40-bit `v81` User-DMA (`desc_type = 10`)** works inside our SM8850 unsigned PD, **Hexagon `uDMA` itself can stream all `7.5–12.0 GiB` of resident RAM at full `75.36 GB/s`**, retiring even the `-6.9%` contention penalty (`70.19 → 75.36 GB/s`) AND enabling `M≥8` HMX access to Tier-2 experts with **zero copies**!

---

## 2. Ranked Top-15 Harmony v2 Upgrades

### Tier A — Immediate Live Silicon Probes (`P0-v2`, Run Before Writing Stage-4 Code)

| Rank | Upgrade | Primary Source & License | Measured / Projected Impact | Target Files | Risk / ABI |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **40-bit `v81` User-DMA `desc_type = 10` (`HAP_MEM_FLAGS_EXTENDED_MAP`)** — use `dma_descriptor_2d` with `desc_type=10`, `src_upper:8`/`dst_upper:8`, `nrows=1`, `row_size=size` (`≤15 MiB`) since 1D desc is 32-bit only! | `ggml-hexagon` `htp/dma-queue.h` & `main.c` (`MIT`, clean-room) | **Breaks `3.50 GiB` DSP VA wall up to 1 TiB!** Eliminates Tier-2 CPU windowing/contention (`70.19 → 75.36 GB/s` `+7.4%` + HMX access to ALL warm RAM experts `[ESTIMATED]`). *(Note: `#25` saw `HAP_mmap_get` return `0x80000414` on `EXTENDED` — probe `HAP_mem_request(HAP_MEM_FLAGS_EXTENDED_MAP)` specifically!)* | `probe/`, `dsp/dma_engine.c`, `src/fastrpc_bridge.c` | Zero ABI break (`uint64_t dsp_vaddr` already 64-bit!) |
| **2** | **Pre-launch Android 16 RAM Sweep (`[T2]`)** — `am kill-all`, `send-trim-memory COMPLETE`, `max_phantom_processes=2147483647`, `deviceidle whitelist` | AOSP / Android 16 (`#115`) | Lifts `MemAvailable` `~9.15 → 11.0–12.2 GiB` (**`+1.5–2.8 GiB` = `~1,280–2,400` extra warm experts**, cutting cold UFS misses dramatically `[ESTIMATED]`) + stops Phantom Process `SIGKILL`. | `src/termux_launch.sh` / launch script | Zero code/ABI risk; unrooted ADB/Shizuku |
| **3** | **FastRPC QoS & Poll Mode (`[T1]`)** — `DSPRPC_CONTROL_LATENCY` (`RPC_PM_QOS=100 µs`) + `FASTRPC_POLL_MODE` | Qualcomm FastRPC SDK (`#115`) | Cuts FastRPC RTT `~25–100 µs → <10–15 µs` (critical for `4.0 s` slice re-entry & `Q4_OP_INIT`/short bursts `[ESTIMATED]`). | `probe/`, `src/fastrpc_bridge.c` | Zero ABI risk; probe fault-free first |

### Tier B — Lossless Engine Stage-4 Upgrades (Zero Intelligence Loss)

| Rank | Upgrade | Primary Source & License | Measured / Projected Impact | Target Files | Intel Risk |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **4** | **DMA / Cache Ordering Hardening** — `64 B` stride for `Q6_dccleaninva_A` (`v73+` L1D line = `64 B`, stepping `128 B` skips odd lines!), `release(%0):at` before `dmstart`/`dmlink`, `vmem(...):scatter_release` after `vgather`/`vscatter`, `pause(#255)` + `qurt_hvx_unlock()` before `qurt_futex_wait()`, `timeout=0` on `HAP_compute_res_attr_set_vtcm_param_v2` | `llama.cpp` `hex-utils.h:598`, `dma-queue.h:117`, `hvx-base.h:520` (`MIT`); `tvm v0.19.0` (`Apache-2.0`) | Prevents silent half-line cache-flush corruption, out-of-order DMA races, and VTCM acquire hangs. | `dsp/dma_engine.c`, `dsp/q4_dsp_main.c`, `dsp/asm/` | None (correctness fix) |
| **5** | **Chunked WY Gated DeltaNet Prefill on Deep-HMX (`27.41 TFLOPS`)** — fused `(I+A)^-1` solve + WY + recurrence w/ `exp2` & FP32 `U` (`1.66 MiB` for 8 heads @ `BT=64` in 8 MiB VTCM) | `llama.cpp#33831` (`MIT`), `fla#2031–#2034` (`MIT`) | **`+19.4%`** HMX prefill on `llama.cpp`; cuts recurrent state `S` DRAM traffic **`32×–64×`** during prefill `[ESTIMATED]`. | `dsp/deltanet_hmx.c`, `dsp/asm/hmx_gemm_v81.S` | None (`FP32` acc) |
| **6** | **Fused `gate + up + SwiGLU` in VTCM (`ZMLX` style) + Few-Row `K=8` Tiles + `Deep-HMX 64C` INT8 (`ub*b`)** | `Hmbown/ZMLX` (`MIT`), `llama.cpp#32582` (`MIT`) | `ZMLX` **`+7.9–8.8%`** MoE decode (eliminates double `x_in` load & intermediate DDR write); `#32582` **`+47.5%` pp / `+10.5%` tg** on SM8850 S26+! | `dsp/moe_fused.c`, `dsp/asm/hmx_gemm_v81.S` | None (verify `u8>=1` clamp `#171`) |
| **7** | **`TileWeave` Compact `I32` QSA Masks + Indexer Bypass (`n_kv <= 2048`) + `F8_E4M3` Indexer Keys** | `llama.cpp#34018`, `#33007`, `#33873`, `#33912` (`MIT`) | Avoids `1.2–2.4 GiB` dense F16 masks blowing `3.50 GiB` VA at 32K–64K ctx; removes indexer overhead entirely for short `<=2048` ctx. | `dsp/qsa_attn.c` | None (`#33873` exact) |
| **8** | **`SlackTier` `t=0` Async Engram Prefetch + Deferred Gather Before `blk.1` + Optional 64–256 MiB 4-Way Zipf Cache** *(2-hit admission, bigram bias; note `Q8_0`/`FP8 E4M3` option gives `1.9×` density)* | `SlackTier` `arXiv:2611.13413`, `llama.cpp#34015`, `#33976` (`MIT`) | Hides `~100%` of `0.12 ms` decode Engram latency behind `blk.0`; `30–60%` fewer prefill reads via LBA sort; **`74–84%`** coding-agent hit rate if cache enabled. | `src/engram_ufs.c`, `src/fastrpc_bridge.c` | None (BF16 exact) |
| **9** | **`MoE-CORE` Non-Uniform Entropy-Weighted Tier-1 VA Budgets + `DALI` Promotion Threshold (`R >= 7–18`)** *(skip if Rank #1 40-bit DMA merges T1+T2!)* | `MoE-CORE` `arXiv:2610.01950`, `DALI` `arXiv:2602.03495`, `llama.cpp#30966` (`MIT`) | **`+5–15%`** T1 hit rate at fixed `3.50 GiB` VA (`~0.8–1.2 ms/tok` saved per `+10%` shift); stops wasteful `48 µs` T2→T1 copy thrashing (`never` offload T1 hit to CPU!). | `src/expert_cache.c` | None |
| **10** | **`HeteroSpec` Entropy-Gated Dynamic `DFlash2` `K ∈ {0,2,4,8}` + Hybrid `DMTP` (`MTP T1` Anchor)** | `HeteroSpec` `arXiv:2505.13254`, `DMTP` `arXiv:2611.37561` (`Apache-2.0`, `sglang#55468`), `vllm#44420` | Prevents `K=8` from exploding unique T2 experts `144 → 750` (`5.2×`) on uncertain tokens; `DMTP` adds **`+14.4–35.6%` AL** (`+17.1–23.8%` tok/s on GPU `[TEST A/B]`). Pair w/ draft `lm_head` shortlist `top-2048+` (`98.05%` R@1, `#117`). | `src/spec_decode.c`, `dsp/spec_draft.c` | None (lossless verify!) |
| **11** | **16-Copy `516 B`-Skewed VTCM LUT (`4 B` skew, `~8.3 KB`) for *Legacy `IQ3_XXS` Baseline Only*** | `llama.cpp#33407` (`MIT`, merged Dec 1, 2026) | Cuts colliding `vgather` lanes `~48 → ~3`; **`+9.1–17.2%` 1-core TG** (`+1.3–13.1%` 4-core) — ensures fair `IQ3_XXS` A/B baseline without touching zero-LUT `TILE32`! | `dsp/asm/hvx_dequant_iq.S` | None (bit-exact) |
| **12** | **Tier-2 `2 MiB` `MADV_HUGEPAGE` + Cached Tier-1 Slots + Native `F2FS` `FS_NOCOMP_FL` + `Sereno` UI Yield Points** | `ANDROID_OS_OPTIMIZATIONS_2026.md` (`#115`), `Sereno` OSDI'26 | `16×–512×` TLB reach on Tier-2 NEON; faster Tier-1 bounce `memcpy`; eliminates F2FS compression overhead; cuts foreground UI jank up to `92.6%` under NPU `78–83%` NoC priority. | `src/fastrpc_bridge.c`, `src/expert_cache.c` | None |

### Tier C — Harmony Quant v2 Roadmap (0 ABI Break — Cuts KLD by `~45–55%`!)

Grounded in completed **`Harmony v1` `eval_report.json` (`#117`)**: `W4_max` **PASSED** (`0.06774` mean KLD, `90.48%` top-1, `99.41%` top-5, `0.35%` sure-flip, `0/801` flips on code+math+general), while `A_iq` (`0.15994` KLD, beats `omko-ai QNN 0.189` / `IQ2_S 0.171`) and `B_safe` (`0.29768` KLD) exceeded the strict `<= 0.12` gate. Survey #5 pinpointed the **exact 3 causes** — all fixable with **zero `.q4rm` v1 ABI change**:

| Rank | Quant v2 Lever | Root Cause in Harmony v1 (`#113` / `#117`) | Target KLD / Quality Impact `[ESTIMATED]` | License Hygiene |
| :---: | :--- | :--- | :--- | :--- |
| **13** | **Batched Full-Correlated `globalH` Scale Refit on ALL 32.21B Routed Experts** | `ws1_run_harmony.py` called `refit_scales_global_h` **only** on dense (`L508/L533`) & `lm_head` (`L1016`) — **skipped `93.3%` of trunk** (`L664/L725`)! | Free `0 B / 0 ops` gain via `8×8` SPD (`down`) + `32×32` SPD (`gate/up`) solve w/ per-row 0-regression guard. | Clean-room `Apache-2.0` |
| **14** | **Router-Conditioned $g_{t,e}^2$-Weighted Per-Expert `H_gu^{(e)}` + `QEP`/`Qronos` Cross-Layer Compensation** | (a) Pooled `H_gu` caused `W4_max`'s **`5.9×` `multilingual` KLD spike** (`0.1121` vs `code 0.0190`, `4/5` sure flips); (b) monotonic drift `L0→L24` (`W4_max` `0.9997→0.9702`, cliffs at `L12, L13, L17, L21–24, L36`). | Pair w/ Gram-only `MagR` (`2406.00800`), `GSQ` (`2604.18556`), `DWQ` offline scale tuning, `SINQ` (`2509.22944`) for `n_e<64`, and restoring `A_iq`'s `458 MB` dense+`lm_head` cut via `RCO`: **`W4_max` `0.0677 → ~0.032–0.043 (<0.045)`**, **`A_iq` (`15.1 GB`) `0.1599 → ~0.068–0.088 (<0.090)`**! | `QEP` `MIT`, `Qronos` `BSD-3`, `MagR` `MIT`, `GSQ`/`RCO` `Apache-2.0`. *(Rebuild v2 calib strictly from permissive datasets — avoid `no_robots` `CC-BY-NC-4.0`!)* |
| **15** | **Experimental Sub-3b & 1M KV Candidates (`TEST` via Real KL Gate Only):** (a) LUT-free **`S40` `2.50 bpw`** (`{-4,-1,+1,+4}` + dual `UE4M3`, **2 `vmux` ops, 0 `vgather`!**); (b) **`TurboQuant` (`2504.19874`) + 1-bit `QJL` (`2406.03482`)** KV for `256K–1M` ctx | Asymmetric `S40` `gate/up` (`2.50b`) + `down` (`3.25–3.50b`) = `2.75 bpw` (`+54.5%` T1 VA expert density vs `W4`); `K8V4` uses `~7.97 GiB` at 1M ctx. | **MUST pass strict `KLD <= 0.12` on real `Qwen4-35B-A3B` before shipping!** **BAN `BF16-RTN` & naive `INT8` on GDN state `S`** (`Lost in Rounding` `2611.12127` — 30L state is only `30 MiB` FP16 / `60 MiB` FP32!). | `ROCmFPX` `MIT`; clean-room `Apache-2.0` |

> **Hardware-Check Note on `lm_head` 1-Bit Shortlist (`#117`):** Real `n=512` `x_final` checks measured `top-1024 R@1 = 96.48%` (`R@16 = 88.16%`), `top-2048 = 98.05%`, `top-4096 = 98.44%` (`< 99%` lossless threshold at `1024`). Keep **opt-in for draft heads only** with `K >= 2048` (never replace exact target verification `lm_head`!). Also check `FEAT_I8MM` (`smmla` `2×2`) + `ldnp` + `sevl;wfe` on Oryon `6T [2..7]` for `K=4..8` Tier-2 verify (`#112`).

---

## 3. Android 16 OS Optimization Playbook (`NX809J`, Linux `6.12.38` GKI)

| Tier | Privilege / Reversible? | Actions | Concrete Effect |
| :---: | :--- | :--- | :--- |
| **`[T1]`** | User UI / App API (100% reversible, no root) | Enable **Charge Separation** (bypass battery heat), set **24,000 RPM AquaCore Fan** to Max, **disable RedMagic Extended RAM** (flash swap); `posix_memalign(2 MiB)` + `MADV_HUGEPAGE` on Tier-2; `RPCMEM_FLAG_CACHED` + `DMA_BUF_IOCTL_SYNC` on Tier-1 bounce; `FS_NOCOMP_FL` + `fallocate()` on F2FS packs; probe `DSPRPC_CONTROL_LATENCY=100µs` + `FASTRPC_POLL_MODE`. | Prevents `30–50%` sustained thermal throttle & flash-swap contention against `40.96 GB` Engram; `16×–512×` TLB reach; cuts FastRPC RTT `<15 µs`. |
| **`[T2]`** | Unrooted ADB / Shizuku + `rish` (reboot resets) | Pre-launch `am kill-all` + `am send-trim-memory ... COMPLETE`; `device_config put activity_manager max_phantom_processes 2147483647`; `dumpsys deviceidle whitelist +...`; execute from `/data/local/tmp` via Shizuku `rish` (no `/sdcard` FUSE!). | **`+1.5–2.8 GiB` `MemAvailable` (`9.15 → 11.0–12.2 GiB`)**; prevents Phantom Process `SIGKILL` & Doze freeze in `--serve`. |
| **`[T3]`** | Rooted only *(note: retail `NX809J` locks `fastboot flashing unlock` — no exploits!)* | `mTHP` (`64 kB` `contpte` + `2 MiB` `madvise`); `F2FS_IOC_DEFRAGMENT` + `F2FS_IOC_SET_PIN_FILE` (`CAP_SYS_ADMIN`); `/sys/kernel/fan/fan_speed_level=5`; `ufshc/clkscale_enable=0`; `bus_dcvs/{DDR,LLCC}/*/min_freq`; isolate background `cpuset 0-1`; `oom_score_adj=-500`. | Eliminates clock-ramp jitter & physical LBA fragmentation; `~12.2–13.1 GiB` usable RAM. |
| **`[T4]`** | Custom kernel only | **UFS 4.1 HPB** full L2P pinning (`40.96 GB / 4 KiB × 8 B = ~80 MB` DRAM for Engram!) + **MCQ `poll_queues >= 1`**. | Eliminates `~90%+` FTL double-NAND-read misses on random 4 KB Engram (`+35–45%` vendor/LWN random-read gain). |

---

## 4. 11-Bug Qwen4 Cross-Engine Audit Checklist (`B1–B11`) vs. Harmony Status

Inspected directly against current `dsp/` and `src/` codebases (as of `#114` / `2026-12-08`):

| ID | Bug / Subtlety | Upstream Source | Harmony File(s) | Harmony Status | Required Action / Evidence |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **B1** | `blk.40.nextn.hnorm` is **single flat 8192-dim RMSNorm**, NOT `4×2048` (HF `transformers` disagrees!) | `llama.cpp#33778` | `dsp/spec_draft.c:74,102` | **FIXED** | Defaults to flat 8192-dim; toggled only via `MTP_HNORM_PER_STR` flag. *(Re-confirm live `seq4` MTP `cos=0.98889` `#104` was catch-up pos=3 vs pos=0 fixture!)* |
| **B2** | `DFlash2` taps MUST be **`block-input` (`attn_mix`) of `[20,24,28,32,36]`**, NOT 4-stream mean (`+113%` struct decode) | `llama.cpp#33879`, `Strata#8806` | `dsp/q4_engine.c:1101-1187` | **FIXED** | Defaults to `Q4_DF_TAP_BLOCK_INPUT`, reads `df_hdr->tap_style`; verified `100.0%` greedy AL (`#117`). |
| **B3** | `DFlash2` `GroupedDynamicCausalConv` OOB/pad bug on **short blocks (`L < 8`)** | `z-lab/dflash#180` | `dsp/spec_draft.c` | **VERIFY** | Add unit test for `L = 1..7` (`h[-1] = 0`) near `max_tokens` / context edge. |
| **B4** | Sparse QSA **empty/all-masked tile `NaN`** & **`n_pools % 32 != 0`** tail edge case | `sglang#56346`, `ik_llama#3105` | `dsp/qsa_attn.c` | **VERIFY** | Audit `t ∈ {4, 15, 2051, 2060}` (`floor((t+1)/4)`) and guard `-inf` softmax tiles against `0/0 NaN`. |
| **B5** | GDN replay **DMA FIFO ordering**, missing `1/sqrt(128)` readout scale, `exp(G_i-G_j)` upper-triangle overflow | `llama.cpp#33831`, `mlx-lm#1798`, `fla#1980/#2029` | `dsp/deltanet_hmx.c` | **VERIFY** | Scalar path verified `cos=1.000000000` live (`#97`) & `0`-diff rollback (`#81`); enforce upper-triangle mask & `release(%0):at` fences in chunked WY prefill! |
| **B6** | Spec decode must **commit turn-final `<|im_end|>`** & scan EOS **only over `0..n_accepted`** | `LiteRT-LM#3439`, `z-lab/dflash#109` | `src/spec_decode.c`, `src/sampler.c` | **VERIFY** | Audit rejected tail cannot falsely trigger stop, and accepted `<|im_end|>` updates KV/GDN before next turn. |
| **B7** | **Greedy batch-split divergence** (`-ub` invariance) & **stable tie-break** in DFlash2 top-16 selector | `llama.cpp#33751`, `sglang#56278` | `dsp/deltanet_hmx.c`, `dsp/spec_draft.c` | **VERIFY** | Add `prefill(64)` vs `2×prefill(32)` KL/bit-parity check + deterministic lowest-token-ID tie-break. |
| **B8** | **Thinking-off amnesia**, preserved-thinking narration loop, empty `\n` tool param | HF `#121/#123`, `Strata#8534`, `llama.cpp#33752` | `src/cli_main.c:70`, `src/tokenizer.c`, `src/sampler.c` | **OPEN** | CLI defaults `--think high` (avoids `off` amnesia); consider `low` default for mobile latency, add `--thinking-budget` auto-`</think>` + `--presence-penalty 1.5`, test empty `\n` tool args. |
| **B9** | **Never repack `ple_conv1d`**; charge QSA `index-K` (`32 B/tok/L`) in 1M KV budget | `ik_llama#3107`, `TRT-LLM#23386` | `include/q4_format.h`, `src/kv_spill.c` | **FIXED / VERIFY** | `ple_conv1d` kept unpacked `F32` (`d=3, state_len=9`, **FIXED**); verify `kv_spill.c` includes `k_idx` (`32 B/tok/L`) in 1M RAM budget. |
| **B10** | Never quantize **DFlash2 KV ring** to target `K8V4`/`NVFP4`; isolate block pools | `vllm#72096/#72024` | `dsp/spec_draft.c:345` | **FIXED** | Dedicated `uint16_t* df_kv_ring_vaddr` (`kRing=2064`, FP16, `~10.5 MB`), isolated from `qsa_k/v_vaddr`. |
| **B11** | Checkpoint restore must clear stale GDN state + snapshot **sampler RNG** + PLE 3-gram window | `llama.cpp#27624/#33379` | `src/prefix_cache.c` | **FIXED / OPEN** | KV + 30 GDN `S`/conv + dilated-9 PLE + Engram 3-gram window **FIXED** (`#89`); add sampler PRNG state snapshot (**OPEN**). |

---

## 5. Unified Clean-Room License Blocklist (DO NOT COPY CODE!)

Harmony ships strictly under **Apache-2.0** (compatible clean-room references: `Apache-2.0`, `MIT`, `BSD-3-Clause` — e.g. `llama.cpp`, `Strata`, `vLLM`, `SGLang`, `ROCm/FastFlowLM v1.0.15 flm-dev-kit`, `Hmbown/ZMLX`, `ROCmFPX`, `qualcomm/hexagon-mlir`, `qualcomm/QHLHub`, `google/XNNPACK`, `apache/tvm v0.19.0`, `amd/Quark`, `ModelCloud/GPTQModel` core, `QEP`, `Qronos`, `MagR`, `GSQ`/`RCO`, `Piggy12/Qwen4-35B-A3B-dmtp`, `bstnxbt/dflash-mlx`).

**Hard Blocklist — NEVER copy, adapt, or vendor source code from:**

| Category | License / Issue | Blocked Repositories / Assets |
| :--- | :--- | :--- |
| **Copyleft (GPL / AGPL / LGPL)** | `GPL-2.0` / `GPL-3.0` / `AGPL-3.0` / `LGPL-2.1` | `QuIP#`, `QTIP` (`GPL-3.0`), `Pixfanthav/Kengine` (`GPL-3.0`), `timoheimonen/macOS-memory-benchmark` (`GPL-3.0+`), `GPTQModel` **Swordfish kernel** (`AGPL-3.0`), `amd/xdna-driver` (`GPL-2.0`), `artlite-project/artlite` (`LGPL-2.1`). |
| **Non-Commercial** | `CC-BY-NC-4.0` / `PolyForm-NC-1.0` | `SpinQuant` (`CC-BY-NC-4.0`), `kyuz0` vLLM FP8 helpers (`PolyForm Noncommercial 1.0`), `no_robots` dataset (`CC-BY-NC-4.0` — replace in Harmony Quant v2 calibration; note derived `gostar77` Grams carry `Apache-2.0`). |
| **Proprietary / Custom** | Custom / Closed | `omko-ai/Qwen4-35B-A3B-QNN` (`OOML v1.0`), `modular/modular` **MAX** runtime (proprietary MAX License; Mojo itself is `Apache-2.0 LLVM-exc`), `basecompute/baseRT` (proprietary binary), `rknn-llm` (closed blob). |
| **No `LICENSE` File** | All rights reserved by default | `danveloper/flash-moe`, `gorroai/flash-moe`, `HallerPatrick/fla-mlx`, `haozixu/htp-ops-lib`, `GPTAQ` Yale repo, `BitMoD`, `DartQuant`, `SliM-LLM`, `MoEQuant`, `MC-MoE`, `MoE-I2`, `KVTuner`. *(Re-implement published paper equations clean-room only; audit `tayoun/flash-moe` MIT fork provenance before citing code!)* |

---

## 6. Verified Hard NO-GOs (Do Not Re-Attempt)

Consolidated from all 7 surveys (complements the on-device hardware entries `NG-ISA-01..10`, `NG-HW-01..15`, `NG-ODIR-DMABUF`, `NG-FASTRPC-10S-WDOG` in [NO_GO_GRAVEYARD.md](file:///d:/AI/qwen4-rm11-npu/docs/NO_GO_GRAVEYARD.md)):

| Item | Why Hard NO-GO | Evidence / Source |
| :--- | :--- | :--- |
| **`DFloat11` (`2504.11651`) on `Q8/W4/W3/W2`** | Post-`FWHT-64` symbol entropies (`~7.62/8`, `3.687/4`, `2.783/3`, `1.908/2`) cap lossless savings at **`4.6–7.8%`** — too small to pay Huffman decode overhead. *(Flash-only candidate for `engram_bf16.q4e`: `40.96 → ~28.7 GB`.)* | Survey #5 (`#113`) |
| **`BF16-RTN` / naive `INT8` on GDN state `S`** | Rounding bias causes **thinking-length explosion** on hybrid linear attention; entire 30L `Qwen4` state is only **`30 MiB` FP16 / `60 MiB` FP32**! | `Lost in Rounding` `2611.12127` (`#113`) |
| **`FastFlowLM` `Q4NX` layout (`5.00 bpw`)** | `32×256, g=32` w/ `bf16` scale + offset = **`5,120 B` (`+17.6%` DRAM bytes)** vs symmetric `W4_G64` (`4.25 bpw`). | Survey #2 (`#109`) |
| **OGA-style NPU-prefill / iGPU-decode split** | Designed for Strix Halo (`iGPU 215 > NPU 57 GB/s`); **inverted** on SM8850 (`uDMA 75.36 > Adreno 65.95 GB/s` + `100.6 µs/lyr` OpenCL RTT). | Surveys #2 & #3 (`#109`, `#62`) |
| **`io_uring` DMA-BUF `IORING_OP_READ_FIXED`** | Landed upstream only for **Linux 7.4 (NVMe-only)** — absent on Android 16 `6.12.38` GKI. Also Zygote seccomp kills app/Termux `io_uring` w/ `SIGSYS` (probe under shell UID 2000 only). | Survey #7 (`#115`) |
| **`AHardwareBuffer` / `memfd+udmabuf` for `O_DIRECT`** | `AHardwareBuffer` wraps the same `VM_PFNMAP` heap (`EFAULT`); `udmabuf` is SELinux-blocked and saves at most `0.09 ms/exp` (`<1–2%`). | Survey #7 (`#115`) |
| **AVF `pKVM` Linux Terminal for NPU inference** | Zero Hexagon CDSP FastRPC passthrough inside AVF guest VMs. | Survey #7 (`#115`) |
| **Lossy expert-dropping spec decode (`MoE-Spec` `2602.16052`, `BuddyMoE` `2511.10054`)** | Breaks exact target verification guarantee (violates intelligence-first priority). Use lossless `HeteroSpec` dynamic `K` throttling instead. | Survey #3 (`#111`) |
| **Blanket 2-bit routed experts (`B_safe` / `Profile C`)** | Confirmed **`0.29768` KLD** (`B_safe`, fails `<=0.12` gate, `#117`); `flash-moe` reports blanket 2-bit breaks JSON tool calling (`\name\`). Ship **`W4_max` (`0.06774` KLD)** as primary! | `#117`, `#72` |
| **`tinygrad` DSP / `Halide` Hexagon for HMX** | `tinygrad DSP=1` caps at `v65`, `Halide` at `v68` — zero HMX v81 support. | Survey #4 (`#112`) |
| **Silent-fallback hardware features without perf CI** | `Rigel` (`2606.12765`) FP8 emulated `0.94×`, `llama.cpp#26547` KleidiAI silent NEON fallback, `llama.cpp#27473` inert Metal 4 compile — always track `scalar_fallback_count` & real-throughput gates! | Survey #1 (`#110`) |

---

## 7. Recommended Execution Sequence (Post Stage-1 Live Green)

1. **Immediate (today, live on phone):** Finish `#103` + `NG-FASTRPC-10S-WDOG` live parity & ABBA on `qwen4_iq3xxs.q4rm`, **push `qwen4_rm11_W4_max.q4rm` (`0.06774` KLD PASS, `#117`) over USB-C**, and run our first full-speed zero-`vgather` `TILE32` + Path-3 ABBA!
2. **Parallel P0-v2 Silicon Probe (`15 min`):** Test **`desc_type = 10` 40-bit `uDMA` (`HAP_MEM_FLAGS_EXTENDED_MAP`)**, FastRPC QoS (`100 µs` / `POLL_MODE`), and `[T2]` `am kill-all` (`+1.5–2.8 GiB` warm RAM).
3. **Stage-4 Engine Sprint:** Land `64 B` flush stride + `release(%0):at`, WY HMX GDN prefill (`#33831`), `ZMLX` fused `gate+up+SwiGLU`, `TileWeave` compact QSA masks + `n_kv <= 2048` bypass, `SlackTier` deferred Engram prefetch, `HeteroSpec` dynamic `K`, and close `B3–B8`/`B11` audit items.
4. **Harmony Quant v2 Pass (optional upgrade after v1 HF publish):** Add batched `globalH` refit on all 10,240 experts + router-conditioned per-expert `H_gu^{(e)}` (permissive calib corpus) + `QEP`/`Qronos` cross-layer compensation targeting **`W4_max < 0.045` KLD** and **`A_iq < 0.090` KLD** with **0 ABI break**.
