<!--
  Copyright (c) 2026 Harmony Contributors
  SPDX-License-Identifier: Apache-2.0
-->
# Harmony Hardware & Supported Devices Matrix (`Qwen4-35B-A3B` on Snapdragon Hexagon NPU)

**Last Verified:** December 22, 2026  
**Engine Baseline:** Harmony **`v3.0.0`** (`libq4_dsp_skel.so` [`v81`] + `libq4_dsp_skel_v79.so` [`v79`] + `libq4_dsp_skel_v85.so` [`v85`, `12 MiB` VTCM], `libq4_img_skel.so` [`v81`] + `libq4_img_skel_v79.so` [`v79`], `q4-npu` / `libharmony_engine.so`, `Harmony V6-B AC` + `V5-A` + `V4` backward-compatible, optional Vulkan 1.4 INT8 CoopMat Adreno co-execution, `O_DIRECT` 20B Engram).  
**Hard Memory Policy:** **STRICTLY `>= 12 GB` RAM ONLY.** Devices with `8 GB` RAM or less are **permanently excluded** even when equipped with a Tier 1/Tier 2 Snapdragon SoC.

---

## 1. Harmony Engine Hardware Requirements (Code-Verified)

Verified directly from `dsp/build_dsp.sh`, `dsp/vtcm_mgr.c`, `src/fastrpc_bridge.c`, `src/tier2_gpu_vk.c`, and `src/android_jni.c`:

| Subsystem | Hard Minimum (`12 GB` Tier) | Recommended Flagship (`16 GB / 24 GB` Tier) | Code Anchor / Graceful Fallback |
|---|---|---|---|
| **Hexagon NPU ISA** | `v79` (`SM8750`) or `v81` (`SM8850`/`SM8845`) zero-day; `v85` (`SM8950`/`SM8975`) forward-compatible Beta; `v75`/`v73` via Tier 2 port | **`v81`** (`8×128B` HVX, `12` HW threads, `1` HMX `:deep`, `40-bit` Extended VA) — live-silicon verified on `SM8850` | `src/fastrpc_bridge.c` probes `ARCH_VER` & auto-loads `libq4_dsp_skel[_v79|_v85].so` |
| **VTCM Scratchpad** | `4 MiB` (ping-pong fallback) | **`8 MiB`** (full double-buffered VTCM Mode A/A2/B/C/D) | `dsp/vtcm_mgr.c:94-110, 203-253` auto-adapts if `< 8 MiB` granted |
| **Adreno GPU (Vulkan)** | Optional (graceful NPU+CPU fallback; `0` `libvulkan.so` `DT_NEEDED`) | **Adreno 840 / 830 / 829** (Vulkan `1.3`/`1.4`, `VK_EXT_external_memory_dma_buf`, optional `VK_QCOM_tile_memory_heap` HPM SRAM) | `src/tier2_gpu_vk.c:2278-2412` probes extensions via `dlopen` |
| **System RAM (`MemTotal`)** | **`12 GB` marketed** (`>= 10,000 MiB` / `10,485,760,000 B` runtime `MIN_REQUIRED_RAM_BYTES`, `>= 7.4 GiB` safe `lmkd` budget -> ~69% resident experts + UFS streaming) | **`16 GB` / `24 GB` marketed** (`>= 14.5 GiB` `MemTotal` -> **`100%`-RAM-resident trunk**, 2-slot in-RAM `Q4PC` LRU, optional Calibrated Top-16) | `src/android_jni.c:422`, `src/fastrpc_bridge.c:1514-1515` (`q4_parse_moe_top_k_env`) enforce `>= 14.5 GiB` guard |
| **Flash Storage (`O_DIRECT`)** | **`UFS 4.0`** (`>= 3.0 GB/s` seq, `~50K+` 4KB IOPS) + `>= 25 GB` free | **`UFS 4.1`** (`3.55 GB/s` seq) for zero-stall 20B Engram `pread64` + `Q4PC` | `src/engram_ufs.c` (`4 KiB`-aligned `O_DIRECT`) |
| **OS / FastRPC ABI** | Android 14–16 (`arm64-v8a`), `/dev/fastrpc-cdsp` Unsigned PD (`libcdsprpc.so`) | **Android 16** (16 KiB ELF `LOAD 0x4000`, `ADPF` `APerformanceHint`) | `libharmony_engine.so`: 5 public NDK `NEEDED`, `4× LOAD 0x4000` |

---

## 2. Part 1 — Snapdragon SoC Compatibility Architecture Matrix

Hexagon HTP versions and VTCM sizes are cross-verified directly against Qualcomm QNN / PyTorch ExecuTorch (`backends/qualcomm/serialization/qc_schema.py`), `ggml-org/llama.cpp` (`ggml/src/ggml-hexagon/htp/{main.c,dma-queue.h,hmx-utils.h,hmx-w8a8-utils.h}`), and Qualcomm / Wikipedia SoC silicon tables.

### 2.1 Master SoC Classification Table (Tier 1, Tier 2, Tier 3)

| Tier | Marketing Name | Silicon SKUs (`qc_schema` `socModel`) | Hexagon ISA | HVX `128B` / HW Threads | HMX Engine | VTCM | CDSP VA Cap | Adreno GPU & Vulkan | LPDDR5X Peak BW | Harmony Status & Port Effort |
|---|---|---|---|---:|---|---:|---|---|---:|---|
| **Tier 1A** | **Snapdragon 8 Elite Gen 5** | `SM8850-AC`, `SM8850-5-AC` *(7C)*, `SM8850-1-AD` *(for Galaxy)*, `SM8850-1-AB` *(V-Series 8-CU)* (`87`) | **`v81`** | `8` / `12` | `1` (Full `:deep` FP16/INT8) | **`8 MiB`** | **`40-bit` (`9+ GiB`)** | Adreno 840 (`12` CU; `8` CU on `-1-AB`), **Vulkan 1.4** + HPM | **`84.8 GB/s`** (`5300 MHz`) | **LIVE SILICON VERIFIED (`v3.0.0`)** (`libq4_dsp_skel.so` + `libq4_img_skel.so` on physical `SM8850`) |
| **Tier 1B** | **Snapdragon 8 Gen 5** *(Nov 2025)* | `SM8845` (`97`) | **`v81`** | `8` / `12` | `1` (Full `:deep` FP16/INT8/FP8) | **`8 MiB`** | **`40-bit` (`64b` virt)** | Adreno 829 (sliced), **Vulkan 1.4** | `76.8 GB/s` (`4800 MHz`) | **Zero-Day Compatible (`v81` Beta)** (`0` DSP edits — `libq4_dsp_skel.so` runs natively; Adreno 829 HPM fallback-safe; awaiting physical `SM8845` bench) |
| **Tier 1C** | **Snapdragon 8 Elite** *(Oct 2024)* | `SM8750-AB`, `SM8750-AC` *(for Galaxy)*, `SM8750-3-AB` *(7C foldable/tab)* (`69`) | **`v79`** | `6` / `8` | `1` (Full `:deep` FP16/INT8) | **`8 MiB`** | `32-bit` (`~3.5 GiB`) | Adreno 830 (`12` CU), **Vulkan 1.3/1.4** | **`84.8 GB/s`** (`5300 MHz`) | **Compiled & Sim-Verified Beta (`v79`)** (`libq4_dsp_skel_v79.so` + `libq4_img_skel_v79.so`, `check_asm` `0`-hazard & `hexagon-sim --mv79` PASS; live `SM8750` silicon bench pending) |
| **Tier 1D** | **Snapdragon 8 Elite Gen 6 / Extreme** *(Forward-Compat)* | `SM8950`, `SM8975` | **`v85`** | `8+` / `12+` | `1` (Full `:deep` FP16/INT8) | **`12 MiB`** | **`40-bit+`** | Adreno next-gen, **Vulkan 1.4** | `85+ GB/s` | **Forward-Compatible Beta (`v85`)** (`libq4_dsp_skel_v85.so` `e_flags=0x85`, `12 MiB` VTCM, `check_asm` `0`-hazard & `hexagon-sim --mv85` PASS; live silicon pending retail device verification) |
| **Tier 2** | **Snapdragon 8 Gen 3** *(Oct 2023)* | `SM8650-AB`, `SM8650-AC` *(for Galaxy)*, `SM8650-AA`, `SM8650-Q` (`57`) | **`v75`** | `4` / `6` | `1` (`HMX_v2`, `:deep`) | **`8 MiB`** | `32-bit` (`~3.5 GiB`, `HAP_mmap2`) | Adreno 750, Vulkan 1.3 | `76.8 GB/s` (`4800 MHz`) | **Minimal Port (`1–2` days):** `-mv75` skel + `4T` HVX wave split |
| **Tier 2** | **Snapdragon 8s Gen 4** *(Apr 2025)* | `SM8735` | **`v75`** | `4` / `6` | `1` (HVX + HMX) | `4–8 MiB` | `32-bit` (`~3.5 GiB`) | Adreno 825 (`2` slice / `8` core), Vulkan 1.3 | `76.8 GB/s` (`4800 MHz`) | **Minimal Port (`1–2` days):** shares `v75` skel (`vtcm_mgr.c` handles `4/8 MiB`) |
| **Tier 2** | **Snapdragon 8 Gen 2** *(Nov 2022)* | `SM8550-AB`, `SM8550-AC` *(for Galaxy)* (`43`) | **`v73`** | `4` / `6` | `1` (legacy `HMX`, `:deep`) | **`8 MiB`** | `32-bit` (`<= 2 GiB`/map `HAP_mmap`) | Adreno 740, Vulkan 1.3 | `67.2 GB/s` (`4200 MHz`) | **Minimal Port (`2–3` days):** `-mv73` + `HAP_mmap` + 16-bit 2D uDMA |
| **Tier 2** | **Snapdragon 8s Gen 3 / 7+ Gen 3** *(Mar 2024)* | `SM8635` (`68`), `SM7675-AB` (`70`) | **`v73`** | `2–4` / `4–6` | `1` (scaled HMX) | **`4 MiB`** | `32-bit` (`HAP_mmap`) | Adreno 735 / 732, Vulkan 1.3 | `67.2 GB/s` (`4200 MHz`) | **Minimal Port (`2–3` days):** shares `v73` skel + `4 MiB` VTCM ping-pong (`vtcm_mgr.c:110`) |
| **Tier 3** | **Snapdragon 8 / 8+ Gen 1 & 888** | `SM8450` (`36`), `SM8475` (`42`), `SM8350` (`30`) | `v69` / `v68` | `4` / `4` | Legacy / None (`v68`) | `8 / 4 MiB` | `32-bit` | Adreno 730 / 660 | `51.2 GB/s` (LPDDR5) | **EXCLUDED:** Legacy `v68/v69` ISA, slow `51.2 GB/s` RAM, UFS 3.1 bottleneck |
| **Tier 3** | **Snapdragon 7 Gen 4 / 6 Gen 4 & Midrange** | `SM7750`, `SM6650`, `SM7635`, `SM6450` | `v73` / `v68` | `2` / `2–4` | Cut-down / None | **`<= 2 MiB`** | `32-bit` | Adreno 722 / 810 / 710 | `<= 51.2 GB/s` | **EXCLUDED:** `<= 2 MiB` VTCM breaks VTCM staging; low RAM/UFS BW |
| **Tier 3** | **Snapdragon X Elite / X2 Elite** *(Laptops)* | `SC8380XP` (`60`), `SC8480XP` (`88`) | `v73` / `v81` | `4–8` | `1` | `8 MiB` | Windows/Linux | Adreno X1 / X2 | `135+ GB/s` | **EXCLUDED FROM ANDROID APK:** Windows/Linux ARM laptops (separate non-Android CLI target) |
| **Tier 3** | **All Non-Qualcomm Flagships** | MediaTek Dimensity `9500/9400/9300`, Exynos `2600/2500/2400`, Tensor `G5/G4`, Apple `A19/A18`, Kirin `9030/9020` | **None** | `0` | **None** | `0` | N/A | Immortalis / Xclipse / Mali / Apple | `60–85 GB/s` | **EXCLUDED:** No Hexagon cDSP / FastRPC hardware (incompatible with bare-metal Hexagon engine) |

### 2.2 Exact Engineering Delta for Tier 2 Ports (`v75` and `v73` — Verified Against `ggml-hexagon/htp/`)

1. **`Hexagon v75` Port (`SM8650` Snapdragon 8 Gen 3 + `SM8735` Snapdragon 8s Gen 4 — `~1–2` Engineering Days):**
   - `dsp/build_dsp.sh`: add `v75` case (`-mv75`, `--mv75`, `computev75`, `e_flags=0x75`, output `libq4_dsp_skel_v75.so`).
   - `dsp/q4_dsp_main.c`: guard `HAP_set_dcvs_v3_protected_bus_corners` & `HAP_set_ddr_perf_mode` behind `#if __HEXAGON_ARCH__ >= 79` (`ggml-hexagon/htp/main.c:614,781`); clamp `n_workers = 4` (`v75` has `4` 128B HVX units). `HAP_power_set_HMX_v2`, `HAP_mmap2`, and 24-bit 2D uDMA (`desc_type=9`) are **ALL already supported natively on `v75`** (`main.c:82,634`, `dma-queue.h:110,251`)!
   - `dsp/moe_fused.c`, `dsp/q4_fitq_ops.c`, `dsp/q4_matmul.c`: enable `nw == 4` fused FITQ hit-pipe & band-split paths (already cleanly refactored for `nw == 6` on `v79`!); replace any `v79+` `Q6_Vb_vasr_VhVhR_rnd_sat` with `Q6_Vb_vround_VhVh_sat` (`hmx-w8a8-utils.h:145-153`).
   - `src/fastrpc_bridge.c`: recognize `ARCH_VER & 0xFF == 0x75` and dispatch `libq4_dsp_skel_v75.so`.
2. **`Hexagon v73` Port (`SM8550` Snapdragon 8 Gen 2 + `SM8635` 8s Gen 3 + `SM7675` 7+ Gen 3 — `+1` Additional Day over `v75`):**
   - `dsp/q4_dsp_main.c`: use legacy `HAP_mmap` / `HAP_munmap` (`<= 2 GiB` per slab — `v73` lacks `HAP_mmap2`, `main.c:82-90`) and legacy `HAP_power_set_HMX` instead of `HAP_power_set_HMX_v2` (`main.c:634`).
   - `dsp/dma_engine.c`: use legacy 16-bit 2D uDMA (`desc_type=0`, `DMA_MAX_SIZE_16B`) and 1D contiguous DMA (`dma-queue.h:33,110,251,289`) instead of `desc_type=9`.
   - `dsp/vtcm_mgr.c`: already implements the `4 MiB` VTCM per-matrix ping-pong layout (`L110`) required by `SM8635` / `SM7675` (`8 MiB` full layout works natively on `SM8550`).

---

## 3. Part 2 — Exhaustive Verified Device Matrix (`>= 12 GB` and `>= 16 GB` RAM ONLY)

> **STRICT EXCLUSION RULE:** Every device listed below ships with verified **`12 GB`, `16 GB`, or `24 GB` LPDDR5X/5T RAM**. Lower `8 GB` trims (where an OEM sells one alongside 12/16 GB trims) are **excluded**. Models verified as **cancelled** (e.g., **ASUS ROG Phone 10 & Zenfone 13**, halted when ASUS exited smartphones in 2026) or **non-Snapdragon** (e.g., **Galaxy Tab S10/S11** Dimensity, **EU/KR/IN Galaxy S26/S26+** Exynos 2600, **base/Pro OPPO Find X9/X8 & vivo X300/X200** Dimensity) are explicitly excluded and documented in Section 4.

### 3.1 Tier 1A — Zero-Day Verified: Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon `v81`, Adreno 840)

#### A. `16 GB / 24 GB` RAM Recommended Flagships, Gaming Phones, Foldables & Tablets (`100%`-RAM Trunk + In-RAM `Q4PC` + Top-16)

| OEM | Device Model | Form Factor | Exact SoC SKU | Verified `>=12 GB` RAM Trims *(Bold = Recommended)* | Storage | Cooling / Sustained & Buyer Notes | Harmony Status |
|---|---|---|---|---|---|---|---|
| **Redmagic** | **Redmagic 11 Pro** (`NX809J`) | Gaming Phone | `SM8850-AC` | `12 GB`, **`16 GB`**, **`24 GB`** | UFS 4.1 Pro | Active internal fan + AquaCore liquid cooling; `2,112 MHz` zero-throttle NPU | **LIVE VERIFIED (Reference)** |
| **Redmagic** | **Redmagic 11 Pro+ / 11S Pro** | Gaming Phone | `SM8850-AC` | **`16 GB`**, **`24 GB`** | UFS 4.1 Pro | Active fan + liquid cooling; 24 GB trim offers maximum `1M` KV + Hermes headroom | **Zero-Day Supported** |
| **Nubia** | **Nubia Z80 Ultra** | Flagship Phone | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | Full-screen UDC, large VC, 7,200 mAh battery | **Zero-Day Supported** |
| **Samsung** | **Galaxy S26 Ultra** | Flagship Phone | `SM8850-1-AD` *(for Galaxy)* | `12 GB`, **`16 GB`** *(512 GB / 1 TB)* | UFS 4.1 | **100% Snapdragon worldwide** (all regions); verify Knox unsigned-PD policy (§4) | **Zero-Day Supported** *(verify Knox)* |
| **Samsung** | **Galaxy Z Fold 8 / Z Fold 8 Ultra** | Foldable (Book) | `SM8850-1-AD` *(for Galaxy)* | `12 GB`, **`16 GB`** *(1 TB)* | UFS 4.1 | **100% Snapdragon worldwide**; thin passive chassis throttles Oryon CPU before NPU | **Zero-Day Supported** *(verify Knox)* |
| **Xiaomi** | **Xiaomi 17** | Compact Flagship | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | 6.3" compact; HyperOS 3 / Android 16; watch thermal ceiling under long prefill | **Zero-Day Supported** |
| **Xiaomi** | **Xiaomi 17 Pro / 17 Pro Max** | Flagship Phone | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | Larger vapor chamber & 7,000 mAh Si-C cell; HyperOS 3 | **Zero-Day Supported** |
| **Xiaomi** | **Xiaomi 17 Ultra** | Camera Flagship | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | 6.9" flagship; top passive cooling in Xiaomi 17 lineup | **Zero-Day Supported** |
| **Redmi** | **Redmi K90 Pro Max** | Perf Flagship | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | 6.9" 2K OLED, 7,560 mAh battery; China HyperOS 3 | **Zero-Day Supported** |
| **POCO** | **POCO F8 Ultra** | Global Perf Flagship | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | Global sibling of K90 Pro Max; 6,500 mAh; Android 16 | **Zero-Day Supported** |
| **OnePlus** | **OnePlus 15** | Flagship Phone | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | 7,300 mAh Si-C battery, large VC; disable ColorOS/OxygenOS "RAM Expansion" (§4) | **Zero-Day Supported** |
| **iQOO** | **iQOO 15** | Gaming / Perf Phone | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | 7,000 mAh battery, gaming-tuned vapor chamber | **Zero-Day Supported** |
| **Realme** | **Realme GT 8 Pro** | Perf Flagship | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | 7,000 mAh battery, aggressive sustained VC cooling | **Zero-Day Supported** |
| **Honor** | **Honor Magic8 / Magic8 Pro** | Flagship Phone | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | 7,100 mAh Si-C battery; MagicOS (`afsozer` proved Honor unsigned-PD FastRPC works!) | **Zero-Day Supported** |
| **Honor** | **Honor Magic V6** | Foldable (Book) | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | Ultra-thin foldable, 6,660 mAh Si-C; clean Honor FastRPC lineage | **Zero-Day Supported** |
| **OPPO** | **OPPO Find X9 Ultra** | Camera Flagship | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | **Ultra ONLY** (base Find X9 / X9 Pro use Dimensity 9500 -> Excluded!) | **Zero-Day Supported** |
| **OPPO** | **OPPO Find N6** | Foldable (Book) | `SM8850-5-AC` *(7C)* / `-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | 7-core CPU SKU keeps full `8`-HVX `v81` NPU & `8 MiB` VTCM! | **Zero-Day Supported** |
| **vivo** | **vivo X300 Ultra** | Camera Flagship | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | **Ultra ONLY** (base X300 / X300 Pro use Dimensity 9500 -> Excluded!) | **Zero-Day Supported** |
| **Sony** | **Sony Xperia 1 VIII** | Flagship Phone | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 + microSD | Near-stock Android 16 (clean FastRPC/SELinux); microSDXC slot (keep models on internal UFS!) | **Zero-Day Supported** |
| **Lenovo** | **Legion Y700 (Gen 5 / 2026)** | Gaming Tablet (`8.8"`) | `SM8850-AC` | `12 GB`, **`16 GB`** | UFS 4.1 | Huge tablet VC + dual USB-C bypass charging + 9,000 mAh — **elite sustained NPU tablet!** | **Zero-Day Supported** |

#### B. `12 GB`-Only Trims on `SM8850` (Supported — Tight Headroom / Compact Packaging Mode)

| OEM | Device Model | Form Factor | Exact SoC SKU | Verified RAM | Storage | Critical Regional / Thermal Caveat | Harmony Status |
|---|---|---|---|---|---|---|---|
| **Samsung** | **Galaxy S26 / S26+** *(US / Canada / China / Japan ONLY!)* | Flagship Phone | `SM8850-1-AD` *(for Galaxy)* | `12 GB` | UFS 4.0/4.1 | **STRICT REGIONAL SPLIT:** EU/KR/IN/RoW S26 & S26+ ship **Exynos 2600 (Excluded!)** | **Zero-Day Supported** *(NA/CN/JP only)* |

---

### 3.2 Tier 1B — Zero-Day Compatible (`v81` Beta): Snapdragon 8 Gen 5 (`SM8845`, Hexagon `v81`, Adreno 829)

All `SM8845` devices share **`Hexagon v81` + `8 MiB` VTCM + `8` HVX + `1` HMX + 64-bit/40-bit Extended VA** (`qc_schema.py` `socModel=97`), executing `libq4_dsp_skel.so` with `0` DSP changes (Vulkan Adreno 829 HPM falls back gracefully if needed).

| OEM | Device Model | Form Factor | Exact SoC SKU | Verified `>=12 GB` RAM Trims *(Bold = Recommended)* | Storage | Notes | Harmony Status |
|---|---|---|---|---|---|---|---|
| **OnePlus** | **OnePlus 15R** *(Global)* / **OnePlus Ace 6T** *(China)* | Perf Phone | `SM8845` | `12 GB`, **`16 GB`** | UFS 4.0 / 4.1 | 7,400–8,300 mAh Si-C battery; disable RAM Expansion | **Zero-Day Beta (`v81`)** |
| **iQOO** | **iQOO 15R** | Perf Phone | `SM8845` | `12 GB`, **`16 GB`** | UFS 4.1 | 7,600 mAh battery, Android 16 | **Zero-Day Beta (`v81`)** |
| **Motorola** | **Motorola Signature** / **Edge (2026 SM8845)** | Flagship Phone | `SM8845` | `12 GB`, **`16 GB`** | UFS 4.1 | Near-stock Android 16 (clean FastRPC lineage, proven on Razr 60 Ultra) | **Zero-Day Beta (`v81`)** |
| **Realme** | **Realme Neo 8** | Gaming / Perf Phone | `SM8845` | `12 GB`, **`16 GB`** | UFS 4.0 / 4.1 | ~8,000 mAh Si-C battery | **Zero-Day Beta (`v81`)** |
| **vivo** | **vivo X300 FE** | Compact Phone | `SM8845` | `12 GB` | UFS 4.1 | 6.31" compact, `12 GB` ceiling -> Compact Packaging mode | **Zero-Day Beta (`v81`, 12 GB)** |

---

### 3.3 Tier 1C — Zero-Day Beta: Snapdragon 8 Elite (`SM8750`, Hexagon `v79`, Adreno 830)

Runs **`libq4_dsp_skel_v79.so`** (`e_flags=0x79`, `6` HVX, `8 MiB` VTCM, full Deep-HMX, `32-bit` VA `~3.5 GiB` Tier-1 + Host RAM Tier-2; compiled, `check_asm.py` `0`-hazard audited, and `hexagon-sim --mv79` verified — live `SM8750` silicon bench pending).

#### A. `16 GB / 24 GB` RAM Recommended Flagships, Gaming Phones, Foldables & Tablets

| OEM | Device Model | Form Factor | Exact SoC SKU | Verified `>=12 GB` RAM Trims *(Bold = Recommended)* | Storage | Cooling / Sustained & Provenance Notes | Harmony Status |
|---|---|---|---|---|---|---|---|
| **Redmagic** | **Redmagic 10 Pro / 10 Pro+ / 10S Pro** | Gaming Phone | `SM8750-AB` / `-AC` | `12 GB`, **`16 GB`**, **`24 GB`** | UFS 4.1 Pro | Active internal fan + liquid metal; best sustained `v79` phone | **Zero-Day Beta (`v79`)** |
| **Redmagic** | **Redmagic Astra** *(Gaming Tablet 3 Pro)* | Gaming Tablet (`9"`) | `SM8750-AB` | `12 GB`, **`16 GB`**, **`24 GB`** | UFS 4.1 Pro | Active fan + OLED; `24 GB` trim = massive Tier-2 RAM! | **Zero-Day Beta (`v79`)** |
| **ASUS** | **ASUS ROG Phone 9 / 9 Pro** | Gaming Phone | `SM8750-AB` | `12 GB`, **`16 GB`**, **`24 GB`** | UFS 4.0 | Final ROG Phone gen (ROG 10 cancelled); AeroActive Cooler; near-stock Android | **Zero-Day Beta (`v79`)** |
| **ASUS** | **ASUS Zenfone 12 Ultra** | Flagship Phone | `SM8750-AB` | `12 GB`, **`16 GB`** | UFS 4.0 | Final Zenfone gen (Zenfone 13 cancelled); clean Android | **Zero-Day Beta (`v79`)** |
| **Nubia** | **Nubia Z70 Ultra / Z70S Ultra** | Flagship Phone | `SM8750-AB` | `12 GB`, **`16 GB`**, **`24 GB`** | UFS 4.0 | Full-screen UDC; 24 GB trim available | **Zero-Day Beta (`v79`)** |
| **OnePlus** | **OnePlus 13** | Flagship Phone | `SM8750-AB` | `12 GB`, **`16 GB`**, **`24 GB`** | UFS 4.0 | 6,000 mAh Si-C; 24 GB China / 16 GB Global; disable RAM Expansion | **Zero-Day Beta (`v79`)** |
| **OnePlus** | **OnePlus Pad 3** *(Global)* / **OPPO Pad 4 Pro** *(CN)* | Flagship Tablet (`13.2"`) | `SM8750-AB` | `12 GB`, **`16 GB`** | UFS 4.0 | 12,140 mAh, massive passive thermal area | **Zero-Day Beta (`v79`)** |
| **Lenovo** | **Lenovo Legion Y700 (Gen 4 / 2025)** | Gaming Tablet (`8.8"`) | `SM8750-AB` | `12 GB`, **`16 GB`** | UFS 4.1 | Dual USB-C bypass charging, huge vapor chamber | **Zero-Day Beta (`v79`)** |
| **Xiaomi** | **Xiaomi 15 / 15 Pro / 15 Ultra** | Flagship Phone | `SM8750-AB` | `12 GB`, **`16 GB`** | UFS 4.0 | `15 Ultra` proven on bare-metal `v79` (`q4elite` / `ggml-hexagon`) | **Zero-Day Beta (`v79`)** |
| **Xiaomi** | **Xiaomi Pad 8 Pro** *(12/16 GB trims ONLY)* | Flagship Tablet (`11.2"`) | `SM8750-AB` | `12 GB`, **`16 GB`** *(exclude 8 GB!)* | UFS 4.1 | 9,200 mAh, LPDDR5T; exclude 8 GB base SKU | **Zero-Day Beta (`v79`)** |
| **Redmi / POCO** | **Redmi K80 Pro** / **POCO F7 Ultra** | Perf Flagship | `SM8750-AB` | `12 GB`, **`16 GB`** | UFS 4.0 / 4.1 | High-value `16 GB` `SM8750` options | **Zero-Day Beta (`v79`)** |
| **Xiaomi** | **Xiaomi MIX Flip 2** | Foldable (Flip) | `SM8750-AB` | `12 GB`, **`16 GB`** | UFS 4.0 | Compact flip thermal envelope; NPU stays cooler than Oryon CPU | **Zero-Day Beta (`v79`)** |
| **Samsung** | **Galaxy S25 Ultra** | Flagship Phone | `SM8750-AC` *(for Galaxy)* | `12 GB`, **`16 GB`** *(select 1 TB)* | UFS 4.0 | **100% Snapdragon worldwide**; proven `v79` FastRPC (`Nessuno6/qwen4-s25u`!) | **Zero-Day Beta (`v79`)** |
| **Samsung** | **Galaxy Z Fold 7** | Foldable (Book) | `SM8750-AC` *(for Galaxy)* | `12 GB`, **`16 GB`** *(1 TB)* | UFS 4.0 | **100% Snapdragon worldwide** | **Zero-Day Beta (`v79`)** |
| **Honor** | **Honor Magic7 / Magic7 Pro / RSR** | Flagship Phone | `SM8750-AB` | `12 GB`, **`16 GB`**, **`24 GB`** *(RSR)* | UFS 4.0 | **Unsigned-PD `v79` PROVEN** (`afsozer/hexagon-qwen4` reference device!) | **Zero-Day Beta (`v79`)** |
| **Honor** | **Honor Magic V5** | Foldable (Book) | `SM8750-AB` | `12 GB`, **`16 GB`** | UFS 4.0 | Clean Honor FastRPC lineage | **Zero-Day Beta (`v79`)** |
| **OPPO** | **OPPO Find X8 Ultra** | Camera Flagship | `SM8750-AB` | `12 GB`, **`16 GB`** | UFS 4.0 / 4.1 | **Ultra ONLY** (base Find X8 / X8 Pro use Dimensity 9400 -> Excluded!) | **Zero-Day Beta (`v79`)** |
| **OPPO** | **OPPO Find N5** | Foldable (Book) | `SM8750-3-AB` *(7C)* | **`16 GB`** | UFS 4.0 | 7-core CPU SKU retains full `6`-HVX `v79` NPU & `8 MiB` VTCM | **Zero-Day Beta (`v79`)** |
| **vivo** | **vivo X200 Ultra** | Camera Flagship | `SM8750-AB` | `12 GB`, **`16 GB`** | UFS 4.1 | **Ultra ONLY** (X200 / X200 Pro use Dimensity 9400 -> Excluded!) | **Zero-Day Beta (`v79`)** |
| **iQOO** | **iQOO 13** | Gaming / Perf Phone | `SM8750-AB` | `12 GB`, **`16 GB`** | UFS 4.0 / 4.1 | Strong gaming VC cooling | **Zero-Day Beta (`v79`)** |
| **Realme** | **Realme GT 7 Pro** | Perf Flagship | `SM8750-AB` | `12 GB`, **`16 GB`** | UFS 4.0 | 6,500 mAh global Si-C battery | **Zero-Day Beta (`v79`)** |
| **Motorola** | **Motorola Razr 60 Ultra** *(Razr Ultra 2025)* / **Razr 70 Ultra** | Foldable (Flip) | `SM8750-AB` | **`16 GB`** | UFS 4.0 | **Live `v79` HMX PROVEN** (`th0rgal`: `102.98 tok/s pp512 @ 1.70 W` on Razr 60 Ultra!) | **Zero-Day Beta (`v79`)** |

#### B. `12 GB`-Only Trims on `SM8750` (Supported — Compact Packaging Mode)

| OEM | Device Model | Form Factor | Exact SoC SKU | Verified RAM | Storage | Notes | Harmony Status |
|---|---|---|---|---|---|---|---|
| **Samsung** | **Galaxy S25 / S25+ / S25 Edge** | Flagship Phone | `SM8750-AC` *(for Galaxy)* | `12 GB` | UFS 4.0 | **100% Snapdragon worldwide** (`S25` gen dropped Exynos globally!) | **Zero-Day Beta (`v79`, 12 GB)** |
| **Sony** | **Sony Xperia 1 VII** | Flagship Phone | `SM8750-AB` | `12 GB` | UFS 4.0 + microSD | Near-stock Android; `12 GB` RAM ceiling | **Zero-Day Beta (`v79`, 12 GB)** |

---

### 3.4 Tier 2 — Minimal Adjustment (`1–3` Days Port: `-mv75` / `-mv73` Skels)

> **Target Scope:** All devices below require adding the `libq4_dsp_skel_v75.so` (`SM8650`, `SM8735`) or `libq4_dsp_skel_v73.so` (`SM8550`, `SM8635`) skeleton described in Section 2.2. Only **`12 GB`, `16 GB`, and `24 GB`** trims are listed (any `8 GB` base trim is excluded!).

#### A. `Hexagon v75` (`SM8650` Snapdragon 8 Gen 3 & `SM8735` Snapdragon 8s Gen 4 — `1–2` Days Port)

| OEM | Device Model | Form Factor | SoC SKU | Verified `>=12 GB` RAM Trims | Storage | Notes |
|---|---|---|---|---|---|---|
| **Redmagic** | **Redmagic 9 Pro / 9 Pro+ / 9S Pro** | Gaming Phone | `SM8650-AB` / `-AC` | `12 GB`, **`16 GB`**, **`24 GB`** | UFS 4.0 | Active cooling fan; `8 MiB` VTCM |
| **ASUS** | **ROG Phone 8 / 8 Pro** & **Zenfone 11 Ultra** | Gaming / Flagship | `SM8650-AB` | `12 GB`, **`16 GB`**, **`24 GB`** *(ROG 8 Pro)* | UFS 4.0 | Clean Android FastRPC |
| **OnePlus** | **OnePlus 12** & **OnePlus Pad 2** *(12 GB trim)* | Flagship / Tablet | `SM8650-AB` | `12 GB`, **`16 GB`**, **`24 GB`** *(OP12 CN)* | UFS 4.0 / 3.1 *(Pad 2)* | Note Pad 2 uses UFS 3.1 (slower Engram cold reads!) |
| **Samsung** | **Galaxy S24 Ultra** & **Galaxy Z Fold 6** | Flagship / Foldable | `SM8650-AC` | `12 GB` *(S24+/S24 NA/CN/JP only; EU Exynos 2400 excluded!)* | UFS 4.0 | `S24 Ultra` & `Z Fold 6` are 100% Snapdragon worldwide |
| **Xiaomi / Redmi** | **Xiaomi 14 / 14 Pro / 14 Ultra**, **MIX Fold 4**, **Redmi K70 Pro** | Flagship / Foldable | `SM8650-AB` | `12 GB`, **`16 GB`**, **`24 GB`** *(K70 Pro)* | UFS 4.0 | `8 MiB` VTCM |
| **Honor** | **Honor Magic6 Pro / RSR**, **Magic V3**, **MagicPad 3** | Flagship / Fold / Tab | `SM8650-AB` | `12 GB`, **`16 GB`**, **`24 GB`** *(RSR)* | UFS 4.0 | `MagicPad 3`: 13.3" 165 Hz, 12,450 mAh, up to 16 GB |
| **vivo / iQOO** | **vivo X100 Ultra**, **X Fold 3 Pro**, **X Fold 5**, **iQOO 12 / 12 Pro** | Flagship / Foldable | `SM8650-AB` | `12 GB`, **`16 GB`** | UFS 4.0 | Note `X Fold 5` uses `SM8650` (not `SM8750`)! |
| **Realme / Nubia / Sony** | **Realme GT 5 Pro**, **Nubia Z60 Ultra**, **Sony Xperia 1 VI** *(12 GB)* | Flagship | `SM8650-AB` | `12 GB`, **`16 GB`** *(GT5 Pro / Z60U)* | UFS 4.0 | `Xperia 1 VI` 12 GB trim only |
| **Lenovo** | **Legion Y700 (Gen 3 / 2024)** | Gaming Tablet (`8.8"`) | `SM8650-AB` | `12 GB`, **`16 GB`** | UFS 4.0 | Compact gaming tablet with large VC |
| **Redmi / POCO** | **Redmi Turbo 4 Pro** / **POCO F7** *(12/16 GB trims)* | Sub-Flagship | **`SM8735`** *(8s Gen 4)* | `12 GB`, **`16 GB`** | UFS 4.0 | `Adreno 825` + `v75` HTP + `76.8 GB/s` LPDDR5X |
| **iQOO / Nothing / Xiaomi / OPPO** | **iQOO Z10 Turbo Pro**, **Nothing Phone (3)**, **Xiaomi Civi 5 Pro**, **OPPO K13 Turbo Pro** | Sub-Flagship | **`SM8735`** *(8s Gen 4)* | `12 GB`, **`16 GB`** | UFS 4.0 | Shares `v75` skel; `vtcm_mgr.c` auto-handles 4/8 MiB VTCM |

#### B. `Hexagon v73` (`SM8550` Snapdragon 8 Gen 2 & `SM8635` Snapdragon 8s Gen 3 — `2–3` Days Port)

| OEM | Device Model | Form Factor | SoC SKU | Verified `>=12 GB` RAM Trims | Storage | Notes |
|---|---|---|---|---|---|---|
| **Samsung** | **Galaxy S23 Ultra**, **Z Fold 5**, **Galaxy Tab S9 / S9+ / S9 Ultra** *(12/16 GB trims ONLY!)* | Flagship / Fold / Tab | `SM8550-AC` | `12 GB`, **`16 GB`** *(Tab S9 Ultra 1 TB)* | UFS 4.0 | **Last Snapdragon flagship Galaxy Tab series** (Tab S10/S11 switched to Dimensity!) |
| **Redmagic / ASUS** | **Redmagic 8 Pro / 8S Pro**, **ROG Phone 7 / 7 Ultimate** | Gaming Phone | `SM8550-AB` / `-AC` | `12 GB`, **`16 GB`**, **`24 GB`** *(8S Pro+)* | UFS 4.0 | `8 MiB` VTCM; active/external cooling |
| **OnePlus / OPPO** | **OnePlus 11**, **OnePlus Open** / **OPPO Find N3** | Flagship / Foldable | `SM8550-AB` | `12 GB`, **`16 GB`** | UFS 4.0 | `OnePlus Open` ships 16 GB standard |
| **Xiaomi / iQOO / vivo / Motorola** | **Xiaomi 13 Pro / 13 Ultra**, **MIX Fold 3**, **Pad 6 Max 14**, **iQOO 11 / 11 Pro**, **vivo X90 Pro+ / X Fold 2**, **Edge 40 Pro** | Flagship / Fold / Tab | `SM8550-AB` | `12 GB`, **`16 GB`** | UFS 4.0 | Requires `HAP_mmap` `<= 2 GiB` slabs + 16-bit uDMA |
| **POCO / Redmi / Motorola / Realme** | **POCO F6**, **Redmi Turbo 3**, **Motorola Edge 50 Ultra**, **Realme GT 6** *(12/16 GB trims)* | Sub-Flagship | **`SM8635`** *(8s Gen 3)* | `12 GB`, **`16 GB`** | UFS 4.0 | **`4 MiB` VTCM** (`vtcm_mgr.c:110` ping-pong mode; slower prefill!) |

---

## 4. Critical Buyer Traps, OEM FastRPC/LMK Quirks & Play Console Filtering

### 4.1 Major Real-World Model & Regional Exclusion Traps
1. **Samsung Galaxy S26 / S26+ & S24 / S24+ Regional Split:** Only **North America (US/CA), China, and Japan** units carry Snapdragon (`SM8850-1-AD` / `SM8650-AC`); **Europe, Korea, India, and RoW** units ship **Exynos 2600 / 2400 (Tier 3 Excluded!)**. By contrast, **Galaxy S25 / S25+ / S25 Ultra**, **S26 Ultra**, **S24 Ultra**, and **Z Fold 6 / 7 / 8** are **100% Snapdragon worldwide**.
2. **OPPO Find X9 / X8 & vivo X300 / X200 Base/Pro Trap:** Only the **`Ultra`** flagships (`Find X9 Ultra`, `Find X8 Ultra`, `X300 Ultra`, `X200 Ultra`) use Snapdragon 8 Elite / Gen 5 (`SM8850`/`SM8750`). Base and `Pro` models use **MediaTek Dimensity 9500 / 9400 (Tier 3 Excluded!)**.
3. **Samsung Galaxy Tab S10 / S11 Exclusion:** Samsung moved Galaxy Tab S10+/Ultra and S11 series to **MediaTek Dimensity (Tier 3 Excluded!)**. For Snapdragon flagship tablets, target **Lenovo Legion Y700 (Gen 4/5)**, **Redmagic Astra**, **OnePlus Pad 3**, **OPPO Pad 4 Pro**, **Xiaomi Pad 8 Pro (12/16 GB)**, **Honor MagicPad 3**, or **Galaxy Tab S9 (12/16 GB)**.
4. **ASUS 2026 Smartphone Exit:** ASUS officially halted new smartphone releases for 2026 (**ROG Phone 10** and **Zenfone 13** were cancelled); **ROG Phone 9 / 9 Pro** and **Zenfone 12 Ultra** (`SM8750`, Tier 1C) are the final ASUS models.

### 4.2 OEM FastRPC, SELinux, ZRAM & `lmkd` Operational Quirks
- **Unsigned PD FastRPC (`/dev/fastrpc-cdsp`):** Stock Android 14–16 Snapdragon devices expose unsigned cDSP sessions (`fastrpc_shell_unsigned_3`) to standard APKs on Redmagic (`NX809J`, verified live), Honor (`Magic7 Pro`, verified by `afsozer`), Motorola (`Razr 60 Ultra`, verified by `th0rgal`), Xiaomi (`15 Ultra`, verified by `q4elite`), and Samsung (`Galaxy S25 Ultra`, verified by `Nessuno6`). However, **Samsung Knox DEFEX** and strict **Xiaomi HyperOS** security updates can selectively restrict `/dev/fastrpc-cdsp` node access or unsigned PD transitions in unprivileged `untrusted_app` contexts — Harmony MUST always run a live startup probe (`fastrpc_bridge.c:3836`) and present a clear diagnostic banner (falling back cleanly to CPU/Vulkan if `0x80000406` / `0x80000416` / `EACCES` occurs!).
- **ColorOS / OxygenOS "RAM Expansion" & Xiaomi HyperOS ZRAM Thrashing:** OEM virtual swap (zRAM/disk swap) compresses inactive anon pages under memory pressure. If FastRPC-mapped host slabs or large Tier-2 expert arenas get swapped or trigger aggressive `lmkd` (`Athena` / `AppQuickFreeze` on OnePlus/OPPO/Realme), decode latency spikes or the background `:engine` service gets killed. **Mandatory UX guidance & engine safeguards:** (1) instruct users on `12 GB` phones to **disable OEM Virtual RAM Expansion**, (2) keep Harmony's `:engine` running as an Android 16 **`dataSync` / `specialUse` Foreground Service** with `ADPF` (`APerformanceHint` `BS-A1`), and (3) enforce `MemAvailable >= 640 MiB` dynamic Tier-2 / in-RAM `Q4PC` eviction so `lmkd` never kills the process!

### 4.3 Google Play Console `>= 12 GB` / `>= 16 GB` RAM Filtering & Runtime Floor
Because Android OS `MemTotal` reports slightly below marketed RAM due to carved-out modem/DSP/camera CMA reservations, `midhatn/harmony-android` enforces the `>= 12 GB` hardware floor through **manual Play Console Device Catalog exclusions** (`play-store/DEVICE_CATALOG_TARGETING.md`) paired with an in-app runtime RAM check (no experimental `device-targeting.xml` API is used):
- **`12 GB` Minimum Tier (`MIN_REQUIRED_RAM_BYTES`):** Runtime check enforces `MIN_REQUIRED_RAM_BYTES = 10_485_760_000L` (`10,000 MiB` floor, cleanly excluding all `8 GB` devices) -> enables Compact Packaging profile (`Q4E3` Engram + `8K` KV + UFS streaming).
- **`16 GB+` Recommended Tier (`>= 14.5 GiB` runtime guard):** Enforced in `src/android_jni.c:422` and `src/fastrpc_bridge.c:1514-1515` (`q4_parse_moe_top_k_env`, `mem_total_mb >= 14500.0`) -> unlocks `100%`-RAM flagship trunk, 2-slot in-RAM `Q4PC` LRU, and optional Calibrated Top-16.
- **Play Console Device Catalog Exclusion Rule:** Exclude all devices `< 12 GB` RAM AND all non-Qualcomm SoC families (`MediaTek`, `Samsung Exynos`, `Google Tensor`, `HiSilicon`) so Play Store listings only display "Compatible" on verified Snapdragon `>= 12 GB` hardware!

---

## 5. Verified Primary Sources

1. **PyTorch ExecuTorch Qualcomm QNN `qc_schema.py` (`SM8850`, `SM8845`, `SM8750`, `SM8650`, `SM8635`, `SM8550`, `SM7675` exact `HtpArch` & VTCM MB):** https://github.com/pytorch/executorch/blob/main/backends/qualcomm/serialization/qc_schema.py
2. **`ggml-org/llama.cpp` `ggml-hexagon` (`v73`/`v75`/`v79`/`v81` HMX/DMA/VTCM/mmap ISA guards):** https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/main.c · https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/dma-queue.h · https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-w8a8-utils.h · https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/CMakeLists.txt
3. **Wikipedia — List of Qualcomm Snapdragon Systems on Chips (verified SKUs, clocks, GPUs, LPDDR5X BW):** https://en.wikipedia.org/wiki/List_of_Qualcomm_Snapdragon_systems_on_chips
4. **Android Play Console Device Targeting Configuration (`ram-min-bytes`):** https://developer.android.com/google/play/device-targeting
5. **`afsozer/hexagon-qwen4` (`MIT` — `SM8750` `v79` Magic7 Pro & `zenodante/hexagon-qwen4-v75` `4×HVX` reference):** https://github.com/afsozer/hexagon-qwen4
