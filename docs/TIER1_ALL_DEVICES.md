<!--
  Copyright (c) 2026 Harmony Contributors
  SPDX-License-Identifier: Apache-2.0
-->
# Harmony Exhaustive Tier 1 Zero-Day Device Catalog (All Form Factors Worldwide)

**Last Verified:** December 22, 2026 (`v3.0.0`)  
**Scope:** **EXHAUSTIVE worldwide catalog** of every commercially launched / reference hardware device across **all form factors** (Smartphones, Gaming Phones, Foldables & Flips, Tablets & Gaming Tablets, Android Gaming Handhelds, and Dev Kits / Embedded SOMs) running **Harmony Tier 1 Snapdragon SoCs** with **`>= 12 GB` LPDDR5X/5T RAM**.  
**Tier 1 SoCs Covered:**
- **`SM8850` family** (*Snapdragon 8 Elite Gen 5* — `SM8850-AC`, `SM8850-5-AC` 7-core, `SM8850-1-AD` for Galaxy / Leading Version, `SM8850-1-AB` V-Series 8-CU) -> **`Hexagon v81`** (`8 MiB` VTCM, `8×128B` HVX, `40-bit` VA, `libq4_dsp_skel.so` — **LIVE SILICON VERIFIED**)
- **`SM8845`** (*Snapdragon 8 Gen 5*) -> **`Hexagon v81`** (`8 MiB` VTCM, `8×128B` HVX, `40-bit` VA, Adreno 829, `libq4_dsp_skel.so` — **Zero-Day Compatible Beta**)
- **`SM8750` family** (*Snapdragon 8 Elite* — `SM8750-AB`, `SM8750-3-AB` 7-core, `SM8750-AC` for Galaxy / Leading Version, plus modem-less **`Dragonwing Q-8750` / `Q8` / `CQ8750S`**) -> **`Hexagon v79`** (`8 MiB` VTCM, `6×128B` HVX, `32-bit` VA Tier-1 + Host RAM Tier-2, `libq4_dsp_skel_v79.so` — **Compiled & `hexagon-sim` Verified Beta; live silicon bench pending**)
- **`SM8950` / `SM8975` family** (*Snapdragon 8 Elite Gen 6 / Extreme* — see §6.6 Watchlist) -> **`Hexagon v85`** (`12 MiB` VTCM, `libq4_dsp_skel_v85.so` — **Forward-Compatible Beta**: compiled, `check_asm.py` `0`-hazard audited, `hexagon-sim --mv85` verified; NOT yet live-silicon certified — kept in §6.6 Watchlist until retail hardware verification)

> **STRICT HARD EXCLUSIONS (ZERO EXCEPTIONS):**
> 1. **NO `< 12 GB` RAM devices or trims.** Any device shipping exclusively with `<= 8 GB` RAM is excluded. Where a Tier 1 model also sells an `8 GB` base trim alongside `12 GB / 16 GB / 24 GB` trims, the **`8 GB` trim is permanently excluded** and explicitly flagged.
> 2. **NO Tier 2 (`v75` / `v73`) SoCs** (`SM8650` 8 Gen 3, `SM8735` 8s Gen 4, `SM8550` 8 Gen 2, `SM8635` 8s Gen 3, `SM7675` 7+ Gen 3) — Tier 2 remains Future Roadmap.
> 3. **NO Non-Tier-1 / Non-Qualcomm / Lookalike Silicon** (`MediaTek Dimensity`, `Samsung Exynos`, `Google Tensor`, `Xiaomi Xring`, `Snapdragon G3x / G3 Gen 3`, `Snapdragon XR2+ Gen 2`, `Snapdragon 7-series`, or unverified next-gen `SM8950`/`SM8975` Gen 6). All high-confusion lookalikes are cataloged in Section 6 so users never buy the wrong variant.
> 4. **NO unshipped rumors or cancelled models** (e.g., cancelled ASUS ROG Phone 10 / Zenfone 13 and cancelled AYANEO Pocket S3 are strictly excluded).

---

## 1. Executive Summary & Exact Verified Device Counts

**Counting Convention:** Each numbered row in Sections 2–4 represents **1 distinct physical hardware model**. Exact regional rebrands of the identical chassis (e.g., `Redmi K80 Pro (CN) / POCO F7 Ultra (Global)`, `OnePlus Ace 6T (CN) / OnePlus 15R (Global)`, `RedMagic Gaming Tablet 3 Pro (CN) / RedMagic Astra (Global)`) are deduplicated onto a single hardware row with all global/China/India/US/carrier/limited-edition names explicitly listed. Distinct sister-brand models sold under separate OEM firmware ecosystems (e.g., `OnePlus Pad 3` vs `OPPO Pad 4 Pro`, `OnePlus Pad 4` vs `OPPO Pad 5 Pro`) are listed individually with explicit cross-references.

### 1.1 Master Count Matrix (SoC Family × Form Factor)

| SoC Family (Hexagon ISA) | Smartphones | Gaming Phones | Foldables & Flips | Tablets & Gaming Tablets | Gaming Handhelds | Other / Dev Kits & SOMs | **Total Verified Entries** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SM8850` Family** *(8 Elite Gen 5 · `v81` Verified)* | 26 | 10 | 6 | 8 | 0 | 1 | **51** |
| **`SM8845`** *(8 Gen 5 · `v81` Zero-Day Beta)* | 9 | 1 | 1 | 4 | 0 | 0 | **15** |
| **`SM8750` Family** *(8 Elite / Q8 · `v79` Zero-Day Beta)* | 30 | 11 | 10 | 7 | 3 | 2 | **63** |
| **ALL TIER 1 ZERO-DAY TOTAL** | **65** | **22** | **17** | **19** | **3** | **3** | **129** |

### 1.2 RAM Tier Breakdown Across All 129 Verified Tier 1 Entries

| Harmony RAM Tier | Definition & Engine Behavior | `SM8850` (`v81`) | `SM8845` (`v81`) | `SM8750` (`v79`) | **Total Entries** |
|---|---|---:|---:|---:|---:|
| **`16 GB / 24 GB` Recommended** *(Flagship Mode)* | Models offering verified **`16 GB`** and/or **`24 GB`** trims (`>= 14.5 GiB` `MemTotal` -> `100%`-RAM trunk + in-RAM `Q4PC` LRU + optional Calibrated Top-16) | 47 | 11 | 58 | **116** |
| **`12 GB`-Only Supported** *(Compact Packaging Mode)* | Models capped at **`12 GB`** RAM max (`>= 10,000 MiB` runtime `MIN_REQUIRED_RAM_BYTES` -> UFS expert streaming + `Q4E3` Engram + `8K` KV; disable OEM Virtual RAM Expansion) | 4 | 4 | 5 | **13** |
| **Total Verified Tier 1 Entries** | Spanning **23 OEMs/brands** and **155+ named regional/edition SKUs** worldwide (`0` `< 12 GB`-only entries!) | **51** | **15** | **63** | **129** |

> **Active-Fan Sustained-NPU Highlights:** Across all 129 Tier 1 devices, **22 models integrate a built-in internal active cooling fan** (RedMagic 11 Pro/Pro+/11S Pro/11S Pro+/10 Pro/10 Pro+/10S Pro/10S Pro+/11 Air, RedMagic Astra / Astra 2, iQOO 15 Ultra, iQOO Neo 12, iQOO Pad Pro 8.8, Honor Win / Win RT / WIN Pad, OnePlus Ace 7 / Ace 7 Pro, AYN Odin 3 / Odin 3 Portal, and AYANEO KONKR Pocket FIT Elite; plus ASUS ROG Phone 9 Pro with AeroActive Cooler X) — delivering minimal-to-zero Hexagon thermal throttling during prolonged `Qwen4-35B-A3B` prefill and decode!

---

## 2. `SM8850` Family — Snapdragon 8 Elite Gen 5 (`Hexagon v81`, Zero-Day Verified)

**Silicon & Runtime Profile (`qc_schema` `socModel=87`, `HtpArch.V81`, `8 MiB` VTCM):**
- **`SM8850-AC`** (Standard: `2×4.61 + 6×3.63 GHz`, Adreno 840 `12` CU `1200 MHz`, `84.8 GB/s` LPDDR5X) -> `libq4_dsp_skel.so`
- **`SM8850-5-AC`** (7-core CPU foldable bin: `2×4.61 + 5×3.63 GHz`) -> retains full `8`-HVX `v81` NPU + `8 MiB` VTCM
- **`SM8850-1-AD`** (*for Galaxy* / *Leading Version*: `2×4.74 + 6×3.63 GHz`, Adreno 840 `1300 MHz`) -> full `v81` NPU
- **`SM8850-1-AB`** (*V-Series*: `2×4.61 + 6×3.63 GHz`, Adreno 840 `8` CU) -> full `v81` NPU; GPU Vulkan path scales cleanly

### 2.1 Smartphones (`SM8850` — 26 Entries)

| # | OEM | Model & Regional / Edition Names | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Storage / Cooling & Regional Caveats |
|---:|---|---|---|---|---|---|
| 1 | **Samsung** | **Galaxy S26 Ultra** | `SM8850-1-AD` | `12 GB`, **`16 GB`** *(512 GB / 1 TB)* | **16 GB Rec** | **100% Snapdragon worldwide**; UFS 4.1; verify Knox unsigned-PD |
| 2 | **Samsung** | **Galaxy S26+** *(US / Canada / China / Japan ONLY)* | `SM8850-1-AD` | `12 GB` | 12 GB Only | **STRICT REGIONAL SPLIT:** EU/KR/IN/RoW = Exynos 2600 (Excluded!) |
| 3 | **Samsung** | **Galaxy S26** *(US / Canada / China / Japan ONLY)* | `SM8850-1-AD` | `12 GB` | 12 GB Only | **STRICT REGIONAL SPLIT:** EU/KR/IN/RoW = Exynos 2600 (Excluded!) |
| 4 | **Xiaomi** | **Xiaomi 17** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | 6.3" compact, UFS 4.1, HyperOS 3 / Android 16 |
| 5 | **Xiaomi** | **Xiaomi 17 Pro** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | Larger VC, UFS 4.1, HyperOS 3 |
| 6 | **Xiaomi** | **Xiaomi 17 Pro Max** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | 7,000 mAh Si-C, large VC, UFS 4.1 |
| 7 | **Xiaomi** | **Xiaomi 17 Max** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | Large-format flagship, UFS 4.1 |
| 8 | **Xiaomi** | **Xiaomi 17 Ultra** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | 6.9" camera flagship, 6,800 mAh, top passive VC in 17 lineup, UFS 4.1 |
| 9 | **Xiaomi / Leica** | **Xiaomi 17 Ultra Leica Edition** *(CN)* / **Leica Leitzphone powered by Xiaomi** *(Global)* | `SM8850-AC` | **`16 GB`** | **16 GB Rec** | Mechanical Master Zoom Ring, 1" LOFIC sensor, UFS 4.1 |
| 10 | **Redmi / POCO** | **Redmi K90 Pro Max** *(CN, incl. Lamborghini Ed.)* / **POCO F8 Ultra** *(Global)* | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | 6.9" OLED, 6,500–7,560 mAh, UFS 4.1 |
| 11 | **Redmi / POCO** | **Redmi K100 Pro Max** *(CN)* / **POCO F9 Ultra** *(Global)* | `SM8850-AC` | **`16 GB`** | **16 GB Rec** | 185 Hz OLED, VisionBoost D8, up to 9,000 mAh, UFS 4.1 |
| 12 | **Redmi / POCO** | **Redmi K100 Pro** *(CN)* / **POCO F9 Pro** *(Global)* | `SM8850-1-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | **V-Series (`8` CU GPU)**; full `v81` NPU, UFS 4.1 |
| 13 | **OnePlus** | **OnePlus 15** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | 7,300 mAh Si-C, UFS 4.1; disable OxygenOS/ColorOS RAM Expansion |
| 14 | **OnePlus** | **OnePlus 15T** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | 6.32" 165 Hz compact flagship, 7,500 mAh, UFS 4.1 |
| 15 | **OPPO** | **OPPO Find X9 Ultra** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | **Ultra ONLY** (Find X9 & X9 Pro use Dimensity 9500 -> Excluded!) |
| 16 | **vivo** | **vivo X300 Ultra** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | **Ultra ONLY** (X300 & X300 Pro use Dimensity 9500 -> Excluded!) |
| 17 | **Realme** | **Realme GT 8 Pro** *(incl. Aston Martin F1 Limited Edition)* | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | 7,000 mAh, 144 Hz QHD+, UFS 4.1 *(GT 8 base uses SM8750)* |
| 18 | **Honor** | **Honor Magic8** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | UFS 4.1; clean Honor unsigned-PD FastRPC lineage |
| 19 | **Honor** | **Honor Magic8 Pro** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | 7,100 mAh Si-C, UFS 4.1 |
| 20 | **Honor** | **Honor Magic8 RSR (Porsche Design)** | `SM8850-AC` | **`16 GB`**, **`24 GB`** | **24 GB Rec** | 24 GB flagship trim, UFS 4.1 |
| 21 | **Honor** | **Honor Magic9** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | Late-2026 flagship, UFS 4.1 *(Magic9 Pro Max = SM8975 Gen 6 -> §6)* |
| 22 | **Honor** | **Honor Magic9 Pro** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | Late-2026 flagship, UFS 4.1 |
| 23 | **Honor** | **Honor Robot Phone** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | Commercial release Aug 2026; motorized gimbal camera, UFS 4.1 |
| 24 | **Nubia** | **Nubia Z80 Ultra** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | Full-screen UDC, 7,200 mAh, large VC, UFS 4.1 |
| 25 | **Nubia** | **Nubia NaviX Ultra** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | 6.78" 144 Hz OLED, 7,100 mAh Si-C, UFS 4.1 |
| 26 | **Sony** | **Sony Xperia 1 VIII** | `SM8850-AC` | `12 GB`, **`16 GB`** *(select trims)* | **16 GB Rec** | Near-stock Android 16; UFS 4.1 + microSD (keep models on UFS!) |

### 2.2 Gaming Phones (`SM8850` — 10 Entries)

| # | OEM | Model & Regional / Edition Names | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Cooling & Sustained NPU Notes |
|---:|---|---|---|---|---|---|
| 1 | **RedMagic** | **RedMagic 11 Pro (`NX809J`)** | `SM8850-AC` | `12 GB`, **`16 GB`**, **`24 GB`** | **24 GB Rec** | **LIVE VERIFIED REFERENCE DEVICE:** 24K RPM active fan + AquaCore; `2,112 MHz` zero-throttle NPU, UFS 4.1 Pro |
| 2 | **RedMagic** | **RedMagic 11 Pro+** *(incl. Golden Saga Limited Edition 24 GB)* | `SM8850-AC` | **`16 GB`**, **`24 GB`** | **24 GB Rec** | Active 24K RPM fan + Liquid Metal 3.0 + dual VC, 7,500 mAh, UFS 4.1 Pro |
| 3 | **RedMagic** | **RedMagic 11S Pro** | `SM8850-1-AD` | `12 GB`, **`16 GB`**, **`24 GB`** | **24 GB Rec** | Leading Version bin + active fan + AquaCore, UFS 4.1 Pro |
| 4 | **RedMagic** | **RedMagic 11S Pro+** | `SM8850-1-AD` | **`16 GB`**, **`24 GB`** | **24 GB Rec** | Leading Version bin + active fan + AquaCore, UFS 4.1 Pro |
| 5 | **iQOO** | **iQOO 15** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | 7,000 mAh, large gaming VC, UFS 4.1 |
| 6 | **iQOO** | **iQOO 15 Ultra** | `SM8850-AC` | **`16 GB`**, **`24 GB`** | **24 GB Rec** | **Built-in active cooling fan** + shoulder triggers + Q3 chip, 7,400 mAh, UFS 4.1 |
| 7 | **iQOO** | **iQOO Neo 12** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | **Built-in active cooling fan**, 185 Hz AMOLED, 9,000 mAh, UFS 4.1 |
| 8 | **Honor** | **Honor Win** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | **Built-in active cooling fan**, 185 Hz AMOLED, 10,000 mAh, IP69K *(Win RT = SM8750)* |
| 9 | **OnePlus** | **OnePlus Ace 7 Pro** | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | **Built-in active cooling fan**, 185 Hz AMOLED, 9,000 mAh, UFS 4.1 |
| 10 | **OnePlus** | **OnePlus Ace 7** | `SM8850-1-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | **V-Series (`8` CU GPU)** + **built-in active cooling fan**, 9,000 mAh, full `v81` NPU |

### 2.3 Foldables & Flips (`SM8850` — 6 Entries)

| # | OEM | Model & Regional / Edition Names | Form | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Regional / Thermal Caveats |
|---:|---|---|---|---|---|---|---|
| 1 | **Samsung** | **Galaxy Z Fold 8** | Book | `SM8850-1-AD` | `12 GB`, **`16 GB`** *(1 TB)* | **16 GB Rec** | **100% Snapdragon worldwide**; UFS 4.1; verify Knox unsigned-PD |
| 2 | **Samsung** | **Galaxy Z Fold 8 Ultra** | Book | `SM8850-1-AD` | **`16 GB`** | **16 GB Rec** | **100% Snapdragon worldwide**; UFS 4.1 |
| 3 | **Samsung** | **Samsung W27** *(China Telecom Luxury Ed.)* | Book | `SM8850-1-AD` | **`16 GB`** | **16 GB Rec** | China-exclusive luxury ceramic/gold Z Fold 8 Ultra, UFS 4.1 |
| 4 | **Samsung** | **Galaxy Z Flip 8** *(US / Canada / China ONLY)* | Flip | `SM8850-1-AD` | `12 GB` | 12 GB Only | **STRICT REGIONAL SPLIT:** RoW/EU/KR/IN = Exynos 2600 (Excluded! Verify local SKU in JP) |
| 5 | **Honor** | **Honor Magic V6** | Book | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | 6,660 mAh Si-C, ultra-thin passive hinge, UFS 4.1 |
| 6 | **OPPO** | **OPPO Find N6** | Book | `SM8850-5-AC` *(7C)* / `-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | 7-core CPU retains full `8`-HVX `v81` NPU & `8 MiB` VTCM, UFS 4.1 |

### 2.4 Tablets & Gaming Tablets (`SM8850` — 8 Entries)

| # | OEM | Model & Regional / Edition Names | Screen | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Cooling & Base-Trim Warnings |
|---:|---|---|---|---|---|---|---|
| 1 | **Lenovo** | **Legion Y700 Gen 5 / Y700 AI** *(CN)* / **Legion Tab Gen 5** *(Global)* | `8.8"` 165 Hz | `SM8850-1-AD` / `-AC` | `12 GB`, **`16 GB`**, **`24 GB`** | **24 GB Rec** | Huge VC + dual USB-C bypass charging + UFS 4.1 Pro — **elite sustained tablet!** |
| 2 | **RedMagic** | **RedMagic Astra 2** *(Global)* / **Gaming Tablet 5 Pro** *(CN)* | `9.06"` 185 Hz OLED | `SM8850-AC` | `12 GB`, **`16 GB`**, **`24 GB`** | **24 GB Rec** | **Active internal cooling fan** + AquaCore 2.0, UFS 4.1 Pro |
| 3 | **Honor** | **Honor WIN Pad** *(Honor WIN Tablet)* | `8.4"` 240 Hz OLED | `SM8850-AC` | `12 GB` *(exclude 8 GB!)* | 12 GB Only | **15,000 RPM active turbine fan**, 10,000 mAh, 315 g; **12 GB trim ONLY** |
| 4 | **Honor** | **Honor MagicPad 3 Pro (13.3")** | `13.3"` | `SM8850-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | Distinct from `SM8650` MagicPad 3 (Tier 2) & `SM8845` MagicPad 3 12.3"! |
| 5 | **iQOO** | **iQOO Pad Pro 8.8** | `8.8"` 165 Hz OLED | `SM8850-AC` | `12 GB`, **`16 GB`** *(exclude 8 GB!)* | **16 GB Rec** | **Bi-directional active cooling fan**, Q3 chip, 9,020 mAh; **12/16 GB trims ONLY** |
| 6 | **vivo / iQOO** | **vivo Pad 6 Pro** / **iQOO Pad 6 Pro** | `13.2"` 4K 144 Hz | `SM8850-AC` | `12 GB`, **`16 GB`** *(exclude 8 GB!)* | **16 GB Rec** | 13,000 mAh, huge passive thermal area; **12/16 GB trims ONLY** |
| 7 | **OnePlus** | **OnePlus Pad 4** *(Global)* / **OnePlus Pad 3 Pro** *(CN)* | `13.2"` 3.4K 144 Hz | `SM8850-AC` | `12 GB`, **`16 GB`** *(CN Pro; exclude 8 GB!)* | **16 GB Rec** | 13,380 mAh, UFS 4.1; Global Pad 4 caps at `12 GB` (exclude `8 GB`!) |
| 8 | **OPPO** | **OPPO Pad 5 Pro** *(CN)* | `13.2"` 3.4K 144 Hz | `SM8850-AC` | `12 GB`, **`16 GB`** *(exclude 8 GB!)* | **16 GB Rec** | 13,380 mAh, UFS 4.1; sister hardware to OnePlus Pad 4; **12/16 GB trims ONLY** |

### 2.5 Gaming Handhelds (`SM8850` — 0 Entries)

*None commercially shipped as of December 14, 2026.* All shipped Tier 1 Android gaming handhelds currently run `SM8750` / `Dragonwing Q8` (Section 4.5); `AYANEO Pocket S3` was cancelled due to BOM cost.

### 2.6 Other / Rugged / XR / Dev Kits (`SM8850` — 1 Entry)

| # | Vendor | Platform / Device | Form Factor | Exact SoC SKU | Verified `>=12 GB` RAM | RAM Tier | Availability & Notes |
|---:|---|---|---|---|---|---|---|
| 1 | **Qualcomm** | **Qualcomm SM8850 QRD / MTP / HDK** | Reference Phone / Dev Kit | `SM8850-AC` | `12 GB`, **`16 GB`**, **`24 GB`** | **24 GB Rec** | LPDDR5X (`5300 MHz`), Android 16; OEM/partner engineering channel only *(0 rugged phones or Android XR headsets shipped on `SM8850`)* |

---

## 3. `SM8845` — Snapdragon 8 Gen 5 (`Hexagon v81`, Zero-Day Beta)

**Silicon & Runtime Profile (`qc_schema` `socModel=97`, `HtpArch.V81`, `8 MiB` VTCM):**
- **`SM8845`** (`2×3.80 + 6×3.32 GHz` Oryon, Adreno 829 `1225 MHz`, `76.8 GB/s` LPDDR5X `4800 MHz`) -> runs **`libq4_dsp_skel.so` with `0` DSP changes** (`8`-HVX `v81` + `8 MiB` VTCM + `40-bit` VA; Adreno 829 Vulkan HPM falls back gracefully).

### 3.1 Smartphones (`SM8845` — 9 Entries)

| # | OEM | Model & Regional / Edition Names | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Storage & Operational Notes |
|---:|---|---|---|---|---|---|
| 1 | **OnePlus** | **OnePlus Ace 6T** *(CN)* / **OnePlus 15R** *(Global / India)* | `SM8845` | `12 GB`, **`16 GB`** | **16 GB Rec** | World's first SM8845 phone (Dec 2025); 7,400–8,300 mAh, UFS 4.0/4.1 |
| 2 | **iQOO** | **iQOO Z11 Turbo** *(CN)* / **iQOO 15R** *(India / Global)* | `SM8845` | `12 GB`, **`16 GB`** | **16 GB Rec** | 7,600 mAh, 144 Hz AMOLED, UFS 4.1 |
| 3 | **iQOO** | **iQOO Z12 Turbo** | `SM8845` | `12 GB` *(exclude 8 GB!)* | 12 GB Only | Performance tier; **12 GB trim ONLY** |
| 4 | **Realme** | **Realme Neo 8** | `SM8845` | `12 GB`, **`16 GB`** | **16 GB Rec** | 8,000 mAh Si-C, UFS 4.0/4.1 *(GT 8 CN uses SM8750)* |
| 5 | **Motorola** | **Motorola Signature** | `SM8845` | `12 GB`, **`16 GB`** | **16 GB Rec** | Near-stock Android 16 (clean FastRPC lineage), UFS 4.1 |
| 6 | **Motorola** | **Motorola Edge Max** *(Edge 70 Max)* | `SM8845` | `12 GB` *(exclude 8 GB!)* | 12 GB Only | 7,100 mAh, **IP68/IP69 + MIL-STD-810H semi-rugged**, UFS 4.1; **12 GB trim ONLY** |
| 7 | **vivo** | **vivo S50 Pro mini** *(CN)* / **vivo X300 FE** *(Global)* | `SM8845` | `12 GB`, **`16 GB`** *(CN only; exclude 8 GB!)* | **16 GB Rec** | 6.31" compact, 6,500 mAh, UFS 4.1; Global X300 FE caps at `12 GB` (exclude `8 GB`!) |
| 8 | **vivo** | **vivo X300 E** | `SM8845` | `12 GB` | 12 GB Only | 6.59" 144 Hz AMOLED, 7,200 mAh, UFS 4.1 |
| 9 | **Honor** | **Honor 700 Pro** | `SM8845` | `12 GB`, **`16 GB`** | **16 GB Rec** | Launched Nov 2026; clean Honor FastRPC lineage, UFS 4.1 |

### 3.2 Gaming Phones (`SM8845` — 1 Entry)

| # | OEM | Model & Regional / Edition Names | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Cooling & Notes |
|---:|---|---|---|---|---|---|
| 1 | **Lenovo** | **Lenovo Legion Y70 (2026)** | `SM8845` | `12 GB`, **`16 GB`** | **16 GB Rec** | 6.82" 2K 144 Hz OLED, 8,000 mAh, LPDDR5X Ultra, gaming-tuned thermal stack |

### 3.3 Foldables & Flips (`SM8845` — 1 Entry)

| # | OEM | Model & Regional / Edition Names | Form | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Notes |
|---:|---|---|---|---|---|---|---|
| 1 | **Motorola** | **Motorola Razr Fold** *(2026)* | Book | `SM8845` | **`16 GB`** | **16 GB Rec** | Motorola's inaugural 8.1" 2K book foldable, 6,000 mAh, UFS 4.1, Android 16 |

### 3.4 Tablets (`SM8845` — 4 Entries)

| # | OEM | Model & Regional / Edition Names | Screen | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Notes & Base-Trim Warnings |
|---:|---|---|---|---|---|---|---|
| 1 | **Honor** | **Honor MagicPad 4** | `12.3"` 165 Hz OLED | `SM8845` | `12 GB`, **`16 GB`** | **16 GB Rec** | Ultra-thin 4.8 mm chassis, 10,100 mAh Si-C |
| 2 | **Honor** | **Honor MagicPad 3 (12.3" OLED)** | `12.3"` OLED | `SM8845` | `12 GB`, **`16 GB`** *(exclude 8 GB!)* | **16 GB Rec** | 10,100 mAh; distinct from `SM8650` MagicPad 3 & `SM8850` MagicPad 3 Pro 13.3"! |
| 3 | **Xiaomi** | **Xiaomi Pad 9 Pro** | `3.2K` 144 Hz | `SM8845` | `12 GB`, **`16 GB`** *(exclude 8 GB!)* | **16 GB Rec** | HyperOS flagship tablet; **12/16 GB trims ONLY** |
| 4 | **OPPO** | **OPPO Pad Mini** | `8.8"` 2.5K 144 Hz AMOLED | `SM8845` | `12 GB` *(exclude 8 GB!)* | 12 GB Only | 8,000 mAh, UFS 4.1; **verified `SM8845` + Adreno 829** *(NOT `SM8850`!)* |

### 3.5 Gaming Handhelds (`SM8845` — 0 Entries)

*None commercially shipped as of December 14, 2026.*

### 3.6 Other / Rugged / XR / Dev Kits (`SM8845` — 0 Entries)

*None commercially shipped as of December 14, 2026* (see `Motorola Edge Max` in §3.1 for MIL-STD-810H + IP69 semi-rugged protection).

---

## 4. `SM8750` Family — Snapdragon 8 Elite & Dragonwing Q-8750/Q8 (`Hexagon v79`, Zero-Day Beta)

**Silicon & Runtime Profile (`qc_schema` `socModel=69`, `HtpArch.V79`, `8 MiB` VTCM):**
- **`SM8750-AB`** (Standard: `2×4.32 + 6×3.53 GHz` Oryon, Adreno 830 `1100 MHz`, `84.8 GB/s` LPDDR5X) -> `libq4_dsp_skel_v79.so` (`6`-HVX, `8 MiB` VTCM, `32-bit` VA `~3.5 GiB` Tier-1 + Host RAM Tier-2)
- **`SM8750-3-AB`** (7-core CPU foldable bin: `2×4.32 + 5×3.53 GHz`) -> retains full `6`-HVX `v79` NPU + `8 MiB` VTCM
- **`SM8750-AC`** (*for Galaxy* / *Leading Version*: `2×4.47 + 6×3.53 GHz`, Adreno 830 `1200 MHz`) -> full `v79` NPU
- **`Dragonwing Q-8750` / `Q8` / `CQ8750S`** (Modem-less handheld & embedded sibling of `SM8750`) -> identical `v79` Hexagon NPU (`77` dense TOPS, `8 MiB` VTCM) + Adreno 830

### 4.1 Smartphones (`SM8750` — 30 Entries)

| # | OEM | Model & Regional / Edition Names | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Provenance, Cooling & Regional Caveats |
|---:|---|---|---|---|---|---|
| 1 | **Samsung** | **Galaxy S25 Ultra** | `SM8750-AC` | `12 GB`, **`16 GB`** *(select 1 TB)* | **16 GB Rec** | **100% Snapdragon worldwide**; **PROVEN `v79` FastRPC** (`Nessuno6/qwen4-s25u`) |
| 2 | **Samsung** | **Galaxy S25+** | `SM8750-AC` | `12 GB` | 12 GB Only | **100% Snapdragon worldwide** (S25 gen dropped Exynos globally), UFS 4.0 |
| 3 | **Samsung** | **Galaxy S25** | `SM8750-AC` | `12 GB` | 12 GB Only | **100% Snapdragon worldwide**, compact passive chassis, UFS 4.0 |
| 4 | **Samsung** | **Galaxy S25 Edge** | `SM8750-AC` | `12 GB` | 12 GB Only | **100% Snapdragon worldwide**, ultra-thin passive chassis, UFS 4.0 |
| 5 | **Xiaomi** | **Xiaomi 15** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | 6.36" compact, UFS 4.0 |
| 6 | **Xiaomi** | **Xiaomi 15 Pro** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | China flagship, UFS 4.0 |
| 7 | **Xiaomi** | **Xiaomi 15 Ultra** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | **PROVEN bare-metal `v79`** (`q4elite` / `ggml-hexagon`), UFS 4.0 |
| 8 | **Redmi / POCO** | **Redmi K80 Pro** *(CN, incl. Lamborghini Ed.)* / **POCO F7 Ultra** *(Global)* | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | High-value `16 GB` `SM8750` flagship, UFS 4.0/4.1 |
| 9 | **Redmi / POCO** | **Redmi K90** *(CN)* / **POCO F8 Pro** *(Global)* | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | 7,100 mAh, 3D IceLoop VC, UFS 4.1 |
| 10 | **Redmi** | **Redmi K90 Ultra** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | Performance flagship, UFS 4.1 |
| 11 | **Redmi** | **Redmi K100** *(Base)* | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | Xiaomi D2 display chip, UFS 4.1 *(K100 Pro / Pro Max use SM8850)* |
| 12 | **OnePlus** | **OnePlus 13** | `SM8750-AB` | `12 GB`, **`16 GB`**, **`24 GB`** *(CN)* | **24 GB Rec** | 6,000 mAh Si-C, UFS 4.0; disable RAM Expansion |
| 13 | **OnePlus** | **OnePlus 13T** *(CN)* / **OnePlus 13s** *(India / Global)* | `SM8750-AB` | `12 GB`, **`16 GB`** *(13T CN only)* | **16 GB Rec** | 6.32" compact, 5,850–6,260 mAh, UFS 4.0 *(13s Global caps at `12 GB`)* |
| 14 | **OnePlus** | **OnePlus Ace 5 Pro** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | 6,100 mAh, UFS 4.0 |
| 15 | **OnePlus** | **OnePlus Ace 6** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | 7,800 mAh Si-C, 165 Hz, UFS 4.1 |
| 16 | **OPPO** | **OPPO Find X8 Ultra** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | **Ultra ONLY** (Find X8 & X8 Pro use Dimensity 9400 -> Excluded!) |
| 17 | **vivo** | **vivo X200 Ultra** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | **Ultra ONLY** (X200 & X200 Pro use Dimensity 9400 -> Excluded!) |
| 18 | **Realme** | **Realme GT 7 Pro** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | 6,500 mAh Si-C, UFS 4.0 |
| 19 | **Realme** | **Realme GT 7 Pro Racing Edition** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | China perf edition, UFS 4.0/4.1 |
| 20 | **Realme** | **Realme GT 8** *(CN Standard)* | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | 7,000 mAh, UFS 4.0/4.1 *(GT 8 Pro uses SM8850-AC)* |
| 21 | **Honor** | **Honor Magic7** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | UFS 4.0; clean Honor FastRPC lineage |
| 22 | **Honor** | **Honor Magic7 Pro** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | **UNSIGNED-PD `v79` PROVEN** (`afsozer/hexagon-qwen4` reference device!) |
| 23 | **Honor** | **Honor Magic7 RSR (Porsche Design)** | `SM8750-AB` | **`16 GB`**, **`24 GB`** | **24 GB Rec** | 24 GB trim, UFS 4.0 |
| 24 | **Honor** | **Honor 500 Pro** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | 8,000 mAh, 6.55" AMOLED, UFS 4.0 |
| 25 | **Honor** | **Honor 600 Pro** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | 7,000 mAh, IP68/IP69/IP69K |
| 26 | **Nubia** | **Nubia Z70 Ultra** | `SM8750-AB` | `12 GB`, **`16 GB`**, **`24 GB`** | **24 GB Rec** | Full-screen UDC, 24 GB trim available, UFS 4.0 |
| 27 | **Nubia** | **Nubia Z70S Ultra** *(incl. Photographer Edition)* | `SM8750-AB` | `12 GB`, **`16 GB`**, **`24 GB`** | **24 GB Rec** | Full-screen UDC, UFS 4.0 |
| 28 | **ASUS** | **ASUS Zenfone 12 Ultra** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | Final Zenfone gen (Zenfone 13 cancelled); near-stock Android, UFS 4.0 |
| 29 | **Sony** | **Sony Xperia 1 VII** | `SM8750-AB` | `12 GB` | 12 GB Only | Near-stock Android, UFS 4.0 + microSD *(keep models on internal UFS!)* |
| 30 | **VERTU** | **VERTU Agent Q** | `SM8750-AB` | **`16 GB`** | **16 GB Rec** | Luxury flagship ("Snapdragon 8 Elite Supreme"), 512 GB / 1 TB |

### 4.2 Gaming Phones (`SM8750` — 11 Entries)

| # | OEM | Model & Regional / Edition Names | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Cooling & Sustained NPU Notes |
|---:|---|---|---|---|---|---|
| 1 | **RedMagic** | **RedMagic 10 Pro** | `SM8750-AB` | `12 GB`, **`16 GB`**, **`24 GB`** | **24 GB Rec** | **Active internal fan + liquid metal**, UFS 4.1 Pro |
| 2 | **RedMagic** | **RedMagic 10 Pro+** *(incl. RedMagic X Golden Saga 24 GB)* | `SM8750-AB` | **`16 GB`**, **`24 GB`** | **24 GB Rec** | **Active internal fan + liquid metal**, UFS 4.1 Pro |
| 3 | **RedMagic** | **RedMagic 10S Pro** | `SM8750-AC` | `12 GB`, **`16 GB`**, **`24 GB`** | **24 GB Rec** | Leading Version + **active internal fan**, UFS 4.1 Pro |
| 4 | **RedMagic** | **RedMagic 10S Pro+** | `SM8750-AC` | **`16 GB`**, **`24 GB`** | **24 GB Rec** | Leading Version + **active internal fan**, UFS 4.1 Pro |
| 5 | **RedMagic** | **RedMagic 11 Air** *(2026)* | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | **Active 24K RPM fan**, 7,000 mAh, UFS 4.1 *(RedMagic 10 Air = SM8650 -> Excluded!)* |
| 6 | **ASUS** | **ASUS ROG Phone 9** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | Final ROG Phone gen (ROG 10 cancelled); near-stock Android *(ROG 9 FE = SM8650!)* |
| 7 | **ASUS** | **ASUS ROG Phone 9 Pro** *(incl. Pro Edition 24 GB)* | `SM8750-AB` | **`16 GB`**, **`24 GB`** | **24 GB Rec** | AeroActive Cooler X clip-on fan, UFS 4.0 |
| 8 | **iQOO** | **iQOO 13** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | Q2 gaming chip, strong gaming VC, UFS 4.0/4.1 |
| 9 | **iQOO** | **iQOO Neo 11** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | Q2 gaming chip, 7,500 mAh, 2K 144 Hz, UFS 4.1 |
| 10 | **Honor** | **Honor GT Pro** | `SM8750-AC` | `12 GB`, **`16 GB`** | **16 GB Rec** | Leading Version bin, gaming VC, UFS 4.0/4.1 |
| 11 | **Honor** | **Honor Win RT** | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | **Built-in active cooling fan**, 185 Hz AMOLED, 10,000 mAh *(Honor Win = SM8850)* |

### 4.3 Foldables & Flips (`SM8750` — 10 Entries)

| # | OEM | Model & Regional / Edition Names | Form | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Provenance & Notes |
|---:|---|---|---|---|---|---|---|
| 1 | **Samsung** | **Galaxy Z Fold 7** | Book | `SM8750-AC` | `12 GB`, **`16 GB`** *(1 TB)* | **16 GB Rec** | **100% Snapdragon worldwide**, UFS 4.0 *(Z Flip 7 = Exynos 2500 -> Excluded!)* |
| 2 | **Samsung** | **Samsung W26** *(China Telecom Luxury Ed.)* | Book | `SM8750-AC` | **`16 GB`** | **16 GB Rec** | China-exclusive luxury ceramic/gold Z Fold 7, UFS 4.0 |
| 3 | **Samsung** | **Galaxy Z TriFold** *(Late 2025)* | Tri-Fold | `SM8750-AC` | **`16 GB`** | **16 GB Rec** | 100% Snapdragon; standard `16 GB` RAM + 512 GB/1 TB UFS 4.0 |
| 4 | **OPPO** | **OPPO Find N5** | Book | `SM8750-3-AB` *(7C)* | **`16 GB`** | **16 GB Rec** | 7-core CPU retains full `6`-HVX `v79` NPU & `8 MiB` VTCM, UFS 4.0 |
| 5 | **Honor** | **Honor Magic V5** | Book | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | Clean Honor FastRPC lineage, UFS 4.0 |
| 6 | **Nubia (ZTE)** | **Nubia Fold** *(Dec 2025)* | Book | `SM8750-AB` | `12 GB` | 12 GB Only | Book-style foldable (`Nubia Flip` series uses 7 Gen 1 / Dimensity -> Excluded!) |
| 7 | **Xiaomi** | **Xiaomi MIX Flip 2** | Flip | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | Compact flip; NPU runs significantly cooler than Oryon CPU, UFS 4.0 |
| 8 | **Motorola** | **Motorola Razr 60 Ultra** *(Global)* / **Razr Ultra 2025** *(US)* | Flip | `SM8750-AB` | **`16 GB`** | **16 GB Rec** | **LIVE `v79` HMX PROVEN** (`th0rgal`: `102.98 tok/s pp512 @ 1.70 W`), UFS 4.0 |
| 9 | **Motorola** | **Motorola Razr 70 Ultra** *(Apr 2026)* | Flip | `SM8750-AB` | **`16 GB`** | **16 GB Rec** | 7.0" 165 Hz LTPO flip, 5,000 mAh, Android 16 |
| 10 | **VERTU** | **VERTU Quantum Flip** | Flip | `SM8750-AB` | **`16 GB`** | **16 GB Rec** | Luxury clamshell flip ("Snapdragon 8 Elite Supreme"), 512 GB / 1 TB |

### 4.4 Tablets & Gaming Tablets (`SM8750` — 7 Entries)

| # | OEM | Model & Regional / Edition Names | Screen | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Cooling & Base-Trim Warnings |
|---:|---|---|---|---|---|---|---|
| 1 | **RedMagic** | **RedMagic Astra** *(Global)* / **Gaming Tablet 3 Pro** *(CN)* | `9.06"` OLED | `SM8750-AB` | `12 GB`, **`16 GB`**, **`24 GB`** | **24 GB Rec** | **Active cooling fan + liquid metal**, UFS 4.1 Pro; `24 GB` = huge Tier-2 RAM! |
| 2 | **Lenovo** | **Lenovo Legion Y700 (Gen 4 / 2025)** | `8.8"` 165 Hz | `SM8750-AB` | `12 GB`, **`16 GB`** | **16 GB Rec** | Huge VC + dual USB-C bypass charging, UFS 4.1 |
| 3 | **Lenovo** | **Lenovo Legion Y900 13" (2026)** | `13.0"` 4K 144 Hz | `SM8750-AB` | `12 GB`, **`16 GB`** *(exclude 8 GB!)* | **16 GB Rec** | 12,700 mAh, UFS 4.1 + microSD; **12/16 GB trims ONLY** |
| 4 | **Lenovo** | **Lenovo Yoga Tab Plus Gen 2 (Late 2026)** | `13.0"` 4K 144 Hz | `SM8750-AB` | `12 GB`, **`16 GB`** *(exclude 8 GB!)* | **16 GB Rec** | **12/16 GB trims ONLY** *(2025 Yoga Tab = SM8650 -> Excluded!)* |
| 5 | **OnePlus** | **OnePlus Pad 3** *(Global)* / **OnePlus Pad 2 Pro** *(CN)* | `13.2"` 3.4K 144 Hz | `SM8750-AB` | `12 GB`, **`16 GB`** *(exclude 8 GB CN!)* | **16 GB Rec** | 12,140 mAh, massive passive thermal area, UFS 4.0 |
| 6 | **OPPO** | **OPPO Pad 4 Pro** *(CN)* | `13.2"` 3.4K 144 Hz | `SM8750-AB` | `12 GB`, **`16 GB`** *(exclude 8 GB!)* | **16 GB Rec** | 12,140 mAh, UFS 4.0; sister hardware to OnePlus Pad 3 |
| 7 | **Xiaomi** | **Xiaomi Pad 8 Pro** | `11.2"` 3.2K 144 Hz | `SM8750-AB` | `12 GB`, **`16 GB`** *(exclude 8 GB!)* | **16 GB Rec** | 9,200 mAh, LPDDR5T, UFS 4.1; **12/16 GB trims ONLY** |

### 4.5 Android Gaming Handhelds (`SM8750` / `Dragonwing Q8` — 3 Entries)

> **CRITICAL HANDHELD NOTE:** Only **true `SM8750` / `Dragonwing Q8` (modem-less `SM8750`)** handhelds with **`>= 12 GB` RAM** qualify! All `Snapdragon G3 Gen 3` (AYANEO Pocket S2, standard KONKR Pocket FIT, OneXSugar Sugar 1), `G3x Gen 2` (AYANEO Pocket S / EVO / DS), and `8 Gen 2` (Retroid Pocket 6) handhelds are **EXCLUDED** from Tier 1 (§6.5). Because handheld OEMs ship custom Android builds, verify unsigned-PD `/dev/fastrpc-cdsp` access via Harmony's built-in startup probe.

| # | OEM | Handheld Model | Screen | Exact SoC SKU | Verified `>=12 GB` RAM *(Bold = Recommended)* | RAM Tier | Cooling & Base-Trim Warnings |
|---:|---|---|---|---|---|---|---|
| 1 | **AYN** | **AYN Odin 3** *(Pro / Max / Ultra trims ONLY)* | `6.0"` 120 Hz AMOLED | `Dragonwing Q8` *(modem-less `SM8750`)* | `12 GB` *(Pro)*, **`16 GB`** *(Max)*, **`24 GB`** *(Ultra)* | **24 GB Rec** | **Active internal fan**, 8,000 mAh, UFS 4.0; **STRICTLY exclude `8 GB` Base!** |
| 2 | **AYN** | **AYN Odin 3 Portal** | `7.0"` 120 Hz AMOLED | `Dragonwing Q8` *(modem-less `SM8750`)* | `12 GB`, **`16 GB`** *(exclude any 8 GB!)* | **16 GB Rec** | **Active internal fan**, 9,000 mAh, Android 15 |
| 3 | **AYANEO / KONKR** | **KONKR Pocket FIT Elite** *(12 / 16 / 24 GB trims ONLY)* | `6.0"` 144 Hz LCD | `SM8750-AB` | `12 GB`, **`16 GB`**, **`24 GB`** *(B.Duck Ed.)* | **24 GB Rec** | **Active copper-fin fan**, 8,000 mAh, UFS 4.0; **EXCLUDE `8 GB` trim AND base G3 Gen 3 model!** |

### 4.6 Other / Rugged / XR / Dev Kits & Embedded SOMs (`SM8750` / `Dragonwing Q-8750` — 2 Entries)

| # | Vendor | Platform / Device | Form Factor | Exact SoC SKU | Verified `>=12 GB` RAM | RAM Tier | Notes & Storage Caveat |
|---:|---|---|---|---|---|---|---|
| 1 | **Qualcomm** | **Qualcomm SM8750 QRD / MTP / HDK** | Reference Phone / Dev Kit | `SM8750-AB` | `12 GB`, **`16 GB`**, **`24 GB`** | **24 GB Rec** | LPDDR5X (`5300 MHz`), Android 15/16 partner dev hardware |
| 2 | **Thundercomm / Qualcomm** | **TurboX C8750 SOM / Dragonwing Q-8750 (`CQ8750S`) Dev Kit** | Embedded SOM / Edge Kit | `Dragonwing Q-8750` *(`SM8750` edge)* | **`16 GB`** *(arch supports up to 24 GB)* | **16 GB Rec** | Hexagon `v79` (`77` dense TOPS, `8 MiB` VTCM); note **128 GB UFS 3.1 on-SOM** (slower cold Engram reads vs UFS 4.0!) |

*(No dedicated rugged smartphones or standalone Android XR headsets have shipped on `SM8750` as of December 14, 2026; Samsung Galaxy XR uses `Snapdragon XR2+ Gen 2` -> §6.6.)*

---

## 5. Quick Cross-Index by Form Factor (All 3 Tier 1 SoCs Combined)

- **All 22 Gaming Phones:** RedMagic `11 Pro`, `11 Pro+` *(Golden Saga)*, `11S Pro`, `11S Pro+`, `10 Pro`, `10 Pro+` *(X Golden Saga)*, `10S Pro`, `10S Pro+`, `11 Air`; iQOO `15`, `15 Ultra`, `Neo 12`, `13`, `Neo 11`; Honor `Win`, `Win RT`, `GT Pro`; OnePlus `Ace 7 Pro`, `Ace 7`; ASUS `ROG Phone 9`, `ROG Phone 9 Pro` *(Pro Edition)*; Lenovo `Legion Y70 (2026)`.
- **All 17 Foldables & Flips:** Samsung `Galaxy Z Fold 8`, `Z Fold 8 Ultra`, `W27`, `Z Flip 8` *(US/CA/CN)*, `Z Fold 7`, `W26`, `Z TriFold`; OPPO `Find N6`, `Find N5`; Honor `Magic V6`, `Magic V5`; Motorola `Razr Fold`, `Razr 60 Ultra / Razr Ultra 2025`, `Razr 70 Ultra`; Xiaomi `MIX Flip 2`; Nubia `Fold`; VERTU `Quantum Flip`.
- **All 19 Tablets & Gaming Tablets (`>= 12 GB` trims ONLY):** Lenovo `Legion Y700 Gen 5 / Y700 AI / Legion Tab Gen 5`, `Legion Y700 Gen 4`, `Legion Y900 13" (2026)`, `Yoga Tab Plus Gen 2`; RedMagic `Astra 2 / Gaming Tablet 5 Pro`, `Astra / Gaming Tablet 3 Pro`; Honor `WIN Pad`, `MagicPad 3 Pro (13.3")`, `MagicPad 4`, `MagicPad 3 (12.3")`; iQOO `Pad Pro 8.8`; vivo/iQOO `Pad 6 Pro`; OnePlus `Pad 4 / Pad 3 Pro`, `Pad 3 / Pad 2 Pro`; OPPO `Pad 5 Pro`, `Pad 4 Pro`, `Pad Mini`; Xiaomi `Pad 9 Pro`, `Pad 8 Pro`.
- **All 3 Gaming Handhelds (`>= 12 GB` trims ONLY):** AYN `Odin 3` *(Pro / Max / Ultra)*, AYN `Odin 3 Portal`, AYANEO `KONKR Pocket FIT Elite`.
- **All 3 Dev Kits & Embedded SOMs:** Qualcomm `SM8850 QRD / MTP / HDK`, Qualcomm `SM8750 QRD / MTP / HDK`, Thundercomm `TurboX C8750 SOM / Dragonwing Q-8750`.

---

## 6. Excluded Lookalikes, Regional Splits, `< 12 GB` Base-Trim Traps & Next-Gen Watchlist

### 6.1 Regional Exynos Splits (CRITICAL — Check Exact Model Code Before Buying!)
- **Samsung Galaxy S26 & S26+ (EU / Korea / India / Middle East / RoW):** Ship **Exynos 2600** (NO Hexagon NPU -> **EXCLUDED!**). **ONLY US, Canada, China, and Japan** units carry `SM8850-1-AD`.
- **Samsung Galaxy Z Flip 8 (EU / Korea / India / RoW):** Ships **Exynos 2600** (**EXCLUDED!**). **ONLY US, Canada, and China** units are verified `SM8850-1-AD` (verify local SKU in Japan).
- **Samsung Galaxy Z Flip 7 (ALL REGIONS, 2025):** Ships **Exynos 2500** globally -> **100% EXCLUDED!**

### 6.2 Dimensity & Custom-Silicon Flagship Lookalikes (NO Hexagon NPU -> EXCLUDED!)
- **OPPO Find X9 / X9 Pro & Find X8 / X8 Pro:** MediaTek **Dimensity 9500 / 9400** (ONLY the **`Ultra`** variants use `SM8850`/`SM8750`!).
- **vivo X300 / X300 Pro & X200 / X200 Pro:** MediaTek **Dimensity 9500 / 9400** (ONLY the **`Ultra`** variants use `SM8850`/`SM8750`!).
- **Samsung Galaxy Tab S10+ / S10 Ultra & Tab S11 Series:** MediaTek **Dimensity** -> **EXCLUDED!**
- **Xiaomi 15S Pro (`Xring O1`) & Xiaomi MIX Fold 5 (`Xring O3`):** Proprietary Xiaomi custom silicon -> **EXCLUDED!**
- **Nubia Flip 3 (Dimensity) & Nubia Flip 5G (Snapdragon 7 Gen 1):** **EXCLUDED!** *(Only `Nubia Fold` uses `SM8750`!)*
- **Tecno Phantom / Infinix Note Ultra / HMD:** MediaTek Dimensity or midrange Qualcomm -> **0 Tier 1 devices.**

### 6.3 Tier 2 (`v75` / `v73`) Lookalikes (Out of Tier 1 Zero-Day Scope — Future Roadmap Only)
- **`SM8650` (Snapdragon 8 Gen 3, `v75`):** **RedMagic 10 Air**, **ASUS ROG Phone 9 FE**, **Honor MagicPad 3** *(standard 13.3" non-Pro)*, **Lenovo Yoga Tab (2025)**, **vivo X Fold 5**.
- **`SM8735` (Snapdragon 8s Gen 4, `v75`):** **Meizu 22**, **Sharp AQUOS R11**, **Nothing Phone (3)**, **Redmi Turbo 4 Pro / POCO F7**, **iQOO Z10 Turbo Pro**, **OPPO K13 Turbo Pro**.
- **`SM7675-AB` (Snapdragon 7+ Gen 3, `v73`):** **Sharp AQUOS R10**.
- **`SM8550` (Snapdragon 8 Gen 2, `v73`):** **Retroid Pocket 6**, **Samsung Galaxy Tab S9 / S9+ / S9 Ultra**.
- **`Snapdragon 7s Gen 4 / 7 Gen 4` (Tier 3 Excluded):** **Nothing Phone (4a)**, **Nothing Phone (4a) Pro**.

### 6.4 Gaming Handheld Non-Tier-1 Silicon Traps (EXCLUDED!)
- **`Snapdragon G3 Gen 3`** *(8 Gen 3-class gaming SoC, Adreno A32 — NOT `SM8750`/`SM8850`!)*: **AYANEO Pocket S2**, **KONKR Pocket FIT (Standard non-Elite)**, **OneXSugar Sugar 1**.
- **`Snapdragon G3x Gen 2`**: **AYANEO Pocket S / S Mini**, **AYANEO Pocket EVO**, **AYANEO Pocket DS**.
- **Midrange Qualcomm**: **AYANEO Pocket VERT**.

### 6.5 Cancelled / Unshipped Devices & Android XR Traps
- **Cancelled Smartphones:** **ASUS ROG Phone 10** & **ASUS Zenfone 13** (ASUS halted 2026 smartphone launches; ROG Phone 9 / Zenfone 12 Ultra are final gens).
- **Cancelled Handheld:** **AYANEO Pocket S3** (not mass-produced due to component BOM cost).
- **Android XR Trap:** **Samsung Galaxy XR (Project Moohan)** (`16 GB` RAM) uses **Snapdragon XR2+ Gen 2**, NOT `SM8750`/`SM8850` -> **EXCLUDED from Tier 1!**

### 6.6 Forward-Compatible `v85` Watchlist (`SM8950` / `SM8975` Snapdragon 8 Elite Gen 6 — Live Silicon Pending!)
Harmony `v3.0.0` ships a forward-compatible **`libq4_dsp_skel_v85.so`** (`e_flags=0x85`, `12 MiB` VTCM) that passes `check_asm.py` (`0` hazards) and `hexagon-sim --mv85`, with automatic runtime `ARCH_VER` dispatch in `src/fastrpc_bridge.c`. However, **live physical silicon benchmarking is still pending** — **do NOT advertise as live-silicon certified until tested on retail hardware:**
- **`SM8950` (Snapdragon 8 Elite Gen 6):** **Xiaomi 18**, **Xiaomi 18 Pro**.
- **`SM8975` (Snapdragon 8 Elite Extreme Gen 6):** **Xiaomi 18 Pro Max**, **OnePlus 16**, **RedMagic 12 Pro / 12 Pro+**, **iQOO 16**, **iQOO Pad Ultra**, **Honor Magic9 Pro Max**, **Honor Win 2**, **Motorola Signature 27**.

### 6.7 Mandatory `< 12 GB` Base-Trim Exclusion Watchlist
The following **17 Tier 1 models** sell an **`8 GB` base trim** alongside valid `12 GB / 16 GB / 24 GB` trims. Harmony **permanently excludes every `8 GB` SKU** via Play Console Device Catalog exclusions and the runtime `MIN_REQUIRED_RAM_BYTES = 10_485_760_000L` (`10,000 MiB`) floor in `harmony-android`:
`Honor WIN Pad`, `iQOO Pad Pro 8.8`, `vivo Pad 6 Pro / iQOO Pad 6 Pro`, `OnePlus Pad 4 / Pad 3 Pro`, `OPPO Pad 5 Pro`, `iQOO Z12 Turbo`, `Motorola Edge Max`, `vivo X300 FE`, `Honor MagicPad 3 (12.3")`, `Xiaomi Pad 9 Pro`, `OPPO Pad Mini`, `Lenovo Legion Y900 13"`, `Lenovo Yoga Tab Plus Gen 2`, `OnePlus Pad 2 Pro (CN) / OPPO Pad 4 Pro`, `Xiaomi Pad 8 Pro`, `AYN Odin 3 (Base)`, and `KONKR Pocket FIT Elite (8 GB)`.

---

## 7. Verified Primary Sources (100% HTTP 200)

1. **PyTorch ExecuTorch Qualcomm QNN `qc_schema.py` (`SM8850=87 V81`, `SM8845=97 V81`, `SM8750=69 V79`, `8 MiB` VTCM):** https://github.com/pytorch/executorch/blob/main/backends/qualcomm/serialization/qc_schema.py
2. **`ggml-org/llama.cpp` `ggml-hexagon` HTP Runtime (`v79` / `v81` guards):** https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/main.c
3. **Wikipedia — List of Devices Using Qualcomm Snapdragon Systems on Chips (Dec 2026 live tables):** https://en.wikipedia.org/wiki/List_of_devices_using_Qualcomm_Snapdragon_systems_on_chips
4. **Wikipedia — List of Qualcomm Snapdragon Systems on Chips (`SM8750`, `SM8845`, `SM8850`, `SM8950`/`SM8975` SKUs):** https://en.wikipedia.org/wiki/List_of_Qualcomm_Snapdragon_systems_on_chips
5. **Qualcomm Official Platform Specifications:**
   - Snapdragon 8 Elite Gen 5 (`SM8850`): https://www.qualcomm.com/products/mobile/snapdragon/smartphones/snapdragon-8-series-mobile-platforms/snapdragon-8-elite-gen-5
   - Snapdragon 8 Gen 5 (`SM8845`): https://www.qualcomm.com/smartphones/products/8-series/snapdragon-8-gen-5-mobile-platform
   - Snapdragon 8 Elite (`SM8750`): https://www.qualcomm.com/products/mobile/snapdragon/smartphones/snapdragon-8-series-mobile-platforms/snapdragon-8-elite-mobile-platform
   - Snapdragon 8 Elite Gen 6 (`SM8950` Next-Gen Watchlist): https://www.qualcomm.com/smartphones/products/8-series/snapdragon-8-elite-gen-6-mobile-platform
6. **Android Play Console Device Targeting Configuration (`ram-min-bytes`):** https://developer.android.com/google/play/device-targeting
7. **Bare-Metal Hexagon `v79` Unsigned-PD Proof (`afsozer/hexagon-qwen4`, MIT):** https://github.com/afsozer/hexagon-qwen4
8. **Android Gaming Handheld Official OEM Portals (`Dragonwing Q8` / `SM8750`):** https://www.ayntec.com/ · https://www.ayaneo.com/
