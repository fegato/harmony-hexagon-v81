<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Engine `v2.0.0` — Bare-Metal Qualcomm Hexagon `v81`/`v79` + Adreno + ARM64 Inference Suite

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Verification: TRUST.md](https://img.shields.io/badge/Verification-TRUST.md-blue.svg)](TRUST.md)
[![Target: Hexagon v81 / v79](https://img.shields.io/badge/DSP-Hexagon%20v81%20%7C%20v79%20(SM8750--SM89xx)-red.svg)](docs/SUPPORTED_DEVICES_MATRIX.md)
[![Model: Qwen4-35B-A3B](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20(55.48B)%20%2B%20FLUX.2%20%2B%20Waraqa%20OCR-purple.svg)](docs/QWEN4_MATH_SPEC.md)
[![Status: Engine v2.0.0](https://img.shields.io/badge/Engine-v2.0.0%20%7C%20390--397%20tok%2Fs%20Prefill%20%7C%2046.2%20tok%2Fs%20zm%20%7C%2013.04s%20FLUX.2%20%7C%20216ms%20OCR-brightgreen.svg)](docs/SCORECARD.md)

**Harmony** is a from-scratch, zero-framework, bare-metal **C11 + Hexagon `v81`/`v79` VLIW/HVX/HMX + Adreno OpenCL/Vulkan + ARM64 `I8MM`/`SDOT`/NEON** on-device inference suite and hardware co-designed quantization toolchain (`TILE32`, `FNT-i8`, `FITQ32`, `V5-A`, `Q4E2`, `Q4IMG`, `Q4OCR001`). **Engine `v2.0.0`** unifies four silicon-verified on-device engines for retail unrooted **`>= 12 GB` RAM** Snapdragon flagships (**`SM8975`, `SM8950`, `SM8850`, `SM8845`, `SM8835`, `SM8750`**, and forward-compatible **`SM89xx`/`SM9xxx`** platforms):

1. **Bare-Metal `Qwen4-35B-A3B` (55.48B) Hexagon `v81`/`v79` LLM Engine (`dsp/`, `src/`):** `V5-A` Solo NPU `P=2000` **`390–397 tok/s`** (`5.04–5.13 s`; **`436–478+ tok/s`** zero-wait NPU prefill compute) and **`DFlash2` `K=8` Tree** **`46.2 tok/s`** zero-miss (`95%` accept, `AL=6.40`, `0` scalar / `0` `tile32` fallbacks).
2. **Bare-Metal Hexagon `v81`/`v79` + Adreno OpenCL Image Engine (`dsp_img/`, `src_img/`):** **`FLUX.2-klein-4B`** (`4` steps, `512×512`) = **`13.04 s`** (`30.05×`), **`Ming-Image-0.2-Design`** (`12` steps, `512×512`) = **`42.17 s`** (`9.29×`), with zero-OOM `Qwen4` suspend/resume handoff.
3. **Bare-Metal ARM64 `I8MM`/`SDOT` Waraqa v1 Arabic OCR (`src_ocr/`, `hw_quant/ocr/`):** **`199 KB`** `libharmony_ocr_engine.so` (`16 SMMLA` + `16 SDOT` + `32` ARMv8-A HW `SHA-256`, `0` external deps, `16 KB` `PT_LOAD`) + **`13.50 MB`** `waraqa_v1_q8.q4ocr` (`0.00%` CER on real Arabic book pages): **`28.9 ms`** startup, **`216 ms`** real Arabic page, **`1.36 s`** full 30-line classical Arabic book page, **`< 30 MB` RAM** (zero `Qwen4` NPU unload).
4. **Tier-1 Snapdragon Flagship Support (`>= 12 GB` RAM):** Dual `v81` (`0x81`) + `v79` (`0x79`) DSP skeletons spanning **129+ verified Tier-1 hardware models** ([`docs/TIER1_ALL_DEVICES.md`](docs/TIER1_ALL_DEVICES.md), [`docs/SUPPORTED_DEVICES_MATRIX.md`](docs/SUPPORTED_DEVICES_MATRIX.md)).

---

## Verification Boundary & Trust Model ([`TRUST.md`](TRUST.md))

Harmony separates **mechanically enforced build gates**, **oracle-tested parity**, and **explicit platform assumptions** in [**`TRUST.md`**](TRUST.md):

- **Mechanically Verified on Every Build ([`tests/run_v20_release_gate.py`](tests/run_v20_release_gate.py)):** Static Hexagon `v81`/`v79` ELF/ASM audit (`tests/check_asm.py --strict-needed --strict-qf32-phi --max-frame-bytes 4096`: `0` spills, `0` nested calls, `0` banned `.sf` ops, `0` `DT_NEEDED`, `<= 4096 B` frames), 4-thread `hexagon-sim` E2E gates (`dma_oob=0`, `dma_overlap=0`, `fails=0`, `0` 4 MiB TLB crossings), ARM64 `16 KB` `PT_LOAD` (`0x4000`) & `AAPCS64`/`0`-relocation OCR ELF audits, frozen JNI export surfaces (`11` LLM + `6` OCR + `6` Image), Adreno Vulkan SPIR-V 1.6 guardrails (`G1–G4`), load-time ARMv8-A HW `SHA-256` on `.q4ocr` + allowlisted manifest `SHA-256` on `.q4rm`/`.q4sc`/`.q4d`/`.q4img`/`.q4e2`/`.q4v`, and `0` telemetry / `FORBIDDEN_PERMS_COUNT=0` (Google Play flavor).
- **Oracle-Tested Parity:** `test_golden_host --unit-only` (`total_fails=0`), `test_kernels_sim` & `test_fitq_sim` (`fails=0`, `mism=0`), `1,312/1,312` host C11 unit tests, `35/35` OCR unit tests (`0.00%` CER), `400/400` Play + `400/400` Sideload Android unit tests, and live `SM8850` silicon accuracy (`strat60`, `BFCL v4`, `DFlash2` greedy parity, real image quality).
- **Explicit TCB & `v2.1` Hardening:** Qualcomm FastRPC/QuRT/cDSP firmware, Android OS/Bionic/ART, Adreno drivers, and compilers are documented as trusted platform components; `ASan`/`UBSan`, `libFuzzer`, and `CBMC`/Clang Static Analyzer parser hardening are tracked in [`ROADMAP.md`](ROADMAP.md) and [`TRUST.md`](TRUST.md) §4.

---

## 3-Pillar Harmony Ecosystem

This repository (`midhatn/harmony-hexagon-v81`) is the **pure bare-metal inference engine, DSP/ARM64 assembly, runtime library, and quantization toolchain**. The standalone Android application and model weights live in their own decoupled repositories:

| Pillar | Repository | Role & Decoupling Contract |
| :--- | :--- | :--- |
| **1. Bare-Metal Engine & Quant Toolchain *(this repo)*** | [**`midhatn/harmony-hexagon-v81`**](https://github.com/midhatn/harmony-hexagon-v81) (**Engine `v2.0.0`**) | Bare-metal Hexagon `v81`/`v79` VLIW/HVX/HMX LLM (`dsp/`) & Image (`dsp_img/`) skeletons (`0 DT_NEEDED`), ARM64 C11/NEON/`I8MM`/`SDOT` host runtimes & Play-compliant `16 KB` `PT_LOAD` JNI libraries (`libharmony_engine.so`, `libharmony_image_engine.so`, `libharmony_ocr_engine.so`; `1,312/1,312` host + `35/35` OCR unit tests PASS), automated 4-pillar release gate (`tests/run_v20_release_gate.py`), transparent verification spec ([`TRUST.md`](TRUST.md)), and `TILE32`/`FNT-i8`/`FITQ`/`V5-A`/`Q4E2`/`Q4IMG`/`Q4OCR001` quantization & packing tools (`hw_quant/`, `tools/`). **`android/` is excluded from this repo.** |
| **2. Standalone Android 16 App** | [**`midhatn/harmony-android`**](https://github.com/midhatn/harmony-android) (`Apache-2.0`) | **"Harmony: Chat with Qwen4"** — Jetpack Compose Android 16 client decoupled from the engine via SHA-256-pinned `ENGINE_VERSION.json`, Day-One bundled Waraqa v1 Arabic OCR (`< 30 MB` RAM) + Hybrid Vision Auto-Grounding, zero-OOM `FLUX.2`/`Ming-Image` NPU handoff (`FAULT_RECONCILE` lease machine), 1-tap `Compact Q4 (~21 GB)` vs `Max Intel INT8 (~32 GB)` Engram onboarding, BYOM loader, `DFlash2` `K=8` Spine-Tree Speculation, `.q4state` Session Resume, and `127.0.0.1:8080/v1` OpenAI + `logprobs` server. Verified **`400/400` Play + `400/400` Sideload** unit tests, `FORBIDDEN_PERMS_COUNT=0`, & `16 KB` `zipalign -c -P 16 4` PASS. |
| **3. Companion Model Hub** | [**`MidhatN/Qwen4-35B-A3B-HexagonV81`**](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81) (**PUBLIC LIVE**) | Self-contained Apache-2.0 packed weights (`V5-A` currently shipped default trunk, `V6-B` Monotonic-Plus in final verification, `Q4`/`I8` Engram, 27L `Q8_0` ViT Vision, `DFlash2` drafter, `Swift-Qwen4` overlay, `tokenizer.q4t`), allowlisted `SHA-256` manifests ([`docs/hf_release/MANIFEST_SCHEMA.md`](docs/hf_release/MANIFEST_SCHEMA.md)), charts, and `model-index` benchmarks. |

> **Contributors & AI Agents (All Providers):** Read [**`AGENTS.md`**](AGENTS.md) first (single source of truth; mirrored by thin pointers in `CLAUDE.md`, `GEMINI.md`, and `.github/copilot-instructions.md`), review [**`TRUST.md`**](TRUST.md) for verification boundaries, check [**`HANDOFF.md`**](HANDOFF.md) & [**`ROADMAP.md`**](ROADMAP.md) for active milestones, and follow [**`CONTRIBUTING.md`**](CONTRIBUTING.md) before opening an Issue or PR.
>
> **Flagship Errata Report:** Read [**`BUGS_AND_SILICON_ERRATA.md`**](BUGS_AND_SILICON_ERRATA.md) and [**`docs/NO_GO_GRAVEYARD.md`**](docs/NO_GO_GRAVEYARD.md) for the complete, reproducible engineering catalog of **every Hexagon `v81`/`v79` ISA/silicon erratum, Android 16 FastRPC/kernel trap, real-weight parity bug, `O(n²)` scaling defect, and negative result** discovered and fixed on real silicon.

---

## Supported Devices — Tier 1 Zero-Day (`129` Verified Models Worldwide, `>= 12 GB` RAM Only)

> **Hard Memory Policy:** Harmony supports **STRICTLY `>= 12 GB` RAM** Snapdragon devices across **129 verified hardware models (`155+` regional/edition SKUs, `23` OEMs, `22` built-in active-fan devices)**: **`116` models** with **`16 GB / 24 GB` Recommended** (`>= 14.5 GiB` `MemTotal` -> `100%`-RAM trunk + in-RAM `Q4PC` LRU + optional Calibrated Top-16) and **`13` models** capped at **`12 GB`-Only Supported** (UFS-streaming / Compact mode). **ALL `< 12 GB` (`8 GB` or lower) SKUs and ALL non-Qualcomm SoCs are permanently excluded.** Full searchable tables & primary sources: [**`docs/TIER1_ALL_DEVICES.md`**](docs/TIER1_ALL_DEVICES.md) · Silicon & Play Console targeting matrix: [**`docs/SUPPORTED_DEVICES_MATRIX.md`**](docs/SUPPORTED_DEVICES_MATRIX.md).

### Tier 1 Zero-Day SoC & Form-Factor Summary (`0` DSP / Host Edits Required)

| Tier & Snapdragon SoC (Hexagon ISA · Adreno GPU) | Status | Smartphones | Gaming Phones | Foldables & Flips | Tablets | Handhelds | Dev Kits / SOMs | **Total** | `16/24 GB` / `12 GB` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Tier 1A · `SM8850` Family** *(8 Elite Gen 5 · `v81` `8` HVX `40b` VA · Adreno `840`)* | **Live Verified** | 26 | 10 | 6 | 8 | 0 | 1 | **51** | `47` / `4` |
| **Tier 1B · `SM8845`** *(8 Gen 5 · `v81` `8` HVX `40b` VA · Adreno `829` HPM-safe)* | **Zero-Day Beta** | 9 | 1 | 1 | 4 | 0 | 0 | **15** | `11` / `4` |
| **Tier 1C · `SM8750` Family / `Q-8750`** *(8 Elite · `v79` `6` HVX `32b` VA · Adreno `830`)* | **Zero-Day Beta** | 30 | 11 | 10 | 7 | 3 | 2 | **63** | `58` / `5` |
| **ALL TIER 1 ZERO-DAY TOTAL** | **Zero-Day Ready** | **65** | **22** | **17** | **19** | **3** | **3** | **129** | **`116` / `13`** |

### Complete Verified 129-Device Roster (Expand by SoC Family — All 6 Form Factors)

<details>
<summary><strong>Tier 1A — Snapdragon 8 Elite Gen 5 (<code>SM8850</code> · Hexagon v81 · Adreno 840 · Live Verified): All 51 Verified Devices (47 × 16/24 GB Rec, 4 × 12 GB Only)</strong></summary>

#### Smartphones (26)
- **`16 GB / 24 GB` Recommended (24):** **Galaxy S26 Ultra** (`SM8850-1-AD`, `12 GB`, **`16 GB`** *(512 GB / 1 TB)*); **Xiaomi 17** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Pro Max** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Max** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Ultra Leica Edition** *(CN)* / **Leica Leitzphone powered by Xiaomi** *(Global)* (`SM8850-AC`, **`16 GB`**); **Redmi K90 Pro Max** *(CN, incl. Lamborghini Ed.)* / **POCO F8 Ultra** *(Global)* (`SM8850-AC`, `12 GB`, **`16 GB`**); **Redmi K100 Pro Max** *(CN)* / **POCO F9 Ultra** *(Global)* (`SM8850-AC`, **`16 GB`**); **Redmi K100 Pro** *(CN)* / **POCO F9 Pro** *(Global)* (`SM8850-1-AB`, `12 GB`, **`16 GB`**); **OnePlus 15** (`SM8850-AC`, `12 GB`, **`16 GB`**); **OnePlus 15T** (`SM8850-AC`, `12 GB`, **`16 GB`**); **OPPO Find X9 Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(Ultra ONLY — base/Pro Dimensity excluded)*; **vivo X300 Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(Ultra ONLY — base/Pro Dimensity excluded)*; **Realme GT 8 Pro** *(incl. Aston Martin F1 Limited Edition)* (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Magic8** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Magic8 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Magic8 RSR (Porsche Design)** (`SM8850-AC`, **`16 GB`**, **`24 GB`**); **Honor Magic9** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Magic9 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Robot Phone** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Nubia Z80 Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Nubia NaviX Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Sony Xperia 1 VIII** (`SM8850-AC`, `12 GB`, **`16 GB`** *(select trims)*).
- **`12 GB`-Only Supported (2):** **Galaxy S26+** *(US / Canada / China / Japan ONLY)* (`SM8850-1-AD`, `12 GB`) *(US/CA/CN/JP ONLY; EU/KR/IN/RoW Exynos 2600 excluded)*; **Galaxy S26** *(US / Canada / China / Japan ONLY)* (`SM8850-1-AD`, `12 GB`) *(US/CA/CN/JP ONLY; EU/KR/IN/RoW Exynos 2600 excluded)*.

#### Gaming Phones (10)
- **`16 GB / 24 GB` Recommended (10):** **RedMagic 11 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**, **`24 GB`**) *(Live Verified Ref; active fan)*; **RedMagic 11 Pro+** *(incl. Golden Saga Limited Edition 24 GB)* (`SM8850-AC`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 11S Pro** (`SM8850-1-AD`, `12 GB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 11S Pro+** (`SM8850-1-AD`, **`16 GB`**, **`24 GB`**) *(active fan)*; **iQOO 15** (`SM8850-AC`, `12 GB`, **`16 GB`**); **iQOO 15 Ultra** (`SM8850-AC`, **`16 GB`**, **`24 GB`**) *(active fan)*; **iQOO Neo 12** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(active fan)*; **Honor Win** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(active fan)*; **OnePlus Ace 7 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(active fan)*; **OnePlus Ace 7** (`SM8850-1-AB`, `12 GB`, **`16 GB`**) *(active fan)*.

#### Foldables & Flips (6)
- **`16 GB / 24 GB` Recommended (5):** **Galaxy Z Fold 8** (Book, `SM8850-1-AD`, `12 GB`, **`16 GB`** *(1 TB)*); **Galaxy Z Fold 8 Ultra** (Book, `SM8850-1-AD`, **`16 GB`**); **Samsung W27** *(China Telecom Luxury Ed.)* (Book, `SM8850-1-AD`, **`16 GB`**); **Honor Magic V6** (Book, `SM8850-AC`, `12 GB`, **`16 GB`**); **OPPO Find N6** (Book, `SM8850-5-AC` *(7C)* / `-AC`, `12 GB`, **`16 GB`**).
- **`12 GB`-Only Supported (1):** **Galaxy Z Flip 8** *(US / Canada / China ONLY)* (Flip, `SM8850-1-AD`, `12 GB`) *(US/CA/CN ONLY; RoW Exynos 2600 excluded)*.

#### Tablets & Gaming Tablets (8)
- **`16 GB / 24 GB` Recommended (7):** **Legion Y700 Gen 5 / Y700 AI** *(CN)* / **Legion Tab Gen 5** *(Global)* (`8.8"` 165 Hz, `SM8850-1-AD` / `-AC`, `12 GB`, **`16 GB`**, **`24 GB`**); **RedMagic Astra 2** *(Global)* / **Gaming Tablet 5 Pro** *(CN)* (`9.06"` 185 Hz OLED, `SM8850-AC`, `12 GB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **Honor MagicPad 3 Pro (13.3")** (`13.3"`, `SM8850-AC`, `12 GB`, **`16 GB`**); **iQOO Pad Pro 8.8** (`8.8"` 165 Hz OLED, `SM8850-AC`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*) *(active fan)*; **vivo Pad 6 Pro** / **iQOO Pad 6 Pro** (`13.2"` 4K 144 Hz, `SM8850-AC`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*); **OnePlus Pad 4** *(Global)* / **OnePlus Pad 3 Pro** *(CN)* (`13.2"` 3.4K 144 Hz, `SM8850-AC`, `12 GB`, **`16 GB`** *(CN Pro; exclude 8 GB!)*) *(>=12 GB trims only)*; **OPPO Pad 5 Pro** *(CN)* (`13.2"` 3.4K 144 Hz, `SM8850-AC`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*).
- **`12 GB`-Only Supported (1):** **Honor WIN Pad** *(Honor WIN Tablet)* (`8.4"` 240 Hz OLED, `SM8850-AC`, `12 GB` *(exclude 8 GB!)*) *(active fan)*.

#### Other / Rugged / XR / Dev Kits (1)
- **`16 GB / 24 GB` Recommended (1):** **Qualcomm SM8850 QRD / MTP / HDK** (Reference Phone / Dev Kit, `SM8850-AC`, `12 GB`, **`16 GB`**, **`24 GB`**).

</details>

<details>
<summary><strong>Tier 1B — Snapdragon 8 Gen 5 (<code>SM8845</code> · Hexagon v81 · Adreno 829 · Zero-Day Beta): All 15 Verified Devices (11 × 16 GB Rec, 4 × 12 GB Only)</strong></summary>

#### Smartphones (9)
- **`16 GB / 24 GB` Recommended (6):** **OnePlus Ace 6T** *(CN)* / **OnePlus 15R** *(Global / India)* (`SM8845`, `12 GB`, **`16 GB`**); **iQOO Z11 Turbo** *(CN)* / **iQOO 15R** *(India / Global)* (`SM8845`, `12 GB`, **`16 GB`**); **Realme Neo 8** (`SM8845`, `12 GB`, **`16 GB`**); **Motorola Signature** (`SM8845`, `12 GB`, **`16 GB`**); **vivo S50 Pro mini** *(CN)* / **vivo X300 FE** *(Global)* (`SM8845`, `12 GB`, **`16 GB`** *(CN only; exclude 8 GB!)*) *(>=12 GB trims only)*; **Honor 700 Pro** (`SM8845`, `12 GB`, **`16 GB`**).
- **`12 GB`-Only Supported (3):** **iQOO Z12 Turbo** (`SM8845`, `12 GB` *(exclude 8 GB!)*); **Motorola Edge Max** *(Edge 70 Max)* (`SM8845`, `12 GB` *(exclude 8 GB!)*); **vivo X300 E** (`SM8845`, `12 GB`).

#### Gaming Phones (1)
- **`16 GB / 24 GB` Recommended (1):** **Lenovo Legion Y70 (2026)** (`SM8845`, `12 GB`, **`16 GB`**).

#### Foldables & Flips (1)
- **`16 GB / 24 GB` Recommended (1):** **Motorola Razr Fold** *(2026)* (Book, `SM8845`, **`16 GB`**).

#### Tablets (4)
- **`16 GB / 24 GB` Recommended (3):** **Honor MagicPad 4** (`12.3"` 165 Hz OLED, `SM8845`, `12 GB`, **`16 GB`**); **Honor MagicPad 3 (12.3" OLED)** (`12.3"` OLED, `SM8845`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*); **Xiaomi Pad 9 Pro** (`3.2K` 144 Hz, `SM8845`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*).
- **`12 GB`-Only Supported (1):** **OPPO Pad Mini** (`8.8"` 2.5K 144 Hz AMOLED, `SM8845`, `12 GB` *(exclude 8 GB!)*).

</details>

<details>
<summary><strong>Tier 1C — Snapdragon 8 Elite / Dragonwing Q-8750 (<code>SM8750</code> · Hexagon v79 · Adreno 830 · Zero-Day Beta): All 63 Verified Devices (58 × 16/24 GB Rec, 5 × 12 GB Only)</strong></summary>

#### Smartphones (30)
- **`16 GB / 24 GB` Recommended (26):** **Galaxy S25 Ultra** (`SM8750-AC`, `12 GB`, **`16 GB`** *(select 1 TB)*) *(proven v79)*; **Xiaomi 15** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Xiaomi 15 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Xiaomi 15 Ultra** (`SM8750-AB`, `12 GB`, **`16 GB`**) *(proven v79)*; **Redmi K80 Pro** *(CN, incl. Lamborghini Ed.)* / **POCO F7 Ultra** *(Global)* (`SM8750-AB`, `12 GB`, **`16 GB`**); **Redmi K90** *(CN)* / **POCO F8 Pro** *(Global)* (`SM8750-AB`, `12 GB`, **`16 GB`**); **Redmi K90 Ultra** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Redmi K100** *(Base)* (`SM8750-AB`, `12 GB`, **`16 GB`**); **OnePlus 13** (`SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`** *(CN)*); **OnePlus 13T** *(CN)* / **OnePlus 13s** *(India / Global)* (`SM8750-AB`, `12 GB`, **`16 GB`** *(13T CN only)*); **OnePlus Ace 5 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**); **OnePlus Ace 6** (`SM8750-AB`, `12 GB`, **`16 GB`**); **OPPO Find X8 Ultra** (`SM8750-AB`, `12 GB`, **`16 GB`**) *(Ultra ONLY — base/Pro Dimensity excluded)*; **vivo X200 Ultra** (`SM8750-AB`, `12 GB`, **`16 GB`**) *(Ultra ONLY — base/Pro Dimensity excluded)*; **Realme GT 7 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Realme GT 7 Pro Racing Edition** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Realme GT 8** *(CN Standard)* (`SM8750-AB`, `12 GB`, **`16 GB`**); **Honor Magic7** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Honor Magic7 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**) *(proven v79)*; **Honor Magic7 RSR (Porsche Design)** (`SM8750-AB`, **`16 GB`**, **`24 GB`**); **Honor 500 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Honor 600 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Nubia Z70 Ultra** (`SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`**); **Nubia Z70S Ultra** *(incl. Photographer Edition)* (`SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`**); **ASUS Zenfone 12 Ultra** (`SM8750-AB`, `12 GB`, **`16 GB`**); **VERTU Agent Q** (`SM8750-AB`, **`16 GB`**).
- **`12 GB`-Only Supported (4):** **Galaxy S25+** (`SM8750-AC`, `12 GB`); **Galaxy S25** (`SM8750-AC`, `12 GB`); **Galaxy S25 Edge** (`SM8750-AC`, `12 GB`); **Sony Xperia 1 VII** (`SM8750-AB`, `12 GB`).

#### Gaming Phones (11)
- **`16 GB / 24 GB` Recommended (11):** **RedMagic 10 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 10 Pro+** *(incl. RedMagic X Golden Saga 24 GB)* (`SM8750-AB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 10S Pro** (`SM8750-AC`, `12 GB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 10S Pro+** (`SM8750-AC`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 11 Air** *(2026)* (`SM8750-AB`, `12 GB`, **`16 GB`**) *(active fan)*; **ASUS ROG Phone 9** (`SM8750-AB`, `12 GB`, **`16 GB`**); **ASUS ROG Phone 9 Pro** *(incl. Pro Edition 24 GB)* (`SM8750-AB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **iQOO 13** (`SM8750-AB`, `12 GB`, **`16 GB`**); **iQOO Neo 11** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Honor GT Pro** (`SM8750-AC`, `12 GB`, **`16 GB`**); **Honor Win RT** (`SM8750-AB`, `12 GB`, **`16 GB`**) *(active fan)*.

#### Foldables & Flips (10)
- **`16 GB / 24 GB` Recommended (9):** **Galaxy Z Fold 7** (Book, `SM8750-AC`, `12 GB`, **`16 GB`** *(1 TB)*); **Samsung W26** *(China Telecom Luxury Ed.)* (Book, `SM8750-AC`, **`16 GB`**); **Galaxy Z TriFold** *(Late 2025)* (Tri-Fold, `SM8750-AC`, **`16 GB`**); **OPPO Find N5** (Book, `SM8750-3-AB` *(7C)*, **`16 GB`**); **Honor Magic V5** (Book, `SM8750-AB`, `12 GB`, **`16 GB`**); **Xiaomi MIX Flip 2** (Flip, `SM8750-AB`, `12 GB`, **`16 GB`**); **Motorola Razr 60 Ultra** *(Global)* / **Razr Ultra 2025** *(US)* (Flip, `SM8750-AB`, **`16 GB`**) *(proven v79)*; **Motorola Razr 70 Ultra** *(Apr 2026)* (Flip, `SM8750-AB`, **`16 GB`**); **VERTU Quantum Flip** (Flip, `SM8750-AB`, **`16 GB`**).
- **`12 GB`-Only Supported (1):** **Nubia Fold** *(Dec 2025)* (Book, `SM8750-AB`, `12 GB`).

#### Tablets & Gaming Tablets (7)
- **`16 GB / 24 GB` Recommended (7):** **RedMagic Astra** *(Global)* / **Gaming Tablet 3 Pro** *(CN)* (`9.06"` OLED, `SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **Lenovo Legion Y700 (Gen 4 / 2025)** (`8.8"` 165 Hz, `SM8750-AB`, `12 GB`, **`16 GB`**); **Lenovo Legion Y900 13" (2026)** (`13.0"` 4K 144 Hz, `SM8750-AB`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*); **Lenovo Yoga Tab Plus Gen 2 (Late 2026)** (`13.0"` 4K 144 Hz, `SM8750-AB`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*); **OnePlus Pad 3** *(Global)* / **OnePlus Pad 2 Pro** *(CN)* (`13.2"` 3.4K 144 Hz, `SM8750-AB`, `12 GB`, **`16 GB`** *(exclude 8 GB CN!)*); **OPPO Pad 4 Pro** *(CN)* (`13.2"` 3.4K 144 Hz, `SM8750-AB`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*); **Xiaomi Pad 8 Pro** (`11.2"` 3.2K 144 Hz, `SM8750-AB`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*).

#### Android Gaming Handhelds (3)
- **`16 GB / 24 GB` Recommended (3):** **AYN Odin 3** *(Pro / Max / Ultra trims ONLY)* (`6.0"` 120 Hz AMOLED, `Dragonwing Q8` *(modem-less `SM8750`)*, `12 GB` *(Pro)*, **`16 GB`** *(Max)*, **`24 GB`** *(Ultra)*) *(>=12 GB trims only; active fan)*; **AYN Odin 3 Portal** (`7.0"` 120 Hz AMOLED, `Dragonwing Q8` *(modem-less `SM8750`)*, `12 GB`, **`16 GB`** *(exclude any 8 GB!)*) *(active fan)*; **KONKR Pocket FIT Elite** *(12 / 16 / 24 GB trims ONLY)* (`6.0"` 144 Hz LCD, `SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`** *(B.Duck Ed.)*) *(>=12 GB trims only; active fan)*.

#### Other / Rugged / XR / Dev Kits & Embedded SOMs (2)
- **`16 GB / 24 GB` Recommended (2):** **Qualcomm SM8750 QRD / MTP / HDK** (Reference Phone / Dev Kit, `SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`**); **TurboX C8750 SOM / Dragonwing Q-8750 (`CQ8750S`) Dev Kit** (Embedded SOM / Edge Kit, `Dragonwing Q-8750` *(`SM8750` edge)*, **`16 GB`** *(arch supports up to 24 GB)*) *(UFS 3.1 SOM)*.

</details>

### Planned / Future Roadmap (Tier 2 — NOT Zero-Day) & Critical Exclusion Traps

- **Tier 2 — Planned / Future Roadmap (`>= 12 GB` Trims Only, NOT Zero-Day):** `Hexagon v75` (`SM8650` Snapdragon 8 Gen 3, `SM8735` Snapdragon 8s Gen 4) and `Hexagon v73` (`SM8550` Snapdragon 8 Gen 2, `SM8635` 8s Gen 3, `SM7675` 7+ Gen 3) require planned `-mv75` / `-mv73` DSP skeleton ports (see [**`docs/SUPPORTED_DEVICES_MATRIX.md`**](docs/SUPPORTED_DEVICES_MATRIX.md) §2.2 & §3.4).
- **Regional Exynos Splits (Excluded!):** Samsung **Galaxy S26 / S26+** in EU/KR/IN/RoW and **Galaxy Z Flip 8** in RoW/EU/KR/IN ship **Exynos 2600**, and **ALL Galaxy Z Flip 7** units ship **Exynos 2500** (NO Hexagon NPU -> Excluded!). By contrast, Galaxy S26 Ultra, S25 series, Z Fold 7/8, and Z TriFold are 100% Snapdragon worldwide.
- **Dimensity, Custom-Silicon & XR Lookalikes (Excluded!):** Base/Pro **OPPO Find X9/X8** & **vivo X300/X200** (ONLY `Ultra` uses Snapdragon!), **Galaxy Tab S10/S11** (Dimensity), **Xiaomi 15S Pro / MIX Fold 5** (`Xring`), **Nubia Flip** series, **Samsung Galaxy XR** (`XR2+ Gen 2`), and cancelled **ASUS ROG Phone 10 / Zenfone 13**.
- **Gaming Handheld & Tier 2 Lookalike Traps (Excluded!):** Only true **`SM8750` / `Dragonwing Q8`** handhelds (`AYN Odin 3` Pro/Max/Ultra, `AYN Odin 3 Portal`, `KONKR Pocket FIT Elite` `>= 12 GB`) qualify! **EXCLUDED:** `Snapdragon G3 Gen 3` / `G3x Gen 2` handhelds (`AYANEO Pocket S2/S/EVO/DS`, base `KONKR Pocket FIT`, `OneXSugar Sugar 1`, cancelled `Pocket S3`), `Retroid Pocket 6` (8 Gen 2), `RedMagic 10 Air` / `ROG Phone 9 FE` / `vivo X Fold 5` (`SM8650`), `Meizu 22` / `Sharp AQUOS R11` / `Nothing Phone (3)` (`SM8735`), and unverified next-gen `SM8950`/`SM8975` Gen 6 devices (watchlist in [**`docs/TIER1_ALL_DEVICES.md`**](docs/TIER1_ALL_DEVICES.md) §6.6).
- **`< 12 GB` Base-Trim Exclusion & OEM Caveats:** **17 Tier 1 models** also sell an **`8 GB` base trim** (e.g. `Honor WIN Pad`, `iQOO Pad Pro 8.8`, `Xiaomi Pad 8 Pro/9 Pro`, `OPPO Pad Mini`, `AYN Odin 3 Base`, `KONKR Pocket FIT Elite 8 GB`) — **ALL `8 GB` trims are permanently excluded**. On `12 GB` phones, disable OEM **Virtual RAM Expansion** (ColorOS/OxygenOS/HyperOS); on Samsung/HyperOS/handheld ROMs, Harmony's live `nativeProbeNpuFastRpc` probe detects any Knox DEFEX / SELinux restriction cleanly.

---

## Live Status & Verified Records — Harmony Engine `v2.0.0` (Measured on `SM8850` Silicon)

Every number in this repository is strictly measured on real Snapdragon silicon, offline cycle-accurate ISA simulation (explicitly labeled), or real model weights — **zero synthetic benchmarks, zero fabricated estimates** (full verification boundary in [`TRUST.md`](TRUST.md); detailed tables in [`docs/SCORECARD.md`](docs/SCORECARD.md) & [`tests/BENCHMARK_REPORT.md`](tests/BENCHMARK_REPORT.md)).

### Harmony Engine `v2.0.0` — All 4 Locked Pillars

| Pillar | Engine / Subsystems | Verified `SM8850` Silicon & Gate Results |
| :--- | :--- | :--- |
| **Pillar 1 — Bare-Metal Image Engine** | Hexagon `v81`/`v79` + Adreno OpenCL (`dsp_img/`, `src_img/`, `libharmony_image_engine.so`) | **`FLUX.2-klein-4B`** (`4` steps, `512×512`) = **`13.04 s`** (**`30.05×`**) · **`Ming-Image-0.2-Design`** (`12` steps, `512×512`) = **`42.17 s`** (**`9.29×`**) · Zero-OOM `Qwen4` suspend/resume handoff · `16 KB` `PT_LOAD 0x4000`, `6` frozen JNI exports |
| **Pillar 2 — Waraqa v1 Arabic OCR** | Bare-Metal ARM64 `I8MM`/`SDOT` (`src_ocr/`, `hw_quant/ocr/`, `libharmony_ocr_engine.so`) | **`199 KB`** `.so` (`16 SMMLA` + `16 SDOT` + `32` ARMv8-A HW `SHA-256`, `0` external deps, `0` relocations, `AAPCS64` leaf PASS, `16 KB` `PT_LOAD`, `6` frozen JNI exports) + **`13.50 MB`** `waraqa_v1_q8.q4ocr` (**`0.00%` CER** on real Arabic book pages, `35/35` tests PASS): **`28.9 ms`** startup, **`216 ms`** real Arabic page, **`1.36 s`** full 30-line classical Arabic book page, **`< 30 MB` RAM** (zero `Qwen4` NPU unload), Day-One bundled + Hybrid Vision Auto-Grounding |
| **Pillar 3 — `Qwen4-35B-A3B` LLM Engine** | Wave 3D + 3E Bare-Metal Hexagon `v81`/`v79` (`dsp/`, `src/`, `libharmony_engine.so`) | **`0` scalar / `0` `tile32` fallbacks** · **`V5-A` (currently shipped default):** Solo NPU `P=2000` **`390–397 tok/s`** (`5.04–5.13 s`; **`436–478+ tok/s`** zero-wait NPU prefill compute), `hc` **`−302 ms`** (`1,441 → 1,139 ms`), `qsa` **`−113 ms`** (`876 → 763 ms`), `ple` **`−31 ms`** · **`DFlash2` `K=8` Tree:** **`95%` accept (`AL=6.40`)** on 64t / **`85%` (`AL=6.40`)** on 128t, `hc` **`−35%/cyc`**, `W1_SIGN` uDMA `df2` **`−15%/cyc`**, `lm_head` **`21.2–21.6 ms/cyc`**, **`46.2 tok/s`** zero-miss (64t) / **`30.1 tok/s`** wall (**`37.5 tok/s`** zero-miss, 128t) · *(`Harmony V6-B` Monotonic-Plus is in final build & live-silicon verification; exact `V6-B` figures will be stamped once live-verified.)* |
| **Pillar 4 — Tier-1 Snapdragon Flagship Support (`>= 12 GB` RAM)** | Dual `v81` (`0x81`) + `v79` (`0x79`) DSP skeletons (`0 DT_NEEDED`, `<= 4096 B` frames) | Supports **`SM8975`, `SM8950`, `SM8850`, `SM8845`, `SM8835`, `SM8750`**, and forward-compatible **`SM89xx`/`SM9xxx`** flagships (`>= 12 GB` RAM only); `1,312/1,312` host C11 + `400/400` Play + `400/400` Sideload Android tests PASS |

#### Final Engine `v2.0.0` DSP Skeleton Gate Summary (`dsp/build/libq4_dsp_skel{,_v79}.so`)
- **`libq4_dsp_skel.so` (`v81`, `1,529,792 B`)** & **`libq4_dsp_skel_v79.so` (`v79`, `1,517,568 B`):** `0` compiler warnings, `e_flags=0x81`/`0x79`, `0 DT_NEEDED`, `0` inner-loop stack spills, `0` nested calls, `0` banned IEEE `.sf` ops, `allocframe <= 4096 B`, `test_golden_host --unit-only` `total_fails=0`, `test_kernels_sim` & `test_fitq_sim` `fails=0` (`v81`+`v79`), 4T `-mv81na_3` `fails=0, dma_oob=0, dma_overlap=0`.

### 0A. Historical `SM8850` `v1.0.0-arm32c` Milestone (`arm32c_v10_final_{v81,v79}.so`, Stock `2,112 MHz`, `scalar_fallbacks=0`)
- **Active Release Binaries (`0` FastRPC IDL changes, `0` scalar fallbacks, `HYGIENE_LEAKS=0`):**
  - `arm32c_v10_final_v81.so` (== `libq4_dsp_skel.so`): `1,147,616 B`, SHA-256 `822ad01517806933...`, `e_flags=0x81`, `0 DT_NEEDED`, `SONAME=[libq4_dsp_skel.so]`, `spills=0`, `calls=0`, `banned_ieee=0`, `q4_qsa_layer_forward=24 B`, `MAX_ALLOCFRAME=3,656 B`, `HMX_DEEP_HVX0=11/11`, `test_golden_host` `fails=0`, `hexagon-sim --mv81` `fails=0`.
  - `arm32c_v10_final_v79.so` *(SM8750 Beta, == `libq4_dsp_skel_v79.so`)*: `1,135,392 B`, SHA-256 `abba4be24338b63f...`, `e_flags=0x79`, `0 DT_NEEDED`, `SONAME=[libq4_dsp_skel.so]`, `MAX_ALLOCFRAME=3,656 B`, `HMX_DEEP_HVX0=11/11`, `hexagon-sim --mv79` `fails=0`.
  - `libharmony_engine.so`: `1,238,072 B`, SHA-256 `bcfb5708ca20a1a0...`, `4× LOAD 0x4000`, `5` public NDK `NEEDED`, `JNI_EXPORT_COUNT=8` (zero-JNI-break env vars for `.q4state`, Two-Pass `K_super`, overlay, RAM LRU, Top-K).
  - `q4-npu`: `1,252,232 B`, SHA-256 `953e7fe83d6999bb...`, `4 NEEDED`, `0` `libvulkan.so` in `DT_NEEDED`, **`963/963` host unit tests PASS**.
- **Track A — `Harmony V4 AC FITQ32` + `Q4` Page-4K Engram (`arm32c_v10_final_v81.so`, Stock `2,112 MHz`, `scalar_fallbacks=0`):**
  - **`P=2000` Warm Prefill:** **`151.89 tok/s`** (`13.17 s`, `K_super=1024`, **SOLO NPU `0%` GPU**, **`+26.5%`** vs `v0.6` `120.06` / **`+32.7%`** vs `v0.6` `114.48` NPU+GPU!).
  - **`P=512` Cold Prefill:** **`99.37 tok/s`** (`5.15 s`, **SOLO NPU `0%` GPU**, **`+81.9%`** via HMX Miss-Drain, **`+19.2%`** vs `v0.6` NPU+GPU!).
  - **`P=1802` Cold `needle_1780`:** **`115.0 tok/s`** (`15.68 s`, **SOLO NPU `0%` GPU** + Live DFlash2 `AL=4.00`, exact **`COBALT-FALCON-7492`** PASS!).
  - **Wave-15B `.q4state` v2 UFS 4.0 Session Resume (`1,802` tok):** **`0.60 s`** (`2,981.9 tok/s` eff., **`31.6×` faster TTFT**!) + RAM-only `POST /api/prewarm` (`0 B` flash wear, `202` silent thermal/memory/busy guards).
  - **Wave-15A-2 Fused `OP=19` (`Q4_OP_SPEC_COMMIT_AND_DRAFT`) + `128 KiB` `Q4_RGN_IO_CTRL`:** **`-31%` to `-43%` FastRPC commands**, **`-99.75%` cache-sync span** (`102 → 0.25 MiB`).
  - **Wave-14C-1 `--draft-adaptive` (`K ∈ {4,6,8}`, SM8850-calibrated `0.86 / 0.92`) & Wave-14C-2 `--draft-tree` (`1–2` fork `K=8` spine tree, `+0 B` DDR via VTCM `s_tile`):** structured decode **`30.6 tok/s` zero-miss (`22.7 tok/s` wall, `AL=6.56`)** / **`AL=7.11` (`29.3 tok/s` zero-miss, `22.9 tok/s` wall)**!
  - **Wave-13C (`OP=25/26` Layer-Major Weight-Stationary Dense):** auto-gated to `fitq_dense > 0` (ready for `Harmony V5-A`'s `75` native `FTQ1-t4` dense mats; blueprint [`docs/WAVE13C_14C2_15A2_BLUEPRINT.md`](docs/WAVE13C_14C2_15A2_BLUEPRINT.md)).
  - **Wave-15C Tier-2 Prep ([`tools/split_hvx_dual_shift.py`](tools/split_hvx_dual_shift.py)):** `3,141 → 0` ASM errors on `-mv75`/`-mv73`, `10/10` bit-exact `hexagon-sim` FNV-1a parity!
- **Track B — Common Community Reference (`ISTA-DASLab GSQ-RCO IQ2_S` + `Unsloth IQ4_NL` Engram, `SM8850`, `8.74 GB` RAM):**
  - Verified live coherent output + `DFlash2` (`AL=2.46`) + `0.03 ms` `engram_iq4nl.q4e` `O_DIRECT` wait at **`0.8 tok/s` prefill / `0.4 tok/s` decode** (`hmx=0.0 ms`), proving **`190×` prefill / `61×` decode** hardware co-design gain of `FITQ32` on Hexagon `v81`!

### 0B. Historical `SM8850` Wave-11B Baseline (`v0.6.0-arm29a`: `arm29a_wave11b_{v81,v79}.so` + `q4-npu-v66`, Stock `2,112 MHz`)
- **Active Release Binaries (`0` FastRPC IDL changes, `0` scalar fallbacks, `HYGIENE_LEAKS=0`):**
  - `arm29a_wave11b_v81.so` (`1,013,696 B`, SHA-256 `b61d929f30344e98...`, `e_flags=0x81`, `0 DT_NEEDED`, `0` inner spills/calls, `banned_ieee=0`, `q4_qsa_layer_forward=448 B`, `MAX_ALLOCFRAME=3,648 B`, `PURE_HMX_AUDIT 6/6 + BS_S2 2/2 PASS`, `test_golden_host` `8T/6T/1T` `fails=0`, `hexagon-sim --mv81` `fails=0`).
  - `arm29a_wave11b_v79.so` *(SM8750 Beta, `1,001,472 B`, SHA-256 `3844049ad18314a4...`, `e_flags=0x79`, `0 DT_NEEDED`, `hexagon-sim --mv79` `fails=0`)*.
  - `libharmony_engine.so` (`1,165,744 B`, SHA-256 `fe6fc9147cd8a351...`, 4× `LOAD 0x4000`, 5 public NDK `NEEDED`, `JNI_EXPORT_COUNT=8`, Play APK default `K=128, gpu=55%`, automatic sticky L0 `Q4PC` RAM LRU).
  - `q4-npu` (`1,178,624 B`, SHA-256 `1868d67630bca58d...`, 4 `NEEDED`, `0` `libvulkan.so` in `DT_NEEDED`, **`814/814` unit tests PASS**).
- **Live `SM8850` Stock-Clock Prefill World Record (`V4_fitq_10g_ac.q4rm`, `engram_page4k_q4.q4e2`, `ram=9600`, `dmabuf_sync=on`, `mWakefulness=Awake`):**
  - **`K=128` + Adreno 840 Vulkan 1.4 (`gpu=55%`):** **`P=2000 = 114.48 tok/s` (`17.47 s`, `54.20 tok/s/GHz` — #1 all-time smartphone world record, surpassing closed-source `omko-ai` `109.2 tok/s` and `+35.1%` over `v0.5.0-arm27b` `84.72 tok/s`!)** · **`P=512 = 81.39 tok/s`** (`83.09 tok/s` w/ `DFlash2`, `82.33 tok/s` @ `gpu=45%`) · `qsa` dropped **`2.97×`** (`7,481 → 2,522 ms`, `-4.96 s` via `BS-S2` 8T HMX QSA FlashAttention) · `shared` **`1.60×–2.15×`** faster (`680 ms`) · `K=128` `buf_fwht_rot` `0-Malloc` (`31.50 MiB <= 32 MiB` CDSP heap).
  - **`K=128` Solo Hexagon `v81` NPU (`gpu=0%`):** **`P=2000 = 105.63 tok/s`** (`18.93 s`, `+58%` over `arm27b` solo `66.8 tok/s`, ZERO GPU!).
  - **`DFlash2` (`draft-n=3`, `K=128 gpu=55%`):** **`P=512 = 83.09 tok/s`** · **`P=2000 = 111.90 tok/s`** · `AL=4.923` (`zero-miss 20.47 tok/s`), `0` GPU calls during decode.
  - **Long-Context Dense & Sparse `BS-S2` Needle Retrieval:** `needle_1780` (`1,802` tok, `<=2048` dense, `95.5 tok/s` cold) & `needle_2600` (`2,753` tok, `>2048` sparse `4KVP`, `86.4 tok/s` cold) BOTH retrieved exact **`COBALT-FALCON-7492` (`Entry #409`)** on first try.
- **Live `BS-S1` Whole-State `Q4PC` Prefix Cache + OpenAI `logprobs` + `Swift-Qwen4` Overlay + Zero-Dep RSI SDK:**
  - **In-RAM `--serve` `Q4PC` LRU (`q4-npu-v66`):** Cold `549` tok `15,667 ms` TTFT → **Warm exact RAM hit (`547/549`):** **`220.4 ms` TTFT (`71.1×` faster; `0.6 ms` load + `11.4 ms` sync, `0`-byte exact diff)** · **Sticky L0 `system`-prompt hit on a brand-new user question (`527/555`) + SSE `"logprobs": true, "top_logprobs": 3`:** **`588.0 ms` TTFT (`26.6×` faster; `0.7 ms` load + `16.7 ms` sync)**.
  - **`Swift-Qwen4` Runtime Overlay (`--dense-overlay swift_attn_overlay_v4.q4sc`, `1.04 GiB`, `+0 B` RAM):** Patches `130` dense attention/GDN matrices in place with shorter `<think>` chains and higher `DFlash2` acceptance (`89%→90%` math, `72%→75%` code).
  - **Termux / Hermes On-Device Verifiable RSI SDK ([`tools/harmony_rsi.py`](tools/harmony_rsi.py)):** Zero-third-party-dependency Python 3.10+ client (`6/6` mock-SSE tests PASS) integrating sticky L0 `Q4PC`, `DeepConf` logprobs early-stop, and isolated local Python/C11 sandbox verification.
  - **Next Milestone (`Harmony V5-A`, Rule #1 Sim Gate `STRONG GO` — [`probe/hmx_v5a_dense_sim/GATE_V5A_DENSE_REPORT.md`](probe/hmx_v5a_dense_sim/GATE_V5A_DENSE_REPORT.md)):** Verified on `hexagon-sim --mv81` & `--mv79` that native `FITQ-t4` (`Q3`, `4.0 bpw`) unpacks with `0` transpose ops directly into bit-exact HMX croton order (`cos=1.000000` under `50×` spikes, **`1.81×–2.15×`** faster dense prefill, **`1.77×–2.16×`** faster `K=4` decode, **`-376.4 MiB`** Tier-1 RAM reclaimed to upgrade `~3,200` routed experts!).

### 1. Live `SM8850` Wave-8 Silicon Baseline (`arm25a_wave8_{v81,v79}.so`, Stock `2,112 MHz`, Zero Overclock)
- **Active DSP Skeletons (`0` FastRPC IDL changes, `0` extra RAM, blueprint [`docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md`](docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md)):**
  - `dsp/build/arm25a_wave8_v81.so` (`915,744 B`, SHA-256 `f568cb3e569395b8...`, `e_flags = 0x81`, `0 DT_NEEDED`, **`195` HW loops / `0` spills / `0` calls / `banned_ieee = 0`**, `MAX_ALLOCFRAME = 3,744 B`, `PURE_HMX_AUDIT_6_OF_6 = PASS`, `test_golden_host fails = 0`, `hexagon-sim --mv81 fails = 0`).
  - `dsp/build/arm25a_wave8_v79.so` *(SM8750 Beta, `915,904 B`, SHA-256 `369d99ff1ffd531b...`, `e_flags = 0x79`, `0 DT_NEEDED`, `hexagon-sim --mv79 fails = 0`)*.
  - Implements all 4 Wave-8 P0/P1 wins: **`mtp` (`blk.40`) `K=64` batched catchup**, **unified `hc` overhaul** (8T `q4_hc_write`, `k2`/`k4` `w_up`, `super_pairs 4→16`, pure-HVX `fill_i8_bias`), **zero-L2-thrash `uDMA srcbypass=1` 3-slot VTCM `q4_deltanet_commit`**, and **100% lock-free 8T `gdn`** (vectorized `W6`/`W4` scatter + shared `act_crot` + `.qf32` `bt32_hvx` + Split VTCM `wy_scratch`, ZERO 1T HMX serialization).
- **Paired Live `SM8850` A/B (`2,112 MHz` stock, `q4-npu-v52`, `V4_fitq_10g_base.q4rm` + `engram_page4k_i8.q4e2`, `chunk=64`, `0` scalar fallbacks, `loop_rc=0x0`, exact greedy `<think> 391 </think> 391` & exact spec-acceptance parity):**
  - **`--spec mtp` (`P=512, 2000`, `D=64`, exact `76.00%` / `84.78%` MTP accept):**
    - `dsp_prof total`: **`71,116.1 → 55,594.7 ms` (`1.28×`, `−15.52 s`!)**
    - `gdn`: **`15,947.7 → 9,962.2 ms` (`1.60×`, `−5.99 s`)** · `mtp`: **`7,736.1 → 3,344.5 ms` (`2.31×`, `−4.39 s`)** · `hmx`: **`10,921.4 → 7,405.3 ms` (`1.48×`, `−3.52 s`)** · `hc`: **`8,844.0 → 7,641.0 ms` (`1.16×`, `−1.20 s`)**.
    - Prefill: **`P=512` `41.81 → 56.84 tok/s` (`+36.0%`)** · **`P=2000` `42.16 → 53.99 tok/s` (`+28.1%`, `−10.40 s`)**.
    - Zero-miss decode (`mtp`): **`P=512` `13.44 → 15.35 tok/s` (`+14.2%`)** · **`P=2000` `12.52 → 14.61 tok/s` (`+16.7%`**, wall **`8.94 → 11.55 tok/s` `+29.2%`**).
  - **`--spec dflash2` (OceanZ DFlash2, `P=512, 2000`, `D=64`, exact `29.79%` / `37.50%` DF2 accept):**
    - `dsp_prof total`: **`68,911.1 → 63,294.0 ms` (`1.09×`, `−5.62 s`)** · `gdn`: **`15,394.6 → 11,289.2 ms` (`1.36×`)** · `hmx`: **`10,065.4 → 7,327.8 ms` (`1.37×`)** · `P=2000` prefill: **`46.51 → 53.23 tok/s` (`+14.4%`, `−5.43 s`)** · `38-tok` smoke zero-miss decode: **`14.3 → 17.1 tok/s` (`+19.6%`)**.
  - **Offline 1T `hexagon-sim --mv81` A/B (`fails = 0`, `0-bit`/`0-ULP` parity, NOT live silicon):** `fill_i8_bias(32g)` **`3.05×`** (`9,165→3,003`), `W6_scat` **`7.00×`** (`10,230→1,461`), `W4_scat` **`9.86×`** (`5,325→540`), `k256 Q8` **`1.27×`** (+4× fewer weight loads), `bt32_hvx .qf32` `gemm8x128` **`1.34×`** (`24,912→18,636`), `rank8x128` **`1.79×`** (`40,200→22,425`).

### 2. Wave-7 4-Code DSP Skeletons (Published `v0.4.0-arm24a` — Offline `hexagon-sim --mv81` & `--mv79` Verified)
- **`dsp/build/arm24a_fitq4code_v81.so`** (`894,496 B`, SHA-256 `a74b864f695cd678...`, `0 DT_NEEDED`, ELF `0x81`) & **`dsp/build/arm24a_fitq4code_v79.so`** *(SM8750 Beta, `894,656 B`, SHA-256 `39ca05a3982b85f4...`, `0 DT_NEEDED`, ELF `0x79`)*:
  - **0 scalar fallbacks across ALL 4 FITQ codes `{t2, t2p5, t3, t4}`** (`192` HW loops / `0` spills, `t2p5`/`t3` `10.94 pcyc/128w` `k1` / `3.90` `k4` — `1.55×` faster than `t4`, `hexagon-sim --mv81` & `--mv79` `fails = 0`; inherited intact into `arm25a`).

### 3. Wave-6 Live `SM8850` & Android 16 `untrusted_app` APK Baselines (`arm23b` + `v50`)
- **Live-Proven Wave-6 DSP Baseline (`v81`):** `dsp/build/arm23b_p12_loop_v81.so` (`869,664 B`, SHA-256 `87de7c8076898227...`, `0 DT_NEEDED`, `0` inner spills across `538` funcs / `182` HW loops, `MAX_ALLOCFRAME = 3,744 B`, `q4_qsa_layer_forward = 416 B`, `PURE_HMX_AUDIT_6_OF_6 = PASS`).
- **Wave-6 Live `SM8850` Kernel & Prefill Gains (`V4_fitq_10g_base`, `dma40`, `0` scalar fallbacks, OceanZ DFlash2):**
  - **`ple` (Thread-9 scaled-FP16 Deep-HMX for `BF16` & `HVX_P12_BF16`):** **`16,541 → 481 ms` (`34.4×`!)** *(1T sim `27.75×` / `22.89×`, `cos = 1.0000000 / 0.9999999`)*.
  - **`router`:** **`3,078 → 722 ms` (`4.3×`!)**.
  - **`hc` (32-ch L1D/VTCM-tiled fused mHC, `−320 MiB` DRAM / 64-tok chunk):** **`8,376 → 6,196 ms` (`−26.0%`)**.
  - **FITQ `moe_fused.c` DMA/ref_count fix (`V4` vs `V3`, `P=512+2000`, `0` `rc=-8`):** `moe_hit` **`14,966.7 → 7,813.8 ms` (`1.92×`)**, `mtp` **`11,640.5 → 5,027.2 ms` (`2.32×`)**, `UFS` **`25.7 → 7.4 GB` (`3.5×` less)**.
  - **OceanZ DFlash2 Prefill (`SM8850` stock `2,112 MHz`):** **`P=512` `66.0 tok/s` (`31.25 tok/s/GHz`)** · **`P=2000` `54.8 tok/s` (`25.95 tok/s/GHz`)**.
- **Live Android 16 `untrusted_app` APK Verification ([`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) `cb71425` [verified on `8599b13` + `arm23b` + `v50` `libharmony_engine.so` + `V4_fitq_10g_base`]):**
  - **`OK 2/2` (`11.6 s`)**: **`read 29.58 tok/s`**, **`zero_miss 24.01 tok/s` (`11.37 tok/s/GHz`)**, **`88.9%` MTP accept**, **`90.15%` warm hit**, **`mem_total 15,235 MB`** cleanly isolated from `12,288 MB` OEM virtual swap (`SwapTotal`).
- **Play-Compliant JNI & Host Runtime (`v50` + Sprint B HTTP Controls):**
  - `src/build/libharmony_engine.so` (`751,568 B`, SHA-256 `1461aee7a7400894...`): 16 KB page-aligned (`4/4 LOAD Align 0x4000`), ONLY 5 public NDK `DT_NEEDED` (`0` `libcdsprpc.so`, `0` `RUNPATH`), `8` exported Harmony JNI symbols (including `nativeProbeNpuFastRpc`), `160` ARM64 `smmla` (`i8mm`) isolated.
  - `src/build/q4-npu` (`765,088 B`, SHA-256 `6ce2ad33f94b6d49...`): exact `4 NEEDED`, `RUNPATH=[/vendor/lib64]`, **`705/705` host unit tests PASS** (incl. per-request `/v1/chat/completions` `thinking_budget`, `chat_template_kwargs.enable_thinking`, `loop_guard`, `vision_max_pixels` / `vision_max_tokens`), `160` `smmla`.
- **Bare-Metal AArch64 NEON `ENGRAM_PAGE4K_Q4` (`Q4_QT_ENGRAM_P4K_Q4_LLOYD = 71`, `src/engram_neon.S`, `10.57 GB`):**
  - `q4_engram_q4_lloyd_row_to_fp32_neon`: **`67` instructions**, `4` pre-scale `fmul`, **`0` inner `fmul`**, `8` 4-reg `tbl`, **`0` spills**, `0` callee-save, **`0-ULP` bit-exact** (non-FTZ subnormal FP16), **`906,876` cached Q4 rows in `64 MiB` (`1.87×` denser** than `486,296` `I8` rows, `62` rows/4K super-page, `0%` straddle).
- **27L `Q8_0` ViT & Device Tooling:**
  - Oryon ARMv8.4 `i8mm` (`24` `smmla`) + persistent condvar `vis_pool_t` + 4× query-tiled NEON attention + Android 16 `dlopen` ADPF: cold-start `golden_224.png` **`3,796.3 ms → 421.0 ms` (`9.02×`)**, `V42_BIT_EXACT = TRUE`; E2E multimodal `shapes_384x256 p64` **3/3 PASS** (`18.3` zm, `100%` MTP).
  - `tools/q4_fastpush.py` + `tools/q4_fastrecv.c`: **`25.44 MB/s` (`4.17×` vs wireless `adb push`)**.
  - `tools/q4_bench_norm.py`: daily-driver contention-aware normalizer (`15.1% → 2.5%` clock-drift variance).

### 4. Harmony v4 Trunk & 40-Layer Engram Quantization Ceilings (`A100` & Blackwell `G4` True-BF16 Eval)
- **`A100` 4-Code `{t2, t2p5, t3, t4}` Trunk Champion (`10.54 GiB` → `10.28 GiB` w/ `p12`, pre-AlphaCentauri base):**
  - Allocation: `t2: 16,141`, `t2p5: 3,476`, `t3: 840`, `t4: 637` (beating 3-code `{t2, t4}` base `0.1152 / 0.1574` across every metric; now natively executed with `0` scalar fallbacks in `arm24a`):
  - **Equal-Domain Macro KL `0.11002`**, **Pooled KL `0.14998`**, **Top-1 `89.81%`** (`Code 94.3%`, `Agentic 94.4%`, `Parallel Tools 97.8%`, `+1.95%` PPL).
- **`G4` `AlphaCentauri` Distillation (`+0 B` RAM):** **`−6.06%` `val_fwd`**, **`−6.78%` `val_rev`**, **`−21.6%` `hc_flips`**.
- **Real-Data `A100` `16×2048` (`18,809` scored tokens, `524K` active rows) 40-Layer Engram Ceiling:**
  - **`ENGRAM_PAGE4K_I8` (`engram_page4k_i8.q4e2`, `21.14 GB` — Max Intelligence):** **`0.0104` Macro KL / `0.0131` Pooled KL**, **`96.02%` Top-1**, `0.64%` rel L2 / `43.9 dB` SQNR, `4/11,573` HC flips.
  - **`ENGRAM_PAGE4K_Q4` (`engram_page4k_q4.q4e2`, `10.57 GB` empirical `Lloyd-4` — Compact / 2× Faster Download):** packed `10,570,530,816 B` (`payload_sha256 5e228f88...`, `gcc:PASS max_abs=0.0`), **`0.0151` Macro KL / `0.0192` Pooled KL**, **`95.49%` Top-1**, `9.32%` rel L2 / `20.6 dB` SQNR, `3/11,573` HC flips, `1.87×` denser `906,876`-row `64 MiB` CLOCK cache.
- **Honesty Notes:**
  - Public Hugging Face weights (`MidhatN/Qwen4-35B-A3B-HexagonV81`) are **LIVE (Apache-2.0)** with full `model-index`, SHA-256 manifest, and 4 reproducible charts.
  - Overclocking / thermal-ceiling sweeps remain intentionally **excluded** from leaderboard records — all Harmony headline numbers run strictly at stock `2,112 MHz` clocks.

---

## Architecture Overview

| Model / Runtime Component | Specification | Residency on 16 GB `SM8850` |
| :--- | :--- | :--- |
| **Trunk (`40` layers)** | `30` Gated DeltaNet (`sigmoid(z)` gate, FP32 state `S`) + `10` QSA sparse attention (`R=4` pool indexer, `1,048,576` native ctx) + `4`-stream Hyper-Connections (`hc_count=4`) | Resident in LPDDR5X (`~1.83 GiB` dense + `lm_head` + up to `7.50+ GiB` Tier-1/2 experts via 40-bit DMA; 100%-RAM-fit with `V4_fitq_10g`) |
| **Routed MoE + Shared** | `256` routed experts (`top-8`), `1` shared expert (`sigmoid` gate), `H=2048, I=512` | Hot/warm experts via 40-bit `dma40` (`62.46 GB/s`) or Path-3 CPU `6T [2..7]` NEON (`70.19 GB/s` concurrent); cold tail via UFS 4.1 `O_DIRECT` (`3.55 GB/s` QD8) |
| **20.48B Engram / PLE (`blk.1`)** | Exact `40.96 GB` **BF16** default, plus optional `Q4E2` `ENGRAM_PAGE4K_I8` (`21.14 GB`, `486K` LRU) & `ENGRAM_PAGE4K_Q4` (`10.57 GB`, `906,876` LRU via `src/engram_neon.S`) | **`0 MiB` required RAM** (opt. `64 MiB` CLOCK LRU) — streamed over UFS 4.1 `O_DIRECT` (`0.12 ms` / 16 rows at QD16) overlapped with `blk.0` |
| **Speculative Decoding** | Dec 7, 2026 **`blk.40` MTP** (flat `8192` `hnorm`, `--mtp-window 4096`) **+** **`RadixArk/Qwen4-35B-A3B-Dflash2`** / OceanZ DFlash2 (`5` GQA layers, `block-input` taps `[20,24,28,32,36]`, post-`lm_head` rank-256 top-16 `CandidateSelector`) **+** lossless `O(1)` `SAM` | Resident (`dflash2_hvx_w4q8.q4d` = `275.7 MB`), lossless exact target verification + dynamic `HeteroSpec` `K ∈ {0,2,4,8}` |
| **KV Cache (up to `1M` ctx)** | `K8V4_G64` (`RoPE [0..63]` / `NoPE [64..255]` + `20 KiB` `kv_v_center`), `64`-tok `51.2 KB` lazy spill pages (`pos = 1,048,575` exact) | Lazy page table (`0 B` eager KV RAM) + disk spill; isolated FP16 DFlash2 ring (`~10.5 MB`) |
| **Binary Containers (`include/q4_format.h`)** | Strict C11 (`<stdint.h>` only), `4096 B` aligned headers: `.q4rm`, `.q4e`, `.q4d`, `.q4t`, `.q4p`, `.q4v`, `.q4lp` (`TILE32`, `FNT-i8` `TRELLIS32`, `FITQ32`, `HVX_P12_BF16`, `Q4E2`) | Zero-copy FastRPC + `O_DIRECT` aligned |
| **Image Generation Engine (`dsp_img/`, `src_img/`)** | Bare-metal Hexagon `v81`/`v79` + Adreno OpenCL DiT/VAE/Text-Encoder (`FLUX.2-klein-4B` `13.04 s`, `Ming-Image-0.2-Design` `42.17 s`), `.q4img` container | Exclusive NPU lease with zero-OOM `Qwen4` suspend/resume handoff (`libharmony_image_engine.so`, `16 KB` `PT_LOAD`, `6` JNI exports) |
| **Waraqa v1 Arabic OCR (`src_ocr/`, `hw_quant/ocr/`)** | Bare-metal ARM64 `I8MM` (`SMMLA`) / `SDOT` + ARMv8-A HW `SHA-256` DBNet + 6L Reader + UAX #9 BiDi (`199 KB` `.so` + `13.50 MB` `waraqa_v1_q8.q4ocr`, `0.00%` CER) | **`< 30 MB` RAM** (`28.9 ms` startup, `216 ms` real Arabic page, `1.36 s` 30-line book page) — runs concurrently with **zero `Qwen4` NPU unload** |
| **Host CLI, JNI & Offline Web UI** | ARM64 C11 `q4-npu` / `q4-img` / `q4-ocr` + Play-compliant `16 KB` `PT_LOAD` JNI libs (`libharmony_engine.so`, `libharmony_image_engine.so`, `libharmony_ocr_engine.so`) + offline dark SSE Web UI (`http://127.0.0.1:8080`) | `web/index.html` embedded at build time; loopback-only default (`0` telemetry, `FORBIDDEN_PERMS_COUNT=0` on Play) |
| **Verification Boundary (`TRUST.md`)** | Automated 4-pillar gate ([`tests/run_v20_release_gate.py`](tests/run_v20_release_gate.py)): static ASM/ELF, 4T `hexagon-sim`, ARM64 ELF + Vulkan SPIR-V `G1–G4`, unit suites, and repo hygiene | Read-only containerized verification (`/work:ro`); explicit TCB documented in [`TRUST.md`](TRUST.md) |

---

## Verified Live `SM8850` Silicon Ceilings (Android 16)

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

## Harmony v1 / v2 / v3 / v4 Quantization Progression (Real BF16 Eval)

Quantized strictly from original BF16 `Qwen/Qwen4-35B-A3B` (never double-quantized) with exact BF16 Engram `engram_bf16.q4e`. **Harmony v4 (`FITQ32`)** compresses the entire 40L trunk to **`~10.28–10.54 GiB`** (100% RAM-resident on 16 GB phones!) while beating `v3` `V3_iq_13g` (`16.34 GB`) in equal-domain Macro KL:

### Harmony v4 (`FITQ32`, A100 Multi-Domain Held-Out Eval + Blackwell `G4` Distillation)

| Profile / Variant | Codec & Allocation | Size | Macro KL | Pooled KL | Top-1 Agree | Domain Highlights / Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`V4` 4-Code Champion *(pre-AlphaCentauri base)*** | `FITQ32` `{t2: 16,141, t2p5: 3,476, t3: 840, t4: 637}` | `10.54 GiB` (`10.28 GiB` w/ `p12`) | **`0.11002`** | **`0.14998`** | **`89.81%`** | **`Code 94.3%`**, **`Agentic 94.4%`**, **`Parallel Tools 97.8%`**, `+1.95%` PPL; beats 3-code `{t2, t4}` base (`0.1152 / 0.1574`) across every metric; natively supported in `arm24a` (`0` fallbacks) |
| **`V4` `G4` `AlphaCentauri` Distillation** | `+0 B` RAM distillation on `V4` | `+0 B` | **`−6.06%` `val_fwd`** | **`−6.78%` `val_rev`** | — | **`−21.6%` `hc_flips`** at zero runtime memory cost |
| **`ENGRAM_PAGE4K_I8` *(Max Intelligence)*** | `Q4E2` `INT8` (`16×2048` 40L `18,809` tok / `524K` rows) | `21.14 GB` | **`0.0104`** | **`0.0131`** | **`96.02%`** | `0.64%` rel L2 / `43.9 dB` SQNR, `4/11,573` HC flips, `486,296` rows in `64 MiB` cache |
| **`ENGRAM_PAGE4K_Q4` *(Compact / 2× Faster Download)*** | `Q4E2` empirical `Lloyd-4` (`10,570,530,816 B`, `5e228f88...`) | `10.57 GB` | **`0.0151`** | **`0.0192`** | **`95.49%`** | `9.32%` rel L2 / `20.6 dB` SQNR, `3/11,573` HC flips, `1.87×` denser `906,876`-row `64 MiB` cache (`gcc:PASS max_abs=0.0`) |

### Harmony v1 / v2 / v3 Historical Reference (`4,096`-Token Real BF16 Eval, `BF16 PPL = 7.9848`)

| Profile | Gen / Codec | Exact Disk Size | PPL (`BF16 = 7.9848`) | Mean KLD | Top-1 Agree | Top-5 Contain | Sure Flips (`n=1,437`) | Gate (`KLD ≤ 0.12`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`V3_max_17g` ★★★** | **v3 `FNT-i8` (`4.066b`)** | `20.361 GB` | `8.1227` | **`0.05445` (`−16.0%` vs v2)** | **`90.58%`** | **`99.61%`** | **`3` (`0.21%`)** | **PASS** |
| **`V3_iq_13g` ★★** | **v3 `FNT-i8` (`3.068b`)** | `16.339 GB` | `8.1640` | **`0.11105` (`−21.2%` vs v2)** | `86.77%` | `98.83%` | `12` (`0.84%`) | **PASS** |
| **`V3_bal_11g` ★** | **v3 `FNT-i8` (`2.559b`)** | `14.290 GB` | `8.2822` | `0.17727` (`−40.5%` vs `B_safe`) | `84.06%` | `98.24%` | `12` (`0.84%`) | Compact (`>0.12`) |
| `W4_max_v2` | v2 `TILE32` (`4.283b`) | `21.234 GB` | **`8.0711`** | `0.06486` (`−4.3%` vs v1) | `89.67%` | `99.51%` | `7` (`0.49%`) | **PASS** |
| `A_iq_v2` | v2 `TILE32` (`3.268b`) | `16.790 GB` | `8.2760` | `0.14100` (`−11.8%` vs v1) | `85.67%` | `98.41%` | `17` (`1.18%`) | `FAIL (>0.12)` |
| `W4_max` | v1 `TILE32` (`4.283b`) | `21.143 GB` | `8.1490` | `0.06774` | `90.48%` | `99.41%` | `5` (`0.35%`) | **PASS** |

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
| [**`TRUST.md`**](TRUST.md) | Transparent `v2.0.0` verification boundary & trust model: mechanically verified build gates vs. oracle-tested parity vs. explicit platform TCB & `v2.1` hardening |
| [**`BUGS_AND_SILICON_ERRATA.md`**](BUGS_AND_SILICON_ERRATA.md) | Complete catalog of all Hexagon `v81`/`v79` ISA/silicon errata, Android 16 FastRPC traps, parity bugs, scaling defects & negative results |
| [`include/`](include/) | Strict C11 (`<stdint.h>` only) cross-ABI headers: `q4_format.h`, `q4_img_format.h`, & `q4_ipc.h` (`52,096 B` cacheline-disjoint ring + 40-bit VA + `128 KiB` `Q4_RGN_IO_CTRL`) |
| [`dsp/`](dsp/) | Bare-metal Hexagon `v81` & `v79` LLM cDSP engine (`C11` + `dsp/asm/*.S`: `hmx_gemm_v81.S`, `hvx_dequant_iq.S`, `hvx_elem_v81.S`, `hvx_fitq_v81.S`, `0 DT_NEEDED`) |
| [`dsp_img/`](dsp_img/) | Bare-metal Hexagon `v81` & `v79` Image cDSP engine (`img_attn.c`, `img_gemm.c`, `img_s3_block.c`, `dsp_img/asm/hvx_img_ops_v81.S`, `0 DT_NEEDED`) |
| [`src/`](src/) | ARM64 Android/Termux LLM host runtime, Vulkan `vk_pb_*` shaders & Play-compliant `16 KB` JNI (`libharmony_engine.so`, `11` native methods + `JNI_OnLoad`/`Unload`, `1,312/1,312` host unit tests with `src_img/`) |
| [`src_img/`](src_img/) | ARM64 Image host runtime & Adreno OpenCL VAE/DiT/Text-Encoder (`q4-img`, `libharmony_image_engine.so`, `FLUX.2-klein-4B` & `Ming-Image-0.2-Design`) |
| [`src_ocr/`](src_ocr/) | Bare-metal ARM64 `I8MM`/`SDOT` Waraqa v1 Arabic OCR engine (`199 KB` `libharmony_ocr_engine.so`, `q4-ocr`, `src_ocr/asm/ocr_gemm_aarch64.S`, HW ARMv8-A `SHA-256`, `35/35` unit tests) |
| [`scripts/`](scripts/) | Termux installation and launch helpers (`termux_install_harmony.sh`, `termux_launch.sh`) |
| [`web/index.html`](web/index.html) | Offline mobile dark-mode SSE Web UI (`44.9 KB`, zero external CDN dependencies) |
| [`probe/`](probe/) | Standalone live `SM8850` hardware characterization & Rule #1 gate reports (`HW_GATE_REPORT.md`, `two_pass_moe_gate/REPORT.md`, `wave14_v09_gate/REPORT.md`, `wave15_v10_gate/REPORT.md`) |
| [`hw_quant/`](hw_quant/) | Co-designed `FWHT-64/512` / `TILE32` / `FNT-i8` / `FITQ32` / `V5-A` / `V6` / `Q4E2` / `Q4IMG` / `Q4OCR001` specs & packers (`hw_quant/v3/`, `v4/`, `v5/`, `v6/`, `image/`, `ocr/`, `dflash2_v5/`, `engram/`) |
| [`tools/`](tools/) | Lossless GGML/HF/FITQ/p12/DFlash2/Swift-overlay packers, Tier-2 `v75`/`v73` HVX splitter (`split_hvx_dual_shift.py`), eval harness (`eval_harmony_suite.py`), zero-dep RSI SDK (`harmony_rsi.py`), fast multi-stream pusher (`q4_fastpush.py` / `q4_fastrecv.c`), and contention-aware benchmark normalizer (`q4_bench_norm.py`) |
| [`tests/`](tests/) | Automated 4-pillar release gate ([`run_v20_release_gate.py`](tests/run_v20_release_gate.py)), static ELF/VLIW hazard auditor ([`check_asm.py`](tests/check_asm.py)), binary container verifier ([`q4_format_verifier.py`](tests/q4_format_verifier.py)), parity & live benchmark reports ([`tests/BENCHMARK_REPORT.md`](tests/BENCHMARK_REPORT.md)) |
| [`bench_scaling/`](bench_scaling/) | Separate-tree `O(n log n)` `1x → 8x` scaling benchmark suite, `results.json` & `SCALING_REPORT.md` |
| [`docs/`](docs/) | [`TIER1_ALL_DEVICES.md`](docs/TIER1_ALL_DEVICES.md), [`SUPPORTED_DEVICES_MATRIX.md`](docs/SUPPORTED_DEVICES_MATRIX.md), [`WAVE13C_14C2_15A2_BLUEPRINT.md`](docs/WAVE13C_14C2_15A2_BLUEPRINT.md), [`plan_dag.md`](docs/plan_dag.md), [`QWEN4_MATH_SPEC.md`](docs/QWEN4_MATH_SPEC.md), [`HEXAGON_V81_HMX_NOTES.md`](docs/HEXAGON_V81_HMX_NOTES.md), [`PACK_FORMAT_SPEC.md`](docs/PACK_FORMAT_SPEC.md), [`NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md), [`SCORECARD.md`](docs/SCORECARD.md), [`docs/hf_release/`](docs/hf_release/) |
| **`docs/research/`** | Deep-research surveys (~850+ KiB): Apple MLX/ANE, AMD Strix XDNA2, Mixed-IC UMA, Bare-Metal ASM, Co-Designed Quants, Qwen4 PRs, Android 16 OS, Master Synthesis, `FITQ` vs `EXL3`, Engram HW Quant, Beyond-DDR Decoding |
| [`.agents/skills/inference-optimisation/`](.agents/skills/inference-optimisation/) | Patched **MIT** `sybil-solutions/inference-optimisation-skill` (7 upstream PR fixes + SM8850 `ceiling.py` JSON configs) |

*(Looking for the Jetpack Compose Android 16 app? See [**`midhatn/harmony-android`**](https://github.com/midhatn/harmony-android).)*

---

## Quickstart (Build & Run)

### 1. Build & Verify Engine `v2.0.0` Artifacts (`v81`/`v79` DSP + Image + OCR + `16 KB` Play-Compliant JNI)
Requires Qualcomm Hexagon SDK `6.7.0.0` (`HEXAGON_Tools 21.0.04`) and Android NDK `r29` (e.g. `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`):

```bash
# 1) Build bare-metal Hexagon v81 & v79 LLM + Image cDSP skeletons (0 DT_NEEDED)
bash dsp/build_dsp.sh
bash dsp_img/build_img_dsp.sh

# 2) Build ARM64 host CLIs + 16 KB Play-compliant JNI libs (LLM, Image, Waraqa OCR) + unit tests
bash src/build_host.sh
bash src_img/build_img_host.sh
bash src_ocr/build_ocr_host.sh android-jni

# 3) Run the full 4-pillar automated release gate (static ASM/ELF, 4T sim, SPIR-V G1-G4, units, hygiene)
python3 -B tests/run_v20_release_gate.py --json tests/results/v20_gate.json
```

### 2. Run on a Tier-1 Snapdragon Flagship (`SM8850`, Android 16)
Push `src/build/q4-npu`, `dsp/build/libq4_dsp_skel.so`, and packed weights (`.q4rm`, `engram_*.q4e2`, `dflash2_hvx_w4q8.q4d`, `tokenizer.q4t`, `expert_freq_40x256.q4p`) to `/data/local/tmp/q4/` (avoid `/sdcard` FUSE for `O_DIRECT`):

```bash
export ADSP_LIBRARY_PATH="/data/local/tmp/q4;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp"

# CLI single-prompt decode (40-bit extended-VA DMA + 100%-RAM V5-A FITQ pack)
./q4-npu \
  --model Qwen4-35B-A3B-Harmony-V5A.q4rm \
  --engram engram_page4k_q4.q4e2 \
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
./q4-npu --model Qwen4-35B-A3B-Harmony-V5A.q4rm --engram engram_page4k_q4.q4e2 --tokenizer tokenizer.q4t \
  --tier2-mode dma40 --serve --host 127.0.0.1 --port 8080
```

For the native Android 16 Jetpack Compose UI (**Harmony: Chat with Qwen4**), clone [**`midhatn/harmony-android`**](https://github.com/midhatn/harmony-android) — it consumes `libharmony_engine.so`, `libharmony_image_engine.so`, `libharmony_ocr_engine.so`, and Hexagon `v81`/`v79` DSP skeletons pinned by SHA-256 in `ENGINE_VERSION.json` (see [`TRUST.md`](TRUST.md) for the complete frozen JNI contract).

### 3. Live Scaling Suite & Roofline Calculator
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
