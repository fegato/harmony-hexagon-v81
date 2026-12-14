---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: harmony-hexagon-v81
language:
  - en
  - zh
  - multilingual
tags:
  - qwen4
  - hexagon-v81
  - hexagon-v79
  - snapdragon
  - sm8850
  - sm8845
  - sm8750
  - adreno-840
  - adreno-829
  - adreno-830
  - vulkan
  - fitq
  - alphacentauri
  - android
  - mobile
  - moe
  - multimodal
  - vision
  - quantization
  - dflash2
  - engram
  - harmony
model-index:
  - name: Qwen4-35B-A3B-HexagonV81
    results:
      - task:
          type: text-generation
          name: Held-Out 6-Domain Quantization Quality vs BF16 (a8)
        dataset:
          name: FITQ 6-Domain / 14-Sub-Domain Held-Out Eval (17,325 scored tok)
          type: MidhatN/Qwen4-35B-A3B-HexagonV81
          split: test
        metrics:
          - name: 6-Domain Macro Top-1 Agreement vs BF16 (%)
            type: accuracy
            value: 89.81
          - name: Pooled Top-1 Agreement vs BF16 (%)
            type: accuracy
            value: 86.64
          - name: Pooled Top-5 Containment vs BF16 (%)
            type: accuracy
            value: 98.68
          - name: 6-Domain Macro Forward KL
            type: kl_divergence
            value: 0.1100
          - name: Pooled Forward KL
            type: kl_divergence
            value: 0.1500
          - name: Perplexity (FITQ 4-Code vs BF16 3.8477)
            type: perplexity
            value: 3.9228
          - name: Relative Perplexity Delta vs BF16 (%)
            type: rel_ppl_pct
            value: 1.95
        source:
          name: harmony_eval_report.json
          url: https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/blob/main/harmony_eval_report.json
      - task:
          type: text-generation
          name: 40-Layer Zero-RAM Engram Compression Ceiling (16x2048)
        dataset:
          name: 40-Layer Active Real-Row Engram Eval (18,809 scored tok, 524K rows)
          type: MidhatN/Qwen4-35B-A3B-HexagonV81
          split: test
        metrics:
          - name: ENGRAM_PAGE4K_Q4 Top-1 vs BF16 (%)
            type: accuracy
            value: 95.49
          - name: ENGRAM_PAGE4K_Q4 Macro KL
            type: kl_divergence
            value: 0.0151
          - name: ENGRAM_PAGE4K_I8 Top-1 vs BF16 (%)
            type: accuracy
            value: 96.02
          - name: ENGRAM_PAGE4K_I8 Macro KL
            type: kl_divergence
            value: 0.0104
        source:
          name: harmony_eval_report.json
          url: https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/blob/main/harmony_eval_report.json
      - task:
          type: text-generation
          name: Live SM8850 Silicon Throughput (Redmagic 11 Pro, Stock 2,112 MHz)
        dataset:
          name: Stock-Clock Unrooted Android 16 Benchmark Suite (v0.6.0-arm29a)
          type: MidhatN/Qwen4-35B-A3B-HexagonV81
          split: test
        metrics:
          - name: Prefill P=2000 Throughput (tok/s)
            type: tokens_per_second
            value: 114.48
          - name: Prefill P=512 Throughput (tok/s)
            type: tokens_per_second
            value: 83.09
          - name: Warm Q4PC RAM-LRU TTFT Speedup (x)
            type: speedup_x
            value: 71.1
          - name: DFlash2 Zero-Miss Code Decode (tok/s, AL=3.02)
            type: tokens_per_second
            value: 22.4
          - name: Peak DMA-BUF Footprint (MiB)
            type: memory_mib
            value: 9577.6
        source:
          name: eval_results/bench_summary.json
          url: https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/blob/main/eval_results/bench_summary.json
---

# Qwen4-35B-A3B — Hexagon v81 / v79 Hardware-Specific Release (`Harmony v4.4-arm29a`)

**Multimodal 4-Code Zero-LUT `FITQ32` (`{t2, t2p5, t3, t4}`) + `AlphaCentauri` + Lossless `P12B` + Zero-RAM `O_DIRECT` Engram + Opt-In `+0 B` RAM `Swift-Qwen4` Overlay for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (55.48B Total Parameters) — Co-Designed for `>= 12 GB` (`16 GB / 24 GB` Recommended) Qualcomm Snapdragon Flagships: Live-Verified on Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon `v81` + Adreno `840` Vulkan 1.4), Zero-Day Beta on Snapdragon 8 Gen 5 (`SM8845`, Hexagon `v81` + Adreno `829`), and Zero-Day Beta on Snapdragon 8 Elite (`SM8750`, Hexagon `v79` + Adreno `830`), Powered by Bare-Metal [`harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81).**

> **License:** `Apache-2.0` ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) | **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (quantized directly from untouched BF16 — zero double quantization) | **Bare-Metal Engine:** [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81) ([`v0.6.0-arm29a`](https://github.com/midhatn/harmony-hexagon-v81/releases/tag/v0.6.0-arm29a)) | **Android 16 App:** [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) ([`v0.3.0`](https://github.com/midhatn/harmony-android/releases/tag/v0.3.0) — *Harmony: Chat with Qwen4*) | **Supported Devices (`129` Tier 1):** [`TIER1_ALL_DEVICES.md`](https://github.com/midhatn/harmony-hexagon-v81/blob/main/docs/TIER1_ALL_DEVICES.md) · [`SUPPORTED_DEVICES_MATRIX.md`](https://github.com/midhatn/harmony-hexagon-v81/blob/main/docs/SUPPORTED_DEVICES_MATRIX.md) | **Checksums:** [`SHA256SUMS`](SHA256SUMS) · [`manifest.json`](manifest.json)
>
> **#1 All-Time Global Smartphone Stock-Clock World Record (Live Redmagic 11 Pro, `2,112 MHz` Stock Clocks, Unrooted Android 16, `16 GB` LPDDR5X):** **`114.5 tok/s` `P=2000` (`54.2 tok/s/GHz`, surpassing closed-source `omko-ai` `109.2 tok/s`!)** and **`83.1 tok/s` `P=512`** (`105.6 tok/s` solo Hexagon `v81` NPU with zero GPU!) via `BS-S2` 8T HMX QSA FlashAttention + `K=128` 0-malloc + Adreno `840` Vulkan 1.4 (`9.27 MiB` HPM, zero-copy DMA-BUF BDA), **`71.1×` faster warm TTFT (`220.4 ms`)** & **`26.6×` sticky L0 `system`-prompt hit (`588.0 ms`)** via In-RAM `Q4PC` prefix caching, **`22.4 tok/s`** zero-miss `DFlash2` / **`25.8 tok/s`** peak zm, **`421 ms`** cold (`230 ms` DSP) 27-layer Vision, **`875 ms`** 4-frame Video, and **`1M`-token** (`1,048,576`) paged `K8V4_G64` context.

---

## What Is Included in This Unified Repository

Everything required for text reasoning, lossless speculative decoding (`MTP` + `DFlash2`), `1M`-token long context, native tool calling, and 27-layer multimodal Vision/Video runs directly out of this repository with zero conversion — and serves as the **single source of truth** for the **Harmony: Chat with Qwen4** Android 16 app:

- **100% RAM-Resident 4-Code Zero-LUT `FITQ v1.0.4` + `AlphaCentauri` + `P12B` Trunk ([`Qwen4-35B-A3B-Harmony-V4_fitq_10g_ac.q4rm`](Qwen4-35B-A3B-Harmony-V4_fitq_10g_ac.q4rm), `12.17 GB` / `11.33 GiB`, `avg = 2.125 bpw`):**
  - **All `10,496` routed experts (`40` trunk layers + `256` `blk.40` MTP experts)** packed in native zero-LUT `FTQ1` (`HVX_FITQ32`) spanning all 4 native HVX codes (**`T2 = 25,350` | `T2P5 = 4,388` | `T3 = 958` | `T4 = 792`** matrices, `11,169/11,169` FTQ1 headers verified, `0` scalar fallbacks in `v0.5.0-arm27b`+, locked `rot_in = 512, rot_out = 128`).
  - **All `900/900` dense, control, `lm_head`, and PLE tensors** refined via `AlphaCentauri` post-quant KL micro-distillation (`radbrad86/fitq@c913cf2e22`, `PROMOTE`, `weights_sha256 = c1b1a838...`), with `LookAtMyQuant v4` precision pins (`338× Q8_G64` @ `44.72 dB` SQNR, `75× W6_G64` @ `32.67 dB`, `62× BF16`, `140× F16`, `285× F32`), **`W6_G64 TILE32` `lm_head`** (`378.91 MiB`, `FWHT-64`, `seed=0x5134524d`), and **`63/63` bit-exact `0-ULP` lossless 12-bit `HVX_P12_BF16` (`LLM-Fold12`)** dense mats (`-26.13 MiB` RAM, `ΔKL = 0.000000`, `rm_scale_audit: nan=0 inf=0 subnorm=0`).
- **Default Compact Zero-RAM `ENGRAM_PAGE4K_Q4` ([`engram_page4k_q4.q4e2`](engram_page4k_q4.q4e2), `10.57 GB` / `9.84 GiB`):**
  - Recommended default cutting the entire phone download to **`~21 GB`** (`0 B` `dma_buf` RAM!). Packs exact **`62` rows × `64 B` empirical 16-level Lloyd-Max nibbles + `62 × 2 B` FP16 L2 norm-restored scales + `4 B` CRC32 = `4,096 B` UFS 4.1 `O_DIRECT` super-page** (`0%` page straddling, bare-metal AArch64 NEON `tbl` `0-ULP` decode in `67` instructions, **`906,876` cached rows in `64 MiB` RAM = `1.87×` denser** than `INT8`, **`95.49%` Top-1 vs BF16**).
- **Optional Max-Intelligence `ENGRAM_PAGE4K_I8` ([`engram_page4k_i8.q4e2`](engram_page4k_i8.q4e2), `21.14 GB` / `19.69 GiB`):**
  - Optional 8-bit `Q4E2` tier (`31` rows / 4 KiB super-page, `0%` straddle, **`43.9 dB` SQNR / `96.02%` Top-1 / `0.0104` Macro KL** on real 40-layer Qwen4 eval, `~32 GB` total bundle).
- **Drop-In `OceanZ DFlash2` Speculative Drafter ([`dflash2_oceanz_hvx_w4q8.q4d`](dflash2_oceanz_hvx_w4q8.q4d), `262.9 MiB`):**
  - 5-layer parallel block-diffusion drafter (`OceanZ/Qwen4-35B-A3B-DFlash2`, HVX `W4/Q8`, taps `[19, 23, 27, 31, 35]`, flat `10.1 MiB` KV ring up to `1M` context, lossless exact verification).
- **27-Layer Native Vision & Video Encoder ([`qwen4_vision_q8.q4v`](qwen4_vision_q8.q4v), `458.1 MiB`):**
  - `Q8_0` ViT (`0 MB` RAM when unused) accelerated via Hexagon Deep-HMX + Oryon `i8mm` (`24× smmla`, `cos = 1.0000000000` vs BF16-FP32 oracle).
- **Zero-Dependency Binary Tokenizer ([`tokenizer.q4t`](tokenizer.q4t), `5.8 MiB`):**
  - Full `248,320`-vocab BPE with exact `Qwen4` chat, `reasoning_effort`, image/video, and native XML tool-calling templates.
- **Complete Reproducibility, Integrity & Benchmark Provenance:**
  - [`manifest.json`](manifest.json) (Android APK machine manifest), [`SHA256SUMS`](SHA256SUMS), [`quantize_config.json`](quantize_config.json), [`generation_config.json`](generation_config.json), [`harmony_eval_report.json`](harmony_eval_report.json), [`eval_results/bench_summary.json`](eval_results/bench_summary.json), [`assets/charts/`](assets/charts/) (4 publication PNG+SVG charts), and full quantization/packing scripts + C11 wire headers in [`recipe/`](recipe/) ([`recipe/REPRODUCE.md`](recipe/REPRODUCE.md)).
- **Rule #1 Gated & Excluded Candidates (Measured Negative Results Kept Out of Release):**
  - *Vulkan HPM `W4_G64` `DFlash2` `K=4` Offload (`BS-S5`):* Live Adreno 840 probe (`vk-df2-gate`, `Vulkan 1.4.295`, `31.4°C`) measured **`6.032 ms` p50 (`20.79 GB/s`)** for 5-layer `125.43 MB` draft vs `6.55 ms` on Hexagon NPU (`1.09×` only — failed `<= 3.3 ms` gate; `VK_QCOM_cooperative_matrix_conversion` also absent `spec=0`). `DFlash2` stays on Hexagon NPU (`0` GPU calls during decode).
  - *HVX `vgather` IQ Codebooks & Oryon SME FP16:* Measured **`22.7 GB/s`** (8T VTCM `vgather`, `14×` slower than zero-LUT HVX `W4` `320.0 GB/s`) and **`0.34 TFLOPS`** (Oryon SME) on live `SM8850` — both permanently rejected in favor of zero-LUT `FITQ32` + Deep-HMX (`27.41 TFLOPS`).
  - *`io_uring` Async UFS in Play APKs:* Blocked by Android 16 `untrusted_app` seccomp-BPF (`EPERM`); Harmony uses native `pread64(O_DIRECT)` thread-pool I/O (`528.9 MB/s` 4K QD16, `0.12 ms` / 16 Engram rows).

### Supported Snapdragon Devices — Tier 1 Zero-Day (`129` Verified Models Worldwide, `>= 12 GB` RAM Only)

> **Hard Memory Policy:** Harmony supports **STRICTLY `>= 12 GB` RAM** Snapdragon devices across **129 verified hardware models (`155+` regional/edition SKUs, `23` OEMs, `22` built-in active-fan devices)**: **`116` models** with **`16 GB / 24 GB` Recommended** (`>= 14.5 GiB` `MemTotal` -> `100%`-RAM trunk + in-RAM `Q4PC` LRU + optional Calibrated Top-16) and **`13` models** capped at **`12 GB`-Only Supported** (UFS-streaming / Compact mode). **ALL `< 12 GB` (`8 GB` or lower) SKUs and ALL non-Qualcomm SoCs are permanently excluded.** Full searchable tables & primary sources: [`TIER1_ALL_DEVICES.md`](https://github.com/midhatn/harmony-hexagon-v81/blob/main/docs/TIER1_ALL_DEVICES.md) · Silicon & Play Console targeting matrix: [`SUPPORTED_DEVICES_MATRIX.md`](https://github.com/midhatn/harmony-hexagon-v81/blob/main/docs/SUPPORTED_DEVICES_MATRIX.md).

#### Tier 1 Zero-Day SoC & Form-Factor Summary (`0` DSP / Host Edits Required)

| Tier & Snapdragon SoC (Hexagon ISA · Adreno GPU) | Status | Smartphones | Gaming Phones | Foldables & Flips | Tablets | Handhelds | Dev Kits / SOMs | **Total** | `16/24 GB` / `12 GB` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Tier 1A · `SM8850` Family** *(8 Elite Gen 5 · `v81` `8` HVX `40b` VA · Adreno `840`)* | **Live Verified** | 26 | 10 | 6 | 8 | 0 | 1 | **51** | `47` / `4` |
| **Tier 1B · `SM8845`** *(8 Gen 5 · `v81` `8` HVX `40b` VA · Adreno `829` HPM-safe)* | **Zero-Day Beta** | 9 | 1 | 1 | 4 | 0 | 0 | **15** | `11` / `4` |
| **Tier 1C · `SM8750` Family / `Q-8750`** *(8 Elite · `v79` `6` HVX `32b` VA · Adreno `830`)* | **Zero-Day Beta** | 30 | 11 | 10 | 7 | 3 | 2 | **63** | `58` / `5` |
| **ALL TIER 1 ZERO-DAY TOTAL** | **Zero-Day Ready** | **65** | **22** | **17** | **19** | **3** | **3** | **129** | **`116` / `13`** |

#### Complete Verified 129-Device Roster (Expand by SoC Family — All 6 Form Factors)

<details>
<summary><strong>Tier 1A — Snapdragon 8 Elite Gen 5 (<code>SM8850</code> · Hexagon v81 · Adreno 840 · Live Verified): All 51 Verified Devices (47 × 16/24 GB Rec, 4 × 12 GB Only)</strong></summary>

#### Smartphones (26)
- **`16 GB / 24 GB` Recommended (24):** **Galaxy S26 Ultra** (`SM8850-1-AD`, `12 GB`, **`16 GB`** *(512 GB / 1 TB)*); **Xiaomi 17** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Pro Max** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Max** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Ultra Leica Edition** *(CN)* / **Leica Leitzphone powered by Xiaomi** *(Global)* (`SM8850-AC`, **`16 GB`**); **Redmi K90 Pro Max** *(CN, incl. Lamborghini Ed.)* / **POCO F8 Ultra** *(Global)* (`SM8850-AC`, `12 GB`, **`16 GB`**); **Redmi K100 Pro Max** *(CN)* / **POCO F9 Ultra** *(Global)* (`SM8850-AC`, **`16 GB`**); **Redmi K100 Pro** *(CN)* / **POCO F9 Pro** *(Global)* (`SM8850-1-AB`, `12 GB`, **`16 GB`**); **OnePlus 15** (`SM8850-AC`, `12 GB`, **`16 GB`**); **OnePlus 15T** (`SM8850-AC`, `12 GB`, **`16 GB`**); **OPPO Find X9 Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(Ultra ONLY — base/Pro Dimensity excluded)*; **vivo X300 Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(Ultra ONLY — base/Pro Dimensity excluded)*; **Realme GT 8 Pro** *(incl. Aston Martin F1 Limited Edition)* (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Magic8** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Magic8 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Magic8 RSR (Porsche Design)** (`SM8850-AC`, **`16 GB`**, **`24 GB`**); **Honor Magic9** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Magic9 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Robot Phone** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Nubia Z80 Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Nubia NaviX Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Sony Xperia 1 VIII** (`SM8850-AC`, `12 GB`, **`16 GB`** *(select trims)*).
- **`12 GB`-Only Supported (2):** **Galaxy S26+** *(US / Canada / China / Japan ONLY)* (`SM8850-1-AD`, `12 GB`) *(US/CA/CN/JP ONLY; EU/KR/IN/RoW Exynos 2600 excluded)*; **Galaxy S26** *(US / Canada / China / Japan ONLY)* (`SM8850-1-AD`, `12 GB`) *(US/CA/CN/JP ONLY; EU/KR/IN/RoW Exynos 2600 excluded)*.

#### Gaming Phones (10)
- **`16 GB / 24 GB` Recommended (10):** **RedMagic 11 Pro (`NX809J`)** (`SM8850-AC`, `12 GB`, **`16 GB`**, **`24 GB`**) *(Live Verified Ref; active fan)*; **RedMagic 11 Pro+** *(incl. Golden Saga Limited Edition 24 GB)* (`SM8850-AC`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 11S Pro** (`SM8850-1-AD`, `12 GB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 11S Pro+** (`SM8850-1-AD`, **`16 GB`**, **`24 GB`**) *(active fan)*; **iQOO 15** (`SM8850-AC`, `12 GB`, **`16 GB`**); **iQOO 15 Ultra** (`SM8850-AC`, **`16 GB`**, **`24 GB`**) *(active fan)*; **iQOO Neo 12** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(active fan)*; **Honor Win** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(active fan)*; **OnePlus Ace 7 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(active fan)*; **OnePlus Ace 7** (`SM8850-1-AB`, `12 GB`, **`16 GB`**) *(active fan)*.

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

#### Planned / Future Roadmap (Tier 2 — NOT Zero-Day) & Critical Exclusion Traps

- **Tier 2 — Planned / Future Roadmap (`>= 12 GB` Trims Only, NOT Zero-Day):** `Hexagon v75` (`SM8650` Snapdragon 8 Gen 3, `SM8735` Snapdragon 8s Gen 4) and `Hexagon v73` (`SM8550` Snapdragon 8 Gen 2, `SM8635` 8s Gen 3, `SM7675` 7+ Gen 3) require planned `-mv75` / `-mv73` DSP skeleton ports (see [`SUPPORTED_DEVICES_MATRIX.md`](https://github.com/midhatn/harmony-hexagon-v81/blob/main/docs/SUPPORTED_DEVICES_MATRIX.md) §2.2 & §3.4).
- **Regional Exynos Splits (Excluded!):** Samsung **Galaxy S26 / S26+** in EU/KR/IN/RoW and **Galaxy Z Flip 8** in RoW/EU/KR/IN ship **Exynos 2600**, and **ALL Galaxy Z Flip 7** units ship **Exynos 2500** (NO Hexagon NPU -> Excluded!). By contrast, Galaxy S26 Ultra, S25 series, Z Fold 7/8, and Z TriFold are 100% Snapdragon worldwide.
- **Dimensity, Custom-Silicon & XR Lookalikes (Excluded!):** Base/Pro **OPPO Find X9/X8** & **vivo X300/X200** (ONLY `Ultra` uses Snapdragon!), **Galaxy Tab S10/S11** (Dimensity), **Xiaomi 15S Pro / MIX Fold 5** (`Xring`), **Nubia Flip** series, **Samsung Galaxy XR** (`XR2+ Gen 2`), and cancelled **ASUS ROG Phone 10 / Zenfone 13**.
- **Gaming Handheld & Tier 2 Lookalike Traps (Excluded!):** Only true **`SM8750` / `Dragonwing Q8`** handhelds (`AYN Odin 3` Pro/Max/Ultra, `AYN Odin 3 Portal`, `KONKR Pocket FIT Elite` `>= 12 GB`) qualify! **EXCLUDED:** `Snapdragon G3 Gen 3` / `G3x Gen 2` handhelds (`AYANEO Pocket S2/S/EVO/DS`, base `KONKR Pocket FIT`, `OneXSugar Sugar 1`, cancelled `Pocket S3`), `Retroid Pocket 6` (8 Gen 2), `RedMagic 10 Air` / `ROG Phone 9 FE` / `vivo X Fold 5` (`SM8650`), `Meizu 22` / `Sharp AQUOS R11` / `Nothing Phone (3)` (`SM8735`), and unverified next-gen `SM8950`/`SM8975` Gen 6 devices (watchlist in [`TIER1_ALL_DEVICES.md`](https://github.com/midhatn/harmony-hexagon-v81/blob/main/docs/TIER1_ALL_DEVICES.md) §6.6).
- **`< 12 GB` Base-Trim Exclusion & OEM Caveats:** **17 Tier 1 models** also sell an **`8 GB` base trim** (e.g. `Honor WIN Pad`, `iQOO Pad Pro 8.8`, `Xiaomi Pad 8 Pro/9 Pro`, `OPPO Pad Mini`, `AYN Odin 3 Base`, `KONKR Pocket FIT Elite 8 GB`) — **ALL `8 GB` trims are permanently excluded**. On `12 GB` phones, disable OEM **Virtual RAM Expansion** (ColorOS/OxygenOS/HyperOS); on Samsung/HyperOS/handheld ROMs, Harmony's live `nativeProbeNpuFastRpc` probe detects any Knox DEFEX / SELinux restriction cleanly.

---

## Release Artifacts (`manifest.json` & `SHA256SUMS`)

Full 64-character SHA-256 digests and exact byte sizes are machine-verified in [`manifest.json`](manifest.json) and [`SHA256SUMS`](SHA256SUMS).

| File | Role | Exact Size | Tier | SHA-256 (prefix) | Description |
| :--- | :---: | ---: | :---: | :---: | :--- |
| [`Qwen4-35B-A3B-Harmony-V4_fitq_10g_ac.q4rm`](Qwen4-35B-A3B-Harmony-V4_fitq_10g_ac.q4rm) | `trunk` | `12.17 GB` (`11.33 GiB`) | **Required** | `e024662f3d299810...` | 100%-RAM 4-code `FITQ32` + `AlphaCentauri` + `P12B` trunk (`avg 2.125 bpw`) |
| [`tokenizer.q4t`](tokenizer.q4t) | `tokenizer` | `5.8 MiB` | **Required** | `759339ff07fa6101...` | Zero-dependency `248,320`-vocab BPE with chat, reasoning & XML tool templates |
| [`engram_page4k_q4.q4e2`](engram_page4k_q4.q4e2) | `engram` | `10.57 GB` (`9.84 GiB`) | **Recommended** | `7926b93a8ccf9d64...` | Compact 0-RAM UFS `O_DIRECT` Engram (`~21 GB` bundle, `95.49%` Top-1, `906K` LRU) |
| [`dflash2_oceanz_hvx_w4q8.q4d`](dflash2_oceanz_hvx_w4q8.q4d) | `dflash2` | `262.9 MiB` | **Recommended** | `0f5f47fbfd097ce7...` | 5-layer OceanZ `DFlash2` parallel speculative drafter (`W4/Q8`, `AL = 3.02` live) |
| [`qwen4_vision_q8.q4v`](qwen4_vision_q8.q4v) | `vision` | `458.1 MiB` | **Recommended** | `018412fec7a09415...` | On-device 27L `Q8_0` Vision & Video encoder (`421 ms` cold / `230 ms` DSP, `0 MB` idle) |
| [`engram_page4k_i8.q4e2`](engram_page4k_i8.q4e2) | `engram` | `21.14 GB` (`19.69 GiB`) | Optional | `088ed5d8e0b98e99...` | Max-Intelligence 0-RAM UFS `O_DIRECT` Engram (`~32 GB` bundle, `96.02%` Top-1, `43.9 dB`) |
| [`swift_attn_overlay_v4.q4sc`](swift_attn_overlay_v4.q4sc) | `overlay` | `1.09 GB` (`1.04 GiB`) | Optional (`+0 B` RAM) | `99a5bae58695e3a5...` | Runtime `ukisai/Swift-Qwen4-35B-A3B` 130-tensor attention/GDN overlay (`+0 B` RAM, shorter `<think>`, higher `DFlash2` accept; pair w/ `swift_attn_overlay_v4.q4sc.json`) |

---

## 1-Command Quickstarts

### 1. `Harmony: Chat with Qwen4` (Android 16 APK — Recommended)
1. Install **`Harmony: Chat with Qwen4`** (`com.harmony.qwen4`) from [`midhatn/harmony-android` `v0.3.0`](https://github.com/midhatn/harmony-android/releases/tag/v0.3.0) (Play `.aab` or sideload `.apk`, zero-SDK rebuildable via `.\build_apk.ps1 -FetchEngine`).
2. Open the **Welcome / Models** screen — Harmony fetches [`manifest.json`](manifest.json) and offers 1-tap **Compact (`~21 GB` default, `engram_page4k_q4.q4e2`)** or **Max Intelligence (`~32 GB`, `engram_page4k_i8.q4e2`)** plus optional `+0 B` RAM **`Swift-Qwen4`** reasoning overlay (`swift_attn_overlay_v4.q4sc`), with resumable download, streaming SHA-256 verification, and native F2FS `O_DIRECT` storage (`noBackupFilesDir/models/`).
3. Tap **Start Engine** to run the bare-metal Hexagon `v0.6.0-arm29a` + Adreno Vulkan 1.4 backend (`114.5 tok/s` `P=2000`, `K=128`, `gpu=55%`, sticky L0 `Q4PC` prefix cache, `0.0%` JNI overhead) on **`http://127.0.0.1:8080/v1`**.

### 2. Hermes APK / Termux OpenAI API & Local Verifiable RSI (`tools/harmony_rsi.py`)
Point **Hermes**, Termux Python scripts, or any OpenAI SDK client directly at the running Harmony service:
- **Base URL:** `http://127.0.0.1:8080/v1` · **Health/Telemetry:** `GET http://127.0.0.1:8080/v1/health` · **Model ID:** `qwen4-35b-a3b-harmony`
- Supports streaming SSE, sticky L0 `system`-prompt `Q4PC` prefix caching (`26.6×–71.1×` faster warm TTFT), OpenAI `"logprobs": true` & `"top_logprobs": 0..5` (for `DeepConf` / local RSI via zero-dep [`tools/harmony_rsi.py`](https://github.com/midhatn/harmony-hexagon-v81/blob/main/tools/harmony_rsi.py)), `reasoning_effort`, `thinking_budget`, `chat_template_kwargs.enable_thinking`, `loop_guard`, native XML `tools`, `image_url`, and video frames.

### 3. Termux / ADB Bare-Metal CLI ([`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81))
```bash
mkdir -p "$HOME/harmony/models" && cd "$HOME/harmony/models"
huggingface-cli download MidhatN/Qwen4-35B-A3B-HexagonV81 \
  Qwen4-35B-A3B-Harmony-V4_fitq_10g_ac.q4rm tokenizer.q4t \
  engram_page4k_q4.q4e2 dflash2_oceanz_hvx_w4q8.q4d qwen4_vision_q8.q4v SHA256SUMS \
  --local-dir .
sha256sum -c --ignore-missing SHA256SUMS

# Tri-Silicon Vulkan 1.4 + BS-S2 HMX QSA Prefill (114.5 tok/s P=2000) + Lossless DFlash2 Decode
export ADSP_LIBRARY_PATH="$PWD;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp"
./q4-npu \
  --model Qwen4-35B-A3B-Harmony-V4_fitq_10g_ac.q4rm \
  --engram engram_page4k_q4.q4e2 \
  --dflash2 dflash2_oceanz_hvx_w4q8.q4d \
  --tokenizer tokenizer.q4t \
  --tier2-mode dma40 --prefill-gpu-share 55 --prefill-chunk 128 \
  --spec dflash2 --draft-n 3 \
  --prompt "Implement a lock-free SPSC ring buffer in C11 using stdatomic.h."
```

### Recommended Sampling & Reasoning Controls (`generation_config.json`)

| Regime | `temperature` | `top_p` | `top_k` | Use Case & Provenance |
| :--- | ---: | ---: | ---: | :--- |
| **Official Default (`generation_config.json`)** | `1.0` | `0.95` | `20` | Upstream `Qwen/Qwen4-35B-A3B` thinking generation (`do_sample: true`, `eos_token_id: [248046, 248044]`) |
| **Coding / Tool Calling (`reasoning_effort: high`)** | `0.6` | `0.95` | `20` | Balanced deterministic tool arguments + concise reasoning (`--thinking-budget` supported) |
| **Deterministic Greedy Verification** | `0.0` | `1.0` | — | Reproducible benchmarks, `--verify-golden` 248,320-logit parity, and exact `DFlash2` verification |

---

## Held-Out Quantization Fidelity (`A100-80GB`, Untouched BF16 Teacher)

Evaluated directly against untouched BF16 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) across **6 domains / 14 sub-domains (`17,325` assistant-masked scored tokens, `40` layers, `20,592` tensors, `--activation a8 --kl-mask auto`, `0` fallback rows)** — full JSON in [`harmony_eval_report.json`](harmony_eval_report.json) and [`recipe/eval_kld.json`](recipe/eval_kld.json):

### 1. 6-Domain & 14-Sub-Domain Held-Out Fidelity (`V4` 4-Code `{t2, t2p5, t3, t4}` Base)

| Domain (`Sub-Domains`) | Scored Tokens | Forward KL | Reverse KL | Top-1 vs BF16 | Top-5 vs BF16 | HC Flips (`p ≥ 0.9`) | Quant / BF16 PPL (`ΔPPL`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Structured** (`sql_tables`, `json_schema`) | `1,017` | **`0.0349`** | `0.0422` | **`96.95%`** | **`99.80%`** | `1 / 779` (`0.13%`) | `1.609` / `1.606` (`+0.23%`) |
| **Agentic** (`tools_parallel`, `multistep`, `nocall`) | `1,953` | **`0.0670`** | **`0.0648`** | **`94.37%`** | **`99.69%`** | `2 / 1,301` (`0.15%`) | **`1.819` / `1.821` (`-0.10%`)** |
| **Code** (`code_edit`, `code_gen`) | `2,062` | **`0.0544`** | **`0.0496`** | **`94.28%`** | **`99.52%`** | `2 / 1,512` (`0.13%`) | `1.663` / `1.643` (`+1.21%`) |
| **STEM** (`stem_math`, `stem_science`) | `2,863` | `0.0855` | `0.0805` | `88.86%` | **`99.65%`** | `2 / 1,343` (`0.15%`) | `2.457` / `2.378` (`+3.31%`) |
| **Chat** (`constraints`, `factual`, `creative`) | `3,589` | `0.1632` | `0.1533` | `84.70%` | `98.77%` | `8 / 1,296` (`0.62%`) | `5.249` / `5.095` (`+3.02%`) |
| **Multilingual** (`ja` chat, `es`/`pt` prose) | `5,841` | `0.2549` | `0.2601` | `79.68%` | `97.33%` | `35 / 2,108` (`1.66%`) | `8.435` / `8.278` (`+1.89%`) |
| **6-Domain Equal-Macro Average** | `17,325` | **`0.1100`** | **`0.1084`** | **`89.81%`** | — | — | — |
| **Pooled All-Token Total (`16` Docs)** | `17,325` | **`0.1500`** | **`0.1484`** | **`86.64%`** | **`98.68%`** | **`50 / 8,339` (`0.60%`)** | **`3.923` / `3.848` (`+1.95%`)** |

*Notable sub-domain highlights:* `tools_parallel` (`97.78%` Top-1, `0/659` HC flips, `-0.20%` PPL), `json_schema` (`97.69%` Top-1, `-0.53%` PPL), `code_edit` (`96.84%` Top-1), `sql_tables` (`96.40%` Top-1, `0/390` HC flips), and `stem_math` (`94.16%` Top-1, `0/620` HC flips).

### 2. `AlphaCentauri` Post-Quant Distillation (`PROMOTE`, `+0 B` RAM) & `P12B` Lossless Packing

Following 4-code `FITQ v1.0.4` conversion, `AlphaCentauri` (`tail-focus`, `223.04M` trainable params across `537` exact dense/control tensors + `20,591` continuous FP16 `s_row` scales, `weights_sha256 = c1b1a838...`) passed **every FITQ promotion gate (`decision: PROMOTE`, `0` failed checks)**, followed by bit-exact `HVX_P12_BF16` (`LLM-Fold12`) packing of all `63/63` eligible BF16 dense matrices (`-26.13 MiB`, `0-ULP`):

| Post-Quantization Refinement Stage | Before | After | Delta / Verdict |
| :--- | ---: | ---: | :--- |
| **`AlphaCentauri` 4K Validation (`35,450` HC tok): Fwd / Rev KL** | `0.2216` / `0.1957` | **`0.2158` / `0.1894`** | **`-2.65%` Fwd / `-3.21%` Rev KL** |
| **`AlphaCentauri` 4K Validation: Top-1 / HC Flips** | `85.11%` / `437` | **`85.36%` / `385`** | **`+0.25 pp` Top-1 / `-11.9%` HC Flips** (`-52` flips) |
| **`AlphaCentauri` Promotion Suite: Pooled KL / Rev KL** | `0.12396` / base | **`0.12278`** | **`-0.95%` Pooled / `-0.78%` Rev KL** (`PROMOTE`) |
| **`AlphaCentauri` Promotion Suite: Long-Context HC Flips** | `16` | **`12`** | **`-25.0%` (`4` resolved, `0` introduced!)** |
| **`HVX_P12_BF16` (`LLM-Fold12`, `63/63` Mats)** | `12,195.9 MB` | **`12,168.5 MB`** | **`-27.4 MB` (`0-ULP`, `ΔKL = 0.000000`, `63/63` exact)** |

### 3. Real-Data `A100` `16×2048` 40-Layer Zero-RAM Engram Ceiling (`18,809` Scored Tokens, `524K` Active Rows)

| Engram Tier (`Q4E2` UFS 4.1 `O_DIRECT`) | File Size (`Total Bundle`) | Macro KL | Pooled KL | Top-1 vs BF16 | SQNR (`Rel L2`) | HC Flips | `64 MiB` CLOCK Cache |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`engram_page4k_q4.q4e2`](engram_page4k_q4.q4e2)** (*Compact Default · `Lloyd-4`*) | `10.57 GB` (`~21 GB`) | `0.0151` | `0.0192` | **`95.49%`** | `20.6 dB` (`9.32%`) | `3 / 11,573` | **`906,876` rows (`1.87×`)** |
| **[`engram_page4k_i8.q4e2`](engram_page4k_i8.q4e2)** (*Max Intelligence · `INT8`*) | `21.14 GB` (`~32 GB`) | **`0.0104`** | **`0.0131`** | **`96.02%`** | **`43.9 dB`** (`0.64%`) | `4 / 11,573` | `484,966` rows (`1.00×`) |

![Held-Out 6-Domain and 14-Sub-Domain BF16 Fidelity](assets/charts/01_domain_fidelity_kld.png)

### 4. Historical Harmony `V1 → V3` Quantization Progression (`4,096`-Token Real BF16 Reference, `BF16 PPL = 7.9848`)

| Profile | Gen / Codec | Exact Disk Size | PPL (`BF16 = 7.9848`) | Mean KLD | Top-1 Agree | Top-5 Contain | Sure Flips (`n=1,437`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`V3_max_17g`** | v3 `FNT-i8` (`4.066b`) | `20.361 GB` | `8.1227` | **`0.05445`** | **`90.58%`** | **`99.61%`** | **`3` (`0.21%`)** |
| **`V3_iq_13g`** | v3 `FNT-i8` (`3.068b`) | `16.339 GB` | `8.1640` | `0.11105` | `86.77%` | `98.83%` | `12` (`0.84%`) |
| **`V3_bal_11g`** | v3 `FNT-i8` (`2.559b`) | `14.290 GB` | `8.2822` | `0.17727` | `84.06%` | `98.24%` | `12` (`0.84%`) |
| `W4_max_v2` | v2 `TILE32` (`4.283b`) | `21.234 GB` | `8.0711` | `0.06486` | `89.67%` | `99.51%` | `7` (`0.49%`) |
| `A_iq_v2` | v2 `TILE32` (`3.268b`) | `16.790 GB` | `8.2760` | `0.14100` | `85.67%` | `98.41%` | `17` (`1.18%`) |

*Why V4 (`11.33 GiB` disk / `8.74 GB` `DMA-BUF`) supersedes V1–V3:* Harmony V4 cuts trunk footprint by **`40%`** vs `V3_max_17g` (`20.36 GB → 12.17 GB`) and **`26%`** vs `V3_iq_13g` (`16.34 GB → 12.17 GB`) so **100% of active weights fit simultaneously inside 16 GB smartphone RAM**, while delivering `0.1100` 6-domain Macro KL (`89.81%` Macro Top-1) and executing all 4 FITQ codes with zero LUT lookups on both Hexagon `v81` HVX and Adreno `840` Vulkan 1.4.

---

## Verified Live Silicon Benchmarks (Redmagic 11 Pro, `SM8850`, Stock `2,112 MHz`)

All measurements recorded directly on an **unrooted retail Redmagic 11 Pro (`NX809J`, `SM8850`, `16 GB` LPDDR5X, Android 16, stock `2,112 MHz` Hexagon `v81` + Adreno `840` Vulkan `1.4.295`, `dmabuf_sync=on`, `0` scalar fallbacks, `loop_rc=0x0`)** — raw JSONs in [`eval_results/bench_summary.json`](eval_results/bench_summary.json) and [`recipe/bench_rm11_stock.json`](recipe/bench_rm11_stock.json):

### 1. Champion `v0.6.0-arm29a` + `V4_fitq_10g_ac.q4rm` Live Silicon Summary

| Workload (`V4_fitq_10g_ac` + `engram_page4k_q4.q4e2`) | Throughput / Latency | Peak `DMA-BUF` / `Avail` | Spec / Cache / Parity Verification |
| :--- | ---: | :---: | :--- |
| **`P=2000` Wave-11B `K=128` + Vulkan 1.4 (`gpu=55%`)** | **`114.48 tok/s`** (`17.47 s`, **`54.2 tok/s/GHz`**) | `9,578 MB` / `548–835 MB` | **`#1` Global Stock Record**; `qsa 2.97×` (`2.52 s`), `shared 1.60×`, `0` fallbacks, `p12=63` |
| **`P=512` Wave-11B `K=128` + Vulkan 1.4 (`DFlash2` / `MTP`)** | **`83.09`** / **`82.33 tok/s`** (`6.16 s`) | `9,600 MB` / `835 MB` | `P=2000` w/ `DFlash2` loaded: **`111.90 tok/s`** (`AL = 4.92`, `0` GPU decode calls) |
| **`P=2000` Solo Hexagon `v81` NPU (`K=128`, `gpu=0%`)** | **`105.63 tok/s`** (`18.93 s`, **`50.0 tok/s/GHz`**) | `9,578 MB` / `811 MB` | `+58%` over prior `arm27b` solo NPU (`66.8 tok/s`) with **ZERO GPU** |
| **In-RAM `Q4PC` Prefix Cache (`q4-npu-v66 --serve`)** | **`220.4 ms` TTFT (`71.1×`)** / **`588.0 ms` L0 Sys (`26.6×`)** | `9,152 MB` / `1,416 MB` | `0.6 ms` load + `11.4 ms` sync (`0`-byte exact diff); sticky L0 system anchor + SSE `logprobs` |
| **Long-Context `BS-S2` Needle (`1,802` dense / `2,753` sparse)** | **`95.5`** / **`86.4 tok/s`** cold | `9,600 MB` / `753 MB` | Exact **`COBALT-FALCON-7492` (`Entry #409`)** on both `<=2048` dense & `>2048` sparse `4KVP` |
| **Lossless `DFlash2` C11 Code Gen (`draft-n=3`, `160` tok)** | **`22.4 tok/s`** zm (`14.7` wall) | `8,183 MB` / `2,155 MB` | **`70%` accept (`AL = 3.02`)**, `+0 B` RAM `Swift-Qwen4` overlay lifts math `90%` / code `75%` |
| **Peak Zero-Miss Decode (`arm21b` / Android 16 APK)** | **`25.8 tok/s`** (CLI) / **`24.01 tok/s`** (APK) | `~8.2–9.5 GB` | Live `untrusted_app` APK **`OK 2/2`**, `0.0%` JNI overhead, `16 KB` Play-aligned |
| **27-Layer `Q8_0` Vision (`224×224`) & 4-Frame Video** | **`421.0 ms`** cold (`230 ms` DSP) / **`875.4 ms`** 4f | **`0 MB` idle** | **`9.02×`** speedup (`3,796 → 421 ms`); **`cos = 1.0000000000`** vs BF16-FP32 oracle; `3/3` E2E PASS |
| **Controlled Parity (`gpu=0%` vs `gpu=55%`, `BS-S2` vs HVX)** | **`cos = 1.00000000`** (`gpu`) / **`KL = 0.011–0.022`** | `9,578 MB` | Vulkan GPU peel `0.0` diff; `5/5` exact top-5 match at `K=128` across `248,320` logits |

![Live SM8850 Prefill Evolution and Phase Breakdown](assets/charts/02_sm8850_prefill_evolution.png)

### 2. Paired Backend Showdown on Redmagic 11 Pro (`SM8850`, Stock `2,112 MHz`, `dmabuf_sync=on`)

| Engine Stage & Co-Execution Backend | `P=512` (`tok/s`) | `P=2000` (`tok/s`) | `DMA-BUF` (`MB`) | GPU Backend Details |
| :--- | ---: | ---: | ---: | :--- |
| Wave-8 `arm25a` Solo NPU (`V4_base`) | `56.8` | `54.0` | `8,177` | Hexagon `v81` only (`1.28×` over Wave-6) |
| Wave-11B `arm27b_pad3to4` Solo NPU (`V4_base`, `gpu=0%`) | `74.5` | `78.9` | `8,177` | `rem==3 -> pad-to-k4` cuts `nt=3` FITQ32 compute `-26%..-38%` |
| Wave-10F OpenCL Co-Exec (`V4_base`, `gpu=35%`, `strip=4`) | `75.9` | `82.4` | `8,177` | OpenCL ION zero-copy (`6,375 ms` GPU, `4.4 GB/s` eff.) |
| Wave-11A-1b Vulkan 1.4 HPM (`V4_base`, `gpu=55%`, `14/14` slabs) | `77.6` | `84.0` | `9,585` | Vulkan 1.4 `9.27 MiB` HPM + `K_SPLIT=4` (`4,775 ms`, `8.3 GB/s`) |
| `v0.5.0-arm27b` Vulkan 1.4 HPM + `V4_fitq_10g_ac` (`K=64`, `gpu=55%`) | `80.8` | `84.7` | `8,739` | Vulkan 1.4 HPM + `K_SPLIT=4` (`4,895 ms`, `8.9 GB/s`, `2.0×` OpenCL) |
| `v0.6.0-arm29a` `BS-S2` HMX QSA Solo NPU (`K=128`, `gpu=0%`) | `77.4` | **`105.6`** | `9,578` | 8T HMX QSA (`2.52 s`, `2.97×`) + `K=128` 0-malloc + 8T `shared` (`0` GPU!) |
| **`v0.6.0-arm29a` `BS-S2` HMX QSA + Vulkan 1.4 (`K=128`, `gpu=55%`)** | **`83.1`** *(DF2)* / **`81.4`** | **`114.5`** | **`9,578`** | **`#1` Global Stock Record (`54.2 tok/s/GHz`, beats closed QNN `109.2`!)** |

### 3. Smartphone & Snapdragon `Qwen4-35B-A3B` Leaderboard (Real Measured Hardware, Dec 2026)

Every entry below reflects primary-source real-device measurements audited across GitHub and Hugging Face (see [`eval_results/bench_summary.json`](eval_results/bench_summary.json)):

| Rank | Project / Engine | Device & SoC | Measured Prefill (`tok/s`) | Measured Decode (`tok/s`) | RAM / Context | Vision & Tools | License |
| :---: | :--- | :--- | ---: | ---: | :---: | :---: | :---: |
| **#1** | **[Harmony `v0.6.0-arm29a`](https://github.com/midhatn/harmony-hexagon-v81) *(This Release)*** | Redmagic 11 Pro (`SM8850`, 16 GB) | **`114.5`** (`P=2000`) / **`83.1`** (`P=512`) | **`22.4`** (`DF2`) / **`25.8`** (peak zm) | **`8.7–9.6 GB`** / **`1M`** | **27L ViT + 4f Video + XML Tools + 71× Q4PC** | **`Apache-2.0`** |
| **#2** | `omko-ai/Qwen4-35B-A3B-QNN` (`v0.6.2`) | Xiaomi 17 Ultra (`SM8850`, 16 GB) | **`109.2`** (`P=2000`) | `24.3` | `9.5 GB` / `16K` | Text-only (no Vision) | Closed `OOML v1.0` |
| **#3** | `afsozer/hexagon-qwen4` | Honor Magic7 Pro (`SM8750`, 12 GB) | `58.6` (`P=2000`) | `11.6` cool / `10.0` stock | `~8.2 GB` / `128K` | 27L ViT (`1.07 s`) | `MIT` |
| **#4** | `int3ks/BigMoeOnEdge-Snap` (`v8.14`) | MagicPad 3 Pro (`SM8850`, 16 GB) | `62.0` | `10.0` (`9.5–11.1`) | `~7.5 GB` | Tools | `Apache-2.0` |
| **#5** | `ThinkOffApp/tensorfold-android` (`v0.4.2`) | Galaxy Z Fold8 (`SM8850`, 12 GB) | `22.5` (`P=551`) | `15.1` (`2b` Fast) / `10.5` (`4b`) | `~7.0 GB` | Text | `AGPL-3.0` app / `Apache-2.0` eng |
| **#6** | `RubenTorney/tarkh` (`v1.3.1`, `256E` unpruned) | Galaxy S24 Ultra (`SM8650` CPU, 12 GB) | `31.3` (`P=256`) | `17.8` CLI (`KLD 0.445`) | `5.9 GB` | Text | `Apache-2.0` weights (GH unlicensed) |
| **#7** | `th0rgal Full40-HMX-Compact` | `SM8750` (`v79`) | `103.0` (`P=512`, `1.70 W`) | `6.9` (lossy `Q1_0`) | `8.9 GB` | Text-only | `Apache-2.0` |
| **#8** | `mpesce/watershed-next` | iPhone 18 Pro (`12 GB`) | — | `10.1` cool / `7.5` sust. | `5.4 GB` / `32K` | Text | `MIT` |

![Smartphone and Snapdragon Pareto Frontier](assets/charts/03_smartphone_leaderboard_pareto.png)

### 4. Verified `SM8850` Hardware Roofline, Bandwidth Inversion & `O(n log n)` Scaling

| Subsystem / Kernel (Live Redmagic 11 Pro `NX809J`, Stock Clocks) | Measured Ceiling | Engineering Significance |
| :--- | ---: | :--- |
| **Hexagon `v81` 32-bit `uDMA` (`srcbypass=1`)** | **`75.36 GB/s`** | Fastest master on `SM8850` (bandwidth inversion vs Apple/AMD UMA!); `0%` HVX cycles |
| **40-bit Extended-VA `uDMA` (`desc_type=10`, `7.50 GiB`)** | **`62.46 GB/s`** | Unlocks 100%-RAM trunk residency beyond the 3.5 GiB 32-bit cDSP VA limit |
| **Deep-HMX FP16 `:deep` (`K=2048` chained)** | **`26.97–27.41 TFLOPS`** | `0/2048` mismatches; drives dense prefill, PLE (`34.4×`), and batch verify |
| **Zero-LUT HVX Planar (`W4_G64` / `W3`) vs `vgather`** | **`320.0` / `163.1 GB/s`** vs `22.7 GB/s` | Zero-LUT `FITQ32` completely hides weight decode behind `uDMA` |
| **Oryon `6T` NEON / Adreno `840` Peak / `uDMA+CPU`** | **`72.98` / `66.0` / `70.19 GB/s`** | Explains why decode belongs on solo NPU while prefill gains from Vulkan 1.4 HPM MoE |
| **UFS 4.1 `O_DIRECT` (`4 KiB` QD16 / `1.18 MiB` QD8)** | **`528.9 MB/s`** / **`3,551.4 MB/s`** | `16` `Q4E2` Engram rows in `~0.12 ms` overlapped behind `blk.0` (`0 MB` `dma_buf`) |
| **FastRPC `RPC_POLL_QOS(1000 µs)` p50 RTT** | **`56.0 µs`** (`-40%` vs `93.7 µs`) | Eliminates per-layer host-DSP wakeup jitter |
| **Separate-Tree `O(n log n)` Scaling (`1× → 8×`)** | **Zero quadratic bugs** | Prefix cache `15.7×` (`p=1.01`), `1M` QSA top-k `59.8×` (`p=0.62`, `514/514` bit-exact) |

![16 GB RAM Budget, Engram Tiers and SM8850 Bandwidth Inversion](assets/charts/04_memory_engram_coexec.png)

---

## Container ABI & Bit-Exact Reference Verification

All containers use strict C11 `4,096 B`-aligned binary headers defined in [`include/q4_format.h`](https://github.com/midhatn/harmony-hexagon-v81/blob/main/include/q4_format.h) with reference C decoders shipped directly in [`recipe/fitq_ref.h`](recipe/fitq_ref.h) and [`recipe/engram_page4k_ref.h`](recipe/engram_page4k_ref.h):

```python
import hashlib, json
from pathlib import Path

# Verify every downloaded artifact against the single-source-of-truth manifest.json
manifest = json.loads(Path("manifest.json").read_text())
for entry in manifest["files"]:
    p = Path(entry["filename"])
    if not p.exists():
        continue
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    assert h.hexdigest() == entry["sha256"], f"SHA-256 mismatch: {p.name}"
    assert p.stat().st_size == entry["size_bytes"], f"Size mismatch: {p.name}"
    print(f"OK  {p.name:44s}  {entry['size_bytes']/1e9:6.2f} GB  {entry['format']}")
```

For full end-to-end reproduction from untouched `Qwen/Qwen4-35B-A3B` BF16 weights (`colab_v4_v104_driver.py`, `export_ac_dense_sidecars.py`, `merge_v4_fitq_q4rm.py`, `pack_p12_q4rm.py`, `pack_engram_page4k_q4.py`, `pack_engram_page4k_i8.py`), see [`recipe/REPRODUCE.md`](recipe/REPRODUCE.md).

---

## Attributions & Licenses

Distributed under the **Apache License 2.0** (`SPDX-License-Identifier: Apache-2.0`, zero GPL/LGPL/AGPL/CC-BY-NC code or weights). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full provenance:

- **Qwen Team** — [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (*Apache-2.0*).
- **Morrowmake** — [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) (`v1.0.4`, `5c79229ec6`, *Apache-2.0* code / *CC-BY-4.0* `FORMAT.md`).
- **AlphaCentauri / radbrad86** — [`radbrad86/fitq`](https://github.com/radbrad86/fitq) (`feat/v104-work`, `c913cf2e22`, *Apache-2.0*).
- **OceanZ & RadixArk** — [`OceanZ/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2) & [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (*Apache-2.0*).
- **LLM-Fold12 (`05yuki`)** — [`05yuki/LLM-Fold12`](https://github.com/05yuki/LLM-Fold12) (*Apache-2.0*) lossless 12-bit BF16 plane encoding (`HVX_P12_BF16`).
- **LookAtMyQuant (`ShinMegamiBoson`) & ISTA-DASLab (`RCO`)** — [`ShinMegamiBoson/lookatmyquant`](https://github.com/ShinMegamiBoson/lookatmyquant) (*MIT*) & [`IST-DASLab/RCO`](https://github.com/IST-DASLab/RCO) (*Apache-2.0*).
- **Harmony Ecosystem** — Bare-metal engine [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81) & Android 16 app [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) (*Apache-2.0*).
