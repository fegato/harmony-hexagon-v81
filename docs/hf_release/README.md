---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
license: apache-2.0
library_name: harmony-hexagon-v81
pipeline_tag: image-text-to-text
language:
  - en
  - zh
  - multilingual
tags:
  - qwen4
  - hexagon-v81
  - snapdragon
  - sm8850
  - fitq
  - alphacentauri
  - android
  - mobile
  - moe
  - quantization
  - dflash2
  - engram
---

# Qwen4-35B-A3B — Hexagon v81 Hardware-Specific Release (`Harmony v4.1-arm23`)

Self-contained hardware-specific quantization pack of **`Qwen/Qwen4-35B-A3B`** engineered for **Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon v81 — Verified)** and **Snapdragon 8 Elite (`SM8750`, Hexagon v79 — Beta / Community-Tested)** on **16 GB Android 16 flagships** (tested on **Redmagic 11 Pro**, stock clocks, unrooted).

### Harmony 3-Pillar Open-Source Ecosystem
- **Android 16 App (`Harmony: Chat with Qwen4`):** [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) (Play Store & sideload APK, 1-click ~21 GB onboarding, Hermes localhost OpenAI API)
- **Bare-Metal Hexagon Engine:** [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81) (Hexagon `v81`/`v79` HVX + Deep-HMX ASM, ARM64 C11/NEON runtime & quantization tools)
- **Self-Contained Weights & Recipes (This Repo):** [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81)

> **Single Source of Truth for `Harmony: Chat with Qwen4`:** The Android app downloads exclusively from [`https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/resolve/main/manifest.json`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/resolve/main/manifest.json) (plus strictly allowlisted official GitHub release mirrors verifying the exact same SHA-256) with resumable transfer, streaming SHA-256 verification, and open-time `O_DIRECT` FUSE integrity guards. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full Apache-2.0 licensing and upstream attributions.

*(Preview template in `docs/hf_release/README.md` — `tools/build_hf_release_bundle.py` auto-populates exact byte sizes, SHA-256 prefixes, KLD metrics, and live Redmagic 11 Pro numbers when staging the final upload bundle.)*

---

## Hardware-Specific Architecture Summary

- **100% RAM-Resident Zero-LUT `FITQ v1.0.4` Trunk (`V4_fitq_10g_base.q4rm`):** Mixed per-expert `FTQ1` (`HVX_FITQ32`) locked to **`rot_in = 512`, `rot_out = 128`** for zero-`vgather` Hexagon v81 HVX ALU decode (`>320 GB/s` ALU ceiling vs `16.6–22.7 GB/s` for IQ codebook `vgather`), refined via `AlphaCentauri` post-quant KL micro-distillation (`radbrad86/fitq@c913cf2e22` — exporting all 900 distilled dense/control/`lm_head` tensors), `W6_G64 TILE32` `lm_head` (`378.91 MiB`, `FWHT-64`, `fwht_seed=0x5134524D`), lossless 12-bit `HVX_P12_BF16` (`LLM-Fold12`, `0-ULP`, `ΔKL = 0.000000`) dense repacking, and `LookAtMyQuant v4` dense precision pins.
- **Default Zero-RAM `ENGRAM_PAGE4K_Q4` (`engram_page4k_q4.q4e2`, `Q4E2`, `10.57 GB`):** Recommended default cutting total phone download to **`~21 GB`**! Packed at exact **`62` rows × `64 B` 16-level Lloyd-Max nibbles + `62 × 2 B` FP16 L2 norm-restored scales (`arXiv:2610.21810`) + `4 B` CRC32 = `4,096 B` UFS 4.1 `O_DIRECT` super-page** (`0%` page straddling, bare-metal AArch64 NEON `tbl` `0-ULP` decode, **`906,876` cached rows in `64 MiB` RAM = `1.87×` denser** than `I8`).
- **Optional Max-Fidelity `ENGRAM_PAGE4K_I8` (`engram_page4k_i8.q4e2`, `Q4E2`, `21.14 GB`):** Optional 8-bit tier (`31` rows/4 KiB super-page, `0%` straddle, `0.647%` rel L2 / `0.999979` cosine on real Qwen4 Engram rows).
- **Drop-In `OceanZ DFlash2` Speculative Drafter (`dflash2_oceanz_hvx_w4q8.q4d`):** 5-layer parallel block-diffusion drafter (`OceanZ/Qwen4-35B-A3B-DFlash2`, HVX `W4/Q8`, `~263 MiB`, flat `10.1 MiB` KV ring up to 1M context).
- **27-Layer Native Vision & Video Encoder (`qwen4_vision_q8.q4v`):** `Q8_0` ViT (`~451 MB`, `0 MB` RAM when unused) running on Hexagon Deep-HMX / Oryon `i8mm`.
- **Zero-Dependency Binary Tokenizer (`tokenizer.q4t`):** Full `248,320`-vocab BPE with exact `Qwen4` chat, reasoning-effort, image/video, and native XML tool-calling templates.

### Verified Live `SM8850` Silicon Roofline (Redmagic 11 Pro, Stock Clocks, Android 16)

| Subsystem / Kernel (Live Hexagon v81 + Oryon Gen 3) | Measured Throughput | Why It Matters |
| :--- | ---: | :--- |
| Hardware `uDMA srcbypass=1` (LPDDR5X → 8 MiB VTCM) | **`75.36 GB/s`** | `0%` HVX ALU cycles; byte-exact (`512/512`) |
| Deep-HMX FP16 `:deep` (`K=2048` chained) | **`26.89–26.97 TFLOPS`** | `0/2048` mismatches; drives prefill & batch verify |
| Zero-LUT HVX Planar (`W3`/`W4` → `i8`) vs IQ `vgather` | **`163–320 GB/s`** vs `16.6–22.7 GB/s` | Zero-LUT formats hide decode behind `uDMA` |
| UFS 4.1 `O_DIRECT` (4 KiB rand QD16 / 1.18 MiB QD8) | **`528.9 MB/s`** / **`3,551.4 MB/s`** | 16 `Q4E2` Engram rows in `~0.12 ms` (`0 MB` `dma_buf`) |

---

## Release Artifacts (`manifest.json` & `SHA256SUMS.txt`)

Populated automatically by `tools/build_hf_release_bundle.py` with exact streaming SHA-256 digests, byte sizes, and optional allowlisted `mirrors[]` matching `ModelCatalog.kt` 1:1:

| File | Role | Target Size | Tier | Description |
| :--- | :---: | ---: | :---: | :--- |
| `V4_fitq_10g_base.q4rm` | `trunk` | `~10.90 GB (10.15 GiB)` | **Required** | 100%-RAM Hexagon NPU `FITQ v1.0.4` + `AlphaCentauri` trunk |
| `tokenizer.q4t` | `tokenizer` | `~10.4 MiB` | **Required** | 248,320-token BPE binary tokenizer with chat, reasoning & tool templates |
| `engram_page4k_q4.q4e2` | `engram` | `10.57 GB (9.85 GiB)` | **Required** (Default) | Compact 0-RAM UFS 4.1 `O_DIRECT` Q4 Lloyd Engram (`62` rows/4K, `1.87×` LRU) |
| `dflash2_oceanz_hvx_w4q8.q4d` | `dflash2` | `~263.0 MiB` | Recommended | 5L `OceanZ DFlash2` parallel speculative drafter (`HVX W4/Q8`) |
| `qwen4_vision_q8.q4v` | `vision` | `~451.0 MiB` | Recommended | 27L `Q8_0` Vision Transformer for image & 4-frame video understanding |
| `engram_page4k_i8.q4e2` | `engram` | `21.14 GB (19.69 GiB)` | Optional (Max-Fidelity) | Optional 8-bit 0-RAM UFS 4.1 `O_DIRECT` INT8 Engram (`31` rows/4K) |

---

## 1-Click Quickstart

### 1. `Harmony: Chat with Qwen4` (Android 16 APK — Recommended)
1. Install **`Harmony: Chat with Qwen4`** (`com.harmony.qwen4`) from [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android).
2. Open the **Models** tab — the app fetches [`manifest.json`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/resolve/main/manifest.json) and downloads the ~21 GB default bundle (`V4_fitq_10g_base.q4rm` + `tokenizer.q4t` + `engram_page4k_q4.q4e2` + `dflash2` + `vision`, or optional `21.14 GB` INT8 Engram) into native F2FS storage (`noBackupFilesDir/models/`, zero FUSE `O_DIRECT` hazards).
3. Tap **Start Engine** to launch the native Hexagon engine on **`http://127.0.0.1:8080/v1`**.

### 2. Hermes APK / Any Local OpenAI-Compatible Client
Point **Hermes** (or any on-device OpenAI client) at **`http://127.0.0.1:8080/v1`** (`GET /v1/health`, model `qwen4-35b-a3b-harmony`) while **Harmony**'s background `:engine` service is running.

### 3. Termux / CLI (Native F2FS `$HOME/harmony/models` via [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81))
```bash
mkdir -p "$HOME/harmony/models" && cd "$HOME/harmony/models"
BASE="https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/resolve/main/"
curl -L -C - -O "${BASE}V4_fitq_10g_base.q4rm"
curl -L -C - -O "${BASE}tokenizer.q4t"
curl -L -C - -O "${BASE}engram_page4k_q4.q4e2"  # default 10.57 GB Q4 Engram
curl -L -C - -O "${BASE}dflash2_oceanz_hvx_w4q8.q4d"
curl -L -C - -O "${BASE}qwen4_vision_q8.q4v"
# Optional max-fidelity 21.14 GB INT8 Engram instead of Q4:
# curl -L -C - -O "${BASE}engram_page4k_i8.q4e2"
bash scripts/termux_launch.sh
```

---

## Reproducibility & Attributions

Complete quantization scripts (`Morrowmake/fitq v1.0.4 @ 5c79229ec6`, `AlphaCentauri @ c913cf2e22`, `export_ac_dense_sidecars.py`, `eval_engram_q4_ceiling.py`, `pack_p12_q4rm.py`, `pack_engram_page4k_q4.py`, `pack_engram_page4k_i8.py`), C11 wire-format reference headers (`fitq_ref.h`, `engram_page4k_ref.h`), evaluation JSONs, and exact commands are bundled under `recipe/` (see `recipe/REPRODUCE.md` and `docs/hf_release/RELEASE_RUNBOOK.md`).

Distributed under the **Apache License 2.0** (`LICENSE`, `NOTICE`).
