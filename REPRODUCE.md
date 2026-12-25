<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reproducing Harmony Engine `v3.0.1` End-to-End

This guide provides **complete, zero-ambiguity, copy-paste commands** for any external developer or auditor to rebuild and verify every single artifact in **Harmony Engine `v3.0.1`** (`9c08938`, resolving all `57` audited issues `#83`–`#139`) from scratch:

1. All **5 Hexagon DSP skeletons** (`v81` live-silicon verified, `v79`/`v85` compiled, `check_asm` & `hexagon-sim` verified)
2. All **5 Play-compliant ARM64 JNI `.so` libraries** (`16 KB PT_LOAD`, `-fstack-protector-strong`, `-D_FORTIFY_SOURCE=2`, baseline `armv8-a` + runtime `AT_HWCAP`/`AT_HWCAP2`, `0` vendor `DT_NEEDED`, `0` `RUNPATH`) + **5 standalone ARM64 CLIs**
3. All **verification gates** (`2,194` C11 unit tests, ASan+LSan+UBSan, `14,000`-input fuzzing across `T0..T6`, `CBMC 6.6.0` + Clang `21.1.8` Static Analyzer `82/82` TUs, `hw_quant/` Python suites, benchmark ledger, and 4-repo cross-truth verification)
4. All **`.q4*` weight containers** from official upstream Hugging Face checkpoints via `hw_quant/` and `tools/`
5. All **live Snapdragon `SM8850` silicon benchmarks**, including the **`P0-4` (`v3.0.0` vs `v3.0.1`) idle `A→B→B→A` speed-parity protocol**

> **4-Repo Ecosystem Source of Truth:**
> - **Engine *(this repo)*:** [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81) ([`v3.0.1`](https://github.com/midhatn/harmony-hexagon-v81/releases/tag/v3.0.1), commit `9c08938`, Apache-2.0)
> - **Android Client:** [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) ([`v3.0.1`](https://github.com/midhatn/harmony-android/releases/tag/v3.0.1), `versionCode = 17`, Apache-2.0)
> - **Desktop Companion:** [`midhatn/harmony_mcp`](https://github.com/midhatn/harmony_mcp) ([`v1.2.0`](https://github.com/midhatn/harmony_mcp/releases/tag/v1.2.0), MIT)
> - **Model Hub:** [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81) (`v3.0.0` model packs, Apache-2.0 / MIT / AudarAI Open License v1.0)

---

## 0. Prerequisites & Pinned Toolchains

| Target | Required Toolchain |
| :--- | :--- |
| **Hexagon `v85`/`v81`/`v79` DSP & ARM64 Android API 31 (`minSdk = 31`)** | Docker image `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` (bundles Qualcomm Hexagon SDK `6.7.0.0` / HEXAGON Tools `21.0.04` + Android NDK `r29`) |
| **Native Host C11 Unit Tests, ASan/UBSan & Fuzzing** | Linux `x86_64` or `arm64` with `clang` (`>= 18`, certified on `21.1.8`) or `gcc`, plus `python3` (`>= 3.12`) |
| **Formal Verification (`EG-B12`)** | `cbmc` (`6.6.0`, e.g. `apt-get install -y cbmc`) + `clang` (`--analyze`) |
| **Model Packing & Quantization (`hw_quant/`)** | Python `3.12` + `pip install -r hw_quant/requirements.txt` (CUDA GPU required for full `FITQ` / `V6-B` trunk quantization; CPU sufficient for `Q4E2`, `Q4DY`, `Q4AU`, `Q4OCR`, `Q4RF`, `Q4V1`, `Q4IMG` packing & unit tests) |

```bash
git clone https://github.com/midhatn/harmony-hexagon-v81.git
cd harmony-hexagon-v81
docker pull ghcr.io/snapdragon-toolchain/arm64-android:v0.8
```

---

## 1. Rebuild All 5 Hexagon DSP Skeletons (`v85` / `v81` / `v79`)

Runs inside the pinned Snapdragon toolchain container (works identically on Linux, macOS, and Windows WSL2):

```bash
# LLM bare-metal cDSP skeletons: v81 (live SM8850), v79 (SM8750 Beta), v85 (Gen 6 Beta, 12 MiB VTCM)
docker run --rm -v "$PWD:/work" ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash -c '
  set -euo pipefail
  HEXAGON_ARCH=v81 bash /work/dsp/build_dsp.sh all
  HEXAGON_ARCH=v79 bash /work/dsp/build_dsp.sh all
  HEXAGON_ARCH=v85 bash /work/dsp/build_dsp.sh all
'

# Image Studio bare-metal cDSP skeletons: v81 & v79
docker run --rm -v "$PWD:/work" ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash -c '
  set -euo pipefail
  HEXAGON_ARCH=v81 bash /work/dsp_img/build_img_dsp.sh all
  HEXAGON_ARCH=v79 bash /work/dsp_img/build_img_dsp.sh all
'
```

Expected outputs (all `0 DT_NEEDED`, `0/0/0/0/0` hazards, `allocframe <= 4096 B`):
- `dsp/build/libq4_dsp_skel.so` (`e_flags=0x81`), `dsp/build/libq4_dsp_skel_v79.so` (`0x79`), `dsp/build/libq4_dsp_skel_v85.so` (`0x85`)
- `dsp_img/build/libq4_img_skel.so` (`e_flags=0x81`), `dsp_img/build/libq4_img_skel_v79.so` (`0x79`)

Optional cycle-accurate `hexagon-sim` verification:

```bash
docker run --rm -v "$PWD:/work" ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash -c '
  set -euo pipefail
  HEXAGON_ARCH=v81 bash /work/dsp/build_dsp.sh sim
  HEXAGON_ARCH=v79 bash /work/dsp/build_dsp.sh sim
  HEXAGON_ARCH=v85 bash /work/dsp/build_dsp.sh sim
  HEXAGON_ARCH=v81 bash /work/dsp_img/build_img_dsp.sh sim
  HEXAGON_ARCH=v79 bash /work/dsp_img/build_img_dsp.sh sim
'
```

---

## 2. Rebuild All 5 Play ARM64 JNI Libraries & 5 Standalone ARM64 CLIs

```bash
docker run --rm -v "$PWD:/work" ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash -c '
  set -euo pipefail
  # 1. LLM Brain Engine (libharmony_engine.so + q4-npu)
  bash /work/src/build_host.sh android-jni
  bash /work/src/build_host.sh android

  # 2. Image Studio Engine (libharmony_image_engine.so + q4-img)
  bash /work/src_img/build_img_host.sh android-jni
  bash /work/src_img/build_img_host.sh android

  # 3. Waraqa Arabic OCR Engine (libharmony_ocr_engine.so + q4-ocr)
  bash /work/src_ocr/build_ocr_host.sh android-jni
  bash /work/src_ocr/build_ocr_host.sh android

  # 4. Full-Duplex Bilingual Voice Engine (libharmony_audio_engine.so + q4-audio)
  bash /work/src_audio/build_audio.sh android-jni
  bash /work/src_audio/build_audio.sh android

  # 5. Tier-0 Reflex Engine (libharmony_reflex_engine.so + q4-reflex)
  bash /work/src_reflex/build_reflex_host.sh android-jni
  bash /work/src_reflex/build_reflex_host.sh android
'
```

Expected outputs (all `PT_LOAD p_align == 0x4000`, `0` vendor `DT_NEEDED` and `0` `RUNPATH` on all 5 Play JNI `.so`s):
- `src/build/{libharmony_engine.so,q4-npu}` (`11` `Java_*` / `13` exports)
- `src_img/build/{libharmony_image_engine.so,q4-img}` (`5` `Java_*` / `7` exports)
- `src_ocr/build/{libharmony_ocr_engine.so,q4-ocr}` (`7` `Java_*` / `9` exports)
- `src_audio/build/{libharmony_audio_engine.so,q4-audio}` (`11` `Java_*` / `11` exports)
- `src_reflex/build/{libharmony_reflex_engine.so,q4-reflex}` (`17` `Java_*` / `19` exports)

---

## 3. Run Every Automated Verification Gate

### 3.1 Full `v3.0` Release Certification Gate (DSP ASM, ARM64 ELF, SPIR-V, ASan/UBSan, `12K` Fuzz, `hw_quant`, Hygiene)

```bash
# Self-tests
python3 -B tests/run_v30_release_gate.py --selftest
python3 -B tests/check_asm.py --self-test

# Full v3.0 certification gate (requires built DSP + ARM64 binaries above)
python3 -B tests/run_v30_release_gate.py --fuzz-iters 2000 --run-golden-unit
```

### 3.2 Native Host C11 Unit Suites, ASan+LSan+UBSan & `14,000`-Input Parser Fuzzing

```bash
# All 5 host C11 CPU unit suites + portable DSP golden reference
HOST_CC=clang bash dsp/build_dsp.sh host-ref && ./dsp/build/test_golden_host --unit-only
bash src/build_host.sh cpu && ./src/build/test_host_unit
bash src_img/build_img_host.sh cpu && ./src_img/build/test_img_host_unit
bash src_ocr/build_ocr_host.sh cpu && ./src_ocr/build/test_ocr_unit
bash src_audio/build_audio.sh cpu && ./src_audio/build/test_audio_unit
bash src_reflex/build_reflex_host.sh cpu && ./src_reflex/build/test_reflex_unit

# ASan + LSan + UBSan + 7-target container/HTTP fuzzer (T0..T6 x 2,000 mutations)
bash tests/run_asan_ubsan_gate.sh --suites all --fuzz-iters 2000
```

### 3.3 `EG-B12` Bounded Formal Verification (`CBMC 6.6.0` + Clang Static Analyzer)

```bash
# On Ubuntu/Debian with clang & cbmc installed (apt-get install -y clang cbmc):
bash tests/run_static_analysis_gate.sh --no-docker

# Or via Docker (installs CBMC cleanly if not locally cached):
bash tests/run_static_analysis_gate.sh
```

Expected pass criteria: `10/10` CBMC harnesses `VERIFICATION SUCCESSFUL` (`18,284` properties, `0` failed), `3,904,092` Clang sanitizer assertions (`0` failed), `7/7` modules / `82/82` C11 TUs (`0` compile errors / `0` HIGH findings with `STRICT_HIGH_BUGS=1` and `security.ArrayBound`).

### 3.4 Benchmark Ledger, Repetition Guard & 4-Repo Cryptographic Truth Verification

```bash
# Machine-verified benchmark ledger (validates schema + verbatim doc parity)
python3 -B tests/check_numbers_ledger.py --self-test
python3 -B tests/check_numbers_ledger.py

# EN/AR repetition-loop guard self-test
python3 -B tests/repetition_loop_guard.py --self-test

# 4-Repo cryptographic SHA-256, license, release & live URL parity check (zero local paths needed!)
python3 -B tests/verify_cross_repo_truth.py --self-test
python3 -B tests/verify_cross_repo_truth.py --live --check-urls

# Verify keyless Sigstore OIDC provenance on downloaded GitHub Release binaries
# (all 15 compiled ELF artifacts are SLSA-attested; waraqa_v1_q8.q4ocr is verified against its pinned SHA-256)
sha256sum -c --strict SHA256SUMS.txt
gh attestation verify <downloaded-compiled-elf> --owner midhatn
```

---

## 4. Reproduce Packed `.q4*` Model Weights From Upstream Hugging Face Checkpoints

Install Python packing dependencies:

```bash
python3 -m pip install -r hw_quant/requirements.txt
```

Every weight pack hosted on [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81) is produced directly from official upstream checkpoints (zero double-quantization). See [`recipe/REPRODUCE.md`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/blob/main/recipe/REPRODUCE.md) on the Model Hub for the full 21-row SHA-256 provenance table; summary of canonical entrypoints in this repo:

| Pillar / Artifact | Upstream Source (License) | Canonical Packer / Pipeline in This Repo |
| :--- | :--- | :--- |
| **`Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm`** | `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) + `Morrowmake/fitq` (`Apache-2.0`/`CC-BY-4.0`) | `hw_quant/v6/plan_v6b_width_map.py` -> `hw_quant/v4/colab_v4_v104_driver.py` -> `hw_quant/v6/patch_fitq_ac_ws2_8xv100.py` -> `hw_quant/v4/merge_v4_fitq_q4rm.py` -> `tools/pack_p12_q4rm.py` |
| **`lm_head_2bit_fwht128_v6b.q4sc`** | `Qwen/Qwen4-35B-A3B` / `V6-B` (`Apache-2.0`) | `hw_quant/pack_lmhead_w2_fwht128_sidecar.py` |
| **`swift_attn_overlay_v6b.q4sc`** | `ukisai/Swift-Qwen4-35B-A3B` (`Apache-2.0`) | `tools/pack_swift_attn_overlay.py` |
| **`engram_page4k_{q4,i8}.q4e2`** | `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) | `hw_quant/engram/pack_engram_page4k_q4.py` / `hw_quant/engram/pack_engram_page4k_i8.py` |
| **`dfly2_shisuiki_v2_hc3_w4.q4d` & `dfly2_aktor_qsa_5l_w4.q4d`** | `shisuiki/Qwen4-35B-A3B-DFly2` & `aktor-lab/DFly2-QSA-Qwen4-35B-A3B` (`Apache-2.0`) | `hw_quant/dflash2_v5/pack_dfly2_q4d.py` |
| **`dflash2_harmony_v6b_ac_swift_w4q8.q4d`** | `OceanZ/Qwen4-35B-A3B-DFlash2` / `RadixArk/Qwen4-35B-A3B-Dflash2` (`Apache-2.0`) | `hw_quant/dflash2_v5/dflash2_v6b_align.py` -> `tools/pack_dflash2_v5_gsq.py` |
| **`qwen4_vision_q8.q4v` & `tokenizer.q4t`** | `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) | `tools/pack_vision.py` & `tools/export_tokenizer.py` |
| **`qwen35_0.8b_reflex_v1.q4rf`** | `Qwen/Qwen3.5-0.8B` (`Apache-2.0`) | `hw_quant/reflex/pack_qwen35_q4rf.py` |
| **`cohere_transcribe_2_{nano,2b}_q4q8.q4aud`** | `CohereLabs/cohere-transcribe-2.0-{nano,2.0}` (`Apache-2.0`) | `hw_quant/audio/convert_cohere_asr2_q4aud.py` |
| **`audar_tts_v1_flash_neucodec_q8.q4aud`** | `audarai/Audar-TTS-V1-Flash` (`AudarAI Open License v1.0`) + `neuphonic/neucodec` (`Apache-2.0`) | `hw_quant/audio/convert_audar_tts_q4aud.py` |
| **`silma_tts_v1_vocos_q8.q4aud`** | `silma-ai/silma-tts` (`Apache-2.0`) + `charactr/vocos-mel-24khz` (`MIT`) | `hw_quant/audio/convert_silma_tts_q4aud.py` |
| **`ming_image_02_{dit,layer_dit}_fp8.q4img`, `ming_bailing_*`, `qwen_wan_vae_bf16.q4img`** | `inclusionAI/Ming-Image-0.2-Design{,-Layer}` (`MIT`) + `Qwen/Qwen-Image` (`Apache-2.0`) | `hw_quant/image/pack_image_q4img.py` |
| **`waraqa_v1_q8.q4ocr` & `waraqa_turath_h96_q8.q4ocr`** | `ieasybooks/waraqa` & `Manny8777/waraqa-turath-h96` (`Apache-2.0`) | `hw_quant/ocr/pack_waraqa_q4ocr.py` |

Validate any packed `.q4rm` / `.q4e2` / `.q4d` / `.q4v` / `.q4t` container structurally:

```bash
python3 -B tests/q4_format_verifier.py <path-to-container>
```

---

## 5. Reproduce Live Snapdragon `SM8850` Silicon Benchmarks

Push the built binaries (`src/build/q4-npu`, `dsp/build/libq4_dsp_skel.so`, and optionally `q4-img` + `libq4_img_skel.so`, `q4-ocr`, `q4-audio`, `q4-reflex`) plus downloaded model packs onto internal F2FS storage (`/data/local/tmp/q4/` via ADB or `$HOME/harmony/` via Termux — never `/sdcard` FUSE for `O_DIRECT`):

```bash
export ADSP_LIBRARY_PATH="/data/local/tmp/q4;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp"
export LD_LIBRARY_PATH="/vendor/lib64:/data/local/tmp/q4"

# 1. Wave 1K/150 P=2000 Prefill (V6-B AC, K_super=2048, Vulkan v2-int8, --spec off)
./q4-npu \
  --model Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm \
  --lm-head-w2 lm_head_2bit_fwht128_v6b.q4sc \
  --engram engram_page4k_q4.q4e2 \
  --tokenizer tokenizer.q4t \
  --tier2-mode dma40 \
  --prefill-mode two-pass --k-super 2048 \
  --kv-fmt auto --spec off \
  --bench --bench-prefill 2000 --bench-decode 0

# 2. EG-B5 DFly2 Zero-KV QSA Speculative Decode (Shisuiki v2 HC3-4L primary, M=64)
./q4-npu \
  --model Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm \
  --lm-head-w2 lm_head_2bit_fwht128_v6b.q4sc \
  --engram engram_page4k_q4.q4e2 \
  --dfly2 dfly2_shisuiki_v2_hc3_w4.q4d \
  --dfly2-shortlist-m 64 \
  --tokenizer tokenizer.q4t \
  --tier2-mode dma40 --kv-fmt auto --spec dfly2 \
  --think off --greedy --max-tokens 64 \
  --prompt "Write a lock-free single-producer single-consumer ring buffer in C11."

# 3. Voice ASR (Cohere 2.0 Nano / 2B) & TTS (Audar Q8_0 + NeuCodec)
./q4-audio --asr cohere_transcribe_2_nano_q4q8.q4aud --wav sample_en.wav --threads 6
./q4-audio --tts audar_tts_v1_flash_neucodec_q8.q4aud --text "Hello from Snapdragon." --out out.wav --threads 6

# 4. Waraqa Arabic OCR & Pure-C11 Searchable PDF 1.4
./q4-ocr --model waraqa_v1_q8.q4ocr --image page_ar.png --pdf-out out_searchable.pdf

# 5. Tier-0 Reflex (Qwen3.5-0.8B on ARM64 CPU, 0% NPU)
./q4-reflex --model qwen35_0.8b_reflex_v1.q4rf --tokens "1,2,3,4" --max-tokens 64 --threads 6

# 6. Local offline OpenAI-compatible SSE server (http://127.0.0.1:8080)
./q4-npu \
  --model Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm \
  --lm-head-w2 lm_head_2bit_fwht128_v6b.q4sc \
  --engram engram_page4k_q4.q4e2 \
  --dfly2 dfly2_shisuiki_v2_hc3_w4.q4d \
  --tokenizer tokenizer.q4t \
  --tier2-mode dma40 --kv-fmt auto --spec auto \
  --serve --host 127.0.0.1 --port 8080
```

> **Benchmark Hygiene:** Always confirm `0%` competing CPU/GPU/NPU load, stock clocks (`2,112 MHz` Hexagon on `SM8850`), battery temp `< 39 °C`, and full `MemAvailable` reclaim between runs before recording A/B numbers (see [`CONTRIBUTING.md`](CONTRIBUTING.md) §5 and [`docs/SCORECARD.md`](docs/SCORECARD.md)).

### 5.1 Reproducing `P0-4` (`v3.0.0` vs `v3.0.1` / `v3.0.2`) Idle `SM8850` `A→B→B→A` Speed-Parity Verification

To verify that security/hardening releases (`-fstack-protector-strong`, `-D_FORTIFY_SOURCE=2`, baseline `armv8-a` + runtime `AT_HWCAP`/`AT_HWCAP2`, DSP lock/cache hardening) introduce **`<= 2%` speed regression**, stage both releases side-by-side in `/data/local/tmp/ab_v300_v301/{v300,v301}/` on an idle, thermally cool `SM8850` device and execute **mirrored `A (v3.0.0) → B (v3.0.1) → B (v3.0.1) → A (v3.0.0)`** legs with a `>= 15 s` cooldown and full `MemAvailable` reclaim between legs:

```bash
# Run each workload in mirrored A -> B -> B -> A order (set BIN_DIR to v300 or v301 per leg):
export ADSP_LIBRARY_PATH="${BIN_DIR};/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp"
export LD_LIBRARY_PATH="/vendor/lib64:${BIN_DIR}"

# 1. LLM P=2000 Prefill + Matched-RAM Solo Decode (--ram-budget-mb 8500 matches preloaded expert count)
"${BIN_DIR}/q4-npu" \
  --model Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm \
  --lm-head-w2 lm_head_2bit_fwht128_v6b.q4sc \
  --engram engram_page4k_q4.q4e2 \
  --tokenizer tokenizer.q4t \
  --tier2-mode dma40 --ram-budget-mb 8500 --kv-fmt auto --spec off \
  --bench --bench-prefill 2000 --bench-decode 32

# 2. LLM DFlash2 K=8 128t Code Decode (V6-B AC + DFlash2 + W2 LM-head)
"${BIN_DIR}/q4-npu" \
  --model Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm \
  --lm-head-w2 lm_head_2bit_fwht128_v6b.q4sc \
  --engram engram_page4k_q4.q4e2 \
  --dflash2 dflash2_harmony_v6b_ac_swift_w4q8.q4d \
  --tokenizer tokenizer.q4t \
  --tier2-mode dma40 --kv-fmt auto --spec dflash2 --think off --greedy --max-tokens 128 \
  --prompt "Write a lock-free single-producer single-consumer ring buffer in C11."

# 3. Vision ViT NPU HTP (standalone Q4V1 27L ViT on arabic_page.png; 0 MB LLM RAM, no --model needed)
"${BIN_DIR}/q4-npu" \
  --vision qwen4_vision_q8.q4v --image arabic_page.png \
  --vision-backend npu --vision-dump-emb /data/local/tmp/vis_emb.q4ve

# 4. Waraqa Turath H=96 OCR (2-line CPU & 30-line Hexagon HMX DSP)
"${BIN_DIR}/q4-ocr" --model waraqa_turath_h96_q8.q4ocr --image arabic_page.png --threads 4 --runs 3 --json
"${BIN_DIR}/q4-ocr" --model waraqa_turath_h96_q8.q4ocr --image arabic_30lines_page.png \
  --dsp --dsp-lib-dir "${BIN_DIR}" --threads 4 --runs 3 --json

# 5. Tier-0 Reflex (Qwen3.5-0.8B ARM64 CPU, 0% NPU):
#    - Exact CLI parity (v3.0.0=63t vs v3.0.1=13t with default loop-guard):
"${BIN_DIR}/q4-reflex" --model qwen35_0.8b_reflex_v1.q4rf \
  --tokens 1,2,3,4 --max-tokens 64 --temp 0 --seed 42 --threads 4 --json
#    - Matched 63-token decode parity on v3.0.1 (omit both flags on v3.0.0):
#      add `--no-loop-guard --ignore-eos` on v3.0.1 legs.

# 6. Voice ASR (Cohere Nano EN & AR) & TTS (shipped HF Audar Q8_0 EN & AR MSA, 6T CPU, 15-25s cooldown/leg)
#    (Note: P0-4 v3.0.0 vs v3.0.1 regression legs in SCORECARD.md §4H exercised the local opt-in
#    `--llm-qtype q4_0` CLI test pack `audar_tts_v1_flash_neucodec_q4q8.q4aud` per NG-AUDIO-AUDAR-Q4.)
"${BIN_DIR}/q4-audio" --asr cohere_transcribe_2_nano_q4q8.q4aud --wav audar_en_m1.wav --threads 6
"${BIN_DIR}/q4-audio" --asr cohere_transcribe_2_nano_q4q8.q4aud --wav audar_ar_msa_f1.wav --threads 6
"${BIN_DIR}/q4-audio" --tts audar_tts_v1_flash_neucodec_q8.q4aud --lang "en;voice=demo_male_1" \
  --text "Hello from Snapdragon." --out /data/local/tmp/tts_en.wav --threads 6
"${BIN_DIR}/q4-audio" --tts audar_tts_v1_flash_neucodec_q8.q4aud --lang "ar;voice=demo_female_1" \
  --text "مرحبا بكم في اختبار الصوت العربي." --out /data/local/tmp/tts_ar.wav --threads 6
```

Recorded `v3.0.0` vs `v3.0.1` A→B→B→A results are published in [`docs/SCORECARD.md`](docs/SCORECARD.md) §4H and machine-verified in [`docs/benchmarks/numbers.json`](docs/benchmarks/numbers.json).
