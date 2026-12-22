<!-- SPDX-License-Identifier: Apache-2.0 -->
# HANDOFF.md — Live `v3.0.0` Checkpoint & Open Priorities

> **Last updated:** `2026-12-22` (Engine **`v3.0.0`** Final Certified + 4-Repo Cross-Verification Audit)
> **4-Repo Cross-Connected Ecosystem:**
> - **1. Engine *(this repo)*:** [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81) (**`v3.0.0`** — `5` DSP ELFs + `5` Play JNI `.so`s + `5` CLIs + `CBMC 6.6.0` `10/10`)
> - **2. Android 16 App:** [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) (**`v3.0.0`** — *Harmony: Offline Private AI*, `533/533` Play + `539/539` Sideload, `PLAY_PERMS=11`, `FORBIDDEN_PERMS_COUNT=0`)
> - **3. Universal MCP Companion:** [`midhatn/harmony_mcp`](https://github.com/midhatn/harmony_mcp) (**`v1.1.0`** LIVE — pure-Go `CGO_ENABLED=0`, `5/5` OS/arch, `72/72` Windows / `43` Linux `-race` PASS)
> - **4. Model Hub:** [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81) (**PUBLIC LIVE — `v3.0.0`**, SHA-256 `manifest.json` & `SHA256SUMS`)
>
> **Canonical docs:** [`README.md`](README.md) · [`REPRODUCE.md`](REPRODUCE.md) · [`TRUST.md`](TRUST.md) · [`AGENTS.md`](AGENTS.md) · [`ROADMAP.md`](ROADMAP.md) · [`docs/SCORECARD.md`](docs/SCORECARD.md) · [`docs/benchmarks/numbers.json`](docs/benchmarks/numbers.json) · [`BUGS_AND_SILICON_ERRATA.md`](BUGS_AND_SILICON_ERRATA.md) · [`docs/NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md)

---

## 1. Current Verified `v3.0.0` Release Baseline

All live silicon receipts below were measured on an unrooted 16 GB Android 16 `SM8850` device (Hexagon `v81`, stock `2,112 MHz`, `0` scalar / `0` `tile32` fallbacks). Hexagon `v79` (`SM8750`) and `v85` (`SM8950`/`SM8975`, `12 MiB` VTCM) skeletons are compiled, `check_asm`-audited (`0/0/0/0/0` hazards, `0 DT_NEEDED`), and `hexagon-sim`-verified (Beta).

### Certified `v3.0.0` Binary Manifest
- **5 Hexagon DSP Skeletons (`0 DT_NEEDED`, `0/0/0/0/0` hazards, `allocframe <= 4096 B`):**
  - `dsp/build/libq4_dsp_skel.so` (`v81`, `1,814,688 B`, `813523f3...` — live `SM8850`-verified)
  - `dsp/build/libq4_dsp_skel_v79.so` (`v79`, `1,798,336 B`, `6826d34c...` — Beta, sim-verified)
  - `dsp/build/libq4_dsp_skel_v85.so` (`v85`, `1,814,848 B`, `f31675cd...` — Gen 6 Beta, sim-verified)
  - `dsp_img/build/libq4_img_skel.so` (`v81`, `654,072 B`, `09c64927...` — live `SM8850`-verified)
  - `dsp_img/build/libq4_img_skel_v79.so` (`v79`, `649,944 B`, `84e6f6af...` — Beta, sim-verified)
- **5 Play-Compliant `16 KB` `PT_LOAD` ARM64 JNI Libraries (`0` vendor `DT_NEEDED`, `0` `RUNPATH`):**
  - `src/build/libharmony_engine.so` (`2,653,008 B`, `0c4a3f07...`, `11` `Java_*` / `13` exports) + CLI `q4-npu` (`2,692,032 B`, `6e6e413f...`)
  - `src_img/build/libharmony_image_engine.so` (`370,208 B`, `fb10f872...`, `5` `Java_*` / `7` exports)
  - `src_ocr/build/libharmony_ocr_engine.so` (`301,992 B`, `bee0f3e7...`, `7` `Java_*` / `9` exports)
  - `src_audio/build/libharmony_audio_engine.so` (`210,288 B`, `498818a6...`, `11` `Java_*` exports)
  - `src_reflex/build/libharmony_reflex_engine.so` (`89,512 B`, `c371b947...`, `17` `Java_*` / `19` exports)

### Certified `v3.0.0` Headline Receipts (`docs/SCORECARD.md` §4F & `docs/benchmarks/numbers.json` `84/84`)
- **Pillar 1 (LLM `V6-B AC` + Wave `1K/150` + `EG-B3..B11`):** `P=2000` `673.2 tok/s` NPU zero-miss (`384.8 tok/s` wall under 60% spill); HVX QSA + lazy `EG-B9` `W=128` FP16 rolling KV tail (`-11.78%` KLD): Code `36.0` zm / `24.3` wall, Coupled `T=0.7` `24.9` zm / `18.4` wall, `M=1` solo `20.7` zm / `15.3` wall, Arabic `12.0` zm / `8.6` wall; `EG-B10` dual-anchor prefix resume `5.00x` faster TTFT (`31.74 -> 6.35 s`); `EG-B5` `DFly2` `Shisuiki v2` primary (`0 B` drafter KV, `M=64`): `AL=4.27`, `20.9` w / `31.3` zm tok/s (`+49.3%` w / `+51.2%` zm vs `--spec off`, `27.1 ms/step`), secondary experimental `Aktor QSA-5L` (`AL=1.28`, `5.6` w / `7.3` zm).
- **Pillar 2 (Full-Duplex EN/AR Voice):** `Cohere Transcribe 2.0 Nano` (`11.2x` RT EN / `10.4x` RT AR) + `2B` Pro Pack (`3.15x` RT EN / `5.47x` RT AR) + `Audar-TTS-V1-Flash + NeuCodec Q8_0` (`45.26 dB`, warm `RTF 0.853–0.932`, `<= 20 ms` `nativeTtsAbort` barge-in, `0 MB` idle RAM).
- **Pillar 3 (Image Studio & Vision):** `Ming-Image-0.2-Design` (`42.17 s` `512×512`) + `Layer` (`5.752 GiB`) + Stage-1 `Qwen2_5_ViT` + optional `FLUX.2-klein-4B` (`13.04 s`); `Q4V1` 27L Vision (`421 ms` single-tile).
- **Pillar 4 (Waraqa Arabic OCR & Searchable PDF 1.4):** `waraqa_v1_q8.q4ocr` (`216 ms`, `0.00%` CER, `< 30 MB` RAM), `Turath H=96` (`67.8 ms` 2L CPU / `494 ms` 30L HMX), pure-C11 searchable stacked-diacritic Arabic PDF (`81.07 ms` 2L / `324.20 ms` 30L).
- **Pillar 5 (Tier-0 Reflex & `EG-B12` Formal Verification):** `Qwen3.5-0.8B` Reflex (`42.06 tok/s` decode `6T` / `49.90 tok/s` prefill `4T`, `0%` NPU); `CBMC 6.6.0` **`10/10` harnesses `VERIFICATION SUCCESSFUL`** (`18,284` checked properties, `0` failed), **`3,524,285` Clang `21.1.8` sanitizer assertions (`0` failed)**, `62/62` C11 TUs clean, `2,115` C11 unit tests + `12,000` fuzz inputs `0` ASan/LSan/UBSan.

---

## 2. Active Post-`v3.0.0` Priorities & Explicit Scope Policy

1. **4-Repo Release Sync & Keyless OIDC Attestation Hygiene:** Ensure all certified `v3.0.0` binaries + `SHA256SUMS.txt` are attached to GitHub Release `v3.0.0`, `release-attest.yml` & `ci-verify.yml` pass 100% green across all 3 GitHub repos, and `python3 -B tests/verify_cross_repo_truth.py --live` passes with `0` failures.
2. **Held / Post-`v3.0.0` Scope (per [`ROADMAP.md`](ROADMAP.md) §4):**
   - **Harmony `V7` Quantization:** Held until upstream `FITQ 2.0` releases.
   - **Snapdragon 8 Gen 6 (`v85`) Silicon Micro-Tuning & `~15B` Companion:** Deferred until physical Gen 6 hardware is available (compiled & sim-verified `v85` skeleton already ships in `v3.0.0`).
   - **On-Device Phone Video Generation:** Deferred until a commercial-safe 12 GB-feasible model meets quality/latency bars.
   - **Overclocking / Thermal-Ceiling Sweeps:** Explicitly excluded from all stock-clock (`2,112 MHz`) leaderboard claims.
