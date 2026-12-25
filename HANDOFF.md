<!-- SPDX-License-Identifier: Apache-2.0 -->
# HANDOFF.md — Live `v3.0.1` Checkpoint & Active `v3.0.2` Priorities

> **Last updated:** `2026-12-25` (Engine **`v3.0.1`** `9c08938` Certified + 4-Repo Cross-Verification Audit)
> **4-Repo Cross-Connected Ecosystem:**
> - **1. Engine *(this repo)*:** [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81) (**`v3.0.1`** `9c08938` — `5` DSP ELFs + `5` Play JNI `.so`s + `5` CLIs `15/15` SLSA attested + `CBMC 6.6.0` `10/10` + Clang `21.1.8` `82/82` TUs `0` HIGH)
> - **2. Android 16 App:** [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) (**`v3.0.1`** `versionCode = 17` — *Harmony: Offline Private AI*, `617/617` Play + `623/623` Sideload, `PLAY_PERMS=11`, `FORBIDDEN_PERMS_COUNT=0`, `23.36 GiB` Day-1 Core Suite)
> - **3. Universal MCP Companion:** [`midhatn/harmony_mcp`](https://github.com/midhatn/harmony_mcp) (**`v1.2.0`** LIVE — pure-Go `CGO_ENABLED=0`, `5/5` OS/arch SLSA attested, `0` races)
> - **4. Model Hub:** [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81) (**PUBLIC LIVE — `v3.0.0` packs**, SHA-256 `manifest.json` & `SHA256SUMS`, `36/36` Kotlin catalog pins verified)
>
> **Canonical docs:** [`README.md`](README.md) · [`REPRODUCE.md`](REPRODUCE.md) · [`TRUST.md`](TRUST.md) · [`AGENTS.md`](AGENTS.md) · [`ROADMAP.md`](ROADMAP.md) · [`docs/SCORECARD.md`](docs/SCORECARD.md) · [`docs/benchmarks/numbers.json`](docs/benchmarks/numbers.json) · [`BUGS_AND_SILICON_ERRATA.md`](BUGS_AND_SILICON_ERRATA.md) · [`docs/NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md)

---

## 1. Current Verified `v3.0.1` Release Baseline (`9c08938`)

All live silicon receipts below were measured on an unrooted 16 GB Android 16 `SM8850` device (Hexagon `v81`, stock `2,112 MHz`, `0` scalar / `0` `tile32` fallbacks). Hexagon `v79` (`SM8750`) and `v85` (`SM8950`/`SM8975`, `12 MiB` VTCM) skeletons are compiled, `check_asm`-audited (`0/0/0/0/0` hazards, `0 DT_NEEDED`), and `hexagon-sim`-verified (Beta).

### Certified `v3.0.1` Binary Manifest (`15/15` Compiled ELFs SLSA Attested + Pinned `waraqa_v1_q8.q4ocr`)
- **5 Hexagon DSP Skeletons (`0 DT_NEEDED`, `0/0/0/0/0` hazards, `allocframe <= 4096 B`):**
  - `dsp/build/libq4_dsp_skel.so` (`v81`, `1,818,848 B`, `61476417...` — live `SM8850`-verified)
  - `dsp/build/libq4_dsp_skel_v79.so` (`v79`, `1,802,496 B`, `3f369da3...` — Beta, sim-verified)
  - `dsp/build/libq4_dsp_skel_v85.so` (`v85`, `1,819,040 B`, `7c9c1a59...` — Gen 6 Beta, sim-verified)
  - `dsp_img/build/libq4_img_skel.so` (`v81`, `700,056 B`, `4cfb594a...` — live `SM8850`-verified)
  - `dsp_img/build/libq4_img_skel_v79.so` (`v79`, `695,896 B`, `2dad024b...` — Beta, sim-verified)
- **5 Play-Compliant `16 KB` `PT_LOAD` ARM64 JNI Libraries (`-fstack-protector-strong`, `-D_FORTIFY_SOURCE=2`, `0` vendor `DT_NEEDED`, `0` `RUNPATH`) & 5 Standalone CLIs:**
  - `src/build/libharmony_engine.so` (`2,709,600 B`, `7907f642...`, `11` `Java_*` / `13` exports) + CLI `q4-npu` (`2,728,584 B`, `c7a48815...`)
  - `src_img/build/libharmony_image_engine.so` (`392,240 B`, `694afba9...`, `5` `Java_*` / `7` exports) + CLI `q4-img` (`400,344 B`, `4255cbb4...`)
  - `src_ocr/build/libharmony_ocr_engine.so` (`314,896 B`, `fc5fca55...`, `7` `Java_*` / `9` exports) + CLI `q4-ocr` (`313,672 B`, `4a3aa03d...`)
  - `src_audio/build/libharmony_audio_engine.so` (`232,496 B`, `1474fbc5...`, `11` `Java_*` exports) + CLI `q4-audio` (`225,816 B`, `e665ccd7...`)
  - `src_reflex/build/libharmony_reflex_engine.so` (`108,360 B`, `2672599c...`, `17` `Java_*` / `19` exports) + CLI `q4-reflex` (`101,296 B`, `7df603cc...`)
  - Bundled OCR weight pack `waraqa_v1_q8.q4ocr` (`13,498,272 B`, `764b34cf...`, SHA-256 verified per `#141`)

### Certified `v3.0.0` / `v3.0.1` Headline Receipts (`docs/SCORECARD.md` §4F–§4H & `docs/benchmarks/numbers.json` `114/114`)
- **Pillar 1 (LLM `V6-B AC` + Wave `1K/150` + `EG-B3..B11`):** `P=2000` `673.2 tok/s` NPU zero-miss (`384.8 tok/s` wall under 60% spill); HVX QSA + lazy `EG-B9` `W=128` FP16 rolling KV tail (`-11.78%` KLD): Code `36.0` zm / `24.3` wall, Coupled `T=0.7` `24.9` zm / `18.4` wall, `M=1` solo `20.7` zm / `15.3` wall, Arabic `12.0` zm / `8.6` wall; `EG-B10` dual-anchor prefix resume `5.00x` faster TTFT (`31.74 -> 6.35 s`); `EG-B5` `DFly2` `Shisuiki v2` primary (`0 B` drafter KV, `M=64`): `AL=4.27`, `20.9` w / `31.3` zm tok/s (`+49.3%` w / `+51.2%` zm vs `--spec off`, `27.1 ms/step`), secondary experimental `Aktor QSA-5L` (`AL=1.28`, `5.6` w / `7.3` zm).
- **Pillar 2 (Full-Duplex EN/AR Voice):** `Cohere Transcribe 2.0 Nano` (`11.2x` RT EN / `10.4x` RT AR) + `2B` Pro Pack (`3.15x` RT EN / `5.47x` RT AR) + `Audar-TTS-V1-Flash + NeuCodec Q8_0` (`45.26 dB`, warm `RTF 0.853–0.932`, `<= 20 ms` `nativeTtsAbort` barge-in, `0 MB` idle RAM).
- **Pillar 3 (Image Studio & Vision):** `Ming-Image-0.2-Design` (`42.17 s` `512×512`) + `Layer` (`5.752 GiB`) + Stage-1 `Qwen2_5_ViT` + optional `FLUX.2-klein-4B` (`13.04 s`); `Q4V1` 27L Vision (`421 ms` single-tile CPU; NPU HTP A/B parity in §4H).
- **Pillar 4 (Waraqa Arabic OCR & Searchable PDF 1.4):** `waraqa_v1_q8.q4ocr` (`216 ms`, `0.00%` CER, `< 30 MB` RAM), `Turath H=96` (`67.8 ms` 2L CPU / `494 ms` 30L HMX), pure-C11 searchable stacked-diacritic Arabic PDF (`81.07 ms` 2L / `324.20 ms` 30L).
- **Pillar 5 (Tier-0 Reflex & `EG-B12` Formal Verification):** `Qwen3.5-0.8B` Reflex (`42.06 tok/s` decode `6T` / `49.90 tok/s` prefill `4T`, `0%` NPU); `CBMC 6.6.0` **`10/10` harnesses `VERIFICATION SUCCESSFUL`** (`18,284` checked properties, `0` failed), **`3,904,092` Clang `21.1.8` formal contract assertions (`0` failed)**, `7/7` modules / `82/82` C11 TUs (`0` compile errors / `0` HIGH findings), `2,194` C11 unit tests + `14,000` fuzz inputs (`T0..T6`) `0` ASan/LSan/UBSan.

---

## 2. Active `v3.0.2` Priorities & Explicit Scope Policy

1. **4-Repo Release Sync, P0-4 Silicon Parity & Keyless OIDC Attestation Hygiene:** All `15/15` certified `v3.0.1` compiled ELFs + pinned `waraqa_v1_q8.q4ocr` + `SHA256SUMS.txt` are live and SLSA-attested on GitHub Release `v3.0.1`, and `python3 -B tests/verify_cross_repo_truth.py --live --check-urls` passes `6/6` (`0` failures). `v3.0.2` tracks deeper formal proofs, expanded fuzz coverage, native Play debug symbols, P0-4 idle `SM8850` speed-parity archival (`docs/SCORECARD.md` §4H), and FITQ 2.0.0 V7 Phase A gating.
2. **Held / Post-`v3.0.1` Scope (per [`ROADMAP.md`](ROADMAP.md) §4):**
   - **Snapdragon 8 Gen 6 (`v85`) Silicon Micro-Tuning & `~15B` Companion:** Deferred until physical Gen 6 hardware is available (compiled & sim-verified `v85` skeleton already ships in `v3.0.1`).
   - **On-Device Phone Video Generation:** Deferred until a commercial-safe 12 GB-feasible model meets quality/latency bars.
   - **Overclocking / Thermal-Ceiling Sweeps:** Explicitly excluded from all stock-clock (`2,112 MHz`) leaderboard claims.
