<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Engine `v3.0.1` — Verification Boundary & Trust Model

This document defines the explicit trust boundary for **Harmony Engine `v3.0.1`** (`9c08938`): what is **mechanically verified on every build** (including `EG-B12` `CBMC 6.6.0` bounded model checking and Clang `21.1.8` static analysis across `7/7` modules / `82/82` C11 TUs), what is **oracle-tested against golden references and live Snapdragon `SM8850` silicon**, and what is **assumed without formal proof (the Trusted Computing Base)**.

The guiding principle is strict separation of evidence classes:

- **Mechanically verified** means an automated, deterministic checker (formal model checker, static analyzer, ELF/disassembly/SPIR-V auditor, sanitizer/fuzz gate, or cryptographic verifier) inspects artifacts and fails closed on any violation.
- **Oracle-tested** means unit tests, simulator parity runs, and live-silicon evaluations confirm numerical or behavioral agreement on concrete test vectors and workloads. Oracle tests catch regressions and bound error on tested regimes, **not** across all possible adversarial inputs.
- **Assumed (TCB / Axioms)** means external firmware, drivers, operating-system boundaries, compilers, and threat surfaces that Harmony relies on without formal machine-checked proof.

---

## At-a-Glance Trust Matrix (`v3.0.1`)

| Layer / Property | Evidence Class | Automated Enforcer / Suite | Pass Criterion (`v3.0.1`) |
| :--- | :--- | :--- | :--- |
| Hexagon `v79`/`v81`/`v85` ELF, VLIW/HVX/HMX hazard & stack-frame bounds | **Mechanically verified** | [`tests/check_asm.py`](tests/check_asm.py) (`26/26` self-test) via [`tests/run_v30_release_gate.py`](tests/run_v30_release_gate.py) | `0/0/0/0/0` hazards (`inner_hvx_spills`, `hot_allocframe_ge_0xf80`, `xqf32_untyped`, `cur_qf32_lt_v81`, `raw_qf16_5082`), `0` nested calls, `0` banned `.sf` ops, `0` `DT_NEEDED`, `allocframe <= 4096 B`, exact `0x79`/`0x81`/`0x85` (`v81` live `SM8850`-verified; `v79`/`v85` ELF/sim-verified) |
| Hexagon simulator DMA/bounds & VTCM TLB/alignment safety | **Mechanically verified** | `hexagon-sim` (`--mv81` / `--mv79` / `--mv85`) on LLM + Image suites | `dma_oob=0`, `dma_overlap=0`, `oob=0`, `nans=0`, `fails=0`, `0` 4 MiB TLB crossings, 2 KiB alignment |
| ARM64 Host, Image, OCR, Reflex & Audio ELF ABI, `16 KB` alignment & JNI surface | **Mechanically verified** | [`tests/run_v30_release_gate.py`](tests/run_v30_release_gate.py), [`src_ocr/build_ocr_host.sh`](src_ocr/build_ocr_host.sh), [`src_audio/build_audio.sh`](src_audio/build_audio.sh), [`src_reflex/build_reflex_host.sh`](src_reflex/build_reflex_host.sh) | `PT_LOAD p_align == 0x4000`, `-fstack-protector-strong`, `-D_FORTIFY_SOURCE=2`, `0` vendor `DT_NEEDED`, `0` `RPATH`/`RUNPATH`, `0` relocations & `AAPCS64` leaf audit on OCR/Audio ASM, verified JNI tables (`11` `Java_*`/`13` total LLM, `5` `Java_*`/`7` total Image, `7` `Java_*`/`9` total OCR, `17` `Java_*`/`19` total Reflex, `11` `Java_*` Audio) |
| Adreno Vulkan SPIR-V 1.6 bytecode safety (`vk_pb_*` & `vk_qsa_*` shaders) | **Mechanically verified** | Pure-Python SPIR-V auditor in [`tests/run_v30_release_gate.py`](tests/run_v30_release_gate.py) | Guardrails `G1`–`G4` PASS (`0` 8-bit storage caps, `0` banned subgroup ops, `0` `OpPhi`/`OpFunctionCall` in CoopMat, `bad_ops=0`) |
| Bounded formal verification & static analysis (`EG-B12` — expanded in `v3.0.1`) | **Mechanically verified (bounded formal)** | [`tests/formal/cbmc_contracts.c`](tests/formal/cbmc_contracts.c) & [`tests/run_static_analysis_gate.sh`](tests/run_static_analysis_gate.sh) (`CBMC 6.6.0` + Clang `21.1.8`) | **`10/10` CBMC harnesses `VERIFICATION SUCCESSFUL`** (`18,284` checked properties, `0` failed; `8096 KiB` VTCM budget proved unconditionally) + **`3,904,092` Clang sanitizer assertions (`0` failed)** + **`7/7` modules / `82/82` C11 TUs** (`0` compile errors / `0` HIGH findings with `STRICT_HIGH_BUGS=1` + `security.ArrayBound`) |
| Sanitizer & parser fuzz hardening (`V2.1-5` — expanded in `v3.0.1`) | **Mechanically verified (bounded)** | [`tests/run_asan_ubsan_gate.sh`](tests/run_asan_ubsan_gate.sh) (`-fsanitize=address,undefined`, `detect_leaks=1`) + [`tests/fuzz/fuzz_containers_and_http.c`](tests/fuzz/fuzz_containers_and_http.c) | **`0` ASan / `0` LSan / `0` UBSan** across all 5 host C11 suites (`1,799` host, `97` img, `124` ocr, `83` reflex, `91` audio = **`2,194`** total + `9/9` `q4_recv` loopback) & all 7 fuzz targets (`T0..T6` × `2,000` = `14,000` mutated inputs + `libFuzzer` smoke) |
| Model artifact cryptographic integrity & 4-repo provenance | **Mechanically verified** | HW ARMv8-A `SHA-256` (`.q4ocr`), `Q4AU` v1 `sha256[32]` (`.q4aud`), `Q4_IMG_FLAG_HDR_AUTH_SHA256` (`.q4img`), `C2A` `.q4sc` `SHA-256` + `ScaleAudit`, [`tests/verify_cross_repo_truth.py`](tests/verify_cross_repo_truth.py), & keyless Sigstore OIDC ([`.github/workflows/release-attest.yml`](.github/workflows/release-attest.yml)) | Exact 32-byte digest match across Engine `v3.0.1`, Android `v3.0.1`, `harmony_mcp v1.2.0` & HF Model Hub (`15/15` compiled ELFs SLSA-attested; `waraqa_v1_q8.q4ocr` pinned SHA-256 verified); fail-closed rejection on 1-bit tamper, truncation, or non-allowlisted URL |
| On-device privacy & Google Play permission boundary | **Mechanically verified** | Manifest & build hygiene audits ([`docs/PLAY_COMPLIANCE_AND_SECURITY_BOUNDARY.md`](docs/PLAY_COMPLIANCE_AND_SECURITY_BOUNDARY.md)) | `0` telemetry/analytics/cloud inference, loopback-only local server default, **`PLAY_PERMS=11`** (foreground-only opt-in `RECORD_AUDIO` + normal `MODIFY_AUDIO_SETTINGS` for HW AEC, `0` `FOREGROUND_SERVICE_MICROPHONE`), **`FORBIDDEN_PERMS_COUNT=0`** |
| Repository hygiene, ledger & license compliance | **Mechanically verified** | [`tests/run_v30_release_gate.py`](tests/run_v30_release_gate.py), [`tests/check_numbers_ledger.py`](tests/check_numbers_ledger.py) & [`.github/workflows/ci-verify.yml`](.github/workflows/ci-verify.yml) | `TRACKED_BINARIES=0`, `CRLF=0`, `SPDX_MISSING=0`, `HYGIENE_LEAKS=0`, `114/114` `numbers.json` PASS |
| Kernel numerical parity, 5-pillar logic, Android, MCP & live `SM8850` accuracy | **Oracle-tested** | Golden host, sim, C11 units, `hw_quant` suites, Android JVM, Go `-race`, and live `SM8850` evals | `test_golden_host` `total_fails=0`, `test_img_kernels` `113/113`, `2,194` C11 units (`1,799` host, `97` img, `124` OCR `0.00%` CER + PDF 1.4, `83` reflex, `91` audio), `9/9` `test_q4aud_converters`, **`617/617` Play + `623/623` Sideload** Android, `harmony_mcp v1.2.0` (`0` races), live `SM8850` parity (`v3.0.0` + `v3.0.1` P0-4 A→B→B→A) |
| FastRPC/QuRT/cDSP firmware, Android OS/ART/AudioRecord AEC, Adreno drivers, LLVM/NDK | **Assumed (TCB)** | External vendor & OS security boundaries | Trusted without formal proof (known silicon/driver errata mitigated defensively) |

---

## 1. What Is Mechanically Verified on Every Build

Every release candidate runs through [`tests/run_v30_release_gate.py`](tests/run_v30_release_gate.py) and [`tests/run_static_analysis_gate.sh`](tests/run_static_analysis_gate.sh), mounting the repository **strictly read-only** (`/work:ro`) inside the pinned toolchain container (`ghcr.io/snapdragon-toolchain/arm64-android:v0.8`).

### 1.1 Static Hexagon ELF & Assembly Audit (`v79` + `v81` + `v85`)

```bash
python3 -B tests/check_asm.py \
  --strict-needed --strict-qf32-phi --max-frame-bytes 4096 \
  --asm-dir <dsp/asm|dsp_img/asm> <skeleton.so>
```

Audited across all five DSP skeletons — `dsp/build/libq4_dsp_skel.so` (`v81`, live `SM8850`-verified), `dsp/build/libq4_dsp_skel_v79.so` (`v79` Beta), `dsp/build/libq4_dsp_skel_v85.so` (`v85` `12 MiB` VTCM Beta), `dsp_img/build/libq4_img_skel.so` (`v81`, live `SM8850`-verified), and `dsp_img/build/libq4_img_skel_v79.so` (`v79` Beta) — verifying:

- **Exact Triple-Target Architecture Identity:** ELF `e_flags` matches `0x79`, `0x81`, or `0x85` with `0/0/0/0/0` hazard counts across `inner_hvx_spills`, `hot_allocframe_ge_0xf80`, `xqf32_untyped`, `cur_qf32_lt_v81`, and `raw_qf16_5082`.
- **Zero Inner-Loop Stack Spills & Calls:** `0` stack spills and `0` unexpected `call`/`callr` instructions inside hot hardware loops.
- **Bounded Stack Frames & Zero `DT_NEEDED`:** `allocframe <= 4096 B` (`--max-frame-bytes 4096`) and `0` `DT_NEEDED` entries.
- **Compiler & Silicon Errata Guards:** `0` banned IEEE HVX `.sf` arithmetic ops, `0` `qf32` branch-PHI hazards (`--strict-qf32-phi`), `0` Thread-9 HMX callback HVX usage (`hmx_cb_hvx == 0`), `0` hot-loop C `l2fetch` calls (`NG-HW-08`), and `--asm-dir` symbol parity guaranteeing zero silent C fallbacks.

### 1.2 Cycle-Accurate Hexagon Simulator E2E Gates

Executed on `hexagon-sim` (`--mv81` / `--mv79` / `--mv85`) across both LLM (`dsp/build/test_kernels_sim*.elf`, `dsp/build/test_fitq_sim*.elf`) and Image (`dsp_img/build/test_img_kernels_{v81,v79}.elf`, `113/113` PASS) suites:

- **DMA & Buffer Bounds Safety:** `dma_oob=0`, `dma_overlap=0`, canary `oob=0`, `nans=0`, `fails=0`.
- **VTCM Memory-Map & TLB Invariants:** `0` 4 MiB TLB page crossings, `0` overlapping VTCM scratch/ping-pong regions, exact 2 KiB (`2048 B`) HMX croton alignment and 128 B HVX alignment.

### 1.3 Bare-Metal ARM64 Play JNI & CLI ELF Gates

Verified by pure-Python ELF64 inspection in [`tests/run_v30_release_gate.py`](tests/run_v30_release_gate.py) and `-std=c11 -Wall -Wextra -Werror` builds:

- **Android 15/16 `16 KB` Page-Size Alignment & Binary Hardening (API 31 `minSdk = 31`):** All 5 Play JNI `.so` libraries and 5 standalone CLIs target `aarch64-linux-android31-clang` with `-fstack-protector-strong -D_FORTIFY_SOURCE=2 -Wl,-z,max-page-size=16384`, verifying `PT_LOAD p_align == 0x4000` and `__stack_chk_fail` stack canaries.
- **Zero Vendor Dependencies & Zero `RPATH`/`RUNPATH`:** All 5 Play JNI libraries and `q4-img`/`q4-ocr`/`q4-reflex`/`q4-audio` allowlist only public Android NDK libraries (`libc.so`, `libm.so`, `libdl.so`, `liblog.so`, `libandroid.so`) with `0` `RPATH`/`RUNPATH`. Standalone CLI `q4-npu` additionally allowlists `libcdsprpc.so` (`RUNPATH=/vendor/lib64`).
- **Bare-Metal ARM64 OCR, Audio & Reflex Assembly Audits:** `0` relocations and strict `AAPCS64` register discipline with runtime `HWCAP2_I8MM` / `HWCAP_ASIMDDP` dispatch.
- **Verified `v3.0.1` Play JNI Export Surfaces (`LEGACY_JNI_SIG_DIFF == 0`):**
  - **LLM (`libharmony_engine.so`, `2,709,600 B`):** `11` `Java_*` (`HarmonyNative_native*`) + `JNI_OnLoad`/`JNI_OnUnload` = **`13` exported symbols**.
  - **Image (`libharmony_image_engine.so`, `392,240 B`):** `5` `Java_*` (`nativeImageOpen`, `nativeImageGenerate`, `nativeImageGenerateLayered`, `nativeImageCancel`, `nativeImageClose`) + `JNI_OnLoad`/`JNI_OnUnload` = **`7` exported symbols**.
  - **OCR (`libharmony_ocr_engine.so`, `314,896 B`):** `7` `Java_*` (`nativeInit`, `nativeInitEx`, `nativeRecognizePageRgba`, `nativeRecognizeLineRgba`, `nativeSetUthmaniNormalize`, `nativeExportSearchablePdf`, `nativeDestroy`) + `JNI_OnLoad`/`JNI_OnUnload` = **`9` exported symbols**.
  - **Tier-0 Reflex (`libharmony_reflex_engine.so`, `108,360 B`):** `17` `Java_*` (`ReflexNativeBridge_native*`) + `JNI_OnLoad`/`JNI_OnUnload` = **`19` exported symbols**.
  - **Full-Duplex Voice (`libharmony_audio_engine.so`, `232,496 B`):** **`11` `Java_*` exported symbols** (`nativeOpen`, `nativeClose`, `nativeTranscribeWav`, `nativeSynthesizeToWav`, `nativeGetCapabilities`, `nativeVadStep`, `nativeVadReset`, `nativeTranscribePcm16`, `nativeSynthesizePcm16`, `nativeSynthesizePcm16Streaming`, `nativeTtsAbort`).
- **Adreno Vulkan SPIR-V 1.6 Static Guardrails (`G1`–`G4`):** Pure-Python SPIR-V binary parser enforces `0` 8-bit storage caps (`G1`), `0` banned subgroup reductions (`G2`), and `OpCooperativeMatrixMulAddKHR >= 1`, `OpPhi == 0`, `OpFunctionCall == 0` (`G4`) across all `47` `vk_pb_*` modules and `4` `vk_qsa_*` shaders (`bad_ops=0`).

### 1.4 `EG-B12` Bounded Formal Verification & Static Analysis (`v3.0.1`)

Executed via [`tests/run_static_analysis_gate.sh`](tests/run_static_analysis_gate.sh) against [`tests/formal/cbmc_contracts.c`](tests/formal/cbmc_contracts.c) and all 7 C11 engine modules (`host`, `img`, `ocr`, `reflex`, `audio`, `tools`, `dsp`):

1. **Stage 1 — Compiled Formal Contracts (`Clang 21.1.8` `-Wall -Wextra -Werror -fsanitize=address,undefined,signed-integer-overflow,bounds`):** **`3,904,092` assertions passed, `0` failed, `0` warnings**.
2. **Stage 2 — `CBMC 6.6.0` Bounded Model Checking (`10/10` Harnesses `VERIFICATION SUCCESSFUL`):** **`18,284` properties checked, `0` failed** across 5 formal contract domains (`Q4RM`/`Q4SC`/`Q4D`/`Q4PC`, `Q4IM` headers/FP8/Ming layers, `Q4AU` headers/ISTFT/Hann crossfade, uDMA 1D/2D scatter-gather + cache flush + pacing, and VTCM `4`/`8`/`12 MiB` layout proving the `8096 KiB` budget unconditionally with `0/1834` failed).
3. **Stage 3 — Clang `21.1.8` Static Analyzer (`clang --analyze`, `STRICT_HIGH_BUGS=1`, `security.ArrayBound`):** **`7/7` modules / `82/82` C11 TUs** across `src/`, `src_img/`, `src_ocr/`, `src_reflex/`, `src_audio/`, `tools/`, and `dsp/`/`dsp_img/` with **`0` compile errors and `0` HIGH findings**.

### 1.5 Cryptographic Model Integrity, Privacy & Sanitizer/Fuzz Hardening

- **Load-Time Hardware ARMv8-A `SHA-256` on `.q4ocr` & `Q4AU` v1 `sha256[32]` + Backward-Compatible `Q4IM` Header Authentication (`Q4_IMG_FLAG_HDR_AUTH_SHA256`):** Fail-closed rejection on 1-bit tamper or truncation (`hw_quant/audio/test_q4aud_converters.py` `9/9` PASS).
- **`C2A` 2-Bit FWHT-128 `.q4sc` & Multi-GB Container Integrity:** Download-time full `SHA-256` against allowlisted `manifest.json` + load-time C11 `_Static_assert` bounds, `ScaleAudit`, and per-page CRC32 on `.q4state` / `.q4ks` snapshots.
- **100% Local Execution & Play Permission Gate:** `0` telemetry, loopback-only server default (`127.0.0.1`), `PLAY_PERMS = 11` (foreground-only opt-in `RECORD_AUDIO` + normal `MODIFY_AUDIO_SETTINGS` for HW AEC), `FORBIDDEN_PERMS_COUNT = 0` ([`docs/PLAY_COMPLIANCE_AND_SECURITY_BOUNDARY.md`](docs/PLAY_COMPLIANCE_AND_SECURITY_BOUNDARY.md)).
- **`V2.1-5` Dynamic Sanitizer & Parser Fuzz Hardening (`DONE`):** [`tests/run_asan_ubsan_gate.sh`](tests/run_asan_ubsan_gate.sh) executes all 5 host C11 suites (`1,799` host + `97` img + `124` ocr + `83` reflex + `91` audio = **`2,194`** tests) plus [`tests/fuzz/fuzz_containers_and_http.c`](tests/fuzz/fuzz_containers_and_http.c) (`T0..T6` × `2,000` = `14,000` mutated inputs + `libFuzzer` smoke) with **`0` ASan / `0` LSan / `0` UBSan**.
- **Keyless OIDC Provenance:** [`.github/workflows/release-attest.yml`](.github/workflows/release-attest.yml) cross-builds all `15` compiled ELF artifacts from source, verifies `SHA256SUMS.txt` fail-closed (including the pinned SHA-256 of bundled `waraqa_v1_q8.q4ocr` without falsely attesting it as C-compiled per `#141`), and emits keyless Sigstore SLSA attestations (`actions/attest-build-provenance@v2`, `0` secrets) across all 3 code repositories.

---

## 2. What Is Oracle-Tested (Golden & Real-Data Parity)

| Suite / Benchmark | Scope & Oracle | Verified `v3.0.1` Result |
| :--- | :--- | :--- |
| **`test_golden_host --unit-only`** ([`dsp/tests_sim/test_golden_host.c`](dsp/tests_sim/test_golden_host.c)) | Portable C11 reference parity for every `Qwen4-35B-A3B` block: GDN, QSA, 4-stream HC, Engram PLE, MoE, DFlash2, DFly2, MTP | **`55/55` `total_fails=0`** |
| **`test_kernels_sim` & `test_fitq_sim`** | Hand-scheduled `v81`/`v79`/`v85` HVX/HMX ASM vs scalar / `int64` / `FP64` oracles | **`fails=0`, `mism=0`** |
| **`test_img_kernels`** ([`dsp_img/tests_sim/test_img_kernels.c`](dsp_img/tests_sim/test_img_kernels.c)) | Image, Video DiT & HMX OCR `v81`/`v79` kernels | **`113/113` PASS (`v81` & `v79`)**, `oob=0`, `nans=0` |
| **All 5 Host C11 Unit Suites** (`test_host_unit`, `test_img_host_unit`, `test_ocr_unit`, `test_reflex_unit`, `test_audio_unit`) | LLM runtime/DFly2/EG-B8..B11, Ming Design/Layer/ViT + FLUX.2, Waraqa OCR + PDF 1.4, Reflex `0.8B` multi-slot, `Q4AU` v1 Cohere `Nano`/`2B` + Audar `50 Hz` streaming + VAD | **`1,799` host + `97` img + `124` OCR (`0.00%` CER) + `83` reflex + `91` audio = `2,194` PASS** (+ `9/9` `q4_recv` loopback; `0` ASan/`0` LSan/`0` UBSan) |
| **`hw_quant/` Python Unittest Suites** | `audio` (`9/9`), `test_lmhead_w2_packer.py` (`3/3`, `100.0%` greedy/Top-16), `dflash2_v5` (`dfly2`, `astra_1cut`, `v6b_align`), `v6`, `v7`, `image`, `ocr`, `reflex`, `video` | **100% PASS** |
| **Android Companion & MCP Companion Suites** | `midhatn/harmony-android` `v3.0.1` Play + Sideload JVM & manifest gates; `midhatn/harmony_mcp v1.2.0` Go `-race` & `5/5` cross-OS builds | **`617/617` Play + `623/623` Sideload PASS**, `lintVitalPlayRelease` PASS; **`harmony_mcp v1.2.0` `5/5` OS/arch SLSA attested (`0` races)** |
| **Live `SM8850` Silicon Accuracy & Speed** | Physical Snapdragon `SM8850` (`Hexagon v81` + `Adreno 840`, stock `2,112 MHz`): `V6-B AC`, `DFly2` (`Shisuiki v2` primary / `Aktor` experimental), `DFlash2` / `Astra-Tree`, `EG-B9`/`B10`/`B11`, `Cohere Nano`/`2B`, `Audar Q8_0` (`6/6` ear-verified), `Waraqa` PDF 1.4, `Ming-Image`, `v3.0.0` vs `v3.0.1` P0-4 idle A→B→B→A speed parity, `repetition_loop_guard.py` EN+AR | **PASS** (`114/114` entries verified in [`docs/benchmarks/numbers.json`](docs/benchmarks/numbers.json)) |

---

## 3. Explicit Invariant Contracts & Axioms (Trusted Computing Base)

The following external platform components sit outside Harmony's formal verification boundary and are trusted without machine-checked proof:

1. **Qualcomm FastRPC, QuRT RTOS & cDSP Firmware / Drivers:** PD isolation, `libcdsprpc.so`, RPCMEM/DMA-BUF mappings (including 40-bit VA on `v81`), QuRT scheduling, `qurt_hvx_lock`, `qurt_mem_cache_clean`, and hardware uDMA/HVX/HMX instruction semantics.
2. **Android OS, Linux Kernel, Bionic, ART & Audio Subsystem:** Virtual memory isolation, `mmap`/`O_DIRECT`/DMA-BUF paths, F2FS/UFS 4.1, SELinux/seccomp sandboxing, Android Thermal API, ART JNI invocation, and foreground `AudioRecord` / hardware AEC enforcement.
3. **Adreno OpenCL & Vulkan Drivers:** Runtime SPIR-V 1.6 / OpenCL compilation and GPU preemption (guardrails `G1`–`G4` mitigate empirically discovered Adreno miscompiles, not general driver soundness).
4. **Build Toolchains:** `hexagon-clang` / HEXAGON Tools `21.0.04` and Android NDK `r29` (known LLVM `21.0.04` hazards are caught post-compilation by [`tests/check_asm.py`](tests/check_asm.py)).
5. **Hardware Execution Integrity:** Physical silicon correctness, DRAM integrity, and device boot chain.
6. **BYOM (Bring Your Own Model) Boundary:** Official Hub weights are verified by download-time `SHA-256` against allowlisted `manifest.json`; user-imported BYOM files are hardened by `CBMC 6.6.0` bounded header/offset proofs (`18,284` properties) + `ASan`/`UBSan` + `14,000`-input fuzzing (`T0..T6`), while full unbounded proof over arbitrary adversarial binaries remains outside bounded verification scope.

---

## 4. Reproducing All Verification Gates

See [`REPRODUCE.md`](REPRODUCE.md) for the complete Docker build commands; all verification gates run directly from a clean checkout:

```bash
# 1. Automated v3.0 release certification gate (DSP ASM, ARM64 ELF + SPIR-V, ASan/Fuzz, hw_quant, hygiene)
python3 -B tests/run_v30_release_gate.py --selftest
python3 -B tests/run_v30_release_gate.py --fuzz-iters 2000 --run-golden-unit

# 2. EG-B12 bounded formal verification (CBMC 6.6.0 + Clang Static Analyzer + Stage-1 sanitizer contracts)
bash tests/run_static_analysis_gate.sh

# 3. ASan + LSan + UBSan + 7-target container/HTTP parser fuzz gate (all 5 host C11 suites + 14K fuzz)
bash tests/run_asan_ubsan_gate.sh --suites all --fuzz-iters 2000

# 4. Standalone Hexagon static ASM & ELF audit (v81, v79, v85)
python3 -B tests/check_asm.py --docker --strict-needed --strict-qf32-phi --max-frame-bytes 4096 \
  --asm-dir dsp/asm dsp/build/libq4_dsp_skel.so

# 5. All 5 host C11 unit suites + portable DSP golden parity
HOST_CC=clang bash dsp/build_dsp.sh host-ref && ./dsp/build/test_golden_host --unit-only
bash src/build_host.sh cpu && ./src/build/test_host_unit
bash src_img/build_img_host.sh cpu && ./src_img/build/test_img_host_unit
bash src_ocr/build_ocr_host.sh cpu && ./src_ocr/build/test_ocr_unit
bash src_audio/build_audio.sh cpu && ./src_audio/build/test_audio_unit
bash src_reflex/build_reflex_host.sh cpu && ./src_reflex/build/test_reflex_unit

# 6. Benchmark ledger, repetition guard, container verifier & 4-repo cryptographic truth check
python3 -B tests/check_numbers_ledger.py
python3 -B tests/repetition_loop_guard.py --self-test
python3 -B tests/q4_format_verifier.py --help
python3 -B tests/verify_cross_repo_truth.py --live --check-urls
```

For the catalog of empirically discovered Hexagon `v85`/`v81`/`v79` ISA errata, Android 16 kernel traps, and negative-result experiments that shaped these gates, see [`BUGS_AND_SILICON_ERRATA.md`](BUGS_AND_SILICON_ERRATA.md) and [`docs/NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md).

---

## License & Attribution

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
