<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Engine `v2.0.0` — Verification Boundary & Trust Model

This document defines the explicit trust boundary for **Harmony Engine `v2.0.0`**: what is **mechanically verified on every build**, what is **oracle-tested against golden references and live Snapdragon silicon**, what is **assumed without formal proof (the Trusted Computing Base)**, and what hardening is scheduled for **`v2.1`**.

The guiding principle is strict separation of evidence classes:

- **Mechanically verified** means an automated, deterministic checker inspects compiled ELFs, disassembled VLIW/HVX/HMX instructions, SPIR-V bytecode, cryptographic digests, or simulator memory-safety invariants and fails closed on any violation.
- **Oracle-tested** means unit tests, simulator parity runs, and live-silicon evaluations confirm numerical or behavioral agreement on concrete test vectors and workloads. Oracle tests catch regressions and bound error on tested regimes, **not** across all possible adversarial inputs.
- **Assumed (TCB / Axioms)** means external firmware, drivers, operating-system boundaries, compilers, and threat surfaces that Harmony relies on without formal machine-checked proof.

---

## At-a-Glance Trust Matrix

| Layer / Property | Evidence Class | Automated Enforcer / Suite | Pass Criterion (`v2.0.0`) |
| :--- | :--- | :--- | :--- |
| Hexagon `v81`/`v79` ELF, VLIW/HVX/HMX hazard & stack-frame bounds | **Mechanically verified** | [`tests/check_asm.py`](tests/check_asm.py) via [`tests/run_v20_release_gate.py`](tests/run_v20_release_gate.py) | `0` inner-loop spills, `0` nested calls, `0` banned `.sf` ops, `0` `qf32` PHI risks, `0` `DT_NEEDED`, `allocframe <= 4096 B`, exact `0x81`/`0x79` |
| Hexagon simulator DMA/bounds & VTCM TLB/alignment safety | **Mechanically verified** | `hexagon-sim` (`--mv81` / `--mv79` / `-mv81na_3`) on LLM + Image suites | `dma_oob=0`, `dma_overlap=0`, `oob=0`, `nans=0`, `fails=0`, `0` 4 MiB TLB crossings, 2 KiB alignment |
| ARM64 Host, Image & OCR ELF ABI, 16 KB alignment & JNI surface | **Mechanically verified** | [`tests/run_v20_release_gate.py`](tests/run_v20_release_gate.py), [`src_ocr/build_ocr_host.sh`](src_ocr/build_ocr_host.sh) | `PT_LOAD p_align == 0x4000`, `0` vendor `DT_NEEDED`, `0` `RPATH`/`RUNPATH`, `0` relocations & `AAPCS64` leaf audit on OCR ASM, exact JNI export tables |
| Adreno Vulkan SPIR-V 1.6 bytecode safety (`vk_pb_*` shaders) | **Mechanically verified** | Pure-Python SPIR-V auditor in [`tests/run_v20_release_gate.py`](tests/run_v20_release_gate.py) | Guardrails `G1`–`G4` PASS (`0` 8-bit storage caps, `0` banned subgroup ops, `0` `OpPhi`/`OpFunctionCall` in CoopMat) |
| Model artifact cryptographic integrity & download provenance | **Mechanically verified** | Hardware ARMv8-A `SHA-256` (`src_ocr/q4_ocr_engine.c`) + manifest `SHA-256` allowlist ([`docs/hf_release/MANIFEST_SCHEMA.md`](docs/hf_release/MANIFEST_SCHEMA.md)) | Exact 32-byte digest match; fail-closed rejection on mismatch or non-allowlisted URL |
| On-device privacy & Play permission boundary | **Mechanically verified** | Manifest & build hygiene audits | `0` telemetry/analytics/cloud inference, loopback-only local server default, `FORBIDDEN_PERMS_COUNT=0` (Play flavor) |
| Repository hygiene & license compliance | **Mechanically verified** | [`tests/run_v20_release_gate.py`](tests/run_v20_release_gate.py) Pillar 4 | `TRACKED_BINARIES=0`, `CRLF=0`, `SPDX_MISSING=0`, `HYGIENE_LEAKS=0` |
| Kernel numerical parity, host/OCR/Android logic & live `SM8850` accuracy | **Oracle-tested** | Golden host, sim, C11 unit, OCR, Android JVM, and live-silicon evals | `total_fails=0`, `fails=0`, `mism=0`, `1,312/1,312` host, `35/35` OCR (`0.00%` CER), `400/400` play + `400/400` sideload, `strat60`/`BFCL v4`/`DFlash2` exact match |
| FastRPC/QuRT/cDSP firmware, Android OS/ART, Adreno drivers, LLVM/NDK | **Assumed (TCB)** | External vendor & OS security boundaries | Trusted without formal proof (known silicon/driver errata mitigated defensively) |
| Adversarial malformed BYOM binary containers | **Planned (`v2.1`)** | `ASan`/`UBSan`, `libFuzzer`, `CBMC` / Clang Static Analyzer | Bounds/magic/CRC32 checked today; fuzzing & bounded model checking scheduled for `v2.1` |

---

## 1. What Is Mechanically Verified on Every Build

Every release candidate runs through [`tests/run_v20_release_gate.py`](tests/run_v20_release_gate.py), which mounts the repository **strictly read-only** (`/work:ro`) inside the pinned toolchain container (`ghcr.io/snapdragon-toolchain/arm64-android:v0.8`) and enforces the following deterministic gates.

### 1.1 Static Hexagon ELF & Assembly Audit (`v81` + `v79`)

Executed via:

```bash
python3 -B tests/check_asm.py \
  --strict-needed --strict-qf32-phi --max-frame-bytes 4096 \
  --asm-dir <dsp/asm|dsp_img/asm> <skeleton.so>
```

Audited across all four DSP skeletons — `dsp/build/libq4_dsp_skel.so` (`v81`), `dsp/build/libq4_dsp_skel_v79.so` (`v79`), `dsp_img/build/libq4_img_skel.so` (`v81`), and `dsp_img/build/libq4_img_skel_v79.so` (`v79`) — verifying:

- **Exact Dual-Target Architecture Identity:** ELF `e_flags` matches `EF_HEXAGON_MACH_V81` (`0x81`) for `v81` binaries and `EF_HEXAGON_MACH_V79` (`0x79`) for `v79` binaries.
- **Zero Inner-Loop Stack Spills:** Disassembly inspection flags any scalar, HVX, predicate, or HMX memory operation relative to `r29` (`SP`) or negative `r30` (`FP`) offsets inside hardware loops (`loop0`/`sp[1-3]loop0`/`loop1` through `:endloop0`/`:endloop1`/`:endloop01`). Required count: **`0`**.
- **Zero Unexpected Inner-Loop Calls:** No `call` / `callr` instructions nested inside hot hardware loops (`0` nested calls).
- **Bounded Stack Frames:** Every audited function satisfies `allocframe <= 4096 B` (`--max-frame-bytes 4096`), preventing cDSP worker thread stack overflow under QuRT.
- **Zero Dynamic Dependencies (`--strict-needed`):** All cDSP skeletons have **`0` `DT_NEEDED`** entries (pure self-contained position-independent cDSP binaries).
- **Compiler & Silicon Errata Guards:**
  - **`0` banned IEEE HVX `.sf` arithmetic ops:** Rejects experimental `-mhvx-ieee-fp` direct `.sf` arithmetic instructions known to silently return `0.0` on Hexagon v81 targets (preserving safe `.qf32 -> .sf` conversions).
  - **`0` `qf32` branch-PHI hazards (`--strict-qf32-phi`):** Rejects LLVM 21.0.04 `qf32` cross-branch PHI miscompile patterns and `vror + vadd.qf32` register hazards documented in [`BUGS_AND_SILICON_ERRATA.md`](BUGS_AND_SILICON_ERRATA.md).
  - **`0` Thread-9 HMX callback HVX usage:** Enforces `hmx_cb_hvx == 0` across `^img_.*hmx.*_cb$` callbacks so HMX-dedicated threads never clobber HVX context.
  - **`0` C hot-loop `l2fetch` calls (`22` guarded legacy `.S` `l2fetch` instructions in `dsp/asm/`):** Guards against the Hexagon L2-prefetch stall regression (`NG-HW-08`), allowlisting explicit helper wrappers (`q4_dma_l2fetch_1d`, `q4_dma_l2fetch_2d`) alongside the `22` audited legacy `.S` `l2fetch` instructions in `dsp/asm/`.
- **No Silent C Fallback (`--asm-dir`):** Cross-checks every exported `.globl` symbol in `dsp/asm/*.S` and `dsp_img/asm/*.S` against the compiled ELF symbol table so hand-scheduled VLIW/HVX/HMX kernels can never be silently replaced by scalar C fallbacks.

### 1.2 Cycle-Accurate Hexagon Simulator E2E Gates

Executed on `hexagon-sim` (`--mv81` / `--mv79` / `-mv81na_3` 4-thread cycle-accurate simulation) across both LLM (`dsp/build/test_kernels_sim{,_v79}.elf`, `dsp/build/test_fitq_sim{,_v79}.elf`) and Image (`dsp_img/build/test_img_kernels_{v81,v79}.elf`) suites:

- **DMA & Buffer Bounds Safety:** Enforces `dma_oob=0`, `dma_overlap=0`, canary `oob=0`, `nans=0`, and `fails=0` across tiled GEMM, quantization, DeltaNet, QSA attention, FlashAttention, and S3 image-block kernels.
- **VTCM Memory-Map & TLB Invariants:** Dedicated VTCM stress checks (`test_vtcm_tlb_stress()` in [`dsp_img/tests_sim/test_img_kernels.c`](dsp_img/tests_sim/test_img_kernels.c) and LLM VTCM layout checks) mechanically verify:
  - **`0` 4 MiB TLB page crossings** across any single HMX/uDMA buffer allocation,
  - **`0` overlapping VTCM scratch/ping-pong regions**, and
  - **Exact 2 KiB (`2048 B`) alignment** for HMX croton tiles and 128 B alignment for HVX vector buffers.

### 1.3 Bare-Metal ARM64 Host, Image & OCR ELF Gates

Verified by pure-Python ELF64 inspection in [`tests/run_v20_release_gate.py`](tests/run_v20_release_gate.py) and strict `-std=c11 -Wall -Wextra -Werror` builds ([`src_ocr/build_ocr_host.sh`](src_ocr/build_ocr_host.sh)):

- **Android 16 `16 KB` Page-Size Alignment:** Every ARM64 shared library and PIE executable (`libharmony_engine.so`, `libharmony_image_engine.so`, `libharmony_ocr_engine.so`, `q4-npu`, `q4-img`, `q4-ocr`) is linked with `-Wl,-z,max-page-size=16384` and verified to have **`PT_LOAD p_align == 0x4000`** on every loadable segment.
- **Zero Vendor Dependencies & Zero `RPATH`/`RUNPATH`:** Play-bound JNI libraries (`libharmony_engine.so`, `libharmony_image_engine.so`, `libharmony_ocr_engine.so`) and `q4-img`/`q4-ocr` allowlist only Android NDK system libraries (`libc.so`, `libm.so`, `libdl.so`, `liblog.so`, `libandroid.so`) with `0` `DT_RPATH` and `0` `DT_RUNPATH` entries. Standalone CLI `q4-npu` additionally allowlists `libcdsprpc.so` (`RUNPATH=/vendor/lib64`).
- **Bare-Metal ARM64 OCR Assembly Audit (`src_ocr/asm/ocr_gemm_aarch64.S`):**
  - **`0` relocations:** Zero `.rodata` or text relocations (`100%` PIE/PIC and 16 KB `PT_LOAD` safe).
  - **Strict `AAPCS64` Leaf Compliance:** Both `q4ocr_gemm_i8_smmla_aarch64` (`+i8mm`) and `q4ocr_gemm_i8_sdot_aarch64` (`+dotprod`) execute with zero stack frame allocation and zero callee-saved register clobbers (`PASS`).
- **Frozen JNI Export Surface (`LEGACY_JNI_SIG_DIFF == 0`):** Enforced via linker version scripts (`--version-script` + `--exclude-libs,ALL`) and ELF `.dynsym` equality checks against frozen symbol sets (zero missing entries, zero leaked internal symbols):
  - **LLM (`libharmony_engine.so`):** `11` `HarmonyNative_native*` methods (`nativeGetTelemetryJson`, `nativeIsBusy`, `nativeIsRunning`, `nativeIsSuspended`, `nativeProbeDeviceJson`, `nativeProbeNpuFastRpc`, `nativeResumeEngine`, `nativeSetThermalStatus`, `nativeStartServer`, `nativeStopServer`, `nativeSuspendEngine`) + `JNI_OnLoad` / `JNI_OnUnload` (`13` exported symbols total).
  - **OCR (`libharmony_ocr_engine.so`, [`src_ocr/harmony_ocr_jni.map`](src_ocr/harmony_ocr_jni.map)):** `6` exported symbols (`4` `WaraqaNativeBridge_native*` methods — `nativeInit`, `nativeRecognizePageRgba`, `nativeRecognizeLineRgba`, `nativeDestroy` — + `JNI_OnLoad` / `JNI_OnUnload`).
  - **Image (`libharmony_image_engine.so`):** `6` exported symbols (`4` `HarmonyImageNative_nativeImage*` methods — `nativeImageOpen`, `nativeImageGenerate`, `nativeImageCancel`, `nativeImageClose` — + `JNI_OnLoad` / `JNI_OnUnload`).
- **Adreno Vulkan SPIR-V 1.6 Static Guardrails (`G1`–`G4`):** Pure-Python SPIR-V binary parser audits every shader in `src/shaders/vk_pb_*` and `src/vk_pb_coop_spv.h`:
  - `G1`: `0` 8-bit storage capabilities (`StorageBuffer8BitAccess`, `UniformAndStorageBuffer8BitAccess`, `StoragePushConstant8`), `0` `unpack8`/`pack32([iu]8vec4)`, and `OpCapability Int8` restricted exclusively to INT8 `CoopMat` shaders.
  - `G2`: `0` `OpGroupNonUniform{IAdd,FAdd,SMin,UMin,FMin,SMax,UMax,FMax}` / `subgroupAdd|Max|Min`, and `0` `GroupNonUniformRotateKHR` on `*_xor` modules.
  - `G4`: Every `CoopMat` module compiled without `-O`/`spirv-opt` satisfies `OpCooperativeMatrixMulAddKHR >= 1`, `OpPhi == 0`, and `OpFunctionCall == 0`.

### 1.4 Cryptographic Model Integrity & Container Bounds

- **Load-Time Hardware ARMv8-A `SHA-256` on `.q4ocr` (`waraqa_v1_q8.q4ocr`):** When `Q4OCR_FLAG_HAS_SHA256` is set in the 256-byte `Q4OCR001` header (`src_ocr/q4_ocr_engine.c`), the zero-copy `mmap` loader hashes the entire payload `[0, file_size - 32)` via `q4_ocr_sha256()` (runtime-dispatched via `AT_HWCAP & HWCAP_SHA2` to hardware ARMv8-A `SHA-256` crypto instructions `q4ocr_sha256_blocks_arm64`, with deterministic scalar fallback `sha256_block_scalar`) and compares against the trailing 32-byte digest before allocating any tensor arena. Any single-bit corruption or truncation fails closed immediately.
- **Manifest `SHA-256` Pinning on `.q4rm` / `.q4sc` / `.q4d` / `.q4img` / `.q4e2` / `.q4v`:**
  - Every published weight artifact is pinned in `manifest.json` by exact `size_bytes` and 64-character lowercase hex `sha256` ([`docs/hf_release/MANIFEST_SCHEMA.md`](docs/hf_release/MANIFEST_SCHEMA.md)), verified end-to-end on download before moving into app storage.
  - Download URLs and optional mirror URLs are restricted to a hardcoded HTTPS prefix allowlist (zero arbitrary third-party download origins) and flat top-level filenames (`^[A-Za-z0-9._-]+$`, disallowing `..`, `://`, and path separators).
  - At runtime load, multi-GB containers (`.q4rm`, `.q4sc`, `.q4d`, `.q4img`, `.q4e2`, `.q4v`) validate C11 `_Static_assert`-checked header layouts (`4096 B` / `128 B` / `256 B`), magic words, version tags, header CRC32 / `.q4state` per-page CRC32 integrity (verified by bit-flip tamper tests in `src/test_host_unit.c`), and structural offset bounds via [`tests/q4_format_verifier.py`](tests/q4_format_verifier.py).
  - *Boundary transparency:* Full-file `SHA-256` hashing is performed **at download/install time** for multi-GB `.q4rm`/`.q4e2`/`.q4img` weights (avoiding multi-second cold-start reads across 10–21 GB of UFS flash on every launch), whereas compact `.q4ocr` files are hashed **on every `mmap` load**.

### 1.5 Zero-Network & On-Device Privacy Boundary

- **100% Local Execution:** `0` telemetry beacons, `0` crash-analytics uploads, `0` cloud inference fallback calls. All LLM, Vision, Image generation, and OCR computation executes locally on Snapdragon Hexagon NPU, Adreno GPU, and ARM64 CPU.
- **Loopback-Only Local API Default:** The built-in OpenAI-compatible HTTP/SSE server (`src/http_server.c`) binds strictly to `127.0.0.1` unless explicitly configured otherwise by the local operator.
- **Google Play Permission Gate:** The companion Android Play flavor enforces **`FORBIDDEN_PERMS_COUNT=0`** (no background location, contacts, storage-all-files, or covert network permissions; network access is strictly user-initiated model download against the allowlisted manifest hosts).
- **Source & Release Hygiene Gate:** [`tests/run_v20_release_gate.py`](tests/run_v20_release_gate.py) Pillar 4 enforces `TRACKED_BINARIES=0`, `CRLF=0`, `SPDX_MISSING=0`, and `HYGIENE_LEAKS=0` (zero tokens, private IPs, local user paths, hostnames, or device serials).

---

## 2. What Is Oracle-Tested (Golden & Real-Data Parity)

The suites below test numerical accuracy, control-flow edge cases, and real-world quality against reference implementations and physical `SM8850` silicon. They provide high empirical confidence on tested distributions and regression coverage, **not** formal proof over all inputs.

| Suite / Benchmark | Scope & Oracle | Verified `v2.0.0` Result |
| :--- | :--- | :--- |
| **`test_golden_host --unit-only`** ([`dsp/tests_sim/test_golden_host.c`](dsp/tests_sim/test_golden_host.c)) | Portable C11 reference parity for every `Qwen4-35B-A3B` block: Gated DeltaNet, QSA sparse attention, 4-stream Hyper-Connections, Engram PLE, MoE router/shared expert, DFlash2, MTP | **`total_fails=0`** |
| **`test_kernels_sim` & `test_fitq_sim`** ([`dsp/tests_sim/test_kernels_sim.c`](dsp/tests_sim/test_kernels_sim.c), [`dsp/tests_sim/test_fitq_sim.c`](dsp/tests_sim/test_fitq_sim.c)) | Hand-scheduled `v81`/`v79` HVX/HMX ASM vs exact scalar / `int64` / `FP64` oracles (including max-DC `+127`, subnormals, `+/-0`, and FITQ/TILE32/FNT-i8/W2/W1 dequant) | **`fails=0`, `mism=0`** |
| **`test_img_kernels`** ([`dsp_img/tests_sim/test_img_kernels.c`](dsp_img/tests_sim/test_img_kernels.c)) | Image DSP `v81`/`v79` kernels: MRoPE, AdaLN/gate, W8A8/FP8 HMX GEMM, `head_dim=128` HMX FlashAttention, S3 transformer block | **`fails=0`** (`oob=0`, `nans=0`) |
| **Host C11 Unit Suites** (`src/build/test_host_unit` + `src_img/build/test_img_host_unit`) | Runtime scheduler, expert LRU cache, `O_DIRECT` + `DMA-BUF` bounce safety, prefix cache, sampler, speculative verification, HTTP/SSE server, `.q4state` page CRC32 tamper rejection, image loader & scheduler | **`1,312 / 1,312` PASS** |
| **OCR C11 Unit & Real-Page Suite** ([`src_ocr/test_ocr_unit.c`](src_ocr/test_ocr_unit.c)) | `Q4OCR001` loader & SHA-256 rejection, DBNet ops, pre-packed Q8 GEMM parity, CTC decoding, UAX #9 BiDi, RTL/spread reading order, plus real Arabic book-page evaluation | **`35 / 35` PASS**, **`0.00%` CER** on real Arabic book pages |
| **Android Companion Unit & Lint Suites** *(decoupled Android app repo)* | ViewModel/service lifecycle, `FAULT_RECONCILE` lease state machine, non-refundable cross-stage budget, earned-recovery thermal gate, manifest SHA-256 & URL allowlist, JNI bridge contracts | **`400 / 400` Play + `400 / 400` Sideload PASS**, `lintVitalPlayRelease` PASS |
| **Live `SM8850` Silicon Accuracy & Speed Verification** | End-to-end execution on physical Snapdragon `SM8850` (`Hexagon v81` + `Adreno 840`) silicon: `strat60` distribution fidelity, `BFCL v4` tool-calling accuracy, `DFlash2` greedy bit-exact token parity vs non-speculative trunk, and real photorealistic image quality | **PASS** (exact greedy `DFlash2` token parity, verified `strat60` / `BFCL v4` & real-image quality) |

---

## 3. Explicit Invariant Contracts & Axioms (Trusted Computing Base)

The following components and platform invariants are **trusted without formal proof**. Any defect or compromise below this line sits outside Harmony's verification boundary:

### 3.1 Trusted Platform Components

1. **Qualcomm FastRPC, QuRT RTOS & cDSP Firmware / Drivers:**
   - Process-domain (`PD`) isolation, `libcdsprpc.so` transport, RPCMEM/DMA-BUF physical address mapping (including 40-bit extended VA windows on `v81`), QuRT thread scheduling, `qurt_hvx_lock`, `qurt_mem_cache_clean`, and Hexagon hardware uDMA/HVX/HMX instruction semantics.
2. **Android OS, Linux Kernel, Bionic & ART:**
   - Virtual memory isolation, `mmap`/`O_DIRECT`/DMA-BUF kernel paths, F2FS/UFS 4.1 storage persistence, SELinux/seccomp process sandboxing, Android Thermal API readings, and ART JNI invocation mechanics.
3. **Adreno OpenCL & Vulkan Drivers:**
   - Runtime compilation of SPIR-V 1.6 (`VK_KHR_cooperative_matrix`) and OpenCL kernels to Adreno GPU ISA, memory barrier ordering, and GPU preemption. Harmony's static guardrails `G1`–`G4` mitigate specific empirically discovered driver miscompiles, but do not prove general driver soundness.
4. **Build Toolchains:**
   - `hexagon-clang` / HEXAGON Tools `21.0.04` and Android NDK `r29` (`aarch64-linux-android35-clang`) inside the pinned container image. Known LLVM `21.0.04` codegen hazards (`-mhvx-ieee-fp`, `qf32` branch-PHI, `vror + vadd.qf32`) are caught post-compilation by [`tests/check_asm.py`](tests/check_asm.py), but the compilers themselves are not formally verified.
5. **Hardware Execution Integrity:**
   - Physical Snapdragon CPU/NPU/GPU silicon correctness, DRAM integrity (no ECC/Rowhammer fault model), and non-compromised device boot chain.

### 3.2 Explicit Runtime & Threat-Model Axioms

- **Hexagon Hardware uDMA Silicon Contract ([`dsp/dma_engine.c`](dsp/dma_engine.c)):** Calling threads hold 128-byte HVX context before issuing `Q6_dmstart_A`; descriptor rings reside in 64-byte-aligned DDR (never VTCM); cache flush-invalidate (`QURT_MEM_CACHE_FLUSH_INVALIDATE` on `QURT_MEM_DCACHE`) precedes every descriptor reuse; and ordering barriers (`release():at`) fence descriptor handoff.
- **Single-Owner Accelerator Lease & Fail-Closed Teardown:** LLM NPU sessions, Image NPU sessions, and GPU offload engines never share live VTCM or unmanaged DMA-BUF lifetimes concurrently. Uncertain teardown latches a fault state until physical release is confirmed.
- **Trusted vs. Untrusted Weight Containers:**
  - **Official Hub artifacts** downloaded through the allowlisted `manifest.json` are protected by HTTPS transport + exact `SHA-256` verification.
  - **BYOM (Bring Your Own Model) local files** imported by the user bypass the online manifest allowlist. While loaders check magic values, struct sizes, offsets, and (for `.q4ocr`) full-file `SHA-256`, **maliciously crafted BYOM binary containers are NOT yet covered by formal memory-safety proofs or continuous fuzzing** (see §4). Treat untrusted third-party binary model files as untrusted native input until `v2.1` parser hardening lands.

---

## 4. Planned `v2.1` Hardening Roadmap

To shrink the gap between oracle-tested code and mechanically verified invariants, `v2.1` targets four concrete upgrades:

1. **Sanitizer CI (`ASan` + `UBSan`):** Run `src/build/test_host_unit`, `src_img/build/test_img_host_unit`, `src_ocr/build/test_ocr_unit`, and `dsp/build/test_golden_host` under `-fsanitize=address,undefined -fno-omit-frame-pointer` on every PR.
2. **Coverage-Guided Fuzzing (`libFuzzer`):** Add continuous fuzz targets for every C11 binary container loader (`.q4rm`, `.q4sc`, `.q4d`, `.q4img`, `.q4e2`, `.q4v`, `.q4ocr`, `.q4t`, `.q4state`) and local HTTP/JSON parser to harden the BYOM untrusted-file attack surface against integer overflows, out-of-bounds offset tables, and malformed UTF-8/JSON inputs.
3. **Bounded Static Analysis (`CBMC` + Clang Static Analyzer):** Apply bounded model checking and static abstract interpretation to container header/offset arithmetic, uDMA descriptor length/alignment contracts, and VTCM arena planners (`q4_img_gemm_plan_vtcm_*` and LLM VTCM overlays) to mechanically prove zero integer overflow, zero buffer overlap, and zero 4 MiB TLB crossings over all valid configuration parameters.
4. **Signed Build Provenance:** Emit reproducible build metadata and cryptographic attestations linking source commits, pinned container digests, and released `libharmony_*.so` / `libq4_*_skel*.so` `SHA-256` digests.

---

## 5. Reproducing the Verification Gates

All deterministic release gates can be re-run directly from a clean checkout:

```bash
# 1. Full 4-pillar automated release gate (DSP static, ARM64 ELF + SPIR-V, unit + sim, hygiene)
python3 -B tests/run_v20_release_gate.py --selftest
python3 -B tests/run_v20_release_gate.py --json tests/results/v20_gate.json

# 2. Standalone Hexagon static ASM & ELF audit (v81 & v79)
python3 -B tests/check_asm.py --docker --strict-needed --strict-qf32-phi --max-frame-bytes 4096 \
  --asm-dir dsp/asm dsp/build/libq4_dsp_skel.so

# 3. Host golden parity, C11 unit tests, and bare-metal OCR unit tests
./dsp/build/test_golden_host --unit-only
./src/build/test_host_unit
./src_img/build/test_img_host_unit
bash src_ocr/build_ocr_host.sh cpu && ./src_ocr/build/test_ocr_unit

# 4. Binary container structural & accuracy verifier
python3 -B tests/q4_format_verifier.py --help
```

For the catalog of empirically discovered Hexagon `v81`/`v79` ISA errata, Android 16 kernel traps, and negative-result experiments that shaped these gates, see [`BUGS_AND_SILICON_ERRATA.md`](BUGS_AND_SILICON_ERRATA.md) and [`docs/NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md).

---

## License & Attribution

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
