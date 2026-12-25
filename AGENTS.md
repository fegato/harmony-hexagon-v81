<!-- SPDX-License-Identifier: Apache-2.0 -->
# AGENTS.md

Canonical engineering rules for **Harmony** (`midhatn/harmony-hexagon-v81`) — a clean-room, zero-middleware, bare-metal C11 + Qualcomm Hexagon `v85`/`v81`/`v79` VLIW/HVX/HMX + Adreno Vulkan/OpenCL + ARM64 `I8MM`/`SDOT` 5-pillar mobile AI engine and quantization toolchain (`Apache-2.0`).

This file is the **single source of truth** for all contributors — human engineers and AI coding agents from any provider (OpenAI Codex, Anthropic Claude Code, Google Gemini / Antigravity, GitHub Copilot, Cursor, etc.). Treat every other agent like an external open-source contributor coordinating strictly through GitHub branches, Issues, Pull Requests, and this repository.

## 1. Read Order Before Editing
1. `AGENTS.md` (this file — non-negotiable rules and commands)
2. `HANDOFF.md` (current verified `v3.0.1` checkpoint and open priorities)
3. `REPRODUCE.md` (end-to-end Docker, host, gate, and model-packing reproduction steps)
4. `TRUST.md` (mechanically verified gates, `EG-B12` CBMC proofs, and TCB boundaries)
5. `ROADMAP.md` (completed milestones and post-`v3.0.1` scope decisions)
6. `BUGS_AND_SILICON_ERRATA.md` (verified Hexagon `v85`/`v81`/`v79` ISA/silicon/Android 16 traps — do not reintroduce fixed bugs)
7. `docs/NO_GO_GRAVEYARD.md` (measured negative results — do not retry without new empirical evidence)
8. `CONTRIBUTING.md` (branching, claim-before-edit, review, license, and privacy protocol)
9. `docs/HUGGINGFACE_POLICY.md` (if working on quantization packs, eval cards, or `MidhatN/Qwen4-35B-A3B-HexagonV81`)

## 2. Exact Build, Audit & Verification Commands

Toolchain container: `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` (Android NDK `r29` + Hexagon SDK `6.7.0.0` / QuIC LLVM `21.0.04`), plus native Linux `clang` / `gcc`, `cbmc` `6.6.0`, and Python `3.12`. See [`REPRODUCE.md`](REPRODUCE.md) for full copy-paste Docker commands.

- **All 5 Hexagon DSP skeletons (`dsp/` `v81`/`v79`/`v85` + `dsp_img/` `v81`/`v79`, inside toolchain Docker):**
  ```bash
  for arch in v81 v79 v85; do HEXAGON_ARCH=$arch bash dsp/build_dsp.sh all; done
  for arch in v81 v79;     do HEXAGON_ARCH=$arch bash dsp_img/build_img_dsp.sh all; done
  # Required on all 5 ELFs: exact e_flags (0x81/0x79/0x85), 0 DT_NEEDED, 0/0/0/0/0 hazards, allocframe <= 4096 B
  ```
- **Hexagon static assembly, spill & errata audit (`v3.0.x` mandatory bar):**
  ```bash
  python3 -B tests/check_asm.py --self-test
  python3 -B tests/check_asm.py --docker --strict-needed --strict-qf32-phi --max-frame-bytes 4096 \
    --asm-dir dsp/asm dsp/build/libq4_dsp_skel.so
  ```
- **All 5 Play-compliant `16 KB` ARM64 JNI libs + 5 standalone CLIs (inside toolchain Docker):**
  ```bash
  for mode in android-jni android; do
    bash src/build_host.sh "$mode"
    bash src_img/build_img_host.sh "$mode"
    bash src_ocr/build_ocr_host.sh "$mode"
    bash src_audio/build_audio.sh "$mode"
    bash src_reflex/build_reflex_host.sh "$mode"
  done
  # Play JNI .so required: 16 KB PT_LOAD (0x4000), 0 vendor DT_NEEDED, 0 RPATH/RUNPATH, verified JNI exports
  # Standalone q4-npu CLI required: RUNPATH=[/vendor/lib64] and 4 NEEDED (libcdsprpc.so, libdl.so, libm.so, libc.so)
  ```
- **All 5 host C11 CPU unit suites + portable DSP `host-ref` golden suite:**
  ```bash
  HOST_CC=clang bash dsp/build_dsp.sh host-ref && ./dsp/build/test_golden_host --unit-only
  bash src/build_host.sh cpu && ./src/build/test_host_unit
  bash src_img/build_img_host.sh cpu && ./src_img/build/test_img_host_unit
  bash src_ocr/build_ocr_host.sh cpu && ./src_ocr/build/test_ocr_unit
  bash src_audio/build_audio.sh cpu && ./src_audio/build/test_audio_unit
  bash src_reflex/build_reflex_host.sh cpu && ./src_reflex/build/test_reflex_unit
  ```
- **Full `v3.0.x` certification gate, ASan/UBSan/Fuzz, `EG-B12` CBMC + Static Analysis, Ledger & 4-Repo Truth:**
  ```bash
  python3 -B tests/run_v30_release_gate.py --fuzz-iters 2000 --run-golden-unit
  bash tests/run_asan_ubsan_gate.sh --suites all --fuzz-iters 2000
  bash tests/run_static_analysis_gate.sh
  python3 -B tests/check_numbers_ledger.py
  python3 -B tests/repetition_loop_guard.py --self-test
  python3 -B tests/verify_cross_repo_truth.py --live --check-urls
  ```
- **On-device Android runtime environment (ADB, unrooted `SM8850`):**
  ```sh
  export LD_LIBRARY_PATH=/vendor/lib64:/data/local/tmp/q4
  export ADSP_LIBRARY_PATH="/data/local/tmp/q4;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp"
  # Always poll MemAvailable reclaim before back-to-back runs (deferred dma_buf free).
  # Always pass --tokenizer /data/local/tmp/q4/tokenizer.q4t for text benchmarks.
  ```

## 3. Three-Tier Boundaries

### Always
- **Preserve zero-middleware purity:** No `llama.cpp`, `QNN`, `SNPE`, `LiteRT`, or embedded Python runtime in C/DSP targets. Keep all 5 DSP ELFs at **`0 DT_NEEDED`**, all 5 Play JNI `.so`s at **`16 KB` `PT_LOAD`, `0` vendor `DT_NEEDED`, `0` `RUNPATH`**, and `q4-npu` at the exact `4` `NEEDED` libraries.
- **Run a real-data ceiling check first:** Before writing custom kernels, codecs, or optimization PRs, measure the theoretical ceiling (entropy, bandwidth/compute roofline, real-weight SQNR) on real model tensors or routing traces. Stop early on negative results and record them in `docs/NO_GO_GRAVEYARD.md`.
- **Report full-system cost accounting:** Alongside microbenchmark speed, report compute vs. DMA contention (HVX/SM vs. 0%-SM DMA), exact VRAM / host RAM / `dma_buf` / `VmRSS` delta, any blocking host sync stalls, and batch/interconnect scaling.
- **Normalize device benchmarks:** Lock stock clocks (`2,112 MHz` on `SM8850`) and idle hardware (`0%` competing util) first. Record `tok/s/GHz`, battery and SoC temperature deltas (`ΔT`), exact model pack, flags, and `MemAvailable` after deferred `dma_buf` reclaim.
- **Label evidence accurately:** Clearly distinguish (a) live `SM8850` silicon (`v81`) from offline `hexagon-sim` `pcycles` or compiled/sim-verified `v79`/`v85` Beta ELFs, (b) replicated-layer timing harnesses from full-model benchmarks, and (c) hand-scheduled VLIW `.S` assembly from C11 driver code.
- **Keep ABI v1.0 additive:** Extensions to `include/q4_format.h`, `include/q4_img_format.h`, `include/q4_agent_pool.h`, and `include/q4_ipc.h` must remain backward-compatible with existing verified containers.
- **Coordinate via GitHub:** Work on a fork or dedicated branch (`agent/<provider>-<slug>`, `feat/<slug>`, `fix/<slug>`, `perf/<slug>`, `quant/<slug>`). Claim scope in a GitHub Issue before editing; open a PR using `.github/pull_request_template.md`; disclose AI provider/model/role and include DCO `Signed-off-by:`.
- **Keep licensing and notices clean:** Add `SPDX-License-Identifier: Apache-2.0` to new source files and attribute reused permissive code/specs/weights in `NOTICE`.
- **Verify against primary sources:** Inspect upstream papers, commit hashes, release tags, and `LICENSE` files directly rather than guessing from memory.

### Ask First (Maintainer Approval Required)
- Merging or pushing directly to `main`.
- Publishing, modifying, or deleting artifacts on Hugging Face (`MidhatN/Qwen4-35B-A3B-HexagonV81`) or GitHub Releases.
- Breaking `q4_format.h`, `q4_ipc.h`, JNI export tables, or FastRPC IDL ABI compatibility.
- Adding any new linked library, build toolchain dependency, or third-party vendored file.
- Changing default clock/overclocking or thermal-ceiling policies.
- Re-opening an approach already archived in `docs/NO_GO_GRAVEYARD.md`.
- Deleting verified quantization checkpoints, baseline binary snapshots, or published eval logs.

### Never
- **Never copy code, kernels, or weights from incompatible or unlicensed sources.** Denylist includes GPL, AGPL, LGPL, OOML v1.0, CC-BY-NC, non-OSI licenses, and repos lacking a root license (see exact table in `CONTRIBUTING.md` §6).
- **Never double-quantize** from third-party quantized checkpoints; derive all weights from official upstream checkpoints.
- **Never justify performance PRs with synthetic inputs alone** (synthetic vectors are for unit/edge-case parity only).
- **Never claim passing tests you did not execute**, fabricate metrics, hide regressions, or silently disable parity checks.
- **Never run `adb kill-server`** on shared development hosts (breaks persistent wireless ADB servers).
- **Never commit secrets, binaries, weights, or machine-specific PII:** no `*.q4*`/`*.pt`/`*.so`/`*.o`, no API keys, HF/GitHub tokens, JWTs, local filesystem paths, OS usernames, hostnames, device serial numbers, ADB mDNS identifiers, private LAN IPs, MAC addresses, SSH key names, or ephemeral cloud runtime URLs/IDs.
- **Never bypass** access controls, permission boundaries, credential checks, or CAPTCHAs.
- **Never push unrequested refactors** or enter circular style-rewriting loops against another contributor's PR (see `CONTRIBUTING.md` §4).

## 4. Critical Hardware & Quantization Invariants
- **`NG-ISA-11` / `NG-ISA-11b`:** Avoid unsafe `vror + vadd.qf32` chaining across Hexagon `v79`/`v81`/`v85` (convert `.qf32 → sf` safely) and preserve non-FTZ IEEE-754 binary16 subnormals and `±0`.
- **`NG-HW-VTCM-SCALAR`:** Never perform scalar loads/stores on VTCM-resident buffers; copy metadata/headers off VTCM with 128 B HVX vector `vmem` ops and keep scalar-touched scratch in 128 B-aligned L1D-cached DDR.
- **`NG-QURT-DCINVA-FLUSH`:** Invalidate/clean cDSP L1D/L2 appropriately on DMA-BUF handoffs (`qurt_mem_cache_clean` on `QURT_MEM_DCACHE`).
- **`DUAL_VMPYI_LEGAL = NO`:** On Hexagon `v81`, `vmpyi.h` consumes both `(mpy0, mpy1)`; for 32-bit `x * K mod 2^32`, use `vmpyieo(v.h, k.h)` + `vmpyieacc(v.w, k.uh)`.
- **FastRPC caller stack limit:** Keep Hexagon FastRPC ring-thread call frames bounded (`<= 4096 B`, `< 1 KiB` per FITQ helper); place multi-KiB scratch buffers in aligned heap/DDR state.
- **GDN recurrent state `S`:** Keep active on-DSP and `B=1..3` GDN `S` **exact FP32 (`60.0 MiB`)**; BF16 (`ΔKLD = 0.01553`) and FP16 (`ΔKLD = 0.00687`) fail the `< 0.002` drift gate (`EG-B8` opt-in `q8_0` compaction applies strictly to inactive `B >= 4` multi-agent snapshots).
- **MoE `down_proj` signs (FITQ Issue `#1`):** Never share `out_signs` across routed `down_proj` experts; store strictly per-expert `out_signs`.
- **Precision floor & `0-RAM` tables:** No `Q1_0` routed experts anywhere (hard floor `>= 2.0 bpw`). Keep Engram (`Q4E2` / BF16) and `embed_tokens` on UFS `O_DIRECT` (`0 MiB` required RAM).
- **FITQ rotation convention:** `W_rot = (H_out @ diag(s_out)) @ W @ (diag(s_in) @ H_in)` with bit `(i & 7)` of byte `(i >> 3) == 1` denoting `-1.0f`; inference executes `x_rot = H_in @ (s_in * x)`, `y_rot = W_rot @ x_rot`, `y = s_out * (H_out @ y_rot)`.

## 5. Multi-Agent Handoff Summary
Before ending any work session or updating a PR, leave a concise, factual handoff recording: (1) completed items with commit/file refs, (2) exact commands run and pass/fail outputs, (3) **explicitly unverified items**, (4) active blockers or hardware traps discovered, and (5) the single cleanest next step. Update `HANDOFF.md` only in PRs that change project-wide milestones or priorities. Provider entry files (`CLAUDE.md`, `GEMINI.md`, `.github/copilot-instructions.md`) are intentionally thin pointers — edit only `AGENTS.md` when updating rules so providers never drift.
