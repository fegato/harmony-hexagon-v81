# HANDOFF.md — Project Checkpoint & Open Priorities

> **Last updated:** `2026-12-13` (Wave 7 `v0.4.0-arm24a` 4-Code FITQ + Real-Data A100 Engram Ceiling)  
> **3-Pillar Ecosystem:** **Engine (this repo):** [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81) · **Standalone Android App:** [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) (`cb71425`, green CI, moving to `v0.4.0-arm24a`) · **Model Hub:** [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81) *(held pending sign-off)*  
> **Canonical rules:** [`AGENTS.md`](AGENTS.md) · **Full roadmap:** [`ROADMAP.md`](ROADMAP.md) · **Errata & No-Go:** [`BUGS_AND_SILICON_ERRATA.md`](BUGS_AND_SILICON_ERRATA.md) · [`docs/NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md) · **Workflow:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · **HF weights policy:** [`docs/HUGGINGFACE_POLICY.md`](docs/HUGGINGFACE_POLICY.md)

---

## 1. Current Verified Baselines (Live `SM8850`, Stock `2,112 MHz` DSP)

All live measurements below were recorded on an unrooted 16 GB Android 16 `SM8850` phone (`NX809J`, `8.00 MiB` VTCM, stock `2,112 MHz` HVX, `0` scalar fallbacks). Full tables live in [`tests/BENCHMARK_REPORT.md`](tests/BENCHMARK_REPORT.md) §15–§17.

### Active Verified Binaries (`v0.4.0-arm24a` Wave-7 Release Candidate)
- **Hexagon `v81` DSP Skeleton (`SM8850`, 4-Code FITQ — Offline `hexagon-sim --mv81` Verified):** `dsp/build/arm24a_fitq4code_v81.so` (`894,496 B`, `SHA-256: a74b864f695cd678a176bdf8d9feb2b290eeb3663bbc36ed0dc0ab149874df2e`, `0 DT_NEEDED`, ELF `0x81`, `192` HW loops / `0` inner spills, `MAX_ALLOCFRAME = 3,744 B`, `q4_qsa_layer_forward = 416 B`, `PURE_HMX_AUDIT_6_OF_6 = PASS`). **0 scalar fallbacks across ALL 4 FITQ codes `{t2, t2p5, t3, t4}`** (`t2p5`/`t3`: `10.94 pcyc/128w` `k1`, `3.90` `k4` — `1.55×` faster than `t4`, `hexagon-sim --mv81 fails = 0`, `test_golden_host --unit-only total_fails = 0`).
- **Hexagon `v79` DSP Skeleton (`SM8750` Beta, 4-Code FITQ — Offline `hexagon-sim --mv79` Verified):** `dsp/build/arm24a_fitq4code_v79.so` (`894,656 B`, `SHA-256: 39ca05a3982b85f4d33760477592782672abbd9abe2d4fe368239dad36f77737`, `0 DT_NEEDED`, ELF `0x79`, `192` HW loops / `0` inner spills, `PURE_HMX_AUDIT_6_OF_6 = PASS`, `hexagon-sim --mv79 fails = 0`; `t2p5`/`t3` `14.59 pcyc/128w` `k1`, `5.21` `k4`).
- **Live-Proven Wave-6 DSP Baseline (`v0.3.0-arm23b`, immutable):** `dsp/build/arm23b_p12_loop_v81.so` (`869,664 B`, `SHA-256: 87de7c8076898227...`) & `arm23b_p12_loop_v79.so` (`869,824 B`, `SHA-256: 89382cf4fd268374...`).
- **Play-Compliant 16 KB JNI Library (`v50` + Sprint B HTTP controls):** `src/build/libharmony_engine.so` (`751,568 B`, `SHA-256: 1461aee7a74008940aef990ecc0601c58725fffdf151849a832974e782edbc2b`, `4/4 LOAD Align 0x4000`, ONLY 5 public NDK `DT_NEEDED`, `0` `libcdsprpc.so`, `0` `RUNPATH`, `EXPORTED_HARMONY_JNI_COUNT = 8` incl. `nativeProbeNpuFastRpc`, `160` ARM64 `smmla` isolated).
- **Host CLI Binary (`v50` + Sprint B HTTP controls):** `src/build/q4-npu` (`765,088 B`, `SHA-256: 6ce2ad33f94b6d49911a1604e904f6b33d2b79bc1b86235e1e108cb77ede001b`, exact `4 NEEDED`, `RUNPATH=[/vendor/lib64]`, **`705/705` host unit tests PASS**, `160` `smmla`; `/v1/chat/completions` supports `thinking_budget`, `chat_template_kwargs.enable_thinking`, `loop_guard`, `vision_max_pixels` / `vision_max_tokens`).

### Live `SM8850` Wave-6 Silicon Benchmarks (`arm23b` + `V4_fitq_10g_base`, Stock `2,112 MHz`)
- **Deep-HMX `ple` (`BF16` & `HVX_P12_BF16`, Thread-9 scaled-FP16):** **`16,541 → 481 ms` (`34.4×`!)** *(1T sim `27.75×` / `22.89×`, `cos = 1.0000000 / 0.9999999`)*.
- **Router (`router`):** **`3,078 → 722 ms` (`4.3×`!)**.
- **Tiled mHC (`hc`, 32-ch L1D/VTCM-tiled, `−320 MiB` DRAM / 64-tok chunk):** **`8,376 → 6,196 ms` (`−26.0%`)**.
- **FITQ `moe_fused.c` DMA/ref_count fix (`arm23a` `V4` vs `V3`, `P=512+2000`, `0` `rc=-8`):** `moe_hit` **`14,966.7 → 7,813.8 ms` (`1.92×`)**, `mtp` **`11,640.5 → 5,027.2 ms` (`2.32×`)**, `UFS` **`25.7 → 7.4 GB` (`3.5×` less)**.
- **GDN 8T Restoration (`NG-PERF-GDN-HMX-SERIAL`):** Reverted `arm23a`'s single-HMX-thread `C=64` GDN WY queue (which regressed live 8T `gdn` `7.88 s → 10.71 s`) back to lock-free 8T `bt32_hvx` default in `arm23b`.
- **OceanZ DFlash2 Prefill (`arm23b`, stock `2,112 MHz`):** **`P=512` `66.0 tok/s` (`31.25 tok/s/GHz`)** / **`P=2000` `54.8 tok/s` (`25.95 tok/s/GHz`)**.
- **Live Android 16 `untrusted_app` APK Verification ([`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) `8599b13`):** **`OK 2/2` (`11.6 s`)** on `arm23b` + `V4_fitq_10g_base`: **`read 29.58 tok/s`**, **`zero_miss 24.01 tok/s` (`11.37 tok/s/GHz`)**, **`88.9%` MTP accept**, **`90.15%` warm hit**, **`mem_total 15,235 MB`** cleanly isolated from `12,288 MB` OEM virtual swap (`SwapTotal`).
- **Bare-Metal AArch64 NEON `ENGRAM_PAGE4K_Q4` (`Q4_QT_ENGRAM_P4K_Q4_LLOYD = 71`, `src/engram_neon.S`, `10.57 GB`):** `q4_engram_q4_lloyd_row_to_fp32_neon` = `67` insns, `4` pre-scale `fmul`, **`0` inner `fmul`**, `8` 4-reg `tbl`, **`0` spills**, `0` callee-save, **`0-ULP` bit-exact** (non-FTZ subnormal FP16), **`906,876` cached Q4 rows in `64 MiB` (`1.865×` denser** than `486,296` `I8` rows, `62` rows/4K super-page, `0%` straddle).
- **Standalone Android App Repo Decoupled:** [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) (`cb71425`, green CI) live with `25/25` unit tests, 16 KB `zipalign -c -P 16 4` PASS, 1-tap `Compact (~21 GB)` vs `Max Intel (~32 GB)` Engram onboarding, and SHA-256-pinned `ENGINE_VERSION.json`. Pure-engine release stager explicitly excludes `android/`.

---

## 2. Harmony Quant v4 (4-Code Champion + `AlphaCentauri` + `Q4E2` Engram) Status

- **`A100` 4-Code `{t2, t2p5, t3, t4}` `Qwen4-35B-A3B` Champion (`10.54 GiB` → `10.28 GiB` w/ `p12`):**
  - Allocation: `t2: 16,141`, `t2p5: 3,476`, `t3: 840`, `t4: 637` (pre-AlphaCentauri base, beating 3-code `{t2, t4}` base `0.1152 / 0.1574` across every metric):
  - **Equal-Domain Macro KL `0.11002`**, **Pooled KL `0.14998`**, **Top-1 `89.81%`** (`Code 94.3%`, `Agentic 94.4%`, `Parallel Tools 97.8%`, `+1.95%` PPL).
- **`G4` `AlphaCentauri` Distillation (`+0 B` RAM):** **`−6.06%` `val_fwd`**, **`−6.78%` `val_rev`**, **`−21.6%` `hc_flips`**.
- **Hardware-Specific Quantized Engram — Real-Data `A100` `16×2048` (`18,809` scored tokens, `524K` active rows) 40-Layer Ceiling (`hw_quant/engram/` + `src/engram_neon.S`):**
  - **`ENGRAM_PAGE4K_I8` (`engram_page4k_i8.q4e2`, `21.14 GB` — Max Intelligence):** `0.64%` rel L2 / `43.9 dB` SQNR, **`0.0104` Macro KL / `0.0131` Pooled KL**, **`96.02%` Top-1**, `4/11,573` HC flips, `486,296` rows in `64 MiB` cache (`C11 == Python` `max_abs = 0.0`).
  - **`ENGRAM_PAGE4K_Q4` (`engram_page4k_q4.q4e2`, `10.57 GB` empirical `Lloyd-4` — Compact / 2× Faster Download):** packed `10,570,530,816 B`, `payload_sha256 5e228f88...`, `gcc:PASS max_abs=0.0`, `9.32%` rel L2 / `20.6 dB` SQNR, **`0.0151` Macro KL / `0.0192` Pooled KL**, **`95.49%` Top-1**, `3/11,573` HC flips, `1.87×` denser `906,876`-row `64 MiB` CLOCK cache, bare-metal NEON `0-ULP` bit-exact.

---

## 3. Immediate Next Queue (Post `v0.4.0-arm24a` Push)

1. **Publish `v0.4.0-arm24a` pure-engine release & pin in [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android):** Apply `stage_github_release.py`, tag `v0.4.0-arm24a` (`arm24a_fitq4code_{v81,v79}.so` + `libharmony_engine.so`), and update `ENGINE_VERSION.json` in `harmony-android`.
2. **Live `SM8850` A/B Verification (`arm24a` + 4-code `AlphaCentauri` `.q4rm`):** Run stock-clock `2,112 MHz` contention-normalized benchmark matrix (`q4_bench_norm.py`), then stage HF release bundle via `tools/build_hf_release_bundle.py` (aligned & `--selftest` verified with 10-key `ModelCatalog.kt` parity, Q4+I8 Engram, and `mirrors[]` allowlist).

## 4. Explicitly Held (Do NOT Execute Without Maintainer Approval)
- **Hugging Face release (`MidhatN/Qwen4-35B-A3B-HexagonV81`):** Upload held until maintainer explicitly approves (follow [`docs/HUGGINGFACE_POLICY.md`](docs/HUGGINGFACE_POLICY.md)).
- **Overclocking / thermal-ceiling sweeps:** Only after stock-clock frequency-, temperature-, and contention-normalized baselines are locked.
