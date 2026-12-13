# Beyond-DDR Speculative Decoding + Hexagon v81 / Oryon v3 `i8mm` / Adreno 840v2 `dp4a` Primary-Source Delta (Dec 9–12, 2026)

> **Date:** 2026-12-12 | **Delta Window:** Dec 8–12, 2026 live primary-source audit (Hugging Face API, GitHub API/raw source, `llvm/llvm-project`, `ggml-org/llama.cpp`, `ikawrakow/ik_llama.cpp`, `vllm-project/vllm`, `sgl-project/{sglang,SpecForge}`, `simplexai-labs/PolyStrata`, `export.arxiv.org`).
> **Target Silicon:** Redmagic 11 Pro (`SM8850` / Snapdragon 8 Elite Gen 5: Hexagon `v81` `8×` HVX + Deep-HMX `~55 TOPS` INT8 / `27.4 TFLOPS` FP16 + `8 MiB` VTCM + `62.5–75.4 GB/s` uDMA; Oryon `v3` `2P@4.61 GHz + 6p@3.63 GHz` ARMv8.4/v9.3 `i8mm` + `dotprod`; Adreno `840v2` `18 MB` HPM + OpenCL `dp4a`).
> **License Rule:** Clean-room `Apache-2.0` / `MIT` ONLY. Non-OSI licenses (`eagle-hq/EAGLE-4`, `aktor-lab/...` `license:other`) are explicitly excluded from code/weight reuse. **Zero ADB calls, zero code edits.**

---

## Executive TL;DR — Top 8 Immediate Actionables (Dec 12, 2026)

1. **🚨 Live `HEXAGON_Tools 21.0.04` `qf32` Branch PHI Miscompile ([`llama.cpp#34016`](https://github.com/ggml-org/llama.cpp/pull/34016), Dec 8):** Holding an `HVX_Vector` in `qf32` across an `if/else` branch makes `hexagon-clang 21.0.04` emit `vadd(v.sf, v.sf)` on raw unconverted `qf32` bits (`~1e31`/`NaN` corruption — hit `Qwen4-35B-A3B-mmproj-F16`!). **Mandatory audit across Harmony `dsp/`:** always convert `qf32 → sf` (`Q6_Vsf_equals_Vqf32`) *before* any branch!
2. **🚨 Two Live Upstream LLVM Hexagon Packetizer Bugs (`2026-12-11/12`):** [`llvm#251718`](https://github.com/llvm/llvm-project/pull/251718) (co-packetizing conditional + unconditional dead defs → illegal parse bits `<unknown>`) and [`llvm#251124`](https://github.com/llvm/llvm-project/pull/251124) (load leaving packet keeps post-incremented offset → wrong address!). Hand-scheduled `.S` inner loops (`hvx_fitq_v81.S`, `hmx_gemm_v81.S`) + `check_asm.py` remain strictly mandatory.
3. **`HiDraft` ([`arXiv:2612.14420`](https://arxiv.org/abs/2612.14420), `2026-12-09`, Training-Free, Lossless):** Fixes `DFlash2`'s **`−43%` long-context acceptance collapse at 256K** by letting the target's sparse attention (Qwen4's native QSA `top-512` blocks!) select distant draft KV pages fetched during target verification — lifting **`DFlash2` speedup `2.82× → 4.04×`** (`2.6×` over SWA)! Pairs directly with `BasinKV-QSA`.
4. **Target-Calibrated `DFlash2` Quantization (`toriset`, `Apache-2.0`, `2026-12-11`):** Quantizing `DFlash2` using Hessians captured **while drafting against the quantized `V3`/`V4` target's actual tapped hidden states** changed `138/219` tensors vs naive BF16 conversion! **GO** for Harmony's next `.q4d` build.
5. **Two Instant Spec-Decode & QSA Bugs/Wins Merged `2026-12-12` (`MIT`):**
   - [`ik_llama.cpp#3149`](https://github.com/ikawrakow/ik_llama.cpp/pull/3149): **NEVER restore RNG sampler state on hybrid/recurrent draft rejection** (reuses identical random draws at `T > 0`!) — restore *only* model state (GDN/KV/PLE conv).
   - [`ik_llama.cpp#3128`](https://github.com/ikawrakow/ik_llama.cpp/pull/3128): Run QSA `top_k(512)` **directly on the `4×`-compressed block scores** (contiguous KV → `j/4` block mapping) instead of expanding to `2,051` entries — **`+24%` TG / `+17%` PP @ 32K** on `Qwen4-35B-A3B`!
   - [`vllm#72629`](https://github.com/vllm-project/vllm/pull/72629): Do **NOT** allocate `num_speculative_tokens` extra state blocks for `PLE` `conv1d` (single widened rolling conv state shifted by `num_accepted`).
6. **INT8 Deep-HMX (`~55 TOPS`) Gold Standard Verified in `ggml-hexagon` (`MIT`, Dec 12):** Upstream [`hmx-w8a8-utils.h`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-w8a8-utils.h) + [`hmx-mm-w8a8-kernels.h`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-mm-w8a8-kernels.h) + [`llama.cpp#34467`](https://github.com/ggml-org/llama.cpp/pull/34467) prove exact **column-L1 dynamic shift + half-ULP `zp=128` hardware bias** (0 overflow, 0 negative bias), **Rudin-Shapiro-32 FWHT** (`max|H_32(D)|=8` vs `32`), **5-stage `vshuffvdd` `32×64` transpose** (no `vscatter` stall), and fused **`MUL_MAT_NX_GLU`** in VTCM.
7. **Hermes Oryon `v3` `i8mm` (`smmla`) PR Review Traps:** `smmla` (`[2×8]×[8×2]→[2×2]`, `32 MAC/insn`) **loses to `sdot` on `M=1`** if it pays `4× vzip` marshaling without `2`-row pairing; MUST check `vcvtaq_s32_f32` + `[-127, 127]` rounding parity (`#208`), `uzp1.2d`/`uzp2.2d` output unpack, `HWCAP2_I8MM` guard, and `6T` (`[2..7]` / `[0..5]`) prime-weighted split (never `8T` spin cliff!).
8. **Hermes Adreno `840v2` `dp4a` PR Review Traps:** Verify **`cl_khr_integer_dot_product`** (`dot_acc_sat_4x8packed_ss_int`) vs `cl_qcom_dot_product8` feature gate, **`qcom_reqd_sub_group_size("half")`** (`wave=64`) + `qcom_wave_pair_mode(1)`, **TWO `CLK_LOCAL_MEM_FENCE` barriers** with ZERO early `return` before barrier (`llama.cpp#34260`), LDS `+1` padding if column-strided, **no in-place aliased GLU fusion** (`#34337`), `uint` (not `ushort`) MoE indices (`#34505`), **pinning Adreno submission thread off slow CPU cores** (`#26437` — caught `68 ms` enqueue stall vs `45 ms` GPU time on Adreno 850!), and **KGSL `< 200–500 ms` slice + `clFlush()`** (`2,000 ms` hard watchdog, `#306`).

---

## 1. Beyond-DDR Speculative Decoding for `Qwen4-35B-A3B` (Dec 9–12, 2026 Delta)

### 1.1 Hugging Face `Qwen4-35B-A3B` Drafter Ecosystem (Live 2026-12-12)

| Checkpoint / Repo | Updated | Downloads | License | Architecture / Key Delta | Harmony Verdict |
| :--- | :---: | ---: | :---: | :--- | :---: |
| [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `2026-12-07` | **`193,722`** *(up from `69.5K` Dec 8!)* | `Apache-2.0` | Canonical SFT `DFlash2` (`395.2M`, `5× SWA 2048`, taps `[19,23,27,31,35]`, pooled greedy `AL=4.664`). Still #1. | **GO (Primary)** |
| [`toriset/Qwen4-35B-A3B-DFlash2-EXL3-6.0bpw`](https://huggingface.co/toriset/Qwen4-35B-A3B-DFlash2-EXL3-6.0bpw) | `2026-12-11` | `67` | `Apache-2.0` | **Key method:** Hooks drafter `Linear` Hessians **live while drafting against the 2.0-bpw quantized target's taps** (`92,916` tok, `138/219` tensors differ vs v1!). Keeps `127.1M` selector codebooks FP16. | **GO (Adopt live-target Hessian calibration for `.q4d`!)** |
| [`san-digital/Qwen4-35B-A3B-tokspur-DFlash2`](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2) | `2026-12-12` | `1,161` | `Apache-2.0` | Fine-tune of `Chris0105/Qwen4-35B-A3B-Loop-DFlash2` (`790 MB` BF16 / `431 MB` `Q8_0`); claims `8.1×` on M5 Max (`484/484` greedy exact across 11 tests). | **TEST-CEILING-FIRST** (compare `AL` vs `RadixArk` on `V3`/`V4`) |
| [`audreyt/Qwen4-35B-A3B-DFlash2-r12`](https://huggingface.co/audreyt/Qwen4-35B-A3B-DFlash2-r12) | `2026-12-12` | New | `Apache-2.0` | Fine-tune from `incoai/Qwen4-35B-A3B-DFlash2` long-context fine-tune (only `78` tensors / `267.5M` trained; selector frozen). | **Track `incoai` long-ctx base** |
| [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) + [`Sylvan820/sglang-dmtp`](https://github.com/Sylvan820/sglang-dmtp) | `2026-12-04` / `12-11` | `2,562` / `156★` | `Apache-2.0` | Still CPT-only (macro `AL=3.55`); repo Dec 11 push only carried Dec 8 FP8 snapshot parity fixes (`8440eb5d`). | **HOLD** until SFT checkpoint drops |
| **`DFlash3`** (`z-lab/dflash` `★6,307`, `MIT`) | `2026-12-02` | — | `MIT` | **NOT RELEASED as of `2026-12-12`** (HF `dflash3` still returns only 0-dl `zeng164/zeng_dflash3_SpecPilot`). | **N/A** |
| [`sgl-project/SpecForge`](https://github.com/sgl-project/SpecForge) (`★1,322`) | `2026-12-12` | — | `MIT` | Actively merging `v4.1` **`DSpark`** (`#1329` `context_window` + confidence head bias, `#1328` attention). | **Track `DSpark` for `Qwen4`** |
| *Excluded:* `eagle-hq/EAGLE-4`, `aktor-lab/...-FITQ-6.00bpw` | `12-04` / `12-12` | — | **Non-OSI** (`NOASSERTION` / `other`) | Explicitly excluded per Apache-2.0/MIT clean-room policy (no `Qwen4` EAGLE-4 checkpoint exists anyway). | **NO-GO (License)** |

### 1.2 Brand-New Dec 8–12 Papers & Production PRs Mapped to Harmony

- **`HiDraft` ([`arXiv:2612.14420v1`](https://arxiv.org/abs/2612.14420), `2026-12-09`, [`github.com/sharar-project/HiDraft`](https://github.com/sharar-project/HiDraft)):**
  - *Problem:* Sliding-window drafters like `RadixArk/Dflash2` (`SWA=2048`) cannot see tokens beyond 2K; `AL` collapses by **up to `−43%` at 256K**.
  - *Mechanism (training-free, 100% lossless):* On every verification pass, the target model's sparse attention selects distant context pages; a hierarchical drafter KV keeps unselected pages in host DRAM (`5,120 B/tok` BF16 = `1.25 GiB` @ 256K, or `~320 MiB` in `Q4_0`) and prefetches selected pages **while target verification runs**.
  - *Measured result:* Across 11 drafter-target pairs, up to **`2.6×` faster than SWA** and lifts mean **`DFlash2` speedup `2.82× → 4.04×`** (plus `+45%` on `DSpark` @ 256K).
  - *Harmony Extrapolation (`GO — P1 w/ BasinKV-QSA`):* When Harmony runs `> 4K` context, Qwen4's native QSA indexer *already* emits `top-512` 4-token block IDs! Reusing those exact block IDs to page `DFlash2`'s distant draft KV keeps `DFlash2` `AL` flat past 2K at `< 10 MiB` active draft KV!
- **`The Budget Decides the Drafter` ([`arXiv:2612.04869v1`](https://arxiv.org/abs/2612.04869), `2026-12-03`) & [`vllm#73762`](https://github.com/vllm-project/vllm/pull/73762) (Dec 12):**
  - Proves a tree of $B$ nodes accepts $\approx \log B / C_T(q)$ tokens, and optimal **draft temperature/sharpness** $q(x)^\gamma$ is **higher (sharper) for `8`-token chains than for wide trees** (miscalibration wastes `3–7%` extra target calls!).
  - *Harmony Extrapolation (`GO — P1`):* Expose `--draft-temp-scale` (default sharper on `DFlash2` chain / `MTP` when `T > 0`); zero compute cost!
- **`How Predictable Is Expert Routing in MoE Models?` ([`arXiv:2612.13265v1`](https://arxiv.org/abs/2612.13265), `2026-12-08`):**
  - Across 16 MoE models: `~90%` of expert activation is predictable 1 step ahead (dropping to `~18%` at step `+64`), trained predictors recover `~50%` of next-step predictability, yielding **`12–14%` modeled decode savings** over slow links — sets the realistic ceiling for `UFS 4.1` prefetch on `V3_iq_13g` / `V3_max_17g` (confirming why `100%` RAM-fit `FITQ`/`FNT-i8` beats prefetch!).
- **`Spancast` ([`arXiv:2612.05048v1`](https://arxiv.org/abs/2612.05048), `2026-12-03`) & `LoopSeer` ([`arXiv:2612.10513v1`](https://arxiv.org/abs/2612.10513), `2026-12-07`):**
  - `LoopSeer` locks a hardware-matched expert-bandwidth tree budget and enforces **root-to-node causal short-conv paths** to prevent sibling corruption in flat tree buffers — critical rule if Harmony adds `Arbora`/`tree8` verification on Qwen4's **30 GDN conv1d + 1 PLE conv1d** layers!
- **Upstream Production PRs (`2026-12-11/12`, `Apache-2.0`/`MIT`):**
  - **[`vllm#73223`](https://github.com/vllm-project/vllm/pull/73223) & [`#73225`](https://github.com/vllm-project/vllm/pull/73225):** Replace 1D verify cost with **2D `(context/batch × draft_width)` live cost** + `skip_drafts` bypass gate + **ancestor-closed adaptive tree verification** (prevents `−17%` to `−25%` fixed-tree regression and fixes unreachable-subtree rejection mislabeling!). Direct roadmap for Harmony's `--hybrid-spec` EMA model.
  - **[`vllm#72629`](https://github.com/vllm-project/vllm/pull/72629) (`Qwen4Exp`):** Do **NOT** reserve `num_speculative_tokens` extra state blocks for `PLE` `conv1d` — keep one running conv state shifted by `num_accepted_tokens`.
  - **[`ik_llama.cpp#3149`](https://github.com/ikawrakow/ik_llama.cpp/pull/3149) (`merged 2026-12-12`):** **Fix hybrid/recurrent RNG rollback bug** (never rewind sampler RNG on draft rejection!) + lazy pending MTP sampling.
  - **[`ik_llama.cpp#3128`](https://github.com/ikawrakow/ik_llama.cpp/pull/3128) (`merged 2026-12-12`):** Contiguous QSA KV lets `top_k(512)` run directly on `4×`-compressed block scores (**`+24%` TG / `+17%` PP @ 32K** on `Qwen4-35B-A3B`!).
  - **[`PolyStrata#675`](https://github.com/simplexai-labs/PolyStrata/pull/675) & commit `88dcc0ab` (Dec 12):** Guard `poly_route_256_t` against `+inf/NaN` router logits; fixed `DFlash2` L36 event race. **`catonooka/nefon` `901210e3` (Dec 11):** `--no-ngram-draft` flag for deterministic greedy parity.

---

## 2. Hexagon `v81` (`SM8850`) Bare-Metal Assembly, LLVM 21/22 Errata & INT8 Deep-HMX (`~55 TOPS`)

### 2.1 Live LLVM 21 / Upstream Hexagon Errata & Codegen Traps (Verified Dec 7–12, 2026)

| Source / Commit | Date | Exact Bug / Hazard | Mandatory Guardrail for Harmony `dsp/` |
| :--- | :---: | :--- | :--- |
| **[`llama.cpp#34016`](https://github.com/ggml-org/llama.cpp/pull/34016)** (`aa16847d7c`) | `2026-12-08` | **`HEXAGON_Tools 21.0.04` `qf32` branch PHI miscompile** at `-O2`/`-O3`: holding a vector in `qf32` across `if (nloe >= 32)` caused `hexagon-clang` to emit `vadd(v.sf, v.sf)` on raw `qf32` bits → `~1e31`/`NaN` corruption (hit `Qwen4-35B-A3B-mmproj-F16`!). | **AUDIT NOW:** Always convert `Q6_Vsf_equals_Vqf32` *unconditionally before* any branch/merge! Never pass `qf32` across PHI nodes. |
| **[`llvm#251718`](https://github.com/llvm/llvm-project/pull/251718)** | `2026-12-12` | Packetizer `hasDeadDependence()` co-packetized predicated (`if (p0.new) r0 = ...`) + unconditional dead defs of the same register → illegal parse bits (`<unknown>`). | Inspect `hexagon-objdump` via `tests/check_asm.py` for `<unknown>` / duplicate register defs in any C-compiled hot loop. |
| **[`llvm#251124`](https://github.com/llvm/llvm-project/pull/251124)** (`0ce2d14e61`) | `2026-12-11` | Packetizer added post-increment offset to a load to pack it, then moved the load to a new packet when a constant extender didn't fit — **without restoring the offset** (silent wrong address!). | Prefer explicit `.S` assembly for inner GEMM/FITQ/trellis loops; keep `check_asm.py` regression gate strict. |
| **[`llvm#250459`](https://github.com/llvm/llvm-project/pull/250459)** (`947ade710d`) | `2026-12-10` | `select + fcmp` folded to `sfmin/sfmax` without `nnan` dropped IEEE NaN semantics. | Do not rely on `sfmin/sfmax` NaN propagation in router/softmax without explicit guard. |
| **[`llvm#251603`](https://github.com/llvm/llvm-project/pull/251603)** (`e39a6c65ce`) | `2026-12-12` | Every constant-extended insn (`##sym`) consumes 2 of 4 packet words; two extended loads fill an entire packet alone. | Hoist shared base pointer (`r0 = ##table`) outside `.S` loops so loads stay 1-word and co-packetize with ALU/HVX. |
| **[`llvm#250779`](https://github.com/llvm/llvm-project/pull/250779)** (`0c2a9338e0`) | `2026-12-11` | Loop-carried accumulator recurrence (`Rx += mpyi(...)`) limits II above `ResMII`; splitting accumulators hits `ResMII`. | Use `2–4` independent `vrmpy` / `vmpyi` accumulators in `.S` inner loops (`hvx_fitq_v81.S`, `hvx_dequant_iq.S`). |
| **[`llvm#251177`](https://github.com/llvm/llvm-project/pull/251177)** & [`HexagonHazardRecognizer.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/Hexagon/HexagonHazardRecognizer.cpp) | `2026-12-12` | Upstream LLVM landing remaining HMX insns (`v73..v85`, `:2x` / `:2x1` parser fix); DFA hazard recognizer enforces **`mustWaitForHMXPartner()`** (strict `activation`+`weight` co-scheduling) & `.cur` same-packet hazard! | In hand-written HMX inline asm, keep `activation` + `weight` pairs inside the exact same `{ ... }` VLIW packet (as in `hmx-utils.h:L378-393`). |

### 2.2 INT8 Deep-HMX (`~55 TOPS`) & HVX Production Techniques (`ggml-hexagon` MIT, Dec 12, 2026)

Extracted directly from `ggml-org/llama.cpp` `ggml/src/ggml-hexagon/htp/` (commits [`65c49a2e`](https://github.com/ggml-org/llama.cpp/pull/34467), [`8b802390`](https://github.com/ggml-org/llama.cpp/pull/34453), [`1f48d0c2`](https://github.com/ggml-org/llama.cpp/pull/34443) — ALL merged `2026-12-12`!):
1. **Exact INT8 Deep-HMX 64C Packet Encoding (`hmx-utils.h:L371-425`):**
   - `activation.ub = mxmem(act, act_rt):deep[:cm]` + `weight.b = mxmem(wt, wt_rt):deep` computes `u8 (zp=128) × s8 → i32` at 64 channels deep (`~55 TOPS` @ `1,785 MHz`!), paired with `HMX_SWAPACC()`, `hmx_load_bias_bank(addr, bank)`, `HMX_CVT_UH_ACC_2X1(ctrl)`, and `HMX_STORE_CVT_{SM,CM}`.
2. **Overflow-Free, Zero-Bias Dynamic Shift + `zp=128` Hardware Bias (`hmx-w8a8-utils.h:L400-451`):**
   - Tracks per-column $L_1$ weight norm `v_l1_w` and column sum `v_sum_w`, computes exact shift $p = \max(0, 17 - \mathrm{clz}(128 \cdot \text{v\_l1\_w}))$ via `Q6_Vuw_vcl0_Vuw`, and packs **both half-ULP rounding AND `-128 * sum_w` cancellation** into the HMX bias bank:
     `v_ib = (32768 << p) + ((1 << p) >> 1) - (v_sum_w << 7)` (and multiplies `dst_scales` by `2^p`). Eliminates saturation overflow AND negative truncation bias at **0 extra cycles**!
3. **Rudin-Shapiro-32 Sign Sequence (`hmx-mm-w8a8-kernels.h:L545-582`):**
   - For `FWHT-32` before INT8 HMX, Rudin-Shapiro-32 caps peak DC amplification at $\max |H_{32}(D)| = 8$ (vs `32` for all-`+1`), preventing INT8 clipping on one-sided activations (like SiLU outputs).
4. **5-Stage `vshuffvdd` `32×64` Transpose (`hmx-utils.h:L1263-1285`) & `1-vec` `v81+` Software Pipelining (`matmul-ops.c:L325`):**
   - When 128B-aligned, replaces VTCM `vscatter` (`hvx_gather_sync` stall!) with 5-stage `vshuff` (`-4, -8, -16, -32, -64`) into two contiguous `32×32` HMX tiles; `matmul-ops.c:L325` notes `1-vec` loops enable LLVM `v81+` software pipelining.
5. **Fused `NORM + GLU + MUL_MAT_NX` (`#34467`) + Clean `prolog | loop | epilog` `dma_pipe` (`#34443`):**
   - Single HMX-W8A8 dispatch for MoE `gate+up+SwiGLU` directly inside VTCM (`hmx_w8a8_mm_nx_glu_2d`), eliminating DDR activation bounce.
6. **Live `SM8850` Mobile NPU Papers (Nov 2026):**
   - **`MixFold` ([`arXiv:2611.26976v3`](https://arxiv.org/abs/2611.26976), live on `SM8850` Hexagon NPU):** Tile-aligned output-channel mixed 2b/3b native integer ops without widening → **`1.16–1.41×` faster** & **`1.5–4.3×` more tok/J** than `llama.cpp` Hexagon (validates Harmony's `FITQ` `t2`/`t4` tile-aligned design!).
   - **`TileWeave` ([`arXiv:2611.00408v1`](https://arxiv.org/abs/2611.00408), live on `SM8750` & `SM8850`):** Routes high-reuse sparse prefill blocks to Hexagon NPU and low-reuse blocks to Adreno GPU → **`1.35–3.23×` faster** 1K–16K prefill.

---

## 3. Oryon `v3` (`i8mm` `smmla`) & Adreno `840v2` (`dp4a`) Silicon Traps — PR Review Checklist for Hermes

### 3.1 ARMv8.4 / ARMv9.3 Oryon `v3` (`i8mm` `smmla` / `usmmla` vs `sdot`) Review Checklist

Grounded in `ggml-org/llama.cpp` [`ggml-cpu/arch/arm/quants.c`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/arm/quants.c) (`L377–387, L652–691, L2889–2896`) & [`repack.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/arm/repack.cpp) (`L3403–3556`):

| Check # | Silicon Trap / Best Practice | What to Verify in Hermes's `i8mm` PR |
| :-: | :--- | :--- |
| **1** | **`smmla` `M=1` Waste & `vzip` Marshal Tax:** `smmla vd.4s, vn.16b, vm.16b` computes `[2×8] × [8×2] → [2×2]` (`32 MAC/insn` = `2×` `sdot`). Without pre-packed `2×8` interleaves, `quants.c:L377-380` spends **`4× vzip1q/2q_s64`** per 32 weights! At `M=1`, half the `2×2` tile is wasted unless pairing `2` output rows × `2` K-halves (or using `sdot` for `M=1` and `smmla` for `M >= 2`). | Check whether `M=1` decode actually beats `sdot` on real `V3`/`V4` Tier-2 experts (`Rule #1`) or if `smmla` should be gated to `M >= 2` (verify/prefill/2-row packed)! |
| **2** | **`[c00, c01, c10, c11]` Output Unpack & Exact DSP Rounding Parity (`#208`):** `repack.cpp:L3469-3471` unpacks two `smmla` accumulators via `uzp1.2d`/`uzp2.2d`. Activation quantization MUST use **`vcvtaq_s32_f32` + explicit `[-127, 127]` clamp** (round-half-away-from-zero, NEVER `vcvtnq_s32_f32`!), and FP32 expert reduction order MUST be strictly deterministic (static strided, no atomic work-steal). | Verify bit-exact parity (`rollback_exact=true`, `max_diff=0` on `hybrid-cpu`) vs DSP `q4_quantize_q8_g64_ref` and `host-ref`! |
| **3** | **Unsigned vs Signed (`usmmla` vs `smmla`) & Int32 Accumulator Range:** Unsigned 4-bit nibbles (`0..15`) work natively with `usmmla` (`u8 × s8`) + single `-8 * sum_a` block correction, OR pre-centered signed `s8` with `smmla`. Check group-64 / superblock `int32` bounds (`256 × 127 × 127 = 4.13M << 2^31`). | Confirm zero sign-extension bug between `int8` / `uint8` lanes and zero overflow at `K=2048`. |
| **4** | **Build Portability & `SIGILL` Guard:** Android NDK r29 requires `-march=armv8.4-a+dotprod+i8mm` (or `__attribute__((target("arch=armv8.4-a+i8mm")))` / `.inst` encodings as in `repack.cpp:L3403`). | Confirm runtime `getauxval(AT_HWCAP2) & HWCAP2_I8MM` dispatch (with clean `sdot` fallback) so `host-ref` / older ARM64 binaries never `SIGILL` and `0` compiler warnings! |
| **5** | **`SM8850` `6T` Bandwidth & Thermal Asymmetry (`2P@4.61 + 6p@3.63 GHz`):** Solo `6T [2..7]` hits `72.98 GB/s` while `8T` hits a **`31.8 GB/s` spin cliff**; fixed equal row splits lose **`−22%`** to slow-core stragglers (`#207`). Also note `int3ks/BigMoeOnEdge-Snap` (`#306`) observed `[0..5]` runs cooler unplugged than prime cores. | Verify thread count stays `<= 6` (zero `8T` regression), check prime-weighted row split `[23, 23, 18.5×4]%` (`#207`), and verify `ldnp` non-temporal hints for cold weights (don't evict `24 MB` L2!). |

### 3.2 Adreno `840v2` (`dp4a`, `cl_qcom_dot_product8`, LDS `16×16`, KGSL Watchdog) Review Checklist

Grounded directly in `ggml-org/llama.cpp` [`gemm_noshuffle_q8_0_q8_1_dp4a.cl`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-opencl/kernels/gemm_noshuffle_q8_0_q8_1_dp4a.cl), [`gemm_noshuffle_q4_K_f32_tiled_dp4a.cl`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-opencl/kernels/gemm_noshuffle_q4_K_f32_tiled_dp4a.cl), and Dec 9–12 Adreno PRs (`#26437`, `#34260`, `#34312`, `#34337`, `#34448`, `#34505`):

| Check # | Silicon Trap / Best Practice | What to Verify in Hermes's Adreno `dp4a` PR |
| :-: | :--- | :--- |
| **1** | **Extension & Builtin Gate (`cl_khr_integer_dot_product` vs `cl_qcom_dot_product8`):** Modern Adreno 840 OpenCL 3.0 kernels in `llama.cpp` use **`#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable`** + **`dot_acc_sat_4x8packed_ss_int(uint, uint, int)`** (`gemm_noshuffle_q8_0_q8_1_dp4a.cl:L181-202`), checking `CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR`. Check runtime detection & clean fallback if `cl_qcom_dot_product8` or `cl_khr_integer_dot_product` is absent! | Confirm host queries `CL_DEVICE_EXTENSIONS` + `CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR` and never emits broken software fallback silently. |
| **2** | **Wave64 Subgroup Size & Wave-Pair Mode (`Adreno 840`):** `ggml-opencl.cpp:L737` sets **`adreno_wave_size = 64`** via **`__attribute__((qcom_reqd_sub_group_size("half")))`** (NEVER assume wave32!) and `gemm_noshuffle_q8_0_q8_1_dp4a.cl:L204` adds **`__attribute__((qcom_wave_pair_mode(1)))`** to maximize Adreno SP ALU utilization. | Verify local workgroup size is a multiple of `64` (`64` or `128`, NOT `16×16=256` with mismatched subgroup assumptions!), and verify register count stays low enough to avoid `E17` compiler crashes (`llama.cpp#34448`, Dec 12!). |
| **3** | **🚨 LDS `16×16` Bank Conflicts + Barrier Divergence (`llama.cpp#34260`, Dec 10!):** Power-of-2 `__local uint sh[16][16]` suffers multi-way bank conflicts on column reads unless either (a) padded **`[16][17]`** OR (b) accessed via **uniform wave-broadcast** (`sh_qa[t][u]` where all 64 lanes read the same `t,u` simultaneously, `gemm_noshuffle_q8_0_q8_1_dp4a.cl:L274`!). **MANDATORY:** Must have **TWO** `barrier(CLK_LOCAL_MEM_FENCE)` per `K`-loop (after load AND after compute!) AND **ZERO early `return` before any barrier** (clamp OOB rows to `0` and mask the final store, `L225`/`L282`!). | Audit EVERY `barrier()` path for divergent `if (row < M) return;` — guaranteed GPU hang / KGSL reset on non-multiple-of-64 dimensions! |
| **4** | **🚨 EAS Submission Thread Starvation (`llama.cpp#26437`, merged `2026-12-09`!):** Low-CPU GPU processes get parked by Android EAS onto slow cores; on Adreno 850, `clSetKernelArg` + `clEnqueueNDRangeKernel` stalled **`~68 ms/tok` vs `45 ms` GPU time** (`p50 1.4 ms` queue→submit stalls!). | Ensure Hermes keeps submission threads on fast cores (`sched_setaffinity` / `ADPF`) AND uses **`cl_qcom_recordable_queues`** (`~15–30 µs` replay vs `100.6 µs` noop RTT) to minimize per-op driver submissions! |
| **5** | **🚨 KGSL `2,000 ms` Watchdog + Memory Leaks (`#34312`) + Overlap/Index Bugs (`#34337`, `#34505`):** Default KGSL drawobj timeout is **`2,000 ms`** (`#306`). `llama.cpp#34337` (Dec 11) caught non-deterministic greedy output on Adreno 840 when fused GLU output aliased input; `#34505` (Dec 12) caught `ushort` MoE index overflow (`> 65,535`); `#34312` (Dec 10) caught **`334 MiB`** leaked Adreno staging buffers! | Verify every single OpenCL dispatch/recordable replay stays **`< 200–500 ms`**, calls `clFlush()`, avoids `CL_QUEUE_PRIORITY_HIGH_QCOM` on long compute, uses `uint` indices, forbids aliased in-place GLU fusion, and frees all temporary buffers (`0 MiB` RAM leak!). |
| **6** | **Full-System DDR Accounting (Rule #2):** Concurrent Adreno + cDSP `uDMA` shares the same LPDDR5X NoC (`68.26 < 75.36 GB/s` solo uDMA). | Keep Adreno `dp4a` **parked** during zero-miss `K=1..8` decode; unleash on **`27L` ViT Vision**, **`trio` cold-expert offload**, **`TileWeave` sparse prefill**, and **`18 MB` HPM-resident `BasinKV-QSA` (`11.8 MB`)**! |

---

## 4. Clean-Room Adoption Summary (`GO / TEST-CEILING-FIRST / NO-GO`)

| Item | License | Priority | Concrete Next Action |
| :--- | :---: | :---: | :--- |
| Audit Harmony `dsp/` for `qf32` across branches (`llama.cpp#34016`) + router `NaN/+inf` (`PolyStrata#675`) + RNG non-rollback (`ik_llama.cpp#3149`) | MIT | **GO (P0 Safety)** | 10-min grep/code audit across `dsp/*.c` & `src/spec_decode.c`. |
| Compressed-block QSA `top_k(512)` without `4×` expansion (`ik_llama.cpp#3128`, `+24%` TG @ 32K) + no `PLE` conv spec blocks (`vllm#72629`) | MIT / Apache-2.0 | **GO (P0/P1)** | Apply directly to Harmony QSA indexer & spec state allocator. |
| Column-L1 dynamic shift + `zp=128` hardware bias (`hmx-w8a8-utils.h`) + `vshuffvdd` `32×64` transpose + Rudin-Shapiro-32 FWHT for INT8 Deep-HMX | MIT | **GO (P1 HMX)** | Upgrade Harmony's INT8 `Deep-HMX 64C` (`kernel_id=11`) prefill & verify path. |
| Live-target-tapped Hessian calibration for `.q4d` (`toriset`, Dec 11) + `--draft-temp-scale` (`arXiv:2612.04869`) + 2D live cost (`vllm#73223`) | Apache-2.0 | **GO (P1 Spec)** | Calibrate next `DFlash2` pack on quantized `V3`/`V4` hidden states; extend `--hybrid-spec`. |
| `HiDraft` (`arXiv:2612.14420`) paired with `BasinKV-QSA` (`11.8 MB` hot slab) + `TileWeave` (`2611.00408`) | Papers / Apache-2.0 | **GO (P2 Long-Ctx)** | Keeps `DFlash2` `AL` flat past 2K up to `256K` (`2.82× → 4.04×`). |
| `san-digital/Qwen4-35B-A3B-tokspur-DFlash2` vs `RadixArk/Dflash2` | Apache-2.0 | **TEST-CEILING-FIRST** | Measure greedy `AL` on real `V3`/`V4` coding + chat prompts before repacking. |
| `Piggy12/Qwen4-35B-A3B-dmtp` | Apache-2.0 | **HOLD** | Wait for SFT'd DMTP checkpoint (still CPT-only as of Dec 12). |
| `eagle-hq/EAGLE-4`, `aktor-lab/...-FITQ-6.00bpw`, `8T` Oryon decode, Adreno on zero-miss `K=1` decode | Non-OSI / Physics | **NO-GO** | License excluded or fails SM8850 bandwidth/spin-cliff physics. |

---

## 5. Verified Canonical Primary Sources (2026-12-12)

- **arXiv (7 verified via `export.arxiv.org`):**
  - `2612.14420` HiDraft — https://arxiv.org/abs/2612.14420 (code: https://github.com/sharar-project/HiDraft)
  - `2612.13265` How Predictable Is Expert Routing in MoE Models? — https://arxiv.org/abs/2612.13265
  - `2612.10513` LoopSeer — https://arxiv.org/abs/2612.10513
  - `2612.05048` Spancast (Native Draft Architectures) — https://arxiv.org/abs/2612.05048
  - `2612.04869` The Budget Decides the Drafter — https://arxiv.org/abs/2612.04869
  - `2611.26976` MixFold (`SM8850` Hexagon NPU) — https://arxiv.org/abs/2611.26976
  - `2611.00408` TileWeave (`SM8750`/`SM8850`) — https://arxiv.org/abs/2611.00408
- **LLVM Upstream Hexagon (`llvm/llvm-project`):**
  - https://github.com/llvm/llvm-project/pull/251177 (`Hexagon hmx part 2`)
  - https://github.com/llvm/llvm-project/pull/251718 (co-packetize conditional/unconditional def)
  - https://github.com/llvm/llvm-project/pull/251603 (extended memory pairs)
  - https://github.com/llvm/llvm-project/pull/251124 (restore offset when load leaves packet)
  - https://github.com/llvm/llvm-project/pull/250779 (accumulator variable expansion)
  - https://github.com/llvm/llvm-project/pull/250459 (`sfmin`/`sfmax` `nnan`)
  - https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/Hexagon/HexagonHazardRecognizer.cpp
- **`ggml-org/llama.cpp` (Hexagon, OpenCL Adreno, ARM `i8mm`):**
  - https://github.com/ggml-org/llama.cpp/pull/34016 (`qf32` branch PHI miscompile!)
  - https://github.com/ggml-org/llama.cpp/pull/34467 (`norm + glu + mm` HMX fusion) · https://github.com/ggml-org/llama.cpp/pull/34453 · https://github.com/ggml-org/llama.cpp/pull/34443
  - https://github.com/ggml-org/llama.cpp/pull/26437 (Adreno OpenCL submission thread EAS fix!)
  - https://github.com/ggml-org/llama.cpp/pull/34448 · https://github.com/ggml-org/llama.cpp/pull/34337 · https://github.com/ggml-org/llama.cpp/pull/34260 · https://github.com/ggml-org/llama.cpp/pull/34312 · https://github.com/ggml-org/llama.cpp/pull/34505
  - https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-utils.h
  - https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-w8a8-utils.h
  - https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-mm-w8a8-kernels.h
  - https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-opencl/kernels/gemm_noshuffle_q8_0_q8_1_dp4a.cl
  - https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/arm/quants.c
  - https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/arm/repack.cpp
- **Spec-Decode Engines & Hugging Face Drafters:**
  - https://github.com/ikawrakow/ik_llama.cpp/pull/3149 · https://github.com/ikawrakow/ik_llama.cpp/pull/3128
  - https://github.com/vllm-project/vllm/pull/73223 · https://github.com/vllm-project/vllm/pull/73225 · https://github.com/vllm-project/vllm/pull/72629 · https://github.com/vllm-project/vllm/pull/73762
  - https://github.com/sgl-project/SpecForge · https://github.com/Sylvan820/sglang-dmtp · https://github.com/simplexai-labs/PolyStrata/pull/675 · https://github.com/catonooka/nefon
  - https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 · https://huggingface.co/toriset/Qwen4-35B-A3B-DFlash2-EXL3-6.0bpw · https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2 · https://huggingface.co/audreyt/Qwen4-35B-A3B-DFlash2-r12 · https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp
