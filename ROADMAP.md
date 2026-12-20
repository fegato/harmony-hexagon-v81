<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Roadmap — Engineering Master Plan & `v2.1` / `V7` Continuation

> **Single Source of Truth:** [`README.md`](README.md) · **Verification Boundary:** [`TRUST.md`](TRUST.md) · **3-Pillar Ecosystem:** **Engine:** [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81) (**Engine `v2.0.0`**) · **Android App:** [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) (`400/400` Play + `400/400` Sideload PASS) · **Model Hub:** [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81)  
> **Agent & Contributor Rules:** [`AGENTS.md`](AGENTS.md) · **Live Checkpoint:** [`HANDOFF.md`](HANDOFF.md) · **Workflow & Licensing:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · **HF Release Policy:** [`docs/HUGGINGFACE_POLICY.md`](docs/HUGGINGFACE_POLICY.md) · **Errata:** [`BUGS_AND_SILICON_ERRATA.md`](BUGS_AND_SILICON_ERRATA.md) · **Rejected Ideas:** [`docs/NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md)  
> **Honesty Rule:** Every *measured* number below is tagged as live `SM8850` silicon, live Android 16 `untrusted_app` APK, offline `hexagon-sim`, or `A100` / Blackwell `G4` eval. Every forward speed/latency figure in `v2.1` / `V7` is an **engineering target or roofline hypothesis**, never a claimed benchmark.

---

## 1. End-to-End Progression

```mermaid
flowchart LR
    V1["v1 / v2 TILE32\n40-bit dma40, 0-RAM Engram\nKLD 0.065 (W4_max_v2)\nDONE"]
    V3["v3 / v3.5 FNT-i8 + Vision\n20.3 zm, 421ms ADPF ViT\nDONE"]
    V4["v4 FITQ 1.0 + v1.0.0\n4-code 0.1100 Macro KL\n151.9 tok/s Solo NPU\nDONE"]
    V20["Engine v2.0.0 (4 LOCKED PILLARS)\nLLM: 390-397 r / 46.2 zm (V5-A)\nImage: 13.04s FLUX.2 / 42.17s Ming\nOCR: 199 KB .so / 216ms / 0.00% CER\nTier-1 v81+v79 + TRUST.md\nDONE"]
    V21["v2.1 / V7 Roadmap (NEXT)\nHMX OCR, 32K-64K Lossless Draft\nAndroid LSC+FusedSearch, Waraqa #21-26\nV7 Delta-KL + 0B Recalib, ASan/Fuzz/CBMC\nPLANNED"]

    V1 --> V3 --> V4 --> V20 --> V21
```

---

## 2. Completed Milestones (`v1` -> **Engine `v2.0.0` Locked**)

| Generation / Milestone | Key Files in Repo | Verified Outcome | Status |
| :--- | :--- | :--- | :---: |
| **Foundation & Hardware Gate** | `probe/`, `include/q4_format.h`, `include/q4_ipc.h`, `BUGS_AND_SILICON_ERRATA.md` | Verified `SM8850` Hexagon `v81` (`8.00 MiB` VTCM, `27.41 TFLOPS` FP16 `:deep` HMX, `75.36 GB/s` solo `uDMA`, `62.46 GB/s` 40-bit `dma40`, `3.55 GB/s` UFS 4.1 `O_DIRECT`, `NG-ISA-11`, `NG-HW-VTCM-SCALAR`) | **DONE** |
| **Zero-RAM 20.48B Engram + Core `Qwen4-35B-A3B` Runtime** | `src/engram_ufs.c`, `src/engram_neon.S`, `dsp/q4_engine.c`, `dsp/deltanet_hmx.c`, `dsp/qsa_attn.c`, `src/kv_spill.c`, `src/http_server.c`, `web/index.html` | Full 40L `Qwen4-35B-A3B` (`30` GDN FP32 `S` + `10` QSA `K8V4_G64` + `4`-stream HC) + `Q4E2` `I8`/`Q4_LLOYD` 4K super-page Engram (`0-ULP` NEON `src/engram_neon.S`) + embedded `127.0.0.1:8080` SSE server & `logprobs` | **DONE** |
| **Harmony `v1` / `v2` / `v3` / `v4` (`TILE32` -> `FNT-i8` -> `FITQ 1.0`) & `v1.0.0`** | `hw_quant/v3/`, `hw_quant/v4/`, `dsp/asm/*.S`, `src/vision_enc.c`, `tools/` | `V4` 4-code Champion (`0.11002` Macro KL, `89.81%` Top-1) + `G4` AlphaCentauri (`-6.06% val_fwd`), 27L `Q8_0` ViT (`421 ms` ADPF `i8mm`), `.q4state` v2 UFS resume (`0.60 s`), `K=8` Spine-Tree speculation, `v1.0.0-arm32c` `151.89 tok/s` Solo NPU | **DONE** |
| **Engine `v2.0.0` Pillar 1 — Bare-Metal Hexagon `v81`/`v79` + Adreno OpenCL Image Engine** | `dsp_img/`, `src_img/`, `include/q4_img_format.h`, `hw_quant/image/` | **Live `SM8850` silicon:** `FLUX.2-klein-4B` (`4` steps, `512×512`) = **`13.04 s`** (**`30.05×`**), `Ming-Image-0.2-Design` (`12` steps, `512×512`) = **`42.17 s`** (**`9.29×`**), zero-OOM `Qwen4` suspend/resume handoff, `16 KB` `PT_LOAD 0x4000` `libharmony_image_engine.so` (`6` frozen JNI exports), `test_img_kernels` `v81`+`v79` `fails=0` | **DONE (`v2.0.0`)** |
| **Engine `v2.0.0` Pillar 2 — Bare-Metal ARM64 `I8MM`/`SDOT` Waraqa v1 Arabic OCR** | `src_ocr/`, `src_ocr/asm/ocr_gemm_aarch64.S`, `hw_quant/ocr/` | **`199 KB`** `libharmony_ocr_engine.so` (`16 SMMLA` + `16 SDOT` + `32` ARMv8-A HW `SHA-256`, `0` external deps, `0` relocations, `AAPCS64` leaf PASS, `16 KB` `PT_LOAD`, `6` frozen JNI exports) + **`13.50 MB`** `waraqa_v1_q8.q4ocr` (**`0.00%` CER** on real Arabic book pages, `35/35` unit tests PASS): **`28.9 ms`** startup, **`216 ms`** real Arabic page, **`1.36 s`** full 30-line classical Arabic book page, **`< 30 MB` RAM** (zero `Qwen4` NPU unload), Day-One bundled + Hybrid Vision Auto-Grounding | **DONE (`v2.0.0`)** |
| **Engine `v2.0.0` Pillar 3 — `Qwen4-35B-A3B` Bare-Metal Hexagon `v81`/`v79` LLM Engine (Wave 3D+3E)** | `dsp/`, `src/`, `src/shaders/vk_pb_*`, `hw_quant/v5/`, `hw_quant/v6/` | **Live `SM8850` silicon (`0` scalar / `0` `tile32` fallbacks):** `V5-A` (currently shipped default) Solo NPU `P=2000` **`390–397 tok/s`** (`5.04–5.13 s`; **`436–478+ tok/s`** zero-wait NPU prefill compute), `hc` **`-302 ms`** (`1,441 -> 1,139 ms`), `qsa` **`-113 ms`** (`876 -> 763 ms`), `ple` **`-31 ms`**; `DFlash2` `K=8` Tree **`95%` (`AL=6.40`)** on 64t / **`85%` (`AL=6.40`)** on 128t, `hc` **`-35%/cyc`**, `W1_SIGN` uDMA `df2` **`-15%/cyc`**, `lm_head` **`21.2–21.6 ms/cyc`**, **`46.2 tok/s`** zero-miss (64t) / **`30.1 tok/s`** wall (**`37.5 tok/s`** zero-miss, 128t). *(`Harmony V6-B` Monotonic-Plus is in final build & live-silicon verification.)* | **DONE (`v2.0.0`)** |
| **Engine `v2.0.0` Pillar 4 — Tier-1 Flagship Matrix (`>= 12 GB` RAM) & Automated Verification Gate** | `TRUST.md`, `tests/run_v20_release_gate.py`, `tests/check_asm.py`, `docs/TIER1_ALL_DEVICES.md`, `docs/SUPPORTED_DEVICES_MATRIX.md` | Dual `v81` (`0x81`) + `v79` (`0x79`) skeletons supporting `SM8975`, `SM8950`, `SM8850`, `SM8845`, `SM8835`, `SM8750`, and forward-compatible `SM89xx`/`SM9xxx` flagships (`>= 12 GB` RAM); `1,312/1,312` host C11 + `35/35` OCR + `400/400` Play + `400/400` Sideload Android tests PASS; `FORBIDDEN_PERMS_COUNT=0`, `TRUST.md` boundary published | **DONE (`v2.0.0`)** |

---

## 3. `v2.1` / `V7` Roadmap (Next Active Frontier)

Every item below follows our **Real-Data Ceiling First** engineering discipline: verify theoretical & empirical ceilings on real model weights and traces before authoring custom kernels or shipping default changes.

| ID | Milestone | Priority | Target Subsystems | Technical Plan & Acceptance Gate |
| :--- | :--- | :---: | :--- | :--- |
| **V2.1-1** | **Hexagon `v81` HMX Waraqa OCR Backend** | `P0` | `src_ocr/`, `dsp_img/` or `dsp_ocr/` | Offload Waraqa v1 DBNet & 6L Reader Q8 GEMMs from ARM64 `SMMLA`/`SDOT` to Hexagon `v81` HMX while keeping RAM `< 30 MB`, zero `Qwen4` NPU contention/unload when idle, `0.00%` CER parity on real Arabic book pages, and `tests/check_asm.py` + `hexagon-sim` `fails=0`. |
| **V2.1-2** | **Draft LM-Head Vocabulary Pruning (`248K -> 32K–64K`, Lossless Full-Vocab Target Verify)** | `P0` | `dsp/q4_matmul.c`, `dsp/spec_draft.c`, `tools/pack_dflash2*.py` | Build a calibrated **`32K–64K`** draft LM-head vocabulary table (**`~7.6 MiB`**, hot in cDSP L2/VTCM) for `DFlash2` / `MTP` drafting to slash per-cycle `df2` draft latency while preserving **100% lossless full-`248K` target verification** (exact greedy equivalence, real-data `strat60` / code / Arabic accept-rate ceiling check first). |
| **V2.1-3** | **Android Log-Structured Context (`LSC`) + `FusedSearch`** | `P0` | `src/prefix_cache.c`, `src/http_server.c`, companion Android app | Append-only, crash-safe Log-Structured Context (`LSC`) store with CRC32-verified segments and fused local lexical + semantic retrieval (`FusedSearch`) spanning multi-turn chat and Waraqa OCR page captures — 100% on-device, zero cloud telemetry, zero quadratic scaling (`bench_scaling/` verified). |
| **V2.1-4** | **`waraqa` `#21–#26` Arabic Table & Diacritic Layout Heuristics** | `P1` | `src_ocr/q4_ocr_order.c`, `src_ocr/q4_ocr_bidi.c`, `src_ocr/q4_ocr_dbnet.c` | Extend Waraqa layout post-processing with structured Arabic table grid reconstruction, dense diacritic (*tashkeel*) preservation, multi-column/marginalia reading-order disambiguation, and mild skew rectification while guarding `0.00%` baseline CER and `< 30 MB` RAM across `test_ocr_unit`. |
| **V2.1-5** | **`Harmony V7` Delta-KL Auto-Quant Allocation + Zero-Byte Router / 1D-Norm Recalibration** | `P1` | `hw_quant/v6/`, `hw_quant/v7/` | Sensitivity-guided delta-KL per-layer/per-expert bitwidth allocator (`V7`) combined with **`+0 B` runtime-footprint** router logit and 1D RMSNorm/HC weight recalibration — building on `V5-A` and `V6-B` Monotonic-Plus, gated by real-BF16 held-out multi-domain KL & `BFCL v4` evaluation. |
| **V2.1-6** | **`TRUST.md` `v2.1` Security & Formal Hardening** | `P0` | `src/`, `src_img/`, `src_ocr/`, `dsp/`, `tests/` | Add **`ASan` + `UBSan`** CI builds across all C11 test suites; continuous **`libFuzzer`** harnesses on every C11 binary container loader (`.q4rm`, `.q4sc`, `.q4d`, `.q4img`, `.q4e2`, `.q4v`, `.q4ocr`, `.q4t`, `.q4state`) and HTTP/JSON parser (hardening BYOM untrusted inputs); **`CBMC` + Clang Static Analyzer** bounded checks on header/offset arithmetic & DMA/VTCM footprint planners; and signed build provenance attestations. |
| **V2.1-7** | **Multi-SoC Live Validation (`SM8750` `v79`, `SM8845`, `SM89xx`) & Tier-2 `v75`/`v73` Prep** | `P2` | `dsp/`, `dsp_img/`, `tools/split_hvx_dual_shift.py`, `docs/SUPPORTED_DEVICES_MATRIX.md` | Gather live-silicon telemetry on `SM8750` (`v79`) and next-gen `SM8950`/`SM8975` (`>= 12 GB` RAM) flagships, validate automatic RAM tiering across `12–24 GB` SKUs, and evaluate Tier-2 `-mv75`/`-mv73` skeleton feasibility. |

---

## 4. Roofline Physics — Why Engineering Priorities Follow This Order

On a retail `16 GB` `SM8850` flagship (`~11.0–15.2 GiB` usable physical RAM excluding OEM virtual swap, `62.5–75.4 GB/s` Hexagon `uDMA`, `8×128B` HVX @ `2,112 MHz`, `1×` HMX @ `1,785 MHz` [`27.41 TFLOPS` FP16 / `~55 TOPS` INT8], `3.55 GB/s` UFS 4.1):

1. **Co-designed quantization (`FITQ 1.0` / `V5-A` / `V6-B` / `V7`) beats DDR bandwidth directly:** Packing the full 40-layer `Qwen4-35B-A3B` trunk into `100%`-RAM footprint eliminates UFS stall overhead and unpacks directly into HVX/HMX register layouts (`0` scalar / `0` `tile32` fallbacks), driving Solo NPU `P=2000` prefill from `54.8 tok/s` (Wave-6) -> `151.9 tok/s` (`v1.0.0`) -> **`390–397 tok/s`** (`436–478+ tok/s` zero-wait compute in `v2.0.0`).
2. **Drafting head & verification balance governs decode beyond DDR:** With `DFlash2` `K=8` Tree already achieving `95%` accept (`AL=6.40`, `46.2 tok/s` zero-miss) and `lm_head` at `21.2–21.6 ms/cyc`, shrinking the draft vocabulary table (`248K -> 32K–64K`, `~7.6 MiB` L2/VTCM-hot) with lossless full-vocab target verify is the highest-leverage next decode win.
3. **Co-resident multimodal & OCR isolation:** Keeping Waraqa OCR under `< 30 MB` RAM on ARM64 `SMMLA`/`SDOT` allows zero-unload concurrent document grounding alongside `Qwen4`, while zero-OOM `Qwen4` suspend/resume handoff lets `FLUX.2-klein-4B` (`13.04 s`) and `Ming-Image-0.2-Design` (`42.17 s`) claim full VTCM safely on `16 GB` unified memory.

---

## 5. Already Rejected — Do NOT Re-Propose Without New Evidence

Full measurements and proofs live in [`docs/NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md). Do not open PRs re-attempting:

- **Single-HMX-thread `C=64` GDN WY prefill serialization (`NG-PERF-GDN-HMX-SERIAL`)** — won `1.36×` in 1T `hexagon-sim`, yet regressed live 8T `SM8850` `gdn` **`7.88 s -> 10.71 s` (`+36%` slower)** vs lock-free 8T `bt32_hvx`.
- **Bypassing `B=3..8` HMX `q4_w6_hmx_topk_worker` for HVX `W2_G64` shortlist** — regressed live `SM8850` `DFlash2` `B=8` `lm_head` `+50%` (`22.8 -> 34.3 ms/cyc`) and dropped greedy accept rate (`96% -> 80%`).
- **Coarse 8-octile per-layer RCO (`NG-QUANT-RCO-8OCTILE`)** — lost to per-tensor `2pt-fp32` on every metric (`Macro KL 0.02840` vs `0.02488`).
- **Dual `vmpyi.h` per Hexagon `v81` HVX packet** (`DUAL_VMPYI_LEGAL = NO`; both consume `(mpy0, mpy1)`).
- **LUT / `vgather` weight dequantization on HVX** (`16.6–22.7 GB/s`, `1.53×` 1T->8T scaling — `14×` slower than planar zero-LUT `W4_G64`).
- **Runtime `EXL3` `mcg`/`mul1` FP16 decode on HVX** (`~22` HVX ops/128w vs `6–9` for `FITQ SyAv`).
- **Shared `out_signs` on routed MoE `down_proj`** (`+2.24%` KL / `+7.96%` math regression).
- **`Q1_0` middle-layer routed experts**, **`96E`/`128E` static expert pruning**, or **2-bit / SVD / VQ Engram**.
- **BF16 / FP16 GDN recurrent state `S`** (`ΔKLD = 0.01553 / 0.00687`; keep FP32 `60.0 MiB`).
- **`mmap`-ing the `40.96 GB` Engram table** (VA/page-cache thrashing; keep Zero-VA `O_DIRECT` `pread` + optional `Q4E2` `I8`/`Q4` 4K super-pages).
- **Oryon SME matrix path** (`0.34 TFLOPS` on `SM8850`) and **`trio` heterogeneous mode as default for `K = 1..8`** (UMA contention).
- **`EAGLE-3 Tree-4`**, **non-OSI `EAGLE-4`**, **uncalibrated/lossy `65K` draft vocab truncation without full-vocab verify**, and **`lm_head` SVD Cauchy-Schwarz pruning**.

---

## 6. Research Archive Index (`docs/research/`)

Every design decision above traces to audited primary sources stored inside the repo (with per-repo license verdicts):

- **Quantization & Formats:** `docs/HEXAGON_V81_QUANT_SURVEY.md`, `docs/PACK_FORMAT_SPEC.md`, `docs/PRIOR_WORK_DIAMOND_ASM.md`, `hw_quant/v3/SPEC_FNT_HVX_V3.md`, `hw_quant/v4/SPEC_FITQ_V4.md`, `docs/research/CO_DESIGNED_QUANT_FORMATS_2026.md`, `docs/research/TQLLM_TQT_FNT_ASSESSMENT_2026.md`, `docs/research/TRI_ENGINE_QUANT_V3_DEC2026.md`, `docs/research/EXTRAPOLATE_QUANT_DEC2026.md`, `docs/research/EXL3_VS_FITQ_DEC12_2026.md`, `docs/research/ENGRAM_HW_QUANT_DEC13_2026.md`
- **Hexagon `v81`/`v79`, Bare-Metal ASM & Other SoCs:** `docs/HEXAGON_V81_HMX_NOTES.md`, `docs/research/BARE_METAL_ASM_ENGINES_2026.md`, `docs/research/SM8850_TRI_ENGINE_ASM_DEC2026.md`, `docs/research/EXTRAPOLATE_GGML_HEXAGON_HRX_DEC2026.md`, `docs/research/HARMONY_V2_MASTER_SYNTHESIS.md`, `docs/research/APPLE_MLX_ANE_SURVEY_2026.md`, `docs/research/AMD_STRIX_XDNA2_SURVEY_2026.md`, `docs/research/MIXED_IC_UNIFIED_MEM_2026.md`, `docs/research/SYBIL_QWEN4_3090_USB_2026.md`
- **Speculative / Beyond-DDR Decoding & Qwen4 Ecosystem:** `docs/QWEN4_MATH_SPEC.md`, `docs/QWEN4_VISION_SPEC.md`, `docs/HYPER_INFERENCE_RESEARCH_2026.md`, `docs/ONLINE_RESEARCH_2026.md`, `docs/research/BEYOND_DDR_DECODING_DEC2026.md`, `docs/research/QWEN4_ECOSYSTEM_PRS_2026.md`, `docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md`
- **Verification, Architecture & Frontier Specs:** [`TRUST.md`](TRUST.md), [`docs/specs/HARMONY_V6_100TPS_DECODE_SPEC.md`](docs/specs/HARMONY_V6_100TPS_DECODE_SPEC.md), `docs/specs/ARM20_BEYOND_DDR_SPEC.md`, `docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md`, `docs/reviews/PR_DISPOSITION_MASTER_40.md`

---

## 7. How to Pick Up an Item From This Roadmap

1. Read [`AGENTS.md`](AGENTS.md), [`TRUST.md`](TRUST.md), and [`HANDOFF.md`](HANDOFF.md).
2. Check open GitHub Issues/PRs to confirm the item is not already claimed.
3. Open an Issue via `.github/ISSUE_TEMPLATE/agent_task.yml` referencing the roadmap ID, owned paths, and acceptance gate.
4. Branch off `main` (or fork), run the real-data ceiling check first for any `perf`/`quant` change, keep the diff focused, sign commits (`git commit -s`), pass [`tests/run_v20_release_gate.py`](tests/run_v20_release_gate.py) and the privacy scan in [`CONTRIBUTING.md`](CONTRIBUTING.md) §7, and open a PR using `.github/pull_request_template.md`.
5. When a roadmap item merges or flips to `NO-GO`, update its status row here (and move rejected approaches into [`docs/NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md)).
