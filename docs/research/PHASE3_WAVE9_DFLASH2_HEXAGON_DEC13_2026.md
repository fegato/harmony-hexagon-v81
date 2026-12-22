# Phase 3 / Wave-9 Research Brief: DFlash2 / DFly2 / DSpark & Hexagon NPU / FITQ Updates (Dec 10–13, 2026)

**Date:** December 13, 2026  
**Scope:** Primary-source survey (GitHub, Hugging Face, arXiv, r/LocalLLaMA) of Dec 10–13, 2026 breakthroughs in (1) `DFlash2` / `DFly2-KV` / `DMTP` / `DSpark` speculative decoding on quantized `Qwen4-35B-A3B`, (2) Qualcomm Hexagon `v79`/`v81` NPU kernels (`ggml-hexagon`, `afsozer/hexagon-qwen4`, `dora-ryukyu/q4elite`), `1M` QSA KV paging, and `Morrowmake/fitq` `v1.0.5` / `AlphaCentauri`, plus (3) strict OSI license audit and concrete Wave-9 extrapolations.

---

## 1. DFlash2 / DFly2-KV / DMTP / DSpark on Quantized `Qwen4-35B-A3B`

### 1.1 Exact Landscape of `Qwen4-35B-A3B` Drafters (Dec 10–13, 2026)

| Drafter / Checkpoint | License | Params / Size | Draft KV Cost | Verified `AL` (Greedy / `T=1.0`, `γ=7`) | Key Architectural Mechanism |
|---|---|---|---|---|---|
| **`RadixArk/Qwen4-35B-A3B-Dflash2`** (`incoai` base) | `Apache-2.0` | `395.2M` BF16 (`790.3 MB`, 5 GQA layers + `127.7M` `CandidateSelector`) | `5,120 B/tok` (BF16, `2048`-tok sliding window) | `4.664` / `4.354` pooled (`GSM8K 5.800`, `HumanEval 4.933`, `MT-Bench 3.008`) | Parallel 8-tok block diffusion (`1` anchor + `7` proposals), `target_layer_ids=[19,23,27,31,35]`, grouped dynamic conv (`k=2, g=16`), low-rank selector (`r=256, k=16`). |
| **`OceanZ/Qwen4-35B-A3B-DFlash2`** (`v1`, Dec 10) | `Apache-2.0` | Same `395.2M` BF16 (`790.3 MB`) | Same `5,120 B/tok` (`2048` SW) | **`4.764` greedy / `4.575` `T=1`** (`470K` blind replay; `5.306` tools, `5.743` code; live `524K` `332.1 tok/s`, `+4.0%` vs `incoai`) | `92.3M`-tok on-policy `dpace` CPT + **decoupled BF16 WiSE-FT** (`λ_bb=0.74` below 2-ULP ridge, `λ_sel=1.0` unshrunk `CandidateSelector`). Strictly beats `incoai` at `7/7` slots. |
| **`shisuiki/Qwen4-35B-A3B-DFly2`** & **`OceanZ/Qwen4-35B-A3B-DFly2-KV`** (Dec 10) | `Apache-2.0` | `318.9M` BF16 (`637.7 MB`, 4 layers, `65` tensors) | **`0 B/tok`** (`0 ms` draft prefill!) | `3.546` / `3.404` 6-bench (`GSM8K 4.553`, `Structured 5.445`, `MT-Bench 2.364`, `Raw Prose 2.606`); OceanZ `mix_30_44`: `tau@1.0 3.681→3.690`, `pareto_win=false` | **Zero-KV QSA-aligned** (`arXiv:2611.34776`): cross-attends directly into target's frozen post-RoPE `(K,V)` at QSA layers `[27,31,35,39]` on exact `<=2,051` QSA-selected rows + `Q4MTPFusion` + block-gated `AttentiveCorrection`. |
| **`DMTP`** (`arXiv:2611.37561` + `kuraneko1/llama.cpp-qsa-sidecar`) | `MIT` (patches) | Native MTP + DFlash2 residual adapter | Same as DFlash/DFly2 | Up to **`+35.64%` AL** over standalone DFlash2 on long-context workloads | **Cooperative MTP→DFlash2 cascade:** Native MTP proposes token 1 and injects its hidden state as a lightweight residual into DFlash2 for parallel tokens `2..K`. |
| **`DSpark`** (`llama.cpp#33875`, Dec 12) | `MIT` (`llama.cpp`) | Target-native multi-stage MTP (`ERNIE 5.5` / `DeepSeek` / `MiniCPM5`) | Target-dependent | `0.62–0.73` greedy free-form (`+39–88%` decode on ERNIE 5.5) | Multi-stage `model.mtp.{0..2}` + `markov_head` / `confidence_head` exported as `dflash`-arch sidecar (`--spec-type draft-dspark`). Not a native Qwen4-35B-A3B checkpoint (Qwen4 ships 1-layer `nextn` MTP). |

### 1.2 Why Acceptance Swings from `80–89%` (Code/Math/Tools) to `17–37%` (Prose) — Root Causes & Proven Fixes

1. **Slot-1 Cliff & Workload Entropy:**
   - Exact per-slot acceptance measurements prove why free-form prose collapses under `K=8` block drafting:
     - `OceanZ/Qwen4-35B-A3B-DFlash2` (`470K` replay): `p1..p7 = [0.830, 0.694, 0.580, 0.482, 0.399, 0.326, 0.265]` (`rp_tools = 5.31`, `sh_code = 5.74`).
     - `shisuiki/Qwen4-35B-A3B-DFly2`: `GSM8K` `[84.2, 68.9, 57.9, 48.1, 38.4, 32.2, 26.6]%` vs `MT-Bench` **`[56.7, 32.3, 19.2, 12.2, 7.8, 5.1, 3.4]%`**.
     - `llama.cpp#33695` (`UD-Q6_K` + RadixArk `Q8` DFlash2): **Code `87%` accept (`199 → 428 tok/s`)**, **Prose `17%` accept (`200 → 196 tok/s`, net regression!)**; `netmana808` (`n_max=7`): code `74/98 = 75.5%` (`89 → 138 tok/s`) vs prose `121/539 = 22.4%` (`48 → 60 tok/s`).
   - Because strict left-to-right verification discards slots `2..7` whenever slot `1` misses, any drop in `p1` compounds exponentially (`p1^k`).
2. **256-Expert MoE Verify-Width Penalty (`draft_n = 3/4` Beats `draft_n = 7`!):**
   - Documented directly in **`z-lab/dflash#184`** (*"Is verifying the full `block_size=8` right for 256-expert MoE targets?"*): on a 256-expert Top-8 MoE, verifying `1 + 7 = 8` tokens routes the **union of up to ~40–55 distinct experts per layer**, so verify bandwidth grows faster than accepted tokens.
   - Reported greedy bit-exact `llama.cpp` B70 result in `#184`: reducing verify width from **`n_max = 7` -> `3/4`** increased **Code `78.6 → 112.5 tok/s` (`+43%`)** and **Math `78.5 → 139.4 tok/s` (`+78%`)**.
   - **Direct Harmony Extrapolation (`K=4` Alignment):** Using `OceanZ`'s `p1..p3 = [0.830, 0.694, 0.580]`, verifying **`K=4` (`1` anchor + `draft_n = 3`)** yields **`3.10` expected accepted tokens** (`68%` of `K=8`'s `4.58` AL) while cutting MoE union-expert fetches roughly in half AND aligning identically with Wave-9's **`K=4` HMX tile width (`Decode Stack A3`)**! Note: apply `z-lab/dflash#180`'s causal-tap guard when verifying short blocks (`< 4` tokens near EOS/budget cap) so DFlash2's 2-tap grouped conv never out-of-bounds.
3. **Quantized Target & Drafter Mismatch (`FITQ` / `EXL3` / `GGUF`):**
   - `z-lab/dflash#179` reports that mixed-precision quantized targets (`SLQ` / low-bit) shift hidden-state and logit distributions enough to depress uncalibrated BF16 drafter acceptance. Likewise `OceanZ` measured `nvfp4kv` dropping live `wL` from `4.124` (`fp8kv`) to `3.951`.
   - Crucially, **`CyberZenSec` (`llama.cpp#33695`, RTX 3090, `UD-IQ4_XS` Qwen4-35B-A3B)** proved that quantizing the DFlash2 drafter itself to **`Q4_K`** *outperformed* `BF16` DFlash2 (`Code Edit 279.7 vs 212.3 t/s`, `Think 196.4 vs 183.3 t/s`), while native **`draft-mtp (n=2)`** STILL beat `DFlash2 (n=7)` on short code (`162.7 vs 136.7 t/s`), `61K` context (`129.9 vs 108.2 t/s`), and concurrent batches (`126.6 vs 98.2 t/s`).
   - **Surgical Target-Calibrated Adapter Opportunity:** `OceanZ`'s recipe shows `CandidateSelector` (`127.7M` params, `λ_sel=1.0`) carries disproportionate adaptation signal (`mean_ulp=12.66`, `81.4%` untouched), while backbone updates only need `λ_bb=0.74`. A lightweight post-quant on-policy `dpace` cooldown of `OceanZ/Qwen4-35B-A3B-DFlash2` directly against Harmony's `FITQ` target hidden states (`aux_hidden_state="block_input"`) is the cleanest lever to recover quantized-target `s1` acceptance.
4. **Runtime Knobs & Subtle Bugs to Enforce Immediately:**
   - **Tap Convention (`OceanZ` README):** Must tap **`block_input`** (NOT `hc_mean` — tapping `hc_mean` dropped vLLM throughput by **`~112–127 tok/s`**!), matching unshifted `target_layer_ids=[19,23,27,31,35]` (or 1-shifted `[20,24,28,32,36]` depending on pre/post indexing).
   - **`--draft-temp-scale` (`vLLM` / `ModelSmith` `0.70`):** Scales `T_draft = scale * T_target` strictly for **token-by-token Leviathan probabilistic rejection sampling** (`T_target > 0`); zero effect at `T=0` greedy. **CRITICAL WARNING (`OceanZ` README):** NEVER mix `draft_sample_method="probabilistic"` with `rejection_sample_method="block"` — triggered `]==]==]==]==]` repetition loops on `2/2` `524K` runs; pin **`greedy` draft sampling** for block verification!
   - **`--draft-reach-min` / `--spec-draft-p-min`:** Dynamically truncates proposed blocks (`draft_n` down to `1..3`) at the first slot where draft confidence `< p_min`, eliminating wasted MoE union-expert traffic on low-confidence prose slots (`s4..s7`).
   - **Hybrid `MTP + DFlash2` Adaptive Routing:** Without even training a `DMTP` residual weight, dynamically route between **Native MTP (`K=2/3`, `0 MB` extra draft KV)** when rolling acceptance `< 45%` (prose / high-entropy / `Q4LP` loop active) and **`DFlash2` (`draft_n=3`, `K=4`)** when rolling acceptance `>= 55%` (code / thinking / tool calls) — capturing the best column of `CyberZenSec`'s table on every prompt!
   - **Multimodal DFlash2 Guard (`llama.cpp#34319`, merged Dec 13):** After Vision image/video chunks advance target positions without writing draft KV rows, pad/reset the draft sliding-window position index to prevent non-consecutive position crashes!
   - **Trimmed Draft Vocab (`llama.cpp#31031`, active Dec 12):** Restricting the draft `lm_head` to top-`32,768` frequent tokens (`7.6×` smaller than `248,320`) is `100%` lossless (target verifies full vocab) and pairs directly with Harmony's `--shortlist`!

---

## 2. Hexagon NPU (`v79`/`v81`), `llama.cpp`, `afsozer/hexagon-qwen4`, `1M` QSA KV & `FITQ v1.0.5` (`Dec 10–13, 2026`)

### 2.1 `ggml-org/llama.cpp` `ggml-hexagon` & `ggml-hrx` Latest Commits (`MIT`, Dec 10–13, 2026)

- **`#34506` (merged Dec 12) — `hexagon: fuse L2Norm (RMS_NORM+SCALE) into staged SSM_CONV epilogue pipeline`:** Refactors token-major `SSM_CONV` to execute in-place VTCM epilogue stages with segment-based output routing and fuses downstream Q/K L2Norm directly into `SSM_CONV`, eliminating DDR round-trips and 48 ops/pass on GDN models (`+1–5%` on 4B+ models). **Wave-9 takeaway:** Confirms VTCM in-place epilogue fusion is the exact right pattern for our **`hc` Phase-2 `norm / inj / FWHT`** activation bounce reduction (`62.56 GB` DDR)!
- **`#34467` (merged Dec 12) — `hexagon: support for norm glu mm and another round of mm fusion refactoring`:** Unifies a generic MM activation pipeline composing `RMS_NORM_MUL`, `RMS_NORM_MUL_GLU` (SwiGLU/SigGLU/GeGLU, `gsize % 64 == 0`), and **online FWHT (`HTP_MM_FLAG_FWHT` inside `pack_stage_w8a8_*`)** directly into `MUL_MAT` / `MUL_MAT_NX` (`~5%` speedup on Qwen3.x/4 models!). **Wave-9 takeaway:** Online FWHT fused inside `W8A8` pack stage directly validates eliminating separate `hc` FWHT DDR round-trips!
- **`#34453` (merged Dec 12) — `hexagon: glu/silu/sigmoid optimizations`:** Paired `f32` `sigglu` (`-36.8%` VLIW packets, `-2.26%` SIGMOID+MUL) + native `f16` `ssm-conv4` and in-place `f16` `silu` (`-18.21%` / `-6.95 ms` on `SSM_CONV`).
- **`#34443` (merged Dec 12) & `#34257` / `#34280` (merged Dec 10):** Clean prolog|loop|epilog DMA pipelines (validated `v73..v85`), vectorized scale loads in flat `f32` dequantize helpers, and `IQ4_XS` Hexagon support.
- **`#34516` (merged Dec 13) & `#34583` (open Dec 13):** Host-side `GGML_HEXAGON_STUB` CPU CI test harness + catching `fastrpc_mmap` failure inside `graph_compute` to return `GGML_STATUS_FAILED` cleanly instead of `std::terminate` — key reliability guard for `1M` context DMA-BUF/IOVA allocation!
- **`#34150` & `#33537` (active Dec 12):** Eliminate redundant padded-vocab logit copy and slice draft graph output rows (`dflash`) to kill reserve buffer bloat — directly aligned with Wave-9's `out_tokens[K]` DSP greedy argmax (`Decode Stack A3`)!
- **Clarification on `ggml-hrx` (`MIT`):** `ggml-hrx` is **AMD's experimental Loom/ROCm GPU backend** (`#32700`, `#33754` `.loomb` transpiler, `#34243` elementwise/CONCAT/PAD), NOT Qualcomm Hexagon; only generic ggml PRs (`#26468` fused softmax sweeps, `#33766` quant load-reuse notes) carry conceptual overlap.

### 2.2 `afsozer/hexagon-qwen4` `v1.1` (`MIT`, Dec 12, 2026) & Mobile `SM8750`/`SM8850` Peers

- **`afsozer/hexagon-qwen4` `v1.1` (`MIT`, `2026-12-12` — Snapdragon 8 Elite `v79`, 12 GB RAM, UFS 4.0):**
  - **Adaptive Recurrent Depth (`40 → 72L` in `1.00×` KV RAM):** Optional `22.8 MiB` `Q4LP` zero-LoRA sidecar repeats `L12..L27` up to `3×` (`Off | Auto | 3x` mid-chat toggle). `commit_p1` freezes Pass 0 as canonical 40L KV anchor (`5.2 KiB` stack QSA snap, single-read L1 DeltaNet replay); `Prompt-Split` keeps prefill at `0%` penalty (`58.56 tok/s`).
  - **Unified `B=1..4` NPU MoE (`Q4_OP_MOE_Q4_BATCH`) + `1.28 KB` `seen_in_step` bitmap:** Hides `B=1` `x_proxy` prefetch in NPU `attn_hc` shadow, guards `dspqueue` `n_txb <= 32`, and prevents recurrent passes from evicting prelude/coda experts (`+16.0%` stock prose `8.17 → 9.48 tok/s`; `Auto` `~50L` at `9.22 tok/s`, only `-2.7%` penalty!).
  - **Loop-Aware Strict MTP (`0.80 / 3.0 / 1.6`):** Tightens draft confidence gates automatically whenever `loop_mode != off` so bad drafts don't waste `2–3×` recurrent passes — lifted C11 Code `Auto` **`+17.5%`** (`71.0% → 87.5%` accept) and `3x` to **`91.5%` accept** with **`-17.9%` UFS misses** (`100%` bit-identical to `--mtp 0`). **Direct takeaway for Harmony's `Q4LP` integration!**
- **`dora-ryukyu/q4elite` (`MIT`, `2026-12-10` — non-root `SM8750` `v79` + Oryon CPU):**
  - **HOBBIT Bit-Sliced `2+2` Bit MoE Experts (`--hobbit-thresh`):** Hot cached experts run full `Q4_0`, while low-router-weight cold UFS misses read **only the base 2-bit slice** — halving cold UFS I/O on 12 GB phones!
  - **Two-Tier S3-FIFO Expert Cache** (CDSP DMA-mapped hot tier + host RAM tier) + async `pread64(O_DIRECT)` Engram prefetch during `L0–L1` with a `128 MB` RAM Engram LRU.
- **Mobile `1M` QSA KV Paging State of the Art:**
  - Qwen4's 3:1 hybrid (`30` constant-state GDN + `10` 2-KV-head QSA layers, `R=4` micro-block indexer attending `<= 2,048` tokens = `512` blocks) means every decode step needs at most **`2,048` KV tokens per QSA layer**, regardless of whether total context is `32K` or `1M`.
  - Upstream `llama.cpp` + `kuraneko1/llama.cpp-qsa-sidecar` (`MIT`) + `Tarkh-v2` (`AGPL-3.0`, study-only) all confirm the mobile ceiling: keep a **fixed hot Tier-1 KV ring (`16K` tokens = `~137.5 MiB` `K8V4` DMA-BUF)** + compressed QSA indexer keys (`R=4`), spill older pages to `4 KiB`-aligned native `f2fs` (`pread64`), and **gather ONLY the `<= 512` QSA-selected blocks per step** (zero linear full-cache scans!).

### 2.3 `Morrowmake/fitq` `v1.0.5` (`Apache-2.0`, Dec 13, 2026) & `AlphaCentauri` (`Apache-2.0`, Dec 12)

- **Key `v1.0.5` Additions (`2026-12-13`, `FORMAT.md` v1.0 100% binary-compatible):**
  - **PR `#33`:** Batched FP64 Cholesky inverse across lockstep jobs (`4.18×` faster at `512`, `5.63×` on 3D `Hob`, `0.0` bit-exact).
  - **PR `#32`:** Blackwell `sm_120`/`sm_121` fused SyAv `t2`/`t3` (`dp4a` pre-filter + exact FP32 fixup, `0 B` spills, `17/17` bit-exact).
  - **PR `#31`:** Per-layer `_AttnMemo` release eliminates **`~27 GiB` stale VRAM** during MoE sensitivity sweeps.
  - **PR `#28` & `v1.0.5` Eval:** `S_sparse=2051` QSA auto-`seq_len` warning, SSM/GDN `conv1d` 4-token seam hygiene, opt-in `fitq distill` post-quant KL recovery, `--dump-flips JSONL` diagnostics, and automatic `calib_doc_hashes` calibration/eval leak guard.
- **`AlphaCentauri` (`radbrad86`, `Apache-2.0`, Dec 12) Benchmarks on `Qwen4-35B-A3B` (84-doc `201K`-tok eval):**
  - **`3.50 bpw`** (`15.10 GiB` LM): **`0.031568` KL** (`94.50%` Top-1, `0.092%` confident flips — **`-33.0%` KL** vs stock `FITQ 3.20 bpw`, beating `17.0 GiB` `EXLR8 3.25` in `6/7` domains at `A8`!).
  - **`4.20 bpw`** (`17.86 GiB` LM): **`0.019416` KL** (`0.039%` flips, `+0.02%` ΔPPL) — confirms **`FITQ 1.0` + post-quant KL distillation (`fitq distill`)** is the strongest zero-runtime-overhead quality lever in December 2026.
- **CRITICAL — `Morrowmake/fitq` `CONTRIBUTING.md` "Already Tested & Disproved" List (DO NOT RE-TEST ON COLAB):**
  1. `4K` calibration sequences at equal total tokens on Qwen4 hybrid MoE (reduces routing/Hessian diversity -> worse KL; keep `2K`!).
  2. `g²` router-weighted expert Hessians (degrades routed experts vs unweighted routed activations).
  3. MoE ActOrder (`--block-order input`) after RHT flattening (no gain).
  4. Local per-layer MoE `YAQA` `H_out` (beaten by exact global backward / shared `[D, D]` `H_out` on `down_proj`).
  5. `SpinQuant`-style learned Hadamard signs (fails to beat deterministic RHT + two-sided LDLQ at equal bytes).
  6. Diagonal `OAS` Hessian shrinkage (over-regularizes vs tuned damping).
  7. Halving `t2` search beam `K=2048 → 1024` (visibly degrades 2-bit weights; keep `keep2048`!).
  8. Assistant-only `kl_mask` inside `auto_sensitivity` (starves early/routing layers; keep full-token sensitivity, assistant mask in `hout`/`eval` only).
  9. Closed-loop quantized `X_q` Hessians (amplifies drift on deep MoE trunks vs clean teacher-forced Hessians).
  10. Analytical row-scale refit without trellis re-search (neutral/worse full-model KL; PR `#30` scale-pack reuse also proved `1.000×` neutral).

---

## 3. Strict License Compliance Audit (Rule of Law)

| Repository / Asset | License | Status for Harmony (`Apache-2.0`) |
|---|---|---|
| `Morrowmake/fitq`, `OceanZ/Qwen4-35B-A3B-DFlash2`, `OceanZ/Qwen4-35B-A3B-DFly2-KV`, `RadixArk/Qwen4-35B-A3B-Dflash2`, `shisuiki/Qwen4-35B-A3B-DFly2`, `radbrad86/Qwen4-35B-A3B-FITQ-*-AlphaCentauri`, `spk-c/ninfer-all-rtx4090` | **`Apache-2.0`** | **PERMISSIVE — Safe to integrate / build upon** |
| `ggml-org/llama.cpp` (`ggml-hexagon`), `z-lab/dflash`, `afsozer/hexagon-qwen4`, `dora-ryukyu/q4elite`, `kuraneko1/llama.cpp-qsa-sidecar`, `catonooka/nefon`, `jackryan225/ModelSmith` | **`MIT`** | **PERMISSIVE — Safe to study & port clean-room** |
| `RubenTorney/tarkh`, `ThinkOffApp/tensorfold-android`, `Vali-98/ChatterUI` | **`AGPL-3.0`** | **COPYLEFT — Study concepts ONLY, 0 code copied** |
| `MrOplus/hexqwen` (`NONE`), `egavrin/HexPiston` (`NONE`), `Jimesarrice/Qwen4-Android-Stream` (`NOASSERTION`), `sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe` (`NOASSERTION`) | **UNLICENSED / NOASSERTION** | **RESTRICTED — Metadata/benchmark citation ONLY, 0 code read or copied** |

---

## 4. Concrete Actionable Extrapolations for Phase 3 / Wave-9

1. **DFlash2 Verify Width -> Lock `draft_n = 3` (`K = 4`) + Adaptive MTP Fallback:** Combine `z-lab/dflash#184`'s 256-expert MoE verify-width win (`+43–78%` at `draft_n=3/4` vs `7`) with Harmony's Wave-9 `K=4` HMX alignment (`Decode Stack A3`) and `--draft-reach-min` confidence truncation. Auto-fallback to native `MTP` when rolling acceptance `< 45%` (prose) or when `Q4LP` recurrent depth is active (`afsozer v1.1` Loop-Aware Strict gates!). Pin `greedy` draft sampling + `aux_hidden_state="block_input"`, and add `llama.cpp#34319`'s Vision position-gap guard.
2. **Quantized-Target DFlash2 Recovery Path:** If Wave-9's quantized `FITQ` target still shows depressed `s1` acceptance with stock `OceanZ/Qwen4-35B-A3B-DFlash2`, run a targeted `dpace` cooldown tuning **`CandidateSelector` (`λ_sel=1.0`, `λ_bb=0.74`)** against our packed `FITQ` target hidden states (plus optional `llama.cpp#31031` top-`32K` trimmed draft vocab).
3. **Hexagon `v81`/`v79` Wave-9 `hc` Phase-2 Kernel Roadmap:** Directly mirror `ggml-hexagon` Dec 12 merges (`#34506` VTCM in-place epilogue norm fusion, `#34467` fused `RMS_NORM+GLU+online-FWHT` inside `pack_stage_w8a8`, `#34453` paired `f32` `sigglu` & native `f16` `silu`) inside `hc` Phase-2 (`6,073 ms → ~2.0–2.5 s`) and add `#34583`-style graceful `fastrpc_mmap` failure handling for `1M` KV allocation.
4. **12 GB Phone & `FITQ` Distillation Guardrails:** For Quantization's upcoming `AlphaCentauri`-style `fitq distill` run, upgrade to **`FITQ v1.0.5`** (`-27 GiB` sweep VRAM `#31`, `4.18×` batched Cholesky `#33`, `--dump-flips`, leak guard) and strictly skip all 10 disproved levers in `CONTRIBUTING.md`. For `12 GB` UFS-miss mitigation, note `q4elite`'s `MIT` HOBBIT bit-sliced cold-miss concept (`2`-bit fallback on lowest-weight cold experts) alongside our `Q4LP` `seen_in_step` cache-protection bitmap (`afsozer v1.1`).

---

## 5. Verified Canonical Sources

1. **OceanZ/Qwen4-35B-A3B-DFlash2** (`Apache-2.0`, Dec 10, 2026): https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2
2. **OceanZ/Qwen4-35B-A3B-DFly2-KV** (`Apache-2.0`, Dec 10, 2026): https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFly2-KV
3. **RadixArk/Qwen4-35B-A3B-Dflash2** (`Apache-2.0`): https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
4. **shisuiki/Qwen4-35B-A3B-DFly2** (`Apache-2.0`): https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2
5. **DFly2 Paper (`arXiv:2611.34776`):** https://arxiv.org/abs/2611.34776
6. **DMTP Paper (`arXiv:2611.37561`):** https://arxiv.org/abs/2611.37561
7. **z-lab/dflash** (`MIT` — Issues `#184`, `#179`, PR `#180`): https://github.com/z-lab/dflash/issues/184 · https://github.com/z-lab/dflash/pull/180 · https://github.com/z-lab/dflash/issues/179
8. **ggml-org/llama.cpp** (`MIT` — `ggml-hexagon` & speculative PRs Dec 10–13, 2026): https://github.com/ggml-org/llama.cpp/pull/34506 · https://github.com/ggml-org/llama.cpp/pull/34467 · https://github.com/ggml-org/llama.cpp/pull/34453 · https://github.com/ggml-org/llama.cpp/pull/34443 · https://github.com/ggml-org/llama.cpp/pull/34516 · https://github.com/ggml-org/llama.cpp/pull/34583 · https://github.com/ggml-org/llama.cpp/pull/34319 · https://github.com/ggml-org/llama.cpp/pull/33695 · https://github.com/ggml-org/llama.cpp/pull/33656 · https://github.com/ggml-org/llama.cpp/pull/33875 · https://github.com/ggml-org/llama.cpp/pull/31031
9. **afsozer/hexagon-qwen4 `v1.1`** (`MIT`, Dec 12, 2026): https://github.com/afsozer/hexagon-qwen4/releases/tag/v1.1
10. **Morrowmake/fitq `v1.0.5` & `CONTRIBUTING.md`** (`Apache-2.0`, Dec 13, 2026): https://github.com/Morrowmake/fitq/releases/tag/v1.0.5 · https://github.com/Morrowmake/fitq/blob/main/CONTRIBUTING.md
11. **radbrad86 AlphaCentauri FITQ 3.50 / 4.20 bpw** (`Apache-2.0`, Dec 12, 2026): https://huggingface.co/radbrad86/Qwen4-35B-A3B-FITQ-3.50bpw-AlphaCentauri
12. **dora-ryukyu/q4elite** (`MIT`, Dec 10, 2026): https://github.com/dora-ryukyu/q4elite
13. **kuraneko1/llama.cpp-qsa-sidecar** (`MIT`, Dec 10, 2026): https://github.com/kuraneko1/llama.cpp-qsa-sidecar
14. **jackryan225/ModelSmith** (`MIT` — `--draft-temp-scale 0.70` Leviathan config): https://github.com/jackryan225/ModelSmith
