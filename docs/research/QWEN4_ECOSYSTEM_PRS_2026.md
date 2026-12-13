# Qwen4 (`Qwen4-35B-A3B`) Ecosystem PRs, Kernels, Edge Runtimes & Community Quants — Exhaustive Survey (Dec 8, 2026)

> **Date & Verification Standard:** Live-verified on **2026-12-08** against GitHub REST & Search APIs, raw upstream source/LICENSE files, Hugging Face Hub APIs (`model`/`dataset`/`commits`/`discussions`), arXiv preprints, and web search. Every PR/issue number, status (`MERGED`/`OPEN`/`CLOSED`), date, author, SHA, byte count, benchmark, and license below comes from primary sources checked on 2026-12-08; derived analytical calculations are explicitly marked.
>
> **Companion docs (not duplicated here):** For baseline `Qwen/Qwen4-35B-A3B` `config.json` tables, exact RMSNorm/HC/PLE/GDN/QSA equations, and `ggml-hexagon` v81 ISA basics, see [ONLINE_RESEARCH_2026.md](file:///docs/ONLINE_RESEARCH_2026.md). For heterogeneous unified-memory systems (`Hyperflare`, Apple M5, Strix Halo, SM8850 SLC/NoC), see [HYPER_INFERENCE_RESEARCH_2026.md](file:///docs/HYPER_INFERENCE_RESEARCH_2026.md). For rejected designs, see [NO_GO_GRAVEYARD.md](file:///docs/NO_GO_GRAVEYARD.md).
>
> **Survey Scope:** **21 GitHub repositories**, **18+ Hugging Face model/dataset repos**, **150+ unique GitHub PRs/issues & HF discussions** (head PRs verified through `llama.cpp#34102`, `vllm#72659`, `sglang#56361`, `ik_llama.cpp#3116`, `fla#2040`, `TensorRT-LLM#23534`, `Strata#8809`, `mlx-lm#2141`, `MNN#5291`, `LiteRT-LM#4977`, `executorch#26051`), **16+ community quant families**, and **6 papers** (`arXiv:2601.07372`, `arXiv:2602.06036`, `arXiv:2604.18556`, `arXiv:2605.00649`, `arXiv:2611.13413`, `arXiv:2611.37561`).

---

## Executive Summary — Top 10 Concrete Findings for Harmony

1. **Dual-Anchor Hybrid `MTP + DFlash2` (`DMTP`, `arXiv:2611.37561`, `sglang#55468`):** A brand-new public checkpoint ([`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp), 359M BF16, Apache-2.0) runs Qwen4's native `blk.40` MTP to emit `T1`, injects a rank-256 linear residual `E(T1) += W_up W_down RMSNorm(h_MTP)` (no SiLU), and runs dual-anchor DFlash2 on `[A, T1, MASK ×6]`. Reports **+14.4% to +35.6% AL** and **+17.1% to +23.75% serving throughput** (macro avg AL **`3.5528`** across 128K-input benchmarks; `4.6154` GSM8K, `4.3418` MATH-500, `3.8757` MBPP, `3.8242` HumanEval).
2. **Cutting Draft `lm_head` Bandwidth 4×–8× (Two Orthogonal Tricks):** Because `DFlash2` and `MTP` both multiply against the full `248,320 × 2048` `output.weight`, two zero-quality-loss proposals dominate: (a) **`sglang#55374` (`--speculative-token-map`)** restricts draft proposals to frequent token IDs while verifying over the full 248K vocab; (b) **`gostar77` Radiance MTP** keeps a **2-bit copy of `lm_head` (~127 MB)** to shortlist top-8 candidates, then rescores *only those 8 rows* against the INT8 `lm_head` (**4× less draft head traffic**!).
3. **Hexagon-Specific Sparse QSA RFC (`llama.cpp#34018`, "TileWeave"):** Stock `qwen4exp.cpp` materializes a dense `[n_kv, n_tokens]` F16 mask (**1.2–2.4 GiB** at 32K–64K ctx, crashing Hexagon's 3.5 GiB CDSP VA window!). Conversely, naive `Br=1` per-query sparse attention hits a **75.1 GiB DRAM read floor** (`1792 × 2048 × 2 × 2 × 512 B × 10L = 1,186 ms` at 63.3 GB/s). Combining compact `I32` pool row-lists (`llama.cpp#33007`) + query-tile unioning (`TileWeave`) + **indexer bypass when `n_kv <= 2048` (`llama.cpp#33873`)** removes both cliffs.
4. **Forensic Root-Cause of `omko-ai/Qwen4-35B-A3B-QNN` (`49.69 s` TTFT & `0.189` KLD):** Direct inspection of `config.json` proves `omko-2bit` (`QAIRT 2.51.200`, **OOML v1.0 — non-Apache!**) only compiles static graphs for **`decode_T: [1, 16]`** (`q2_ar1_cl16384`, `q2_ar16_cl16384`). A 2,000-token prompt executes **125 sequential `T=16` calls** (`397.5 ms`/chunk = **`40.25 tok/s`**), each triggering cold-expert thrashing against an un-prioritized `C=176/256` mailbox cache (`init: [0..175]`, `refill_delay: 0`) without wave-partitional or layer-wise prefill. Meanwhile, its rotated **~2.53 bpw `dtt25`** experts achieve **`0.189` KLD** (`86.9%` top-1) — **55% lower KLD** than unrotated `bartowski IQ2_XS` (`0.421`), directly validating Harmony's FWHT rotation + mixed precision!
5. **Engram Hot-Row Caching & Deferred Prefetch (`llama.cpp#34015`, `#33976`, `SlackTier` `arXiv:2611.13413`):**
   - Deferring the PLE gather from graph start until right before `blk.1` (`#34015`) hides `O_DIRECT`/`madvise` latency behind `token_embd` + full `blk.0` execution.
   - `SlackTier` measures a **1M-row LRU cache (264 MB on 384M-row DeepSeek-V4.1)** hitting **~74%** on coding agents (OpenHands/SWE-agent) and **~35%** on WildChat; scaling beyond 1%→5% adds only 3–8 pp. On Qwen4's smaller `160M`-row table, **256 MiB** holds `~1.02M` `BF16` rows (`0.65%`), `~1.86M` `Q8_0` rows (`1.16%`), or **`~1.97M` `FP8 E4M3` rows (`1.23%`)** — making a **64–256 MiB 4-way set-associative host cache** (`#33976`) with **dynamic admission** high-ROI for coding agents!
   - **BF16 vs Q8_0 vs FP8 E4M3 Engram quality verified:** `Q8_0` (`21.76 GB`) matches `BF16` (`40.96 GB`) at **`0.0352` KLD** (Unsloth); `FP8 E4M3` (`20.48 GB`, single scale = **128 B exact HVX vector**) trails `BF16` by only **`+0.0027` KL** (`0.1566 → 0.1593`, `91.15% → 91.03%` top-1 across 651,762 tokens in `gostar77`!).
6. **Gated DeltaNet Chunked WY Fusions (`llama.cpp#33831`, `fla#2031–#2034`):** Upstream `ggml-hexagon` merged chunked HMX GDN prefill (`#33831`, **`+19.4%` 4K prefill** on Qwen3.5-4B, `4,324 → 5,162 tok/s`), fixing a **GDN replay DMA FIFO bug** and a **ubatch-1 `SSM_CONV+CONCAT+CPY+SILU` fusion miss**. Meanwhile `fla#2032` & `#2034` fuse the `(I+A)^{-1}` triangular solve + WY `w/u` + inter-chunk state recurrence & output into single-CTA VTCM/SRAM-resident passes, cutting `S` traffic **32×–64×** (`124 KiB/head` at `BT=32`, `208 KiB/head` at `BT=64` — 8 concurrent heads fit inside Harmony's 8 MB VTCM!).
7. **Long-Context Calibration Eliminates `128K–384K` NLL Drift (`gostar77/qwen4-35b-a3b-hessians`):** Short-context-only GPTQ calibration (`≤20.8K` tokens) causes measurable NLL drift in the **`128K–384K`** band. Mixing 3 long agentic traces (`563K, 660K, 787K` tokens) into calibration eliminated 1M-context drift *and* improved short-context p99.9 KL (`11.86 → 11.52`). Also identified **38 extreme outlier experts** (of 10,240) and **35 under-routed experts** (2 never routed in 2.44M tokens!).
8. **Critical Cross-Engine Correctness Bugs Found (Audit Harmony Immediately!):**
   - `llama.cpp#33778` (MERGED): `blk.40.nextn.hnorm` is **one global 8192-dim RMSNorm**, NOT 4×2048 grouped (note: HF `transformers` PR `#51678` had `group_size=hidden_size`, disagreeing with vLLM/SGLang/BF16 eval!).
   - `llama.cpp#33879` & `Strata#8806`: Wrong DFlash2 tap (`output`/mean instead of `attn_mix` / `block-input` of `[20,24,28,32,36]`) **silently halves structured decode** (`+113%` speedup when fixed in `Strata#8806`!).
   - `z-lab/dflash#180`: `GroupedDynamicCausalConv` bug on **short verification blocks** (`L < 8`, e.g., context tail!).
   - `mlx-lm#1798`: Missing `1/sqrt(head_v_dim)` readout scale in `gated_delta_update` causes incoherent output on real weights.
   - `sglang#56346`: Empty/all-masked tiles in sparse GQA produce **NaN** without tail masking on `row_topk`.
   - `vllm#72629`: Never reserve `num_speculative_tokens` extra full hybrid state blocks for PLE `short_conv` (saves **12.4 MiB/request** on vLLM; only shift a single widened conv buffer!).
   - `ik_llama.cpp#3105` & `#3107`: Pooled indexer `top_k` abort when `floor(n_kv / 4) % 32 != 0`; never repack `ple_conv1d`!
   - `LiteRT-LM#3439`: Speculative decode forgetting to commit turn-final stop token drops `<|im_end|>` across multi-turn history.
9. **Verified Official `Qwen4-35B-A3B` Behavioral Quirks (HF Discussions `#121`, `#123`):**
   - **Thinking-off multi-turn amnesia (`#121`, `Strata#8534`):** With `reasoning_effort="off"`, the model frequently ignores earlier user turns (reproduced on BF16/CUDA/SYCL/llama.cpp/Ollama!).
   - **Preserved-thinking narration loop (`#123`):** In multi-step agent loops with `preserve_thinking=true` facing repeated tool errors, even official FP8 gets stuck repeating *"Alright, I'm going to run the command now..."* — fixed by `presence_penalty=1.5` + explicit thinking budget force-close (`</think>`).
10. **Control Tensor Quantization Cliff (`llama.cpp#33685`):** Protecting `ssm_beta`, `ssm_alpha`, `ple_conv1d` and flooring `hc_*` hyper-connections to `Q8_0` cuts `Q2_K` Mean KLD by **`-51.5%`** (`0.9454 → 0.4581`, Top-1 `64.2% → 74.3%`) while avoiding BF16 `hc_*`'s extra `481–564 MiB` / `-2.7%..-3.9%` decode hit.

---

## 1. `ggml-org/llama.cpp` — Complete Qwen4 Ecosystem PR & Issue Registry

**Repository:** [`https://github.com/ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) | **License:** `MIT` (verified `LICENSE`) | **Head scanned:** `#34102` (2026-12-08)

### 1.1 Architecture Support, GGUF Metadata, Conversion & Core Quirks

| PR / Issue | Status | Date | Author | Title / Key Details & Numbers |
|---|---|---|---|---|
| [`#33626`](https://github.com/ggml-org/llama.cpp/pull/33626) | **MERGED** | 2026-12-03 | `@ngxson` | **`model: qwen4`** (merge SHA `74e7f44650e264c311e777cd894e24f9847dc050`, ~`b12973`). Core `qwen4exp` arch (`src/models/qwen4exp.cpp`, `conversion/qwen4exp.py`) matching `huggingface/transformers#51678`. Merges 4 tensor pairs (`hc_{attn,ffn}_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) and pre-adds `+1.0` to zero-centered RMSNorm weights during GGUF export. |
| [`#31072`](https://github.com/ggml-org/llama.cpp/issues/31072) | CLOSED | 2026-12-08 | `@0wwafa` | `Get ready for qwen4` — umbrella readiness tracker (closed after full `qwen4exp` landing). |
| [`#33685`](https://github.com/ggml-org/llama.cpp/pull/33685) | OPEN | 2026-12-04 | `@fish2lab` | **`quant : protect qwen4exp control tensors and floor hc_* to Q8_0`** — keeps `ssm_beta`, `ssm_alpha`, `ple_conv1d` unquantized and floors `hc_*` to `≥ Q8_0`. On `Q2_K`: **Mean KLD `0.9454 → 0.4581` (`-51.5%`), Top-1 `64.2% → 74.3%`**. Notes keeping `hc_*` in BF16 (~685 MB) adds `481–564 MiB` (`+1.40%` on `Q4_K_M`, `+2.36%` on `Q2_K`) and costs `-2.7%..-3.9%` decode on A100. |
| [`#33849`](https://github.com/ggml-org/llama.cpp/pull/33849) | OPEN | 2026-12-07 | `@beanscrack` | `convert : qwen4exp accept a merged (ModelOpt) n-gram PLE table` — supports single un-sharded PLE tensors exported by NVIDIA ModelOpt (vs 128-shard HF default). |
| [`#33853`](https://github.com/ggml-org/llama.cpp/pull/33853) | OPEN | 2026-12-08 | `@Veilwalker` | `model : fix fused QKV support in qwen4exp` — fixes graph wiring for merged QKV projections. |
| [`#33786`](https://github.com/ggml-org/llama.cpp/pull/33786) | **MERGED** | 2026-12-05 | `@eltkeyyy` | `model : apply control vectors in qwen4exp`. |
| [`#33843`](https://github.com/ggml-org/llama.cpp/issues/33843) | OPEN | 2026-12-07 | `@Norhiro` | **LoRA quirk:** `convert_lora_to_gguf.py` emits unmerged `attn_qkv`/`attn_gate` and `ssm_beta`/`ssm_alpha`, failing to load on merged `attn_qkv_gate`/`ssm_beta_alpha` GGUFs. |
| [`#34019`](https://github.com/ggml-org/llama.cpp/issues/34019) | OPEN | 2026-12-07 | `@namastex888` | PEFT 0.22 `unsloth_fused_expert_lora` 3D MoE tensor support for `qwen4exp`. |
| [`#33764`](https://github.com/ggml-org/llama.cpp/issues/33764) | OPEN | 2026-12-05 | `@unamedkr` | Intel AutoRound mixed `compressed-tensors` (`MXFP8` n-gram table + `MXFP4` experts) fails conversion with misleading `source weight scale is missing`. |
| [`#33751`](https://github.com/ggml-org/llama.cpp/issues/33751) | OPEN | 2026-12-06 | `@Quaerendir` | **Batch-split divergence bug:** Greedy outputs depend on `-ub` / prompt checkpoint split (even on CPU `-ngl 0` and CUDA GB10), causing `/v1/chat/completions` to diverge from `/completion`. |
| [`#33743`](https://github.com/ggml-org/llama.cpp/issues/33743) | OPEN | 2026-12-04 | `@Jimbo-Works` | **Template bug:** Server unconditionally injects `enable_thinking=true`; `reasoning_effort="off"` returns HTTP 500. |
| [`#33752`](https://github.com/ggml-org/llama.cpp/issues/33752) | CLOSED | 2026-12-07 | `@sidsivakumar67` | **Tool-call parser bug:** Empty parameter value containing a single newline swallows the next parameter. |
| [`#33969`](https://github.com/ggml-org/llama.cpp/issues/33969) | CLOSED | 2026-12-08 | `@sinfee` | Vision OCR regression after commit `8f50b1db9` (dense table OCR dropped `53–56/60 → 12–28/60`, invented cells). |
| [`#33940`](https://github.com/ggml-org/llama.cpp/issues/33940) / [`#33941`](https://github.com/ggml-org/llama.cpp/issues/33941) | OPEN | 2026-12-08 | `@jds1-ai` | SYCL BF16 traps: per-slice fallback crushes `ggml-org Q4_K_M` (BF16 `hc_*`) to **`~5 t/s` vs `~65 t/s`** (`UD-Q4_K_XL`); oneDNN BF16 GEMM non-determinism gives **self-KLD `0.008`** on greedy runs! |
| [`#33789`](https://github.com/ggml-org/llama.cpp/issues/33789) | OPEN | 2026-12-06 | `@RsRensan` | Windows silent exit-1 crash on longer Chinese prompts (English prompts work). |
| [`#33827`](https://github.com/ggml-org/llama.cpp/issues/33827) | CLOSED | 2026-12-06 | `@katherinefisher1111-cmd` | Vulkan `gfx1151` (Strix Halo) crash `0xC0000409` whenever decode step has `>1` token (workaround `GGML_VK_DISABLE_COOPMAT=1`). |
| [`#34030`](https://github.com/ggml-org/llama.cpp/pull/34030) / [`#34079`](https://github.com/ggml-org/llama.cpp/issues/34079) | MERGED / OPEN | 2026-12-07/08 | `@ServeurpersoCom` / `@ssakar` | `ggml-alloc: reuse view parents in place` merged, but `#34079` warns it disables CUDA `rms_norm_mul_rope` and `mmvq + GLU` fusions (`#34089` fixes overlap check). |

### 1.2 Dec 7 `blk.40` MTP (`nextn` / `--spec-type draft-mtp`) PRs & Issues

Upstream HF commits `e45bb9529f` (`2026-12-07T12:22:50Z`) and `c93e56b887` (`2026-12-08T06:25:25Z`) replaced only `mtp.*` weights (`blk.40`, shards 31–33).

| PR / Issue | Status | Date | Author | Key Details & Impact |
|---|---|---|---|---|
| [`#33778`](https://github.com/ggml-org/llama.cpp/pull/33778) | **MERGED** | 2026-12-05 | `@am17an` | **CRITICAL FIX (closes [`#33723`](https://github.com/ggml-org/llama.cpp/issues/33723)):** `nextn.hnorm` (`mtp.pre_fc_norm_hidden`) MUST be **one global RMSNorm over all `hc * n_embd = 8192` dims**, NOT 4 grouped 2048-dim streams! Notes `transformers#51678` erroneously wrote `group_size=hidden_size`, conflicting with vLLM, SGLang, and BF16 eval! |
| [`#33702`](https://github.com/ggml-org/llama.cpp/pull/33702) | **MERGED** | 2026-12-05 | `@am17an` | **MTP `eh_proj` single-GEMM fusion:** Reshapes `[2*n_embd, hc, n_tokens]` → `[4096, 4*n_tokens]` before `eh_proj` instead of `n_tokens` separate `M=4` GEMMs. Eliminated **5.7 ms per 512-tok ubatch (~90 ms on 8K prefill)** on DGX Spark (MTP prefill overhead was 9–10%). |
| [`#29143`](https://github.com/ggml-org/llama.cpp/pull/29143) | **MERGED** | 2026-12-05 | `@Shreesh-Sree` | **`d2t` draft-vocabulary trim** for MTP speculative decoding (qwen35 pattern, directly portable to Qwen4's 248K vocab). |
| [`#26827`](https://github.com/ggml-org/llama.cpp/pull/26827) | MERGED | 2026 | — | `fix(mtp): serialize multi-ubatch decode execution` — fixes race conditions/hangs on long prefills when `draft-mtp` is enabled. |
| [`#27210`](https://github.com/ggml-org/llama.cpp/pull/27210) | CLOSED | 2026-12-06 | `@stew675` | `spec : add adaptive MTP draft depth (draft-mtp-adaptive)` — dynamically adjusts `n_max` using rolling acceptance EWMA. |
| [`#33673`](https://github.com/ggml-org/llama.cpp/issues/33673) | OPEN | 2026-12-06 | `@wOvAN` | CUDA illegal memory access with `draft-mtp` depth `>= 2` on `qwen4exp` MTP replay path. |
| [`#30368`](https://github.com/ggml-org/llama.cpp/issues/30368) | OPEN | 2026-12-05 | `@Vardaan97` | `qwen4exp` + `draft-mtp` + `--kv-unified` + `--parallel N>1` hits `decode: Compute error`. |
| [`#30860`](https://github.com/ggml-org/llama.cpp/issues/30860) | OPEN | 2026-12-04 | `@sunmark2-blip` | `qwen4exp` + `draft-mtp` aborts with `GGML_ASSERT(buffer)` in `llm_graph_input_kpool::set_input` at server start. |

### 1.3 `DFlash` & `DFlash2` Draft Verification PRs

| PR / Issue | Status | Date | Author | Key Details & Measured Numbers |
|---|---|---|---|---|
| [`#22105`](https://github.com/ggml-org/llama.cpp/pull/22105) | **MERGED** | 2026-06-28 | `@ruixiang63` | Initial DFlash speculative decoding support (`--spec-type draft-dflash`). |
| [`#27342`](https://github.com/ggml-org/llama.cpp/pull/27342) | **MERGED** | 2026-08 | — | Adds **DFlash2** support (`GroupedDynamicCausalConv` + rank-256 `CandidateSelector`). |
| [`#30927`](https://github.com/ggml-org/llama.cpp/pull/30927) | **MERGED** | 2026-10-22 | `@ggerganov` | `model : fix qwen4exp layer inputs for DFlash drafters` — exposed 4-stream **mean** (correct for `ggml-org` Qwen3.8-Flash-Next draft: 46% vs 26% accepted, **wrong** for RadixArk Qwen4!). |
| [`#33695`](https://github.com/ggml-org/llama.cpp/pull/33695) | OPEN | 2026-12-07 | `@n-belokopytov` | **`qwen4 : Qwen4-35B-A3B - add DFlash2 support and a conversion path`** — follows `winjw7/llama.cpp@eba0494`. On `UD-Q6_K` + Q8 PLE + RadixArk Q8 DFlash2 (depth 5, F16 KV): **1.35× aggregate decode**, **87% accept on code**. |
| [`#33879`](https://github.com/ggml-org/llama.cpp/pull/33879) | OPEN | 2026-12-06 | `@vmfu` | **Per-draft feature-tap selection** (`flag`, GGUF metadata, startup self-test). Distinguishes `mean` (`0.852` tok/blk, `pos0=0.481`) vs **`attn_in_next` / `post_next_hc_mix`** (`1.630` tok/blk, `pos0=0.704`; quant-mind 13-tap sweep: **`3.26` vs `<=2.40`** tok/step!). Required for both `RadixArk/Qwen4-35B-A3B-Dflash2` and Qwen Team `D-MTP` (`feature_source: post_next_hc_mix`). |
| [`#32016`](https://github.com/ggml-org/llama.cpp/pull/32016) | **MERGED** | 2026-11-14 | `@ruixiang63` | Unified refactor of DFlash-based speculative methods (`dflash`/`dspark`). |
| [`#32045`](https://github.com/ggml-org/llama.cpp/pull/32045) | OPEN | 2026-11-12 | `@agenticocho` | **Bugfix:** Roll back draft KV cache for rejected positions inside `DFlash accept()`. |
| [`#33537`](https://github.com/ggml-org/llama.cpp/pull/33537) | OPEN | 2026-12-05 | `@LLLeix` | Slice output rows in DFlash draft graphs to eliminate reserve-buffer VRAM bloat. |
| [`#31506`](https://github.com/ggml-org/llama.cpp/pull/31506) | **MERGED** | 2026-11-03 | `@am17an` | Copy target hidden features via device-to-device copies (eliminates host bounce). |
| [`#30111`](https://github.com/ggml-org/llama.cpp/pull/30111) | **MERGED** | 2026-10-08 | `@hthadicherla` | Fix DFlash shared `output.weight` head binding & tied-weight metadata lookup. |
| [`#25823`](https://github.com/ggml-org/llama.cpp/pull/25823) | **MERGED** | 2026-07-18 | `@ruixiang63` | Rotate injected K/V cache when DFlash uses quantized KV cache. |
| [`#25166`](https://github.com/ggml-org/llama.cpp/pull/25166) | OPEN | 2026-07-06 | `@Salanfeng` | **`hexagon: allow dflash lm-head offload experiment`** — directly relevant to offloading DFlash `248K` `lm_head` across Hexagon/CPU! |
| [`#25246`](https://github.com/ggml-org/llama.cpp/pull/25246) / [`#26958`](https://github.com/ggml-org/llama.cpp/pull/26958) | **MERGED** | 2026-07/08 | `@ruixiang63` | `--spec-draft-p-min` probability cutoff & backend sampling for DFlash/DSpark. |
| [`#33586`](https://github.com/ggml-org/llama.cpp/pull/33586) | OPEN | 2026-12-04 | `@praneshgo` | Verify drafts on backend when backend sampling is active (avoids D2H logits transfer). |
| [`#26636`](https://github.com/ggml-org/llama.cpp/pull/26636) / [`#33728`](https://github.com/ggml-org/llama.cpp/issues/33728) | MERGED / OPEN | 2026 | — / `@avifenesh` | Multi-device `ctx_other` backend registration; converter `TypeError` in `set_vocab` on Qwen4 targets (`#33728`, fixed by `#33695`). |

### 1.4 Engram / PLE (`per_layer_token_embd`) Streaming, Offloading & Caching PRs

| PR | Status | Date | Author | Key Details & Impact |
|---|---|---|---|---|
| [`#19654`](https://github.com/ggml-org/llama.cpp/pull/19654) | CLOSED | 2026-02-16 | `@ChrisStewie404` | Early DeepSeek Engram (`arXiv:2601.07372`) prototype PR. |
| [`#28136`](https://github.com/ggml-org/llama.cpp/pull/28136) | CLOSED | 2026-09-25 | `@coder543` | **Direct disk reads (`pread`/`O_DIRECT`) for lazy PLE table:** **`>2×`–`3×` real-world prefill speedup** on DGX Spark GB10 (`~300 → 700+ tok/s`) by eliminating Linux `mmap` page-fault serialization! |
| [`#30772`](https://github.com/ggml-org/llama.cpp/pull/30772) | CLOSED | 2026-10-19 | `@Vemloir` | `llama : add direct disk row reader mode (-lzm direct) for PLE tensors`. |
| [`#31185`](https://github.com/ggml-org/llama.cpp/pull/31185) | **MERGED** | 2026-11-09 | `@pwilkin` | **External PLE file loading (`--ple`, `--no-ple`, `--ple-only`):** Enables hot-swapping `BF16` / `Q8_0` / `IQ4_NL` PLE shards independently of backbone quant. |
| [`#33380`](https://github.com/ggml-org/llama.cpp/pull/33380) | **MERGED** | 2026-12-01 | `@ggerganov` | `qwen4exp : simplify the PLE conv graph` (dilated-3 `kernel=4` causal depthwise conv). |
| [`#33976`](https://github.com/ggml-org/llama.cpp/pull/33976) | OPEN | 2026-12-07 | `@ZYismydog` | **4-way set-associative host RAM cache for hot PLE rows:** Dequantizes rows on host, uploads `ple_embd` as `F32` graph input, avoids cross-backend graph split on `ggml_get_rows`, skips redundant `llama_prefetch_rows` syscalls, and removes per-step `std::vector` allocations. |
| [`#34015`](https://github.com/ggml-org/llama.cpp/pull/34015) | OPEN | 2026-12-07 | `@CaptainJack2491` | **Defer PLE gather until right before `blk.1`:** Previously `build_inp_ple()` placed `ggml_get_rows` at node 0, stalling immediately after `madvise(MADV_WILLNEED)`. Moving it after `blk.0` overlaps disk prefetch with `embed_tokens` + Layer 0! |
| [`#33885`](https://github.com/ggml-org/llama.cpp/pull/33885) | CLOSED | 2026-12-07 | `@taking-lying-flat` | **Multimodal PLE boundary bugfix:** Recovers PLE n-gram predecessors in temporal/`y`/`x` order when `-ub` splits visual tokens sharing a temporal position (including the first text token after an image). |
| [`#33703`](https://github.com/ggml-org/llama.cpp/pull/33703) | CLOSED | 2026-12-04 | `@AshrafAhmed9` | Keep PLE in device buffer on UMA devices when `--lazy-mode off`. |

### 1.5 Gated DeltaNet Chunked Prefill, Fusion & Replay/Rollback PRs

| PR | Status | Date | Author | Key Details & Impact |
|---|---|---|---|---|
| [`#31669`](https://github.com/ggml-org/llama.cpp/pull/31669) | **MERGED** | 2026-11-23 | `@am17an` | **`GDN: use replay instead of rollback`:** Replaces mathematically fragile reverse state rollback across CUDA, Vulkan, Metal, **Hexagon**, OpenCL, WebGPU with clean replay from pre-block state (zero numerical state drift under rejection!). |
| [`#33831`](https://github.com/ggml-org/llama.cpp/pull/33831) | **MERGED** | 2026-12-05 | `@max-krasnyansky` | **`hexagon: optimized Gated Delta Net and improved fusion`:** Adds chunked HMX GDN prefill (`htp_gdn_hmx_batch_worker`), per-HVX DDR scratchpad (keeps DSP worker stacks small), **fixes GDN replay DMA FIFO bug**, fixes **ubatch-1 `SSM_CONV+CONCAT+CPY+SILU` fusion miss** (eliminated prompt-length perf cliff!), adds 4/8-row batched FP16 RMSNorm. **`+19.4%` 4K prefill** (`4,324 → 5,162 tok/s` Qwen3.5-4B on v85). |
| [`#33868`](https://github.com/ggml-org/llama.cpp/pull/33868) | **MERGED** | 2026-12-08 | `@am17an` | `CUDA: fuse the GDN conv state and prologue chains` (companion `#34076` for non-warp32 AMD wavefronts). |
| [`#33749`](https://github.com/ggml-org/llama.cpp/pull/33749) | OPEN | 2026-12-04 | `@scientist42-lab` | Skip GDN MMA chunked prefill path when `keep_rs` (intermediate state capture for speculative verify) is enabled! |
| [`#30183`](https://github.com/ggml-org/llama.cpp/pull/30183) / [`#30359`](https://github.com/ggml-org/llama.cpp/pull/30359) / [`#30360`](https://github.com/ggml-org/llama.cpp/pull/30360) | OPEN | 2026-12-05 | `@wanghqc` | **OpenCL (Adreno!) GDN optimizations:** Chunkwise GDN prefill + row fold (`#30183`), read input state directly from recurrent cache (`#30360`), write snapshots straight into recurrent cache (`#30359`) — zero extra state copy! |
| [`#32765`](https://github.com/ggml-org/llama.cpp/pull/32765) | OPEN | 2026-12-07 | `@shan18` | Support rectangular (`d_k != d_v`) GDN states. |
| `#22967` / `#22587` / `#31762` | Historical | 2026 | — | Early RFC for chunked `fused_gdn_ch` prefill (`#22967`), CUDA state-coalescing (`#22587`), SYCL ESIMD (`#31762`). |

### 1.6 Hyper-Connections (`GatedResidual` / `dsv4-hc`), MoE Streaming & Wave-Partitional Prefill

| PR / Issue | Status | Date | Author | Key Details & Impact |
|---|---|---|---|---|
| [`#33565`](https://github.com/ggml-org/llama.cpp/pull/33565) | MERGED | 2026-12 | — | `ggml-hexagon` `dsv4-hc-ops.c` (84 KB) fused hyper-connection ops on Hexagon. |
| [`#33707`](https://github.com/ggml-org/llama.cpp/pull/33707) | **MERGED** | 2026-12-06 | `@3219378872` | CUDA: fuse 3-op `SIGMOID → SCALE(2.0) → DSV4_HC_POST` for `qwen4exp`. |
| [`#33710`](https://github.com/ggml-org/llama.cpp/pull/33710) / [`#33711`](https://github.com/ggml-org/llama.cpp/issues/33711) | OPEN | 2026-12-08 | `@anothergasteizone` | Vulkan regression since `#31028`: `HC_POST_GATE` fusion stopped matching `qwen4exp`; `#33710` restores it. |
| [`#34052`](https://github.com/ggml-org/llama.cpp/pull/34052) / [`#34062`](https://github.com/ggml-org/llama.cpp/pull/34062) | OPEN | 2026-12-08 | `@vanlee-araujo` / `@anujj` | CUDA fuse HC pre/post weights (`#34052`); BF16 `hc_pre`/`hc_post` on CPU+CUDA (`#34062`). |
| [`#25294`](https://github.com/ggml-org/llama.cpp/pull/25294) | OPEN | 2026-07-04 (upd 10-27) | `@freedomljc` | **`llama : stream MoE routed experts from disk` (`--moe-stream-*`):** Device-side `n_slots` expert slab cache per layer, CPU `id-remap` custom op after router top-k, async `O_DIRECT` I/O worker pool (bypasses OS page cache thrashing!), and **Wave-Partitional Prefill** (when a ubatch activates `> n_slots` unique experts, split token-expert assignments into waves where each wave fits `≤ n_slots` so every cold expert is read **once** from SSD per ubatch instead of evicting itself mid-ubatch!). |
| [`#33946`](https://github.com/ggml-org/llama.cpp/pull/33946) | OPEN | 2026-12-08 | `@am17an` | **`llama : layer-wise prefill for host MoE experts` (`LLAMA_LAYERWISE_PREFILL=<G>`):** Processes multiple ubatches over a group of `G` layers before advancing, uploading each host/SSD expert **once per mega-batch** instead of once per ubatch! |
| [`#33963`](https://github.com/ggml-org/llama.cpp/pull/33963) | OPEN | 2026-12-08 | `@am17an` | `moe-cache : look up and fill the cache within the graph` (avoids host graph-split stalls). |
| [`#33248`](https://github.com/ggml-org/llama.cpp/pull/33248) / [`#33966`](https://github.com/ggml-org/llama.cpp/pull/33966) / [`#34056`](https://github.com/ggml-org/llama.cpp/pull/34056) | OPEN / **MERGED** / OPEN | 2026-12-07/08 | `@kisasexypantera94` / `@gaugarg-nv` / `@arrase` | Disk-backed host MoE cache (`#33248`), skip direct I/O when expert already pinned (`#33966`, merged 12-07), auto-size `--moe-cache-mib` (`#34056`). |
| [`#33970`](https://github.com/ggml-org/llama.cpp/issues/33970) | OPEN | 2026-12-08 | `@sbmthakur` | **RAM-tight eviction trap:** Default `--cache-ram` silently evicts `mmap`'d `--n-cpu-moe` experts from OS page cache, slowing requests from **seconds to minutes**! |
| [`#34046`](https://github.com/ggml-org/llama.cpp/pull/34046) | OPEN | 2026-12-08 | `@stornic56` | Move `inp_out_ids` crop before `wo` (`attn_output`) in the **last layer** during prefill (skips computing unused prefill tokens through layer 39's `o_proj` & MoE!). |

### 1.7 KV+SSM Unified Checkpoints / Prefix Cache & QSA / 1M RoPE PRs

> **Note on YaRN & Attention Sinks in Qwen4:** Unlike older models that stretch a shorter window with YaRN or prepend learned attention-sink biases (`gpt-oss`), `Qwen4-35B-A3B` has **no attention-sink scalars** and **native 1,048,576-token RoPE (`theta = 10,000,000`, `partial_rotary_factor = 0.25`, `rotary_dim = 64`)** — no YaRN scaling is required! Precision risk at 1M tokens is strictly **FP32 angle reduction** (`pos * freq` loses mantissa bits above ~100K unless using double-precision / Cody-Waite modular reduction, which Harmony already implements!).

| PR / Issue | Status | Date | Author | Key Details & Measured Numbers |
|---|---|---|---|---|
| [`#25592`](https://github.com/ggml-org/llama.cpp/pull/25592) | OPEN | 2026-12-05 | `@krim404` | Fix hybrid/recurrent server checkpoint handling (`#24055`; follows `#22384`/`#28194` where KV+SSM slot restores forced full prompt recompute). |
| [`#34087`](https://github.com/ggml-org/llama.cpp/pull/34087) / [`#34101`](https://github.com/ggml-org/llama.cpp/pull/34101) | OPEN | 2026-12-08 | `@ynankani` / `@ServeurpersoCom` | Capture prompt checkpoints mid-prefill (`#34087`) and thin old checkpoints by min-step spacing (`#34101`) to cap RAM blowup on 60 MiB/ckpt GDN states! |
| [`#33379`](https://github.com/ggml-org/llama.cpp/pull/33379) / [`#27624`](https://github.com/ggml-org/llama.cpp/pull/27624) | OPEN | 2026-12-05/06 | `@praneshgo` / `@zupengwang` | Snapshot speculative sampler RNG on checkpoint restore (`#33379`); clear stale recurrent state on LRU slot reuse (`#27624`). |
| [`#34018`](https://github.com/ggml-org/llama.cpp/issues/34018) | OPEN RFC | 2026-12-07 | `@Kyoufi` | **`hexagon, qwen4exp: TileWeave O(1) sparse QSA attention with compact I32 pool masks`:** Quantifies why dense `[n_kv, n_tokens]` F16 mask explodes to **1.2–2.4 GiB** at 32K–64K ctx (`ub=1792`), crashing Hexagon's 3.5 GiB VA, while naive `Br=1` hits a **75.1 GiB DRAM read floor** (`1,186 ms` @ 63.3 GB/s → `~307–346 tok/s`). Proposes query-tile (`Br > 1`) pool union with compact `I32` masks! |
| [`#33007`](https://github.com/ggml-org/llama.cpp/pull/33007) | OPEN | 2026-12-07 | `@am17an` | **`qwen4exp : attend to the QSA selection through K/V row lists`** (`ggml_flash_attn_ext_rows`, refs `#32181` sequence isolation): eliminates full-cache `[n_kv, n_tokens]` mask materialization & scan! |
| [`#30815`](https://github.com/ggml-org/llama.cpp/pull/30815) | OPEN | 2026-12-07 | `@sanmai` | **QSA chunking prototype** (`UD-Q4_K_XL` VRAM wins): at `ub=4096`, `chunk=2048` drops CUDA compute scratch **`5,046 → 4,076 MiB` (`-19%`)**, prefill `1,271 → 1,287 tok/s`; at `ub=8192`, **`9,237 → 6,885 MiB` (`-25.5%`)**! |
| [`#33873`](https://github.com/ggml-org/llama.cpp/pull/33873) | OPEN | 2026-12-06 | `@abdelkareemkobo` | **Bypass QSA lightning indexer when `n_pools <= 512` (`n_kv <= 2048`):** Keeps `scatter_pooled` raw/pooled key writes intact for later transitions, skips `q_idx` proj, RMSNorm, RoPE, indexer scoring, `top_k`, and mask scatter across all 10 QSA layers — **100% lossless**! |
| [`#33912`](https://github.com/ggml-org/llama.cpp/pull/33912) | OPEN | 2026-12-08 | `@ggerganov` | **FP8 KV cache for `qwen4exp`** (with merged `#33911` Metal & `#33913` CUDA `F8_E4M3` indexer support + `#28392` base OCP-FP8 KV). Key insight: **raw indexer keys need NO scale** because `k_layernorm` after mean-4 pooling is scale-invariant! |
| [`#33682`](https://github.com/ggml-org/llama.cpp/pull/33682) / [`#34075`](https://github.com/ggml-org/llama.cpp/pull/34075) | **MERGED** / OPEN | 2026-12-07/08 | `@milescoviello` / `@nvmmonkey` | CUDA sparse FlashAttention decode for `q8_0` (`#33682`) and `q4_0` (`#34075`, closes `#33776` where `q4_0` silently fell back to **dense** decode!). |
| [`#33978`](https://github.com/ggml-org/llama.cpp/pull/33978) / [`#33990`](https://github.com/ggml-org/llama.cpp/pull/33990) | **MERGED** | 2026-12-07 | `@Whq02` / `@Nn1co` | Metal: skip FA F16 KV scratch on sparse path (`#33978`); enable sparse FA for `F8_E4M3` KV (`#33990`). |
| [`#33774`](https://github.com/ggml-org/llama.cpp/pull/33774) | OPEN | 2026-12-08 | `@MacarPeng` | Zero-copy host-mapped sparse main KV offloading (CUDA+llama). |
| [`#33993`](https://github.com/ggml-org/llama.cpp/pull/33993) / [`#33945`](https://github.com/ggml-org/llama.cpp/issues/33945) | OPEN / CLOSED | 2026-12-07 | `@pepijndevos` / `@MaxwellGreydata` | Unfused 4-head QSA indexer collapsed CUDA decode to **`~12 tok/s` at 100–190K ctx**; `#33993` adds small-batch tile kernel for 4-head indexer. |
| [`#32473`](https://github.com/ggml-org/llama.cpp/pull/32473) | OPEN | 2026-12-08 | `@taking-lying-flat` | Unify scalar M-RoPE positions & fix interleaved IMRoPE fallback. |
| [`#33871`](https://github.com/ggml-org/llama.cpp/issues/33871) | OPEN | 2026-12-07 | `@elvirajagz5-cloud` | CUDA IMA on `~20K` token prefill on `qwen4exp` with `-fa on` (passes with `-fa off`). |

---

## 2. Server Engines, `ik_llama.cpp`, `FLA`, `DFlash2`/`DMTP` & DeepSeek Engram

### 2.1 `ikawrakow/ik_llama.cpp` (`MIT`)

Head scanned: `#3116` (2026-12-08). Notably merged **both** Qwen4 and Qwen4 DFlash2 within 4 days of release:

- **[`#3083`](https://github.com/ikawrakow/ik_llama.cpp/pull/3083) [MERGED 2026-12-04, `@joelfarthing`]:** `model: Qwen4 and Qwen4-MoE (qwen4exp arch)`.
- **[`#3103`](https://github.com/ikawrakow/ik_llama.cpp/pull/3103) [MERGED 2026-12-07, `@joelfarthing`]:** `qwen4: DFlash2 speculative decoding` (building on `#2994` Inkling2 DFlash2).
- **[`#3109`](https://github.com/ikawrakow/ik_llama.cpp/pull/3109) [MERGED 2026-12-07, `@joelfarthing`]:** `qwen4exp: one product for the hyper-connection down and inject projections` (fuses `8192→256` and `8192→4` into single `8192→260` GEMV/GEMM).
- **[`#3107`](https://github.com/ikawrakow/ik_llama.cpp/pull/3107) [MERGED 2026-12-06, `@TolkoDev`]:** **Bugfix:** `iqk : do not repack qwen4exp ple_conv1d with -rtr` (repacking depthwise dilated conv weights corrupts outputs!).
- **[`#3105`](https://github.com/ikawrakow/ik_llama.cpp/issues/3105) [OPEN 2026-12-06, `@shipsnbolts`]:** **Bug:** CPU `iqk_indexer_topk` returns `false` when `n_kv / ratio` (`ratio = 4`) is **not a multiple of 32**, triggering `GGML_ABORT` — good tail-edge test case for Harmony's `dsp/qsa_attn.c`!
- **[`#3060`](https://github.com/ikawrakow/ik_llama.cpp/pull/3060) [MERGED 2026-12-05, `@blublub`]:** `MoE cache: overlap GPU and CPU experts of share-split layers` (same heterogeneous concept as Harmony's DSP + Oryon `tier2_neon.c`!).
- **[`#3079`](https://github.com/ikawrakow/ik_llama.cpp/pull/3079) [MERGED 2026-12-03, `@joelfarthing`]:** In-place `q8_0`/`q4_0` KV writes during speculative verify.
- **[`#3098`](https://github.com/ikawrakow/ik_llama.cpp/pull/3098) [MERGED 2026-12-06, `@Ruslan`]:** Fixes `reasoning_effort: "off"` in `chat_template_kwargs`.
- **[`#3116`](https://github.com/ikawrakow/ik_llama.cpp/pull/3116) [OPEN 2026-12-08, `@joelfarthing`]:** Fixes slow DFlash2 decoding under structured JSON grammar constraints.
- **[`#3097`](https://github.com/ikawrakow/ik_llama.cpp/pull/3097) [OPEN 2026-12-04, `@blublub`]:** Persist prompt cache across server restarts (`LLAMA_PROMPT_PERSIST_DIR`).
- **[`#3084`](https://github.com/ikawrakow/ik_llama.cpp/pull/3084) [MERGED 2026-12-04, `@blublub`]:** Stop per-token KV cell scans at `used_max` (saves scan work when `n_kv << n_ctx`).
- **[`#2978`](https://github.com/ikawrakow/ik_llama.cpp/pull/2978) [OPEN 2026-12-07, `@fijam`]:** Prototype `IQ4_NT` (4-bit nibble-trellis quantization type).

### 2.2 `vllm-project/vllm` (`Apache-2.0`)

Head scanned: `#72659` (2026-12-08; 463 title-matched Qwen4/DFlash/Engram/QSA PRs!). Official day-0 image `vllm/vllm-openai:qwen4` serves `Qwen/Qwen4-35B-A3B-FP8` with `--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'` (reusing MTP step-0 sparse top-512 block indices across MTP steps 1..2, built on `#44420`!).

| PR | Status | Date | Author | Core Innovation / Bugfix |
|---|---|---|---|---|
| [`#72629`](https://github.com/vllm-project/vllm/pull/72629) | OPEN | 2026-12-08 | `@LDD19` | **Zero extra speculative state blocks for PLE `short_conv`:** GDN needs `num_spec_tokens` recurrent snapshot slots, but PLE dilated conv does NOT — widen its single running buffer by `draft_len` and shift by `num_accepted`. Saves **12.4 MiB per request** on block-outermost CUDA pools! |
| [`#72096`](https://github.com/vllm-project/vllm/pull/72096) | OPEN | 2026-12-07 | `@shangrilar` | **Prevent target `NVFP4` KV leak to BF16 DFlash2 drafter:** Target QSA `NVFP4` (`576 B/tok`) vs BF16 DFlash2 (`1,024 B/tok`) mis-priced draft at `288 B/tok` (`3.56×` too small), causing giant `3,776`-tok page padding! |
| [`#72364`](https://github.com/vllm-project/vllm/pull/72364) | OPEN | 2026-12-07 | `@Liuchenbing-2026` | Enable auxiliary hidden states and DSpark/DFlash speculative decoding for `Qwen4Exp`. |
| [`#72130`](https://github.com/vllm-project/vllm/pull/72130) | OPEN | 2026-12-07 | `@shangrilar` | `get_packed_hybrid_block_size` for `BLNHC` packed QSA+GDN hybrid caches. |
| [`#72024`](https://github.com/vllm-project/vllm/pull/72024) | OPEN | 2026-12-07 | `@sawsa307` | Separate KV block pool for DFlash/DSpark sliding-window drafter (replaces `#64611`; companion `#72160` backs only the 2048-tok tail!). |
| [`#71874`](https://github.com/vllm-project/vllm/pull/71874) | **MERGED** | 2026-12-07 | `@askliar` | Fix DFlash crash when allocating a KV slot for a query past `max_model_len`. |
| [`#72422`](https://github.com/vllm-project/vllm/pull/72422) / [`#72349`](https://github.com/vllm-project/vllm/pull/72349) | OPEN | 2026-12-07 | `@zhangxin81` / `@gau-nernst` | Batch native context KV writes for DFlash/DFlash2; fuse QK-norm + RoPE + KV writes in draft. |
| [`#71939`](https://github.com/vllm-project/vllm/pull/71939) | **MERGED** | 2026-12-08 | `@afierka-intel` | XPU `Qwen4`: NVFP4 KV cache, `BLOCK_N=8` QSA launch config, pinned PLE & BF16 KV fixes. |
| [`#72527`](https://github.com/vllm-project/vllm/pull/72527) | OPEN | 2026-12-08 | `@tanpinsiang` | **ROCm OOM bugfix:** Pin PLE table at **exact size** (`40.96 GB` / `20.48 GB`), NOT next power of two (`64 GB` / `32 GB`!). |
| [`#72513`](https://github.com/vllm-project/vllm/pull/72513) | OPEN | 2026-12-08 | `@TimRen01` | Default Engram `cpu_offload=False` on integrated/unified-memory GPUs. |
| [`#71712`](https://github.com/vllm-project/vllm/pull/71712) | OPEN | 2026-12-07 | `@gvlady-modal` | Prevent `fastsafetensors` from bouncing CPU-offloaded Engram/PLE shards through GPU VRAM at load time! |
| [`#70039`](https://github.com/vllm-project/vllm/pull/70039) / [`#63326`](https://github.com/vllm-project/vllm/pull/63326) / [`#72300`](https://github.com/vllm-project/vllm/pull/72300) | OPEN | 2026-12-07 | `@wxsIcey` / `@cpersson-amd` / `@bzantium` | Async Engram prefetch (`#70039`), overlap Engram WKV chain with decoder layers (`#63326`), non-blocking pinned PLE copy (`#72300`). |
| [`#67004`](https://github.com/vllm-project/vllm/pull/67004) | OPEN | 2026-12-07 | `@AntonioAngelino` | Share single host PLE table across multiple engine processes via shared memory. |
| [`#72606`](https://github.com/vllm-project/vllm/pull/72606) / [`#72187`](https://github.com/vllm-project/vllm/pull/72187) | OPEN / **MERGED** | 2026-12-08/06 | `@vadiklyutiy` / `@gau-nernst` | Fused CuTeDSL `qwen4_mega_moe` NVFP4 (`#72606`); SM90 TP=1 skinny GEMM plans (`#72187`). |
| [`#72610`](https://github.com/vllm-project/vllm/pull/72610) / [`#72244`](https://github.com/vllm-project/vllm/pull/72244) | **MERGED** / OPEN | 2026-12-08 | `@gau-nernst` / `@abtraore` | Verified NVFP4 KV cache on **DGX Spark** (`#72610`) and **498K context on single RTX 5090** (`#72244`). |

### 2.3 `sgl-project/sglang` (`Apache-2.0`)

Head scanned: `#56361` (2026-12-08; 723 title-matched PRs!). Richest source of **DFlash2**, **DMTP**, **NPU**, and **Engram** optimizations:

| PR | Status | Date | Author | Core Innovation / Bugfix |
|---|---|---|---|---|
| [`#55182`](https://github.com/sgl-project/sglang/pull/55182) | OPEN | 2026-12-08 | `@Qiaolin-Yu` | **`[Feat] model: Qwen4 day-0 support`** (`Qwen4MoeForConditionalGeneration`). |
| [`#55468`](https://github.com/sgl-project/sglang/pull/55468) | OPEN | 2026-12-08 | `@Qiaolin-Yu` | **`[Feat] spec: DMTP (native MTP T1 + dual-anchor DFlash2) for Qwen4`** — rewrites `#50270` for HC/QSA targets (`DFlashHCDecoderLayer`, `DMTPT1Residual`, `Piggy12/Qwen4-35B-A3B-dmtp`). Details in §2.7! |
| [`#55374`](https://github.com/sgl-project/sglang/pull/55374) | OPEN | 2026-12-08 | `@yz-wqf` | **`Restrict DFlash2 draft candidates to --speculative-token-map`:** Slices `output.weight` rows to a compact frequent-token subset for draft proposal while target still verifies over all 248,320 tokens (**zero kernel changes, lossless!**). |
| [`#55399`](https://github.com/sgl-project/sglang/pull/55399) | OPEN | 2026-12-08 | `@shangrilar` | **Fuse `DFlashGroupedConv.finish` + residual add + next-layer `RMSNorm` + lazy candidate selector:** Eliminates **10 extra kernel launches + 10 `[M, H]` HBM/L2 round-trips per draft step** on the 5-layer RadixArk DFlash2! |
| [`#55377`](https://github.com/sgl-project/sglang/pull/55377) | **MERGED** | 2026-12-08 | `@yz-wqf` | SM120 sparse GQA prefill for QSA. |
| [`#55375`](https://github.com/sgl-project/sglang/pull/55375) / [`#55378`](https://github.com/sgl-project/sglang/pull/55378) | OPEN | 2026-12-08 | `@yz-wqf` | SM120 gated HC mix (1..16 rows) and fused hyper-connection layer boundary. |
| [`#53986`](https://github.com/sgl-project/sglang/pull/53986) / [`#53103`](https://github.com/sgl-project/sglang/pull/53103) | OPEN | 2026-12-08 | `@leonardHONG` | Fuse HC combine/norm + SM100 `tcgen05` `hc_mix`, FlashInfer 0.7.4+ block-sparse QSA prefill (`#53258`). |
| [`#56346`](https://github.com/sgl-project/sglang/pull/56346) | OPEN | 2026-12-08 | `@taoyizhi68` | **NaN Bugfix:** Mask `row_topk` tail and guard empty/all-masked tiles from `NaN` in sparse GQA! |
| [`#56108`](https://github.com/sgl-project/sglang/pull/56108) / [`#55890`](https://github.com/sgl-project/sglang/pull/55890) | OPEN | 2026-12-08 | `@yueguanyu` / `@deft-YWT666` | Fix QSA FP4 KV crash in prefill extraction; reject unsupported generic FP4 KV dtypes. |
| [`#54412`](https://github.com/sgl-project/sglang/pull/54412) | OPEN | 2026-12-08 | `@syang-genai` | **Engram `preadv` load:** Replaces `safetensors` `mmap` (4 KiB page faults taking **16 min** on 2× 94.5 GiB tables!) with direct `preadv` straight into host buffer. |
| [`#52770`](https://github.com/sgl-project/sglang/pull/52770) | **MERGED** | 2026-12-08 | `@kkHuang-amd` | Scheduler-side Engram row staging on HIP (prepares batch rows before forward pass begins!). |
| [`#51065`](https://github.com/sgl-project/sglang/pull/51065) / [`#53686`](https://github.com/sgl-project/sglang/pull/53686) | OPEN | 2026-12-08 | `@YAMY1234` / `@hemist` | Back pinned PLE host table with **Transparent Huge Pages (THP)** (cuts TLB misses on 40 GB random gathers!); file / CXL `dev-dax` backing (`#53686`). |
| [`#56361`](https://github.com/sgl-project/sglang/pull/56361) / [`#55404`](https://github.com/sgl-project/sglang/pull/55404) / [`#54155`](https://github.com/sgl-project/sglang/pull/54155) | OPEN | 2026-12-08 | `@Catherinecttt` / `@zjp-shadow` | **Ascend NPU Qwen4 PRs:** Write PLE verify windows directly into cache rows (`#56361`); zero-sync NPU QSA metadata replay for decode+MTP (`#55404`); fused `hc_combine_and_normalize` + `PLE norm` (`#54155`). |
| [`#56240`](https://github.com/sgl-project/sglang/pull/56240) | OPEN | 2026-12-08 | `@BBuf` | **16 GB GPU Qwen4-35B-A3B recipe:** Pin **32 resident experts/layer** + enable decode CUDA graph! |
| [`#55888`](https://github.com/sgl-project/sglang/pull/55888) | OPEN | 2026-12-08 | `@yz-wqf` | Read only MTP draft shards during startup + sequential page-cache warmup. |
| [`#55441`](https://github.com/sgl-project/sglang/pull/55441) / [`#55563`](https://github.com/sgl-project/sglang/pull/55563) / [`#55449`](https://github.com/sgl-project/sglang/pull/55449) | OPEN | 2026-12-08 | `@vincentzed` / `@decajoin` | Default `mamba_full_memory_ratio = 0.4` (`#55441`); validate Qwen4 thinking overrides (`#55563`); stream tool-call args (`#55449`). |
| [`#56278`](https://github.com/sgl-project/sglang/pull/56278) | OPEN | 2026-12-08 | `@kevin-mii` | **Determinism fix:** Use a **stable sort** when picking DFlash candidate pools! |

### 2.4 `NVIDIA/TensorRT-LLM` (`NVIDIA SLA` + mixed Apache-2.0 — check per-dir!) & `kvcache-ai/ktransformers` (`Apache-2.0`)

**`NVIDIA/TensorRT-LLM`** (head scanned `#23534`, 2026-12-08; note `LICENSE` places `trtllmGenKernels/fmha/lib` and `internal_cutlass_kernels` under proprietary NVIDIA SLA — **reference concepts only, never copy code!**):
- [`#23476`](https://github.com/NVIDIA/TensorRT-LLM/pull/23476) & [`#23389`](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) [OPEN 2026-12-08/07, `@Wanli-Jiang`]: Qwen4-35B-A3B model support + GB300 & RTX PRO 6000 recipes; [`#23477`](https://github.com/NVIDIA/TensorRT-LLM/pull/23477) auto-selects reasoning controls & parsers.
- [`#23386`](https://github.com/NVIDIA/TensorRT-LLM/pull/23386) [**MERGED** 2026-12-07, `@Wanli-Jiang`]: **KV-budget bugfix** — charge QSA `index-K` and position pages inside the KV memory cost estimate (otherwise long-context allocation OOMs!).
- [`#22922`](https://github.com/NVIDIA/TensorRT-LLM/pull/22922) [**MERGED** 2026-12-03, `@2ez4bz`]: Fix QSA `PrimTS` replay illegal memory access (`#23387` gives each geometry its own workspace).
- [`#23304`](https://github.com/NVIDIA/TensorRT-LLM/pull/23304) [OPEN 2026-12-07, `@liji-nv`]: **Engram Grace C2C 256-bit UVA gather + 1-ahead prefetch** (unified-memory host gather pattern!).
- [`#23533`](https://github.com/NVIDIA/TensorRT-LLM/pull/23533) / [`#23534`](https://github.com/NVIDIA/TensorRT-LLM/pull/23534) [OPEN 2026-12-08, `@aswinvisva`]: Store paged QSA K/V rows 16 per program; split large-batch FP8 QSA decode into 2 partitions.
- [`#21758`](https://github.com/NVIDIA/TensorRT-LLM/pull/21758) [OPEN 2026-12-07, `@yijingl-nvidia`]: Fused rejection-sampling kernel for DFlash/DSpark drafters.
- Issue `#21902`: Detect scaled-FP8 Qwen4-Exp PLE tables (`ple_embedding_dtype`) instead of allocating BF16; store one shared host table per node.

**`kvcache-ai/ktransformers`** (`Apache-2.0`):
- **No merged Qwen4 support yet as of 2026-12-08.** Tracked by open feature request [`#2179`](https://github.com/kvcache-ai/ktransformers/issues/2179) (`qwen4_exp` CPU/GPU hybrid expert offload via `kt-kernel`/`sglang-kt`, opened 2026-08-28 by `@gdevenyi`) and `#2213` (DeepSeek-V4.1 Flash); recent PR `#2281` adds Arm CPU + Ascend `kt-kernel` MXFP4/BF16 expert offload.

### 2.5 `z-lab/dflash` (`MIT`) & `RadixArk` HF Org (`Apache-2.0`)

> **Clarification:** No separate `RadixArk/dflash` GitHub repository hosts the core reference code; the canonical open-source repo is **[`z-lab/dflash`](https://github.com/z-lab/dflash)** (`MIT`), while **`RadixArk`** publishes day-0 Qwen4 draft & NVFP4 checkpoints on Hugging Face ([`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), `Apache-2.0`).

Key `z-lab/dflash` PRs:
- **[`#183`](https://github.com/z-lab/dflash/pull/183) [MERGED 2026-12-02, `@jianc99`]:** Fixes **hybrid-target (GDN + attention) rollback** (follows `#178` restoring GDN recurrent state after partial block acceptance).
- **[`#180`](https://github.com/z-lab/dflash/pull/180) [OPEN 2026-11-06, `@esonghori`]:** **CRITICAL BUGFIX:** Fixes `GroupedDynamicCausalConv` (`kernel=2`, 2-sided dynamic conv) for **short verification blocks** (`L < block_size`, e.g. near `max_new_tokens` or context end!).
- **[`#157`](https://github.com/z-lab/dflash/pull/157) [OPEN 2026-09-03]:** Require explicit `dflash_config.target_layer_ids` instead of heuristic guessing (`[19, 23, 27, 31, 35]` on Qwen4).
- **[`#109`](https://github.com/z-lab/dflash/pull/109) [OPEN 2026-05-23]:** Bound stop-token scan strictly to *accepted/written* tokens inside `dflash_generate` (prevents false EOS from rejected tail tokens!).
- **[`#164`](https://github.com/z-lab/dflash/pull/164) [OPEN 2026-09-05]:** Validated NVIDIA Jetson Thor unified-memory DFlash2 serving setup.

### 2.6 `fla-org/flash-linear-attention` (`MIT`) — Fused Chunked WY Gated DeltaNet & Hexagon HMX Math

Head scanned: `#2040` (2026-12-08; 1,028 GDN/chunk/WY PRs!). **Latest Dec 2026 optimization wave by `@yzhangcs`:**
- **[`#2032`](https://github.com/fla-org/flash-linear-attention/pull/2032) [OPEN 2026-12-08]:** **`chunk_gated_delta_rule_fwd_intra_wy`** — fuses optional `beta = sigmoid(b)`, gate activation + cumulative sum `g_cum`, **64×64 hierarchical `(I + A)^{-1}` lower-triangular solve** (sub-block inversion!), and WY `W`/`U` projections into **ONE single-CTA kernel** (up to 4,096 chunks)!
- **[`#2034`](https://github.com/fla-org/flash-linear-attention/pull/2034) [OPEN 2026-12-08]:** **`chunk_gated_delta_rule_fwd_h_o`** — fuses inter-chunk state recurrence `S` + output projection `O` for `K <= 128`, eliminating `h` and `v_new` HBM round-trips! For `K > 64` (Qwen4 has **`K = 128`**!), precomputes causal `A_qk = tril(Q K^T * exp2(g_i - g_j) * scale)` in a zero-spill kernel so the `K=128` scan never spills registers! (**Note `exp2` base-2 trick** instead of `exp`!)
- **[`#2031`](https://github.com/fla-org/flash-linear-attention/pull/2031) [OPEN 2026-12-08]:** Autotunes `BK/BV ∈ {64, 128}` and critically enforces **`allow_tf32=False` on `b_u`** (full FP32 precision on `U = T @ (beta * V)` to avoid drift!).
- **[`#2033`](https://github.com/fla-org/flash-linear-attention/pull/2033) [OPEN 2026-12-08]:** Fuses QK L2-norm forward into the WY prologue.
- **[`#2010`](https://github.com/fla-org/flash-linear-attention/pull/2010) & [`#2029`](https://github.com/fla-org/flash-linear-attention/pull/2029) & [`#1842`](https://github.com/fla-org/flash-linear-attention/pull/1842) / [`#1980`](https://github.com/fla-org/flash-linear-attention/pull/1980) [Dec 2026]:** NPU-focused (Ascend 950) triangular-solve launch reduction + **tail-chunk UB overflow guard** (`#2029`) + **tail masking & intermediate state dtype fix** (`#1980` MERGED).

#### Exact WY-Form Chunked GDN Mapping to Hexagon v81 HMX (`27.41 TFLOPS` Peak)
For chunk size $C \in \{32, 64\}$ per value head ($H_v=32, d_k=d_v=128$, Qwen4 $q,k$ L2-normalized with $q$ scaled by $1/\sqrt{128}$, $g_t \le 0$ in FP32, cumulative sum $G_t = \sum_{j=0}^{t} g_j$):
1. **Strictly lower-triangular decay-masked Gram:** $A_{i,j} = \beta_i \exp(G_i - G_j) (k_i \cdot k_j)$ for $i > j$, else $0$.
2. **Unit-lower-triangular inversion (FP32 exact!):** $T = (I + A)^{-1}$ via forward substitution (for $C=64$: invert four $16\times 16$ diagonal blocks, then Schur-complement merge via HMX/HVX!).
3. **WY factors:** $W = T \cdot (\beta \odot \exp(G) \odot K) \in \mathbb{R}^{C\times 128}$, $U = T \cdot (\beta \odot V) \in \mathbb{R}^{C\times 128}$ *(keep `U` in FP32 accumulation per `fla#2031`!)*.
4. **Inter-chunk recurrence (FP32 state `S`!):**
   - $V_{\text{new}} = U - W S_{c-1}$ (`[C,128] @ [128,128]` → **HMX GEMM**)
   - $O_{\text{inter}} = (\exp(G) \odot Q) S_{c-1}$ (`[C,128] @ [128,128]` → **HMX GEMM**)
   - $S_c = \exp(G_{C-1}) S_{c-1} + (\exp(G_{C-1} - G) \odot K)^T V_{\text{new}}$ (`[128,C] @ [C,128]` → **HMX GEMM**, accumulated into FP32 `S`!)
5. **Intra-chunk causal readout:** $A_{qk} = \text{tril}(Q K^T \odot \exp(G_i - G_j))$, $O = O_{\text{inter}} + A_{qk} V_{\text{new}}$ (**HMX GEMM**).

*(Derived analytical comparison on SM8850 Hexagon v81, 30 GDN layers × 32 heads, `S` = 64 KiB/head FP32):*

| Mode | State `S` Traffic / tok (30L) | FLOPs / tok / head | Arith. Intensity | VTCM / head | 8 Concurrent Heads | Bottleneck |
|---|---:|---:|---:|---:|---:|---|
| Recurrent `K=1` | `120 MiB/tok` | `65.5 K` | `0.5 FLOP/B` | `~68 KiB` | `0.54 MiB` | Memory BW (if DDR: `625 tok/s` ceiling @ 75 GB/s!) |
| **WY `BT=32` (Harmony current)** | **`3.75 MiB/tok` (32× less)** | `118.8 K` (`1.81×`) | `~29 FLOP/B` | `~124 KiB` | **`0.99 MiB`** (fits 8 MB VTCM!) | HMX compute (`0.114 GFLOPs/tok` → `~4–17 µs/tok`) |
| **WY `BT=64` (upgrade candidate)** | **`1.88 MiB/tok` (64× less)** | `172.0 K` (`2.62×`) | `~85 FLOP/B` | `~208 KiB` | **`1.66 MiB`** (fits 8 MB VTCM!) | HMX compute (`0.165 GFLOPs/tok`, half the inter-chunk `S` passes!) |

*(Warning: Check `exp(G_i - G_j)` clamping at `BT=64`! If a head has steep decay `g_t ≈ -2.0`, `G_{63} - G_0 = -128` underflows to 0 safely in causal `i >= j`, while `G_i - G_j` for `i < j` MUST be masked **before** `exp()` or it overflows to `+inf` → `NaN`!)*

### 2.7 Speculative Decoding Comparison: `MTP` vs `DFlash2` vs Hybrid **`DMTP`**

**DMTP (`arXiv:2611.37561`, blog [`sylvan820.github.io/D-MTP`](https://sylvan820.github.io/D-MTP/), repo [`Sylvan820/sglang-dmtp`](https://github.com/Sylvan820/sglang-dmtp), checkpoint [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp), Apache-2.0):**
- **Architecture:** 5 draft layers (`hidden=2048`, `FFN=512`, `16Q:2KV`, `head_dim=256`, 4 sliding + 1 full attn, hyper-connections + MRoPE + DFlash2 convs + rank-256 top-16 `CandidateSelector` + `359M` BF16 params).
- **Exact residual bridge (applied ONLY to `T1`):**
  $$E(T_1) \leftarrow E(T_1) + W_{\text{up}} W_{\text{down}} \text{RMSNorm}(h_{\text{MTP}}) \quad (\text{rank } 256,\ \text{linear — NO SiLU!})$$
- **Why it beats plain DFlash2:** Left-to-right verification throws away the entire 7-token block whenever `T1` misses. Native Dec 7 `blk.40` MTP hits `~75%–89%` on `T1` (higher than standalone DFlash2 `pos0 = 70.4%`), lifting end-to-end AL **+14.4% to +35.6%** over same-regime baseline DFlash2 and throughput **+17.1% to +23.75%** in SGLang.

| Dataset | `RadixArk DFlash2` (40K ctx, NVFP4, T=1 / T=0) | `Piggy12 DMTP` (128K in / 64K out CPT, incl. bonus) | Dec 7 Native `MTP` (`blk.40`) |
|---|---:|---:|---|
| GSM8K | `5.535` / `5.800` | `4.6154` | ~`75%–89%` step-1 (`n-max=2` ~`1.4–1.7×` speed) |
| MATH-500 | `5.017` / `5.385` | `4.3418` | — |
| HumanEval | `4.519` / `4.933` | `3.8242` | 80–90% step-1 accept reported on code |
| MBPP | `4.521` / `4.817` | `3.8757` | — |
| AIME | `3.982` / `4.329` (2026) | `3.6266` (2024) | — |
| MT-Bench / Alpaca | `2.785` / `3.008` (MT-B) | `2.6194` (Alpaca) | Beats DFlash2 on chat (`529` vs `469 tok/s`, Basalt 5090) & prose (`437` vs `346`) |
| **Extra Weight RAM** | **~790 MB BF16** (incl. 254 MB codebooks) | **~718 MB BF16** + `blk.40` | **0.49 GB Q4_K** (`blk.40` already bundled!) |
| **Verify Batch `K`** | `8` (**~45–56** unique experts/layer!) | `8` (**~45–56** unique experts/layer!) | **`2–3`** (**~15–22** unique experts/layer!) |

*(Note: Direct comparison across the two columns differs in eval protocol — RadixArk used 40K ctx SFT+thinking while Piggy12 used CPT checkpoint at 128K input limit prior to OPC coding SFT.)*

- **Key Mobile Scheduling Insight (`MTP` multi-step depth):** Across **every** single-user bandwidth-bound benchmark (`Unsloth` M5 Max, `Radiance` R9700: depth `0=138, 2=215, 3=204, 4=192 tok/s`, `gostar77` `IQ6R-mtp` beating `IQ6R-df2` at 1 and 8 streams across `8K–256K` ctx!), **`MTP n_max = 2` is the universal sweet spot**; depth 3–4 regresses unless `index_share_for_mtp_iteration` (`vllm#44420`) and a trimmed/2-bit draft `lm_head` are active!

### 2.8 DeepSeek Engram (`arXiv:2601.07372`) & `SlackTier` (`arXiv:2611.13413`) — Prefetch, Dedup, Zipf Caching & Quantization

- **DeepSeek Engram (`arXiv:2601.07372`, Jan 2026, DeepSeek-AI & PKU):** Established the U-shaped sparsity allocation law between MoE conditional compute and static $O(1)$ n-gram lookup memory (MQ-NIAH jumped `84.2 → 97.0` at iso-param/iso-FLOP). Because row addresses depend *strictly* on input token IDs, prefetch overlaps with earlier layers.
- **`SlackTier` (`arXiv:2611.13413`, Nov 2026, Wen Huang & Jack Liu — Microsoft / SGLang):**
  - Introduces **per-layer prefetch window $W_\ell$** (`DeepSeek-V4.1`: $W_1 \approx 0.3\text{ ms}$ vs $W_{14} \approx 9.3\text{ ms}$ — a **30× gap**!). Note **Qwen4 places `PLE` ONLY at `blk.1` (`layer_idx=1`)**, which has the **tight** 1-layer window $W_1$ (= duration of `token_embd` + `blk.0` GDN + `blk.0` MoE ≈ **`1.0–1.5 ms` on SM8850 decode**, plenty to hide `16 × 4 KB` UFS 4.1 QD16 reads if fired *at token arrival* before `blk.0`, NOT at `blk.1`!).
  - **Host RAM reduction:** `212 GiB → 34 GiB`; reinvesting freed RAM into KV cache yielded **+36% median throughput** and cut p90 TTFT **`38 s → 24 s`**.
  - **Measured Zipf row-LRU hit rates** (DeepSeek-V4.1, 384M-row table, `264 B/row` FP8+E8M0):
    - **1M rows (`264 MB`, `0.26%` of table):** **`~74%`** on coding agents (`OpenHands`/`SWE-agent`), **`~35%`** on general chat (`WildChat`).
    - **5M rows (`~1.32 GB`, `1.30%` of table):** **`81%–85%`** (agents), **`42%–47%`** (chat).
    - **5% of table (`19.2M` rows):** **`86%–89%`** (agents), **`42%–47%`** (chat; +3–8 pp over 1% → **sharp diminishing returns past ~1%**!).
    - **Policy insight:** Fancy eviction (`S3-FIFO` vs plain `LRU`) moves hit rate by **`≤ 2.5 pp`**; **dynamic admission filtering** (don't pollute cache with one-hit-wonder long-tail trigrams / file-path hashes — e.g., TinyLFU / 2-hit bloom filter!) dominates!
  - **Batch deduplication during prefill:** In a `T=512` prefill chunk (`512 × 16 = 8,192` hash lookups), sorting & deduplicating unique `row_id`s before issuing `O_DIRECT` `pread`s simultaneously cuts duplicate reads (often 30–60% on code/JSON bigrams!) *and* converts random seeks into monotonic UFS LBA order.

#### Analytical Projection of Cache Capacity for Qwen4's `160,003,584`-Row PLE Table
*(Includes 8 B tag/metadata per slot for 4-way set-associative cache per `llama.cpp#33976`; hit-rate bands extrapolated from SlackTier `arXiv:2611.13413` table-fraction ratios — verify empirically on real Harmony traces!)*

| Cache Budget | `BF16` (`256+8=264 B`) Rows / % Table | `Q8_0` (`136+8=144 B`) Rows / % Table | `FP8 E4M3` (`128+8=136 B`) Rows / % Table | Est. Agent/Code Hit Rate* | Est. Chat Hit Rate* |
|---|---:|---:|---:|---:|---:|
| **64 MiB** | `254K` (`0.16%`) | `466K` (`0.29%`) | `493K` (`0.31%`) | `~60–74%` | `~28–36%` |
| **256 MiB** | **`1.02M` (`0.65%`)** | **`1.86M` (`1.16%`)** | **`1.97M` (`1.23%`)** | **`~76–84%`** | **`~38–46%`** |
| **512 MiB** | `2.03M` (`1.31%`) | `3.73M` (`2.33%`) | `3.95M` (`2.47%`) | `~82–87%` | `~42–48%` |

*(Wait: Note **bigram heads `h=0..7`** collide onto far fewer distinct bigrams than **trigram heads `h=8..15`**! Partitioning or admission-biasing a 64–256 MiB cache toward bigrams yields **much** higher hit rate per MB because every repeated 2-token pair hits all 8 bigram heads!)*

#### Engram (`per_layer_token_embd`) Quantization Sensitivity — Cross-Source Verification

| Format | Total Size | Bytes/Row (`d=128`) | Unsloth RMSE | Unsloth KLD (`UD-Q4_K_XL`) | `gostar77` Mean KL (651K tok, IQ6R) | `gostar77` Top-1 | `O_DIRECT` 4KB IOPS/tok | Harmony Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`BF16`** | `40.96 GB` (`38.15 GiB`) | `256 B` | `0.0000` | **`0.0352`** | **`0.1566`** | **`91.15%`** | `16` | **Lossless baseline** (best if disk/push OK; **2× worse RAM cache density**) |
| **`Q8_0`** | `21.76 GB` (`20.27 GiB`) | `136 B` | `0.0053` | **`0.0352`** (`+0.0000`) | — | — | `16` | **Sweet spot:** identical KLD to BF16, **½ disk, 1.83× cache density!** |
| **`FP8 E4M3`** (1 global scale) | `20.48 GB` (`19.07 GiB`) | **`128 B` (1 HVX vec!)** | — | — | **`0.1593`** (`+0.0027`, +1.7%) | **`91.03%`** (`-0.12%`) | `16` | **Best HVX/cache density** (`1.94×` vs BF16, absmax `2.296875`, scale `8.728027e-3`) |
| `Q5_1` | `15.36 GB` | `96 B` | `0.0377` | `0.0358` | — | — | `16` | Marginal disk saving, slight KLD bump |
| `IQ4_NL` | `11.52 GB` (`10.73 GiB`) | `72 B` | `0.0758` | `0.0375` (**+33% on `Q8_K_XL`!**) | — | — | `16` | **Avoid on Harmony** (same 16 IOPS, hurts high-bit backbone) |
| `Q1_0` / 1.5b trellis | `2.5–4.1 GB` | `16–26 B` | — | Korean KLD `0.177–0.381`! | — | — | `16` | **NO-GO** (catastrophic multilingual collapse) |

**Verdict on Harmony's `BF16` Engram choice:** `BF16` (`40.96 GB`) is **mathematically justified as zero-drift** on a phone with 295 GB free UFS (`16 × 4 KB` IOPS identical to `Q8_0`/`FP8`), *except* when enabling an **in-RAM hot-row cache** (`engram_ufs.c`): storing cached rows (or the on-disk `.q4e` itself) as **`Q8_0` (`136 B`) or `HVX_FP8_E4M3` (`128 B`) nearly doubles effective cache capacity** (`1.02M → 1.97M` rows in 256 MiB!) for `≤ 0.0027` KL (`0.0000` for `Q8_0`)!

---

## 3. Edge / Mobile / Unified-Memory Qwen4 Engines & Community Quants

### 3.1 Edge & Mobile Inference Engines Matrix (Verified 2026-12-08)

| Engine / Repo | License | Qwen4 Status (Dec 8, 2026) | Key Architecture & Exact PRs / Issues |
|---|---|---|---|
| **[`Niko1221/Strata`](https://github.com/Niko1221/Strata)** *(v0.2.26–0.2.29, `strata-q4-lite` 0.1.74–0.1.77)* | **`MIT`** | **Production Qwen4 + MTP + DFlash2** (3,867 matching PRs/issues!) | Hybrid **GPU (attention, router, shared expert, dynamic expert cache, KV) + CPU/RAM (pinned cold experts computed concurrently!) + SSD (PLE `Q4`/`Q8_0`)**. Key Dec 8 PRs: **`#8806`** (auto `--draft-tap block-input`, **`+113%` struct decode!**), **`#8805`** (RTX 3090 512K ctx benchmark `UD-Q6_K_XL` vs `UD-IQ4_XS`, 1207 MTP vs DFlash2), **`#8684`** (`sm_80+/120` opts: **`30.1K tok/s @ 32K` prefill, `1,163 tok/s` decode!**), **`#8807`** (Metal DFlash2), **`#8809`** (R9700 `gfx1201` DFlash2 `+26–30%` after long prompts), **`#8802`** (cross-chunk KV residency for layer-major prefill), **`#8801`** (`STRATA_STAGER_CPUS` pinned expert staging threads), **`#8473`** (`int8` prompt kernels for `IQ2_XXS..IQ3_S, IQ4_XS` downs), **`#8808`** (`Looped-Qwen4-35B-A3B` `alesha-v3`), **`#7966`** (prefix cache drops to 0 after long tool turn), **`#8534`** (thinking-off multi-turn bug), **`#6339`** (`--lookup-max-t > 8` w/ DFlash2 fix: `+11–13%` on file rewrites). Fork **[`qoder3/Strata`](https://github.com/qoder3/Strata)** (`MIT`, Strata-Metal): M4 Pro 24 GB w/ `GSQ-RCO-IQ3_XXS` + DFlash2 hits **`93–104 tok/s`** at 0K (`~13.5 GB`), **`29–36 tok/s`** at 194K (`7.6 GB` RAM, `315 tok/s` pp, 3/3 NIAH via NVMe `K4V4` KV!). |
| **[`omko-ai/Qwen4-35B-A3B-QNN`](https://huggingface.co/omko-ai/Qwen4-35B-A3B-QNN)** *(QAIRT 2.51.200)* | **`OOML v1.0`** *(non-Apache!)* | **Production SM8850 Hexagon NPU (`17.6 tok/s`)** | Full forensic breakdown in **§3.2** below! Text-only, 16K ctx, `10.5 GB` peak RAM, `49.69 s` TTFT (2K prompt), `0.189` KLD vs BF16. |
| **[`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm)** + **[`jundot/omlx`](https://github.com/jundot/omlx)** | **`MIT`** | **Open PRs `#2140` (text) & `#2141` (VLM)** | Merged **`#1788`** (`qwen4_exp` base, 2026-11-16) & **`#2112`** (sparse QSA + GQA, 2026-12-01); **`#1798`** caught **missing `1/sqrt(head_v_dim)` readout scale** in `gated_delta_update` (incoherent output!). `oMLX v0.8.5` (`#4930`, `#5292`) adds `oQe` WLS-refit mixed precision + `np.memmap` SSD PLE streaming (`--ple-memory auto`, saves ~12.8 GB RAM). |
| **[`google-ai-edge/LiteRT-LM`](https://github.com/google-ai-edge/LiteRT-LM)** | **`Apache-2.0`** | **Day-0 Merged (`#4951`, `#4954`, `#4977`)** | Merged `2026-12-05/07`: canonical `.litertlm` package at [`litert-community/Qwen4-35B-A3B`](https://huggingface.co/litert-community/Qwen4-35B-A3B) (256K default / 1M max, VLM, ML Drift Metal/WebGPU + TensorRT-RTX). Watch open issues **`#4941`** (needs SSD expert streaming), **`#4933`** (deep-copying whole KV/state on chat switch), **`#4828`** (220 ms `Reset()` clearing KV twice), and closed **`#3439`** (**spec-decode missing commit of turn-final `<|im_end|>`!**). |
| **[`alibaba/MNN`](https://github.com/alibaba/MNN)** *(v3.6.2/3.6.3)* | **`Apache-2.0`** | Qwen3.5 GDN + Hexagon; **no Qwen4 PR yet** | Relevant issues/PRs: **`#5256`** (dynamic CPU head scheduling for LinearAttention prefill), **`#5291`** (Qwen3.5-4B on **v81 Hexagon** perf), **`#5264`** (v75 HTP hang), **`#5093`** (`CPULinearAttention` partial history erase error under DFlash!), **`#5127`** (QNN v69 missing `int32 ElementWiseMod` in MRoPE), **`#5149`** (short-conv state shift GPU race fix). |
| **[`pytorch/executorch`](https://github.com/pytorch/executorch)** | **`BSD`** | Qwen3.5 MoE 35B-A3B; **no Qwen4 PR yet** | Relevant merged Dec 2026 PRs: **`#26049`** (**64-bit K/V row offsets**), **`#26050`/`#26051`** (device-planned split-K decode for static steps `≤64`), **`#25802`** (Arm VGF reset/select Qwen recurrent state), **`#25885`** (pad partial RoPE factor tables!). |
| **[`SJTU-IPADS/PowerInfer`](https://github.com/SJTU-IPADS/PowerInfer)** / `Tiiny-AI` (`SmallThinker`) | **`MIT`** | Custom `SmallThinker-21B-A3B` MoE; **no Qwen4** | Co-designs pre-attention expert routers to hide SSD reads behind attention compute; Harmony cannot alter Qwen4's post-attention router, but uses cross-layer speculative lookahead + `blk.0` Engram prefetch analogously. |
| **[`ROCm/FastFlowLM`](https://github.com/ROCm/FastFlowLM)** *(moved from `FastFlowLM/`, v1.0.15)* | `MIT` (`flm-dev-kit/`) *(check NPU pkg splits)* | **`Qwen4-35B-A3B-NPU2`** on AMD XDNA2 NPU (v1.0.15) | Team joined AMD; v1.0.15 adds `Qwen4-35B-A3B-NPU2` (20.5B disk-streamed `Q8_0` Engram) + `DFlash2` draft support + `Q4NX` (`5.00 bpw`); see companion [AMD_STRIX_XDNA2_SURVEY_2026.md](file:///docs/research/AMD_STRIX_XDNA2_SURVEY_2026.md) (`#109`) for full XDNA2 kernel breakdown. |
| **[`NexaAI/nexa-sdk`](https://github.com/NexaAI/nexa-sdk)** | **`BSD-3-Clause`** | Qwen3/3-VL Hexagon NPU; **no Qwen4 yet** | Wraps Qualcomm Genie/QAIRT + GGUF/MLX backends; Snapdragon X Elite / 8 Elite. |
| **[`cactus-compute/cactus`](https://github.com/cactus-compute/cactus)** | **`Apache-2.0`** | Compact edge models (`≤2B`, Qwen3); **no Qwen4** | Sub-50 MB footprint mobile kernel/graph runtime targeting Hexagon/Pixel/Apple NPUs; 0 Qwen4/Qwen3.5 issues as of Dec 8. |

### 3.2 Forensic Breakdown: `omko-ai/Qwen4-35B-A3B-QNN` (Exact Byte Layout, Why TTFT = `49.69 s`, Why KLD = `0.189`)

Measured on **Xiaomi 17 Ultra (`SM8850`, Hexagon v81, `QAIRT 2.51.200`)** — `17.6 tok/s` decode, **`49.69 s` TTFT on 2,000-token prompt (`40.25 tok/s` prefill)**, **`10.5 GB` peak memory**, `16,384` max context, **License: `OOML v1.0`** (*proprietary-ish custom license — DO NOT copy binaries/wheels!*).

**Exact Byte Map of `weights.bin` (`30,707,953,664 B` = `28.60 GiB`, verified byte-exact from `config.json`):**

| Region | Offset (B) | Size (B) | GiB | Format / Details |
|---|---:|---:|---:|---|
| `far_tables[0]` | `0` | `3,542,089,728` | `3.30` | Pre-packed QNN shard 0 *(≤ 3.5 GiB SM8850 FastRPC VA limit!)* |
| `far_tables[1]` | `3,542,089,728` | `3,557,818,368` | `3.31` | Pre-packed QNN shard 1 |
| `far_tables[2]` | `7,099,908,096` | `1,609,564,160` | `1.50` | Pre-packed QNN shard 2 *(total `far_tables` = `8.71 GB`; `budget.statics = 8.40 GB` ≈ dense + initial `176/256` experts)* |
| `token_embd.weight` | `8,709,472,256` | `286,064,640` | `0.27` | `ggml_type = 20` (**`IQ4_NL`**, `1,152 B/row` × 248,320) |
| `expert_cache` backing slab | `8,995,536,896` | `10,192,158,720` | `9.49` | All 40L × 256E in **`dtt25`** (~**2.53 bpw** rotated trellis; 120 tensors: `rot_in=0` on `gate/up`, `rot_out=1` on `down`) |
| `ple_host` (`per_layer_token_embd`) | `19,187,695,616` | `11,520,258,048` | `10.73` | `ggml_type = 20` (**`IQ4_NL`**, `72 B/row` × `160,003,584`, host-offloaded) |
| *(Separate)* `sm8850.bin` | — | `468,865,024` | `0.44` | Static compiled QNN context (`q2_ar1_cl16384`, `q2_ar16_cl16384`, `q2x_head`) + `libQnnHtpGenPkg.so` (`udma: true`) |

*Runtime RAM `budget` (`8,922,272,256 B` = `8.31 GiB` HTP alloc, `10.5 GB` peak RSS):* `statics = 8.40 GB`, `kv_fp16 = 388.0 MB` (16K FP16), `ssm_state = 125.8 MB` (2× 60 MiB), `conv_state = 5.9 MB`.

**Four Reasons TTFT Is `49.69 s` (`40.25 tok/s` prefill on 2,000 tokens):**
1. **`decode_T: [1, 16]` (tiny static QAIRT prefill chunk!):** Because QNN only ships `ar1` and `ar16`, a 2,000-token prompt runs **125 sequential `T=16` graph calls** (`397.5 ms` each = `24.8 ms/tok`), never reaching compute-bound HMX `T=128..512` utilization!
2. **Repeated Cold-Expert Thrashing (`C = 176 / 256` = `68.75%` cached, NO wave/layer-major prefill):** Even with uniform routing upper bound $256(1-(248/256)^{16}) \approx 102$ unique experts/layer per `T=16` call (~65–95 under real skew), and **no frequency-prior preload (`init_file: ""`, literally `init: [0, 1, ..., 175]`!)**, `31.25%` (`80/256`) of experts miss synchronously via `mode: "mbox"` (`refill_delay: 0`). Across 125 chunks, the 256 experts repeatedly evict and re-read each other across all 40 layers (`~100K+` total expert slab refills if thrashing!).
3. **Un-deduped Host `PLE` `IQ4_NL` Gathers:** 2,000 tokens × 16 prime heads = `32,000` random 128-dim row reads inside the 10.73 GiB slab (`T=16` batches cap dedup window to 16 tokens!).
4. **Static QNN Overhead & Missing MTP:** `parts` lists no compiled MTP graph despite `n_nextn: 1`, and FP16 KV caps context at 16K (vs Harmony's 1M paged `K8V4`!).

**Why `omko-2bit` KLD Is `0.189` (and Why That Validates Rotation!):**
- Quantizing 32.2B experts to **`~2.53 bpw` (`dtt25`)** plus `IQ4_NL` `token_embd` AND `IQ4_NL` PLE yields **`0.189` KLD / `86.9%` same-top-token** (measured on 854,335 self-generated tokens, top-1,024 support, 600 prompts).
- That is **55% lower KLD than unrotated `bartowski IQ2_XS` (`0.421`, `80.3%`)** at identical `12.2 GB` core size (`17.6 tok/s` vs `llama.cpp` CPU `0.8 tok/s` on `UD-IQ2_XS`!). See full cross-publisher table below.

### 3.3 Community Quants, Calibrated Hessians & Head-to-Head Accuracy Tables

**Status of requested quantizers (live-checked via Hugging Face API, 2026-12-08):**
- **`unsloth/Qwen4-35B-A3B-GGUF`:** **17.05M downloads**, 2,559 likes, `Apache-2.0`. Dynamic v3.1 (`UD-IQ1_S`..`UD-Q8_K_XL`), swappable PLE (`BF16`/`Q8_0`/`Q5_1`/`IQ4_NL`), built-in MTP, `imatrix_unsloth.gguf_file` (`0.39 GB`).
- **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`:** **952K downloads**, 913 likes. `IQ2_S` (2.75 bpw, `95.3%` rec.) → `IQ3_XXS` (3.25 bpw, **`100.2%` BF16 task avg!**) → `IQ3_S` (3.50 bpw, `98.4%`). Dec 7 MTP included. *(Full layer map in [ONLINE_RESEARCH_2026.md](file:///docs/ONLINE_RESEARCH_2026.md#L245-L266).)*
- **`gostar77/qwen4-35b-a3b-hessians` (DATASET, `17.6 GiB`, `Apache-2.0`):** Full BF16 input Gram matrices (`H = X^T X`, `RADGRAM2` format: 32-byte header + `K×K` row-major `f32`) for all 40 layers' trunk linears, pooled `gate_up_exps`, pooled `down_exps`, AND **per-expert `down_exps` (10,240 Grams!)**, recorded on **2,439,853 self-generated tokens** (907 docs, up to 20,796 tok, `efforts ∈ {none,low,high,xhigh}`, w/ thinking & tool calls). Companion **`grams-long`** adds **3 long agentic traces (`563K, 660K, 787K` = 2.01M tok → 4.45M total)**! Key findings from [`gostar77/qwen4-35b-a3b-iq6r-radiance`](https://huggingface.co/gostar77/qwen4-35b-a3b-iq6r-radiance):
  - **35 of 10,240 experts** were under-routed (fall back to layer-pooled Gram); **2 experts were NEVER routed** in 2.44M tokens!
  - **38 extreme outlier experts** kept in BF16 (`IQ6R` achieves `0.1566` mean KL across 651,762 held-out tokens; **`IQ6R-long`** eliminates **`128K–384K` NLL drift** and improves stable-pos KL `0.01386 → 0.01304` and p99.9 `11.86 → 11.52`!).
  - **`IQ6R-mtp` (1207 weights + 2-bit `lm_head` top-8 shortlist!) beat `IQ6R-df2` (DFlash2) in EVERY latency test** at 1 and 8 streams from `8K` to `256K` ctx!
- **`bartowski/Qwen4-35B-A3B-GGUF`:** **363K downloads**, 77 likes, `Apache-2.0` (`llama.cpp b12969`, imatrix, includes PLE in file size below).
- **`lmstudio-community/Qwen4-35B-A3B-GGUF` (+ `MLX-4/6/8bit`):** **880K** GGUF + **648K** MLX downloads, `Apache-2.0` (standard `llama.cpp` quants).
- **`mlx-community/Qwen4-35B-A3B-oQ{3,4,5,6,8}e-mtp`:** **142K+** combined downloads (`oQ4e-mtp` = `85.6K` dl, 213 likes, `4.797` bpw backbone, `22.4 GB` resident + `12.8 GB` SSD PLE, Dec 7 MTP, `Apache-2.0`). Also note **`Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX`** (HF Discussion `#105`, `Apache-2.0`): pure forward-KL LoRA QAT (`CE=0`), **93.97% BF16 top-1**, **−28.3% val KL**, zero 3-bit layers, `22.52 GiB` resident via Splash SSD streaming (`215 MiB` PLE in RAM!), toolkit [`heerte869-droid/qwen4-mlx-qat`](https://github.com/heerte869-droid/qwen4-mlx-qat).
- **`strata-engine/Qwen4-35B-A3B-Strata`:** **1.02M downloads**, 556 likes, `Apache-2.0`. Evaluated on 36 prompts × 160 tok (`5,760` tokens vs BF16): `Ultra` (`28.08 GB`): **`97.622%`** top-1, **`0.013379`** KL, `0.04%` sure-word flip; `Balanced` (`22.64 GB`): **`96.788%`**, **`0.026649`** KL, `0.13%` flip; `Compact` (`11.49 GB`): **`89.288%`**, **`0.213052`** KL, `3.69%` flip.
- **`ubergarm`:** **No `Qwen4-35B-A3B` repo published yet as of 2026-12-08** (latest Qwen releases: `Qwen3.8-27B-GGUF`, `Qwen3.6-27B-GGUF`, `Qwen3.5-35B-A3B-GGUF`).
- **`AesSedai`:** **No `Qwen4-35B-A3B` repo published yet as of 2026-12-08** (latest Qwen release: `Qwen3.8-Flash-Next-GGUF`, plus `AesSedai/reference-logits`).
- **Additional datasets:** `hermitdave/Qwen4-35B-A3B-imatrix` (48 dl), `pcuenq/qwen4-imatrix`.

#### Table A — Controlled Low-Bit Head-to-Head (`omko-ai` Eval: 854,335 Self-Gen Tokens, 600 Prompts, Top-1024 KLD)
*(Sizes exclude the shared 11.52 GB `IQ4_NL` PLE table!)*

| Build | Core Size (GB) | Same Top Token | Mean KLD | Decode Speed (`Xiaomi 17 Ultra`) |
|---|---:|---:|---:|---:|
| `bartowski IQ2_XS` | `12.05` | `80.3%` | `0.421` | — |
| **`omko-2bit` (QNN `dtt25`)** | **`12.20`** | **`86.9%`** | **`0.189`** | **`17.6 tok/s` (Hexagon v81 NPU)** |
| `Omko IQ2_XS` (GGUF) | `12.95` | `86.2%` | `0.211` | — |
| `Unsloth UD-IQ2_XS` | `12.95` | `85.5%` | `0.223` | `0.8 tok/s` (`llama.cpp` CPU!) |
| `bartowski IQ2_S` | `13.02` | `81.6%` | `0.381` | — |
| `ISTA-DASLab GSQ-RCO IQ2_S` | `13.38` | `84.8%` | `0.274` | — |
| `bartowski IQ2_M` | `14.00` | `83.6%` | `0.310` | — |
| **`Omko IQ2_S` (GGUF)** | **`14.02`** | **`87.8%`** | **`0.171`** | — |
| `Unsloth UD-IQ2_S` | `14.02` | `86.8%` | `0.185` | — |
| `ISTA-DASLab GSQ-RCO Q2_K_XL` | `14.45` | `86.8%` | `0.212` | — |

#### Table B — `bartowski` Full Monotonic Quantization Curve (Incl. Bundled PLE, Same Harness)
*(Notice the **`Q4_0` (`0.1533` KLD) vs `IQ4_XS` (`0.0661` KLD) cliff** at identical `4.57` bpw, and the sub-3-bit wall below `IQ3_XXS`!)*

| Quant | Total GB | bpw | PPL | Mean KLD | Same Top-p | | Quant | Total GB | bpw | PPL | Mean KLD | Same Top-p |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| `Q8_0` | `60.00` | `8.51` | `7.54` | `0.0287` | `93.2%` | | **`Q4_0`** | `32.17` | `4.57` | `7.80` | **`0.1533`** | `84.5%` |
| `Q6_K_L` | `54.90` | `7.79` | `7.55` | `0.0304` | `92.9%` | | `IQ3_M` | `31.46` | `4.46` | `7.82` | `0.1133` | `87.1%` |
| `Q6_K` | `53.34` | `7.57` | `7.53` | `0.0310` | `93.0%` | | `Q3_K_L` | `30.54` | `4.33` | `7.66` | `0.1123` | `86.8%` |
| `Q5_K_M` | `43.15` | `6.12` | `7.53` | `0.0381` | `92.3%` | | `Q3_K_M` | `29.72` | `4.22` | `7.68` | `0.1291` | `85.9%` |
| `Q5_K_S` | `41.24` | `5.85` | `7.54` | `0.0391` | `92.0%` | | `IQ3_XXS` | `27.92` | `3.96` | `7.79` | `0.1705` | `84.4%` |
| `Q4_K_L` | `39.03` | `5.54` | `7.52` | `0.0531` | `90.7%` | | `Q2_K` | `26.32` | `3.74` | `7.97` | `0.2840` | `79.3%` |
| `Q4_K_M` | `37.31` | `5.29` | `7.52` | `0.0586` | `90.4%` | | `IQ2_M` | `25.52` | `3.62` | `8.26` | `0.2832` | `79.7%` |
| `IQ4_NL` | `34.75` | `4.93` | `7.57` | `0.0635` | `90.1%` | | `IQ2_S` | `24.55` | `3.48` | `8.40` | `0.3574` | `77.1%` |
| **`IQ4_XS`** | `32.23` | `4.57` | `7.58` | **`0.0661`** | `89.8%` | | `IQ2_XS` | `23.59` | `3.35` | `8.46` | `0.3960` | `76.1%` |
| `Q4_1` | `35.51` | `5.04` | `7.55` | `0.0994` | `87.3%` | | `IQ1_M` | `21.80` | `3.09` | `10.27` | `0.6980` | `68.0%` |

*(Compare `IQ4_XS` non-linear 4-bit = `0.0661` KLD vs plain uniform `Q4_0` = `0.1533` — **2.32× KLD reduction** at identical bpw! This explains why Harmony's FWHT rotation + GPTQ error feedback on uniform `HVX_W4_G64` is essential!)*

### 3.4 Community Signal (`r/LocalLLaMA` & Official HF `Qwen/Qwen4-35B-A3B` Discussions)

- **Hallucination & abstention:** Community/Artificial Analysis tracking reports **~30% fewer hallucinations** than `Qwen3.8-Flash-Next`, with stronger abstention on nonexistent APIs/entities.
- **Official Discussion [`#121`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/121) & `Strata#8534` (thinking-off multi-turn amnesia):** With `reasoning_effort="off"`, even trivial 2-turn recall (*"Remember secret word PINEAPPLE"* → *"NOTE"* → *"What was the secret word?"*) fails across CUDA, SYCL, `llama.cpp`, and Ollama — **while `low`/`high`/`xhigh` succeed!** A community prompt-rewrite workaround hurt math accuracy (`47/60 → 34/60`, median length `1,322 → 695` tokens), so **default Harmony to `reasoning_effort="low"`** (not `"off"`) for multi-turn chat!
- **Official Discussion [`#123`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/123) (preserved-thinking narration loop):** On official `Qwen4-35B-A3B-FP8` with `preserve_thinking=true` and repeated tool rejections, the model enters 100s–1,000s of tokens of *"Alright, I'm going to run the command now..."* — force-closing `</think>` immediately produces the right tool call. Fix: **`presence_penalty = 1.5`** + optional `--thinking-budget <N>` auto-injecting `</think>`!
- **Recommended official sampling defaults:** Thinking ON: `temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0` (raise to `1.5` for agent loops or `≤2.75 bpw` quants + `min_p=0.01`). Thinking OFF: `temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`.
- **Long-context recall:** Native 1M context achieves near-100% RULER/NIAH recall in BF16/FP8 (`Strata-Metal` confirmed 3/3 NIAH at `194K` on `GSQ-RCO-IQ3_XXS` + `K4V4` KV; `gostar77` showed short-only GPTQ drifts in `128K–384K` until calibrated with long traces!).

---

## 4. Actionable Bug-Fixes, Speedups & License Matrix for Harmony

Every row below is mapped directly to actual files inspected in ``. **License rule:** Only `MIT`, `Apache-2.0`, and `BSD` repos allow clean algorithmic/snippet adaptation with attribution; **`OOML v1.0` (`omko-ai`) and `NVIDIA SLA` (`TensorRT-LLM` proprietary dirs) are concept-reference ONLY (zero code copying!).**

### 4.1 Priority Correctness Audits & Bug-Fixes

| ID | Discovery / Bug | Upstream Source & License | Target Harmony File | Status / Action | Priority |
|---|---|---|---|---|---|
| **B1** | `blk.40.nextn.hnorm` is **single global 8192-dim RMSNorm**, NOT 4×2048 grouped (HF `transformers` disagrees!) | `llama.cpp#33778` (`MIT`) | [dsp/spec_draft.c](file:///dsp/spec_draft.c) | **VERIFY** default is flat 8192-dim (`!Q4_MODEL_FLAG_MTP_HNORM_PER_STR`) on Dec 7 weights. | **P0** |
| **B2** | `DFlash2` tap MUST be **`attn_mix` / `block-input` of layers `[20,24,28,32,36]`**, NOT 4-stream mean (`+113%` struct decode!) | `llama.cpp#33879` (`MIT`), `Strata#8806` (`MIT`) | [dsp/q4_engine.c](file:///dsp/q4_engine.c), [src/spec_decode.c](file:///src/spec_decode.c) | **VERIFY** `dflash_feature_source` auto-selects `attn_mix` for `RadixArk` packs (and allow flag for `mean` drafts). | **P0** |
| **B3** | `DFlash2` `GroupedDynamicCausalConv` OOB/wrong pad on **short verification blocks (`L < 8`)** | `z-lab/dflash#180` (`MIT`) | [dsp/spec_draft.c](file:///dsp/spec_draft.c) | **AUDIT** conv loop when remaining ctx / `max_tokens < 8` (`L = 1..7`, `h[-1] = 0`). | **P0** |
| **B4** | Sparse QSA **empty / all-masked tile `NaN`** & `row_topk` tail mask + **`n_pools % 32 != 0`** edge case | `sglang#56346` (`Apache-2.0`), `ik_llama#3105` (`MIT`) | [dsp/qsa_attn.c](file:///dsp/qsa_attn.c) | **AUDIT** `floor((t+1)/4)` non-multiple-of-32 lengths (e.g. `t=4, 15, 2051, 2060`) & guard `-inf` softmax tiles. | **P0** |
| **B5** | GDN replay **DMA FIFO ordering bug** & missing `1/sqrt(128)` readout scale & `exp(G_i-G_j)` upper-triangle overflow | `llama.cpp#33831` (`MIT`), `mlx-lm#1798` (`MIT`), `fla#1980/#2029` (`MIT`) | [dsp/deltanet_hmx.c](file:///dsp/deltanet_hmx.c) | **AUDIT** `VERIFY_NOMUT` + `q4_deltanet_commit` DMA fences, tail chunk `batch_k % BT != 0` masking, and `i < j` zero-mask before `exp()`. | **P0** |
| **B6** | Speculative decode **must commit turn-final stop token (`<|im_end|>`)** & bound EOS check to **accepted** tokens only | `LiteRT-LM#3439` (`Apache-2.0`), `z-lab/dflash#109` (`MIT`) | [src/spec_decode.c](file:///src/spec_decode.c), [src/sampler.c](file:///src/sampler.c) | **AUDIT** multi-turn transcript state & stop scan strictly over `0..n_accepted` (ignore rejected tail!). | **P1** |
| **B7** | **Greedy batch-split divergence** (`-ub` invariance) & **stable tie-break** in DFlash2 `CandidateSelector` top-16 | `llama.cpp#33751` (`MIT`), `sglang#56278` (`Apache-2.0`) | [dsp/deltanet_hmx.c](file:///dsp/deltanet_hmx.c), [dsp/spec_draft.c](file:///dsp/spec_draft.c) | **TEST** `prefill(64)` vs `2 × prefill(32)` bit/KL parity; deterministic lowest-ID tie-break in top-16 selector. | **P1** |
| **B8** | **Thinking-off amnesia** + **preserved-thinking narration loop** + empty-newline tool param bug | HF `#121`/`#123`, `Strata#8534` (`MIT`), `llama.cpp#33752` (`MIT`) | [src/tokenizer.c](file:///src/tokenizer.c), [src/sampler.c](file:///src/sampler.c) | **ADOPT:** Default chat `reasoning_effort=low`; add `--thinking-budget` auto-`</think>` + `presence_penalty=1.5` option; unit-test empty `\n` tool args. | **P1** |
| **B9** | **Do NOT repack `ple_conv1d`**; charge QSA `index-K` + position pages in 1M KV memory budget | `ik_llama#3107` (`MIT`), `TRT-LLM#23386` *(concept)* | [tools/pack_qwen4.c](file:///tools/pack_qwen4.c), [src/kv_spill.c](file:///src/kv_spill.c) | **VERIFY** `ple_conv1d` stays unpacked F32/BF16 with `dilation=3, state_len=9`; include `k_grp` (`128 B/4 tok = 32 B/tok/L`) in `kv_spill.c` budget! | **P1** |
| **B10** | Never quantize `DFlash2` KV cache to target `K8V4`/`NVFP4` & isolate target vs draft block pools | `vllm#72096`/`#72024` (`Apache-2.0`) | [dsp/spec_draft.c](file:///dsp/spec_draft.c) | **VERIFY** 5-layer draft sliding ring (`kRing=2064`) stays FP16/BF16 (`10.5 MB` max). | **P1** |
| **B11** | Checkpoint restore must clear stale GDN state on slot reuse & snapshot sampler RNG + PLE 3-gram window | `llama.cpp#27624`/`#33379` (`MIT`) | [src/prefix_cache.c](file:///src/prefix_cache.c) | **VERIFY** `prefix_cache.c` snapshots sampler PRNG & `ple` dilated-9 conv + EOS reset window cleanly. | **P2** |

### 4.2 High-Impact Speedup & Quality Upgrades (Mapped to Harmony Files)

| ID | Optimization Technique | Expected Gain | Upstream PR & License | Target Harmony File | Verdict |
|---|---|---|---|---|---|
| **S1** | **Deferred PLE prefetch overlapping `blk.0`** (fire `16×` `O_DIRECT` reads at token arrival, join right before `blk.1`) + **prefill batch LBA sort & dedup** | Hides **`~100%` of decode UFS PLE latency** behind `blk.0` (`~1.0–1.5 ms`); **30–60% fewer prefill reads** | `llama.cpp#34015` (`MIT`), `sglang#52770` (`Apache-2.0`), `SlackTier` `arXiv:2611.13413` | [src/engram_ufs.c](file:///src/engram_ufs.c), [src/fastrpc_bridge.c](file:///src/fastrpc_bridge.c) | **ADOPT (P0)** |
| **S2** | **64–256 MiB 4-way set-associative host RAM cache for hot PLE rows** (stored as `Q8_0`/`FP8 E4M3` = `1.8–1.94×` row density!) w/ **2-hit admission / bigram bias** | **`~74–84%` hit rate** on coding agents, **`~35–46%`** on chat; slashes UFS flash wear & IOPS | `llama.cpp#33976` (`MIT`), `SlackTier` `arXiv:2611.13413` | [src/engram_ufs.c](file:///src/engram_ufs.c) | **ADOPT (P1)** |
| **S3** | **Wave-Partitional + Layer-Wise Prefill for Cold MoE Experts** (group `G` layers over multiple ubatches; split unique experts `> Tier1+Tier2` into waves so each cold UFS expert loads **once**! Keep each DSP call `< 4.0 s` under `NG-FASTRPC-10S-WDOG`, `#104`!) | Beats `omko-ai`'s `40.25 tok/s` prefill by **5×–12×** on RAM-tight builds! | `llama.cpp#25294` & `#33946` (`MIT`), `Strata#8802` (`MIT`) | [dsp/moe_fused.c](file:///dsp/moe_fused.c), [src/expert_cache.c](file:///src/expert_cache.c) | **ADOPT (P0)** |
| **S4** | **2-bit Shortlist `lm_head` (~127 MB) OR `--speculative-token-map` Vocab Trim** for MTP & DFlash2 draft logits (full 248K on target verify!) | **4×–8× less draft `lm_head` bandwidth** (`509 MB → 64–127 MB`/draft step!), **100% lossless**! | `sglang#55374` (`Apache-2.0`), `llama.cpp#29143` (`MIT`), `gostar77` Radiance (`Apache-2.0`) | [dsp/spec_draft.c](file:///dsp/spec_draft.c), [tools/pack_qwen4.c](file:///tools/pack_qwen4.c) | **TEST (P1)** |
| **S5** | **Bypass QSA Lightning Indexer when `n_kv <= 2048`** (`n_pools <= 512`) + **TileWeave `Br>1` compact `I32` pool-union sparse QSA** for `n_kv > 2048` | Zero indexer overhead `≤2K` ctx; avoids **1.2–2.4 GiB** dense mask OOM & `Br=1` 75 GiB DRAM floor at 32K–1M ctx! | `llama.cpp#33873`, `#33007`, `#34018` (`MIT`) | [dsp/qsa_attn.c](file:///dsp/qsa_attn.c) | **ADOPT (P0)** |
| **S6** | **Gated DeltaNet WY `BT=64` single-pass fused intra-solve + inter-chunk HMX GEMM** (with `exp2` trick + FP32 `U` & `S`!) | **64× less `S` traffic** vs recurrent (`2×` less vs `BT=32`); `1.66 MiB` for 8 heads in 8 MB VTCM; `+15–25%` GDN prefill | `llama.cpp#33831` (`MIT`), `fla#2031–#2034` (`MIT`) | [dsp/deltanet_hmx.c](file:///dsp/deltanet_hmx.c), [dsp/asm/hmx_gemm_v81.S](file:///dsp/asm/hmx_gemm_v81.S) | **TEST (P1)** |
| **S7** | **MTP `eh_proj` single-GEMM batch reshape** (`[4096, 4*T]`) + **`index_share_for_mtp_iteration`** (reuse step-0 QSA top-512 indices on MTP step 1..2!) | Eliminates **~9% MTP prefill overhead** + **50–67% fewer MTP indexer scans** at long context! | `llama.cpp#33702` (`MIT`), `vllm#44420` (`Apache-2.0`) | [dsp/spec_draft.c](file:///dsp/spec_draft.c), [dsp/qsa_attn.c](file:///dsp/qsa_attn.c) | **ADOPT (P1)** |
| **S8** | **Last-layer `inp_out_ids` crop before `blk.39` `attn_output` & MoE during prefill** | Skips **~2.5%** of total prefill compute (`(T-1)/T` of final QSA `o_proj` + MoE)! | `llama.cpp#34046` (`MIT`) | [dsp/q4_engine.c](file:///dsp/q4_engine.c) | **ADOPT (P2)** |
| **S9** | **Fuse `DFlashGroupedConv.finish` + residual add + next `RMSNorm`** & **fuse `SIGMOID → ×2.0 → HC_POST`** & **single `8192→260` `hc_down_inject`** | Eliminates **10 `[M, H]` round-trips/draft step** + cuts 80 HC boundary passes/token! | `sglang#55399` (`Apache-2.0`), `llama.cpp#33707` (`MIT`), `ik_llama#3109` (`MIT`) | [dsp/spec_draft.c](file:///dsp/spec_draft.c), [dsp/q4_engine.c](file:///dsp/q4_engine.c) | **ADOPT (P1)** |
| **S10** | **Long-context mixed Hessians (`gostar77` `RADGRAM2`, `Apache-2.0`) + protect 38 outlier experts + `hc_* ≥ Q8_0`** | Eliminates **`128K–384K` NLL drift**, cuts p99.9 KL, prevents `-51.5%` control-tensor KLD cliff | `gostar77/qwen4-35b-a3b-hessians` (`Apache-2.0`), `llama.cpp#33685` (`MIT`) | [hw_quant/colab_quantize_qwen4_hvx.py](file:///hw_quant/colab_quantize_qwen4_hvx.py), [hw_quant/scripts/solve_pareto.py](file:///hw_quant/scripts/solve_pareto.py) | **ADOPT (P1)** |
| **S11** | **Unscaled `F8_E4M3` QSA raw indexer keys** (`k_layernorm` after mean-4 pool is scale-invariant!) | **2× smaller QSA indexer cache** (`32 → 16 B/tok/L` = **160 MB** at 1M ctx across 10L!) w/ zero scale math | `llama.cpp#33912`/`#33911`/`#33913` (`MIT`) | [dsp/qsa_attn.c](file:///dsp/qsa_attn.c), [src/kv_spill.c](file:///src/kv_spill.c) | **TEST (P2)** |
| **S12** | **Mid-prefill checkpoint capture + min-step thinning + zero extra spec-blocks for PLE `short_conv`** | Resumes interrupted 128K–1M prefills & caps 60 MiB/ckpt GDN bloat | `llama.cpp#34087`/`#34101` (`MIT`), `vllm#72629` (`Apache-2.0`) | [src/prefix_cache.c](file:///src/prefix_cache.c), [dsp/q4_engine.c](file:///dsp/q4_engine.c) | **ADOPT (P2)** |
| **S13** | **Hybrid `DMTP` (`blk.40` MTP `T1` + `Piggy12` dual-anchor DFlash2)** | **+14.4–35.6% AL** over standalone DFlash2 (*Phase 3 — only when experts are mostly RAM-resident!*) | `sglang#55468` (`Apache-2.0`), `arXiv:2611.37561` | [dsp/spec_draft.c](file:///dsp/spec_draft.c), [src/spec_decode.c](file:///src/spec_decode.c) | **TEST (P3)** |
| **S14** | **Pin expert stager threads (`STRATA_STAGER_CPUS` pattern)** to dedicated cores separate from DSP poll & Oryon `tier2_neon.c` | Prevents I/O-thread contention during miss overlap | `Strata#8801` (`MIT`) | [src/expert_cache.c](file:///src/expert_cache.c) | **ADOPT (P2)** |
| **S15** | **`Q8_0` / `FP8 E4M3` Engram alternative to `BF16`** (128 B/row HVX aligned!) | **½ disk (`40.96 → 20.48 GB`), ½ Wi-Fi push time, 1.94× cache density** for `0.0000–0.0027` KL | Unsloth (`Apache-2.0`), `gostar77` (`Apache-2.0`) | [tools/pack_engram.c](file:///tools/pack_engram.c), [src/engram_ufs.c](file:///src/engram_ufs.c) | **TEST (P1)** |
| **S16** | **Skip `mmap` for PLE (`O_DIRECT`/`preadv` only)** & **skip `IQ4_NL` / `Q1_0` PLE** | Avoids `2×–3×` Linux `mmap` fault slowdown (`#28136`) & `16 min` cold fault startup (`sglang#54412`) & RAM-tight expert eviction (`#33970`) | `llama.cpp#28136`/`#33970` (`MIT`), `sglang#54412` (`Apache-2.0`) | [src/engram_ufs.c](file:///src/engram_ufs.c) *(already `O_DIRECT`!)* | **KEEP / SKIP `mmap`** |

### 4.3 Verified Repository & Checkpoint License Summary

| Repository / Asset | Verified License | Harmony Reuse Policy |
|---|---|---|
| `ggml-org/llama.cpp`, `ikawrakow/ik_llama.cpp`, `z-lab/dflash`, `fla-org/flash-linear-attention`, `Niko1221/Strata`, `qoder3/Strata`, `ml-explore/mlx-lm`, `SJTU-IPADS/PowerInfer` | **`MIT`** | Permissive — algorithms & MIT-attributed code OK |
| `vllm-project/vllm`, `sgl-project/sglang`, `kvcache-ai/ktransformers`, `alibaba/MNN`, `google-ai-edge/LiteRT-LM`, `cactus-compute/cactus`, `Qwen/Qwen4-35B-A3B`, `RadixArk/Qwen4-35B-A3B-Dflash2`, `Piggy12/Qwen4-35B-A3B-dmtp`, `gostar77/qwen4-35b-a3b-hessians`, `unsloth`, `bartowski`, `strata-engine`, `mlx-community`, `litert-community` | **`Apache-2.0`** | Permissive (preserve `NOTICE` / attribution) |
| `pytorch/executorch`, `NexaAI/nexa-sdk` | **`BSD` / `BSD-3-Clause`** | Permissive (preserve copyright notice) |
| `ROCm/FastFlowLM` | `MIT` runtime + **proprietary NPU bins** | Runtime MIT only; never redistribute NPU binaries |
| `NVIDIA/TensorRT-LLM` | Mixed `Apache-2.0` + **`NVIDIA SLA`** | **Check per-directory header; concept reference only for SLA dirs** |
| `omko-ai/Qwen4-35B-A3B-QNN` & `omko-ai/...-GGUF` | **`OOML v1.0`** *(custom)* | **DO NOT COPY code, weights, or wheel — benchmark comparison only** |

---

## 5. Primary Source Index

- **Papers:** DeepSeek Engram [`arXiv:2601.07372`](https://arxiv.org/abs/2601.07372) · DFlash v1 [`arXiv:2602.06036`](https://arxiv.org/abs/2602.06036) · GSQ [`arXiv:2604.18556`](https://arxiv.org/abs/2604.18556) · RCO [`arXiv:2605.00649`](https://arxiv.org/abs/2605.00649) · SlackTier [`arXiv:2611.13413`](https://arxiv.org/abs/2611.13413) · DMTP [`arXiv:2611.37561`](https://arxiv.org/abs/2611.37561) ([blog](https://sylvan820.github.io/D-MTP/))
- **GitHub Repos:** [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) · [`ikawrakow/ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) · [`vllm-project/vllm`](https://github.com/vllm-project/vllm) · [`sgl-project/sglang`](https://github.com/sgl-project/sglang) · [`Sylvan820/sglang-dmtp`](https://github.com/Sylvan820/sglang-dmtp) · [`z-lab/dflash`](https://github.com/z-lab/dflash) · [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) · [`NVIDIA/TensorRT-LLM`](https://github.com/NVIDIA/TensorRT-LLM) · [`kvcache-ai/ktransformers`](https://github.com/kvcache-ai/ktransformers) · [`Niko1221/Strata`](https://github.com/Niko1221/Strata) · [`qoder3/Strata`](https://github.com/qoder3/Strata) · [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm) · [`jundot/omlx`](https://github.com/jundot/omlx) · [`heerte869-droid/qwen4-mlx-qat`](https://github.com/heerte869-droid/qwen4-mlx-qat) · [`alibaba/MNN`](https://github.com/alibaba/MNN) · [`google-ai-edge/LiteRT-LM`](https://github.com/google-ai-edge/LiteRT-LM) · [`pytorch/executorch`](https://github.com/pytorch/executorch) · [`SJTU-IPADS/PowerInfer`](https://github.com/SJTU-IPADS/PowerInfer) · [`ROCm/FastFlowLM`](https://github.com/ROCm/FastFlowLM) · [`NexaAI/nexa-sdk`](https://github.com/NexaAI/nexa-sdk) · [`cactus-compute/cactus`](https://github.com/cactus-compute/cactus)
- **Hugging Face Repos & Datasets:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (commits `e45bb9529f`, `c93e56b887`; discussions `#105`, `#116`, `#121`, `#123`) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) · [`omko-ai/Qwen4-35B-A3B-QNN`](https://huggingface.co/omko-ai/Qwen4-35B-A3B-QNN) · [`omko-ai/Qwen4-35B-A3B-llama_cpp-GGUF`](https://huggingface.co/omko-ai/Qwen4-35B-A3B-llama_cpp-GGUF) · [`strata-engine/Qwen4-35B-A3B-Strata`](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) · [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) · [`gostar77/qwen4-35b-a3b-hessians`](https://huggingface.co/datasets/gostar77/qwen4-35b-a3b-hessians) · [`gostar77/qwen4-35b-a3b-iq6r-radiance`](https://huggingface.co/gostar77/qwen4-35b-a3b-iq6r-radiance) · [`StillDeadcode/qwen4-35b-a3b-iqr-v4`](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4) · [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) · [`lmstudio-community/Qwen4-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF) · [`Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX`](https://huggingface.co/Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX) · [`litert-community/Qwen4-35B-A3B`](https://huggingface.co/litert-community/Qwen4-35B-A3B) · [`hermitdave/Qwen4-35B-A3B-imatrix`](https://huggingface.co/datasets/hermitdave/Qwen4-35B-A3B-imatrix)
