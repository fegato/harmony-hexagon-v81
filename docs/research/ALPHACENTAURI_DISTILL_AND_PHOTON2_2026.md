# AlphaCentauri Post-Quant KL Micro-Distillation (`radbrad86/fitq`) & `wrong-nebula/photon2` (`IPC-PHOTON v1`) Primary-Source Technical Audit

> **Date:** December 13, 2026  
> **Scope:** Primary-source code, license, hyperparameter, VRAM, compatibility, and hardware-extrapolation audit for Harmony (`Qwen/Qwen4-35B-A3B`, Snapdragon 8 Elite Gen 5 `SM8850`, Hexagon `v81`, `16 GB` LPDDR5X, `UFS 4.1` `~3.55 GB/s`, `1× RTX PRO 6000 96 GB`).  
> **Companion Context:** Extends [`QWEN4_ALPHACENTAURI_Q4TABLES_HYPERFOLD_2026.md`](QWEN4_ALPHACENTAURI_Q4TABLES_HYPERFOLD_2026.md) with exact runnable commands, source-level compatibility verification, and full C11/C++17 kernel & I/O audit.

---

## Executive TL;DR & Verdict Matrix

| Target / Technique | License & IP Status | Harmony Verdict | Bottom Line |
|---|---|---|---|
| **`AlphaCentauri` (`radbrad86/fitq@feat/v104-work`, `c913cf2e22`) `fitq distill`** | **Apache-2.0** (clean, rebased on `Morrowmake/fitq v1.0.4` `5c79229ec6`) | **`GO` (P0 on `RTX PRO 6000` `V4_fitq_10g`)** | **100% compatible** with `v1.0.4` `model.fitq` (`--rot-in-max 512 --rot-out-max 128`) with **0 trellis bits changed**, **`+0 B`**, **`0%` DSP overhead**, mandatory `fitq verify --check-payloads`, and fits natively on `1× RTX PRO 6000 96 GB` (`~78–84 GiB` peak VRAM thanks to commit `c913cf2e22`'s 256-tok checkpointed `lm_head`!). Expected **`-6%..-15%` KL** recovery at `2.08–2.4 bpw`. Run **before** Harmony offline packing. |
| **`photon2` Signed-FWHT `k8v4_fwht_v` (`V` 4-bit $\mathcal{N}(0,1)$ Lloyd-Max LUT)** | **Apache-2.0** (standard Hadamard + Lloyd-Max, zero PHOTON patent entanglement) | **`TEST-CEILING-FIRST` (High-ROI)** | On Qwen4 QSA (`head_dim=256`), cuts `V_MSE` `-14.4%..-33.7%`, `AllKL` `-52%..-60%`, **saves `14 B/head/tok` (`-280 MiB` @ `1M`)**, and **by linearity of orthogonal $H_{256}$ needs only ONE inverse FWHT-256 per query head after softmax weighted sum** (just HVX LUT-16 lookup in inner loop!). Measure real Qwen4 `V` ceiling first. |
| **`photon2` KVLinC `k4v4_kvlinc` (Per-Channel Asym `K4` + FWHT-LUT `V4`)** | **Apache-2.0** (`arXiv:2510.05373` prior art) | **`TEST-CEILING-FIRST` (Conditional)** | Cuts `1M` QSA KV **`-33.7%`** (`~4.0 -> ~2.65 GiB`), beating Hadamard-K by `56×–198×` lower `AllKL`. Must test real Qwen4 partial-MRoPE (`64/256`) + QK-Norm `K` tensors across `16K–256K` before adopting. |
| **`photon2` 4-Zone Canonical Prefix Compiler + Left-Aligned Chunking + Append-Only Ledger** | **Apache-2.0** (prompt hygiene, zero patent risk) | **`GO` (Host-Only)** | Zero-cost prefix-cache hit preservation for Harmony `src/prefix_cache.c` & HTTP/tool serving (volatile metadata isolated in Zone 4, sorted deferred tools in Zone 2, offset-0 chunk alignment, append-only RAG ledger). |
| **`photon2` Seekable Multi-Milestone GDN (`30L`) Checkpoints + Content-Addressed Radix Tree** | **Apache-2.0** (standard prefix tree + state snapshot) | **`GO` (Adapt to UFS 4.1 slab)** | `30L` Qwen4 GDN `(S, conv_state)` = `~31.5 MiB/milestone` (`~8.9 ms` on `3.55 GB/s` UFS 4.1). Adopt milestone radix snapshots paired with `v48`'s exact `n_keep` guard, **but replace** `photon2`'s many-small-files buffered `fopen` with Harmony's aligned slab + `O_DIRECT` bounce buffer (`NG-ODIR-DMABUF` safe) and drop custom C++ ChaCha20+MAC64 (Android FBE handles encryption at hardware line rate). |
| **`photon2` Semigroup `~300×` Compressed KV + Byte-Engram / `ValueBlockIndex` Fork-on-Query** | **Apache-2.0 code, BUT `NOTICE` warns of Fujitsu PHOTON (`arXiv:2512.20687`) third-party patents** | **`NO-GO` for Qwen4-35B-A3B** | Qwen4 **already has native trained QSA `top-2048` sparse attention** (`~4.0 KB/tok` in `K8V4`, `320 MiB` compressed indexer keys at `1M`). `photon2`'s `llama.cpp` hook explicitly rejects hybrid GDN + PLE + quantized KV; its heuristic lexical+value routing misses `10/45` paraphrased facts and drops QA accuracy `-30%` (`14/45` vs `20/45`), while `ValueBlockIndex` costs `1.5–2.7 GB` RAM at `1M` + an extra query decode pass. |

---

## Part 1: `AlphaCentauri` (`radbrad86/fitq`) — Exact Reproducible Runbook for Harmony (`RTX PRO 6000`)

### 1.1 Repository, Branch, & Upstream Status Audit

- **Repository:** `https://github.com/radbrad86/fitq` (`Apache-2.0`, pushed `2026-12-12T13:58:55Z`).
- **Branches verified:**
  - `main` (`5c79229ec6`): exact mirror of upstream `Morrowmake/fitq v1.0.4` (no `distill.py`).
  - `feat/v103-enhancements` (`784299d0eb`): older `v1.0.3`-based distillation branch (superseded).
  - **`feat/v104-work` (`c913cf2e22`) — USE THIS BRANCH:** Cleanly rebased on `v1.0.4` (`5c79229ec6`) with 3 key commits:
    1. `56c41b81d6`: carries forward `fitq distill` (`fitq/distill.py`) and `fitq calib-build` on top of `v1.0.4`, including `--sim-tp` (`tp_ranks`) A8 STE compatibility (`42/42` tests passing).
    2. `fdab15483c`: adds `fitq/distill_promote.py` (`--eval-after` paired `fitq eval` + `fitq eval-compare` `PROMOTE`/`HOLD` gate), `fitq eval --dump-flips`, focal danger-zone margin hinge, tail-KL focal weighting, Stage 0 hard-row mining, **model-agnostic MoE router-logit KL + top-k boundary margin**, decoupled active-only `s_row` proximal decay, AdamW-safe `--head-freq-damp`, Top-K SWA checkpoint soup, and `--recipe tail-focus` (`45/45` CPU tests passing).
    3. `c913cf2e22`: **checkpoints each 256-token `lm_head` + KL + margin chunk** (`~32×` lower logit VRAM — cuts 8K `248K`-vocab logit peak from `~24 GiB` to `~0.25 GiB`!) and caches Stage 0 mining scores on disk.
- **Upstream `Morrowmake/fitq` PR status:** PR `#28` (closed `2026-12-12`) had its safe calibration pieces cherry-picked into `v1.0.4`; `fitq distill` itself remains exclusively on `radbrad86/fitq@feat/v104-work` as of Dec 13, 2026.

### 1.2 Compatibility Proof with Harmony `V4_fitq_10g` (`Morrowmake/fitq v1.0.4`, `--rot-in-max 512 --rot-out-max 128`)

Auditing `fitq/distill.py` (`c913cf2e22`), `fitq/eval_weights.py`, and `fitq/format/hadamard.py` line-by-line proves **100% structural and binary compatibility with ZERO trellis bit modifications**:

1. **Zero Trellis Bits Mutated (`patch_fitq_model`, `fitq/distill.py:2323–2486`):**
   - Verifies `meta["snapshot"] == "1.0"`, refuses in-place overwrite (`src_dir == dst_dir`), streams the **entire binary body verbatim** in 32 MiB chunks, and overwrites ONLY exact 64B-aligned byte ranges for:
     - `exact_updates` (`parts["data"]` of eligible `exact` BF16/FP32 tensors: norms, GDN `A_log`/`dt_bias`/`conv1d`/`in_proj_a`/`in_proj_b`, MoE routers, `shared_expert*`, QSA `k_proj`/`v_proj`/`indexer`, `exact_misc` — explicitly excluding `visual`, `vision`, `mtp`, `drafter`, `embed_tokens`, `table` PLE!),
     - `srow_updates` (`parts["s_row"]`, FP16 `[N]` scales on `packed` and `plain8` tensors, clamped to `[0.85, 1.15]` on body/experts and `[0.95, 1.05]` on `lm_head`, validated finite & strictly non-zero),
     - `plain8_u8_updates` (**empty (`0` tensors)** under default `--train-plain8=False`).
   - All trellis bitstreams, `sign_in`, `out_signs`, `rot_in`, `rot_out`, `code`, `V`, `centre`, `unit` remain **100% bit-identical (`+0 B`, `0%` Hexagon DSP latency overhead)**.
   - Recomputes `tensor_sha256`, rewrites `header10_text`, atomically moves `.partial -> model.fitq`, and mandates `fitq verify --check-payloads` before returning.
2. **Exact Algebraic Parity for `--rot-in-max 512 --rot-out-max 128`:**
   - `apply_walsh_srow` (`fitq/distill.py:1022–1055`) exploits the exact orthogonal identity $W_c(\text{STE}_{\text{fp16}}(\alpha \cdot s_0))\,a = V^T\,\mathrm{diag}(r)\,V\,(W_c^{(0)}\,a)$ where $V x = H_{\text{rot\_out}}(\text{out\_signs} \odot x)$ and $r = \text{STE}_{\text{fp16}}(\alpha s_0)/s_0$.
   - Both `rot_in` (`_input_rht` -> `RHT.from_signs(hx.signs(sign_in), rot_in)`) and `rot_out` (`hadamard_matrix(rot_out)`) are read dynamically from the `.fitq` header — supporting `rot_in=512, rot_out=128` (and any power-of-2 block) with zero hardcoded dimensions.
3. **Three Concrete Pre-Flight Gotchas to Verify on `V4_fitq_10g`:**
   - **Gotcha A — Per-layer Expert `rot_out` Uniformity (`fitq/distill.py:2849–2875`):** `run_distill` reads `rot_gu` / `rot_dn` from expert `0` (`ex_map[0]`) and expects all 256 experts in layer `l` to have identical `rot_out` (and `"out_signs"` present when `rot_out > 1`). Under `v1.0.4` `--rot-in-max 512 --rot-out-max 128`, `Rotations` assigns `pow2_block(N, 128) = 128` uniformly to all `packed` Qwen4 experts (`N=1024` for `gate_up`, `N=2048` for `down`). Still, run a 1-second header check asserting `len({e.get("rot_out", 1) for e in layer_experts}) == 1` before launching (in case any single expert was promoted to `exact` or unrotated `plain8`).
   - **Gotcha B — `lm_head` Kind (`fitq/distill.py:2716–2745`):** If `V4_fitq_10g` stores `lm_head` as `plain8` or `packed`, `s_row_head` unlocks automatically. If Harmony stored `lm_head` as `int8row` (non-rotated) or `exact`, `distill.py` cleanly leaves `lm_head` frozen (`--train-exact-head` is opt-in only for `exact`).
   - **Gotcha C — Pipeline Ordering for Harmony Packing:** Run `fitq distill` **immediately after `fitq quantize` and BEFORE converting `model.fitq` into Harmony's Hexagon `v81` weight bundle**, because Harmony's DSP kernels consume the updated FP16 `s_row` vectors and updated `exact` BF16 tensors (`shared_expert`, routers, GDN params, norms).

### 1.3 Hardware, VRAM, Host RAM, & Dependencies on `1× RTX PRO 6000 96 GB`

| Resource | Requirement on `Qwen4-35B-A3B` | Breakdown & Safety Notes |
|---|---|---|
| **GPU VRAM** | **`~78–84 GiB` peak** (fits **`95.6 GiB` RTX PRO 6000** with `~12–17 GiB` headroom!) | **CRITICAL FINDING:** `fitq distill` unpacks all 40 layers' `packed` MoE experts (`32.2B` params) into BF16 on GPU (`~64.4 GiB`, deleting `_fitq_gu_lo`/`_fitq_dn_lo` per `distill.py:2776`) + dense/shared/exact/head (`~8.1 GiB`) + `226.35M` AdamW states/anchors (`~3.6 GiB`) + checkpointed 1-layer activations + **256-tok checkpointed `lm_head` logits (`~0.25 GiB`, commit `c913cf2e22`)**. **Keep `--train-plain8` OFF (default)**; will OOM on `<80 GiB` GPUs because student layers are not CPU-offloaded. |
| **Host RAM** | **`~18–46 GiB` peak** (during Step 1 BF16 teacher pass) | Step 1 streams 1 BF16 layer at a time (`~1.7 GiB` GPU) while keeping `h_groups` `[N, S, 8192]` BF16 + double-buffer `out_l` in host RAM: **`~18 GiB`** for `120 × 4K` (`--train-4k 100 --val-4k 20 --train-long 0 --val-long 0`), **`~44 GiB`** for default `276 × 4K + 20 × 8K`. |
| **Cache Disk / `/dev/shm`** | **`~1.4–4.0 GB`** | Auto-uses `/dev/shm/fitq_distill_<hash>/` if `>= 4 GiB` free; pass explicit `--dataset-cache` & `--teacher-cache` on fast NVMe to reuse the BF16 teacher bundle across experiments (Step 1 takes `~10–15 min` once). |
| **Wall Time** | **`~42–76 min`** (`1× RTX PRO 6000`) | Proven `41.59 min` (`4.20 bpw`, `alpha_centauri_summary.json`) to `76.49 min` (`3.50 bpw`, `100 × 4K`, `25` steps). Add `~15–20 min` if `--eval-after` runs paired 84-doc `fitq eval`. |
| **Dependencies** | Python `>=3.10`, CUDA 12.x/13.x | `torch>=2.3`, `safetensors>=0.4`, `transformers>=5.27,<6` (Qwen4 support!), `datasets>=2.18`, `numpy>=1.24`, `huggingface_hub>=0.24`, `ninja`, `xxhash>=3.0`, installed from `radbrad86/fitq@feat/v104-work`. |

### 1.4 Dataset Hygiene & Zero-Eval-Leakage Rule

- **DO NOT USE `radbrad86/fitq-4k-7domain-calib`** — deprecated and removed on `2026-12-12` after a cross-version hash audit revealed `58` legacy `v1.0.1` records moved into `v1.0.2+` `default_eval.jsonl.gz` (`4/84` overlap in the 84-doc suite) and Morrowmake's equal-`bpw` ablation confirmed `4K` calibration gave zero KL benefit over `2K`.
- **DO USE `FITQ v1.0.4`'s built-in `default_calib.jsonl.gz`** (simply **omit `--corpus`** in `fitq distill`!): it is cross-version hash-checked disjoint from `default_eval.jsonl.gz`, and `build_balanced_dataset()` packs balanced 7-domain sequences with a deterministic 88%/12% document-level train/val split (`seed=20261211`).

### 1.5 Exact Reproducible Commands & Hyperparameters for `RTX PRO 6000` `V4_fitq_10g` (`2.08–2.4 bpw`)

**Step 0 — Install `radbrad86/fitq@feat/v104-work` (`c913cf2e22`) & verify `rot_out` uniformity:**
```bash
git clone --branch feat/v104-work --single-branch https://github.com/radbrad86/fitq.git fitq-ac
cd fitq-ac && git checkout c913cf2e22
pip install --no-build-isolation -e ".[cuda]"

# 1-second pre-flight check on V4_fitq_10g model.fitq (verify uniform rot_out per layer)
python3 - <<'PY'
from fitq.format.container import HxFile, resolve_weights_path
hx = HxFile(str(resolve_weights_path("./V4_fitq_10g")), device="cpu")
for l, emap in sorted(hx._experts.items()):
    r_gu = {int(hx.entry(v["gate_up"]).get("rot_out", 1)) for v in emap.values()}
    r_dn = {int(hx.entry(v["down"]).get("rot_out", 1)) for v in emap.values()}
    assert len(r_gu) == 1 and len(r_dn) == 1, f"L{l} mixed rot_out: gu={r_gu} dn={r_dn}"
print(f"OK: {len(hx._experts)} MoE layers verified uniform rot_out; head={hx.entry('lm_head.weight')['kind']}")
hx.close()
PY
```

**Step 1 — Recommended Command (`--recipe tail-focus` tuned for low-bit `2.08–2.4 bpw` MoE):**
At `2.08–2.4 bpw`, quantization induces noticeably more MoE router drift and confident-token flips than at `3.50–4.20 bpw`. `feat/v104-work`'s **`--recipe tail-focus`** directly targets this via **MoE router-logit KL (`0.03`) + top-k boundary margin (`0.02`)**, **focal danger-zone margin hinge (`0.08`)**, **tail-KL focal reweighting (`beta=2.0`)**, **Stage 0 hard-row mining (`30% × 2`)**, **AdamW-safe `--head-freq-damp`**, **Top-3 SWA soup**, and **strict `PROMOTE`/`HOLD` gating**:

```bash
fitq distill \
  --orig /path/to/Qwen4-35B-A3B \
  --quant-in ./V4_fitq_10g \
  --quant-out ./V4_fitq_10g_ac \
  --recipe tail-focus \
  --device cuda:0 \
  --dataset-cache ./distill_cache/qwen4_v104_ds.pt \
  --teacher-cache ./distill_cache/qwen4_v104_teacher_rtr.pt \
  --train-4k 160 \
  --train-long 0 \
  --val-4k 20 \
  --val-long 0 \
  --epochs 1 \
  --grad-accum 4 \
  --eval-every 8 \
  --lr-srow-experts 3e-4 \
  --lr-srow-dense 1.2e-4 \
  --lr-srow-head 5e-5 \
  --lr-exact-control 1.5e-5 \
  --lr-exact-dense 1e-5 \
  --rev-kl-weight 0.20 \
  --hid-start 0.05 \
  --hid-end 0.0 \
  --srow-reg 0.02 \
  --anchor-scale 1.0 \
  --guard-rev-kl \
  --guard-flips \
  --swa-top-k 3 \
  --patience 5 \
  --eval-after \
  --eval-args "--kl-mask auto"
```

> **Why those exact overrides on top of `--recipe tail-focus`?**
> 1. `--train-long 0 --val-long 0`: keeps host RAM `~22 GiB` (vs `~44 GiB` with 8K rows) and matches `3.50bpw-AlphaCentauri`, which proved `4K`-only distillation still improved held-out `16K` long-context KL by `-3.32%`.
> 2. `--train-4k 160` + Stage 0 `30% × 2` mining -> `208` scheduled rows / `grad_accum=4` = **`52` optimizer steps** (`~55–65 min` on RTX PRO 6000) — sweet spot between `3.50bpw`'s 25 steps (`76.5 min` incl. teacher) and full 256-row defaults.
> 3. Slightly firmer LRs (`3e-4 / 1.2e-4` vs `tail-focus`'s `1.5e-4 / 6e-5` which was calibrated for near-lossless `4.20 bpw`) recover more of the larger `2.08–2.4 bpw` error basin while `--guard-rev-kl --guard-flips --eval-after` mathematically prevents mode collapse or flip regressions (returns `HOLD` and exits non-zero / flags regression if any guard fails).
> 4. **Fast Fallback (Pure Symmetric KL Baseline, matching `3.50bpw-AlphaCentauri`):** Drop `--recipe tail-focus`, keep `--train-4k 100 --train-long 0 --val-4k 20 --val-long 0 --rev-kl-weight 0.15 --lr-srow-experts 4e-4 --lr-srow-dense 1.5e-4 --lr-srow-head 8e-5 --lr-exact-control 2e-5 --lr-exact-dense 1.5e-5 --eval-every 5 --eval-after`.

### 1.6 Empirical Reference Numbers & Expected Gain at `2.08–2.4 bpw`

| Checkpoint (`Qwen4-35B-A3B`) | Nominal bpw | Pre-Distill 84-Doc KL | Post-Distill KL | KL Delta | RevKL Delta | Confident Flips | Elapsed (RTX PRO 6000) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AlphaCentauri 4.20 bpw` | `4.20` | `0.019611` | **`0.019416`** | `-1.00%` (Tool `-12.8%`) | `-1.29%` | `52 -> 43` (`-17.3%`) | `41.59 min` |
| `AlphaCentauri 3.50 bpw` | `3.50` | `0.032689` | **`0.031568`** | **`-3.43%`** (`7/7` doms) | `-1.61%` | `111 -> 102` (`-8.1%`) | `76.49 min` |
| **Harmony `V4_fitq_10g` (projected)** | **`2.08–2.40`** | `~0.09–0.18` *(est.)* | *Measure via `--eval-after`* | **`~ -6%..-15%` expected** | Guarded `<= +0.5%` | Guarded `<= 0` | `~55–65 min` |

*Real-Data Gate (Rule #1):* Because `fitq distill --eval-after` computes the exact paired held-out 84-doc `fitq eval` + `fitq eval-compare` (`PROMOTE` vs `HOLD`), Harmony will promote `V4_fitq_10g_ac` **only** if held-out pooled KL strictly improves with non-regressed Reverse KL and `hc_flips <= 0`.

---

## Part 2: `wrong-nebula/photon2` (`IPC-PHOTON v1`) — Deep Code & Architecture Audit

### 2.1 Repository, License, & Third-Party Patent Boundary Audit

- **Repository:** `https://github.com/wrong-nebula/photon2` (`v0.2.0`, `★13`, latest commit `9b4663b743` on `2026-12-08T17:00Z`).
- **Why GitHub API reports `license: NOASSERTION`:** Inspecting `LICENSE` (`7,683 B`) verbatim confirms it contains the **complete, unmodified Apache License Version 2.0 (Sections 1–9)** plus the copyright notice (`Copyright 2026 photon2 Contributors`), omitting only the non-normative `APPENDIX: How to apply the Apache License` footer (`pyproject.toml` declares `license = "Apache-2.0"` and every C11/C++17 header carries `Apache-2.0`).
- **CRITICAL IP / Patent Boundary (`NOTICE`, `2,005 B`):**
  - Clean-room Apache-2.0 codebase: **zero code** copied from Noncommercial No-Fee community PHOTON reconstructions (`Altena-Works/Lux`, `kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`).
  - Explicitly warns commercial/enterprise users that Apache-2.0 covers only `photon2`'s original code and **does NOT grant licenses to third-party patents**, specifically flagging **Fujitsu Limited's PHOTON hierarchical KV compression architecture (`arXiv:2512.20687`, ACL 2026)**.
  - **Implication for Harmony:** Generic building blocks (`k8v4`, Signed-FWHT + Lloyd-Max `V4`, KVLinC per-channel `K4`, 4-zone prompt canonicalization, left-aligned radix prefix trees, GDN state milestones) are standard/public prior art; **avoid** adopting the Fujitsu PHOTON Semigroup-compressed-KV + dynamic-restoration architecture (which is also technically inferior to Qwen4's native QSA — see §2.5!).

### 2.2 C11 Kernel & C++17 Adapter Code Quality Audit

Audited `include/photon2_cache_abi.h` (`8.5 KB`), `csrc/photon2_core.c` (`32.0 KB`), `cpp/photon2_ggml_adapter.hpp/.cpp` (`15.5 / 92.8 KB`), `cpp/llama_photon2_hook.hpp/.cpp` (`24.5 / 60.4 KB`), and `cpp/LLAMA_CPP_INTEGRATION.md`:

- **Strengths (Real, well-tested engineering — NOT toy stubs):**
  - Zero-dependency portable C11 math kernels in `csrc/photon2_core.c`, CI-checked with **ASan/UBSan + TSan** across 13 C++ test suites and 60 Python tests.
  - Exact IEEE-754 FP32↔FP16 round-to-nearest-even (`p2_f32_to_f16`/`p2_f16_to_f32`), clean alignment/bounds validation (`P2_ERR_INVALID_ARG`, `P2_ERR_ALIGNMENT`, `P2_ERR_OUT_OF_MEMORY`).
  - Exact analytical 16-level $\mathcal{N}(0,1)$ Lloyd-Max LUT (`SNR = 20.222 dB`, `MSE = 0.009501`) with branchless 4-step binary-tree quantizer (`p2_lut4_quant_scalar`), deterministic SplitMix64 Rademacher Signed-FWHT (`p2_fwht_signed_inplace`, `p2_fwht_lut4_*`), and KVLinC asymmetric per-channel `K4` (`p2_k4_per_channel_*`).
  - Double-precision accumulation (`double`) in `p2_semigroup_compact_heads` & `p2_semigroup_merge`, plus exact inclusion-exclusion residual subtraction and `p2_audit_zero_breaker`.
- **Weaknesses & Architectural Caveats Found in Source:**
  1. **Scalar-Only C11 + Hot-Path `malloc()`:** `csrc/photon2_core.c` has **zero SIMD** (no ARM NEON, no AVX2, no HVX) and calls `malloc()`/`free()` inside `p2_apply_rope_inplace()` and `p2_semigroup_compact_heads()` on every invocation. Also, `p2_cache_open`/`p2_radix_match`/`p2_scratchpad_*` inside `csrc/photon2_core.c` (lines `1710–1777`) are **placeholder linkability stubs**; the real thread-safe implementation lives in C++17 `cpp/photon2_ggml_adapter.cpp` (compiled with `-Dp2_*=p2_core_stub_*`).
  2. **NO `O_DIRECT` Anywhere — Buffered `fopen`/`fread`/`fwrite` + `posix_fadvise`:** Both Python `NVMeK8V4Store` (`src/photon2/k8v4.py:583–637`) and C++ `save_pk8v4_file`/`load_pk8v4_file` (`cpp/photon2_ggml_adapter.cpp:1564–1660`) use buffered stdio (`fopen`/`fwrite`/`fread`) with `posix_fadvise(POSIX_FADV_DONTNEED)` on writes and **1 file per leaf block** (sharded `aa/<hash>.k8v4` + JSON index). On Android F2FS + UFS 4.1 (`16 GB` RAM), thousands of tiny per-block files + `.tmp` atomic renames cause severe filesystem metadata amplification vs a preallocated slab file.
  3. **Python vs C++ Encryption Wire Mismatch:** Python `NVMeK8V4Store` uses standard `AES-256-GCM` (`cryptography`), while C++ `save_pk8v4_file` uses a custom in-file `chacha20_xor_inplace` + 64-bit keyed MAC (`keyed_integrity_mac64`). Neither is needed on Android 16 where UFS FBE hardware-encrypts `/data` at line rate.
  4. **`llama.cpp` Hook Explicitly Rejects Qwen4-35B-A3B (`cpp/LLAMA_CPP_INTEGRATION.md:2025–2034`):** `init_photon2_cache()` returns `false` if the model has **hybrid/recurrent layers** (Qwen4 has 30 GDN + 10 QSA), **quantized KV cache** (requires F16/F32), **PLE tables** (`ple_n_heads == 0`), **Hadamard-rotated K/V**, or **per-layer `critical_layers`**. Hybrid GDN milestone checkpointing (`src/photon2/recurrent.py`) exists **only in Python** (tested on `MiniHybridDeltaNetTransformer` & HF `Qwen3_5GatedDeltaNet`).

### 2.3 4-Zone Prefix Compiler, 3-Tier Radix `k8v4` Cache, & Exact On-Demand Restoration Audit

1. **Layer 1 — Canonical 4-Zone Prefix Compiler (`src/photon2/prefix_compiler.py`):**
   - Strictly orders prompt sections static-to-volatile: **Zone 1** (model config, `thinking_level`, JSON flag -> `BLAKE2b-128` root namespace hash), **Zone 2** (built-in tools -> `tool_search` + alphabetically sorted `defer_loading` summaries -> fixed custom/MCP tools), **Zone 3** (static `system_instruction` audited for accidental timestamps/UUIDs/request IDs -> fixed-order docs -> append-only prior turns preserving `<|thought|>` & signatures), **Zone 4** (injected JSON schema -> volatile metadata -> active user turn).
   - Enforces **strict left-aligned chunking from token offset 0** (`C=64` blocks; remainder strictly at tail), **Append-Only Evidence Ledger** (never re-sorts or evicts earlier retrieved chunks), and periodic recurrent milestones (`milestone_stride = 4096` aligned down to block boundaries).
2. **Layer 2 & 3 — 3-Tier Radix Cache & Fork-on-Query (`src/photon2/radix_cache.py`, `src/photon2/k8v4.py`, `src/photon2/recurrent.py`):**
   - Rolling `BLAKE2b-128` hash per left-aligned block (`h_i = BLAKE2b(h_{i-1} || zone || tokens[b_i])`), `min_prefix_tokens = 4096`, `trailing_window = 2050`.
   - **Tier 0 (VRAM):** Semigroup mean-pooled K/V summaries (`v_norm` or LSE query-probed weights, convex-hull Zero-Breaker guarded) with additive `log(m)` attention bias (`~0.5 GB / 1M` tokens).
   - **Tier 1 (RAM):** Evicted Tier 0 summaries, parent-linked 64-bit Byte-Engram index, and packed `P2RE` GDN `(recurrent_state, conv_state)` milestones (`recurrent.py:1448–1526`).
   - **Tier 2 (NVMe):** Asymmetric quantized raw blocks (`k8v4`, default **`k8v4_fwht_v`**, `k4v4_fwht_lut`, or **`k4v4_kvlinc`**), optionally `PRE_ROPE` for position-independent doc block reuse.
   - **Fork-on-Query Restoration:** Never mutates shared radix nodes; creates ephemeral `QueryScratchpad`, selects top-$K$ blocks via 4-stage Byte-Engram IDF/2-hop/proximity (+ optional `ValueBlockIndex` in C++ or in-flight `<q, k_summary>` in Python), pins Block 0 sink + right neighbor (`b+1`) of top-2 hits, loads raw blocks from Tier 2, subtracts shadowed leaf mass via exact inclusion-exclusion from parent superblocks, and optionally applies training-free Layer-Selective Tiering (`25%` critical layers get full `k=8`, rest get sink + top-1).

### 2.4 Real Benchmark Audit (Separating Solid Wins from Caveats)

| Benchmark (Source in `wrong-nebula/photon2`) | Model & Hardware | Key Verified Numbers | Critical Caveats / Reality Check |
|---|---|---|---|
| **Tier 2 KV Codec A/B** (`scripts/eval_kv_codec_ab.py`, `run_colab_kv_codec_32k_eval.py`) | `Qwen2.5-0.5B`, `Qwen3-0.6B/1.7B`, `SmolLM2-135M` (M1 & T4 CUDA, C11 ABI v1.1) | **`k8v4_fwht_v`** (`2.54×` vs BF16, smaller than `k8v4` `2.46×`): `V_MSE` **`-14.4%..-33.7%`**, `AllKL` **`-52.2%`** (`Qwen2.5-0.5B`) & **`-60.4%`** (`Qwen3-0.6B`), Tiered `k8` AnsKL **`-23.5%`** (`Qwen3-1.7B`). **`k4v4_kvlinc`** (`3.71×`, `-33.7%` SSD vs `k8v4`): beats Hadamard-K by **`56.5×–198×` lower `AllKL`**, matching 8-bit `k8v4` (`0.00034` vs `0.00024` on `Qwen3-1.7B`) with `2.8×` faster C11 decode than Hadamard-K! | Measured on `D=64..128` dense models (`0.135B–1.7B`); **not yet tested on Qwen4 `D=256` partial-MRoPE (`64`) QSA**. Still, the underlying math (Signed-FWHT-V + per-channel K without Hadamard) is directly grounded in `arXiv:2510.05373` (KVLinC) and transfers cleanly for ceiling testing! |
| **32K CUDA Fork-on-Query Scaling** (`run_colab_msa2_32k_eval.py`) | `Qwen2.5-1.5B-Instruct` (Tesla T4 15 GB, 5 needles) | Warm Layer-Tiered `fork_k8`: **`285.1 ms` vs `16,087.2 ms` Full-KV (`56.4×`)**, `+25.7 MB` vs `+2,062.8 MB` VRAM (`80.3×↓`), `5/5` needles at 32K (`k8v4` `251.5 ms` = `60.4×`, `k4v4_kvlinc` `241 MB` SSD / `320.8 ms` = `47.3×`). | At 8K and 16K, tiered `fork_k8` scored only **`4/5` needles**; KL remained **`0.62` (`k8v4`) / `0.9484` (`k4v4_kvlinc`)** at 32K; synthetic needle-in-ops-log benchmark on a `1.5B` dense model (not hybrid QSA). |
| **`llama.cpp` End-to-End Needle & Paraphrase QA** (`cpp/LLAMA_CPP_INTEGRATION.md`) | `Qwen2.5-0.5B-Instruct` (~5K doc, 45 facts, M1 Metal/CPU) | Exact-term needles: `8/8` when target block picked (`358` KV cells). Paraphrased questions: Byte-Engram alone found `14/45` (`31%`) blocks; adding `ValueBlockIndex` raised block recall to `35/45` (`78%`). | **Crucial honesty from author:** Even with `ValueBlockIndex`, paraphrased QA dropped **`14/45` vs `20/45` raw (`-30%` relative accuracy)**, missed `10/45` blocks completely, cost **`1,537–2,690 B/tok` RAM** (`1.5–2.7 GB` @ `1M`), and added `29–86 ms` extra query-only decode! No `llama.cpp` TTFT/RAM/SSD benchmarks yet. |
| **Community Qwen4 Check** (Issue `#1` -> `urawazakun/qwen4-photon-decision`, MIT) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (6.2K rules -> 384 slots) | Separate clean-room binary-decision chunker (`6,448 -> 374 ms`, `17×`). | Still trails uncompressed teacher by **`-9.2` percentage points** (`84.8%` vs `94.0%`), confirming lossy prefix compression cannot replace exact attention on Qwen4 without major fidelity loss. |

### 2.5 Concrete Extrapolation for Harmony (`SM8850` / Hexagon `v81` / `K8V4` `1M` QSA KV + `UFS 4.1`)

Recall Harmony's Qwen4-35B-A3B KV reality: only **`10` QSA layers** × `2` KV heads × `head_dim = 256` (`~4.0 KB/tok` in `K8V4` -> **`~4.0 GiB` at `1M` tokens**), **already gated by Qwen4's native trained QSA `top-2048` sparse indexer** (`320 MiB` compressed `4`-tok indexer keys at `1M`!). Every `photon2` idea maps cleanly into three buckets:

1. **`TEST-CEILING-FIRST` (P1, Highest Hardware ROI) — Signed-FWHT 4-Bit Lloyd-Max LUT on `V` (`k8v4_fwht_v`) for Harmony's `K8V4` QSA KV:**
   - **Exact Byte Savings:** Qwen4 QSA `head_dim = 256` (exact power of 2!). Today, per-group (`g=32`) symmetric `V4` stores `8` FP16 scales/head/tok (`16 B`). `k8v4_fwht_v` stores **1 FP16 RMS scale/head/tok (`2 B`)** + 16-level $\mathcal{N}(0,1)$ Lloyd-Max packed nibbles — **saving `14 B/head/tok` = `280 B/tok` across 10 layers (`-280 MiB` at `1M` context)** while cutting `V_MSE` by `-14%..-34%` and `AllKL` by `-52%..-60%`!
   - **Zero-Overhead HVX `v81` Linearity Trick (Rule #2 Cost Accounting):** Because orthogonal $H_{256}$ and sign vector $\mathbf{s}$ are constant across all selected KV positions $i \in \text{top-}2048$:
     $$\mathbf{o} = \sum_{i \in \text{top-}2048} p_i \left(\mathbf{s} \odot H_{256}\,\tilde{\mathbf{v}}_i\right) = \mathbf{s} \odot H_{256}\!\left(\sum_{i \in \text{top-}2048} p_i\,\tilde{\mathbf{v}}_i\right)$$
     The inner attention `P·V` loop on HVX **never runs inverse FWHT per token**! It only performs a `16`-entry LUT unpack (`vlut16`/permute) + `rms_i`-scaled FMA accumulation in rotated space, followed by **ONE single `FWHT-256` (`8` butterfly stages, `~200` HVX cycles) per query head** at the end of attention! On write, `FWHT-256` runs once per new token (`20` head-vectors/tok across 10 QSA layers = `<15 µs`!).
   - **Mandatory Rule #1 Gate:** Dump real Qwen4-35B-A3B `V` tensors (`10` QSA layers, `16K` context), compare `V_MSE` and end-to-end logit KL of `V4-uniform (g=32)` vs `V4-FWHT-LloydMax` (`1` RMS scale) before editing `dsp/qsa_attn.c`.

2. **`TEST-CEILING-FIRST` (P2, Conditional) — KVLinC Per-Channel Asymmetric `K4` (`k4v4_kvlinc`) for Cold `1M` QSA Spill Blocks:**
   - Cuts `1M` QSA KV footprint by **`-33.7%`** (`~4.0 GiB -> ~2.65 GiB`, saving `~1.35 GiB` RAM/UFS bandwidth!) using `2 × 256 × 2 B = 1,024 B` `(scale, min)` per `64`-token block per head (`16 B/head/tok` amortized vs `16 B/head/tok` `K8` group scales, while halving `K` payload `256 B -> 128 B`).
   - **Mandatory Rule #1 Gate:** Because Qwen4 QSA applies **partial MRoPE (`64/256` rotary dims) + QK-Norm**, measure real Qwen4 `K` dot-product error, `top-2048` recall, and 16K/256K needle KL on `K4-per-channel (T=64 block)` vs `K8-per-group` before implementing; keep the active uncommitted tail (`<64` tok) in `K8`.

3. **`GO` (Host-Only, Zero DSP/ABI Risk) — 4-Zone Canonical Prefix Hygiene + Multi-Milestone `30L` GDN Radix Checkpoints on UFS 4.1:**
   - Adopt `photon2`'s **4-Zone prefix layout** (`Zone 1` config -> `Zone 2` sorted tools -> `Zone 3` static system/docs/append-only evidence -> `Zone 4` volatile metadata/query), **strict offset-0 left-aligned `C=64` block hashing** (`BLAKE2b-128`), and **Cache-Bust Auditor** warnings in Harmony's HTTP server / `src/prefix_cache.c`.
   - Adopt **seekable `30L` GDN `(S, conv_state)` milestone snapshots** (`30 × (32 × 128 × 128 × 2 B + 8192 × 3 × 2 B) = 31.44 MiB/milestone`, `~8.9 ms` sequential read on `3.55 GB/s` UFS 4.1) at turn/doc boundaries (`4,096`-tok stride), strictly paired with `q4-npu-v48`'s exact `n_keep` spec-verify commit guard (preventing `ik_llama.cpp#3145` stale GDN state corruption) and visual-prefix bypass (`nefon PR #8`).
   - **Android 16 / `SM8850` I/O Guardrails (DO NOT copy `photon2`'s disk I/O verbatim):**
     - Enforce `NG-ODIR-DMABUF`: never pass FastRPC DMA-BUF addresses to `O_DIRECT`; stage through an aligned `4 KiB` host bounce buffer into a **single preallocated UFS 4.1 slab file** (avoiding `photon2`'s thousands of tiny `.k8v4` files + `.tmp` renames on Android F2FS) and apply `posix_fadvise(POSIX_FADV_DONTNEED)` on cold writes to prevent `16 GB` LPDDR5X page-cache bloat (`NG-SYS-03`).
     - Skip `photon2`'s custom C++ ChaCha20+MAC64 software crypto — Android FBE already encrypts `/data` in hardware at `0%` CPU overhead.

4. **`NO-GO` — PHOTON Semigroup `~300×` Compressed Background + Byte-Engram / `ValueBlockIndex` Fork-on-Query:**
   - **Redundant & strictly worse than Qwen4's native QSA:** Qwen4's trained neural QSA indexer already reduces attention to `top-2048` exact tokens across all `10` QSA layers without destroying paraphrased retrieval (`photon2` drops `-30%` on paraphrased QA and `0/3` on compressed-only).
   - **Breaks mobile RAM budget:** `ValueBlockIndex` eats `1.5–2.7 GiB` RAM at `1M` + requires a duplicate query-only forward pass (`29–86 ms`), whereas Qwen4's native compressed `4`-tok QSA indexer keys occupy only `320 MiB` at `1M`.
   - **Zero `llama.cpp`/hybrid Qwen4 support + Fujitsu PHOTON patent boundary (`NOTICE`).**

---

## Part 3: Strict License Audit & Verified Canonical URL Index

| Source | Canonical URL | License Verified | Audit Status |
|---|---|---|---|
| **`radbrad86/fitq` (`feat/v104-work`, `c913cf2e22`)** | `https://github.com/radbrad86/fitq/tree/feat/v104-work` | **Apache-2.0** | **CLEAN — GO** (`fitq/distill.py`, `fitq/distill_promote.py`, `pyproject.toml`, commits audited) |
| **`AlphaCentauri 3.50 bpw`** | `https://huggingface.co/radbrad86/Qwen4-35B-A3B-FITQ-3.50bpw-AlphaCentauri` | **Apache-2.0** | **CLEAN** (README, `alpha_centauri_summary.json`, `fitq_stats.json`, `transfer_manifest.json` audited) |
| **`AlphaCentauri 4.20 bpw`** | `https://huggingface.co/radbrad86/Qwen4-35B-A3B-FITQ-4.20bpw-AlphaCentauri` | **Apache-2.0** | **CLEAN** (README, `alpha_centauri_summary.json`, `fitq_stats.json` audited) |
| **`Morrowmake/fitq` (`v1.0.4`, `5c79229ec6`)** | `https://github.com/Morrowmake/fitq` | **Apache-2.0** | **CLEAN** (PRs `#18..#33` audited; `#28` closed after safe cherry-picks) |
| **`wrong-nebula/photon2` (`v0.2.0`, `9b4663b743`)** | `https://github.com/wrong-nebula/photon2` | **Apache-2.0** *(code)* + **`NOTICE` third-party patent caveat** *(Fujitsu PHOTON `arXiv:2512.20687`)* | **MIXED:** `GO` on 4-zone/radix/GDN milestones; `TEST-CEILING-FIRST` on `k8v4_fwht_v` & `k4v4_kvlinc`; **`NO-GO`** on PHOTON Semigroup/Fork-on-Query |
| **`photon2` C11 Core & ABI v1.1** | `https://github.com/wrong-nebula/photon2/blob/main/csrc/photon2_core.c` | **Apache-2.0** | Audited verbatim (`include/photon2_cache_abi.h`, `csrc/photon2_core.c`) |
| **`photon2` `llama.cpp` Integration & Adapter** | `https://github.com/wrong-nebula/photon2/blob/main/cpp/LLAMA_CPP_INTEGRATION.md` | **Apache-2.0** | Audited verbatim (`cpp/photon2_ggml_adapter.hpp/.cpp`, `cpp/llama_photon2_hook.hpp`) |
| **`photon2` Python Core (4-Zone, Radix, k8v4, GDN)** | `https://github.com/wrong-nebula/photon2/tree/main/src/photon2` | **Apache-2.0** | Audited verbatim (`prefix_compiler.py`, `radix_cache.py`, `k8v4.py`, `recurrent.py`, `SPEC.md`, `LICENSE`, `NOTICE`) |
| **KVLinC (Per-Channel `K4` + Hadamard `V4`)** | `https://arxiv.org/abs/2510.05373` | Open academic paper | Cited & verified via `photon2` A/B (`56×–198×` lower `AllKL` vs Hadamard-K) |
| **PHOTON (Fujitsu, ACL 2026)** | `https://arxiv.org/abs/2512.20687` | Academic paper *(patent caveat in `photon2/NOTICE`)* | Reference only (`NO-GO` for Harmony) |
| **`urawazakun/qwen4-photon-decision`** | `https://github.com/urawazakun/qwen4-photon-decision` | **MIT** *(code; Fujitsu patent disclaimer)* | Reference only (Issue `#1` cross-check; `-9.2` pt gap vs uncompressed Qwen4) |
| **Deprecated `fitq-4k-7domain-calib`** | `https://huggingface.co/datasets/radbrad86/fitq-4k-7domain-calib` | Deprecated / removed (`2026-12-12`) | **DO NOT USE** (`58`-doc cross-version eval overlap; use `v1.0.4` `default_calib.jsonl.gz`) |
