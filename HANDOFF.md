# HANDOFF.md — Project Checkpoint & Open Priorities

> **Last updated:** `2026-12-13`  
> **Canonical rules:** [`AGENTS.md`](AGENTS.md) · **Full roadmap:** [`ROADMAP.md`](ROADMAP.md) · **Wave-3 Spec:** [`docs/specs/ARM20_BEYOND_DDR_SPEC.md`](docs/specs/ARM20_BEYOND_DDR_SPEC.md) · **40-PR Audit:** [`docs/reviews/PR_DISPOSITION_MASTER_40.md`](docs/reviews/PR_DISPOSITION_MASTER_40.md) · **Workflow & review:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · **HF weights rules:** [`docs/HUGGINGFACE_POLICY.md`](docs/HUGGINGFACE_POLICY.md)  
> **Note:** This document summarizes verified project-wide baselines and the immediate handoff queue. Update it only when a project-wide milestone changes — track day-to-day task claims and discussion in GitHub Issues and PRs.

---

## 1. Current Verified Baselines (Live `SM8850`, Stock `2,112 MHz` DSP)

All live measurements below were recorded on an unrooted 16 GB Android 16 `SM8850` phone (`NX809J`, `8.00 MiB` VTCM, stock `2,112 MHz` HVX, `0` fallbacks). Full tables live in [`tests/BENCHMARK_REPORT.md`](tests/BENCHMARK_REPORT.md) §15–§16.

- **Active verified DSP skeleton (Wave 1 + Wave 2 unified — `24` PRs + Issue `#81`):** `arm19b_w2_full_v81.so` (`599,392 B`, `SHA-256: a280aea748f90874...`, `0 DT_NEEDED`, `0` inner spills, `banned_ieee = 0`, `--strict-qf32-phi` PASS, `q4_qsa_layer_forward` stack `8,320 B → 512 B`, `cpw = 128` L1D/HVX coherency fix unlocking `can_l2 = 1`).
  - **Parity (`V3_bal_11g`, `tok1 = 760`):** `arm19b --ref-c` vs `arm17 --ref-c`: **`cos = 0.9999991`, `mae = 0.003986`, `5/5` exact top-5**; `arm19b` fast `--verify-golden`: **`[OK]`, `rollback_exact = true`, `rollback_max_abs_diff = 0`**, matching `--ref-c` on both `top1 = 13` and `top2 = 1275`.
  - **Live `FITQ 1.0` silicon test (`L00`-replicated `FITQ32` harness):** `FITQ_EXIT = 0`, `dsp_prof = 3,112.2 ms` (**`1.21×` faster** than `arm17` `3,753 ms`, `0` scalar fallbacks).
  - **`V3_bal_11g` (`P = 512, D = 64`):**
    - MTP: **`8.82` read (`+37.8%` vs `arm17`) / `11.32` write (`+28.9%` vs `arm17`, `+6.5%` vs `arm19`) / `14.28` zero-miss (`6.76 tok/s/GHz`, `+32.2%` vs `arm17`)**, `AL = 2.21`, `hit = 89.8%`.
    - DFlash2 + `--draft-reach-min 0.1` + `LM = 1`: **`8.92` read / `9.94` write (`+87.5%` vs `arm17`) / `11.74` zm (`+94.7%` vs `arm17`)**, `AL = 2.909`, `77.78%` acc.
  - **Real C11 coding prompt w/ `engram_bf16.q4e` (`V3_bal_11g`, `7 GiB` budget, `48` tok, `Dozing`):**
    - `--spec off`: `7.2 r / 8.4 w (15.6 zm)`, `73.1%` hit (coherent C recursive factorial).
    - `--spec dflash2`: **`7.1 r / 10.7 w (19.6 zm)`**, `80%` acc, **`AL = 5.33`** at `59.3%` hit.
    - `--spec dflash2 --draft-reach-min 0.1`: **100% token-identical to `dflash2`**, **`20.3` zero-miss (`9.61 tok/s/GHz` — NEW ALL-TIME RECORD!)**, `80%` acc, `AL = 5.33`.
  - **E2E Multimodal (`V3_bal_11g + engram_bf16.q4e + shapes_384x256 --vision-preset 64`):** **3/3 PASS** (`red square, blue circle, green rectangle`) at **`9.5` r / `11.0` w / `18.3` zm (`8.66 tok/s/GHz`)**, `100%` MTP `AL = 2.50`.
- **Active verified host binary (`RUNPATH=[/vendor/lib64]`, exact `4 NEEDED`):** `q4-npu-v42` (`575,128 B`, `SHA-256: f6a79ef1c7e9322d...`, `382/382` unit tests PASS, `160` ARM64 `smmla`, `6` Host PRs `#12, #34, #36, #48, #70[cp], #80[cp]`, `--draft-temp-scale`, `--draft-reach-min`, `prefix_cache` `df_ring_tags`, Android 16 `dlopen` ADPF boost).
  - **27L `Q8_0` ViT cold-start (`golden_224.png`):** **`3,796.3 ms → 421.0 ms` (`9.02×` faster via ADPF + `i8mm` `smmla` + NEON attention)**, `V42_BIT_EXACT = TRUE`.
- **New Device & Benchmark Tooling (`tools/`):**
  - `tools/q4_fastrecv.c` + `tools/q4_fastpush.py`: multi-stream TCP pusher (auto-USB, immediate wireless fallback, `8 MiB` buffers, `1 MiB` batched `pwrite`), live-verified **`25.44 MB/s` (`4.17×` vs `6.1 MB/s` wireless `adb push`)** with SHA-256 verification.
  - `tools/q4_bench_norm.py` + `tools/test_q4_bench_norm.py`: daily-driver contention-aware benchmark normalizer (`mWakefulness`, Adreno `gpubusy`, `other_cpu_pct`, per-cluster GHz, `ΔT`, `MemAvailable` `lmkd` guard, `pgmajfault`, ABBA mode; `8/8` unit tests; tightened live ViT clock-drift variance `15.1% → 2.5%`).

---

## 2. Harmony Quant v4 (`FITQ v1.0.4` + `ENGRAM_PAGE4K_I8`) Status

- **Live 96 GB Blackwell RTX PRO 6000 (`FITQ v1.0.4`):**
  - Stages 1–3 (`auto_sensitivity` `2pt-fp32` across all `322` units) complete; calibrated `fitq.plan --target-gb 52.00` = **`1,568 t4` mats** (`~10.16 GiB` total `dma_buf`, 100% RAM-resident on 16 GB `SM8850`).
  - Built native `sm_120` `causal-conv1d 1.7.0` (`7.0×` faster capture: `391s → ~56s/layer`).
  - Actively running `Gate D` (`L00, L15, L24, L36`, 8-octile live-routing `RCO` vs `2pt-fp32`, `LookAtMyQuant v4` dense pins) before full 40L encode + `4,096`-token true-BF16 KLD eval + `.q4rm` splice.
- **Hardware-Specific Quantized Engram (`hw_quant/engram/`):**
  - `engram_page4k_ref.h` + `pack_engram_page4k_i8.py`: exact `4,096 B` `Q4E2` super-page (`31 × 128 B` `int8` + `31 × 2 B` FP16 scales = `21.141 GB`, `-48.4%` flash, `0%` `O_DIRECT` straddle, `1.91×` LRU = `486,296` rows in `64 MiB`).
  - Real-data ceiling on **100,000 real `Qwen4-35B-A3B` BF16 Engram rows**: **`mean_cos = 0.99997925` (`min_cos = 0.99993202`), `SQNR = 43.785 dB`**, `0` NaN/Inf/subnormals, `C11 == Python` (`max_abs = 0.0`).

---

## 3. Immediate Next Queue (Wave 3 — See `docs/specs/ARM20_BEYOND_DDR_SPEC.md`)

1. **Finish `V4_fitq_10g.q4rm` full 40L `FITQ v1.0.4` encode & live benchmark** (in progress on Blackwell GPU): promote Gate D winner (`RCO` vs `2pt-fp32`), encode all 40 layers + `4,096`-tok BF16 KLD, splice `.q4rm`, push via `q4_fastpush.py`, benchmark 100%-RAM residency (`0%` UFS expert misses) via `q4_bench_norm.py`.
2. **Wave-3 `arm20a` + `q4-npu-v43` (`docs/specs/ARM20_BEYOND_DDR_SPEC.md` Pillars 1–4):**
   - Zero-ABI-break additive edits to `include/q4_ipc.h` + `include/q4_format.h`.
   - `sglang#57122` Eq. 4 opt-in `--moe-top-k` / `token_alpha` (with UFS guard + prefix-cache namespacing).
   - `ik_llama.cpp#3128` 8T BF16 `256 B/blk` QSA indexer + 512-blk sort.
   - `llama.cpp#34506` 5-arg 0-spill fused `conv1d4_silu_l2norm` + Mode B VTCM.
   - `Q4E2` `ENGRAM_PAGE4K_I8` runtime reader (`486K` CLOCK LRU in `64 MiB` + `src/engram_neon.S`).
3. **Wave-3 `arm20b` (`docs/specs/ARM20_BEYOND_DDR_SPEC.md` Pillar 5 — `B1–B4`):** Lazy lock-checked `hmx-queue` + Mode A2 INT8 Deep-HMX prefill + Mode D 27L ViT (`< 100–150 ms`, `< 4 KiB` stack).

## 4. Explicitly Held (Do NOT Execute Without Maintainer Approval)
- **Hugging Face release (`MidhatN/Qwen4-35B-A3B-HexagonV81`):** Upload held until maintainer explicitly approves (follow [`docs/HUGGINGFACE_POLICY.md`](docs/HUGGINGFACE_POLICY.md)).
- **Overclocking / thermal-ceiling sweeps:** Only after stock-clock frequency-, temperature-, and contention-normalized baselines are locked.
