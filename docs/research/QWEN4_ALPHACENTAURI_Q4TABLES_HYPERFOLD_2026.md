# `AlphaCentauri` FITQ, `DevParker` Q4-Tables, `HyperFold`, & `Watch Your Norms` (`token α`) Deep Audit for Harmony (`SM8850`)

**Date:** `2026-12-13` (Live Primary-Source Verification across Hugging Face, GitHub, Gist, and arXiv)  
**Scope:** Primary-file audit (`README.md`, `alpha_centauri_summary.json`, `fitq_stats.json`, `sensitivity.json`, `benchmark.json`, `make_full_vocab_q4.py`, `quantization_config.json`, `HFP5`/`HFD2` binary headers, `w1_topk_hook.py`, `LICENSE`/`NOTICE`) + Rule #1/#2 `SM8850` extrapolation against live Harmony (`Qwen4-35B-A3B`, `arm21a/b`, `q4-npu-v45b`, `Q4E2` `21.14 GB` INT8 PLE, `V4_fitq_10g`).

---

## 1. Executive Verdict Matrix (`SM8850` — Real-Data Ceiling First)

| Artifact / Technique | Verified License | Primary-Source Reality (Busting Assumptions!) | Quantified `SM8850` Impact on `Qwen4-35B-A3B` | Verdict |
| :--- | :---: | :--- | :--- | :---: |
| **`AlphaCentauri` Post-Quant Continuous-Param KL Micro-Distillation** (`radbrad86` FITQ `4.20` & `3.50 bpw`) | **`Apache-2.0`** | **100% stock FITQ 1.0** (`0` format/width-map hacks!) + 1-epoch (`~42 min`, 1 GPU) symmetric KL + 4-depth residual micro-distillation over the **`226.35M` continuous params ALREADY in `.fitq`** (`32.93M` `s_row` FP16-STE + `193.43M` `exact` BF16/FP32). **Deprecated `4K` calib** (`0` KL gain at equal bpw + `58` leaked records) -> stick to stock `FITQ v1.0.4` `2K` `--pack-mode single-doc`! | **`+0 bytes`, `0%` runtime penalty on `arm17..arm21b`!** Cuts KL `-1.0%` (`-17.3%` flips) at `4.20 bpw`, **`-3.43%` (`7/7` domains, `-8.1%` flips)** at `3.50 bpw`, with **larger expected gain (`~-6%..-15%` KL)** at our mobile **`2.2–2.7 bpw` `V4_fitq_10g`** tier! | **`P0 GO`** *(Apply clean-room `s_row`+`exact` KL distill to `V4_fitq_10g` on Colab A100!)* |
| **`Watch Your Norms` (`token α`, Eq. 4) Test-Time `k ∈ {4, 6, 8, 12, 16}`** (`namastex888` Gist, `arXiv:2612.13386` EMNLP 2026) | **`Apache-2.0`** | Parameter-free Eq. 4 routed weight rescaling ($\alpha_{\text{tok}} = \sum_{S_r} p / \sum_{S_8} p$, never scaling shared expert) works in **BOTH directions** on `Qwen4-35B-A3B`: `k=4` recovers `+13.34 pp` (`50.95 -> 64.29%`, Tool JSON `+42.5 pp`, but Code still `-12.5 pp` vs `k=8`); **`k=16 high` jumps `+6.19 pp` (`68.57 -> 74.76%`, PT-BR `+17.5 pp`) in `-18%` fewer tokens!** | **ALREADY IMPLEMENTED IN HARMONY!** (`dsp/moe_fused.c:1423-1541` `Q4_MOE_CAL_TOKEN_ALPHA`, `Q4_MOE_MAX_TOP_K=16`, `--moe-top-k 1..16`, UFS guard in `src/fastrpc_bridge.c:2672`!). Note SM8850 bandwidth physics: `k=16` is `~1.5×` slower wall-clock (`1.85×` step × `0.82×` toks) -> pure `--max-quality` RAM-resident tier; **`k=6 + token_alpha`** (`75%` knee) is the prime speed/UFS-relief sweep! | **`P0 GO`** *(Zero code needed — live-benchmark `--moe-top-k {4,6,8,12,16}` on `V4_fitq_10g`!)* |
| **`DevParker/qwen4-35b-a3b-mtp-q4-tables-gguf`** *(standalone MTP vocab tables)* | **`Apache-2.0`** *(weights)* + **`MIT`** *(scripts)* | **NOT Layer-1 PLE Engram!** Requantizes ONLY the standalone `blk.40` MTP GGUF's `token_embd` + `output` (`[2048, 248320]`) from `Q8_0 -> Q4_0` (`-242 MiB` VRAM, `+5.0%..+12.4%` RTX 4090 tok/s, identical `56–61%` accept rate). Also proved truncated draft vocabs (`500..40,525`) crash accept rate to `28–45.6%`! | **Already superseded in Harmony:** Harmony shares target `embed_tokens`/`lm_head` (`0` duplicate RAM) AND beats `Q4_0` (`125 MB`) by `2×` via our **`60.6 MiB` 1-bit `shortlist_1bit` (`LmMode::Q1`)** across the full 248K vocab! | **`NO-GO` (Superseded)** *(Validates full-vocab `Q1` over truncated draft heads)* |
| **Separate Question: `Q4E3` (`4-bit` Page-4K Layer-1 PLE Engram, `10.57 GB`)** | Clean-room (`MIT`/`Apache-2.0` refs) | `62` rows × `64 B` (`FITQ t4` or `Lloyd-4`) + `62×2 B` norm-restored FP16 scales = exact `4,096 B` `O_DIRECT` page (`10.57 GB`, `-50%` vs `21.14 GB` `Q4E2` INT8). | **UFS 4.1 Physics Catch:** Does **NOT** make cold random 4K `O_DIRECT` misses `2×` faster (`16` misses = `16 × 4 KiB = 64 KiB` in both!). Real wins: **`-10.6 GB` phone flash**, **`2×` faster deploy**, **`1.87×` denser `64 MiB` host-RAM LRU (`907K` vs `486K` rows)**. | **`TEST-CEILING-FIRST` (`P2` Compact Tier — NOT `P0` speed win!)** |
| **`HyperFold` (`catonooka/...-HyperFold` = `PHOTON v3` + `dfly2_130m` `FlashHead-48K`)** | **`Apache-2.0`** *(adapters only; engine repo 404!)* | **NOT Hyper-Connection folding!** Repo holds ONLY `229 MiB` of binary sidecars (`HFP5` + `HFD2`) for a **closed/404 C++20/CUDA engine (`Dspine-senorita/hyperfold`)**: `PHOTON v3` (`112.5 MiB`, Post-L2 `C=8` `8×` prefill compressor) + `dfly2_qwen4_130m` (`116.1 MiB`, 3L Cross-QSA + 48K truncated head). | `PHOTON v3` pays **`KL = 0.11–0.17` (`tail_cos = 0.87–0.90`)** — `6–8×` worse than `AlphaCentauri`! `dfly2_130m` (`FlashHead-48K`) suffers BOTH QSA-only GDN blindness AND truncated-vocab acceptance loss, dominated by `OceanZ/DFlash2` + `Q1`. | **`NO-GO` / `WATCH-ONLY`** *(Engine closed/404; `KL 0.11–0.17` too lossy)* |

---

## 2. Primary-Source License Audit (100% Verified Dec 13, 2026)

| Source (HF Repo / GitHub / Gist / Paper) | Exact Verified License | Audit Notes |
| :--- | :--- | :--- |
| `radbrad86/Qwen4-35B-A3B-FITQ-4.20bpw-AlphaCentauri` & `3.50bpw-AlphaCentauri` | **`Apache-2.0`** | Matches `Qwen/Qwen4-35B-A3B` & `Morrowmake/fitq` (`Apache-2.0`). `radbrad86/fitq` verified `Apache-2.0`; `radbrad86/Strata` verified `MIT`. |
| `DevParker/qwen4-35b-a3b-mtp-q4-tables-gguf` | **`Apache-2.0`** *(GGUF)* + **`MIT`** *(tools)* | `LICENSE` (`Apache-2.0`), `LICENSE-tools` (`MIT`, `Copyright (c) 2021 Aedial`), and `NOTICE` verified directly. |
| `catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold` & `Heretic-Abliterated-EXL3-4.0bpw` | **`Apache-2.0`** *(HF repos)* / **Engine 404** | HF adapters & EXL3 weights carry `Apache-2.0`; however `github.com/Dspine-senorita/hyperfold` returns **HTTP 404** (source unavailable / unaudited). |
| `gist.github.com/namastex888/89d6b67857b793d7cd961258d286dedc` (`w1_topk_hook.py`) | **`Apache-2.0`** | Explicitly stated in Gist README; merged into `automagik-si/alexandria` PR `#49` (`Apache-2.0`). Underlying paper `arXiv:2612.13386` (EMNLP 2026) is public academic research. |

---

## 3. Deep Primary-Source Findings & Harmony `SM8850` Extrapolation

### 3.1 `AlphaCentauri` FITQ (`4.20 bpw` & `3.50 bpw`) — What Actually Works & What Was Retracted

#### A. Exact Recipe Breakdown (Verified from `alpha_centauri_summary.json`, `fitq_stats.json`, `sensitivity.json`, & READMEs)
- **Base Quantizer:** Unmodified stock **FITQ 1.0** (`Morrowmake/fitq` `v1.0.2` for `3.50 bpw`, `v1.0.3` `e9345aa` `--pack-mode single-doc --quality max --allow-lowbit` for `4.20 bpw`).
  - Uses standard `rotated_standin_2pt_fp32_submapinterp` (`probe_pair = t2p5_t5`, `rot_out = 128`, `A8` rotated activations, `lm_head` = `plain8` LDLQ proxy `2.078e-5`, `embed_tokens` & 128 PLE shards = `int8row`).
  - **Exact role pins (`exact` BF16/FP32, `617` tensors / `193.43M` params):** `150` tiny tensors (`+0.180 GB`), all `40` `shared_expert`s + `shared_expert_gate` (`protect_why: tiny`), all `40` MoE routers, all `10` QSA `k_proj`/`v_proj`/`indexer`, all `30` DeltaNet `A_log`/`dt_bias`/`conv1d`/`in_proj_{a,b}`, exit `hyper_connection_mixer`, and all RMSNorms.
  - **MoE & Dense Trellis Widths:** `4.20 bpw` uses `t4–t6` on routed experts + `t5–t6`/`plain8`/`exact` on GDN/QSA (`18.68 GiB` Full GPU / `17.86 GiB` LM); `3.50 bpw` uses `t3p5–t4` on routed experts + `t5–t6`/`plain8` on dense (`15.93 GiB` Full GPU / `15.10 GiB` LM).
- **The Secret Sauce — Post-Quant Continuous-Parameter Symmetric KL Micro-Distillation:**
  - Freezes **100% of quantized trellis bitstreams** (zero format changes, passes `fitq verify --check-payloads`, `+0 B`, `0%` inference overhead!).
  - Optimizes **ONLY the `226.35M` continuous parameters already resident inside `.fitq`**:
    1. **`32.93M` Walsh-Hadamard `s_row` spectral filters** (`V^T diag(r) V` with FP16-STE across `20,753` matrices: all `272` dense/HC projections, all `20,480` MoE expert matrices, frequency-gated `lm_head`). Top shifted tensors in `alpha_centauri_summary.json`: `L3–L27` `experts.gate_up` (`mean |Δs_row| = 0.00022` @ `4.20 bpw`, `0.00108` @ `3.50 bpw`).
    2. **`193.43M` `exact` BF16/FP32 parameters** (`617` tensors: shared experts, routers, QSA K/V/indexer, GDN dynamics, norms).
  - **Loss & Schedule:** 1.0-epoch streaming pass (`100 × 4K` balanced rows; `25` steps @ `3.50 bpw`, `5` surgical low-LR steps @ `4.20 bpw`; **`41.6 min`** on 1× RTX PRO 6000) minimizing **Symmetric Top-128+Tail KL** (`0.85 fwd + 0.15 rev` @ `3.50 bpw`; `0.65 fwd + 0.35 rev` @ `4.20 bpw`) + **4-depth Johnson-Lindenstrauss residual MSE alignment** (`L9, L19, L29, L39`), with EMA + reverse-KL symmetry checkpoint gating (preventing mode collapse!).

#### B. Verified 84-Document (`201,036` Tokens) Before-vs-After Numbers

| Checkpoint | Full / LM GiB | 84-Doc KL ↓ | Rev KL ↓ | Doc Median ↓ | Top-1 ↑ | Conf. Flips (≥90%) ↓ | ΔPPL | Code KL ↓ | Tool KL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4.20 bpw` Pre-Distill | `18.68 / 17.86` | `0.019611` | `0.019797` | `0.015957` | `95.60%` | `52` (`0.047%`) | `+0.119%` | `0.00926` | `0.01895` |
| **`AlphaCentauri 4.20 bpw`** | `18.68 / 17.86` | **`0.019416`** (`-1.0%`) | **`0.019542`** (`-1.3%`) | `0.015962` | **`95.61%`** | **`43`** (**`-17.3%`**) | **`+0.023%`** | **`0.00889`** (`-3.9%`) | **`0.01652`** (**`-12.8%`**) |
| `3.50 bpw` Pre-Distill | `15.93 / 15.10` | `0.032689` | `0.032723` | `0.023034` | — | `111` (`0.101%`) | — | `0.01276` | `0.02667` |
| **`AlphaCentauri 3.50 bpw`** | `15.93 / 15.10` | **`0.031568`** (**`-3.43%`**) | **`0.032197`** (`-1.6%`) | **`0.022048`** | **`94.50%`** | **`102`** (`-8.1%`) | `-0.508%` | **`0.01219`** (`-4.5%`) | **`0.02503`** (`-6.2%`) |
| `aktor-lab 4.00 bpw` (ref) | `17.83 / 17.01` | `0.022619` | `0.022821` | `0.016148` | `95.39%` | `63` (`0.057%`) | `+0.061%` | `0.00978` | `0.02037` |
| `EXLR8 3.25 bpw` (`A16`, ref) | `17.0 / 15.7` | `0.0323` | — | `0.025` | `94.6%` | `0.11%` | — | `0.016` | `0.031` |

#### C. Crucial Calibration Audit & Extrapolation to Harmony `V4_fitq_10g`
1. **DO NOT copy `4K` calibration (`fitq-4k-7domain-calib` is DEPRECATED!):** `radbrad86` disclosed two critical corrections on Dec 12: (a) Morrowmake's equal-`bpw` `4K vs 2K` A/B proved `4K` calibration gave **0 KL win** (earlier gain was confounded by `+0.30 bpw`), and (b) `58` records copied from `v1.0.1` calib overlapped `v1.0.2+` eval (`4/84` docs). Always use **stock `FITQ >= v1.0.4` `default_calib.jsonl.gz` at `2K` with `--pack-mode single-doc`**!
2. **Why `AlphaCentauri` Distillation Is `P0 GO` for Harmony `V4_fitq_10g` (`~2.2–2.7 bpw`, 4-code `t2/t2p5/t3/t4`):**
   - Look at the curvature: `4.20 bpw` was already at `1.63×` the BF16 measurement floor (`0.0119`), so distillation could only trim `-1.0%` KL (`-17.3%` flips). Dropping to `3.50 bpw` (`3.19×` noise floor) **tripled the relative KL drop to `-3.43%`** (`val_fwd -7.57%`!).
   - At Harmony's `V4_fitq_10g` mobile bitrate (`~2.2–2.7 bpw` -> `KL ~0.07–0.12`, `6–10×` above the BF16 floor!), fine-tuning our `s_row` spectral scales + `exact` shared experts/routers/GDN/QSA/norms with `0.85 fwd + 0.15 rev` symmetric KL + 4-depth residual MSE (`L9, L19, L29, L39`) on Colab A100 (`~45 min`, strictly disjoint from `v1.0.4` `default_eval`) targets **`-6% to -15%` KL recovery at `+0 B` and `0%` DSP runtime overhead** — 100% compatible with our frozen `arm17..arm21b` FITQ kernels!

---

### 3.2 `DevParker/qwen4-35b-a3b-mtp-q4-tables-gguf` vs. Harmony `Q4E3` (`4-bit` Layer-1 PLE Engram)

#### A. Primary-File Verification: What `DevParker` Actually Quantized
Direct inspection of `README.md`, `NOTICE`, `make_full_vocab_q4.py`, and `benchmark.json` proves **`DevParker` did NOT touch the `20.5B` Layer-1 PLE Engram table!**
- **Exact Modification:** Took Unsloth's standalone `blk.40` MTP draft GGUF (`mtp-Qwen4-35B-A3B-Q4_K.gguf`), kept `30/32` tensors byte-identical, and requantized ONLY **`token_embd.weight` (`[2048, 248320]`)** and **`output.weight` (`[2048, 248320]`)** from `Q8_0` to **`Q4_0`** — shrinking the standalone MTP file to **`1,020.3 MiB` (`-242 MiB` GPU VRAM saved)**.
- **Verified RTX 4090 Results (`benchmark.json`, `n_draft = 2`, greedy, 6 multilingual/code prompts × 2 launches):**
  - **Acceptance Rate Preserved (`< 1%` delta):**
    - `Base UD-IQ4_XS`: `Q4_0` portable **`55.30–56.13%`** (`167.7–175.8 tok/s`, **`+7.3%..+8.0%`**) vs `Q8_0` upstream **`55.89–57.33%`** (`155.3–163.8 tok/s`).
    - `Heretic SMX4_L`: `Q4_0` portable **`56.42–60.88%`** (`176.5–182.5 tok/s`, **`+5.0%..+12.4%`**) vs `Q8_0` upstream **`55.35–60.81%`** (`157.0–173.8 tok/s`).
  - **Critical Negative Result on Truncated Draft Vocabs (also inside `benchmark.json`!):** DevParker tested frequency-truncated vocab subsets (`mixed-500 / 1000 / 10000 / 40525`), and **acceptance COLLAPSED** from `60.8%` down to **`28.38% / 31.64% / 40.28% / 45.60%`**, slowing end-to-end throughput below full-vocab `Q4_0` (`132–149` vs `182.5 tok/s`)!
- **Verdict for Harmony MTP/DFlash2 (`NO-GO` — Already Superseded):** Harmony does **NOT** duplicate `embed_tokens`/`lm_head` for MTP or DFlash2, AND our **`60.6 MiB` 1-bit `shortlist_1bit` (`LmMode::Q1`)** in `arm21b` already cuts draft `lm_head` DDR traffic `2×` below `Q4_0` (`60.6 MiB` vs `125 MiB`) while preserving **100% full-248K vocabulary coverage**!

#### B. Direct Evaluation of `Q4E3` (`4-bit` Page-4K Layer-1 PLE Engram, `10.57 GB`) on `SM8850`
Checking whether `Q4E3` (`62` rows × `64 B` + `62 × 2 B` FP16 norm-restored scales + `4 B` pad = exact `4,096 B` `O_DIRECT` page = **`10.57 GB`**, `-50%` vs live `21.14 GB` `Q4E2` INT8) is a `P0 GO`:
- **Rule #2 UFS 4.1 Physics Reality (Why It Is NOT `2×` Faster on Cold UFS Misses!):**
  - On `SM8850` UFS 4.1 `4 KiB O_DIRECT`, a single `K = 1` decode token hashes to `16` random rows across `160,003,086` rows. Whether each row is `128 B` (`Q4E2`) or `64 B` (`Q4E3`), **16 cold random misses STILL read `16 × 4 KiB = 64 KiB` of physical flash I/O (`16` IOPS)**! Thus `Q4E3` gives **`1.0×` (NOT `2×`) cold UFS miss latency**!
  - Where `Q4E3` **DOES** deliver real `SM8850` wins:
    1. **`-10.57 GB` UFS storage (`21.14 -> 10.57 GB`, `-74.2%` vs `40.96 GB` BF16)** + **`2×` faster USB/Wi-Fi deploy** (huge for `128–256 GB` phones!).
    2. **`1.87×` denser host-RAM CLOCK/LRU row cache:** `64 MiB` host RAM holds **`907K` rows** (`Q4E3`) vs **`486K` rows** (`Q4E2`) — boosting multi-turn cache hit rate and indirectly reducing UFS misses!
  - **Codec & Real-Data Quality Ceiling** (cross-referenced from `ENGRAM_HW_QUANT_DEC13_2026.md`): **`Lloyd-4` + norm-restoration scaling** (`arXiv:2610.21810v3` cuts KL `-5.6%..-9.6%` at `+0 B`; `shelf` `lloyd4` matched BF16 PopQA **`119/300` vs `119/300`**, `0.00 pp`, beating `uniform4` by `-20%` L2) OR **`FITQ t4`** (`10.56 GB`, reusing `arm17..arm21` `Q3` HVX decoder!).
- **Verdict on `Q4E3`: `TEST-CEILING-FIRST` (`P2` Compact Storage Tier — NOT `P0` speed win!)** Gate `Q4E2` (`INT8`) vs `Q4E3` (`Lloyd-4` / `FITQ t4` w/ norm-restoration) on 200 PopQA + 100 SimpleQA + 84-doc KLD; ship as an optional compact storage format ONLY if PopQA drop `<= 1.0 pp` and KLD delta `<= +0.003`.

---

### 3.3 `HyperFold` (`catonooka/...-HyperFold` vs. `Heretic-Abliterated-EXL3-4.0bpw`) — Primary File & Binary Header Audit

#### A. What `HyperFold` Actually Is (ZERO Base Weights / ZERO Hyper-Connection Folding!)
Exact repository file inspection proves the two `catonooka` repos are **NOT** two variants of the base LLM weights:
- **`catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw`** (`Apache-2.0`, `30.0 GB` = `20.86 GB` 3-shard EXL3 `v1.6.9` `4.08 bpw` `mul1` `h6` + `10.56 GB` `K=4` n-gram table): standard EXL3 quantization of `catonooka/Qwen4-35B-A3B-Heretic-Abliterated` (18 attention-output projections abliterated via Heretic ARA, `0/30` hard refusals; n-gram table byte-identical to stock).
- **`catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold`** (`Apache-2.0`, ONLY `4` files = `.gitattributes`, `README.md`, and **two binary sidecar adapters totaling `228.6 MiB`**) for the C++20/CUDA serving engine **`Dspine-senorita/hyperfold`** (**HTTP 404 on GitHub — closed/unavailable source!**):
  1. **`photon_qwen4_adapter_v3.hfp` (`112.46 MiB`, magic `HFP5`):** Decoded binary header (`<4s9I6f`) confirms:
     `split_layer = 2` (Post-L2 — right **after** Layer-1 PLE n-gram injection!), `d = 2048`, `hc_streams = 4`, **`compress_C = 8` (`8×` prompt token compression!)**, `hc_rank = 256`, `512`, `1536`, `1152`, `30` GDN layers + `10` QSA layers, initial stream weights `[0.25, 0.25, 0.25, 0.25]`.
     - **Published RTX 3090 Numbers:** `2.5×` (`16K`, `8.7K tok/s`) to `4.2×` (`128K`, `14.0K tok/s`) prefill speedup, 6/6 128K passkey recall — **BUT at `tail_cos = 0.87–0.90` and `KL = 0.11–0.17`!**
  2. **`dfly2_qwen4_130m.hfd` (`116.14 MiB`, magic `HFD2`):** Decoded binary header (`<4s15I`) confirms:
     `d = 2048`, `3` layers, `16` Q / `2` KV heads, `head_dim = 256`, `ff = 3072`, **`vocab_subset = 49,152` (`FlashHead-48K Q4` truncated draft vocab!)**, paired QSA slots `[3, 6, 9]` (target QSA layers `[15, 27, 39]`).

#### B. Verdict for Harmony (`SM8850`): **`NO-GO` / `WATCH-ONLY`**
1. **Closed/404 Engine:** `Dspine-senorita/hyperfold` is unreachable on GitHub — we cannot audit or reuse proprietary `HFP5`/`HFD2` kernels.
2. **`PHOTON v3` Quality Loss (`KL = 0.11–0.17`, `tail_cos = 0.87–0.90`):** Completely violates Harmony's lossless/near-lossless bar (`6–8×` higher KL than `AlphaCentauri 4.20 bpw`, and `2×` worse than our entire `W4_max` model quantization!). Meanwhile Harmony's **exact** `arm21a` Deep-HMX prefill ALREADY hit `52.9 tok/s` (`5.17×` vs `arm20a`) with `0.000` compression KL. Keep the *concept* (post-Layer-2 post-PLE `C=4..8` latent prefill compression) on `WATCH-ONLY` for a future opt-in lossy "128K skim mode" if an open Apache-2.0 recipe achieves `KL < 0.03`.
3. **`dfly2_qwen4_130m.hfd` (`FlashHead-48K`):** Combines BOTH proven failure modes: QSA-only GDN blindness (`shisuiki`/`dymoo` `-0.95 AL` vs DFlash2) AND truncated 48K vocabulary (`DevParker` `mixed-40525` dropped accept `60.8% -> 45.6%`). Strictly dominated by `OceanZ/Qwen4-35B-A3B-DFlash2` + `60.6 MiB` `LmMode::Q1`!

---

### 3.4 `namastex888` Gist: `Watch Your Norms` (`token α`, Eq. 4, `arXiv:2612.13386`, EMNLP 2026)

#### A. Verified `Qwen4-35B-A3B-NVFP4` Live Multi-Domain Benchmarks (210-Item Locked Battery, `Apache-2.0`)
Eq. 4 (`w1_topk_hook.py`) rescales ONLY routed weights (`[:, :r]`, never shared expert) by $\alpha_{\text{tok}}(x) = \frac{\sum_{j \in S_r(x)} \mathrm{softmax}(z)_j}{\sum_{j \in S_8(x)} \mathrm{softmax}(z)_j}$, which algebraically simplifies inside Harmony's softmax router to **dividing top-`r` probabilities by the top-`k_train` (`8`) probability sum** (`best_p[k] / sum_{j < 8} best_p[j]`)!

| Setting (`k`, mode, `reasoning_effort`) | Overall ↑ | AIME25 | GSM8K | Polyglot Code | PT-BR | Tool JSON | Mean Tokens ↓ | Blackwell Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `k = 4` standard (`high`) | `50.95%` | `26.67%` | `96.67%` | `17.5%` | `52.5%` | `32.5%` | `1,369.1` | `1,085 s` |
| **`k = 4` + `token_alpha` (`high`)** | **`64.29%`** (`+13.34`) | **`43.33%`** | `95.0%` | `25.0%` | **`62.5%`** | **`75.0%`** (`+42.5`) | `1,250.0` (`+21.5%` vs `k=8`) | `1,014 s` |
| `k = 8` stock baseline (`high`) | `68.57%` | `43.33%` | `93.33%` | `37.5%` | `67.5%` | `82.5%` | `1,028.8` | `843 s` |
| **`k = 16` + `token_alpha` (`high`)** | **`74.76%`** (**`+6.19`**) | **`50.0%`** | `96.67%` | **`42.5%`** | **`85.0%`** (**`+17.5`**) | **`82.5%`** | **`846.6`** (**`-18%`**) | **`743 s`** (**`-12%`**) |
| `k = 16` standard (`xhigh`, 6144 cap) | `73.81%` | `66.67%` | `95.0%` | `45.0%` | `72.5%` | `77.5%` | `1,438.3` | `1,253 s` |
| **`k = 16` + `token_alpha` (`xhigh`)** | **`76.67%`** (**`+8.10`**) | `56.67%` | **`98.33%`** | **`55.0%`** (**`+17.5`**) | `80.0%` | `77.5%` | **`1,311.1`** (`-9%`) | `1,172 s` (`-6.5%`) |

#### B. Harmony Codebase Status & Rule #2 `SM8850` Cost Reality
- **ALREADY SHIPPED IN HARMONY!** Code audit confirmed exact Eq. 4 (`Q4_MOE_CAL_TOKEN_ALPHA`, `Q4_MOE_MAX_TOP_K = 16u`, exact `1e-8f` floor) is ALREADY wired in `include/q4_ipc.h:63-65`, `dsp/moe_fused.c:1423-1541`, `src/cli_main.c:724-740` (`--moe-top-k 1..16 --moe-norm-cal token-alpha`), and `src/fastrpc_bridge.c:2672` (`q4_moe_ufs_guard_allows` protecting UFS-streaming models from `k > 8` thrashing!).
- **Critical `SM8850` Bandwidth Reality vs. Blackwell:**
  - On Blackwell GPU, `k = 8 -> 16` adds only `+5.4%` (`B=1`) / `+0.8%` (`B=32`) step latency, so `-18%` fewer reasoning tokens makes `k = 16 + token_alpha` **net faster (`-12%` wall time)**!
  - On **`SM8850` (`B=1`, LPDDR5X bandwidth-bound)**, doubling active experts (`k = 8 -> 16`) scales MoE weight traffic by `~1.8–2.0×` (`~1.5×` net wall-clock slower even after `-18%` fewer tokens, and prohibitive when UFS-streaming!). Therefore on `SM8850`:
    1. **`--moe-top-k 16 --moe-norm-cal token-alpha`** = **`P0 GO` opt-in `--max-quality` / Deep-Think preset on RAM-resident `V4_fitq_10g`** (`+6.2 to +8.1 pp` accuracy, zero extra RAM!).
    2. **`--moe-top-k 6 --moe-norm-cal token-alpha`** (`75%` retained experts — the exact graceful-retention knee proven in `arXiv:2612.13386`!) = **`P0 GO` speed / cold-UFS preset to A/B first** (`-25%` MoE DDR/UFS traffic without `k=4`'s `-12.5 pp` Code drop and `+21.5%` token bloat!).
    3. **`--moe-top-k 4 --moe-norm-cal token-alpha`** = opt-in extreme battery/cold-UFS mode for non-coding chat/math (`AIME25 43.3%`, `GSM8K 95.0%`, `Tool JSON 75.0%`), **NOT** recommended for coding (`25.0%` vs `37.5%`).

---

## 4. Concrete Action Plan for Harmony (`SM8850`)

1. **`P0 GO` (`V4_fitq_10g` Colab A100 Pipeline):** Quantize `V4_fitq_10g` using **stock `FITQ >= v1.0.4` `default_calib.jsonl.gz` (`2K`, `--pack-mode single-doc`, zero leaked `4K` calib!)**, THEN run a clean-room **`AlphaCentauri`-style 1-epoch Post-Quant Symmetric KL Micro-Distillation** (`0.85 fwd + 0.15 rev` Top-128+Tail KL + 4-depth residual MSE `L9/19/29/39`) updating ONLY `s_row` (FP16-STE) + `exact` BF16/FP32 tensors (`+0 B`, `0%` DSP runtime overhead, expected **`-6%..-15%` KL drop** at `2.2–2.7 bpw`!).
2. **`P0 GO` (Zero-Code Live `SM8850` Sweep):** Benchmark Harmony's ALREADY-SHIPPED `--moe-top-k {4, 6, 8, 12, 16} --moe-norm-cal token-alpha` on RAM-resident `V4_fitq_10g` (speed + token-efficiency + coding/tool accuracy) to validate `k=6` (speed/UFS-relief) and `k=16` (`+6.2 pp` max-quality Deep-Think preset).
3. **`P2 TEST-CEILING-FIRST` (`Q4E3` Compact Storage Option):** Gate `10.57 GB` `Q4E3` (`62 × 64 B` `Lloyd-4` or `FITQ t4` + norm-restored FP16 scales = exact `4,096 B` page) against `21.14 GB` `Q4E2` (`INT8`) on PopQA + SimpleQA + 84-doc KLD strictly as a **`-10.6 GB` storage + `1.87×` LRU density** tier (never expecting `2×` cold UFS random miss speedup).
4. **Hard `NO-GO`:** Do **NOT** spend effort on `DevParker`'s `Q4_0` standalone MTP vocab GGUF (superseded by shared `lm_head` + `60.6 MiB` `LmMode::Q1`), `HyperFold` `PHOTON v3` (`KL 0.11–0.17`, closed/404 engine), `FlashHead-48K` truncated draft vocabs, or `4K` FITQ calibration.

---

## 5. Primary Source URLs (Audited Dec 13, 2026)

- **`AlphaCentauri` FITQ `4.20 bpw` (`Apache-2.0`):** `https://huggingface.co/radbrad86/Qwen4-35B-A3B-FITQ-4.20bpw-AlphaCentauri`
- **`AlphaCentauri` FITQ `3.50 bpw` (`Apache-2.0`):** `https://huggingface.co/radbrad86/Qwen4-35B-A3B-FITQ-3.50bpw-AlphaCentauri`
- **`radbrad86/fitq` (`Apache-2.0`) & `radbrad86/Strata` (`MIT`):** `https://github.com/radbrad86/fitq` · `https://github.com/radbrad86/Strata`
- **`DevParker/qwen4-35b-a3b-mtp-q4-tables-gguf` (`Apache-2.0` + `MIT` tools):** `https://huggingface.co/DevParker/qwen4-35b-a3b-mtp-q4-tables-gguf`
- **`catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold` (`Apache-2.0` adapters):** `https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold`
- **`catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw` (`Apache-2.0`):** `https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw`
- **`Watch Your Norms` SGLang Gist (`Apache-2.0`):** `https://gist.github.com/namastex888/89d6b67857b793d7cd961258d286dedc`
- **`Watch Your Norms` Paper (EMNLP 2026, Ebing & Glavaš):** `https://arxiv.org/abs/2612.13386`
