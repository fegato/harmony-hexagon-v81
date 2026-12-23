---
license: apache-2.0
language:
- en
- zh
- multilingual
base_model:
- Qwen/Qwen4-35B-A3B
- RadixArk/Qwen4-35B-A3B-Dflash2
tags:
- qwen4
- moe
- quantization
- hexagon
- snapdragon
- npu
- gptq
- hadamard
- dflash2
- mtp
---

# Qwen4-35B-A3B-HexagonV81 (`Q4-RM11-HVX`)

Open-format, LUT-free, Hessian-calibrated **Hexagon v81 (Snapdragon 8 Elite Gen 5 / SM8850)** quantizations of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (including the Dec 7 2026 `blk.40` MTP head and 1M native context support) plus [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) speculative block-diffusion drafter.

> **Note on Engram (`ngram_embedding`):** The 20.48B BF16 PLE/Engram n-gram table (40.96 GB) is kept exact in BF16 and streamed via 4 KiB `O_DIRECT` reads at 0 MB RAM from an external `.q4e` container (not duplicated here; pack directly from upstream `Qwen/Qwen4-35B-A3B`).

## Why `Q4-RM11-HVX` (`Q4_LAYOUT_HVX_TILE32`)?

- **Zero codebook `vgather` stalls:** Uniform mid-riser planar integer formats (`Q8_G64` = 8.25 bpw, `W6_G64` = 6.25 bpw, `W4_G64` = 4.25 bpw, `W3_G64` = 3.25 bpw, `W2_G64` = 2.25 bpw) packed in `32`-row × `128 B` HVX-aligned tiles (`group_size = 64`), compatible with both Hexagon v81 HVX/HMX and ARM64 Oryon NEON `vdotq_s32` in-place.
- **Uniform FP16 scale exponent bias (`scale_exp_bias = +7`, 128×):** Enables a single 0-ULP binary16 magic-bias unpack mask across mixed-precision `(gate_up, down)` expert pairs, eliminates FP16 scale subnormal flush-to-zero loss (0 NaN/Inf/overflow, verified by embedded `q4_scale_audit_t`), and keeps every routed expert ≤ `2,144 KiB` (fits inside a double-buffered `2,176 KiB` slot in Hexagon v81's 8 MiB VTCM).
- **Per-expert mixed precision:** Unlike GGUF's layer-uniform expert qtypes, `.q4rm` assigns independent `(gate_up, down)` bit-widths per routed expert via convex knapsack optimization using 121.9M real expert activations (`unsloth` imatrix) + `ISTA-DASLab` RCO sensitivity priors.
- **Block-wise FWHT-64 + Full-Gram Cholesky GPTQ + Correlated Global-H Scale Refit:** Calibrated on `gostar77/qwen4-35b-a3b-hessians` (2.44M self-generated BF16 tokens with BF16 Engram active), including per-expert `512×512` `ffn_down_exps` Grams with 3-tier rare-expert ridge shrinkage. Exact simultaneous `(U^T H U) s = U^T H w` scale refit (per-row non-regression guarded) replaces naive per-group scale refitting (which regressed −0.31 to −4.93 dB on real Grams).
- **Native 1M context (`1,048,576` tokens):** Embedded `20 KiB` calibrated `K8V4` value-cache channel centers (`kv_v_center.f32`, `[10, 512]` F32 across all 10 QSA layers).
- **Exact normalization baked in:** Gemma RMSNorm `(1 + w)` folded (excluding direct-gamma `linear_attn.norm.weight`), `ssm_a = -exp(A_log)`, GDN V-heads normalized to GGUF tiled order `[2, 16, 128]` (alongside the `ssm_out` Gram, verified `r = 0.99835` grouped in upstream HF), and `token_embd.weight` preserved in exact BF16 (4 KiB/row `O_DIRECT`).

## True BF16 Evaluation (`eval_report.json`)

Evaluated lockstep in FP32 against exact `Qwen/Qwen4-35B-A3B` BF16 (with **exact BF16 Engram** active at layer 1) over **4,096 held-out tokens** (16 × 256 across code: 2, general: 2, math: 2, multilingual: 2, wikitext2: 8). Quality stop gates: `mean KLD <= 0.12`, `sure-word flip (p>=0.90) <= 2.0%`, `0` repetition loops.

| Profile | File Size | Dense / `lm_head` | Expert Scheme | BF16 PPL | Quant PPL (Δln) | Mean KLD | Med / p99 KLD | Top-1 Agree | Top-5 | Sure Flip | Exact 32-tok | Gate |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`W4_max`** | 21.14 GB (19.69 GiB) | All `Q8_G64` / `Q8_G64` | All `W4_G64` (0 `W2`/0 `W3`) + top 128 `down` `Q8` | 7.9848 | 8.1490 (`+2.04%`) | **0.06774** | 0.01894 / 0.8006 | 90.48% | 99.41% | 0.35% (5/1437) | 9.4% (1st=10.6) | **PASS** |
| **`A_iq`** | 16.61 GB (15.47 GiB) | `W4`/`W6`/`Q8` (late `ssm_out=W6`) / `W6_G64` | 0 `W2`; `W3_G64` base + hot/outlier `W4`/`W6` | 7.9848 | 8.5254 (`+6.55%`) | **0.15994** | 0.05002 / 1.8879 | 85.42% | 98.49% | 1.32% (19/1437) | 7.0% (1st=7.2) | **FAIL** *(KLD>0.12)* |
| **`B_safe`** | 13.66 GB (12.72 GiB) | `W4`/`W6`/`Q8` / `W6_G64` | 2.60 bpw knapsack (`W2`/`W3`/`W4`/`W6`) | 7.9848 | 8.8597 (`+10.40%`) | **0.29768** | 0.09697 / 3.4772 | 79.91% | 97.05% | 1.60% (23/1437) | 5.5% (1st=5.3) | **FAIL** *(KLD>0.12)* |

*Repetition-loop note:* Raw teacher-forced argmax 8-gram scan reports `repetition_loops = 1` on all three profiles, **identical to exact BF16 itself** (`bf16_ref_repetition_loops = 1`, a repeated 8-token code line appearing 4× in held-out `seq[8]`) — i.e., **0 quantization-induced repetition loops** across all profiles.

- **Optional `W4_max` + `sidecar_lm_head_w6.q4sc` splice (−127 MB active `lm_head`):** Mean KLD = `0.06834` (`ΔKLD = +0.000599` vs `Q8_G64` head), Top-1 agree = `90.23%`, Sure-flip = `0.35%`.

### Per-Domain Mean KLD & Top-1 Agreement

| Domain | `W4_max` KLD (Top-1) | `A_iq` KLD (Top-1) | `B_safe` KLD (Top-1) |
|---|---:|---:|---:|
| `code` | `0.01902` (96.68%) | `0.04364` (94.92%) | `0.06916` (93.16%) |
| `general` | `0.06089` (89.45%) | `0.12649` (83.01%) | `0.25544` (75.78%) |
| `math` | `0.02777` (95.70%) | `0.05769` (93.55%) | `0.13997` (88.28%) |
| `multilingual` | `0.11214` (88.28%) | `0.24185` (82.42%) | `0.46065` (75.39%) |
| `wikitext2` | `0.08053` (88.43%) | `0.20245` (82.37%) | `0.36406` (76.66%) |

### Isolated `lm_head` Ablation (on exact BF16 final hidden states)

| Format | Mean KLD | Top-1 Agree | Sure Flip |
|---|---:|---:|---:|
| `Q8_G64` | `0.000034` | 99.73% | 0.000% |
| `W6_G64` | `0.000532` | 98.75% | 0.000% |
| `W4_G64` | `0.008449` | 94.36% | 0.000% |

### 1-Bit FWHT-64 `lm_head` Shortlist Recall (real BF16 final hidden states)

| Shortlist `K` | Vocab % | Recall@1 | Recall@16 |
|---:|---:|---:|---:|
| `256` | 0.103% | 91.80% | 75.70% |
| `512` | 0.206% | 95.12% | 82.67% |
| `1024` | 0.412% | 96.48% | 88.16% |
| `2048` | 0.825% | 98.05% | 92.54% |
| `4096` | 1.649% | 98.44% | 95.36% |

### DFlash2 Speculative Drafter Real-Tap Parity (`dflash2_hvx_w4q8.q4d`, 275.7 MB vs 790.3 MB BF16)

Evaluated on `14` real held-out WikiText-2 anchor blocks (`ndraft = 7`, max `AL = 8`) using exact block-input taps at layers `[20, 24, 28, 32, 36]`. BF16 DFlash2 reference: mean `AL(GT) = 1.714`, mean `AL(BF16-greedy) = 2.000`.

| Configuration | Logit Cosine | Mean KLD | Unigram Top-1 | Selector Match | Mean AL vs GT (% BF16) | Mean AL vs Greedy (% BF16) |
|---|---:|---:|---:|---:|---:|---:|
| `q4df_on_bf16_q8` | 0.98975 | 0.0417 | 84.7% | 71.4% | 1.714 (100.0%) | 2.000 (100.0%) |
| `q4df_on_W4_max_q8` | 0.98527 | 0.0711 | 76.5% | 66.3% | 1.786 (104.2%) | 2.000 (100.0%) |
| `q4df_on_A_iq_w6` | 0.97608 | 0.1521 | 71.4% | 55.1% | 1.786 (104.2%) | 2.000 (100.0%) |
| `q4df_on_B_safe_w6` | 0.96103 | 0.2867 | 63.3% | 50.0% | 1.714 (100.0%) | 2.000 (100.0%) |
| `q4df_on_W4_max_w6` | 0.98515 | 0.0719 | 75.5% | 66.3% | 1.786 (104.2%) | 2.000 (100.0%) |

## Published Qwen4-35B-A3B Low-Bit Context

*Note: External published figures below were reported by their respective authors on their own evaluation corpora and are listed for directional context only (not same-corpus comparisons).*

| Checkpoint / Backend | Trunk Size | Reported Mean KLD | Notes |
|---|---:|---:|---|
| FastFlowLM AMD XDNA2 (`Q8` dense + `Q4_K` exp) | 21.6 GB | 0.033 | vs 0.078 with `Q4_K` dense |
| GGUF `Q4_K_M` (author-reported) | 23.66 GB | 0.052 | Standard GGUF codebook |
| GGUF `IQ4_XS` (author-reported) | 20.52 GB | 0.065 | Non-linear lookup |
| GGUF `IQ2_S` (author-reported) | 14.02 GB | 0.171 | Heavy codebook `vgather` |
| `omko-ai/Qwen4-35B-A3B-QNN` (proprietary OOML v1.0) | 12.2 GB | 0.189 | 10.5 GB peak RAM |

## Files & SHA-256 Checksums

| File | Size (bytes) | Size | SHA-256 |
|---|---:|---:|---|
| `dflash2_hvx_w4q8.q4d` | `275,714,048` | 0.28 GB (0.26 GiB) | `426ebd610288608533b07dbcfa9aa88aae88de690a2c749ae255742bb4343e47` |
| `dflash2_hvx_w4q8.q4d.json` | `46,096` | 45.0 KiB | `46e662f4d2cad57376fefec67b9249f4cd7f380b414bb7af52409f4e403b24e7` |
| `eval_report.json` | `30,872` | 30.1 KiB | `510097ba2a6a1fefb57c5b77cf827597dedd063523e5c040400f6addcc21e94a` |
| `expert_freq_40x256.q4p` | `123,136` | 120.2 KiB | `80dc8e1d7aab400a3baff0fe03dbc51186e05a4a51f742b17dac24a3361b5e2d` |
| `kv_v_center.f32` | `20,480` | 20.0 KiB | `771b3508450fa81d074925a023cc25b62dece3d87bbd241c584d5e3ba624b7b6` |
| `qwen4_rm11_A_iq.q4rm` | `16,613,146,624` | 16.61 GB (15.47 GiB) | `507a7fd9173e291e333b8d4cc8605cb2003f6d80e8450bad48c6855379b6287b` |
| `qwen4_rm11_B_safe.q4rm` | `13,661,798,400` | 13.66 GB (12.72 GiB) | `5cf64c5f71feca0bf5ef127d714f044e774ecbd230cffc4df948969049a4444d` |
| `qwen4_rm11_W4_max.q4rm` | `21,142,601,728` | 21.14 GB (19.69 GiB) | `aee4c8dfd8d094093952ce61a8b28889637dfa53f8636c78c7b1bc772a62defd` |
| `sidecar_hc_w4.q4sc` | `180,486,144` | 0.18 GB (0.17 GiB) | `3e83b14bf1828fb71d4250a0d3d6320de2dfd2fe99c7053cfafca5d2a0b829cd` |
| `sidecar_hc_w4.q4sc.json` | `96,661` | 94.4 KiB | `5fccf6e89928ca1343bcfeae345275e8ba586c1a0c8d21909586f49578073344` |
| `sidecar_lm_head_w4.q4sc` | `270,172,160` | 0.27 GB (0.25 GiB) | `27dae43d0627f73f3525a62042c7a7153e616716260bfbb4ccb0cfff6916fce9` |
| `sidecar_lm_head_w4.q4sc.json` | `544` | 0.5 KiB | `ec15b18e67354ff79e3db0c381afa6d485def99f2c1f9100ad8bd29b920de7cc` |
| `sidecar_lm_head_w6.q4sc` | `397,312,000` | 0.40 GB (0.37 GiB) | `c6abb8a128934acf299a49874aab006d3eb28383f5d5bea43cd8963fc6d2bb90` |
| `sidecar_lm_head_w6.q4sc.json` | `547` | 0.5 KiB | `ae2e3a388944ac2d7d4cf045b926f0778cbba1e7c50b7608c571e361e0526771` |

## Negative Results Documented

- **Per-group post-GPTQ scale refitting (`diag` / `blk64`):** Regressed `−0.31` to `−4.93 dB` H-SQNR on real `gostar77` Grams by breaking cross-group GPTQ error compensation. Replaced with exact simultaneous correlated solve `(U^T H U) s = U^T H w` (12/12 wins, `+0.06` to `+0.27 dB`, per-row non-regression guarded).
- **4-bit LPBQ double-quant scales on `ssm_out`:** Post-FWHT-64 per-row scale dynamic range `s_max/s_min` has median `4.37` (`p95 = 10.64`) across GDN heads, making naive 4-bit LPBQ unsafe on `ssm_out`; FP16 biased scales (`bias = +7`) are kept directly.

## License & Attribution

Released under **Apache-2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full upstream attribution.
