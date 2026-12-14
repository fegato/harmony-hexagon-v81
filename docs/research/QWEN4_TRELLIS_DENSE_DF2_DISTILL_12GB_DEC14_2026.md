<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Quantization & Model Upgrades Audit: `4 bpw` Zero-LUT Trellis Dense, Full-Corpus `DFlash2` Co-Distillation, & `12 GB` Smartphone Edition (`Qwen4-35B-A3B`)

> **Date:** December 14, 2026  
> **Target Silicon:** Snapdragon 8 Elite Gen 5 (`SM8850` Hexagon `v81` `8×128B` HVX @ `2.112 GHz`, Deep-HMX `64C` `27.41 TFLOPS` FP16 / `~54.8 TOPS` INT8, `8 MiB` VTCM, `75.36 GB/s` solo `uDMA`, `16 GB` / `12 GB` RAM, UFS 4.1) & Snapdragon 8 Elite (`SM8750` Hexagon `v79`, `12 GB` RAM: Galaxy S25 Ultra, Honor Magic7 Pro, Z Fold 8).  
> **Scope:** Strictly read-only research & real-data architectural audit (**0 code edits, 0 ADB calls, `HYGIENE_LEAKS=0`**). All claims are anchored in Harmony's verified `V4_fitq_10g_ac` telemetry (`hw_quant/v4/ac_4code/`, `hw_quant/v5/`), live DSP assembly (`dsp/q4_matmul.c`, `dsp/asm/hvx_dequant_iq.S`, `dsp/asm/hvx_fitq_v81.S`), and Dec 2026 primary-source literature (`Apache-2.0` / `MIT` strictly audited).  
> **Engineering Guardrails Applied:** Real-Data Ceiling First (Rule #1 — including Shannon rate-distortion limits and `>= 2.0 bpw` expert physics), Full-System Cost Accounting (Rule #2 — HMX prefill drains, HVX unpack cycles, `Swift-Qwen4` overlay compatibility, `4 KiB O_DIRECT` straddling, Android 16 `lmkd` budgets).

---

## 1. Executive Summary & Hard Track Verdicts

Auditing all three tracks directly against Harmony's actual `V4_fitq_10g_ac` checkpoint manifests, Hexagon `v81` assembly loops, and Shannon / Zipf physical limits surfaced **three major real-data discoveries** that invert naive assumptions:

| Track | Sub-Option / Proposal | Verdict | Exact SM8850 / SM8750 Quantitative Proof |
|---|---|---|---|
| **Track 1**<br>*(4 bpw Trellis Dense vs `75× W6_G64`)* | **1A. Native `FITQ-t4` (`Q3`, `4.0 bpw`) on `74` `W6_G64` (+ `36` `Q8_G64 <- packed`) Dense Matrices — *ONLY paired with Full-`K` Chained `U8×S8` Deep-HMX (`BS-S3`)*** | **`P1 CONDITIONAL GO` (Gate on `BS-S3` Sim First)** | **Bombshell from `ac_dense_all.q4sc.json`:** ALL `74` `W6_G64` (`687.50 MiB`) AND `36` `Q8_G64` (`330.00 MiB`) dense matrices were **ALREADY `FITQ`-packed (`t4`/`t5`) inside `fitq_model_ac`!** Exporting them to `W6_G64`/`Q8_G64` *inflated* RAM by **`+246.6 to +376.4 MiB`** and added double-quantization error. Restoring native `FITQ-t4`/`t5` saves **`-246.6 MiB` (`74` mats) to `-376.4 MiB` (`110` mats)** Tier-1 RAM, cuts decode DDR **`-3.7 to -5.6 ms/step` (`+4–6%`)**, AND cuts HMX prefill drains **`33.7×` (`18.02M -> 535K` drains)** via single per-row scale `s_row` (only `+23.5 ms` unpack vs `-147.7 ms` DDR on `P=512+2000`). **Critical Guard:** NEVER deploy on HVX-only prefill (would regress `gdn_proj` `3×–5×`!), and re-export `Swift-Qwen4`'s 130-tensor overlay into `FITQ-t4` (`1,038 -> ~640 MiB`). |
| **Track 1** | **1B. `lm_head` (`#75`, `378.91 MiB` `W6_G64`, `source=plain8`) → `4 bpw` (`FITQ-t4`)** | **`NO-GO` for `t4` (`WATCH` for `FITQ-t5` `303.6 MiB`)** | Unlike the `110` `packed` dense mats, `lm_head` came from `plain8` (`8`-bit). Shannon's rate-distortion ceiling caps `4.0 bpw` weight SQNR at **`24.08 dB`** (`~21.6–22.6 dB` real vs `32.67 dB` `W6_G64`). Violates `NG-QUANT-03` unless a dedicated vocab-tail KLD gate passes; keep `W6_G64` (or gate `t5` saving `-75.3 MiB`). |
| **Track 1** | **1C. `TQT` (`tqt-c2-v1`, `4.125 bpw`) / `TQT-ih2/ih4` / `fast1x_v1`** | **`NO-GO` on Hexagon `v81`/`v79`** | `TQT` `L=18` 3-mul chain costs `14` HVX MPY ops/128w (`315.7 ms` 8T unpack = `2.4×` slower than `W6_G64`), outputs `FP16` (`27.4 TFLOPS` vs `54.8 TOPS` INT8 Deep-HMX!), and forces pre-rotating GDN `in_proj_a/b` (`+0.53 KL` cliff if mismatched). `TQT-ih2`/`ih4` and `fast1x_v1` do not exist in upstream `tqllm` / `fitq` trees; Harmony's verified `FITQ-t4` (`Q3`, `0` XOR, `s8 ∈ [0..57]`) strictly dominates `TQT` on Hexagon. |
| **Track 2**<br>*(`DFlash2` Full-Corpus Co-Distillation)* | **2A. Full-Corpus Online On-Policy Co-Distillation (`V4_fitq_10g_ac` Base `60%` + `Swift-Qwen4` `40%`, `8.4M–16.8M` tok, `dpace` + `AdaFlash` Clipped Rev-KL + `Draft-OPD` Error Replay + Decoupled `WiSE-FT`)** | **`P1 GO` (Single ~40–78 min A100 80 GB Run)** | Diagnosed all **5 root causes** of the 12-row pilot's `+0.02` AL / `loss 1.59->4.46` blowup (`192` blocks total, `bs=1` noisy backbone updates causing `best λ_bb=0.0`, static off-policy text, no clipped reverse-KL, naive `32K` vocab failing at `87.3%` coverage `-9.9%` AL). Online co-resident A100 80 GB (`~28–32 GiB` VRAM, `0 GiB` tap disk) trains `1` unified drafter serving **both Base & `Swift-Qwen4`** (which share 100% of experts/`lm_head`/PLE) for **`+0.12 to +0.28` `AL(K=4)`** (`+4%–9%` live decode tok/s), keeping full `248K` or `131K+276` dynamic vocab band (`>99.5%` coverage) with `W4_G64` (`263 MiB`) or `W3_G64 GPTQ` (`231 MiB`, `AL(K=8)=2.672 > BF16 2.651`!). |
| **Track 3**<br>*(`12 GB` Smartphone Compact Edition)* | **3A. Forced `7.5–8.0 GB` 100%-RAM Trunk (`S25U 12G` / `Fold8` / `Magic7 Pro 12G`)** | **HARD `NO-GO`** | **Irreducible Physics Proof:** `32.212B` routed expert params × `2.00 bpw` = **`7,755 MiB` (`7.57 GiB` / `8.13 GB`)** ALONE! Even with `ALL-t4` dense (`933 MiB`) + `t4` `lm_head` (`243 MiB`) + `260 MiB` runtime, the **hard `>= 2.0 bpw` 100%-RAM floor is `9.0 GiB` (`9.64 GB`)**. Forcing `7.5–8.0 GB` leaves only `5.7–6.2 GiB` for experts = **`1.49–1.61 bpw` average** (sub-2-bit cliff → `KL = 0.40–0.80+`, catastrophic reasoning collapse!). |
| **Track 3** | **3B. Separate `t2`-Only `10 GB` Degraded Quant** | **`NO-GO`** | Still cannot fit 100% in `12 GB` phone's safe `7.4 GiB` `lmkd` envelope (`~29%` experts still spill to UFS); buys only `+1.0–1.5%` hit rate (`~2.5 ms/step`) while degrading KL `+27–36%` (`0.110 -> ~0.14–0.15`) and doubling checkpoint maintenance. |
| **Track 3** | **3C. Unified Flagship `AlphaCentauri` Trunk + Track-1 `FITQ-t4` Dense + `12 GB` Packaging (`Q4E3` `10.57 GB` Engram + `2,048 B` `FP8/Q8` `embed_tokens` + `8K` `4KVP` KV + `8.44 MiB` Oracle + `BS-B2` Clustering)** | **`P0 GO`** | **One flagship `0.110`-KL trunk (`~10.9 GB` `.q4rm` + `10.57 GB` `Q4E3` = `21.5 GB` flash)!** Fits `67.8%` of experts (`5.53 GiB`) inside `7.40 GiB` RAM → **`92.0%` global / `96.3%` conversational LRU hit rate** (+ `38.9%` cold-miss recall from `8.44 MiB` Oracle!) → **`25–30 tok/s` (`SM8850 12G`) / `14–18 tok/s` (`SM8750 v79 12G`, `1.5×` faster than `afsozer/hexagon-qwen4` `9.5–11.6 tok/s`)** with **0 quality compromise!** |

---

## 2. Track 1 — `4 bpw` Zero-LUT Trellis Dense (`FITQ-t4` vs `TQT`) Against Harmony's `75× W6_G64` (`1,066.41 MiB`)

### 2.1 Exact Real-Data Inventory & The `source_fitq_kind = "packed"` Bombshell

Inspecting [`hw_quant/v4/ac_4code/sidecars_ac/ac_export_report.json`](../../hw_quant/v4/ac_4code/sidecars_ac/ac_export_report.json) and all `899` entries of [`ac_dense_all.q4sc.json`](../../hw_quant/v4/ac_4code/sidecars_ac/ac_dense_all.q4sc.json) plus [`lm_head_w6_g64.q4sc.json`](../../hw_quant/v4/ac_4code/sidecars_ac/lm_head_w6_g64.q4sc.json) reveals the exact composition of Harmony's `75× W6_G64` (`1,066.41 MiB`) — **and exposes a massive hidden inefficiency in the current `V4_fitq_10g_ac` export pipeline**:

| Tensor Group (`V4_fitq_10g_ac` `v4-hybrid`) | Count & Layers | Shape | **Upstream `fitq_model_ac` Source Kind** | Current Harmony Format & Size | Native `FITQ-t4` (`4.0b`) | Native `FITQ-t5` (`5.0b`) | Net Tier-1 RAM Saved (`t4` / `t5`) |
|---|---|---|---:|---:|---:|---:|---:|
| `linear_attn.in_proj_qkv` | `27` (`L2,4..37`) | `[8192, 2048]` | **`packed` (`t4`!)** | `W6_G64`: `337.50 MiB` | `216.46 MiB` | `270.46 MiB` | **`-121.04 MiB`** (`-35.9%`) |
| `linear_attn.in_proj_z` | `27` (`L2,4..37`) | `[4096, 2048]` | **`packed` (`t4`!)** | `W6_G64`: `168.75 MiB` | `108.23 MiB` | `135.23 MiB` | **`-60.52 MiB`** (`-35.9%`) |
| `linear_attn.out_proj` | `11` (`L2,4..20`) | `[2048, 4096]` | **`packed` (`t4`/`t5`!)** | `W6_G64`: `68.75 MiB` | `44.05 MiB` | `55.05 MiB` | **`-24.70 MiB`** (`-35.9%`) |
| `self_attn.q_proj` | `9` (`L3,7..35`) | `[8192, 2048]` | **`packed` (`t4`!)** | `W6_G64`: `112.50 MiB` | `72.15 MiB` | `90.15 MiB` | **`-40.35 MiB`** (`-35.9%`) |
| **Subtotal — `74` Dense `W6_G64` Mats** | **`74`** | `922.75M` params | **`100%` ALREADY `packed`!** | **`687.50 MiB`** | **`440.90 MiB`** | `550.90 MiB` | **`-246.60 MiB`** (`-35.87%`) |
| `lm_head.weight` (`tid=2`, `#75`) | `1` (global) | `[248320, 2048]` | **`plain8` (`8`-bit!)** | **`W6_G64`: `378.91 MiB`** | `242.97 MiB` *(risky!)* | `303.60 MiB` | `-135.93 MiB` (`t4`) / `-75.31 MiB` (`t5`) |
| **Total `75× W6_G64` (`ac_export_report.json`)** | **`75`** | `1,431.30M` params | `74 packed + 1 plain8` | **`1,066.41 MiB`** | `683.87 MiB` | `854.50 MiB` | **`-382.54 MiB`** (`75` -> `t4`) |
| **Bonus Discovery: `36` `Q8_G64` Dense Mats that were ALSO `packed` in `fitq_model_ac`!** | `3` `qkv`, `3` `z`, `19` `out`, `10` `o`, `1` `q` | `314.57M` params | **`100%` ALREADY `packed` (`t4`/`t5`)!** | **`Q8_G64`: `330.00 MiB`** | **`160.23 MiB`** | **`200.23 MiB`** | **`-129.77 MiB` (`t5`) / `-169.77 MiB` (`t4`)** |
| **ALL `110` `packed` Dense Mats (Keep `lm_head` `W6_G64`!)** | **`110` dense** | `1,237.32M` params | **`100%` ALREADY `packed`!** | **`1,017.50 MiB`** | `601.13 MiB` (all `t4`) | **`641.13 MiB`** (`74 t4 + 36 t5`) | **`-376.37 MiB` (`74 t4 + 36 t5`) to `-416.37 MiB` (all `t4`)!** |

**Why this discovery matters:** In `hw_quant/v4/export_ac_dense_sidecars.py`, Harmony took all `110` dense `linear_attn` + `self_attn.{q,o}_proj` matrices that AlphaCentauri had **already quantized into FITQ `t4`/`t5`**, dequantized them back to FP32, and **re-quantized & expanded them** into `6.25 bpw` `W6_G64` (`687.50 MiB`) and `8.25 bpw` `Q8_G64` (`330.00 MiB`) solely because Harmony's `dsp/q4_matmul.c` Mode-A2 HMX prefill pipeline only accepted `Q4_LAYOUT_HVX_TILE32` (`Q8/W6/W4`). Exporting those `110` tensors natively in their original `FITQ-t4`/`t5` bytes **reclaims `376.4–416.4 MiB` of precious 32-bit Tier-1 `rpcmem` RAM AND eliminates the double-quantization error (`0.000` extra KL — strictly cleaner than today!)**, while keeping `lm_head` (`source = plain8`, `378.91 MiB`) protected at `W6_G64` per `NG-QUANT-03`.

### 2.2 Critical Rule #1 Correction — Shannon Rate-Distortion Ceiling (`24.08 dB` vs `32.67 dB`)

It is essential to correct a widespread confusion between **weight-space SQNR** and **Hessian-weighted output activation SNR**:

- By **Shannon's Rate-Distortion Theorem** for i.i.d. Hadamard-Gaussianized weights $\mathcal{N}(0, 1)$, the irreducible distortion floor at rate $R$ bits/weight is $D_{\text{RD}}(R) = 2^{-2R}$, giving a hard ceiling of $\text{SQNR}_{\max}(R) = 6.0206 \cdot R\text{ dB}$:

| Format / Codec | Nominal bpw | Shannon Ceiling ($\mathcal{N}(0,1)$) | **Measured Weight SQNR (Primary Sources)** | Measured Output SNR / Quality |
|---|---:|---:|---:|---|
| **`FITQ-t4` (`Q3` coarse + `2b` fine)** | `4.000` | **`24.08 dB`** (`MSE 0.00391`) | **`21.55–21.95 dB`** (`fitq_stats_ac.json` `wmse = 0.00638–0.00700` on Qwen4 `qkv/z/q_proj`) | Two-sided `BlockLDLQ` (`H_in`+`H_out`) keeps `AlphaCentauri` `3.50b` at `0.0316` KL (`0.0122` Code) |
| **`TQT` (`tqt-c2-v1`, `turbo-tan/tqllm`)** | `4.125` | **`24.83 dB`** (`MSE 0.00329`) | **`23.28 dB`** Gaussian (`formats.md:77` `MSE=0.0047`); **`22.59 dB`** real Qwen3.8-27B (`tqt.md:132` rel RMS `0.0742`) | **`29.63 dB` output SNR** (`tqt.md:133` GPTQ rel output err `0.00109`), KLD `0.0134` on Qwen3.8-27B |
| **`TQV-12` (4D 4096-entry LUT)** | `4.125` | `24.83 dB` | `21.61 dB` Gaussian (`formats.md:77` `MSE=0.0069`) | KLD `0.0168` on Qwen3.8-27B (`0.0034` worse than TQT) |
| **`FITQ-t5` (`Q3` + `3b` fine)** | `5.000` | `30.10 dB` | **`~26.9–27.5 dB`** (`fitq_stats_ac.json` `out_proj`/`o_proj` `wmse = 0.00202`) | Near-lossless dense output projections |
| **`Harmony W6_G64` (`FWHT-64`, live)** | `6.250` | `37.63 dB` | **`32.50–32.67 dB`** (`ac_export_report.json:58–59`, `MSE=0.000541`) | `~10×` lower raw weight MSE than `4 bpw` |
| **`FITQ-t6` (`Q3` + `4b` fine)** | `6.000` | `36.12 dB` | **`34.70 dB`** (`wrldsuksgo2mars/FITQ-K2-MC` held-out K6 `NMSE = 3.39e-4`) | Beats `W6_G64` by `+2.0 dB` at `-4%` fewer bits! |
| **`Harmony Q8_G64` (`FWHT-64`, live)** | `8.250` | `49.67 dB` | **`44.55–44.72 dB`** (`ac_export_report.json:51–52`) | Indistinguishable from BF16 |

**Implication:** No `4.0–4.125 bpw` code can reach `32.6–33.2 dB` raw weight SQNR (that violates Shannon's `24.08–24.83 dB` bound by `+8.5 dB`!). The reason replacing Harmony's `74` `W6_G64` dense matrices with `FITQ-t4` has **zero KL loss on `V4_fitq_10g_ac`** is NOT because `4 bpw` has `33 dB` weight SQNR — it is because **`fitq_model_ac` ALREADY trained and distilled those exact `74` matrices in `FITQ-t4` (`~21.9 dB` weight SQNR, `~30 dB` Hessian-weighted output SNR)**! Conversely, replacing **`lm_head`** (`source = plain8`) with `4 bpw` WOULD actually drop weight SQNR by `~10 dB` (`32.7 -> ~22 dB`) and risk vocab-tail KLD drift, which is why **`lm_head` stays `W6_G64`** (or `FITQ-t5` only after a KLD gate).

### 2.3 Audit of `TQT-ih2`/`ih4`, `fast1x_v1`, & Late-2026 Rotation-Free Trellis Papers

A live audit of `turbo-tan/tqllm` (through `v3.2.0`, Dec 13, 2026, `MIT`), `Morrowmake/fitq` (`v1.0.5`, Dec 13, 2026, `Apache-2.0`), and Oct–Nov 2026 arXiv preprints confirms:
- **Upstream `tqllm` (`MIT`):** Ships `tqt-c2-v1` (`4.125 bpw`, GGUF `306`, `L=18`), `tqt2-c1-v1` (`2.125 bpw`, `307`, `L=16`), `tqt3-c1-v1` (`3.125 bpw`, `308`, `L=18`), `fnt-c2w16-v1` (`2.0–4.0 bpw`), `x3/codec_mul1` (`EXL3 mul1`), and native **FITQ 1.0** (`v3.2.0`, PRs `#195–#200`). Neither `TQT-ih2`/`ih4` nor `fast1x_v1` exists as a registered codec tag in upstream `tqllm` or `fitq` (`fitq` exposes `1x`/`2x` beam effort presets on `t2..t6`).
- **Pre-rotated GDN `in_proj_a`/`b` (`ssm_alpha`/`ssm_beta`) hazard (`tqllm` `docs/reference/formats.md:25–32`):** Because `tqllm`'s `TQ4`/`TQT` stores dense matrices in a fixed `128`-point rotated basis, `tqllm` must also store adjacent BF16 `ssm_alpha`/`ssm_beta` pre-multiplied by `H_128 D` (forgetting this caused a catastrophic `+0.53` KL bug on Apple Metal!). On Harmony, `x` is already resident in `buf_hn` (L1/VTCM), so `in_proj_a/b` (`F16`, `[32, 2048]`, `128 KiB` each) can read unrotated `buf_hn` directly while `in_proj_qkv` + `in_proj_z` share ONE single `FWHT-512(x)` rotation (`~0.1 ms` across 30L) — eliminating the pre-rotated `in_proj_a/b` footgun cleanly!
- **Late-2026 Rotation-Free Trellis Literature (`WATCH` for V6, not ready for SM8850 V5):**
  - **`XOR-Trellis`** (`arXiv:2610.00432`, Arm Inc., Oct 2026): 16-bit sliding state decoded by shallow XOR parity + tiny FP4 palettes with LDL-diagonal curvature-aware Viterbi search (drops runtime Hadamard rotation). Promising for future ARMv9/ASIC, but lacks `INT8` Deep-HMX direct output and public Apache-2.0 Qwen4-35B encoders.
  - **`CurveTQ`** (Ding et al., Oct 2026 arXiv preprint): Curvature-weighted Viterbi search + factored scale field + quantile table, rotation-free (`+1–3` pts at 2-bit vs QTIP/Proteus).
  - **`TQIR`** (Huang & Chang, NYCU, Nov 2026 arXiv preprint): Constrains trellis codewords to exact `INT8`/`INT4` for integer GEMM with subspace `H_128` relocated to activations — **the exact same integer-output + activation-side Hadamard principle Harmony ALREADY ships in `FITQ_TILE32` (`Q3` `s8 ∈ [0..57]` + `FWHT-512`)!**

### 2.4 Critical Rule #2 Analysis — Prefill HMX Impact (`dsp/q4_matmul.c` & `dsp/asm/*.S`)

This is the make-or-break gate for Track 1: **does replacing `74× W6_G64` with `FITQ-t4` speed up or regress Hexagon `v81`/`v79` prefill (`P=512+2000`, `40` chunks of `K=64`, `36.91B` weight-unpacks)?**

Direct inspection of `dsp/q4_matmul.c:3206–3288`, `dsp/asm/hvx_dequant_iq.S:1697–1812`, and `dsp/asm/hvx_fitq_v81.S:850–985` gives exact packet-level accounting across `8×` HVX (`16.896 Gvec-cyc/s` @ `2.112 GHz`):

| Metric (`74` Dense Mats, `922.75M` Params; `P=512+2000` = `40` Chunks of `K=64`) | Current `W6_G64` (`G=64` HMX) | **`FITQ-t4` + Full-`K` Chained `U8×S8` Deep-HMX** | `FITQ-t4` on HVX-Only (NO HMX) | `TQT-c2-v1` (`4.125b`, `FP16` HMX) |
|---|---:|---:|---:|---:|
| **Tier-1 RAM Footprint (`74` mats)** | `687.50 MiB` | **`440.90 MiB` (`-246.6 MiB`)** | `440.90 MiB` | `453.75 MiB` |
| **Decode `K=4` Active DDR (`@ 70 GB/s`)** | `10.30 ms` (`687.5 MiB`) | **`6.61 ms` (`-3.69 ms/step`)** | `6.61 ms` | `6.80 ms` *(+slow HVX decode!)* |
| **Prefill DDR Traffic (`40` chunks @ `70 GB/s`)** | `28.84 GB` (`411.9 ms`) | **`18.49 GB` (`264.2 ms`, `-147.7 ms`)** | `18.49 GB` | `19.03 GB` (`271.9 ms`) |
| **HVX Unpack + Croton Pack (`pkts / 128w`)** | `3.625` unp + `2.5` crot + `1.5` `G=64` bias = **`7.625`** (`130.1 ms`) | `5.0` `Q3` + `1.5` transp + `2.5` crot + **`0` `G=64` bias** = **`9.0`** (`153.6 ms`, **`+23.5 ms` only!**) | `5.0` `Q3` + `vrmpy` (no HMX!) = **`~2.5–4.0 s`!** | `16.0` (14 MPY+hadd) + `2.5` crot = **`18.5`** (`315.7 ms`) |
| **HMX Accumulator Drains (`40` chunks × `2` M-tiles)** | **`18,022,400` (`G=64` drains!)** | **`535,040` (`33.7×` FEWER drains — 1 drain per full `K=2048/4096`!)** | N/A (HVX-bound) | `535,040` (at `27.4` vs `54.8 TOPS`) |
| **Extra Activation `FWHT-512` + `FWHT-128` (`2,512` tok)** | `~2.5 ms` (`FWHT-64`) | **`+10.5 ms`** (`583K` `FWHT-512` + `8.40M` `FWHT-128` across 8T) | `+10.5 ms` | `+6 ms` (`FWHT-128` + pre-rot `a/b`) |
| **HMX Peak Compute Engine** | `W8A16` (`27.4 TFLOPS` FP16 equiv, `G=64` tax) | **`U8×S8` Deep-HMX (`~54.8 TOPS`, `q ∈ [0..57]` = 0 XOR!)** | None (**3×–5× REGRESSION!**) | `FP16` HMX (`27.4 TFLOPS`, `2×` slower) |
| **Net Prefill `gdn_proj + qsa_q` Impact** | Baseline (`~4.5–5.0 s` `gdn_proj`) | **HUGE WIN (`-1.5 to -2.5 s` via `33.7×` fewer drains + `-148 ms` DDR!)** | **HARD REGRESSION (`NO-GO`!)** | **SLOWER** (`+186 ms` unpack, half TOPS) |

**Exact `FITQ-t4` Deep-HMX `U8×S8` Epilogue Identity (`0` Group Bias Loops!):**
- `FITQ-t4` produces unsigned integers $q_{r,c} \in [0, 57] \subset [0, 127]$ — already valid signed `int8_t` with **zero `vxor 0x80` ops**!
- Quantize rotated activation $x_{\text{rot}} = H_{512}(s_{\text{in}} \odot x)$ once per token with ONE global scale $s_x = \max|x_{\text{rot}}|/127$ into $u_c = \text{clamp}(\text{round}(x_{\text{rot},c}/s_x), -127, 127) + 128 \in [1, 255]$ (naturally obeying `NG-ISA-12` $u \ge 1$!).
- Chained `U8×S8` Deep-HMX computes $A_{t,r} = \sum_{c=0}^{K-1} u_{t,c}\, q_{r,c}$ across **all $K = 2,048$ (or $4,096$) columns with a SINGLE drain** (no `G=64` resets, no `314.6M` scalar `rd_u16_m` bias loads!).
- Single FP32 epilogue per output element:
  $$y_{t,r} = \left(A_{t,r} - 128\,\Sigma q_r - 28.5\,\Sigma u_t + 3648\,K\right) \cdot s_x \cdot \text{unit}_{t4} \cdot s_{\text{row}}[r]$$
  followed by `FWHT-128` + `out_signs` (note: pre-storing `sum_q[r]` as `int32_t` in the `FTQ1` header or accumulating `sum_q` during unpack costs `0` inner-loop cycles!).
- **System-Integration Coupling (`BS-A5` `Swift-Qwen4` Overlay):** Live `#630` patches `130` GDN/QSA tensors via `swift_attn_overlay_v4.q4sc` (`1,038.12 MiB`). If the base trunk adopts native `FITQ-t4` dense, the `Swift-Qwen4` overlay MUST also be exported in `FITQ-t4` (`~600–650 MiB` `.q4sc`, `-38%` smaller download!).
- **Track 1 Verdict:** **`P1 CONDITIONAL GO` — gated strictly on `@verifier`'s `BS-S3` (`#621`) `U8×S8` Deep-HMX `hexagon-sim` pass.** Once `BS-S3` proves `U8×S8` Deep-HMX parity & speedup on `v81`/`v79`, replacing all `110` already-`packed` dense matrices (`74 W6_G64` + `36 Q8_G64 <- packed`, keeping `lm_head` at `W6_G64`) reclaims **`-376.4 MiB` Tier-1 RAM**, adds **`+5%–6%` decode speed (`-5.6 ms/step`)**, accelerates `gdn_proj` prefill via `33.7×` fewer HMX drains, and removes double-quantization error. `TQT` (`tqt-c2-v1`) and `4-bit lm_head` remain **`NO-GO`**.

---

## 3. Track 2 — Full-Corpus `DFlash2` Co-Distillation on Final Locked Trunk (`V4_fitq_10g_ac` + `Swift-Qwen4`)

### 3.1 Root-Cause Diagnosis of Prior Pilot (`tap_ceiling_report.json` & `wise_ft_report.json`)

Direct source audit of [`hw_quant/v5/gate4_dflash2_v5_ceiling.py:1180–1326`](../../hw_quant/v5/gate4_dflash2_v5_ceiling.py), [`tap_ceiling_report.json`](../../hw_quant/v5/tap_ceiling_report.json), and [`wise_ft_report.json`](../../hw_quant/v5/wise_ft_report.json) explains **precisely** why the 12-row pilot only lifted held-out `AL(K=4)` by **`+0.0208` (`1.9375 -> 1.9583`)** while training loss spiked **`1.5905 -> 4.4605`**:

1. **Extreme Under-Sampling (`192` blocks = `576` target tokens total vs `OceanZ`'s `92.33M` tokens — a `160,000×` data deficit!):** `12` training rows × `16` anchors × `3` draft slots across `2` epochs (`24` steps, `7.44 s` total) cannot move `395.2M` parameters meaningfully; `loss_last = 4.46` was simply single-sequence variance on a hard multilingual/math sample, not optimization divergence.
2. **`batch_size = 1` Sequence / Step Destroyed the Backbone (`best_sweep_lambda_bb = 0.0`!):** Calling `opt.step()` after every single sequence (`16` anchors) injected high-variance gradients into the `267.5M` 5-layer backbone. In `wise_ft_report.json:249–374`, **zeroing all backbone updates (`λ_bb = 0.0, λ_sel = 1.0`) actually beat `λ_bb = 0.74`** (`al_k4 = 1.9688` vs `1.9583`, `al_k8 = 2.0833` vs `2.0729`, with Code `s1` jumping `+4.16 pp`: `41.67% -> 45.83%`)! That proves `CandidateSelector` adapted cleanly even on 12 sequences, while unaccumulated `bs=1` updates perturbed the backbone.
3. **Off-Policy Static Text Instead of On-Policy Quantized `<think>` Rollouts:** Baseline `OceanZ` scored only **`AL(K=4) = 2.237` (`s1 = 63.54%`)** on those 16 raw text rows, vs **`AL(K=4) = 3.2–3.4` (`s1 = 83–90%`)** on real live Qwen4 `<think>` generations (`#630`, `RadixArk`, `OceanZ`). Static off-policy prompts mismatch the exact distribution where `V4_fitq_10g_ac`'s `0.110`-KL shifts occur (self-generated reasoning chains, code edits, tool calls).
4. **Missing Clipped Reverse-KL + Position Decay (`dpace`) + Error-Position Replay:** `gate4_dflash2_v5_ceiling.py:1264–1280` used mild `0.82^i` slot weights with forward-only top-16 KL (`kl_weight=0.5`). Modern 2026 diffusion-drafter distillation (`DFlash` `arXiv:2602.06036`, `Draft-OPD` `arXiv:2605.29343`, `AdaFlash` `arXiv:2607.19223`, `OceanZ`) proves that forward KL over-smooths parallel block diffusion predictions and wastes capacity on tail tokens.
5. **Naive `32K` Trimmed Vocab FAILED Rule #1 (`87.33%` coverage → `-9.9%` AL Drop!):** `tap_ceiling_report.json:50–92` proved that trimming `DFlash2` to `32K` vocab dropped `AL(K=4)` from **`2.2370 -> 2.0156` (`-0.221`, `-9.9%`!)** and `AL(K=8)` from **`2.6510 -> 2.2734` (`-14.2%`)** — wiping out more speed than the smaller `lm_head` saves! By contrast:
   - **`W4_G64 RTN` at full `248K` vocab (`262.9 MiB`):** `AL(K=4) = 2.2240` (`-0.58%`), `s1 = 64.06%` (`+0.52 pp` vs BF16!), `logit_cos = 0.99937`, `KLD = 0.0448`.
   - **`W3_G64 GPTQ` at full `248K` vocab (`231.0 MiB`, `-31.9 MiB`!):** **`AL(K=4) = 2.2292` (`-0.35%`), `AL(K=8) = 2.6719` (`+0.79%` ABOVE BF16 `2.6510`!)**, `logit_cos = 0.99915`!
   - **Dynamic Restricted Vocab Band (`radbrad86/Strata`, `Apache-2.0`):** Scoring **`[0, 131072) ∪ [248044, 248320)`** (`131,348` tokens = `52.9%` of vocab, covering `>99.5%` of real target tokens including all `<think>` / `<tool_call>` special tokens) with automatic full-vocab fallback cuts draft `lm_head` DDR nearly in half with `< 0.5%` AL loss!

### 3.2 Dec 2026 SOTA Speculative-Drafter Co-Distillation Survey (License Audited)

| Method / Primary Source | Venue / Release | License | Key Technique Relevant to Quantized `Qwen4-35B-A3B` |
|---|---|---|---|
| **`DFlash` (`arXiv:2602.06036`, `z-lab/dflash`)** | Feb 2026 | `Apache-2.0` | Exponentially decaying block-position loss $w_k = \exp(-(k-1)/\gamma)$ (`dpace`) so early prefix positions (which invalidate the whole block if wrong) get highest gradient share. |
| **`OceanZ/Qwen4-35B-A3B-DFlash2`** (`v1`, Dec 10 2026) | HF Release | **`Apache-2.0`** | Warm-start from `incoai`/`RadixArk`; `92.33M` unique tokens (`shisuiki/Qwen4-35B-A3B-Traces`); `dpace` ($\gamma=4.0$), `grad_accum=8`, `selector_lr_mult=2.5`; **BF16 2-ULP decoupled `WiSE-FT` ($\lambda_{\text{bb}}=0.74, \lambda_{\text{sel}}=1.0$)** pruning noisy 2-ULP drift (`+0.207` live `wL`, `14/14` pairwise wins). |
| **`Draft-OPD` (`arXiv:2605.29343`)** | May 2026 | arXiv (`CC BY 4.0`) | **On-Policy Distillation with Error-Position Replay:** uses target-assisted rollouts and explicitly replays anchors at verification-exposed rejection positions so the drafter learns directly from its own failure states instead of plateauing on offline SFT. |
| **`AdaFlash` (`arXiv:2607.19223`)** | Jul 2026 | arXiv (`CC BY 4.0`) | **Clipped Reverse-KL OPD for Diffusion Drafters:** replaces pure forward KL with clipped reverse-KL ($\text{KL}(P_{\text{draft}} \| P_{\text{target}})$) to tame multi-domain acceptance variance in parallel block-diffusion drafters, plus an optional adaptive draft-length head. |
| **`HASS` (ICLR 2025, `arXiv:2408.15766`)** | ICLR 2025 | `MIT` / `Apache-2.0` | **Harmonized Top-$K$ Ranking Distillation + Context Alignment:** aligns training context features with multi-step decode context and prioritizes top-$K$ target probability order over full-vocab tail probabilities. |
| **`OPQSpec` (`arXiv:2612.16478`)** | Dec 2026 | arXiv (`CC BY 4.0`) | **Acceptance-Oriented Mixed-Precision Drafter Quantization:** scores quantized drafter layers via activation-weighted reconstruction + cosine + feature-KL proxy (directly mirrors Harmony's `W3_G64 GPTQ` / `W4_G64` drafter gate!). |

### 3.3 Exact High-Yield A100 80 GB Co-Distillation Recipe (`V4_fitq_10g_ac` Base + `Swift-Qwen4`)

**Crucial Dual-Mode Insight (`davetha` + `#630`):** Because `Swift-Qwen4` modifies only `130` attention/GDN matrices by `~0.1%` relative norm (leaving `100%` of routed experts, shared experts, routers, PLE, embeddings, and `lm_head` bit-identical to Base!) and *already lifts* stock `OceanZ` acceptance (`89% -> 90%` math, `72% -> 75%` code on Redmagic 11 Pro `#630`), **ONE single co-distilled drafter trained on a `60% Base-AC + 40% Swift-AC` mixture** serves both modes with **zero duplicate `263 MiB` drafter file!**

**CRITICAL MEMORY & DISK ENGINEERING FIX (Avoiding `160–320 GiB` Tap Dumps!):**
Saving `5` tap layers × `2,048` BF16 = `20 KiB/token` offline consumes **`160 GiB`** at `8.39M` tokens (`320 GiB` at `16.78M` tokens). Instead, run **online co-resident streaming on a single `A100 80 GB`**:
- Frozen `V4_fitq_10g_ac` target (`fitq_model_ac` `A8` + `130`-tensor `Swift` swap buffer in host RAM): **`~14–18 GiB` VRAM**.
- Trainable `395.2M` `DFlash2` drafter (`BF16` weights `0.79 GiB` + FP32 AdamW `6.3 GiB` + activations `~5 GiB`): **`~12 GiB` VRAM**.
- **Peak VRAM = `~26–32 GiB` (`>45 GiB` spare on A100 80 GB!)** and **`0 GiB` tap disk usage!**

**Exact Recipe Parameters (`dflash2_harmony_v5_ac_swift`):**
1. **Warm-Start:** `OceanZ/Qwen4-35B-A3B-DFlash2` (`Apache-2.0`, `SHA-256 6e9dabea...`).
2. **Corpus (`N = 2,048–4,096` Sequences × `4,096` tok = `8.39M–16.78M` On-Policy Tokens):**
   - **60% Base `V4_fitq_10g_ac` self-generated / target-forced `<think>` rollouts** + **40% `Swift-Qwen4` overlay (`130` dense mats swapped) rollouts**, stratified across **5 domains** mirroring mobile workloads: `30%` Code / SWE (`code_think`, `swe_think`), `25%` Agentic / Tool-Calling (`JSON`, XML `<tool_call>`, bash), `20%` Math / STEM (`math_think`), `15%` General Chat / Prose (where quantized `AL` is currently lowest!), `10%` Long-Context / Summarization (`4K–8K` windows).
   - Source prompts from `shisuiki/Qwen4-35B-A3B-Traces` (`prompt_id % 100 == 0` strictly held out!) + on-policy quantized-target continuations (`T=0` & `T=0.6`, keeping `200` balanced blind held-out docs for zero-confounder replay evaluation).
3. **Two-Phase Anchor Sampling (`Draft-OPD` Error-Position Replay):**
   - Sample `128` anchors/sequence (`50%` uniform stride + **`50%` verification-exposed rejection anchors** where warm-start `OceanZ` disagrees with `V4_fitq_10g_ac` on slot `1` or `2`!).
4. **Harmonized Loss Objective (Locked to Harmony's `K=4` / `draft_n=3`, while preserving `K=8` compatibility):**
   $$\mathcal{L} = \sum_{k=1}^{7} w_k \Big[\underbrace{\text{CE}(q_k, y^*_{\text{quant},k})}_{\text{quantized target greedy}} + 0.5\,\underbrace{\text{KL}_{\text{fwd}}^{\text{top-32}}(p_{\text{quant},k} \| q_k)}_{\text{soft teacher logit match}} + 0.35\,\underbrace{\text{KL}_{\text{rev,clip}}^{\text{top-32}}(q_k \| p_{\text{quant},k})}_{\text{AdaFlash mode-seeking}}\Big] + 0.75\,\mathcal{L}_{\text{sel}}^{\text{bigram}}$$
   with **`dpace` weights $w_k = \exp(-(k-1)/\gamma)$ at $\gamma = 2.5$** (putting `~69%` of total gradient mass on slots `k = 1..3` — Harmony's exact `K=4` verify window — while keeping `k = 4..7` calibrated!).
5. **Optimizer, Batching, & Decoupled `WiSE-FT`:**
   - **Effective batch:** `grad_accum = 8` sequences = **`1,024` anchors / optimizer step** (eliminates the `bs=1` backbone noise!).
   - **LR & Schedule:** AdamW (`wd = 0.01` backbone, `0.0` selector), cosine decay with 5% warmup: `lr_bb = 1.5e-5 -> 1.5e-6`, **`lr_sel = 4.5e-5 -> 4.5e-6` (`selector_lr_mult = 3.0`)**, `1` epoch (`256–512` optimizer steps), grad clip `1.0`.
   - **Post-Training Decoupled `WiSE-FT` Sweep (`BF16` 2-ULP ridge):** Sweep `λ_bb ∈ {0.0, 0.35, 0.55, 0.74, 1.0}` with `λ_sel = 1.0` on the `200`-doc frozen blind replay (`100` Base-AC + `100` Swift-AC) and promote ONLY the pareto winner beating warm-start `OceanZ` on **both** Base-AC and Swift-AC!
   - **Post-Merge Mobile Pack:** Quantize the winning checkpoint to **`W4_G64` (`262.9 MiB`, `248K` vocab)** AND test **`W3_G64 GPTQ` (`231.0 MiB`)** + `131K+276` dynamic vocab band (`>99.5%` coverage, cutting draft `lm_head` DDR `~47%` with zero Rule #1 failure!).
6. **Exact Cost & Realistic Expected Lift (Honest Ceiling):**
   - **A100 80 GB Runtime:** `~39 min` for `8.39M` tokens (`2,048 × 4K`) / **`~78 min` for `16.78M` tokens (`4,096 × 4K`)** (~`$2–$4` compute!).
   - **Expected Held-Out Lift:** **`+0.12 to +0.28` `AL(K=4)`** on quantized Base-AC (`+2–5 pp` `s1`, largest gains on Prose/Chat and Code where quantized target shifts most) and **`+0.10 to +0.22` `AL(K=4)`** on `Swift-Qwen4` overlay → **`+4% to +9%` live zero-miss decode throughput** (`25.8 -> ~27.0–28.2 tok/s` pre-Wave-11B, `~35 -> 37–38 tok/s` post-Wave-11B) at **`0 B` extra phone RAM**.

---

## 4. Track 3 — `12 GB` Smartphone Compact Edition (`S25U 12G` / `Z Fold 8` / `Magic7 Pro 12G`)

### 4.1 Real-World `12 GB` Android 16 RAM Envelope & The Irreducible `>= 2.0 bpw` Physics Floor

On `12 GB` LPDDR5X Android 15/16 flagships (`Galaxy S25 Ultra 12G` `SM8750 v79`, `Honor Magic7 Pro 12G` `SM8750 v79`, `Z Fold 8 12G` `SM8850 v81`):
- Kernel `MemTotal` after modem/DSP/GPU/display carveouts is `~10.6–11.0 GiB`.
- Android 16 + One UI 8 / MagicOS 9 + Play Services + mandatory **`>= 1.0–1.2 GiB` `lmkd` survival cushion** (verified on live `Magic7 Pro 12 GB` by `afsozer/hexagon-qwen4` holding `1,014–1,283 MB` free RAM, and audited in `HARMONY_APK_REALWORLD_OS_OEM_2026.md`) leaves a **hard safe engine + DMA-BUF ceiling of `7.0–7.6 GiB` (`7.5–8.2 GB`, modeling `7.40 GiB = 7,578 MiB` nominal)**.

**Now check the exact weight arithmetic for `Qwen4-35B-A3B` (`32,212,254,720` routed expert weights):**
- **Even at 100% pure `FITQ-t2` (`2.00 bpw`, ZERO `t2p5`/`t3`/`t4` outliers):**
  - `32,212,254,720 × 2 / 8` = `8,053,063,680 B` = **`7,680.0 MiB` (`7.500 GiB` / `8.053 GB`)** raw bits + `75 MiB` FITQ metadata = **`7,755.0 MiB` (`7.573 GiB` / `8.132 GB`) FOR ROUTED EXPERTS ALONE!**
- Adding the absolute leanest non-expert floor (`ALL-t4` dense `933.3 MiB` + `t4` `lm_head` `243.0 MiB` + minimal `260.0 MiB` runtime: `60` GDN FP32 `S` + `68` `8K` KV + `64` Engram LRU + `68` scratch; **no MTP, no DFlash2**):
  - **Hard Irreducible `>= 2.0 bpw` 100%-RAM Floor = `9,191.2 MiB` (`8.976 GiB` / `9.638 GB`)!**
- **What hitting a `7.5–8.0 GB` (`6.98–7.45 GiB`) 100%-RAM target actually forces:**
  - `7.5 GB` (`7,153 MiB`) − `1,436 MiB` fixed = **`5,716 MiB`** for `32.21B` experts = **`1.489 bpw` average!**
  - `8.0 GB` (`7,629 MiB`) − `1,436 MiB` fixed = **`6,193 MiB`** for `32.21B` experts = **`1.613 bpw` average!**
  - That forces **`45%–55%` of all routed experts down into `1-bit` (`Q1_0`)** — triggering the catastrophic sub-2-bit intelligence cliff (`KL = 0.40–0.80+`, broken coding/math/tool-calling; compare `QWEN4_ECOSYSTEM_PRS_2026.md:438` where `IQ1_M` even at `3.09 bpw` already collapses to `KL = 0.698`, `68.0%` Top-1, and `SPEC_FITQ_V4.md:38` banning `Q1_0` completely!).

### 4.2 Exact 4-Way Comparison on a `12 GB` Phone (`7.40 GiB = 7,578 MiB` Safe RAM Cap)

Modeling Zipf expert residency calibrated to real `Qwen4-35B-A3B` telemetry (`afsozer/hexagon-qwen4` `70–78.5%` hit at `~22%` cached; Harmony `bench_v4_ac_4code.json` `84.3%` cold / `98.6%` warm at `~62%` cached; `hw_quant/v5/routing_oracle_ceiling.json` `8.44 MiB` `INT8` Oracle `38.9%` cold-miss recall at `L+1` hiding `~35%` of cold UFS reads @ `2.8 GB/s` QD8):

| Architecture Option (`7.40 GiB = 7,578 MiB` Safe Cap on `12 GB` Phone) | Trunk Disk (`.q4rm` + `Q4E3` `10.57 GB`) | Fixed RAM (`dense+lm+rt+df2`) | Resident Experts in RAM | Zipf Hit Rate (`Global / Conv LRU`) | Unhidden UFS Miss Stall (`K=4`) | Projected `SM8850 12G` / `SM8750 v79 12G` Decode | Quality Ceiling (`Domain-Macro KL`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Option A: Forced `7.5 GB` 100%-RAM** (`1.49 bpw` sub-2b experts + `ALL-t4` dense + `t4` `lm_head`, no DF2) | `7.50 + 10.57` = `18.07 GB` | `1,436 MiB` | `5,716 / 5,716 MiB` (`100%`) | `100% / 100%` | `0.0 ms` | `~38 tok/s` *(fast garbage!)* | **`0.40–0.80+` (COLLAPSE!)** | **HARD `NO-GO`** |
| **Option B: Separate `t2`-Heavy `10.1 GB` Quant** (`2.04 bpw` experts + `FITQ-t4` dense + `W6` `lm_head` + `DF2` + `I4G64` emb) | `10.12 + 10.57` = `20.69 GB` | `2,012 MiB` | `5,566 / 7,835 MiB` (`71.0%`) | `92.7% / 96.5%` | `14.1 / 6.8 ms` | `28.6–30.6` / `16–19 tok/s` | `~0.13–0.14` (`+20–30%` worse KL!) | **`NO-GO`** *(still spills `29%`, worse KL, 2× QA)* |
| **Option C1: Flagship `V4_fitq_10g_ac` Streamed As-Is** (`12.17 GB` trunk + `Q4E3` `10.57 GB`) | `12.17 + 10.57` = `22.74 GB` | `2,428 MiB` | `5,150 / 8,155 MiB` (`63.1%`) | `90.3% / 95.3%` | `19.6 / 9.5 ms` | `23.9–25.9` / `13–16 tok/s` | **`0.110` (Flagship!)** | **`GO` (Immediate Today)** |
| **★ Option C2 (WINNER): Unified Flagship Experts + Track-1 `FITQ-t4` Dense + `12 GB` Compact Pack** (`110` dense -> `t4/t5`, `P12B`, `W6` `lm`, `2,048 B` `FP8/Q8` emb, no MTP, `Q4E3` `10.57 GB`, `8K` `4KVP` KV, `8.44 MiB` Oracle, `BS-B2` Clustering) | **`10.90 + 10.57` = `21.47 GB`** | **`1,983 MiB`** (`-445 MiB`!) | **`5,595 / 8,155 MiB` (`68.6%`!)** | **`92.0% / 96.3%`** | **`15.4 / 7.4 ms`** | **`27.5–29.8` (`SM8850`) / `15–18.5 tok/s` (`SM8750 v79`)** | **`0.110` (100% Flagship KL!)** | **`P0 GO` (Canonical `12 GB` Plan!)** |

### 4.3 Exact `12 GB` Packaging & `O_DIRECT` Alignment Notes (`I4G64` vs `FP8/Q8` `embed_tokens`)

1. **`embed_tokens` (`0 B` RAM `O_DIRECT`, Disk Only):**
   - `I4G64` (`1,088 B/row = 1,024 B` nibbles + `64 B` FP16 scales) shrinks `embed_tokens` from `970.0 -> 257.66 MiB` (`-712.3 MiB` disk), but straddles `4 KiB` pages on **`25.0%` of tokens (`1.250×` pages)** unless `PAGE4K`-packed at `3` rows/`4 KiB` (`323.34 MiB`, `0.00%` straddle).
   - **`FP8` / `int8-row2048` (`2,048 B/row`, exact `2` rows/`4 KiB`):** **`485.00 MiB` (`-485.0 MiB` vs BF16), `0.00%` `4 KiB` straddle (`1.000×` page)**, near-lossless `8`-bit precision (only `+162 MiB` flash over `I4G64-page4k`). Recommend `2,048 B` `int8/FP8` (or `I4G64-page4k` only if `<= 256 GB` flash is severely tight).
2. **`SM8750` `v79` `12 GB` Execution Split (`S25 Ultra` / `Honor Magic7 Pro`):**
   - On `v79` (no `dma40` 40-bit extension), pin the `1,983 MiB` fixed core + `~1.5 GiB` hottest experts in 32-bit `rpcmem` Tier-1 (`~3.44 GiB <= 3.5 GiB` VA ceiling!) and keep the remaining **`~4.1 GiB` warm experts in host-RAM Tier-2** executed directly via **Oryon `6T NEON FITQ32`** (zero `DMA` host-bounce amplification, matching `TRUE_HARMONY_V5_COEXEC_QUANT_ARCH.md` §4.2!).
   - With `8.44 MiB` `INT8` Routing Oracle (`38.9%` cold-miss recall) + `BS-B2` Co-Activation Expert Disk Clustering (sequentializing co-routed cold pairs into single multi-page UFS reads), `SM8750 12 GB` phones reach **`~15–18.5 tok/s` decode (`1.5×` faster than `afsozer/hexagon-qwen4`'s `9.5–11.6 tok/s`) at `0.110` flagship KL** — **without creating a degraded `12 GB` quant!**

---

## 5. Summary Roadmap & Execution Sequencing

1. **Immediate (`P0 GO`, Zero New Quantization Needed):**
   - **Kill the `7.5–8.0 GB` sub-2-bit `12 GB` quant idea** (proven physically impossible without `1.49–1.61 bpw` collapse) and standardize `12 GB` phones on **Unified Flagship `AlphaCentauri` Experts + `Q4E3` `10.57 GB` Engram + `8K` `4KVP` KV + `8.44 MiB` Oracle + `BS-B2` Clustering** (Option C1 immediately → Option C2 once Track 1 lands).
2. **Wave-11B / Next Colab A100 Slot (`P1 GO`):**
   - Run the **1-hour online A100 80 GB `DFlash2` Co-Distillation (`8.39M–16.78M` tokens, `60% Base-AC + 40% Swift-AC`, `dpace` `γ=2.5` + `AdaFlash` clipped rev-KL + `Draft-OPD` error-position replay + `grad_accum=8` + decoupled `WiSE-FT` sweep)**, keeping full `248K` (or `131K+276` dynamic band) and packing `W4_G64` (`263 MiB`) / `W3_G64 GPTQ` (`231 MiB`).
3. **Wave-12 (`P1 CONDITIONAL GO` — Strictly After `@verifier`'s `BS-S3` `hexagon-sim` Gate Passes):**
   - Build native **`FITQ-t4` (`Q3` `s8`) → Full-`K` Chained `U8×S8` Deep-HMX** prefill kernel (`33.7×` fewer drains!) and export all `110` already-`packed` `fitq_model_ac` dense matrices (`74 W6_G64` + `36 Q8_G64 <- packed`) natively in `FITQ-t4`/`t5` (plus matching `~640 MiB` `FITQ-t4` `Swift-Qwen4` overlay), reclaiming **`-376.4 MiB` Tier-1 RAM** across both `16 GB` and `12 GB` phones while keeping `lm_head` at `W6_G64`.

---

## 6. Canonical Primary Sources & License Audit

| Primary Source | Canonical URL | Verified License |
|---|---|---|
| **`Morrowmake/fitq` (`v1.0.5`, `FORMAT.md`, `codes.py`, `CONTRIBUTING.md`, `t4`/`t6` specs)** | `https://github.com/Morrowmake/fitq` | **`Apache-2.0`** (code) / `CC-BY-4.0` (spec vectors) |
| **`radbrad86/Qwen4-35B-A3B-FITQ-3.50bpw-AlphaCentauri`** | `https://huggingface.co/radbrad86/Qwen4-35B-A3B-FITQ-3.50bpw-AlphaCentauri` | **`Apache-2.0`** |
| **`wrldsuksgo2mars/Qwen4-35B-A3B-FITQ-K2-MC`** | `https://huggingface.co/wrldsuksgo2mars/Qwen4-35B-A3B-FITQ-K2-MC` | **`Apache-2.0`** |
| **`turbo-tan/tqllm` (`v3.2.0`, `formats.md`, `tqt.md`, `tqt_decode.cuh`, `qwen4exp-fitq.md`, `S25_ULTRA.md`)** | `https://github.com/turbo-tan/tqllm` | **`MIT`** |
| **`OceanZ/Qwen4-35B-A3B-DFlash2` (`v1`, Dec 10 2026)** | `https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2` | **`Apache-2.0`** |
| **`RadixArk/Qwen4-35B-A3B-Dflash2`** | `https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2` | **`Apache-2.0`** |
| **`ukisai/Swift-Qwen4-35B-A3B`** & **`davetha/Swift-Qwen4-35B-A3B-Radiance-IQ8R-V4-DFlash2`** | `https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B` | **`Apache-2.0`** |
| **`Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6`** | `https://huggingface.co/Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6` | **`Apache-2.0`** |
| **`afsozer/hexagon-qwen4` (`v1.1`, Magic7 Pro `12 GB` `SM8750` benchmarks)** | `https://github.com/afsozer/hexagon-qwen4` | **`MIT`** |
| **`DFlash` (`arXiv:2602.06036`), `Draft-OPD` (`arXiv:2605.29343`), `AdaFlash` (`arXiv:2607.19223`), `OPQSpec` (`arXiv:2612.16478`), `XOR-Trellis` (`arXiv:2610.00432`), `CurveTQ`, `TQIR`** | `https://arxiv.org/abs/2602.06036` · `https://arxiv.org/abs/2605.29343` · `https://arxiv.org/abs/2607.19223` · `https://arxiv.org/abs/2612.16478` · `https://arxiv.org/abs/2610.00432` | Public arXiv preprints (`CC BY 4.0` / arXiv license) |
| **Harmony Repo Primary Anchors** | [`hw_quant/v4/ac_4code/sidecars_ac/ac_export_report.json`](../../hw_quant/v4/ac_4code/sidecars_ac/ac_export_report.json) · [`ac_dense_all.q4sc.json`](../../hw_quant/v4/ac_4code/sidecars_ac/ac_dense_all.q4sc.json) · [`hw_quant/v5/tap_ceiling_report.json`](../../hw_quant/v5/tap_ceiling_report.json) · [`wise_ft_report.json`](../../hw_quant/v5/wise_ft_report.json) · [`routing_oracle_ceiling.json`](../../hw_quant/v5/routing_oracle_ceiling.json) · [`dsp/q4_matmul.c`](../../dsp/q4_matmul.c) · [`dsp/asm/hvx_dequant_iq.S`](../../dsp/asm/hvx_dequant_iq.S) · [`dsp/asm/hvx_fitq_v81.S`](../../dsp/asm/hvx_fitq_v81.S) | **`Apache-2.0`** |
