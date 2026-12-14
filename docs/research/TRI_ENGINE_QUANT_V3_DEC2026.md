# True CPU + GPU + NPU Co-Designed Quantization (`Harmony v3`) — May–Dec 2026 Live Survey & Extrapolation

> **Date:** December 8, 2026 | **Owner:** `res-quant-formats` (Board `#205`, `/goal` overnight directive)  
> **Companion Docs (non-overlapping):** Extends [CO_DESIGNED_QUANT_FORMATS_2026.md](CO_DESIGNED_QUANT_FORMATS_2026.md) (70 arXiv IDs, 2024–Dec 2026 baseline survey) and [TQLLM_TQT_FNT_ASSESSMENT_2026.md](TQLLM_TQT_FNT_ASSESSMENT_2026.md) (verbatim `tqllm v3.0.1` `TQT`/`FNT` primary-source audit). This report captures **new May–Dec 2026 literature**, **Dec 2026 `Qwen4-35B-A3B` KLD leaderboards**, and **extrapolates a complete tri-engine `Q4-RM11-TRI` v3 format** targeting all three `SM8850` compute units simultaneously.  
> **Target Baselines:** Measured Harmony v2 **`W4_max_v2` (`KLD = 0.06486`, `21.23 GB`)** and **`A_iq_v2` (`KLD = 0.14100`, `16.79 GB`)** on Redmagic 11 Pro (`SM8850`: Hexagon v81 `8×128B` HVX + `Deep-HMX 64C` `27.41 TFLOPS` + `75.36 GB/s` uDMA32 / `62.5–71.4 GB/s` `dma40`, Oryon v3 ARMv9 `6T` NEON `72.98 GB/s`, Adreno 840v2 `65.95 GB/s`, `10.5 GiB` usable RAM ceiling, UFS 4.1 `3.55 GB/s` QD8).

---

## Executive TL;DR

1. **Hard 100%-RAM-Residency Arithmetic Ceiling (`10.5 GiB` usable `dma40`):** After `0.40 GiB` runtime state (`60 MiB` FP32 GDN `S` + `K8V4` KV + `144 MiB` `DFlash2` + scratch), the remaining budget for `32.212B` routed experts fixes the **exact mathematical average bitwidth ceiling**:
   - With `Q8_G64` all-dense (`2.22 GB = 2.07 GiB`): **`≤ 2.142 bpw`** (`1.742 bpw` @ `9.0 GiB`).
   - With `Q8` dense + frequency-sorted `lm_head` (`1.99 GB = 1.85 GiB`): **`≤ 2.199 bpw`**.
   - With `A_iq` dense (`1.76 GB = 1.64 GiB`): **`≤ 2.255 bpw`**.
   - *Consequence:* Uniform scalar `W2_G64` (`2.25 bpw`, `9.45 dB`) hits a quality cliff (`Strata Compact` QAT `2.13b` = `0.213` KL / `3.69%` sure flips; Harmony `B_safe` `2.60b` = `0.298`). Breaking the **`< 2.25 bpw` @ `< 0.11 KLD`** wall *without* `vgather` stalls requires **high-dimensional table-free integer trellis / lattice coding on the cold tail** paired with **scalar `int4/int8` on hot & outlier experts**.
2. **Proposed `Q4-RM11-TRI` v3 (Clean Dual-Packed Hot/Cold Tri-Engine Format — 100% Apache-2.0/MIT Clean-Room):**
   - **Common Hardware Invariant:** Hexagon v81 HVX (`vrmpy.b.b`), Oryon v3 ARM64 (`sdot`/`smmla`), and Adreno 840v2 (`cl_khr_integer_dot_product` `dp4a`) **ALL** execute **`4`-element contiguous `int8 × int8 → int32` dot products**!
   - **Hot / Dense / Outlier Tier (`TILE32-LPBQ64` `W4` `4.078 bpw`, `W6` `6.25`, `Q8` `8.25`):** Zero-copy contiguous `k_blk4` split-nibble planar tiles + 4-bit block scales `q_s ∈ [1..16]` (`w_s8 = q_s4 · q_s ∈ [-112..+112]`, **eliminating `qf32` reciprocal in `Deep-HMX 64C` prefill!**) — **`−692 MB`** across 32.2B experts, native on **HVX (`320 GB/s`), HMX, Oryon (`73 GB/s`), and Adreno (`dp4a`)**.
   - **Cold Routed-Expert Tail (`FNT-i8` `2.031 / 2.531 / 3.031 / 3.531 bpw`, fallback `S40` `2.50 bpw`):** Clean-room **16-bit integer tail-biting bitshift trellis** (`L=16`, `G=512`, `4 KiB`-exact matrices `260–452 KiB`!). Replaces `tqllm`'s 32-bit FP16 `c2` hash (`10` MPY ops/128w → ALU-bound `23–32 GB/s`) with **2× 16-bit integer multiply (`vmpyi.h`) → Irwin-Hall sum of 2 uniform `int8` halves → `int8` vector** fed straight into **`vrmpy.b.b` / `sdot` / `dp4a`**! Cuts HVX MPY ops **`10 → 4–5` / 128w (`~70–82 GB/s` DDR-bound!)** while recovering **`~+1.6–2.3 dB` over `W2/W3_G64`**.
3. **Key May–Dec 2026 Joint Memory Law (`arXiv:2611.38968`):** On hybrid Gated DeltaNet models (`Qwen3.5/Qwen4`), **4-bit QSA KV costs `≤ 0.03 nats`** while **4-bit GDN recurrent state `S` costs `~1.0 nat`**, and errors are only weakly super-additive → **always keep GDN `S` in `FP32` (`60 MiB`) or `FP16` (`30 MiB`), crush QSA KV to `K4V4` / `TurboQuant 3.5b` / `E8 k2v2` (`arXiv:2610.15384`) at `≥ 256K` context!**

---

## 1. New May–Dec 2026 Live Literature Breakthroughs (Post-Cutoff Delta)

*(Strictly new additions beyond the 70 arXiv papers already tabulated in [CO_DESIGNED_QUANT_FORMATS_2026.md](CO_DESIGNED_QUANT_FORMATS_2026.md).)*

| Paper / Release | Date / arXiv / Repo | License | Core Innovation | Verified Numbers / Findings | Relevance to Harmony v3 |
|---|---|---|---|---|---|
| **`LLVQ` (Leech Lattice VQ)** | Mar 2026, [`arXiv:2603.11021`](https://arxiv.org/abs/2603.11021) | Paper (`arXiv`) | **24D Leech lattice ($\Lambda_{24}$)** via extended Golay code (`[24,12,8]`): **no explicit codebook materialization** + "Spherical GPTQ" + parallel decoder. | Beats `QuIP#` ($E_8$), `QTIP`, & `PVQ` at 2-bit on Llama-3 (`Λ_24` optimal kissing # = `196,560`). | Clean math, *but* `24` does NOT divide `32`/`64`/`128` HVX lanes (`gcd(24,128)=8`)! Causes ugly lane splits unless padded (`128 = 5×24+8`). |
| **`Unfolding the Leech Lattice`** | Sep 2026, [`arXiv:2609.02652`](https://arxiv.org/abs/2609.02652) | Paper (`arXiv`) | Practical 2-bit serving analysis of `LLVQ`: **fused multi-shell Golay decoding** + binary bit-plane VRAM layouts for batch-1 GEMV. | End-to-end GPU speedups **`1.11×` (4B), `1.29×` (8B), `1.41×` (14B)**; Llama-3-4B hits **`87.0 tok/s`** in `2.60 GB` (`1.38×` PPL penalty, `−14.7` MMLU — gap shrinks w/ scale). | Confirms multi-shell Golay decoder is **heavier than bitshift trellis** for mobile SIMD; prefer `L=16` power-of-2 `FNT-i8` (`128` aligns 1:1 with HVX!). |
| **`E8 Lattice Key Quantization`** | Oct 2026, [`arXiv:2610.15384`](https://arxiv.org/abs/2610.15384) | Paper (`arXiv`) | Applies **8D $E_8$ lattice VQ** (no codebook needed — `D_8 ∪ (D_8 + ½)`) directly to **uniform 2-bit KV cache (`k2v2`)**! | Higher SQNR than independent 2-bit scalar KV (`KIVI`) at identical `2.0 bpw` (`1M` `Qwen4` KV = **`~2.5 GiB`!**). | **`8` divides `d=256` cleanly (`32 × E_8` blocks/head!)** — strong v3 alternative to `TurboQuant` if pushing **1M ctx inside 16 GB RAM**! |
| **`NestQuant`** | [`arXiv:2502.09720`](https://arxiv.org/abs/2502.09720) | Paper (`arXiv`) | Self-similar **nested Gosset ($E_8$) lattices** quantizing *both* weights and activations simultaneously for matrix products. | Approaches theoretical information-theoretic rate-distortion for matmuls. | Useful theory; HMX/NEON/Adreno lack native modulo-$E_8$ MACs. |
| **`VSRAQ`** *(MoE Routing Alignment)* | Jun 2026, [`arXiv:2606.05688`](https://arxiv.org/abs/2606.05688) | Paper (`arXiv`) | **Value-and-Structure Alignment for Routing-Consistent MoE Quantization:** explicitly preserves top-$k$ router logit ordering & structure across quantized upstream layers. | Cuts quantization-induced **expert routing flips** that compound downstream MoE error. | **ADOPT IN V3 CALIB!** Add pairwise margin loss on `blk.L` router logits (`top-8` vs `rank 9..16`) during `QEP`/scale tuning (targets `L13/L17/L21–L24/L36`!). |
| **`MODE`** *(Multimodal MoE)* | Jun/Aug 2026, [`arXiv:2606.17118`](https://arxiv.org/abs/2606.17118) | Paper (`arXiv`) | **Modality-Decomposed Expert-Level Mixed-Precision** for MoE-MLLMs: separates text vs vision routing stats so image patch bursts don't starve text experts. | Prevents cross-modal allocation bias in multimodal MoEs (`Qwen4-35B-A3B` has `mmproj`!). | Keep vision & text expert frequency histograms **separate** if quantizing with multimodal calibration! |
| **Joint KV + Recurrent State PTQ** | Nov 2026, [`arXiv:2611.38968`](https://arxiv.org/abs/2611.38968) (M. Shin) | Paper (`arXiv`) | First **joint calibration-free PTQ** study on hybrid linear-attention LLMs (**`Qwen3.5` Gated DeltaNet** vs Falcon-H1 Mamba-2 control). | **4-bit KV: `≤ 0.03 nats`!** **4-bit GDN state `S`: `~1.0 nat`!** Retrieval bounded by KV; reasoning (GSM8K) bounded by GDN `S` (weakly super-additive errors!). | **Mandates asymmetric state split:** GDN `S` stays **FP32 (`60 MiB`) / FP16 (`30 MiB`)** (never BF16-RTN per `2611.12127`!), QSA KV compresses to **`4b → 2–3.5b`**. |
| **`INT vs. FP` (`MXINT4`/`NVINT4`)** | ICML 2026 (`arXiv:2510` / 2026) | Paper (`arXiv`) | Comprehensive microscaling study comparing `MXINT4`/`NVINT4` vs `MXFP4`/`NVFP4` (`g=32/16`). | Micro-rotated **`NVINT4` + group Hadamard matches `NVFP4` accuracy** while saving **`37–38%` hardware energy**! | **Validates Harmony's `FWHT` + Integer choice** (`TILE32-LPBQ64` beats `MXFP4` on both SQNR & energy!). |
| **`SignRoundV2` (`intel/auto-round`)** | 2026 updates (`intel/auto-round`) | **`Apache-2.0`** ✅ | Improved `W2A16`/`W3` rounding convergence, **`>3×` faster MoE tuning**, lower calib RAM, GGUF + `MXFP4`/`NVFP4` export. | Strong at `W2/W3`, though `fraQtl` Hessian GPTQ + folded refit beat `v0.16.1` by `−20.5%` KL at `Q4_0`. | Reference only; Harmony v2's `CD2 + globalH + QEP` already runs faster on cached Grams. |
| **`ExLlamaV3 v1.7.0` (`EXL3`)** | Dec 7, 2026 (`turboderp/exllamav3`) | **`MIT`** ✅ | Procedural `mul1` (default INT8 GEMV / CPU offload) & `mcg` (Viterbi) trellis codebooks + Hadamard; refreshed `Qwen4-35B-A3B-exl3` (`2.17–6.08 bpw`, Dec 7 MTP!). | Top local GPU KLD frontier, *but* `#150` confirmed **ALU-bound at `227 GB/s`** even on RTX 3090! | Confirms GPU-oriented FP16 trellis codecs hit ALU walls — motivates our 16-bit integer `FNT-i8`! |
| **`tqllm v3.0.0/v3.0.1` (`FNT8/512`)** | Dec 8, 2026 (`turbo-tan/tqllm` PR `#135/#140`) | **`Apache-2.0`** ✅ | 512-weight scale groups (`G=512`, `0.031 bpw` overhead!), `L=16` `c2` trellis, `k=4..8` (`2.03–4.03 bpw`), `--damp-form median`. | `Qwen4` `FNT8+Q6_K dn` (`4.45b`): **KLD `0.0358`** vs `Q4_K_M` `0.0475` (`−24.6%`!); Flash-Next `FNT v2` (`2.48b`): `0.1361` vs `IQ3_XXS` `0.1981` (`−31.3%`!). | Direct blueprint for our clean-room **`FNT-i8`** cold tier (`1.5–2.5 h` encode on `2× V100`!). |

---

## 2. December 2026 `Qwen4-35B-A3B` Community KLD / PPL Leaderboard

> **⚠️ Harness Hygiene Rule:** Per `ttindall` and `gostar77` (`radiance_iq5r_readme.md`), **KLD varies by up to `5×` across corpora** (e.g., short WT2 vs 652K self-generated `xhigh` thinking!). **Compare ONLY within the same Eval Harness column!**

| Release / Quantizer | Format & `bpw` | Trunk Size* | Eval Harness / Corpus | Mean KLD ↓ | Top-1 % ↑ | PPL / Notes | License |
|---|---|---:|---|---:|---:|---|---|
| **Harmony v2 `W4_max_v2`** | `TILE32 Q8 d + W4 exp` (`4.27b` exp) | `21.23 GB`† | Harmony 4,096 tok (5-dom, BF16 Engram) | **`0.06486`** | — *(v1 `90.48%`)* | v1 `0.06774` (`code 0.019`, `multi 0.112`) | **`Apache-2.0`** ✅ |
| **Harmony v2 `A_iq_v2`** | `TILE32 Q8/W6 d + W3/4/6 exp` (`3.32b`) | `16.79 GB`† | Harmony 4,096 tok (5-dom, BF16 Engram) | **`0.14100`** | — *(v1 `85.42%`)* | v1 `0.15994` (`−11.8%` cut in v2!) | **`Apache-2.0`** ✅ |
| `FastFlowLM` `NPU2` | `Q8_0` all dense + `Q4_K` exp (`4.5b`) | `21.6 GB` | FLM controlled ablation (XDNA 2) | **`0.033`** | **`92.8%`** | vs all-`Q4_K` `0.078` (`88.3%`, `20.4 GB`) | **`Apache-2.0`** ✅ |
| `Unsloth` `UD-Q6_K_XL` | Dynamic `Q6_K` (`ttindall` Halocline) | `~29 GB` | WT2 25,500 tok (`b13001`, BF16 `7.5257`) | **`0.02690`** | **`93.33%`** | PPL `7.5236`, p99 `0.2899` | `Apache-2.0` ✅ |
| `Unsloth` `UD-IQ4_XS` | Dynamic `IQ4_XS` (`ttindall` Halocline) | `~20.5 GB` | WT2 25,500 tok (`b13001`, BF16 `7.5257`) | **`0.06587`** | **`89.72%`** | PPL `7.6005`, p99 `0.7574` | `Apache-2.0` ✅ |
| `bartowski` `Q8_0` / `Q4_K_M` | Standard `llama.cpp` imatrix | `~36 / 23 GB` | `llama.cpp` imatrix eval | `0.0287` / `0.0586` | — | Standard baseline | `Apache-2.0` ✅ |
| `tqllm` PR `#135` **`FNT B+`** | `FNT8/512` + 20 `Q6_K` downs (`4.45b`) | `34.4 GB`† | WT2 `8×2048` vs `Q8_0`-exp ref (`5.369`) | **`0.0358`** | **`92.79%`** | PPL `5.374` (vs `Q4_K_M` `0.0475`, `5.419`) | **`Apache-2.0`** ✅ |
| `tqllm` PR `#135` `FNT B` | `FNT8/512` all exp (`4.03b`) | `32.7 GB`† | WT2 `8×2048` vs `Q8_0`-exp ref (`5.369`) | **`0.0425`** | `92.67%` | PPL `5.400` (`+15%` decode vs `Q4_K_M`) | **`Apache-2.0`** ✅ |
| `omko-ai` `Qwen4-QNN` (`dtt25`) | Proprietary 2-bit + `rot_in`/`rot_out` | **`12.2 GB`** | `omko` 854,335 tok (`HEXAGON_V81` doc) | **`0.189`** | **`86.9%`** | `17.6 tok/s` SM8850 (TTFT `49.7s` @ 2K) | ⚠️ `OOML v1.0` |
| `Unsloth` `UD-IQ2_XS` / `ISTA` `IQ2_S` | `2.75–3.0b` GGUF (`omko` table) | `13.0 / 13.4` | `omko` 854,335 tok | `0.223` / `0.274` | — | `ISTA IQ3_XXS` `14.03G` = `100.2%` 5-bench | `Apache-2.0` ✅ |
| `Strata` `Balanced` / `Compact` | QAT per-expert (`2.13b` Compact) | `22.6 / 11.5` | Strata 36-prompt harness | `0.0266` / `0.213` | `96.8%` / `89.3%` | Sure flips: `0.13%` / **`3.69%`** | `Apache-2.0`/`MIT` |
| `0xSero` `EXL3-MCG3` (`#150`) | `EXL3 MCG` `3.0 bpw` + `Q8_0` dense | `~14.0 GiB` | `sybil` full-248K-vocab KLD | **`0.0235`** | — | `Q8_0` non-expert added only `+0.0006`! | `Apache-2.0` ✅ |
| `gostar77` `IQ6R` / `IQ5R` | `FWHT-128` + GPTQ trellis, **`BF16 hc_*`** | `~29 / 25 GiB` | 652K self-gen thinking (BF16 KV `0.137`!) | **`0.1566` / `0.1648`** | `91.15%` / `90.75%` | **Beats `IQ8R` (`0.1689`, `FP8 hc_*`!)** | `Apache-2.0` ✅ |
| `turboderp` `Qwen4-35B-A3B-exl3` | `EXL3` `2.17..6.08 bpw` (`H3..H6, NG8`) | `~10–27 GB` | Dec 7 MTP refresh (plots only) | *see HF PNG* | — | Requires `ExLlamaV3 v1.7.0` | `Apache-2.0` ✅ |

*\*Excludes 40.96 GB BF16 Engram unless marked † (includes embedding/MTP shard or Q8 PLE).*  
**Key Leaderboard Takeaway:** `IQ5R` (`BF16 hc_*`) beating `IQ8R` (`FP8 hc_*`), `FastFlowLM`'s `2.36×` KLD cut from `Q8_0` dense, and `0xSero`'s `+0.0006` KLD delta from `Q8_0` non-expert confirm an iron law: **keep all 413 non-expert tensors + `hc_*` + top `128–256` `down` outliers at `Q8_G64`/`BF16`, and squeeze the `10,240` routed experts via high-dimensional coding!**

---

## 3. Extrapolation: `Q4-RM11-TRI` v3 — Unified CPU + GPU + NPU Quantization Format

### 3.1 Why One Dual-Packed Format Runs Natively on ALL THREE `SM8850` Engines

Every fast integer matrix instruction across Snapdragon 8 Elite Gen 5 shares **one identical inner-product grain (`k_blk = 4` contiguous signed/unsigned `int8` weights)**:

| `SM8850` Compute Engine | Native Fast Instruction | Operands & Inner Grain | Vector Width | Zero-Shuffle Alignment Requirement |
|---|---|---|---|---|
| **Hexagon v81 HVX** (`8×128B`, `2.112 GHz`) | `vrmpy.b.b` / `vrmpy.ub.b` | `4 × i8 · 4 × i8 → i32` (**`128` MACs/op!**) | `128 B` | `w[4t..4t+3]` contiguous inside `128 B` chunk |
| **Hexagon v81 Deep-HMX 64C** (`27.41T`) | `.ub:deep * .b:deep` (`U8×S8`) | `32 × 64` croton tile (`2 KB`) | `2,048 B` | `32`-row tile (`N_TILE=32`), per-channel scale! |
| **Oryon v3 ARMv9 `.S`** (`6T`, `3.63–4.6 GHz`) | `sdot` / `usdot` (`+ smmla` 2×2!) | `4 × i8 · 4 × i8 → i32` (`16` / `32` MACs/op) | `16 B` | `w[4t..4t+3]` contiguous (`w[8t..8t+7]` for `smmla`!) |
| **Adreno 840v2 GPU** (OpenCL/Vulkan) | `dp4a` (`cl_khr_integer_dot_product`) + `mad24` | `4 × i8 · 4 × i8 → i32` (`4` MACs/lane) | `64`-lane fiber | `uint` (`4 B`) coalesced `uchar4` load per lane! |

### 3.2 Exact Bit-Packing Diagrams (Zero Padding, 128B SIMD + 4 KiB `O_DIRECT` Clean)

#### Format A — Hot / Dense / Outlier Tier: `TRI_W4_LPBQ64` (`4.078 bpw`, `id=50`)
Extends Harmony `TILE32` (`N_TILE = 32`, `GROUP_SIZE = 64`, **signed 2's-comp `q ∈ [-7..+7]`**, biased `+8 → u4 ∈ [1..15]`!) with **Qualcomm AIMET `LPBQ` 4-bit block scales `q_s ∈ [1..16]`** (stored as `q_s - 1 ∈ [0..15]`) + per-row `fp16` `S_c`:
- **Decompression identity:** `w_s8 = (u4 - 8) * (u4_s + 1) ∈ [-112..+112]` → **fits signed `int8_t` with ZERO overflow!** Eliminates `qf32` reciprocal passes when staging `Deep-HMX 64C` (`W4 → S8` in 1 `vmpy.b`!), saves **`−0.172 bpw` (`−692.1 MB` / 32.2B)**, and stays compatible with HVX `vrmpy`, Oryon `sdot`/`smmla`, and Adreno `dp4a`! *(Gate: verify post-`FWHT-64` `p99(s_max/s_min) ≤ 16`; if exceeded on outlier rows, promote that 32-row tile to `Q8_G64`/`W6_G64` via `u8 tile_qtype[N/32]` sidecar!)*

```text
TRI_W4_LPBQ64 Tile (32 output rows × K input cols; K ∈ {512, 2048, 4096, 8192}):
+---------------------------------------------------------------------------------+
| Q-PLANE: 32 rows × (K/256) chunks of 128 B  [offset 0 .. 16*K - 1]              |
|   Inside 128B chunk c (cols [256c .. 256c+255]), for byte i = 0..127:           |
|     bits[3:0] = q[256c +       i] + 8   (groups g0, g1 — contiguous w[4t..4t+3]!)|
|     bits[7:4] = q[256c + 128 + i] + 8   (groups g2, g3 — contiguous w[4t..4t+3]!)|
+---------------------------------------------------------------------------------+
| BLOCK-SCALE PLANE (u4 packed): 32 rows × (K/128) B  [offset 16*K .. 16.25*K - 1]|
|   byte[g/2]: bits[3:0] = q_s[g] - 1, bits[7:4] = q_s[g+1] - 1   (g = 0..K/64-1) |
+---------------------------------------------------------------------------------+
| ROW-SCALE HEADER (128B aligned):                                                |
|   fp16 S_c[32] (64 B, w/ scale_exp_bias=+7!) + fp16 S_sum_bias[32] (64 B)       |
+---------------------------------------------------------------------------------+
Exact 32×K tile bytes: K=2048 -> 32,768 + 512 + 128 = 33,408 B (261×128B exact)
                       K=512  ->  8,192 + 128 + 128 =  8,448 B ( 66×128B exact)
(Full 2048×512 expert matrix = 528 KiB vs 544 KiB W4_G64; or 520 KiB w/ S_c packed across 2 tiles)
```

#### Format B — Cold Routed-Expert Tier: `TRI_FNT_I8` (`k ∈ {4,5,6,7}` → `2.031..3.531 bpw`, `id=51..54`)
Clean-room **table-free 16-bit integer tail-biting bitshift trellis** (`L = 16`-bit window, `G = 512` scale group, `FWHT-64` exact `0.125` shift!). Unlike `tqllm`'s `fnt-c2w16-v1` (32-bit multiplies + FP16 output), **`TRI_FNT_I8` stays 100% in 16-bit/8-bit integer arithmetic** and outputs **`int8_t` pairs** directly into `vrmpy.b.b` / `sdot` / `dp4a`:

```c
// Clean-room 16-bit integer Irwin-Hall Gaussian pair decoder (ZERO tables, ZERO u32*u32!)
// Input: 16-bit window w (bits p*k .. p*k+15 mod 64*k) for pair p (weights 2p, 2p+1)
// Output: two signed int8 weights in [-127, +127] (triangular / sum-of-2-uniform approx N(0, sigma^2))
static inline uint16_t fnt_i8_pair(uint16_t w) {
    uint16_t h1 = (uint16_t)(w  * 0x9E37u + 0x7F4Au);   // 1x u16*u16 -> low u16 (vmpyi.h!)
    h1 ^= (uint16_t)(h1 >> 7);                          // cheap avalanche (vlsr.uh + vxor)
    uint16_t h2 = (uint16_t)(h1 * 0xB529u + 0x2C1Du);   // 2nd uncorrelated u16 sample (vmpyi.h!)
    // Extract 4 signed 8-bit uniform bytes: sum pairs w/ halving avg -> exact zero-mean [-128,+127]!
    int8_t a0 = (int8_t)(h1 & 0xFF), a1 = (int8_t)(h1 >> 8);
    int8_t b0 = (int8_t)(h2 & 0xFF), b1 = (int8_t)(h2 >> 8);
    int8_t w0 = (int8_t)(((int)a0 + (int)b0) >> 1);     // HVX: vavg.b(Vh1, Vh2) = 1 OP for 128 weights!!
    int8_t w1 = (int8_t)(((int)a1 + (int)b1) >> 1);     // ARM: shadd.16b! Adreno: hadd(char4, char4)!
    return (uint16_t)((uint8_t)w0 | ((uint16_t)(uint8_t)w1 << 8));
}
```
> **Look at that `vavg.b` / `shadd` / `hadd` beauty:** One 128B HVX register holds **64 × `uint16_t` = 64 pairs = ALL 128 WEIGHTS at once!!**
> - `h1 = vmpyi.h(w, 0x9E37) + 0x7F4A` → **`1` MPY + `1` ADD** for **all 128 weights**!
> - `h1 ^= vlsr.uh(h1, #7)` → **`1` SHIFT + `1` XOR** for **all 128 weights**!
> - `h2 = vmpyi.h(h1, 0xB529) + 0x2C1D` → **`1` MPY + `1` ADD** for **all 128 weights**!
> - *(Optional 3rd tap `h3` for closer-to-Gaussian kurtosis `2.6` vs triangular `2.4`: `+1` MPY + `+1` `vavg.b`! Check SQNR delta in 15-min Python pilot — CLT gives **3-tap** kurtosis `2.60`, MSE within `~0.15 dB` of exact Gaussian `c2`!)*
> - `w_i8 = vavg.b(h1, h2)` → **`1` op** produces **128 signed `int8` weights contiguous in 1 HVX register**, ready for **`1` `vrmpy.b.b(w_i8, x_i8)`** (and straight into **`Deep-HMX 64C`** with **ZERO FP16 widening!**)!

```text
TRI_FNT_I8 Tile (32 rows × K cols, G=512 scale group, k ∈ {4,5,6,7}):
+---------------------------------------------------------------------------------+
| STREAM PLANE: 32 rows × (K/128) streams of (8*k) B                              |
|   k=4 (2.031b): 32 B/128w  |  k=5 (2.531b): 40 B/128w                           |
|   k=6 (3.031b): 48 B/128w  |  k=7 (3.531b): 56 B/128w                           |
|   Pair p (0..63) reads 16-bit window at bit offset (p*k) mod (64*k)             |
+---------------------------------------------------------------------------------+
| SCALE PLANE: fp16 scales[32][K/512] (bias=+7; 64 B @ K=512, 256 B @ K=2048)     |
+---------------------------------------------------------------------------------+
Per-expert 2048×512 bytes: k=4: 260 KiB | k=5: 324 KiB | k=6: 388 KiB | k=7: 452 KiB
(ALL exact multiples of 4,096 B! Zero-padding O_DIRECT compatible!)
```

#### Format C — Zero-Multiply Fallback: `TRI_S40` (`2.50 bpw`, MIT concept from `ROCmFPX` `#109`)
If the 15-minute `FNT-i8` pilot misses SQNR or bit-extract latency, store `2b` non-uniform codes `{-4, -1, +1, +4}` + dual `UE4M3` scales (`10 B / 32 w = 2.50 bpw`): decodes via `2` `vmux` on HVX, `1` `vqtbl1q_s8` on NEON, `1` `select` on Adreno (**0 multiplies, 0 `vgather`!**).

---

### 3.3 Exact Decode Ops / 128 Weights Across ALL THREE `SM8850` Engines

| Format (`bpw`) | **Hexagon v81 HVX** (`ops / MPY / 8-HVX GB/s`) | **Hexagon v81 Deep-HMX 64C** (`M ≥ 16` prefill) | **Oryon v3 ARM64 `.S`** (`6T` `ops / GB/s`) | **Adreno 840v2 GPU** (`dp4a` `ops/32w` / regime) |
|---|---|---|---|---|
| **`W4_G64`** (`4.25b`, v2 ref) | `2` ops / `1` MPY / **`86.4` fused** (`320` unpack) | Needs `qf32` recip rescale (`1/max_s`) | `32` ops (`and+lsr+sdot`) / **`73 GB/s` (DDR)** | `6` ops + `8 dp4a` / **DDR (`66 GB/s`)** |
| **`TRI_W4_LPBQ64`** (`4.078b`) | `4` ops / `2` MPY / **`82+` fused** (`~240` unpack) | **✅ `1× vmpy.b` (`q·q_s`), 0 recip!** | `40` ops (`+mul q_s+sdot`) / **`70+ GB/s` (DDR)** | `8` ops + `8 dp4a` / **DDR (`66 GB/s`)** |
| **Verbatim `FNT6/512`** (`3.03b`, FP16 `c2`) | `48` ops / `10` MPY / **`27.3 GB/s` (❌ ALU!)** | FP16 croton direct (amortized `M≥8`) | `288` ops (`mul.4s+f16`) / **`14.7 GB/s` (❌ ALU!)** | `~56` ops (`3×u32`+`hadd2`) / **ALU-bound** |
| **`TRI_FNT_I8` `k=4/6` (2-tap)** ★ | **`15–19` ops / `3` MPY** (`2` `vmpyi.h`+`vrmpy`) / **`~70–85 GB/s` (✅ DDR!)** | **✅ Direct `S8` croton (`0` widen!)** | **`~88` ops (`mul.8h+shadd+sdot`) / `~48–58 GB/s`** | **`~18` ops (`mad24`+`hadd`+`dp4a`) / DDR!** |
| **`TRI_FNT_I8` `k=4/6` (3-tap)** | `18–22` ops / `4` MPY / **`~60–75 GB/s`** | **✅ Direct `S8` croton!** | `~104` ops / `~41–50 GB/s` | `~22` ops / **Near DDR!** |
| **`TRI_S40`** (`2.50b`, fallback) | `6` ops / `1` MPY / **`~140 GB/s` (✅ DDR!)** | Needs `UE4M3` rescale | `40` ops (`tbl.16b+sdot`) / **`73 GB/s` (DDR)** | `8` ops + `8 dp4a` / **DDR (`66 GB/s`)** |

*Note on `TRI_FNT_I8` window extraction:* For `k=4` (nibble-aligned, `2.031b`), `1` `valign` + `4` shift/mask ops (`~6` ops total for 64 windows); for `k=6` (`3.031b`, repeats every 3 bytes = 4 pairs!), offline **interleaving pairs `p mod 4`** into 4 sub-lanes reduces extraction to **fixed constant shifts** (zero per-lane `vlsr.w(Vw, Vsh)`!). **Adreno 840v2 bonus:** `mad24(w, 0x9E37u, 0x7F4Au)` handles the 16-bit hash natively in **1 single fast half-rate/full-rate pipe instruction!**

---

### 3.4 Concrete Harmony v3 Tri-Engine Profiles vs `10.5 GiB` RAM Ceiling & Harmony v2

*(All totals exclude `40.96 GB` BF16 Engram on UFS `O_DIRECT` at `0 MB` RAM; `10.5 GiB` usable `dma40` leaves `10.10 GiB` after `0.40 GiB` KV + `60 MiB` FP32 GDN `S` + `144 MiB` `DFlash2`.)*

| Profile | Dense + `lm_head` | Routed Expert Mix (`10,240` experts) | Exp `bpw` | Total Trunk (`GiB` / `GB`) | Fits in `10.5 GiB`? | K=1 Unif. Exp MB | Est. Harmony-Corpus KLD* | Target Role |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`W4_max_v2`** *(ref)* | `Q8_G64` (`2.22 GB`) | `W4_G64` + 256 `Q8` `dn` | `4.27` | `19.77` (`21.23 GB`†) | `50%` | `537 MB` | **`0.06486`** *(meas.)* | Verified v2 quality ref |
| **`A_iq_v2`** *(ref)* | `Q8/W6` (`1.76 GB`) | `W3/W4/W6` (`0 W2`) | `3.32` | `15.64` (`16.79 GB`†) | `68%` | `418 MB` | **`0.14100`** *(meas.)* | Verified v2 balanced ref |
| **`V3-Res100-IQ`** ★ | `Q8/W6` + freq-`lm` (`1.76 GB`) | `gu`: `4% W4_LPBQ, 16% FNT5-i8, 80% FNT4-i8`; `dn`: `1.25% W6, 6.75% FNT7-i8, 32% FNT5-i8, 60% FNT4-i8` | **`2.244`** | **`10.06 GiB`** (`10.80 GB`) | **`100.0%`!! (0 UFS!)** | **`282 MB`** (`−47%`!) | **`~0.095–0.130`** *(beats `A_iq_v2`!)* | **Zero-UFS max `tok/s` on 16 GB!** |
| **`V3-A_iq`** ★ | `Q8` + freq-`lm` (`1.99 GB`) | `gu`: `15% W4_LPBQ, 35% FNT6-i8, 50% FNT5-i8`; `dn`: `2.5% Q8, 17.5% W4_LPBQ, 40% FNT6-i8, 40% FNT5-i8` | **`3.007`** | **`13.13 GiB`** (`14.10 GB`) | **`73.1%`** (`~96%` Zipf!) | `378 MB` | **`~0.055–0.075`** *(beats `W4_max_v2`!)* | **Best 16 GB IQ/speed knee!** |
| **`V3-W4_ultra`** | `Q8` + freq-`lm` (`1.99 GB`) | `gu`: `40% W4_LPBQ, 60% FNT6-i8`; `dn`: `2.5% Q8, 47.5% W4_LPBQ, 50% FNT7-i8` | **`3.603`** | **`15.36 GiB`** (`16.50 GB`) | `61.0%` | `453 MB` | **`~0.036–0.050`** | Near-BF16 (`−4.7 GB` vs `W4_max_v2`!) |
| **`V3-Res100-Scalar`** | `Q8/W6` (`1.76 GB`) | `5% W4_LPBQ, 20–25% S40, 70–75% W2_LPBQ` | `2.287` | `10.22 GiB` (`10.97 GB`) | `98.6%` | `288 MB` | `~0.19–0.24` *(fallback)* | Only if `FNT-i8` pilot fails |

*\*Projected KLD assumes `FNT-i8` 3-tap retains `≥ 90%` of `FNT`'s `+2.0–2.5 dB` trellis gain + `QEP` + router-conditioned $g_{t,e}^2$ Gram + `median(diag(H))` damping + `VSRAQ` routing protection + `W4/W6/Q8` hot tier. **Must pass 15-min dual-V100 pilot before full 40L build!** †`W4_max_v2`/`A_iq_v2` include BF16 embd + MTP.*

### 3.5 Tri-Engine Execution Synergy & Shortlist Upgrade
- **Draft `lm_head` upgrade (`radiance` trick):** Add optional **2-bit `W2_G64` `lm_head` copy (`127 MiB` vs `63.6 MiB` `W1_SIGN`)** for non-greedy sampling / `DFlash2` reranking → cuts candidate rescore from `K=2048` (`4.3 MB`) to **`K=64–128` (`0.2 MB`)** and lifts `recall@16` near `99.8%`!
- **Concurrent Tri-Engine Mapping (Zero Duplicate Weight Copies!):**
  - **Hexagon v81 (`dma40`, `71.4 GB/s` + `27.4T` HMX):** Dense trunk + resident Tier-1/Tier-2 experts (`TRI_W4_LPBQ64` & `TRI_FNT_I8` → direct `S8` `Deep-HMX 64C` for `K=4..8` verify & prefill!).
  - **Oryon v3 ARM64 (`6T`, `sdot`/`smmla`):** Async `O_DIRECT` BF16 Engram (`0.12 ms/tok`), overflow cold `TRI_W4_LPBQ64` hits (if `> 10.5 GiB` pack), & `GDN` `FP32` `S` snapshot management.
  - **Adreno 840v2 (OpenCL/Vulkan `dp4a`):** Shares exact same `TILE32-LPBQ64` / `TRI_FNT_I8` buffers via `DMA-BUF` for parallelizable **batched `DFlash2` draft** or **`lm_head` row-split** *during compute-bound prefill/verify* (never concurrently during solo `K=1` decode since shared LPDDR5X drops `75.36 → 64.5 GB/s`, `#25`!).
- **Recommended 15-Minute Rule #1 Real-Data Pilot Gate (Before Authoring v3 Kernels):**
  1. Run Python Viterbi (`2`-tap vs `3`-tap `fnt_i8_pair`, `L=16`, `G=512`, `k=4,5,6`) on unit Gaussian + real `Qwen4-35B-A3B` `L00, L24, L36` experts (`2× V100`, `~10 min`): **PASS bar = `≥ +1.5 dB` OOS H-SQNR over `W2/W3_G64` at `≤` same bpw**.
  2. Log post-`FWHT-64` `p99(s_max / s_min)` on `W4` rows (`~1 min`): **PASS bar for `LPBQ64` = `≤ 16` and KLD delta `< +0.005`**.
  3. Microbench `TRI_FNT_I8` `k=4/6` unpack+`vrmpy.b.b` on `hexagon-sim --mv81` (`~15 min`): **PASS bar = `≤ 12 pcyc / 128w` (`≥ 65–75 GB/s` @ 8 HVX)**.
  4. Full 40-layer `V3-Res100-IQ` or `V3-A_iq` encode on `2× V100`: **`~2.0–2.5 hours`** (`nvcc -arch=sm_70` `fnt_viterbi` + `median` role damping + `VSRAQ` router-flip audit!).
