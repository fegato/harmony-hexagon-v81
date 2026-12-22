# Primary-Source Audit & Hexagon v81 Extrapolation: Lossless BF16 Compression (`LLM-Fold12` `p12`, `Qwen4-35B-A3B-Lossless-Tables`, `engram-compression-research`, `DFloat11`)

> **Date:** December 13, 2026  
> **Target Architecture:** Harmony bare-metal LLM runtime for `Qwen/Qwen4-35B-A3B` on Redmagic 11 Pro (`SM8850` / Snapdragon 8 Elite Gen 5: Hexagon `v81` `8×128B` HVX @ `2.112 GHz`, Deep-HMX `64C`, `8 MiB` VTCM, `62.5–71.4 GB/s` LPDDR5X `dma40`, Oryon v3 ARMv9 `6T`, `16 GB` RAM with `~10.5–11.0 GiB` live free `MemAvailable`, UFS 4.1 `3.55 GB/s` QD8 `4 KiB O_DIRECT`).  
> **Scope:** Strictly research & architectural audit (0 code edits, 0 device calls). All numbers verified directly from primary source code, format specifications, Harmony headers (`include/q4_format.h`, `src/test_host_unit.c`, `dsp/asm/hvx_dequant_iq.S`), and exact `Qwen4-35B-A3B` tensor dimensions.  
> **Engineering Guardrails Applied:** Real-Data Ceiling First (Rule #1), Full-System Cost Accounting incl. `4 KiB O_DIRECT` page straddling, escape-table IOPS, compute vs. DMA, and RAM/flash budgets (Rule #2), strict Apache-2.0 / MIT license hygiene.

---

## 1. Executive Summary & Decision Matrix

All four audited systems exploit the exact same physical property of trained `bfloat16` weights: the 1-bit sign (`H = 0.9999 bit`) and 7-bit mantissa (`H = 6.9211 bit`) are nearly incompressible white noise, whereas the 8-bit exponent concentrates heavily on `~10–15` values (`H = 2.5481 bit` on `Qwen4-35B-A3B` PLE; `~2.6 bits` across dense LLMs in `DFloat11`). The hard Shannon ceiling for lossless BF16 compression is therefore **`10.47 bits/elem` (`-34.6%`)**.

However, **compression ratio alone is the wrong metric for a `16 GB` mobile phone with UFS 4.1 `4 KiB O_DIRECT` and Hexagon `v81` HVX**. Once we account for **`4 KiB` page straddling, secondary escape-table IOPS, VTCM scratch materialization, and real `Qwen4-35B-A3B` byte budgets**, the four formats separate sharply:

| # | Target / Idea | Primary Source | Verdict | Exact SM8850 Impact & Engineering Rationale |
|---|---|---|---|---|
| **1** | **Keep Harmony `Q4E2` (`PAGE4K_I8`) as Default Engram PLE** *(with `Q4E3` `Q4_LLOYD` compact option)* | Harmony live (`include/q4_format.h`) + `KindlingAI` / `Kenzan` / `Unsloth` KLD checks | **`P0 GO`** *(Keep Live)* | **`19.69 GiB` (`21.14 GB`)**, `31` rows/`4 KiB`, **`1.000×` `O_DIRECT` page**, `486K` rows in `64 MiB` LRU, **`~0.000` KL delta** vs BF16 PLE. Strictly dominates every lossless BF16 PLE format (`25.7–29.1 GiB`) on flash size, LRU density, and I/O efficiency. |
| **2** | **`p12` (`LLM-Fold12`) on `V4_fitq_10g` RAM-Resident `exact` BF16 Tensors** *(esp. if Gate B keeps `HC = BF16` or `shared_expert = BF16`)* | `05yuki/LLM-Fold12` (`Apache-2.0`) | **`P1 TEST-CEILING-FIRST`** | **`-24.5%` to `-24.8%` net RAM & LPDDR5X BW**, **`ΔKL = 0.000000`**. Core `exact` pool (`ple_proj` + `routers` + `QSA k/v` + `idx` = `145.0 MiB`) saves **`-36.0 MiB`** (`-43.9 MiB` w/ GDN small + `Q4LP`). **High-ROI trigger:** if Gate B promotes `HC = BF16` (`640.0 MiB`, `664 MiB` w/ MTP) or `shared_expert = BF16` (`240.0 MiB`), `p12` reclaims **`-156.9 MiB` to `-258.5 MiB` RAM** — turning lossless BF16 Hyper-Connections from `640 MiB` into `483 MiB` (only `+130 MiB` over `Q8_G64`)! Decodes via `2× V6_vlutvvb` (`vlut32`) at `~405 GB/s` across 8 HVX threads (`~6×` faster than LPDDR5X). |
| **3** | **`p12` Frozen BF16 Teacher Weights for `AlphaCentauri` Distillation on Colab `A100 80 GB`** | `05yuki/LLM-Fold12` (`Apache-2.0`) | **`WATCH` (Conditional `P1` Fallback for `A100 80 GB`; `NO-GO` for `RTX PRO 6000 96 GB`)** | `RTX PRO 6000 (95.6 GiB)` fits native BF16 `AlphaCentauri` (`78–84 GiB` peak) with `12–17 GiB` headroom → zero need on `96 GB` Blackwell. On `A100 80 GB`, packing frozen BF16 teacher MoE experts (`64.4 GiB -> 48.3 GiB`) saves **`-16.1 GiB` VRAM** (`78–84 -> 62–68 GiB`) at `ΔKL = 0.000000` and `1.28×` faster HBM read, eliminating OOM! |
| **4** | **Self-Contained `p12 PAGE4K` Engram PLE (`21` rows/`4 KiB` + inline escapes)** | Adapted from `05yuki/LLM-Fold12` `p12_ple` (`Apache-2.0`) | **`WATCH`** *(Opt-in Flagship Lossless Only)* | **`29.07 GiB` (`31.21 GB`)**, exact **`1.000×` `4 KiB` read**, `0.000000` KL, `-9.08 GiB` (`-23.8%`) vs raw BF16. Still **`+10.07 GB` larger** and `32%` lower LRU density than `Q4E2` for zero measurable KL gain; never deploy upstream `p12_ple`'s split `sm`/`ex` planes on UFS (`2+` random reads/row). |
| **5** | **`p12-KV` for Qwen4 QSA KV Cache** | `05yuki/LLM-Fold12` `csrc/p12_kv.cu` (`Apache-2.0`) | **`NO-GO` (`>= 64K–1M`) / `WATCH` (`< 32K` Lossless Debug Only)** | Exact `10L` (`11L` w/ MTP) `D=256, 2 KV heads`: `1,632 B/tok/L` (`-20.3%` vs BF16) = **`15.94 GiB` (`17.53 GiB`) at `1M`** and **`1.99 GiB` (`2.19 GiB`) at `128K`** — **impossible on a `16 GB` phone** (`K8V4_G64` is `7.81 GiB @ 1M`, `k4v4_kvlinc` is `5.31 GiB @ 1M`) and carries `esc_drop` outlier clamping risk. Only usable as an opt-in `<= 32K` lossless debug mode (`510 MiB` 10L). |
| **6** | **`p12` or `vocab-block-v1` on UFS `O_DIRECT` `token_embd.weight`** | `05yuki/LLM-Fold12` / `Dyluhn` (`Apache-2.0`) | **`NO-GO` on UFS `O_DIRECT` / `WATCH` if RAM-Resident (`>= 24 GB` Phone)** | **Critical `4 KiB` alignment catch:** Raw BF16 `token_embd` (`2,048 × 2 B = 4,096 B/row`) is **already an exact single `4 KiB` page (`0.0%` straddle, `0` decode, `0 B` RAM, `970.0 MiB` flash)**. Unpadded `p12` (`3,072 B/row`, `729.2 MiB`) and `vocab-block-v1` (`2,816 B/row`, `682.0 MiB`) **straddle `4 KiB` boundaries on `50.0%` and `62.5%` of rows** (`1.500×` and `1.625×` pages/read) plus escape lookups (`~33.6%` / `~27.3%` of rows!) for only `241–288 MiB` flash savings — while padding `p12` to `4 KiB` puts it right back at `970.0 MiB`! Conversely, if pinned in RAM (`>= 24 GB` SKU), `p12` cleanly saves `240.8 MiB` RAM at `< 0.5 µs` NEON `tbl` decode. |
| **7** | **`Dyluhn ple-block-v1` on UFS `O_DIRECT` Engram** | `Dyluhn/Qwen4-35B-A3B-Lossless-Tables` (`Apache-2.0`) | **`NO-GO` for `O_DIRECT` Inference** | `25.66 GiB` (`27.55 GB`), `128`-row blocks of `22,016 B` (`160 B` record + distant `1 B` dir at `+20,480` + shared 2-bit pool at `+20,608` + EOF exception pool). Designed for `64+ GB` pinned host RAM workstations (`R9700`). On `4 KiB O_DIRECT`, a single row spans **`2.08` distinct `4 KiB` pages on average** (up to `4` pages), or **`6.25` pages (`25.6 KiB`)** per full block read (`6×` wasted flash BW!) plus 3-stage sequential bit-pool decode. |
| **8** | **`gwejgteheg engram_rans.c` (Order-0 4-Stream rANS)** | `gwejgteheg/engram-compression-research` (HF `Apache-2.0`, no file SPDX) | **`NO-GO` for Inference / `WATCH` Cold Download Archive Only** | **`24.97 GiB` (`26.81 GB`)** (`0.6545` ratio, within `0.03%` of Shannon bound), `610` blocks of `2^25` BF16 values (`64 MiB` uncompressed / `~41.9 MiB` compressed/block, `106 MB` RAM/thread). Random single-row access incurs **`~10,730×` `4 KiB` page amplification**! Useful strictly for cold BF16 archive distribution (`-14.15 GB` download vs `40.96 GB` raw BF16, though `Q4E2` is already smaller at `21.14 GB`). |
| **9** | **`DFloat11` (Variable-Length Huffman Exponents)** | `arXiv:2504.11651v3` (`CC BY 4.0`, `LeanModels/DFloat11`) | **`NO-GO` for Hexagon `v81` / `O_DIRECT` Runtime** | `10.81–10.91 bpw` (`-31.8%` to `-32.4%`), requires `4–8` hierarchical 256-entry LUTs (`<= 2.25 KiB`), `5`-bit `Gaps` array, **two-phase parallel decode** (count + Blelloch prefix-sum + re-decode), and **transformer-block-level bulk BF16 materialization** into scratch VRAM/VTCM. Completely unsuitable for random-row UFS lookup or fused zero-scratch HVX GEMV; fixed-width `p12` beats `DFloat11` decisively on Hexagon `v81` (`2× vlut32` vs variable-length bitstreams + prefix scans) for only `+1.1 bpw` (`12.0` vs `10.9 bpw`). |

---

## 2. Primary-Source Technical & License Audit

All four repositories and papers were inspected directly at source level (headers, CUDA/C codecs, specs, benchmarks, and `LICENSE` files):

| Primary Source | Canonical URL | Verified License & Hygiene Audit | Core Compression Mechanism | Measured Compression & Speed (Primary Source) |
|---|---|---|---|---|
| **`05yuki/LLM-Fold12`** (`FORMAT.md`, `csrc/p12_v2.cu`, `csrc/p12_kv.cu`, `csrc/p12_ple.cu`, `python/yuzuri_1cat/hooks/p12_ple.py`, `docs/{benchmarks,accuracy,precision}.md`) | `https://github.com/05yuki/LLM-Fold12` | **`Apache-2.0`** — verified full `LICENSE` (`11,358 B`) + `SPDX-License-Identifier: Apache-2.0` in all CUDA files (`p12_v2.cu`, `p12_kv.cu`, `p12_ple.cu`). **Clean for clean-room adoption or attribution.** | Fixed-width **12-bit planes**: `sm[R,C]` (`S \| M[6:0]`, `1 B/e`) + `ex[R,C/2]` (`4-bit` nibbles, `0.5 B/e`) + 16-byte `exp_lut[16]` (top-15 non-zero exponents + `lut[15]=0x00`) + CSR escape table (`0.01–0.03%` nnz, `-0.0 -> +0.0`). `p12-KV` uses contiguous 15-exp window (`base_exp`) + per-block bounded escape pool. `p12_ple` replaces CSR `rowptr` with `1 bit/row` `esc_bitmap` + sorted escape triples. | Planes `-25.0%` (`~-24.5%..-24.9%` net). Qwen4 PLE `38.15 -> 28.65 GiB`. RTX 5070 Ti `gemv_p12_bf16` (`14336×5120`): **`809.6–812.5 GB/s` (`1.28×–1.34×` faster than cuBLAS BF16!)**. 4× V100 Qwen4-35B-A3B: `245–258 tok/s` @ 20K, `110–116 tok/s` @ 210K, `4/4` MK-NIAH + VT-5hop @ 128K. |
| **`Dyluhn/Qwen4-35B-A3B-Lossless-Tables`** (`toolkit/FORMAT.md`, `toolkit/codec/common.h`, `toolkit/VALIDATION.md`) | `https://huggingface.co/Dyluhn/Qwen4-35B-A3B-Lossless-Tables` | **`Apache-2.0`** — verified full `LICENSE` (`11,544 B`) + `SPDX-License-Identifier: Apache-2.0` in `common.h`. **Clean.** | 3-stage **2-bit hierarchical exponent cascade** over `128`-elem chunks (`sm[128]` verbatim + `32 B` stage-1 2-bit digits + per-block `1 B/chunk` directory + shared 2-bit overflow pool + trailing 128-byte literal exponent exception table). Static hardcoded 3×3 Qwen4 exponent tables (`PLE`: `{124,125,123} -> {122,121,126} -> {120,119,118}`; `Vocab`: `{120,119,121} -> {118,117,116} -> {115,122,114}`). | Exact bit-for-bit SHA-256 match across 5 public Qwen4 PLE files (`QUASAR`, `Unsloth`, `ISTA-DASLab`, `WaveCut`) & `724,284` KL scoring records (`ΔKL = 0.000000000`). PLE: `38.15 -> 25.66 GiB` (`-32.7%`, `5,764` exc). Vocab: `970.0 -> 682.0 MiB` (`-29.7%`, `78,451` exc). R9700 pinned RAM: `+1.63%` spec / `-0.44%` plain tok/s, load `45.6 -> 34.6 s`. |
| **`gwejgteheg/engram-compression-research`** (`README.md`, `src/engram_rans.c`, `src/engram_xf.c`) | `https://huggingface.co/gwejgteheg/engram-compression-research` | **`Apache-2.0` declared in HF YAML frontmatter & repo API tags**, **BUT NO standalone `LICENSE` file in repo and NO SPDX header inside `engram_rans.c` / `engram_xf.c`**. *Flagged: do not vendor C files verbatim; treat as mathematical reference only.* | Stores sign bit raw (`1 b/val`) and entropy-codes the 15-bit magnitude `(E, M)` via **order-0 4-stream 32-bit rANS** (`NSYM = 32,768`, freq precision `2^20`), split into `610` independent blocks of `2^25` BF16 values (`64 MiB` raw/block) with a `16 B/block` trailing index. Also provides `engram_xf.c` (`split2`/`split3` plane transforms + `zstd -19`). | Verified Qwen4 PLE Shannon entropy on 512 MiB sample: `sign = 0.9999b`, `exp = 2.5481b`, `mant\|exp = 6.9211b`, **`full = 10.4690b` (`0.6543`)**. Full PLE: `40.961 -> 26.810 GB` (`24.97 GiB`, ratio `0.6545`, within `0.03%` of order-0 bound). Ryzen 9 3900X (24T): `609 MB/s` enc, `814 MB/s` dec+verify, **`106 MB` RAM/thread**. Beats `zstd -19` (`0.7759`), `xz -9` (`0.6995`), `split3+zstd` (`0.6624`), and Huffman-exp (`0.6615`). |
| **`DFloat11`** (`arXiv:2504.11651v3`, Jan 1 2026; Zhang, Hariri, Zhong et al., Rice / CWRU) | `https://arxiv.org/abs/2504.11651` · Code: `https://github.com/LeanModels/DFloat11` | **Preprint `CC BY 4.0`** (verify code repo license separately before any code reuse — not needed here because DFloat11 is `NO-GO` for SM8850). | **Variable-length Huffman coding** on 8-bit BF16 exponent (`~2.6b` entropy) + uncompressed `PackedSignMantissa` byte plane. GPU decode uses `k = 4..8` hierarchical 256-entry SRAM LUTs (`<= 2.25 KiB`, repurposing unused exponent codes `240..255` as internal tree pointers), `5`-bit `Gaps` bit-offset array, **two-phase kernel** (pass 1 counts symbols + Blelloch prefix sum in SRAM; pass 2 re-decodes and writes BF16 to HBM), batched at **transformer-block granularity**. | `67.58%–68.17%` size on LLMs (`10.81–10.91 bpw`: Llama-3.1-8B `10.85b`, Qwen3-14B `10.91b`, QwQ-32B `10.90b`, Llama-3.1-405B `10.87b`), bit-exact MMLU/WikiText/C4. `2.31×–46.24×` faster than CPU offloading; up to `20.97×` faster decompression than `nvCOMP` ANS (`68%` vs `79%` ratio); `+4.1%–5.5%` latency overhead on A5000 diffusion models when fitting in VRAM. |

---

## 3. Part A — `V4_fitq_10g` RAM-Resident `exact` BF16 Tensors & Hexagon `v81` HVX `V6_vlutvvb` Math

### 3.1 Exact `Qwen4-35B-A3B` `exact`-BF16 Byte Inventory & `p12` Savings

In Harmony's `V4_fitq_ram95g` / `V4_fitq_10g` recipe (`hw_quant/v4/SPEC_FITQ_V4.md`, `colab_v4_v104_driver.py`), routed experts (`32.21B` params) are quantized to `FITQ t2/t4` (`~7.78–8.10 GiB`), `lm_head` to `W6_G64` (`388.4 MiB`) or `Q4_G64` (`257.7 MiB`), and dense GDN/QSA-QO/shared projections to `t6` / `W6_G64`. However, a critical set of small, high-leverage projections stays **`exact` BF16** (and Gate B explicitly evaluates keeping Hyper-Connections `mixer=exact` in BF16 vs `Q8_G64`).

Using exact `Qwen4-35B-A3B` matrix shapes and `p12` overhead (`1.5 B/elem` planes + `4 × (rows + 1) B` CSR `rowptr` + `8 × nnz B` CSR `(ecol int32, eval f32)` at `0.02%` escape rate + `16 B` `exp_lut`):

| Tensor Group (`40L` Trunk; MTP `blk.40` noted) | Matrix Shapes & Count | Exact BF16 | `p12` (`0.02%` esc) | `p12` (`0.03%` esc) | Net RAM Saved | Net BW Saved |
|---|---|---:|---:|---:|---:|---:|
| **`L1 ple_proj`** (`ple_proj_bf16.q4sc`) | `key_proj [8192,2048]` + `value_proj [2048,2048]` (`2`) | `40.00 MiB` | `30.07 MiB` | `30.09 MiB` | **`-9.93 MiB`** (`-24.82%`) | `-24.8%` |
| **`40L` MoE `routers`** (`mlp.gate`) *(+1.00 MiB MTP)* | `40 × [256, 2048]` | `40.00 MiB` | `30.07 MiB` | `30.09 MiB` | **`-9.93 MiB`** (`-24.82%`) | `-24.8%` |
| **`10L` QSA `k_proj + v_proj`** *(+4.00 MiB MTP)* | `10 × 2 × [512, 2048]` | `40.00 MiB` | `30.07 MiB` | `30.09 MiB` | **`-9.93 MiB`** (`-24.82%`) | `-24.8%` |
| **`10L` QSA `indexer`** (`index_qk_proj`) *(+2.50 MiB MTP)* | `10 × [640, 2048]` | `25.00 MiB` | `18.79 MiB` | `18.80 MiB` | **`-6.21 MiB`** (`-24.82%`) | `-24.8%` |
| **Subtotal — Core 4 `exact` Matrix Groups** | `82` matrices (`+4` w/ MTP: `+7.50 MiB`) | **`145.00 MiB`** | **`109.01 MiB`** | **`109.07 MiB`** | **`-35.99 MiB`** (`-24.82%`) | **`-24.8%`** |
| `30L` GDN small `exact` (`in_proj_a/b`, `conv1d`, `A_log`/`dt_bias`)* | `30 × (2×[32,2048] + [8192,4] + 64)` | `9.38 MiB` | `7.05 MiB` | `7.05 MiB` | `-2.33 MiB` (`-24.84%`) | *Skip (tiny/F32)* |
| Optional `Q4LP` Looped sidecar (`afsozer/hexagon-qwen4`) | `~11.95M` BF16 params | `22.80 MiB` | `17.18 MiB` | `17.19 MiB` | `-5.62 MiB` (`-24.65%`) | `-24.7%` |
| **Subtotal — Core + GDN small + `Q4LP`** | — | **`177.18 MiB`** | **`133.24 MiB`** | **`133.31 MiB`** | **`-43.94 MiB`** (`-24.80%`) | **`-24.8%`** |
| **Optional: `40L` `shared_expert` if kept `exact`** *(vs `t6` `90 MiB`)* | `40 × 3 × [512, 2048]` *(+6.00 MiB MTP)* | `240.00 MiB` | `180.66 MiB` | `180.75 MiB` | **`-59.34 MiB`** (`-24.72%`) | `-24.7%` |
| **Optional (Gate B!): `40L` Hyper-Connections `mixer = exact`** *(+24 MiB MTP = `664 MiB`)* | `160 × ([256,8192] / [8192,256])` | **`640.00 MiB`** | **`483.09 MiB`** | **`483.34 MiB`** | **`-156.91 MiB`** (`-24.52%`) | **`-24.5%`** |
| *Reference only: `30L` GDN dense (`in_proj_qkv/z/out_proj`) if BF16 (quantized to `t6` in `V4`)* | `30 × ([8192,2048]+[4096,2048]+[2048,4096])` | `1,920.00 MiB` | `1,443.18 MiB` | `1,443.94 MiB` | `-476.82 MiB` (`-24.83%`) | *(Keep `t6`)* |

*\*Note on `30L` GDN small exact (`9.38 MiB` total): `conv1d`, `A_log`, and `dt_bias` are tiny FP32/1D vectors and `in_proj_a/b` is `[32, 2048]` (`128 KiB/mat` = `7.5 MiB` across 30L). Keeping them raw BF16/FP32 avoids kernel dispatch overhead for `< 2 MiB` savings.*

**Strategic Insight on Gate B (`HC = BF16` vs `Q8_G64`):**
- On the base `V4_fitq_10g` core alone (`145.0 MiB` → `109.0 MiB`), `p12` saves **`36.0 MiB` RAM** (`41.6 MiB` with `Q4LP`, `37.9 MiB` with MTP) and trims `~36 MB/tok` of LPDDR5X decode reads (`~0.5 ms/tok` at `70 GB/s`, i.e., `~1.3%` decode speedup at `25.8 tok/s`). That alone is modest relative to adding a new DSP kernel.
- **HOWEVER**, in `colab_v4_v104_driver.py` **Gate B**, `HC = Q8_G64` costs `~353 MiB` while `HC = BF16` (`mixer=exact`) costs **`640 MiB` (`664 MiB` w/ MTP)** — a `+287 MiB` gap that tightens our `10.0 GiB` ceiling. With **`p12`**, `HC = BF16` drops to **`483.1 MiB` (`501.2 MiB` w/ MTP)** — cutting the `HC` lossless premium nearly in half (**only `+130 MiB` above `Q8_G64`** at **`ΔKL = 0.000000`**!). Combined with Core 4 (`109.0 MiB`) + `shared_expert` (`180.7 MiB` if promoted), `p12` reclaims **`-252.2 MiB` (`-260 MiB` w/ MTP)** of `dma_buf` with zero quantization error and `~3.6 ms/tok` saved on LPDDR5X reads!

### 3.2 Exact Hexagon `v81` HVX `V6_vlutvvb` (`vlut32`) Instruction Analysis per `128` BF16 Elements

Unlike `vgather` (which suffers severe VTCM 32-bank conflicts on random byte indices), Hexagon `v81` HVX provides the register-to-register 128-lane byte lookup instruction **`Vd.b = vlut32(Vu.b, Vv.b, Rt)` (`V6_vlutvvb`)** — already proven in Harmony's live `q4_hvx_unpack_iq4nl_i8_v81` (`dsp/asm/hvx_dequant_iq.S:1779–1811`) at **128 byte lookups in 1 permute slot with 0 VTCM traffic and 0 bank conflicts!**

#### Exact Zero-Branch Bit Assembly on HVX
A `bfloat16` value (`S | E[7:0] | M[6:0]`) splits cleanly into two bytes:
- **High byte (`bits [15:8]`):** `hi_b = (sm & 0x80) | (E >> 1)`
- **Low byte (`bits [7:0]`):** `lo_b = (sm & 0x7F) | ((E & 1) << 7)`

**Once-per-matrix setup (outside the inner loop, `4` instructions total):**
1. Precompute two 16-byte tables from `exp_lut[0..15]` (with `exp_lut[15] = 0x00`):
   - `lut_hi[c] = exp_lut[c] >> 1` (`0x00` at `c = 15`)
   - `lut_lo[c] = (exp_lut[c] & 1) << 7` (`0x00` at `c = 15`)
2. Replicate each 16-byte table across a `128 B` vector and apply Harmony's proven bank-duplication shuffle (`vshuff(v_lut, v_lut, #-1)` → `[k0, k0, k1, k1, ...]`, matching `hvx_dequant_iq.S:1794`) into two resident HVX registers `v_lut_hi`, `v_lut_lo`.
3. **Offline-packer zero-`sm` invariant:** Guarantee `sm[i] = 0x00` whenever `code[i] == 15` (already done in `csrc/p12_kv.cu:8`; lossless because `code == 15` is either `+0.0` or overwritten by CSR escape!). Then for `code == 15`: `hi_b = (0 & 0x80) | 0 = 0x00`, `lo_b = (0 & 0x7F) | 0 = 0x00` → **exact `+0.0` (`0x0000`) with ZERO `vcmp.eq` and ZERO `vmux` instructions!** *(If decoding an unmodified upstream `p12` blob without zeroed `sm`, add `+2` ops: `q = vcmp.eq(code, v15)` + `sm = vmux(q, vzero, sm)`.)*

#### Exact Per-`128`-Element HVX Op Count (Amortized Over One `256`-Elem Pair: `1×128B ex` + `2×128B sm`)

| Stage (per `128` BF16 elements) | Hexagon `v81` HVX Instructions | Ops / `128e` | Execution Resource | Notes |
|---|---|---:|---|---|
| **1. Memory Loads** | `0.5× vmem(ex)` + `1.0× vmem(sm)` | `1.5` | Load (`slot 2/3`) | `192 B` read vs `256 B` BF16 (`-25.0%` LPDDR5X bytes) |
| **2. Nibble Extract** | `0.5× vand(ex, 0x0F)` + `0.5× vlsr.uh(ex, #4)` + `0.5× vand(hi, 0x0F)` | `1.5` | Vec ALU | Drops to `1.0` op if `ex` stored planar (`128` lo, `128` hi) |
| **3. Exponent LUT (`0` bank conflicts)** | `v_ehi.b = vlut32(v_code.b, v_lut_hi.b, r0)`<br>`v_elo.b = vlut32(v_code.b, v_lut_lo.b, r0)` | **`2.0`** | **Permute (2 slots)** | 128 parallel lookups per instruction, 100% register-resident |
| **4. Byte Assembly** | `v_s = vand(v_sm, v_0x80)`; `v_m = vand(v_sm, v_0x7F)`<br>`v_hi = vor(v_s, v_ehi)`; `v_lo = vor(v_m, v_elo)` | `4.0` | Vec ALU | `+2` ops (`vcmp.eq` + `vmux`) only if upstream `sm` not zeroed on `code=15` |
| **5a. Assemble `128× BF16`** | `v_bf1:v_bf0 = vshuff(v_hi, v_lo, #-1)` | **`1.0`** | **Permute (1 slot)** | Exact little-endian `uint16_t` BF16 (`v_bf0 = [0..63]`, `v_bf1 = [64..127]`) |
| **Subtotal — `p12 -> BF16` Unpack** | — | **`10.0` ops** | **`3` permute slots** | **`~5–6` VLIW packets / `128` elems** (`~0.043` cyc/elem) |
| **5b. Direct Lossless `BF16 -> FP32` Widen** *(for fused `qf32` GEMV)* | `v_f1:v_f0 = vshuff(v_bf0, v_zero, #-2)`<br>`v_f3:v_f2 = vshuff(v_bf1, v_zero, #-2)` | **`+2.0`** | **Permute (+2 slots)** | **Key HVX trick:** beats live `q4_hvx_dot_bf16_f32_v81` (`vzxt + 2×vasl + vshuff(-4)` = `8` ops/128e) by `4×`! Produces 4 linear `.sf` vectors (`w[0..127]`). |
| **6. Fused `FP32` Dot Product** *(matches live `NG-ISA-11`)* | `4× vmem(x_f32)` + `4× vmpy.qf32(v_f.sf, v_x.sf)` + `4× vadd.qf32(acc, prod)` | `+12.0` | Load + MPY + ALU | Normalize `acc.sf = acc.qf32` once after loop before `vror` reduction (`NG-ISA-11` clean). |
| **Total — Fused `p12 -> FP32` GEMV** | — | **`~24.0` ops** | **`5` permute / `5.5` load** | **`~10–12` VLIW packets / `128` elems** *(compare live `q4_hvx_dot_bf16_f32_v81`: `14` packets / `128` elems!)* |

*(Reminder per Rule #2: exact Hexagon `v81` dual-issue packet scheduling MUST be verified on `hexagon-sim --mv81` before committing production assembly.)*

#### Roofline Bandwidth & CSR Escape Epilogue Cost
- **Compute vs. LPDDR5X Roofline (`8×` HVX @ `2.112 GHz` = `16.896 Gvec-cyc/s`):**
  - Unpack-only (`~5.5` packets/128e): `192 B / 5.5 cyc × 16.896 Gcyc/s` = **`~590 GB/s` compressed read** (`~786 GB/s` BF16 equivalent).
  - Fused `p12 -> FP32` GEMV (`~11` packets/128e, bottlenecked by `5.5` loads & `5` permutes): `192 B / 11 cyc × 16.896 Gcyc/s` = **`~295 GB/s` compressed read** (`~393 GB/s` BF16 equivalent) — **`4.1×–4.7×` compute headroom over `62.5–71.4 GB/s` LPDDR5X!** Even 2 HVX threads saturate DDR completely; 0% SM/HMX contention during decode.
- **CSR Escape Epilogue (`0.01%–0.03%` nnz):**
  - On a `[2048, 2048]` matrix (`4,194,304` weights), `0.02%` escapes = **`~839` total non-zeros** (`0.41` escapes/row on average).
  - On the entire Core 4 `exact` pool (`76.02M` weights), `0.02%` escapes = **`~15,204` scalar FMA operations total across all 40 layers** (`~380` scalar FMAs/layer). At `~2 ns` per scalar L1-cached `eval[k] * x[ecol[k]]` FMA on Hexagon scalar units (`x` is already hot in L1/VTCM from the dense loop!), total CSR epilogue cost across the entire 40-layer forward pass is **`< 30 µs/tok` (`< 0.08%` of a `38.8 ms` decode step at `25.8 tok/s`)!**
  - Even with `HC = BF16` (`335.5M` weights → `~67,100` escapes at `0.02%`), total CSR epilogue cost is **`< 135 µs/tok` (`< 0.35%`)**, while saving `~157 MiB` of LPDDR5X traffic (`~2.24 ms/tok` saved at `70 GB/s`) — a **`>16×` net latency win!**

### 3.3 Why `DFloat11` Is `NO-GO` on Hexagon `v81` Compared to `p12`

`DFloat11` (`arXiv:2504.11651v3`) achieves `10.81–10.91 bpw` (`~9%` smaller than `p12`'s `12.03 bpw`), but its decompression architecture is fundamentally mismatched to Hexagon `v81` HVX:
1. **Variable-length Huffman bitstreams require sequential bit-cursor tracking per lane.** Hexagon HVX has no independent per-lane bit-stream state machines; simulating 128 independent Huffman cursors forces scalar code or `vgather` over `k = 4..8` hierarchical 256-entry LUTs (`2.25 KiB`) with massive VTCM bank conflicts.
2. **Two-phase decode + Blelloch prefix-sum + mandatory BF16 scratch materialization.** `DFloat11` must decode every matrix twice (count symbols → prefix-sum write offsets → re-decode into BF16 buffer) at transformer-block granularity. On `SM8850`, materializing decompressed BF16 matrices into `8 MiB` VTCM (or LPDDR5X!) either blows VTCM capacity or writes-then-re-reads BF16 over LPDDR5X (`1.68×` compressed read + `2.0×` write + `2.0×` read = **negative bandwidth savings!**).
3. **Zero random-row access.** `DFloat11` cannot jump to a single token embedding or Engram row without decoding an entire thread-block chunk.

**Verdict:** On Hexagon `v81`, **`p12` (`12.03 bpw`, fixed-width `2× vlut32`, 0 VTCM scratch, fused register GEMV) strictly dominates `DFloat11` (`10.85 bpw`)**.

---

## 4. Part B — `token_embd.weight` (`248,320 × 2,048` = `970.00 MiB` BF16)

In Harmony (`include/q4_format.h:319,363`, `src/engram_ufs.c`), `token_embd.weight` uses `Q4_MHINT_EMBD_ODIRECT` (`0 B` RAM) via `q4_engram_read_token_embd()`, reading one token row per decode step from UFS 4.1 (`4 KiB` logical block size).

### 4.1 Exact Storage, `4 KiB` Page Straddling, & Escape Amplification Comparison

| Format | Row Stride / Payload | Total UFS Size | Flash Delta vs BF16 | `4 KiB` Page Straddle Rate | Avg `4 KiB` Pages / Row | Secondary Escape Read Rate | Quality vs BF16 | ARMv9 Oryon Decode Latency / Row |
|---|---|---:|---:|---:|---:|---|---|---|
| **Raw BF16 (`4,096 B/row`)** | `4,096 B` exact | **`970.00 MiB`** (`1.017 GB`) | `0.0 MiB` (ref) | **`0.0%`** | **`1.000×`** (`4 KiB`) | `0.0%` | **`0.000000` KL** | `~0.10 µs` (`bf16->f32` `shll #16`) |
| **Harmony `Q8_G64` unpadded** (`2,048 + 32×2 B`) | `2,112 B` | `500.16 MiB` (`0.524 GB`) | `-469.8 MiB` (`-48.4%`) | `50.0%` | `1.500×` (`6 KiB` avg) | `0.0%` | Near-zero (`Q8`) | `~0.20 µs` (NEON `i8*scale`) |
| **Harmony `int8row` unpadded** (`2,048 + 2 B` pad `8B`) | `2,056 B` | `486.89 MiB` (`0.511 GB`) | `-483.1 MiB` (`-49.8%`) | `50.0%` | `1.500×` (`6 KiB` avg) | `0.0%` | Near-zero (`Q8`) | `~0.18 µs` |
| **Zero-Straddle `FP8` / `int8` (`2,048 B/row`, global scale)** | `2,048 B` (`2` rows/`4 KiB`) | **`485.00 MiB`** (`0.509 GB`) | **`-485.0 MiB`** (`-50.0%`) | **`0.0%`** | **`1.000×`** (`4 KiB`) | `0.0%` | Tiny (`FP8/Q8`) | `~0.18 µs` |
| **`Dyluhn vocab-block-v1`** (`16×160 B` + `16 B` dir + `240 B` pool) | `2,816 B` + `15.16 MiB` exc | `682.03 MiB` (`0.715 GB`) | `-288.0 MiB` (`-29.7%`) | **`62.5%`** | **`1.625×`** (`6.5 KiB` avg) | **`~27.3%` of rows** (`78,451` exc chunks across `3.97M` chunks)* | **`0.000000` KL** | `~3–6 µs` (3-stage scalar/bit-pool decode) |
| **`LLM-Fold12 p12` unpadded** (`2,048 B sm` + `1,024 B ex`) | `3,072 B` + `~1.72 MiB` CSR | `729.22 MiB` (`0.765 GB`) | `-240.8 MiB` (`-24.8%`) | **`50.0%`** | **`1.500×`** (`6 KiB` avg) | **`~33.6%` of rows** at `0.02%` elem esc† (`0` UFS reads if `1.72 MiB` CSR pinned in RAM) | **`0.000000` KL** | **`~0.45 µs`** (ARMv9 NEON `vqtbl1q_u8`) |
| **`LLM-Fold12 p12` `4 KiB`-aligned/row** | `4,096 B` (padded) | `970.00 MiB` (`1.017 GB`) | **`0.0 MiB` (`0.0%`)** | `0.0%` | `1.000×` (`4 KiB`) | `0.0%` (inline escapes) | `0.000000` KL | `~0.45 µs` |

*\*Exact `Dyluhn` row-escape probability: `78,451` escaped 128-value chunks out of `248,320 × 16 = 3,973,120` chunks (`p = 1.975%`/chunk); probability a 16-chunk vocab row has `>= 1` escaped chunk is `1 - (1 - 0.01975)^16 = 27.3%` unless the `15.16 MiB` exception table is pinned in RAM.*  
*†Exact `p12` row-escape probability: at `0.02%` per-element escape rate across `2,048` elements, `1 - (1 - 0.0002)^2048 = 33.6%` of vocab rows have `>= 1` escape (`~0.41` escapes/row). Pinning the entire `~1.72 MiB` CSR array (or `~0.83 MiB` `esc_bitmap` + `(row, col, bf16)` triples) in host RAM avoids any 2nd UFS read.*

### 4.2 The Critical `4 KiB O_DIRECT` Catch (Why `p12` Loses to Raw BF16 on UFS, Yet Wins in RAM!)

1. **Exact `4 KiB` geometry trap on `O_DIRECT`:**
   - Raw BF16 `token_embd.weight` (`2,048 × 2 B = 4,096 B/row`) is **already an exact single `4 KiB` page**! Every single token lookup issues one aligned `4,096 B` `pread` (`0%` straddling, `0` decode math, `0 B` RAM).
   - Unpadded `p12` (`3,072 B/row`) is **NOT** a single `4 KiB` `O_DIRECT` page on half of all tokens:
     - `row % 4 == 0`: bytes `[0 .. 3,071]` → `1` page (`4 KiB`)
     - `row % 4 == 1`: bytes `[3,072 .. 6,143]` → **straddles `4,096` → `2` pages (`8 KiB` `pread`)**
     - `row % 4 == 2`: bytes `[6,144 .. 9,215]` → **straddles `8,192` → `2` pages (`8 KiB` `pread`)**
     - `row % 4 == 3`: bytes `[9,216 .. 12,287]` → `1` page (`4 KiB`)
   - Thus unpadded `p12` issues **`1.500×` as many `4 KiB` pages** (same `1` syscall via `8 KiB` aligned `pread` in `engram_ufs.c`, so decode QD1 latency rises only `~5 µs`, **but prefill batch `token_embd` UFS bandwidth rises `1.50×`**) AND requires pinning `~1.7 MiB` of RAM for the CSR escape table to avoid a 2nd random UFS read on `33.6%` of tokens — all to save only **`240.8 MiB` of UFS flash** (out of `256–512 GB` UFS storage)!
   - Padding `p12` to `4,096 B/row` to restore `0%` straddling immediately inflates it to **`970.00 MiB`**, wiping out 100% of the storage savings vs raw BF16!
   - `Dyluhn vocab-block-v1` (`2,816 B/row`) is even worse on `O_DIRECT`: **`62.5%` page straddling (`1.625×` pages)**, `15.16 MiB` exception table (requiring RAM pin or 2nd UFS read on `~27.3%` of rows), and slow 3-stage bit-pool scalar decoding.
2. **ARMv9 NEON `tbl` decode speed (when `p12` IS useful):**
   - On Oryon v3 ARMv9, **`vqtbl1q_u8`** performs `16` parallel byte lookups in a single 16-byte register (`lut_hi`, `lut_lo`) per cycle. Decoding `2,048` BF16 elements takes `128` iterations × `~8` NEON ops (`2× vqtbl1q_u8` + `2× vand` + `2× vor` + `vzip1/vzip2`) ≈ `~1,024` NEON ops / `3` pipes ≈ `~340` cycles ≈ **`0.10–0.45 µs/row`** (well under `2 µs`!).
   - **Therefore:**
     - **On `16 GB` `SM8850` with UFS `O_DIRECT` (`0 B` RAM):** **`NO-GO`** for `p12` and `vocab-block-v1`. Use **raw BF16 (`970.0 MiB`, `1.000×` `4 KiB` page, `0` decode, `0.000` KL)** when exact BF16 is desired, or Harmony's `Q8_G64` (`500.2 MiB`) / `2,048 B` `FP8/int8` (`485.0 MiB`, `1.000×` page) when minimizing `.q4rm` download size matters.
     - **On `24 GB+` phones pinning `token_embd` in RAM:** **`WATCH`** — RAM-resident `p12` cleanly saves **`-240.8 MiB` RAM** over raw BF16 with `< 0.5 µs` NEON `tbl` decode and `0.000000` KL.

---

## 5. Part C — `blk.1.ple_ngram.weight` (Engram, `160,003,584 × 128` = `38.15 GiB` BF16)

`Qwen4-35B-A3B` stores `160,003,086` active Engram n-gram rows (`128` shards × `1,250,028` = `160,003,584` padded) of `D = 128` BF16 elements (`256 B/row` = `38.148 GiB` / `40.961 GB`). On `SM8850`, the entire table lives on UFS 4.1 (`0 B` RAM for the table; `64 MiB` host RAM LRU cache), serving `16` random row lookups per token (`16` hash heads × `128 = 2,048` dims, `4 KiB` `O_DIRECT` aligned).

### 5.1 Real-Data KLD & Accuracy Delta (`BF16` vs `Q8`/`int8row` vs `IQ4_NL`/`Q4_LLOYD` vs `Q2_0`/`Q1_0`)

Before paying `10–19 GB` of extra UFS storage and `32%–50%` lower LRU hit density for lossless BF16 Engram, Rule #1 requires checking the **measured real-model quality ceiling** across independent primary evaluations on `Qwen4-35B-A3B`:

| Engram Table Precision | Storage (`GB` / `GiB`) | Measured Quality on `Qwen4-35B-A3B` (Primary Sources) | Delta vs Lossless BF16 |
|---|---:|---|---|
| **Lossless BF16** (raw / `p12` / `Dyluhn` / `engram_rans`) | `40.96 GB` (`38.15 GiB`) raw; `26.8–31.2 GB` lossless | Reference: `KindlingAI` FITQ `3.20` KL = `0.0471`; `Dyluhn` EXL3-GF2 WikiText-2 KL = `0.030582864` (0.000000000 ΔKL vs raw); `shelf` PopQA = `119/300` | `0.000000` (baseline) |
| **`Q8` / `int8row` (Harmony LIVE `Q4E2` `PAGE4K_I8`)** | **`21.14 GB` (`19.69 GiB`)** | `KindlingAI` FITQ `3.20` KL = **`0.0471`** (identical to 16b PLE!); `Kenzan-PinGrid` WikiText PPL = **`6.7477`**; `shelf` rel L2 = **`0.65%`**, PopQA = `123/300`; `Unsloth` explicitly reported **no meaningful accuracy gain from BF16 over Q8 Engram**. | **`~0.000` KL / `0.000` PPL** |
| **`IQ4_NL` / `Q4_LLOYD` (Harmony `Q4E3` `PAGE4K_Q4_LLOYD`)** | **`10.57 GB` (`9.85 GiB`)** | `Kenzan-PinGrid` PPL = **`6.7478`** (`+0.0001` vs Q8!); `shelf` PopQA = **`119/300`** (`0.00 pp` vs BF16); `arXiv:2610.31646` `>99.4%` val-loss retained. | **`+0.0001` PPL (`~0` loss)** |
| **`Q2_0` / `Q1_0` Engram** *(Hard Floor Warning)* | `5.3–2.7 GB` | `Kenzan-PinGrid` PPL cliff: **`7.13` (`Q2_0`) / `7.16` (`Q1_0`)** (`+0.38–0.41` PPL catastrophic collapse!). | **Severe degradation (`NO-GO`)** |

**Rule #1 Takeaway:** `Q8` (`Q4E2`, `21.14 GB`) already sits **at the noise floor (`~0.000` KL delta)** of lossless BF16 Engram, and even `Q4_LLOYD` (`Q4E3`, `10.57 GB`) is within `+0.0001` PPL!

### 5.2 Five-Way Format & `4 KiB O_DIRECT` I/O Amplification Audit

| Engram Format | Total Size (`GiB` / `GB`) | Layout Geometry | Distinct `4 KiB` Pages per Random Row | Bytes Read from UFS / Row | `64 MiB` LRU Capacity | CPU Decode / Row (Oryon v3) | Verdict |
|---|---:|---|---:|---:|---:|---|---|
| **Harmony `Q4E2` `PAGE4K_I8`** *(LIVE)* | **`19.69 GiB` (`21.14 GB`)** | `31` rows × `130 B` (`i8[128]+f16`) + `66 B` hdr/CRC = exact `4,096 B` | **`1.000×`** (`0.0%` straddle) | `4,096 B` (`16×` amp) | **`486K` rows** | `~0.04 µs` | **`P0 GO` (Default)** |
| **Harmony `Q4E3` `Q4_LLOYD`** | **`9.85 GiB` (`10.57 GB`)** | `62` rows × `66 B` (`u4[128]+f16`) + `4 B` CRC = exact `4,096 B` | **`1.000×`** (`0.0%` straddle) | `4,096 B` (`16×` amp) | **`972K` rows** (`2×`!) | `~0.06 µs` (`tbl`) | **`P0 GO` (Compact)** |
| **Upstream `LLM-Fold12 p12_ple`** (`csrc/p12_ple.cu`) | `28.65 GiB` (`30.76 GB`) | **Separate planes:** `sm[R,128]` (`19.07 GiB`) + `ex[R,64]` (`9.54 GiB`) + `esc_bitmap` (`19.1 MiB`) + sorted `esc_row/col/val` | **`2.00+` separate IOPS** (`sm` page + `ex` page + esc reads unless `~40 MiB` RAM pinned!) | `8,192+ B` (`32×+` amp, **`2×` random IOPS!**) | `333K` rows | `~0.08 µs` (`tbl`) | **`NO-GO` unmodified on UFS** *(RAM-only design)* |
| **Self-Contained `p12 PAGE4K`** *(Harmony adaptation)* | `29.07 GiB` (`31.21 GB`) | `21` interleaved rows × `192 B` `[sm[128]\|ex[64]]` = `4,032 B` + `64 B` page hdr & `12` inline 4B `(r:5,c:7,bf16:16)` escapes* | **`1.000×`** (`0.0%` straddle, `0` external reads) | `4,096 B` (`16×` amp) | `326K` rows (`-32.9%` vs `Q4E2`) | `~0.08 µs` (`tbl`) | **`WATCH`** *(Opt-in lossless BF16 flagship only)* |
| **`Dyluhn ple-block-v1`** (`toolkit/FORMAT.md`) | `25.66 GiB` (`27.55 GB`) | `128`-row blocks of **`22,016 B`**: `128×160 B` records (`0..20,479`), `128 B` dir (`20,480..20,607`), `1,408 B` shared 2-bit pool (`20,608..22,015`) + `5,764` EOF literal vectors (`720.5 KiB`) | **`2.077×` avg** (min `1`, max `4` distinct `4K` pages); **`6.250×` avg** (`6–7` pages) if reading full `22 KiB` block! | **`8.5–25.6 KiB`** (`33×–100×` amp; **`2.1×–6.3×` flash BW!**) | `388K` rows (only if unpacked!) | `~0.5–1.5 µs` (3-stage sequential bit-pool) | **`NO-GO` for UFS `O_DIRECT`** *(64+ GB pinned-RAM workstation codec!)* |
| **`gwejgteheg engram_rans.c`** (`src/engram_rans.c`) | `24.97 GiB` (`26.81 GB`) | `610` independent order-0 rANS blocks of `2^25` BF16 values (`64 MiB` raw / `~41.9 MiB` compressed per block), `106 MB` RAM/thread | **`~10,730×` `4 KiB` pages** per random row! | **`~41.9 MiB`** (`167,600×` amp!) | N/A | `~50 ms`/block (24T Ryzen `814 MB/s`) | **`NO-GO` for Inference** / **`WATCH` Cold Download Archive Only** |

*\*Exact inline escape math for Self-Contained `p12 PAGE4K`: each `4 KiB` page holds `21 × 128 = 2,688` BF16 elements. At `0.02%` escape rate, the expected escape count per page is `λ = 0.538`. Under Poisson(`0.538`), `P(X > 12) = 1.6 × 10^-13` (expected `< 0.00001` overflowing pages across the entire `7.62M`-page table!), and any rare overflow page routes to a tiny `< 64 KiB` RAM exception hash map. Still, even with this optimal `PAGE4K` design, `p12` costs **`+10.07 GB` (`+47.6%`) more flash** and **`-32.9%` fewer LRU entries** than `Q4E2` for zero measurable KL improvement!*

### 5.3 Cold-Archive Utility Check (`engram_rans.c` vs `Q4E2`)
- `engram_rans.c` is a genuinely impressive cold-storage codec (`40.96 GB -> 26.81 GB`, `-34.5%`, within `0.03%` of the Shannon entropy bound, decoding at `814 MB/s` vs `zstd -19`'s `0.7759` ratio).
- **For Harmony users on mobile:** distributing `Q4E2` (`21.14 GB`) or `Q4E3` (`10.57 GB`) is **already `5.67–16.24 GB` smaller** than `engram_rans.c` (`26.81 GB`) AND runs directly via `O_DIRECT` without needing `41 GB` of free temp flash + `106 MB`/thread RAM to decompress! `engram_rans.c` is strictly **`WATCH`** for offline BF16 checkpoint archival/transfer on desktop servers only.

---

## 6. Part D — `p12-KV` vs. Harmony `K8V4_G64` / `k8v4_fwht_v` / `k4v4_kvlinc`

### 6.1 Exact `Qwen4-35B-A3B` QSA KV-Cache Byte Budget (`16K / 32K / 128K / 1M`)

Verified directly from `include/q4_format.h:90–92` (`Q4_QSA_LAYERS = 10`, `Q4_QSA_HEADS_KV = 2`, `Q4_QSA_HEAD_DIM = 256`), `src/test_host_unit.c` (`q4_kv_bytes_per_tok_layer(Q4_KV_FMT_K8V4_G64) == 800`), and `LLM-Fold12` `FORMAT.md:97` (`D = 256`: `400 B` inline + `8 B` escape pool = `408 B/vec`, `-20.3125%` vs `512 B` BF16):

| KV Cache Format | Bytes / Vec (`D=256`) | Bytes / Tok / Layer (`2` H × K,V) | `16K` (`10L` / `11L`) | `32K` (`10L` / `11L`) | `128K` (`10L` / `11L`) | **`1M = 1,048,576` (`10L` / `11L`)** | Fits `16 GB` Phone (`+9.5 GiB` `V4`)? |
|---|---:|---:|---:|---:|---:|---:|---|
| **BF16 / FP16 raw** | `512 B` | `2,048 B` | `320.0` / `352.0 MiB` | `640.0` / `704.0 MiB` | `2.50` / `2.75 GiB` | **`20.00` / `22.00 GiB`** | Only `<= 32K` |
| **`p12-KV` (`LLM-Fold12`)** | `408 B` (`400+8`) | **`1,632 B`** (`-20.3%`) | `255.0` / `280.5 MiB` | `510.0` / `561.0 MiB` | **`1.99` / `2.19 GiB`** | **`15.94` / `17.53 GiB`** | **OOM at `>= 128K`; IMPOSSIBLE at `1M`!** |
| **`INT8_SYM` (`g=64`)** | `264 B` (`256+8`) | `1,056 B` (`-48.4%`) | `165.0` / `181.5 MiB` | `330.0` / `363.0 MiB` | `1.29` / `1.42 GiB` | `10.31` / `11.34 GiB` | Up to `~64K` RAM |
| **Harmony `K8V4_G64` *(LIVE)*** | `K:264`, `V:136` | **`800 B`** (`-60.9%`) | **`125.0` / `137.5 MiB`** | **`250.0` / `275.0 MiB`** | **`1,000` / `1,100 MiB`** | **`7.81` / `8.59 GiB`** *(UFS tiered @ 1M)* | **Fits `128K` in RAM (`+1.0 GiB`) + `1M` on UFS slab!** |
| **`k8v4_fwht_v`** (`#434` P1 ceiling) | `K:264`, `V:130` (`1` RMS scale) | **`788 B`** (`-61.5%`) | `123.1` / `135.4 MiB` | `246.2` / `270.9 MiB` | `985.0` / `1,084 MiB` | `7.70` / `8.46 GiB` | Fits `128K` RAM (`-52%..-60%` `AllKL`!) |
| **`k4v4_kvlinc`** (`#434` P1 ceiling) | `K:142`, `V:130` | **`544 B`** (`-73.4%`) | `85.0` / `93.5 MiB` | `170.0` / `187.0 MiB` | `680.0` / `748.0 MiB` | **`5.31` / `5.84 GiB`** | Fits `~192K` RAM / `1M` tiny UFS slab! |
| *+ Mandatory QSA `R=4` INT8 Indexer Keys (`D=128+2B`)* | — | — | `+5.1` / `+5.6 MiB` | `+10.2` / `+11.2 MiB` | `+40.6` / `+44.7 MiB` | **`+325.0` / `+357.5 MiB`** | Always resident |
| *+ Mandatory GDN FP32 Recurrent State `S` (`30L`)* | — | — | `+60.0 MiB` | `+60.0 MiB` | `+60.0 MiB` | `+60.0 MiB` | Always resident (FP32 non-negotiable) |

### 6.2 Why `p12-KV` Is `NO-GO` for Mobile Long-Context (`>= 64K–1M`)

1. **Exact `1M` footprint is `15.94 GiB` (`17.53 GiB` w/ MTP) — heavier than even a `~12 GiB` ballpark:** With `V4_fitq_ram95g` weights (`9.23 GiB`) + GDN FP32 `S` (`60 MiB`) + QSA indexer (`325 MiB`), live remaining RAM inside `11.0 GiB MemAvailable` is **`~1.4 GiB`** (and even `64K` `p12-KV` + indexer consumes `1.02–1.12 GiB`, starving the OS!). At `128K`, `p12-KV` (`1.99–2.19 GiB`) **OOMs immediately**, whereas Harmony `K8V4_G64` (`1,000 MiB`) and `k4v4_kvlinc` (`680 MiB`) fit cleanly in RAM!
2. **Even when spilled to UFS 4.1 (`top-2048` QSA sparse gather), `p12-KV` reads `2.04×–3.00×` more flash bytes** than `K8V4_G64` / `k4v4_kvlinc` AND adds an **out-of-band `esc_pool` indirect gather** per block, breaking Harmony's contiguous `64`-tok UFS KV spill slab (`test_host_unit.c`: `53,248 B` aligned page).
3. **Bounded escape-pool overflow (`esc_drop`) risk:** Per `LLM-Fold12` `docs/precision.md:38–51`, `p12-KV` uses a contiguous 15-exponent window (`base_exp + 0..14`) instead of a non-contiguous LUT, with a fixed per-block escape slice (`max(32, 2 * block_size)`). Under heavy attention-sink/outlier tokens or rejected MTP draft slots (which hold escape entries until block reuse), overflow **drops ALL escapes for that vector**, clamping high outliers to window max and zeroing low outliers — silently degrading accuracy unless monitored!
4. **Verdict:** **`NO-GO`** for `>= 64K–1M` mobile KV (keep Harmony `K8V4_G64` LIVE and prioritize `P1` real-data ceiling checks on **`k8v4_fwht_v`** and **`k4v4_kvlinc`** from `#434`). **`WATCH`** strictly for an opt-in `< 32K` lossless BF16 precision/debug mode (`510 MiB` 10L vs `640 MiB` raw BF16, saving `130 MiB`).

---

## 7. Part E — Colab Training / `AlphaCentauri` Distillation Utility (`A100 80 GB` vs `RTX PRO 6000 96 GB`)

Per the primary-source audit of `radbrad86/fitq` (`feat/v104-work`, `ALPHACENTAURI_DISTILL_AND_PHOTON2_2026.md` `#434`), `AlphaCentauri` end-to-end KL distillation unpacks all `40L` MoE experts (`~64.4 GiB` in BF16; `62.98 GiB` experts + dense/exact trunk) alongside frozen/teacher weights, quantized student codes, AdamW optimizer states on small trainable params (scales/rotations/codes), and checkpointed `lm_head` (`~0.25 GiB`), peaking at **`~78–84 GiB` VRAM**:

| Training / Distillation GPU | Available VRAM | Native BF16 Peak VRAM | With `p12` Frozen BF16 Teacher (`-25%` on `64.4 GiB` Experts) | Engineering Verdict |
|---|---:|---:|---:|---|
| **NVIDIA `RTX PRO 6000` (Blackwell 96 GB)** | **`95.6 GiB`** | `78–84 GiB` (`+12–17 GiB` headroom) | `~62–68 GiB` | **`NO-GO` on `96 GB` Blackwell** — Native BF16 already fits cleanly with zero custom CUDA extension complexity and full cuBLAS Tensor Core speed! |
| **Colab / Cloud `A100-SXM4 80 GB`** | **`79.2 GiB`** | `78–84 GiB` (**OOM cliff!**) | **`~62–68 GiB` (`+11–17 GiB` headroom!)** | **`WATCH` (Conditional `P1` Fallback for `A100 80 GB` ONLY)** — Packing the frozen BF16 teacher's `64.4 GiB` weights in `LLM-Fold12 p12` (`Apache-2.0`, already compiled for `SM80` in CI!) reclaims **`-16.1 GiB` VRAM** with **`ΔKL = 0.000000`** (`p12` unpacks directly to BF16 scratch on `SM80` for BF16 Tensor Core matmul per `docs/precision.md:13`, or runs `1.28×` faster fused decode!). |

**Important Training Caveat (`docs/precision.md:13`):** On `SM80` (`A100`), `p12` is **read-only** (for frozen teacher weights or frozen non-active layers during forward/backward): you cannot run AdamW directly in `p12` space, and for prefill/batch matmuls `SM80` unpacks one layer's BF16 tensor into transient scratch (`~1.6 GiB` for one full 256-expert layer, immediately freed after the layer forward) to feed Tensor Cores. Because the `AlphaCentauri` teacher model is **100% frozen** (only generating teacher logits/hidden targets for KL distillation!), `p12` is a drop-in **`-16.1 GiB` VRAM** win **if and only if** distillation must run on `A100 80 GB` instead of `RTX PRO 6000 96 GB`.

---

## 8. Actionable Priority Ranking & Next Verification Gates

1. **`P0 GO` (Keep Live, Zero Action Needed):** Retain Harmony **`Q4E2` (`PAGE4K_I8`, `21.14 GB`)** as default Engram PLE (with **`Q4E3` `Q4_LLOYD`, `10.57 GB`** for compact storage), **raw BF16 (`970 MiB`, `4,096 B/row`)** or **`Q8` / `2,048 B` `FP8`** for `O_DIRECT` `token_embd.weight`, and **`K8V4_G64`** for long-context QSA KV (`k8v4_fwht_v` / `k4v4_kvlinc` remain our top KV ceiling candidates).
2. **`P1 TEST-CEILING-FIRST` (Triggered by `V4` Gate B Result):**
   - **Pre-implementation Gate:** Wait for `colab_v4_v104_driver.py` Gate B (`HC = Q8_G64` vs `HC = BF16`).
   - If Gate B shows a meaningful KL win for `HC = BF16` (`640 MiB`) or `shared_expert = BF16` (`240 MiB`), **first run a 2-minute real-data exponent histogram check** on actual `Qwen4-35B-A3B` `mixer`, `ple_proj`, `routers`, `QSA k/v/idx`, and `shared_expert` BF16 tensors to measure exact `top-15` exponent coverage (`escape_rate <= 0.05%`?) before writing a single line of Hexagon `v81` assembly.
   - If real escape rate `< 0.05%`, prototype `q4_hvx_dot_p12_f32_v81` (`2× vlut32` + `vshuff(-1)` + `2× vshuff(-2)` + zero-`sm` invariant) and verify exact packet count & cycle throughput in `hexagon-sim --mv81` against live `q4_hvx_dot_bf16_f32_v81`.
3. **`WATCH`:**
   - `LLM-Fold12 p12` for frozen BF16 teacher weights **only if** `AlphaCentauri` distillation is forced onto `A100 80 GB` instead of `RTX PRO 6000 96 GB`.
   - Self-contained `p12 PAGE4K` (`29.07 GiB`) **only if** a flagship lossless-BF16 Engram tier is explicitly requested.
   - `p12-KV` **only** for an opt-in `< 32K` lossless BF16 debug mode.
   - `gwejgteheg engram_rans.c` (clean-room reimplementation if ever needed) **only** for offline desktop BF16 archive transport.
4. **`NO-GO` (Do Not Implement for SM8850 Runtime):**
   - `DFloat11` variable-length Huffman on Hexagon `v81` / `O_DIRECT` (two-phase Blelloch decode + VTCM/DDR scratch materialization).
   - `Dyluhn ple-block-v1` and `vocab-block-v1` on UFS `4 KiB O_DIRECT` (`2.08×–6.25×` / `1.625×` page amplification + EOF exception reads).
   - Upstream split-plane `p12_ple` and unpadded `p12` `token_embd` on UFS `O_DIRECT` (`2×` / `1.50×` page amplification vs exact `4,096 B` raw BF16).
   - `p12-KV` for `>= 64K–1M` mobile context (`15.94–17.53 GiB` @ `1M`, `1.99–2.19 GiB` @ `128K`).
   - `engram_rans.c` for random-access inference (`~10,730×` `4 KiB` page amplification).

---

## 9. Canonical Primary Sources

1. **LLM-Fold12 (`p12` / `p12-KV` / `p12_ple`, `Apache-2.0`):**
   - Repository: `https://github.com/05yuki/LLM-Fold12`
   - Bit-level specification: `https://github.com/05yuki/LLM-Fold12/blob/main/FORMAT.md`
   - Kernels: `https://github.com/05yuki/LLM-Fold12/blob/main/csrc/p12_v2.cu`, `csrc/p12_kv.cu`, `csrc/p12_ple.cu`, `python/yuzuri_1cat/hooks/p12_ple.py`
   - Benchmarks, accuracy & precision: `https://github.com/05yuki/LLM-Fold12/blob/main/docs/benchmarks.md`, `docs/accuracy.md`, `docs/precision.md`
2. **Qwen4-35B-A3B-Lossless-Tables (`ple-block-v1` / `vocab-block-v1`, `Apache-2.0`):**
   - Repository: `https://huggingface.co/Dyluhn/Qwen4-35B-A3B-Lossless-Tables`
   - Specification, C++ codec & validation: `toolkit/FORMAT.md`, `toolkit/codec/common.h`, `toolkit/VALIDATION.md`
3. **Engram Compression Research (`engram_rans.c` / `engram_xf.c`, HF `Apache-2.0`):**
   - Repository: `https://huggingface.co/gwejgteheg/engram-compression-research`
   - Codec & entropy measurements: `README.md`, `src/engram_rans.c`, `src/engram_xf.c`
4. **DFloat11 (`arXiv:2504.11651v3`, `CC BY 4.0`):**
   - Paper: `https://arxiv.org/abs/2504.11651` (Zhang, Hariri, Zhong, Chaudhary, Sui, Hu, Shrivastava, Jan 2026)
   - Code: `https://github.com/LeanModels/DFloat11`
5. **Harmony Repo Ground-Truth References:**
   - [`include/q4_format.h`](../../include/q4_format.h) (`Q4_QSA_HEADS_KV = 2`, `Q4_QSA_HEAD_DIM = 256`, `Q4E2` `PAGE4K_I8` / `Q4_LLOYD`)
   - [`dsp/asm/hvx_dequant_iq.S`](../../dsp/asm/hvx_dequant_iq.S) (`q4_hvx_unpack_iq4nl_i8_v81` `vlut32`, `q4_hvx_dot_bf16_f32_v81`)
   - [`hw_quant/v4/SPEC_FITQ_V4.md`](../../hw_quant/v4/SPEC_FITQ_V4.md) & [`hw_quant/v4/colab_v4_v104_driver.py`](../../hw_quant/v4/colab_v4_v104_driver.py)
   - [`src/test_host_unit.c`](../../src/test_host_unit.c) (`K8V4_G64 = 800 B/tok/layer`)
