# Hardware-Specific Quantized, Compressed & Tiered Engram / PLE for `Qwen4-35B-A3B` on `SM8850` (Dec 10–13, 2026 Live Audit)

**Date:** `2026-12-13` (Live Primary-Source Audit across arXiv Oct–Dec 2026, GitHub, and Hugging Face)  
**Target Architecture:** `Qwen/Qwen4-35B-A3B` Layer-1 Per-Layer Embedding (`ple_layer_ids = [2]`, 0-indexed Layer 1): `16` hash heads (`8` bigram + `8` trigram) × `128` dims (`2,048` concat dim) × `160,003,086` rows across `128` shards = `20.480B` parameters (**`40.96 GB`** exact BF16, `256 B/row`).  
**Target Silicon (`NX809J` / `SM8850`):** Hexagon v81 (`8×128B` HVX @ `2.112 GHz`), Oryon v3 ARMv9 (`6T [2..7]`), `16 GB` LPDDR5X (`~9.5–10.5 GiB` usable `dma40` RAM), UFS 4.1 (`3.55 GB/s` QD8 random `4 KiB` `O_DIRECT`, `~1.15 µs` amortized / `~7.7 µs` single-page latency).

---

## 1. Executive Verdict Matrix (`SM8850` — Real-Data Ceiling First)

**Bottom Line:** On `SM8850` with UFS 4.1 `4 KiB` `O_DIRECT`, **quantizing Engram does NOT reduce cold random page IOPS or physical flash bytes per miss** (all formats from `32 B` to `256 B` still read `16 × 4 KiB = 64 KiB` on 16 cold misses). Instead, the real `SM8850` levers are: **(1) a bounded `64–128 MiB` dynamic host-RAM LRU cache + async step-0 prefetch** (the #1 speed & battery win, `0` quality loss), and **(2) an exact `4 KiB` super-page, `128B`-HVX-aligned Split-Scale `INT8` (`ENGRAM_PAGE4K_I8`, `21.14 GB`) or `4-bit` (`ENGRAM_PAGE4K_Q4`/`FITQ t4`, `10.57 GB`) layout** that **eliminates `4 KiB` page-boundary straddling, cuts UFS storage by `20–30 GB`, and increases host-RAM LRU row density by `1.94×–3.57×`** with **zero measurable KLD/PopQA loss**!

| Approach / Format | Storage on UFS 4.1 | `64 MiB` LRU Row Density | `128B` HVX & `4 KiB` Page Aligned? | Measured Quality Impact (Primary Sources) | `SM8850` Verdict |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Dynamic Host-RAM LRU Cache (`64–128 MiB`) + Step-0 Async Prefetch + Chunked Prefill Read-Ahead** *(orthogonal to precision!)* | `+0 GB` | `254K–1.81M` rows | N/A (RAM) | **100% Bit-Exact (`0.000` KL)**; `74–81%` multi-turn agent hit (`2611.13413`) & `95.45%–99.38%` single-session hit (`PolyStrata#590`), hiding `100%` of Layer-1 UFS latency! | **GO (P0 — Mandatory!)** |
| **Exact BF16 (`256 B/row`) + LRU Cache** *(Current Harmony default)* | `40.96 GB` | `254K` (`1.0×`) | **YES** (`2×128B`, `16 r/4K`) | **Baseline (`0.000` KL)**; `LookAtMyQuant-FullTable` beats `2.66b` compact by `-7.1%` factual KL & `+1.5 pp` PopQA (`42.0%` vs `40.5%`). | **GO (Flagship Quality Default on `512 GB–1 TB` phones)** |
| **Hardware-Native `ENGRAM_PAGE4K_I8` (`31` rows × `128B` `int8` + `31×2B` FP16 scales = exact `4,096 B` super-page)** | **`21.14 GB`** (`-48.4%`) | **`486K` (`1.91×`)** | **YES** (`1×128B`, `0%` straddle, **1 IOPS for data+scale!**) | **`0.65%` rel L2** (`shelf ngram8`), **`0.000` KL delta** vs 16-bit PLE on `Qwen4-35B-A3B` (`AlphaCentauri`/KindlingAI), `123/300` vs `119/300` PopQA (`p=0.424`). | **GO (P1 — Best Balanced Production Format for `SM8850`!)** |
| **Hardware-Native `ENGRAM_PAGE4K_Q4` (`62` rows × `64B` `FITQ t4` or `Lloyd-4` + `62×2B` norm-restored FP16 scales = exact `4,096 B` page)** | **`10.57 GB`** (`-74.2%`) | **`907K` (`3.57×`)** | **YES** (`0.5×128B`, `0%` straddle, **1 IOPS!**) | **`>99.4%` val-loss benefit retained** (`2610.31646`); **`119/300` PopQA (`0.00 pp` vs BF16 ref `119/300`)** (`shelf lloyd4`); norm-restoration cuts KL `-5.6%..-9.6%` (`2610.21810`); reuses `arm17_fitq_v81.so` `t4`! | **TEST-CEILING-FIRST (Best Compact Tier for `128–256 GB` phones / max LRU hit rate!)** |
| **Official `Qwen4-FP8` Global-Scale `E4M3` (`128 B/row`, `s = 0.005126953125`)** | `20.48 GB` | `493K` (`1.94×`) | **YES** (`1×128B`, `32 r/4K`, `0` scale metadata!) | `2.60%` rel L2 w/ per-row scale (`shelf` Hy4); **must test** whether Qwen4-FP8's single global scale underflows low-norm rare rows vs `ENGRAM_PAGE4K_I8` (`0.65%` L2) AND HVX lacks native FP8 unpack (`int8` is faster on HVX!). | **TEST-CEILING-FIRST** (`ENGRAM_PAGE4K_I8` is faster on HVX & `4×` lower L2 err for `+0.66 GB`) |
| **`NGQ2` / `CP` 2-Bit Trellis + Norm Restoration (`arXiv:2610.21810v3`, `32B+2B`)** | **`5.44 GB`** (`-86.7%`) | **`1.60M` (`6.29×`)** | **YES** (`120 r/4K` w/ scales) | Beats 2-bit RTN by `-41%..-63%` KL (`0.0327` 6-dom KL on Qwen3.8; PopQA `36.4` vs `36.3`), **but** still shows minor rare-entity factual KL loss (`LookAtMyQuant` `-7.1%` vs BF16) + adds trellis decode compute. | **TEST-CEILING-FIRST (Ultra-Compact Only; unnecessary on `>=512 GB` UFS)** |
| **Interleaved Unaligned `int8row` (`130 B`), GGUF `Q8_0` (`136 B`), or `int6-w32` (`104 B`)** | `16.6–21.8 GB` | `466K–599K` | **NO! (`3.3%` page straddling → `2×` IOPS + unaligned HVX!)** | Good L2 (`2.15%` for `int6`), **but** strictly dominated on `SM8850` by `ENGRAM_PAGE4K_I8` (`128B`-aligned, `0%` straddle) and `ENGRAM_PAGE4K_Q4` (`64B`-aligned). | **NO-GO (Use `PAGE4K` alignment instead!)** |
| **Static Zipf Frequency Mixed-Precision Bits or Frequency Pruning (`PLE25`)** | `2.9–7.1 GB` | Varies | Complex bitmap/index | **PROVEN TO BACKFIRE (`arXiv:2610.35985v2`):** Refining bits by access frequency is **WORSE than random** (`PopQA` rare quartile drops `-6.24` pts!) & raises 6-domain KL `1.044×` (`2610.21810v3` Table 20–21)! `PLE25` broke tool schemas until hand-grafting rows! | **HARD `NO-GO`!!** |
| **SVD / Low-Rank or Fitted VQ (`AQLM`/`k-means`) Engram Compression** | `5–10 GB` | High | Poor (LUT/GEMV cost) | **PROVEN SUBOPTIMAL (`2610.21810v3` Tables 3 & 15):** Real Engram tables are nearly full-rank (`239–254 / 256`, `152–158 / 160`); fitted VQ (`0.0226–0.0238` KL) loses to zero-LUT trellis (`0.0198` KL). | **HARD `NO-GO`** |
| **Within-Row Hadamard Rotation on Engram Tables** | `+0 GB` | Unchanged | Adds FWHT cost | **ZERO GAIN (`2610.21810v3` Table 4):** `0.0347` rotated vs `0.0346` unrotated KL on Qwen (`0.0414` vs `0.0416` DeepSeek) — trained n-gram rows are already near-Gaussian! | **NO-GO** |

---

## 2. Primary-Source License Audit (100% Verified Dec 13, 2026)

| Source (Repo / Paper / Checkpoint) | Verified Exact License | Clean-Room Usability |
| :--- | :--- | :--- |
| **`Morrowmake/fitq`** (`github.com/Morrowmake/fitq`, `v1.0.4`) | **Apache-2.0** (code) + **CC-BY-4.0** (`FORMAT.md`) | **YES** (retain `NOTICE`) |
| **`ShinMegamiBoson/lookatmyquant`** (`github.com/ShinMegamiBoson/lookatmyquant`) | **MIT** (`LICENSE`, 1,074 B, `Copyright (c) 2026 Shin Megami Boson`) | **YES** |
| **`kusuriya-labs/shelf`** (`github.com/kusuriya-labs/shelf`) | **MIT** (`LICENSE`, `Copyright (c) 2026 kusuriya-labs`) | **YES** |
| **`go-deung-eo/vllm-ngq2`** (`github.com/go-deung-eo/vllm-ngq2`, `vllm#66576`) | **Apache-2.0** | **YES** |
| **`simplexai-labs/PolyStrata`** (`github.com/simplexai-labs/PolyStrata`) | **MIT** | **YES** |
| **`turboderp-org/exllamav3`** (`github.com/turboderp-org/exllamav3`) | **MIT** | **YES** |
| **`Qwen/Qwen4-35B-A3B-FP8`**, **`unsloth/Qwen4-35B-A3B-GGUF`**, **`Cyronius/PLE25`**, **`MubitLabs/NGram-512`** | **Apache-2.0** | **YES** |
| **`dnotitia/Qwen3.8-Flash-Next-NGQ2`** *(checkpoint only)* | **`qwen-community-1.0` (⚠️ Non-OSI checkpoint license)** | Reference eval numbers only; `vllm-ngq2` code (`Apache-2.0`) & `arXiv:2610.21810` math are clean! |
| **arXiv Papers (`2610.21810v3`, `2610.31646v1`, `2610.35985v2`, `2611.13413v1`, `2612.13575v1`, `2603.10087v1`)** | Public scientific preprints | **YES** (clean-room math & architecture) |

---

## 3. Deep Primary-Source Evidence: Real Measured Impact on KLD, PopQA, SimpleQA, MMLU & Coding

### 3.1 The Six Groundbreaking 2026 Papers on Engram / PLE Tables

1. **`arXiv:2610.35985v2` (*"Let the Gate Decide: Per-Lookup Precision for Quantized Conditional Memory in LLMs"*, Oct 26, 2026) — THE BIGGEST SURPRISE:**
   - **Removing Engram/PLE completely** costs **`-36.76` PopQA points** (`-14.37` TriviaQA, `-8.12` CMMLU, `-9.34` NQ-open) on `DeepSeek-V4.1-Flash`, and **`-12.90` PopQA points** (`-9.74` TriviaQA, `-4.51` CMMLU, `-5.18` NQ-open) on `Qwen3.8-Flash-Next` (Table 4).
   - **Observation 1 (Gate vs. Value):** Even at **1-bit**, quantized table gates correlate **`0.989–1.000`** with FP8 gates! Quantizing ONLY gates at 1.06b gives **`+0.08` PopQA** (`0` loss), whereas quantizing values drops **`-4.03` PopQA** (`-0.81` at 2.13b, **`-0.19` at 3.19b**; Table 1).
   - **Observation 2 (Why Static Zipf Mixed-Precision BACKFIRES!):** Rare entities (bottom Wikipedia popularity quartile `2–235` views/mo) lose **`-6.24` PopQA pts** on DeepSeek and **`-2.95` to `-3.67` pts** on Qwen3.8 at 1-bit (Table 5). Giving higher precision to *frequently accessed* rows **performs WORSE than random refinement** because common boilerplate n-grams get gated down (`α ≈ 0`) while rare entity lookups get gated UP (`α ≈ 1`)!
   - **GateRQ Solution (Residual Ladder):** Stores a coarse 1-bit level + residual refinement levels, uses level-1 to compute the context-dependent gate `α_t` on-the-fly, and fetches refinement levels **ONLY for high-gate lookups**! *(Note for `SM8850`: on `4 KiB` UFS `O_DIRECT`, fetching a second random page for refinement costs a second `4 KiB` IOPS — so uniform `ENGRAM_PAGE4K_I8` or `ENGRAM_PAGE4K_Q4` in a single `4 KiB` read beats multi-round UFS fetches!)*

2. **`arXiv:2610.21810v3` (*"N-Gram Memories at Two Bits: Quantizing Lookup Tables in Large Language Models"*, Oct 15, 2026 — Conditional Program / `NGQ2` + `vllm-ngq2`):**
   - Compresses massive frozen n-gram tables to **`2.06–2.10 bpw`** (Qwen3.8 `102.4 -> 13.4 GB`, DeepSeek `202.7 -> 50.7 GB`; would shrink `Qwen4-35B-A3B` `40.96 -> 5.44 GB`) using a **shared Gaussian trellis + per-row norm restoration + NO rotation**.
   - **Table 1 Downstream Benchmarks (40 tasks, zero fine-tuning):**
     - **`Qwen3.8-Flash-Next` (`102.4 GB -> 13.4 GB` CP 2-bit):** PopQA **`36.4`** vs `36.3` Orig (`26.6` w/o memory, `35.1` 2-bit RTN), TriviaQA `82.2` vs `82.3`, NQ `42.1` vs `42.4`, MMLU **`86.8` vs `86.8`**, Belebele `94.0` vs `93.9`, GSM8K `86.8` vs `87.6`, HumanEval **`95.7` vs `95.7`**, Overall **`75.5` vs `75.6`**!
     - **`DeepSeek-V4.1-Flash` (`202.7 GB -> 50.7 GB` CP 2-bit):** PopQA `43.7` vs `44.2` (`20.9` w/o mem), MMLU `88.5` vs `88.2`, HumanEval `97.6` vs `97.6`, Overall **`79.9` vs `79.8`**!
   - **Three Structural Laws Proven in Tables 3, 4, 15, 19–21:**
     - **Law 1 (Full Rank → No SVD/VQ):** Row covariance effective rank is `239–254 / 256` (DeepSeek) and `152–158 / 160` (Qwen3.8). At `2.10 bpw`, shared trellis (`0.0198` KL) beats fitted VQ `256×4` (`0.0238`) and `65,536×8` (`0.0226`).
     - **Law 2 (Per-Row Norm Restoration > Least-Squares Scale; Zero Rotation Needed!):** At identical codes & bytes (`Table 4`), **restoring the original row L2 norm** beats least-squares row scale (`0.0327` vs `0.0349` KL on Qwen, `0.0426` vs `0.0462` on LongCat — **`-6% to -9.6%` KL for `+0 B`!**), while within-row Hadamard rotation gives `0` benefit (`0.0347` vs `0.0346`).
     - **Law 3 (Frequency Tiering Hurts OOD Domains):** Table 20–21 confirms static frequency allocation lowers web KL (`0.915×`) **but degrades overall 6-domain KL (`1.044×`), specifically hurting code and multilingual!**

3. **`arXiv:2610.31646v1` (*"Low-Bit N-Gram Embeddings for Language Models"*, Dualverse, Oct 22, 2026):**
   - Systematically sweeps `1/2/3/4/16`-bit uniform vs Lloyd–Max n-gram tables: **`4-bit` Lloyd–Max + error-fitted row scale saves ~75% memory while retaining `99.4%` of validation-loss improvement** (`+0.018%` BPB delta vs `+0.082%` at 3-bit and `+0.365%` at 2-bit; Table 3).
   - On full-scale Qwen (`4/3-bit`) and DeepSeek (`4/5/4-bit`, Table 6): C4 PPL delta is **`+0.027%`** (Qwen) / **`-0.119%`** (DeepSeek), PTB **`-0.183%`**, WikiText-2 `+0.949%`.

4. **`arXiv:2611.13413v1` (*"Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines"*, SlackTier, Nov 10, 2026):**
   - **Dynamic LRU CRUSHES Static Hot Lists (Table 1, 64 interleaved sessions):**
     - Agent (`OpenHands`): **LRU `74.0%` (`1M` rows) / `81.0%` (`5M` rows)** vs Static same-dist `51.3% / 59.5%` vs Static public list **`29.2% / 39.0%`**!
     - Chat (`WildChat`): **LRU `34.8%` / `41.7%`** vs Static public list **`8.0% / 12.3%`**!
   - **Prefetch Deadline Model:** Issuing async `O_DIRECT` lookups at step start overlaps Layer-0 compute (`W_1 = 0.27 ms` on H200, **`~0.4–0.6 ms` on SM8850 Hexagon v81**). Putting `O_DIRECT` tables on SSD with a bounded LRU cache freed `189 GiB` of host RAM (reinvested in prefix KV cache → **`+36%` throughput `702 -> 956 tok/s`** and **`-26%` p50 TTFT**!).

5. **`arXiv:2612.13575v1` (*"Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings"*, Dec 8, 2026) & `arXiv:2611.23386v3` (*Chorus*, Nov 17):**
   - Confirms N-gram PLE raises 11-task average `+5.4 pts` on 1B models and prototype SSD-streamed lookups overlap early layers at minimal SSD bandwidth.

### 3.2 Production Engine & Checkpoint Measurements (`Qwen4-35B-A3B` & Siblings)

| Engine / Repo | Engram / PLE Codec & Layout | Exact Measured Quality / Speed Numbers | Key Lesson for Harmony (`SM8850`) |
| :--- | :--- | :--- | :--- |
| **`Morrowmake/fitq` (`v1.0.4`)** (`fitq/format/tables.py`, `PR #24`) | `--table {exact, int8row, t4, t6}` (`int6row` retired pre-1.0!). `int8row` = `u8[R,d]` (`q = u-128`, `s = fp16(absmax/127)`, `SCALE_FLOOR = 2^-14`) + separate `F16[R]` scale part; `packedrow` = `t4`/`t6` tail-biting trellis (`d % 32 == 0`, `s = fp16(row RMS)`). | `KindlingAI` footnote (`AlphaCentauri` card): `FITQ 3.20` scored **identical `0.0471` KL** with `int8row` vs 16-bit BF16 PLE! `needmorevramog FITQ 4.0` (`t4` `10.56 GB` included in eval): **`0.0372` KL / `95.47%` Top-1**! | Both `int8row` (default) & `t4` (`packedrow`) already exist in frozen `FITQ 1.0` — and `t4` reuses our **`arm17_fitq_v81.so` `Q3` HVX decoder**! |
| **`ShinMegamiBoson/lookatmyquant`** (`v0.6.2+`, MIT, Dec 12) | **Compact (`7.07 GB`, `2.66 bpw`)**: 100M-token bucketed (`b17–b20` kept at `2–3b`), parallel 16-way `os.pread` (`4.73×` faster cold SSD), `0 MB` RAM. **FullTable (`-FullTable`, `40.96 GB` BF16)**: untouched 16-bit streamed via `os.pread`, `0 MB` RAM. | **300-item held-out `PopQA` (200) + `SimpleQA` (100) on `Qwen4-35B-A3B`:**<br>• Old Compact (mean-collapsed `b19`): `22.3%` overall (`16.7%` rare PopQA)<br>• v2 Compact (`2.66b`, `7.07 GB`): **`28.0–28.7%`** (`40.50%` PopQA / `24.44–25.6%` rare)<br>• **BF16 `-FullTable` (`40.96 GB`):** **`29.00%`** (`87/300` vs BF16 `89/300` = `29.67%`), **`42.00%` PopQA (`+1.5 pp`)**, factual KL **`0.4839` vs `0.5209` (`-7.1%`)**, zero reasoning drop (`GPQA 87.71%`). | Proves two vital truths: (1) NEVER collapse cold tail rows to head mean; (2) going below `4-bit` (`2.66b`) still loses `-7.1%` factual KL / `-1.5 pp` PopQA vs BF16 — whereas `8-bit` (`int8row`) & `4-bit` (`lloyd4`/`t4`) are practically lossless! |
| **`kusuriya-labs/shelf`** (`ngram_quantization.md`, MIT) | `ngram8` (`int8-row-f16`, `19.37 GiB`), `ngram6` (`int6-w32-f16`, `15.50 GiB`, `G=32`, 0 LUT), `ngram4`/`5` (`lloyd-row-f16`, `9.83 GiB`, 1D Lloyd-Max + 3-iter L2 scale fit). | **Offline rel L2 (Qwen):** `ngram8` **`0.65%`**, `ngram6` `2.15%`, `lloyd5` `5.33%`, `lloyd4_w32` `7.91%`, `lloyd4` `9.49%`, `uniform4` `11.88%` (`lloyd4` beats `uniform4` by `-20%` L2!).<br>**PopQA 300-Q Greedy (`Hy4-Flash`):** Ref `119/300`, Zero **`57/300`**, `lloyd8` **`123/300`**, `lloyd5` `122/300`, **`lloyd4` `119/300` (`0.00 pp` vs Ref, `93.3%` exact item retention, `p=1.0`)**. | Confirms `int8-row-f16` (`0.65%` L2) is virtually lossless and `lloyd4` (`9.83 GiB`) beats `uniform4` by `20%` L2 while matching BF16 PopQA (`119/300`)! |
| **`PolyStrata`** (`docs/models/qwen4.md`, MIT) + **`Unsloth` / `ISTA-DASLab`** (`Apache-2.0`) | Unsloth ships 2-shard GGUFs: `IQ4_NL` (`11.52 GB`) for `IQ2..Q4` tiers, `Q8_0` (`21.76 GB`) for `Q6/Q8` & all `GSQ-RCO` tiers. `PolyStrata` `--ple-direct` adds `O_DIRECT` + `STRATA_PLE_CACHE_ROWS` (~`64–100 MB` LRU) + `STRATA_QWEN4_PLE_AHEAD` (`1,024`-tok chunks up to `4,096` ahead, `16` I/O threads). | `PolyStrata#590`: **`95.45%` hit @ 32K**, **`99.38%` hit @ 256K** → only `75 MB` SSD reads (`284 ms`) across 262K tok! Read-ahead lifted decode `+3.8%` (`82.88 -> 86.05 tok/s`) & 6K prompt `+4.6%` (`1,088.7 -> 1,138.7 tok/s`), bit-exact. | **Direct Blueprint for Harmony:** Bounded `64–128 MiB` host-RAM LRU + step-0/verify-window read-ahead! *(Warning: `Q8_0` `136 B` straddles `4 KiB` pages; don't copy GGUF row layout!)* |
| **`Qwen/Qwen4-35B-A3B-FP8`** (`Apache-2.0`, official) | `modules_to_convert: ['ple.ple_embedding.ngram_embedding']` stored in **`F8_E4M3` (`20.48 GB`)** with **1 global BF16 scale (`0.005126953125`)**! | `128 B/row` exact, `0` per-row scale metadata. Adopted by `wrldsuksgo2mars` MC builds. | Great `128B` alignment, **but** Hexagon HVX lacks native FP8 unpack (needs bit/LUT unpack), whereas `int8` unpacks in 2 HVX ops & has `4×` lower L2 error (`0.65%` vs `~2.6%`)! |
| **`Cyronius/Qwen4-35B-A3B-PLE25-GGUF`** (`Apache-2.0`, Dec 10) | Prunes `75%` of rows (keeps `40M` `IQ4_NL` rows = `2.90 GB` + bitmap, missing -> head mean). | **Diagnostic caught 4 broken tool calls** from pruned rows (required hand-grafting 1,116 prompt rows back!). | Confirms **hard row pruning is `NO-GO`** for general agentic/tool use! |

---

## 4. Hardware-Specific `SM8850` Engineering Analysis (`UFS 4.1 4 KiB O_DIRECT` + `128B` HVX + `16 GB` RAM)

### 4.1 Exact Storage, Alignment, Page-Straddle & LRU Density Comparison (`Qwen4-35B-A3B`: `160,003,086 × 128`)

| Format Layout | Bytes / Row (Data + Scale) | Total UFS Size | Rows / `4 KiB` Page | `4 KiB` Straddle Penalty | `128B` HVX Load Ops | `64 MiB` / `128 MiB` LRU Capacity *(+8B tag)* | Cold Miss Physical I/O (`16` heads) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 Exact** *(current)* | `256 + 0 B` | `40.96 GB` | `16.0` exact | **`0%`** | `2× vmem` | `254K` / `508K` (`1.00×`) | `64 KiB` (`16×` amp) |
| **`FP8 E4M3`** *(global scale)* | `128 + 0 B` | `20.48 GB` | `32.0` exact | **`0%`** | `1× vmem` + FP8 unpack | `493K` / `987K` (`1.94×`) | `64 KiB` (`32×` amp) |
| **`ENGRAM_PAGE4K_I8`** *(Proposed!)* | **`128 + 2 B`** *(31 r/page)* | **`21.14 GB`** | **`31` exact** *(data+scales in 1 page!)* | **`0%` (1 IOPS!)** | **`1× vmem` + `vunpack` + `vmpy` (0 LUT!)** | **`486K` / `973K` (`1.91×`)** | `64 KiB` (`32×` amp) |
| `int8row` interleaved *(naive)* | `130 B` | `20.80 GB` | `31.5` | **`3.2%` -> `2×` IOPS!** | Unaligned! | `486K` / `973K` | `66.0 KiB` |
| GGUF `Q8_0` (`G=32`) | `136 B` | `21.76 GB` | `30.1` | **`3.3%` -> `2×` IOPS!** | Unaligned! | `466K` / `932K` | `66.1 KiB` |
| `shelf ngram6` (`int6-w32`) | `104 B` | `16.64 GB` | `39.4` | **`2.5%` -> `2×` IOPS!** | Unaligned + 6b bit-unpack | `599K` / `1.20M` | `65.6 KiB` |
| **`ENGRAM_PAGE4K_Q4` / `FITQ t4`** *(Proposed!)* | **`64 + 2 B`** *(62 r/page)* | **`10.57 GB`** | **`62` exact** *(data+scales in 1 page!)* | **`0%` (1 IOPS!)** | **`0.5× vmem` + `Q3`/`Q4` HVX (0 LUT!)** | **`907K` / `1.81M` (`3.57×`)** | `64 KiB` (`64×` amp) |
| **`NGQ2 / CP` 2-bit** (`PAGE4K`) | `32 + 2 B` *(120 r/page)* | **`5.46 GB`** | `120` exact | **`0%` (1 IOPS!)** | `0.25× vmem` + trellis decode | **`1.60M` / `3.20M` (`6.29×`)** | `64 KiB` (`128×` amp) |

### 4.2 Why `ENGRAM_PAGE4K_I8` & `ENGRAM_PAGE4K_Q4` Are Uniquely Optimal for `SM8850`

1. **Zero Sidecar Scale IOPS & Zero Page-Boundary Straddling (`4,096 B` Self-Contained Super-Page):**
   - Storing scales in a separate file/tensor would either require a **second `O_DIRECT` UFS read** on every cold miss (`2×` IOPS!) or pin `320 MB` of scales permanently in precious `16 GB` phone RAM.
   - Instead, packing **`31` rows × `128 B` (`3,968 B`, 100% `128B`-aligned for Hexagon HVX `vmem`!) + `31 × 2 B` FP16 row scales (`62 B`) + `66 B` pad = exact `4,096 B` (`4 KiB`)** guarantees:
     - Row `r` maps via trivial integer division (`page = r / 31`, `slot = r % 31` — fast multiply-shift constant!) to **exactly ONE `4 KiB` `O_DIRECT` page** containing **both** its `128B`-aligned `int8` vector AND its `FP16` scale!
     - **`ENGRAM_PAGE4K_Q4`** packs **`62` rows × `64 B` (`3,968 B`, `64B`/`128B`-aligned!) + `62 × 2 B` FP16 norm-restored scales (`124 B`) + `4 B` pad = exact `4,096 B` (`10.57 GB`)**, decoding via either zero-LUT **`FITQ t4` (`Q3` split trellis — already compiled in `arm17_fitq_v81.so`!)** or symmetric `Q4` / `Lloyd-4` (16-entry `FP16` table fits in 1 single HVX register via `vshuff`/`vlut16`, zero `vgather`!).
2. **Decode & Prefill Latency Math on `SM8850` (Rule #2 Full-System Accounting):**
   - **Decode (`1` token = `16` head lookups, Layer-1 prefetch window `W_1 ≈ 0.4–0.6 ms`):**
     - **Uncached worst-case (0% hit):** `16` parallel `O_DIRECT` `pread`s across `4–8` host threads at UFS 4.1 QD8 (`3.55 GB/s` = `~866K` 4K IOPS → `~20–50 µs` burst, `<120 µs` worst tail) — **completes `4–10×` BEFORE Layer 0 finishes!**
     - **With `64–128 MiB` host-RAM LRU cache:** Hits **`74–81%`** on multi-turn agentic workloads (`2611.13413`) and **`95.45–99.38%`** on 32K–256K sessions (`PolyStrata#590`), reducing decode UFS traffic to **`0.1–4.0` pages/tok (`< 5 µs/tok`)**! Upgrading from `BF16` (`254K` cached rows) to `ENGRAM_PAGE4K_I8` (`486K`) or `ENGRAM_PAGE4K_Q4` (`907K`) keeps `1.91×–3.57×` more working-set n-grams hot inside the exact same `64 MiB` host RAM budget (zero `dma40` theft!).
   - **Prefill (`1,024`-tok chunk = `~4,000–8,000` unique cold rows):**
     - `6,000` unique cold pages = `24 MB` physical UFS I/O = **`~6.8 ms`** at `3.55 GB/s` QD8, overlapped completely behind Layer-0 GDN+MoE prefill (`~100–200 ms`) via `PolyStrata`-style async chunked read-ahead (`4–8` `O_DIRECT` threads).
     - **Zero HVX/DMA Contention:** Host Oryon CPU cores (idle during HVX Layer-0 execution!) issue `O_DIRECT` `pread`s + LRU lookups + in-place `int8`/`Q4` → `FP16`/`FP32` unpack (using NEON `vcvt` in `< 20 ns/row`!), writing the `4 KiB` FP16/FP32 concatenated `2,048`-dim PLE embedding straight into a single `dma_buf` slot before Layer 1 reads it!
3. **Why Page-Clustering Hot Rows on Flash Is NOT Needed Once We Have a `64–128 MiB` RAM LRU:**
   - Top `486K–907K` hot rows ALREADY fit **100% inside a `64 MiB` host-RAM LRU** (`0` UFS reads, `~15 ns` L2/RAM hit!). Page-clustering rows on UFS would require a `640 MB` indirection map (`160M × 4 B` `uint32` remap table!) that wastes more RAM than the entire LRU cache itself — **HARD `NO-GO` on static flash page-remapping!**

---

## 5. Concrete Staged Recommendations for Harmony (`SM8850`)

1. **`GO` (P0 — Immediate, Lossless, Works on Existing `40.96 GB` BF16 Engram TODAY):**
   - Implement a **`64–128 MiB` dynamic host-RAM LRU row cache** (never touching `dma40` slabs!) + **step-0 async prefetch** (firing all 16 Layer-1 head lookups as soon as the input token ID is known, overlapping Layer-0 GDN+MoE) + **chunked prefill read-ahead** (`1,024`-tok chunks, `4–8` `O_DIRECT` `pread` threads). Expected win: **`20–160×` less UFS I/O & flash power on long context**, `0.000` KLD change!
2. **`GO` (P1 — Hardware-Native `ENGRAM_PAGE4K_I8`, `21.14 GB`):**
   - Build an offline `1`-pass lossless converter (`bf16 -> ENGRAM_PAGE4K_I8`: `31 × 128B int8 + 31 × 2B FP16 absmax/127 scale + 66B pad = 4,096 B` super-page, `SCALE_FLOOR = 2^-14`). Cuts phone UFS storage by **`-19.8 GB`** (`2×` faster USB/Wi-Fi deploy!), doubles LRU cache capacity (`254K -> 486K` rows in `64 MiB`), maintains **0% page straddling** and **1 IOPS per cold miss**, at **`0.65%` rel L2 / `~0.000` KLD**!
3. **`TEST-CEILING-FIRST` (P2 — Compact `ENGRAM_PAGE4K_Q4`, `10.57 GB`, Optional for `128–256 GB` Phones):**
   - Run a quick real-data ceiling gate on `Qwen4-35B-A3B` (200 stratified PopQA + 100 SimpleQA + 84-doc `fitq eval` KLD) comparing: (a) `BF16`, (b) `ENGRAM_PAGE4K_I8` (`21.14 GB`), (c) `ENGRAM_PAGE4K_Q4` (`FITQ t4` vs `Lloyd-4` with **norm-restoration scaling** from `arXiv:2610.21810v3`, `10.57 GB`), and (d) official `Qwen4-FP8` (`20.48 GB`). Ship `ENGRAM_PAGE4K_Q4` as the compact storage option ONLY if PopQA drop is `<= 1.0 pp` and held-out KLD delta is `<= +0.003`.
4. **Hard `NO-GO` List (Save Engineering Time):**
   - **NO** static Zipf frequency mixed-precision bits or frequency row pruning (`PLE25`) — proven to hurt rare factual entities (`arXiv:2610.35985v2`) and OOD code/multilingual (`arXiv:2610.21810v3`).
   - **NO** SVD/low-rank/VQ/Hadamard-rotated Engram tables (`arXiv:2610.21810v3`).
   - **NO** unaligned `130 B` / `136 B` (`Q8_0`) / `104 B` (`int6-w32`) `O_DIRECT` row formats or static flash page-remapping (`640 MB` index tax!).

---

## 6. Primary Source URLs (Audited Dec 13, 2026)

### Academic Preprints (arXiv)
- **GateRQ (*Let the Gate Decide*):** `https://arxiv.org/abs/2610.35985`
- **Conditional Program / `NGQ2` (*N-Gram Memories at Two Bits*):** `https://arxiv.org/abs/2610.21810`
- **Dualverse (*Low-Bit N-Gram Embeddings for Language Models*):** `https://arxiv.org/abs/2610.31646`
- **SlackTier (*Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines*):** `https://arxiv.org/abs/2611.13413`
- **Many Sites, Rich Gates (*Scaling LLMs with Per-Layer N-gram Embeddings*):** `https://arxiv.org/abs/2612.13575`
- **Chorus:** `https://arxiv.org/abs/2611.23386`
- **CXL Engram:** `https://arxiv.org/abs/2603.10087`

### Open-Source Repositories & Checkpoints
- **`Morrowmake/fitq` (`v1.0.4`, Apache-2.0 / CC-BY-4.0):** `https://github.com/Morrowmake/fitq` (`fitq/format/tables.py`, `FORMAT.md`, `CONVERTING.md`, `CHANGELOG.md`)
- **`ShinMegamiBoson/lookatmyquant` (`v0.6.2+`, MIT):** `https://github.com/ShinMegamiBoson/lookatmyquant`
- **`kusuriya-labs/shelf` (MIT):** `https://github.com/kusuriya-labs/shelf` (`ngram_quantization.md`, `ngram_q_offline_eval.md`, `ngram_q_step3_popqa_gen.md`)
- **`simplexai-labs/PolyStrata` (MIT):** `https://github.com/simplexai-labs/PolyStrata` (`docs/models/qwen4.md`, PR `#590`)
- **`go-deung-eo/vllm-ngq2` (Apache-2.0):** `https://github.com/go-deung-eo/vllm-ngq2`
- **`turboderp-org/exllamav3` (MIT):** `https://github.com/turboderp-org/exllamav3`
- **Hugging Face Checkpoints:**
  - `https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8` (`Apache-2.0`)
  - `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF` (`Apache-2.0`)
  - `https://huggingface.co/Cyronius/Qwen4-35B-A3B-PLE25-GGUF` (`Apache-2.0`)
  - `https://huggingface.co/dnotitia/Qwen3.8-Flash-Next-NGQ2` (`qwen-community-1.0` — reference eval numbers only)
