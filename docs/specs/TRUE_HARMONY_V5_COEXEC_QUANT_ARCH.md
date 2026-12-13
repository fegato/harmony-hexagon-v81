<!-- SPDX-License-Identifier: Apache-2.0 -->
# True Harmony V5: Co-Execution-Native Hardware Quantization Architecture (`SM8850` / `SM8750`)

**Status:** Rule #1 / Rule #2 Architectural Specification (`0` code edits, `0` ADB calls)  
**Scope:** End-to-end heterogeneous quantization, memory layout, and lockstep scheduling uniting **Hexagon `v81`/`v79` NPU + Oryon ARMv9 CPU + Adreno `840v2` GPU + UFS `4.1` `O_DIRECT`** on a single zero-duplication binary trunk (`Qwen4-35B-A3B`) across `16 GB` (`SM8850`) and `12 GB` (`SM8750`/`SM8850`) mobile UMA SoCs.  
**Foundational Physics Anchors:** Grounded verbatim in live `SM8850` silicon telemetry (`probe/HW_GATE_REPORT.md` §3–§6, `tests/BENCHMARK_REPORT.md` §17–§19), Wave-8/Wave-9 specs (`docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md`, `docs/specs/WAVE9_DECODE_AND_1M_KV_SPEC.md`), and clean-room `Apache-2.0`/`MIT` research audits (`docs/research/CPU_NPU_GPU_COEXEC_PIPELINING_DEC13_2026.md`, `docs/research/KVARN_GYRO_BETELGEUSE_261215230_DEC13_2026.md`, `docs/research/SM8750_V79_DEEP_AUDIT_DEC13_2026.md`).

---

## 1. Core Architectural Principle: Phase-Gated Lockstep Co-Execution on One Zero-Duplication Trunk

On a mobile UMA SoC (`SM8850`: `84.8 GB/s` 64-bit LPDDR5X shared by Hexagon `v81`, Oryon Gen 3, and Adreno `840v2`), **decode (`K=1..4`)** and **prefill (`K=16..64`)** obey **opposite physical regimes**:

1. **Decode (`K=1..4`) Is Strictly LPDDR5X-Saturated (`75.36 GB/s` solo NPU `uDMA` = `88.9%` pin peak):**
   - Multi-master DDR contention drops aggregate useful BW (`68.26 GB/s` Trio = `−9.4%`) and regressed live decode `−23.1%` (`--tier2-mode trio`).
   - **Decode Law:** **100% of main-trunk compute & weights (`dense`, `shared`, `routed MoE`, `lm_head`, `DFlash2`/`MTP`) execute solo on Hexagon NPU (`dma40` + `uDMA srcbypass=1`)**, while **Oryon CPU + UFS 4.1 (`3.55 GB/s` disjoint flash fabric)** runs asynchronously for `0`-RAM `ENGRAM_PAGE4K` `O_DIRECT`, `1M` KV spill `pread`, cold UFS expert prefetch (`8.94 MiB` Routing Oracle), SAM n-gram, and UI/HTTP (`< 5%` DDR overlap).
2. **Prefill (`K=64`) MoE+Shared Is Strictly HVX-Compute-Bound (`29.3 GB/s` avg DDR — `~41 GB/s` IDLE Bus!):**
   - Mean tokens per active routed expert at `K=64` is `512 / 185 = 2.77 << 32` HMX `M`-tile (HMX is mathematically `NO-GO`), pinning `8T` HVX to `8.05 s` (`236.0 GB`) + serial `1.09 s` `shared` (`4.95 GB`) = **`9.14 s`** (`~35–40%` of post-Wave-9 prefill!).
   - **Prefill Law:** Coarse-grained **1-dispatch-per-layer branch parallelism** (`~5 ms` window → `0.5%` sync overhead, ZERO fine-grained op splitting!) harvests the idle `~41 GB/s` bus across **NPU `8T HVX` (`~66%` routed)** || **Oryon `6T NEON` (`~34%` routed + `100%` `shared`)** (`+0 W` GPU wake, passive-phone safe!), with optional active-fan/AC **Adreno `840v2` Trio** (`50%` NPU || `28%` GPU + `shared` || `22%` CPU).

---

## 2. Heterogeneous Format-to-Silicon Assignment Matrix (Zero Runtime Transpose, Zero Weight Duplication)

| Model Component / Subsystem | Canonical V5 On-Disk / RAM Format | Exact Size (`RAM` / `Disk`) | Primary Silicon (`Decode K=1..4`) | Co-Exec Silicon (`Prefill K>=16` / Async) | Hardware Native Primitives & Zero-Transpose Proof |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **Dense Control (`PLE`, `router`, `w_k/v`, `Q4LP`)** | **`HVX_P12_BF16`** (`"P12B"`, `0-ULP` lossless) | `~257 MiB` saved (`1.56 GiB` all dense) | **Hexagon `v81`/`v79` HVX** (`vlut32`) | **Hexagon Deep-HMX** (`q4_pipe_hf_hmx_cb`) | `0-ULP` bit-exact BF16; `27.4 TFLOPS` FP16 HMX (`ple = 481 ms`, `34.4×`) |
| **Dense Linear (`hc`, `gdn_proj`, `qsa_proj`)** | **`HVX_Q8_G64` / `W6_G64` `TILE32`** (`fwht=64`) | Included in `1,594.3 MiB` dense | **Hexagon `v81`/`v79` HVX** (`k4` `vrmpy`) | **Hexagon Deep-HMX** (Wave-9 FP16 chained `hc` + INT8 Mode-A2) | `128 B` aligned `TILE32`; Wave-9 cuts `hc` `6.07 → ~2.0–2.5 s` |
| **Shared Expert (`40L × 3` mats)** | **`HVX_Q8_G64` `TILE32`** *(canonical — NO duplicate `SMMLA` copy!)* | **`123.75 MiB`** (`0 B` extra copy) | **Hexagon `v81`/`v79` HVX** (`1.64 ms` @ `75 GB/s`) | **Oryon `6T` NEON `sdot`/`i8mm`** (Duo) or **Adreno `DP4A`** (Trio) | Already natively readable by HVX, Oryon `sdot` (`0.74 s` for `4.95 GB`), and Adreno `DP4A` (`tier2_gpu_cl.c`) with `0` transpose; **hides `100%` of `1.09 s` `shared` behind `5.4 s` NPU `moe_hit`!** |
| **Routed MoE Experts (`10,240` mats, 40L)** | **4-Code `AlphaCentauri` `FITQ_TILE32`** (`{t2, t2p5, t3, t4}`, `FTQ1`) | **`8.152 GiB`** (`815.2 KiB` avg, `2.173 bpw`) | **100% Hexagon `v81` `8T HVX`** (`dma40`, `0` host bounce) · `v79`: Tier-1 `6T HVX` + Tier-2 `Oryon 6T` | **Duo:** `66%` Hexagon HVX \|\| `34%` **Oryon `6T` NEON `FITQ32`** · **Trio (fan):** `50%` NPU \|\| `28%` **Adreno `DP4A` `FITQ32`** \|\| `22%` CPU | **★ Universal Tri-Silicon Block Quant (§3):** `uint32_t words[W_c][32]` maps 1:1 with `0` transpose onto `32×u32` HVX (`vrmpy`), `8×4×u32` Oryon NEON (`vld1q_u32` + `sdot`, `32.8–40.1 GB/s`), and `32`-lane Adreno subgroup (`1 u32`/lane + `DP4A`, `98–122 GB/s`)! |
| **Main `lm_head` (`248,320 × 2,048`)** | **`HVX_W6_G64` `TILE32`** *(drop unused `60.6 MiB` trunk `W1_SIGN` per `#548`!)* | **`378.91 MiB`** (`−60.6 MiB` vs V4!) | **Hexagon `v81`/`v79` HVX** (Wave-9 Fused Streaming Argmax) | **Hexagon HVX** (`0 B` logits DDR write; inline `cpl.greedy_toks[8]`) | `#548` proved `W1_SIGN` certification = `0.0%` (`NO-GO`); fused streaming `W6_G64` argmax is `100%` bit-exact and reclaims `+60.6 MiB` RAM |
| **20B Engram Table (`PLE`)** | **`ENGRAM_PAGE4K_Q4`** (`Q4E2`, `Lloyd-4`) / optional **`I8`** | **`64 MiB` CLOCK LRU** (`10.57` / `21.14 GB` UFS) | **Oryon CPU `67`-insn NEON `tbl` + UFS 4.1 `O_DIRECT`** | **Async Oryon CPU + UFS 4.1** (`7.7 µs`/4K row QD16) | `0%` `O_DIRECT` straddle, `906,876` cached Q4 rows (`1.87×` I8), `0.0151` Macro KL (`95.49%` Top-1), `< 1%` DDR overlap |
| **Residency Routing Oracle (`12 GB` UFS Hiding)** | **`INT8` Lightweight Predictor** (`Betelgeuse` `MIT` concept) | **`8.94 MiB`** host RAM | **Idle Oryon CPU core** (predicts `L+1`/`L+2` cold experts for async `O_DIRECT` prefetch) | Active on `12 GB` phones when `< 100%` experts fit in RAM | **Strictly residency-only:** `0%` change to router weights, logits, or outputs; lifts `12 GB` hit rate `94.4% → ~96–97%` |
| **Long-Context `1M` QSA KV (`10L + 1 MTP`)** | **Wave-9 `K8V4` `4 KiB`-blk** → **V5 Candidate: `KVarN K4V2` (`G=64` + `R=4` sub-blk)** | **`137.50 MiB` fixed Tier-1** (`10.0` → **`~3.2 GiB`** `1M` UFS) | **Hexagon HVX** (`Hot Ring`) + **Oryon UFS `O_DIRECT`** (`KV_FETCH`) | **Layer-Streamed Prefill** (`Betelgeuse` `+27.5%`) + HMX FP16 indexer | `KVarN K4V2` (`Apache-2.0`, `~232–264 B/tok/L`, `3.1×` denser): holds **`~48K` hot tokens in `137.5 MiB`** (`0 B` disk up to `48K`!) & cuts `1M` UFS read **`3×`** (`~11 ms` vs `~35 ms`) |
| **Multimodal `27L` Vision ViT** | **`Q4V1` `Q8_0` / `FP16`** (`qwen4_vision_q8.q4v`, transient) | `0 MiB` text-only (`~380 MiB` transient) | **Single-turn cold:** Hexagon Deep-HMX (`< 150 ms`) | **Multi-image / streaming camera:** **Adreno `840v2` FP16** async overlap | Zero VTCM conflict with live text decode; `0 MiB` RAM when unloaded |
| **Target-Synchronized `DFlash2` V5** | **`dflash2_harmony_v5.q4d`** (`W4_G64`/`MXFP4` + **`32K` trimmed draft vocab** + `OceanZ` WiSE-FT) | **`~180–212 MiB`** (down from `275.7 MiB` + `60.6 MiB` `W1`!) | **Hexagon `v81`/`v79` HVX** (`K=4` / `draft_n=3`, hybrid `MTP <-> DF2`) | Skipped on prefill; captures `[20,24,28,32,36]` `block_input` taps | `7.58×` smaller draft `lm_head` (`8.0 MiB` `W1` / `34.0 MiB` `W4` vs `378.9 MiB`); WiSE-FT (`λ_bb=0.74, λ_sel=1.0`) calibrated on exact `AlphaCentauri`+`Q4E2` taps! |

---

## 3. Crucial Rule #2 Proof: Solving the Zero-Duplication Tri-Silicon Expert Constraint

Because **100% of decode (`K=1..4`) routed experts MUST execute on Hexagon NPU** (where solo `uDMA` achieves `75.36 GB/s` and any CPU/GPU split loses `−9.4%` to `−23.1%`), EVERY single one of the `10,240` trunk experts must remain natively NPU-decodable at `~2.17 bpw`. We compare the **only three mathematically possible storage options** for enabling CPU/GPU prefill co-execution (`~34%` Duo / `~50%` Trio routed share):

### 3.1 Quantitative Comparison: `(a1)` Dual-Copy vs. `(a2)` Hybrid `Q4_G64`/`MXFP4` Subset vs. `(b)` Native Tri-Silicon `FITQ32`

| Option | Weight Storage Strategy (`10,240` Trunk Experts) | Expert RAM (`Delta vs V4 8.15 GiB`) | Intelligence (`KL` Delta vs 4-Code `FITQ32`) | Decode `K=1..4` NPU Impact | Prefill `P=512+2000` `moe+shared` (`9.14 s` Base) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`(a1)` Dual-Copy (`34%` prefill mirror as `Q4_G64_SMMLA`)** | Store `10,240` `FITQ32` + duplicate `3,482` experts as `Q4_G64` (`1,632 KiB`/ea) | `13.57 GiB` (**`+5.42 GiB`**!) | `0.000` | `0%` (if not OOM) | `~5.4 s` | **HARD `NO-GO`** (OOMs `16 GB` phones!) |
| **`(a2)` Hybrid In-Place `Q4_G64` / `MXFP4` (`34%` subset)** | Replace `3,482` `FITQ32` experts (`815 KiB`) with `Q4_G64` (`1,632 KiB`, `2.00×` larger!) | `10.86 GiB` (**`+2.71 GiB`**!) | `−0.005` *(or **`+0.15..+0.30` KL cliff** if shrunk to `W2_G64` to hold RAM flat!)* | **Regression `−8% to −12%`** (`2.0×` DDR read on `34%` of decode hits!) | `~5.4 s` (Duo) / `~4.4 s` (Trio) | **HARD `NO-GO`** (breaks `12 GB` fit, crowds `16 GB` into `lmkd`, slows decode!) |
| **`(b)` WINNER: Zero-Duplication Native Tri-Silicon `FITQ32`** | **Single `1×` `FITQ_TILE32` (`{t2, t2p5, t3, t4}`) blob** read natively by HVX, Oryon NEON, and Adreno OpenCL! | **`8.15 GiB` (`+0.00 GiB` weight RAM**; `+4 MiB` Duo / `+12 MiB` Trio scratch) | **`0.000` (bit-exact identity!)** | **`0.0%` regression** (`100%` untouched NPU `dma40`!) | **Duo: `~5.4–5.8 s` (`1.6×–1.7×`, `−3.3..−3.7 s`)**<br>**Trio (fan): `~4.3–4.7 s` (`~2.0×`, `−4.4..−4.8 s`)** | **★ CANONICAL `GO`** |

### 3.2 Why `FITQ_TILE32` Is Already a Universal Tri-Silicon Block Quant (Bit-Level Proof)

Inspecting `dsp/q4_fitq_v81.h:9–33` and `hw_quant/v4/fitq_ref.h:96–120`, every `FITQ_TILE32` `k-tile` (`512` output rows × `16` input cols = `32` vertically stacked `16×16` trellis tiles) stores `W_c ∈ {16, 20, 24, 32}` vectors of **`uint32_t words[W_c][32]` (`128 B` aligned)** where each `step_t ∈ [0..63]` extracts a 32-bit circular window `x` and decodes **`4` consecutive packed `int8` weights** (`V=4` along `K`) using **zero LUTs**:
- `SyAv` (`t2/t2p5/t3`): `r1 = x * K[t&3]; y = r1 & 0x87878787u; w_s8 = (r1 + y + (y << 4)) ^ 0x80808080u;` (**3 ALU ops + 1 XOR!**)
- `Q3` (`t4`): `A = x * K0[p]; B = x * K1[p]; w_s8 = (A&0x0F0F0F0F) + ((A>>4)&0x0F0F0F0F) + (B&0x0F0F0F0F) + (f_word << 2);` (**zero XOR, `q ∈ [0..57]`!**)

Look how this EXACT `uint32_t[32]` planar memory layout maps **1:1 with ZERO gather, ZERO LUT, and ZERO runtime transpose** onto all three Snapdragon processors:

| Silicon Unit | Natural Vector / Warp Width | Direct Load from `words[w][0..31]` | Decode + MAC Inner Loop (`4` `int8` weights/lane) | Computed `FITQ32` Ceiling (`nt = 2.77`, `t2 / t2p5 / t3 / t4`) | Real Bottleneck in Prefill Co-Exec |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Hexagon `v81`/`v79` HVX** | `128 B` = `32 × uint32_t` | `1× vmem(r++#1)` loads all `32` lanes | `vmpyi + vand + vasl/vadd + vxor` → **`vrmpy`** (`128` MACs/pkt) | `3.15 / 3.91 / 3.90 / 5.01 pcyc/128w` (`~29.3 GB/s` @ `K=64`) | HVX compute-bound (`8T` = `8.05 s`) |
| **Oryon Gen 3 ARMv9 NEON (`6T`: `2P@4.61 + 4p@3.63 GHz`)** | `16 B` = `4 × uint32_t` (`8` contiguous slices of `32` lanes!) | `vld1q_u32` (`0` gather, `100%` L1D streaming!) | `vmulq_u32 + vandq_u32 + vshlq + vaddq + veorq` → **`vdotq_s32` (`sdot`)** (`16` MACs/insn, `4` `sdot`/cyc, `a_4b` splat across `nt` tokens!) | **`32.8 / 33.4 / 40.1 / 39.0 GB/s`** *(6T @ `72 G-NEON/s`)* | Exceeds the `~18–25 GB/s` needed to absorb `34%` of `moe_hit` (`80 GB` in `~2.4–3.2 s`) + `shared` (`0.74 s`)! |
| **Adreno `840v2` OpenCL (`12` CUs @ `1.25 GHz`, `32`-lane subgroup)** | `32` lanes = **`32 × uint32_t` (`1` `uint` per work-item!)** | `words[w][lid]` (**`100%` coalesced `128 B` cacheline!**) | `3` scalar `uint32` ops (`mul/and/mad + xor`) → **`cl_khr_integer_dot_product` `DP4A`** (`0` `convert_half4`, `0` LDS bank conflict!) | **`98.3 / 102.0 / 122.3 / 121.8 GB/s`** *(50% ALU eff)* | **100% DDR-bandwidth-bound** on the `20–30 GB/s` Trio slack! |

### 3.3 Exact `shared_expert` Decision (`Q8_G64 TILE32` vs `Q8_G64_SMMLA`)
- `40L` `shared_expert` is `123.75 MiB` (`Q8_G64 TILE32`, `4.95 GB` & `0.632 TFLOPs` across `P=512+2000`).
- On Oryon `6T` NEON (`sdot`/`i8mm`), reading `Q8_G64 TILE32` directly takes **`~744 ms`** (`~0.85 TOPS` eff) — already **`7×` shorter** than NPU's `5.3 s` `moe_hit` window!
- **Decision:** Keep `shared_expert` in canonical **`Q8_G64 TILE32`** (`+0 B` extra RAM, `0` decode regression on Hexagon NPU) and run it concurrently on Oryon `6T` alongside NPU `moe_hit` (`1.09 s → ~0.05 s` net wall!).

---

## 4. Target-Synchronized `DFlash2` V5 (`dflash2_harmony_v5.q4d`) & Memory Footprint

### 4.1 Closing the Quantized-Target Acceptance Gap (`80–89%` Code vs. `28–37%` Prose)
Combining `#545` (`z-lab/dflash#184`, `OceanZ`, `llama.cpp#31031`) and `#554` (`Betelgeuse` `Sagittarius-A` `Apache-2.0`):
1. **`~180–212 MiB` `W4_G64`/`MXFP4` 5L Backbone + Top-`32K` Trimmed Draft Vocab (`llama.cpp#31031`):**
   - Compresses 5L DFlash2 from `790 MB` BF16 → `~138 MiB` `W4_G64` (`+~42–74 MiB` norms/codebook).
   - Trimming the **draft-only** `lm_head` to the top-`32,768` frequent tokens (`7.58×` smaller than `248,320`!) shrinks draft `W1_SIGN` **`60.6 → 8.0 MiB`** and exact `32K` draft `W4_G64` to **`34.0 MiB`** — dropping draft active DDR from `170 MiB → ~146 MiB` (`−2 to −3 ms`/draft) **while remaining 100.000% lossless** (target verify STILL evaluates full `248,320` vocab!).
   - Together with dropping the unused `60.6 MiB` trunk `W1_SIGN` (`#548`), total V5 fixed-core RAM shrinks by **`~140 MiB`** vs V4!
2. **Quantized-Target Decoupled WiSE-FT (`OceanZ` recipe: `λ_bb = 0.74`, `λ_sel = 1.0`):**
   - Fine-tune/calibrate ONLY `CandidateSelector` (`λ_sel = 1.0`) + gently blend the 5L backbone (`λ_bb = 0.74`) on **actual `[20, 24, 28, 32, 36]` `block_input` taps** dumped from our **final `AlphaCentauri` 4-code `FITQ32` + `ENGRAM_PAGE4K_Q4` quantized trunk** (`0` change to target weights!). Targets `+5–12 pp` slot-1 acceptance recovery on quantized code/math/reasoning!
3. **Locked Verify Geometry & Hybrid Routing:**
   - Default **`K = 4` (`draft_n = 3`)** (greedy draft sampling for block verify; matches Wave-9 `k4` dense alignment + `z-lab/dflash#184` `+43%` Code / `+78%` Math!).
   - **Rolling-Accept Hybrid Switch (`--spec auto`):** Auto-switch `DFlash2 (K=4)` → native **`MTP` (`blk.40`)** when rolling accept `< 45%` (hard prose or active `Q4LP` loop), and back to `DFlash2` when `>= 55%`.

### 4.2 Exact Full-System V5 RAM Budget (`16 GB` `SM8850` vs. `12 GB` `SM8750`/`SM8850`)

| Component | Exact RAM (`MiB`) | Notes (`16 GB` `15.2 GiB` Phys vs. `12 GB` `7.5 GiB` Usable) |
| :--- | ---: | :--- |
| Dense Trunk (`P12B` `v4-hybrid`, `40L`) | `1,594.3 MiB` | Untouchable precision core |
| Main `lm_head` (`W6_G64`, no trunk `W1_SIGN`) | `378.9 MiB` | `−60.6 MiB` saved by removing uncertified `tid=6` (`#548`) |
| `30L` GDN FP32 State + Conv + `IO_SCRATCH` | `209.0 MiB` | `60 MiB` GDN + `149 MiB` scratch (`+4 MiB` Duo / `+12 MiB` Trio) |
| `1M` QSA KV Tier-1 Slab (`Hot Ring + Gather`) | `137.5 MiB` | `16K` hot (`K8V4`) → **`~48K` hot if `KVarN K4V2` passes!** (`68.8 MiB` `8K` option on `12 GB`) |
| `ENGRAM_PAGE4K_Q4` CLOCK Cache (`906,876` rows) | `64.0 MiB` | `10.57 GB` on UFS 4.1 `O_DIRECT` |
| `Betelgeuse`-Style `INT8` CPU Routing Oracle | `8.9 MiB` | Residency-only prefetch (`12 GB` UFS-miss hider) |
| Target-Sync `DFlash2` V5 (`W4` + `32K` vocab) | `195.0 MiB` | `~180–212 MiB` resident (optional `~48 MiB` `Q4LP` sidecar when enabled) |
| **Total Fixed V5 Core** | **`2,587.6 MiB` (`2.53 GiB`)** | **`2.46 GiB`** on `12 GB` (`8K` KV) |
| **4-Code `AlphaCentauri` `FITQ32` Experts (`10,240`)** | **`8,347.6 MiB` (`8.15 GiB`)** | **`16 GB` phone (`10.68 GiB` total):** **100% RAM-resident** (`~4.5 GiB` OS headroom!)<br>**`12 GB` phone (`7.5 GiB` cap):** `~5.04 GiB` (`~6,330` experts) resident + **`8.94 MiB` Oracle** → **`~95–97%` hit rate**! (`v79`: `~1.1 GiB` Tier-1 `6T HVX` + `~3.9 GiB` Tier-2 direct `Oryon 6T NEON FITQ32`, `0` host-copy amp!) |

---

## 5. Mandatory 5-Step Rule #1 Experimental Roadmap (`V5-Gate-1` through `V5-Gate-5`)

No production runtime or kernel code is authored until its preceding **Rule #1 real-data ceiling gate** passes:

| Gate | Target & Experiment | Hardware / Offline Setup | Hard Quantitative `GO` Bar | `NO-GO` Action |
| :---: | :--- | :--- | :--- | :--- |
| **`V5-Gate-1`** | **Prefill Bus-Slack Contention Probe + `shared` Overlap (`1`-Day)** | Live `SM8850` probe: `dma40` at throttled `~30 GB/s` HVX duty cycle \|\| `Oryon 6T NEON` (`80 MiB` slab) + optional `Adreno 840v2 DP4A`; plus `shared` `Q8_G64` overlap prototype | **Duo `GO`:** Oryon `6T >= 22 GB/s` with `< 3%` NPU slowdown (`>= 1.40×` net `moe+shared`, **`>= −2.6 s`** on `P=512+2000`, `0` parity drift). **Trio `GO`:** `>= +1.2 s` *extra* beyond Duo at `< 38°C` active-fan. | Stop Trio immediately if thermal/QoS fails; keep Duo or `shared`-only (`−1.0 s`) |
| **`V5-Gate-2`** | **Zero-Duplication Tri-Silicon `FITQ32` Kernels (`Oryon NEON` first, `Adreno DP4A` if Gate-1 Trio passes)** | Offline ARM64 NEON (`sdot`) microbench + `test_host_unit` bit-exact parity (`max_abs == 0` vs `fitq_ref.h`) across all 4 codes `{t2, t2p5, t3, t4}`, then live `P=512+2000` A/B | Oryon `6T` sustains **`>= 22 GB/s`** on real `FITQ32` `k-tiles` (`nt=1..4`), `0-ULP` parity vs DSP `arm26a`, **`+11%–20%` live prefill `tok/s`** (`0%` decode regression, `0 B` weight dup!). | Abort CPU routed split if NEON `FITQ32 < 15 GB/s` (keep `shared`-only overlap) |
| **`V5-Gate-3`** | **`KVarN K4V2` (`G=64` + `R=4` sub-blk) Real-Data QSA KV Ceiling** | Offline Python (`Apache-2.0` `huawei-csl/KVarN` log-Sinkhorn) on real `Qwen4-35B-A3B` `16K–32K` `<think>` QSA `(K, V)` traces vs `K8V4` & FP32 ref | **`KL <= 0.005`**, **`cos >= 0.999`**, `0` reasoning-loop regressions across `16K–32K` chains, and `>= 2.8×` KV compression (`~48K` hot RAM / `~3.2 GiB` `1M` spill). | Keep Wave-9 `K8V4` `4 KiB`-block `1M` paging (`#546`) unchanged |
| **`V5-Gate-4`** | **Target-Synchronized `DFlash2` V5 (`W4` + `32K` Vocab + WiSE-FT)** | Offline RTX 4070 / Colab: dump real `[20,24,28,32,36]` `block_input` taps from final `AlphaCentauri` + `Q4E2` trunk; measure `AL(K=4)` & `tok/s` on Code + Math + Prose | Trimmed `32K` vocab loses **`< 1.0%`** draft acceptance vs `248K`, WiSE-FT (`λ_bb=0.74, λ_sel=1.0`) lifts quantized `s1` **`>= +3 pp`** (`AL(K=4) >= 3.0` code / `>= 2.1` prose), file `<= 212 MiB`. | Ship `W4` `OceanZ` (`K=4`) + `MTP` hybrid switch without WiSE-FT if `< +2 pp` |
| **`V5-Gate-5`** | **`8.94 MiB` `INT8` CPU Routing Oracle (`12 GB` Phone) + Async Adreno `27L` ViT** | Real `72.6M` 7-domain routing traces (`12 GB` `7.5 GiB` LRU sim) + live multi-image `SM8850` streaming VLM A/B | Oracle `L+1`/`L+2` recall **`>= 70%`** on cold UFS misses (`−30%` UFS stall on `12 GB` phones, `0` logit change); Adreno ViT hides `>= 150 ms` per image in multi-image streaming without throttling NPU decode. | Keep `dma40` domain-LRU (`94.4%` hit) and Hexagon HMX ViT (`< 150 ms` cold) |

### Projected True Harmony V5 Full-System Envelope (`SM8850` Stock `2,112 MHz`, Post-Wave-9 + V5 Gates Passed)
- **Prefill (`P=512` / `P=2000`):** **`~80–95 tok/s`** (`P=512`) / **`~70–80 tok/s`** (`P=2000`) via Wave-9 `hc`/`gdn`/`mtp` + V5 `FITQ32` Duo/Trio `moe_hit+shared` co-execution (`0 B` weight duplication!).
- **Decode Zero-Miss (`16 GB` `SM8850`):** **`~32–42 tok/s`** (`K=4` Target-Sync `DFlash2` V5 + Wave-9 Fused `W6_G64` Argmax + `hc` Phase-2 + `Q4E2` Engram `O_DIRECT`).
- **Long Context (`1M` Native):** **`~48K` hot RAM (`0 B` disk)** inside fixed `137.5 MiB` + **`~3.2 GiB` `1M` spill (`~11 ms` UFS)** if `V5-Gate-3` (`KVarN K4V2`) passes (else Wave-9 `K8V4` `14.3K` hot + `10.0 GiB` spill).
- **`12 GB` `SM8750` (`v79`) / `SM8850`:** Single **`~10.68 GiB`** trunk (no separate degraded `12 GB` quant!), **`95–97%` oracle-prefetched hit rate**, zero host-copy amp via direct Oryon `6T NEON FITQ32` Tier-2!
