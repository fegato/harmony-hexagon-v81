# Assessment of `turbo-tan/tqllm` Table-Free Trellis Codecs (`TQT` / `TQT-v2` / `FNT`) & `v3.0.0`/`v3.0.1` for Harmony (`SM8850`)

> **Date:** December 8, 2026 | **Owner:** `res-quant-formats` (Board `#198`) | **Scope:** Primary-source inspection of [`turbo-tan/tqllm`](https://github.com/turbo-tan/tqllm) (`main`, `v3.0.0` `2026-12-08T14:56Z`, `v3.0.1` `2026-12-08T16:28Z`, `★206`, `1,309` tree entries, `0` ADB calls)  
> **Target Comparison:** Harmony v2 (`W4_max_v2`: KLD `0.06486`, `21.23 GB`; `A_iq_v2`: KLD `0.14100`, `16.79 GB`) on Redmagic 11 Pro (`SM8850`, Hexagon v81 `8×128B` HVX @ `2.112 GHz`, `75.36 GB/s` uDMA32 / `62.5–71.4 GB/s` `dma40`, Oryon `6T` NEON `72.98 GB/s`, UFS 4.1 `3.55 GB/s` QD8, `~9.0–10.5 GiB` `dma40` RAM budget).

---

## Executive Verdict

| Item | Verdict | Rationale |
|---|---|---|
| **Verbatim `TQT` (`tqt-c2-v1`, `4.125 bpw`) on v81 HVX** | **SKIP** | `L=18` 32-bit `c2` hash requires **`14` HVX MPY ops / 128w** (`~30 pcyc/128w` = **`37.2 GB/s` @ 8 HVX**, `18.6 GB/s` @ 4 pipes) — **`2.0×` ALU-bound vs uDMA (`13.96` vs `6.89 ms/tok` on routed experts)**, only `−0.125 bpw` smaller than `W4_G64` (`13.3 pcyc/128w` = `86.4 GB/s`). |
| **Verbatim `FNT-k/512` (`fnt-c2w16-v1`, `2.03–4.03 bpw`)** | **TEST PILOT (V3 — UFS-miss trade only)** | **ALU-bound on warm hits** (`10` MPY ops/128w → **`11.2–14.0 ms/tok` active vs `3.4–6.7 ms/tok` uDMA** and `2.5–3.5×` slower on Oryon NEON!). **HOWEVER**, at `2.53–3.03 bpw` (`FNT5`/`FNT6`), Gaussian SQNR gains **`+2.0–2.5 dB` over `W2/W3_G64`** while packing **`73–100%` of experts into `9.0–10.5 GiB` RAM** — eliminating `~10–34 ms/tok` of cold UFS 4.1 misses! Net speed win *only* when UFS miss penalty exceeds `+4–7 ms/tok` ALU cost. |
| **HVX-Native 16-bit Integer Trellis (`FNT-i8` pilot, V3)** | **TEST PILOT ★ (High Upside)** | Replace `c2`'s 32×32→32 FP16 hash with a **16-bit `vmpyi.h` + Irwin-Hall `int8` sum** fed into `vrmpy.b.b`: cuts MPY ops `10 → 4–5` / 128w (**`~4.6–5.8 ms/tok`**, stays **DDR-bound**!) while retaining most of trellis's `+2.0–2.5 dB` rate-distortion win. |
| **Selected non-codec `tqllm v3.0/v3.0.1` techniques** | **ADOPT NOW** | `median(diag(H))` role-aware GPTQ damping, PR `#168` MTP KV-format check, `borrow_spare_bytes` (`384 MiB`) + `MemAvailable` guard, pooled pinned QSA buffers (`park_rt`), `DFlash2 Q4_0` A/B, and keeping full-vocab `W1_SIGN` (avoiding Issue `#147` Korean crash!). |

---

## 1. License & Clean-Room QTIP Provenance Audit

- **Repository License:** Standard **Apache License 2.0** ([`LICENSE`](https://github.com/turbo-tan/tqllm/blob/main/LICENSE), `10,349 B`, `Copyright 2026 David Y. Tan`), accompanied by [`NOTICE`](https://github.com/turbo-tan/tqllm/blob/main/NOTICE) (`4,005 B`, §4(d) attribution required if copying code).
- **Third-Party Code in `tqllm` (all permissive — ZERO GPL files):**
  - `third_party/jinja`, `third_party/ggml_mmq` (`llama.cpp` `fb4b273`), `src/formats/weight/*_grid.inc` → **MIT** (`licenses/ggml-MIT.txt`).
  - `src/formats/weight/x3/*` (`EXL3 mul1` trellis via `llama-paw-k25` ← `exllamav3` `63b32f0`) → **MIT** (`licenses/exllamav3-MIT.txt`).
  - `libwebp` → **BSD-3-Clause**; `stb_image.h` → **Public Domain / MIT**.
- **`TQT` & `FNT` vs GPL-3.0 `QTIP` (`Cornell-RelaxML/qtip`, `arXiv:2406.11235`):**
  - Verified from [`NOTICE`](https://github.com/turbo-tan/tqllm/blob/main/NOTICE) and [`docs/CREDITS.md`](https://github.com/turbo-tan/tqllm/blob/main/docs/CREDITS.md#L21-L24): `TQT` (`type 306`, PRs `#56/#59/#61`), `FNT` (`types 330–337`, PR `#89`), `FNT-kX` (`338–341`, PRs `#115/#124`), and `FNT8/512` (`type 342`, PRs `#135/#140`) are **original Apache-2.0 implementations by `@Scoobylolo`**.
  - They cite `QTIP` strictly for the *mathematical idea* of tail-biting bitshift trellises, BlockLDLQ, and table-free `3INST`-style FP16 hashes — **no `Cornell-RelaxML/qtip` code is imported or derived**.
  - **Clean-room status:** ✅ **Apache-2.0 clean** (even cleaner if Harmony v3 uses a fresh 16-bit integer hash with independent constants). Note: Harmony still retains `Apache-2.0` §4(d) notice obligations *if* copying any `tqllm` source verbatim; clean-room HVX ASM implementing the math needs only citation.

---

## 2. Exact Codec Specification (`TQT`, `TQT2`, `FNT-k`, `FNT-k/512`, `FNT-kX`)

Verified verbatim from [`docs/reference/formats.md`](https://github.com/turbo-tan/tqllm/blob/main/docs/reference/formats.md#L71-L149), [`src/formats/weight/tqt_decode.cuh`](https://github.com/turbo-tan/tqllm/blob/main/src/formats/weight/tqt_decode.cuh), [`src/formats/weight/trellis_common.cuh`](https://github.com/turbo-tan/tqllm/blob/main/src/formats/weight/trellis_common.cuh), and [`src/formats/weight/fnt.cuh`](https://github.com/turbo-tan/tqllm/blob/main/src/formats/weight/fnt.cuh):

### 2.1 Format Table & Theoretical Gaussian Distortion (`Unit N(0,1)`)

| Codec (GGUF Type ID) | Metadata Tag | `k` (bits/pair) | Window `L` | Scale Group `G` | Stream / Block Layout | Eff. `bpw` | Per-Expert Matrix (`1,048,576 w`) | Gauss MSE (Bound) | Gauss SQNR (`−10 log₁₀`) | vs Harmony Mid-Riser SQNR |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| **`FNT4/512`** (`334`) | `fnt-c2w16-v1` | `4` | `16` | `512` | `2B fp16 + 4 × 32B` | **`2.031`** | **`260 KiB`** (`65×4K`) | `0.0715` (`0.0625`) | **`11.46 dB`** | **`+2.01 dB`** vs `W2_G64` (`9.45`, `2.25b`) |
| **`FNT5/512`** (`335`) | `fnt-c2w16-v1` | `5` | `16` | `512` | `2B fp16 + 4 × 40B` | **`2.531`** | **`324 KiB`** (`81×4K`) | `0.0364` (`0.0313`) | **`14.39 dB`** | `−0.41 dB` vs `W3_G64` (`14.80`, **`−0.72b`**!) |
| **`FNT6/512`** (`336`) | `fnt-c2w16-v1` | `6` | `16` | `512` | `2B fp16 + 4 × 48B` | **`3.031`** | **`388 KiB`** (`97×4K`) | `0.0186` (`0.0156`) | **`17.30 dB`** | **`+2.50 dB`** vs `W3_G64` (`14.80`, `3.25b`) |
| **`FNT7/512`** (`337`) | `fnt-c2w16-v1` | `7` | `16` | `512` | `2B fp16 + 4 × 56B` | **`3.531`** | **`452 KiB`** (`113×4K`) | `0.0098` (`0.0078`) | **`20.09 dB`** | `−0.48 dB` vs `W4_G64` (`20.57`, **`−0.72b`**!) |
| **`FNT8/512`** (`342`, PR `#140`) | `fnt-c2w16-v1` | `8` | `16` | `512` | `2B fp16 + 4 × 64B` | **`4.031`** | **`516 KiB`** (`129×4K`) | `0.0052` (`0.0039`) | **`22.84 dB`** | **`+2.27 dB`** vs `W4_G64` (`20.57`, `4.25b`) |
| **`TQT`** (`306`) | `tqt-c2-v1` | `8` | `18` | `128` | `2B fp16 + 64B` | **`4.125`** | **`528 KiB`** (`132×4K`) | `0.0047` (`0.0039`) | **`23.28 dB`** | **`+2.71 dB`** vs `W4_G64` (`20.57`, `4.25b`) |
| **`FNT-k` / `FNT-kX`** (`330–333`, `338–341`) | `fnt-c2w16-v1` | `4..7` | `16` | `640` | `2B fp16 + 5 × 8k B` | `k/2+0.025` | *Incompatible (`512 % 640 ≠ 0`)* | Same | Same | For `Flash-Next` (`I=640`); `X` adds 5-pt Hartley |

*Note:* Every `FNT-k/512` matrix (`2048×512`) is an **exact multiple of `4,096 B`** (`O_DIRECT`-clean, zero padding!), and `G=512` cuts scale overhead from `0.250 bpw` (`G=64`) to **`0.03125 bpw`** (**`−881 MB`** across 32.21B routed experts!). Both rotate per **128 weights** via Sylvester Hadamard $H_{128} D / \sqrt{128}$ (`kS1 = {0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9}`, scale `0.088388348f` — note irrational $1/\sqrt{128}$ vs Harmony's exact $1/\sqrt{64} = 0.125$).

### 2.2 Exact Bit-Level Table-Free Decode Math (`c2` Hash)

Every 128-weight stream wraps circularly (tail-biting). Pair `p ∈ [0..63]` (weights `2p, 2p+1`) reads an overlapping `L`-bit window `w` at bit offset `p * k (mod 64 * k)`:
- **`TQT` (`L=18`, `k=8`, `tqt_decode.cuh:12-17`):**
  ```c
  uint32_t x  = v * 0xDE6C4000u + 0x9F054000u;     // (w * 0x9E3779B1 + 0x7F4A7C15) << 14
  uint32_t y  = rotl32(x, 16);
  uint32_t z  = y * 0x2C1B3C6Du + 0x9E3779B9u;
  uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
  half2 out   = __hadd2((z & 0x8FFF8FFFu) ^ 0x3B603B60u,
                        (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u); // * scale
  ```
- **`FNT-k` (`L=16`, `k ∈ {4..8}`, `trellis_common.cuh:25-29`):**
  ```c
  uint32_t y  = (w * 0x9E3779B1u + 0x7F4A7C15u) & 0xFFFFu; // 16-bit! High half = 0
  uint32_t z  = y * 0x2C1B3C6Du + 0x9E3779B9u;             // u16 * u32 -> u32
  uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;             // u32 * u32 -> low u32
  half2 out   = __hadd2((z & 0x8FFF8FFFu) ^ 0x3B603B60u,
                        (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u); // * scale
  ```
- **Why `(v & 0x8FFF) ^ 0x3B60` works:** Keeps random sign bit `15`, random 2 exponent LSBs `[11:10]`, random 10 mantissa bits `[9:0]`, and forces exponent bits `[14:12] = 011` (`exp ∈ {12..15}` → magnitude `[0.125, 2.0)`, **zero subnormals, zero NaN/Inf!**). Summing two independent samples (`z`, `z2`) gives an approximately Gaussian pair (**kurtosis `2.88`**, uncorrelated).
- **Backend Coverage in `tqllm`:** Fast kernels exist for **CUDA only** (`tqt.cu`, `fnt.cu`, `fnt_kernels.cuh`, `volta_trellis.cuh`). **Metal** handles `kv_tcq` + `NAX` affine (`src/backends/metal/`); **Android** (`src/backends/android/README.md`) is an empty placeholder. **CPU** has only a slow reference decoder (`dequant.cpp`, `tests/cpu_tqt_miss.cpp`; confirmed verbatim by [`docs/guides/fnt.md:118`](https://github.com/turbo-tan/tqllm/blob/main/docs/guides/fnt.md#L118): *"there is no fast CPU decoder for the trellis code"*).
- **Note on `TQT-v2`:** Published checkpoint family (e.g. `YTan2000/Qwen4.0-35B-A3B-TQ`, `13,082` downloads, embedded MTP; `FNT v2` in PR `#115/#124` shifts rates from shallow `gate/up` → deep `down` with `--ab 32,32` tail-biting warmup; **`TQT2`** `tqt2-c1-v1` in `tqt_decode.cuh:19` uses the same `L=16` hash for 2-bit/3-bit Inkling experts).

---

## 3. Exact Hexagon v81 HVX & ARM64 NEON ALU Ceiling Calculation

### 3.1 Per-128-Weight Instruction Count (`128 w = 64 pairs = 2 × 128B HVX uint32 vectors`)

**Critical Hexagon HVX ISA constraint:** HVX lacks a single-cycle `u32 × u32 → low u32` instruction; a full 32-bit constant multiply requires **2 multiply-pipe ops** (`vmpyie.w(Vu.w, Vc_lo.uh)` + `vmpyieo.h(Vu.h, Vc_hi.h)`). However, in `FNT` (`L=16`), `y` is masked to 16 bits, saving **2 MPY ops/vector** (`4` per 128w) vs `TQT` (`L=18`)! Furthermore, because `c2` decodes straight to **FP16**, it **cannot use `vrmpy.ub.b`** (128 INT8 MACs/op) and must accumulate via `Vdd.qf32 = vmpy(Vu.hf, Vv.hf)` + `2× vadd.qf32`.

| Stage (per **128 weights**, **0 `vgather`!**) | `W4_G64` (Harmony v1/v2) | `W3_G64` (Harmony) | `FNT4/FNT8` (`L=16`, aligned) | `FNT5/6/7` (`L=16`, unaligned) | `TQT` (`L=18`, `k=8`) |
|---|---:|---:|---:|---:|---:|
| Window extract (`valign`/`vlsr`/`vasl`/`vor`/`vdelta`) | `1` (`vlsr.uh+vand`) | `2` (`lo2+hi1`) | `10–12` | `16–20` | `12` |
| Hash multiplies (`vmpyi.h` / `vmpyie.w` / `vmpyieo.h`) | `0` | `0` | **`8`** (`2×(1+1+2)`) | **`8`** | **`12`** (`2×(2+2+2)`) |
| Hash add / mask / xor (`vadd`, `vand`, `vxor`) | `0` | `0` | `14` (`2×(3+4)`) | `14` | `16` (`+rotl16`) |
| FP16 pair sum (`vadd.qf16` + opt `vcvt.hf`) | `0` | `0` | `2–4` | `2–4` | `2–4` |
| Dot product (`vrmpy` vs `vmpy.qf32` + `2×vadd.qf32`) | **`1`** (`vrmpy.ub.b`) | **`1`** | `6` (`2` MPY + `4` ADD) | `6` | `6` |
| **Total HVX Vector Ops / 128w** | **`2`** *(unpack+dot)* | **`3`** | **`~40–42`** | **`~46–50`** | **`~48–50`** |
| **Critical MPY-pipe Ops / 128w** (`V2/V3`) | **`1`** | **`1`** | **`10`** (`12` w/ `vadd.qf16`) | **`10`** (`12`) | **`14`** (`16`) |
| **VLIW Packets / 128w** (ideal 4-slot / realistic w/ lat.) | `2.0` / **`3.38`** (`13.3` fused row*) | `3.0` / **`4.98`** | `14` / **`24`** | `18` / **`30`** | `18` / **`30`** |

*\*Anchored directly to measured SM8850 silicon (`#25`, `#97`, `#198`): `W4_G64→i8` unpack = `320 GB/s`, `W3_G64→i8` = `163.1 GB/s`, full fused `K=2048` `W4_G64` row (`1,088 B`) = `213 pcyc` (`13.3 pcyc/128w` incl. loads, scale, loop, reduction).*

### 3.2 Aggregate Throughput & `K=1` Active-Expert Wall Time (`1.0066B` active weights = `7.864M × 128w` blocks/tok)

| Format (`bpw`) | `B / 128w` | Active MB/tok (`40×8×3`) | `uDMA` Time @ `75.36 GB/s` | HVX Ideal (`8×2.112G`) | HVX Realistic (`8 HVX`) | HVX 4-Pipe Limit (`4 HVX`) | Realistic Active Time (`8 HVX`) | Regime on SM8850 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`W4_G64`** (`4.250`, fused `#198`) | `68.0` | `534.8 MB` | **`7.10 ms`** | `191.5 GB/s` | **`86.4 GB/s`** | `43.2 GB/s` | **`6.20 ms`** | **✅ DDR-bound** (`320` unpack-only) |
| **`W3_G64`** (`3.250`, unpack ref) | `52.0` | `408.9 MB` | **`5.43 ms`** | `292.9 GB/s` | `176.4 GB/s`* | `88.2 GB/s`* | **`~6.0 ms`** | **✅ Near DDR-bound** |
| **`FNT4/512`** (`2.031`, `k=4`) | `32.5` | `255.6 MB` | `3.39 ms` | `39.2 GB/s` | **`22.9 GB/s`** | `11.4 GB/s` | **`11.17 ms`** | **❌ ALU-bound (`3.3×`)** |
| **`FNT5/512`** (`2.531`, `k=5`) | `40.5` | `318.5 MB` | `4.23 ms` | `38.0 GB/s` | **`22.8 GB/s`** | `11.4 GB/s` | **`13.96 ms`** | **❌ ALU-bound (`3.3×`)** |
| **`FNT6/512`** (`3.031`, `k=6`) | `48.5` | `381.4 MB` | `5.06 ms` | `45.5 GB/s` | **`27.3 GB/s`** | `13.7 GB/s` | **`13.96 ms`** | **❌ ALU-bound (`2.8×`)** |
| **`FNT7/512`** (`3.531`, `k=7`) | `56.5` | `444.3 MB` | `5.90 ms` | `53.0 GB/s` | **`31.8 GB/s`** | `15.9 GB/s` | **`13.96 ms`** | **❌ ALU-bound (`2.4×`)** |
| **`FNT8/512`** (`4.031`, `k=8`) | `64.5` | `507.2 MB` | `6.73 ms` | `77.8 GB/s` | **`45.4 GB/s`** | `22.7 GB/s` | **`11.17 ms`** | **❌ ALU-bound (`1.7×`)** |
| **`TQT`** (`4.125`, `L=18`) | `66.0` | `519.0 MB` | `6.89 ms` | `62.0 GB/s` | **`37.2 GB/s`** | `18.6 GB/s` | **`13.96 ms`** | **❌ ALU-bound (`2.0×`)** |
| **`FNT-i8` (proposed 16b HVX)** | `48.5` (`3.03b`) | `381.4 MB` | `5.06 ms` | `~95 GB/s` | **`~70–82 GB/s`** | `~38 GB/s` | **`~4.7–5.5 ms`** | **✅ DDR-bound target!** |

*\*`W3_G64` row shows unpack-only BW (`163.1 GB/s` measured on silicon); add dot/scale for ~`6 ms` active.*
- **Oryon ARM64 NEON (`6T [2..7]` @ `~3.63 GHz`, native 1-cycle `mul.4s`):** Even with native 32-bit `vmulq_u32`, `FNT-k` requires `~18` NEON ops per `uint32x4_t` (8 weights) = **`288` ops / 128w**. At `~4` NEON pipes/core (`87.1 Gops/s` total), peak input BW is **`12.2 GB/s` (`FNT5`) / `14.7 GB/s` (`FNT6`) / `19.5 GB/s` (`FNT8`)** — **`3.7–6.0×` slower than `72.98 GB/s` `W4_G64` NEON**! (Same ALU-bound bottleneck as `EXL3` `227 GB/s` on RTX 3090 reported in `#150`!)
- **Prefill (`K ≥ 16`, HMX `27.41 TFLOPS`):** Dequantizing `FNT` once per expert into VTCM FP16 crotons is **amortized across `M` tokens** (`~11 ms / M`!), so `FNT` **matches `W4_G64` prefill speed** whenever `M ≥ 8`!

---

## 4. Quality-vs-Size & 16 GB RAM Residency vs Harmony v2

### 4.1 Published `tqllm` KLD / PPL Benchmarks (Primary Sources — Note Different Reference Corpora!)

1. **`Qwen4-35B-A3B` Routed Experts — PR [`#135`](https://github.com/turbo-tan/tqllm/pull/135)** (WT2 `8×2048` tok, vs `ggml-org Q4_K_M` with `Q8_0` experts ref, PPL `5.369`, 1× RTX 3090):
   | Variant | Expert `bpw` | GGUF File* | Mean KLD | 99% KLD | Top-1 % | PPL | GSM8K-50 | Decode (short / 32K / 121K) |
   |---|---:|---:|---:|---:|---:|---:|---:|---|
   | `Q4_K_M` (`ggml-org`) | `4.84` | `36.0 GB` | `0.0475` | `0.570` | `92.08%` | `5.419` | `49/50` | `187.9 / 170.9 / 146.2` |
   | `FNT B` (`FNT8/512` all) | **`4.03`** | `32.7 GB` | **`0.0425`** (`−10.5%`) | `0.471` | `92.67%` | `5.400` | `48/50` | **`216.3 / 197.4 / —`** (`+15%`) |
   | **`FNT B+`** (`FNT8/512` + 20 `Q6_K` downs) | **`4.45`** | `34.4 GB` | **`0.0358`** (`−24.6%`) | **`0.405`** | **`92.79%`** | **`5.374`** | `49/50` | **`209.7 / 202.9 / 168.0`** (`+12–19%`) |
   | `FNT B7+` (`FNT7/512` + `Q6_K` downs) | `4.12` | `33.1 GB` | `0.0470` | `0.572` | `92.06%` | `5.369` | `47/50` | `214.6 / 195.5 / —` |
   *\*`PR #135` notes `FNT8` vs `Q4_K` median expert output error ratio was **`0.17–0.46×` on `gate/up`**, `0.78×` on `Q4_K` `down`, but **`9.4–9.6×` worse than `Q6_K` `down`** — confirming Harmony should NEVER replace top sensitive `Q8/W6` `down` projections with 4-bit trellis!*
2. **`Qwen3.8-Flash-Next` (`125B` MoE) — [`docs/guides/fnt.md`](https://github.com/turbo-tan/tqllm/blob/main/docs/guides/fnt.md) & PR `#115`** (WT2 `8×2048` vs `Q8_0`-expert ref):
   - `ISTA GSQ-RCO IQ3_XXS` (`2.84 bpw`, `47.04 GB`): **KLD `0.1981`** (`88.98%` top-1, PPL `2.1578`)
   - **`FNT v1` (`2.48 bpw`, `41.52 GB`, `−5.52 GB`!):** **KLD `0.1451` (`−26.8%`!)** (`90.60%` top-1, PPL `2.0947`)
   - **`FNT v2` (`2.48 bpw`, `41.57 GB`, shallow `gu` → deep `dn` + `FNT-kX`):** **KLD `0.1361` (`−31.3%`!)** (`91.18%` top-1, PPL `2.0912`)
3. **`Qwen3.8-27B` Dense (`14.72 GB`, `4.125 bpw`) — [`docs/guides/tqt.md`](https://github.com/turbo-tan/tqllm/blob/main/docs/guides/tqt.md):**
   - Stock `TQ_L`: KLD **`0.0245`** (`94.17%`) → `TQV-12` (4D codebook + encoder opts): **`0.0168`** (`95.00%`) → **`TQT` (`306`): `0.0134` (`−45.3%` KLD vs scalar `TQ4`!, `95.60%` top-1!)**, only `1.7–2.0%` slower on RTX 3090!

### 4.2 Direct Projection vs Harmony v2 + 16 GB Redmagic 11 Pro `dma40` Residency

*(Assumes `0.40 GiB` KV/scratch/DFlash2 + `1.64 GiB` (`1.763 GB`) `W6` dense+`lm` or `2.07 GiB` (`2.221 GB`) `Q8` dense+`lm`; `32.212B` routed experts; UFS 4.1 `3.55 GB/s`.)*

| Pack / Projected Config | Exp `bpw` | Exp Size (`GiB`) | Total Trunk (`GiB`, w/ `W6` / `Q8` d) | Expert Fit @ `9.0 GiB` `dma40` | Expert Fit @ `10.5 GiB` `dma40` | Measured / Est. Harmony-Corpus KLD* | Cold-Miss vs ALU Trade |
|---|---:|---:|---:|---:|---:|---:|---|
| **Harmony `W4_max_v2`** *(meas.)* | `4.27` | `16.00` | `19.77` (`21.23 GB` w/ emb+MTP) | `41%` | `50%` | **`0.06486`** *(measured)* | Zero ALU stall, heavy UFS if cold |
| **Harmony `A_iq_v2`** *(meas.)* | `~3.32` | `12.43` | `15.64` (`16.79 GB` w/ emb+MTP) | `56%` | `68%` | **`0.14100`** *(measured)* | Zero ALU stall, mod. UFS misses |
| **`FNT4/512` all** *(proj.)* | `2.031` | **`7.62`** | **`9.26` / `9.69`** | **`91.3%`** | **`100.0%`!!** | `~0.14–0.19` *(est., `−1 dB` vs `IQ2_S`)* | **0 ms UFS!** `+4.1 ms` ALU vs `W4` |
| **`FNT5/512` all** *(proj.)* | `2.531` | **`9.49`** | **`11.13` / `11.56`** | **`73.3%`** | **`89.1%`** | **`~0.095–0.125`** *(matches `W3_G64`!)* | **`~95–99%` Zipf hit!** Net WIN if UFS > `7 ms` |
| **`FNT5 gu / FNT6 dn`** *(proj.)* | `2.70` | **`10.12`** | **`11.76` / `12.19`** | **`68.8%`** | **`83.6%`** | **`~0.075–0.100`** *(beats `A_iq_v2`!)* | **Best 16 GB residency/IQ knee!** |
| **`FNT6 gu / FNT7 dn`** *(proj.)* | `3.20` | **`11.99`** | **`13.63` / `14.06`** | **`58.0%`** | **`70.5%`** | **`~0.045–0.062`** *(beats `W4_max_v2`!)* | `−3.2 GiB` smaller than `W4_max_v2`! |
| **`FNT8/512` + top `Q8` dn** | `4.05` | `15.18` | `16.82` / `17.25` | `45.8%` | `55.7%` | **`~0.032–0.044`** | `−25%` KLD vs `W4_max_v2`, `+4.1 ms` ALU |

*\*Projected KLD scales from Harmony's 4,096-tok 5-domain BF16 baseline (`eval_report.json`) using `FNT`'s verified `−2.0..−2.7 dB` Gaussian SQNR advantage + `PR #135` (`−24.6%` KLD) + `fnt.md` (`−26.8%` vs `IQ3_XXS`). Real pilot measurement required before committing!*

---

## 5. High-Value Non-Codec `tqllm v3.0.0` / `v3.0.1` Wins & Calibration Cost

### 5.1 Non-Codec Engineering Wins Mapped to Harmony
1. **`--damp-form median` + role-aware damping (`docs/guides/tqt.md:103-104`) — `ADOPT NOW`:** Damping GPTQ in units of **`median(diag(H))`** (`mix:0.1, gu:0.3, down:0.3, out:0.1`) instead of `mean(diag(H))` stops a handful of massive-activation channels from over-damping normal channels. Also confirmed on Flash-Next (`fnt.md:45-51`): **demoting shallow `gate/up` to fund deep `down` improves KLD (`−0.0090`)**, while demoting deep `gate/up` hurts badly (`+0.025 KLD`).
2. **PR `#168` MTP KV-Format Mismatch Bug — `AUDIT NOW`:** Switching trunk QSA KV to `qsa-q8q4` while leaving `blk.40` MTP in BF16 caused **0/3,234 drafts accepted** after long prefill (attention decoded BF16 rows as Q8/Q4!). Verify Harmony `blk.40` MTP KV stride/decoder matches its write format (`K8V4` vs `FP16`).
3. **`borrow_spare_bytes` (`384 MiB`, `v3.0.1`) + `MemAvailable >= 2 GiB` Guard (`v3.0.0`) — `ADOPT NOW`:** When prefill borrows expert cache slots (`T2`), leave explicit spare headroom (`384 MiB` on GPU; `max(1.5 GiB, 18% MemAvail)` on Android 16) to eliminate edited-turn / multi-turn OOMs; also slice large injection writes (`kInjSlice=512`).
4. **Multi-Threaded Prompt Park (`park_rt`) & Pooled Pinned QSA Host Memory (`v3.0.0`) — `ADOPT`:** Pooling pinned buffers instead of synchronous free/alloc cut `131K` park copy **`1.86×` (`1,773 → 951 ms`)** and `8Kpost` after `261K` **`4.95 → 3.02 s`**. Mirrors persistent `rpcmem` pools in Harmony!
5. **`MTP1207 d5..d7` & `DFlash2 Q4_0` (`v3.0.0`) — `TEST IN CCC`:** On 1× 3090, `DFlash2 Q4_0` hits **`506.3 peak / 437.4 med`** vs `DFlash2 Q8_0` **`514.1`** (`−1.5%` peak at half drafter size!); `MTP1207` scales to `d5` (V100 `237.1 med`), `d6` (3090 `445.9 med`), `d7` (GB10 `165.6`). *(On SM8850, watch verify `moe_miss` inflation via `HeteroSpec`!)*
6. **Issue `#147` Korean Crash Validates Harmony `W1_SIGN`:** Static trimmed `--draft-vocab qwen4_40960.txt` crashed (`SIGILL`/OOB) on Korean thinking (no Hangul/CJK). Harmony's **full-248K `W1_SIGN` shortlist (`K=2048`)** is immune! *(Also note `CREDITS.md:28`: Gumbel-max per-row error screen enables **exact non-greedy sampling** from a cheap first pass!)*
7. **Other notable releases/PRs:** PR `#169` (`--turn-chunks fast` multi-turn prefill), `v2.2.0` QSA sort race fix (`6/8 → 8/8` needle retrieval at `38K–214K`), PR `#143` fused pre-rotated `gate+up+SwiGLU` prefill GEMM, and `100%` `--exact on` `d0 == d5` SHA parity across `UD-IQ4_XS` / `TQ_XS` / `UD-Q8_K_XL` / `TQT-v2` on **Tesla V100 (`sm_70`)**.

### 5.2 Calibration & Encoding Time Estimate on dual-V100 workstation (`2 × Tesla V100 16 GB`, `sm_70`)

| Encoder | Trellis Edge Evals / Pair (`2^L`) | Published RTX 3090 Time | Est. `2 × V100` (`sm_70`) Time* | VRAM / GPU |
|---|---:|---:|---:|---:|
| **`FNT-k/512` (`fnt_viterbi.cu`, `L=16`)** | `65,536` (`2^{16-k} × 2^k`) | `~2 min/layer` (`~80 min` / 40L, PR `#135:96`) | **`~1.5–2.5 hours`** (all 10,240 experts + `~25 min` capture!) | `< 6 GB` (8–16 exps/chunk) |
| **`TQT` (`tqt_viterbi.cu`, `L=18`, `3` scales)** | `262,144` (`1024 × 256`, `4×` heavier) | `~290 s/layer` (`5.6 h` / 64L dense 27B) | **`~6–8 hours`** (`~1.9 h` at `--tqt-scales 1`) | `< 8 GB` |
| **3-Layer Pilot (`L00, L24, L36`, `FNT5/6/7` vs `FNT-i8`)** | `65,536` | `~6 min` | **`~10–15 min`!** | `< 4 GB` |

*\*RTX 3090 (`35.6 TFLOPS` FP32, `17.8 TOPS` INT32) vs `2 × V100` (`31.4 TFLOPS` FP32 = `0.88×`, `31.4 TOPS` INT32 = `1.76×`!). Note `tools/convert/qwen4exp/fnt_viterbi.cu` compiles cleanly via `nvcc` for `sm_70` (`TQT_ARCH=70`).*

### 5.3 Recommended Next Step (Strictly Post-Stage-4 / Post-`W4_max_v2` Ship)
1. **Do NOT delay Stage-4 or Harmony v2 ship** for trellis codecs.
2. **Run a 15-minute V3 pilot (Rule #1 real-data gate!)** on `L00, L24, L36` on dual-V100 workstation + 1 microbenchmark kernel on `hexagon-sim --mv81` / live SM8850 comparing:
   - `(a)` Verbatim `FNT5/6/512` (`fnt-c2w16-v1` FP16 decode) — confirm exact `pcyc/128w` (`~24–30` predicted).
   - `(b)` **HVX-native `FNT-i8`** (16-bit `vmpyi.h` hash → `int8` Irwin-Hall sum → `vrmpy.b.b`, `L=16`, `G=512`) — check if it holds `≥ 90%` of `FNT`'s `+2.0–2.5 dB` gain while staying **`≤ 10 pcyc/128w` (`≥ 75 GB/s` DDR-bound!)**.
   - **Ship condition:** Proceed to full 40-layer `Harmony v3` (`~11.8 GiB` `FNT5/6` fitting `~84%` of experts in `10.5 GiB` `dma40` at **`KLD < 0.09`**!) *only if* `FNT-i8` clears both `≤ 12 pcyc/128w` **and** `≥ +1.5 dB` OOS SQNR over `W3_G64` (or verbatim `FNT5/6` yields a net wall-clock win under real multi-topic UFS miss rates!).
