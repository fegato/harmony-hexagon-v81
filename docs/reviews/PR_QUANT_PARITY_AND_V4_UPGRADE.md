# FITQ / Quantizer Wire-Parity Gate & Harmony v4 (`FITQ v1.0.4`) Upgrade Spec

> **Author:** `hw-quant` | **Date:** 2026-12-13 | **Mode:** Strictly READ-ONLY on code & git (`0` source edits, `0` ADB calls, `0` immutable pack modifications)
> **Repos Checked:** `<github-mirror>` (`origin/pr/<N>`, base `1ff9cfc8`) vs canonical local truth `` (`hw_quant/v4/fitq_ref.h`, `include/q4_format.h`, `dsp/q4_fitq_ops.c`, `dsp/q4_fitq_v81.h`, `dsp/q4_dequant_ref.c`, `dsp/q4_matmul.c`, `dsp/qsa_attn.c`, `hw_quant/v4/V4_RAM95G_MANIFEST.json`, `hw_quant/v4/merge_v4_fitq_q4rm.py`).
> **Verification Proof:** Compiled real ISO C11 wire gate (`gcc -std=c11 -O3 -Wall -Wextra -Werror`) directly against `include/q4_format.h` + `hw_quant/v4/fitq_ref.h` + exhaustive Python IEEE-754 bit-exact verifier across `65,536` FP16 patterns, `50,025` BF16 patterns, `20,000` NR3 reciprocal points, `16,384` FITQ weights, `4,096` FWHT-64 entries, and `512` transpose lanes.

---

## Executive Summary & Verdicts

### Part 1 — Wire-Format & Numerical Parity Gate (`#4`, `#16`, `#18`, `#26[epilogue_512]`, `#50`, `#52` + Superseded `#38`, `#66`, `#78`)

| PR | Scope | Wire / Bit Parity | Numerical & Edge-Case Parity | Verdict | Required Pre-Merge Fixups (Wire / Numerical) |
|---:|---|---|---|---|---|
| **#18** | `FITQ t2` (`k1/k2/k4`) 100% MPY ceiling | **EXACT (`0/8,192` C11, `0/16,384` sim)** | Bit-exact `int32` (`max_abs=0`); preserves `SYA_K`, `0x87878787`, `unit_t2`, `c256=32347`, `128B FTQ1` | **PASS — GO AS-IS** | None (`0` wire/numerical changes needed). |
| **#4** | `FITQ t4` (`k1/k2/k4`) planar fine packing | **EXACT (`0/8,192` C11, `256×4` exhaustive `0` mism)** | Bit-exact `int32` (`max_abs=0`); matches upstream `06529180b5` `(fine_words[t>>2]>>(2*(t&3)))&0x03030303` | **PASS — GO AS-IS** | None (`0` wire/numerical changes needed). |
| **#16** | `vdeal` FWHT-64/128/512, `quant_i8_sum`, fused `SwiGLU+FWHT512+quant` | **EXACT (`0/4,096` `H_64`; `0`-ULP hex consts; exact sign bit order)** | `sfrecipa` immune to subnormal `-Inf`; RNE `[-127,127]`. **Minor edge gap:** `cmp.eq(r12,#0)` misses `NaN` (unlike C ref `!(amax > 0.0f)`) | **PASS WITH 3 FIXUPS** | (1) `moe_fused.c:2177`: guard `insign_off + 128u <= d_cap` (128B HVX read); (2) `q4_fitq_ops.c`: `noinline` C fallbacks (reclaim `2,816 B` stack) + rebase `moe_fused.c` onto `#2`; (3) optional: guard `NaN` (`cmp.gtu(r12, #0x7F800000)` -> zero path) in `quant_vec_i8_sum_asm`. |
| **#26** | `fitq_epilogue_512_asm` + `hc_write4` *(DROP `dma_engine.c`)* | **EXACT (`0/512` transpose; `0/63,488` finite FP16 incl. all `2,046` subnormals)** | `V6_vconv_sf_w` (`v.sf = v.w`) 0-ULP exact to `fq_i32_to_sf` across full `int32`; exact `int64` `bias_q/bias_r`; `0` `NG-ISA-11b` FTZ; **`2,176 B -> 0 B` stack!** | **PASS (SPLIT)** | **KEEP** `epilogue_512_asm` + `hc_write4` (add `d_elems < 32` guard). **DROP `dsp/dma_engine.c`** (`0` callers + 4 SM8850 DMA bugs). |
| **#50** | `Q8_G64` + `Q8_G512_PACK` (`TRELLIS32`) | **EXACT (`0/256 B` `vshuff(-2)` vs `q4_dequant_ref.c`; exact dual-group `sum_out`)** | RNE `[-127,127]` matches live HVX `q4_matmul.c` (`±1` vs scalar `q4_dequant_ref` HAFZ on exact `.5` ties); NR3 `max_ulp=2` over `[1e-30,1e30]`. **Exact overflow band found:** `amax ∈ (1.175e-38, 3.732e-37]` overflows `127/amax` to `+Inf`! | **PASS WITH 3 FIXUPS** | (1) Bump `v21` `0x00800000 -> 0x04000000` (`~1.505e-36`, eliminates `127/amax` `+Inf` band!); (2) add `.S` `k < 128`/`512` guard + `k & 511` fallback in `q4_matmul.c`; (3) drop obsolete `moe_fused.c` hunk after `#2` (optional: upper-bound `0x7F800000` to zero `NaN`/`+Inf`). |
| **#52** | `K8V4_G64` / `INT8_SYM` / `BF16` KV store & load | **EXACT (`0/128 B` K8V4 nibbles; `0/50,025` BF16 RNE+qNaN; non-FTZ FP16 scales)** | Zero `NG-ISA-11b` FTZ (uses C `q4_f32_to_f16_bits`/`q4_f16_to_f32_bits`); `1/sk` safe across ALL finite FP16 scales (`sk >= 2^-24`). **Confirmed `NaN` bleed:** `NaN -> 0x7F` overflows `vasl.h #4` (`[0x7F,0x05]<<4 -> [0xF0,0x57]`)! | **PASS WITH 3 FIXUPS** | (1) Remove `2,048 B` `vc_tmp[512]` FastRPC stack alloc in `qsa_attn.c`; (2) plumb `use_ref` (unhide `qsa_clamp_i32`); (3) mask `v5 = vand(v5, 0x0F0F0F0F)` before `vasl.h #4` + `NaN` guard in `amax8`. *(Cross-check Verification on Issue `#81` before merge.)* |
| *#38* | *`Q8_G64`, `Q8_G512`, `vec_i8_sum`* | *Wire-valid* | *Subnormal `1e-40 -> -Inf`; slower than `#50` (`+3.4%/+15.2%`)* | **CLOSE (SUPERSEDED)** | Superseded by `#50` + `#16`. |
| *#66* | *`Q8_G64`, `Q8_G512`, `K8V4/INT8` KV* | *Wire-valid for Q8, **BROKEN for KV*** | **CRITICAL `NG-ISA-11b` FTZ bug:** `vmpy(v10.hf, 1.0h)` zeroes all 64 KV elems whenever `0 < amax < 0.007751` (K8) or `0 < av < 0.000458` (V4) while writing nonzero `sd`! Plus `1e-40 -> -Inf` & missed `moe_fused.c` | **REJECT & CLOSE** | Superseded by `#50` + `#52`/Issue `#81`. |
| *#78* | *`BF16` KV + gate-sigmoid* | *`0/50,025` BF16 exact; `max_rel=6.40e-7` sigmoid* | *Breaks `--ref-c` (`#ifndef __hexagon__` hides `qsa_sigmoid`)* | **CLOSE (DUPLICATE)** | 100% duplicated by `#52` + `#54`. |

### Part 2 — Harmony v4 (`hw_quant/v4/`) Upgrade to `Morrowmake/fitq v1.0.4` (`5c79229ec6`) & `layer_00..23.pt` Verdict

- **Existing `layer_00..23.pt` (`24/41` layers, `4.58 GiB`, encoded Dec 9 on `v1.0.1` `06529180b5`):** **SUPERSEDE WITH A FRESH FULL 40L `FITQ v1.0.4` RUN** (archive `out_ram95g/` as read-only backup; **do NOT mix `v1.0.1` and `v1.0.4` layers in one `.q4rm`**). Finishing `L24..L40` on `v1.0.1` costs `~40 min` A100-80GB (`136 s/L`) for a `~1.8×`-worse-KL uniform-`t2` checkpoint with `W4_G64` `lm_head` (violating `NG-QUANT-03`), whereas `v1.0.4` (`5c79229ec6`) slashes KL **`-43.6%` to `-47.5%` at `+0 B`** AND encodes **`1.86×`–`3×` faster** (`~45–55 min` for ALL 40L on A100-80GB via `syav_fused` + `pmfast32`, `~75–90 min` total incl. calibration + `2pt-fp32` sensitivity).
- **100% `FORMAT.md v1.0` Wire Compatibility Confirmed:** `arm17_fitq_v81.so` / `arm18_fitq_v81.so` run **`t2` (`qt=60`) + `t4` (`qt=63`)** at 100% bare-metal HVX VLIW ceiling today (`0` DSP code changes needed!). Restrict `v1.0.4` routed `--role-widths` to **`{t2, t4}`** for immediate `arm18` zero-fallback speed (or unlock `{t2, t2p5, t3, t4}` only after `arm19` adds `t2p5/t3` HVX `.S` kernels + fixes two `unit_t2p5`/`unit_t3` rounding constants caught in `merge_v4_fitq_q4rm.py:114-115`!).

---

## 1. Canonical FITQ 1.0 Wire-Format Baseline Check

Verified directly by compiling and executing `test_c11_wire_gate.c` (`gcc -std=c11 -O3 -Wall -Wextra -Werror`) against `include\q4_format.h` and `hw_quant\v4\fitq_ref.h`, and cross-checking `1ff9cfc8` headers byte-for-byte:

```text
C11_WIRE_GATE: sizeof(FTQ1)=128 unit_t2=0.018788150 unit_t4=0.12019884 c256_t2=32347 c256_t4=7296 t2_mism=0/512 (8192w) t4_mism=0/512 (8192w)
```

| Invariant | Canonical Truth (`fitq_ref.h` / `q4_format.h` / `q4_fitq_v81.h` / `V4_RAM95G_MANIFEST.json`) | IEEE-754 Hex / Exact Value | Verified Across PRs `#4, #16, #18, #26` |
|---|---|---|---|
| `FTQ1` Header Size & Padding | `q4_fitq_mat_hdr_t`: 44 B fields + `reserved[84]` = **`128 B`** (`_Static_assert`) | `magic = 0x31515446` (`"FTQ1"`) | **EXACT** (untouched by all 4 PRs; `1ff9cfc8` identical to local) |
| QTypes & Layout Enum | `Q4_QT_HVX_FITQ_{T2,T2P5,T3,T4} = 60, 61, 62, 63`; `Q4_LAYOUT_HVX_FITQ32 = 7` | `W_c ∈ {16, 20, 24, 32}` | **EXACT** |
| `unit_t2` / `c256_t2` | `0.018788149f` (`0.018788149145457823`) / `32347` (`126.35546875 * 256`) | `0x3C99E99B` (`0` ULP diff) | **EXACT** (zero stale constants anywhere) |
| `unit_t4` / `c256_t4` | `0.12019884f` (`0.12019883841276169`) / `7296` (`28.5 * 256`) | `0x3DF62ACF` (`0` ULP diff) | **EXACT** |
| `SyAv` Multipliers & Mask | `SYA_K = {0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED}`; `0x87878787` | `r1 + y + (y << 4)` mod $2^{32}$ | **EXACT** (`PR #18`) |
| `Q3` (`t4`) Multipliers & Fine Packing | `Q3_K0 = {0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423}`<br>`Q3_K1 = {0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37}` | `f_word = (fine_words[t>>2] >> (2*(t&3))) & 0x03030303u; q = c + (f_word << 2)` | **EXACT** (`PR #4`, upstream `06529180b5` 4-lane planar) |
| Sign Bitmask Bit Order | Little-endian bit `(i & 7)` of byte `(i >> 3)` == `1` means `-1.0f` | `vasl(vsplat(w), [31..0]) & 0x80000000` | **EXACT** (`PR #16`) |
| **BONUS CATCH in `merge_v4_fitq_q4rm.py:114-115`** | `fitq_ref.h:52-53`: `unit_t2p5 = 0.020539405f` (`0x3CA84241`), `unit_t3 = 0.020899745f` (`0x3CAB35F1`) | `merge_v4_fitq_q4rm.py` had rounded defaults `0.020539000` (`217` ULP off) & `0.020900000` (`137` ULP off) | **Fix during v1.0.4 upgrade** (harmless for `t2`/`t4` which had `0` ULP diff, critical once `t2p5`/`t3` are enabled!) |

---

## 2. Per-PR Wire-Format & Numerical Parity Audit

### 2.1 PR `#18` (`FITQ t2 k1/k2/k4` 100% MPY VLIW Ceiling — `dsp/asm/hvx_fitq_v81.S`) — **PASS (GO AS-IS)**
- **Wire & Bit Parity:** Single-file `.S` reschedule (`+218/-153`). Verified all 4 `SYA_K` constants, `0x87878787`, circular `kS=8` MSB-first 32-bit window (`wp = coarse[(r-1)&15]`, `wc = coarse[r]`), and `FITQ_TILE32` (`u32[16][32]`) stride (`2,048 B/k-tile`).
- **Delayed-`q2` Pipeline & Cursor Audit:**
  - `t2_k1`: Exploits Hexagon VLIW packet read-before-write (`v13 += v8` reads old `v8` while `v8 = vlsr(wc, #16)` writes new `v8` in the same packet) and flushes row 15's deferred `q2` in the 2-packet loop epilogue. Simulated across 2 k-tiles (`16,384` weights / `512` rows): **`max_abs_i32 = 0`**.
  - `t2_k2` & `t2_k4`: Ping-ponged accumulators + `add(r20..r23, #-1920)` rewind (`15 × 128 B`) match the 15 post-incremented stores + 1 non-incremented final store (`16 × 128 B = 2,048 B` per token slice). Base `.Lt2_k4_loop` confirmed to reload read cursors `r2 = r20; r3 = r21` on every k-tile.
- **Verdict:** **0/8,192 wire diff, 0 numerical drift, 0 fixups.**

### 2.2 PR `#4` (`FITQ t4 k1/k2/k4` — `hvx_fitq_v81.S`, `q4_fitq_ops.c`, `q4_fitq_v81.h`, `test_fitq_sim.c`) — **PASS (GO AS-IS)**
- **Upstream `06529180b5` 4-Lane Planar Fine-Packing Identity:** Exhaustively verified across all `256` byte values × `4` phases (`1,024/1,024` exact, **`mism = 0`**):
  - `p=0`: `(fw & 0x03030303) << 2` == `((fw >> 0) & 0x03030303) << 2`
  - `p=1`: `fw & 0x0C0C0C0C` == `((fw >> 2) & 0x03030303) << 2` *(0 shift ops!)*
  - `p=2`: `(fw >> 2) & 0x0C0C0C0C` == `((fw >> 4) & 0x03030303) << 2`
  - `p=3`: `(fw >> 4) & 0x0C0C0C0C` == `((fw >> 6) & 0x03030303) << 2`
- **Coarse Window & OOB Check:** Confirmed all 4 phase passes (`ph=0..3`) perform exact circular wrap from `coarse[15]`/`coarse[r-1]`, exact 16 `coarse` + 16 `fine` loads (`do_ld_f=0` on step 14 for `ph>=2` → **0 OOB reads**), and `q ∈ [0..57]` never overflows signed `int8` (`vrmpy(q.ub, a.b)` exact without `0x80` XOR). Simulated against C11 `fitq_decode_tile32_lane` (`8,192w`) and multi-ktile Python (`16,384w`): **`max_abs_i32 = 0`**.
- **Verdict:** **0/8,192 wire diff, 0 numerical drift, 0 fixups.**

### 2.3 PR `#16` (`vdeal` FWHT-64/128/512 + `quant_vec_i8_sum_asm` + Fused `SwiGLU+FWHT512+quant`) — **PASS WITH 3 FIXUPS**
- **Bit-Exact Verification:**
  - **6-iter `vdeal(#-4)` FWHT-64:** Verified on the full `64×64` identity matrix against Sylvester $H_{64}$: **`0 / 4,096` mismatches (`max_abs = 0.0`)**!
  - **IEEE-754 FP32 Constants:** All 4 constants verified **`0` ULP exact**: `1/sqrt(128) = 0x3DB504F3`, `1/sqrt(512) = 0x3D3504F3`, `1/127 = 0x3C010204`, `1/(127*sqrt(512)) = 0x39B671D7` (algebraic `1/sqrt(512)` folding into `scale_out` saves 16 `vmpy`s per block with zero precision loss), plus exact Cody-Waite `-ln2 = 0xBF317200 + 0xB5BFBE8E`.
  - **Sign Bitmask (`APPLY_SIGN_1`):** Shift table `[31, 30, ..., 0]` with `vasl(vsplat(w), tbl) & 0x80000000` maps bit `k` of `w` (`lane k`) to bit 31 — exact match to canonical `q4_fitq_ops.c:91` and `V4_RAM95G_MANIFEST.json`.
  - **Quantization (`QUANT4_I8_SUM` + `SFRECIPA_127`):** Exact RNE (`0x4B400000`), symmetric integer clamp `[-127, 127]`, contiguous `vpacke`, exact `vrmpy(vb, 0x01010101)` `sum_a`. Uses hardware `sffixupn/sffixupd + sfrecipa` — **immune** to the subnormal `-Inf` bug in `#38`/`#66` and `#50`'s `1e-37` `+Inf` band!
- **Edge Case & Required Fixups:**
  1. **128B HVX Over-Read Guard (`dsp/moe_fused.c:2177`):** PR `#16` checks `hd->insign_off + 64u <= d_cap` before calling `q4_fitq_copy_128b(..., 64u)`, which performs a full **128-byte HVX `vmem` load**. Change to `hd->insign_off + 128u <= d_cap` (matching canonical `fitq_copy_section_safe` in `q4_fitq_ops.c:132-140`).
  2. **Rebase & Stack Hygiene (`dsp/moe_fused.c` & `dsp/q4_fitq_ops.c`):** Rebase `moe_fused.c` onto Wave-0 `#2` (`q4_hvx_silu_mul_f32_v81`), and mark the C-HVX fallbacks in `q4_fitq_ops.c` `__attribute__((noinline))` to reclaim `2,816 B` of FastRPC stack (per `PR_REVIEW_CLUSTER_A_C.md`).
  3. **Subtle `NaN` Zero-Guard Discrepancy (Low Risk, 2-op Fix):** Canonical `q4_fitq_ops.c:379` uses `if (!(amax > 0.0f))` which routes BOTH `0.0f` and `NaN` to the zero-output path, whereas `PR #16`'s `cmp.eq(r12, #0)` only catches `±0.0f` (`NaN` has `r12 > 0x7F800000 != 0` and enters `.Lqi8s_nz`). Optional 1-insn tightening: guard `p0 = cmp.gtu(r12, #0); p1 = cmp.gtu(r_inf, r12)` (`0 < amax < +Inf`).

### 2.4 PR `#26` (`q4_hvx_fitq_epilogue_512_asm_v81` + `hc_write4`, DROP `dma_engine.c`) — **PASS (SPLIT)**
- **Bit-Exact Verification of `q4_hvx_fitq_epilogue_512_asm_v81`:**
  - **4-Stage `16×32` `vshuff(-4/-8/-16/-32)` Transpose:** Simulated across all 512 swizzled elements `acc_swz[r*32 + lane] -> linear[lane*16 + r]`: **`0 / 512` permutation mismatches**!
  - **Non-FTZ Sterbenz FP16→FP32 (`NG-ISA-11b` Clean):** Simulated `(0x3F000000 | em) - 0.5f` with `vmin_n = 0x0400` and `vebias = 0x0001C000` across **all `63,488` finite IEEE-754 binary16 values** (including all `2,046` subnormals and `±0.0h`): **`0 / 63,488` ULP mismatches** against canonical `q4_f16_to_f32_bits`!
  - **`V6_vconv_sf_w` (`\vlo.sf = \vlo.w`) vs `fq_i32_to_sf`:** Standard released Hexagon v68+/v81 hardware IEEE-754 RNE `int32 -> float` conversion (NOT experimental `-mhvx-ieee-fp`, `0` `NG-ISA-01` errata), 0-ULP bit-identical to `fq_i32_to_sf` and scalar `(float)` across the full signed 32-bit range `[-2^31, 2^31-1]`, while shrinking `q4_hvx_fitq_epilogue_512_v81` stack from **`2,176 B -> 0 B`**!
  - **Exact `int64` DC Removal:** C wrapper retains exact `bias256 = (int64_t)sum_a * c256`, `bias_r_i = bias256 & 255`, `bias_q = (bias256 - bias_r_i) >> 8`, `bias_r = bias_r_i * (1/256.0f)`.
- **Split Mandate:** Keep `epilogue_512_asm` + `hc_write4` (add `d_elems < 32` guard); **DROP `dsp/dma_engine.c`** (`0` callers + 4 SM8850 silicon bugs verified in `PR_REVIEW_CLUSTER_A_C.md`).

### 2.5 PR `#50` (`Q8_G64` + `Q8_G512_PACK` — Winning Activation Quantizer) — **PASS WITH 3 FIXUPS**
- **Wire Format & Rounding Audit:**
  - **Rounding Mode:** Uses IEEE RNE (`0x4B400000` `1.5 * 2^23`), **0-bit exact match** to existing live HVX `dsp/q4_matmul.c:51` and `dsp/q4_fitq_ops.c:401`. *(Documented parity note: scalar `dsp/q4_dequant_ref.c:230,1028` uses round-half-away-from-zero `(v >= 0) ? (v + 0.5f) : (v - 0.5f)`, which differs by `±1 LSB` on exact even-adjacent half-integers `±0.5, ±2.5, ...` — expected and covered by `test_kernels_sim.c`'s `dq <= 1` tolerance.)*
  - **Clamp Bounds:** Symmetric `[-127.0f, +127.0f]` via errata-free `vcmp.gt + vmux` (`0` `NG-ISA-01`) + contiguous `vpack:sat`.
  - **`TRELLIS32` `vshuff(-2)` Pack (`q4_hvx_quant_q8_g512_pack_v81`):** Simulated against `dsp/q4_dequant_ref.c:236-247` (`dst[p] = q0[2p] | (q0[2p+1]<<8) | (q1[2p]<<16) | (q1[2p+1]<<24)`): **`0 / 256` byte mismatches**!
  - **`Q8_G64` Dual-Group `sum_out` Reduction:** Verified parallel `vror` by `32, 16, 8, 4` bytes (`8, 4, 2, 1` words) on `vrmpy(q, 0x01010101)` produces exact sum of group 0 (`words 0..15`) at lane 0 and group 1 (`words 16..31`) at lane 16 with zero cross-group contamination.
- **Exact NR3 Accuracy & Subnormal/Overflow Boundary Audit (`0x7EF311C3`, 3 NR steps):**
  - Over `20,000` normal floats in `[1e-30, 1e30]`: **`max_ulp = 2`** for both `1/amax` and `127/amax` (`<= 1.2e-7` relative error).
  - **Exact Threshold Matrix (Measured Bit-Exact in IEEE-754 FP32):**

| `amax` Input | Hex | PR `#50` (`inv=127/amax`) | PR `#52` (`inv=1/sk`) | PR `#38` (`inv=127/amax`) | PR `#66` (`inv=127/amax`) |
|---|---|---:|---:|---:|---:|
| `0.0` | `0x00000000` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` *(internal `NaN` muxed out)* |
| `1.4e-45` (min sub) | `0x00000001` | `0.000e+00` | `0.000e+00` | **`-inf` (BUG)** | **`-inf` (BUG)** |
| `1.0e-40` | `0x000116C2` | `0.000e+00` | `0.000e+00` | **`-inf` (BUG)** | **`-inf` (BUG)** |
| `1.175e-38` (`min_norm`) | `0x00800000` | `0.000e+00` | `0.000e+00` | **`+inf` (BUG)** | **`+inf` (BUG)** |
| `1.175e-38 + 1 ULP` | `0x00800001` | **`+inf` (FIX)** | `8.507e+37` | **`+inf` (BUG)** | **`+inf` (BUG)** |
| `3.73e-37` | `0x02FDD9C4` | **`+inf` (FIX)** | `2.681e+36` | **`+inf` (BUG)** | **`+inf` (BUG)** |
| `3.74e-37` | `0x02FE87FD` | `3.396e+38` | `2.674e+36` | `3.396e+38` | `3.396e+38` |
| `1.505e-36` (`0x04000000`) | `0x04000000` | `8.441e+37` | `6.646e+35` | `8.441e+37` | `8.441e+37` |
| `2^-24` (FP16 min sub) | `0x33800000` | `2.131e+09` | `1.678e+07` | `2.131e+09` | `2.131e+09` |
| `1.0` | `0x3F800000` | `1.270e+02` | `1.000e+00` | `1.270e+02` | `1.270e+02` |
| `+Inf` / `qNaN` | `0x7F800000` / `0x7FC00000` | `-inf` / `nan` | `-inf` / `nan` | `-inf` / `0.0` | `-inf` / `0.0` |

  - **Required Fixups:** (1) Bump `v21` from `0x00800000` to **`0x04000000` (`~1.505e-36`)** — completely eliminates the `amax ∈ (1.175e-38, 3.732e-37]` overflow band where `127.0f / amax > FLT_MAX`; (2) add `.S` entry guards `k < 128`/`512` + `k & 511` fallback in `q4_matmul.c`; (3) drop obsolete `moe_fused.c` hunk after `#2` (optional: add `vcmp.gt(0x7F800000, v10.w)` into `q2` to also zero `NaN`/`+Inf`).

### 2.6 PR `#52` (`K8V4_G64` / `INT8_SYM` / `BF16` KV Store & Load) — **PASS WITH 3 FIXUPS**
- **Wire Format & Numerical Parity:**
  - **FP16 Scales (`NG-ISA-11b` Clean):** Computes `sk16 = q4_f32_to_f16_bits(ak8[g] / 127.0f)`, `sv16 = q4_f32_to_f16_bits(av8[g] / 7.5f)` and exact non-FTZ round-trip `sk8[g] = q4_f16_to_f32_bits(sk16)` in C — **completely immune** to `#66`'s `NG-ISA-11b` FTZ bug! Because every nonzero FP16 scale satisfies `sk >= 2^-24 = 5.96e-8` (`0x33800000 > 0x00800000`), `1/sk <= 1.678e7` never overflows FP32 anywhere in the legal FP16 scale range.
  - **`K8V4_G64` Nibble Packing (`q4_hvx_kv_quant_v4_512_v81`):** Exact mid-riser formula `clamp(RNE((v - v_center) * iv + 7.5f), 0, 15)` packed via `vpacke`/`vpacko` + `vasl.h #4` + `vor`. Simulated against canonical `dsp/qsa_attn.c:151-153` (`q0 | (q1 << 4)`): **`0 / 128` byte (`0 / 256` nibble) mismatches**!
  - **`BF16` RNE Pack & Unpack (`q4_hvx_f32_to_bf16_512_v81`, `q4_hvx_bf16_to_f32_256_v81`):** Simulated across `50,025` patterns (ties-to-even `0x3F808000`/`0x3F818000`, `±0`, subnormals, `0x7F7FFFFF -> 0x7F80`, `±Inf`, `sNaN -> qNaN`, `-qNaN`) vs canonical `q4_dsp_internal.h:106-112`: **`0 / 50,025` bit mismatches**!
- **Confirmed 3 Required Fixups Before Merge (aligned with Cluster E-1 `#329`):**
  1. **Eliminate `2,048 B` Stack Array:** Remove `float vc_tmp[512]` in `dsp/qsa_attn.c:147` (FastRPC stack hazard — fuse `v_center` subtraction inside `kv_quant_v4` or reuse scratch).
  2. **Preserve `--ref-c`:** Plumb `use_ref` and remove `#ifndef __hexagon__` around `qsa_clamp_i32`.
  3. **Fix `NaN` Nibble-Shift Bleed:** Verified bit-exact that a `NaN` input lane bypasses `vcmp.gt` clamp -> `vsub.w(0x7FC00000, 0x4B400000) = 0x34800000` -> `vpack:sat = 0x7F` -> `vasl.h #4` overflows bit 7 into bit 8 (`[0x7F, 0x05] << 4 -> [0xF0, 0x57]`, corrupting the neighboring byte's low nibble!). Fix with `vand(v5, 0x0F0F0F0F)` before `vasl.h #4` + `!isfinite` guard in `amax8`. *(Coordinate with Verification's Issue `#81` check before selecting `#52` vs `#81`.)*

### 2.7 Appendix — Superseded / Rejected Quantizer PRs (`#38`, `#66`, `#78`, Audited Under `#314`)
- **PR `#38` (`CLOSE — SUPERSEDED`):** Wire-compatible RNE `[-127,127]`, but slower than `#50` (`+3.4%`/`+15.2%`), has `1e-40 -> -Inf` subnormal bug in `HVX_RECIP_127_V11`, and its `q4_fitq_ops.c` quantizer is superseded by `#16`'s `sfrecipa`-based `q4_hvx_quant_vec_i8_sum_asm_v81`.
- **PR `#66` (`REJECT & CLOSE`):** Slowest Q8 quantizer (`+18.1%`/`+31.9%`), misses `moe_fused.c` (8 `NG-ISA-01` hits left), `C3_RCP3_POS` omits pre-NR zero mux (overflows `0 -> +Inf -> NaN` internally + `1e-40 -> -Inf`), AND has a **critical `NG-ISA-11b` FP16 subnormal FTZ bug** at `hvx_elem_v81.S:566,801` (`vmpy(v10.hf, 1.0h)`): any KV group with `0 < amax < 0.007751` (INT8) or `0 < av < 0.000458` (V4) writes a nonzero FP16 scale `sd` then flushes `sk` to `0.0f`, silently zeroing all 64 KV elements!
- **PR `#78` (`CLOSE — DUPLICATE`):** `0/50,025` exact BF16 RNE and `max_rel = 6.40e-7` Chebyshev deg-5 gate-sigmoid over `[-100, +100]`, but 100% duplicated by `#52` + `#54` and breaks `--ref-c` (`#ifndef __hexagon__` hides `qsa_sigmoid`).

---

## 3. Harmony v4 (`hw_quant/v4/`) Upgrade Spec to `Morrowmake/fitq v1.0.4` (`5c79229ec6`)

### 3.1 Disposition of Existing `24/41` `layer_00..23.pt` Checkpoints (`hw_quant/v4/out_ram95g/`)

**Decision: SUPERSEDE with a fresh full 40-layer `FITQ v1.0.4` run (do NOT invest `~40 min` finishing `L24..L40` on `v1.0.1` as a shipping pack, and NEVER mix `v1.0.1` + `v1.0.4` layers in one `.q4rm`).**

| Metric | Option A: Finish `L24..L40` on `v1.0.1` (`06529180b5`) | Option B (**RECOMMENDED**): Fresh Full 40L `FITQ v1.0.4` (`5c79229ec6`) |
|---|---|---|
| **Remaining A100-80GB Wall Time** | `~38.5 min` encode (`17L × 136 s/L`) + `~10 min` merge = **`~48 min`** | `~25–35 min` calib + `2pt-fp32` sens + **`~45–55 min` encode** (`1.86×`–`3×` faster via `syav_fused`!) = **`~75–90 min`** (`~45–60 min` on H100) |
| **Calibration & Sensitivity** | External `gostar77` `radgram2` only; NO `2pt-fp32`, NO `single-doc`, NO `kl_mask.pt`, NO `conv1d` mask, NO `20×` winsorization | Full `v1.0.4`: `2pt-fp32` floor-cancelling sens, `--pack-mode single-doc`, `kl_mask.pt`, `conv1d` seam mask, `20.0×` median routed-energy winsorization, on-policy `self-calib` |
| **Bit Allocation** | Uniform `t2` on all `L00..L23` `gate_up` & 98% `down` (only `4–6` `t4`/layer by local 2S SQNR); `W4_G64` `lm_head` (**violates `NG-QUANT-03`!**) | Global sensitivity-optimal `{t2, t4}` allocation across all 40L (`--allow-lowbit`), protecting early layers `L00..L05` + sensitive `down_proj`, keeping **`W6_G64` `lm_head`** + **`BF16` `PLE_proj`**! |
| **Expected `Qwen4-35B-A3B` KL** | `~0.11–0.14` (pre-`v1.0.2` allocator + uniform early-layer `t2` + 4-bit `lm_head`) | **`~0.055–0.068` target** (`-43.6%` to `-47.5%` lower KL at `+0 B`, proven across `84/84` docs in `EXL3_VS_FITQ_DEC12_2026.md`!) |
| **Reuse of `layer_00..23.pt`?** | Only valid for a throwaway `v4.0` runtime smoke pack | **Not reusable** (`v1.0.4` changes BOTH per-layer bit widths AND `single-doc`/`kl_mask`/Schur-refit tile words on `L00..L23`). Archive `out_ram95g/` read-only. |

> **Sole Exception (Pragmatic Smoke Baseline):** ONLY finish `L24..L39` (skipping `lm_head_q4_g64.pt` and reusing `A_iq_v2.q4rm`'s `W6_G64` `lm_head`!) IF `arm18_fitq_v81.so` needs a full-40L `V4_fitq` binary for SM8850 tok/s bring-up **before** the A100/H100 `v1.0.4` calibration run is scheduled. Even then, label it `v4.0-smoke` and supersede it immediately with the `v1.0.4` pack.

---

### 3.2 Critical Runtime-Compatibility Constraint (`arm17` / `arm18_fitq_v81.so`)

Inspection of `dsp/q4_fitq_ops.c:531-555` confirms an essential architectural boundary:
- **Bare-metal Hexagon v81 HVX ASM (`0` scalar fallback) exists TODAY for:**
  - **Routed FITQ (`FTQ1` / `FITQ32`):** **`t2` (`code_id=0, qt=60`)** (`#18`: `10/12/16` pkts/row `k1/k2/k4`) and **`t4` (`code_id=3, qt=63`)** (`#4`: `16.99/8.07/5.01` pcyc/128w `k1/k2/k4`).
  - **FWHT Rotations (`q4_fitq_ops.c:481-503` + `#16`):** **`rot_in ∈ {128, 512}`**, **`rot_out ∈ {1, 128}`** (with strictly **per-expert `out_signs_dn`** per FITQ Issue `#1`!).
  - **Non-routed Backbone (`TILE32` / raw):** **`Q8_G64` (`qt=41`)**, **`W6_G64` (`qt=42`)**, **`W4_G64` (`qt=43`)**, **`BF16` (`qt=30`)**, **`W1_SIGN` (`qt=49`)**.
- **Scalar-only fallback TODAY (DO NOT emit in `arm18` pack!):** `t2p5` (`code_id=1, qt=61`) and `t3` (`code_id=2, qt=62`) validate cleanly in `fitq_read_validate_hdr()`, **but** execute `fitq_band_gemv_scalar()` (`~100×` slower!) until `arm19` adds `SyAv` 10-bit/12-bit HVX `.S` window extractors.

Therefore, our `v1.0.4` upgrade defines two clean, wire-identical tracks:
1. **Track 1 — Immediate Zero-DSP-Change `arm18` Pack (`V4.1_fitq_v104_ram10g_t2t4`):** Constrain `v1.0.4` routed `--role-widths` strictly to **`{t2, t4}`** (`rot_in=512`, `rot_out_gu=1`, `rot_out_dn=128`). **100% bare-metal HVX ASM on `arm18_fitq_v81.so` on Day 1 (`0` DSP code changes, `0` scalar fallbacks)!**
2. **Track 2 — Optional `arm19` Expansion (`{t2, t2p5, t3, t4}`):** Gate empirically on A100 (Gate C below); if unlocking `{t2p5, t3}` at fixed `9.85 GiB` cuts `84`-doc KL by `>= 0.004`, add ~120 lines of `t2p5`/`t3` `SyAv` `.S` kernels in `arm19` (same `SYA_K` hash, only 10b/12b window extract) and update `merge_v4_fitq_q4rm.py:114-115` `unit_t2p5`/`unit_t3` to `0.020539405f`/`0.020899745f`.

---

### 3.3 Exact `9.68–10.17 GiB` `dma40` Byte Budget (`0%` UFS Expert Misses + `Mia-v2` Backbone Protection)

All `40.96 GB` BF16 Engram (`O_DIRECT`) and `embed_tokens` (`int8row` / BF16 `O_DIRECT`, `< 0.05 ms/tok`) stay at `0 MiB` RAM; `27L` Vision `.q4v` stays lazy/`munmap`'d on text turns.

| Component | Exact Params | Format on `arm18_fitq_v81.so` | `Profile 1 (HC=Q8, 9.75 GiB)` | `Profile 2 (HC=Q8+More t4, 10.00 GiB)` | `Profile 3 (HC=BF16 Gate B, 10.05 GiB)` |
|---|---:|---|---:|---:|---:|
| **Routed MoE Base (`t2`, `2.0 bpw`)** | `32,212.3 M` | `FITQ t2` (`qt=60`, `FITQ32`) | `7,680.0 MiB` | `7,680.0 MiB` | `7,680.0 MiB` |
| **Routed `v1.0.4` Promoted `t4` (`+0.25 MiB/mat`)** | *(subset)* | `FITQ t4` (`qt=63`, `FITQ32`) | **`256.0 MiB`** (`1,024` mats) | **`512.0 MiB`** (`2,048` mats) | **`256.0 MiB`** (`1,024` mats) |
| **`FITQ` Routed Metadata (`s_row` + per-exp signs)** | — | `FTQ1` 128B-aligned | `64.4 MiB` | `64.4 MiB` | `64.4 MiB` |
| *Routed Subtotal (eff. bpw)* | *`32,212.3 M`* | *100% HVX ASM (`#18`+`#4`)* | ***`8,000.4 MiB` (`2.083b`)*** | ***`8,256.4 MiB` (`2.150b`)*** | ***`8,000.4 MiB` (`2.083b`)*** |
| **Critical Small Tensors (`routers`, `conv1d`, `in_proj_a/b`, norms)** | `~35 M` | Exact `BF16` / `F32` | `67.0 MiB` | `67.0 MiB` | `67.0 MiB` |
| **`ple_proj` (proven high-leverage in `Mia-v2`)** | `21.0 M` | **Exact `BF16`** (`+19 MiB` vs `Q8`) | `40.0 MiB` | `40.0 MiB` | `40.0 MiB` |
| **`hyper_connections` (`HC`)** | `343.0 M` | **`Q8_G64`** vs **Exact `BF16`** (Gate B) | `353.3 MiB` (`Q8_G64`) | `353.3 MiB` (`Q8_G64`) | **`654.2 MiB` (`BF16`)** |
| **`GDN` + `QSA` + `shared` + `qsa_indexer`** | `1,423.2 M` | **`W6_G64`** (from `A_iq_v2` / re-quant) | `1,060.5 MiB` | `1,060.5 MiB` | `1,060.5 MiB` |
| **`lm_head` (`248,320 × 2048` — `NG-QUANT-03` SAFE!)** | `508.6 M` | **`W6_G64`** (`+60.6 MiB` `W1_SIGN` opt.) | **`388.4 MiB`** *(no `W4`!)* | **`388.4 MiB`** | **`388.4 MiB`** |
| **Weight `dma_buf` Subtotal** | **`34,543.1 M`** | — | **`9,909.6 MiB` (`9.677 GiB`)** | **`10,165.6 MiB` (`9.927 GiB`)** | **`10,210.5 MiB` (`9.971 GiB`)** |
| **Runtime (GDN FP32 `S` `60` + KV `k8v4` 4K `63` + scratch `149`)** | — | FP32 `S` + `k8v4` | `272.0 MiB` (`0.266 GiB`) | `272.0 MiB` (`0.266 GiB`) | `272.0 MiB` (`0.266 GiB`) |
| **TOTAL `dma_buf` (`0%` UFS Expert Misses)** | — | Headroom in `11.0 GiB` `MemAvail` | **`9.943 GiB`** (`+1.06 GiB`) | **`10.193 GiB`** (`+0.81 GiB`) | **`10.237 GiB`** (`+0.76 GiB`) |

*(Note: If stricter `<= 9.50 GiB` `dma_buf` is desired for `16K` KV + Vision headroom, trim promoted `t4` to `512` matrices (`-128 MiB`) and keep `W1_SIGN` optional (`-61 MiB`) -> `9.81 GiB`, or `9.62 GiB` with `256` `t4` matrices.)*

---

### 3.4 Exact A100/H100 Pre-Launch Gates (Rule #1 — `~30 min`) & Pipeline Spec (`hw_quant/v4/`)

Before running the full 40-layer quantization, execute these **3 fast real-data ceiling gates** on real `Qwen/Qwen4-35B-A3B` layers (`L00, L15, L24, L36`, pinning `L36.e17`):

1. **Gate A (`PR #21` Coupled Schur/Fine-CD Refit + `PR #26` `--moe-router-power 2`):**
   - Compare stock `Morrowmake/fitq v1.0.4` (`5c79229ec6`) vs `v1.0.4` + cherry-picked `PR #21` (coupled Schur/fine-CD refit + hybrid dyadic MoE `H_out` + MSE int8 clip) + `PR #26` (`--moe-router-power 2`, Gauss-Newton $g_{te}^2$ weighting) at `t2` and `t4`.
   - **Rule #1 Bar:** Enable `PR #21` / `PR #26` for the 40L run **ONLY IF** real-data `L15`/`L36` layer MSE/KL improves by `>= 5%` at `<= 1.15×` wall time (and passes `0`-mismatch `fitq_ref.h` decode check!).
2. **Gate B (`HC = Q8_G64` + `1,204` extra `t4` experts vs `HC = exact BF16` at fixed `10.0 GiB` budget):**
   - Evaluate both allocations on `fitq eval --kl-mask auto` (`84` docs, `201K` tok) + Harmony's unmasked KLD suite. Pick whichever yields lower assistant KL & fewer HC routing flips!
3. **Gate C (`{t2, t4}` `arm18`-ready vs `{t2, t2p5, t3, t4}` `arm19` at fixed `9.95 GiB` budget):**
   - Measure the exact `84`-doc KL gap between `{t2, t4}` (`1,024` `t4` mats) and `{t2, t2p5, t3, t4}`. Ship `{t2, t4}` immediately on `arm18_fitq_v81.so`, and only schedule `t2p5/t3` HVX `.S` kernels in `arm19` if Gate C shows `>= 0.004` KL gain!

### 3.5 Exact `hw_quant/v4/` Code Delta Blueprint (Zero Changes Made Yet — Ready on GO)

1. **New Encoder `hw_quant/v4/colab_v4_encode_v104.py` (keep `colab_v4_encode_ram95g.py` untouched):**
   - Pin `Morrowmake/fitq` at commit **`5c79229ec6`** (`v1.0.4`, Apache-2.0; retain upstream `NOTICE` per Apache-2.0 §4(d)).
   - Run `v1.0.4` on-policy `self-calib` (`600–1,200` BF16 traces, `--external-anchor 0.35`, `thinking_mode="off"` on multilingual) + `v4` 7-domain corpus with `--pack-mode single-doc`, `kl_mask.pt`, and `conv1d` seam masking.
   - Run `v1.0.4` `--sensitivity-mode 2pt-fp32 --allow-lowbit` with **`20.0×` nonzero-median per-expert winsorization** (`automap.py`) and `--role-widths` enforcing `{t2, t4}` (Track 1) and Harmony's exact HVX rotation geometry (`rot_in=512`, `rot_out_gu=1`, `rot_out_dn=128`, strictly per-expert `out_signs_dn`).
   - Use `v1.0.3`/`v1.0.4` `syav_fused.cu` (`t2`, `1.50×–5.65×` faster) + `pmsplit_sm12x.cu` (`sm_80+` `t4`), keeping our startup + per-layer **`fitq_ref.h` C11 `0`-mismatch wire-parity assertion** (`max_u8_diff == 0`, `assert_scales_clean`).
   - Emit per-expert flexible schema (`layer_LL.pt` v2): `gate_codes[256]`, `up_codes[256]`, `dn_codes[256]` + list/dict of per-code tiles so `gate`, `up`, and `down` can each independently promote sensitive experts to `t4` (or `t2p5`/`t3`).
2. **Minimal Splicer Update `hw_quant/v4/merge_v4_fitq_q4rm.py` (when approved):**
   - Fix `WC_TO_SPEC` defaults at lines 114–115: `unit_t2p5 = 0.020539405` (`0x3CA84241`), `unit_t3 = 0.020899745` (`0x3CAB35F1`) — 0-ULP match to `fitq_ref.h:52-53`.
   - Support independent per-expert `code_id` on `gate`, `up`, and `down` (`q4_exp_desc_t` already stores independent `gate_qtype`/`up_qtype`/`down_qtype` + independent 128B `FTQ1` headers -> **0 C/DSP ABI change!**).
   - Default to keeping **`W6_G64` `lm_head`** (`388.4 MiB`, `NG-QUANT-03` safe) + optional `BF16` `ple_proj` (`40 MiB`) / `BF16` `HC` sidecar splicing instead of `W4_G64` `lm_head`.
3. **End-to-End Verification Gate Before Pushing to SM8850:**
   - `fitq verify` + `fitq eval --kl-mask auto` (`84` docs, `201K` tok) + Harmony unmasked KLD suite + `merge_v4_fitq_q4rm.py --verify-only` (`0` NaN/Inf/subnormal scale failures, `0/4096` C11 `fitq_ref.h` wire diff across sampled `t2` & `t4` experts) + `test_golden_host` against `arm18_fitq_v81.so`!
