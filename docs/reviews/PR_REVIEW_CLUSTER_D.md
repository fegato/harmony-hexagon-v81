# PR Review — Cluster D: NG-ISA-01, Quantizers, Norms & Activations (`#2`, `#6`, `#32`, `#38`, `#50`, `#66`)

> **Reviewer:** `arch-spec` | **Date:** 2026-12-12 | **Base Commit:** `1ff9cfc8` (`<github-mirror>`, strictly read-only)
> **Scope:** 6 PRs (`origin/pr/{2,6,32,38,50,66}`) touching foundational DSP files (`dsp/asm/hvx_elem_v81.S`, `dsp/asm/hvx_dequant_iq.S`, `dsp/q4_matmul.c`, `dsp/moe_fused.c`, `dsp/q4_engine.c`, `dsp/q4_fitq_ops.c`, `dsp/qsa_attn.c`, `dsp/deltanet_hmx.c`, `dsp/spec_draft.c`, `dsp/build_dsp.sh`, `tests/check_asm.py`, `ROADMAP.md`)
> **Base Parity Check:** All 12 touched files in `<workspace>` are **100% byte-identical to `1ff9cfc8`**, so approved merges apply cleanly.
> **Compliance Baseline (`PR_AUDIT_STATIC_ALL40.md`):** 6/6 DCO `Signed-off-by:` PASS, 0 PII/secrets/disallowed licenses, 0 large stack frames (`>= 2048 B`), 0 `allocframe`, 0 banned ops in added lines, 0 link-flag/DT_NEEDED edits.

---

## 1. Executive Verdict Table

| PR | Issue | Primary Scope | Verdict | Role in Foundational Wave 0 |
|---:|---:|---|---|---|
| **#6** | #5 | C-level NG-ISA-01 fix (`q4_matmul.c`, `moe_fused.c`) + **`dsp/build_dsp.sh` full-`.so` NG-ISA-01 audit** | **SUPERSEDED-BY-#50+#2 (CHERRY-PICK `dsp/build_dsp.sh` ONLY)** | **Step 1:** Cherry-pick `dsp/build_dsp.sh` (+19/-2 lines, unique across all 40 PRs!) to lock in repo-wide `vmax`/`vmin.sf` detection on `libq4_dsp_skel.so`; close `#6` for C code. |
| **#32** | #31 | C3 fused zero-spill HVX RMSNorm (`direct`/`p1`) & L2-norm + `--strict-qf32-phi` cleanup (`hvx_dequant_iq.S`, `hvx_elem_v81.S`) | **APPROVE-WITH-FIXES** | **Step 2:** 100% orthogonal in Cluster D; lands foundational `.S` branch-before-`qf32` fixes + fused norms (`0` `sqrtf()`, `0` `vextract`). Fix: add `.S` `d >= 64` guard in `q4_hvx_rmsnorm[_p1]_f32_v81` so direct `d=32` calls cannot underflow `loop0(..., 0)`. |
| **#2** | #1 | C4 parallel factored 6th-order NR HVX sigmoid & SiLU (`hc_mix4`, `sigmoid`, `sigmoid_mul`, `silu`, `silu_mul`) + removes `q4_hvx_silu_mul_f32_inplace` | **APPROVE-WITH-FIXES** | **Step 3:** Orthogonal in Cluster D; eliminates the 8 NG-ISA-01 `vmax/vmin.sf` errata in `moe_fused.c` by deleting `q4_hvx_silu_mul_f32_inplace`. **Mandatory fix:** drop the `ROADMAP.md` edit (governance violation); keep `tests/check_asm.py` `+1` `r"hvx_sigmoid"` pattern. |
| **#50** | #49 | Bare-metal zero-spill HVX `Q8_G64` (`3,987 pcyc`) & `Q8_G512_PACK` (`2,049 pcyc`) + `moe_fused.c` fix | **APPROVE-WITH-FIXES** | **Step 4:** **Cleanest & fastest winner** of the 4-way `q4_hvx_quant_q8_g64_v81` collision (`#28/#38/#50/#66`) and 3-way `q4_hvx_quant_q8_g512_pack_v81` collision (`#38/#50/#66`), and the **only** quantizer with subnormal `min_norm` safety. Fixups: drop obsolete `moe_fused.c` hunk (after `#2`), add `.S` `k < 128`/`k < 512` guards, raise `min_norm` to `0x04000000` (`~1.5e-36`), add `k & 511u` tail fallback in `q4_matmul.c`. |
| **#38** | #37 | Bare-metal `Q8_G64` (`4,122 pcyc`), `Q8_G512_PACK` (`2,361 pcyc`), `q4_hvx_quant_vec_i8_sum_v81` (`q4_fitq_ops.c`), `moe_fused.c` | **SUPERSEDED-BY-#50 (and Cluster A `#16`)** | Slower than `#50` (`+3.4%` on `g64`, `+15.2%` on `g512` w/ SW jump loop), subnormal `-inf` bug in `HVX_RECIP_127_V11`. Its unique `q4_fitq_ops.c` quantizer overlaps Cluster A `#16` (`q4_hvx_quant_vec_i8_sum_asm_v81` + fused `SwiGLU+FWHT512+quant_i8_sum`). Optional cherry-pick: its `vror+vmux` zero-`vextract` broadcast into `#50` (and `quant_vec_i8_sum_v81` *only* if `#16` is rejected). |
| **#66** | #65 | Bare-metal `Q8_G64` (`4,707 pcyc`), `Q8_G512_PACK` (`2,703 pcyc`), + K8V4/INT8 KV quantizers (`qsa_attn.c`) | **REJECT (SUPERSEDED-BY-#50 + `NG-ISA-11b` BUG)** | Slowest of the 3 (`+18.1%` / `+31.9%` vs `#50`), **forgot `moe_fused.c` (leaves 8 NG-ISA-01 errata!)**, unguarded subnormal `-inf` in `C3_RCP3_POS`, AND its unique KV quantizers suffer from a **critical `NG-ISA-11b` FP16 subnormal FTZ bug** (`vmpy(v10.hf, 1.0h)` zeroes all 64 KV elements whenever `amax < 0.00775` INT8 or `av < 0.000458` V4 while storing a nonzero FP16 scale!). Defer KV quant to Cluster E-1 `#52` / clean fix for Issue `#81`. |

---

## 2. Duplicate & Overlap Exposure Matrix

### 2.1 Intra-Cluster Head-to-Head (`#6` vs `#38` vs `#50` vs `#66`)

All four PRs claim to eliminate the 180 `NG-ISA-01` `.sf` `vmax`/`vmin` errata in `dsp/q4_matmul.c` (and three patch `dsp/moe_fused.c`), while `#38`, `#50`, and `#66` independently define the **exact same two global assembly symbols** (`q4_hvx_quant_q8_g64_v81` and `q4_hvx_quant_q8_g512_pack_v81`) in `dsp/asm/hvx_elem_v81.S`:

| Dimension | PR `#6` | PR `#38` | PR `#50` (**WINNER**) | PR `#66` (**REJECT**) |
|---|---|---|---|---|
| **Eliminates `q4_matmul.c` NG-ISA-01?** | Yes (C intrinsics) | Yes (`.S`) | **Yes (`.S`)** | Yes (`.S`) |
| **Eliminates `moe_fused.c` 8 NG-ISA-01?** | Yes (`vcmp.gt+vmux`) | Yes (`vcmp.gt+vmux`) | Yes (`vcmp.gt+vmux`) | **NO (missed `moe_fused.c`!)** |
| **Hardens `dsp/build_dsp.sh` Step 5?** | **YES (unique!)** | No | No | No |
| **`Q8_G64` sim pcycles (`K=2048`)** | C intrinsics (stack bounce + scalar div) | `4,122 pcyc` (`15.6×`) | **`3,987 pcyc` (`16.1×`)** | `4,707 pcyc` (`+18.1%` slower) |
| **`Q8_G512_PACK` sim pcycles (`K=2048`)** | C intrinsics (stack bounce + scalar div) | `2,361 pcyc` (`17.8×`) | **`2,049 pcyc` (`20.5×`, `1.00 pcyc/f`)** | `2,703 pcyc` (`+31.9%` slower) |
| **Quant inner loop scheduling** | C compiler | 10 pkts/2 vecs (`HVX_QUANT_2VEC_TO_W`) | **9 pkts/2 vecs (`Q8Q_CLAMP_RNE_W2`)** | Un-interleaved 7 pkts/1 vec (`14/2 vecs`) |
| **`G512` outer loop structure** | C loop | SW branch `.Lqg512_grp` + inner `loop0` | **Single HW `loop0` (unrolled 4-way max)** | Inverted `loop1` inside `loop0` + dummy `nop` |
| **Unaligned pointer safety (`q_out + odd*64`)** | `HVX_UVector` | `vmemu` (for `g64`/`g512`) | **`41` `vmemu`, `0` `vmem`** | `31` `vmemu`, `0` `vmem` |
| **Zero-group (`amax == 0`) guard** | `d > 0 ? 1/d : 0` | Clean (`vmux` replaces 0 w/ `127.0f`) | **Clean (`vmux` replaces `<= FLT_MIN` w/ `1.0f`)** | Generates `+Inf`/`NaN` inside NR, masks after |
| **Subnormal (`0 < amax < 1.175e-38`) safety** | Safe | **BUG: returns `-Inf`!** (`1e-40 -> -inf`) | **SAFE (`0.0f` for `<= FLT_MIN`; minor `+Inf` at `1e-37` fixable via `0x04000000`)** | **BUG: returns `-Inf`!** (`1e-40 -> -inf`) |
| **`.S` zero-length guard (`k < 128`/`512`)** | N/A | Only in `g512` (missing in `g64`) | **Missing in both (fixup required!)** | Present in both |
| **C wrapper `k % 512 != 0` safety** | Preserves `ng = k >> 9` | **Best (`if (k >= 512 && !(k & 511)) ... else ref`)** | Silently drops tail (`k & ~511u`) | No C guard (`k < 512` returns silently) |
| **`inv0`/`inv1` broadcast in `g64`** | Scalar | **Best: `vror+vmux` (0 `vextract`)** | `2× vextract + 2× vsplat` | `2× vextract + 2× vsplat` |
| **Unique extra scope** | **`dsp/build_dsp.sh` full-`.so` audit** | `q4_hvx_quant_vec_i8_sum_v81` (`q4_fitq_ops.c`, `1,968 pcyc`) | None (purest single-concern PR) | `q4_hvx_kv_quant_{i8,v4}_g64_512_v81` (`qsa_attn.c`) — **broken by `NG-ISA-11b`!** |

> **Why `#66` is NOT a clean superset:** Beyond being `18–32%` slower than `#50` on `g64`/`g512` and missing `dsp/moe_fused.c` (leaving 8 NG-ISA-01 hits in `libq4_dsp_skel.so`), both of `#66`'s KV quantizers violate `NG-ISA-11b` (see §3.3).

### 2.2 Cross-Cluster Collisions (Critical for Whole-Repo Merge Planning)

Because Cluster D modifies core helpers in `dsp/asm/hvx_elem_v81.S`, `dsp/q4_matmul.c`, `dsp/moe_fused.c`, `dsp/q4_engine.c`, `dsp/qsa_attn.c`, `dsp/deltanet_hmx.c`, and `dsp/spec_draft.c`, several downstream PRs in Clusters A, B, C, E-1, and E-2 collide with it:

1. **Cluster C `#28` (HMX queue + `Q8_G64`):** Defines a **4th duplicate** of `q4_hvx_quant_q8_g64_v81` in `hvx_elem_v81.S` and patches `q4_matmul.c` & `moe_fused.c`! When merging `#28`, **drop** its `q4_hvx_quant_q8_g64_v81`, `q4_matmul.c`, and `moe_fused.c` hunks (keeping only its async HMX queue in `q4_dsp_main.c`/`q4_engine.c`).
2. **Cluster A `#16` (FITQ FWHT + quant + fused SwiGLU):** Implements `q4_hvx_quant_vec_i8_sum_asm_v81` in `dsp/q4_fitq_ops.c` (functional duplicate of `#38`'s `q4_hvx_quant_vec_i8_sum_v81`) AND edits `dsp/moe_fused.c` around `q4_hvx_silu_mul_f32_inplace` (deleted by `#2`). Rebase `#16`'s `moe_fused.c` onto `#2`'s `q4_hvx_silu_mul_f32_v81`.
3. **Cluster B `#68`:** Also patches the 8 `NG-ISA-01` `vmax/vmin.sf` lines in `dsp/moe_fused.c` — drop that hunk once `#2` lands.
4. **Cluster E-1 `#52` (and unpaired Issue `#81`):** Implements `q4_hvx_kv_quant_{k8,v4}_512_v81` in `dsp/qsa_attn.c` (`qsa_kv_store`), directly overlapping `#66`'s broken KV quantizers. Rejecting `#66` leaves `qsa_kv_store` clean for Cluster E-1.
5. **Cluster E-1 `#20`, `#54`, `#62`, `#78` (`dsp/qsa_attn.c`):** All four modify the QSA output-gate sigmoid in `qsa_attn.c` (where `#2` adds `qsa_apply_gate_256`). Note `#2` computes `(ac * sigmoid(gh)) * inv_l` via 2 calls (`sigmoid_mul` + `vec_scale`), whereas fused QSA gate kernels in E-1 do it in 1 pass; E-1 can supersede `#2`'s `qsa_apply_gate_256` cleanly on rebase.
6. **Cluster E-2 `#24`, `#56` (`dsp/spec_draft.c`, `dsp/deltanet_hmx.c`):** Both add `q4_hvx_swiglu_inplace_f32_v81` / `q4_hvx_mul_sigmoid_inplace_f32_v81` / `q4_hvx_gdn_conv1d_silu_f32_v81` overlapping `#2`'s call sites in `df_silu_mul_worker`, `dn_conv_worker`, and `dn_gnorm_worker`. Landing `#2` first gives a clean, exact baseline (`max_err = 2.42e-7`); E-2 fused `conv1d+SiLU` (`#56`) can supersede `#2`'s 2-pass `conv1d` + `silu` if E-2 approves `#56`.

---

## 3. Deep Technical Verification (ISA Legality, Precision, Spills & Edge Cases)

### 3.1 NG-ISA-01 (`-mhvx-ieee-fp` `.sf` Arithmetic) Verification
- **Added `.S` lines across `#2, #32, #38, #50, #66`:** **`0`** banned `.sf` arithmetic opcodes (`vadd/vsub/vmpy/vdmpy/vmax/vmin.sf`).
- **Integer `vmax.w` trick on `|x|` (`#6`, `#38`, `#50`, `#66`):** Valid! After `vand(x, 0x7FFFFFFF)`, all non-negative finite IEEE-754 floats lie in `[0x00000000, 0x7F7FFFFF]`, which is strictly order-isomorphic to positive `int32_t`, so 1-cycle `Q6_Vw_vmax_VwVw` / `vmax(vA.w, vB.w)` is bit-exact with zero NG-ISA-01 hazard.
- **Clamping (`#2`, `#6`, `#38`, `#50`):** Uses `vcmp.gt(.sf, .sf) + vmux` (or post-magic-round `int32` `vmin.w`/`vmax.w` in `#6`/`#66`), completely free of banned `vmax.sf`/`vmin.sf`.
- **`#6`'s `dsp/build_dsp.sh` Step 5 audit:** Extends `.o` regex from `v(add|sub|mpy|dmpy)` to `v(add|sub|mpy|dmpy|max|min)` AND disassembles the full linked `libq4_dsp_skel.so` to catch C-compiled HVX intrinsic regressions (which previously slipped past `.S`-only scanning!). Zero false positives because `vX.sf = vX.qf32` does not match `v(...)\(`.

### 3.2 NG-ISA-02 / `llama.cpp#34016` (`--strict-qf32-phi`) & `tests/check_asm.py` Audit
- **What `#2` actually changed in `tests/check_asm.py`:** Only 1 line (line 174): added `r"hvx_sigmoid"` to `DEFAULT_FAMILY_RULES["hvx_elem_v81"].patterns`. `#2` did **NOT** alter `--strict-qf32-phi` logic. That 1-line addition is strictly beneficial (brings `q4_hvx_sigmoid[_mul]_f32_v81` under the hot-kernel zero-spill/HW-loop family gate) with zero false positives/negatives.
- **What `#32` fixed for `--strict-qf32-phi`:** In base `1ff9cfc8`, `q4_hvx_dot_f32_f32_v81` (`dsp/asm/hvx_dequant_iq.S:908`) and `q4_hvx_sum_sq_f32_v81` (`dsp/asm/hvx_elem_v81.S:22`) performed `v6.qf32 = vmpy(...)` *before* checking `if (!p0.new) jump:nt .L*_tail2`, leaving a `.qf32` register live across a conditional branch. `#32` hoists `n == 1` and `n == 2` branches **before** any `.qf32` op, handling `n == 1`, `n == 2`, and `n >= 3` (`loop0(..., n - 2)`) cleanly with **0 precision change**, **0 extra spills**, and **0 `qf32` live at any conditional branch**.
- **Audit of existing `--strict-qf32-phi` rule in `tests/check_asm.py` (`lines 637–680, 1036`) — 2 real limitations to note:**
  1. **False Positive (linear scan without CFG/non-`qf32` kill):** `live_qf32` only discards a vector register on `RE_QF32_TO_SF` (`vX.sf = vY.qf32`), never on `jumpr r31`, unconditional `jump`, `vX.hf = vY:X.qf32`, or non-`qf32` overwrites (`vX = vmem(...)`, `vX = vxor(...)`). Thus any `.qf32` written before an early `jumpr r31` falsely flags unrelated conditional branches in later basic blocks! (PR `#2` had to carefully place all branches ahead of every `.qf32` op and keep `.L*_tail_only` free of branches to avoid this.)
  2. **False Negative (diamond PHI & `.S` skip):** On `--asm-dir`, line 1036 skips `.S` functions (`and not fa.from_asm_source` — acceptable because `#34016` is a Clang 21 C-IR PHI miscompile, though raw `.o` audits without `--asm-dir` still trigger on `.S`). More importantly, in C-compiled code, a diamond `if (c) { a = qf32_op1; } else { a = qf32_op2; }` branches *before* either `.qf32` write, and the live `.qf32` crosses an **unconditional** `jump` to the merge block — `RE_COND_JUMP` (`if (...) jump`) misses unconditional-jump PHI edges! Recommend tightening `check_asm.py` in a dedicated follow-up (reset `live_qf32` on `jumpr`, kill on any non-`qf32` `Vreg` def / `v*.hf = *.qf32`, and flag live `qf32` across unconditional forward jumps in C code).

### 3.3 NG-ISA-11 (`vror -> vadd.qf32`) & NG-ISA-11b (`vmpy(v.hf, 1.0h)` FTZ) Verification
- **NG-ISA-11 (`vror` before `.sf`):**
  - `#2`: 0 `vror`, 0 dual-`.qf32` `vadd`. Clean.
  - `#32`: `HVX_REDUCE_RSQRT_V10` (`pr_32.diff:185-239`) converts `v0.sf = v0.qf32` **before every single `vror` step** (`64, 32, 16, 8, 4`) and uses `vadd(v0.sf, v1.sf)`. Inside Pass-1 `loop0`, `v0.qf32 = vadd(v0.qf32, v5.qf32)` has **no `vror`** (exact same safe pattern used in `base` `q4_hvx_sum_sq_f32_v81`). Clean.
  - `#38`, `#50`, `#66`: All `vror` reductions operate on integer `.w` (`vmax.w` / `vadd.w`), never `.qf32`. Clean.
- **CRITICAL `NG-ISA-11b` BUG IN PR `#66` (`pr_66_asm.diff:566` & `801`):**
  ```asm
  v10.hf = v9:8.qf32                 /* exact FP16 scales (CAN be nonzero FP16 subnormal!) */
  ...
  v9:8.qf32 = vmpy(v10.hf, v29.hf)   /* v29 = 0x3C003C00 = 1.0h -> FLUSHES SUBNORMALS TO 0! */
  ```
  - Per `docs/NO_GO_GRAVEYARD.md` (`NG-ISA-11b`), HVX `vmpy(v.hf, 1.0h)` flushes all FP16 subnormals (`0 < d < 2^-14 = 6.1035e-5`) to `0.0f`!
  - Exact failure thresholds (verified in Python):
    - **INT8 KV (`q4_hvx_kv_quant_i8_g64_512_v81`):** any 64-element group with **`0 < amax < 127 × 2^-14 = 0.007751`** stores a **nonzero** FP16 subnormal scale `sd` (`0x0001..0x03FF`) to `memh`, then FTZ flushes `v8` to `0.0f` → `inv = 0.0f` → **all 64 quantized K/V bytes silently zeroed!**
    - **V4 KV (`q4_hvx_kv_quant_v4_g64_512_v81`):** any centered group with **`0 < av < 7.5 × 2^-14 = 0.000458`** stores a nonzero FP16 scale `sd`, then FTZ flushes `v8` to `0.0f` → **all 64 V4 nibbles collapse to mid-riser `7`/`8`!**
  - Why `#66`'s own unit test missed it: `test_kernels_sim.c:241` generated uniform random inputs with `amax ~ 13.1 >> 0.00775`, never testing small-amplitude groups!

### 3.4 Per-PR Math, Precision & Edge-Case Audit

1. **PR `#2` (Sigmoid / SiLU / `hc_mix4`):**
   - **Independent Python bit-exact verification** of `Q4_HVX_SIGMOID_1V` / `2V` over `[-90, +22]` (`0.01` grid) + specials:
     - `P = P0 * 2^(2n)` via `v2.w += vasl(v4.w, #24)`: exponent of `P` across `[-85, +18]` stays in **`[5, 153]`** (strictly within normal IEEE-754 `[1, 254]`, zero subnormal/overflow risk!).
     - Folded 6th-order NR identity `(1 - en + en^2)(1 - en^3) = 1 - en + en^2 - en^3 + en^4 - en^5`: verified **`max_err = 2.423e-7`** on both `[-16, 16]` and `[-85, 18]`, **`silu_err = 3.103e-6`** on `[-16, 16]`, `+inf -> 1.0`, `-inf -> 0.0`, `NaN -> NaN`.
     - VLIW packet `{ v4.qf32 = vmpy(v4.qf32, v3.qf32); v5.qf32 = vadd(v4.qf32, v29.sf) }` is 100% legal Hexagon parallel-read semantics (`v5` reads old `v4 = en^2` while `v4` receives `en^3`).
     - All 5 C call sites (`q4_engine.c`, `deltanet_hmx.c`, `spec_draft.c`, `moe_fused.c`, `qsa_attn.c`) verified to sit inside `!use_ref` (or fast-path already gated by `!use_ref`: `deltanet_hmx.c:1492`, `qsa_attn.c:1013`, `q4_engine.c:527`) with `128 B` alignment & `n % 32 == 0` guards; `0 B` stack frame, `0` spills.
2. **PR `#32` (Fused RMSNorm / L2-Norm):**
   - `HVX_REDUCE_RSQRT_V10` (`0x5F3759DF` + 3-step NR in `.qf32`): verified **`max_rel = 1.162e-7`** across `[1e-12, 1e13]` (`rsqrt(1e-6) = 1000.000061` vs `1000.0`). Note `y == 0` (`x == 0` with `eps == 0`) overflows `r0^2 -> Inf -> NaN`, so `eps > 0` (always `1e-6f` in Qwen4) is an explicit precondition.
   - Pass-2 pipelining (`r1` leads `r0` by 1 vector) is **in-place (`out == x`) safe** in all 3 kernels. `0 B` frame, `0` spills.
   - **Required Fixup:** `q4_hvx_rmsnorm_f32_v81` and `q4_hvx_rmsnorm_p1_f32_v81` compute `r7 = add(r7, #-1)` and execute `loop0(.Lrms_scl_loop, r7)`. The C wrapper `q4_rms_norm_f32` guards `d >= 64u`, so it never passes `d == 32`, **but** a direct `.S` call with `d == 32` sets `r7 = 0` → **`loop0(..., 0)` hangs/corrupts memory!** Add an explicit `d < 64` guard (or `r7 == 1` branch before `.qf32`) inside both `.S` functions, and note that removing the old `q4_hvx_rmsnorm_scale[_p1]_f32_v81` fallback in `q4_engine.c` makes `d == 32` fall back to scalar C (acceptable since Qwen4 only uses `d ∈ {128, 256, 2048, 8192}`).
3. **PR `#50` (Winning `Q8_G64` & `Q8_G512_PACK`):**
   - Verified `0 B` frame, `0` spills, `0` calls, `0` NG-ISA-01, `0` aligned `vmem` (`41` `vmemu` — safe for odd-group `g0 * 64` 64B-aligned worker slices in `q4_matmul.c:1964`).
   - Exact Python NR edge-case test (`0.0`, `1e-45`, `1e-40`, `1e-38`, `1e-37`, `1e-36`, `1e-6`, `1.0`, `1e20`):
     - `#50` cleanly outputs `0.0` for `0.0`, `1e-45`, `1e-40`, `1e-38` (vs `#38` & `#66` which emit **`-inf`** for `1e-45`/`1e-40`!).
     - Tiny remaining window `amax ∈ (1.175e-38, 3.73e-37)`: `127.0f / amax` exceeds `FLT_MAX` (`3.40e38`) → `+inf`. **Fixup:** bump `v21` from `0x00800000` (`1.175e-38`) to `0x04000000` (`~1.5e-36`, `> 127 / FLT_MAX`), guaranteeing finite `inv` for **every** finite FP32 input!
   - **Additional Fixups for `#50`:** (a) add `if (!cmp.gtu(r1, #127/#511)) jumpr r31` early-return guard in `.S` so `k == 0` can never enter `loop0(..., 0)`; (b) in `dsp/q4_matmul.c` `q4_hvx_quant_q8_g512_pack`, check `if (k >= 512u && (k & 511u) == 0u)` else fall back to `q4_quantize_q8_g512_pack` (like `#38`); (c) drop `dsp/moe_fused.c` hunk (already replaced by `#2`); (d) optionally port `#38`'s `vror(v13, 64) + vmux` broadcast for `inv0`/`inv1` to shave 2 `vextract` + 1 `vsplat` per pair in `q8_g64`.

---

## 4. PR `#2` `ROADMAP.md` Governance Assessment

- **Does `#2` drop any roadmap items?** **No** — it modifies only row `C4` (`1` line `-1/+1`).
- **Does it conflict with repo governance?** **Yes**, for three reasons:
  1. `ROADMAP.md` is a centrally managed roadmap (`0` of the other 39 PRs edit it; `PR_AUDIT_STATIC_ALL40.md` flags `#2` as the sole editor).
  2. It rewrites `C4`'s status to `IMPLEMENTED (OFFLINE SIM VERIFIED; LIVE SILICON PENDING)` and embeds PR-local `hexagon-sim` pcycles before live `SM8850` silicon promotion, cluttering the table and breaking uniform milestone status conventions (`PLANNED` / `IN PROGRESS` / `READY TO TEST` / `SHIPPED`).
  3. Merging feature PRs that touch `ROADMAP.md` creates avoidable merge conflicts across waves.
- **Required Action:** **Strip the `ROADMAP.md` hunk when merging `#2`**; update `ROADMAP.md` in a single central commit after Wave-0 live silicon verification.

---

## 5. Exact Deduplicated Merge Order (Foundational Wave 0)

Cluster D MUST land **before** Clusters A, B, C, E-1, and E-2 so every subsequent DSP PR inherits `0` NG-ISA-01, full-`.so` build-time enforcement, `--strict-qf32-phi` clean `.S` baselines, and canonical `hvx_elem_v81.S` append boundaries:

1. **Step 1 — Cherry-pick `dsp/build_dsp.sh` ONLY from PR `#6`** (close `#6` & Issue `#5` once Step 4 lands):
   - Extends Step 5 NG-ISA-01 regex with `vmax|vmin` and scans linked `libq4_dsp_skel.so`.
   - *(Note: run the full-`.so` check after Steps 3+4 complete, since `q4_matmul.c` & `moe_fused.c` still hold the 180 legacy hits until Steps 3+4 land.)*
2. **Step 2 — Merge PR `#32` (`APPROVE-WITH-FIXES`, closes Issue `#31`):**
   - Apply `.S` `d < 64` guard fixup in `q4_hvx_rmsnorm[_p1]_f32_v81`.
   - Lands `--strict-qf32-phi` fixes in `dsp/asm/hvx_dequant_iq.S` & `dsp/asm/hvx_elem_v81.S` plus fused RMSNorm/L2-norm in `dsp/q4_engine.c`.
3. **Step 3 — Merge PR `#2` (`APPROVE-WITH-FIXES`, closes Issue `#1`):**
   - **Drop `ROADMAP.md` hunk**; keep `tests/check_asm.py` (`r"hvx_sigmoid"`).
   - Upgrades `q4_hvx_hc_mix4_f32_v81`, adds `q4_hvx_{sigmoid,sigmoid_mul,silu,silu_mul}_f32_v81`, and **deletes** `q4_hvx_silu_mul_f32_inplace` in `dsp/moe_fused.c` (clearing its 8 NG-ISA-01 errata permanently).
   - Clean rebase over Step 2 (`q4_engine.c` touches `q4_hc_read` vs Step 2's `q4_rms_norm_f32`/`q4_l2_norm_f32`; `hvx_elem_v81.S` touches lines 544–920 vs Step 2's lines 22–170 & EOF; `test_kernels_sim.c` appends sequentially).
4. **Step 4 — Merge PR `#50` (`APPROVE-WITH-FIXES`, closes Issue `#49` and Issue `#5`):**
   - **Drop `dsp/moe_fused.c` hunk** (already deleted in Step 3!).
   - Apply 3 small fixups: (a) `.S` `k < 128` / `k < 512` early-return guard, (b) `v21 = 0x04000000` (`~1.5e-36`) finite-`inv` threshold, (c) `k & 511u` ref fallback in `q4_matmul.c` (plus optional `#38` `vror+vmux` broadcast port).
   - **Post-Step-4 Gate:** Run `bash dsp/build_dsp.sh`, `hexagon-sim --mv81` (`fails=0`), `test_golden_host --unit-only`, and `check_asm.py --docker --asm-dir dsp/asm --strict-needed --strict-qf32-phi --max-frame-bytes 16384` — confirms **`libq4_dsp_skel.so: banned_ieee=0`**, **`0` inner spills**, **`0` `DT_NEEDED`**, **`0` `--strict-qf32-phi` failures**.
5. **Close as Superseded / Rejected:**
   - **Close PR `#38`** (`SUPERSEDED-BY-#50` and Cluster A `#16`; close Issue `#37` once Step 4 + `#16` land — only salvage `q4_hvx_quant_vec_i8_sum_v81` if Cluster A rejects `#16`).
   - **Close PR `#66`** (`REJECT` / `SUPERSEDED-BY-#50` + `NG-ISA-11b` FTZ bug on KV quantizers; close Issue `#65` as duplicate of `#49` + `#51`/`#81`).
6. **Downstream Rebase Rules for Later Waves:**
   - Cluster C `#28`: drop duplicate `q4_hvx_quant_q8_g64_v81`, `q4_matmul.c`, `moe_fused.c`.
   - Cluster B `#68`: drop `moe_fused.c` hunk.
   - Cluster A `#16`: rebase `moe_fused.c` onto `#2`'s `q4_hvx_silu_mul_f32_v81`.
   - Cluster E-1 (`#20/#52/#54/#62/#78`) & E-2 (`#24/#56`): rebase `qsa_attn.c`, `deltanet_hmx.c`, `spec_draft.c` onto `#2`.
