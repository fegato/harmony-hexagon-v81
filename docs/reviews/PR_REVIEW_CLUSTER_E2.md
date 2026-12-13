# PR Review Report — Cluster E-2: GDN / DeltaNet, RoPE & DFlash2 (`#14`, `#22`, `#24`, `#42`, `#56`, `#58`, `#60`)

> **Date:** 2026-12-13 | **Reviewer:** `res-amd-strix` (Swarm `#311` / `#328`)  
> **Repository Audited:** `<github-mirror>` (`origin/pr/{14,22,24,42,56,58,60}`, base `1ff9cfc8`, strictly read-only, `0` ADB calls)  
> **Cross-Cluster Baseline:** Audited against Wave-0 foundational merges recommended in [`PR_REVIEW_CLUSTER_D.md`](./PR_REVIEW_CLUSTER_D.md) (`#6` `build_dsp.sh` → `#32` fused RMSNorm/L2 → `#2` Padé(3,3) sigmoid/SiLU → `#50` Q8 quantizers) and [`PR_AUDIT_STATIC_ALL40.md`](./PR_AUDIT_STATIC_ALL40.md).  
> **Local Workspace Parity Check:** All 6 production E-2 files in `<workspace>` (`dsp/asm/hvx_elem_v81.S`, `dsp/deltanet_hmx.c`, `dsp/q4_dsp_internal.h`, `dsp/q4_engine.c`, `dsp/qsa_attn.c`, `dsp/spec_draft.c`) are **byte-for-byte identical** (`raw_eq=True`) to base `1ff9cfc8`; only `dsp/tests_sim/test_kernels_sim.c` has grown locally (`127,378 → 136,639 B`, trivial tail rebase).

---

## Executive Verdict Table

| PR | Commit | Scope | Verdict | Merge Role (Post Wave-0) | Critical Findings / Required Fixups |
|---:|---|---|---|---|---|
| **#14** | `67815b85` | Pipelined GDN `kv` (`10→6` pkts) & `state_step` (`21→15` / `q==NULL` `13` pkts), fused `#33831` `dual_step` (`32/32` HVX regs), exact IEEE `quant_f32_to_f16_scaled` (`0.50 pcyc/el`) | **APPROVE-WITH-FIXES** | **E-2 Step 1** | Strictly FP32 `S`, `0` spills, `0` NG-ISA-01/11/11b, `max_cm=0.0` (rollback-exact!). **Fixups (2 guards in `quant_f32_to_f16_scaled`):** set `r0=#0` on `n<64` early return; guard `mx <= 0x04000000` (`~1.5e-36f`) so `16/mx` cannot overflow to `+Inf`→`NaN`; add all-zero/sparse-1 `NG-ISA-11` sim test for `dual_step`. |
| **#42** | `42aaa8f2` | Zero-libm 32-lane HVX `sincos` (`max_abs=1.192e-7`, `2 ULP`, 1M Cody-Waite double mod $2\pi$) + `vmemu` NeoX RoPE-64/128 (`93×`/`127×`) | **APPROVE-WITH-FIXES** | **E-2 Step 2** *(RoPE winner, `5.2×` faster than `#24`)* | `6,081` vs `#24`'s `31,572 pcyc` on QSA 1M; handles unaligned `heads` (`vmemu`); M-RoPE safe. **Fixups (2 minor):** thread `use_ref` into `q4_rope_neox_sincos_f32` (for strict `--ref-c` parity); add `r1==0`/`r4==0` `loop0` guards in `.S`. *(Note: verified max error is `2 ULP`, not `<0.5 ULP` as titled, still `cos=1.000000000`.)* |
| **#24** | `b1e66be3` | Multi-head RoPE-64/128, DFlash2 SwiGLU, **DFlash2 `d=128` GQA-8 SWA w/ 0-ULP non-FTZ Sterbenz FP16 KV decode (`889 pcyc/cell`)** | **CHERRY-PICK ONLY (GQA-8 SWA), CLOSE** | **E-2 Step 3** *(DFlash2 SWA winner)* | **DROP** RoPE (`#42` is `5.2×` faster) & **DROP** `q4_hvx_swiglu_inplace_f32_v81` (collides w/ `#56`, superseded by Wave-0 `#2`: `2.32` vs `2.71 pcyc/el` + exact `NaN`). **KEEP ONLY** `DEQUANT_F16_128_TO_V03` (`0/63,488` finite mismatches!), `GQA8_D128_CORE` (verified 9-op `vdeal(-4)` tree), & `q4_hvx_gqa8_step_d128_{f16kv,f32}_v81` (`1.24×` faster than `#60` + `NG-ISA-11b` clean!). **Fixups:** flip `q2` to `vcmp.gt(+Inf, |s|)` (`isfinite`, catches `±Inf` not just `NaN`); add `isfinite(ls_vec[g])` guard in `df_swa_gqa8_worker`. |
| **#22** | `2d58dce2` | GDN `conv1d4+SiLU` (`3.76 pcyc/ch`), `gnorm_sig_128`, `l2_norm_128`, `hc silu_scale` | **CHERRY-PICK ONLY (`conv1d4_silu`), CLOSE** | **E-2 Step 4** *(GDN Conv1d+SiLU winner, rebase on `#2`)* | **DROP** `l2_norm_128` (`225` vs Wave-0 `#32` `180 pcyc/head`, `25%` slower!), **DROP** `silu_scale_inplace` (`747` vs Wave-0 `#2` `~590 pcyc`), **DROP** `gdn_gnorm_sig_128` (`612` vs Wave-0 `#32+#2` `~515 pcyc`, masks `NaN` & omits `ssm_nw` align check on L1544!). **KEEP ONLY** `q4_hvx_conv1d4_silu_f32_v81` (fuses 4-tap conv1d that Wave-0 `#2` left scalar, `1.95×` faster than `#56`!). **Fixups:** add `r6==0` guard in `.S`; switch `vmem`→`vmemu` + `n64 = n_ch & ~63u` + tail so `nw=6` still hits HVX. |
| **#60** | `2494be04` | DFlash2 GQA-8 SWA (`1,102 pcyc/cell`, **`NG-ISA-11b` FTZ!**) + **UNIQUE `q4_hvx_df_conv2_f32_v81` (`15.7×`, `3,915 pcyc`)** | **CHERRY-PICK ONLY (`df_conv2`), CLOSE** | **E-2 Step 5** *(DFlash2 Conv2 — unique across all 40 PRs)* | **DROP** `df_gqa8_online_step_*` (**CRITICAL `NG-ISA-11b` FTZ** via `vmpy(v.hf, 1.0h)` at L2014 & L2018 + `24%` slower than `#24`). **KEEP ONLY** `q4_hvx_df_conv2_f32_v81` (`0` spills, `0` NG-ISA-01/11/11b, `vmemu`-safe, all 4 `(x1,rb)` modes branch-free, `dyn` 8B-aligned verified!). Optional: also wire into `nw==1` `df_conv2()` under `#ifdef __hexagon__` `!use_r`. |
| **#56** | `4f06066b` | 1× serial HVX `gdn_conv1d_silu`, `mul_sigmoid`, `swiglu` | **REJECT / CLOSE** | **Drop (100% Superseded)** | Strictly slower on all 3 ops (serial 1-vec `.qf32→.sf` IPC≈1.0): `1.95×` slower than `#22` (`conv1d`), `2.61×` slower than Wave-0 `#2` (`mul_sigmoid`), `2.59×` slower than Wave-0 `#2` (`swiglu`, exact symbol collision w/ `#24`). Zero unique wins. |
| **#58** | `b203d9fb` | Native `f16↔f32`, `quant_f32_to_f16_scaled`, GDN HMX WY epilogues (`wy_fin`, `wy_sub`, `f16_scale_to_f32`) | **REJECT / CLOSE** | **Disqualified (`NG-ISA-11b` + `--ref-c` break + `#14` collision)** | **4 of 6 kernels violate `NG-ISA-11b`** (`vmpy(v1.hf, 1.0h)` flushes all `2,046` FP16 subnormals to `0.0` — PR's own test explicitly loosened tolerance to hide FTZ!); breaks `--ref-c` at 6 call sites (omits `use_ref` checks in `dn_load/store_head_s`, `qsa_kv_store/load`, `mtp_catchup/draft`, `df_swa_gqa8_worker`); collides on `quant_f32_to_f16_scaled` w/ faster exact `#14` (`0.65` vs `0.50 pcyc/el` + dead `r13=0x00800000` bug). |

---

## 1. Duplicate, Overlap & Cross-Cluster Collision Matrix

All 7 PRs in Cluster E-2 branch from `1ff9cfc8` and exhibit **3 exact symbol collisions** inside E-2, **4 functional duplicates** inside E-2, and **4 major cross-cluster overlaps** with Wave-0 (`#2` and `#32`):

### 1.1 Exact Symbol & Functional Overlap Map

| Functional Domain | Competing Implementations (Exact Symbols) | Cycle Cost (Normalized) | Winner | Disposition of Losers |
|---|---|---:|---|---|
| **GDN `quant_f32_to_f16_scaled`** | **Exact collision:** `#14` `q4_hvx_quant_f32_to_f16_scaled_v81` vs `#58` `q4_hvx_quant_f32_to_f16_scaled_v81` | `#14`: **`0.50 pcyc/el`** (`2,058/4096`, exact IEEE `sfrecipa`) vs `#58`: `0.65 pcyc/el` (`669/1024`, 3-step NR, dead `r13` guard) | **#14** | Close `#58` |
| **GDN 4-tap `conv1d + SiLU`** | `#22` `q4_hvx_conv1d4_silu_f32_v81` vs `#56` `q4_hvx_gdn_conv1d_silu_f32_v81` *(vs Wave-0 `#2` scalar conv1d + HVX SiLU)* | `#22`: **`3.76 pcyc/ch`** (`3,846/1024`, 2× dual-issue) vs `#56`: `7.34 pcyc/ch` (`1,878/256`, 1× serial) | **#22** *(cherry-pick)* | Close `#56`; replace `#2`'s scalar conv1d loop in `deltanet_hmx.c` |
| **GDN Gated RMSNorm (`RMSNorm * sigmoid(z)`)** | `#22` `q4_hvx_gdn_gnorm_sig_128_v81` vs `#56` `q4_hvx_mul_sigmoid_inplace_f32_v81` vs **Wave-0 `#32` (`rmsnorm_p1`) + `#2` (`sigmoid_mul`)** | **Wave-0 `#32+#2`: `~515 pcyc/128`** (`~195 + ~320`, exact `NaN`/`±Inf`) vs `#22`: `612 pcyc/128` vs `#56`+RMSNorm: `~940 pcyc/128` | **Wave-0 `#32+#2`** | Drop from `#22` & close `#56` |
| **GDN `L2 norm (d=128)`** | `#22` `q4_hvx_l2_norm_128_v81` vs **Wave-0 `#32` `q4_hvx_l2_norm_f32_v81`** | **Wave-0 `#32`: `179.8 pcyc/head`** (`2,877/16`, native `.qf32` NR, any `d`, `out!=x` OK) vs `#22`: `225 pcyc/head` (serialized `.sf` NR, `d=128` in-place only) | **Wave-0 `#32`** | Drop from `#22` |
| **HC `silu(0.25 * lo)` (`q4_hc_read`)** | `#22` `q4_hvx_silu_scale_inplace_f32_v81` vs **Wave-0 `#2` `vec_scale` + `q4_hvx_silu_f32_v81`** | **Wave-0 `#2`: `~590 pcyc/256`** (`2.13 pcyc/el` + `~40`, exact `NaN`/`±Inf`) vs `#22`: `747 pcyc/256` (`2.92 pcyc/el`) | **Wave-0 `#2`** | Drop from `#22` |
| **DFlash2 `SwiGLU` (`mg = silu(mg)*mu`)** | **Exact collision:** `#24` `q4_hvx_swiglu_inplace_f32_v81` vs `#56` `q4_hvx_swiglu_inplace_f32_v81` vs **Wave-0 `#2` `q4_hvx_silu_mul_f32_v81`** | **Wave-0 `#2`: `2.32 pcyc/el`** (`9,507/4096`, Padé(3,3), exact `NaN`) vs `#24`: `2.71 pcyc/el` (`1,386/512`) vs `#56`: `6.01 pcyc/el` (`1,539/256`) | **Wave-0 `#2`** | Drop from `#24` & close `#56` |
| **NeoX RoPE (`rot=64` QSA, `rot=128` DFlash2)** | **Exact collision on `q4_rope_neox_f32`:** `#24` (`q4_rope_sincos_f32` libm + `neox64/128_heads`) vs `#42` (`q4_hvx_sincos_f32_v81` + `neox64/128`) | `#42`: **`6,081 pcyc`** (18h QSA @ 1M) / **`7,413 pcyc`** (18h DF) vs `#24`: `31,572 pcyc` (16h QSA @ 1M, still pays ~28K libm `cos/sin`!) | **#42** (`5.2×` faster) | Drop RoPE from `#24` |
| **DFlash2 `d=128` GQA-8 SWA** | `#24` `q4_hvx_gqa8_step_d128_{f16kv,f32}_v81` vs `#60` `q4_hvx_df_gqa8_online_step_{f16kv,f32}_v81` | `#24`: **`889 pcyc/cell`** (`14,226/16`, **0-ULP non-FTZ Sterbenz!**) vs `#60`: `1,102 pcyc/cell` (`44,073/40`, **`NG-ISA-11b` FTZ!**) | **#24** *(cherry-pick)* | Drop SWA from `#60` |
| **GDN Recurrence (`kv`, `state_step`, `dual_step`)** | **UNIQUE:** `#14` (`q4_hvx_gdn_{kv,state_step,state_step_dual}_f32_v81`) | `K=1`: `13,176→9,357` (`1.41×`); `K=4`: `52,704→36,144` (`1.46×`, `-38%` `S` sweeps) | **#14** | Unique |
| **DFlash2 Dynamic Conv2 (`2048` ch)** | **UNIQUE:** `#60` (`q4_hvx_df_conv2_f32_v81`) | `61,497 → 3,915 pcyc` (`15.7×`, `err=3.8e-6`, `160` calls/draft step) | **#60** *(cherry-pick)* | Unique across all 40 PRs |
| **GDN HMX WY FP16 Epilogues & `f16↔f32`** | **UNIQUE (but broken):** `#58` (`f16_to_f32`, `f32_to_f16`, `wy_fin`, `wy_sub`, `f16_scale_to_f32`) | `498–642 pcyc` (**4 of 6 kernels violate `NG-ISA-11b`!**) | **NONE (Reject `#58`)** | Optional Wave-2 clean rewrite w/ `#24`'s Sterbenz macro |

> **Why Wave-0 `#2` + `#32` beat `#22` on `L2`, `gnorm_sig`, and `silu_scale`:**  
> `#2` uses **scaled Padé(3,3) + `vaslacc(#24)` + folded 6th-order NR** (`2.13–2.32 pcyc/elem`, exact `NaN`/`±Inf`, `max_err=2.42e-7`), whereas `#22` & `#24` use **Cody-Waite Taylor-5 `exp` + `40.0f` integer `vmin` clamp** (`2.71–2.92 pcyc/elem`, `max_err=7.65e-7`, and `vmin(|NaN|, 40.0f)` masks `NaN` to `1.0` in `sigmoid`). Similarly, `#32` uses **15-pkt native `.qf32` NR rsqrt** (`180 pcyc/head` for L2 `d=128`), whereas `#22` uses **24-pkt serialized `.sf` NR rsqrt** (`225 pcyc/head`). Consequently, keeping only `#22`'s **`q4_hvx_conv1d4_silu_f32_v81`** (which eliminates the scalar 4-tap conv1d that `#2` left unvectorized) yields strictly better speed AND accuracy than merging `#22` wholesale.

---

## 2. Hard Invariant Verification (Line-by-Line Audit + Python Simulation)

### 2.1 Invariant 1 — GDN Recurrent State `S` MUST Stay Strictly FP32

| PR | Touches `gdn_state_dtype` or `S[128×128]`? | Verdict | Exact Details |
|---:|---|---|---|
| **#14** | Reads/writes FP32 `S[128×128]` in all 4 recurrence sites (`dn_rec_worker`, `dn_rec_wave_worker`, `dn_rec_wave_pipe_worker`, `dn_commit_worker`) | **PASS** | `S` remains 100% IEEE FP32. `q4_hvx_quant_f32_to_f16_scaled_v81` is used strictly for temporary `BT=32` Deep-HMX WY prefill tiles (existing Arm 9 path, where `S` itself stays FP32). Verified `max_ds = max_do = max_cm = 0.0e+00`. |
| **#22** | Does not touch `S` | **PASS** | Only touches conv1d+SiLU, L2 norm, gated RMSNorm, HC SiLU. |
| **#56** | Does not touch `S` | **PASS** | Only touches conv1d+SiLU, output sigmoid gate, DFlash2 SwiGLU. |
| **#58** | Modifies `dn_load_head_s`, `dn_store_head_s`, `dn_wy_hmx_fin_head`, `dn_wy_hmx_mid_head` | **FAIL (`NG-ISA-11b` degradation!)** | Does **not** flip default `gdn_state_dtype` (`0 = FP32`), **but** `q4_hvx_gdn_wy_fin_f16_v81` (`S = S*dec + f16(ds)*un_ds`, `hvx_elem_v81.S:2115`), `q4_hvx_gdn_wy_sub_f16_v81` (`L2185`), `q4_hvx_f16_scale_to_f32_v81` (`L2250`), and `q4_hvx_f16_to_f32_v81` (`L1819`) ALL widen FP16 via **`vmpy(v1.hf, 1.0h)`** — flushing every FP16 subnormal (`|x| < 6.10e-5`, all `2,046` non-zero subnormals) to `0.0` before updating FP32 state `S` during HMX WY prefill and before loading FP16 KV/embeddings! |
| **#24, #42, #60** | Do not touch `deltanet_hmx.c` | **N/A (PASS)** | — |

### 2.2 Invariant 2 — DFlash2 Speculative Verification `rollback_exact=true`

Checked every modified hunk across `dsp/spec_draft.c` (`#24`, `#42`, `#56`, `#58`, `#60`) and `dsp/deltanet_hmx.c` (`dn_commit_worker` in `#14`):
- **ZERO PRs** modify `df_ring_tags`, `df_ring_head`, `df_epoch`, `df_ring_ptr`, `q4_spec_dflash2_rollback`, `q4_spec_dflash2_verify`, or shadow-state commit/rollback control flow.
- **`#14` (`dn_commit_worker`):** Replaces the replay loop with `dn_head_step_seq_f32(..., o_out=NULL, commit_use_ref)` invoking `.Lgdn_dual_noq` + `.Lgdn_step_noq`. Verified `max_cm = 0.0e+00` (bit-exact to separate steps) and preserves `commit_use_ref` bypass. **PASS.**
- **`#42` (`spec_draft.c`):** Hoists `q4_rope_neox_sincos_f32` per block token `b` and calls `q4_rope_neox_apply_f32(..., use_r)`. Minor gap: `q4_rope_neox_sincos_f32` lacks `use_r` so `--ref-c` still executes HVX `sincos` (`1.19e-7` diff) — trivial fixup required. **PASS w/ fixup.**
- **`#24` & `#60` (`spec_draft.c`):** Both only touch inside `#ifdef __hexagon__` workers (`df_swa_gqa8_worker`, `df_conv2_worker`, `df_silu_mul_worker`) which base `spec_draft.c` already gates behind `if (!use_r)` (lines 662, 696, 762, 779, 794, 804). Rollback logic untouched. **PASS.**
- **`#58` (`spec_draft.c`):** Calls FTZ `q4_hvx_f16_to_f32_v81` **unconditionally without checking `use_r`** in `q4_spec_mtp_catchup` (L219), `q4_spec_mtp_draft` (L289), `df_swa_gqa8_worker` (L532), AND omits `use_ref` in `qsa_kv_store`/`qsa_kv_load_head` and `dn_load/store_head_s` — **breaks `--ref-c` parity!** **FAIL.**

### 2.3 Invariant 3 — Hexagon v81 ISA Legality, `NG-ISA-01/02/03/11/11b`, Stack Safety & Mathematical Accuracy

Full `.S` files from `origin/pr/<N>:dsp/asm/hvx_elem_v81.S` were parsed cleanly (zero diff-context artifacts) and mathematically simulated in Python:

| PR | `NG-ISA-01` (`.sf` math) | `NG-ISA-02` (`qf32` PHI) | `NG-ISA-03` (dual `vmem` / `vext`) | `NG-ISA-11` (`vadd(qf,qf)` / `vror`) | `NG-ISA-11b` (`vmpy.hf 1.0h`) | ASM Frame / Spills | Max C Stack Added |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **#14** | `0` | `0` | `0` | `0` *(all `vadd(qf,sf)`)* | `0` | `0 B` / `0` *(2 ABI args at `r29+#0,#4`)* | `1,024 B` (`kv[128]+delta[128]`) |
| **#22** | `0` | `0` | `0` | `0` | `0` | `0 B` / `0` *(1 ABI arg at `r29+#0`)* | `0 B` |
| **#24** | `0` | `0` | `0` | `0` | **`0` (0-ULP Sterbenz!)** | `0 B` / `0` *(1 ABI arg at `r29+#0`)* | `512 B` (`-256 B` net in SWA) |
| **#42** | `0` | `0` | `0` | `0` | `0` | `0 B` / `0` | `768–1,536 B` (`ang_f[128]` + `cos/sin`) |
| **#56** | `0` | `0` | `0` | `0` | `0` | `0 B` / `0` | `16 B` (`taps[4]`) |
| **#58** | `0` | `0` | `0` | `0` | **FAIL: 4 hits** (`L1819, L2115, L2185, L2250`) | `0 B` / `0` | `0 B` |
| **#60** | `0` | `0` | `0` | `0` | **FAIL: 2 hits** (`DF_GQA8_LOAD_KV128` `L2014, L2018`; `df_conv2` = **`0`**) | `0 B` / `0` | `20 B` (`-384 B` net in SWA) |

#### Deep Mathematical Verification Results (Python Bit-Exact Simulation)

1. **RoPE `sincos` Accuracy (`#42` vs `#24`):**
   - Over `100,001` uniform samples in $[-\pi, \pi]$, `#42`'s `q4_hvx_sincos_f32_v81` (Cody-Waite `PIO2_HI = 0x3FC90FDA`, `PIO2_LO = 0x33A22168`, deg-9 `sin` / deg-8 `cos`) achieves **`max_abs = 1.192e-7`**, **`max_ulp = 2`** (slightly above the `< 0.5 ULP` headline in `#42`'s commit title, but well within FP32 precision and `cos = 1.000000000` vs `long double`).
   - At 1M context (`pos = 1,048,575`, 64 dims, $\theta = 10^7$), `#42` matches `#24`'s double-precision libm `cos`/`sin` to **`max_abs_diff = 1.192e-7`** while running **`5.2×` faster** (`6,081` for 18h vs `31,572 pcyc` for 16h).
2. **Non-FTZ FP16 Decode (`#24` `DEQUANT_F16_128_TO_V03` vs `#58`/`#60` `vmpy.hf`):**
   - Tested exhaustively across all **`65,536`** `uint16_t` FP16 bit patterns:
     - `#24` Sterbenz decode: **`0 / 2,048` subnormal mismatches**, **`0 / 61,440` normal mismatches** (**`63,488 / 63,488` finite FP16 values 0.0-ULP bit-exact!**). *(Benign edge note: maps FP16 `±Inf`/`NaN` `0x7C00..0x7FFF` to finite `>= 65536.0f`; safe for DFlash2 KV which clamps finite `<= 65504`.)*
     - `#58` & `#60` `vmpy(v.hf, 1.0h)`: flushes **all `2,046` non-zero FP16 subnormals** (`5.96e-8 .. 6.10e-5`) to `0.0` (`NG-ISA-11b`!).
3. **`vdeal(-4)` Transposes & 8-Head Reduction (`#22`, `#56`, `#24`):**
   - 4× `vdeal(-4)` stride-4 conv1d weight de-interleave (`#22` & `#56`): verified **100% EXACT** (`v4=w0[0..31], v5=w1[0..31], v6=w2[0..31], v7=w3[0..31]`).
   - `#24` `GQA8_D128_CORE` 9-op `vdeal(-4)` 8-head reduction: verified **100% EXACT** (`v8[0..7] == [H0..H7]` replicated in `[8..15], [16..23], [24..31]`, `max_err = 8.88e-16` in FP64 check).
4. **Online Softmax Edge-Case Comparison (`#24` vs `#60`):**
   - First-cell `m_old = -FLT_MAX`, finite `s`, and `s = NaN` are all handled cleanly in `#24`.
   - **Subtle edge fix needed in `#24` (`L756`):** `q2 = vcmp.gt(|s|, 0x7F800000)` catches `NaN` (`|s| > +Inf`) but lets `±Inf` (`|s| == 0x7F800000`) slip through; flipping to `isfinite` (`vcmp.gt(0x7F800000, |s|)`, matching `#60`) closes that edge case in 0 extra cycles.
5. **Scaled FP16 Quantizer Overflow Edge (`#14` vs `#58`):**
   - At `mx = 1e-38` (and all FP32 subnormals `1e-45..1e-38`), `16.0f / mx` overflows FP32 (`> 3.4028e38`) → `+Inf` → `0.0f * (+Inf) = NaN` in **both** `#14` and `#58` (`#58` loaded `r13 = ##0x00800000` as dead code and never compared it!). Fixing `#14` to branch to `.Lqf16_zero_out` when `mx <= 0x04000000` (`~1.5e-36f`) + setting `r0 = #0` on `n < 64` eliminates both edge hazards completely.
6. **PR #14 `NG-ISA-11` & Boundary-Read Audit:**
   - Verified prologue + `loop0(..., #127)` + epilogue across `q4_hvx_gdn_kv_f32_v81`, `q4_hvx_gdn_state_step_f32_v81`, and `q4_hvx_gdn_state_step_dual_f32_v81`: all advance `S` by exactly `512` vectors (`64 KiB`) and `k`/`q`/`k_next` by exactly `128` floats (**zero OOB read**).
   - Every accumulation uses `vadd(Va.qf32, Vb.sf)` (mixed `qf32+sf`, zero `vror`, zero `vadd(qf32, qf32)` dual-accum merge), normalized once to `.sf` after `:endloop0` before any branch. Existing `test_kernels_sim.c:999-1005` already runs all-zero + sparse-1 `NG-ISA-11` torture checks on `gdn_kv` & `gdn_state_step`; add the matching torture case for `gdn_state_step_dual` during merge.
   - Verified `q4_hvx_gdn_state_step_dual_f32_v81` register map (`v0..v31`, exact 32/32 HVX regs; `r0..r11` caller-saved only; VLIW read-before-write at `v8` reload is 100% legal). *(Minor comment nit: `.Lgdn_step_noq` is 13 pkts/row and `.Lgdn_dual_noq` is 17 pkts/row vs comments saying 11 / 15.)*
7. **Sigmoid / SiLU Comparison (`#2` vs `#22`/`#24` vs `#56`):**
   - `[-16, 16]` `max_abs`: Wave-0 `#2` `2.42e-7` (exact `±Inf`/`NaN`), `#56` `1.69e-7` (exact `NaN`, `4.7e-38` at `-Inf`), `#22`/`#24` `7.65e-7` (masks `NaN` → `1.0` in `sigmoid` via integer `vmin(|NaN|, 40.0f)`).
   - For `#22`'s `q4_hvx_conv1d4_silu_f32_v81` (our cherry-pick): `SiLU(NaN) = NaN * 1.0 = NaN` still propagates `NaN` correctly!

---

## 3. Per-PR Detailed Technical Notes

- **PR #14 (`APPROVE-WITH-FIXES`):** Highest-impact GDN PR in E-2. Cuts `K=1` GDN head recurrence `13,176 → 9,357 pcyc` (`1.41×`), cuts `K=4` recurrence `52,704 → 36,144 pcyc` (`1.46×`, eliminating `(batch_k - 1)` full `64 KiB` `S` sweeps across all 4 recurrence loops including `dn_commit_worker`!), and accelerates HMX WY `dn_quant_f32_to_f16_scaled` `83.64×` (`0.50 pcyc/el`) with exact IEEE `sfrecipa`/`sfmpy:scale`. Apply the 2 `quant_f32_to_f16_scaled` guards + `dual_step` zero-state sim test.
- **PR #42 (`APPROVE-WITH-FIXES`):** Cleanest and fastest RoPE implementation (`5.2×` faster than `#24` on QSA 1M, `127×` on DFlash2), using `vmemu` on `heads` and preserving exact 1M Cody-Waite double reduction + M-RoPE 3-section indexing. Apply the `use_ref` plumbing into `q4_rope_neox_sincos_f32` and `.S` zero-count guards.
- **PR #24 (`CHERRY-PICK GQA-8 SWA ONLY, CLOSE`):** Contains the ONLY `NG-ISA-11b`-compliant DFlash2 `d=128` GQA-8 SWA kernel (`DEQUANT_F16_128_TO_V03` 0-ULP Sterbenz + 9-op `vdeal(-4)` tree, `889 pcyc/cell`, `1.24×` faster than `#60`!). Drop its RoPE (superseded by `#42`) and SwiGLU (superseded by Wave-0 `#2`). Apply the `±Inf` `isfinite` flip + `isfinite(ls_vec[g])` guard.
- **PR #22 (`CHERRY-PICK conv1d4_silu ONLY, CLOSE`):** Its `q4_hvx_conv1d4_silu_f32_v81` (`3.76 pcyc/ch`, `29.9×`, `1.95×` faster than `#56`) is the sole clean way to eliminate Wave-0 `#2`'s remaining scalar 4-tap conv1d loop across `245,760` channels/token. Drop its `l2_norm_128`, `gdn_gnorm_sig_128`, and `silu_scale_inplace` (all slower than Wave-0 `#32` + `#2`). Add `.S` `r6==0` guard + `vmemu` & tail loop in `dn_conv_worker` so non-power-of-2 `nw` (e.g. `nw=6`) never falls back to scalar.
- **PR #60 (`CHERRY-PICK df_conv2 ONLY, CLOSE`):** `q4_hvx_df_conv2_f32_v81` is 100% unique across all 40 PRs (`15.7×`, `3,915 pcyc`, eliminates 160 scalar 2,048-ch dynamic conv2 calls per DFlash2 draft step, `dyn` 8B-aligned verified via `sp_alloc128` + `512`-float row stride). Reject its GQA-8 SWA due to `NG-ISA-11b` FTZ (`vmpy.hf 1.0h`) and `24%` lower speed vs `#24`.
- **PR #56 (`REJECT / CLOSE`):** Completely dominated by `#22` (`conv1d`) and Wave-0 `#2` (`sigmoid_mul`, `silu_mul`) by `1.95×–2.61×`; collides with `#24` on `q4_hvx_swiglu_inplace_f32_v81`.
- **PR #58 (`REJECT / CLOSE`):** Disqualified by 4 `NG-ISA-11b` FP16 subnormal FTZ violations, 6 unguarded `--ref-c` bypasses, dead `r13=0x00800000` subnormal overflow bug, and direct symbol collision with `#14`. If future `pp=128/512` live profiling shows HMX WY epilogues (`wy_fin`/`wy_sub`/`f16_scale_to_f32`) taking >1% wall time, write a clean Wave-2 PR reusing `#24`'s 0-ULP Sterbenz macro with strict `!use_ref` guards.

---

## 4. Clean Deduplicated Merge Plan (Cluster E-2 Wave-1)

**Precondition:** Land Wave-0 (`#6` `build_dsp.sh` → `#32` → `#2` → `#50`) first.

1. **Merge `#14`** (+ 2 guards in `q4_hvx_quant_f32_to_f16_scaled_v81` + zero/sparse-1 `dual_step` sim test). Rebase `test_kernels_sim.c` tail cleanly.
2. **Merge `#42`** (+ `use_ref` param on `q4_rope_neox_sincos_f32` + `.S` `r1==0`/`r4==0` guards). Rebase `qsa_attn.c` & `spec_draft.c` cleanly.
3. **Cherry-pick `#24` GQA-8 SWA ONLY** (`DEQUANT_F16_128_TO_V03`, `GQA8_D128_DOT`, `GQA8_D128_CORE` w/ `isfinite` `q2` flip, `q4_hvx_gqa8_step_d128_{f16kv,f32}_v81`, `df_swa_gqa8_worker` w/ `isfinite(ls_vec[g])`, and SWA sim test). **Close `#24`.**
4. **Cherry-pick `#22` `q4_hvx_conv1d4_silu_f32_v81` ONLY** (replacing Wave-0 `#2`'s scalar conv1d + separate `q4_hvx_silu_f32_v81` in `dn_conv_worker` & `q4_deltanet_layer_forward`; add `.S` `r6==0` guard + `vmemu` + `n64` tail for any `nw`). **Close `#22`.**
5. **Cherry-pick `#60` `q4_hvx_df_conv2_f32_v81` ONLY** (`DF_CONV2_BODY`, `q4_hvx_df_conv2_f32_v81`, `df_conv2_worker` wiring, optional `nw==1` `df_conv2()` wiring, and conv2 sim test). **Close `#60`.**
6. **Close `#56` and `#58`** (superseded / `NG-ISA-11b` + `--ref-c` disqualified).
7. **Post-Merge Gate:** Run `dsp/build_dsp.sh` + `tests/check_asm.py --strict-needed --strict-qf32-phi --max-frame-bytes 16384` (`0` spills, `0` NG-ISA-01/11/11b) + `hexagon-sim --mv81` (`test_kernels_sim`, `fails=0`) + `test_golden_host` (`rollback_exact=true`) before live SM8850 Sybil CCC A/B.
