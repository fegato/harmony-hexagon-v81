# PR Review Report — Cluster F (Host Vision, Oryon v3 `i8mm`, Adreno 840v2 OpenCL)

> **Scope:** 7 Hermes PRs (`#12`, `#34`, `#36`, `#48`, `#64`, `#70`, `#80`) against base commit `1ff9cfc8` in `harmony-github-stage`.
> **Audit Mode:** Strictly read-only inspection of all 7 diffs, base source parity (confirmed `src/vision_enc.c`, `src/tier2_neon.c`, `src/tier2_gpu_cl.c`, and `src/build_host.sh` match `1ff9cfc8` byte-for-byte in the local workspace), cross-checked against `docs/reviews/PR_AUDIT_STATIC_ALL40.md` and SM8850 hardware telemetry (`SM8850_TRI_ENGINE_ASM_DEC2026.md`). Zero workspace code edits, zero ADB calls.

---

## 1. Executive Verdict Table

| PR | Target Files | Diff Stat | Verdict | Role in Host Wave 1 | Key Reason / Required Fixups |
|---:|---|---|---:|---|---|
| **#12** | `src/vision_enc.c`, `src/test_host_unit.c` | `+497 / -58` | **APPROVE (with 2 tiny fixups)** | **Wave 1 — Step 1 (Vision CPU Core)** | Best Vision `i8mm` design (`2×8` pre-packed `X` once in `O(M·K)` + `4×4` & `1×4` SMMLA + persistent `vis_pool_t` + 8T pin fix + 72-line unit tests). **Fixups:** guard unused `vis_dot_q8_0_sdot_{4x4,1x4}` with `#if !defined(__ARM_FEATURE_MATMUL_INT8)` (`-Wunused-function` on Android!), pass `nw` cleanly on partial `pthread_create` fail & save/restore caller affinity on `vis_pool_destroy`. |
| **#36** | `src/vision_enc.c` | `+256 / -31` | **APPROVE & REBASE on `#12`** | **Wave 1 — Step 2 (Vision Non-GEMM)** | Strong orthogonal complement to `#12`: head-local `K/V` packing + 4× query-tiled NEON attention + NEON minimax exp (`max_rel=3.185e-5`) + NEON LayerNorm + NEON GELU-tanh (`max_abs=3.535e-6`). **Fixups:** rebase onto `#12`'s `vis_pool_t` + `gemm_run_worker` epilogue, add unit tests & re-verify 27L `golden_224` (`>= 0.9985`). |
| **#64** | `src/vision_enc.c` | `+280 / -61` | **CLOSE / REJECT (optional Wave 2 cherry-pick of LDS OpenCL only)** | **Hold / Drop** | CPU half **strictly inferior duplicate of `#12`** (`8× vcombine_s8` repacking `X` inside inner `O(M·N·K)` loop, no `1×4`, no persistent pool, no 8T fix, 0 tests). OpenCL 16×16 LDS + `f16_u16_exact` is safer than base, but has a `char ext[2048]` `CL_INVALID_VALUE` truncation bug on Adreno, still allocates/frees ~440 `COPY_HOST_PTR` buffers + 110 blocking readbacks per image, and `--vision-backend auto` already defaults to `cpu`. |
| **#34** | `src/tier2_neon.c`, `src/test_host_unit.c` | `+382 / -65` | **APPROVE (with 3 small cleanups)** | **Wave 1 — Step 3 (Tier-2 `i8mm` Base)** | Best `tier2_neon.c` `i8mm` architecture: pre-packs `2×8` weights outside `mp` loop (`t2_i8mm_pack64_2row`), dual-accum `t2_i8mm_dot64_packed` hides SMMLA latency, clean odd-`M` `mb=ma` (no duplicate tail), and ONLY Tier-2 PR with `M=3,4` unit tests. **Cleanups:** drop `if (r==31u) break;` (use `t0`/`t1` pointers like `#70`), pack `wp[8]` per subgroup in `W4_G64` (avoid 32-vec stack spill), adopt `#80`'s `vld1_s8` in `FNT-i8`. |
| **#70** | `src/tier2_neon.c` | `+249 / -5` | **CHERRY-PICK ONLY (SwiGLU + FWHT), CLOSE PR** | **Wave 1 — Step 4 (Cherry-pick)** | `W4_G64`/`Q8_G64` `i8mm` duplicates `#34` with worse scheduling (serial single-accum `t2_dot64_reg_i8mm_2x2`, no weight pre-pack across `m`, 0 tests). **Cherry-pick ONLY** `t2_swiglu_inplace()` (`max_abs=3.641e-5`, 0 `NaN`, 0 `libm expf`) and `vld4q`/`vst4q` radix-4 FWHT `h=1,2` (speeds up both `M=1` and `M>=2`!) + add unit test. |
| **#80** | `src/tier2_neon.c` | `+435 / -63` | **CHERRY-PICK ONLY (`W2/W3/W6` + `vld1_s8`), CLOSE PR** | **Wave 1 — Step 5 (Cherry-pick)** | Direct symbol collision with `#70` (`t2_dot64_reg_i8mm_2x2`) and direct body collision with `#34` (`T2_FNTI8_MULTI_BODY` vs `T2_FNTI8_BATCH_BODY`), 0 unit tests. **Cherry-pick ONLY** `W2_G64`/`W3_G64` (shared `hi` plane)/`W6_G64` `M>=2` loops (rewired onto `#34`'s dual-accum `t2_i8mm_pack64_2row` + `t2_i8mm_dot64_packed`) + `vld1_s8` load in `FNT-i8`, and extend `#34`'s `M=3,4` test to all 5 TILE32 qtypes. |
| **#48** | `src/tier2_gpu_cl.c`, `src/q4_runtime.h`, `src/test_host_unit.c` | `+287 / -77` | **APPROVE (Wave 2 / Low-Priority Opt-in `trio`)** | **Wave 2 (Opt-in `trio` polish)** | Cleanest OpenCL PR: pure `dlopen`, 2-step `CL_DEVICE_EXTENSIONS` query, legal `2.25 KiB`/`1.125 KiB` LDS activation caching, division-free FWHT, CL1.2 fallback, clean affinity guard, 31-line unit test. **Caveats:** unused on default `dma40` (`V3`/`V35`/`V4_fitq`), `fast_cores_mask` is a harmless no-op on SM8850 (`760/1024 >= 2/3`), should check `CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR` bit 1 (`_PACKED`) or fall back `DP4A+SG64 -> SG64 -> CL1.2`. |

---

## 2. Exact Duplicate & Overlap Matrix

Automated static analysis (`PR_AUDIT_STATIC_ALL40.md`) flagged only `vis_dot_q8_0_i8mm_4x4`. Line-by-line inspection exposes **5 real collision/overlap surfaces** across Cluster F:

| File | Symbol / Region | Colliding PRs | Nature of Overlap | Winner / Resolution |
|---|---|---|---|---|
| `src/vision_enc.c` | `vis_dot_q8_0_i8mm_4x4` & `gemm_run_worker` Q8_0 4×4 dispatch | **`#12`** vs **`#64`** | Exact symbol collision + **incompatible activation layout** (`#12` pre-packs `2×8` `xp` pairs in `vis_quant_mat_q8_0_worker`; `#64` repacks `x0..x3` inside inner `O(M·N·K)` loop). | **Take `#12`**, drop `#64` CPU half. |
| `src/vision_enc.c` | `gemm_run_worker` Q8_0 4×4 epilogue & `attn_run_worker` signature | **`#12`** vs **`#36`** | Minor textual overlap (`#12` switches workers to `vis_pool_fn_t`; `#36` vectorizes bias+GELU+residual epilogue & `attn_run_worker` body). | **Compose `#12` + `#36`** (~10-line merge). |
| `src/tier2_neon.c` | `static inline t2_dot64_reg_i8mm_2x2` | **`#70`** vs **`#80`** | **Verbatim duplicate `static inline` definition** -> hard compile error if both merged directly. | Drop both; use **`#34`'s** `t2_i8mm_pack64_2row` + dual-accum `t2_i8mm_dot64_packed`. |
| `src/tier2_neon.c` | `t2_tile32_gemm_rows` (`W4_G64` & `Q8_G64`, `M >= 2`) | **`#34`** vs **`#70`** | Exact same hot loops. `#34` pre-packs weights outside `mp` loop + 2 accumulators + odd-`M` `mb=ma` + unit tests; `#70` uses single serial accumulator + re-packs per token pair + 0 tests. | **Take `#34`** (incorporating `#70`'s safe `t0`/`t1` row-tile pointers). |
| `src/tier2_neon.c` | `T2_FNTI8_DEFINE_NEON_K` (`M >= 2` body) | **`#34`** vs **`#80`** | Exact same `p += 4` + `vzip{1,2}q_u16` + `vtrn{1,2}q_u32` SMMLA algorithm (`T2_FNTI8_BATCH_BODY` vs `T2_FNTI8_MULTI_BODY`). | **Take `#34`'s** `mb=ma` structure (no duplicate `has_odd` SDOT path) + **`#80`'s** `vcombine_s8(vld1_s8(xm0), vld1_s8(xm1))` (avoids GPR↔FP domain crossing). |

*(Note: `#48` touches `src/tier2_gpu_cl.c` + 2 additive lines in `src/q4_runtime.h` and has **zero code overlap** with any other Cluster F PR.)*

---

## 3. Hard Host Invariants Audit

### 3.1 Exact 4 `DT_NEEDED` & Pure `dlopen` OpenCL
- **Status: PASS across all 7 PRs.**
- None of `#12`, `#34`, `#36`, `#48`, `#64`, `#70`, `#80` modify `src/build_host.sh` or link flags.
- Both OpenCL PRs (`#48` in `src/tier2_gpu_cl.c`, `#64` in `src/vision_enc.c`) resolve all OpenCL entry points (`clGetDeviceInfo`, etc.) exclusively via `dlopen("libOpenCL.so")` + `dlsym`. Android ELF stays strictly `RUNPATH=[/vendor/lib64]` and 4 `NEEDED` (`libcdsprpc.so`, `libdl.so`, `libm.so`, `libc.so`).

### 3.2 ARMv8.4-A `i8mm` (`smmla` / `vmmlaq_s32`) Compilation & SM8850 Runtime Safety
- **Compile flags:** Base `1ff9cfc8:src/build_host.sh` **already compiles Android targets with `-march=armv8.4-a+fp16+dotprod+i8mm`**, which defines `__ARM_FEATURE_MATMUL_INT8` (and `Q4_T2_ARM64_I8MM` in `src/tier2_neon.c:55`). Host `cpu` / `host-ref` builds define `-DQ4_NO_ASM`, keeping portable scalar paths intact.
- **SM8850 hardware confirmation:** Verified live SM8850 Oryon v3 `/proc/cpuinfo` (`SM8850_TRI_ENGINE_ASM_DEC2026.md:7,92`) exposes `i8mm` (`AT_HWCAP2 = 0x000040003cbb73ef`, `HWCAP2_I8MM` bit 13 = `0x2000` set). **100% safe on Redmagic 11 Pro (SM8850) and all Snapdragon 8 Gen 1+ / ARMv8.6+ devices.**
- **Portability / HWCAP caveat:** None of `#12`, `#34`, `#64`, `#70`, `#80` check `getauxval(AT_HWCAP2) & HWCAP2_I8MM` at runtime (compile-time `#ifdef` only). Fine for our SM8850 binary since `build_host.sh` already targets `+i8mm`; if pre-ARMv8.6 Android devices are ever supported with a single binary, gate `i8mm` dispatch on `getauxval(AT_HWCAP2)` or compile dual-ISA targets.
- **`#12` compile-warning defect (`-Wunused-function`):** Under `-march=...+i8mm`, `vis_dot_q8_0_sdot_4x4` and `vis_dot_q8_0_sdot_1x4` lose all callers in `src/vision_enc.c` (`vis_dot_q8_0_sdot_1x1` remains called for `M % 4` tails), triggering `-Wunused-function` under `-Wall -Wextra` unless wrapped in `#if !defined(__ARM_FEATURE_MATMUL_INT8)`.

### 3.3 Mathematical & Vision Accuracy Parity (`golden_224 cos >= 0.9985`, `3/3` E2E)
- **`#12` SMMLA `4×4` & `1×4`:** Exact ARMv8.4 `vmmlaq_s32` (`2×8 × 8×2 → 2×2` row-major `[r0t0, r0t1, r1t0, r1t1]`) with `w01_sc = [dw0, dw0, dw1, dw1]`, `x01_sc = [dx0, dx1, dx0, dx1]` — **0-ULP identical** to `sdot` (`0` approximation; verified mathematically + `#12` unit test).
- **`#36` Vision NEON approximations (verified across 20,001 points):**
  - `vis_exp_f32x4_neon`: comment claims `< 3e-7`, actual measured `max_rel_err` across `[-87, 20]` is **`3.185e-5`** (`c5 = 0.0018775767` paired with Taylor `c1..c4`); cleanly flushes `x <= -88` to `0.0f` (`ni = (-127+127)<<23 = 0`).
  - `vis_gelu_tanh_f32x4_neon`: `z / (1 + exp(clamp(-2u, -20, 20)))` has **`max_abs_err = 3.535e-6`** across `[-12, 12]`.
  - `vis_layernorm`: switches 2-pass mean/variance accumulation from FP64 to 4×-unrolled FP32 (`(x - mu)^2` non-negative, well-conditioned).
  - **Accuracy verdict:** Unlikely to move 27L ViT cosine by more than `~1e-5` (well above `golden_224 >= 0.9985`), **but mandatory to verify on real 27L `golden_224` (`FP16` & `Q8_0`) + `3/3` shapes E2E** before shipping because `#36` has 0 unit tests.
- **`#34` / `#80` `FNT-i8` `i8mm` transpose:** Verified exact lane permutation of `vzip{1,2}q_u16` + `vtrn{1,2}q_u32`: `ws0 = [(r0s0p0,r0s0p1), (r0s0p2,r0s0p3), (r1s0p0,r1s0p1), (r1s0p2,r1s0p3)]` and `ws1` identically for `s1` — **bit-exact** against base `vdotq_s32`!
- **`#70` `t2_swiglu_inplace`:** Verified across `[-100, 100]` (incl. `z ≈ -126` underflow boundary): **`max_abs_err = 3.641e-5`**, `0` NaN, `0` Inf; `vld4q`/`vst4q` radix-4 FWHT `h=1,2` is **0-ULP exact**.

### 3.4 Thread Pool Lifecycle, Stack Safety & SM8850 Core Affinity
- **SM8850 Oryon v3 Topology:** **`6× 3.63 GHz` Performance cores (`[0..5]`) + `2× 4.61 GHz` Prime cores (`[6..7]`) — ZERO little cores.**
- **`#12` `vis_pool_t` lifecycle & affinity:**
  - Pool is initialized at start of `q4_vis_encode_rgb()` and unconditionally joined/destroyed at `done:` (every error return + normal exit -> **zero thread leaks, zero hang on single-shot CLI exit**).
  - `vis_pin_core()` fixes base's 8T collision on cores `[2..3]` (`<=6T → [2..7]`, `>6T → [2..7, 0..1]`; comment mislabels `[0..1]` as "little cores" — harmless cosmetic comment).
  - **2 small fixups needed:** (1) pass `nw` in `vis_pool_warg_t` and lock `p->mu` when updating `p->nw = started` (avoids unlocked read race if a `pthread_create` fails partway); (2) save/restore caller's `sched_getaffinity` around `vis_pool_init`/`vis_pool_destroy` so `--serve` HTTP threads don't remain pinned to core 2 after encoding an image.
  - Note: `#12` changes `out->backend_used` from `"neon-cpu"` to `"neon-i8mm"` (no unit test breaks; confirm telemetry consumers expect it).
- **`#34` / `#70` / `#80` (`tier2_neon.c`):** Preserve existing 6T `[2..7]` persistent pool, `1.23×` prime-weighted row split, and v3.6 ADPF hint session untouched. Stack usage in `#34` `T2_FNTI8_BATCH_BODY` is `6 KiB` (`fm[16][8] + as0[16][8] + as1[16][8]`, completely safe on 8 MiB Linux/Android pthread stacks; `W4_G64`'s `wp[4][8]` = 32 vecs should be shrunk to per-subgroup `wp[8]` to prevent NEON register spills).
- **`#48` (`tier2_gpu_cl.c`) big-core guard:** `qcl_affinity_guard_t` cleanly restores `prev` mask on every return/error path (zero leak). **On SM8850, `caps = {760×6, 1024×2}` satisfies `3*760 >= 2*1024` for all 8 cores, so `q4_tier2_gpu_select_fast_cores_mask` returns `0ULL` (complete no-op on Redmagic 11 Pro; only activates on 3-cluster phones with `<682` little cores).**

### 3.5 Adreno 840v2 OpenCL, KGSL 2,000 ms Watchdog & Fallback Audit (`#48` & `#64`)
- **Extension / DP4A fallback (`#48`):**
  - Correctly queries `CL_DEVICE_EXTENSIONS` with 2-call dynamic sizing (`ext_sz < 65536`) and probes `cl_khr_integer_dot_product` + `cl_qcom_reqd_sub_group_size` (Qualcomm Adreno uses Khronos `cl_khr_*`, not ARM Mali's `cl_arm_integer_dot_product`).
  - **Gap:** Does NOT query `CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR (0x1073)` bit 1 (`_4x8BIT_PACKED`) before using `dot_acc_sat_4x8packed_{ss,us}_int`, and its single-step fallback drops **both** DP4A **and** `sg64` on compile failure (should use 2-stage fallback `CL3.0+DP4A+SG64 → CL1.2+SG64 → CL1.2`). `dot_acc_sat` cannot saturate (`max sum = 1,048,576 << INT32_MAX`).
  - **LDS & KGSL 2,000 ms watchdog:** `t2_gate_up_swiglu` = `2.25 KiB`, `t2_down_weighted` = `1.125 KiB` (safe `<< 32–64 KiB` Adreno SP LDS), all barriers precede early `return`, `trio` per-layer dispatches take `~0.1–2 ms` (`>1000×` under KGSL 2,000 ms watchdog) with explicit `clFlush`.
  - **Full-system cost (Rule #2):** `tier2_gpu_cl.c` is opt-in `--tier2-mode trio` ONLY. Default `--tier2-mode dma40` on `V3`/`V35`/`V4_fitq` uses zero GPU/CPU cycles (and beat `trio` by `3.4–4.6×` on live SM8850 `#254`).
- **Vision OpenCL (`#64`):**
  - **Real bug (`vision_enc.c:290`):** Uses fixed `char ext[2048]`; on Adreno 840v2 where `CL_DEVICE_EXTENSIONS` exceeds `2,048 B`, `clGetDeviceInfo` returns `CL_INVALID_VALUE (-30)` and silently disables `VIS_SG64`!
  - **LDS & KGSL 2,000 ms watchdog:** `16×16` workgroup (`4.125 KiB` LDS `sX[16][33] + sW[16][33]`), barriers precede early `return`, non-FTZ `f16_u16_exact` eliminates `vload_half`/`convert_half`. Single tiled GEMM (`<= 4.7 GFLOP`) is `~3–15 ms` (safe vs KGSL 2,000 ms, unlike base's un-tiled `lsz={16,1}` which stalled for `227.5 s` in `#285`).
  - **Full-system cost (Rule #2):** `vis_ocl_gemm()` still performs **~440 `clCreateBuffer(COPY_HOST_PTR)` + `clReleaseMemObject` calls and 110 blocking `EnqueueReadBuffer` flushes per 27L image**, bouncing between GPU GEMMs and CPU RoPE/LN/Attention — cannot beat `#12 + #36` Oryon `i8mm` CPU (`--vision-backend auto` already defaults to `cpu` as of v3.6).

---

## 4. Exact Host Wave 1 Merge & Composition Plan

Apply strictly in this order on top of our current local v3.9 (`src/build/q4-npu-v39`), keeping `src/build/q4-npu-v38` & `v39` immutable until live SM8850 A/B passes:

1. **Wave 1A — Vision CPU Rocket (`#12` + `#36` composed in `src/vision_enc.c` + `src/test_host_unit.c`):**
   - Apply **PR `#12`** first, with 3 mandatory small fixups:
     1. Wrap `vis_dot_q8_0_sdot_4x4` and `vis_dot_q8_0_sdot_1x4` in `#if !defined(__ARM_FEATURE_MATMUL_INT8)` (`TOTAL_WARNINGS=0`).
     2. Pass `nw` inside `vis_pool_warg_t` + lock `p->mu` around `p->nw = started`, and save/restore caller `sched_getaffinity` in `vis_pool_init`/`vis_pool_destroy`.
     3. Correct `[0..1]` comment ("Perf cores", not "little cores").
   - Rebase **PR `#36`** directly onto `#12` (adapting `attn_run_worker` to `vis_pool_fn_t` and dropping `#36`'s `vis_gelu_tanh_f32x4_neon` epilogue cleanly into `#12`'s 4×4 `i8mm` loop).
   - Add unit tests for `vis_exp_f32x4_neon`, `vis_gelu_tanh_f32x4_neon`, and NEON `vis_layernorm`, then run **real 27L `golden_224` (`FP16` & `Q8_0`, require `cos >= 0.9995`)** + `test_host_unit`!
   - **Close PR `#64`** (do NOT merge CPU half; optionally defer `#64`'s 16×16 LDS OpenCL + `f16_u16_exact` with 2-step `ext_sz` fix to Wave 2 if `--vision-backend gpu` is ever prioritized).
2. **Wave 1B — Tier-2 Oryon `i8mm` + NEON SwiGLU/FWHT (`#34` + cherry-picks from `#70` & `#80` in `src/tier2_neon.c` + `src/test_host_unit.c`):**
   - Apply **PR `#34`** base (`t2_i8mm_pack64_2row`, dual-accum `t2_i8mm_dot64_packed`, `W4_G64`/`Q8_G64`/`FNT-i8`, `M=3,4` tests), applying 3 cleanups:
     1. Replace `if (r == 31u) break;` with separate `t0`/`t1` pointers (`#70` pattern).
     2. Pack 1 subgroup `wp[8]` at a time in `W4_G64` (avoid 32-vector spill).
     3. Replace `memcpy`+`vcreate_u64` in `T2_FNTI8_BATCH_BODY` with `#80`'s `vcombine_s8(vld1_s8(xm0), vld1_s8(xm1))`.
   - Cherry-pick from **PR `#70`**: `t2_swiglu_inplace()` + `vld4q_f32`/`vst4q_f32` radix-4 FWHT `h=1,2` butterfly; **close PR `#70`**.
   - Cherry-pick from **PR `#80`**: `W2_G64`, `W3_G64` (shared `hi`), and `W6_G64` `M >= 2` loops rewired onto `#34`'s `t2_i8mm_pack64_2row` + `t2_i8mm_dot64_packed`; extend `#34`'s `M=3,4` parity test to all 5 TILE32 qtypes (`qi = 0..4`) + SwiGLU/FWHT check; **close PR `#80`**.
3. **Wave 2 (Optional / Low Priority) — PR `#48` (`src/tier2_gpu_cl.c` + `src/q4_runtime.h` + `src/test_host_unit.c`):**
   - Merge cleanly after Wave 1 with 1 minor improvement: 2-stage build fallback (`CL3.0+DP4A+SG64 → CL1.2+SG64 → CL1.2`, or query `CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR` bit 1 `_PACKED`). Keep zero impact on default `dma40` path.
4. **Post-Merge Verification Gate (before any live promotion):**
   - `TOTAL_WARNINGS=0` (`cpu`, `host-ref`, Docker NDK r29 `android`), `test_host_unit` 100% PASS, `readelf -d` exact 4 `NEEDED` + `RUNPATH=[/vendor/lib64]`, `llvm-objdump -d` `smmla` count check, `NO_CONVERT_HALF=PASS`, offline 27L ViT `golden_224` parity (`>= 0.9985`), then live SM8850 A/B (`vision_enc` ms on `shapes_384x256` PNG/JPEG + `3/3` shapes E2E; `tier2_neon` `hybrid-cpu` `M>=2` verify).
