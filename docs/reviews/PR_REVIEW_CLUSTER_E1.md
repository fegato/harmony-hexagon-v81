# PR Review Audit — Cluster E-1: QSA Attention & KV Cache (`#20`, `#46`, `#52`, `#54`, `#62`, `#78`)

**Audit Date:** 2026-12-13  
**Reviewer:** `res-other-socs` (Wave 2 Slot 3)  
**Repository Audited (read-only):** `<github-mirror>`  
**Base Commit:** `1ff9cfc8` (`origin/main`)  
**Target Architecture:** Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon v81 HVX 128-byte mode) running `Qwen4-35B-A3B` (10 QSA trunk layers `3,7,…,39` + MTP slot `40`; 16 Q / 2 KV GQA-8, `head_dim = 256`, 4-head `R=4` `dim=128` block indexer, output gate-sigmoid, K8V4_G64 / INT8_SYM / BF16 / FP16 KV cache; plus adjacent MoE 256E router, PLE layer-1 conv4, and vocab argmax kernels bundled inside `#54`/`#62`).  
**Constraints Respected:** Zero edits to code/headers; zero ADB calls; static ASM/C/ABI/math verification against `NO_GO_GRAVEYARD.md` (`NG-ISA-01`..`NG-ISA-12`), `tests/check_asm.py`, and Dec-12 upstream invariants (`llama.cpp#33007`, `ik_llama.cpp#3128`, `PolyStrata#675`).

---

## 1. Executive Summary & Verdicts

All six PRs in Cluster E-1 were authored independently against the same base commit `1ff9cfc8` and append bare-metal Hexagon v81 HVX kernels to the same four core files (`dsp/asm/hvx_elem_v81.S`, `dsp/q4_dsp_internal.h`, `dsp/qsa_attn.c`, `dsp/tests_sim/test_kernels_sim.c`), with `#54` and `#62` also modifying `dsp/moe_fused.c` identically.

**Headline findings:**
1. **Heavy duplication & 1 hard linker symbol collision:** Merging blindly fails immediately at link time (`q4_hvx_softmax_f32_v81` is defined in **both** `#54` and `#62`) and introduces **6 overlapping functional slots** (4 implementations of QSA gate-sigmoid, 3 of BF16 KV unpack, 2 of BF16 KV pack, 2 of GQA-8 online Flash step, 2 of 4-head R=4 indexer, and 2 of MoE 256E router softmax).
2. **Clean Hexagon v81 ISA baseline across all 6 PRs:** Static verification of all 4,546 added assembly lines confirms **`0` `NG-ISA-01`** banned IEEE-FP vector ops, **`0` `NG-ISA-02`** `qf32` branch PHIs, **`0` `NG-ISA-03`** dual-`vmem`/bundled-`vextract`/`l2fetch+vmem` hazards, **`0` `NG-ISA-11`** `qf32+qf32` zero-poison, **`0` `NG-ISA-11b`** `vmpy.hf` FTZ, **`0` `allocframe`**, **`0` `call`**, **`0` callee-saved `r16..r27` clobbers**, and **`0` non-PIC symbol loads**.
3. **Six concrete correctness/hygiene bugs caught in deep review (blockers before merge):**
   - **B1 (`#54` & `#62` `q4_hvx_softmax_f32_v81`, CRITICAL — `PolyStrata#675`):** Both check only `isnan(x)` (`|x| > 0x7F800000`) and miss `+Inf` (`0x7F800000`). A single `+Inf` router logit causes `+Inf - +Inf = NaN` in Pass 2 and silently zeroes **all 256 expert probabilities** (dead MoE layer).
   - **B2 (`#20` `q4_hvx_dequant_f16_256_v81`, CRITICAL):** Omits the `exp5 == 0x1F` (`±Inf`/`NaN`) branch present in base `q4_f16_to_f32_bits`; silently converts FP16 `+Inf` (`0x7C00`) to `+65536.0f` and FP16 `NaN` to finite floats `[65536..131008]`.
   - **B3 (`#52` `qsa_kv_store` / `qsa_kv_load_head`, HIGH):** (a) Allocates **`2,048 B`** `float vc_tmp[512]` on the FastRPC worker stack; (b) calls HVX unconditionally without checking `Q4_STEP_FLAG_REF_C_KERNELS` (and `#ifndef __hexagon__`-hides `qsa_clamp_i32`), **breaking `--ref-c`**; (c) `amax8` uses signed `vmax.w` on `|x|` so `NaN` wins as max, and `quant_v4` can overflow bit 7→8 in `vasl(v5.h, #4)` on `NaN`, corrupting the neighbor nibble byte.
   - **B4 (`#20` `q4_hvx_qsa_idx4_score_f32_v81`, HIGH):** Uses aligned-only `vmem` and gates dispatch on `((uintptr_t)kb & 127u) == 0u`, but `ix->ix_pooled` comes from `realloc()` (unaligned to 128 B) → silently falls back to scalar C (`3,324 pcyc/blk`). Completely superseded by `#54` (`vmemu` + register-resident `qi`, `211.8 pcyc/blk`).
   - **B5 (`#78` `dsp/qsa_attn.c`, HIGH):** Calls `q4_hvx_qsa_gate_sigmoid_scale_f32_v81` unconditionally inside `qsa_attn_worker` (omitting `if (!j->use_ref)`) and `#ifndef __hexagon__`-hides `qsa_sigmoid`, **breaking `--ref-c`**; also 100% functionally duplicated by `#52` + `#54`.
   - **B6 (`#62` `q4_hvx_argmax_f32_v81`, MEDIUM):** 32→1 reduction uses integer `vcmp.eq(v4.w, v0.w)` instead of IEEE FP equality (`!gt(a,b) && !gt(b,a)`), breaking lowest-index tie-breaking whenever `+0.0f` (`0x00000000`) and `-0.0f` (`0x80000000`) tie for maximum across different lanes; also omits `use_ref` plumbing in `q4_extract_topk_row`.

### Per-PR Verdict Table

| PR | Head SHA | Files / +LOC | Verdict | What to Take vs Drop |
|---|---|---|---|---|
| **#46** | `1ed9a754f607` | 4 / `+737` | **MERGE** | Take intact: cleanest, `6.4×` more accurate GQA-8 online Flash step (`6.56e-7` err, 6 reg args, `alpha==1` fast AXPY, `--ref-c` clean). |
| **#54** | `4d882db73c40` | 5 / `+1032/-22` | **MERGE-WITH-FIXES** | Take all 3 kernels (`idx_score_4h` `15.7×`, `qsa_gated_out` `16.5×` at all 4 sites, `softmax_f32` `19.8×`), **after applying `PolyStrata#675` `+Inf` guard** in `q4_hvx_softmax_f32_v81` (and matching scalar C fallback in `dsp/moe_fused.c`). |
| **#52** | `c5b334e6fcd5` | 4 / `+862` | **MERGE-WITH-FIXES** | Take K8V4_G64 / INT8_SYM KV store (`97.3×`, orthogonal!) + BF16 KV pack/unpack (`25.1×`, 0-diff), **after fixing**: (1) eliminate `2,048 B` `vc_tmp[512]` stack array, (2) plumb `use_ref` to preserve `--ref-c`, (3) add `NaN` guard in `amax8`/`quant_v4`. |
| **#62** | `7c0707c8b09a` | 6 / `+1017/-14` | **CHERRY-PICK (2 orthogonal kernels only)** | **Cherry-pick ONLY** the 2 genuinely orthogonal kernels + `q4_engine.c` wiring: `q4_hvx_ple_conv4_silu_res_f32_v81` (`16.5×`), `q4_hvx_dot_f32_f32_v81` PLE wiring, and `q4_hvx_argmax_f32_v81` (`28.1×`, **with `±0.0f` tie-break fix**). **DROP** `q4_hvx_softmax_f32_v81` (collides with `#54` and slower) and `q4_hvx_qsa_gate_scale_sigmoid_f32_v81` (slower than `#54` and misses `qsa_attn_batch_worker`). |
| **#20** | `dd750b567dd7` | 4 / `+1374/-8` | **CLOSE-SUPERSEDED** | Superseded across all 4 core slots (`#46` GQA-8, `#54` idx4 + gate, `#52` BF16). Only unique kernel (`q4_hvx_dequant_f16_256_v81`) corrupts FP16 `±Inf`/`NaN`. *(Optional future micro-opt: port `#20`'s 2× dual-issue gate unroll with `vmemu` + `NaN`-safe clamp onto `#54`, and its 9-op `vdeal(-4)` reduction onto `#46`.)* |
| **#78** | `5c80fb2e20e7` | 4 / `+523` | **CLOSE-DUPLICATE** | 100% duplicated by `#52` (BF16) + `#54` (gate-sigmoid) and breaks `--ref-c` in `qsa_attn_worker`. *(Optional: if parameterized `n_mult64` BF16 pack/unpack is preferred over `#52`'s fixed 512/256 pair, swap those 2 routines cleanly when landing `#52`.)* |

---

## 2. Complete Duplicate, Symbol-Collision & Overlap Matrix

### 2.1 Functional Overlap Matrix Across All 6 PRs

| Functional Slot | PR `#20` (`dd750b56`) | PR `#46` (`1ed9a754`) | PR `#52` (`c5b334e6`) | PR `#54` (`4d882db7`) | PR `#62` (`7c0707c8`) | PR `#78` (`5c80fb2e`) | Winner |
|---|---|---|---|---|---|---|---|
| **1. GQA-8 Online Flash Step** (`qsa_gqa8_scan_slice`) | `q4_hvx_gqa8_step_f32_v81`<br>16c: `42,003→18,678` (`1,167.4/c`, `2.25×`)<br>`err=4.2e-6`; 7 args (1 stack); no `α==1` fast path | `q4_hvx_qsa_gqa8_online_step_f32_v81`<br>64c: `166,863→81,783` (`1,277.9/c`, `2.04×`)<br>`err=6.56e-7` (`6.4×` better); 6 reg args; `α==1` fast AXPY; `0 vextract` | — | — | — | — | **`#46`** |
| **2. QSA Gate-Sigmoid × Scale** (`(acc*inv_l)*σ(gate)`) | `q4_hvx_qsa_gate_scale_f32_v81`<br>`24,621→741` (**`33.2×`**), `err=1.9e-6`<br>**aligned `vmem` only**; misses 4th site; clamps `NaN→±40` | — | — | `q4_hvx_qsa_gated_out_f32_v81`<br>`24,573→1,488` (`16.5×`), `err=2.4e-7`<br>`vmemu`; **4/4 sites**; `--ref-c` intact; `NaN`-propagating | `q4_hvx_qsa_gate_scale_sigmoid_f32_v81`<br>`24,621→1,617` (`15.2×`), `err=1.2e-7`<br>`vmemu`; misses `batch_worker` (3/4 sites) | `q4_hvx_qsa_gate_sigmoid_scale_f32_v81`<br>`24,576→1,566` (`15.7×`), `rel=6.48e-7`<br>`vmemu`; 4/4 sites; **breaks `--ref-c`**; `-qNaN` clamp quirk | **`#54`** *(optional 2× unroll later from `#20`)* |
| **3. QSA 4-Head R=4 Indexer** (`q4_qsa_layer_forward`) | `q4_hvx_qsa_idx4_score_f32_v81`<br>1 blk: `609→240` (`2.54×` vs aligned dot)<br>**aligned `vmem` on `kb` → falls back to scalar C on `realloc()`!** Reloads `qi` every blk | — | — | `q4_hvx_qsa_idx_score_4h_f32_v81`<br>64 blk: `212,760→13,554` (**`211.8/blk`**, **`15.7×`**)<br>`vmemu` (0 fallback!); `qi[0..3]` resident in `v16..v31`; exact `isfinite(d) && d>0` | — | — | **`#54`** *(strict superset)* |
| **4. MoE 256E Router Softmax** (`dsp/moe_fused.c`) | — | — | — | **`q4_hvx_softmax_f32_v81`** *(COLLIDES!)*<br>`27,666→1,398` (**`19.8×`**), `err=1.9e-8`<br>Writes sanitized logits once; **missing `+Inf` guard** | **`q4_hvx_softmax_f32_v81`** *(COLLIDES!)*<br>`27,690→1,488` (`18.6×`), `err=1.9e-8`<br>Re-reads & re-sanitizes logits; **missing `+Inf` guard** | — | **`#54`** *(+ `+Inf` fix)* |
| **5. BF16 KV Pack** (`f32 → bf16` RNE+qNaN) | — | — | `q4_hvx_f32_to_bf16_512_v81`<br>Fixed 512, `vmemu`, 0-diff RNE+qNaN (combined `9,264→369`, `25.1×`) | — | — | `q4_hvx_f32_to_bf16_rne_v81`<br>Param `n_mult64`, `7,725→291` (`26.6×`), `vmemu`, 0-diff | **`#52`** *(or swap `#78`'s `n_mult64`)* |
| **6. BF16 KV Unpack** (`bf16 → f32`) | `q4_hvx_dequant_bf16_256_v81`<br>Fixed 256, `vmemu` src / **aligned `vmem` dst**, `201 pcyc`, 0-diff | — | `q4_hvx_bf16_to_f32_256_v81`<br>Fixed 256, `vmemu` both, 0-diff | — | — | `q4_hvx_bf16_to_f32_v81`<br>Param `n_mult64`, `3,111→204` (512 = `~102`/256, `15.3×`), `vmemu` both, 0-diff | **`#52`** *(or swap `#78`'s `n_mult64`)* |
| **7. FP16 KV Unpack** *(UNIQUE to `#20`)* | `q4_hvx_dequant_f16_256_v81`<br>`7,029→201` (`35.0×`), Sterbenz non-FTZ<br>**BUG: corrupts `±Inf`/`NaN`!** | — | — | — | — | — | **SKIP / defer w/ fix** |
| **8. K8V4_G64 / INT8_SYM KV Store** *(ORTHOGONAL)* | — | — | `q4_hvx_kv_amax8_f32_v81`<br>`q4_hvx_kv_quant_k8_512_v81`<br>`q4_hvx_kv_quant_v4_512_v81`<br>`367,956→3,783` (**`97.3×`**), 0-diff finite | — | — | — | **`#52`** *(after 3 fixes)* |
| **9. PLE Layer-1 Conv4+SiLU+Res + Dot** *(ORTHOGONAL)* | — | — | — | — | `q4_hvx_ple_conv4_silu_res_f32_v81`<br>`66,630→4,026` (**`16.5×`**), `rel=7.8e-7`<br>+ `q4_hvx_dot_f32_f32_v81` in `q4_ple_layer1_forward` | — | **`#62` cherry-pick** |
| **10. Vocab Argmax** *(ORTHOGONAL)* | — | — | — | — | `q4_hvx_argmax_f32_v81`<br>`36,945→1,317` (**`28.1×`**) in `q4_extract_topk_row`<br>**BUG: `±0.0f` tie-break (`vcmp.eq.w`)** | — | **`#62` cherry-pick w/ fix** |

### 2.2 Hard Symbol Collisions & Git Merge-Conflict Map

- **Hard Linker Symbol Collision:**
  - `q4_hvx_softmax_f32_v81` is exported (`.globl`) in **both** PR `#54` and PR `#62` inside `dsp/asm/hvx_elem_v81.S`, with identical C prototype in `dsp/q4_dsp_internal.h` and byte-for-byte identical call-site diff in `dsp/moe_fused.c` (lines 723–746). Only `#54`'s version should be merged (faster `1,398` vs `1,488 pcyc`, 3-pass write-once design, plus the `PolyStrata#675` `+Inf` fix).
- **Textual Merge Conflicts (all 6 PRs branch off `1ff9cfc8`):**
  - `dsp/asm/hvx_elem_v81.S`: All 6 PRs append at EOF → guaranteed merge conflict on every PR after the first (trivial to resolve by concatenating non-overlapping kernels in merge order).
  - `dsp/q4_dsp_internal.h`: All 6 PRs append `extern` prototypes at the same anchor.
  - `dsp/qsa_attn.c`:
    - `qsa_gqa8_scan_slice` (`#20` vs `#46`) — resolved by closing `#20`.
    - `qsa_kv_store` / `qsa_kv_load_head` (`#20` vs `#52` vs `#78`) — resolved by taking `#52` and closing `#20`, `#78`.
    - 4 gate-sigmoid sites (`#20` vs `#54` vs `#62` vs `#78`) — resolved by taking `#54` and dropping gate changes from `#20`, `#62`, `#78`.
    - 4-head indexer loop (`#20` vs `#54`) — resolved by taking `#54` and closing `#20`.
  - `dsp/moe_fused.c`: `#54` vs `#62` — resolved by taking `#54` and dropping `moe_fused.c` from `#62`.
  - `dsp/tests_sim/test_kernels_sim.c`: All 6 PRs insert new `[AB]` blocks right after line `1080` (`gdn_head(128x128)`).

---

## 3. Hexagon v81 ISA & ABI Verification Summary (All 6 PRs)

Automated static inspection over all added `.S` lines across all 6 PRs (`1,148 + 627 + 698 + 847 + 823 + 403 = 4,546` lines) plus manual line-by-line review of every loop body, branch, stack access, and constant load:

| Check | `#20` | `#46` | `#52` | `#54` | `#62` | `#78` | Notes |
|---|---|---|---|---|---|---|---|
| **`NG-ISA-01`** (banned IEEE `vadd/vsub/vmpy/vmax/vmin.sf`) | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `0` PASS | All FP math uses `.qf32` + explicit `.sf = .qf32`; max/clamp uses `vcmp.gt.sf + vmux`. |
| **`NG-ISA-02`** (`qf32` live across cond branch / PHI) | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `#46` `alpha==1` branch converts `.sf` before branching; no live `.qf32` across jumps. |
| **`NG-ISA-03`** (dual `vmem`, bundled `vextract`, `l2fetch+vmem`) | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `0` PASS | Every `vextract` is solo in its packet; ≤1 `vmem`/`vmemu` per packet. |
| **`NG-ISA-11`** (`vadd(Va.qf32, Vb.qf32)` zero-poison) | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `0` PASS | All `.qf32` accumulations add `.sf` operands (`vadd(Va.qf32, Vb.sf)` or `vadd(Va.sf, Vb.sf)`). |
| **`NG-ISA-11b`** (`vmpy.hf` FP16 FTZ) | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `#20` FP16 unpack uses integer Sterbenz `0x3F000000` (subnormal-exact, but see Inf/NaN bug). |
| **Zero-spill / 0 B ASM frame (`allocframe`/`call`/`r16..27`)** | `0`* PASS | `0` PASS | `0` PASS | `0` PASS | `0` PASS | `0` PASS | *`#20`'s single `memw(r29+#0)` is ABI read of 7th C parameter `l_sum_32`, not a spill. |
| **FastRPC C-caller stack safety** | `256 B` OK | `256 B` OK | **`2,048 B` FLAG** | `256 B` OK | `0 B` OK | `0 B` OK | `#52` allocates `float vc_tmp[512]` (`2 KiB`) on stack in `qsa_kv_store`! Must fix. |
| **`vmem` vs `vmemu` alignment safety** | **FAIL** (`idx4`, `gate`, `dq` dst) | PASS (`vmem` on aligned `q/k/v/acc/ml`*) | PASS (`vmemu`) | PASS (`vmemu`) | PASS (`vmemu`) | PASS (`vmemu`) | *`#46` guards dispatch with explicit 128B alignment check on all buffers. `#20` `idx4` falls back on `realloc()`. |
| **PIC / `.rodata` cleanliness** | PASS | PASS | PASS | PASS | PASS (`@PCREL`) | PASS | `#62` uses `add(pc, ##sym@PCREL)` for `.Lple_zero_128b` and `.Largmax_iota32`. |
| **`--ref-c` (`Q4_STEP_FLAG_REF_C_KERNELS`) preserved** | PASS* | PASS | **FAIL** | PASS | **PARTIAL** (`argmax`) | **FAIL** | `#52` & `#78` unconditionally invoke HVX on `--ref-c` path; `#62` `q4_extract_topk_row` lacks `use_ref`. |

---

## 4. QSA Architectural Invariants (`Qwen4-35B-A3B`) & Dec-12 Upstream Checks

Verified against base `1ff9cfc8:dsp/qsa_attn.c` and the three Dec-12 upstream invariants:

1. **QSA Topology & Geometry (`10` trunk layers `3,7,…,39` + MTP slot `40`):**
   - `Q4_QSA_HEADS_Q = 16`, `Q4_QSA_HEADS_KV = 2` (GQA-8: `kh = h >> 3`), `head_dim = 256`, `q_full` packs `[Q (256) | Gate (256)]` per head (`512` floats stride, gate at `+256`).
   - All 4 gate-sigmoid call sites in `dsp/qsa_attn.c`: (1) `qsa_attn_batch_worker` L530 (`!use_ref` prefill batch), (2) `qsa_attn_dispatch_fast` `nw_per_kh == 1` L570 (`!use_ref`), (3) `qsa_attn_dispatch_fast` merged L607 (`!use_ref`), (4) `qsa_attn_worker` L665 (both `use_ref` and `nw < 2`). Only `#54` covers all 4 sites while honoring `if (!j->use_ref)` at site 4.
2. **4-Head `R=4` Block Indexer + `ik_llama.cpp#3128` (`top_k(512)` on 4×-compressed blocks):**
   - Base `dsp/qsa_attn.c` L902–941 computes `width = min(budget + (n_kv & 3u), n_kv, 2052u)`, `n_bid = n_kv >> 2`, `tail = n_kv & 3u`, `k_cap = min(((width + 3u) >> 2) + 1u, 516u, n_blks)` (512 full 4-token blocks = 2048 tokens + 1 tail/dead block boosted by `+1e9f`).
   - Scoring formula: `sum_{ih=0..3} (isfinite(d) && d > 0.0f ? d : 0.0f)` where `d = dot(qi[ih], kb)` (**ReLU, NO `1/sqrt(128)`**).
   - **Verified in `#54`:** `q4_hvx_qsa_idx_score_4h_f32_v81` implements `q0 = vcmp.gt(v4.sf, 0.0f)` AND `q1 = vcmp.gt(0x7F800000, |d|)` (`isfinite(d) && d > 0.0f` — exact for both `NaN` and `+Inf`!), loops `n_bid` in 64-block chunks (`sc_chunk[64]` = `256 B` stack), separately scores `ix->ix_dead` + `1e9f` when `tail != 0u`, and feeds the exact same `qsa_heap_push_or_replace` (`k_cap <= 516`). **`ik_llama.cpp#3128` invariant: 100% PRESERVED.**
3. **Sorted Selected Rows for Greedy Determinism (`llama.cpp#33007`):**
   - Base `dsp/qsa_attn.c` L973–975 runs `qsort(sel_buf, out_n, sizeof(uint32_t), qsa_cmp_u32_asc)` after block expansion so attention scans selected KV rows strictly in ascending token-index order; `qsa_attn_dispatch_fast` splits `sel_ids[0..n_sel-1]` into contiguous deterministic ranges and merges chunks associatively in `sub = 0..nw_per_kh-1` order.
   - Neither `#46` nor `#54` alters `sel_buf` sorting or associative merge ordering. **`llama.cpp#33007` invariant: 100% PRESERVED.**
4. **256-Expert MoE Router Softmax `+Inf/NaN` Guard (`PolyStrata#675`):**
   - Base `dsp/moe_fused.c` L729 only guards `isnan(rl[e])`; **both `#54` (L590) and `#62` (L392) copy this flaw** (`q0 = vcmp.gt(|x|, 0x7F800000)` only catches `NaN`, NOT `+Inf` or `-Inf`).
   - If any expert logit is `+Inf` (`0x7F800000`), `rmax = +Inf`, then Pass 2 computes `+Inf - +Inf = NaN` (for that expert) and `finite - +Inf = -Inf` (for all others) → `vcmp.gt(z, -126.0f)` is FALSE for all 256 lanes → `psum = 0.0f` → **`probs[0..255] = 0.0f` (silent total MoE collapse)**.
   - **`PolyStrata#675` invariant: VIOLATED in base C, `#54`, and `#62` — MUST FIX before merging `#54`.** (See exact 2-instruction patch in §6.)
5. **K8V4_G64 / INT8_SYM / BF16 KV Layout Parity:**
   - Base `dsp/qsa_attn.c` stores K as per-group-of-64 symmetric INT8 (`scale = amax / 127.0f`, `q = clamp(lrintf(x / scale), -127, 127)`) and V as per-group-of-64 symmetric INT4 around `v_center` (`scale = amax / 7.0f`, `q = clamp(lrintf((v - v_center) / scale), -7, 7)`, packed as `(q_even & 0xF) | ((q_odd & 0xF) << 4)` with offset `+8`? No: let's verify exact encoding in `#52` — `#52` computes `q = clamp(round((v - vc) * inv_s), -7, 7)` and packs `(uint8_t)((q_lo & 0x0F) | ((q_hi & 0x0F) << 4))` matching base `dsp/qsa_attn.c` bit-for-bit on all finite inputs, `0-diff` verified in `test_kernels_sim.c`!).
   - Also verified: `#52`'s scale floor `sk > 0x00800000` (`> 2^-126`, i.e., `> FLT_MIN`) safely preserves all FP16 scales including all FP16 subnormals down to `2^-24` (`0x33800000`), only zeroing subnormal-f32 / zero scales (`0.0f` → `inv_s = 0.0f`), avoiding div-by-zero and NR overflow.

---

## 5. Detailed Per-PR Technical Audits

### PR `#46` — `1ed9a754f607` — **VERDICT: MERGE**
*Title:* `perf(dsp): C3 fused 8-head GQA online FlashAttention step (2.04x, 0 libm expf, 0 spills)`  
*Scope:* `dsp/asm/hvx_elem_v81.S` (`+627`), `dsp/q4_dsp_internal.h` (`+6`), `dsp/qsa_attn.c` (`+20`), `dsp/tests_sim/test_kernels_sim.c` (`+84`).

- **Strengths:**
  - Clean 6-argument register-only ABI (`q_8x256, k_256, v_256, scale, ml_buf[64], acc_8x256`) — zero stack argument reads (`#20` had 7 args reading `memw(r29+#0)`).
  - Loads `K[0..255]` once and `V[0..255]` once per KV cell (`8×` less KV cache bandwidth than 8 independent head scans).
  - Parallel 4-way `vror` tree reduction + `vshuff` packing into a single vector (`0 vextract`), vectorized 16-lane Cody-Waite/Chebyshev deg-5 `exp` (`0 libm expf()`), IEEE-exact `NaN`-skip & `-FLT_MAX` first-cell guard.
  - Dedicated `alpha == 1.0f` fast AXPY path (~99% of long-context cells skip the `acc *= alpha` multiply), keeping zero live `.qf32` across the conditional branch (`NG-ISA-02` / `--strict-qf32-phi` clean).
  - Simulator A/B (64 KV cells, 8 heads, `d=256`, incl. injected `NaN` at cell 17): `166,863 → 81,783 pcyc` (`1,277.9 pcyc/cell`, **`2.04×`**), **`out_err = 6.56e-7`**, `ml_err = 9.54e-7` (**`6.4×` more accurate than `#20`**).
  - FastRPC stack delta in `qsa_gqa8_scan_slice`: `float ml_buf[64] __attribute__((aligned(128)))` = **`256 B`** (safe).
  - `--ref-c` compliance: `qsa_gqa8_scan_slice` is only called from `qsa_attn_batch_worker` (`!use_ref`) and `qsa_attn_split_worker` (`!use_ref`) → **100% `--ref-c` safe**.
- **Minor Notes (non-blocking):**
  - If an attention score `s` is `+Inf`, `+Inf - +Inf = NaN` in `d_alpha`/`d_beta` (matches base scalar C and `#20`).
  - Apples-to-apples speed vs `#20`: `#46` is `1,277.9 pcyc/cell` vs `#20`'s `1,167.4 pcyc/cell` (+9.5%) because `#46` uses higher-precision deg-5 `exp` and `vror+vshuff` rather than `#20`'s 9-op `vdeal(-4)` pyramid. For zero-intelligence-loss Qwen4 serving, `#46`'s `6.4×` better accuracy and cleaner ABI decisively win; porting `#20`'s `vdeal(-4)` tree onto `#46` can be a safe future micro-optimization.

---

### PR `#54` — `4d882db73c40` — **VERDICT: MERGE-WITH-FIXES**
*Title:* `perf(dsp): zero-spill HVX QSA 4h indexer (15.7x), QSA sigmoid gate (16.5x), & MoE router softmax (19.8x)`  
*Scope:* `dsp/asm/hvx_elem_v81.S` (`+847`), `dsp/moe_fused.c` (`+35/-22` net), `dsp/q4_dsp_internal.h` (`+5`), `dsp/qsa_attn.c` (`+47/-8`), `dsp/tests_sim/test_kernels_sim.c` (`+120`).

- **Kernel 1 — `q4_hvx_qsa_idx_score_4h_f32_v81` (EXCELLENT — STRICT SUPERSET OF `#20`):**
  - Preloads all 4 query heads `qi[0..3][0..127]` into `v16..v31` (16 HVX regs) once per 64-block chunk → **zero `qi` memory reloads across blocks**.
  - Single `vmemu` read of each `kb[b][0..127]` (`4×` less `kb` bandwidth AND completely eliminates `#20`'s silent unaligned-`realloc()` scalar fallback!).
  - Vectorized 4-lane exact `isfinite(d) && d > 0.0f` ReLU (`q0 = vcmp.gt(d.sf, 0.0f)`, `q1 = vcmp.gt(0x7F800000, |d|)`, `q0 = and(q0, q1)`).
  - Preserves `ik_llama.cpp#3128` (`512` 4×-compressed blocks + `+1e9f` tail block `ix->ix_dead`) and `llama.cpp#33007` (`qsort(..., qsa_cmp_u32_asc)`).
  - Simulator A/B (64 blocks): `212,760 → 13,554 pcyc` (**`211.8 pcyc/blk`**, **`15.7×`** vs scalar; `2.88×` vs 4× aligned `hvx_dot_f32`). Stack delta: `float sc_chunk[64]` = `256 B` (safe).
- **Kernel 2 — `q4_hvx_qsa_gated_out_f32_v81` (WINNER OF 4-WAY GATE OVERLAP):**
  - Wires **all 4 call sites** in `dsp/qsa_attn.c` AND checks `if (!j->use_ref)` at `qsa_attn_worker` (100% `--ref-c` safe).
  - Uses `vmemu` (alignment-safe), parameterized `n_mult32`, Chebyshev deg-5 `exp2` + 3-step NR rcp (`24,573 → 1,488 pcyc` = **`16.5×`**, **`err = 2.4e-7`**).
  - Clamps `z = -gate * log2(e)` to `[-124.0f, +124.0f]` using `vcmp.gt.sf` + `vmux`: `2^±124` stays strictly normal (`2^-124 > 2^-126`), never overflows `FLT_MAX`, AND properly propagates `NaN` (unlike `#20` which clamped `NaN` to `±40.0f`).
- **Kernel 3 — `q4_hvx_softmax_f32_v81` (WINNER OVER `#62`, BUT REQUIRES `PolyStrata#675` FIX):**
  - Faster than `#62` (`27,666 → 1,398 pcyc` = **`19.8×`** vs `#62`'s `1,488 pcyc` / `18.6×`, `err = 1.9e-8`) because Pass 1 writes sanitized logits to `probs_out` once instead of re-reading and re-sanitizing `logits` in Pass 2.
  - **BLOCKING BUG (`PolyStrata#675`, L590 in `#54`'s ASM & `dsp/moe_fused.c` L735):** Pass 1 uses `q0 = vcmp.gt(v1.w, v15.w)` (`|x| > 0x7F800000`, `isnan` only). On `+Inf` (`0x7F800000`), `rmax = +Inf`, Pass 2 yields `+Inf - +Inf = NaN`, and **all 256 probabilities become `0.0f`**. Must patch before merge (see §6).

---

### PR `#52` — `c5b334e6fcd5` — **VERDICT: MERGE-WITH-FIXES**
*Title:* `perf(dsp): zero-spill bare-metal HVX QSA 1M-ctx KV store/load (K8V4 97.3x, BF16 25.1x, 0-diff)`  
*Scope:* `dsp/asm/hvx_elem_v81.S` (`+698`), `dsp/q4_dsp_internal.h` (`+6`), `dsp/qsa_attn.c` (`+45`), `dsp/tests_sim/test_kernels_sim.c` (`+113`).

- **Strengths (HIGH-VALUE ORTHOGONAL WORK):**
  - Only PR accelerating `K8V4_G64` and `INT8_SYM` KV cache quantization (`q4_hvx_kv_amax8_f32_v81`, `q4_hvx_kv_quant_k8_512_v81`, `q4_hvx_kv_quant_v4_512_v81`): `367,956 → 3,783 pcyc` (**`97.3×`**, 0-diff on finite scales, K int8, and V int4 nibbles — 0 scalar divides, 0 `lrintf`, pure HVX 3-step NR reciprocals + `vpacke`/`vpacko`/`vasl(#4)`/`vor`).
  - Also delivers bit-exact 0-diff BF16 RNE pack/unpack (`q4_hvx_f32_to_bf16_512_v81`, `q4_hvx_bf16_to_f32_256_v81`: `9,264 → 369 pcyc`, **`25.1×`**), all `vmemu`-safe.
  - Scale floor `sk > 0x00800000` (`> FLT_MIN`) properly preserves all FP16 scales including FP16 subnormals down to `2^-24` (`0x33800000`).
- **THREE BLOCKING FIXES REQUIRED BEFORE MERGE:**
  1. **FastRPC Stack Hazard (`dsp/qsa_attn.c`, `qsa_kv_store`):** Allocates `float vc_tmp[512] __attribute__((aligned(128)))` = **`2,048 B`** on the stack to store `v[i] - v_center[i]` before calling `q4_hvx_kv_amax8_f32_v81` and `q4_hvx_kv_quant_v4_512_v81`. On FastRPC DSP worker threads (tight stacks), a `2 KiB` per-call stack frame violates stack hygiene (`PR_AUDIT_STATIC_ALL40.md` flagged). **Fix:** Either pass `v_center` (nullable) directly into `amax8` & `quant_v4` to subtract on-the-fly in HVX registers (0 B stack, saves 1 full 2 KiB store+reload!), or reuse a preallocated `ctx` scratch buffer.
  2. **Breaks `--ref-c` (`Q4_STEP_FLAG_REF_C_KERNELS`):** `qsa_kv_store` and `qsa_kv_load_head` unconditionally execute HVX under `#ifdef __hexagon__`, AND `qsa_clamp_i32` is wrapped in `#ifndef __hexagon__`. Since `qsa_attn_worker` calls `qsa_kv_load_head` (and `q4_qsa_layer_forward` calls `qsa_kv_store`) even when `use_ref == 1`, `--ref-c` no longer runs the C reference path. **Fix:** Remove `#ifndef __hexagon__` around `qsa_clamp_i32` and pass `int use_ref` (or read from `ctx`) into `qsa_kv_store` and `qsa_kv_load_head`.
  3. **`NaN` Corruption in `amax8` and `quant_v4`:**
     - In `q4_hvx_kv_amax8_f32_v81`, max reduction uses signed integer `vmax.w` on `|x|`; a `NaN` (`0x7FC00000`) is greater than any finite float, so `NaN` wins as the group `amax` (whereas scalar C `if (ax > am)` skips `NaN`), poisoning the entire 64-element group scale! **Fix:** Mask `NaN`/`Inf` to `0.0f` before `vmax.w` (`q0 = vcmp.gt(0x7F800000, |x|)`, `v_abs = vmux(q0, v_abs, 0)`).
     - In `KV_V4_CLAMP_RNE_W2` (`q4_hvx_kv_quant_v4_512_v81`), a `NaN` input survives `vcmp.gt.sf` clamping, saturates via `vpacke`/`vpacko:sat` to `0x7F`, and `v5.h = vasl(v5.h, #4)` shifts bit 7 into bit 8, **corrupting the adjacent nibble byte** in the halfword! **Fix:** Zero `!isfinite` lanes before clamping, OR apply `v5 = vand(v5, splat(0x0F0F0F0F))` before `vasl.h #4` (1 op, guarantees zero cross-byte bleed even on garbage inputs!).

---

### PR `#62` — `7c0707c8b09a` — **VERDICT: CHERRY-PICK (2 orthogonal kernels only)**
*Title:* `perf(dsp): zero-spill HVX QSA gate-sigmoid (15.2x), MoE softmax (18.6x), PLE conv4+SiLU (16.5x), & argmax (28.1x)`  
*Scope:* `dsp/asm/hvx_elem_v81.S` (`+823`), `dsp/moe_fused.c` (`+35/-22` net), `dsp/q4_dsp_internal.h` (`+7`), `dsp/q4_engine.c` (`+24`), `dsp/qsa_attn.c` (`+13`), `dsp/tests_sim/test_kernels_sim.c` (`+129`).

- **What to DROP (duplicates `#54` & inferior):**
  - **DROP `q4_hvx_softmax_f32_v81` + `dsp/moe_fused.c`:** Exact symbol collision with `#54`, slower (`1,488` vs `1,398 pcyc`), and has the same missing `+Inf` bug.
  - **DROP `q4_hvx_qsa_gate_scale_sigmoid_f32_v81` + `dsp/qsa_attn.c`:** Slower than `#54` (`1,617` vs `1,488 pcyc`) and misses `qsa_attn_batch_worker` (only 3/4 sites wired).
- **What to CHERRY-PICK (genuinely orthogonal gems in `dsp/q4_engine.c`):**
  1. **`q4_hvx_ple_conv4_silu_res_f32_v81` + `q4_hvx_dot_f32_f32_v81` in `q4_ple_layer1_forward`:**
     - Uses `4× vdeal(-4)` + PIC-clean `@PCREL` zero vector for NULL-safe stride-0 tap loading (`taps[0..3]`), dual loop macro for optional `conv_last` save (`66,630 → 4,026 pcyc` = **`16.5×`**, `rel = 7.8e-7`), properly guarded by `if (!use_ref && kw)`. Clean, zero bugs!
  2. **`q4_hvx_argmax_f32_v81` in `q4_extract_topk_row` (`36,945 → 1,317 pcyc`, **`28.1×`**):**
     - PIC-clean `@PCREL` `.Largmax_iota32`, `vmemu`, `NaN`-safe main loop (`vcmp.gt.sf`).
     - **REQUIRED FIX before cherry-picking (B6, L798):** In the 32→1 tree reduction, `q1 = vcmp.eq(v4.w, v0.w)` checks **bitwise** equality instead of IEEE FP equality. If lane `a` holds `+0.0f` (`0x00000000`) and a higher lane `b > a` holds `-0.0f` (`0x80000000`) as the maximum, `vcmp.eq.w` returns FALSE (not equal!) and `vcmp.gt.sf` returns FALSE, so depending on rotation order `lane 0` can return index `b` instead of lowest index `a`!
     - **Legal HVX v81 Fix (0 `NG-ISA-01`):** Since all lanes in `v0` after `.Largmax_loop` are guaranteed non-`NaN` (initialized to `-FLT_MAX`, updated only when `vcmp.gt.sf` is TRUE), replace `q1 = vcmp.eq(v4.w, v0.w)` with:
       ```asm
       q3 = vcmp.gt(v0.sf, v4.sf)     /* val > val_r */
       q1 = or(q0, q3)                /* val_r != val */
       q1 = not(q1)                   /* IEEE val_r == val (treats +0.0f == -0.0f!) */
       ```
     - Also optionally pass `int use_ref` into `q4_extract_topk_row` so `--ref-c` bypasses HVX argmax cleanly (and verify `best_v = row[best_id]` vs `-FLT_MAX` if `row` is all `-Inf` with a non-32-aligned vocab tail; note Qwen4-35B-A3B `vocab = 248320 = 7760 × 32` has 0 tail).

---

### PR `#20` — `dd750b567dd7` — **VERDICT: CLOSE-SUPERSEDED**
*Title:* `perf(dsp): B1 bare-metal HVX GQA-8 fused Flash step, QSA gate, FP16/BF16 KV & idx4`  
*Scope:* `dsp/asm/hvx_elem_v81.S` (`+1148`), `dsp/q4_dsp_internal.h` (`+8`), `dsp/qsa_attn.c` (`+66/-8`), `dsp/tests_sim/test_kernels_sim.c` (`+160`).

- **Why Close:**
  1. **`q4_hvx_gqa8_step_f32_v81`:** Superseded by `#46` (`6.4×` more accurate, 6 reg args vs 7 args reading stack `memw(r29+#0)`, `alpha == 1.0f` fast AXPY path).
  2. **`q4_hvx_qsa_idx4_score_f32_v81`:** Strictly superseded by `#54` — `#20` uses aligned-only `vmem` on `kb` and silently falls back to scalar C whenever `realloc(ix->ix_pooled)` is unaligned (`3,324 pcyc/blk`), reloads `qi` every block, and even when aligned is slower (`240` vs `211.8 pcyc/blk`).
  3. **`q4_hvx_qsa_gate_scale_f32_v81`:** Fastest gate schedule (`741 pcyc`, `33.2×`, 2× unrolled dual-issue), **but** uses aligned-only `vmem`, misses 4th site (`qsa_attn_worker`), lower precision (`1.9e-6` vs `#54`'s `2.4e-7`), and `vmin.w(|g|, 40.0f)` silently turns `NaN` into `±40.0f` (`1.0f`/`0.0f`).
  4. **`q4_hvx_dequant_bf16_256_v81`:** Superseded by `#52` (`vmemu` on both src and dst; `#20` uses aligned `vmem` on dst).
  5. **`q4_hvx_dequant_f16_256_v81` (only unique kernel — CRITICAL BUG B2):** Lines 906–932 handle all `2,046` FP16 subnormals bit-exactly via Sterbenz `0x3F000000`, **but omit the `exp5 == 0x1F` branch** from `q4_f16_to_f32_bits`: `0x7C00 (+Inf)` outputs `(0x7C00 + 0x1C000) << 13 = 0x47800000 (+65536.0f)`, `0xFC00 (-Inf)` outputs `-65536.0f`, and FP16 `NaN` becomes finite `[65536..131008]`! The unit test in `#20` only tested `0..15`, `0x8000..0x800F`, and finite values, so it missed this completely.
- **Reusable Micro-Optimization Ideas (optional future PRs, NOT from merging `#20`):**
  - Port `#20`'s 2× dual-issue unrolling onto `#54`'s `q4_hvx_qsa_gated_out_f32_v81` (keeping `vmemu`, `vcmp.gt.sf` NaN-safe clamp, and deg-5 minimax) to cut gate latency `1,488 → ~760 pcyc`.
  - Port `#20`'s 9-op `vdeal(-4)` 8-head reduction tree onto `#46` to trim `~110 pcyc/cell`.
  - If FP16 KV mode is ever promoted to hot path, extract `q4_hvx_dequant_f16_256_v81` ONLY with `vmemu` dst + 2-op `exp5 == 0x1F` (`vcmp.gt(em, 0x7BFF)` + `vor(u, 0x7F800000)`).

---

### PR `#78` — `5c80fb2e20e7` — **VERDICT: CLOSE-DUPLICATE**
*Title:* `perf(dsp): HVX QSA BF16 KV pack/unpack (26.6x/15.3x, 0-diff) & fused gate-sigmoid (15.7x)`  
*Scope:* `dsp/asm/hvx_elem_v81.S` (`+403`), `dsp/q4_dsp_internal.h` (`+4`), `dsp/qsa_attn.c` (`+28`), `dsp/tests_sim/test_kernels_sim.c` (`+88`).

- **Why Close:**
  - Every kernel is functionally duplicated by `#52` (BF16 pack/unpack) or `#54` (QSA gate-sigmoid), while lacking `#52`'s `97.3×` K8V4/INT8_SYM KV store and `#54`'s `15.7×` 4-head indexer & `19.8×` router softmax.
  - **Breaks `--ref-c` (`Q4_STEP_FLAG_REF_C_KERNELS`):** Wraps `qsa_sigmoid` in `#ifndef __hexagon__` and invokes `q4_hvx_qsa_gate_sigmoid_scale_f32_v81` unconditionally inside `qsa_attn_worker` without `if (!j->use_ref)`.
  - **Minor negative-qNaN quirk:** `q1 = vcmp.gt(v19.uw, v4.uw)` (`0xC2FC0000 > z.uw`) treats negative qNaN (`0xFFC00000`) as `< -126.0f`, silently turning `sigmoid(-qNaN)` into `0.0f`/`1.0f` instead of `NaN`.
  - *(Note: `#78`'s `q4_hvx_f32_to_bf16_rne_v81` (`291 pcyc`, `26.55×`, 0-diff) and `q4_hvx_bf16_to_f32_v81` (`204 pcyc`/512, `15.25×`, 0-diff) take a parameterized `n_mult64` argument vs `#52`'s fixed 512/256; optionally reuse those two routines if a general `n_mult64` BF16 helper is wanted for non-QSA paths.)*

---

## 6. Clean Deduplicated Merge Plan (Exact Execution Sequence)

Execute in this exact order on a clean branch from `1ff9cfc8` to achieve **zero symbol collisions, zero duplicate kernels, 100% `--ref-c` preservation, and zero intelligence loss**:

### Step 1: Close Superseded / Duplicate PRs Immediately
- Close **PR `#20`** (superseded by `#46` + `#54` + `#52`; FP16 unpack has `±Inf/NaN` bug).
- Close **PR `#78`** (100% duplicated by `#52` + `#54`; breaks `--ref-c`).

### Step 2: Merge PR `#46` As-Is (GQA-8 Online Flash Step)
- Lands `q4_hvx_qsa_gqa8_online_step_f32_v81` in `dsp/asm/hvx_elem_v81.S`, `dsp/q4_dsp_internal.h`, `dsp/qsa_attn.c` (`qsa_gqa8_scan_slice`), and `dsp/tests_sim/test_kernels_sim.c`.
- **Expected conflicts:** None (first merge off `1ff9cfc8`).

### Step 3: Merge PR `#54` with `PolyStrata#675` `+Inf` Patch (Indexer + Gate-Sigmoid + MoE Softmax)
- Rebase onto Step 2 (resolve trivial EOF conflicts in `hvx_elem_v81.S`, `q4_dsp_internal.h`, `test_kernels_sim.c`; `qsa_attn.c` hunks are disjoint from `#46`).
- **Mandatory Pre-Merge Patch (`PolyStrata#675` `+Inf` guard in `q4_hvx_softmax_f32_v81` AND scalar fallback in `dsp/moe_fused.c`):**
  - Choose one consistent policy across BOTH HVX ASM and C scalar fallback:
    - **Option A (0-cycle-cost exact `!isfinite -> -FLT_MAX` guard — matches B4 indexer policy):**
      In `#54` `dsp/asm/hvx_elem_v81.S` L590–593, flip the Pass 1 compare:
      ```asm
      q0 = vcmp.gt(v15.w, v1.w)          /* isfinite(x): |x| < 0x7F800000 (handles NaN, +Inf, -Inf) */
      v0 = vmux(q0, v0, v16)             /* !isfinite(x) -> -FLT_MAX */
      ```
      And in `dsp/moe_fused.c` scalar fallback: `float v = isfinite(rl[e]) ? rl[e] : -FLT_MAX;`.
    - **Option B (exact mathematical softmax limit `+Inf -> +FLT_MAX`, `NaN/-Inf -> -FLT_MAX`):**
      Sanitize `!isfinite(x)` as above, plus `q2 = vcmp.eq(v0_raw.w, v15.w)` → `v0 = vmux(q2, v_fltmax, v0)` (`v_fltmax = splat(0x7F7FFFFF)`), matching `if (!isfinite(x)) x = (x > 0.0f && !isnan(x)) ? FLT_MAX : -FLT_MAX;` in C.
  - Add an explicit `+Inf` + `-Inf` + `NaN` test case in `test_kernels_sim.c` asserting `sum(probs) ≈ 1.0f` and `0` NaNs!

### Step 4: Merge PR `#52` with 3 Surgical Fixes (K8V4_G64 / INT8_SYM / BF16 KV Store & Load)
- Rebase onto Step 3 (resolve trivial EOF conflicts; `qsa_kv_store` / `qsa_kv_load_head` in `dsp/qsa_attn.c` are disjoint from `#46` and `#54`).
- **Mandatory Pre-Merge Patches:**
  1. **Eliminate `2,048 B` `vc_tmp[512]` stack array in `qsa_kv_store`:** Pass `const float *v_center` (may be `NULL`) directly into `q4_hvx_kv_amax8_f32_v81` and `q4_hvx_kv_quant_v4_512_v81` (subtract `v_center` in registers during load, saving `2,048 B` stack AND `4 KiB` write+read traffic), OR reuse a `ctx` scratch buffer.
  2. **Preserve `--ref-c`:** Keep `qsa_clamp_i32` visible under `__hexagon__` and pass `int use_ref` into `qsa_kv_store` / `qsa_kv_load_head` so `Q4_STEP_FLAG_REF_C_KERNELS` executes the pure C reference path.
  3. **Harden `NaN` handling in `amax8` & `quant_v4`:** Mask `!isfinite` (`vcmp.gt(0x7F800000, |x|)`) to `0.0f` before `vmax.w` in `q4_hvx_kv_amax8_f32_v81`, and apply `v5 = vand(v5, splat(0x0F0F0F0F))` before `vasl(v5.h, #4)` in `q4_hvx_kv_quant_v4_512_v81` so `NaN` can never bleed across nibble bytes. Add a `NaN` regression vector to `test_kernels_sim.c`.

### Step 5: Cherry-Pick ONLY the 2 Orthogonal Kernels from PR `#62` (PLE Conv4 + Vocab Argmax)
- Extract ONLY:
  - `q4_hvx_ple_conv4_silu_res_f32_v81` (`.Lple_zero_128b` + macro + function)
  - `q4_hvx_argmax_f32_v81` (`.Largmax_iota32` + function) **WITH the `±0.0f` IEEE equality fix** (`q3 = vcmp.gt(v0.sf, v4.sf); q1 = not(or(q0, q3))` replacing `q1 = vcmp.eq(v4.w, v0.w)` at L798)
  - `dsp/q4_engine.c` hunks (`q4_ple_layer1_forward` dot + conv4, and `q4_extract_topk_row` argmax with `use_ref` plumbed)
  - Corresponding 2 `[AB]` unit tests in `test_kernels_sim.c` (plus a `{-0.0f, +0.0f}` cross-lane tie-break test!).
- **Explicitly EXCLUDE** `#62`'s `q4_hvx_softmax_f32_v81`, `q4_hvx_qsa_gate_scale_sigmoid_f32_v81`, `dsp/moe_fused.c`, and `dsp/qsa_attn.c` hunks.

### Step 6: Post-Merge Gate Checklist
1. `python tests/check_asm.py --strict-qf32-phi` on unified `dsp/asm/hvx_elem_v81.S` → `0` violations.
2. `hexagon-sim --mv81` full `test_kernels_sim` → `0` fails (including new `+Inf` softmax, `NaN` K8V4, and `±0.0f` argmax regression cases).
3. `--ref-c` parity check on `Qwen4-35B-A3B` (verify `qsa_kv_store`, `qsa_kv_load_head`, `qsa_attn_worker`, `q4_moe_layer_forward`, `q4_ple_layer1_forward`, `q4_extract_topk_row` all honor `Q4_STEP_FLAG_REF_C_KERNELS`).
4. Verify combined FastRPC worker stack peak stays well under DSP thread stack limit (zero `>= 1 KiB` new local arrays).
