# PR Review — Cluster A (FITQ v4) & Cluster C (HMX): PRs `#4`, `#10`, `#16`, `#18`, `#26`, `#28`, `#30`

> **Reviewer:** `dsp-kernels` | **Date:** 2026-12-13 | **Base Commit:** `1ff9cfc8` (`<github-mirror>`, strictly read-only; `0` ADB calls)
> **Scope:** 7 PRs — **Cluster A (FITQ v4):** `#4`, `#16`, `#18`, `#26`; **Cluster C (HMX):** `#10`, `#28`, `#30`.
> **Verification Method:** Full line-by-line diff audit + read-only Hexagon Tools `21.0.04` (`-mv81 -mhvx -mhvx-length=128B -mhmx -O2 -G0 -fPIC`) compile of every modified `.S`/`.c` file + `hexagon-llvm-objdump` exact `allocframe` / inner-spill / `NG-ISA-01` scan + `origin/pr/2`'s `tests/check_asm.py --strict-qf32-phi` audit + targeted `hexagon-sim --mv81` numerical stress test (`PR #10`) + exact pairwise & cross-cluster hunk conflict matrix.
> **Local `arm17` Parity Check:** All Cluster A/C files (`q4_fitq_v81.h`, `q4_fitq_ops.c`, `moe_fused.c`, `hvx_fitq_v81.S`, `hmx_gemm_v81.S`, `dma_engine.c`, `q4_dsp_main.c`, `q4_engine.c`, `q4_matmul.c`) in `dsp\` are **100% byte-identical** to `1ff9cfc8` (`1ff9cfc8` already includes our `arm17` `q4_fitq_scratch_t` + `fitq_copy_section_safe` FastRPC stack fix!). Only 3 unrelated KV-store files (`hvx_elem_v81.S`, `q4_dsp_internal.h`, `qsa_attn.c`) differ locally vs `1ff9cfc8` (missing `1ff9cfc8`'s `q4_hvx_absmax/quant_{k8,v4}_g64_512_v81` lines).
> **Static Compliance Baseline (`PR_AUDIT_STATIC_ALL40.md`):** 7/7 DCO `Signed-off-by:` PASS, `0` PII/paths/secrets/disallowed licenses, `0` `dsp/q4_dsp.idl` edits, `0` `dsp/build_dsp.sh` or linker-flag edits (`-Bsymbolic` was **NOT** added in `#26` despite Issue `#25`'s title).

---

## 1. Executive Verdict Table

| PR | Issue | Cluster | Primary Scope | Verdict | FastRPC Stack Risk | `--strict-qf32-phi` / Spills | Exact Disposition & Required Fixups |
|---:|---:|---|---|---|---|---|---|
| **#18** | #17 | **A** (FITQ) | `FITQ t2 k1/k2/k4` 100% MPY VLIW ceiling (`10/12/16` pkts/row) | **APPROVE-MERGE** | **NONE** (`0/48/48 B` ASM) | **PASS** / `0` spills | **Merge 1st (Wave 1A).** 1-file surgical `.S` diff (`hvx_fitq_v81.S`), `0` conflicts with all other PRs, `1.18–1.23×` on the hottest `Qwen4-35B-A3B` V4 FITQ decode/verify path (`max_abs_i32 == 0`). |
| **#4** | #3 | **A** (FITQ) | `FITQ t4 k1` pipelined + lockstep `t4 k2/k4` (`16.99/8.07/5.01` pcyc/128w) | **APPROVE-MERGE** | **NONE** (`16/32/48 B` ASM; `fitq_run_slice` `520 B`) | **PASS** / `0` spills | **Merge 2nd (Wave 1A).** Cleanly orthogonal to `#18`, accelerates every `t4` (`4.0 bpw`) FITQ dense/shared/down tensor (`1.87×` k1, `6.36×` k4), `max_abs_i32 == 0`. |
| **#16** | #15 | **A** (FITQ) | `vdeal` FWHT-64/128/512, `quant_i8_sum`, fused `SwiGLU+FWHT512+quant` | **APPROVE-WITH-FIXES** | **LOW -> 0 B w/ fix** (C fallback keeps `2,816 B` frame in `fwht512_presign`!) | **PASS** (all 6 new `.S` fns) / `0` spills | **Merge 3rd (Wave 1A, after Cluster D `#2`).** Rebase `moe_fused.c` onto `#2` (`q4_hvx_silu_mul_f32_v81`); guard `insign_off + 128u <= d_cap` (or use `fitq_copy_section_safe`) in `moe_fused.c:377`; mark C-HVX fallbacks in `q4_fitq_ops.c` `__attribute__((noinline))` to reclaim `2,816 B` stack; optionally localize cross-function jumps (`.Lc2_nz`, `.Lf128p_nosgn`). |
| **#26** | #25 | **A** (FITQ) | `fitq_epilogue_512_asm` (`0 B`!), `hc_write4`, + `q4_dma_ring_*` | **APPROVE-WITH-FIXES (SPLIT / CHERRY-PICK)** | **MAJOR WIN** (`epilogue_512`: **`2,176 B -> 0 B`**!) | **PASS** (`epilogue_512` + `hc_write4`) / `0` spills | **Merge 4th (Wave 1A, split).** **KEEP** `q4_hvx_fitq_epilogue_512_asm_v81` + `q4_hvx_hc_write4_f32_v81` (add `d_elems < 32` entry guard; resolves trivial EOF hunk vs `#4` in `hvx_fitq_v81.S`). **DROP** `dsp/dma_engine.c` (`q4_dma_poll_desc_done` + `q4_dma_ring_*` — 100% dead code with 4 SM8850 silicon bugs!). |
| **#10** | #9 | **C** (HMX) | `fill_i8_bias_v81`, `quant_act_i8_row_v81`, 12-pkt `epilogue_rowpair` | **APPROVE-WITH-FIXES (CRITICAL PRECISION FIX)** | **NONE** (`0 B` ASM; `h32[32] = 128 B` C) | **`FAIL` on `epilogue_rowpair`** (`3` live `qf32` branches) / `0` spills | **Merge 5th (Wave 1B) ONLY AFTER fixing `q4_hmx_epilogue_rowpair_f32_v81`!** Live `hexagon-sim --mv81` proved `vmpy(v4.qf32, v8.qf32)` on unnormalized Sterbenz `vsub` destroys **21.5 bits of mantissa (`52.1%` max rel err, `18.0%` at `da=+1`)** AND fails `--strict-qf32-phi`. `fill_i8_bias_v81` (`33.5×`) & `quant_act_i8_row_v81` (`10.5×`) are rock-solid! |
| **#28** | #27 | **C** (HMX) | Async `q4-hmx-q` thread + duplicate `q4_hvx_quant_q8_g64_v81` | **REJECT** | Safe (`64 KiB` worker stack), **but harms live sessions** | `0` spills (`q8_g64` NR has subnormal NaN/Inf) | **REJECT & CLOSE.** Quantizer half is **superseded by Cluster D `#50` + `#2`** (exact 4-way symbol collision, misses `q8_g512_pack`). Async HMX queue has **0 callers**, spawns an idle 9th prio-100 thread on 8-thread cDSP, injects a pointless futex-wake/spin stall into **every** sync `q4_session_lock_hmx()`, ignores lock failure (`0x8000040d`), and lacks `qurt_hvx_lock` (`0x8000040d` if callback uses HVX/uDMA). |
| **#30** | #29 | **C** (HMX) | Deep-HMX FP16 FlashAttention (`32×256`) + HVX row-32 softmax | **REJECT (DEFER TO WAVE 2+)** | **CRITICAL CRASH (`allocframe(##0x5380)` = `21,376 B` + dyn-align!)** | **PASS** (all 7 `.S` fns) / `0` spills | **REJECT & CLOSE for Wave 1.** `q4_qsa_hmx_flash_attn_32x256_f16` blows past the 16 KiB FastRPC stack (`21.5 KiB` alone / `~31 KiB` call chain -> instant `0x8000040d`), is **100% dead code** (0 callers, wrong KV format for QSA), overflows FP16 `O` at `n_kv >= 1024`, and `q4_hvx_fa_diag_tile_32_hf_v81` performs un-fenced scalar `memh` writes into VTCM (`NG-HW-VTCM-SCALAR`). Pure `.S` kernels can be salvaged later in a proper Wave 2 prefill PR. |

---

## 2. Exact Overlap, Deduplication & Conflict Matrix

### 2.1 Intra-Cluster (Cluster A + C) File & Hunk Conflicts

| File | PRs Touching | Conflict Type & Exact Deduplication |
|---|---|---|
| `dsp/asm/hvx_fitq_v81.S` | `#4`, `#18`, `#26` | `#4` vs `#18`: **disjoint hunks** (clean 3-way merge: `#18` edits `t2` L21–653, `#4` edits `t4` L659–844). `#4` vs `#26`: **1 trivial EOF context conflict** at L844–845 (`#4` appends `t4 k2/k4`, `#26` appends `epilogue_512_asm`) — both concatenate cleanly. |
| `dsp/q4_fitq_ops.c` | `#4`, `#16`, `#26` | **All 3 disjoint hunks** (`#4`: `fitq_run_slice` L540; `#16`: FWHT/quant dispatch L282–360 & L715; `#26`: `epilogue_512` L226). Clean 3-way merge! |
| `dsp/q4_fitq_v81.h` | `#4`, `#16`, `#26` | **All 3 disjoint hunks** (`#4` L65, `#26` L82, `#16` L106). Clean 3-way merge! |
| `dsp/asm/hvx_elem_v81.S` | `#16`, `#26`, `#28`, `#30` | `#16` edits FWHT64 region (L236–492), disjoint from `#26/#28/#30` (all append at EOF L1781). Dropping `#28` & `#30` eliminates all intra-cluster EOF conflicts! |
| `dsp/asm/hmx_gemm_v81.S` | `#10`, `#30` | **1 EOF conflict** at L1094 (`#10` appends `fill_i8_bias` + `quant_act_i8_row`, `#30` appends 7 FA kernels). Dropping `#30` eliminates the conflict completely. |
| `dsp/q4_dsp_internal.h` | `#10`, `#26`, `#28`, `#30` | `#10` (L762) is disjoint; `#26/#28/#30` collide at L793 (`hvx_elem_v81.S` declarations). Dropping `#28/#30` leaves `#10` & `#26` 100% disjoint! |
| `dsp/q4_matmul.c` | `#10`, `#28` | Disjoint (`#10`: HMX bias/act-quant L2428 & L2641; `#28`: `q8_g64` L35–145). Dropping `#28` avoids all Cluster D collisions! |
| `dsp/moe_fused.c` | `#16`, `#28` | Disjoint (`#16`: L206 & L367; `#28`: L62). |
| `dsp/tests_sim/test_kernels_sim.c` | `#10`, `#16`, `#26`, `#28`, `#30` | `#10` is disjoint (L1486); `#16/#26/#28/#30` append at L1080 (trivial append resolution for `#16` + `#26`). |

### 2.2 Cross-Cluster Overlaps (Coordinated with Cluster D `PR_REVIEW_CLUSTER_D.md`)

1. **`#28` vs Cluster D (`#2`, `#6`, `#38`, `#50`, `#66`):** `#28` defines the 4th duplicate of `q4_hvx_quant_q8_g64_v81` and patches `q4_matmul.c` (10–12 overlapping hunks) and `moe_fused.c:65`. **Rejecting `#28`** resolves this entire cross-cluster collision cleanly in favor of Cluster D winner **`#50` + `#2`**.
2. **`#16` vs Cluster D `#2` (`dsp/moe_fused.c:372`):** `#2` deletes `q4_hvx_silu_mul_f32_inplace` and calls `q4_hvx_silu_mul_f32_v81`; `#16` wraps that fallback inside `if (!did_fused_fitq_dn)`. **Merge `#2` first**, then rebase `#16`'s `moe_fused.c` fallback to call `q4_hvx_silu_mul_f32_v81` (`0` NG-ISA-01 errata!).
3. **`#16` vs Cluster D `#38` (`dsp/q4_fitq_ops.c:363`):** Both replace the body of `q4_hvx_quant_vec_i8_sum` with bare-metal HVX ASM. Cluster D already marked `#38` `SUPERSEDED-BY-#50 (and Cluster A #16)` — `#16`'s `q4_hvx_quant_vec_i8_sum_asm_v81` uses exact hardware `sfrecipa` (immune to `#38`'s subnormal `-inf` bug!).
4. **`#26` vs Cluster D (`#32`, `#50`) in `dsp/asm/hvx_elem_v81.S` & `dsp/q4_dsp_internal.h`:** Pure EOF append collision — trivial rebase after Wave 0 (`#32`, `#2`, `#50`) lands.

---

## 3. Deep Technical Audit — Cluster A (FITQ v4)

### 3.1 PR `#18` (`A4-t2`: FITQ `t2` `k1`/`k2`/`k4` 100% MPY VLIW Ceiling) — **APPROVE-MERGE**
- **Files:** `dsp/asm/hvx_fitq_v81.S` ONLY (`+218/-153`).
- **ISA & VLIW Schedule Verification:**
  - **`q4_hvx_fitq_t2_tile32_k1_v81` (`10 pkts / 512w = 2.50 pkts / 128w`, `0 B` frame, `0` spills):** Reaches the mathematical 100% Hexagon v81 MPY ceiling (`8 vmpyieo/vmpyie` + `2 dual-vrmpy`). Pipelines previous row's final `q2` (`v13.w = vadd(v13.w, v8.w)` in P0 exploiting Hexagon VLIW parallel read-before-write on `v8`; saves finalized `prev_q2` into dead `v7` at P4 before P6 clobbers `v13`; folds `vrmpy(v7.ub, r6.b)` into `vprev` at P9; drains row 15 in 2-pkt loop epilogue). Verified safe across `n_ktiles == 0`, `n_ktiles == 1`, and `n_ktiles > 1`.
  - **`q4_hvx_fitq_t2_tile32_k2_v81` (`12 pkts / 1024-MAC`, `48 B` frame, `0` spills):** Preloads all 8 activation words (`r4..r7`, `r20..r23`) once per k-tile (`0` inner-loop `memw`!), ping-pongs accumulators `(v16,v17) <-> (v18,v19)` with separate read (`r2,r3`) and write (`r24,r25`) cursors hiding both stores in P0 & P2 with zero memory aliasing (`row r` loads `[r]` while storing `[r-1]`). All 5 callee-saved pairs (`r17:16..r25:24`) saved before `.Lt2_k2_zero` and restored at `.Lt2_k2_done` (safe when `n_ktiles == 0`).
  - **`q4_hvx_fitq_t2_tile32_k4_v81` (`16 pkts / 2048-MAC`, `48 B` frame, `0` spills):** Reaches 100% MPY ceiling (`8 vmpyieo/vmpyie` + `8 dual-vrmpy`), caches `a0..3[0]` in `r24..r27`, ping-pongs `(v16..v19) <-> (v20..v23)`, hides all 4 stores in P0/P2/P6/P15 (P6 & P15 legally pair 1 `vmem` load + 1 `vmem` store), and rewinds write cursors `r20..r23` by `add(..., #-1920)` (`15 × 128 B`) in the k-tile epilogue (VLIW reads old `r20..r23` for `vmem(r20+#0) = v20` before decrement). Verified `r4..r7` reload timing in P8..P14 has zero RAW/WAR hazards.
- **Compiler / Static Gates:** Compiled cleanly with `-mv81`; `0` inner spills, `0` NG-ISA-01/11/11b, `--strict-qf32-phi` PASS, `0` `vgather`, `0` dual `vmpyi.h`.
- **Real-Data / Silicon Impact:** Directly accelerates **all 256 routed experts × 40 layers** in our `V4_fitq` model (`t2` SyAv weights = `~75–85%` of total decode compute). Offline sim: `k1` `9.34 -> 7.89` (`1.184×`), `k2` `5.75 -> 4.75` (`1.212×`), `k4` `3.83 -> 3.13 pcyc/128w-tok` (`1.225×`), `max_abs_i32 == 0`. Live silicon gain will track compute-bound `k=2/4` spec-verify closely and trim `k=1` compute overhead cleanly.

### 3.2 PR `#4` (`A4`: Software-Pipelined FITQ `t4` `k1` + Lockstep `t4` `k2`/`k4`) — **APPROVE-MERGE**
- **Files:** `dsp/asm/hvx_fitq_v81.S`, `dsp/q4_fitq_ops.c`, `dsp/q4_fitq_v81.h`, `dsp/tests_sim/test_fitq_sim.c`.
- **Algebraic & ISA Verification:**
  - Verified shift-free fine-bit injection identity vs canonical upstream `06529180b5` (`f = (fw >> (2*p)) & 0x03030303; q = c + (f << 2)`):
    - `p=0`: `(fw & 0x03030303) << 2` (`vand` + `vasl #2`) — exact.
    - `p=1`: `fw & 0x0C0C0C0C` (`vand` + `vadd`, 0 shift!) — exact.
    - `p=2`: `(fw >> 2) & 0x0C0C0C0C` (`vlsr #2` + `vand` + `vadd`) — exact.
    - `p=3`: `(fw >> 4) & 0x0C0C0C0C` (`vlsr #4` + `vand` + `vadd`) — exact.
  - **`q4_hvx_fitq_t4_tile32_k1_v81` (`16 B` frame, `0` spills):** Phase-major 2-stage pipeline across rows `r=0..15` exploiting dual `vmpyieo` per packet while keeping all 16 accumulators (`v16..v31`) register-resident across `n_ktiles`. Verified exact `coarse` (`16`) and `fine` (`16`) load counts for `ph < 2` (`1 + 15`) and `ph >= 2` (`2 + 14`) — **zero OOB reads past tile end**. The `4 KiB` k-tile stays 100% L1D-resident (1/8th of 32 KiB L1D) across the 4 phase passes (zero extra DDR traffic!).
  - **`q4_hvx_fitq_t4_tile32_k2_v81` (`32 B` frame, `0` spills) & `k4_v81` (`48 B` frame, `0` spills):** Row-major single-pass over coarse+fine (`21` and `26` pkts/row), ping-ponged accumulators hiding stores in free slots, callee-saved regs properly saved before `n_ktiles == 0` early-exit branch.
  - **Wiring (`dsp/q4_fitq_ops.c`):** Cleanly wires `step == 4` and `step == 2` into `fitq_run_slice` (`allocframe = 520 B`, unchanged from `arm17`). Preserves `arm17`'s `q4_fitq_scratch_t` (`q4_fitq_mat_forward_f32` = `328 B`, `q4_fitq_gate_up_forward_f32` = `288 B`).
- **Real-Data / Silicon Impact:** Accelerates every `t4` (`4.0 bpw`) tensor in `V4_fitq` mixed `t2+t4` models (`down_proj`, `shared_expert`, dense projections — confirmed by `res-quant-formats #321` as beating `EXL3` at `t4`). Offline sim: `k1` `31.85 -> 16.99` (`1.87×`), `k2` `8.07` (`3.95×`), `k4` `5.01 pcyc/128w-tok` (`6.36×`), `max_abs_i32 == 0`.

### 3.3 PR `#16` (`C2`/`C3`: `vdeal` FWHT-64/128/512, `quant_i8_sum` & Fused `SwiGLU+FWHT512+quant`) — **APPROVE-WITH-FIXES**
- **Files:** `dsp/asm/hvx_elem_v81.S`, `dsp/moe_fused.c`, `dsp/q4_fitq_ops.c`, `dsp/q4_fitq_v81.h`, `dsp/tests_sim/test_kernels_sim.c`.
- **Mathematical & ISA Verification:**
  - **6-bit cyclic `vdeal(v1, v0, #-4)` FWHT-64 identity:** Verified mathematically — 6 iterations of MSB butterfly `(v0+v1, v0-v1)` + `vdeal(v1, v0, #-4)` (right cyclic bit rotation `(b5..b0) -> (b0,b5..b1)`) butterfly all 6 bit positions `(b5, b0, b1, b2, b3, b4)` and return in **exact identity order `[0..63]`** with zero unscramble and zero LUT!
  - **Algebraic `1/sqrt(512)` cancellation:** Folding `1/sqrt(512)` into `scale_out = amax_raw * (1 / (127 * sqrt(512)))` (`0x39B671D7`, verified **0-ULP exact**!) eliminates 16× `vmpy` per block with zero precision loss. All 4 FP32 hex constants (`0x3DB504F3`, `0x3D3504F3`, `0x3C010204`, `0x39B671D7`) verified **0-ULP exact**.
  - **Exact `SFRECIPA_127` & `QUANT4_I8_SUM`:** Uses hardware `sffixupn/sffixupd + sfrecipa` (immune to subnormal `-inf` bugs in Cluster D `#38`/`#66` and `#28`), integer `[-127, 127]` clamp (eliminates `NG-ISA-01` `vcmp.gt`), contiguous `vpacke`, exact `vrmpy(..., 0x01010101)` `sum_a`.
  - **Fused `SILU_MUL_1` (`q4_hvx_swiglu_fwht512_quant_i8_sum_v81`):** Clamps `t = clamp(-x, -40, 40)` (so `2^n` stays in `[2^-58, 2^58]`, zero subnormal/overflow), degree-5 Horner `exp(f)`, 3-step factored NR (`e0^8 <= 1.7e-11`, 24-bit exact), clears `v16..v19` before conditional branch.
  - **Compiler / Static Gates:** **ALL 6 new `.S` functions** (`q4_hvx_fwht64_f32_v81`, `fwht128_presign/postsign_asm`, `fwht512_presign_asm`, `fwht512_quant_i8_sum`, `swiglu_fwht512_quant_i8_sum`) **PASS `--strict-qf32-phi`** with **`0 B` stack frame and `0` spills!** (`q4_hvx_quant_vec_i8_sum` drops from `768 B -> 40 B`; `moe_eval_expert` is `224 B`, no dyn-align).
  - **Scratch Aliasing Audit (`dsp/moe_fused.c:2168-2198`):** Passing `preq_xq = ws->xq` alongside `scratch = ws` into `q4_fitq_mat_forward_f32` is **aliasing-safe**: when `preq_xq != NULL`, `q4_fitq_mat_forward_f32` reads `ws->xq` read-only and only writes disjoint `ws->hdr0`, `ws->srow`, `ws->outsign0`, `ws->acc`.
- **3 Required Fixups Before Merge:**
  1. **VTCM/SMMU boundary safety in `dsp/moe_fused.c` (L2177–2178):** `if (hd->insign_off >= 128u && hd->insign_off + 64u <= d_cap) q4_fitq_copy_128b(ws->insign0, dn_base + hd->insign_off, 64u);` — remember `arm17`'s `q4_fitq_copy_128b` performs a full **128-byte HVX `vmem` read** when `n_bytes == 64`! If `insign_off + 64u == d_cap` at the end of an SMMU/VTCM page, this reads 64 B past `d_cap`. Change the guard to `hd->insign_off + 128u <= d_cap` (matching `arm17`'s `fitq_copy_section_safe`), falling back cleanly to `did_fused_fitq_dn = 0` otherwise.
  2. **Reclaim `2,816 B` FastRPC stack in `dsp/q4_fitq_ops.c`:** `objdump` shows `q4_hvx_fwht512_presign_f32_v81` STILL allocates **`allocframe = 2,816 B (0xb00) [DYN-ALIGN]`** (and `fwht128_{pre,post}sign` allocate `768 B`) in the prologue BEFORE branching to the `0 B` `.S` fast path because the unaligned C-HVX fallback arrays (`HVX_Vector v[16]`) remain in the same function body! Move those C-HVX fallbacks into `static __attribute__((noinline))` helpers so the hot path uses `0–16 B` stack.
  3. **Rebase onto Cluster D `#2` + minor ASM hygiene:** Rebase `dsp/moe_fused.c` fallback onto `#2`'s `q4_hvx_silu_mul_f32_v81` (removing the 8 remaining `NG-ISA-01` hits in `moe_fused.o`). Optionally localize the two cross-function jumps (`q4_hvx_fwht128_postsign_asm_v81 -> .Lf128p_nosgn` and `q4_hvx_fwht512_quant_i8_sum_v81 -> .Lc2_nz`) so each global `.S` symbol is self-contained for DWARF/profiling/LTO. *(Note: unrolled `.S` adds ~20 KiB `.text`, comfortably inside SM8850's 64 KiB L1I since routed experts call `swiglu_fwht512_quant` 8× back-to-back per layer.)*

### 3.4 PR `#26` (`C3`/`C5`: `fitq_epilogue_512_asm`, `hc_write4`, & Pointer-Recycling DMA Ring) — **APPROVE-WITH-FIXES (SPLIT)**
- **Confirmed Linker Hygiene:** PR `#26` did **NOT** modify `dsp/build_dsp.sh` (`-Bsymbolic` was NOT added — `0 DT_NEEDED` and FastRPC `dlsym` resolution are completely untouched).
- **PART 1 — KEEP & MERGE (`q4_hvx_fitq_epilogue_512_asm_v81` + `q4_hvx_hc_write4_f32_v81`):**
  - **`q4_hvx_fitq_epilogue_512_asm_v81` (`dsp/asm/hvx_fitq_v81.S`, `dsp/q4_fitq_ops.c`, `dsp/q4_fitq_v81.h`):**
    - Verified exact 4-stage in-place `16×32` `vshuff(-4/-8/-16/-32)` transpose across `v0..v15`, exact hardware `V6_vconv_sf_w` (`Vd.sf = Vu.w`), and exact non-FTZ Sterbenz FP16 `s_row` decode (`(0x3F000000 | em) - 0x3F000000 = mant * 2^-24` exact!).
    - **HUGE FastRPC stack win:** `objdump` confirms `q4_hvx_fitq_epilogue_512_v81` drops from **`2,176 B (0x880) [DYN-ALIGN]` -> `0 B` (pure tail-call, NO `allocframe` at all!)**, eliminating the last remaining `> 2 KiB` frame inside `q4_fitq_ops.c`'s hot forward call chain! `0` spills, `--strict-qf32-phi` PASS, `681 -> 606 pcyc` (`1.124×`).
  - **`q4_hvx_hc_write4_f32_v81` (`dsp/asm/hvx_elem_v81.S`, `dsp/q4_engine.c`, `dsp/q4_dsp_internal.h`, `test_kernels_sim.c`):**
    - Hot on **all 40 layers × 2 HC writebacks = 80 calls/token**; loads `block_out` once across all 4 residual streams (`2,415 -> 1,617 pcyc`, `1.49×`, bit-exact `0.0e+00`). `0 B` frame, `0` spills, `--strict-qf32-phi` PASS, verified zero load/store aliasing across pipelined stream cursors.
    - *Tiny fixup:* Add `p0 = cmp.gtu(r6, #31); if (!p0.new) jumpr:nt r31` at entry so a direct call with `d_elems == 0` cannot underflow `r13 = (d_elems >> 5) - 1`.
- **PART 2 — DROP (`dsp/dma_engine.c` & `dsp/q4_dsp_internal.h` lines 522–549: `q4_dma_poll_desc_done` + `q4_dma_ring_*`):**
  - **100% dead code:** Zero callers anywhere in `dsp/` and zero test coverage even in `test_kernels_sim.c`.
  - **4 real SM8850 silicon bugs (Hermes had no live SM8850 silicon!):**
    1. **Missing `dmsyncht()` on already-completed transfers (`dma_engine.c:499-503`):** `q4_dma_ring_pop` checks `if (!desc->dstate && ...)` **without invalidating L1D/L2 first**; when HW finishes before `pop()` (the common case for overlapped prefetch!), `desc->dstate` reads `1` and **`if (!desc->dstate)` SKIPS `qurt_user_dma_dmsyncht()` completely**, risking stale VTCM reads by HVX!
    2. **Infinite watchdog hang in `q4_dma_poll_desc_done` (`dma_engine.c:371-376`):** Tightly spins calling `qurt_mem_cache_clean(..., INVALIDATE)` and discarding `(void)Q6_R_dmpoll()` with **no DMA-idle (`dmpoll == 0`) or error-status exit** — any DMA fault or halted chain hangs the CDSP PD until the 10s watchdog kills it (`0x8000040d`).
    3. **Descriptor type & `dmlink` tail-recycling hazards:** Casts 32-byte VA40 `q4_udma_desc2d_v81_t` (`done`) via `q4_udma_desc0_t` (`dstate`), mixes `seed_dummy` / `memcpy`-fallback (`bytes > 16 MB`) with live `Q6_dmlink_AA(last_live, desc)` without guaranteeing `last_live` was not recycled/completed, and leaves `hw_active = 1` across drained chains whenever dummies remain in `in_flight`.
    4. **Unshared HW DMA engine contention:** Calls `Q6_dmstart_A`/`Q6_dmlink_AA` directly on the thread's single HW uDMA channel without coordinating with `q4_dma_ctx_t` (`q4_dma_copy_async_1d*`). *(Note: Dec-12 upstream `llama.cpp#34443` solves this via explicit prologue/steady-state/epilogue zero-nrows dummy descriptors rather than raw `dstate` spin + `dmlink` recycling.)*

---

## 4. Deep Technical Audit — Cluster C (HMX)

### 4.1 PR `#10` (`B2`: Branchless HVX W8A8 Bias, `u16` Act-Quant & Pipelined HMX Epilogue) — **APPROVE-WITH-FIXES (BLOCKING PRECISION BUG!)**
- **Files:** `dsp/asm/hmx_gemm_v81.S`, `dsp/q4_dsp_internal.h`, `dsp/q4_matmul.c`, `dsp/tests_sim/test_kernels_sim.c`.
- **Two Rock-Solid Kernels (KEEP):**
  1. **`q4_hmx_fill_i8_bias_v81` (`0 B` frame, `0` spills, `--strict-qf32-phi` PASS, `33.45×` sim speedup):** Branchless 32-lane `vcl0(l1_w << 7)` dynamic shift + exact non-FTZ Sterbenz FP16→FP32 (`NG-ISA-11b` safe). Mathematically verified: base `q4_matmul.c:2427` tests `mag >= (32766u << p)` whereas PR `#10` tests `mag >= (32768u << p)`; because `mag = l1_w << 7` is always a multiple of `128` and `(32768 - 32766) << p <= 64 < 128` for all `p <= 5` (and `max l1_w = 64 × 128 = 8192 -> p = 6` gives `1,048,576 >= 1,048,576` in both), both formulas are **100% bit-identical across the entire legal domain `l1_w ∈ [0..8192]`**. Stack usage in `dsp/q4_matmul.c` (`h32[32]`) is only `128 B`.
  2. **`q4_hmx_quant_act_i8_row_v81` (`0 B` frame, `0` spills, `--strict-qf32-phi` PASS, `10.52×` sim speedup):** Branchless `amax == 0` guard (`mux` denom to `1.0f`), exact IEEE-754 `sfrecipa` `32767.0f / amax`, `0-ULP` constant `0x3C000100` (`256/32767`), contiguous `vpack:sat`, clean `NULL`-row `32768u` padding path.
- **BLOCKING BUG #1 — CATASTROPHIC `52.1%` RELATIVE ERROR (`2.47` EFFECTIVE BITS!) IN `q4_hmx_epilogue_rowpair_f32_v81` (`hmx_gemm_v81.S:1042-1086`):**
  - **Root Cause:** PR `#10` computes:
    ```asm
    v4.qf32  = vsub(v4.sf, v29.sf)     /* (2^23 + u16) - (2^23 + 32768) => UNNORMALIZED qf32! */
    v8.qf32  = vmpy(v16.sf, v18.sf)
    v10.qf32 = vmpy(v4.qf32, v8.qf32)  /* V6_vmpy_qf32_qf32 DOES NOT NORMALIZE ITS INPUTS!! */
    ```
    When `da = u16 - 32768` is small (`±1..±100`), `v4.qf32` has `16..23` leading zeros in its 32-bit `qf32` mantissa (`da = +1` sits at `0x00000100` with `exp = 150`). `V6_vmpy_qf32_qf32` multiplies those unnormalized mantissas and right-shifts without pre-normalizing, **destroying up to 21.5 of the 24 mantissa bits!**
  - **Reproduced Live on `hexagon-sim --mv81` (against `origin/pr/10`'s compiled `hmx_gemm_v81.o`):**
    ```text
    c=0 d0=-1: got_a=-0.001953125 ref_a=-0.00169373211 rel=1.53e-01 | got_b=-0.00390625 ref_b=-0.00256777306 rel=5.21e-01
    c=1 d0=0:  got_a=-0.015625    ref_a=-0.0210022785  rel=2.56e-01
    PR10_QF32_STRESS: max_abs=2.642e-01 max_rel=5.213e-01 (worst_c=0)
    PR10_QF32_UNIT1 (da=+1): got=1 ref=1.21932631 rel=1.799e-01 (eff_bits=2.47)
    ```
  - **Why PR `#10`'s test missed it:** Its cosine test used huge random `int16` values (`|da| ~ 10,000`, hiding 9+ lost bits inside cosine similarity), and its `epi_edge` test compared `q4_hmx_epilogue_rowpair_f32_v81` against itself rather than an FP64 reference!
- **BLOCKING BUG #2 — `--strict-qf32-phi` FAILURE (`hmx_gemm_v81.S`):**
  - `check_asm_pr2.py --strict-qf32-phi` explicitly fails `q4_hmx_epilogue_rowpair_f32_v81`: **`3 cond-branch(es) with live qf32 reg (#34016)`** (`v24..v27` held in `.qf32` across `.Lepi_g64_loop` / `.Lepi_last_grp` / `if (!p0)`).
- **Exact Required Fix (15 lines in `q4_hmx_epilogue_rowpair_f32_v81`):**
  1. Replace the Sterbenz `vor(0x4B000000) + vsub.qf32` trick with **integer `vsub(v4.w, v32768.w)` + `v4.sf = v4.w` (`V6_vconv_sf_w`)** — 100% normalized 24-bit `.sf` with zero cancellation and fewer ops!
  2. Convert `v8, v9, v12, v13` to `.sf` (`v8.sf = v8.qf32`) and use `vmpy(v4.sf, v8.sf)` (full 24-bit IEEE exact!).
  3. Convert `v24..v27` to `.sf` before conditional branches (or accumulate `.sf` inside the loop) so `--strict-qf32-phi` passes cleanly (`0` failures), AND add a small-delta (`da ∈ {-1, 0, +1, +2}`) FP64 parity assertion (`max_rel < 1e-5`) to `test_kernels_sim.c`. Even with these fixes, the pipelined epilogue stays ~14–16 pkts/group (~1.8× faster than the 28-pkt baseline) and is 100% 24-bit exact!
- **Real-Data Hotness:** Runs on every INT8 Deep-HMX prefill tile (`M >= 8..32` dense & MoE prefill in `q4_matmul.c`). High value once fixed!

### 4.2 PR `#28` (`B1` Async HMX Queue + `C3` Q8_G64 Quantizer) — **REJECT**
- **Files:** `dsp/asm/hvx_elem_v81.S`, `dsp/q4_dsp_main.c`, `dsp/q4_dsp_internal.h`, `dsp/q4_engine.c`, `dsp/q4_matmul.c`, `dsp/moe_fused.c`, `dsp/tests_sim/test_kernels_sim.c`.
- **Why Both Halves Must Be Rejected:**
  1. **C3 Quantizer Half (`q4_hvx_quant_q8_g64_v81`, `q4_matmul.c`, `moe_fused.c`) — Strictly Superseded by Cluster D `#50` + `#2`:**
     - Exact 4-way symbol collision on `q4_hvx_quant_q8_g64_v81` (`#28/#38/#50/#66`).
     - Leaves `q4_hvx_quant_q8_g512_pack` un-vectorized in C (still doing `float tmp[32]` stack bounce + scalar `1.0f / d` division + `Q6_Q_vcmp_gt_VsfVsf`).
     - Unguarded 3-step NR in `q4_hvx_quant_q8_g64_v81` (`v10 = 0x7EEEEBB3 - a0`) produces `+Inf`/`NaN` on subnormals `0 < a0 < 1.175e-38` (where `vcmp.gt(a0, 0)` is TRUE, leaking `NaN` into `q_out`!). Cluster D `#50` handles both `Q8_G64` and `Q8_G512_PACK` with subnormal guard cleanly.
  2. **B1 Async HMX Queue Half (`q4_dsp_main.c`, `q4_engine.c`) — Unwired Dead Code + 5 Active SM8850 Silicon Hazards:**
     - **0 callers:** `q4_session_hmx_submit` and `q4_session_hmx_flush` are never called anywhere in `dsp/`.
     - **Immediate regression on live SM8850:** `q4_dsp_init_session` unconditionally spawns a 9th QuRT thread (`q4-hmx-q`, `64 KiB` stack, priority `100` — contending with the 8 HVX workers on SM8850's 8 hardware threads!). Worse, `q4_session_lock_hmx` unconditionally calls `q4_session_hmx_suspend(s)` on **every synchronous HMX lock** (`q4_dsp_main.c:435-437`), waking the sleeping `q4-hmx-q` thread via `qurt_futex_wake` and spinning in `q4_mat_q_flush_internal` even when `q4-hmx-q` has `hmx_locked == 0` and has never run a single job!
     - **Crash hazard #1 (`q4_dsp_main.c:512-513`):** `q4_mat_q_lock(q)` ignores non-zero return codes from `HAP_compute_res_hmx_lock()` / `qurt_hmx_lock()` and executes `d.fn(d.arg)` anyway → **instant `0x8000040d` PD crash**!
     - **Crash hazard #2 (`q4_dsp_main.c:487,513`):** `q4-hmx-q` explicitly calls `qurt_hvx_unlock()` and never holds `qurt_hvx_lock(QURT_HVX_MODE_128B)` — any HMX work callback touching HVX (e.g., croton pack/unpack, diag scatter, epilogue) or uDMA immediately triggers **`0x8000040d`**!
     - **Concurrency / Deadlock hazards:** `q4_mat_q_push_raw` is unsynchronized SPSC (non-atomic `idx_pop`, non-CAS `seqn`), and `q4_mat_q_stop` can deadlock in `q4_mat_q_flush_internal` if called while another thread holds sync HMX lock.
- **Recommendation:** **REJECT & CLOSE `#28`.** If async HMX overlap is pursued in Wave 2+ (wired to real W8A8/GDN prefill), build a lazy-started, lock-checked, HVX-safe queue and benchmark it A/B on live SM8850.

### 4.3 PR `#30` (`B3`: Deep-HMX FP16 FlashAttention `32×256` + HVX Softmax) — **REJECT (DEFER TO WAVE 2+)**
- **Files:** `dsp/asm/hmx_gemm_v81.S`, `dsp/asm/hvx_elem_v81.S`, `dsp/q4_dsp_internal.h`, `dsp/qsa_attn.c`, `dsp/tests_sim/test_kernels_sim.c`.
- **4 Blocking Silicon & Architectural Defects:**
  1. **GUARANTEED `0x8000040d` CDSP PD CRASH — `21.5 KiB` Stack Frame in `dsp/qsa_attn.c`:**
     - `objdump` of `origin/pr/30` `qsa_attn.o` proves:
       ```asm
       00003760 <q4_qsa_hmx_flash_attn_32x256_f16>:
           3764: immext(#0x5380)
           3768: allocframe(##0x5380)   /* 21,376 BYTES (20.88 KiB) ON STACK! */
           376c: r29 = and(r29,#-0x80)  /* + up to 128 B dynamic alignment = 21.5 KiB! */
       ```
     - Caused by stack-allocating `s_rm[1024]` (`2 KiB`), `p_rm[1024]` (`2 KiB`), and `o_rm[8192]` (`16 KiB`). Violates the hard `<= 16,384 B` 5-Pillar limit by `+5 KiB` alone, and stacks on top of `q4_qsa_layer_forward` (`7,808 B`) + `q4_engine_forward_trunk` (`1,664 B`) = **`~31.0 KiB`** on a `~16 KiB` FastRPC ring thread!
  2. **100% Dead Code & Unwired / Mismatched QSA Format:**
     - `q4_qsa_hmx_flash_attn_32x256_f16` has **zero callers** in `q4_qsa_layer_forward` (and never applies `1/sqrt(256)` scale internally — caller must pre-scale `Q` in FP16).
     - Qwen4-35B-A3B QSA stores KV in `INT8`/`K8V4`/`BF16` with GQA-8 (`16 Q / 2 KV`) and 4× compressed top-k=2048 indexer; decode has `K=1..8` queries (never `32`). Even inside the driver, FP16↔FP32 conversion runs **~10,240 scalar C bit-hack calls per 4-block tile** (`q4_f16_to_f32_bits` / `q4_f32_to_f16_bits`).
  3. **Real-Context FP16 Accumulator Overflow & Normalization Drift:**
     - `q4_hmx_fa_ov_update_32x256_hf_v81` writes unnormalized `O` back into **FP16 (`cvt.hf`)** after every 32-token KV block! At real prefill lengths (`n_kv = 1024..32768`), unnormalized `O ~ l * V` overflows FP16 max (`65,504 -> Inf/NaN`), suffers `n_kv / 32` sequential FP16 rounding passes, and diverges whenever `diag16[r]` (`dm = exp(m_old - m_new) < 2^-14`) flushes/underflows in FP16 while `l[r]` uses FP32 `dm`. (The sim test only used `n_kv = 128` with tiny `0.00004` scaled randoms, completely hiding overflow!)
  4. **`NG-HW-VTCM-SCALAR` & HVX/Scalar/HMX Coherence Hazard (`hmx_gemm_v81.S:177-187`):**
     - `q4_hvx_fa_diag_tile_32_hf_v81` zeros VTCM `d_cr` with HVX `vmem`, then immediately writes 32 scalar `memh` stores into the same VTCM lines, then feeds `d_cr` into HMX `activation.hf = mxmem(...)` — **with zero `syncht` fences** between HVX→scalar→HMX and violating our zero-scalar-VTCM rule (validated by upstream `llama.cpp#34257`).
- **Salvageable Assets for Future Wave 2+ QSA Prefill:** The 6 pure HVX/HMX `.S` routines (`q4_hmx_fa_qk_32x32_d256_hf_v81`, `q4_hmx_fa_ov_first/update`, `q4_hmx_pack_row_32x32_hf_v81`, `q4_hmx_unpack_out_32x32_hf_v81`, `q4_hmx_pack_kt_32x256_hf_v81`, `q4_hvx_fa_softmax_row32_f32_v81`) all have `0 B` stack, `0` spills, and **PASS `--strict-qf32-phi`** (verified `valid_cols == 0` safe via `vsetq2(0)`!). Keep `#30` **REJECTED / CLOSED** for Wave 1; revisit only when wiring real chunked QSA prefill (`batch >= 32`) with VTCM/heap buffers (`0` stack arrays), HVX-only diag scatter + `syncht`, vectorized FP16↔FP32, and FP32/normalized `O` accumulation.

---

## 5. Recommended Exact Merge Order (Harmonized with Cluster D Wave 0)

All merges assume base `1ff9cfc8` (which already contains our local `arm17_fitq_v81.so` FastRPC stack fix).

1. **Prerequisite — Cluster D Foundational Wave 0** (`PR_REVIEW_CLUSTER_D.md`):
   - `0a.` Cherry-pick `#6` `dsp/build_dsp.sh` (full-`.so` NG-ISA-01 gate) → `0b.` `#32` (norms + `--strict-qf32-phi` cleanup) → `0c.` `#2` (sigmoid/SiLU, drops `q4_hvx_silu_mul_f32_inplace`, drop `ROADMAP.md` hunk) → `0d.` `#50` (winning `Q8_G64` + `Q8_G512_PACK`, supersedes `#28`/`#38`/`#66`).
2. **Cluster A (FITQ v4 Rocket — Wave 1A, Highest Live Decode Priority for `V4_fitq`):**
   - **Step 1 — Merge `#18` as-is (`APPROVE-MERGE`):** `FITQ t2 k1/k2/k4` 100% MPY VLIW ceiling (`0` conflicts, `0` fixups).
   - **Step 2 — Merge `#4` as-is (`APPROVE-MERGE`):** `FITQ t4 k1/k2/k4` (`0` conflicts with `#18`, `0` fixups).
   - **Step 3 — Merge `#16` with 3 fixups (`APPROVE-WITH-FIXES`):** Rebase `moe_fused.c` onto `#2`; change `insign_off + 64u` -> `+ 128u <= d_cap`; mark `q4_fitq_ops.c` C-HVX FWHT fallbacks `__attribute__((noinline))` (saves `2,816 B` stack!); optionally localize cross-function labels.
   - **Step 4 — Merge `#26` split (`APPROVE-WITH-FIXES`):** Cherry-pick ONLY `q4_hvx_fitq_epilogue_512_asm_v81` (saves **`2,176 B` stack -> `0 B`**!) + `q4_hvx_hc_write4_f32_v81` (with `d_elems < 32` guard) + test hunk; resolve trivial EOF appends vs `#4` & Wave 0; **DROP `dsp/dma_engine.c` (`q4_dma_ring_*` + `q4_dma_poll_desc_done`)**.
3. **Cluster C (HMX W8A8 Prefill — Wave 1B):**
   - **Step 5 — Merge `#10` ONLY AFTER fixing `q4_hmx_epilogue_rowpair_f32_v81` (`APPROVE-WITH-FIXES`):** Keep `q4_hmx_fill_i8_bias_v81` + `q4_hmx_quant_act_i8_row_v81` as-is; fix `epilogue_rowpair` to use exact `V6_vconv_sf_w` (`vsub.w 32768` -> `.sf`) + `.sf * .sf` multiply (eliminates the proven `52.1%` precision bug!) + `--strict-qf32-phi` compliance + small-delta FP64 test.
4. **Close Without Merge:**
   - **Close `#28` (`REJECT`):** Quantizer superseded by `#50` + `#2`; unwired async HMX queue has 5 silicon/regression hazards.
   - **Close `#30` (`REJECT`):** `21.4 KiB` FastRPC stack crash + unwired dead code + FP16 `O` overflow + scalar VTCM write (re-open clean Wave 2 QSA prefill PR later if/when prefill profiling warrants it).
5. **Post-Merge Verification Gate (Before Promoting `arm18` to Live SM8850):**
   - Run `bash dsp/build_dsp.sh all` (`0` warnings, `0 DT_NEEDED`, `0` NG-ISA-01 across full `libq4_dsp_skel.so`, `0` inner spills across all 4 `.S` files), `tests/check_asm.py --strict-qf32-phi`, `test_fitq_sim` + `test_kernels_sim` (`hexagon-sim --mv81`), `test_golden_host --unit-only`, and `objdump` verifying **zero `>= 2 KiB` frames anywhere on the FITQ/MoE FastRPC ring-thread call chain** (`q4_fitq_ops.o` max frame `<= 520 B` after `#16` + `#26`!).
