# PR Review — Cluster B: TILE32 & FNT-i8 Matmul (`#8`, `#40`, `#44`, `#68`, `#72`, `#74`, `#76`)

- **Reviewer:** Hardware Gate
- **Repository audited (READ-ONLY):** `<github-mirror>` (`origin/pr/<N>`, base commit `1ff9cfc8`)
- **Workspace status:** `0` code edits, `0` ADB calls; **5/5 production files** (`dsp/asm/hvx_dequant_iq.S`, `dsp/asm/hvx_elem_v81.S`, `dsp/q4_matmul.c`, `dsp/moe_fused.c`, `dsp/q4_dsp_internal.h`) in `dsp\` are **100% SHA-256 byte-identical to `1ff9cfc8`** (only `dsp/tests_sim/test_kernels_sim.c` differs locally: `136,639 B` vs `127,378 B`).
- **Empirical toolchain used (read-only inside `/tmp` in Docker):** `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` (`HEXAGON_Tools 21.0.04`, `hexagon-clang -mv81 -mhvx -mhvx-length=128B -mhmx`, `hexagon-sim --mv81`, `hexagon-llvm-objdump`, `tests/check_asm.py --strict-qf32-phi`).
- **Compliance & Hygiene (cross-checked with `PR_AUDIT_STATIC_ALL40.md`):** `7/7` DCO `Signed-off-by:` PASS, `0` PII/local paths/IPs/secrets, `0` license issues, `0` build/link flag edits, `0` `NEEDED` shared libs (`libq4_dsp_skel.so`), `v81_flag=True` on all 7 builds, `0` large stack arrays (`>= 2 KiB`), `0` inner-loop stack spills or calls.

---

## 1. Executive Verdict Table

| PR | Commit | Scope (`+ / -`) | Empirical Build & Sim (`hexagon-sim --mv81`) | ASM Stack / Spills / NG-ISA | Real `Qwen4-35B-A3B` Hotness | Verdict | Merge Order (Post Wave-0) |
|---:|---|---|---|---:|---|---|---|
| **#44** | `0c7e2ac` | `TRELLIS32 FNT-i8` quad-interleaved hash + dual lo4/hi-bit unpack (`.S`-only, `+399/-135`) | **PASS** (`fails=0`, `1.32–1.45×` gemv, `1.25–1.40×` unpack, `0-ULP`) | `32 B` (unchanged) / `0` / `0` | **CRITICAL (`V3_*`/`V35_*`)**: `61,440` tiles/tok (`100%` routed experts, **ALU-bound on SM8850!**) | **APPROVE-MERGE** | **1st** (0 conflicts!) |
| **#40** | `c177a21` | `TRELLIS32 FNT-i8` unpacked-tile dot (`4→2` pkts 1T + `m4` 4-tok lockstep, `+340/-10`) | **PASS** (`fails=0`, `udot 1.75×`, `m4 2.02×` vs base, `bit_diffs=0`) | `0 B` / `0` / `0` | **HIGH (`V3_*`/`V35_*`, `B≥2`)**: MTP/DFlash2 verify & prefill (`vtcm->moe.worker_stride = 20 KiB` live!) | **APPROVE-MERGE** | **2nd** (100% orthogonal to `#44`!) |
| **#8** | `6d11f0b` | `TILE32 Q8/W4/W6` `K=2048·N` `2rows×{k2,k4}` lockstep (`+1508/-9`) | **PASS** (`fails=0`, `1.22–1.85×`, `max_abs_i32=0`; **+ our `nb2k=2,3` proof: `0` diffs!**) | `0 B` (`k2`) / `32 B` (`k4`) / `0` / `0` | **CRITICAL (ALL packs + `DFlash2` `B=8`!)**: `46` `W4` DFlash2 mats (`K=2048/6144/10240`) + `~245` dense mats + `lm_head` at `B≥2` (**2×–4× less DDR weight traffic!**) | **APPROVE-MERGE** *(minor rebase + add `nb2k=2` sim test)* | **3rd** (after `#72` or rebase `W3` scratch line) |
| **#74** | `947ae6d` | `TILE32 W4_G64` `K=256/512` full-tile 32-row fused GEMV (`+616/-1`) | **PASS** (`fails=0`, `10.29×`/`11.50×`, `rel=0.00e+00` non-FTZ) | `16 B` / `0` / `0` | **HIGH (`W4_max_v2` 320/tok + `V3_*` `blk.40` MTP 8/step + `sidecar_hc_w4`)**: cuts `W4_max_v2` `down_proj` `23.6 → 2.05 ms/tok`! | **APPROVE-MERGE** | **4th** |
| **#76** | `962ed70` | `TILE32 W2/W3/W6_G64` `K=512` full-tile 32-row fused GEMV (`+1421/-1`) | **PASS** (`fails=0`, `13.24×`/`11.23×`/`11.45×`; **+ our pairwise proof: `0-ULP` bit-exact non-FTZ!**) | `24 B` / `0` / `0` | **MEDIUM-HIGH (`W6` hot on `V4_fitq` 40L `shared_expert.down_proj` = `−3.6 ms/tok`; `W2/W3` legacy `A_iq_v2`/`B_safe` only)** | **APPROVE-WITH-FIXES** *(dedup `sim_f16_to_f32_exact` vs `#74`, rebase `q4_matmul.c`)* | **5th** (rebase on `#74`) |
| **#72** | `498c365` | `TILE32 W2/W3_G64` `K=2048..12288` 4-row lockstep + `--strict-qf32-phi` fix (`+695/-46`) | **PASS** (`fails=0`, `4.37×`/`3.87×`, `0` diffs; **`hvx_dequant_iq.o` `--strict-qf32-phi` `rc=0`!**; **+ zero-input proof: `0` fails!**) | `0 B` / `0` / `0` | **LOW-MEDIUM**: `--strict-qf32-phi` fix is **strictly cleaner than Wave-0 `#32`** (normalizes `qf32→sf` before CFG join); `W2/W3` kernels legacy `A_iq_v2`/`B_safe` only (`0` calls on `V3/V4/W4_max`) | **APPROVE-WITH-FIXES** *(resolve cross-cluster `#32` overlap; rebase `q4_matmul.c` with `#8`/`#76`)* | **6th** *(or cherry-pick `#72`'s pre-join `qf32→sf` over `#32` in Wave-0!)* |
| **#68** | `18dfd81` | 1-row `TILE32 W2/W3_G64` dot + `q4_hvx_moe_swiglu_inplace_f32_v81` (`+754/-64`) | **PASS** (`fails=0`, `1.77×`/`1.66×` `W2/W3`, `16.8×` SwiGLU, `moe_fused.o` `16→0` NG-ISA-01) | `0 B` / `0` / `0` | **NEAR-ZERO**: SwiGLU half **100% superseded by Wave-0 `#2`** (`2.50×` faster + 5 C files); `W2/W3` 1-row fallback **99.9%+ superseded by `#72`+`#76`** and unused on `V3/V4/W4_max` | **SUPERSEDED-BY-#2+#72+#76 (CLOSE)** *(optional: cherry-pick `w2/w3_g64_v81` only if legacy tail/slice coverage wanted; MUST drop `moe_fused.c` & `hvx_elem_v81.S`!)* | **DROP / CLOSE** |

---

## 2. Overlap, Supersession & Merge-Conflict Matrix

### 2.1 Intra-Cluster B Overlaps (All 7 PRs)

- **FNT-i8 Sub-cluster (`#40` vs `#44`) — 100% ORTHOGONAL, ZERO CONFLICTS:**
  - `#44` edits `dsp/asm/hvx_dequant_iq.S` lines `4575..5427` (`Q4_FNT_UNPACK_LO4_4STEPS_DUAL`, `Q4_FNT_OR_HIBITS_4STEPS_DUAL`, `Q4_FNT_I8_QUAD_STEP`, `Q4_FNT_I8_QUAD_UNPACK`, `q4_hvx_gemv_trellis32_fnti8_v81`, `q4_hvx_unpack_trellis32_fnti8_half_s8_v81`).
  - `#40` edits `dsp/asm/hvx_dequant_iq.S` lines `5452..5573` (`q4_hvx_dot_fnt_unpacked_tile_v81` + new `q4_hvx_dot_fnt_unpacked_tile_m4_v81`), plus `q4_dsp_internal.h:711-717`, `q4_matmul.c:1539-1545`, `test_kernels_sim.c:1078-1083`.
  - **Synergy:** On `B >= 2` (`V3_*`/`V35_*` MTP/DFlash2/prefill), `q4_lin_worker` calls `#44`'s `unpack_trellis32_fnti8_half_s8_v81` immediately followed by `#40`'s `dot_fnt_unpacked_tile_{m4,}_v81`. Both should merge together!

- **TILE32 Sub-cluster (`#8` vs `#68` vs `#72` vs `#74` vs `#76`) — Exact Relationship:**
  - **No kernel-level duplication among `#8`, `#72`, `#74`, `#76`** — they form a clean, non-overlapping grid over `(qtype × K × batch_k)`:
    - `#8`: `{Q8, W4, W6}` × `K ∈ {2048..12288}` × `batch_k ≥ 2` (`2rows × {k2, k4}`)
    - `#72`: `{W2, W3}` × `K ∈ {2048..12288}` × `batch_k ≥ 1` (`4rows`)
    - `#74`: `{W4}` × `K ∈ {256, 512}` × `32rows` fused (`!accumulate`)
    - `#76`: `{W2, W3, W6}` × `K == 512` × `32rows` fused (`!accumulate`)
    - `#68`: `{W2, W3}` × 1-row fallback in `q4_dot_tile32_row_batch_hvx()` (only reached if `!can_4r_2k && !can_32r_k512_w236`, i.e., non-aligned tail/slice or `K=512 && accumulate=1`) + `q4_hvx_moe_swiglu_inplace_f32_v81`.
  - **Exact Textual / Symbol Merge Conflicts inside Cluster B:**
    1. **Hard C symbol collision (`test_kernels_sim.c:14-19`):** `#74` and `#76` BOTH define an identical `static inline float sim_f16_to_f32_exact(uint16_t h)` at the exact same anchor line (`-14..19`). Keep one copy when rebasing `#76` onto `#74`.
    2. **EOF append collision (`dsp/asm/hvx_dequant_iq.S:5881-5883`):** `#8`, `#74`, and `#76` all append at EOF right after `q4_hvx_gemv_t32_q8_k512_32rows_v81`. Purely additive — concatenate in merge order.
    3. **Header prototype adjacency (`dsp/q4_dsp_internal.h`):** `#8` (`-689..694`) vs `#72` (`-686..694`), and `#40` (`-711..717`) vs `#74` (`-717..723`) vs `#76` (`-718..723`). Note `#74` renames param `out_32f` → `y_out_32` on line `720` (cosmetic); keep all declarations.
    4. **Dispatch block conflicts (`dsp/q4_matmul.c`):**
       - Lines `1590–1617`: `#76` adds `can_32r_k512_w236` & updates `tbytes_4`; `#72` expands `can_4r_2k` to include `W2_G64` & `W3_G64` for all `K=2048..12288` AND simplifies `dots4` (removing the old `512 B` `W3_G64` VTCM scratch offset); `#8` rewrites `dots4` selection for `lock_k_max ∈ {1,2,4}` & `d4_cap` while still keeping the obsolete `j->qtype != Q4_QT_HVX_W3_G64` / `vscr + 512u` branch. **Resolution:** Keep `#76`'s `can_32r_k512_w236`, `#72`'s expanded `can_4r_2k`, and `#8`'s `lock_k_max`/`d4_cap` block **WITHOUT** the obsolete `W3_G64` `512u` offset (since `#72` eliminates `W3_G64` unpack scratch!).
       - Lines `1650–1655`: `#74` (`W4 K=256/512` 32-row) and `#76` (`W2/W3/W6 K=512` 32-row) both insert right after `Q8 K=512` 32-row. Purely additive — place sequentially.
       - Lines `1719–1790`: `#8` wraps the `t` loop into `for (uint32_t t0 = 0u; t0 < j->batch_k; )` with `step ∈ {4,2,1}` and `t0 += 1u` at line `1787`; `#72` replaces the `else` (`W3 K=2048`) single-token fallback inside that same loop with `W3`/`W2` `2048_4rows_v81`. **Resolution:** Keep `#8`'s `t0`/`step` outer loop and drop `#72`'s `W3`/`W2` branches into the `step == 1` (`t = t0`) body!
    5. **Test insertion point (`dsp/tests_sim/test_kernels_sim.c:1078-1083`):** `#40`, `#68`, `#72`, `#74`, `#76` all append A/B blocks right after `gdn_head(128x128)` (`#8` appends at `1265`). Purely additive.

### 2.2 Cross-Cluster Collisions (CRITICAL — Coordinated with Wave-0 Cluster D `#327`)

| Cluster B PR | Collides With (Cluster D Wave-0) | Exact Files / Symbols | Technical Comparison & Exact Resolution |
|---|---|---|---|
| **#68** | **#2** (`APPROVE-WITH-FIXES`, Wave-0) | `dsp/moe_fused.c` (`28-84`, `526-531`), functional duplicate of `q4_hvx_silu_mul_f32_v81` | **`#2` strictly wins:** `#2` runs `silu_mul(4096)` in `9,507 pcyc` (`2,377 pcyc / 1024f`) = **`2.50×` faster** than `#68`'s `5,952 pcyc / 1024f`, covers **5 C files** (`q4_engine.c`, `deltanet_hmx.c`, `spec_draft.c`, `qsa_attn.c`, `moe_fused.c`), and already clears all 16 `vmax.sf/vmin.sf` in `moe_fused.o`. **DROP `#68`'s `moe_fused.c` & `hvx_elem_v81.S` hunks!** |
| **#72** | **#32** (`APPROVE-WITH-FIXES`, Wave-0) | `dsp/asm/hvx_dequant_iq.S` (`q4_hvx_dot_f32_f32_v81`, lines `908-960`) & `dsp/asm/hvx_elem_v81.S` (`q4_hvx_sum_sq_f32_v81`, lines `22-68`) | **`#72` is strictly cleaner on CFG join semantics!** Both `#32` and `#72` pass `check_asm.py --strict-qf32-phi` (0 conditional branches with live `qf32`). **However**, `#32` leaves `v0.qf32` live across the 3-way unconditional `jump .Ldf32_reduce` / `jump .Lssq_reduce` merge (converting `v0.sf = v0.qf32` *after* the join label), whereas **`#72` normalizes `v0.sf = v0.qf32` on EVERY branch *before* jumping to `.Ldf32_reduce`/`.Lssq_reduce`** (`0` live `qf32` across ANY CFG merge!). **Resolution:** Adopt `#72`'s pre-join `v0.sf = v0.qf32` implementation for these two functions (either replacing `#32`'s hunks or during `#72` rebase). |
| **#8/#40/#68/#72/#74/#76** | **#50** (Wave-0) | `dsp/q4_matmul.c` | **ZERO conflict:** `#50` edits lines `23–145` (activation quantizers); Cluster B edits lines `530–583` (`#68`) and `1539–1790` (`#8/#40/#72/#74/#76`). |

---

## 3. Empirical Build, `check_asm.py` & `hexagon-sim --mv81` Verification Matrix

Every PR was cleanly exported via `git archive origin/pr/<N>` into isolated `/tmp/cb_pr_<N>` inside Docker (`<github-mirror>` mounted `:ro`), built end-to-end with `dsp/build_dsp.sh sim` (producing `libq4_dsp_skel.so` + `test_kernels_sim.elf`), audited via `hexagon-llvm-objdump` & `tests/check_asm.py --no-docker --strict-qf32-phi`, and simulated on `hexagon-sim --mv81`:

| Build | `build_dsp.sh sim` (`0` warn, `fails=0`) | `v81` / `NEEDED` | `hvx_dequant_iq.o` `hw_loops` / `spills` / `calls` / `ieee` / `max_frame` | `hvx_elem_v81.o` `spills` / `ieee` / `max_frame` | `moe_fused.o` `NG-ISA-01` (`vmax/vmin.sf`) | Raw `.o` `--strict-qf32-phi` (`dequant` / `elem`) | Measured `hexagon-sim --mv81` Key A/B Result (`stream_cs=0x24dedcc5`) |
|---|---|---|---|---|---|---|---|
| **`base` (`1ff9cfc8`)** | **PASS** | `0x81` / `0` | `33` / `0` / `0` / `0` / `32 B` | `0` / `0` / `0 B` | `16` | `1` (`dot_f32`) / `1` (`sum_sq`) | Baseline (`FNT-i8 k4=5304`, `udot=894`, `Q8 4r=840`) |
| **PR `#8`** | **PASS** | `0x81` / `0` | `39` / `0` / `0` / `0` / `32 B` | `0` / `0` / `0 B` | `16` | `1` / `1` (0 new) | `Q8 k2=876 (1.39×) k4=1404 (1.73×)`; `W4 k2=999 (1.22×) k4=1362 (1.80×)`; `W6 k2=990 (1.65×) k4=1773 (1.85×)`; **`m=0` all 6** |
| **PR `#40`** | **PASS** | `0x81` / `0` | `34` / `0` / `0` / `0` / `32 B` | `0` / `0` / `0 B` | `16` | `1` / `1` (0 new) | `udot: 894→510 (1.75×, 3.98 pcyc/128w)`; `m4=1773` (`1.08×` vs `4×510`, **`2.02×`** vs base `4×894`), **`bit_diffs=0`** |
| **PR `#44`** | **PASS** | `0x81` / `0` | `34` / `0` / `0` / `0` / `32 B` | `0` / `0` / `0 B` | `16` | `1` / `1` (0 new) | `gemv k4..8`: `5304→3666 (1.45×)` .. `10767→8169 (1.32×)`; `unpack_h k4..8`: `2844→2028 (1.40×)` .. `5856→4680 (1.25×)`; **`0` ULP** |
| **PR `#68`** | **PASS** | `0x81` / `0` | `36` / `0` / `0` / `0` / `32 B` | `0` / `0` / `0 B` | **`0`** (`16→0`) | `1` / `1` (0 new) | `t32_w2=849→480 (1.77×, 0-diff)`; `t32_w3=924→555 (1.66×, 0-diff)`; `moe_swiglu(1024)=99861→5952 (16.8×, rel=2.0e-7)` |
| **PR `#72`** | **PASS** | `0x81` / `0` | `35` / `0` / `0` / `0` / `32 B` | `0` / `0` / `0 B` | `16` | **`0` / `0` (PASS!)** | `C1 4rows(K2048)`: `t32_w2=3303→756 (4.37×, 0-diff)` \| `t32_w3=3585→927 (3.87×, 0-diff)` |
| **PR `#74`** | **PASS** | `0x81` / `0` | `33` / `0` / `0` / `0` / `32 B` | `0` / `0` / `0 B` | `16` | `1` / `1` (0 new) | `W4 32rows`: `k256=9045→879 (10.29×, rel=0.00e+00)` \| `k512=19494→1695 (11.50×, rel=0.00e+00)` |
| **PR `#76`** | **PASS** | `0x81` / `0` | `33` / `0` / `0` / `0` / `32 B` | `0` / `0` / `0 B` | `16` | `1` / `1` (0 new) | `32rows(K512)`: `w2=25698→1941 (13.24×)` \| `w3=26310→2343 (11.23×)` \| `w6=26271→2295 (11.45×)` |

### Independent Edge-Case `hexagon-sim --mv81` Proofs Written & Executed During This Audit

1. **`EDGE_72_ZERO_AND_MIX: fails=0`** (`q4_hvx_dot_f32_f32_v81` & `q4_hvx_sum_sq_f32_v81` on PR `#72`): Tested `n ∈ {0, 32, 64, 96, 128}` on **all-zero vectors (`0.0f`)** and sparse-zero mixed vectors — proves `v0.qf32 = vadd(v0.qf32, v6.qf32)` in `.Ldf32_2vec` / `.Lssq_2vec` and `.Ldf32_loop` / `.Lssq_loop` has **ZERO `NG-ISA-11` (`0x73000001` / `1e31`) corruption** on `v81dgb_1`!
2. **`EDGE_8_NB2K_2_3: fails=0`** (PR `#8`): PR `#8`'s own test only checked `nb2k = 1` (`K=2048`). Our independent test ran all 6 kernels (`Q8/W4/W6 × {k2, k4}`) at **`nb2k = 2` (`K=4096`) and `nb2k = 3` (`K=6144`)** vs `4rows_v81` — **`0` int32 mismatches**, proving loop carry/preload (`ld_last`) and token-major stride arithmetic are exact on real Qwen4 `o_proj`/`out_proj` (`K=4096`) and DFlash2 `down_proj` (`K=6144`)!
3. **`EDGE_76_PAIRWISE_0ULP: w2_bitdiffs=0 w3_bitdiffs=0 w6_bitdiffs=0`** (PR `#76`): Tested all 3 kernels (`W2/W3/W6 K=512 32rows`) with extreme IEEE-754 FP16 subnormals (`0x0001`, `0x03FF`, `0x8001`, `+0.0`, `-0.0`) against a pairwise-tree FP32 reference (`((t0+t1)+(t2+t3)) + ((t4+t5)+(t6+t7))`) — **`0/96` bit differences (`0-ULP` bit-exact non-FTZ!)**. Confirms that `#76`'s reported `rel=3.64e-7 / 7.75e-7 / 2.97e-6` came **solely** from `#76`'s test loop using sequential `for (g=0..7) acc += ...` instead of pairwise reduction!

---

## 4. Real-Data Hotness & SM8850 Full-System Roofline Accounting

Directly parsed from the binary `Q4RM` / `Q4DF` container directories on disk (`hw_quant/out_v3/*.q4rm`, `hw_quant/out_v2/*.q4rm`, `hw_quant/out/{qwen4_rm11_B_safe.q4rm,dflash2_hvx_w4q8.q4d}`) and `SPEC_FITQ_V4.md` (`V4_fitq_ram95g`). Hardware constants from `docs/SCORECARD.md` (`SM8850`: `8× HVX @ 2.112 GHz` = `16.896 Gpcyc/s` total issue throughput across 8 HW threads; `62.46 GB/s` 40-bit uDMA / `71.4–75.36 GB/s` 32-bit uDMA; `8.00 MiB` VTCM; `pinned_stride = 2048 B`; `moe.worker_stride = 20 KiB`).

### 4.1 Real-Model Pack Matrix × Kernel Dispatch Table

| Pack / Component | Dense Trunk (`40L` + MTP) | `lm_head` `[248320×2048]` | Routed Experts (`320` active/tok: `gu [512×2048]`, `dn [2048×512]`) | Hot Cluster B PRs | Dead/Unused PRs on This Pack |
|---|---|---|---|---|---|
| **`V3_bal_11g` / `V3_iq_13g` / `V35_zipf_12g` / `V3_max_17g`** *(active v3/v3.5)* | `100% TILE32 Q8_G64` (`K=256, 512, 2048, 4096, 8192`) | `TILE32 Q8_G64` | `100%` L0..39 = **`TRELLIS32 FNTI8_{4..8}`** (+ `64–256` `Q8` outlier `dn`); `blk.40` MTP (`256` exp) = **`TILE32 W4_G64`** | **`#44`** (`B=1` & `B≥2`), **`#40`** (`B≥2`), **`#8`** (dense+`lm_head` `B≥2`), **`#74`** (MTP `blk.40`) | `#68`, `#72`, `#76` (`0` `W2/W3/W6` mats!) |
| **`V4_fitq_ram95g`** *(next primary 100%-RAM-fit pack)* | `HC=Q8_G64` (`K=256, 8192`); `GDN/QSA/shared/PLE` = **`W6_G64`** (`K=512, 2048, 4096`) | **`TILE32 W4_G64`** | `FITQ32` (`t2`/`t4`, Cluster A!) | **`#8`** (dense `Q8/W6` + `lm_head W4` at `B≥2`), **`#76` (`W6 K=512` ONLY: `40L` `shared_expert.down_proj`!)** | `#40`, `#44`, `#68`, `#72`, `#74`, `#76` (`W2/W3`) |
| **`dflash2_hvx_w4q8.q4d`** *(drafter, `B=8` every step!)* | `46×` **`TILE32 W4_G64`** (`K ∈ {2048, 6144, 10240}`) + `2× Q8_G64 [248320×256]` | — | — | **`#8` (`W4 k4` × 2 = `B=8` on all 46 mats!)** | `#40`, `#44`, `#68`, `#72`, `#74`, `#76` |
| **`W4_max_v2`** *(v2 reference)* | `100% TILE32 Q8_G64` | `TILE32 Q8_G64` | `10,496` `W4` `gu`; `10,240` `W4` + `256` `Q8` `dn` | **`#74`** (`320/tok` `W4 K=512`), **`#8`** (`B≥2` dense+experts) | `#40`, `#44`, `#68`, `#72`, `#76` |
| **`A_iq_v2` / `B_safe`** *(legacy v1/v2)* | `Q8/W6` (`A_iq_v2`), `W4/Q8/W6` (`B_safe`) | `TILE32 W6_G64` | `~96% W3` (`A_iq_v2`), `~70% W2 + ~30% W3` (`B_safe`) | **`#72`**, **`#76`**, **`#74`**, **`#8`** | `#40`, `#44`; `#68` mostly shadowed by `#72`+`#76` |

### 4.2 Real-Silicon Wall-Clock Roofline Impact (SM8850 vs Offline Sim)

- **`PR #44` (`FNT-i8` `B=1` decode on `V3_bal_11g` / `V3_iq_13g`):**
  - `320` active experts/tok × `192` tiles (`32×512`) = **`61,440` tiles/tok**. Active routed weight traffic is `~320–380 MB/tok` → `62.5–75.4 GB/s` uDMA floor is only **`~4.5–6.0 ms/tok`**.
  - Base `FNT-i8` HVX ALU at `k=5` (`6,687 pcyc/tile`) across `8× HVX` (`16.896 Gpcyc/s`) costs **`24.3 ms/tok`** (`k=6`: **`29.3 ms/tok`**) — **4–5× ALU-bound!**
  - `#44` cuts ALU to **`17.6 ms/tok` (`k=5`, `−6.7 ms/tok`) / `21.7 ms/tok` (`k=6`, `−7.6 ms/tok`)** — **100% translates to real SM8850 wall-clock speedup on zero-miss decode!**
- **`PR #40` + `PR #44` (`FNT-i8` `B=4` verify/prefill on `V3_*`):**
  - Per `32×512` tile (`k=5`), `4`-token ALU drops from `10,590 pcyc` (`base`) → `5,484 + 1,773 = 7,257 pcyc` (`−31.5%`, **`1.46×`**), with `udot` itself hitting `100%` MPY ceiling (`3,576 → 1,773 pcyc`, **`2.02×`**) and `4×` less VTCM reads + `4×` less FP16 scale decodes.
- **`PR #8` (`TILE32 Q8/W4/W6` `K=2048·N` `B=2..8`):**
  - **Both DDR-bandwidth AND ALU win:** Base loops `for (t = 0; t < batch_k; t++)` inside each 4-row block, reading every weight row `batch_k` times from L2/DDR (`4×` bandwidth amplification on L2-exceeding matrices like `lm_head` `410–561 MiB` and `8192×2048` GDN/QSA!). `#8` cuts weight loads `2×` (`k2`) / `4×` (`k4`) AND HVX ALU `1.73–1.85×` (`k4`) across `DFlash2` (`B=8`, 46 `W4` mats) and MTP/DFlash2 verify (`B=2..8`) on **EVERY** Harmony pack (`V3`, `V4_fitq`, `W4_max_v2`).
- **`PR #74` (`W4_G64 K=512` 32-row GEMV):**
  - On `W4_max_v2` (`320` routed `down_proj`/tok = `20,480` tiles, `557 KiB`/expert in VTCM → `~2.6 ms/tok` uDMA floor): Base `4-row` + scalar FP16/FMA (`19,494 pcyc/tile`) burns **`23.6 ms/tok`** (`NG-HW-VTCM-SCALAR`!). `#74` (`1,695 pcyc/tile`) slashes ALU to **`2.05 ms/tok` (`−21.6 ms/tok`)**, shifting `W4_max_v2` `down_proj` completely back to DDR-bound! On `V3_*`, accelerates `blk.40` MTP (`8` `W4` experts/MTP step).
- **`PR #76` (`W6_G64` + `W2/W3_G64 K=512` 32-row GEMV):**
  - On `V4_fitq_ram95g` (`40L` `shared_expert.down_proj` `[2048×512]` in `W6_G64`, `2,560` tiles/tok): Base (`26,271 pcyc/tile`) burns **`3.98 ms/tok`**; `#76` (`2,295 pcyc/tile`) drops this to **`0.35 ms/tok` (`−3.6 ms/tok`)**! On legacy `A_iq_v2` (`320` `W3` `down_proj`), drops `31.9 → 2.84 ms/tok`.
- **`PR #72` (`W2/W3` 4-row `K≥2048` + `--strict-qf32-phi`) & `PR #68` (1-row `W2/W3` + SwiGLU):**
  - Zero wall-clock effect on `V3_*`/`V4_fitq`/`W4_max_v2` (except `#72`'s `--strict-qf32-phi` hardening). On legacy `A_iq_v2`/`B_safe`, `#72` saves `~13 ms/tok` on `gate+up`; `#68`'s SwiGLU is strictly slower (`2.50×`) than Wave-0 `#2`.

---

## 5. Per-PR Deep Technical Audit

### PR `#44` (`0c7e2ac`) — `APPROVE-MERGE`
- **Files:** `dsp/asm/hvx_dequant_iq.S` (`+399/-135`) ONLY.
- **What it does:** Upgrades `FNT-i8` (`TRELLIS32`) from 2-stream (`Q4_FNT_I8_DUAL_STEP`: `23.0 pkts/256w`; `Q4_FNT_I8_DUAL_UNPACK`: `44 pkts/512w`) to 4-stream quad-interleaved (`Q4_FNT_I8_QUAD_STEP`: `31 pkts/512w = 15.5 pkts/256w`, `Q4_FNT_I8_QUAD_UNPACK`: `29 pkts/512w`), adds dual-half lockstep `Q4_FNT_UNPACK_LO4_4STEPS_DUAL` (`9 vs 16 pkts`) & `Q4_FNT_OR_HIBITS_4STEPS_DUAL` (`18 vs 24 pkts`), and adds a branchless `.Lfntu_k4_loop` fast path for `k=4`.
- **ISA & Safety Audit:**
  - Verified every VLIW packet via `hexagon-clang 21.0.04`: `<= 1` `vmpyi.h` per packet (no dual `vmpyi.h`), `<= 1` `vmem`/`vmemu` per packet, `0` `vgather`, `0` banned `.sf` ops, `0` `qf32` changes, `0` spills, `0` stack frame change (`32 B` unchanged in `gemv`, `16 B` in `unpack`), `vmemu` properly preserved for 64B-aligned `TRELLIS32` tiles (`k=5,7`).
  - Bit-exact across all `k ∈ {4,5,6,7,8}` (`unp_mism=0`, `ulp_mism=0`, `max_rel` identical to base to 3 significant digits).
- **Required Fixups:** None. Merge 1st.

### PR `#40` (`c177a21`) — `APPROVE-MERGE`
- **Files:** `dsp/asm/hvx_dequant_iq.S` (`+255/-8`), `dsp/q4_dsp_internal.h` (`+8/-1`), `dsp/q4_matmul.c` (`+23/-1`), `dsp/tests_sim/test_kernels_sim.c` (`+54`).
- **What it does:** Software-pipelines `q4_hvx_dot_fnt_unpacked_tile_v81` (`4 → 2 pkts/iter`, prologue + 63-iter `loop0` + epilogue, `0` OOB reads) and adds 4-token lockstep `q4_hvx_dot_fnt_unpacked_tile_m4_v81` (`8 vrmpyacc` in `8 pkts/iter` = `100%` MPY saturation, shared 1-time 0-ULP non-FTZ FP16 scale decode via `0x3F000000` Sterbenz subtraction + `0x4B400000` exact int32→fp32 conversion, safe since `|acc| <= 256×128×127 = 4,161,536 < 2^22`).
- **ISA & Safety Audit:**
  - Verified `r8..r11` post-increment + `#252` offset math across prologue, 63-iter loop, and iter-63 epilogue (`0` OOB reads on `unp_h0`/`unp_h1`/`xp4`).
  - Verified `r10 = add(r2, #-64); v2 = vmemu(r10+#0)` is strictly in-bounds (scales sit at the end of a `>= 4,160 B` `TRELLIS32` tile).
  - Uses only caller-saved `r0..r15`, `v0..v29`, `q0` → **`0 B` stack frame**, `0` spills, `0` banned `.sf` ops, `0` live `qf32` branches.
  - Verified live reachability on SM8850 (`vtcm_mgr.c:110` sets `a->moe.worker_stride = 20 KiB >= 16 KiB` on 8 MiB VTCM).
- **Required Fixups:** None. Merge 2nd.

### PR `#8` (`6d11f0b`) — `APPROVE-MERGE` *(minor rebase + optional test extension)*
- **Files:** `dsp/asm/hvx_dequant_iq.S` (`+1302`), `dsp/q4_dsp_internal.h` (`+19`), `dsp/q4_matmul.c` (`+106/-9`), `dsp/tests_sim/test_kernels_sim.c` (`+81`).
- **What it does:** Adds 6 lockstep `TILE32` `K=2048·N` kernels (`q4_hvx_dot_t32_{q8,w4,w6}_2048_2rows_k{2,4}_v81`) exploiting Hexagon v81 dual-issue `2× vrmpy(V, V)` + 4-wide packets, writing token-major 4-row `dots4[t*4*ng + r*ng]` so two calls (`r0,r1` then `r2,r3`) feed directly into `q4_hvx_scale_dot_g64_k2048_4rows_v81`. Wired into `q4_matmul.c` `can_4r_2k` for `step ∈ {4, 2}`.
- **ISA, Stack & VTCM Audit:**
  - `k2` kernels: `0 B` frame (`r0..r15` only). `k4` kernels: `allocframe(#32)`, saves/restores `r16..r23` cleanly via `memd(r29+#0..24)`, `0` inner-loop spills, `0` `vextract`, `0` OOB reads (`ld_last=0` on final chunk of each 2048-block).
  - Alignment verified: `dots4 + 2*ng` = `dots4 + nb2k * 256 B` (always 128B aligned); `row_off = nb2k * 128 B`, `tok_off = nb2k * 512 B`.
  - VTCM accounting (`pinned_stride = 2048 B`): at `K=2048`, `need_d4 * 4 = 2048 B` fits in VTCM `vscr`; at `K ∈ {4096, 6144, 10240, 12288}` with `batch_k >= 4`, `need_d4_lk = 4..12 KiB > 2048 B`, so it cleanly falls back to L2-cached `worker_dq` (`d4_cap = 12288 B`, safe since each worker owns `12288 * 4 = 49,152 B`).
  - **Test gap closed:** PR `#8`'s sim test only tested `nb2k=1` (`K=2048`); our independent `EDGE_8_NB2K_2_3` sim test confirmed `0` mismatches at `nb2k=2` (`K=4096`) and `nb2k=3` (`K=6144`) across all 6 kernels.
- **Minor Fixups on Merge:** (1) Drop the obsolete `j->qtype != Q4_QT_HVX_W3_G64` / `vscr + 512u` branch in `q4_matmul.c` when combining with `#72`; (2) optionally extend `test_kernels_sim.c` to also verify `nb2k=2`.

### PR `#74` (`947ae6d`) — `APPROVE-MERGE`
- **Files:** `dsp/asm/hvx_dequant_iq.S` (`+461`), `dsp/q4_dsp_internal.h` (`+13/-1`), `dsp/q4_matmul.c` (`+27`), `dsp/tests_sim/test_kernels_sim.c` (`+115`).
- **What it does:** Adds full-tile 32-row fused `q4_hvx_gemv_t32_w4_k256_32rows_v81` and `q4_hvx_gemv_t32_w4_k512_32rows_v81`, pinning `xq`, `xd*inv_sh`, `15*xsum`, and `0x0F` nibble mask across all 32 rows, caching `sr_hi` (`v24`, `v25`) across Pass A→B, reusing `Q4_K256_SCALE_REDUCE16` (0-ULP non-FTZ FP16 + exact `0x4B400000` int32→fp32, safe since `|2*dot - 15*xsum| <= 64×15×128 = 122,880 << 2^22`), and emitting one `vmemu` store of 32 floats.
- **ISA & Safety Audit:**
  - `allocframe(#16)`, saves/restores `r16..r19` cleanly, `0` spills, `0` banned IEEE, `0` `qf32` branch risks.
  - Alignment verified: `q4_tile32_bytes(W4_G64, 256/512) = 4,352 / 8,704 B` (128B aligned), `sr0 = tile + 4096 / 8192` (128B aligned), `xq` checked 128B aligned, `y_out` uses `vmemu`, `!j->accumulate && (r + 32u <= r1) && ((gr & 31u) == 0u)` guard exact.
  - Pointer rewind verified: `8 × 1024 - 8064 = +128` (`tile_q0 + 128`, cols `256..511`).
  - `rel=0.00e+00` (exact 0-ULP non-FTZ including subnormals `0x0013`, `0x01FF`, `0x8025`) confirmed on `hexagon-sim --mv81`.
- **Required Fixups:** None. Merge 4th (before `#76`).

### PR `#76` (`962ed70`) — `APPROVE-WITH-FIXES`
- **Files:** `dsp/asm/hvx_dequant_iq.S` (`+1240`), `dsp/q4_dsp_internal.h` (`+18`), `dsp/q4_matmul.c` (`+42/-1`), `dsp/tests_sim/test_kernels_sim.c` (`+121`).
- **What it does:** Adds full-tile 32-row fused `q4_hvx_gemv_t32_{w2,w3,w6}_k512_32rows_v81` following the exact architecture of `#74` (pinning `xq`, `xd*inv_sh`, `{3,7,63}*xsum`, masks; sharing `hi1` across even+odd pairs in `W3`; caching `sr_hi` in `v24`/`v25`; reusing `Q4_K256_SCALE_REDUCE16`).
- **ISA & Safety Audit:**
  - `allocframe(#24)`, saves/restores `r16..r21` cleanly, `0` spills, `0` banned IEEE, `0` `qf32` branch risks.
  - Verified `Q4_K256_SCALE_REDUCE16 v22` preserves `v23` (`0x04040404` for `W3`, `0x30303030` for `W6`), `v24..v31`, and `r14..r21`; `v23` is properly reloaded before Pass B.
  - Verified int32→fp32 Sterbenz headroom for `W6`: `|2*dot - 63*xsum| <= 64×63×128 = 516,096 << 2^22 (4,194,304)` — 0-ULP exact!
  - Verified 128B alignments (`tbytes = 4608 / 6656 / 12800 B`; `hi0/h20/sr0` all multiples of 2048 B) and exact Pass A→B pointer rewinds (`W2: -4096`, `W3: -4096 / -2048`, `W6: -8064 / -4096`).
  - **Nonzero test error root-caused & cleared:** Our independent `EDGE_76_PAIRWISE_0ULP` test proved **`0/96` bit differences (`0-ULP` bit-exact non-FTZ!)** across all 3 kernels including `0x0001`/`0x03FF`/`0x8001`/`±0.0`; `#76`'s `3.64e-7..2.97e-6` came purely from sequential `acc +=` in its test loop.
- **Required Fixups:**
  1. Remove duplicate `sim_f16_to_f32_exact()` in `test_kernels_sim.c` (collides with `#74`).
  2. Rebase `q4_matmul.c` (`tbytes_4` and 32-row dispatch) onto `#74` + `#8`.
  3. *(Recommended)* Update `test_kernels_sim.c` reference loop to pairwise tree sum to enforce `0-ULP` parity.

### PR `#72` (`498c365`) — `APPROVE-WITH-FIXES`
- **Files:** `dsp/asm/hvx_dequant_iq.S` (`+561/-12`), `dsp/asm/hvx_elem_v81.S` (`+35/-14`), `dsp/q4_dsp_internal.h` (`+7/-2`), `dsp/q4_matmul.c` (`+30/-18`), `dsp/tests_sim/test_kernels_sim.c` (`+62`).
- **What it does:** (A) Eliminates the last 2 live-`qf32` conditional branches in `q4_hvx_dot_f32_f32_v81` and `q4_hvx_sum_sq_f32_v81` by splitting `n=32`, `n=64`, and `n≥96` paths and converting `v0.sf = v0.qf32` **before** jumping to `.Ldf32_reduce`/`.Lssq_reduce`; (B) adds zero-`vextract` 4-row lockstep `q4_hvx_dot_t32_{w2,w3}_2048_4rows_v81` (`K=2048..12288`) and removes `W3_G64`'s `512 B` VTCM unpack scratch in `q4_matmul.c`.
- **ISA & Safety Audit:**
  - Empirical `check_asm.py --no-docker --strict-qf32-phi` on raw `hvx_dequant_iq.o` & `hvx_elem_v81.o`: **drops `--strict-qf32-phi` violations from `2 → 0` (`hvx_dequant_iq.o` `rc=0`)!**
  - Empirical `EDGE_72_ZERO_AND_MIX`: **`0` fails** across `n ∈ {0, 32, 64, 96, 128}` on all-zero and mixed inputs — zero `NG-ISA-11` corruption!
  - `w2_2048_4rows_v81` & `w3_2048_4rows_v81`: `0 B` frame (`r0..r15` only), `0` spills, `0` `vextract`, `tr % 4 == 0` guaranteed by `((gr & 3u) == 0u)` in `q4_matmul.c:1712`, `0` int32 diffs at both `K=2048` and `K=4096`.
- **Required Fixups:**
  1. **Cross-cluster `#32` coordination:** Prefer `#72`'s stricter pre-join `v0.sf = v0.qf32` versions of `q4_hvx_dot_f32_f32_v81` & `q4_hvx_sum_sq_f32_v81` over `#32`'s post-join versions (either adopt in Wave-0 or overwrite `#32`'s two hunks cleanly when merging `#72`).
  2. Rebase `q4_matmul.c` cleanly with `#8` and `#76` (drop `#8`'s legacy `W3_G64` `vscr + 512u` branch; place `W2`/`W3` branches in `#8`'s `step == 1` body).

### PR `#68` (`18dfd81`) — `SUPERSEDED-BY-#2+#72+#76 (CLOSE)`
- **Files:** `dsp/asm/hvx_dequant_iq.S` (`+392`), `dsp/asm/hvx_elem_v81.S` (`+233`), `dsp/moe_fused.c` (`+8/-46`), `dsp/q4_dsp_internal.h` (`+6`), `dsp/q4_matmul.c` (`+25/-18`), `dsp/tests_sim/test_kernels_sim.c` (`+90`).
- **Audit Findings:**
  - Code quality itself is clean (`0 B` frame, `0` spills, `0` banned `.sf` ops, `fails=0`, reduces `moe_fused.o` `NG-ISA-01` hits `16 → 0`).
  - **Why CLOSE / SUPERSEDED:**
    1. **SwiGLU half (`hvx_elem_v81.S` + `moe_fused.c`) is 100% superseded by Wave-0 PR `#2`**, which is **`2.50×` faster** (`2,377` vs `5,952 pcyc / 1024f`), eliminates all 16 `NG-ISA-01` hits in `moe_fused.o`, AND accelerates 4 additional C files (`q4_engine.c`, `deltanet_hmx.c`, `spec_draft.c`, `qsa_attn.c`).
    2. **`W2/W3` 1-row dot half (`q4_hvx_dot_t32_{w2,w3}_g64_v81`) has ~0% real-model reachability:** Active packs (`V3_*`, `V35_*`, `V4_fitq`, `W4_max_v2`, `dflash2`) have **0** `W2`/`W3` matrices; on legacy `A_iq_v2`/`B_safe`, `#72` (`K=2048`, `3.87–4.37×`) and `#76` (`K=512`, `11.2–13.2×`) intercept 99.9%+ of calls before `q4_dot_tile32_row_batch_hvx()` (since `N ∈ {512, 2048}` splits cleanly across 8 workers into 64/256-row multiples of 32 and routed `down_proj` uses `accumulate=0`).
  - **Optional exception:** Only cherry-pick `q4_hvx_dot_t32_{w2,w3}_g64_v81` + `q4_matmul.c:530-583` if maintainers explicitly want faster legacy `W2/W3` non-aligned/sliced fallback; **NEVER merge `moe_fused.c` or `hvx_elem_v81.S` from `#68`**.

---

## 6. Exact Deduplicated Cluster B Merge Plan (Post Wave-0)

**Prerequisite Wave-0 (from Cluster D `#327`):** `#6` (`dsp/build_dsp.sh` only) → `#32` *(note: recommend taking `#72`'s strictly cleaner pre-join `v0.sf = v0.qf32` for `dot_f32_f32_v81` & `sum_sq_f32_v81`!)* → `#2` (drop `ROADMAP.md`) → `#50` (drop `moe_fused.c` + 3 fixups).

**Cluster B Wave-1 Merge Sequence (`6` merged / `1` closed):**
1. **Merge `#44`** as-is (`.S`-only, `0` conflicts; unlocks `1.32–1.45×` real-silicon `V3_*` decode & `1.25–1.40×` unpack).
2. **Merge `#40`** as-is (`0` conflicts with `#44`; unlocks `1.75–2.02×` `V3_*` `B≥2` unpacked-tile dot).
3. **Merge `#8`** (`TILE32 Q8/W4/W6` `K=2048·N` `k2`/`k4` lockstep; unlocks `DFlash2` `B=8` + `B≥2` verify across **all** packs; optionally add `nb2k=2` test case to `test_kernels_sim.c`).
4. **Merge `#74`** as-is (`W4_G64 K=256/512` 32-row fused GEMV; append after `#8` in `hvx_dequant_iq.S`; unlocks `−21.6 ms/tok` on `W4_max_v2` + `blk.40` MTP).
5. **Merge `#76`** rebased on `#74` + `#8` (`W2/W3/W6 K=512` 32-row fused GEMV; **drop duplicate `sim_f16_to_f32_exact()`** in `test_kernels_sim.c`, optionally switch test ref to pairwise `0-ULP`, rebase `q4_matmul.c:tbytes_4` & 32-row dispatch; unlocks `−3.6 ms/tok` on `V4_fitq` `W6` `shared_expert.down_proj`).
6. **Merge `#72`** rebased on Wave-0 `#32` + `#8` + `#76`:
   - In `hvx_dequant_iq.S` & `hvx_elem_v81.S`: keep `#72`'s strictly cleaner pre-join `v0.sf = v0.qf32` fix for `dot_f32` & `sum_sq` (superseding `#32`'s post-join versions).
   - In `q4_matmul.c`: merge `can_4r_2k` (`W2`/`W3`), drop `#8`'s obsolete `j->qtype != Q4_QT_HVX_W3_G64` / `vscr + 512u` branch, and place `#72`'s `W3`/`W2` branches inside `#8`'s `step == 1` (`t = t0`) block.
7. **Close `#68`** as `SUPERSEDED-BY-#2+#72+#76` (zero production loss).
8. **Post-Cluster-B Verification Gate:** Run `bash dsp/build_dsp.sh sim` (`0` warnings, `0` NEEDED libs, `0` spills, `0` banned `.sf` ops across full `libq4_dsp_skel.so` via `#6`'s gate, `SIM SUMMARY: fails=0`) and `python3 tests/check_asm.py dsp/build/libq4_dsp_skel.so --asm-dir dsp/asm --strict-needed --strict-qf32-phi`.
