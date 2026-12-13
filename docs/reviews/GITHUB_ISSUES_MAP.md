# GitHub Issues & Roadmap Reconciliation (`41` Open Issues vs `40` Open PRs vs `ROADMAP.md`)

> **Status:** **READ-ONLY AUDIT — ZERO GITHUB ACTIONS TAKEN YET.** Companion roadmap/issue analysis to [`PR_DISPOSITION_MASTER_40.md`](./PR_DISPOSITION_MASTER_40.md) (which holds the exact 40-PR + 41-Issue disposition table and public-ready 2-line GitHub comments).
> **Base Commit:** `1ff9cfc8` | **Open Issues:** `41` (`#1, #3, ..., #81`, all opened `2026-12-10`–`2026-12-11` by `midhatn`) | **Open PRs:** `40` (`#2, #4, ..., #80`, single-commit branches off `1ff9cfc8`) | **`ROADMAP.md` Milestones:** `38` (`A1–A5`, `B1–B5`, `C1–C7`, `D1–D5`, `E1–E7`, `F1–F5`, `G1–G4`).

---

## Executive Summary

1. **Exact 1-to-1 Pairing + 1 Orphan Issue:** Every odd Issue `#(2k-1)` from `#1` through `#79` pairs chronologically 1:1 with the immediately following even PR `#(2k)` (`#2..#80`, verified via commit `Closes #N` / `issue #N` trailers). **Zero** PRs lack an issue. **Exactly 1 Issue has NO PR:**
   - **Issue `#81`** (`[task] C3/B1: Bare-metal HVX 1M-context K8V4_G64 & INT8_SYM KV quantize/store kernels (dsp/qsa_attn.c)`): has an uncommitted WIP worktree on branch `perf/c3-hvx-qsa-k8v4-int8-kv-quant-store`, and is a **direct duplicate of Issue `#51` (PR `#52`) and Issue `#65` (PR `#66`)**. Two clean fixes from `#81`'s WIP (direct `v_center` streaming eliminating `#52`'s `2 KiB` stack buffer + `vand` nibble mask) were ported onto winning PR `#52` in `arm19_w2_full_v81.so`, while `#81`'s 16-div scalar path, post-RNE int32 wraparound bug, and missing BF16 support were discarded.
2. **Severe Independent-Branch Duplication (`10` Overlap Families):** Because all 40 PRs branched independently from `1ff9cfc8`, they created **8 hard linker/C symbol collisions** (`PR_AUDIT_STATIC_ALL40.md`) and **10 functional overlap clusters** — resulting in `22` full-PR integrations (`4` in `q4-npu-v40`, `13` in `arm18`, `5` in `arm19`), `8` surgical cherry-picks (`2` in `v40`, `2` in `arm18`, `4` in `arm19`, rescuing unique orthogonal gems), and `10` PR closures (`5` superseded, `4` rejected, `1` deferred).
3. **Massive Roadmap Skew & Mis-Tagging (`24 / 38` Milestones Have ZERO GitHub Issues):** All 41 issues concentrated on just `14` of `38` milestones (mostly Phases `A4`, `B1–B5`, `C1–C7`, plus partial `D2`/`E6`), leaving **`24` milestones (`A1–A3, A5, B3 [true HMX FITQ/FNT-i8 prefill], D1, D3–D5, E1–E5, E7, F1–F5, G1–G4`) completely untouched**. Several issue titles also mis-tagged roadmap IDs (e.g., `#19/#77/#81` tagged QSA HVX kernels as `B1`, `#29` tagged FP16 FlashAttention as `B3`, and `#69/#79` tagged Host Tier-2 MoE `tier2_neon.c` as `B4-cpu`).
4. **Local Post-`1ff9cfc8` & Harmony v4 (`FITQ v1.0.4`) Supersession:**
   - Base `1ff9cfc8` **already included** our `arm17_fitq_v81.so` FastRPC stack fix (`q4_fitq_scratch_t` + `fitq_copy_section_safe`), so none of the FITQ PRs conflicted with `arm17`.
   - Locally, `q4-npu-v40` (Host Wave 1: `6` PRs) and `arm18_w1_core_v81.so` (DSP Wave 1: `15` PRs) are now **built and verified**, and `arm19_w2_full_v81.so` (DSP Wave 2: `9` PRs + `#81`'s fixes) is integrating the remaining approved kernels.
   - Under Harmony v4 (`Morrowmake/fitq v1.0.4` + Gate D 8-octile RCO, `~10.0 GiB` 100%-RAM-fit), legacy `W2_G64`/`W3_G64` kernels (`#67/#68`, `#71/#72`, `#75/#76` W2/W3) apply only to legacy `A_iq_v2`/`B_safe` packs (`#76`'s `W6_G64 K=512` IS hot on `V4` 40L `shared_expert.down_proj`, and `#72`'s `--strict-qf32-phi` fix is universally critical), while `FNT-i8` (`#39/#40`, `#43/#44`) accelerates active `V3_*`/`V35_*` packs and Host Tier-2 (`#33/#34`, `#47/#48`, `#69/#70`, `#79/#80`) accelerates opt-in overflow/`trio` modes.

---

## 1. Complete 41-Issue Master Mapping Table (`#1..#81`)

| Issue | Paired PR | Claimed Tag | True `ROADMAP.md` ID(s) | Cluster | Overlap Family | Disposition (Synced w/ `PR_DISPOSITION_MASTER_40.md`) |
|---:|---:|---|---|---|---|---|
| **#1** | `#2` | `C4` | `C4`, `NG-ISA-01` | D (W0) | GDN/QSA/MoE Sigmoid & SiLU | **Close on release** (`INTEGRATED-arm18`, drop `ROADMAP.md` hunk) |
| **#3** | `#4` | `A4` | `A4` | A | FITQ v4 (`t4` — orthogonal to `#17`) | **Close on release** (`INTEGRATED-arm18` as-is) |
| **#5** | `#6` | `bug` / `NG-ISA-01` | `C3` / `NG-ISA-01` | D (W0) | **F1:** NG-ISA-01 & Q8 Quantizers | **Close on release** (`CHERRY-PICKED` `build_dsp.sh` into `arm18`; C fixes superseded by `#50`+`#2`) |
| **#7** | `#8` | `C1` | `C1` (+ `D2` B=8) | B | **F6:** TILE32 GEMV (`Q8/W4/W6` `K=2K·N`) | **Close on release** (`INTEGRATED-arm18` + `nb2k=2` test) |
| **#9** | `#10` | `B2` | `B2` | C | HMX W8A8 (unique) | **Close on release** (`INTEGRATED-arm18` after `epilogue_rowpair` rewrite) |
| **#11** | `#12` | `B4-cpu` | `B4` (CPU step) | F | **F8:** Host Vision `vision_enc.c` | **Close on release** (`INTEGRATED-v40` + 3 fixups) |
| **#13** | `#14` | `B5/C1` | `B5`, `C1` | E-2 | **F4:** GDN Recurrence & WY Quant | **Close on release** (`INTEGRATED-arm19` + 2 `quant_f16` guards) |
| **#15** | `#16` | `C2/C3` | `C2`, `C3` | A | **F1/FITQ:** FWHT + `quant_i8_sum` + SwiGLU | **Close on release** (`INTEGRATED-arm18` + 3 fixups, `-2,808 B` stack) |
| **#17** | `#18` | `A4-t2` | `A4` | A | FITQ v4 (`t2` — orthogonal to `#3`) | **Close on release** (`INTEGRATED-arm18` as-is) |
| **#19** | `#20` | `B1` *(mis-tag)* | `C3`, `E6` | E-1 | **F2/F3:** QSA GQA-8 / Gate / KV / Idx4 | **Close as superseded** (`SUPERSEDED` by `#46` + `#54` + `#52`; FP16 bug) |
| **#21** | `#22` | `C3/B5` | `C3`, `B5` | E-2 | **F4:** GDN Conv1d / RMSNorm / L2 / HC | **Close on release** (`CHERRY-PICKED` `conv1d4_silu` into `arm19`; rest superseded by `#32`+`#2`) |
| **#23** | `#24` | `C3/B1-DFlash2` *(mis-tag)* | `C3`, `D2` | E-2 | **F5:** DFlash2 SWA / RoPE / SwiGLU | **Close on release** (`CHERRY-PICKED` non-FTZ GQA-8 SWA into `arm19`; RoPE->`#42`, SwiGLU->`#2`) |
| **#25** | `#26` | `C3/C5/C6` | `A4`/`C3`, `C5` *(dropped)*, `C6` *(absent)* | A | FITQ Epilogue + HC + DMA Ring | **Close on release** (`CHERRY-PICKED` `epilogue_512` + `hc_write4` into `arm18`; `C5` stays on `ROADMAP.md`) |
| **#27** | `#28` | `B1/C3/NG-ISA-01` | `B1`, `C3` | C | **F1:** Q8_G64 + Async HMX Queue | **Close & defer `B1` to `ROADMAP.md`** (`REJECTED`: `Q8_G64` done via `#50`; `B1` unwired/unsafe) |
| **#29** | `#30` | `B3` *(mis-tag; QSA FA)* | `E6` / QSA Prefill *(off-B3)* | C | Deep-HMX FP16 FlashAttn (unique) | **Close & defer to Wave 2+** *(or keep open)* (`DEFERRED`: `21.5 KiB` stack crash, FP16 overflow, 0 callers) |
| **#31** | `#32` | `C3` | `C3`, `NG-ISA-02` | D (W0) | **F4/W0:** RMSNorm/L2 & `--strict-qf32-phi` | **Close on release** (`INTEGRATED-arm18` + `d<64/32` guards, harmonized w/ `#72`) |
| **#33** | `#34` | `C1`/Host ARM64 | Host Tier-2 (overflow) | F | **F9:** Host `tier2_neon.c` | **Close on release** (`INTEGRATED-v40` + 3 cleanups) |
| **#35** | `#36` | `B4-cpu` | `B4` (CPU step) | F | **F8:** Host Vision `vision_enc.c` | **Close on release** (`INTEGRATED-v40`, rebased onto `#12` + 27L golden verified) |
| **#37** | `#38` | `C3/NG-ISA-01` | `C3` / `NG-ISA-01` | D (W0) | **F1:** NG-ISA-01 & Q8/FITQ Quantizers | **Close as superseded** (`SUPERSEDED` by `#50` + `#16`; subnormal `-Inf` bug) |
| **#39** | `#40` | `C1/B1` *(B1 mis-tag)* | `C1` | B | **F7:** `TRELLIS32 FNT-i8` (orthogonal to `#43`) | **Close on release** (`INTEGRATED-arm18` as-is) |
| **#41** | `#42` | `C3` | `C3`, `D2` | E-2 | **F5:** NeoX RoPE (`QSA` + `DFlash2`) | **Close on release** (`INTEGRATED-arm19` + `use_ref` & zero-count guards) |
| **#43** | `#44` | `C1` | `C1` | B | **F7:** `TRELLIS32 FNT-i8` (orthogonal to `#39`) | **Close on release** (`INTEGRATED-arm18` as-is) |
| **#45** | `#46` | `C3` | `C3`, `E6` | E-1 | **F3:** QSA GQA-8 Online Step | **Close on release** (`INTEGRATED-arm19` as-is) |
| **#47** | `#48` | `GPU/T2` | `C7` (Tier-2 GPU) | F | **F10:** Adreno 840v2 OpenCL | **Close on release** (`INTEGRATED-v40` + 2-stage fallback & cap bit-0 probe) |
| **#49** | `#50` | `C3/NG-ISA-01` | `C3` / `NG-ISA-01` | D (W0) | **F1:** NG-ISA-01 & Q8 Quantizers (**WINNER**) | **Close on release** (`INTEGRATED-arm18` + `v21=0x04000000` & `k` guards) |
| **#51** | `#52` | `C3` | `C3`, `E6` | E-1 | **F2:** QSA KV Cache Store/Load (**WINNER**) | **Close on release** (`INTEGRATED-arm19` + 4 fixes incl. `#81` `v_center`/mask) |
| **#53** | `#54` | `C3` | `C3`, `E6` | E-1 | **F3:** QSA Idx4 / Gate / Router Softmax (**WINNER**) | **Close on release** (`INTEGRATED-arm19` + `+Inf` softmax fix) |
| **#55** | `#56` | `C3` | `C3`, `B5`, `D2` | E-2 | **F4/F5:** GDN Conv1d/Gate + DF2 SwiGLU | **Close as superseded** (`SUPERSEDED` by `#22` + `#2`) |
| **#57** | `#58` | `C3/B2` *(B2 mis-tag)* | `C3`, `B5` | E-2 | **F4:** GDN `quant_f16` + WY FP16 Epilogues | **Close & defer WY** (`REJECTED`: `quant_f16` done via `#14`; 4 `NG-ISA-11b` FTZ + 6 `--ref-c` breaks) |
| **#59** | `#60` | `C3` | `C3`, `D2` | E-2 | **F5:** DFlash2 SWA + Unique Dynamic Conv2 | **Close on release** (`CHERRY-PICKED` `df_conv2` into `arm19`; SWA dropped for `NG-ISA-11b` FTZ) |
| **#61** | `#62` | `C3` | `C3`, `E6` | E-1 | **F3:** QSA Gate/Softmax + Unique PLE/Argmax | **Close on release** (`CHERRY-PICKED` PLE conv4 + argmax [`±0.0f` fix] into `arm19`; rest -> `#54`) |
| **#63** | `#64` | `Vision Phase-2` | `B4` (CPU), `C7` (GPU) | F | **F8/F10:** Vision `i8mm` + Adreno OpenCL | **Close as superseded/rejected** (`REJECTED`: CPU superseded by `#12`+`#36`; OpenCL `ext[2048]` bug + 440 allocs) |
| **#65** | `#66` | `C3/NG-ISA-01` | `C3` / `NG-ISA-01`, `E6` | D (W0) | **F1/F2:** Q8 Quant + KV Store | **Close as rejected/superseded** (`REJECTED`: Q8->`#50`, KV->`#52`; `NG-ISA-11b` FTZ bug zeroes KV!) |
| **#67** | `#68` | `C1/NG-ISA-01` | `C1` / `NG-ISA-01` | B | **F1/F6:** TILE32 `W2/W3` 1-row + MoE SwiGLU | **Close as superseded** (`SUPERSEDED` by `#2` + `#72` + `#76`) |
| **#69** | `#70` | `B4-cpu` *(mis-tag)* | Host Tier-2 (overflow) | F | **F9:** Host `tier2_neon.c` | **Close on release** (`CHERRY-PICKED` SwiGLU + radix-4 FWHT into `v40`; `i8mm` -> `#34`) |
| **#71** | `#72` | `C1/NG-ISA-02` | `C1`, `NG-ISA-02` | B | **F6/W0:** TILE32 `W2/W3` 4-row + `--strict-qf32-phi` | **Close on release** (`INTEGRATED-arm18`, pre-join `qf32->sf` adopted over `#32`) |
| **#73** | `#74` | `C1` | `C1` | B | **F6:** TILE32 `W4_G64` `K=256/512` 32-row | **Close on release** (`INTEGRATED-arm18` as-is) |
| **#75** | `#76` | `C1` | `C1` | B | **F6:** TILE32 `W2/W3/W6_G64` `K=512` 32-row | **Close on release** (`INTEGRATED-arm18`, deduped `sim_f16_to_f32_exact`) |
| **#77** | `#78` | `C3/B1` *(B1 mis-tag)* | `C3`, `E6` | E-1 | **F2/F3:** QSA BF16 KV + Gate-Sigmoid | **Close as duplicate** (`SUPERSEDED` by `#52` + `#54`; breaks `--ref-c`) |
| **#79** | `#80` | `B4-cpu` *(mis-tag)* | Host Tier-2 (overflow) | F | **F9:** Host `tier2_neon.c` | **Close on release** (`CHERRY-PICKED` `W2/W3/W6` + `vld1_s8` onto `#34` in `v40`) |
| **#81** | **NONE** | `C3/B1` *(B1 mis-tag)* | `C3`, `E6` | E-1 | **F2:** QSA K8V4/INT8 KV Store (**ORPHAN!**) | **Close as completed/superseded by `#52`** (`v_center` + nibble mask ported onto `#52` in `arm19`) |

---

## 2. Orphan Issue Analysis (Issues Without a PR)

- **Count:** **1 of 41 Issues** (`Issue #81`, opened `2026-12-11T19:33:34Z`) has **no matching PR `#82`**.
- **Count of PRs without an Issue:** **0 of 40 PRs** (all 40 PRs explicitly cite their paired odd issue `#(N-1)` in their commit message).
- **Root Cause & Disposition of Issue `#81`:**
  - Uncommitted work remained in the staging worktree on branch `perf/c3-hvx-qsa-k8v4-int8-kv-quant-store` (`+661/-0` across `hvx_elem_v81.S`, `q4_dsp_internal.h`, `qsa_attn.c`, `test_kernels_sim.c`).
  - Independent audit (`#337`) confirmed `#81` is functionally a **direct duplicate of Issue `#51` (PR `#52`) and Issue `#65` (PR `#66`)**, with two improvements over `#52` (direct `v_center` streaming removing `2 KiB` `vc_tmp[512]` on stack, and `vand(..., 0xF0F0F0F0)` nibble masking) alongside four regressions (16 scalar FP divides/token, post-RNE int32 wraparound bug for inputs `<= -12,582,913.0f`, broken `--ref-c` / `NaN` `amax`, and missing `BF16` store/load).
  - **Resolution:** Port `#81`'s two clean fixes directly onto `#52` in `arm19_w2_full_v81.so`, discard the uncommitted branch, and **close Issue `#81`** crediting both `#52` and `#81`.

---

## 3. The `10` Duplicate & Overlapping Issue Clusters (With Orthogonal Gems Rescued)

| # | Overlap Family | Issues (PRs) | Hard Symbol Collisions | Winner(s) | Orthogonal Sub-Features Rescued via Cherry-Pick |
|---:|---|---|---|---|---|
| **F1** | NG-ISA-01 & `Q8_G64`/`G512` Quantizers | `#5(#6)`, `#27(#28)`, `#37(#38)`, `#49(#50)`, `#65(#66)`, `#67(#68)` | `q4_hvx_quant_q8_g64_v81` (4-way); `q4_hvx_quant_q8_g512_pack_v81` (3-way) | **`#50`** + **`#2`** | **`#6`:** unique `dsp/build_dsp.sh` full-`.so` NG-ISA-01 gate (`vmax\|vmin`). |
| **F2** | QSA 1M-Ctx KV Store/Load (`K8V4`/`INT8`/`BF16`) | `#19(#20)`, `#51(#52)`, `#65(#66)`, `#77(#78)`, **`#81(no PR)`** | `dsp/qsa_attn.c` `qsa_kv_store` / `qsa_kv_load_head` | **`#52`** | **`#81` WIP:** direct `v_center` arg (`-2 KiB` stack) + `vand` nibble mask ported onto `#52`. |
| **F3** | QSA GQA-8 / Gate-Sigmoid / 4h Indexer / MoE Softmax | `#19(#20)`, `#45(#46)`, `#53(#54)`, `#61(#62)`, `#77(#78)` | `q4_hvx_softmax_f32_v81` (`#54` vs `#62`) | **`#46`** + **`#54`** | **`#62`:** orthogonal PLE Layer-1 `conv4+SiLU+Res` (`16.5×`) & vocab `argmax` (`28.1×`, w/ `±0.0f` fix). |
| **F4** | GDN / DeltaNet Recurrence, Conv1d, Norms & WY | `#13(#14)`, `#21(#22)`, `#31(#32)`, `#55(#56)`, `#57(#58)` | `q4_hvx_quant_f32_to_f16_scaled_v81` (`#14` vs `#58`) | **`#14`** + **`#32`** + **`#2`** | **`#22`:** fused `q4_hvx_conv1d4_silu_f32_v81` (`1.95×` faster than `#56`). |
| **F5** | DFlash2 SWA, NeoX RoPE, SwiGLU & Dynamic Conv2 | `#23(#24)`, `#41(#42)`, `#55(#56)`, `#59(#60)` | `q4_rope_neox_f32` (`#24` vs `#42`); `q4_hvx_swiglu_inplace_f32_v81` (`#24` vs `#56`) | **`#42`** + **`#2`** | **`#24`:** non-FTZ Sterbenz `d=128` GQA-8 SWA (`1.24×` > `#60`). **`#60`:** unique `q4_hvx_df_conv2_f32_v81`. |
| **F6** | `TILE32` `W2/W3/W4/W6/Q8` GEMV (`K=256..12K`) | `#7(#8)`, `#67(#68)`, `#71(#72)`, `#73(#74)`, `#75(#76)` | `sim_f16_to_f32_exact` (`#74` vs `#76`); `q4_matmul.c` dispatch | **`#8` + `#74` + `#76` + `#72`** | Orthogonal `(qtype × K × batch_k)` grid; `#72`'s pre-join `qf32->sf` superseded `#32` on `dot_f32`/`sum_sq`; `#68` dropped. |
| **F7** | `TRELLIS32 FNT-i8` Unpack & Dot | `#39(#40)`, `#43(#44)` | *None (100% orthogonal!)* | **`#44` + `#40`** | Compose directly (`#44` quad hash/unpack + `#40` 2-pkt/m4 dot). |
| **F8** | Host Vision `src/vision_enc.c` (`i8mm` / NEON / CL) | `#11(#12)`, `#35(#36)`, `#63(#64)` | `vis_dot_q8_0_i8mm_4x4` (`#12` vs `#64`) | **`#12` + `#36`** | `#12` (`i8mm` + pool) + `#36` (NEON attn/LN/GELU) compose cleanly in `v40`; `#64` rejected. |
| **F9** | Host Tier-2 MoE `src/tier2_neon.c` (`i8mm` / NEON) | `#33(#34)`, `#69(#70)`, `#79(#80)` | `t2_dot64_reg_i8mm_2x2` (`#70` vs `#80`); `T2_FNTI8_*_BODY` (`#34` vs `#80`) | **`#34`** | **`#70`:** NEON `t2_swiglu_inplace` + radix-4 FWHT. **`#80`:** `W2/W3/W6` `M>=2` + `vld1_s8` FNT-i8. |
| **F10** | Adreno 840v2 OpenCL (`tier2_gpu_cl.c` / `vision_enc.c`) | `#47(#48)`, `#63(#64)` | *Disjoint files* | **`#48`** | `#48` integrated in `v40` (2-stage fallback + cap bit-0 probe); `#64` OpenCL rejected (`ext[2048]` bug + 440 buffer copies). |

---

## 4. Local Post-`1ff9cfc8` & Harmony v4 (`FITQ v1.0.4`) Supersession Audit

1. **Local `arm17_fitq_v81.so` Stack Fix Already in `1ff9cfc8`:** Verified byte-for-byte that base `1ff9cfc8` already contained our `arm17` `q4_fitq_scratch_t` + `fitq_copy_section_safe` FastRPC stack fix. Consequently, Cluster A FITQ PRs (`#4, #16, #18, #26[split]`) stacked directly on `arm17` — and `#16` (`2,816 B -> 8 B`) + `#26` (`2,176 B -> 0 B`) pushed `q4_fitq_ops.o` max stack down to **`768 B`** in `arm18_w1_core_v81.so`!
2. **Local Integration Status (`30` PRs + `#81` Landed / In-Flight):**
   - `src/build/q4-npu-v40` (`#345`, **LIVE-VERIFIED**): `#12, #34, #36, #48` + cherry-picks `#70, #80` (`6` PRs).
   - `dsp/build/arm18_w1_core_v81.so` (`#349`, **BUILT, 6/6 GATES PASS**): `#2, #4, #8, #10, #16, #18, #32, #40, #44, #50, #72, #74, #76` + cherry-picks `#6, #26` (`15` PRs).
   - `dsp/build/arm19_w2_full_v81.so` (`#350`, **QUEUED/IN-FLIGHT**): `#14, #42, #46, #52, #54` + cherry-picks `#22, #24, #60, #62` + `#81`'s 2 fixes (`9` PRs + `#81`).
3. **Harmony v4 (`Morrowmake/fitq v1.0.4` + Gate D RCO, `~10.0 GiB` 100%-RAM-Fit) Relevance Matrix:**
   - **Directly Critical to `V4_fitq`:** `#18` (`FITQ t2`), `#4` (`FITQ t4`), `#16` (`FWHT-512` + fused `SwiGLU+FWHT+quant`), `#26` (`epilogue_512` + `hc_write4`), `#2` (sigmoid/SiLU), `#32` (RMSNorm/L2), `#50` (`Q8_G64`), `#8` (`Q8/W4/W6` `B>=2` + `DFlash2 B=8`), `#76` (`W6 K=512` `40L` `shared_expert.down_proj`), `#10` (HMX W8A8 prefill), `#14`/`#22`/`#24`/`#42`/`#46`/`#52`/`#54`/`#60`/`#62` (GDN/QSA/KV/RoPE/DFlash2/PLE/argmax), `#12`/`#36` (27L Vision).
   - **Active on `V3_*`/`V35_*` & `W4_max_v2` (Still Shipped/Benchmarked, Not Used by `V4_fitq` Routed Experts):** `#44` + `#40` (`TRELLIS32 FNT-i8` routed experts), `#74` (`W4_G64 K=256/512` `W4_max_v2` & `blk.40` MTP), `#34`/`#70`/`#80`/`#48` (Host Tier-2 overflow/`trio` paths — unused on 100%-RAM `dma40` `V4_fitq`, valuable for 12 GB phones and `V3_max_17g`).
   - **Legacy-Only Formats Superseded by V3/V4:** `W2_G64` and `W3_G64` paths in `#68` (closed), `#72` (kept for `--strict-qf32-phi` fix + legacy `A_iq_v2`/`B_safe` parity), and `#76` (`W2/W3` kept alongside hot `W6`).
   - **Roadmap `A2`/`A3` Superseded Locally:** Our 24 old `v1.0.1` checkpoints (`out_ram95g/`) are superseded by the new `Morrowmake/fitq v1.0.4` (`5c79229ec6`) + Gate D 8-octile RCO pipeline (`hw_quant/v4/colab_v4_v104_driver.py`, `rco_fitq_gate.py`, `#348`).

---

## 5. Complete `ROADMAP.md` (`38` Milestones, `A1–G4`) Coverage Matrix

| ID | Milestone Summary (`ROADMAP.md`) | Mapped GitHub Issues (PRs) | Coverage Status |
|---|---|---|---|
| **A1** | Verify `arm17_fitq_v81.so` on live `SM8850` | *None* | **Untracked in GitHub Issues** *(superseded by `arm18`/`arm19` live A/B)* |
| **A2** | Finish `V4_fitq_ram95g` encode + true-BF16 KLD | *None* | **Untracked** *(upgraded locally to `Morrowmake/fitq v1.0.4` + Gate D RCO)* |
| **A3** | Splice & evaluate dual `v4` `.q4rm` packs | *None* | **Untracked** *(toolchain updated in `hw_quant/v4/merge_v4_fitq_q4rm.py`)* |
| **A4** | Post-silicon `FITQ` kernel tuning (`arm18`) | `#3(#4)`, `#17(#18)`, `#25(#26)` | **WELL COVERED** (`arm18` landed `t2`/`t4`/`epilogue_512`; `l2fetch`/8×1 split-K post-silicon remains) |
| **A5** | Optional mixed-rate `v4` tiers (`t2p5`/`t3`/`ram90g`) | *None* | **Untracked** *(gated by Gate C on Blackwell)* |
| **B1** | Dedicated asynchronous `hmx-queue` QuRT thread | `#27(#28)` *(rejected)* *(note `#19,#39,#77,#81` mis-tagged `B1`)* | **OPEN / UNDELIVERED** (`#28` rejected for 5 silicon hazards) |
| **B2** | Hardware-direct `W8A8` dynamic shift & zero-point bias | `#9(#10)` *(note `#57` mis-tagged `B2`)* | **COVERED** (`#10` integrated in `arm18` after `epilogue_rowpair` fix) |
| **B3** | INT8 Deep-HMX tiled `FITQ`/`FNT-i8` prompt prefill | *None* *(note `#29(#30)` mis-tagged `B3` for FP16 FlashAttn!)* | **Untracked / UNDELIVERED** |
| **B4** | 27L `Q8_0` Vision Tower on INT8 Deep-HMX (+ CPU step) | `#11(#12)`, `#35(#36)`, `#63(#64)` *(note `#69,#79` mis-tagged `B4-cpu`)* | **PARTIAL** (CPU stepping-stone done in `v40`; INT8 Deep-HMX Vision offload still open) |
| **B5** | Chunked HMX Gated DeltaNet (GDN) prefill | `#13(#14)`, `#21(#22)`, `#55(#56)`, `#57(#58)` | **PARTIAL** (`#14` + `#22` in `arm19`; non-FTZ WY epilogues & 2-group HMX ping-pong remain) |
| **C1** | Dedicated `K=2` & `K=4` lockstep trunk kernels | `#7(#8)`, `#13(#14)`, `#39(#40)`, `#43(#44)`, `#67(#68)`, `#71(#72)`, `#73(#74)`, `#75(#76)` | **WELL COVERED** (`#8, #40, #44, #72, #74, #76` in `arm18`; `#14` in `arm19`) |
| **C2** | Fused `gate+up+SwiGLU+FWHT-512+quant_i8_sum` & combine | `#15(#16)` | **COVERED** (`#16` integrated in `arm18`) |
| **C3** | Online `RMSNorm + FWHT + int8 quant` & HVX elementwise | `#5(#6)`, `#15(#16)`, `#19..#27`, `#31(#32)`, `#37(#38)`, `#41(#42)`, `#45(#46)`, `#49..#66`, `#77(#78)`, `#81` | **HEAVILY COVERED** (Wave 0 `#6/#32/#50` + `#16/#26` in `arm18`; E-1/E-2 in `arm19`) |
| **C4** | Parallel factored 2-step NR HVX sigmoid | `#1(#2)` | **COVERED** (`#2` integrated in `arm18`) |
| **C5** | Dummy-push pointer-recycling `dma-pipeline` & `dmpoll` | `#25(#26)` *(DMA ring dropped)* | **OPEN / UNDELIVERED** (`#26`'s `dma_engine.c` dropped for 4 silicon bugs) |
| **C6** | Small-K batched HVX GEMM, `32×64` GLU & `-Wl,-Bsymbolic` | `#25(#26)` *(title only; not in diff)* | **OPEN / UNDELIVERED** |
| **C7** | Tiled FP16 `32×32` motif-routed Adreno 840v2 OpenCL | `#47(#48)`, `#63(#64)` | **PARTIAL** (`#48` Tier-2 GPU DP4A/LDS in `v40`; persistent Vision OpenCL still open) |
| **D1** | 100%-RAM resident `FITQ t2` `blk.40` MTP + `HybridSpec` | *None* | **Untracked** (blocked on `A2`/`A3` v4 pack) |
| **D2** | Accelerate `DFlash2` block-diffusion drafting | `#23(#24)`, `#41(#42)`, `#55(#56)`, `#59(#60)` *(+ `#7(#8)` W4 k4)* | **PARTIAL** (HVX RoPE/SWA/Conv2/W4-k4 landed; HMX prefill & live `809 ms` drop pending) |
| **D3** | Chained `SAM` suffix lookup → `MTP` / `DFlash2` tuning | *None* | **Untracked** |
| **D4** | MoE unique-expert-budgeted tree verify & new drafters | *None* | **Untracked** |
| **D5** | Opt-in lossy expert deferral / skip ranking | *None* | **Untracked** |
| **E1** | `LAYER_MAJOR` Layer `L+1` async bulk prefetch | *None* | **Untracked** |
| **E2** | Multi-turn dual recurrent prefix checkpoints + UFS ring | *None* | **Untracked** |
| **E3** | Zero-copy direct-into-slot parallel cold-miss `O_DIRECT` | *None* | **Untracked** |
| **E4** | Margin-gated `EXPERT_FORECAST <= 2` + async `embed_tokens` | *None* | **Untracked** *(Host Wave 2 `#351` auditing `O_DIRECT` `embed_tokens`)* |
| **E5** | Fast-start lazy preload, `oom_score_adj=900` & suspend | *None* | **Untracked** |
| **E6** | Long-context (`32K–1M`) QSA sparse indexer & KV probe | `#19(#20)`, `#45(#46)`, `#51(#52)`, `#53(#54)`, `#61(#62)`, `#65(#66)`, `#77(#78)`, `#81` | **PARTIAL** (4h indexer, GQA-8, K8V4/INT8/BF16 KV landed in `arm19`; `32×64` tiled lightning indexer & BasinKV probe remain) |
| **E7** | Verification, telemetry & minor code hygiene | *None* | **Untracked** *(`deltanet_hmx.c:569` warning opportunistically fixed in `arm18`)* |
| **F1** | Block-streamed `~61 MiB` ping-pong 27L ViT staging | *None* | **Untracked** |
| **F2** | Embedded `127.0.0.1:8080` Web UI upgrades | *None* | **Untracked** |
| **F3** | Optional compact Engram (`FP8`/`IQ4_NL`) & `int8row` embed | *None* | **Untracked** |
| **F4** | Multi-image & short-video clip streaming (`3D M-RoPE`) | *None* | **Untracked** |
| **F5** | Continuous batching (optional multi-client server mode) | *None* | **Untracked** |
| **G1** | Formal plugged-in `A → B → A` CCC stamp & `README.md` | *None* | **Untracked** |
| **G2** | Companion Hugging Face publication | *None* | **Untracked** (`HELD — MAINTAINER GATE`) |
| **G3** | Active-cooled overclock & thermal-ceiling sweep | *None* | **Untracked** (`HELD — AFTER STOCK BASELINES`) |
| **G4** | Snapdragon multi-SoC & multi-RAM portability | *None* | **Untracked** |

---

## 6. Actionable GitHub Maintenance Summary (Zero Mutations Taken)

- **After `arm19_w2_full_v81.so` passes live SM8850 verification and the unified release commit is pushed:**
  1. **Close `30` issues as Resolved** (`#1, #3, #5, #7, #9, #11, #13, #15, #17, #21, #23, #25, #31, #33, #35, #39, #41, #43, #45, #47, #49, #51, #53, #59, #61, #69, #71, #73, #75, #79`) using the vetted 2-line comments in [`PR_DISPOSITION_MASTER_40.md`](./PR_DISPOSITION_MASTER_40.md).
  2. **Close `8` issues as Duplicate / Superseded** (`#19, #37, #55, #63, #65, #67, #77, #81`), explicitly crediting `#81`'s `v_center` + nibble-mask fixes ported onto `#52`.
  3. **Close & defer to `ROADMAP.md` (or keep open/re-scoped) `3` issues** (`#27` -> `B1` async HMX queue, `#29` -> Wave 2+ FP16 FlashAttn, `#57` -> optional non-FTZ WY epilogues).
  4. **Optional clean Roadmap tracking:** If maintainers want GitHub Issue parity with `ROADMAP.md`, open clean, deduplicated milestone issues for the highest-leverage untouched P0/P1 items (`A2/A3` FITQ `v1.0.4` + Gate D RCO, `B1` safe async HMX queue, `B3` INT8 Deep-HMX FITQ/FNT-i8 prefill, `B4` Vision Deep-HMX, `C5` dummy-push DMA ring, `D1` 100%-RAM `FITQ` MTP + `HybridSpec`, `E2` multi-turn prefix ring, `E4` `O_DIRECT` `embed_tokens`, `F1` 61 MiB ViT streaming, `G1` formal `A->B->A` CCC stamp).
