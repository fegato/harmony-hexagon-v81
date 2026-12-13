<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Harmony Contributors
-->

# Wave-11B/C Engineering Specification: Tier-S Blind-Spot Accelerators (`BS-S1..S5`, `BS-A1..A2`)

**Status:** Code-Grounded Implementation Spec (`0` TBDs; anchored to live `SM8850` Gate V1–V5 & source line inspection)  
**Scope:** (1) Day-0 Android APK wiring (`BS-S1` `Q4PC` prefix cache, `BS-A1` `:engine` `ADPF`, `BS-S4`/`BS-A2` Top-16 / `SAM` / `.q4sc` overlay), (2) Wave-11B Hexagon NPU Tier-S prefill kernels (`BS-S2` QSA FlashAttention, `BS-S3` chained `W8A8` `U8×S8` HMX dense prefill), and (3) Wave-11C decode acceleration (`BS-S5` zero-bubble concurrent `W4` DFlash2 on Adreno 840 Vulkan `178.05 GB/s` HPM).

---

## 1. Day-0 Android APK Wiring (`BS-S1`, `BS-A1`, `BS-S4` / `BS-A2`)

### 1.1 `BS-S1` — Whole-State `Q4PC` Prefix Cache (`10×–30×` Multi-Turn & Hermes TTFT: `5–15 s → < 100 ms`)

#### Critical Code-Verified Blocker Found in `src/fastrpc_bridge.c:4832, 4943`
Simply setting `ecfg.prefix_cache_dir` in `src/android_jni.c` is **NOT sufficient** on live Hexagon `v81`/`v79`! Direct inspection of `src/fastrpc_bridge.c:4832–4836` and `4943` reveals:
- `q4_engine_export_state()` (`fastrpc_bridge.c:4832`) and `q4_engine_import_state()` (`fastrpc_bridge.c:4943`) **both hard-return `-1`** when `eng->dsp_ring_active == true` because Hexagon keeps `Q4_RGN_KV_CACHE`, `Q4_RGN_GDN_STATE`, and `Q4_RGN_PLE_STAGING` in non-snooped DSP L2 write-back cache!

#### Exact End-to-End Implementation Plan (`~130` LOC Total, `0` ABI Struct-Size Break)
1. **DSP Cache-Sync Hook (`dsp/q4_dsp_main.c`, `~35` LOC — additive `Q4_OP_SYNC_STATE = 15`, or `Q4_OP_STATE_SAVE`/`RESTORE` with `checkpoint_slot == 0xFFFFFFFFu`):**
   - **Export (`dir = 0`, DSP → Host):** Flush DSP L2 write-back lines via `qurt_mem_cache_clean(vaddr, bytes, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE)` across:
     - Active `Q4_RGN_KV_CACHE` slices (`10` trunk + `1` MTP layers × `seq_len` tokens + `qsa_k_idx` `[10, (seq_len+3)/4, 128]` + `qsa_k_idx_pending` `[10, 4, 128]`),
     - `Q4_RGN_GDN_STATE` (`gdn_s` `60 MiB`, `gdn_conv` `2.81 MiB`, `r_trunk_save`, `df_kv_ring` `10.08 MiB`, `df_ring_tag`),
     - `Q4_RGN_PLE_STAGING` (`ple_conv_hist` `288 KiB`).
     - Mirror `ctx->state.{seq_len, mtp_seq_len, df_ctx_len, df_epoch}` into uncached `ring->state`.
   - **Import (`dir = 1`, Host → DSP):** Invalidate DSP L2 lines via `QURT_MEM_CACHE_INVALIDATE` across the same regions after host populates the `rpcmem` slabs, then restore `ctx->state.{seq_len, mtp_seq_len, df_ctx_len, df_epoch}` and `ctx->df_ring_tags` cleanly.
2. **Host Bridge (`src/fastrpc_bridge.c:4832–5005`, `~70` LOC):**
   - Replace the `if (eng->dsp_ring_active) return -1;` early exit with: (a) send `Q4_OP_SYNC_STATE(dir=0)`, `DMA_BUF_IOCTL_SYNC(START|READ)`, pack `q4_prefix_state_t` using the exact same `href_active` serializer (`fastrpc_bridge.c:4840–4926`) PLUS append `qsa_k_idx` + `qsa_k_idx_pending` in `aux_data` when `seq_len > 2048`; (b) on import, write `rpcmem` slabs, `DMA_BUF_IOCTL_SYNC(END|WRITE)`, send `Q4_OP_SYNC_STATE(dir=1)`.
   - **`4KVP` `1M` Paged KV & `DFlash2` Compatibility Guards:**
     - Guard **`sl <= eng->res_ctx_len`** (`<= 14,336` active ring tokens, i.e., `kv_spill` has `0` evicted cold pages): covers `100%` of system prompts, Hermes tool schemas, and multi-turn chat pre-`<think>` anchors (`prefix_cache.c:107–133`) with zero `kv_spill` desync! Above `res_ctx_len`, skip `.q4pc` save gracefully (no error).
     - `DFlash2` ring (`df_kv_ring` `10.08 MiB` + `df_ring_tags` `16.1 KiB`) is ALREADY serialized inside `out_state->aux_data` (`fastrpc_bridge.c:4902–4925`), and `q4_prefix_apply_moe_fp()` (`fastrpc_bridge.c:4140`) already keys `.q4pc` files by `(model_sha256, moe_top_k, moe_norm_cal)` — zero stale cross-routing hits!
3. **Android JNI & Service (`src/android_jni.c:39–67, 223–262` + `HarmonyEngineService.kt`, `~25` LOC):**
   - Derive `<noBackupFilesDir>/prefix_cache` (via `HarmonyEngineService.kt` or sibling dir next to `ocfg.model_path` with `mkdir(..., 0700)`), check `statvfs()` free space (`>= 1.5 GiB` free required, else disable prefix cache cleanly without failing startup!).
   - Pass `ecfg.prefix_cache_dir = ocfg.prefix_cache_dir` (`fastrpc_bridge.c:4120` already opens `q4_prefix_cache_open_ex` with bounded LRU!). Reduce `max_entries` from `32u` → **`8u`** on Android (`~68–180 MiB` per `.q4pc` → bounded `<= 1.0 GiB` disk budget; auto-evict oldest on write, unlink orphan `.tmp` files on startup).
   - **Rule #1 Gate:** Multi-turn chat + Hermes tool-loop on live `SM8850` APK confirms Turn-2+ TTFT `< 100 ms` (`>= 10×` faster than full prefill) and **`100%` greedy token-ID match** vs cold prefill (`0` divergence with `DFlash2` ON and `max_context = 1048576`).

---

### 1.2 `BS-A1` — Android 16 `ADPF` (`APerformanceHint`) CPU+GPU Session in `:engine`

#### Problem & Exact Reusable Implementation (`~65` LOC, `0` Extra `DT_NEEDED`)
`src/vision_enc.c:2104–2167` proved `dlopen("libandroid.so")` `APerformanceHint` delivers `5.7×–9.02×` faster Oryon execution by lifting `uclamp_min` out of cold-idle EAS cores. Yet `:engine` (`src/android_jni.c` / `src/fastrpc_bridge.c`) creates **zero** `APerformanceHintSession`, leaving background **Hermes / Termux `:8080/v1`** inference exposed to Android 16 Doze/background little-core throttling!

- **Extract Shared Utility `src/adpf_hint.h` + `src/adpf_hint.c` (`#ifdef __ANDROID__`):**
  1. Reuse `vision_enc.c:2112–2142`'s exact runtime `dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL)` symbol loader (`APerformanceHint_getManager`, `_createSession`, `_closeSession`, `_reportActualWorkDuration`, `_getPreferredUpdateRateNanos`, `_setPreferPowerEfficiency`, `_notifyWorkloadIncrease`) — **`0` `libandroid.so` `DT_NEEDED` entry** in `libharmony_engine.so` (preserves `5` public NDK `NEEDED` audit!).
  2. Collect Linux TIDs (`(int32_t)syscall(SYS_gettid)`) of: (a) the `http_server` / inference driver thread (`android_jni.c:126`), (b) Engram `O_DIRECT` I/O pool threads (`engram_ufs.c`), and (c) Tier-2 Vulkan submission thread (`tier2_gpu_vk.c`) (`<= 12` TIDs total).
  3. **Active Turn Lifecycle:** At turn start (`q4_http_serve` / `q4_engine_step` wake from idle), call `setPreferPowerEfficiency(sess, false)` + `notifyWorkloadIncrease(sess, true, has_vulkan_gpu, "q4_eng")` + initial overrun report (`target_ns = 4_000_000LL` `4 ms`, report `16 ms`). Rate-limit per-chunk reports to `adpf_min_interval_ns` (`<= 10 ms`).
  4. **Idle & Thermal Hygiene:** On turn completion / `idle_power_ms` timeout OR Android thermal status `>= 2` (`nativeSetThermalStatus`, `android_jni.c:384`), call **`setPreferPowerEfficiency(sess, true)`** and stop reporting overruns so Doze battery life is `100%` preserved!
- **Rule #1 Gate:** Screen-off / background Hermes `:8080/v1` `P=2000` + `256`-tok decode A/B on Android 16 `SM8850` confirms `<= 5%` drop vs foreground (`0` little-core stall) and `0` extra `DT_NEEDED`.

---

### 1.3 `BS-S4` / `BS-A2` / `BS-A5` — Calibrated Top-16, `SAM` Cascade & `0 ms` `.q4sc` Overlay in APK

| Feature | Existing Engine Code (Already Built!) | Minimal APK / JNI Wiring (`~45` LOC Total) | Mandatory Safety / Rule #1 Guard |
|---|---|---|---|
| **Calibrated Top-16 (`BS-S4`)** | `q4_moe_resolve_routing()` (`fastrpc_bridge.c:1171–1193`) auto-enables `Q4_MOE_CAL_TOKEN_ALPHA` when `moe_top_k != 8`; `q4_moe_ufs_guard_allows()` (`fastrpc_bridge.c:1195`) already checks RAM residency! | Expose optional `moeTopK` (`8` default, `16` toggle in Settings / `StartConfig`) via additive JNI overload or env/JSON config -> `ecfg.moe_top_k`. | **HARD `16 GB` RAM-RESIDENT GATE (`NG-ARCH-ROGDN-UMA`):** Keep `ecfg.allow_ufs_top_k_expand = false`! UI enables Top-16 toggle ONLY when `mem_total_mb >= 14500` AND `100%` of experts fit in RAM (`0` UFS misses; `12 GB` phones stay locked to `top-8`). |
| **`SAM` + Adaptive `MTP` Cascade (`BS-A2`)** | `spec_decode.c:316–383` (`q4_sam_*`) & `cli_main.c:867` (`gp.sam_skip_df2`) already implemented! | In `http_server.c:705` (`hcfg`), default **`sam_skip_df2 = true`** (`sam_max_k = 4`) when `spec_mode == DFLASH2` so repetitive code/JSON/tool outputs skip DFlash2 (`0 ms` draft!) and auto-fallback to `MTP` when `AL_df2 < 1.3` over 16 steps. | Verify `0` accuracy change (SAM verification is `100%` lossless greedy/rejection-sampled!) and `>= 1.15×` speedup on code-edit traces. |
| **`0 ms` `.q4sc` Attention Overlay (`BS-A5`)** | `tools/pack_swift_attn_overlay.py` (`#608`) packs the exact **130 dense attention matrices** (`1,258.125 MiB` `Q8_G64`) for `Swift-Qwen4-35B-A3B` (`-54.2%` thinking tokens, `+7 pp` coding)! | Add optional `ecfg.dense_overlay_path` (`~35` LOC in `fastrpc_bridge.c` dense loader): after loading base `.q4rm` `Q4_RGN_DENSE_TRUNK`, overlay matching `(layer, tid)` tensor slices from `.q4sc` directly into the `rpcmem` trunk slab (`+0 B` RAM, `~350 ms` `O_DIRECT` load, or `0 ms` if pre-mapped!). | Verify `model_fp_sha256` incorporates `.q4sc` SHA-256 (invalidates base `Q4PC` prefix cache automatically!) + run `--verify-diff-against` confirming exact 130-tensor delta before shipping. |

---

## 2. Wave-11B Hexagon NPU Tier-S Accelerators (`BS-S2`, `BS-S3`)

### 2.1 `BS-S2` — Eliminating HVX FP32 QSA Attention (`-3.5 to -4.8 s` on `P=2000`, `2–3×` Larger at `8K–32K`)

#### Root Cause Verified in `dsp/qsa_attn.c:1796–1853`
Inside `qsa_u8_dense_tile_worker()` (`qsa_attn.c:1821–1835`), every `4`-token KV block unpacks `K` (`INT8` in `K8V4`) and `V` (`INT4` in `K8V4`) back to FP32 via `qsa_kv_load_head()`, then computes `Q·K^T` and `P·V` in **pure HVX FP32 loops (`qsa_gqa8_blk4_step`, `0%` HMX!)**. With `10` QSA layers, `16` Q heads (`GQA 8:1` per `kh in {0, 1}`), `d = 256`, `P = 2000` executes `10 × 16 × (2000² / 2) × 256 × 4 FLOPs = 327.7 GFLOP` on HVX FP32 (`~60–80 GFLOPS` effective → **`~4.5–5.5 s`** of `7.5 s` `qsa`!). At `8K` (`5.24 TFLOP`), HVX FP32 blows up to `> 65 s`!

#### Head-to-Head Comparison: Hexagon `v81` HMX FlashAttention vs Wave-11B Adreno 840 Vulkan `coopmat` FA

| Context Regime | `Q·K^T + P·V` FLOPs (10L, GQA `16:2`, `d=256`) | **Path A: Hexagon `v81` HMX FA (`W8A8` `~54 TOPS` / `FP16` `27.4 TFLOPS`)** | **Path B: Adreno `840` Vulkan `coopmat 64×64×16 FP16` (`4.12 TFLOPS`, V5-C)** | Winner & Strategic Choice |
|---|---|---|---|---|
| **`P = 2000` (Dense `<=2048`)** | `327.7 GFLOP` (`K=64/128` chunks) | `~0.15–0.35 s` HMX compute + `~0.25 s` HVX online softmax/K8V4 pack = **`~0.5–0.8 s`** (standalone NPU; `0` host-GPU handoff; works on `SM8750` & `SM8850`!) | `~0.25 s` GPU compute (`4.12 TFLOPS`) + `~0.15 s` KV read — **`100%` hidden behind `a2_hmx(s+1)` in Wave-11B ping-pong (`0.0 s` net wall!)** | **BOTH win!** Ship **Path A (HMX FA)** FIRST (`SM8750` + `SM8850`, zero Wave-11B opcode dep!), then overlap **Path B** in Wave-11B ping-pong! |
| **`P = 8,192` (Sparse Top-512 `R=4` = `2048` KV/q)** | `~1.34 TFLOP` (capped at `2048` active KV/q via Lightning Indexer!) | **`~1.6–2.4 s`** (HMX `32×32` tiles match Union-8 block gather directly in `8 MiB` VTCM!) | **`~1.1–1.5 s`** (`0` net wall when overlapped with `a2_hmx(s+1)`, reading `Q4_RGN_KV_CACHE` ring + Gather Arena zero-copy!) | **Path A** wins solo / `SM8750`; **Path B** wins `SM8850` Wave-11B! |
| **`P = 32,768` (`4KVP` Gather Arena `<=16K` tok)** | `~5.37 TFLOP` (top-512 blocks = `2048` KV/q) | **`~6.4–9.5 s`** (`7×–10×` faster than HVX FP32!) | **`~4.5–6.0 s`** overlapped behind HMX | **Path A** mandatory baseline; **Path B** peak `SM8850`. |

#### Exact Hexagon `v81` HMX FlashAttention Design (`dsp/qsa_attn.c` — Path A, `K >= 32`)
1. **Why `Q·K^T` `U8×S8` + `P·V` `FP16` HMX (Hybrid `W8A8` + `FP16`) Fits `K8V4` Naturally:**
   - **Grouping `8` GQA heads × `4` query tokens = `32` query rows per HMX croton!** Look at Qwen4 QSA geometry: each `kh in {0, 1}` shares `8` Q heads (`h = 0..7`), and `d = 256` (`4 × 64` or `8 × 32`). Stacking **`4` tokens × `8` GQA heads = `32` rows (`M = 32`)** fills **100%** of a single `32×32` HMX croton at `K >= 4` (`100%` utilization even for small chunks `K = 8, 16, 32, 64, 128`!!)!
   - **`Q·K^T` (`32 × 64 × 256` per KV tile of `64` tokens):**
     - Pack `Q[4 tok × 8 heads, 256]` once per `4`-tok tile into `U8` (`u8 >= 1` clamp, `8 KiB` VTCM) + per-row `s_q[32]`.
     - `K` in `K8V4` (`Q4_KV_FMT_K8V4_G64`) is **ALREADY `int8_t` `[256]`** with `4` FP16 group scales (`G=64`)! HVX packs `64` consecutive KV tokens' `K` rows (`64 × 256 = 16 KiB`) into two `32×256` `S8` HMX weight crotons (`16 KiB`), runs `q4_hmx_gemm_32x32_u8s8_deep_v81` (or `q4_hmx_gemm_32xK_hf_v81` FP16 first as a 1-day drop-in — `27.4 TFLOPS` already cuts `4.5 s → ~0.4 s`!), producing `S[32 × 64]` scores (`4 KiB` VTCM)!
   - **Online Softmax (`HVX`, `32 × 64` = `2,048` floats):** Causal mask (`cell > pos_q -> -inf`), row-max `m_new`, `exp2f` fast HVX polynomial, `P_f16[32 × 64]` (`4 KiB` VTCM), rescale running `O_acc[32 × 256]` (`32 KiB`).
   - **`P·V` (`32 × 256 × 64`):** Unpack `64` `V` (`4-bit` `K8V4` → FP16 croton `32 KiB` VTCM via HVX), run **`q4_hmx_gemm_32xK_hf_v81`** (`8` `32×32` output crotons = `16 KiB`), accumulate into `O_acc` (`FP32` L1D/VTCM), then fuse `qsa_apply_gate_256()` (`qsa_attn.c:1848`) at the end!
2. **Exact VTCM Budget (`8 MiB` `v81` & `4 MiB` `v79`):**
   - `Q_crot (16 KiB)` + double-buffered `K_crot[2] (32 KiB)` + `V_crot[2] (64 KiB)` + `S/P_crot (16 KiB)` + `O_crot (32 KiB)` + `O_acc_f32 (32 KiB)` = **`192 KiB` total VTCM** (`2.4%` of `8 MiB` `v81`, `4.8%` of `4 MiB` `v79` — fits inside `vtcm->hmx_a2` with **`+0 B` VTCM expansion**!).
   - **Parallelism Contract (`PURE_HMX_AUDIT_6_OF_6`):** Thread-9 (`q4-hmx-q`) executes pure-HMX `Q·K^T` and `P·V` while Workers `0..7` (`HVX`) double-buffer `K8V4` unpack + online softmax on the opposite ping-pong slot (`0` scalar VTCM access!).
3. **Rule #1 Gate:** `hexagon-sim --mv81` microbench on `P=2000` (`K=64`, `kh=0..1`) MUST prove **`>= 4.0×` pcycle reduction** over `qsa_u8_dense_tile_worker` AND **`cos >= 0.9999` / `max_abs <= 1e-3`** across causal dense (`pos <= 2048`) and Union-8 sparse (`pos > 2048`) before wiring live!

---

### 2.2 `BS-S3` — Chained `W8A8` (`U8×S8`) HMX Dense Prefill (`1.4×–1.9×` on `gdn_proj`, `qsa_proj`, `hc`)

#### Code-Verified Diagnosis (`dsp/q4_matmul.c:3379–3820`)
`dsp/q4_matmul.c:3379` (`q4_pipe_hmx_cb`) ALREADY routes `Q8_G64` & `W6_G64` `TILE32` dense projections (`65/90` `W6_G64` + `Q8_G64` matrices in `gdn_proj` `34.12 GB` + `qsa_proj` + `hc`) through **`W8A16` HMX** (`q4_hmx_gemm_32x64_g64_dual_v81`). Reading lines `3804–3820` exposes **two exact ceilings**:
1. **`W8A16` runs at `1/2` the MAC density of `U8×S8`** (`27.4 TFLOPS` vs `~54+ TOPS`) and consumes **`2×` activation VTCM** (`128 KiB` per `32`-tok `act_crot` vs `64 KiB` for `U8`).
2. **Per-`G=64` output croton bloat (`q4_matmul.c:3807–3813`):** Storing one `4 KiB` output croton per `64`-col group (`32` groups × `2` `m`-tiles = `256 KiB` per 64-col pair!) clamps `super_pairs` to `2` and forces HVX epilogue to load/reduce `256 KiB` of output crotons per `64` columns!

#### Exact Zero-Repack `W8A8` (`U8×S8`) Upgrade Plan (`dsp/q4_matmul.c` + `dsp/q4_hmx_v81.S`)
1. **Zero-Repack `G=64` `U8×S8` Kernel (`q4_hmx_gemm_32x64_g64_u8s8_dual_v81`):**
   - Built directly from already bit-exact `q4_hmx_gemm_32x32_u8s8_deep_v81` (`q4_matmul.c:2809, 2958–2987`, `0/2048` mismatches on live `SM8850`!).
   - Quantize each `G=64` activation group per token to `u8 = clamp(round(x / sx_g), -127, 127) + 128` (**`u8 >= 1` clamp strictly preserved to avoid `NG-ISA-12` `0×(-128)` silicon quirk!**).
   - For each `G=64` group, execute **2 consecutive `K=32` `activation.ub:deep × weight.b:deep` HMX accumulates** into ONE accumulator before applying exact zero-point bias (`-128 * sum_w` + `q4_hmx_pick_shift_p(l1_w)`, identical to `q4_matmul.c:2897–2968`!).
   - **VTCM Win (`+0 B` VTCM on `v81` & `v79`):** `act_crot` shrinks **`2×`** (`64 KiB` per `32` tokens → **all `K=128` tokens (`4 × 64 KiB = 256 KiB`) fit inside half of `act_crot[0]` (`512 KiB`)!**).
2. **Pair with `DSP_K128_MACROBATCH_AUDIT` Blocker B2 (`m_base` inside `pair_chunk`):**
   - Pinning `wgt_raw` once per `pair_chunk` and running all `4` `32`-tok `m` tiles (`K=128`) against `U8×S8` `wgt_crot` simultaneously delivers:
     - **`-50%` DDR dense weight reads** (`34.12 GB → 17.06 GB` on `gdn_proj`),
     - **`-50%` HVX `W6_G64`/`Q8_G64` weight unpack cycles**,
     - **`~1.8×` faster HMX compute** (`U8×S8` `~54 TOPS` vs `W8A16` `27.4 TFLOPS`).
   - **Combined Impact:** `gdn_proj + qsa_proj + hc` drops from **`~11 s → ~5.5–6.5 s`** on `P=2000` with **`0` model repacking** and **`0` `v79` regression**!
3. **Rule #1 Gate:** `hexagon-sim --mv81` + `--mv79` pcycle benchmark on `W6_G64` `[6144 × 2048]` (`K=64` & `K=128`) MUST prove **`>= 1.45×` end-to-end speedup** over `W8A16` AND real-tensor **`cos >= 0.9999`** (against FP32 reference) + `PURE_HMX_AUDIT_6_OF_6 = PASS`!

---

## 3. Wave-11C Decode Breakthrough (`BS-S5`: Zero-Bubble Concurrent `W4` DFlash2 on Adreno 840 Vulkan HPM)

### 3.1 Code-Verified Tap Readiness Window (`dsp/q4_engine.c:2981–2993`)
Direct inspection of `dsp/q4_engine.c:2983–2993` proves:
```c
/* DFlash2 block-input tap: capture mixed (x_attn) at layer (target_id + 1). */
if (df_taps && tap_style == Q4_DF_TAP_BLOCK_INPUT) {
    for (uint32_t ti = 0u; ti < Q4_DF_NUM_TAPS; ti++) {
        if (l == tap_layers[ti] + 1u) { /* layers 20, 24, 28, 32, 36! */
            memcpy(df_taps + t * 10240u + ti * 2048u, ctx->buf_mixed + t * 2048u, 8192u);
        }
    }
}
```
All `5` target taps (`[K, 5, 2048]` FP32 = `40 KiB/tok`, `160 KiB` for `K=4` verify) are **100% written right after `hc_attn_read` of Layer `36`** — BEFORE Layer `36` (`GDN+MoE`), Layer `37` (`GDN+MoE`), Layer `38` (`GDN+MoE`), Layer `39` (`QSA+MoE`), AND `lm_head` execute! On live `SM8850` (`~45–55 ms` per `K=4` verify step), `L36..39 + lm_head` provides a **`~14–22 ms` concurrent compute window** on Adreno `840` while Hexagon finishes the trunk!

### 3.2 Zero-FastRPC-Stall Handoff & Exact Memory / HPM Layout (`+0 B` Weight Dup!)

```mermaid
sequenceDiagram
    participant NPU as Hexagon v81 NPU (Trunk Verify K=4)
    participant GPU as Adreno 840 Vulkan (qfam[1] + 178 GB/s HPM)

    NPU->>NPU: Layers 0..35 + L36 hc_attn_read -> writes df_taps[0..3, 5, 2048] (160 KiB)
    NPU-->>GPU: qurt_mem_cache_clean(df_taps) + atomic ring->df2_taps_ready_seq++ (0 FastRPC stall!)
    par ~14-22 ms Concurrent Overlap Window
        NPU->>NPU: L36 GDN+MoE -> L37..38 GDN+MoE -> L39 QSA+MoE -> lm_head -> emits n_acc + t_next
    and
        GPU->>GPU: Submit 1 (Ingest): fc(10240->2048) + hidden_norm + 5L K_ctx/V_ctx + RoPE -> df_kv_ring (~0.6 ms!)
    end
    NPU-->>GPU: Trunk complete: commit df_ctx_len += n_acc, pass t_next (1 anchor + 3 masks, K=4)
    GPU->>GPU: Submit 2 (Draft): 5L W4_G64 GQA + SwiGLU + DynConv2 in HPM (~2.8-3.1 ms @ 49 GB/s!) -> hidden_out[4, 2048]
    NPU->>NPU: Shortlist lm_head (K=512) + Top-16 CandidateSelector -> emits 3 draft tokens (~0.6 ms!)
```

#### Exact Byte Footprint Across the 3 Zero-Copy Vulkan Domains
- **Domain 1 (`DMA_BUF` BDA, `+0 B` dup):** Import `Q4_RGN_DFLASH2` (`~128 MB` `W4_G64` `fc` + 5 layers: `Q/K/V/O` + `gate/up/down` `I=6144`) AND `Q4_RGN_GDN_STATE` (`df_taps` `160 KiB` + `df_kv_ring` `[5, 2, 2064, 2, 128]` FP16 = `10.08 MiB` + `df_ring_tag` `16.1 KiB`) via `VK_EXT_external_memory_dma_buf` (`HW_IO_COHERENT`, `0` copies!).
- **Domain 2 (`type[6]` Persistent Mapped I/O):** `df_meta` (`4 KiB`) + `embd_in[4, 2048]` (`32 KiB`) + `hidden_out[4, 2048]` (`32 KiB`) = **`68 KiB`** (`0` copy commands!).
- **Domain 3 (`VK_QCOM_tile_memory_heap`, `178.05 GB/s`):** All 5-layer intermediate activations (`h[4,2048]`, `qkv`, `attn_scores[4, 16, 2048]`, `ffn_gate_up[4, 6144]`, `dyn_conv` state) = **`<= 2.2 MiB`** (`15%` of `14.24 MiB` HPM!) — executes all 5 layers inside **ONE single `VkCommandBuffer` submission** (`0` LPDDR5X activation traffic!).

### 3.3 Honest Rule #1 Latency Ceiling & Contention Gate (Before Authoring Any DFlash2 Shaders!)
- **Measured Baseline (`SM8850`, `W4_G64` DFlash2 `draft_n=3`, `AL = 2.56`):** Serial Hexagon `df2 = 1,311 ms` across `~200` verify steps (`~6.55 ms/step`: `~1.2 ms` `fc + 5L K_ctx/V_ctx` ingest + `~5.35 ms` `5L` `K=4` draft + shortlist/selector).
- **Wave-11C Real-Data Ceiling:**
  - **Phase 1 (Overlap during `L36..39 + lm_head`):** `fc` (`10.5 MB`) + `5 × (K, V)` (`2.6 MB`) = `13.1 MB` @ `45 GB/s` + `0.16 ms` RTT = **`~0.5–0.6 ms`** on Adreno `840` — **`100%` hidden** inside the `14–22 ms` Hexagon tail (saves `~1.2 ms/step`, `~0.4%` LPDDR5X overlap!).
  - **Phase 2 (Post-`t_next` `5L` `K=4` Draft on Adreno `840` Vulkan):** `~118 MB` `W4_G64` weights @ live Gate V5-A2 **`46.5–49.2 GB/s`** (`t4` `nt=3,4`) = **`~2.45–2.65 ms`** weight read + `~0.25 ms` HPM attn/DynConv2 + `0.16 ms` RTT = **`~2.9–3.1 ms/step`** (plus `~0.6 ms` shortlist/selector = **`~3.6 ms/step` vs `6.55 ms/step`**, cutting `df2` by **`-45%` to `-55%`** → **`+12% to +22%` live decode `tok/s`** on `100%`-RAM `SM8850`, reaching `~24–30+ tok/s` wall; pushing `30–38+ tok/s` when paired with `BS-A2` `K=4` mini-tree lifting `AL` `2.56 → 3.4+`!).
- **Mandatory Rule #1 & Rule #2 Pre-Implementation Gate (`NG-HW-15` Guard!):**
  1. Benchmark an isolated `1`-submit `5L` `W4_G64` `K=4` Vulkan BDA probe on `SM8850` FIRST (`0` engine edits): require **`<= 3.3 ms/step`** AND confirm `Submit 1` during `L36..39` adds **`<= 0.3 ms`** contention to Hexagon `L36..39`!
  2. **Power / Thermal Gate:** Because `BS-S5` wakes Adreno `840` during decode (unlike Wave-11A/B which keep GPU `0%` during `K < 16`), measure total SoC watts & `10`-minute sustained decode thermal curve; auto-disable GPU DFlash2 (falling back seamlessly to Hexagon `spec_draft.c`) at Android thermal status `>= 2` (`MODERATE`) or battery-saver mode!
  3. **Stop Early if Ceiling Fails:** If isolated `5L` `W4_G64` Vulkan probe exceeds `4.0 ms/step` OR `L36..39` contention exceeds `0.8 ms`, keep `5L` draft on Hexagon and ship ONLY the `~0.6 ms` concurrent `fc + K_ctx/V_ctx` ingest (or `NO-GO` cleanly per Rule #1!).

---

## 4. Phased Delivery & Verification Matrix

| Milestone | Target Files (Strict Ownership) | Estimated LOC | Hard Acceptance Gate (Idle `SM8850` / `SM8750`) |
|---|---|---|---|
| **M1 — Day-0 APK (`BS-S1`+`BS-A1`+`BS-S4`)** | `dsp/q4_dsp_main.c` (`+35`), `src/fastrpc_bridge.c` (`+70`), `src/adpf_hint.{h,c}` (`+65`), `src/android_jni.c` (`+40`), `HarmonyEngineService.kt` (`+25`) | `~235` LOC | Turn-2 TTFT `< 100 ms` (`0` greedy drift, `1M` KV + `DFlash2` ON); background Hermes `tok/s >= 95%` of foreground; Top-16 locked to `16 GB` RAM-resident; `5` public NDK `DT_NEEDED`, `0` warnings. |
| **M2 — Wave-11B NPU (`BS-S2`+`BS-S3`)** | `dsp/qsa_attn.c`, `dsp/q4_matmul.c`, `dsp/q4_hmx_v81.S` | `~450` LOC | `qsa` `P=2000` drops `>= 3.5 s` (`>= 4×` on FA tile); `gdn_proj`/`qsa_proj` `W8A8` `>= 1.45×` over `W8A16`; `cos >= 0.9999`; `+0 B` VTCM; `PURE_HMX_AUDIT_6_OF_6 = PASS`; `v81`+`v79` `check_asm` PASS. |
| **M3 — Wave-11C Decode (`BS-S5`)** | `probe/vk_df2_gate.c` (Rule #1 gate FIRST!) → `src/dflash2_vk.c` + `dsp/q4_engine.c` (`+10` doorbell) | Gate first (`~200`), then `~500` LOC | Isolated Vulkan `5L` `W4_G64` `K=4` `<= 3.3 ms/step`; `L36..39` contention `<= 0.3 ms`; `0-ULP` tap parity; `>= +12%` net live decode `tok/s`; thermal `>= 2` auto-fallback to NPU `spec_draft.c`. |
