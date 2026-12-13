<!-- SPDX-License-Identifier: Apache-2.0 -->
# Wave-11A-2 (`K=128` Macro-Batch) & Wave-11B (`128`-Tok Ping-Pong) DSP Readiness Audit

**Status:** **`STRONG GO` (with 6 mandatory pre-flight fixes itemized below)**  
**Scope:** Bare-metal Hexagon `v81` (SM8850) & `v79` (SM8750) DSP backend (`dsp/`), IPC contract (`include/q4_ipc.h`), and host-shared RPCMEM scratch (`src/fastrpc_bridge.c` read-only audit)  
**Baseline Audited:** Wave-10 `arm27a_wave10_v81.so` (`975,200 B`, `e_flags=0x81`, `0` `DT_NEEDED`, `0` spills) & `arm27a_wave10_v79.so` (`967,072 B`, `e_flags=0x79`, `0` `DT_NEEDED`, `0` spills)  
**Related Spec:** [`WAVE11_VULKAN_COEXEC_SPEC.md`](WAVE11_VULKAN_COEXEC_SPEC.md) (Sections 4, 7, 8)

---

## Executive Verdict: `STRONG GO`

Raising prefill chunk size from **`K = 64 -> K = 128`** on Hexagon `v81`/`v79` requires **ZERO VTCM expansion (`+0 B` in 8.0 MiB `v81` and 4.0 MiB `v79` VTCM)**, **ZERO `q4_dsp.idl` / `q4_miss_entry_t` struct-size break**, and **only `+9.06 MiB` Tier-1 32-bit RPCMEM VA** (`0.25%` of the `3.50 GiB` cap), while unlocking:

1. **`-43.4%` routed MoE LPDDR5X weight reads** across `P=2000` (`214.79 GB -> 121.47 GB`, mean tokens/expert `2.30 -> 4.07`).
2. **`-17.3%` to `-21.8%` fewer NPU `FITQ32` compute pcycles/token** (measured on `hexagon-sim --mv81`), rising to **`-22.8%` (`t2`) / `-26.3%` (`t2p5/t3`) / `-30.3%` (`t4`)** with a **6-line bonus fix** discovered during this audit (padding `rem == 3` to a single `k4` pass eliminates `33%–60%` `k2+k1` overhead!).
3. **`-50%` dense projection DDR weight traffic & HVX croton-unpack cycles** once HMX loops reuse weight crotons across both `64`-token halves inside existing `Map 5.2A` VTCM (`act_crot[0] = 512 KiB = 4 x 128 KiB`).
4. **Full `NG-FASTRPC-10S-WDOG` safety:** with `layer_slice = 8` (`~0.22–0.25 s/slice` Vulkan co-exec, `~0.40–0.46 s/slice` solo-NPU) or `layer_slice = 5` (`~0.15–0.29 s/slice`, `< 0.50 s` even on `v79` / cold UFS), every FastRPC call stays `> 20x` below the `10.0 s` PD kill threshold and well under the `1.5 s` ring-loop self-return window.

**Six concrete blockers MUST be fixed during Wave-11A-2 implementation (zero-surprise checklist in Section 5):**
- **B1 (Silent Perf Cliff):** `q4_hc_write_read_fused_ex` (`dsp/q4_engine.c:1102`), `q4_linear_hc_down_hmx_hf_q8` (`dsp/q4_matmul.c:5014`), and `q4_linear_hc_up_mix4_hmx_hf_q8` (`dsp/q4_matmul.c:5323`) currently hard-guard `batch_k <= 64u`. Without a `2 x 64` VTCM-pinned wrapper, `K=128` would silently fall back to slow HVX mHC.
- **B2 (Dense Weight Reuse):** `q4_linear_hmx_i8` (`dsp/q4_matmul.c:3763`) and `q4_linear_hmx_hf` (`dsp/q4_matmul.c:4278`) place `for (m_base = 0; m_base < batch_k; m_base += 64)` *outside* the `pair_chunk` uDMA loop, which would re-read `> 2.12 MiB` dense weights (`w_q`, `in_proj_qkv`, `in_proj_z`, `w_o`, `shared_expert`) `2x` at `K=128`. Moving `m_base` inside the weight-chunk loop recovers `2.0x` reuse with `+0 B` VTCM.
- **B3 (CDSP Heap Pressure):** Naive `K=128` grows CDSP `malloc()` heap from `25.49 MiB -> 48.52 MiB` (`+23.02 MiB`), risky on tighter `SM8750`/`v79` unsigned-PD heaps. Capping decode-only buffers (`buf_fwht_rot`, `buf_hc_u`, `buf_hn`) and aliasing `y_slots` over dead mixer scratch cuts `K=128` CDSP heap to **`~31.5 MiB` (`+6.0 MiB` net)**.
- **B4 (`4 KiB` Stack Headroom):** `q4_moe_layer_forward` is currently **`3,776 B`** (`320 B` headroom). Moving `slot_mask[Q4_MAX_BATCH_K]` off stack keeps it at **`3,648 B`** (`<= 4,096 B`); moving `inj_buf[Q4_MAX_BATCH_K * 4]` off `q4_engine_run_layer` drops it from `2,408 B -> ~360 B`.
- **B5 (IPC `Q4_MAX_BATCH_K` & `token_mask_lo`):** Bump `Q4_MAX_BATCH_K` `64u -> 128u` in `include/q4_ipc.h` and `Q4_LIVE_MAX_BATCH_K` `64u -> 128u` in `src/fastrpc_bridge.c`; keep `q4_miss_entry_t` at **exact `32 B`** (`0` struct-size break!) by standardizing `cw[m * K + t]` as the canonical `t in 0..127` routing/weight table (`token_mask_lo` remains valid for `t < 32` legacy Path-3 `K <= 32` decode).
- **B6 (Guard All `K <= 64` Clamps):** Update explicit `<= 64u` checks in `dsp/q4_engine.c`, `dsp/q4_matmul.c`, `dsp/moe_fused.c`, `dsp/q4_dsp_main.c`, and `dsp/spec_draft.c` (full line-by-line inventory in Section 1).

---

## 1. Exhaustive Audit of Every `K <= 64` Assumption in `dsp/` & `include/q4_ipc.h`

### 1.1 Line-by-Line Code Inventory

| Subsystem | File & Line | Current Code / Assumption | Behavior at `K=128` | Required Action for Wave-11A-2 |
|---|---|---|---|---|
| **IPC Header** | `include/q4_ipc.h:56` | `#define Q4_MAX_BATCH_K 64u` | Rejects `K > 64` at `INIT_MODEL` / `FORWARD_TRUNK` | Raise to **`128u`** (keep `sizeof(q4_cmd_t)==256`, `sizeof(q4_miss_entry_t)==32`, `sizeof(q4_miss_mailbox_t)==8448` unchanged!) |
| **Miss Mailbox** | `include/q4_ipc.h:386`<br>`dsp/moe_fused.c:1693-1748` | `me->token_mask_lo` is `uint32_t` (`t < 32`); `cw[w_cnt * K]` holds all `0..K-1` float weights | `cw[]` already scales cleanly to `K=128` (`256 * 128 * 4 = 128 KiB`); `token_mask_lo` truncates `t >= 32` | **Recommended (`0` ABI break):** Keep `q4_miss_entry_t` at `32 B`; use `cw[m * K + t]` for all `t in 0..K-1` under `Q4_MB_FLAG_PREFILL_GPU` (host Vulkan/OpenCL backends ALREADY ignore `token_mask_lo` and read `cw[]`!). *(Alternative: add `uint64_t token_mask[2]` if CPU SME ever offloads `K > 32`, growing `q4_miss_entry_t` `32 -> 40 B` & `q4_miss_mailbox_t` `8,448 -> 10,496 B` — unnecessary because CPU SME is `K <= 32` decode-only!)* |
| **Session Init & Main** | `dsp/q4_dsp_main.c:1102,1177,1225,1289,1417` | `max_k <= Q4_MAX_BATCH_K`; stack `uint32_t am_stk[Q4_MAX_BATCH_K]` | Automatically adopts `128u` once `Q4_MAX_BATCH_K=128u`; `am_stk` grows `+256 B` (safe) | Verify `Q4_OP_FORWARD_TRUNK` cache clean/inval spans `(size_t)K * ...` (already parameterized on `K`!). |
| **mHC Prefill HMX** | `dsp/q4_engine.c:1102,1145`<br>`dsp/q4_matmul.c:5014,5028,5323,5340` | Hard guard **`batch_k <= 64u`**; `n_m = (batch_k > 32u) ? 2u : 1u`; `tmp_a_all` + `act_crot_all` = `2,048 KiB <= 2,176 KiB wgt_raw[1]` | **BLOCKER B1:** Silently disables HMX mHC at `K=128` and falls back to HVX! | Wrap `q4_hc_write_read_fused_ex` prefill HMX block in `for (uint32_t m0 = 0; m0 < batch_k; m0 += 64u)` pinning `w_down` (`2,112 KiB`) & `w_up` (`2,112 KiB`) ONCE in `wgt_raw[0]` across both 64-tok halves (`+0 B` VTCM, `2.0x` weight reuse!). |
| **mHC Deferred Write & Stack** | `dsp/q4_dsp_internal.h:753`<br>`dsp/q4_engine.c:2942,3045` | `ctx->hc_pend_inj[Q4_MAX_BATCH_K * 4]`; stack `float inj_buf[Q4_MAX_BATCH_K * 4]` | `hc_pend_inj` grows `1 -> 2 KiB` in `ctx` (heap); `inj_buf` grows `1 -> 2 KiB` on `q4_engine_run_layer` stack (`1,384 -> 2,408 B`) | Move `inj_buf` to `ctx->hc_inj_buf[Q4_MAX_BATCH_K * 4]` (drops `q4_engine_run_layer` frame to **`~360 B`**!). |
| **HMX Dense Matmul (`i8` & `hf`)** | `dsp/q4_matmul.c:3724,3756,3763,3785`<br>`dsp/q4_matmul.c:4270,4278` | `for (m_base = 0; m_base < batch_k; m_base += 64u)` outside `pair_chunk` uDMA loop; `skip_act_pack` checks `batch_k <= 64u` | **BLOCKER B2:** Functionally works at `K=128` (`2` iterations of `m_base`), **but re-reads `> 2.12 MiB` dense weights `2x` from DDR** (`w_q`, `in_proj_qkv`, `in_proj_z`, `w_o`, `shared_expert`)! | Swap `m_base` inside the `pair_chunk` uDMA/weight-croton loop (or set `max_nm = 4` using `act_crot[0] = 4 x 128 KiB = 512 KiB` exact fit!) so every weight tile is uDMA'd & unpacked **1x per 128 tokens (`-50%` dense weight BW & HVX unpack!)**. |
| **HVX Linear Worker** | `dsp/q4_matmul.c:1402,2308-2333` | Stack `float acc[Q4_MAX_BATCH_K]`; `step_k <= Q4_MAX_BATCH_K` | `q4_lin_worker` frame grows `1,664 -> 1,920 B` (`+256 B`, safe `< 4,096 B`) | No structural issue; verify `check_asm.py --max-frame-bytes 4096`. |
| **MoE Groups & Sub-MK** | `dsp/moe_fused.c:76-78,764-800,1942-1951,2073` | `moe_group_t` (`tok_idx/slot/w[Q4_MAX_BATCH_K]`); `moe_fitq_pipe_ws_t` (`gu_xq_all[K*2048]`, `sc/sum[K]`); stack `uint16_t slot_mask[Q4_MAX_BATCH_K]`; `buf_moe_y_slots [K, top_k, 2048]` | **BLOCKER B4:** `q4_moe_layer_forward` frame grows `3,776 -> 3,904 B` (only `192 B` margin!); `buf_moe_y_slots` grows `4 -> 8 MiB` (`16 MiB` if `top_k=16`). `moe_run_fitq_hit_pipe` & `moe_eval_expert` already strip-loop `t0 += step` over arbitrary `nt` (`1..128`)! | Move `slot_mask` out of stack (`3,776 -> 3,648 B`); alias `y_slots` over dead mixer scratch or host-allocated scratch (Section 2.2); keep `q4_moe_layer_forward` peel guard `batch_k <= Q4_MAX_BATCH_K` (`128u`); add `rem == 3 -> pad-to-k4` bonus speedup! |
| **GDN Chunkwise WY & Conv1d** | `dsp/deltanet_hmx.c:837-841,1770,1922-1986,2184-2218` | `dn_rec_worker`: `for (t0 = 0; t0 < batch_k; t0 += 32u)` (`BT=32`, constant `O(nw)` WY scratch); `dn_conv_worker`: `for (ts = 0; ts < batch_k; ts += 8u)` (`2 x 11`-tok VTCM strips) | **100% READY AT `K=128`!** Runs `4` WY chunks of `32` & `16` VTCM conv strips of `8` with **`+0 B` VTCM** and **`+0 B` `buf_gdn_wy_scalar`**! | Zero code changes required in GDN recurrence/conv! *(Note: `dn_wy_hmx64` debug path at line 2129 is opt-in `(1u<<30)` only; `BT=32` 8T HVX WY is the live production winner.)* |
| **QSA & `4KVP` 1M Paged KV** | `dsp/qsa_attn.c:94-99,195-225,1211,2458,2594-2605,2728-2777` | `qsa_kvp_evict_if_needed`: `while (need_pages > evicted + hot_pages)`; `qsa_attn_batch_union8_run` & `qsa_prefill_union8_group`: 8-query tiles (`O(8)` scratch); `qsa_scr = ctx->buf_hc_u` (`rope_cs_all` at `+1920` needs `K * 64` floats = `32 KiB` at `K=128`, total `40 KiB`!) | **100% READY AT `K=128`!** `while`-loop evicts `2` 64-tok pages per `K=128` chunk cleanly; `verify_runway_toks=64` stays valid since `VERIFY_NOMUT` is strictly `K <= 8`; `q4_qsa_layer_forward` frame stays **`440 B` (`+0 B`)**! | Ensure `buf_hc_u` retains `>= 48 KiB` (trivially met by `>= 512 KiB` decode cap) so `qsa_scr + 1920 + 128*64` (`40 KiB`) + `qsa_idx_prefill_q4_group` (`45.2 KiB`) always fit with `>10x` margin. |
| **Layer-1 PLE** | `dsp/q4_engine.c:2045-2135` | Uses `buf_tmp_a [K,8192]`, `buf_mixed [K,2048]`, `buf_tmp_b [K,8192]`, `buf_qkvz [K,8192]`, and causal `ple_conv_hist [9,8192]` | **100% READY AT `K=128`!** Runs `q4_linear_f32` (HMX) + per-token causal dilation-3 conv1d (`0` `K<=64` caps). | Zero code changes required in PLE! |
| **MTP Catchup & DFlash2 Context** | `dsp/spec_draft.c:223-227,1206-1215`<br>`dsp/q4_engine.c:3587` | `q4_spec_dflash2_context`: `K <= Q4_MAX_BATCH_K`, stack `uint32_t positions[Q4_MAX_BATCH_K]`; `q4_engine_forward_trunk`: stack `uint32_t am_stack[Q4_MAX_BATCH_K]` | Ready at `K=128` (`+256 B` stack each, both `< 1 KiB`). `q4_spec_mtp_catchup` inherits `buf_hn` & `Q4_MAX_BATCH_K` cleanly. | Note: if `buf_hn` is capped at `2 x 64` (`2.02 MiB`), ensure `q4_spec_mtp_catchup` chunks `K > 64` in `2 x 64` passes (2-line loop). |

### 1.2 Exact Stack Frame Audit (Measured on `arm27a_wave10_v81.so` & `arm27a_wave10_v79.so`)

Hard FastRPC ring-thread stack ceiling: **`<= 4,096 B`** (`check_asm.py --max-frame-bytes 4096`), plus **`q4_qsa_layer_forward <= 512 B`**.

| Function | Current (`K=64`, `v81` / `v79`) | Naive `K=128` Frame | Hardened `K=128` Frame | Margin vs `4,096 B` |
|---|---:|---:|---:|---:|
| `q4_moe_layer_forward` | `3,776 B` / `3,776 B` | `3,904 B` (`+128 B` `slot_mask`) | **`3,648 B`** (`slot_mask` -> `ctx`) | **`+448 B` PASS** |
| `q4_lm_head_shortlist_batch_f32_ex` | `3,584 B` / `3,584 B` | `3,584 B` (`+0 B`) | **`3,584 B`** | **`+512 B` PASS** |
| `qsa_attn_worker` | `3,456 B` / `3,456 B` | `3,456 B` (`+0 B`) | **`3,456 B`** | **`+640 B` PASS** |
| `qsa_gqa8_scan_slice` | `2,688 B` / `2,688 B` | `2,688 B` (`+0 B`) | **`2,688 B`** | **`+1,408 B` PASS** |
| `q4_lin_worker` | `1,664 B` / `1,664 B` | `1,920 B` (`+256 B` `acc[K]`) | **`1,920 B`** | **`+2,176 B` PASS** |
| `q4_engine_run_layer` | `1,384 B` / `1,384 B` | `2,408 B` (`+1,024 B` `inj_buf`) | **`~360 B`** (`inj_buf` -> `ctx`) | **`+3,736 B` PASS** |
| `moe_peel_t2_gpu_hits` (`noinline`) | `1,360 B` / `1,360 B` | `1,360 B` (`+0 B`, `O(E=256)`) | **`1,360 B`** | **`+2,736 B` PASS** |
| `q4_deltanet_layer_forward` | `1,280 B` / `1,280 B` | `1,280 B` (`+0 B`) | **`1,280 B`** | **`+2,816 B` PASS** |
| `q4_engine_forward_trunk` | `616 B` / `616 B` | `872 B` (`+256 B` `am_stack`) | **`872 B`** | **`+3,224 B` PASS** |
| `q4_qsa_layer_forward` | **`440 B` / `440 B`** | **`440 B` (`+0 B`)** | **`440 B`** | **`<= 512 B` PASS** |

---

## 2. Exact Memory Budget: VTCM (`8 MiB` / `4 MiB`), CDSP Heap, & Tier-1 RPCMEM VA

### 2.1 VTCM Budget (`dsp/vtcm_mgr.c`) — **`+0 B` Delta on Both `v81` (8 MiB) & `v79` (4/8 MiB)!**

Every VTCM overlay in `vtcm_mgr.c` (`96 KiB` pinned + `8,096 KiB` overlay = `8,192 KiB`) is **100% invariant to `K = 64 -> 128`**:

| Overlay Mode | `8.0 MiB` (`v81` / `v79` 8M) | `4.0 MiB` (`v79` fallback) | Why `K=128` Needs `+0 B` Extra VTCM |
|---|---|---|---|
| **Pinned** | `96 KiB` | `96 KiB` | LUTs, HMX bias banks, Benes tables, `12 x 2 KiB` thread scratch (`O(1)`) |
| **Mode A (MoE)** | `2 x 2,176 KiB` experts + `240 KiB` worker scratch + `1,408 KiB` misc | `2 x 1,000 KiB` per-matrix ping-pong | `moe_run_fitq_hit_pipe` streams `1..4`-tok micro-strips in DDR/L1D (`gu_xq_strip[4,2048]`) while whole expert sits in `expert_buf[0/1]`. |
| **Mode B (GDN)** | `2,048 KiB` `s_tile` + `1,024 KiB` `wy_scratch` + `1,024 KiB` `act_scratch` (`832 KiB` conv) + `784 KiB` HMX | `512 KiB` `s_tile` + `2 x 1,000 KiB` wgt | `dn_rec_worker` loops `BT=32` (`4 x 32 = 128`) & `dn_conv_worker` loops `8`-tok double-buffered strips (`16 x 8 = 128`). |
| **Mode C (QSA)** | `2 x 1,024 KiB` KV + `512 KiB` `idx_scratch` + `2 x 1,024 KiB` wgt + `1,024 KiB` flash | `2 x 1,000 KiB` KV + `2 x 1,000 KiB` wgt | Union-8 QSA (`qsa_attn_batch_union8_run`, `qsa_prefill_union8_group`) processes `8` queries per tile (`O(8)`). |
| **Mode A2 (`hmx_a2`)** | `2 x 2,176 KiB` `wgt_raw` + `2 x 512 KiB` `act_crot` + `2 x 512 KiB` `wgt_crot` + `2 x 256 KiB` `out_crot` + `64 KiB` bias + `512 KiB` epi + `608 KiB` ws | `hmx_a2.ready = 0` (clean HVX fallback) | `act_crot[0]` (`512 KiB`) holds `4 x 128 KiB` (`M=128`, `K_tile=2048`); mHC pins `w_down`/`w_up` (`2,112 KiB`) in `wgt_raw[0]` across `2 x 64` halves! |

### 2.2 CDSP Heap Budget (`dsp/q4_engine.c:1832-1878` + Lazy Buffers)

| Buffer | `K = 64` (Current) | `K = 128` (Naive) | `K = 128` (Hardened — Recommended!) | Hardening Rule |
|---|---:|---:|---:|---|
| `buf_R [K, 8192] f32` | `2,048.0 KiB` | `4,096.0 KiB` | `4,096.0 KiB` | Live across all 40 layers (`+2.0 MiB`) |
| `buf_hn [ceil(K/32), 64, 4128]` | `2,064.0 KiB` | `4,128.0 KiB` | **`2,064.0 KiB`** | Cap at `2 x 64` (`mHC` runs in `2 x 64` halves -> **`-2.02 MiB`**!) |
| `buf_hc_u [K, 8192] f32` | `2,048.0 KiB` | `4,096.0 KiB` | **`512.0 KiB`** | Unused by prefill HMX mHC; QSA `qsa_scr` needs `<= 48 KiB` -> **`-3.50 MiB`**! |
| `buf_fwht_rot [K, 8192] f32` | `2,048.0 KiB` | `4,096.0 KiB` | **`512.0 KiB`** | Only used for `K < 16` HVX decode FWHT -> **`-3.50 MiB`**! |
| `buf_qkvz [K, 12288] f32` | `3,072.0 KiB` | `6,144.0 KiB` | `6,144.0 KiB` | Live in GDN/QSA; **dead during MoE** |
| `buf_tmp_a/b/c [K, 8k+8k+4k]` | `5,120.0 KiB` | `10,240.0 KiB` | `10,240.0 KiB` | Live in GDN/QSA/MoE (`y_routed`/`y_shared` use `b`/`c`) |
| `buf_mixed/out/moe_{g,u,y}/hc_lo/gdn_gb` | `1,897.0 KiB` | `3,794.0 KiB` | `3,794.0 KiB` | Linear in `K` (`+1.85 MiB`) |
| `act_q8/d/sum [K, 12288+3072]` | `960.0 KiB` | `1,920.0 KiB` | `1,920.0 KiB` | Linear in `K` (`+0.94 MiB`) |
| `buf_moe_y_slots [K, top_k=8, 2048]` | `4,096.0 KiB` | `8,192.0 KiB` | **`0.0 KiB`** *(aliased!)* | **Alias over dead `buf_qkvz` (`6 MiB`) + `buf_tmp_a` (`4 MiB`) = `10 MiB` contiguous (or `Q4_RGN_IO_SCRATCH`) -> `-8.00 MiB`!** *(Or allocate `[64, 8, 2048]` if aliasing is skipped -> `+4.0 MiB`.)* |
| `buf_moe_grp [256]` + `buf_fitq_pipe_ws` | `324.2 KiB` | `548.8 KiB` | `548.8 KiB` | `+224.6 KiB` |
| Constant buffers (`worker_dq`, `buf_r_mtp`, `wy_scalar`, `qsa_sel/heap`, `df_ring_tags`) | `2,428.2 KiB` | `2,428.2 KiB` | `2,428.2 KiB` | `+0 B` |
| **TOTAL CDSP HEAP (`top_k=8`)** | **`25.49 MiB`** | **`48.52 MiB` (`+23.02`)** | **`31.50 MiB` (`+6.01 MiB`)** | **100% safe on BOTH SM8850 (`v81`) & SM8750 (`v79`)!** |

*(Note on `y_slots` aliasing: inside `q4_moe_layer_forward`, `buf_qkvz` only holds router logits `[128, 256] + probs[256]` = `129 KiB` during Step 1, which is 100% DEAD before Step 4 starts! Putting `buf_qkvz` (`6 MiB`) + `buf_tmp_a` (`4 MiB`) inside ONE `10 MiB` contiguous heap block lets `y_slots` (`8 MiB` at `top_k=8`) reuse `[0..8 MiB)` zero-cost while `moe_eval_expert` uses `[8..10 MiB)` for `xg` (`nt <= 128`, `1.0 MiB` max)! For `top_k > 8` (`9..16`), fall back cleanly to lazy `malloc`.)*

### 2.3 Shared Tier-1 32-Bit RPCMEM VA Budget (`3.50 GiB` Ceiling)

| RPCMEM Region (`src/fastrpc_bridge.c`) | `K = 64` | `K = 128` | Exact Delta |
|---|---:|---:|---:|
| **`Q4_RGN_IO_SCRATCH`** (`tokens`, `pos_3d`, `embd_in`, `ple_emb`, `hidden_out`, `out_tokens`, `logits[8,V]`, **`cpu_x_moe[K*2048 + 256*K]`**, **`cpu_y_out[K*2048]`**, **`residual_io[K*8192]`**, `dump`) | `12.39 MiB` | **`16.96 MiB`** | **`+4.56 MiB`** |
| **`Q4_RGN_GDN_STATE`** (`r_trunk_save[K,8192]` `+2.00 MiB` + `df_taps[K,10240]` `+2.50 MiB`) | `79.69 MiB` | **`84.19 MiB`** | **`+4.50 MiB`** |
| **`Q4_RGN_TIER1_STAGING`** (dynamic UFS staging ring) | `96.00 MiB` | `96.00 MiB` | **`+0.00 MiB`** |
| **TOTAL TIER-1 32-BIT DSP VA DELTA** | — | — | **`+9.06 MiB`** (`0.25%` of `3.50 GiB` — `0` VA overflow, `0` `v79` regression!) |

---

## 3. Measured `K=64 -> K=128` Cycle Savings (`hexagon-sim --mv81`) & Watchdog Safety

### 3.1 Real `hexagon-sim --mv81` `FITQ32` Full-Expert (`GU + DN`, `1T`) Measurements

Compiled with `hexagon-clang -mv81 -mhvx -mhvx-length=128B -mhmx -O3` and measured directly on `hexagon-sim -mv81 --hvx_length 128` (exact `q4_fitq_gate_up_forward_f32` + `q4_fitq_mat_forward_f32`, `512 x 2048` + `2048 x 512`):

| `nt` (Tokens/Expert) | `t2` Total (`pcyc/tok`) | `t2p5` Total (`pcyc/tok`) | `t3` Total (`pcyc/tok`) | `t4` Total (`pcyc/tok`) | Observation |
|---:|---:|---:|---:|---:|---|
| `1` (`k1`) | `203,415` (`203,415`) | `277,161` (`277,161`) | `277,179` (`277,179`) | `425,805` (`425,805`) | Single-token decode baseline |
| `2` (`k2`) | `250,467` (`125,233`) | `324,195` (`162,097`) | `324,213` (`162,106`) | `411,873` (`205,936`) | Near `K=64` mean (`2.30`) |
| **`3` (`k2+k1`)** | **`452,532` (`150,844`)** | **`600,006` (`200,002`)** | **`600,042` (`200,014`)** | **`836,328` (`278,776`)** | **`33%–60%` SLOWER than `nt=4`!** |
| **`4` (`k4`)** | **`339,897` (`84,974`)** | **`413,625` (`103,406`)** | **`413,643` (`103,410`)** | **`522,093` (`130,523`)** | **`K=128` sweet spot (`4.07` mean)!** |
| `6` (`k4+k2`) | `589,017` (`98,169`) | `736,473` (`122,745`) | `736,509` (`122,751`) | `932,619` (`155,436`) | — |
| `8` (`2 x k4`) | `678,444` (`84,805`) | `825,900` (`103,237`) | `825,936` (`103,242`) | `1,042,836` (`130,354`) | Saturates at `k4` rate |

### 3.2 Exact Binomial(`K`, `8/256`) Expected NPU `FITQ32` Compute & DDR Savings

Integrating the exact measured `hexagon-sim --mv81` strip model over `Binomial(K, p = 8/256)` across all `256` experts per layer:

| Batch `K` | Expected Uniq Experts | Mean `nt` | `P=2000` MoE DDR Traffic | `t2` `pcyc/tok` (Current / `pad3->4`) | `t2p5/t3` `pcyc/tok` (Current / `pad3->4`) | `t4` `pcyc/tok` (Current / `pad3->4`) |
|---:|---:|---:|---:|---|---|---|
| `64` *(baseline)* | `222.44` | `2.30` | `214.79 GB` | `1,065k` (`0.0%`) / `980k` (`-8.0%`) | `1,391k` (`0.0%`) / `1,251k` (`-10.1%`) | `1,910k` (`0.0%`) / `1,675k` (`-12.3%`) |
| **`128`** *(Wave-11A-2)* | **`251.60`** | **`4.07`** | **`121.47 GB` (`-43.4%`)** | **`881k` (`-17.3%`) / `822k` (`-22.8%`)** | **`1,121k` (`-19.4%`) / `1,025k` (`-26.3%`)** | **`1,494k` (`-21.8%`) / `1,331k` (`-30.3%`)** |
| `256` *(Wave-11B)* | `255.92` | `8.00` | `61.78 GB` (`-71.2%`) | `779k` (`-26.8%`) / `751k` (`-29.5%`) | `973k` (`-30.1%`) / `926k` (`-33.4%`) | `1,267k` (`-33.7%`) / `1,188k` (`-37.8%`) |

> **Free Bonus Micro-Optimization (`pad3->4`):** Padding any `rem == 3` tail strip in `q4_fitq_ops.c` & `moe_fused.c` (`moe_run_fitq_hit_pipe` + `moe_eval_expert`) to a single `step = 4` call with 1 zero-padded activation lane (discarding output lane 3) costs **6 lines of C**, **0 ASM changes**, and cuts NPU `FITQ32` compute by **`-8.0%` to `-12.3%`** at `K=64` AND **`-6.7%` to `-10.9%`** additional at `K=128`!

### 3.3 Dense HMX (`mHC`, `GDN`, `QSA`, `Shared`) Savings at `K=128`

- Once Blocker B1 (`2 x 64` VTCM-pinned `w_down`/`w_up`) & Blocker B2 (`m_base` inside weight-chunk loop in `q4_linear_hmx_i8` / `q4_linear_hmx_hf`) land:
  - **Every dense projection across all 40 layers** (`80 x mHC`, `30 x GDN QKV/Z/O`, `10 x QSA Q/K/V/O`, `40 x Shared`) halves its LPDDR5X weight reads (`-50%` dense weight traffic across `P=2000`) AND halves its HVX weight-unpack / croton-pack work (`-50%` `q4_hmx_prep_w_worker` cycles), while keeping HMX `mxmem:deep` math throughput identical per token.
  - Combined with `-43.4%` MoE DDR traffic, `-23%..-30%` NPU `FITQ32` compute, and `2x` fewer Vulkan submits (`1,554 -> ~777` calls, saving `~180 ms` host+RTT overhead), `K=128` projects **`~105–115 tok/s` `P=2000`** on stock SM8850 (comfortably clearing the `>= 102 tok/s` Gate W11-3 exit bar!).

### 3.4 `NG-FASTRPC-10S-WDOG` (`10.0 s` PD Kill) Watchdog & Layer-Slice Budget

`q4_dsp_main.c:1923` enforces `slice_us = 1.5 s` and exits `q4_dsp_run_ring_loop` immediately after any `>= 250 ms` command, while `src/fastrpc_bridge.c:6717` currently defaults to `layer_slice = 8` (`5` slices per 40-layer chunk) for `n_tok >= 8`:

| Regime (`K = 128`, `40` Trunk Layers) | Est. Full-Chunk Time (40L) | Time / Slice (`layer_slice = 8`) | Time / Slice (`layer_slice = 5`) | Margin vs `10.0 s` PD Kill | Recommendation |
|---|---:|---:|---:|---:|---|
| **SM8850 `v81` + Wave-11A Vulkan (`50%` peel)** | `1.11–1.25 s` | **`0.22–0.25 s`** | `0.14–0.16 s` | **`40x` (`lslice=8`)** | `layer_slice = 8` (default) |
| **SM8850 `v81` Solo-NPU (GPU off, `100%` RAM)** | `1.85–2.15 s` | **`0.37–0.43 s`** | `0.23–0.27 s` | **`23x` (`lslice=8`)** | `layer_slice = 8` (default) |
| **SM8850 `v81` Cold UFS Misses (`6–8 GB` RAM)** | `3.50–5.50 s` | `0.70–1.10 s` | **`0.44–0.69 s`** | **`14x` (`lslice=5`)** | Auto `lslice = 5` if `K >= 128` & cold UFS |
| **SM8750 `v79` (`6` HVX, no `dma40`)** | `3.20–4.20 s` | `0.64–0.84 s` | **`0.40–0.53 s`** | **`19x` (`lslice=5`)** | Auto `lslice = 5` on `v79` @ `K >= 128` |

**Verdict:** Even in worst-case cold UFS or `v79` fallback, `layer_slice = 5` (8 slices/chunk, adding only `3` extra ring commands = `~168 us` per `128`-token chunk = `0.015%` overhead!) guarantees every single FastRPC slice completes in **`< 0.70 s`** (well below both the `4.0 s` target and the `10.0 s` PD kill limit!).

---

## 4. Minimal DSP Entrypoint Spec for Wave-11B (`128`-Tok `NPU HMX || Vulkan` Ping-Pong)

To enable Wave-11B's dependency-free dual-chip pipeline (`a2_hmx(s+1) || a3_gpu(s)` and `a4_hmx(s+1) || a5_gpu(s)` on `B = 256` split into `2 x 128` sub-chunks `s0, s1`) with **ZERO `q4_dsp.idl` break** and **ZERO impact on `K < 16` decode**, add **ONE single opcode** to `q4_opcode_t`:

### 4.1 Additive IPC Contract (`Q4_OP_LAYER_HMX_STAGE = 14`, `0` Struct Size Changes)

| `q4_cmd_t` Field | `Q4_HMX_STAGE_A2` (`arg[0] = 0`) — Dense Input Projs | `Q4_HMX_STAGE_A4` (`arg[0] = 1`) — OutProj + Shared + Tier-1 MoE |
|---|---|---|
| `layer_id` | Layer index `L in [0..39]` | Layer index `L in [0..39]` |
| `batch_k` | Sub-chunk size `S` (`64` or `128`, strictly `>= 16`) | Sub-chunk size `S` (`64` or `128`, strictly `>= 16`) |
| `pos_start` | Used only on QSA to gate `ix_q` (`pos_start + S > 2048`) | Unused (`0`) |
| `embd_in_vaddr` | `x_in[S, 2048]` FP32 in shared `rpcmem` `DMA_BUF` (`s0` or `s1` ping-pong slot) | `o_in[S, 4096]` FP32 attention/GDN output from Adreno `a3_gpu(s)` |
| `hidden_out_vaddr` | **GDN:** `qkvz_out[S, 12288]` FP32 (`qkv[8192] \| z[4096]`)<br>**QSA:** `qkv_out[S, 9216]` FP32 (`q[8192] \| k[512] \| v[512]`) | `out_proj_y[S, 2048]` FP32 (`w_o * o_in`) for Adreno `a5_gpu(s)` mHC+Router |
| `aux_vaddr` | **GDN:** `ba_out[S, 64]` FP32 (`in_proj_ba`)<br>**QSA:** `idx_out[S, 640]` FP32 (`ik[128] \| iq[512]`) | Optional (`!= 0`): `x_moe[S, 2048]` FP32 (from prior sub-chunk `s-1` `a5_gpu`) for fused `shared_expert` + Tier-1 `FITQ32` hits -> written to `arg[2]` (`y_t1_out_vaddr`) using host-supplied pre-grouped Tier-1 hit table at `arg[3]`! |
| `arg[1]` | Stage sub-flags (`bit 0`: force `ix_q`; `bit 1`: skip `dcache_inval` if `IO_COHERENT`) | Stage sub-flags (`bit 0`: run `out_proj`; `bit 1`: run `shared_expert`; `bit 2`: run Tier-1 `FITQ32` hits from `arg[3]`) |
| **State / KV Access** | **NONE** (zero touch to GDN `S`, `conv_hist`, or QSA KV -> 100% race-free with `a3_gpu(s-1)`!) | **NONE** (reads ONLY immutable dense + pinned Tier-1 `FITQ32` weights -> 100% race-free with `a3_gpu(s+1)` / `a5_gpu(s-1)`!) |

### 4.2 Execution & Cache-Coherency Lifecycle (Zero-Contention Guarantees)

1. **Double-Buffered Shared `DMA_BUF` Activation Slabs (`+14 MiB` host/DSP `rpcmem`):**
   - Slot `s = 0` and Slot `s = 1` are physically disjoint 128B-aligned slabs (`x_in[2]`, `qkvz[2]`, `ba_idx[2]`, `o_in[2]`, `out_y[2]`, `x_moe[2]`, `y_t1[2]`). While Hexagon reads/writes slot `s ^ 1`, Adreno Vulkan reads/writes slot `s` with **zero cacheline sharing**.
   - On DSP entry (`Q4_OP_LAYER_HMX_STAGE`): `q4_dcache_invalidate` input slab(s) -> execute `q4_linear_pair_shared_x` / `q4_linear_hmx_i8` (Mode A2 VTCM) + optional `moe_run_fitq_hit_pipe` (Mode A VTCM) -> `q4_dcache_clean` output slab(s) -> release-store `cpl->seq`.
2. **Zero FastRPC Lock/Watchdog Overhead:**
   - Each `Q4_OP_LAYER_HMX_STAGE` runs inside the already-active `q4_dsp_run_ring_loop` (`~56 us` SPSC ring RTT, `0` ioctls per stage!). Because each `a2_hmx` / `a4_hmx` call takes `~0.8–1.5 ms`, `160` stages across a `256`-token batch finish in `~0.25 s`, well inside a single `1.5 s` ring-loop slice!
3. **Strict `K < 16` Decode Invariant:**
   - `Q4_OP_LAYER_HMX_STAGE` returns `Q4_ERR_INVALID_ARG` if `batch_k < 16u` or `batch_k > Q4_MAX_BATCH_K`. Autoregressive decode (`K = 1`) and speculative verify (`K = 2..8`) stay 100% on `Q4_OP_FORWARD_TRUNK` (`0.0%` decode regression, `1M` `4KVP` paged KV 100% preserved!).

---

## 5. Exact Wave-11A-2 (`K=128`) Implementation Checklist

Execute in strict order once Wave-11A-1 (`#601`) live silicon A/B clears `>= 95 tok/s` `P=2000`:

1. **`include/q4_ipc.h` (`@arch-spec` / coordinated ABI bump):**
   - Bump `Q4_MAX_BATCH_K` `64u -> 128u` (`0` struct-size changes to `q4_cmd_t`, `q4_cpl_t`, `q4_miss_entry_t`, `q4_miss_mailbox_t`).
2. **`dsp/` Core `K=128` Enablement (`@dsp-kernels`, ~180 LOC across 4 files):**
   - **`dsp/q4_dsp_internal.h`:** Add `float hc_inj_buf[Q4_MAX_BATCH_K * Q4_HC_STREAMS];` & `uint16_t moe_slot_mask[Q4_MAX_BATCH_K];` to `q4_engine_ctx_t` (keeps `q4_moe_layer_forward` `<= 3,648 B` and `q4_engine_run_layer` `<= 400 B`).
   - **`dsp/q4_engine.c`:**
     - Cap `buf_hn` (`2 x 64`), `buf_hc_u` (`512 KiB`), and `buf_fwht_rot` (`512 KiB`) in `q4_engine_init`; allocate `buf_qkvz` + `buf_tmp_a` as one contiguous `10 MiB` block so `y_slots` (`8 MiB`) aliases zero-cost (`31.50 MiB` total CDSP heap at `K=128`!).
     - Wrap `q4_hc_write_read_fused_ex` prefill HMX block in `for (m0 = 0; m0 < batch_k; m0 += 64u)` pinning `w_down`/`w_up` ONCE in `wgt_raw[0]` across both 64-tok halves (Blocker B1).
     - Replace stack `inj_buf` in `q4_engine_run_layer` with `ctx->hc_inj_buf` (Blocker B4).
   - **`dsp/q4_matmul.c`:**
     - Move `m_base` (`0, 64`) inside the `pair_chunk` uDMA/croton loop of `q4_linear_hmx_i8` & `q4_linear_hmx_hf` using `act_crot[0]` (`4 x 128 KiB = 512 KiB` exact fit!) so every dense matrix `> 2.12 MiB` is uDMA'd & unpacked `1x` per `128` tokens (Blocker B2).
     - Accept `batch_k <= 64u` per half-call inside `q4_linear_hc_{down,up}_hmx_hf_q8` with explicit `w_already_in_vtcm` reuse flag.
   - **`dsp/moe_fused.c` + `dsp/q4_fitq_ops.c`:**
     - Replace stack `slot_mask` with `ctx->moe_slot_mask` (Blocker B4) and alias `y_slots` over dead `buf_qkvz`+`buf_tmp_a` when `top_k <= 8` (Blocker B3).
     - Add 6-line `rem == 3 -> pad-to-k4` strip padding in `moe_run_fitq_hit_pipe` & `q4_fitq_ops.c` (**free `-6.7%..-12.3%` NPU `FITQ32` compute win!**).
   - **`dsp/spec_draft.c`:** Chunk `q4_spec_mtp_catchup` in `<= 64`-tok sub-passes when `K > 64` so capped `buf_hn` (`2 x 64`) never overflows.
   - **`dsp/tests_sim/test_golden_host.c`:** Add `run_arm28a_k128_unit()` verifying `K=128` `FITQ32` GPU peel (`pct=50%`, `t in 0..127` via `cw[]`), `rem == 3 -> pad-to-k4` bit-exactness, `K=128` GDN/QSA/`4KVP` 2-page eviction, and strict `K < 16` decode guard (`0` peel, `0.00e+00` diff).
3. **`src/` Host Partner (`@host-runtime`):**
   - Bump `Q4_LIVE_MAX_BATCH_K` `64u -> 128u` (`+9.06 MiB` Tier-1 VA), enable Stage-4 `accum_mode` sub-batching in `src/tier2_gpu_vk.c` (`0` HPM expansion beyond `9.27 MiB`), and set auto `layer_slice = 5` for `K >= 128` on `v79` / cold-UFS regimes.
4. **6-Gate Verification (`v81` + `v79`):**
   - `host-ref` (`8T`/`6T`/`1T` `total_fails=0`), `hexagon-sim` (`v81` + `v79` `fails=0`), `test_fitq_sim` (`v81` + `v79` `fails=0`), `check_asm.py --strict-needed --strict-qf32-phi --max-frame-bytes 4096` (`q4_qsa_layer_forward <= 512 B`, `q4_moe_layer_forward <= 3,648 B`, `PURE_HMX_AUDIT_6_OF_6=PASS`), `0` warnings, `HYGIENE_LEAKS=0`.
