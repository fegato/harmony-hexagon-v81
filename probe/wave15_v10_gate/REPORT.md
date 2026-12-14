<!-- SPDX-License-Identifier: Apache-2.0 -->
# Wave-15 (`v1.0.0`) Rule #1 Gate, Architecture & Toolchain Audit

**Date:** 2026-12-14  
**Scope:** Pre-implementation Rule #1 ceiling audit, full-system cost accounting, and live Hexagon SDK `6.7.0.0` (`QuIC LLVM Hexagon Clang 21.0.04`) compile probe for the three Wave-15 (`v1.0.0`) pillars.  
**Methodology:** Static source audit of Harmony host/DSP/Android codebases + deterministic byte/bandwidth/flash-wear modeling (`probe/wave15_v10_gate/analyze_gate15_numbers.py`) + non-destructive live `-mv75` / `-mv73` cross-compilation of all `14` C + `4` ASM DSP sources (`probe/wave15_v10_gate/run_tier2_compile_probe.sh`, `check_sdk_tier2.sh`). Zero production files modified; zero ADB calls.

---

## Executive Summary & Rule #1 Verdicts

| Gate | Pillar | Verdict | Real-Data Ceiling / Primary Finding |
|---|---|---|---|
| **15A-1** | **Multi-Cycle Autonomous CDSP Decode Loop** (`N` verify/draft cycles inside 1 RPC with zero host intervention) | **NO-GO** | Physically blocked by ARM64-only `O_DIRECT` UFS `token_embd` (`970 MiB` BF16) + 20.48B Engram PLE (`10.57–40.96 GiB`), plus UTF-8/SSE streaming, B6 stop-strings, `SAM` n-gram overrides, and SM8850's `10.0 s` CDSP PD watchdog (`NG-FASTRPC-10S-WDOG`). Adding a reverse-RPC host fetch mailbox re-introduces the per-cycle host sync it tries to avoid. |
| **15A-2** | **Single-Cycle Fused Spec-Finish Op (`Q4_OP_SPEC_COMMIT_AND_DRAFT`) + `128 KiB` `Q4_RGN_IO_CTRL` Slab + Inline `cpl` Draft Return** | **GO** | Harmony *already* runs a persistent zero-FastRPC SPSC ring (`q4_dsp_run_ring_loop`, `1.5 s` slices). The real remaining overhead is **4 ring RTTs + 6–8 `DMA_BUF_IOCTL_SYNC` ioctls flushing the entire `17.0 MiB` `io_scratch` slab (`102–136 MiB/cycle`) + redundant `320 KiB` `df_taps` DSP L2 clean/inval**. Fusing `COMMIT_STATE + DFLASH2_CONTEXT + DFLASH2_DRAFT` cuts RTTs `4 -> 2`, cuts cache-sync span `102 MiB -> 0.25 MiB` (`-99.75%`), and saves **`~1.5–3.2 ms/cycle` (`~3.1–6.8%` at `40–48 ms/cycle`, `+1.5 to +3.5 tok/s` at `50 tok/s`)** in ~150 LOC with zero ABI break. |
| **15B** | **Multi-Session `Q4PC` L2 SSD `.q4state` v2 Prefix Trees + Android Background Typing Pre-Warm** | **GO** | Strong UX & TTFT win (`20–70 ms` UFS 4.0/4.1 restore vs `~1.0–16.0 s` cold prefill at `2K–16K` ctx). Audit uncovered **two real shipped `.q4pc` v1 bugs**: (1) `Q4IX` FP32 serialization overflows the `17.0 MiB` `io_scratch` cap at **`13,883` tok (10L)** / **`12,620` tok (11L)** (breaking `14,272`-tok `4KVP` & `16K` export!), and (2) flat synchronous `write()` blocks turn end by `~250–600 ms`, duplicates ancestor KV (`-46.2%` write reduction at `16K` via delta KV pages), and pollutes Linux page cache. Typing pre-warm stays **L1 RAM-only** (`0 B` flash wear); heavy-user annual flash wear is **`1.39 TB/yr` (`0.93%` of 150 TBW)**. |
| **15C** | **Tier-2 `Hexagon v75` (`SM8650`/`SM8735`) & `v73` (`SM8550`/`SM8635`/`SM7675`) Toolchain & Runtime Port** | **CONDITIONAL GO** | **Major live toolchain discovery:** ALL **`14/14` C sources compile with `0` errors and `0` warnings** on BOTH `-mv75` and `-mv73`, `libqurt.a` (`qurt_hmx_asm.o`, `qurt_user_dma.o`) and `qurt_user_dma.h` / `qurt_hmx.h` are **100% identical** across `v81/v79/v75/v73`, and `hexagon-sim` (`21.0.04`) natively supports `-mv75` & `-mv73`. ALL **`3,141 / 3,141` (`100.00%`)** ASM errors on BOTH `v75` and `v73` are **one single hardware delta**: `v79+` has dual HVX `(shift)` pipes whereas `v75`/`v73` have `1` `(shift)` pipe (`0` HMX errors, `0` missing opcodes, `0` branches/`.new` hazards in failing packets). **Critical C runtime blocker found:** `moe_fused.c` only supports `nw == 8u || nw == 6u`, causing `4`-HVX `v75`/`v73` to collapse to `1`-thread MoE (`4x` slowdown) unless `nw == 4u` support is added. Conditional on: (1) build-time VLIW dual-shift packet splitter + `hexagon-sim -mv75/-mv73` bit-exact verification, (2) `nw == 4u` MoE/DeltaNet/ViT dispatch, and (3) `4 MiB` VTCM `hmx_a2` fallback for `SM8735`/`SM8635`/`SM7675`. |

---

## Section 1 — Gate 15A: Persistent Zero-IPC Single-RPC CDSP Decode Loop

### 1.1 Ground-Truth Audit of Current Host↔CDSP IPC Architecture

Harmony **already implements a persistent zero-FastRPC SPSC shared-memory ring**:

- **DSP persistent loop (`dsp/q4_dsp_main.c:1923-2054`):** `q4_dsp_run_ring_loop()` executes inside one long-lived FastRPC call (`q4_dsp_run_ring` in `dsp/q4_dsp.idl`), polling `q4_ipc_ring_t` (`52,096 B` in a `64 KiB` uncached RPCMEM buffer, `include/q4_ipc.h:616-662`) with `pause(#16)` / `qurt_timer_sleep`.
- **Host ring pump (`src/fastrpc_bridge.c:3468-3508`):** Dedicated host pthread `dsp_ring_worker_fn()` invokes `q4_dsp_run_ring()` with `slice_us = 1,500,000 us` (`1.5 s`), `idle_exit_us = 250 ms`, `slow_cmd_us = 250 ms`, keeping every FastRPC slice `6.7x` below SM8850's hard `10.0 s` CDSP PD watchdog (`NG-FASTRPC-10S-WDOG`, `AEE_ECONNRESET 0x8000040d`).
- **FastRPC QoS (`src/fastrpc_bridge.c:3918`):** `RPC_POLL_QOS(1000 us)` is already active (`p50 = 56.0 us` re-entry latency). Amortized over `1,500 ms` slices (`~31–37` decode cycles per slice), FastRPC ioctl overhead is **`~0.002 ms/cycle` (`0.004%`)** — effectively **zero FastRPC syscalls on the decode hot path already**.

### 1.2 Exact Per-Cycle IPC, Sync & Serialization Breakdown (DFlash2 `K=4` / `draft_n=3` Greedy Cycle)

Tracing `src/spec_decode.c:1896-2231`, `src/fastrpc_bridge.c:1650-1725, 2416-2433, 8444-8784, 9556-9650`, and `dsp/q4_dsp_main.c:1190-1489` reveals **four** distinct synchronous ring round-trips and hidden cache-maintenance costs on every single greedy DFlash2 verify cycle (`~40–48 ms` v0.7 baseline; `~75–95 ms` V5-A `K=4` roofline):

| Step | Source Call Site | Ring Opcode | Host Pre/Post `DMA_BUF_IOCTL_SYNC` | DSP L2 Cache Ops (`q4_dsp_main.c`) | Measured / Estimated Overhead (`ms/cycle`) |
|---|---|---|---|---|---|
| **1. Draft** | `spec_decode.c:1896` -> `fastrpc_bridge.c:9618-9640` | `Q4_OP_DFLASH2_DRAFT` | `pread` 2 rows (`anchor` + `mask_id`), `6x` copy (`32 KiB`); **`dmabuf_sync_dir(io_scratch, true)` (2 ioctls / `17.0 MiB`)**; **`dmabuf_sync_dir(io_scratch, false)` (2 ioctls / `17.0 MiB`)** just to read **`24 B`** (`out_tokens` + `top16_vals`)! | `inval(embd_in, 32 KiB)` (`L1456`); `clean(out_tokens, 12 B)` + `clean(top16_vals, 12 B)` (`L1478-1484`) | **`~0.60–1.25 ms`** (4 ioctls across `17 MiB` + ring wake + `mask_id` `pread`/copy) |
| **2. Verify** | `spec_decode.c:2054` -> `fastrpc_bridge.c:8634-8784` | `Q4_OP_FORWARD_TRUNK` (`VERIFY_NOMUT \| GREEDY_ARGMAX \| CAPTURE_TAPS`) | `pread` `K=4` `token_embd` (`16 KiB`) + async `K=4` Engram PLE `O_DIRECT` (`64` 4K reads overlapped); **`dmabuf_sync_dir(io_scratch, true)` (2 ioctls / `17.0 MiB`)**; `0` post-sync on greedy inline (`cpl.greedy_toks[0..3]`); on sampled mode: +2 ioctls (`17 MiB`) + `3.88 MiB` logits `memcpy`. | `inval(embd+ple, 32 KiB)`; **`clean(df_taps, 160 KiB)` (`L1228`) even though host NEVER reads `df_taps`!** | **`~0.35–0.75 ms`** (2 ioctls across `17 MiB` + unneeded `160 KiB` `df_taps` L2 clean) |
| **3. Commit** | `spec_decode.c:2188` -> `fastrpc_bridge.c:8444` | `Q4_OP_COMMIT_STATE` | None (`0` ioctls); synchronous ring RTT #3 (`nanosleep(25 us)` poll tail in `fastrpc_bridge.c:1668`). | `q4_engine_commit_state(n_keep)` (`L1273`) + `q4_sync_ring_state` | **`~0.08–0.18 ms`** (ring wake + `nanosleep` jitter + `dsb`) |
| **4. Context** | `spec_decode.c:2192` -> `fastrpc_bridge.c:9556` | `Q4_OP_DFLASH2_CONTEXT` | None (`0` ioctls); synchronous ring RTT #4 (`nanosleep(25 us)` poll tail). | **`inval(df_taps, 160 KiB)` (`L1443`) on the exact `df_taps` the DSP itself just cleaned in Step 2!** | **`~0.12–0.25 ms`** (ring wake + redundant `160 KiB` L2 invalidate + DDR reload) |
| **Hidden Hazard** | `fastrpc_bridge.c:2416-2433, 1707-1719` | `io_scratch_fd` sizing | `io_scratch` = `1,024K embd + 1,024K ple + 1,024K hidden + 7,760K logits[8*248320] + 1,152K cpu_x + 1,024K cpu_y + 4,096K residual_io + 256K dump` = **`17,408 KiB` (`17.00 MiB`)**. Each `dmabuf_sync_dir()` issues `2` kernel ioctls (`DMA_BUF_SYNC_START` + `END`) walking **`272,000` ARM64 cachelines**! | Greedy cycle issues **6 ioctls (`102 MiB` span)**; sampled cycle issues **8 ioctls (`136 MiB` span)**. *(Note: `tests/BENCHMARK_REPORT.md:177` measured `<0.2%` on `312 ms` `K=1`, i.e., `<0.6 ms` for 2 calls -> `~0.9–1.8 ms` for 3–4 calls = `2–4%` of a `45 ms` cycle!)* | Included in Steps 1 & 2 above; total removable IPC/sync ceiling = **`~1.5–3.2 ms/cycle`** |

### 1.3 Physical Blockers Against a Multi-Cycle Autonomous CDSP Loop (`Gate 15A-1: NO-GO`)

Running `N > 1` decode cycles autonomously inside the CDSP without returning to ARM64 host is **physically impossible without regressions**:

1. **`O_DIRECT` UFS `token_embd` (`970 MiB` BF16) + 20.48B Engram PLE (`10.57 GiB` Q4E2 / `40.96 GiB` BF16):** Both tables are read from UFS 4.1 via `pread64()` (`src/engram_ufs.c`). Hexagon cDSP has **zero UFS block-device access**; pinning `token_embd` in DSP VA would steal `970 MiB` from the `3.50 GiB` 32-bit VA ceiling (`v79/v75/v73`) or evict `~15%` of resident MoE experts on `16 GB` devices.
2. **Every verified token needs Layer-1 Engram PLE BEFORE Layer 1 executes:** In `Q4_OP_FORWARD_TRUNK`, all `K` tokens (`cur_tok` + `drafts[0..actual_dn-1]`) require 3-gram hashed PLE rows fetched from UFS before entering the DSP. Thus, the DSP *cannot* launch cycle `t+1` verify without ARM64 performing `O_DIRECT` UFS reads for `drafts[0..actual_dn-1]`.
3. **Host Control-Plane Correctness:** Exact B6 stop-token clamping (`spec_decode.c:2132-2141`), multi-byte UTF-8 / `<think>` tag streaming, HTTP SSE / JNI token callbacks, `stop_strs`, `loop_guard`, `SAM` n-gram draft override, and user cancellation (`abort_flag`) all live on ARM64 and MUST gate `n_keep` *before* `Q4_OP_COMMIT_STATE` (`#432` invariant: never advance GDN state past emitted tokens).
4. **Watchdog & Reverse-RPC Paradox:** Putting a reverse-RPC mailbox (`Q4_MB_FLAG_HOST_EMBD_PLE`) inside a multi-cycle DSP loop re-introduces a synchronous host↔DSP round-trip on every cycle (providing `0` RTT reduction over the 2-op design below) while holding a single FastRPC call open across multiple cycles, increasing exposure to SM8850's `10.0 s` PD watchdog (`NG-FASTRPC-10S-WDOG`).

### 1.4 Recommended Zero-Regression Design (`Gate 15A-2: GO`)

At `spec_decode.c:2185`, right after verify comparison and emission (when `!finished`, `greedy`, `cur_mode == Q4_SPEC_DFLASH2`, and `!sam_hit`), the host **already knows** `n_keep`, `pos`, the next anchor token `cur_tok = next_tok`, and `next_draft_n`. Collapse Steps 3 + 4 + next-cycle Step 1 into **one** fused ring op:

1. **New Ring Opcode (`include/q4_ipc.h`, backward-compatible extension):**
   - `Q4_OP_SPEC_COMMIT_AND_DRAFT = 18` (zero struct size change to `q4_cmd_t` / `q4_cpl_t` / `q4_ipc_ring_t`; host checks capability bit `Q4_FEAT_FUSED_SPEC_COMMIT_DRAFT` in `ring->hw_caps` and falls back to 3 separate ops on older `.so`).
   - Command fields: `cmd.n_keep = n_keep`, `cmd.pos = pos`, `cmd.draft_steps = next_draft_n`, `cmd.embd_in_vaddr = io_ctrl_dsp_va + OFF_ANCHOR_EMBD` (single `4 KiB` BF16 row for `next_tok`), `cmd.arg[0] = df_ctx_flags`, `cmd.arg[7] = 1ULL` (BF16).
   - DSP execution (`dsp/q4_dsp_main.c`):
     1. `q4_engine_commit_state(&s->engine, cmd->n_keep)`
     2. `q4_spec_dflash2_context(&s->engine, ...)` — reads `df_taps` **directly from hot DSP L2** (`0` clean in verify when `Q4_STEP_FLAG_TAPS_DSP_LOCAL` is set; `0` invalidate in context -> eliminates `320 KiB` L2 clean+inval per cycle!).
     3. `q4_spec_dflash2_draft(&s->engine, ...)` — uses **DSP-cached `mask_id` embedding** (`4 KiB` BF16 uploaded once at init via `Q4_OP_INIT_SESSION` / `Q4_OP_SET_DFLASH2_MASK`, eliminating `mask_id` host `pread` + `6x` `memcpy` every cycle!) and writes `draft_toks[0..nd-1]` into **`cpl->greedy_toks[0..nd-1]`** and `draft_probs[0..nd-1]` into **`cpl->greedy_top1_f16[0..nd-1]`** with `cpl->flags |= Q4_CPL_FLAG_GREEDY_INLINE` (**`0` post-draft `dmabuf_sync_dir` ioctls!**).
2. **Split Tiny `128 KiB` `Q4_RGN_IO_CTRL` Fast-Sync RPCMEM Buffer (`src/fastrpc_bridge.c`):**
   - Separate the tiny per-step inputs (`embd_in[8]` = `32 KiB` BF16, `ple_emb[8]` = `32 KiB` BF16, `pos_3d[8]` = `96 B`, `anchor_embd[1]` = `4 KiB`, `out_tokens` = `256 B` -> total **`128 KiB`** aligned) out of the `17.0 MiB` `io_scratch` slab (which keeps large `logits[8*248320]` + `residual_io` + `dump` synced ONLY on sampled/debug calls!).
   - Reduces `DMA_BUF_IOCTL_SYNC` cache-maintenance span from **`102.0 MiB/cycle` -> `0.25 MiB/cycle` (`-99.75%`)** on greedy verify cycles!
3. **Adaptive Ring Poll Tail (`src/fastrpc_bridge.c:1668`):**
   - Replace fixed `nanosleep(25 us)` after 2000 spins with a 2-tier backoff (`10 us` sleep for first `2 ms`, then `50 us`), trimming `~0.08–0.15 ms` wake jitter across the remaining 2 RTTs.
4. **Watchdog & Graceful Cancellation Guarantee:**
   - Every single ring op remains bounded to `<= 1` verify (`~35–85 ms`) or `<= 1` fused commit+draft (`~5–8 ms`), staying strictly inside `q4_dsp_run_ring_loop()`'s `1.5 s` cooperative slice (`6.7x` margin under `NG-FASTRPC-10S-WDOG`).
   - Host cancellation sets `ring->abort_flag = 1` (`__ATOMIC_RELEASE`), checked between every trunk layer (`~1.0 ms` latency) and before `dflash2_draft` inside `Q4_OP_SPEC_COMMIT_AND_DRAFT` (guaranteeing commit completes cleanly if requested, or aborts draft immediately with `Q4_ERR_WATCHDOG` / `Q4_ERR_ABORTED`).

**Gate 15A Net Win Summary:**
- Ring RTTs/cycle: `4 -> 2` (`-50%`)
- `DMA_BUF_IOCTL_SYNC` span/cycle (greedy): `102.0 MiB -> 0.25 MiB` (`-99.75%`)
- DSP L2 `df_taps` flush+inval/cycle: `320 KiB -> 0 B`
- Estimated real-silicon savings: **`~1.5–3.2 ms/cycle`** (`+1.5 to +3.5 tok/s` on a `~50 tok/s` `45 ms/cycle` baseline; `+0.9 to +1.8 tok/s` at `~80 ms/cycle` V5-A `K=4`).
- Full-system cost: `+128 KiB` RPCMEM (`0.0008%` of 16 GB RAM), `0` SM/HVX contention, `0` watchdog risk, `~150` LOC.

---

## Section 2 — Gate 15B: Multi-Session `Q4PC` L2 SSD `.q4state` v2 Prefix Trees & Background Typing Pre-Warm

### 2.1 Audit of Shipped `Q4PC` v1 (`src/prefix_cache.c` & `src/fastrpc_bridge.c`)

Inspecting `src/prefix_cache.c:730-960`, `src/fastrpc_bridge.c:6222-6360, 6667`, and `dsp/qsa_attn.c:4300-4511` revealed **five concrete bottlenecks and two live bugs** in shipped `.q4pc` v1:

1. **Bug #1 — Silent `Q4IX` Export Failure Past `13,883` Tokens (`fastrpc_bridge.c:6251-6257, 6667` + `dsp/qsa_attn.c:4304-4394`):**
   - `q4_qsa_idx_pack_state()` serializes QSA block-indexer vectors in **FP32** (`512 B/block = 128 B/tok/slot` -> `1,280 B/tok` for `10` QSA slots + `55,488 B` fixed header/`buf_r_mtp`/`ix_dead`/`ix_tail`), even though on-device `ext40` / `ix_pooled_bf16` stores **BF16** (`256 B/block`).
   - Export writes `Q4IX` into `senv.aux_scratch_bytes = eng->io_lo.total_bytes` = **`17,825,792 B` (`17.00 MiB`)**.
   - At `sl = 13,884` tokens (`10L QSA`, `msl=0`) or `sl = 12,621` tokens (`11L QSA+MTP`), `Q4IX` exceeds `17.00 MiB` -> `q4_qsa_idx_pack_state()` returns `0` -> `q4_dsp_sync_export_state()` **fails closed (`-1`)**. Even the shipped `4KVP` resident cap (`14,272` tokens) fails export (`Q4IX_F32 = 17.47 MiB > 17.00 MiB`)!
2. **Bug #2 — Hard `max_safe = 14,272` Cutoff Under `4KVP` Paged KV (`fastrpc_bridge.c:6244-6249`):**
   - Export rejects any session with `sl > ring_cap - 64` (`14,272` tokens) because pages `[0 .. evicted_pages-1]` already spilled into the host-side `4KVP` cold KV arena. Merging cold host pages + resident DSP ring pages removes this cap cleanly for `16K+` sessions.
3. **Synchronous Buffered `write()` Turn-End Stall & Page-Cache Bloat (`prefix_cache.c:859-871`):**
   - `pc_save_impl()` computes full-payload `SHA-256` and runs blocking buffered `write()` on `78–218 MiB` right on the turn-completion thread (`~250–600 ms` stall) without `O_DIRECT` or `POSIX_FADV_DONTNEED`, injecting `~100–200 MiB` of dirty Linux page cache per save (increasing Android `lmkd` pressure on 12–16 GB phones).
4. **Flat Redundant Ancestor KV Duplication + Uncompacted `df_kv_ring`:**
   - Every multi-turn save re-writes the entire ancestor KV (`[0..parent_len)`) and dumps all `2,064` `df_kv_ring` slots (`10.08 MiB`) even at `ctx = 512` (`7.58 MiB` pure zeros!).
5. **Missing `.q4sc` Dense Overlay Digest in `model_fp_sha256` Isolation:**
   - `q4_pc_hdr_t` isolates `model_fp_sha256`, `kv_format`, `gdn_state_dtype`, `moe_top_k/k_train/norm_cal`, and rejects visual pad tokens (`248056`/`248057`), but must also mix the active `.q4sc` dense overlay SHA-256 + `has_dflash2` into the composite fingerprint so switching between baseline and `V5-A` / `FITQ-overlay` never restores mismatched recurrent state!

### 2.2 Exact State Size, UFS 4.0/4.1 Latency & Flash-Wear Accounting

All figures verified by `probe/wave15_v10_gate/analyze_gate15_numbers.py` (`K8V4_G64 = 800 B/tok/layer`, `10` QSA layers + DFlash2, `msl = 0`):

- **Fixed Recurrent Components (Independent of `ctx`):**
  - `gdn_s` (FP32, `30 × 32 × 128 × 128 × 4 B`): **`60.00 MiB`** (`62,914,560 B`)
  - `gdn_conv` (FP32, `30 × 3 × 8,192 × 4 B`): **`2.8125 MiB`** (`2,949,120 B`)
  - `ple_conv` (FP32, `Q4_PLE_CONV_HIST=9 × 8,192 × 4 B`): **`0.2812 MiB`** (`294,912 B`)
  - `df_kv_ring` (`5 × 2 × min(ctx, 2064) × 2 × 128 × 2 B`) + `df_ring_tags`: **`2.50 MiB`** @ `512` ctx up to **`10.09 MiB`** @ `>= 2,064` ctx (v1 always writes full `10.09 MiB`)
  - `q4ix_fixed` (`hdr + buf_r_mtp[8192] + 11 × (slot_hdr + ix_dead + ix_tail)`): **`0.053 MiB`** (`55,488 B`)

| Context (`tok`) | QSA KV (`K8V4_G64`, 10L) | `Q4IX` FP32 (v1) | `Q4IX` BF16 (v2, 0-loss) | Shipped `.q4pc` v1 (10L / 11L) | `.q4state` v2 Full Restore | `.q4state` v2 Incremental Write (`+512` tok turn) | UFS 4.0 Read (`3.0 GB/s`) | UFS 4.1 Read (`3.8 GB/s`) | Cold Prefill Saved (`@1000 tok/s`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **512** | `3.91 MiB` | `0.68 MiB` | `0.37 MiB` | `77.77` / `78.23 MiB` | **`69.88 MiB`** | `69.82 MiB` | **`23.3 ms`** | **`18.4 ms`** | `~510 ms` |
| **2,048** | `15.62 MiB` | `2.55 MiB` | `1.30 MiB` | `91.37` / `93.19 MiB` | **`90.05 MiB`** | `77.33 MiB` | **`30.0 ms`** | **`23.7 ms`** | `~2,050 ms` |
| **4,096** | `31.25 MiB` | `5.05 MiB` | `2.55 MiB` | `109.51` / `113.13 MiB` | **`107.01 MiB`** | `77.41 MiB` | **`35.7 ms`** | **`28.2 ms`** | `~4,100 ms` |
| **8,192** | `62.50 MiB` | `10.05 MiB` | `5.05 MiB` | `145.77` / `153.02 MiB` | **`140.78 MiB`** | `77.41 MiB` | **`46.9 ms`** | **`37.0 ms`** | `~8,200 ms` |
| **14,272** | `108.89 MiB` | `17.47 MiB`* | `8.76 MiB` | *FAILS v1 (`>17 MiB`)* | **`190.90 MiB`** | `77.41 MiB` | **`63.6 ms`** | **`50.2 ms`** | `~14,300 ms` |
| **16,384** | `125.00 MiB` | `20.05 MiB`* | `10.05 MiB` | *FAILS v1 (`>17 MiB`)* | **`208.31 MiB`** | `77.41 MiB` | **`69.4 ms`** | **`54.8 ms`** | `~16,400 ms` |

*\*Note on total wall-clock warm TTFT:* End-to-end L2 restore time = `UFS O_DIRECT read (18–70 ms)` + `RPCMEM copy + DMA_BUF_IOCTL_SYNC + Q4_OP_SYNC_STATE DSP L2 invalidate (~40–85 ms)` + `1-token suffix prefill (~35–45 ms)` = **`~95–200 ms` total TTFT even at `16K` context** (vs `~16 s` cold prefill = **`~80x` TTFT speedup**!).  
*\*Note on `gdn_s` FP32 -> FP16/BF16 disk compression:* Keeping `gdn_s` lossless FP32 (`60.00 MiB`) is the **mandatory v2.0 default**; optional FP16/BF16 disk compression (`30.00 MiB`, saving another `30 MiB/turn`) MUST be gated behind a real-checkpoint greedy-parity + cosine (`>= 0.9999`) check across `4K–16K` turns before enabling.

**Write Amplification & Flash Endurance Bounds:**
- **10-turn chat (`512 -> 5,120` tok, `+512` tok/turn):** `981.7 MiB` (v1 flat) -> **`758.8 MiB` (`-22.7%`)** with v2 delta KV + FP32 GDN (`458.8 MiB`, `-53.3%`, if FP16 GDN later passes parity).
- **20-turn long chat (`800 -> 16,000` tok, `+800` tok/turn):** `2,952.3 MiB` (`2.88 GiB`) -> **`1,587.3 MiB` (`1.55 GiB`, `-46.2%`)** with v2 delta KV + FP32 GDN.
- **Annual TBW Budget (Heavy User: `50` turn checkpoints/day @ `80 MiB` avg v2 delta):** **`1.392 TB/year`** = **`0.93%`** of a conservative `150 TBW` 512 GB UFS 4.0/4.1 TLC flash endurance rating.
- **Hard Flash-Wear Guardrails:**
  1. **Typing pre-warm NEVER writes to UFS** (`0 B` flash wear from typing!).
  2. Default L2 disk quota = **`2.0 GiB`** (configurable `0.5–8.0 GiB`) with reference-counted LRU GC on unreferenced radix subtrees.
  3. Minimum delta guard: skip disk checkpoint if `delta_tokens < 64` unless `onPause` / conversation switch.

### 2.3 `.q4state` v2 Prefix-Tree Format & Architecture (`GO`)

- **Directory Layout (`<cache_dir>/q4state_v2/`):**
  - `tree.idx`: Append-only / atomically-renamed binary radix catalog mapping `(session_fp_sha256, prefix_sha256, parent_node_id, n_tokens)` -> `node_id`, `anchor_kind`, `refcount`, `last_used_ns`, `disk_bytes`.
  - `kv_<node_id>.q4kv`: **4 KiB-aligned `O_DIRECT` immutable delta KV + `Q4IX_BF16` chunk** storing ONLY pages `[parent_n_tokens .. node_n_tokens)` (`64`-token page granularity; zero duplication across branched edits or multi-turn continuations!).
  - `rec_<node_id>.q4rec`: **4 KiB-aligned `O_DIRECT` leaf recurrent snapshot** (`q4_state_v2_hdr_t` 4 KiB padded + `tokens_delta[]` + `gdn_s` + `gdn_conv` + `ple_conv` + compacted `df_kv_ring[min(ctx,2064)]` + `df_ring_tags` + `q4ix_fixed` + trailing `SHA-256` digest).
  - **Read Path (Restore):** Walk parent chain `root -> ... -> leaf` (typically `2–5` immutable `.q4kv` chunks) using `O_DIRECT` scatter-read directly into a `4 KiB`-aligned staging buffer (or directly into `kv_slab` per-layer page slots!), read leaf `.q4rec` into `state_slab`, and execute `Q4_OP_SYNC_STATE(dir=1)` with `Q4IX_BF16` unpack (`dsp/qsa_attn.c:4396`, adding `Q4_SYNC_IDX_VER = 2` BF16 flag — halves `Q4IX` size and lifts the `io_scratch` ceiling from `13,883` -> **`27,766` tokens**!).
  - **Write Path (Zero Turn-End Stall):** Copy/move exported state into a bounded 1-slot background writer queue (`pthread`, `SCHED_BATCH` / `nice +10`), compute `SHA-256` off the inference thread, write via `O_DIRECT` (`posix_memalign(4096)`) to `.tmp`, `fdatasync()`, atomic `rename()`, and `posix_fadvise(..., POSIX_FADV_DONTNEED)` on fallback paths.
  - **Strict Isolation Fingerprint (`session_fp_sha256`):**
    `SHA256(model_q4rm_sha256 || dense_overlay_q4sc_sha256 || kv_format || gdn_state_dtype || moe_top_k || moe_k_train || moe_norm_cal || has_dflash2 || has_mtp || q4state_schema_ver)`. Rejects any prefix containing visual pad tokens (`248056`, `248057`).

### 2.4 Android `ChatScreen` / `HarmonyViewModel` Background Typing Pre-Warm FSM

Hooks cleanly into existing `HarmonyViewModel.kt:557` (`updateComposerText`) and conversation switching without modifying `/v1/chat/completions` semantics:

1. **New Native & HTTP Endpoint (`src/http_server.c` + `src/android_jni.c`):**
   - `POST /api/prewarm` (`{"conversation_id": "...", "messages": [...], "draft_text": "...", "priority": "switch"|"typing"}`) and JNI `nativePrewarm(promptTokens[], abortSeq)`.
   - Guarded by **`pthread_mutex_trylock(&srv->gen_mu)`** — if active generation is running, returns `202 Busy (skipped)` immediately (`0 ms` contention!).
2. **State Machine (`IDLE -> RESTORING_L2 -> PREFILLING_SLICE -> WARM_L1 -> CANCELLED`):**
   - **Trigger A — Conversation Switch (`switchConversation()`):** Immediately restores the conversation's latest `.q4state` v2 leaf from UFS into L1 RAM / DSP state (`~45–150 ms`, zero NPU prefill compute!).
   - **Trigger B — Typing Debounce (`updateComposerText()`):**
     - Cancel any in-flight typing pre-warm immediately when user edits earlier text or taps `sendMessage()` (sets atomic `prewarm_abort_seq++`; checked between every **`32`-token** prefill slice -> **`< 15 ms` cancel latency**!).
     - Start **`400 ms`** debounce timer after `draft_text.length >= 12` chars (or whitespace/punctuation boundary).
     - Tokenize full chat template up to `draft_text`, **drop the trailing `2` tokens** (`[0 .. len - 2]`) so a half-typed BPE word is NEVER merged incorrectly into the cached prefix!
     - Prefill ONLY the uncached suffix `[l1_matched_len .. len - 2)` in `32`-token interruptible slices, parking the warmed state in **L1 RAM / active DSP slot ONLY (`0 B` UFS write!)**.
   - **Send Hit:** When user taps Send, `draft_text` completes the final `2` tokens + `<|im_end|>\n<|im_start|>assistant\n` (`~6–10` tokens total -> **`~25–50 ms` TTFT**, perceptual instant first token!).
3. **Thermal / Battery / Memory Safety Gate (Android `PowerManager` + `/proc/meminfo`):**
   - Automatically suppresses `typing` pre-warm (while keeping zero-compute L2 restore on conversation switch!) whenever: `PowerManager.currentThermalStatus >= THERMAL_STATUS_MODERATE (2)`, `isPowerSaveMode == true`, battery `< 15%` unplugged, or `/proc/meminfo` `MemAvailable < 1,024 MiB`.

---

## Section 3 — Gate 15C: Tier-2 `Hexagon v75` (`SM8650`/`SM8735`) & `v73` (`SM8550`/`SM8635`/`SM7675`) Live Toolchain Compile Probe

### 3.1 Live Toolchain Environment & Probe Results

Executed non-destructively via `probe/wave15_v10_gate/run_tier2_compile_probe.sh` & `check_sdk_tier2.sh` using Hexagon SDK `6.7.0.0` (`QuIC LLVM Hexagon Clang 21.0.04`, `hexagon-sim 21.0.04`) with identical production flags (`-mhvx -mhvx-length=128B -mhmx -O3 -G0 -Wall -Wextra -DQ4_DSP_ENABLE_V81_ASM=1`) against all `14` C + `4` ASM DSP sources (`0` edits to `dsp/`):

| Target Arch | Target Silicon (`>= 12 GB` devices) | SDK `libqurt.a` Shims (`ar t`) | `qurt_user_dma.h` / `qurt_hmx.h` vs `v81` | `hexagon-sim` Support | C Sources (`14`) | ASM Sources (`4`, `36,523` LOC) |
|---|---|---|---|---|---|---|
| **`-mv75`** | `SM8650` (8 Gen 3), `SM8735` (8s Gen 4) | `qurt_hmx_asm.o`, `qurt_user_dma.o` (**FOUND**) | **0-byte diff** (`18` `qurt_hmx*` decls) | **Native `-mv75`** | **`14 / 14 PASS` (`0` err, `0` warn)** | **`0 / 4 PASS` (`3,141` err, `0` warn)** |
| **`-mv73`** | `SM8550` (8 Gen 2), `SM8635` (8s Gen 3), `SM7675` (7+ Gen 3) | `qurt_hmx_asm.o`, `qurt_user_dma.o` (**FOUND**) | **0-byte diff** (`18` `qurt_hmx*` decls) | **Native `-mv73`** | **`14 / 14 PASS` (`0` err, `0` warn)** | **`0 / 4 PASS` (`3,141` err, `0` warn)** |

**All 14 C sources passed cleanly (`0` errors, `0` warnings) on BOTH `-mv75` and `-mv73`:**
`q4_dsp_skel.c`, `q4_iq_tables.c`, `q4_dequant_ref.c`, `q4_fitq_ops.c`, `q4_matmul.c`, `q4_engine.c`, `vtcm_mgr.c`, `dma_engine.c`, `q4_dsp_main.c`, `moe_fused.c`, `deltanet_hmx.c`, `qsa_attn.c`, `spec_draft.c`, `vision_vit.c`.

### 3.2 Root-Cause Breakdown of All `3,141` ASM Errors (`-mv75` == `-mv73` Bit-Identical!)

Automated log analysis across all 4 `.S` files on BOTH `-mv75` and `-mv73` proved **100.000% (`3,141 / 3,141`)** of errors share **one single architectural cause**:

> **Hexagon `v79`/`v81` introduced a 2nd HVX `(shift)` execution pipe**, allowing two `(shift)`-class instructions (`vasl`, `vlsr`, `vadd.qf32`, `vsub.qf32`, QF32/FP32 conversions) in one VLIW packet. **Hexagon `v75` and `v73` have only `1` HVX `(shift)` pipe.**

| ASM File | LOC | `.macro` Defs | Total Errors (`v75` & `v73`) | Non-Dual-`(shift)` Errors | Direct Source Packets | Unique Macro-Body Templates | Packets w/ `>=3` `(shift)` | Packets w/ Branches / `.new` | Packets w/ `:endloop` | Packets w/ `vmem` | Top Conflicting `(shift)` Ops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dsp/asm/hmx_gemm_v81.S` | `5,547` | `14` | **`188`** | **`0`** | `61` | `~17` | `0` | `0` / `0` | `1` | `49` | `vasl` (142), `vlsr` (125), `vadd.qf32` (21) |
| `dsp/asm/hvx_dequant_iq.S` | `11,700` | `56` | **`482`** | **`0`** | `39` | `~86` | `0` | `0` / `0` | `1` | `24` | `vlsr` (333), `vasl` (313), `vsub.qf32` (167) |
| `dsp/asm/hvx_elem_v81.S` | `16,110` | `40` | **`1,994`** | **`0`** | `248` | `~364` | `0` | `0` / `0` | `1` | `50` | `vadd.qf32` (963), `vsub.qf32` (712), `vasl` (122) |
| `dsp/asm/hvx_fitq_v81.S` | `3,166` | `12` | **`477`** | **`0`** | `0` | `~57` | `0` | `0` / `0` | `0` | `94` | `vasl` (523), `vlsr` (367), `vsub.qf32` (32) |
| **TOTAL** | **`36,523`** | **`122`** | **`3,141`** | **`0`** | **`348`** | **`~524`** | **`0`** | **`0` / `0`** | **`3`** | **`217`** | **100.0% dual-`(shift)` HVX resource conflict** |

**Key Positive Confirmations from Live `-mv75` / `-mv73` Assembly:**
1. **`0` HMX Instruction Errors:** Every single HMX instruction in `hmx_gemm_v81.S` (`mxacc`, `activation.ub`, `weight.b`, `:deep`, `:2x1`, `q6_hmx`, croton loads/stores) assembled cleanly with **zero** errors on BOTH `-mv75` and `-mv73`!
2. **`0` Missing HVX/Scalar Opcodes:** Every single HVX instruction (`vlut32`, `vdelta`, `vrdelta`, `vrmpy`, `vmpyie`, `vmpyieo`, `vadd.qf32`, etc.) exists on BOTH `-mv75` and `-mv73`!
3. **`0` Control-Flow / `.new` Hazards in Failing Packets:** Every failing packet has strictly `2` `(shift)` ops, `0` branches/jumps/loop-setup ops, `0` `.new` predicate/register dependencies, and only `3` `:endloop` tags across all 36,523 LOC.
4. **Build-Time Deterministic Packet-Splitter Viability (`~200` LOC):** Instead of manually editing `~872` source packet sites (and risking `v81`/`v79` pcycle regressions!), `dsp/build_dsp.sh` can pipe `hexagon-clang -E` preprocessed `.s` output through a deterministic Python VLIW dual-shift splitter (`tools/split_hvx_dual_shift.py`) ONLY when building `-mv75` or `-mv73`:
   - Keeps `dsp/asm/*.S` **100% untouched for `v81`/`v79`** (`0` regression risk on SM8850/SM8750!).
   - For each `{ ... }` packet containing two `(shift)` instructions `(s1, s2)`, tracks HVX register read/write sets (`v0..v31`, `v0:1..v30:31`, `q0..q3`, plus `vmem` store sources), places `s1` + non-conflicting co-packed ops in Half-Packet 1 and `s2` (+ any co-packed op with WAR on `s2`'s source or `:endloop0/1` tag) in Half-Packet 2.
   - Immediately verifiable bit-for-bit on **`hexagon-sim -mv75` and `hexagon-sim -mv73`** using the existing `test_kernels_sim` suite BEFORE touching physical silicon!

### 3.3 Critical Runtime & Microarchitectural Gaps Beyond Compilation

Even after compiling cleanly, a live code audit of `dsp/` and `src/` uncovered **six critical runtime gaps** that WOULD break or cripple performance on `v75` (`4` HVX units) and `v73` (`4` HVX units):

| # | File & Exact Lines | Shipped Behavior (`v81` / `v79`) | Impact on `v75` (`4` HVX) & `v73` (`4` HVX) | Exact Required Fix |
|---|---|---|---|---|
| **1** | `dsp/moe_fused.c:1868, 1904, 2094, 2129, 2393, 3116` | Hardcodes `if (nw == 8u) ... else if (nw == 6u) ...` (`pipe_nw == 8u \|\| pipe_nw == 6u`). | **CATASTROPHIC `4x` MoE SLOWDOWN!** When `nw == 4u`, fused multi-thread FITQ MoE is bypassed and collapses to `1`-thread portable mode (`moe_fitq_layer_pipe_worker(p, 0u, 1u)`). | Add `else if (nw == 4u)` branch: `2+2` Gate/Up workers (`256` rows/worker) + `4x1` Down bands (`512` rows/worker — cleaner & zero remainder vs `nw == 6u`!). |
| **2** | `dsp/deltanet_hmx.c:943-951` | `#if __HEXAGON_ARCH__ < 81` sets `Q4_DN_WAVE_HEADS = 6u`, `Q4_DN_N_WAVES = 6u`, `Q4_DN_COMMIT_HEADS = 6u`. | On `4` HVX threads, `6` heads/wave causes a `4 + 2` tail stall on every wave (`-33%` DeltaNet throughput!). | Split `#if __HEXAGON_ARCH__ < 79` -> `Q4_DN_WAVE_HEADS = 4u`, `Q4_DN_N_WAVES = 8u`, `Q4_DN_COMMIT_HEADS = 4u` (`32/4 = 8` & `960/4 = 240` exact zero-tail waves!). |
| **3** | `dsp/q4_dsp_main.c:1707, 1718, 209-214` | `#if __HEXAGON_ARCH__ < 81` defaults `n_workers = 6u` and reports `dsp_arch_rev = 0x79u`; idle power path (`L209`) calls `HAP_power_set_HMX_v2` without `HAP_power_set_HMX` fallback. | Wrong `dsp_arch_rev` telemetry; spawns `6` threads competing for `4` HVX units; `turbo=0` HMX power-down may return `AEE_EUNSUPPORTED` on older `SM8550` (`v73`) DSP firmware. | Dispatch `__HEXAGON_ARCH__ == 75` (`4u`, `0x75u`) & `== 73` (`4u`, `0x73u`); mirror `L192-196` `HAP_power_set_HMX` fallback into `L209-214` idle path. |
| **4** | `dsp/q4_matmul.c:6149`, `dsp/q4_engine.c:571`, `dsp/vision_vit.c:921` | `v79` `nw == 6u` work-split assumptions (`splits = 3u`, `w_inj` overlap, `VIS_HMX_SUPER_PAIRS = 3u`). | Sub-optimal load balance / thread tail stalls on `nw == 4u`. | Add `nw == 4u` paths (`splits = 1u` for 4 bands = `1` band/worker; `VIS_HMX_SUPER_PAIRS = 2u` for `4` HVX workers). |
| **5** | `dsp/vtcm_mgr.c:93-200` | `vtcm_bytes >= 8000 KiB` enables full Mode A/A2/B/C/D; `< 8000 KiB` sets **`hmx_a2.ready = 0` and `vis.ready = 0`**. | `SM8650` & `SM8550` (`8 MiB` VTCM) work at full Mode A2/D. **`SM8735` (4–8 MiB), `SM8635` (4 MiB), and `SM7675` (4 MiB)** lose Deep-HMX prefill & Mode D ViT unless a `4 MiB` Mode A2 overlay (`2 MiB` staging + `1 MiB` act + `1 MiB` acc) is added! | Add `>= 3800 KiB` compact Mode A2 tile layout in `vtcm_mgr.c` (preserving `8 MiB` path untouched) so `4 MiB` Tier-2 SKUs still use HMX prefill. |
| **6** | `src/fastrpc_bridge.c:762, 957, 1020, 2444, 3686-3915, 4535, 4603` + `dsp/build_dsp.sh` | Binary `q4_arch_is_v79()` vs `v81`; only selects `libq4_dsp_skel_v81.so` or `_v79.so`. | Cannot load `v75` or `v73` DSP skeletons; must map SoC / `dsp_arch` -> `{v81, v79, v75, v73}` and disable `dma40` (`EXT_VA40`) + `ensure_kv_idx_ext40` on all `< 0x81` arches (`dma_engine.c:95` already guards `VA40` with `#if __HEXAGON_ARCH__ >= 81` and uses standard Type-0 1D uDMA on `v75`/`v73`!). | Generalize `is_v79` -> `q4_dsp_arch_t` enum (`Q4_ARCH_V81/V79/V75/V73`), add `build_dsp.sh` targets `v75` & `v73` with `split_hvx_dual_shift.py`, package `libq4_dsp_skel_{v75,v73}.so` in APK. |

### 3.4 Honest Tier-2 Effort & Performance Roofline Re-Assessment

- **Why `docs/SUPPORTED_DEVICES_MATRIX.md` underestimated port effort:** Earlier documentation estimated `1–2 days` assuming `-mv75`/`-mv73` was primarily a build-flag change. Live compilation proved `3,141` dual-`(shift)` HVX packet errors across `36,523` LOC of `.S` assembly plus the `nw == 4u` MoE single-thread collapse in `dsp/moe_fused.c`.
- **Revised Realistic Port Effort (using Build-Time Packet Splitter + `hexagon-sim` Gate):**
  - `tools/split_hvx_dual_shift.py` + `dsp/build_dsp.sh` (`v75`/`v73` targets) + `hexagon-sim -mv75/-mv73` `test_kernels_sim` bit-exact verification: **`1.5–2.0` eng-days**
  - `nw == 4u` dispatch in `moe_fused.c`, `deltanet_hmx.c`, `q4_dsp_main.c`, `q4_matmul.c`, `q4_engine.c`, `vision_vit.c` + `HAP_power_set_HMX` idle fallback + `4 MiB` VTCM compact Mode A2: **`1.5–2.0` eng-days**
  - `src/fastrpc_bridge.c` 4-arch `.so` loader + APK packaging + physical `SM8650` (`v75`) / `SM8550` (`v73`) silicon validation: **`1.0–1.5` eng-days**
  - **Total:** **`~4–5.5` eng-days** to unlock **`45+` additional `>= 12 GB` flagship/upper-midrange devices** (`Galaxy S24/S23 Ultra`, `OnePlus 12/11`, `Xiaomi 14/13`, `Redmagic 9/8 Pro`, `POCO F7/F6`, `OnePlus Nord 4`).
- **Expected Tier-2 Decode Roofline (`IQ3_XXS` / FITQ + DFlash2, `3.50 GiB` 32-bit VA):**
  - Splitting dual-`(shift)` adds `+1` VLIW cycle on conflicting HVX pairs (`~8–15%` raw HVX compute overhead on `hvx_fitq`/`hvx_elem`, `< 5%` on HMX-bound `hmx_gemm`), partially hidden behind LPDDR5X bandwidth (`76.8 GB/s` on `SM8650`, `67.2 GB/s` on `SM8550`).
  - Realistic steady-state decode (4 HVX, 1 HMX, `8 MiB` VTCM): **`~24–32 tok/s` on `SM8650` (`v75`)** and **`~19–26 tok/s` on `SM8550` (`v73`)**; **`~14–20 tok/s` on `4 MiB`-VTCM `SM8635`/`SM7675`** once `nw == 4u` MoE is wired!

### 3.5 Line-by-Line Tier-2 Porting Checklist

1. **Build & ASM Splitter:**
   - [ ] Author `tools/split_hvx_dual_shift.py` (parse `{ ... }` packets on preprocessed `.s`, verify exact HVX register read/write sets `v0..v31`/`v0:1..v30:31`/`q0..q3`, preserve `:endloop0/1` on second half-packet, assert `0` remaining dual-`(shift)` packets).
   - [ ] Extend `dsp/build_dsp.sh` to support `ARCH=v75` (`computev75`, `-mv75`) and `ARCH=v73` (`computev73`, `-mv73`) invoking the splitter strictly for `< 79` targets (leaving `v81`/`v79` byte-identical).
   - [ ] Run `hexagon-sim -mv75` and `hexagon-sim -mv73` on `test_kernels_sim` (all HVX/HMX/FITQ/DeltaNet/IQ/elem kernels) and require `100%` bit-exact / cosine `>= 0.99999` pass.
2. **DSP C Runtime (`nw == 4u`, Power, VTCM):**
   - [ ] `dsp/moe_fused.c:1868, 1904, 2094, 2129, 2393, 3116`: implement `nw == 4u` (`2+2` Gate/Up, `4x1` Down bands) fused hit-pipe.
   - [ ] `dsp/deltanet_hmx.c:943-951`: add `#if __HEXAGON_ARCH__ < 79` -> `Q4_DN_WAVE_HEADS=4u`, `Q4_DN_N_WAVES=8u`, `Q4_DN_COMMIT_HEADS=4u`.
   - [ ] `dsp/q4_dsp_main.c:1707, 1718`: set `n_workers = 4u` and `dsp_arch_rev = 0x75u` / `0x73u` for `v75`/`v73`.
   - [ ] `dsp/q4_dsp_main.c:209-214`: add `HAP_power_set_HMX` fallback on `HAP_power_set_HMX_v2` failure in the `turbo=0` idle path.
   - [ ] `dsp/q4_matmul.c:6149`, `dsp/q4_engine.c:571`, `dsp/vision_vit.c:921`: add `nw == 4u` work splits (`splits=1u`, `VIS_HMX_SUPER_PAIRS=2u`).
   - [ ] `dsp/vtcm_mgr.c:110-165`: add compact `4 MiB` Mode A2 HMX overlay (`>= 3800 KiB` VTCM) for `SM8735`/`SM8635`/`SM7675`.
3. **Host Loader & Packaging:**
   - [ ] `src/fastrpc_bridge.c:762, 957, 1020, 2444, 3686-3915, 4535, 4603`: replace binary `is_v79` with `q4_dsp_arch_t` (`v81`, `v79`, `v75`, `v73`), auto-select `libq4_dsp_skel_{v81,v79,v75,v73}.so`, keep `dma40` (`EXT_VA40`) disabled for all `< 0x81`.
   - [ ] Bundle `libq4_dsp_skel_v75.so` and `libq4_dsp_skel_v73.so` in Android APK assets/jniLibs and verify on physical `SM8650` + `SM8550` silicon (0% idle preflight, greedy token parity vs `v81`, `0` PD crashes across 1,000-token soak).

---

## Appendix — Reproducibility Artifacts in `probe/wave15_v10_gate/`

- `probe/wave15_v10_gate/run_tier2_compile_probe.sh` — Non-destructive Hexagon SDK `6.7.0.0` `-mv75` / `-mv73` compile probe script.
- `probe/wave15_v10_gate/check_sdk_tier2.sh` — `libqurt.a` (`ar t`), `hexagon-sim`, `HAP_power.h`, `HAP_mem.h`, `qurt_user_dma.h`, and `qurt_hmx.h` parity verification script across `v81/v79/v75/v73`.
- `probe/wave15_v10_gate/analyze_gate15_numbers.py` — Deterministic Gate 15B state-size, `Q4IX` overflow, UFS 4.0/4.1 read latency, multi-turn write-amplification, and annual TBW calculator.
- `probe/wave15_v10_gate/tier2_compile_summary.txt` — Concise UTF-8 summary of the live `-mv75` and `-mv73` compiler outputs (replacing raw `.o` binaries and verbose multi-MB logs).
