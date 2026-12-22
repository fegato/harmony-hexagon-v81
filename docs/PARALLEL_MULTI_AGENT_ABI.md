<!-- SPDX-License-Identifier: Apache-2.0 -->
# Parallel Multi-Agent Phase 3 ABI Specification (`include/q4_agent_pool.h`)

This document specifies the binary shared-memory ABI, memory budgets, latency contracts, and host/Android integration rules for **Harmony Phase 3 Parallel Multi-Agent Execution** on Snapdragon Hexagon `v81`/`v79` flagships (`>= 12 GB` RAM).

The canonical C11 ABI header is [**`include/q4_agent_pool.h`**](../include/q4_agent_pool.h). It is strictly additive and requires **zero edits** to the frozen v1/v2 ring and container layouts in [`include/q4_ipc.h`](../include/q4_ipc.h) and [`include/q4_format.h`](../include/q4_format.h). Every struct is `_Static_assert`-verified to have identical `sizeof` and member offsets across LP64 ARM64/x86_64 host toolchains and ILP32 Hexagon `v81`/`v79` cDSP toolchains.

---

## 1. Exact Per-Slot `Q4State` Memory Math

Each concurrent `Qwen4-35B-A3B` agent session owns an isolated **`Q4State`** slot described by `q4_agent_slot_desc_t` (`256 B`). All trunk weights, `lm_head`, routed MoE cache, and `O_DIRECT` Engram tables are shared **1× read-only** across all slots; only per-session recurrent and KV states are duplicated per slot.

### 1.1 Per-Slot Byte Breakdown (`Qwen4-35B-A3B`: 30 GDN + 10 QSA + Layer-1 PLE)

| State Component | Exact Tensor Shape & Dtype | Exact Bytes | Size (MiB) | Scales w/ Context? |
| :--- | :--- | ---: | ---: | :---: |
| **30L Gated DeltaNet `S`** *(exact FP32 default)* | `[30, 32, 128, 128]` `FP32` | `62,914,560` | `60.000` | Constant |
| **30L GDN causal `conv1d` history** | `[30, 3, 8192]` `FP32` | `2,949,120` | `2.813` | Constant |
| **Layer-1 Engram/PLE dilated-3 `conv1d`** | `[9, 8192]` `FP32` | `294,912` | `0.281` | Constant |
| **10L QSA pending `R=4` block indexer** | `[10, 4, 128]` `FP32` | `20,480` | `0.020` | Constant |
| **Fixed Recurrent Core Subtotal** | *(always constant per hot slot)* | **`66,179,072`** | **`63.113`** | **Constant** |
| **10L QSA KV + `R=4` `k_idx` (`K8V4_G64`)** | `800 B` KV + `64 B` FP16 `k_idx` / tok / layer (`8,640 B/tok`) | `8,847,360` (`1K`) / `35,389,440` (`4K`) | `8.438` (`1K`) / `33.750` (`4K`) | Linear (`8.44 KiB/tok`) |
| **10L QSA KV + `R=4` `k_idx` (`INT8_SYM`)** | `1,056 B` KV + `64 B` FP16 `k_idx` / tok / layer (`11,200 B/tok`) | `11,468,800` (`1K`) / `45,875,200` (`4K`) | `10.938` (`1K`) / `43.750` (`4K`) | Linear (`10.94 KiB/tok`) |
| **Optional Per-Slot DFlash2 KV Ring** *(flag `b1`)* | `[5, 2, 2064, 2, 128]` `FP16` + `int32[2064]` tags | `10,575,936` | `10.086` | Fixed window (`2048`) |
| **Optional Mid-Layer Preemption Buffer `r_mid`** | `[K_max=8, 4, 2048]` `FP32` (4-stream HC) | `262,144` | `0.250` | Constant |

Resulting hot resident slot footprints (`K8V4_G64` default, exact `FP32` GDN `S`, computed directly by `q4_agent_slot_footprint_bytes()`):

- **Compact Interactive / CUA Slot (`max_ctx = 1,024`, `K8V4_G64`):** `63.113 + 8.438` = **`71.55 MiB / slot`** (`75,026,432 B`).
- **Mid-Context Agent Slot (`max_ctx = 2,048`, `K8V4_G64`):** `63.113 + 16.875` = **`79.99 MiB / slot`** (`83,873,792 B`).
- **Full-Window Agent Slot (`max_ctx = 4,096`, `K8V4_G64`):** `63.113 + 33.750` = **`96.86 MiB / slot`** (`101,568,512 B`).
- **Longer Context (`> 4,096` tokens):** Beyond the hot-slot KV cap, older `64`-token pages lazily spill to UFS 4.1 via existing `src/kv_spill.c` (`4 KiB`-aligned `R=4` blocks), keeping hot RAM strictly bounded per slot.

> **Why FP32 GDN `S` (`60.00 MiB`) is preserved by default:** Compressing GDN recurrent state `S` to FP16/BF16 incurs verified quality loss (`ΔKLD = 0.00687 / 0.01553`, see [`NO_GO_GRAVEYARD.md`](NO_GO_GRAVEYARD.md)). `Q4_AGENT_SLOT_FLAG_GDN_F16` exists solely as an explicit opt-in fallback for extreme memory-constrained diagnostics, never as a silent default.

### 1.2 Device RAM Tier Budgets (`12 GB` vs `16 GB` vs `24 GB` Flagships)

| Device Physical RAM Tier (`MemTotal`) | Recommended Hot Slots | Hot Pool RAM (`71.55–96.86 MiB/slot`) | Overflow Policy (`src/prefix_cache.c`) |
| :--- | :---: | :---: | :--- |
| **`12 GB` Tier** (`10.5–14.4 GiB` usable) | **`2` hot slots** (`1 × P0` + `1 × P1/P2`) | **`143.1 – 193.7 MiB`** | Automatic LRU `.q4pc` / `.q4state` v2 UFS spill/reload (`4 KiB` `O_DIRECT`, CRC32-verified) |
| **`16 GB` Tier** (`14.5–19.9 GiB` usable) | **`4` default** (`up to 8` compact `1K` slots) | **`286.2 – 387.5 MiB`** (`4` slots) / **`572.4 – 774.9 MiB`** (`8` slots) | `P0` pinned (`PINNED_L0`); cold `P2` slots spill to `.q4pc` only when pool exceeds cap or `MemAvailable < 640 MiB` |
| **`24 GB` Tier** (`>= 20.0 GiB` usable) | **`8` hot slots** | **`572.4 – 774.9 MiB`** | All 8 concurrent lanes stay hot in RPCMEM (`ext_va40`); spill used strictly for crash persistence |

---

## 2. `< 0.1 ms` Hot Resident Slot Switch Contract

Switching between two `Q4_AGENT_SLOT_HOT_RESIDENT` slots performs **zero weight reloads and zero `memcpy` of GDN/KV buffers**:

1. **Pre-Allocated Disjoint DSP VAs:** Each hot slot `s ∈ [0..7]` owns disjoint 128-byte-aligned RPCMEM/DMA-BUF regions (`gdn_s_vaddr`, `qsa_kv_vaddr`, `qsa_kv_scale_vaddr`, `conv_hist_vaddr`, optional `df_kv_ring_vaddr`, and `r_mid_vaddr`), mapped once at pool initialization (either 32-bit Tier-1 or 40-bit `EXT_VA40`).
2. **Pointer-Swap Binding (`Q4_OP_AGENT_SLOT_BIND = 40` or inline via `q4_microbatch_req_t`):**
   - Host writes/updates the target `q4_agent_slot_desc_t` entry (`token_pos`, `mtp_seq_len`, `df_ctx_len`, `df_epoch`, `ngram_window[3]`, `grammar_fsm_handle`).
   - DSP rebinds its active state pointer tuple (`active_state = &slot_table[slot_id]`) and updates `q4_preempt_ctrl_t.active_slot_id` with release ordering.
3. **Latency Budget:**
   - Single FastRPC ring command RTT (`RPC_POLL_QOS(1000 µs)`): **`~56 µs` p50** on `SM8850`.
   - Pointer rebind + metadata register reload on cDSP: **`< 5 µs`**.
   - Total hot slot switch latency: **`~60 µs` (`< 0.1 ms`)** — over `100×` faster than UFS `.q4pc` restore (`~12–25 ms` for `71–97 MiB` at `3.55 GB/s`).
4. **DFlash2 Ring Policy on Switch:**
   - If `Q4_AGENT_SLOT_FLAG_HAS_DF2_RING` is set, the slot keeps its dedicated `10.09 MiB` FP16 DFlash2 ring intact (`0` re-ingest latency on resume).
   - If unset (saving `10.09 MiB` per background slot), DSP bumps `df_epoch` on bind (O(1) logical ring invalidation) and re-seeds DFlash2 taps naturally on the next verify cycle.

---

## 3. `<= 20 ms` `P0` Layer-Boundary Preemption Handshake (`q4_preempt_ctrl_t`)

`q4_preempt_ctrl_t` (`64 B`, `_Alignas(64)`) lives in an **UNCACHED** RPCMEM slab shared between ARM64 host and Hexagon cDSP. Every control word uses C11 atomic acquire/release memory ordering (`memory_order_acquire` / `memory_order_release`).

### 3.1 Why Layer-Boundary Preemption Meets `<= 20 ms`

On `SM8850`, a full 40-layer `Qwen4-35B-A3B` forward pass for a background `P1`/`P2` decode (`K=1..8`) takes `~20–160 ms` total, or **`0.5–4.0 ms` per layer** (even a `K=64` prefill chunk takes `~3–4 ms` per layer). Polling `q4_preempt_ctrl_t.p0_interrupt_seq` at the end of every layer (`L = 0..39`) therefore guarantees cooperative yield latency well inside **`<= 20 ms`** (typically **`1–5 ms`**) without ever interrupting an in-flight uDMA descriptor or corrupting VTCM HMX accumulators.

### 3.2 Exact Handshake Protocol

```text
  ARM64 Host Scheduler (P0 arrives)             Hexagon cDSP Worker (running P1/P2 slot S_bg)
  ─────────────────────────────────             ─────────────────────────────────────────────
  1. Write preempt_reason = P0_USER_VOICE
     Write preempt_after_layer = LAYER_NONE
     Write p0_req_timestamp_us = now_us()
  2. atomic_store_release(&p0_interrupt_seq, ++seq)
                                                3. At end of current layer L (after mHC residual
                                                   write + layer GDN/QSA commit):
                                                   seq_seen = atomic_load_acquire(&p0_interrupt_seq)
                                                   if (seq_seen != last_ack_seq):
                                                4.   Flush residual stream R[K, 4, 2048] -> S_bg.r_mid_vaddr
                                                5.   Record S_bg.preempted_at_layer = L
                                                     Record S_bg.state = Q4_AGENT_SLOT_PREEMPTED
                                                     Record S_bg.pending_k_tokens = K
                                                6.   Store preempted_slot_id = S_bg,
                                                     preempted_at_layer = L, active_slot_id = SLOT_NONE
                                                7.   atomic_store_release(&yield_ack_seq, seq_seen)
                                                8.   Return Q4_AGENT_STATUS_PREEMPTED (-14) on ring cpl
  9. Observe yield_ack_seq == seq (and cpl -14)
     Immediately dispatch P0 slot S_p0!
 10. After P0 turn completes:
     Dispatch Q4_OP_AGENT_RESUME_LAYER for S_bg
     with start_layer = L + 1, end_layer = 39
     and Q4_MB_ENTRY_FLAG_RESUME_MID_LAYER!     11. Reload R from S_bg.r_mid_vaddr, execute layers
                                                    [L+1 .. 39] -> exact bit-identical completion!
```

### 3.3 Hard Invariants for Preemption Safety

1. **Zero Mid-Layer Corruption:** DSP NEVER checks `p0_interrupt_seq` inside an active HMX tile or open uDMA burst — strictly between completed trunk layers `L` and `L + 1` after layer `L`'s GDN `S`, `conv1d`, and QSA KV writes for `S_bg` are fully committed.
2. **Idempotent Cancel Bitmask (`cancel_slot_mask`):** Setting bit `s` in `cancel_slot_mask` + bumping `p0_interrupt_seq` with `Q4_PREEMPT_CANCEL_SLOT` (or `Q4_PREEMPT_CANCEL_ALL_BG`) aborts slot `s` cleanly at the next layer boundary without flushing `r_mid_vaddr`, transitioning the slot directly to `Q4_AGENT_SLOT_CANCELLED` for host reclaim.
3. **Fail-Closed Fault Boundary:** If `yield_ack_seq` fails to match `p0_interrupt_seq` within the host watchdog deadline, the host MUST NOT bind `S_p0` onto live VTCM; it latches the existing hardware lease fault/reconcile path (`FAULT_RECONCILE`).

---

## 4. Continuous Micro-Batching Semantics (`q4_microbatch_req_t`, `B=1..4`)

Hexagon `v81` decode is overwhelmingly **LPDDR5X weight-bandwidth bound** at `K=1` (`~10.5 GiB` trunk weights read per step, whereas HMX computes `K=1..8` in nearly the same wall time). `q4_microbatch_req_t` (`256 B`) packs `B=1..4` independent resident slots into a **single shared weight-streaming pass**:

### 4.1 Supported Operating Regimes

| Mode | Configuration | `K_tot` | Weight Reads vs Serial | State Isolation & Use Case |
| :--- | :--- | :---: | :---: | :--- |
| **Single Foreground Spec** | `B=1 × K=8` | `8` | `1.0×` (baseline) | Solo `P0` user chat with `DFlash2` `K=8` Tree |
| **Dual Concurrent Spec** | **`B=2 × K=4`** | **`8`** | **`2.0×` fewer weight reads** | `P0` user chat (`K=4` spec) + `P1` WebView CUA (`K=4` spec) in ONE `K=8` HMX pass |
| **Quad Parallel Agents** | **`B=4 × K=1`** | **`4`** | **`4.0×` fewer weight reads** | `4` concurrent background/interactive agents decoding 1 token each in ONE weight pass |
| **Mixed Asymmetric Batch** | e.g. `B=3` (`4+2+2`) | `8` | **`3.0×` fewer weight reads** | `P0` (`K=4`) + `2 × P1/P2` (`K=2` each) |

### 4.2 Per-Layer Shared vs. Per-Slot Execution Rules

Inside `Q4_OP_AGENT_MICROBATCH` (`41`), the `total_k` tokens are concatenated along the batch axis `t ∈ [0 .. total_k - 1]` with an entry map `owner_entry[t] -> entries[b].slot_id`:

- **Shared Once Across All `total_k` Tokens (Weight-Stationary on HMX/HVX):**
  - Dense projections (`QKV`, `O`, GDN `in_proj`/`out_proj`, mHC `w_down`/`w_up`, `router`, `shared` expert, and `lm_head` for entries with `Q4_MB_ENTRY_FLAG_EMIT_LOGITS`).
  - Routed MoE (`256` experts, `top-8`): tokens from all `B` slots routing to the same expert `e` are pooled into a single expert dispatch, loading expert `e`'s weights **once** from LPDDR5X/DMA40.
- **Strictly Isolated Per `slot_id` (Zero Cross-Agent Leakage):**
  - **30L Gated DeltaNet:** Each sub-slice `entries[b]` reads/updates ONLY `slot_table[slot_id].gdn_s_vaddr` and `conv_hist_vaddr`.
  - **10L QSA Sparse Attention:** Each sub-slice `entries[b]` attends ONLY to its own `slot_table[slot_id].qsa_kv_vaddr` / `qsa_kv_scale_vaddr` at its own `token_pos` (with optional zero-copy read-only sharing of the immutable `L0` system-prompt prefix pages when `Q4_MB_REQ_FLAG_SHARED_L0_PREFIX` is set and `l0_system_sha256` matches bit-for-bit!).
  - **Layer-1 Engram PLE & Grammar FSM:** Per-slot `ngram_window[3]` and host `grammar_fsm_handle` remain strictly private per `entries[b]`.
- **Priority & Starvation-Free Grouping:**
  - `P0` never waits to coalesce with `P1`/`P2`: if `P0` is ready and a compatible `P1` slot is *already* queued, the host may pack `B=2 × K=4` (`0` added delay); otherwise `P0` dispatches immediately as `B=1`.
  - Aging promotes waiting `P1`/`P2` slots once `P0` goes idle so background agents never starve.

---

## 5. VTCM-Resident `Astra-Tree` + `1-Cut@L16/L20` (`q4_astra_tree_desc_t`)

`q4_astra_tree_desc_t` (`256 B`) generalizes linear `DFlash2` spine trees to arbitrary DAG/tree topologies up to **`16` nodes** while keeping all tree scratch strictly inside **`<= 4 MiB`** of Hexagon `v81`/`v79`'s `8 MiB` VTCM (`out_vtcm_peak_bytes <= vtcm_budget_bytes <= 4,194,304 B`):

- **Bitmask Tree Topology (`max_nodes <= 16`):**
  - `parent_mask[i]` (16-bit): direct parent edge for fast GDN recurrent parent-state gather (`S[i] <- step(S[parent_idx[i]], tok[i])`).
  - `attn_tree_mask[i]` (16-bit): full causal ancestor mask for QSA tree self-attention (node `i` attends to committed KV `[0..token_pos-1]` plus every tree node `j` where `(attn_tree_mask[i] >> j) & 1`).
  - `node_depth[i]`: exact RoPE position `token_pos + node_depth[i]`.
- **VTCM Footprint Proof (`<= 4 MiB`):**
  - `16` nodes × `4`-stream FP32 residual (`16 × 4 × 2048 × 4 B`) = `0.50 MiB`.
  - Temporary per-layer QSA tree Q/K/V/scores + GDN delta scratch (`<= 16` nodes) = `~1.50 MiB`.
  - Double-buffered uDMA weight ping-pong + HMX croton tiles = `~1.75 MiB`.
  - **Peak VTCM:** **`~3.75 MiB <= 4.00 MiB`** (leaving `>= 4.00 MiB` free inside `8 MiB` VTCM with `0` 4 MiB TLB crossings).
- **`1-Cut@L16/L20` Mid-Trunk Branch Pruning:**
  - When `Q4_ASTRA_FLAG_ENABLE_EARLY_CUT` is set and `cut_layer ∈ {16, 20}`, DSP evaluates branch survival after `cut_layer` against `cut_threshold` and `cut_max_survivors` (always preserving the highest-prior root path so at least `1` path reaches layer `39`).
  - Surviving nodes are compacted into `out_survivor_mask`; layers `[cut_layer + 1 .. 39]` and `lm_head` execute ONLY on surviving nodes, cutting second-half MoE expert union size while preserving **100% lossless full-trunk verification** on the accepted winning chain `out_win_path[0 .. out_win_len - 1]`.

---

## 6. Integration Contracts (`src/prefix_cache.c` & Android NOCA SQLite Scheduler)

### 6.1 Integration With `src/prefix_cache.c` (`.q4pc` / `.q4state` v2)

1. **Exact Identity Match:** `q4_agent_slot_desc_t.q4pc_lineage_sha256[32]` maps 1:1 to `q4_pc_hdr_t.prefix_sha256[32]` in [`src/prefix_cache.c`](../src/prefix_cache.c). Before reloading a `SPILLED_Q4PC` slot back into a hot RPCMEM slot, the host verifies exact `model_fp_sha256`, `prefix_sha256`, token-by-token prefix equality, and payload SHA-256 / page CRC32.
2. **Spill & Eviction Order:** When a new agent needs a hot slot and all configured slots are occupied:
   - Never evict `Q4_AGENT_SLOT_ACTIVE`, `Q4_PRIO_P0_USER_VOICE`, or `Q4_AGENT_SLOT_FLAG_PINNED_L0`.
   - Pick the lowest-priority (`P2` before `P1`), oldest `last_active_us` victim slot.
   - If `Q4_AGENT_SLOT_FLAG_DIRTY_Q4PC` is set, flush via `Q4_OP_SYNC_STATE` -> atomic `.q4state` v2 `O_DIRECT` write (with `q4_fadvise_dontneed()` to prevent page-cache bloat), increment `spill_epoch`, and set `state = Q4_AGENT_SLOT_SPILLED_Q4PC`.
3. **Radix `L0` System-Prompt Sharing:** Slots carrying identical `l0_system_sha256[32]` initialize directly from the sticky in-RAM `Q4_PC_ANCHOR_SYSTEM` entry (`~0.7 ms` load) rather than re-prefilling the shared system prompt.

### 6.2 Integration With Android NOCA SQLite WAL Scheduler (`harmony-android`)

1. **Zero Cross-Process ABI Coupling:** The Android NOCA 4-table SQLite WAL FSM (`tasks`, `steps`, `requests`, `events`) communicates with the host engine strictly over the local loopback HTTP/JNI boundary:
   - `X-Harmony-Agent-Id`: mapped deterministically by host to `q4_agent_slot_desc_t.agent_id` (64-bit hash/ID).
   - `X-Harmony-Priority: p0|p1|p2`: mapped directly to `Q4_PRIO_P0_USER_VOICE` / `Q4_PRIO_P1_INTERACTIVE_CUA` / `Q4_PRIO_P2_BACKGROUND`.
   - `GET /api/v1/agents`: exports live slot residency, `state`, `priority`, `token_pos`, `slot_total_bytes`, `total_preemptions`, and queue depth without exposing raw prompt content.
   - `POST /api/v1/agents/{id}/cancel`: sets `cancel_slot_mask` bit + bumps `p0_interrupt_seq` for `< 10 ms` end-to-end cancellation and writes an audit record to SQLite `events`.
2. **Zero I/O Inside DB Transactions & `uncertain_call_id` Safety:** Host preemption (`Q4_AGENT_STATUS_PREEMPTED`) pauses token generation purely inside the stateless/resumable forward pass and NEVER commits a side-effecting tool call automatically; tool execution remains gated by NOCA's `RECONCILE_REQUIRED` state and the user's Task Capability Envelope.
3. **Play Compliance & Thermal/Screen-Off Yield:** On Android screen lock or severe thermal headroom (`Q4_PREEMPT_THERMAL_PAUSE`), the orchestrator triggers cooperative pause of `P1`/`P2` slots via `q4_preempt_ctrl_t` with zero screen-off wake locks and `FORBIDDEN_PERMS_COUNT=0`.

---

## 7. Build & Cross-ABI Verification

`include/q4_agent_pool.h` is verified under both LP64 and ILP32 targets with `-std=c11 -Wall -Wextra -Werror`:

```bash
# LP64 ARM64 Android 35 (NDK r29)
aarch64-linux-android35-clang -std=c11 -Wall -Wextra -Werror -x c -fsyntax-only include/q4_agent_pool.h

# ILP32 Hexagon v81 cDSP (HEXAGON Tools 21.0.04)
hexagon-clang -mv81 -mhvx -mhvx-length=128B -mhmx -std=c11 -Wall -Wextra -Werror -x c -fsyntax-only include/q4_agent_pool.h
```

---

## License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE).
