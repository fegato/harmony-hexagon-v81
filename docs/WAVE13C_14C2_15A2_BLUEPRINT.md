<!-- SPDX-License-Identifier: Apache-2.0 -->
# Locked C11 ABI & VTCM Implementation Blueprint: Waves 15A-2, 13C & 14C-2

**Status:** Locked Implementation Contract for `@dsp-kernels` (`dsp/`) and `@host-runtime` (`src/`)  
**Target Silicon:** Qualcomm SM8850 (`Hexagon v81`, `8×128B` HVX, `1×` Deep-HMX, `8.00 MiB` VTCM) & SM8750 (`Hexagon v79`, `6×128B` HVX, `8.00 MiB` VTCM), forward-compatible with Tier-2 `v75`/`v73` (`4×128B` HVX)  
**ABI Compatibility:** **Strictly Zero-Struct-Change (`Q4_IPC_ABI_VERSION = 0x00010000`)** — preserves all static asserts in `include/q4_ipc.h`:
- `sizeof(q4_ipc_ring_t) == 52096` (`<= 65536`)
- `sizeof(q4_cmd_t) == 256`
- `sizeof(q4_cpl_t) == 384`
- `sizeof(q4_state_desc_t) == 256`
- `sizeof(q4_mem_region_t) == 64`

---

## 0. Unified Additive `include/q4_ipc.h` Registry (Zero Collisions)

All new opcodes, region IDs, and flags are strictly additive and fail-closed (`Q4_ERR_BAD_OPCODE`) on older DSP skeletons (`arm29a`/`arm30a`/`arm31a`/`arm31b`):

| Symbol | Value | Owner Wave | Purpose | Legacy Skeleton Fallback |
|---|---:|---|---|---|
| `Q4_OP_TWO_PASS_PASS_A` | `16` | Wave-13B *(shipped)* | Layer-major Pass A (`K <= 128`) | `Q4_ERR_BAD_OPCODE` -> chunked |
| `Q4_OP_TWO_PASS_PASS_B` | `17` | Wave-13B *(shipped)* | Pooled flat-`u16` CSR MoE (`K_super <= 1024`) | `Q4_ERR_BAD_OPCODE` -> chunked |
| `Q4_OP_TWO_PASS_EPILOGUE` | `18` | Wave-13B *(shipped)* | mHC `y_routed` merge into `R_all` | `Q4_ERR_BAD_OPCODE` -> chunked |
| **`Q4_OP_SPEC_COMMIT_AND_DRAFT`** | **`19`** | **Wave-15A-2** | Fused `COMMIT_STATE + DFLASH2_CONTEXT + DFLASH2_DRAFT` | `Q4_ERR_BAD_OPCODE` -> 3 separate ops (`11`, `22`, `23`) |
| **`Q4_OP_TWO_PASS_DENSE_PRE`** | **`25`** | **Wave-13C** | Layer-major weight-stationary pre-causal dense projections (`K_super <= 1024`) | `Q4_ERR_BAD_OPCODE` -> Wave-13B `PASS_A` (`16`) |
| **`Q4_OP_TWO_PASS_DENSE_POST`** | **`26`** | **Wave-13C** | Layer-major weight-stationary `o_proj` + `mHC_mlp` + `router` + `shared_expert` (`K_super <= 1024`) | `Q4_ERR_BAD_OPCODE` -> Wave-13B `PASS_A` (`16`) |
| **`Q4_RGN_IO_CTRL`** | **`16`** | **Wave-15A-2 / 14C-2** | `128 KiB` fast-sync RPCMEM control + decode I/O slab (slot `16` after `Q4_RGN_VISION_WEIGHTS = 15`) | Unused; falls back to `17.0 MiB` `Q4_RGN_IO_SCRATCH` |
| **`Q4_STEP_FLAG_TAPS_DSP_LOCAL`** | `(1u << 22)` | **Wave-15A-2** | Keep `df_taps` hot in DSP L2 (`0` clean in verify, `0` invalidate in context) | Ignored by older skels (safe; older skels still clean/inval) |
| **`Q4_STEP_FLAG_TREE_VERIFY`** | `(1u << 23)` | **Wave-14C-2** | Enable `K <= 8` tree verify (`arg[5..6]`) & winning-path commit (`arg[0]`) | Gated by `Q4_OP_PING` / `hw_caps` bit `Q4_CAP_TREE_VERIFY` |
| **`Q4_STEP_FLAG_DENSE_BATCHED`** | `(1u << 24)` | **Wave-13C** | Tell `Q4_OP_TWO_PASS_PASS_A` to consume pre-projected `dense_io` (causal Phase A2 only) | Only sent if `Q4_OP_TWO_PASS_DENSE_PRE` supported |
| **`Q4_CPL_FLAG_DRAFT_TOP2`** | `(1u << 1)` | **Wave-14C-2** | `Q4_RGN_IO_CTRL` holds `draft_toks_top2[7]` + `draft_p1_f16[7]` + `draft_p2_f16[7]` | Host falls back to Wave-14C-1 linear adaptive `K` |

### Capability Bit Advertisement (`q4_ipc_ring_t` + `Q4_OP_PING`)

`Q4_OP_PING` (`dsp/q4_dsp_main.c:1033-1038`) currently writes `cpl->out_val[0..3]` (`clk_mhz`, `vtcm_bytes`, `n_workers`, `hmx_available`). Extend `Q4_OP_PING` **non-destructively** by writing a 32-bit feature bitmask into `cpl->flags` (currently `0` on `Q4_OP_PING`!):
- `Q4_DSP_CAP_SPEC_COMMIT_DRAFT = (1u << 8)` (supports `Q4_OP_SPEC_COMMIT_AND_DRAFT = 19` + `Q4_RGN_IO_CTRL`)
- `Q4_DSP_CAP_TWO_PASS_DENSE    = (1u << 9)` (supports `Q4_OP_TWO_PASS_DENSE_PRE = 25` / `POST = 26`)
- `Q4_DSP_CAP_TREE_VERIFY_K8   = (1u << 10)` (supports `Q4_STEP_FLAG_TREE_VERIFY` + `Q4_CPL_FLAG_DRAFT_TOP2`)

Legacy skeletons return `cpl->flags == 0`, so host runtime auto-detects exact DSP capabilities in **0 extra round-trips** during session startup (`Q4_OP_PING`).

---

## Section 1 — Wave-15A-2: Fused `Q4_OP_SPEC_COMMIT_AND_DRAFT = 19` + `128 KiB` `Q4_RGN_IO_CTRL` Slab

**Rule #1 Target:** Cut greedy DFlash2 speculative verify cycle IPC from **`4 -> 2` ring RTTs (`-50%`)**, cut `DMA_BUF_IOCTL_SYNC` ARM64 cache-maintenance span from **`102.0 MiB -> 0.25 MiB` (`-99.75%`)**, eliminate **`320 KiB`** redundant DSP L2 `df_taps` clean+invalidate, and eliminate per-cycle `mask_id` embedding `pread`/copy -> **`~1.5–3.2 ms/cycle` saved** (`+1.5–3.5 tok/s` at `50 tok/s`).

### 1.1 Exact `128 KiB` (`131,072 B`) `Q4_RGN_IO_CTRL` Slab Layout (`q4_io_ctrl_slab_t`)

Allocated once in `init_hexagon_v81_session()` (`src/fastrpc_bridge.c`) via `rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, 131072)` (cached 32-bit `FASTRPC_MAP_FD`, charged `128 KiB` to Tier-1 VA) and registered at `ring->regions[Q4_RGN_IO_CTRL]` (`kind = Q4_RGN_IO_CTRL = 16`). Every sub-block is strictly `128 B` HVX-cacheline aligned:

```c
#define Q4_IO_CTRL_MAGIC       0x434F4934u /* "4IOC" */
#define Q4_IO_CTRL_VER         1u
#define Q4_IO_CTRL_TOTAL_BYTES 131072u     /* Exact 128 KiB */

typedef struct q4_io_ctrl_hdr_s {
    uint32_t magic;            /* @0   Q4_IO_CTRL_MAGIC ("4IOC") */
    uint32_t version;          /* @4   1 */
    uint32_t flags;            /* @8   bit0=mask_embd_valid, bit1=want_top2_draft */
    uint32_t mask_token_id;    /* @12  Cached DFlash2 mask_id (e.g., 248070) */
    uint32_t commit_count;     /* @16  n_keep committed (1..8) */
    uint32_t draft_steps;      /* @20  Requested next draft_n (1..7) */
    uint32_t taps_pos_start;   /* @24  Base logical pos for DFlash2 context ingest */
    uint32_t taps_flags;       /* @28  bit0=taps_dsp_local, bit1=tree_compact */
    uint32_t anchor_token_id;  /* @32  Next cycle anchor token ID */
    uint32_t draft_n_out;      /* @36  DSP-written actual drafted count */
    uint8_t  win_path[8];      /* @40..47  Winning tree node indices (Wave-14C-2) */
    uint8_t  tree_parent[8];   /* @48..55  Echo/staging of active tree parent_idx */
    uint8_t  tree_depth[8];    /* @56..63  Echo/staging of active tree depth */
    uint8_t  reserved[64];     /* @64..127 Zero-padded to 128 B */
} q4_io_ctrl_hdr_t;
_Static_assert(sizeof(q4_io_ctrl_hdr_t) == 128, "q4_io_ctrl_hdr_t must be 128 B");

typedef struct q4_io_ctrl_slab_s {
    /* [0 .. 127] Control & metadata header (128 B) */
    q4_io_ctrl_hdr_t hdr;

    /* [128 .. 255] Input & output token ID arrays (128 B) */
    uint32_t tokens_in[16];       /* @128..191  Input token IDs for verify (K <= 8) */
    uint32_t out_tokens[16];      /* @192..255  Legacy mirror of argmax / drafted IDs */

    /* [256 .. 383] 3D M-RoPE positions for decode/verify (128 B) */
    int32_t  pos_3d[8][3];        /* @256..351  96 B */
    uint8_t  pad_pos[32];         /* @352..383 */

    /* [384 .. 511] Speculative verify & top-2 draft handoff (128 B) */
    uint32_t verified_tokens[8];  /* @384..415  Target argmax tokens */
    uint32_t draft_toks_top1[8];  /* @416..447  DFlash2 top-1 drafted IDs [0..6] */
    uint32_t draft_toks_top2[8];  /* @448..479  DFlash2 runner-up IDs [0..6] (Wave-14C-2) */
    uint16_t draft_p1_f16[8];     /* @480..495  Top-1 selector probability (FP16) */
    uint16_t draft_p2_f16[8];     /* @496..511  Top-2 selector probability (FP16) */

    /* [512 .. 4,607] Next-cycle DFlash2 anchor embedding (4,096 B) */
    uint16_t anchor_embd_bf16[2048]; /* @512..4607  Single BF16 row for next anchor token */

    /* [4,608 .. 8,703] Persistent DFlash2 mask_id embedding (4,096 B, written ONCE at init!) */
    uint16_t mask_embd_bf16[2048];   /* @4608..8703 Cached BF16 row for mask_token_id */

    /* [8,704 .. 41,471] Verify input token embeddings K <= 8 (32,768 B) */
    uint16_t embd_in_bf16[8][2048];  /* @8704..41471 BF16 rows for verify block */

    /* [41,472 .. 74,239] Layer-1 Engram PLE rows K <= 8 (32,768 B) */
    uint16_t ple_emb_bf16[8][2048];  /* @41472..74239 Host O_DIRECT gathered BF16 PLE */

    /* [74,240 .. 107,007] Optional FP32 override staging K <= 4 (32,768 B) */
    float    embd_in_f32[4][2048];   /* @74240..107007 */

    /* [107,008 .. 131,071] Reserved aligned headroom (24,064 B) */
    uint8_t  reserved[24064];
} q4_io_ctrl_slab_t;
_Static_assert(sizeof(q4_io_ctrl_slab_t) == 131072, "q4_io_ctrl_slab_t must be 128 KiB");
```

### 1.2 Exact `q4_cmd_t` / `q4_cpl_t` Contract for `Q4_OP_SPEC_COMMIT_AND_DRAFT (19)`

**Command (`q4_cmd_t`, zero struct modifications):**
- `cmd.opcode = Q4_OP_SPEC_COMMIT_AND_DRAFT` (`19`)
- `cmd.flags`:
  - `Q4_STEP_FLAG_HAS_EMBD_IN` (always set: `embd_in_vaddr` points to `io_ctrl_va + 512`, i.e., `anchor_embd_bf16[2048]`)
  - `Q4_STEP_FLAG_TAPS_DSP_LOCAL` (set when verify used `Q4_STEP_FLAG_TAPS_DSP_LOCAL`: DSP skips `df_taps` L2 invalidate!)
  - `Q4_STEP_FLAG_USE_HMX` / `Q4_STEP_FLAG_REF_C_KERNELS` / `Q4_STEP_FLAG_LM_HEAD_SHORTLIST` (forwarded directly to `q4_spec_dflash2_draft`)
  - `Q4_STEP_FLAG_TREE_VERIFY` (optional Wave-14C-2: `cmd.arg[0]` holds packed `uint8_t win_path[8]`)
  - `Q4_STEP_FLAG_TOP16_LOGITS` (optional Wave-14C-2: request top-2 `(tok2, p1, p2)` write to `io_ctrl->draft_toks_top2` / `draft_p{1,2}_f16`)
- `cmd.n_keep`: `1 .. pending_verify_k` (strictly post-B6 / stop-string / `max_tokens` clamped!)
- `cmd.pos_start`: base logical sequence position of the committed verify block (`pos_before_commit`); DFlash2 context ingests `[pos_start .. pos_start + n_keep - 1]`, and DFlash2 draft runs at **`draft_pos = pos_start + n_keep`**!
- `cmd.draft_steps`: `0 .. 7` (**`0` = commit + DFlash2 context ingest ONLY, skip draft!** Used cleanly on turn-final EOS, SAM n-gram override, or `max_tokens` reached!)
- `cmd.anchor_token_id`: next cycle anchor token ID (`next_tok`)
- `cmd.embd_in_vaddr`: `io_ctrl_dsp_va + offsetof(q4_io_ctrl_slab_t, anchor_embd_bf16)` (`+512`, single `4,096 B` BF16 row!)
- `cmd.aux_vaddr`: `io_ctrl_dsp_va` (gives DSP direct access to `mask_embd_bf16` @ `+4608` and top-2 draft output block @ `+384`!)
- `cmd.arg[0]`: packed `uint8_t win_path[8]` when `Q4_STEP_FLAG_TREE_VERIFY` is set, else `0ULL` (linear `[0, 1, ..., n_keep-1]`)
- `cmd.arg[1]`: `mask_embd_bf16` DSP VA (`io_ctrl_dsp_va + 4608`) if host uploaded `mask_embd_bf16` at init, else `0ULL` (fallback to DSP internal cache / `sp_load_embd_row`)
- `cmd.arg[7]`: `1ULL` (BF16 indicator for `anchor_embd_bf16` and `mask_embd_bf16`, matching `spec_draft.c:1238`)

**DSP Execution Sequence (`dsp/q4_dsp_main.c`, inside `case Q4_OP_SPEC_COMMIT_AND_DRAFT:`):**
1. **Commit (`q4_engine_commit_state`):**
   - If `cmd->flags & Q4_STEP_FLAG_TREE_VERIFY`, commit winning path `win_path[0..n_keep-1]` (Section 3.5); otherwise call existing `q4_engine_commit_state(&s->engine, cmd->n_keep)`.
   - If error (`st != Q4_OK`), abort immediately and report error (no partial context ingest or draft).
2. **DFlash2 Context Ingest (`q4_spec_dflash2_context`):**
   - If `!(cmd->flags & Q4_STEP_FLAG_TAPS_DSP_LOCAL)`, invalidate `df_taps` (`n_keep * 40 KiB`); if `TAPS_DSP_LOCAL` is set, read `df_taps` **directly from hot DSP L2 (`0` L2 invalidate, `0` DDR reload!)**.
   - If `Q4_STEP_FLAG_TREE_VERIFY`, compact `df_taps[win_path[i]] -> df_taps[i]` for `i = 0..n_keep-1` in-place before ingest!
   - Run `q4_spec_dflash2_ingest_ref(&s->engine, df_taps, pos_arr, cmd->n_keep, cmd->flags)`.
3. **Graceful Abort Check (`q4_session_abort_requested(s)`):**
   - Check `ring->abort_miss_wait` / `ring->shutdown_req` **between Step 2 and Step 3**: if host requested cancel, skip Step 3 cleanly and return `Q4_OK` with `cpl->n_out = 0` (leaving committed GDN/QSA/DFlash2 state 100% consistent!).
4. **DFlash2 Draft (`cmd->draft_steps > 0`):**
   - Invalidate ONLY `4,096 B` at `cmd->embd_in_vaddr` (`anchor_embd_bf16`).
   - Expand `anchor_embd_bf16` into `blk_embd[0]` and copy DSP-cached FP32 `s->engine.df_mask_embd_f32[2048]` (populated once on first call from `io_ctrl->mask_embd_bf16`!) into `blk_embd[1..7]`.
   - Run `q4_spec_dflash2_block_ref(..., ndraft, ..., draft_toks_stk, draft_p1_stk, draft_toks2_stk, draft_p2_stk, NULL)`.
   - **Zero-Sync Inline Completion (`q4_cpl_t`):**
     - `cpl->flags |= Q4_CPL_FLAG_GREEDY_INLINE;`
     - `cpl->n_out = ndraft;`
     - For `i = 0..ndraft-1`: `cpl->greedy_toks[i] = draft_toks_stk[i]; cpl->greedy_top1_f16[i] = q4_f32_to_f16_bits(draft_p1_stk[i]);`
     - Only when `cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS` (Wave-14C-2 tree mode): ALSO write `draft_toks_top1/top2` and `draft_p1_f16/p2_f16` into `io_ctrl` (`@384..511`) and `q4_dcache_clean(io_ctrl + 384, 128)` (`1` cacheline!).
5. Sync `ring->state` (`out_seq_len`, `out_df_ctx_len`) and return `Q4_OK`.

### 1.3 Cache-Coherency & Sync Boundary Table (Per Greedy `K=4` Cycle)

| Phase | Shipped (`4` RTTs, `17.0 MiB` `io_scratch`) | Wave-15A-2 (`2` RTTs, `128 KiB` `Q4_RGN_IO_CTRL`) | Reduction |
|---|---|---|---|
| **Verify Submit (`Q4_OP_FORWARD_TRUNK`)** | `dmabuf_sync_dir(io_scratch, true)` = **2 ioctls / `17.0 MiB`**; DSP cleans `df_taps` (`160 KiB`) | Host writes `embd_in_bf16[0..K-1]` + `ple_emb_bf16[0..K-1]` into `io_ctrl`; `dmabuf_sync_dir(io_ctrl, true)` = **2 ioctls / `128 KiB`**; `TAPS_DSP_LOCAL` -> **`0 B` DSP `df_taps` clean** | **`-99.26%`** sync span; `-160 KiB` DSP L2 clean |
| **Verify Return** | `0` ioctls (greedy inline in `cpl->greedy_toks[0..3]`) | `0` ioctls (greedy inline in `cpl->greedy_toks[0..K-1]`) | Unchanged |
| **Commit + Context + Next Draft** | `Q4_OP_COMMIT_STATE` (RTT #3) + `Q4_OP_DFLASH2_CONTEXT` (RTT #4, `160 KiB` DSP L2 inval) + `Q4_OP_DFLASH2_DRAFT` (RTT #1, **4 ioctls / `34.0 MiB`** + `28 KiB` `mask_id` copy) | **`Q4_OP_SPEC_COMMIT_AND_DRAFT` (1 RTT!)**: host `pread`s 1 `anchor_embd_bf16` (`4 KiB`) into `io_ctrl`, `dmabuf_sync_dir(io_ctrl, true)` = **2 ioctls / `128 KiB`**; `0` post-sync on greedy linear (`cpl->greedy_toks[0..nd-1]` inline!); `0` DSP `df_taps` inval | **`4 -> 2` RTTs (`-50%`)**; **`102 MiB -> 0.25 MiB` (`-99.75%`)** total sync span! |

*(Note: When `Q4_STEP_FLAG_TOP16_LOGITS` is set for Wave-14C-2 tree branching, host adds 1 post-sync `dmabuf_sync_dir(io_ctrl, false)` on `128 KiB` -> `0.375 MiB/cycle`, still `-99.63%` vs shipped `102 MiB`! Sampled mode with full `logits[K, 248320]` continues to use `Q4_RGN_IO_SCRATCH` unchanged.)*

### 1.4 Backward Compatibility & Watchdog Invariants

- **Fallback:** If `!(eng->dsp_caps & Q4_DSP_CAP_SPEC_COMMIT_DRAFT)` or `Q4_OP_SPEC_COMMIT_AND_DRAFT` returns `Q4_ERR_BAD_OPCODE`, cache `eng->spec_fused_unsupported = true` and execute the existing 3-op sequence (`Q4_OP_COMMIT_STATE` -> `Q4_OP_DFLASH2_CONTEXT` -> `Q4_OP_DFLASH2_DRAFT`) transparently.
- **Watchdog (`NG-FASTRPC-10S-WDOG`):** Each fused op runs in `~5–8 ms` (`1,250×` under SM8850's `10.0 s` PD kill limit and `187×` under `q4_dsp_run_ring_loop()`'s `1.5 s` cooperative slice).

### 1.5 Mandatory Unit Tests (`[UNIT-32A]`)

1. **DSP (`dsp/tests_sim/test_golden_host.c`):** Run 4 consecutive greedy verify cycles (`K=4`, `n_keep ∈ {1, 2, 3, 4}`) via (A) 3 separate ops (`11 + 22 + 23`) vs (B) fused `Q4_OP_SPEC_COMMIT_AND_DRAFT (19)` + `TAPS_DSP_LOCAL` + cached `mask_embd_bf16` -> assert **`0`-ULP bit-exact match** on `draft_toks[0..6]`, `draft_p1_f16[0..6]`, GDN `S` FNV-1a hash, QSA KV hash, and `df_kv_ring` hash across `Q4_HOST_THREADS = 8, 6, 1`. Also test `draft_steps == 0` (commit + context only) and `abort_miss_wait == 1` (clean skip of draft after commit).
2. **Host (`src/test_host_unit.c`):** Verify `_Static_assert(sizeof(q4_io_ctrl_slab_t) == 131072)`, verify `dmabuf_sync_dir` is called ONLY on `io_ctrl_fd` (never `io_scratch_fd`) on greedy DFlash2 verify+fused-draft cycles, verify `Q4_ERR_BAD_OPCODE` automatic fallback to 3-op sequence, and verify 0-token-diff greedy output vs un-fused baseline.

---

## Section 2 — Wave-13 Option C: Layer-Major Dense Weight Sharing in `PASS_A` (`156.6 -> 183.0 tok/s` Solo NPU)

**Rule #1 Target:** Eliminate the `4×` (`K_super=512`) / `8×` (`K_super=1024`) repeated DDR load and HVX `FITQ-t4` weight unpack (`50.9%` of dense HMX wall time!) across `K_super / 128` sub-chunks inside Wave-13B's `PASS_A`, cutting dense prefill wall time by **`-1,575 ms` (`K=512`) / `-1,838 ms` (`K=1024`)** on `P=2000` -> **`168.9 / 183.0 tok/s` Solo NPU (`gpu=0%`)**!

### 2.1 Causal vs. Token-Independent Split Inside Every Trunk Layer (`0..39`)

Every Qwen4-35B-A3B trunk layer decomposes into **five strictly ordered stages** across a superbatch of `s_tok ∈ {512, 1024}` tokens, isolating ALL causal state dependencies into Phase A2 while executing ALL heavy dense matrix multiplications **weight-stationary across all `s_tok` tokens in Phases A1 & A3**:

| Phase | Ring Opcode | Runs Over | Matrices Streamed **ONCE** per Layer (`FITQ-t4`/`W6`/`Q8`) | Causal State Dependency |
|---|---|---|---|---|
| **A1. Pre-Causal Dense** | **`Q4_OP_TWO_PASS_DENSE_PRE (25)`** | All `s_tok` (`512`/`1024`) | **mHC pre-attn (`40L`):** `hc_down`/`hc_up` -> `x_attn[s_tok, 2048]` + `h_post_attn[s_tok, 4]` + `R_all = H_res_attn @ R_all`<br>**GDN (`30L`):** `attn_qkv [8192×2048]` (`8.8 MiB`) + `attn_gate [4096×2048]` (`4.4 MiB`) + `ssm_beta/alpha [64×2048]` (`0.25 MiB`)<br>**QSA (`10L`):** `attn_q [8192×2048]` (`8.8 MiB`) + `attn_k [512×2048]` + `attn_v [512×2048]` + `idx_q [512×2048]` + `idx_k [128×2048]` | **NONE (100% token-independent!)** Each weight matrix is loaded & unpacked **1×** instead of `4×`/`8×`! |
| **A2. Causal Sequence Mixer** | `Q4_OP_TWO_PASS_PASS_A (16)` w/ `Q4_STEP_FLAG_DENSE_BATCHED` | `128`-tok sub-chunks (`4` or `8` calls, `0 B` extra CDSP heap!) | **GDN (`30L`):** `ssm_conv1d (k=4)` + `SiLU` + `L2 norm` + **`BT=32` WY `S` recurrence** + `gated RMSNorm(sigmoid(z))` -> `o_gated[sub, 4096]`<br>**QSA (`10L`):** `QK-norm` + `IMRoPE` + **KV store** + `Q4IX` append + **BS-S2 HMX FlashAttn** + `sigmoid` output gate -> `o_gated[sub, 4096]`<br>**L1 PLE:** Causal `ple_conv1d (k=4, d=3)` + signed-sqrt gate (runs inside `L1` Phase A2 on `128`-tok sub-chunks!) | **100% BIT-EXACT CAUSAL!** Preserves exact `K=128` GDN `S`, `gdn_conv`, `ple_conv`, QSA KV ring/4KVP eviction, and `Q4IX` ordering. |
| **A3. Post-Causal Dense + Router + Shared** | **`Q4_OP_TWO_PASS_DENSE_POST (26)`** | All `s_tok` (`512`/`1024`) | **Out Proj (`40L`):** `ssm_out [2048×4096]` / `attn_output [2048×4096]` (`4.4 MiB`) -> `R_all += h_post_attn * y_attn`<br>**mHC pre-MLP (`40L`):** `hc_down`/`hc_up` -> `x_moe[s_tok, 2048]` + `h_post_mlp[s_tok, 4]` + `R_all = H_res_mlp @ R_all`<br>**Router (`40L`):** `ffn_gate_inp [256×2048]` -> `router_idx[s_tok, top_k]` + `router_w[s_tok, top_k]`<br>**Shared (`40L`):** `shared_gate [512×2048]` + `shared_up [512×2048]` + `SwiGLU` + `shared_down [2048×512]` -> `R_all += h_post_mlp * y_shared` | **NONE (100% token-independent!)** Captures `df_taps` at `l ∈ {20, 24, 28, 32, 36}` cleanly before `H_res_attn` mutation. |
| **B. Pooled Routed MoE** | `Q4_OP_TWO_PASS_PASS_B (17)` *(shipped 13B)* | All `s_tok` (`512`/`1024`) | `256` routed experts via flat `uint16_t` CSR + `arm31a` `W8A16` Deep-HMX (`M >= 5`) | Deterministic ascending `expert_id` (`y_slots == NULL`) |
| **E. Epilogue Merge** | `Q4_OP_TWO_PASS_EPILOGUE (18)` *(shipped 13B)* | All `s_tok` (`512`/`1024`) | `R_all[t, s, :] += h_post_mlp[t, s] * y_routed[t, :]` (+ final L39 collapse & `lm_head`) | Token-independent (`8T/6T` HVX) |

### 2.2 Weight-Stationary Strip Loop & `8.00 MiB` VTCM Plan (`Mode A2`, `0 B` VTCM Expansion!)

Inside `Q4_OP_TWO_PASS_DENSE_PRE (25)` and `Q4_OP_TWO_PASS_DENSE_POST (26)`, `q4_linear_weight_stationary_hmx()` inverts the standard `K=128` loop order on every large dense matrix (`attn_qkv`, `attn_gate`, `attn_q`, `ssm_out`, `attn_output`, `shared_gate/up/down`):

- **Outer loop (weight strip, `N_strip = 512` output rows):**
  1. `uDMA` streams raw `FITQ-t4` (or `W6_G64`/`Q8_G64`) strip `s` (`512 × 2048` `t4` = `545 KiB` <= `2,176 KiB` `vtcm->hmx_a2.wgt_raw[s & 1]`) while computing strip `s - 1`.
  2. `8T`/`6T` HVX unpacks the `512`-row strip **ONCE** into `vtcm->hmx_a2.wgt_crot[s & 1]` (`512 KiB` for `K=2048` in `4` K-blocks of `512`, or `1,024 KiB` single-buffered `2 × 512 KiB`!).
  3. Build `bias_banks` (`16 × 256 B = 4 KiB`) **ONCE** for all `512` rows in the strip!
- **Inner loop (`t0 = 0, 64, 128, ..., s_tok - 64`, `M_tile <= 64`):**
  1. Pre-quantized `X_u16` (`s_tok × K_in × 2 B`) is streamed per `64`-token tile (`64 × 2048 × 2 B = 256 KiB` <= `512 KiB` `vtcm->hmx_a2.act_crot[t & 1]`) via `uDMA` while Thread-9 HMX multiplies the pinned `wgt_crot` × `act_crot[(t-1) & 1]`!
  2. Epilogue writes FP32 output strip `Y[t0..t0+63, n0..n0+511]` into `dense_io` (`out_crot[0..1]` `512 KiB` + `epilogue_f32` `512 KiB`).

**Exact Mode A2 VTCM Watermark (`dsp/vtcm_mgr.c:171-185`, `8,096 KiB + 96 KiB = 8.00 MiB`):**

| VTCM Buffer (`vtcm->hmx_a2.*`) | Offset from `vtcm->base` | Size (`KiB`) | Role in Wave-13C Weight-Stationary GEMM |
|---|---:|---:|---|
| Pinned constants (`LUTs`, `bias_id`, `uDMA` helpers) | `0` | `96` | Existing `Q4_VTCM_PINNED_BYTES` |
| `wgt_raw[0..1]` (`2 × 2,176 KiB`) | `96` | `4,352` | Ping-pong `uDMA` raw `FITQ-t4` / `W6_G64` `512..1,024`-row weight strips |
| `act_crot[0..1]` (`2 × 512 KiB`) | `4,448` | `1,024` | Ping-pong `64`-tok `uint16` activation crotons across `t0 = 0..s_tok-64` |
| `wgt_crot[0..1]` (`2 × 512 KiB`) | `5,472` | `1,024` | **Pinned unpacked `s8` weight crotons** (reused `8×` @ `K=512`, `16×` @ `K=1024`!) |
| `out_crot[0..1]` (`2 × 256 KiB`) | `6,496` | `512` | Double-buffered HMX accumulator drain tiles |
| `bias_banks` (`64 KiB`) + `epilogue_f32` (`512 KiB`) | `7,008` | `576` | Per-row `FITQ` scale/DC bias + FP32 deswizzle |
| `worker_scratch` (`8 × 76 KiB`) | `7,584` | `608` | Per-worker activation quant / FWHT / reduction scratch |
| **TOTAL VTCM** | — | **`8,192 KiB` (`8.00 MiB`)** | **`+0 B` VTCM expansion; `0 B` CDSP heap growth (`<= 31.5 MiB`)** |

### 2.3 Exact Zero-Waste Host DMA-BUF Arena Budget (`<= 64 MiB` @ `512` / `<= 96 MiB` @ `1024`)

Extending `q4_two_pass_arena_t` (`src/fastrpc_bridge.c`, allocated **ONLY** when `--prefill-mode two-pass`, `0 B` default when `chunked`!) with a reusable `dense_io` region **cleanly aliased with `y_routed` (`4.00 / 8.00 MiB`, 100% dead during Phases A1–A3 and written only in Pass B!)**:

| Buffer Inside Single Contiguous 32-bit DSP VA DMA-BUF | Lifetime (Phases) | `K_super = 512` (`MiB`) | `K_super = 1024` (`MiB`) | Aliasing Safety Proof |
|---|---|---:|---:|---|
| `R_all` (`float[K_super, 8192]`, 4-stream mHC) | A1..E (all) | `16.00` | `32.00` | Dedicated; never aliased |
| `x_moe` (`float[K_super, 2048]`) | A1 (`x_attn`) -> A3..B (`x_moe`) | `4.00` | `8.00` | `x_attn` dead once A1 finishes; overwritten by `x_moe` in A3! |
| `y_routed` (`float[K_super, 2048]`) **ALIASES `dense_io_tail`** | **B..E** (`y_routed`) / **A1..A2** (`z_lo` or `qsa_kv_idx`) | `4.00` | `8.00` | Zero overlap: A2 finishes before Pass B zeros `y_routed`! |
| `dense_io_main` (`float[K_super, 10304]`) | **A1..A2** (`qkv[8192]+z_hi[2048]+ba[64]`, or QSA `q_full[8192]+k/v/iq/ik[1664]`)<br>**A2..A3** (`o_gated[4096]` in-place!)<br>**B** (`X_u16[2048]` = `2/4 MiB` layer-shared MoE act!) | `20.125` | `40.250` | Combined `dense_io_main + y_routed` = `K_super × 12,352 × 4 B` = **`24.125 / 48.250 MiB`**, covering GDN (`12,352 f32/tok`), QSA (`9,856 f32/tok`), `o_gated` (`4,096 f32/tok`), and Pass B `X_u16` (`1,024 f32-equiv/tok`) with **`0 B` overflow**! |
| Metadata (`h_post_attn[K,4]` + `h_post_mlp[K,4]` + `router_idx/w` + `csr_off/tok/w`) | A1..E | `0.06` | `0.13` | `h_post_attn` (`8/16 KiB`) + existing Wave-13B metadata |
| **TOTAL DMA-BUF ARENA (Wave-13C Full FP32)** | — | **`44.18 MiB`** (`<= 64 MiB`!) | **`88.38 MiB`** (`<= 96 MiB`!) | **`19.82 / 7.62 MiB` under budget; `0 B` on default `chunked`!** |

### 2.4 Exact `q4_cmd_t` Contract for `Q4_OP_TWO_PASS_DENSE_PRE (25)` & `POST (26)`

- **`Q4_OP_TWO_PASS_DENSE_PRE (25)`** (`cmd.layer_id = l`, `cmd.batch_k = s_tok`, `cmd.pos_start = pos0`):
  - `arg[0]` = `r_all_vaddr` (`float[s_tok, 8192]`)
  - `arg[1]` = `x_attn_vaddr` (`= x_moe_vaddr`, `float[s_tok, 2048]`)
  - `arg[2]` = `h_post_attn_vaddr` (`float[s_tok, 4]`, post-sigmoid `g_attn[c]`)
  - `arg[3]` = `dense_io_base_vaddr` (`qkv[s_tok, 8192]` / `q_full[s_tok, 8192]`)
  - `arg[4]` = `dense_io_aux_vaddr` (`z[s_tok, 4096] + ba[s_tok, 64]` for GDN; `k/v/iq/ik[s_tok, 1664]` for QSA; starts at `dense_io_main + qkv_bytes`, seamlessly spanning `y_routed` tail!)
  - `aux_vaddr` = `df_taps` target if `CAPTURE_TAPS && l ∈ {20,24,28,32,36}` (captures pre-`H_res_attn` `R_all`!).
- **`Q4_OP_TWO_PASS_PASS_A (16)` with `Q4_STEP_FLAG_DENSE_BATCHED`** (`sk <= 128` sub-chunk at offset `off` inside `s_tok`):
  - Skips `mHC_attn`, `attn_qkv/gate/ba` (or `attn_q/k/v/iq/ik`), `ssm_out/attn_output`, `mHC_mlp`, `router`, and `shared_expert`.
  - Consumes `dense_io` sub-slice at `arg[3]` (`qkv_sub` / `q_sub`) & `arg[4]` (`z_sub+ba_sub` / `kv_iq_ik_sub`), executes causal `conv1d + WY GDN` (or `QK-norm + IMRoPE + KV store + QSA FlashAttn` + `L1 PLE`), and writes `o_gated_sub[sk, 4096]` to `arg[5]` (`o_gated_vaddr + off * 4096 * 4`).
- **`Q4_OP_TWO_PASS_DENSE_POST (26)`** (`cmd.layer_id = l`, `cmd.batch_k = s_tok`):
  - `arg[0]` = `r_all_vaddr` (`float[s_tok, 8192]`, updated with `h_post_attn * y_attn`, `H_res_mlp`, and `h_post_mlp * y_shared`)
  - `arg[1]` = `o_gated_vaddr` (`float[s_tok, 4096]`, input to `ssm_out` / `attn_output`)
  - `arg[2]` = `h_post_attn_vaddr` (`float[s_tok, 4]`)
  - `arg[3]` = `x_moe_vaddr` (`float[s_tok, 2048]`, output for Pass B!)
  - `arg[4]` = `h_post_mlp_vaddr` (`float[s_tok, 4]`, output for Epilogue!)
  - `arg[5]` = `router_idx_vaddr` (`uint16_t[s_tok, top_k]`)
  - `arg[6]` = `router_w_vaddr` (`float[s_tok, top_k]`)

### 2.5 Mandatory Unit Tests (`[UNIT-32B]`)

1. **DSP (`dsp/tests_sim/test_golden_host.c`):** Run `P = 17, 128, 512, 1024` across a synthetic 4-layer GDN+QSA+PLE+MoE trunk comparing (A) `Q4_OP_FORWARD_TRUNK` (`K=128`), (B) Wave-13B (`16 + 17 + 18`), and (C) Wave-13C (`25 + 16[DENSE_BATCHED] + 26 + 17 + 18`) across `Q4_HOST_THREADS = 8, 6, 1` -> assert **`cos >= 0.99999`** on final hidden/logits, **`0`-ULP exact match** on GDN `S`, `gdn_conv`, `ple_conv`, QSA KV, and `Q4IX` (`sfb == 0`, `0` heap leaks).
2. **Host (`src/test_host_unit.c`):** Verify `q4_two_pass_arena_t` layout sizes (`<= 44.5 MiB` @ `512`, `<= 88.5 MiB` @ `1024`, `0 B` @ `chunked`), verify `dense_io`/`y_routed` non-overlapping phase lifetimes, and verify `Q4_ERR_BAD_OPCODE` on opcode `25` seamlessly falls back to Wave-13B (`16 + 17 + 18`).

---

## Section 3 — Wave-14C-2: Confidence-Adaptive `1–2` Fork `K=8` Spine Tree (`+0 B` DDR via VTCM `s_tile`, `45–73 tok/s`)

**Rule #1 Target:** Unlock `50.6–60.2 tok/s` (`62.5 GB/s`, rising to `53.1–73.3 tok/s` with Wave-15A-2!) across bimodal workloads (`OpenChat`, `CodeGen`, `CodeEdit`, `Boilerplate`) without regressing `OpenChat` (`41.9` vs `40.3 tok/s` `K=4`) and with **`+0 B` DDR state checkpoint overhead**!

### 3.1 Confidence-Adaptive `1–2` Fork Spine Tree Topology (`K <= 8`)

During `Q4_OP_DFLASH2_DRAFT` / `Q4_OP_SPEC_COMMIT_AND_DRAFT` with `Q4_STEP_FLAG_TOP16_LOGITS`, `spec_draft.c:1150-1182` already evaluates all `16` candidate scores `sc[0..15]` via `CandidateSelector` (`O(16)` scalar loop, `< 0.01 ms`). Extending that loop by 6 lines captures BOTH the top-1 (`tok1[i], p1[i]`) AND runner-up (`tok2[i], p2[i]`) at every draft slot `i ∈ [0..6]`, written into `Q4_RGN_IO_CTRL @ 416..511`:

- **Tree Construction Rule (Host `src/spec_decode.c`, `< 0.005 ms`):**
  - Root node `0` is always the committed anchor token `cur_tok` (`parent_idx[0] = 0xFF`, `depth[0] = 0`).
  - Walk draft positions `d = 0, 1, ...` greedily adding the primary spine (`tok1[d]`) AND opening a side fork (`tok2[d]`) **ONLY** when:
    1. `p1[d] < 0.70f && p2[d] >= 0.20f` (Gate 14C-2 exact bimodal threshold), AND
    2. `n_forks < 2` (hard cap of **at most `2` forks** -> guarantees `<= 2` active VTCM checkpoint slots!), AND
    3. Remaining node budget `<= 8` allows at least `1` node for the branch.
  - **Mandatory DFS Topological Ordering Invariant (Critical for `+0 B` VTCM Stack!):**
    Assign node indices `t ∈ [0 .. K-1]` (`K <= 8`) in **strict Depth-First Pre-Order (DFS)** so that:
    1. `parent_idx[0] = 0xFF`, and for every `t >= 1`: **`parent_idx[t] < t`**.
    2. **Stack-Lifo Invariant:** Every subtree rooted at a child of a fork node `f` occupies a **contiguous** index range `[child_start .. child_end]`. When `parent_idx[t] == f < t - 1` (backtracking to start the alternate branch of fork `f`), `f` is ALWAYS the **top** of the fork stack (depth `<= 2`)!
    - *Example (1 fork at node `1`, `K=8`):*
      - Spine branch A: `0 (root) -> 1 (fork f0) -> 2 -> 3 -> 4 -> 5`
      - Side branch B from `1`: `6 (parent=1, depth=2) -> 7 (parent=6, depth=3)`
      - `parent_idx = [0xFF, 0, 1, 2, 3, 4, 1, 6]`
      - `depth      = [0,    1, 2, 3, 4, 5, 2, 3]`
      - `attn_mask` (8-bit ancestor bitmask per row `t`, derived on DSP from `parent_idx`!):
        `[0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x43, 0xC3]` (node `6` attends ONLY to `{0, 1, 6}`; node `7` attends ONLY to `{0, 1, 6, 7}` — zero leakage from `{2, 3, 4, 5}`!)
    - *Example (2 forks at nodes `0` and `1`, `K=8`):*
      - `parent_idx = [0xFF, 0, 1, 2, 1, 4, 0, 6]` (fork stack depth = `2`: push `0` before child `1`, push `1` before child `2`, pop `1` at node `4`, pop `0` at node `6`!).

### 3.2 Zero-ABI-Break `q4_cmd_t` Tree Packing (`Q4_STEP_FLAG_TREE_VERIFY = 1u << 23`)

- **On `Q4_OP_FORWARD_TRUNK` (`VERIFY_NOMUT | TREE_VERIFY`, `batch_k = K <= 8`):**
  - `cmd.arg[5]`: `uint8_t parent_idx[8]` packed little-endian (`parent_idx[t] = (uint8_t)((cmd.arg[5] >> (8u * t)) & 0xFFu)`).
  - `cmd.arg[6]`: `uint8_t depth[8]` packed little-endian (`depth[t] = (uint8_t)((cmd.arg[6] >> (8u * t)) & 0xFFu)`).
  - DSP validates in `q4_engine_forward_trunk`: `K <= 8`, `parent_idx[0] == 0xFF`, `depth[0] == 0`, for all `t >= 1`: `parent_idx[t] < t` and `depth[t] == depth[parent_idx[t]] + 1`, and count of nodes with `out_degree >= 2` (fork nodes) is **`<= 2`**. Any violation fails closed with `Q4_ERR_INVALID_ARG`!
  - DSP derives `uint8_t attn_mask[8]` (exact ancestor bitmask) and `uint8_t is_fork[8]` (whether node `t` has `>= 2` children -> needs VTCM save!) in `< 50` cycles.
- **On `Q4_OP_COMMIT_STATE (11)` or `Q4_OP_SPEC_COMMIT_AND_DRAFT (19)` (`TREE_VERIFY` set):**
  - `cmd.n_keep`: `1 .. 8` (length of winning accepted path along the verified tree!).
  - `cmd.arg[0]`: `uint8_t win_path[8]` packed little-endian (strictly ascending ancestor chain `[0, n1, n2, ..., n_{k-1}]` where `parent_idx[win_path[i]] == win_path[i-1]`).

### 3.3 Exact Byte-Level Proof of `+0 B` DDR VTCM `s_tile` Fork Checkpoint

Inspecting `dsp/vtcm_mgr.c:128-137` and `dsp/deltanet_hmx.c:943-1026` proves that **TWO complete FP32 GDN wave fork-checkpoint slots fit inside existing `vtcm->gdn.s_tile` (`2,048 KiB`) with ZERO DDR allocation and ZERO aliasing**:

**Why:** In `dn_rec_wave_pipe_worker` (`dsp/deltanet_hmx.c:972`), `nomut == 1` disables DDR writeback (`do_wr = 0`). Thus only **2** ping-pong uDMA read slots (`vslot[w & 1]`) are live instead of 3! The upper half of `vtcm->gdn.s_tile` is **100% unused during `VERIFY_NOMUT`**:

| VTCM Mode B Region (`vtcm_mgr.c:128-137`) | Offset from `overlay_base` (`+96 KiB`) | Size (`KiB`) | `v81` (`8` heads/wave, `wb = 512 KiB`) | `v79` (`6` heads/wave, `wb = 384 KiB`) | `v75/v73` (`4` heads/wave, `wb = 256 KiB`) | Aliasing Check |
|---|---:|---:|---|---|---|--|
| `s_tile` Read Slot 0 (`vslot[0]`) | `+0` | `512` | `[0 .. 512 KiB)` (live active wave `w % 2 == 0`) | `[0 .. 384 KiB)` | `[0 .. 256 KiB)` | Disjoint |
| `s_tile` Read Slot 1 (`vslot[1]`) | `+512` | `512` | `[512 .. 1,024 KiB)` (uDMA prefetch wave `w+1`) | `[384 .. 768 KiB)` | `[256 .. 512 KiB)` | Disjoint |
| **`s_tile` Fork Slot 0 (`fork_s[0]`)** | **`+1,024`** | **`512`** | **`[1,024 .. 1,536 KiB)` (`8 × 64 KiB` FP32)** | **`[768 .. 1,152 KiB)` (`6 × 64 KiB`)** | **`[512 .. 768 KiB)` (`4 × 64 KiB`)** | **Disjoint inside `s_tile`!** |
| **`s_tile` Fork Slot 1 (`fork_s[1]`)** | **`+1,536`** | **`512`** | **`[1,536 .. 2,048 KiB)` (`8 × 64 KiB` FP32)** | **`[1,152 .. 1,536 KiB)` (`6 × 64 KiB`)** | **`[768 .. 1,024 KiB)` (`4 × 64 KiB`)** | **Disjoint inside `s_tile`!** |
| `wy_scratch` (`+2,048..3,072 KiB`) | `+2,048` | `1,024` | **UNUSED** (`want_wy` requires `K >= 16`) | UNUSED | UNUSED | Untouched |
| `wgt_buf[0..1]` + `act_scratch` + `hmx_crotons` + `conv_hist` | `+3,072..8,096` | `5,024` | Untouched during `dn_rec_wave_pipe_worker` | Untouched | Untouched | Untouched |
| **TOTAL `s_tile` USED** | — | **`<= 2,048 KiB`** | **`2,048 / 2,048 KiB` (`100%` exact fit!)** | **`1,536 / 2,048 KiB` (`512 KiB` free!)** | **`1,024 / 2,048 KiB` (`1,024 KiB` free!)** | **`+0 B` DDR, `+0 B` VTCM!** |

*(Fallback on `4 MiB` VTCM Tier-2 SKUs where `s_tile_bytes = 512 KiB`: `vslot[0..1]` uses `s_tile` `2 × 256 KiB` while `fork_s[0..1]` cleanly borrows `vtcm->gdn.wgt_buf[0]` `0..512 KiB`, which is 100% idle during `dn_rec_wave_pipe_worker`!)*

**Per-Worker DFS Tree Recurrence Algorithm (`dn_head_tree_step_f32`, inside `dn_rec_wave_pipe_worker`):**
Each HVX worker `wid` owns head `hi` exclusively (`S = s_wave + hi * 64 KiB`, `F0 = fork_s[0] + hi * 64 KiB`, `F1 = fork_s[1] + hi * 64 KiB`) — **ZERO inter-thread synchronization**!
```c
/* Stack holds at most 2 active fork nodes (verified <= 2 forks at entry). */
uint8_t fork_node[2];
uint8_t fork_rem_children[2]; /* remaining unvisited children of this fork */
int     sp = 0;               /* 0, 1, or 2 */

for (uint32_t t = 0u; t < K; t++) {
    /* 1. If backtracking to a fork ancestor (parent[t] != t - 1), restore S from top of stack! */
    if (t > 0u && parent[t] != (uint8_t)(t - 1u)) {
        while (sp > 0 && fork_node[sp - 1] != parent[t]) sp--;
        /* ASSERT: sp > 0 && fork_node[sp - 1] == parent[t] (guaranteed by DFS invariant!) */
        float *src_f = (sp == 1) ? F0 : F1;
        q4_hvx_memcpy_128b(S, src_f, 128u * 128u * sizeof(float)); /* 64 KiB VTCM->VTCM: ~0.24 us! */
        if (--fork_rem_children[sp - 1] == 0u) sp--;              /* pop on final branch */
    }
    /* 2. Advance head S in-place for node t -> writes o_out[t, vh, :] */
    dn_head_step_f32(S, q_t, k_t, v_t, g_t, beta_t, o_t, 0);
    /* 3. If node t is itself a fork (out_degree[t] >= 2), snapshot S into VTCM fork_s[sp]! */
    if (out_degree[t] >= 2u) {
        float *dst_f = (sp == 0) ? F0 : F1;
        q4_hvx_memcpy_128b(dst_f, S, 128u * 128u * sizeof(float)); /* 64 KiB VTCM->VTCM: ~0.24 us! */
        fork_node[sp]         = (uint8_t)t;
        fork_rem_children[sp] = out_degree[t] - 1u; /* next child t+1 uses live S immediately! */
        sp++;
    }
}
```
- **Total Fork Copy Latency Across All 30 GDN Layers:** At most `4` 64 KiB VTCM copies/wave (`2` saves + `2` restores) × `4` waves × `30` layers = `480` per-thread `64 KiB` VTCM copies @ `512` pcycles (`0.24 us`) = **`0.115 ms` total** (`+0 B` DDR)!

### 3.4 Exact `+0 B` Tree `conv1d` (GDN `30L` + Layer-1 Engram PLE) & QSA Tree Attention (`10L`)

1. **Tree `conv1d` (`dsp/deltanet_hmx.c` & `dsp/q4_engine.c` PLE):**
   - Precompute `int8_t anc[8][9]` on stack (`72 B`): for each node `t ∈ [0..K-1]` and lag `d ∈ [1..9]`, `anc[t][d-1]` holds the tree node index `d` parent hops above `t`, or `-m` (`m ∈ [1..9]`) indexing committed history `hist[HIST_LEN - m]` once walking past root `0`!
   - GDN `conv1d (k=4, d=1)` for node `t` reads taps `(anc[t][2], anc[t][1], anc[t][0], t)`.
   - Layer-1 PLE `conv1d (k=4, d=3)` for node `t` reads taps `(anc[t][8], anc[t][5], anc[t][2], t)`.
   - **Zero extra shadow conv buffers (`+0 B` DDR);** `ctx->shadow.gdn_qkv` already saves all `K <= 8` raw `qkv` inputs!
2. **QSA Sparse Attention (`dsp/qsa_attn.c`, `10` Layers):**
   - **IMRoPE Position:** Node `t` uses logical position **`pos_t = pos_start + depth[t]`** (NOT `pos_start + t`!) so sibling branches at the same tree depth receive **identical rotary embeddings**!
   - **KV Cache Staging (`VERIFY_NOMUT`):** Node `t` writes its quantized K/V into temporary uncommitted slot `pos_start + t` (`<= 8` runway slots already reserved by `verify_runway_toks = 64`!).
   - **Tree Attention Mask (`attn_mask[8]`):**
     - Node `t` attends to ALL committed prefix tokens `[0 .. pos_start - 1]` (or selected top-512 sparse blocks when `pos_start > 2048`), PLUS **ONLY** the uncommitted verify slots `j ∈ [0 .. K-1]` where **`(attn_mask[t] >> j) & 1u == 1`** (masking non-ancestor sibling slots to `-FLT_MAX` before softmax!).
     - Bypass `qsa_attn_batch_union8_run` (which assumes dense lower-triangular linear causality) when `Q4_STEP_FLAG_TREE_VERIFY` is set and route through the per-query mask-aware `qsa_attn_tree_dispatch` (`K <= 8` queries, `< 0.05 ms` mask overhead).
   - **`Q4IX` Indexer:** Under `VERIFY_NOMUT`, `qsa_idx_append` is deferred to `q4_qsa_commit` (via `ctx->shadow.qsa_ki` — already shipped!).

### 3.5 Winning-Path Commit & Compaction (`Q4_OP_COMMIT_STATE` / `Q4_OP_SPEC_COMMIT_AND_DRAFT`)

Given `win_path[0 .. n_keep - 1]` (`n_keep ∈ [1..8]`, `win_path[0] == 0`):
1. **GDN (`30L`, `q4_deltanet_commit`):** Replay `t = win_path[0], ..., win_path[n_keep - 1]` from `ctx->shadow.gdn_qkv`, `gdn_kv_norm`, `gdn_gb` into committed `gdn_conv` and `gdn_s` (reuses exact existing `dn_commit_wave_pipe_worker` with indirection `uint32_t ti = win_path[step]`!).
2. **PLE (`L1`, `q4_ple_commit`):** Advance `ple_conv_hist` using `win_path[0 .. n_keep - 1]` from `ctx->shadow.ple_in`.
3. **QSA KV Compaction (`10L`, `q4_qsa_commit`):**
   - For `i = 0 .. n_keep - 1`, let `src = win_path[i]`: if `src != i`, copy quantized K (`512 B`), V (`256 B`), and scale (`32 B`) from slot `(pos_start + src) % rc` -> `(pos_start + i) % rc` (strictly forward order `i <= src` guarantees zero clobbering without a temp buffer!). Total worst-case copy = `10 × 7 × 800 B = 56 KiB` (`< 0.01 ms`!).
   - Append `ctx->shadow.qsa_ki[slot][win_path[i]]` at logical position `pos_start + i` into `Q4IX`.
4. **DFlash2 Taps Compaction:** For `i = 0 .. n_keep - 1`, if `win_path[i] != i`, copy `df_taps[win_path[i]] -> df_taps[i]` (`40 KiB/tok`, `<= 280 KiB` total in DSP L2) before `q4_spec_dflash2_ingest_ref(..., n_keep)`!
5. Update `state->seq_len = pos_start + n_keep`, `state->pending_verify_k = 0`.

### 3.6 Mandatory Unit Tests (`[UNIT-32C]`)

1. **DSP (`dsp/tests_sim/test_golden_host.c`):**
   - Construct 3 canonical `K=8` trees: (a) 0-fork linear chain, (b) 1-fork spine (`parent=[0xFF,0,1,2,3,4,1,6]`), and (c) 2-fork spine (`parent=[0xFF,0,1,2,1,4,0,6]`).
   - Run `Q4_OP_FORWARD_TRUNK(VERIFY_NOMUT | TREE_VERIFY)` on a synthetic 4-layer GDN+QSA+PLE+MoE trunk, then select EACH distinct root-to-leaf path `win_path` and run `Q4_OP_COMMIT_STATE(TREE_VERIFY)` (and `Q4_OP_SPEC_COMMIT_AND_DRAFT(TREE_VERIFY)`).
   - Compare every node's hidden state, `lm_head` logits, AND post-commit GDN `S`, `gdn_conv`, `ple_conv`, QSA KV, `Q4IX`, and `df_taps` against an independent linear `Q4_OP_FORWARD_TRUNK` run on ONLY that `win_path` token sequence -> assert **`0`-ULP bit-exact match** (or `<= 1e-6` if HMX active) across `Q4_HOST_THREADS = 8, 6, 1`, `sfb == 0`, and **`+0 B` DDR allocation**!
   - Negative fail-closed tests: assert `Q4_ERR_INVALID_ARG` on `K > 8`, `parent_idx[t] >= t`, non-DFS backtrack, or `> 2` forks.
2. **Host (`src/test_host_unit.c`):**
   - Test confidence-adaptive tree builder on bimodal `(p1, p2)` vectors (verify `0` forks when `p1 >= 0.70`, `1` fork when 1 slot satisfies `p1 < 0.70 && p2 >= 0.20`, capped at `2` forks when `>= 3` slots qualify; verify strict DFS `parent_idx[t] < t` invariant and exact `win_path` extraction on greedy match/mismatch/B6 EOS clamping!).

---

## Appendix — Cross-Wave Implementation Order & Lockstep Checklist

| Order | Wave | Files (`dsp/` vs `src/` + `include/`) | Expected Headline Gain (`SM8850` `V5-A`) |
|---|---|---|---|
| **1** | **Wave-15A-2** | `include/q4_ipc.h` (`OP=19`, `RGN=16`, `FLAG_TAPS_DSP_LOCAL`, `CAP` bits) + `dsp/q4_dsp_main.c` + `dsp/spec_draft.c` + `src/fastrpc_bridge.c` + `src/spec_decode.c` | `-1.5 to -3.2 ms/cycle` (`-99.75%` cache sync, `4 -> 2` RTTs -> `+1.5–3.5 tok/s` decode) |
| **2** | **Wave-13C** | `include/q4_ipc.h` (`OP=25,26`, `FLAG_DENSE_BATCHED`) + `dsp/q4_matmul.c` + `dsp/q4_engine.c` + `dsp/q4_dsp_main.c` + `src/fastrpc_bridge.c` | `P=2000` Solo NPU prefill **`156.6 -> 183.0 tok/s`** (`+16.9%` over 13B, `+60.9%` over baseline) |
| **3** | **Wave-14C-2** | `include/q4_ipc.h` (`FLAG_TREE_VERIFY`, `CPL_FLAG_DRAFT_TOP2`) + `dsp/deltanet_hmx.c` + `dsp/qsa_attn.c` + `dsp/q4_engine.c` + `dsp/spec_draft.c` + `src/spec_decode.c` + `src/fastrpc_bridge.c` | Decode **`45.4–62.7 tok/s`** (`44 GB/s`) / **`53.1–73.3 tok/s`** (`62.5 GB/s` w/ 15A-2), `+0 B` DDR! |
