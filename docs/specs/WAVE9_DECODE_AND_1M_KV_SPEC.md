<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Wave-9 (`arm26a`) Engineering Specification: True `1M` NPU QSA KV Paging, `hc` Phase-2 Overhaul, and Decode Stack A3

**Status:** Zero-ABI-Break / Zero-IDL-Change Architecture Spec (`0` FastRPC IDL edits, `0` `sizeof(q4_ipc_ring_t)` changes)  
**Target Artifacts:** `dsp/build/arm26a_wave9_v81.so` (primary SM8850 `v81`), `dsp/build/arm26a_wave9_v79.so` (Beta SM8750 `v79`), `src/build/libharmony_engine.so` (16 KB Play JNI), `src/build/q4-npu` (CLI).  
**Live Silicon Baseline (`arm25a_wave8_v81.so`, SM8850 `2,112 MHz` stock, `V4_fitq_10g_base.q4rm`, `chunk=64`, `0` fallbacks):**  
- Prefill `P=512+2000` (`--spec mtp`): `total = 55,594.7 ms` (`1.28×` vs `arm24a`), `gdn = 9,962.2 ms` (`1.60×`), `mtp = 3,344.5 ms` (`2.31×`), **`hc = 6,073 ms` (DF2) / `7,641 ms` (MTP)** (`#1` remaining prefill headroom!).  
- Decode zero-miss (`arm25a`): `+14.2%` to `+19.6%` over `arm24a`; remaining uncaptured pure-SW wins are **Decode Stack A3** (`out_tokens[K]` fused DSP greedy argmax + `K=4` alignment) and **`hc` Phase-2** (`hc_write`+`hc_norm` fusion + anti-aliased `hn`).  
- Context capacity: Host `q4_kv_cache_t` (`src/kv_spill.c`) + Android Play JNI already scale lazily to `1,048,576` (`1M`) at `0 B` spill disk for `seq_len <= 16,384` and `4.21 MiB` host metadata, while `dsp/qsa_attn.c:87` currently returns `Q4_ERR_CTX_OVERFLOW` past `st->max_ctx_len` (`16,384`).

---

## 1. Pillar 1 — True End-to-End `1M` (`1,048,576`) NPU QSA KV Paging

### 1.1 Architecture Tradeoff: Host-Pre-Gathered Top-K Slab vs. DSP Reentry Page-Fault (`KV_FETCH`)

Qwen4 has `30` constant-state Gated DeltaNet layers (`60 MiB` FP32 `S` + `2.81 MiB` conv1d, invariant to sequence length) and **`10` trunk QSA sparse-attention layers (`L % 4 == 3`) + `1` MTP layer (`blk.40`, `slot = 10`)**. At each QSA layer `L`, the `R=4` block indexer selects at most `512` blocks (`<= 2,048` tokens/query; `<= 4,096` union blocks per `8`-query prefill group) using **`iq[t] = w_iq @ x_in[L]`**, which does not exist until layer `L` executes inside `Q4_OP_FORWARD_TRUNK`.

| Architecture | Mechanism | FastRPC / Sync Overhead | Quality / Exactness | `K=1` & `K=64` Support | Verdict |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Option A1:** Per-layer split `LAYER_RANGE` host pre-gather | Host splits `FORWARD_TRUNK` at all `10` QSA layers, reads `sel_blocks`, fills slab, resumes next `LAYER_RANGE` | `10` extra ring submits + `10×` `buf_R` (`K × 32 KiB`) save/restore + `20×` `dcache_clean/inv` | Exact, but breaks single-call `FORWARD_TRUNK` & slows `<= 16K` | Clunky at `K=64` | **`REJECT`** |
| **Option A2:** Speculative previous-step Top-K pre-gather | Host pre-fills layer `L` with step `t-1` Top-K blocks before `FORWARD_TRUNK` | Low when static, **high churn (`10–35%` decode, `80–100%` prefill)** | **Lossy** unless paired with DSP miss-fault fallback | Fails prefill | **`REJECT`** |
| **Option B (SELECTED):** **Hot Ring + Shared Gather Arena + `miss_mb` Reentry (`KV_EVICT` / `KV_FETCH`)** | Fixed `137.50 MiB` (`K8V4`) DSP DMA-BUF partitioned into **`11 × 14,336`-tok Hot Ring** + **`4,096`-blk Shared Gather Arena**; DSP faults cold blocks through existing `ring->miss_mb` (`~2–5 µs` uncached wakeup, **`0` FastRPC ioctls!**) | **`0` overhead for `seq_len <= 14,272`** (`0` mailbox ops, `0 B` disk); `~10 µs`/layer mailbox RTT above `14,272` | **100.000% mathematically bit-exact** vs dense `1M` KV across `K=1..64` & `VERIFY_NOMUT` | Native `K=1..8` & `K=64` (`union8`) with **0 Flash-Softmax kernel changes** | **`GO (CANONICAL)`** |

### 1.2 Exact Fixed `137.50 MiB` (`K8V4`) / `181.50 MiB` (`INT8_SYM`) DSP DMA-BUF Partition

In `src/fastrpc_bridge.c` `layout_kv_slab()` (`:1993–2034`):
- **When `max_context <= 16,384`:** Keep the exact existing flat slab (`res_ctx = max_context`, `qsa_k_idx_pending = 0ULL`) — **0 bytes and 0 cycles changed**.
- **When `max_context > 16,384` (`32K / 128K / 256K / 1M`):** Allocate the **EXACT SAME `137.50 MiB` (`K8V4_G64`) / `181.50 MiB` (`INT8_SYM`)** Tier-1 DMA-BUF slab (`Q4_RGN_KV_CACHE`), partitioned at init with **zero migration at the 14K boundary**:

| Sub-Region inside `Q4_RGN_KV_CACHE` | Token / Block Capacity | `K8V4_G64` (`800 B/tok`) | `INT8_SYM` (`1,056 B/tok`) | Role & Addressing |
| :--- | :--- | ---: | ---: | :--- |
| **1. Per-Layer Hot Ring (`10` trunk + `1` MTP)** | `11 × 14,336` tok (`224` pages of `64` tok: `14,272` committed + `64` `VERIFY_NOMUT` runway) | `120.31 MiB` | `158.81 MiB` | Planar `(K, V, S)` matching existing `qsa_kv_store`/`load` with `ring_slot = pos % 14336`. While `seq_len <= 14,272`, `ring_slot == pos` (`0` evicts, `0` fetches, `0 B` spill file!). |
| **2. Shared Top-K Gather Arena (`1` active layer)** | `16,384` tok (`4,096` `R=4` blocks — covers full `union8` `8 × 512`!) | `12.50 MiB` | `16.50 MiB` | Planar `gather_k[16384]`, `gather_v[16384]`, `gather_s[16384]` populated on-demand by host `KV_FETCH` for cold blocks (`cell < ring_min_pos`). |
| **3. `q4_kv_paging_desc_t` + Alignment Headroom** | `128 B` descriptor (`"4KVP"`) at slab tail | `4.69 MiB` free | `6.19 MiB` free | Pointed to by unused `q4_state_desc_t.qsa_k_idx_pending` (`@72`, verified `0` references in `dsp/` & `src/`!). |
| **Total `Q4_RGN_KV_CACHE` Slab** | **Supports `1,048,576` (`1M`) tokens** | **`132.81 <= 137.50 MiB`** | **`175.31 <= 181.50 MiB`** | **`+0 B` Tier-1 DSP VA vs existing `16K` slab!** |

### 1.3 Zero-ABI-Break Descriptors & `miss_mb` Reentry Protocol (`0` IDL Changes)

#### A. `q4_kv_paging_desc_t` (`128 B`, placed inside `Q4_RGN_KV_CACHE`, address in `q4_state_desc_t.qsa_k_idx_pending @72`)
```c
#define Q4_KV_PAGING_MAGIC 0x50564B34u /* "4KVP" */
#define Q4_KV_PAGING_VER   1u
#define Q4_KVP_FLAG_EXT40_IDX  (1u << 0) /* idx_ext40_vaddr backs ix_pooled_bf16 via uDMA desc_type=10 */
#define Q4_KVP_FLAG_IDX_INT8   (1u << 1) /* Optional 130 B/blk INT8+FP16 indexer (325 MiB @ 1M vs 640 MiB BF16) */

typedef struct q4_kv_paging_desc_s {
    uint32_t magic;                /* @0   Q4_KV_PAGING_MAGIC ("4KVP") */
    uint32_t version;              /* @4   1 */
    uint32_t logical_max_ctx;      /* @8   Up to 1,048,576 (1M) */
    uint32_t ring_cap_toks;        /* @12  14,336 (multiple of 64; >= 256) */
    uint32_t verify_runway_toks;   /* @16  64 (reserved uncommitted slots for 0-byte-diff VERIFY_NOMUT) */
    uint32_t gather_cap_blocks;    /* @20  4,096 (16,384 tokens) */
    uint32_t flags;                /* @24  Q4_KVP_FLAG_* */
    uint32_t kv_slab_region_id;    /* @28  Q4_RGN_KV_CACHE slot in ring->regions[] */
    uint64_t gather_k_vaddr;       /* @32  DSP VA of Shared Gather Arena K plane (128B aligned) */
    uint64_t gather_v_vaddr;       /* @40  DSP VA of Shared Gather Arena V plane (128B aligned) */
    uint64_t gather_s_vaddr;       /* @48  DSP VA of Shared Gather Arena Scales plane (128B aligned) */
    uint64_t idx_ext40_vaddr;      /* @56  Optional 40-bit EXT_VA40 indexer slab (0 = DSP heap <= 64K) */
    uint64_t idx_layer_stride_b;   /* @64  Byte stride between QSA slots inside idx_ext40_vaddr */
    uint32_t idx_cap_blocks;       /* @72  Committed block capacity per layer in idx_ext40_vaddr */
    uint32_t reserved[13];         /* @76..127 */
} q4_kv_paging_desc_t;
_Static_assert(sizeof(q4_kv_paging_desc_t) == 128, "q4_kv_paging_desc_t must be 128 bytes");
```
*(Note: `q4_state_desc_t.reserved[8]` at `@248..255` is reserved for Wave-6 `Q4LP` per `dsp/q4_dsp_internal.h:129` — untouched!)*

#### B. Reusing Idle `q4_miss_mailbox_t` (`8,448 B`) During QSA Layers (`0` New Ring Bytes!)
MoE `miss_mb` is 100% idle during every QSA layer (`L % 4 == 3` + `blk.40`), and `src/fastrpc_bridge.c:1417–1424` ALREADY spin-polls `ring->miss_mb.dsp_req_seq != host_ack_seq` inside `eng_ring_submit()`. Add two additive `req_flags` bits (existing bits `0..1` untouched):
- **`Q4_MB_FLAG_KV_EVICT = (1u << 2)`:** Triggered ONLY when a committed write (`!nomut`) or `q4_qsa_commit` is about to overwrite an occupied `64`-token ring page (`pos >= ring_cap - verify_runway = 14,272` and `(pos & 63u) == 0u`).
  - `layer_id = slot (0..10)`, `n_misses = 1` (or up to `11` batched!), `n_hits = evict_logical_page (old_pos >> 6)`, `batch_k = (valid_toks << 16) | ring_page_slot (0..223)`.
  - DSP runs `q4_dcache_clean` on that `51.2 KiB` planar page (`K`, `V`, `S`), release-stores `dsp_req_seq++`.
  - Host `q4_kv_serve_mailbox()` reads the `51.2 KiB` page from `eng->slabs[skv].host_ptr` (invalidating only the `51.2 KiB` slice or `dmabuf_sync_dir`), packs interleaved `800 B/tok` (or `4 KiB`-aligned `R=4` blocks, see §1.4!), calls `q4_kv_put_page(eng->kv_spill, slot, evict_logical_page, ...)`, and stores `host_ack_seq = dsp_req_seq`.
  - **Amortized cost:** `10 × 51.2 KiB = 512 KiB` once per `64` tokens = **`8 KiB/tok` (`< 0.15 ms / 64 tok` = `~2 µs/tok`)**!
- **`Q4_MB_FLAG_KV_FETCH = (1u << 3)`:** Triggered after `qsa_idx_select_*` / `qsa_prefill_union8_group` whenever any selected block `b` has `4*b < ring_min_pos` (`ring_min_pos = (committed_len > 14272) ? ((committed_len - 14272 + 63) & ~63) : 0`).
  - DSP deduplicates cold `blk_id`s into `(uint32_t *)miss_mb.entries` (`<= 2,048` `uint32_t` = **`<= 8,192 B`, exact fit in `entries[256]`!**; if `union8` has `2,049..4,096` cold blocks, split into 2 calls with `n_hits = gather_dst_blk_off = 0` then `2048`), sets `layer_id = slot`, `n_misses = n_cold`, `req_flags = Q4_MB_FLAG_KV_FETCH`, release-stores `dsp_req_seq++`.
  - Host runs `q4_kv_gather_blocks_planar()` (`src/kv_spill.c`) directly into the Shared Gather Arena DMA-BUF (`gather_k/v/s` at `gather_dst_blk_off * 4`), syncs DMA-BUF to DSP, stores `host_ack_seq = dsp_req_seq`.
  - DSP invalidates only `n_cold * 4 * bpt` bytes in Gather Arena (`<= 1.56 MiB` at `K=1`), maps each cold `sel_ids[m]` (or `ublks[u]`) to synthetic cell ID `Q4_KV_GATHER_TAG | (gather_slot * 4 + (cell & 3))` (`Q4_KV_GATHER_TAG = 0x80000000u`), and runs the **EXACT EXISTING `qsa_gqa8_scan_slice` / `qsa_u8` Flash-Softmax kernels!**
  - Inside `qsa_kv_load_head()` (`dsp/qsa_attn.c:226`):
    - If `pos & Q4_KV_GATHER_TAG`: read from `gather_{k,v,s}_vaddr` at `tok_idx = pos & 0x7FFFFFFFu`!
    - Else if `ctx->kv_paged`: read from `ring_slot = pos % ring_cap`!
    - Else (`seq_len <= 16,384` flat mode): untouched direct `tok_idx = lidx * max_ctx_len + pos`!

### 1.4 Two Critical `1M` Real-Silicon Hazards Caught by Rule #2 Accounting

1. **Hazard #1 — `16.6×` UFS Read Amplification in `src/kv_spill.c` (`53,248 B` 64-tok page vs `4,096 B` `R=4` block!):**
   - Currently `src/kv_spill.c:38` spills whole `64`-token (`16`-block) pages (`53,248 B` disk stride for `K8V4`). At `1M` context, `~333` scattered cold `R=4` blocks (`3,200 B` each) hit `~256` distinct `53,248 B` pages = **`13.6 MiB/layer` × `10` = `136.4 MiB` UFS/step → `~114 ms/step`!**
   - **Wave-9 Fix in `src/kv_spill.c`:** Align each `R=4` block to **`4,096 B` (`4 KiB`)** inside the spill file (`3,200 B` `K8V4` payload fits in **1 single `4 KiB` UFS 4.1 `O_DIRECT` sector**, `78.1%` packing; `16 × 4 KiB = 64 KiB` per 64-tok page, still written sequentially in 1 `64 KiB` `pwrite` on `KV_EVICT`!). On `KV_FETCH`, `q4_kv_gather_blocks_planar()` reads **ONLY the selected `4 KiB` sectors** (coalescing contiguous blocks within the same `64 KiB` page via parallel QD8 `pread` pool!).
   - **Impact at `1M`:** UFS read drops **`136.4 MiB → 13.64 MiB` (`10×` less I/O)**, slashing `1M` UFS latency from **`~114 ms → ~27 ms` (`~7–10 ms/tok` amortized across `K=4` speculative verify sharing ~75% of selected blocks!)** at `10.00 GiB` spill disk (`K8V4`).

2. **Hazard #2 — Unsigned-PD cDSP Heap OOM on `ix_pooled_bf16` Past `128K` (`640 MiB` at `1M`!):**
   - `dsp/qsa_attn.c:395` currently allocates `ix_pooled_bf16` via cDSP `memalign()` (`256 B/blk`). That works cleanly through `32K` (`22 MiB`) and `64K` (`44 MiB`), tightens at `128K` (`88 MiB`), and **WILL OOM unsigned-PD cDSP heap (`~64–256 MiB` limit) at `256K` (`176 MiB`) and `1M` (`640–704 MiB`)**!
   - **Wave-9 Fix:** When `max_context > 65,536`, back `ix_pooled` with a lazy host-allocated **`Q4_RGN_FLAG_EXT_VA40` DMA-BUF** (`idx_ext40_vaddr`, **0 bytes of 32-bit DSP VA, 0 bytes of cDSP heap!**) grown in `64K`-token (`16 MiB/10L` INT8 or `32 MiB/10L` BF16) chunks only when `seq_len` crosses each `64K` threshold (`0 B` startup RAM!). DSP streams `ix_pooled` in double-buffered `256 KiB` chunks into `vtcm->qsa.idx_scratch` (`512 KiB`, `dsp/vtcm_mgr.c:156`) via `uDMA desc_type=10` (`75.36 GB/s`).
   - *(Optional Wave-9B: `Q4_KVP_FLAG_IDX_INT8` `130 B/blk` halves `1M` indexer RAM `640 → 325 MiB` and scan latency `10.3 → 5.2 ms` across all 10 layers!)*

### 1.5 Verified Bytes & Latency Matrix (`32K` / `128K` / `1M`, `K8V4_G64`, 10 Trunk QSA Layers)

| Context (`seq_len`) | DSP Tier-1 KV Slab | Host Spill File (`4K`-blk `K8V4`) | `10L` Indexer (`EXT_VA40` BF16 / INT8) | Indexer Scan (`10L @ 65 GB/s`) | Est. Cold Blks/L (Ring / RAM / UFS) | UFS Read (`4K`-blk vs old `64t`-pg) | Added `K=1` Paging Latency (`4K`-blk) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **`<= 14,272`** | `137.50 MiB` | **`0 B`** | `<= 9 MiB` (DSP heap) | `<= 0.15 ms` | `0 / 0 / 0` | **`0 B`** | **`0.00 ms`** |
| **`32K` (`32,768`)** | `137.50 MiB` | `0.31 GiB` | `20.0 / 10.2 MiB` | `0.32 / 0.16 ms` | `282 / 204 / 26` | `1.06 MB` vs `10.6 MB` | **`~2.8 ms`** (`0.32` idx + `2.1` UFS + `0.39` mb) |
| **`128K` (`131,072`)** | `137.50 MiB` | `1.25 GiB` | `80.0 / 40.6 MiB` | `1.29 / 0.66 ms` | `180 / 128 / 204` | `8.36 MB` vs `83.6 MB` | **`~18.5 ms`** (`1.29` idx + `16.7` UFS + `0.52` mb) |
| **`1M` (`1,048,576`)** | `137.50 MiB` | `10.00 GiB` | `640.0 / 325.0 MiB` | `10.3 / 5.2 ms` | `128 / 51 / 333` | **`13.64 MB` vs `136.4 MB`** | **`~38.2 ms` (`~33 ms` I8; `~10 ms/tok` @ `K=4`!)** |

### 1.6 Mandatory `1M` Parity & Verification Tests (`0` Silicon Needed to Prove Bit-Exactness!)
1. **`test_golden_host` (`Q4_HOST_THREADS=8` & `1`, `K=1` & `K=64`):** Configure a small synthetic ring (`ring_cap = 256`, `verify_runway = 64`, `logical_max_ctx = 4096`) backed by live `q4_kv_cache_t` (`src/kv_spill.c`, `4 KiB`-aligned `R=4` blocks, `resident_toks = 512` forcing real UFS/tmpfile spills!), run `1` QSA layer across **`pos = 0..2,500`** (`> 10×` ring wrap-around!) in BOTH:
   - `K=1` autoregressive decode (with `VERIFY_NOMUT` `K=4` + partial `COMMIT_STATE(n_keep=2)` + rollback check crossing a `64`-tok page boundary!), AND
   - `K=64` `union8` sparse prefill (`batch_k = 64` across `pos = 2,048..2,500` selecting cold spilled blocks!).
   - **Hard Gate:** `max_abs <= 1e-6`, `cos == 1.0000000` vs flat unpaged `4,096`-token dense reference; `0` ring-slot corruption after `VERIFY_NOMUT` rollback!
2. **`test_host_unit` (`src/test_host_unit.c`):** Verify `4 KiB`-aligned `R=4` block `O_DIRECT` spill + `q4_kv_gather_blocks_planar()` across `pos = 0..1,048,575` (`1M` tail blocks at `> 4 GiB` `uint64_t` offsets), asserting bit-exact planar `(K, V, S)` recovery and `0 B` spill file when `seq_len <= 14,272`.
3. **`hexagon-sim --mv81` & `--mv79`:** Run `qsa_kv_load_head` with `Q4_KV_GATHER_TAG` and `ring_slot` wraparound (`fails = 0`, `0` inner-loop spills).

---

## 2. Pillar 2 — `hc` Phase-2 Overhaul (`6,073 ms → ~2.0–2.5 s` Prefill & `−5..−8 ms/step` Decode)

### 2.1 Post-Wave-8 Audit: What Landed vs. Why `hc` Is Still `6,073 ms`
Wave-8 (`arm25a`) landed `4` important `hc` improvements (`q4_hc_write_ctx` 8T parallel, `k4/k2` `w_up` decode GEMV, `w_up` `super_pairs = 4 → 16`, and HVX `q4_hmx_fill_i8_bias_pre`), winning `−1.20 s` on MTP (`8,844 → 7,641 ms`, `1.16×`). **Why did `hc` remain `6,073 ms` (DF2) / `7,641 ms` (MTP)?** Direct audit of `dsp/q4_engine.c:916–1185` and `dsp/q4_matmul.c:3599–3830, 4550–4717` exposes **4 untouched bottlenecks still executing on every one of the `3,200` prefill HC blocks**:

1. **`6,553,600` Separate `G=64` Dual INT8 HMX Drains Still Run (`~2.0–2.5 s`):**
   - Both `w_down [256, 8192]` (`dsp/q4_matmul.c:3599`) and `w_up [8192, 256]` (`:4550`) still execute `q4_hmx_gemm_32x64_g64_dual_v81`, draining `out_crot` every `64` inner elements (`3,276,800` drains in `w_down` + `3,276,800` drains in `w_up` = **`6,553,600` drains** + `26.8 GB` VTCM `out_crot` traffic + `32`-group HVX epilogue summation in `w_down`!).
   - Compare live `SM8850` proof: `ple` (`1.34 TFLOPs` — nearly equal to `hc`'s `1.70 TFLOPs`!) runs in **`481 ms` TOTAL** using `arm23b`'s chained scaled-FP16 HMX (`q4_pipe_hf_hmx_cb`, `dsp/q4_matmul.c:4126`).
2. **`47.74 GB` of Unfused Activation DDR Bounce Still Runs (`~1.2–1.6 s`):**
   - `q4_hc_read_ex` (`dsp/q4_engine.c:1034–1118`) still executes **5 separate global dispatches bouncing `2.0 MiB` `hn`/`buf_fwht_rot` (> `1 MiB` L2!) through DDR:** `hc_norm` (`13.17 GB`) → `w_down FWHT-64` (`13.17 GB`) → `w_down quant_act_i8` (`6.59 GB`, `8` dispatches!) → `w_inj` (`6.59 GB`) → `w_up + hc_mix4` (`8.23 GB`), PLUS `q4_hc_write_ctx` (`14.82 GB`) re-reads/writes `R` separately right before the next block's `hc_norm` re-reads `R`! Total = **`62.56 GB` activation DDR**!
3. **`32 KiB` Token-Stride L1D Set Aliasing in `q4_hvx_hc_mix4_tile32_batch_f32_v81` (`dsp/asm/hvx_elem_v81.S:2784–2850`, `~0.6–0.9 s`):**
   - `r4 = 8,192 B` (`2×` L1D way size) and `r8 = 32,768 B` (`8×` L1D way size = exact `32 KiB` L1D size!). During `w_up` epilogue (`32` tokens × `4` streams on the same channel tile `d0`), ALL `128` cachelines map to **ONE single 8-way L1D set** (`100%` conflict miss rate across 8 threads!).
4. **`32,000` Single-Threaded (`1T`) `q4_hmx_pack_row_32xK_hf_v81` Calls + `1T` `w_up` `memcpy`/`FWHT-64`/`silu` (`dsp/q4_matmul.c:3732, 4599–4605, 4641` & `dsp/q4_engine.c:1103–1104`, `~0.3–0.5 s`):**
   - Every `w_down` runs `8×` `1T` `pack_row_32xK_hf(2048)` while Threads `1..7` idle; every `w_up` runs `1T` `scale + silu` + `1T` `memcpy(64 KiB)` + `1T` `q4_fwht64_apply_hvx(16384)` + `2×` `1T` `pack_row_32xK_hf(256)`!

### 2.2 Exact Wave-9 (`arm26a`) `hc` Phase-2 Implementation Blueprint

#### Step 2A — Chained Scaled-FP16 Deep-HMX for `Q8_G64` `w_down` (`K=2048`) & `w_up` (`K=256`) (`−1.8 to −2.3 s`)
Reuse `arm23b`'s proven `q4_pipe_hf_hmx_cb` (`0` scalar VTCM, `PURE_HMX_AUDIT_6_OF_6 = PASS`, `cos >= 0.99999`, `0` model re-quantization!):
1. **New zero-spill HVX helper (`dsp/asm/hvx_dequant_iq.S`):** `q4_hvx_t32_q8_g64_to_f16_scaled_v81(const int8_t *q_row, const uint16_t *sr_row, uint16_t *dst_f16, uint32_t k_tile, float *out_sw)`:
   - For a `Q8_G64` `TILE32` row slice of length `k_tile` (`2048` for `w_down`, `256` for `w_up`):
     - Pass 1 (or single-pass using exact upper bound `sw = max_{g}(sr[g]) * 127.0f / 256.0f`, **ZERO scan over `q_row`!**): computes `sw` strictly from the `ng_tile` (`4` or `32`) FP16 group scales `sr_row[0..ng-1]`, so `inv_sw = 1.0f / sw` guarantees `|q[i] * sr[g] * inv_sw| <= 256.0f` (100% FP16 overflow-free, exact dynamic range!).
     - Single HVX pass over `q_row[0..k_tile-1]`: for each `64`-elem group `g`, broadcast `g_scale = sr[g] * inv_sw`, expand `64` `int8` → `2 × 32` `int32` → `.qf32` → `vmpy(q.sf, g_scale)` → `.hf` (`2` HVX vector stores = `128 B` FP16/group!).
   - Pack `64` FP16 rows directly into `wgt_crot[hslot]` via existing `q4_hvx_pack_kt_32x64_crot_v81` (8T parallel!).
2. **`w_down [256, 8192]` Drain Reduction (`32×` fewer drains):**
   - `4` `k0` tiles (`K_tile = 2048`) × `4` `blk64` × `2 mi` = **`32` FP16 HMX drains per `w_down`** (`102,400` total across `3,200` blocks vs **`3,276,800`** in `arm25a`!).
   - Fits existing Map 5.2A VTCM verbatim (`wgt_raw[0]` = `2,112 KiB <= 2,176 KiB` single uDMA; `wgt_crot[0/1]` = `256 KiB <= 512 KiB`; `out_crot[0/1]` = `8 KiB <= 256 KiB`!).
3. **`w_up [8192, 256]` Drain Reduction (`4×` fewer drains) + `super_pairs = 32` (`2×` fewer HMX syncs vs Wave-8, `8×` vs pre-Wave-8!):**
   - `K_tile = 256` accumulates all `4` groups inside HMX before ONE single drain: `3,276,800 → 819,200` drains!
   - Each pair's `out_crot` shrinks **`4×`** (`32 KiB → 8 KiB` for `n_m = 2`), so **`super_pairs = 32u`** (`16` complete `ti` tiles = `256 KiB` `out_crot`, `512 KiB` `wgt_crot`) fits inside Map 5.2A VTCM → ONLY **`4` Thread-9 HMX syncs per `w_up`** (`12,800` total vs `25,600` in Wave-8 / `102,400` pre-Wave-8!).
   - Fused epilogue reads `out_crot` (`8 KiB/pair` vs `32 KiB/pair`), unscales by `sx[r] * sw[n]`, and immediately executes `hc_mix4` into `mixed_out` (0 `buf_hc_u` DDR!).

#### Step 2B — Fused Single-Pass 8T `hc_write + hc_norm + w_inj + FWHT-64 + act_f16_pack` (`−1.2 to −1.6 s` prefill, `−2.5 to −4.0 ms/step` decode)
Add `q4_hc_write_read_fused_ex()` (used for all `79` interior transitions `attn_write → ffn_read` and `ffn_write → next_layer_attn_read`; boundary layer 0 entry has `prev_bo == NULL`):
1. **Prefill (`batch_k >= 16`):** Single 8T `q4_pool_dispatch` (replacing `hc_write + hc_norm + w_inj + FWHT + 8× quant_act + 8× 1T pack_row` = **`13` dispatches → `1` dispatch!**):
   - Each worker iterates its assigned tokens `t` (`8` tokens/worker at `K=64`), keeping one token `R[t, 0..8191]` (`32 KiB`) **100% hot in L1D**:
     1. If `prev_bo`: update `R[t, c, d] += prev_bo[t, d] * 2*sigmoid(0.25*prev_inj[t, c])` in-place (1 pass over `R[t]`).
     2. Immediately compute 4-stream grouped RMSNorm `hn_t[0..8191]` in L1D (`0` re-read of `R`!).
     3. Immediately dot `hn_t` against `w_inj` (`64 KiB` F16 resident in L2 across all 8 threads) → `inj_out[t, 0..3]` (`0` DDR re-read of `hn`!).
     4. Store `hn_t` in **anti-aliased `hn_t32` layout** (see Step 2C below — `1` store only!).
     5. Run in-L1D `FWHT-64` on `hn_t` (reusing the L1D buffer — **eliminates `buf_fwht_rot` `13.17 GB` DDR completely!**) and convert directly to scaled-FP16 row slices `tmp_a_rm[k0_idx]` for `k0 ∈ {0, 2048, 4096, 6144}`!
   - **Barrier #1**, then **all 8 workers pack `act_crot` in parallel** (`8T` `q4_hmx_pack_row_32xK_hf_slice_v81`, killing `8×` `1T` `pack_row` stalls!).
   - **Activation DDR drop:** `62.56 GB → 23.03 GB` (**`−39.53 GB` eliminated — `2.72×` less activation DDR!**).
2. **Parallelize `lo` Epilogue (`scale(0.25) + silu + FWHT-64 + act_f16_pack`):** Fuse into 1 single 8T worker pass over `lo[K, 256]` (`8 KiB/worker` in L1D, `0` `memcpy`, `0` `1T` `silu`/`FWHT`/`pack_row`!).
3. **Decode (`batch_k < 16`):** Fuse `prev_bo` / `prev_inj` write directly into Phase 0 of `q4_hc_read_pipe_worker` (`dsp/q4_engine.c:528–537`) while `w_down` uDMA streams into `vslot[0]`, AND let all `8` threads participate in `w_inj` + `act_t32_g64` (instead of `4` threads idle after `w_inj` in `:545–560`) + generalize `q4_hvx_scale_dot_g64_k2048_4rows_v81` to `nb2k = 2, 4` (`dsp/q4_matmul.c:1797`)!
   - **Decode `hc` gain:** Eliminates `80` `q4_pool_dispatch` calls/step + `10 MiB` `R` DDR re-read + `nb2k=4` scalar-loop overhead + `hc_mix4` L1D aliasing → **`−4.5 to −7.5 ms/step` on `K=4`/`K=5` decode!**

#### Step 2C — Eliminating `32 KiB` L1D Set Aliasing in `hc_mix4` (`−0.5 to −0.8 s` prefill, `−1.0 to −1.5 ms/step` decode)
Replace flat `[K][4][2048]` (`8,192 B` stream stride, `32,768 B` token stride) in `buf_hn` with **`M=32`-blocked anti-aliased `hn_t32` layout**:
- Layout: `hn_t32[mi = t >> 5][ti = d >> 5][t_loc = t & 31][c = 0..3][32 f32]`, with `ti` stride padded by **`+128 B`** (`32 × 512 + 128 = 16,512 B` per `ti` tile; total `2 × 64 × 16,512 B = 2.016 MiB`, **`+16 KiB` scratch only!**).
- **Zero write aliasing** during Step 2B (`16,512 % 4096 = 128 B` advances `2` L1D sets per `ti`!).
- **100% sequential `vmem(r1++#1)` reads** in new `q4_hvx_hc_mix4_contig32_batch_f32_v81`: for a given `(mi, ti)` tile, all `32` tokens × `4` streams = `16 KiB` sit contiguously in memory (`1` pointer increment instead of `4` strided pointers `r1, r5, r6, r7` + `4` `add`s, `100%` L1D/L2 prefetcher efficiency, `0%` conflict misses!).

### 2.3 Projected `hc` Phase-2 Total Impact
- **Prefill (`P=512+2000`):** `6,073 ms` (DF2) / `7,641 ms` (MTP) → **`~2,000–2,500 ms` (`2.5×–3.1×` additional win over `arm25a`, saving `−3.6 to −5.1 s`!)**.
- **Decode (`K=4`/`K=5`):** **`−5.0 to −8.0 ms/step`** (`+4–7%` decode speedup alone, zero quality loss!).

---

## 3. Pillar 3 — Decode Stack A3 (`out_tokens[K]` DSP Greedy Argmax + `K=4` Alignment)

### 3.1 Exact Code Audit of the Current `logits_out` Tax (`−3.0 to −6.0 ms/step`)
On EVERY speculative verify step (`K = 4` or `5`) in `src/spec_decode.c:1801–1833`, `src/fastrpc_bridge.c:6201, 6258–6262`, `dsp/q4_engine.c:2221–2239, 3253–3286`, and `dsp/q4_dsp_main.c:1224–1231`:
1. **`dsp/q4_engine.c:2221–2238`:** Even if `logits_out == NULL`, `q4_engine_lm_head_ex` calls **`malloc(K * 248,320 * 4)` (`4.97 MiB` at `K=5`)**, writes ALL `4.97 MiB` FP32 logits to DDR, then runs `q4_extract_topk_batch` **re-reading all `4.97 MiB` from DDR**!
2. **`dsp/q4_dsp_main.c:1225`:** Runs `q4_dcache_clean(logits_out_vaddr, K * 248,320 * 4)` (`3.97–4.97 MiB` L2 clean!).
3. **`src/fastrpc_bridge.c:6259–6261`:** Calls **`dmabuf_sync_dir(eng->io_scratch_fd, false)`** (which invalidates the ENTIRE `~20+ MiB` `io_scratch` DMA-BUF on ARM64!), followed by `memcpy(out_logits, ..., 4.97 MiB)`!
4. **`src/spec_decode.c:1826`:** Host CPU scans `K × 248,320` (`1.0M–1.24M` floats!) in `q4_sample_token` just to find `argmax`!

### 3.2 Exact Zero-ABI-Break `Q4_STEP_FLAG_GREEDY_ARGMAX` Fast Path

All required flag & completion slots **ALREADY EXIST** in `include/q4_ipc.h`:
- **Command flag:** `Q4_STEP_FLAG_GREEDY_ARGMAX = (1u << 7)` (`include/q4_ipc.h:190`), paired with **`cmd.logits_out_vaddr = 0ULL`** and `Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_ALL_LOGITS`.
- **Inline Completion Payload (`q4_cpl_t.reserved[48]` at `@80..127` inside uncached `q4_ipc_ring_t`, verified `0` existing uses!):**
  - `cpl->flags |= Q4_CPL_FLAG_GREEDY_INLINE` (`1u << 0`).
  - `q4_cpl_t.@80..111` (`32 B`): `uint32_t greedy_toks[8]` (exact top-1 token ID for `r = 0 .. min(out_rows, 8) - 1`).
  - `q4_cpl_t.@112..127` (`16 B`): `uint16_t greedy_top1_f16[8]` (optional top-1 logit in IEEE FP16 for telemetry/confidence).
  - Also write `out_tokens_vaddr` if non-NULL (backward-compatible for `out_rows > 8`).
  - **Key win:** Because `q4_ipc_ring_t` is **UNCACHED RPCMEM**, host reads `cpl.greedy_toks[0..K-1]` directly from the returned `q4_cpl_t` struct with **ZERO `q4_dcache_clean(logits_out)` on DSP, ZERO `dmabuf_sync_dir(io_scratch_fd)` on host, ZERO `memcpy`, and ZERO host CPU `1.24M`-elem scan!**

#### DSP Fused Streaming HVX Argmax (`q4_lm_head_argmax_fused_worker`)
Inside `q4_engine_lm_head_ex()` (`dsp/q4_engine.c:2221`), add the fused branch when `!logits_out && argmax_out && !top16_ids_out && n_rows <= 8u && !(flags & Q4_STEP_FLAG_REF_C_KERNELS)`:
1. Reuse existing `q4_prepare_act_t32_g64()` ONCE for `x_final[n_rows, 2048]` (`W = Q4_TID_OUTPUT_LM_HEAD`, `248,320 × 2,048` `HVX_W6_G64` `TILE32`).
2. Dispatch `8` HVX workers over `7,760` `TILE32` row-tiles (`970` tiles/worker), streaming `W` via existing double-buffered `uDMA srcbypass=1` into `vtcm->moe.expert_buf[0/1]`:
   - Each worker computes `32`-row tile logits (`y_tile[n_rows][32] <= 1,024 B` in L1D!) using existing `q4_hvx_dot_t32_w6_2048_2rows_{k4,k2}_v81` + `q4_hvx_scale_dot_g64_k2048_4rows_v81`.
   - Immediately updates per-worker `float best_v[8]` and `uint32_t best_id[8]` **in L1D/HVX registers** using strict exact tie-break `(v > best_v[r])` (ignoring `isnan(v)` — `v79`-safe per `#493`!), writing **`0 B` to DDR**!
3. After pool join, Thread 0 reduces `8` worker `(best_v, best_id)` pairs (`64` comparisons total!) with strict lowest-ID tie-break (`(v > bv) || (v == bv && id < bid)`), producing **100.000% bit-exact token IDs** identical to `logits_out` + host scalar argmax!

#### Host Eligibility Guard (`src/spec_decode.c` & `src/fastrpc_bridge.c`)
Add `q4_engine_forward_verify_greedy(..., int32_t *out_argmax_toks)` (or pass `out_logits = NULL, out_argmax = greedy_toks` to `q4_engine_forward_verify()`). Enable **IFF ALL 4 hold**:
1. `greedy == true` (`temperature <= 0.0f || top_k == 1`),
2. `repeat_penalty == 1.0f && frequency_penalty == 0.0f && presence_penalty == 0.0f`,
3. No active grammar mask / forced thinking-budget `</think>` injection on this step (`!step_needs_logits`),
4. Not `--verify-golden` full-logits check (`!want_full_logits`).
Whenever any condition is false (sampling `temp > 0`, penalties, grammar, golden check), host passes `target_logits != NULL` and runs the exact existing full-logits path unchanged!

### 3.3 `K=4` (`draft_steps = 3`) Alignment vs. `K=5` (`4+1` Tail Cliff)
In `V4_fitq_10g_base.q4rm`, **`1,885.0 MiB`** of dense verify weights (`gdn_proj` `813.5` + `lm_head` `378.9` + `hc` `334.1` + `qsa_proj` `234.7` + `shared` `123.8 MiB`) dispatch `step = 4` (`k4`) HVX kernels (`dsp/q4_matmul.c:1756`, `dsp/q4_engine.c:669`):
- **`K = 4` (`draft_steps = 3`):** Exact `1× k4` pass across all `1,885 MiB` + `~26.0` unique MoE experts/L (`826 MiB`) → **`~117 ms/step`** (`arm24a` baseline; `~95–102 ms` post-Wave-8/9!).
- **`K = 5` (`draft_steps = 4`):** Executes `step = 4` **PLUS a second `step = 1` pass** across all `1,885 MiB` (re-reading VTCM tiles at `2×` lower unpack amortization) **PLUS `+191 MiB` unique MoE experts** (`31.9` uniq/L = `1,017 MiB`) → **`+14 to +16 ms/step` (`+13.5%` wall penalty)**!
- **Exact Geometric Break-Even (`E[AL(K)] = (1 - p^K) / (1 - p)`):**

| Per-Token Accept `p` | `AL(K=4)` | `AL(K=5)` | `AL(5)/AL(4)` | `AL(8)/AL(4)` | Optimal `K` (`T(5)/T(4) ≈ 1.135`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.35` (hard DF2) | `1.515` | `1.530` | `1.010` | `1.015` | **`K=4` (`+12.4%` faster than `K=5`!)** |
| `0.50` | `1.875` | `1.938` | `1.033` | `1.062` | **`K=4` (`+9.9%` faster than `K=5`!)** |
| `0.65` | `2.347` | `2.526` | `1.076` | `1.179` | **`K=4` (`+5.5%` faster than `K=5`!)** |
| `0.75` | `2.734` | `3.051` | `1.116` | `1.316` | **`K=4` (`+1.7%` faster than `K=5`!)** |
| **`0.79` (break-even)** | `2.907` | `3.297` | **`1.134`** | `1.390` | Tie (`K=4` ≈ `K=5`) |
| `0.85` (code/MTP) | `3.187` | `3.709` | `1.164` | `1.522` | **`K=5` or `K=8`** |

- **Wave-9 Host Policy (`src/spec_decode.c`):** Quantize `q4_heterospec_choose_k` and default DFlash2/MTP verify batch `K` to **`K ∈ {2, 4, 8}`** (avoiding the `K=5` `4+1` tail unless live `ema_accept >= 0.80` AND `scost.ema_ver_ms_by_k[5]` empirically proves higher `tok/s` than `K=4`).

### 3.4 Seamless Composition with `@hw-quant` `#542` Certified 2-Stage `W1_SIGN` Greedy `lm_head`
Stack A3's interface (`Q4_STEP_FLAG_GREEDY_ARGMAX` + `logits_out_vaddr == 0` → `cpl.greedy_toks[0..K-1]`) is **100% forward-compatible** with `@hw-quant`'s Rule #1 real-data ceiling (`#542`):
- **Stage 1 (Wave-9 Unconditional `GO`):** Fused exact `W6_G64` HVX streaming argmax + uncached `q4_cpl_t` inline return (`−3.0 to −4.5 ms/step`, `100.000%` bit-exact!).
- **Stage 2 (Conditional ONLY if `#542` passes `GO` bar):** Inside the EXACT same `!logits_out && argmax_out` branch of `q4_engine_lm_head_ex()`, if `@hw-quant`'s Cauchy-Schwarz residual bound certifies `>= 85%` of real greedy tokens at `K_cand <= 1024` with `100.000%` mathematical exactness, dispatch `W1_SIGN` (`60.6 MiB`) + top-`K_cand` `W6_G64` exact rerank + automatic Stage-1 full-`W6` fallback ONLY on uncertified rows (gated by additive flag `Q4_STEP_FLAG_LM_HEAD_CERT_W1 = (1u << 22)`), adding another **`−6.0 to −8.0 ms/step`** with **ZERO host ABI or verify-loop change**!

---

## 4. Clean Ownership Split & Gate Matrix for Wave-9 (`arm26a`)

| Owner | Files Owned | Exact Deliverables | Hard Offline Gates |
| :--- | :--- | :--- | :--- |
| **`@dsp-kernels`** | `dsp/` ONLY (`qsa_attn.c`, `q4_engine.c`, `q4_matmul.c`, `q4_dsp_main.c`, `q4_dsp_internal.h`, `dsp/asm/{hvx_dequant_iq,hvx_elem_v81}.S`, `dsp/tests_sim/*`) | 1. `arm26a_wave9_v81.so` + `arm26a_wave9_v79.so` (`0` IDL changes).<br>2. `1M` QSA paged ring (`"4KVP"`) + `KV_EVICT`/`KV_FETCH` mailbox + `Q4_KV_GATHER_TAG` + `EXT_VA40` indexer uDMA.<br>3. `hc` Phase-2: scaled-FP16 HMX `Q8_G64` (`w_down`/`w_up`, `super_pairs=32`), fused `hc_write+prelude`, anti-aliased `hn_t32`, 8T `pack_row`/`lo`.<br>4. Fused streaming `W6_G64` HVX `argmax` + inline `q4_cpl_t.@80..127`. | All 6 DSP gates PASS on `v81` & `v79`: `0 DT_NEEDED`, `0` inner spills/calls, `banned_ieee=0`, `--strict-qf32-phi`, `MAX_ALLOCFRAME <= 4096 B`, `PURE_HMX_AUDIT_6_OF_6=PASS`, `test_golden_host` `8T`/`1T` `fails=0` (incl. `1M` wraparound `K=1`/`K=64` + `hc` `cos >= 0.99999` + exact greedy `argmax` parity), `hexagon-sim --mv81`/`--mv79` `fails=0` + A/B cycle deltas! |
| **`@host-runtime`** | `src/` ONLY (`kv_spill.c`, `fastrpc_bridge.c`, `spec_decode.c`, `q4_runtime.h`, `test_host_unit.c`) | 1. `4 KiB`-aligned `R=4` block `O_DIRECT` spill + `q4_kv_gather_blocks_planar()` (`QD8` parallel pread).<br>2. `layout_kv_slab()` `"4KVP"` partition (`max_context > 16,384`) + `q4_kv_serve_mailbox()` inside `eng_ring_submit()` + lazy `EXT_VA40` indexer slab.<br>3. `Q4_STEP_FLAG_GREEDY_ARGMAX` inline `cpl.greedy_toks[K]` fast path (0 `dmabuf_sync_dir`, 0 `memcpy`, 0 CPU argmax) + `K ∈ {2,4,8}` verify alignment. | `libharmony_engine.so` (16 KB `Align 0x4000`, 5 public NDK `NEEDED`, `0` `libcdsprpc.so`, `0` `RUNPATH`, `SMMLA_ISOLATION=PASS`) + `q4-npu` (`4 NEEDED`) + full `test_host_unit` (`0` fails, incl. `1M` planar gather, `KV_EVICT`/`KV_FETCH` mock ring, greedy inline parity, `K=4` alignment). |

### Combined Projected Live `SM8850` Impact (`arm26a` vs `arm25a`, `2,112 MHz` stock, `V4_fitq_10g_base`)
- **Context Length:** **`16,384` → `1,048,576` (`1M` true live NPU!)** at fixed **`137.50 MiB`** Tier-1 DSP DMA-BUF, **`0 B` disk / `0 ms` overhead for `<= 14,272`**, and **`~2.8 ms` @ `32K` / `~18.5 ms` @ `128K` / `~33–38 ms` (`~10 ms/tok` @ `K=4`) @ `1M`**!
- **Prefill (`P=512+2000`):** `hc` **`6,073 / 7,641 ms → ~2.0–2.5 s`** (`−3.6 to −5.1 s`, lifting `P=512` prefill to **`~68–76 tok/s`** and `P=2000` to **`~60–65 tok/s`**!).
- **Decode Zero-Miss (`K=4`):** `hc` Phase-2 (`−5..−8 ms`) + Stack A3 greedy inline & `K=4` alignment (`−3..−6 ms`) = **`−8 to −14 ms/step` (`+9–15%` additional decode speedup on top of `arm25a`'s `+14–20%`, and `+18–26%` if `#542` certified `W1_SIGN` passes!)**.
