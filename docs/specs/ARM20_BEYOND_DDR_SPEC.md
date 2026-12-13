<!-- SPDX-License-Identifier: Apache-2.0 -->
# Wave-3 Engineering Specification: `arm20` DSP + `v43` Host (`Beyond-DDR & SM8850 Silicon`)

> **Status:** Implementation-Ready Specification (Zero-ABI-Break Additive Extension on `include/q4_ipc.h` v1.0 & `include/q4_format.h` v1.0)
> **Author:** `arch-spec` | **Date:** 2026-12-13 | **License:** Apache-2.0 (Clean-Room)
> **Target Device:** Redmagic 11 Pro (`NX809J`, SM8850 / Snapdragon 8 Elite Gen 5: Hexagon `v81` `8×128B` HVX @ `2.112 GHz` + Deep-HMX `~55 TOPS` INT8 / `27.4 TFLOPS` FP16 + `8.00 MiB` VTCM + `62.5–75.4 GB/s` uDMA; Oryon `v3` `2P+6p` ARMv8.4 `dotprod+i8mm+fp16`; `16 GB` LPDDR5X; UFS 4.1 `3.55 GB/s` QD8 `4 KiB` `O_DIRECT`)
> **Target Model:** `Qwen/Qwen4-35B-A3B` (40 trunk layers = 30 GDN + 10 QSA, 256E routed + 1 shared, Layer-1 `20.48B` Engram PLE, Dec 7 `blk.40` MTP, `RadixArk/Dflash2`, 27L `qwen4_moe_vision`)
> **Downstream Consumers:** `@dsp-kernels` (`arm20_*.so`), `@host-runtime` (`q4-npu` `v43`)

---

## 0. Codebase Grounding & Hard ABI Invariants

Verified against live workspace files (`include/q4_ipc.h`, `include/q4_format.h`, `include/q4_vision.h`, `dsp/moe_fused.c`, `dsp/qsa_attn.c`, `dsp/deltanet_hmx.c`, `dsp/vtcm_mgr.c`, `dsp/q4_dsp_main.c`, `dsp/q4_dsp_internal.h`, `src/engram_ufs.c`, `src/engram_neon.S`, `src/prefix_cache.c`, `src/fastrpc_bridge.c`):

1. **Canonical RPC Header Name:** The shared C11 host↔DSP RPC ABI header is **`include/q4_ipc.h`** (`37,260 B`; there is no `include/q4_dsp_rpc.h` in this repository). `dsp/q4_dsp.idl` remains **100% unchanged** (zero stub/skel IDL regeneration).
2. **Zero-ABI-Break Struct Guarantees:**
   - `sizeof(q4_cmd_t) == 256`, `sizeof(q4_cpl_t) == 384`, `sizeof(q4_state_desc_t) == 256`, `sizeof(q4_ipc_ring_t) == 52,096` (`<= 64 KiB`) — **MUST remain invariant** on both ARM64 LP64 and Hexagon v81 ILP32.
   - All new `q4_cmd_t` fields carve exclusively out of `q4_cmd_t.reserved[12]` (`@244..255`), where **all-zero (`0`) decodes to legacy stock behavior**, keeping `arm19b`/`v42` and `arm20`/`v43` wire-compatible.
3. **Hard Silicon & Compiler Guardrails (Non-Negotiable):**
   - **Link Hygiene:** `0 DT_NEEDED` on `libq4_dsp_skel.so` (`check_asm.py --strict-needed`); exact `4 DT_NEEDED` (`libcdsprpc.so`, `libdl.so`, `libm.so`, `libc.so`) on `q4-npu`.
   - **FastRPC Stack Guard:** Every DSP function `allocframe <= 4,096 B` for new Wave-3 code (hard repo ceiling `16,384 B`); zero `>= 512 B` local stack arrays in `dsp/`.
   - **Hexagon v81 ISA Errata:** `0` banned `.sf` arithmetic (`NG-ISA-01`, enforced over linked `.so` by `dsp/build_dsp.sh`), `0` live `.qf32` across branches/PHIs (`--strict-qf32-phi` / `llama.cpp#34016`), `0` `vror -> vadd.qf32` (`NG-ISA-11`), `0` `vmpy(v.hf, 1.0h)` on subnormal-capable FP16 (`NG-ISA-11b`), `0` scalar reads/writes to VTCM (`NG-HW-VTCM-SCALAR`), `0` inner-loop spills.
   - **Rule #1 & #2 Perf Gate:** Every performance feature below includes an explicit **real-data ceiling & full-system cost gate** before promotion.

---

## 1. Pillar 1 — Test-Time Calibrated MoE Top-`k` (`sglang#57122` / *Watch Your Norms* Eq. 4)

**Primary Sources:** Ebing & Glavaš (*Watch Your Norms*, EMNLP 2026, `arXiv:2612.13386`), `sgl-project/sglang#57122` / `#57197` (`Apache-2.0`), `docs/research/EXTRAPOLATE_DEC13_USER_LINKS.md` §2.

### 1.1 Exact Mathematical Specification

For each token $t$ in MoE layer $l$, let $z \in \mathbb{R}^{256}$ be the router logits (`w_router @ x_in`) and $p = \mathrm{softmax}(z) \in [0, 1]^{256}$ (computed with `PolyStrata#675` `NaN`/`±Inf` clamping to `-FLT_MAX`). Let:
- $k_{\text{train}} = 8$ (`rm_hdr->n_experts_used`, overridable `1..16`),
- $r \in [1, 16]$ be the requested test-time active routed expert count (`--moe-top-k`),
- $k_{\text{sel}} = \max(r, k_{\text{train}}) \in [1, 16]$,
- $(e_0, \dots, e_{k_{\text{sel}}-1})$ be the top-$k_{\text{sel}}$ indices ordered by descending $p_{e_j}$ with **lowest expert ID breaking ties** (`p > best || (p == best && e < best_id)`).

Because `Qwen4-35B-A3B` uses `norm_topk_prob = true`, Eq. 4 (`token_alpha`) simplifies algebraically with exact denominator cancellation:

$$w_i^{\text{std}} = \frac{r_{\text{scale}} \cdot p_{e_i}}{\max\!\left(\sum_{j=0}^{r-1} p_{e_j},\; \epsilon_{\text{std}}\right)}, \qquad w_i^{\text{cal}} = \frac{r_{\text{scale}} \cdot p_{e_i}}{\max\!\left(\sum_{j=0}^{k_{\text{train}}-1} p_{e_j},\; \epsilon_{\text{cal}}\right)} \qquad \forall i \in \{0, \dots, r-1\}$$

where:
- **Exact Legacy Identity (`moe_norm_cal == OFF` OR `r == k_train`):**
  - When `moe_norm_cal == Q4_MOE_CAL_OFF` (`0`): denominator sums $j \in [0, r)$ with existing floor $\epsilon_{\text{std}} = 2^{-14} = \texttt{6.103515625e-5f}$ (`dsp/moe_fused.c:786`). At `r == 8`, output is **0-ULP bit-identical** to `arm19b`.
  - When `moe_norm_cal == Q4_MOE_CAL_TOKEN_ALPHA` (`1`):
    - If `r == k_train`: use exact same path (`wsum` over $0..r-1$, floor $\epsilon_{\text{std}} = 2^{-14}$) → **guaranteed exact identity at `r = 8`**!
    - If `r != k_train`: denominator sums $j \in [0, k_{\text{train}})$ with Eq. 4 floor $\epsilon_{\text{cal}} = \texttt{1.0e-8f}$.
    - Notice: for `r = 4 < 8`, $\sum_{i=0}^{3} w_i^{\text{cal}} = \alpha_{\text{token}} < 1$ (prevents residual norm overshoot / Tool-JSON collapse); for `r = 12/16 > 8`, $\sum_{i=0}^{r-1} w_i^{\text{cal}} = \alpha_{\text{token}} > 1$ (preserves un-diluted mass of experts `9..r`).
- **Shared Expert Invariant:** `moe_eval_shared_expert()` (`y_shared`, sigmoid-gated) is **100% UNTOUCHED** (`y_out = y_shared + y_routed`, `dsp/moe_fused.c:1431`).

### 1.2 Zero-ABI-Break `include/q4_ipc.h` Wire Extension

Carve `3` bytes from `q4_cmd_t.reserved[12]` (`@244..255`, `include/q4_ipc.h:518`):

```c
/* New constants in include/q4_ipc.h (zero struct size/offset delta!) */
#define Q4_MOE_MAX_TOP_K         16u  /* Hard upper bound for --moe-top-k */
#define Q4_MOE_CAL_OFF           0u   /* Legacy top-r renorm */
#define Q4_MOE_CAL_TOKEN_ALPHA   1u   /* Watch Your Norms Eq. 4: denom = top-k_train */

/* Inside q4_cmd_t [224..255] (sizeof(q4_cmd_t) == 256 UNCHANGED): */
    uint16_t start_layer;        /* @240 */
    uint16_t end_layer;          /* @242 */
    uint8_t  moe_top_k;          /* @244: 0 => model default (8); 1..16 => active r */
    uint8_t  moe_norm_cal;       /* @245: Q4_MOE_CAL_OFF (0) | Q4_MOE_CAL_TOKEN_ALPHA (1) */
    uint8_t  moe_k_train;        /* @246: 0 => model default (8); 1..16 => k_train */
    uint8_t  reserved[9];        /* @247..255: must be zero */
```

- **Compile-time checks:** `_Static_assert(sizeof(q4_cmd_t) == 256)` and `_Static_assert(offsetof(q4_cmd_t, moe_top_k) == 244)`.
- **Validation on DSP (`dsp/q4_engine.c` → `dsp/moe_fused.c`):** Store parsed `(moe_top_k, moe_norm_cal, moe_k_train)` onto `q4_engine_ctx_t` per command (reset to `(0, 0, 0)` on legacy/zero fields). Reject `moe_top_k > Q4_MOE_MAX_TOP_K` or `moe_norm_cal > Q4_MOE_CAL_TOKEN_ALPHA` or `moe_k_train > Q4_MOE_MAX_TOP_K` with `Q4_ERR_INVALID_ARG`.

### 1.3 Required Surgical Edits in `dsp/moe_fused.c` (Exact Live Line Audit)

Auditing live `dsp/moe_fused.c` exposed **4 concrete `top_k == 8` hardcoded limits** that MUST be widened so `r ∈ [9..16]` stays crash-free and deterministic:

| Live Location (`dsp/moe_fused.c`) | Current Code | Required Wave-3 Change |
|---|---|---|
| `L715` | `const uint32_t top_k = ctx->rm_hdr ? ctx->rm_hdr->n_experts_used : Q4_TOP_K_EXPERTS;` | Resolve `k_train = cmd_k_train ? cmd_k_train : hdr_top_k`, `top_k = cmd_top_k ? cmd_top_k : hdr_top_k`, `k_sel = (cal && k_train > top_k) ? k_train : top_k`; clamp all `<= Q4_MOE_MAX_TOP_K` (`16u`). |
| `L738–739, L766–768` | `last_ids[Q4_TOP_K_EXPERTS]`, `last_w[8]`, `best_id[8]`, `best_p[8]` | Widen all 4 arrays to **`[Q4_MOE_MAX_TOP_K]`** (`16`, adds only `128 B` on stack — safe!). Run insertion-sort over `k_sel` entries; sum `wsum` over `0..k_train-1` when `cal == TOKEN_ALPHA && top_k != k_train` (floor `1e-8f`) else `0..top_k-1` (floor `6.103515625e-5f`); emit/group ONLY `k = 0..top_k-1`. |
| `L218, 407, 417, 835–839, 1387` | `uint8_t slot_mask[Q4_MAX_BATCH_K]` & `top_k <= 8u` guard for `y_slots` | Widen `slot_mask` to **`uint16_t slot_mask[Q4_MAX_BATCH_K]`** (`128 B` on stack), update `(uint16_t)(1u << sl)`, widen `top_k <= Q4_MOE_MAX_TOP_K` (`16u`) so canonical ascending-`expert_id` FP32 sum (`#133 #3`) stays active at `r = 9..16`! *(DDR heap for `y_slots`: `128 KiB` @ `K=1,r=16`; `1.0 MiB` @ `K=8,r=16`; `8.0 MiB` @ `K=64,r=16` — keeps existing `y_slots == NULL` fallback safe if PD heap tight.)* |
| `L797–800` | `canon_rank` loop over `0..top_k-1` | Automatically works for `top_k = 1..16` (`uint8_t tok_slot` holds `0..15`). Also note `Q4_DBG_ROUTER_TOPK` emits `top_k * 4 B` (`<= 64 B`). |

- **`--ref-c` Parity Contract:** Both `q4_hvx_softmax_f32_v81` (`L746`) and scalar `expf` (`L750–764`) feed the **exact same** `k_sel` top-k & Eq. 4 denominator block (`L766–816`). Acceptance gate: at `r ∈ {4, 8, 12, 16}` with `cal ∈ {off, token-alpha}`, HVX vs `--ref-c` MUST achieve `cos >= 0.99999` and `0` expert-ID mismatch on non-tied logits; at `(r=8, token-alpha)` vs `(r=8, off)`, output MUST be **bit-exact (`max_abs_diff == 0.0f`)**.

### 1.4 Prefix-Cache Namespacing & UFS-Offload Safety Guard (`src/`)

1. **Prefix Cache (`src/prefix_cache.c` + `src/fastrpc_bridge.c:2370`):**
   - **Backward-compatible `model_fp` domain separation:** In `fastrpc_bridge.c` (`~L2370`), when `moe_top_k != 8 || moe_norm_cal != Q4_MOE_CAL_OFF || moe_k_train != 8`, append a 16-byte tagged trailer `{"Q4MK", (uint32_t)r, (uint32_t)k_train, (uint32_t)cal}` into the SHA-256 input buffer `fp_in` before computing `fp_sha`. Stock `(8, 8, off)` hashes identically to existing on-disk `Q4PC` files (`0` cache invalidation!).
   - **Header metadata (`src/prefix_cache.c:57` `q4_pc_hdr_t`):** Carve `uint8_t moe_top_k` (`@248`), `uint8_t moe_k_train` (`@249`), `uint8_t moe_norm_cal` (`@250`) out of `reserved[4096 - 248]` (`0` = stock `(8, 8, off)`), and assert exact equality on `q4_prefix_cache_load()` as defense-in-depth.
2. **CLI & UFS-Offload Safety Guard (`src/cli_main.c`, `src/fastrpc_bridge.c`, `src/q4_runtime.h`):**
   - CLI flags: `--moe-top-k <1..16>` (default `0` = model `8`), `--moe-norm-cal off|token-alpha` (default `off` when `r==8`, **auto-default `token-alpha`** with informational log when user sets `--moe-top-k` != `8` without explicitly passing `--moe-norm-cal off`!), `--allow-ufs-top-k-expand` (escape hatch).
   - **Hard UFS Guard:** After `q4_ecache_attach_tier2()` / preload completes, check `bool all_ram_resident = (ecache->total_slots >= n_layers * n_experts)`. If `r > 8 && !all_ram_resident`:
     - Without `--allow-ufs-top-k-expand`: **REFUSE** startup (`Q4_ERR_INVALID_ARG`) with stderr message explaining that `r > 8` doubles cold `3.55 GB/s` UFS miss traffic on offloaded packs (`V3_iq_13g`, `V3_max_17g`) and is designed for 100%-RAM-resident `FITQ v4`.
     - With `--allow-ufs-top-k-expand`: allow with a `WARN` line.
   - **Speculative Drafter Advisory:** Log a one-line `-v` note if `r != 8` and `MTP`/`DFlash2` is enabled (drafters were trained at `k=8`; target verification stays 100% exact to the `r`-routed target, while acceptance length `AL` may shift).

---

## 2. Pillar 2 — Compressed-Block `R = 4` QSA Indexer (`ik_llama.cpp#3128`)

**Primary Sources:** `ikawrakow/ik_llama.cpp#3128` (`MIT`, `+24%` TG / `+17%` PP @ `32K` on `Qwen4-35B-A3B`), `ggml-org/llama.cpp#33007` (sorted top-k picks for greedy determinism), live `dsp/qsa_attn.c:329-439, 1019-1095`.

### 2.1 Live-Codebase Audit: What Harmony Already Has vs. Remaining Bottlenecks

Inspecting live `dsp/qsa_attn.c` reveals that Harmony **already** pools indexer keys at `R = 4` (`qsa_idx_append`, `L343-383`) and runs a fixed-`K` streaming min-heap (`k_cap <= 514` blocks, `L1043-1080`) using `q4_hvx_qsa_idx_score_4h_f32_v81`. However, **4 concrete bottlenecks** remain at `32K` (`8,192` blocks) and `128K` (`32,768` blocks):

| # | Live Bottleneck in `dsp/qsa_attn.c` | Cost at `32K` / `128K` | Wave-3 `arm20` Fix |
|---|---|---|---|
| **1** | **Unnecessary `4×` Token-Level `qsort` (`L1080–1092`):** Sorts `514` blocks desc → expands to `2,051` token IDs in `sel_buf[]` → calls **`qsort(sel_buf, 2051, 4, asc)`**! | `~22,500` comparisons/token × `10` layers × `batch_k`! | Sort **ONLY the `<= 514` selected block IDs ascending** (`qsort` on `blk_ids[514]` — `4.8×` fewer compares!) and emit `4*b + {0,1,2,3}` (or pass `blk_ids[]` directly into block-4 attention scan!). Output `sel_buf` is **already strictly ascending** (`llama.cpp#33007` greedy-exact!). |
| **2** | **Single-Threaded FP32 `ix_pooled` Scan (`L334, L1050-1058`):** `ix->ix_pooled` is `realloc()`'d (not `128 B`-aligned!) in **FP32 (`512 B/blk` = `4 MiB @ 32K`, `16 MiB @ 128K`)**, scanned on **1 thread only**! | `16 MiB × 10L = 160 MiB/tok` @ `128K` on 1 core (exceeds L2!). | Store `ix_pooled_f16` in **`128 B`-aligned `FP16` (`256 B/blk`, `2×` less DDR BW — `2 MiB @ 32K`, `8 MiB @ 128K`)** with **8-thread `q4_pool_dispatch`** (each worker keeps a `514`-entry local min-heap or writes `sc_all[b]` when `n_bid <= 32768`; main merges `8 × 514` or scans `sc_all`). |
| **3** | **Prefill `batch_k = 64` Re-Reads `ix_pooled` `64×` (`L1019`):** Outer `for (t = 0..batch_k-1)` calls the full `0..n_bid` scan separately per query token! | `64 × 4 MiB × 10L = 2.56 GiB` @ `32K` PP (`10.24 GiB` @ `128K`!). | **4-Query Lockstep HVX Indexer (`q4_hvx_qsa_idx_score_4h_q4_f16_v81`):** Loads each `256 B` FP16 block key `k_b` **once** (converted via exact `vmpy(k.hf, 1.0h)`? **NO — `NG-ISA-11b`!** Use exact **BF16 `vasl(#16)`** (`256 B/blk`, **0 FTZ, 1-cycle unpack!**)!) and scores **4 consecutive query tokens (`16` query heads)** against `k_b` in one DDR pass (`4×` less indexer DDR BW on PP!). |
| **4** | **Block-4 Contiguous KV Attention Scan (`qsa_gqa8_scan_slice`):** Fetches `sel_ids[m]` one token at a time instead of exploiting `4`-token contiguity inside each selected `R=4` block. | `4×` prefetch setup & index indirection overhead. | Iterate selected `blk_ids[0..n_sel_blk-1]` directly (`1` contiguous `4`-token `l2fetch`: `1,024 B` K + `512 B` V for `K8V4_G64` per block!). |

### 2.2 Exact Hexagon v81 HVX Memory Layout & BF16 Key Compression (`0` `NG-ISA-11b` Hazard!)

> **CRITICAL ISA CHOICE — BF16 (`256 B/blk`) vs. FP16 (`256 B/blk`):** Using **BF16** (RNE-rounded from `qsa_idx_append`'s normed+RoPE'd `float[128]`) instead of FP16 for `ix_pooled_bf16` gives the **exact same `2×` bandwidth cut (`256 B/block = 2 HVX vectors`)**, unpacks in **2 single-cycle HVX ops (`vunpacko`/`vasl` `#16` — ZERO `NG-ISA-11b` subnormal FTZ!)**, preserves full FP32 dynamic range (`1e-38..3.4e38`), and matches Qwen4's native BF16 training precision (`cos > 0.99999`, `top-512` recall `> 99.9%` — verify via Rule #1 gate!).

```text
q4_qsa_idx_state_t (additive fields in dsp/q4_dsp_internal.h, heap-allocated 128B-aligned):
  uint16_t *ix_pooled_bf16;   // [cap_blocks, 128] BF16, 128B-aligned (256 B / R=4 block)
                              //   cap_blocks = 8,192 (32K)  -> 2.00 MiB/layer (20 MiB total)
                              //   cap_blocks = 32,768 (128K)-> 8.00 MiB/layer (80 MiB total)
  float    *ix_sblk_max;      // Optional M=4 super-block (16-tok) exact upper-bound metadata:
                              //   [cap_blocks/4, 128] max-abs-per-dim? NO — see exact pruning invariant §2.3!
  uint16_t  ix_dead_bf16[128] __attribute__((aligned(128))); // 256 B (tail block key)
```

- **HVX Kernel `q4_hvx_qsa_idx_score_4h_bf16_v81(const float *q4_512, const uint16_t *k_bf16_nb, uint32_t nb, float *sc_out)`:**
  - Keeps all `4` query heads `qi[0..3][128]` (`4 × 4 = 16` HVX vectors `v16..v31`) **register-resident** across `nb` blocks (`0` reloads of `Q`!).
  - Inner `loop0` over `b = 0..nb-1`: loads `2` HVX vectors (`256 B` = `128` BF16 elems) of `k_b` via `vmem(r1++#1)` + `l2fetch(b+4)`, unpacks `4` FP32 vectors via `vshuff/vasl(#16)` (0 `NG-ISA-11b`, 0 `vgather`), computes `4` head dot products, applies ReLU `max(0, d)` via `vcmp.gt(d, 0) + vmux` (0 `vmax.sf` `NG-ISA-01`, NaN-safe -> `0.0f`!), sums `4` ReLUs -> stores `sc_out[b]`.
  - **Prefill Variant `q4_hvx_qsa_idx_score_4h_q4_bf16_v81`:** Processes `4` query tokens (`16` heads) per pass using VTCM `a->qsa.idx_scratch` (`512 KiB`, `dsp/vtcm_mgr.c:156`) to hold `q[4, 4, 128]` (`8 KiB`) and double-buffered uDMA `k_bf16` strips (`2 × 128 KiB = 256 KiB`, `512` blocks/strip) + `sc_out[4, 512]` (`8 KiB`)!

### 2.3 Pruning Safety Invariant & Expected `32K`/`128K` Gains

- **Hard Mathematical Invariants (100% Lossless Block Selection):**
  1. **Exact `R = 4` Block Space:** Every block $b \in [0, \lfloor n_{\text{kv}}/4 \rfloor)$ covers tokens $[4b, 4b+3]$ with identical score $S(b) = \sum_{h=0}^{3} \max(0, q_h \cdot k_b)$ (no `1/\sqrt{128}` scaling!).
  2. **Tail Block Pinning:** Partial current block `n_bid` (`tail = n_kv & 3`) ALWAYS receives `+1e9f` so the newest `1..3` tokens are unconditionally selected.
  3. **Exact Tie-Breaking & Deterministic Order (`llama.cpp#33007`):** Min-heap tie-break retains lower `blk` index (`qsa_bscore_worse`), selects `k_cap = min(n_blks, ((width + 3) >> 2) + 1)` (`<= 514` blocks for `width <= 2052`), then **sorts selected block IDs ascending (`blk_ids[0] < blk_ids[1] < ...`)** BEFORE expanding or scanning KV.
  4. **Coarse `M = 4` Super-Block (`16`-token) Max-Pool Pruning (Optional P2 @ `>= 128K` ONLY — STRICTLY LOSSLESS BOUND):**
     - **DO NOT** use heuristic mean/centroid pruning (drops needle-in-a-haystack recall!).
     - Only prune a `4`-block super-block $B = \{4s, 4s+1, 4s+2, 4s+3\}$ if an **exact upper bound** satisfies $U(B) < \text{heap}[0].\text{score}$, specifically storing per-super-block **componentwise positive/negative envelope** `(k_min[128], k_max[128])` in `int8` (`256 B` / 4 blocks = `64 B/blk` extra) where $U(B) = \sum_{h=0}^{3} \max\!\left(0, \sum_{d=0}^{127} \max(q_{h,d} k^{\min}_{B,d},\; q_{h,d} k^{\max}_{B,d})\right) \ge \max_{b \in B} S(b)$ **mathematically guarantees `0.0%` false negatives**!
     - **Rule #1 Gate:** At `32K`, parallel 8T BF16 `ix_pooled` scan (`2 MiB / 65 GB/s = 31 µs/layer = 0.31 ms` across 10L!) is already near-zero; only enable `M=4` envelope pruning if `128K+` profiling shows indexer > `5%` of step time AND envelope skip rate exceeds `60%` on real long-context prompts!
- **Expected `SM8850` Gains:** Eliminating single-thread FP32 scan + `2,051`-elem `qsort` + `64×` prefill re-reads cuts `qsa_idx_pcycles` by **`~6–12×` on TG** and **`~12–24×` on PP** at `32K`/`128K`, matching/approaching `ik_llama.cpp#3128`'s **`+24%` TG / `+17%` PP** at `32K` (largest delta on `>= 32K` contexts where `qsa_idx` currently dominates attention time; `--ref-c` retains exact FP32 scalar reference for A/B).

---

## 3. Pillar 3 — VTCM-Fused GDN `SSM_CONV + L2Norm` (`llama.cpp#34506`)

**Primary Sources:** `ggml-org/llama.cpp#34506` (`8612d68197`, `MIT`, in-place VTCM epilogue fusing `SSM_CONV` + Q/K `L2Norm`), `#34453` (`8b80239087`), live `dsp/deltanet_hmx.c:1310-1344, 1555-1585`, `dsp/vtcm_mgr.c:126-138`.

### 3.1 Live-Codebase Gap Analysis

In live `dsp/deltanet_hmx.c:1328-1342`, `dn_conv_worker()` executes **two separate passes** over `q[0..2047]` and `k[2048..4095]`:
1. `q4_hvx_conv1d4_silu_f32_v81()` computes 4-tap depthwise conv1d + SiLU and writes all `8,192` floats (`32 KiB/tok`) to DDR `ctx->buf_tmp_b`.
2. Lines `1337-1342` loop `for (ch = c0; ch < nend; ch += 128)` calling `q4_l2_norm_f32()` (`32` separate function calls/tok, reading `16 KiB` back and rewriting `16 KiB` again across all 30 GDN layers!).

### 3.2 Exact Register- & VTCM-Fused Kernel Design (`0` Scalar VTCM Writes, `0` Spills)

Add **`q4_hvx_conv1d4_silu_l2norm_f32_v81`** in `dsp/asm/hvx_elem_v81.S` (prototype in `dsp/q4_dsp_internal.h`):

```c
/* Fuses depthwise 4-tap causal conv1d + C4 SiLU + per-128-ch L2Norm in ONE pass!
 *   - q[0..2047] & k[2048..4095] (n_heads_128 heads of 128 floats): NEVER spills
 *     intermediate SiLU output to DDR/VTCM — holds all 4 HVX vectors (128 floats)
 *     in vector registers, computes exact sum_sq + 3-step NR rsqrt(ss + eps),
 *     scales, and writes ONCE to out[0..n_heads_128*128-1]!
 *   - Requires: all pointers 128B aligned, n_heads_128 >= 1.
 *   - 0 B stack frame, 0 spills, 0 scalar VTCM accesses, --strict-qf32-phi PASS!
 */
void q4_hvx_conv1d4_silu_l2norm_f32_v81(
    float       *out_128b,     /* r0: [n_heads_128 * 128] FP32 (DDR or VTCM) */
    const float *t0_128b,      /* r1: tap t-3 */
    const float *t1_128b,      /* r2: tap t-2 */
    const float *t2_128b,      /* r3: tap t-1 */
    const float *t3_128b,      /* r4: tap t   */
    const float *cw_128b,      /* r5: [n_heads_128 * 128, 4] FP32 weights */
    uint32_t     n_heads_128,  /* [sp+0] or pack (n_heads_128, eps_bits) via struct/arg! */
    float        eps           /* Note: Hexagon ABI passes args 0..5 in r0..r5 -> use a
                                * 64B-aligned `q4_gdn_conv_args_t *args` in r0 (1 reg!)
                                * so ZERO stack arg loads occur inside the kernel! */
);
```

> **CRITICAL ABI DETAIL (Hexagon ILP32 Calling Convention):** Hexagon passes only the first **6** scalar arguments in `r0..r5`; args 7–8 (`n_heads_128`, `eps`) would sit on stack `[r29+#0..4]`. Passing a single `const q4_gdn_conv_args_t *args` pointer in `r0` (or `out, t_ptrs[4], cw, n_heads, eps` -> 5 regs!) keeps **0 stack argument reads** and `0 B` frame! Canonical 5-register signature:
> ```c
> void q4_hvx_conv1d4_silu_l2norm_f32_v81(
>     float *out_128b,                  /* r0 */
>     const float * const taps[4],      /* r1: {t0+c0, t1+c0, t2+c0, t3+c0} */
>     const float *cw_128b,             /* r2: j->cw + c0*4 */
>     uint32_t n_heads_128,             /* r3: (c1 - c0) / 128 >= 1 */
>     float eps                         /* r4: j->eps (IEEE-754 f32 bits) */
> );
> ```
> All 5 arguments fit cleanly in `r0..r4`!

#### Exact Per-Head (`128`-Channel) Register-Resident Execution Flow
For each head `h = 0 .. n_heads_128 - 1` (single `loop0` over `n_heads_128`, zero nested spills):
1. **Sub-pass A (Pairs `0..1` = channels `0..63`):**
   - Load `8` weight vectors (`cw[0..255]`, `1,024 B`) via `vmem(r2++#1)` + 4-way `vdeal.w` transpose into `w0..w3` (exact pattern already verified in `q4_hvx_conv1d4_silu_f32_v81`), load `t0..t3` (`2` vectors each), compute `zA, zB` (64 floats), apply lockstep `Q4_HVX_SIGMOID_2V` + `* z` → hold **`v16` (`ch 0..31`)** and **`v17` (`ch 32..63`)** in HVX registers!
   - Accumulate partial `ss0.qf32 = vmpy(v16.sf, v16.sf) + vmpy(v17.sf, v17.sf)` (`v14.qf32`).
2. **Sub-pass B (Pairs `2..3` = channels `64..127`):**
   - Same 4-tap conv + lockstep C4 SiLU → hold **`v18` (`ch 64..95`)** and **`v19` (`ch 96..127`)** in HVX registers!
   - Accumulate `v14.qf32 += vmpy(v18.sf, v18.sf) + vmpy(v19.sf, v19.sf)`.
3. **In-Register L2Norm + Single Write-Back:**
   - Normalize `v0.sf = v14.qf32` → `5`-step `vror(64,32,16,8,4)` + `vadd.qf32` + `.sf` (strictly `NG-ISA-11` safe!) → `v0 = ss + eps` → `HVX_REDUCE_RSQRT_V10` (3-step NR in `.qf32`, `max_rel = 1.16e-7`, `eps = 1e-6 > 0` guaranteed!) → `inv_norm` in `v10.sf`.
   - Multiply `v16..v19` by `v10.sf`, convert `.qf32 -> .sf`, and execute **4 contiguous `vmem(r0++#1)` stores** (`512 B` total write, **0 intermediate DDR traffic**!).
4. **Channel Partitioning in `dn_conv_worker()` (`dsp/deltanet_hmx.c:1310`):**
   - `cpw` is ALREADY rounded to a multiple of `128` floats (`L1315`, `#363` fix!).
   - For `[c0, min(c1, 4096))` (`q` and `k` channels): call `q4_hvx_conv1d4_silu_l2norm_f32_v81` directly (1 call replaces conv + `16–32` `q4_l2_norm_f32` calls!).
   - For `[max(c0, 4096), c1)` (`v` channels, NO L2Norm): call existing `q4_hvx_conv1d4_silu_f32_v81`.

#### Exact VTCM Layout in Mode B (`q4_vtcm_arena_t.gdn`, `dsp/vtcm_mgr.c:128-137`) for Prefill (`batch_k >= 8`)

Mode B VTCM (`[96 .. 8,192 KiB)`) ALREADY reserves `a->gdn.act_scratch` (`1,024 KiB`) and `a->gdn.conv_hist` (`208 KiB`) non-overlapping with `s_tile` (`2,048 KiB`), `wy_scratch` (`1,024 KiB`), `wgt_buf[0..1]` (`2,048 KiB`), and `hmx_crotons` (`784 KiB`):

| VTCM Mode B Slice | Offset (inside `overlay`) | Size | Purpose (100% uDMA / 128B HVX `vmem` ONLY!) |
|---|---:|---:|---|
| `gdn.conv_hist` | `+6,912 KiB` | `208 KiB` | `chist[3, 8192]` FP32 (`96 KiB`, uDMA'd in before `conv_worker`) + `cw_vtcm` overflow guard (`112 KiB` spare). |
| `gdn.act_scratch[0 .. 128 KiB)` | `+5,120 KiB` | `128 KiB` | `cw[8192, 4]` FP32 (`128 KiB` exact!) uDMA'd once per layer before `dn_conv_worker` (`batch_k >= 8` reuses `cw` `batch_k` times from 0-cycle VTCM instead of `batch_k × 128 KiB = 8 MiB` DDR!). |
| `gdn.act_scratch[128 .. 640 KiB)` | `+5,248 KiB` | `512 KiB` | Double-buffered `qkv_in` token strip (`2 × 8` tokens × `32 KiB` = `512 KiB`) uDMA'd via `q4_dma_copy_async_1d` while `dn_conv_worker` consumes the active `8`-token strip! |
| `gdn.act_scratch[640 .. 1,024 KiB)` | `+5,760 KiB` | `384 KiB` | Reserved for `h_out` strip (`8 × 32 KiB = 256 KiB`) uDMA writeback or direct handoff into `Q_blk`/`K_blk` (`dn_head_wy_pair_chunk_f32`) + `128 KiB` headroom. |

- **Zero-Scalar-VTCM Invariant (`NG-HW-VTCM-SCALAR`):** Every read/write to `gdn.act_scratch` and `gdn.conv_hist` uses **strictly `uDMA` or `128 B` HVX `vmem()`** (note `cpw % 128 == 0` guarantees `c0` and `c1` are exact 128B HVX boundaries, so the scalar tail loop `L1331` executes `0` iterations!).
- **Correctness Gate:** `max_abs_diff <= 1e-6f` vs unfused `conv1d4_silu` + `q4_l2_norm_f32` across `batch_k ∈ {1, 8, 64}` on `hexagon-sim --mv81` + `0` spills + `--strict-qf32-phi` PASS.

---

## 4. Pillar 4 — `ENGRAM_PAGE4K_I8` (`Q4E2`) Host Reader & `src/engram_neon.S` Kernel

**Primary Sources:** `docs/research/ENGRAM_HW_QUANT_DEC13_2026.md` §§1, 4, `@hw-quant` reference ABI & packer `hw_quant/engram/engram_page4k_ref.h` + `hw_quant/engram/pack_engram_page4k_i8.py` (100K real `Qwen4-35B-A3B` BF16 rows verified: **`I8` `mean_cos = 0.99997925`, `min_cos = 0.99993202`, `rel_l2 = 0.6467%`, `SQNR = 43.785 dB`, `0` NaN/Inf, `0` subnormals**; `0%` page straddling, `1.91×` LRU density), live `include/q4_format.h:217-220, 634-662`, `src/engram_ufs.c:104-180, 290-420, 540-650`, `src/engram_neon.S:1-163`.

### 4.1 Exact `Q4E2` (`ENGRAM_PAGE4K_I8`) Binary On-Disk Layout

Additive extensions in `include/q4_format.h` — **100% wire-compatible with `hw_quant/engram/engram_page4k_ref.h`** and zero breakage to existing `40.96 GB` `Q4E1` (`"Q4EN"`) BF16 files. Note that `qtype` IDs `60..63` are already assigned to `Q4_QT_HVX_FITQ_T2..T4` in `include/q4_format.h:217-220`, so `Q4E2` uses non-colliding IDs **`70..72`**:

```c
/* Additive constants in include/q4_format.h (synced 1:1 with engram_page4k_ref.h) */
#define Q4_MAGIC_ENGRAM_P4K             0x32453451u /* "Q4E2" LE (fail-closed vs "Q4EN" Q4E1!) */
#define Q4_ENGRAM_P4K_VERSION           0x00020000u /* v2.0 (ENGRAM_Q4E2_VERSION) */
#define Q4_QT_ENGRAM_P4K_I8             70u         /* 31 rows/4K: int8[128] + fp16 scale */
#define Q4_QT_ENGRAM_P4K_Q4_LLOYD       71u         /* 62 rows/4K: u4[128] Lloyd-Max + norm-restored fp16 scale */
#define Q4_QT_ENGRAM_P4K_Q4_SYM         72u         /* 62 rows/4K: u4[128] mid-riser (2q-15) + norm-restored fp16 scale */
#define Q4_ENGRAM_Q4E2_FLAG_PAGE_CRC32  (1u << 0)   /* Last 4 B [4092..4095] of each 4K page hold IEEE CRC32([0..4091]) */
#define Q4_ENGRAM_Q4E2_FLAG_HAS_SHA256  (1u << 1)   /* payload_sha256[32] populated & verified */
#define Q4_ENGRAM_P4K_I8_ROWS           31u         /* Rows per 4096 B super-page (I8) */
#define Q4_ENGRAM_P4K_Q4_ROWS           62u         /* Rows per 4096 B super-page (Q4) */
#define Q4_ENGRAM_P4K_SCALE_FLOOR       6.103515625e-5f /* 2^-14 (exact FP16 min normal; 0 for zero row) */

/* Self-contained 4,096 B O_DIRECT super-page (exact 128B HVX & 64B ARM64 row alignment) */
typedef struct q4_engram_page4k_i8_s {
    int8_t   q[31][128];       /* [0 .. 3967]    3,968 B: slot s starts at exact s * 128 B! */
    uint16_t scale_f16[31];    /* [3968 .. 4029]    62 B: IEEE-754 FP16 scale d_s (0x0000 if zero row) */
    uint8_t  pad[62];          /* [4030 .. 4091]    62 B: MUST be zero */
    uint32_t page_crc32;       /* [4092 .. 4095]     4 B: IEEE CRC32 of [0..4091] if FLAG_PAGE_CRC32 set, else 0 */
} q4_engram_page4k_i8_t;

_Static_assert(sizeof(q4_engram_page4k_i8_t) == 4096, "q4_engram_page4k_i8_t must be 4096 bytes");
```

- **Header (`q4_engram_q4e2_header_t` in `include/q4_format.h`, wire-identical to `q4_engram_page4k_header_t` in `hw_quant/engram/engram_page4k_ref.h`, `4,096 B` at offset `0`; bytes `[0..483]` match `q4_engram_header_t` `Q4E1` 1:1):**
  - `magic = Q4_MAGIC_ENGRAM_P4K` (`0x32453451u`, `"Q4E2"`) and `version = Q4_ENGRAM_P4K_VERSION` (`0x00020000u`) — strictly distinct from `Q4E1` (`"Q4EN"`) so legacy flat-row readers **fail closed** instead of misreading super-pages,
  - `header_bytes = 4096`, `flags = Q4_ENGRAM_Q4E2_FLAG_*` (`bit 0 = PAGE_CRC32`, `bit 1 = HAS_SHA256`), `qtype = Q4_QT_ENGRAM_P4K_I8` (`70`; optional compact tier `71` / `72`), `data_offset = 4096`,
  - `n_rows_active = 160,003,086`, `n_pages = (160,003,086 + 30) / 31 = 5,161,390`, `n_rows_padded = 5,161,390 × 31 = 160,003,090`,
  - `row_dim = 128`, `row_bytes = 128` (`I8`) or `64` (`Q4`) = packed data bytes per row (scales live in the page scale region `[3968..4029]` for `I8` / `[3968..4091]` for `Q4`), `rows_per_page = 31` (`I8`) or `62` (`Q4`), `global_scale = 0.0f`,
  - **Q4E2 Extension Block (`[484..607]` inside `Q4E1`'s reserved tail, exact `engram_page4k_ref.h:146-166`):** `page_bytes@484 = 4096`, `n_pages@488`, `data_region_offset/bytes` (`0 / 3968`), `scale_region_offset/bytes` (`3968 / 62` I8 or `124` Q4), `trailer_offset/bytes` (`4030 / 66` I8 or `4092 / 4` Q4), `quant_flags` (`NORM_RESTORE | SCALE_FLOOR_N | SUBNORMAL_OK`), `scale_audit_{nan_inf,subnormal,zero,min_nz,max}`, `lut16[16]@544` (`Q4_LLOYD` codebook, zeroed for `I8`/`Q4_SYM`), `reserved[3488]@608..4095`,
  - `payload_bytes = 5,161,390 × 4,096 = 21,141,053,440 B` (`19.689 GiB` / `21.141 GB`), `total_file_bytes = 21,141,057,536 B` (**`-19.82 GB` = `-48.4%` vs `40.96 GB` BF16**!).
- **Quantization Rule & Verified Real-Data Ceiling (Offline Packer `hw_quant/engram/pack_engram_page4k_i8.py`):**
  - For each BF16 row $x \in \mathbb{R}^{128}$: `amax = max_i |x_i|`.
  - If `amax == 0.0f`: `scale_f16 = 0x0000`, `q[0..127] = 0`.
  - Else: `d_f32 = max(amax / 127.0f, 2^-14)` → `scale_f16 = f32_to_f16_rne(d_f32)` (strictly normal FP16 `>= 0x0400`, zero subnormal hazard!), `d = f16_to_f32(scale_f16)`, `q[i] = clamp(rint(x[i] / d), -127, 127)`.
  - **Dequantization formula:** `x_hat[i] = f16_to_f32(scale_f16[slot]) * (float)q[slot][i]`.
  - **Measured on `100,000` real `Qwen4-35B-A3B` BF16 Engram rows (`#373`):** `I8` (`qtype=70`): `mean_cos = 0.99997925`, `min_cos = 0.99993202`, `rel_l2 = 0.6467%`, `SQNR = 43.785 dB`, `min_nz = 0.002937` (`48×` above `2^-14`, `0` subnormals, `0` NaN/Inf). Optional `Q4_LLOYD` (`qtype=71`, `10.57 GB`): `mean_cos = 0.99559422`, `rel_l2 = 9.3873%`, `SQNR = 20.549 dB`.

### 4.2 `src/engram_ufs.c` `Q4E2` Fast Reader & `486K`-Row `64 MiB` LRU Cache Upgrade

1. **Exact Single-IOPS `O_DIRECT` Address Translation (`0%` Straddle):**
   ```c
   const uint64_t page_idx = row_id / 31ULL;                   /* ARM64 compiler emits umulh! */
   const uint32_t slot_idx = (uint32_t)(row_id - page_idx * 31ULL);
   const uint64_t page_off = ctx->hdr.data_offset + (page_idx << 12);
   /* Single exact 4,096 B O_DIRECT pread into 4KB-aligned scratch[tid] — NEVER 8 KiB! */
   ssize_t got = pread(fd, scratch, 4096u, (off_t)page_off);
   const int8_t  *q_ptr = (const int8_t *)(scratch + ((size_t)slot_idx << 7)); /* 128B aligned! */
   uint16_t       d_f16;
   memcpy(&d_f16, scratch + 3968u + ((size_t)slot_idx << 1), 2u);
   ```
2. **LRU Cache Density Upgrade (`486K` Rows in `64 MiB` = `1.91×` vs BF16, Zero `dma40` Theft):**
   - **Why live `src/engram_ufs.c:293-300` hits `~410K` instead of `486K`:** Live `eng_lru_entry_t` is `24 B` (`row_id(8)+prev(4)+next(4)+hash_next(4)+valid(1)+pad(3)`) + `2×` `uint32_t` hash buckets (`8 B/entry`) = `32 B` overhead/entry → `64 MiB / (130 + 32) = 414,252` rows (`1.63×`).
   - **Wave-3 Compact CLOCK-Second-Chance + Split-Tag Cache (`138 B/slot` total = `486,296` rows in exact `64.00 MiB`, `1.91×` BF16!):**
     - Replace doubly-linked `lru_prev`/`lru_next`/`hash_next` (`16 B`) + separate bucket table (`8 B`) with a **4-way set-associative CLOCK cache** indexed by `set = eng_hash_u64(row_id) & set_mask`:
       - Each slot holds **`130 B`** payload (`uint8_t data[130]`: `int8_t q[128]` + `uint16_t d_f16` packed tightly, or `128 B` `q` array + parallel `uint16_t d_f16[cap]` array so every cached `q` vector stays **`128 B`-aligned** for zero-unaligned NEON `ldp`!) + **`8 B`** packed tag (`uint64_t tag = (row_id & ((1ULL<<62)-1)) | (valid<<63) | (ref_bit<<62)` — note `row_id < 160,003,086 < 2^28`, leaving **34 free bits**!).
       - Exact byte math per slot: `128 B (q) + 2 B (d_f16) + 8 B (tag) = 138 B/slot`!
       - In `64 MiB` (`67,108,864 B`): `67,108,864 / 138 = 486,296` slots → round down to power-of-2 sets (`121,574`? Use `120,832` or exact `131,072` sets × `4` ways = `524,288` slots at `69.0 MiB`, OR `65,536` sets × `7`-way / `3-way`? Even cleaner: **prime/Fibonacci-hashed `486,000` slots = `121,500` × `4`-way sets via fast Lemire `fastrange64(hash, n_sets)` (`(uint64_t)((__uint128_t)h * n_sets >> 64)` — 1 `umulh` instruction, zero division!)** → **`486,000` rows in exact `63.96 MiB` (`1.91×` BF16's `254K`!)**, **0** mutex contention via `64`-stripe spin/mutex locks (`set & 63`) instead of 1 global `cache_mu`!).
     - **Step-0 Async Prefetch:** Retain `q4_engram_ctx_t`'s worker pool + keep `--engram-cache-mb 64` as opt-in/recommended default when `Q4E2` is attached (`0` `dma40` slabs touched).
     - **Unit Test Requirement:** Add round-trip test in `src/test_host_unit.c` generating a synthetic `Q4E2` (`3` pages = `93` rows, including slot `0`, slot `30`, zero row, negative extremes, subnormal floor), verifying `O_DIRECT` self-test, `486K`-layout CLOCK eviction/hit, and bit-exact NEON vs scalar dequant (`max_abs_diff == 0.0f`).

### 4.3 Exact ARMv8.4-A NEON Kernel (`src/engram_neon.S`)

Add **`q4_engram_i8_row_to_fp32_neon`** (and optional `q4_engram_i8_row_to_fp16_neon`) directly to existing `src/engram_neon.S` (strictly leaf, `0` stack spills, ARMv8.4 `+fp16` exact IEEE-754 — ZERO subnormal FTZ!):

```asm
/*
 * void q4_engram_i8_row_to_fp32_neon(const int8_t *q128 [x0],
 *                                    uint16_t scale_f16 [w1],
 *                                    float *dst_f32 [x2])
 * Exact dequant of 128 int8 lanes * IEEE FP16 scale -> 128 FP32 floats (512 B).
 * Uses hardware fcvt s0, h0 (exact subnormal support) + 32-elem/iter unrolled
 * dual-ldp sxtl -> scvtf -> fmul schedule (~18 ns/row on Oryon v3 @ 3.63 GHz).
 */
    .global q4_engram_i8_row_to_fp32_neon
    .type   q4_engram_i8_row_to_fp32_neon, %function
q4_engram_i8_row_to_fp32_neon:
    fmov    h0, w1                    /* exact 16-bit FP16 bits -> h0 */
    fcvt    s0, h0                    /* exact IEEE FP16 -> FP32 (handles subnormals!) */
    dup     v0.4s, v0.s[0]            /* broadcast scale to 4x FP32 lanes */
    mov     w3, #4                    /* 4 iters x 32 int8 = 128 elems */
.Le8_loop32:
    ldp     q1, q2, [x0], #32         /* 32 signed int8 (128B-aligned!) */
    sxtl    v4.8h,  v1.8b
    sxtl2   v5.8h,  v1.16b
    sxtl    v6.8h,  v2.8b
    sxtl2   v7.8h,  v2.16b
    /* First 16 elems -> 4 x FP32 vectors */
    sxtl    v16.4s, v4.4h
    sxtl2   v17.4s, v4.8h
    sxtl    v18.4s, v5.4h
    sxtl2   v19.4s, v5.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmul    v16.4s, v16.4s, v0.4s
    fmul    v17.4s, v17.4s, v0.4s
    fmul    v18.4s, v18.4s, v0.4s
    fmul    v19.4s, v19.4s, v0.4s
    stp     q16, q17, [x2], #32
    stp     q18, q19, [x2], #32
    /* Next 16 elems -> 4 x FP32 vectors */
    sxtl    v20.4s, v6.4h
    sxtl2   v21.4s, v6.8h
    sxtl    v22.4s, v7.4h
    sxtl2   v23.4s, v7.8h
    scvtf   v20.4s, v20.4s
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    fmul    v20.4s, v20.4s, v0.4s
    fmul    v21.4s, v21.4s, v0.4s
    fmul    v22.4s, v22.4s, v0.4s
    fmul    v23.4s, v23.4s, v0.4s
    stp     q20, q21, [x2], #32
    stp     q22, q23, [x2], #32
    subs    w3, w3, #1
    b.ne    .Le8_loop32
    ret
    .size   q4_engram_i8_row_to_fp32_neon, .-q4_engram_i8_row_to_fp32_neon
```

- **Note on `fcvtl` / `fcvtl2` FP16 Accumulation Variant:** If `src/engram_ufs.c` stores `FP16` staging rows (`q4_engram_i8_row_to_fp16_neon`: `sxtl -> scvtf v.8h -> fmul v.8h, v0.8h`, 2× fewer SIMD ops!) or performs host-side FP16→FP32 promotion/accumulation, pair `ld1 {v1.8h}, [x0], #16` with `fcvtl v2.4s, v1.4h; fcvtl2 v3.4s, v1.8h` (ARMv8.4 exact IEEE FP16→FP32 widen, zero subnormal FTZ). Note that for `Q4E2` direct-to-FP32 (`dequant_row_to_fp32`), going `int8 -> s32 -> scvtf.4s -> fmul.4s` directly avoids any intermediate FP16 rounding loss (`0-ULP` identical to `fp16_to_fp32_scalar(d) * (float)q[i]`)!

---

## 5. Pillar 5 — `B1–B4` INT8 Deep-HMX (`~55 TOPS`) Prefill & 27L ViT (`< 100–150 ms`)

**Primary Sources:** `docs/HEXAGON_V81_HMX_NOTES.md`, `docs/QWEN4_VISION_SPEC.md`, `docs/research/BEYOND_DDR_AND_SM8850_DEC12_2026.md` §2.2 (`ggml-hexagon` `hmx-w8a8-utils.h`, `hmx-mm-w8a8-kernels.h`, `#34467`), `docs/reviews/PR_REVIEW_CLUSTER_A_C.md` (PR `#10`, `#28`, `#30` postmortems), live `dsp/vtcm_mgr.c` & `dsp/q4_dsp_main.c`.

### 5.1 Root-Cause Fixes for PR `#28`, PR `#30`, and PR `#10` (Mandatory Preconditions)

Every single HMX hazard caught during Wave 1–2 PR reviews MUST be engineered out by construction in `arm20`:

| Past PR Failure | Root Cause | Hard `arm20` Invariant |
|---|---|---|
| **PR `#28` (Async HMX Queue)** | Eagerly spawned idle 9th prio-100 thread; stalled sync `q4_session_lock_hmx()` via futex-wake; ignored `HAP_compute_res_hmx_lock()` failure; missing `qurt_hvx_lock` → `0x8000040d`. | **Lazy-Started, Lock-Checked HMX Queue (`q4_hmx_queue_t`):** (1) Thread is **NOT created** until the first `Q4_STEP_FLAG_USE_HMX` with `batch_k >= 8` or `Q4_OP_VISION_VIT_ENCODE` (`0` threads, `0` overhead on `K=1` HVX decode!). (2) Sync `q4_session_lock_hmx()` checks atomic `hmx_q_inflight == 0` fast-path (0 syscalls when idle!). (3) Worker MUST check `q4_session_lock_hmx() == Q4_OK` **AND** `qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK` before touching HMX/HVX/uDMA; on failure, returns `Q4_ERR_HMX_LOCK` cleanly to fall back to HVX! (4) Spin bounded by `HMX_QUEUE_POLL_COUNT = 2000` (`pause(#32)`) on v81, then `qurt_hvx_unlock()` + `q4_session_unlock_hmx()` before sleeping on futex so all 8 HVX contexts stay free! |
| **PR `#30` (`21.5 KiB` Stack Crash)** | Local stack arrays `s_rm[1024]` (`2 KiB`), `p_rm[1024]` (`2 KiB`), `o_rm[8192]` (`16 KiB`) → `allocframe(##0x5380)` (`21,376 B`) crashed `16 KiB` FastRPC stack (`0x8000040d`) + FP16 `O` overflow at `n_kv >= 1024` + scalar `memh` VTCM writes. | **Strict `< 4 KiB` FastRPC Stack Budget:** Zero tile arrays `>= 512 B` on stack! All HMX tiles live strictly in VTCM (`q4_vtcm_arena_t`) or `ctx->worker_dq` DDR scratch. Keep FlashAttention accumulator `O` in **FP32**; zero scalar VTCM accesses (`128 B` HVX `vmem` + `uDMA` only). Audit with `check_asm.py --max-frame-bytes 4096` on all new HMX functions. |
| **PR `#10` (`epilogue_rowpair` `52.1%` Error)** | `vmpy(v4.qf32, v8.qf32)` on unnormalized Sterbenz `vsub` lost `21.5` bits of mantissa + failed `--strict-qf32-phi`. | **Exact W8A8 Hardware Bias & `.sf` Epilogue (`ggml-hexagon` `hmx-w8a8-utils.h:400-451`):** Compute column-L1 dynamic shift $p = \max(0, 17 - \mathrm{clz}(128 \cdot \text{L1}_w))$ via `Q6_Vuw_vcl0_Vuw`, pack `ib = (32768<<p) + ((1<<p)>>1) - (sum_w<<7)` into `hmx_bias_dyn` (0 overflow, 0 negative bias!), and **ALWAYS convert `.qf32 -> .sf`** before multiplying or branching (`--strict-qf32-phi` PASS, verified `max_rel < 1e-4` on `hexagon-sim --mv81`!). |

### 5.2 Exact `8 MiB` VTCM Double-Buffer Tile Maps (Mode A2 Prefill + Mode D Vision ViT)

Pinned region `[0 .. 96 KiB)` in `dsp/vtcm_mgr.c:223-247` stays **100% unchanged** (`36 KiB` IQ LUTs + `2 KiB` HMX bias + `2 KiB` Benes + `16 KiB` uDMA descs + `40 KiB` pinned scratch). Overlay `[96 .. 8,192 KiB)` = **`8,096 KiB`** adds two disjoint views:

#### Map 5.2A — Mode A2: INT8 Deep-HMX Prefill (`M = 32..64`, Dense Trunk & MoE `W8A8`)

| Region (inside `8,096 KiB` overlay) | Offset | Size | Alignment & Role |
|---|---:|---:|---|
| `wgt_raw_ping` / `wgt_raw_pong` | `+0` / `+2,176 KiB` | `4,352 KiB` | `2 × 2,176 KiB`: double-buffered `uDMA` (`desc_type=10` 40-bit VA) raw weights (whole FITQ/FNT-i8 expert or dense chunk). |
| `act_u8_crot_ping` / `pong` | `+4,352 KiB` | `1,024 KiB` | `2 × 512 KiB`: `u8` (`zp=128`) `32×64` crotons (`2 KiB`/croton; `512 KiB` holds full `M=64, K=8192` or `2×` `M=32, K=4096` double-buffered!). |
| `wgt_s8_crot_ping` / `pong` | `+5,376 KiB` | `1,024 KiB` | `2 × 512 KiB`: unpacked `s8` `32×64` crotons via **5-stage `vshuffvdd` `32×64` transpose** (`0` `vscatter`!). Chunked to **`K_chunk <= 1024`** (`<= 32 KiB`/strip) so `wgt_ctrl` NEVER exceeds SM8850's `65,535 B` 16-bit limit (`#25`)! |
| `out_crot_ping` / `pong` | `+6,400 KiB` | `512 KiB` | `2 × 256 KiB`: `32×32` `u16` converted HMX outputs (`2 KiB`/croton → `128` crotons = `64 × 2048` strip). |
| `bias_i8_banks` | `+6,912 KiB` | `64 KiB` | `256 × 256 B` dynamic shift + `-128*sum_w` bias blocks (`q4_hmx_fill_i8_bias_v81`). |
| `epilogue_f32` | `+6,976 KiB` | `512 KiB` | In-VTCM dequantized FP32 output strip / fused SwiGLU buffer (`MUL_MAT_NX_GLU` eliminates DDR bounce!). |
| `worker_scratch` (`8 × 76 KiB`) | `+7,488 KiB` | `608 KiB` | Per-worker HVX unpack/quant scratch (`128 B`-aligned, `0` stack arrays!). |
| **Total Overlay + Pinned** | — | **`8,096 + 96 = 8,192 KiB`** | **Exact `8.00 MiB` fit (`< 8 MiB` fallback disables HMX cleanly -> HVX)!** |

- **Dispatch Threshold:** Route to INT8 Deep-HMX ONLY when **`batch_k >= 16`** (dense trunk & shared/grouped MoE experts with `n_toks >= 16`); keep `K=1..8` decode/verify on pure-HVX (`arm18/arm19` FITQ/FNT-i8) because `K <= 8` is 100% DDR-BW bound and wastes `75%` of HMX's `32`-row tile!

#### Map 5.2B — Mode D: 27-Layer `Q8_0` Vision ViT on INT8 Deep-HMX (`< 100–150 ms`, `0 MB` Text-Only RAM)

- **Additive IPC Extension (`include/q4_ipc.h`, zero struct-size change):**
  - `Q4_RGN_VISION_WEIGHTS = 15` (in `q4_region_kind_t`): host lazily maps `.q4v` (`Q8_0` `458.1 MiB` or `Q8_ROW` `435.5 MiB`) into a temporary DMA-BUF ONLY on multimodal turns, runs ViT, and **immediately unmaps/closes it before LLM prefill** → **`0 MB` RAM on text-only turns**!
  - `Q4_OP_VISION_VIT_ENCODE = 24` (in `q4_op_t`): `cmd.arg[0] = n_patches (N)`, `cmd.arg[1] = pw`, `cmd.arg[2] = ph`, `cmd.arg[3] = flags`, `cmd.embd_in_vaddr` = normalized `[N, 768]` still patches (or RGB image buffer), `cmd.hidden_out_vaddr` = `[M, 2048]` FP32 output embeddings, `cmd.aux_vaddr` = `q4_vis_header_t` + `q4_vis_tensor_desc_t[333]` in `Q4_RGN_VISION_WEIGHTS`.

| ViT VTCM Mode D Slice (`8,096 KiB` overlay) | Offset | Size | Exact Role & `K = 4304` Handling |
|---|---:|---:|---|
| `vis_wgt_raw[0..1]` | `+0` | `3,072 KiB` | `2 × 1,536 KiB` double-buffered `uDMA` raw `Q8_0` strips (`N_tile = 256` out-rows × `K <= 4608` -> max `1.22 MiB`/strip; overlaps next strip DMA with HMX GEMM!). |
| `vis_wgt_s8_crot[0..1]` | `+3,072 KiB` | `1,024 KiB` | `2 × 512 KiB` unpacked `s8` `32×64` crotons (`K_chunk <= 1024`, `wgt_ctrl <= 65535 B`). **For `mlp.linear_fc2.weight [1152, 4304]` (`4304 = 67×64 + 16`):** zero-pad final `48` weight lanes (`4304..4351 = 0`) and set final `48` activation `u8` lanes to `128` (`zp = 128` → signed `0`!) — **zero scalar tail loop, exact math!** |
| `vis_act_u8_crot` | `+4,096 KiB` | `1,152 KiB` | Up to `M_tile = 256` tokens × `K = 4608` (`1,152 KiB` exact! Covers `224×224` `N=196` in 1 single tile and `512×512` `N=1024` in 4 tiles!). |
| `vis_out_f32` | `+5,248 KiB` | `1,152 KiB` | `M_tile = 256` × `N_tile = 1152` FP32 output accumulator (`1,152 KiB`), or `out_crot` (`512 KiB`) + `bias_i8` (`64 KiB`) + `LN/GELU` strip (`576 KiB`). |
| `vis_attn_tile` | `+6,400 KiB` | `1,088 KiB` | Global bidirectional ViT FlashAttention (`H=16, HD=72 -> pad 72->128` or `HD=72` HVX): FP32 `O` accumulator + `Q_tile[32, 72]` + double-buffered `K/V[64, 72]` (`0` stack arrays!). |
| `vis_misc` (pos/rope/norm/worker) | `+7,488 KiB` | `608 KiB` | Precomputed 2D RoPE `cos/sin`, `LayerNorm` `w/b` (`1152` FP32), `8 × 64 KiB` worker scratch. |
| **Total Overlay + Pinned** | — | **`8,096 + 96 = 8,192 KiB`** | **Exact `8.00 MiB` fit!** |

- **Exact ViT Architecture Invariants (per `docs/QWEN4_VISION_SPEC.md`):** `merger.norm` `[1152]` **PRE-MERGE** before `[N, 1152] -> [M, 4608]`; `attn.qkv` contiguous `[Q|K|V]`; `48×48` bilinear `pos_embed` `align_corners = true`; 2D NeoX RoPE `theta = 10000`, `HD = 72`; **check `nefon` Dec 11 audit (`QWEN4_EDGE_DELTA_DEC12_2026.md` §2)** verifying `merger` activation (`erf` GELU vs `gelu_pytorch_tanh`) against the PyTorch HF `224×224` golden oracle!

### 5.3 Real-Data Ceiling & Full-System Accounting Gates (Rule #1 & #2)

| Workload | Exact MACs / Bytes | Theoretical SM8850 Ceiling | Promotion Gate (Must Pass on Idle Live SM8850!) |
|---|---|---|---|
| **27L ViT `224×224` (`N=196, M=49`)** | `82.06 GMAC` (`164.1 GOPS`), `458 MiB` `Q8_0` | `8.5 ms` HMX (@ `35%` of `55 TOPS`) + `7.0 ms` uDMA + `~30–55 ms` HVX attn/LN/pack + `~10 ms` map/prep = **`45–80 ms`** | **Wall-clock `< 100 ms`** (including `.q4v` map + encode + unmap, `>= 8×` faster than Oryon `6T i8mm`), `cos >= 0.9990` vs PyTorch BF16 oracle on `224×224` + non-square `384×256` (`M=96`), `0 MB` residual RAM after encode! |
| **27L ViT `384×384` (`N=576, M=144`)** | `241.2 GMAC` (`482.3 GOPS`), `458 MiB` `Q8_0` | `25.1 ms` HMX + `7.0 ms` uDMA + `~65–110 ms` HVX attn/LN/pack = **`97–145 ms`** | **Wall-clock `< 150 ms`**, `0` thermal/watchdog faults, `3/3` real-photo VQA PASS. |
| **LLM Prefill `pp512` (`batch_k = 64`)** | Dense + MoE grouped `n_toks >= 16` | `2.0–3.2×` compute speedup on `M >= 16` GEMMs vs HVX (bounded by `65 GB/s` uDMA weight streaming) | **Net `pp512` wall-clock gain `>= +20%`** vs `arm19b` pure-HVX on idle SM8850 (freq/temp normalized), `cos >= 0.9995` vs `--ref-c`, `0` stack > `4 KiB`, `0` HVX/HMX lock faults, `0` regression on `K=1` decode (`0` lazy queue spawn!). |

---

## 6. Clean Implementation Handoff & Sequencing (`arm20` + `v43`)

| Step | Owner | Deliverable | Hard Verification Gate |
|---:|---|---|---|
| **1** | `@arch-spec` | Additive zero-ABI-break edits to `include/q4_ipc.h` (`moe_top_k/cal/k_train @244..246`, `Q4_RGN_VISION_WEIGHTS=15`, `Q4_OP_VISION_VIT_ENCODE=24`) & `include/q4_format.h` (`Q4E2 v2.0`, `qtype=70..72`, `q4_engram_q4e2_header_t`, `q4_engram_page4k_i8_t`, `q4_engram_page4k_q4_t` bit-identical to `hw_quant/engram/engram_page4k_ref.h`) | Dual-compiler `-std=c11 -Wall -Wextra -Werror -pedantic` (`ARM64 LP64` + `Hexagon v81 ILP32`), `0` struct size delta. |
| **2** | `@dsp-kernels` | **`arm20a` (Zero-Risk HVX Wins):** Pillar 1 (`dsp/moe_fused.c` Eq. 4 + `uint16_t slot_mask`), Pillar 2 (`dsp/qsa_attn.c` BF16 `ix_pooled`, 8T parallel + 512-blk sort + `q4` prefill), Pillar 3 (`q4_hvx_conv1d4_silu_l2norm_f32_v81` + Mode B VTCM). | `hexagon-sim --mv81` (`fails=0`), `test_golden_host`, `check_asm.py --strict-needed --strict-qf32-phi --max-frame-bytes 16384`, `banned_ieee=0`. |
| **3** | `@host-runtime` | **`v43` Host:** `--moe-top-k` / `--moe-norm-cal` + UFS guard + prefix-cache `(r, k_train, cal)` namespacing; `Q4E2` `ENGRAM_PAGE4K_I8` reader (using `hw_quant/engram/engram_page4k_ref.h` + `pack_engram_page4k_i8.py`) + `486K` CLOCK LRU (`64 MiB`) + `src/engram_neon.S` `q4_engram_i8_row_to_fp32_neon`. | `0` warnings (`cpu`/`host-ref`/`android`), `4 DT_NEEDED`, new `test_host_unit` cases for Eq. 4, UFS guard, prefix-cache key, `Q4E2` `O_DIRECT` + CLOCK LRU + NEON parity. |
| **4** | `@dsp-kernels` + `@host-runtime` | **`arm20b` (B1–B4 INT8 Deep-HMX):** Lazy lock-checked `q4_hmx_queue_t`, Mode A2 W8A8 prefill (`batch_k >= 16`), Mode D 27L ViT (`Q4_OP_VISION_VIT_ENCODE`, `K=4304` zero-padded croton). | `check_asm.py --max-frame-bytes 4096` (new HMX fns), `0` scalar VTCM, `224×224` & `384×256` `cos >= 0.9990`, idle SM8850 A-B-B-A silicon gate (`< 100–150 ms` ViT, `>= +20%` `pp512`). |
