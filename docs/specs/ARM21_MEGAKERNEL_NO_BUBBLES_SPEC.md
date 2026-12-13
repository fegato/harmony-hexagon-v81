<!-- SPDX-License-Identifier: Apache-2.0 -->
# Wave-4 Engineering Specification: `arm21` Sub-Megakernels ("No Bubbles") & True UMA Pipeline Fusion (`v45`)

> **Status:** Implementation-Ready Specification (**Zero ABI Break** to `include/q4_ipc.h`, `include/q4_format.h`, `include/q4_vision.h`, and `dsp/q4_dsp.idl`)
> **Author:** `arch-spec` | **Date:** 2026-12-13 | **License:** Apache-2.0 (Clean-Room)
> **Target Device:** Redmagic 11 Pro (`NX809J`, `SM8850` / Snapdragon 8 Elite Gen 5: Hexagon `v81` `8×128B` HVX @ `2.112 GHz` + Deep-HMX `~55 TOPS` INT8 / `27.41 TFLOPS` FP16 @ `1.785 GHz` + `8.00 MiB` VTCM + `75.36 GB/s` 32b / `62.46 GB/s` 40b `uDMA`; Oryon `v3` `2P@4.61 + 6p@3.63 GHz`; Adreno `840v2` `12 CUs`, `18 MB HPM`; `16 GB` LPDDR5X `85.33 GB/s` peak; UFS 4.1 `3.55 GB/s` QD8–16 `4 KiB` `O_DIRECT`)
> **Target Workload:** `Qwen/Qwen4-35B-A3B` (`100%` RAM-resident **`V4_fitq_ram10g.q4rm`** `9.17 GiB` [`0%` UFS expert misses] + `Q4E2` `21.14 GB` `ENGRAM_PAGE4K_I8` on UFS + `RadixArk/DFlash2` + `27L` `Q8_0` Vision ViT `458 MiB`)
> **Primary Research Inputs:** `docs/research/MEGAKERNEL_FUSION_HEXAGON_V81.md` (`#395`), `docs/research/UMA_HYPER_OFFLOAD_COEXEC_2026.md` (`#396`), `docs/research/SNAPDRAGON_LLM_COEXEC_2026.md` (`#394`)
> **Downstream Consumers:** `@dsp-kernels` (`arm21a` / `arm21b`), `@host-runtime` (`q4-npu-v45`), `@verifier` (`GATE-UMA-0..2` + live ABBA silicon gates)

---

## 0. Codebase Grounding, Zero-ABI-Break Guarantee & Shared Barrier Primitive

### 0.1 Baseline & Hard Invariants (Verified Against Live `arm20a`/`arm20b` + `q4-npu-v43`/`v44b`)

Once `V4_fitq_ram10g.q4rm` eliminates UFS expert misses (`~28.9–33.7 ms` LPDDR5X roofline @ `K=1` decode; `~50.6 ms` @ `K=8` `DFlash2` verify at `68 GB/s` nominal), internal DSP barriers (`1,600` `q4_pool_dispatch`/tok @ `K=1`; **`~4,861` @ `K=8` verify**), single-threaded Worker-0 epilogue gaps, and exposed `uDMA` stalls account for **`25–45%` of total step latency**. Following 2026 empirical megakernel research (`arXiv:2610.35336` *One Megakernel is Not Enough* & `arXiv:2611.00495` *Why Residency Can Mislead*), Wave 4 replaces discrete dispatches with **4 specialized persistent sub-megakernels** matched to Harmony's existing `Mode A / B / C / A2 / D` VTCM views — **never** a single monolithic 40-layer bytecode VM.

1. **Zero ABI Break (`0` edits to `include/` or `dsp/q4_dsp.idl`):**
   - `include/q4_ipc.h`, `include/q4_format.h`, `include/q4_vision.h`, and `dsp/q4_dsp.idl` remain **100% untouched** (`sizeof(q4_cmd_t) == 256`, `sizeof(q4_cpl_t) == 384`, `sizeof(q4_ipc_ring_t) == 52,096`).
   - All DSP sub-megakernels live strictly inside `dsp/`; all host pipelining and UMA probes live strictly inside `src/` and `probe/`.
2. **Hard SM8850 Silicon & Compiler Guardrails (Non-Negotiable):**
   - **Link & Stack Hygiene:** `0 DT_NEEDED` on `libq4_dsp_skel.so` (`check_asm.py --strict-needed`); exact `4 DT_NEEDED` (`libcdsprpc.so`, `libdl.so`, `libm.so`, `libc.so`) on `q4-npu`; every new Wave-4 DSP function **`allocframe <= 4,096 B`** (zero `>= 512 B` local stack arrays).
   - **Hexagon v81 ISA Errata:** `0` banned `.sf` arithmetic (`NG-ISA-01`), `0` live `.qf32` across branches/PHIs (`--strict-qf32-phi`), `0` `vror -> vadd.qf32` (`NG-ISA-11`), `0` `vmpy(v.hf, 1.0h)` on subnormal-capable FP16 (`NG-ISA-11b`), `0` scalar reads/writes to VTCM (`NG-HW-VTCM-SCALAR`), `0` uDMA descriptors in VTCM (`NG-HW-04`), `0` inner-loop spills, `0` 9th-thread `qurt_hvx_lock` (`#388`).
   - **Bit-Exact Determinism & Rollback:** `--ref-c` scalar reference stays 100% isolated (`use_ref=1`); canonical ascending-`expert_id` FP32 `y_slots` reduction (`#133 #3`) stays intact across `top_k = 1..16`; `rollback_max_abs_diff == 0.0` on non-mutating speculative verify (`nomut=1`).
   - **Single-Owner uDMA Invariant:** Strictly **Worker 0** executes `q4_dma_copy_async_1d*` / `q4_dma_wait_all` (`Q6_R_dmstart`/`dmwait`) inside any persistent sub-megakernel — zero concurrent multi-thread uDMA submission races!

### 0.2 Shared Intra-Sub-Megakernel L2 Sense-Reversing Barrier (`q4_submk_barrier_t`)

In live `dsp/q4_dsp_main.c:459-576`, every `q4_pool_dispatch()` pays `atomic_store(job_done=0)` + `atomic_fetch_add(job_epoch, seq_cst)` + `atomic_load(n_sleepers, seq_cst)` + worker dispatch indirection (`~1.5–3.0 µs` including 8T straggler tail). Inside a persistent sub-megakernel, workers are already awake and holding their HVX contexts — generalizing the battle-tested barrier already used in `dsp/q4_matmul.c:3108-3123` (`q4_pipe_barrier`) and `dsp/deltanet_hmx.c:871-901` cuts intra-op sync to **`~0.15–0.35 µs` (`~350–750 pcycles`)**:

```c
/* Shared internal helper in dsp/q4_dsp_internal.h (DDR/L2-cached ONLY — NEVER in VTCM!) */
typedef struct q4_submk_barrier_s {
    uint32_t done_cnt __attribute__((aligned(64)));  /* Cacheline 0: workers 1..nw-1 fetch_add */
    uint32_t go_seq   __attribute__((aligned(64)));  /* Cacheline 1: worker 0 release-store    */
    int32_t  err_code __attribute__((aligned(64)));  /* Cacheline 2: sticky first error (0=OK) */
} q4_submk_barrier_t;

/* Bounded spin-wait barrier: returns Q4_OK or sticky err_code (0 syscalls, L2 coherent).
 * Guarded by max_spins (~50M pause(#4) ≈ ~400 ms safety ceiling) so NG-SYS-04 never triggers. */
static inline int q4_submk_barrier(q4_submk_barrier_t *b, uint32_t wid,
                                   uint32_t n_other, uint32_t *seq_io) {
    if (n_other == 0u) return __atomic_load_n(&b->err_code, __ATOMIC_ACQUIRE);
    const uint32_t s = ++(*seq_io);
    if (wid == 0u) {
        const uint32_t need = s * n_other;
        while (__atomic_load_n(&b->done_cnt, __ATOMIC_ACQUIRE) < need) {
            __asm__ volatile("pause(#4)" ::: "memory");
        }
        __atomic_store_n(&b->go_seq, s, __ATOMIC_RELEASE);
    } else {
        (void)__atomic_fetch_add(&b->done_cnt, 1u, __ATOMIC_RELEASE);
        while (__atomic_load_n(&b->go_seq, __ATOMIC_ACQUIRE) < s) {
            __asm__ volatile("pause(#4)" ::: "memory");
        }
    }
    return __atomic_load_n(&b->err_code, __ATOMIC_ACQUIRE);
}
```

- **Strict Placement Rule:** `q4_submk_barrier_t` MUST reside in L2-cached DDR (`ctx->submk_bar` or caller stack frame — `192 B` exact), **NEVER in VTCM** (`NG-HW-VTCM-SCALAR` + atomic LL/SC restriction).

---

## 1. `P0` — Persistent Layer-MoE `FITQ` Sub-Megakernel (`moe_fitq_layer_pipe_worker`)

**Primary Sources:** `docs/research/MEGAKERNEL_FUSION_HEXAGON_V81.md` §§3.2, 4 (`Rank #1`), `MonoMoE` (`arXiv:2609.04244`), `MixFold` (`arXiv:2611.26976`), `TensorFold` (`*_m2.comp` `Apache-2.0`), live `dsp/moe_fused.c:254-431, 752, 835, 895-925, 1038-1098`, `dsp/q4_fitq_ops.c:523-768`, `dsp/asm/hvx_fitq_v81.S:1-80`.

### 1.1 Exact Bottlenecks Eliminated (Live Codebase Audit)

| Live Bottleneck (`dsp/moe_fused.c` & `dsp/q4_fitq_ops.c`) | Measured Cost (`V4_fitq_ram10g`) | Wave-4 Fix in `moe_fitq_layer_pipe_worker` |
|---|---|---|
| `q4_fitq_gate_up_forward_f32` (`L746`) + `q4_fitq_mat_forward_f32` (`L644`) enter/exit `q4_pool_dispatch` **twice per expert** | **`640`** barriers @ `K=1` (`40%`), **`~3,840`** @ `K=8` (**`79.0%`** of all verify barriers!) | Collapse ALL hit `FITQ` experts of layer `L` into **ONE** `q4_pool_dispatch(sess, moe_fitq_layer_pipe_worker, &pipe)` → **`40` barriers/step (`−600` @ `K=1`, `−3,800` @ `K=8`)**! |
| Worker 0 serially executes `6× fitq_acc_add_512` + `2× epilogue` + `dn_base` copy + `swiglu_fwht512` + `4× fitq_acc_add_512` + `4× epilogue` + `rot_out` + `axpy`/`scale_copy` while 7 workers sleep | `~6–10 µs` × `320` (`K=1`) / `~1,920` (`K=8`) = `2–19 ms` pure idle ALU! | **Parallel in-worker reduce, epilogue, `down` metadata copy, SwiGLU+FWHT512+quant, 4-band `down` epilogue+`rot_out-128`+direct `y_slots`/`y_routed` store!** |
| `moe_fused.c:337` guards fused `q4_hvx_swiglu_fwht512_quant_i8_sum_v81` with **`nt <= 4u`** | Hot experts (`nt > 4` during `K=8` verify / prefill) fall back to 2-pass unfused `silu_mul` + re-rotation! | Outer token strip loop `for (t0 = 0; t0 < nt; t0 += step)` (`step ∈ {4,2,1}`) runs the exact fused path for **ALL `nt = 1..64`**! |
| `moe_fused.c:344,353` copies `dn_base` `hdr` & `insign0`, then `q4_fitq_mat_forward_f32` (`L538,561`) copies them **a second time** | Redundant `128 B` HVX VTCM reads + `fitq_read_validate_hdr` per expert | Single-pass metadata copy into double-buffered DDR `ws_meta[2]` (`0` redundant reads!). |
| `moe_fused.c:899,903,1089,1091` executes **`4× q4_dcache_flush_inv(sl)`** per expert even when `Q4_SLOT_PINNED` & `n_misses == 0` | `1,280` flushes (`K=1`) / `~7,680` (`K=8`) on immutable pinned slots! | **Pinned-slot fast-path (§1.4):** Skip `ref_count` & `flush_inv(sl)` completely when `st == Q4_SLOT_PINNED` (`0` eviction possible!); flush `chdr->total_hits` once per layer. |
| `moe_fused.c:752` & `L835` call `malloc`/`free` for `groups[256]` & `y_slots` every layer | `80×/step` heap allocator overhead | Pre-allocate `ctx->moe_groups` (`256 × sizeof(moe_group_t)`) and `ctx->moe_y_slots` (`128B`-aligned) once in `q4_engine_init`! |

### 1.2 Exact Data Structures & Memory Placement (`0` Scalar VTCM Accesses!)

```c
/* Double-buffered per-expert FTQ1 metadata in L1D/L2-cached DDR (NEVER VTCM!) */
typedef struct __attribute__((aligned(128))) moe_fitq_meta_s {
    q4_fitq_mat_hdr_t hg;                   /* 128 B */
    q4_fitq_mat_hdr_t hu;                   /* 128 B */
    q4_fitq_mat_hdr_t hd;                   /* 128 B */
    uint16_t          gsrow[512];           /* 1,024 B */
    uint16_t          usrow[512];           /* 1,024 B */
    uint16_t          dsrow[2048];          /* 4,096 B */
    uint8_t           gos[64];              /* 64 B (gate out_signs) */
    uint8_t           uos[64];              /* 64 B (up out_signs) */
    uint8_t           d_insign[64];         /* 64 B (down in_signs) */
    uint8_t           d_outsign[256];       /* 256 B (down out_signs) */
    uint8_t           has_gos, has_uos, has_d_in, has_d_out;
    uint8_t           pad[60];
} moe_fitq_meta_t; /* ~6.9 KiB x 2 = ~13.9 KiB total, 128B aligned in ctx->fitq_pipe_ws */

typedef struct moe_fitq_layer_pipe_s {
    q4_engine_ctx_t        *ctx;
    q4_dma_ctx_t           *dma;
    uint8_t                *vslot[2];       /* vtcm->moe.expert_buf[0..1] (2 x 2,176 KiB) */
    uint32_t                vslot_bytes;
    const q4_expert_desc_t *layer_ed;
    const moe_group_t      *groups;
    const uint16_t         *hit_list;       /* Subset of hit_list with layout == HVX_FITQ32 */
    uint32_t                n_hits;
    const float            *x_in;           /* [batch_k, 2048] FP32 (DDR) */
    uint32_t                batch_k;
    uint32_t                top_k;          /* 1..16 (Pillar 1 safe!) */
    /* Layer-shared pre-quantized gate/up activations (computed once for all experts sharing in_signs) */
    const int8_t           *gu_xq_all;      /* [batch_k, 2048] int8 (DDR, 128B aligned) */
    const float            *gu_sc_all;      /* [batch_k] FP32 */
    const int32_t          *gu_sum_all;     /* [batch_k] int32 */
    int                     gu_shared_ok;   /* 1 if all FITQ experts share gate/up in_signs */
    /* DDR 128B-aligned workspaces (0 scalar VTCM reads/writes!) */
    q4_fitq_scratch_t      *fq_ws;          /* acc_pool[8 * 4 * 512], xq[4 * 2048], xrot[2048] */
    moe_fitq_meta_t        *meta;           /* meta[2] double-buffered DDR metadata */
    float                  *g_buf;          /* ctx->buf_moe_g [4, 512] FP32 (DDR) */
    float                  *u_buf;          /* ctx->buf_moe_u [4, 512] FP32 (DDR) */
    float                  *y_routed;       /* [batch_k, 2048] FP32 (DDR) */
    float                  *y_slots;        /* [batch_k, top_k, 2048] FP32 or NULL (DDR) */
    uint16_t               *slot_mask;      /* [batch_k] uint16_t (Pillar 1 top_k <= 16!) */
    /* Per-strip transient quant outputs (DDR, written by Stage 2, read by Stage 3) */
    int8_t                 *gu_xq_strip;    /* [4, 2048] int8 (gathered for current grp strip) */
    float                   gu_sc_strip[4];
    int32_t                 gu_sum_strip[4];
    float                   dn_sc_strip[4];
    int32_t                 dn_sum_strip[4];
    /* Telemetry */
    uint64_t                dma_wait_cyc;
    uint64_t                ddr_bytes;
    int                     cur_in_vtcm[2]; /* Written by Worker 0 before barrier */
    q4_submk_barrier_t      bar;
} moe_fitq_layer_pipe_t;
```

- **VTCM Footprint:** **`0` extra VTCM bytes!** Uses existing Mode A `vtcm->moe.expert_buf[0/1]` (`2 × 2,176 KiB`, `dsp/vtcm_mgr.c:95-99`). Every single read from `vslot[0/1]` uses strictly `128 B` HVX `vmem()` (`hvx_fitq_v81.S` + `q4_fitq_copy_128b`).
- **Pre-Condition Eligibility Guard:** Enter `moe_fitq_layer_pipe_worker` iff `!use_ref && can_udma && nw == 8u && inter == 512u && dim == 2048u` and `hit_list` contains `FITQ` experts (`ed->layout_mode == Q4_LAYOUT_HVX_FITQ32`, `ed->total_bytes <= vslot_bytes`). Any non-FITQ / `--ref-c` / `<8`-worker / oversized expert falls back seamlessly to the existing `moe_eval_expert` path.

### 1.3 Exact 4-Stage Zero-Bubble Schedule Inside `moe_fitq_layer_pipe_worker`

Before dispatching `moe_fitq_layer_pipe_worker`, main thread primes `hit_list[0]` into `vslot[0]` via `q4_dma_copy_async_1d_va64(dma, 0, vslot[0], g0->ddr_va, ed0->total_bytes, 1)` (or reuses an already pre-kicked `vslot[0]` from `shared_expert` per §4.5!). Inside the single `q4_pool_dispatch` across `nw = 8` workers:

```text
Prologue (hi = 0, before main loop):
  Worker 0: q4_dma_wait_all(dma) for hi=0 in vslot[0];
            if (n_hits > 1) kick uDMA hi=1 -> vslot[1];
            copy hi=0 meta[0] (hg, hu, gsrow, usrow, gos, uos) via q4_fitq_copy_128b (128B HVX!);
            if (gu_shared_ok) pre-quantize x_in[0..batch_k-1] ONCE across Workers 0..7? -> Yes,
            run parallel x_in[t] FWHT-512+quant across wid = t % nw BEFORE hi=0 Stage 1!
  [BARRIER 0: q4_submk_barrier]

For hi = 0 .. n_hits - 1:
  cur = hi & 1, nxt = cur ^ 1, ebase = vslot[cur], m = &meta[cur], grp = &groups[hit_list[hi]]
  For t0 = 0; t0 < grp->n_toks; t0 += step   (step = (rem>=4)?4 : (rem>=2)?2 : 1):
    /* If t0 == 0 & gu_shared_ok: Workers 0..step-1 gather gu_xq_all[tok_idx[t0+s]] -> gu_xq_strip[s] (2 KiB HVX copy)
     * Else if !gu_shared_ok: Workers 0..step-1 run q4_hvx_fwht512_quant_i8_sum_v81(x_in[tok], in_signs) in parallel! */

    STAGE 1 — Gate + Up GEMV (all 8 HVX workers, 0 scalar VTCM):
      wid 0..3: gate band 0, kt-split = wid     (32 k-tiles each -> acc_pool[wid * step * 512])
      wid 4..7: up   band 0, kt-split = wid - 4 (32 k-tiles each -> acc_pool[wid * step * 512])
      [BARRIER A: q4_submk_barrier]

    STAGE 2A — Parallel Gate/Up Reduce + Epilogue + Down Meta Copy (0 idle workers!):
      if (step == 1):
        wid == 0: reduce acc[0..3] -> g_buf[0] + q4_hvx_fitq_epilogue_512_v81 + optional rot_out
        wid == 1: reduce acc[4..7] -> u_buf[0] + q4_hvx_fitq_epilogue_512_v81 + optional rot_out
        wid == 2 (only when t0 == 0): q4_fitq_copy_128b(down hd, dsrow[2048], d_insign, d_outsign)
      else (step == 2 or 4):
        wid in [0..step-1]:     reduce gate[s=wid]   + epilogue + optional rot_out -> g_buf[s]
        wid in [4..4+step-1]:   reduce up[s=wid-4]   + epilogue + optional rot_out -> u_buf[s]
        wid == 3 (if step==2 && t0==0) or wid == 0 (after s=0 if step==4 && t0==0): copy down meta
      [BARRIER B: q4_submk_barrier]

    STAGE 2B — Parallel Fused SwiGLU + FWHT-512 + INT8 Quant (ALL nt=1..64 via strip loop!):
      wid in [0..step-1]:
        q4_hvx_swiglu_fwht512_quant_i8_sum_v81(g_buf[wid], u_buf[wid],
                                               m->has_d_in ? m->d_insign : NULL,
                                               ws->xq + wid * 512,
                                               &dn_sc_strip[wid], &dn_sum_strip[wid])
      [BARRIER C: q4_submk_barrier]

    STAGE 3 — Down GEMV [2048, 512] (all 8 HVX workers, 0 scalar VTCM):
      band  = wid >> 1   (0..3, 512 rows each)
      split = wid & 1    (0..1, 16 k-tiles each -> acc_pool[wid * step * 512])
      [BARRIER D: q4_submk_barrier]   /* <-- vslot[cur] is 100% DEAD from this point onward! */

    STAGE 4 — 4-Way Parallel Down Epilogue + rot_out-128 + Direct Weighted Store
              OVERLAPPED WITH Early uDMA Kick of Expert hi+2 & Pre-Copy of Expert hi+1 Meta!
      wid in [1..4] (b = wid - 1 in 0..3, disjoint 2,048 B bands -> ZERO false sharing!):
        for s = 0 .. step - 1:
          fitq_acc_add_512(acc[2*b, s], acc[2*b+1, s])
          q4_hvx_fitq_epilogue_512_v81(acc[2*b, s], m->dsrow + b*512,
                                       dn_sc_strip[s] * m->hd.unit_f32, dn_sum_strip[s],
                                       m->hd.c256, tmp_band[b])
          if (m->hd.rot_out > 1 || m->has_d_out):
            /* rot_out = 128 divides 512 into 4 independent 128-elem blocks -> 100% band-local! */
            fitq_rot_out_inplace(tmp_band[b], 512, m->hd.rot_out,
                                 m->has_d_out ? m->d_outsign + b*64 : NULL)
          tok = grp->tok_idx[t0 + s]; w = grp->tok_w[t0 + s];
          if (y_slots && grp->tok_slot[t0 + s] < top_k):
            q4_hvx_scale_copy_f32(y_slots[(tok*top_k + sl)*2048 + b*512], tmp_band[b], w, 512)
            if (b == 0) slot_mask[tok] |= (uint16_t)(1u << sl);
          else:
            q4_hvx_vec_axpy_f32_v81(y_routed[tok*2048 + b*512], tmp_band[b], w, 512)

      wid == 0 (ONLY on final strip t0 + step == nt, while wid 1..4 run Stage 4!):
        if (hi + 1 < n_hits):
          q4_dma_wait_all(dma)                          /* waits for hi+1 in vslot[nxt] */
          if (hi + 2 < n_hits):
            kick uDMA hi+2 -> vslot[cur]                /* reuses DEAD vslot[cur] immediately! */
          q4_fitq_copy_128b(meta[nxt] hg, hu, gsrow, usrow, gos, uos from vslot[nxt])
      [BARRIER E: q4_submk_barrier]   /* ensures hi+1 meta ready + y_slots complete before hi+1 */
```

- **Why `wid 1..4` for Stage 4 & `wid == 0` for Early DMA/Meta Overlap Is Exact:**
  - `vslot[cur]` is completely dead after `BARRIER D`, and `meta[cur]` stays untouched while `wid == 0` populates `meta[nxt]` from `vslot[nxt]`.
  - Worker 0 remains the **sole owner** of `Q6_R_dmstart`/`dmwait`.
  - Every `y_slots`/`y_routed` band write is `512 × 4 B = 2,048 B` (`16` HVX cache lines, 128B-aligned) and strictly disjoint across `wid ∈ {1, 2, 3, 4}` (`0` cache-line contention, `0` races; `slot_mask[tok]` written strictly by `b == 0` / `wid == 1`!).
  - Canonical ascending-`expert_id` reduction across `y_slots[tok][0..top_k-1]` runs after the single `q4_pool_dispatch` returns — preserving `rollback_max_abs_diff == 0.0`!

### 1.4 Static/Pinned Slot Cache-Flush Elimination (`n_misses == 0`)

Audit of `dsp/moe_fused.c:895-924, 1086-1095`:
- On 100%-RAM-resident `V4_fitq_ram10g`, host pins all `10,240` slots (`state == Q4_SLOT_PINNED`) at init and **never evicts or mutates** a `Q4_SLOT_PINNED` slot (`src/expert_cache.c`).
- Yet live `moe_fused.c` executes **4** `q4_dcache_flush_inv(sl)` + 2 atomic RMWs (`ref_count++` / `ref_count--`) per expert (`1,280` flushes @ `K=1`, `~7,680` @ `K=8`)!
- **Exact Safe Fast-Path:**
  - Add `uint8_t is_pinned;` to `moe_group_t`.
  - During slot probe (`L899`): if `chdr->n_pinned_slots == chdr->max_slots && chdr->max_slots >= n_layers * n_exp` (all experts permanently pinned in RAM, **verified once per command!**), skip `q4_dcache_flush_inv(sl)` AND skip `ref_count++`/`ref_count--` completely (`sl->dsp_vaddr` is read-only after init; `lookup[]` invalidated once at `Q4_OP_INIT`!).
  - Even on partially pinned packs (`V3_iq_13g`, `V3_max_17g`), whenever `st == Q4_SLOT_PINNED`, set `groups[g].is_pinned = 1` and skip `ref_count++`, the second `flush_inv`, and the post-compute `ref_count--` + 2 `flush_inv`s (retain full `ref_count` + `flush_inv` strictly on dynamic `Q4_SLOT_READY` slots!).

### 1.5 `MixFold` (`arXiv:2611.26976`) 32-Ch Native Integer Unpack & `K=4` Lockstep Audit

- **Live `dsp/asm/hvx_fitq_v81.S` Audit:** `FITQ_T2_K1_ROW` (`L33-80`) ALREADY operates on native 32-lane (`512×16`) lane-transposed integer words with **zero LUTs, zero `vgather`, zero widening, and `10 pkts / 512w = 2.50 pkts/128w` (`100.0%` Hexagon v81 MPY ceiling!)**.
- **Two Concrete `MixFold` + `TensorFold` Checks for `arm21a`:**
  1. **Verify `FITQ` `step=4` (`K=4`) Multi-Token Unpack Reuse:** Ensure `fitq_run_slice` (`step=2` & `step=4`) unpacks `q0..q3` weight bytes **once** and issues `2×`/`4×` dual-`vrmpy` across tokens (`a0..a3` for each token) — eliminating `3/4` of `vmpyieo/vmpyie` unpack instructions on `nt >= 2` routed experts during `K=8` `DFlash2` verify! *(Do NOT build a separate `step=8` kernel unless `nt >= 5` exceeds 25% of routed experts on real `K=8` traces; average `nt ≈ 1.7`.)*
  2. **Mixed `t2`/`t2p5`/`t3`/`t4` Matrix Dispatch (`MixFold` Mixed-Bit Alignment):** Confirm `moe_fitq_layer_pipe_worker` reads `hg->code_id`, `hu->code_id`, and `hd->code_id` independently per expert (already supported by `FTQ1`!) so mixed-bit experts (`gate/up = t2`, outlier `down = t3/t4`) run at full native 32-ch speed with zero widening or branch divergence.

---

## 2. `P0` — Persistent `q4_hc_read` Sub-Megakernel + Cross-Block uDMA Pre-Kick

**Primary Sources:** `docs/research/MEGAKERNEL_FUSION_HEXAGON_V81.md` §§3.2, 4 (`Rank #2`), live `dsp/q4_engine.c:585-696, 790-815, 1617-1692`, `dsp/vtcm_mgr.c:95-108`.

### 2.1 Exact Bottlenecks Eliminated (`404 → 81` Barriers = `−323` Barriers/Token)

In live `dsp/q4_engine.c:589-695`, every `q4_hc_read` (`81×/token`: 40 attn + 40 FFN + 1 output) executes **5 separate `q4_pool_dispatch()` calls** (`q4_hc_norm_worker` `L617`, `q4_hc_inj_worker` `L632`, `q4_act_quant_worker` `L648`, `q4_linear_vtcm_t32_prequant(w_down)` `L657`, `q4_hc_up_mix_worker` `L687`), leaves `uDMA` idle during `q4_hc_write` (`L790`, `80×/token`), and leaves `uDMA` idle during `q4_hc_up_mix_worker` (`L687`, `80×/token`).

### 2.2 Exact VTCM Preload Handoff Token (`q4_vtcm_preload_t`, Zero IPC ABI Change)

Add a lightweight internal tracker onto `q4_engine_ctx_t` (`dsp/q4_dsp_internal.h`):

```c
typedef struct q4_vtcm_preload_s {
    const void *src_ptr;       /* Expected 32b DDR weight base (or 0 if none/40b) */
    uint64_t    src_va64;      /* Optional 40b VA for MoE routed expert[0]        */
    uint32_t    vslot_idx;     /* 0 or 1 (index into vtcm->moe.expert_buf[])      */
    uint32_t    bytes;         /* Queued transfer length                          */
    uint8_t     inflight;      /* 1 = uDMA kicked, consumer must q4_dma_wait_all  */
    uint8_t     pad[3];
} q4_vtcm_preload_t;
```

- **Strict Invalidation Contract:** Any consumer checking `ctx->vtcm_preload` MUST verify `(inflight && src_ptr == want_ptr && bytes == want_bytes)`. If mismatched (e.g., debug dump or mode switch), it calls `q4_dma_wait_all(dma)` and clears `inflight = 0` before reusing VTCM. **Zero stale VTCM aliasing possible!**

### 2.3 Exact 3-Stage Flow Inside `q4_hc_read_pipe_worker` (`1` Dispatch per `q4_hc_read`)

1. **Cross-Block Pre-Kick Before `q4_hc_write` (`dsp/q4_engine.c:1665, 1690`):**
   - Immediately BEFORE calling `q4_hc_write(R, ctx->buf_out, inj_buf, K, 0)` (after Attention or after MoE), kick `q4_dma_copy_async_1d(dma, 0, vtcm->moe.expert_buf[0], next_w_down->data, down_b, 1)` (`2,112 KiB`) and record `ctx->vtcm_preload` (`slot=0`)!
   - `q4_hc_write` (`q4_hvx_hc_write4_f32_v81`, reading `R` and `buf_out` in DDR) overlaps **100%** with the first `~20–30 µs` of `w_down` uDMA!
2. **Inside Single `q4_pool_dispatch(sess, q4_hc_read_pipe_worker, &hc_pipe)` (`nw = 8`):**
   - **Stage 1 (Overlapped with `w_down` `2,112 KiB` uDMA in `expert_buf[0]`):**
     - All 8 workers execute `q4_hc_norm_worker` slice (`R[K, 4, 2048] → hn_use[K, 4, 2048]` in L1D/L2-cached DDR, **NOT VTCM** per `NG-HW-VTCM-SCALAR`!).
     - `[BARRIER 1: q4_submk_barrier]`
     - **Fused Concurrent `w_inj` + `w_down` `Q8_G64` Act-Quant (`0` barrier between them!):** Both read `hn_use` read-only!
       - If `w_inj` is present (`F16`, `4 × 8192`): Workers `0..3` compute the 4 streams of `inj_out[t][c]` (`q4_hvx_dot_f16_f32_v81`, `64 KiB` F16 read!) **concurrently** with Workers `4..7` quantizing `hn_use[K, 8192]` into `xq_d/xd_d` (`Q8_G64` — 128 groups of 64 = 32 groups/worker for `K=1`!). *(If `w_down` requires FWHT-64, all 8 workers run FWHT+quant after `w_inj`, or split 4/4 on `K=1` and token-split on `K>1`.)*
     - `[BARRIER 2: q4_submk_barrier]` — Worker 0 calls `q4_dma_wait_all(dma)` (for `w_down` in `expert_buf[0]`) and **immediately kicks `w_up` (`2,112 KiB`) into `expert_buf[1]`**!
   - **Stage 2 (Overlapped with `w_up` `2,112 KiB` uDMA in `expert_buf[1]`):**
     - All 8 workers execute `w_down` (`256` rows = `8` `TILE32` tiles → **exact 1 tile/worker!**) from 0-latency VTCM `expert_buf[0]` → DDR `lo[K, 256]`.
     - `[BARRIER 3: q4_submk_barrier]` — **`expert_buf[0]` is now DEAD!**
     - Worker 0 (or `t`-parallel across `0..min(K,8)-1`) scales `lo *= 0.25f` → `q4_hvx_silu_f32_v81(lo)` → `Q8_G64` quant into `xq_u/xd_u` (`256` floats/tok `< 0.5 µs`!), then Worker 0 runs `q4_dma_wait_all(dma)` (for `w_up` in `expert_buf[1]`) AND **immediately pre-kicks the deterministic next-op weight (`>= 512 KiB`, `<= 2,176 KiB` per `NG-PERF-UDMA-SMALL`!) into dead `expert_buf[0]`**!
       - **Next-Op Pre-Kick Matrix:**
         | Caller Context | Next Deterministic Weight Pre-Kicked Into `expert_buf[0]` | Size (`W6`/`Q8`) | Rule Check |
         |---|---|---:|---|
         | `hc_attn_read` (GDN layer `L`) | First `<= 2,176 KiB` strip of `w_qkv` (`TILE32`) | `~2,048 KiB` | `>= 512 KiB` PASS |
         | `hc_attn_read` (QSA layer `L`) | First `<= 2,176 KiB` strip of `w_q` (`TILE32`) | `~2,048 KiB` | `>= 512 KiB` PASS |
         | `hc_ffn_read` (all 40 layers) | `w_gate_shexp` (`[512, 2048]` `W6_G64` / `Q8_G64`) | `~820–1,056 KiB` | `>= 512 KiB` PASS *(runs unconditionally after router!)* |
         | `output_hc_read` (post-L39) | None (`lm_head` uses own streaming strip loop) | — | Skip cleanly |
     - `[BARRIER 4: q4_submk_barrier]`
   - **Stage 3 (Fused `w_up + hc_mix4` from VTCM `expert_buf[1]` || Next-Op uDMA in `expert_buf[0]`!):**
     - All 8 workers execute `q4_hc_up_mix_worker` (`8,192` rows = `256` tiles = `32` tiles/worker from `expert_buf[1]`, fused `Q8_G64` dot + `sigmoid(u)*hn*0.25 → mixed_out`) while the next operator's weights land asynchronously in `expert_buf[0]`!

- **Expected Saving & Gate:** **`−323` barriers/tok**, **`−2.0 to −3.8 ms` (`K=1`) / `−2.5 to −4.5 ms` (`K=8`)**; `0` extra VTCM; `< 512 B` stack frame; `max_abs <= 1e-6` vs `--ref-c`.

---

## 3. `P1` — Zero-Bubble GDN, QSA, `lm_head` & Mode A2 HMX Pipelines

**Primary Sources:** `docs/research/MEGAKERNEL_FUSION_HEXAGON_V81.md` §§3.2, 4 (`Ranks #3–#4`), `docs/research/SNAPDRAGON_LLM_COEXEC_2026.md` §§1.1, 5 (`ggml-hexagon#34453`, `#34467`, `MNN v3.6.2` `Apache-2.0`), `cuDNN Linear Attention` (`arXiv:2611.36424v2`), live `dsp/deltanet_hmx.c:838-913, 1444-1565, 1917-1950`, `dsp/qsa_attn.c:1340-1485`, `dsp/q4_matmul.c:3153-3253, 3971-4009`, `dsp/q4_engine.c:1333-1385`.

### 3.1 Zero-Bubble Gated DeltaNet (`GDN`, 30 Layers)

1. **Async S-Wave-3 `512 KiB` Write-Back Behind Fused `dn_gnorm + sigglu + w_out act_quant` (`dsp/deltanet_hmx.c:904-912, 1917-1949`):**
   - **Live Bubble:** At `L904-912`, Worker 0 blocks on `q4_dma_wait_all` (`L906`), kicks Wave-3 `512 KiB` VTCM `vslot[0]` → DDR `layer_s_ptr + 3*wb` (`L907`), and **blocks a second time (`L910`)** while all 8 HVX workers sit idle!
   - **Wave-4 Zero-Bubble Overlap:**
     - When `!p->nomut && !ctx->dbg.on_tensor && !ctx->dbg.buf`, **remove the blocking `q4_dma_wait_all` at `L910`** and set `ctx->gdn_wave3_wb_inflight = 1`!
     - Immediately dispatch ONE fused 8-thread worker **`dn_gnorm_sigglu_quant_worker`** (operating strictly on L1D/L2-cached DDR `o_buf[K, 4096]` and `z[K, 4096]` — **zero alias with VTCM `gdn.s_tile` `vslot[0]`!**):
       - Computes per-head `RMSNorm(128)` (`MNN v3.6.2` `GatedRMSNorm` fusion) + **paired `f32 sigglu` (`q4_hvx_sigmoid_mul_2v_f32_v81`, 64 floats/iter = 2 HVX vectors lockstep, `-36.8%` HVX packets per `ggml-hexagon#34453` `MIT`, `--strict-qf32-phi` PASS, `0` banned `.sf`)** in registers!
       - Directly inside the same worker pass (after `128`-ch head `o_buf` lands in L1D), quantizes `o_buf[t, 0..4095]` to `w_out`'s `Q8_G64` (`xq_out, xd_out, xs_out`, when `w_out` is `TILE32` without cross-head FWHT, or after 1 micro-barrier if `FWHT-64` applies — note `64` divides `128` cleanly, so **`FWHT-64 + Q8_G64` is 100% head-local inside each `128`-ch head with ZERO barrier!!**).
     - Drain `if (ctx->gdn_wave3_wb_inflight) { q4_dma_wait_all(dma); ctx->gdn_wave3_wb_inflight = 0; }` right before `w_out` (`L1948`) starts its own uDMA!
     - **Rollback Invariant:** When `nomut == 1`, Wave-3 write-back is never issued (`!p->nomut`), preserving `rollback_max_abs_diff == 0.0`.
2. **Early `s_wave0` Prime (`dsp/deltanet_hmx.c:1458 -> 1559`):**
   - Move `s_wave0` (`512 KiB`) uDMA kick UP to immediately after `q4_linear_pair_shared_x(w_qkv, w_gate)` (`L1458`), BEFORE `dn_ba_f16_worker` (`L1495`) and the scalar `ssm_a/softplus/expf` loop (`L1511-1534`) — hides `s_wave0` completely behind `ba` projection + `softplus/expf` + `conv1d4_silu_l2norm`!
3. **Single-Quant Chained `q4_linear_pair_shared_x(w_qkv, w_gate)` (`dsp/q4_matmul.c:3971-4006`):**
   - Currently `L3998-4003` calls `q4_linear_dispatch` twice on identical `x_use`, running `q4_act_quant_worker` (`L2246`) **twice** and creating a cold `2 MiB` uDMA stall between `w_qkv` (`8192` rows) and `w_gate` (`4096` rows).
   - **Fix:** When both `W0` and `W1` are `Q4_LAYOUT_HVX_TILE32` with matching `k_cols`, `fwht_*`, and `batch_k < 16` (`!use_ref`), quantize `x_use` **ONCE** (`q4_prepare_act_t32_g64`), then execute `W0` + `W1` inside ONE unified `q4_lin_udma_worker` pass (`n_chunks = chunks(W0) + chunks(W1)`): as `W0`'s final chunk computes from `vslot[cur]`, Worker 0 kicks `W1` chunk `0` into `vslot[nxt]` — **0 double act-quant, 0 cold uDMA gap, `−60` barriers across 30 GDN layers!**

### 3.2 Zero-Bubble QSA Sparse Attention (10 Layers)

1. **Single-Quant `x_in` Reuse (`dsp/qsa_attn.c:1340-1356, 1434-1451`):**
   - Currently `w_q` (`L1342`) quantizes `x_in` internally, then `L1345` re-quantizes identical `x_in` for `w_k`/`w_v`/`w_ik`, and `L1450` re-quantizes it a third time for `w_iq`!
   - **Fix:** Call `q4_prepare_act_t32_g64(ctx, w_q, x_in, ...)` ONCE up front (consuming any pre-kicked `w_q` chunk 0 from `hc_attn_read`!) and pass pre-quantized `(xq, xd, xs)` directly to `w_q`, `w_k`, `w_v`, `w_ik`, AND `w_iq` (whenever FWHT/flags match)!
2. **8-Thread Parallel Fused `Q/K RMSNorm + NeoX IMRoPE + KV-Store` (`dsp/qsa_attn.c:1393-1416`, `MNN v3.6.2` `norm+RoPE`):**
   - **Live Bubble:** `L1393-1416` runs `18` head RMSNorms + NeoX IMRoPE + `qsa_kv_store` **100% single-threaded on Worker 0** (`144` norms + `8` KV quant+stores at `K=8` verify!).
   - **Wave-4 Fix:** Add register-fused **`q4_hvx_rmsnorm_neox_rope_256_f32_v81(float *dst, const float *src, const float *w, uint32_t dim256, float eps, int plus_one, const float *rope_c32, const float *rope_s32)`** (`0` intermediate DDR bounce on the `64` rotary dims; falls back cleanly to exact scalar under `--ref-c`) and dispatch ONE 8T worker **`qsa_qk_norm_rope_kv_worker`**:
     - Precompute `rope_c[K, 32]` + `rope_s[K, 32]` (`256 B/tok` in dead `ctx->buf_hc_u` scratch — `0` stack!).
     - Total `Q` tasks = `K × 16` (`2` heads/worker @ `K=1`; `16` heads/worker @ `K=8`); total `K+KV` tasks = `K` tokens (`k_raw[t, 0..1]` RMSNorm+RoPE + `qsa_kv_store(ctx, slot, pos_start + t, ...)` — each `pos` writes disjoint cache lines in `qsa_k/v/scale`!).
     - Partition `(t, h)` across all 8 workers cleanly (for `K=1`: Workers `0..7` run `2` Q-heads each, then Worker 0 runs `kh=0..1` + `qsa_kv_store` — OR Worker 0 runs `kh=0..1` + `kv_store` + `1` Q-head while Workers `1..7` run `2–3` Q-heads each; for `K >= 4`: Workers `0..7` each own full tokens `t = wid, wid+8, ...` with 0 cross-token sync!).
   - Also apply paired `f32 sigglu` (`q4_hvx_sigmoid_mul_2v_f32_v81`, `−36.8%` pkts) to QSA's post-attention output gate (`o * sigmoid(gate)`).
3. **Eliminate Per-Layer `malloc`/`free` (`dsp/qsa_attn.c:1474-1479`):** Pre-allocate `ctx->qsa_sel_buf` (`2,052 × 4 B`) and `ctx->qsa_heap_buf` (`516 × 8 B`) once in `q4_engine_init`.

### 3.3 8-Thread HVX `lm_head` Top-16 Filter (`dsp/q4_engine.c:1333-1385`)

- **Live Bubble:** Whenever `Q4_STEP_FLAG_TOP16_LOGITS` is set (`DFlash2` verify & sampling), `q4_extract_topk_row` skips HVX and runs a **single-threaded `248,320`-element scalar insertion sort × `K` tokens** (`1.99M` scalar comparisons @ `K=8` = `~1.0–2.0 ms`!).
- **Wave-4 2-Stage 8T HVX Top-16 Filter (`q4_extract_topk_row_hvx`):**
  - Split `V = 248,320` into `8` contiguous 128B-aligned slices (`31,040` floats = `970` HVX vectors/worker).
  - Each worker calls `q4_hvx_top16_scan_slice_f32_v81(row + v0, count, v0, &loc_ids[wid][16], &loc_vals[wid][16])`:
    - Maintains `tau = loc_vals[15]` splatted in `v_tau` (initialized to `-FLT_MAX`).
    - Vector loop (`32` floats/iter): computes `q_ok = vcmp.gt(vx.sf, v_tau.sf)` (OR `vcmp.eq(vx.sf, v_tau.sf)` if tie possible, masked by `vcmp.eq(vx.sf, vx.sf)` to reject `NaN` — zero `NG-ISA-01`!). Packs 32 predicate bits into scalar `r_mask`.
    - **Fast-path (>99.95% of vectors):** `if (r_mask == 0) continue;` (`~2 cycles / 32 floats`!).
    - **Slow-path (~15–40 lanes/worker):** Loops set bits via `ct0(r_mask)`, updates local sorted 16-entry array with exact lower-ID tie-breaking (`x > v || (x == v && id < old_id)`), and re-splats `v_tau = loc_vals[15]`.
  - Main merges `8 × 16 = 128` candidates into final `top16_ids[16]`, `top16_vals[16]`, and `*argmax_out = top16_ids[0]`.
  - **Verification Gate:** **`0-ULP` bit-exact identical IDs & values** vs scalar `q4_extract_topk_row` across random logits, exact ties, `-Inf`, and `NaN` injection!

### 3.4 Super-Tiled `B_pairs = 2..4` Mode A2 INT8 Deep-HMX Prefill (`dsp/q4_matmul.c:3153-3253`)

- **Live Bubble:** `q4_pipe_i8_worker` (`L3209-3239`) runs `q4_session_hmx_submit` → `q4_session_hmx_wait` → `q4_pipe_barrier` on **every single 64-row pair** (`128` full sync barriers per `8192`-row `w_qkv`/`w_q`!) and stalls chunk `ci+1` behind `epi(last)` (`L3244-3251`).
- **Wave-4 Super-Tile Upgrade (`B_pairs = min(4u, max_fit)` matching proven `vision_vit.c` `B_pairs=4` pattern):**
  - **Exact VTCM Map 5.2A Verification (`dsp/vtcm_mgr.c:171-185`, `0` VTCM expansion!):**
    | Map 5.2A Buffer | Live Allocated Size | `B_pairs = 4` (`256` rows) Requirement (`M <= 64`, `K_chunk <= 1024`) | Fits? |
    |---|---:|---:|---|
    | `wgt_crot[0..1]` | `2 × 512 KiB` | `4 pairs × 2 tiles × (K_chunk/64) × 2 KiB`: `128 KiB` (`K_chunk=512`) / `256 KiB` (`K_chunk=1024`) | **YES (`2–4×` headroom!)** |
    | `out_crot[0..1]` | `2 × 256 KiB` | `n_m (<=2) × 4 pairs × 2 tiles × 2 KiB` = `32 KiB` (or `<= 128 KiB` w/ `n_chunks_tile` split) | **YES (`2–8×` headroom!)** |
    | `bias_banks` | `64 KiB` (`256 × 256 B`) | `2 slots × 4 pairs × 2 tiles × 256 B` = `4 KiB` | **YES (`16×` headroom!)** |
  - **Exact Schedule Win:** Each `q4_pipe_hmx_cb` loops `bp = 0..cur_bp-1` inside a single `q4_session_hmx_submit` while all 8 HVX workers run `epi(prev_super_tile)` + `prep(next_super_tile)` (`8` halves mapped 1:1 across 8 workers!). Cuts HMX submit/wait + `q4_pipe_barrier` handshakes **`4×`** (`128 → 32` per `8192`-row matrix) AND overlaps `ci+1` uDMA drain with `epi(last_super_tile)` (zero `q4_pipe_barrier` stall before kicking `ci+1`)!
  - **Hard Constraint:** Preserve `wgt_ctrl <= 0xFFFF` (`K_chunk <= 1024`, `#25`), `allocframe <= 4,096 B`, and zero `qurt_hvx_lock` on `q4-hmx-q` (`#388`)!

---

## 4. `P0/P1` — True UMA Disjoint-Bus & Pipeline Fusion (Mandatory Rule #1/#2 Gates)

**Primary Sources:** `docs/research/UMA_HYPER_OFFLOAD_COEXEC_2026.md` §§3–5 (`#396`), `docs/research/SNAPDRAGON_LLM_COEXEC_2026.md` §§3, 5 (`#394`), live `dsp/q4_dsp_main.c:856-923`, `probe/dma40_qos_skel.c:329-375`, `src/fastrpc_bridge.c:2066, 4348-4435`, `dsp/q4_engine.c:1633-1643`.

### 4.1 `GATE-UMA-0` (`P0 — Run First! 10-Min Live Probe`): `sid=13` 40-Bit `WB|R + srcbypass=1` Solo-NPU Unlock

- **Live Codebase Root Cause Caught:**
  - In `src/fastrpc_bridge.c:2066`, `V4_fitq_ram10g` maps 40-bit slabs via **`FASTRPC_MAP_FD_EXTENDED = 17`**, which pre-creates kernel default (`NS|R`) 40-bit PTEs. Consequently, `dsp/q4_dsp_main.c:871-880` (`HAP_GET_FD_INFO`) succeeds immediately and **never reaches `L890-905` (`HAP_MEM_CACHE_WRITEBACK | HAP_PROT_READ` via `HAP_MEM_MAP`)**!
  - `probe/dma40_qos_skel.c:365-367` ALREADY implements `map_mode = 1` (`HAP_MEM_CACHE_WRITEBACK | HAP_PROT_READ` + `HAP_MEM_FLAGS_EXTENDED_MAP`), which requires host `FASTRPC_MAP_FD_DELAYED_EXTENDED = 18`!
- **Exact 10-Minute Live Probe Protocol (`probe/dma40_qos_host.c`):**
  - Run ABBA interleaved `1.0 GiB` `desc_type=10` `dmlink-chain` (`srcbypass=1`) reads on `slab[14]` (`sid=13`) on idle SM8850 (`battery <= 30 °C`, `0%` background load) comparing:
    - **(A)** `FASTRPC_MAP_FD_EXTENDED = 17` + `HAP_GET_FD_INFO` (current `62.46 GB/s` baseline),
    - **(B)** `FASTRPC_MAP_FD_DELAYED_EXTENDED = 18` + `HAP_MEM_MAP(WB|R, EXTENDED_MAP)` (`map_mode=1`),
    - **(C)** `FASTRPC_MAP_FD_DELAYED_EXTENDED = 18` + `HAP_MEM_MAP(NS|R, EXTENDED_MAP)` (`map_mode=0`).
  - Verify `100%` byte integrity (after host `DMA_BUF_SYNC_END|WRITE` write-fill + second overwrite test to confirm zero stale-cache reads!).
- **Hard GO / STOP Criterion:**
  - **GO** to switch read-only `dma40` weight slabs in `src/fastrpc_bridge.c:2066` to `FASTRPC_MAP_FD_DELAYED_EXTENDED = 18` (activating existing `dsp/q4_dsp_main.c:891` `WB|R`) **iff `(B)` achieves `>= 66.0 GB/s` (`>= +5%` over `62.46 GB/s`, target `~71.4 GB/s` = `+14%`!) AND `0` stale-cache byte diffs!**
  - Otherwise **STOP** — keep `FASTRPC_MAP_FD_EXTENDED = 17` untouched (`0` risk).

### 4.2 `P0` — Disjoint-Bus Async `Q4E2` (`21.14 GB`) `O_DIRECT` Engram Prefetch + `engram_neon.S` || NPU Layer-0 / `27L` ViT

- **Physical Basis (`0%` LPDDR5X Contention):** UFS 4.1 (`3.55 GB/s`, `QD16`) runs on a completely separate controller from LPDDR5X (`75.36 GB/s`). On cold `P=512` prefill (`512 × 16 = 8,192` 4 KiB pages), `Q4E2` UFS lookup takes `~30–63 ms`, while outputting only `512 × 2048 × 4 B = 4.0 MiB` (`< 0.05%` of LPDDR5X!).
- **Live Codebase Gap (`src/fastrpc_bridge.c:4348-4435`):** Currently `q4_engram_prefetch_async()` is launched inside a single `q4_engine_forward_batch()` chunk (max 64 tokens ahead), blocks before Layer 0 on `K=1` (`!use_slices`, `L4430`), and does **NOT** start during `27L` Vision ViT (`100–150 ms`).
- **Exact Zero-ABI Wave-4 Host Schedule (`src/fastrpc_bridge.c` + `src/engram_ufs.c`, `q4-npu-v45`):**
  1. **Worker Pinning:** Limit `Q4E2` async prefetch workers to `2` threads (`QD16` `O_DIRECT` + `486K` CLOCK LRU + `q4_engram_i8_row_to_fp32_neon`) so Oryon `[2..7]` stay idle (`0` thermal/DRAM interference).
  2. **Multimodal Overlap (`27L` ViT || Prompt `Q4E2` Engram + Next-Frame Prep):** On any multimodal turn (`--image` or HTTP VQA), immediately after prompt tokenization (and **BEFORE** `Q4_OP_VISION_VIT_ENCODE = 24`), launch `q4_engram_prefetch_async()` on the entire prompt token sequence (remember image cells carry `248056` `Q4_TOK_IMAGE_PAD` per `QWEN4_VISION_SPEC.md`, so PLE n-gram hashes are 100% known BEFORE ViT runs!). All `30–63 ms` of prompt `Q4E2` UFS I/O completes **100% hidden** behind the `100–150 ms` Hexagon HMX ViT!
  3. **Multi-Chunk Text Prefill Double-Buffer (`P > 64`):** Allocate a `2`-slot `eng_buf[2]` (`2 × 64 × 2048 × 4 B = 1.0 MiB` total). While Hexagon HMX executes prefill chunk `c` (`~20–40 ms`), kick `q4_engram_prefetch_async()` for chunk `c+1` (`~4–8 ms` `Q4E2` UFS) into `eng_buf[(c+1)&1]`! Chunk `0` continues overlapping Layer `0` `[0,1)` via existing SlackTier slicing (`L4418`).
  4. **`K=1` Decode RTT Guard:** Keep `!use_slices` (no `[0,1)` split) on `K=1` whenever rolling `ple_wait_us <= 120 µs` (CLOCK LRU hit takes `~1 µs` vs `56 µs` FastRPC RTT!); only enable `[0,1)` overlap on `K=1` if rolling `ple_wait_us > 120 µs`!
- **Gate (`GATE-UMA-2b`):** Verify ABBA `uDMA` BW drop under concurrent 2T UFS `QD16` **`< 2%`**, cold `P=512` Engram TTFT reduction **`>= 15 ms`** (target `−25..55 ms`), and **`0-ULP` bit-exact** `PLE_EMB` + `FINAL_LOGITS` parity!

### 4.3 `GATE-UMA-2` (`P1 — Conditional`): Post-L36 `DFlash2` Context-Projection Lookahead

- **Exact Qwen4 Dataflow (Verified at `dsp/q4_engine.c:1633-1643`):**
  - Target tap layers are `{19, 23, 27, 31, 35}` (`Q4_DF_TAP_BLOCK_INPUT`), so the 5th and final tap (`ti = 4`) is captured at the **start of Layer 36** (`l == 36` right after `hc_attn_read`!).
  - Inside `DFlash2`, `fc` (`[10240 → 2048]`, `20.97M` params) + `hidden_norm` (`2048`) + 5-layer context `k_proj`/`v_proj` (`5 × 2 × 256 × 2048 = 2.62M` params; **`~24 MiB` `Q8` total**) depend **ONLY on `df_taps` (`[K, 5, 2048]`)**, NOT on target Layers `37..39` or the sampled bonus token!
- **Zero-ABI Handoff Architecture (Uses Existing `Q4_STEP_FLAG_LAYER_RANGE`!):**
  - On `K=8` verify (which ALREADY runs sliced via `lslice = 8`, `src/fastrpc_bridge.c:4421`), align the final two slices to **`[..., 37)`** and **`[37, 40)`** (zero IPC struct change!).
  - At the end of `[..., 37)`, DSP executes `q4_dcache_flush(df_taps, K * 10240 * 4)` (`320 KiB` @ `K=8`).
  - Host submits `[37, 40)` + `lm_head` to DSP (`~4–7 ms` window!) and **concurrently** dispatches `DFlash2` `fc + hidden_norm + 5L ctx k_proj/v_proj` on Oryon `4T–6T` (`i8mm`, `~24 MiB` = `< 8%` LPDDR5X bus load over `5 ms`), writing pre-projected context K/V into `df_kv_ring` (with `DMA_BUF_SYNC_END|WRITE` + DSP invalidate) before `Q4_OP_DFLASH2_DRAFT` runs!
- **Hard Rule #1/#2 Pre-Implementation Gate (`GATE-UMA-2a`):**
  - Measure live `df2_ctx_proj_ms` (`fc` + 5L `k/v_proj`) and live L37..39 + `lm_head` contention delta on idle SM8850 FIRST.
  - **GO** ONLY if `df2_ctx_proj_ms >= 2.0 ms` AND concurrent `24 MiB` Oryon read slows L37..39 + `lm_head` by **`< 0.5 ms`** (yielding net **`>= +1.5 ms/step`** with `cos >= 0.9999` vs on-DSP `Q4_OP_DFLASH2_CONTEXT`)! Otherwise **STOP EARLY**.

### 4.4 `GATE-UMA-1` (`P1 — Strictly Conditional`): `K=8` Shared-Expert (`W6_G64`) Oryon `6T i8mm` Offload

- **Exact Candidate:** On `K=8` `DFlash2` verify, `M = 8` sits below HMX's `batch_k >= 16` threshold (`K=8` runs on `8×` HVX). The `W6_G64` shared expert runs unconditionally on every layer (`0` router wait!) and already has `smmla` NEON kernels in `src/tier2_neon.c`.
- **Hard Rule #1/#2 STOP-EARLY Criterion (`GATE-UMA-1`):**
  - Run `arm21a` `-v` `dsp_prof` on `V4_fitq_ram10g` `K=8` verify first and compute `eff_BW = active_bytes / stage_ms` for `moe_hit + moe_shared`.
  - **STOP EARLY (DO NOT IMPLEMENT)** if `eff_BW >= 52 GB/s` (DRAM-bound — splitting across UMA cannot beat solo `uDMA`!).
  - Prototype **ONLY IF** `eff_BW < 45 GB/s` (proving `>= 25%` HVX ALU excess) AND `40×` `qurt_mem_cache_clean` + sync `< 1.5 ms` AND live ABBA net verify gain `>= +5%` with `rollback_exact = true`!

### 4.5 `P2` — Cross-Op `shared_expert → routed_expert[0]` & Final Expert → `L+1 hc_attn.w_down` Pre-Kick

- Inside `dsp/moe_fused.c:528-565`, stage `shared_expert` `w_down` in `expert_buf[0]` while kicking `hit_list[0]` routed expert into `expert_buf[1]` (`ctx->vtcm_preload`, hides `40` cold-start uDMA stalls/tok!).
- After `hit_list[n_hits - 1]` passes `BARRIER D` in `moe_fitq_layer_pipe_worker`, Worker 0 pre-kicks `layer L+1`'s `hc_attn.w_down` (`2,112 KiB`) into now-dead `vslot[cur]` (overlapped with Stage 4 + `q4_hc_write`!).
- **Gate:** Measure `prof->dma_wait_pcycles` reduction on live `arm21a` (`V4_fitq_ram10g`) first; land ONLY if `dma_wait_pcycles` drops by `>= 0.8 ms/tok` cleanly!

### 4.6 Hard `NO-GO` Guardrails (Explicitly Forbidden in Wave 4!)

| ID | Forbidden Design | Concrete SM8850 Silicon / Research Proof |
|---|---|---|
| **W4-NOGO-1** | **Monolithic 40-layer bytecode-interpreter megakernel** | Harmony already has `0` host launches in `q4_dsp_run_ring_loop`. Monoliths regress `−5.7%` (`arXiv:2611.00495`) and lose by `21–28%` vs 2–4 specialized sub-megakernels (`arXiv:2610.35336`) while clashing with `Mode A/B/C/A2/D` VTCM overlays. |
| **W4-NOGO-2** | **Concurrent NPU+GPU+CPU MoE/BW split on `K=1` decode** | Proven UMA Bandwidth Conservation Law: solo `uDMA srcbypass=1` **`75.36 GB/s`** beats Dual NPU+CPU (`70.19`), Dual NPU+GPU (`69.04`), and Trio (`68.26 GB/s`); live `NG-PERF-TRIO-K1` regressed **`−23.1%`** + `~400 µs` sync (`HeteroInfer`) + `12–15 W` thermal TDP droop. |
| **W4-NOGO-3** | **VTCM `vgather` LUT dequant (`arXiv:2509.23324`)** | `probe/HW_GATE_REPORT.md` §3.5 proved 8T VTCM `vgather` caps at **`16.6–22.7 GB/s`** (`4.5×` slower than `uDMA`); LUT-free `FITQ`/`FNT-i8` unpack hits `100%` MPY ceiling (`2.50 pkts/128w`). |
| **W4-NOGO-4** | **HMX (`32×64` crotons) on `K=1..8` decode / verify** | Wastes `75–96.9%` of HMX lanes on strictly BW-bound `K=1..8` (`arXiv:2611.00495`: filling idle compute gives `0%` gain when DDR-bound). Strictly keep HMX at `batch_k >= 16` prefill & `27L` ViT. |
| **W4-NOGO-5** | **Offloading `lm_head`, `P=512` dense GEMMs, or full `DFlash2` (`420 MB`) to GPU/CPU** | `--frspec 1bit` shortlist already drops `lm_head` to `63.6 MiB ≈ 1.2 ms` on Hexagon; Oryon SME = `1.37 TOPS` (`40×` slower than `55 TOPS` HMX); full `DFlash2` violates `NG-ARCH-02` causality and blows past Adreno's `18 MB HPM`. |
| **W4-NOGO-6** | **9th-thread `qurt_hvx_lock`, unbounded spins, scalar VTCM, VTCM uDMA descs, `<512 KiB` per-tile uDMA** | Violates `#388` (8-HVX SM8850 limit), `NG-SYS-04`, `NG-HW-VTCM-SCALAR` (`5.05×` penalty), `NG-HW-04` (`0x8000040d`), and `NG-PERF-UDMA-SMALL` (`+16.7–47.8%` regression). |
| **W4-NOGO-7** | **Multi-PD `HTP0,HTP1` (`GGML_HEXAGON_NDEV`) or static QNN / ExecuTorch `.pte`** | Single-PD 40-bit `dma40` (`9.5 GiB` VA) strictly dominates multi-PD; static QNN graphs fail dynamic 256E MoE + `Q4E2` Engram (`arXiv:2607.05475`). |

---

## 5. Clean Implementation Sequencing (`arm21` + `v45`) & Acceptance Verification Matrix

### 5.1 Projected End-to-End Ceilings (`100%` RAM-Resident `V4_fitq_ram10g`, `2.112 GHz` Stock)

| Target Metric | `arm20a`/`b` Baseline Scope | Wave-4 (`arm21` + `v45`) Target Delta | Primary Drivers |
|---|---|---|---|
| **Barriers / Step (`q4_pool_dispatch`)** | `1,600` (`K=1`) / `~4,861` (`K=8`) | **`~577` (`−64%`) / `~623` (`−87%`)** | `P0` FITQ MoE (`−600`/`−3,800`), `P0` HC (`−323`), `P1` GDN+QSA (`−100`/`−115`) |
| **`K=1` Raw Decode Wall-Time Cut** | `~28.9–33.7 ms` DDR roofline | **`−8.8 to −16.9 ms/tok` (`+22–35%` TG)** + up to **`+14%`** if `GATE-UMA-0` passes | `P0` FITQ + HC + `P1` GDN/QSA + `GATE-UMA-0` `WB\|R` |
| **`K=8` `DFlash2` Verify Wall-Time Cut** | `~50.6 ms` DDR roofline | **`−19.5 to −34.0 ms/verify` (`+30–48%` verify)** | `P0` FITQ MoE (`−14..24 ms`!) + `P1` `lm_head` top-16 + QSA 8T + `GATE-UMA-0/2` |
| **Cold `P=512` / Multimodal TTFT** | `30–63 ms` sequential `Q4E2` UFS + `128` HMX syncs/mat | **`−25 to −55 ms` Engram hidden** + **`+8–15%` `pp512`** | Disjoint-bus `Q4E2` || ViT / chunk-`c` overlap + `B_pairs=4` Mode A2 HMX |

### 5.2 Staged Execution & Verification Handoff

| Step | Owner | Deliverable (Strictly Zero ABI Break!) | Hard Verification Gate |
|---:|---|---|---|
| **0** | `@verifier` | **Run `GATE-UMA-0` (`10 min`):** `dma40_qos_probe` `DELAYED_EXTENDED=18` `WB\|R` vs `EXTENDED=17` `NS\|R` on `slab[14]`; capture `V4_fitq_ram10g` `-v` `dsp_prof` for `GATE-UMA-1` & `GATE-UMA-2` | Idle SM8850 (`<= 30 °C`, ABBA). Record exact GB/s, `eff_BW`, `df2_ctx_proj_ms`, and `Q4E2` `P=512` UFS ms before writing conditional UMA code! |
| **1** | `@dsp-kernels` | **`arm21a` (`P0` Sub-Megakernels):** `q4_submk_barrier_t`, `moe_fitq_layer_pipe_worker` (`nt=1..64` strip + pinned-slot flush skip + pre-alloc `moe_groups/y_slots`), `q4_hc_read_pipe_worker` + `q4_vtcm_preload_t` pre-kick | `build_dsp.sh all` (`0` warnings, `0 DT_NEEDED`, `0` spills, `banned_ieee=0`, `--strict-qf32-phi` PASS, all new fns `allocframe <= 4,096 B`), `hexagon-sim --mv81` `fails=0`, `test_golden_host` `total_fails=0`, `0-ULP` vs `arm20a`, `rollback_max_abs == 0.0`. |
| **2** | `@dsp-kernels` | **`arm21b` (`P1` Zero-Bubble GDN/QSA/`lm_head`/HMX):** Async GDN S-wave-3 WB + `dn_gnorm_sigglu_quant_worker` + early `s_wave0` + chained `q4_linear_pair_shared_x`; 8T QSA `norm+RoPE+kv_store` + single-quant `x_in`; 8T HVX `q4_extract_topk_row`; `B_pairs=2..4` `q4_pipe_i8_worker`; optional `P2` `shared->routed[0]` pre-kick | All Step-1 offline gates + `q4_hvx_sigmoid_mul_2v_f32_v81` / `q4_hvx_rmsnorm_neox_rope_256_f32_v81` / `q4_hvx_top16_scan_slice_f32_v81` sim parity (`max_abs <= 1e-6`, **bit-exact** top-16 IDs incl. ties & NaN) + `q4_qsa_layer_forward <= 512 B`! |
| **3** | `@host-runtime` | **`q4-npu-v45` (True UMA Host Pipelining):** Disjoint-bus `2T` async `Q4E2` Engram overlap behind `27L` ViT + double-buffered `P=512` chunk `c+1` prefetch + `K=1` `120 µs` RTT guard; conditional `FASTRPC_MAP_FD_DELAYED_EXTENDED=18` (`WB\|R`, iff `GATE-UMA-0` PASS); conditional `GATE-UMA-2` Post-L36 `DFlash2` overlap / `GATE-UMA-1` `K=8` shared expert (ONLY if Step-0 gates PASS!) | `0` warnings (`cpu`/`host-ref`/`android`), exact `4 DT_NEEDED`, `>= 160 smmla`, `0 yield` in `vision_enc.c.o`, new `test_host_unit` cases for double-buffered `Q4E2` prefetch + `K=1` RTT guard + multimodal overlap (`0` failures). |
| **4** | `@verifier` | **Live SM8850 ABBA Silicon Sign-Off (`arm21` + `v45` vs `arm20` + `v44b`)** | Idle SM8850 ABBA: `FINAL_LOGITS cos >= 0.9999`, `rollback_max_abs == 0.0`, `0` watchdog/HMX faults, verified net gain on `K=1` TG, `K=8` `DFlash2` verify, `pp512`, and cold multimodal TTFT! |
