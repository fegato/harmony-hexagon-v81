<!-- SPDX-License-Identifier: Apache-2.0 -->

# Harmony V7 FITQ 2.0 Mixed-Code 3-Width MoE Dispatch Blueprint (Hexagon v81)

This document defines the zero-branch-mispredict DSP integration architecture wiring:

1. **Frozen FITQ 2.0 Format & C11 Reference ABI (`PR #151`, `include/q4_format.h` & `dsp/q4_dequant_ref.c`):**
   - `Q4_LAYOUT_HVX_FITQ2_32 = 10` (`128`-byte `FTQ2` matrix header `q4_fitq2_mat_hdr_t`).
   - 16 FITQ 2.0 quantization type IDs `80..95`:
     - **Hexagon Barbell MoE widths:** `Q4_QT_HVX_FITQ2_FQ1P5 = 82` (`1.50 bpw`, `48 B/tile`, `W=12`, `V=8`, `Q2`, `kS_c=12`, `f=0`), `Q4_QT_HVX_FITQ2_FQ3 = 85` (`3.00 bpw`, `96 B/tile`, `W=24`, `V=4`, `Q2+1f`, `kS_c=8`, `f=1`), and `Q4_QT_HVX_FITQ2_FQ4 = 87` (`4.00 bpw`, `128 B/tile`, `W=32`, `V=4`, `Q3+2f`, `kS_c=8`, `f=2`).
     - **Dense core & fallback widths:** `Q4_QT_HVX_FITQ2_FQ4P5..FQ6 = 88..91`, `Q4_QT_HVX_FITQ2_PLAIN8 = 95` (flat row-major `uint8_t[n_rows][n_cols]`).
   - Direct 128B-aligned FP32 `s_row` (`s_row_off`), optional `in_signs` (`insign_off`), and `rot_in = 512` input FWHT rotation (`Q4_FITQ2_FLAG_HAS_ROT_IN`).
2. **Production Hexagon v81 HVX VLIW Kernel Suite (`dsp/asm/hvx_fitq2_v81.S` & `dsp/hvx_fitq2_v81.h`):**
   - Whole-token DFlash2 ladder (`k = 1, 2, 4, 6, 8`) across all 3 Barbell widths:
     - `q4_hvx_fitq2_fq1p5_tile32_k{1,2,4,6,8}_v81`
     - `q4_hvx_fitq2_fq3_tile32_k{1,2,4,6,8}_v81`
     - `q4_hvx_fitq2_fq4_tile32_k{1,2,4,6,8}_v81` (1-packet tail-jump wrappers reusing shipped `t4` kernels)
   - Fused in-kernel block-128 dynamic `A8` GEMV/GEMM (`8` k-tiles = `128` cols per block, register-resident `v16..v31` for `k=1` and zero-reload `kt=0..7` for `k=2,4` via `q4_fitq2_blk128_batch_t`):
     - `q4_hvx_fitq2_fq1p5_tile32_blk128_k{1,2,4}_v81`
     - `q4_hvx_fitq2_fq3_tile32_blk128_k{1,2,4}_v81`
     - `q4_hvx_fitq2_fq4_tile32_blk128_k{1,4}_v81`
   - Direct 128B-aligned FP32 `s_row` epilogues and single-pass block-128 dynamic `A8` quantizer:
     - `q4_hvx_fitq2_epilogue_f32_512_v81`
     - `q4_hvx_fitq2_blk128_finish_f32_512_v81`
     - `q4_hvx_fitq2_quant_blk128_i8_sum_v81`

---

## 1. Mixed-Code 3-Width Expert Metadata Pre-Resolution (Zero Hot-Loop Branches)

In a Harmony V7 Hexagon Barbell checkpoint (`<= 12.17 GB`), each MoE layer (`L = 0..39`) contains `256` routed experts whose `gate_proj`, `up_proj`, and `down_proj` matrices may independently select `fq1p5` (cold), `fq3` (hot / Arabic-floored), or `fq4` (ultra-sensitive / dense).

To prevent per-expert branch mispredicts inside the `8T` MoE worker loop (`dsp/moe_fused.c`), resolve the Barbell slot **once per expert header parse** in a `q4_fitq2_mat_meta_t` descriptor (loaded alongside the expert VTCM uDMA metadata):

```c
/* Barbell slot enum: 0=fq1p5 (48B), 1=fq3 (96B), 2=fq4 (128B), 3=non-barbell/ref */
enum {
    Q4_FITQ2_SLOT_FQ1P5 = 0u,
    Q4_FITQ2_SLOT_FQ3   = 1u,
    Q4_FITQ2_SLOT_FQ4   = 2u,
    Q4_FITQ2_SLOT_COUNT = 3u
};

/* Branchless slot mapper executed once on header parse (0 branches in inner tile loop) */
static inline uint8_t q4_fitq2_qtype_to_slot(uint8_t qtype) {
    if (qtype == Q4_QT_HVX_FITQ2_FQ1P5) return Q4_FITQ2_SLOT_FQ1P5;
    if (qtype == Q4_QT_HVX_FITQ2_FQ3)   return Q4_FITQ2_SLOT_FQ3;
    if (qtype == Q4_QT_HVX_FITQ2_FQ4)   return Q4_FITQ2_SLOT_FQ4;
    return Q4_FITQ2_SLOT_COUNT; /* fail-closed to generic FITQ2 dequant / ref */
}
```

### 1.1 Static Constant Kernel Dispatch Tables

All indirect function tables live in `.rodata` (const pointers, zero runtime patching, `0` B VTCM overhead):

```c
typedef void (*q4_fitq2_k1_fn_t)(const uint32_t *tiles, const int8_t *a_s8,
                                 int32_t *acc_out, uint32_t n_ktiles);
typedef void (*q4_fitq2_km_fn_t)(const uint32_t *tiles, const int8_t *a_s8,
                                 uint32_t a_stride, int32_t *acc_out, uint32_t n_ktiles);

typedef void (*q4_fitq2_blk128_k1_fn_t)(const uint32_t *tiles, const int8_t *a_s8,
                                        const float *s_a_blk, const int32_t *sum_a_blk,
                                        float *y_swz_out, uint32_t n_blocks);
typedef void (*q4_fitq2_blk128_km_fn_t)(const uint32_t *tiles, const int8_t *a_s8,
                                        const q4_fitq2_blk128_batch_t *batch,
                                        float *y_swz_out, uint32_t n_blocks);

/* Whole-token A8 ladder: indexed directly by [barbell_slot] and [k_slot] */
static const q4_fitq2_k1_fn_t k_fitq2_k1[Q4_FITQ2_SLOT_COUNT] = {
    q4_hvx_fitq2_fq1p5_tile32_k1_v81,
    q4_hvx_fitq2_fq3_tile32_k1_v81,
    q4_hvx_fitq2_fq4_tile32_k1_v81
};

/* k_slot: 0 -> k=2, 1 -> k=4, 2 -> k=6, 3 -> k=8 */
static const q4_fitq2_km_fn_t k_fitq2_km[Q4_FITQ2_SLOT_COUNT][4] = {
    { q4_hvx_fitq2_fq1p5_tile32_k2_v81, q4_hvx_fitq2_fq1p5_tile32_k4_v81,
      q4_hvx_fitq2_fq1p5_tile32_k6_v81, q4_hvx_fitq2_fq1p5_tile32_k8_v81 },
    { q4_hvx_fitq2_fq3_tile32_k2_v81,   q4_hvx_fitq2_fq3_tile32_k4_v81,
      q4_hvx_fitq2_fq3_tile32_k6_v81,   q4_hvx_fitq2_fq3_tile32_k8_v81 },
    { q4_hvx_fitq2_fq4_tile32_k2_v81,   q4_hvx_fitq2_fq4_tile32_k4_v81,
      q4_hvx_fitq2_fq4_tile32_k6_v81,   q4_hvx_fitq2_fq4_tile32_k8_v81 }
};

/* Fused block-128 dynamic A8 ladder: k=1 and k=4 across all 3 widths; k=2 for fq1p5/fq3 */
static const q4_fitq2_blk128_k1_fn_t k_fitq2_blk128_k1[Q4_FITQ2_SLOT_COUNT] = {
    q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81,
    q4_hvx_fitq2_fq3_tile32_blk128_k1_v81,
    q4_hvx_fitq2_fq4_tile32_blk128_k1_v81
};

static const q4_fitq2_blk128_km_fn_t k_fitq2_blk128_k4[Q4_FITQ2_SLOT_COUNT] = {
    q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81,
    q4_hvx_fitq2_fq3_tile32_blk128_k4_v81,
    q4_hvx_fitq2_fq4_tile32_blk128_k4_v81
};

static const uint32_t k_fitq2_ktile_bytes[Q4_FITQ2_SLOT_COUNT] = {
    Q4_FITQ2_FQ1P5_KTILE_BYTES, /* 1,536 B */
    Q4_FITQ2_FQ3_KTILE_BYTES,   /* 3,072 B */
    Q4_FITQ2_FQ4_KTILE_BYTES    /* 4,096 B */
};

static const float k_fitq2_centre[Q4_FITQ2_SLOT_COUNT] = {
    Q4_FITQ2_FQ1P5_CENTRE_F32,  /* 15.0f */
    Q4_FITQ2_FQ3_CENTRE_F32,    /* 19.0f */
    Q4_FITQ2_FQ4_CENTRE_F32     /* 28.5f */
};
```

For each 512-row tile group `g` inside an expert (`gate_proj` has `1` tile group of `512` rows, `up_proj` has `1` tile group of `512` rows, `down_proj` has `4` tile groups of `512` rows = `2,048` rows), the inner worker issues **a single direct table call** with zero `switch(qtype)` inside the `k`-tile or token loop:

- **Mixed-width `gate` + `up` inside one expert:** `gate_meta.slot` and `up_meta.slot` are pre-resolved independently, so an expert whose `gate_proj` is `fq3` and `down_proj` is `fq1p5` (or vice versa) executes each projection via its own pre-resolved function pointer and `ktile_bytes` stride with zero branch penalties.
- **DFlash2 `K=1..8` token chunking:** Decompose `nt` routed tokens for an expert using the exact greedy ladder `{8, 6, 4, 2, 1}` (whole-token mode) or `{4, 2, 1}` (fused block-128 mode; for `fq4` at `nt=2`, dispatch two `blk128_k1` calls or fall back cleanly to `k2` if whole-token `A8` is active).

---

## 2. Layer-Shared `rot_in = 512` Activation Cache (`+0 B` Permanent RAM)

Every routed expert in a layer receives the exact same input activation `x_moe[t, 2048]` (`t = 0..K-1`), and all FITQ 2.0 experts in that layer share `rot_in = 512` FWHT blocks (`4` blocks of `512` per token).

1. **Zero per-expert FWHT:** When `hdr.flags & Q4_FITQ2_FLAG_HAS_IN_SIGNS` is `0` (shared pure-FWHT input), compute `FWHT_512(x_moe[t])` **once per token per layer** before the expert loop into existing ephemeral `ctx->buf_fwht_rot`, then quantize **once** via `q4_hvx_fitq2_quant_blk128_i8_sum_v81` into:
   - `a_s8[t, 2048]` (`2 KiB/tok`, 128B aligned)
   - `s_a_blk[t, 16]` (`64 B/tok`)
   - `sum_a_blk[t, 16]` (`64 B/tok`)
   Total layer-shared scratch for `K=8` DFlash2 verify = **`17 KiB`**, fitting 100% inside L1D/L2 cache (reuse `ctx->buf_fwht_rot`, `+0 B` permanent RAM).
2. **Per-expert `in_signs` (if present):** If `hdr.flags & Q4_FITQ2_FLAG_HAS_IN_SIGNS` is set, apply the expert's `256`-byte sign bitmask prior to `FWHT_512` + `q4_hvx_fitq2_quant_blk128_i8_sum_v81` in the worker's `48 KiB` `worker_dq` L1D scratch (still `0 B` heap malloc).
3. **`down_proj` intermediate (`inter = 512`):** `SwiGLU(gate, up)` produces `[nt, 512]` FP32 directly in L1D (`16 KiB` for `nt=8`), followed by 1× `FWHT_512` + `q4_hvx_fitq2_quant_blk128_i8_sum_v81(n_blocks = 4)` (`4` blocks of `128`) before calling `down_meta`'s `k_fitq2_*` dispatch entry across the `4` output tile groups (`4 × 512 = 2,048` rows).

---

## 3. Fused Block-128 vs Whole-Token `A8` & Direct FP32 `s_row` Epilogue

| Regime | Activation Quantization | Inner GEMV/GEMM Kernel | Epilogue |
|---|---|---|---|
| **Decode & DFlash2 Verify (`K=1..8`, quality-exact FITQ 2.0)** | `q4_hvx_fitq2_quant_blk128_i8_sum_v81` (`16` blocks for `K=2048`, `4` blocks for `K=512`) | `k_fitq2_blk128_k{1,2,4}[slot]` (`y_swz` FP32 partial) | `q4_hvx_fitq2_blk128_finish_f32_512_v81(y_swz, s_row_f32, unit_f32, y_out)` |
| **Whole-Token `A8` Fast Mode (if Stage 1E KL gate passes)** | Whole-token `int8` + single `scale_a` + `sum_a` | `k_fitq2_k{1,2,4,6,8}[slot]` (`acc_out` int32) | `q4_hvx_fitq2_epilogue_f32_512_v81(acc_swz, s_row_f32, scale_mul, bias_q, bias_r, y_out)` |
| **Two-Pass Prefill High-`M` (`M >= M_hmx`)** | Block-128 or per-row `U8` croton | Dequant `fq1p5`/`fq3`/`fq4` tiles -> `W8A8` Deep-HMX (`64×64` tiles) when `M >= M_hmx` | FP32 `s_row` unscale + atomic-free CSR token scatter |

### 3.1 `M`-Threshold Routing Policy (Rule 1 + Rule 2)

- **Decode / Verify (`M <= 8`):** Strictly HVX (`k_fitq2_blk128_*` or `k_fitq2_k*`) — zero HMX lock contention, zero croton repack overhead, and 100% double-buffered uDMA weight streaming into `vtcm->moe.expert_buf[2]` (`fq1p5` expert = `592 KiB`, `fq3` expert = `1,168 KiB`; both fit comfortably inside the `1.6 MiB` dual-slot VTCM ping-pong budget!).
- **Two-Pass Prefill (`Q4_OP_TWO_PASS_PASS_B`, `s_tok = 512..2048`):**
  - Low-multiplicity experts (`1 <= M < M_hmx`, typically `M_hmx = 8` for `fq1p5`, `6` for `fq3`, `5` for `fq4` — exact crossover to be locked via `hexagon-sim --mv81` once `hvx_fitq2_v81.S` merges): dispatch directly to HVX `k=1,2,4,6,8` or `blk128_k{1,2,4}` without unpacking weights to `S8` croton.
  - High-multiplicity experts (`M >= M_hmx`): unpack tile weights once in VTCM to `S8` croton and run Deep-HMX `U8×S8` (`64`-row tiles), amortizing the unpack cost across all `M` routed tokens.
- **Fail-Closed Fallback:** Any `qtype` outside `{82, 85, 87}` (e.g., `fq4p5..fq6` or `plain8` in dense core layers) or any run with `Q4_STEP_FLAG_REF_C_KERNELS` routes directly to `dsp/q4_dequant_ref.c`'s bit-exact C11 `FTQ2` reference path (`PR #151`).

### 3.2 Exact Wiring Checklist Once `PR #151` and `hvx_fitq2_v81.S` Merge

1. `dsp/q4_fitq_ops.c`: Add `q4_fitq2_parse_hdr()`, `q4_fitq2_linear_hvx()`, and `q4_fitq2_unpack_to_hmx_s8()` using `Q4_LAYOUT_HVX_FITQ2_32` (`10`) and `dsp/hvx_fitq2_v81.h`.
2. `dsp/moe_fused.c`: Extend `moe_expert_is_fitq()` to recognize `Q4_LAYOUT_HVX_FITQ2_32`, bind `k_fitq2_*[slot]`, share `FWHT_512 + quant_blk128` per layer, and preserve existing `FTQ1` (`Q4_LAYOUT_HVX_FITQ32 = 7`) untouched for V6-B backward compatibility.
3. `dsp/q4_matmul.c`: Add `Q4_LAYOUT_HVX_FITQ2_32` dense dispatch (`fq4` via `hvx_fitq2_v81.h` + `plain8` row-major HVX) while keeping `FTQ1` / `P12` / `TILE32` paths bit-exact.
4. `src/fastrpc_bridge.c` & `src/tier2_gpu_{vk,cl}.c`: Recognize `qtype 80..95` in `q4_engine_print_model_info()`, `fitq_dense_tensor_count`, and Adreno GPU Pass-B expert eligibility (`fq1p5`/`fq3` fallback to Solo-NPU until Vulkan `FTQ2` shaders pass `cos >= 0.9999`).

---

## 4. Long-Context QSA Audit Note: `StrideKV` (`vllm#77427`) Synergy

During the V7 DSP prefill/decode audit, we evaluated **`StrideKV`** (`vllm#77427`, `arXiv:2612.35527`) against Harmony's `10`-layer QSA sparse indexer and `1M`-context UFS KV paging path (`dsp/qsa_attn.c` `qsa_kvp_*` + `src/kv_spill.c`):

- **Mechanism:** Reuse the selected top-`512` R=4 KV block IDs across `retrieve_stride = S` consecutive decode tokens (`S in {2, 4}`), while always keeping the local sliding tail (`n_kv - 64..n_kv-1`) and sink blocks fresh and forcing immediate re-indexing on query drift or speculative rollback.
- **Projected Impact on `1M`-ctx UFS KV Paging:** On `10L` QSA decode at `64K–256K` context, `StrideKV` with `S = 4` cuts both BF16 indexer block scoring (`q4_hvx_qsa_idx_score_4h_q4_bf16_v81`) and random `4`-tok UFS KV-spill page gathers (`Q4_MB_FLAG_KV_FETCH`) by up to `4×` on steady-state generation steps.
- **Rule-1 Gate Before Enabling:** Must be implemented as an isolated modular policy (`include/q4_stridekv.h` / `src/q4_stridekv.c`, tracked separately from this PR to maintain zero file collisions) and verified on real `64K–256K` NIAH/RULER + Arabic multi-turn recall + `DFlash2` `K=1..8` speculative rollback before default activation.
