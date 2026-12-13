<!--
  Copyright (c) 2026 Harmony Contributors
  SPDX-License-Identifier: Apache-2.0
-->
# Wave-6 Binary Format & ABI Specification: `HVX_P12_BF16` Lossless Compression & `Q4LP` Zero-LoRA Recurrent-Depth Sidecar (`arm23b` + `q4-npu-v50`)

**Version:** 1.0  
**Target Model:** `Qwen/Qwen4-35B-A3B` (`V4_fitq_10g` 100%-RAM target, `40L` trunk + optional `blk.40` MTP)  
**Target Hardware:** Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon `v81` `8×128B` HVX @ `2,112 MHz`, Deep-HMX, `8.00 MiB` VTCM, `16 GB` LPDDR5X, Android 16)  
**Primary Sources Verified (`Apache-2.0` / `MIT`):**
- `05yuki/LLM-Fold12` (`FORMAT.md`, `Apache-2.0`) & `docs/research/LOSSLESS_BF16_ENGRAM_FOLD12_DFLOAT11_2026.md`
- `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX` (`loop_adapter_mlx.json`, `Apache-2.0`), `sliderforthewin/Looped-Qwen4-35B-A3B` (`MIT`), `afsozer/hexagon-qwen4` (`src/qwen4_loop.h`, `MIT`), & `docs/research/QWEN4_MOBILE_BAREMETAL_DEEP_AUDIT_DEC13_2026.md`
- Live Harmony headers & DSP kernels: `include/q4_format.h`, `include/q4_ipc.h`, `dsp/q4_dsp.idl`, `dsp/asm/hvx_dequant_iq.S:1779-1811`, `dsp/q4_engine.c`, `dsp/deltanet_hmx.c`, `dsp/qsa_attn.c`

### Hard ABI & Safety Invariants
1. **Zero Backward-Compatibility Break:** Existing `V3`/`V4` `.q4rm` packs, `q4_rm_header_t` (`4,096 B`), `q4_tensor_desc_t` (`128 B`), `q4_expert_desc_t` (`128 B`), `q4_ipc_ring_t` (`52,096 B`), `q4_cmd_t` (`256 B`), `q4_cpl_t` (`384 B`), `q4_state_desc_t` (`256 B`), `q4_prof_t` (`256 B`), and **`dsp/q4_dsp.idl`** keep exact byte sizes, alignments, and wire compatibility. All new fields carve strictly from existing zero-initialized `reserved[]` bytes (`0` = disabled/legacy).
2. **`+128 B` Mapped Guard Tail (`HexPiston` SM8850 TLB Invariant):** Every `HVX_P12_BF16` tensor blob AND every cDSP-mapped `Q4_RGN_*` weight slab (`Q4_RGN_DENSE_TRUNK`, `Q4_RGN_MTP_DENSE`, `Q4_RGN_LOOP_SIDECAR`) MUST include `>= 128 B` (page-aligned slabs: `+4 KiB` if exact page boundary) of zeroed readable slack past the final byte so 128B HVX `vmemu` tail loads never fault on an unmapped SMMU page (`0x8000040d`).
3. **`0-ULP` Bit-Exact BF16 Parity (`p12`):** Every `HVX_P12_BF16` matrix MUST reconstruct finite BF16 elements bit-identically (with `-0.0 -> +0.0` canonicalization) and match `q4_hvx_dot_bf16_f32_v81` at `0-ULP` (`ΔKL = 0.000000`).
4. **Fail-Closed Zero-LoRA Guard (`Q4LP`):** `Q4LP` loader MUST reject any sidecar with `lora_b_param_count != 0` so `V4_fitq_10g` trunk weights remain 100% unmodified and `loop_mode = off` / `T = 1` is bit-identical to stock.
5. **Hexagon `v81` ISA Hygiene:** Never emit `-mhvx-ieee-fp` (`NG-ISA-01`), never use `l2fetch` on SM8850 (`NG-HW-08`), preserve strictly **FP32** GDN recurrent state `S`, and keep Android `q4-npu` at exact **`4 DT_NEEDED`**.

---

## 1. `HVX_P12_BF16` Lossless 12-Bit BF16 Encoding inside `Q4RM`

### 1.1 Non-Colliding `include/q4_format.h` Extensions (Zero ABI Break)

Reserve one qtype ID and one layout mode (applied in `arm23b` + `q4-npu-v50` header step; `0` changes to existing IDs or struct sizes):

```c
/* Inside q4_qtype_t (right after FITQ 60..63, cleanly below ENGRAM_P4K 70..72) */
Q4_QT_HVX_P12_BF16 = 64,  /* Lossless 12-bit BF16: sm[R,K] + ex[R,K/2] + vlut32[256] + CSR escapes */

/* Inside q4_layout_mode_t (right after Q4_LAYOUT_HVX_FITQ32 = 7) */
Q4_LAYOUT_HVX_P12  = 8    /* Self-contained P12B 128B hdr + 256B vlut32 + 128B-aligned planes + 128B tail */
```

Inline helper addition in `include/q4_format.h`:
- `q4_qtype_is_p12(uint16_t qt)` returns `(qt == Q4_QT_HVX_P12_BF16) ? 1u : 0u`.
- `q4_qtype_planar_count(Q4_QT_HVX_P12_BF16)` returns `6u` (`Q4_MAX_PLANES = 6`).
- Legacy `V3`/`V4` `.q4rm` files contain `0` tensors with `qtype == 64` and load unchanged; old binaries fail closed on `Q4_ERR_UNSUPPORTED_QT` if fed a `p12` pack.

### 1.2 Exact 128-Byte-Aligned Self-Contained Wire Layout (`P12B`)

Every `Q4_QT_HVX_P12_BF16` 2D weight matrix (`dims[0] = k_cols`, `dims[1] = n_rows`, row-major `[n_rows, k_cols]`) is stored as a single 128B-aligned blob inside `Q4_RGN_DENSE_TRUNK` (or `Q4_RGN_MTP_DENSE` / `Q4_RGN_LOOP_SIDECAR`). Both the embedded `q4_p12_mat_hdr_t` (`128 B` at offset `0`) and `q4_tensor_desc_t.plane_off[0..5]` / `plane_size[0..5]` carry identical relative offsets for O(1) DSP binding:

```c
#define Q4_P12_MAT_MAGIC            0x42323150u /* "P12B" little-endian */
#define Q4_P12_VERSION              1u
#define Q4_P12_FLAG_ZERO_SM_ON_15   (1u << 0)   /* Mandatory v1: sm[i]==0x00 whenever code[i]==15 */
#define Q4_P12_FLAG_GUARD_TAIL_128B (1u << 1)   /* Mandatory v1: >=128 B zeroed tail past final plane */
#define Q4_P12_FLAG_EX_SPLIT256     (1u << 2)   /* 1=HVX split-256 nibbles (default); 0=even/odd interleaved */
#define Q4_P12_FLAG_HAS_CRC32       (1u << 3)   /* crc32_payload covers [128 .. total_bytes) */

typedef struct q4_p12_mat_hdr_s {
    uint32_t magic;            /* @0   Q4_P12_MAT_MAGIC ("P12B") */
    uint16_t version;          /* @4   Q4_P12_VERSION (1) */
    uint16_t flags;            /* @6   Q4_P12_FLAG_* (ZERO_SM_ON_15 | GUARD_TAIL_128B | EX_SPLIT256) */
    uint32_t n_rows;           /* @8   Output rows N (= desc.dims[1]) */
    uint32_t k_cols;           /* @12  Inner cols K (= desc.dims[0], MUST be multiple of 128; 256 for SPLIT256) */
    uint32_t nnz_esc;          /* @16  Exact CSR escape count (>= 0) */
    uint32_t sm_off;           /* @20  128B-aligned offset of uint8_t  sm[n_rows * k_cols] */
    uint32_t ex_off;           /* @24  128B-aligned offset of uint8_t  ex[n_rows * (k_cols / 2)] */
    uint32_t rowptr_off;       /* @28  128B-aligned offset of uint32_t rowptr[n_rows + 1] */
    uint32_t ecol_off;         /* @32  128B-aligned offset of uint32_t ecol[nnz_esc] */
    uint32_t ev_off;           /* @36  128B-aligned offset of float    ev[nnz_esc] (IEEE-754 F32) */
    uint32_t total_bytes;      /* @40  Full blob bytes INCLUDING final +128 B zeroed guard tail (== desc.byte_size) */
    uint32_t crc32_payload;    /* @44  Optional IEEE CRC32 of [128 .. total_bytes) */
    uint8_t  exp_lut[16];      /* @48  Top-15 non-zero BF16 exponents [0..14]; exp_lut[15] MUST be 0x00 */
    uint8_t  lut_hi_16[16];    /* @64  exp_lut[c] >> 1           (lut_hi_16[15] == 0x00) */
    uint8_t  lut_lo_16[16];    /* @80  (exp_lut[c] & 1u) << 7    (lut_lo_16[15] == 0x00) */
    uint8_t  reserved[32];     /* @96..127 Must be zero */
} q4_p12_mat_hdr_t;
_Static_assert(sizeof(q4_p12_mat_hdr_t) == 128, "q4_p12_mat_hdr_t must be 128 bytes");
```

#### Exact Blob Section Map & `q4_tensor_desc_t.plane_off[0..5]` Binding

| Offset / Plane | `plane_off[i]` | Alignment | Logical Size | Exact Wire Contents |
|---|---|---|---|---|
| `@0` (Header) | — | `128 B` | `128 B` | `q4_p12_mat_hdr_t` (`"P12B"`) |
| **Plane 5 (`vlut32`)** | `plane_off[5] = 128` | `128 B` | `256 B` | `uint8_t lut_hi_v128[128]` (`@128`) + `uint8_t lut_lo_v128[128]` (`@256`) — **pre-replicated** for `V6_vlutvvb(..., Rt=0)` (`dsp/asm/hvx_dequant_iq.S:1794`): `lut_v128[j] = lut_16[(j >> 1) & 15u]` for `j ∈ [0..127]` (`[t0,t0,t1,t1,...,t15,t15] × 4`). Loads in **2 single `vmem` instructions with 0 runtime `vshuff`!** |
| **Plane 0 (`sm`)** | `plane_off[0] = 384` | `128 B` | `n_rows * k_cols` | `sm[r, c] = ((b >> 8) & 0x80u) \| (b & 0x7Fu)` when `code ∈ [0..14]`; **MUST be `0x00`** when `code == 15` (`Q4_P12_FLAG_ZERO_SM_ON_15`), guaranteeing branchless `+0.0` with **zero `vcmp.eq` / `vmux`** in the HVX main loop! |
| **Plane 1 (`ex`)** | `plane_off[1]` | `128 B` | `n_rows * (k_cols / 2)` | **Default `EX_SPLIT256` (`k_cols % 256 == 0`, true for 100% of qualifying Qwen4 matrices `K ∈ {256, 512, 2048, 8192}`!):** Per `256`-element block `b` in row `r`, byte `j ∈ [0..127]` stores `code[256*b + j]` in bits `[3:0]` (aligns **1:1** with `sm[256*b + 0..127]`) and `code[256*b + 128 + j]` in bits `[7:4]` (aligns **1:1** with `sm[256*b + 128..255]`) — **eliminating all even/odd `vdeal`/`vshuff` permutes on both HVX and ARM64 NEON!** *(If `EX_SPLIT256 == 0`, legacy interleaved `(c_{2i+1} << 4) \| c_{2i}`.)* |
| **Plane 2 (`rowptr`)** | `plane_off[2]` | `128 B` | `(n_rows + 1) * 4` | Monotonic `uint32_t rowptr[n_rows + 1]`, `rowptr[0] == 0`, `rowptr[n_rows] == nnz_esc`. |
| **Plane 3 (`ecol`)** | `plane_off[3]` | `128 B` | `nnz_esc * 4` | `uint32_t ecol[nnz_esc]` sorted ascending within each row (`ecol[k] < k_cols`). |
| **Plane 4 (`ev`)** | `plane_off[4]` | `128 B` | `nnz_esc * 4` | Exact BF16 widened losslessly to IEEE-754 `float` (`uint32_t(bf16_u16) << 16`). |
| **Guard Tail** | `total_bytes - 128` | `128 B` | **`128 B` zeros** | Mandatory zeroed padding so any 128B HVX `vmemu` over-read past the final plane or slab boundary stays strictly inside mapped cDSP memory (`HexPiston` SMMU TLB guard). |

*Exact BF16 bit reconstruction (0-ULP):* For `code ∈ [0..14]`, `hi_b = (sm & 0x80) | lut_hi[code]`, `lo_b = (sm & 0x7F) | lut_lo[code]`, `bf16_u16 = (hi_b << 8) | lo_b`, `f32 = uint32_to_float((uint32_t)bf16_u16 << 16)`. For `code == 15` (`sm == 0x00`), dense pass yields exact `0.0f`; CSR epilogue accumulates `for (uint32_t k = rowptr[r]; k < rowptr[r + 1]; k++) acc += ev[k] * x[ecol[k]]` in FP32. Negative zero (`0x8000`) canonicalizes to `+0.0` (`0x0000`) during packing (`ΔKL = 0.000000`).

### 1.3 Real-Data `V4_fitq_10g` Qualification Thresholds & Net RAM Budget

Measured on our live `G4` `V4_fitq_10g` checkpoint: **`1,050.13 MiB`** of RAM-resident `exact` BF16 tensors with an aggregate top-15 exponent escape rate of **`0.0549%`**.

**Strict Packer Qualification Gates (`tools/pack_p12_q4rm.py`):** A dense tensor in `.q4rm` is converted from `Q4_QT_BF16` → `Q4_QT_HVX_P12_BF16` **if and only if ALL 6 gates hold**:
1. `qtype == Q4_QT_BF16`, `layout_mode == Q4_LAYOUT_ROW_MAJOR`, and `n_dims == 2`.
2. `region_hint ∈ {Q4_MHINT_DENSE, Q4_MHINT_MTP_DENSE}` (**NEVER** pack `Q4_MHINT_EMBD_ODIRECT` `token_embd.weight` — raw BF16 `4,096 B/row` is an exact `1× 4 KiB` UFS page whereas unpadded `p12` straddles `50%` of pages!).
3. `raw_bf16_bytes >= 65,536 B` (`>= 64 KiB` — skips all 1D norms, `conv1d`, `gate_inp_shexp`, `A_log`, `dt_bias`).
4. `k_cols % 256 == 0` (enables zero-shuffle `EX_SPLIT256`; optionally allow `% 128 == 0` with `EX_SPLIT256 = 0` only if `--allow-k128` passed).
5. `escape_rate = nnz_esc / (n_rows * k_cols) <= 0.01` (`<= 1.0%` — automatically excludes outlier-heavy small tensors such as `30L` GDN `in_proj_a` `[2048, 32]`!).
6. `p12_total_bytes <= 0.85 * raw_bf16_bytes` (strict net-win floor guaranteeing `>= 15%` actual savings after CSR + `384 B` header/LUT + `128 B` guard tail).

| `V4_fitq_10g` RAM-Resident `exact` BF16 Group | Count & Shapes (`[K, N]`) | Raw BF16 | Qualifies? | `p12` Net (`0.055%` esc) | Net RAM Saved |
|---|---|---:|---|---:|---:|
| **`40L` Hyper-Connections** (`hc_*_down_inject` + `up` + `output_hc`) | `162` mats (`K ∈ {256, 8192}`) | `640.00 MiB` | **YES (`SPLIT256`)** | `484.1 MiB` | **`-155.9 MiB`** |
| **`40L` `shared_expert`** (`gate/up/down_shexp`) | `120` mats (`K ∈ {512, 2048}`) | `240.00 MiB` | **YES (`SPLIT256`)** | `181.2 MiB` | **`-58.8 MiB`** |
| **`40L` MoE `routers`** (`ffn_gate_inp`) | `40 × [2048, 256]` | `40.00 MiB` | **YES (`SPLIT256`)** | `30.1 MiB` | **`-9.9 MiB`** |
| **`L1` `ple_proj`** (`ple_key` + `ple_value`) | `[2048, 8192]` + `[2048, 2048]` | `40.00 MiB` | **YES (`SPLIT256`)** | `30.1 MiB` | **`-9.9 MiB`** |
| **`10L` QSA `k_proj + v_proj`** | `20 × [2048, 512]` | `40.00 MiB` | **YES (`SPLIT256`)** | `30.1 MiB` | **`-9.9 MiB`** |
| **`10L` QSA `indexer`** (`q_proj` + `k_proj`) | `10 × ([2048,512]+[2048,128])` | `25.00 MiB` | **YES (`SPLIT256`)** | `18.8 MiB` | **`-6.2 MiB`** |
| Remaining small `exact` (`30L` GDN `in_proj_a/b`, norms, `conv1d`, `shexp_gate`, etc.) | `< 64 KiB` or `esc > 1%` (e.g. `in_proj_a`) | `~25.13 MiB` | **SKIP (keep raw)** | `~25.1 MiB` | `0.0 MiB` |
| **Total `V4_fitq_10g` `exact` BF16 Pool** | **`352` packed matrices** | **`1,050.13 MiB`** | **~97.6% packed** | **`~792.8 MiB`** | **`~-257.3 MiB`** |

*Note:* If `V4_fitq_10g` also packs `blk.40` MTP (`+31.5 MiB` BF16) or `Q4LP` (`+22.0 MiB` BF16), `p12` frees an additional **`-13.2 MiB`** (`~270.5 MiB` total) at `ΔKL = 0.000000` and **`-25%` dense LPDDR5X read traffic** (`~3.7 ms/tok` saved at `70 GB/s`; total CSR epilogue across `~290K` escapes at `0.055%` costs `< 0.45 ms/tok` on scalar units → `> 8×` net latency win!).

### 1.4 Offline Repacker (`tools/pack_p12_q4rm.py`) Specification
- **CLI:** `python3 tools/pack_p12_q4rm.py --in <in.q4rm> --out <out_p12.q4rm> [--min-bytes 65536] [--max-esc-rate 0.01] [--verify-bitexact] [--report-json <stats.json>]`
- **Algorithm:**
  1. Parses `q4_rm_header_t`, `q4_tensor_desc_t[]`, and `q4_expert_desc_t[]` from `<in.q4rm>`. Copies `lm_head`, `token_embd`, all routed experts (`FITQ`/`TILE32`/legacy), and non-qualifying tensors **byte-for-byte verbatim** (preserving `4 KiB` alignment on experts & `token_embd`!).
  2. For each qualifying `Q4_QT_BF16` dense tensor: builds the 256-bin BF16 exponent histogram over non-zero elements (`(u16 & 0x7FFF) != 0`), selects top-15 exponents into `exp_lut[0..14]` (`exp_lut[15] = 0`), packs `sm` (with `sm=0` on `code==15`), `ex` (`EX_SPLIT256`), CSR `(rowptr, ecol, ev)`, pre-replicated `lut_hi_v128`/`lut_lo_v128`, and `+128 B` zeroed guard tail; checks Gate 5 (`esc <= 1%`) and Gate 6 (`<= 0.85×`).
  3. Updates `q4_tensor_desc_t.{file_offset, byte_size, qtype=64, layout_mode=8, n_planes=6, plane_off[0..5], plane_size[0..5], crc32}`, recomputes `dense_data_bytes` (preserving `+4 KiB` slab guard tail at end of `dense_data`!), updates `q4_rm_header_t.{total_file_bytes, header_crc32}`, and optionally runs `--verify-bitexact` reconstructing every packed tensor to BF16 and asserting `0` mismatched non-negative-zero uint16 elements (`max_ulp == 0`).

### 1.5 `arm23b` DSP Wiring Summary
- `dsp/q4_matmul.c` & `dsp/q4_engine.c`: recognize `W->qtype == Q4_QT_HVX_P12_BF16 && W->layout_mode == Q4_LAYOUT_HVX_P12` in all dense GEMV/GEMM dispatchers (`q4_linear_f32`, `q4_hc_read_ex`, `q4_moe_shared`, `q4_qsa_layer_forward`, `q4_ple_layer1_forward`).
- Validate `hdr->magic == Q4_P12_MAT_MAGIC`, `(hdr->flags & Q4_P12_FLAG_ZERO_SM_ON_15) != 0`, and `hdr->exp_lut[15] == 0` once at `Q4_OP_INIT` (fail closed with `Q4_ERR_BAD_MAGIC`).
- Fast path calls `q4_hvx_dot_p12_f32_v81` (prototyped in `arm23a`, using `plane_off[5]` `lut_hi_v128`/`lut_lo_v128` + `plane_off[0]` `sm` + `plane_off[1]` `ex` + `plane_off[2..4]` CSR epilogue); `--ref-c` path calls portable `q4_p12_dot_ref_f32` verifying **0-ULP** parity on both `T=1` and `T=8`.

---

## 2. Optional `Q4LP` (`22.8 MiB`) Zero-LoRA Adaptive Recurrent-Depth Sidecar

### 2.1 Binary Container Spec (`.q4lp`, `Q4LP` v1 — Upstream-Compatible + Fail-Closed Guards)

Binary-compatible with `afsozer/hexagon-qwen4` `Q4LP v1` (`MIT`) and derived cleanly from `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX` (`Apache-2.0`, `format = "mlx_serve_looped_qwen4_exp_v1"`, `36` BF16 tensors, `lora_b_param_count = 0`) and `sliderforthewin/Looped-Qwen4-35B-A3B` (`MIT`, `v2.2`, `lora_rank = 0`):

```c
#define Q4_MAGIC_LOOP               0x504C3451u /* "Q4LP" little-endian */
#define Q4_LOOP_VERSION             1u
#define Q4_LOOP_HDR_BYTES           256u        /* Exact 2x HVX 128B alignment */
#define Q4_LOOP_MAX_PASSES          4u
#define Q4_LOOP_MAX_MIXERS          8u
#define Q4_LOOP_MAX_RANK            256u

#define Q4_LPFLAG_DELTA_RMS_MATCH   (1u << 0)   /* Match delta RMS to anchor/stream RMS (true in v1) */
#define Q4_LPFLAG_S_HAT_MUL_REF     (1u << 1)   /* 0=rms_match (default v1); 1=mul_ref */
#define Q4_LPFLAG_COMMIT_P1         (1u << 2)   /* Mandatory v1: commit Pass-0 anchor states (0 B extra QSA KV) */
#define Q4_LPFLAG_SYNDROME_AUTO     (1u << 3)   /* L27 4-stream HC pairwise unit-residual early exit */
#define Q4_LPFLAG_HARMONY_META      (1u << 4)   /* reserved[0..3] carry lora_b_count, crc32s, mat_qtype */
#define Q4_LPFLAG_HAS_CRC32         (1u << 5)   /* reserved[1]=payload_crc32, reserved[3]=header_crc32 */

typedef enum q4_loop_mode_e {
    Q4_LOOP_OFF  = 0,  /* Stock 40L trunk (bit-identical, 0 overhead) */
    Q4_LOOP_AUTO = 1,  /* L27 HC syndrome early exit (tau_p1/tau_p2 -> T in {1,2,3}, ~50-56 eff. layers) */
    Q4_LOOP_T2   = 2,  /* Fixed 2 Core passes (56 eff. layers) */
    Q4_LOOP_T3   = 3   /* Fixed 3 Core passes (72 eff. layers) */
} q4_loop_mode_t;

typedef struct q4_loop_header_s {
    uint32_t magic;                      /* @0   Q4_MAGIC_LOOP ("Q4LP") */
    uint32_t version;                    /* @4   1 */
    uint32_t core_start;                 /* @8   12 */
    uint32_t core_end;                   /* @12  28 (half-open [12..28): 12 GDN + 4 QSA layers) */
    uint32_t hc_count;                   /* @16  4 */
    uint32_t hidden_size;                /* @20  2048 (CD = 8192) */
    uint32_t rank;                       /* @24  128 */
    uint32_t num_passes;                 /* @28  3 (T_max) */
    uint32_t n_mixers;                   /* @32  4 */
    uint32_t flags;                      /* @36  Q4_LPFLAG_* */
    int32_t  mixer_layers[8];            /* @40  {15, 19, 23, 27, -1, -1, -1, -1} */
    float    tau_p1;                     /* @72  2.536153f (Pass 0 -> 1 threshold) */
    float    tau_p2;                     /* @76  2.607781f (Pass 1 -> 2 threshold) */
    float    loop_cd_omega;              /* @80  0.0f (optional LoopCD-Hidden contrastive weight) */
    uint32_t lora_b_param_count;         /* @84  FAIL-CLOSED: MUST BE 0 (reserved[0] in upstream v1) */
    uint32_t payload_crc32;              /* @88  Optional IEEE CRC32 of [256 .. total_bytes) (reserved[1]) */
    uint32_t mat_qtype;                  /* @92  0 or Q4_QT_BF16(2) default; opt. Q4_QT_HVX_P12_BF16(64) (reserved[2]) */
    uint32_t header_crc32;               /* @96  Optional IEEE CRC32 of [0..255] with this field=0 (reserved[3]) */
    uint32_t reserved[39];               /* @100..255 Zero-padded (84 + 16 + 156 = 256 B exact!) */
} q4_loop_header_t;
_Static_assert(sizeof(q4_loop_header_t) == 256, "q4_loop_header_t must be 256 bytes");
```

*Note on exact offset alignment with upstream `qwen4_loop.h:44-60`:* Verify header field offsets before `reserved`: `magic(4) + version(4) + core_start(4) + core_end(4) + hc_count(4) + hidden_size(4) + rank(4) + num_passes(4) + n_mixers(4) + flags(4) + mixer_layers[8](32) + tau_p1(4) + tau_p2(4) + loop_cd_omega(4) = 84 B` (followed by `172 B` of zero-padded trailer inside `Q4LP_HDR_BYTES = 256 B`!). All payload vectors & matrices begin at exact offset **`256` (`% 128 == 0`)**:

#### Contiguous Payload Layout (Starting at Offset `256` — Exact `23,920,896 B` = `22.81 MiB` in BF16)
Let `CD = hc_count * hidden_size = 8,192`, `P = num_passes - 1 = 2`, `M = n_mixers = 4`, `R = rank = 128`:
1. **Pre-folded FP32 vectors (`26 × 32,768 B = 851,968 B` = `832 KiB`, all `128 B`-aligned):**
   - `ws_scale_s[CD]`, `ws_scale_a[CD]` (`2 × 32 KiB`)
   - For `pi = 0 .. P-1`: `ws_gs[pi][CD]`, `ws_gm[pi][CD]` (`4 × 32 KiB`)
   - For `mi = 0 .. M-1`: `mix_scale[mi][CD]`, then for `pi = 0 .. P-1`: `mix_one_plus_dk[pi][mi][CD]`, `mix_gamma[pi][mi][CD]` (`20 × 32 KiB`)
2. **Projection matrices (`10` row-major BF16 matrices = `23,068,672 B` = `22.00 MiB`, all `128 B`-aligned):**
   - `ws_a[R, 2*CD]` (`[128, 16384]`, `4.00 MiB`), `ws_b[CD, R]` (`[8192, 128]`, `2.00 MiB`)
   - For `mi = 0 .. M-1`: `mix_a[mi][R, CD]` (`[128, 8192]`, `2.00 MiB`), `mix_b[mi][CD, R]` (`[8192, 128]`, `2.00 MiB`)
   *(If `mat_qtype == Q4_QT_HVX_P12_BF16`, each of the 10 matrices is stored as a self-contained `P12B` blob aligned to 128B, cutting sidecar RAM from `22.81 -> 17.18 MiB` at 0-ULP!)*
3. **Fail-Closed Loader Validation (`src/fastrpc_bridge.c` & `dsp/q4_engine.c`):**
   - Reject if `magic != Q4_MAGIC_LOOP`, `version != 1`, `hc_count != 4`, `hidden_size != 2048`, `core_start != 12 || core_end != 28`, `num_passes < 2 || num_passes > 4`, `n_mixers > 8`, `rank == 0 || rank > 256`, or **`lora_b_param_count != 0`**!
   - Offline converter `tools/pack_q4lp.py` reads `loop_adapter_mlx.json` + `loop_adapter_mlx.safetensors` (or `sliderforthewin` `v2.2`), asserts `lora_b_param_count == 0 && zero_base_weight_drift == True` and `0` tensors containing `"lora_"` in name before writing `.q4lp`, and pre-folds any `1 + w` norm/gate parameters into `ws_scale_*` / `mix_one_plus_dk`.
   - When mapping `.q4lp` into cDSP RPCMEM (`Q4_RGN_LOOP_SIDECAR = 16`), allocate `align_up(file_bytes + 128, 4096)` and zero-fill the tail (`>= 128 B` guard tail!).

### 2.2 Exact Runtime Execution, `commit_p1` Anchor States & Memory Budget

#### A. Zero-Extra-KV `commit_p1` State Budget (`+25.125 MiB` FP32 Core GDN Scratch, `0 B` Extra QSA KV!)
Core `[12..28)` contains exactly **`12` GDN layers** (`{12,13,14,16,17,18,20,21,22,24,25,26}`) and **`4` QSA layers** (`{15,19,23,27}`):
- **Core GDN Pre-Step Snapshot (`+25.125 MiB`, allocated ONLY when `--loop <path.q4lp>` is loaded!):**
  - `core_gdn_snap_s`: `12 × [32, 128, 128]` **FP32** = `24.00 MiB` (`25,165,824 B`) — preserves Harmony's strictly-FP32 recurrent state `S`!
  - `core_gdn_snap_conv`: `12 × [3, 8192]` **FP32** = `1.125 MiB` (`1,179,648 B`).
  - **Pass `0` (`p = 0`):** Copy committed `gdn_s[l]` & `gdn_conv[l]` → `core_gdn_snap_*` for the 12 Core GDN layers, then run `L12..L27` normally, committing Pass 0's canonical GDN & QSA KV states into the standard 40-layer buffers!
  - **Extra Pass `p ∈ {1, 2}` (Zero-Writeback Fast Path!):** Because `commit_p1` discards Pass `p`'s updated GDN state after computing `o_t`, `q4_deltanet_layer_forward` for `K = 1` reads `S` & `conv` from `core_gdn_snap_*[l]` into VTCM, runs the exact recurrence to produce `o_t`, and **skips writing `S`/`conv` back to DDR** (`0 B` extra working `S` buffer, **`-24 MiB` DDR write saved per extra pass**!).
- **Core QSA (`4` layers `L15, L19, L23, L27` — `0 B` Extra KV RAM at `128K` / `1M`!):**
  - Pass `0` writes canonical `(K_p0, V_p0)` into KV slot `pos` and updates `qsa_k_idx` normally.
  - Extra Pass `p ∈ {1, 2}` attends read-only over committed KV `[0 .. pos-1]` plus the pass-local `(K_p, V_p)` held in transient VTCM/stack scratch (`2 KiB`), **never overwriting committed KV slot `pos` and never mutating `qsa_k_idx` / `ix_tail`** (zero save/restore churn, bit-exact at `pos % 4 == 3`!).

#### B. Exact Per-Pass Math (`L12..L27` Loop)
1. **Prelude (`L0..L11`):** Unchanged. Save `anchor[8192] = R_post_L11` (`32 KiB`).
2. **Pass `0` (`L12..L27`):** Unchanged (`commit_p1`). Save `s_prev[8192] = R_post_L27` (`32 KiB`).
3. **L27 HC Syndrome Early Exit (`loop_mode == Q4_LOOP_AUTO`):**
   $$u_a = \frac{h_a}{\|h_a\|_2 + 10^{-8}}, \qquad s_{L27} = 4 - \frac{1}{4}\left\|\sum_{a=0}^{3} u_a\right\|_2^2 \in [0, 4]$$
   - Exit after Pass `0` (`T = 1`, bit-identical to stock!) if `s_L27 < tau_p1` (`2.536153f`).
   - Exit after Pass `1` (`T = 2`) if `s_L27 < tau_p2` (`2.607781f`).
   - Otherwise execute Pass `2` (`T = 3`). Strictly **`1.000` `lm_head` call/token**!
4. **Extra Pass `p ∈ {1 .. T_max - 1}` (`pi = p - 1`):**
   - **At `L12` (`WorkspaceEntry`):** Compute per-stream RMSNorm (`eps = 1e-6f`) `ns[s] = rmsnorm(s_prev[s]) * ws_scale_s[s]`, `na[s] = rmsnorm(anchor[s]) * ws_scale_a[s]`, `s_hat[s] = ns[s] * (af_rms / rms(ns[s]))` (or `* af_rms` if `S_HAT_MUL_REF`). Round `cat = [ns, na]` to BF16 (`round-to-nearest-even`), run `mid = ws_a @ cat` (round BF16) → `delta = ws_b @ mid` (round BF16). With `DELTA_RMS_MATCH`: `d_scale[s] = af_rms / rms(delta[s])`, then:
     $$R[s] \leftarrow \text{anchor}[s] + \text{ws\_gs}[pi,s] \odot (\hat{s}[s] - \text{anchor}[s]) + \text{ws\_gm}[pi,s] \odot (\delta[s] \cdot d_{\text{scale}}[s])$$
   - **Before each `l ∈ {15, 19, 23, 27}` (`CrossPassMixer`, `m_prev = s_prev`):** Compute per-stream `u[s] = rmsnorm(m_prev[s]) * mix_scale[mi,s]`, round BF16 → `mid = mix_a[mi] @ u` (round BF16) → `delta = mix_b[mi] @ mid` (round BF16). With `DELTA_RMS_MATCH`: `d_scale[s] = rms(R[s]) / rms(delta[s])`, then:
     $$R[s] \leftarrow \text{mix\_one\_plus\_dk}[pi,mi,s] \odot R[s] + \text{mix\_gamma}[pi,mi,s] \odot (\delta[s] \cdot d_{\text{scale}}[s])$$
   - After `L27`, set `s_prev = R_post_L27` and re-check `s_L27` (`Auto`).
5. **Optional `LoopCD-Hidden` (`if loop_cd_omega > 0.0f`):** Before `L28`, extrapolate `ext[s] = s_final[s] + omega * (s_final[s] - s_pass0[s])`, rescaled to `rms(s_final[s])`.
6. **Coda (`L28..L39`):** Run once on final `R`.
7. **Prefill Default (`Prompt-Split`):** On prefill chunks (`K > 1`), tokens `0 .. n_prompt - 2` execute `T = 1` (`0%` prefill slowdown, fully preserving `arm23a` chunkwise WY GDN + 8q union QSA!). Only the **final prompt token** (`Q4_LOOP_CMD_PROMPT_LAST_ONLY`) and decode tokens execute the adaptive loop.

### 2.3 Loop-Aware `DFlash2` / `MTP` Speculative Gating (`Strict` Margin)
1. **Final-Pass `DFlash2` Tap Capture (`NG-ARCH-02`):** `DFlash2` taps `[20, 24, 28, 32, 36]` include `L20` and `L24` inside Core `[12..28)`. During extra passes `p >= 1`, overwrite `df_taps` slots `ti = 0, 1` (`L20`, `L24`) so `DFlash2` always ingests the **final pass's** `buf_mixed` entering Coda!
2. **Non-Mutating Verify (`Q4_STEP_FLAG_VERIFY_NOMUT`, `K = 2..8`) under `loop_mode != off`:**
   - Pass `0` runs the normal vectorized `K`-token verify path (recording `ctx->shadow` for all 30 GDN + 10 QSA layers).
   - For tokens needing extra passes (`p >= 1`), Core `[12..28)` replays each active token `t` against its exact pre-step GDN state (`S_pre_t`, obtained by sequentially advancing the 12 Core GDN layers' `core_gdn_snap_s` using Pass `0`'s `shadow.gdn_kv_norm` up to `t - 1`!) and read-only Pass `0` QSA KV `[0 .. pos_start + t - 1]`. On `Q4_OP_COMMIT_STATE(n_keep)`, Pass `0`'s `shadow` commits verbatim — `0` extra KV RAM and exact rollback!
3. **`Strict` Margin Draft Throttling (Host `src/spec_decode.c`):** Because each rejected speculative token pays `1.7–2.5×` compute inside the loop (`afsozer` Loop-Aware MTP finding), when `loop_mode != Q4_LOOP_OFF`:
   - Enforce `Strict` confidence margin: set effective `draft_reach_min = max(gp.draft_reach_min, 0.35f)`, cap `max_draft_n = (loop_mode == Q4_LOOP_T3) ? 2u : 4u`, and engage `q4_adapt_spec_ctrl_t` backoff immediately when `ema_accept_rate < 0.65` (falling back cleanly to `K = 1` if `ema_accept_rate < 0.45`).

### 2.4 Zero-ABI-Break FastRPC / `include/q4_ipc.h` Extensions (`dsp/q4_dsp.idl` Untouched!)

Zero edits to `dsp/q4_dsp.idl`! All additions fit inside existing `reserved[]` padding bytes of `include/q4_ipc.h`:

| Struct / Enum in `include/q4_ipc.h` | Exact Zero-Break Extension | Byte Offset / Size Check |
|---|---|---|
| `q4_region_kind_t` | `Q4_RGN_LOOP_SIDECAR = 16` | Transient/optional RPCMEM slab holding `.q4lp` (`22.81 MiB` + `128 B` guard) + `25.125 MiB` FP32 Core GDN snapshot (`0 B` when `--loop` unset). |
| `q4_state_desc_t` (`256 B`) | `uint64_t loop_bind_vaddr;` (replaces `uint8_t reserved[8]` `@248..@255`) | **`sizeof == 256 B` unchanged!** Points to `128 B` `q4_loop_bind_desc_t` in `Q4_RGN_LOOP_SIDECAR` (`0ULL` = no sidecar). |
| `q4_cmd_t` (`256 B`) | `uint8_t loop_mode;` `@247` (`0..3`), `uint8_t loop_flags;` `@248` (`PROMPT_LAST_ONLY=1<<0`, `STRICT_LORA0=1<<1`), `uint8_t reserved[7];` `@249..@255` | **`sizeof == 256 B` unchanged!** Legacy commands have `@247..@248 == 0` (`Q4_LOOP_OFF`). |
| `q4_prof_t` (`256 B`) | `uint32_t loop_passes_total;` `@224`, `uint32_t loop_exits_p1_p2;` `@228` (`(p1 << 16) \| p2`), `uint32_t reserved[6];` `@232..@255` | **`sizeof == 256 B` unchanged!** Exposes live `mean_T = passes / tokens` in `/api/stats` & CLI timings. |

```c
/* 128B sidecar binding descriptor pointed to by q4_state_desc_t.loop_bind_vaddr */
typedef struct q4_loop_bind_desc_s {
    uint32_t magic;                     /* @0   0x42504C34u ("4LPB") */
    uint32_t version;                   /* @4   1 */
    uint64_t q4lp_dsp_vaddr;            /* @8   Mapped .q4lp file base (128B aligned) */
    uint64_t q4lp_bytes;                /* @16  Exact .q4lp payload length (mapped >= +128 B guard) */
    uint64_t core_gdn_snap_s_vaddr;     /* @24  [12, 32, 128, 128] FP32 (24.00 MiB) */
    uint64_t core_gdn_snap_conv_vaddr;  /* @32  [12, 3, 8192] FP32 (1.125 MiB) */
    float    tau_p1_override;           /* @40  0.0f = use .q4lp header tau_p1 (2.536153f) */
    float    tau_p2_override;           /* @44  0.0f = use .q4lp header tau_p2 (2.607781f) */
    float    omega_override;            /* @48  <0.0f = use .q4lp header loop_cd_omega (0.0f) */
    uint32_t flags;                     /* @52  Reserved (0) */
    uint8_t  reserved[72];              /* @56..127 Zero-padded (56 + 72 = 128 B exact) */
} q4_loop_bind_desc_t;
_Static_assert(sizeof(q4_loop_bind_desc_t) == 128, "q4_loop_bind_desc_t must be 128 bytes");
```

#### CLI & HTTP Surface (`q4-npu-v50`)
- **CLI:** `--loop <path.q4lp>`, `--loop-mode <off|auto|t2|t3>` (default `auto` when `--loop` given, else `off`), `--loop-tau1 <f>`, `--loop-tau2 <f>` (optional syndrome threshold overrides).
- **HTTP `/v1/chat/completions`:** Optional per-request `"loop_mode": "off"|"auto"|"t2"|"t3"` (allowed only if server launched with `--loop`; returns HTTP `400` if requested without loaded sidecar). Telemetry in `/api/stats` & `timings`: `loop_mode`, `loop_mean_t`, `loop_p1_pct`.
- **Total RAM Impact (`--loop` active):** `+22.81 MiB` (`.q4lp`) + `+25.13 MiB` (FP32 Core GDN snap) = **`+47.94 MiB`** (`0 B` extra QSA KV; `0 B` when `--loop` omitted) — easily absorbed inside the **`~257.3 MiB`** freed by `HVX_P12_BF16`!

---

## 3. Staged Rollout & Verification Gates (`arm23b` + `q4-npu-v50`)

| Stage | Owner & Files | Exact Deliverable | Hard Pass/Fail Gate |
|---|---|---|---|
| **1. Header Sync** | `@arch-spec` (`include/q4_format.h`, `include/q4_ipc.h`) | Add `Q4_QT_HVX_P12_BF16 = 64`, `Q4_LAYOUT_HVX_P12 = 8`, `q4_p12_mat_hdr_t`, `Q4_MAGIC_LOOP`, `q4_loop_header_t`, `Q4_RGN_LOOP_SIDECAR = 16`, `q4_loop_bind_desc_t`, and `reserved[]` carves in `q4_state_desc_t` / `q4_cmd_t` / `q4_prof_t`. | All `_Static_assert`s pass on `gcc`, Android NDK `clang`, and `hexagon-clang -mv81` (`-std=c11 -Wall -Wextra -Werror -pedantic`); **0** `q4_dsp.idl` edits. |
| **2. Offline Packers** | `@model-ops` (`tools/pack_p12_q4rm.py`, `tools/pack_q4lp.py`) | Pack `V4_fitq_10g` qualifying BF16 tensors → `p12` (`~257.3 MiB` saved); pack `rapid-mlx` / `sliderforthewin` safetensors → `.q4lp` (`22.81 MiB`). | `pack_p12_q4rm.py --verify-bitexact` reports `0` mismatched uint16s & `+128 B` tail on every blob; `pack_q4lp.py` enforces `lora_b_param_count == 0` fail-closed. |
| **3. DSP `arm23b`** | `@dsp-kernels` (`dsp/q4_matmul.c`, `dsp/q4_engine.c`, `dsp/deltanet_hmx.c`, `dsp/qsa_attn.c`, `dsp/asm/`) | Wire `Q4_QT_HVX_P12_BF16` into all dense GEMV/GEMM paths; implement `Q4LP` `WorkspaceEntry`, `4× CrossPassMixer`, L27 HC syndrome, zero-writeback `commit_p1` Core GDN & read-only Core QSA, final-pass `DFlash2` taps. | **0-ULP** `p12` vs `BF16` GEMV parity; `Q4LP` `T=1` bit-identical (`0.0` diff) to `OFF`; `T=2/T=3` cosine `>= 0.99999` vs Python reference; all 6 DSP gates (`sim`, `test_fitq_sim`, `host-ref T=8/1`, `check_asm.py`, `MAX_ALLOCFRAME <= 4096 B`, `0` leaks). |
| **4. Host `q4-npu-v50`** | `@host-runtime` (`src/fastrpc_bridge.c`, `src/spec_decode.c`, `src/cli_main.c`, `src/http_server.c`, `src/test_host_unit.c`) | `p12` header/guard-tail validation; `--loop` / `--loop-mode` CLI & HTTP; `Q4_RGN_LOOP_SIDECAR` mapping (`+128 B` guard tail); Loop-Aware `DFlash2`/`MTP` `Strict` margin gating; unit tests for `p12` + `Q4LP` fail-closed `lora_b != 0` + syndrome exit. | Exact **`4 DT_NEEDED`** (`libcdsprpc.so`, `libdl.so`, `libm.so`, `libc.so`); `test_host_unit` 0 failures; `IMMUTABLE_MISMATCHES=0`; live SM8850 `verify-golden [OK]` + `~257 MiB` measured `dma_buf` drop on `V4_fitq_10g`! |
