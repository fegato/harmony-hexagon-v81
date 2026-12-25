<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Harmony Contributors -->

# Q4OCR001 Binary Container Specification (Waraqa v1 Bare-Metal OCR)

> **Attribution:** Packs **Waraqa v1** (`ieasybooks-org/waraqa`, Apache-2.0, derived from Ketab OCR) and **PaddleOCR PP-OCRv5 Mobile Det** (DBNet, Apache-2.0) into a single `mmap`-friendly, 64-byte-aligned binary container (`waraqa_v1_q8.q4ocr`) designed for bare-metal C11 + ARM64 `I8MM`/`SDOT`/`NEON` execution with zero ONNX Runtime dependency.

---

## 1. File Overview & Verified Reference Artifact

All multi-byte integers and IEEE-754 floats are **little-endian**. Every section and every tensor data/scale blob starts on a **64-byte boundary** (`offset % 64 == 0`), so `(const int8_t *)(mmap_base + desc->data_offset)` is directly aligned for ARM64 `NEON`/`SDOT`/`I8MM` vector loads with zero copies.

| Section | Offset (bytes) | Size (bytes) | Alignment | Description |
|---|---:|---:|---:|---|
| File Header | `0` | `256` | `64` | `q4ocr_header_t` (magic `"Q4OCR001"`, configs, directory offsets) |
| Alphabet Table | `256` | `1,264` (padded to `1,280`) | `64` | `uint32_t offsets[224]` + packed UTF-8 alphabet pool + NUL |
| Tensor Directory | `1,536` | `28,672` (`224 * 128`) | `64` | `q4ocr_tensor_desc_t[tensor_count]` |
| DBNet Op-Table | `30,208` | `6,528` (`102 * 64`) | `64` | `q4ocr_db_op_t[db_op_count]` (topological, 6-slot liveness) |
| Tensor Payloads | `36,736` | `13,461,504` | `64` | 64B-aligned `FP32` and `Q8_ROW` (`int8` + `fp32` scales) blobs |
| SHA-256 Trailer | `13,498,240` | `32` | `64` | Raw `SHA-256(file[0 .. total_file_bytes - 32))` |
| **Total File** | — | **`13,498,272` (`13.50 MB`)** | — | Full file SHA-256: `764b34cffdcbf8c542738409bee86b0568e49387a353e13feeae38615b514c7a` |

- **Trailer Integrity Check:** Verify `total_file_bytes == st_size`, `memcmp(hdr.magic, "Q4OCR001", 8) == 0`, `hdr.version == 1`, and if `hdr.flags & (1u << 2)`, verify `SHA-256(buf, total_file_bytes - 32) == buf + total_file_bytes - 32` (`ce408418603287b8a8e7649ee9b379d90eb3d6d74d9f47aa1dae4b753e45b076`).

---

## 2. Exact C11 Binary Structures (Zero Implicit Padding)

Every field below is naturally aligned; `_Static_assert` sizes match on ARM64, x86_64, Clang, GCC, and MSVC.

### 2.1 File Header (`q4ocr_header_t`, 256 bytes)

```c
#define Q4OCR_MAGIC           "Q4OCR001"
#define Q4OCR_VERSION         1u
#define Q4OCR_FLAG_HAS_READER  (1u << 0)
#define Q4OCR_FLAG_HAS_DBNET   (1u << 1)
#define Q4OCR_FLAG_HAS_SHA256  (1u << 2)
#define Q4OCR_FLAG_HAS_CHARLM6 (1u << 3) /* Optional Phase-2 CharLM6 trailer */

typedef struct {
    char     magic[8];          //   0: "Q4OCR001" (not NUL-terminated)
    uint32_t version;           //   8: 1
    uint32_t flags;             //  12: bitmask (0x7 for full Reader+DBNet+SHA256)
    uint64_t total_file_bytes;  //  16: exact file size including 32B SHA-256 trailer

    // Waraqa Reader configuration
    uint32_t line_height;       //  24: 64
    uint32_t max_width;         //  28: 2048
    uint32_t pad_right;         //  32: 16
    uint32_t d_model;           //  36: 384
    uint32_t n_heads;           //  40: 6 (head_dim = d_model / n_heads = 64)
    uint32_t n_layers;          //  44: 6
    uint32_t ffn_dim;           //  48: 1536
    uint32_t n_classes;         //  52: 224 (0 = CTC blank, 1..223 = alphabet[0..222])
    uint32_t pos_kernel;        //  56: 9 (depthwise Conv1d k=9, pad=4, groups=d_model)
    float    ln_eps;            //  60: 1e-5f

    // PP-OCRv5 DBNet configuration
    uint32_t db_long_side;      //  64: 960
    float    db_threshold;      //  68: 0.3f
    float    db_box_threshold;  //  72: 0.6f
    float    db_unclip_ratio;   //  76: 1.5f
    uint32_t db_min_size;       //  80: 3
    uint32_t db_max_candidates; //  84: 1000
    float    db_mean[3];        //  88: {0.485f, 0.456f, 0.406f}
    float    db_std[3];         // 100: {0.229f, 0.224f, 0.225f}
    uint32_t db_num_slots;      // 112: 6 (peak live activation buffers)
    uint32_t db_output_slot;    // 116: 0 (slot index holding final Sigmoid prob map)

    // Section directory (all offsets 64-byte aligned from file start)
    uint64_t alphabet_offset;   // 120: 256
    uint32_t alphabet_bytes;    // 128: exact byte length of alphabet section
    uint32_t alphabet_count;    // 132: 223 (== n_classes - 1)

    uint64_t tensors_offset;    // 136: 1536
    uint32_t tensor_count;      // 144: 224
    uint32_t reserved0;         // 148: 0

    uint64_t db_ops_offset;     // 152: 30208
    uint32_t db_op_count;       // 160: 102
    uint32_t reserved1;         // 164: 0

    uint64_t payload_offset;    // 168: 36736
    uint64_t payload_bytes;     // 176: 13461504

    char     model_version[32]; // 184: NUL-terminated UTF-8 ("waraqa-v1-q8row")
    uint64_t charlm6_offset;    // 216: 64B-aligned offset of Q4CLM601 trailer (0 if absent)
    uint64_t charlm6_bytes;     // 224: exact byte length of Q4CLM601 trailer (0 if absent)
    uint8_t  reserved2[24];     // 232: zero-filled
} q4ocr_header_t;               // 256 bytes exact
_Static_assert(sizeof(q4ocr_header_t) == 256, "q4ocr_header_t must be 256 bytes");
```

### 2.2 Alphabet Table (`alphabet_offset`)

- Starts with `uint32_t offsets[alphabet_count + 1]` (`224 * 4 = 896` bytes), followed immediately by `const char *pool` (packed UTF-8 glyphs, terminated with `0x00`).
- For CTC class `k` (`1 <= k < n_classes`):
  - `idx = k - 1`
  - `ptr = pool + offsets[idx]`
  - `len = offsets[idx + 1] - offsets[idx]` (1 to 3 UTF-8 bytes; class `0` is CTC blank).

### 2.3 Tensor Descriptor (`q4ocr_tensor_desc_t`, 128 bytes)

```c
enum q4ocr_dtype {
    Q4OCR_DTYPE_FP32   = 0,  // float32[shape] at data_offset, scale_offset == 0
    Q4OCR_DTYPE_Q8_ROW = 1,  // int8[M, K] at data_offset, float32[M] scales at scale_offset
};

typedef struct {
    char     name[64];       //   0: NUL-terminated canonical tensor name
    uint32_t dtype;          //  64: Q4OCR_DTYPE_FP32 (0) or Q4OCR_DTYPE_Q8_ROW (1)
    uint32_t ndim;           //  68: 1..4
    uint32_t shape[4];       //  72: dims[0..ndim-1], unused trailing dims == 1
    uint64_t data_offset;    //  88: 64B-aligned absolute file offset of weights/data
    uint64_t data_bytes;     //  96: logical byte size (FP32: numel*4, Q8_ROW: M*K)
    uint64_t scale_offset;   // 104: 64B-aligned absolute offset of float32[M] scales (0 if FP32)
    uint64_t scale_bytes;    // 112: M*4 if Q8_ROW, else 0
    uint32_t flags;          // 120: 0
    uint32_t reserved;       // 124: 0
} q4ocr_tensor_desc_t;       // 128 bytes exact
_Static_assert(sizeof(q4ocr_tensor_desc_t) == 128, "q4ocr_tensor_desc_t must be 128 bytes");
```

#### `Q8_ROW` Semantics & `I8MM`/`SDOT` Alignment Guarantee

- Symmetric per-output-channel (axis 0) quantization:
  - `M = shape[0]`, `K = shape[1] * shape[2] * shape[3]`
  - `scale[m] = max(|W[m, :]|) / 127.0f` (`1.0f` if row is all-zero; strictly positive & finite)
  - `q[m, k] = clamp(round(W[m, k] / scale[m]), -127, 127)` (`int8_t`, row-major `[M, K]`)
- **2D Linear weights** are pre-transposed to canonical `[out_features, in_features]` (`M = out`, `K = in`).
- **4D Conv2d weights** are stored `[C_out, C_in, kH, kW]` (`M = C_out`, `K = C_in * kH * kW`), matching `im2col` `[L, K] @ W^T` with zero runtime transpose.
- **Zero K-Tail Guarantee:** Every single one of all **56 `Q8_ROW` tensors** (`33` Reader + `23` DBNet) satisfies **`K % 8 == 0`** (`55/56` also satisfy `K % 16 == 0`; `K_max = 1536`), so ARM64 `smmla` (`2x8x2`) and `sdot` (`4x4`) kernels need zero K-tail fallback.
- **Dynamic Activation Quantization (`W8A8`):** Per input row/column `x[m, 0..K-1]`:
  `s_x[m] = max(|x[m, :]|) / 127.0f`, `q_x[m, k] = clamp(round(x[m, k] / s_x[m]), -127, 127)`, then
  `y[m, n] = (float)(dot_i32(q_x[m], q_w[n])) * (s_x[m] * scale[n]) + bias[n]`.

### 2.4 DBNet Bytecode Instruction (`q4ocr_db_op_t`, 64 bytes)

```c
enum q4ocr_db_opcode {
    Q4OCR_DB_CONV2D          = 1,  // Conv2d (groups=1 or depthwise groups=in_c) + optional fused act
    Q4OCR_DB_CONV_TRANSPOSE  = 2,  // ConvTranspose2d (k=2, s=2, pad=0, groups=1, FP32) + fused act
    Q4OCR_DB_GAP             = 3,  // GlobalAveragePool: (1, C, H, W) -> (1, C, 1, 1)
    Q4OCR_DB_MUL_CH          = 4,  // Channel broadcast multiply: out[c,y,x] = in0[c,y,x] * in1[c,0,0]
    Q4OCR_DB_ADD             = 5,  // Elementwise add: out = in0 + in1 (same C, H, W)
    Q4OCR_DB_RESIZE_NEAREST  = 6,  // Nearest-neighbor upsample by `scale` (2, 4, or 8; floor/asym)
    Q4OCR_DB_CONCAT          = 7,  // Channel concat of num_inputs (4) tensors with identical H, W
};

enum q4ocr_db_act {
    Q4OCR_ACT_NONE             = 0,
    Q4OCR_ACT_RELU             = 1,  // max(y, 0.0f)
    Q4OCR_ACT_SIGMOID          = 2,  // 1.0f / (1.0f + expf(-y))
    Q4OCR_ACT_HARDSIGMOID      = 3,  // clamp(y * act_p0 + act_p1, 0.0f, 1.0f)
    Q4OCR_ACT_HARDSWISH_AFFINE = 4,  // (y * clamp(y * (1.0f/6.0f) + 0.5f, 0.0f, 1.0f)) * act_p0 + act_p1
};

typedef struct {
    uint8_t  opcode;          //  0: q4ocr_db_opcode (1..7)
    uint8_t  act;             //  1: q4ocr_db_act (0..4)
    uint8_t  num_inputs;      //  2: active entries in in_slots[] (1..4)
    uint8_t  scale;           //  3: upsample factor for RESIZE_NEAREST (2, 4, 8), else 0
    uint16_t out_slot;        //  4: destination activation slot (guaranteed != any in_slot)
    uint16_t groups;          //  6: Conv2d groups (1 = standard, in_c = depthwise)
    uint16_t in_slots[4];     //  8: input activation slots (unused = 0xFFFF)
    int32_t  weight_idx;      // 16: tensor directory index of weight (-1 if none)
    int32_t  bias_idx;        // 20: tensor directory index of bias (-1 if none)
    uint16_t kh, kw, sh, sw;  // 24: kernel and stride (for CONV2D / CONV_TRANSPOSE)
    uint16_t pad_h, pad_w;    // 32: symmetric spatial padding
    uint16_t in_c, out_c;     // 36: input (in_slots[0]) and output channel counts
    float    act_p0;          // 40: HARDSIGMOID alpha or HARDSWISH_AFFINE post-scale a2
    float    act_p1;          // 44: HARDSIGMOID beta  or HARDSWISH_AFFINE post-bias  b2
    uint32_t free_mask;       // 48: bitmask of slots whose last consumer is this op
    uint32_t reserved[3];     // 52: zero-filled
} q4ocr_db_op_t;              // 64 bytes exact
_Static_assert(sizeof(q4ocr_db_op_t) == 64, "q4ocr_db_op_t must be 64 bytes");
```

### 2.5 Optional Phase-2 CharLM6 Binary Trailer (`Q4CLM601`, `src_ocr/q4_ocr_charlm.h`)

Strictly additive and opt-in (**default OFF** in runtime/CLI so existing `.q4ocr` packs and the `0.069%` CER greedy CTC path remain 100% bit-identical). May be embedded inside `Q4OCR001` before the 32B file SHA-256 via `Q4OCR_FLAG_HAS_CHARLM6` (`charlm6_offset`, `charlm6_bytes` in `q4ocr_header_t` bytes `216..231`, 100% backwards-compatible with v1 readers) or loaded as a standalone `.q4clm` sidecar (`--charlm-path`).

- **Fixed Header (`q4_ocr_charlm6_header_t`, `128 B`):** `magic = "Q4CLM601"`, `version = 1`, `flags` (`Q4_OCR_CHARLM6_FLAG_SHA256` mandatory, optional `Q4_OCR_CHARLM6_FLAG_BOS_PAD`), `total_bytes`, `order` (`1..6`), `vocab_size` (`1..1023`, `== n_classes - 1`), power-of-2 `table_cap` (`16..16M`), `num_entries < table_cap`, bounded `max_probe` (`1..64`), `hash_seed`, `logp_scale`, `log_backoff`, `unk_logp`, `default_alpha`, 64B-aligned `keys_offset` & `vals_offset`, `order_counts[6]`, `reserved[24]`.
- **Lossless 64-bit Key Packing:** `bits[63:60] = order (1..6; 0 = empty slot)`, `bits[10*i+9 : 10*i] = sym[i]` (`0 = BOS '^'`, `1..vocab_size` = CTC class IDs in visual order).
- **Quantized `int8_t` Log-Probs:** `log_p = (q == 127) ? 0.0f : -((float)(127 - (int32_t)q) * logp_scale)` (`<= 0.0f` for all 256 `int8_t` values).
- **Numeral Neutrality:** ASCII (`0..9`), Arabic-Indic (`U+0660..U+0669`), and Extended Arabic-Indic (`U+06F0..U+06F9`) classes are auto-marked LM-neutral (`-ln(10)` uniform, boundary-masked in context) so degraded invoice/table scans never swap numerals.
- **Integrity:** Mandatory 32-byte `SHA-256(trailer[0 .. total_bytes - 32))` at `[total_bytes - 32 .. total_bytes)` plus strict non-overlap, alignment, finiteness, and bounded-probe validation.

---

## 3. Waraqa Reader (`v1.onnx`) Tensor Manifest & Exact Forward Pass

All BatchNorms are pre-folded (including `stem.11` folded into `reader.stem.10.{w,b}`). Total: **96 tensors** (`33 Q8_ROW` + `63 FP32`, `11.97 MB`).

| Canonical Name | Shape | Dtype | Forward Op |
|---|---|---|---|
| `reader.stem.0.{w,b}` | `[32, 1, 3, 3]`, `[32]` | `FP32`, `FP32` | `Conv2d(s=2x2, p=1)` + `GELU` |
| `reader.stem.3.{w,b}` | `[64, 32, 3, 3]`, `[64]` | `Q8_ROW`, `FP32` | `Conv2d(s=1x1, p=1)` + `GELU` |
| `reader.stem.6.{w,b}` | `[96, 64, 3, 3]`, `[96]` | `Q8_ROW`, `FP32` | `Conv2d(s=2x2, p=1)` + `GELU` |
| `reader.stem.9.a0.{w,b}` | `[96, 96, 3, 3]`, `[96]` | `Q8_ROW`, `FP32` | `Res(96)` Conv1 `(s=1, p=1)` + `GELU` |
| `reader.stem.9.a3.{w,b}` | `[96, 96, 3, 3]`, `[96]` | `Q8_ROW`, `FP32` | `Res(96)` Conv2 `(s=1, p=1)` -> `GELU(x + r)` |
| `reader.stem.10.{w,b}` | `[128, 96, 3, 3]`, `[128]` | `Q8_ROW`, `FP32` | `Conv2d(s=2x1, p=1)` (BN folded) + `GELU` |
| `reader.stem.13.a0.{w,b}` | `[128, 128, 3, 3]`, `[128]` | `Q8_ROW`, `FP32` | `Res(128)` Conv1 `(s=1, p=1)` + `GELU` |
| `reader.stem.13.a3.{w,b}` | `[128, 128, 3, 3]`, `[128]` | `Q8_ROW`, `FP32` | `Res(128)` Conv2 `(s=1, p=1)` -> `GELU(x + r)` |
| `reader.proj.{w,b}` | `[384, 1024]`, `[384]` | `Q8_ROW`, `FP32` | Permute `(B,128,8,T)->(B,T,1024)` + `Linear` |
| `reader.pos.{w,b}` | `[384, 1, 9]`, `[384]` | `FP32`, `FP32` | `z = z + DepthwiseConv1d(z, k=9, p=4, g=384)` |
| `reader.enc.{0..5}.norm1.{w,b}` | `[384]`, `[384]` | `FP32`, `FP32` | Pre-LN (`eps = 1e-5f`) |
| `reader.enc.{0..5}.in_proj.{w,b}` | `[1152, 384]`, `[1152]` | `Q8_ROW`, `FP32` | Fused `[Q; K; V]` (`6` heads × `64`, scale `1/8`, pad mask `t >= lengths[b]`) |
| `reader.enc.{0..5}.out_proj.{w,b}` | `[384, 384]`, `[384]` | `Q8_ROW`, `FP32` | Attention output projection + residual add |
| `reader.enc.{0..5}.norm2.{w,b}` | `[384]`, `[384]` | `FP32`, `FP32` | Pre-LN (`eps = 1e-5f`) |
| `reader.enc.{0..5}.lin1.{w,b}` | `[1536, 384]`, `[1536]` | `Q8_ROW`, `FP32` | FFN up + `GELU` |
| `reader.enc.{0..5}.lin2.{w,b}` | `[384, 1536]`, `[384]` | `Q8_ROW`, `FP32` | FFN down + residual add |
| `reader.norm.{w,b}` | `[384]`, `[384]` | `FP32`, `FP32` | Final LayerNorm (`eps = 1e-5f`) |
| `reader.head.{w,b}` | `[224, 384]`, `[224]` | `Q8_ROW`, `FP32` | CTC logits -> `LogSoftmax(axis=-1)` |

- **Exact GELU:** `0.5f * x * (1.0f + erff(x * 0.70710678f))` (matches PyTorch `F.gelu` exact `erf`).
- **Input Encoding:** Grayscale ink in `[0, 1]` (`ink = 1.0f - gray / 255.0f`), resized to `H = 64` (`W_valid = clamp(round(w * 64 / h), 8, 2048)`), right-padded with `0.0f` to `W_pad = round_up(W_valid + 16, 4)`. Valid CTC steps: `lengths[b] = min(T, (W_valid + 3) / 4)`.
- **CTC Decode & BiDi:** Collapse repeated non-zero argmax IDs, drop blank (`0`), map `k -> alphabet[k - 1]`, strip edges, apply `bidi.py` `logical_from_visual` for logical Arabic Unicode order.

---

## 4. PP-OCRv5 DBNet (`lines.onnx`) Compilation & Execution

- **Graph Folding:** All `192` `Identity` nodes, all `3` `BatchNormalization` layers (including `ConvTranspose` axis-1 BN folding), all Conv biases, and all PP-LCNetV3 pre-activation scalar `learnable_affine_block` Mul/Add chains are mathematically folded into the Conv weights & biases. Post-HardSwish scalar affine blocks execute in-register via `Q4OCR_ACT_HARDSWISH_AFFINE(act_p0, act_p1)`.
- **Compact Op-Table (`102` ops total):** `62 CONV2D`, `2 CONV_TRANSPOSE`, `10 GAP`, `10 MUL_CH`, `11 ADD`, `6 RESIZE_NEAREST`, `1 CONCAT` (`128` DBNet tensors: `23 Q8_ROW` + `105 FP32`, `1.49 MB`).
- **Static 6-Slot Liveness:** Write preprocessed input `(1, 3, rh, rw)` (`rh, rw` multiples of `32`, long side `<= 960`, `(gray/255 - mean) / std`) into `slots[0]`, execute `db_ops[0 .. 101]` sequentially (freeing/recycling any slot bit set in `op.free_mask`), and read the `(1, 1, rh, rw)` probability map from `slots[hdr.db_output_slot]`.
- **Unclip Postprocessing:** Threshold `prob > 0.3f`, extract connected-component minimum-area boxes (`short_side >= 3`, polygon mean prob `>= 0.6f`), expand oriented box width & height by `2 * (area * 1.5f / perimeter)`, filter `short_side >= 5`, rescale to page pixels, order RTL/columns per `order.rs`.

---

## 5. Golden Verification Expectations (`arabic_page.png`)

Full machine-readable golden vectors live in [`out/arabic_page_golden.json`](out/arabic_page_golden.json).

- **Fixture:** `arabic_page.png` (`640 x 220`, grayscale, SHA-256 `03cdfcf006c5df776276fe5ea65ee5f7234abfc38877d56fd224c6f00a65d1a8`).
- **DBNet Parity vs Raw FP32 `lines.onnx`:**
  - `W8A32`: `cos_prob = 0.996335`, `mask_iou = 0.988188`, boxes `[[168, 42, 472, 100], [133, 125, 505, 171]]`
  - `W8A8`: `cos_prob = 0.995680`, `mask_iou = 0.985050`, boxes `[[168, 42, 472, 100], [132, 125, 505, 171]]`
  - FP32 reference boxes: `[[168, 42, 472, 100], [132, 126, 505, 170]]` (within `<= 1 px`!)
- **Reader Parity vs FP32 `v1.onnx` (`CER = 0.00%` on both `W8A32` and `W8A8`!):**
  - **Line 0** (`crop_box = [156, 33, 484, 109]`, `W_valid = 276`, `T = 69`):
    - Logical Arabic: `بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ` (full tashkeel preserved!)
    - `W8A32`: `cos_logits = 0.999986`, `cos_logprobs = 0.999997`, `conf = 0.999500`, `logits_sha256 = 405982d2079178a398ceade3177be583c0da51f7728912c22e8620f8acf15155`
    - `W8A8`: `cos_logits = 0.999941`, `cos_logprobs = 0.999981`, `conf = 0.999522`, `logits_sha256 = 331148680f555891a86f850600f259d2febdf3c1d270e21dc04d5f3a43449810`
  - **Line 1** (`crop_box = [124, 118, 514, 178]`, `W_valid = 416`, `T = 104`):
    - Logical Arabic: `اللغة العربية لغة جميلة وغنية.`
    - `W8A32`: `cos_logits = 0.999992`, `cos_logprobs = 0.999997`, `conf = 0.999943`, `logits_sha256 = f450fa0f8d9f495941b60b36ef1ed4f9701a230c1384edbf8e756a13b20e60de`
    - `W8A8`: `cos_logits = 0.999964`, `cos_logprobs = 0.999989`, `conf = 0.999947`, `logits_sha256 = a1aa27e5d0cf7012463f5d379bd7b138a8ddc08f7de71b0a9d34dafedbe3905a`
  - **Bilinear (`INTER_LINEAR`) Resize Check:** Also verified `CER = 0.00%` (`conf = 0.99952 / 0.99986`) under `W8A8`.
- **Edge Cases Verified:** Blank white page (`320 x 480`) -> `0` boxes; 90° CW rotated `arabic_page.png` -> `2` vertical boxes (`h > w`) triggering 90° auto-orientation.
