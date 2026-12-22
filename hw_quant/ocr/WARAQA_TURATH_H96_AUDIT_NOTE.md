<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Harmony Contributors -->

# EG-B6 Verbatim Hugging Face Audit: `Manny8777/waraqa-turath-h96` Classical Arabic OCR Pro Pack

**Audit Date:** `2026-12-21` (Live read-only Hugging Face API, `config.json`, `README.md`, `human_gt_leaderboard.json`, `waraqa_v1_hf7_comparison.json`, safetensors header range read, and companion GitHub `Manny8777/waraqa-turath-h96` `LICENSE`, `src/`, `train/train_turath_h96.py`; zero multi-GB downloads)  
**Target Audited:** **`Manny8777/waraqa-turath-h96`** (`sha: cd407b46407c6b05a049a2756741f371dce5354b`, `lastModified: 2026-12-18T13:57:57Z`)

---

## 1. License & Provenance (100% Clean)

| Field | Verified Value |
| :--- | :--- |
| **Hugging Face Repo** | `Manny8777/waraqa-turath-h96` (`revision cd407b46407c6b05a049a2756741f371dce5354b`) |
| **GitHub Repo** | `https://github.com/Manny8777/waraqa-turath-h96` (`LICENSE`: full standard `Apache-2.0`, `11,363 B`) |
| **Verified License** | **`Apache-2.0`** (card `license: apache-2.0`, `config.json`: `"license": "Apache-2.0"`, base: `ieasybooks-org/waraqa` `Apache-2.0`) |
| **Files in HF Tree** | `waraqa-turath-h96.onnx` (`67,213,910 B`, FP16), `waraqa-turath-h96-fp32.onnx` (`133,225,981 B`, FP32), `waraqa-turath-h96-fp32.safetensors` (`132,339,944 B`, `176` F32 tensors), `turath_char_lm6.pkl.gz` (`7,834,841 B`), `config.json` (`534 B`), `human_gt_leaderboard.json` (`7,061 B`), `waraqa_v1_hf7_comparison.json` (`33,383 B`) |

---

## 2. Verbatim Architecture, Tensor Shapes & Exact `Q4OCR001` Size Estimate

Verified directly from `config.json` and the `waraqa-turath-h96-fp32.safetensors` header (`176` F32 tensors, **`33,080,328` total parameters**; `__metadata__`: `version = "v4-turath-h96"`, `line_height = 96`, `max_width = 3072`, `alphabet` length = `223` + blank `0` = `224` classes):

| Component | `Waraqa v1` (Day-1 Default) | **`waraqa-turath-h96` (Pro Pack)** | `Q4OCR001` Quant & Alignment Check |
| :--- | :---: | :---: | :--- |
| **Input Height / Max Width / Pad** | `H = 64`, `W_max = 2048`, `pad_right = 16` | **`H = 96`**, **`W_max = 3072`**, `pad_right = 16` | `H % 8 == 0` (`96 / 8 = 12`) — **PASS** |
| **8-Conv ResNet Stem (`stem.0..13`)** | `[32, 64, 96, 96, 96, 128, 128, 128]` (`3x3`) | **IDENTICAL** `[32, 64, 96, 96, 96, 128, 128, 128]` (`3x3`) + `8` stem BNs | `stem.0` `FP32`; `stem.{3..13}` `Q8_ROW` (`K ∈ {288,576,864,1152}`, all `% 32 == 0`) — **PASS** |
| **Height-Collapse Projection (`proj`)** | `[384, 1024]` (`128 * (64/8) = 1024`) | **`[512, 1536]`** (`128 * (96/8) = 1536`) | `Q8_ROW`, `K = 1536 % 128 == 0` — **PASS** |
| **Positional Depthwise Conv1d (`pos`)** | `[384, 1, 9]` (`k=9, pad=4, groups=384`) | **`[512, 1, 9]`** (`k=9, pad=4, groups=512`) | `FP32`, `pos_kernel = 9` — **PASS** |
| **Transformer Encoder (`enc.layers`)** | `6` layers (`d=384, 6H, hd=64, FFN=1536`) | **`10` layers (`d=512, 8H, hd=64, FFN=2048`)** | `Q8_ROW` (`in_proj [1536,512]`, `out_proj [512,512]`, `lin1 [2048,512]`, `lin2 [512,2048]`, all `K % 128 == 0`), LN `FP32` — **PASS** |
| **Final Norm & CTC Head (`head`)** | `norm [384]`, `head [224, 384]` | `norm [512]`, **`head [224, 512]`** | `head`: `Q8_ROW` (`K = 512 % 128 == 0`) — **PASS** |
| **Alphabet (`223` glyphs + blank `0`)** | `ieasybooks-org/waraqa` `DEFAULT_ALPHABET` (`223`) | **IDENTICAL `223`-glyph `DEFAULT_ALPHABET`** | `n_classes = 224`, `alphabet_count = 223` — **PASS** |
| **Packed `.q4ocr` Size (with DBNet)** | `13.50 MB` (`13,498,272 B`) | **`~35.0 MB` (`~33.4 MiB`)**: `31.66 MiB` Reader `Q8_ROW` (`33,003,520 B` int8 + `190,208 B` scales) + `0.28 MiB` Reader `FP32` (`297,984 B`) + `1.49 MB` DBNet | Fits easily in `< 50 MB` mobile RSS! |

---

## 3. Compatibility Audit Against Existing Harmony `src_ocr/`, `dsp_img/`, & `hw_quant/ocr/`

1. **`Q4OCR001` Binary Format (`hw_quant/ocr/SPEC_Q4OCR_V1.md`):** **100% DROP-IN COMPATIBLE (`0` binary header changes).** All dimensions (`line_height=96`, `max_width=3072`, `d_model=512`, `n_heads=8`, `n_layers=10`, `ffn_dim=2048`, `n_classes=224`, `pos_kernel=9`) are already parameterized fields in `q4ocr_header_t` (`256 B`).
2. **Offline Packer (`hw_quant/ocr/pack_waraqa_q4ocr.py`):** **ALREADY SUPPORTS `--arch waraqa-turath-h96` AND `--arch auto`!**
   - `ARCH_PRESETS["waraqa-turath-h96"]` (`pack_waraqa_q4ocr.py:114-124`) is already wired and unit-tested (`test_waraqa_turath_h96_arch_pack_and_parity`), accepting `waraqa-turath-h96-fp32.onnx` (recommended to avoid double FP16->INT8 rounding) or `waraqa-turath-h96.onnx`, folding all `8` stem BNs into `reader.stem.*.w/.b`, verifying `proj.shape == (512, 1536)`, and emitting `waraqa_turath_h96_q8.q4ocr`.
   - *Minor optional gap:* `pack_waraqa_q4ocr.py` reads `.onnx` directly; reading `.safetensors` directly is not implemented (unnecessary since `waraqa-turath-h96-fp32.onnx` is published alongside it).
3. **ARM64 CPU Engine (`src_ocr/q4_ocr_engine.c`):** **100% DROP-IN COMPATIBLE FOR GREEDY CTC (`0` C edits needed!).**
   - Verified verbatim: `fdim = 128u * (H / 8u) = 1536` (`L1246`), `hd = D / nh = 64` (hits the fast NEON `hd == 64` unrolled MHA path at `L1122`!), `n_layers = 10` dynamically bound (`L556`), all `49` `Q8_ROW` matrices satisfy `K % 16 == 0` -> zero K-tail fallback in `q4ocr_gemm_i8_smmla_aarch64` / `sdot`!
4. **Hexagon v81 HMX Reader (`src_ocr/q4_ocr_dsp.c` & `dsp_img/img_ocr_reader.c`):** **100% DROP-IN COMPATIBLE (`0` DSP edits needed!).**
   - Every compatibility guard in `ocr_model_dsp_compatible()` (`src_ocr/q4_ocr_dsp.c:432-448`) and `q4_img_ocr_reader_run()` (`dsp_img/img_ocr_reader.c:833-868`) passes verbatim: `line_height=96` (`>= 8, %8==0`), `d_model=512` (`%128==0`), `n_heads=8` (`hd=64 ∈ {64,128}`), `n_layers=10 <= Q4_IMG_OCR_MAX_LAYERS (16)` (`dsp_img/q4_img_ocr.h:27`), `ffn_dim=2048` (`%64==0`), `stem_c` invariant `sc[4]==sc[2] && sc[7]==sc[5]` holds.
   - *Rule-2 scratch accounting:* Per-line scratch increases ~`1.5x` at `H=96, d=512, W_pad <= 3072`; `q4_ocr_plan_width_buckets()` (`Q4_OCR_DSP_MAX_SCRATCH_BYTES = 24 MiB`) automatically shrinks batch size `B` per bucket to stay strictly within `24 MiB`.
5. **CharLM6 Decoder (`turath_char_lm6.pkl.gz`, `7,834,841 B`) — NOT YET IMPLEMENTED IN `src_ocr/`:**
   - `src_ocr/q4_ocr_engine.c:1172` (`ctc_decode_one`) currently implements greedy CTC argmax only (`0` beam search or CharLM6 hooks in `src_ocr/` or `pack_waraqa_q4ocr.py`).
   - Verified verbatim from `train/train_turath_h96.py:65-102`: `turath_char_lm6.pkl.gz` is a gzipped **Python pickle** dictionary:
     `{"order": 6, "log_backoff": math.log(0.4), "vocab_size": 223, "counts": list[dict[str, dict[str, int]]], "totals": list[dict[str, int]]}`, trained on visual-order `^`-padded lines with frequency pruning (`min_tot = 1` for `k<=2`, `2` for `k<=4`, `3` for `k==5`). Inference runs confidence-gated CTC prefix beam search (`beam_alpha = 0.09`, triggered ONLY when `mean_conf < 0.96` or `min_conf < 0.78`).

---

## 4. Benchmarks, Domain Specialization Caveat & Packer Blueprint

### 4.1 Verbatim Benchmarks (`human_gt_leaderboard.json` & `README.md`)
- **Classical Heritage / Full-Tashkeel (`65` unseen human-verified pages + `Gold-24`):**
  - `seemorg_general_25`: `strict_cer 5.12%`, `base_cer 0.88%` (vs stock `Waraqa v1`: `9.73%` / `5.54%`)
  - `seemorg_tashkeel_20`: `strict_cer 4.54%`, `base_cer 0.57%` (vs stock `Waraqa v1`: `10.37%` / `7.64%`)
  - `freococo_alghayah_20`: `strict_cer 1.65%`, `base_cer 0.18%` (vs stock `Waraqa v1`: `1.45%` / `0.18%`)
  - `gold24` scholarly 1-dot audit: **`23 / 24` (`95.8%`)** vs stock `Waraqa v1` **`12 / 24` (`50.0%`)**
  - Pooled `65p` (`+LM6 +FramedLayout`): **`4.05%` strict / `0.60%` base** (vs stock `v1` `7.81% / 4.62%`).
- **Domain Specialization Tradeoff (`waraqa_v1_hf7_comparison.json` — Must NOT Replace Stock `v1` Globally!):**
  - On modern slides & modern news, `waraqa-turath-h96` has HIGHER error than stock `v1`: `ISI-PPT` `5.03%` vs `1.92%`, `ArabicOCR` `0.92%` vs `0.04%`, `Hindawi Blind` `2.14%` vs `0.94%`, `KITAB-PDF` `9.87%` vs `8.80%`.
  - **Product Strategy:** Keep `13.5 MB` `waraqa_v1_q8.q4ocr` as Day-1 general Arabic OCR default; ship **`~35.0 MB` `waraqa_turath_h96_q8.q4ocr`** as the opt-in **Classical / Turath / Full-Tashkeel Pro Pack**!

### 4.2 Packer & Optional Bare-Metal CharLM6 Blueprint
1. **Immediate Phase-1 Pro Pack (`0` Engine Edits, Greedy CTC):**
   ```bash
   python3 hw_quant/ocr/pack_waraqa_q4ocr.py \
       --arch waraqa-turath-h96 \
       --reader waraqa-turath-h96-fp32.onnx \
       --dbnet lines.onnx \
       --out waraqa_turath_h96_q8.q4ocr
   ```
   - Verify `W8A8` vs `FP32` ONNX parity (`cos_logits >= 0.9999`, `CER delta <= 0.05 pp`) on real classical Arabic / heavy-tashkeel page crops before shipping!
   - *Preprocessing invariant:* Keep Harmony's existing 8-bit grayscale resize (`ink = 1 - gray/255`); **never** apply 1-bit Otsu/Sauvola binarization (destroys faint hamzas/nuqat).
2. **Optional Phase-2 Bare-Metal `Q4CLM001` CharLM6 Sidecar / Trailer (Zero Pickle!):**
   - Never load Python `.pkl.gz` in C11. Add an offline compiler (`pack_charlm6_bin.py`) converting `turath_char_lm6.pkl.gz` into a flat `64 B`-aligned sorted `uint64` hash-key + `int16` Q8.8 log-prob table (`~2.5–3.5 MB`, `O(log N)` binary search or compact open-addressed table, `0` heap allocs via `mmap`), attached via optional `Q4OCR_FLAG_HAS_CHARLM6 = (1u << 3)` using 16 bytes of `q4ocr_header_t.reserved2[40]` (100% backwards-compatible with `Q4OCR001` v1 readers!).
   - Gate CTC prefix beam search (`beam_width = 8`, `beam_alpha = 0.09`) strictly on lines with `mean_conf < 0.96f || min_conf < 0.78f` so high-confidence lines retain `0 ms` overhead.
