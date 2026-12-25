<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony `v3.0.0` Official Intelligence & Quality Benchmark Reproduction Suite

This directory provides exact, self-contained scripts to reproduce every side-by-side **Original Upstream vs. Shipped Harmony Hardware-Quantized Pack** intelligence, Arabic language, voice ASR/TTS, Arabic OCR, Vision, and Reflex benchmark published on [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81).

## Core Principle & Evaluation Backend Transparency

Each track explicitly distinguishes between end-to-end compiled C11 inference and weight-dequantization parity evaluation:

| Track | Shipped Pack(s) | Evaluation Backend | Scope Note |
| :--- | :--- | :--- | :--- |
| **Core 35B LLM** (`eval_qwen4_lm_eval.py`, `verify_q4rm_kl_gate.py`) | `.q4rm`, `.q4e2` | **Host C11 `libq4_dequant.so` weight dequant** (`dsp/q4_dequant_ref.c`, `dsp/q4_iq_tables.c`, `hw_quant/v4/fitq_ref.h`, `hw_quant/engram/engram_page4k_ref.h`) evaluated inside PyTorch FP16 `Qwen4ExpArch` | Validates exact C11 weight decoding; does not exercise on-device `K8V4_G64` KV quantization, `W2_LMHEAD`, or HVX/HMX INT8 activation quantization |
| **Voice ASR / TTS** (`eval_fleurs_asr.py`, `eval_audar_tts.py`) | `.q4aud` | **End-to-end compiled C11 `src_audio/build/q4-audio-host`** | Full C11 inference pipeline |
| **Arabic OCR** (`eval_waraqa_ocr.py`) | `.q4ocr` | **End-to-end compiled C11 `src_ocr/build/q4-ocr-cpu`** | Full C11 inference pipeline |
| **Vision 27L ViT** (`eval_vision_q4v.py`) | `.q4v` | **Python NumPy dequantized weights** (`tools/pack_vision.py`, default `merger_act=erf` matching C11 `dsp/vision_vit.c`) | Validates `.q4v` container weight parity; does not invoke C11 `dsp/vision_vit.c` |
| **Tier-0 Reflex 0.8B** (`eval_reflex_lm_eval.py`) | `.q4rf` | **Python dequantized weights** (`pack_qwen35_q4rf.dequantize_q4rf_tensor`) injected into FP32 PyTorch `AutoModelForCausalLM` | Validates `.q4rf` weight + pruned-vocab parity; does not invoke C11 `src_reflex/q4_reflex_engine.c` |

## 1. Compile the Exact Host C11 Dequantization Bridge (FITQ 1.0 + FITQ 2.0)

Run from the repository root (`midhatn/harmony-hexagon-v81`):

```bash
gcc -std=c11 -O2 -fopenmp -shared -fPIC -Wall -Wextra -Werror \
  -Iinclude -Idsp -Ihw_quant/v4 -Ihw_quant/engram \
  tools/hf_intelligence_eval/q4_dequant_bridge.c \
  dsp/q4_dequant_ref.c \
  dsp/q4_iq_tables.c \
  -lm -o tools/hf_intelligence_eval/libq4_dequant.so
```

`q4_dequant_bridge.c` supports both shipped FITQ 1.0 (`FTQ1`: `t2..t4`, FP16 `s_row`) and
all 15 unified FITQ 2.0 codes (`fq0p5..fq6`, `FTQ2` / `input_major` safetensors, FP32 `s_row`,
FP64 Hadamard unrotation, `packedrow`, `plain8`, and normative block-128 dynamic `A8`
ties-to-even + `1e-8` floor quantization).

### Verify FITQ 2.0 Bridge 0-ULP Parity & Unit Tests

```bash
# C11 standalone unit test (0-ULP across all 15 codes, 4 short rings, A8 ties, FTQ1/FTQ2)
gcc -std=c11 -O2 -Wall -Wextra -Werror \
  -Iinclude -Idsp -Ihw_quant/v4 -Ihw_quant/engram \
  tools/hf_intelligence_eval/test_fitq2_bridge_c11.c \
  tools/hf_intelligence_eval/q4_dequant_bridge.c \
  dsp/q4_dequant_ref.c \
  dsp/q4_iq_tables.c \
  -lm -o /tmp/test_fitq2_bridge_c11 && /tmp/test_fitq2_bridge_c11

# Python unittest suite (exact check_spec_20.py vectors, Container v2 reader, 3-way charts)
python3 -B -m unittest tools/hf_intelligence_eval/test_fitq2_eval_bridge.py -v
```

## 2. Core LLM (`Qwen/Qwen4-35B-A3B` vs. `Harmony V6-B .q4rm + .q4e2`)

Uses official EleutherAI [`lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness) (`lm_eval >= 0.4.9`):

```bash
# Quick 12-sequence bilingual KL gate (8 en_eval + 4 ar_msa_gulf)
OMP_NUM_THREADS=32 python3 tools/hf_intelligence_eval/verify_q4rm_kl_gate.py \
  --hf-dir /path/to/Qwen4-35B-A3B \
  --q4rm /path/to/Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm \
  --q4e2 /path/to/engram_page4k_q4.q4e2 \
  --fitq-repo /path/to/fitq-ac \
  --out results/v6b_q4rm_q4e2_kl_gate.json

# Untouched upstream Qwen/Qwen4-35B-A3B (FP16)
OMP_NUM_THREADS=32 python3 tools/hf_intelligence_eval/eval_qwen4_lm_eval.py \
  --mode original \
  --hf-dir /path/to/Qwen4-35B-A3B \
  --fitq-repo /path/to/fitq-ac \
  --tasks arc_challenge,winogrande,truthfulqa_mc2,include_base_44_arabic,arabic_mt_arc_challenge,arabic_leaderboard_alghafa_meta_ar_msa,arabic_leaderboard_alghafa_meta_ar_dialects,wikitext \
  --out results/qwen4_original_phase1.json

# Exact shipped Harmony V6-B (.q4rm + .q4e2) decoded via libq4_dequant.so
OMP_NUM_THREADS=32 python3 tools/hf_intelligence_eval/eval_qwen4_lm_eval.py \
  --mode harmony \
  --hf-dir /path/to/Qwen4-35B-A3B \
  --q4rm /path/to/Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm \
  --q4e2 /path/to/engram_page4k_q4.q4e2 \
  --fitq-repo /path/to/fitq-ac \
  --tasks arc_challenge,winogrande,truthfulqa_mc2,include_base_44_arabic,arabic_mt_arc_challenge,arabic_leaderboard_alghafa_meta_ar_msa,arabic_leaderboard_alghafa_meta_ar_dialects,wikitext \
  --out results/qwen4_harmony_phase1.json

# Full 57-subject MMLU + 57-subject Arabic-MMLU (--limit 50 = 2,850 Qs each)
OMP_NUM_THREADS=32 python3 tools/hf_intelligence_eval/eval_qwen4_lm_eval.py \
  --mode harmony \
  --hf-dir /path/to/Qwen4-35B-A3B \
  --q4rm /path/to/Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm \
  --q4e2 /path/to/engram_page4k_q4.q4e2 \
  --fitq-repo /path/to/fitq-ac \
  --tasks mmlu,arabic_leaderboard_arabic_mmlu --limit 50 \
  --out results/qwen4_harmony_phase2.json
```

## 3. Multimodal Tracks (Voice ASR/TTS, Arabic OCR, Vision, Tier-0 Reflex)

* **Voice ASR (EN + AR `google/fleurs` test splits):** Build `src_audio/build/q4-audio-host` and run `--asr cohere_transcribe_2_{nano,2b}_q4q8.q4aud` against all `428` `ar_eg` + `647` `en_us` test WAVs, scored with `jiwer` alongside upstream `CohereLabs/cohere-transcribe-2.0{-nano,}`.
* **Voice TTS (EN + MSA AR + Gulf/Saudi AR):** Synthesize matched bilingual utterances with both upstream `audarai/Audar-TTS-V1-Flash` + `neuphonic/neucodec` (FP32) and `q4-audio-host --tts audar_tts_v1_flash_neucodec_q8.q4aud`, scored by independent `CohereLabs/cohere-transcribe-2.0` (2B FP16) round-trip WER/CER.
* **Arabic OCR (`Manny8777/waraqa-turath-h96` FP32 ONNX vs. `waraqa_turath_h96_q8.q4ocr`):** Build `src_ocr/build/q4-ocr-cpu` and compare cropped-line CER/WER on `ahmedheakl/arocrbench_arabicocr`.
* **Vision 27L ViT (`Qwen4` `model.visual.*` vs. `qwen4_vision_q8.q4v`) & Tier-0 Reflex (`Qwen/Qwen3.5-0.8B` vs. `qwen35_0.8b_reflex_v1.q4rf`):** Verify exact dequantized cosine/SQNR and `lm_eval` parity directly from the shipped `.q4v` and `.q4rf` binaries.

## 4. Regenerate All Official Original-vs-Harmony Charts (`PNG` + `SVG`)

Download `eval_results/` from [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/tree/main/eval_results) and run:

```bash
# 2-way v3.0.0 charts (Original BF16 vs Harmony V6-B)
python3 tools/hf_intelligence_eval/generate_v300_charts.py \
  --eval-dir ./eval_results \
  --out-dir  ./assets/charts

# 3-way V7 comparison charts (Original BF16 vs Harmony V6-B vs Harmony V7 FITQ 2.0)
# Strictly reads verified real JSON receipts (refuses TBD/placeholder/NaN/in-sample-warning).
python3 tools/hf_intelligence_eval/generate_v7_comparison_charts.py \
  --v300-master ./eval_results/intelligence_benchmark_v300.json \
  --v7-lm-eval  ./eval_results/qwen4_v7_phase1.json ./eval_results/qwen4_v7_phase2.json \
  --v6b-kld     ./eval_results/v6b_q4rm_q4e2_kl_gate.json \
  --v7-kld      ./eval_results/v7_fitq2_kl_gate.json \
  --out-dir     ./assets/charts \
  --summary-json ./eval_results/v7_3way_summary.json
```
