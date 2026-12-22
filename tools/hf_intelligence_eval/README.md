<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony `v3.0.0` Official Intelligence & Quality Benchmark Reproduction Suite

This directory provides exact, self-contained scripts to reproduce every side-by-side **Original Upstream vs. Shipped Harmony Hardware-Quantized Pack** intelligence, Arabic language, voice ASR/TTS, Arabic OCR, Vision, and Reflex benchmark published on [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81).

## Core Principle: Bit-Exact Shipped Weight Evaluation

Rather than using fake-quantization approximations, `q4_dequant_bridge.c` compiles verbatim against Harmony's shipped C11 reference decoders (`dsp/q4_dequant_ref.c`, `dsp/q4_iq_tables.c`, `hw_quant/v4/fitq_ref.h`, `hw_quant/engram/engram_page4k_ref.h`). Voice ASR, Voice TTS, and Arabic OCR are evaluated directly through Harmony's compiled C11 binaries (`src_audio/build/q4-audio-host` and `src_ocr/build/q4-ocr-cpu`).

## 1. Compile the Exact Host C11 Dequantization Bridge

Run from the repository root (`midhatn/harmony-hexagon-v81`):

```bash
gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -Wextra \
  -Iinclude -Idsp -Ihw_quant/v4 -Ihw_quant/engram \
  tools/hf_intelligence_eval/q4_dequant_bridge.c \
  dsp/q4_dequant_ref.c \
  dsp/q4_iq_tables.c \
  -lm -o tools/hf_intelligence_eval/libq4_dequant.so
```

## 2. Core LLM (`Qwen/Qwen4-35B-A3B` vs. `Harmony V6-B .q4rm + .q4e2`)

Uses official EleutherAI [`lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness) (`lm_eval >= 0.4.9`):

```bash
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
python3 tools/hf_intelligence_eval/generate_v300_charts.py \
  --eval-dir ./eval_results \
  --out-dir  ./assets/charts
```
