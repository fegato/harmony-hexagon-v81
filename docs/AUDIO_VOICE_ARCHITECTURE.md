<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Offline Bilingual Audio & Full-Duplex Voice Architecture (`Q4AU` v1 & `src_audio/`)

This document specifies Harmony `v3.0.0`'s bare-metal, 100% offline **Full-Duplex Barge-In Arabic + English Speech Recognition (ASR) and Neural Text-to-Speech (TTS)** architecture: Harmony's 12 GB-RAM-safe, **live-SM8850-certified** flagship Voice Bundle (**`CohereLabs/cohere-transcribe-2.0-nano`** `456M`, **`280.56 MiB` / `294,189,952 B`** `.q4aud`, **`10.4–11.8×` real-time** + optional **`CohereLabs/cohere-transcribe-2.0` (`2B`)** `1.192 GiB` Pro Pack **`3.15×` RT EN / `5.47×` RT AR** + **`Audar-TTS-V1-Flash + NeuCodec`** Near-Lossless Studio **`Q8_0`**, **`752.35 MiB` / `788,900,352 B`** `.q4aud`, **`45.26 dB` mean SQNR**, **`RTF 0.85–0.93` warm — faster than real-time** with incremental **`16`/`25`-tok `NeuCodec` + `48`-sample Hann crossfade** & **`<= 20 ms` `nativeTtsAbort` barge-in** on SM8850 CPU with `0%` NPU contention, immediately unmapped on voice close -> **`0 MB`** RAM overhead for `Qwen4`; `SILMA TTS v1` retained strictly as legacy `model_kind = 2` fallback), the canonical **`Q4AU` v1** binary weight container (`.q4aud`), the pure-C11 + ARM64 `I8MM`/`SDOT` assembly runtime (`src_audio/` -> `libharmony_audio_engine.so`, **`11/11` JNI exports** = `9` frozen + additive `nativeSynthesizePcm16Streaming` & `nativeTtsAbort`), real-time dual-band spectral+energy VAD (`q4_audio_vad.c`), Android 15/16 hardware Echo Cancellation discipline (`MODE_IN_COMMUNICATION` + API 31+ `setCommunicationDevice()` + matched `16 kHz / 16 kHz` shared `audioSessionId` + Two-Stage Reversible Floor Controller), clause-streamed neural synthesis (`ClauseStreamSplitter` + cached reference-voice KV prefix), and Harmony's **foreground-only `RECORD_AUDIO` + normal `MODIFY_AUDIO_SETTINGS` Google Play privacy boundary** (`PLAY_PERMS = 11`, `FORBIDDEN_PERMS_COUNT = 0`).

---

## 1. End-to-End Full-Duplex Barge-In Architecture

`src_audio/` mirrors the zero-dependency bare-metal design of `src_ocr/` and `src_img/`: pure ISO C11 + tiled ARM64 NEON (`sdot`/FMA) executing on ARM64 CPU cores so live full-duplex speech-to-speech runs concurrently with **zero `Qwen4-35B-A3B` Hexagon NPU unload** and **zero cloud audio uploads**.

```mermaid
flowchart LR
    subgraph Android["Android 16 Client (PLAY_PERMS=11, FORBIDDEN_PERMS_COUNT=0)"]
        MIC["AudioRecord (VOICE_COMMUNICATION 16 kHz)\n+ MODE_IN_COMMUNICATION + setCommunicationDevice()\n+ HW AcousticEchoCanceler + NoiseSuppressor (shared sessionId)"]
        FALL["Zero-Perm Fallback (if RECORD_AUDIO declined):\nRecognizerIntent + SAF audio/*"]
        SESS["FullDuplexVoiceSession (THREAD_PRIORITY_AUDIO)\n(Two-Stage Reversible Floor: 0.50/0.72 Guard,\n<20ms Soft-Pause -> Commit, 650/950ms Endpoint)"]
        CLAUSE["ClauseStreamSplitter\n(EN/AR Punctuation + Tashkeel Preservation)"]
        TRACK["AudioTrack (16 kHz Speakerphone AEC / 24 kHz Headphones)\n(Shared audioSessionId + Pause/Resume/Flush)"]
        MIC --> SESS
        FALL -. "if RECORD_AUDIO declined" .-> SESS
        SESS --> CLAUSE
        SESS --> TRACK
    end

    subgraph Native["src_audio/ (libharmony_audio_engine.so, 11/11 JNI, 16 KB PT_LOAD)"]
        VAD["q4_audio_vad.c\n(Dual-Band 300-3400Hz Spectral+Energy VAD,\n0 Heap Allocs, <0.1ms/20ms Frame)"]
        LOAD["q4_audio_loader.c + asm/audio_gemm_aarch64.S\n(mmap Q4AU v1 + SHA-256 + madvise/munmap on Close\n+ Hand-Scheduled ARM64 I8MM SMMLA/SDOT)"]
        DSP["q4_audio_dsp.c\n(WAV, 24->16 kHz 25-tap Sinc Resampler,\nPre-Emphasis 0.97, 512/1024/1920-pt FFT/ISTFT, Mel)"]
        ASR["q4_asr_cohere2.c + q4_asr_qwen3.c\n(Default: Cohere 2.0 Nano 456M + Pro 2B 1.192 GiB, kind=3;\nQwen3-ASR kind=1 Compatible)"]
        TTS["q4_tts_audar.c + q4_tts_silma.c\n(Flagship: Audar-TTS-V1-Flash Q8_0 + Incremental NeuCodec\n16/25-tok + 48-samp Hann xfade, kind=4; SILMA kind=2 Fallback)"]
        LOAD --> ASR
        LOAD --> TTS
        DSP <--> ASR
        DSP <--> TTS
    end

    SESS <-->|"11/11 JNI calls\n(9 frozen + 50 Hz stream + <=20ms nativeTtsAbort)"| Native
    SESS <-->|"Streaming EN/AR Clauses\n& Interrupted Context Marker"| LLM["Qwen4-35B-A3B Engine\n& AtMe <-> PC/Mac Workflows"]
```

### 1.1 Real-Time Full-Duplex Barge-In & Android 15/16 Hardware AEC Discipline (`FullDuplexVoiceSession.kt`)

1. **Matched `16 kHz / 16 kHz` + Shared `audioSessionId` Hardware AEC Wiring:**
   - Before allocating audio streams, the session requires normal zero-prompt `MODIFY_AUDIO_SETTINGS` to enter `AudioManager.MODE_IN_COMMUNICATION` (without it, Android silently stays in `MODE_NORMAL` and disables hardware speakerphone AEC) and routes audio exclusively via Android API 31+ **`audioManager.setCommunicationDevice(...)`** (`TYPE_BLE_HEADSET` -> `TYPE_BLUETOOTH_SCO` -> `TYPE_USB_HEADSET` -> `TYPE_WIRED_HEADSET` -> `TYPE_BUILTIN_SPEAKER`, never deprecated `isSpeakerphoneOn` / `startBluetoothSco`). On teardown or `ON_STOP`, `clearCommunicationDevice()` and the prior `AudioManager` mode are always restored cleanly.
   - `AudioRecord(MediaRecorder.AudioSource.VOICE_COMMUNICATION, 16000, CHANNEL_IN_MONO, ENCODING_PCM_16BIT)` is created **first**; its `audioSessionId` is bound to hardware **`AcousticEchoCanceler.create(sessionId)`** and **`NoiseSuppressor.create(sessionId)`** (verified via `isAvailable()` + `setEnabled(true)`).
   - On speakerphone, `AudioTrack(USAGE_VOICE_COMMUNICATION, CONTENT_TYPE_SPEECH, 16000, CHANNEL_OUT_MONO, ENCODING_PCM_16BIT, sessionId)` shares the **exact same `16 kHz` sample rate and `audioSessionId`** so Android Audio HAL echo cancellation never suffers `16 kHz` vs `24 kHz` phase-drift echo (`nativeSynthesizePcm16(..., outSampleRate = 16000)` applies a clean pure-C 3:2 low-pass polyphase/sinc resampler `24 kHz -> 16 kHz`; headphones and WAV exports use native `24 kHz` via `outSampleRate = 24000`).
2. **Dedicated `Process.THREAD_PRIORITY_AUDIO` Loops & Zero-Alloc Dual-Band C11 VAD (`src_audio/q4_audio_vad.c`):**
   - Capture and playback run on dedicated `Process.THREAD_PRIORITY_AUDIO` threads reusing preallocated `ShortArray(320)` `20 ms` buffers (zero per-frame GC allocations, preventing buffer-slip echo).
   - `q4_audio_vad.c` processes `20 ms` frames (`320` samples @ `16 kHz`) with zero heap allocations on the hot path (target `< 0.1 ms`), combining speech-formant energy (`300–3400 Hz`) vs. out-of-band ratio, spectral flatness / ZCR, adaptive EMA/percentile noise-floor tracking, and sustained multi-frame onset hysteresis to reject single-frame clicks/impulses. Works both with an open `handle != 0` and with `handle == 0` (fallback static mutex-guarded VAD state).
3. **Two-Stage Reversible Floor Controller & Adaptive Endpointing:**
   - **Dual-Threshold Echo Guard:** VAD speech threshold is `0.50f` while `LISTENING` and raised to **`0.72f`** while Harmony is `SPEAKING`.
   - **Stage 1 (`TENTATIVE_BARGE_IN`, after `~160–200 ms` sustained speech):** Immediately calls `audioTrack.pause()` (`< 20 ms` audible silence) **without** aborting `Qwen4` or flushing queued TTS audio. If the spike drops before Stage 2 (cough, laugh, tap, backchannel, or residual echo), Harmony smoothly calls `audioTrack.play()` to resume seamlessly.
   - **Stage 2 (`COMMITTED_BARGE_IN`, after `~380–450 ms` sustained speech):** Flushes `AudioTrack`, bumps the `AtomicLong` turn epoch, aborts in-flight `Qwen4` generation and queued TTS clauses, records the exact interrupted snippet in chat context, and resets VAD via `nativeVadReset`.
   - **Adaptive Endpointing:** Uses `~650 ms` silence tail for normal utterances and `~950 ms` tolerance when speech duration so far is brief (`< 1.2 s`, avoiding mid-thought cut-offs), plus an explicit manual *"Tap to Send / Interrupt"* orb override.
4. **Clause-by-Clause Streaming Synthesis (`ClauseStreamSplitter.kt`), Sway Sampling & ARM64 `I8MM`/`SDOT` Assembly:**
   - As `Qwen4` streams tokens, `ClauseStreamSplitter` incrementally extracts complete spoken clauses on English and Arabic boundaries (`.`, `!`, `?`, `،`, `؛`, `؟`, `\n`), stripping markdown/code blocks while preserving Arabic *Tashkeel* (`U+064B..U+065F`, `U+0670`).
   - Each clause is synthesized in memory via `nativeSynthesizePcm16` using **F5-TTS Sway Sampling** (`s = -1.0f`: `t_sway = t + s * (cos(pi/2 * t) - 1 + t)`, strictly monotone `0 -> 1`): **`10`-step Euler Sway Sampling** (`useMidpoint = false`) is the conversational default, with a **`16`-step Studio** toggle (and optional `32`-step) in Voice settings.
   - Tiled M-batched `Q8_0_g32` and `Q4_0_g32` GEMMs (pre-packed `A` + per-tile L1/L2-hot `B` packing) and 4-row `SDOT` GEMV kernels (`q4aud_gemv_{q4_0,q8_0}_4row_sdot_aarch64`) execute over a **persistent lock-free spin-then-condvar worker pool** (`0%` idle CPU, zero per-call `pthread_create/join`) with runtime `AT_HWCAP2 & HWCAP2_I8MM` / `AT_HWCAP & HWCAP_ASIMDDP` dispatch to hand-scheduled ARM64 **`I8MM` (`SMMLA`) + `SDOT`** assembly (`src_audio/asm/audio_gemm_aarch64.S`, `0` relocations, `0` callee-saved clobbers, pure-C fallback on x86_64 host tests) across `n_threads`.

### 1.2 Why Duplex-Orchestrated Cascade Instead of Single-Model In-Band Duplex

Native single-model in-band full-duplex speech models (such as Moshi) are **not** used in Harmony `v3.0` for three concrete architectural and licensing reasons:

1. **Language & License Coverage:** Existing open in-band duplex weights (e.g., Moshi) are English-only and licensed under CC-BY-4.0 rather than permissive Apache-2.0 / MIT bilingual Arabic + English weights.
2. **Reasoning & Tool-Calling Fidelity:** A standalone ~7B speech-native model cannot match `Qwen4-35B-A3B`'s reasoning, coding, Arabic proficiency, Waraqa OCR grounding, or structured MCP tool-calling accuracy.
3. **12 GB Smartphone RAM Envelope:** Running a separate 7B speech LLM alongside `Qwen4-35B-A3B` would exceed `12–16 GB` physical device RAM. Harmony's 12 GB-RAM-safe **Duplex-Orchestrated Cascade** (`Cohere Transcribe 2.0 Nano` `456M` `280.56 MiB` + flagship Near-Lossless `Q8_0` `Audar-TTS-V1-Flash + NeuCodec` `752.35 MiB` [still `1.70×` smaller than upstream `Audar-Q8_0.gguf + NeuCodec = 1.34 GB`] on ARM64 CPU + hardware AEC + `Qwen4-35B-A3B` on Hexagon NPU, immediately `munmap`-ped when the voice dialog closes for **`0 MB` audio RAM overhead** during normal text/code use) preserves full 55.48B-parameter `Qwen4` intelligence, clean commercial-friendly licensing, and studio-grade Arabic (MSA + Gulf/Saudi/Emirati/Egyptian/Levantine dialects + *Tashkeel*) + EN/AR code-switching on retail 12 GB phones.

---

## 2. Canonical `Q4AU` v1 Binary Format (`.q4aud`)

All supported offline audio model families share a single little-endian, 64-byte-aligned binary container (`Q4AU` v1) written by `hw_quant/audio/convert_cohere_asr2_q4aud.py`, `hw_quant/audio/convert_audar_tts_q4aud.py`, `hw_quant/audio/convert_silma_tts_q4aud.py`, and `hw_quant/audio/convert_qwen3_asr_q4aud.py`, and loaded read-only via `mmap` in `src_audio/q4_audio_loader.c` (`q4_audio_format.h`).

### 2.1 File Layout

```text
+-------------------------------------------------------------------+
| Q4AU v1 Header (magic="Q4AU", version=1, model_kind, DSP params,  |
|                 section offsets/lengths, sha256[32])              |
+-------------------------------------------------------------------+
| Metadata JSON payload (meta_json_off .. +meta_json_len)           |
+-------------------------------------------------------------------+
| Tokenizer / Character Vocabulary payload (vocab_off .. +vocab_len)|
+-------------------------------------------------------------------+
| Tensor Directory: n_tensors x 128 B q4_audio_tensor_entry_t       |
|   (starting at tensor_table_off)                                  |
+-------------------------------------------------------------------+
| 64-byte Aligned Quantized Tensor Payloads                         |
|   (each tensor at data_off % 64 == 0, length = byte_size)         |
+-------------------------------------------------------------------+
```

### 2.2 Header Fields (`Q4AU` v1)

| Field | Type | Semantics & Invariants |
| :--- | :--- | :--- |
| `magic[4]` | `char[4]` | Exact ASCII `"Q4AU"` (`0x55413451u` little-endian); fail-closed on mismatch |
| `version` | `uint32_t` | `1u` (`Q4AU` v1) |
| `model_kind` | `uint32_t` | **`4u` = `Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC` (`Audar-TTS-V1-Flash + NeuCodec` flagship `Q8_0` Voice Mouth, AudarAI Open v1.0 + Apache-2.0)** · **`3u` = `Q4_AUD_MODEL_COHERE_ASR2` (`Cohere Transcribe 2.0 Nano` 456M default & `2.15B`, Apache-2.0)** · `2u` = `SILMA_TTS_V1_VOCOS` (legacy engine fallback, Apache-2.0 + MIT) · `1u` = `QWEN3_ASR` (`0.6B`/`1.7B` compatibility, Apache-2.0) |
| `flags` | `uint32_t` | Capability & integrity bitmask (`HAS_SHA256 \| COMMERCIAL_OK \| BILINGUAL_AR_EN`) |
| `n_tensors` | `uint32_t` | Exact count of `128 B` entries in the tensor table |
| `sample_rate` | `uint32_t` | Native audio sample rate in Hz (`16000` for ASR, `24000` for Audar+NeuCodec / SILMA+Vocos) |
| `n_mel_bins` | `uint32_t` | Log-Mel spectrogram bins (`128` for Cohere2 / Qwen3-ASR, `100` for SILMA/Vocos, `0` for FSQ-code Audar+NeuCodec) |
| `n_fft` | `uint32_t` | STFT/ISTFT FFT size (`1920` `padding="same"` for Audar+NeuCodec; `1024` for SILMA/Vocos; `512` w/ `win_length=400`, `preemphasis=0.97` for Cohere2; `400` for Qwen3-ASR) |
| `hop_length` | `uint32_t` | STFT/ISTFT hop stride in samples (`480` [`50 Hz`] for Audar+NeuCodec; `256` for SILMA/Vocos; `160` for ASR) |
| `meta_json_off` / `meta_json_len` | `uint64_t` | Byte offset and length of UTF-8 model architecture/hyperparameter JSON (incl. exact token IDs & built-in Audar voice presets) |
| `vocab_off` / `vocab_len` | `uint64_t` | Byte offset and length of UTF-8 SentencePiece (`16,384` Cohere2) / BPE (`Audar` Qwen2) / character (`SILMA`) vocabulary payload |
| `tensor_table_off` | `uint64_t` | Byte offset of `n_tensors` contiguous `128 B` tensor entries |
| `sha256[32]` | `uint8_t[32]` | Exact 32-byte FIPS 180-4 SHA-256 integrity digest verified against download manifest / loader |

### 2.3 Tensor Directory Entry (`128 B` Fixed Struct)

Every entry in the tensor directory is strictly `128` bytes (verified via C11 `_Static_assert` across LP64 and ILP32):

| Offset | Field | Type | Bytes | Description |
| ---: | :--- | :--- | ---: | :--- |
| `0` | `name[64]` | `char[64]` | `64` | NUL-terminated canonical tensor name |
| `64` | `qtype` | `uint32_t` | `4` | Quantization type (`0..4`, table below) |
| `68` | `n_dims` | `uint32_t` | `4` | Active rank (`1..4`) |
| `72` | `dims[4]` | `uint32_t[4]` | `16` | Row-major tensor dimensions |
| `88` | `data_off` | `uint64_t` | `8` | File byte offset (`data_off % 64 == 0`, strictly bounds-checked `<= file_size`) |
| `96` | `byte_size` | `uint64_t` | `8` | Exact payload byte size (`data_off + byte_size <= file_size`, overflow-checked) |
| `104` | `reserved[24]` | `uint8_t[24]` | `24` | Zero-padded reserved headroom (`total = 128 B`) |

### 2.4 Quantization Types (`qtype`)

| `qtype` | Name | Layout & Block Size | Primary Use |
| :---: | :--- | :--- | :--- |
| `0` | `F32` | IEEE-754 binary32 (`4 B/elem`) | 1D norms, biases, small convolutions, Mel filterbank constants |
| `1` | `F16` | IEEE-754 binary16 (`2 B/elem`) | Embeddings / sensitive residual projections |
| `2` | `Q8_0_g32` | Group-32 symmetric INT8 + FP16 block scale (`34 B / 32 elems`) | Flagship Near-Lossless `Audar-TTS-V1-Flash + NeuCodec` (`752.35 MiB`, `45.26 dB` mean SQNR across all 2D LLM & codec weights), Cohere2 `4L`/`8L` decoder (`96M` params) |
| `3` | `Q4_0_g32` | Group-32 symmetric INT4 + FP16 block scale (`18 B / 32 elems`) | Cohere2 FastConformer encoder (`280.56 MiB` Nano `.q4aud`); explicit opt-in CLI mode for Audar (`--llm-qtype q4_0`, not default — see [`NO_GO_GRAVEYARD.md`](NO_GO_GRAVEYARD.md)) |
| `4` | `BF16` | Brain Float 16 (`2 B/elem`) | Unquantized BF16 pass-through tensors |

---

## 3. Live-SM8850-Certified Flagship Voice Bundle & Model Packs

Harmony `v3.0` ships a **clean, 12 GB-RAM-safe, live-SM8850-certified flagship Voice Bundle** — optional on-demand downloads verified by exact `SHA-256` in `AudioModelCatalog.kt`:

- **Voice Ears (Default — LIVE on HF `MidhatN/Qwen4-35B-A3B-HexagonV81` commit `1b2ca5d0`):** **`CohereLabs/cohere-transcribe-2.0-nano`** (`456M`, Apache-2.0, `Q4AU` v1 `model_kind = 3`, **`294,189,952 B` = `280.56 MiB`**, `sha256: 9ecae1abe10dc36f623bed8d510c00c9d9cdde2d5e862e7585ee050844c1d392`, `cohere_transcribe_2_nano_q4q8.q4aud`) — **`10.4–11.8×` real-time** on live SM8850 CPU.
- **Voice Mouth (Flagship — LIVE on HF `1b2ca5d0`, Live Ear-Verified `Q8_0`):** **`Audar-TTS-V1-Flash` + `NeuCodec` (`24 kHz`)** (AudarAI Open License v1.0 + Apache-2.0, `Q4AU` v1 `model_kind = 4`, **`788,900,352 B` = `752.35 MiB`**, `403` tensors, `0` skipped keys, **`45.26 dB` mean SQNR**, `sha256: 32f378913fdeeee71f7f723327ba318abd6244245449f2bc068001b2105e225b`, `audar_tts_v1_flash_neucodec_q8.q4aud`) — `1.70×` smaller than upstream `Audar-Q8_0.gguf + NeuCodec` (`1.34 GB`), **faster than real-time (`RTF 0.85–0.93` warm)** on live SM8850 CPU with `0%` NPU contention, speaking Arabic MSA + Saudi/Gulf/Emirati/Egyptian/Levantine dialects + English + mid-sentence AR↔EN code-switching across 6 built-in synthetic voices.
- **Legacy Engine Fallback:** **`SILMA TTS v1` + `Vocos 24 kHz`** (`Q4AU` v1 `model_kind = 2`, Apache-2.0 + MIT) remains accepted by `q4_tts_open()` strictly as a legacy compatibility fallback (demoted from primary TTS after live SM8850 profiling measured `50.9–61.6 s` / `RTF 14–16`; see [`NO_GO_GRAVEYARD.md`](NO_GO_GRAVEYARD.md)).
- **Zero Idle RAM Overhead for `Qwen4`:** Closing `LiveVoiceDialog` (or `ON_STOP` / Hang Up) invokes `nativeClose` (`munmap` + `madvise(MADV_DONTNEED)` trim on Linux/Android), releasing the mapped `.q4aud` bundle immediately -> **`0 MB` audio RAM overhead** during normal `Qwen4-35B-A3B` text, code, or vision sessions.

### 3.1 Verified Live SM8850 Silicon Voice Benchmarks (`arm64_i8mm_smmla`, `6T`, `29.0 °C`, `0%` NPU Contention)

All timings below are verbatim observed measurements on physical Snapdragon `SM8850` silicon (`6` CPU threads, persistent spin-then-condvar worker pool, pre-packed `SMMLA`/`SDOT` GEMM, 4-row `SDOT` ASM GEMV, `0%` Hexagon NPU contention):

#### Voice Ears — `Cohere Transcribe 2.0 Nano` (`280.56 MiB`) & Optional `2B` Pro Pack (`AUD-03`, `1.192 GiB`)

| Real Audio Workload | Pack / Model | Turbo (`arm64_i8mm_smmla`, `6T`) | Real-Time Factor (`RTF`) | Verification / Speedup |
| :--- | :--- | :---: | :---: | :--- |
| **`7.86 s` English clip** | `cohere_transcribe_2_nano_q4q8.q4aud` (`280.56 MiB`) | **`700.3 ms`** *(vs `1,635.9 ms` base)* | **`0.0891` (`11.2×` real-time)** | **`2.34×`** speedup |
| **`10.34 s` Arabic clip** | `cohere_transcribe_2_nano_q4q8.q4aud` (`280.56 MiB`) | **`992.3 ms`** *(vs `2,583.7 ms` base)* | **`0.0960` (`10.4×` real-time)** | **`2.60×`** speedup |
| **`3.42 s` live spoken turn** | `cohere_transcribe_2_nano_q4q8.q4aud` (`280.56 MiB`) | **`290.7 ms`** | **`0.0850` (`11.8×` real-time)** | Live SM8850 `6T` |
| **English (`AUD-03` `2B` Pro Pack)** | `cohere_transcribe_2_2b_q4q8.q4aud` (`1.192 GiB`, `11f683dd...`) | Live SM8850 `6T` | **`RTF 0.3174` (`3.15×` RT EN)** | Word-perfect EN, Apache-2.0, LIVE on HF |
| **Arabic (`AUD-03` `2B` Pro Pack)** | `cohere_transcribe_2_2b_q4q8.q4aud` (`1.192 GiB`, `11f683dd...`) | Live SM8850 `6T` | **`RTF 0.1827` (`5.47×` RT AR)** | Word-perfect AR, Apache-2.0, LIVE on HF |

*(Also verified `100.00%` exact English & Arabic real-WAV transcription on scalar x86_64 C11 host fallback at `RTF 0.37–0.41`.)*

#### Voice Mouth — `Audar-TTS-V1-Flash + NeuCodec` Near-Lossless `Q8_0` (`audar_tts_v1_flash_neucodec_q8.q4aud`, `752.35 MiB`, `45.26 dB` SQNR)

- **One-Time Session Voice Init (`prefix = 676..896` tokens):** **`2.89–3.40 s`** (down **`3.7×`** from `9.58–12.86 s` pre-Turbo), then **`0.0 ms`** (`prefix = HIT`) on every subsequent spoken turn in the session.
- **Warm Turns (`prefix = HIT 0.0 ms`, `6/6` EN + Gulf/Saudi AR + MSA AR ear-verified studio-grade & `100.00%` word-for-word round-trip via `Cohere Transcribe 2.0 Nano`):**

| Warm Spoken Turn | Suffix Prefill | LLM Decode (`50 Hz` = 1× RT) | `NeuCodec` 24 kHz Decode | Total Wall Time | End-to-End `RTF` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **English (`demo_male_1`, `3.42 s`)** | `155.5 ms` | **`70.0 Hz` (`1.40×` RT)** | **`315.0 ms` (`RTF 0.092`, `10.9×` RT)** | **`2.918 s`** | **`0.853` (faster than RT)** |
| **Gulf / Saudi AR (`demo_male_2`, `5.00 s`)** | `185.5 ms` | **`61.4 Hz` (`1.23×` RT)** | **`397.7 ms` (`RTF 0.080`, `12.6×` RT)** | **`4.661 s`** | **`0.932` (faster than RT)** |
| **MSA AR (`demo_female_1`, `4.04 s`)** | `197.6 ms` | **`69.4 Hz` (`1.39×` RT)** | **`444.8 ms` (`RTF 0.110`, `9.1×` RT)** | **`3.560 s`** | **`0.881` (faster than RT)** |

### 3.2 `model_kind = 3` (Default Voice Ears) — `CohereLabs/cohere-transcribe-2.0-nano` (`456M`, Apache-2.0, `280.56 MiB` `.q4aud`) & `2.15B` Compatibility

Upstream Cohere official model-card benchmarks for `CohereLabs/cohere-transcribe-2.0-nano` (`14` languages incl. Arabic + English): **`5.22%` English WER**, **`22.29%` Arabic WER** (and **`4.35%` FLEURS Arabic WER** [`3.23%` for `2B`] — **`4.1×` lower error rate than `Qwen3-ASR-0.6B` (`17.99%`)**, **`2.1×` better than `Qwen3-ASR-1.7B` (`9.02%`)**, and ahead of OpenAI GPT-Transcribe (`4.95%`)), **`0.61%` HushBench silence hallucination**, and **`8,120×` RTFx** *(upstream Cohere model-card benchmarks; live SM8850 device timings in §3.1)*. Packed by `hw_quant/audio/convert_cohere_asr2_q4aud.py` and executed by `src_audio/q4_asr_cohere2.c`:

1. **Audio Front-End (`q4_audio_dsp.c`):** `16 kHz` mono PCM16 (`nativeTranscribePcm16`) or RIFF WAV (`nativeTranscribeWav`), pre-emphasis `0.97`, `n_fft = 512`, `win_length = 400`, `hop_length = 160`, and `128`-bin log-Mel using the baked `featurizer.fb[128, 257]` and `featurizer.window[400]` stored in `.q4aud` (Slaney fallback if absent).
2. **Pre-Encode Conv2D (`8×` Subsampling) & `24L` FastConformer Encoder (`48L` for `2.15B`):** Strided depthwise/2D Conv (`subsampling_conv_channels = 256`, `kernel = 3`, `stride = 2`, `SiLU`) + `pre_encode.out` feeding `24` FastConformer layers (`enc_dim = 768` [`1280` for `2B`], `8` heads, `enc_ffn_dim = 2304` [`3840`], `enc_conv_kernel = 9`, `enc_ff_scale = 0.5`, QK-RMSNorm + RoPE `theta = 10000.0`, `rms_norm_eps = 2.44140625e-10`). **Pack-time BatchNorm folding** folds `batch_norm.{weight,bias,running_mean,running_var}` directly into `enc.L{l}.conv_dw.{w,b}` in FP32 (**zero runtime BN cost**). All 2D encoder projections are packed as **`Q4_0_g32`** (default `--enc-qtype q4_0`, optional `q8_0`) executing on `src_audio/asm/audio_gemm_aarch64.S` `SMMLA`/`SDOT`.
3. **Lightweight `4L` GQA Transformer Decoder (`8L` for `2.15B`, `16,384`-Vocab SentencePiece):** Projects encoder outputs via `dec.bridge` (`dec_dim = 1024`, `8Q / 4KV` self-attention + `8Q / 8KV` cross-attention, `head_dim = 128`, `dec_ffn_dim = 3072`) with one-shot cross-attention K/V precomputation per utterance, tied `dec.embed` `16,384`-vocab LM-head, structured 6-token prompt (`[decoder_start_id (13764 "▁"), <|startofcontext|>, <|startoftranscript|>, <|pnc|>, <|clean|>/<|verbatim|>, <|lang|>]`, all exact IDs stored verbatim in `meta_json`), `max_length = 512` tokens per `<= 35 s` chunk, and `<|nospeech|>` silence stop (returns empty string -> zero silence hallucination). All 2D decoder projections (`96M` params) are kept at **`Q8_0_g32`** for peak Arabic and English fidelity; optional `aux_ctc.*` alignment weights (`1.94M` params) are skipped by default to save 12 GB phone RAM/storage.
4. **Same-Engine `2B` Pro Pack Live Verified (`AUD-03`):** `q4_asr_cohere2.c` reads layer/dimension hyperparameters directly from `meta_json` (`48L` enc / `1280d` / `16H` / `8L` dec / `8×` stride). Optional **`CohereLabs/cohere-transcribe-2.0` (`2B`, `cohere_transcribe_2_2b_q4q8.q4aud`, `1,279,792,000 B` = `1.192 GiB`, `sha256: 11f683dd2189843aeeb5f0c9e5782bc9e47e8a2143d1e4c503a085cbefd1f48f`, Apache-2.0, LIVE on HF)** runs on the exact same `Q4AU` v1 `model_kind = 3` binary format, achieving **`RTF 0.3174` (`3.15×` RT EN)** and **`RTF 0.1827` (`5.47×` RT AR)** with word-perfect EN + AR transcription on live SM8850 `6T` CPU.

#### Known Model-Card Limitations & Harmony `v3.0` Mitigations

| Official Model-Card Limitation | Harmony `v3.0` Production Mitigation |
| :--- | :--- |
| **1. No native streaming encoder** | Paired with Harmony's real-time **`1.25–1.58 µs`** (`20 ms` frame) zero-alloc C11 dual-band VAD (`q4_audio_vad.c`) + Two-Stage Reversible Floor Controller for `< 20 ms` barge-in. |
| **2. `35 s` max clip window (`max_audio_clip_s = 35`)** | Automatic lowest-energy `100 ms` quiet-point VAD chunking inside `[25 s .. 35 s]` in `q4_asr_cohere2.c` (`max_length = 512` tokens/chunk) for long SAF voice notes and interviews. |
| **3. Short-clip (`< 4.0 s`) auto-LID drop (`+2.29 pp` on Nano)** | Duration-aware `"auto:ar"` / `"auto:en"` routing over existing `langHint` (`0` JNI changes): emits `<|unklang|>` on `>= 4.0 s` clips (**`-5.83 pp`** better AR-EN code-switching & **`-2.30 pp`** better dialectal Arabic) and pins explicit active UI/conversation locale (`<|ar|>` / `<|en|>`) on `< 4.0 s` short commands. |
| **4. `clean` vs. `verbatim` formatting (`<|pnc|>` built-in)** | Defaults to `<|clean|>` (strips `"uh"`, `"um"`, stutters) for Live Voice prompts to `Qwen4`; optional `",verbatim"` suffix on `langHint` enables `<|verbatim|>` for voice-note / interview transcription. |
| **5. Code-switching gap (`14.91%` Nano vs. `7.05%` `2B` SwitchLingua)** | 12 GB-safe Nano (`280.56 MiB`) is the default so `Qwen4-35B-A3B` stays 100% RAM-hot; 16 GB power users with heavy mid-sentence EN/AR code-switching can drop in `cohere-transcribe-2.0` (`2B`, `~1.25 GB`) via BYOM on the exact same `model_kind = 3` engine. |
| **6. No speaker diarization / no free-form text prompting** | Strictly uses the verified 6-token structured prompt (`meta_json`-pinned IDs, `<|nospeech|>` silence stop); speaker labeling is left to downstream `Qwen4` post-processing when requested. |

### 3.3 `model_kind = 4` (Flagship Voice Mouth) — `Audar-TTS-V1-Flash` (`553M` Qwen2, AudarAI Open v1.0) + `NeuCodec` (`185.5M`, Apache-2.0) (`752.35 MiB` Near-Lossless `Q8_0` `.q4aud`)

Packed by `hw_quant/audio/convert_audar_tts_q4aud.py` (default `--llm-qtype q8_0 --codec-qtype q8_0`, **`788,900,352 B` = `752.35 MiB`**, `403` tensors, `45.26 dB` mean SQNR, `sha256: 32f378913fdeeee71f7f723327ba318abd6244245449f2bc068001b2105e225b`; explicit `--llm-qtype q4_0` remains opt-in CLI only after direct listening A/B rejected `21 dB` SQNR speaker/duration drift — see [`NO_GO_GRAVEYARD.md`](NO_GO_GRAVEYARD.md)) and executed by `src_audio/q4_tts_audar.c` through the exact same frozen `JNI_COUNT = 9` surface (`q4_tts_open()` auto-dispatches `model_kind = 4` alongside legacy `model_kind = 2`, including automatic `24 kHz -> 16 kHz` matched-rate AEC FIR resampling when `outSampleRate == 16000`):

1. **Dialectal Arabic, Bilingual EN↔AR & 6 Synthetic-Only Built-In Voices (Zero On-Device Codec Encoder):** Supports Arabic MSA + Saudi / Gulf / Emirati / Egyptian / Levantine dialects + English + mid-sentence AR↔EN code-switching. Pre-encoded non-real synthetic interpolated reference-voice presets (`demo_male_1..3`, `demo_female_1..3`: `{name, ref_text, ref_codes}`) live inside `meta_json` (selectable via `langHint`, e.g., `"ar;voice=demo_male_1"`, with zero JNI ABI changes) so the phone needs **zero `NeuCodec` encoder**.
2. **`24L` `Qwen2` Causal Speech LLM (`hidden = 896`, `inter = 4864`, `14Q / 2KV`, `head_dim = 64`, NeoX split-half RoPE `theta = 1e6`, QKV bias, `rms_norm_eps = 1e-6`, `50 Hz` FSQ codes):**
   - **Exact Verified Token Map (`meta_json`-Pinned, Matched Special-Token-First Before BPE):**
     - Contiguous `65,536` FSQ speech tokens `<|speech_0|> .. <|speech_65535|>`: **`151671 .. 217206`** (`speech_base_id = 151671`).
     - `8` prompt control tokens (`217652 .. 217659`): `<|REF_TEXT_START|>=217652`, `<|REF_TEXT_END|>=217653`, `<|REF_SPEECH_START|>=217654`, `<|REF_SPEECH_END|>=217655`, `<|TARGET_TEXT_START|>=217656`, `<|TARGET_TEXT_END|>=217657`, `<|TARGET_CODES_START|>=217658`, and STOP token `<|TARGET_CODES_END|>=217659`.
     - `8` single-token inline expression tags (`217660 .. 217667`): `[laughs]=217660`, `[curious]=217661`, `[excited]=217662`, `[sighs]=217663`, `[exhales]=217664`, `[mischievously]=217665`, `[whispers]=217666`, `[sarcastic]=217667`.
   - **3.3× Faster Speech-Only `65,537`-Row LM-Head (`llm.speech_head.w`, `Q8_0_g32`, `62.39 MB`):** Packs ONLY the `65,536` FSQ speech tokens (`151671..217206`) plus `<|TARGET_CODES_END|>` (`217659`) instead of all `217,668` vocabulary rows — **3.3× faster per `50 Hz` audio token with `0.00%` quality loss** (reused for both speech LM-head and speech input lookup).
   - **Cached Reference-Voice KV Prefix:** `q4_tts_ctx_t` caches the KV prefix of the active reference voice prompt (`user: Convert the text to speech:<|REF_TEXT_START|>...<|REF_SPEECH_END|><|TARGET_TEXT_START|>`) across spoken clauses in a session, dropping repeat-turn voice prefill from `2.89–3.40 s` to **`0.0 ms`** (`kv_cache_diff = 0`).
   - **Sampling Defaults:** Neutral conversational default `temp = 0.7`, `top_k = 20`, `top_p = 0.8`, `repetition_penalty = 1.1`; automatically switches to expressive profile (`temp = 1.0`, `top_k = 40`, `top_p = 0.9`, `repetition_penalty = 1.1`) when a valid expression tag is present, masking `<|TARGET_CODES_END|>` for `min_tokens` (`min(50, max(12, target_chars * 2))`, hard cap `max_new_tokens = 1500` = `30 s`).
   - All `24L` 2D transformer projections and `llm.text_embed.w` (`row = (id < speech_base_id) ? id : (id - n_speech)`) default to **`Q8_0_g32`** (`45.26 dB` mean SQNR, executing on `src_audio/asm/audio_gemm_aarch64.S` `I8MM SMMLA`/`SDOT` + 4-row `SDOT` GEMV); all 1D norms & QKV biases as `F32`.
3. **Co-Optimized `NeuCodec` `24 kHz` Decoder (`Q8_0_g32` default, `sample_rate = 24000`, `n_fft = 1920`, `hop_length = 480`, `padding = "same"`, `pad = 720`, `50 Hz` FSQ `levels = [4]*8` -> `65,536` codes):**
   - **Exact Verified `ResidualFSQ` Index-to-Code Formula (`preserve_symmetry = False`, `half_width = 2`):** For code `c ∈ 0..65535`, `d_i = (c >> (2*i)) & 3` and **`z_i = ((float)d_i - 2.0f) * 0.5f`** ∈ **`{-1.0, -0.5, 0.0, +0.5}`**.
   - **Pack-Time `project_out @ fc_post_a` Linear Folding:** Folds `generator.quantizer.project_out` (`[2048, 8]`) into `fc_post_a` (`[1024, 2048]`) in FP64 into ONE **`36 KiB`** `codec.fsq_proj.{w,b}` (`[1024, 8]` + `[1024]`, `F32`), eliminating `2.1M` parameters and 100% of `fc_post_a` runtime compute.
   - **Pipeline & RoPE/Conv1d GEMM2D Parity:** `codec.fsq_proj` -> `codec.embed` (`Conv1d(1024, 1024, k=7)`, stored as zero-bloat 2D `[1024, 7168]` `Q8_0_g32` for single-shot `im2col` `SMMLA`/`SDOT` GEMM) -> `2 × ResnetBlock` (`GroupNorm(32, eps=1e-6)` + `SiLU` + `Conv1d(k=3)` stored `[1024, 3072]` `Q8_0_g32`) -> **`12 × RoFormer TransformerBlock`** (`RMSNorm` + `torchtune` interleaved `(2i, 2i+1)` RoPE `dim=64, 16` heads with `codec_rope_mode = "head"` matching verbatim `neucodec/bs_roformer5.py` + bidirectional SDPA + `fc1 -> SiLU -> fc2`, `Q8_0_g32` via `SMMLA`/`SDOT`) -> `2 × ResnetBlock` -> `LayerNorm(1024)` -> `codec.head_out` (`[1922, 1024]`, `Q8_0_g32`) -> exact mixed-radix `15×128` `1920`-point `ISTFTHead` (`156.64 dB` SNR, `mag = min(exp(mag), 100.0)`, periodic Hann window overlap-add, `pad = 720`, divide by `window_envelope + 1e-8`).
   - **Incremental `NeuCodec` Streaming (`16`/`25`-tok + `48`-Sample Hann Crossfade) & `<= 20 ms` `nativeTtsAbort` Barge-In:** Inside `q4_tts_audar_synthesize_stream()`, `NeuCodec` flushes incrementally right inside the autoregressive LLM decode loop — first flush at **`first_chunk_toks = 16`** (`320 ms` @ `50 Hz`) and every **`steady_chunk_toks = 25`** (`500 ms`) thereafter (or on EOS) using `left_ctx = 8` tokens causal lookback + phase-aligned **`48`-sample (`2.0 ms`) raised-cosine Hann crossfade** at chunk seams (`0` clicks/pops/NaN/drift) and stateful `50 Hz` (`20 ms`) `q4_aud_inc_streamer` output (`480` samples @ `24 kHz` or `320` @ `16 kHz` AEC). An `_Atomic bool abort_requested` flag toggled via `nativeTtsAbort(handle)` is polled on **every single Audar LLM decode step (`~14–16 ms`)**, every `NeuCodec` RoFormer layer, every SILMA ODE step, and every `20 ms` chunk callback for deterministic **`<= 20 ms` barge-in abort** (`73/73` ASan/LSan/UBSan PASS).
4. **License & Independent-Build Attribution (`AudarAI Open License v1.0` Sec. 5.1/5.2/5.3):** Full verbatim license text is bundled in [`LICENSES/AUDARAI_OPEN_LICENSE_1_0.txt`](../LICENSES/AUDARAI_OPEN_LICENSE_1_0.txt) (`20,705 B`). Harmony's `.q4aud` packs are independent hardware-quantized derivatives (not official AudarAI releases; see [`NOTICE`](../NOTICE)).

#### Known Model-Card Limitations & Harmony `v3.0` Mitigations (`Audar-TTS-V1-Flash`)

| Official Model-Card Limitation | Harmony `v3.0` Production Mitigation |
| :--- | :--- |
| **1. Very long inputs degrade prosody** | Sentence-boundary chunking with a soft **`<= 220`-char** clause cap in `ClauseStreamSplitter.kt` (`max_new_tokens = 1500` = `30 s` hard cap per clause). |
| **2. Multi-word or stacked expression tags are fragile** | Special-token-first matcher (`217660..217667`) + stacked-tag sanitizer in `ClauseStreamSplitter.kt` & `q4_tts_audar.c` preserving at most **1 valid expression tag per clause** and stripping malformed `[...]` tags. |
| **3. High `repetition_penalty` suppresses laughter & expressiveness** | Hard-capped **`repetition_penalty = 1.1`** (never `> 1.15`) + automatic expressive sampling profile (`temp = 1.0`, `top_k = 40`, `top_p = 0.9`) when a valid expression tag is present. |
| **4. Rare names, numbers & code-switch boundaries can be mispronounced** | Live Voice Mode appends a concise spoken-delivery system prompt to `Qwen4` instructing natural spoken phrasing, spelled-out numbers/dates/acronyms, and zero Markdown tables, URLs, or code fences. |
| **5. Real-person voice impersonation risk (`Responsible Use §9`)** | Exposes **only** Audar's 6 built-in synthetic non-real interpolated voices (`demo_male_1..3`, `demo_female_1..3`; zero real-person cloning on Google Play, zero on-device `NeuCodec` encoder). |
| **6. Compact `553M` quantization sensitivity & Arabic MOS audit** | Direct live SM8850 listening A/B rejected `Q4_0` (`21 dB` SQNR speaker/duration drift -> `NG-AUDIO-AUDAR-Q4`) and ear-verified Near-Lossless `Q8_0` (`45.26 dB`, `6/6` EN + Gulf/Saudi AR + MSA AR turns studio-grade & `RTF 0.85–0.93` warm); upstream formal human Arabic MOS evaluation remains forthcoming. |

### 3.4 `model_kind = 2` (Legacy Engine Fallback) — `SILMA TTS v1` (Apache-2.0) + `Vocos 24 kHz` (MIT) (`~178 MiB` `.q4aud`)

Demoted strictly to legacy `model_kind = 2` compatibility fallback (live SM8850 CPU profiling measured `50.9–61.6 s` / `RTF 14–16` and unintelligible output without ref-Mel CFG — see [`NO_GO_GRAVEYARD.md`](NO_GO_GRAVEYARD.md) `NG-AUDIO-SILMA-PRIMARY`), still accepted transparently by `q4_tts_open()` for backward compatibility:

1. **Text Front-End (`q4_tts_silma.c`):** UTF-8 character tokenizer preserving **Arabic diacritics (*Tashkeel*: `U+064B..U+065F`, `U+0670`)** alongside Latin/English text and punctuation.
2. **Acoustic Flow-Matching Generator (`SilmaTTS_V1_Small`, Apache-2.0):** `18`-layer F5-TTS Diffusion Transformer (`dim=768`, `12` heads, `ff_mult=2`, `text_dim=512`, `4` ConvNeXt layers) stepped with an Euler/midpoint ODE solver using **F5-TTS Sway Sampling** producing a `100`-bin `24 kHz` log-Mel spectrogram.
3. **Neural Vocoder (`charactr/vocos-mel-24khz`, MIT):** `8`-layer Vocos ConvNeXt (`dim=512`, `inter=1536`) + `ISTFTHead` (`n_fft=1024`, `hop=256`, Hann window overlap-add ISTFT) returning in-memory `24 kHz` mono PCM16 (`nativeSynthesizePcm16`, or `16 kHz` via fast 2-phase 25-tap Hann-windowed sinc 3:2 FIR) or writing PCM16 WAV (`nativeSynthesizeToWav`).

### 3.5 `model_kind = 1` (Compatibility Pack) — `Qwen/Qwen3-ASR-0.6B` / `1.7B` (Apache-2.0, `~390 MB` `.q4aud`)

`q4_asr_open()` auto-dispatches on `hdr.model_kind`, retaining full backward compatibility for existing `Q4AU` v1 `model_kind = 1` **`Qwen3-ASR`** packs (`18L` AuT encoder `d_model=896` + `28L` Qwen3 GQA/RoPE/SwiGLU `151,936`-vocab decoder in `q4_asr_qwen3.c`) through the exact same `JNI_COUNT = 9` surface, while the Android consumer UI presents the clean flagship `Cohere Transcribe 2.0 Nano` (`280.56 MiB`) + `Audar-TTS-V1-Flash Q8_0` (`752.35 MiB`) bundle.

---

## 4. Native Engine & Play Store ELF/JNI Contract (`src_audio/`)

`src_audio/build_audio.sh` builds both native Linux CI binaries (`src_audio/build/test_audio_unit`, `q4-audio-host`) and Android API 35 ARM64 release artifacts (`src_audio/build/libharmony_audio_engine.so`, `src_audio/build/q4-audio`) under strict `-std=c11 -Wall -Wextra -Werror`:

- **Android 16 `16 KB` Page Alignment:** Linked with `-Wl,-z,max-page-size=16384`, enforcing **`PT_LOAD p_align == 0x4000`** on every loadable segment.
- **Zero Vendor Dependencies:** `libharmony_audio_engine.so` links strictly against public Android NDK system libraries (`0` vendor `DT_NEEDED`, `0` `RPATH`/`RUNPATH`).
- **`11/11` JNI Export Surface (`com.harmony.qwen4.service.HarmonyAudioNative`, `harmony_audio_jni.map` — `9` frozen + `2` additive):**
  1. `nativeOpen(asrModelPath, ttsModelPath, nThreads)` — `mmap`-loads `.q4aud` containers, auto-dispatches ASR (`model_kind = 3` `Cohere Transcribe 2.0 Nano` / `2B` or `model_kind = 1` `Qwen3-ASR`) and TTS (`model_kind = 4` `Audar-TTS-V1-Flash + NeuCodec` or `model_kind = 2` `SILMA TTS v1 + Vocos`), verifies header/offsets/SHA-256, and initializes the ARM64 `I8MM`/`SDOT` thread pool.
  2. `nativeClose(handle)` — deterministic `munmap` + `madvise(MADV_DONTNEED)` reclaim and zero-leak teardown (`0 MB` idle audio RAM overhead for `Qwen4`).
  3. `nativeTranscribeWav(handle, wavPath, langHint)` — offline WAV -> UTF-8 transcript + language tag + timestamped segments + RTF JSON.
  4. `nativeSynthesizeToWav(handle, text, langHint, outWavPath, speed)` — offline UTF-8 EN/AR text -> `24 kHz` PCM16 WAV.
  5. `nativeGetCapabilities(handle)` — reports loaded model kinds (`ASR`/`TTS`), NEON `sdot`, `full_duplex_vad`, `sway_sampling`, `streaming_pcm_50hz`, `timestamped_segments`, and `jni_exports` (`11`).
  6. `nativeVadStep(handle, pcm16, sampleRate)` — zero-alloc 20 ms dual-band spectral+energy VAD returning speech probability `0.0f..1.0f` (supports `handle == 0` fallback state).
  7. `nativeVadReset(handle)` — resets adaptive noise-floor and onset/hangover counters on barge-in or turn completion.
  8. `nativeTranscribePcm16(handle, pcm16, sampleRate, langHint)` — zero-disk in-memory PCM16 `ShortArray` -> UTF-8 JSON transcript matching `nativeTranscribeWav` 1:1.
  9. `nativeSynthesizePcm16(handle, text, langHint, speed, odeSteps, useMidpoint, outSampleRate)` — zero-disk in-memory clause synthesis returning mono PCM16 `ShortArray` (`odeSteps <= 0` defaults to `10`-step Euler Sway Sampling; `outSampleRate == 16000` applies pure-C 3:2 low-pass polyphase/sinc resampling `24 kHz -> 16 kHz` for matched-rate speakerphone AEC; `outSampleRate <= 0 || outSampleRate == 24000` returns native `24 kHz` for headphones/export).
  10. `nativeSynthesizePcm16Streaming(handle, text, langHint, speed, odeSteps, useMidpoint, outSampleRate, callback)` *(additive)* — true `50 Hz` (`20 ms`) streaming PCM16 callback driven by incremental `16`/`25`-tok `NeuCodec` + `48`-sample Hann crossfade (`480` samples @ `24 kHz` or `320` @ `16 kHz`), returning immediately on `callback == false`.
  11. `nativeTtsAbort(handle)` *(additive)* — lock-free `_Atomic bool` abort polled every Audar LLM decode step (`~14–16 ms`), `NeuCodec` RoFormer layer, SILMA ODE step, and `20 ms` chunk callback for deterministic `<= 20 ms` barge-in stop (`libharmony_audio_engine.so` `498818a6...`, `11/11` JNI exports, `73/73` ASan/LSan/UBSan PASS).
- **Graceful Fallback:** `HarmonyAudioNative.kt` catches `UnsatisfiedLinkError` cleanly if `libharmony_audio_engine.so` is absent or packs are not installed, falling back to pure-Kotlin VAD and Android system TTS (`OfflineSpeechController`).

---

## 5. Foreground-Only `RECORD_AUDIO` + `MODIFY_AUDIO_SETTINGS` Play Privacy Boundary (`PLAY_PERMS = 11`, `FORBIDDEN_PERMS_COUNT = 0`)

Starting in `v3.0`, Harmony ships Full-Duplex Barge-In on Google Play from Day 1 with **`PLAY_PERMS = 11`** (original `9` + runtime opt-in foreground-only `RECORD_AUDIO` + normal zero-prompt `MODIFY_AUDIO_SETTINGS`) and **`FORBIDDEN_PERMS_COUNT = 0`** ([`PLAY_COMPLIANCE_AND_SECURITY_BOUNDARY.md`](PLAY_COMPLIANCE_AND_SECURITY_BOUNDARY.md)):

- **Runtime Opt-In Foreground-Only `RECORD_AUDIO` + Normal Zero-Prompt `MODIFY_AUDIO_SETTINGS`:**
  - `RECORD_AUDIO` is declared alongside `<uses-feature android:name="android.hardware.microphone" android:required="false" />` so devices without microphones remain installable.
  - `MODIFY_AUDIO_SETTINGS` is a normal (zero-prompt) Android permission required so `AudioManager.MODE_IN_COMMUNICATION` activates hardware speakerphone AEC instead of silently staying in `MODE_NORMAL`.
  - **Prominent First-Time Disclosure:** Before invoking the Android runtime `RECORD_AUDIO` prompt, Harmony presents an explicit on-device consent disclosure (*"100% on-device — your voice never leaves this phone"*).
  - **Zero Background Capture (`0` `FOREGROUND_SERVICE_MICROPHONE`):** Microphone capture runs exclusively while the user actively has the foreground Live Voice dialog open. `AudioRecord`, `AcousticEchoCanceler`, `NoiseSuppressor`, `AudioTrack`, and `clearCommunicationDevice()` are stopped and released immediately on `ON_STOP`, `DisposableEffect.onDispose`, dialog dismissal, screen lock, or Hang Up.
  - **Zero-Telemetry Play Data Safety:** Audio is processed 100% on-device with zero bytes transmitted off-device and zero third-party analytics or STT SDKs -> Play Data Safety declares **No audio data collected or shared**.
- **Zero-Permission Graceful Degradation (If `RECORD_AUDIO` Is Declined):**

| User Capability | Mechanism (Permission Granted vs. Declined) | Offline / Privacy Boundary |
| :--- | :--- | :--- |
| **Full-Duplex Live Voice Barge-In** | Foreground `AudioRecord` + HW AEC/NS + `nativeVadStep` + `nativeTranscribePcm16` + `nativeSynthesizePcm16` (`RECORD_AUDIO` opt-in, `0` background FGS) | 100% ephemeral in-RAM on-device; immediate teardown on `ON_STOP` |
| **Declined-Permission Live Dictation Fallback** | System `RecognizerIntent` (`ACTION_RECOGNIZE_SPEECH`, `0` `RECORD_AUDIO` required) | OS speech dialog handles mic consent directly |
| **Voice Note / Audio File Import** | Android SAF `ACTION_OPEN_DOCUMENT` (`audio/*`) -> `nativeTranscribeWav` (`0` permissions) | 100% on-device ARM64 CPU; zero network upload |
| **Neural Arabic (Tashkeel) + English Playback** | `nativeSynthesizePcm16` / `nativeSynthesizeToWav` -> Android `AudioTrack` (`0` permissions; system TTS fallback if pack omitted) | 100% on-device synthesis |

### Arabic *Tashkeel* & EN/AR Code-Switching Support

- **Arabic Dialects, Lossless *Tashkeel* & EN↔AR Code-Switching TTS:** `Audar-TTS-V1-Flash + NeuCodec` (`model_kind = 4`) speaks Arabic MSA plus Saudi, Gulf, Emirati, Egyptian, and Levantine dialects, English, and mid-sentence AR↔EN code-switching across 6 built-in synthetic voices (`langHint` e.g. `"ar;voice=demo_male_1"`), while Arabic short vowels and gemination marks (*fatha, kasra, damma, sukun, shadda, tanwin*, superscript *alef*) are preserved verbatim across `ClauseStreamSplitter`, UTF-8 tokenization, and both `Audar-TTS-V1-Flash` and `SILMA TTS v1` synthesis.
- **Bilingual Arabic & English Speech Recognition:** `Cohere Transcribe 2.0 Nano`'s `14`-language `16,384`-piece SentencePiece vocabulary (`model_kind = 3`) achieves `4.35%` FLEURS Arabic WER (`4.1×` lower error than `Qwen3-ASR-0.6B`'s `17.99%`) and routes `langHint` (`"auto:ar"` / `"auto:en"`, explicit `"ar"` / `"en"`, optional `",verbatim"` suffix) into its structured 6-token prompt (`<|unklang|>` on `>= 4.0 s` clips for `-5.83 pp` better AR-EN code-switching, explicit locale on `< 4.0 s` short commands, `<|nospeech|>` silence stop); `model_kind = 1` (`Qwen3-ASR`) remains supported for BYOM multilingual packs.

---

## 6. Cross-References

- Verification gates, `ASan`/`UBSan`/fuzz hardening & TCB: [`TRUST.md`](../TRUST.md)
- Play Store permission boundary (`PLAY_PERMS = 11`) & 3-repo OIDC provenance: [`PLAY_COMPLIANCE_AND_SECURITY_BOUNDARY.md`](PLAY_COMPLIANCE_AND_SECURITY_BOUNDARY.md)
- Bidirectional Universal MCP (`AtMe <-> PC/Mac`) workflows: [`UNIVERSAL_MCP_ARCHITECTURE.md`](UNIVERSAL_MCP_ARCHITECTURE.md)
- Engineering roadmap (`v2.1` / `v2.2` / `v3.0`): [`ROADMAP.md`](../ROADMAP.md)

---

## License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE).
