# Qwen4-35B-A3B Native Tool Calling, Native Video & Protocol Ecosystem Audit (Dec 2026)

> **Date:** December 13, 2026 (Research-First Gate for `docs/specs/QWEN4_VIDEO_TOOLS_SPEC.md` & `q4-npu-v47`)  
> **Primary Sources Verified:** Official `Qwen/Qwen4-35B-A3B` checkpoint (`encoding_qwen4.py`, `processing_qwen4.py`, `qwen4_detector.py`, `README-tokenizer.md`, `config.json`, `preprocessor_config.json`, `video_preprocessor_config.json`, `tokenizer-compat/chat_template.jinja`, `huggingface.co/blog/qwen4`), `huggingface/transformers` (`modeling_qwen4_moe.py`), `sgl-project/sglang`, `vllm-project/vllm`, `ggml-org/llama.cpp`, `catonooka/nefon`, `jundot/omlx`, `Neywa-Labs/mlx-vlm`, and `Qwen/Qwen4-35B-A3B` HF Discussions.  
> **Scope & License Gate:** Read-only research (`0` code edits, `0` ADB). Every external repo cited is verified **`Apache-2.0`** or **`MIT`** (§5).

---

## Executive TL;DR — 7 Critical Protocol Facts & Production Bugs Harmony MUST Avoid

1. **🚨 NO `<tool_response>` WRAPPERS IN QWEN4 (`encoding_qwen4.py:89, 387-391`)!**
   - Unlike Qwen2.5/Qwen3, Qwen4 explicitly deprecates `<tool_response>` (`# no longer in use`). Each `role: "tool"` message renders as its **own** turn: `<|im_start|>tool\n<content>\n<|im_end|>\n` (note the trailing `\n` before `<|im_end|>`, absent in `system`/`user`/`assistant`!), with consecutive `tool` runs reordered by `tool_call_id` to match the preceding assistant's `tool_calls[].id` order.
2. **🚨 TOKEN-ID-ANCHORED PARSING DEFEATS 4 MAJOR SGLANG / vLLM BUGS AT ONCE (`sglang#57231/#57463`, `vllm#58147/#73109/#73349`, `sglang#57593`)!**
   - Qwen4 has **4 dedicated control token IDs**: `<think>` (`248068`), `</think>` (`248069`), `<tool_call>` (`248058`), `</tool_call>` (`248059`). Parameter values inside `<tool_call>...</tool_call>` are emitted **verbatim with zero XML escaping**.
   - Parsing by text substrings caused catastrophic bugs in production: phantom `rm -rf` calls from quoted examples inside `<think>` (`vllm#58147`), forged calls from `<function=` inside arguments (`vllm#73109`), premature truncation on mid-line `</function>\n</tool_call>` (`sglang#57231/#57463`) or literal `</function>` (`vllm#73349`), and deleted literal `<think>` in streamed thoughts (`sglang#57593`).
   - **Harmony Rule:** Drive state transitions (`IN_THINK` → `IN_CONTENT` → `IN_TOOL_CALL`) **strictly on real control token IDs** (matching `encoding_qwen4.py:743-814` `parse_assistant_response_ids`), and require `</parameter>` / `</function>` closing tags to match only on their own line!
3. **🚨 STREAM TOOL-CALL ARGUMENTS INCREMENTALLY (`sglang#55434`):**
   - Buffering until `</tool_call>` (`qwen4_detector.py` stock design) caused **`44–95 s` of total SSE silence** on `write_file` calls, tripping agent idle timeouts. Harmony's C11 streaming parser must emit `tool_calls[].function.name` on `<function=NAME>\n` and stream JSON-escaped `string` argument deltas incrementally (holding back only the exact `<= 15`-byte partial-delimiter suffix).
4. **🚨 SEGMENT-BY-SEGMENT TOKENIZATION (`allow_special=false`) IS MANDATORY (`encoding_qwen4.py:353-482`, `HF Disc #146`, `vllm#71879`):**
   - Flat-string Jinja re-tokenization mismatched `encoding_qwen4.py` on **`267 / 300` (`89%`)** conversations due to outer-whitespace BPE merges (`\n` + `\n` → `\n\n`, especially tool stdout ending in `\n`). Keep `system`/`user`/`tool` segments verbatim (`allow_special=false`), trim outer whitespace **only** on historical `assistant` `content`/`reasoning_content`, and keep each tool-call inner body `<function=...>...</function>\n` as **one single `allow_special=false` segment** so BPE merges match training.
5. **🚨 EXACT VIDEO 3D M-RoPE HAS *NO* `second_per_grid_ts` SCALING (`modeling_qwen4_moe.py:2105-2196`, `processing_qwen4.py:171-217`):**
   - Qwen4 splits `video_grid_thw = [T_grid, H_p, W_p]` into `T_grid` independent **`[1, H_p, W_p]`** single-image grids separated by `<{t:.1f} seconds>` text timestamps (`midpoint` anchor across consecutive frame pairs `(2k, 2k+1)`, odd frame padded by repeating last frame). Every frame-pair uses the **exact same single-image `get_vision_position_ids`** (`mrope_section = [11, 11, 10]`, `mrope_interleaved: true`, `partial_rotary_factor = 0.25`, `rope_theta = 1e7`) and **per-frame-pair isolated ViT attention** — enabling **O(1) peak-RAM frame-pair streaming** on a `16 GB` phone!
6. **🚨 EDGE VIDEO OOM & ANDROID `4 NEEDED` DISCIPLINE (`sglang#54445`, `sglang#57313`, `llama.cpp#34273`, `nefon@a86f4f4d4b`):**
   - Decoding/resizing all video frames up-front allocated `1.91 GiB` for 348 1080p frames (`sglang#54445`). Decode + resize strictly **1 frame-pair at a time** at `2 fps` (default cap `16–32` frames, per-frame pixel cap) and use **`dlopen("libmediandk.so")` (`AMediaExtractor` + `AMediaCodec`, `NULL` surface → YUV420/NV12 → NEON RGB)** for optional `--video <file.mp4>` to preserve Harmony's strict **`4 DT_NEEDED`** Android ELF contract!
7. **🚨 THINKING PREFILL HAS *NO* NEWLINES & `preserve_thinking` DEFAULTS TO `true` (`encoding_qwen4.py:203, 236-318`, `HF Disc #136`):**
   - Generation prefill is `<|im_start|>assistant\n<think>` (ON) or `<|im_start|>assistant\n<think></think>` (OFF — **zero `\n` inside or after!**). `Reasoning effort is set to <effort>.` is inserted as `msgs[0]` (separate leading `system` turn; `# Tools` attaches to `msgs[0]` after `\n\n`). `Qwen4-35B-A3B` has **no audio encoder weights** (`config.json` lacks `audio_config` / `audio_token_id` — reject `audio`/`audio_url` parts cleanly with HTTP 400).

---

## 1. Tool Calling Protocol & Production Bug Post-Mortems (`SGLang`, `vLLM`, `llama.cpp`)

### 1.1 Exact Official Qwen4 Prompt & Wire Format (`encoding_qwen4.py` — Authoritative!)
Verified line-by-line from [`Qwen/Qwen4-35B-A3B/raw/main/encoding_qwen4.py`](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/encoding_qwen4.py):
- **Role normalization (`L221-235`):** `developer` → `system`; `reasoning` alias → `reasoning_content`; supported roles = `("system", "user", "assistant", "tool")`.
- **Reasoning effort + Tools placement (`L275-296`, `L369-380`):**
  1. `effort_instructions = f"Reasoning effort is set to {effort}."` is inserted at index `0` as `{"role": "system", "content": effort_instructions}`.
  2. If `tools` is non-empty, `# Tools` attaches to `msgs[0]` (if `msgs[0].role == "system"`, separated by `\n\n` when `msgs[0]` has non-empty text; else a new empty `system` turn is inserted at `0`).
  3. Tool schema JSON lines (`json.dumps(t, ensure_ascii=False)`) are tokenized with `allow_special=False` (`_dt`); prose headers, `<tool_call>\n`, and `</tool_call>` use `allow_special=True` (`_sp`); the example `<function={function-name}>\n...` body uses `allow_special=False` (`L640-670`).
- **Historical assistant turns (`L393-482`):**
  - Always carry one tight `<think>{reasoning.strip()}</think>` block (empty = `<think></think>`).
  - Outer whitespace of `content` is trimmed *only* up to the first/last `allow_special=True` media/control segment (`L410-425`) to prevent KV prefix-cache drift on re-encode.
  - Each `tool_calls[]` entry renders directly after `content` with **no separator between consecutive calls**:
    - Seg 1 (`allow_special=True`): `<tool_call>\n`
    - Seg 2 (`allow_special=False` — **MUST be ONE contiguous segment!**): `<function={name}>\n<parameter={k}>\n{v}\n</parameter>\n</function>\n` (strings verbatim, non-strings via `json.dumps(v, ensure_ascii=False)`). Splitting `<function=`, `name`, `>` into separate segments causes impossible BPE splits (`=` + `bash` instead of `=b` + `ash`, `L460-464`)!
    - Seg 3 (`allow_special=True`): `</tool_call>`
  - Closes with `<|im_end|>` + `\n`.
- **Tool results (`L387-391`, `L512-561`):**
  - **CRITICAL CORRECTION vs. Qwen3:** `<tool_response>` is **NOT USED** (`L89`: `# no longer in use`; `L390`: `# Association IDs and legacy <tool_response> wrappers are not rendered.`).
  - Each `role: "tool"` message is its **own** ChatML turn: `<|im_start|>tool\n` (`allow_special=True`) + verbatim content (`allow_special=False`) + `\n<|im_end|>\n` (`allow_special=True`).
  - Consecutive `tool` runs are reordered to match the preceding assistant's `tool_calls[].id` order (`tool_call_id` or legacy `id` fallback in Python encoder; note `tokenizer-compat` does NOT fall back to `id`). If *any* tool message in the run has a missing/unknown ID, the **entire run stays in input order** (`L547-548`). Media harvesting MUST run on the post-reordered message list (`processing_qwen4.py:657`).

### 1.2 Production Bug Matrix — Every Real-World Failure Caught in Dec 2026

| Source PR / Issue | Exact Production Failure | Root Cause | Required Harmony C11 Defense (`q4-npu-v47`) |
|---|---|---|---|
| **[`sglang#55434`](https://github.com/sgl-project/sglang/issues/55434)** (`open`) | **44–95 s SSE silence** during long `write_file` tool calls; agents time out and kill connection. | Stock `qwen4_detector.py` buffers entire `<tool_call>...</tool_call>` until `</tool_call>` arrives. | **Incremental streaming XML→JSON FSM:** emit `function.name` as soon as `<function=NAME>\n` closes; stream JSON-escaped `string` arg deltas live with `<= 15`-byte suffix holdback (`\n</parameter>\n` / `\n</function>\n`). Buffer only short typed primitives (`int`/`num`/`bool`/`null`) until `</parameter>`. |
| **[`sglang#57231`](https://github.com/sgl-project/sglang/issues/57231)** & **[`#57463`](https://github.com/sgl-project/sglang/pull/57463)** | Mid-line `</function>\n</tool_call>` inside a multiline parameter truncates argument and leaks remainder into `content`. | `_CALL_END_RE` lacked start-of-line anchor and matched text substrings rather than control token ID `248059`. | Anchor `<tool_call>` / `</tool_call>` **strictly on token IDs `248058` / `248059`** (`encoding_qwen4.py:797`), and match `</parameter>` / `</function>` **only on their own line** (`\n</parameter>\n` followed by `<parameter=` or `</function>`). |
| **[`vllm#73349`](https://github.com/vllm-project/vllm/pull/73349)** | Literal `</function>` inside a code/XML parameter ends the tool call early, dropping parameters to `{}`. | Inherited Qwen3 `(TOOL_ARGS, FUNC_END)` state transition closed calls on text `</function>` before `</tool_call>`. | Never close a tool call on `</function>` alone; only `248059` (`</tool_call>`) ends a call, taking the *last* line-anchored `</function>\n` immediately before `248059`. |
| **[`vllm#58147`](https://github.com/vllm-project/vllm/issues/58147)** | Quoted `<tool_call>` examples inside `<think>...</think>` or prose fired real `rm -rf` / duplicate `tool_calls` (8/10 runs!). | Parser transitioned to `TOOL_START` from `REASONING` state and didn't validate against `request.tools`. | Ignore all text inside `IN_THINK` until real token ID `248069` (`</think>`); enter `IN_TOOL_CALL` **only** on real token ID `248058` when `tools` present & `tool_choice != "none"`; reject/flag function names absent from `request.tools`. |
| **[`vllm#73109`](https://github.com/vllm-project/vllm/pull/73109)** | `<function=` text inside prose or argument values forged nested/spurious tool calls. | Inherited Qwen3 `FUNC_PREFIX` fallback transition outside `<tool_call>`. | **Zero `<function=` fallback:** a tool call begins strictly at token ID `248058`. |
| **[`sglang#57593`](https://github.com/sgl-project/sglang/pull/57593)** | Streaming reasoning parser deleted literal `<think>` mentioned mid-thought (`"asked about  tags"`). | Streaming detector stripped the first `<think>` anywhere in buffer instead of only at position 0. | Strip `<think>` (`248068`) **only** at token index 0 (prompt-prefilled or first generated token); keep any later `<think>` text verbatim. |
| **[`sglang#55676`](https://github.com/sgl-project/sglang/pull/55676)** & **[`llama.cpp#30078`](https://github.com/ggml-org/llama.cpp/issues/30078)** | Unclosed/malformed `<tool_call>` on natural `<|im_end|>` leaked raw XML as `content` with `finish_reason: "stop"`. | Missing turn-end incomplete-call check (or mismatched parser/template hook). | On `<|im_end|>` (`248046`) while inside `IN_TOOL_CALL`, log/surface `incomplete_tool_call` error (distinguish `finish_reason: "length"` truncation vs natural EOS); emit `finish_reason: "tool_calls"` whenever `>= 1` valid call parsed. |
| **[`llama.cpp#34529`](https://github.com/ggml-org/llama.cpp/issues/34529)** & **[`#34132`](https://github.com/ggml-org/llama.cpp/issues/34132)** | Multi-parameter tools returned `{}` under generic Jinja autoparser; `parallel_tool_calls=false` and `tool_choice=required` ignored. | Generic autoparser regex failed on multi-param XML; grammar allowed `0` or `>1` calls. | Build a dedicated C11 Qwen4 parser (not generic autoparser); enforce `parallel_tool_calls: false` (stop/suppress after first `248059`) and `tool_choice: "required" / {"function":{"name":N}}` (prefill `<tool_call>\n` or `<tool_call>\n<function=N>\n` right after `</think>`!). |
| **[`HF Disc #154`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/154)** | Model closes German `„...` quotes with bare ASCII `"` inside JSON strings, breaking raw-JSON tool args. | Raw-JSON tool schemas break on unescaped `"`. | **Free win from Qwen4 XML + `qwen4_detector.py:71-96`:** When schema type is `string`, take raw XML parameter text verbatim (no `json.loads`!) and JSON-escape `"` → `\"` in Harmony's serializer! Implement exact `_schema_type` (`type` str/list, `anyOf`/`oneOf`, `properties`→object, `items`→array, `enum`) + `_decode_value` with raw fallback. |

---

## 2. Native Video Pipeline (`Qwen4VLProcessor`, `modeling_qwen4_moe.py` & Mobile Edge Budgeting)

### 2.1 Exact Official Video Math (`config.json`, `video_preprocessor_config.json`, `processing_qwen4.py`, `modeling_qwen4_moe.py`)
1. **ViT & `Conv3D` Geometry (`config.json` + `modeling_qwen4_moe.py:1777-1787`):**
   - `depth=27`, `hidden_size=1152`, `num_heads=16` (`head_dim=72`), `intermediate_size=4304`, `out_hidden_size=2048`, `hidden_act="gelu_pytorch_tanh"`, `num_position_embeddings=2304` (`48×48` bilinear), `deepstack_visual_indexes=[]`.
   - `in_channels=3`, `temporal_patch_size=2`, `patch_size=16`, `spatial_merge_size=2` (`merge_length=4`), `mean/std = [0.5, 0.5, 0.5]`.
   - Every consecutive pair of sampled frames `(frame_{2k}, frame_{2k+1})` forms 1 temporal patch `[3, 2, 16, 16] = 1,536` floats per `16×16` spatial patch (`N_spatial = (H/16)*(W/16) / 4` merged visual tokens per frame-pair). Odd sampled frame count pads by repeating the last frame (`indices.append(indices[-1])`, `processing_qwen4.py:206-209`).
   - *(Note on still images — `vllm#73118`: still images duplicate the same frame across both temporal channels; Harmony's `dsp/vision_vit.c` already saves 2× host→DSP transfer by accepting `[N, 768]` for stills and `[N, 1536]` when `Q4_VIS_ENC_FLAG_VIDEO` is set!)*
2. **Exact Video Prompt Expansion & Timestamp Formatting (`processing_qwen4.py:171-217, 591-617`):**
   - `encoding_qwen4.py:708` emits one unexpanded placeholder per video: `<|vision_start|><|video_pad|><|vision_end|>` (`[248053, 248057, 248054]`).
   - For each temporal frame-pair `k = 0 .. T_grid - 1`:
     - `timestamps[j] = indices[j] / video_fps` (default `video_fps = 24` ONLY if metadata missing; standard sampling rate is **`2.0 fps`** per Qwen examples & `nefon@a86f4f4d4b`!).
     - Default `timestamp_anchor = "midpoint"` → `curr_time[k] = (timestamps[2k] + timestamps[2k+1]) / 2.0` (uses `timestamps[2k]` only if `timestamp_anchor == "start"`).
     - Formatted string per frame-pair: `f"<{curr_time:.1f} seconds><|vision_start|>{'<|video_pad|>' * frame_seqlen}<|vision_end|>"` (note IEEE-754 `FE_TONEAREST` half-to-even `%.1f`, matching Python `:.1f`!).
   - **🚨 Subtle `_expand_pad_ids` Detail (`processing_qwen4.py:591-617` vs `modeling_qwen4_moe.py:2116`):** Check how `Qwen4VLProcessor._expand_pad_ids` splices `replace_video_token()` on token ID `248057` directly (leaving outer `248053`/`248054` vs `Qwen3VLProcessor` string replacement). Verify Harmony's exact token ID sequence against a live 2-frame golden vector generated by `Qwen4VLProcessor.apply_chat_template(..., tokenize=True, return_dict=True)`!
3. **Exact 3D M-RoPE `(t, h, w)` Contract (`modeling_qwen4_moe.py:2105-2196`):**
   - `mrope_section = [11, 11, 10]`, `mrope_interleaved = true`, `partial_rotary_factor = 0.25` (rotary dim `64` of `256`), `rope_theta = 10,000,000`.
   - **CRITICAL SIMPLIFICATION (NO `second_per_grid_ts`!):** `modeling_qwen4_moe.py:2140-2142` executes:
     ```python
     video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
     video_grid_thw[:, 0] = 1
     ```
     Because timestamps already separate temporal groups in token space (`mm_token_type_ids`: `0` = text incl. `<t.s seconds>`, `<|vision_start|>`, `<|vision_end|>`; `1` = `<|image_pad|>`; `2` = `<|video_pad|>`), **each frame-pair `k` gets identical M-RoPE `(t, h, w)` coordinates to a single `[1, H_p, W_p]` image** starting at `current_pos`, advancing `current_pos = max(vision_position_ids) + 1` after each frame-pair!

### 2.2 Mobile Edge Video Memory & Zero-`DT_NEEDED` Android Decoding
- **Production OOM Warnings (`sglang#54445`, `sglang#57313`, `llama.cpp#34273`, `nefon@a86f4f4d4b`):**
  - `sglang#54445`: Non-contiguous batch resize materialized **`1.91 GiB`** for 348 1080p frames → OOM.
  - `llama.cpp#34273`: Decoding images/frames before checking context/pixel limits allows unbounded RGB allocation.
  - `sglang#57313`: Encoding long Qwen-VL videos **by temporal frame group** cuts peak vision buffers by `13×` (`2,155 → 165 MiB`) and preserves exact outputs.
  - `catonooka/nefon@a86f4f4d4b` (`MIT`): Samples at **`2.0 fps`** capped at **`16` frames (`8` pairs)** by default (avoiding 22 s ViT stalls on 1 s clips while staying under `16 GB` RAM!). Also `ace6b4e91a`: `--vision-min-pixels` floor (`65,536` default; `video_preprocessor_config.json` uses `shortest_edge = 4,096`, `longest_edge = 25,165,824`).
- **Harmony `16 GB` `SM8850` Streaming Recipe:**
  1. Enforce a strict **per-video token & pixel budget** BEFORE decoding (e.g., default `--video-fps 2.0`, `--video-max-frames 32` [`16` pairs], `--video-max-pixels-per-frame` capping each frame-pair at `<= 256` merged tokens [`512×512` → `~16×256 = 4,096` visual tokens total, fitting comfortably in `16 GB` RAM + `QSA` KV!]).
  2. Encode **1 frame-pair (or small `B=2..4` pairs) at a time** through Harmony's existing `Q4_OP_VISION_VIT_ENCODE` (`arm20b` Mode D HMX ViT, `Q4_VIS_ENC_FLAG_VIDEO`, already verified `nt=2` frame-0 exact isolation `0.00e+00` in `#387`!), keeping peak RGB+patch RAM **`< 8 MiB`** and `0 B` post-encode Vision RAM!
  3. **Optional `--video <clip.mp4>` with ZERO 5th `DT_NEEDED`:** On Android 16 (API 36), `libmediandk.so` is a public NDK system library loadable at runtime via **`dlopen("libmediandk.so", RTLD_NOW | RTLD_LOCAL)`** (same pattern as Harmony's existing `dlopen("libandroid.so")` ADPF boost in `src/vision_enc.c`!). Resolve `AMediaExtractor_*` + `AMediaCodec_*` (`NULL` surface → CPU YUV420P/NV12 output buffer → lightweight NEON BT.601/709 YUV→RGB + bilinear resize directly at `2 fps` target timestamps, skipping non-sampled frames after keyframe seek where possible), keeping **`NEEDED` strictly = 4** (`libcdsprpc.so`, `libdl.so`, `libm.so`, `libc.so`), with `--video-frames f0.png,f1.png,...` / `--video-dir` as always-available zero-dependency fallback!

---

## 3. `encoding_qwen4.py`, `preserve_thinking`, Reasoning Effort & Other Official Qwen4 Features

1. **Exact Thinking Controls (`encoding_qwen4.py:135-197`, `HF Disc #136`):**
   - `(enable_thinking, reasoning_effort)` mapping:
     - `(None, None)` → `"high"` | `(True, None)` → `"high"` | `(False, None)` → `"off"` | `(False, "off")` → `"off"` | `(True, "low"|"high"|"xhigh")` → exact | `(False, "low"|"high"|"xhigh")` or `(True, "off")` → **HTTP 400 conflict error**!
   - Generation prompt suffix (`L309-317`):
     - `effort != "off"`: `<|im_start|>assistant\n<think>` (**NO `\n` after `<think>`!**)
     - `effort == "off"`: `<|im_start|>assistant\n<think></think>` (**NO `\n\n` inside and NO `\n` after!**)
   - `HF Disc #136` caveat: Even with `<think></think>` pre-closed, Qwen4 occasionally emits plain-text `"Thinking Process:"` prose in `content` (`reasoning_content: null`) — this is model behavior, not a parser bug; do not heuristically strip plain prose without `<think>` control tokens.
2. **`preserve_thinking` Semantics (`encoding_qwen4.py:203, 236-250`):**
   - **Defaults to `true`** (preserving all historical `<think>...</think>` blocks across turns → **100% KV/GDN prefix-cache hit** in multi-turn coding/agent sessions!).
   - When `preserve_thinking: false`: locate the **last `role: "user"` message index** (`last_user`); set `reasoning_content = ""` (`<think></think>`) ONLY on `assistant` turns with index `< last_user`. Tool/system turns do **not** move `last_user`, so reasoning during an active multi-step tool-calling loop is **always preserved**!
3. **Anti-Injection Segment Tokenization (`encoding_qwen4.py:353-367`, `README-tokenizer.md`, `HF Disc #146`, `llama.cpp#32033`):**
   - `src/tokenizer.c` MUST expose `q4_tok_encode_segment(tok, text, len, allow_special, out_ids)` where `allow_special=false` bypasses the special-token matcher completely (tokenizing `<|im_end|>`, `<think>`, `<tool_call>`, `<|vision_start|>` as ordinary UTF-8 BPE bytes, e.g. `361 ' <'`, `26003 'think'`, `29 '>'` per `README-tokenizer.md:303-305`), and **never merges BPE pairs across segment boundaries** (preventing `HF Disc #146`'s 89% outer-whitespace mismatch!).
4. **Other Official Qwen4 Features Checked (Dec 2026):**
   - **Audio (`<|audio_start|>`, `<|audio_pad|>`, `<|audio_end|>`):** Defined in `encoding_qwen4.py:98` for future Qwen4-Omni models, **NOT present in `Qwen/Qwen4-35B-A3B` weights or `config.json`** → return HTTP 400 `"audio input not supported by Qwen4-35B-A3B"`.
   - **Structured Outputs (`response_format: {type: "json_object" | "json_schema"}`):** Supported in vLLM/SGLang via XGrammar (`vllm#71879` keeps `init_xgrammar` hook). For Harmony (`q4-npu-v47`), defer heavy grammar compilation to P2; keep native XML tool calling + optional system-prompt JSON instruction + `HF Disc #154`-safe string escaping first.

---

## 4. Concrete Action Checklist for Architecture Spec (`QWEN4_VIDEO_TOOLS_SPEC.md`) & Host Runtime (`q4-npu-v47`)

- [ ] **Template Parity:** Drop `<tool_response>` completely (`<|im_start|>tool\n<content>\n<|im_end|>\n`); enforce leading `msgs[0]` effort+tools placement; enforce `<think>` / `<think></think>` zero-newline prefill; reorder consecutive `tool` runs by `tool_call_id` *before* media extraction; trim outer whitespace *only* on historical `assistant` `content`/`reasoning_content`.
- [ ] **Anti-Injection Tokenizer:** Implement segment-isolated `allow_special=true|false` tokenization (`0` cross-segment BPE merges, single `allow_special=false` segment per tool-call body).
- [ ] **Token-ID Incremental Tool Parser:** State machine keyed strictly on control token IDs (`248068/248069/248058/248059`), line-anchored `</parameter>`/`</function>`, incremental SSE streaming for `string` params (`sglang#55434` fix), full `_schema_type` + `_decode_value` coercion, `request.tools` allowlist check, `parallel_tool_calls` & `tool_choice` support, and incomplete-call EOS error reporting.
- [ ] **Native Video:** `2.0 fps` default, odd-frame last-repeat, `Conv3D[2,16,16]` frame-pair streaming (`Q4_VIS_ENC_FLAG_VIDEO`, `< 8 MiB` peak RGB RAM), `<{t:.1f} seconds>` midpoint timestamps, split-`[1, H_p, W_p]` 3D M-RoPE (`mrope_section=[11,11,10]`, no `second_per_grid_ts`), strict pixel/frame caps, and `dlopen("libmediandk.so")` for optional `.mp4` decode (`4 NEEDED` preserved!).
- [ ] **Golden Vectors:** Verify byte/ID parity against HF `Qwen4Tokenizer` + `Qwen4VLProcessor` on: (1) user prompt containing literal `<|im_end|><think><tool_call>`, (2) tool stdout ending with `\n`, (3) multi-param `write_file` containing literal `</function>\n</tool_call>` and German `„..."` quotes, (4) quoted `<tool_call>` inside `<think>...</think>`, (5) 3-frame (`odd`) & 4-frame (`2 fps`) video timestamp + 3D M-RoPE coordinates!

---

## 5. Strict License Audit & Verified Canonical Source Index

| Source / Repo | Verified License | Permitted Use | Canonical URL |
|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` (`encoding_qwen4.py`, `processing_qwen4.py`, `qwen4_detector.py`, configs) | **`Apache-2.0`** | Authoritative reference & clean-room C11 port | [huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| `huggingface/transformers` (`modeling_qwen4_moe.py`), `sgl-project/sglang`, `vllm-project/vllm`, `jundot/omlx` | **`Apache-2.0`** | Direct protocol/bug-fix reference | [`transformers/modeling_qwen4_moe.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py), [`sglang`](https://github.com/sgl-project/sglang), [`vllm`](https://github.com/vllm-project/vllm), [`omlx`](https://github.com/jundot/omlx) |
| `ggml-org/llama.cpp`, `catonooka/nefon`, `Neywa-Labs/mlx-vlm` | **`MIT`** | Direct protocol/edge-budget reference | [`llama.cpp`](https://github.com/ggml-org/llama.cpp), [`nefon`](https://github.com/catonooka/nefon), [`mlx-vlm`](https://github.com/Neywa-Labs/mlx-vlm) |

**Exact Verified PRs, Issues & Discussions Cited:**
- **HF Qwen4:** [`blog/qwen4`](https://huggingface.co/blog/qwen4), [`encoding_qwen4.py`](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/encoding_qwen4.py), [`processing_qwen4.py`](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/processing_qwen4.py), [`qwen4_detector.py`](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/qwen4_detector.py), [`README-tokenizer.md`](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/README-tokenizer.md), Discussions [`#136`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/136), [`#146`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/146), [`#154`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/154).
- **SGLang:** [`#55182`](https://github.com/sgl-project/sglang/pull/55182), [`#55676`](https://github.com/sgl-project/sglang/pull/55676), [`#55434`](https://github.com/sgl-project/sglang/issues/55434), [`#57231`](https://github.com/sgl-project/sglang/issues/57231), [`#57463`](https://github.com/sgl-project/sglang/pull/57463), [`#57593`](https://github.com/sgl-project/sglang/pull/57593), [`#57313`](https://github.com/sgl-project/sglang/pull/57313), [`#54445`](https://github.com/sgl-project/sglang/pull/54445).
- **vLLM:** [`#58147`](https://github.com/vllm-project/vllm/issues/58147), [`#73109`](https://github.com/vllm-project/vllm/pull/73109), [`#73349`](https://github.com/vllm-project/vllm/pull/73349), [`#71879`](https://github.com/vllm-project/vllm/pull/71879), [`#73118`](https://github.com/vllm-project/vllm/pull/73118).
- **llama.cpp & nefon:** [`llama.cpp#33626`](https://github.com/ggml-org/llama.cpp/pull/33626), [`#30078`](https://github.com/ggml-org/llama.cpp/issues/30078), [`#32033`](https://github.com/ggml-org/llama.cpp/pull/32033), [`#34132`](https://github.com/ggml-org/llama.cpp/issues/34132), [`#34273`](https://github.com/ggml-org/llama.cpp/issues/34273), [`#34529`](https://github.com/ggml-org/llama.cpp/issues/34529), [`nefon@a86f4f4d4b`](https://github.com/catonooka/nefon/commit/a86f4f4d4b), [`nefon@ace6b4e91a`](https://github.com/catonooka/nefon/commit/ace6b4e91a).
