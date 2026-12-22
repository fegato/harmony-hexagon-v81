# Qwen4-35B-A3B, DFlash2, GSQ-RCO & SM8850 Hexagon v81 — Verified Online Research (Dec 8, 2026)

> **Scope:** Primary-source verification across `Qwen/Qwen4-35B-A3B` (incl. Dec 7, 2026 MTP update), Dec 2026 quantization ecosystem (`GSQ-RCO`, Unsloth Dynamic v3.1, Basalt, Strata, Radiance, oQ4e, FP8/NVFP4), `DFlash2` (`RadixArk/Qwen4-35B-A3B-Dflash2`), Snapdragon 8 Elite Gen 5 (`SM8850` / Hexagon v81 / Adreno 840 / Oryon Gen 3 SME), and Paolo Rosson's (`@redp314`) Dec 7, 2026 Fold 8 showcase. Every equation and tensor constant below was fetched directly from upstream source files, Hugging Face APIs, GitHub PRs, or arXiv on **2026-12-08**.
> **Companion doc (user's prior work — Diamond `v1→v3`, `volta-moe-lab`, `llm.asm` mapped to `SM8850`):** [PRIOR_WORK_DIAMOND_ASM.md](../docs/PRIOR_WORK_DIAMOND_ASM.md).

---

## Executive TL;DR — Top Surprises & Plan-Changing Catches

1. **`DFlash2` `CandidateSelector` does NOT skip the 248K `lm_head`!** Contrary to our earlier assumption in board `#11`, upstream `z-lab/dflash/dflash/model.py` runs the **full** `output_head` (`[7, 2048] @ [2048, 248320]`) first, takes `topk(k=16)`, and then uses the rank-256 `predecessor_codebook`/`successor_codebook` (254.3 MB BF16 total) as a sequential 7-step **Markov path reranker**. However, running `lm_head` once batched at `M=7` amortizes reading `output.weight` 7×, and the two codebooks only touch ~60 KB/step (safe to keep in host RAM or Q8_0).
2. **`DFlash2` tap source gotcha (`llama.cpp#33879`):** `RadixArk/Qwen4-35B-A3B-Dflash2` was trained on **`attn_mix.cur`** (the post-`attn_hyper_connection` mixed 2048-dim stream), **NOT** the 4-stream residual mean. Tapping the mean cuts teacher-forced acceptance from **1.630 → 0.852 tokens/block** (~25%+ slower decode).
3. **Dec 7, 2026 MTP update closes the gap with (and often beats!) DFlash2:** On an RTX 5090 (Basalt NVFP4 A/B/B/A), the updated `2026-12-07` MTP weights boosted single-stream decode from **460→529 tok/s** (conversation), **636→1,052 tok/s** (structured), and **399→437 tok/s** (prose) — **beating DFlash2** on conversation (469) and prose (346) and tying it on structured output (1,060), with zero `CandidateSelector` codebooks and only **0.49 GB** (Q4_K) for `blk.40`.
4. **`ggml-hexagon 2.0` (`llama.cpp#32582`, Nov–Dec 2026) already exposes Hexagon v81 INT8 `Deep-HMX 64C` (`U8×S8`) assembly!** Both `activation.ub = mxmem(...):deep[:cm]` and `weight.b = mxmem(...):deep` are live in upstream `hmx-utils.h`, alongside **online Rudin-Shapiro-32 FWHT** (`#33347`, cutting real-text W8A8 KLD by **3.2×–3.9×**), chunked HMX Gated DeltaNet (`#33831`), `dsv4-hc-ops.c`, and `lightning-indexer-ops.c`.
5. **`HEXAGON_Tools 21.0.04` (our exact Docker compiler!) has a silent `qf32` branch PHI miscompile (`llama.cpp#34016`, Dec 7, 2026):** Holding an `HVX_Vector` of `qf32` across an `if` branch emits `vadd.sf` directly on raw `qf32` bits → `~1e31` / `NaN` at `-O2`/`-O3`. Always convert `qf32 → sf` unconditionally *before* branching.
6. **Five subtle Qwen4 math quirks verified from `modeling_qwen4_moe.py` & `qwen4exp.cpp`:**
   - `ple_layer_ids: [2]` is **1-indexed** → **0-indexed `layer_idx = 1` (`blk.1`) ONLY**.
   - Gated DeltaNet output gate is **`sigmoid` (NOT `silu` like Qwen3.5!)**.
   - PLE/Engram `conv1d` is **dilated by `ngram_size = 3`** (`kernel=4`, so `state_len = (4-1)*3 = 9`, NOT 3!), and its gate applies a **signed square root** `sign(g)*sqrt(max(|g|, 1e-6))` before `sigmoid`.
   - Hyper-Connections (`GatedResidual`) are **NOT** DeepSeek Sinkhorn mHC — no cross-stream `H_res` matrix; divides by `hc_count=4` inside `silu`/`sigmoid`, averages across 4 streams, injects with `2 * sigmoid(...)`.
   - **Norm weight trap:** HF Safetensors stores zero-centered `(1 + w)` for `Qwen4MoeTextRMSNorm` (but plain `w` for `RMSNormGated`!); **GGUF already adds `+1.0` during conversion** — do NOT add `+1` twice when reading GGUF! Also `blk.40.nextn.hnorm` is a **single 8192-dim RMSNorm**, NOT grouped by 2048!
7. **RCO surprise on layer sensitivity:** **`blk.1` (the Engram layer) is the *least* sensitive expert layer** (`IQ1_M` gate/up, `IQ2_XXS` down in `GSQ-RCO IQ3_XXS`), while middle-to-late layers (`blk.15..39`) and **`ffn_down_exps`** everywhere demand the highest bits. Meanwhile, official `Qwen4-35B-A3B-FP8` and `RadixArk/NVFP4` keep **100% of dense non-expert layers in BF16**.
8. **Engram on UFS 4.1 (`O_DIRECT`):** Each token performs **16 independent random row gathers** across 160M rows. Because a single 128-dim row is 256 B (`BF16`), 136 B (`Q8_0`), or 72 B (`IQ4_NL`), all three issue the **exact same 16 × 4 KB `O_DIRECT` IOPS per token**. With 295 GB free UFS, storing **`BF16` (40.96 GB)** or **`Q8_0` (21.76 GB, identical 0.0352 KLD to BF16 per Unsloth)** gives lossless Engram quality at zero extra RAM or IOPS (while `Q1_0` causes severe multilingual KLD spikes).

---

## 1. `Qwen/Qwen4-35B-A3B` Official Architecture & Dec 7, 2026 Updates

**Primary sources:**
- `https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json` (released 2026-12-03; MTP updated 2026-12-07/08, commits `e45bb952` & `c93e56b8`)
- `https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` (PR `#51678`) & `configuration_qwen4_moe.py`
- `https://github.com/ggml-org/llama.cpp/pull/33626` (merged `2026-12-03T18:18:57Z`), `src/models/qwen4exp.cpp`, `conversion/qwen4exp.py`

### 1.1 Exact Parameter & `config.json` Layout

| Field | Value | Notes |
|---|---|---|
| `architectures` / `model_type` | `Qwen4MoeForConditionalGeneration` / `qwen4_moe` | Text sub-model: `qwen4_moe_text`; llama.cpp arch: `qwen4exp` |
| Total checkpoint size (BF16) | `113,646,523,896` bytes (`1,466` keys, 33 shards) | `56.823B` total params |
| Text backbone | `35.038B` (`34.53B` excl. `token_embd`) | `~3.0–3.8B` active per token; routed experts = `32.2B` |
| PLE n-gram table (Engram) | `20,480,458,752` (`160,003,584 × 128`) | `40.96 GB` BF16, 128 shards (`split_ngram_parts=128`) |
| MTP head (`blk.40`) | `0.859B` weights (card calls `~2B` incl. shared head ref) | `1.72 GB` BF16 / `0.92 GB` Q8_0 / `0.49 GB` Q4_K |
| Vision encoder (ViT) | `0.447B` (27 layers, `1152→4304→2048`, patch 16, merge 2×2) | Unmodified Qwen3-VL ViT (`0.90 GB` BF16 `mmproj`) |
| `num_hidden_layers` | `40` | `10 × (3 × Gated DeltaNet → MoE, 1 × QSA → MoE)`; QSA at `layer_idx ∈ {3,7,11,15,19,23,27,31,35,39}` |
| `hidden_size` / `vocab_size` | `2048` / `248320` (untied `tie_word_embeddings=false`) | `bos=eos=248044`, `image=248056`, `video=248057` |
| `max_position_embeddings` | `1,048,576` (1M native) | `rms_norm_eps = 1e-6`, `hidden_act = "silu"` |
| `mamba_ssm_dtype` | `"float32"` | Recurrent GDN state is FP32 (`32 × 128 × 128 × 4 B = 2.0 MB/layer`, `60 MB` total across 30 GDN layers!) |
| Tokenizer | Custom `tiktoken` (`tiktoken.model`, `ignore_merges`) | `tokenizer-compat/tokenizer.json` for Jinja/llama.cpp; ref tokenizer distinguishes control tokens at ID level |

### 1.2 Exact Verified Equations & Implementation Quirks

#### A. RMSNorm Variants (`modeling_qwen4_moe.py:76-120`, `conversion/qwen4exp.py:206-210`)
- **`Qwen4MoeTextRMSNorm` (zero-centered Gemma-style):**
  ```text
  y = (x_f32 / sqrt(mean(x_f32^2) + eps)) * (1.0 + weight_f32)   # cast back to x.dtype
  ```
  Supports optional `group_size=2048` (normalizes each of the `hc_count=4` streams independently across an `8192`-dim tensor).
  - **TRAP:** When converting HF Safetensors → GGUF, `conversion/qwen4exp.py` **pre-adds `+ 1.0`** to `weight` for `hc_*_norm`, `attn_q_norm`, `attn_k_norm`, `output_hc_norm`, `ple.norm_key`, `ple.norm_query`, `ple.norm_conv`, `indexer.q_layernorm`, `indexer.k_layernorm`. Raw Safetensors requires `(1 + w)`; GGUF uses `w` directly!
- **`Qwen4MoeTextRMSNormGated` (used ONLY inside Gated DeltaNet):**
  ```text
  h = weight * cast_to_in_dtype(x_f32 * rsqrt(mean(x_f32^2) + eps))
  y = cast_to_in_dtype(h * sigmoid(gate_f32))
  ```
  Initialized to `ones` (**plain `weight`, NOT `1 + weight`**), and `activation = config.output_gate_type = "sigmoid"`.

#### B. Hyper-Connections / Gated Residual (`modeling_qwen4_moe.py:1494-1522`)
- **NOT** DeepSeek mHC (no Sinkhorn-Knopp doubly-stochastic cross-stream `H_res` matrix!).
- Input initialization: `res_hc = embed_tokens(input_ids).repeat(1, 1, 4)` (`[T, 4, 2048]` flattened to `[T, 8192]`).
- Around **every** attention (`attn_hyper_connection`) and MoE (`mlp_hyper_connection`) sublayer, with `hc_count = 4`, `hc_lowrank = 256`:
  ```text
  h_norm       = GroupedRMSNorm(h, group_size=2048)                   # [T, 8192]
  mix_hidden   = SiLU( (h_norm @ W_down^T) / 4.0 )                    # [T, 256]   <-- NOTE /4!
  mix_w        = Sigmoid( mix_hidden @ W_up^T ).view(T, 4, 2048)      # [T, 4, 2048]
  mixed_input  = mean_{s=0..3}( mix_w[:, s, :] * h_norm[:, s, :] )    # [T, 2048]  <-- NOTE mean, not sum!
  inject_w     = 2.0 * Sigmoid( (h_norm @ W_inject^T) / 4.0 )         # [T, 4]     <-- NOTE 2* and /4!
  sub_out      = Sublayer(mixed_input)                                # [T, 2048]
  h_next[:, s] = h[:, s] + inject_w[:, s:s+1] * sub_out               # per stream s in {0,1,2,3}
  ```
- **Final output mixer (`hyper_connection_mixer`):** Same equation with `use_combine=False` (no `W_inject`); replaces final `output_norm` directly before `lm_head`.

#### C. Engram / Per-Layer Embedding (`PLE`) (`modeling_qwen4_moe.py:750-992`, `configuration_qwen4_moe.py:156`)
- **Layer placement:** `config.ple_layer_ids = [2]` is **1-indexed** (`layer_idx + 1 in ple_layer_ids`, line 1534) → exists **ONLY at 0-indexed `layer_idx = 1` (`blk.1`, the 2nd decoder layer)**, applied **before** `attn_hyper_connection`.
- **Exact deterministic hash parameters (`seed=1234`, `vocab_size=248320`, `ple_layer_index=0`, `ngram_size=3`, `heads_per_ngram=8`, `base=10,000,000`):**
  - 3 odd 64-bit SplitMix64 multipliers (`layer_multipliers`, keep exact `int64`/`uint64` — **never cast to FP32!**):
    `[23703573157769, 20109073645365, 8052911324071]`
  - 16 distinct prime head vocab sizes (`8` bigram heads `n=2`, then `8` trigram heads `n=3`), each row dim `2048 / 16 = 128`:
    `[10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]`
  - Sum = `160,003,086`; padded to multiple of `512` → **`160,003,584` rows × `128` dims** (`20,480,458,752` params). *(Also stored verbatim as GGUF KV arrays `ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`.)*
- **Token window & EOS reset (`_shift_right_ignore_eos`):** For token `t` at index `i`, `ctx[0] = tok[i]`. Walking backward `s = 1, 2`: if `tok[i-s]` is before sequence start, padding, or `eos_token_id` (`248044`), replace `ctx[s]` **and all earlier `ctx[s'>s]`** with `eos_token_id`. (Note: if `tok[i]` *itself* is EOS, it does **not** reset its own predecessors `ctx[1], ctx[2]`.) For image-embedding tokens, `image_token_id = 248056` stands in.
- **Hash equation:**
  ```text
  bigram (h = 0..7):  m2 = (ctx[0]*mult[0]) ^ (ctx[1]*mult[1])
                      row_id[h] = (m2 % head_vocab_size[h]) + head_offset[h]
  trigram (h = 8..15): m3 = m2 ^ (ctx[2]*mult[2])
                      row_id[h] = (m3 % head_vocab_size[h]) + head_offset[h]
  emb = concat_{h=0..15}( ngram_embedding[row_id[h]] )   # [T, 2048]
  ```
  *(Note: `mult_max = (2^63-1)//248320`, so `ctx[j]*mult[j]` fits non-negative signed `int64` with zero overflow!)*
- **Gating & dilated causal conv1d (`kernel_size=4`, `dilation=ngram_size=3`, NO bias):**
  ```text
  K  = GroupedRMSNorm(emb @ W_key^T,   group=2048).view(T, 4, 2048)   # W_key: [8192, 2048]
  V  = emb @ W_value^T                                                # W_val: [2048, 2048] (shared across 4 streams!)
  Q  = GroupedRMSNorm(h,               group=2048).view(T, 4, 2048)
  g  = sum_{d}(K * Q) / sqrt(2048)                                    # [T, 4, 1]
  g  = sign(g) * sqrt(max(|g|, 1e-6))                                 # SIGNED SQUARE ROOT!
  gv = (Sigmoid(g) * V[:, None, :]).view(T, 8192)
  gv_norm = GroupedRMSNorm(gv, group=2048)
  conv_out = SiLU( CausalDepthwiseConv1d(gv_norm, W_conv[8192, 4], dilation=3) )
  h_out = h + gv + conv_out
  ```
  - **CRITICAL:** `short_conv_state_len = (4 - 1) * 3 = 9` previous token slots (`9 × 8192` floats/bf16), **not** `3`!

#### D. Gated DeltaNet (`30` layers, `modeling_qwen4_moe.py:236-648`)
- `16` QK heads × `128` (`key_dim=2048`), `32` V heads × `128` (`value_dim=4096`), `conv_dim = 2*2048 + 4096 = 8192`, `conv_kernel = 4` (no bias, `dilation = 1`, `silu` activation).
- Projections: `in_proj_qkv` (`2048→8192`), `in_proj_z` (`2048→4096`), `in_proj_b` (`2048→32`), `in_proj_a` (`2048→32`), `out_proj` (`4096→2048`).
- Exact per-step decode recurrence (all inside **FP32**):
  ```text
  qkv = SiLU( CausalDepthwiseConv1d(in_proj_qkv(x), W_conv[8192, 4]) )
  q, k, v = split(qkv, [2048, 2048, 4096])
  q, k = repeat_interleave(q, 2), repeat_interleave(k, 2)   # 16 -> 32 heads (grouped value attn!)
  q = l2norm(q, eps=1e-6) / sqrt(128)                       # rsqrt(sum(q^2) + 1e-6) * q / sqrt(128)
  k = l2norm(k, eps=1e-6)
  beta = sigmoid(in_proj_b(x))                              # [32]
  g    = -exp(A_log_f32) * softplus(a_f32 + dt_bias_f32)    # [32], <= 0  (NOTE: FP32 mandatory!)
  S    = S * exp(g)[:, None, None]                          # [32, 128, 128] DECAY FIRST
  kv_mem = sum_k(S * k[:, :, None])                         # [32, 128]
  delta  = (v - kv_mem) * beta[:, None]                     # [32, 128]
  S    = S + k[:, :, None] * delta[:, None, :]              # rank-1 delta update
  o    = sum_k(S * q[:, :, None])                           # [32, 128] READ UPDATED STATE
  o    = RMSNormGated_sigmoid(o, z)                         # plain weight (NOT 1+w), SIGMOID(z) gate!
  y    = out_proj(o.reshape(4096))
  ```
- Confirmed in `llama.cpp/src/models/qwen4exp.cpp:723`: `// the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu`.
- Note on speculative verification: rollback/replay of GDN recurrent state `S` requires retaining up to `block_size` intermediate snapshots OR replaying from the pre-block state (`llama.cpp#31669`).

#### E. Qwen Sparse Attention (QSA) & Indexer (`10` layers, `modeling_qwen4_moe.py:1105-1491`)
- `16` Q heads, `2` KV heads (GQA 8:1), `head_dim = 256`, `scaling = 1/sqrt(256) = 1/16`.
- **`q_proj`** (`2048 → 16 × 256 × 2 = 8192`): reshaped `[T, 16, 512]`, split in half per head into `(Q, gate)` (`[T, 16, 256]` each!). Output is gated by **`attn_output * sigmoid(gate)`** before `o_proj` (`4096 → 2048`).
- `Q` and `K` receive per-head `Qwen4MoeTextRMSNorm(256)` (`q_norm`, `k_norm`), then partial MRoPE on dims `0..63`.
- **QSA Indexer** (`4` Q heads, `1` shared K head, `head_dim = 128`, `compress_ratio = 4`, `budget = 2048` → `512` groups):
  - Single projection `index_qk_proj` (`2048 → 640`), split into `q_idx` (`[4, 128]`) and `k_idx` (`[128]`). *(In GGUF, split into `indexer.q_proj` and `indexer.k_proj`.)*
  - `q_idx = MRoPE_64(q_layernorm(q_idx))`
  - Every **complete** non-overlapping block of `4` consecutive valid tokens is pooled:
    `k_grp = MRoPE_64( k_layernorm( mean_f32(k_idx[4b : 4b+4]) ), pos = pos[4b] )` — **uses the FIRST token's RoPE cos/sin (`cos_groups[:,:,0]`)!**
  - Score against causal complete blocks (`b < floor((t+1)/4)`):
    ```text
    score[t, b] = sum_{h=0..3} ReLU( q_idx[t, h] · k_grp[b] ) / sqrt(128)
    ```
    *(No softmax, no learned head-weight scalar — unlike DeepSeek V3.2's weighted lightning indexer!)*
  - Pick **top-512** complete blocks (`2,048` KV tokens) **PLUS** the unfinished trailing block (`0..3` tokens, `floor(t/4)*4 .. t`) outside the 2,048 budget → max **2,051** active KV tokens per query!
  - At `seq_len <= 2048`, all causal tokens fit inside the budget (exact dense causal attention!).

#### F. Partial Interleaved MRoPE (`modeling_qwen4_moe.py:1041-1103`)
- `head_dim = 256`, `partial_rotary_factor = 0.25` → **`rotary_dim = 64`** (first 64 dims rotated via NeoX `rotate_half`, remaining 192 dims untouched; same 64 dims applied to `128`-dim QSA indexer Q/K!).
- `rope_theta = 10,000,000`, `mrope_interleaved = true`, `mrope_section = [11, 11, 10]` (32 freq pairs: `T` overwritten at `1::3` for `H` (`len 33`) and `2::3` for `W` (`len 30`)). **For pure text-only inference**, `T == H == W == pos`, so interleaved MRoPE reduces identically to standard 1D NeoX partial RoPE (64 dims, `theta = 1e7`)!

#### G. MoE Top-8 Routing (`modeling_qwen4_moe.py:667-748`, `configuration_qwen4_moe.py:164`)
- `256` routed experts (`moe_intermediate_size = 512`, SwiGLU `SiLU(gate) * up`, no bias) + `1` shared expert (`512`, SwiGLU).
- Router: **`softmax` in FP32 *before* `topk(k=8)`**, then **`norm_topk_prob = True`** (`w /= w.sum()`).
- Shared expert gate: scalar linear `shared_expert_gate` (`2048 → 1`, no bias), `sigmoid(x @ w^T) * shared_expert(x)`.

#### H. GGUF Shared-Input Tensor Merges (`conversion/qwen4exp.py:220-225`)
When ingesting GGUF (`GSQ-RCO` / `Unsloth` / `ggml-org`), note these 4 concatenated weights (not separate as in HF Safetensors):
- `hc_attn_down_inject` = `[hc_attn_down (256) | hc_attn_inject (4)]` (`8192 → 260`)
- `hc_ffn_down_inject`  = `[hc_ffn_down (256)  | hc_ffn_inject (4)]` (`8192 → 260`)
- `attn_qkv_gate`       = `[in_proj_qkv (8192) | in_proj_z (4096)]` (`2048 → 12288`, GDN layers)
- `ssm_beta_alpha`      = `[in_proj_b (32)     | in_proj_a (32)]` (`2048 → 64`, GDN layers)

### 1.3 December 7, 2026 MTP Update (`blk.40` / `mtp.*`)
- **What changed:** Official commits `e45bb952` (`2026-12-07T12:22Z`) and `c93e56b8` (`2026-12-08T06:25Z`) replaced **only** the `mtp.*` weights (shards 31–33 of 33); main 40-layer backbone weights are **unchanged** (greedy outputs identical). `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` already ships the Dec 7 MTP in `blk.40` (and provides `mtp-patch/patch_mtp.py` for pre-Dec-7 files).
- **Architecture (`qwen4exp.cpp:590-683`):** **1 full QSA + 256-expert MoE layer (`blk.40`, NO PLE)** with 31 HF tensors (30 GGUF tensors after merging `fc_embedding + fc_hidden → blk.40.nextn.eh_proj [4096→2048]`):
  1. Takes `h` (`[T, 8192]` = the **4-stream HC residual BEFORE `hyper_connection_mixer`**!) and `e = embed_tokens(next_tok)` (`[T, 2048]`).
  2. **`h_norm = RMSNorm_8192(h, nextn.hnorm)`** — **CRITICAL QUIRK (`qwen4exp.cpp:329`):** a **SINGLE** RMS reduction over all `8192` elements, **NOT** grouped per 2048-dim stream!
  3. `e_norm = RMSNorm_2048(e, nextn.enorm)`, repeated across all 4 streams.
  4. Per stream `s ∈ 0..3`: `res_hc[s] = eh_proj([e_norm ; h_norm[s]])` (`4096 → 2048`).
  5. Runs `blk.40` QSA (`attn_hyper_connection` → QSA + indexer → inject) + MoE (`mlp_hyper_connection` → top-8/256 + shared expert → inject). Has its own KV cache (and optionally shares indexer top-k in vLLM via `index_share_for_mtp_iteration: true`).
  6. Output `res_hc` (`8192`) is **fed back as `h`** for multi-step drafting (`step 2, 3, ...`)!
  7. Applies `blk.40.nextn.hc_head_{norm,down,up}` (`use_combine=False`) → shared `lm_head` (`output.weight`) for draft logits.
- **Measured acceptance & speedups:**
  - **Community/HF reports post-Dec-7:** acceptance jumped from **~55% → ~75%** (up to 80–90% on code).
  - **Unsloth (`UD-Q4_K_XL`):** `~0.89` at `n-max=1`, `~0.68` at `n-max=2`, `0.48–0.51` at `n-max=3`. Recommended depth: **`n-max=2`** (1.40× code / 1.21× prose on M5 Max; depth 3–4 slower on llama.cpp).
  - **Basalt (RTX 5090, NVFP4, A/B/B/A before vs after Dec 7 MTP):**
    - Conversation: `460 → 529 tok/s` (+15%, vs `312` no-spec = **1.70×**)
    - Structured output: `636 → 1,052 tok/s` (+65%, vs `313` no-spec = **3.36×**)
    - Prose: `399 → 437 tok/s` (+9.5%, vs `312` no-spec = **1.40×**)
  - **Radiance IQ4R-V4 (Radeon R9700):** depth `0`: `138 tok/s`, **`depth 2`: `215 tok/s` (1.56×)**, `depth 3`: `204 tok/s`, `depth 4`: `192 tok/s`.
  - **ISTA-DASLab (`GSQ-RCO IQ3_XXS`, H200, greedy, `n-max=3`):** `42%–76%` acceptance, `0.9×–1.5×` speed.

---

## 2. `Qwen4-35B-A3B` Quantization Ecosystem (December 2026)

### 2.1 Notable Public Releases (HF API as of 2026-12-08)

| Repo | Downloads | Likes | Method / Format | Core Size (excl. Engram) | Engram Format | Key Details |
|---|---:|---:|---|---:|---|---|
| [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 14.43M | 2,548 | Dynamic v3.1 (`UD-IQ1_S`..`UD-Q8_K_XL`) | ~10–38 GB | Swappable (`BF16`/`Q8_0`/`Q5_1`/`IQ4_NL`) | Ships `imatrix_unsloth.gguf_file` (0.39 GB) + built-in MTP |
| [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | 1.96M | 299 | GPTQ-calibrated NVFP4 experts, INT8 dense, FP8 HC | ~22.9 GB | `IQ4_NL` (11.5 GB) | Blackwell `sm_120`; bundles Dec 7 MTP + DFlash2 (`Q8_0`) + ViT |
| [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | 1.19M | 115 | `Q8_0`, `Q6_K`, `Q4_K_M`, `Q2_K` (`down` kept `Q4_K`) | ~14–37 GB | `IQ4_NL` (lazy mmap) | Dense `Q8_0`, HC `BF16`; uses `pcuenq/qwen4-imatrix` for `Q2_K` |
| [`strata-engine/Qwen4-35B-A3B-Strata`](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) | 831K | 584 | Custom packs: Compact / Balanced / Ultra | 11.49 / 22.64 / 28.08 GB | 11.52 / 21.76 GB | Next-tok agree vs BF16: Compact `89.3%`, Balanced `96.8%`, Ultra `97.6%` |
| [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 491K | 916 | **GSQ + RCO** (`IQ2_S`..`IQ3_S`, 2.75–3.50 bpw) | 11.88–15.11 GB (+1.02 GB embd +0.49 GB MTP) | `BF16` (40.96 GB) or `Q8_0` (21.76 GB) | **`IQ3_XXS` (3.25 bpw) = 100.2% BF16 task avg!** Dec 7 MTP included |
| [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 91K | 682 | Official FP8 (`[128,128]` block, dynamic act) | ~38 GB | FP8 (single scalar scale!) | **809 modules ignored** (ALL dense layers kept BF16!) |
| [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | 79K | 210 | oMLX `oQ4e` (affine g64 4/6/8-bit + WLS refit) | 22.4 GB (incl. ViT+MTP) | Affine 4-bit g32 (12.8 GB) | Updated Dec 7 MTP; 4.797 bpw backbone |
| [`unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit) | 44K | 113 | Dynamic MLX 4-bit (`down` 5-bit, dense 8-bit) | ~21.2 GB (34.0 total) | 4-bit | **87% lower mean KLD** (`0.0432`) than naive `mlx_lm.convert -q` |
| [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 21K | 221 | ModelOpt 0.48.0 mixed-precision NVFP4 | ~21 GB | Quantized | **248 modules ignored** (ALL dense + MTP kept BF16!) |
| [`intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound`](https://huggingface.co/intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound) | 1.7K | 0 | AutoRound MXFP4 (also `ultimaterex` W4A16) | ~21 GB | — | Sign-gradient rounding |
| [`Brian6145/Qwen4-35B-A3B-AWQ-INT4`](https://huggingface.co/Brian6145/Qwen4-35B-A3B-AWQ-INT4) | 528 | 3 | AWQ INT4 | ~21 GB | — | Community AWQ |
| [`psymon/Qwen4-35B-A3B-Trellis-GGUF`](https://huggingface.co/psymon/Qwen4-35B-A3B-Trellis-GGUF) | 368 | 0 | UD-IQ2_XXS backbone + 1.5-bit trellis PLE | 15.55 GB **total incl. PLE** | 1.5b trellis (26 B/row) | Shows multilingual KLD impact of ultra-low-bit PLE |
| [`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4`](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4) | — | 23 | FWHT-128 + GPTQ 4b tail-biting trellis (`IQR-V4`) | ~20.5 GiB | Fixed-scale FP8 E4M3 | Trunk `attn_qg`/`ssm_inz` 5b trellis, rest rotated INT8 |

*(Note: No notable SpinQuant, QuaRot-standalone, HIGGS, Any4, QTIP, or ParoQuant checkpoints for `Qwen4-35B-A3B` appeared on HF as of Dec 8, 2026; FWHT-128 rotation IS already used in Radiance `IQ4R-V4`, and FWHT-32 online rotation IS in `ggml-hexagon`.)*

### 2.2 GSQ (`arXiv:2604.18556`) & RCO (`arXiv:2605.00649`) — Colab A100 Feasibility

- **GSQ** (*Dadgarnia et al., NeurIPS 2026*, [`arXiv:2604.18556`](https://arxiv.org/abs/2604.18556), [`IST-DASLab/GSQ`](https://github.com/IST-DASLab/GSQ)): Post-training **scalar** quantization (GPTQ/RTN init → joint learning of per-coordinate grid assignments & per-group scales via Gumbel-Softmax relaxation, 10 epochs/layer, `groupsize=128`, symmetric scalar grids `1/2/3/4-bit` or `ternary`, plus K-Quant projection). Closes most of the gap to QTIP vector quantization while using **plain scalar LUT-free integer grids** (can export directly to packed `uint2`/`uint3`/`uint4` symmetric offset-binary with zero zero-point!).
- **RCO** (*Helcig & Alistarh, 2026*, [`arXiv:2605.00649`](https://arxiv.org/abs/2605.00649), [`IST-DASLab/RCO`](https://github.com/IST-DASLab/RCO)): Exact-budget discrete mixed-precision search (`K` options × `N` tensors under `sum w_i p_ik c_k = B`). Reformulates softmax probability budget as a smooth `(NK-1)`-dim Riemannian manifold with closed-form normal vector, tangent-projected Adam, binary-search retraction along cost vector `c`, momentum transport, and Gumbel-STE + exact multiple-choice knapsack DP forward pass. Zero penalty hyperparameters.
- **Official GSQ-RCO `Qwen4-35B-A3B` benchmarks (`reasoning_effort=xhigh`, BF16 Engram):**

| Variant | bpw | On GPU | Total File 1 | AIME25 (10×) | GPQA-D (3×) | LCB v6 (3×) | TB 2.1 | DeepSWE 1.1 | Avg | Recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (BF16) | 16.00 | 69.06 GB | — | 95.33 | 88.72 | 70.86 | 61.8 | 62.8 | 75.91 | 100.0% |
| `GSQ-RCO IQ2_S` | 2.75 | 11.88 GB | 13.39 GB | 92.33 | 86.03 | 68.38 | 57.3 | 57.5 | 72.31 | 95.3% |
| `GSQ-RCO Q2_K_XL` | 3.00 | 12.96 GB | 14.46 GB | 92.67 | 87.54 | 68.95 | 55.1 | 60.2 | 72.88 | 96.0% |
| **`GSQ-RCO IQ3_XXS`** | **3.25** | **14.03 GB** | **15.54 GB** | **95.00** | **87.54** | **71.24** | **62.9** | **63.7** | **76.08** | **100.2%** |
| `GSQ-RCO IQ3_S` | 3.50 | 15.11 GB | 16.61 GB | 94.33 | 86.20 | 72.19 | 59.6 | 61.1 | 74.67 | 98.4% |

- **Can we run GSQ / RCO directly on 1× Colab A100 (80 GB) for our custom Hexagon v81 planar formats (`HVX_W4_G64`, `HVX_W3_G64`, `HVX_W2_G64`)?**
  - **Stock `IST-DASLab/GSQ` repo:** Lists **`4× H200`** for full 35B-A3B MoE (layer-wise Gumbel logit tensors across 256 experts × 10 epochs × 4096×4096 calibration sequences; single-layer weights are ~1.6 GB BF16, but full Gumbel logits for 3-bit (`8` levels) on one layer's 805M expert weights in BF16 = `805M × 8 × 2 B = 12.9 GB` + Adam states = `~38 GB`, **tightly fits 1× A100 80 GB if done ONE expert-projection chunk at a time**, e.g. 64 experts per chunk or per-layer sequential!). However, wall-clock for 40 layers × 10 epochs on 1× A100 would likely be **12–24+ hours** (exceeding single Colab session unless resumed via `progress.json` on Drive/GCS!).
  - **Stock `IST-DASLab/RCO` repo:** Full forward-pass loss search needs the whole quantized database evaluated through the 40-layer model (~20–30 GB resident for 2-bit/3-bit + activations) — feasible on 1× A100 80 GB with gradient checkpointing if swapping candidate tensors from fast NVMe/CPU RAM, **OR** we can **directly borrow ISTA-DASLab's published 40-layer RCO allocation sensitivity map** (below!) plus extend it **per-expert** via activation-weighted Hessian trace / routing frequency (since our `.q4rm` supports per-expert format IDs, unlike GGUF!).
  - **Best practical Colab A100 recipe (2–4 hours):** **FWHT-64 (or FWHT-128) + GPTQ** with pooled layer Gram for `gate_up` & per-expert Gram for `down` (exact recipe from Radiance `IQ4R-V4` + Basalt GPTQ error feedback, which cut KLD `0.1191 → 0.0966`!), **optionally followed by targeted 2-epoch GSQ Gumbel refinement on ONLY the `W2_G64` / `W3_G64` experts** (huge bang for buck, fits easily inside one A100-80GB session!).

### 2.3 Layer Collapse & Sensitivity Profile (Verified Cross-Repo Consensus)

**Consensus of what MUST stay high precision (`≥ Q8_0` / `INT8` / `FP8` / `BF16`):**
- Official `Qwen/Qwen4-35B-A3B-FP8` (`modules_to_not_convert`: 809 entries) and `RadixArk/Qwen4-35B-A3B-NVFP4` (`ignore`: 248 entries) **refuse to quantize ANY non-expert layer** — keeping `lm_head`, `embed_tokens`, all `hyper_connection*`, all `linear_attn*` (incl. `conv1d`, `in_proj_a/b/qkv/z`, `out_proj`), all `self_attn*` (incl. `indexer`), all `mlp.gate`, all `shared_expert*` + `shared_expert_gate`, and `ple.{conv1d,key_proj,value_proj}` in **BF16**.
- Every serious low-bit recipe (`GSQ-RCO`, `Basalt`, `Radiance`, `ggml-org`, `Unsloth`) keeps:
  - **F32:** all RMSNorm weights, `ffn_gate_inp` (MoE router), `ffn_gate_inp_shexp` (shared expert gate).
  - **BF16:** `ssm_beta_alpha` (`in_proj_a/b`), `indexer.{q,k}_proj`, `attn_k`, `attn_v` (or INT8), `ple.{key,value,conv1d}`, `output_hc_{down,up}`, `token_embd` (or Q8_0).
  - **Q8_0 / INT8 / FP8:** `hc_{attn,ffn}_{down_inject,up}` (hyper-connections — **Basalt & Radiance confirm FP8 E4M3 per-row works cleanly**; `ggml-org` uses BF16; `GSQ-RCO` uses Q8_0!), `ffn_*_shexp` (shared expert), `output.weight` (`lm_head`: **Q6_K** in RCO `IQ3_XXS`, **INT8** in Basalt/Radiance).
  - **Activation precision:** Basalt measured that quantizing expert activations to 4-bit instead of 16-bit costs **`+0.036` KLD (`0.071 → 0.107`) and `−1.5%` top-1**. (For our Hexagon v81 W8A8 HMX path, 8-bit dynamic activations + Rudin-Shapiro FWHT-32 avoids this cliff!)
  - **Ultra-low-bit looping bug:** Unsloth warns that `UD-IQ1_S`, `UD-IQ1_M`, and `UD-IQ2_XXS` occasionally loop unless sampling sets `min_p = 0.01` and `presence_penalty = 1.5`.

**Exact 40-Layer Sensitivity Map from `ISTA-DASLab` `rco-allocation.txt` (`IQ3_XXS`, 3.2490 bpw, 100.2% BF16 recovery):**
*(Key surprise: **`blk.1` is the LEAST sensitive expert layer** because Engram injects rich lexical embeddings right before it! Early layers `0..5` take the lowest `gate/up` precision; late layers `15..39` and **`down` projections** take the highest!)*

| L | Type | `gate/up` | `down` | `in_proj` (`qkv_gate`/`q`) | `out_proj` (`ssm_out`/`attn_o`) | | L | Type | `gate/up` | `down` | `in_proj` | `out_proj` |
|---:|:---:|:---:|:---:|:---:|:---:|---|---:|:---:|:---:|:---:|:---:|:---:|
| 0 | GDN | `IQ2_XXS` | `IQ3_S` | `Q4_K` | **`Q6_K`** | | 20 | GDN | `IQ3_S` | `IQ3_S` | `Q5_K` | `Q5_K` |
| **1** | **GDN+PLE** | **`IQ1_M`** | **`IQ2_XXS`** | `IQ4_XS` | `Q5_K` | | 21 | GDN | `IQ3_S` | `IQ3_S` | `Q5_K` | `Q5_K` |
| 2 | GDN | `IQ2_XXS` | `IQ2_XS` | `Q4_K` | `Q4_K` | | 22 | GDN | `IQ2_XS` | `IQ3_S` | `Q5_K` | `Q5_K` |
| 3 | QSA | `IQ2_S` | `IQ2_S` | `IQ4_XS` | `Q5_K` | | 23 | QSA | `IQ3_S` | `IQ3_S` | `Q5_K` | `Q5_K` |
| 4 | GDN | `IQ2_XXS` | `IQ3_S` | `IQ4_XS` | `Q5_K` | | 24 | GDN | `IQ3_S` | `IQ3_S` | `Q5_K` | **`Q6_K`** |
| 5 | GDN | `IQ2_XS` | `IQ3_S` | `Q4_K` | `Q5_K` | | 25 | GDN | `IQ3_S` | `IQ3_S` | `Q5_K` | **`Q6_K`** |
| 6 | GDN | `IQ2_S` | `IQ3_S` | `Q4_K` | **`Q6_K`** | | 26 | GDN | `IQ2_XS` | `IQ3_XXS` | `Q4_K` | `Q5_K` |
| 7 | QSA | `IQ3_S` | `IQ3_S` | `IQ4_XS` | `Q4_K` | | 27 | QSA | `IQ3_S` | `IQ3_S` | `IQ4_XS` | `Q4_K` |
| 8 | GDN | `IQ2_S` | `IQ3_XXS` | `Q5_K` | `IQ4_XS` | | 28 | GDN | `IQ2_S` | `IQ2_S` | `Q5_K` | `IQ4_XS` |
| 9 | GDN | `IQ2_XXS` | `IQ3_S` | `IQ4_XS` | **`Q6_K`** | | 29 | GDN | `IQ3_S` | `IQ3_S` | `IQ4_XS` | `Q5_K` |
| 10 | GDN | `IQ2_S` | `IQ3_XXS` | `Q5_K` | `Q5_K` | | 30 | GDN | `IQ3_S` | `IQ3_S` | `IQ4_XS` | `IQ4_XS` |
| 11 | QSA | `IQ2_S` | `IQ3_S` | `Q4_K` | `Q5_K` | | 31 | QSA | `IQ3_S` | `IQ3_S` | `IQ4_XS` | `Q5_K` |
| 12 | GDN | `IQ2_XS` | `IQ2_S` | `Q5_K` | **`Q6_K`** | | 32 | GDN | `IQ3_S` | `IQ3_S` | `IQ4_XS` | `IQ4_XS` |
| 13 | GDN | `IQ3_XXS` | `IQ3_S` | `Q5_K` | `Q5_K` | | 33 | GDN | `IQ2_S` | `IQ3_S` | `IQ4_XS` | `Q5_K` |
| 14 | GDN | `IQ2_XXS` | `IQ3_S` | `Q5_K` | `Q5_K` | | 34 | GDN | `IQ3_XXS` | `IQ3_S` | `IQ4_XS` | `Q4_K` |
| 15 | QSA | `IQ3_S` | `IQ3_S` | `Q5_K` | **`Q6_K`*** | | 35 | QSA | `IQ3_S` | `IQ2_S` | `IQ4_XS` | `Q4_K` |
| 16 | GDN | `IQ3_S` | `IQ3_S` | `Q5_K` | `Q5_K` | | 36 | GDN | `IQ3_S` | `IQ3_S` | `IQ4_XS` | **`Q6_K`** |
| 17 | GDN | `IQ2_S` | `IQ3_S` | `Q5_K` | `Q5_K` | | 37 | GDN | `IQ3_XXS` | `IQ3_XXS` | `IQ4_XS` | `Q5_K` |
| 18 | GDN | `IQ2_S` | `IQ3_S` | `Q5_K` | `Q5_K` | | 38 | GDN | `IQ3_S` | `IQ3_S` | `Q4_K` | `Q4_K` |
| 19 | QSA | `IQ3_S` | `IQ3_S` | `Q5_K` | **`Q6_K`*** | | 39 | QSA | `IQ3_S` | `IQ3_S` | `IQ4_XS` | `Q4_K` |

*(`*` In the tighter `GSQ-RCO IQ2_S` 2.75 bpw build, **`blk.15.attn_output`** and **`blk.19.attn_output`** are the ONLY two attention matrices kept at `Q6_K`; `gate/up` `IQ3_S` concentrates in layers `{16, 20, 32, 33, 36, 38, 39}`!)*

### 2.4 Engram (`per_layer_token_embd`) Quantization Quality

**Measured by Unsloth** ([`unsloth.ai/docs/models/qwen4`](https://unsloth.ai/docs/models/qwen4), 11 eval sets + 32K WikiText):

| Format | Disk Size | Row Bytes (`128` dims) | Rel. RMSE vs BF16 | Mean KLD (`UD-Q4_K_XL`) | `O_DIRECT` 4KB reads/tok | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`BF16`** | `40.96 GB` | `256 B` | `0.0000` | **`0.0352`** | `16` | **Best if disk allows (lossless)** |
| **`Q8_0`** | `21.76 GB` | `136 B` | `0.0053` | **`0.0352`** | `16` | **Indistinguishable from BF16, half disk/Wi-Fi push time!** |
| `FP8 E4M3` (fixed scale) | `20.48 GB` | `128 B` | — | — | `16` | Absmax across all 128 shards = `2.296875` (`scale = 8.728027e-3`, Radiance recipe) |
| `Q5_1` | `15.36 GB` | `96 B` | `0.0377` | `0.0358` | `16` | Slight KLD bump |
| `IQ4_NL` | `11.52 GB` | `72 B` | `0.0758` | `0.0375` | `16` | +6% KLD on Q4, **+33% KLD on `UD-Q8_K_XL`**! |
| `Q1_0` / 1.5b trellis | `2.5–4.1 GB` | `16–26 B` | — | — | `16` | `psymon/Trellis-GGUF`: **Korean KLD spikes 0.177–0.381** vs Python 0.016–0.022! |

**Important mobile takeaway:** Since `Q8_0` (`21.76 GB`, `136 B/row`) matches `BF16` (`40.96 GB`) at **0.0352 KLD** (0.0053 RMSE) while cutting Wi-Fi ADB transfer time and disk footprint **in half** (and doubling OS page-cache hit density if buffered!), `Q8_0` (or fixed-scale `FP8 E4M3` at `20.48 GB` = exact **128 B HVX vector per row!**) is strictly superior to `IQ4_NL` and practically ties `BF16`.

---

## 3. `DFlash2` (`RadixArk/Qwen4-35B-A3B-Dflash2`) & Speculative Decoding

**Primary sources:**
- `https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2` (`config.json` + `README.md`, Apache-2.0)
- `https://github.com/z-lab/dflash/blob/main/dflash/model.py` (reference `DFlash2DraftModel`, `GroupedDynamicCausalConv`, `CandidateSelector`)
- `https://inco.ai/blog/dflash2/` (*DFlash 2: Keep Drafting Parallel*, Inco AI, Aug 18, 2026) & DFlash v1 [`arXiv:2602.06036`](https://arxiv.org/abs/2602.06036)
- `https://github.com/ggml-org/llama.cpp/pull/33695` & `pull/33879`

### 3.1 Exact Model Specifications (`RadixArk/Qwen4-35B-A3B-Dflash2`)
- **Parameters:** `395,158,784` (`~790 MB` BF16, `81` tensors) — note **~127.1M (`254.3 MB` BF16)** are the two `CandidateSelector` codebooks (`2 × 248320 × 256`)! The 5-layer transformer backbone itself is only **`~268M` params** (`~134 MB` at W4 / `~268 MB` at Q8_0!).
- **Backbone:** 5 causal GQA layers (`model_type="qwen3"`), `hidden_size=2048`, `intermediate_size=6144` (SwiGLU), `16` Q heads, `2` KV heads, `head_dim=128`, QK-RMSNorm (`eps=1e-6`), `sliding_window=2048`, NeoX RoPE `theta=1e7`, `partial_rotary_factor=1.0` (full 128-dim RoPE!).
- **Cross-conditioning:** `target_layer_ids = [19, 23, 27, 31, 35]` (all 5 are QSA layers!). Concatenates `[5 × 2048] = 10,240 → fc (10240→2048) → hidden_norm`. At every layer, `K = cat(k_proj(target_hidden), k_proj(noise_hidden))`, `V = cat(v_proj(target_hidden), v_proj(noise_hidden))` (KV cache = `5,120 B/tok` at BF16, capped at 2048 window = **10.5 MB max**!). Keep draft KV cache BF16/FP16 (FP4 fails in SGLang).
- **Block width:** `block_size = 8` (`1` verified anchor token + `7` `<|MASK|>` tokens, `mask_token_id = 248077`). Draft shares target's `embed_tokens` and `lm_head` (`has_embed_tokens = false`).
- **Official RadixArk acceptance lengths (`AL` = output tokens / verify step, block size 8, 40K ctx, thinking ON, NVFP4 target):**
  - GSM8K: `5.535` (T=1) / `5.800` (greedy) | MATH-500: `5.017` / `5.385` | AIME 2026: `3.982` / `4.329`
  - HumanEval: `4.519` / `4.933` | MBPP: `4.521` / `4.817` | MT-Bench: `2.785` / `3.008`
  - **6-dataset pooled (2,430 calls):** **`4.354` (T=1.0) / `4.664` (greedy)** | SPEED-Bench coding (80 prompts): **`3.91`**

### 3.2 Exact `GroupedDynamicCausalConv` Equations (`attention_conv` & `mlp_conv`, `dflash/model.py:474-508`)
Each decoder layer wraps **both** `self_attn` and `mlp` in a two-sided causal depthwise dynamic convolution (`K = conv_kernel_size = 2`, `G_size = conv_group_size = 16`, `G = 2048 / 16 = 128` groups):
- Weights: `base_kernel` of shape **`[2, 2, 2048]`** (`[stage ∈ {0:pre, 1:post}, tap ∈ {0, 1}, C]`), and `kernel_projection` of shape **`[2 * 2 * 128, 2048] = [512, 2048]`** (no bias).
- **Before sublayer (`prepare(h)` after layernorm):**
  ```text
  dyn = (h @ W_kproj^T).view(B, L, 2, 2, 128)        # L = block_size = 8 (intra-block ONLY!)
  h_pre[t, g, c] = (base[0, 0, g, c] + dyn[t, 0, 0, g]) * h[t, g, c]
                 + (base[0, 1, g, c] + dyn[t, 0, 1, g]) * h[t-1, g, c]   # h[-1] := 0 (zero-padded!)
  ```
- **After sublayer (`finish(y, dyn[..., 1, :, :])` before residual add):**
  ```text
  y_post[t, g, c] = (base[1, 0, g, c] + dyn[t, 1, 0, g]) * y[t, g, c]
                  + (base[1, 1, g, c] + dyn[t, 1, 1, g]) * y[t-1, g, c]  # y[-1] := 0!
  ```
  Notice `dyn` for the **post-sublayer** conv is computed from the **pre-sublayer** normalized hidden state! Zero cross-block state is stored.

### 3.3 Exact `CandidateSelector` Equations (`dflash/model.py:511-543, 649-655`)
**CORRECTION TO EARLIER ASSUMPTION:** `CandidateSelector` runs **AFTER** the full 248,320-vocab target `lm_head`:
```python
logits = output_head(draft_hidden) * output_multiplier     # [B, 7, 248320]  <-- FULL lm_head STILL RUNS!
unary, candidates = topk(logits, k=16, dim=-1, sorted=False)  # [B, 7, 16]
z = draft_hidden @ W_hidden_proj.T                         # W_hidden_proj: [256, 2048] -> [B, 7, 256]
pred = anchor_token_id                                     # verified token at position 0
for pos in range(7):
    # CP-factorized trilinear transition score over the 16 candidates:
    # (pred_cb[pred] ⊙ z[:, pos]) · succ_cb[cand_k]
    ctx_vec = predecessor_codebook[pred] * z[:, pos]       # [B, 256]
    scores  = unary[:, pos] + sum_r(ctx_vec[:, None, :] * successor_codebook[candidates[:, pos]])  # [B, 16]
    idx     = argmax(scores) if T == 0 else sample(softmax(scores / T))
    pred    = candidates[:, pos, idx]                      # next position's predecessor!
    draft_tokens[pos] = pred
```
- **Why rejection sampling still stays exact (`_rejection_sample`, lines 94–124):** At `T > 0`, `q` is supported solely on the 16 `candidates` (`draft_probs = softmax(scores / T)` scattered at `candidates`), so exact lossless residual rejection sampling applies!
- **Quantization of DFlash2:** Basalt keeps `fc`, attention, and MLP projections at **`Q8_0`**, and keeps **`attention_conv`, `mlp_conv`, and `candidate_selector` at `BF16`**. Community quants also exist at `W4A16` / `FP4` / `FITQ-6.00bpw` (`ponzles`, `foobarbif`, `linsonkurian`, `urakozz`).

### 3.4 CRITICAL Feature-Tap Bug (`llama.cpp#33879`)
In `Qwen4-35B-A3B`, each layer has 4 residual streams (`8192`). `extract_context_feature` in `dflash/model.py` does `hidden_states[layer_id + 1]` (so for `target_layer_ids = [19, 23, 27, 31, 35]`, that corresponds to the input to layers **`20, 24, 28, 32, 36`**!). Crucially, per PR `#33879`:
- **`RadixArk/Qwen4-35B-A3B-Dflash2`** expects **`attn_in_next` / `post_next_hc_mix`** (`attn_mix.cur` of the next layer, after `attn_hyper_connection`).
- **Self-test numbers on RadixArk Q8_0 (`#33879`):** `mean` = `0.852` tok/block (`pos0 = 0.481`) vs **`attn_mix` = `1.630` tok/block (`pos0 = 0.704`)**! Quant-mind's 13-tap sweep gave `3.26` tok/step for `post_next_hc_mix` vs `≤ 2.40` for every other tap.
- *(Note: an upcoming `dymoo/Qwen4-35B-A3B-DFlash2` draft was announced using 4-stream mean taps; support both via a metadata flag in `.q4rm`!)*

### 3.5 Other Drafters & DFlash2 vs Updated MTP on Mobile (16 GB RAM)
- No major EAGLE-3 or Medusa checkpoints for `Qwen4-35B-A3B` existed on HF as of Dec 8, 2026; the ecosystem converged on **native MTP (`blk.40`)** and **DFlash2**.
- **Mobile 16 GB verdict:** On a **bandwidth-bound single-user phone (16 GB RAM, ~9 GB free)** where target expert weights exceed RAM if uncached:
  - **MTP (`blk.40`, `n-max=1..2`, Dec 7 weights)** reads only `1` QSA layer + `8` tiny `Q2/Q4` experts (~`12 MB`) + `lm_head` once per draft step, requires **zero** extra `254 MB` codebooks, adds **only 2–3 tokens** to verify (so target MoE activates fewer distinct cold experts per verify step than an 8-token DFlash2 batch!!), and **already beats DFlash2 on prose/chat** post-Dec-7!
  - **DFlash2** shines on **long-horizon coding / structured JSON** (AL `3.9–5.8`) *when* the target can batch-verify `M=8` efficiently via HMX — **watch the MoE unique-expert fan-out** (`M=8` tokens × top-8 of 256 activates up to **~45–56 unique experts/layer** instead of `8`, which kills UFS streaming unless experts are RAM-resident!).

---

## 4. Snapdragon 8 Elite Gen 5 (`SM8850`) — Hexagon v81, Adreno 840, Oryon Gen 3 SME

### 4.1 `ggml-hexagon 2.0` (Upstream `ggml-org/llama.cpp`, Nov–Dec 2026)

Inspecting `ggml/src/ggml-hexagon/htp/` directly reveals a remarkably mature v81 engine we can reference for exact ISA idioms:
- **INT8 `U8×S8` Deep-HMX 64C (`#32582`, `hmx-utils.h:365-426`):**
  ```asm
  /* 64-channel deep INT8 (u8 act [0..255] with zp=128, s8 weight) — BOTH :deep! */
  {
      activation.ub = mxmem(act, act_rt):deep:cm   /* or :deep for row-major SM */
      weight.b      = mxmem(wt,  wt_rt):deep
  }
  cvt.ub = acc(ctrl)       /* ctrl = hmx_cvt_ctrl(bank, frac_only, sat_mode, retain_acc) */
  cvt.uh = acc(ctrl):2x1   /* 16-bit extract */
  bias   = mxmem2(rs)      /* 256B-aligned, bank in bits [1:0] */
  mxswapacc                /* double-buffered HMX accumulator swap! */
  ```
  Weight superblocks compute `v_sum_w` (for `zp=128` bias correction) and `v_l1_w` (for optimal power-of-2 shift `p` via `Q6_Vuw_vcl0_Vuw` so `|sum(a-128)*w| <= 32768*2^p` with half-ULP rounding, `hmx-w8a8-utils.h:18-43`), avoiding FP16 saturation!
  - Official reference PDF: [`Qualcomm Hexagon V81 HMX Programmer's Reference Manual (80-N2040-62 Rev AA)`](https://docs.qualcomm.com/doc/80-N2040-62/80-N2040-62_REV_AA_Qualcomm_Hexagon_V81_HMX_Programmers_Reference_Manual.pdf)
  - FP16 tile transpose (`32×32` = 2048 B tiles) uses a 5-stage zero-stack `Q6_W_vshuff_VVR` (`-4,-8,-16,-32,-64`) ported from [`haozixu/htp-ops-lib`](https://github.com/haozixu/htp-ops-lib).
- **Online Block-32 FWHT (`#33347`, merged 2026-11-30):** Uses a **Rudin-Shapiro-32 sign sequence** (`max |H_32(D)| = 8` vs `32`, eliminating DC spikes on one-sided activations!). On **real WikiText-2 on Hexagon v81 `HTP0`** (`MMSEL=3` W8A8 vs FP16 HMX):
  - `Qwen3.5-4B-Q4_0`: KLD `0.01236 → 0.00384` (**3.2× drop**), Top-1 `94.92% → 96.53%`
  - `Qwen3.8-4B-Q4_K_M`: KLD `0.00883 → 0.00268` (**3.3× drop**), Top-1 `94.82% → 96.87%`
  - `Qwen3-4B-Q4_0`: KLD `0.02431 → 0.00626` (**3.9× drop**), Top-1 `92.72% → 96.77%`
- **NVFP4 / small-scale FP16 HMX fix (`#33604`, merged 2026-12-03):** When weight scales `< 0.01`, boost scale by **`256×` (`2^8`)** before FP16 dequant and set HMX hardware column scale register to `0x1c00` (`1/256`). Reduces RMS error on v81 by **17× (`6.6% → 0.38%`) at ZERO DSP cycles**!
- **Existing Qwen4-like ops in `ggml-hexagon`:** `gated-delta-net-ops.c` (207 KB, chunked HMX prefill `#33831`, +19.4% 4K prefill), `dsv4-hc-ops.c` (84 KB, `#33565`), `lightning-indexer-ops.c` (85 KB), `hmx-fa-{fp16,w8a8}-kernels.h`, `HTP_OP_RMS_NORM_MUL_GLU` (incl. `SIGMOID`!), `iq2xxs-tables.h` (`#33407`), mixed quant `MUL_MAT_NX` (`#33861`), and `DMA64` enabled by default on `v81+`.
- **Why stock `llama.cpp` CANNOT run `GSQ-RCO` fast on Hexagon (`#33828`, open 2026-12-05):** `ggml-hexagon` tiled matmul currently supports `IQ2_XXS`, `Q2_K`, `Q4_K` — **NOT `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, or `IQ3_S`**! Running a GSQ-RCO model splits the graph into **262 CPU-fallback fragments** — directly validating our custom engine & planar `HVX_W{2,3,4}_G64` formats!
- **Qualcomm HexKL:** Official Qualcomm Hexagon Kernel Library offers CPU-dispatch / macro / micro APIs for HMX, though `ggml-hexagon` uses direct inline HMX asm (`hmx-utils.h`) with zero HexKL dependency.

### 4.2 Critical Compiler, Runtime & FastRPC / Termux Gotchas
1. **`HEXAGON_Tools 21.0.04` miscompile (`#34016`, Dec 7, 2026):** Holding a `qf32` `HVX_Vector` across an `if` branch causes PHI codegen to emit `vadd(v.sf, v.sf)` on raw unconverted `qf32` bits → `~1e31` / `NaN` at `-O2`/`-O3`. **Fix:** Always run `Q6_Vsf_equals_Vqf32(...)` unconditionally before any branch.
2. **FP16 HMX range overflow (`#32198`, open):** Activations or intermediate `MUL_MAT_ID` results exceeding `±65504` produce `inf`/`NaN` on FP16 HMX (`±3e4` OK, `±1e5` fails with NMSE `0.12` / NaN). Clamp/dynamic-scale or use INT8 W8A8 HMX (`#32582`).
3. **`HOSTBUF=1` corruption on v75/v81 (`#32994`, open):** Confirmed on SM8850 (`Galaxy S26 Ultra`, v81, `DMA64` on) with `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`: host buffer coherency produces garbage in Q/K `RMS_NORM`; use explicit `rpcmem_alloc2` DMA-BUF buffers (`FASTRPC_MAP_FD_*`) with clean cache maintenance.
4. **VTCM scalar load stall tip (`hmx-mm-w8a8-kernels.h`):** Stage activation scales from VTCM to 128B-aligned L1D stack memory so scalar `Rsf` loads avoid VTCM port stalls and SROA `vextract` spills.
5. **FastRPC >4 GB mapping (`ggml-hexagon.cpp:447-495`):** Allocate via `rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size)` (64-bit `size_t`, not 32-bit `rpcmem_alloc`), map via `fastrpc_mmap` with `FASTRPC_MAP_FD_DELAYED_EXTENDED` (or `FASTRPC_MAP_FD_EXTENDED` retry after 100 ms on error). Standard PD VA space caps at ~3.5–4 GB without `EXTENDED_MAP_SUPPORT`.
6. **Unsigned PD & DSP search path (`htp-drv.cpp:562-620`):** Call `remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, ...)` before `remote_handle64_open`, and set **both** `FASTRPC_MANAGE_DSP_LIBRARY_PATH` + env `ADSP_LIBRARY_PATH` / `CDSP_LIBRARY_PATH`. Also note `htp-swiv.py` appends an ELF `SWIV` section (`type = 0xD3574956`) to `libggml-htp-v81.so` post-build.
7. **`dspqueue` zero-overhead dispatch:** `dspqueue_create` / `export` / `write` / `read_noblock` avoids per-op `remote_handle64_invoke` ioctl overhead — batch entire layers or whole token passes!
8. **Termux vs `adb shell` (`err 114 / 0x72` & Android 16 SELinux):**
   - **Never blindly prepend `/vendor/lib64` to `LD_LIBRARY_PATH` inside Termux** when mixing OpenCL (`libOpenCL.so`) and FastRPC (`libcdsprpc.so`) — it triggers linker namespace collisions and FastRPC `err 114` (`0x72`). `dlopen` `libcdsprpc.so` explicitly or isolate paths.
   - Android 16 enforces **16 KB memory page alignment** (check ELF `max-page-size=16384` if shipping `.so`s!) and strict SELinux (`untrusted_app` in Termux vs `shell` in `adb shell` — verify Unsigned PD in `hw-gate`!).

### 4.3 Adreno 840v2, Oryon Gen 3 SME & Shared LPDDR5X (`SM8850`)
- **Memory subsystem (`SM8850` / Snapdragon 8 Elite Gen 5):** 4 × 16-bit (64-bit) **LPDDR5X** up to **5,300 MHz (~10,667 MT/s) → 84.8 GB/s theoretical peak** (Redmagic 11 Pro ships fast **LPDDR5T** bins). Real single-master sustained read bandwidth is typically ~60–75% of theoretical (exact SM8850 solo + concurrent numbers are measured by Hardware Gate).
- **Adreno 840 GPU:** Confirmed supported in `llama.cpp` `docs/backend/OPENCL.md` (with `Q1_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP4`, `IQ4_NL`, plus `GGML_OPENCL_ADRENO_E17_QUIRKS=1` if compiler bugs hit MoE/FA). Features **18 MB HPM** (High-Performance Memory cache) + fast on-chip **GMEM**. Zero-copy DMA-BUF sharing with Hexagon `rpcmem_to_fd()` uses **`cl_qcom_ext_host_ptr` + `cl_qcom_dmabuf_host_ptr`** (`cl_qcom_ion_host_ptr` legacy). *(Note: Qualcomm's prebuilt `Adreno_Kernel_Library_GGML` currently targets Snapdragon X2 Windows GPUs `X2-90/85/45`, not mobile 840 yet.)*
- **Oryon Gen 3 CPU:** Moves to **ARMv9.3-A** (2× Prime up to 4.6–4.7 GHz + 6× Perf) with native hardware matrix acceleration (**ARM SME / SME2**). `llama.cpp` uses **Arm KleidiAI** micro-kernels in `ggml-cpu`. Useful for parallel dense small ops (`PLE` hash + gate, router, sampler, `CandidateSelector`, or concurrent expert decode if NoC allows!).
- **Heterogeneous NPU + GPU + CPU reality:** Because all three share the **exact same 64-bit LPDDR5X/5T bus (84.8 GB/s peak)**, heterogeneous split helps decode **ONLY** if a single master (Hexagon v81) is NoC/QoS-capped below full DRAM saturation (e.g., if v81 alone hits 35–45 GB/s while v81 + Adreno 840 hits 65–75 GB/s), OR during **prefill** where compute is the bottleneck! **Hardware Gate's concurrent BW test is the hard Go/No-Go gate.**
- **Redmagic 11 Pro (`NX809J`):** `AquaCore Cooling System` (**24,000 RPM** waterproof active turbo fan + **13,116 mm²** 3D vapor chamber + composite liquid metal) allows prolonged sustained decode without rapid thermal throttling; **UFS 4.1 Pro** flash (published write benchmarks ~1,704 MB/s, sequential reads typically 3–4 GB/s class; exact `O_DIRECT` 4 KB QD1–16 random read IOPS and 1.18 MB cold-expert read latency measured directly by Hardware Gate).

---

## 5. Paolo Rosson (`@redp314` / `pangoleen`) — Dec 7, 2026 Post

- **Verified published facts** (via Chinese tech press mirror on Sina summarizing his Dec 7 X post):
  - **Device:** Samsung **Galaxy Z Fold 8** (Qualcomm Snapdragon with **Hexagon v81** NPU).
  - **Model:** `Qwen4-35B-A3B`.
  - **Approach:** Custom pure-**C** bare-metal inference engine (developed with Gemini 4 Neon assistance), bypassing `llama.cpp` and Qualcomm QNN, running directly inside **Termux**.
  - **Core techniques reported:** Fusing MoE execution inside Hexagon v81's **8 MB VTCM** on-chip scratchpad + streaming the **20B Engram (`PLE`)** n-gram table on demand from **UFS flash**.
  - **Reported performance:** **~520 tok/s prefill**, **~22 tok/s decode**, **~6 GB RAM** footprint.
- **Public artifact check (as of 2026-12-08):**
  - GitHub [`github.com/pangoleen`](https://github.com/pangoleen): **No Qwen4/Hexagon repo published yet** (latest updated repo `2026-12-07` is `awesome-even-realities-g2`; prior LLM perf repos are `qwen3.8-flash-next-dgx-spark` and `qwen3.8-27b-dgx-spark-dflash2`).
  - Website [`paolorosson.com/notes`](https://paolorosson.com/notes): **No write-up published yet** (only 3 earlier notes: `even-realities-g2-evenmic`, `flash-next-125b-dgx-spark`, `qwen-27b-387-tokens-dgx-spark`).
  - Hacker News: No indexed thread on the Fold 8 demo yet (though `Qwen4-35B-A3B` itself hit 1,031 points, HN `#50755448`).
- **Unconfirmed details (do not assume):** Exact weight quantization format/bpw, expert UFS-eviction cache policy, and MTP-1 acceptance rate are **not** confirmed in publicly indexed sources beyond our project brief's mention of his post. However, **`Deep-HMX 64C`** maps directly to the verified Hexagon v81 dual-`:deep` INT8 `U8×S8` HMX instruction (`activation.ub = mxmem(...):deep` + `weight.b = mxmem(...):deep`) documented in Section 4.1!

---

## 6. Actionable Synthesis — "What Changes or Upgrades Our Plan?"

| Owner | Upgrade / Correction | Priority | Why It Matters |
|---|---|---|---|
| **Architecture Spec** | **Fix `DFlash2` `CandidateSelector` spec** in `QWEN4_MATH_SPEC.md` | **P0** | It does **NOT** skip the 248K `lm_head`; it reranks `topk(16)` of `lm_head(draft_hidden)` via rank-256 CP-factorized trilinear scoring. Add `dflash_feature_source` (`attn_mix` vs `mean`) metadata field to `.q4rm` (`RadixArk` requires **`attn_mix`**!). |
| **Architecture Spec** | **Lock all 5 Qwen4 math quirks** in `QWEN4_MATH_SPEC.md` | **P0** | (1) `PLE` at `blk.1` (`layer_idx=1`) only; (2) GDN output gate = **`sigmoid`** (not `silu`); (3) PLE `conv1d` **`dilation=3`, `state_len=9`**, signed-sqrt gate; (4) `GatedResidual` (`/4`, `mean`, `2*sigmoid`, NO mHC matrix); (5) **GGUF pre-adds `+1.0`** to zero-centered RMSNorms (raw Safetensors needs `1+w`), `RMSNormGated` is plain `w`, and `blk.40.nextn.hnorm` is a **single 8192-dim** RMSNorm! |
| **Maintainers / Architecture Spec** | **Prioritize Dec 7 native MTP (`blk.40`, `n-max=1..2`) BEFORE `DFlash2`!** | **P0** | Post-Dec-7 MTP beats DFlash2 on chat & prose, ties on structured output, costs only 0.49 GB (no 254 MB codebooks), and verifies `2–3` tokens instead of `8` (dramatically lower MoE cold-expert fan-out on 16 GB RAM!). Add DFlash2 as Phase 2 for coding workloads. |
| **DSP Kernels** | **Target `Deep-HMX 64C` INT8 (`U8×S8`) + online Rudin-Shapiro-32 FWHT** | **P1** | Verified in `ggml-hexagon 2.0`: `HMX_LOAD_MPY_DEEP_U8_S8_{SM,CM}_64C` doubles HMX density over FP16 and avoids `#32198` FP16 overflow. Online FWHT-32 cuts real-text KLD by **3.2×–3.9×**. For any FP16 HMX small-scale tile, apply `#33604` `256×` scale boost + `0x1c00` column scale (0 cycles, 17× lower error). |
| **DSP Kernels** | **Guard against `HEXAGON_Tools 21.0.04` `qf32` PHI miscompile (`#34016`)** | **P0** | Always convert `qf32 → sf` *before* `if`/branch boundaries in HVX C/intrinsic code. Also stage activation scales from VTCM to 128B-aligned L1D stack to avoid VTCM port stalls. |
| **Quantization** | **Adopt RCO's layer sensitivity prior + Colab FWHT+GPTQ (+ optional targeted GSQ)** | **P1** | Keep **all** dense non-expert layers at `Q8_0`/`INT8`/`BF16` (`hc_*` safe at `Q8_0`/`FP8`), `output.weight` at `Q6_K`/`Q8_0`, routers & norms `F32`, `ssm_beta_alpha` & `indexer` `BF16`. Give **`ffn_down_exps`** and **layers `15..39`** more bits; aggressively compress **`blk.1` experts** (least sensitive!) and `blk.0..5` `gate/up`. Full stock GSQ needs `4× H200` → on 1× A100 80 GB run **FWHT-64/128 + GPTQ** (with pooled `gate_up` Gram, per-expert `down` Gram) + optional 2-epoch GSQ refinement only on `W2_G64`/`W3_G64` layers. |
| **Quantization / Model Ops** | **Use `Q8_0` (21.76 GB) or `BF16` (40.96 GB) Engram — skip `IQ4_NL`!** | **P1** | Identical `16 × 4 KB` `O_DIRECT` IOPS per token for all formats! `Q8_0` gives **exact same 0.0352 KLD as BF16** (0.0053 RMSE) at **½ disk & ½ Wi-Fi ADB push time** (or fixed-scale `FP8 E4M3` = `128 B/row` = 1 exact HVX vector, 20.48 GB!). |
| **Host Runtime** | **FastRPC mapping + Termux linker hygiene** | **P1** | Use `rpcmem_alloc2` (64-bit size) + `FASTRPC_MAP_FD_DELAYED_EXTENDED` (retry `FASTRPC_MAP_FD_EXTENDED`) for >4 GB weight pools; disable unsafe hostbuf coherency assumptions (`#32994`); use `dspqueue` (`read_noblock`) for low-latency batch dispatch; **never** put `/vendor/lib64` globally in Termux `LD_LIBRARY_PATH` when combining OpenCL + FastRPC (`err 114 / 0x72`). Verify ELF 16 KB page alignment for Android 16. |
| **Maintainers** | **Include sampling guardrails for ≤2.75 bpw mode** | **P2** | Default `min_p = 0.01`, `presence_penalty = 1.5` when running ultra-low-bit quants (`IQ1`/`IQ2_XXS`) to prevent repetition loops; standard thinking defaults: `T=1.0, top_p=0.95, top_k=20`. |

---

## 7. Verified Source URLs

- **Qwen4 Official:** https://huggingface.co/Qwen/Qwen4-35B-A3B | `config.json`: https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json | FP8: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 | HF Blog: https://huggingface.co/blog/qwen4
- **Transformers Reference:** https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py | `configuration_qwen4_moe.py`: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py
- **`llama.cpp` Qwen4 (`qwen4exp`):** PR #33626: https://github.com/ggml-org/llama.cpp/pull/33626 | `qwen4exp.cpp`: https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp | `conversion/qwen4exp.py`: https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen4exp.py
- **Quantization:**
  - ISTA-DASLab GSQ-RCO GGUFs: https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF (`tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt`)
  - GSQ paper & code: https://arxiv.org/abs/2604.18556 | https://github.com/IST-DASLab/GSQ
  - RCO paper & code: https://arxiv.org/abs/2605.00649 | https://github.com/IST-DASLab/RCO
  - Unsloth guide & GGUFs: https://unsloth.ai/docs/models/qwen4 | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
  - Basalt NVFP4: https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt | Strata: https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata
  - Radiance IQ4R-V4 & recipe: https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4
  - RadixArk NVFP4: https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 | MLX oQ4e: https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
  - ggml-org GGUF: https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF | Trellis PLE KLD: https://huggingface.co/psymon/Qwen4-35B-A3B-Trellis-GGUF
- **DFlash2:**
  - Checkpoint: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | GGUF: https://huggingface.co/linsonkurian/Qwen4-35B-A3B-Dflash2-GGUF
  - Code: https://github.com/z-lab/dflash/blob/main/dflash/model.py | Blog: https://inco.ai/blog/dflash2/ | Paper v1: https://arxiv.org/abs/2602.06036
  - `llama.cpp` PRs: https://github.com/ggml-org/llama.cpp/pull/33695 | https://github.com/ggml-org/llama.cpp/pull/33879
- **Hexagon v81 / Adreno 840 / SM8850:**
  - Qualcomm V81 HMX PRM: https://docs.qualcomm.com/doc/80-N2040-62/80-N2040-62_REV_AA_Qualcomm_Hexagon_V81_HMX_Programmers_Reference_Manual.pdf
  - `ggml-hexagon` v81 PRs/issues: `#32582` (Hexagon 2.0 INT-HMX), `#33347` (FWHT-32), `#33604` (NVFP4 256× scale boost), `#33831` (GDN HMX), `#33861` (mixed quant), `#33407` (IQ2_XXS LUT), `#33828` (GSQ IQ2_XS/IQ3 gap), `#34016` (`qf32` PHI miscompile in Tools 21.0.04), `#32994` (`HOSTBUF=1` bug), `#32198` (FP16 overflow) — all under `https://github.com/ggml-org/llama.cpp/issues/<num>`
  - `hmx-utils.h`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-utils.h | `hmx-w8a8-utils.h`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-w8a8-utils.h | `htp-ops-lib`: https://github.com/haozixu/htp-ops-lib
  - `OPENCL.md`: https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENCL.md
- **Paolo Rosson (`@redp314`):** https://github.com/pangoleen | https://paolorosson.com/notes
