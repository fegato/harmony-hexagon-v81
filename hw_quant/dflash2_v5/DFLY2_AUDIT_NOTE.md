<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Harmony Contributors -->

# EG-B5 Verbatim Hugging Face Audit: `DFly2` Zero-KV QSA Drafters for `Qwen4-35B-A3B`

**Audit Date:** `2026-12-21` (Live read-only Hugging Face API, `config.json`, `LICENSE`, `README.md`, `TECHNICAL_REPORT.md`, `reference_model.py`, eval JSONs, and safetensors header range reads; zero multi-GB weight downloads)  
**Targets Audited:**
1. **`aktor-lab/DFly2-QSA-Qwen4-35B-A3B`** (`sha: 2e61637d692bf9c35c1d5364430219681c9704d5`, `lastModified: 2026-12-17T13:55:31Z`)
2. **`shisuiki/Qwen4-35B-A3B-DFly2`** (`v2` on `main`, `sha: 7b2a88dc20f2252d63f7c4bf3924366806e730f7`, `lastModified: 2026-12-17T11:04:57Z`)

---

## 1. Executive Summary & Verbatim Comparison

Both repositories are **`Apache-2.0`** clean-room zero-history-KV (`0 B/tok` drafter KV) speculative drafters (`block_size = 8`, `gamma = 7`) for `Qwen/Qwen4-35B-A3B` that share the target's frozen `embed_tokens` and `lm_head` and cross-attend directly into the target's upper-5 QSA sparse `(K, V)` caches (`layers [23, 27, 31, 35, 39]`, `<= 2,051` selected tokens/layer).

Crucially, **both checkpoints shipped major updates on `2026-12-17`** compared to earlier `v1` DFly2 baselines:
- **`aktor-lab/DFly2-QSA-Qwen4-35B-A3B`** (`381.72M` BF16 params, `73` tensors) uses a **5-layer** flat `DFly2QSADraftModel` tapping `qsa_layers = [23, 27, 31, 35, 39]`, adds a `2,049`-param `ConfidenceHead`, and narrows the short-to-`128K` acceptance drop to `0.1260` (`3.9000 -> 3.7740`, sustaining **`3.6211` at `128K`**, `+41.2%` vs live SGLang `DFlash2 B8` `2.5645` on their locked `eval_200` suite).
- **`shisuiki/Qwen4-35B-A3B-DFly2` (`v2`, `R2-Lean-445M`)** is a **breaking architecture upgrade** over `v1` (`318.87M`, `65` tensors): **`447.34M` BF16 params (`99` tensors)**, trained on `3.75B` tokens, introducing a native **`HC3` 3-stream Hyper-Connection bus** (`hc_count=3, hc_lowrank=192`) + `b3` rank-256 adapter, `4` trunk layers (`I=8192`) tapping QSA `[23, 27, 31, 35]`, and hoisted Stage-C sequential `AttentiveCorrection` (`I_hc=4096`) tapping QSA **`L39`**. Its 6-bench `radix_pooled` `AL` jumped from `v1` `3.404 / 3.546` to **`4.3833 (T=1.0) / 4.5167 (greedy)`** (`GSM8K 5.5122`, `MATH-500 5.6410`, `HumanEval 5.1977`, `MBPP 4.9951`, `AIME 2026 4.3366`, `MT-Bench 3.0503`, `tool_agent 5.5676`).

| Field / Dimension | `aktor-lab/DFly2-QSA-Qwen4-35B-A3B` | `shisuiki/Qwen4-35B-A3B-DFly2` (`v2` `main`) | Harmony Current `DFlash2` (`Q4DF`) |
| :--- | :--- | :--- | :--- |
| **Verified License** | **`Apache-2.0`** (full `LICENSE` `11,357 B` + card `apache-2.0`) | **`Apache-2.0`** (card `apache-2.0`; no separate `LICENSE` file in tree) | **`Apache-2.0`** (`OceanZ`/`RadixArk`) |
| **Architecture Class** | `DFly2QSADraftModel` (`dfly2_qsa`) | `Q4DFly2R2DraftModel` (`q4_dfly2_kv_r2`) | `DFlash2DraftNet` (`Q4DF` `81` tensors) |
| **Weight File & Size** | `drafter_best.safetensors` (`763,446,802 B`, `73` BF16 tensors) | `model.safetensors` (`894,694,184 B`, `99` BF16 tensors) | `model.safetensors` (`790.3 MB`, `81` BF16 tensors) |
| **Weight SHA-256** | `a8f29cccc60aca794bcf5d8621ca3df3c54459aee6c7a8c9e52cde6c512d686a` | `d6b44dc7649cc07630b544d5e867206f5777c00abf44e23cecb9e6145bd897c8` | — |
| **Total Params** | **`381,719,553`** | **`447,341,584`** | `395,158,784` (`267.5M` body + `127.7M` selector) |
| **Draft Layers / MLP** | `5L` flat (`hidden=2048, I=6144`) | `4L` native **`HC3`** (`hc_count=3, lr=192, I=8192`) | `5L` (`hidden=2048, I=6144`, dyn conv `k=2, g=16`) |
| **Attention Geometry** | `16Q / 2KV`, **`head_dim=256`**, `partial_rotary=0.25`, `theta=1e7`, IMRoPE `[11,11,10]`, `use_output_gate=true`, bidirectional block | `16Q / 2KV`, **`head_dim=256`**, `partial_rotary=0.25`, `theta=1e7`, `causal_draft_attn=false`, fused Q-gate `[8192, 2048]` | `16Q / 2KV`, `head_dim=128`, full RoPE `1.0`, `theta=1e7`, `W=2048` ring |
| **QSA Cache Layer IDs** | **`[23, 27, 31, 35, 39]`** (5 trunk layers; correction reuses `L39`) | **`[23, 27, 31, 35]`** (4 trunk layers) + **`correction_kv_layer = 39`** | None (uses `block_input` taps `[20, 24, 28, 32, 36]`) |
| **Draft KV RAM** | **`0 B/tok`** | **`0 B/tok`** | `10.08 MiB` flat (`W=2048` FP16 ring) |
| **Mask Token ID** | `248077` | `248319` *(learned orthogonal `mask_emb[7, 3, 2048]` in Stage A!)* | `248077` |
| **Anchor Ingress** | `mtp_fusion` (`Slot0AnchorFusion`: `enorm`, `hnorm`, `eh_proj[2048,4096]`, `gate[2048]`) | `stage_a` (`4->3` `HC3` ingress: `pre_fc_norm_hidden[8192]`, `b3_down/up` `r=256`, `fc_hidden/embedding[2048,2048]`, `mask_emb[7,3,2048]`, `slot0_gate[3,2048]`, `slot_gate[7,3,2048]`) | `fc[2048, 10240]` concat of 5 `block_input` taps |
| **Sequential Refinement** | `hidden_correction` (`I=2048` SwiGLU + causal `AttentiveCorrectionQSA` on `L39`) + `confidence_head[1, 2048]` | Hoisted `hidden_correction` (`I=4096`, `gate/up_proj_h[4096,6144]` once/block + `gate/up_proj_e[4096,2048]` + block-gated `L39` attn + `final_out_norm[2048]`) | Batched `lm_head` + rank-256 `CandidateSelector` (`top-16`) |
| **Reported Eval `AL`** | Locked `eval_200` offline EDR (`n=199`, `T=0`, MXFP8/FP8): overall **`3.8367`** (`tau_EDR=3.3946`), short `3.9000`, long `3.7740`, **`128K = 3.6211`** (`+1.0566` vs live DFlash2 `2.5645`) | Live FP8 teacher: `radix_pooled` **`4.3833` (`T=1.0`) / `4.5167` (`greedy`)**; `sealed_pooled` **`3.2878` / `3.8287`** (`long_doc 3.9689`, `long_code 3.9282`, `tool_agent 5.5676`) | `OceanZ/DFlash2`: `rp_t0 = 4.7643`, `rp_all = 4.5753`, `sh_code = 5.743` |

---

## 2. Verbatim Tensor Inventories & Exact Shapes

### 2.1 `aktor-lab/DFly2-QSA-Qwen4-35B-A3B` (`73` BF16 tensors, `381,719,553` params)
- **Anchor MTP Fusion (`4` tensors, `8,394,752` params):**
  - `mtp_fusion.eh_proj.weight` `[2048, 4096]`
  - `mtp_fusion.enorm.weight` `[2048]`, `mtp_fusion.hnorm.weight` `[2048]`, `mtp_fusion.gate` `[2048]`
- **`5` Trunk Layers (`layers.{0..4}`, `11` tensors/layer = `55` tensors, `325,081,600` params):**
  - `input_layernorm.weight` `[2048]`, `post_attention_layernorm.weight` `[2048]`
  - `self_attn.q_proj.weight` **`[8192, 2048]`** (16 heads interleaved `[q(256) | gate(256)]`, matching Qwen4 QSA!)
  - `self_attn.k_proj.weight` `[512, 2048]`, `self_attn.v_proj.weight` `[512, 2048]`, `self_attn.o_proj.weight` `[2048, 4096]`
  - `self_attn.q_norm.weight` `[256]`, `self_attn.k_norm.weight` `[256]`
  - `mlp.gate_proj.weight` `[6144, 2048]`, `mlp.up_proj.weight` `[6144, 2048]`, `mlp.down_proj.weight` `[2048, 6144]`
- **Pre-Correction Norm (`1` tensor):** `norm.weight` `[2048]`
- **Sequential `HiddenStatesCorrectionQSA` (`11` tensors, `48,239,104` params):**
  - `hidden_correction.embed_norm.weight` `[2048]`, `hidden_correction.hidden_norm.weight` `[2048]`
  - `hidden_correction.gate_proj.weight` `[2048, 4096]`, `hidden_correction.up_proj.weight` `[2048, 4096]`, `hidden_correction.down_proj.weight` `[2048, 2048]`
  - `hidden_correction.attention.q_in.weight` `[4096, 4096]`, `k_in.weight` `[512, 2048]`, `v_in.weight` `[512, 2048]`, `o_proj.weight` `[2048, 4096]`, `q_norm.weight` `[256]`, `k_norm.weight` `[256]`
- **Detached Confidence Head (`2` tensors, `2,049` params):**
  - `confidence_head.proj.weight` `[1, 2048]`, `confidence_head.proj.bias` `[1]`

### 2.2 `shisuiki/Qwen4-35B-A3B-DFly2` (`v2`, `99` BF16 tensors, `447,341,584` params)
- **Stage A Pre-Mixer `4 -> 3` `HC3` Ingress (`9` tensors):**
  - `stage_a.pre_fc_norm_hidden.weight` `[8192]` (grouped per-stream `4 x 2048`), `stage_a.pre_fc_norm_embedding.weight` `[2048]`
  - `stage_a.fc_hidden.weight` `[2048, 2048]`, `stage_a.fc_embedding.weight` `[2048, 2048]`
  - `stage_a.b3_down.weight` `[256, 2048]`, `stage_a.b3_up.weight` `[6144, 256]`
  - `stage_a.slot0_gate` `[3, 2048]`, `stage_a.mask_emb` `[7, 3, 2048]`, `stage_a.slot_gate` `[7, 3, 2048]`
- **Stage B `4` Native `HC3` Layers (`layers.{0..3}`, `17` tensors/layer = `68` tensors):**
  - `attn_hc.{hc_norm[6144], input_mix_weight_down[192,6144], input_mix_weight_up[6144,192], block_inject_weight[3,6144]}`
  - `mlp_hc.{hc_norm[6144], input_mix_weight_down[192,6144], input_mix_weight_up[6144,192], block_inject_weight[3,6144]}`
  - `self_attn.{q_proj[8192,2048], k_proj[512,2048], v_proj[512,2048], o_proj[2048,4096], q_norm[256], k_norm[256]}`
  - `mlp.{gate_proj[8192,2048], up_proj[8192,2048], down_proj[2048,8192]}`
- **Final `HC3` Mixer + Shared Output Norm (`4` tensors):**
  - `final_hc_mixer.{hc_norm[6144], input_mix_weight_down[192,6144], input_mix_weight_up[6144,192]}` (no inject)
  - `final_out_norm.weight` `[2048]` (initialized `2.8`, Gemma `Qwen4RMSNorm`!)
- **Stage C Hoisted Sequential `AttentiveCorrection` (`18` tensors):**
  - Norms: `embed_norm[2048]`, `hidden_base_norm[2048]`, `hidden_hc_norm[6144]`
  - Hoisted SwiGLU: `gate_proj_h[4096,6144]`, `up_proj_h[4096,6144]` (computed ONCE/block), `gate_proj_e[4096,2048]`, `up_proj_e[4096,2048]`, `down_proj[2048,4096]`
  - Block-gated `L39` QSA + causal intra-block attention: `q_in[4096,4096]`, `k_blk_proj[512,4096]`, `v_blk_proj[512,4096]`, `o_proj[2048,4096]`, `q_norm[256]`, `k_blk_norm[256]`, `block_gate[16,4096]`, `block_gate_bias[16,16]`, `block_rel_bias[16,16]`, `block_sink[16]`

---

## 3. Exact Draft Math & Critical `SM8850` Roofline / Rule-2 Audit

### 3.1 Exact Draft Execution Flow
1. **Shared QSA `(K, V)` Reuse (`0 B` Draft KV):**
   - Each draft layer `i` reads the target's already-stored post-RoPE `(K_sel, V_sel)` (`<= 2,051` tokens per layer, stored in Harmony's `K8V4_G64 + kv_v_center` paged cache!) from its paired QSA layer (`[23,27,31,35,39]` for `aktor-lab`; `[23,27,31,35]` + `L39` for `shisuiki v2`), concatenated with the 8 local intra-block `(K, V)` pairs (`partial_rotary_factor = 0.25`, `rotary_dim = 64`, `rope_theta = 1e7`).
   - All QSA-style `q_proj` matrices (`[8192, 2048]`) use Qwen4's interleaved `[q(256) | gate(256)]` layout with `sigmoid(gate)` output gating (`use_output_gate = true`).
   - All RMSNorms in `shisuiki v2` use `Qwen4RMSNorm` (`(1 + weight)` Gemma offset; `HC3` uses `1/hc_count = 1/3` inside `silu(down / 3)`, `mean` over `3` streams, and `2 * sigmoid(inject / 3)`).
2. **Stage C Sequential Loop (`slot = 1..7`) — THE Critical Mobile Bottleneck (Rule #2!):**
   - Unlike `DFlash2` (which runs **1 batched `B=8` pass + 1 batched `K=7` `C2A W2` `lm_head` = `121.7 MiB` streamed ONCE**), BOTH `aktor-lab/DFly2-QSA` and `shisuiki/DFly2 v2` run a **7-step sequential autoregressive loop** inside `hidden_correction`:
     - At each slot `k = 1..7`, they embed `prev_tok = drafts[k-1]`, run `hidden_correction` (`gate_proj_e`, `up_proj_e`, `down_proj`, `q_in`, `k_blk/v_blk`, `L39` sparse attn, `o_proj`), AND **must invoke `lm_head` sequentially (`K=1`) `7` separate times** to sample `drafts[k]` before advancing to `k+1`!
   - **Exact `SM8850` LPDDR5X Cost Accounting (`W4_G64` weights, `75.36 GB/s` peak / `68 GB/s` eff.):**
     - **Body (`1x` batched `B=8`):** `aktor-lab` `~170 MiB` (`2.50 ms`); `shisuiki v2` `~195 MiB` (`2.87 ms`).
     - **Sequential `hidden_correction` weights (`7x` streamed because per-step correction weights exceed `8 MiB` VTCM!):**
       - `aktor-lab` correction: `48.2M` params `W4` = `~25.6 MiB` (`~18 MiB` even if `h`-half is hoisted) -> **`7 x 18..25.6 = 126..179 MiB`** (`+1.85..2.63 ms`)!
       - `shisuiki v2` Stage C (non-hoisted `e`-half + attn + `down_proj`): `~46M` params `W4` = `~24.4 MiB` -> **`7 x 24.4 = 171 MiB`** (`+2.51 ms`)!
     - **Sequential `7x` `lm_head` (`C2A W2` `121.72 MiB` streamed `7x` instead of `1x`!):**
       - **`7 x 121.72 MiB = 852.0 MiB`** (**`+12.53 ms`**, vs `1.79 ms` for `1x` batched `DFlash2` `C2A W2`!) — unless an `lm_head` shortlist / Stage-B top-16 candidate rerank approximation is validated via Rule #1!
     - **Total `DFly2` Draft Latency Floor on `SM8850`:** **`~17–18 ms`** (vs **`4.0–4.5 ms`** for `DFlash2` + `C2A W2`!).

### 3.2 Honest Rule-1 / Rule-2 Verdict & When `DFly2` Wins
- **Short/Medium Context (`<= 16K`):** **`OceanZ/DFlash2` (+ `V6-B` aligned `W4Q8` QAT) strictly dominates on `SM8850`**: higher `AL` (`4.58–4.76` vs `3.84` / `4.52`) AND **`4x` faster draft time** (`~4.3 ms` vs `~17.5 ms`) because `DFlash2` batches all 7 `lm_head` slots into a single `121.7 MiB` `C2A W2` pass!
- **Ultra-Long Context (`32K–128K`):** `aktor-lab/DFly2-QSA` sustains **`3.6211` `AL` at `128K` (`+41.2%` vs live DFlash2 `2.5645`)** and `shisuiki v2` hits `3.93–3.97` on long code/docs with `0 B` draft KV. At `128K`, `+41%` higher `AL` can overcome `+13 ms` draft overhead **ONLY IF** either (a) Stage-C sequential `lm_head` is replaced by a **top-64 / top-128 candidate rerank** using a `1x` batched Stage-B `C2A W2` shortlist (`121.7 MiB` ONCE + `7 x 0.12 MiB` exact rerank -> drops draft time from `~17.5 ms` down to **`~6.8 ms`**!), or (b) Blackwell G4 Rule-1 eval confirms `>= +30%` net `V6-B` `AL` gain at `32K–128K` over aligned `V6-B DFlash2`!

---

## 4. Concrete Offline Packer Blueprint (`.q4d` Extension / `Q4DY` Container)

**Incompatibility with existing `Q4DF` v1 (`include/q4_format.h:815-880`):**
- Existing `q4_dflash2_header_t` (`4,096 B`, magic `"Q4DF"`) hardcodes `head_dim=128`, `rotary_dim=128`, `conv_kernel_size=2`, `selector_rank=256`, `codebook_pred_off/succ_off`, and `tap_style=Q4_DF_TAP_BLOCK_INPUT`. Neither `aktor-lab/DFly2-QSA` nor `shisuiki/DFly2 v2` uses dynamic conv2, `head_dim=128`, or `CandidateSelector` codebooks; instead they require `head_dim=256`, `rotary_dim=64`, QSA `K8V4` cache handles at `[23, 27, 31, 35, 39]`, `Q4MTPFusion`/`HC3` ingress, and sequential `HiddenStatesCorrection`.

**Recommended Clean Packer Spec (`hw_quant/dflash2_v5/pack_dfly2_q4d.py`, gated behind Blackwell G4 Rule-1 `32K–128K` eval):**
1. **Container Magic & Header:** New `4,096 B` header magic **`"Q4DY"`** (or `Q4DF` `version = 2` with explicit `variant_id`: `1 = AKTOR_DFLY2_QSA_5L`, `2 = SHISUIKI_DFLY2_R2_HC3_4L`), reusing Harmony's exact `q4_tensor_desc_t` directory and `4 KiB`-aligned payload slabs.
2. **Quantization Policy (Exact Hexagon v81 ABI Match):**
   - Heavy 2D projections (`layers.*.self_attn.{q,k,v,o}_proj`, `layers.*.mlp.{gate,up,down}_proj`, `hidden_correction.{gate,up,down,q_in,k_blk,v_blk,o_proj}`, `mtp_fusion.eh_proj`, `stage_a.fc_*`): **`W4_G64 + FWHT-64` (`TILE32`, `scale_exp_bias = +7`, non-FTZ)** (every input dim `2048/4096/6144/8192` is a multiple of `64`; `hc_down/up` `K=192` in `shisuiki v2` is also a multiple of `64` -> `0` padding needed!).
   - Control/small tensors (`*_norm.weight` pre-folded `+1.0` to match `.q4rm` `Q4_MODEL_FLAG_NORMS_PREFOLDED`, `confidence_head`, `mtp_fusion.gate`, `stage_a.{slot0_gate,mask_emb,slot_gate,b3_down/up}`, `block_gate*`, `block_rel_bias`, `block_sink`): **`FP32` / `BF16` (`< 2 MiB` total)**.
   - **Estimated Packed File Size:** **`~198 MiB`** (`aktor-lab 5L`) / **`~232 MiB`** (`shisuiki v2 4L HC3`).
3. **Mandatory Rule-1 Pre-Gate Before Writing DSP Kernels:**
   - Benchmark BOTH `aktor-lab/DFly2-QSA` and `shisuiki/DFly2 v2` against aligned `V6-B DFlash2` on Blackwell G4 over `2K / 32K / 64K / 128K` real `V6-B` prompts, testing **batched Stage-B top-64 shortlist + Stage-C rerank** vs exact 7x `lm_head`. Only build `dsp/spec_dfly2.c` if `32K–128K` net modeled `SM8850` `tok/s` beats `V6-B DFlash2` by **`>= +15%`**!
