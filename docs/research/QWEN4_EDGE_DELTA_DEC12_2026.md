# Qwen4-35B-A3B Edge, Snapdragon & Hexagon v81 Ecosystem Delta (`2026-12-09` → `2026-12-12`)

> **Audit Window:** `2026-12-09 00:00Z` through `2026-12-12 19:00Z` | **Target System:** Harmony (`Qwen/Qwen4-35B-A3B` bare-metal Hexagon v81 + `FITQ32 v4` `arm16`/`arm17` + `q4-npu` v3.6 + 27L ViT Vision + exact `40.96 GB` BF16 Engram on Redmagic 11 Pro `SM8850`, 16 GB LPDDR5X, Adreno 840v2, Oryon v3 `6T`, UFS 4.1).
> **Hygiene & Guardrails:** Live primary-source GitHub commits/patches, Hugging Face API/model cards, and arXiv records only. **Strict OSI license gate enforced** (zero code reused from `AGPL-3.0`, `OOML`, or unlicensed repos). All Harmony extrapolations obey **Real-Data Ceiling First** and **Full-System Cost Accounting**.

---

## 1. Executive License & Activity Ledger (`2026-12-09` → `2026-12-12`)

| Repo / Hub | Verified License (`2026-12-12`) | Dec 9–12 Activity | Head SHA / Tag | Policy for Harmony |
| :--- | :---: | :--- | :---: | :--- |
| **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** (`ggml-hexagon`, `qwen4exp.cpp`, `ggml-opencl`) | **MIT** | **HOT:** `6` merged `ggml-hexagon` commits, `2` merged `qwen4exp.cpp` commits, `4` Adreno OpenCL fixes, `#33963` in-graph MoE cache, `#34319` DFlash2 multimodal crash fix | `65c49a2e29` (`Dec 12`) | **Permissive** — clean-room patterns & silicon bug alerts (`#34017`, `#34257`, `#34260`, `#34505`, `#34319`) |
| **[`ThinkOffApp/TensorFold`](https://github.com/ThinkOffApp/TensorFold)** (`android-vulkan`, `android-0.4.0`, `phone-preview`, `main`) | **Apache-2.0** *(verified `LICENSE` on `e0150fd557`)* | **HOT:** Brand-new Android Vulkan 1.4 Qwen4 NVFP4 engine (`vulkan_m1` on Adreno 840), `16 KB` page alignment, chunked layer-major prefill, `O_DIRECT` + thermal-aware prefetch | `e0150fd557` (`Dec 10`) / `d7e9f05617` (`Dec 9`) | **Permissive (engine repo ONLY)** — **EXCLUDE** `AGPL-3.0` app repos (`tensorfold-android`, `tensorfold-iphone`)! |
| **`BobClawblaw/TensorFold`** & **`BobClawblaw/tensorfold-qwen4-ios`** | **HTTP 404** *(removed/moved)* | Deleted/moved; iOS Metal lives in `ThinkOffApp/TensorFold@compile-qwen4-ios` (`Apache-2.0`); `BobClawblaw` hosts HF EXL3 packs (`Apache-2.0`) | N/A | Use `ThinkOffApp/TensorFold` (`Apache-2.0`) only |
| **[`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq)** & **[`aktor-lab/Qwen4-TensorFold-FITQ`](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ)** | **Apache-2.0** *(note: `DFlash2-FITQ-6.00bpw` HF card lists `other` on drafter weights)* | **HOT:** `FITQ v1.0.3` serving fork (`qwen4-fitq` @ `3accfe344`, `plain8_u1`, `widecopy-127`, Cold-Expert Offload, 3.00–6.00 bpw packs) | `3accfe344a` (`Dec 12`) | **Permissive** for recipes/code; verify drafter weight license |
| **[`simplexai-labs/PolyStrata`](https://github.com/simplexai-labs/PolyStrata)** (`2,559★`) | **MIT** | **HOT:** `20+` Dec 12 commits: router `+inf/NaN` guard (`#675`), DFlash2 L36 race (`88dcc0ab`), `--vram-pool` recovery (`#677`), staged 8-row HC norm, `RO-GDN` UMA finding, Omni-Tree v2 | `88dcc0ab18` (`Dec 12`) | **Permissive** — direct bugfixes & architecture lessons |
| **[`catonooka/nefon`](https://github.com/catonooka/nefon)** (`32★`) | **MIT** | **HOT (`v0.3.0`):** Reference Qwen4-MoE ViT parity fixes (`2.5e-5` Frobenius), single-OpenMP-team spin barrier (`-274K` futexes!), MRoPE `get_rope_index()` | `b83dd72617` (`Dec 11`) | **Permissive** — **CRITICAL audit for Harmony 27L ViT!** |
| **[`int3ks/BigMoeOnEdge-Snap`](https://github.com/int3ks/BigMoeOnEdge-Snap)** (`13★`) | **Apache-2.0** | `5` UI/doc commits Dec 12 (`docs/DECISIONS.md` confirms `SM8850` MagicPad 3 Pro decodes on cores `0–5` to cut heat); `0` C++ engine diffs | `acedf88096` (`Dec 12`) | **Permissive** — thermal core-pinning A/B signal |
| **[`apirathaiya/aiistream-q4`](https://github.com/apirathaiya/aiistream-q4)** (`14★`) | **Apache-2.0** | **Dormant:** `0` commits since `2026-12-08T07:53Z` | `9240049411` (`Dec 8`) | No delta |
| **[`Anemll/anemll-forge`](https://github.com/Anemll/anemll-forge)** (`80★`) | **MIT** | `0` commits on `main`; `qwen4-35B` updated Dec 12 README only (Apple SME2 Accelerate docs `0.91–2.04 TFLOPS`); no new GDN/WY commits | `123019ce1f` (`Dec 12`) | No new Hexagon-relevant delta |
| **[`Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake)** | **Apache-2.0** | **MAJOR (`v1.0.2`, Dec 11):** **`-43.63%` forward KL (`0.0825 → 0.0465`) across `84/84` docs**, Top-1 `91.18→93.26%`, flips `424→178`, `13.922 GiB` GPU | `4bdd26fe20` (`Dec 11`) | **Permissive** — coordinate with `@res-quant-formats` for Harmony v4 A100 quant run! |
| **[`Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-{12,16,24}GB`](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB)** | **Apache-2.0** | **`EXL3 v2` (Dec 9–10):** `12GB` (`10.15 GiB`, `KL 0.0716`, `-4.9%`), `16GB` (`12.03 GiB`, `KL 0.0417`, `-8.7%`), quantized `9.84 GiB` PLE | `9dbd905998` (`Dec 10`) | **Permissive** — quality benchmark anchor |
| **[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)** (`26.28M` dl) | **Apache-2.0** | Added `DFlash2` GGUFs (`Q8_0`, `Q4_K_M`) under `MTP/` (`Dec 9`) | `3260a77d6f` (`Dec 9`) | **Permissive** |
| **[`th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF`](https://huggingface.co/th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF)** & **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** | **Apache-2.0** | **No delta** since `2026-12-07` (`1,339` / `193,722` dl) | `Dec 7` | No delta |
| **[`omko-ai/Qwen4-35B-A3B-QNN`](https://huggingface.co/omko-ai/Qwen4-35B-A3B-QNN)** (`SM8850` QAIRT `2.51.200`) | **OOML (`other`) — NON-OSI!** | **MAJOR (`Dec 12`, `omko 0.6.2`):** **`2,000`-tok TTFT slashed `49.69 s → 18.31 s` (`2.71×`!)**, `24.3 tok/s` decode, `9.5 GB` peak RAM, `KLD 0.189`, `16K` ctx | `cd2f8a9fc9` (`Dec 12`) | **REFERENCE NUMBERS ONLY** (non-OSI OOML; zero weight/code reuse!) |
| **[`RubenTorney/tarkh`](https://github.com/RubenTorney/tarkh)** (`166★`) & **[`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)** (`69.6K` dl) | **GitHub: UNLICENSED (404 `LICENSE`)** / **HF: Apache-2.0** | Merged `v1.3.0` + `v1.3.1` (`quanta_core v6.3`, Dec 10): S24U `256E-Unpruned` `17.83 t/s` B=1 / `16.30` exact JSON / `17.06` w/ lossy `--moe-hot-bias 0.50`; Pi 5 `15.20 t/s` | `e39c4360a2` (`Dec 10`) | **STRICT CLEAN-ROOM ONLY** on GitHub code (still missing `LICENSE`!) |
| **Excluded Copyleft Mobile Repos** (`ThinkOffApp/tensorfold-android`, `ThinkOffApp/tensorfold-iphone`, `ahtx/kindi`) | **AGPL-3.0** | Active Dec 10–11 | — | **EXCLUDED** (copyleft taint risk) |

---

## 2. `ggml-org/llama.cpp` Deep Delta (`ggml-hexagon`, `qwen4exp.cpp`, `ggml-opencl`, `ggml-hrx`)

### 2.1 Six Merged `ggml-hexagon` Commits Newer Than `4a31d3ebe5` (`2026-12-09`)

1. **`65c49a2e29` (`2026-12-12T15:13Z`, PR `#34467`, Max Krasnyansky): `hexagon: support for norm glu mm and another round of mm fusion refactoring`**
   - Fuses **`RMS_NORM_MUL[_GLU]` directly into BOTH HMX (`matmul-hmx-f16.c`, `matmul-hmx-w8a8.c`) AND HVX (`matmul-hvx.c`) matrix multiplications** (`+1,351 / -503` lines across `11` files), and unifies matmul activation prep into a staged DMA pipeline (`matmul-ops.c`).
   - Eliminates DDR round-trips between RMSNorm/SwiGLU and the subsequent linear projection — directly mirrors Harmony's VTCM-fused `gate+up+SwiGLU+down` and `RMSNorm+FWHT+A8` design.
2. **`8b80239087` (`2026-12-12T02:38Z`, PR `#34453`, Max Krasnyansky): `hexagon: a couple of glu/silu/sigmoid optimizations`**
   - **`glu-ops.c`:** Pairs two `HVX_Vector` lanes into `hvx_vec_fast_sigmoid_f32_guard_pair()` (explicitly guarded with `_Pragma("clang loop pipeline(disable) unroll(disable)")` to prevent Clang/LLVM 21 software-pipeliner spill regressions!).
   - **`ssm-conv.c`:** Adds **`hvx_ssm_conv_token_4_dot_f16_f16_fast()`** (native FP16 `d_conv=4` causal conv1d processing `64` channels/iter) + **in-place FP16 SiLU** — directly targeting Gated DeltaNet's `conv1d + SiLU` hot stage!
3. **`1f48d0c2df` (`2026-12-12T00:06Z`, PR `#34443`, Max Krasnyansky): `hexagon: another round of dma pipelines cleanup`**
   - Refactors DMA loops across `matmul-hmx-f16.c`, `matmul-hmx-w8a8.c`, `conv2d-ops.c`, `flash-attn-ops.c`, `gated-delta-net-ops.c`, and `lightning-indexer-ops.c` to enforce a strict **prologue / steady-state / epilogue** FIFO invariant (pushing zero-nrows dummy output descriptors in the prologue so every steady-state pop/push pairs cleanly without needing `dma_queue_flush()`). Documents `dma-pipeline.h` vs custom `dma-queue.h` in `docs/backend/snapdragon/developer.md`.
4. **`39e0748777` (`2026-12-10T19:41Z`, PR `#34257`, 吴旭云 + Max Krasnyansky): `hexagon: vectorize scale loads in flat f32 dequantize helpers`**
   - **Commit 2 explicitly states: `"hexagon: remove scalar vtcm accesses from dequantizers"`** — replaces `Q6_Vh_vsplat_R(*(const int16_t *)&src[i].d)` with an unaligned vector load (`*(const HVX_UVector *)&src[i]`) + `hvx_vec_repl_f16(raw)` + `Q6_V_vror_VR(raw, SIZEOF_FP16)`! Independent upstream confirmation of Harmony's **`NG-HW-VTCM-SCALAR`** rule (zero scalar VTCM loads!).
5. **`03ab4fa02a` (`2026-12-10T18:26Z`, PR `#34280`, Jhen-Jie Hong): `hexagon: add IQ4_XS support`**
   - Repacks `IQ4_XS` on host (`htp-repack.cpp`) into standard `576 B` (`32×32`) `IQ4_NL` tiles with pre-computed FP16 group scales `d * (ls - 32)` (slightly larger than `block_iq4_xs` and rounded to FP16, reusing existing `iq4_nl_to_fp16_lut` kernels).
6. **`62e9a6c569` (`2026-12-10T21:46Z`, PR `#33570`, Todor Boinovski): `hex-conv2d: fix fold path compute when output has short rows (ow < 11)`**
   - Fixed silent zeroed lanes in `conv2d_hmx_win_croutons_fold` (`pc[4]` truncated small `OW` croissants spanning up to 12 rows → sized `pc[32]`).

### 2.2 `ggml-hexagon` W8A8 HMX (`matmul-hmx-w8a8.c`), `hmx-queue.h` & Critical Issue `#34017`

- **Upstream HMX W8A8 Defaults (`docs/backend/snapdragon/README.md` + `htp/matmul-hmx-w8a8.c` + `htp/hmx-queue.h`):**
  - Default matmul mode is **`GGML_HEXAGON_MM_SELECT=3` (`W8A8` INT8 HMX)** for `M > 4` (HVX fallback for `M <= 4`), using `2048`-element K-groups (`HTP_MM_HMX_W8A8_KGROUP_TILES`), `GGML_HEXAGON_DMA64=1` enabled by default on **v81+**, and `GGML_PREC_F32`-tagged projections automatically dropping to `FP16` HMX.
  - **`hmx-queue.h` (`v81` Spin Tuning!):** Sets `#if __HVX_ARCH__ > 79: #define HMX_QUEUE_POLL_COUNT 2000` vs `1` on v79/older — proving Qualcomm tunes `v81` (`SM8850`) HMX worker queues to spin-poll `2,000` iterations before futex sleep (`HAP_compute_res_hmx_lock` held across queue bursts)!
  - **VTCM Guard Space (`developer.md`):** Reserves `HTP_VTCM_GUARD_SIZE` (`128 B`) at physical VTCM end + `4 KiB` guard page on shared DDR buffers so HVX can issue unbranched tail `vmem`/`vmemu` loads safely.
- **CRITICAL ACCURACY BUG — [Issue `#34017`](https://github.com/ggml-org/llama.cpp/issues/34017):**
  - `Eval bug: ggml-hexagon: Q6_K W8A8 HMX produces severe accuracy corruption with default GGML_HEXAGON_MM_FWHT=1` (online block-32 FWHT along `K` in W8A8 HMX on Hexagon v79 corrupts `Q6_K` logits unless `GGML_HEXAGON_MM_FWHT=0` is forced!).
  - **Harmony Relevance:** When evaluating any W8A8 INT8 HMX prefill PRs (`#10`/`#28`), NEVER mix online block-32 FWHT with non-Hadamard `Q6_K`/`Q8` weights without bit-exact KLD/cos parity checks!

### 2.3 `qwen4exp.cpp`, Speculative Decoding, MoE Cache, OpenCL & `ggml-hrx` Delta

| PR / Commit | Date | Status | Key Technical Finding & Direct Harmony Impact |
| :--- | :---: | :---: | :--- |
| **`#33007` (`d521ac526c`)** | `Dec 10` | **MERGED** | **`qwen4exp`: QSA attends via compact K/V row lists (`ggml_internal_top_k_rows` + `ggml_flash_attn_ext_rows`, 1 list per 8 prompt tokens / 1 per decode token).** Also fixed a **greedy non-determinism bug**: unsorted radix top-k picks changed floating-point summation order across runs → **always sort QSA selected row indices in ascending/pick order!** |
| **`#34164` (`d820375bd3`)** | `Dec 10` | **MERGED** | **`qwen4exp`: Uses `ggml_conv_2d_dw_direct` (`4×1` kernel, dilation `3`)** for Layer-1 PLE conv instead of `im2col + mul_mat`. |
| **`#33963` (`a9f80d4b70`)** | `Dec 12` | **MERGED** | **`moe-cache`: In-graph cache lookup/fill/book (`ggml_internal_cache_{assign,fill,book}`)** for ubatches `<= 8` tokens without splitting the graph per MoE layer. |
| **`#34319` (`d5bb2d0f8c`)** | `Dec 10–12` | **OPEN** | **CRITICAL BUG ALERT: `DFlash`/`DFlash2` crashes on multimodal (image) inputs!** Image chunks advance target `pos` without writing rows to the draft KV cache, causing a non-consecutive position gap on the next draft step. Fix: `ensure_contiguous_to()` pads the image-token span in draft KV with zero rows. **Audit Harmony's `DFlash2` + `27L ViT` pipeline for this exact bug!** |
| **`#34480` & `#34481`** | `Dec 12` | **OPEN** | QSA row-sparse FA without full-cache F16 conversion buffer (`vec` kernel fallback prevents long-ctx OOM); CPU-side QSA idx gather when `--no-kv-offload`. |
| **`#34215`** | `Dec 12` | **OPEN** | `BF16` for `SSM_CONV` and `q, k, v` of `GATED_DELTA_NET` (CPU/CUDA). |
| **`#34260` / `#34505` / `#34312` / `#34483`** | `Dec 10–12` | **OPEN / MERGED** | **Adreno OpenCL bug sweep:** `#34260` clamps OOB source rows & fixes 64-lane barrier divergence in 14 Adreno OpenCL MoE GEMMs; `#34505` fixes `ushort` wrap at `>65,535` routed slots in `moe_reorder_b.cl` (`ushort → uint`); `#34312` drops `334 MiB` unused Adreno weight-transpose staging buffers; `#34483` caches `CL_DEVICE_MEM_BASE_ADDR_ALIGN`/`max_alloc_size` at device probe. |
| **`ggml-hrx` (`-DGGML_HRX=ON`)** | `Dec 2026` | Experimental | JIT-compiled `hrx-system` backend staged via `ROCm/ggml-staging-automation` / `ggml-org/ggml` — **NOT** a Snapdragon/Hexagon NPU backend (`NO-GO` for Harmony). |

---

## 3. Edge & Mobile Engine Repo Deltas (`2026-12-09` → `2026-12-12`)

### 3.1 `ThinkOffApp/TensorFold` (`Apache-2.0`) — New Android Vulkan 1.4 Qwen4 Engine (`vulkan_m1`)

- **Branch `android-vulkan` (`d7e9f05617`, `2026-12-09`) & `android-0.4.0` (`e0150fd557`, `2026-12-10`):**
  - Introduces **`vulkan_m1/`** — a standalone Zig 0.17 + C + GLSL **Vulkan 1.4 compute engine for `Qwen4-35B-A3B NVFP4`** verified on **Adreno 840 (Samsung Galaxy Z Fold8; S26 Ultra under measurement)**, exporting JNI C ABI `libtensorfold_vulkan.so`.
  - **Key Clean-Room Architectural Mechanics (Permissive Apache-2.0):**
    1. **Layer-Major Chunked Prefill (`TF_VK_PREFILL_CHUNK=2..512`, bit-exact!):** Runs attention/GDN token-by-token across a chunk of `N` prompt tokens, records each token's router picks & MLP inputs (`~80 KB`/token-pair = `2.7 MB` at `N=64`, requires `>=320` expert slots), loads the **union of picked experts for layer `L` once**, then evaluates all `N` expert MLPs from kept inputs — **100% bit-exact logits** with dramatically fewer UFS reads!
    2. **Fused 2-Position `*_m2` Shaders + Requantized `NVFP4` MTP-1 (`requant_mtp_nvfp4.py`):** Converts BF16 `mtp.*` 256 experts into compact `NVFP4` (`mtp_experts_nvfp4.safetensors`), drafting 1 token and verifying 2 positions per pass in fused `*_m2` GLSL shaders (`gdn_recur_m2`, `hc_up_mix_q4_m2`, `moe_combine_shared_m2`, etc.).
    3. **`O_DIRECT` Default + Frequency-Weighted Eviction + Thermal-Aware Prefetch Pause:** `8` I/O threads (`2` chunks/proj), `O_DIRECT` default, `TF_VK_CACHE_MB` capped at `3,584 MB` on 12 GB phones (`e0150fd557`), and **`TF_VK_SPEC_TOPK` read-ahead automatically pauses while Android reports thermal throttling** (preventing speculative UFS reads from heating the phone further!).
    4. **Android 15/16 `16 KB` ELF Page Alignment (`e0150fd557`):** Links `libtensorfold_vulkan.so` with `16 KB` page alignment (mandatory for Play Store / Android 16 JNI libs).
    5. **`power_ablation.sh` (`TF_VK_GPU_ONLY` / `TF_VK_IO_ONLY`):** Clean methodology to isolate GPU vs UFS battery draw at fixed decode cadence!

### 3.2 `catonooka/nefon` (`MIT`, `v0.3.0`, `2026-12-11`) — Critical Qwen4 ViT Parity & Spin-Barrier Wins

1. **Reference Qwen4-MoE Vision Tower Parity (`06b6bcaad2`, relative Frobenius `2.5e-5` vs `transformers`):**
   - **CRITICAL AUDIT ITEM FOR HARMONY 27L ViT:** `nefon` discovered its initial ViT had `0.46` cosine (random noise!) until fixing four exact Qwen4-MoE ViT invariants:
     - **Axial 2D RoPE** on `q` and `k`: **`18` frequencies per axis over the `72`-dim head** using patch-grid `(h, w)` coordinates.
     - **Temporal patch attention masking:** Bidirectional attention strictly inside **one temporal patch (frame pair)** only.
     - **Mixed GELU activation:** **Spatial merger uses EXACT `erf` GELU**, whereas **ViT block MLPs keep `GELU-tanh`!**
     - **MRoPE `(t, h, w)` position table (`d7547273e4`, `a9c27a784c`):** Pinned to reference `get_rope_index()`, installed before image prefill and cleared cleanly afterward.
2. **Single-OpenMP-Team Sense-Reversing Spin Barrier (`ad93bc334b`):**
   - Profiling `nefon-serve` with `/proc schedstat` + `strace` revealed per-op OpenMP regions caused **`274,000` futex calls over 2 images** (`60%` off-CPU stall!).
   - Replacing per-op barriers with **one persistent worker team + sense-reversing spin barrier** (4-row GEMM token partitioning kept thread-local across Attention/LayerNorm/GELU/residual with only 2 barriers/block) cut `448×448` ViT encode **`2.3–2.6 s → 1.8 s`** and `768×768` **`7.7–8.8 s → 6.4 s`** (**bit-exact `cos=1.000000`**!).
3. **`--no-ngram-draft` (`901210e394`):** Explicit CLI toggle for bit-reproducible greedy regression testing.

### 3.3 `simplexai-labs/PolyStrata` (`MIT`, `2026-12-12`) — Router Stability, HC Norm Staging & UMA RO-GDN

- **`b5b55ddad7` (PR `#675`):** Ported `+inf` / `-inf` / `NaN` guards into 256-expert parallel router (`poly_route_256_t`), eliminating `480` non-finite parity mismatches across gates `0, 2, 3, 4`.
- **`88dcc0ab18`:** Fixed a `DFlash2` Layer-36 synchronization event race.
- **`1cd980983c` (PR `#677`):** Fixed post-prompt expert cache recovery under `--vram-pool` so prompt sweeps don't leave the decode pool fragmented/under-provisioned.
- **`24cd977df5`:** (a) Persistent `512 KiB` 8-row Hyper-Connection RMSNorm staging (`rows=5..8`) eliminated **`33×` redundant norm loads**; (b) **Opt-in read-only GDN/PLE verify (`RO-GDN`) explicitly left OFF on UMA** because inline snapshots are faster than read-only double-pass verify on unified memory — **validates Harmony's inline GDN checkpoint/rollback design!**; (c) Tightened `Omni-Tree` SAM override so n-gram matches stop hijacking short neural drafts.
- **`5a6fbeb61a` (PR `#674`):** Opt-in `reasoning_loop_recovery` wrap mode (catches `<think>` repetition loops cleanly).

### 3.4 Other Tracked Repos (`BigMoeOnEdge-Snap`, `aiistream-q4`, `anemll-forge`, `tarkh`)

- **`int3ks/BigMoeOnEdge-Snap` (`Apache-2.0`, `acedf88096`, `Dec 12`):** `5` app-UI/doc commits; `docs/DECISIONS.md` notes on **`SM8850` (MagicPad 3 Pro)**: *"Decode runs on cores 0–5 on the tablet (prime cores add heat)"* — worth an unplugged thermal A/B of Oryon `[0..5]` vs Harmony's `[2..7]` (`4P+2Prime`).
- **`apirathaiya/aiistream-q4` (`Apache-2.0`) & `Anemll/anemll-forge` (`MIT`):** Zero new Hexagon-relevant engine commits Dec 9–12 (`Anemll` `qwen4-35B` commit `123019ce1f` only documented Apple A20 Pro / M6 SME2 GFLOPS).
- **`RubenTorney/tarkh` (`UNLICENSED`, `v1.3.1` `e39c4360a2`, `Dec 10`):** Merged `v1.3.0` + `v1.3.1` (`quanta_core v6.3`, still **no `LICENSE` file** → clean-room only!). S24 Ultra `256E-Unpruned-v2` hit `17.83 tok/s` CLI `B=1` (`98.7%` LRU), `16.30 tok/s` exact JSON, and `16.68–17.06 tok/s` with `--moe-hot-bias 0.50` (**lossy router bias — `NO-GO` for Harmony!**), plus HTTP MTP prompt KV-sync fix (`52f045040a`).

---

## 4. Hugging Face `Qwen4-35B-A3B` Drops (`2026-12-09` → `2026-12-12`) & New Research

### 4.1 Notable Hugging Face Drops (`2026-12-09`–`12`)

| HF Repo | Date | License | Key Verified Metrics & Relevance to Harmony |
| :--- | :---: | :---: | :--- |
| **`omko-ai/Qwen4-35B-A3B-QNN`** | `Dec 12` | **OOML** *(ref only!)* | **SM8850 Hexagon NPU (`QAIRT 2.51.200`, `omko 0.6.2`):** **`2,000`-tok TTFT dropped `49.69 s → 18.31 s` (`~109 tok/s`, `2.71×` faster!)**, **`24.3 tok/s` decode**, `12.2 GB` trunk + `11.5 GB` compressed PLE, **`9.5 GB` peak RAM**, `16K` ctx, text-only, `KLD = 0.189` / `86.9%` top-1. **Target to beat on SM8850:** Harmony already beats `0.189` KLD (`V3_bal_11g` `0.177`, `V3_iq_13g` `0.111`, `V3_max_17g` `0.054`) with exact `40.96 GB` BF16 Engram + native 27L ViT! |
| **`Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake`** | `Dec 11` | **Apache-2.0** | **`fitq v1.0.2`:** **`-43.63%` forward KL (`0.082501 → 0.046506`) across `84/84` docs (`72×4K + 12×16K`)**, Top-1 `91.18% → 93.26%`, flips `424 → 178`, `Δ PPL +2.25% → +0.82%`, `13.922 GiB` text GPU weights + `20.5 GB` `int8row` PLE. Confirms Harmony's v4 `FITQ` trajectory! |
| **`aktor-lab/Qwen4-35B-A3B-FITQ-{3.00..6.00}bpw`** + `DFlash2-FITQ-6.00bpw` | `Dec 12` | **Apache-2.0** *(drafter `other`)* | `3.00 bpw`: `13.15 GiB`, **`KLD = 0.092133`**, `90.04%` top-1, `99.19%` top-5 (`92.51 t/s` RTX 5060 Ti 16 GB); references `FITQ v1.0.3` (`1197886d`). `DFlash2-FITQ-6.00bpw` (`455.7 MB`, `0.28 GiB` device) gives `+7.76%` single-stream speedup vs BF16 drafter at 100% parity. |
| **`wrldsuksgo2mars/Qwen4-35B-A3B-FITQ-K{2,3}-MC`** | `Dec 12` | **Apache-2.0** | Multi-core `FITQ K2/K3` routed experts + `BF16`/`K8`/`K6` selectable core + `F8_E4M3` PLE (official `0.005126953125` scale) + BF16 MTP/HC/GDN controls. |
| **`Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-{12,16,24}GB`** | `Dec 10` | **Apache-2.0** | `v2-12GB` (`2.0 bpw`, `10.15 GiB` GPU): `KL 0.0716` (`-4.9%`); `v2-16GB` (`2.5 bpw`, `12.03 GiB`): `KL 0.0417` (`-8.7%`), `430.4 t/s` w/ MTP (`77%` acc); shrinks PLE to `9.84 GiB`. |
| **`unsloth/Qwen4-35B-A3B-GGUF`** | `Dec 9` | **Apache-2.0** | Added `DFlash2` `Q8_0` & `Q4_K_M` GGUFs under `MTP/` (`3260a77d6f`). |
| **`san-digital/Qwen4-35B-A3B-tokspur-DFlash2`** | `Dec 12` | **Apache-2.0** | `431 MB` `Q8_0` / `790 MB` BF16 DFlash2 (`Loop-DFlash2` finetune), `8.1×` on M5 Max (`484/484` exact). |
| **`OpensourceWTF/Qwen4-35B-A3B-HINT4{M,L,XL}`** | `Dec 11–12` | **Apache-2.0** | Block-256 signed Hadamard + `HINT8` trunk + `4.375 bpw` `HINT4L` experts + exact `40.96 GB` BF16 PLE (`KLD 0.0392`, `92.21%` top-1, Apple M5 NAX). |

### 4.2 Brand-New SM8850 Mobile Sparse-Prefill Paper: `TileWeave` (`arXiv:2611.00408`)

- **Authors:** Wentao Ni, Hong Cai, Mingu Lee, Chihao Yu, Zhongming Yu, Hejia Zhang, Kangqi Zhang, Fatih Porikli, Zhijian Liu, Jishen Zhao (**Qualcomm AI Research + UCSD**).
- **Core Idea:** Block-sparse prefill attention creates irregular key-block selections that hurt mobile NPU utilization (Hexagon HMX wants large, regular tiles). **TileWeave** partitions sparse key blocks by **cross-query reuse**:
  - **High-reuse key blocks** execute in **coarse regular tiles on the Hexagon NPU (HMX)**.
  - **Low-reuse / irregular key blocks** run on the **Adreno GPU** only for the query blocks that selected them, streaming GPU partials in NPU consumption order for zero-copy merge into NPU's output accumulator.
- **Measured on `SM8750` & `SM8850`:** **`1.35×–3.23×` faster full-model prefill** than XAttention over `1K–16K` tokens and up to **`1.58×` faster than dense attention** with zero RULER/LongBench accuracy loss. Directly applicable to Harmony's `10` QSA full-attention layers (`pp >= 2K`) across Hexagon v81 + Adreno 840v2!

---

## 5. Ranked Clean-Room Extrapolations for Harmony (`SM8850`)

| # | Extrapolated Finding | Primary Source (License) | Verdict | Concrete Harmony Action & Full-System Cost Accounting |
| :-: | :--- | :--- | :---: | :--- |
| **1** | **Audit Harmony 27L ViT against `nefon`'s 4 Qwen4-MoE ViT invariants (exact `erf` GELU in merger vs `GELU-tanh` in MLPs, 18-freq axial 2D RoPE on `d=72`, single-temporal-patch mask, MRoPE `get_rope_index()`) + Single-Team Spin Barrier** | `catonooka/nefon` `06b6bca` & `ad93bc3` (**MIT**) | **GO** *(Immediate Audit!)* | Zero memory cost; catches silent ViT cosine bugs (`0.46 → 1.000`) AND eliminates thousands of `futex` round-trips on Oryon CPU ViT (cuts `448×448` encode `~25–30%`, `0%` NPU contention). |
| **2** | **Fix `DFlash2` + Multimodal Image-Token KV Gap (`ensure_contiguous_to`)** | `llama.cpp` PR `#34319` (**MIT**) | **GO** *(Correctness Bug Guard)* | Prevents `DFlash2` position-gap crash/corruption whenever an image turn injects ViT visual tokens ahead of text decode (`0` steady-state overhead). |
| **3** | **Sort QSA Selected KV Row Indices Deterministically (`#33007`) & Guard 256-Expert Router Against `+inf`/`-inf`/`NaN` (`#675`)** | `llama.cpp` `#33007` + `PolyStrata` `#675` (**MIT**) | **GO** | Guarantees bit-reproducible greedy decoding under QSA (`0` extra RAM, `<1 µs`) and eliminates silent `NaN`/`+inf` router divergence on extreme activations. |
| **4** | **Apply `ggml-hexagon` v81 Kernel Tricks: Zero Scalar VTCM Loads (`#34257`), Native `f16` `ssm-conv4` + Paired `sigglu` (`#34453`), `HMX_QUEUE_POLL_COUNT=2000` on `v81`, & Fused `RMSNorm+GLU+MM` (`#34467`)** | `ggml-org/llama.cpp` (`#34257`, `#34453`, `#34443`, `#34467`, **MIT**) | **GO** *(DSP Sprint / PR Review)* | Directly informs `@dsp-kernels` Cluster A/C review (`arm17+` & HMX PRs `#10`/`#28`/`#30`): verify `0` scalar VTCM reads, use `clang loop pipeline(disable)` where Clang 21 spills paired HVX sigmoid, spin-poll `v81` HMX queue, and fuse `RMSNorm+GLU` before matmul (`0` extra VTCM). |
| **5** | **Enforce Adreno OpenCL Safety Checklist (`#34260` OOB/barrier divergence, `#34505` `uint` reorder index, `#34312` zero dead staging buffers) + `16 KB` ELF Page Alignment (`e0150fd`) + Thermal-Aware Prefetch Pause (`vulkan_m1`)** | `llama.cpp` (`MIT`) + `ThinkOffApp/TensorFold` (**Apache-2.0**) | **GO** *(Host / OpenCL PR Review)* | Directly informs `@host-runtime` Cluster F OpenCL PRs (`#48`/`#64`): check 64-lane barrier uniformity, 32-bit slot indexing, `0` leaked staging buffers, `16 KB` `.so` alignment for Android 16, and pausing speculative UFS expert read-ahead under `THERMAL_STATUS_MODERATE+`. |
| **6** | **Re-Target Harmony v4 Quantizer to `fitq v1.0.2 / v1.0.3` (`-43.6%` KL!)** | `Morrowmake` `v1.0.2` + `aktor-lab` (**Apache-2.0**) | **GO** *(Sync w/ `@res-quant-formats`)* | `Morrowmake` proved `fitq v1.0.2` slashes `Qwen4-35B-A3B` KL from `0.0825 → 0.0465` (`84/84` docs) at identical byte size — must verify whether Harmony's A100 v4 quantizer incorporates `v1.0.2`/`v1.0.3` fixes before burning A100 hours! |
| **7** | **Layer-Major Chunked Prefill (`N=64..256` union expert pin) + `TileWeave` NPU+Adreno Heterogeneous QSA Prefill (`arXiv:2611.00408`)** | `ThinkOffApp/TensorFold` (`Apache-2.0`) + `TileWeave` (arXiv) | **TEST-CEILING-FIRST** | Layer-major chunked prefill (`80 KB`/tok-pair, `0` accuracy loss) minimizes UFS cold-expert re-reads during `pp512–pp2048` (closing `omko-2bit`'s new `18.31 s` `pp2000` mark!). For `pp >= 2K` on the 10 QSA layers, benchmark whether `TileWeave` NPU+GPU split beats pure HMX+QSA on SM8850 (watch DDR contention: concurrent NPU+GPU caps at `64.5 GB/s` vs `75.4 GB/s` solo uDMA!). |
| **8** | **Unplugged Thermal A/B: Oryon `[0..5]` (6 Perf) vs `[2..7]` (4P+2Prime) & `512 KiB` Persistent 8-Row HC Norm Staging** | `BigMoeOnEdge-Snap` (`Apache-2.0`) + `PolyStrata` (`MIT`) | **TEST-CEILING-FIRST** | Measure 5-min sustained unplugged `tok/s` & `battery/temp` for `[0..5]` vs `[2..7]` on Redmagic 11 Pro; test if `512 KiB` batched HC norm staging saves cycles on `B=4..8` verify in `arm17+`. |
| **9** | **Online Block-32 `FWHT` on `Q6_K`/`Q8` W8A8 HMX (`#34017`), Lossy `--moe-hot-bias` (`Tarkh v1.3.1`), `RO-GDN` on UMA (`PolyStrata`), `ggml-hrx`, & `AGPL`/`OOML`/`Unlicensed` Code** | Multiple | **NO-GO** | `#34017` corrupts `Q6_K` logits under W8A8 HMX; `--moe-hot-bias` mutates routing lossily; `PolyStrata` proved inline GDN snapshots beat `RO-GDN` on UMA; `ggml-hrx` is non-Snapdragon; `AGPL-3.0`/`OOML`/unlicensed code strictly excluded. |

---

## 6. Primary Source Index (Canonical URLs, Verified `2026-12-12`)

1. **`ggml-org/llama.cpp` (MIT):**
   - `https://github.com/ggml-org/llama.cpp/commit/65c49a2e29a4d87e03e2de4ad4a95141409a17e6` (`#34467` fused norm+GLU+mm)
   - `https://github.com/ggml-org/llama.cpp/commit/8b80239087ffda0531dd438f8646f34720636b24` (`#34453` glu/silu/f16 ssm-conv4)
   - `https://github.com/ggml-org/llama.cpp/commit/1f48d0c2dfbd2677bfd728649b71ef49e93afa80` (`#34443` DMA pipelines cleanup)
   - `https://github.com/ggml-org/llama.cpp/commit/39e0748777b8a47d1cf513f5f094fe7fc27f62df` (`#34257` remove scalar VTCM dequant loads)
   - `https://github.com/ggml-org/llama.cpp/commit/03ab4fa02a8cedfb6f2ff5b26245df9319179502` (`#34280` Hexagon `IQ4_XS`)
   - `https://github.com/ggml-org/llama.cpp/commit/62e9a6c5690a52758c4c0e0ae2512b3f5ddb6d1c` (`#33570` `hex-conv2d` `ow < 11` fix)
   - `https://github.com/ggml-org/llama.cpp/commit/d521ac526c4ab4e6669b1ef66a8903282e026e21` (`#33007` QSA K/V row lists + pick-order determinism)
   - `https://github.com/ggml-org/llama.cpp/commit/d820375bd384e53ccbe9b454620eb344b2c03556` (`#34164` PLE `conv_2d_dw_direct`)
   - `https://github.com/ggml-org/llama.cpp/issues/34017` (`Q6_K` W8A8 HMX `FWHT=1` corruption)
   - `https://github.com/ggml-org/llama.cpp/pull/33963` (`moe-cache` in-graph), `https://github.com/ggml-org/llama.cpp/pull/34319` (`DFlash2` multimodal crash fix), `https://github.com/ggml-org/llama.cpp/pull/34260` / `https://github.com/ggml-org/llama.cpp/pull/34505` / `https://github.com/ggml-org/llama.cpp/pull/34312` / `https://github.com/ggml-org/llama.cpp/pull/34483` (Adreno OpenCL fixes)
2. **Edge Engines & Mobile Repos:**
   - `https://github.com/ThinkOffApp/TensorFold/tree/android-vulkan` & `https://github.com/ThinkOffApp/TensorFold/commit/e0150fd557c4902a767e429ef53cc2d96cf357ea` (`Apache-2.0`)
   - `https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq` & `https://github.com/aktor-lab/Qwen4-TensorFold-FITQ` (`Apache-2.0`)
   - `https://github.com/simplexai-labs/PolyStrata` (`88dcc0ab18`, `b5b55ddad7`, `24cd977df5`, `1cd980983c`, `MIT`)
   - `https://github.com/catonooka/nefon` (`b83dd72617`, `06b6bcaad2`, `ad93bc334b`, `MIT`)
   - `https://github.com/int3ks/BigMoeOnEdge-Snap` (`acedf88096`, `Apache-2.0`)
   - `https://github.com/apirathaiya/aiistream-q4` (`Apache-2.0`, no Dec 9–12 delta)
   - `https://github.com/Anemll/anemll-forge` (`123019ce1f`, `MIT`)
   - `https://github.com/RubenTorney/tarkh` (`e39c4360a2`, **UNLICENSED — clean-room only**)
3. **Hugging Face Model Drops & Papers:**
   - `https://huggingface.co/omko-ai/Qwen4-35B-A3B-QNN` (**OOML — reference numbers only**)
   - `https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake` (`Apache-2.0`, `v1.0.2`)
   - `https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw` (`Apache-2.0`) & `https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`
   - `https://huggingface.co/wrldsuksgo2mars/Qwen4-35B-A3B-FITQ-K2-MC` (`Apache-2.0`)
   - `https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB` & `https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB` (`Apache-2.0`)
   - `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF` (`Apache-2.0`, `3260a77d6f`)
   - `https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF` (`Apache-2.0`, `v1.3.1`)
   - `https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2` (`Apache-2.0`)
   - `https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT4L` (`Apache-2.0`)
   - `https://arxiv.org/abs/2611.00408` (*TileWeave: Heterogeneous Tiling for Sparse Prefill on Mobile SoCs*, `SM8750`/`SM8850`)
