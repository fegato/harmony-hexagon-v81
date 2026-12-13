# Deep Case Study: `sybil-solutions/qwen4-35b-a3b-3090-usb` (`49.5 → 134.0 tok/s`, 500K Context) & Harmony `SM8850` Transfer Map

> **Date & Verification Standard:** Live-verified on **2026-12-08** directly against GitHub REST/Search APIs, raw repository files on `main` (commit `f80588ea11`), Hugging Face Hub (`0xSero/Qwen4-35B-A3B-EXL3-MCG3`), and companion `sybil-solutions/local-ai-registry#658`. **Clean-room discipline:** zero vendor/patch source code copied — insights, equations, flag semantics, profiling lessons, and verified measurements only. **0 ADB calls; no other files touched.**
>
> **Companion Harmony docs:** [QWEN4_ECOSYSTEM_PRS_2026.md](file:///docs/research/QWEN4_ECOSYSTEM_PRS_2026.md) · [ONLINE_RESEARCH_2026.md](file:///docs/ONLINE_RESEARCH_2026.md) · [NO_GO_GRAVEYARD.md](file:///docs/NO_GO_GRAVEYARD.md) · Live SM8850 Stage-4 baseline (`#142`/`#144`/`#147`).

---

## 1. Repository Metadata, Exact License Audit, PRs, Issues & Sibling Context

| Field | Verified Value (2026-12-08) |
|---|---|
| **Repository** | [`https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb) |
| **Author** | `0xSero` (internal tracking ticket `HOM-496`) |
| **Stats / Timestamps** | `8` stars · `1` fork · `0` watchers · `1,011 KB` · `361` tree entries · Default branch: `main` (only branch; `0` tags, `0` releases) · Created `2026-12-05T11:08:49Z` · Last pushed `2026-12-06T09:50:55Z` · Updated `2026-12-08T00:11:06Z` |
| **PRs (`state=all`)** | **`0` PRs** (0 open, 0 closed, 0 merged) — verified directly via `/pulls?state=all&per_page=100` |
| **Issues (`state=all`)** | **`0` Issues** (0 open, 0 closed) — verified directly via `/issues?state=all&per_page=100` |
| **Forks (`1`)** | `gmh5225/qwen4-35b-a3b-3090-usb` (`0` stars, pushed `2026-12-05T13:20:55Z` — snapshot mirror right after commit `370473eb6a`, **before** the `134 tok/s` commit `f80588ea11`) |
| **Upstream Weights** | [`0xSero/Qwen4-35B-A3B-EXL3-MCG3`](https://huggingface.co/0xSero/Qwen4-35B-A3B-EXL3-MCG3) @ `893b386483abe42e0e8533c3b0456567daf99c0a` (**Apache-2.0**, `60.2 GB` total; derived from **pre-Dec-7** `Qwen/Qwen4-35B-A3B@849378c8db`, *prior* to the Dec 7 `e45bb952` MTP refresh!) |
| **Upstream Engine Base** | [`Niko1221/Strata`](https://github.com/Niko1221/Strata) @ `fb58e0dbc8399662c0e47c76578c6e878b14f6cf` (`0.1.41` lineage) + `tgcu` CUDA-runtime shim over tinygrad's NV backend (from [`sybil-solutions/qwen38-flash-next-3090-usb-offload`](https://github.com/sybil-solutions/qwen38-flash-next-3090-usb-offload) @ `fa41f7c`, MIT) |

### 1.1 Exact `LICENSE` Verdict (**Why GitHub API Returned `NOASSERTION`**)
GitHub's automated `licensee` detector reports `spdx_id: NOASSERTION` **solely because `LICENSE` (`1,686 B`) appends a `---` third-party attribution section below the verbatim MIT License text.** Inspecting [`LICENSE`](https://raw.githubusercontent.com/sybil-solutions/qwen4-35b-a3b-3090-usb/main/LICENSE) directly confirms **every component is permissively licensed**:
- **Repository code (`bench/`, `build/`, `configs/`, `pack/`, `results/`, `exl3/` wrappers):** **MIT License**, `Copyright (c) 2026 0xSero`.
- **`patches/strata/*.patch`:** **MIT License**, `Copyright (c) 2026 Niko1221 and the Strata contributors` (with kernel notices from `ggml` / `llama.cpp`, **MIT License**, `Copyright (c) 2023-2026 The ggml authors`).
- **`exl3/vendor/exllamav3_ext/`:** **MIT License** (`turboderp-org/exllamav3`).
- **External model weights (`Qwen4-35B-A3B`):** **Apache-2.0** (not bundled in repo).
- *Note:* Per `#146`, this document remains **100% clean-room** (no code pasted from the repo).

### 1.2 Full Commit History (`main`, 4 Commits)

| Commit SHA | Timestamp (UTC) | Diffstat | Files | Summary |
|---|---|---|---:|---|
| [`454fcdc68d`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/commit/454fcdc68d) | `2026-12-05T11:08:47Z` | `+25,032 / -0` | `187` | Initial Qwen4-35B-A3B EXL3 3 bpw, 500K ctx, Chestnut USB dock (`Strata fb58e0d` + patches `0001`/`0002`, 4 correctness fixes + F16 rows GEMV + batched fast router; `49.5 → 62.5 tok/s`). |
| [`6e0c7366c1`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/commit/6e0c7366c1) | `2026-12-05T12:41:29Z` | `+2,391 / -36` | `61` | One fixed MTP draft per window + 8-token verify cap (`--spec 8 --mtp-max-t 2 --spec-min-p 0`): decode **`62.5 → 67.6 tok/s`** (`PLAN` rows #11–#16). |
| [`370473eb6a`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/commit/370473eb6a) | `2026-12-05T13:20:52Z` | `+1,057 / -1` | `27` | Prompt-path profile & `--mtp-window 4096` A/B (`8k: 1,231`, `32k: 1,749 tok/s`, logged, not promoted yet; `PLAN` rows #17–#20). |
| [`f80588ea11`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/commit/f80588ea11) | `2026-12-06T09:50:54Z` | `126+` doc + patch `0003` + `q8conv.py` + `exl3_strata_a4` | — | Chained verify windows (`STRATA_DCHAIN=2`), `32 µs` RM time slices, `Q4_0` draft head, batched BF16 draft K/V, unrolled F16 GEMV, EXL3 A4 (`67.6 → 110.9` lossless!), then **Q8_0 dense + HC + head** (`110.9 → 134.0 tok/s`, KL `0.0235` vs `0.0229`, 500K ctx; `PLAN` rows #21–#85). |

### 1.3 Sibling `sybil-solutions` PRs & Companion Repos Referencing This Work
- **[`sybil-solutions/local-ai-registry#658`](https://github.com/sybil-solutions/local-ai-registry/pull/658)** (`OPEN`, `2026-12-06T10:04:02Z`, `@0xSero`, `0` comments): Publishes `strata-qwen4-35b-a3b-exl3-3bpw-488k-rtx-3090-24gb-usb-q8` pinned to `f80588e` (leaving earlier 16-bit recipe `#648` at `70.5 tok/s` intact!). Independent `lab.py try --on endpoint` proof (thinking ON, first 30 s): **all 6/6 gates PASS** (`load`, `chat`, `reasoning`, `tools`, `context`, `speed`), **`137.5 tok/s` decode / `1,631 tok/s` prefill**.
- **Notable sibling `sybil-solutions` repos (`43` org Qwen4 issues/PRs total):**
  - `sybil-solutions/inference-optimisation-skill` (`MIT`, `3,290★`; `#38` covers RX 7900 XTX Qwen4 results) — covered in detail by `@web-research` (`SYBIL_INFERENCE_OPT_SKILL_2026.md`).
  - `sybil-solutions/moetier` (`MIT`, `8★`): Minimal data-first standard for MoE expert placement/scheduling across VRAM, RAM, and NVMe.
  - `sybil-solutions/sglang-moet` (`Apache-2.0`, `19★`): Sign-symmetric `W2` expert format (`vLLM-Moet` hits `310.8 tok/s` on RTX 5090 `local-ai-registry#674`, `268.8 tok/s` on RTX PRO 6000 `#673` w/ 4-bit trellis-KV 1M ctx!).
  - `sybil-solutions/dsv41-flash-offload` (`MIT`, `160★`) & `sybil-solutions/glm-flash-lite` (`MIT`, `354★`): Single 3090 + DDR4 + NVMe staged-DMA prefill & elastic GPU expert cache.
  - `sybil-solutions/qwen38-flash-next-3090-usb-offload` (`MIT`, `10★`): Predecessor USB rig ($2,250 total: $250 Chestnut + $900 Mac mini M4 + $1,100 RTX 3090; 450W peak).

---

## 2. Repository Architecture, Patch Map & Hardware Reality Check

### 2.1 Directory Map (`361` Total Entries)
- **`patches/strata/`** (3 patches onto `Strata fb58e0d`):
  - `0001-exl3-tgcu-q4lite-port.patch` (`402.6 KB`, `6,699` lines, `49` files, `47` env flags): macOS / `tgcu` / EXL3 port for `q4lite` (adds CPU/Metal/CUDA expert offload hooks, `STRATA_IO_PREFETCH_DEPTH`, `STRATA_LOOKAHEAD`, `STRATA_HS_PRE`/`DEFER`, `STRATA_POOL_SPIN_US`).
  - `0002-qwen4-35b-a3b-fixes-and-speed.patch` (`26.1 KB`, `463` lines, `9` files, `5` env flags): 4 Qwen4 correctness fixes + `STRATA_F16_ROWS` + `STRATA_ROUTER_FAST` / `STRATA_ROUTE_WINDOW`.
  - `0003-native-q8-dense-dchain-f16-unroll-draft-kv.patch` (`83.5 KB`, `1,387` lines, `11` files, `16` env flags): `STRATA_DCHAIN`, `STRATA_MTP_BATCH_BF16`, `STRATA_F16_UNR`, `STRATA_NATIVE_OVER16`, `STRATA_HC_Q8`, `STRATA_PLE_PRE`, `STRATA_SAMPLE_EARLY`, `STRATA_TGCU_PACK`.
- **`patches/shim/0001-shim-since-fa41f7c.patch`** (`45.1 KB`, `777` lines, `14` env flags): `tgcu.py` / `tgcudart.cpp` / `tgcu_api.py` (`TGCU_SEM_CACHE`, `TGCU_QUERY_LAZY`, `TGCU_BAR_WMAX`, `TGCU_GBATCH`, `TGCU_CALLPROF`, `TGCU_TS_C`/`TGCU_TS_G`).
- **`exl3/`**: Vendored `exllamav3_ext` (`MIT`), `exl3/cpu/exl3_cpu.c`, `exl3/metal/*`, `exl3/strata_m4/*`, plus `exl3_strata_a4.cu` (kernel A at 4 tiles/warp, B at 2).
- **`pack/`**: Artifact conversion scripts (`pack_exl3_artifact.py`, `pack_mtp_runtime_exact.py`, `prepare_dense_hf.py`, `embd_bf16_from_candidate.py`, `head_f16_from_artifact.py`, `q8conv.py`) + SHA-256 receipts (`expert-pack-control.json`: both text & MTP routed expert blobs = **`1,195,008 B`** each).
- **`configs/`**: `25` `.json.tmpl` configs spanning `v1` → `best-config` (`v26-hcq8`).
- **`bench/`**: `bench.py` (`13.4 KB`), `sweep.sh`, `ab.sh`, `abchain.sh`, `screen.sh`, `prof.py`, `final.sh`, `pfprof.sh`, `gates_extra.py`, `boot.sh`, `stop.sh`, `recover.sh`, `smoke.py`.
- **`docs/`**: `PLAN.md` (`48.9 KB`, **all 85 experiments!**), `THEORY.md` (`2.3 KB`), `reproduce.md` (`8.1 KB`).
- **`results/`**: `ledger.jsonl` (`86` rows, `25.2 KB`), `quality/q8sim{,hc}-mcg3-metrics.json`, `gates_extra-{best2,v26}.json`, `turns-q26.log`, `weights-sha256.txt`, and **`43` raw run folders** under `results/runs/` (`cells.jsonl`, `summary.jsonl`, `config.json`).

### 2.2 Critical Hardware & Bus Comparison: `RTX 3090 USB` vs `Harmony SM8850`

> **Crucial distinction:** Unlike Harmony's cold MoE expert streaming, on the 3090 USB rig **ALL 10,240 routed experts ARE resident in the 3090's 24 GB VRAM (`11.40 GiB`)!** Nothing streams over USB for experts during serving. What *does* cross the slow link (`386 MB/s` H2D, `350 MB/s` D2H, `~150 µs`/USB round-trip!) are **control/IPC handshake buffers, `token_embd` (host RAM), and the 41 GB BF16 Engram/PLE SSD rows (`16 KB`/window)** — making its **PLE SSD streaming + host↔device IPC latency optimization** directly analogous to Harmony's **UFS 4.1 + FastRPC ring**, while Harmony *additionally* faces cold MoE expert UFS streaming (`W4_max` / `A_iq` > `7.14 GiB` `dma40` pool)!

| Dimension | `qwen4-35b-a3b-3090-usb` (Chestnut USB4) | Harmony (`Redmagic 11 Pro`, `SM8850`, `#147`) |
|---|---|---|
| **Accelerator / Compute** | RTX 3090 `sm_86` (24 GB VRAM, `936 GB/s` spec, `~70 TFLOPS` FP16 peak / `35` practical) | Hexagon v81 CDSP (`75.36 GB/s` 32b / `62–71 GB/s` 40b uDMA, `27.41 TFLOPS` HMX, `8 MB` VTCM) + Oryon `6T` NEON (`72.98 GB/s`) |
| **Resident Device Memory** | `24 GB` VRAM (`18.6 GiB` used in F16; `~16.0 GiB` in Q8_0!) | **`7.14 GiB` simultaneous `dma40`** (`T1=3,494 + T2=3,648 MiB`, `#147`) out of 16 GB unified LPDDR5X |
| **Routed Experts (`10,240` blobs)** | **`11.40 GiB` (`EXL3 MCG 3.0 bpw`, `1,195,008 B`/blob) — 100% resident** | `~11–19.7 GB` (`IQ3_XXS` / `A_iq` / `W4_max`) — **~2,641–6,000 resident (`dma40`), rest UFS 4.1 (`3.55 GB/s`)!** |
| **Dense + Shared + HC (40L)** | `3.36 GiB` F16 → **`~1.8 GiB` Q8_0** (`dense-q4lite-q8hc.gguf` `3.6 GB` on disk w/ aux) | `W6_G64` / `Q8_G64` `HVX_TILE32` resident in Tier-1 DSP VA |
| **`lm_head` (`248,320 × 2,048`)** | `0.95 GiB` F16 → **`0.50 GiB` Q8_0** (`~0.63 ms` at ~90% of `936 GB/s`) | **`561 MiB` `HVX_Q8_G64` / `W6_G64`** (`42.3 ms/tok` = `13.3 GB/s` solo, `#147`) |
| **MTP Draft (`blk.40` + head)** | `~0.4–0.5 GiB` (**`106,299`-tok `Q4_0` draft head = `122 MiB`!**) | `blk.40` + shared `lm_head` (+ optional `W1_SIGN` `K=2048` draft shortlist, `#142`/`#144`!) |
| **KV Cache (10 QSA layers)** | `q4_0` (`5.1 KB/tok` → **`~2.4 GiB` for `500,480` tokens**) | Lazy 64-tok paged `K8V4` (`8.0 KB/tok` → **`7.81 GiB` for `1,048,576` tokens** w/ UFS spill) |
| **Token Embedding (`token_embd`)** | `1.0 GB` BF16 on host RAM (`mmap`) | `970 MiB` BF16 direct `O_DIRECT` row read (`4,096 B` exact page!) |
| **Engram / PLE (`160M × 128`)** | **`40.96 GB` BF16** (`ngram_embedding.safetensors`), **`--ple-io direct`** | **`40.96 GB` BF16** (`engram_bf16.q4e`), **`O_DIRECT` 8-thread QD16** (`SlackTier [0,1)+[1,..)` landed `#144`!) |
| **Slow Bus / Control IPC** | USB4→ASM2464 PCIe Gen3 x2: **`386 MB/s` H2D, `350 MB/s` D2H**, **`~150 µs`/round-trip**, `0.83 ms` bare launch+sync | FastRPC ring (`~25–100 µs` RT; **`10.0 s` hard CDSP watchdog `#104`!**) + UFS 4.1 **`3,551 MB/s` seq** |
| **Theoretical vs Achieved** | `~255 tok/s` BW ceiling (2-tok win) → **`134.0 tok/s` prose (`52.5%`!) / `145` greedy** | `75.36 GB/s` uDMA ceiling; `#147` fixing `TILE32` `.S` before final ABBA |

---

## 3. Verified Headline Results & Quality Audit (`2026-12-05` → `2026-12-06`)

### 3.1 Four Milestone Snapshots (`bench/sweep.sh`, Prose, Thinking OFF, Unique Cold Prompts, No Output Caps, Medians)

| Metric | `v1b` Baseline (1st correct) | `best1` (`454fcdc`) | `best2` (`6e0c736`) | `q16` 16-bit Best (`v19-u2a4`) | **`q26` Final (`v26-hcq8`, `f80588e`)** | Total Gain (`v1b → q26`) |
|---|---:|---:|---:|---:|---:|---:|
| **Decode C1, 0-ctx (tok/s)** | `49.46` | `62.46` | `67.58` | `110.9` *(+124% lossless!)* | **`133.99`** (`145.4` greedy!) | **`+170.9%` (`2.71×`)** |
| **Decode C1, 8K (tok/s)** | `49.25` | `66.13` | `69.13` | `113.4` | **`129.30`** | **`+162.5%` (`2.63×`)** |
| **Decode C1, 32K (tok/s)** | `47.17` | `61.47` | `66.59` | `106.8` | **`124.22`** | **`+163.3%` (`2.63×`)** |
| **Decode C2, 8K (per stream / agg)** | `49.30 / 32.48` | `61.61 / 38.08` | `67.39 / 40.05` | `107.1 / —` | **`126.52 / 65.34`** | **`+156.6%` / `+101.2%`** |
| **Decode C4, 8K (per stream / agg)** | `48.68 / 28.42` | `62.33 / 33.78` | `67.64 / 35.81` | — | **`128.68 / 53.83`** | **`+164.3%` / `+89.4%`** |
| **Decode C2, 32K (per stream / agg)** | `47.69 / 16.84` | `62.88 / 19.40` | `65.26 / 22.03` | — | **`125.38 / 29.89`** | **`+162.9%` / `+77.5%`** |
| **Prefill 8K C1 (tok/s)** | `1,057.2` | `1,187.9` | `1,191.4` | **`1,676.0`** | `1,623.0` *(`-3.2%` vs q16)* | **`+53.5%`** |
| **Prefill 32K C1 (tok/s)** | `1,159.4` | `1,283.0` | `1,282.0` | **`1,857.0`** | `1,800.6` *(`-3.0%` vs q16)* | **`+55.3%`** |
| **TTFT 0-ctx p50 (75 tok)** | `0.738 s` | `0.712 s` | `0.712 s` | — | **`0.710 s`** | `-3.8%` |
| **TTFT 499K Needle (`T=0`)** | `320 s` (`1,559 t/s`) | `317.7 s` (`1,571 t/s`) | `316.8 s` (`1,575 t/s`) | **`308 s` (`1,622 t/s`)** | `316.1 s` (`1,578 t/s`) | `-1.2%` *(all 5 needles exact!)* |
| **Registry Lab (`#658`, think ON)** | — | — | `70.5` (`#648`) | — | **`137.5 tok/s` / `1,631 pp`** | `6/6` gates PASS |

*(`q26` 500K needle ladder — exact tokens returned at all 5 depths: `7,820`→`40129` `1,218 t/s` `6.4 s`; `31,432`→`54707` `1,762 t/s` `17.8 s`; `127,942`→`26446` `1,813 t/s` `70.6 s`; `249,974`→`50062` `1,732 t/s` `144.3 s`; `498,943`→`12599` `1,578 t/s` `316.1 s`. Extra gates PASS: reasoning=`130`, tool call=`get_weather({"city":"Warsaw"})`→`KX-48213`, vision=`KIWI 4821` on Mac Metal, 4-turn greedy SHA-256 bit-identical twice: `7c8302406b:186 bdb7c52331:170 245c4555a0:148 9f3952c63e:94`.)*

### 3.2 Quality Impact of Rounding All Non-Expert Matrices to `Q8_0` (`25 × 2,048`, Stride 4 = `12,800` Positions, Full `248,320` Vocab!)
Exact regex quantized by `pack/q8conv.py` (`ggml` symmetric `Q8_0`, `d = amax/127`, half-away-from-zero, FP16 scale):
- **`q8sim-mcg3` (251 active / 271 GGUF matrices):** `attn_qkv`, `attn_gate`, `ssm_out`, `attn_{q,k,v,output}`, `ffn_{gate,up,down}_shexp`, `indexer.{q,k}_proj`, `output.weight`.
- **`q8simhc-mcg3` (`Q8HC=1`, 413 active / 433 GGUF matrices):** above **+ `hc_{attn,ffn}_{down,up}` + `output_hc_{down,up}`** (**keeping `hc_*_inject`, all RMSNorms, routers, `ssm_a/b/dt_bias/conv1d`, `ple_*`, and `token_embd` in 16/32-bit!**).

| Checkpoint | Mean Forward KLD (nats) | Teacher → Cand PPL | Top-1 Agree | Top-3 Agree | Top-5 Agree | Notes |
|---|---:|---:|---:|---:|---:|---|
| `EXL3-MCG3` (16-bit dense/HC/head) | `0.0229` *(95% CI `0.0188–0.0279`)* | `2.6026 → 2.616` | `95.26%` | `99.51%` | `99.85%` | Median KLD `0.0017`, p95 `0.0957`; shuffled sanity = `19.24` |
| `q8sim-mcg3` (`+Q8_0` dense + head) | **`0.02275`** (`-0.00015`) | `2.6026 → 2.6133` | `95.16%` | `99.52%` | `99.84%` | Inside noise! (`panel_sha256: bfcf760e...`) |
| `q8simhc-mcg3` (`+Q8_0` dense + HC + head) | **`0.02350`** (`+0.00060`) | `2.6026 → 2.6165` | `95.23%` | `99.52%` | `99.83%` | **Only `+0.0006` nats total — strictly inside 95% CI!** Saves `~2.6 GiB` VRAM & yields `+20.8%` decode! |

*(Honest caveat logged by the authors: the offline `exllamav3` simulation tests `Q8_0` **weight** rounding only, NOT the CUDA `native_mmvq` `q8_1` **activation** rounding!)*

### 3.3 Evolution of Per-Window GPU Stage Profile (Decode, `2`-Token Verify Window)

| Stage (ms / verify window) | `v1b` Baseline (`36.1 ms`, `1.70 t/w`) | `best2` (`22.0 ms`, `1.67 t/w`) | `v15-unr` (`13.6 ms`, `1.67 t/w`) | `v26-hcq8` Final (`11.2 ms`, `1.65 t/w`) |
|---|---:|---:|---:|---:|
| Serial USB / Host IPC + syncs | `~12.6 ms` | `~7.2 ms` *(9 pushes + 3 submits + 4 sem reads + 1.1 ms PLE)* | **Hidden (`DCHAIN=2` + `TS_C/G=32`!)** | **Hidden (`~0.0 ms` exposed)** |
| Dense projections (GDN+QSA) | Dominated (`f16_head_mmvf`, 1 row/blk re-read/tok!) | `~4.5 ms` | `~3.51 ms` *(qkv 1.28, z 0.67, out 0.71, q 0.61, o 0.24)* | **`~3.0 ms` (`Q8_0`)** |
| Hyper-Connections (`hc_*`, 80× chains) | Included above | `~3.5 ms` | **`~3.2 ms`** *(hc0 1.03, hc-read1+router 1.84)* | **`~2.6 ms` (`Q8_0`)** |
| EXL3 routed experts + shared expert | `~1.2 ms` expert | `~3.2 ms` (`shared+quant`) | `~3.2 ms` (`84 µs/L` @ 227 GB/s!) | **`~2.9 ms` (`A4` + `Q8_0` shared)** |
| Combine / residual / misc | Included above | — | — | `~1.2 ms` |
| `lm_head` (`248,320 × 2,048`) | Included above | `~1.2 ms` | `1.15 ms` (~880 GB/s) | **`0.63 ms` (`Q8_0`, ~90% BW!)** |
| MTP Draft (`blk.40` + head) | `7.3 ms` *(thresholded)* | `4.05 ms` | **`~0.5 ms`** (`Q4_0` 106K head!) | **`~0.5 ms`** |
| Layer-1 PLE SSD stall | `~1.1 ms` | `~1.0 ms` | **`~0.00–0.04 ms` (`#51` diag!)** | **`~0.0 ms` (hidden!)** |

---

## 4. Complete 85-Experiment Hill-Climb Catalog (`docs/PLAN.md` Pre-Fixes + Rows `#1–#85`)

### 4.1 Pre-Climb Correctness Fixes (`Qwen3.8-Flash-Next → Qwen4-35B-A3B`)
- **Rig boot:** PCIe link down (`LTSSM 0x00`) after abrupt kills → requires `pcie_cycle.py` + `usb_drain.py` (`bench/recover.sh`). Always stop via `SIGTERM`.
- **Fix 1 (PLE dimensions & hash constants):** `NG_N_EMBD 2560 → 2048` + exact checkpoint `ngram_aux.safetensors` prime moduli/offsets + `native_ple_postops N`. Fixed garbage output & `1/38` → `~75%` draft accept (`45.4 → 57–64 tok/s`).
- **Fix 2 (Batched prompt FP16 fallback):** Prompts `≥ 1K` threw `"no native GGUF blocks"` → route exact FP16 tensors to `Gemm::f16`.
- **Fix 3 (Router `TOPK` GPU fault):** Prefill `moe_combine4_kernel` hardcoded `10` routed experts (Flash-Next!) instead of **`8`** (Qwen4!) → GPU fault pinned via `TGCU_SYNC_EACH=1`.
- **Fix 4 (Rotated `q4` KV head count — subtle long-context bug!):** Prompts `1K–3.5K` passed, **`6K/8K` missed needle & `4K` ran away for 32K tokens** because batched prompt path rotated `T × 24` query rows (Flash-Next!) instead of **`T × 16`** (Qwen4!), scrambling the **indexer query rows stored right behind them**!
- **Build trap (`#23–#25`):** `host.q4.ninja` lacked C++ header dependencies — editing `verify.hpp`/`mtp.hpp` left `generate.cpp` with stale struct offsets, **silently collapsing acceptance to `1.01 tok/win` while still emitting valid greedy text!**

### 4.2 Every Kept Win (`KEEP` / `ACCEPT` / `PROMOTED`)

| Row(s) | Change (Key Flag / Mechanism) | Before → After (Measured) | Delta | Exactness |
|---:|---|---|---:|---|
| **`#1`** | F16 GEMV rows kernel: 4 output rows/blk, paired loads, **weights read ONCE for all window tokens** (`STRATA_F16_ROWS=1`) | `51.2 → 61.5–62.1 tok/s` (`8k: 49.0 → 60.6`) | **`+21%` dec** | Bitwise |
| **`#3, #6`** | `--spec 4 → 6` (implicitly raised verify window cap `6 → 8`!) | `pp8k 1,028 → 1,121`; `pp32k 1,165 → 1,288` | **`+9%` pp** | Exact |
| **`#5`** | Fast CUDA MoE top-k router + **1 launch pair per window** instead of per token (`STRATA_ROUTER_FAST`, `STRATA_ROUTE_WINDOW`) | `61.4 → 63.5–65.5 tok/s` | **`+5%` dec** | Bitwise |
| **`#16`** | **1 fixed unthresholded MTP draft** + cap 8 (`--spec 8 --mtp-max-t 2 --spec-min-p 0`) — eliminates per-draft threshold USB round-trip | `0/8k/32k: 63.6/62.3/62.1 → 68.6/67.6/65.9` (`best2`) | **`+6–8%` dec** | Exact |
| **`#23`** | Shim `TGCU_SEM_CACHE=1` (cache completed GPU semaphore value) + `TGCU_QUERY_LAZY=1` (skip immediate post-submit poll) | Greedy `76.2 → 79.5 tok/s` (`22.0 → 21.1 ms/w`) | **`+4.3%` dec** | Bitwise |
| **`#25–#26`** | `STRATA_TGCU_PACK=1` + `TGCU_BAR_WMAX=4096`: pack 9 verify inputs + argmax into **1 mapped block** (`1.3–1.9 KB` = 1 BAR write) | Greedy `76.2 → 84.8` (`+ #23 → 86.2 tok/s`, `19.4 ms/w`) | **`+13.1%` dec** | Bitwise |
| **`#27`** | `STRATA_TGCU_PACK=2`: manual drafter block — 1 push before launch, **192 B** `out+prob` BAR read after sync (skip `~1 ms` CE auto-pull!) | Greedy `86.2 → 89.7 tok/s` (`18.7 ms/w`) | **`+4.1%` dec** | Bitwise |
| **`#29`** | `STRATA_PLE_PRE=1`: pre-arm n-gram rows + flag as **one** copy-engine job gated on sentinel before verify launch | Greedy `89.7 → 91.35 tok/s` (`18.34 ms/w`) | **`+1.8%` dec** | Bitwise |
| **`#30, #32`** | `STRATA_SAMPLE_EARLY=1`: enqueue GPU sampler **before** window sync (`-1` round-trip); stack `v7-all` A/B qualified | Sampled `19.5 → 18.4 ms/w`; A/B **`+22–27%` vs `best2`** | **`+6%` samp** | SHA exact |
| **`#34–#35`** | `STRATA_DCHAIN=1` + `STRATA_MTP_CATCHUP_ALL=1`: on-device accept kernel writes commit + draft inputs; fixed-`T` draft catch-up queued **before** sync (`1` sync instead of `3`!) | Greedy `91.2 → 99.0 tok/s` (`16.92 ms/w`); samp `18.37 → 16.94` | **`+8.5%` dec** | SHA exact |
| **`#36–#39, #41–#42`** | **`STRATA_DCHAIN=2`** (stage & launch *next* verify window behind draft; poll single `112 B` BAR block — *completion word MUST be at lowest address!*) + **`TGCU_TS_C=32 µs`** (fix `1,024 µs` RM copy-engine slice!) | Greedy `99.2 → 110.1 tok/s` (`15.17 ms/w`); `q10` sweep `67.6 → 101.2` | **`+11%` dec** (`+49.7%` vs `best2`!) | SHA exact |
| **`#48–#49`** | **`TGCU_TS_G=32 µs`** (compute-group RM time slice `1,024 → 32 µs`; stops compute delaying behind CE jobs) | Greedy `110.3 → 112.8 tok/s` (`14.81 ms/w`) | **`+2.2%` dec** | SHA exact |
| **`#52–#55`** | **`--mtp-q4 head`**: `Q4_0` copy of `106,299`-tok draft head (`415 → 122 MiB`!); **zero acceptance loss** on prose (`1.67`) & code (`1.91`) | Greedy `112.5 → 115.05`; code `125.4 → 127.9`; `q12` `105.6` | **`+2.3–6%` dec** | Exact output |
| **`#56`** | **`--mtp-window 4096`** (default `32,768` made MTP re-read 32K prompt tokens in tiny batches!) | `pp8k 1,125 → 1,242` (sweep `1,381`); `pp32k 1,293 → 1,762` | **`+10% / +36%` pp** | Exact |
| **`#57–#58`** | **`STRATA_MTP_BATCH_BF16=1`**: let batched `Prefill::draft_kv` accept BF16 draft matrices (previously silently declined!) | `pp8k 1,245 → 1,451` (sweep `1,676`); `pp32k 1,761 → 1,866` | **`+16.6% / +6.0%` pp** | Exact |
| **`#62, #64, #67`** | **`STRATA_F16_UNR=1`**: compile-time constant `K`, **all vector loads issued before first FMA**, 2 rows/blk (`690 → 787 GB/s`!) | Greedy `114.5 → 121.3` (`13.74 ms/w`); code `134.6`; `q15` `110.5` | **`+6.5%` dec** | Bitwise |
| **`#68–#71, #73`** | **`STRATA_F16_UNR=2`** (1 row/blk + `L2::256B` prefetch, 2 rpb on `512×2048`) + **`EXL3 A4`** (kernel A = 4 tiles/warp, B = 2) | Greedy `13.74 → 13.53 ms/w` (code `14.15 → 13.88`); `q16` **`110.9`** | **`+1.6–1.9%` dec** | Bitwise |
| **`#76–#81`** | **`Q8_0` dense + shared expert + `lm_head`** (`STRATA_NATIVE_OVER16=1`, replaces canonical 16-bit copy; 251 active matrices) | Greedy `123.3 → 138.4` (`11.81 ms/w`); A/B `112.7 → 128.3` | **`+13.5–16.3%` dec** | **Lossy** (`KL 0.0228`) |
| **`#82–#83, #85`** | **`Q8_0` hyper-connection `down`/`up` + `output_hc`** (`Q8HC=1`, `STRATA_HC_Q8=1`, +162 matrices; `inject` stays F16) | Greedy `138.0 → 145.4` (`11.33 ms/w`); `q26` **`134.0`** | **`+2.8–5.5%` dec** | **Lossy** (`KL 0.0235`) |

### 4.3 Every Rejected Candidate & Why It Failed (Saves Us Weeks of Wasted Work!)

| Row(s) | Rejected Candidate | Measured Result vs Control | Root Cause / Lesson |
|---:|---|---|---|
| `#2` | `--spec-min-p 0.5 → 0.3` | `58.7` vs `62.2` (`-6%`) | Each extra thresholded draft triggers a serial host round-trip |
| `#4` | `--prefill 2048 → 3072` (F16 build) | Decode `25.7` vs `60.9`, pp `469` | Larger prompt scratch buffers evicted routed experts from VRAM! |
| `#7` | `--spec-min-p 0.65` | `63.8` vs `63.5` | Noise |
| `#8` | `--spec-min-p 0` (all drafts at default `--spec 4/6`) | `32k: 56.9` vs `60.5` (`-6%`) | Too many unthresholded drafts bloat verify cost |
| `#9, #10` | `--spec 8` alone; `--spec 8 --mtp-max-t 4` (thresholded) | `63.9 / 64.3` vs `63.1–64.6` | Zero gain once verify cap was already 8 |
| `#12, #13` | `--spec 6 --mtp-max-t 3/4` (cap 6!) | Prefill **`-8%`** (`1,028` vs `1,123`) | Lowered window cap `8 → 6` increased per-chunk MTP launch count (`256 → 342`)! |
| `#14, #15` | 2 or 3 fixed drafts (`--mtp-max-t 3/4`, cap 8) | `t4: -4%`; `t3` beaten by `t2` (`#16`) | Diminishing acceptance vs extra verify row latency |
| `#18–#20` | `--mtp-window 1024/4096/8192` (Dec 5) | `w4k` +36% pp 32k; `w1k` +42% | Interrupted chain on Dec 5; **`w4k` later promoted in `#56`!** `w1k` skipped (risks long-ctx draft accept) |
| `#22` | `TGCU_BAR_MAX 1024 → 65536` | **`50.9` vs `76.2` (`-33%`!)** | Large BAR **reads** are catastrophically slow — split read vs write limits! |
| `#24` | `TGCU_BAR_WMAX = 32768` | `+3.2 ms/window` | `16 KB` streaming BAR write slower than copy engine (`0.15 ms + 0.15 ms/KB`) |
| `#31, #60` | Retesting `--mtp-max-t 3/4` on `v7` and `DCHAIN=2` | `t3: 95.6` vs `114.3` (**`-16%`!**) | Even with IPC hidden, row 3 costs `+3.3 ms` verify + `+3 ms` chained draft (`1.99` vs `1.67 t/w`) |
| `#33, #35` | `TGCU_GBATCH=1` (defer non-spinning pushbuffer) | `16.92` vs `16.93 ms/w` | Zero gain once `DCHAIN` already collapses submissions |
| `#39` | `TGCU_TS_C = 32 µs` on `DCHAIN=1` (non-pipelined) | `95.5` vs `99.0` (`-3.5%`) | Fine time-slice **only** helps overlapped `DCHAIN=2`; hurts serial `DCHAIN=1`! |
| `#39` | `TGCU_TS_C ∈ {8, 16, 24, 48, 64, 100}` | `107.3–108.9` vs `110.1` (`32 µs`) | U-shaped optimum at `32 µs` |
| `#40` | `STRATA_DCHAIN_EARLYGO=1` | `15.14` vs `15.14 ms/w` | With `TS_C=32`, CE job was no longer waiting on early-go |
| `#44` | `EXL3_COOP_REG3` (register-form 3 bpw dequant) | `86.1` vs `84.2 µs/L` (`-2%`) | Shared-mem staged path faster on Ampere (`sm_86`) |
| `#45–#46` | `EXL3` `WNT=1`, `WNT=4` on B, prefetch ring `PF 4→8` | B `100 regs` → `1 blk/SM`; `PF=8: 94 vs 83.7 µs` | Asymmetric optimal tiling: A wants 4 tiles/warp, B wants 2 (`PF=4`) |
| `#47` | `STRATA_GR_FAST=1` / `STRATA_HC_DOWN4=1` | `15.14–15.20` vs `15.14 ms/w` | Fixed OOB 33rd-chunk tail bug (`UP_TAIL` only when `LR > 256`), but no speedup |
| `#52` | `STRATA_MTP_FULL_HEAD=1` (248K) / `draft_vocab_en` (40.5K) | Full: `109.8` vs `115.05`; EN: `115.0` | Full head `-4.5%`; EN matches 106K speed while hurting non-English! |
| `#53` | `--mtp-q4 all` (quantize draft layer projs to Q4_0) | `14.48` vs `14.47 ms/w` | Zero gain over `--mtp-q4 head` alone (draft trunk is only `107 MB`) |
| `#59` | `STRATA_DF_PLE=1` (single-pass PLE post-ops) | `14.57` vs `14.58 ms/w` | Noise (only 1 layer out of 40!) |
| `#61` | **Device-side prompt expert grouping** *(withdrawn!)* | Profiled `467` vs real `1,451 t/s` | **Profiler observer effect!** `"host grouping 66–75%"` was event-sync overhead! |
| `#63` | `STRATA_DF_BRANCH=1` (GDN `z`/`a`/`b` on side streams) | `14.55` vs `14.55 ms/w` | Dense projections already saturate GPU |
| `#65` | `STRATA_GR_SPLIT=1` (HC down split-K) | `13.74` vs `13.75 ms/w` | Noise |
| `#66` | `STRATA_GR_V3=1` (2-kernel HC read, new sum order) | `13.51 ms` (`-1.7%`), `120.9` vs `121.3 t/s` | **Changed greedy SHA** (`1.67 → 1.63 t/w`!) — rejected as non-lossless |
| `#72` | `STRATA_HC_UP_PRE=1` (hoist 8 row loads + 40 epilogue regs) | `13.72` vs `13.59 ms/w` (`+1%` slower!) | Register pressure reduced occupancy |
| `#74` | `STRATA_MMVF_ROWS=1` (BF16 rows GEMV for drafter/PLE) | `13.71` vs `13.54 ms/w` (`+1.2%` slower!) | Drafter is already only `~0.5 ms` (`~240 MB` read) |
| `#75` | `STRATA_FUSE_HEAD_GR=1` (fuse final HC read + `lm_head`) | `13.53` vs `13.54 ms/w` | Noise (3rd straight miss → declared 16-bit plateau!) |
| `#77` | `q8d` with `--canonical-dense` still set | `13.54` vs `13.54 ms/w` | **Silent no-op trap!** Loader ignored GGUF because canonical 16-bit copy stayed active |
| `#79` | `STRATA_Q8_PACKED=1` | `12.17` vs `11.81 ms/w` (`-3.1%`!) | Standard native `Q8_0` MMVQ beat packed layout |
| `#82` | `HC_Q8_INJECT` | `11.33` vs `11.33 ms/w` | No-op (`inject` is only 4 rows, kept F16) |
| **`#84`** | **`--prefill 3072` & `4096` EVEN WITH `2.6 GiB` FREE!** | **`pp8k 1,064 / 1,202` vs `1,417` (`-26% / -17%`!)** | Every expert stayed resident, yet larger prefill chunk slowed EXL3 GEMMs/attn! |

---

## 5. Methodological Highlights (Complementing `inference-optimisation-skill`)

1. **Dual-Resolution A/B Protocol:**
   - **Fast bitwise screen (`screen.sh` + `prof.py`):** 3 greedy essay prompts (`836` tok) + 1 code prompt (`7,004` tok), bracketed `C-X-X-C`. Repeats to **`±0.01 ms/window`** — resolves `1.5–2%` kernel wins that `ab.sh`'s `±3%` prose noise cannot see! Requires **identical greedy SHA-256** (`b5d10f93bcfe` essay, `21faebd81cca` code).
   - **Noisy config/lossy A/B (`ab.sh` + `abchain.sh`):** Fixed seeded unique prompts (`0-ctx ×6 + 1 warmup`, `8K ×3`, `32K ×1`, appended to `ledger.jsonl`), run as **`C-X-C-X-C`** interleaved chains; requires candidate median up AND every candidate beating controls (with a **`≤ 3%` prefill regression guardrail**).
   - **Full qualification gate (`final.sh` + `gates_extra.py` + `turns.py`):** 5-point cold needle ladder up to **99.7% of context (`498,943 / 500,480`)**, 6-cell concurrency sweep, reasoning-split test, tool-calling round-trip, vision readback, and **2× repeated 4-turn greedy SHA-256 determinism check**.
2. **Label Lossy Steps Explicitly:** Every lossless step stayed separated (`q16 = 110.9 tok/s`), then `Q8_0` dense/HC/head was tagged *labelled lossy* with a sealed 25×2048 full-vocab KLD check + honest disclosure of what the sim missed (`q8_1` activation rounding).
3. **Diagnostic-Only Dummy Flags (`#51` `NOPLEWAIT`):** Bypassing the PLE semaphore wait (temporarily ignoring wrong text) proved in 60 seconds that **only `0.00–0.04 ms` of PLE stall remained**, immediately avoiding wasted work on `STRATA_DCHAIN_EARLYGO`!
4. **Re-Verify Profiler Overhead (`#61`):** Always compare profiled `tok/s` against unprofiled wall-clock `tok/s` before trusting a stage breakdown!
5. **Re-Test Coupled Knobs After Moving the Bottleneck:** Draft count (`--mtp-max-t`) was re-tested **three times** (`#14–#16` → `#31` → `#60`) and `--prefill 3072` **twice** (`#4` → `#84`) after freeing IPC latency and VRAM!

---

## 6. Direct Optimization Mapping onto Harmony (`SM8850` Hexagon v81 + `7.14 GiB` `dma40` + `3.55 GB/s` UFS 4.1)

Anchored against Harmony's **live Stage-4 silicon profile (`#142`/`#144`/`#147`):** `7,142 MiB` simultaneous `dma40` (`T1=3,494 + T2=3,648 MiB`), `W4_max` `prefill=4 decode=16` `dsp_prof` = `total 11.93 s`: **`moe_miss=3,902 ms` (32.7%) · `gdn=2,483 ms` (20.8%) · `hc=1,918 ms` (16.1%!) · `lm_head=676 ms` (5.7%) · `qsa=524 ms` (4.4%) · `shared=326 ms` (2.7%) · `moe_hit=196 ms` · `dma_wait=187 ms`**.

| # | Sybil `3090-usb` Technique (`PLAN` Row) | 3090 Measured Effect | Harmony Target File(s) | Harmony Tag | Concrete SM8850 Rationale & Action |
|---:|---|---|---|---|---|
| **1** | **Fused multi-token shared-weight GEMV** (`#1`, `#62`, `#68`: read weight once across all `K` tokens, compile-time `K`, hoist loads before FMA, L2 prefetch) | **`+21%` + `+6.5%` + `+1.7%` dec** (bitwise) | [dsp/q4_matmul.c](file:///dsp/q4_matmul.c), [dsp/asm/hvx_dequant_iq.S](file:///dsp/asm/hvx_dequant_iq.S) | **`ADOPT NOW`** | Directly parallel to `#142` `.S` `TILE32` + `l2fetch` (once `#147` `0x73000001` `q4_hvx_scale_dot_g64_32_v81` is fixed!). Ensure **`K=2..8` verify** reads each dense/expert row **once** for all `K` tokens, not `K×`! |
| **2** | **Attack `hc_*` Hyper-Connections (`80×` chains = `16.1%` of `#147` decode!)** (`#82–#83`, `#47`, `#66`) | **`2.6–3.2 ms/w` (`23.5%`!); `Q8_0` gave `+4.5%` (`+0.0006` KL)** | [dsp/q4_engine.c](file:///dsp/q4_engine.c), [dsp/q4_matmul.c](file:///dsp/q4_matmul.c) | **`ADOPT NOW`** | On `#147`, **`hc=1,918 ms` is `2.8×` slower than the entire `561 MiB` `lm_head` (`676 ms`)!!** Audit why `hc` takes `~96 ms/tok`: verify `hc_{attn,ffn}_{down_inject,up}` hit fused HVX `TILE32` `Q8_G64` (keep `inject` FP16/F32!) and fuse `norm→down` / `sigmoid→×2→add` **preserving summation order** (`#66`!). |
| **3** | **Cap `--mtp-window 4096` + batched MTP draft KV prefill** (`#17–#20, #56–#58`) | **`+49%` `pp8k`, `+44%` `pp32k`** (lossless!) | [src/spec_decode.c](file:///src/spec_decode.c), [dsp/spec_draft.c](file:///dsp/spec_draft.c) | **`ADOPT NOW`** | Huge hidden TTFT trap on `8K–1M` prompts: never run `MTP_CATCHUP` one token at a time over `>4,096` prompt tokens; cap MTP KV catch-up window to tail `4096` tokens (configurable) and feed in `K=32` chunks! |
| **4** | **On-DSP chained `VERIFY + COMMIT + MTP_DRAFT + SAMPLE` (`DCHAIN=1/2` + `MTP_CATCHUP_ALL` + `SAMPLE_EARLY`)** (`#30, #34–#37`) | **`+8.5%` + `+11%` dec** (`-2` sync round-trips/win) | [dsp/q4_dsp_main.c](file:///dsp/q4_dsp_main.c), [src/fastrpc_bridge.c](file:///src/fastrpc_bridge.c) | **`TEST IN CCC`** | Collapse host-side accept/commit/draft IPC bounces into 1 DSP ring op (bounded **`< 4.0 s`** per `NG-FASTRPC-10S-WDOG`, `#104`!). **Heed `#36` bug:** use release/acquire (`release():at` + `dmb ish`) with completion flag placed/read safely so stale draft words can never be torn! |
| **5** | **1 fixed unthresholded MTP draft (`K=2`) vs `K=3/4` vs `DFlash2` (`K=8`)** (`#11–#16, #31, #60`) | **`+6–8%` dec; `K=3` was `-16%`!** | [src/spec_decode.c](file:///src/spec_decode.c) | **`TEST IN CCC`** | Even *stronger* on Harmony because `moe_miss = 3,902 ms` grows sharply with `K`! Test `--spec mtp` `n_max=1` (`K=2`) vs `n_max=2` (`K=3`, using Dec 7 MTP weights which have higher `T1/T2` accept than `0xSero`'s pre-Dec-7 weights!) vs `HeteroSpec` `--spec auto`. Skip threshold round-trips! |
| **6** | **`Q4_0` trimmed `~106K` MTP draft head (`122 MiB` vs `561 MiB`)** (`#52–#55`) | **`+2.3–6%` dec**, **0 accept loss** (prose & code!) | [dsp/spec_draft.c](file:///dsp/spec_draft.c), [tools/pack_qwen4.c](file:///tools/pack_qwen4.c) | **`TEST IN CCC`** | Compare Harmony's existing draft-only `W1_SIGN` `K=2048` shortlist (`#142`/`#144`!) vs a `106K`-token `W4_G64` draft head (~`115 MiB` if RAM permits; **do NOT quantize `blk.40` dense projs to Q4** — `#53` proved zero gain, and avoid English-only `40K` vocab!). |
| **7** | **Packed single-block IPC descriptors & separate small-read / write paths** (`#22, #24–#27`) | **`+17.7%` dec** (`9→1` pushes) | [include/q4_ipc.h](file:///include/q4_ipc.h), [src/fastrpc_bridge.c](file:///src/fastrpc_bridge.c) | **`ALREADY DONE`** | Harmony already uses a single shared DMA-BUF `q4_ipc_ring` + compact completion struct (note `#144` ABI freeze — zero churn needed unless `DCHAIN` is added). |
| **8** | **Direct-I/O `40.96 GB` BF16 PLE/Engram + pre-armed async overlap before `blk.1`** (`#29, #51`) | **`+1.8%` dec**; **`0.00–0.04 ms` exposed stall!** | [src/engram_ufs.c](file:///src/engram_ufs.c), [src/fastrpc_bridge.c](file:///src/fastrpc_bridge.c) | **`ALREADY DONE`** | `#144` already landed `O_DIRECT` + `SlackTier` `[0,1)` + `[1, lslice)` overlap! **Add a `--diag-noplewait` (`#51`-style) timing probe** to prove zero UFS PLE stall remains on live SM8850 (plus test 64–256 MiB hot-row RAM cache from `QWEN4_ECOSYSTEM_PRS_2026.md`!). |
| **9** | **`Q8_0` dense + shared expert + `lm_head` + `hc_*`** (`#76–#83`, KL `0.0229→0.0235`) | **`+20.8%` dec**, `-2.6 GiB` VRAM | [hw_quant/colab_quantize_qwen4_hvx.py](file:///hw_quant/colab_quantize_qwen4_hvx.py) | **`ALREADY DONE`** | Harmony already stores dense/HC/shared/`lm_head` in `HVX_Q8_G64`/`W6_G64` (`#80`/`#83` validates `Q8_0` on all 413 non-expert tensors adds only **`+0.0006` nats KLD** on full 248K vocab — keep `hc_*_inject`, routers, norms, `ssm_a/b`, `ple_*` F16/F32!). |
| **10** | **Fine polling / QoS time-slice tuning (`32 µs` vs `1,024 µs`)** (`#38–#39, #48–#49`) | **`+11%` + `+2.2%` dec** *(pipelined only!)* | [src/fastrpc_bridge.c](file:///src/fastrpc_bridge.c) (`--fastrpc-qos-us`) | **`TEST IN CCC`** | `#144` defaults to `--fastrpc-qos poll --fastrpc-qos-us 1000`. Sweep `32 / 100 / 250 / 1000 µs` under CCC on SM8850 (watch for bimodal latency spikes like `#37`'s `1.048 ms`!). |
| **11** | **Batched window routing (`1` launch per `K`-token window) + fast top-k** (`#5`) | **`+5%` dec** (bitwise) | [dsp/moe_fused.c](file:///dsp/moe_fused.c) | **`ALREADY DONE`** | `moe_fused.c` already routes and groups tokens across `batch_k` with canonical ascending `expert_id` reduction (`#142`). Also inspect `#147` note: why `K=32` logged `scalar_fallbacks=10,240` (`40 × 256` non-`TILE32` router/prep)! |
| **12** | **Bitwise greedy `ms/window` screen (`±0.01 ms`) + 2× 4-turn determinism + 5-pt needle ladder** | Resolves `1.5%` kernel wins cleanly | `tests/` harness (`@verifier`) | **`ADOPT NOW`** | Pair fixed greedy `ms/tok` + `logits_sha256` bracket (`C-X-X-C`) for exact `.S` kernel edits with full `C-X-C` CCC panel + long-ctx needle + 2× multi-turn SHA check. **Always verify unprofiled vs `-v` `dsp_prof` wall-clock (`#61`!).** |
| **13** | **Prefill chunk size sweep (`--prefill-chunk`)** (`#4, #84`) | **`3072/4096` were `-17% / -26%` slower!** | [src/fastrpc_bridge.c](file:///src/fastrpc_bridge.c) | **`TEST IN CCC`** | Don't assume bigger `--prefill-chunk` is faster — sweep `16 / 32 / 64 / 128` (respecting `NG-FASTRPC-10S-WDOG` & Tier-1 staging reserve!). Note Harmony also wins from **layer-major/wave prefill** when cold experts spill to UFS. |
| **14** | **Build-system strict C header deps (`-MMD -MP`)** (`#23–#25` trap!) | Prevented silent `1.01 t/w` bug | [dsp/build_dsp.sh](file:///dsp/build_dsp.sh), [src/build_host.sh](file:///src/build_host.sh) | **`ADOPT NOW`** | Always log `avg_accepted_tokens_per_window` and rebuild all `.o` touching `q4_ipc.h`/`q4_format.h`/`q4_dsp_internal.h` cleanly! |
| **15** | **`q4_0` rotated KV cache (500K in `2.4 GiB`)** | `5/5` needles exact to `498,943` tok | [dsp/qsa_attn.c](file:///dsp/qsa_attn.c), [src/kv_spill.c](file:///src/kv_spill.c) | **`ALREADY DONE`** | Harmony's `K8V4` (`8.0 KB/tok`, `kv_v_center`, RoPE `[0..63]` isolated!) is strictly higher-accuracy than `q4_0` K; check `B4`/Fix-4 (never rotate `T×24` or overrun `indexer_q`!). *(Optional future test: `K4V4` rotated drops 1M KV `7.81 → 4.88 GiB`!)* |
| **16** | **EXL3 `MCG` 3 bpw trellis GPU kernels (`A4`, `exl3_moe_coop`)** | `227 GB/s` (compute-bound on 3090!) | `dsp/` / `hw_quant/` | **`SKIP-WITH-REASON`** | Trellis decode is **ALU/compute-bound even on an RTX 3090** (`227` vs `936 GB/s` = 24% BW!) and needs heavy table/bitstream ops; Harmony's LUT-free planar `HVX_TILE32` (`W2/W3/W4_G64`) avoids that exact ALU cliff on Hexagon v81. *(Watch **EXL3-MCG3 quality** `0.0229` KLD @ 3.0 bpw as a benchmark target for Harmony Quant v2!)* |
| **17** | **Fusing final HC + `lm_head` (`#75`), single-pass PLE post-op (`#59`), GDN side-streams (`#63`), `STRATA_Q8_PACKED` (`#79`), `tgcu` USB/BAR shim hacks** | `0%` or `-1..3%` regression | `dsp/` | **`SKIP-WITH-REASON`** | Empirically proven dead ends: PLE is only 1/40 layers; final HC+head is 1/40; GDN already fills compute; extra register hoisting (`#72`) hurts occupancy. Focus on Harmony's real `#147` top 3: **`moe_miss` (`3.90 s`), `gdn` (`2.48 s`), `hc` (`1.92 s`)**! |

### 6.1 Immediate Concrete Takeaway for Harmony's Live `#147` Profile
Cross-referencing `qwen4-35b-a3b-3090-usb`'s stage profile against Harmony's `#147` live profile (`W4_max`, `total = 11.93 s`):
1. **Fix `#147` `0x73000001` in `q4_hvx_scale_dot_g64_32_v81` first**, then re-collect `dsp_prof` **and check unprofiled wall-clock** (`#61` rule!).
2. **`hc = 1,918 ms` (16.1%) + `gdn = 2,483 ms` (20.8%) = `4,401 ms` (`36.9%` of total decode!!)** — nearly as big as `moe_miss` (`3,902 ms`, `32.7%`) and **6.5× bigger than `lm_head` (`676 ms`)**. Just as `0xSero` jumped `49.5 → 134.0 tok/s` by ruthlessly shrinking **dense + HC + IPC** *instead* of micro-tweaking single-layer ops, vectorizing/fusing **`gdn` + `hc` + `--mtp-window 4096` + `K=2` unthresholded MTP + on-DSP `DCHAIN`** unlocks massive gains on SM8850!

---

## 7. Primary Source Index

- **Target Repo (`MIT`):** [`sybil-solutions/qwen4-35b-a3b-3090-usb`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb) · [`LICENSE`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/blob/main/LICENSE) · [`README.md`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/blob/main/README.md) · [`docs/PLAN.md`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/blob/main/docs/PLAN.md) · [`docs/THEORY.md`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/blob/main/docs/THEORY.md) · [`docs/reproduce.md`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/blob/main/docs/reproduce.md) · [`configs/best-config.json.tmpl`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/blob/main/configs/best-config.json.tmpl) · [`results/ledger.jsonl`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/blob/main/results/ledger.jsonl) · [`results/quality/q8simhc-mcg3-metrics.json`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/blob/main/results/quality/q8simhc-mcg3-metrics.json)
- **Commits:** [`454fcdc68d`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/commit/454fcdc68d) · [`6e0c7366c1`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/commit/6e0c7366c1) · [`370473eb6a`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/commit/370473eb6a) · [`f80588ea11`](https://github.com/sybil-solutions/qwen4-35b-a3b-3090-usb/commit/f80588ea11)
- **Fork & Sibling PRs:** [`gmh5225/qwen4-35b-a3b-3090-usb`](https://github.com/gmh5225/qwen4-35b-a3b-3090-usb) · [`sybil-solutions/local-ai-registry#658`](https://github.com/sybil-solutions/local-ai-registry/pull/658) · [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) · [`sybil-solutions/qwen38-flash-next-3090-usb-offload`](https://github.com/sybil-solutions/qwen38-flash-next-3090-usb-offload) · [`sybil-solutions/moetier`](https://github.com/sybil-solutions/moetier) · [`sybil-solutions/sglang-moet`](https://github.com/sybil-solutions/sglang-moet) · [`sybil-solutions/dsv41-flash-offload`](https://github.com/sybil-solutions/dsv41-flash-offload) · [`sybil-solutions/glm-flash-lite`](https://github.com/sybil-solutions/glm-flash-lite)
- **Weights (`Apache-2.0`):** [`0xSero/Qwen4-35B-A3B-EXL3-MCG3`](https://huggingface.co/0xSero/Qwen4-35B-A3B-EXL3-MCG3) (`@893b386483abe42e0e8533c3b0456567daf99c0a`)
