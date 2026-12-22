# Audit & Harmony Adoption Spec: `sybil-solutions/inference-optimisation-skill` (December 2026)

> **Date:** `2026-12-08` · **Audited Repo:** [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) · **Commit:** `fda968e` (`2026-11-16`, `@0xSero`) · **Stars / Forks:** `3,290★` / `317` forks · **License:** **`MIT`** (`Copyright (c) 2026 Sybil Solutions contributors`) · **Coverage:** **100% of all 17 repo files**, **100% of all 34 PRs** (`#3–#40`, all open), **100% of all 6 issues** (`#1–#39`, all open), **100% of all 7 issue comments** (`0` diff review comments), and **all 3 branches** (`main`, `fix/natural-stop-benchmarks`, `docs/publish-to-local-ai-registry`).
> **Safety:** Inspected via read-only `git clone` (`core.hooksPath=NUL`) outside the workspace plus authenticated `gh api --paginate`. **Zero** external scripts were executed, **zero** other repo files were touched, **zero** changes were made to `~/.gemini` or `.agents/`, and **zero** ADB calls were run.

---

## Executive TL;DR & License / Install Verdict

1. **License verdict — YES, fully permissive (`MIT`):** `LICENSE` (21 lines, standard MIT) permits installing, mirroring, modifying, and redistributing the skill into **`~/.gemini/config/skills/inference-optimisation/`** (user-global) or **`.agents/skills/inference-optimisation/`** (workspace-local) and integrating adaptations into Harmony's **`Apache-2.0`** repo, provided the MIT copyright & permission notice is preserved for any copied text/scripts. *(Not installed yet per `#145` — awaiting coordinator/user go-ahead.)*
2. **Do NOT install `main` (`fda968e`) unpatched!** Upstream `main` has **only 1 commit** (`2026-11-16`); **all 34 PRs and 6 issues remain unmerged** as of `2026-12-08`. Eight real defects live in `fda968e` (`ceiling.py` `N²` concurrency bug + `N×` draft-weight double-count, `mem.sh` `1024×` KiB/MiB unit bug, `bench.py` single-chunk `863,388 tok/s` bug + whitespace-only `looping()` that misses **`!!!!!!!!!!!!!!!!`** like our live `#147` bug, raw CCC **35% false-win rate** without an A/A noise floor, fixed `1.6` tok/word sizing drift, `on_ac()` wireless-mouse false positive, `queue.sh` Linux-only `flock` + log overwrite + dropped exit codes, and hard output caps). Apply the **7 PR patch bundle** (`#3/#4/#13`, `#9`, `#11`, `#26`, `#28`, `#5`, Android DMA-BUF) when installing!
3. **Massive direct payoff for Harmony's SM8850 hill-climb:** Applying the fixed `ceiling.py` + PR `#25` **per-component roofline** to real byte-exact `.q4rm` headers and our live Stage-4 `#147` profile reveals **why** `W4_max` sits at `2–3 tok/s` against a **`21.9 tok/s` (`68 GB/s` DMA40, 0-miss no-spec) / `31.8 tok/s` (`MTP-1 + W1_SIGN`)** ceiling:
   - **`hc` (Hyper-Connections, `358.25 MB/step`):** `1,918 ms` over 17 steps = **`3.18 GB/s` (`4.7%` of ceiling — `21×` headroom, `4×` slower per byte than `lm_head`!)**
   - **`shared` (`130.09 MB/step`):** **`6.78 GB/s` (`10.0%` of ceiling)**
   - **`gdn` (`1,049.91 MB/step` + `125.83 MB` FP32 state R+W):** **`7.19–8.05 GB/s` (`10.6–11.8%` of ceiling)**
   - **`qsa` (`294.72 MB/step`):** **`9.56 GB/s` (`14.1%` of ceiling)**
   - **`lm_head` (`524.45 MB/step`):** **`12.41 GB/s` (`18.3%` of ceiling)**
   - **Actionable discovery for DFlash2:** Batching all `7` parallel draft positions into **1 pass over the `64.07 MB` `W1_SIGN` index** cuts DFlash2 `W4_max` draft head reads from `3.67 GB` (`7×` full) or `0.48 GB` (`7×` seq `W1_SIGN`) down to **`0.094 GB`**, raising the `a=4.0` ceiling from `26.6 → 40.8 tok/s` (i.i.d.) / **`53.1 tok/s`** (empirical `0.60×` correlated expert union per PR `#33`!).
4. **Two brand-new `Qwen4-35B-A3B` hill-climb PRs (`#38`, `#40`) inside this repo:**
   - **PR `#38`** (`RX 7900 XTX`, Strata): `MTP k=3` beat `k=4` (`+3.5%`, `2/5/6/8` lost), `PLE_BATCH=0` cost **`−17%` prefill**, `k8v4`/`q4_0` regressed decode `−1.5%` & broke prefill when unsupported, separate decode vs prefill engine profiles (`+18–27%` prefill vs `−15%` decode).
   - **PR `#40`** (`RX 9070 XT`, `llama.cpp` Vulkan, Optane vs NAND, `2026-12-08`): **Shallow QD1 latency (not deep QD32 `fio`!) drives on-demand offload by `3.4–3.8×`**; `MTP k=2` gave **`+48%` on `Qwen4-35B-A3B`** (`31.69 → 47.40 tok/s`) vs **`−16.6%` on `Qwen3.8-Flash-Next`**; `UD-IQ3_S` ran **`8.6%` slower** than larger `UD-IQ4_XS` (ALU dequant trap); background disk download cost **`−18%` decode** on `mmap` weights! *(Factual correction caught in our audit: PR `#40` wrongly states Qwen4-35B-A3B "has KV in every layer" — it actually has **10 QSA KV + 30 GDN state layers**.)*

---

## 1. Full Repository Inventory & Static Code Audit (`fda968e`)

### 1.1 Exact File Tree (17 Files, `69,289 B` Total)

| Path | Bytes | Role & Key Contents |
|---|---:|---|
| `.gitignore` | 43 | Standard ignore rules |
| `LICENSE` | 1,085 | Verbatim **MIT License**, `Copyright (c) 2026 Sybil Solutions contributors` |
| `PROMPT.md` | 4,867 | Copy-pasteable agent task template for harnesses without native `SKILL.md` loading (target block, 7-step management loop, mandatory report table, shutdown protocol) |
| `README.md` | 9,233 | Overview, ASCII workflow, 7 headline measured hill-climbs (`Arc B390` `43.6→53` c1 / `297→628` 256K pp, `Arc Pro B70` `91.2/365`, `RTX 3090` `96.2–357.9`, `4× H200` `229.1/17,546`), links to `local-ai-registry`, `trellis-serve`, `qwen-serve` |
| `skills/inference-optimisation/SKILL.md` | 10,064 | Machine-loaded skill: YAML frontmatter + 6 sections (`0. Before touching anything`, `1. Ceilings first`, `2. 10 non-negotiable ground rules`, `3. Loop + 7-step lever order + plateau rule`, `4. Qualify & publish`, `5. Report format`) |
| `skills/inference-optimisation/references/ceilings.md` | 4,429 | Exact decode (`B_target`, expert union, spec bytes), prefill (`0.5 × peak_flops`), TTFT, startup, KV equations + worked `Ornith-1.5-35B-A3B` (40L: 30 GDN + 10 attn, 256E top-8, EXL3 4bpw on Arc B390 `115 GB/s`) example |
| `skills/inference-optimisation/references/methodology.md` | 4,616 | Measurement traps: SSE chunk vs `usage` counting, real tokenizer prompt sizing, unique cold prefixes, ±5–10% noise, `c1` medians (`≥6` samples), interleaved CCC, bootstrap 95% CI, spec per-step vs acceptance, degenerate loops, unified-memory `drm-resident-*` accounting, profiling with graphs off vs on |
| `skills/inference-optimisation/references/levers.md` | 6,755 | Tag-annotated (`[G]` general vs `[S: stack]`) evidence catalog across Startup/TTFT, Decode, Concurrency/Memory, Prefill, and Kernel work — including 5 Intel Xe rejected levers (fused single linear, SW pipelining/prefetch register spill `39→86 ms`, LUT codebooks `4×` slower than ALU, LSC prefetch, async sched) |
| `skills/inference-optimisation/references/gotchas.md` | 3,936 | Hard-won traps across General, vLLM, SGLang, llama.cpp/GGML, ExLlama/TabbyAPI, and Hardware (Intel Xe, unified memory, Apple, Ampere no-FP8, hybrid GDN `fp16` state `!!!` garbage) |
| `skills/inference-optimisation/references/publishing.md` | 3,566 | Pinning (digest/commit/`pip freeze`/HF rev), clean checkout build, mechanical launch diff, **6 required acceptance gates**, A/B clean-vs-best match, evidence bundle, secrets grep, optional headless Chromium results card |
| `skills/inference-optimisation/scripts/bench.py` | 12,779 | Stdlib-only OpenAI `/v1` harness: 6-prompt fixed panel, `Server.chat()` SSE + `include_usage`, `looping()`, `document()` w/ 3 random 8-char needles, `on_ac()`, `MemWatch`, `run()`, `show()`, appends `ledger.jsonl` |
| `skills/inference-optimisation/scripts/ceiling.py` | 2,663 | Stdlib-only theoretical ceiling calculator (`decode_ceiling`, `prefill_ceiling`, 256K KV printout) |
| `skills/inference-optimisation/scripts/mem.sh` | 1,588 | Unified/discrete container memory probe (`nvidia-smi` or `/proc/<pid>/fdinfo` `drm-resident-*` deduped by `drm-client-id` + cgroup `anon`) |
| `skills/inference-optimisation/scripts/queue.sh` | 786 | Serialized `flock` queue invoking `bench.py run configs/$n.json` |
| `skills/inference-optimisation/examples/ceiling-ornith-b390.json` | 469 | Worked JSON for `Ornith-1.5-35B-A3B` on Arc B390 (`115 GB/s`, `36 TFLOPS`) |
| `skills/inference-optimisation/examples/config-existing-server.json` | 173 | Minimal `llama.cpp` server config on `127.0.0.1:8080` |
| `skills/inference-optimisation/examples/config-sglang-docker.json` | 1,318 | Full Docker SGLang MTP config w/ abort-before-stop & `mem.sh` unified probe |

**Branches (`3`):** `main` (`fda968e`), `fix/natural-stop-benchmarks` (`@0xSero` PR `#28`), `docs/publish-to-local-ai-registry` (`@0xSero` PR `#37`). **Releases:** `0`. **Commits on `main`:** `1` (`fda968e`, `2026-11-16`).

### 1.2 Static Code Audit of `scripts/` (8 Confirmed Bugs on `main` `fda968e`)

| # | File & Line | Bug Description | Severity | Impact Example | Upstream Fix PR(s) |
|---:|---|---|---|---|---|
| **1** | `ceiling.py:25` | `return bw / ((verify + draft) / (accept * n)) * n` multiplies by `n` **twice** (`∝ n²`!) | **CRITICAL** | `Ornith B390` `c4` @ 4K reports **`567 tok/s`** (`8.3×` of `c1=68`!) instead of **`142 tok/s`** | `#3`, `#4`, `#24`, `#31`, `#36` *(Issues `#1`, `#30`)* |
| **2** | `ceiling.py:24` | `draft = drafts * n * (draft_layer_gb + draft_head_gb)` charges shared draft weights **`n` times** instead of once per batched step! *(Note `#13` comment by `@ozskywalker`: Bug 1 & Bug 2 partially cancel by `n(V+D)/(V+nD)` — **must fix BOTH atomically!**)* | **HIGH** | Fixing `#13` alone makes `c4` `4×` too high (`2560` vs `640`); fixing `#3` alone makes it `0.625×` (`400` vs `640`) | `#4`, `#13`, `#24` |
| **3** | `ceiling.py:21–24` | Missing: `recurrent_state_bytes × 2` (GDN/SSM read+write), sparse attention `min(ctx, top_k)` + indexer bytes, `PLE`/Engram off-chip read, and unit ambiguity (decimal `1e9` GB vs binary `2³⁰` GiB) | **MEDIUM** | Understates Qwen4 GDN state (`125.8 MB` FP32 R+W) and massively overstates QSA long-ctx KV read (`21.5 GB` dense vs `0.69 GB` sparse @ 1M!) | `#4` (adds state), **Harmony fix in §3.2** |
| **4** | `mem.sh:27` | `drm-resident-*` assumes `KiB` (`kb * 1024`), but Linux DRM prints `B`, `KiB`, or `MiB` depending on alignment! Also NVIDIA `awk` emits multi-line if PID has 2 GPU rows (`Issue #30`), `declare -A` breaks macOS Bash 3.2 (`#14`), and lacks Android DMA-BUF/`rpcmem` probing | **HIGH** | Can undercount unified-memory footprint **`1,024×`**, so memory watchdog never fires! | `#4` (units), `#14` (Metal/Bash 3.2) |
| **5** | `bench.py:95,100–104` | Single-chunk SSE coalescing gives `t_end - t_first ≈ 70 µs` → **fake `863,388 tok/s`**! And `looping()` calls `text.split()` — completely blind to **no-whitespace floods** (`!!!!!!!!!!!!!!!!`, matching Harmony's exact `#147` bug!) and CJK scripts | **CRITICAL** | Broken `fp16` run emitting `64 × '!'` won a real sweep with `ok: true, flags: []` (`#9`) | `#9` (`MIN_DECODE_WINDOW=50ms`, `degenerate()`), `#14` (Arabic norm) |
| **6** | `bench.py:111` | Hardcoded `n_words = int(tokens / 1.6)` mis-sizes prompts across tokenizers (`~1.05` tok/word on Llama-3 → nominal 1,500 becomes 1,084; random rare words `~3.5` tok/word → overflows context!) | **MEDIUM** | Needle test probes only `~66%` of requested window | `#11` (4-probe linear fit `slope * words + intercept`) |
| **7** | `bench.py:127,235` | `on_ac()` reads *every* `/sys/class/power_supply/*/online` including wireless mice (`hidpp_battery_0`, `scope=Device`, `online=0`) — AND line 235 flags `ON_BATTERY` + `ok=False` even when `require_ac` is `false`! | **MEDIUM** | Voided 30 min of desktop runs (`#26`, `#38`) | `#26` (filter `scope != Device` & `type != Battery`) |
| **8** | `bench.py:67,189` + `queue.sh:9–13` | `max_tokens=512` caps natural stops, ignores `finish_reason`, checks needles inside `reasoning_content` too (`#28`); `mem_peak` watchdog cannot kill if `stop` omitted (`Issue #30`); `queue.sh` uses Linux-only `flock`, overwrites `runs-ctl.log` on `ctl cand ctl`, drops failed exit codes, unquoted `${BENCH_FLAGS:-}`, Windows CRLF hazard (`#15`) | **MEDIUM** | Failed arms silently show `QUEUE_DONE` exit 0; first control log clobbered; concurrent Mac queues unserialized | `#28` (author PR!), `#4`, `#5`, `#24` |

---

## 2. Complete Audit of ALL 34 Pull Requests & ALL 6 Issues (`#1`–`#40`)

**Accounting check:** Every GitHub number `1..40` is present (`missing: []`). **PRs:** `34` (`34 open, 0 merged, 0 closed`). **Pure Issues:** `6` (`6 open, 0 closed`). **Comments:** `7` issue comments (`#3, #7, #9, #10, #13, #26, #35`), `0` diff review comments.

### 2.1 Master Table of ALL 34 Pull Requests

| PR | Date | Author | Diff | Category | Summary & Key Measured Numbers | Harmony Relevance |
|---:|---|---|---|---|---|---|
| [`#3`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/3) | `2026-11-18` | `@darn-idly` | `+35/-1` (2f) | Bugfix | Removes stray `* n` in `ceiling.py:25` + `test_ceiling.py` (`c4`: `800→200`). Comment by `@somsom786` adds 4 unit tests. | **ADOPT** (paired w/ `#13`) |
| [`#4`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/4) | `2026-11-18` | `@metoapps` | `+1135/-153` (13f) | Harness overhaul | Fixes **both** `ceiling.py` bugs atomically (`B390 c4: 567→142`), fixes **`mem.sh` `1024×` B/KiB/MiB unit bug**, unique `run_id` in `queue.sh`, adds `bench.py compare` (CCC + bootstrap 95% CI), `soak`, `greedy`/`equiv`, `ENV_CHANGED`, `NO_USAGE`/`NEEDLE_MISS`/`NOT_CONCURRENT`/`GPU_IDLE`/`SHORT_OUTPUT`, CI (21 tests). | **ADOPT** patterns |
| [`#5`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/5) | `2026-11-18` | `@shiwng` | `+83/-2` (2f) | Bugfix | Atomic `mkdir "$LOCK.d"` PID-takeover lock fallback in `queue.sh` when `flock` absent (macOS); drops `setsid` hint. | Reference (Android/Termux/macOS) |
| [`#6`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/6) | `2026-11-19` | `@dh7` | `+2/-1` (1f) | Methodology | Adds agent-task quality check recommendation for lossy trades in `SKILL.md`. | **ADOPT** (matches our coding/math/tool gate) |
| [`#7`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/7) | `2026-11-21` | `@kylekillen` | `+86/-1` (7f) | Results (Apple) | Inkling 2 Mini on M4 Pro 48 GB (Ollama MLX): `c2` `18.1→29.5` (`+60%`), `c1=23.1` (44% ceil), needle `3/3` @ 62.6K. **Follow-up comment:** switching engine to `mlx-dspark` jumped `c1` `24→50.1 tok/s`! Warns: check startup log for silent fast-path fallback & use wall-clock `cN` (per-stream sum lied `90` vs `42`!). | Engine startup self-test check |
| [`#8`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/8) | `2026-11-21` | `@brendanboyle87` | `+68/-1` (4f) | Results (Apple) | Qwen3.8-27B `Q8_0` + Pi LoRA on M4 Max (`llama.cpp`): MTP depth 3 `Q4_0` lifted decode **`15.29→33.13 tok/s` (`2.17×`)**, Pi edit wall time `10.67→6.31 s`, needles `3/3` @ 61K. | MTP validation on code edits |
| [`#9`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/9) | `2026-11-21` | `@ahmadalzaro1` | `+42/-3` (1f) | **CRITICAL Bugfix** | Stops single-chunk SSE coalescing reporting **fake `863,388 tok/s`** (`64 × '!'` on broken `fp16` arm!). Adds `MIN_DECODE_WINDOW=0.05s`, **`degenerate()`** (`distinct<=2` or dominant char `>=85%` over `>=16` non-space chars), `COALESCED`/`DEGENERATE`/`IMPLAUSIBLE` flags (default `max_plausible_tps=2000`), keeps `c1_all` intact. | **ADOPT P0** (catches `#147` `!!!!`!) |
| [`#10`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/10) | `2026-11-21` | `@swbiggart` | `+42/-2` (3f) | Docs (multi-node) | Adds 35-line `references/multinode.md` (TP4 GB10 RoCE v2): throttled NIC `3.1→22.1 GB/s`, both PCIe funcs `+27%`, reduce-before-gather `+26–34%`. Progressive disclosure discipline. | Low (single-SoC SM8850) |
| [`#11`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/11) | `2026-11-22` | `@milo-the-machine` | `+192/-9` (8f) | **CRITICAL Method** | **45-run A/A test (M4 Max):** raw "beats both neighbours" yields **`15/43 (35%)` false positives** (`11/43 = 26%` even w/ `≤3%` reg guard!). Max no-change win = `1.54%`; **`>2%` margin → `0/43` false wins!** Adds `scripts/aa.py` + **4-probe linear tokenizer prompt-sizing calibration** (`tokens = slope*words + intercept`). | **ADOPT P0** (eliminates 33% CCC false wins!) |
| [`#12`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/12) | `2026-11-22` | `@somsom786` | `+2/-0` (1f) | Lever (MoE `-ot`) | Looped MoE `Inkling-2-Mini` on RTX 4070 12 GB: pinning **3×-visited core layers (`blk.6..17`, `187.5 MB/tok/GB` = `3×` ROI)** beats sequential `--fit`: decode **`25.15→34.5 tok/s` (`+37%`)**, 8K pp **`+55%`**, startup `−69%`! | Validates byte-ROI expert placement (`MoE-CORE` `#144`) |
| [`#13`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/13) | `2026-11-22` | `@kesku` | `+1/-1` (1f) | Bugfix | Removes `* n` from `draft` byte term in `ceiling.py:24`. Comment by `@ozskywalker` proves `#13` & `#3` **must land together** due to partial cancellation `n(V+D)/(V+nD)`. | **ADOPT** (paired w/ `#3`) |
| [`#14`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/14) | `2026-11-22` | `@mlubbad` | `+87/-23` (2f) | Feat (i18n/Mac) | Apple `ioreg` `IOAccelerator` probe + POSIX dedup (Bash 3.2); `--lang en|ar|bilingual` 6-prompt Arabic panel + Tatweel/diacritic normalization in `looping()`. | **ADOPT** multilingual panel (`en/zh/ar/ja`) |
| [`#15`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/15) | `2026-11-22` | `@abdulrahman-khan` | `+356/-0` (11f) | **Results (Qwen3.8)** | **`Qwen3.8-Flash-Next` W4A16** (125B, 512E top-10, **102 GB PLE in host RAM!**) on `2× A100-80GB` vLLM: **`MTP k=2` `91.9→131.2 tok/s` (`+43%` c1, `+28%` c2!)** despite recipe claiming MTP hurt on H-class! Note `k=3` had wild `126–151` spread & won only 3/6 prompts → chose `k=2`. Also caught **Windows CRLF killing `queue.sh`** (`.gitattributes` `*.sh text eol=lf`!). | **HIGH** — PLE-offload + overhead-bound MTP + CRLF guard! |
| [`#16`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/16) | `2026-11-22` | `@jethrojones` | `+339/-5` (7f) | Results (CUDA) | Arete-27B (16/64 KV layers) on `2× RTX 3060`: counterexample showing **`q8_0` KV (`55.0–56.4`) ≈ `k8v4` (`55.2–57.2`) ≈ `q4_0` (`55.7`)** (not universally slower!). MTP depth depends on output type (copy vs fresh). Adds `api_key_env` header in `bench.py`. `--spec-draft-p-min 0.5/0.75` cost **−25%/−35%**. | Confirms measure KV dtype & `--spec-draft-p-min`! |
| [`#17`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/17) | `2026-11-22` | `@jethrojones` | `+106/-0` (6f) | Results (CUDA) | Qwen3.8-27B `Q4_K_XL` native MTP (`2× 3060`): `k=3` best all-round (`50.7`). Catches **`--split-mode tensor` silently falling back to CPU sampling** AND **passing `/v1/models` health check ≠ passing first request** (OOM in `cudaGraphInstantiate`!). | Gate on real inference request, not health endpoint |
| [`#18`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/18) | `2026-11-22` | `@jethrojones` | `+59/-0` (1f) | Results (CUDA) | Inkling 2 Mini upstream `llama.cpp` `2× 3060`: compute buffer scales `~200–230 B × ubatch × ctx` (`13.4 GB` @ `ub512, 128K`!). | Confirms Harmony's streaming FA/QSA buffer budget |
| [`#19`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/19) | `2026-11-23` | `@jethrojones` | `+285/-0` (6f) | **Method (MTP)** | Settles MTP depth: **code-edit copy** rewards `k=5` (**`+15–22%`**, ±1% spread), fresh prose punishes deep drafts, **12 replayed real agent turns** settle at `k=3` (`k=4 +2.6% [−3.8..+9.6]`, `k=5 −1.9%`). Recommends replayed agent traffic over synthetic needle-only sweeps! | **ADOPT** mixed copy + fresh + agent prompt panel |
| [`#20`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/20) | `2026-11-23` | `@jethrojones` | `+122/-0` (7f) | Results (MoE) | Qwen3.6-35B-A3B (experts in RAM) `2× 3060`: engine bump `+5%` tg / `+12–14%` pp; shrinking `--fit-target` `1024→512 MiB` gave `+2–3%` tg / `+8%` pp; `ub1024` traded **`−6–10%` decode** for `+16%` pp (fewer resident experts!). Multimodal vision compute buf allocates on **first image** → OOM trap! | Keep Harmony's `lmkd` RAM margin vs expert count tested |
| [`#22`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/22) | `2026-11-24` | `@lEWFkRAD` | `+10/-0` (1f) | **Method (Ceilings)** | 3 ceiling overstatement fixes: (1) looped models count *layer visits* not physical layers, (2) spec-sheet FP4/FP8 peaks assume **2:4 sparsity** (`2×` dense!), (3) engine max decode rows `R` disables drafting at `N >= R`. **Plus:** i.i.d. expert-union overstates unique experts in same-conversation drafts! | **ADOPT** correlated expert-union bound! |
| [`#23`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/23) | `2026-11-24` | `@maxmilneaus` | `+7277/-0` (17f) | Results (Apple) | Inkling-2-Mini on 64 GB M2 Max (`mlx-dspark`): `37.0 tok/s` c1 (`71.2` code edit), token-forcing quality gate `1.074%` mismatch vs `1.469%` ref (`0` large-margin flips). Logs 5 rejected kernel attempts (`one TG/expert −9–17%`, etc.). | Token-forcing mismatch gate matches our `sure_flip_pct`! |
| [`#24`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/24) | `2026-11-24` | `@sajadxdp0` | `+3354/-96` (17f) | Harness + Mac | Fixes `#1` + `#21`: both `ceiling.py` bugs, Python `fcntl.flock` lock w/ symlink/ownership checks, `preflight.py` auto-inventory, `bench.py screen` (90 s bake-off), `DEAD-ENDS.md`, 56 unit tests pass on Py 3.11 & 3.14. | Fast 90 s screener + `DEAD-ENDS.md` (`NO_GO_GRAVEYARD.md`) |
| [`#25`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/25) | `2026-11-25` | `@akapug` | `+263/-338` (11f) | **CRITICAL Method** | Rewrites skill (same length) with: **(1) frozen pre-run forecasts** (value, band, mechanism, falsifier), **(2) per-component rooflines** (% ceiling per stage!), (3) multi-lever arms only when per-stage timing separates attribution, (4) shared-host core booking, (5) blocking `alive` startup probe, (6) no credential prompts. | **ADOPT P0** (frozen forecasts + per-component roofline!) |
| [`#26`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/26) | `2026-11-25` | `@ClintMoody` | `+8/-1` (1f) | Bugfix | Fixes `on_ac()` ignoring peripheral batteries (`scope != Device` & `type != Battery`). Confirmed by `@Eduard-Lukas` (saved voiding 156 rows). | **ADOPT** |
| [`#27`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/27) | `2026-11-27` | `@dung997tb` | `+155/-0` (2f) | Docs (i18n) | Vietnamese `README.vi.md` translation (deliberately leaves machine-loaded `SKILL.md` & `references/` in English). | N/A |
| [`#28`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/28) | `2026-11-28` | **`@0xSero` (author)** | `+51/-26` (3f) | **Author Bugfix** | **Branch `fix/natural-stop-benchmarks`:** removes `max_tokens` caps (raises `ValueError` if set!), requires `finish_reason == "stop"` + `usage`, counts needles **only in final `content` answer** (not `reasoning_content`!), `flock -w 7200`, propagates non-zero exit codes in `queue.sh` & `bench.py`, `QUEUE_LOCK` coordination. | **ADOPT P0** (content-only needle + exit code propagation!) |
| [`#29`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/29) | `2026-11-28` | `@khayyamsaleem` | `+4/-0` (2f) | Method/Gotchas | 4 gems: (1) wait for **allocator release**, not `/api/ps` empty; (2) never use a **spec-decoding model as a bandwidth probe**; (3) dtype without HW units = dequant cost not BW win; (4) **wall clock near ceiling ≠ BW-bound** (`16.7 ms` matched `13.6/845` within 4%, yet mem util was **30%** @ 92% GPU!). | **ADOPT** (check `upmucnt`/uDMA vs wall-clock!) |
| [`#31`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/31) | `2026-11-30` | `@Bhanubathini2002` | `+2/-1` (1f) | Bugfix | Fixes `ceiling.py:25` stray `* n` (duplicate of `#3` for Issue `#30`). | Covered by `#3+#13` |
| [`#32`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/32) | `2026-12-01` | `@lingengyuan` | `+237/-2` (7f) | Results (Apple M5) | Inkling-2-Mini on fanless **M5 Air 32 GB** (`131.6 GB/s`): `mlx-dspark + DFlash2` **`21.04→33.34` (`+58.5%`) / `36.22` (`+72.1%` lossy Hadamard 4b attn)**. **Negative result:** 4-bit draft `lm_head` won microbench (`8.09→2.76 ms`) yet **regressed E2E** (`31.25` vs `32.44/30.59`) due to top-16 drift + `261 MB` copy! **Fanless thermal soak: `15–22%` drop in 20 min!** | Confirms DFlash2 draft quality check + Redmagic fan ON! |
| [`#33`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/33) | `2026-12-02` | `@poitee` | `+362/-0` (10f) | **Results (Qwen3.8)** | **`Qwen3.8-Flash-Next` `UD-Q4_K_XL` + MTP** on **AMD Strix Halo 128 GB** (`214.6 GB/s` copy vs `256` spec, `gufo` ROCm): `C1 61.8→77.1` (**93–96% of 4K ceil!**), `C3s 74.3→100.5`, coding `+47.8%`, `408/434` pass (`hf=0`). **Empirical unique experts at `C=2` (`13` rows): `69.5/512 = 13.6%` vs `22.6%` i.i.d. (`0.60×`!)**. Selective `Q4_K` dense copies (`1.69 GB`) kept experts lossless! | **HIGH** — exact `0.60×` correlated expert factor + dense `hc_w4` sidecar validation! |
| [`#35`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35) | `2026-12-03` | `@natefriedman` | `+14/-1` (3f) | Gotchas (Apple) | 100+ h across M2 Air / M1 Pro / M5 Max: 2-bit k-quant ALU trap (`Q4_0 46` > `Q2_K 40.4` > `Q3_K_M 34.9`), MoE spec loss even at 79–91% accept (`−9.5%`), **`T=0` thinking loops** (`68.8` vs `90.6` @ `T=1`), **`chunked_prefill` dropped 1/3 needles while cutting TTFT `9×`**, chained 32-copy BW probe (`<1%` jitter vs `2.3×` single-copy!). Comment retracts cold-vs-warm `oMLX` false regression (`11.8` cold `MTP[0]` vs `54.5` warm `MTP[5]`). | Always run concurrent needle gate after scheduling edits! |
| [`#36`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/36) | `2026-12-04` | `@shiwng` | `+1/-1` (1f) | Bugfix | Drops stray `* n` in `ceiling.py:25` (duplicate of `#3`/`#31`). | Covered by `#3+#13` |
| [`#37`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/37) | `2026-12-04` | **`@0xSero` (author)** | `+37/-3` (4f) | **Author Docs** | **Branch `docs/publish-to-local-ai-registry`:** adds `publishing.md` §7 showing exact `local-ai-registry` submission (`"kind": "host"` for custom engines like Harmony, `lab.py try --on endpoint`, 6 gates + **`15 tok/s` speed floor**, hashed `lab/runs/*.json` committed unchanged). | Direct future publishing path for Harmony! |
| [`#38`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/38) | `2026-12-05` | `@Eduard-Lukas` | `+612/-0` (10f) | **Results (Qwen4!)** | **`Qwen4-35B-A3B` `UD-Q4_K_XL` on RX 7900 XTX 24 GB (Strata, 156-row ledger):** `c1 132.42→136.47 (+3.06%)` via **`MTP k=3`** (beat `4` by `+3.5%`; `2/5/6/8` lost) + `Q8_PACKED=0` + `MMVF_ROWS=0`, 262K ctx `int8` KV, **`3/3` needles @ 129K & 249.5K**! **`PLE_BATCH=0` cost `−17%` prefill**; `k8v4`/`q4_0` lost `−1.5%` & errored in prefill; official `strata-q4-lite` = `+18–27%` pp (`4,772 t/s`) vs `−15%` tg. Duplicate baseline moved `+1.8%` → forced `>2%` bar. | **CRITICAL** — direct `Qwen4-35B-A3B` telemetry! |
| [`#40`](https://github.com/sybil-solutions/inference-optimisation-skill/pull/40) | `2026-12-08` | `@khasinski` | `+21/-1` (2f) | **Levers (Qwen4!)** | **`Qwen4-35B-A3B` `UD-IQ4_XS`/`IQ3_S` on RX 9070 XT 16 GB + Optane P4800X vs NAND SN850P (`llama.cpp` Vulkan, 31 exps):** `c1 31.69→47.40` (80% of 59 ceil) @ 128K. **Optane beat NAND `3.4–3.8×` when streaming** despite NAND winning deep QD32 `fio` (`6.9` vs `2.4 GB/s`!), because **QD1 rand 4K** latency rules (`55.6` vs `187.4 µs` p99). Unimodal MTP sweep: **`k=2` `47.40` (`+48%`!)** (`k=1: 43.34, k=3: 45.41, k=4: 40.77, k=6: 34.86`) vs **`−16.6%` on `Qwen3.8-Flash-Next`**. **`IQ3_S` `−8.6%` slower than `IQ4_XS`** despite higher BW ceil (`71` vs `59`). `c1 45.81 → c4 56.96` (`1.24×`, MoE union!). Background download **`−18%`** on `mmap`! | **CRITICAL** — UFS 4.1 QD1 vs QD8 + `IQ3` ALU trap + MTP `k=2`! |

### 2.2 Master Table of ALL 6 Pure Issues

| Issue | Date | Author | Status | Summary | Related PRs | Harmony Takeaway |
|---:|---|---|---|---|---|---|
| [`#1`](https://github.com/sybil-solutions/inference-optimisation-skill/issues/1) | `2026-11-17` | `@electro56435` | Open | Reports `ceiling.py:25` `n²` bug (`n=4` went `1770→440`, changing reading from 20% to 69% of ceiling!) + missing `flock`/`setsid` on macOS. | `#3,#4,#5,#24,#31,#36` | Fixed in §3.2 |
| [`#2`](https://github.com/sybil-solutions/inference-optimisation-skill/issues/2) | `2026-11-18` | `@aronezhang` | Open | Informational community summary/setup guide on `buildrun.io` (asks to be closed; no code bug). | — | None |
| [`#21`](https://github.com/sybil-solutions/inference-optimisation-skill/issues/21) | `2026-11-24` | `@maxmilneaus` | Open | Requests: (1) `preflight.py` auto-inventory, (2) 15-min "best engine first" bake-off, (3) 90 s fast screener, (4) quality gate + `DEAD-ENDS.md`, (5) Markdown leaderboard (`bench.py report`). | `#24` | Keep `NO_GO_GRAVEYARD.md` + fast 90 s screen before full CCC! |
| [`#30`](https://github.com/sybil-solutions/inference-optimisation-skill/issues/30) | `2026-11-30` | `@jihed` | Open | Independent report of `ceiling.py:25` stray `* n` + two extra bugs: watchdog can't kill server if `cfg["stop"]` omitted; `mem.sh` NVIDIA `awk` breaks on 2 rows/PID (`{s+=$2}`). | `#31`, `#36` | Always specify `stop` / PID `SIGTERM` fallback |
| [`#34`](https://github.com/sybil-solutions/inference-optimisation-skill/issues/34) | `2026-12-02` | `@tjm8874` | Open | **4 verified Blackwell/Linux traps (`LeanSonic`):** (1) GeForce `sm_120` `0.5×` plain-FP8 cap (fixed `1.99×` via unity-scaled block MMA); (2) CUDA 13 `ptxas` odd-UR `cp.async` crash (static `cuobjdump` audit!); **(3) Linux `mlock()` on `mmap` pins 28–100 GiB Engram/PLE tables on 4 KiB pages (`THPeligible: 0`)** → must alloc 2 MiB anon → `MADV_HUGEPAGE` → first-touch → `mlock()` (`512×` fewer PTEs!); (4) cross-SKU wave-quant inversion + unpadded buffer tail-OOB testing w/ planted red-control fault. | — | **Directly informs** `src/` `MADV_HUGEPAGE` order (`#144`), `check_asm.py`, & exact-size tail OOB red-control! |
| [`#39`](https://github.com/sybil-solutions/inference-optimisation-skill/issues/39) | `2026-12-08` | `@corey-schoenfeld` | Open | When a *local* AI agent runs on the very server it's trying to benchmark, it gets confused stopping/restarting itself. | — | N/A (Harmony agents run on Windows host targeting Redmagic 11 Pro via ADB) |

### 2.3 Factual Caveats & Rejected Ideas Distilled from PRs

* **Critical error caught in PR `#40` (`gotchas.md` diff line 537):** The author writes *"on Qwen4-35B-A3B, which has KV in every layer, `q8_0` KV was part of the best 128K config"*. **False** — `Qwen4-35B-A3B` is a **3:1 hybrid** with **30 GDN linear-attention state layers** and **only 10 QSA sparse-attention KV layers** (`0x0000008888888888`, layers `3,7,11,15,19,23,27,31,35,39`). Always verify model architecture from `config.json` / `q4_format.h` before copying external explanations.
* **Rejected / negative-result highlights across all 34 PRs (save Harmony from repeating these):**
  1. **Raw CCC without an A/A noise floor (`#11`):** keeps **`35%` (`15/43`)** of zero-effect changes purely from order statistics (`P(X₂ = max(X₁,X₂,X₃)) = 1/3`!).
  2. **4-bit draft `lm_head` for `DFlash2` (`#32`):** beat baseline `2.9×` in microbench (`8.09 → 2.76 ms`), yet **lost end-to-end** (`31.25` vs `32.44/30.59`) due to top-16 candidate drift! *(Validate Harmony's `sidecar_lm_head_w4` + `W1_SIGN` `K=2048` on real DFlash2 `AL` + tok/s, never microbench alone!)*
  3. **Deep `MTP` `k ≥ 4` on fresh text / tight memory (`#15`, `#16`, `#19`, `#38`, `#40`):** `k=1..2` (`#40`, `#15`) or `k=3` (`#38`, `#19`) wins general/agent traffic; `k=4..6` only wins copy-from-context edits and tanks bandwidth-tight MoE!
  4. **Smaller LUT-heavy i-quants beating wider native quants (`#35`, `#40`, `levers.md`):** `UD-IQ3_S` lost **`−8.6%`** vs `UD-IQ4_XS` on RADV, `Q3_K_M` lost **`−25%`** vs `Q4_0` on M1 Pro, LUT codebooks `4×` slower on Intel Xe — identical to our `#25` SM8850 proof (`vgather` `22.7 GB/s` vs zero-LUT `W4_G64` `320.0 GB/s`!).
  5. **`--spec-draft-p-min` aggressive thresholds (`0.5 / 0.75`, `#16`):** cost **`−25% / −35%`** short-context decode.
  6. **Disabling batched PLE reads (`STRATA_PLE_BATCH=0`, `#38`):** cost **`−17%` prefill** (keep Harmony's batch open-addressed Engram dedup + `SlackTier` `[0,1)` overlap!).
  7. **Small-kernel fusion under graph replay (`levers.md`, `#23`):** 3 separate fusion attempts gave `0%` gain once launch overhead was already eliminated — profile dominant kernels first!
  8. **Aggressive SW prefetch causing register spills (`levers.md`):** regressed `M=16` `39 → 86 ms` (`2.2×` slower!) — always verify `0` inner-loop stack spills via `check_asm.py`!
  9. **Evaluating cold `MTP[0]` against warm `MTP[5]` (`#35` retraction) or single-copy bandwidth (`#35`):** chain `≥32` copies to cut jitter to `<1%`.

---

## 3. Complete Harmony Swarm Adoption Spec (`SM8850` / Redmagic 11 Pro)

### 3.1 Hardened Control-Candidate-Control (`CCC`) Protocol for SM8850

Every performance PR in Harmony (DSP `.S`, host C11, DMA/cache policy, quantization sidecar, or spec-decoding depth) follows this exact protocol (merging `SKILL.md` + `#4` + `#9` + `#11` + `#25` + `#26` + `#28` + SM8850 physics):

1. **Frozen Pre-Run Forecast (PR `#25`):** Before running ADB, log a 1-line prediction in the board post / `PLAN.md`:
   `Forecast: <metric> <pred_delta> (band [<lo>..<hi>]) via <mechanism>; falsifier: <condition>`.
2. **Pre-Flight Environment Lock (Redmagic 11 Pro `NX809J`, Android 16):**
   - **Single ADB holder** (existing swarm ADB lock + `queue.sh`-style serialization; zero concurrent processes on phone).
   - **Power & thermal:** USB-C power connected (`charging`/`full`), **Redmagic cooling fan ON (MAX)**, screen off/dimmed, battery temperature at start **`26–34 °C`** (cooldown `30 s` between arms if `T_batt > 34 °C`; void arm if `T_batt > 40 °C` or `|T_end − T_start| > 4 °C`).
   - **Quiet storage/RAM:** **Zero** background `adb push` / `wifi_fast_push` / APK updates / downloads (`#40` proved background writers cause `−18%` decode collapse!). Record `MemAvailable` before & after; keep `≥ max(1536 MiB, 18% MemAvail)` headroom.
   - **FastRPC clocks:** `DCVS_v3 MAX` (`CENG_bus MAX`) pinned on both control and candidate (`#62`).
   - **Startup sanity:** Confirm `0` silent fast-path fallback (`scalar_fallbacks` & `tile32_scalar_fallbacks` checked via `-v` `dsp_prof`, `#144`/`#147`).
3. **One-Time A/A Noise-Floor Calibration (PR `#11`):**
   - Before a major optimization wave, run the **unchanged control `10` times back-to-back** (`aa-01..aa-10`) on the exact target pack (`W4_max` / `A_iq`).
   - Compute `floor_pct = max_i (v[i] / max(v[i-1], v[i+1]) - 1) × 100`.
   - Use **`margin = max(ceil_0.1(floor_pct), 2.0%)`** for single CCC triplets *(until live A/A is recorded, default `margin = 2.0%` matching `#11`'s `1.54%` & `#38`'s `1.8%` duplicate-baseline shift!)*.
4. **Interleaved Run Order (`CCC`):**
   - Execute **`C1 → Cand → C2`** with **distinct log/run IDs** (`ctl-01a`, `cand-01`, `ctl-01b` — never overwrite `C1`'s log!). For close wins (`2.0%–4.0%`), extend to **`C1 → Cand1 → C2 → Cand2 → C3`** (`ABABA` / paired bootstrap 95% CI > 1.0).
   - Discard the cold first warm-up request (or report **cold** expert-miss and **warm** `zero_miss` in **separate columns** — never mix!).
   - **`--reps ≥ 6` fixed, seeded prompt panel** covering real Harmony workloads (PR `#14` + `#19`):
     1. Code generation (LRU cache / C11 routine) — high spec accept
     2. Code edit (copy-with-small-patch from context) — tests `#19` copy boost
     3. Technical prose (TCP congestion control) — fresh text
     4. Creative prose (short story) — lowest spec accept
     5. Math / reasoning (`--think low` vs `--think off` labelled explicitly!)
     6. Multilingual (`zh` or `ar` prompt + `U+0640`/diacritic check) — catches English-only vocab bias
   - **Counting & output guards (PR `#9` + `#28`):**
     - Token counts strictly from **engine tokenizer / server `usage`** (never SSE chunk count!).
     - Size cold prefill prompts with **`tokenizer.q4t` exact token count** (never `words × 1.6`), prepend unique nonce `[doc <seed>-<ns>]` to defeat prefix cache, confirm `cached_tokens == 0`.
     - Require **natural `finish_reason == "stop"`** for full server gate runs (label fixed-length `--decode N` micro-sweeps explicitly as fixed-window CLI runs!).
     - Reject & flag **`COALESCED`** (`decode_window < 50 ms`), **`DEGENERATE`** (`distinct_nonspace <= 2` or dominant char `≥ 85%` over `≥ 16` chars — catches **`!!!!!!!!!!!!!!!!`**!), **`LOOP`** (8-gram word repeat `> 50%` *or* 12-char CJK shingle repeat `> 50%`), **`IMPLAUSIBLE`** (`> 1.05 ×` SM8850 theoretical ceiling!), **`MEM_CAP`**, **`THERMAL_DRIFT`**, **`REQ_FAIL`**.
5. **Mechanical Verdict Rule:**
   - **VOID** if `|C2 − C1| / min(C1, C2) > 3.0%`, OR `|ΔT_batt| > 4 °C`, OR any flag (`DEGENERATE`, `COALESCED`, `LOOP`, `MEM_CAP`, `REQ_FAIL`, `ENV_CHANGED`) fires, OR `MemAvailable` collapses below `1.5 GiB`.
   - **ACCEPT** iff `Cand > max(C1, C2) × (1 + margin)` (default `≥ +2.0%` over the **better** neighbour!) **AND** no secondary metric (`pp128/512/4096`, cold decode, warm decode, TTFT, RSS+DMA-BUF) regresses by **`> 3.0%`** **AND** numerical/parity gate passes.
   - **REPEAT** if `Cand` beats both neighbours by `0..margin` (`< 2.0%`) — re-run `C2 → Cand2 → C3`.
   - **REJECT** otherwise — log exact `C1 / Cand / C2`, `-v` `dsp_prof`, and root cause in `docs/NO_GO_GRAVEYARD.md` / `PLAN.md`. **Never rerun a rejected lever without a new hypothesis.**
   - **Plateau rule:** `3` consecutive levers inside noise → write `STATUS` summary with per-component `% ceiling`, then shift from config flags to the single worst `% ceiling` kernel in `dsp_prof`!
6. **Memory Accounting on Android 16 SM8850 (Replaces `mem.sh` `drm-resident-*`):**
   - `VmRSS` alone is **blind** to `rpcmem` / FastRPC DMA-BUF allocations (`#147` showed `VmRSS = 46–51 MB` while `7,142 MiB` of DMA-BUF slabs were pinned!).
   - Track **`real_footprint = VmRSS + sum(dma_buf_mapped_mb) + kgsl_gpu_mb`** (via `/proc/<pid>/status`, `/sys/kernel/dmabuf/buffers` or engine-logged `T1 + T2` `rpcmem_alloc2` total, and `MemTotal − MemAvailable` delta against idle baseline!). Sample every `1–3 s` with `SIGTERM` kill + hard cap `MemAvailable < 1,024 MiB` (soft warning `< 1,536 MiB`).

---

### 3.2 Fixed Roofline `ceiling.py` Formula Parameterized for Redmagic 11 Pro `SM8850`

#### Corrected SM8850 Roofline Equation (Fixes PRs `#3`, `#4`, `#13`, `#22`, `#33` + Hybrid QSA/GDN/UFS)

```python
def sm8850_decode_ceiling(m, drafts, accept, ctx=4096, n=1,
                          corr_factor=1.0,      # 1.0 = i.i.d. worst-case; 0.60 = empirical correlated union (PR #33)
                          batch_shortlist=True, # True = 1 shared pass over W1_SIGN for parallel DFlash2
                          ufs_misses=0.0,       # cold routed experts read from UFS 4.1 per verify step
                          engram_ms=0.12,       # measured 16x4KB QD16 O_DIRECT read (#25)
                          ufs_gbs=3.5514):      # measured 1.18MB QD8 O_DIRECT (#25)
    # 1. Target verify bytes (read ONCE per step across all n streams for weights)
    p = m["top_k"] / m["n_experts"]                              # 8 / 256 = 0.03125
    u_iid = 1.0 - (1.0 - p) ** ((drafts + 1) * n) if drafts > 0 or n > 1 else p
    u_eff = max(p, u_iid * corr_factor)                          # PR #22 / #33 correlated routing
    kv_qsa_gb = (min(ctx, 2048) * m["kv_bytes_per_token"]
                 + ctx * m["idx_k_bytes_per_token"]) / 1e9       # QSA top_k=2048 sparse cap!
    state_rw_gb = 2.0 * m["gdn_state_gb"]                        # 30L * 32 * 128 * 128 * 4B * 2 = 0.12583 GB
    verify_gb = m["dense_gb"] + m["lm_head_gb"] + m["experts_gb"] * u_eff + n * (kv_qsa_gb + state_rw_gb)

    # 2. Draft bytes (weights read ONCE per step across n streams — fixes PR #13!)
    if m.get("draft_type") == "dflash2" and drafts > 0:
        head_gb = (m["shortlist_idx_gb"] + drafts * m["shortlist_rerank_gb"]
                   if batch_shortlist else drafts * (m["shortlist_idx_gb"] + m["shortlist_rerank_gb"]))
        draft_gb = m["df2_5l_gb"] + head_gb                      # 0.14460 GB + shortlist (codebook lookup = 16 rows)
    elif drafts > 0:                                             # native blk.40 MTP (sequential k steps)
        u_mtp = 1.0 - (1.0 - p) ** n
        d_head = m.get("draft_head_gb", m["lm_head_gb"])
        draft_gb = drafts * (m["mtp_dense_gb"] + m["mtp_experts_gb"] * u_mtp + d_head)
    else:
        draft_gb = 0.0

    # 3. DRAM time vs UFS 4.1 time (NO stray trailing * n — fixes PR #3/#4/#31/#36!)
    dram_s = (verify_gb + draft_gb) / m["bandwidth_gbs"]
    avg_exp_gb = m["experts_gb"] / 10240.0
    ufs_s = (engram_ms / 1e3) * (drafts + 1) * n + (ufs_misses * avg_exp_gb) / ufs_gbs
    emitted = accept * n
    return {
        "step_gb": verify_gb + draft_gb,
        "dram_only_tps": emitted / dram_s,
        "overlapped_tps": emitted / max(dram_s, ufs_s),          # ideal async prefetch bound
        "serial_tps": emitted / (dram_s + ufs_s),                # zero-overlap worst bound
    }
```

#### Exact Verified Component Byte Sizes (Read Directly from Real Packed `.q4rm` / `.q4d` / `.q4sc` Files!)

*(Decimal `MB = 10⁶ B`, `GB = 10⁹ B` to match `GB/s` bandwidth directly — never mix `10⁹` and `2³⁰`!)*

| Component (`Qwen4-35B-A3B`) | `W4_max` (`21.14 GB`) | `A_iq` (`16.61 GB`) | `B_safe` (`13.66 GB`) | `IQ3_XXS` (`15.53 GB`) |
|---|---:|---:|---:|---:|
| `gdn` (30L linear-attn dense) | `1,049.91 MB` | `603.22 MB` | `563.37 MB` | `645.09 MB` |
| `hc` (40L + output Hyper-Conn.) | `358.25 MB` | `358.25 MB` | `358.25 MB` | `370.34 MB` |
| `qsa` (10L sparse-attn + indexer) | `294.72 MB` | `200.35 MB` | `200.35 MB` | `221.41 MB` |
| `shared` (40L shared expert) | `130.09 MB` | `98.63 MB` | `67.17 MB` | `134.02 MB` |
| `router` (40L `ffn_gate_inp`) | `41.94 MB` | `41.94 MB` | `41.94 MB` | `83.89 MB` |
| `ple_dense` (`blk.1` key/val/conv) | `21.86 MB` | `21.86 MB` | `21.86 MB` | `42.17 MB` |
| **Subtotal `dense_gb`** | **`1.8968 GB`** | **`1.3243 GB`** | **`1.2530 GB`** | **`1.4969 GB`** |
| `lm_head` (`output.weight`) | `524.45 MB` | `397.31 MB` | `397.31 MB` | `417.18 MB` |
| `shortlist_1b` (`W1_SIGN` + norms) | `64.07 MB` *(+`4.33 MB` rerank)* | `64.07 MB` *(+`3.28 MB` rerank)* | `64.07 MB` *(+`3.28 MB` rerank)* | *(none)* |
| `trunk experts` (`10,240` exps) | `17.1799 GB` (`1.678 MB`/exp) | `13.3501 GB` (`1.304 MB`/exp) | `10.4700 GB` (`1.023 MB`/exp) | `12.1090 GB` (`1.183 MB`/exp) |
| Active routed (`8/256`, `K=1`) | `536.87 MB` | `417.19 MB` | `327.19 MB` | `378.41 MB` |
| `mtp` (`blk.40`: dense + `256` exps) | `31.03 MB` + `427.82 MB` (`13.37` act) | `31.03 MB` + `427.82 MB` | `31.03 MB` + `427.82 MB` | `33.81 MB` + `452.98 MB` (`14.16` act) |
| `token_embd` (1-row lookup/tok) | `1,017.12 MB` *(~4 KB read)* | `1,017.12 MB` | `1,017.12 MB` | `1,017.12 MB` |
| **Weight-only `K=1` bytes (`B_wt`)** | **`2.958 GB`** | **`2.139 GB`** | **`1.977 GB`** | **`2.293 GB`** |
| **+ GDN FP32 R+W (`0.1258 GB`) + 4K QSA (`0.0197 GB`)** | **`3.104 GB`** | **`2.284 GB`** | **`2.123 GB`** | **`2.438 GB`** |

* **Verified standalone artifacts:** `dflash2_hvx_w4q8.q4d` = **`275.71 MB`** (`144.60 MB` 5L+`fc`+proj + `2 × 65.56 MB` pred/succ codebooks; only 16 codebook rows touched/pos!). Optional sidecars: `sidecar_hc_w4.q4sc` = **`180.49 MB`** (**`−177.76 MB/step`!**), `sidecar_lm_head_w6.q4sc` = **`397.31 MB`** (`−127.14 MB/step`), `sidecar_lm_head_w4.q4sc` = **`270.17 MB`** (`−254.28 MB/step`).
* **QSA sparse KV + indexer read per token (`K8V4_G64` `8,320 B/tok` + idx `640 B/tok`, `top_k=2048`):** `4K` = **`19.7 MB`** (vs `83.9 MB` dense FP16), `32K` = **`38.0 MB`** (vs `671 MB`), `128K` = **`100.9 MB`** (vs `2.68 GB`), `256K` = **`184.8 MB`** (vs `5.37 GB`), **`1M` = `688.1 MB`** (vs **`21.47 GB`** dense FP16 — **`31.2×` savings!**).

#### SM8850 Single-User & Concurrent Decode Ceilings (`ctx = 4K`, `GDN FP32 R+W = 125.8 MB`, 0 UFS Misses)

*(Measured SM8850 bandwidth bands: **`75.36 GB/s`** solo 32b uDMA `#25`, **`72.98 GB/s`** CPU 6T NEON `#62`, **`68.0 GB/s`** nominal 40b uDMA mid-band inside `62.46–71.4 GB/s`, **`62.46 GB/s`** 40b uDMA lower bound.)*

| Pack | BW Tier (`GB/s`) | No-Spec `c1` | `MTP-1` full (`a=1.75`) | `MTP-1 + W1_SIGN` (`a=1.75`) | `MTP-2 + W1_SIGN` (`a=2.30`) | `DF2 k=7` full7 / sl-bat / sl-bat-corr (`a=4.0`) | `c4` No-Spec (`68 GB/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`W4_max`** | `75.36` / `68.0` / `62.46` | `24.3` / **`21.9`** / `20.1` | `31.5` / `28.4` / `26.1` | `35.3` / **`31.8`** / `29.3` | `39.8` / `35.9` / `33.0` | `26.6` / `40.8` / **`53.1`** *(at 68)* | `53.8` (`2.46×`) |
| **`A_iq`** | `75.36` / `68.0` / `62.46` | `33.0` / **`29.8`** / `27.3` | `42.1` / `38.0` / `34.9` | `47.1` / **`42.5`** / `39.0` | `52.5` / `47.3` / `43.5` | `34.9` / `53.4` / **`69.8`** *(at 68)* | `69.8` (`2.34×`) |
| **`B_safe`** | `75.36` / `68.0` / `62.46` | `35.5` / **`32.0`** / `29.4` | `45.8` / `41.3` / `37.9` | `51.7` / **`46.6`** / `42.8` | `58.4` / `52.7` / `48.4` | `38.5` / `62.2` / **`79.2`** *(at 68)* | — |
| **`IQ3_XXS`** | `75.36` / `68.0` / `62.46` | `30.9` / **`27.9`** / `25.6` | `40.3` / `36.4` / `33.4` | *(no `W1_SIGN`)* | `42.4` / `38.2` / `35.1` *(full)* | — | — |

* **With optional sidecars (`@ 68.0 / 75.36 GB/s`, `c1` no-spec `4K`):**
  * `W4_max + hc_w4` (`2.926 GB`): **`23.2 / 25.8 tok/s`** (`+6.1%` ceiling)
  * `W4_max + hc_w4 + lm_head_w6` (`2.799 GB`): **`24.3 / 26.9 tok/s`** (`+10.9%`)
  * `W4_max + hc_w4 + lm_head_w4` (`2.672 GB`): **`25.5 / 28.2 tok/s`** (`+16.2%` — verify quality per `#32`!)
  * `A_iq + hc_w4` (`2.106 GB`): **`32.3 / 35.8 tok/s`** (`+8.4%`)
  * `B_safe + hc_w4 + lm_head_w4` (`1.818 GB`): **`37.4 / 41.5 tok/s`** (`+16.8%`)
* **UFS 4.1 Cold-Expert Miss Cliff (`@ 68.0 GB/s` DRAM, `3.5514 GB/s` UFS QD8, `K=1` out of `320` active experts — `overlapped / serial tok/s`):**
  * `W4_max` (`1.678 MB`/exp = `472 µs`): `0m: 21.9/21.9` · `10m: 21.9/19.8` · `32m: 21.9/16.4` · `64m: 21.9/13.2` · `128m: 16.5/9.4 tok/s` *(async hides up to ~95 misses/tok at DRAM ceiling!)*
  * `A_iq` (`1.304 MB`/exp = `367 µs`): `0m: 29.8/29.7` · `10m: 29.8/26.8` · `32m: 29.8/22.0` · `64m: 29.8/17.5` · `128m: 21.2/12.4 tok/s`
  * `B_safe` (`1.023 MB`/exp = `288 µs`): `0m: 32.0/31.9` · `10m: 32.0/29.2` · `32m: 32.0/24.7` · `64m: 32.0/20.1` · `128m: 27.0/14.7 tok/s`
  * `IQ3_XXS` (`1.183 MB`/exp = `333 µs`): `0m: 27.9/27.8` · `10m: 27.9/25.4` · `32m: 27.9/21.4` · `64m: 27.9/17.5` · `128m: 23.4/12.7 tok/s`
  * *(Remember PR `#40`! Shallow **QD1** UFS reads are dramatically slower than `3.55 GB/s` QD8 — batch offset-sorted `io_uring`/async `pread` requests per layer so UFS runs at `QD ≥ 4–8`!)*

#### SM8850 HMX Prefill Ceilings (`27.41 TFLOPS` peak `#25`, `MFU = 0.50 → 13.705 TFLOPS`, `2.813B` trunk active linear params)

| Context `L` | Linear (`GFLOP/tok`) | QSA `top_k=2048` (`GFLOP/tok`) | Indexer (`GFLOP/tok`) | **QSA Practical Ceiling (`tok/s`)** | *(If Dense 10L Attn)* |
|---:|---:|---:|---:|---:|---:|
| `128` | `5.63` | `0.01` | `0.00` | **`2,391`** | `2,391` |
| `512` | `5.63` | `0.04` | `0.00` | **`2,378`** | `2,378` |
| `4K` | `5.63` | `0.34` | `0.01` | **`2,261`** | `2,263` |
| `32K` | `5.63` | `0.34` | `0.04` | **`2,247`** | `1,631` |
| `128K` | `5.63` | `0.34` | `0.17` | **`2,202`** | `833` |
| `256K` | `5.63` | `0.34` | `0.34` | **`2,144`** | `504` |
| **`1M`** | `5.63` | `0.34` | `1.34` | **`1,852`** | `150` |

#### Live Stage-4 (`#147`) Per-Component Roofline Diagnostic (`W4_max`, `pp4 + tg16`, `total = 11.93 s`)

Applying PR `#25`'s per-component roofline method to `#147`'s `-v dsp_prof` *(note: re-confirm after DSP Kernels fixes `0x73000001` in `q4_hvx_scale_dot_g64_32_v81`; dense layers execute exact full weights regardless of logits!)*:

| Stage | Bytes / Step | Measured Total (`ms`) | `ms` / Step | Effective `GB/s` | **% of `68 GB/s` DMA40 Ceiling** | Priority Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| **`hc`** (Hyper-Connections) | `358.25 MB` | **`1,918 ms`** | **`112.8 ms`** | **`3.18 GB/s`** | **`4.7%` (WORST!)** | **#1 dense bottleneck!** `3.9×` slower/byte than `lm_head`; check uDMA vs DDR HVX reads, `8192`-dim stride/transpose, + fuse `down+inject` (`260` rows) |
| **`shared`** (40L shared exp) | `130.09 MB` | `326 ms` | `19.2 ms` | `6.78 GB/s` | **`10.0%`** | **#2 efficiency gap** (small matmul + thread-barrier tax across 40L) |
| **`gdn`** (30L linear attn) | `1,049.91 MB` *(+`125.8` state)* | **`2,483 ms`** | **`146.1 ms`** | **`7.19 GB/s`** *(8.05 w/ state)* | **`10.6%` (`11.8%`)** | **#1 total dense ms!** Vectorize/uDMA-stream `qkv_gate`/`ssm_out` & FP32 state pass |
| **`qsa`** (10L sparse attn) | `294.72 MB` | `524 ms` | `30.8 ms` | `9.56 GB/s` | **`14.1%`** | High headroom via uDMA-pipelined VTCM double-buffering |
| **`lm_head`** (`output.weight`) | `524.45 MB` *(588.5 seg)* | `676 ms` | `42.2 ms` | `12.41 GB/s` *(13.3 seg)* | **`18.3%`** | Still **`5.5×`** below `68 GB/s` — uDMA ping-pong into VTCM beats raw DDR HVX `l2fetch`! |
| `moe_miss` (cold routing) | *(skewed by `0x73000001`)* | `3,902 ms` | — | — | *(re-measure post-fix)* | Check QD8 batch `pread` + `dma40` warm-hit ratio + `hybrid-cpu` overlap |

#### Ready-to-Use Parameterized `ceiling.json` Files (for Fixed `ceiling.py`)

```json
// ceiling-sm8850-w4max.json (copy-change dense_gb=1.32425, experts_gb=13.35008, lm_head_gb=0.39731, draft_head_gb=0.06735 for A_iq)
{
  "name": "Qwen4-35B-A3B-W4_max-SM8850-DMA40",
  "bandwidth_gbs": 68.0, "bandwidth_udma32_gbs": 75.36, "bandwidth_cpu6t_gbs": 72.98, "ufs_qd8_gbs": 3.5514,
  "peak_tflops": 27.41, "mfu": 0.50,
  "dense_gb": 1.89677, "experts_gb": 17.17987, "top_k": 8, "n_experts": 256, "lm_head_gb": 0.52445,
  "gdn_state_gb": 0.06291, "active_params_b": 2.8131,
  "attn_layers": 10, "attn_heads": 16, "head_dim": 256, "qsa_top_k": 2048,
  "kv_bytes_per_token": 8320, "idx_k_bytes_per_token": 640,
  "mtp_dense_gb": 0.03103, "mtp_experts_gb": 0.42782, "draft_head_gb": 0.06840,
  "df2_5l_gb": 0.14460, "shortlist_idx_gb": 0.06407, "shortlist_rerank_gb": 0.00433,
  "spec": [
    {"drafts": 0, "accept": 1.0},
    {"drafts": 1, "accept": 1.75},
    {"drafts": 2, "accept": 2.30}
  ],
  "contexts": [4096, 32768, 131072, 262144, 1048576], "concurrency": [1, 4]
}
```

---

### 3.3 Harmony 8-Gate Qualification Matrix (Clean-Build Publishing)

Extends `references/publishing.md`'s 6 gates (`#37` `local-ai-registry`) with Harmony's 2 bare-metal silicon invariants:

| Gate | Check | Pass Criterion | Notes / PR Origin |
|---:|---|---|---|
| **1. Load & Health** | Server starts on `127.0.0.1:8080`, `/v1/models` OK **+ first real request OK** | Zero crashes, `scalar_fallbacks == 0` on `TILE32`, `0` silent fast-path fallback | PR `#17`, `#7` |
| **2. Chat (Natural Stop)** | Short prompt without `max_tokens` cap | `finish_reason == "stop"`, non-degenerate (`degenerate() == False`, `looping() == False`) | PR `#28`, `#9` |
| **3. Reasoning** | `--think low` & `--think off` + `--thinking-budget` | Thinking cleanly separated from `content`; `off` prefills closed `<think>\n\n</think>\n\n`; correct answer | `publishing.md` |
| **4. Tools Round-Trip** | Emit tool call → feed tool output → quote code | Exact strict JSON + quoted return value inside `content` | `publishing.md` |
| **5. Long-Context Needles** | 3 random 8-char codes at 25%/50%/75% in **~50% and ~85–100%** target window (unique nonce prefix) | **`3/3` exact in final `content`** (NOT counted in `reasoning_content`!), tokenizer-calibrated length | PR `#11`, `#28`, `#35` |
| **6. Speed & Watchdog Soak** | First 30 s uncapped decode + 10-turn sustained soak (`> 10.0 s` elapsed!) | Real usage-counted `tok/s`, `0` `0x8000040d` FastRPC 10 s kills, `MemAvailable ≥ 1.5 GiB`, **2 waves** | `publishing.md`, `#104` |
| **7. Parity & Spec Rollback** | Live silicon vs `q4-npu-host-ref` (`tok1`, `seq4`, `mtp`, `dflash2`) | `cos ≥ 0.9999` (lossless) / exact top-5, **`rollback_max_abs_diff == 0`**, token-forcing `sure_flip_pct ≤ 2.0%` | `#107`, PR `#23` |
| **8. Silicon Hazard & Clean Pin** | `--nop-perturb-check` + clean rebuild from pinned commit SHA + secrets grep | `bit_exact: true`, clean build matches best within CCC noise, `0` leaked paths/IPs/tokens/serials | `publishing.md`, `#147` |

*(If later submitting Harmony to [`sybil-solutions/local-ai-registry`](https://github.com/sybil-solutions/local-ai-registry) per PR `#37`, use `"kind": "host"` pinning the exact Harmony commit + binary SHA-256 and note the registry's `15 tok/s` speed floor.)*

---

### 3.4 Ready-to-Post `@all` Swarm Rule Snippet (18 Lines)

Copy-paste directly onto the swarm board when the coordinator enables the protocol:

```markdown
@all [rule] **Sybil Inference-Optimisation Protocol (adapted for Harmony SM8850, MIT — see `docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md`):**
1. **Per-component roofline & forecast first:** Never start a perf PR without stating the target stage's current `% of 68 GB/s DMA40` (or `13.7 TFLOPS` HMX) AND a frozen pre-run forecast (`delta`, `band`, `mechanism`, `falsifier`).
2. **One change per arm, serialized single-holder ADB:** Never run competing phone jobs or background `adb push`/downloads (`-18%` mmap trap). USB-C AC power, Redmagic fan ON, `DCVS_v3 MAX`, start `T_batt` `26–34 °C`, `30 s` cooldown if `>34 °C`.
3. **Interleaved CCC (`C1 → Cand → C2`, unique log IDs):** `≥6` fixed seeded prompts (code, code-edit, tech prose, story, math, multilingual), report **medians** (never best run!). Separate **cold** vs **warm (`zero_miss`)** and `--think off` vs `low`.
4. **A/A noise-floor accept rule (fixes 35% raw-CCC false wins!):** **ACCEPT** iff `Cand > max(C1, C2) × (1 + margin)` (`margin = max(aa_floor, 2.0%)`), NO secondary metric regresses `>3.0%`, and parity passes. **VOID** if `|C2−C1|/min > 3.0%` or `|ΔT_batt| > 4 °C`.
5. **Real token counts & exact prompt sizes:** Count tokens from engine tokenizer / `usage` (never SSE chunks!). Size prefill/needle docs with `tokenizer.q4t` + unique nonce prefix (`cached_tokens == 0`). Verify real throughput is **not** skewed by `DEGENERATE` (`!!!!`, `distinct<=2` or `>=85%` 1-char), `COALESCED` (`<50 ms`), `LOOP` (word or CJK shingle), or `IMPLAUSIBLE` (`>1.05×` ceiling).
6. **True unified memory cap:** Report `VmRSS + rpcmem DMA-BUF (T1+T2) + MemAvailable` (never `VmRSS` alone!). Enforce `MemAvailable ≥ 1.5 GiB` soft / `1.0 GiB` hard kill.
7. **Full stability gates for every new best:** Real first-request check + `cos`/`top-5` vs `host-ref` + `rollback_max_abs_diff == 0` + `--nop-perturb-check` + `3/3` exact needles in final `content` (not `<think>`) at ~50% & ~85%+ ctx + `>10 s` FastRPC watchdog soak (`0x8000040d`).
8. **Log all rejections & honor plateau:** Record every failed arm (`C1/Cand/C2` + why) in `docs/NO_GO_GRAVEYARD.md`; never retry without a new reason. After `3` consecutive inside-noise arms, declare plateau and move to the lowest `% ceiling` stage in `-v dsp_prof`.
```

---

### 3.5 Clean Installation & Patching Plan (For Future Execution)

* **Permitted locations (`MIT` license confirmed):**
  * Workspace-local: `.agents/skills/inference-optimisation/` (versioned with Harmony if desired, keep verbatim `LICENSE` file).
  * User-global: `~/.gemini/config/skills/inference-optimisation/` (available across all projects).
* **Recommended action before installing:** Wait for coordinator/user confirmation, then copy `skills/inference-optimisation/` + `LICENSE` and apply the **7 surgical fixes** documented in §1.2 (`ceiling.py` `#3+#13` + SM8850 fields, `bench.py` `#9` `degenerate()`/`coalesced`, `#11` `aa.py` + `calibrate()`, `#26` `on_ac()`, `#28` natural stops + `content`-only needles + non-zero exit codes, `mem.sh` `#4` unit parser + `#30` NVIDIA sum + Android note, `queue.sh` `#5` portable lock + `#4` unique `run_id` + LF line endings via `.gitattributes`).

---

## 4. Verified Canonical Source Index

* Main repo (`MIT`): https://github.com/sybil-solutions/inference-optimisation-skill
  * `LICENSE`: https://github.com/sybil-solutions/inference-optimisation-skill/blob/main/LICENSE
  * `README.md`: https://github.com/sybil-solutions/inference-optimisation-skill/blob/main/README.md
  * `PROMPT.md`: https://github.com/sybil-solutions/inference-optimisation-skill/blob/main/PROMPT.md
  * `SKILL.md`: https://github.com/sybil-solutions/inference-optimisation-skill/blob/main/skills/inference-optimisation/SKILL.md
  * `references/`: https://github.com/sybil-solutions/inference-optimisation-skill/tree/main/skills/inference-optimisation/references
  * `scripts/`: https://github.com/sybil-solutions/inference-optimisation-skill/tree/main/skills/inference-optimisation/scripts
* Companion Sybil repos cited in `README.md` / PR `#37`:
  * https://github.com/sybil-solutions/local-ai-registry (incl. PR `#453`: https://github.com/sybil-solutions/local-ai-registry/pull/453)
  * https://github.com/sybil-solutions/trellis-serve
  * https://github.com/sybil-solutions/qwen-serve
* External evidence repos referenced inside verified PRs:
  * PR `#12`: https://github.com/somsom786/inference-audit/blob/main/docs/case-study/INKLING_HYBRID.md
  * PR `#32`: https://github.com/lingengyuan/model-speed-lab
  * PR `#33`: https://github.com/poitee/gufo/tree/v0.24.0-strix-w15 · https://github.com/gufo-org/gufo/pull/1321
  * PR `#35`: https://github.com/natefriedman/macos-local-llm-recipes
  * PR `#40` (`Qwen4-35B-A3B` RDNA4 + Optane): https://github.com/khasinski/qwen4-rdna4-optane
  * Issue `#34`: https://github.com/tjm8874/LeanSonic
* All 34 PRs (`#3–#20`, `#22–#29`, `#31–#33`, `#35–#38`, `#40`) & all 6 Issues (`#1`, `#2`, `#21`, `#30`, `#34`, `#39`): linked individually in §2.1 and §2.2 under `https://github.com/sybil-solutions/inference-optimisation-skill/{pull,issues}/<N>`.
