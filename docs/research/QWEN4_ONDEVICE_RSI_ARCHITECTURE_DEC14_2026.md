<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Harmony Contributors
-->

# On-Device Verifiable `ACE/GEPA RSI` + `Q4PC` Prefix Cache + Local Sandbox Architecture for `Qwen4-35B-A3B` on Harmony (`SM8850` / Android 16)

**Date:** December 14, 2026  
**Scope:** Zero-weight-RAM (`+0 B`) Recursive Self-Improvement (`R3_base_rsi` / `R3_swift_rsi`) architecture integrating (1) proven `ACE/GEPA` evolving playbooks + verifiable sandbox & `DeepConf` test-time scaling, (2) Harmony's live-verified `BS-S1` `Q4PC` whole-state prefix cache (`434.6 tok/s` warm disk, `< 80 ms` in-RAM `--serve` LRU), (3) privilege-separated local execution sandboxes in **Hermes APK / Termux** over `http://127.0.0.1:8080/v1`, (4) mobile latency & thermal budgeting (`5–30 s/problem` on Redmagic 11 Pro `SM8850`), and (5) a locked zero-leakage **`Qwen4-35B-A3B` End-to-End Accuracy Benchmark Protocol**.

---

## 1. Ground-Truth Empirical Baseline (`R3_base_rsi`) & 2025–2026 Literature Synthesis

### 1.1 Proven Zero-Leakage `R3_base_rsi` Results (`diamond_eval_summary_v2`, `N_test = 60`, `68` Paired Trials)
Direct inspection of our prior locked 5-arm Dual-V100 benchmark (`Qwen3.8-27B-V100-FP6-Diamond`, `strat60`, `seed=2026`, `split_manifest_sha256: e84aaaad54e14001...`, **`0.00%` non-rubric 8-gram overlap** between `dev`, evolved playbooks, and blind `test`) establishes **four hard empirical laws** that directly govern Harmony's mobile RSI design:

| Arm (`strat60`, `N=60` / `68` trials) | Coding (`n=15`) | Nat. Sci. (`n=15`) | Math (`n=15`) | Hard Reason. (`n=15`) | 4-Domain Macro [95% CI] | Δ vs `R0` (`p_boot` / flips) | Mean Rollouts | Mean `<think>` Tok | Trunc % | Dual-V100 Wall (`s/prob`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`R0`:** `T=1` Base + `DFlash2` | `60.00%` | `26.67%` | `68.89%` | `40.00%` | **`48.89%`** `[37.2, 60.6]` | baseline | `1.00` | `1,376` | `36.7%` | `5.57 s` |
| **`R0_cm`:** `T=1` (`2×`) + `DFlash2` | `60.00%` | `26.67%` | `68.89%` | `60.00%` | **`53.89%`** `[42.2, 65.6]` | `+5.00 pp` (`p=0.0688`, `+3/-0`) | `2.00` | `2,761` | `33.3%` | `11.34 s` |
| **`R1`:** `T=2` Closed-Gate Loop | `66.67%` | `26.67%` | `66.67%` | `46.67%` | **`51.67%`** `[40.0, 63.3]` | `+2.78 pp` (`p=0.4626`, `+3/-2`) | `1.00` | `1,355` | `35.0%` | `16.05 s` |
| **`R2`:** `T=2` Loop + `LoopCD` (`ω=0.25`) | `60.00%` | **`40.00%`** | `66.67%` | `53.33%` | **`55.00%`** `[43.3, 66.7]` | `+6.11 pp` (`p=0.0334`, `+4/-1`) | `1.00` | **`1,301`** | `30.0%` | `15.46 s` |
| **`R3_base_rsi`:** `T=1` + `ACE/GEPA` + Verifier | **`66.67%`** | `33.33%` | `66.67%` | **`66.67%`** | **`58.33%`** `[46.7, 70.0]` | **`+9.44 pp`** (`p=0.0034`, **`+6/-1`**; bin `+6/-0` `p=0.0313`) | `2.58` | `3,663` | **`28.3%`** | **`14.89 s`** |

**Four Critical Structural Takeaways from `eval_summary.json` (`rsi_evolution` & `key_contrasts`):**
1. **Zero-Weight-RAM Pareto Dominance:** `R3_base_rsi` delivered **`+9.44 pp` macro accuracy** (`+26.67 pp` on Hard Reasoning: `40.0% → 66.67%`, `+4/-0` flips, trunc `33.3% → 13.3%`!) with **`+0 B` weight RAM**, beating both compute-matched `R0_cm` (`+4.44 pp`) AND `T=2 + LoopCD` (`+3.33 pp` at lower wall time!).
2. **GEPA Anti-Overfitting Keeps Playbooks Ultra-Lean (`0–5` Rules, `<= 83` Tokens):** On `dev` (`n=24`), GEPA rejected bloated rules on Coding and Hard Reasoning (`rule_count = 0`, SHA-256 `e3b0c442...`) and retained only **`5` rules / `83` tokens** on Science+Math (`dev_acc: 33.34% → 41.67%`, `0.00%` 8-gram test overlap). Ultra-short playbooks (`<= 150` tok) cost `< 1.7 s` once cold and **`0.00 s` amortized** under `Q4PC`!
3. **Execution Verifier Early-Exit Slashes Cost (`1.33` Rollouts on Coding!):** On Coding (`HumanEval+` + `LiveCodeBench v6`), sandbox verification stopped immediately on Rollout 1 whenever unit tests passed — averaging only **`1.33` rollouts** and finishing **`19%` FASTER** than blind `2×` `R0_cm` (`10.53 s` vs `12.93 s`) while scoring **`+6.67 pp` higher** (`66.67%` vs `60.00%`)!
4. **Truncation (`36.7%` in `R0`) Is a Primary Error Mode on Reasoning Benchmarks:** On `R0`, `3/3` GPQA-Diamond items hit the `3,072`-tok cap (`0.0` stop-only score); `R3_base_rsi` cut overall truncation to `28.3%` (`13.3%` on Hard Reasoning). On mobile `Qwen4-35B-A3B`, pairing `R3` with **`Swift-Qwen4`** (`-54.2%` thinking tokens!) directly attacks both truncation AND mobile decode latency simultaneously!

### 1.2 2025–2026 Primary-Source Literature Alignment
Six peer-reviewed / arXiv frameworks anchor our on-device design (all language-space / zero-weight-update):

| Framework (Source) | Core Mechanism | Direct Role in Harmony On-Device RSI |
|---|---|---|
| **ACE** (*Agentic Context Engineering*, [arXiv:2510.04618](https://arxiv.org/abs/2510.04618)) | Modular `Generator → Reflector → Curator` delta updates to structured playbooks (prevents brevity bias & context collapse) | Offline + local session playbook curation stored as tiny UTF-8 JSON/YAML rules (`<= 150–300` tok) in Hermes/Termux! |
| **GEPA** (*Reflective Prompt Evolution*, [arXiv:2507.19457](https://arxiv.org/abs/2507.19457)) | Natural-language trajectory diagnosis + Pareto-frontier candidate selection (`35×` more sample-efficient than GRPO) | Strict `dev`-only playbook selection gate (`rule_count` stays `0` unless `dev` accuracy strictly rises without length bloat!). |
| **DeepConf** (*Deep Think with Confidence*, [arXiv:2508.15260](https://arxiv.org/abs/2508.15260)) | Uses per-token / bottom-window mean log-probability (`tau_high = -0.35`) to early-stop confident rollouts and weight votes | Cuts non-executable Reasoning/Science rollouts from blind `3.0` → **`~1.5–1.7`** (`-45%` mobile Joules & wall time!). |
| **$S^*$** (*Test-Time Scaling for Code Generation*, [arXiv:2502.14382](https://arxiv.org/abs/2502.14382)) | Hybrid parallel candidates + execution-feedback iterative debugging + adaptive differentiating input synthesis | Exact coding loop inside Hermes/Termux sandbox (`Rollout 1 → run pytest/cc → repair on stderr → select via synthesized edge cases`). |
| **DiffCodeGen** (*Differential Test-Time Scaling*, [arXiv:2605.20473](https://arxiv.org/abs/2605.20473)) | Coverage-guided fuzzing + behavioral clustering when no public unit tests exist | Handles real user coding prompts without provided test suites inside Termux Python/C11 sandbox! |
| **SETS** (*Self-Enhanced Test-Time Scaling*, [arXiv:2501.19306](https://arxiv.org/abs/2501.19306)) | Combines parallel diversity + sequential self-verification / self-correction under a fixed token budget | Governs mobile `5–30 s` budget allocation across Rollout 1 (greedy/low-T) vs Rollout 2 (error-grounded repair) vs Rollout 3 (tie-break). |

---

## 2. Clean Zero-Weight-RAM Architecture on Harmony (`SM8850` / Android 16)

### 2.1 Privilege-Separated System Topology (Zero Extra Play Store Permissions!)
Harmony's Google Play Store APK (`com.harmony.qwen4`) **MUST NEVER** request dangerous shell execution, `MANAGE_EXTERNAL_STORAGE`, or arbitrary subprocess permissions. Instead, Harmony cleanly separates **trusted inference (`:engine` on `127.0.0.1:8080/v1`)** from **untrusted code/math verification (Hermes APK / Termux sandbox)**:

```mermaid
flowchart LR
    subgraph PLAY["Harmony Play APK (com.harmony.qwen4, ZERO shell perms!)"]
        HTTP["http_server.c<br/>127.0.0.1:8080/v1/chat/completions<br/>+ reasoning_effort + seed + logprobs"]
        Q4PC["BS-S1 Q4PC Prefix Cache<br/>In-RAM LRU (2-4 slots, <80 ms restore)<br/>+ Disk <noBackup>/prefix_cache (435 tok/s)"]
        NPU["Hexagon v81/v79 NPU + Adreno 840 Vulkan<br/>Qwen4-35B-A3B + Swift .q4sc (+0 B RAM)<br/>+ DFlash2 (25-28 tok/s) + SAM"]
        HTTP <--> Q4PC
        Q4PC <--> NPU
    end

    subgraph SANDBOX["Hermes Agent APK / Termux (Local Verifiable Sandbox)"]
        ORCH["RSI Orchestrator (Python)<br/>ACE/GEPA Playbook Store (<=150 tok/domain)<br/>DeepConf Early-Stop + S*/SETS Router"]
        EXEC["Isolated Local Verifiers (timeout 2-5s, ulimit)<br/>1. Python/pytest/DiffCodeGen fuzzer<br/>2. clang/gcc C11 + ASan/UBSan<br/>3. SymPy / numerical math checker<br/>4. JSON Schema / Tool-Call AST validator"]
        ORCH <--> EXEC
    end

    ORCH -->|"POST /v1/chat/completions (Bearer key)<br/>Shared prefix: [sys + playbook + problem]"| HTTP
    HTTP -->|"SSE stream + token logprobs"| ORCH
```

**Why This Split Is Production-Grade on Android 16:**
- **Play Store Compliance:** Harmony APK retains its minimal permission manifest (`INTERNET`, `FOREGROUND_SERVICE_SPECIAL_USE`, `WAKE_LOCK`) and `5` public NDK `DT_NEEDED` libraries — `0` shell binaries, `0` compiler bundles, `0` SELinux violations.
- **Zero Weight RAM Overhead (`+0 B`):** Playbooks are `~83–150` tokens (`< 1 KiB` UTF-8 text), and Hermes/Termux executes transient Python/SymPy/C11 checks in `< 40 MiB` outside `:engine`'s locked `rpcmem` heap.
- **Hard Sandbox Isolation (inside Termux / Hermes):** Every candidate execution runs in an isolated tmpdir with `RLIMIT_CPU=3s`, `RLIMIT_AS=256 MiB`, `RLIMIT_FSIZE=4 MiB`, `RLIMIT_NPROC=8`, stripped env, and no network sockets (Python `resource.setrlimit` + `subprocess.run(..., timeout=3.0)`).

### 2.2 Two-Tier `BS-S1` `Q4PC` Prefix Caching for Multi-Rollout RSI (`< 80 ms` Rollout Restore!)
Live silicon testing (`#630`, `arm28a_k128_v81.so`) proved `BS-S1` (`Q4_OP_SYNC_STATE=15` + `Q4IX` v1 + `DFlash2`) achieves **`434.6 tok/s` warm disk restore (`1.05 s` for `457` tok, `77 MB`, `0-byte diff`)** with **`DFlash2` `AL=3.37` preserved identically**. For multi-rollout RSI (`K = 1..3` rollouts per problem), adding a **2-slot In-RAM `--serve` Prefix LRU** (`154 MiB` host RAM, `0` disk I/O, `0` SHA-256 disk re-read!) on top of disk `Q4PC` creates a **two-level cache hierarchy**:

| Prefix Layer | Cached Token Span | Backing Tier | Restore Time (`SM8850`) | Amortized Prefill Savings |
|---|---|---|---|---|
| **L0 — Domain Playbook Anchor** | `[System Prompt + ACE/GEPA Domain Playbook (<= 150 tok)]` | Disk `Q4PC` + pinned L1 RAM slot 0 (`77 MB`) | **`~40–80 ms`** (`1` `Q4_OP_SYNC_STATE(dir=1)` + `memcpy`) | Eliminates system + playbook prefill on **100%** of problems (`0` cold playbook tax!). |
| **L1 — Active Problem Anchor** | `[System + Playbook + Current User Problem + pre-<think>]` | In-RAM LRU slot 1 (`77 MB`, overwritten per problem) | **`~50–80 ms`** (`< 0.1 s`!) | Rollouts 2 & 3 skip **100%** of problem prefill (`200–2,000` tok -> saves **`2.2–22 s`** per extra rollout!). |
| **L2 — Repair Turn Anchor** | `[Problem + Rollout 1 Code + Sandbox Traceback]` (interior `pre-<think>`!) | Automatic `Q4_PC_ANCHOR_PRE_THINK` (`prefix_cache.c:119`) | **`~60–90 ms`** + tiny delta (`~80` tok traceback = `0.9 s`) | Sequential `S*` debugging reuses the entire code context without recomputing from token 0! |

### 2.3 Minimal Engine Delta Required for Full `DeepConf` Support (`~35` LOC in `src/http_server.c`)
Inspection of `src/http_server.c` shows Harmony ALREADY supports `POST /v1/chat/completions`, `reasoning_effort` (`none|off|low|medium|high|xhigh`), `temperature`, `top_p`, `top_k`, `seed`, and `max_completion_tokens` — meaning **executable Coding & Math Sandbox RSI works DAY-0 with `0` engine changes**!
To unlock **`DeepConf` (`tau_high = -0.35`, [arXiv:2508.15260](https://arxiv.org/abs/2508.15260))** for non-executable Reasoning/Science domains:
1. Expose OpenAI-standard **`"logprobs": true`** (and optional `"top_logprobs": 1..5`) in `src/http_server.c` (`~35` LOC): emit the chosen token's exact `log(p_chosen)` computed inside `sampler.c` (plus optional `top_logprobs` for bottom-10% group-confidence calculation $C_i = -\frac{1}{k}\sum_{j=1}^{k} \log p_j$!) in SSE deltas and final JSON (`0` overhead when `"logprobs": false`).
2. Add a **`2`-slot In-RAM `Q4PC` hot cache** (`~80` LOC in `src/prefix_cache.c`, opt-in `--serve-ram-pc-slots 2`, `<= 160 MiB`, disabled automatically when `mem_avail < 2.5 GiB` or thermal `>= 2`) so multi-rollout RSI avoids `77 MB` UFS write/read churn between Rollout 1 and Rollout 2!

---

## 3. Composition & Mobile Wall-Clock / Thermal Budgets (`SM8850`, `5–30 s/problem`)

### 3.1 Critical Rule #1/Rule #2 Insight: Why Desktop RSI Budgets Break Mobile — And How `Swift + Q4PC` Solves It
On a `305 tok/s` Dual-V100 server, un-Swifted `R3_base_rsi` (`4,330` tokens across `2.58` rollouts) took `14.89 s`. On a **`25 tok/s` smartphone**, copying that exact `1,376`-tok thinking budget blindly takes **`172.2 s` (`1,119 J`!)** — failing the mobile `5–30 s` UX & thermal bar by `6×`!

Composing **`T=1 + RSI`** with **`Swift-Qwen4` (`--dense-overlay`, `-54.2%` thinking tokens, `+7 pp` coding, live-verified `#630`!)** + **`reasoning_effort=low/medium`** + **`BS-S1` `Q4PC` in-RAM LRU (`0.08 s`)** + **`DFlash2` (`25–28 tok/s` zm) + `SAM` (`sam_skip_df2`)** collapses mobile RSI squarely inside **`14–27 s/problem`**:

| Mobile Operating Mode (`SM8850`, `200`-tok problem + `83`-tok playbook, `Q4PC` L0/L1 ON) | Mean `<think>` + Ans / Rollout | Mean Rollouts | Decode `tok/s` (`DFlash2`) | Prefill (`Q4PC` ON) | Decode + Sandbox | **Total Wall (`s/prob`)** | **Energy (`J/prob`)** | `5–30 s` Mobile Bar |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1. Fast Interactive (`Swift`, `effort=low`, `1r`)** | `180 + 140` | `1.00` | `26.5` | `2.30 s` | `12.1 s` | **`14.4 s`** | **`89 J`** | **PASS** (chat default) |
| **2. Code RSI (`Swift` + Sandbox + `SAM`, `effort=low`)** | `220 + 160` | `1.33` | `28.0` | `2.33 s` | `18.3 s` | **`20.6 s`** | **`132 J`** | **PASS** (`+6.7 pp` coding!) |
| **3. Reasoning RSI (`Swift` + `DeepConf`, `effort=med`)** | `300 + 100` | `1.60` | `26.5` | `2.35 s` | `24.2 s` | **`26.5 s`** | **`172 J`** | **PASS** (`+9–26 pp` reasoning!) |
| **4. Compute-Matched `R0_cm` (`Swift`, `2r` blind)** | `300 + 120` | `2.00` | `26.5` | `2.38 s` | `31.8 s` | `34.1 s` | `222 J` | Over (`+29%` slower than #3!) |
| **5. Recurrent Loop `T=2 + LoopCD` (`.q4lp`, `Swift`)** | `300 + 120` | `1.00` | `~13.2`* | `4.52 s` | `31.8 s` | `36.3 s` | `283 J` | Over (`+37%` slower, `+65%` J!) |
| **6. Deep Competition (`Swift` + RSI `k<=3`, `effort=high`)** | `630 + 220` | `1.85` | `26.5` | `2.37 s` | `59.5 s` | `61.9 s` | `402 J` | Opt-in Deep / Plugged-in |
| *7. Naive Base RSI (No `Swift`, No budget, `2.58r`)* | *`1,376 + 262`* | *`2.58`* | *`25.0`* | *`2.98 s`* | *`169.2 s`* | *`172.2 s`* | *`1,119 J`* | **REJECTED for mobile UX** |

*\*Note on `.q4lp` (`T=2 + LoopCD`): Running `2` passes over core layers halves effective decode speed (`~2×` verify step cost + `2×` prefill on core layers, `~7.8 W` sustained) AND only warrants inclusion if a `Qwen4-35B-A3B` loop checkpoint passes the **`> 3%` open-gate audit** (`mean |tanh(g_state)| > 0.03`, audited in `#631`). Even if open-gate, `T=1 + Swift + Verifiable RSI` beats `T=2` on both mobile wall time (`20.6–26.5 s` vs `36.3 s`) and energy (`132–172 J` vs `283 J`) while adding **`+0 B` weight RAM**!*

### 3.2 Domain-Adaptive Mobile RSI Policy & Thermal Governor
- **Executable Domains (Coding / Shell / Symbolic Math / JSON Tools):** Rollout 1 runs greedy `T=0.0` (`Swift`, `effort=low/med`) → execute local sandbox (`pytest` / `clang -fsanitize=address,undefined` / `sympy` / JSON schema). **If PASS → return immediately (`1.0` rollout, `~14 s`!)**. If FAIL → restore `Q4PC` L1/L2 checkpoint (`< 80 ms`), append concise `<= 120`-tok stderr/failing assertion (`S*` sequential repair, `T=0.4`), re-verify (max `3` rollouts; `SAM` `sam_skip_df2` accelerates unchanged code boilerplate to `35–60 tok/s`!).
- **Non-Executable Reasoning / Science:** Rollout 1 runs `T=0.0` (`Swift`, `effort=med`) with `"logprobs": true`. Compute `DeepConf` bottom-10% group confidence $C_{\text{min}}$; if $C_{\text{min}} \ge \tau_{\text{high}}$ (`-0.35`, calibrated on `dev`!), **stop immediately (`1.0` rollout!)**. Otherwise restore `Q4PC` L1 (`< 80 ms`), sample Rollouts `2..3` (`T=0.6, top_p=0.95, top_k=20`, fixed seeds), and choose the confidence-weighted majority answer!
- **Thermal Shedding Integration:** Hook directly into `HarmonyEngineService` thermal telemetry (`GET /v1/models` or telemetry JSON): at Android thermal status `>= 2` (`MODERATE`), automatically cap `max_rollouts = 1` (pure `Swift` `T=1` fast mode) so the phone NEVER throttles mid-session!

---

## 4. Locked Zero-Leakage `Qwen4-35B-A3B` End-to-End Accuracy Benchmark Protocol

Once the final `Qwen4-35B-A3B` 4-code `AlphaCentauri` + `Swift` checkpoint is locked, run this deterministic two-tier protocol (`Tier 1: strat60` rapid paired mobile ablation; `Tier 2: qwen4_release_suite` full public benchmarks):

### 4.1 Benchmark Composition & Deterministic Verifiers

| Domain | Tier-1 `strat60` (`N_dev=24` / `N_test=60`, Direct Continuity) | Tier-2 Release Suite (`N=1,292` Items) | Primary Decoding & Scoring Verifier | `max_tokens` (`Base` / `Swift`) |
|---|---|---|---|---|
| **Coding** | `10` HumanEval+ + `5` LiveCodeBench v6 (`dev`: `4` MBPP+ + `2` LCB) | **HumanEval+ (`164`)** + **LiveCodeBench v6 (`175`)** | Greedy `T=0.0`; strict `pass@1` in isolated Python/C11 sandbox (`timeout=5s`, stop-only!) | `2048/4096` (`1536/3072` Swift) |
| **Mathematics** | `11` MATH-500 + `4` AIME 2025 `avg@3` (`dev`: `6` MATH-500) | **MATH-500 (`500`)** + **AIME 2025/2026 (`30`, `avg@4`)** | Greedy `T=0.0` (MATH-500); `T=0.6, top_p=0.95, top_k=20` seeds `2026..2029` (AIME); SymPy canonical equivalence | `2048/4096` (`1536/3072` Swift) |
| **Natural Science** | `12` SuperGPQA Hard (`4P/4C/4B`) + `3` GPQA-Diamond (`1P/1C/1B`) | **GPQA-Diamond (`198`)** | Greedy `T=0.0`; exact MCQ letter extraction after `</think>` (stop-only) | `3072` (`2048` Swift) |
| **Hard Reasoning** | `11` MMLU-Pro + `4` LiveBench Reasoning (`dev`: `5` MMLU-Pro + `1` LB) | **MMLU-Pro Stratified (`400`, 14 subjects)** | Greedy `T=0.0`; exact answer extraction after `</think>` (stop-only) | `2048` (`1536` Swift) |
| **Agentic Tool Use** *(New Qwen4 Domain!)* | `dev`: `6` / `test`: `15` BFCL v4 (`strat75` optional 5th domain) | **BFCL v4 (`200`: simple, multiple, multi-turn, irrelevance)** | Greedy `T=0.0`; official BFCL AST + execution state checker over Harmony `/v1/chat/completions` native `<tool_call>` parser | `1024` (`1024` Swift) |

### 4.2 Controlled 6-Arm Experimental Matrix & Anti-Leakage Contracts
1. **Six Controlled Arms (Same Hardware, Same Tokenizer, Same `Q4PC` Harness):**
   - `A0` (**BF16 Teacher / Reference**, server GPU): Ground-truth ceiling for quantization retention audit (`Δ` vs BF16!).
   - `R0` (**Harmony Base `T=1` + `DFlash2`**): Mobile flagship baseline (`V4_fitq_10g_ac.q4rm`, `reasoning_effort=high`).
   - `R0_swift` (**Harmony + `Swift` `.q4sc` `T=1` + `DFlash2`**): Isolates `Swift` thinking-token compression & coding lift (`+0 B` RAM).
   - `R0_cm` (**Compute-Matched `Swift` `T=1` `2×` blind majority vote**): Hard equal-compute baseline (`RSI` MUST beat `R0_cm` at equal or lower wall time!).
   - `R3_swift_rsi` (**Harmony + `Swift` + `ACE/GEPA` Playbook + Sandbox/`DeepConf` + `Q4PC`**): Primary mobile RSI candidate (`effort=med` mobile-budgeted + `effort=high` deep curve).
   - `R2_loop` *(Conditional — ONLY if `#631` open-gate audit passes `mean |tanh(g_state)| > 3%`!)*: `.q4lp` `T=2 + LoopCD` (`ω=0.25`) vs `R3_swift_rsi`.
2. **Six Mandatory Zero-Leakage & Statistical Rigor Rules:**
   - **L1 (Cryptographic Split Lock):** Publish SHA-256 of `dev_ids`, `test_ids`, `dev_content`, `test_content`, and every domain playbook (`playbook_sha256`) BEFORE touching blind `test`.
   - **L2 (`0.00%` 8-Gram Overlap Gate):** Automated pre-eval script asserts `0` shared non-rubric 8-grams between (a) `dev` & `test`, (b) evolved playbooks & `test`, and (c) quantization calibration sets (`hout`/`fitq distill`) & `test`.
   - **L3 (Strict Stop-Only Grading):** Any response hitting `max_tokens` without closing `</think>` receives `0.0`; report exact `trunc_pct` per domain and per arm.
   - **L4 (Paired Statistical Inference):** Report **`10,000`-resample paired macro bootstrap `95% CI` & `p_boot`** + **exact two-sided McNemar (`+W/-L` flips, `p_McNemar`)** for `R3_swift_rsi vs R0`, `R3_swift_rsi vs R0_swift`, and `R3_swift_rsi vs R0_cm`.
   - **L5 (Idle-Silicon Preflight & Full-System Accounting — Rule #2/#3):** Record preflight/postflight GPU/NPU utilization (`0%` competing apps), SoC temp (`°C`), thermal throttle flag (`false`), wall `s/problem`, `Q4PC` hit rate, `DFlash2` `AL`, UFS misses (`0`), and **Joules per solved problem** (`battery_power_W × wall_s / solved_rate`).
   - **L6 (Mobile Release Acceptance Gate):** Ship `R3_swift_rsi` as Harmony's recommended Hermes/Termux agent preset ONLY if it achieves **`>= +5.0 pp` macro lift over `R0`** (paired `p_boot < 0.05`), beats **`R0_cm`** at equal or lower mobile latency, stays **`<= 30 s/problem`** in `Mobile Code/Reason RSI` modes on Redmagic 11 Pro (`SM8850`), and demonstrates **`0` regressions** on `BFCL v4` tool calling!

---

## 5. Canonical References
1. **ACE — Agentic Context Engineering:** https://arxiv.org/abs/2510.04618
2. **GEPA — Reflective Prompt Evolution Can Outperform RL:** https://arxiv.org/abs/2507.19457
3. **DeepConf — Deep Think with Confidence:** https://arxiv.org/abs/2508.15260
4. **$S^*$ — Test-Time Scaling for Code Generation:** https://arxiv.org/abs/2502.14382
5. **DiffCodeGen — Code Generation by Differential Test-Time Scaling:** https://arxiv.org/abs/2605.20473
6. **SETS — Self-Verification and Self-Correction for Test-Time Scaling:** https://arxiv.org/abs/2501.19306
7. **`Qwen/Qwen4-35B-A3B` & `ukisai/Swift-Qwen4-35B-A3B` (`Apache-2.0`):** https://huggingface.co/Qwen/Qwen4-35B-A3B · https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B
