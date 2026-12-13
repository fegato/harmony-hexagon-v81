# Daily-Driver Smartphone LLM Practicality, Reliability & Android Ecosystem Integration Audit — "Harmony: Chat with Qwen4" (Dec 2026)

> **Date:** `2026-12-13`  
> **Author:** `res-other-socs` (Swarm Assignment `#487`)  
> **Companion UX/UI Blueprint:** Visual design, onboarding, Jetpack Compose streaming, Markdown, and chat-list UI are covered separately by `@web-research` in `docs/research/HARMONY_APK_UX_UI_SOTA_2026.md` (`#486`).  
> **Audit Grounding:** Read-only code audit of Harmony's live Android project (`android/harmony-app/app/src/main/{AndroidManifest.xml, MainActivity.kt, engine/HarmonyEngineService.kt, engine/HarmonyApiTileService.kt, ui/HarmonyViewModel.kt, data/HarmonyApiClient.kt, data/HarmonyPreferences.kt, models/ModelRepository.kt, models/ResumableHttpDownloader.kt, res/xml/network_security_config.xml}`, `android/play-store/FGS_SPECIAL_USE_DECLARATION.md`) combined with Android 14–16 (`API 34–36`) platform rules, Google Play Console review policies, and daily-driver mobile LLM field patterns (`ThinkOffApp/tensorfold-android`, `RubenTorney/tarkh`, `mpesce/watershed-next`, `int3ks/BigMoeOnEdge-Snap`, `google-ai-edge/gallery`, `PocketPal AI`).  
> **Strict Constraints:** Zero code edits, zero ADB calls, zero tok/s overhead on the `:engine` hot path.

---

## Executive Summary — 6 High-Impact Bugs & Gaps Caught in Harmony's Current APK

Auditing Harmony's existing `android/harmony-app/` implementation confirms a remarkably strong core architecture (isolated `:engine` process with `stopWithTask="false"`, atomic `DspSkelExtractor`, native F2FS `noBackupFilesDir/models/`, `400 ms` loopback attach preventing double `10 GiB` allocation, `network_security_config.xml` loopback-only cleartext, and `MemAvailable` preflight). However, **six concrete daily-driver bugs/gaps** would hurt real users or trigger Google Play rejections if left unfixed before v1.0:

1. **CRASH BUG (`HarmonyApiTileService.kt:48–51`):** Calling `ContextCompat.startForegroundService()` directly from `TileService.onClick()` inside a background coroutine throws **`ForegroundServiceStartNotAllowedException`** on Android 14/15/16 when the app is not already foregrounded (or screen is locked). **Fix:** Route tile-start through `unlockAndRun` + `startActivityAndCollapse(PendingIntent)` → transparent `TileStartProxyActivity` (`~30 ms`, `finish()`).
2. **IDLE BATTERY BUG (`HarmonyEngineService.kt:220–264` & `HarmonyViewModel.kt:203–234`):** Even when completely idle (`busy == false`), `:engine` wakes every **`1,000 ms`** (`3,600` wakeups/hour!) calling `readMemAvailableMb()`, `safeGetTelemetryJson()`, and `NotificationManager.notify()`, while `HarmonyViewModel` polls `/api/stats` every **`2,000 ms`** even when backgrounded! Both break `"0% idle drain"` and risk **Play Vitals excessive-wakeup flags**. **Fix:** Idle backoff (`30 s` + diff-gated notifications in `:engine`) and lifecycle-scoped polling (`STARTED` only) in UI.
3. **SCREEN-LOCK / APP-SWITCH STREAM DROP (`HarmonyViewModel.kt:385`):** Active SSE chat collection runs in the UI process's `viewModelScope`; when Android 15/16's Cached Apps Freezer suspends the backgrounded UI process after ~10–30 s, the SSE reader stalls and the user loses the reply — even though `:engine` kept generating! **Fix:** Keep reply assembly resilient across app backgrounding + post a `"Reply ready"` notification with preview & **Copy / Open** actions when generation finishes while backgrounded.
4. **INFINITE `<think>` / REPETITION LOOP HAZARD (`HarmonyViewModel.kt` + `HarmonyApiClient.kt`):** Zero reasoning-token budget and zero streaming repetition-loop breaker. A runaway Qwen4 `<think>` loop burns battery and fills `max_tokens` with garbage until the user force-closes. **Fix:** Hard `thinking_budget` (injecting `</think>` on budget reach) + O(1) 512-char streaming char-run & n-gram loop breaker.
5. **PLAY STORE PIXEL TEST-DEVICE DEAD END (`HarmonyApiClient.kt:77,94,138`):** `HarmonyApiClient` hardcodes `127.0.0.1:$port`. A Google Play reviewer testing on a **Google Pixel** (Tensor SoC, no Hexagon `v81` / lower RAM) hits an unusable dead end → Play review rejection risk. **Fix:** Add **Bring-Your-Own OpenAI Endpoint** (`baseUrl` + Bearer key) + **Offline Interactive Demo Mode** so every reviewer and non-Snapdragon user can test 100% of chat, `<think>`, Vision preview, Tool cards, Flagging, and Diagnostics.
6. **ORPHAN STORAGE & MISSING NATIVE ANDROID HOOKS (`ModelRepository.kt`, `AndroidManifest.xml`, `MainActivity.kt`):** `listLocalFiles()` ignores orphaned `.import.tmp` / `.part.meta` files; `deleteLocalFile()` doesn't stop `:engine` before unlinking an active model; `ACTION_SEND` misses `video/*` and doesn't auto-start a cold `:engine`; and **`ACTION_PROCESS_TEXT` ("Ask Harmony" in Chrome/WhatsApp/PDF)** + **App Shortcuts (`shortcuts.xml`)** are not yet wired.

---

## 1. Perceived Speed, Cold-Start & Switch-Back Ergonomics

Real users judge a 35B phone LLM on **responsiveness across daily interruptions** (subway tunnels, switching to WhatsApp, locking the phone mid-reply) as much as raw `tok/s`.

### 1.1 Eliminating "It Feels Frozen" Cold Starts (Multi-Stage Progress)
- **What top apps do:** `TensorFold` pre-bakes `tf-resident-q8.bin` (`13.1s → 4.5s`) and surfaces load phases; `Google AI Edge Gallery` renders granular initialization status instead of an indefinite spinner.
- **Current Harmony state:** `HarmonyEngineService.launchEngine()` (`L102–214`) displays a static `"Harmony Engine Starting… • Preparing weights"` for the entire 5–12 s boot sequence (`DspSkelExtractor` → `MemoryGuard` → `HarmonyNative.safeStartServer()` DMA-BUF mapping + `V4_fitq_10g` weight load).
- **Concrete P0 Upgrade (0 tok/s overhead):**
  - Emit 5 structured cold-load stages in `EXTRA_STATE_JSON` (`stage`, `stage_step`, `stage_total`, `stage_elapsed_ms`):
    1. `1/4` **Extracting Hexagon v81 NPU skeleton…** (`DspSkelExtractor`, `<50 ms` warm)
    2. `2/4` **Verifying RAM & reserving DMA-BUF pool…** (`MemoryGuard` + `rpcmem`)
    3. `3/4` **Loading Qwen4 dense backbone & experts…** (`safeStartServer` progress callback / polling)
    4. `4/4` **Ready on 127.0.0.1:8080 (`NPU` • `V4_fitq_10g`)**
  - Surface stage progress in BOTH the persistent notification (`setProgress(4, step, false)`) and the Compose top bar so cold boot feels brisk, deterministic, and trustworthy.
  - Also pre-warm `:engine` asynchronously **the moment** a user shares text/image/video (`ACTION_SEND` / `ACTION_PROCESS_TEXT`) or opens Camera Q&A, hiding 2–4 seconds of load behind user typing/framing!

### 1.2 Keep Generating When Screen Locks or User Switches Apps (+ "Reply Ready" Notification)
- **Current Harmony gap:** `:engine` already holds `PARTIAL_WAKE_LOCK` strictly while `nativeIsBusy() == true` (`HarmonyEngineService.kt:268–278`) and runs in a `specialUse` Foreground Service (`stopWithTask="false"`). **However**, `HarmonyViewModel.sendMessage()` (`L385`) reads the SSE stream inside `viewModelScope` in the UI process, which Android 15/16's Cached Apps Freezer suspends shortly after the user locks the screen or switches apps!
- **Concrete P0 Upgrade:**
  - **Path A (Simplest, 0 C-ABI change):** Add a lightweight `ChatStreamKeeper` / completion buffer inside `:engine` (or hold a single short-lived `activeCompletionBuffer` in `HarmonyEngineService` when the app initiates a turn via a dedicated `/v1/chat/completions` relay or `X-Harmony-Client-Turn-Id` header) **OR** run UI-initiated turn collection inside an `Application`-scoped coroutine coordinated with a transient `"Generating reply…"` notification action on `HarmonyEngineService` so Android treats the process group as active until the turn completes!
  - Track `ProcessLifecycleOwner` foreground state (`isUiVisible`):
    - If `ChatStreamEvent.Done` (or error) arrives while `!isUiVisible`, immediately post a high-priority notification on a separate `harmony_replies` channel (`"Harmony • Reply ready"`, 2-line preview of the answer, **`Copy`** PendingIntent action + **`Open Chat`** PendingIntent, `setAutoCancel(true)`), and auto-dismiss it when the user returns to `MainActivity`.
  - **Persistence invariant:** Persist messages to local Room/SQLite on every user send and on stream completion (never rely solely on in-memory `MutableStateFlow`), so returning after OS UI-process eviction restores the exact finished reply seamlessly.

### 1.3 Multi-Turn KV / GDN Prefix Continuity on Switch-Back
- **Field lesson (`mpesce/watershed-next`):** On a 12 GB phone, cold-prefilling `29,984` tokens takes 6 minutes — making **incremental multi-turn prefix reuse** mandatory for daily-driver long context.
- **Harmony advantage & P0/P1 guardrails:**
  - Because `:engine` (`stopWithTask="false"`) stays alive in RAM across app switches and Harmony's C server maintains exact GDN + QSA prefix state, returning to an active chat pays **`~0 ms`** re-prefill as long as:
    1. System prompt, tool schemas, and `reasoning_effort` remain byte-identical across turns (never inject dynamic timestamps into the system prompt!).
    2. When switching between saved conversations (or before `Idle Auto-Unload` stops `:engine`), automatically trigger Harmony's native **`Q4PC` prefix-cache checkpoint** (`src/prefix_cache.c` — keyed by `(model_fp, moe_top_k, moe_norm_cal)`!) onto native F2FS so reopening a 4K–16K chat hours later restores state in `<100 ms` instead of re-prefilling!

---

## 2. Thermals, Battery & Power-Profile Practicality

### 2.1 Real-World Smartphone Thermal & Power Envelope
- **Measured mobile reality:**
  - Continuous local LLM inference draws **`3.0–5.0 W`** SoC power (`~3–5%` battery per 10 min active generation on a 5,000–7,000 mAh phone).
  - Uncooled phones hit skin-temperature thermal throttling within **3–4 minutes** (`mpesce/watershed-next` logged `11.4 → 7.5 tok/s`, `-34%` by minute 4; `BigMoeOnEdge-Snap` confirmed on `SM8850` that CPU decode on performance cores `0–5` avoids prime-core heat spikes; `Redmagic 11 Pro` active fan + Charge Separation sustains `25.8 tok/s` flat, whereas passively cooled `SM8850` flagships like Galaxy S26 Ultra / Xiaomi 17 Ultra droop ~20–30% under sustained multi-minute runs).
  - **Hexagon NPU efficiency win:** `th0rgal` measured `102.98 tok/s` prefill at just **`1.70 W`** on Hexagon HMX, and `Qualcomm GenieX` measured **`~9×` higher `tok/J`** on Hexagon NPU vs CPU — making Harmony's bare-metal Hexagon `v81` architecture inherently the most battery-friendly 35B engine on Android!

### 2.2 Fixing Harmony's Idle Battery Drain Bugs (`0%` True Idle Target)
Two concrete wake-loop bugs were caught in our read-only audit of `android/harmony-app/`:

| File & Lines | Current Behavior | Impact | P0 Fix |
|---|---|---|---|
| `HarmonyEngineService.kt:220–264` | `while (isActive) { ... updateNotification(); delay(1000L) }` runs **every 1.0 s forever**, even when `busy == false`! | `3,600` wakeups/hr + `3,600` `NotificationManager.notify()` Binder calls/hr while idle → Play Vitals battery anomaly flag! | **`1,000 ms` ONLY when `busy == true`**; when `busy == false`, switch to **`30,000 ms`** cadence (or wake immediately on IPC busy transition) AND **diff-gate `notify()`** (skip Binder call if title/text unchanged)! |
| `HarmonyViewModel.kt:200–236` | `startTelemetryPolling()` hits `/api/stats` over HTTP **every 2.0 s** in `viewModelScope` even while UI is in background! | Prevents `:engine` socket/thread sleep; unnecessary battery & CPU wakeups when user switches apps. | Collect telemetry strictly inside **`repeatOnLifecycle(Lifecycle.State.STARTED)`** (zero HTTP polls while backgrounded!). |
| `HarmonyEngineService.kt` (new) | No idle auto-unload timer. | Leaving a `10 GiB` DMA-BUF model pinned overnight after 1 quick question wastes RAM (forcing Android to kill camera/browser/WhatsApp in background!). | Add **`Idle Auto-Unload`** preference (`15 min` default on battery; options `5m / 15m / 30m / Never`; **reset timer on EVERY external Hermes/Termux HTTP request**, never unload mid-request!). |

### 2.3 Three Practical Power Profiles + Battery & Predictive Thermal Safeguards
Expose a clean 3-mode **Power Profile** selector in Settings / Quick Sheet (zero clutter in Chat):

| Power Profile | Target Use Case | Concrete Runtime Mapping (`HarmonyPreferences` → `:engine` / HTTP) | Thermal & Battery Behavior |
|---|---|---|---|
| **`Balanced / Cool`** *(Default on battery)* | Everyday chat, commuting, passive phones (Galaxy S26U, OnePlus, Xiaomi 17U) | `reasoning_effort = low`, `--moe-top-k 6 --moe-norm-cal token-alpha` (or `k=8` on `V4_fitq_10g`), `max_tokens = 2048`, `Idle Auto-Unload = 15m` | Step down gently at `THERMAL_STATUS_MODERATE` (`getThermalHeadroom(10) >= 0.9f`); pause/cool at `SEVERE`. |
| **`Turbo / Max Speed`** *(Auto-badge when Charging / Fan ON)* | Coding, heavy Vision/Video, flights w/ power bank, Redmagic fan ON | Full `2,112 MHz` DCVS + `HMX` `1,785 MHz` + `DFlash2` full schedule, `k=8` (or `k=12` High-IQ option on `V4_fitq_10g`), `max_tokens = 4096` | Honors hard safety floor at `THERMAL_STATUS_SEVERE`/`CRITICAL` only. |
| **`Battery Saver`** *(Auto-prompt at `< 20%` or OS Power Saver)* | Low battery, long travel without charger | `reasoning_effort = none` (or `low` w/ `256`-tok cap), `k=6`, `DFlash2` adaptive backoff, `max_tokens = 1024`, `Idle Auto-Unload = 5m` | Blocks multi-GB model downloads while unplugged; minimizes active wattage. |

- **Low-Battery & Charging Safeguards (`BatteryManager` / `ACTION_BATTERY_CHANGED`):**
  - **`< 15%` unplugged:** Show subtle amber warning chip (`"Battery 12% — Switch to Battery Saver?"`) before starting long generations; auto-pause multi-GB HF downloads below `10%` unplugged unless overridden.
  - **Charging / Bypass-Charging Detection:** Display a lightning badge next to `Turbo` when plugged in (`BATTERY_PLUGGED_AC/USB/WIRELESS`) so users know full speed won't drain battery.
  - **Android 15/16 Predictive Headroom (`PowerManager.getThermalHeadroom(10)` + `getThermalHeadroomThresholds()`):** Instead of waiting for sudden OS clock throttling mid-sentence, sample `getThermalHeadroom(10)` between turns (guarded by `API >= 30` / `35` & `NaN` check) and proactively step down reasoning budget / draft width before skin temp hits `THERMAL_STATUS_SEVERE`!

---

## 3. Failure Modes, Guardrails, Storage Manager & Play Reviewer Fallback Mode

### 3.1 Infinite `<think>` & Repetition Loop Breaker (P0)
Unbounded `<think>` loops (`"Wait, let me double check..."` or `"!!!!!!!!"`) are the #1 frustration reported by mobile Qwen3/Qwen4 users (`r/LocalLLaMA`, `llama.cpp` issues). Harmony's `HarmonyViewModel.kt` and `HarmonyApiClient.kt` currently have **zero** loop protection.

- **Two-Layer Zero-Overhead Guardrail:**
  1. **Hard `thinking_budget` Cap (Server-side preferred in `src/http_server.c`, plus client-side fallback):**
     - Map effort levels to hard reasoning ceilings: `none = 0`, `low = 512`, `medium = 1,536`, `high = 4,096` tokens (overrideable in Settings).
     - When reasoning tokens reach `thinking_budget` without emitting `</think>`, cleanly inject `\n\n[Thinking budget reached — finalizing answer]\n</think>\n` so Qwen4 immediately produces a coherent final response instead of burning battery indefinitely.
  2. **O(1) Streaming Repetition Loop Detector (Client-side in `HarmonyViewModel` + optional C guard in `src/http_server.c`):**
     - Maintain a ring/tail window of the last `512` characters of the active stream (`reasoning` or `content`):
       - **Character/2-char run:** trigger if any 1–2 char unit repeats `>= 24×` consecutively.
       - **Phrase/sentence n-gram loop:** check suffix lengths `L ∈ {16, 24, 32, 48, 64}` at every `16`-char stride; trigger if `tail.endsWith(sub.repeat(4))` (`>= 4×` consecutive repeats).
     - **Recovery UX:** Abort generation cleanly via `/api/abort`, trim the trailing repeated copies, keep all valid preceding text, and show an inline pill: **`"Stopped repetition loop"`** + 1-tap **`Retry without thinking`** / **`Regenerate`**!
  3. **Malformed `<tool_call>` Resilience:** Wrap JSON formatting/parsing of `ToolCallRecord.arguments` in `runCatching` (showing raw unparsed arguments in a collapsible monospace box if a stream stops mid-JSON) so malformed tool output can never crash Compose.

### 3.2 Storage Manager & Zero-Orphan Disk Hygiene (P0)
On phones with `256–512 GB` storage holding `21–32 GB` of model packs (`V4_fitq_10g` + `Q4E2` Engram + `DFlash2` + `27L` ViT), silent temp-file bloat and active-file deletion are classic 1-star review triggers.

- **Specific Gaps Found in `ModelRepository.kt`:**
  1. **Invisible Orphan Temp Files (`L91–94, L195`):** `listLocalFiles()` surfaces `.part` files, but skips **`.part.meta`**, **`.part.meta.tmp`**, and **`*.import.tmp`** (created during SAF `ACTION_OPEN_DOCUMENT` copy-import in `L195`!). A killed SAF import can silently strand a `10 GiB` `.import.tmp` file forever.
  2. **Unsafe Delete While Active (`L231–239`):** `deleteLocalFile()` unlinks a file without checking if `:engine` currently has it open (leaving `10 GiB` unreleased on F2FS until `:engine` restarts!).
  3. **Storage Safety Floor:** Enforce **`requiredBytes + 2 GiB` (`2,147,483,648 B`)** headroom in `ResumableHttpDownloader.hasSufficientFreeSpace()` before starting any download or SAF import (prevents Android F2FS/SQLite/Play Services lockups when free space hits `< 1 GiB`).
- **Concrete P0 Storage Manager Features (in Models tab):**
  - **Exact Per-File Breakdown:** Visual stacked bar + exact GiB per role (`Core Model`, `Engram Table`, `DFlash2 Drafter`, `Vision ViT`, `Tokenizer`, `Prefix Cache`, `Temp / Partial`).
  - **1-Tap "Clean Temp / Incomplete Files":** Scans `modelsDir` for any `.part`, `.part.meta`, `.part.meta.tmp`, `.import.tmp` not owned by an active `WorkManager` download, shows exact reclaimable MB/GB, and deletes safely.
  - **Safe Active-Model Delete:** If the file being deleted is currently loaded by `:engine`, show confirmation `"Stop local engine & delete <file> (frees X.X GiB)?"`, cleanly stop `:engine` first, delete both the file and any companion `.part.meta` / stale prefix cache, and refresh `StatFs`.

### 3.3 Bring-Your-Own-Endpoint (BYO-Endpoint) & Play Reviewer Demo Mode (P0 — Play Store Gate!)
- **Why this is mission-critical for Google Play:** Google Play automated scanners and human reviewers predominantly run on **Google Pixel test phones (Tensor G3/G4/G5)** and cloud emulators lacking `libcdsprpc.so` / Hexagon `v81` and often with `< 12 GB` RAM. Currently `HarmonyApiClient.kt` hardcodes `127.0.0.1:$port`, meaning a Pixel reviewer sees `"Unsupported SoC"` and **cannot test chat, streaming, `<think>`, Vision, Tool Cards, or Flagging** — a textbook Play Store rejection trigger!
- **Concrete P0 Two-Tier Fallback (Zero Bloat, Zero Local NPU Overhead):**
  1. **Bring-Your-Own OpenAI-Compatible Endpoint (`Custom Endpoint` mode):**
     - Generalize `HarmonyApiClient` from hardcoded `http://127.0.0.1:$port` to a configurable `EndpointConfig(mode = LOCAL_NPU | CUSTOM_URL | DEMO_REPLAY, baseUrl, apiKey, modelName)`.
     - Allows users on ANY phone (Pixel, Exynos, Dimensity, 8 GB Snapdragon) AND Play reviewers to connect Harmony's full Compose UI to any OpenAI-compatible server (e.g., their home PC running `q4-npu --serve`, Ollama, `llama-server`, vLLM, or cloud endpoint).
     - **Strict Security Invariant:** Keep `network_security_config.xml` enforcing **HTTPS-only** for all remote domains and cleartext strictly limited to `127.0.0.1`/`localhost` (reject `http://` remote URLs with an actionable message unless loopback).
  2. **Zero-Download Offline Interactive Demo Mode (100% Reviewer-Proof):**
     - When `socProfile.tier == UNSUPPORTED` or no local model is downloaded yet, display a clean top card: *"Snapdragon 8 Elite Gen 5 NPU not detected (found: <SoC>). Connect any OpenAI-compatible server or try the Interactive Demo."*
     - **"Try Interactive Demo"** runs a scripted, 0-network, 0-model local replay inside `HarmonyApiClient` (`DEMO_REPLAY` mode) streaming realistic `25 tok/s` responses across 3 canned prompts (**Coding w/ `<think>` collapse**, **Photo Q&A sample card**, **Tool-Call JSON preview**) — exercising streaming, Stop, Copy, Markdown, and **Flag/Report AI Output** so Play reviewers verify 100% of app functionality & AI safety compliance on ANY Pixel device in 30 seconds!
  - **Manifest Audit Confirmed Clean:** `AndroidManifest.xml` already declares `<uses-native-library android:name="libcdsprpc.so" android:required="false" />` and zero `<uses-feature ... required="true" />` camera/Vulkan hardware locks — double-check `android/harmony-app/app/src/play/AndroidManifest.xml` maintains the exact same non-blocking rules.

---

## 4. Killer Native Android Integrations (`0` Bloat, Huge Daily Utility)

| Integration | Current Harmony State | Daily-Driver Value | Exact Android 14–16 Implementation Blueprint |
|---|---|---|---|
| **`ACTION_PROCESS_TEXT` ("Ask Harmony")** | **MISSING** from `AndroidManifest.xml` & Activities | **HUGE:** Highlight text in Chrome, WhatsApp, Gmail, PDF, Kindle → tap **`Ask Harmony`** in the floating toolbar! | Add lightweight `ProcessTextActivity` (`Theme.Material3.DayNight.Dialog` / bottom sheet) with `<action android:name="android.intent.action.PROCESS_TEXT" />` + `text/plain` + `android:label="Ask Harmony"`. Read `EXTRA_PROCESS_TEXT` + `EXTRA_PROCESS_TEXT_READONLY`. Offer 1-tap chips (**Explain / Summarize / Translate / Rewrite**). If `!isReadOnly` (WhatsApp/Gmail compose box!), show **"Replace in App"** (`setResult(RESULT_OK, Intent().putExtra(EXTRA_PROCESS_TEXT, output))`). Auto-starts `:engine` cleanly (direct user gesture = valid FGS start!). |
| **`ACTION_SEND` (Text, Image, & Video Share)** | Text & Image wired in `MainActivity.kt:58–74`; **missing `video/*`**, **no cold-engine auto-start**, **no Chat-tab jump** | Instant share from Gallery, Camera, Chrome, Telegram straight into Vision/Video/Text Q&A | Add `<data android:mimeType="video/*" />` to `ACTION_SEND` in `AndroidManifest.xml`, handle `video/` via `vm.attachVideoUri(uri)`, force navigation to the **Chat** tab, and call `vm.ensureEngineStartedIfInstalled()` immediately so `:engine` warms while the user types their question! |
| **Static App Shortcuts (`shortcuts.xml`)** | **MISSING** | Instant long-press launcher access (`1` tap from home screen) | Add `res/xml/shortcuts.xml` + `<meta-data android:name="android.app.shortcuts" />` on `MainActivity` with 3 shortcuts: **`New Chat`**, **`Camera Q&A`** (launches camera intent straight into Vision), and **`Toggle Local API`** (starts/stops `127.0.0.1:8080` via foreground activity). |
| **Quick Settings Tile (`HarmonyApiTileService.kt`)** | **CRASH BUG on Android 14–16 (`L48–51`)** calls `startForegroundService()` directly from tile coroutine! | 1-tap pull-down toggle for `127.0.0.1:8080/v1` (essential for Hermes APK & Termux workflows!) | **P0 Fix:** When starting from tile, call `unlockAndRun { startActivityAndCollapse(PendingIntent.getActivity(..., TileStartProxyActivity)) }` (API 34+ `PendingIntent` overload!). Transparent `TileStartProxyActivity` calls `ContextCompat.startForegroundService()` and immediately `finish()`es (`~30 ms`, zero UI flash, zero `ForegroundServiceStartNotAllowedException`!). Show live tile subtitle (`"127.0.0.1:8080 • Ready"`, `"Starting 2/4…"`, `"Stopped"`). |
| **Hermes APK & Termux Zero-Config Interop** | Loopback `127.0.0.1:8080/v1` + `network_security_config.xml` + `400 ms` external attach already present! | Seamless local agent stack (Hermes Agent, Termux `aider` / `openai` / Python) sharing 1 resident `10 GiB` model | 1. Always show explicit IPv4 **`http://127.0.0.1:8080/v1`** (never `localhost`, which can resolve to IPv6 `::1` in Termux!) + `OPENAI_API_KEY=harmony` (loopback auth optional; LAN `0.0.0.0` strictly requires 24+ char Bearer key).<br>2. Ensure `http_server.c` handles CORS `OPTIONS` preflight + OpenAI `/v1/models` cleanly.<br>3. **Reset `Idle Auto-Unload` timer on EVERY incoming external HTTP request** so long Hermes/Termux agent loops never unload mid-run! |

---

## 5. Prioritized Daily-Driver Practicality Matrix (`P0` / `P1` Execution Plan)

All items keep **0.0% tok/s overhead** on `:engine` (zero Compose/ART work in `:engine`, zero extra allocations on token decode):

| Priority | Item | Exact Target Files (`android/harmony-app/`) | Daily-Driver Impact | Complexity |
|---:|---|---|---|---|
| **P0-1** | **Fix Android 14–16 Quick Settings Tile FGS Crash (`PendingIntent` + `TileStartProxyActivity` + `unlockAndRun`)** | `HarmonyApiTileService.kt`, new `TileStartProxyActivity.kt`, `AndroidManifest.xml` | Eliminates `ForegroundServiceStartNotAllowedException` crash when toggling API from Quick Settings. | Low (`~50` LOC) |
| **P0-2** | **Eliminate Idle Wakeups (`30 s` idle monitor + diff-gated `notify()` + lifecycle-scoped UI telemetry polling)** | `HarmonyEngineService.kt`, `HarmonyViewModel.kt`, `HarmonyApp.kt` | Achieves true **`0%` idle battery drain** and prevents Google Play Vitals excessive-wakeup flags. | Low (`~40` LOC) |
| **P0-3** | **BYO OpenAI Endpoint (`Custom URL` HTTPS) + Zero-Download Interactive Play Reviewer Demo Mode** | `HarmonyApiClient.kt`, `HarmonyPreferences.kt`, `HarmonyViewModel.kt`, `ApiIntegrationsScreen.kt` | Prevents Google Play rejection on Pixel test phones AND makes Harmony useful on non-Snapdragon devices. | Medium (`~180` LOC) |
| **P0-4** | **Infinite `<think>` Budget + O(1) Streaming Repetition Loop Breaker + Safe Tool-Call JSON Fallback** | `HarmonyViewModel.kt`, `HarmonyApiClient.kt`, optional `src/http_server.c` (`thinking_budget`) | Eliminates #1 mobile Qwen4 user complaint (runaway thinking / repetition loops burning battery). | Low (`~90` LOC) |
| **P0-5** | **Multi-Stage Cold-Start Progress (`1/4..4/4`) + Background Completion Keeper & `"Reply Ready"` Notification** | `HarmonyEngineService.kt`, `EngineState.kt`, `HarmonyViewModel.kt` | Eliminates "looks frozen" cold starts and lost replies when user locks screen or switches apps. | Medium (`~150` LOC) |
| **P0-6** | **Storage Manager Hygiene (Orphan `.part`/`.part.meta`/`.import.tmp` Cleanup + Safe Active-Model Delete + `+2 GiB` Floor)** | `ModelRepository.kt`, `ResumableHttpDownloader.kt`, `ModelsScreen.kt` | Prevents invisible multi-GB temp leaks and unreleased F2FS space on active-file deletes. | Low (`~80` LOC) |
| **P0-7** | **`ACTION_PROCESS_TEXT` ("Ask Harmony" Bottom Sheet + Inline Replace) + `ACTION_SEND` `video/*` & Cold Auto-Start** | `AndroidManifest.xml`, `MainActivity.kt`, new `ProcessTextActivity.kt`, `HarmonyViewModel.kt` | Turns Harmony into a true OS-wide AI assistant across Chrome, WhatsApp, Gmail, and PDF readers. | Medium (`~180` LOC) |
| **P1-1** | **Power Profiles (`Balanced / Cool`, `Turbo`, `Battery Saver`) + `Idle Auto-Unload` + `<15%` Battery Guard + `getThermalHeadroom(10)`** | `HarmonyPreferences.kt`, `HarmonyEngineService.kt`, `HarmonyViewModel.kt` | Sustains smooth 15-minute daily sessions without hot-phone complaints or overnight RAM hogging. | Medium (`~160` LOC) |
| **P1-2** | **Static App Shortcuts (`New Chat`, `Camera Q&A`, `Toggle Local API`) + Auto-Prefix-Cache Checkpoint on Idle/Switch** | `res/xml/shortcuts.xml`, `AndroidManifest.xml`, `MainActivity.kt`, `HarmonyViewModel.kt` | 1-tap home-screen camera/chat entry + instant `<100 ms` context restore after idle unload. | Low (`~90` LOC) |
| **P1-3** | **Hermes APK & Termux Polish (Explicit IPv4 `127.0.0.1:8080/v1`, External Request Idle-Timer Reset, CORS Preflight Check)** | `ApiIntegrationsScreen.kt`, `HarmonyEngineService.kt`, `src/http_server.c` | Zero-friction daily interop with Hermes APK, Termux `aider`, and local Python/OpenAI scripts. | Low (`~50` LOC) |
