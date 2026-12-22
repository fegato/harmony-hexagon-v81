# Real-World Android 15/16 OS, OEM & Google Play Survival Audit for "Harmony: Chat with Qwen4" (2026)

> **Date:** 2026-12-13  
> **Scope:** Research-first primary-source audit of every real-world Android 15/16 OS, OEM firmware/power-manager, FastRPC/SELinux, background download, and Google Play Store review failure mode affecting a `10–21 GB` local LLM + Hexagon NPU APK (**"Harmony: Chat with Qwen4"**) before implementing v1.0 practical fixes.  
> **Target Fleet Audited:** Samsung One UI 7/8 (`Galaxy S25 Ultra`, `S26 Ultra`, `Z Fold 8`), Xiaomi HyperOS 2/3 (`Xiaomi 15 Ultra`, `17 Ultra`), OnePlus OxygenOS 15/16 (`OnePlus 13/15`), OPPO ColorOS 15/16 (`Find N6`), RedMagic OS (`RedMagic 11 Pro NX809J`), and Google Play Reviewer / Pre-Launch Pixel devices (Tensor `8–16 GB` RAM).  
> **Baseline Codebase Cross-Checked (Read-Only):** `android/harmony-app/` (`AndroidManifest.xml`, `MainActivity.kt`, `HarmonyEngineService.kt`, `EngineState.kt`, `ModelDownloadWorker.kt`, `ModelRepository.kt`, `HarmonyNative.kt`, `HarmonyApp.kt`, `themes.xml`, `play-store/*.md`) and `src/android_jni.c`.  
> **Policy Constraint:** Strictly documented/sanctioned Android 12–16, Qualcomm FastRPC, and Google Play Store APIs only (**0** root/SELinux/Play-policy bypasses, **0** code edits, **0** ADB calls, **0** private/local metadata).

---

## Executive Summary: Top 8 Live Production Risks Caught Before v1.0 Ship

Cross-referencing current Android 15/16 & OEM behaviors directly against the existing `android/harmony-app/` v1.0 baseline surfaced **eight concrete, high-severity production traps** that will break downloads, cause silent OOM crash-loops, mislead users on OEM NPU locks, or trigger Google Play rejections if left unfixed:

| # | Priority | Real-World Failure Mode | Exact Live Gap Found in Current `android/` Baseline | Required Fix (Sanctioned API) |
| :-: | :-: | :--- | :--- | :--- |
| 1 | **`P0`** | **`21 GB` Downloads Killed at 10 Minutes** | `ModelRepository.kt:126` defaults `preferUidt = false` -> routes `21 GB` downloads to `ModelDownloadWorker` (`CoroutineWorker`), which **never calls `setForeground()`** -> hits `JobScheduler` / `WorkManager` **10-min timeout** (`STOP_REASON_TIMEOUT`). Meanwhile `ModelTransferJobService` (UIDT) never relays progress to UI and `cancelDownload()` never calls `JobScheduler.cancel(jobId)`! | Make **`JobScheduler.setUserInitiated(true)` (UIDT)** primary on API 34–36 (with progress broadcast/Flow + `JobScheduler.cancel()` + `setNotification()` updates); use `WorkManager` + `setForeground()` strictly on API 31–33 (zero `dataSync` 6-hr timeout!). |
| 2 | **`P0`** | **Silent `lmkd` OOM Crash-Loop on `:engine`** | `HarmonyEngineService.kt` has **zero** `ApplicationExitInfo` inspection and **zero** `setProcessStateSummary()` breadcrumbs. A silent `lmkd` kill on a 12 GB phone repeats the exact same `ramBudgetMb` on next launch forever. | Write compact `<= 128 B` breadcrumbs via `ActivityManager.setProcessStateSummary()` before load; inspect `getHistoricalProcessExitReasons()` (`REASON_LOW_MEMORY` / `SIGKILL`) on launch to **auto-step down `ramBudgetMb` (`-1024 MiB`)** and show a clear recovery banner. |
| 3 | **`P0`** | **False "NPU Ready" Before `21 GB` Download** | `src/android_jni.c:378` (`nativeProbeDeviceJson`) only tests `dlopen("libcdsprpc.so")` — NOT `/dev/fastrpc-cdsp` SELinux open or actual CDSP Unsigned PD spawn! Users on locked OEM ROMs (`0x80000414` / `avc: denied`) download `21 GB` only to hit opaque `"rc=-3"`. | Run an isolated **1-second live FastRPC Unsigned PD self-test** (`dlopen` -> `/dev/fastrpc-cdsp` -> `DSPRPC_CONTROL_UNSIGNED_MODULE` -> `remote_handle64_open` -> `Q4_OP_PING` -> `64 KiB` `rpcmem`/`dma40` probe) in `:engine` **before download**, mapping exact `AEEStdErr.h` codes to plain English. |
| 4 | **`P0`** | **OEM Virtual RAM & Reclaim-Exempt `dma40` Blindness** | `EngineState.kt` (`MemoryGuard`) reads ONLY `MemAvailable` (ignores `MemTotal`, `SwapTotal`, `SwapFree`, `VmSwap`), has no `onTrimMemory` handler (and Android 14–16 **dropped** `TRIM_MEMORY_RUNNING_*`!), and has no Idle Auto-Unload timer. | Parse `MemTotal` (true physical DRAM), `MemAvailable`, `SwapTotal`, `SwapFree`, and `/proc/self/status` `VmSwap`; cap `dma40` strictly against **physical `MemTotal`**; trim UI on `TRIM_MEMORY_UI_HIDDEN`; add **15-min Idle Auto-Unload** vs explicit `"Keep Loaded for Hermes/Termux"` toggle. |
| 5 | **`P0`** | **Google Play Rejection on Reviewer Pixel Devices** | Play human & Pre-Launch reviewers run **Google Pixel (Tensor, 8–12 GB, non-Snapdragon)**. Hitting a mandatory `21 GB` download wall or blocked NPU prevents verifying chat + mandatory in-app AI Flag button -> **"Broken functionality / App Access / Generative AI" rejection**. | Configure Play Console **Device Catalog RAM exclusion (`< 12 GB`)**, provide a **BYO OpenAI Endpoint / Offline Reviewer Preview Mode** on non-Snapdragon devices so chat + AI Flag button work immediately in `<5 s`, and document exact steps in Play Console **App Access**. |
| 6 | **`P0`** | **False "Out of Space", Cold Notification Denial & Cellular Shock** | `ModelRepository.kt:112` uses raw `StatFs` (misses reclaimable OS caches); `MainActivity.kt:31` cold-prompts `POST_NOTIFICATIONS` on frame 1 of `onCreate()`; no metered-cellular confirmation before `21 GB` download. | Use **`StorageManager.getAllocatableBytes(uuid)` + `allocateBytes()`**; request `POST_NOTIFICATIONS` **contextually** when tapping Download/Start; gate metered cellular (`!NET_CAPABILITY_NOT_METERED`) with an explicit GB-cost confirmation dialog. |
| 7 | **`P1`** | **Android 16 (API 36) Edge-to-Edge, Predictive Back & Foldables** | `themes.xml:5–6` uses deprecated `statusBarColor`/`navigationBarColor`; `MainActivity.kt` calls bare `enableEdgeToEdge()` without explicit `SystemBarStyle.dark()`; `HarmonyApp.kt` lacks explicit `BackHandler` (API 36 **drops `onBackPressed()`**) and foldable multi-window responsive layout checks (`Fold 8`, `Find N6`). | Pass `SystemBarStyle.dark(TRANSPARENT)` in `enableEdgeToEdge()`, remove deprecated theme bar colors, wire `imePadding()` + Compose `BackHandler`, verify responsive layout at `sw >= 600dp` (API 36 ignores orientation locks!). |
| 8 | **`P1`** | **OEM Background Killers (`One UI`, `HyperOS`, `OplusHansManager`)** | No OEM guidance when `Keep Loaded` is enabled or after an OEM background kill (and must NEVER add `REQUEST_IGNORE_BATTERY_OPTIMIZATIONS` to Play `.aab` -> Play policy ban!). | Check read-only `PowerManager.isIgnoringBatteryOptimizations()`, surface a Play-safe per-OEM **"Keep Engine Alive"** checklist card (Samsung/Xiaomi/OnePlus/OPPO/RedMagic) linking to `ACTION_APPLICATION_DETAILS_SETTINGS` / `ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS`. |

---

## 1. RAM, `lmkd`, OEM Virtual RAM & Crash Diagnostics

### 1.1 `ApplicationExitInfo` Self-Healing Loop (`REASON_LOW_MEMORY` & `setProcessStateSummary`)

When Android's `lmkd` (Low Memory Killer Daemon, driven by Linux PSI memory stalls) or an OEM reaper (`OplusHansManager`, Samsung `DHA`/`MARs`, Xiaomi `miui.daemon`) terminates `:engine`, **no `onDestroy()`, no Java `UncaughtExceptionHandler`, and no C `atexit()` runs**. Without post-mortem OS forensics, the next app start repeats the exact same failing RAM allocation.

**Sanctioned Android 11–16 Forensics Pipeline (API 30+):**
1. **Check Hardware Support:** Call `ActivityManager.isLowMemoryKillReportSupported()` (API 30+). On devices returning `false` (rare legacy kernels), treat `REASON_SIGNALED` (`status == 9 / SIGKILL`) with `importance <= IMPORTANCE_FOREGROUND_SERVICE` as a probable `lmkd` / OEM memory kill.
2. **Write Live Breadcrumbs Before Every Risky Phase (`setProcessStateSummary`):**
   - `ActivityManager.setProcessStateSummary(byte[] state)` (max **`128 bytes`**, stored in `ActivityManagerService` in `system_server`, survives instant `SIGKILL` of `:engine`!).
   - Call inside `HarmonyEngineService` (`:engine` process!) at three state transitions:
     - `PHASE_PROBE` (1-second FastRPC self-test — if vendor `libcdsprpc.so` `SIGSEGV`s, next start sees `PHASE_PROBE + REASON_CRASH_NATIVE` and permanently caches CPU fallback for this build fingerprint!).
     - `PHASE_LOADING` (`modelHash`, `ramBudgetMb`, `memAvailMbAtStart`, `memTotalMb`, `tier2Mode`) right before `HarmonyNative.safeStartServer()`.
     - `PHASE_SERVING` (`ramBudgetMb`, `lowWaterMemAvailMb`, `activeClients`, `idleMinutes`) updated cleanly once model load succeeds.
3. **Self-Heal Once on Next Launch (`getHistoricalProcessExitReasons`):**
   - Query `am.getHistoricalProcessExitReasons(packageName, 0, 10)` filtered to `info.processName == "$packageName:engine"` and `info.timestamp > prefs.lastProcessedExitTimestamp`.
   - Record `info.timestamp` immediately so a single kill is never double-penalized.
   - Branch by `info.reason`:

| `ApplicationExitInfo.reason` | Likely Root Cause on `:engine` | Automated Self-Healing Action | User-Facing Message |
| :--- | :--- | :--- | :--- |
| **`REASON_LOW_MEMORY` (`3`)** or **`REASON_SIGNALED` (`2`) + `status == 9` (`SIGKILL`)** during `PHASE_LOADING` | `dma40` + dense + KV exceeded real physical DRAM headroom (`lmkd` kill during load). | Persist `safeRamBudgetCapMb = max(2560, lastBudgetMb - 1024)` (or `85%` of `lastBudgetMb`), disable optional Vision/DFlash2 preload on retry. | *"Android ran low on memory while loading Qwen4 (`X -> Y GiB` cache). Harmony automatically adjusted its RAM budget for this device."* |
| **`REASON_LOW_MEMORY` (`3`)** or **`SIGKILL`** during `PHASE_SERVING` with `importance > IMPORTANCE_FOREGROUND` | User opened Camera / Chrome / heavy game while `:engine` stayed backgrounded (`lmkd` or OEM reaper reclaimed `10 GiB`). | Keep `ramBudgetMb` if load succeeded (or shave `-512 MiB` after 2+ kills in 24h); offer 1-tap **"Enable Idle Auto-Unload"** or **OEM Background Guide**. | *"Android closed the background AI engine to free memory for another app. Tap Start to reload, or enable Auto-Unload."* |
| **`REASON_CRASH_NATIVE` (`5`)** during `PHASE_PROBE` | Buggy OEM `libcdsprpc.so` / FastRPC driver faulted (`SIGSEGV`/`SIGABRT`) during 1 s probe. | Cache `npuProbeBlockedBuild = Build.FINGERPRINT`, auto-select ARM64 CPU backend. | *"This device's NPU driver faulted during self-test; Harmony safely switched to ARM64 CPU mode."* |
| **`REASON_EXCESSIVE_RESOURCE_USAGE` (`9`)** / **`REASON_USER_REQUESTED` (`10`)** / **`REASON_OTHER` (`13`)** | OEM battery killer (`OplusHansManager` / HyperOS / One UI) or user swipe-kill (`Force Stop`). | Do **NOT** shrink `ramBudgetMb`; if `REASON_EXCESSIVE_RESOURCE_USAGE` or OEM killer detected while `Keep Loaded` was ON, link to OEM Background Survival Guide. | *"Background engine was stopped by system power management. See OEM Settings Guide to keep local API active."* |

### 1.2 Physical RAM vs. `/proc/meminfo` vs. `ActivityManager.MemoryInfo` vs. OEM Virtual RAM

A major source of crashes on **12 GB & 16 GB flagship phones** is confusing marketing "Virtual RAM" (`Samsung RAM Plus`, `Xiaomi Memory Extension`, `OnePlus/OPPO RAM Expansion`, `RedMagic Extended RAM`) with physical LPDDR5X DRAM — especially for Harmony's **`dma40` `rpcmem` buffers, which are pinned DMA-BUF pages that the Linux kernel CANNOT compress into zRAM or swap to UFS!**

| Metric / API | What It Actually Measures Under Linux 6.12 / Android 15–16 | Affected by OEM Virtual RAM (`RAM Plus` / `Memory Extension`)? | Exact Operational Role in Harmony `MemoryGuard` |
| :--- | :--- | :--- | :--- |
| **`/proc/meminfo` -> `MemTotal`** | **True physical LPDDR5X DRAM** visible to Linux (physical RAM minus TrustZone/modem/GPU/CDSP carveouts: e.g. `~14.7–15.3 GiB` on 16 GB; `~10.8–11.4 GiB` on 12 GB; `~7.2–7.6 GiB` on 8 GB). | **NO!** OEM Virtual RAM does **NOT** inflate `MemTotal`. | **Ground truth for hardware tiering & hard `dma40` ceiling!** Never allow `dma40` + dense > `68–72%` of `MemTotal` (leaves room for Android Framework, SystemUI, Launcher, and Compose UI). |
| **`/proc/meminfo` -> `MemAvailable`** | Linux kernel estimate of memory available for new allocations *without swapping* (`MemFree` + reclaimable page cache + reclaimable slab minus watermarks). | Indirectly: heavy zRAM compression frees physical pages into `MemAvailable`, while **unreclaimable DMA-BUF slabs (`rpcmem`) subtract directly from `MemAvailable`**. | **Primary launch gate**, **paired with `MemTotal` ceiling!** On a 12 GB phone (`MemTotal ~11.2 GiB`), even if `MemAvailable` momentarily reads `8.5 GiB`, allocating `7.0 GiB` of unswappable `dma40` leaves `< 4.2 GiB` for the entire OS -> instant camera/UI freeze! |
| **`/proc/meminfo` -> `SwapTotal` / `SwapFree`** | Total & free capacity of **zRAM** (in-RAM compressed swap) plus any **zRAM writeback** backing store on UFS (`mmd` / `RAM Plus` / `Memory Extension`, typically `4–12 GB`). | **YES!** Increasing Samsung RAM Plus (`4 -> 8 GB`) or Xiaomi Memory Extension raises `SwapTotal` and/or zRAM writeback limits. | **Diagnostic & warning signal only — NEVER add `SwapFree` to RAM budget!** If `SwapTotal > 0` and `(SwapTotal - SwapFree)` is climbing rapidly while `:engine` runs, host anonymous buffers are thrashing into zRAM/UFS! |
| **`/proc/self/status` -> `VmRSS` / `VmSwap`** | Current process resident anon+file pages (`VmRSS`) vs. anonymous pages paged out to zRAM/flash (`VmSwap`). *(Note: Harmony `rpcmem` `dma40` lives outside `VmRSS`, typically `~46–80 MB` `VmRSS`!)* | **YES** for `--tier2-mode hybrid-cpu` (anon RAM) and UI process; **NO** for `dma40` DMA-BUF. | **Live thrash detector (`BigMoeOnEdge-Snap` pattern):** If `:engine` `VmSwap` rises `>= 16 MiB` during `hybrid-cpu` decode (remember S25U collapsed to `0.1 tok/s` when OEM RAM Plus swapped dense weights!), log warning / shrink host cache immediately. |
| **`ActivityManager.MemoryInfo` (`totalMem`, `availMem`, `threshold`, `lowMemory`)** | Framework wrapper: `totalMem` ≈ `MemTotal`; `availMem` = `MemFree + Cached - secondaryServerThreshold`; `lowMemory` triggers only at severe pressure. | `totalMem` = physical; `availMem` can diverge from kernel `MemAvailable` by `500–1500 MiB` because it ignores active/inactive LRU reclaimability & slab overhead. | **Fallback ONLY** if `/proc/meminfo` is unreadable (`SELinux` sandbox edge case); never prefer `availMem` over `/proc/meminfo` `MemAvailable`. |

**Recommended Physical-RAM Tier Policy for `MemoryGuard` (`EngineState.kt`):**
- **`MemTotal < 9,500 MiB` (<= 8 GB phone):** Flag as **Unsupported for 35B NPU `dma40` (`10.15 GiB`)**; prevent accidental `21 GB` download (offer Remote OpenAI Endpoint / Reviewer Preview mode!).
- **`9,500 <= MemTotal < 13,500 MiB` (12 GB phone, e.g. `S25 Ultra 12 GB`):** Enforce strict **`dma40` ceiling `<= 6,144–6,656 MiB`** (or `memAvailMb - 2,048 MiB`, whichever is lower), streaming cold MoE experts cleanly via UFS 4.1 `O_DIRECT` + `Q4E2` `10.57 GB` Engram + on-demand Vision (`0 MB` when text-only), and warn if `RAM Plus / Memory Extension` is active with `hybrid-cpu`.
- **`MemTotal >= 13,500 MiB` (16 GB+ phone, e.g. `RedMagic 11 Pro`, `Xiaomi 15U/17U 16 GB`, `OnePlus 13/15 16–24 GB`):** Unlock full **`V4_fitq_10g` `dma40`** (`min(modelMb + 1024, memAvailMb - 1536, 0.72 * MemTotal)`), hitting `~9.5–10.5 GiB` resident with zero `lmkd` kills!

### 1.3 Android 14/15/16 `onTrimMemory()` Deprecation Trap & Idle Auto-Unload

**CRITICAL API 34–36 BEHAVIOR CHANGE:**
- Starting in **Android 14 (API 34)**, the OS **stopped dispatching** `TRIM_MEMORY_RUNNING_MODERATE` (`5`), `TRIM_MEMORY_RUNNING_LOW` (`10`), `TRIM_MEMORY_RUNNING_CRITICAL` (`15`), `TRIM_MEMORY_MODERATE` (`60`), and `TRIM_MEMORY_COMPLETE` (`80`).
- In **Android 15 (API 35)**, all five constants were **officially deprecated**.
- Only **`TRIM_MEMORY_UI_HIDDEN` (`20`)** and **`TRIM_MEMORY_BACKGROUND` (`40`)** are reliably delivered on Android 14–16!

**Correct Two-Process Memory Lifecycle Design:**
1. **UI Process (`Application.onTrimMemory`):** On `level >= TRIM_MEMORY_UI_HIDDEN` (`20`), immediately evict Compose image/Coil/Vision preview bitmap caches so the UI process drops to `< 25 MB` while backgrounded.
2. **`:engine` Process (`HarmonyEngineService`):**
   - **NEVER rely on `TRIM_MEMORY_RUNNING_CRITICAL`** (dead code on Android 14–16!).
   - Instead, inside `startMonitorLoop()` (`1 Hz` while busy, `5 s` while idle), sample `/proc/meminfo` (`MemAvailable`, `SwapFree`) and `/proc/self/status` (`VmSwap`) AND persist the session low-water `MemAvailable` mark to `filesDir/mem_lowwater.txt` (`fsync` on `>= 64 MiB` drop, `BigMoe` `MemoryWatch` pattern) for crash diagnostics.
   - **Idle Auto-Unload vs. `"Keep Loaded for Hermes / Termux"` (P0 UX + Battery + `lmkd` Win):**
     - **Default Mode (`keepLoadedForAgents = false`):** Track `lastActivityElapsedRealtimeMs` (updated on every HTTP request `/v1/chat/completions`, `/v1/completions`, or active UI chat). When **idle for `15 minutes`** (configurable: `5 / 15 / 30 min / Never`) AND no client is streaming (`!busy`), automatically call `stopEngineAndSelf()` (unloading `10.15 GiB` `dma40` back to Android and dismissing the persistent FGS notification cleanly!). Eliminates overnight background `lmkd` kills and user frustration when opening Camera hours later!
     - **Agent / Developer Mode (`"Keep Loaded for Hermes / Termux"` toggle = `true`):** Disables the Idle Auto-Unload timer so `127.0.0.1:8080/v1` stays hot indefinitely (`0%` idle wake-lock, `4.0 s` FastRPC ring-loop idle sleep), while showing a persistent notification action `"Stop & Unload"` and surfacing the Play-safe OEM Background Survival Guide if `isIgnoringBatteryOptimizations() == false`.

---

## 2. Qualcomm FastRPC / Unsigned PD / SELinux Across OEMs (Android 15/16)

### 2.1 OEM-by-OEM Reality Matrix (`untrusted_app` Running Bare-Metal Hexagon Unsigned PD)

Whether an unrooted Play Store app (`u:r:untrusted_app`) can spawn a Qualcomm Compute DSP **Unsigned Protection Domain** (`fastrpc_shell_unsigned_3` via `/dev/fastrpc-cdsp` + `libcdsprpc.so`) depends on **four independent OEM gates**:
1. **Linker Namespace Gate:** Is `libcdsprpc.so` whitelisted in `/vendor/etc/public.libraries.txt` (exposed via `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`)?
2. **SELinux Device-Node Gate:** Does vendor sepolicy grant `untrusted_app_all` `rw_file_perms` + `ioctl` on `vendor_qdsp_device` (`/dev/fastrpc-cdsp` or `/dev/adsprpc-smd`) and `dmabuf_system_heap_device` (`/dev/dma_heap/qcom,system` / `system`)?
3. **cDSP Firmware Unsigned PD Gate:** Does the OEM's signed `cdsp.mbn` + `fastrpc_shell_unsigned_3` allow `remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE)` from `untrusted_app` (vs. locking CDSP to signed-PD-only -> `0x80000414` / `0x80000415` / `0x80000481`)?
4. **Thermal / Background Daemon Gate:** OEM-specific governors and process killers (`GOS`, `OplusHansManager`, `HyperOS Battery Saver`, `RedMagic Game Space`).

| OEM & OS (2025–2026) | Representative Devices | FastRPC / Unsigned PD Status (`untrusted_app`) | Specific OEM Risks & Quirks | Harmony Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **RedMagic OS 10/11** (Android 15/16) | `RedMagic 11 Pro` (`SM8850`, `16 GB`) | **Verified PASS** (`v81` `dma40` `62.5–75.4 GB/s`, live silicon proven) | `10.0 s` `FASTRPC_USERPD_TIMEOUT` (`0x8000040d`, solved by `4.0 s` ring re-entry); `LIGHT` thermal status is normal load; Extended RAM ON hurts `hybrid-cpu`. | Primary reference target; recommend Fan + Charge Separation + Extended RAM OFF in UI tips. |
| **Samsung One UI 7 / 8** (Android 15/16) | `Galaxy S25 Ultra` (`SM8750`), `S26 Ultra` / `Z Fold 8` (`SM8850`) | **Mixed / Build-Dependent** (`BigMoe` verified Unsigned PD works on `S25U`, **but** strict Knox/carrier/enterprise builds & RKP updates can block `/dev/fastrpc-cdsp` or restrict Unsigned PD!) | (1) **`appCategory="game"` trap:** Samsung GOS throttled clocks to `~2 GHz` after 6 s on S25U -> NEVER set `appCategory="game"`; (2) **RAM Plus** default ON (`4–8 GB`) swapped `Anon` weights to `0.1 tok/s` on 12 GB S25U; (3) **Sleeping / Deep Sleeping Apps** kills idle FGS unless added to `Never auto sleeping apps`; (4) `Fold 8` requires API 36 large-screen multi-window support. | Run **1 s live FastRPC probe** in `:engine`; cap `dma40` on 12 GB S25U/S26U; omit `appCategory="game"`; ship One UI `Never auto sleeping apps` tip. |
| **Xiaomi HyperOS 2 / 3** (Android 15/16) | `Xiaomi 15 Ultra` (`SM8750`), `17 Ultra` (`SM8850`) | **Mixed / Region-Dependent** (CN/Global ROMs vary on `public.libraries.txt` & SELinux `vendor_qdsp_device` rules; `avc: denied` & `err 114` / `0x80000414` reported in `llama.cpp` / Termux issues!) | (1) Aggressive MIUI/HyperOS background killer requires **Autostart ON + Battery Saver "No restrictions" + Recent-Apps Lock**; (2) **Memory Extension** default ON; (3) Stricter thermal daemon (`mi_thermald`) on `15U` camera/thin chassis -> hits `THERMAL_STATUS_MODERATE` faster than RedMagic. | Run **1 s live FastRPC probe** (auto-fallback to Oryon `6T` `i8mm` CPU cleanly if blocked); trigger core shedding at `MODERATE`; show HyperOS Autostart guide. |
| **OnePlus OxygenOS 15 / 16 & OPPO ColorOS 15 / 16** (Android 15/16) | `OnePlus 13/15`, `OPPO Find N6` (`SM8750`/`SM8850`) | **Mixed / Firmware-Dependent** (Some OxygenOS builds pass QNN/FastRPC cleanly, while others hit `avc: denied` or `0x80000414` on `untrusted_app` Unsigned PD) | (1) **`OplusHansManager`** aggressively freezes/kills even `specialUse` FGS when screen is off unless **Allow background activity + App Auto-launch + Recent-Apps padlock** are enabled; (2) **RAM Expansion** default ON; (3) `Find N6` foldable triggers API 36 large-screen resizability. | Run **1 s live FastRPC probe**; surface Oplus `Allow background activity` guide when `Keep Loaded` is enabled or after `ApplicationExitInfo` kill. |
| **Honor MagicOS 9 / 10** (Android 15/16) | `MagicPad 3 Pro` (`SM8850`, `16 GB`), `Magic 7/8 Pro` | **Verified PASS** (`BigMoe` ran `ggml-hexagon` HTP live on `SM8850` MagicPad 3 Pro) | **Honor RAM Turbo** swap pressure; aggressive `kswapd` on `MADV_FREE` (`<= 25%` discard cap required for anon caches). | Works cleanly with Harmony's reclaim-exempt `dma40` path. |
| **Google Pixel (Tensor G3/G4/G5)** & **Exynos / MediaTek** | `Pixel 8/9/10 Pro` (Google Play Review Fleet!) | **N/A (No Qualcomm CDSP)** — `dlopen("libcdsprpc.so")` returns `NULL` | **Primary Google Play Reviewer Hardware!** Must NEVER crash (`0` non-NDK `DT_NEEDED`), NEVER `SIGILL` (`getauxval(AT_HWCAP2)` dispatch), and NEVER trap reviewers behind a `21 GB` download wall! | Graceful ARM64 CPU mode + **BYO OpenAI Endpoint / Offline Reviewer Preview Mode** so every Play policy requirement (chat + AI Flag button) is testable in `<5 s`! |

### 2.2 Verbatim Qualcomm `AEEStdErr.h` (`quic/fastrpc`) & Linux `errno` Human-Readable Error Table

Verified verbatim against Qualcomm Innovation Center's official **`quic/fastrpc/inc/AEEStdErr.h`** (`DSP_AEE_EOFFSET = 0x80000400`, BSD-3-Clause) and live `NX809J` silicon logs (`NO_GO_GRAVEYARD.md`):

| Raw Code (Hex / Dec) | Official Symbolic Name (`AEEStdErr.h` / `errno`) | Root Cause on Consumer Android 15/16 | Exact User-Facing Message & Automated Action |
| :--- | :--- | :--- | :--- |
| `dlopen == NULL` | `RTLD` / Linker Namespace Miss | Non-Qualcomm SoC (Pixel/Exynos/MediaTek) OR OEM omitted `libcdsprpc.so` from `/vendor/etc/public.libraries.txt`. | **"Hexagon NPU library unavailable on this ROM — using ARM64 CPU mode."** (Auto CPU fallback.) |
| `errno = 13` (`EACCES`) on `/dev/fastrpc-cdsp` | Linux `EACCES` (SELinux `avc: denied`) | OEM SELinux policy denies `untrusted_app` access to `vendor_qdsp_device` (`/dev/fastrpc-cdsp`). | **"Device firmware restricts third-party NPU access (SELinux) — using ARM64 CPU mode."** (Auto CPU fallback.) |
| **`0x80000414`** | **`AEE_EUNSUPPORTED`** (`AEE_EOFFSET + 0x014`) | OEM cDSP firmware/shell blocks Unsigned PD (`DSPRPC_CONTROL_UNSIGNED_MODULE`) or requested FastRPC API/feature (e.g., `dspqueue`, extended map) is unsupported on this DSP revision. | **"Hexagon Unsigned PD is not enabled by this device's firmware (`0x80000414`) — using ARM64 CPU mode."** (If only `dma40` extended-map returns `0x80000414` on v79/older firmware, step down cleanly to `3.50 GiB` 32-bit T1 + CPU `hybrid-cpu` Tier-2!) |
| **`0x80000415`** | **`AEE_EPRIVLEVEL`** (`AEE_EOFFSET + 0x015`) | Insufficient privileges for requested DSP domain / signed-PD-only security fuse. | **"Hexagon NPU requires vendor-signed access on this ROM (`0x80000415`) — using ARM64 CPU mode."** |
| **`0x80000481`** / **`0x80000438`** | **`AEE_EUNSIGNEDMOD`** (`+0x081`) / **`AEE_EINVALIDSIGNATURE`** (`+0x038`) | CDSP attempted to load `libq4_dsp_skel.so` in a Signed PD instead of Unsigned PD (unsigned request ignored or unsupported by `cdsp.mbn`). | **"Device DSP rejected unsigned compute module (`0x80000481`) — using ARM64 CPU mode."** |
| **`0x8000043B`** / **`0x80000457`** | **`AEE_EINVALIDDEVICE`** (`+0x03B`) / **`AEE_EFOPEN`** (`+0x057`) | Device node `/dev/fastrpc-cdsp` open failed (missing node or SELinux denial) or `apps_std_fopen` could not open `libq4_dsp_skel.so`. | **"Could not open Hexagon NPU device or skeleton file (`0x80000457`). Re-extracting skeleton; falling back to CPU if blocked."** |
| **`0x8000043E`** / **`0x80000445`** / **`0x80000452`** / **`39` (`0x27`)** | **`AEE_ENOSUCHMOD`** (`+0x03E`) / **`AEE_ENOSUCHFILE`** (`+0x045`) / **`AEE_EBADELF`** (`+0x052`) / **`AEE_ENOSUCH`** (`39`) | `ADSP_LIBRARY_PATH` missing extracted `filesDir/hexagon-dsp/`, corrupted/truncated skeleton file, or missing vendor `fastrpc_shell_unsigned_3`. | **"Hexagon DSP module not found or mismatched (`0x80000445`). Verify app install integrity or fall back to CPU."** (Force SHA-256 re-extraction from `assets/hexagon/` once before CPU fallback.) |
| **`0x80000402`** / **`0x80000468`** / **`0x80000600`** | **`AEE_ENOMEMORY`** (`+0x002`) / **`AEE_ENORPCMEMORY`** (`+0x068`) / **`AEE_ERPC`** (`+0x200`) | Out of DMA-BUF/ION memory, exceeded 32-bit `3.50 GiB` VA cap (`#8` 32-bit `FASTRPC_MAP_FD` returns `0x80000600` per `NG-HW-07`), or mismatched `fastrpc_shell_unsigned_3` vs `cdsp.mbn`. | **"NPU memory mapping exhausted (`0x80000600`). Lowering RAM cache budget and retrying safely."** (**Fail closed — never blind-retry in a loop!**) |
| **`0x8000040D`** / **`104` (`0x68`)** | **`AEE_EBADSTATE`** (`+0x00D`, observed on SM8850 `FASTRPC_USERPD_TIMEOUT` `10.0 s` PD kill & `uDMA` fault per `NG-HW-04`/`NG-FASTRPC-10S-WDOG`) / **`AEE_ECONNRESET`** (`104`) | DSP User PD reset/timed out (`> 10 s` blocking RPC or DSP fault/SSR). | **"Hexagon NPU session reset (`0x8000040D`). Reinitializing cleanly."** |
| **`0x80000472`** / **`114` (`0x72`)** | **`AEE_ECONNREFUSED`** (`+0x072` / HLOS `114`) | Connection refused to DSP or Android 16 dynamic linker clash (`LD_LIBRARY_PATH` polluted with `/vendor/lib64`, `NG-ISA-08`). | **"NPU connection refused (`0x72`). Ensure clean library environment; falling back to ARM64 CPU."** |

### 2.3 The 1-Second Pre-Download Live FastRPC/NPU Self-Test (Architecture)

Never tell a user `"Hexagon v81 Verified"` based on `Build.SOC_MODEL` or `dlopen("libcdsprpc.so")` alone! Run this **sub-1-second (`~100–300 ms`) 5-stage live hardware probe** on first launch (and on-demand in `Settings / Diagnostics`), **strictly inside the isolated `:engine` process** (with `setProcessStateSummary(PHASE_PROBE)` so a buggy vendor driver `SIGSEGV` never crashes the UI!):

1. **Stage 1 — ABI & CPU Features (`<1 ms`):** Query `sysconf(_SC_PAGESIZE)`, `getauxval(AT_HWCAP)` / `AT_HWCAP2` (`i8mm`, `bf16`, `dotprod`, `fp16`), and parse `/proc/meminfo` (`MemTotal`, `MemAvailable`, `SwapTotal`).
2. **Stage 2 — Vendor `libcdsprpc.so` Linker Load (`~5 ms`):** `dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL)` + `dlsym` core symbols (`remote_session_control`, `remote_handle64_open`, `remote_handle64_invoke`, `remote_handle64_close`, `fastrpc_mmap`, `fastrpc_munmap`, `rpcmem_init`, `rpcmem_alloc2`, `rpcmem_free`, `rpcmem_to_fd`).
3. **Stage 3 — Device-Node SELinux Access Check (`<1 ms`):** Probe `open("/dev/fastrpc-cdsp", O_RDWR | O_CLOEXEC)` (fallback `/dev/adsprpc-smd`) -> immediately close fd; record `errno` (`EACCES` = SELinux blocked!).
4. **Stage 4 — Live Unsigned PD Open + `Q4_OP_PING` (`~80–200 ms`):** Atomically extract `<500 KB` `assets/hexagon/<arch>/libq4_dsp_skel.so` into `getFilesDir()/hexagon-dsp/`, set `;`-delimited `ADSP_LIBRARY_PATH`, invoke `remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE)` (`CDSP_DOMAIN_ID = 3`), open handle, execute 1 lightweight `Q4_OP_PING` verifying DSP `rev_id` (`v81` / `v79` / `v75`), and capture exact `aee_hex` if any step fails.
5. **Stage 5 — Tiny `64 KiB` `rpcmem` + 40-bit `dma40` Extended-Map Probe (`~20 ms`):** Allocate 1× `64 KiB` `rpcmem_alloc2` buffer, test `fastrpc_mmap(..., FASTRPC_MAP_FD_EXTENDED)` (confirms `>3.50 GiB` 40-bit `dma40` capability vs. `3.50 GiB` 32-bit fallback), unmap, free, and close handle cleanly!

**Resulting Onboarding Badge (Zero Surprises Before `21 GB` Download):**
- **Green (`NPU_V81_DMA40_VERIFIED`):** *"Snapdragon Hexagon v81 NPU + 40-bit DMA live-verified (`15.1 GiB` physical RAM) — Full speed (~35–48 tok/s)."*
- **Yellow (`NPU_LOCKED_CPU_OK`):** *"Hexagon NPU restricted by OEM firmware (`0x80000414` / SELinux). ARM64 `i8mm` CPU mode verified (`~6–10 tok/s`) — still want to download?"*
- **Blue (`CPU_OR_REMOTE_ONLY`):** *"Non-Qualcomm device / `< 12 GB` RAM (`7.4 GiB` physical). Connect to any local/LAN OpenAI server or try Offline UI Preview."*

---

## 3. Multi-GB (`21 GB`) Background Download Survival (Android 12–16)

### 3.1 Live Bugs Found in Current `ModelDownloadWorker.kt` & `ModelRepository.kt`

Inspecting the existing baseline revealed **four concrete bugs** that will break `21 GB` Hugging Face downloads in the field:
1. **WorkManager 10-Minute Hard Kill (`ModelRepository.kt:126`, `ModelDownloadWorker.kt:41`):** `enqueueDownload()` defaults `preferUidt = false`, sending every `10–21 GB` file to `ModelDownloadWorker` (`CoroutineWorker`) with `setExpedited(RUN_AS_NON_EXPEDITED_WORK_REQUEST)` and **NO `setForeground(ForegroundInfo(...))` call!** Android's `JobScheduler` terminates any non-foreground `WorkManager` worker after **10 minutes** (`STOP_REASON_TIMEOUT`). At `15 MB/s`, a `21.14 GB` file takes `~24 minutes` — causing repeated forced kills and stalled progress!
2. **Broken UIDT Progress & Cancel Wiring (`ModelTransferJobService` `L209–333`, `ModelRepository.kt:152`):**
   - When `preferUidt = true`, `ModelTransferJobService` runs via `JobScheduler`, **never writes progress to any Flow/LiveData observed by `HarmonyViewModel`** (UI stays frozen at `0%`!),
   - `ModelRepository.cancelDownload(filename)` only calls `WorkManager.cancelUniqueWork("dl_$filename")` and **never cancels `JobScheduler` (`scheduler.cancel(jobId)`)**, so the user's Cancel button is a no-op during UIDT downloads!
   - Progress updates call `nm.notify()` instead of updating the UIDT system-bound notification (`setNotification(params, notifId, notif, JOB_END_NOTIFICATION_POLICY_DETACH)`).
3. **Raw `StatFs` Under-Reporting (`ModelRepository.kt:112`):** `StatFs(dir.absolutePath).availableBytes` ignores system-clearable app caches (often `3–10 GB` on daily-driver phones!). Users with `19 GB` raw free + `8 GB` clearable Chrome/YouTube caches get falsely blocked from downloading a `21 GB` bundle!
4. **Cold Launch `POST_NOTIFICATIONS` Prompt (`MainActivity.kt:31`) & Missing Metered-Cellular Guard:** Asking for `POST_NOTIFICATIONS` on frame 1 of `onCreate()` before context drives high user denial rates (and Android 13–16 permanently blocks re-prompting after 2 denials). Meanwhile, toggling off Wi-Fi-only on metered 5G lacks an explicit GB-charge confirmation dialog.

### 3.2 Bulletproof Download Architecture Across Android 12–16 (API 31–36)

| API Level | Execution Engine | Exact Android APIs & Lifecycle Contract | Why It Survives `21 GB` Without Violations |
| :--- | :--- | :--- | :--- |
| **Android 14–16 (API 34–36) — PRIMARY** | **`ModelTransferJobService` (`JobService` UIDT)** | `JobInfo.Builder.setUserInitiated(true)` + `setEstimatedNetworkBytes(downloadBytes, 1 MiB)` + `setRequiredNetwork(NetworkRequest)` + `<uses-permission android:name="android.permission.RUN_USER_INITIATED_JOBS" />` + `setNotification(params, notifId, notif, JOB_END_NOTIFICATION_POLICY_DETACH)` (called immediately in `onStartJob`, updated throttled `<= 1 Hz` with progress + Cancel PendingIntent!). | **Google's officially mandated API for `>10 min` user-triggered transfers:** exempt from the 10-min `WorkManager` cap, exempt from Android 15/16's **6-hour `dataSync` FGS timeout**, survives Doze/App Standby while user-visible notification is attached, and requires ZERO `FOREGROUND_SERVICE_DATA_SYNC` permission! |
| **Android 12–13 (API 31–33) — FALLBACK** | **`ModelDownloadWorker` (`WorkManager` + `setForeground`)** | Call `setForeground(ForegroundInfo(notifId, buildNotif()))` inside `doWork()` (no `foregroundServiceType` parameter needed on API <= 33 -> **zero `FOREGROUND_SERVICE_DATA_SYNC` needed in manifest!**) + `ResumableHttpDownloader` `.part.meta` chunk resume. | Bypasses the 10-minute `WorkManager` limit cleanly on Android 12–13 phones (where the Android 15/16 `dataSync` 6-hour cap does not exist). |
| **Unified Progress & Cancel Bus (Both Paths)** | Singleton `DownloadStateStore` (`StateFlow` + `SharedPreferences`/file fallback) + explicit `JobScheduler.cancel(jobId)` | Both `ModelTransferJobService` and `ModelDownloadWorker` emit `(filename, bytesDone, totalBytes, bytesPerSec, activeStreams, maxStreams, etaSec, state)` to `DownloadStateStore` (and broadcast to UI); `cancelDownload(filename)` cancels **BOTH** `JobScheduler.cancel(jobId)` AND `WorkManager.cancelUniqueWork(...)`! | Guarantees live `%`, `MB/s`, `streams`, `ETA`, and instant Pause/Cancel work identically across API 31–36. |

### 3.3 Storage Pre-Allocation (`StorageManager.getAllocatableBytes`), Notifications & Cellular UX

1. **`StorageManager.getAllocatableBytes(uuid)` + `allocateBytes()` (API 26+):**
   ```kotlin
   val sm = context.getSystemService(StorageManager::class.java)
   val uuid = sm.getUuidForPath(modelsDir)
   val allocatable = sm.getAllocatableBytes(uuid) // Includes safely clearable OS app caches!
   val needed = bundleBytes + (2L * 1024L * 1024L * 1024L) // Exact bundle + 2 GiB F2FS safety floor
   if (allocatable >= needed) {
       // Ask Android to clear stale system caches if raw StatFs < needed (never deletes user data!)
       if (StatFs(modelsDir.absolutePath).availableBytes < needed) {
           sm.allocateBytes(uuid, needed)
       }
   }
   ```
   *(Catch `IOException` gracefully and fall back to `StatFs` display; never call `allocateBytes()` on the main thread!)*
2. **Contextual `POST_NOTIFICATIONS` (API 33+):** Remove `requestNotificationPermissionIfNeeded()` from `MainActivity.onCreate()`. Instead, request `POST_NOTIFICATIONS` **only when the user taps "Download Qwen4" or "Start Local Engine"**, preceded by a 1-line inline rationale (*"Allow notifications so you can track download progress and stop the local AI engine from your status bar"*). Both UIDT and `specialUse` FGS still execute even if denied, while contextual timing lifts grant rates from `~40%` to `>85%`.
3. **Metered Cellular Guard:** Check `ConnectivityManager.getNetworkCapabilities(activeNetwork)?.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) == true`. If the user starts a `>= 100 MB` download with Wi-Fi-only OFF while on a metered cellular connection, display a confirmation modal showing exact remaining GB (`"Download 20.8 GB over mobile data?"`) before enqueuing.

### 3.4 OEM Background-Killer Survival (`dontkillmyapp.com`) — 100% Google Play Policy Compliant

**HARD PLAY STORE RULE (`AVOID`):** **NEVER declare `<uses-permission android:name="android.permission.REQUEST_IGNORE_BATTERY_OPTIMIZATIONS" />`** in the Play Store `.aab`! Google Play enforces a strict **Device and Network Abuse** ban against non-exempt utility/AI apps that request the direct exemption dialog.

**100% Play-Safe Pattern (`GO`):**
- Query read-only `PowerManager.isIgnoringBatteryOptimizations(packageName)` (**requires ZERO manifest permission!**).
- Show a calm, dismissible **"Keep Local Engine Alive on `<OEM>`"** helper card **ONLY** when: (a) the user enables `"Keep Loaded for Hermes / Termux"`, OR (b) `ApplicationExitInfo` detected a background kill while `:engine` was serving, AND `!isIgnoringBatteryOptimizations()`.
- Provide a user-initiated button opening standard **`Settings.ACTION_APPLICATION_DETAILS_SETTINGS`** (`package:<pkg>`) — or `Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS` (system list, requires ZERO manifest permission!) — paired with exact per-OEM instructions:

| OEM Skin (`Build.MANUFACTURER`) | Proprietary Background Killer | Exact User Steps Shown in Play-Safe Helper Card |
| :--- | :--- | :--- |
| **Samsung One UI 7 / 8** (`samsung`) | Sleeping / Deep Sleeping Apps, Adaptive Battery, Device Care | *App Info -> Battery -> **Unrestricted***; *Settings -> Battery -> Background usage limits -> **Never auto sleeping apps** -> Add Harmony*. |
| **Xiaomi HyperOS 2 / 3** (`xiaomi`, `redmi`, `poco`) | HyperOS PowerKeeper, Autostart gate, Recents memory sweep | *App Info -> Battery -> **No restrictions***; enable **Background Autostart**; open Recent Apps -> long-press Harmony -> tap **Lock (padlock)**. |
| **OnePlus OxygenOS 15 / 16 & OPPO ColorOS 15 / 16** (`oneplus`, `oppo`, `realme`) | **`OplusHansManager`** deep-freeze daemon, Athena, App Quick Freeze | *App Info -> Battery usage -> enable **Allow background activity** & **Allow auto-launch***; disable *Pause app activity if unused*; lock Harmony in Recent Apps. |
| **RedMagic OS** (`nubia`, `redmagic`) | NeoAI Battery Manager / Background App Control | *App Info -> Battery -> **Unrestricted***; for sustained sessions, enable **Active Cooling Fan** & **Charge Separation** in Game Space / Quick Settings. |

---

## 4. Google Play Store Review & Android 16 (API 36) Compliance Traps

### 4.1 Mandatory Android 16 (API 36) UI & Lifecycle Changes

| API 36 Behavior Change | Impact on Current `Harmony.apk` Baseline | Required Fix |
| :--- | :--- | :--- |
| **`windowOptOutEdgeToEdgeEnforcement` Removed / Disabled on API 36** | `MainActivity.kt:30` calls bare `enableEdgeToEdge()`, while `themes.xml:5–6` sets deprecated `android:statusBarColor` / `android:navigationBarColor` (ignored on API 35/36!). Risk of dark status-bar icons on `#0A0F14` dark background or gesture-bar overlap on chat input bar. | Call `enableEdgeToEdge(statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT), navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT))`; remove deprecated color items from `themes.xml`; ensure Chat composer uses `imePadding()` + `navigationBarsPadding()` cleanly inside `Scaffold` (`contentWindowInsets`). |
| **Predictive Back Forced ON (`targetSdk 36`)** | On Android 16, `Activity.onBackPressed()` is **no longer invoked** and `KEYCODE_BACK` is not dispatched for gesture/button back. | Use Compose `BackHandler` (`androidx.activity.compose.BackHandler`) for: (1) returning from Models/API tabs -> Chat tab, (2) dismissing Flag/Onboarding modals, and (3) clean back-to-home gesture preview without killing `:engine`. |
| **Large-Screen / Foldable Orientation & Resizability Locks Ignored (`sw >= 600dp`)** | Unfolded **Galaxy Z Fold 8**, **OPPO Find N6**, and tablets ignore `screenOrientation` and `resizeableActivity="false"` on API 36; fold/unfold triggers configuration changes. | Keep Compose layouts adaptive (`BoxWithConstraints` / max content width `840.dp` centered chat column on unfolded screens) and rely on `ViewModel` + isolated `:engine` process so fold/unfold never interrupts active token streaming! |
| **`16 KB` Page Size Enforcement (2026 Hard Gate)** | Already passing (`zipalign -c -P 16 4`, `LOAD Align 0x4000`, `libq4_dsp_skel.so` in `assets/hexagon/v81/`, `extractNativeLibs="false"`). | Keep CI gate enforcing `0x4000` on every `.so` and `0` Hexagon ELFs under `lib/` on every release! |

### 4.2 Google Play Reviewer Testing on Non-Snapdragon Pixel Devices & Generative AI Policy

**THE #1 REAL-WORLD REJECTION VECTOR FOR 35B ON-DEVICE LLM APPS:**
Google Play's human policy reviewers and automated Firebase Pre-Launch test rigs predominantly run **Google Pixel phones (`Tensor`, `8–12 GB` RAM, NO Qualcomm Hexagon CDSP)** on limited review windows (`~3–5 minutes` per app!).

Consider what happens if a Google Play reviewer installs `Harmony: Chat with Qwen4` on a Pixel 9 / 10 (`12 GB` Tensor):
1. They open the app and tap "Continue" on the AI disclaimer.
2. They see **"Download Qwen4 (`21 GB`)"** — a Play reviewer will **NOT** download `21 GB` during a 4-minute manual review, AND if they click through to Chat without a model, they cannot generate a response to verify:
   - Core app functionality (Play **Broken Functionality** policy), AND
   - The **mandatory Generative AI in-app Flag/Report button** on an assistant response (Play **AI-Generated Content** policy)!

**Bulletproof 3-Part Play Submission Strategy (`GO`):**
1. **Play Console Device Catalog RAM Filtering (Stops 1-Star OOM Flood):**
   - In Play Console -> **Monitor and improve > Reach and devices > Device catalog > Excluded devices > Manage exclusion rules**, add an exclusion rule: **`RAM < 12 GB`** (or `< 10 GB` if shipping a smaller optional CPU model; excluding `< 12 GB` cleanly blocks 4/6/8 GB budget phones while keeping **Pixel 9 Pro / 10 Pro `12–16 GB`**, **Samsung S25U/S26U/Fold8 `12–16 GB`**, **Xiaomi 15U/17U `16 GB`**, **OnePlus 13/15 `12–24 GB`**, **OPPO Find N6 `16 GB`**, and **RedMagic 11 Pro `16–24 GB`** fully eligible!).
   - Keep `abiFilters += "arm64-v8a"` so 32-bit `armeabi-v7a` devices are automatically excluded.
2. **Instant Reviewer-Testable Experience on Pixel / Non-Snapdragon Devices (Zero Dead End!):**
   - On the first-launch screen (and in Chat when no `21 GB` model is downloaded yet), offer **two clean secondary paths** right below `"Download Qwen4 (21 GB)"`:
     - **Path A — "Connect Local / LAN OpenAI Server" (`http://...`):** Allows users on ANY phone (including Tensor/Exynos/8 GB devices) to use Harmony as a fast local client for a desktop/Termux/Ollama/Harmony server.
     - **Path B — "Try Interactive Offline Preview" (Sample Conversation Seed):** Inserts 1 clearly badged sample offline Qwen4 exchange (`"Offline Preview — Download Qwen4 for live local generation"`) into the Chat UI so any user OR Google Play reviewer can immediately inspect the `<think>` collapsible block, Copy/Share controls, and **test the mandatory in-app Flag/Report Output modal in 10 seconds with 0 GB downloaded!**
3. **Play Console Metadata Polish (`android/play-store/`):**
   - **App Access Declaration:** Explicitly instruct Google Play reviewers: *"Harmony runs 35B-parameter Qwen4 locally on Snapdragon Hexagon NPU / ARM64 CPU (requires ~21 GB download on supported 12–16 GB devices). To immediately inspect the Chat UI and mandatory in-app AI Output Flag/Report flow without waiting for a 21 GB download on non-Snapdragon test devices, tap 'Try Offline Preview' on the welcome card, or enter any OpenAI-compatible test endpoint in API & Tools."*
   - **`specialUse` FGS Demo Video Checklist:** Existing [`play-store/FGS_SPECIAL_USE_DECLARATION.md`](https://github.com/midhatn/harmony-android/blob/main/play-store/FGS_SPECIAL_USE_DECLARATION.md) (in `midhatn/harmony-android`) is already strong — ensure the recorded 45–60 s real-device unlisted YouTube video explicitly shows: (1) user-initiated tap to start `:engine`, (2) notification shade showing persistent notification + live `MemAvail` + `"Stop & Unload"` action, (3) background switch to Termux/Hermes streaming tokens while Harmony is backgrounded, and (4) tapping `"Stop & Unload"` dismissing the FGS cleanly! Also verify **Zero `FOREGROUND_SERVICE_DATA_SYNC`** remains anywhere in the merged `play` manifest (`merged_manifests/playRelease/AndroidManifest.xml`).

---

## 5. Prioritized P0 / P1 Implementation Matrix

| Priority | Work Item | Exact Files to Touch | Exact Android / C APIs | Verification Gate |
| :---: | :--- | :--- | :--- | :--- |
| **`P0-1`** | **Fix `21 GB` Background Download Survival (UIDT Primary + Progress/Cancel Bus + API 31–33 `setForeground`)** | `ModelRepository.kt`, `ModelDownloadWorker.kt`, `HarmonyViewModel.kt` | `JobInfo.Builder.setUserInitiated(true)`, `setEstimatedNetworkBytes()`, `JobService.setNotification()`, `JobScheduler.cancel(jobId)`, `CoroutineWorker.setForeground(ForegroundInfo)` (API <= 33 only) | JUnit test verifying UIDT progress flow + `cancelDownload()` cancels `JobScheduler` ID; real-device `>15 min` background download test surviving screen-off without `STOP_REASON_TIMEOUT`. |
| **`P0-2`** | **Add `ApplicationExitInfo` (`REASON_LOW_MEMORY`) Self-Healing & `setProcessStateSummary()` Breadcrumbs** | `HarmonyEngineService.kt`, `EngineState.kt`, `HarmonyPreferences.kt`, `HarmonyViewModel.kt` | `ActivityManager.setProcessStateSummary(ByteArray)`, `getHistoricalProcessExitReasons()`, `isLowMemoryKillReportSupported()`, `REASON_LOW_MEMORY`, `REASON_CRASH_NATIVE` | JUnit state-machine test simulating `REASON_LOW_MEMORY` (steps down `ramBudgetMb -1024 MiB`, dedupes by timestamp) and `PHASE_PROBE + REASON_CRASH_NATIVE` (caches CPU fallback). |
| **`P0-3`** | **Upgrade Pre-Download FastRPC Probe to 1-Second Live Unsigned PD Self-Test + `AEEStdErr.h` Error Decoder** | `src/android_jni.c`, `src/fastrpc_dl.c`, `EngineState.kt`, `HarmonyEngineService.kt`, `ModelsScreen.kt` | `dlopen("libcdsprpc.so")`, `open("/dev/fastrpc-cdsp")`, `remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE)`, `remote_handle64_open`, `Q4_OP_PING`, `64 KiB` `rpcmem` + `FASTRPC_MAP_FD_EXTENDED` probe (run in `:engine`!) | Verify `<500 ms` probe returns structured `{stage, aee_hex, errno, has_dma40, human_msg}`; verify `0x80000414`, `0x80000415`, `0x80000481`, `0x80000600`, `EACCES` all decode to actionable messages. |
| **`P0-4`** | **Harden `MemoryGuard` Against OEM Virtual RAM + Add Idle Auto-Unload vs `"Keep Loaded"` Toggle** | `EngineState.kt`, `HarmonyEngineService.kt`, `HarmonyPreferences.kt`, `HarmonyApp.kt` (`Application.onTrimMemory`) | Parse `/proc/meminfo` (`MemTotal`, `MemAvailable`, `SwapTotal`, `SwapFree`) + `/proc/self/status` (`VmSwap`); `onTrimMemory(TRIM_MEMORY_UI_HIDDEN)`; idle timer (`15 min` default) vs `keepLoadedForAgents` | JUnit tests for 8 GB (blocked), 12 GB (`<= 6.5 GiB` `dma40` cap even if `SwapTotal = 8 GB`), 16 GB (full `V4_fitq_10g`); verify `:engine` auto-unloads after idle timeout when toggle OFF. |
| **`P0-5`** | **Storage Pre-Allocation (`StorageManager`), Contextual `POST_NOTIFICATIONS` & Metered Cellular Guard** | `ModelRepository.kt`, `MainActivity.kt`, `ChatScreen.kt`, `ModelsScreen.kt` | `StorageManager.getAllocatableBytes(uuid)`, `allocateBytes(uuid, bytes)`, `ConnectivityManager` `NET_CAPABILITY_NOT_METERED`, contextual `POST_NOTIFICATIONS` launcher | Verify `POST_NOTIFICATIONS` is NOT requested on frame 1 of `onCreate()`; verify metered-cellular confirmation dialog blocks accidental 21 GB 5G charges; verify `getAllocatableBytes()` fallback to `StatFs`. |
| **`P0-6`** | **Google Play Reviewer Pixel Mode + Play Console Device Catalog Exclusion Config** | `ChatScreen.kt`, `ModelsScreen.kt`, `android/play-store/STORE_LISTING.md` (+ Play Console UI) | Play Console **Device Catalog -> Excluded devices -> `RAM < 12 GB`**; BYO OpenAI endpoint + Offline Preview seed exposing full Chat & AI Flag modal in `<10 s` | Test on an Android 16 x86_64/ARM64 Pixel emulator with `0` downloaded weights: verify zero crash, hardware badge accurate, Offline Preview lets reviewer click Flag -> Hide & Redact in 2 taps! |
| **`P1-1`** | **Android 16 (API 36) Edge-to-Edge Dark Bars, Predictive Back & Foldable Layout Polish** | `MainActivity.kt`, `themes.xml`, `HarmonyApp.kt`, `ChatScreen.kt` | `enableEdgeToEdge(SystemBarStyle.dark(TRANSPARENT), ...)`, Compose `BackHandler`, `imePadding()`, adaptive `widthIn(max = 840.dp)` for `sw >= 600dp` | Verify on Android 16 emulator (phone + unfolded tablet/foldable `sw >= 600dp`): crisp white status icons on `#0A0F14`, zero IME overlap, smooth predictive-back gesture animation. |
| **`P1-2`** | **Play-Safe OEM Background Survival Helper (`One UI`, `HyperOS`, `OxygenOS/ColorOS`, `RedMagic`)** | `ApiIntegrationsScreen.kt`, `HarmonyEngineService.kt` | Read-only `PowerManager.isIgnoringBatteryOptimizations(pkg)`, `Build.MANUFACTURER` match, `Settings.ACTION_APPLICATION_DETAILS_SETTINGS` (**ZERO `REQUEST_IGNORE_BATTERY_OPTIMIZATIONS` permission!**) | Verify merged `playRelease` `AndroidManifest.xml` contains ZERO `REQUEST_IGNORE_BATTERY_OPTIMIZATIONS`, ZERO `FOREGROUND_SERVICE_DATA_SYNC`, ZERO `MANAGE_EXTERNAL_STORAGE`. |

---

## 6. Primary-Source Citations & Verification Index

1. **Android 14 / 15 / 16 Platform & NDK Official Documentation:**
   - `ApplicationExitInfo` (`getHistoricalProcessExitReasons`, `REASON_LOW_MEMORY`, `isLowMemoryKillReportSupported`, `setProcessStateSummary`): `https://developer.android.com/reference/android/app/ApplicationExitInfo` & `https://developer.android.com/reference/android/app/ActivityManager#setProcessStateSummary(byte[])`
   - `ComponentCallbacks2` / `onTrimMemory` API 34/35 Deprecations (`TRIM_MEMORY_RUNNING_*` no longer delivered): `https://developer.android.com/reference/android/content/ComponentCallbacks2`
   - User-Initiated Data Transfer Jobs (`RUN_USER_INITIATED_JOBS`, `setUserInitiated`, `setNotification`) vs. `WorkManager`: `https://developer.android.com/develop/background-work/background-tasks/uidt`
   - `StorageManager.getAllocatableBytes()` & `allocateBytes()`: `https://developer.android.com/reference/android/os/storage/StorageManager#getAllocatableBytes(java.util.UUID)`
   - Android 16 (API 36) Behavior Changes (`windowOptOutEdgeToEdgeEnforcement` disabled, Predictive Back forced on, Large-Screen Orientation/Resizability): `https://developer.android.com/about/versions/16/behavior-changes-16`
   - Android Memory Management / `mmd` zRAM Writeback & `CachedAppOptimizer`: `https://source.android.com/docs/core/perf/low-ram`
2. **Qualcomm FastRPC Primary Sources:**
   - Official Qualcomm `AEEStdErr.h` (`DSP_AEE_EOFFSET = 0x80000400`, exact hex offsets `0x80000414`, `0x80000415`, `0x80000481`, `0x8000040D`, `0x80000600`, `39`, `104`, `114`): `https://github.com/quic/fastrpc/blob/main/inc/AEEStdErr.h`
   - Harmony Real-Silicon FastRPC & Memory Findings: [`docs/NO_GO_GRAVEYARD.md`](../NO_GO_GRAVEYARD.md) (`NG-ISA-08`, `NG-HW-04`, `NG-HW-07`, `NG-ODIR-DMABUF`, `NG-FASTRPC-10S-WDOG`, `NG-SYS-03`).
3. **OEM Power-Management & Live Snapdragon APK Evidence:**
   - OEM Background Killer Tracking (Samsung One UI, Xiaomi HyperOS, OnePlus OxygenOS / OPPO ColorOS `OplusHansManager`): `https://dontkillmyapp.com/`
   - `int3ks/BigMoeOnEdge-Snap` (`v8.11`, Apache-2.0, live `SM8850` Honor MagicPad 3 Pro & `SM8750` Samsung Galaxy S25 Ultra empirical findings on RAM Plus swap collapse, `appCategory="game"` GOS throttling, `MemoryWatch`, `AutoCores`): `https://github.com/int3ks/BigMoeOnEdge-Snap`
4. **Google Play Store 2025–2026 Policies & Console Controls:**
   - Play Console Device Catalog & RAM / SoC Exclusion Rules + `device-targeting-config`: `https://support.google.com/googleplay/android-developer/answer/7353455` & `https://developer.android.com/google/play/guides/device-targeting`
   - Battery Optimization Exemption Policy (`REQUEST_IGNORE_BATTERY_OPTIMIZATIONS` restriction): `https://developer.android.com/training/monitoring-device-state/doze-standby#support_for_other_use_cases`
   - AI-Generated Content Policy & Foreground Service Permissions: `https://support.google.com/googleplay/android-developer/answer/13986130` & `https://support.google.com/googleplay/android-developer/answer/13392821`
