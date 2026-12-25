<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Play Compliance, Privacy & 3-Repo Security Boundary

This document defines Harmony's **100% on-device privacy guarantee**, the **Zero-Developer-Options 5-Pillar Consumer Default** shipped across both Google Play and GitHub Sideload builds, the compile-time isolation boundary for **Sideload-Only Advanced Mode**, and the **3-repository keyless Sigstore OIDC provenance chain**.

---

## 1. 100% On-Device Privacy & Offline Guarantee

Harmony's core intelligence — `Qwen4-35B-A3B` LLM, `Q4V1` 27L Vision, `FLUX.2-klein-4B` / `Ming-Image-0.2-Design` Image generation, and `Waraqa v1` Arabic OCR — executes **100% locally** on Snapdragon Hexagon NPU, Adreno GPU, and ARM64 CPU:

- **Zero Telemetry & Zero Cloud Inference:** `0` analytics SDKs, `0` crash-reporting beacons, `0` cloud LLM fallback paths.
- **Strict Loopback API Default:** The embedded OpenAI-compatible HTTP/SSE server (`src/http_server.c`) binds exclusively to `127.0.0.1` unless explicitly reconfigured by the local user.
- **Explicit Opt-In Network Scope:** Network I/O occurs strictly on explicit user actions:
  1. Model weight downloads against the hardcoded HTTPS allowlist verified by exact 64-char hex `SHA-256` ([`docs/hf_release/MANIFEST_SCHEMA.md`](hf_release/MANIFEST_SCHEMA.md)),
  2. User-configured remote MCP servers (`@pc`/`@mac`/`@server`) over private LAN ECDSA TLS+TOFU or Tailscale Serve ([`UNIVERSAL_MCP_ARCHITECTURE.md`](UNIVERSAL_MCP_ARCHITECTURE.md)), or
  3. Explicit user-initiated WebView CUA research sessions bounded by the Task Capability Envelope (§2.3).
- **Zero Cloud Backup Leakage:** `android:allowBackup="false"` in `AndroidManifest.xml` prevents Android Auto Backup from copying local conversations, `.q4state` checkpoints, or SQLite agent ledgers off-device.

---

## 2. Zero-Developer-Options 5-Pillar Consumer Default (`play` & `sideload`)

Both the Google Play (`play`) and GitHub Release (`sideload`) flavors deliver the full consumer multi-agent experience **with zero Developer Options, zero ADB, zero Shizuku, zero `AccessibilityService`, and zero `VirtualDisplay`**.

### 2.1 Permission & Manifest Gate (`PLAY_PERMS = 11`, `FORBIDDEN_PERMS_COUNT = 0`)

The `play` flavor (`app/src/play/AndroidManifest.xml`) explicitly strips every forbidden permission via `tools:node="remove"` and is gated in CI by an automated merged-manifest assertion (**`PLAY_PERMS = 11`**, **`FORBIDDEN_PERMS_COUNT = 0`**). Starting in **`v3.0`**, Harmony adds runtime opt-in foreground-only **`RECORD_AUDIO`** plus normal zero-prompt **`MODIFY_AUDIO_SETTINGS`** (required so `AudioManager.MODE_IN_COMMUNICATION` activates Android 15/16 hardware speakerphone AEC instead of silently staying in `MODE_NORMAL`) for Day-One Full-Duplex Barge-In Voice ([`AUDIO_VOICE_ARCHITECTURE.md`](AUDIO_VOICE_ARCHITECTURE.md)). Audio is processed 100% on-device with zero off-device transmission and zero third-party analytics/STT SDKs -> Play Data Safety declares **No audio data collected or shared**, and declining `RECORD_AUDIO` falls back cleanly to zero-permission `RecognizerIntent` + SAF `audio/*`:

| Permission Category | `play` Flavor Status | Enforcement Mechanism |
| :--- | :---: | :--- |
| `RECORD_AUDIO` *(opt-in foreground-only)* | **Runtime Opt-In (`10` of `11`)** | Declared with `<uses-feature android:name="android.hardware.microphone" android:required="false" />`; prominent first-time on-device disclosure before runtime prompt; `AudioRecord` bound strictly to foreground `LiveVoiceDialog` lifecycle (`ON_STOP` / screen-lock immediate release); zero off-device audio transmission; automatic zero-perm fallback if declined |
| `MODIFY_AUDIO_SETTINGS` *(normal, zero-prompt)* | **Normal (`11` of `11`)** | Required for `AudioManager.MODE_IN_COMMUNICATION` + API 31+ `setCommunicationDevice()` hardware speakerphone/BT AEC routing (always restored via `clearCommunicationDevice()` on teardown / `ON_STOP`) |
| `FOREGROUND_SERVICE_MICROPHONE` | **Forbidden (`0`)** | Never declared; zero background microphone capture |
| `CAMERA` | **Removed (`0`)** | Explicit `tools:node="remove"` in `app/src/play/AndroidManifest.xml`; photo selection delegates via Android system Photo Picker |
| `MANAGE_EXTERNAL_STORAGE` | **Removed (`0`)** | Explicit `tools:node="remove"`; SAF + app-private `noBackupFilesDir` used instead |
| `REQUEST_INSTALL_PACKAGES` | **Removed (`0`)** | Explicit `tools:node="remove"` (no self-updater in Play build) |
| `com.termux.permission.RUN_COMMAND` | **Removed (`0`)** | Explicit `tools:node="remove"` |
| `AccessibilityService` / `SYSTEM_ALERT_WINDOW` / `QUERY_ALL_PACKAGES` / Location | **Absent (`0`)** | Never declared in `main` or `play` manifests |
| `libcdsprpc.so` native library grant | **Optional (`required="false"`)** | `<uses-native-library android:name="libcdsprpc.so" android:required="false" />` for Android 12+ FastRPC namespace compliance |

### 2.2 March 2026 Google Play Wake-Lock & Background Execution Compliance

- **Zero Screen-Off Background Wake Locks:** Harmony never holds indefinite `PARTIAL_WAKE_LOCK` across screen-off idle periods for unattended agent loops.
- **Cooperative Screen-Lock Pause:** When the display locks, background `P1`/`P2` agents cooperatively yield via `q4_preempt_ctrl_t` (`Q4_PREEMPT_THERMAL_PAUSE`, [`PARALLEL_MULTI_AGENT_ABI.md`](PARALLEL_MULTI_AGENT_ABI.md)) unless the user has explicitly initiated a foreground user-visible task (`FOREGROUND_SERVICE_SPECIAL_USE` / Android 14+ `RUN_USER_INITIATED_JOBS` for `>= 1 GiB` model downloads).
- **Thermal Headroom Gate:** Heavy exclusive NPU/GPU pipelines obey an asymmetric `5 s` earned-recovery thermal hysteresis gate, backing off immediately on severe thermal readings and reopening only after sustained healthy headroom.

### 2.3 Play-Safe Multi-Tab WebView CUA & NOCA 4-Table SQLite WAL FSM

Instead of requesting intrusive OS-wide `AccessibilityService` or screen-capture permissions, Harmony's default Web agent runs inside **100% Play-compliant sandboxed in-app WebView tabs** (`WebViewCuaWorker.kt`) orchestrated by the **NOCA Deterministic SQLite WAL 4-Table FSM** (`AgentDatabase.kt`, `ParallelAgentOrchestrator.kt`):

1. **4-Table WAL Schema (`tasks`, `steps`, `requests`, `events`):**
   - Strictly **zero LLM, network, or WebView I/O inside SQLite transactions**.
   - Bounded compact context ledger (`BRIEF=240`, `EVIDENCE=2000`, `TAIL=3`) prevents raw DOM or screenshot bloat.
2. **Task Capability Envelope (Pre-Untrusted-Content Lock):**
   - Locks allowed target domains, permitted MCP `@handles`, and risk tier (`READ_ONLY` / `DRAFT` / `COMMIT`) strictly from the **user's original prompt** *before* ingesting any untrusted web DOM or remote MCP output.
   - Any domain or handle outside the locked envelope is rejected fail-closed.
3. **Sandboxed Multi-Tab WebView Guardrails:**
   - Extracts compact Set-of-Mark `[1]..[N]` interactive controls (`button`, `a`, `input`, `select`) with normalized English + Arabic labels.
   - **Hard Denylist:** Blocks password fields, payment/credit-card/banking inputs, and `javascript:` URLs unconditionally.
   - **Prompt-Injection Fencing:** Wraps all extracted DOM text in randomized-nonce `<untrusted_web_output>` tags.
   - **Human-in-the-Loop Commit Gate:** Always pauses for explicit user confirmation before any form submission or state-changing click.
4. **`uncertain_call_id` No-Blind-Replay Rule:**
   - If a crash, preemption, or network timeout interrupts an in-flight side-effecting tool call, NOCA never silently replays it — it latches `RECONCILE_REQUIRED` for explicit user inspection.
5. **Physical-Touch Kill Switch (`< 10 ms`):**
   - A prominent red **Stop All** control cancels active background coroutines, WebView loads, pending MCP calls, and NPU leases in `< 10 ms`, records an audit row in SQLite `events`, and stays pinned to physical LTR gravity for consistent muscle-memory tapping even in Arabic RTL layouts.

### 2.4 Hardware Lease & Play `16 KB` Native Binary Compliance

All five Play ARM64 JNI shared libraries are audited for **`PT_LOAD p_align == 0x4000`** (`16 KB` Android 16 page alignment), **`0` vendor `DT_NEEDED`**, **`0` `RPATH`/`RUNPATH`**, frozen JNI export tables, and uncompressed `16 KB`-aligned APK/AAB packaging (`zipalign -c -P 16 4`, `ELF32_IN_LIB = 0` — Hexagon ELF32 skeletons reside strictly in `assets/hexagon/{v79,v81,v85}/`):

| ARM64 Play JNI Library | Frozen Export Surface | ELF Compliance Gate |
| :--- | :--- | :--- |
| `libharmony_engine.so` (`src/`) | **`11` `Java_*` (`13` total exports)** (`11` `HarmonyNative_native*` + `JNI_OnLoad`/`Unload`) | `4/4 PT_LOAD 0x4000`, `0` vendor `DT_NEEDED`, `0` `RPATH`/`RUNPATH` |
| `libharmony_image_engine.so` (`src_img/`) | **`5` `Java_*` (`7` total exports)** (`5` `HarmonyImageNative_nativeImage*` incl. `nativeImageGenerateLayered` + `JNI_OnLoad`/`Unload`) | `4/4 PT_LOAD 0x4000`, `0` vendor `DT_NEEDED`, `0` `RPATH`/`RUNPATH` |
| `libharmony_ocr_engine.so` (`src_ocr/`) | **`7` `Java_*` (`9` total exports)** (`7` `WaraqaNativeBridge_native*` incl. `nativeExportSearchablePdf` + `JNI_OnLoad`/`Unload`) | `16 KB PT_LOAD 0x4000`, `0` vendor `DT_NEEDED`, `0` `RPATH`/`RUNPATH` |
| `libharmony_reflex_engine.so` (`src_reflex/`) | **`17` `Java_*` (`19` total exports)** (Tier-0 `Qwen3.5-0.8B` Reflex multi-slot bridge + `JNI_OnLoad`/`Unload`) | `4/4 PT_LOAD 0x4000`, `0` vendor `DT_NEEDED`, `0` `RPATH`/`RUNPATH` |
| `libharmony_audio_engine.so` (`src_audio/`) | **`11` `Java_*` (`11` total exports)** (`5` session/WAV + `6` zero-disk full-duplex VAD/PCM16/`50 Hz` streaming/`nativeTtsAbort`) | `16 KB PT_LOAD 0x4000`, `0` vendor `DT_NEEDED`, `0` `RPATH`/`RUNPATH` |

- Exclusive NPU transitions between `Qwen4` and `FLUX.2`/`Ming-Image` use a fail-closed `FAULT_RECONCILE` state machine that blocks dispatch until physical release is confirmed.
- Offline full-duplex audio (`libharmony_audio_engine.so`), Waraqa OCR (`libharmony_ocr_engine.so`), and Tier-0 Reflex (`libharmony_reflex_engine.so`) execute on ARM64 CPU cores and never force a `Qwen4` NPU unload.

---

## 3. Sideload-Only Advanced Mode (Compile-Time Flavor Isolation)

Power-user capabilities incompatible with Google Play Store policies are **physically isolated at compile time** under the `sideload` Gradle source set (`app/src/sideload/`):

| Boundary Property | `play` Flavor (Google Play `.aab`) | `sideload` Flavor (GitHub Release `.apk`) |
| :--- | :--- | :--- |
| **Source Set Inclusion** | `app/src/main/` + `app/src/play/` ONLY (`app/src/sideload/` is **never compiled or linked**) | `app/src/main/` + `app/src/sideload/` |
| **Zero-Dev-Options Default** | Enabled by default (`100%` of Play features) | Identical Zero-Dev-Options default out of the box |
| **Storage Access** | SAF + app-private storage (`0` `MANAGE_EXTERNAL_STORAGE`) | Optional opt-in `MANAGE_EXTERNAL_STORAGE` for zero-copy `/sdcard` & Termux model sharing |
| **Advanced Mode Visibility Gate** | **Non-existent in binary** | Hidden by default; unlocked **only** when Android `Settings.Global.DEVELOPMENT_SETTINGS_ENABLED == 1` and explicitly enabled by the user |
| **Unit Test & Lint Parity** | `617/617` `testPlayDebugUnitTest` + `lintVitalPlayRelease` PASS | `623/623` `testSideloadDebugUnitTest` PASS |

Because isolation is enforced by Gradle source sets rather than a runtime `if` flag inside shared code, Google Play static scanners and end users can independently verify that restricted sideload permissions and code paths do not exist in the Play `.aab`.

---

## 4. 3-Repository Keyless OIDC Sigstore Provenance Chain

All three Harmony repositories publish cryptographic **SLSA Build Provenance Attestations** using GitHub Actions **keyless OIDC** (`actions/attest-build-provenance@v2` with `permissions: { contents: read, id-token: write, attestations: write }` — **zero long-lived signing keys, passwords, or repository secrets**):

| Repository | Release Attestation Workflow | Attested Release Subjects | Manifest Integrity Gate |
| :--- | :--- | :--- | :--- |
| **1. `harmony-hexagon-v81`** *(this repo)* | [`.github/workflows/release-attest.yml`](../.github/workflows/release-attest.yml) | `libharmony_{engine,image_engine,ocr_engine,reflex_engine,audio_engine}.so`, `libq4_dsp_skel{,_v79,_v85}.so`, `libq4_img_skel{,_v79}.so`, `q4-{npu,img,ocr,reflex,audio}`, `SHA256SUMS.txt` | Strict fail-closed verification of all `15` source-built ELFs + pinned `waraqa_v1_q8.q4ocr` against `SHA256SUMS.txt` (`0` mismatches, `0` unlisted assets) before attesting the `15` compiled ELFs |
| **2. `harmony-android`** | `.github/workflows/release-attest.yml` | Signed/release `.apk` / `.aab` artifacts, `ENGINE_VERSION.json`, `SHA256SUMS.txt` | Strict fail-closed `SHA256SUMS.txt` verification + `ENGINE_VERSION.json` exact SHA-256 pinning to attested Engine `v3.0.1` (`9c08938`) binaries |
| **3. `midhatn/harmony_mcp`** | `.github/workflows/release-attest.yml` | Pure-Go `CGO_ENABLED=0` `v1.2.0` Windows/macOS/Linux `harmony-mcp` archives & `checksums.txt` | Built cleanly & verified against `checksums.txt` before Sigstore OIDC attestation via `actions/attest-build-provenance@v2` |

### End-to-End Local Artifact Verification

Any user or auditor can cryptographically verify a downloaded release binary against GitHub's Sigstore transparency log with a single command:

```bash
# Verify SHA-256 manifest locally
sha256sum -c --strict SHA256SUMS.txt

# Verify keyless Sigstore OIDC build provenance against the publishing repository owner
gh attestation verify <downloaded-artifact> --owner <repository-owner>
```

---

## 5. Cross-References

- Offline bilingual Full-Duplex Voice & `Q4AU` v1 architecture: [`AUDIO_VOICE_ARCHITECTURE.md`](AUDIO_VOICE_ARCHITECTURE.md)
- Build-time static ASM/ELF/simulator/SPIR-V verification gates & TCB: [`TRUST.md`](../TRUST.md)
- Bidirectional Universal MCP protocol & security specification: [`UNIVERSAL_MCP_ARCHITECTURE.md`](UNIVERSAL_MCP_ARCHITECTURE.md)
- Parallel Multi-Agent Phase 3 C11 ABI & preemption contract: [`PARALLEL_MULTI_AGENT_ABI.md`](PARALLEL_MULTI_AGENT_ABI.md)
- Model Hub SHA-256 manifest & URL allowlist schema: [`hf_release/MANIFEST_SCHEMA.md`](hf_release/MANIFEST_SCHEMA.md)

---

## License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE).
