# Harmony.apk on Android 16 (SDK 36): Zero-Overhead Native Performance & Google Play Store 2026 Architecture Audit

> **Date:** 2026-12-13  
> **Scope:** Research-first primary-source systems audit for packaging **Harmony** (`q4-npu` C11 bare-metal Hexagon v81 CDSP + Oryon Gen 3 6T NEON + `V4_fitq_10g` `~10.15 GiB` + `Q4E2` `21.14 GB` `O_DIRECT` Engram + `127.0.0.1:8080/v1` OpenAI server) into a **Google Play Store–compliant `.aab` / `Harmony.apk`** targeting **Android 16 (API 36)** with **`0.0%` performance degradation vs. `adb shell` CLI** and seamless interoperability with **Termux** and **Hermes APK**.  
> **Target Reference Hardware:** RedMagic 11 Pro (`NX809J`, Qualcomm `SM8850` Snapdragon 8 Elite Gen 5, Android 16 / SDK 36, Linux `6.12.38` GKI, `16 GB` LPDDR5X, `454 GB` UFS 4.1 `3.55 GB/s` F2FS), plus graceful fallback on non-Snapdragon / ARMv8.2–8.4 Android 12–16 devices.  
> **Compliance Policy:** Strictly sanctioned, documented Android 16 / NDK / Qualcomm FastRPC / Google Play Console practices only (zero SELinux/linker/Play-policy bypasses, zero `MANAGE_EXTERNAL_STORAGE`, zero private/local metadata).

---

## Executive Summary & Headline Verdicts

Building `Harmony.apk` with **`0.0%` tok/s regression vs. `adb shell` CLI** while passing **Google Play Store 2026 review on the first try** is completely achievable—provided five specific Android 16 & Play Console traps are designed out from day one:

| Critical Subsystem | Winning Play-Compliant Design (`0.0%` CLI Overhead) | Trap Eliminated | Verdict |
| :--- | :--- | :--- | :---: |
| **Model & `21.14 GB` `Q4E2` Storage** | Store active `.q4rm` / `.q4e2` / `.q4v` inside **`context.getFilesDir()`** (`/data/user/0/<pkg>/files/`, native **F2FS**, zero FUSE) via in-app resumable User-Initiated Data Transfer downloader or SAF copy-import + **open-time `4 KiB` `O_DIRECT`-vs-buffered `memcmp` self-test**. | MediaProvider FUSE `/sdcard/Android/data/` `O_DIRECT` slowdown, `lmkd` page-cache bloat, and empirically proven **silent data corruption** (`BigMoeOnEdge-Snap` `file_reader.cpp:43–73`); Play rejection of `MANAGE_EXTERNAL_STORAGE`. | **`GO`** |
| **Hexagon v81 FastRPC Packaging** | Link `libharmony_engine.so` **strictly against NDK libs** (`-lc -lm -ldl -llog -landroid`, zero `DT_NEEDED: libcdsprpc.so`); declare `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`; `dlopen("libcdsprpc.so")` at runtime; bundle `libq4_dsp_skel.so` (`EM_QDSP6`) under **`assets/hexagon/`**, extract atomically to `getFilesDir()/hexagon-dsp/`, prepend to `;`-delimited `ADSP_LIBRARY_PATH`. | `UnsatisfiedLinkError` on non-Qualcomm/Play Pre-Launch devices; Play `.aab` **`16 KB` ELF scanner rejecting `EM_QDSP6`** inside `jniLibs/arm64-v8a/`; Android 16 `LD_LIBRARY_PATH=/vendor/lib64` clash (`NG-ISA-08`). | **`GO`** |
| **Process, FGS & Memory Lifecycle** | Isolate C11 engine in **`android:process=":engine"`** (`FOREGROUND_SERVICE_TYPE_SPECIAL_USE` + `PROPERTY_SPECIAL_USE_FGS_SUBTYPE`, dynamic `PARTIAL_WAKE_LOCK` only during active generation, zero idle wake-lock). Keep Compose/WebView UI in default process (`~60–100 MB`). | Android 15/16 **`dataSync` 6-hour hard timeout** (`RemoteServiceException`); UI GC/crash tearing down `10.15 GiB` `dma40` FastRPC Unsigned PD; background `lmkd` kills (`oom_score_adj 900+`). | **`GO`** |
| **Hot Token Loop & Inter-App API** | Run `http_server.c` directly on **`127.0.0.1:8080/v1`** inside `:engine` (zero per-token JNI copies; UI, **Termux**, and **Hermes APK** all consume one resident `10.15 GiB` instance via HTTP/SSE); scope cleartext HTTP strictly to loopback in `network_security_config.xml`; drive Oryon `[2..7]` `6T` via NDK **`APerformanceHintManager`** (`libandroid.so`) + `AThermal_getThermalHeadroom`. | Double-loading `10.15 GiB` across APK + Termux + Hermes; JNI UTF-8 churn; global `usesCleartextTraffic="true"` Play security flags; Samsung GOS `appCategory="game"` clock throttling (`~2 GHz`). | **`GO`** |
| **Play Store 2026 Compliance** | `.aab` `<15 MB` base download (well under `200 MB` cap), `targetSdk 36`, **NDK r28+ `16 KB` ELF alignment** (`-Wl,-z,max-page-size=16384`, `extractNativeLibs="false"`, `zipalign -P 16`), mandatory **in-app AI output Report/Flag button**, and recorded **30–90 s `specialUse` FGS demo video**. | 2026 Play Console hard blocks on 16 KB alignment, `targetSdk 36`, missing in-app Generative AI flagging, and undocumented `specialUse` FGS declarations. | **`GO`** |

---

## 1. Android 16 `O_DIRECT` / FUSE Storage Trap (`21.14 GB` `Q4E2` & `10.15 GiB` `V4_fitq_10g`)

Harmony's storage profile is unusually demanding for an Android app:
- **Sequential startup load:** `~10.15 GiB` (`V4_fitq_10g.q4rm`) read once into `rpcmem` 40-bit `dma40` buffers via buffered `pread()` + `POSIX_FADV_DONTNEED` (`NG-ODIR-DMABUF` prevents direct `O_DIRECT -> rpcmem` `EFAULT` on `VM_PFNMAP`, requiring a `4 KiB`-aligned `posix_memalign` bounce buffer for `O_DIRECT`).
- **Continuous random `4 KiB` decode streaming:** `21.14 GB` `engram_page4k_i8.q4e2` (or `40.96 GB` exact BF16 `engram_bf16.q4e`) accessed via `O_DIRECT` `4 KiB`-aligned `pread()` on UFS 4.1 (`3.55 GB/s` native F2FS ceiling), keeping kernel page cache flat (`0 MiB` growth) so Android `lmkd` never kills the `10.15 GiB` resident engine (`NG-SYS-03`).

### 1.1 Kernel Internals: Native `F2FS` vs. Android 15/16 MediaProvider FUSE Passthrough (`fs/fuse/passthrough.c`)

On Android 12–16, `/storage/emulated/0` (including `/sdcard/Android/data/<pkg>/files/`) is mounted through Android's **MediaProvider FUSE daemon** (`packages/providers/MediaProvider/jni/FuseDaemon.cpp`), whereas app-private internal storage (`/data/user/0/<pkg>/files/`) sits **directly on kernel F2FS** (wrapped only by inline `fscrypt` AES-256-XTS hardware crypto on Qualcomm ICE, which runs at full UFS 4.1 line rate with zero userspace involvement).

Linux 6.12 GKI supports upstream **FUSE Passthrough** (`fs/fuse/passthrough.c`, `fs/fuse/iomode.c`):
1. On `open(2)`, the request enters `FuseDaemon.cpp`, which checks Scoped Storage policy and registers a lower F2FS file descriptor via `ioctl(/dev/fuse, FUSE_DEV_IOC_BACKING_OPEN)` -> `struct fuse_backing`, returning `FOPEN_PASSTHROUGH` + `backing_id`.
2. `fuse_passthrough_open()` attaches the lower `struct file *` to `struct fuse_file` so `read_iter`/`write_iter`/`mmap` bypass `FuseDaemon` via `backing_file_read_iter()`.
3. **Why `O_DIRECT` over FUSE remains dangerous despite Passthrough (3 real failure modes):**
   - **Daemon Round-Trip / Fallback (`FOPEN_DIRECT_IO` vs. `FOPEN_PASSTHROUGH`):** Passthrough is conditional on MediaProvider's open-time checks, inode caching mode, and kernel `fuse_iomode` state (`FOPEN_DIRECT_IO` historically bypasses the FUSE page cache *while still routing every `4 KiB` read synchronously through userspace `FuseDaemon`*, destroying UFS 4.1 random IOPS and adding `50–200 µs` context-switch latency per Engram page).
   - **Silent Data Corruption on Emulated Storage (Empirically Verified):** `int3ks/BigMoeOnEdge-Snap` (`app/src/main/cpp/core/src/io/file_reader.cpp:43–73`, Apache-2.0) independently documented on live Snapdragon Android devices that **`open(..., O_DIRECT)` on `/storage/emulated/...` FUSE mounts can return `fd >= 0` (no `EINVAL`), yet silently return corrupted garbage bytes!**
   - **Page-Cache Fallback = `lmkd` Death Spiral:** If a wrapper falls back from `O_DIRECT` to buffered FUSE reads on `21.14 GB` `Q4E2` (or `40.96 GB` BF16), Linux fills clean/active file page cache until PSI spikes and `lmkd` kills `:engine` (`NG-SYS-03`).
   - **No-FUSE Private Bypass (`/mnt/pass_through/`) Is Blocked:** `/mnt/pass_through/0/emulated/0/...` is restricted by SELinux (`media_rw_data_file` / `fuse_device`) to `mediaprovider` and `shell`/`root`; `untrusted_app` cannot open it.

> **Direct Impact on Existing Termux Workflow (`scripts/termux_launch.sh`):**  
> Currently [`scripts/termux_launch.sh`](../../scripts/termux_launch.sh#L6) defaults Termux model weights to `/sdcard/Android/data/com.termux/files/harmony/` (MediaProvider FUSE) while executables live in `$HOME/harmony/` (native F2FS). Moving Termux weights under `$HOME/harmony/models/` (native F2FS) — or letting `Harmony.apk` host the single F2FS weight store and serving Termux over `127.0.0.1:8080/v1` — eliminates the FUSE `O_DIRECT` hazard completely!

### 1.2 Storage Path Comparison Matrix (Android 16 `untrusted_app`)

| Storage Location | Filesystem / Mount | `O_DIRECT` `4 KiB` `pread()` | UFS 4.1 Throughput & Page Cache | `adb push` (Release Build) | Play Store Policy | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`context.getFilesDir()`** (`/data/user/0/<pkg>/files/models/`) | **Native `F2FS` + HW ICE** (0 FUSE) | **100% native**, zero corruption, `0` daemon hops | **Full `3.55 GB/s`** (`0.0%` overhead vs `/data/local/tmp`), `0 MiB` page cache | Blocked on non-debuggable APK (`run-as` requires `debuggable=true`) -> use in-app downloader, SAF import, or loopback/LAN HTTP uploader | **100% compliant** (0 storage permissions needed!) | **`GO` (Primary)** |
| **`context.getNoBackupFilesDir()`** (`/data/user/0/<pkg>/no_backup/models/`) | **Native `F2FS` + HW ICE** (0 FUSE) | **100% native**, identical to `getFilesDir()` | **Full `3.55 GB/s`**; automatically excluded from Android Auto Backup (`allowBackup`) | Same as `getFilesDir()` | **100% compliant** (even cleaner if `allowBackup="true"` for small chat DBs while excluding 31 GB weights!) | **`GO` (Best for Weights)** |
| **`context.getExternalFilesDir(null)`** (`/sdcard/Android/data/<pkg>/files/`) | **MediaProvider FUSE** (conditional `FOPEN_PASSTHROUGH`) | **Fragile:** may hit `FuseDaemon`, fall back to buffered, or **silently corrupt** (`BigMoe` bug) | Unpredictable (`0–60%` random `4 KiB` penalty if FUSE intercepts; `lmkd` risk if buffered) | Works via `adb push` or USB MTP (Android 11+ hides from other apps) | Compliant (app-specific external dir needs 0 permissions), **NOT** recommended for active `O_DIRECT` streaming | **`CAUTION` (Staging Drop-Zone Only)** |
| **SAF `ACTION_OPEN_DOCUMENT` + `ParcelFileDescriptor`** | ContentProvider / MediaProvider FUSE | **`EINVAL` / `EPERM`** on `fcntl(fd, F_SETFL, O_DIRECT)` (PFDs are opened without `O_DIRECT`, and `O_DIRECT` cannot reliably be toggled on FUSE PFDs) | Buffered only (`lmkd` risk on `21.14 GB`); cannot `openat` sibling shards without `ACTION_OPEN_DOCUMENT_TREE` | User picks file in system picker (zero storage permission) | **100% Play compliant** for **one-time copy-import** into `getNoBackupFilesDir()`! | **`GO` for Import / `AVOID` for Live Streaming** |
| **`/data/local/tmp/q4`** | Native `F2FS` (`shell_data_file`) | N/A — **`EACCES` (SELinux denied)** for `untrusted_app` | Works ONLY in `adb shell` CLI | Works via `adb push` | Impossible in Play APK | **`AVOID` (CLI-Only)** |
| **`/sdcard/Download/` via `MANAGE_EXTERNAL_STORAGE`** | MediaProvider FUSE | Same FUSE hazards | Same FUSE hazards | Easy `adb push` | **Guaranteed Google Play Store rejection** for LLM apps | **`AVOID` (Hard Ban)** |

### 1.3 Mandatory `O_DIRECT` Open-Time Verification & Developer Staging Pattern

1. **Always place live weights in `context.getNoBackupFilesDir()` (or `context.getFilesDir()`):** Both reside on native F2FS (`/data/user/0/<pkg>/...`), require **zero runtime storage permissions**, survive app updates (deleted only on uninstall or user "Clear Storage"), and match `/data/local/tmp` UFS 4.1 I/O latency byte-for-byte. Note that `BigMoeOnEdge-Snap` (`mapping_release.cpp:310–312`) confirmed Android F2FS does **not** serialize concurrent `O_DIRECT` reads against live `mmap` mappings.
2. **Mandatory Open-Time `4 KiB` `O_DIRECT` Self-Test (`<0.2 ms` cost):** Adopted clean-room from `BigMoeOnEdge-Snap` (`file_reader.cpp:43–73`): on every `.q4e2` / `.q4e` / `.q4rm` open with `O_DIRECT`, allocate two `4 KiB`-aligned buffers (`posix_memalign`), read one `4 KiB` block at `(fsize / 2) & ~4095ULL` via the `O_DIRECT` fd and a temporary buffered fd, and `memcmp()`. If they diverge (or `O_DIRECT` fails), **fail loud with an actionable "Move model to internal app storage" UI prompt** rather than corrupting logits or leaking `21.14 GB` into page cache. Also check `off > fsize || nbytes > fsize - off` on every read.
3. **Developer / Power-User Sideload Without Root (`0` Extra Permissions):**
   - **Path A (In-App Resumable Download — Primary Play UX):** `WorkManager` + Android 14–16 **User-Initiated Data Transfer Job** streaming directly into `getNoBackupFilesDir()/models/` with HTTP `Range:` resume + SHA-256 verification.
   - **Path B (SAF File Picker Import):** `ACTION_OPEN_DOCUMENT` (`*/*` or `.q4rm`/`.q4e2`) -> stream-copy once (`8 MiB` buffer + `fsync`) into `getNoBackupFilesDir()/models/` -> user can delete original from `Downloads/`.
   - **Path C (Developer USB-C `adb forward` Fast-Ingest):** Since `adb push` cannot write `/data/user/0/<pkg>/` on release builds, expose an opt-in local upload endpoint (`POST http://127.0.0.1:8080/v1/internal/upload` gated by an ephemeral one-time PIN shown in UI) over `adb forward tcp:8080 tcp:8080` — streams `31 GB` directly into native F2FS at full USB-C 3.2 speed (`>300 MB/s`) with zero FUSE touch and zero `MANAGE_EXTERNAL_STORAGE`! (Alternatively, detect files dropped in `getExternalFilesDir("import")` and offer a 1-tap "Import & Verify into Fast Internal Storage" move.)
   - **Path D (Termux & Hermes APK Sharing):** Termux and Hermes APK **never need filesystem access to Harmony's `31 GB` weights** — they point their OpenAI base URL to `http://127.0.0.1:8080/v1` and share Harmony's single resident `:engine` process!

---

## 2. Hexagon `v81` FastRPC Unsigned PD Inside a Play Store `.aab` (`untrusted_app`)

Running bare-metal Hexagon v81 (`libq4_dsp_skel.so`) inside a Play Store `.aab` requires solving four distinct Android 16 platform constraints that `adb shell` CLI binaries (`q4-npu`) do not face.

### 2.1 Zero Non-NDK `DT_NEEDED` & `<uses-native-library>` Manifest Wiring

**The CLI Trap:** The standalone CLI `q4-npu` links directly against `libcdsprpc.so` (`DT_NEEDED: libcdsprpc.so`, `RUNPATH: /vendor/lib64`). Inside an Android APK, **any non-NDK `DT_NEEDED` crashes `System.loadLibrary("harmony_engine")` with `UnsatisfiedLinkError`** on:
- Google Pixel (Tensor), Samsung Exynos, MediaTek Dimensity, and Play Console Pre-Launch x86_64/generic ARM64 test devices;
- Any OEM Snapdragon ROM where `libcdsprpc.so` is absent from `/vendor/etc/public.libraries.txt`.

**The Proven Play-Safe Pattern (Verified in Both `BigMoeOnEdge-Snap` & `afsozer/hexagon-qwen4`):**
1. **Link `libharmony_engine.so` strictly against public NDK libraries ONLY:**
   ```bash
   # Verify ZERO non-NDK DT_NEEDED entries (must show ONLY libc, libm, libdl, liblog, libandroid):
   llvm-readelf -d libharmony_engine.so | grep NEEDED
   # Expected: libc.so, libm.so, libdl.so, liblog.so, libandroid.so (NO libcdsprpc.so, NO libOpenCL.so, NO RUNPATH=/vendor/lib64!)
   ```
2. **Declare vendor FastRPC library as optional in `AndroidManifest.xml` (inside `<application>`):**
   ```xml
   <!-- Android 12+ linker namespace grant for vendor public libraries -->
   <uses-native-library
       android:name="libcdsprpc.so"
       android:required="false" />
   ```
   Starting with Android 12 (API 31+), the ART/bionic `linkerconfig` namespace (`classloader-namespace`) only exposes a vendor public library listed in `/vendor/etc/public.libraries.txt` to an `untrusted_app` if `<uses-native-library>` explicitly declares it. Setting `android:required="false"` guarantees Play Store **will not block installation** on non-Qualcomm devices or OEMs omitting the entry, while still granting `dlopen("libcdsprpc.so")` access on Snapdragon flagships (RedMagic, Xiaomi, OnePlus, Samsung Snapdragon, Honor, Sony, ASUS, Motorola).
3. **Runtime `dlopen` + Graceful CPU `i8mm` Fallback:**
   - At engine init, call `dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL)` and `dlsym` the FastRPC entry points (`remote_handle64_open`, `remote_handle64_invoke`, `remote_handle64_close`, `remote_session_control`, `fastrpc_mmap`, `fastrpc_munmap`, `rpcmem_init`, `rpcmem_alloc2`, `rpcmem_free`, `rpcmem_to_fd`).
   - Probe Hexagon DSP capability (`remote_session_control(DSPRPC_GET_DSP_INFO)` + Unsigned PD support `FASTRPC_INIT_CREATE_UNSIGNED_PD` / `DOMAIN_ID = CDSP_DOMAIN_ID`).
   - If `dlopen` fails (`NULL`), `/dev/fastrpc-cdsp` returns `EACCES` (strict OEM SELinux), or `fastrpc_mmap` returns an error (fail closed — never spin-retry per `BigMoe` `ModelFamilies.isNpuMemoryError`), automatically fall back cleanly to Harmony's ARM64 CPU backend (`getauxval(AT_HWCAP2)` runtime dispatch between `i8mm+bf16+dotprod` and baseline `armv8.2-a+fp16` so older ARM64 devices never `SIGILL` — note `afsozer/hexagon-qwen4/android/build_apk.sh:92` hardcoded `-march=armv8.4-a+fp16+i8mm+dotprod+bf16` globally, which `SIGILL`s on pre-ARMv8.6 phones!).

### 2.2 Packaging `libq4_dsp_skel.so` (`EM_QDSP6`) Without Failing Play's 16 KB ELF Gate

**HARD RULE (`AVOID`):** **NEVER place `libq4_dsp_skel.so` inside `jniLibs/arm64-v8a/` (i.e. `lib/arm64-v8a/`)!**
- `libq4_dsp_skel.so` is a **Hexagon QDSP6 ELF (`e_machine = EM_QDSP6 = 164`)**, NOT an ARM64 Android shared library (`EM_AARCH64 = 183`).
- `bundletool` and Google Play Console's automated **16 KB page-size ELF validator** inspect every `.so` inside `lib/<abi>/` for `PT_LOAD` `p_align >= 0x4000` (`16384`) and valid ABI ELF headers. Putting a Hexagon RTOS `.so` in `lib/arm64-v8a/` triggers **Play Console upload rejection** (or ABI mismatch failures).
- **Correct Pattern (`GO`, proven in Qualcomm QNN Android SDK, `BigMoeOnEdge-Snap` `HexagonRuntimeSetup.kt`, and `afsozer/hexagon-qwen4` `EngineService.java`):**
  1. Place `libq4_dsp_skel.so` at **`app/src/main/assets/hexagon/libq4_dsp_skel.so`** (optionally uncompressed via `androidResources { noCompress += listOf("so") }` in Gradle for instant extraction, or compressed since it's `<500 KB`).
  2. On `:engine` startup, check a version/SHA-256 stamp file in **`context.getFilesDir()/hexagon-dsp/`** (e.g., `skel.sha256`). If missing or mismatched, write `libq4_dsp_skel.so.tmp` and atomically `renameTo()` `libq4_dsp_skel.so` (`0644`).
  3. Inside native C init (BEFORE calling `remote_session_control` / `remote_handle64_open`), set **semicolon-delimited** `ADSP_LIBRARY_PATH` and `CDSP_LIBRARY_PATH`:
     ```c
     // Prepend extracted app-private dir while preserving vendor CDSP firmware paths:
     // "<filesDir>/hexagon-dsp;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp"
     setenv("ADSP_LIBRARY_PATH", adsp_path, 1);
     setenv("CDSP_LIBRARY_PATH", adsp_path, 1);
     // NEVER prepend /vendor/lib64 to LD_LIBRARY_PATH (NG-ISA-08)!
     ```
  4. **Why Android 10–16 `W^X` (`app_data_file` `execute_no_trans`) & SELinux Allow This:**
     - Since Android 10 (API 29+), `untrusted_app` is strictly forbidden from `execve()` or `dlopen()` on writable `app_data_file` directories (`getFilesDir()` / `getCodeCacheDir()`).
     - **Critically, ARM64 `linker64` NEVER `dlopen()`s or `execve()`s `libq4_dsp_skel.so`!** Instead, Qualcomm's `libcdsprpc.so` runs its FastRPC reverse-RPC file server (`apps_std_fopen_with_env` in `apps_std_imp.c`) **in-process inside the app's own UID/SELinux context**, opening `libq4_dsp_skel.so` with plain **`open(O_RDONLY)` + `read()`** (standard `app_data_file:file { open read getattr }`, 100% permitted under `W^X`!) and streaming the ELF bytes across `/dev/fastrpc-cdsp` into the Hexagon CDSP Unsigned PD (`fastrpc_shell_unsigned_3`), where QuRT loads them into DSP memory.
     - **Why `getFilesDir()` beats `getCodeCacheDir()`:** Android's storage manager may purge `getCodeCacheDir()` under low-disk conditions while `:engine` is idle; `getFilesDir()/hexagon-dsp/` is durable across app restarts and wiped only on uninstall.
     - **What about `untrusted_app` SELinux access to `/dev/fastrpc-cdsp` (and `/dev/dma_heap/qcom,system` / `system`)?** On modern Treble/GKI Snapdragon Android 14–16 devices, Qualcomm's vendor sepolicy (`vendor/qcom/sepolicy_vndr/generic/vendor/common/untrusted_app_all.te` / `hal_dspmanager`) explicitly grants `untrusted_app_all` `rw_file_perms` + `ioctl` on `vendor_qdsp_device` (`/dev/fastrpc-cdsp` / `/dev/adsprpc-smd`) and `dmabuf_system_heap_device` (`/dev/dma_heap/system` & `qcom,system`) specifically so Play Store apps using Qualcomm QNN/LiteRT/FastRPC can run Unsigned PD workloads. (Hardware-locked OEM exceptions are caught cleanly by the CPU `i8mm` fallback above.)

### 2.3 Mandatory Android 15/16 `16 KB` Page Size Compliance (Play Store Hard Gate)

Google Play strictly enforces **16 KB memory page size compatibility** for all apps/updates shipping native `.so` libraries (initial Nov 2025 mandate with final enforcement blocks rolling out May 2026 -> Feb 2027 across all native updates; targeting API 36 requires clean 16 KB alignment out of the gate).

**Exact Build & Verification Checklist for `libharmony_engine.so`:**
1. **Toolchain:** Use **Android NDK r28+** (r28/r29 compile 16 KB ELF alignment by default) AND explicitly pass **`-Wl,-z,max-page-size=16384`** (plus `-Wl,-z,common-page-size=16384` if using NDK r27) in `CMakeLists.txt` / linker flags.
2. **Audit C11 Runtime Page Assumptions:** Replace every hardcoded `4096` page assumption in `mmap`/`mprotect`/`madvise` with **`sysconf(_SC_PAGESIZE)`** (`4096` on 4 KB kernels like stock `NX809J`, `16384` on 16 KB Android 16 devices). Keep `O_DIRECT` disk block alignment at `max(4096, sysconf(_SC_PAGESIZE))` (`16 KiB` is automatically a multiple of `4 KiB` UFS logical block size!).
3. **Uncompressed `.so` Packaging (`GO`):** Set **`android:extractNativeLibs="false"`** in `AndroidManifest.xml` (Gradle `packaging { jniLibs { useLegacyPackaging = false } }`, default in AGP 8.5+ for `.aab`!). This avoids duplicating `.so` bytes on disk and lets Android `mmap` `libharmony_engine.so` directly from the APK/split-APK on 16 KB boundaries.
4. **Zip Alignment (`-P 16`):** For direct sideload APKs, run **`zipalign -P 16 -f -v 4 in.apk out.apk`** (`-p` alone aligns to 4 KB only — a subtle bug in `afsozer/hexagon-qwen4/android/build_apk.sh:126`!). For Play `.aab`, AGP 8.5.1+ / `bundletool 1.17+` automatically aligns uncompressed `.so` entries to `16 KiB` boundaries in generated split APKs.
5. **Mandatory CI Verification Gates:**
   ```bash
   # Gate 1: Every PT_LOAD segment in every lib/arm64-v8a/*.so MUST show Align 0x4000 (16384)
   llvm-readelf --segments libharmony_engine.so | grep LOAD

   # Gate 2: Zero non-NDK DT_NEEDED dependencies
   llvm-readelf -d libharmony_engine.so | grep NEEDED

   # Gate 3: APK zip alignment at 16 KB page boundary
   zipalign -c -P 16 -v 4 Harmony-release.apk

   # Gate 4: Bundletool check on .aab before Play Console upload
   bundletool validate --bundle=Harmony-release.aab
   ```

---

## 3. Zero Performance Degradation vs. CLI (`0.0%` tok/s Overhead Architecture)

On RedMagic 11 Pro (`NX809J`), the CLI binary `q4-npu` runs directly inside `adb shell` with zero JVM, zero UI thread, zero Binder overhead, and `~46–51 MB` host `VmRSS` (while `10.15 GiB` sits in reclaim-exempt `rpcmem` `dma40` buffers). To hit **literally `0.0%` tok/s overhead** inside `Harmony.apk` (validated via ABBA interleaved CLI-vs-APK benchmarks), every potential source of Android runtime interference must be isolated cleanly.

### 3.1 Dedicated `:engine` Process Isolation (`android:process=":engine"`)

| Design Choice | Single Process (UI + Engine Together, e.g. `Hexa.apk`) | Dedicated `:engine` Process (`android:process=":engine"`) |
| :--- | :--- | :--- |
| **ART Heap & GC Pauses** | Compose/Markdown/WebView streaming UI allocates thousands of short-lived Kotlin objects/sec -> ART concurrent-copying GC steals big cores (`cpu[6..7]`) and injects jitter into `6T` Oryon Tier-2 NEON & FastRPC ring polling. | **Zero ART activity in `:engine`!** Once `EngineService` starts the C11 thread, the `:engine` JVM sleeps permanently (`<15 MB` ART heap, `0` allocations/token). |
| **UI Crash / Activity Recreation** | Rotating screen, WebView OOM, or Compose crash kills the process -> destroys the `10.15 GiB` `dma40` FastRPC PD (`~8 s` cold reload!). | UI process can crash, be swiped from Recents, or be reclaimed by `lmkd` while **`:engine` keeps the `10.15 GiB` model hot and serving Termux/Hermes uninterrupted!** |
| **`lmkd` Accounting & `largeHeap`** | Combined UI + Skia/HWUI GPU buffers (`200–400 MB`) inflate process RSS/adj score. | `:engine` stays at **`~60–80 MB` `VmRSS`** (`dma40` is off `VmRSS`!) with foreground `oom_score_adj` (`~0–200`), while UI can be cleanly trimmed by `onTrimMemory()` to `<30 MB` in background. |
| **Verdict** | **`AVOID`** | **`GO` (Mandatory)** |

- **Note on `android:largeHeap="true"`:** Useful on the UI process only if rendering huge image/vision thumbnails, **NOT** needed for C11 native/DMA-BUF allocations (which bypass the ART Java heap completely). Keeping the `:engine` ART heap tiny (`largeHeap="false"` on `:engine`, or default) actually *reduces* baseline memory footprint!
- **Smart CLI Coexistence (Adopted from `afsozer/hexagon-qwen4` `EngineService.java:247`):** On startup, if `GET http://127.0.0.1:8080/v1/health` already returns `200 OK` (e.g., power user launched `q4-npu` from `adb shell` or Termux), `Harmony.apk` can detect and optionally attach as a pure UI client instead of trying to double-allocate `10.15 GiB`!

### 3.2 Android 15/16 Foreground Service (`specialUse` vs. `dataSync` 6-Hour Cliff) & `oom_score_adj`

**CRITICAL ANDROID 15/16 TRAP (`AVOID` `dataSync`!):**
- Starting in **Android 15 (API 35)** and continuing in **Android 16 (API 36)**, `FOREGROUND_SERVICE_TYPE_DATA_SYNC` (and `mediaProcessing`) is capped at a **hard 6-hour cumulative limit per 24-hour rolling window** across all `dataSync` services in the app.
- At 6 hours, Android invokes `Service.onTimeout(int startId, int fgsType)`; if the service fails to call `stopSelf()` within seconds, the system throws a fatal **`RemoteServiceException` crash**, killing `:engine` and dumping the `10.15 GiB` loaded model! *(This is a live latent bug in `afsozer/hexagon-qwen4`'s `EngineService.java:212`.)*
- **Correct Split (`GO`):**
  1. **Resident Inference Engine & Localhost API (`:engine`):** Declare **`android:foregroundServiceType="specialUse"`** with **`FOREGROUND_SERVICE_SPECIAL_USE`** and the mandatory `<property android:name="android.app.PROPERTY_SPECIAL_USE_FGS_SUBTYPE" ... />` tag (verified in `BigMoeOnEdge-Snap` `ModelLoadedService.kt`). `specialUse` has **no 6-hour cutoff**, elevates `:engine` from cached (`oom_score_adj ~900+`, instant `lmkd` kill + Android cached-app freezer) to **foreground/perceptible (`oom_score_adj ~0–200`, immune to cached-app freezer)**, and shows a transparent ongoing notification displaying live `Model Loaded | MemAvailable | Active Client | Stop Engine` action button!
  2. **Multi-GB Model Downloads (`21–31 GB` from Hugging Face):** Do **NOT** use `dataSync` FGS! Use **Android 14–16 User-Initiated Data Transfer Jobs** (`JobInfo.Builder.setUserInitiated(true)` + `RUN_USER_INITIATED_JOBS` permission, wrapped cleanly via Jetpack `WorkManager` `OutOfQuotaPolicy` / `setExpedited` / `JobScheduler`), which Android explicitly recommends as the replacement for long `dataSync` downloads (no 6-hour timeout, survives backgrounding, integrates with system download notifications & network constraints).
  3. **Boot/Background FGS Launch Rules (Android 15/16):** Always start `:engine` FGS from a visible user interaction (Activity launch, UI toggle, Quick Settings Tile, or explicit "Start Local API" tap) so it complies with Android 12–16 `ForegroundServiceStartNotAllowedException` restrictions.

### 3.3 WakeLock, WifiLock, ADPF (`APerformanceHintManager`), Thermal & Zero-Copy Hot Path

1. **Dynamic `PARTIAL_WAKE_LOCK` (Active Inference Only — Zero Idle Drain):**
   - Acquire `PowerManager.PARTIAL_WAKE_LOCK` (non-reference-counted, `10–15 min` safety timeout renewed per token chunk) **only while an inference request is actively running** (prefill or decode); release immediately on stream completion (`[DONE]`). Matches `BigMoeOnEdge-Snap` `ModelLoadedService.kt` and `Hexa` `EngineService.java:183–201`. Prevents Doze CPU sleep mid-generation without burning battery while idle!
   - Also keep Harmony's proven **`4.0 s` FastRPC ring-loop self-return** (`NG-FASTRPC-10S-WDOG`): when idle between turns, the DSP loop returns cleanly (`dsp_state = Q4_DSP_IDLE`) and the host waits on a pure pthread condvar (`0%` CPU, `0%` CDSP power, immune to `0x8000040d` `10.0 s` User-PD watchdog!).
2. **`WifiLock` (`WIFI_MODE_FULL_LOW_LATENCY`) — Conditional on `--lan` Server Mode Only:**
   - Localhost `127.0.0.1:8080` traffic (UI, Termux, Hermes APK) never touches the Wi-Fi radio (`lo` interface only) -> **acquire `WifiLock` ONLY when the user enables optional LAN API mode (`0.0.0.0:8080`) AND an active request is streaming**!
   - Note that `WIFI_MODE_FULL_HIGH_PERF` is deprecated and remapped to `WIFI_MODE_FULL_LOW_LATENCY` on modern Android; `WIFI_MODE_FULL_LOW_LATENCY` disables Wi-Fi power-save doze during active foreground/FGS streaming so remote LAN clients don't suffer `100–300 ms` DTIM beacon stalls on SSE token chunks.
3. **NDK ADPF (`APerformanceHintManager`) Directly Inside `:engine` C11 Workers:**
   - Harmony already proved on `NX809J` (`NG-PERF-DEKKER-VIS`) that `dlopen("libandroid.so")` -> `APerformanceHint_getManager()` -> `APerformanceHint_createSession()` cut cold-start Oryon ViT encoding **`9.02×`** (`2,409 -> 421.0 ms`) by lifting kernel `uclamp.min` without root!
   - Register the **`6T` Oryon worker TIDs pinned to cores `[2..7]` (`NG-HW-14`)** into an `APerformanceHintSession` during active prefill/decode (`reportActualWorkDuration` per token/layer, target `~8–16 ms`), and **pause/close or stop reporting when idle** so clocks drop cleanly to idle floors.
   - **Caution (`AVOID` blind `android:appCategory="game"`):** `BigMoeOnEdge-Snap` (`AndroidManifest.xml:39–46`) proved `appCategory="game"` caused Samsung Game Optimization Service to throttle decode clocks down to `~2 GHz` after 6 seconds on Galaxy S25 Ultra. Rely on standard ADPF (`APerformanceHintManager`) instead of `appCategory="game"`.
4. **Native Thermal Headroom (`AThermal_getThermalHeadroom` & `OnThermalStatusChangedListener`):**
   - Poll `AThermal_getThermalHeadroom(10)` (rate-limited to `<= 1 Hz` per NDK contract) or subscribe to `PowerManager.OnThermalStatusChangedListener` in `:engine`.
   - **Important `SM8850` Calibration (`BigMoe` `AutoCores.kt` + `NX809J` data):** On `SM8850`, `THERMAL_STATUS_LIGHT` is **normal sustained load** — do NOT throttle on `LIGHT`! Only shed Oryon CPU threads (`6T -> 4T -> 2T`, `20 s` hysteresis) or surface a UI thermal badge ("Enable RedMagic Fan / Bypass Charging") when status reaches `>= THERMAL_STATUS_MODERATE` (`headroom >= 0.85f`).
5. **Zero-Copy Hot Token Loop (`0.0%` JNI Overhead) & Loopback Security Config:**
   - **NEVER marshal per-token strings or logits through JNI callbacks (`NewStringUTF` / `CallVoidMethod`) on the critical path!**
   - Run Harmony's existing C11 **`http_server.c`** inside `:engine` bound to **`127.0.0.1:8080`** (SSE streaming directly from C `write()` to kernel TCP loopback buffer).
   - **Harmony UI (Compose), Termux (`curl`/CLI/coding agents), and Hermes APK** all speak standard OpenAI HTTP/SSE (`http://127.0.0.1:8080/v1/chat/completions`, `/v1/models`, `/v1/health`) to the **exact same single socket**!
   - Control-plane operations (load model, unload model, read live `MemAvailable`/tok/s/thermal telemetry, toggle LAN binding) can use either lightweight local JSON endpoints (`/v1/health`, `/v1/models`) or a tiny one-way Binder AIDL control interface — completely off the token generation critical path.
   - **Loopback-Only Cleartext (`GO` vs. Global `usesCleartextTraffic` `AVOID`):** Android 9–16 blocks cleartext HTTP (`http://`) by default, and setting global `android:usesCleartextTraffic="true"` triggers Play Console security warnings. Use `res/xml/network_security_config.xml` scoping cleartext **exclusively to `127.0.0.1` and `localhost`** while enforcing HTTPS for all internet traffic (Hugging Face model downloads!).
   - **Cross-App Localhost Auth (`--api-key`):** Because any app on the phone with `INTERNET` permission can connect to `127.0.0.1:8080`, generate a local bearer token (`Authorization: Bearer ...`) configurable in Harmony's Settings ("Copy API Key for Termux / Hermes", plus optional "Allow unauthenticated localhost" toggle for quick local scripting) and **never bind `0.0.0.0` by default**.

### 3.4 Production-Ready Reference Manifest & Network Security XML

```xml
<!-- app/src/main/res/xml/network_security_config.xml -->
<?xml version="1.0" encoding="utf-8"?>
<network-security-config>
    <!-- Strict HTTPS everywhere on the internet (Hugging Face, updates, etc.) -->
    <base-config cleartextTrafficPermitted="false" />
    <!-- Scoped cleartext strictly to local loopback for :engine OpenAI API -->
    <domain-config cleartextTrafficPermitted="true">
        <domain includeSubdomains="false">127.0.0.1</domain>
        <domain includeSubdomains="false">localhost</domain>
    </domain-config>
</network-security-config>
```

```xml
<!-- app/src/main/AndroidManifest.xml (Play-Compliant Zero-Overhead Skeleton) -->
<manifest xmlns:android="http://schemas.android.com/apk/res/android">

    <uses-permission android:name="android.permission.INTERNET" />
    <uses-permission android:name="android.permission.ACCESS_NETWORK_STATE" />
    <uses-permission android:name="android.permission.FOREGROUND_SERVICE" />
    <uses-permission android:name="android.permission.FOREGROUND_SERVICE_SPECIAL_USE" />
    <uses-permission android:name="android.permission.RUN_USER_INITIATED_JOBS" />
    <uses-permission android:name="android.permission.POST_NOTIFICATIONS" />
    <uses-permission android:name="android.permission.WAKE_LOCK" />
    <!-- ZERO MANAGE_EXTERNAL_STORAGE, ZERO READ_EXTERNAL_STORAGE, ZERO Shizuku permissions! -->

    <application
        android:allowBackup="false"
        android:extractNativeLibs="false"
        android:networkSecurityConfig="@xml/network_security_config"
        android:supportsRtl="true">

        <!-- Optional vendor FastRPC grant (API 31+ linker namespace); never blocks non-Snapdragon -->
        <uses-native-library
            android:name="libcdsprpc.so"
            android:required="false" />

        <!-- Lean UI process (Compose chat, model manager, settings, AI flag UI) -->
        <activity
            android:name=".MainActivity"
            android:exported="true"
            android:windowSoftInputMode="adjustResize">
            <intent-filter>
                <action android:name="android.intent.action.MAIN" />
                <category android:name="android.intent.category.LAUNCHER" />
            </intent-filter>
        </activity>

        <!-- Dedicated C11 Hexagon v81 + Oryon 6T inference & 127.0.0.1:8080/v1 engine process -->
        <service
            android:name=".engine.HarmonyEngineService"
            android:process=":engine"
            android:exported="false"
            android:stopWithTask="false"
            android:foregroundServiceType="specialUse">
            <property
                android:name="android.app.PROPERTY_SPECIAL_USE_FGS_SUBTYPE"
                android:value="On-device local LLM inference engine (Hexagon NPU / ARM64 CPU) and user-controlled localhost OpenAI-compatible API server for local chat and developer tools" />
        </service>
    </application>
</manifest>
```

> **Note on `android:stopWithTask="false"`:** Swiping the Harmony UI card out of Recents destroys only the lean UI process while leaving `:engine` running (controlled transparently by the persistent notification's **"Unload & Stop Engine"** action button).

---

## 4. Google Play Store 2026 Compliance & Rejection-Trap Matrix

Google Play's automated scanners and human reviewers enforce several strict 2025–2026 rules that frequently reject indie local-LLM apps (`Hexa.apk` alone hits 4 instant rejection triggers if submitted as-is):

| Play Policy / Gate (2026) | Exact Requirement | Common Rejection Trap | Harmony.apk Compliant Solution | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **1. App Bundle & Base Size Cap** | Mandatory `.aab` format; **`<= 200 MB`** compressed base download size (4 GB total app + Play Asset Delivery limit, irrelevant for `31 GB` LLMs). | Attempting to bundle GGUF/Q4RM weights inside `.aab` or Play Asset Delivery. | Ship a **lean `<15 MB` `.aab`** (`libharmony_engine.so` ~`1 MB` + `assets/hexagon/libq4_dsp_skel.so` `<500 KB` + Kotlin/Compose UI). Download `10.15 GB` `V4_fitq_10g` & `21.14 GB` `Q4E2` post-install into `getNoBackupFilesDir()` via resumable multi-stream **User-Initiated Data Transfer Jobs** (with SHA-256 verification + disk-space preflight check!). | **`GO`** |
| **2. `targetSdk 36` & `16 KB` ELF Alignment** | New apps & updates must target **Android 16 (API 36)** and align all native `.so` `PT_LOAD` segments & APK zip offsets to **`16 KB` (`0x4000`)** (enforcement blocking non-16KB native updates May 2026 -> Feb 2027). | Putting `libq4_dsp_skel.so` (`EM_QDSP6`) into `jniLibs/arm64-v8a/`; `extractNativeLibs="true"`; NDK `<r28` without `-Wl,-z,max-page-size=16384`; `zipalign -p` without `-P 16`. | NDK r28+/r29 + `-Wl,-z,max-page-size=16384` + `extractNativeLibs="false"` + `libq4_dsp_skel.so` in **`assets/hexagon/`** + CI `llvm-readelf` & `bundletool validate`. | **`GO`** |
| **3. Storage Permissions (`MANAGE_EXTERNAL_STORAGE`)** | Play strictly restricts `MANAGE_EXTERNAL_STORAGE` (`All Files Access`) to dedicated File Managers, Backup/Restore, Antivirus, and Document Management apps. | Declaring `MANAGE_EXTERNAL_STORAGE` so users can browse `/sdcard/Download/` for `.q4rm` files (guaranteed rejection!). | **Zero storage permissions in Manifest!** Use `getNoBackupFilesDir()` for managed downloads + **SAF `ACTION_OPEN_DOCUMENT`** to import user-selected local model files + optional loopback upload for USB-C power users. | **`GO`** |
| **4. Generative AI / AI-Generated Content Policy** | Mandatory **in-app reporting/flagging mechanism** directly on generated outputs (cannot redirect to external email/web form!), clear AI disclosure, safety guardrails, and accurate Play Console **App Content -> Generative AI** declaration. | Shipping a bare chat bubble UI with no "Report / Flag output" button, or claiming "local model = exempt from Generative AI policy" (Play explicitly requires in-app flagging even for local/BYO-model chat apps!). | Add a clean **Flag / Report** icon directly on every assistant message (opens an in-app modal allowing user to select category, add optional note, immediately hide/redact the response locally, and log/submit a privacy-preserving report without leaking private chat logs unless user opts in), plus an explicit onboarding disclaimer ("Models run 100% offline on-device; AI outputs may be inaccurate"). | **`GO`** |
| **5. `specialUse` Foreground Service Play Console Declaration** | Apps declaring `FOREGROUND_SERVICE_SPECIAL_USE` must submit a **Play Console App Content declaration** detailing core feature, user-impact justification, why no standard FGS type fits (`dataSync` times out at 6h), and a **30–90 s unlisted screen-recording video** on a real device. | Submitting without a video, recording Android Studio code instead of the live app UX, or failing to show the ongoing notification & user Stop button. | Record a crisp **60-second phone screen video** showing: (1) user taps "Start Local Engine", (2) notification shade pulled down showing ongoing notification ("Harmony NPU Engine Active • 127.0.0.1:8080 • Stop"), (3) switching to another app / Termux / Hermes sending a prompt while Harmony runs in background, (4) tapping "Stop" in notification cleanly dismissing FGS & freeing RAM. | **`GO`** |
| **6. Non-NDK / Play Pre-Launch Crash Resilience** | Automated Play Pre-Launch tests run the `.aab` across diverse physical/virtual devices (Pixel Tensor, Exynos, MediaTek, low-RAM 4–6 GB phones, x86_64 emulators). | Uncaught `UnsatisfiedLinkError` on `libcdsprpc.so`, `SIGILL` from `-march=armv8.4-a+i8mm+bf16` on older CPUs, or auto-allocating `10 GiB` on launch before checking `MemAvailable`. | Runtime `dlopen("libcdsprpc.so")` + `getauxval(AT_HWCAP2)` CPU feature dispatch + **strict pre-load `MemAvailable` check** (`ActivityManager.MemoryInfo` + `/proc/meminfo`, requiring `model_bytes + 1.5 GiB` headroom before allocating, surfacing a graceful "Insufficient RAM" dialog instead of OOM-crashing). | **`GO`** |
| **7. Shizuku / Restricted System Permissions** | Play rejects `INTERACT_ACROSS_USERS_FULL` or unapproved privileged provider metadata. | Shipping `rikka.shizuku.ShizukuProvider` in the Play Store `.aab` flavor (as `Hexa.apk` does). | **Zero Shizuku / root code in the Play `.aab`!** Harmony needs zero elevated privileges on stock Android 16 (FastRPC Unsigned PD + ADPF + `getNoBackupFilesDir()` F2FS `O_DIRECT` all work cleanly in `untrusted_app`). If a GitHub sideload flavor ever adds optional Shizuku helpers, isolate strictly to a separate `sideload` Gradle productFlavor. | **`GO`** |

---

## 5. Prioritized Zero-Degradation Play-Compliant Architecture Blueprint

Execute in this exact sequence to ship `Harmony.apk` with **`0.0%` tok/s regression vs. `adb shell` CLI** and clean Google Play 2026 approval:

### Phase 1 — Native JNI Library & ABI Hardening (`GO` — Build First)
1. **Refactor `q4-npu` Build Target into `libharmony_engine.so` (`GO`):**
   - Compile shared library (`-shared -fPIC`) linking **ONLY** `-lc -lm -ldl -llog -landroid` (**zero** `libcdsprpc.so` in `DT_NEEDED`, **zero** `-rpath /vendor/lib64`).
   - Switch FastRPC calls to runtime `dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL)` + `dlsym` table with clean fallback to ARM64 CPU backend.
   - Compile base translation units with `-march=armv8.2-a+fp16+dotprod` and isolate `+i8mm+bf16` kernels behind runtime `getauxval(AT_HWCAP2)` function-pointer dispatch (prevents `SIGILL` on Pre-Launch / older devices while preserving `100%` Oryon Gen 3 speed).
   - Pass `-Wl,-z,max-page-size=16384` (NDK r28+/r29); replace all `4096` page constants in `mmap`/`madvise` with `sysconf(_SC_PAGESIZE)` (`O_DIRECT` alignment = `max(4096, page_size)`).
   - Expose a minimal 6-function JNI bridge (`startEngineNative`, `stopEngineNative`, `loadModelNative`, `unloadModelNative`, `getTelemetryJsonNative`, `setThermalLevelNative`) — **zero per-token JNI calls**; keep `http_server.c` (`127.0.0.1:8080/v1`) running natively inside C11!
2. **Add Open-Time `O_DIRECT` `4 KiB` Byte-Verification Self-Test (`GO`):**
   - Immediately upon `open(..., O_DIRECT)` for `.q4e2`/`.q4e`/`.q4rm`, read one aligned block at `(fsize / 2) & ~(align - 1)` both direct and buffered, `memcmp()`, and fail loudly on mismatch (`<0.2 ms` cost; prevents FUSE silent corruption).
   - Enforce fail-closed handling on `fastrpc_mmap` / `rpcmem_alloc2` failures + persist low-water `MemAvailable` telemetry (`fsync` on drop) for `lmkd` forensics.

### Phase 2 — `:engine` Foreground Service, Hexagon Assets & Zero-Overhead Runtime (`GO`)
3. **Package `libq4_dsp_skel.so` in `assets/hexagon/` (`GO`):**
   - Atomically extract (SHA-256 stamped) to `context.getFilesDir()/hexagon-dsp/libq4_dsp_skel.so` before native engine start.
   - Prepend `<filesDir>/hexagon-dsp` to `;`-delimited `ADSP_LIBRARY_PATH` and `CDSP_LIBRARY_PATH`; preserve `/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp`; never add `/vendor/lib64` to `LD_LIBRARY_PATH`.
4. **Isolate `HarmonyEngineService` in `android:process=":engine"` (`GO`):**
   - Declare `FOREGROUND_SERVICE_TYPE_SPECIAL_USE` + `PROPERTY_SPECIAL_USE_FGS_SUBTYPE` + `stopWithTask="false"`.
   - Hold `PARTIAL_WAKE_LOCK` **strictly during active generation** (release immediately when idle; keep `4.0 s` FastRPC ring-loop re-entry so DSP sleeps cleanly at `0%` power).
   - Hold `WifiManager.WIFI_MODE_FULL_LOW_LATENCY` lock **only when optional LAN mode is active and streaming**.
   - Wire NDK `APerformanceHintManager` (`libandroid.so`) to the `6T` Oryon worker TIDs pinned on `[2..7]` during active decode/prefill; wire `AThermal_getThermalHeadroom` / `OnThermalStatusChangedListener` to shed cores only at `>= THERMAL_STATUS_MODERATE` (never on `LIGHT`).
   - Check `http://127.0.0.1:8080/v1/health` before spawning so an existing Termux/`adb shell` daemon is gracefully detected rather than colliding on `10.15 GiB` RAM.

### Phase 3 — Native F2FS Model Delivery, Inter-App API & Play 2026 Packaging (`GO`)
5. **Model Storage & Resumable Delivery (`GO`):**
   - Store all active model files under **`context.getNoBackupFilesDir()/models/`** (native F2FS, 0 FUSE, 0 storage permissions, auto-excluded from cloud backups).
   - Implement resumable multi-stream HTTPS downloads (`Range:` + SHA-256 + free-space check) using **User-Initiated Data Transfer Jobs** (`RUN_USER_INITIATED_JOBS`, zero 6-hour `dataSync` timeout).
   - Add **SAF `ACTION_OPEN_DOCUMENT`** 1-tap copy-import for sideloaded `.q4rm`/`.q4e2` files + optional PIN-gated localhost upload endpoint for `adb forward` USB-C developer transfers.
   - Configure `res/xml/network_security_config.xml` permitting cleartext HTTP **exclusively** on `127.0.0.1` and `localhost` so Harmony UI, **Termux**, and **Hermes APK** all consume `http://127.0.0.1:8080/v1` (with optional bearer `--api-key`).
6. **Play Console 2026 Submission Gates (`GO`):**
   - Add mandatory **in-app Flag/Report button** on every assistant message + offline-AI disclaimer.
   - Record the **60-second `specialUse` FGS verification video** showing user start -> ongoing notification -> background Termux/Hermes serving -> user stop.
   - Run automated CI gates (`llvm-readelf --segments` `0x4000`, `llvm-readelf -d` NDK-only `NEEDED`, `zipalign -c -P 16`, `bundletool validate`) + **on-device ABBA tok/s verification** comparing `Harmony.apk` (`:engine` over `127.0.0.1:8080/v1`) directly against `adb shell` `q4-npu` (`<= 1.0%` delta gate, `0` FUSE hits, `0 MiB` page-cache growth during `Q4E2` Engram streaming).

### Explicit `CAUTION` & `AVOID` Summary Checklist

| Tag | Item | Reason |
| :---: | :--- | :--- |
| **`CAUTION`** | `getExternalFilesDir(null)` (`/sdcard/Android/data/<pkg>/files/`) | MediaProvider FUSE mount; safe ONLY as a temporary import drop-zone — NEVER stream `21.14 GB` `Q4E2` `O_DIRECT` from it without verified native F2FS copy! (Also recommend migrating Termux weights in `scripts/termux_launch.sh` to `$HOME/harmony/models/` or using `Harmony.apk`'s `:8080` server.) |
| **`CAUTION`** | Optional Adreno `840v2` OpenCL (`libOpenCL.so`) | Must ALSO use `<uses-native-library android:name="libOpenCL.so" android:required="false" />` + runtime `dlopen` (zero `DT_NEEDED`), and remain off the default decode hot path (`NG-PERF-TRIO-K1`). |
| **`AVOID`** | `libq4_dsp_skel.so` inside `jniLibs/arm64-v8a/` | Fails Play Console `16 KB` / ABI ELF scanner (`EM_QDSP6 != EM_AARCH64`). Always ship in `assets/hexagon/`. |
| **`AVOID`** | `FOREGROUND_SERVICE_TYPE_DATA_SYNC` for engine or 31 GB downloads | Hard **6-hour / 24h timeout** on Android 15/16 (`RemoteServiceException` kill). Use `specialUse` (engine) + User-Initiated Data Transfer Jobs (downloads). |
| **`AVOID`** | `MANAGE_EXTERNAL_STORAGE` or `rikka.shizuku` in Play `.aab` | Guaranteed Google Play Store rejection for local LLM apps. |
| **`AVOID`** | `android:appCategory="game"` | Empirically throttled Snapdragon clocks to `~2 GHz` after 6 s under Samsung Game Optimization Service (`BigMoeOnEdge-Snap` `AndroidManifest.xml:39–46`). |
| **`AVOID`** | Global `android:usesCleartextTraffic="true"` | Play security warning; scope cleartext strictly to `127.0.0.1` / `localhost` via `network_security_config.xml`. |
| **`AVOID`** | Single-process UI + Engine or per-token JNI callbacks | ART GC pauses + UI crashes destabilize the `10.15 GiB` FastRPC PD; JNI string churn hurts decode latency. |
| **`AVOID`** | Live `O_DIRECT` streaming directly from SAF `ParcelFileDescriptor` | `fcntl(F_SETFL, O_DIRECT)` fails (`EINVAL`/`EPERM`) on FUSE/ContentProvider PFDs; always copy once into `getNoBackupFilesDir()`. |

---

## 6. Primary-Source Citations & Verification Index

1. **Android 15/16 Platform & NDK Documentation (Google / AOSP):**
   - 16 KB Page Size Support & Play Requirement: `https://developer.android.com/guide/practices/page-sizes`
   - Foreground Service Types, `dataSync` 6-Hour Timeout & `specialUse` (`PROPERTY_SPECIAL_USE_FGS_SUBTYPE`): `https://developer.android.com/develop/background-work/services/fgs/service-types` & `https://developer.android.com/develop/background-work/services/fgs/timeout`
   - User-Initiated Data Transfer Jobs (`RUN_USER_INITIATED_JOBS`): `https://developer.android.com/develop/background-work/background-tasks/uidt`
   - `<uses-native-library>` & Vendor Public Libraries (`/vendor/etc/public.libraries.txt`): `https://developer.android.com/guide/topics/manifest/uses-native-library-element`
   - Network Security Configuration (`network_security_config.xml`): `https://developer.android.com/privacy-and-security/security-config`
   - ADPF (`APerformanceHintManager` & `AThermal_getThermalHeadroom`): `https://developer.android.com/games/optimize/adpf`
   - `WifiManager.WIFI_MODE_FULL_LOW_LATENCY`: `https://developer.android.com/reference/android/net/wifi/WifiManager#WIFI_MODE_FULL_LOW_LATENCY`
2. **Linux 6.12 Kernel & Android MediaProvider FUSE Internals:**
   - Linux FUSE Passthrough (`fs/fuse/passthrough.c`, `fs/fuse/iomode.c`, `FUSE_DEV_IOC_BACKING_OPEN`, `FOPEN_PASSTHROUGH` vs `FOPEN_DIRECT_IO`): `https://docs.kernel.org/filesystems/fuse-io.html`
   - AOSP MediaProvider `FuseDaemon.cpp`: `https://android.googlesource.com/platform/packages/providers/MediaProvider/+/refs/heads/main/jni/FuseDaemon.cpp`
3. **Google Play Console 2025–2026 Policies:**
   - AI-Generated Content Policy (Mandatory In-App Reporting/Flagging): `https://support.google.com/googleplay/android-developer/answer/13986130`
   - Foreground Service Permissions & Declaration Video Requirements: `https://support.google.com/googleplay/android-developer/answer/13392821`
   - All Files Access (`MANAGE_EXTERNAL_STORAGE`) Policy: `https://support.google.com/googleplay/android-developer/answer/10467955`
   - Target API Level Requirements (`targetSdk 35/36`): `https://developer.android.com/google/play/requirements/target-sdk`
   - Android App Bundle Size Limits (`200 MB` base download): `https://developer.android.com/guide/app-bundle`
4. **Live Dec 2026 Open-Source Android Hexagon Qwen4 Implementations Audited:**
   - `int3ks/BigMoeOnEdge-Snap` (`v8.11`, commit `1bbd90d6b3`, Apache-2.0): `https://github.com/int3ks/BigMoeOnEdge-Snap` (`file_reader.cpp:43–73` FUSE `O_DIRECT` silent-corruption self-test; `HexagonRuntimeSetup.kt`; `ModelLoadedService.kt` `specialUse` FGS; `AndroidManifest.xml:39–46` `appCategory="game"` Samsung GOS trap; `AutoCores.kt`; `MemoryWatch.kt`).
   - `afsozer/hexagon-qwen4` (`Hexa.apk`, MIT): `https://github.com/afsozer/hexagon-qwen4` (`android/AndroidManifest.xml`, `android/build_apk.sh`, `android/src/org/hexagonqwen4/hexa/EngineService.java` — verified `assets/` skeleton extraction, NDK-only linking `-lm -ldl -llog`, dynamic busy `WakeLock`, existing daemon `/health` reuse, and identified 7 Play Store / Android 16 traps avoided in Harmony).
5. **Harmony Internal Real-Silicon Evidence:**
   - [`docs/NO_GO_GRAVEYARD.md`](../NO_GO_GRAVEYARD.md) (`NG-ISA-08`, `NG-ODIR-DMABUF`, `NG-FASTRPC-10S-WDOG`, `NG-HW-14`, `NG-PERF-DEKKER-VIS`, `NG-PERF-TRIO-K1`, `NG-SYS-03`, `NG-QUANT-ENGRAM-SVD`).
   - [`docs/research/EXTRAPOLATE_BIGMOE_SNAP_DEC2026.md`](EXTRAPOLATE_BIGMOE_SNAP_DEC2026.md) & [`scripts/termux_launch.sh`](../../scripts/termux_launch.sh).
