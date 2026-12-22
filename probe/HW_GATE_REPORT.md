# Redmagic 11 Pro (NX809J / SM8850 / Hexagon v81) — Phase-1 Hardware Feasibility Gate Report

- **Date:** 2026-12-08
- **Device:** Redmagic 11 Pro (`NX809J`, `ro.soc.model=SM8850`, `ro.board.platform=canoe`, `REDMAGIC/NX809J-UN/NX809J:16/BQ2A.250705.001-BP2A.250605.031.A3/20261021.232226:user/release-keys`)
- **Kernel / OS:** `Linux 6.12.38-android16-5-g665eafb62659-ab14778838-4k` (Android 16, SDK 36, SELinux `enforcing=1`, unrooted `uid=2000(shell)`)
- **RAM / Storage:** `15,600,416 kB` (`14.88 GiB` usable of 16 GB LPDDR5X, `8.27–10.08 GiB MemAvailable`, `12.0 GiB` zRAM swap) | `/data` `295 GB` free of `454 GB` (`/dev/block/dm-59`, UFS 4.1)
- **Thermal / Idle Preflight:** Battery temp `25.0 °C` (`250` decideg) before and after full runs, charge `75%`, GPU idle (`gpubusy: 26815/1002464` ≈ `2.7%` UI).
- **ADB Transport:** Persistent daemon on port 5037 (mDNS service `adb-<DEVICE_SERIAL>-<ADB_TLS_ID>._adb-tls-connect._tcp`, discovered IP `<LAN_IP>:<ADB_TLS_PORT>`; earlier `<LAN_IP>:<ADB_TLS_PORT_PREV>` was stale after DHCP lease change).
- **Toolchain:** Docker `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` — Hexagon SDK `6.7.0.0`, `hexagon-clang` `21.0.04`, Android NDK `r29` (`aarch64-linux-android35-clang`).
- **Build Script & Sources:** `probe\build_probe.sh`, `npu_probe.idl`, `npu_probe_skel.c`, `hvx_bw.S`, `hmx_extra.S`, `npu_probe_host.c`, `map_udma_probe.c`, `soc_noc_bench.c`, `sme_probe.c`.

---

## Executive Verdict: **STRONG GO** (with 5 Critical Hardware Architecture Findings)

| Gate | Verdict | Real-Silicon Result |
|---|---|---|
| **Unsigned PD on CDSP (`SM8850` / Android 16)** | **GO** | `UNSIGNED_PD_SUPPORT=1`, `remote_session_control(UNSIGNED_MODULE)=0x0`, `npu_probe_open=0x0` via AIDL HAL (`vendor.qti.hardware.dsp.IDspService/default`) |
| **Hexagon v81 Core / HVX / VTCM / Clocks** | **GO** | `ARCH_VER=0x8081`, **12 HW threads**, **8× 128B HVX units**, **8.00 MiB contiguous VTCM locked**, core **`2,112 MHz`**, HMX **`1,785 MHz`** |
| **Raw HMX v81 FP16 `:deep` Correctness & Peak** | **GO** | **`max_err = 0`** (`0/2048` mismatches on non-const AHF), **`26.97 TFLOPS`** (`K=2048` chained), **`27.41 TFLOPS`** pure acc (`6,481 MAC/pcyc`) |
| **HMX v81 Extra Precision ISAs (`INT8`/`FP8`/`INT4`)** | **GO** | All 3 execute natively without fault: `activation.ub+weight.b`, `activation.f8+weight.f8`, `activation.ub+weight.n`. (`qhl_hlx` is `HEX_ARCH >= 85` only — N/A on v81.) |
| **LPDDR5X Read BW — User DMA (`srcbypass=1`)** | **HUGE GO** | **`75.36 GB/s`** DDR→VTCM (1 MB chained, 100% byte-verified, **0% HVX cycles!**) vs `45.36 GB/s` cached uDMA vs `50.18 GB/s` HVX `vmem:nt` |
| **HVX LUT `vgather` vs Planar `W4/W3_G64` Unpack** | **CRITICAL** | `vgather` 8T peaks at only **`16.6–22.7 GB/s` equiv `IQ3_XXS` in** (dequant-bound vs `75.4 GB/s` uDMA!); LUT-free planar **`W4_G64→i8` = `320.0 GB/s`**, **`W3_G64→i8` = `163.1 GB/s`**, **`W4_G64→FP16` = `75.4 GB/s`** equiv in! |
| **Full-SoC Shared LPDDR5X NoC Contention** | **SIMPLIFIED GO** | Solo HVX `vmem` `43–50 GB/s`, Solo Adreno 840v2 `40.3–44.5 GB/s` (DMA-BUF zero-copy OK!), Solo Oryon CPU `53.9–58.5 GB/s`, Concurrent `NPU-HVX+GPU+CPU` **`63.2–66.6 GB/s`**. **Note:** Single-master **uDMA `srcbypass=1` (`75.36 GB/s`) ALREADY beats concurrent NPU-HVX+GPU+CPU**, so heterogeneous GPU split is **NOT required** for bandwidth! |
| **Oryon Gen 3 ARM SME** | **EXEC OK / NO-GO FOR COMPUTE** | Executes cleanly from `adb shell` (`SVL=64B`, `16×16` fp32 ZA, exact math), but **single shared SME unit** (`0.34 TFLOPS` FP16→FP32, `1.34–1.37 TOPS` INT8→INT32; **80× slower than HMX!**). Perf cores severely throttled (`0.04 TFLOPS`). |
| **`rpcmem_alloc2` & DSP VA Mapping Ceiling** | **CRITICAL** | Safe `rpcmem_alloc2` = **`9.50 GiB`** (no `lmkd` kill; single `3.0 GiB` alloc OK!). **32-bit DSP VA (`sizeof(void*)=4`) caps simultaneous `FASTRPC_MAP_FD` at `3.5 GiB` (`7×512 MiB`)!** Use **Two-Tier RAM**: `3.5 GiB` pinned DSP VA + `4.5–5.5 GiB` warm host `rpcmem` pool. |
| **UFS 4.1 `O_DIRECT` Storage** | **GO** | `4 KB rand`: `40.3 MB/s` (QD1) → **`424.0 MB/s` (QD8, `9.7 µs`/row)** → **`528.9 MB/s` (QD16, `7.7 µs`/row)**. `1.18 MB rand`: `2,064 MB/s` (QD1) → **`3,551.4 MB/s` (QD8, `341.4 µs`/expert)**! |
| **Wi-Fi ADB Push Throughput** | **CAUTION** | **`5.16 MB/s`** (`64 MiB` in `13.0s` wall) → `15.5 GB` = **~50 min**, `41 GB` Engram = **~132 min** over Wi-Fi. Strongly recommend **USB-C 3.2 wired ADB** for model push! |
| **`com.termux` Direct Access** | **NO-GO ON `/data/local/tmp`** | SELinux `enforcing=1` blocks `untrusted_app` (`com.termux`, Play Store build `targetSdk=37`) from `/data/local/tmp` (`shell_data_file`). Stage binaries via `/sdcard/Android/data/com.termux/files/` or run `q4-npu --serve` from `adb shell` on `http://127.0.0.1:8080`. |

---

## 1. Five Critical Hardware Findings & Gotchas (Read Before Coding!)

1. **User DMA `srcbypass=1` unlocks `75.36 GB/s` DDR→VTCM (+50% over HVX `vmem`, +66% over cached uDMA!):**
   - Cached HVX `vmem` (`50.18 GB/s`) and cached uDMA (`45.36 GB/s`) are bottlenecked by the CDSP L2 read path, NOT LPDDR5X!
   - Setting `desc.srcbypass = 1` in `hexagon_udma_descriptor_type0_t` hits **`75.36 GB/s`** (`512 MiB` transferred in `7,124 µs`, `512/512` chunks byte-verified) with **0% HVX/HMX cycles**.
   - **Mandatory SM8850 uDMA rules (violating any causes crash or silent skip!):**
     1. Thread MUST hold `qurt_hvx_lock(QURT_HVX_MODE_128B)` before `Q6_dmstart_A` (else PD crashes with `0x8000040d`).
     2. Descriptors MUST live in **DDR** (`memalign(64, ...)`), **NOT VTCM** (VTCM-resident descriptor crashes PD with `0x8000040d`).
     3. Before reusing a descriptor (`dstate = 0`), MUST call `qurt_mem_cache_clean(desc, sz, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE)`. L1-only `dccleaninva` leaves stale `dstate = 1` in L2/DDR and `Q6_dmstart_A` **silently skips** the transfer while returning `st = 0x0`!
     4. Wait: in our first run, `qurt_user_dma_dmsyncht()` succeeded (`rc=0`) once `qurt_user_dma.o` was linked from `computev81/lib/pic/libqurt.a`.
2. **HMX v81 `256B` `mxmem2` Bias/Scale Layout & `K=1024` Single-Instruction Limit:**
   - Do **NOT** gate HMX on `remote_dsp_capability(HMX_SUPPORT_DEPTH)` — SM8850 reports `HMX_SUPPORT_DEPTH=0` and `HMX_SUPPORT_SPATIAL=0` even though HMX works at **27.41 TFLOPS**! Lock via `HAP_compute_res_attr_set_hmx_param(&attr, 1)` + `HAP_compute_res_hmx_lock(ctx_id)`.
   - Exact **256-byte `bias = mxmem2(R7)`** layout verified with `max_err = 0` (`cvt.hf = acc(R6)` with `R6 = 2`):
     - **Bytes `0..127` (32 channels × 4 bytes):** interleaved `uint16_t` pairs per output channel `c ∈ [0..31]`:
       - `b16[2*c + 0]` = **FP16 scale** (`0x3c00` = `1.0`)
       - `b16[2*c + 1]` = **FP16 bias** (`0x0000` = `0.0`)
     - **Bytes `128..255`:** zero (`0x0000`).
     - Empirical proof (`32×32 * 32×32`, `1.0 * 0.5 = 16.0`): `all 0` → `0.0`; `all 0x3c00` → `17.0` (`16*1 + 1`); `odd=0x3c00` → `1.0` (`16*0 + 1`); `even=0x3c00, odd=0` → **`16.0` exact (`0x4c00`, `max_err=0`)**!
   - **`wgt_ctrl` is 16-bit byte length (`max 65535 = 64 KB` = `K=1024` FP16 per single `:deep` op)!** Issuing `K=2048` (`wgt_ctrl=0x1FFFF`) in one op silently truncates/errors (`max_err=64.0`). Chaining `K/1024` back-to-back `activation.hf`/`weight.hf:deep` packets (`hmx_mpy_hf_chained`) before `cvt.hf` achieves **`max_err = 0`** at **`26.97 TFLOPS`**.
3. **HVX `vgather` Shares VTCM Crossbar (Poor Multi-Thread Scaling → Planar Quant Wins Massive!):**
   - `vgather.w` 256×8B LUT scales only **1.53×** from 1T (`38.7 GB/s`) to 8T (`59.2 GB/s` out = **`22.7 GB/s` equiv 3.06 bpw input**).
   - Full `vgather.h + XOR + vmpy.hf` (`IQ3_XXS → FP16`) reaches only **`16.6 GB/s` equiv input at 8T** — **4.5× slower than `75.36 GB/s` uDMA!**
   - LUT-free planar **`W4_G64 → int8`** scales **7.15×** (1T→8T) to **`602.4 GB/s` out (`320.0 GB/s` equiv 4.25 bpw in, `0.77 pcyc/256w`)** — **10.2× faster than `vgather.w`!**
   - LUT-free planar **`W3_G64 (2b+1b) → int8`** scales **7.84×** to **`401.6 GB/s` out (`163.1 GB/s` equiv 3.25 bpw in, `1.16 pcyc/256w`)** — completely hidden behind `75.36 GB/s` uDMA!
4. **32-Bit DSP Virtual Address Space (`3.5 GiB` Simultaneous Mapping Ceiling vs `9.5 GiB` Safe RAM):**
   - Host `rpcmem_alloc2` cleanly allocates **`9.50 GiB`** (`19 × 512 MiB`, `MemAvailable` `9.03 → 1.29 GiB`, no `lmkd` kill; single `3.0 GiB` buffer also succeeds).
   - Inside Hexagon v81 Unsigned PD (`sizeof(void*) == 4`), `fastrpc_mmap(CDSP_DOMAIN_ID, fd, ptr, 0, len, FASTRPC_MAP_FD)` + `HAP_mmap_get(fd, &va, &pa)` succeeds up to exactly **`3.5 GiB` (`7 × 512 MiB`)** with `dsp_va` walking down from `0xcfe00000` to `0x0fe00000` (100% start+end sentinel `MATCH!`). Chunk #8 fails with `0x80000600` (VA exhaustion).
   - `FASTRPC_MAP_FD_EXTENDED` also caps at `3.5 GiB` (and `HAP_mmap_get` returns `0x80000414` `AEE_EUNSUPPORTED`). `FASTRPC_MAP_FD_DELAYED` + `HAP_mmap2` maps `3.5 GiB` max registered at once (reusing `0xcfe00000` VA per window).
   - **Required engine memory design:** **Two-tier RAM hierarchy:**
     - **Tier 1 (`3.5 GiB` pinned CDSP VA via `FASTRPC_MAP_FD`):** dense trunk + `lm_head` + KV/DeltaNet state + staging ring + hottest ~1.5–2.0 GiB MoE experts (zero-copy direct uDMA).
     - **Tier 2 (`4.5–5.5 GiB` warm host `rpcmem` / RAM pool):** remaining hot/warm experts (copied via NEON `memcpy` into Tier-1 staging ring in ~40 µs/expert, **8.5× faster than UFS `341 µs`**, OR executed zero-copy by Adreno 840v2 / Oryon CPU).
     - **Tier 3 (`UFS 4.1 O_DIRECT`):** cold experts (`341 µs` eff QD8) + 40.96 GB BF16 Engram (`0 MB` RAM, `7.7–9.7 µs` eff per 4 KB row at QD8–16).
5. **Power-Voting Trap (`HAP_power_set_mips_bw`):**
   - Calling `HAP_power_set_DCVS_v3(MAX)` + `HAP_power_set_CENG_bus(MAX)` + `HAP_power_set_HMX_v2(EXP_MAX)` locks **core = `2,112 MHz`**, **HMX = `1,785 MHz`**, and **`75.36 GB/s` uDMA** simultaneously.
   - Adding `HAP_power_set_mips_bw` with `set_bus_bw=TRUE` (without setting MIPS) **drops core clock `2,112 → 1,824 MHz`** (lowering HMX `26.97 → 24.11 TFLOPS`, while nudging HVX `vmem:nt` `47.8 → 50.18 GB/s`). Avoid `set_mips_bw` without MIPS vote!

---

## 2. Verified Cross-Compiler & Linker Recipe (Android 16 + SM8850 + Hexagon SDK 6.7.0.0)

Reusable script: `probe\build_probe.sh`

- **IDL codegen (`qaic`):**
  ```bash
  $HEXAGON_SDK_ROOT/ipc/fastrpc/qaic/bin/qaic -mdll \
    -I$HEXAGON_SDK_ROOT/incs -I$HEXAGON_SDK_ROOT/incs/stddef -I$HEXAGON_SDK_ROOT/ipc/fastrpc/incs \
    -o build/gen npu_probe.idl
  ```
  *(Output to a separate `gen/` dir so `qaic` doesn't overwrite hand-written `*_skel.c`!)*
- **Hexagon v81 skeleton compile flags:**
  ```
  -mv81 -mhvx -mhvx-length=128B -mhmx -O3 -G0 -fPIC -D__V_DYNAMIC__
  -I$HEXAGON_SDK_ROOT/rtos/qurt/computev81/include
  -I$HEXAGON_SDK_ROOT/rtos/qurt/computev81/include/qurt
  -I$HEXAGON_SDK_ROOT/libs/qhl_hmx/inc/qhblas_hmx
  -I$HEXAGON_SDK_ROOT/libs/qhl_hvx/inc/internal
  ```
- **Hexagon v81 skeleton link flags (CRITICAL Android 16 Unsigned PD fixes!):**
  - `fastrpc_shell_unsigned_3` on SM8850 does **NOT** ship `libgcc.so`, does **NOT** export `__extendhfsf2`/`__truncsfhf2`, and does **NOT** export `qurt_hmx_*` or `qurt_user_dma_dmsyncht` dynamically (causing `0x80000406` `AEE_EUNABLETOLOAD`!).
  - **Fix:** Link with **`-nodefaultlibs`**, statically link **`$HEXAGON_TOOLS_ROOT/Tools/target/hexagon/lib/v81/G0/pic/libgcc.a`** (and `libm.a`), and extract `qurt_hmx_asm.o` + `qurt_user_dma.o` from `$HEXAGON_SDK_ROOT/rtos/qurt/computev81/lib/pic/libqurt.a` via `ar x` (avoid linking full `libqurt.a` so shell `qurt_thread_*`/`qurt_sem_*` stay dynamically bound!):
  ```bash
  ar x $HEXAGON_SDK_ROOT/rtos/qurt/computev81/lib/pic/libqurt.a qurt_hmx_asm.o qurt_user_dma.o
  hexagon-clang -mv81 -G0 -fPIC -shared -nodefaultlibs \
    -Wl,-soname,libnpu_probe_skel.so -Wl,-Bsymbolic -Wl,--build-id \
    -Wl,--no-threads -Wl,--unresolved-symbols=ignore-all \
    -Wl,-L$HEX_LIB_PIC -o libnpu_probe_skel.so <objs> qurt_hmx_asm.o qurt_user_dma.o \
    $HEX_LIB_PIC/libgcc.a $HEX_LIB_PIC/libm.a
  ```
  - Result: **zero `NEEDED` shared libs** — loads cleanly in ~4 ms via `apps_std_fopen_fd`.
- **Android aarch64 host link flags:**
  - `aarch64-linux-android35-clang -O3 -fPIE -pie -Wl,--rpath,/vendor/lib64 -L$HEXAGON_SDK_ROOT/ipc/fastrpc/remote/ship/android_aarch64 -lcdsprpc -ldl -lm` (NO `-lpthread` on Android NDK!).
  - Do **NOT** hard-link `rpcmem_init`/`rpcmem_deinit` (not exported by SDK 6.7 `libcdsprpc.so`; use `dlsym` or omit — `libcdsprpc.so` auto-initializes `dma_heap/system`).
  - URI MUST include `&_dom=cdsp` (`npu_probe_URI CDSP_DOMAIN` = `"<LOCAL_FILE>"`). Omitting `&_dom=cdsp` returns `0xe`.
  - **Debugging tip for Redmagic Android 16:** `logcat` ring buffers report `0 B readable` (`main: 1 MiB consumed, 0 B readable`) under shell. Preloading a 15-line `__android_log_print` wrapper (`liblogwrap.so`) onto our own binary redirects all `libcdsprpc.so` + DSP `adspmsgd` `CDSP0:[DU]` logs directly to `stderr`!
- **64-bit `l2fetch(Rs, Rtt)` operand bug note:** Per `hvx_internal.h` `HEXAGON_V64_CREATE_H(dir, stride, width, height)`, `r4 = (width << 16) | height`, `r5 = (dir << 16) | stride` (swapping `width`/`height` causes 512× overfetch + SMMU PD crash `0x8000040d`). Also `l2fetch` cannot be predicated and cannot share a packet with `vmem`. On SM8850 v81, the hardware stream prefetcher (`vmem:nt`, NO `l2fetch`) is faster anyway (`50.18` vs `44.44 GB/s`).
- **Adreno 840v2 OpenCL zero-copy DMA-BUF:** `dlopen("/vendor/lib64/libOpenCL.so")`. Import `rpcmem_to_fd(ptr)` via `CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR | CL_MEM_EXT_HOST_PTR_QCOM` with `allocation_type = CL_MEM_ION_HOST_PTR_QCOM (0x40A8)` and `host_cache_policy = CL_MEM_HOST_IOCOHERENT_QCOM (0x40A9)`.
- **Oryon Gen 3 ARM SME compile flag:** `aarch64-linux-android35-clang -O3 -march=armv9-a+sme` (`mova z2.s, p1/m, za0h.s[w12, #0]`).

---

## 3. Exact Raw Measurements

### 3.1 `remote_dsp_capability` (CDSP Domain 3) & Unsigned PD Open

```text
=== REDMAGIC 11 PRO (SM8850) CDSP CAPABILITIES ===
  DOMAIN_SUPPORT                   = 1 (0x1)
  UNSIGNED_PD_SUPPORT              = 1 (0x1)
  ARCH_VER                         = 32897 (0x8081)
  HVX_SUPPORT_64B                  = 0 (0x0)
  HVX_SUPPORT_128B                 = 8 (0x8)
  VTCM_PAGE                        = 8388608 (0x800000)
  VTCM_COUNT                       = 1 (0x1)
  HMX_SUPPORT_DEPTH                = 0 (0x0)       <-- quirk: HMX IS present & active!
  HMX_SUPPORT_SPATIAL              = 0 (0x0)       <-- quirk: HMX IS present & active!
  ASYNC_FASTRPC_SUPPORT            = 0 (0x0)
  STATUS_NOTIFICATION_SUPPORT      = 1 (0x1)
  EXTENDED_MAP_SUPPORT             = 1 (0x1)
  HANDLE_PRIORITY_SUPPORT          = 8 (0x8)
  DSPQUEUE_SUPPORT                 = ERR 0xe (14)
  READONLY_IMPORT_BUFFER_SUPPORT   = ERR 0xe (14)

=== ENABLING UNSIGNED PD ON CDSP ===
  remote_session_control(UNSIGNED_MODULE) rc = 0x0 (0)
  npu_probe_open("<LOCAL_FILE>") rc = 0x0 (0)

=== DSP HARDWARE INFO (REAL SILICON, DCVS_v3 MAX + CENG_bus MAX + HMX_v2 EXP_MAX) ===
  get_info rc            = 0x0
  hw_threads             = 12
  qurt_arch_version      = 0x8081 (v129 / Hexagon v81)
  hvx_units (raw)        = 0x800 (128B=8, 64B=0)
  hmx_units_concurrent   = 1 (via HAP_compute_res_acquire; qurt_hmx_try_lock returns 0!)
  vtcm_avail_bytes       = 8388608 (8.00 MB), max_page=8388608 (8.00 MB), num_pages=1
  vtcm_locked_bytes      = 8388608 (8.00 MB)
  power_l5_rc            = 0x0, clk_l5_mhz = 2112 MHz
  power_max_rc           = 0x0, clk_max_mhz = 2112 MHz
  hmx_pwr_rc             = 0x0, hmx_clk_mhz = 1785 MHz, dma_clk_mhz = 0 MHz
  HAP_power_get_max_speed: core=3000 MHz, bus=2147483647 MHz | max_bus_bw=2.15 GB/s
  hmx_lock_rc            = 0x0 (mode=2: HAP_compute_res_hmx_lock)
```
*(Device note: `/dev/fastrpc-cdsp` is `crw-rw-r-- system:system`, so `libcdsprpc.so` automatically routes open through the Qualcomm AIDL HAL `vendor.qti.hardware.dsp.IDspService/default` and dups a privileged device fd cleanly.)*

### 3.2 HMX v81 FP16 Correctness, Bias Layout, Sustained TFLOPS & Extra Precision ISAs

```text
=== HMX FP16 256B BIAS/SCALE LAYOUT PROBE (32x32*32x32, 1.0*0.5, expect 16.0 = 0x4C00) ===
  pat= 0 (all zeros):                 cyc=474 nz=   0 s=[0x0000,0x0000,0x0000] val0=0     max_err=16
  pat= 5 (first 128B f32 1.0):        cyc= 80 nz=1024 s=[0x3f80,0x3f80,0x3f80] val0=1.875 max_err=14.125
  pat= 6 (first 128B fp16 1.0):       cyc= 80 nz=1024 s=[0x4c40,0x4c40,0x4c40] val0=17    max_err=1
  pat= 7 (u16[2c]=0, u16[2c+1]=1.0):  cyc= 80 nz=1024 s=[0x3c00,0x3c00,0x3c00] val0=1     max_err=15
  pat= 8 (u16[2c]=1.0, u16[2c+1]=0):  cyc= 80 nz=1024 s=[0x4c00,0x4c00,0x4c00] val0=16    max_err=0
  >>> EXACT MATCH FOUND at pattern_id=8 (max_err == 0, all 1024 outputs == 16.0)!

=== HMX FP16 NON-CONSTANT FULL AHF CORRECTNESS TEST (32xK * Kx64) ===
  AHF [32x 32]*[ 32x64]: rc=0x0 | max_err=0 | mismatches=0/2048 | pcycles=2721
  AHF [32x128]*[128x64]: rc=0x0 | max_err=0 | mismatches=0/2048 | pcycles=876
  AHF [32x512]*[512x64]: rc=0x0 | max_err=0 | mismatches=0/2048 | pcycles=885

=== HMX FP16 RAW V81 ASSEMBLY THROUGHPUT @ 2112 MHz core / 1785 MHz HMX ===
  HMX [32x 512]*[ 512x32] x4000:    168 us (   353983 cyc,   88.5 cyc/call) =>  24.97 TFLOPS |   5924 MAC/pcyc | max_err=0 nz=1024
  HMX [32x1024]*[1024x32] x4000:    314 us (   661983 cyc,  165.5 cyc/call) =>  26.72 TFLOPS |   6336 MAC/pcyc | max_err=0 nz=1024
  HMX [32x2048]*[2048x32] x4000:    622 us (  1315448 cyc,  328.9 cyc/call) =>  26.97 TFLOPS |   6377 MAC/pcyc | max_err=0 nz=1024 (2x chained K=1024)
  HMX [32x1024] ACC-ONLY  x4000:    306 us (   647211 cyc,  161.8 cyc/call) =>  27.41 TFLOPS |   6481 MAC/pcyc
```
*(Theoretical check: `8,192 FP16 MAC/HMX-cycle × 1.785 GHz × 2 = 29.25 TFLOPS`; measured `27.41 TFLOPS` = **93.7% of silicon peak**!)*

- **HMX v81 Extra ISA Modes (from `hmx_hexagon_protos.h` + live execution check @ 1824 MHz core, 1000 calls, 64 KB `n2k=32` croton tiles — all executed cleanly with `rc=0x0`):**
  - `activation.ub = mxmem(R0,R1):deep; weight.b = mxmem(R2,R3); cvt.ub = acc(R6)` — **OK** (`224 us`, `408.4 pcyc/call`, `sample0=0x3c3c3c3c`)
  - `activation.f8 = mxmem(R0,R1):deep; weight.f8 = mxmem(R2,R3); cvt.hf = acc(R6)` — **OK** (`229 us`, `416.8 pcyc/call`)
  - `activation.ub = mxmem(R0,R1):deep; weight.n = mxmem(R2,R3); cvt.ub = acc(R6)` — **OK** (`152 us`, `277.7 pcyc/call`, `sample0=0x3c3c3c3c`)
  - Additional v81 assembler opcodes verified in `hmx_hexagon_protos.h`: `weight.n:2x`, `weight.c`, `weight.sc`, `weight.sm`, `weight.sbit`, `weight.ubit`, `:cm` (channel-major), `mxswapacc.hf`.
  - **`qhl_hlx` in SDK 6.7.0.0:** Exists at `/opt/hexagon/6.7.0.0/libs/qhl_hlx`, but per its `README.md`, HLX is gated at **`HEX_ARCH >= 85`** (not present on v81).

### 3.3 Hexagon v81 Hardware User DMA (`dmstart`/`dmwait`) DDR → VTCM (128 MiB × 4 = 512 MiB, 100% Byte-Verified)

```text
=== VERIFIED UDMA (dmstart/dmwait) DDR -> VTCM @ 2112 MHz core (DCVS_v3 MAX + CENG_bus MAX) ===
  256KB single DDR-desc (cached)      :   6508 us =>  41.25 GB/s | ok=1024/1024 dstate=0x3 st=0x0
  256KB single DDR-desc (srcbypass)   :   4007 us =>  66.99 GB/s | ok=1024/1024 dstate=0x3 st=0x0
  256KB chained DDR-desc (srcbypass)  :   3749 us =>  71.60 GB/s | ok=1024/1024 dstate=0x3 st=0x0
  1MB single DDR-desc (cached)        :  12122 us =>  44.29 GB/s | ok=512/512   dstate=0x3 st=0x0
  1MB single DDR-desc (srcbypass)     :   7375 us =>  72.80 GB/s | ok=512/512   dstate=0x3 st=0x0
  1MB single DDR-desc (src+dstbyp)    :   7335 us =>  73.19 GB/s | ok=512/512   dstate=0x3 st=0x0
  1MB chained DDR-desc (cached)       :  11836 us =>  45.36 GB/s | ok=512/512   dstate=0x3 st=0x0
  1MB chained DDR-desc (srcbypass)    :   7124 us =>  75.36 GB/s | ok=512/512   dstate=0x3 st=0x0
  1MB chained DDR-desc (src+dstbyp)   :   7134 us =>  75.26 GB/s | ok=512/512   dstate=0x3 st=0x0
  2MB chained DDR-desc (cached)       :  11867 us =>  45.24 GB/s | ok=256/256   dstate=0x3 st=0x0
  2MB chained DDR-desc (srcbypass)    :   7135 us =>  75.24 GB/s | ok=256/256   dstate=0x3 st=0x0
  2MB chained DDR-desc (src+dstbyp)   :   7143 us =>  75.16 GB/s | ok=256/256   dstate=0x3 st=0x0
  1MB single VTCM-desc (cached)       : rc=0x8000040d (PD crash — descriptors MUST be in DDR!)
```
*(An average `1.18 MB` `IQ3_XXS` expert transfers DDR → VTCM in **`16.1 µs`** asynchronously with **0% HVX/HMX cycles**!)*

### 3.4 Multi-Thread HVX v81 VLIW Assembly & Scalar LPDDR5X Read Bandwidth (128 MiB × 5 = 640 MiB)

```text
Mode 0: HVX_pf4k_512B  (with mips_bw 100GB/s vote, 1824 MHz core; 4T @ 2112 MHz no-CENG was 40.69 GB/s)
   1T:  27521 us => 24.38 GB/s (13.37 B/pcyc, csum=0xa000000b)
   2T:  18601 us => 36.08 GB/s (19.78 B/pcyc, csum=0xa000000b)
   4T:  15637 us => 42.92 GB/s (23.53 B/pcyc, csum=0xa000000b)
   6T:  15600 us => 43.02 GB/s (23.58 B/pcyc, csum=0x9cba0003)
   8T:  15806 us => 42.46 GB/s (23.28 B/pcyc, csum=0xa000000b)
  12T:  15788 us => 42.50 GB/s (23.30 B/pcyc, csum=0xd03e0005)

Mode 1: HVX_pf16k_1KB
   4T:  15102 us => 44.44 GB/s | 8T: 16038 us => 41.84 GB/s | 12T: 15717 us => 42.70 GB/s

Mode 2: HVX_nopf (pure HW stream prefetcher, no l2fetch)
   1T:  43225 us => 15.53 GB/s ( 8.51 B/pcyc)
   2T:  22507 us => 29.82 GB/s (16.35 B/pcyc)
   4T:  13471 us => 49.82 GB/s (27.31 B/pcyc)
   6T:  13681 us => 49.05 GB/s (26.89 B/pcyc)
   8T:  14819 us => 45.29 GB/s (24.83 B/pcyc)
  12T:  14010 us => 47.90 GB/s (26.26 B/pcyc)

Mode 3: HVX_nt_pf16k
   4T:  15205 us => 44.14 GB/s | 8T: 15813 us => 42.44 GB/s | 12T: 15676 us => 42.81 GB/s

Mode 4: SCALAR_memd
   1T:   6.12 GB/s | 2T: 7.43 GB/s | 4T: 9.72 GB/s | 6T: 10.00 GB/s | 8T: 10.27 GB/s | 12T: 12.14 GB/s
   (@ 2112 MHz core: 1T 6.39 | 2T 9.70 | 4T 12.86 | 6T 16.14 | 8T 10.41 | 12T 11.16 GB/s)

Mode 5: HVX_nt_nopf (:nt loads, NO l2fetch — BEST HVX vmem mode!)
   1T:  43009 us => 15.60 GB/s ( 8.55 B/pcyc, csum=0xa000000b)
   2T:  22165 us => 30.28 GB/s (16.60 B/pcyc, csum=0xa000000b)
   4T:  13373 us => 50.18 GB/s (27.51 B/pcyc, csum=0xa000000b)
   6T:  13460 us => 49.86 GB/s (27.33 B/pcyc, csum=0x9cba0003)
   8T:  13924 us => 48.20 GB/s (26.42 B/pcyc, csum=0xa000000b)
  12T:  13698 us => 48.99 GB/s (26.86 B/pcyc, csum=0xd03e0005)
  (@ 2112 MHz core with CENG_bus only: 4T 47.23–47.66 | 6T 47.81–48.18 | 8T 46.02–46.27 GB/s)
```

### 3.5 HVX `vgather` 256×8B LUT vs LUT-Free Planar `W4_G64` / `W3_G64` Unpack (Inside VTCM, 20,000 iters/thread)

| Kernel Mode | 1T `pcyc/256w` | 1T Out GB/s | 4T `pcyc/256w` | 4T Out GB/s | 8T `pcyc/256w` | **8T Out GB/s** | **8T Equiv Compressed In GB/s** | **Vs `75.36 GB/s` uDMA** |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **0: `vgather.w` 2×1KB** (`256 u8 / 2g`) | 12.07 | 38.7 | 9.24 | 50.6 | 7.88 | 59.2 | **22.7 GB/s** (`3.06 bpw`) | **3.3× TOO SLOW** (LUT-bound) |
| **1: `vgather.h` 4×512B** (`256 fp16 / 4g`) | 16.12 | 58.0 | 10.98 | 85.1 | 9.16 | 102.0 | **19.5 GB/s** (`3.06 bpw`) | **3.9× TOO SLOW** (LUT-bound) |
| **2: `vgather.h + XOR + vmpy.hf`** (`IQ3→FP16`) | 56.21 | 16.6 | 15.63 | 59.8 | 10.79 | 86.6 | **16.6 GB/s** (`3.06 bpw`) | **4.5× TOO SLOW** (LUT-bound) |
| **3: Planar `W4_G64 → int8`** (zero LUT) | 5.55 | 84.3 | 1.40 | 334.4 | **0.77** | **602.4** | **320.0 GB/s** (`4.25 bpw`) | **4.2× HEADROOM** (hidden!) |
| **4: Planar `W4_G64 → FP16 scaled`** (zero LUT) | 26.09 | 35.7 | 6.54 | 142.7 | **3.29** | **284.0** | **75.4 GB/s** (`4.25 bpw`) | **1.0× MATCHED** (hidden!) |
| **5: Planar `W3_G64 (2b+1b) → int8`** (zero LUT) | 9.09 | 51.2 | 2.29 | 203.8 | **1.16** | **401.6** | **163.1 GB/s** (`3.25 bpw`) | **2.2× HEADROOM** (hidden!) |

*(Notice: for `IQ3_XXS` `3.06 bpw`, register-based `vlut16`/`vlut32` or byte-packing with `vrmpy` is strongly preferable over VTCM `vgather` where feasible; for `Q4-RM11-HVX`, LUT-free planar `W4/W3/W2_G64` completely eliminates the `vgather` crossbar bottleneck!)*

### 3.6 Full-SoC Shared LPDDR5X Bandwidth, NoC Contention, Adreno 840v2 OpenCL & Oryon Gen 3 ARM SME

#### Oryon Gen 3 ARM SME (`6 × 3.63 GHz` perf + `2 × 4.61 GHz` prime)
- `/proc/cpuinfo` flags: `sve sve2 svei8mm svebf16 i8mm bf16 sme smei8i32 smef16f32 smeb16f32 smef32f32`
- `AT_HWCAP2 = 0x000040003cbb73ef`, **`rdsvl` = `64 bytes` (`512 bits`, ZA tile = `16×16` fp32)**
- Correctness from unrooted `adb shell`: **`smef16f32` (`2× fmopa 1.0*0.5`) = `2.000` OK**, **`smei8i32` (`2× smopa 2*3`) = `48` OK** (zero `SIGILL`!)
- Throughput:
  - FP16→FP32 (`fmopa`): `1T prime = 0.34 TFLOPS` | `2T prime = 0.34 TFLOPS` | `6T perf = 0.04 TFLOPS` | `8T all = 0.05 TFLOPS`
  - INT8→INT32 (`smopa`): `1T prime = 1.34 TOPS` | `2T prime = 1.37 TOPS` | `8T all = 0.81 TOPS`
  - **Finding:** 1T == 2T on prime proves a **single shared SME matrix unit**, ~**80× slower** than Hexagon v81 HMX (`27.41 TFLOPS`). Do not offload matmuls to Oryon SME.

#### Oryon Gen 3 CPU Solo LPDDR5X Read BW (`192 MiB` NEON `vld1q_u64`, cool `25.0 °C`, `csum=0x0000000d90000000`)
- `1T prime (4.61 GHz)`: **`19.92 GB/s`** | `1T perf (3.63 GHz)`: **`16.25 GB/s`**
- `2T prime`: **`36.57 GB/s`** | **`4T (2P+2p)`: `54.91 GB/s`**
- `6T perf`: `42.91 GB/s` | `6T (2P+4p)` fixed: `45.48 GB/s` (**free-running: `53.86–58.51 GB/s`!**)
- `8T all` fixed: `47.08 GB/s` (limited by straggler slower perf cores on equal-sized chunks)

#### Adreno 840v2 OpenCL 3.0 (`/vendor/lib64/libOpenCL.so`)
- Device: `QUALCOMM Adreno(TM) 840` (`OpenCL 3.0`, **12 CUs**, Global Mem **`7.44 GiB`**, Max single alloc **`2.00 GiB`**, Global Cache `1024 KB`, Local Mem `32 KB`).
- Extensions: `cl_qcom_ext_host_ptr=1`, `cl_qcom_dmabuf_host_ptr=1`, `cl_qcom_ext_host_ptr_iocoherent=1`, `cl_khr_fp16=1`, `cl_khr_subgroups=1`, `cl_khr_integer_dot_product=1`.
- **Zero-copy DMA-BUF import of `rpcmem` fd (`CL_MEM_ION_HOST_PTR_QCOM 0x40A8` + `CL_MEM_HOST_IOCOHERENT_QCOM 0x40A9`):** **PASS!** (`csum=0xfc000000` matches `CL_MEM_COPY_HOST_PTR` bit-for-bit!)
- Read BW (`192 MiB` `uint4` unrolled 4×): cold clock `29.66 GB/s` (`gws=131072`) → **pre-warmed burst `44.49 GB/s`**, **sustained `40.34–40.93 GB/s`**.

#### Concurrent Full-SoC NoC Contention Matrix (`3 × 192 MiB` independent buffers, overlapped window)

| Combo | Run 1 (1.2s, `HVX_nopf`) NPU / GPU / CPU → **TOTAL** | Run 2 (1.5s, `HVX_nt_nopf`, cool 25°C) NPU / GPU / CPU → **TOTAL** |
|---|---|---|
| **Solo NPU (uDMA `srcbypass=1`)** | — | **`75.36 GB/s`** (single master, DDR→VTCM, 0% HVX!) |
| **Solo NPU (HVX inner loop)** | `49.82 GB/s` | **`50.18 GB/s`** (4T `:nt`, `nopf`) |
| **Solo NPU (4T incl. FastRPC)** | `41.05 GB/s` | `43.11 GB/s` |
| **Solo NPU (8T incl. FastRPC)** | `41.25 GB/s` | `42.61 GB/s` |
| **Solo GPU (DMA-BUF ZC)** | `40.93 GB/s` | `40.34 GB/s` (`44.49 GB/s` burst) |
| **Solo CPU (6T free-run NEON)** | **`58.51 GB/s`** | `53.86 GB/s` |
| **NPU (4T HVX) + GPU** | `30.49 + 33.96` → **`64.45 GB/s`** | `31.00 + 31.35` → `62.34 GB/s` |
| **NPU (8T HVX) + GPU** | `31.43 + 31.34` → `62.77 GB/s` | `31.62 + 31.10` → `62.72 GB/s` |
| **NPU (4T HVX) + CPU (6T)** | `35.44 + 29.02` → **`64.46 GB/s`** | `33.17 + 26.05` → `59.22 GB/s` |
| **GPU + CPU (6T)** | `39.99 + 23.76` → `63.75 GB/s` | `40.65 + 22.30` → `62.95 GB/s` |
| **NPU + GPU + CPU (all 3)** | `28.52 + 19.82 + 18.23` → **`66.57 GB/s`** | `27.53 + 18.65 + 16.96` → `63.15 GB/s` |
| **SHARED same DMA-BUF fd (NPU+GPU)** | `30.45 + 32.55` → **`63.00 GB/s`** | `29.77 + 29.63` → `59.40 GB/s` |

- **Takeaway:** Heterogeneous NPU+GPU gives **+28% to +57%** over cached HVX `vmem` (`41–50 → 64.5 GB/s`), **HOWEVER** Hexagon v81 **uDMA `srcbypass=1` alone hits `75.36 GB/s`!** Thus our primary decode path should be **pure Hexagon v81 CDSP double-buffered `uDMA srcbypass=1` → 8 MB VTCM**. Adreno 840v2 (`7.44 GiB` VA) remains verified zero-copy if ever used to execute Tier-2 warm experts in parallel without `memcpy`.

### 3.7 `rpcmem_alloc2` Multi-GB Ceiling & `fastrpc_mmap` Simultaneous DSP Mapping

- **`rpcmem_alloc2` safe allocation probe (`512 MiB` chunks, touched every `4 MiB`, guard stop at `MemAvailable < 1.37 GiB`):**
  - Before: `Total=14.88 GiB | MemAvail=9.03 GiB | SwapFree=9.57 GiB`
  - Allocated **`19 × 512 MiB = 9.50 GiB`** cleanly (`fd 19..37`, zero `lmkd` kill!). Note at chunks 4..8 (`2.5→4.5 GiB`) kernel reclaimed ~2.5 GiB file cache / compressed ~1.2 GiB into zRAM (`SwapFree 9.57 → 8.34 GiB`).
  - Peak: `MemAvail=1.29 GiB | Free=0.28 GiB | SwapFree=8.34 GiB`
  - Single **`3.0 GiB`** `rpcmem_alloc2`: **OK!**
  - After free: `MemAvail=7.86 GiB` (later rose to `10.08 GiB` once caches settled).
  - **Recommended production RAM cap:** **`7.5–8.5 GiB`** total (`~1.5–2.0 GiB` headroom for Android 16 + UI + browser).
- **Simultaneous DSP mapping (`fastrpc_mmap` — note deprecated `remote_mem_map`/`remote_mmap64` return `0xe` `AEE_EBADPARM`):**
  ```text
  -- FASTRPC_MAP_FD (standard 32b VA) --
    chunk[0] OK (0.5 GiB): fd=18 drc=0x0 dsp_va=0xcfe00000 pa=0x6000000dfe00000 ptr=4B sentinel=MATCH!
    chunk[1] OK (1.0 GiB): fd=19 drc=0x0 dsp_va=0xafe00000 pa=0x6000000bfe00000 ptr=4B sentinel=MATCH!
    chunk[2] OK (1.5 GiB): fd=20 drc=0x0 dsp_va=0x8fe00000 pa=0x60000009fe00000 ptr=4B sentinel=MATCH!
    chunk[3] OK (2.0 GiB): fd=21 drc=0x0 dsp_va=0x6fe00000 pa=0x60000007fe00000 ptr=4B sentinel=MATCH!
    chunk[4] OK (2.5 GiB): fd=22 drc=0x0 dsp_va=0x4fe00000 pa=0x60000005fe00000 ptr=4B sentinel=MATCH!
    chunk[5] OK (3.0 GiB): fd=23 drc=0x0 dsp_va=0x2fe00000 pa=0x60000003fe00000 ptr=4B sentinel=MATCH!
    chunk[6] OK (3.5 GiB): fd=24 drc=0x0 dsp_va=0x0fe00000 pa=0x60000001fe00000 ptr=4B sentinel=MATCH!
    chunk[7] FAILED rc=0x80000600  => PEAK = 3.5 GiB (7 x 512 MiB)

  -- FASTRPC_MAP_FD_EXTENDED --
    chunk[0..6] fastrpc_mmap OK (3.5 GiB), chunk[7] FAILED rc=0x80000600
    (HAP_mmap_get returns 0x80000414 AEE_EUNSUPPORTED for extended maps)

  -- FASTRPC_MAP_FD_DELAYED + HAP_mmap2 --
    chunk[0..6] OK (3.5 GiB, all sentinel=MATCH! via transient dsp_va=0xcfe00000), chunk[7] FAILED rc=0x80000600

  -- FASTRPC_MAP_FD_DELAYED_EXTENDED + HAP_mmap2 --
    chunk[0..1] OK (1.0 GiB, HAP_mmap2 returns -1), chunk[2] FAILED rc=0x80000600
  ```

### 3.8 UFS 4.1 `O_DIRECT` Storage Benchmark (`512 MiB` Non-Repeating PRNG File, Cleaned Up)

```text
  write+fsync 512 MB: 524.7 MB/s (1.02s)
  O_DIRECT open: OK!
  4KB rand QD1  (Engram row sync) :    40.3 MB/s |     9843 IOPS |   101.6 us/op (eff)
  4KB rand QD4  (Engram rows)     :   217.2 MB/s |    53034 IOPS |    18.9 us/op (eff)
  4KB rand QD8  (Engram rows)     :   424.0 MB/s |   103518 IOPS |     9.7 us/op (eff)
  4KB rand QD16 (Engram rows)     :   528.9 MB/s |   129136 IOPS |     7.7 us/op (eff)
  128KB rand QD4                  :  2344.7 MB/s |    17888 IOPS |    55.9 us/op (eff)
  1.18MB rand QD1 (IQ3_XXS exp)   :  2063.8 MB/s |     1702 IOPS |   587.5 us/op (eff)
  1.18MB rand QD4 (IQ3_XXS exp)   :  3528.5 MB/s |     2910 IOPS |   343.6 us/op (eff)
  1.18MB rand QD8 (IQ3_XXS exp)   :  3551.4 MB/s |     2929 IOPS |   341.4 us/op (eff)
  1.66MB rand QD4 (Q4_0 exp)      :  3548.7 MB/s |     2083 IOPS |   480.2 us/op (eff)
  4MB seq QD1  (512 MB full)      :  3034.6 MB/s |      724 IOPS |  1382.2 us/op (eff)
  4MB seq QD4  (512 MB full)      :  3107.7 MB/s |      741 IOPS |  1349.7 us/op (eff)
```
- **Engram BF16 (`16 × 4 KB` `O_DIRECT` rows/tok at QD16):** `16 × 7.7 µs =` **`~123 µs/token`** (**0.12 ms — negligible, 0 MB RAM!**).
- **Cold `IQ3_XXS` expert (`1.18 MB` at QD8):** **`341 µs` eff/expert** (8 simultaneous cold misses ≈ **`2.73 ms`**).

### 3.9 Wi-Fi ADB Push Throughput (`64 MiB` Random File, Deleted on Both Ends)

- `adb push`: **`5.1 MB/s`** (`67,108,864 B` in `12.444s`; wall `13.001s` = **`5.16 MB/s` / `4.92 MiB/s`**).
- Projected Wi-Fi push times:
  - `qwen4_iq3xxs.q4rm` (`15.53 GB`): **~50.1 min**
  - `engram_bf16.q4e` (`40.96 GB`): **~132.3 min (~2.2 hr)**
  - `engram_q8.q4e` (`21.76 GB`): **~70.3 min** | `engram_iq4nl.q4e` (`11.52 GB`): **~37.2 min**
  - `dflash2_q8.q4d` (`420 MB`): **~1.4 min**
- **Recommendation:** Plug in USB-C 3.2 wired ADB (or local HTTP/5GHz Wi-Fi 7 `curl` straight from PC) for multi-GB model transfers.

### 3.10 `com.termux` Access & Android 16 Permissions Check

- Installed package: `com.termux`, `uid=u0_a727 (appId=10727)`, `versionCode=142`, **`versionName=googleplay.2026.10.09`**, **`targetSdk=37`**, `MANAGE_EXTERNAL_STORAGE` declared, **not debuggable** (`run-as com.termux` denied without root).
- `/data/local/tmp` is `drwxrwx--x shell:shell u:object_r:shell_data_file:s0` → Android 16 SELinux (`enforcing=1`) **prevents** `untrusted_app` (`com.termux`) from accessing or executing `/data/local/tmp/npu_probe/npu_probe_host`.
- **Shared writable path without root:** `/sdcard/Android/data/com.termux/files/` (`drwxrws--- u0_a727:ext_data_rw`; `shell` holds `gid=1078(ext_data_rw)` and `1015(sdcard_rw)`).
- **Caveats for running inside Termux:**
  1. Play Store Termux targets `SDK 37` (W^X blocks `execve` from writable `$HOME` unless run via Termux's loader or switched to F-Droid Termux `targetSdk=28`).
  2. `/sdcard` is backed by **FUSE** (slower `O_DIRECT` vs native `dm-59` under `/data/local/tmp/`).
  3. `/vendor/lib64/libcdsprpc.so` is `same_process_hal_file` (SP-HAL), loadable without blinding `LD_LIBRARY_PATH` — note per `docs/ONLINE_RESEARCH_2026.md` avoid blindly prepending `/vendor/lib64` when mixing OpenCL+FastRPC inside Termux.
- **Best zero-friction UX on unrooted Android 16:** Run `q4-npu --serve` in `/data/local/tmp/q4-npu/` via `adb shell` (native `3.55 GB/s` `O_DIRECT` + verified AIDL HAL Unsigned PD), serving the embedded UI on `http://127.0.0.1:8080` directly to the phone's browser & Termux.

---

## 4. Analytical Decode Bandwidth Ceiling (Real Silicon `75.36 GB/s` uDMA)

| Active Quant Profile | Active Bytes / Tok (0-miss) | Raw DRAM Ceiling (`75.36 GB/s` uDMA) | Dequant Ceiling (8T HVX) | Bottleneck |
|---|---:|---:|---:|---|
| `GSQ-RCO IQ3_XXS` (if `vgather` LUT) | ~2.11 GB | `35.7 tok/s` | **`7.9–10.8 tok/s`** (`16.6–22.7 GB/s` in) | **VTCM `vgather` LUT!** |
| `GSQ-RCO IQ3_XXS` (dense `Q6_K`/`Q8_0` planar + `IQ3` only 0.38 GB/tok!) | ~2.11 GB (`1.73 GB` dense + `0.38 GB` MoE) | **`35.7 tok/s`** | `1.73/163 + 0.38/22.7 = 27.3 ms` → **`~36.6 tok/s`** (`0.028s`) | **Nearly matched!** (dense is Q8_0/Q6_K, NOT LUT!) |
| **`Q4-RM11-HVX` Profile A** (`W4/W3_G64`, zero LUT) | ~1.30 GB | **`58.0 tok/s`** | `163–320 GB/s` in → `125+ tok/s` | **100% LPDDR5X uDMA-bound!** |
| **`Q4-RM11-HVX` Profile B** (`~2.6 bpw` experts, zero LUT) | ~1.20 GB | **`62.8 tok/s`** | `163–320 GB/s` in → `135+ tok/s` | **100% LPDDR5X uDMA-bound!** |

*(Plus native Dec 7 MTP `blk.40` or `DFlash2` speculative decoding multiplies effective tok/s further; with `Q4-RM11-HVX` planar format + `uDMA srcbypass=1`, zero-miss decode ceiling nearly **doubles** over naive HVX `vmem` `IQ3_XXS`!)*

---

## 5. Tier-2 Warm-RAM (`~5.0 GiB`) Hybrid Offloading Real-Silicon A/B Probe (`#51`)

- **Binary / Repro:** `probe/tier2_hybrid_probe.c` (stage `[6/6]` of `probe/build_probe.sh`, compiled with `aarch64-linux-android35-clang -O3 -march=armv8.4-a+dotprod+fp16`). Pushed to `/data/local/tmp/npu_probe/tier2_hybrid_probe` (`120,240 B`).
- **Real-Data & Anti-Cache-Bias Protocol:**
  - Expert geometry: exact `include/q4_format.h` (`H=2048`, `I=512`, 3 SwiGLU matrices = `3,145,728` weights/expert): **`W4_G64 = 1,671,168 B` (`1.594 MiB`)**, `W3_G64 = 1,277,952 B`, `IQ3_XXS exact = 1,204,224 B`, nominal **`1.18 MiB = 1,236,992 B`**.
  - Weight pools (`256 MiB` GPU = `152` experts; **`384 MiB` disjoint CPU = `228` experts → `38` disjoint experts = `63.5 MB`/thread at `6T`**, eliminating inter-thread L2/SLC chasing observed in Run 1!) filled with **real quantized weight bytes** read from `/data/local/tmp/q4/qwen4_iq3xxs.q4rm` (`POSIX_FADV_DONTNEED`, FP16 scale plane clamped to finite normal `[2^-9, 2^-6]`).
  - Independent `192 MiB` NPU `uDMA srcbypass=1` buffer (`1 MiB` chained DDR descriptors, `flags=21`, **`vbad=0`** on every call) + `128 MiB` Tier-1 copy destination.
  - All 3 `W4_G64` SwiGLU kernels verified against scalar FP32 reference (`gate+up+SiLU*up+down` → `4 KiB` FP16 output):
    - Oryon Gen 3 NEON `sdot` (`vdotq_s32`): **`cos = 0.999901`**, `max_abs_err = 0.01538`
    - Adreno 840v2 OpenCL 3.0 `DP4A-ROW` (`dot_acc_sat(char4, char4, int)`, exact shared layout): **`cos = 0.999901`**, `max_abs_err = 0.01538` (`enq=0 fin=0`)
    - Adreno 840v2 OpenCL 3.0 `DP4A-COL` (`dot_acc_sat`, genuinely transposed expert #0): **`cos = 0.999901`**, `max_abs_err = 0.01538` (`enq=0 fin=0`)
    - Adreno 840v2 OpenCL FP16 (`convert_half4`): `cos = 1.000000`, `max_abs_err = 0.00073–0.00113`
  - **Runs & Thermal State:**
    - Run 1 (`v1`, full A + Path 1 + Path 2 + Path 3): `MemAvail = 9.31 GiB`, battery **`28.0 → 28.0 °C` (`+0.0 °C`)**, `2,112 MHz` DSP / `1,785 MHz` HMX.
    - Run 2 (`v2 --fast`, disjoint `384 MiB` CPU pool, Path 3 + ABBA matrix): `MemAvail = 8.79 GiB`, battery **`29.0 → 31.0 °C` (`+2.0 °C`)**.
    - Run 3 (`v3 --dp4a`, verified Adreno `DP4A-ROW`/`COL` + ABBA matrix): `MemAvail = 8.44 GiB`, battery **`33.0 → 33.0 °C` (`+0.0 °C`)**.

### 5.1 Three Major Hardware Discoveries

1. **Hexagon `CENG_bus MAX` (`DCVS_v3 MAX`) unlocks +25% to +50% LPDDR5X BW for CPU & GPU too!**
   - In Section 3.6 (before `npu_probe_get_info` locked LPDDR5X DVFS to peak), solo CPU `6T NEON` peaked at `53.9–58.5 GB/s` and solo Adreno `uint4` peaked at `40.3–44.5 GB/s`.
   - With Hexagon `CENG_bus MAX` active: **Solo CPU `6T NEON` = `69.72–72.98 GB/s` (`+25%`)**, **Solo Adreno `uint4` = `61.47–62.27 GB/s` sustained (`65.95 GB/s` burst, `+50%`)!** *(Always hold the CDSP bus vote whenever CPU/GPU execute Tier-2 experts!)*
2. **CPU↔CDSP hardware coherency & full `5.0 GiB` Adreno zero-copy bind verified:**
   - `fastrpc_mmap(2 MiB, FASTRPC_MAP_FD)`: CPU scalar write `0x9999888877776666` **without `dc cvac`** is immediately read by DSP `HAP_mmap_get` (**`COHERENT`**!).
   - Adreno 840v2 simultaneously binds **`10 × 512 MiB = 5.0 GiB`** of `rpcmem` fds via `CL_MEM_ION_HOST_PTR_QCOM (0x40A8) + CL_MEM_HOST_IOCOHERENT_QCOM (0x40A9)` with valid GPU VA sentinel reads (`MATCH: 0xabcd0000, 0xabcd0009`).
3. **Adreno 840v2 `convert_half4` vs `DP4A` = `16.0×` Performance Cliff!**
   - Unpacking 4-bit nibbles via `convert_half4(as_uchar4(...)) - 8.0h` collapses to **`3.69–4.06 GB/s` (`411.6–453.4 µs/exp`)** even in a zero-barrier column-major kernel.
   - Switching to OpenCL 3.0 `cl_khr_integer_dot_product` (`dot_acc_sat(char4, char4, int)`, inline `SwiGLU + Q8_G64` requant) hits **`59.07 GB/s` (`28.3 µs/exp`)** pipelined (`55.64 GB/s` ABBA sustained = **`95%` of raw `uint4` BW**!).

### 5.2 Raw Measurements for All 4 Tier-2 Paths

#### Path 1: CPU Copy Tier-2 → Tier-1 (`242 MiB` cold src, `28.0 °C`)
| Threads | Mode | Payload GB/s | Implied `2×` DRAM GB/s | `1.18 MiB` (`µs/exp`) | `W4_G64` (`µs/exp`) |
|---|---|---:|---:|---:|---:|
| `1T (Prime)` | `memcpy` / `stnp(NT)` cold→128M | `32.34` / `33.09` | `64.7` / `66.2` | `38.2` / `37.4` | `51.7` / `50.5` |
| `4T (2P+2p)` | `memcpy` / `stnp(NT)` cold→128M | `25.66` / `32.59` | `51.3` / `65.2` | `48.2` / `38.0` | `65.1` / `51.3` |
| `4T (2P+2p)` | `memcpy` / `stnp` cold→8M ring | `33.10` / `32.79` | `66.2` / `65.6` | `37.4` / `37.7` | `50.5` / `51.0` |
| `6T (2P+4p)` | **`stnp(NT)` cold→128M (best)** | **`33.41`** | **`66.8`** | **`37.0`** | **`50.0`** |
| `6T (2P+4p)` | `memcpy` cold→128M | `32.67` | `65.3` | `37.9` | `51.1` |
| `6T (2P+4p)` | `stnp + dc cvac` →8M ring | `31.75` | `63.5` | `39.0` | `52.6` |
| `8T (all)*` | `stnp` cold→128M *(spin contention)* | `19.65` | `39.3` | `62.9` | `85.0` |

*(`*` With 8 busy-spinning workers, the spinning main thread preempts a worker; always pin ≤6 workers to cores `[2..7]`.) Plus solo `uDMA srcbypass=1` (`72.58–73.31 GB/s`): `16.9–17.0 µs` (`1.18 MiB`) / `22.8–23.0 µs` (`W4_G64`).*

#### Path 2: Dynamic `fastrpc_mmap` / `fastrpc_munmap` Latency (`µs` median, `28.0 °C`)
| Slab Size | Capacity (`W4` / `1.18M`) | Mode & VA Pressure | `mmap` (`µs`) | `get+rd+put` RPC (`µs`) | `munmap` (`µs`) | **`mmap+munmap` (`µs`)** |
|---:|---:|---|---:|---:|---:|---:|
| **`2 MiB`** | `1` / `1` | `MAP_FD` unloaded / **3.0 GiB pin** | `151.4` / `185.9` | `81.7` / `84.3` | `120.2` / `123.3` | **`271.1` / `308.9`** |
| `2 MiB` | `1` / `1` | `MAP_FD_DELAYED` unloaded | `105.8` | `188.2` *(HAP_mmap2)* | `122.5` | `230.0` |
| **`16 MiB`** | `10` / `13` | `MAP_FD` unloaded / **3.0 GiB pin** | `141.2` / `301.1` | `76.0` / `79.6` | `101.6` / `105.9` | **`242.9` / `407.4`** |
| `16 MiB` | `10` / `13` | `MAP_FD_DELAYED` unloaded | `103.5` | `141.6` *(HAP_mmap2)* | `94.7` | `198.6` |
| `64 MiB` | `40` / `54` | `MAP_FD` / `DELAYED` unloaded | `1,202.8` / `171.1` | `72.7` / `167.3` | `118.7` / `108.6` | `1,322.3` / `280.5` |
| **`512 MiB`** | `306` / `414` | `MAP_FD` unloaded / **3.0 GiB pin** | `4,969.7` / `5,742.0` | `71.9` / `79.2` | `168.5` / `195.9` | **`5,148.8` / `5,940.8`** |
| `512 MiB` | `306` / `414` | `MAP_FD_DELAYED` unloaded | `7,745.0` | `179.8` *(HAP_mmap2)* | `234.5` | `7,993.0` |

#### Path 3: In-Place Oryon Gen 3 CPU NEON `sdot` (`vdotq_s32`, `W4_G64`, `1×` DRAM, `4 KiB` output)
- `1T (Prime)`: L2-hot `54.3–63.0 µs/exp` (`26.52–30.78 GB/s`) | Cold `N=152`: `66.7–68.9 µs/exp` (`24.24–25.05 GB/s`).
- `4T (2P+2p)` Cold `N=152`: `27.6–37.1 µs/exp` (`45.03–60.53 GB/s`).
- **`6T (2P+4p)`** *(recommended, cores `[2..7]`, leaving `[0..1]` for FastRPC + UFS + UI)*:
  - L2-hot ceiling: **`15.8 µs/exp` (`105.87 GB/s` @ 28°C)** (`33.9 µs` @ 29°C freq transition).
  - **Cold stream `N=152` (`M=1`, expert-steal):** **`24.8–26.6 µs/exp` (`62.83–67.37 GB/s`, eq `1.18M = 18.4–19.7 µs`)**.
  - **Cold ABBA sustained (disjoint `384 MiB`, `63.5 MB`/thread):** **`29.4–30.1 µs/exp` (`55.50–56.83 GB/s` @ 31–33°C)**.
  - **Per-layer sync `N=1` row-par:** `43.4–43.5 µs/exp` (`38.41–38.54 GB/s`).
  - **Per-layer sync `N=4/lyr` (`K=1`, row-par):** **`41.2–44.1 µs/exp` (`165–176 µs/layer`, `37.89–40.58 GB/s`)** *(can improve toward ~`30 µs` via 1-barrier batched row-steal instead of 4 serial row-par calls)*.
  - **Per-layer sync `N=19/lyr` (`K=8`, expert-steal):** **`27.1–28.6 µs/exp` (`515–543 µs/layer`, `58.53–61.66 GB/s`)**.
  - **Multi-token reuse (`N=152`, same expert):** `M=2`: **`29.6 µs/exp` (`14.8 µs/tok-exp`)** | `M=4`: **`44.2 µs/exp` (`11.0 µs/tok-exp`)** | `M=8`: **`79.6 µs/exp` (`10.0 µs/tok-exp`)** *(cool Run 1: `36.3 / 55.7 / 96.1 µs/exp`)*.

#### Path 4: In-Place Adreno 840v2 OpenCL 3.0 Zero-Copy (`ION_HOST_PTR`, `W4_G64`, `1×` DRAM, `4 KiB` output)
- Empty-kernel `noop` RTT + `clFinish`: **`100.6 µs` med** (`min 87.1`, `146–188 µs` at lower GPU clock); 100-batched amortized **`10.1–31.1 µs/kernel`**.
- **`DP4A-ROW` (exact shared row-major layout with NPU/CPU, `cos=0.999901`):**
  - `N=1` sync: `232.5 µs/exp` (`7.19 GB/s`) | `N=4`: `110.4 µs/exp` (`15.14 GB/s`) | `N=8`: `81.4 µs/exp` (`20.53 GB/s`) | `N=19`: `64.7 µs/exp` (`25.83 GB/s`) | `N=152`: **`58.3 µs/exp` (`28.66 GB/s`)**.
- **`DP4A-COL` (GPU-transposed coalesced layout, `cos=0.999901`):**
  - `N=1` sync: `380.3 µs/exp` (`4.39 GB/s`) | **`N=4` sync (`K=1`): `104.0 µs/exp` (`416 µs/batch`, `16.07 GB/s`)** | `N=8` sync: `57.2 µs/exp` (`29.21 GB/s`) | **`N=19` sync (`K=8`): `43.6 µs/exp` (`829 µs/batch`, `38.32 GB/s`)** | `N=152` sync: `32.4 µs/exp` (`51.51 GB/s`).
  - **Pipelined `N=152`:** **`M=1`: `28.3 µs/exp` (`59.07 GB/s`!)** | `M=2`: `48.4 µs/exp` (`24.2 µs/tok-exp`) | `M=4`: `72.5 µs/exp` (`18.1 µs/tok-exp`) | `M=8`: `124.5 µs/exp` (`15.6 µs/tok-exp`).
  - **ABBA sustained (`v3` @ 33°C):** **`30.0 µs/exp` (`55.64 GB/s`)**.
- *FP16 `convert_half4` (TRAP — DO NOT USE):* `411.6–453.4 µs/exp` (`3.69–4.06 GB/s`, **16× slower**!).

### 5.3 ABBA-Interleaved Concurrent `NPU uDMA srcbypass=1` NoC Matrix (`1.2s` windows, disjoint `384 MiB` CPU pool, `vbad=0`)

| Combo *(Run 2 @ 29–31°C / Run 3 DP4A @ 33°C)* | NPU `uDMA` (`GB/s`) | GPU (`GB/s`) | CPU (`GB/s`) | **Useful SUM (`GB/s`)** | Phys DRAM (`GB/s`) |
|---|---:|---:|---:|---:|---:|
| `Solo NPU uDMA srcbypass=1` | **`71.66–72.78`** *(P2 peak `74.40`)* | — | — | **`71.66–72.78`** | `71.7–72.8` |
| `Solo CPU 6T NEON read_bw` | — | — | `69.72` *(Run 1: `72.98`)* | `69.72` | `69.7` |
| `Solo CPU 6T memcpy` *(payload)* | — | — | `33.67` | `33.67` *(copy only)* | `67.3` (`2×`) |
| `Solo CPU 6T stnp(NT)` *(payload)* | — | — | `34.21` | `34.21` *(copy only)* | `68.4` (`2×`) |
| `Solo CPU 6T W4_G64 sdot` | — | — | **`55.50–56.83`** | **`55.50–56.83`** | `55.5–56.8` |
| `Solo GPU read_bw uint4 (ZC)` | — | `61.99–62.27` | — | `61.99–62.27` | `62.0–62.3` |
| `Solo GPU DP4A-COL W4_G64 (ZC)` | — | **`55.64`** | — | **`55.64`** | `55.6` |
| `uDMA + CPU 6T memcpy` *(Path 1)* | `53.70` | — | `9.20` *(payload)* | `62.89` *(3× amp!)* | `72.10` |
| `uDMA + CPU 6T stnp` *(Path 1 NT)* | `53.96` | — | `8.89` *(payload)* | `62.85` *(3× amp!)* | `71.74` |
| `uDMA + CPU 4T stnp` *(Path 1 NT)* | `53.48` | — | `9.04` *(payload)* | `62.53` *(3× amp!)* | `71.56` |
| `uDMA + CPU 6T read_bw` | `60.45` | — | `11.33` | `71.77` | `71.77` |
| **`uDMA + CPU 6T W4_G64` *(Path 3)*** | **`58.13`** *(R2: `56.27`)* | — | **`12.05`** *(R2: `11.59`)* | **`70.19`** *(R2: `67.85`)* | **`70.19`** |
| `uDMA + CPU 4T W4_G64` *(Path 3)* | `57.48` | — | `10.75` | `68.22` | `68.22` |
| `uDMA + GPU read_bw (ZC)` | `56.02` | `13.56` | — | `69.58` | `69.58` |
| **`uDMA + GPU DP4A-COL W4` *(Path 4)*** | **`55.94`** | **`13.10`** | — | **`69.04`** | **`69.04`** |
| **`GPU DP4A-COL + CPU 6T W4` *(T2 dual)*** | — | **`40.81`** | **`21.69`** | **`62.49`** | **`62.49`** |
| `uDMA + GPU DP4A + CPU 4T W4` *(Trio)* | `45.85` | `10.11` | `12.36` | `68.32` | `68.32` |
| **`uDMA + GPU DP4A + CPU 6T W4` *(Trio)*** | **`45.26`** | **`9.93`** | **`13.07`** | **`68.26`** *(T2=`23.00`!)* | **`68.26`** |

*(SM8850 QoS insight: Total physical LPDDR5X ceiling is shared at `~68–73 GB/s`. Hexagon `uDMA srcbypass=1` claims `~78–83%` priority in 2-way contention and `66%` in 3-way Trio — so hybrid execution does NOT break past `75 GB/s`, it **eliminates Path 1's `3×` DRAM copy amplification**!)*

### 5.4 Final Tier-2 Rollup & Verdict: `K=1` (`144` Tier-2 exp/tok) & `K=8` DFlash2 (`750` Tier-2 exp/step)

| Tier-2 Strategy | DRAM Traffic | `W4_G64` (`µs/exp`) | **`K=1` 144 exp (`ms`)** | **`K=8` 750 exp (`ms`)** | `1.18 MiB` equiv (`µs/exp`) | Extra Layout? | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| **Path 1a:** Serial `stnp 6T` + `uDMA` | `3×` | `73.0` *(+cvac `75.6`)* | `10.51` | `54.75` | `54.0` | No | Slow (`3×` DRAM) |
| **Path 1c:** Overlapped `stnp || uDMA` floor (`@71.7 GB/s`) | `3×` | `69.9` | `10.06` | `52.41` | `51.7` | No | Hard `3×` DRAM wall |
| **Path 2a:** Dynamic `2 MiB` `fastrpc_mmap/munmap` + `uDMA` | `1×` | `331.9` | `47.79` | `248.92` | `325.9` *(unscaled SMMU)* | No | **NO-GO** (~UFS `341 µs`!) |
| **Path 2b:** `16 MiB` slab (`10/10` hits!) + `uDMA` | `1×` | `63.7` | `9.18` | `47.80` | `48.3` | Slab pack | NO-GO unless dense hit |
| **Path 2c:** `512 MiB` slab (`306/306` hits!) + `uDMA` | `1×` | `42.4` | `6.11` | `31.81` | `31.3` | Slab pack | Prefill-only (`5.9 ms`/swap) |
| **★ Path 3a: CPU `6T` NEON `sdot` (burst / ABBA)** | **`1×`** | **`24.8` / `29.4`** | **`3.57` / `4.23`** | **`18.60` / `22.05`** | **`18.4` / `21.8`** | **None!** | **★ WINNER (`K=1` & `K=8`)!** |
| **★ Path 3b: CPU `6T` per-layer sync (`N=4` / `N=19`)** | **`1×`** | **`41.2` / `27.1`** | **`5.93`** | **`20.33`** | **`30.5` / `20.1`** | **None!** | **★ WINNER (`0` RTT!)** |
| **Path 4a:** GPU `DP4A-COL` (pipe / ABBA) | `1×` | `28.3` / `30.0` | `4.08` / `4.33` | `21.23` / `22.53` | `20.9` / `22.2` | **Transpose** | Optional Stage-3 async |
| **Path 4b:** GPU `DP4A-COL` per-layer sync (`N=4` / `N=19`) | `1×` | `104.0` / `43.6` | `14.98` | `32.70` | — *(RTT-bound)* | **Transpose** | `101 µs` RTT hurts `K=1` |
| **Path 4c:** GPU `DP4A-ROW` (shared layout, `N=152`) | `1×` | `58.3` | `8.40` | `43.72` | `43.2` | None | `2×` slower than CPU `6T` |
| **Path 3+4:** Dual `GPU DP4A-COL + CPU 6T` (ABBA) | `1×` | **`26.7`** | **`3.85`** | **`20.06`** | **`19.8`** | Transpose | +10% thermal sustained |

- **Full-Token `K=1` MoE Wall Time (`176` Tier-1 + `144` Tier-2 = `534.8 MB` `W4_G64`):**
  - **Pure NPU + Path 1 (`3×` DRAM copy):** **`14.16 ms`** (`1.18 MiB`: `10.48 ms`)
  - **★ Hybrid NPU `uDMA` (Tier-1) + Oryon CPU `6T sdot` (Tier-2, Path 3):** **`7.73–8.22 ms`** (`5.06 ms` overlapped `@ 58.13+12.05 GB/s` + `2.67–3.16 ms` CPU tail; `1.18 MiB`: **`5.72–6.09 ms`**) → **`1.72×–1.83×` faster full MoE (`2.4×–2.9×` faster on Tier-2 alone, saving `~6.0–6.4 ms/tok` at `K=1` and `~32–36 ms/step` at `K=8`!!)**
  - **3-Way Trio (`NPU uDMA + GPU DP4A-COL + CPU 6T`):** **`7.96 ms`** (`6.50 ms` overlapped `@ 45.26+23.00 GB/s` + `1.46 ms` dual tail) — saves `0.26 ms` vs Path 3 in steady-state thermal runs at the cost of transposed GPU Tier-2 weights + OpenCL runtime complexity.
- **Architectural Recommendation:** **Ship Path 3 (`Oryon CPU 6T [2P+4p]` NEON `vdotq_s32` in-place via `dsp/`'s existing `host_offload_bitmap` hook, `#55`) as default Tier-2 engine** — zero weight transpose, zero OpenCL RTT, beats GPU at every per-layer batch (`N=1, 4, 8, 19`) and every token-reuse depth (`M=1, 2, 4, 8`), and keeps `CENG_bus MAX` locked! Reserve **Path 4 (`Adreno 840v2 DP4A-COL`, never `convert_half4`!)** as an optional Stage-3 `K=8`/thermal offload if ever needed.

---

## 6. 40-Bit Hexagon v81 User-DMA (`desc_type=10`) & FastRPC QoS Gate (`#118`/`#122`/`#127`/`#129`) — **3.50 GiB VA WALL BROKEN!**

> **Supersedes Finding #4's `3.50 GiB` ceiling:** By combining `fastrpc_mmap(..., FASTRPC_MAP_FD_DELAYED_EXTENDED)` (or `FASTRPC_MAP_FD_EXTENDED`) with Hexagon v81's separate **`sid=13`** 40-bit extended VA space (`HAP_mem_request`) and **32-byte 2D `desc_type=10` User-DMA descriptors** (`src_upper:8`, `nrows=1`), a **single** Unsigned PD simultaneously maps and uDMA-reads **`7.5 GiB+`** (tested up to RAM guard `MemAvail=1.66 GiB`; `pa` begins at `0x7fe0000000` = `512 GiB` SMMU IOVA window!).

- **Sources & Build:** `probe/dma40_qos_probe.idl`, `probe/dma40_qos_skel.c`, `probe/dma40_qos_host.c`, `probe/build_dma40_probe.sh` (`-Wall -Wextra -Werror`, `0` warnings; `libdma40_qos_probe_skel.so` `24,216 B` `0 DT_NEEDED` SHA-256 `28ea12f2...`, `dma40_qos_probe` `37,432 B` SHA-256 `91f3ee33...`).
- **Live Silicon Run (`#129`, executed by `@verifier`, log `tests/results/dma40_qos_probe_live.log`, `RC=0`):**
  - Pre-flight: `MemAvailable = 9.20 GiB`, `SwapFree = 6.68 GiB`, battery **`30.0 → 30.0 °C` (`+0.0 °C`)**, `clk = 2,112 MHz`, `hmx = 1,785 MHz`, `vtcm = 8,192 KiB` (`timeout = 0`).
  - **Runtime symbol reality on stock Android 16 `/vendor/lib64/libcdsprpc.so`:**
    - Host: `fastrpc_mmap = OK`, `fastrpc_munmap = OK`, **`fastrpc_mem_request = NULL`** *(exported in SDK 6.7 stub `.so`, absent on device — always use `fastrpc_mmap`!)*
    - DSP weak symbols: **`HAP_mem_request = FOUND`**, `HAP_mmap_get = FOUND`, `HAP_mmap2 = FOUND`.

### 6.1 40-Bit Extended VA Mapping & `desc_type=10` User-DMA Results

- **32-bit VA descriptor control (`64 MiB`, `MAP_FD`, `va = 0x00f7e00000`, `1 MiB` sentinel + `512 MiB` chained BW, `EXACT`):**
  - Single 1 MiB transfer: `Type-0 (1D)` `16 µs` PASS | `Type-9 (2D 32b)` `15 µs` PASS | `Type-10 (2D 40b, dmwait)` `16 µs` PASS | `Type-10 (2D 40b, dmpoll)` `16 µs` PASS.
  - Sustained `64 MiB × 8 = 512 MiB` (`srcbypass=1`): `Type-0` **`70.63 GB/s`** | `Type-9` **`71.42 GB/s`** | `Type-10 dmstart` **`71.39 GB/s`** | `Type-10 dmlink` **`71.28 GB/s`**. *(Zero overhead from 2D `desc_type=10` over 1D `desc_type=0`!)*
- **16 MiB Host × DSP Extended Map Matrix (`uDMA40` start+end `4 KiB` sentinel check):**
  - **`fastrpc_mmap(DELAYED_EXT=18)`** + `HAP_MEM_MAP(EXT)` (`NS|R`, `WB|R`, `NS|RW`, or `RESERVE+MAP`): **ALL PASS**, `va = 0x0100000000 (hi=0x01)`, `pa = 0x7fff000000`, **`sid = 13`**, `uDMA40 = MATCH!`.
  - **`fastrpc_mmap(EXTENDED=17)`** + `HAP_GET_FD_INFO` *(or `HAP_MEM_MAP`)*: **PASS**, `va = 0x0100000000 (hi=0x01)`, `pa = 0x7fff000000`, **`sid = 13`**, `uDMA40 = MATCH!`. *(Simplest path: `EXTENDED=17` + `HAP_GET_FD_INFO` requires zero DSP unmap refcount tracking!)*
  - `fastrpc_mmap(DELAYED=3)` + `HAP_MEM_MAP(EXT)`: falls back to 32-bit `va = 0x00fb000000`, `sid = 7`.
  - `fastrpc_mmap(NOMAP=16)`: **FAIL `0x200`**. `fastrpc_mem_request`: **NULL on device** (`-99`).
- **Simultaneous Multi-GB Ceiling (`15 × 512 MiB = 7.5 GiB`, `MemAvail 9.20 → 1.66 GiB`, `SwapFree = 6.68 GiB` untouched):**
  - **`15/15` slabs = `7.5 GiB` mapped & `3/3` start/mid/end sentinels `MATCH`** in ALL 3 modes (`NS|R`, `WB|R`, `NS|RW`): `va = 0x0100000000 .. 0x02c0000000` (`hi = 0x01..0x02`), `pa = 0x7fe0000000 .. 0x7e20000000`, zero aliasing (`slab[0]` re-verified while `slab[14]` active!).
  - **Mixed simultaneous peak:** **`2.0 GiB` (32-bit `MAP_FD`, scalar-accessible) + `5.5 GiB` (40-bit `DELAYED_EXT=18`, uDMA-accessible) = `7.5 GiB`!**
  - **Sustained `128 MiB × 8 = 1.0 GiB` 40-bit `desc_type=10` BW on `slab[14]` (`va = 0x02c0000000`, `NS|R` uncached):**
    - `srcbypass=1 dmlink-chain`: **`62.46 GB/s`** (`17,191 µs`, `EXACT`)
    - `cached dmstart-chain`: **`62.04 GB/s`** (`17,307 µs`, `EXACT`)
    - `srcbypass=1 dmstart-chain`: **`60.68 GB/s`** (`17,694 µs`, `EXACT`)
    - *(Note: `WB|R` + `srcbypass=1` BW was not timed separately because the probe timed `best_idx=0` (`NS|R`); in `NS|R` the mapping itself is uncached so `srcbypass=1` vs `cached` matched `~62 GB/s`. Worth A/B-testing `WB|R + srcbypass=1` during Stage-4 to see if `sid=13` recovers the remaining `~9 GB/s` up to `71.4 GB/s`! Note `Post-free MemAvailable` showed `1.68→2.06 GiB` immediately after `rpcmem_free` due to normal Android `dmabuf` system-heap deferred page reclamation.)*
  - **DSP-only `512 MiB` `HAP_MEM_MAP + HAP_MEM_UNMAP` (host fd kept mapped, 2 RPCs):** **`p50 = 225.7 µs`** (`223.5–228.5 µs`) — **26× faster** than host `fastrpc_mmap/munmap` (`5,940.8 µs`)!
- **Bonus `2× Concurrent Unsigned PD` (`FASTRPC_RESERVE_NEW_SESSION` + `&_session=1`):** **SUPPORTED** (`rc=0x0`, `effective_domain_id=100001`, `ping_noop echo=0xa55a1234`), though unnecessary now that a single PD addresses `> 7.5 GiB` via 40-bit uDMA!

### 6.2 FastRPC Low-Latency QoS RTT (`DSPRPC_CONTROL_LATENCY`, `remote_handle64_control`)

*(SDK `6.7.0.0` `remote.h` note: **`FASTRPC_POLL_MODE` does NOT exist**; polling mode is `RPC_POLL_QOS` (`enum = 3`) inside `DSPRPC_CONTROL_LATENCY`.)*

| QoS Mode (`latency` µs) | `rc` | `noop` back-to-back `p50` (`min..p99`) | `noop` after `1 ms` idle `p50` | `spin(50µs)` overhead `p50` | Delta vs default |
|---|---:|---:|---:|---:|---|
| `RPC_DISABLE_QOS (0)` | `0x0` | `93.7 µs` (`83.9..105.9`) | `97.6 µs` | `100.0 µs` | baseline |
| `RPC_PM_QOS (100)` | `0x0` | `85.3 µs` (`78.4..125.1`) | `115.6 µs` | `115.1 µs` | −9% b2b / +18% idle |
| `RPC_ADAPTIVE_QOS (100)` | `0x0` | `95.5 µs` (`84.3..217.4`) | `123.6 µs` | `122.8 µs` | +2% b2b / +27% idle |
| `RPC_POLL_QOS (200)` | `0x0` | `87.4 µs` (`56.1..131.7`) | `60.4 µs` | `56.0 µs` | −44% spin |
| **`RPC_POLL_QOS (1000)`** | **`0x0`** | **`56.0 µs` (`53.9..59.2`)** | **`59.1 µs`** | **`55.2 µs`** | **−40% b2b / −45% spin (tight jitter!)** |
| `RPC_POLL_QOS (5000)` | `0x0` | **`55.2 µs` (`52.6..59.5`)** | `59.9 µs` | `55.8 µs` | −41% b2b |
| `RPC_POLL_QOS (10000)` | **`0xe`** | rejected (`AEE_EBADPARM`) | — | — | **Cap `latency <= 5000 µs`!** |

- **Takeaway for Stage-4:** Replacing host CPU Tier-2 offload with **single-PD 40-bit `desc_type=10` uDMA** gives **`62.46+ GB/s`** across **all `7.5+ GiB` resident RAM** (0% CPU, 0% HVX, 0% bounce-copy, **`27.41 TFLOPS` HMX on ALL resident experts during prefill & `K=8` DFlash2 verify**, and **eliminates T1 INT8 vs T2 FP32 rollback precision drift**!), while `RPC_POLL_QOS(1000)` cuts synchronous FastRPC RTT & jitter by **`40–45%`** (`p99: 105.9 → 59.2 µs`).


