# Android 16 OS, Linux 6.12 GKI & Qualcomm SM8850 Kernel/Userspace Optimization Survey for Harmony

> **Date:** 2026-12-08  
> **Target Device:** Nubia RedMagic 11 Pro (`NX809J`, codename `qwjujube`) — Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850`, platform codename `Kaanapali` / `canoe`)  
> **OS / Kernel:** Android 16 (Baklava, API / SDK 36), REDMAGIC OS 11.0, Linux **6.12.38** GKI (`android16-6.12`)  
> **Hardware:** Hexagon v81 CDSP (`2,112 MHz` DCVS MAX, HVX 128B + HMX v81 `27.41 TFLOPS` FP16) · Oryon Gen 3 8-core CPU (2 Prime up to `4.6 GHz` + 6 Perf up to `3.63 GHz`, `24 MB` total L2) · Adreno 840v2 GPU (`18 MB` HPM cache) · **16 GB** LPDDR5X/5T (up to `10.7 Gbps`, `~84.8 GB/s` theoretical 64-bit peak; `75.36 GB/s` measured solo `uDMA srcbypass=1`) · **454 GB** usable UFS 4.1 Pro (`JESD220G`, F2FS) · **AquaCore** cooling (`24,000 RPM` centrifugal turbofan, Liquid Metal 3.0, >`13,000 mm²` 3D vapor chamber)  
> **Engine Workload:** **Harmony** (`q4-npu` + `libq4_dsp_skel.so` + `127.0.0.1:8080` server) serving `Qwen4-35B-A3B` (`40.96 GB` BF16 `engram_bf16.q4e`, `19.7 GB` `W4_max` / `11.8–12.0 GB` `Profile B` cold experts, Two-Tier RAM: `3.50 GiB` Tier-1 CDSP VA + `4.5–5.5 GiB` Tier-2 warm CPU `6T` NEON `Path 3`).  
> **Scope & Policy:** Strictly **documented, sanctioned OS tuning** (no exploit, security-control bypass, or unauthorized EDL unlock techniques). Every single optimization is stratified into 4 privilege tiers with explicit **Safety**, **Reversibility**, **Source Basis** (measured on `NX809J` vs. published vendor/paper benchmark vs. first-principles bound), and **Harmony Verdict**.

---

## Tier Legend, Safety Scale & Real-Silicon Baseline Anchors

### Privilege Tiers (Applied to Every Topic Below)
| Tag | Privilege / Environment | Typical Mechanism | Requires Bootloader Unlock? |
| :--- | :--- | :--- | :---: |
| **`[T1]`** | **Unrooted Stock / App / Termux** | Android Settings UI, RedMagic Game Space, NDK/POSIX syscalls (`madvise`, `posix_fadvise`, `preadv2`, `sched_setaffinity`), `libandroid.so` (ADPF/Thermal), `libcdsprpc.so` (`remote_session_control`), Termux | No |
| **`[T2]`** | **ADB Shell / Shizuku (no root)** | `adb shell` or on-device `Shizuku` + `rish` (UID `2000` `shell` context): `am`, `cmd`, `dumpsys`, `device_config`, `settings`, running `q4-npu` under `/data/local/tmp` | No |
| **`[T3]`** | **Rooted (Magisk / KernelSU)** | Runtime `sysfs` / `procfs` / `sysctl` / cgroup / `resetprop` / privileged `ioctl` (`CAP_SYS_ADMIN`) on an **officially unlocked/rooted** environment | Yes |
| **`[T4]`** | **Custom Kernel / AOSP ROM / Driver Patch** | `android16-6.12` GKI kernel config (`gki_defconfig`), driver patches (`fastrpc.c`, `system_heap.c`, `llcc-qcom.c`, `ufshpb.c`), custom SELinux `allowxperm` / `linkerconfig` | Yes |

> **Bootloader / Kernel Source Reality Check for `NX809J` (`qwjujube`):** Nubia disables standard `fastboot flashing unlock` on retail stock `SM8850` RedMagic 11 Pro units, and community maintainers tracking kernel GPL releases (`Coding-BR/android_kernel_nubia_sm8850_qwjujube`, `cmfnels/device_nubia_NX809J`) have documented missing vendor fragments (e.g., `canoe.fragment`) in official source drops. Exploit/EDL-based bypass tools circulating on forums are **explicitly excluded** from this guide (out of scope, high hard-brick / TEE / IMEI risk). Consequently, **`[T1]` and `[T2]` optimizations deliver all immediate production gains on stock `NX809J`**, while **`[T3]` and `[T4]`** document sanctioned Linux/AOSP/Qualcomm tunables for officially unlocked dev devices or future ROM/kernel builds.

### Real-Silicon Bottlenecks Anchoring This Survey
All citations cross-reference [NO_GO_GRAVEYARD.md](file:///d:/AI/qwen4-rm11-npu/docs/NO_GO_GRAVEYARD.md):

| Graveyard ID | Real-Silicon Finding on `NX809J` (Android 16 / 6.12.38) | Primary Section Attacking It |
| :--- | :--- | :--- |
| **`NG-HW-07`** | `7×512 MiB` = **`3.50 GiB`** exact simultaneous CDSP VA ceiling (`#8` fails `0x80000600`); `dspqueue` fails `ERR 0xe`. | [Section 2.1](#21-the-350-gib-32-bit-dsp-va-ceiling--multi-pd-analysis), [Section 2.2](#22-fastrpc_map_fd_nomap-64-bit-smmu-iova-dspqueue--async_fastrpc) |
| **`NG-ISA-10`** | `RPCMEM_FLAG_UNCACHED` only marks **ARM64** PTE uncached; `fastrpc_mmap(FASTRPC_MAP_FD)` + `HAP_mmap_get` maps **WB-cached in Hexagon's non-snooped L1D/L2**. Requires explicit `qurt_mem_cache_clean(..., QURT_MEM_DCACHE)`. | [Section 2.4](#24-smmu-io-coherency-dma_buf_ioctl_sync--ng-isa-10) |
| **`NG-ODIR-DMABUF`** | `O_DIRECT pread()` into `rpcmem_alloc2` DMA-BUF `system` heap (`heap_id=25`) returns **`errno=14 (EFAULT)`** (`VM_PFNMAP`/`VM_IO` rejects `get_user_pages`). Measured bounce copy: `16×1.17 MiB` = **`1.44 ms`** (`13.6 GB/s` 1T, `0.09 ms/exp`). | [Section 1.2](#12-dma-buf-heaps-vm_pfnmap-efault-ng-odir-dmabuf--zero-copy-paths) |
| **`NG-FASTRPC-10S-WDOG`** | Single blocking FastRPC call dies at **`10.0 s`** (`0x8000040d` `AEE_ECONNRESET`, busy `10.01 s`, idle sleep `10.04 s`, freezes `dsp_state=3`, 0 tombstones, 0 SSR). Re-entry at `4.0 s` costs `~25 µs` (`0.0006%`). | [Section 2.3](#23-fastrpc_userpd_timeout-10s-kill-qos-polling--thread-params) |
| **`NG-SYS-03`** | Unbounded `mmap` page-cache growth triggers `lmkd` kills (`MemAvailable ~8.5–9.75 GiB`, typical `~9.15 GB`). | [Section 1.1](#11-maximizing-memavailable-on-16-gb-android-16-85975-gib--1113-gib) |
| **`NG-HW-13`** | Dynamic `2 MiB` `fastrpc_mmap+munmap` takes **`271.1–308.9 µs/exp`** (~same as UFS 4.1 QD8 `341 µs/exp`). | [Section 2.1](#21-the-350-gib-32-bit-dsp-va-ceiling--multi-pd-analysis), [Section 3](#3-ufs-41-f2fs-io_uring-hpb-mcq--direct-io-latency) |
| **`NG-HW-14` / `15`** | `6T` CPU NEON pinned to cores `[2..7]` hits **`69.72–72.98 GB/s`** (`8T` spin drops to `31.8 GB/s`, `-56%`); dual `uDMA + CPU 6T` (`70.19 GB/s`) beats Adreno 840v2 trio (`68.26 GB/s` + `100.6 µs/lyr` OpenCL RTT). | [Section 4.1](#41-adpf-uclamp-sched_fifo-cpuset--cpuidle-for-6t-neon-path-3) |
| **`NG-ISA-08`** | Blindly prepending `/vendor/lib64` to `LD_LIBRARY_PATH` triggers Android 16 `err 114 (0x72)` dynamic linker clash; `HOSTBUF=1` regresses perf. | [Section 5.1](#51-cleanest-ux-for-q4-npu--libq4_dsp_skelso--1270018080) |

---

## 1. RAM Reclamation, `lmkd`, `zram`, `mmd`, `mglru`, `DMA-BUF` & Hugepages / 16 KB Pages

### 1.1 Maximizing `MemAvailable` on 16 GB Android 16 (`~8.5–9.75 GiB` -> `11–13+ GiB`)

On a 16 GB physical LPDDR5X Android 16 device (`~14.7–15.1 GiB` Linux `MemTotal` after modem/TZ/hypervisor/camera carveouts), baseline `MemAvailable` typically sits at **`~8.5–9.75 GiB`** (`~9.15 GB` observed on `NX809J`, `NG-SYS-03`). Where does the missing **`~5.3–6.2 GiB`** go?
- **Kernel + slab + vendor DMA-BUF / GPU pools / `system_server` + SurfaceFlinger + HALs:** `~2.2–2.8 GiB` (non-reclaimable baseline floor).
- **OEM background apps + GMS + cached UI processes + ZRAM compressed anonymous pages:** `~2.0–3.2 GiB` (partially reclaimable).
- **Clean file-backed page cache (`Cached` / `Inactive(file)`):** already counted inside `MemAvailable`, *except* dirty pages (`Dirty`/`Writeback`) and `shmem`/`tmpfs`/unreclaimable `mlock` regions.

**Realistic `MemAvailable` Ceiling (First-Principles Budget):**
- **`[T1]` Stock UI cleanup + disabling RedMagic Extended RAM:** **`~9.8–10.8 GiB`** (`+0.7–1.5 GiB`).
- **`[T2]` Pre-launch `am kill-all` + `send-trim-memory COMPLETE` + stopping idle OEM user apps:** **`~11.0–12.2 GiB`** (`+1.8–2.8 GiB` safely; note `+1.5 GiB` Tier-2 warm RAM holds **~1,280 extra `1.17 MiB` experts**, slashing cold UFS 4.1 misses!).
- **`[T3]` Rooted `lmkd` PSI / `mglru` / `zram` compaction + dropping slab/pagecache (`drop_caches=3`) + pausing non-essential services:** **`~12.2–13.1 GiB`** (`+2.8–3.5 GiB`; pushing beyond `13.2 GiB` risks starving `system_server`/modem/SurfaceFlinger).
- **`[T4]` Stripped headless AOSP ROM (no GMS/OEM bloat, minimized CMA carveouts):** **`~13.0–13.6 GiB`**.

#### Critical Subsystem 1: RedMagic "Extended RAM" (Virtual RAM / Flash Swap) vs. ZRAM & Android 16 `mmd`
- **Why OEM Extended RAM hurts Harmony:** Unlike pure in-RAM **ZRAM** (compressed block device inside LPDDR5X, ~3:1–4:1 ratio), RedMagic OS's **Extended RAM** (enabled out-of-the-box) backs swap/writeback onto **UFS 4.1 flash storage** (e.g., `userdata_exp.zram` or a swap file). During Harmony decode, concurrent swap I/O competes directly with cold-expert and `40.96 GB` Engram `O_DIRECT` reads on the UFS 4.1 controller, inflates tail latency (`p99`), steals CPU compression cycles on cores `[0..1]`, and causes **write amplification / NAND wear**.
- **Android 16 `mmd` (Memory Management Daemon):** New native **Rust** daemon at AOSP `platform/system/memory/mmd/` (replacing fragmented `system_server` scripts; uses `IMmd.aidl` and `LowPrioWorkItem::ZramMaintenance`). Orchestrates:
  1. **ZRAM Writeback** of long-idle anonymous pages from RAM to backing UFS block/loop device (bounded by `/sys/block/zram0/writeback_limit` and `writeback_limit_enable`).
  2. **ZRAM Recompression** of idle pages via secondary high-ratio streams (`recomp_algorithm`, e.g., `zstd`).
  - *Harmony impact:* If `mmd` schedules maintenance *before* inference, writing back idle background apps frees physical DRAM (`+0.3–1.0 GiB`). During active inference, writeback should **never** target Harmony's weight buffers (`O_DIRECT` + low `swappiness` + active access prevents eviction).

#### Critical Subsystem 2: `lmkd` PSI Thresholds & `oom_score_adj`
- **Source:** AOSP `platform/system/memory/lmkd/` (`lmkd.cpp`), reading Linux **PSI** (`/proc/pressure/memory`) instead of legacy `minfree`.
- **Key `ro.lmk.*` properties (AOSP documented defaults):**
  - `ro.lmk.psi_partial_stall_ms`: "some" stall trigger — default **`70` ms** (high-end) / `200` ms (low-RAM). Lower = kills cached background apps earlier.
  - `ro.lmk.psi_complete_stall_ms`: "full" stall critical trigger — default **`700` ms**.
  - `ro.lmk.kill_heaviest_task`: default `false`. **Trap for Harmony!** If set `true`, once `lmkd` escalates to Harmony's `oom_score_adj` band, Harmony (`8.5–11 GiB` RSS!) is the #1 kill target. Keep Harmony's `oom_score_adj` strictly *lower* than expendable apps (`0` foreground or `-900` rooted native server; cached apps sit at `900–1000`).
  - `ro.lmk.thrashing_limit`: workingset refault % of file page cache — default **`100`** (high-end) / `30` (low-RAM). Raising reduces false-positive kills from transient file reads (though Harmony's `O_DIRECT` already eliminates page-cache refaults!).
  - `ro.lmk.swap_free_low_percentage`: swap starvation threshold — default **`20`** (high-end) / `10` (low-RAM). Lowering to `5–10` prevents premature kills when ZRAM is intentionally tight.

#### Critical Subsystem 3: Multi-Gen LRU (`mglru`)
- **Source:** Linux `mm/vmscan.c` (`CONFIG_LRU_GEN`, enabled by default in `android16-6.12` GKI), exposed at `/sys/kernel/mm/lru_gen/`.
- **Published Google/Android fleet benchmarks:** Up to **`-40%` `kswapd` CPU time**, **`-18%` UI rendering latency**, and sharp reduction in `lmkd` low-memory kills vs. legacy active/inactive LRU.
- **Knobs:** `enabled` bitmask (`0x0007` = core MGLRU + page-table walk + clearing accessed bit in leaf PMDs/non-leaf aging); `min_ttl_ms` (minimum milliseconds a generation must survive before eviction — setting e.g. `1000–2000 ms` protects hot working sets from thrashing under transient spikes, though setting too high triggers OOM if genuinely out of RAM).

#### Critical Subsystem 4: `process_madvise` & `CachedAppOptimizer`
- Android's `CachedAppOptimizer` (`frameworks/base/services/core/java/com/android/server/am/CachedAppOptimizer.java`) uses Linux `process_madvise(pidfd, iovec, vlen, MADV_PAGEOUT, 0)` (and `MADV_COLD`) to push idle cached app anonymous pages into ZRAM *without* full process death.
- **Note on `q4-npu` itself:** Inside `q4-npu`, apply:
  - `madvise(ptr, len, MADV_DONTDUMP)` on the multi-GB Tier-2 weight arena (prevents multi-GB core/tombstone dumps stalling Android `tombstoned` on crash).
  - `madvise(ptr, len, MADV_DONTFORK)` on weight arenas (avoids huge page-table copy if `popen`/`system` is ever called).
  - `madvise(cold_scratch, len, MADV_DONTNEED)` immediately after startup repacking/staging buffers are freed (note: on anonymous memory, `MADV_DONTNEED` immediately zeroes and returns physical pages to the kernel; prevents the "peak 2× RAM during load" `lmkd` kill observed in ExecuTorch/QNN and `llama.cpp`).

#### 4-Tier Breakdown — RAM Reclamation & `lmkd`/`zram`/`mglru`
| Tier | Technique / Command | Expected Impact | Safety / Reversibility |
| :--- | :--- | :--- | :--- |
| **`[T1]`** | Disable **Extended RAM** (`Settings -> About Phone -> Memory -> Extended RAM -> Off`, reboot) | Eliminates UFS flash swap contention & NAND wear; stops stall spikes | **SAFE** / Reboot toggle |
| **`[T1]`** | Close recent heavy apps; free staging buffers immediately with `madvise(..., MADV_DONTNEED)` + `MADV_DONTDUMP` + `MADV_DONTFORK`; use `O_DIRECT` + `posix_fadvise(POSIX_FADV_DONTNEED)` on startup sequential loads (`NG-SYS-03`) | Prevents 2× load spike & page-cache `lmkd` kills; `+0.5–1.5 GiB` | **SAFE** / Immediate (in-process) |
| **`[T2]`** | Pre-inference sweep: `adb shell am kill-all` + `adb shell am send-trim-memory <pkg> COMPLETE` for non-essential apps; verify `CachedAppOptimizer` compaction enabled (`device_config put activity_manager use_compaction true`) | **`+1.5–2.8 GiB` `MemAvailable`** (`~9.15 -> ~11.0–12.2 GiB`) | **SAFE** / Immediate (apps relaunch normally) |
| **`[T2]`** | Check baseline memory before launch: `cat /proc/meminfo` (`MemAvailable`, `SwapFree`, `AnonPages`, `Shmem`, `Slab`, `SReclaimable`), `cat /proc/pressure/memory` | Telemetry only (ABBA preflight gate) | **SAFE** / Read-only |
| **`[T3]`** | Lower `vm.swappiness` (`echo 10 > /proc/sys/vm/swappiness` when ZRAM not needed, or `100` pre-launch to push idle OS pages into ZRAM *then* drop to `1` during inference!) | Prevents swapping Harmony Tier-2 anon pages during decode while compacting OS idle heap pre-launch | **LOW RISK** / Immediate (`sysctl`) & reboot resets |
| **`[T3]`** | Protect `q4-npu` from `lmkd`: `echo -500 > /proc/$(pidof q4-npu)/oom_score_adj` (prefer `-500` over `-1000` so true kernel OOM doesn't hard-hang the phone) | Eliminates spurious `lmkd` kills of `q4-npu` up to real OOM wall | **MEDIUM RISK** / Per-process lifetime |
| **`[T3]`** | Pre-launch flush (once, **never** in a loop): `sync; echo 3 > /proc/sys/vm/drop_caches`; verify MGLRU `echo 0x0007 > /sys/kernel/mm/lru_gen/enabled`; optionally cap `zram0` writeback during decode (`echo 1 > /sys/block/zram0/writeback_limit_enable; echo 0 > /sys/block/zram0/writeback_limit`) | Reclaims clean slab/dentry/inode caches; stops UFS swap writes during inference | **LOW RISK** / Immediate & reboot resets |
| **`[T3]`** | Tune `lmkd` via Magisk `resetprop` + restart `lmkd` (`ro.lmk.psi_partial_stall_ms=50`, `ro.lmk.psi_complete_stall_ms=1000`, `ro.lmk.kill_heaviest_task=false`, `ro.lmk.swap_free_low_percentage=10`) | Aggressively reaps cached apps early; protects large `q4-npu` from `kill_heaviest_task` | **MEDIUM RISK** / Reboot resets (disable module) |
| **`[T4]`** | Disable unneeded reserved CMA/carveout pools in device tree; remove OEM bloatware & GMS from headless inference ROM; tune `CONFIG_ZRAM_MULTI_COMP` (`zstd` secondary stream) | `+0.5–1.5 GiB` extra `MemTotal` / `MemAvailable` (`~13+ GiB`) | **HIGH RISK** / Re-flash ROM / boot+dtbo |

---

### 1.2 `DMA-BUF` Heaps, `VM_PFNMAP` `EFAULT` (`NG-ODIR-DMABUF`) & Zero-Copy Paths

#### Why `O_DIRECT pread()` into `rpcmem_alloc2` Returns `EFAULT` (Exact Root Cause)
- **Qualcomm DMA-BUF Heaps (`/dev/dma_heap/`):**
  - `system` (`heap_id=25` in `rpcmem`, backed by `drivers/dma-buf/heaps/system_heap.c` / Qualcomm `qcom_system_heap.c`): allocates scattered non-contiguous pages via `alloc_pages()` / high-order page pools (`order 8 / 4 / 0`).
  - `qcom,system-uncached`: same underlying `alloc_pages()`, mapped write-combined/uncached (`pgprot_writecombine`) to ARM64 CPU PTEs. (Recall `NG-ISA-10`: does **NOT** make Hexagon CDSP PTE uncached!)
  - `qcom,cma` / `reserved`: contiguous memory allocator pool (for peripherals lacking scatter-gather IOMMU; limited size, **avoid** draining it for gigabyte model weights).
- **Exact kernel failure mechanism:** In `system_heap_mmap()` (`drivers/dma-buf/heaps/system_heap.c`), the driver populates user PTEs via **`remap_pfn_range()`**, which sets **`VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP`** on the VMA. Even though the backing pages *do* have `struct page` entries inside the kernel, `O_DIRECT` calls `iov_iter_get_pages2()` -> `pin_user_pages_fast()` / `get_user_pages()`, which explicitly rejects any `VM_IO | VM_PFNMAP` VMA (`check_vma_flags()`) and immediately fails with **`-EFAULT` (`errno = 14`)**.
- **Verify all candidate zero-copy alternatives:**

| Candidate Path | Does It Achieve True Zero-Copy Storage -> CDSP DMA-BUF on Android 16 / Kernel 6.12.38? | Exact Technical Verdict | Tier |
| :--- | :--- | :--- | :---: |
| **`posix_memalign` (4 KiB/16 KiB) for Tier-2 CPU NEON RAM** | **YES** (for Tier-2 warm RAM, where CPU `6T` NEON executes directly without CDSP mapping!) | Standard anonymous `struct page` VMA; `O_DIRECT pread()` succeeds with `errno=0`, halves DMA-BUF heap pressure (`7.0 -> 3.4 GiB`). **Already validated (`NG-ODIR-DMABUF`).** | **`[T1]`** |
| **Per-worker `posix_memalign` bounce buffer (`8×2 MiB = 16 MiB`) + NT `memcpy` for Tier-1 DMA-BUF slots** | **No** (1 extra DRAM copy), *but* costs only **`0.09 ms/exp` (1T `13.6 GB/s`)** — or `~0.02–0.03 ms/exp` multi-thread — vs **`0.341 ms/exp`** UFS 4.1 read! | Overlapped with QD8 UFS reads in worker threads, copy latency is largely hidden (`~2–6%` net impact on cold-miss path). Still call `DMA_BUF_IOCTL_SYNC` on host (if cached) + `qurt_mem_cache_clean` on DSP. | **`[T1]`** |
| **`AHardwareBuffer` (`AHardwareBuffer_allocate` + `AHardwareBuffer_getNativeHandle`)** | **NO.** Gralloc HAL allocates from the *exact same* `qcom_system_heap` DMA-BUF fd underneath (`VM_PFNMAP`!). | `AHardwareBuffer_lock()` still yields a `VM_PFNMAP` VMA -> `O_DIRECT` still returns `EFAULT`. Also `<vndk/hardware_buffer.h>` is restricted to VNDK/non-Play contexts (`libnativewindow`). | **`[T1]`** |
| **`splice()` / `copy_file_range()`** | **NO** for `O_DIRECT` -> DMA-BUF. | `splice()` routes via pipe backed by page-cache pages, and DMA-BUF fds have no `file_operations.splice_write` / VFS address space. Pollutes page cache (`NG-SYS-03`). | **`[T1]`** |
| **`memfd_create(MFD_ALLOW_SEALING)` + `F_SEAL_SHRINK` + `/dev/udmabuf` (`UDMABUF_CREATE`) dual-mapping** | **THEORETICALLY YES (unverified on `msm_fastrpc`):** `O_DIRECT pread()` targets the **`mmap(memfd)`** (`shmem` VMA with managed `struct page`, *NOT* `mmap(udmabuf)` which is `VM_PFNMAP`!), while the exported `udmabuf` fd is passed to `fastrpc_mmap(FASTRPC_MAP_FD)` + `DMA_BUF_IOCTL_SYNC`. | **Blocked on stock Android `[T1]`/`[T2]`:** SELinux tightly denies `/dev/udmabuf` to `untrusted_app` and `shell` domains (and `CONFIG_UDMABUF` may be disabled or restricted to `crosvm`/AVF in `gki_defconfig`). Even at `[T3]`/`[T4]`, requires testing whether Qualcomm's `adsprpc`/`msm_fastrpc` accepts non-`qcom_system_heap` imported DMA-BUF FDs and `pin_user_pages` semantics with `udmabuf` pinned shmem pages. | **`[T3]`/`[T4]`** |
| **`io_uring` `IORING_OP_READ_FIXED` with DMA-BUF registration (Pavel Begunkov RFC)** | **NO on Kernel 6.12.38.** | Initial RFC posted mid-2025 (targeting 6.15/6.16+), iterated to `v8` in late 2026, landed upstream only for **Linux 7.4** merge window — and **initially NVMe-only (`pci-dmabuf.c`)**, *not* UFS/F2FS! Cannot be used on stock Android 16 (6.12.38). | **`[T4]` (Linux 7.4+)** |
| **Custom `system_heap.c` kernel patch (`remap_pfn_range` -> `vm_insert_page` / `vmf_insert_page`)** | **YES** (for `system_heap`, since pages have real `struct page`!), enables `get_user_pages()` + accurate PSS accounting. | Upstream Linux/Android community discussions exist (also fixes PSS accounting), **but** breaks KMI/GKI certification and risks subtle refcount/lifetime bugs if a DMA-BUF is freed while `FOLL_PIN` holds a page (must enforce strict `page_ref` checks!). Not worth the risk purely to save `0.09 ms/exp` Tier-1 bounce copy! | **`[T4]`** |

> **Full-System Cost Verdict on `NG-ODIR-DMABUF` (Guardrail §1–2):** Because Harmony already routes Tier-2 warm RAM (`4.5–5.5 GiB`) via `posix_memalign` (zero-copy `O_DIRECT`), only rare Tier-1 CDSP cache-slot refills (`~1.17 MiB` each) touch the `16 MiB` bounce buffer (`0.09 ms` CPU `memcpy` using `13.6 GB/s` DRAM BW — 0% CDSP SM/HVX cycles!). Even with a custom kernel patch eliminating that copy, end-to-end gain on a `10–25 tok/s` decode stream is `< 1–2%`. **Verdict: Keep current bounce buffer for Tier-1; use `posix_memalign` for Tier-2 (`SKIP` kernel `vm_insert_page` hack).**

---

### 1.3 Android 16 16 KB Page Size, `mTHP` (Kernel 6.12) & `mlock` / `RLIMIT_MEMLOCK`

#### First-Principles TLB Reach Math for Harmony (`~8.5 GiB` Active Weight Pool)
| Mapping Granularity | Pages / Entries for `8.5 GiB` | Leaf Page-Table Size (@ `8 B`/entry) | Reach of a `1,024`-entry L2 TLB | Fragmentation Waste on Monolithic Tier-2 Arena |
| :--- | :---: | :---: | :---: | :---: |
| **`4 KiB` base page** | `2,228,224` | `17.0 MiB` | `4.0 MiB` (`0.046%`) | `< 4 KiB` |
| **`16 KiB` base page** (Android 16) | `557,056` (**`-75%`**) | `4.25 MiB` (**`-75%`**) | `16.0 MiB` (`4×`) | `< 16 KiB` |
| **`64 KiB` `mTHP`** (ARM64 `contpte`) | `139,264` (**`-93.75%`**) | `4.25 MiB` (4×16K) / `17 MiB` (16×4K) | **`64.0 MiB` (`16×`)** | `< 64 KiB` |
| **`2 MiB` THP** (`MADV_HUGEPAGE`) | `4,352` (**`-99.8%`**) | **`34 KiB`** (PMD level!) | **`2.0 GiB` (`512×`)** | **`< 2 MiB` (`0.02%`)** |

- **Android 16 `16 KB` page size benchmarks (Google published):** `-3.16%` average app launch time (up to `-30%` under memory pressure), `-4.56%` launch power draw, `-4.5% to -6.6%` camera open, `-8%` boot time. **Binary alignment requirement:** Link all ARM64 binaries and `.so` libraries with `-Wl,-z,max-page-size=16384` (NDK r28+ default) and align `.q4rm` / `.q4e` `O_DIRECT` buffer addresses and offsets to **`16 KiB`** (`max(4096, sysconf(_SC_PAGESIZE))`) so Harmony works identically on both 4 KB and 16 KB Android 16 kernels! (Check live page size with `getconf PAGESIZE`.)
- **Linux 6.12 `mTHP` (Multi-Size Transparent Huge Pages) + ARM64 `contpte`:** Unlike legacy all-or-nothing `2 MiB` THP (which causes fragmentation bloat across small mobile heaps), Linux 6.12 exposes per-order sysfs knobs at `/sys/kernel/mm/transparent_hugepage/hugepages-<SIZE>/enabled` (`16kB`, `32kB`, `64kB`, `128kB`, `256kB`, `512kB`, `1024kB`, `2048kB`; states: `always`, `madvise`, `inherit`, `never`). On ARM64, **`64kB` mTHP** (16× 4 KB or 4× 16 KB) automatically engages the hardware **Contiguous PTE (`contpte`) bit**, letting the Oryon Gen 3 TLB cache a 64 KB region in **1 single TLB entry** with negligible memory bloat!
- **Why Harmony's Tier-2 Arena Loves `MADV_HUGEPAGE`:** Because Harmony allocates its `4.5–5.5 GiB` Tier-2 warm expert pool as a **single contiguous, long-lived, `2 MiB`-aligned anonymous buffer** (not tiny fragmented `malloc`s), issuing `madvise(arena, len, MADV_HUGEPAGE)` immediately after `mmap`/`posix_memalign(2<<20, len)` (and *before* faulting pages in!) unlocks both `64kB` `mTHP` (`contpte`) and `2 MiB` THP whenever the kernel enables `madvise` mode — dramatically cutting TLB walks during `6T` NEON `Path 3` random expert matvecs (`70+ GB/s`). Note: if `CONFIG_TRANSPARENT_HUGEPAGE` is disabled or set to `never`, `madvise(MADV_HUGEPAGE)` is a harmless `EINVAL`/no-op.
- **`mlock()` & `RLIMIT_MEMLOCK`:** Unprivileged Android apps and Termux carry strict `RLIMIT_MEMLOCK` caps (often `64 KiB`–`8 MiB`, check `ulimit -l`). Calling `mlock()` on gigabytes of weights returns `ENOMEM`/`EAGAIN` on stock `[T1]`, and even when rooted (`[T3]`), locking `>8 GiB` **prevents kernel page compaction/migration and risks hard OOM freeze**. Use **`mlock()` only on tiny latency-critical structures** (IPC ring buffers, `kv_v_center` 20 KiB, scratch activations — a few MiB total) — *not* multi-GB weight arenas (which stay hot via active access + low `swappiness`).

#### 4-Tier Breakdown — Page Size, `mTHP` & `mlock`
| Tier | Technique / Command | Expected Impact | Safety / Reversibility |
| :--- | :--- | :--- | :--- |
| **`[T1]`** | Align Tier-2 arena to **`2 MiB`** (`posix_memalign(1<<21, sz)`), call `madvise(p, sz, MADV_HUGEPAGE)` before touching; link all `.so`/bins with `-Wl,-z,max-page-size=16384`; align `O_DIRECT` I/O to `sysconf(_SC_PAGESIZE)` (up to `16 KiB`) | `4×–512×` TLB reach if `mTHP`/`THP` is `madvise`/`always`; future-proof 16 KB ELF safety; est. `+1–5%` NEON random-expert decode throughput (verify with ABBA) | **SAFE** / Immediate (no-op if kernel lacks THP) |
| **`[T1]`** | Call `mlock()` **only** on `<1 MiB` hot control/ring/bias tables (respect `getrlimit(RLIMIT_MEMLOCK)`); **do not** `mlock` multi-GB weight pools | Eliminates rare swap-out on IPC control lines; avoids OOM trap | **SAFE** / Immediate (`munlock`) |
| **`[T2]`** | Check active kernel page size (`getconf PAGESIZE`) and read THP state (`cat /sys/kernel/mm/transparent_hugepage/enabled` if readable) | Diagnostic only; note Developer Options *"Boot with 16 KB page size"* exists on select Android 15/16 devices (requires unlocked bootloader + wipe on OEMs that expose it) | **SAFE** (read-only); **HIGH RISK** (toggle wipes data) |
| **`[T3]`** | Enable `madvise` mTHP + 2 MiB THP: `echo madvise > /sys/kernel/mm/transparent_hugepage/enabled`; `echo madvise > /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled`; `echo madvise > /sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled`; `echo defer+madvise > /sys/kernel/mm/transparent_hugepage/defrag` | Activates `64kB` ARM64 `contpte` + `2 MiB` THP **exclusively** for Harmony's `MADV_HUGEPAGE` arena without bloating Android system apps! | **SAFE–LOW RISK** / Immediate & reboot resets |
| **`[T4]`** | Build `android16-6.12` GKI with `CONFIG_ARM64_16K_PAGES=y` and `CONFIG_TRANSPARENT_HUGEPAGE=y` (includes 6.12 LTS `khugepaged` dirty-bit preservation) | Native `-75%` PTE memory + `4×` base TLB reach system-wide (requires 16 KB-compatible vendor HALs & `f2fs` formatting) | **HIGH RISK** / Full kernel + data re-flash |

---

### 1.4 Phantom Process Killer & Cached Apps Freezer

Android 12–16 tracks forked child processes of apps (e.g., `q4-npu` spawned inside Termux) via `PhantomProcessList` inside `ActivityManagerService`. Default cap: **`32` phantom processes globally**; excess or CPU-heavy background children receive **`SIGKILL` (signal 9)** with zero crash trace inside Termux! Simultaneously, `CachedAppOptimizer` puts background app cgroups into **`cgroup v2` freezer** (`FREEZER`), completely pausing CPU execution of a local `127.0.0.1:8080` server if Android classifies Termux as cached.

| Tier | Technique / Command | Expected Impact | Safety / Reversibility |
| :--- | :--- | :--- | :--- |
| **`[T1]`** | Developer Options -> Enable **"Disable child process restrictions"** (if exposed in RedMagic OS 11 Dev Options); keep **"Suspend execution for cached apps"** default or *Disabled* only if server is frozen; keep Termux in an active **Foreground Service** (`termux-wake-lock` + notifications enabled) | Prevents `SIGKILL` (signal 9) & cgroup freeze of `q4-npu` | **SAFE** / UI toggle |
| **`[T2]`** | `adb shell device_config set_sync_disabled_for_tests persistent` <br> `adb shell device_config put activity_manager max_phantom_processes 2147483647` <br> `adb shell settings put global settings_enable_monitor_phantom_procs false` <br> *(To inspect freezer: `cat /proc/<pid>/cgroup`; toggle only if needed: `device_config put activity_manager_native_boot use_freezer false`)* | Permanently prevents Phantom Process Killer `SIGKILL` across spawns; note keeping `use_freezer=true` is actually **GOOD** because it freezes *other* background apps' CPU usage while Termux stays unfrozen via Foreground Service! | **SAFE** / Reversible (`delete` flag + `set_sync_disabled_for_tests none`) |
| **`[T3]`** | Verify `q4-npu` sits outside frozen cgroup (`/sys/fs/cgroup/uid_<uid>/pid_<pid>/cgroup.freeze == 0`) | Guarantees zero scheduler freezing for headless daemon | **SAFE** / Immediate |
| **`[T4]`** | Android 16 public API `IBinder.addFrozenStateChangeCallback` (for APK wrapper telemetry) | Clean lifecycle observability in native Android 16 host app | **SAFE** / App code |

---

## 2. Qualcomm FastRPC (`msm_fastrpc` / `drivers/misc/fastrpc.c`) & CDSP Internals

### 2.1 The `3.50 GiB` 32-Bit DSP VA Ceiling & Multi-PD Analysis

**Exact Root Cause (`NG-HW-07`):**
- Hexagon v81 is fundamentally a **32-bit virtual address architecture** (`uint32_t` pointers, `4.0 GiB` hardware VA space per Process Domain / PD).
- Inside a single **Unsigned User PD** (`fastrpc_shell_unsigned_3` on CDSP Domain `3`, `CDSP_DOMAIN_ID = 3`), **QuRT** reserves **`~0.50 GiB`** for the shell ELF, dynamic `.so` skeletons (`libq4_dsp_skel.so`), thread stacks, static/dynamic heaps (`+~2 MiB` extra init allocation for unsigned PD), VTCM aliases, and kernel/guard windows.
- That leaves **`3.50 GiB` (`7 × 512 MiB` mapped cleanly; `#8` fails with `0x80000600`)** of contiguous virtual address space for `fastrpc_mmap(FASTRPC_MAP_FD)` inside one PD — an architectural ceiling also hit by `ggml-org/llama.cpp` (`ggml-hexagon` / `ggml-htp`) and QNN HTP (`mmap_budget`).

**Can `2× Unsigned PD` (Multi-PD / `_session=1`) Double Our CDSP VA to `7.0 GiB`?**
- **How Multi-PD works:** FastRPC supports concurrent User PDs on the CDSP (`CDSP_DOMAIN_ID = 3`), either via:
  1. **Multi-session URI in one process:** appending `&_session=1` (e.g., `file:///libq4_dsp_skel.so?...&_dom=cdsp&_session=1` — domain capabilities queryable via `remote_session_control(DSPRPC_GET_DSP_INFO, ...)`), **OR**
  2. **Two host processes** (or `fork()` / helper daemon), each opening `/dev/fastrpc-cdsp` (`unsigned PD` via `remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE)`).
- **Hardware Reality Check (Why `2× Unsigned PD` is subtle on `SM8850`!):**
  - Each PD gets its **own independent 32-bit `3.50 GiB` virtual address space** (and separate ASID in QuRT + separate SMMU context bank or SID slot). So **yes**, theoretically `PD-0` can hold `3.50 GiB` (e.g. dense trunk + layers `0..19` hot experts) and `PD-1` can hold `3.50 GiB` (layers `20..39` hot experts) = **`7.0 GiB` resident CDSP-accessible DRAM** *without* dynamic `271–309 µs` `fastrpc_mmap/munmap` (`NG-HW-13`)!
  - **CRITICAL LIMITATIONS / COSTS TO TEST FIRST:**
    1. **HVX & HMX contention / exclusive lock:** `qurt_hmx_lock2` / `HAP_compute_res_hmx_lock3()` and `qurt_hvx_lock(128B)` are **hardware-exclusive across PDs**! Switching from `PD-0` to `PD-1` mid-token requires unlocking HMX/HVX in `PD-0` and acquiring them in `PD-1` (once per half-model = only **1–2 switches/token**, *not* per expert!).
    2. **Session-slot & shared-dma-pool limits:** Some OEM BSPs restrict the number of concurrent unsigned PDs or CDSP SMMU context banks (returning `AEE_ENOMEM` or session-create failure if `qcom,msm-adsprpc-mem` / `shared-dma-pool` lacks slots).
    3. **Host DMA-BUF RAM impact:** `7.0 GiB` of DMA-BUF (`heap_id=25`) leaves only **`~2.1–2.7 GiB`** on uncleaned stock (`9.15 GiB` `MemAvailable`), requiring **`[T2]` RAM sweep (`11–12 GiB`)** to stay safe from `lmkd`, AND still requires bounce-buffered `O_DIRECT` reloads (`NG-ODIR-DMABUF`).
    4. **Comparison vs. Harmony's existing `Path 3` (`CPU 6T NEON`):** Recall `Path 3` already reads Tier-2 warm RAM at **`69.72–72.98 GB/s`** (vs `75.36 GB/s` solo `uDMA` — only **`-3% to -7%` slower on bandwidth!**) during *decode* (`M=1`), with **zero** PD switch and **zero-copy `O_DIRECT`!** Where `2× Unsigned PD` *would* crush `Path 3` is **HMX `27.41 TFLOPS` FP16 prefill (`M >= 16`)** and **batched DFlash2 draft verification (`M=4..16`)**, where CPU NEON becomes compute-bound!
- **Can a custom kernel give a single PD `>4 GiB` VA?** **NO.** Hexagon v81's internal core MMU and ISA pointers are 32-bit hardware registers (`u32`). Even though the ARM **SMMU** supports **64-bit IOVA** (often encoding Subsystem IDs `SID` in upper bits via `sid_pos` in `drivers/misc/fastrpc.c`), QuRT user-PD load/store addresses cannot exceed `2^32` bytes (`4 GiB`). Only **uDMA/paging/multi-PD** can span `>3.50 GiB` physical DRAM (`36-bit` PA on Hexagon hardware!).

---

### 2.2 `FASTRPC_MAP_FD_NOMAP`, 64-bit SMMU IOVA, `dspqueue` & `ASYNC_FASTRPC`

- **`FASTRPC_MAP_FD_NOMAP = 16`** (`include/uapi/misc/fastrpc.h`, `FASTRPC_IOCTL_MEM_MAP`): Maps a DMA-BUF FD into the DSP/SMMU *without* creating a redundant CPU-side mapping or delayed tracking (useful when a buffer is only written via another mapping or DSP-to-DSP). **Does NOT expand the `3.50 GiB` DSP VA ceiling** — it still consumes DSP virtual address space unless `FASTRPC_ATTR_NOVA` / unmapped IOVA flags apply. (Note: historical CVE fixes hardened `fastrpc_mmap` `kref` refcounting around `NOMAP` in Linux 6.12.)
- **Kernel Source Paths:**
  - Upstream mainline Linux: `drivers/misc/fastrpc.c` + `include/uapi/misc/fastrpc.h` (`RPMSG` transport, `FASTRPC_IOCTL_CONTROL = _IOWR('R', 12, struct fastrpc_ioctl_control)`).
  - Qualcomm downstream Android BSP (`msm-kernel`): `drivers/char/adsprpc.c` + `drivers/char/adsprpc_shared.h` (`GLINK` transport, proprietary QoS/multi-session/unsigned-PD extensions).
- **`dspqueue` (`ERR 0xe` in `NG-HW-07`) vs. Harmony's Lock-Free RPCMEM Ring:**
  - Official `ggml-hexagon` uses `dspqueue` (`dspqueue.h` + `libdspqueue_rpc_skel.so`) for async command rings, **but** live `llama.cpp` issues on Snapdragon platforms document: (a) first `graph_compute` round-trip hangs when `RESP_PACKET` is missed, and (b) `GGML_HEXAGON_OPPOLL=1` logcat flooding (`vendor/qcom/proprietary/adsprpc/...`) on empty queues.
  - On `NX809J`, `dspqueue` already failed with **`ERR 0xe`**. Harmony's custom **128 B-aligned uncached RPCMEM ring + explicit `qurt_mem_cache_clean`** is *strictly superior* (`<2–5 µs` IPC wakeup latency, zero kernel syscall per command inside the `4.0 s` ring slice, zero logcat spam).
- **`ASYNC_FASTRPC`:** Non-blocking invocation (`fastrpc_async_descriptor_t` / early-response notification) saves calling-thread stalls when launching *separate* per-op RPC calls. Because Harmony already batches hundreds of ops inside a **single `4.0 s` persistent ring slice**, `ASYNC_FASTRPC` offers **zero benefit** for decode — its only minor value would be overlapping the `~25 µs` slice re-entry every `4.0 s` (`0.0006%` overhead -> not worth complexity).

---

### 2.3 `FASTRPC_USERPD_TIMEOUT` (10s Kill), QoS, Polling & Thread Params

**Exact Root Cause of `NG-FASTRPC-10S-WDOG`:**
- In Qualcomm's `msm_fastrpc` / `adsprpc.c`, `fastrpc_internal_invoke()` waits on a completion via `wait_for_completion_timeout(..., msecs_to_jiffies(...))` (or firmware-side user-PD invoke watchdog on `SM8850` CDSP). When a single synchronous invoke exceeds **`10.0 s`** wall time — whether busy-spinning (`10.01 s`) or idle-sleeping (`qurt_sleep`, `10.04 s`) — the wait aborts with `-ETIMEDOUT` / tears down the handle and surfaces **`AEE_ECONNRESET` (`0x8000040d` / `-2147482611`)**.
- **Sanctioned `[T1]` Mitigation (Already Adopted & Optimal):** Self-return `AEE_SUCCESS` from the DSP ring loop at **`4.0 s`** (`~25 µs` re-entry = **`0.0006%` overhead**), host-side `pthread_cond_wait` when idle, and chunk any single `FORWARD_TRUNK` (e.g., ultra-long prompt prefill) below `< 4–6 s`. Do **NOT** rely on patching the kernel timeout unless debugging `[T4]` — the 10 s watchdog also protects the phone from thermal runaway on stuck DSP code (`NG-SYS-04`).

**FastRPC Latency & QoS Tuning (`remote.h` — `[T1]` Available on Stock Unrooted!):**
Qualcomm's `libcdsprpc.so` exposes `remote_handle_control()` and `remote_session_control()` (used under the hood by QNN's `QnnHtpPerfInfrastructure.h`):

```c
// 1. DSPRPC_CONTROL_LATENCY — restricts host CPU C-states via kernel PM_QOS
//    Qualcomm guidance: 0 < latency < 200 us (QNN recommends 100 us)
struct remote_rpc_control_latency lat = {0};
lat.enable  = RPC_PM_QOS;   // (or RPC_ADAPTIVE_QOS; RPC_DISABLE_QOS to revert)
lat.latency = 100;          // microseconds (prevents deep C-state wakeup spikes!)
remote_handle_control(DSPRPC_CONTROL_LATENCY, &lat, sizeof(lat));

// 2. FASTRPC_POLL_MODE — busy-polls FastRPC completion ring instead of IRQ wakeup
//    (QNN sets rpcPollingTimeConfig ~ 500 us for low-latency streams)
//    Note: cuts bare FastRPC RTT from ~25-100 us down toward <10-15 us during slice re-entry / short RPCs,
//    AND pairs cleanly with RPC_PM_QOS so host core stays in C0/C1!
//    (Pass via remote_session_control with FASTRPC_POLL_MODE / driver-supported reqID in SDK 6.7 remote.h)

// 3. FASTRPC_THREAD_PARAMS — tune remote CDSP QuRT worker thread priority & stack
struct remote_rpc_thread_params tp = {0};
tp.domain     = CDSP_DOMAIN_ID; // 3 (or -1 for all domains)
tp.prio       = 1;              // 1..255 (lower = higher RT priority on QuRT; verify safe band vs sys threads, e.g. 64..128)
tp.stack_size = 128 * 1024;     // 128 KiB safe stack for skeleton dispatch
remote_session_control(FASTRPC_THREAD_PARAMS, &tp, sizeof(tp));
```
> *Note:* On some user-space contexts where `PM_QOS` kernel hooks are unavailable, `libcdsprpc` harmlessly logs *"PM QoS is not supported; ignoring request"* and returns cleanly. Always check the return code and test **ABBA**! **Important warning (`NG-HW-06`):** Keep `DCVS_v3(MAX) + CENG(MAX) + HMX_v2(EXP_MAX)` (`2,112 MHz`); **never** call `HAP_power_set_mips_bw` without MIPS (`-13.6%` drop to `1,824 MHz`).

---

### 2.4 SMMU I/O Coherency, `DMA_BUF_IOCTL_SYNC` & `NG-ISA-10`

- **Hardware asymmetry on `SM8850`:** Even where SMMU context banks mark `dma-coherent` (one-way I/O coherency, allowing the CDSP to snoop *ARM64* caches on read/write), **the ARM64 CPU does NOT snoop Hexagon's internal L1D/L2 data caches!**
- Therefore, when `q4-npu` maps a buffer via `rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, sz)` + `fastrpc_mmap(FASTRPC_MAP_FD)` + `HAP_mmap_get`:
  - **ARM64 PTE:** Uncached / write-combined (`RPCMEM_FLAG_UNCACHED`). CPU writes bypass ARM64 D-cache to DDR/interconnect (zero `DMA_BUF_IOCTL_SYNC` needed on ARM64 side, *slower* if CPU reads sequentially!).
  - **Hexagon CDSP PTE:** **Write-Back cached** in non-snooped L1D/L2 (`NG-ISA-10`). Spinning on `__atomic_load_n` inside CDSP sees stale lines forever until `qurt_mem_cache_clean(addr, sz, QURT_MEM_CACHE_INVALIDATE | FLUSH | FLUSH_INVALIDATE, QURT_MEM_DCACHE)` executes on 64B/128B-aligned ranges.
- **Optimization opportunity (`[T1]`):**
  - Keep **small IPC ring (`q4_ipc_ring_t`)** `RPCMEM_FLAG_UNCACHED` on ARM64 + targeted 128 B `qurt_mem_cache_clean` on DSP (avoids syscall overhead of `DMA_BUF_IOCTL_SYNC` on every 128 B doorbell!).
  - Keep **large Tier-1 weight / activation DMA-BUFs** **CACHED** (`RPCMEM_FLAG_CACHED`, *not* `UNCACHED`) whenever the ARM64 CPU ever writes/copies into them (e.g., Tier-1 bounce refill `memcpy`!) — write-back cached CPU stores are dramatically faster than uncached/WC reads, then issue **one single** `ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync)` (`DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE`) after filling the whole `1.17 MiB` expert slot (plus `qurt_mem_cache_clean(INVALIDATE)` on DSP; recall `uDMA srcbypass=1` bypasses L2 anyway, so verify whether descriptor + payload invalidate is required per `NG-HW-05`!).
  - Avoid **`FASTRPC_ATTR_NON_COHERENT`** unless strictly required — it forces the FastRPC driver to flush/invalidate the *entire* buffer on every RPC invocation boundary (wasting milliseconds on multi-MB buffers).

#### 4-Tier Breakdown — Qualcomm FastRPC & CDSP
| Tier | Technique / API | Expected Impact | Safety / Reversibility |
| :--- | :--- | :--- | :--- |
| **`[T1]`** | `remote_handle_control(DSPRPC_CONTROL_LATENCY)` (`RPC_PM_QOS`, `latency=100 us`) + `FASTRPC_POLL_MODE` (`rpcPollingTime ~ 500 us`) | Cuts FastRPC RTT (`~25–100 µs -> <10–15 µs`) & keeps host feeder out of deep C-states during layer handshakes (e.g., `Path 3` NEON <-> CDSP sync!) | **SAFE** / Session lifetime (`RPC_DISABLE_QOS`) |
| **`[T1]`** | **Probe `2× Unsigned PD`** (`_session=1` or 2nd helper process) **strictly for prefill / batched DFlash2** (`M >= 4`) to hold `7.0 GiB` CDSP VA (`2 × 3.50 GiB`) | Potential large **prefill TTFT** & speculative-verify boost if `M >= 4` experts move from CPU NEON to `27.41 TFLOPS` HMX (`M=1` decode stays ~tied with `Path 3` `70.2 GB/s`). Needs real-silicon ABBA gate! | **SAFE** / Process lifetime |
| **`[T1]`** | `4.0 s` ring-slice self-return (`NG-FASTRPC-10S-WDOG`) + `RPCMEM_FLAG_CACHED` for Tier-1 weight buffers (`DMA_BUF_IOCTL_SYNC` on refill) + `RPCMEM_FLAG_UNCACHED` for 128 B IPC ring | Eliminates `0x8000040d` watchdog kills; maximizes Tier-1 bounce `memcpy` throughput | **SAFE** / Immediate |
| **`[T1]`** | `remote_session_control(FASTRPC_THREAD_PARAMS)` with clean QuRT worker priority & `128 KiB` stack | Eliminates DSP thread starvation against background camera/sensor clients | **SAFE** / Session lifetime |
| **`[T2]`** | Set `ADSP_LIBRARY_PATH` cleanly under `/data/local/tmp` (no `/vendor/lib64` in `LD_LIBRARY_PATH`, `NG-ISA-08`); query `logcat -s adsprpc` for `PM_QOS` / mapping logs | Zero dynamic linker `err 114` crashes; instant diagnostic telemetry | **SAFE** / Env-var only |
| **`[T3]`** | Check `/sys/kernel/debug/adsprpc/` (if debugfs mounted) or `dmesg` for SMMU context bank faults, session slot counts, `shared-dma-pool` utilization | Diagnostic visibility for `2× Unsigned PD` slot availability | **SAFE** / Read-only |
| **`[T4]`** | Patch `wait_for_completion_timeout` in `drivers/char/adsprpc.c` / reserve extra `shared-dma-pool` in DTS for multi-PD | Extends invoke timeout `>10 s` (unnecessary given `4.0 s` slice = `0.0006%` overhead!) | **MEDIUM–HIGH RISK** / Re-flash boot/dtbo (`SKIP` timeout hack) |

---

## 3. UFS 4.1, F2FS, `io_uring`, `HPB`, `MCQ` & Direct-I/O Latency

Harmony has **two distinct UFS 4.1 workload profiles**:
1. **`engram_bf16.q4e` (`40.96 GB`):** Random, fine-grained (`4 KiB–16 KiB` aligned) `O_DIRECT` table lookups across a **40.96 GB** address span — completely **random-read latency & FTL L2P-cache bound**.
2. **`W4_max` (`19.7 GB`) / `Profile B` (`11.8–12.0 GB`) cold MoE experts:** Medium-chunk (`~0.8–1.2 MiB` per expert, measured `341 µs/exp` at QD8 -> `~3.4 GB/s`!) burst `O_DIRECT` reads — **queue-depth, extent-contiguity & UFS gear-clock bound**.

### 3.1 `io_uring`, `libaio`, `preadv2(RWF_HIPRI|RWF_NOWAIT)` & FUSE Avoidance

- **`io_uring` on Android 16 (Kernel 6.12.38):**
  - Core kernel **supports** `CONFIG_IO_URING` in `android16-6.12` (used by privileged system daemons like `logd`/`statsd`), **BUT** Android blocks `io_uring_setup` / `io_uring_enter` in **Zygote's seccomp-BPF filter** (generated from `bionic/libc/SYSCALLS.TXT` & `bionic/libc/SECCOMP_WHITELIST.TXT`) because kernel async worker threads bypass per-syscall seccomp hooks.
  - **Consequence by tier:**
    - **`[T1]` Regular Android App / Termux (forked from Zygote):** Calling `io_uring_setup()` triggers **`SIGSYS` (signal 31)** or `-EPERM`/`-ENOSYS`! **NEVER call `io_uring` blindly in `[T1]`** without checking context / catching `SIGSYS` or guarding behind runtime probe.
    - **`[T2]` `adb shell` / Shizuku `rish` (UID `2000` `shell`, NOT forked from Zygote):** Not bound by Zygote app seccomp-BPF, though **SELinux `io_uring` class permissions (`sqpoll`, `override_creds`)** or OEM `CONFIG_IO_URING` settings may still deny it — probe with a 5-line test (`io_uring_setup(8, &p)`), fallback automatically to `libaio` / thread-pool `preadv2`!
    - **`[T3]` Root (`su`):** Full `io_uring` access (`IORING_SETUP_IOPOLL` for UFS MCQ poll queues, `IORING_SETUP_SQPOLL`, `IORING_REGISTER_FILES`, `IORING_REGISTER_BUFFERS` on anonymous `posix_memalign` buffers!).
- **`libaio` (`io_setup` / `io_submit` / `io_getevents`) vs. `pthreads + preadv2`:**
  - `io_submit` **is** allowed on Linux/Android `O_DIRECT` fds in `[T2]` (verify seccomp in `[T1]` — if blocked, fall back to **`8–16` pthreads calling `preadv2()`**, which already saturates UFS 4.1 QD8–QD16 cleanly at `~3–4 GB/s`!).
  - **`preadv2(fd, iov, iovcnt, offset, flags)`:**
    - `RWF_HIPRI`: requests **block-layer busy-polling** (`REQ_POLLED`) instead of IRQ sleep — **only helps** if the UFS 4.1 controller has **MCQ `poll_queues > 0`** enabled (`HCTX_TYPE_POLL`); otherwise silently falls back to interrupt mode or returns `EOPNOTSUPP` (handle gracefully!).
    - `RWF_NOWAIT`: non-blocking submission (returns `-EAGAIN` if block allocator/metadata lock would block; useful for checking whether a prefetched page is resident or avoiding stalling a hot thread).
- **Precision Note on `F_NOCACHE`:** `fcntl(fd, F_NOCACHE, 1)` is **macOS/Darwin-only** (does not exist on Linux/Android). The Linux/Android equivalents are **`O_DIRECT`** (for cold experts & Engram) and **`posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED)`** (to evict page cache after buffered startup bulk loads, plus `POSIX_FADV_RANDOM` to suppress useless 128 KB kernel readahead on any buffered random fd).
- **Mandatory FUSE Avoidance (`[T1]` / `[T2]`):** **NEVER store `.q4rm` or `.q4e` on `/sdcard/` (`/storage/emulated/0/...`)!** Android's FUSE / MediaProvider emulated storage layer injects extra user/kernel context switches, copies, lock contention, and breaks `O_DIRECT` (`EINVAL`!). Store strictly on native **F2FS `/data`**:
  - `[T1]` Termux: `~/models/` (`/data/data/com.termux/files/home/models/`)
  - `[T2]` ADB/Shizuku: `/data/local/tmp/models/` (native F2FS block path, zero FUSE!).

### 3.2 F2FS File Pinning, Defragmentation, Inline Compression & Alignment

**Source:** Linux `fs/f2fs/file.c`, `fs/f2fs/f2fs.h`, `Documentation/filesystems/f2fs.rst`.

| F2FS Mechanism | Exact Kernel IOCTL / Flag | Privilege Check in Kernel 6.12 | Impact on `40.96 GB` Engram + `19.7 GB` `W4_max` |
| :--- | :--- | :--- | :--- |
| **Disable F2FS inline compression** | `FS_IOC_SETFLAGS` with **`FS_NOCOMP_FL`** (clears `FS_COMPR_FL`) **before writing** data (empty file!) | File owner (`[T1]`/`[T2]` works if allowed by SELinux `ioctl`!) | **CRITICAL if OEM enables F2FS compression on `/data`!** F2FS inline compression (`LZ4`/`ZSTD`) breaks raw `O_DIRECT` alignment/zero-copy and forces CPU decompression on every random `4 KiB` Engram read! High-entropy quantized weights (`W4`) & BF16 mantissas barely compress anyway. |
| **Extent layout inspection** | **`FS_IOC_FIEMAP`** (`<linux/fiemap.h>`) | File owner (`[T1]`/`[T2]`; check SELinux `allowxperm` in app domain) | Counts exact number of physical extents for `.q4rm` & `.q4e`. A single `19.7 GB` file copied via `fallocate` + sequential write on unfragmented F2FS achieves far fewer extents -> fewer SCSI commands per `1.17 MiB` expert read! |
| **File defragmentation** | **`F2FS_IOC_DEFRAGMENT`** (`fs/f2fs/file.c`) | Requires `FMODE_WRITE` + privileged check / SELinux `allowxperm` (`[T3]` typically) | Packs fragmented `.q4rm`/`.q4e` into contiguous `2 MiB` F2FS segments/sections. **Unrooted `[T1]`/`[T2]` workaround:** Pre-allocate with **`fallocate(fd, 0, 0, size)`** and copy sequentially once onto freshly TRIMmed free space (`sm fstrim` / idle). |
| **Block pinning (freeze GC moves)** | **`F2FS_IOC_SET_PIN_FILE`** (`f2fs_ioc_set_pin_file()`) | **Hardened to `CAP_SYS_ADMIN`!** (Historically `inode_owner_or_capable()`, tightened to `capable(CAP_SYS_ADMIN)` in `fs/f2fs/file.c` + SELinux `allowxperm` -> **`[T3]` only!**) | Forbids F2FS background GC from relocating `.q4rm`/`.q4e` physical blocks. Preserves contiguity **and** prevents UFS **HPB** L2P mappings from turning dirty! |
| **Alignment (`4 KiB` vs `16 KiB` vs `2 MiB`)** | Align file internal table offsets & `fallocate` chunks | `[T1]` packer-level design | Match **`16 KiB`** page/block alignment (covers both 4 KB and 16 KB F2FS block sizes) and **`2 MiB` F2FS segment boundary** for major tensor sections (`engram` slabs, layer expert packs) so a single `1.17 MiB` expert never straddles unnecessary erase blocks (`mkfs.f2fs` default segment = `2 MiB`). |
| **GC & Discard Tuning** | `/sys/fs/f2fs/<dev>/gc_urgent`, `gc_min_sleep_time`, `discard_unit=section` | **`[T3]` root sysfs** | Trigger `gc_urgent=1` *while idle/charging* before copying `41 GB` Engram so free `2 MiB` sections are clean; **revert `gc_urgent=0`** during inference so background GC never contends with UFS reads! |

### 3.3 UFS 4.1 (`JESD220G`), `HPB`, `WriteBooster`, `MCQ` & Block Queue Tuning

**Key JEDEC UFS 4.1 (`JESD220G`) Advances:**
1. **Host Performance Booster (`HPB` — `drivers/ufs/core/ufshpb.c`, `CONFIG_SCSI_UFS_HPB`):**
   - Caches the UFS device's **Logical-to-Physical (L2P)** Flash Translation Layer table inside host LPDDR5X DRAM, attaching 8-byte Physical Page Number (PPN) hints directly into UFS `HPB READ` commands so the NAND controller skips internal L2P flash lookups.
   - **Vendor/LWN reported gain:** **`+35% to +45%` random 4 KB read performance!**
   - **First-Principles L2P DRAM Math for Harmony's `40.96 GB` Engram (`engram_bf16.q4e`):**
     - `40.96 GB / 4 KiB` = **`10,000,000` L2P entries** (`40.96 GiB` = `10,737,418`).
     - At `8 bytes / entry`, full L2P coverage of `engram_bf16.q4e` requires **only `80.0 MB` of host DRAM** (`0.5%` of 16 GB RAM)!
     - By contrast, typical UFS internal controller SRAM holds only a few MB (`~1–4 GB` of logical map), meaning **without HPB**, uniform random `4 KiB` Engram reads across `40.96 GB` suffer **`~90%+` FTL L2P cache misses** (double flash read per lookup: 1 NAND read for L2P page + 1 NAND read for data page!).
     - Inspect on rooted/readable sysfs: `/sys/class/scsi_device/*/device/hpb_mode`, `hpb_stats/{hit_cnt,miss_cnt}`, `hpb_params/requeue_timeout_ms`, `unit_descriptor/hpb_number_pinned_regions`. *(Pinned HPB regions cannot be evicted by LRU in `ufshpb.c`.)*
2. **Host Initiated Defragmentation (`HID` — new in UFS 4.1 `JESD220G`):**
   - Exposes `analysis_trigger` and `defrag_trigger` to schedule internal NAND FTL defragmentation during idle/charging windows, eliminating unpredicted mid-inference GC tail-latency spikes.
3. **Pinned `WriteBooster` & Partial Flush (`JESD220G`):**
   - Dynamic pSLC cache resizing and pinned partial flush accelerate *writes* (pushing `41 GB` `.q4e` / `19.7 GB` `.q4rm` over USB-C 3.2, `NG-HW-12`, plus faster KV/checkpoint dumps). Note: **read-only** static weight/Engram streaming stays on main TLC NAND and does *not* wear out or consume pSLC unless actively written (disable `wb_on` *only* if pSLC flush runs concurrently with inference benchmarks!).
4. **Multi-Circular Queue (`MCQ` — `drivers/ufs/core/ufs-mcq.c`, Linux 6.12):**
   - Replaces legacy Single Command Queue (SCQ, 32-slot global lock) with **NVMe-style per-CPU Submission/Completion Queue pairs** (`HCTX_TYPE_DEFAULT`, `HCTX_TYPE_READ`, `HCTX_TYPE_POLL`).
   - Eliminates lock contention across `8–16` parallel `O_DIRECT` reader threads! With dedicated **`poll_queues > 0`**, `preadv2(..., RWF_HIPRI)` / `io_uring(IORING_SETUP_IOPOLL)` polls completion rings directly with **zero IRQ / context-switch latency** (drops `QD=1..4` `p99` random read latency significantly!).

#### 4-Tier Breakdown — UFS 4.1, F2FS & Direct I/O
| Tier | Technique / Command | Expected Impact | Safety / Reversibility |
| :--- | :--- | :--- | :--- |
| **`[T1]`** | Store `.q4rm`/`.q4e` on native **F2FS** (`~/models/` or `/data/local/tmp/models/`), **never** `/sdcard/`; create empty file -> set `FS_NOCOMP_FL` -> `fallocate()` -> sequential copy (`16 KiB` / `2 MiB` aligned) | Avoids FUSE copy/lock overhead & `EINVAL`; prevents F2FS compression penalty; minimizes physical extents | **SAFE** / File-level |
| **`[T1]`** | Multi-threaded `O_DIRECT` `preadv2()` pool (`QD=8..16` for cold experts; tune `QD` for Engram batch); probe `RWF_HIPRI` with automatic fallback; use `posix_fadvise(POSIX_FADV_DONTNEED)` after startup buffered loads | Saturates UFS 4.1 MCQ parallelism (`3.4+ GB/s` sequential/expert); zero page-cache bloat (`NG-SYS-03`) | **SAFE** / Immediate |
| **`[T2]`** | Probe `io_uring_setup` & `libaio` (`io_submit`) under UID `2000` (`adb shell` / `rish`); trigger idle storage maintenance before copying huge models (`adb shell sm fstrim`); inspect `FS_IOC_FIEMAP` extent count | Potentially lower syscall overhead for batched random Engram reads (if SELinux permits `io_uring`); clean contiguous F2FS allocation | **SAFE** / Immediate |
| **`[T3]`** | Pin & defrag model files (`F2FS_IOC_DEFRAGMENT` + `F2FS_IOC_SET_PIN_FILE`, requires `CAP_SYS_ADMIN`); run `gc_urgent=1` *once* while idle pre-copy then restore `0` | Locks `.q4rm`/`.q4e` physical LBAs forever -> maximizes contiguous reads & prevents HPB L2P invalidation | **LOW RISK** / Reversible (clear pin flag) |
| **`[T3]`** | Block queue tuning (`/sys/block/sda/queue/` — verify userdata LUN `sda`/`sde`!): <br> `echo none > scheduler` (compare ABBA vs `mq-deadline`/`kyber`) <br> `echo 0 > read_ahead_kb` (only if pure random/O_DIRECT; note `O_DIRECT` bypasses `read_ahead_kb`, setting `0–128` avoids buffered bloat!) <br> `echo 128 > nr_requests` (or match MCQ depth) <br> `echo 2 > rq_affinity` (complete IRQ on submitting core) <br> `echo 0 > iostats` (tiny CPU saving) | Cuts block-layer scheduling jitter for random `4 KiB` Engram + burst `1.17 MiB` expert reads | **LOW RISK** / Immediate & reboot resets |
| **`[T3]`** | Lock UFS **HS-Gear5** during active inference: `echo 0 > /sys/devices/platform/soc/*.ufshc/clkscale_enable` + lock `ufshc` `devfreq` `min_freq` = `max_freq`; verify `hpb_stats/{hit_cnt,miss_cnt}` & `hpb_mode` | Eliminates `~100–500 µs` Gear-1/3 -> **HS-Gear5** clock ramp latency between bursty token decodes! | **LOW RISK** (higher idle UFS power) / Immediate (`clkscale_enable=1`) |
| **`[T4]`** | Enable `CONFIG_SCSI_UFS_HPB=y` (if stripped), expand `max_active_regions` / pin Engram LBA range (`~80 MB` DRAM for `40.96 GB`!), set `ufshcd` MCQ `poll_queues >= 1` for `RWF_HIPRI`, enable `io_uring` `allow` rule for dedicated inference SELinux domain | Up to **`+35–45%` random 4 KB Engram throughput** via full HPB coverage + lower `p99` via MCQ polling | **HIGH RISK** / Custom kernel + sepolicy |

---

## 4. CPU / NoC / LPDDR5X / LLCC System Cache / Thermal / RedMagic 11 Pro Cooling

### 4.1 ADPF, `uclamp`, `SCHED_FIFO`, `cpuset` & `cpuidle` for `6T` NEON (`Path 3`)

**SM8850 Oryon Gen 3 Topology Anchor:**
- **8 total cores** (0 efficiency cores — all-big Oryon Gen 3!):
  - **6 Performance cores** (up to **`3.63 GHz`**) — typically `cpu[0..5]` (verify via `cpufreq/cpuinfo_max_freq`).
  - **2 Prime cores** (up to **`4.60 GHz`**, `4.74 GHz` on `-AC` bin) — typically `cpu[6..7]`.
  - **`24 MB` total L2 cache** across the two clusters.
- **Measured Harmony Sweet Spot (`NG-HW-14`):** Pinning **6 threads to cores `[2..7]`** (4 Perf + 2 Prime, leaving **`cpu[0..1]`** free for Android `system_server`, SurfaceFlinger, UFS IRQ handlers, and host IPC/HTTP feeder!) achieves **`69.72–72.98 GB/s`**, whereas `8T` spin collapses to **`31.8 GB/s` (`-56%`)** due to OS/IRQ preemption of spin-barrier workers!

**Mechanism Deep Dive:**
- **ADPF (`APerformanceHintManager` via `libandroid.so`, NDK API 33+, enhanced in Android 16):**
  - Sanctioned **`[T1]`** interface to drive kernel **`uclamp.min`** and DVFS frequency boost *without root*!
  - Flow: `APerformanceHint_getManager()` -> `APerformanceHint_createSession(mgr, tids, 6, target_duration_ns)` -> `APerformanceHint_setThreads()` -> `APerformanceHint_sendHint(session, ...)` (e.g., load-spike hint at start of prompt prefill/decode burst) + `APerformanceHint_reportActualWorkDuration(session, actual_ns)` after each token.
  - Under the hood, `PowerHAL` translates missed target durations into higher **`uclamp.min`** via `sched_setattr()` on those exact 6 TIDs — keeping Oryon Perf+Prime cores boosted across sparse inter-layer pauses without needing root! *(Caveat: Works reliably in an Android APK/Foreground Service context; verify binder permissions when invoked from standalone CLI under `/data/local/tmp`!)*
- **`sched_setattr` (`uclamp.min` / `uclamp.max`) & `SCHED_FIFO`:**
  - `SCHED_FLAG_UTIL_CLAMP_MIN` (`uclamp_min` `0..1024`): unprivileged apps can *lower* `uclamp.max`, while *raising* `uclamp.min` above the cgroup floor requires `CAP_SYS_NICE` (`[T3]`) or ADPF (`[T1]`).
  - **`SCHED_FIFO` warning:** Setting `SCHED_FIFO` on **spin-waiting** `6T` worker threads is **dangerous** (`HIGH RISK` of UI freeze / watchdog reboot if threads spin-loop instead of `futex`/adaptive yield!). If tested at `[T3]`, use **low RT prio (`1–10`)**, keep strictly on **`cpu[2..7]`** (leaving `cpu[0..1]` completely free for `SCHED_OTHER` & IRQs), and enforce a **short spin timeout (`<200 µs`) -> `futex_wait`** (`NG-SYS-04` principle!).
- **PM QoS & `cpuidle` C-States:**
  - Deep C-states shut off Oryon core clocks/power rails, adding `50–300+ µs` wakeup jitter when `Path 3` workers wake from `cond_wait` after a CDSP layer completes!
  - `[T1]` indirect path: `DSPRPC_CONTROL_LATENCY` (`RPC_PM_QOS`, `100 µs`, see §2.3) votes via FastRPC driver into kernel `pm_qos`!
  - `[T3]` direct path: hold open `/dev/cpu_dma_latency` with a 4-byte binary `int32_t` = `50` (or `0`) µs during active generation (closing the fd immediately restores power savings!), *or* set `/sys/devices/system/cpu/cpu{2..7}/power/pm_qos_resume_latency_us` to `50`.

---

### 4.2 `devfreq` DDR / LLCC / `bwmon` / `bus-dcvs` & Qualcomm LLCC `SCID` Partitioning

- **SM8850 Memory Hierarchy:**
  - LPDDR5X up to **`10.7 Gbps` (`5300 MHz`, quad-channel 16-bit = 64-bit -> `~84.8 GB/s` theoretical peak)**.
  - Harmony's solo `uDMA srcbypass=1` already hits **`75.36 GB/s` (`88.9%` of `84.8 GB/s`!)**, and `Path 3` (`CPU 6T NEON` under `CENG_bus MAX`) hits **`69.72–72.98 GB/s` (`82–86%` of peak!)**.
  - **Key insight:** We already get near-peak DDR frequency via **CDSP `CENG(MAX)` + `DCVS_v3(MAX)`** (`[T1]` inside the DSP skeleton!). What `[T3]` `bus-dcvs` / `bwmon` buys is **preventing DDR/LLCC frequency droop during CPU-only gaps** (when CDSP returns from a slice, during Engram embedding lookups, or during `lm_head` shortlists).
- **`bus-dcvs` & `bwmon` sysfs (`[T3]`):**
  - Qualcomm's `bus-dcvs` + `icc-bwmon` drivers expose `/sys/devices/system/cpu/bus_dcvs/{DDR,LLCC,L3}/<node>/{available_frequencies,cur_freq,min_freq,max_freq}` (`ddr-llcc` and `llcc-ddr` interconnect votes).
  - Raising `min_freq` on `DDR` and `LLCC` eliminates `bwmon` sampling-window ramp lag (typically `4–10 ms` to step up from idle OPP!).
- **Qualcomm LLCC (Last Level Cache / System Cache) `SCID` Partitioning:**
  - **Source:** Mainline Linux `drivers/soc/qcom/llcc-qcom.c`, compatible string **`qcom,kaanapali-llcc`** (`kaanapali_cfg`), using the **`llcc_v6_reg_offset`** register layout (programming `LLCC_TRP_ATTR0_CFGn` / `LLCC_TRP_ATTR1_CFGn`). (Note: SM8850 also features `18 MB` dedicated Adreno HPM cache.)
  - Each hardware master tags transactions with a **Sub-Cache ID (`SCID`)** configured by `struct llcc_slice_config`:
    - `max_cap` (KB capacity cap), `res_ways` (exclusively locked ways — other clients *cannot* evict!), `bonus_ways` (opportunistic shared ways), `priority`, `write_scid_en`, `ovcap_en` (over-capacity handling), `retain_on_pc`.
  - **Relevance to Harmony:** On `NX809J`, our `uDMA` reads weights with **`srcbypass=1`**, which *already avoids polluting L2/LLCC with streaming cold weights!* Meanwhile, hot activations, RMSNorm vectors, quantized group scales, and KV-cache tails benefit if **GPU/UI compositing (`SurfaceFlinger`) doesn't thrash the CPU/CDSP LLCC slices**. Because `LLCC_TRP_*` registers are programmed once at boot (and often write-protected by TrustZone/TZ or hypervisor EL2 on retail phones!), **`SCID` reallocation is strictly `[T4]`** (and impossible on locked TZ builds without vendor support). At `[T1]`, simply **keeping the screen dim / static / headless (60 Hz vs 144 Hz!)** minimizes GPU/Display LLCC & DDR bandwidth contention for free!

---

### 4.3 RedMagic 11 Pro `AquaCore` Active Fan, Diablo Mode, Charge Separation & Thermal HAL

The RedMagic 11 Pro is uniquely suited for sustained LLM inference because of **two hardware advantages almost no other Android phone has**:
1. **`AquaCore` 24,000 RPM Centrifugal Turbofan + >`13,000 mm²` 3D Vapor Chamber + Liquid Metal 3.0:**
   - Sustainably rejects `~8–15 W` continuous SoC heat instead of saturating passively in 60–90 seconds and dropping Oryon/CDSP clocks by `30–50%`!
2. **Charge Separation (Bypass Charging):**
   - Routes USB-C PD charger power **directly to the motherboard**, bypassing the `7,500–8,000 mAh` Li-ion cell completely.
   - Eliminates **both** battery-charging $I^2R$ heat (~`2–4 W` wasted inside the chassis right behind the SoC!) **and** Li-ion thermal degradation during overnight/multi-hour inference serving!

#### 4-Tier Breakdown — CPU, NoC, LLCC, Cooling & Thermal HAL
| Tier | Technique / Command | Expected Impact | Safety / Reversibility |
| :--- | :--- | :--- | :--- |
| **`[T1]`** | **Enable Charge Separation (Bypass Charging)** (`Settings -> Battery` or Game Space overlay) + **Turn Active Fan ON at Max** (Quick Settings tile / Game Space) | **Massive sustained-decode stability win!** Prevents `30–50%` thermal throttle after 2–5 min; stops battery heating & cycle wear | **SAFE** / UI toggle |
| **`[T1]`** | Add Termux / Harmony host APK to **RedMagic Game Space** -> select **Rise / Diablo Mode** (max fan + lifted thermal envelope + DVFS boost); drop display refresh to **60 Hz** (or screen off with `termux-wake-lock`) when serving `127.0.0.1:8080` | Eliminates GPU/display `144 Hz` DDR/LLCC contention (`+1–3%` BW) + higher sustained thermal ceiling (**caution:** monitor chassis/SoC temps in Diablo mode!) | **SAFE** (Rise) / **LOW RISK** (Diablo — higher heat/power) / UI toggle |
| **`[T1]`** | `sched_setaffinity()` pinning **`6T` NEON workers strictly to cores `[2..7]`** (`NG-HW-14`) + `nice(-10)` (where permitted) | **`+120%` vs `8T` spin** (`31.8 -> 69.72–72.98 GB/s`, already measured on `NX809J`!) | **SAFE** / Process lifetime |
| **`[T1]`** | Integrate **ADPF (`APerformanceHintManager`)** + **Thermal API (`AThermal_getThermalHeadroom(mgr, 10)` / `AThermal_getCurrentThermalStatus`)** via `libandroid.so` | Sustains `uclamp.min` on `6T` workers without root; enables graceful pacing (e.g., brief cooldown or disabling `POLL_MODE`) before hard Thermal HAL throttle (`headroom >= 1.0`) | **SAFE** / App code |
| **`[T2]`** | `adb shell dumpsys thermalservice` (preflight telemetry before every ABBA run!); `adb shell cmd game mode performance <pkg>`; *(for variance-free microbenchmarks ONLY, NOT max speed: `cmd power set-fixed-performance-mode-enabled true`)* | Reproducible ABBA thermal preflight; performance game-mode hint. **Note:** **Do NOT** abuse `cmd thermalservice override-status 0` to defeat hardware thermal protection! | **SAFE** / Reversible (`reset` / `false`) |
| **`[T2]`** | Query Nubia global settings (`settings list global \| grep -iE 'fan\|bypass\|charge'`) — `charge_bypass` key exists on some RedMagic OS builds (prefer official UI toggle if blocked by permission) | Optional scripted bypass/fan automation if allowed for UID `2000` | **SAFE** / Reversible |
| **`[T3]`** | **Root Active Fan sysfs:** `echo 1 > /sys/kernel/fan/fan_enable; echo 5 > /sys/kernel/fan/fan_speed_level` (levels `0..5`, `5` = `24,000 RPM` max; verify exact node on `NX809J`) | Automates fan ramp on `q4-npu` server start/stop without launching Game Space! | **SAFE** / Immediate (`echo 0`) |
| **`[T3]`** | **Cgroup isolation + `uclamp.min`:** Restrict `/dev/cpuset/background/cpus` & `system-background/cpus` to `0-1` during inference; set `/dev/cpuctl/top-app/cpu.uclamp.min` to `80–100` (or `sched_setattr` per-TID); hold `/dev/cpu_dma_latency` = `50` µs (or `cpu{2..7}/power/pm_qos_resume_latency_us`) | Eliminates background-app wakeup interrupts & deep C-state jitter on `cpu[2..7]` `Path 3` workers | **LOW RISK** / Immediate & reboot resets |
| **`[T3]`** | **DDR / LLCC `bus_dcvs` floor:** Pin `min_freq` in `/sys/devices/system/cpu/bus_dcvs/{DDR,LLCC}/<node>/min_freq` to high/max OPP during active inference (restore immediately when idle!) | Eliminates `4–10 ms` `bwmon` ramp lag on CPU-only phases & burst decode wakeups | **LOW RISK** (idle battery drain if left pinned) / Immediate |
| **`[T4]`** | Tune `kaanapali_cfg` `llcc_slice_config` (`res_ways`/`max_cap`) in `drivers/soc/qcom/llcc-qcom.c` (only if not TZ-locked); configure IRQ affinity isolation (`isolcpus=2-7 nohz_full=2-7`) | Dedicates LLCC ways to CPU/CDSP slices & eliminates kernel tick jitter on `cpu[2..7]` | **HIGH RISK** / Custom kernel; verify TZ lock first |

---

## 5. Android 16 Packaging, Termux (`targetSdk=37`), SELinux, AVF & Open-Source LLM Survey

### 5.1 Cleanest UX for `q4-npu` + `libq4_dsp_skel.so` + `127.0.0.1:8080`

Comparing the **3 sanctioned deployment models** on stock Android 16 (`NX809J`):

| Deployment Model | Tier | W^X / `execve` Behavior | `libcdsprpc.so` & `ADSP_LIBRARY_PATH` | `io_uring` / `libaio` | UX & Stability Verdict |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **A. Termux (F-Droid / GitHub build, NOT Play Store) + Foreground Service** | **`[T1]`** | Termux handles `execve` via `targetSdk=28` (legacy GitHub/F-Droid builds) or `termux-exec` (`LD_PRELOAD`) wrapper; note Android 16+ / `targetSdk=37` enforces strict W^X on writable data paths unless binaries reside in `nativeLibraryDir` (`lib/arm64/*.so`). | **Watch `linkerconfig`!** Never prepend `/vendor/lib64` to `LD_LIBRARY_PATH` (`NG-ISA-08`, `err 114 (0x72)`!). Set `ADSP_LIBRARY_PATH="<skel_dir>;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp"` and let `dlopen("libcdsprpc.so", RTLD_NOW\|RTLD_LOCAL)` resolve cleanly (fails only if `/vendor/etc/public.libraries.txt` excludes it!). | `io_uring` blocked (`SIGSYS` via Zygote seccomp!). Use `pthreads + preadv2(O_DIRECT)`. | **Best zero-PC daily UX** if `public.libraries.txt` exposes `libcdsprpc.so` & Termux holds `termux-wake-lock` + Unrestricted Battery. |
| **B. Shizuku (Wireless Debugging, no PC!) + `rish` launching `/data/local/tmp/q4-npu`** | **`[T2]`** | Full native `execve` from `/data/local/tmp` (UID `2000` `shell` context, **zero** app W^X restriction!). | Clean dynamic linking to `/vendor/lib64/libcdsprpc.so` without app `classloader-namespace` `linkerconfig` walls (still keep `LD_LIBRARY_PATH` clean!). | Outside Zygote seccomp (`io_uring` testable; `libaio` works!). | **#1 Recommended Power-User UX on stock Android 16!** Starts directly on-phone via Wireless Debugging, unlocks `am kill-all` + `max_phantom_processes` + clean FastRPC + `127.0.0.1:8080` accessible from *any* Android chat UI (ChatterUI, browser, etc.)! |
| **C. Dedicated Thin Android APK Wrapper (`libq4_npu.so` in `jniLibs/arm64-v8a/`)** | **`[T1]`** | 100% compliant with Android 16 / `targetSdk=36–37` W^X (executable resides in read-only `nativeLibraryDir`!). | Requires **`AndroidManifest.xml`**: <br> `<application android:extractNativeLibs="true">` <br> `<uses-native-library android:name="libcdsprpc.so" android:required="false" />` <br> plus **16 KB ELF alignment** (`-Wl,-z,max-page-size=16384`) on all `.so`s! (Still requires OEM `public.libraries.txt` to list `libcdsprpc.so`.) | `io_uring` blocked (Zygote seccomp). | **Best long-term polished product UX** — unlocks **native ADPF (`APerformanceHintManager`)**, **Thermal API**, Android **Foreground Service (`specialUse`/`dataSync`)**, and **Game Space** registration directly! |

**Mandatory Termux / Server Keep-Alive Commands (`[T1]` + `[T2]`):**
```bash
# [T2] Via ADB or Shizuku rish (all SAFE & reversible):
dumpsys deviceidle whitelist +com.termux
cmd appops set com.termux RUN_IN_BACKGROUND allow
cmd appops set com.termux WAKE_LOCK allow
am set-inactive com.termux false
device_config set_sync_disabled_for_tests persistent
device_config put activity_manager max_phantom_processes 2147483647
settings put global settings_enable_monitor_phantom_procs false

# [T1] Inside Termux (~/.bashrc or launch script):
termux-wake-lock   # Requires Notifications ALLOWED + Battery = Unrestricted in Android Settings!
```
*(Android 16 Foreground Service note: declare notifications enabled; on stock RedMagic OS 11 also lock Termux in Recents and disable OEM "AI sleep / auto-kill in background" per-app battery control.)*

---

### 5.2 Verdict on Android 16 AVF / Linux Terminal (`pKVM`) & AICore / NNAPI / LiteRT

1. **Android 16 Linux Terminal (AVF + `pKVM` + `crosvm` Debian VM): `HURTS` for `q4-npu` engine — `OPTIONAL CLIENT ONLY` (`SKIP` for inference)**
   - Runs a real Debian Linux kernel inside a VM at EL2 (`pKVM`/`Gunyah` + `crosvm`) with `virtio-gpu` (`virglrenderer`/Venus Vulkan or `gfxstream`), `virtio-fs`, `virtio-net`.
   - **Hard Wall for Harmony:** **No Hexagon CDSP / FastRPC passthrough!** Guest VMs are isolated behind EL2 stage-2 page tables and cannot directly map zero-copy DMA-BUF scatter-gather lists into Qualcomm's SMMU context banks. Plus hypervisor RAM allocation steals **`1–4 GiB`** from Harmony's already tight `MemAvailable`, `virtio-blk`/`virtio-fs` adds extra overhead on `40.96 GB` Engram `O_DIRECT` reads, and VM scheduling jitter breaks FastRPC/DSP resource acquisition timings.
   - **Good secondary use:** Run Python agents / dev tools inside Debian VM if desired, pointing OpenAI-compatible HTTP calls to **`http://<host>:8080`** served by native `q4-npu` on Android host!
2. **Android 16 `AICore` & NNAPI Replacement (`LiteRT Next` + QNN Delegate): `SKIP` for Harmony**
   - **NNAPI** was **officially deprecated in Android 15** and phased out in Android 16 (do not link `NnApiDelegate`).
   - **`AICore`** is Google's locked system daemon for **Gemini Nano** only — cannot load custom `Qwen4-35B-A3B` weights or custom Hexagon v81 `.S` kernels.
   - **`LiteRT` (`CompiledModel` API) + Qualcomm QNN Delegate:** Excellent for standard small dense models, **but** Harmony's bare-metal `libq4_dsp_skel.so` directly hits **`75.36 GB/s` uDMA (`srcbypass=1`) + `27.41 TFLOPS` HMX + custom planar `Q4-RM11-HVX` + `Qwen4` GDN/PLE/DFlash2 + `40.96 GB` Engram streaming**, which neither QNN's static graph compiler nor LiteRT can match without massive overhead and double-buffering. *(Only borrow QNN's documented FastRPC performance parameters: `rpcControlLatency=100 µs`, `rpcPollingTime=500 µs`, `shared_buffer`!)*

---

### 5.3 Open-Source Android Local-LLM Ecosystem & Research Survey

| Project / Paper / Repo | Citation / Source | Key OS / Memory / Storage / NPU Technique | Relevance & Lesson for Harmony |
| :--- | :--- | :--- | :--- |
| **PowerInfer-2** | `arXiv:2406.06282` | Fine-grained neuron-cluster abstraction; segmented neuron cache; **asynchronous `O_DIRECT` UFS 4.0 I/O-compute pipelining**; runs `TurboSparse-Mixtral-47B` at **`11.68 tok/s`** on smartphone (`27.8–29.2×` over baseline offload, `-40%` RAM for in-mem). | Validates Harmony's **per-layer hit-first + overlapped UFS 4.1 `O_DIRECT` cold-expert streaming** without OS page cache (`NG-SYS-02`/`03`). |
| **mllm-NPU (`llm.npu`)** | `arXiv:2407.05858` · `UbiquitousLearning/mllm` | Mobile Hexagon NPU algorithm-system co-design: chunk-sharing graphs, shadow outlier execution on CPU, out-of-order subgraph execution (`>1,000 tok/s` prefill on billion-scale models). | Reinforces heterogeneous **NPU dense/HMX + CPU scalar/outlier** split. |
| **HeteroLLM** | `arXiv:2501.14794` | Mobile SoC characterization + dynamic tensor-cutting across CPU + GPU + NPU concurrently. | *Contrast with `NX809J` (`NG-HW-02`/`15`):* on SM8850, concurrent GPU+CPU+NPU **drops** aggregate BW (`63.2–68.3` vs `75.36 GB/s` solo `uDMA`!). Proves our real-silicon preflight law saved weeks. |
| **LLM in a Flash** | `arXiv:2312.11514` (Apple) | Exploits FFN sparsity + low-rank predictors + windowing + row-column bundling to read larger contiguous flash chunks for 2×-RAM models. | Mirrors our **`2 MiB`-aligned contiguous expert packing** & larger sequential UFS reads over tiny scattered reads. |
| **EdgeMoE** | `arXiv:2308.14352` (rev. 2025) | Hot non-expert weights in RAM, cold experts on flash; expert-wise bitwidth adaptation + predictive preloading. | Directly parallels Harmony's **Profile B mixed-bitwidth + hot-cache `.q4p` profile** (`NG-SYS-02`). |
| **SmallThinker** | `arXiv:2507.20984` | Two-level sparse MoE with **pre-attention router** hiding storage I/O behind attention; NoPE-RoPE hybrid KV (`>20 tok/s` Q4 on local CPU). | Confirms hiding cold-expert UFS reads behind attention/GDN compute (`K8V4` RoPE/NoPE split matches `NG-SYS-01`!). |
| **MoE-Lightning** | `arXiv:2411.11217` | `CGOPipe` CPU-GPU-I/O pipeline schedule & paged weights for memory-constrained MoE serving. | Useful scheduling ideas for multi-token **batched prefill / DFlash2 verify** pipelining. |
| **`llama.cpp` / `ggml-hexagon`** | `ggml-org/llama.cpp` (`#32198`, `#32994`, `#33879`, `#34016` + Hexagon backend) | Dynamic sub-buffer mapping around `3.5–4 GiB` CDSP VA; `dspqueue` (`libggml-htp.so`); Termux FUSE warnings (`~/models/`); warns about `GGML_HEXAGON_OPPOLL=1` logcat spam & `HOSTBUF=1` regression; `mmap` vs `--no-mmap` `lmkd` RSS tracking. | Already mined for `NG-ISA-02`/`06`/`08`, `NG-ARCH-02`. Our uncached RPCMEM ring + static `3.50 GiB` Tier-1 + CPU `6T` Tier-2 avoids their `271–309 µs` dynamic `mmap` & `dspqueue` hang bugs! |
| **Alibaba MNN (`-DMNN_HEXAGON=ON`)** | `alibaba/MNN` (`source/backend/hexagon/`) | Custom `libMNN_htpops.so` + `libMNN_htpops_skel.so` (INT4 weights, FP16 act); DSP power management & prefill/decode GEMM/GEMV in MNN 3.6+. | Reference for clean Android/Hexagon skel packaging & power voting lifecycle. |
| **Qualcomm AI Engine Direct (QNN SDK)** | `QnnHtpPerfInfrastructure.h` · Backend Extensions | `rpcControlLatency=100 µs`, `rpcPollingTime=500 µs`, `shared_buffer` (`MEMHANDLE`), `dlbc` weight bandwidth compression, `mmap_budget`, `hvxThreads`. | Directly informs our **`[T1]` `DSPRPC_CONTROL_LATENCY` + `FASTRPC_POLL_MODE`** tuning (§2.3). |
| **ExecuTorch + QNN** | `pytorch/executorch` (Qualcomm backend) | Static tensor memory planning for HTP; highlights **2× peak RAM during weight unpacking** triggering `lmkd` if staging buffers aren't released eagerly. | Enforces our `madvise(MADV_DONTNEED)` / immediate `free()` on startup staging buffers (§1.1). |
| **PocketPal AI / ChatterUI / MLC Chat** | Open-source Android LLM apps | `llama.cpp` GGUF (`mmap`/`mlock` traps), Foreground Service + WakeLock, `RLIMIT_MEMLOCK` caps, OpenAI-compatible local server frontends (ChatterUI!). | **ChatterUI** can connect directly to Harmony's **`http://127.0.0.1:8080`** local endpoint as a polished stock Android GUI! |
| **RedMagic 11 Pro Kernel / Device Trees** | `Coding-BR/android_kernel_nubia_sm8850_qwjujube` · `cmfnels/device_nubia_NX809J` | Linux 6.12 GKI tree & experimental LineageOS device tree for `NX809J` (`qwjujube`); documents incomplete Nubia GPL drop (`canoe.fragment`). | Reference for `[T3]`/`[T4]` device node layout & driver compatibility checks (no custom kernel build recommended until complete sources land). |

---

## 6. Prioritized Action Table for Harmony on RedMagic 11 Pro (`NX809J`)

Ranked by **Expected Real-World Benefit (tok/s, TTFT, +GB RAM, or thermal stability) ÷ Risk/Effort** across all 4 tiers.

| Rank | Tier | Optimization | Exact Command / C Syscall / API | Expected Gain (Basis) | Safety / Reversibility | Verdict |
| :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| **1** | **`[T1]`** | **Charge Separation + Max Active Turbofan (24,000 RPM)** | `Settings -> Battery -> Charge Separation ON` + Quick Settings / Game Space Fan = Max | **Prevents `30–50%` sustained thermal throttling**; eliminates battery charging heat & cycle wear (hw feature) | **SAFE** / UI toggle | **ADOPT NOW** |
| **2** | **`[T1]`** | **Disable RedMagic Extended RAM (flash swap)** | `Settings -> About Phone -> Memory -> Extended RAM -> Off` + reboot | Eliminates UFS 4.1 swap contention with `40.96 GB` Engram / cold experts & reduces NAND wear | **SAFE** / Reboot toggle | **ADOPT NOW** |
| **3** | **`[T2]`** | **Pre-launch RAM Sweep (`am kill-all` + trim)** | `am kill-all` + `am send-trim-memory <pkg> COMPLETE` + `device_config put activity_manager use_compaction true` | **`+1.5–2.8 GiB` `MemAvailable`** (`~9.15 -> ~11.0–12.2 GiB` = **~1,280–2,400 extra `1.17 MiB` warm experts in Tier-2!**) | **SAFE** / Immediate | **ADOPT NOW** |
| **4** | **`[T2]`** | **Disable Phantom Process Killer + Whitelist Background Server** | `device_config set_sync_disabled_for_tests persistent; device_config put activity_manager max_phantom_processes 2147483647; dumpsys deviceidle whitelist +com.termux; cmd appops set com.termux RUN_IN_BACKGROUND allow` + `termux-wake-lock` | Eliminates silent `SIGKILL` (signal 9) & Doze/cgroup-freeze kills on long-running `q4-npu` server | **SAFE** / Reversible (`delete` / `-com.termux`) | **ADOPT NOW** |
| **5** | **`[T1]`** | **Native F2FS path + `FS_NOCOMP_FL` + `fallocate()` + `16 KiB`/`2 MiB` align** | Store in `/data/local/tmp/` or `~/models/` (never `/sdcard/`); `ioctl(fd, FS_IOC_SETFLAGS, FS_NOCOMP_FL)` on empty file -> `fallocate()` -> sequential write; link with `-Wl,-z,max-page-size=16384` | Avoids FUSE overhead/`EINVAL`; prevents F2FS compression decode overhead on `O_DIRECT`; minimizes extents; 16 KB kernel ready | **SAFE** / File-level | **ADOPT NOW** |
| **6** | **`[T2]`** | **Shizuku + `rish` On-Device Launcher (no PC needed)** | Start Shizuku via Wireless Debugging -> run `/data/local/tmp/q4-npu` via `./rish` with clean `ADSP_LIBRARY_PATH` (no `/vendor/lib64` in `LD_LIBRARY_PATH`, `NG-ISA-08`) | Cleanest unrooted UX: zero W^X blocks, clean `libcdsprpc.so` namespace, no `err 114`, accesses `127.0.0.1:8080` from ChatterUI | **SAFE** / Session-level | **ADOPT NOW** |
| **7** | **`[T1]`** | **Keep Tier-2 `posix_memalign(2 MiB)` + `MADV_HUGEPAGE` + `MADV_DONTDUMP` + `MADV_DONTFORK`** | `posix_memalign(&p, 2<<20, sz); madvise(p, sz, MADV_HUGEPAGE\|...);` + `MADV_DONTNEED` on freed load buffers | Zero-copy `O_DIRECT` (halves DMA-BUF pressure `7.0->3.4 GiB`); up to `16×–512×` TLB reach if THP enabled; prevents 2× load-spike `lmkd` kills & huge crash dumps | **SAFE** / Immediate | **ADOPT NOW** |
| **8** | **`[T1]`** | **FastRPC `DSPRPC_CONTROL_LATENCY` (`RPC_PM_QOS`) + `FASTRPC_POLL_MODE` + `FASTRPC_THREAD_PARAMS`** | `remote_handle_control(DSPRPC_CONTROL_LATENCY, &{RPC_PM_QOS, 100})` + `remote_session_control(FASTRPC_POLL_MODE / THREAD_PARAMS)` | Cuts FastRPC RTT (`~25–100 µs -> <10–15 µs`) & keeps host feeder out of deep C-states across layer syncs (measure real-token ABBA delta!) | **SAFE** / Session lifetime | **TEST NEXT** |
| **9** | **`[T1]`** | **`RPCMEM_FLAG_CACHED` + `DMA_BUF_IOCTL_SYNC` for Tier-1 weight slots** | Allocate bulk Tier-1 slots `CACHED` (keep 128 B IPC ring `UNCACHED`); `ioctl(fd, DMA_BUF_IOCTL_SYNC, WRITE\|END)` after `1.17 MiB` bounce copy | Faster CPU bounce `memcpy` (`>13.6 GB/s`) while keeping lock-free ring syscall-free; pair with `qurt_mem_cache_clean` (`NG-ISA-10`) | **SAFE** / Immediate | **TEST NEXT** |
| **10** | **`[T1]`** | **Game Space Rise/Diablo Mode + 60 Hz / Screen-Off Serving** | Add host app to Game Space -> Rise mode (test Diablo thermal curve); `60 Hz` or screen off | Higher sustained thermal/DVFS ceiling + eliminates `144 Hz` UI DDR/LLCC contention (`~1–3%` BW est.) | **SAFE–LOW RISK** / UI toggle | **TEST NEXT** |
| **11** | **`[T1]`** | **Probe `2× Unsigned PD` (`7.0 GiB` CDSP VA) for Prefill / Batched DFlash2** | Open 2nd session (`&_session=1` or helper process) on CDSP Domain `3`; hold `3.5+3.5 GiB` across 2 PDs; swap HMX/HVX lock once per half-model | **Major prefill TTFT / `M>=4` DFlash2 verify upside** (`27.41 TFLOPS` HMX vs NEON); minor (`3–7%`) for `M=1` decode. Verify BSP allows 2 concurrent unsigned PDs! | **SAFE** / Process lifetime | **TEST NEXT** |
| **12** | **`[T2]`** | **Probe `io_uring` / `libaio` (`io_submit`) & `preadv2(RWF_HIPRI)` under `shell` UID 2000** | Runtime probe `io_uring_setup` -> `io_submit` -> `preadv2(RWF_HIPRI)` -> plain `pthreads+preadv2` | Cuts syscall/IRQ latency on random `4 KiB` `engram_bf16.q4e` lookups *if* SELinux allows `io_uring` & MCQ `poll_queues > 0` | **SAFE** / Immediate (auto-fallback) | **TEST NEXT** |
| **13** | **`[T1]`** | **Thin Native APK Wrapper + ADPF (`APerformanceHintManager`) + Thermal API** | `libandroid.so` `APerformanceHint_*` + `AThermal_getThermalHeadroom(mgr, 10)` + `<uses-native-library android:name="libcdsprpc.so" android:required="false" />` | Sustains `uclamp.min` on `cpu[2..7]` without root; proactive thermal pacing before hard throttle; W^X-clean for `targetSdk=36–37` | **SAFE** / App code | **TEST NEXT** |
| **14** | **`[T3]`** | **F2FS `F2FS_IOC_DEFRAGMENT` + `F2FS_IOC_SET_PIN_FILE`** | Root `CAP_SYS_ADMIN` ioctl on `.q4rm` & `.q4e` | Permanently freezes physical LBAs -> contiguous expert reads + prevents HPB L2P invalidation | **LOW RISK** / Reversible (unpin) | **ROOT-ONLY** |
| **15** | **`[T3]`** | **Root Active Fan sysfs + `mTHP` (`64kB` `contpte` + `2 MiB` `madvise`)** | `/sys/kernel/fan/fan_speed_level=5`; `echo madvise > .../hugepages-{64kB,2048kB}/enabled` | Automated `24,000 RPM` cooling + zero-bloat `16×–512×` TLB reach exclusively for Harmony's `MADV_HUGEPAGE` arena | **SAFE–LOW RISK** / Reboot resets | **ROOT-ONLY** |
| **16** | **`[T3]`** | **UFS HS-Gear5 Clock Lock + Block Queue + `bus_dcvs` DDR/LLCC Floor** | `ufshc/clkscale_enable=0`; `scheduler=none`; `rq_affinity=2`; `bus_dcvs/{DDR,LLCC}/*/min_freq` (restore when idle!) | Eliminates Gear-1->5 ramp & `4–10 ms` `bwmon` ramp lag on burst token steps | **LOW RISK** (idle power) / Reboot resets | **ROOT-ONLY** |
| **17** | **`[T3]`** | **`cpuset` Background Isolation (`0-1`) + `uclamp.min` + `/dev/cpu_dma_latency` + `oom_score_adj=-500` + `swappiness` toggle** | Move `background` cpuset -> `0-1`; hold `/dev/cpu_dma_latency=50 µs`; `oom_score_adj=-500`; `swappiness=100` pre-sweep -> `1` during decode; `drop_caches=3` once | Eliminates OS jitter on `cpu[2..7]`, prevents swap-out & spurious `lmkd` kills (`~12.2–13.1 GiB` `MemAvailable`) | **LOW–MED RISK** / Reboot resets | **ROOT-ONLY** |
| **18** | **`[T4]`** | **UFS HPB Expanded/Pinned L2P Region (`~80 MB` DRAM for `40.96 GB` Engram) + MCQ `poll_queues >= 1`** | `drivers/ufs/core/ufshpb.c` (`CONFIG_SCSI_UFS_HPB=y`) + `ufs-mcq.c` poll queues | **Up to `+35–45%` random 4 KB Engram read speedup** (eliminates double NAND reads from FTL L2P misses!) | **HIGH RISK** / Custom kernel | **ROOT-ONLY** *(kernel)* |
| **19** | **`[T3]`/`[T4]`** | **`memfd` + `/dev/udmabuf` zero-copy `O_DIRECT` (or `system_heap.c` `vm_insert_page`)** | `UDMABUF_CREATE` on `memfd` (`O_DIRECT` on `memfd` mmap) | Saves only **`0.09 ms/exp`** Tier-1 bounce copy (`<1–2%` end-to-end!); blocked by SELinux on stock; KMI/refcount risk on kernel patch | **HIGH RISK** / Custom kernel/sepolicy | **SKIP** |
| **20** | **`[T1]`** | **Android 16 AVF / Linux Terminal (`pKVM` Debian VM), `AICore`, NNAPI, `AHardwareBuffer`, `splice()`** | — | Zero Hexagon CDSP passthrough (AVF), locked Gemini Nano only (`AICore`), deprecated (NNAPI), still `VM_PFNMAP` (`AHardwareBuffer`), page-cache copy (`splice`) | — | **SKIP** |
| **21** | **`[T4]`** | **Patching `10 s` FastRPC timeout or `mlock()`ing multi-GB weights or `SCHED_FIFO` hard-spin** | — | `4.0 s` ring self-return costs `0.0006%` (`25 µs`); `mlock`ing multi-GB causes OOM hang; `SCHED_FIFO` spin risks UI/watchdog freeze | **HIGH RISK** | **SKIP** |
| **22** | **`[T4]`** | **`io_uring` DMA-BUF `IORING_OP_READ_FIXED` (Begunkov RFC)** | — | Upstreamed only in **Linux 7.4** & **NVMe-only (`pci-dmabuf.c`)**; absent from Android 16 GKI `6.12.38` | — | **SKIP** *(revisit Android 18+)* |

---

## 7. Ready-to-Use `[T1+T2]` Unrooted Preflight & Teardown Script (Reference Only)

> *Note: Not executed here (0 ADB calls). Run via `adb shell` or Shizuku `./rish` before ABBA benchmarks or serving sessions.*

```sh
# --- ONE-TIME SETUP (survives reboot) ---
# [T1 UI]: Settings -> About Phone -> Memory -> Extended RAM -> OFF (reboot)
# [T1 UI]: Settings -> Battery -> Charge Separation -> ON (when plugged in)
# [T1 UI]: Quick Settings / Game Space -> Turbo Fan -> MAX (24,000 RPM)
# [T1 UI]: Settings -> Apps -> Termux -> Battery -> Unrestricted; Notifications -> Allow
dumpsys deviceidle whitelist +com.termux
cmd appops set com.termux RUN_IN_BACKGROUND allow
cmd appops set com.termux WAKE_LOCK allow
am set-inactive com.termux false
device_config set_sync_disabled_for_tests persistent
device_config put activity_manager max_phantom_processes 2147483647
settings put global settings_enable_monitor_phantom_procs false
device_config put activity_manager use_compaction true

# --- PER-SESSION PREFLIGHT (before launching q4-npu) ---
am kill-all
echo "=== Preflight Memory & Page Size ==="
getconf PAGESIZE
grep -E 'MemTotal|MemAvailable|SwapTotal|SwapFree|Dirty|Shmem' /proc/meminfo
cat /proc/pressure/memory
echo "=== Preflight Thermal ==="
dumpsys thermalservice | grep -E 'Current Status|mValue' | head -n 12
echo "=== Preflight Clean Env ==="
# unset LD_LIBRARY_PATH  # Avoid NG-ISA-08 err 114 clash!
# export ADSP_LIBRARY_PATH="/data/local/tmp/harmony;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp"

# --- REVERT (if ever desired) ---
# device_config set_sync_disabled_for_tests none
# device_config delete activity_manager max_phantom_processes
# settings delete global settings_enable_monitor_phantom_procs
# dumpsys deviceidle whitelist -com.termux
```

---

## 8. References & Surveyed Source Index (35 External Sources + 1 Internal Baseline = 36 Total)

### A. AOSP & Linux 6.12 Kernel Source Paths / Docs (12)
1. AOSP Low Memory Killer Daemon: `platform/system/memory/lmkd/` (`source.android.com` — `ro.lmk.psi_partial_stall_ms`, `psi_complete_stall_ms`, `kill_heaviest_task`, `thrashing_limit`, `swap_free_low_percentage`).
2. AOSP Memory Management Daemon (Rust, Android 16+): `platform/system/memory/mmd/` (`android.googlesource.com/platform/system/memory/mmd` — `IMmd.aidl`, ZRAM writeback & multi-comp recompression).
3. AOSP `CachedAppOptimizer`: `frameworks/base/services/core/java/com/android/server/am/CachedAppOptimizer.java` (`use_compaction`, `use_freezer`, `process_madvise(MADV_PAGEOUT)`, Android 16 `IBinder.addFrozenStateChangeCallback`).
4. AOSP Bionic Seccomp: `bionic/libc/SYSCALLS.TXT`, `bionic/libc/SECCOMP_WHITELIST.TXT` (Zygote BPF blocking `io_uring_setup`).
5. AOSP Android 16 16 KB Page Size Guide & `android16-6.12` GKI (`arch/arm64/configs/gki_defconfig`, `-Wl,-z,max-page-size=16384`).
6. AOSP Dynamic Linker Namespaces: `linkerconfig`, `/vendor/etc/public.libraries.txt`, `<uses-native-library>`, `extractNativeLibs`.
7. Android NDK ADPF & Thermal API: `libandroid.so` (`APerformanceHintManager`, `AThermal_getThermalHeadroom`, `AThermal_getCurrentThermalStatus`, `android.hardware.thermal` HAL 2.0+).
8. Android Virtualization Framework (AVF) & pKVM / Linux Terminal (`crosvm`, `virglrenderer`/Venus, `source.android.com`).
9. Linux 6.12 MM: `mm/vmscan.c` (`CONFIG_LRU_GEN`, `/sys/kernel/mm/lru_gen/`), `mm/huge_memory.c` (`mTHP` `/sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled`, ARM64 `contpte`).
10. Linux 6.12 DMA-BUF & `udmabuf`: `drivers/dma-buf/heaps/system_heap.c` (`remap_pfn_range` `VM_PFNMAP`), `drivers/dma-buf/udmabuf.c` (`UDMABUF_CREATE`).
11. Linux 6.12 F2FS: `fs/f2fs/file.c` (`f2fs_ioc_set_pin_file` `CAP_SYS_ADMIN`, `F2FS_IOC_DEFRAGMENT`, `FS_NOCOMP_FL`, `FS_IOC_FIEMAP`, `/sys/fs/f2fs/<dev>/gc_urgent`, `discard_unit`).
12. Linux 6.12 UFS Core: `drivers/ufs/core/ufshcd.c`, `drivers/ufs/core/ufshpb.c` (`CONFIG_SCSI_UFS_HPB`, `hpb_params`, `hpb_stats`), `drivers/ufs/core/ufs-mcq.c` (`poll_queues`, `RWF_HIPRI`).

### B. Qualcomm, JEDEC & Kernel Patch / Upstream Sources (8)
13. Upstream FastRPC Driver: `drivers/misc/fastrpc.c` & `include/uapi/misc/fastrpc.h` (`FASTRPC_MAP_FD_NOMAP = 16`, `FASTRPC_IOCTL_CONTROL`, 64-bit SMMU IOVA `sid_pos`).
14. Downstream Qualcomm FastRPC Driver: `drivers/char/adsprpc.c` (`fastrpc_internal_invoke`, `wait_for_completion_timeout`, `GLINK`, `AEE_ECONNRESET = 0x8000040d`).
15. Qualcomm Hexagon SDK `remote.h` (`remote_session_control`, `remote_handle_control`, `DSPRPC_CONTROL_LATENCY`, `RPC_PM_QOS`, `FASTRPC_POLL_MODE`, `FASTRPC_THREAD_PARAMS`, `DSPRPC_GET_DSP_INFO`).
16. Qualcomm AI Engine Direct (QNN) HTP Performance Guide (`QnnHtpPerfInfrastructure.h` — `rpcControlLatency`, `rpcPollingTime`, `dlbc`, `shared_buffer`, `mmap_budget`, `hvxThreads`).
17. Mainline Linux Qualcomm LLCC Driver: `drivers/soc/qcom/llcc-qcom.c` (`qcom,kaanapali-llcc`, `kaanapali_cfg`, `llcc_v6_reg_offset`, `struct llcc_slice_config`).
18. Qualcomm `bus-dcvs` & `icc-bwmon` (`/sys/devices/system/cpu/bus_dcvs/{DDR,LLCC,L3}/`).
19. JEDEC UFS 4.1 Specification (`JESD220G`: Host Initiated Defragmentation `HID`, Pinned WriteBooster & partial flush, HPB).
20. Pavel Begunkov `io_uring` DMA-BUF zero-copy read/write patch series (LWN / Phoronix: mid-2025 RFC -> late-2026 `v8` -> Linux 7.4 `pci-dmabuf.c` NVMe).

### C. Academic Papers (7)
21. **PowerInfer-2** — `arXiv:2406.06282` (*PowerInfer-2: Fast Large Language Model Inference on a Smartphone*).
22. **mllm-NPU / llm.npu** — `arXiv:2407.05858` (*Fast On-device LLM Inference with NPUs*).
23. **HeteroLLM** — `arXiv:2501.14794` (*Characterizing Mobile SoC for Accelerating Heterogeneous LLM Inference*).
24. **LLM in a Flash** — `arXiv:2312.11514` (*Efficient Large Language Model Inference with Limited Memory*).
25. **EdgeMoE** — `arXiv:2308.14352` (rev. 2025, *Memory-Efficient Multi-Task Vision/LLM MoE on Mobile*).
26. **SmallThinker** — `arXiv:2507.20984` (*Pre-Attention Router & Two-Level Sparse Local LLMs*).
27. **MoE-Lightning** — `arXiv:2411.11217` (*CGOPipe Memory-Constrained MoE Serving*).

### D. Open-Source Projects, Device Trees & Internal Baselines (9)
28. `ggml-org/llama.cpp` (`ggml-hexagon` / `ggml-htp`, PRs/issues `#32198`, `#32994`, `#33879`, `#34016`).
29. `alibaba/MNN` (`source/backend/hexagon/`, `-DMNN_HEXAGON=ON`, MNN 3.6+).
30. `UbiquitousLearning/mllm` (`mllm-NPU` Hexagon backend).
31. `pytorch/executorch` (Qualcomm QNN backend).
32. Google AI Edge **LiteRT** (`CompiledModel` API + Qualcomm QNN delegate; NNAPI deprecation docs & `AICore`).
33. `mlc-ai/mlc-llm` (**MLC Chat**), **PocketPal AI**, **ChatterUI**.
34. **Termux** (`termux-exec`, `termux-wake-lock`) & **Shizuku** (`moe.shizuku.privileged.api`, `rish`).
35. RedMagic 11 Pro (`NX809J` / `qwjujube`) community repos: `Coding-BR/android_kernel_nubia_sm8850_qwjujube`, `cmfnels/device_nubia_NX809J`, and RedMagic OS 11 specs (`redmagic.gg`, AquaCore 24,000 RPM fan, Charge Separation, Extended RAM).
36. Internal verified silicon log: [NO_GO_GRAVEYARD.md](file:///d:/AI/qwen4-rm11-npu/docs/NO_GO_GRAVEYARD.md) (`NG-ISA-08`, `NG-ISA-10`, `NG-SYS-03`, `NG-HW-02`, `NG-HW-06`, `NG-HW-07`, `NG-HW-13`, `NG-HW-14`, `NG-HW-15`, `NG-ODIR-DMABUF`, `NG-FASTRPC-10S-WDOG`).
