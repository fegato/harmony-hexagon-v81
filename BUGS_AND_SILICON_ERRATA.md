<!-- SPDX-License-Identifier: Apache-2.0 -->
# Bugs, Silicon Errata & Negative Results Catalog

> **Scope:** Every Hexagon v81 ISA/compiler erratum, Android 16 / Linux `6.12` FastRPC & kernel trap, engine/parity/scaling bug, quantization pitfall, and empirically disproved idea discovered while building **Harmony** (`Qwen4-35B-A3B`, `55.48B`) on a retail unrooted **Redmagic 11 Pro (`NX809J`, Qualcomm `SM8850`, Hexagon v81 `ARCH_VER=0x8081`, SDK `6.7.0.0`, `HEXAGON_Tools 21.0.04`)**.
>
> Every finding below includes **verified hex signatures, measurements, root causes, fixes, file locations, and automated prevention checks**. For the append-only compact lookup table, see [`docs/NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md).

---

## Quick Index

- [Section A — Hexagon v81 / Tools 21.0.04 ISA & Silicon Errata](#section-a--hexagon-v81--tools-21004-isa--silicon-errata) (`A1–A15`)
- [Section B — Android 16 / Kernel 6.12 / SM8850 FastRPC & Platform Rules](#section-b--android-16--kernel-612--sm8850-fastrpc--platform-rules) (`B1–B8`)
- [Section C — Engine, Scaling & Real-Weight Parity Bugs Caught & Fixed](#section-c--engine-scaling--real-weight-parity-bugs-caught--fixed) (`C1–C18`)
- [Section D — Quantization & Upstream Ecosystem Bugs / Negative Results](#section-d--quantization--upstream-ecosystem-bugs--negative-results) (`D1–D11`)

---

## Section A — Hexagon v81 / Tools 21.0.04 ISA & Silicon Errata

### A1. `NG-ISA-11`: HVX `qf32` Zero-Accum Horizontal Reduction / Dual-Accum Merge Poison (`0x400000e9 → 0x76800001 → 0x73000001`)
- **Severity:** **CRITICAL** (silent full-model corruption on live silicon — **reproduces even via official C intrinsics!**)
- **Affected Targets:** Verified bit-for-bit on **Hexagon `v79` (`0x00008c79`)**, **Hexagon `v81` simulator (`0x0000cc81`)**, and **live SM8850 silicon** (`NX809J`).
- **Observed Symptom:** On both `W4_max` (`HVX_Q8_G64` `lm_head`, `bias_c=0`) and `A_iq` (`HVX_W6_G64` `lm_head`, `bias_c=63`), every single one of all `248,320` output FP32 logits collapsed to the **exact same bit pattern `0x73000001` (`1.0141206e+31`, `uniq_u32 = 1`, `nan = 0, inf = 0`)**, outputting `!!!!!!!!!!!!!!!!` on real prompts (`logits_sha256 = 1088118677e1308d4cbb34c91ade7e8171bd760ae0dfe5b8fbf7640f4e37c1de`). Scalar `--ref-c` produced `cos = 1.000000000000`.
- **Exact Bit-Level Root Cause:**
  1. Zero-initialize accumulator via `v0 = #0` (`0x00000000`) / `Q6_V_vzero()`.
  2. `vmpy(0.0f.sf, 0.0f.sf)` produces `0x00000080.qf32` (zero-mantissa sentinel with biased exponent `0x80`).
  3. `v0.qf32 = vadd(0x00000000.qf32, 0x00000080.qf32)` emits **`0x400000e9`**. (Note: single-lane loop accumulation followed *directly* by `v0.sf = v0.qf32` decodes cleanly to `0x00000000` and preserves small values like `1e-6` or `-1e-20`, which is why naive non-zero unit tests missed it!)
  4. **Poison step:** Feeding `0x400000e9` into `vror` + **`vadd(v0.qf32, v1.qf32)`** (or merging dual `qf32` accumulators `v0 + v1`) **loses the zero sentinel status and swallows smaller nonzero lanes** (even `1.0f` or `1e-6` plus 31 zeros!):
     ```text
     0x400000e9 -> 0x400000ea -> 0x400000eb -> 0x400000ec -> 0x400000ed
     ```
  5. Converting `v0.sf = v0.qf32` turns `0x400000ed` into **`0x76800001` (`1.2980742e+33`; `0x77000001` after 6 adds)**. Multiplying by `inv_sh = 2^-7` (`scale_exp_bias = +7`) produces **`0x73000001` (`1.0141206e+31`)** — an exact 32-bit match to live silicon! Any single zero group dot (`dots[g] == 0`) poisoned the entire row.
- **Minimal Reproducer:** Call `Q6_V_vzero()`, accumulate `Q6_Vqf32_vmpy_VsfVsf(0.0f, 0.0f)` with `Q6_Vqf32_vadd_Vqf32Vqf32`, then execute a 5-step `vror` (`64, 32, 16, 8, 4` bytes) reduction using `Q6_Vqf32_vadd_Vqf32Vqf32` before converting `Q6_Vsf_equals_Vqf32`.
- **Fix:** **NEVER** apply `vadd(Va.qf32, Vb.qf32)` across `vror` horizontal reductions or dual-`qf32` accumulator merges. Always normalize **`v.sf = v.qf32`** *before* merging/rotating, and run the 5-step `vror` tree as:
  ```asm
  v0.qf32 = vadd(v0.sf, v1.sf)
  v0.sf   = v0.qf32
  ```
  Fixed across all 6 affected kernels: `q4_hvx_dot_{f16_f16,bf16_bf16,f32_f32,bf16_f32}_v81`, `q4_hvx_scale_dot_g64_32_v81` (`dsp/asm/hvx_dequant_iq.S`), and `q4_hvx_sum_sq_f32_v81` (`dsp/asm/hvx_elem_v81.S`).
- **Automated Prevention:**
  - **Static (`tests/check_asm.py`):** Flags `vror` feeding `vadd(V*.qf32, V*.qf32)` without an intervening `V*.sf = V*.qf32`. Retroactive negative check caught **exact `6/6`** vulnerable kernels on the buggy `.so` with `0` false positives (`12/12` self-tests PASS).
  - **Runtime (`dsp/q4_dsp_main.c` `q4_dsp_bench_kernel`, `kernel_id = 10`):** On-device self-test checking all-zero, sparse `1e-6`, min subnormal `0x0001`, odd `hi=1`, `bias_c ∈ {0, 15, 63}`, and all 6 `.qf32` kernels (`Q4_OK` + `checksum = 0.0f` iff exact).

### A2. `NG-ISA-11b`: `vmpy(v.hf, 1.0h)` Silently Flushes FP16 Subnormals to Zero
- **Root Cause:** Widening/converting IEEE-754 FP16 group scales via HVX `vmpy(v.hf, 1.0h)` applies FTZ (flush-to-zero) to all **`2,046` FP16 subnormals (`0x0001..0x03FF`)**, silently zeroing tiny quantized channels.
- **Fix (`dsp/asm/hvx_dequant_iq.S` `q4_hvx_scale_dot_g64_32_v81`):** Pure integer IEEE-754 bit decode plus **`0x3F000000` (`0.5f`, LSB = `2^-24`) Sterbenz subtraction**.
- **Verification:** **`0.0` ULP exact on all `63,488 / 63,488` finite FP16 values** (including `±0.0h` and all `2,046` subnormals) in `hexagon-sim --mv81`.

### A3. `NG-ISA-10`: `RPCMEM_FLAG_UNCACHED` Is Still WB-Cached in Hexagon Non-Snooped L1D/L2
- **Symptom:** `Q4_OP_PING` spun forever on `cmd_head == 0` (5 s timeout) on live SM8850 silicon even with `RPCMEM_FLAG_UNCACHED` and C11 `__atomic_load_n(..., __ATOMIC_ACQUIRE)`.
- **Root Cause:** `RPCMEM_FLAG_UNCACHED` clears cacheability **only in the ARM64 PTE**. On the cDSP side, `fastrpc_mmap(FASTRPC_MAP_FD)` + `HAP_mmap_get()` maps the page **write-back cached in Hexagon's non-snooped L1D/L2**.
- **Fix (`dsp/q4_dsp_main.c`, `dsp/dma_engine.c`):** Issue explicit `qurt_mem_cache_clean(addr, sz, QURT_MEM_CACHE_INVALIDATE | FLUSH | FLUSH_INVALIDATE, QURT_MEM_DCACHE)` on 64B/128B-aligned ranges. Shared 32-byte `q4_exp_slot_t` lines use `FLUSH_INVALIDATE` to preserve neighbor entries; `q4_ipc_ring_t` (`52,096 B`) places host/DSP hot fields on disjoint 128B cachelines.

### A4. `NG-ISA-01`: Experimental `-mhvx-ieee-fp` Opcodes Silently Return `0.0`
- **Root Cause:** Opcodes emitted under `-mhvx-ieee-fp` (`vadd.sf`, `vmpy.sf`, `vdmpy.hf->sf`) silently evaluate to `0.0` on `hexagon-sim --mv81` (`rev_id 0x0000cc81`); `hexagon-clang` itself lowers `Q6_Vsf_vadd_VsfVsf` to `qf32`.
- **Fix & Guard:** Use standard released `qf32` arithmetic; `tests/check_asm.py` bans `-mhvx-ieee-fp` opcodes in ELF disassembly.

### A5. `NG-ISA-02`: `HEXAGON_Tools 21.0.04` `qf32` Branch-PHI Miscompile
- **Root Cause:** Keeping a live `HVX_Vector` of `qf32` across conditional CFG joins / loop-exit PHI nodes triggers compiler miscompilation (`NaN` / `~1e31` corruption; also tracked in `llama.cpp#34016`).
- **Fix & Guard:** Convert `qf32 -> sf` before every branch or loop-exit PHI. Enforced by `tests/check_asm.py --strict-qf32-phi`.

### A6. `NG-HW-03`: HMX `wgt_ctrl` Is 16-Bit (`max K = 1024` FP16 per Op)
- **Symptom:** Single-op FP16 `:deep` GEMM with `K = 2048` (`wgt_ctrl = 0x1FFFF`) produced **`max_err = 64`** on live silicon.
- **Root Cause:** The `wgt_ctrl` byte-length field truncates at **16 bits (`65,535 B` = `K = 1024` FP16 weights per tile op)**.
- **Fix:** Chain `2 × K = 1024` ops into the persistent accumulator (`max_err = 0`, **`26.97 TFLOPS`** chained vs **`27.41 TFLOPS`** acc peak).

### A7. `NG-ISA-04`: Zero-Filled 256 B `bias = mxmem2(R7)` Silently Zeroes Output Tiles
- **Root Cause:** In HMX v73+/v81, the 256-byte bias block carries **per-column FP16 scale** in the low halfword of each `u32`. A zeroed block sets `scale[c] = 0.0`, silently zeroing the entire `[32×32]` output croton.
- **Fix (`docs/HEXAGON_V81_HMX_NOTES.md` §3.4):** Fill `u32[0..31] = 0x00003C00` (`scale = 1.0h`, `bias = 0.0h`) and convert with `cvt.hf = acc(#2)` (`R6 = 2`). Verified on both Qualcomm's `libnative.a` functional simulator and live SM8850 silicon. *(Also gives free `2^-scale_exp_bias` unscaling!)*

### A8. `HMX_SUPPORT_DEPTH` False-Zero & Missing `BF16` HMX / `HLX` (`NG-ISA-05`)
- **Root Cause:** Querying legacy `HMX_SUPPORT_DEPTH` can report `0` despite active v81 HMX; also `BF16` HMX and `HLX` do **not** exist on v81 (`HLX` is `#if __HLX_ARCH__ >= 85`).
- **Fix:** Lock HMX directly via `qurt_hmx_lock2()` / `HAP_compute_res_hmx_lock3()` (`qurt_hmx_lock(void)` takes **0 arguments** in SDK 6.7.0.0 — `NG-ISA-07`), and verify `ub*b`, `f8*f8`, `ub*n`, and `hf*hf:deep` directly on silicon.

### A9. The Three Hardware `uDMA` Laws (`NG-HW-04`, `NG-HW-05`, Release Ordering)
1. **DDR-only descriptors:** Placing Type 0/1/10 descriptors in VTCM — or invoking `dmstart`/`dmlink` without holding `qurt_hvx_lock(QURT_HVX_MODE_128B)` — triggers fatal fault **`0x8000040d`**. Allocate descriptors in DDR (`memalign(64)`).
2. **Full DCACHE clean before reuse:** L1-only `dccleaninva` leaves stale `dstate = 1` in L2/DDR, causing **silent DMA skips**. Always call full `qurt_mem_cache_clean(..., FLUSH_INVALIDATE, QURT_MEM_DCACHE)`.
3. **Store-release barrier:** Emit `release(desc):at` before every `dmstart`/`dmlink` (`6/6` statically verified by `tests/check_asm.py`) so descriptor writes become globally visible before the DMA engine reads them.

### A10. `64 B` `dccleaninva` Stride vs `128 B` IPC Cacheline Separation
- **Root Cause:** Hexagon v73+ L1D cachelines are **64 bytes** (not 128 B). Stepping `Q6_dccleaninva_A` by `128 B` **skips every odd cacheline**, causing silent half-line stale data (`llama.cpp` `hex-utils.h:598`).
- **Fix:** Step all `dccleaninva` loops by **64 B**, while keeping `q4_ipc_ring_t` producer/consumer structs padded to **128 B** (avoiding false sharing with ARM64/HVX 128 B granules).

### A11. `0 DT_NEEDED` Android 16 Unsigned-PD Link & Toolchain Naming (`NG-ISA-09`)
- `hexagon-objdump` and `-mattr=+hmxv81` do not exist in Tools `21.0.04` — use **`hexagon-llvm-objdump`** and **`-mattr=+hvxv81,+hvx-length128b,+hmx`**.
- `libq4_dsp_skel.so` must link with **`0 DT_NEEDED`** shared dependencies (`tests/check_asm.py --strict-needed`) so `fastrpc_shell_unsigned_3` loads it cleanly on retail Android 16 without missing-soname faults.
- VLIW packet rule (`NG-ISA-03`): max **1 `vmem` load + 1 `vmem` store** per packet; `vextract` is `isSolo`; `l2fetch` cannot share a packet with `vmem`.

### A12. QuRT Thread Stack Overflow (`85.3 KiB → 7.33 KiB`)
- **Root Cause:** Early C stack locals inside DSP layer/worker routines bloated worst-case frame size to `85.3 KiB`, exceeding QuRT worker thread stack quotas.
- **Fix & Guard:** Moved large scratch buffers into static VTCM overlays / heap slabs (`max frame = 7.33 KiB`); enforced via `tests/check_asm.py --max-frame-bytes 16384`.

### A13. `NG-ISA-12`: `mxswapacc` + `mxclracc` Zeroes INT8 HMX Accumulator (`SSR.XE2`)
- **Root Cause:** While implementing clean-room INT8 `Deep-HMX 64C` (`U8×S8`, `G=64`; unlocking offline HMX ISA simulation via `SSR |= (1u << 26)` [`SSR.XE2`] and decoding exact `bias = mxmem2` layout `bw[0..31] = 0x4000 - (p_c << 10)`), pairing `mxswapacc` + `mxclracc` inside the dual-half loop zeroed `acc` in `hexagon-sim --mv81` and cost `1,305 pcyc`.
- **Fix (`dsp/asm/hmx_gemm_v81.S`):** Sequential dual-half chaining inside `loop0` (`1,020 pcyc`, `0/2048` bit-exact; verified on live SM8850 silicon via `kernel_id = 11`: **`rc = 0, chk = 6.28479 < 25.0`** first-try PASS!).

### A14. `NG-HW-VTCM-SCALAR`: Scalar `memuh` to VTCM Triggers Serialized Uncacheable Bridge Stalls (`5.05×` Hidden by Sim!)
- **Severity:** **HIGH** (completely hidden by 1-cycle `hexagon-sim` VTCM model!)
- **Symptom:** Initial `arm7` `FNT-i8` HVX kernel ran **`5×` slower on real SM8850 silicon** (`moe_hit = 704.8 ms`, `moe_miss = 4,919.2 ms`, `1.41–1.43 tok/s`) than predicted by `hexagon-sim`.
- **Root Cause:** `Q4_FNT_OR_HIBITS_STEP` used scalar `memuh` loads against VTCM-resident trellis hi-bit masks (~`794M` serialized uncacheable scalar-VTCM bridge stalls across `pp4 tg16`). Separately, staging `hc` `y_moe` in VTCM regressed `hc` from `248 → 298.1 ms`.
- **Fix (`arm8_fnti8_fast.so`, `766c15fa`):** Replaced scalar `memuh` with pure 128B HVX `vmem` `Q4_FNT_OR_HIBITS_4STEPS` (`0` scalar VTCM accesses) and reverted `hc` `y_moe` staging:
  - **`moe_hit`: `704.8 → 139.5 ms` (`5.05×` — faster than `W4_G64 148.3 ms`!)**
  - **`moe_miss`: `4,919.2 → 969.2 ms` (`5.08×`!)**, `0`-ULP bit-exact to `arm7` (`cos = 1.0000000, max = 0.0`).
  - **`hc`: `298.1 → 244.5 ms` (`5.00×` vs `arm4` `1,223 ms`!)**, lifting `V3_bal_11g` to **`4.93 tok/s` (`pp4 tg16`) / `5.1 tok/s` (`pp=128 c64`)**!

### A15. `NG-QURT-DCINVA-FLUSH`: Hexagon `libqurt.a` `QURT_MEM_CACHE_INVALIDATE` (`dcinva`) Flushes Dirty L1D/L2 Lines Over DDR & Omits `syncht`
- **Severity:** **CRITICAL** (silent multi-call corruption on reused shifted-offset DMA-BUF arenas on live SM8850 silicon!)
- **Observed Symptom:** On multi-bucket HMX OCR (`waraqa_v1_q8.q4ocr` + `arabic_30lines_page.png`, `dsp_buckets = 2`), `--runs 1 --dsp` was `100%` bit-exact (`0.00%` CER), while `--runs 2 --dsp` (where Run 2 Bucket 0 reused Run 1 Bucket 1's larger contiguous `io_arena` with shifted `vl_off` / `log_off` / `scr_off` offsets) severely corrupted Bucket 0 lines in both Sage and FP16 modes. Single-bucket pages (`dsp_buckets = 1`, identical offsets across runs) remained clean.
- **Exact Hardware & Disassembly Root Cause:**
  1. **Hexagon QuRT (`qurt_memory.h:71` + `libqurt.a:qurt_mem_cache_clean`):** `QURT_MEM_CACHE_INVALIDATE` executes `dcinva(r2)` (`0x44`), which **writes back (flushes) any dirty L1D/L2 cachelines to DDR before invalidating** AND branches directly to `0xa8: dealloc_return` **without emitting `syncht`** (unlike `QURT_MEM_CACHE_FLUSH` `0xa0` and `QURT_MEM_CACHE_FLUSH_INVALIDATE` `0xf8`). Because Run 1 Bucket 1 left dirty L1D/L2 lines inside `scratch_va` that overlapped Run 2 Bucket 0's `ink_va` and `valid_lens_va`, calling `dcinva` at Run 2 entry flushed stale Run-1 scratch floats straight over ARM64's fresh Run-2 inputs in DDR without synchronizing!
  2. **ARM64 Host (`src_ocr/q4_ocr_dsp.c`):** `DMA_BUF_SYNC_WRITE` issued clean-only `DC CVAC` (leaving stale host cachelines across reused offsets) and closed `DMA_BUF_SYNC_END | READ` *before* `ctc_decode_one()` read the output logits.
- **Dual Fix (DSP + ARM64 Host):**
  - **DSP (`dsp_img/q4_img_dsp_main.c`):** At exit of `q4_img_dsp_ocr_reader_run()`, issue `q4_dcache_flush_inv` (`dccleaninva` + `syncht`) across **all 4 `io_arena` regions** (`logits_va`, `scratch_va`, `ink_va`, `valid_lens_va`) so ZERO dirty lines survive into any subsequent bucket/page call; added `img_dcache_inv_sync()` (`dcinva` + explicit `syncht`) and `q4_hmx_syncht()` across HMX dispatch paths.
  - **Host (`src_ocr/q4_ocr_dsp.c`):** Upgraded `io_arena` sync brackets to bidirectional `DMA_BUF_SYNC_RW` (`DC CIVAC`) and copied output logits into a private `dsp->host_logits` buffer strictly inside `DMA_BUF_SYNC_START | READ .. DMA_BUF_SYNC_END | READ` before CTC decode.
- **Verification:** Live `SM8850` silicon verified **`0`-byte diff** across **`--runs 5` Sage & FP16** (`arabic_30lines_page.png`) + **`--runs 3` `Waraqa Turath H=96`** (`0.00%` CER); offline `hexagon-sim` `v81`/`v79` **`113/113` PASS** (including shifted-offset `OCR_IOARENA_2BKT_{SAGE,FP16}` regression tests), `79/79` ASan/UBSan + `97/97` real-page OCR tests PASS (`0` hazards, `DT_NEEDED=0`).

---

## Section B — Android 16 / Kernel 6.12 / SM8850 FastRPC & Platform Rules

### B1. `NG-ODIR-DMABUF`: `O_DIRECT` `pread()` Into `rpcmem_alloc2` Returns `EFAULT (errno = 14)`
- **Symptom:** Reading cold experts with `O_DIRECT` straight into `rpcmem_alloc2` DMA-BUF `system` heap (`heap_id = 25`, cached or uncached, pre-faulted or untouched) failed with **`r = -1, errno = 14 (EFAULT)`**.
- **Root Cause:** Linux `6.12` maps Android DMA-BUF heap VMAs with `VM_PFNMAP` / `VM_IO`, so `get_user_pages()` inside `O_DIRECT` rejects them. (`AHardwareBuffer` wraps the same heap; `udmabuf` is SELinux-blocked; `io_uring` `IORING_OP_READ_FIXED` on DMA-BUF only landed upstream in Linux 7.4 for NVMe.)
- **Fix (`src/expert_cache.c`, `src/engram_ufs.c`):** Allocate Tier-2 host buffers with `2 MiB`-aligned `posix_memalign` + `MADV_HUGEPAGE` (zero-copy `O_DIRECT`). For DMA-BUF Tier-1 slots, stage through per-worker 4 KiB-aligned `posix_memalign` bounce buffers (`8 × 2 = 16 MiB`, measured **`0.09 ms/exp`** at `13.6 GB/s` 1T copy) + `DMA_BUF_IOCTL_SYNC`. Bulk startup loads use buffered `pread()` + `POSIX_FADV_DONTNEED`.

### B2. `NG-FASTRPC-10S-WDOG`: Hard `10.00 s` Unsigned-PD Timeout (`0x8000040d`)
- **Symptom:** A persistent FastRPC ring loop (`max_cmds = 0`) was killed at **`10.01 s` (busy spin)** AND **`10.04 s` (idle `qurt_sleep` with HVX unlocked!)** with `AEE_ECONNRESET = 0x8000040d`, freezing `dsp_state = 3` with zero tombstones and zero SSR.
- **Fix (`dsp/q4_dsp_main.c`, `src/fastrpc_bridge.c`, `include/q4_ipc.h`):**
  1. Self-return `AEE_SUCCESS` from the DSP ring loop every **`4.0 s`** (`~25 µs` re-entry = `0.0006%` overhead).
  2. Added zero-ABI-break half-open **`Q4_STEP_FLAG_LAYER_RANGE`** (`[start_layer, end_layer)`, default `8` layers/cmd when `n_tok >= 8`) so long `CHUNK = 32` prefills never cross `10.0 s` (`5/5` 37-token `Paris` runs PASS, `0` watchdogs, `--layer-slice 8 == --layer-slice 40` bit-exact).

### B3. `NG-HW-07`: Breaking the `3.50 GiB` 32-Bit DSP VA Wall to `7.50 GiB` via 40-Bit `desc_type = 10`
- **Limit Discovered:** Standard 32-bit `fastrpc_mmap(FASTRPC_MAP_FD)` hits a hard ceiling at **`7 × 512 MiB = 3.50 GiB`** (`#8` fails with `0x80000600`). `dspqueue` returns `ERR 0xe`, `ASYNC = 0`, and host symbol **`fastrpc_mem_request` is `NULL`** on retail Android 16.
- **Breakthrough (`probe/dma40_qos_*`, `dsp/dma_engine.c`, `src/fastrpc_bridge.c`):** Map slabs via `fastrpc_mmap(FASTRPC_MAP_FD_EXTENDED = 17)` (fallback `DELAYED_EXTENDED = 18`), resolve 40-bit VA inside the DSP via weak symbol `HAP_mem_request(HAP_MEM_FLAGS_EXTENDED_MAP = 2)` (present in `fastrpc_shell_unsigned_3`), and transfer via v81 2D descriptor **`desc_type = 10`** (`src_upper:8` / `dst_upper:8`, `nrows = 1`).
- **Live Result:** **`15 × 512 MiB = 7.50 GiB`** simultaneous VA (`0x0100000000..0x02c0000000`, `0` aliasing, mixed `2.0G 32b + 5.5G 40b`), **`62.46 GB/s`** sustained 1 GiB `dmlink`-chained `srcbypass=1`, **`225.7 µs`** dynamic `512 MiB` map/unmap (`26×` faster than 32-bit `5,941 µs`), and **`7,142 MiB`** verified live in `q4-npu` (`cos = 1.000000000000`).

### B4. `NG-HW-16`: `RPC_POLL_QOS(10000 µs)` Rejected (`rc = 0xe`) & Missing `FASTRPC_POLL_MODE`
- **Root Cause:** `FASTRPC_POLL_MODE` is undefined in SDK `6.7.0.0`, `RPC_PM_QOS` / `RPC_ADAPTIVE_QOS` *regress* idle RTT (`115.6 / 123.6 µs` vs `97.6 µs`), and `RPC_POLL_QOS(10000)` is rejected with **`rc = 0xe`**.
- **Fix (`src/fastrpc_bridge.c`, `include/q4_ipc.h`):** Use `DSPRPC_CONTROL_LATENCY` with `enable = RPC_POLL_QOS (3)`, default **`1000 µs`** (**`56.0 µs` p50**, `−40%` RTT), hard-clamped to **`≤ 5000 µs`** (`55.2 µs`).

### B5. Termux `targetSdk = 37` / Android 16 Linker & Storage Constraints (`NG-ISA-08`)
- Blindly prepending `/vendor/lib64` to `LD_LIBRARY_PATH` causes Android 16 dynamic linker clash (`err 114 / 0x72`) when mixing OpenCL + FastRPC; use clean `RUNPATH=/vendor/lib64` + `ADSP_LIBRARY_PATH`.
- **FastRPC search-order trap:** `libcdsprpc` resolves `./libq4_dsp_skel.so` in the current working directory **before** entries in `ADSP_LIBRARY_PATH`! When running A/B or CCC comparisons across multiple skeleton builds, overwrite `./libq4_dsp_skel.so` explicitly (or omit any `.so` in `cwd`) and log its SHA-256 before every arm.
- Never serve `O_DIRECT` weights from `/sdcard` (FUSE breaks alignment & kills throughput); stage on native F2FS (`/data/local/tmp/q4/` or app-private storage).
- Always count unified memory as **`VmRSS + rpcmem DMA-BUF (T1+T2) + MemAvailable`** — under `dma40`, `VmRSS` reads only **`46–51 MB`** while `7,142 MiB` resides in off-RSS DMA-BUF!

### B6. `CENG_bus MAX` Lifts CPU & GPU Memory Bandwidth by `+25–50%`
- **Discovery (`probe/tier2_hybrid_probe.c`):** Without DSP `CENG_bus MAX` locked, solo Oryon CPU peaked at `53.9–58.5 GB/s` and Adreno `840v2` at `40.3–40.9 GB/s`. Locking **`CENG_bus MAX`** lifted DDR fabric clocks for the *entire SoC*: **CPU `6T` → `69.72–72.98 GB/s` (`+25%`)**, **Adreno `840v2` → `61.47–62.27 GB/s` (`65.95` burst, `+50%`)**.

### B7. `NG-HW-14` & `NG-HW-15`: `8T` CPU Spin Collapse (`31.8 GB/s`) & Adreno Trio NO-GO
- Running **`8T`** spin-wait NEON workers on Oryon collapsed bandwidth from **`72.98 GB/s` (`6T` pinned to cores `[2..7]`)** to **`31.8 GB/s` (`−56%`)** due to OS/IRQ contention on cores `0–1`. Pin strictly to `≤ 6T` on `[2..7]`.
- Adding Adreno `840v2` `DP4A-COL` into a 3-way **Trio** (`uDMA + GPU + CPU`) dropped aggregate BW to **`68.26 GB/s`** (`< 70.19 GB/s` dual `uDMA + CPU 6T`) while adding `100.6 µs/layer` OpenCL RTT and transposed weight copies. Adreno FP16 `convert_half4` collapsed to **`3.69–4.06 GB/s`** (`16×` slower trap!).

### B8. `NG-HW-06`: Calling `HAP_power_set_mips_bw` Without MIPS Drops Core Clock `−13.6%`
- Passing bandwidth without a MIPS vote silently drops Hexagon v81 core clock from **`2,112 MHz` → `1,824 MHz`**. Use `DCVS_v3(MAX) + CENG(MAX) + HMX_v2(EXP_MAX)` exclusively (`NG-HW-08`: software `l2fetch` `44.4 GB/s` also underperforms `vmem:nt` `50.18 GB/s` and `uDMA srcbypass=1` `75.36 GB/s`).

---

## Section C — Engine, Scaling & Real-Weight Parity Bugs Caught & Fixed

| ID | Bug / Root Cause | Observed Impact | Fix & File Location |
| :---: | :--- | :--- | :--- |
| **C1** | **2 VTCM aliasing bugs at `batch_k ≥ 16` HMX prefill** | Scratch activation/weight croton buffers overlapped inside `8 MiB` VTCM during multi-token HMX GEMM | Fixed non-overlapping offset partition + compile/runtime bounds assertions in `dsp/vtcm_mgr.c` |
| **C2** | **Unaligned `malloc` passed to HVX `fwht64` vector load/store** | 128-byte HVX vector alignment fault / lane wrap on unaligned `malloc()` pointers | Replaced with 128-byte aligned `memalign(128, ...)` buffers in DSP scratch paths |
| **C3** | **`K8V4_G64` byte-stride accounting (`816 → 800 B/tok/layer`)** | Incorrect 16-byte padding assumed in early KV spill page layout | Aligned exact packed size (`K8`: `256+8`, `V4`: `128+8` × 2 KV heads = `800 B/tok/layer` -> `51.2 KB` / 64-tok page, exact at `pos = 1,048,575`) in `src/kv_spill.c` |
| **C4** | **`W1_SIGN` 1-bit `lm_head` shortlist inverted polarity (`< 0` vs `>= 0`)** | Draft shortlist recall collapsed when packer and DSP disagreed on sign bit convention | Locked canonical **`bit == 1 <=> x >= 0.0f` (`bitorder = "little"`)** + draft-only `K >= 2048` (`98.05%` R@1; target `lm_head` byte-exact untouched) in `docs/PACK_FORMAT_SPEC.md` & `dsp/q4_engine.c` |
| **C5** | **Per-size-class Tier-1 pin starvation on `W4_max` (`8/8` `2,144 KiB` slots)** | Profile preload pinned all 8 class-1 slots, leaving 0 evictable staging slots (`rc = -8` stall) | Reserve `min_res = (total>=16)?8 : (total>4)?4 : total` unpinned evictable slots per class, never pin `is_staging`, publish `mb->host_last_errno = ENOSPC` (`dsb osh`) in `src/expert_cache.c` |
| **C6** | **Non-deterministic `y_routed` FP32 sum order amplified `23,585×` by `Q8` `round()`** | Asynchronous hit-first / miss-arrival accumulation flipped FP32 ULP ties, pushing `Q8_G64` `round()` across `.5` boundaries | Canonicalized per-token routed expert accumulation in **ascending `expert_id` order** (`0.0` diff across cache layouts / `hybrid-cpu` vs `dma40` vs `copy`) in `dsp/q4_engine.c` |
| **C7** | **`B6c_prefix_load_growM_miss` real `O(M·n)` / `O(n²)` SHA-256 bug (`53.19×`, `p=1.91`)** | Caught by `bench_scaling/`: `q4_prefix_cache_load_best()` sorted candidate lengths descending and re-hashed `tokens[0..len_c]` from scratch for each cached entry | Added pure-C11 streaming `q4_sha256_{init,update,final}`; sort candidate lengths **ascending**, single linear SHA-256 pass (`53.19× → 8.03×` `O(n)`) in `src/prefix_cache.c` |
| **C8** | **Stage-4 `dsp_prof` dense hotspots (`hc = 1,918 ms`, `gdn = 2,483 ms`)** | `hc` achieved only **`3.18 GB/s` (`4.7%`)** due to **`663,552` 1T scalar `libm expf()`/tok** + **`2.65M` `ng_x=4` scalar `f16→f32` decodes**; `gdn` (`7.19 GB/s`, `10.6%`) ran **100% scalar pass-2** reading `62.9 MB` FP32 `S` twice (`188.7 MB/tok`) | Stage-4b CCC **Arm 1** (8T `hc` mix + `ng_x=4` vector scale), **Arm 2** (8T HVX 1-pass `S` update in VTCM `s_tile` + `QSA K=513` min-heap), **Arm 3** (dense `uDMA` VTCM ping-pong) |
| **C9** | **`K=32` prefill `scalar_fallbacks = 10,240` (`40 × 256` router rows)** | `q4_hmx_prep_w_worker` fell back to full-row `q4_dequant_row_ref` on row-major `BF16`/`F16`/`F32` router weights | Added direct `BF16`/`F16`/`F32` slice transpose (`10,240 → 0`) in `dsp/q4_matmul.c` |
| **C10** | **Latent `rw == 2u` error-slot pinning** | Failed host slot load path could leave `in_flight` / pin counters incremented on error | Decrement `pinned_slots` / release pin cleanly on failed reclaim or `dma40` cmd completion in `src/expert_cache.c` |
| **C11** | **CLI returning `RC = 0` on failed `FORWARD_TRUNK` / rollback mismatch** | Automation harnesses could mistake aborted inferences for passing runs | Fixed all 4 exit paths (`run_bench`, `run_interactive`, `--bench --abba`, `--prompt`) + rollback error propagation in `src/cli_main.c` & `src/fastrpc_bridge.c` |
| **C12** | **`DFlash2` taps & `CandidateSelector` misconceptions (`NG-ARCH-02/03`)** | Using 4-stream residual mean collapses acceptance length (`1.630 → 0.852`); treating `CandidateSelector` as replacing `lm_head` is mathematically wrong | Capture `block-input` (`attn_mix.cur`) of layers `[20,24,28,32,36]`; run full `lm_head` followed by rank-256 trilinear top-16 Markov reranker (`100.0%` greedy AL) in `dsp/q4_engine.c` & `dsp/spec_draft.c` |
| **C13** | **`Q4_OP_GET_TELEMETRY` self-doubling & provisional `engram_bf16.q4e` v`0x1` header** | Cumulative counter read accidentally added prior totals; early packer emitted provisional header version before v1.0 freeze | Switched to clean per-command `cpl.prof` deltas in `src/fastrpc_bridge.c`; resynced all containers (`Q4RM/Q4EN/Q4DF/Q4TK`) to strict `include/q4_format.h` v1.0 |
| **C14** | **`NG-PERF-UDMA-SMALL` (`Arm3_udma` `64 KiB` threshold) & `~65K–120K` unconditional `qurt_futex_wake()` traps** | Unconditional uDMA on small `hc`/`shared`/`df2` regressed `read −5.7%` (`hc +202 ms`, `shared +142 ms`); `q4_pool_dispatch` trapped even when workers were spinning | Whole-tensor overlapped `srcbypass=1` uDMA + `>= 4 MiB` chunked threshold + 64B-separated Dekker spin pool (`0` futex traps in active decode) in `dsp/q4_matmul.c` & `dsp/q4_dsp_main.c` |
| **C15** | **`arm5` `seq10` `cos = 0.98734` & `router` `9.3×` slowdown (`47 → 435 ms`)** | Lowering `q4_linear_try_hmx_fp16` to `batch_k >= 8` routed `BF16` `256×2048` router through FP16 HMX (`10→32` pad + borderline top-8 expert flips!) | Raised FP16 HMX gate to `batch_k >= 24 && rows >= 512` (exact `qf32` HVX always on `router`!) and INT8 HMX to `batch_k >= 16 && rows >= 256` -> restores `cos = 1.0` on `seq10` |
| **C16** | **`MOE_WAIT` `900 ms` watchdog (`rc = -13`) under Android screen-off battery Doze** | `chunk = 32` prefill tripped `900 ms` `MOE_WAIT` when backgrounded CPU/UFS slowed during screen-off Doze | Raised `MOE_WAIT` timeout **`900 → 4,000 ms`** (`0` `rc=-13` across full `arm8` screen-off battery showdown!) and avoided dividing full `prompt_tokens` by abort time on error |
| **C17** | **`hybrid-cpu` `tok1` `rollback_exact = false` (`max = 0.194878`) & `q8_dn_has_signs` splice flag** | `tier2_neon.c` used `vcvtnq` (half-to-even) vs DSP round-half-away-from-zero + atomic work-steal for `n_jobs > 6`; spliced `Q8_G64` outlier `down_proj` inside `FNT-i8` experts needed explicit per-matrix Rademacher sign tracking (`q8_dn_has_signs`) | Switched NEON to `vcvtaq_s32_f32` + `[-127,127]` clamp & deterministic ascending reduction (`rb = 0.0`); tracked `q8_dn_has_signs` explicitly during v3 assembly (`0`-ULP exact) |
| **C18** | **`NG-PERF-TRIO-K1`: Adreno `840v2` OpenCL `--tier2-mode trio` CCC REJECT (`−23.1%` at `K=1`)** | Exact parity passed first try (`cos = 0.9999768`, `8/8` ION zero-copy, `fallback = 0`), but `280–465` per-layer OpenCL RTTs + NoC contention slowed `K=1` (`2.63` vs `3.42 w`) and `pp=16` (`−10.0%`) | Kept `hybrid-cpu` / `dma40` default (`trio` opt-in); v3 `dma40` is `3.4–4.6×` faster than `hybrid-cpu`/`trio` under Doze. Reserve Adreno for `cl_qcom_recordable_queues` / Vulkan `18 MB` HPM sets |

*Bonus Qwen4 math gotchas verified (`NG-ARCH-01`, `docs/QWEN4_MATH_SPEC.md`):* Gated DeltaNet output gate is **`sigmoid(z)`** (NOT `silu(z)`!), PLE `conv1d` uses **`dilation = 3, k = 4 → state_len = 9`** (NOT `3`!), GGUF folds `+1` into RMSNorm weights and pre-negates `ssm_a`, and Dec 7 `blk.40.nextn.hnorm` is a **single flat `8192`-dim RMSNorm** (NOT `4×2048`).

---

## Section D — Quantization & Upstream Ecosystem Bugs / Negative Results

### D1. `Harmony v1` Skipped `refit_scales_global_h` on `93.3%` of Trunk + Pooled `H_gu` Multilingual Spike
- **Root Cause:** `ws1_run_harmony.py` called `refit_scales_global_h` only on dense layers and `lm_head`, skipping all **10,240 routed experts (`32.21B` params)**. Pooling `H_gu` across experts caused `W4_max`'s **`5.9×` `multilingual` KLD spike** (`0.11214` vs `code 0.01902`, `4/5` sure flips).
- **Verified v2 3-Layer Pilot Fixes (`hw_quant/out_v2/v2_pilot_report.json`):** Batched expert `globalH` (`+0.05..+0.10 dB`), `down_proj` `CD2 + globalH` (`+0.22..+0.36 dB`), EB-shrunk (`k = 4096`) per-expert `H_gu^(e)` (`+0.394 dB` all / `+0.326 dB` multilingual), and `QEP` cross-layer compensation (`+0.82..+1.10 dB`) — zero `.q4rm` ABI change!

### D2. Hugging Face Grouped vs GGUF Tiled V-Head Order (`gostar77` Grams)
- **Trap:** Pre-computed `gostar77` Hessian/Gram matrices follow Hugging Face grouped V-head layout, which differs from GGUF tiled ordering on GDN/QSA projections. Applying un-permuted Grams misaligns GPTQ Cholesky error compensation; our packer/quantizer explicitly aligns head permutation before Cholesky.

### D3. `NG-QUANT-06`: Naive `diag` / `blk64` Post-GPTQ Scale Refit Regresses `−0.31` to `−4.93 dB`
- **Evidence:** Refitting scales per group independently breaks cross-group GPTQ error compensation (`blk.0.ssm_out W4: 32.10 → 27.69 dB`).
- **Fix:** Simultaneous full-correlated **`globalH`** solve `(U^T H U) s = U^T H w` with per-row zero-regression guard (wins `12/12`, `+0.06..+0.27 dB`, `0 B / 0 ops`).

### D4. `MagR`, Expert `FWHT_SIGNS` & `gate_up` CD Regressed Post-`FWHT-64` (Dropped in v2)
- In the 3-layer real-weight ablation (`hw_quant/out_v2/v2_pilot_report.json`), `MagR` preprocessing, extra per-expert `FWHT_SIGNS`, and `gate_up` coordinate descent gave negative or negligible gain once `FWHT-64` had already Gaussianized activations — cleanly dropped rather than adding complexity.

### D5. `DFloat11` Entropy Coding NO-GO (`4.6–7.8%` Hard Ceiling)
- Measured post-`FWHT-64` symbol Shannon entropies (`~7.62/8`, `3.687/4`, `2.783/3`, `1.908/2` bits) cap lossless Huffman savings at **`4.6–7.8%`** — far too small to pay live decode overhead on LPDDR5X (`docs/research/CO_DESIGNED_QUANT_FORMATS_2026.md`). *(Only viable as an offline flash-size option for `engram_bf16.q4e`.)*

### D6. `BF16-RTN` / Naive `INT8` on GDN State `S` Banned
- Rounding bias on recurrent linear-attention states drives **thinking-length explosion** (`Lost in Rounding`, `arXiv:2611.12127`). Entire 30-layer Qwen4 `S` state is only **`60 MiB` in exact FP32** — kept strictly FP32 in Harmony.

### D7. Blanket 2-Bit Routed Experts (`B_safe` / `Profile C`) Quality Failure (`NG-HW-10`)
- All-`W2_G64` `Profile C` still required `10.19 GB` trunk at `3.41×` MSE vs `W3_G64` (early-stopped before training). `B_safe` (`13.66 GB`) measured **`0.29768` KLD** (`2.5×` over the `≤ 0.12` gate) — retained only as speed reference and dropped in v2. Also `FP6-E2M3` (`32.04 dB`) lost to uniform mid-riser `W6_G64` (`32.61–32.94 dB`, `NG-HW-11`).

### D8. Uncentered `K8V4` Value Channels & `lm_head` Shortlist Top-1024 Recall
- Centering QSA `V` channels via 20 KiB `kv_v_center.f32` removes persistent DC channel bias prior to 4-bit quantization.
- Real `n = 512` `x_final` audit of 1-bit `W1_SIGN` `lm_head` shortlist measured `top-1024 R@1 = 96.48%` (`< 99%` lossless bar), `top-2048 = 98.05%`, `top-4096 = 98.44%` → restricted strictly to **opt-in draft heads (`K ≥ 2048`)**, never target verification!

### D9. 7 Upstream Bugs Patched in `sybil-solutions/inference-optimisation-skill` (`MIT`)
Audited all `34` PRs + `6` issues in [`docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md`](docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md) and applied all 7 fixes in `.agents/skills/inference-optimisation/`:
1. **`ceiling.py` (`#3/#4/#13/#31/#36`):** Stray `* n` produced `n²` overcount (`B390 c4: 567` vs `141.7`) *partially cancelled* by double-counting shared draft weights `* n` — both must be fixed **atomically**.
2. **`bench.py` (`#9`):** Missing `MIN_DECODE_WINDOW = 50 ms` allowed fake **`863,388 tok/s`** single-chunk SSE outputs; whitespace `looping()` missed single-char collapses like **`!!!!!!!!!!!!!!!!`** (`degenerate()`: `distinct ≤ 2` or dominant char `≥ 85%`).
3. **A/A noise floor (`#11`):** Raw `"Cand > max(C1, C2)"` yielded **`35%` (`15/43`) false positives** on A/A runs; patched to require `Cand > max(C1, C2) × (1 + max(aa_floor, 2.0%))`.
4. **Natural stops & needles (`#28/#37`):** Measure natural `finish_reason == "stop"` without `max_tokens` cap, match needles in **final `content` only** (excluding `<think>`), propagate non-zero exit codes.
5. **`mem.sh` (`#4/#30`):** Fixed `1,024×` `drm-resident-*` B/KiB/MiB unit bug + added Android `VmRSS + DMA-BUF` mode.
6. **`on_ac()` (`#26`):** Wireless mouse battery (`scope = Device`) voided 30 min of runs — filtered to mains/system batteries.
7. **`queue.sh` (`#4/#5/#15`):** Fixed `C1` log overwrite via unique `run_id`, added portable `mkdir` lock fallback & strict LF endings.

### D10. Cross-Engine Qwen4 Audit (`B1–B11`) & `3090-USB` Measurement Traps
- All 11 cross-engine Qwen4 bugs (`B1` flat `8192` `hnorm`, `B2` `block-input` taps, `B3` DFlash2 short-block conv `L < 8`, `B4` sparse QSA `-inf` empty tile `NaN` & `n_pools % 32 != 0`, `B5` GDN replay ordering, `B6` spec decode EOS scan `0..n_accepted`, `B7` batch-split invariance, `B8` `--think off` amnesia -> default `low` + `--thinking-budget` + `--presence-penalty`, `B9` unpacked `ple_conv1d` + `k_idx` budget, `B10` isolated FP16 DFlash2 KV ring, `B11` checkpoint sampler PRNG `s[0..3]` save/restore) are documented in [`docs/research/HARMONY_V2_MASTER_SYNTHESIS.md`](docs/research/HARMONY_V2_MASTER_SYNTHESIS.md) §4 and wired into Stage-4.
- From [`docs/research/SYBIL_QWEN4_3090_USB_2026.md`](docs/research/SYBIL_QWEN4_3090_USB_2026.md): always check `-v dsp_prof` against unprofiled wall-clock (event profiling caused a `467` vs `1,451 tok/s` illusion in upstream exp `#61`!), cap `--mtp-window 4096` (avoids `6–8`-tok catch-up loops, `+44–49%` pp8k/32k), and enforce strict `-MMD -MP` header dependency tracking (avoids silent stale-struct rebuilds).

### D11. `NG-QUANT-07`: Dual-GPU PyTorch `MAGMA` Thread Race & Verbatim `FNT` Pilot Override
- **Dual-GPU MAGMA race:** Concurrent multi-threaded PyTorch `MAGMA` linear-algebra calls across dual V100 GPUs triggered a non-deterministic race at `L05` during Harmony Quant v2. Fixed via `torch.backends.cuda.preferred_linalg_library("cusolver")` + a `LINALG_LOCK` mutex and per-layer checkpoints (`91.8 min` clean completion).
- **A100 real-tensor `FNT-i8` pilot override (`hw_quant/v3/v3_pilot_report_a100.json`):** The pilot script's automated `decision` field emitted `"NO_GO_STAY_V2"` solely because raw `+1.458 dB` (`20.110 dB` at `3.03125 bpw`) missed `+1.500 dB` vs `W3_G64` (`18.652 dB` at `3.25000 bpw`) by `0.042 dB` despite being `0.21875 bpw` smaller (**`~+2.73 dB` equal-bpw** and **`100.62%` retention vs verbatim FP16 `fnt_c2w16`!**). Full 40-layer A100 evaluation confirmed **`V3_max_17g` `KLD = 0.05445` (`−16.0%` vs `W4_max_v2`)** and **`V3_iq_13g` `KLD = 0.11105` (`−21.2%` vs `A_iq_v2`, PASS `≤ 0.12`)**.
