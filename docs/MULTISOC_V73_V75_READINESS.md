<!--
  Copyright (c) 2026 Harmony Contributors
  SPDX-License-Identifier: Apache-2.0
-->
# Multi-SoC FastRPC VA Ledger & Hexagon `v73` / `v75` / `v79` Readiness Audit

> **Rule-0 Verification Scope:** Every toolchain path, library archive, compiler flag, simulator result, and per-file compilation outcome below was observed verbatim inside `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` (`HEXAGON_SDK 6.7.0.0`, `QuIC LLVM Hexagon Clang 21.0.04`). Live physical `SM8550` (`v73`) / `SM8650` (`v75`) / `SM8750` (`v79`) silicon execution is explicitly **not verified** in this PR and remains gated by physical-device soak testing before relaxing `q4_arch_is_supported_npu()`.

---

## 1. Deterministic Arch-Aware FastRPC VA Ledger (`include/q4_fastrpc_va_ledger.h`, `src/q4_fastrpc_va_ledger.c`)

### 1.1 Qualcomm FastRPC Session Poisoning Rule
On Qualcomm CDSP FastRPC, a **single failed `fastrpc_mmap()`** permanently poisons the active FastRPC session even after `fastrpc_munmap()` + `rpcmem_free()`. Therefore, runtime slab allocation must **never** probe-to-OOM.

`q4_fastrpc_va_ledger_t` enforces deterministic pre-map admission (`q4_va_ledger_can_map()`) before `fastrpc_mmap()` is invoked:
- Checks architecture support, permanent session-poison latch, zero-size / integer-overflow bounds, `EXT_VA40` capability, arch-specific single-slab limit, hardware 64-slot table limit, duplicate active `dmabuf_fd`, 32-bit VA ceiling, optional expert-pool sub-cap, and 40-bit VA ceiling.
- If an unexpected kernel/SMMU `fastrpc_mmap()` error still occurs, `q4_va_ledger_mark_poisoned()` permanently latches the session so all subsequent map requests fail closed (`Q4_VA_DENY_SESSION_POISONED`).
- In `src/fastrpc_bridge.c` (`load_segment_into_t1`), `arch < 79` (`strict_pre_split_segments = true`) deterministically pre-splits multi-tensor segments along tensor boundaries into `<= 128 MiB` slabs **before** calling `fastrpc_mmap()`, eliminating probe-to-fail fallback on 32-bit `v73`/`v75`.

### 1.2 Per-Architecture FastRPC VA Policy Matrix

| Hexagon Arch | Target SoCs (8 GB / 12 GB Base) | VA Bits | `EXT_VA40` (`dma40` `desc_type=10`) | Tier-1 Expert Slab Schedule | Max Single Slab (T1 / T2) | 32-Bit VA Hard Ceiling | Default Safe Budget / Expert VMEM Cap | Special ISA / ABI Notes |
|---|---|---:|---|---|---|---|---|---|
| **`v73`** (`0x8073`) | Snapdragon 8 Gen 2 (`SM8550`), 8s Gen 3 (`SM8635`), 7+ Gen 3 (`SM7675`) | `32` | `false` | `{128 MiB, 64 MiB}` | `128 MiB` / `128 MiB` | **`3,968 MiB` (`3.875 GiB`, `31 × 128 MiB`)** | `3,968 MiB` ceiling / **`2,304 MiB`** (`18 × 128 MiB`) expert cap | Legacy `HAP_mmap` (`< 2 GiB`/map), 16-bit 2D uDMA (`desc_type=0`), 5-tier anti-Belady VMEM |
| **`v75`** (`0x8075`) | Snapdragon 8 Gen 3 (`SM8650`), 8s Gen 4 (`SM8735`) | `32` | `false` | `{128 MiB, 64 MiB}` | `128 MiB` / `128 MiB` | **`3,968 MiB` (`3.875 GiB`, `31 × 128 MiB`)** | `3,968 MiB` ceiling / **`2,560 MiB`** (`20 × 128 MiB`) expert cap | `HAP_mmap2`, 24-bit 2D uDMA, 5-tier anti-Belady VMEM |
| **`v79`** (`0x8079`) | Snapdragon 8 Elite (`SM8750`) | `32` | `false` | `{256 MiB, 128 MiB, 64 MiB}` | `512 MiB` / `512 MiB` | `3,584 MiB` (`3.50 GiB`) | `3,520 MiB` (`3.50 GiB - 64 MiB` guard) | Preserves existing Harmony `v79` Tier-1 + `hybrid-cpu` Tier-2 layout |
| **`v81`** (`0x8081`) | Snapdragon 8 Elite Gen 5 (`SM8850`), 8 Gen 5 (`SM8845`) | `40` | **`true`** | `{256 MiB, 128 MiB, 64 MiB}` | `512 MiB` / `1,024 MiB` | `3,584 MiB` (`3.50 GiB`) | `3,520 MiB` T1 + up to `16 GiB` `VA40` (`dma40`) | Preserves verified SM8850 `dma40` flagship layout (`8 MiB` VTCM) |
| **`v85`** (`0x8085`) | Snapdragon 8 Elite Gen 6 / Extreme (`SM8950`, `SM8975`) | `40+` | **`true`** | `{256 MiB, 128 MiB, 64 MiB}` | `512 MiB` / `1,024 MiB` | `3,584 MiB` (`3.50 GiB`) | `3,520 MiB` T1 + up to `16 GiB` `VA40` (`dma40`) | Forward-compatible (`12 MiB` VTCM) |

### 1.3 Static Slab Packing Recovery (`128 MiB` vs `512 MiB`-Class on `arch < 79`)
Under the `3,968 MiB` (`3.875 GiB`) 32-bit VA ceiling (`128 MiB` below the `4,096 MiB` wrap limit, `64` hardware FastRPC mapping slots):
- **`128 MiB` static slabs:** `31 × 128 MiB = 3,968 MiB` (`0 B` stranded, `48.44%` of the 64-slot hardware limit).
- **`512 MiB` slabs:** `7 × 512 MiB = 3,584 MiB` (`3.50 GiB`, `384 MiB` stranded) -> **`+384 MiB` recovered**.
- **Legacy `499.28 MiB` (`523,535,974 B`) aligned slabs:** `7 × 499.28 MiB = 3,495 MiB` -> **`+473.0 MiB` recovered**.

---

## 2. 5-Tier O(1) MRU Anti-Belady VMEM Eviction Policy (`q4_vmem_policy_t`)

Designed for 32-bit `v73`/`v75`/`v79` and tight 8 GB expert residency, using intrusive doubly-linked per-tier lists and an open-addressing hash map (zero `malloc`, strictly O(1) lookup/touch/evict):

| Eviction Order | Tier | Slab Class | Order | Purpose |
|---:|---|---|---|---|
| **1st** | `Tier 0` (`Q4_VMEM_TIER_CYCLIC_MRU`) | Mature cyclic medium slabs `[32 MiB, 384 MiB)` | **MRU (head)** | Breaks 40-layer Belady `0.0%` LRU thrash (`C / W` MRU / `>= (C - 1) / W` 5-Tier hits: e.g., `75.00%` MRU / `72.22%` 5-Tier vs `0.00%` LRU at `W=24, C=18`) |
| **2nd** | `Tier 1` (`Q4_VMEM_TIER_YOUNG_MEDIUM_LRU`) | Young or non-cyclic medium slabs `[32 MiB, 384 MiB)` | **LRU (tail)** | Shields freshly loaded slabs until maturity; handles non-cyclic one-shot slabs |
| **3rd** | `Tier 2` (`Q4_VMEM_TIER_HOT_MEDIUM_LRU`) | High-hotness medium slabs (`hits >= hot_threshold`) | **LRU (tail)** | Protects Zipfian hot expert slabs across early/late layers (`>= 99%` retention in mixed trace) |
| **4th** | `Tier 3` (`Q4_VMEM_TIER_SMALL_PROT_LRU`) | Small slabs (`< 32 MiB`: KV/GDN/scratch) | **LRU (tail)** | Prevents FastRPC `mmap`/`munmap` syscall storms |
| **5th** | `Tier 4` (`Q4_VMEM_TIER_HUGE_PROT_LRU`) | Huge slabs (`>= 384 MiB`: dense/`lm_head`) | **LRU (tail)** | Prevents 32-bit VA hole fragmentation |
| **Never** | `Detached` (`PINNED` or `ref_count > 0`) | In-flight DSP uDMA slabs / static pins | **Excluded** | Detached from all evictable tiers so `select_victim()` never scans pinned entries |

---

## 3. Verbatim `dsp/` & Toolchain Build Audit (`ghcr.io/snapdragon-toolchain/arm64-android:v0.8`)

### 3.1 Build System Structure
Harmony uses shell build scripts (no `Makefile` or `CMakeLists.txt`):
- LLM cDSP skeleton: `dsp/build_dsp.sh` (currently builds `v81` -> `libq4_dsp_skel.so`, `v79` -> `libq4_dsp_skel_v79.so`, `v85` -> `libq4_dsp_skel_v85.so`).
- Image/OCR cDSP skeleton: `dsp_img/build_img_dsp.sh` (currently builds `v81`, `v79`, `v85`).
- Post-link 4-hazard ELF auditor: `tests/check_asm.py` (`--arch v79|v81|v85`).

### 3.2 Verified SDK `6.7.0.0` / `HEXAGON_Tools 21.0.04` Target Inventory

| Arch | `rtos/qurt/compute<arch>/lib/pic/libqurt.a` | `qurt_hmx_asm.o` & `qurt_user_dma.o` | `Tools/target/hexagon/lib/<arch>/G0/pic/{libgcc.a,libm.a}` | `hexagon-clang -m<arch> -mhvx -mhvx-length=128B -mhmx` | `hexagon-sim --m<arch>` |
|---|---|---|---|---|---|
| **`v73`** | **PRESENT** (`computev73`) | **PRESENT** | **PRESENT** | **PASS** (`e_flags = 0x73, V73`) | **PASS** |
| **`v75`** | **PRESENT** (`computev75`) | **PRESENT** | **PRESENT** | **PASS** (`e_flags = 0x75, V75`) | **PASS** |
| **`v79`** | **PRESENT** (`computev79`) | **PRESENT** | **PRESENT** | **PASS** (`e_flags = 0x79, V79`) | **PASS** |
| **`v81`** | **PRESENT** (`computev81`) | **PRESENT** | **PRESENT** | **PASS** (`e_flags = 0x81, V81`) | **PASS** |
| **`v85`** | **PRESENT** (`computev85`) | **PRESENT** | **PRESENT** | **PASS** (`e_flags = 0x85, V85`) | **PASS** |

All HAP headers (`HAP_power.h`, `HAP_dcvs.h`, `HAP_mem.h`, `remote.h`) are present in `/opt/hexagon/6.7.0.0/incs/`. Zero missing SDK headers or QuRT libraries block `v73`/`v75`.

### 3.3 Exact Per-File `dsp/` Compilation Readiness (`v75` and `v73`)

1. **C Sources (`15 / 15` PASS on both `-mv75` and `-mv73`!):**
   - Initially `14 / 15` C sources compiled cleanly on both `-mv75` and `-mv73` (`q4_dsp_skel.c`, `q4_iq_tables.c`, `q4_dequant_ref.c`, `q4_fitq_ops.c`, `vtcm_mgr.c`, `dma_engine.c`, `q4_dsp_main.c`, `moe_fused.c`, `q4_engine.c`, `spec_draft.c`, `spec_dfly2.c`, `vision_vit.c`, `qsa_attn.c`, `q4_matmul.c`).
   - The **single** C blocker was `dsp/deltanet_hmx.c` (`@dn_pp_hvx_phase3`) invoking the `v79+` intrinsic `Q6_Wsf_vmpyacc_WsfVhfVhf` (`%llvm.hexagon.V6.vmpy.sf.hf.acc.128B`), which failed LLVM ISel on `<v79`.
   - This PR adds an `#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 79)` fallback in `dsp/deltanet_hmx.c` (zero codegen change on `v79`/`v81`/`v85`) and `0x73`/`0x75` `dsp_arch_rev` + `4u` HVX worker defaults in `dsp/q4_dsp_main.c`, bringing C compilation to **`15 / 15` PASS** on both `-mv75` and `-mv73`.
2. **Hand-Scheduled VLIW Assembly (`0 / 5` on `-mv75` and `-mv73` — Remaining Blocker for Full Skel Link):**
   All 5 `.S` files (`dsp/asm/hmx_gemm_v81.S`, `hvx_dequant_iq.S`, `hvx_elem_v81.S`, `hvx_fitq_v81.S`, `hvx_lmhead_w2_v81.S`) fail assembly under `-mv75` and `-mv73` exclusively with `error: invalid instruction packet: HVX resource use violation`:
   - Hexagon `v79+` provides **dual HVX `shift`/FP-add pipes**, whereas Hexagon `v73`/`v75` have a **single HVX `shift` pipe** per packet.
   - Verbatim failing packet patterns observed across the 5 `.S` files:
     - `hmx_gemm_v81.S:1325-1327`: `vsub` + `vsub` + `v4.sf = v4.w` (`(shift)` contention)
     - `hvx_dequant_iq.S:695-696`: dual `vadd.qf32` in one packet (`(shift)` + `(shift)`)
     - `hvx_elem_v81.S` FWHT macro: `{ v8.qf32 = vadd(v0.sf, v1.sf); v9.qf32 = vsub(v0.sf, v1.sf) }` (`(shift)` + `(shift)`)
     - `hvx_fitq_v81.S` unpack macro: `vmpyieo` + `vlsr` + `vlsr` (`(shift)` + `(shift)`)
     - `hvx_lmhead_w2_v81.S:1178-1180`: `vand` + `vcmp.gt` + `vasl` (`(xlane)/(shift)` contention)
3. **Remaining Checklist to Ship Full `libq4_dsp_skel_v75.so` & `libq4_dsp_skel_v73.so` (Follow-Up PR):**
   - Split the dual-`shift` HVX packets in `dsp/asm/*.S` behind `#if __HEXAGON_ARCH__ < 79` (leaving `v79`/`v81`/`v85` packets bit-identical) and pass `check_asm.py --arch v75|v73` (`0` spills/hazards) + `hexagon-sim --mv75|--mv73`.
   - For `v73` (`SM8550`/`SM8635`), verify legacy `HAP_mmap` (`< 2 GiB`/map) and 16-bit 2D uDMA (`desc_type=0`) on physical silicon.
   - Keep `q4_arch_is_supported_npu()` failing closed on `v73`/`v75` until physical silicon 100-turn soak tests pass (preserving `#1316` contract).
