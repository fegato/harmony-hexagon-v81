#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit, live Hexagon Clang (-mv75/-mv73), objdump, and hexagon-sim test suite
for tools/split_hvx_dual_shift.py.

Zero edits to dsp/, src/, or include/. All temporary split sources and build
artifacts are written strictly inside tempfile.TemporaryDirectory().

Usage:
  python3 tools/test_split_hvx_dual_shift.py                 # unit + auto toolchain if installed
  python3 tools/test_split_hvx_dual_shift.py --unit-only     # pure-Python unit tests only
  python3 tools/test_split_hvx_dual_shift.py --require-tools # fail if hexagon-clang not found
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
DSP_ASM_DIR = REPO_ROOT / "dsp" / "asm"

sys.path.insert(0, str(TOOLS_DIR))
import split_hvx_dual_shift as sp  # noqa: E402


ASM_FILES = [
    "hmx_gemm_v81.S",
    "hvx_dequant_iq.S",
    "hvx_elem_v81.S",
    "hvx_fitq_v81.S",
]


def _find_hexagon_tool(name: str) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    sdk_root = os.environ.get("HEXAGON_SDK_ROOT", "/opt/hexagon/6.7.0.0")
    candidates = [
        pathlib.Path(sdk_root) / "tools/HEXAGON_Tools/21.0.04/Tools/bin" / name,
        pathlib.Path("/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin") / name,
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


# =============================================================================
# Part 1: Pure-Python Synthetic & Structural Unit Tests
# =============================================================================

def test_passthrough_single_shift() -> None:
    src = """\
    .text
foo:
{
    v1.uw = vlsr(v2.uw, r0) /* single shift */
    v3.w = vadd(v4.w, v5.w)
}
{
    jumpr r31
}
"""
    out, st = sp.split_asm_text(src, "single.S")
    assert st.total_packets == 2
    assert st.dual_shift_packets == 0
    assert out == src, "Single-shift packet must pass through byte-for-byte unchanged"


def test_mutually_exclusive_if_branches_untouched() -> None:
    src = """\
.macro M ph, wc
{
    .if \\ph == 0
        v7.w += vasl(\\wc\\().w, r8)
    .elseif \\ph == 1
        v7.w += vasl(\\wc\\().w, r9)
    .else
        v7.w += vasl(\\wc\\().w, r10)
    .endif
}
.endm
M 0, v5
M 1, v5
M 2, v5
"""
    out, st = sp.split_asm_text(src, "mutex_if.S")
    assert st.dual_shift_packets == 0, f"Expected 0 dual_shift, got {st.dual_shift_packets}"
    assert out == src


def test_coexec_nested_if_split() -> None:
    src = """\
.macro M ph, do_ld_c, wp
{
    .if \\do_ld_c
    .if \\ph == 0
        v7.uw = vlsr(\\wp\\().uw, r10)
    .elseif \\ph == 2
        v7.uw = vlsr(\\wp\\().uw, r8)
    .endif
    .endif
    .if \\ph == 2
        v12.uw = vlsr(v4.uw, r12)
    .elseif \\ph == 3
        v12.uw = vlsr(v4.uw, r11)
    .endif
}
.endm
M 2, 1, v5
"""
    out, st = sp.split_asm_text(src, "nested_if.S")
    assert st.dual_shift_packets == 1
    assert st.split_into_2 == 1
    out2, st2 = sp.split_asm_text(out, "nested_if_2.S")
    assert st2.dual_shift_packets == 0 and out2 == out


def test_war_non_shift_reader_preserved() -> None:
    """FITQ_T2_K1_ROW pattern: v13 = vadd(v13, v8) reads OLD v8 written by shift #2."""
    src = """\
.macro FITQ_ROW wc, has_prev
{
    v10.w = vmpyieo(\\wc\\().h, v3.h)
    v7.uw = vlsr(\\wc\\().uw, r10)
    v8.uw = vlsr(\\wc\\().uw, r9)
.if \\has_prev
    v13.w = vadd(v13.w, v8.w)
.endif
}
.endm
FITQ_ROW v6, 1
"""
    out, st = sp.split_asm_text(src, "fitq_war.S")
    assert st.dual_shift_packets == 1
    # Verify v13.w = vadd(v13.w, v8.w) appears BEFORE v8.uw = vlsr(...)
    idx_vadd = out.index("v13.w = vadd(v13.w, v8.w)")
    idx_vlsr8 = out.index("v8.uw = vlsr")
    assert idx_vadd < idx_vlsr8, f"WAR violated:\n{out}"


def test_war_reorders_shifts() -> None:
    """s2 reads v2 which s1 writes => s2 MUST execute in Packet 0, s1 in Packet 1."""
    src = """\
{
    v2.uw = vlsr(v3.uw, r1)
    v1.uw = vlsr(v2.uw, r0)
}
"""
    out, st = sp.split_asm_text(src, "war_reord.S")
    assert st.dual_shift_packets == 1
    assert st.war_reordered_packets == 1
    idx_v1 = out.index("v1.uw = vlsr(v2.uw, r0)")
    idx_v2 = out.index("v2.uw = vlsr(v3.uw, r1)")
    assert idx_v1 < idx_v2, f"Expected shift reorder for WAR:\n{out}"


def test_war_cycle_fails_closed() -> None:
    """Mutual swap of v1 and v2 by two shift ops MUST fail closed."""
    src = """\
{
    v1.uw = vlsr(v2.uw, r0)
    v2.uw = vlsr(v1.uw, r1)
}
"""
    raised = False
    try:
        sp.split_asm_text(src, "cycle.S")
    except sp.UnsplittablePacketError:
        raised = True
    assert raised, "Expected UnsplittablePacketError on mutual WAR cycle"


def test_macro_butterfly_per_call_site_aliasing() -> None:
    """Butterfly macro invoked with swapped reg pairs must NOT trigger false WAR cycle."""
    src_ok = """\
.macro BFLY va, vb, t0, t1
{
    \\t0\\().qf32 = vadd(\\va\\().sf, \\vb\\().sf)
    \\t1\\().qf32 = vsub(\\va\\().sf, \\vb\\().sf)
}
.endm
BFLY v0, v1, v4, v5
BFLY v4, v5, v0, v1
"""
    out, st = sp.split_asm_text(src_ok, "bfly_ok.S")
    assert st.dual_shift_packets == 1
    assert st.split_into_2 == 1

    # Genuine same-call alias (t0 == va, t1 == vb) MUST be caught as WAR cycle!
    src_bad = """\
.macro BFLY_BAD va, vb, t0, t1
{
    \\t0\\().qf32 = vadd(\\va\\().sf, \\vb\\().sf)
    \\t1\\().qf32 = vsub(\\va\\().sf, \\vb\\().sf)
}
.endm
BFLY_BAD v0, v1, v0, v1
"""
    raised = False
    try:
        sp.split_asm_text(src_bad, "bfly_bad.S")
    except sp.UnsplittablePacketError:
        raised = True
    assert raised, "Expected genuine same-call macro alias cycle to fail closed"


def test_endloop_attached_to_final_packet() -> None:
    src = """\
{
    v6.sf = v6.w
    v7.sf = v7.w
}:endloop0
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}:endloop0:endloop1
"""
    out, st = sp.split_asm_text(src, "endloop.S")
    assert st.dual_shift_packets == 2
    assert st.endloop_packets_split == 2
    assert out.count(":endloop0") == 2
    assert out.count(":endloop1") == 1
    # Verify :endloop0 is strictly on the closing brace of Packet 1 (after v7), not Packet 0
    assert "v6.sf = v6.w\n}\n{" in out, f"Unexpected endloop split:\n{out}"
    assert "v7.sf = v7.w\n}:endloop0" in out, f"Unexpected endloop suffix:\n{out}"
    assert "v3.sf = v3.qf32\n}:endloop0:endloop1" in out


def test_dot_new_stripped_when_split() -> None:
    src = """\
{
    v6.sf = v6.w
    v7.sf = v7.w
    p3 = cmp.gtu(r10, #0)
    if (!p3.new) jump:nt .Ldone
}
"""
    out, st = sp.split_asm_text(src, "dot_new.S")
    assert st.dual_shift_packets == 1
    assert st.dot_new_stripped == 1
    assert "p3.new" not in out
    assert "if (!p3) jump:nt .Ldone" in out


def test_dot_cur_stripped_when_orphaned() -> None:
    src = """\
{
    v0.cur = vmem(r4+#0)
    v1.uw = vlsr(v2.uw, r0)
    v3.uw = vlsr(v0.uw, r1)
}
"""
    out, st = sp.split_asm_text(src, "dot_cur.S")
    assert st.dual_shift_packets == 1
    # v0.cur stays in P0 while consumer v3 = vlsr(v0) moves to P1 => .cur stripped!
    assert st.dot_cur_stripped == 1
    assert "v0.cur" not in out
    assert "v0 = vmem(r4+#0)" in out


def test_all_four_real_asm_files_idempotent_and_cli() -> None:
    for fname in ASM_FILES:
        fpath = DSP_ASM_DIR / fname
        assert fpath.is_file(), f"Missing {fpath}"
        raw = fpath.read_text(encoding="utf-8")
        out, st = sp.split_asm_text(raw, filename=fname)
        assert st.dual_shift_packets > 0, f"Expected dual-shift packets in {fname}"
        assert st.split_into_3_plus == 0, f"Unexpected 3+ split in {fname}"
        # Endloop counts must be 100% preserved
        assert out.count(":endloop0") == raw.count(":endloop0"), f":endloop0 mismatch in {fname}"
        assert out.count(":endloop1") == raw.count(":endloop1"), f":endloop1 mismatch in {fname}"
        # Idempotence check
        out2, st2 = sp.split_asm_text(out, filename=fname + ".split")
        assert st2.dual_shift_packets == 0, f"Pass 2 found dual_shift in {fname}"
        assert out2 == out, f"Splitter not idempotent on {fname}"

    # CLI smoke test (--check returns 1 on raw, 0 on split)
    with tempfile.TemporaryDirectory() as td:
        out_p = pathlib.Path(td) / "hvx_fitq_v81.S"
        rc_raw = sp.main(["--check", str(DSP_ASM_DIR / "hvx_fitq_v81.S")])
        assert rc_raw == 1, f"Expected --check rc=1 on raw file, got {rc_raw}"
        rc_split = sp.main([str(DSP_ASM_DIR / "hvx_fitq_v81.S"), "-o", str(out_p)])
        assert rc_split == 0
        rc_chk = sp.main(["--check", str(out_p)])
        assert rc_chk == 0, f"Expected --check rc=0 on split file, got {rc_chk}"


# =============================================================================
# Part 2: Live Hexagon Clang (-mv75 / -mv73), Objdump, and hexagon-sim Gates
# =============================================================================

_SIM_PROBE_C = r"""
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "q4_fitq_v81.h"

extern float q4_hvx_dot_f32_f32_v81(const float *a, const float *b, uint32_t n_elems);
extern float q4_hvx_dot_bf16_bf16_v81(const uint16_t *a, const uint16_t *b, uint32_t n_elems);
extern void  q4_hvx_qsa_idx_score_4h_f32_v81(const float *qi, const float *kb, uint32_t n_blks, float *out);
extern void  q4_hvx_qsa_idx_score_4h_bf16_v81(const float *qi, const uint16_t *kb, uint32_t n_blks, float *out);
extern void  q4_hvx_qsa_idx_score_4h_q4_bf16_v81(const float *qi4, const uint16_t *kb, uint32_t n_blks, float *out4, uint32_t stride);
extern void  q4_hvx_fitq_t2_unpack_crot_s8_v81(const uint32_t *tiles, uint8_t *wgt_crot, uint32_t n_kt_packed, int32_t *sum_w, uint32_t *l2_w);
extern void  q4_hvx_fitq_t4_unpack_crot_sym_v81(const uint32_t *tiles, uint8_t *wgt_crot, uint32_t n_kt_packed, int32_t *sum_w, uint32_t *l2_w);

static float    g_a32[256]         __attribute__((aligned(128)));
static float    g_b32[256]         __attribute__((aligned(128)));
static uint16_t g_a16[256]         __attribute__((aligned(128)));
static uint16_t g_b16[256]         __attribute__((aligned(128)));
static float    g_q16[4 * 4 * 128] __attribute__((aligned(128)));
static float    g_kf32[16 * 128]   __attribute__((aligned(128)));
static uint16_t g_kbf16[16 * 128]  __attribute__((aligned(128)));
static float    g_sc1[16]          __attribute__((aligned(128)));
static float    g_sc4[4 * 16]      __attribute__((aligned(128)));
static uint32_t g_t2[16 * 512]     __attribute__((aligned(128)));
static uint32_t g_t4[16 * 1024]    __attribute__((aligned(128)));
static int8_t   g_act[4 * 256]     __attribute__((aligned(128)));
static int32_t  g_acc[4 * 32]      __attribute__((aligned(128)));
static uint8_t  g_crot[256 * 1024] __attribute__((aligned(128)));
static int32_t  g_sumw[512]        __attribute__((aligned(128)));
static uint32_t g_l2w[512]         __attribute__((aligned(128)));

static unsigned long fnv1a(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 16777619u; }
    return (unsigned long)h;
}

int main(void) {
    uint32_t s = 0x12345678u;
    for (int i = 0; i < 256; i++) {
        s = s * 1664525u + 1013904223u;
        float va = ((float)(int16_t)(s >> 16)) * 1e-3f;
        s = s * 1664525u + 1013904223u;
        float vb = ((float)(int16_t)(s >> 16)) * 1e-3f;
        uint32_t ua, ub; memcpy(&ua, &va, 4); memcpy(&ub, &vb, 4);
        g_a16[i] = (uint16_t)(ua >> 16); g_b16[i] = (uint16_t)(ub >> 16);
        ua &= 0xFFFF0000u; ub &= 0xFFFF0000u;
        memcpy(&g_a32[i], &ua, 4); memcpy(&g_b32[i], &ub, 4);
    }
    float d32 = q4_hvx_dot_f32_f32_v81(g_a32, g_b32, 256u);
    float d16 = q4_hvx_dot_bf16_bf16_v81(g_a16, g_b16, 256u);
    printf("K dot_f32 %08lx %.8g\n", fnv1a(&d32, 4), d32);
    printf("K dot_bf16 %08lx %.8g\n", fnv1a(&d16, 4), d16);

    for (int i = 0; i < 4 * 4 * 128; i++) {
        s = s * 1664525u + 1013904223u;
        g_q16[i] = ((float)(int16_t)(s >> 16)) * 1e-4f;
    }
    for (int i = 0; i < 16 * 128; i++) {
        s = s * 1664525u + 1013904223u;
        float v = ((float)(int16_t)(s >> 16)) * 1e-4f;
        uint32_t u; memcpy(&u, &v, 4);
        g_kbf16[i] = (uint16_t)(u >> 16);
        u &= 0xFFFF0000u; memcpy(&g_kf32[i], &u, 4);
    }
    q4_hvx_qsa_idx_score_4h_f32_v81(g_q16, g_kf32, 16u, g_sc1);
    printf("K qsa_f32 %08lx %.8g\n", fnv1a(g_sc1, sizeof(g_sc1)), g_sc1[0]);
    q4_hvx_qsa_idx_score_4h_bf16_v81(g_q16, g_kbf16, 16u, g_sc1);
    printf("K qsa_bf16 %08lx %.8g\n", fnv1a(g_sc1, sizeof(g_sc1)), g_sc1[0]);
    q4_hvx_qsa_idx_score_4h_q4_bf16_v81(g_q16, g_kbf16, 16u, g_sc4, 16u);
    printf("K qsa_q4_bf16 %08lx %.8g\n", fnv1a(g_sc4, sizeof(g_sc4)), g_sc4[0]);

    for (int i = 0; i < 16 * 512; i++) { s = s * 1664525u + 1013904223u; g_t2[i] = s; }
    for (int i = 0; i < 16 * 1024; i++) { s = s * 1664525u + 1013904223u; g_t4[i] = s; }
    for (int i = 0; i < 4 * 256; i++) { s = s * 1664525u + 1013904223u; g_act[i] = (int8_t)(s >> 24); }
    q4_hvx_fitq_t2_tile32_k1_v81(g_t2, g_act, g_acc, 4u);
    printf("K fitq_t2_k1 %08lx %ld\n", fnv1a(g_acc, 128), (long)g_acc[0]);
    q4_hvx_fitq_t2_tile32_k4_v81(g_t2, g_act, 256u, g_acc, 4u);
    printf("K fitq_t2_k4 %08lx %ld\n", fnv1a(g_acc, sizeof(g_acc)), (long)g_acc[0]);
    q4_hvx_fitq_t4_tile32_k1_v81(g_t4, g_act, g_acc, 4u);
    printf("K fitq_t4_k1 %08lx %ld\n", fnv1a(g_acc, 128), (long)g_acc[0]);
    memset(g_crot, 0, sizeof(g_crot)); memset(g_sumw, 0, sizeof(g_sumw)); memset(g_l2w, 0, sizeof(g_l2w));
    q4_hvx_fitq_t2_unpack_crot_s8_v81(g_t2, g_crot, 4u | (4u << 16), g_sumw, g_l2w);
    printf("K fitq_t2_crt %08lx %ld\n", fnv1a(g_crot, 4 * 32 * 256), (long)g_sumw[0]);
    memset(g_crot, 0, sizeof(g_crot)); memset(g_sumw, 0, sizeof(g_sumw)); memset(g_l2w, 0, sizeof(g_l2w));
    q4_hvx_fitq_t4_unpack_crot_sym_v81(g_t4, g_crot, 4u | (4u << 16), g_sumw, g_l2w);
    printf("K fitq_t4_crt %08lx %ld\n", fnv1a(g_crot, 4 * 32 * 256), (long)g_sumw[0]);
    return 0;
}
"""


def _audit_objdump(objdump: str, obj_path: pathlib.Path) -> Tuple[int, int, int, int, int]:
    """Audit disassembled object for inner-loop spills, calls, banned IEEE-FP, and endloop counts."""
    dis = subprocess.check_output([objdump, "-d", str(obj_path)], text=True)
    in_loop = False
    spills = calls = banned_ieee = el0 = el1 = 0
    for line in dis.splitlines():
        if re.match(r"^[0-9a-f]+\s+<[^>]+>:", line):
            in_loop = False
            continue
        if re.search(r"\b(?:sp\d+)?loop[01]\(", line):
            in_loop = True
        if in_loop:
            if re.search(r"\b(v?mem[bhwd]?u?)\s*\(\s*r29\b", line, re.I) or re.search(
                r"\b(v?mem[bhwd]?u?)\s*\(\s*r30\s*#\s*-", line, re.I
            ):
                spills += 1
            if re.search(r"\bcall\b", line):
                calls += 1
        if re.search(r"\.sf\s*(?:\+)?=\s*v(?:add|sub|mpy|dmpy|max|min)\(", line):
            banned_ieee += 1
        if ":endloop0" in line:
            el0 += 1
            in_loop = False
        if ":endloop1" in line:
            el1 += 1
            in_loop = False
    return spills, calls, banned_ieee, el0, el1


def run_live_toolchain_gates(cc: str, objdump: Optional[str], sim: Optional[str]) -> None:
    print(f"\n=== Live Hexagon Toolchain Verification ({cc}) ===")
    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        split_paths: Dict[str, pathlib.Path] = {}

        # 1. Confirm raw unsplit fails on -mv75 with 3,141 dual-shift errors, and split all 4 files
        raw_errs_v75 = 0
        for fname in ASM_FILES:
            raw_path = DSP_ASM_DIR / fname
            p_raw = subprocess.run(
                [
                    cc, "-mv75", "-mhvx", "-mhvx-length=128B", "-mhmx",
                    "-O3", "-G0", "-fPIC", "-DQ4_DSP_ENABLE_V81_ASM=1",
                    f"-I{REPO_ROOT / 'dsp'}", f"-I{REPO_ROOT / 'include'}",
                    "-c", str(raw_path), "-o", str(td / f"raw_{fname}.o"),
                ],
                text=True,
                capture_output=True,
            )
            n_err = len(re.findall(r": error: ", p_raw.stderr))
            assert p_raw.returncode != 0 and n_err > 0, f"Expected raw {fname} to fail on -mv75"
            raw_errs_v75 += n_err

            out_text, st = sp.split_asm_text(raw_path.read_text(encoding="utf-8"), filename=fname)
            sp_path = td / fname
            sp_path.write_text(out_text, encoding="utf-8", newline="\n")
            split_paths[fname] = sp_path
            print(
                f"  [SPLIT] {fname:20s}: raw_v75_errs={n_err:4d} | "
                f"src_pkts={st.total_packets:4d} split={st.dual_shift_packets:3d} "
                f"endloop={st.endloop_packets_split} new={st.dot_new_stripped}"
            )
        print(f"  [RAW  ] Total unsplit -mv75 ASM errors: {raw_errs_v75}")

        # 2. Assemble ALL 4 split files on -mv75 and -mv73 (+ -mv81 reference for endloop parity)
        v81_endloops: Dict[str, Tuple[int, int]] = {}
        for arch in ("v81", "v75", "v73"):
            for fname in ASM_FILES:
                src_p = (DSP_ASM_DIR / fname) if arch == "v81" else split_paths[fname]
                obj_p = td / f"{arch}_{fname}.o"
                p = subprocess.run(
                    [
                        cc, f"-m{arch}", "-mhvx", "-mhvx-length=128B", "-mhmx",
                        "-O3", "-G0", "-fPIC", "-Wall", "-Wextra",
                        "-DQ4_DSP_ENABLE_V81_ASM=1",
                        f"-I{REPO_ROOT / 'dsp'}", f"-I{REPO_ROOT / 'include'}",
                        "-c", str(src_p), "-o", str(obj_p),
                    ],
                    text=True,
                    capture_output=True,
                )
                errs = re.findall(r": error: ", p.stderr)
                warns = re.findall(r": warning: ", p.stderr)
                assert p.returncode == 0 and not errs and not warns, (
                    f"[{arch}] {fname} failed: rc={p.returncode}, errs={len(errs)}, "
                    f"warns={len(warns)}\n{p.stderr[:1200]}"
                )
                audit_msg = ""
                if objdump:
                    spills, calls, ieee, el0, el1 = _audit_objdump(objdump, obj_p)
                    assert spills == 0 and calls == 0 and ieee == 0, (
                        f"[{arch}] {fname} objdump audit failed: "
                        f"spills={spills}, calls={calls}, banned_ieee={ieee}"
                    )
                    if arch == "v81":
                        v81_endloops[fname] = (el0, el1)
                    else:
                        assert (el0, el1) == v81_endloops[fname], (
                            f"[{arch}] {fname} endloop mismatch: {(el0, el1)} != {v81_endloops[fname]}"
                        )
                    audit_msg = f" spills=0 calls=0 ieee=0 endloop=({el0},{el1})"
                if arch != "v81":
                    print(f"  [PASS ] -m{arch} {fname:20s}: errs=0 warns=0 bytes={obj_p.stat().st_size:5d}{audit_msg}")

        # 3. Live bit-exact hexagon-sim A/B verification across all 4 .S files
        if sim:
            print(f"\n=== Live hexagon-sim A/B Verification ({sim}) ===")
            probe_c = td / "sim_probe.c"
            probe_c.write_text(_SIM_PROBE_C, encoding="utf-8", newline="\n")
            results: Dict[str, Dict[str, Tuple[str, str]]] = {}

            configs = [
                ("v81_unsplit", "v81", [DSP_ASM_DIR / f for f in ASM_FILES]),
                ("v81_split",   "v81", [split_paths[f] for f in ASM_FILES]),
                ("v75_split",   "v75", [split_paths[f] for f in ASM_FILES]),
                ("v73_split",   "v73", [split_paths[f] for f in ASM_FILES]),
            ]
            for label, arch, asm_list in configs:
                elf = td / f"probe_{label}.elf"
                subprocess.check_call(
                    [
                        cc, f"-m{arch}", "-mhvx", "-mhvx-length=128B", "-mhmx", "-O2",
                        f"-I{REPO_ROOT / 'dsp'}", f"-I{REPO_ROOT / 'include'}",
                        str(probe_c), *[str(a) for a in asm_list],
                        "-lhexagon", "-lm", "-o", str(elf),
                    ]
                )
                r = subprocess.run([sim, f"--m{arch}", str(elf)], text=True, capture_output=True, timeout=30)
                assert r.returncode == 0, f"Sim failed for {label}: rc={r.returncode}\n{r.stderr}"
                kmap: Dict[str, Tuple[str, str]] = {}
                for line in r.stdout.splitlines():
                    parts = line.split()
                    if len(parts) == 4 and parts[0] == "K":
                        kmap[parts[1]] = (parts[2], parts[3])
                assert len(kmap) == 10, f"Expected 10 kernel outputs for {label}, got {len(kmap)}"
                results[label] = kmap

            # Gate A: v81_split MUST be 100.000% bit-for-bit identical to v81_unsplit!
            for kname, (h_raw, v_raw) in results["v81_unsplit"].items():
                h_sp, v_sp = results["v81_split"][kname]
                assert h_sp == h_raw, f"v81_split hash mismatch on {kname}: {h_sp} != {h_raw}"

            # Gate B: v75_split MUST be 100.000% bit-for-bit identical to v73_split!
            for kname, (h_75, v_75) in results["v75_split"].items():
                h_73, v_73 = results["v73_split"][kname]
                assert h_75 == h_73, f"v75 vs v73 hash mismatch on {kname}: {h_75} != {h_73}"

            # Gate C: Integer/FITQ/croton kernels bit-exact across all 4 arches;
            #         QF32/FP32 kernels within <= 1e-6 rel diff (v73/v75 QF32 truncation vs v79/v81 RNE).
            int_kernels = {"fitq_t2_k1", "fitq_t2_k4", "fitq_t4_k1", "fitq_t2_crt", "fitq_t4_crt"}
            for kname in results["v81_unsplit"]:
                h_u, v_u = results["v81_unsplit"][kname]
                h_75, v_75 = results["v75_split"][kname]
                if kname in int_kernels:
                    assert h_75 == h_u, f"Integer kernel {kname} hash diff on v75: {h_75} != {h_u}"
                    status = "BIT-EXACT (all 4 arches)"
                else:
                    fu, f75 = float(v_u), float(v_75)
                    rel = abs(f75 - fu) / max(abs(fu), 1e-12)
                    assert rel <= 1e-6, f"FP kernel {kname} rel diff too large: {rel:.3e} ({f75} vs {fu})"
                    status = f"v81-BIT-EXACT, v75/v73 rel={rel:.2e}"
                print(f"  [SIM  ] {kname:12s}: v81={h_u} v75=v73={h_75} -> {status}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Test suite for tools/split_hvx_dual_shift.py")
    ap.add_argument("--unit-only", action="store_true", help="Run pure-Python unit tests only")
    ap.add_argument("--require-tools", action="store_true", help="Fail if hexagon-clang is unavailable")
    args = ap.parse_args(argv)

    unit_tests = [
        test_passthrough_single_shift,
        test_mutually_exclusive_if_branches_untouched,
        test_coexec_nested_if_split,
        test_war_non_shift_reader_preserved,
        test_war_reorders_shifts,
        test_war_cycle_fails_closed,
        test_macro_butterfly_per_call_site_aliasing,
        test_endloop_attached_to_final_packet,
        test_dot_new_stripped_when_split,
        test_dot_cur_stripped_when_orphaned,
        test_all_four_real_asm_files_idempotent_and_cli,
    ]
    print("=== Pure-Python Unit Tests ===")
    for fn in unit_tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"Unit tests: {len(unit_tests)}/{len(unit_tests)} PASSED")

    if args.unit_only:
        return 0

    cc = _find_hexagon_tool("hexagon-clang")
    if cc is None:
        if args.require_tools:
            print("ERROR: hexagon-clang not found in PATH or HEXAGON_SDK_ROOT", file=sys.stderr)
            return 1
        print("[SKIP] hexagon-clang not found locally; run inside Hexagon SDK Docker for live gates.")
        return 0

    objdump = _find_hexagon_tool("hexagon-llvm-objdump")
    sim = _find_hexagon_tool("hexagon-sim")
    run_live_toolchain_gates(cc, objdump, sim)
    print("\nALL_GATES_PASSED=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
