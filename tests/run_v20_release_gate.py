#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Deterministic Harmony Engine v2.0.0 Automated Release Gate Runner.

Executes all four v2.0.0 release verification pillars without modifying the repo
(Docker container mounts the repository strictly read-only at /work:ro):

  1. DSP Static Audits (Hexagon v81 + v79):
       - Runs tests/check_asm.py --strict-needed --strict-qf32-phi --max-frame-bytes 4096
         on dsp/build/libq4_dsp_skel{,_v79}.so and dsp_img/build/libq4_img_skel{,_v79}.so.
       - Enforces 0 inner-loop spills, 0 banned -mhvx-ieee-fp .sf ops, 0 DT_NEEDED,
         0 qf32 branch-PHI risks, allocframe <= 4096 B, exact e_flags (0x81 / 0x79),
         0 Thread-9 HMX callback HVX usage (hmx_cb_hvx == 0 on ^img_.*hmx.*_cb$),
         and 0 NG-HW-08 l2fetch instructions inside dsp/ hot loops.

  2. Host + Image Host ARM64 ELFs & Vulkan vk_pb_* Guardrails (G1-G4):
       - Pure-Python ELF64 audit of src/build/{q4-npu,libharmony_engine.so} and
         src_img/build/{q4-img,libharmony_image_engine.so}:
         * All PT_LOAD segments 16 KB aligned (p_align == 0x4000).
         * 0 vendor DT_NEEDED & 0 RUNPATH/RPATH on Play Store JNI .so libs and q4-img
           (CLI q4-npu allowlists explicit libcdsprpc.so + NDK libs only).
         * LEGACY_JNI_SIG_DIFF == 0 (all frozen HarmonyNative_* / HarmonyImageNative_*
           + JNI_OnLoad/Unload exports present, zero leaked internal exports).
       - GLSL source + pure-Python SPIR-V 1.6 binary audit of src/shaders/vk_pb_*
         and src/vk_pb_coop_spv.h:
         * G1: 0 StorageBuffer8BitAccess / 8-bit storage caps; 0 unpack8 / pack32([iu]8vec4);
               OpCapability Int8 permitted ONLY on CoopMat INT8 modules (is_coop_i8=1).
         * G2: 0 OpGroupNonUniform(IAdd|FAdd|SMin|UMin|FMin|SMax|UMax|FMax);
               0 subgroupAdd/Max/Min in GLSL; 0 GroupNonUniformRotateKHR on *_xor modules.
         * G4: Every is_coop=1 module compiled without -O/spirv-opt:
               OpCooperativeMatrixMulAddKHR >= 1, OpPhi == 0, OpFunctionCall == 0.

  3. Unit Tests & Hexagon Simulator Aggregation:
       - Runs src/build/test_host_unit and src_img/build/test_img_host_unit inside
         an isolated read-only container namespace (zero host-load timing flakiness).
       - Auto-discovers & runs hw_quant/image/test_*.py and hw_quant/v6/test_*.py
         with PYTHONDONTWRITEBYTECODE=1.
       - Runs & aggregates hexagon-sim v81 + v79 suites (dsp + dsp_img) in parallel.

  4. Strict Repo Hygiene:
       - TRACKED_BINARIES == 0, CRLF == 0, SPDX_MISSING == 0 (v2.0 scope),
         HYGIENE_LEAKS == 0 (tokens, private IPs, local paths, hostnames, serials).

Usage:
  py -3.12 -B tests/run_v20_release_gate.py --selftest
  py -3.12 -B tests/run_v20_release_gate.py --json tests/results/v20_gate.json
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Ensure sibling tests/check_asm.py is importable when invoked from any CWD.
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

DOCKER_IMAGE = "ghcr.io/snapdragon-toolchain/arm64-android:v0.8"
DOCKER_HEXAGON_BIN = "/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin"
WSL_DISTRO = "Ubuntu"

# ---------------------------------------------------------------------------
# Frozen ABI & Guardrail Constants
# ---------------------------------------------------------------------------

ELF_MACHINE_AARCH64 = 183
ELF_TYPE_DYN = 3
PT_LOAD = 1
SHT_DYNAMIC = 6
SHT_DYNSYM = 11
DT_NULL = 0
DT_NEEDED = 1
DT_SONAME = 14
DT_RPATH = 15
DT_RUNPATH = 29
PAGE_ALIGN_16K = 0x4000

NDK_SYSTEM_NEEDED: Set[str] = {
    "libc.so",
    "libm.so",
    "libdl.so",
    "liblog.so",
    "libandroid.so",
}
CLI_Q4_NPU_ALLOWED_NEEDED: Set[str] = NDK_SYSTEM_NEEDED | {"libcdsprpc.so"}

FROZEN_ENGINE_JNI_EXPORTS: Set[str] = {
    "JNI_OnLoad",
    "JNI_OnUnload",
    "Java_com_harmony_qwen4_engine_HarmonyNative_nativeGetTelemetryJson",
    "Java_com_harmony_qwen4_engine_HarmonyNative_nativeIsBusy",
    "Java_com_harmony_qwen4_engine_HarmonyNative_nativeIsRunning",
    "Java_com_harmony_qwen4_engine_HarmonyNative_nativeIsSuspended",
    "Java_com_harmony_qwen4_engine_HarmonyNative_nativeProbeDeviceJson",
    "Java_com_harmony_qwen4_engine_HarmonyNative_nativeProbeNpuFastRpc",
    "Java_com_harmony_qwen4_engine_HarmonyNative_nativeResumeEngine",
    "Java_com_harmony_qwen4_engine_HarmonyNative_nativeSetThermalStatus",
    "Java_com_harmony_qwen4_engine_HarmonyNative_nativeStartServer",
    "Java_com_harmony_qwen4_engine_HarmonyNative_nativeStopServer",
    "Java_com_harmony_qwen4_engine_HarmonyNative_nativeSuspendEngine",
}

FROZEN_IMAGE_JNI_EXPORTS: Set[str] = {
    "JNI_OnLoad",
    "JNI_OnUnload",
    "Java_com_harmony_qwen4_service_HarmonyImageNative_nativeImageCancel",
    "Java_com_harmony_qwen4_service_HarmonyImageNative_nativeImageClose",
    "Java_com_harmony_qwen4_service_HarmonyImageNative_nativeImageGenerate",
    "Java_com_harmony_qwen4_service_HarmonyImageNative_nativeImageOpen",
}

FROZEN_OCR_JNI_EXPORTS: Set[str] = {
    "JNI_OnLoad",
    "JNI_OnUnload",
    "Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeDestroy",
    "Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInit",
    "Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizeLineRgba",
    "Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizePageRgba",
}

# SPIR-V binary specification constants
SPV_MAGIC = 0x07230203
SPV_OP_CAPABILITY = 17
SPV_OP_FUNCTION_CALL = 57
SPV_OP_PHI = 245
SPV_OP_COOP_MULADD_KHR = 4459
SPV_FORBIDDEN_GROUP_OPS: Dict[int, str] = {
    349: "OpGroupNonUniformIAdd",
    350: "OpGroupNonUniformFAdd",
    353: "OpGroupNonUniformSMin",
    354: "OpGroupNonUniformUMin",
    355: "OpGroupNonUniformFMin",
    356: "OpGroupNonUniformSMax",
    357: "OpGroupNonUniformUMax",
    358: "OpGroupNonUniformFMax",
}
SPV_CAP_INT8 = 39
SPV_CAP_STORAGE_BUFFER_8BIT = 4448
SPV_CAP_UNIFORM_STORAGE_8BIT = 4449
SPV_CAP_PUSH_CONSTANT_8BIT = 4450
SPV_CAP_COOP_MATRIX_KHR = 6022
SPV_CAP_GROUP_ROTATE_KHR = 6026
SPV_FORBIDDEN_8BIT_STORAGE_CAPS: Dict[int, str] = {
    SPV_CAP_STORAGE_BUFFER_8BIT: "StorageBuffer8BitAccess",
    SPV_CAP_UNIFORM_STORAGE_8BIT: "UniformAndStorageBuffer8BitAccess",
    SPV_CAP_PUSH_CONSTANT_8BIT: "StoragePushConstant8",
}

RE_GLSL_FORBIDDEN_G12 = re.compile(
    r"\b(unpack8|pack32\s*\(\s*[iu]8vec4|subgroupAdd|subgroupMax|subgroupMin)\s*\("
)
RE_SPV_ARRAY = re.compile(
    r"static\s+const\s+uint32_t\s+(spv_vk_pb_[A-Za-z0-9_]+)\s*\[\s*(\d+)\s*\]\s*=\s*\{([^}]*)\}\s*;",
    re.DOTALL,
)
RE_SPV_COUNT = re.compile(r"#define\s+Q4_VK_PB_SPIRV_COUNT\s+(\d+)u?\b")
RE_IS_COOP_I8_NAME = re.compile(r"(?:^|_)(?:i8|int8)(?:_|$)", re.IGNORECASE)

# DSP disassembly extra audit regexes (Thread-9 HMX CB isolation + NG-HW-08 l2fetch)
RE_DISASM_FUNC = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
RE_IMG_HMX_CB = re.compile(r"^img_.*hmx.*_cb$")
RE_HVX_REG_OR_VMEM = re.compile(r"\b(?:vmemu?|v(?:[12]?[0-9]|3[01])(?::[0-9]+)?|q[0-3])\b")
RE_SYM_ANNOT = re.compile(r"<[^>]*>")
RE_BANNED_SF_OP = re.compile(
    r"\bv\d+(?::\d+)?\.sf\s*[+-]?=\s*v(?:add|sub|mpy|dmpy|max|min|mpa|rmpy|fmpy|fma)\s*\(",
    re.IGNORECASE,
)
RE_LOOP_START = re.compile(r"\b(?:sp[123])?loop[01]\s*\(", re.IGNORECASE)
RE_LOOP_END01 = re.compile(r":endloop01\b", re.IGNORECASE)
RE_LOOP_END = re.compile(r":endloop[01]\b", re.IGNORECASE)
RE_L2FETCH_INSN = re.compile(r"\bl2fetch\s*\(", re.IGNORECASE)
L2FETCH_ALLOWED_HELPERS: Set[str] = {"q4_dma_l2fetch_1d", "q4_dma_l2fetch_2d"}

# Hygiene constants
BINARY_EXTENSIONS: Set[str] = {
    ".so", ".o", ".a", ".elf", ".exe", ".dll", ".apk", ".aab", ".dex", ".jks",
    ".q4rm", ".q4img", ".q4d", ".q4sc", ".q4e", ".q4e2", ".q4v", ".q4t", ".q4kv",
    ".q4pc", ".q4state", ".q4ocr", ".gguf", ".safetensors", ".pt", ".pth", ".bin",
    ".png", ".jpg", ".jpeg", ".webp", ".zip", ".gz", ".tar", ".7z", ".jar", ".onnx",
}
CODE_EXTENSIONS: Set[str] = {
    ".c", ".h", ".S", ".s", ".py", ".sh", ".comp", ".glsl", ".idl", ".ps1",
}
V20_SPDX_PREFIXES: Tuple[str, ...] = (
    "dsp_img/",
    "src_img/",
    "hw_quant/v6/",
    "hw_quant/image/",
    "src/shaders/vk_pb_",
    "tests/run_v20_release_gate.py",
)

# Built programmatically so this script never matches its own leak regexes.
def _build_hygiene_patterns() -> List[Tuple[str, re.Pattern[str]]]:
    p_hf = "h" + "f_" + r"[A-Za-z0-9]{20,}"
    p_gh = "(?:gh" + "p|gh" + "o|gh" + "u|gh" + "s|gh" + "r)_[A-Za-z0-9]{20,}"
    p_ghpat = "github_" + "pat_[A-Za-z0-9_]{20,}"
    p_aws = "AK" + "IA[0-9A-Z]{16}"
    p_oai = "s" + "k-[A-Za-z0-9]{24,}"
    p_win_user = r"[A-Za-z]:\\Us" + r"ers\\|/mnt/[a-z]/Us" + r"ers/|C:\\\\Us" + r"ers\\\\"
    p_d_ai = r"(?i)D:(?:\\|/)A" + r"I(?:\\|/)|/mnt/d/A" + r"I/"
    p_ip192 = r"\b192\." + r"168\.\d{1,3}\.\d{1,3}\b"
    p_ip10 = r"\b10\." + r"\d{1,3}\.\d{1,3}\.\d{1,3}\b"
    p_ip172 = r"\b172\." + r"(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"
    p_adb_ip = r"\b192\." + r"168\.\d+\.\d+:\d+\b"
    return [
        ("hf_token", re.compile(r"\b" + p_hf + r"\b")),
        ("gh_token", re.compile(r"\b" + p_gh + r"\b")),
        ("github_pat", re.compile(r"\b" + p_ghpat + r"\b")),
        ("aws_key", re.compile(r"\b" + p_aws + r"\b")),
        ("openai_key", re.compile(r"\b" + p_oai + r"\b")),
        ("win_user_path", re.compile(p_win_user, re.IGNORECASE)),
        ("local_d_ai_path", re.compile(p_d_ai)),
        ("priv_ip_192", re.compile(p_ip192)),
        ("priv_ip_10", re.compile(p_ip10)),
        ("priv_ip_172", re.compile(p_ip172)),
        ("adb_ip_port", re.compile(p_adb_ip)),
    ]


HYGIENE_PATTERNS: List[Tuple[str, re.Pattern[str]]] = _build_hygiene_patterns()
ALLOWED_ROUTE_PROBE_IP = "10." + "255.255.255"


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    name: str
    passed: bool
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)
    failures: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def win_to_wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def strip_c_comments(text: str) -> str:
    """Remove /* ... */ and // ... comments while preserving line count."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
        elif text[i] == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Pillar 1: DSP Static Audits (v81 + v79) Helpers
# ---------------------------------------------------------------------------

def audit_dsp_disasm_extra(
    disasm_text: str,
    check_hmx_cb_hvx: bool = False,
    check_hot_l2fetch: bool = False,
) -> Dict[str, Any]:
    """Audit raw Hexagon disassembly for Thread-9 HMX CB HVX isolation,
    banned -mhvx-ieee-fp .sf instructions, and NG-HW-08 hot-loop l2fetch."""
    cur_fn = "<unknown>"
    loop_depth = 0
    banned_sf: List[str] = []
    hmx_cbs: List[str] = []
    hmx_cb_hvx: List[str] = []
    hot_l2fetch: List[str] = []

    for raw_line in disasm_text.splitlines():
        m_fn = RE_DISASM_FUNC.match(raw_line)
        if m_fn:
            cur_fn = m_fn.group(2)
            loop_depth = 0
            if check_hmx_cb_hvx and RE_IMG_HMX_CB.match(cur_fn):
                hmx_cbs.append(cur_fn)
            continue

        if RE_BANNED_SF_OP.search(raw_line):
            banned_sf.append(f"{cur_fn}: {raw_line.strip()}")

        if check_hmx_cb_hvx and RE_IMG_HMX_CB.match(cur_fn):
            body = raw_line.split("{", 1)[-1] if "{" in raw_line else raw_line
            body = RE_SYM_ANNOT.sub("", body)
            if RE_HVX_REG_OR_VMEM.search(body):
                hmx_cb_hvx.append(f"{cur_fn}: {raw_line.strip()}")

        if RE_LOOP_START.search(raw_line):
            loop_depth += len(RE_LOOP_START.findall(raw_line))

        if check_hot_l2fetch and loop_depth > 0 and cur_fn not in L2FETCH_ALLOWED_HELPERS:
            if RE_L2FETCH_INSN.search(raw_line):
                hot_l2fetch.append(f"{cur_fn}: {raw_line.strip()}")

        if RE_LOOP_END01.search(raw_line):
            loop_depth = max(0, loop_depth - 2)
        elif RE_LOOP_END.search(raw_line):
            loop_depth = max(0, loop_depth - 1)

    return {
        "banned_sf_count": len(banned_sf),
        "banned_sf": banned_sf[:20],
        "hmx_cbs": hmx_cbs,
        "hmx_cb_hvx_count": len(hmx_cb_hvx),
        "hmx_cb_hvx": hmx_cb_hvx[:20],
        "hot_l2fetch_count": len(hot_l2fetch),
        "hot_l2fetch": hot_l2fetch[:30],
    }


def evaluate_dsp_check_asm_report(
    report: Dict[str, Any],
    disasm_text: str,
    expected_arch: str,
    is_image_skel: bool,
) -> CheckResult:
    """Evaluate a check_asm.py JSON report + extra disassembly invariants."""
    target = str(report.get("target", "<unknown>"))
    failures: List[str] = []
    elf_msg = str(report.get("elf_message", ""))
    expected_flag = "0x81" if expected_arch == "v81" else "0x79"

    # check_asm.py checks strictly for 0x81; on v79 ELFs we verify 0x79 explicitly
    # while enforcing EVERY other check_asm.py failure strictly.
    raw_failures = list(report.get("failures", []))
    arch_mismatch_seen = False
    for f in raw_failures:
        if expected_arch == "v79" and f.startswith("ELF arch mismatch:") and expected_flag in f:
            arch_mismatch_seen = True
            continue
        failures.append(f)

    if expected_arch == "v79":
        if expected_flag not in elf_msg and not arch_mismatch_seen:
            failures.append(f"Expected Hexagon v79 e_flags ({expected_flag}), got: {elf_msg}")
    else:
        if report.get("elf_v81_ok") is not True:
            failures.append(f"Expected Hexagon v81 e_flags (0x81), got: {elf_msg}")

    needed = list(report.get("elf_needed_libs", []))
    if needed:
        failures.append(f"Non-empty DT_NEEDED libs on DSP skel: {needed}")

    extra = audit_dsp_disasm_extra(
        disasm_text,
        check_hmx_cb_hvx=is_image_skel,
        check_hot_l2fetch=not is_image_skel,
    )
    if extra["banned_sf_count"] > 0:
        failures.append(
            f"NG-ISA-01 banned .sf ops: {extra['banned_sf_count']} ({extra['banned_sf'][0]})"
        )
    if is_image_skel:
        if not extra["hmx_cbs"]:
            failures.append("No Thread-9 img_*hmx*_cb callbacks found in libq4_img_skel")
        if extra["hmx_cb_hvx_count"] > 0:
            failures.append(
                f"Thread-9 HMX callback HVX violation (hmx_cb_hvx={extra['hmx_cb_hvx_count']}): "
                f"{extra['hmx_cb_hvx'][0]}"
            )
    else:
        if extra["hot_l2fetch_count"] > 0:
            failures.append(
                f"NG-HW-08 hot-loop l2fetch count={extra['hot_l2fetch_count']}: "
                f"{extra['hot_l2fetch'][0]}"
            )

    # Also cross-check check_asm hot_functions l2fetch inside inner/hw loops for dsp/
    if not is_image_skel:
        json_loop_l2f = []
        for hf in report.get("hot_functions", []):
            fn = hf.get("name", "<unknown>")
            if fn in L2FETCH_ALLOWED_HELPERS:
                continue
            for lp in list(hf.get("hw_loops", [])) + list(hf.get("sw_loops", [])):
                c = int(lp.get("l2fetch_count", 0))
                if c > 0:
                    json_loop_l2f.append(f"{fn}({lp.get('kind')}={c})")
        if json_loop_l2f and extra["hot_l2fetch_count"] == 0:
            failures.append(f"NG-HW-08 hot-loop l2fetch in check_asm JSON: {json_loop_l2f[:10]}")

    inner_spills = sum(int(hf.get("inner_spills", 0)) for hf in report.get("hot_functions", []))
    total_funcs = int(report.get("total_functions", 0))
    passed = len(failures) == 0 and total_funcs > 0
    summary = (
        f"arch={expected_arch}({expected_flag}) funcs={total_funcs} needed={len(needed)} "
        f"inner_spills={inner_spills} banned_sf={extra['banned_sf_count']}"
    )
    if is_image_skel:
        summary += f" hmx_cbs={len(extra['hmx_cbs'])} hmx_cb_hvx={extra['hmx_cb_hvx_count']}"
    else:
        summary += f" hot_l2fetch={extra['hot_l2fetch_count']}"

    return CheckResult(
        name=f"dsp_static:{Path(target).name}",
        passed=passed,
        summary=summary,
        details={
            "target": target,
            "expected_arch": expected_arch,
            "total_functions": total_funcs,
            "needed": needed,
            "inner_spills": inner_spills,
            "extra": extra,
        },
        failures=failures,
    )


# ---------------------------------------------------------------------------
# Pillar 2A: Pure-Python ARM64 ELF64 Binary & JNI ABI Auditor
# ---------------------------------------------------------------------------

def parse_elf64_bytes(data: bytes) -> Dict[str, Any]:
    """Parse an ELF64 little-endian binary without external tools."""
    if len(data) < 64 or data[:4] != b"\x7fELF":
        raise ValueError("Not an ELF file")
    if data[4] != 2 or data[5] != 1:
        raise ValueError(f"Expected ELF64 little-endian, got class={data[4]} endian={data[5]}")

    (
        e_type,
        e_machine,
        _e_version,
        _e_entry,
        e_phoff,
        e_shoff,
        e_flags,
        _e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        _e_shstrndx,
    ) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)

    pt_loads: List[Dict[str, int]] = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if off + 56 > len(data):
            raise ValueError(f"Truncated program header {i}")
        p_type, p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, p_align = (
            struct.unpack_from("<IIQQQQQQ", data, off)
        )
        if p_type == PT_LOAD:
            pt_loads.append({
                "flags": p_flags,
                "offset": p_offset,
                "vaddr": p_vaddr,
                "filesz": p_filesz,
                "memsz": p_memsz,
                "align": p_align,
            })

    sections: List[Tuple[int, ...]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        if off + 64 > len(data):
            raise ValueError(f"Truncated section header {i}")
        sections.append(struct.unpack_from("<IIQQQQIIQQ", data, off))

    def cstr(offset: int) -> str:
        end = data.find(b"\x00", offset)
        if end < 0:
            end = len(data)
        return data[offset:end].decode("utf-8", "replace")

    needed: List[str] = []
    soname: Optional[str] = None
    runpath: List[str] = []
    exported_syms: List[str] = []
    imported_syms: List[str] = []

    for sh in sections:
        _sh_name, sh_type, _flags, _addr, sh_offset, sh_size, sh_link, _info, _align, sh_entsize = sh
        if sh_type == SHT_DYNAMIC and sh_entsize >= 16 and 0 <= sh_link < len(sections):
            str_off = sections[sh_link][4]
            for pos in range(sh_offset, sh_offset + sh_size, sh_entsize):
                if pos + 16 > len(data):
                    break
                d_tag, d_val = struct.unpack_from("<qQ", data, pos)
                if d_tag == DT_NULL:
                    break
                if d_tag == DT_NEEDED:
                    needed.append(cstr(str_off + d_val))
                elif d_tag == DT_SONAME:
                    soname = cstr(str_off + d_val)
                elif d_tag in (DT_RPATH, DT_RUNPATH):
                    runpath.append(cstr(str_off + d_val))
        elif sh_type == SHT_DYNSYM and sh_entsize >= 24 and 0 <= sh_link < len(sections):
            str_off = sections[sh_link][4]
            for pos in range(sh_offset, sh_offset + sh_size, sh_entsize):
                if pos + 24 > len(data):
                    break
                st_name, st_info, st_other, st_shndx, _st_value, _st_size = struct.unpack_from(
                    "<IBBHQQ", data, pos
                )
                bind = st_info >> 4
                vis = st_other & 0x3
                nm = cstr(str_off + st_name)
                if not nm:
                    continue
                if st_shndx != 0 and bind in (1, 2) and vis == 0:
                    exported_syms.append(nm)
                elif st_shndx == 0:
                    imported_syms.append(nm)

    return {
        "e_type": e_type,
        "e_machine": e_machine,
        "e_flags": e_flags,
        "pt_loads": pt_loads,
        "needed": needed,
        "soname": soname,
        "runpath": runpath,
        "exported_syms": sorted(set(exported_syms)),
        "imported_syms": sorted(set(imported_syms)),
    }


def audit_arm64_elf_bytes(
    label: str,
    data: bytes,
    allowed_needed: Set[str],
    forbid_runpath: bool,
    expected_soname: Optional[str] = None,
    frozen_jni_exports: Optional[Set[str]] = None,
    allowed_jni_prefix: Optional[str] = None,
    require_stack_protector: bool = False,
) -> CheckResult:
    """Audit an ARM64 Android ELF64 binary for 16 KB alignment, DT_NEEDED, and JNI ABI."""
    failures: List[str] = []
    try:
        info = parse_elf64_bytes(data)
    except Exception as exc:
        return CheckResult(name=f"arm64_elf:{label}", passed=False, summary=str(exc), failures=[str(exc)])

    if info["e_machine"] != ELF_MACHINE_AARCH64:
        failures.append(f"Expected AArch64 (183), got e_machine={info['e_machine']}")

    loads = info["pt_loads"]
    if not loads:
        failures.append("No PT_LOAD segments found")
    bad_align = [hex(seg["align"]) for seg in loads if seg["align"] != PAGE_ALIGN_16K]
    if bad_align:
        failures.append(f"Non-16KB PT_LOAD alignment: {bad_align} (expected 0x4000)")

    disallowed_needed = [lib for lib in info["needed"] if lib not in allowed_needed]
    if disallowed_needed:
        failures.append(f"Disallowed/vendor DT_NEEDED libs: {disallowed_needed} (allowed={sorted(allowed_needed)})")

    if forbid_runpath and info["runpath"]:
        failures.append(f"Forbidden DT_RUNPATH/DT_RPATH in Play-Store/dlopen binary: {info['runpath']}")

    if expected_soname is not None:
        if info["e_type"] != ELF_TYPE_DYN:
            failures.append(f"Expected ET_DYN shared library, got e_type={info['e_type']}")
        if info["soname"] != expected_soname:
            failures.append(f"SONAME mismatch: got {info['soname']!r}, expected {expected_soname!r}")

    if require_stack_protector:
        imported = set(info.get("imported_syms", []))
        if "__stack_chk_fail" not in imported:
            failures.append("Missing stack canary symbol '__stack_chk_fail' (build with -fstack-protector-strong)")

    legacy_jni_sig_diff = 0
    missing_jni: List[str] = []
    leaked_exports: List[str] = []
    if frozen_jni_exports is not None:
        got = set(info["exported_syms"])
        missing_jni = sorted(frozen_jni_exports - got)
        legacy_jni_sig_diff = len(missing_jni)
        if missing_jni:
            failures.append(f"LEGACY_JNI_SIG_DIFF={legacy_jni_sig_diff}: missing exports {missing_jni}")
        if allowed_jni_prefix:
            for sym in sorted(got):
                if sym not in ("JNI_OnLoad", "JNI_OnUnload") and not sym.startswith(allowed_jni_prefix):
                    leaked_exports.append(sym)
            if leaked_exports:
                failures.append(f"Leaked non-JNI dynamic exports: {leaked_exports[:10]}")

    sha = hashlib.sha256(data).hexdigest()
    passed = len(failures) == 0
    summary = (
        f"size={len(data)} B sha256={sha[:12]}.. pt_load={len(loads)}x16KB "
        f"needed={info['needed']}"
    )
    if frozen_jni_exports is not None:
        summary += f" jni_exports={len(info['exported_syms'])} LEGACY_JNI_SIG_DIFF={legacy_jni_sig_diff}"

    return CheckResult(
        name=f"arm64_elf:{label}",
        passed=passed,
        summary=summary,
        details={
            "size_bytes": len(data),
            "sha256": sha,
            "pt_load_aligns": [hex(seg["align"]) for seg in loads],
            "needed": info["needed"],
            "soname": info["soname"],
            "runpath": info["runpath"],
            "exported_syms": info["exported_syms"] if frozen_jni_exports is not None else [],
            "legacy_jni_sig_diff": legacy_jni_sig_diff,
            "leaked_exports": leaked_exports,
        },
        failures=failures,
    )


def audit_host_binaries(repo_root: Path) -> List[CheckResult]:
    specs = [
        ("src/build/q4-npu", CLI_Q4_NPU_ALLOWED_NEEDED, False, None, None, None),
        (
            "src/build/libharmony_engine.so",
            NDK_SYSTEM_NEEDED,
            True,
            "libharmony_engine.so",
            FROZEN_ENGINE_JNI_EXPORTS,
            "Java_com_harmony_qwen4_engine_HarmonyNative_",
        ),
        ("src_img/build/q4-img", NDK_SYSTEM_NEEDED, True, None, None, None),
        (
            "src_img/build/libharmony_image_engine.so",
            NDK_SYSTEM_NEEDED,
            True,
            "libharmony_image_engine.so",
            FROZEN_IMAGE_JNI_EXPORTS,
            "Java_com_harmony_qwen4_service_HarmonyImageNative_",
        ),
        (
            "src_ocr/build/libharmony_ocr_engine.so",
            NDK_SYSTEM_NEEDED,
            True,
            "libharmony_ocr_engine.so",
            FROZEN_OCR_JNI_EXPORTS,
            "Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_",
        ),
    ]
    results: List[CheckResult] = []
    for rel, allowed_needed, forbid_rp, soname, frozen_jni, jni_pfx in specs:
        fp = repo_root / rel
        if not fp.is_file():
            results.append(
                CheckResult(
                    name=f"arm64_elf:{rel}",
                    passed=False,
                    summary=f"MISSING binary: {fp}",
                    failures=[f"Missing expected ARM64 binary: {rel}"],
                )
            )
            continue
        results.append(
            audit_arm64_elf_bytes(
                label=rel,
                data=fp.read_bytes(),
                allowed_needed=allowed_needed,
                forbid_runpath=forbid_rp,
                expected_soname=soname,
                frozen_jni_exports=frozen_jni,
                allowed_jni_prefix=jni_pfx,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Pillar 2B: Vulkan vk_pb_* Shader Guardrails (G1-G4) Auditor
# ---------------------------------------------------------------------------

def audit_spirv_module_words(name: str, words: Sequence[int]) -> Tuple[List[str], Dict[str, Any]]:
    """Decode a SPIR-V module word array and enforce Adreno 830/840 Guardrails G1-G4."""
    failures: List[str] = []
    if len(words) < 5 or words[0] != SPV_MAGIC:
        return [f"{name}: invalid SPIR-V header (len={len(words)}, magic=0x{words[0] if words else 0:08x})"], {}

    caps: Set[int] = set()
    op_counts: Dict[int, int] = {}
    i = 5
    n = len(words)
    while i < n:
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        if wc < 1 or i + wc > n:
            return [f"{name}: malformed SPIR-V instruction at word {i} (wc={wc}, len={n})"], {}
        op_counts[op] = op_counts.get(op, 0) + 1
        if op == SPV_OP_CAPABILITY and wc >= 2:
            caps.add(words[i + 1])
        i += wc

    is_coop = ("_coop_" in name) or (SPV_CAP_COOP_MATRIX_KHR in caps)
    is_coop_i8 = is_coop and bool(RE_IS_COOP_I8_NAME.search(name))

    # G1: Never allow 8-bit storage buffer / push-constant capabilities
    for cap_id, cap_nm in SPV_FORBIDDEN_8BIT_STORAGE_CAPS.items():
        if cap_id in caps:
            failures.append(f"{name}: forbidden {cap_nm} capability (G1)")

    # G1/v2-INT8: OpCapability Int8 allowed ONLY when is_coop_i8 == 1
    if SPV_CAP_INT8 in caps and not is_coop_i8:
        failures.append(f"{name}: forbidden OpCapability Int8 outside is_coop_i8=1 module (G1)")

    # G2: Never allow OpGroupNonUniform arithmetic reductions
    for op_id, op_nm in SPV_FORBIDDEN_GROUP_OPS.items():
        cnt = op_counts.get(op_id, 0)
        if cnt > 0:
            failures.append(f"{name}: forbidden {op_nm} x{cnt} (G2)")

    # Fallback *_xor shaders must not require GroupNonUniformRotateKHR
    if name.endswith("_xor") and SPV_CAP_GROUP_ROTATE_KHR in caps:
        failures.append(f"{name}: _xor fallback must not declare GroupNonUniformRotateKHR")

    # G4: CoopMat shaders MUST NOT contain OpPhi or OpFunctionCall and MUST use CoopMat MulAdd
    phi_cnt = op_counts.get(SPV_OP_PHI, 0)
    call_cnt = op_counts.get(SPV_OP_FUNCTION_CALL, 0)
    coop_muladd_cnt = op_counts.get(SPV_OP_COOP_MULADD_KHR, 0)
    if is_coop:
        if phi_cnt > 0:
            failures.append(f"{name}: OpPhi x{phi_cnt} in is_coop=1 module (G4: must compile without -O)")
        if call_cnt > 0:
            failures.append(f"{name}: OpFunctionCall x{call_cnt} in is_coop=1 module (G4)")
        if coop_muladd_cnt == 0:
            failures.append(f"{name}: missing OpCooperativeMatrixMulAddKHR in is_coop=1 module")

    meta = {
        "name": name,
        "words": n,
        "is_coop": is_coop,
        "is_coop_i8": is_coop_i8,
        "has_int8_cap": SPV_CAP_INT8 in caps,
        "has_coop_cap": SPV_CAP_COOP_MATRIX_KHR in caps,
        "has_rotate_cap": SPV_CAP_GROUP_ROTATE_KHR in caps,
        "op_phi": phi_cnt,
        "op_func_call": call_cnt,
        "op_coop_muladd": coop_muladd_cnt,
    }
    return failures, meta


def audit_vk_pb_shaders_from_texts(
    glsl_files: Dict[str, str],
    spv_header_text: str,
    build_sh_text: Optional[str] = None,
) -> CheckResult:
    """Audit Vulkan Pass B GLSL sources, build script, and precompiled SPIR-V header."""
    failures: List[str] = []

    # 1. GLSL source G1/G2 intrinsic audit (comments stripped)
    for rel, src in sorted(glsl_files.items()):
        stripped = strip_c_comments(src)
        for lineno, line in enumerate(stripped.splitlines(), 1):
            m = RE_GLSL_FORBIDDEN_G12.search(line)
            if m:
                failures.append(f"{rel}:{lineno}: forbidden Adreno intrinsic '{m.group(0)}' (G1/G2)")

    # 2. Build script sanity check (ensure CoopMat compile branch doesn't invoke spirv-opt)
    if build_sh_text is not None:
        in_py_heredoc = False
        for lineno, line in enumerate(build_sh_text.splitlines(), 1):
            s = line.strip()
            if "<<'PYEOF'" in s or '<<"PYEOF"' in s or "<<PYEOF" in s:
                in_py_heredoc = True
                continue
            if in_py_heredoc:
                if s == "PYEOF":
                    in_py_heredoc = False
                continue
            if s.startswith("#"):
                continue
            if re.search(r"(?:^|[;&|]\s*)(?:\S+/)?spirv-opt\b", s):
                failures.append(f"build_vk_pb_shaders.sh:{lineno}: forbidden spirv-opt invocation (G4)")

    # 3. Precompiled SPIR-V binary header audit
    modules = RE_SPV_ARRAY.findall(spv_header_text)
    if not modules:
        failures.append("No spv_vk_pb_* modules parsed from vk_pb_coop_spv.h")

    m_cnt = RE_SPV_COUNT.search(spv_header_text)
    if m_cnt:
        declared_cnt = int(m_cnt.group(1))
        if declared_cnt != len(modules):
            failures.append(
                f"Q4_VK_PB_SPIRV_COUNT={declared_cnt} != parsed module count {len(modules)}"
            )

    coop_fp16_n = 0
    coop_i8_n = 0
    non_coop_n = 0
    mod_summaries: List[Dict[str, Any]] = []
    for name, cnt_s, body in modules:
        words = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", body)]
        if len(words) != int(cnt_s):
            failures.append(f"{name}: declared {cnt_s} words, parsed {len(words)}")
            continue
        mfails, meta = audit_spirv_module_words(name, words)
        failures.extend(mfails)
        mod_summaries.append(meta)
        if meta.get("is_coop_i8"):
            coop_i8_n += 1
        elif meta.get("is_coop"):
            coop_fp16_n += 1
        else:
            non_coop_n += 1

    passed = len(failures) == 0 and len(modules) > 0
    summary = (
        f"glsl={len(glsl_files)} spv_modules={len(modules)} "
        f"(non_coop={non_coop_n}, coop_fp16={coop_fp16_n}, coop_i8={coop_i8_n}) "
        f"G1-G4_violations={len(failures)}"
    )
    return CheckResult(
        name="vulkan_vk_pb_guardrails_G1_G4",
        passed=passed,
        summary=summary,
        details={
            "glsl_files": sorted(glsl_files.keys()),
            "module_count": len(modules),
            "non_coop_count": non_coop_n,
            "coop_fp16_count": coop_fp16_n,
            "coop_i8_count": coop_i8_n,
            "modules": mod_summaries,
        },
        failures=failures,
    )


def audit_vk_pb_shaders(repo_root: Path) -> CheckResult:
    shaders_dir = repo_root / "src" / "shaders"
    glsl_files: Dict[str, str] = {}
    for pat in ("vk_pb_*.comp", "vk_pb_*.glsl"):
        for p in sorted(shaders_dir.glob(pat)):
            glsl_files[f"src/shaders/{p.name}"] = p.read_text(encoding="utf-8", errors="replace")

    spv_hdr = repo_root / "src" / "vk_pb_coop_spv.h"
    if not spv_hdr.is_file():
        return CheckResult(
            name="vulkan_vk_pb_guardrails_G1_G4",
            passed=False,
            summary=f"Missing {spv_hdr}",
            failures=[f"Missing {spv_hdr}"],
        )
    spv_text = spv_hdr.read_text(encoding="utf-8", errors="replace")
    build_sh = shaders_dir / "build_vk_pb_shaders.sh"
    build_sh_text = build_sh.read_text(encoding="utf-8", errors="replace") if build_sh.is_file() else None
    return audit_vk_pb_shaders_from_texts(glsl_files, spv_text, build_sh_text)


# ---------------------------------------------------------------------------
# Pillar 3: Unit & Simulator Output Parsers + Runners
# ---------------------------------------------------------------------------

RE_C_UNIT_RESULT = re.compile(r"RESULT:\s*(\d+)\s+passed,\s*(\d+)\s+failed", re.IGNORECASE)
RE_SIM_SUMMARY = re.compile(r"SIM SUMMARY:\s*fails=(\d+)", re.IGNORECASE)
RE_IMG_SIM_SUMMARY = re.compile(r"RESULT:\s*(ALL_PASS|FAILED)\s*\(fails=(\d+)\)", re.IGNORECASE)
RE_FITQ_SIM_SUMMARY = re.compile(r"FITQ\s+PHASE2\s+SIM\s+SUMMARY:\s*fails=(\d+)", re.IGNORECASE)
RE_PY_PASS_COUNT = re.compile(r"(\d+)\s+passed(?:,\s*(\d+)\s+failed)?|Ran\s+(\d+)\s+tests?", re.IGNORECASE)
RE_PY_SELFTEST_PASS = re.compile(r"(?:PASS|ALL\s+PASS|PASSED)\b", re.IGNORECASE)


def parse_c_unit_output(name: str, rc: int, output: str) -> CheckResult:
    m = RE_C_UNIT_RESULT.search(output)
    passed_n = int(m.group(1)) if m else 0
    failed_n = int(m.group(2)) if m else -1
    ok = (rc == 0) and (m is not None) and (failed_n == 0) and (passed_n > 0)
    failures: List[str] = []
    if rc != 0:
        failures.append(f"{name} exited with rc={rc}")
    if m is None:
        failures.append(f"{name}: missing 'RESULT: N passed, M failed' line")
    elif failed_n != 0 or passed_n <= 0:
        failures.append(f"{name}: {passed_n} passed, {failed_n} failed")
    return CheckResult(
        name=f"unit:{name}",
        passed=ok,
        summary=f"rc={rc} passed={passed_n} failed={failed_n}",
        details={"rc": rc, "passed": passed_n, "failed": failed_n},
        failures=failures,
    )


def parse_sim_output(name: str, arch: str, rc: int, output: str) -> CheckResult:
    fails: Optional[int] = None
    tag = "unknown"
    m_img = RE_IMG_SIM_SUMMARY.search(output)
    m_dsp = RE_SIM_SUMMARY.search(output)
    m_fitq = RE_FITQ_SIM_SUMMARY.search(output)
    if m_img:
        fails = int(m_img.group(2))
        tag = m_img.group(1)
    elif m_fitq:
        fails = int(m_fitq.group(1))
        tag = "FITQ_SIM"
    elif m_dsp:
        fails = int(m_dsp.group(1))
        tag = "SIM_SUMMARY"

    pass_lines = sum(
        1 for ln in output.splitlines()
        if re.search(r"^\s*\[(?:PASS|OK)\b|\bPASS\b.*fails=0", ln)
    )
    ok = (rc == 0) and (fails == 0)
    failures: List[str] = []
    if rc != 0:
        failures.append(f"{name} ({arch}) exited with rc={rc}")
    if fails is None:
        failures.append(f"{name} ({arch}): missing simulator summary line")
    elif fails != 0:
        failures.append(f"{name} ({arch}): fails={fails}")

    return CheckResult(
        name=f"hexagon_sim:{name}_{arch}",
        passed=ok,
        summary=f"arch={arch} rc={rc} fails={fails} tag={tag} pass_lines={pass_lines}",
        details={"arch": arch, "rc": rc, "fails": fails, "tag": tag, "pass_lines": pass_lines},
        failures=failures,
    )


def run_hw_quant_tests(repo_root: Path) -> List[CheckResult]:
    """Discover and execute hw_quant/{image,v6,ocr}/test_*.py with zero bytecode writes."""
    test_files: List[Path] = []
    for sub in ("hw_quant/image", "hw_quant/v6", "hw_quant/ocr"):
        d = repo_root / sub
        if d.is_dir():
            test_files.extend(sorted(d.glob("test_*.py")))

    if not test_files:
        return [
            CheckResult(
                name="hw_quant:discovery",
                passed=False,
                summary="No test_*.py found under hw_quant/{image,v6}",
                failures=["No hw_quant test_*.py scripts discovered"],
            )
        ]

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    results: List[CheckResult] = []
    for tf in test_files:
        rel = tf.relative_to(repo_root).as_posix()
        t0 = time.monotonic()
        proc = subprocess.run(
            [sys.executable, "-B", str(tf)],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        dt = time.monotonic() - t0
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        ok = proc.returncode == 0
        m = RE_PY_PASS_COUNT.search(combined)
        count_note = ""
        if m:
            if m.group(1):
                count_note = f" passed={m.group(1)}" + (f" failed={m.group(2)}" if m.group(2) else "")
            elif m.group(3):
                count_note = f" tests={m.group(3)}"
        tail = [ln.strip() for ln in combined.splitlines() if ln.strip()][-3:]
        results.append(
            CheckResult(
                name=f"hw_quant:{rel}",
                passed=ok,
                summary=f"rc={proc.returncode}{count_note} ({dt:.2f}s)",
                details={"rc": proc.returncode, "seconds": round(dt, 2), "tail": tail},
                failures=[] if ok else [f"{rel} failed (rc={proc.returncode}): {tail}"],
            )
        )
    return results


# ---------------------------------------------------------------------------
# Batched Single-Container Docker Executor (DSP Static + C Unit + hexagon-sim)
# ---------------------------------------------------------------------------

def run_batched_docker_checks(
    repo_root: Path,
    run_dsp: bool = True,
    run_unit: bool = True,
    run_sim: bool = True,
) -> List[CheckResult]:
    """Execute DSP check_asm.py (4 ELFs), host C unit tests (2 ELFs), and
    hexagon-sim suites (4+ ELFs) in ONE read-only Docker container invocation."""
    wsl_repo = win_to_wsl_path(repo_root)

    # Build a self-contained Python orchestrator run inside Docker so all outputs
    # return cleanly as one JSON payload over stdout (and /work stays strictly :ro).
    inner_py = r"""
import concurrent.futures, json, os, subprocess, sys, time

TOOLS_BIN = "/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin"
os.environ["PATH"] = TOOLS_BIN + ":" + os.environ.get("PATH", "")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
WORK = "/work"
OUT = "/tmp/v20_gate_out"
os.makedirs(OUT, exist_ok=True)

cfg = json.loads(os.environ["V20_GATE_CFG"])
payload = {"dsp": [], "unit": [], "sim": []}

def run_dsp_one(spec):
    rel, arch, asm_rel, is_img = spec
    elf = os.path.join(WORK, rel)
    tag = os.path.basename(rel).replace(".", "_")
    js_path = os.path.join(OUT, f"{tag}.json")
    dis_path = os.path.join(OUT, f"{tag}.dis")
    if not os.path.isfile(elf):
        return {"rel": rel, "arch": arch, "is_img": is_img, "missing": True}
    cmd = [
        "python3", "-B", os.path.join(WORK, "tests/check_asm.py"),
        "--no-docker",
        "--strict-needed",
        "--strict-qf32-phi",
        "--max-frame-bytes", "4096",
        "--asm-dir", os.path.join(WORK, asm_rel),
        "--json", js_path,
        "--dump-disasm", dis_path,
        elf,
    ]
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.monotonic() - t0
    rep = json.load(open(js_path, "r", encoding="utf-8")) if os.path.isfile(js_path) else {"target": elf, "failures": [p.stderr or p.stdout]}
    dis = open(dis_path, "r", encoding="utf-8", errors="replace").read() if os.path.isfile(dis_path) else ""
    return {
        "rel": rel,
        "arch": arch,
        "is_img": is_img,
        "missing": False,
        "rc": p.returncode,
        "seconds": round(dt, 2),
        "report": rep,
        "disasm": dis,
    }

def run_unit_one(spec):
    name, rel, extra_args = spec
    exe = os.path.join(WORK, rel)
    if not os.path.isfile(exe):
        return {"name": name, "rel": rel, "missing": True}
    t0 = time.monotonic()
    try:
        p = subprocess.run([exe] + list(extra_args), cwd="/work" if name == "test_ocr_unit" else "/tmp", capture_output=True, text=True, timeout=180)
        rc = p.returncode
        out = (p.stdout or "") + "\n" + (p.stderr or "")
    except subprocess.TimeoutExpired as exc:
        rc = 124
        out = f"TIMEOUT after 180s: {exc}"
    dt = time.monotonic() - t0
    return {
        "name": name,
        "rel": rel,
        "missing": False,
        "rc": rc,
        "seconds": round(dt, 2),
        "output": out,
    }

def run_sim_one(spec):
    name, rel, arch, optional = spec
    elf = os.path.join(WORK, rel)
    if not os.path.isfile(elf):
        return {"name": name, "rel": rel, "arch": arch, "optional": optional, "missing": True}
    sim = os.path.join(TOOLS_BIN, "hexagon-sim")
    flag = "--mv81" if arch == "v81" else "--mv79"
    cmd = [sim, flag, elf] if name != "test_img_kernels" else [sim, flag, "--", elf]
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, cwd="/tmp", capture_output=True, text=True, timeout=480)
        rc = p.returncode
        out = (p.stdout or "") + "\n" + (p.stderr or "")
    except subprocess.TimeoutExpired as exc:
        rc = 124
        out = f"TIMEOUT after 480s: {exc}"
    dt = time.monotonic() - t0
    return {
        "name": name,
        "rel": rel,
        "arch": arch,
        "optional": optional,
        "missing": False,
        "rc": rc,
        "seconds": round(dt, 2),
        "output": out,
    }

dsp_specs = [
    ("dsp/build/libq4_dsp_skel.so", "v81", "dsp/asm", False),
    ("dsp/build/libq4_dsp_skel_v79.so", "v79", "dsp/asm", False),
    ("dsp_img/build/libq4_img_skel.so", "v81", "dsp_img/asm", True),
    ("dsp_img/build/libq4_img_skel_v79.so", "v79", "dsp_img/asm", True),
]
unit_specs = [
    ("test_host_unit", "src/build/test_host_unit", []),
    ("test_img_host_unit", "src_img/build/test_img_host_unit", []),
    ("test_ocr_unit", "src_ocr/build/test_ocr_unit", []),
]
sim_specs = [
    ("test_kernels_sim", "dsp/build/test_kernels_sim.elf", "v81", False),
    ("test_kernels_sim", "dsp/build/test_kernels_sim_v79.elf", "v79", False),
    ("test_img_kernels", "dsp_img/build/test_img_kernels_v81.elf", "v81", False),
    ("test_img_kernels", "dsp_img/build/test_img_kernels_v79.elf", "v79", False),
    ("test_fitq_sim", "dsp/build/test_fitq_sim.elf", "v81", True),
    ("test_fitq_sim", "dsp/build/test_fitq_sim_v79.elf", "v79", True),
]

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    f_dsp = [pool.submit(run_dsp_one, s) for s in dsp_specs] if cfg["run_dsp"] else []
    f_unit = [pool.submit(run_unit_one, s) for s in unit_specs] if cfg["run_unit"] else []
    f_sim = [pool.submit(run_sim_one, s) for s in sim_specs] if cfg["run_sim"] else []
    payload["dsp"] = [f.result() for f in f_dsp]
    payload["unit"] = [f.result() for f in f_unit]
    payload["sim"] = [f.result() for f in f_sim]

print("<<<V20_GATE_JSON_BEGIN>>>")
print(json.dumps(payload))
print("<<<V20_GATE_JSON_END>>>")
"""

    import base64
    b64_py = base64.b64encode(inner_py.encode("utf-8")).decode("ascii")
    cfg_json = json.dumps({"run_dsp": run_dsp, "run_unit": run_unit, "run_sim": run_sim})
    py_one_liner = f"import base64; exec(base64.b64decode({b64_py!r}))"
    bash_cmd = (
        f"docker run --rm "
        f"-v {shlex.quote(wsl_repo)}:/work:ro "
        f"-e V20_GATE_CFG={shlex.quote(cfg_json)} "
        f"{shlex.quote(DOCKER_IMAGE)} "
        f"python3 -B -c {shlex.quote(py_one_liner)}"
    )
    if os.name == "nt":
        cmd = ["wsl", "-d", WSL_DISTRO, "--", "bash", "-lc", bash_cmd]
    else:
        cmd = ["bash", "-lc", bash_cmd]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    stdout = proc.stdout or ""
    b_tag = "<<<V20_GATE_JSON_BEGIN>>>"
    e_tag = "<<<V20_GATE_JSON_END>>>"
    if b_tag not in stdout or e_tag not in stdout:
        err = (proc.stderr or stdout)[-1000:]
        return [
            CheckResult(
                name="docker_batch",
                passed=False,
                summary=f"Docker batch runner failed (rc={proc.returncode})",
                failures=[f"Docker batch failed rc={proc.returncode}: {err}"],
            )
        ]

    raw_json = stdout.split(b_tag, 1)[1].split(e_tag, 1)[0].strip()
    data = json.loads(raw_json)
    results: List[CheckResult] = []

    for item in data.get("dsp", []):
        if item.get("missing"):
            results.append(
                CheckResult(
                    name=f"dsp_static:{Path(item['rel']).name}",
                    passed=False,
                    summary=f"MISSING: {item['rel']}",
                    failures=[f"Missing DSP skeleton ELF: {item['rel']}"],
                )
            )
            continue
        res = evaluate_dsp_check_asm_report(
            report=item["report"],
            disasm_text=item["disasm"],
            expected_arch=item["arch"],
            is_image_skel=bool(item["is_img"]),
        )
        res.details["seconds"] = item.get("seconds", 0.0)
        results.append(res)

    for item in data.get("unit", []):
        if item.get("missing"):
            results.append(
                CheckResult(
                    name=f"unit:{item['name']}",
                    passed=False,
                    summary=f"MISSING: {item['rel']}",
                    failures=[f"Missing unit test binary: {item['rel']}"],
                )
            )
            continue
        res = parse_c_unit_output(item["name"], int(item["rc"]), item["output"])
        res.details["seconds"] = item.get("seconds", 0.0)
        results.append(res)

    for item in data.get("sim", []):
        if item.get("missing"):
            if item.get("optional"):
                continue
            results.append(
                CheckResult(
                    name=f"hexagon_sim:{item['name']}_{item['arch']}",
                    passed=False,
                    summary=f"MISSING: {item['rel']}",
                    failures=[f"Missing hexagon-sim ELF: {item['rel']}"],
                )
            )
            continue
        res = parse_sim_output(item["name"], item["arch"], int(item["rc"]), item["output"])
        res.details["seconds"] = item.get("seconds", 0.0)
        results.append(res)

    return results


# ---------------------------------------------------------------------------
# Pillar 4: Strict Repo Hygiene Auditor
# ---------------------------------------------------------------------------

def _is_binary_content(raw: bytes) -> bool:
    if raw.startswith((b"\x7fELF", b"PK\x03\x04", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"MZ")):
        return True
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        # UTF-16 text (e.g. legacy PowerShell redirect logs) contains NUL bytes per code unit
        try:
            raw.decode("utf-16")
            return False
        except UnicodeDecodeError:
            return True
    return b"\x00" in raw[:4096]


def _should_require_spdx(rel_posix: str, is_untracked: bool, scope: str) -> bool:
    ext = Path(rel_posix).suffix
    if ext not in CODE_EXTENSIONS:
        return False
    if "/build/" in rel_posix or rel_posix.endswith("web_index_hex.h"):
        return False
    if scope == "all":
        return True
    if is_untracked:
        return True
    if scope == "changed":
        return True
    # Default "v20" scope: all v2.0 subsystems + newly added files
    return any(rel_posix.startswith(pfx) for pfx in V20_SPDX_PREFIXES)


def audit_repo_hygiene_files(
    root: Path,
    tracked_files: Sequence[str],
    untracked_files: Sequence[str],
    changed_files: Optional[Set[str]] = None,
    spdx_scope: str = "v20",
) -> CheckResult:
    """Audit tracked & untracked non-ignored files for binaries, CRLF, SPDX, and leaks."""
    tracked_bins: List[str] = []
    crlf_files: List[str] = []
    spdx_missing: List[str] = []
    spdx_legacy_advisory: List[str] = []
    leaks: List[str] = []

    tracked_set = set(tracked_files)
    untracked_set = set(untracked_files)
    all_files = sorted(tracked_set | untracked_set)
    changed_set = changed_files or set()

    for rel in all_files:
        rel_posix = rel.replace("\\", "/")
        fp = root / rel_posix
        if not fp.is_file():
            continue

        ext = fp.suffix.lower()
        raw = fp.read_bytes()

        # 1. Tracked & untracked committable binaries check
        if ext in BINARY_EXTENSIONS or _is_binary_content(raw):
            tracked_bins.append(rel_posix)
            continue

        # 2. CRLF check
        if b"\r\n" in raw:
            crlf_files.append(rel_posix)

        # 3. SPDX header check
        if fp.suffix in CODE_EXTENSIONS and "/build/" not in rel_posix and not rel_posix.endswith("web_index_hex.h"):
            head = raw[:1024].decode("utf-8", "replace")
            if "SPDX-License-Identifier:" not in head:
                req = _should_require_spdx(
                    rel_posix,
                    is_untracked=(rel in untracked_set),
                    scope="changed" if (spdx_scope == "changed" and rel in changed_set) else spdx_scope,
                )
                if spdx_scope == "changed" and rel not in changed_set and rel not in untracked_set:
                    req = False
                if req:
                    spdx_missing.append(rel_posix)
                else:
                    spdx_legacy_advisory.append(rel_posix)

        # 4. Hygiene leak scan (skip files > 4 MiB like giant generated tables)
        if len(raw) <= 4_000_000:
            txt = raw.decode("utf-8", "replace")
            for pname, rx in HYGIENE_PATTERNS:
                for m in rx.finditer(txt):
                    val = m.group(0)
                    if pname == "priv_ip_10" and val == ALLOWED_ROUTE_PROBE_IP:
                        continue
                    leaks.append(f"{rel_posix}: [{pname}] {val}")
                    break

    failures: List[str] = []
    if tracked_bins:
        failures.append(f"TRACKED_BINARIES={len(tracked_bins)}: {tracked_bins[:10]}")
    if crlf_files:
        failures.append(f"CRLF={len(crlf_files)}: {crlf_files[:10]}")
    if spdx_missing:
        failures.append(f"SPDX_MISSING={len(spdx_missing)}: {spdx_missing[:10]}")
    if leaks:
        failures.append(f"HYGIENE_LEAKS={len(leaks)}: {leaks[:10]}")

    passed = len(failures) == 0
    summary = (
        f"files={len(all_files)} TRACKED_BINARIES={len(tracked_bins)} "
        f"CRLF={len(crlf_files)} SPDX_MISSING={len(spdx_missing)} "
        f"HYGIENE_LEAKS={len(leaks)} (legacy_spdx_advisory={len(spdx_legacy_advisory)})"
    )
    return CheckResult(
        name="repo_hygiene",
        passed=passed,
        summary=summary,
        details={
            "scanned_files": len(all_files),
            "tracked_binaries": tracked_bins,
            "crlf_files": crlf_files,
            "spdx_missing": spdx_missing,
            "spdx_legacy_advisory_count": len(spdx_legacy_advisory),
            "hygiene_leaks": leaks,
        },
        failures=failures,
    )


def audit_repo_hygiene(repo_root: Path, spdx_scope: str = "v20") -> CheckResult:
    tracked = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-files"], text=True
    ).splitlines()
    untracked = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-files", "--others", "--exclude-standard"], text=True
    ).splitlines()
    changed = set(
        subprocess.check_output(
            ["git", "-C", str(repo_root), "diff", "--name-only"], text=True
        ).splitlines()
    )
    return audit_repo_hygiene_files(
        root=repo_root,
        tracked_files=tracked,
        untracked_files=untracked,
        changed_files=changed,
        spdx_scope=spdx_scope,
    )


# ---------------------------------------------------------------------------
# Synthetic Self-Test Suite (--selftest, zero live build execution)
# ---------------------------------------------------------------------------

def _make_synthetic_elf64(
    e_type: int = ELF_TYPE_DYN,
    e_machine: int = ELF_MACHINE_AARCH64,
    pt_align: int = PAGE_ALIGN_16K,
    needed: Sequence[str] = ("libc.so", "libm.so"),
    soname: Optional[str] = "libharmony_engine.so",
    runpath: Optional[str] = None,
    exports: Sequence[str] = (),
) -> bytes:
    """Build a minimal, structurally valid ELF64 binary in memory for self-tests."""
    # String table (.dynstr)
    strtab = bytearray(b"\x00")
    def add_str(s: str) -> int:
        off = len(strtab)
        strtab.extend(s.encode("utf-8") + b"\x00")
        return off

    dyn_entries: List[Tuple[int, int]] = []
    for lib in needed:
        dyn_entries.append((DT_NEEDED, add_str(lib)))
    if soname is not None:
        dyn_entries.append((DT_SONAME, add_str(soname)))
    if runpath is not None:
        dyn_entries.append((DT_RUNPATH, add_str(runpath)))
    dyn_entries.append((DT_NULL, 0))

    # .dynsym: null symbol + exported global symbols
    dynsym = bytearray(24)
    for sym in exports:
        nm_off = add_str(sym)
        # st_info: STB_GLOBAL (1) << 4 | STT_FUNC (2) = 0x12; st_other=0; st_shndx=1
        dynsym.extend(struct.pack("<IBBHQQ", nm_off, 0x12, 0, 1, 0x1000, 0x10))

    dyn_bytes = b"".join(struct.pack("<qQ", tag, val) for tag, val in dyn_entries)

    ehdr_size = 64
    phdr_size = 56
    phoff = ehdr_size
    dyn_off = phoff + phdr_size
    dynsym_off = dyn_off + len(dyn_bytes)
    dynstr_off = dynsym_off + len(dynsym)
    shoff = dynstr_off + len(strtab)

    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        e_type,
        e_machine,
        1,
        0,
        phoff,
        shoff,
        0,
        ehdr_size,
        phdr_size,
        1,
        64,
        4,
        0,
    )
    phdr = struct.pack("<IIQQQQQQ", PT_LOAD, 5, 0, 0, 0, shoff, shoff, pt_align)
    # 4 sections: 0=NULL, 1=DYNAMIC (link->3), 2=DYNSYM (link->3), 3=STRTAB
    sh0 = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    sh1 = struct.pack("<IIQQQQIIQQ", 0, SHT_DYNAMIC, 0, 0, dyn_off, len(dyn_bytes), 3, 0, 8, 16)
    sh2 = struct.pack("<IIQQQQIIQQ", 0, SHT_DYNSYM, 0, 0, dynsym_off, len(dynsym), 3, 0, 8, 24)
    sh3 = struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, dynstr_off, len(strtab), 0, 0, 1, 0)
    return ehdr + phdr + dyn_bytes + bytes(dynsym) + bytes(strtab) + sh0 + sh1 + sh2 + sh3


def _make_synthetic_spv(caps: Sequence[int], extra_ops: Sequence[Tuple[int, Sequence[int]]] = ()) -> List[int]:
    words = [SPV_MAGIC, 0x00010600, 0, 16, 0]
    for c in caps:
        words.append((2 << 16) | SPV_OP_CAPABILITY)
        words.append(c)
    for op, ops_args in extra_ops:
        wc = 1 + len(ops_args)
        words.append((wc << 16) | op)
        words.extend(ops_args)
    return words


def run_selftest() -> int:
    """Run deterministic offline self-tests covering all 4 v2.0.0 release gate pillars."""
    checks_passed = 0

    def expect(cond: bool, label: str) -> None:
        nonlocal checks_passed
        if not cond:
            raise AssertionError(f"SELFTEST FAILED: {label}")
        checks_passed += 1

    # 1. DSP static evaluator: v81 PASS, v79 PASS (0x79 accepted), hmx_cb_hvx FAIL, NG-HW-08 l2fetch FAIL
    clean_dsp_disasm = (
        "00001000 <q4_dma_l2fetch_1d>:\n"
        "    1000: 00 00 00 00 { l2fetch(r0,r3:2) }\n"
        "    1004: 00 c0 9f 52 { jumpr r31 }\n"
        "00002000 <q4_hvx_gemv_fitq>:\n"
        "    2000: 08 c0 02 60 { loop0(0x2004,r2) }\n"
        "    2004: 00 c1 00 29 { v0 = vmem(r0++#0x1) } :endloop0\n"
    )
    rep_v81 = {
        "target": "dsp/build/libq4_dsp_skel.so",
        "elf_v81_ok": True,
        "elf_message": "Flags: 0x81",
        "elf_needed_libs": [],
        "total_functions": 2,
        "failures": [],
        "hot_functions": [{"name": "q4_hvx_gemv_fitq", "inner_spills": 0, "hw_loops": [{"kind": "loop0", "l2fetch_count": 0}]}],
    }
    r1 = evaluate_dsp_check_asm_report(rep_v81, clean_dsp_disasm, "v81", is_image_skel=False)
    expect(r1.passed, "DSP v81 clean PASS (non-loop q4_dma_l2fetch_1d allowed)")

    rep_v79 = dict(rep_v81)
    rep_v79["target"] = "dsp/build/libq4_dsp_skel_v79.so"
    rep_v79["elf_v81_ok"] = False
    rep_v79["elf_message"] = "Expected Hexagon v81 (Flags=0x81), got: Flags: 0x79"
    rep_v79["failures"] = ["ELF arch mismatch: Expected Hexagon v81 (Flags=0x81), got: Flags: 0x79"]
    r2 = evaluate_dsp_check_asm_report(rep_v79, clean_dsp_disasm, "v79", is_image_skel=False)
    expect(r2.passed, "DSP v79 clean PASS (0x79 accepted when no other failures)")

    bad_l2f_disasm = clean_dsp_disasm.replace(
        "v0 = vmem(r0++#0x1) } :endloop0",
        "v0 = vmem(r0++#0x1)\n    2008: 00 00 00 00 l2fetch(r1,r3:2) } :endloop0",
    )
    r3 = evaluate_dsp_check_asm_report(rep_v81, bad_l2f_disasm, "v81", is_image_skel=False)
    expect(not r3.passed and any("NG-HW-08" in f for f in r3.failures), "DSP NG-HW-08 hot-loop l2fetch caught")

    clean_img_disasm = (
        "00003000 <img_s3_hmx_gemm_cb>:\n"
        "    3000: 00 00 00 00 { r0 = add(r0,#1) }\n"
        "    3004: 00 c0 9f 52 { jumpr r31 }\n"
    )
    r4 = evaluate_dsp_check_asm_report(rep_v81, clean_img_disasm, "v81", is_image_skel=True)
    expect(r4.passed, "dsp_img clean Thread-9 HMX callback PASS")

    bad_img_disasm = clean_img_disasm.replace("r0 = add(r0,#1)", "v15 = vmem(r0+#0)")
    r5 = evaluate_dsp_check_asm_report(rep_v81, bad_img_disasm, "v81", is_image_skel=True)
    expect(not r5.passed and any("hmx_cb_hvx" in f for f in r5.failures), "dsp_img hmx_cb_hvx (v15) violation caught")

    # 2. Pure-Python ELF64 & JNI ABI checks
    good_eng = _make_synthetic_elf64(
        needed=("libc.so", "libm.so", "libdl.so", "liblog.so", "libandroid.so"),
        soname="libharmony_engine.so",
        exports=sorted(FROZEN_ENGINE_JNI_EXPORTS),
    )
    e1 = audit_arm64_elf_bytes(
        "libharmony_engine.so",
        good_eng,
        NDK_SYSTEM_NEEDED,
        True,
        "libharmony_engine.so",
        FROZEN_ENGINE_JNI_EXPORTS,
        "Java_com_harmony_qwen4_engine_HarmonyNative_",
    )
    expect(e1.passed and e1.details["legacy_jni_sig_diff"] == 0, "ELF64 clean libharmony_engine.so PASS")

    bad_align = _make_synthetic_elf64(pt_align=0x1000, exports=sorted(FROZEN_ENGINE_JNI_EXPORTS))
    e2 = audit_arm64_elf_bytes(
        "bad_align.so", bad_align, NDK_SYSTEM_NEEDED, True, "libharmony_engine.so", FROZEN_ENGINE_JNI_EXPORTS
    )
    expect(not e2.passed and any("16KB" in f for f in e2.failures), "ELF64 4KB PT_LOAD caught")

    bad_vendor = _make_synthetic_elf64(
        needed=("libc.so", "libcdsprpc.so"),
        runpath="/vendor/lib64",
        exports=sorted(FROZEN_ENGINE_JNI_EXPORTS),
    )
    e3 = audit_arm64_elf_bytes(
        "bad_vendor.so", bad_vendor, NDK_SYSTEM_NEEDED, True, "libharmony_engine.so", FROZEN_ENGINE_JNI_EXPORTS
    )
    expect(
        not e3.passed and any("DT_NEEDED" in f for f in e3.failures) and any("RUNPATH" in f for f in e3.failures),
        "ELF64 vendor DT_NEEDED + RUNPATH caught",
    )

    bad_jni = _make_synthetic_elf64(exports=sorted(FROZEN_ENGINE_JNI_EXPORTS - {"JNI_OnUnload"}) + ["secret_leak"])
    e4 = audit_arm64_elf_bytes(
        "bad_jni.so",
        bad_jni,
        NDK_SYSTEM_NEEDED,
        True,
        "libharmony_engine.so",
        FROZEN_ENGINE_JNI_EXPORTS,
        "Java_com_harmony_qwen4_engine_HarmonyNative_",
    )
    expect(
        not e4.passed and e4.details["legacy_jni_sig_diff"] == 1 and "secret_leak" in e4.details["leaked_exports"],
        "ELF64 LEGACY_JNI_SIG_DIFF + leaked symbol caught",
    )

    # 3. Vulkan vk_pb_* G1-G4 SPIR-V + GLSL checks
    def fmt_spv(name: str, words: Sequence[int]) -> str:
        vals = ", ".join(f"0x{w:08x}u" for w in words)
        return f"static const uint32_t {name}[{len(words)}] = {{ {vals} }};\n"

    w_prep_xor = _make_synthetic_spv([])
    w_prep_rot = _make_synthetic_spv([SPV_CAP_GROUP_ROTATE_KHR])
    w_coop_f16 = _make_synthetic_spv([SPV_CAP_COOP_MATRIX_KHR], [(SPV_OP_COOP_MULADD_KHR, [1, 2, 3, 4, 5])])
    w_coop_i8 = _make_synthetic_spv([SPV_CAP_COOP_MATRIX_KHR, SPV_CAP_INT8], [(SPV_OP_COOP_MULADD_KHR, [1, 2, 3, 4, 5])])
    clean_hdr = (
        "#define Q4_VK_PB_SPIRV_COUNT 4u\n"
        + fmt_spv("spv_vk_pb_prep_x_f16_xor", w_prep_xor)
        + fmt_spv("spv_vk_pb_prep_x_f16_rot", w_prep_rot)
        + fmt_spv("spv_vk_pb_coop_m48_t2", w_coop_f16)
        + fmt_spv("spv_vk_pb_coop_i8_m48_t2", w_coop_i8)
    )
    clean_glsl = {"src/shaders/vk_pb_test.comp": "// 0 unpack8(x) or pack32(i8vec4(0)) or subgroupAdd(x)\nvoid main() {}\n"}
    v1 = audit_vk_pb_shaders_from_texts(clean_glsl, clean_hdr, "glslang -V --target-env vulkan1.3\n")
    expect(v1.passed and v1.details["coop_i8_count"] == 1 and v1.details["coop_fp16_count"] == 1, "Vulkan G1-G4 clean FP16 + INT8 PASS")

    bad_phi = _make_synthetic_spv([SPV_CAP_COOP_MATRIX_KHR], [(SPV_OP_COOP_MULADD_KHR, [1, 2, 3, 4, 5]), (SPV_OP_PHI, [1, 2])])
    bad_int8_f16 = _make_synthetic_spv([SPV_CAP_COOP_MATRIX_KHR, SPV_CAP_INT8], [(SPV_OP_COOP_MULADD_KHR, [1, 2, 3, 4, 5])])
    bad_8bit_sb = _make_synthetic_spv([SPV_CAP_STORAGE_BUFFER_8BIT])
    bad_grp = _make_synthetic_spv([], [(350, [1, 2, 3])])
    bad_hdr = (
        "#define Q4_VK_PB_SPIRV_COUNT 4u\n"
        + fmt_spv("spv_vk_pb_coop_m16_t2", bad_phi)
        + fmt_spv("spv_vk_pb_coop_m32_t2", bad_int8_f16)
        + fmt_spv("spv_vk_pb_prep_x_f16_xor", bad_8bit_sb)
        + fmt_spv("spv_vk_pb_zero_f32", bad_grp)
    )
    bad_glsl = {"src/shaders/vk_pb_bad.comp": "void main() { uint z = pack32(i8vec4(1)); }\n"}
    v2 = audit_vk_pb_shaders_from_texts(bad_glsl, bad_hdr)
    expect(
        not v2.passed
        and any("OpPhi" in f for f in v2.failures)
        and any("OpCapability Int8" in f for f in v2.failures)
        and any("StorageBuffer8BitAccess" in f for f in v2.failures)
        and any("OpGroupNonUniformFAdd" in f for f in v2.failures)
        and any("pack32(i8vec4" in f for f in v2.failures),
        "Vulkan G1-G4 all negative cases caught",
    )

    # 4. Unit & Simulator parsers
    u1 = parse_c_unit_output("test_host_unit", 0, "RESULT: 1256 passed, 0 failed\n")
    expect(u1.passed and u1.details["passed"] == 1256, "C unit PASS parser")
    u2 = parse_c_unit_output("test_host_unit", 1, "RESULT: 1255 passed, 1 failed\n")
    expect(not u2.passed, "C unit FAIL parser")
    s1 = parse_sim_output("test_kernels_sim", "v81", 0, "SIM SUMMARY: fails=0 dot_i8=42\n")
    expect(s1.passed, "DSP hexagon-sim PASS parser")
    s2 = parse_sim_output("test_img_kernels", "v79", 0, "=== RESULT: ALL_PASS (fails=0) ===\n")
    expect(s2.passed, "dsp_img hexagon-sim PASS parser")
    s3 = parse_sim_output("test_img_kernels", "v81", 1, "=== RESULT: FAILED (fails=2) ===\n")
    expect(not s3.passed, "dsp_img hexagon-sim FAIL parser")

    # 5. Strict Repo Hygiene checks (in temp dir + self-scan of this script!)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        (tp / "dsp_img").mkdir()
        (tp / "tools").mkdir()
        (tp / "dsp_img" / "ok.c").write_bytes(b"// SPDX-License-Identifier: Apache-2.0\nint ok(void) { return 0; }\n")
        (tp / "tools" / "route.py").write_bytes(
            ("# SPDX-License-Identifier: Apache-2.0\nIP = '" + ALLOWED_ROUTE_PROBE_IP + "'\n").encode("utf-8")
        )
        h1 = audit_repo_hygiene_files(tp, ["dsp_img/ok.c", "tools/route.py"], [])
        expect(h1.passed, "Hygiene clean repo PASS (route probe 10.255.255.255 allowed)")

        (tp / "dsp_img" / "bad_crlf.c").write_bytes(b"// no spdx\r\nint x;\r\n")
        (tp / "dsp_img" / "leak.py").write_bytes(
            ("# SPDX-License-Identifier: Apache-2.0\nT = '" + "hf_" + "A" * 24 + "'\nP = '192." + "168.0.77'\n").encode("utf-8")
        )
        (tp / "dsp_img" / "bad.so").write_bytes(b"\x7fELF\x02\x01\x01\x00")
        h2 = audit_repo_hygiene_files(
            tp,
            ["dsp_img/ok.c", "dsp_img/bad_crlf.c", "dsp_img/leak.py", "dsp_img/bad.so"],
            [],
        )
        expect(
            not h2.passed
            and len(h2.details["tracked_binaries"]) == 1
            and len(h2.details["crlf_files"]) == 1
            and len(h2.details["spdx_missing"]) == 1
            and len(h2.details["hygiene_leaks"]) >= 1,
            "Hygiene tracked binary + CRLF + SPDX + leak all caught",
        )

    # Self-scan of tests/run_v20_release_gate.py itself!
    self_path = Path(__file__).resolve()
    h_self = audit_repo_hygiene_files(
        self_path.parent.parent,
        [],
        [f"tests/{self_path.name}"],
        spdx_scope="v20",
    )
    expect(h_self.passed, f"Self-hygiene scan of tests/{self_path.name} PASS (0 leaks, 0 CRLF, SPDX ok)")

    print(f"SELFTEST PASS: {checks_passed}/{checks_passed} checks passed (all 4 v2.0.0 gate pillars verified).")
    return 0


# ---------------------------------------------------------------------------
# Report Formatting & CLI Main
# ---------------------------------------------------------------------------

def format_markdown_report(results: Sequence[CheckResult], elapsed_s: float, passed: bool) -> str:
    lines = [
        f"# Harmony Engine v2.0.0 Automated Release Gate — `{'PASS' if passed else 'FAIL'}`",
        "",
        f"- **Elapsed:** `{elapsed_s:.2f} s`",
        f"- **Checks:** `{sum(1 for r in results if r.passed)}/{len(results)}` passed",
        "",
        "| Check | Status | Summary |",
        "|---|---|---|",
    ]
    for r in results:
        st = "**PASS**" if r.passed else "**FAIL**"
        lines.append(f"| `{r.name}` | {st} | {r.summary} |")

    all_fails = [(r.name, f) for r in results for f in r.failures]
    if all_fails:
        lines += ["", "## Failures", ""]
        for cname, msg in all_fails:
            lines.append(f"- `{cname}`: {msg}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harmony Engine v2.0.0 automated release gate runner.")
    ap.add_argument("--repo-root", default=str(_TESTS_DIR.parent), help="Path to harmony-github-stage repo root")
    ap.add_argument("--selftest", action="store_true", help="Run offline synthetic dry-run self-test and exit")
    ap.add_argument("--skip-dsp", action="store_true", help="Skip Docker DSP static audits")
    ap.add_argument("--skip-host", action="store_true", help="Skip ARM64 host ELF + Vulkan shader guardrail audits")
    ap.add_argument("--skip-unit", action="store_true", help="Skip C host unit tests & hw_quant Python tests")
    ap.add_argument("--skip-sim", action="store_true", help="Skip hexagon-sim v81/v79 simulator runs")
    ap.add_argument("--skip-hygiene", action="store_true", help="Skip strict git repo hygiene checks")
    ap.add_argument(
        "--spdx-scope",
        choices=("v20", "changed", "all"),
        default="v20",
        help="SPDX enforcement scope (default: v20 subsystems + newly added files)",
    )
    ap.add_argument("--json", dest="json_out", help="Write structured JSON gate report to this path")
    ap.add_argument("--markdown", dest="md_out", help="Write Markdown summary report to this path")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()

    t0 = time.monotonic()
    repo_root = Path(args.repo_root).resolve()
    results: List[CheckResult] = []

    # Pillar 2: Native pure-Python ARM64 ELF64 + Vulkan vk_pb_* G1-G4 (< 1 s)
    if not args.skip_host:
        results.extend(audit_host_binaries(repo_root))
        results.append(audit_vk_pb_shaders(repo_root))

    # Pillars 1 & 3 (Docker batch): DSP static audits (v81+v79), C host unit tests, hexagon-sim
    if not (args.skip_dsp and args.skip_unit and args.skip_sim):
        results.extend(
            run_batched_docker_checks(
                repo_root=repo_root,
                run_dsp=not args.skip_dsp,
                run_unit=not args.skip_unit,
                run_sim=not args.skip_sim,
            )
        )

    # Pillar 3 (Python): hw_quant/{image,v6}/test_*.py
    if not args.skip_unit:
        results.extend(run_hw_quant_tests(repo_root))

    # Pillar 4: Strict Repo Hygiene
    if not args.skip_hygiene:
        results.append(audit_repo_hygiene(repo_root, spdx_scope=args.spdx_scope))

    elapsed = time.monotonic() - t0
    passed = bool(results) and all(r.passed for r in results)
    md = format_markdown_report(results, elapsed, passed)
    print(md)

    report = {
        "passed": passed,
        "elapsed_seconds": round(elapsed, 2),
        "repo_root": str(repo_root),
        "checks_passed": sum(1 for r in results if r.passed),
        "checks_total": len(results),
        "results": [asdict(r) for r in results],
    }
    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.md_out:
        mp = Path(args.md_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md, encoding="utf-8", newline="\n")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
