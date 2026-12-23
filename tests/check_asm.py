#!/usr/bin/env python3
"""Static Hexagon v79/v81/v85 assembly & ELF quality auditor for libq4_dsp_skel*.so.

Disassembles a Hexagon ELF (`.so`, `.o`, `.a`) via `hexagon-llvm-objdump`
(locally or inside WSL2 Docker `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`),
or parses a pre-generated disassembly text file, and audits:
  1. Target ELF architecture (Hexagon v79=0x79, v81=0x81, v85=0x85 via `--arch`).
  2. Hardware loop structure (`loop0`/`sp[1-3]loop0`/`loop1` -> `:endloop0`/`:endloop1`/`:endloop01`)
     plus advisory detection of backwards-branch software loops in hot kernels.
  3. Permanent 4-Hazard Hexagon LLVM 21 Silicon Audit Gate across all 3 skels:
     (a) ZERO HVX stack spills (`allocframe < 0xf80` on hot kernels + 0 `vmem(r29...)`
         inner-loop vector spills across the entire ELF + 0 inner-loop scalar spills in hot kernels).
     (b) ZERO `XQF32` untyped hazards (untyped permute/mux/combine/vmem spill reading a live
         `.qf32`/`.qf16` register without prior `.sf`/`.hf` conversion).
     (c) ZERO `<v81` (v79) `.cur->.qf32` spill hazards (`vX.cur = vmem(r29...)` stack reload
         or `.cur` reload paired with `.qf32`/`.qf16` arithmetic on `arch < 0x81`).
     (d) ZERO raw `0x5082` `qf16` constant miscompile traps (LLVM 21 `V6_vmpy_qf16_mix_hf`).
  4. Required ISA signatures for hot kernel families:
     - `hvx_dequant_iq` / IQ LUT dequant + GEMV: `loop0`+`:endloop0`, HVX `vmem`,
       `vgather` (for LUT kernels), `vrmpy`/`vdmpy`/`vmpy`/`vmpa`/`qf32`.
     - `hmx_gemm_v81` / HMX matrix engines: `loop0`+`:endloop0`, `mxmem(...):deep`.
     - `hvx_elem_v81` / HVX elementwise ops: `loop0`+`:endloop0`, HVX vector ops & `vmem`.
  5. Optional `.S` source cross-check (`--asm-dir`) ensuring exported `.globl` assembly
     symbols exist in the compiled ELF (guards against accidental C-ref fallback builds).
  6. VLIW packet density metrics (avg instructions/packet, dual-vmem load packets,
     `l2fetch` prefetch count, `allocframe` stack frame size).

Usage:
  python tests/check_asm.py dsp/build/libq4_dsp_skel.so --arch v81 --asm-dir dsp/asm --strict-needed --strict-qf32-phi
  python tests/check_asm.py dsp/build/libq4_dsp_skel_v79.so --arch v79 --asm-dir dsp/asm --strict-needed --strict-qf32-phi
  python tests/check_asm.py dsp/build/libq4_dsp_skel_v85.so --arch v85 --asm-dir dsp/asm --strict-needed --strict-qf32-phi
  python tests/check_asm.py --disasm dump.asm
  python tests/check_asm.py --self-test

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DOCKER_IMAGE = "ghcr.io/snapdragon-toolchain/arm64-android:v0.8"
DOCKER_HEXAGON_BIN = "/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin"
WSL_DISTRO = "Ubuntu"

SUPPORTED_ARCHES: Dict[str, int] = {"v79": 0x79, "v81": 0x81, "v85": 0x85}
ARCH_CODE_TO_NAME: Dict[int, str] = {v: k for k, v in SUPPORTED_ARCHES.items()}
HOT_ALLOCFRAME_LIMIT_BYTES = 0xF80  # 3968 B: HVX spill-frame guard on hot kernels

# Regexes tuned to LLVM 21 hexagon-llvm-objdump -d output:
#   00000000 <demo_loop>:
#          0:	20 c0 9d a0	a09dc020 { 	allocframe(#0x100) }
#         1c:	00 80 00 7f	7f008000 { 	nop
#         20:	00 c1 00 2f	2f00c100   	vtmp.h = vgather(r0,m0,v0.h).h }  :endloop0
RE_FUNC_HEADER = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
RE_INSN_LINE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+"
    r"(?:[0-9a-fA-F]{2}\s+){2,8}"      # raw bytes
    r"(?:[0-9a-fA-F]{8}\s+)?"          # optional 32-bit word column
    r"(.*)$"
)
# Also support simplified objdump without raw byte column (e.g. --no-show-raw-insn)
RE_INSN_NORAW = re.compile(r"^\s*([0-9a-fA-F]+):\s+(.*)$")

RE_LOOP0 = re.compile(r"\b(?:sp[123])?loop0\s*\(\s*(?:0x)?([0-9a-fA-F]+)\s*,", re.IGNORECASE)
RE_LOOP1 = re.compile(r"\bloop1\s*\(\s*(?:0x)?([0-9a-fA-F]+)\s*,", re.IGNORECASE)
RE_ENDLOOP0 = re.compile(r":endloop0(?:1)?\b", re.IGNORECASE)
RE_ENDLOOP1 = re.compile(r":endloop(?:0)?1\b", re.IGNORECASE)

RE_ALLOCFRAME = re.compile(r"\ballocframe\s*\(\s*(?:r\d+\s*,\s*)?#(0x[0-9a-fA-F]+|[0-9]+)\s*\)", re.IGNORECASE)

# Stack spills: any scalar/vector/predicate/matrix memory access relative to r29 (SP)
# or negative offset relative to r30 (FP). Positive r30 offsets are typically caller-passed
# stack arguments and tracked separately as advisory rather than spills.
RE_SP_SPILL = re.compile(
    r"\b(vmemu?|qmem|mxmem|memu?[bwdh]|memb_fifo|memh_fifo)\s*\(\s*r29\b",
    re.IGNORECASE,
)
RE_FP_NEG_SPILL = re.compile(
    r"\b(vmemu?|qmem|mxmem|memu?[bwdh])\s*\(\s*r30\s*\+\s*#-",
    re.IGNORECASE,
)
RE_CALL = re.compile(r"\bcallr?\s+", re.IGNORECASE)
RE_BRANCH_TARGET = re.compile(
    r"\b(?:jump|if\s*\([^)]+\)\s*jump)\s+(?:0x)?([0-9a-fA-F]+)\b",
    re.IGNORECASE,
)

# Instruction categories
RE_VMEM = re.compile(r"\bvmemu?\s*\(", re.IGNORECASE)
RE_VMEM_LOAD = re.compile(r"=\s*vmemu?\s*\(", re.IGNORECASE)
RE_VMEM_STORE = re.compile(r"\bvmemu?\s*\([^)]*\)\s*=", re.IGNORECASE)
RE_VGATHER = re.compile(r"\bvgather\s*\(", re.IGNORECASE)
RE_VSCATTER = re.compile(r"\bvscatter\s*\(", re.IGNORECASE)
RE_VRMPY = re.compile(r"\bv(?:r|d)?mpy(?:a|i|ie|ieo|io|acc|u)?\b|\bvmpa\b|\bvdmpy\b|\bvtmpy\b", re.IGNORECASE)
RE_HVX_OP = re.compile(
    r"\b(?:vmemu?|vgather|vscatter|vrmpy|vdmpy|vmpy|vmpa|vadd|vsub|vxor|vand|vor|"
    r"vshuff|vshuffe|vshuffo|vdeal|vpack|vunpacko?|vdelta|vrdelta|vror|vlut(?:16|32)?|vcvt|"
    r"vrnd|vmax|vmin|vcmp|vmux|vsplat|vextract|vinsert|vasr|vasl|vlsr|vcombine|"
    r"vswap|vabs|vavg|vnavg|vnormamt|vrsqrt|vrcp|vqf32|vqf16|vsf|vhf)\b",
    re.IGNORECASE,
)
RE_MXMEM = re.compile(r"\bmxmem\s*\(", re.IGNORECASE)
RE_MXMEM_DEEP = re.compile(r"\bmxmem\s*\([^)]*\)\s*:deep\b", re.IGNORECASE)
RE_MXMEM_WIDE = re.compile(r"\bmxmem\s*\([^)]*\)\s*:wide\b", re.IGNORECASE)
RE_HMX_OP = re.compile(
    r"\b(?:mxmem|activation\.[a-z0-9]+|weight\.[a-z0-9]+|bias\.[a-z0-9]+|"
    r"cvt\s*\(|mxclr|mxset|mxbase|release\s*\()",
    re.IGNORECASE,
)
RE_L2FETCH = re.compile(r"\bl2fetch\s*\(", re.IGNORECASE)
RE_DMA = re.compile(r"\bdm(?:start|link|wait|syncht|poll|pause|resume|cfg)\b", re.IGNORECASE)

# HEXAGON_Tools 21.0.04 Errata Checks (#16, #20):
# 1. Experimental -mhvx-ieee-fp arithmetic outputting `.sf` directly (e.g. `v0.sf = vadd(v1.sf,v2.sf)`)
#    silently returns 0.0 on v81dgb_1! Valid qf32->sf conversion (`v0.sf = v0.qf32`) is safe.
RE_ERRATA_HVX_IEEE_FP = re.compile(
    r"\bv\d+(?::\d+)?\.sf\s*[+-]?=\s*v(?:add|sub|mpy|dmpy|max|min|mpa|rmpy|fmpy|fma)\s*\(",
    re.IGNORECASE,
)
# 2. qf32 write (to detect llama.cpp#34016 Tools 21.0.04 qf32 branch-PHI miscompile risk)
RE_QF32_WRITE = re.compile(r"\b(v\d+)\.qf32\s*[+-]?=", re.IGNORECASE)
RE_QF32_TO_SF = re.compile(r"\b(v\d+)\.sf\s*=\s*(v\d+)\.qf32\b", re.IGNORECASE)
RE_VROR_ASSIGN = re.compile(r"\b(v\d+)\s*=\s*vror\s*\(\s*(v\d+)\s*,", re.IGNORECASE)
RE_VADD_QF32_PAIR = re.compile(
    r"\bv\d+\.qf32\s*=\s*vadd\s*\(\s*(v\d+)\.qf32\s*,\s*(v\d+)\.qf32\s*\)",
    re.IGNORECASE,
)
RE_VREG_DEF = re.compile(r"\b(v\d+)(?:\.[a-z0-9]+)?\s*=", re.IGNORECASE)
RE_COND_JUMP = re.compile(r"\bif\s*\([^)]+\)\s*jump(?:r)?\b", re.IGNORECASE)

# 3. SM8850 HMX wgt_ctrl 16-bit limit (#25): max 65535 B (K=1024 FP16/op); K=2048 single-op corrupts!
RE_IMM_REG_LOAD = re.compile(r"\b(r\d+)\s*=\s*##?(0x[0-9a-fA-F]+|[0-9]+)\b", re.IGNORECASE)
RE_HMX_WGT_MXMEM = re.compile(r"\bweight\.[a-z0-9]+\s*=\s*mxmem\s*\(\s*r\d+\s*,\s*(r\d+)\s*\)", re.IGNORECASE)

# 4. SM8850 clock drop trap (#25): HAP_power_set_mips_bw without MIPS drops core 2112 -> 1824 MHz
RE_CALL_MIPS_BW = re.compile(r"\bcall\s+.*<HAP_power_set_mips_bw>", re.IGNORECASE)
RE_ELF_NEEDED = re.compile(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", re.IGNORECASE)

# 5. Permanent LLVM 21 4-Hazard Silicon Audit Regexes:
#    - XQF32 untyped hazards: untyped vector ops reading live qf32/qf16 registers without .sf/.hf cvt
RE_QF_PAIR_WRITE = re.compile(r"\bv(\d+):(\d+)\.qf(?:32|16)\s*[+-]?=", re.IGNORECASE)
RE_QF_SINGLE_WRITE = re.compile(r"\b(v\d+)\.qf(?:32|16)\s*[+-]?=", re.IGNORECASE)
RE_QF_TO_IEEE = re.compile(r"\b(v\d+)\.(?:sf|hf)\s*=\s*(v\d+)\.qf(?:32|16)\b", re.IGNORECASE)
RE_VREG_PAIR_DEF = re.compile(r"\bv(\d+):(\d+)(?:\.[a-z0-9]+)?\s*[+-]?=", re.IGNORECASE)
RE_VREG_SINGLE_DEF = re.compile(r"\b(v\d+)(?:\.[a-z0-9]+)?\s*[+-]?=", re.IGNORECASE)
RE_UNTYPED_VOP_RHS = re.compile(
    r"=\s*(?:vror|vmux|vshuff|vshuffe|vshuffo|vdeal|vpack|vcombine|vswap|"
    r"vlalign|valign|vdelta|vrdelta)\s*\(([^)]*)\)",
    re.IGNORECASE,
)
RE_VMEM_SPILL_STORE = re.compile(
    r"\bvmemu?\s*\(\s*(?:r29\b|r30\s*\+\s*#-)[^)]*\)\s*=\s*(v\d+)(\.new)?\b",
    re.IGNORECASE,
)
RE_VREG_TOK = re.compile(r"\b(v\d+)(?::(\d+))?(?:\.[a-z0-9]+)?\b", re.IGNORECASE)
#    - <v81 (v79) .cur -> .qf32 spill hazard
RE_VCUR_LOAD = re.compile(r"\b(v\d+)\.cur\s*=\s*vmemu?\s*\(([^)]*)\)", re.IGNORECASE)
RE_QF_PRODUCER = re.compile(r"\.qf(?:32|16)\s*[+-]?=", re.IGNORECASE)
RE_QF_CONSUMER = re.compile(r"\.qf(?:32|16)\b", re.IGNORECASE)
#    - Raw 0x5082 qf16 constant miscompile trap (LLVM 21 V6_vmpy_qf16_mix_hf)
RE_RAW_QF16_5082 = re.compile(r"#(?:#)?0x(?:50825082|0*5082)\b", re.IGNORECASE)
RE_VREG_ZERO_INIT = re.compile(r"\b(v\d+)\s*=\s*#0\b", re.IGNORECASE)

# Default required hot kernel families (matched by regex against function names)
@dataclass
class KernelFamilyRule:
    name: str
    patterns: List[str]
    require_hw_loop: bool = True
    require_vmem: bool = False
    require_vgather: bool = False
    require_vrmpy_or_mpy: bool = False
    require_hmx_deep: bool = False
    require_hvx: bool = False
    forbid_inner_spills: bool = True
    forbid_inner_calls: bool = True


DEFAULT_FAMILY_RULES: List[KernelFamilyRule] = [
    KernelFamilyRule(
        name="hvx_dequant_iq",
        patterns=[
            r"hvx_dequant", r"dequant_iq", r"iq[1234]_(?:xxs|xs|s|m|nl).*hvx", r"gemv_iq",
            r"q4_hvx_vgather", r"q4_hvx_unpack", r"q4_hvx_dot_i8", r"q4_hvx_gemv",
            r"q4_hvx_.*(?:iq[1234]|q[234568]_[0k]|w[12346]_g)",
        ],
        require_hw_loop=True,
        require_vmem=True,
        require_vgather=True,
        require_vrmpy_or_mpy=True,
        require_hvx=True,
    ),
    KernelFamilyRule(
        name="hmx_gemm_v81",
        patterns=[r"hmx_gemm", r"hmx_matmul", r"hmx_mpy", r"hmx_deltanet", r"q4_hmx_"],
        require_hw_loop=True,
        require_hmx_deep=True,
    ),
    KernelFamilyRule(
        name="hvx_elem_v81",
        patterns=[
            r"hvx_elem", r"hvx_rmsnorm", r"hvx_rope", r"hvx_sigmoid", r"hvx_silu",
            r"hvx_swiglu", r"hvx_softmax", r"hvx_topk", r"hvx_hc_", r"hvx_ple_",
            r"hvx_conv1d", r"q4_hvx_sum_sq", r"q4_hvx_vec_add", r"q4_hvx_fwht",
            r"q4_hvx_dot_(?:f16|bf16)",
        ],
        require_hw_loop=True,
        require_vmem=True,
        require_hvx=True,
    ),
]


@dataclass
class Packet:
    start_addr: int
    end_addr: int
    insns: List[Tuple[int, str]] = field(default_factory=list)
    endloop0: bool = False
    endloop1: bool = False

    @property
    def n_insns(self) -> int:
        return sum(1 for _, txt in self.insns if txt.strip() and txt.strip().lower() != "nop")

    @property
    def n_vmem_loads(self) -> int:
        return sum(1 for _, txt in self.insns if RE_VMEM_LOAD.search(txt))

    @property
    def has_vmem_ld_st_overlap(self) -> bool:
        has_ld = any(RE_VMEM_LOAD.search(txt) for _, txt in self.insns)
        has_st = any(RE_VMEM_STORE.search(txt) for _, txt in self.insns)
        return has_ld and has_st


@dataclass
class LoopInfo:
    kind: str  # "loop0", "loop1", "sw_backbranch"
    setup_addr: int
    start_addr: int
    end_addr: int
    is_innermost: bool = True
    packet_count: int = 0
    insn_count: int = 0
    dual_vmem_load_packets: int = 0
    spills: List[Dict[str, str]] = field(default_factory=list)
    calls: List[Dict[str, str]] = field(default_factory=list)
    vmem_count: int = 0
    vgather_count: int = 0
    vrmpy_count: int = 0
    mxmem_count: int = 0
    mxmem_deep_count: int = 0
    hvx_count: int = 0
    l2fetch_count: int = 0
    dma_count: int = 0


@dataclass
class FunctionAudit:
    name: str
    addr: int
    packet_count: int
    total_insns: int
    avg_insns_per_pkt: float
    allocframe_bytes: int
    hw_loops: List[LoopInfo]
    sw_loops: List[LoopInfo]
    total_vmem: int
    total_vgather: int
    total_vrmpy: int
    total_mxmem: int
    total_mxmem_deep: int
    total_hvx: int
    total_l2fetch: int
    total_dma: int
    dual_vmem_load_packets: int
    ld_st_overlap_packets: int
    ieee_fp_errata: List[Dict[str, str]]
    wgt_ctrl_overflow: List[Dict[str, str]]
    qf32_vror_errata: List[Dict[str, str]]
    xqf32_untyped_hazards: List[Dict[str, str]]
    cur_qf32_hazards: List[Dict[str, str]]
    raw_qf16_5082_traps: List[Dict[str, str]]
    qf32_branch_risks: int
    calls_mips_bw: bool
    inner_spills: int
    inner_vector_spills: int
    outer_spills: int
    inner_calls: int
    families: List[str] = field(default_factory=list)
    from_asm_source: bool = False
    status: str = "INFO"
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def to_wsl_path(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return s.replace("\\", "/")


def run_tool_in_docker(elf_path: Path, cmd_inside: str) -> Tuple[int, str, str]:
    parent_wsl = to_wsl_path(elf_path.parent)
    docker_cmd = [
        "wsl", "-d", WSL_DISTRO, "--",
        "docker", "run", "-i", "--rm",
        "-v", f"{parent_wsl}:/target:ro",
        DOCKER_IMAGE,
        "bash", "-s",
    ]
    script = cmd_inside.replace("\r", "")
    proc = subprocess.run(
        docker_cmd,
        input=script.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", errors="replace"),
        proc.stderr.decode("utf-8", errors="replace"),
    )


def find_local_tool(candidates: Sequence[str]) -> Optional[str]:
    for c in candidates:
        found = shutil.which(c)
        if found:
            return found
    return None


def _detect_mcpu_from_readelf(readelf_text: str, requested_arch: str = "auto") -> str:
    if requested_arch in SUPPORTED_ARCHES:
        return f"hexagon{requested_arch}"
    _, _, code = check_elf_arch(readelf_text, expected_arch="auto")
    if code in ARCH_CODE_TO_NAME:
        return f"hexagon{ARCH_CODE_TO_NAME[code]}"
    return "hexagonv81"


def disassemble_elf(
    elf_path: Path,
    use_docker: Optional[bool] = None,
    arch: str = "auto",
) -> Tuple[str, str]:
    """Return (disasm_text, readelf_header_text) using arch-matched --mcpu=hexagonv{79,81,85}."""
    local_objdump = find_local_tool(["hexagon-llvm-objdump", "hexagon-objdump"])
    local_readelf = find_local_tool(["hexagon-llvm-readelf", "hexagon-readelf", "llvm-readelf", "readelf"])

    if use_docker is False or (use_docker is None and local_objdump is not None):
        if not local_objdump:
            raise RuntimeError("No local hexagon-llvm-objdump/hexagon-objdump found; omit --no-docker.")
        hdr = ""
        if local_readelf:
            rc_h = subprocess.run(
                [local_readelf, "-h", "-d", str(elf_path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
            )
            hdr = rc_h.stdout
        mcpu = _detect_mcpu_from_readelf(hdr, arch)
        rc_d = subprocess.run(
            [local_objdump, "-d", f"--mcpu={mcpu}", "--mattr=+hvx-length128b,+hmx", str(elf_path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
        )
        if rc_d.returncode != 0:
            rc_d = subprocess.run(
                [local_objdump, "-d", f"--mcpu={mcpu}", str(elf_path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
            )
        if rc_d.returncode != 0:
            raise RuntimeError(f"objdump failed ({rc_d.returncode}): {rc_d.stderr.strip()}")
        return rc_d.stdout, hdr

    fname = elf_path.name
    # Query ELF header + dynamic section FIRST so objdump uses the exact matching --mcpu!
    rc_h, hdr_out, _ = run_tool_in_docker(
        elf_path,
        f"{DOCKER_HEXAGON_BIN}/hexagon-llvm-readelf -h -d \"/target/{fname}\" 2>&1 || true\n",
    )
    mcpu = _detect_mcpu_from_readelf(hdr_out, arch)
    dis_script = f"""
OBJ={DOCKER_HEXAGON_BIN}/hexagon-llvm-objdump
if [ ! -x "$OBJ" ]; then OBJ=$(command -v hexagon-objdump || command -v hexagon-llvm-objdump); fi
"$OBJ" -d --mcpu={mcpu} --mattr=+hvx-length128b,+hmx "/target/{fname}" 2>/tmp/err.txt || \
"$OBJ" -d --mcpu={mcpu} "/target/{fname}" 2>/tmp/err.txt || \
"$OBJ" -d "/target/{fname}" 2>/tmp/err.txt || {{ cat /tmp/err.txt >&2; exit 1; }}
"""
    rc_d, dis_out, dis_err = run_tool_in_docker(elf_path, dis_script)
    if rc_d != 0 or not dis_out.strip():
        raise RuntimeError(f"Docker disassembly failed (rc={rc_d}): {dis_err.strip()}")
    return dis_out, hdr_out


def check_elf_arch(
    readelf_text: str,
    expected_arch: str = "auto",
) -> Tuple[Optional[bool], str, Optional[int]]:
    """Verify ELF header indicates Hexagon v79 (0x79), v81 (0x81), or v85 (0x85)."""
    if not readelf_text.strip():
        code = SUPPORTED_ARCHES.get(expected_arch) if expected_arch in SUPPORTED_ARCHES else None
        return None, "ELF header unavailable (--disasm mode)", code
    machine_ok = bool(re.search(r"Machine:\s+.*Hexagon", readelf_text, re.IGNORECASE))
    flags_m = re.search(r"Flags:\s+0x([0-9a-fA-F]+)(.*)", readelf_text, re.IGNORECASE)
    if not machine_ok:
        return False, "ELF Machine is not Qualcomm Hexagon", None
    if not flags_m:
        return None, "Hexagon ELF confirmed, Flags field not parsed", None
    flags_val = int(flags_m.group(1), 16)
    mach_bits = flags_val & 0x3FF
    extra = flags_m.group(2).strip()
    if expected_arch in SUPPORTED_ARCHES:
        want = SUPPORTED_ARCHES[expected_arch]
        if mach_bits == want or expected_arch in extra.lower():
            return True, f"Hexagon {expected_arch} confirmed (Flags=0x{flags_val:x} {extra})".strip(), want
        return False, f"Expected Hexagon {expected_arch} (0x{want:x}), got Flags=0x{flags_val:x} (mach=0x{mach_bits:x} {extra})", mach_bits
    # auto mode: accept supported triple-ELF targets (v79, v81, v85)
    if mach_bits in ARCH_CODE_TO_NAME:
        aname = ARCH_CODE_TO_NAME[mach_bits]
        return True, f"Hexagon {aname} confirmed (Flags=0x{flags_val:x} {extra})".strip(), mach_bits
    for aname, code in SUPPORTED_ARCHES.items():
        if aname in extra.lower():
            return True, f"Hexagon {aname} confirmed (Flags=0x{flags_val:x} {extra})".strip(), code
    return (
        False,
        f"Expected Hexagon v79/v81/v85 (0x79/0x81/0x85), got Flags=0x{flags_val:x} (mach=0x{mach_bits:x} {extra})",
        mach_bits,
    )


def check_elf_v81(readelf_text: str) -> Tuple[Optional[bool], str]:
    """Backwards-compatible wrapper verifying Hexagon v81."""
    ok, msg, _ = check_elf_arch(readelf_text, expected_arch="v81")
    return ok, msg


def check_elf_needed(readelf_text: str) -> List[str]:
    """Extract DT_NEEDED shared libs (Android 16 cDSP unsigned PD requires ZERO NEEDED libs per #25)."""
    return RE_ELF_NEEDED.findall(readelf_text) if readelf_text else []


def audit_dsp_sources_errata(src_dir: Optional[Path]) -> Tuple[List[str], List[str]]:
    """Static source-level audit encoding SM8850 silicon errata (#25) & 5-pillar safety net (#23).

    Checks:
      1. uDMA `dccleaninva` (L1-only) used without full `qurt_mem_cache_clean(..., FLUSH_INVALIDATE, DCACHE)`
         -> causes silent descriptor skip when reusing `dstate=0` on SM8850!
      2. uDMA descriptors allocated in VTCM (`vtcm` symbol) -> crashes with `0x8000040d` (must live in DDR!).
      3. `HAP_power_set_mips_bw` call -> drops core clock from 2,112 MHz to 1,824 MHz when MIPS unset.
      4. `HMX_SUPPORT_DEPTH`/`HMX_SUPPORT_SPATIAL` gating -> both return 0 on SM8850 even when HMX works.
      5. HMX `wgt_ctrl` literal > 65535 (16-bit field -> max K=1024 FP16 per op; K=2048 corrupts).
      6. Spin-wait loops inside `q4_dsp_main.c` missing watchdog pcycle guard (`#23`).
    """
    errors: List[str] = []
    warnings: List[str] = []
    if not src_dir or not src_dir.exists():
        return errors, warnings

    re_clean_full = re.compile(r"qurt_mem_cache_clean\s*\([^;]*FLUSH_INVALIDATE[^;]*DCACHE", re.DOTALL)
    re_dccleaninva = re.compile(r"\bdccleaninva\b")
    re_udma_use = re.compile(r"\b(?:dmstart|qurt_user_dma|qurt_dma_desc|dstate)\b")
    re_hvx_lock = re.compile(r"\bqurt_hvx_lock\b")
    re_mips_bw = re.compile(r"\bHAP_power_set_mips_bw\b")
    re_hmx_cap_gate = re.compile(r"\bHMX_SUPPORT_(?:DEPTH|SPATIAL)\b")
    re_wgt_ctrl_lit = re.compile(r"wgt_ctrl\s*=\s*(?:0x([0-9a-fA-F]+)|(\d+))")
    re_vtcm_desc = re.compile(r"dmstart\s*\([^)]*vtcm", re.IGNORECASE)

    files = sorted(
        p for p in src_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".c", ".h", ".s") and "build" not in p.parts and "tests_sim" not in p.parts
    )
    all_text = ""
    for p in files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        # Strip // and /* */ comments to avoid flagging documentation notes about the errata!
        no_cmt = re.sub(r"/\*.*?\*/", "", txt, flags=re.DOTALL)
        no_cmt = re.sub(r"//[^\n]*", "", no_cmt)
        rel = p.relative_to(src_dir).as_posix()
        all_text += "\n" + no_cmt

        if re_udma_use.search(no_cmt) and re_dccleaninva.search(no_cmt) and not re_clean_full.search(no_cmt):
            errors.append(
                f"{rel}: uses L1-only `dccleaninva` with uDMA without `qurt_mem_cache_clean(..., FLUSH_INVALIDATE, DCACHE)` "
                "(SM8850 errata #25: stale dstate=1 causes silent skip!)"
            )
        if re_vtcm_desc.search(no_cmt):
            errors.append(f"{rel}: appears to pass VTCM descriptor to `dmstart` (SM8850 errata #25: 0x8000040d — must be in DDR!)")
        if re_mips_bw.search(no_cmt):
            errors.append(f"{rel}: calls `HAP_power_set_mips_bw` (SM8850 errata #25: drops core 2112 -> 1824 MHz; use DCVS_v3 MAX + CENG_bus MAX + HMX_v2 EXP_MAX!)")
        if re_hmx_cap_gate.search(no_cmt):
            warnings.append(f"{rel}: references HMX_SUPPORT_DEPTH/SPATIAL (reads 0 on SM8850 even though HMX works per #25)")
        for mw in re_wgt_ctrl_lit.finditer(no_cmt):
            val = int(mw.group(1), 16) if mw.group(1) else int(mw.group(2))
            # Lower 16 bits encode byte count; check if caller passed > 65535 without chaining K=1024
            if val > 0xFFFF and (val & 0xFFFF) == 0:
                warnings.append(f"{rel}: wgt_ctrl literal 0x{val:x} > 65535 (check 16-bit K=1024 FP16 limit per #25)")
        if "dma_engine" in p.name and re_udma_use.search(no_cmt) and not re_clean_full.search(no_cmt):
            warnings.append(
                f"{rel}: uDMA code lacks `qurt_mem_cache_clean(..., FLUSH_INVALIDATE, DCACHE)` — ensure descriptors are flushed before reusing dstate=0 (#25)"
            )
        if p.name == "q4_dsp_main.c" and "while" in no_cmt and not re.search(r"watchdog|pcycles|max_spin|abort", no_cmt, re.IGNORECASE):
            warnings.append(f"{rel}: ring-buffer spin loop should include <1s pcycle watchdog + abort flag (#23)")
        # NG-ISA-10 (#71): FASTRPC_MAP_FD + HAP_mmap_get is WB-cached in Hexagon non-snooped L1D/L2
        if p.name == "q4_dsp_main.c" and "cmd_head" in no_cmt and not re.search(r"q4_dcache_(?:invalidate|clean|flush_inv)|qurt_mem_cache_clean", no_cmt):
            errors.append(
                f"{rel}: polls ring->cmd_head without q4_dcache_invalidate/qurt_mem_cache_clean "
                "(NG-ISA-10 #71: FASTRPC_MAP_FD is WB-cached on Hexagon v81!)"
            )
        if p.name == "moe_fused.c" and "host_ready_bitmap" in no_cmt and not re.search(r"q4_dcache_(?:invalidate|flush_inv).*host_ready_bitmap|q4_dcache_(?:invalidate|flush_inv)\s*\(\s*(?:&mb->|mb\b|\(const void \*\)\s*&?mb)", no_cmt, re.DOTALL):
            warnings.append(f"{rel}: verify miss_mb host_ready_bitmap line is DCACHE-invalidated on poll (NG-ISA-10 #71)")

    if re_udma_use.search(all_text) and not re_hvx_lock.search(all_text):
        errors.append("uDMA referenced in dsp/ without any `qurt_hvx_lock` call (SM8850 errata #25: 0x8000040d!)")
    return errors, warnings


def scan_asm_source_symbols(asm_dir: Optional[Path]) -> Dict[str, str]:
    """Return {symbol_name: filename} for all `.globl` / `.global` symbols in `.S`/`.s` files."""
    syms: Dict[str, str] = {}
    if not asm_dir or not asm_dir.exists():
        return syms
    re_globl = re.compile(r"^\s*\.(?:globl|global)\s+([A-Za-z_.$][A-Za-z0-9_.$]*)", re.MULTILINE)
    for p in sorted(asm_dir.rglob("*")):
        if p.suffix.lower() == ".s" and p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace")
            for m in re_globl.finditer(text):
                syms[m.group(1)] = str(p.relative_to(asm_dir))
    return syms


def parse_disassembly(text: str) -> List[Tuple[str, int, List[Packet]]]:
    """Parse hexagon-llvm-objdump disassembly into [(func_name, func_addr, packets)]."""
    functions: List[Tuple[str, int, List[Packet]]] = []
    cur_name: Optional[str] = None
    cur_addr: int = 0
    cur_packets: List[Packet] = []
    cur_pkt: Optional[Packet] = None

    def flush_pkt() -> None:
        nonlocal cur_pkt
        if cur_pkt is not None:
            cur_packets.append(cur_pkt)
            cur_pkt = None

    def flush_func() -> None:
        nonlocal cur_name, cur_packets
        flush_pkt()
        if cur_name is not None and cur_packets:
            functions.append((cur_name, cur_addr, cur_packets))
        cur_name = None
        cur_packets = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line:
            continue
        if line.startswith("Disassembly of section"):
            flush_func()
            continue
        mh = RE_FUNC_HEADER.match(line)
        if mh:
            flush_func()
            cur_addr = int(mh.group(1), 16)
            cur_name = mh.group(2)
            continue
        if cur_name is None:
            continue

        mi = RE_INSN_LINE.match(line)
        if not mi:
            mi = RE_INSN_NORAW.match(line)
        if not mi:
            continue

        addr = int(mi.group(1), 16)
        body = mi.group(2).strip()
        if not body or body.startswith("..."):
            continue

        starts_pkt = "{" in body
        ends_pkt = "}" in body
        has_el0 = bool(RE_ENDLOOP0.search(body))
        has_el1 = bool(RE_ENDLOOP1.search(body))

        # Strip packet braces and trailing :endloop markers / comments to get pure instruction text
        clean = body
        if "//" in clean:
            clean = clean.split("//", 1)[0]
        clean = re.sub(r":endloop(?:01|0|1)\b", "", clean, flags=re.IGNORECASE)
        clean = clean.replace("{", " ").replace("}", " ").strip()

        if starts_pkt:
            flush_pkt()
            cur_pkt = Packet(start_addr=addr, end_addr=addr)
        elif cur_pkt is None:
            # Single-line instruction outside explicit braces (e.g. .word / pseudo / simplified asm)
            cur_pkt = Packet(start_addr=addr, end_addr=addr)

        cur_pkt.end_addr = addr
        if clean:
            # Split semicolon-delimited multi-insn lines if someone passed simplified dump
            for part in clean.split(";"):
                pt = part.strip()
                if pt:
                    cur_pkt.insns.append((addr, pt))
        if has_el0:
            cur_pkt.endloop0 = True
        if has_el1:
            cur_pkt.endloop1 = True

        if ends_pkt:
            flush_pkt()

    flush_func()
    return functions


def _expand_vregs(expr: str) -> List[str]:
    regs: List[str] = []
    for m in RE_VREG_TOK.finditer(expr):
        r0 = m.group(1).lower()
        regs.append(r0)
        if m.group(2):
            regs.append(f"v{m.group(2)}")
    return regs


def audit_function(
    name: str,
    addr: int,
    packets: List[Packet],
    asm_syms: Dict[str, str],
    rules: Sequence[KernelFamilyRule],
    arch_code: Optional[int] = None,
) -> FunctionAudit:
    # Map packet indices
    alloc_bytes = 0
    total_insns = 0
    total_vmem = 0
    total_vgather = 0
    total_vrmpy = 0
    total_mxmem = 0
    total_mxmem_deep = 0
    total_hvx = 0
    total_l2fetch = 0
    total_dma = 0
    dual_vmem = 0
    ld_st_ov = 0
    ieee_fp_errata: List[Dict[str, str]] = []
    wgt_ctrl_overflow: List[Dict[str, str]] = []
    qf32_vror_errata: List[Dict[str, str]] = []
    xqf32_untyped_hazards: List[Dict[str, str]] = []
    cur_qf32_hazards: List[Dict[str, str]] = []
    raw_qf16_5082_traps: List[Dict[str, str]] = []
    known_reg_imm: Dict[str, int] = {}
    live_qf32: set[str] = set()
    live_qf_any: set[str] = set()  # Intra-block live qf32/qf16 regs for XQF32 hazard audit
    vror_raw_regs: set[str] = set()
    qf32_branch_risks = 0
    calls_mips_bw = False

    loop0_setups: List[Tuple[int, int]] = []  # (setup_addr, target_addr)
    loop1_setups: List[Tuple[int, int]] = []
    endloop0_addrs: List[int] = []
    endloop1_addrs: List[int] = []
    sw_backedges: List[Tuple[int, int]] = []  # (target_addr, branch_addr)

    # Pre-scan branch targets so intra-block live_qf_any resets at CFG merge points (zero false positives)
    branch_targets: set[int] = set()
    for pkt in packets:
        for _, insn in pkt.insns:
            mb = RE_BRANCH_TARGET.search(insn)
            if mb:
                branch_targets.add(int(mb.group(1), 16))
            m0 = RE_LOOP0.search(insn)
            if m0:
                branch_targets.add(int(m0.group(1), 16))
            m1 = RE_LOOP1.search(insn)
            if m1:
                branch_targets.add(int(m1.group(1), 16))

    for pkt in packets:
        if pkt.start_addr in branch_targets:
            live_qf_any.clear()
        total_insns += pkt.n_insns
        if pkt.n_vmem_loads >= 2:
            dual_vmem += 1
        if pkt.has_vmem_ld_st_overlap:
            ld_st_ov += 1
        if pkt.endloop0:
            endloop0_addrs.append(pkt.end_addr)
        if pkt.endloop1:
            endloop1_addrs.append(pkt.end_addr)

        # VLIW packet semantics: check all source reads against pre-packet live_qf_any BEFORE updates!
        pkt_qf_add: set[str] = set()
        pkt_qf_clear: set[str] = set()
        pkt_has_call_or_jump = False
        pkt_cur_loads: List[Tuple[int, str, str, bool]] = []  # (addr, vreg, mem_expr, is_stack)
        pkt_qf_ops: List[Tuple[int, str]] = []
        pkt_new_spill_stores: List[Tuple[int, str, str]] = []  # (addr, vreg, insn)

        pkt_cond_jmp = False
        for iaddr, insn in pkt.insns:
            ma = RE_ALLOCFRAME.search(insn)
            if ma:
                alloc_bytes = max(alloc_bytes, int(ma.group(1), 0))
            m0 = RE_LOOP0.search(insn)
            if m0:
                loop0_setups.append((iaddr, int(m0.group(1), 16)))
            m1 = RE_LOOP1.search(insn)
            if m1:
                loop1_setups.append((iaddr, int(m1.group(1), 16)))
            mb = RE_BRANCH_TARGET.search(insn)
            if mb:
                tgt = int(mb.group(1), 16)
                if addr <= tgt <= iaddr:
                    sw_backedges.append((tgt, iaddr))
                pkt_has_call_or_jump = True
            if RE_CALL.search(insn):
                pkt_has_call_or_jump = True
            if RE_ERRATA_HVX_IEEE_FP.search(insn):
                ieee_fp_errata.append({"addr": f"0x{iaddr:x}", "insn": insn})
            # Hazard 4: raw 0x5082 qf16 constant miscompile trap (LLVM 21 V6_vmpy_qf16_mix_hf)
            if RE_RAW_QF16_5082.search(insn):
                raw_qf16_5082_traps.append({"addr": f"0x{iaddr:x}", "insn": insn})
            # Track simple constant loads into scalar regs to catch HMX wgt_ctrl > 65535 (#25)
            mr = RE_IMM_REG_LOAD.search(insn)
            if mr and "mem" not in insn.lower():
                reg_k = mr.group(1).lower()
                raw_n = mr.group(2)
                known_reg_imm[reg_k] = int(raw_n, 0)
            mw = RE_HMX_WGT_MXMEM.search(insn)
            if mw:
                ctrl_reg = mw.group(1).lower()
                if ctrl_reg in known_reg_imm and known_reg_imm[ctrl_reg] > 0xFFFF:
                    wgt_ctrl_overflow.append({
                        "addr": f"0x{iaddr:x}",
                        "reg": ctrl_reg,
                        "val": f"0x{known_reg_imm[ctrl_reg]:x}",
                        "insn": insn,
                    })
            if RE_CALL_MIPS_BW.search(insn):
                calls_mips_bw = True

            # Hazard 2: XQF32 untyped ops reading pre-packet live qf32/qf16 regs
            m_untyped = RE_UNTYPED_VOP_RHS.search(insn)
            if m_untyped:
                src_regs = _expand_vregs(m_untyped.group(1))
                bad_regs = [r for r in src_regs if r in live_qf_any]
                if bad_regs:
                    xqf32_untyped_hazards.append({
                        "addr": f"0x{iaddr:x}",
                        "regs": ",".join(sorted(set(bad_regs))),
                        "insn": insn,
                    })
            m_vsp = RE_VMEM_SPILL_STORE.search(insn)
            if m_vsp:
                sreg = m_vsp.group(1).lower()
                is_new = bool(m_vsp.group(2))
                if is_new:
                    pkt_new_spill_stores.append((iaddr, sreg, insn))
                elif sreg in live_qf_any:
                    xqf32_untyped_hazards.append({
                        "addr": f"0x{iaddr:x}",
                        "regs": sreg,
                        "insn": insn,
                    })

            # Hazard 3: collect .cur loads & .qf32/.qf16 ops in this packet for <v81 check
            m_cur = RE_VCUR_LOAD.search(insn)
            if m_cur:
                creg = m_cur.group(1).lower()
                mexpr = m_cur.group(2)
                is_stk = bool(re.search(r"\br29\b|\br30\s*\+\s*#-", mexpr, re.IGNORECASE))
                pkt_cur_loads.append((iaddr, creg, mexpr, is_stk))
            if RE_QF_PRODUCER.search(insn) or RE_QF_CONSUMER.search(insn):
                pkt_qf_ops.append((iaddr, insn))

            # Queue destination updates for live_qf_any (applied at end of packet)
            m_qcvt = RE_QF_TO_IEEE.search(insn)
            if m_qcvt:
                pkt_qf_clear.add(m_qcvt.group(1).lower())
            else:
                m_qp = RE_QF_PAIR_WRITE.search(insn)
                if m_qp:
                    pkt_qf_add.add(f"v{m_qp.group(1)}")
                    pkt_qf_add.add(f"v{m_qp.group(2)}")
                else:
                    m_qs = RE_QF_SINGLE_WRITE.search(insn)
                    if m_qs:
                        pkt_qf_add.add(m_qs.group(1).lower())
                    else:
                        m_vp = RE_VREG_PAIR_DEF.search(insn)
                        if m_vp:
                            pkt_qf_clear.add(f"v{m_vp.group(1)}")
                            pkt_qf_clear.add(f"v{m_vp.group(2)}")
                        else:
                            m_vs = RE_VREG_SINGLE_DEF.search(insn)
                            if m_vs:
                                pkt_qf_clear.add(m_vs.group(1).lower())
                            elif RE_VREG_ZERO_INIT.search(insn):
                                pkt_qf_clear.add(RE_VREG_ZERO_INIT.search(insn).group(1).lower())

            mc = RE_QF32_TO_SF.search(insn)
            if mc:
                live_qf32.discard(mc.group(2).lower())
                live_qf32.discard(mc.group(1).lower())
                vror_raw_regs.discard(mc.group(1).lower())
            else:
                mvq = RE_VADD_QF32_PAIR.search(insn)
                if mvq and (
                    mvq.group(1).lower() in vror_raw_regs
                    or mvq.group(2).lower() in vror_raw_regs
                ):
                    qf32_vror_errata.append({"addr": f"0x{iaddr:x}", "insn": insn})
                mvr = RE_VROR_ASSIGN.search(insn)
                if mvr:
                    vror_raw_regs.add(mvr.group(1).lower())
                else:
                    mvd = RE_VREG_DEF.search(insn)
                    if mvd:
                        vror_raw_regs.discard(mvd.group(1).lower())
                mq = RE_QF32_WRITE.search(insn)
                if mq:
                    live_qf32.add(mq.group(1).lower())
            if RE_COND_JUMP.search(insn):
                pkt_cond_jmp = True

            if RE_VMEM.search(insn):
                total_vmem += 1
            if RE_VGATHER.search(insn):
                total_vgather += 1
            if RE_VRMPY.search(insn):
                total_vrmpy += 1
            if RE_MXMEM.search(insn):
                total_mxmem += 1
            if RE_MXMEM_DEEP.search(insn):
                total_mxmem_deep += 1
            if RE_HVX_OP.search(insn):
                total_hvx += 1
            if RE_L2FETCH.search(insn):
                total_l2fetch += 1
            if RE_DMA.search(insn):
                total_dma += 1

        # Check .new spill stores against same-packet qf32/qf16 producers (VLIW .new reads same-pkt write!)
        for sp_addr, sp_reg, sp_insn in pkt_new_spill_stores:
            if sp_reg in pkt_qf_add:
                xqf32_untyped_hazards.append({
                    "addr": f"0x{sp_addr:x}",
                    "regs": sp_reg,
                    "insn": sp_insn,
                })

        # Apply packet-end live_qf_any updates
        live_qf_any.difference_update(pkt_qf_clear)
        live_qf_any.update(pkt_qf_add)
        if pkt_has_call_or_jump:
            live_qf_any.clear()

        # Hazard 3 (<v81 / v79): .cur -> .qf32/.qf16 spill/forward hazard (LLVM #204825):
        #   (a) ANY .cur load feeding a .qf32/.qf16 INPUT operand in the same packet (e.g. vadd(vN.qf32, ...), vM.sf = vN.qf32), OR
        #   (b) Stack-spill .cur reload (vN.cur = vmem(r29/r30#-)) consumed by ANY .qf32/.qf16 op in the same packet.
        # Note: non-stack IEEE .cur loads feeding .sf/.hf inputs (e.g. v4.cur = vmem(r1++#1) | v6.qf32 = vmpy(v4.sf, v10.sf))
        # and non-qf predicate reloads across calls are valid on v79 and MUST NOT false-positive.
        if arch_code is not None and arch_code < 0x81 and pkt_cur_loads and pkt_qf_ops:
            for c_addr, c_reg, c_mexpr, is_stk in pkt_cur_loads:
                c_num = c_reg[1:]
                qf_in_re = re.compile(
                    rf"\b(?:v{c_num}|v\d+:{c_num}|v{c_num}:\d+)\.qf(?:32|16)\b",
                    re.IGNORECASE,
                )
                any_in_re = re.compile(
                    rf"\b(?:v{c_num}|v\d+:{c_num}|v{c_num}:\d+)(?:\.(?:qf32|qf16|hf|sf))?\b",
                    re.IGNORECASE,
                )
                for q_addr, q_insn in pkt_qf_ops:
                    rhs = q_insn.split("=", 1)[1] if "=" in q_insn else q_insn
                    if qf_in_re.search(rhs):
                        cur_qf32_hazards.append({
                            "addr": f"0x{q_addr:x}",
                            "kind": "cur_to_qf32",
                            "insn": f"{c_reg}.cur = vmem({c_mexpr}) | {q_insn}",
                        })
                    elif is_stk and any_in_re.search(rhs):
                        cur_qf32_hazards.append({
                            "addr": f"0x{q_addr:x}",
                            "kind": "cur_stack_to_qf",
                            "insn": f"{c_reg}.cur = vmem({c_mexpr}) | {q_insn}",
                        })

        if pkt_cond_jmp and live_qf32:
            qf32_branch_risks += 1

    # Match each loop0/loop1 setup to its corresponding endloop address (>= target)
    hw_loops: List[LoopInfo] = []
    seen_ranges: set[Tuple[str, int, int]] = set()
    for kind, setups, ends in (
        ("loop0", loop0_setups, sorted(endloop0_addrs)),
        ("loop1", loop1_setups, sorted(endloop1_addrs)),
    ):
        for s_addr, t_addr in setups:
            # First endloop at or after loop start target
            match_end = next((e for e in ends if e >= t_addr), None)
            if match_end is not None:
                key = (kind, t_addr, match_end)
                if key not in seen_ranges:
                    seen_ranges.add(key)
                    hw_loops.append(LoopInfo(kind=kind, setup_addr=s_addr, start_addr=t_addr, end_addr=match_end))

    # Deduplicate software loops (ignoring backedges identical to hw loops)
    hw_span = {(l.start_addr, l.end_addr) for l in hw_loops}
    sw_loops: List[LoopInfo] = []
    seen_sw: set[Tuple[int, int]] = set()
    for tgt, br in sw_backedges:
        if (tgt, br) not in hw_span and (tgt, br) not in seen_sw:
            seen_sw.add((tgt, br))
            sw_loops.append(LoopInfo(kind="sw_backbranch", setup_addr=br, start_addr=tgt, end_addr=br))

    all_loops = hw_loops + sw_loops
    # Mark innermost vs outer loops
    for i, li in enumerate(all_loops):
        for j, lj in enumerate(all_loops):
            if i == j:
                continue
            if (lj.start_addr >= li.start_addr and lj.end_addr <= li.end_addr) and (
                lj.start_addr > li.start_addr or lj.end_addr < li.end_addr
            ):
                li.is_innermost = False
                break
        # Note: if loop0 and loop1 share exact same [start, end] (:endloop01), loop0 is innermost
        if li.kind == "loop1" and any(
            lj.kind == "loop0" and lj.start_addr == li.start_addr and lj.end_addr == li.end_addr
            for lj in hw_loops
        ):
            li.is_innermost = False

    # Populate stats for each loop
    for lp in all_loops:
        for pkt in packets:
            if pkt.end_addr < lp.start_addr or pkt.start_addr > lp.end_addr:
                continue
            lp.packet_count += 1
            lp.insn_count += pkt.n_insns
            if pkt.n_vmem_loads >= 2:
                lp.dual_vmem_load_packets += 1
            for iaddr, insn in pkt.insns:
                if iaddr < lp.start_addr or iaddr > lp.end_addr:
                    continue
                msp = RE_SP_SPILL.search(insn)
                if msp:
                    op = msp.group(1).lower()
                    lp.spills.append({
                        "addr": f"0x{iaddr:x}",
                        "kind": "vector_sp" if op.startswith(("vmem", "qmem", "mxmem")) else "scalar_sp",
                        "insn": insn,
                    })
                else:
                    mfp = RE_FP_NEG_SPILL.search(insn)
                    if mfp:
                        op = mfp.group(1).lower()
                        lp.spills.append({
                            "addr": f"0x{iaddr:x}",
                            "kind": "vector_fp" if op.startswith(("vmem", "qmem", "mxmem")) else "scalar_fp",
                            "insn": insn,
                        })
                if RE_CALL.search(insn):
                    lp.calls.append({"addr": f"0x{iaddr:x}", "insn": insn})
                if RE_VMEM.search(insn):
                    lp.vmem_count += 1
                if RE_VGATHER.search(insn):
                    lp.vgather_count += 1
                if RE_VRMPY.search(insn):
                    lp.vrmpy_count += 1
                if RE_MXMEM.search(insn):
                    lp.mxmem_count += 1
                if RE_MXMEM_DEEP.search(insn):
                    lp.mxmem_deep_count += 1
                if RE_HVX_OP.search(insn):
                    lp.hvx_count += 1
                if RE_L2FETCH.search(insn):
                    lp.l2fetch_count += 1
                if RE_DMA.search(insn):
                    lp.dma_count += 1

    # Deduplicate spill addresses across inner vs outer loops
    inner_spill_addrs: set[str] = set()
    inner_vec_spill_addrs: set[str] = set()
    outer_spill_addrs: set[str] = set()
    inner_call_addrs: set[str] = set()
    for lp in all_loops:
        if lp.is_innermost:
            for sp in lp.spills:
                inner_spill_addrs.add(sp["addr"])
                if sp["kind"].startswith("vector"):
                    inner_vec_spill_addrs.add(sp["addr"])
            for cl in lp.calls:
                inner_call_addrs.add(cl["addr"])
        else:
            for sp in lp.spills:
                outer_spill_addrs.add(sp["addr"])
    outer_only_spills = outer_spill_addrs - inner_spill_addrs

    matched_families = [
        r.name for r in rules if any(re.search(pat, name, re.IGNORECASE) for pat in r.patterns)
    ]
    from_asm = name in asm_syms

    fa = FunctionAudit(
        name=name,
        addr=addr,
        packet_count=len(packets),
        total_insns=total_insns,
        avg_insns_per_pkt=(total_insns / len(packets)) if packets else 0.0,
        allocframe_bytes=alloc_bytes,
        hw_loops=hw_loops,
        sw_loops=sw_loops,
        total_vmem=total_vmem,
        total_vgather=total_vgather,
        total_vrmpy=total_vrmpy,
        total_mxmem=total_mxmem,
        total_mxmem_deep=total_mxmem_deep,
        total_hvx=total_hvx,
        total_l2fetch=total_l2fetch,
        total_dma=total_dma,
        dual_vmem_load_packets=dual_vmem,
        ld_st_overlap_packets=ld_st_ov,
        ieee_fp_errata=ieee_fp_errata,
        wgt_ctrl_overflow=wgt_ctrl_overflow,
        qf32_vror_errata=qf32_vror_errata,
        xqf32_untyped_hazards=xqf32_untyped_hazards,
        cur_qf32_hazards=cur_qf32_hazards,
        raw_qf16_5082_traps=raw_qf16_5082_traps,
        qf32_branch_risks=qf32_branch_risks,
        calls_mips_bw=calls_mips_bw,
        inner_spills=len(inner_spill_addrs),
        inner_vector_spills=len(inner_vec_spill_addrs),
        outer_spills=len(outer_only_spills),
        inner_calls=len(inner_call_addrs),
        families=matched_families,
        from_asm_source=from_asm,
    )

    is_hot = bool(matched_families) or from_asm
    if ieee_fp_errata:
        fa.issues.append(
            f"{len(ieee_fp_errata)} forbidden -mhvx-ieee-fp `.sf` arithmetic opcode(s) "
            f"(Tools 21.0.04 silent-zero errata on v81!)"
        )
    if wgt_ctrl_overflow:
        fa.issues.append(
            f"HMX weight mxmem `wgt_ctrl` immediate > 0xFFFF ({wgt_ctrl_overflow[0]['val']}) "
            f"— SM8850 16-bit limit is 65535 B (K=1024 FP16/op); chain K=1024 chunks (#25)!"
        )
    if qf32_vror_errata:
        fa.issues.append(
            f"{len(qf32_vror_errata)} forbidden NG-ISA-11 `vror -> vadd(V*.qf32, V*.qf32)` "
            f"horizontal reduction(s) without intervening `V*.sf = V*.qf32` "
            f"(first @ {qf32_vror_errata[0]['addr']}: 0x00000080 zero-poison -> 1e31/1e33 on v79/v81!)"
        )
    if xqf32_untyped_hazards:
        fa.issues.append(
            f"{len(xqf32_untyped_hazards)} XQF32 untyped hazard(s) on live qf32/qf16 register(s) "
            f"(first @ {xqf32_untyped_hazards[0]['addr']} [{xqf32_untyped_hazards[0]['regs']}]: "
            f"{xqf32_untyped_hazards[0]['insn']})"
        )
    if cur_qf32_hazards:
        fa.issues.append(
            f"{len(cur_qf32_hazards)} <v81 .cur->.qf32/spill hazard(s) "
            f"(first @ {cur_qf32_hazards[0]['addr']} [{cur_qf32_hazards[0]['kind']}]: "
            f"{cur_qf32_hazards[0]['insn']})"
        )
    if raw_qf16_5082_traps:
        fa.issues.append(
            f"{len(raw_qf16_5082_traps)} raw 0x5082 qf16 constant miscompile trap(s) "
            f"(first @ {raw_qf16_5082_traps[0]['addr']}: {raw_qf16_5082_traps[0]['insn']})"
        )
    if calls_mips_bw:
        fa.issues.append(
            "Calls `HAP_power_set_mips_bw` — drops SM8850 core clock 2112 -> 1824 MHz (#25)!"
        )
    if qf32_branch_risks > 0 and not from_asm:
        fa.warnings.append(
            f"{qf32_branch_risks} cond-branch(es) with live qf32 reg (Tools 21.0.04 #34016 PHI errata)"
        )
    if is_hot:
        # Check rules: enforce zero inner-loop spills & <0xf80 frame on EVERY hot / .S function!
        if fa.inner_spills > 0:
            fa.issues.append(
                f"{fa.inner_spills} stack spill(s) inside inner loop ({fa.inner_vector_spills} HVX vector spills)"
            )
        if fa.allocframe_bytes >= HOT_ALLOCFRAME_LIMIT_BYTES:
            fa.issues.append(
                f"hot-kernel allocframe=0x{fa.allocframe_bytes:x} ({fa.allocframe_bytes} B) >= 0xf80 HVX spill guard"
            )
        if fa.outer_spills > 0:
            fa.warnings.append(f"{fa.outer_spills} stack access(es) in outer loop")
        if fa.inner_calls > 0:
            fa.issues.append(f"{fa.inner_calls} function call(s) inside inner loop")
        if from_asm and not hw_loops and sw_loops:
            fa.warnings.append("Uses software backwards-branch loop instead of hardware loop0/endloop0")
        if fa.avg_insns_per_pkt < 1.5 and len(packets) >= 8:
            fa.warnings.append(f"Low VLIW density ({fa.avg_insns_per_pkt:.2f} insns/pkt)")
        fa.status = "FAIL" if fa.issues else "PASS"
    else:
        # Hazard 1: enforce ZERO HVX vector stack spills inside inner loops across ALL functions!
        if fa.inner_vector_spills > 0:
            fa.issues.append(
                f"{fa.inner_vector_spills} HVX vector stack spill(s) inside inner loop (vmem r29/r30#-)"
            )
        fa.status = "FAIL" if fa.issues else "INFO"

    return fa


def audit_family_requirements(
    func_audits: Sequence[FunctionAudit],
    rules: Sequence[KernelFamilyRule],
    strict_missing: bool = True,
) -> Tuple[List[Dict[str, object]], List[str]]:
    """Evaluate aggregate ISA & loop requirements across each hot kernel family."""
    family_reports: List[Dict[str, object]] = []
    global_failures: List[str] = []

    for rule in rules:
        members = [f for f in func_audits if rule.name in f.families]
        rep: Dict[str, object] = {
            "family": rule.name,
            "matched_functions": [m.name for m in members],
            "count": len(members),
            "hw_loop_count": sum(len(m.hw_loops) for m in members),
            "vmem": sum(m.total_vmem for m in members),
            "vgather": sum(m.total_vgather for m in members),
            "vrmpy": sum(m.total_vrmpy for m in members),
            "mxmem_deep": sum(m.total_mxmem_deep for m in members),
            "hvx": sum(m.total_hvx for m in members),
            "inner_spills": sum(m.inner_spills for m in members),
            "inner_vector_spills": sum(m.inner_vector_spills for m in members),
            "inner_calls": sum(m.inner_calls for m in members),
            "issues": [],
            "status": "PASS",
        }
        issues: List[str] = []
        if not members:
            msg = f"Family '{rule.name}': NO matching symbols found (patterns: {rule.patterns})"
            if strict_missing:
                issues.append(msg)
            else:
                rep["status"] = "SKIP"
        else:
            if rule.require_hw_loop and rep["hw_loop_count"] == 0:
                issues.append(f"Family '{rule.name}': missing hardware loop0/endloop0")
            if rule.require_vmem and rep["vmem"] == 0:
                issues.append(f"Family '{rule.name}': missing HVX vmem loads/stores")
            if rule.require_vgather and rep["vgather"] == 0:
                issues.append(f"Family '{rule.name}': missing HVX vgather LUT instruction")
            if rule.require_vrmpy_or_mpy and rep["vrmpy"] == 0:
                issues.append(f"Family '{rule.name}': missing HVX vrmpy/vdmpy/vmpy instruction")
            if rule.require_hmx_deep and rep["mxmem_deep"] == 0:
                issues.append(f"Family '{rule.name}': missing HMX mxmem(...):deep instruction")
            if rule.require_hvx and rep["hvx"] == 0:
                issues.append(f"Family '{rule.name}': missing HVX vector instructions")
            if rule.forbid_inner_spills and rep["inner_spills"] > 0:
                issues.append(
                    f"Family '{rule.name}': {rep['inner_spills']} stack spill(s) inside inner loops "
                    f"({rep['inner_vector_spills']} vector)"
                )
            if rule.forbid_inner_calls and rep["inner_calls"] > 0:
                issues.append(f"Family '{rule.name}': {rep['inner_calls']} call(s) inside inner loops")

        if issues:
            rep["status"] = "FAIL"
            rep["issues"] = issues
            global_failures.extend(issues)
        family_reports.append(rep)

    return family_reports, global_failures


def format_markdown(
    target_label: str,
    elf_ok: Optional[bool],
    elf_msg: str,
    family_reports: Sequence[Dict[str, object]],
    func_audits: Sequence[FunctionAudit],
    missing_asm_syms: Sequence[str],
    passed: bool,
    arch_label: str = "v81",
) -> str:
    lines = [
        f"## Static Hexagon {arch_label} Assembly Audit — `{'PASS' if passed else 'FAIL'}`",
        "",
        f"- **Target:** `{target_label}`",
        f"- **ELF Architecture:** {elf_msg} (`{'OK' if elf_ok is True else ('WARN' if elf_ok is None else 'FAIL')}`)",
        f"- **Functions parsed:** {len(func_audits)}",
        "",
        "### Hot Kernel Families",
        "",
        "| Family | Status | Symbols | HW Loops | `vmem` | `vgather` | `vrmpy/mpy` | `mxmem:deep` | Inner Spills (Vec) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in family_reports:
        lines.append(
            f"| `{r['family']}` | **{r['status']}** | {r['count']} | {r['hw_loop_count']} | "
            f"{r['vmem']} | {r['vgather']} | {r['vrmpy']} | {r['mxmem_deep']} | "
            f"{r['inner_spills']} ({r['inner_vector_spills']}) |"
        )
    hot = [f for f in func_audits if f.families or f.from_asm_source]
    if hot:
        lines += [
            "",
            "### Audited Hot Functions",
            "",
            "| Function | Src | Status | Pkts | Insns/Pkt | Frame (B) | HW Loops | Dual-vmem | `l2fetch` | Inner Spills |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for f in sorted(hot, key=lambda x: (x.status != "FAIL", x.name)):
            src = ".S" if f.from_asm_source else "ELF"
            lines.append(
                f"| `{f.name}` | {src} | **{f.status}** | {f.packet_count} | "
                f"{f.avg_insns_per_pkt:.2f} | {f.allocframe_bytes} | {len(f.hw_loops)} | "
                f"{f.dual_vmem_load_packets} | {f.total_l2fetch} | {f.inner_spills} |"
            )
    if missing_asm_syms:
        lines += ["", "### Missing `.S` Symbols (NOT found in compiled ELF)", ""]
        for s in missing_asm_syms:
            lines.append(f"- `{s}`")
    return "\n".join(lines) + "\n"


def run_audit(
    disasm_text: str,
    readelf_text: str,
    target_label: str,
    asm_dir: Optional[Path] = None,
    src_dir: Optional[Path] = None,
    strict_missing: bool = True,
    strict_qf32_phi: bool = False,
    strict_needed: bool = False,
    max_frame_bytes: int = 16384,
    extra_hot_patterns: Optional[Sequence[str]] = None,
    expected_arch: str = "auto",
) -> Tuple[bool, Dict[str, object], str]:
    elf_ok, elf_msg, arch_code = check_elf_arch(readelf_text, expected_arch=expected_arch)
    needed_libs = check_elf_needed(readelf_text)
    src_errors, src_warnings = audit_dsp_sources_errata(src_dir)
    asm_syms = scan_asm_source_symbols(asm_dir)
    parsed = parse_disassembly(disasm_text)

    rules = list(DEFAULT_FAMILY_RULES)
    if extra_hot_patterns:
        rules.append(
            KernelFamilyRule(
                name="custom_hot",
                patterns=list(extra_hot_patterns),
                require_hw_loop=True,
                forbid_inner_spills=True,
            )
        )

    func_audits = [audit_function(n, a, pkts, asm_syms, rules, arch_code=arch_code) for n, a, pkts in parsed]
    found_names = {f.name for f in func_audits}
    missing_asm_syms = sorted(s for s in asm_syms if s not in found_names)

    family_reports, failures = audit_family_requirements(func_audits, rules, strict_missing=strict_missing)

    if elf_ok is False:
        failures.append(f"ELF arch mismatch: {elf_msg}")
    if needed_libs and strict_needed:
        failures.append(f"Android 16 unsigned PD requires 0 DT_NEEDED libs (#25 0x80000406); found: {needed_libs}")
    elif needed_libs:
        src_warnings.append(f"ELF has DT_NEEDED libs {needed_libs} — link with -nodefaultlibs + static libgcc/libm for Android 16 (#25)")
    failures.extend(src_errors)
    for fa in func_audits:
        if max_frame_bytes > 0 and fa.allocframe_bytes > max_frame_bytes:
            msg = f"Function '{fa.name}': allocframe={fa.allocframe_bytes} B > {max_frame_bytes} B QuRT stack guard (#76)"
            fa.issues.append(msg)
            fa.status = "FAIL"
        if strict_qf32_phi and fa.qf32_branch_risks > 0 and not fa.from_asm_source:
            msg = f"Function '{fa.name}': {fa.qf32_branch_risks} cond-branch(es) with live qf32 reg (#34016)"
            fa.issues.append(msg)
            fa.status = "FAIL"
        if fa.status == "FAIL":
            for iss in fa.issues:
                msg = f"Function '{fa.name}': {iss}"
                if msg not in failures:
                    failures.append(msg)
    if missing_asm_syms and strict_missing:
        failures.append(f"{len(missing_asm_syms)} .globl symbol(s) from {asm_dir} missing in ELF: {missing_asm_syms}")

    passed = len(failures) == 0 and len(func_audits) > 0
    if len(func_audits) == 0:
        failures.append("No functions parsed from disassembly!")

    arch_label = (
        f"v{arch_code:x}" if arch_code is not None
        else (expected_arch if expected_arch and expected_arch != "auto" else "v81")
    )
    md = format_markdown(
        target_label, elf_ok, elf_msg, family_reports, func_audits,
        missing_asm_syms, passed, arch_label=arch_label,
    )
    if src_warnings:
        md += "\n### Advisory / SM8850 Errata Warnings\n\n" + "\n".join(f"- {w}" for w in src_warnings) + "\n"
    report = {
        "target": target_label,
        "passed": passed,
        "elf_arch_ok": elf_ok,
        "elf_arch_code": f"0x{arch_code:x}" if arch_code is not None else None,
        "elf_v81_ok": elf_ok,
        "elf_message": elf_msg,
        "elf_needed_libs": needed_libs,
        "src_errata_errors": src_errors,
        "src_errata_warnings": src_warnings,
        "total_functions": len(func_audits),
        "total_l2fetch": sum(f.total_l2fetch for f in func_audits),
        "hazard_summary": {
            "inner_hvx_spills": sum(f.inner_vector_spills for f in func_audits),
            "hot_allocframe_ge_0xf80": sum(
                1 for f in func_audits
                if (f.families or f.from_asm_source) and f.allocframe_bytes >= HOT_ALLOCFRAME_LIMIT_BYTES
            ),
            "xqf32_untyped": sum(len(f.xqf32_untyped_hazards) for f in func_audits),
            "cur_qf32_lt_v81": sum(len(f.cur_qf32_hazards) for f in func_audits),
            "raw_qf16_5082": sum(len(f.raw_qf16_5082_traps) for f in func_audits),
        },
        "missing_asm_symbols": missing_asm_syms,
        "failures": failures,
        "families": family_reports,
        "hot_functions": [asdict(f) for f in func_audits if f.families or f.from_asm_source or f.inner_vector_spills > 0 or f.status == "FAIL"],
    }
    return passed, report, md


def run_self_test() -> int:
    """Validate parser & spill/ISA/loop checks on synthetic clean and buggy disassemblies."""
    clean_disasm = """
/tmp/libq4_dsp_skel.so:\tfile format elf32-hexagon

Disassembly of section .text:

00001000 <hvx_dequant_iq3xxs_gemv>:
    1000:\t08 c0 02 60\t6002c008 { \tloop0(0x1004,r2) }
    1004:\t00 c1 00 29\t2900c100 { \tv0 = vmem(r0++#0x1)
    1008:\t01 c1 01 29\t2901c101   \tv1 = vmem(r1++#0x1) }
    100c:\t00 c1 00 2f\t2f00c100 { \tvtmp.h = vgather(r3,m0,v0.h).h
    1010:\t42 e0 01 1c\t1c01e042   \tv2.w += vrmpy(v0.ub,v1.b) }  :endloop0
    1014:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }

00001100 <hmx_gemm_v81_fp16>:
    1100:\t00 c0 02 60\t6002c000 { \tloop1(0x1104,r4) }
    1104:\t08 c0 03 60\t6003c008 { \tsp1loop0(0x1108,r5) }
    1108:\t00 00 00 00\t00000000 { \tactivation.hf = mxmem(r0,r1):deep
    110c:\t00 00 00 00\t00000000   \tweight.hf = mxmem(r2,r3) }  :endloop0
    1110:\t00 c0 00 7f\t7f00c000 { \tnop }  :endloop1
    1114:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }

00001200 <hvx_elem_v81_rmsnorm>:
    1200:\t04 c0 02 60\t6002c004 { \tloop0(0x1204,r2) }
    1204:\t00 c1 00 29\t2900c100 { \tv0 = vmem(r0++#0x1)
    1208:\t00 00 00 00\t00000000   \tv1.qf32 = vmpy(v0.sf,v0.sf) }  :endloop0
    120c:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }
"""
    hdr_v81 = "  Machine:                           Qualcomm Hexagon\n  Flags:                             0x81\n"
    ok, rep, _ = run_audit(clean_disasm, hdr_v81, "synthetic_clean.so")
    assert ok, f"Clean test failed unexpectedly: {rep['failures']}"
    deq = [f for f in rep["hot_functions"] if f["name"] == "hvx_dequant_iq3xxs_gemv"][0]
    assert deq["dual_vmem_load_packets"] == 1, f"Expected 1 dual-vmem load packet, got {deq['dual_vmem_load_packets']}"

    # Buggy case 1: inner-loop scalar + vector stack spill
    spill_disasm = clean_disasm.replace(
        "v2.w += vrmpy(v0.ub,v1.b) }  :endloop0",
        "v2.w += vrmpy(v0.ub,v1.b) }\n"
        "    1012:\t00 c3 9d a1\ta19dc300 { \tmemw(r29+#0x0) = r3\n"
        "    1013:\t02 c1 3d 28\t283dc102   \tvmem(r29+#0x1) = v2 }  :endloop0",
    )
    ok_sp, rep_sp, _ = run_audit(spill_disasm, hdr_v81, "synthetic_spill.so")
    assert not ok_sp, "Spill test MUST fail!"
    assert any("2 stack spill(s) inside inner loop (1 HVX vector spills)" in f for f in rep_sp["failures"]), rep_sp["failures"]

    # Buggy case 2: outer-loop stack access allowed as warning, NOT inner-loop spill
    outer_spill_disasm = clean_disasm.replace(
        "1110:\t00 c0 00 7f\t7f00c000 { \tnop }  :endloop1",
        "1110:\t00 c3 9d a1\ta19dc300 { \tmemw(r29+#0x4) = r6 }  :endloop1",
    )
    ok_os, rep_os, _ = run_audit(outer_spill_disasm, hdr_v81, "synthetic_outer.so")
    assert ok_os, f"Outer-loop only spill should warn, not fail: {rep_os['failures']}"
    hmx_f = [f for f in rep_os["hot_functions"] if f["name"] == "hmx_gemm_v81_fp16"][0]
    assert hmx_f["outer_spills"] == 1 and hmx_f["inner_spills"] == 0

    # Buggy case 3: missing :deep on HMX
    nodeep = clean_disasm.replace("mxmem(r0,r1):deep", "mxmem(r0,r1)")
    ok_nd, rep_nd, _ = run_audit(nodeep, hdr_v81, "synthetic_nodeep.so")
    assert not ok_nd and any("mxmem(...):deep" in f for f in rep_nd["failures"]), rep_nd["failures"]

    # Buggy case 4: wrong ELF arch (v75 instead of v81)
    hdr_v75 = "  Machine:                           Qualcomm Hexagon\n  Flags:                             0x75\n"
    ok_arch, rep_arch, _ = run_audit(clean_disasm, hdr_v75, "synthetic_v75.so")
    assert not ok_arch and any("v81" in f for f in rep_arch["failures"]), rep_arch["failures"]

    # Buggy case 5: call inside inner loop
    call_disasm = clean_disasm.replace(
        "v1.qf32 = vmpy(v0.sf,v0.sf) }  :endloop0",
        "call 0x2000 }  :endloop0",
    )
    ok_cl, rep_cl, _ = run_audit(call_disasm, hdr_v81, "synthetic_call.so")
    assert not ok_cl and any("call(s) inside inner loop" in f for f in rep_cl["failures"]), rep_cl["failures"]

    # Buggy case 6: forbidden -mhvx-ieee-fp opcode (`v1.sf = vadd(v0.sf,v0.sf)`)
    ieeefp_disasm = clean_disasm.replace(
        "v1.qf32 = vmpy(v0.sf,v0.sf) }  :endloop0",
        "v1.sf = vadd(v0.sf,v0.sf) }  :endloop0",
    )
    ok_ie, rep_ie, _ = run_audit(ieeefp_disasm, hdr_v81, "synthetic_ieeefp.so")
    assert not ok_ie and any("-mhvx-ieee-fp" in f for f in rep_ie["failures"]), rep_ie["failures"]

    # Valid case: qf32->sf conversion MUST NOT trigger -mhvx-ieee-fp errata
    cvt_disasm = clean_disasm.replace(
        "120c:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }",
        "120c:\t00 00 00 00\t00000000 { \tv1.sf = v1.qf32 }\n    1210:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }",
    )
    ok_cv, rep_cv, _ = run_audit(cvt_disasm, hdr_v81, "synthetic_cvt.so")
    assert ok_cv, f"Valid qf32->sf falsely flagged: {rep_cv['failures']}"

    # Buggy case 7: SM8850 HMX wgt_ctrl > 65535 (K=2048 FP16 single-op overflow per #25)
    wgt_ov = clean_disasm.replace(
        "1104:\t08 c0 03 60\t6003c008 { \tsp1loop0(0x1108,r5) }",
        "1102:\t00 00 00 00\t00000000 { \tr3 = #0x20000 }\n    1104:\t08 c0 03 60\t6003c008 { \tsp1loop0(0x1108,r5) }",
    )
    ok_wo, rep_wo, _ = run_audit(wgt_ov, hdr_v81, "synthetic_wgt_ov.so")
    assert not ok_wo and any("wgt_ctrl" in f for f in rep_wo["failures"]), rep_wo["failures"]

    # Buggy case 8: HAP_power_set_mips_bw clock drop trap (#25)
    mips_disasm = clean_disasm + "\n00001300 <init_pwr>:\n    1300:\t00 00 00 00\t00000000 { \tcall 0x0 <HAP_power_set_mips_bw> }\n    1304:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }\n"
    ok_mb, rep_mb, _ = run_audit(mips_disasm, hdr_v81, "synthetic_mips.so")
    assert not ok_mb and any("HAP_power_set_mips_bw" in f for f in rep_mb["failures"]), rep_mb["failures"]

    # Buggy case 9: DT_NEEDED present with --strict-needed (#25 0x80000406)
    hdr_need = hdr_v81 + " 0x00000001 (NEEDED)                     Shared library: [libc.so]\n"
    ok_nd2, rep_nd2, _ = run_audit(clean_disasm, hdr_need, "synthetic_needed.so", strict_needed=True)
    assert not ok_nd2 and any("DT_NEEDED" in f for f in rep_nd2["failures"]), rep_nd2["failures"]

    # Buggy case 10: oversized allocframe (>16 KiB QuRT stack guard per #76)
    big_frame = clean_disasm + "\n00001400 <huge_stack>:\n    1400:\t00 00 00 00\t00000000 { \tallocframe(#0x15500) }\n    1404:\t00 c0 9f 52\t529fc000 { \tdealloc_return }\n"
    ok_bf, rep_bf, _ = run_audit(big_frame, hdr_v81, "synthetic_bigframe.so")
    assert not ok_bf and any("allocframe=" in f for f in rep_bf["failures"]), rep_bf["failures"]

    # Triple-ELF arch checks: v79 (0x79), v81 (0x81), and v85 (0x85) MUST all pass in auto & explicit modes!
    hdr_v79 = "  Machine:                           Qualcomm Hexagon\n  Flags:                             0x79\n"
    hdr_v85 = "  Machine:                           Qualcomm Hexagon\n  Flags:                             0x85\n"
    for aname, hdr in (("v79", hdr_v79), ("v81", hdr_v81), ("v85", hdr_v85)):
        ok_a, rep_a, _ = run_audit(clean_disasm, hdr, f"synthetic_{aname}.so", expected_arch=aname)
        assert ok_a, f"Expected clean {aname} to pass: {rep_a['failures']}"
        ok_auto, rep_auto, _ = run_audit(clean_disasm, hdr, f"synthetic_{aname}_auto.so", expected_arch="auto")
        assert ok_auto, f"Expected clean {aname} auto to pass: {rep_auto['failures']}"
    ok_mm, rep_mm, _ = run_audit(clean_disasm, hdr_v79, "synthetic_mismatch.so", expected_arch="v85")
    assert not ok_mm and any("v85" in f for f in rep_mm["failures"]), rep_mm["failures"]

    # Hazard 1a: hot kernel allocframe >= 0xf80 (HVX spill frame guard)
    hot_bigf = clean_disasm.replace(
        "1200:\t04 c0 02 60\t6002c004 { \tloop0(0x1204,r2) }",
        "11fc:\t00 00 00 00\t00000000 { \tallocframe(#0xf80) }\n    1200:\t04 c0 02 60\t6002c004 { \tloop0(0x1204,r2) }",
    )
    ok_h1a, rep_h1a, _ = run_audit(hot_bigf, hdr_v81, "synthetic_h1a.so", expected_arch="v81")
    assert not ok_h1a and any("0xf80" in f for f in rep_h1a["failures"]), rep_h1a["failures"]

    # Hazard 1b: non-hot C function with inner-loop HVX vector spill MUST FAIL
    cold_vspill = clean_disasm + (
        "\n00001500 <cold_c_helper>:\n"
        "    1500:\t04 c0 02 60\t6002c004 { \tloop0(0x1504,r2) }\n"
        "    1504:\t02 c1 3d 28\t283dc102 { \tvmem(r29+#0x0) = v2 }  :endloop0\n"
        "    1508:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }\n"
    )
    ok_h1b, rep_h1b, _ = run_audit(cold_vspill, hdr_v81, "synthetic_h1b.so", expected_arch="v81")
    assert not ok_h1b and any("HVX vector stack spill" in f for f in rep_h1b["failures"]), rep_h1b["failures"]

    # Hazard 2: XQF32 untyped hazard (vmux/vror reading live qf32 without .sf conversion!)
    xqf_bad = clean_disasm + (
        "\n00001600 <xqf32_bug>:\n"
        "    1600:\t00 00 00 00\t00000000 { \tv4.qf32 = vmpy(v0.sf,v1.sf) }\n"
        "    1604:\t00 00 00 00\t00000000 { \tv5 = vmux(q0,v4,v2) }\n"
        "    1608:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }\n"
    )
    ok_h2, rep_h2, _ = run_audit(xqf_bad, hdr_v81, "synthetic_xqf32.so", expected_arch="v81")
    assert not ok_h2 and any("XQF32 untyped hazard" in f for f in rep_h2["failures"]), rep_h2["failures"]
    # Valid: converting v4.sf = v4.qf32 before vmux MUST PASS
    xqf_ok = xqf_bad.replace(
        "1604:\t00 00 00 00\t00000000 { \tv5 = vmux(q0,v4,v2) }",
        "1602:\t00 00 00 00\t00000000 { \tv4.sf = v4.qf32 }\n    1604:\t00 00 00 00\t00000000 { \tv5 = vmux(q0,v4,v2) }",
    )
    ok_h2p, rep_h2p, _ = run_audit(xqf_ok, hdr_v81, "synthetic_xqf32_ok.so", expected_arch="v81")
    assert ok_h2p, f"Valid qf32->sf before vmux falsely flagged: {rep_h2p['failures']}"

    # Valid: .new store of same-packet non-qf vector overwriting old qf32 MUST PASS;
    #        .new store of same-packet qf32 MUST FAIL!
    xqf_new_ok = clean_disasm + (
        "\n00001640 <xqf32_new_ok>:\n"
        "    1640:\t00 00 00 00\t00000000 { \tv4.qf32 = vmpy(v0.sf,v1.sf) }\n"
        "    1644:\t00 00 00 00\t00000000 { \tv4 = vand(q0,r2)\n"
        "    1648:\t00 00 00 00\t00000000   \tvmem(r29+#0x1) = v4.new }\n"
        "    164c:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }\n"
    )
    ok_h2n, rep_h2n, _ = run_audit(xqf_new_ok, hdr_v79, "synthetic_xqf32_new_ok.so", expected_arch="v79")
    assert ok_h2n, f"Valid .new store of overwritten non-qf reg falsely flagged: {rep_h2n['failures']}"
    xqf_new_bad = clean_disasm + (
        "\n00001680 <xqf32_new_bad>:\n"
        "    1680:\t00 00 00 00\t00000000 { \tv4.qf32 = vmpy(v0.sf,v1.sf)\n"
        "    1684:\t00 00 00 00\t00000000   \tvmem(r29+#0x1) = v4.new }\n"
        "    1688:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }\n"
    )
    ok_h2nb, rep_h2nb, _ = run_audit(xqf_new_bad, hdr_v79, "synthetic_xqf32_new_bad.so", expected_arch="v79")
    assert not ok_h2nb and any("XQF32 untyped hazard" in f for f in rep_h2nb["failures"]), rep_h2nb["failures"]

    # Hazard 3: <v81 (v79) .cur->.qf32 spill hazard MUST FAIL on v79 (both stack .cur->qf and any .cur->.qf32 input)!
    cur_bad = clean_disasm + (
        "\n00001700 <cur_qf32_bug>:\n"
        "    1700:\t00 00 00 00\t00000000 { \tv1:0.qf32 = vmpy(v3.hf,v20.hf)\n"
        "    1704:\t00 00 00 00\t00000000   \tv20.cur = vmem(r29+#0x2) }\n"
        "    1708:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }\n"
    )
    ok_h3, rep_h3, _ = run_audit(cur_bad, hdr_v79, "synthetic_cur_v79.so", expected_arch="v79")
    assert not ok_h3 and any(".cur->.qf32/spill hazard" in f for f in rep_h3["failures"]), rep_h3["failures"]
    cur_qf_in = clean_disasm + (
        "\n00001740 <cur_qf32_input_bug>:\n"
        "    1740:\t00 00 00 00\t00000000 { \tv4.cur = vmem(r1++#0x1)\n"
        "    1744:\t00 00 00 00\t00000000   \tv6.qf32 = vadd(v4.qf32,v5.sf) }\n"
        "    1748:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }\n"
    )
    ok_h3b, rep_h3b, _ = run_audit(cur_qf_in, hdr_v79, "synthetic_cur_qfin_v79.so", expected_arch="v79")
    assert not ok_h3b and any(".cur->.qf32/spill hazard" in f for f in rep_h3b["failures"]), rep_h3b["failures"]
    # Valid on v79: non-stack IEEE .sf .cur load feeding vmpy(.sf,.sf) MUST PASS!
    cur_sf_ok = clean_disasm + (
        "\n00001780 <cur_ieee_sf_ok>:\n"
        "    1780:\t00 00 00 00\t00000000 { \tv4.cur = vmem(r1++#0x1)\n"
        "    1784:\t00 00 00 00\t00000000   \tv6.qf32 = vmpy(v4.sf,v5.sf) }\n"
        "    1788:\t00 00 00 00\t00000000 { \tv6.sf = v6.qf32 }\n"
        "    178c:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }\n"
    )
    ok_h3p, rep_h3p, _ = run_audit(cur_sf_ok, hdr_v79, "synthetic_cur_sf_ok_v79.so", expected_arch="v79")
    assert ok_h3p, f"Valid non-stack .cur IEEE .sf load falsely flagged on v79: {rep_h3p['failures']}"

    # Hazard 4: Raw 0x5082 qf16 constant miscompile trap MUST FAIL on all arches!
    trap_5082 = clean_disasm + (
        "\n00001800 <qf16_5082_bug>:\n"
        "    1800:\t00 00 00 00\t00000000 { \tr2 = ##0x50825082 }\n"
        "    1804:\t00 c0 9f 52\t529fc000 { \tjumpr r31 }\n"
    )
    ok_h4, rep_h4, md_v85 = run_audit(trap_5082, hdr_v85, "synthetic_5082.so", expected_arch="v85")
    assert not ok_h4 and any("0x5082" in f for f in rep_h4["failures"]), rep_h4["failures"]
    assert "Static Hexagon v85 Assembly Audit" in md_v85, md_v85

    # Regression #136: decimal allocframe(#1000) must parse as 1000 B (< 0xf80), NOT 0x1000 (4096 B)!
    dec_frame = clean_disasm.replace(
        "00001000 <hvx_dequant_iq3xxs_gemv>:\n",
        "00001000 <hvx_dequant_iq3xxs_gemv>:\n"
        "    0ffc:\t00 c0 9d a0\ta09dc000 { \tallocframe(#1000) }\n",
    )
    ok_df, rep_df, md_v79 = run_audit(dec_frame, hdr_v79, "synthetic_dec_frame_v79.so", expected_arch="v79")
    assert ok_df, f"Decimal allocframe(#1000) falsely failed: {rep_df['failures']}"
    deq_df = [f for f in rep_df["hot_functions"] if f["name"] == "hvx_dequant_iq3xxs_gemv"][0]
    assert deq_df["allocframe_bytes"] == 1000, f"Expected 1000, got {deq_df['allocframe_bytes']}"
    assert "Static Hexagon v79 Assembly Audit" in md_v79, md_v79

    print("[PASS] check_asm.py self-test: all 29 assertions passed (v79/v81/v85 + decimal allocframe + 4 LLVM-21 hazards + #25/#71/#76).")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Static Hexagon v79/v81/v85 assembly & 4-hazard ELF auditor.")
    ap.add_argument("elf", nargs="?", help="Path to Hexagon ELF (.so / .o / .a)")
    ap.add_argument("--arch", choices=["auto", "v79", "v81", "v85"], default="auto",
                    help="Expected Hexagon architecture (auto accepts v79/v81/v85 and auto-selects --mcpu)")
    ap.add_argument("--disasm", help="Path to existing hexagon-llvm-objdump -d text file")
    ap.add_argument("--asm-dir", help="Path to dsp/asm directory to verify all .globl symbols appear in ELF")
    ap.add_argument("--src-dir", help="Path to dsp/ source directory for #25 SM8850 uDMA/power/errata static checks")
    ap.add_argument("--docker", dest="use_docker", action="store_true", default=None, help="Force WSL2 Docker objdump")
    ap.add_argument("--no-docker", dest="use_docker", action="store_false", help="Force local objdump")
    ap.add_argument("--allow-missing-families", action="store_true", help="Do not fail if a kernel family has 0 symbols (useful for incremental builds)")
    ap.add_argument("--strict-qf32-phi", action="store_true", help="Fail if C-compiled function has live qf32 across cond-branch (#34016)")
    ap.add_argument("--strict-needed", action="store_true", help="Fail if ELF has any DT_NEEDED libs (Android 16 0x80000406 per #25)")
    ap.add_argument("--max-frame-bytes", type=int, default=16384, help="Fail if any ELF function allocframe exceeds N bytes (QuRT stack guard #76; 0=disable)")
    ap.add_argument("--hot", action="append", default=[], help="Extra regex pattern for hot functions requiring zero inner-loop spills")
    ap.add_argument("--dump-disasm", help="Save raw disassembly output to this path")
    ap.add_argument("--json", dest="json_out", help="Write full JSON audit report to this path")
    ap.add_argument("--markdown", dest="md_out", help="Write Markdown audit summary to this path")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.elf and not args.disasm:
        ap.error("Provide an ELF path or --disasm <file> (or --self-test).")

    if args.disasm:
        p = Path(args.disasm)
        disasm_text = p.read_text(encoding="utf-8", errors="replace")
        readelf_text = ""
        target_label = str(p)
    else:
        p = Path(args.elf)
        if not p.exists():
            print(f"[ERROR] File not found: {p}", file=sys.stderr)
            return 2
        disasm_text, readelf_text = disassemble_elf(p, use_docker=args.use_docker, arch=args.arch)
        target_label = str(p)
        if args.dump_disasm:
            dp = Path(args.dump_disasm)
            dp.parent.mkdir(parents=True, exist_ok=True)
            dp.write_text(disasm_text, encoding="utf-8")

    asm_dir = Path(args.asm_dir) if args.asm_dir else None
    src_dir = Path(args.src_dir) if args.src_dir else None
    passed, report, md = run_audit(
        disasm_text,
        readelf_text,
        target_label,
        asm_dir=asm_dir,
        src_dir=src_dir,
        strict_missing=not args.allow_missing_families,
        strict_qf32_phi=args.strict_qf32_phi,
        strict_needed=args.strict_needed,
        max_frame_bytes=args.max_frame_bytes,
        extra_hot_patterns=args.hot,
        expected_arch=args.arch,
    )

    print(md)
    if report["failures"]:
        print("=== FAILURES ===")
        for fail in report["failures"]:
            print(f"  [FAIL] {fail}")
        # Print exact offending spill instructions for rapid fixing
        for hf in report["hot_functions"]:
            for lp in hf["hw_loops"] + hf["sw_loops"]:
                if lp["is_innermost"] and (lp["spills"] or lp["calls"]):
                    print(f"  Detail in {hf['name']} ({lp['kind']} 0x{lp['start_addr']:x}..0x{lp['end_addr']:x}):")
                    for sp in lp["spills"]:
                        print(f"    SPILL [{sp['kind']}] @ {sp['addr']}: {sp['insn']}")
                    for cl in lp["calls"]:
                        print(f"    CALL @ {cl['addr']}: {cl['insn']}")

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out:
        mp = Path(args.md_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md, encoding="utf-8")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
