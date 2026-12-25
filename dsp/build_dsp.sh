#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# build_dsp.sh - Reproducible SM8850 / Android 16 Hexagon v81/v79/v85 cDSP build + static audit.
# Link recipe verified on real Redmagic 11 Pro (NX809J, Unsigned PD) by hw-gate #25:
#   -G0 -fPIC -shared -nodefaultlibs + extracted qurt_hmx_asm.o qurt_user_dma.o
#   + static v81/G0/pic/libgcc.a libm.a => ZERO NEEDED shared libs (fixes 0x80000406!).
#
# Runs inside Docker: ghcr.io/snapdragon-toolchain/arm64-android:v0.8
# Usage: HEXAGON_ARCH=v81|v79|v85 bash /work/dsp/build_dsp.sh [all|sim|host-ref|clean]
set -euo pipefail

HEXAGON_ARCH="${HEXAGON_ARCH:-v81}"
case "${HEXAGON_ARCH}" in
    v85)
        ARCH_MFLAG="-mv85"
        SIM_MFLAG="--mv85"
        QURT_COMPUTE="computev85"
        ELF_EFLAG="0x85"
        ;;
    v81)
        ARCH_MFLAG="-mv81"
        SIM_MFLAG="--mv81"
        QURT_COMPUTE="computev81"
        ELF_EFLAG="0x81"
        ;;
    v79)
        ARCH_MFLAG="-mv79"
        SIM_MFLAG="--mv79"
        QURT_COMPUTE="computev79"
        ELF_EFLAG="0x79"
        ;;
    *)
        echo "ERROR: unsupported HEXAGON_ARCH=${HEXAGON_ARCH} (expected v85, v81, or v79)" >&2
        exit 1
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
GEN_DIR="${BUILD_DIR}/gen"
if [[ "${HEXAGON_ARCH}" == "v81" ]]; then
    OBJ_DIR="${BUILD_DIR}"
    SKEL_SO="${BUILD_DIR}/libq4_dsp_skel.so"
    REPORT="${BUILD_DIR}/spill_report.txt"
    SIM_ELF="${BUILD_DIR}/test_kernels_sim.elf"
else
    OBJ_DIR="${BUILD_DIR}/obj_${HEXAGON_ARCH}"
    SKEL_SO="${BUILD_DIR}/libq4_dsp_skel_${HEXAGON_ARCH}.so"
    REPORT="${BUILD_DIR}/spill_report_${HEXAGON_ARCH}.txt"
    SIM_ELF="${BUILD_DIR}/test_kernels_sim_${HEXAGON_ARCH}.elf"
fi

HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-/opt/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-${HEXAGON_SDK_ROOT}/tools/HEXAGON_Tools/21.0.04}"
TOOLS_BIN="${HEXAGON_TOOLS_ROOT}/Tools/bin"

CC="${TOOLS_BIN}/hexagon-clang"
OBJDUMP="${TOOLS_BIN}/hexagon-llvm-objdump"
READELF="${TOOLS_BIN}/hexagon-llvm-readelf"
SIM="${TOOLS_BIN}/hexagon-sim"
QAIC="${HEXAGON_SDK_ROOT}/ipc/fastrpc/qaic/bin/qaic"

HEX_LIB_PIC="${HEXAGON_TOOLS_ROOT}/Tools/target/hexagon/lib/${HEXAGON_ARCH}/G0/pic"
QURT_LIB_PIC="${HEXAGON_SDK_ROOT}/rtos/qurt/${QURT_COMPUTE}/lib/pic/libqurt.a"

MODE="${1:-all}"
if [[ "${MODE}" == "clean" ]]; then
    rm -rf "${BUILD_DIR}"
    echo "[clean] removed ${BUILD_DIR}"
    exit 0
fi

mkdir -p "${BUILD_DIR}" "${GEN_DIR}" "${OBJ_DIR}"

if [[ "${MODE}" == "host-ref" ]]; then
    HOST_CC="${HOST_CC:-clang}"
    echo "[host-ref] Building portable C11 libq4_host_ref.so & test_golden_host (${HOST_CC})..."
    HOST_SRCS=(
        "${SCRIPT_DIR}/q4_iq_tables.c"
        "${SCRIPT_DIR}/q4_dequant_ref.c"
        "${SCRIPT_DIR}/q4_fitq_ops.c"
        "${SCRIPT_DIR}/q4_matmul.c"
        "${SCRIPT_DIR}/q4_engine.c"
        "${SCRIPT_DIR}/deltanet_hmx.c"
        "${SCRIPT_DIR}/q4_treewy_gdn.c"
        "${SCRIPT_DIR}/q4_spec_wave.c"
        "${SCRIPT_DIR}/qsa_attn.c"
        "${SCRIPT_DIR}/moe_fused.c"
        "${SCRIPT_DIR}/spec_draft.c"
        "${SCRIPT_DIR}/spec_dfly2.c"
        "${SCRIPT_DIR}/vision_vit.c"
    )
    "${HOST_CC}" -O3 -std=gnu11 -fPIC -shared -pthread \
        -DQ4_TREEWY_LINKED=1 -DQ4_SPEC_WAVE_LINKED=1 \
        -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers \
        "-I${SCRIPT_DIR}" "-I${ROOT_DIR}/include" \
        "${HOST_SRCS[@]}" -lm -o "${BUILD_DIR}/libq4_host_ref.so"
    mkdir -p "${BUILD_DIR}/host_obj"
    HOST_OBJS=()
    for src in "${HOST_SRCS[@]}"; do
        base="$(basename "${src}" .c)"
        hobj="${BUILD_DIR}/host_obj/${base}.o"
        "${HOST_CC}" -O3 -std=gnu11 -fPIC -pthread \
            -DQ4_TREEWY_LINKED=1 -DQ4_SPEC_WAVE_LINKED=1 \
            -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers \
            "-I${SCRIPT_DIR}" "-I${ROOT_DIR}/include" \
            -c "${src}" -o "${hobj}"
        HOST_OBJS+=("${hobj}")
    done
    ar rcs "${BUILD_DIR}/libq4_host_ref.a" "${HOST_OBJS[@]}"
    if [[ -f "${SCRIPT_DIR}/tests_sim/test_golden_host.c" ]]; then
        "${HOST_CC}" -O3 -std=gnu11 -pthread \
            -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers \
            "-I${SCRIPT_DIR}" "-I${ROOT_DIR}/include" \
            "${SCRIPT_DIR}/tests_sim/test_golden_host.c" \
            "${BUILD_DIR}/libq4_host_ref.a" -lm -o "${BUILD_DIR}/test_golden_host"
    fi
    ls -lh "${BUILD_DIR}/libq4_host_ref.so" "${BUILD_DIR}/libq4_host_ref.a" "${BUILD_DIR}/test_golden_host"
    exit 0
fi

ARCH_FLAGS=(
    "${ARCH_MFLAG}"
    -mhvx
    -mhvx-length=128B
    -mhmx
)

INC_FLAGS=(
    "-I${GEN_DIR}"
    "-I${SCRIPT_DIR}"
    "-I${ROOT_DIR}/include"
    "-I${HEXAGON_SDK_ROOT}/incs"
    "-I${HEXAGON_SDK_ROOT}/incs/stddef"
    "-I${HEXAGON_SDK_ROOT}/ipc/fastrpc/incs"
    "-I${HEXAGON_SDK_ROOT}/rtos/qurt/${QURT_COMPUTE}/include"
    "-I${HEXAGON_SDK_ROOT}/rtos/qurt/${QURT_COMPUTE}/include/qurt"
    "-I${HEXAGON_SDK_ROOT}/rtos/qurt/${QURT_COMPUTE}/include/posix"
    "-I${HEXAGON_SDK_ROOT}/libs/qhl_hmx/inc/qhblas_hmx"
)

CFLAGS=(
    "${ARCH_FLAGS[@]}"
    -O3
    -G0
    -std=gnu11
    -fPIC
    -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
    -D__V_DYNAMIC__
    "${INC_FLAGS[@]}"
)

ASFLAGS=(
    "${ARCH_FLAGS[@]}"
    -G0
    -fPIC
    "${INC_FLAGS[@]}"
)

echo "[1/5] Generating FastRPC IDL header, stub, and skel via qaic..."
"${QAIC}" -mdll -o "${GEN_DIR}" \
    -I "${HEXAGON_SDK_ROOT}/incs" \
    -I "${HEXAGON_SDK_ROOT}/incs/stddef" \
    -I "${HEXAGON_SDK_ROOT}/ipc/fastrpc/incs" \
    "${SCRIPT_DIR}/q4_dsp.idl"
# Copy generated header & stub to dsp/build/ for host-runtime convenience.
cp -f "${GEN_DIR}/q4_dsp.h" "${GEN_DIR}/q4_dsp_stub.c" "${BUILD_DIR}/"

C_SRCS=(
    "${GEN_DIR}/q4_dsp_skel.c"
    "${SCRIPT_DIR}/q4_iq_tables.c"
    "${SCRIPT_DIR}/q4_dequant_ref.c"
    "${SCRIPT_DIR}/q4_fitq_ops.c"
    "${SCRIPT_DIR}/q4_matmul.c"
    "${SCRIPT_DIR}/q4_engine.c"
    "${SCRIPT_DIR}/vtcm_mgr.c"
    "${SCRIPT_DIR}/dma_engine.c"
    "${SCRIPT_DIR}/q4_dsp_main.c"
    "${SCRIPT_DIR}/moe_fused.c"
    "${SCRIPT_DIR}/deltanet_hmx.c"
    "${SCRIPT_DIR}/q4_treewy_gdn.c"
    "${SCRIPT_DIR}/q4_spec_wave.c"
    "${SCRIPT_DIR}/qsa_attn.c"
    "${SCRIPT_DIR}/spec_draft.c"
    "${SCRIPT_DIR}/spec_dfly2.c"
    "${SCRIPT_DIR}/vision_vit.c"
)

ASM_SRCS=(
    "${SCRIPT_DIR}/asm/hvx_dequant_iq.S"
    "${SCRIPT_DIR}/asm/hmx_gemm_v81.S"
    "${SCRIPT_DIR}/asm/hvx_elem_v81.S"
    "${SCRIPT_DIR}/asm/hvx_fitq_v81.S"
    "${SCRIPT_DIR}/asm/hvx_fitq2_v81.S"
    "${SCRIPT_DIR}/asm/hvx_lmhead_w2_v81.S"
)

OBJS=()
echo "[2/5] Compiling C sources (hexagon-clang ${ARCH_MFLAG} -mhvx-length=128B -mhmx -G0)..."
for src in "${C_SRCS[@]}"; do
    base="$(basename "${src}" .c)"
    obj="${OBJ_DIR}/${base}.o"
    "${CC}" "${CFLAGS[@]}" -c "${src}" -o "${obj}"
    OBJS+=("${obj}")
done

echo "[3/5] Assembling hand-scheduled VLIW .S kernels..."
for src in "${ASM_SRCS[@]}"; do
    base="$(basename "${src}" .S)"
    obj="${OBJ_DIR}/${base}.o"
    "${CC}" "${ASFLAGS[@]}" -c "${src}" -o "${obj}"
    OBJS+=("${obj}")
done

echo "[4/5] Extracting QuRT HMX & uDMA static shims and linking $(basename "${SKEL_SO}") (0 NEEDED libs)..."
(cd "${OBJ_DIR}" && ar x "${QURT_LIB_PIC}" qurt_hmx_asm.o qurt_user_dma.o)

"${CC}" "${ARCH_MFLAG}" -G0 -fPIC -shared -nodefaultlibs \
    -Wl,-soname,libq4_dsp_skel.so \
    -Wl,-Bsymbolic \
    -Wl,--build-id \
    -Wl,--no-threads \
    -Wl,--unresolved-symbols=ignore-all \
    -Wl,-L"${HEX_LIB_PIC}" \
    -o "${SKEL_SO}" \
    "${OBJS[@]}" \
    "${OBJ_DIR}/qurt_hmx_asm.o" \
    "${OBJ_DIR}/qurt_user_dma.o" \
    "${HEX_LIB_PIC}/libgcc.a" \
    "${HEX_LIB_PIC}/libm.a"

echo "[5/5] Auditing ELF e_flags, NEEDED libs, UND allowlist, inner-loop spills, calls & Tools 21.0.04 errata..."
python3 - "${OBJDUMP}" "${READELF}" "${SKEL_SO}" "${REPORT}" "${HEXAGON_ARCH}" "${ELF_EFLAG}" \
    "${OBJ_DIR}/hvx_dequant_iq.o" "${OBJ_DIR}/hmx_gemm_v81.o" "${OBJ_DIR}/hvx_elem_v81.o" "${OBJ_DIR}/hvx_fitq_v81.o" "${OBJ_DIR}/hvx_fitq2_v81.o" "${OBJ_DIR}/hvx_lmhead_w2_v81.o" <<'PYEOF'
import re, subprocess, sys

objdump, readelf, skel_so, report_path, arch_name, elf_eflag, *objs = sys.argv[1:]
lines_out = []
errors = 0

# Explicit QuRT / HAP / FastRPC / Unsigned-PD cDSP libc allowlist for UND dynamic symbols.
# Any internal project symbol typo or missing helper is immediately rejected post-link!
ALLOWED_UND_SYMS = {
    # FastRPC / HAP / sysmon / compute_resource runtime (provided by Unsigned PD loader)
    "HAP_mem_request",
    "HAP_mmap_get",
    "HAP_mmap_put",
    "HAP_perf_get_pcycles",
    "HAP_perf_get_time_us",
    "HAP_power_destroy_client",
    "HAP_power_get",
    "HAP_power_set",
    "HAP_power_set_sleep_latency",
    "HAP_query_avail_VTCM",
    "compute_resource_acquire",
    "compute_resource_attr_get_vtcm_ptr_v2",
    "compute_resource_attr_init",
    "compute_resource_attr_init_v2",
    "compute_resource_attr_set_hmx_param",
    "compute_resource_attr_set_vtcm_param_v2",
    "compute_resource_hmx_lock",
    "compute_resource_hmx_unlock",
    "compute_resource_query_VTCM",
    "compute_resource_release",
    "sysmon_set_dcvs_v3_protected_bus_corners",
    "sysmon_set_ddr_perf_mode",
    # QuRT RTOS primitives
    "qurt_futex_wait",
    "qurt_futex_wake",
    "qurt_hmx_lock",
    "qurt_hmx_unlock",
    "qurt_hvx_get_units",
    "qurt_hvx_lock",
    "qurt_hvx_unlock",
    "qurt_mem_cache_clean",
    "qurt_sleep",
    "qurt_sysenv_get_max_hw_threads",
    "qurt_thread_attr_init",
    "qurt_thread_attr_set_name",
    "qurt_thread_attr_set_priority",
    "qurt_thread_attr_set_stack_addr",
    "qurt_thread_attr_set_stack_size",
    "qurt_thread_create",
    "qurt_thread_join",
    # Hexagon cDSP PD CRT / libc / libm builtins
    "__cxa_finalize",
    "__deregister_frame_info_bases",
    "__register_frame_info_bases",
    "_Dclass",
    "_DTest",
    "_Exp",
    "_FDclass",
    "_FExp",
    "_FSin",
    "_FTest",
    "_Sin",
    "calloc",
    "ceilf",
    "cosf",
    "erff",
    "expf",
    "fabsf",
    "floor",
    "floorf",
    "fmaxf",
    "fminf",
    "free",
    "ldexpf",
    "log1pf",
    "logf",
    "lrintf",
    "malloc",
    "memalign",
    "memcmp",
    "memcpy",
    "memmove",
    "memset",
    "nearbyintf",
    "pow",
    "powf",
    "qsort",
    "realloc",
    "sinf",
    "sqrt",
    "sqrtf",
    "tanhf",
}

hdr = subprocess.check_output([readelf, "-h", skel_so], text=True)
dyn = subprocess.check_output([readelf, "-d", skel_so], text=True)
needed = [l.strip() for l in dyn.splitlines() if "(NEEDED)" in l]

# Strictly parse the ELF header "Flags:" line (never unanchored substring match).
flags_line = next((l for l in hdr.splitlines() if l.strip().startswith("Flags:")), "")
m_fl = re.search(r"Flags:\s*0x([0-9a-fA-F]+)", flags_line)
elf_flags_val = int(m_fl.group(1), 16) if m_fl else -1
want_eflag_val = int(elf_eflag, 16)
has_arch = (elf_flags_val >= 0 and (elf_flags_val & 0xFF) == want_eflag_val)

# Audit every UND dynamic symbol against the explicit QuRT/HAP/FastRPC/libc allowlist.
dynsyms = subprocess.check_output([readelf, "-W", "--dyn-syms", skel_so], text=True)
und_syms = []
bad_und_syms = []
for line in dynsyms.splitlines():
    parts = line.split()
    if len(parts) >= 8 and parts[0].endswith(":") and parts[6] == "UND":
        sym = parts[7].split("@", 1)[0]
        if sym:
            und_syms.append(sym)
            if sym not in ALLOWED_UND_SYMS:
                bad_und_syms.append(sym)

lines_out.append(
    f"[ELF] {arch_name}_flag={has_arch} (Flags=0x{elf_flags_val:x}), "
    f"needed_libs={len(needed)}, und_syms={len(und_syms)}, disallowed_und={len(bad_und_syms)}"
)
if not has_arch:
    lines_out.append(f"ERROR: missing Hexagon {arch_name} ELF e_flag {elf_eflag} (line={flags_line.strip()!r})")
    errors += 1
if needed:
    lines_out.append(f"ERROR: non-empty NEEDED breaks Android 16 Unsigned PD: {needed}")
    errors += 1
if bad_und_syms:
    lines_out.append(f"ERROR: disallowed unresolved symbol(s) in {skel_so}: {sorted(set(bad_und_syms))}")
    errors += 1

for obj in objs:
    dis = subprocess.check_output([objdump, "-d", f"--mcpu=hexagon{arch_name}", obj], text=True)
    fn = "<unknown>"
    in_loop = False
    loop_count = 0
    fn_spills = 0
    fn_calls = 0
    fn_ieee = 0
    for line in dis.splitlines():
        m_fn = re.match(r"^[0-9a-f]+\s+<([^>]+)>:", line)
        if m_fn:
            fn = m_fn.group(1)
            in_loop = False
            continue
        if re.search(r"\b(sp\d+)?loop[01]\(", line):
            in_loop = True
            loop_count += 1
        if in_loop:
            if re.search(r"\b(v?mem[bhwd]?u?)\s*\(\s*r29\b", line, re.I) or \
               re.search(r"\b(v?mem[bhwd]?u?)\s*\(\s*r30\s*\+\s*#-", line, re.I):
                lines_out.append(f"SPILL in {obj}::{fn}: {line.strip()}")
                fn_spills += 1
                errors += 1
            if re.search(r"\bcall\b", line):
                lines_out.append(f"CALL in loop {obj}::{fn}: {line.strip()}")
                fn_calls += 1
                errors += 1
        # Guard against banned silent-zero experimental -mhvx-ieee-fp opcodes (NG-ISA-01)
        if re.search(r"\.sf\s*(\+)?=\s*v(add|sub|mpy|dmpy|max|min)\(", line):
            lines_out.append(f"BANNED_IEEE_FP in {obj}::{fn}: {line.strip()}")
            fn_ieee += 1
            errors += 1
        if ":endloop0" in line or ":endloop1" in line:
            in_loop = False
    ok = (fn_spills == 0 and fn_calls == 0 and fn_ieee == 0)
    lines_out.append(f"[OK={ok}] {obj}: hw_loops={loop_count}, spills={fn_spills}, calls={fn_calls}, banned_ieee={fn_ieee}")

# Also audit the linked shared library for NG-ISA-01 banned .sf opcodes in C-compiled HVX helpers.
skel_dis = subprocess.check_output([objdump, "-d", f"--mcpu=hexagon{arch_name}", skel_so], text=True)
skel_fn = "<unknown>"
skel_ieee = 0
for line in skel_dis.splitlines():
    m_fn = re.match(r"^[0-9a-f]+\s+<([^>]+)>:", line)
    if m_fn:
        skel_fn = m_fn.group(1)
        continue
    if re.search(r"\.sf\s*(\+)?=\s*v(add|sub|mpy|dmpy|max|min)\(", line):
        lines_out.append(f"BANNED_IEEE_FP in {skel_so}::{skel_fn}: {line.strip()}")
        skel_ieee += 1
        errors += 1
lines_out.append(f"[OK={skel_ieee == 0}] {skel_so}: banned_ieee={skel_ieee}")

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines_out) + "\n")
print("\n".join(lines_out))
if errors > 0:
    print(f"ERROR: {errors} static audit failure(s)!", file=sys.stderr)
    sys.exit(1)
PYEOF

ls -lh "${SKEL_SO}" "${BUILD_DIR}/q4_dsp_stub.c" "${BUILD_DIR}/q4_dsp.h" "${REPORT}"

if [[ -f "${ROOT_DIR}/tests/check_asm.py" ]] && command -v python3 >/dev/null 2>&1; then
    echo "[5b/5] Running permanent post-link 4-hazard ELF audit (tests/check_asm.py --arch ${HEXAGON_ARCH})..."
    PATH="${PATH}:${TOOLS_BIN}" python3 "${ROOT_DIR}/tests/check_asm.py" \
        "${SKEL_SO}" \
        --arch "${HEXAGON_ARCH}" \
        --no-docker \
        --asm-dir "${SCRIPT_DIR}/asm" \
        --src-dir "${SCRIPT_DIR}" \
        --strict-needed \
        --strict-qf32-phi \
        --json "${BUILD_DIR}/check_asm_${HEXAGON_ARCH}.json" \
        --markdown "${BUILD_DIR}/check_asm_${HEXAGON_ARCH}.md" >/dev/null
    echo "[5b/5] PASS: ${SKEL_SO} passed 4-hazard static ELF audit (${HEXAGON_ARCH})."
fi

if [[ "${MODE}" == "sim" && -f "${SCRIPT_DIR}/tests_sim/test_kernels_sim.c" ]]; then
    echo "[sim] Building & running offline hexagon-sim ${SIM_MFLAG} parity suite..."
    "${CC}" "${ARCH_FLAGS[@]}" -O2 -std=gnu11 \
        "-I${SCRIPT_DIR}" \
        "-I${ROOT_DIR}/include" \
        "${SCRIPT_DIR}/tests_sim/test_kernels_sim.c" \
        "${SCRIPT_DIR}/q4_iq_tables.c" \
        "${SCRIPT_DIR}/q4_dequant_ref.c" \
        "${SCRIPT_DIR}/asm/hvx_dequant_iq.S" \
        "${SCRIPT_DIR}/asm/hmx_gemm_v81.S" \
        "${SCRIPT_DIR}/asm/hvx_elem_v81.S" \
        "${SCRIPT_DIR}/asm/hvx_fitq_v81.S" \
        "${SCRIPT_DIR}/asm/hvx_fitq2_v81.S" \
        "${SCRIPT_DIR}/asm/hvx_lmhead_w2_v81.S" \
        -lhexagon -lm -o "${SIM_ELF}"
    SIM_OUT="$("${SIM}" "${SIM_MFLAG}" "${SIM_ELF}" 2>&1)"
    echo "${SIM_OUT}"
    echo "${SIM_OUT}" | grep -q "SIM SUMMARY: fails=0 "
fi

if [[ "${MODE}" == "sim" && -f "${SCRIPT_DIR}/tests_sim/test_decode_regression_sim.c" ]]; then
    echo "[sim-reg] Building & running Hexagon ${SIM_MFLAG} engine decode+W2+DFlash2 regression suite..."
    REG_ELF="${BUILD_DIR}/test_decode_regression_sim_${HEXAGON_ARCH}.elf"
    REG_OBJS=(
        "${OBJ_DIR}/q4_iq_tables.o"
        "${OBJ_DIR}/q4_dequant_ref.o"
        "${OBJ_DIR}/q4_fitq_ops.o"
        "${OBJ_DIR}/q4_matmul.o"
        "${OBJ_DIR}/q4_engine.o"
        "${OBJ_DIR}/moe_fused.o"
        "${OBJ_DIR}/deltanet_hmx.o"
        "${OBJ_DIR}/q4_treewy_gdn.o"
        "${OBJ_DIR}/q4_spec_wave.o"
        "${OBJ_DIR}/qsa_attn.o"
        "${OBJ_DIR}/spec_draft.o"
        "${OBJ_DIR}/spec_dfly2.o"
        "${OBJ_DIR}/vision_vit.o"
        "${OBJ_DIR}/hvx_dequant_iq.o"
        "${OBJ_DIR}/hmx_gemm_v81.o"
        "${OBJ_DIR}/hvx_elem_v81.o"
        "${OBJ_DIR}/hvx_fitq_v81.o"
        "${OBJ_DIR}/hvx_fitq2_v81.o"
        "${OBJ_DIR}/hvx_lmhead_w2_v81.o"
    )
    "${CC}" "${ARCH_FLAGS[@]}" -O2 -G0 -std=gnu11 \
        -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers \
        "-I${SCRIPT_DIR}" \
        "-I${ROOT_DIR}/include" \
        "${SCRIPT_DIR}/tests_sim/test_decode_regression_sim.c" \
        "${REG_OBJS[@]}" \
        -lhexagon -lm -o "${REG_ELF}"
    REG_OUT="$(timeout 600 "${SIM}" "${SIM_MFLAG}" "${REG_ELF}" 2>&1)"
    echo "${REG_OUT}"
    echo "${REG_OUT}" | grep -q "DECODE REG SIM SUMMARY: fails=0"
fi

if [[ "${MODE}" == "sim" && -f "${SCRIPT_DIR}/tests_sim/test_treewy_sim.c" ]]; then
    echo "[sim-treewy] Building & running Hexagon ${SIM_MFLAG} TreeWY + live deltanet_hmx parity suite..."
    TW_ELF="${BUILD_DIR}/test_treewy_sim_${HEXAGON_ARCH}.elf"
    TW_OBJS=(
        "${OBJ_DIR}/q4_iq_tables.o"
        "${OBJ_DIR}/q4_dequant_ref.o"
        "${OBJ_DIR}/q4_fitq_ops.o"
        "${OBJ_DIR}/q4_matmul.o"
        "${OBJ_DIR}/q4_engine.o"
        "${OBJ_DIR}/moe_fused.o"
        "${OBJ_DIR}/deltanet_hmx.o"
        "${OBJ_DIR}/q4_treewy_gdn.o"
        "${OBJ_DIR}/q4_spec_wave.o"
        "${OBJ_DIR}/qsa_attn.o"
        "${OBJ_DIR}/spec_draft.o"
        "${OBJ_DIR}/spec_dfly2.o"
        "${OBJ_DIR}/vision_vit.o"
        "${OBJ_DIR}/hvx_dequant_iq.o"
        "${OBJ_DIR}/hmx_gemm_v81.o"
        "${OBJ_DIR}/hvx_elem_v81.o"
        "${OBJ_DIR}/hvx_fitq_v81.o"
        "${OBJ_DIR}/hvx_fitq2_v81.o"
        "${OBJ_DIR}/hvx_lmhead_w2_v81.o"
    )
    "${CC}" "${ARCH_FLAGS[@]}" -O2 -G0 -std=gnu11 -DQ4_TEST_TREEWY_LIVE_DELTANET=1 \
        -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers \
        "${INC_FLAGS[@]}" \
        "${SCRIPT_DIR}/tests_sim/test_treewy_sim.c" \
        "${TW_OBJS[@]}" \
        -lhexagon -lm -o "${TW_ELF}"
    TW_OUT="$(timeout 600 "${SIM}" "${SIM_MFLAG}" "${TW_ELF}" 2>&1)"
    echo "${TW_OUT}"
    echo "${TW_OUT}" | grep -q "TREEWY SIM SUMMARY: fails=0"
fi

if [[ "${MODE}" == "sim" && -f "${SCRIPT_DIR}/tests_sim/test_spec_wave_sim.c" ]]; then
    echo "[sim-wave] Building & running Hexagon ${SIM_MFLAG} Spec-Wave + MFD 1+3x5 + TreeWY suite..."
    SW_ELF="${BUILD_DIR}/test_spec_wave_sim_${HEXAGON_ARCH}.elf"
    "${CC}" "${ARCH_FLAGS[@]}" -O2 -G0 -std=gnu11 -DQ4_HEXAGON_SIM -DQ4_TEST_SPEC_WAVE_LIVE_TREEWY=1 \
        -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers \
        "-I${SCRIPT_DIR}" \
        "-I${ROOT_DIR}/include" \
        "${SCRIPT_DIR}/tests_sim/test_spec_wave_sim.c" \
        "${SCRIPT_DIR}/q4_spec_wave.c" \
        "${SCRIPT_DIR}/q4_treewy_gdn.c" \
        -lhexagon -lm -o "${SW_ELF}"
    SW_OUT="$(timeout 600 "${SIM}" "${SIM_MFLAG}" "${SW_ELF}" 2>&1)"
    echo "${SW_OUT}"
    echo "${SW_OUT}" | grep -q "SPEC WAVE SIM SUMMARY: fails=0"
fi
