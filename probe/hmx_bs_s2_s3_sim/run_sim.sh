#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# run_sim.sh - Build, audit, and run Rule #1 Prototype Gates BS-S2 & BS-S3
# inside Docker ghcr.io/snapdragon-toolchain/arm64-android:v0.8.
set -euo pipefail

TOOLS_BIN="/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin"
CC="${TOOLS_BIN}/hexagon-clang"
SIM="${TOOLS_BIN}/hexagon-sim"
OBJDUMP="${TOOLS_BIN}/hexagon-llvm-objdump"

ROOT="/work"
DIR="${ROOT}/probe/hmx_bs_s2_s3_sim"
OUT="/tmp/hmx_bs_s2_s3"
mkdir -p "${OUT}"

MODE="${1:-all}"
ARCHS="${2:-v81 v79}"

build_asm_audit() {
    local A="$1"
    echo "================ ASM BUILD & AUDIT (${A}) ================"
    "${CC}" "-m${A}" -mhvx -mhvx-length=128B -mhmx -O2 -Wall -Wextra -c \
        "${DIR}/bs_hmx_kernels.S" -o "${OUT}/bs_hmx_kernels_${A}.o"
    echo "ASM OK (${A}): $(stat -c%s "${OUT}/bs_hmx_kernels_${A}.o") bytes"
    "${OBJDUMP}" -d --mcpu="hexagon${A}" "${OUT}/bs_hmx_kernels_${A}.o" > "${OUT}/bs_hmx_kernels_${A}.dis"
    # Verify 0 inner-loop stack spills, 0 inner calls, 0 banned IEEE FP opcodes across all 13 symbols
    python3 - "${OUT}/bs_hmx_kernels_${A}.dis" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
funcs = re.split(r"(?m)^[0-9a-fA-F]+ <([^>]+)>:\s*$", text)
banned = re.compile(r"\b(vmpy\.sf|vadd\.sf|vsub\.sf|vmax\.sf|vmin\.sf)\b")
spill  = re.compile(r"\b(vmemu?|qmem|mxmem|memu?[bwdh])\s*\(\s*r29\b")
call   = re.compile(r"\bcallr?\s+")
n_fn = 0
errs = []
for i in range(1, len(funcs), 2):
    name, body = funcs[i], funcs[i + 1]
    n_fn += 1
    in_loop = False
    for line in body.splitlines():
        if re.search(r"\bloop[01]\s*\(", line):
            in_loop = True
        if banned.search(line):
            errs.append(f"{name}: banned IEEE FP: {line.strip()}")
        if in_loop:
            if spill.search(line):
                errs.append(f"{name}: inner spill: {line.strip()}")
            if call.search(line):
                errs.append(f"{name}: inner call: {line.strip()}")
        if ":endloop0" in line:
            in_loop = False
print(f"[ASM_AUDIT] functions={n_fn} errors={len(errs)}")
if errs:
    for e in errs:
        print("  ERR:", e)
    sys.exit(1)
PY
}

run_bs_s2() {
    local A="$1"
    echo "================ GATE BS-S2 (${A}) ================"
    "${CC}" "-m${A}" -mhvx -mhvx-length=128B -mhmx -O2 -std=gnu11 -Wall -Wextra \
        -I"${ROOT}/dsp" -I"${ROOT}/include" -I"${DIR}" \
        "${DIR}/bench_bs_s2_qsa.c" \
        "${DIR}/bs_hmx_kernels.S" \
        "${ROOT}/dsp/asm/hmx_gemm_v81.S" \
        "${ROOT}/dsp/asm/hvx_elem_v81.S" \
        "${ROOT}/dsp/asm/hvx_dequant_iq.S" \
        "${ROOT}/dsp/q4_iq_tables.c" \
        -lhexagon -lm -o "${OUT}/bench_bs_s2_${A}.elf"
    "${SIM}" "--m${A}" "${OUT}/bench_bs_s2_${A}.elf"
}

run_bs_s3() {
    local A="$1"
    echo "================ GATE BS-S3 (${A}) ================"
    "${CC}" "-m${A}" -mhvx -mhvx-length=128B -mhmx -O2 -std=gnu11 -Wall -Wextra \
        -I"${ROOT}/dsp" -I"${ROOT}/include" -I"${DIR}" \
        "${DIR}/bench_bs_s3_w8a8.c" \
        "${DIR}/bs_hmx_kernels.S" \
        "${ROOT}/dsp/asm/hmx_gemm_v81.S" \
        "${ROOT}/dsp/asm/hvx_elem_v81.S" \
        "${ROOT}/dsp/asm/hvx_dequant_iq.S" \
        "${ROOT}/dsp/q4_iq_tables.c" \
        -lhexagon -lm -o "${OUT}/bench_bs_s3_${A}.elf"
    "${SIM}" "--m${A}" "${OUT}/bench_bs_s3_${A}.elf"
}

if [[ "${MODE}" == "asm" ]]; then
    for A in ${ARCHS}; do build_asm_audit "${A}"; done
    exit 0
fi
if [[ "${MODE}" == "bs_s2" ]]; then
    for A in ${ARCHS}; do run_bs_s2 "${A}"; done
    exit 0
fi
if [[ "${MODE}" == "bs_s3" ]]; then
    for A in ${ARCHS}; do run_bs_s3 "${A}"; done
    exit 0
fi
if [[ "${MODE}" == "all" ]]; then
    for A in ${ARCHS}; do
        build_asm_audit "${A}"
        run_bs_s2 "${A}"
        run_bs_s3 "${A}"
    done
    exit 0
fi

echo "Usage: $0 [asm|bs_s2|bs_s3|all] [\"v81 v79\"]" >&2
exit 1
