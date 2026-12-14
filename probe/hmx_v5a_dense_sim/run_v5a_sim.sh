#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

TOOLS_BIN="/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin"
CC="${TOOLS_BIN}/hexagon-clang"
SIM="${TOOLS_BIN}/hexagon-sim"
OBJDUMP="${TOOLS_BIN}/hexagon-llvm-objdump"

ROOT="/work"
DIR="${ROOT}/probe/hmx_v5a_dense_sim"
OUT="/tmp/hmx_v5a_dense_sim"
mkdir -p "${OUT}"

MODE="${1:-all}"
ARCHS="${2:-v81 v79}"

if [[ "${MODE}" == "asm" || "${MODE}" == "audit" || "${MODE}" == "all" ]]; then
    for A in ${ARCHS}; do
        echo "================ ASM BUILD + AUDIT (${A}) ================"
        "${CC}" "-m${A}" -mhvx -mhvx-length=128B -mhmx -O2 -Wall -Wextra -Werror -c \
            "${DIR}/v5a_hmx_kernels.S" -o "${OUT}/v5a_hmx_kernels_${A}.o"
        echo "ASM OK (${A}): $(stat -c%s "${OUT}/v5a_hmx_kernels_${A}.o") bytes"
        "${CC}" "-m${A}" -mhvx -mhvx-length=128B -mhmx -O2 -std=gnu11 -Wall -Wextra -Werror \
            -I"${ROOT}/dsp" -I"${ROOT}/include" -I"${ROOT}/hw_quant/v4" \
            -I"${ROOT}/probe/hmx_bs_s2_s3_sim" -I"${DIR}" \
            "${DIR}/bench_v5a_dense.c" \
            "${DIR}/v5a_hmx_kernels.S" \
            "${ROOT}/probe/hmx_bs_s2_s3_sim/bs_hmx_kernels.S" \
            "${ROOT}/dsp/asm/hmx_gemm_v81.S" \
            "${ROOT}/dsp/asm/hvx_fitq_v81.S" \
            "${ROOT}/dsp/asm/hvx_elem_v81.S" \
            "${ROOT}/dsp/asm/hvx_dequant_iq.S" \
            "${ROOT}/dsp/q4_iq_tables.c" \
            -lhexagon -lm -o "${OUT}/bench_v5a_dense_${A}.elf"
        "${OBJDUMP}" -d --mcpu="hexagon${A}" --mattr=+hvx-length128b,+hmx "${OUT}/bench_v5a_dense_${A}.elf" > "${OUT}/bench_v5a_dense_${A}.dis"
        python3 "${ROOT}/tests/check_asm.py" --disasm "${OUT}/bench_v5a_dense_${A}.dis" \
            --hot '^v5a_' --strict-qf32-phi --max-frame-bytes 4096 --json "${OUT}/audit_${A}.json"
        python3 - "${OUT}/audit_${A}.json" "${OUT}/bench_v5a_dense_${A}.dis" <<'PYEOF'
import json, re, sys
d = json.load(open(sys.argv[1]))
dis = open(sys.argv[2]).read()
print("=== V5A PER-FUNCTION AUDIT ===")
v5a = []
for k, v in d.items():
    if isinstance(v, list) and v and isinstance(v[0], dict) and "name" in v[0]:
        cand = [f for f in v if f["name"].startswith("v5a_")]
        if cand:
            v5a = cand
            break
for f in sorted(v5a, key=lambda x: x["name"]):
    print(f"  {f['name']:40s} frame={f.get('frame_bytes',0):3d}B pkts={f.get('packets',0):3d} "
          f"ipc={f.get('insns_per_pkt',0):.2f} loops={f.get('hw_loops',0)} "
          f"in_spills={f.get('inner_spills',0)} in_calls={f.get('inner_calls',0)} "
          f"hmx_deep={f.get('mxmem_deep',0)} status={f.get('status','?')}")
# Pure-HMX audit on v5a_hmx_gemm_64xK_u8s8_full_v81 (0 HVX ops inside HMX kernel)
m = re.search(r"^[0-9a-f]+ <v5a_hmx_gemm_64xK_u8s8_full_v81>:\n(.*?)(?=\n[0-9a-f]+ <|\Z)", dis, re.M | re.S)
body = m.group(1) if m else ""
hvx_hits = re.findall(r"\bv(?:mem|rmpy|add|sub|xor|and|or|shuff|deal|pack|splat|ror|mpy|cvt|gather)\b", body)
deep_hits = re.findall(r":deep\b", body)
print(f"PURE_HMX_AUDIT(v5a_hmx_gemm_64xK_u8s8_full_v81): hvx_ops={len(hvx_hits)} deep_ops={len(deep_hits)} -> {'PASS' if len(hvx_hits)==0 and len(deep_hits)>0 else 'FAIL'}")
PYEOF
    done
    if [[ "${MODE}" == "asm" || "${MODE}" == "audit" ]]; then exit 0; fi
fi

if [[ "${MODE}" == "bench" || "${MODE}" == "all" ]]; then
    for A in ${ARCHS}; do
        echo "================ GATE V5-A DENSE SIM (${A}) ================"
        "${CC}" "-m${A}" -mhvx -mhvx-length=128B -mhmx -O2 -std=gnu11 -Wall -Wextra -Werror \
            -I"${ROOT}/dsp" -I"${ROOT}/include" -I"${ROOT}/hw_quant/v4" \
            -I"${ROOT}/probe/hmx_bs_s2_s3_sim" -I"${DIR}" \
            "${DIR}/bench_v5a_dense.c" \
            "${DIR}/v5a_hmx_kernels.S" \
            "${ROOT}/probe/hmx_bs_s2_s3_sim/bs_hmx_kernels.S" \
            "${ROOT}/dsp/asm/hmx_gemm_v81.S" \
            "${ROOT}/dsp/asm/hvx_fitq_v81.S" \
            "${ROOT}/dsp/asm/hvx_elem_v81.S" \
            "${ROOT}/dsp/asm/hvx_dequant_iq.S" \
            "${ROOT}/dsp/q4_iq_tables.c" \
            -lhexagon -lm -o "${OUT}/bench_v5a_dense_${A}.elf"
        "${SIM}" "--m${A}" "${OUT}/bench_v5a_dense_${A}.elf"
    done
    exit 0
fi

echo "Unknown mode: ${MODE}" >&2
exit 1
