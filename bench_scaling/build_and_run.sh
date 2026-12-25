#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Separate-tree O(n log n) scaling benchmark builder & runner (make-no-mistakes §4.3).
# Reads Harmony sources read-only; writes ONLY inside bench_scaling/.
set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${BENCH_DIR}/.." && pwd)"
BIN="${BENCH_DIR}/bench_harmony_scaling"
JSON_OUT="${BENCH_DIR}/results.json"
MD_OUT="${BENCH_DIR}/SCALING_REPORT.md"

echo "[preflight] Host CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs)"
echo "[preflight] Cores: $(nproc) | Loadavg: $(cat /proc/loadavg)"
echo "[preflight] MemAvailable: $(awk '/MemAvailable/ {printf "%.2f GiB", $2/1048576}' /proc/meminfo)"
echo "[preflight] Compiler: $(gcc --version | head -n1)"

SRCS=(
  "${ROOT_DIR}/src/sampler.c"
  "${ROOT_DIR}/src/tokenizer.c"
  "${ROOT_DIR}/src/engram_ufs.c"
  "${ROOT_DIR}/src/tier2_neon.c"
  "${ROOT_DIR}/src/expert_cache.c"
  "${ROOT_DIR}/src/kv_spill.c"
  "${ROOT_DIR}/src/prefix_cache.c"
  "${ROOT_DIR}/src/fastrpc_bridge.c"
  "${ROOT_DIR}/dsp/q4_dequant_ref.c"
  "${ROOT_DIR}/dsp/q4_iq_tables.c"
  "${BENCH_DIR}/bench_harmony_scaling.c"
)

echo "[build] Compiling ${BIN} (-O3 -std=c11, --wrap allocator profiler)..."
gcc -std=c11 -O3 -DNDEBUG \
  -Wall -Wextra -Wno-unused-function \
  -DQ4_CPU_REF -DQ4_NO_ASM -DQ4_HAVE_DEQUANT_REF \
  -I"${ROOT_DIR}/include" -I"${ROOT_DIR}/src" -I"${ROOT_DIR}/dsp" \
  "${SRCS[@]}" \
  -Wl,--wrap=malloc \
  -Wl,--wrap=calloc \
  -Wl,--wrap=realloc \
  -Wl,--wrap=free \
  -Wl,--wrap=posix_memalign \
  -pthread -lm \
  -o "${BIN}"

echo "[run] Executing ${BIN} (pinned to same-CCX CPUs 0,1 via taskset if available)..."
if command -v taskset >/dev/null 2>&1; then
  taskset -c 0,1 "${BIN}" "${ROOT_DIR}" "${JSON_OUT}"
else
  "${BIN}" "${ROOT_DIR}" "${JSON_OUT}"
fi

echo "[report] Rendering ${MD_OUT}..."
python3 "${BENCH_DIR}/render_report.py" "${JSON_OUT}" "${MD_OUT}"
ls -lh "${BIN}" "${JSON_OUT}" "${MD_OUT}"
