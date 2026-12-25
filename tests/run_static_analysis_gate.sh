#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
#
# tests/run_static_analysis_gate.sh — Promoted v3.0.0 Formal Static Analysis Gate (EG-B12)
#
# Runs a 3-stage bounded formal verification & static analysis gate across Harmony's
# C11 engine (strictly out-of-tree under /tmp; ZERO edits to repo files):
#   Stage 1: Compiled contract proof of tests/formal/cbmc_contracts.c linked directly
#            with real C11 container parsers (src_img/q4_img_loader.c,
#            src_audio/q4_audio_loader.c, src_ocr/q4_ocr_*.c, src/prefix_cache.c) under
#            clang -fsanitize=address,undefined,signed-integer-overflow,bounds
#   Stage 2: CBMC bounded model checking across all 6 formal contract domains (16 harnesses:
#            Q4RM/Q4SC/Q4D/Q4PC, Q4IM, Q4AU, uDMA ring/scatter-gather, VTCM 4/8/12 MiB,
#            plus direct symbolic proofs on real .q4img/.q4aud/.q4ocr/.q4pc/.q4state parsers)
#            with explicit availability reporting (never fakes CBMC if absent)
#   Stage 3: Clang Static Analyzer (`clang --analyze -Xanalyzer -analyzer-output=text`)
#            plus optional `clang-tidy` across all host-compilable C11 engine modules
#            (src/, src_img/, src_ocr/, src_reflex/, src_audio/)
#
# Usage:
#   bash tests/run_static_analysis_gate.sh
#   bash tests/run_static_analysis_gate.sh --modules host,img,ocr,reflex,audio
#   bash tests/run_static_analysis_gate.sh --modules img,ocr,reflex,audio --cbmc-timeout 45
#   bash tests/run_static_analysis_gate.sh --no-docker --skip-cbmc
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODULES="host,img,ocr,reflex,audio,tools,dsp"
RUN_SANITIZER=1
RUN_CBMC=1
RUN_ANALYZER=1
USE_DOCKER=1
STRICT_HIGH_BUGS=1
CBMC_TIMEOUT=60
DOCKER_IMAGE="${HARMONY_TOOLCHAIN_IMAGE:-ghcr.io/snapdragon-toolchain/arm64-android:v0.8}"
CBMC_DOCKER_IMAGE="${HARMONY_CBMC_IMAGE:-ubuntu:24.04}"
CBMC_CACHE_VOL="${HARMONY_CBMC_VOL:-}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
KEEP_TMP=0

ORIG_ARGS=("$@")

while [[ $# -gt 0 ]]; do
    case "$1" in
        --modules)          MODULES="$2"; shift 2 ;;
        --skip-sanitizer)   RUN_SANITIZER=0; shift ;;
        --skip-cbmc)        RUN_CBMC=0; shift ;;
        --skip-analyzer)    RUN_ANALYZER=0; shift ;;
        --cbmc-timeout)     CBMC_TIMEOUT="$2"; shift 2 ;;
        --no-docker)        USE_DOCKER=0; shift ;;
        --strict-high)      STRICT_HIGH_BUGS=1; shift ;;
        --no-strict-high)   STRICT_HIGH_BUGS=0; shift ;;
        --keep-tmp)         KEEP_TMP=1; shift ;;
        --jobs)             JOBS="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,23p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# Auto-delegate to the Snapdragon toolchain Docker image when clang is not installed
# locally (e.g., WSL Ubuntu host) and docker is available. Optional local cache volume
# (HARMONY_CBMC_VOL) is mounted ONLY when it already exists; external users get a clean
# apt-get cbmc install inside the container with zero private volume requirements.
if [[ "${USE_DOCKER}" == "1" && -z "${HARMONY_IN_STATIC_DOCKER:-}" ]]; then
    if ! command -v clang >/dev/null 2>&1 && command -v docker >/dev/null 2>&1; then
        echo "[static-gate] Local clang not found; delegating read-only (:ro) to Docker ${DOCKER_IMAGE}"
        DOCKER_VOL_ARGS=(-v "${ROOT_DIR}:/repo:ro")
        if [[ -n "${CBMC_CACHE_VOL}" ]] && docker volume inspect "${CBMC_CACHE_VOL}" >/dev/null 2>&1; then
            DOCKER_VOL_ARGS+=(-v "${CBMC_CACHE_VOL}:/cbmc_debs:ro")
        elif docker volume inspect "harmony_cbmc_debs" >/dev/null 2>&1; then
            DOCKER_VOL_ARGS+=(-v "harmony_cbmc_debs:/cbmc_debs:ro")
        fi
        exec docker run --rm \
            -e HARMONY_IN_STATIC_DOCKER=1 \
            -e HARMONY_CBMC_IMAGE="${CBMC_DOCKER_IMAGE}" \
            -e JOBS="${JOBS}" \
            "${DOCKER_VOL_ARGS[@]}" \
            "${DOCKER_IMAGE}" \
            bash /repo/tests/run_static_analysis_gate.sh --no-docker "${ORIG_ARGS[@]}"
    fi
fi

ulimit -c 0 2>/dev/null || true

TMP_DIR="$(mktemp -d /tmp/harmony_static_gate.XXXXXX)"
cleanup() {
    if [[ "${KEEP_TMP}" != "1" ]]; then
        rm -rf "${TMP_DIR}"
    else
        echo "[static-gate] Keeping scratch dir: ${TMP_DIR}"
    fi
}
trap cleanup EXIT

module_enabled() {
    local needle="$1"
    [[ ",${MODULES}," == *",${needle},"* || "${MODULES}" == "all" ]]
}

# Detect tools honestly (Rule 0: never fake availability!)
CLANG_BIN="$(command -v clang || true)"
GCC_BIN="$(command -v gcc || true)"
CBMC_BIN="$(command -v cbmc || true)"
CLANG_TIDY_BIN="$(command -v clang-tidy || true)"
SCAN_BUILD_BIN="$(command -v scan-build || command -v scan-build-21 || true)"
CPPCHECK_BIN="$(command -v cppcheck || true)"

# Resolve CBMC cleanly in priority order:
#   1. Native `cbmc` already on PATH (zero install overhead).
#   2. Optional local cache mount `/cbmc_debs/{minisat,cbmc}.deb` inside Docker.
#   3. Standard Debian/Ubuntu `apt-get install -y --no-install-recommends cbmc`
#      when running as root inside a container (portable for any external developer).
#   4. Fallback on host with Docker available: run Stage 2 inside standard `ubuntu:24.04`
#      container if native `cbmc` is absent.
if [[ -z "${CBMC_BIN}" && "${RUN_CBMC}" == "1" ]]; then
    if [[ -n "${HARMONY_IN_STATIC_DOCKER:-}" ]]; then
        if [[ -f /cbmc_debs/minisat.deb && -f /cbmc_debs/cbmc.deb ]]; then
            dpkg -i /cbmc_debs/minisat.deb >/dev/null 2>&1 || true
            dpkg -i --ignore-depends=gcc /cbmc_debs/cbmc.deb >/dev/null 2>&1 || true
            if [[ -n "${CLANG_BIN}" && ! -e /usr/local/bin/gcc ]]; then
                ln -sf "${CLANG_BIN}" /usr/local/bin/gcc || true
            fi
            CBMC_BIN="$(command -v cbmc || true)"
        elif [[ "$(id -u)" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
            echo "[static-gate] Installing cbmc via apt-get inside container for Stage 2 proofs..."
            if DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1 \
                && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cbmc >/dev/null 2>&1; then
                if [[ -n "${CLANG_BIN}" && ! -e /usr/local/bin/gcc && -z "$(command -v gcc || true)" ]]; then
                    ln -sf "${CLANG_BIN}" /usr/local/bin/gcc || true
                fi
                CBMC_BIN="$(command -v cbmc || true)"
            fi
        fi
    fi
fi

echo "========================================================================"
echo "[static-gate] Harmony EG-B12 Bounded Formal & Static Analysis Gate"
echo "[static-gate] ROOT_DIR=${ROOT_DIR}"
echo "[static-gate] MODULES=${MODULES} | JOBS=${JOBS} | CBMC_TIMEOUT=${CBMC_TIMEOUT}s"
echo "[static-gate] TOOLING:"
echo "  clang      = ${CLANG_BIN:-unavailable}$([[ -n "${CLANG_BIN}" ]] && echo " ($(${CLANG_BIN} --version | head -n 1))")"
echo "  cbmc       = ${CBMC_BIN:-unavailable}$([[ -n "${CBMC_BIN}" ]] && echo " ($(${CBMC_BIN} --version | head -n 1))")"
echo "  clang-tidy = ${CLANG_TIDY_BIN:-unavailable}"
echo "  scan-build = ${SCAN_BUILD_BIN:-unavailable}"
echo "  cppcheck   = ${CPPCHECK_BIN:-unavailable}"
echo "========================================================================"

TOTAL_FAILS=0

# -------------------------------------------------------------------------
# Stage 1: Compiled Formal Contract Proof (ASan + UBSan + overflow + bounds)
# -------------------------------------------------------------------------
if [[ "${RUN_SANITIZER}" == "1" ]]; then
    echo ""
    echo "--- [Stage 1/3] Compiled Formal Contracts (ASan + UBSan + signed-integer-overflow + bounds) ---"
    SAN_CC="${CLANG_BIN:-${GCC_BIN}}"
    if [[ -z "${SAN_CC}" ]]; then
        echo "[FAIL] No C compiler (clang or gcc) found for contract proof!"
        TOTAL_FAILS=$((TOTAL_FAILS + 1))
    else
        SAN_BIN="${TMP_DIR}/cbmc_contracts_san"
        SAN_OBJ_DIR="${TMP_DIR}/san_objs"
        mkdir -p "${SAN_OBJ_DIR}"
        SAN_EXTRA="-fsanitize=address,undefined,signed-integer-overflow,bounds"
        if [[ "${SAN_CC}" == *gcc* ]]; then
            SAN_EXTRA="-fsanitize=address,undefined,signed-integer-overflow,bounds-strict"
        fi
        SAN_COMMON="-std=c11 -O1 -g -Wall -Wextra -Werror ${SAN_EXTRA}"
        set +e
        (
            # shellcheck disable=SC2086
            "${SAN_CC}" ${SAN_COMMON} -Wno-unused-function -DQ4_CPU_REF -DQ4_NO_ASM \
                -I"${ROOT_DIR}/include" -I"${ROOT_DIR}/dsp" -I"${ROOT_DIR}/dsp_img" \
                -I"${ROOT_DIR}/src" -I"${ROOT_DIR}/src_img" -I"${ROOT_DIR}/src_ocr" \
                -I"${ROOT_DIR}/src_audio" -I"${ROOT_DIR}/src_reflex" \
                -I"${ROOT_DIR}/hw_quant/v4" -I"${ROOT_DIR}/hw_quant/engram" \
                -c "${ROOT_DIR}/tests/formal/cbmc_contracts.c" -o "${SAN_OBJ_DIR}/cbmc_contracts.o" && \
            "${SAN_CC}" ${SAN_COMMON} -I"${ROOT_DIR}/src_img" -I"${ROOT_DIR}/include" -I"${ROOT_DIR}/dsp_img" \
                -c "${ROOT_DIR}/src_img/q4_img_loader.c" -o "${SAN_OBJ_DIR}/q4_img_loader.o" && \
            "${SAN_CC}" ${SAN_COMMON} -I"${ROOT_DIR}/src_audio" \
                -c "${ROOT_DIR}/src_audio/q4_audio_loader.c" -o "${SAN_OBJ_DIR}/q4_audio_loader.o" && \
            "${SAN_CC}" ${SAN_COMMON} -Wno-unused-function -DQ4_CPU_REF -DQ4_NO_ASM \
                -I"${ROOT_DIR}/src" -I"${ROOT_DIR}/include" \
                -c "${ROOT_DIR}/src/prefix_cache.c" -o "${SAN_OBJ_DIR}/prefix_cache.o" && \
            for _ocr_s in q4_ocr_math.c q4_ocr_bidi.c q4_ocr_order.c q4_ocr_img.c q4_ocr_dbnet.c q4_ocr_dsp.c q4_ocr_charlm.c q4_ocr_engine.c q4_ocr_pdf.c; do
                # shellcheck disable=SC2086
                "${SAN_CC}" ${SAN_COMMON} -I"${ROOT_DIR}/src_ocr" -I"${ROOT_DIR}/include" -I"${ROOT_DIR}/dsp_img" \
                    -c "${ROOT_DIR}/src_ocr/${_ocr_s}" -o "${SAN_OBJ_DIR}/${_ocr_s}.o" || exit 1
            done && \
            "${SAN_CC}" -O1 -g ${SAN_EXTRA} "${SAN_OBJ_DIR}"/*.o -pthread -lm -ldl -o "${SAN_BIN}"
        ) > "${TMP_DIR}/san_build.log" 2>&1
        BRC=$?
        set -e
        if [[ "${BRC}" -ne 0 ]]; then
            echo "[FAIL] Formal contracts failed to compile (rc=${BRC}):"
            cat "${TMP_DIR}/san_build.log"
            TOTAL_FAILS=$((TOTAL_FAILS + 1))
        else
            set +e
            ASAN_OPTIONS="detect_leaks=1:abort_on_error=1:halt_on_error=1" \
            UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1" \
                "${SAN_BIN}" > "${TMP_DIR}/san_run.log" 2>&1
            RRC=$?
            set -e
            cat "${TMP_DIR}/san_run.log"
            if [[ "${RRC}" -ne 0 ]]; then
                echo "[FAIL] Formal contracts sanitizer execution failed (rc=${RRC})"
                TOTAL_FAILS=$((TOTAL_FAILS + 1))
            else
                echo "[PASS] Stage 1 compiled contract proof (0 warnings, 0 ASan/UBSan/bounds/overflow errors)"
            fi
        fi
    fi
fi

# -------------------------------------------------------------------------
# Stage 2: CBMC Bounded Model Checking (6 domains / 16 entry harnesses)
# -------------------------------------------------------------------------
CBMC_PROOFS_PASSED=0
CBMC_PROOFS_TOTAL=0
CBMC_TOTAL_PROPS=0
if [[ "${RUN_CBMC}" == "1" ]]; then
    echo ""
    echo "--- [Stage 2/3] CBMC Bounded Formal Proofs (6 Domains / 16 Harnesses, incl. Real Parsers) ---"
    if [[ -z "${CBMC_BIN}" && "${USE_DOCKER}" == "1" && -z "${HARMONY_IN_STATIC_DOCKER:-}" ]] && command -v docker >/dev/null 2>&1; then
        echo "[static-gate] Local cbmc not found; running Stage 2 inside standard ${CBMC_DOCKER_IMAGE} container..."
        set +e
        docker run --rm -e HARMONY_IN_STATIC_DOCKER=1 -v "${ROOT_DIR}:/repo:ro" "${CBMC_DOCKER_IMAGE}" \
            bash /repo/tests/run_static_analysis_gate.sh --no-docker --skip-sanitizer --skip-analyzer --cbmc-timeout "${CBMC_TIMEOUT}"
        cbmc_docker_rc=$?
        set -e
        if [[ "${cbmc_docker_rc}" -ne 0 ]]; then
            TOTAL_FAILS=$((TOTAL_FAILS + 1))
        fi
    elif [[ -z "${CBMC_BIN}" ]]; then
        echo "[INFO] cbmc=unavailable in this environment — Stage 1 sanitizer contract proof executed instead."
    else
        # Format: "<harness_fn>|<extra_parser_c_rel_or_empty>|<overflow_mode:strict|modular>"
        CBMC_SPECS=(
            "proof_contract_a_q4_format||strict"
            "proof_contract_a2_fitq_modular||modular"
            "proof_contract_b1_q4im_header_fp8_rgba||strict"
            "proof_contract_b2_q4im_ming_layers||strict"
            "proof_contract_c1_q4au_header_stride|src_audio/q4_audio_loader.c|strict"
            "proof_contract_c2_q4au_istft_overlap||strict"
            "proof_contract_c3_q4au_pcm_hann_xfade||strict"
            "proof_contract_d1_udma_ring_1d_dcache||strict"
            "proof_contract_d2_udma_2d_scatter||strict"
            "proof_contract_d3_dma_pace||strict"
            "proof_contract_e_vtcm_layout||strict"
            "proof_real_q4img_parser|src_img/q4_img_loader.c|strict"
            "proof_real_q4aud_parser|src_audio/q4_audio_loader.c|strict"
            "proof_real_q4ocr_parser|src_ocr/q4_ocr_engine.c|strict"
            "proof_real_prefix_cache_parser|src/prefix_cache.c|strict"
            "proof_real_prefix_anchors|src/prefix_cache.c|strict"
        )
        CBMC_DROP_UNUSED=()
        if "${CBMC_BIN}" --help 2>&1 | grep -q -- "--drop-unused-functions"; then
            CBMC_DROP_UNUSED=(--drop-unused-functions)
        fi
        CBMC_PROOFS_TOTAL="${#CBMC_SPECS[@]}"
        for spec in "${CBMC_SPECS[@]}"; do
            IFS='|' read -r fn extra_src ovf_mode <<< "${spec}"
            CBMC_SRCS=("${ROOT_DIR}/tests/formal/cbmc_contracts.c")
            if [[ -n "${extra_src}" ]]; then
                CBMC_SRCS+=("${ROOT_DIR}/${extra_src}")
            fi
            CBMC_OVF_FLAGS=(--signed-overflow-check --unsigned-overflow-check)
            if [[ "${ovf_mode}" == "modular" ]]; then
                # Explicit mod-2^32 trellis arithmetic (FITQ SyAv): verify signed-overflow/bounds/pointers
                CBMC_OVF_FLAGS=(--signed-overflow-check)
            fi
            t0="${SECONDS}"
            set +e
            timeout "${CBMC_TIMEOUT}" "${CBMC_BIN}" \
                "${CBMC_SRCS[@]}" \
                -DQ4_CPU_REF -DQ4_NO_ASM \
                -I"${ROOT_DIR}/include" -I"${ROOT_DIR}/dsp" -I"${ROOT_DIR}/dsp_img" \
                -I"${ROOT_DIR}/src" -I"${ROOT_DIR}/src_img" -I"${ROOT_DIR}/src_ocr" \
                -I"${ROOT_DIR}/src_audio" -I"${ROOT_DIR}/src_reflex" \
                -I"${ROOT_DIR}/hw_quant/v4" -I"${ROOT_DIR}/hw_quant/engram" \
                --function "${fn}" "${CBMC_DROP_UNUSED[@]}" \
                --bounds-check --pointer-check --div-by-zero-check \
                "${CBMC_OVF_FLAGS[@]}" \
                --slice-formula --unwind 20 --unwinding-assertions \
                > "${TMP_DIR}/cbmc_${fn}.log" 2>&1
            rc=$?
            set -e
            elapsed=$((SECONDS - t0))
            prop_line="$(grep -E '^\*\* [0-9]+ of [0-9]+ failed' "${TMP_DIR}/cbmc_${fn}.log" | tail -n 1 || true)"
            verdict="$(grep -E '^VERIFICATION (SUCCESSFUL|FAILED)' "${TMP_DIR}/cbmc_${fn}.log" | tail -n 1 || true)"
            if [[ "${rc}" -eq 0 && "${verdict}" == "VERIFICATION SUCCESSFUL" ]]; then
                CBMC_PROOFS_PASSED=$((CBMC_PROOFS_PASSED + 1))
                n_props="$(echo "${prop_line}" | sed -n 's/.* of \([0-9][0-9]*\) failed.*/\1/p')"
                if [[ -n "${n_props}" ]]; then
                    CBMC_TOTAL_PROPS=$((CBMC_TOTAL_PROPS + n_props))
                fi
                echo "  [PASS] ${fn} (${elapsed}s) | ${prop_line} | ${verdict}"
            else
                echo "  [FAIL] ${fn} (rc=${rc}, ${elapsed}s) | ${prop_line:-no-summary} | ${verdict:-timeout/error}"
                grep -E "FAILURE|error|Error" "${TMP_DIR}/cbmc_${fn}.log" | head -n 8 || true
                TOTAL_FAILS=$((TOTAL_FAILS + 1))
            fi
        done
        echo "[CBMC SUMMARY] proofs_passed=${CBMC_PROOFS_PASSED}/${CBMC_PROOFS_TOTAL} total_checked_properties=${CBMC_TOTAL_PROPS}"
    fi
fi

# -------------------------------------------------------------------------
# Stage 3: Static Analyzer (`clang --analyze`, with `gcc -fanalyzer` fallback)
# -------------------------------------------------------------------------
if [[ "${RUN_ANALYZER}" == "1" ]]; then
    echo ""
    ANALYZER_MODE=""
    ARRAY_BOUND_CHECKER=""
    if [[ -n "${CLANG_BIN}" ]]; then
        ANALYZER_MODE="clang"
        _chk_std="$("${CLANG_BIN}" -cc1 -analyzer-checker-help 2>/dev/null || true)"
        _chk_alpha="$("${CLANG_BIN}" -cc1 -analyzer-checker-help-alpha 2>/dev/null || true)"
        if grep -q "security\.ArrayBound" <<< "${_chk_std}"; then
            ARRAY_BOUND_CHECKER=",security.ArrayBound"
        elif grep -q "alpha\.security\.ArrayBoundV2" <<< "${_chk_alpha}"; then
            ARRAY_BOUND_CHECKER=",alpha.security.ArrayBoundV2"
        elif grep -q "alpha\.security\.ArrayBound" <<< "${_chk_alpha}"; then
            ARRAY_BOUND_CHECKER=",alpha.security.ArrayBound"
        fi
        echo "--- [Stage 3/3] Clang Static Analyzer (core,unix,security,deadcode${ARRAY_BOUND_CHECKER}; STRICT_HIGH_BUGS=${STRICT_HIGH_BUGS}) ---"
    elif [[ -n "${GCC_BIN}" ]]; then
        ANALYZER_MODE="gcc"
        echo "--- [Stage 3/3] GCC Static Analyzer (-fanalyzer fallback; STRICT_HIGH_BUGS=${STRICT_HIGH_BUGS}) ---"
    else
        echo "[FAIL] Neither clang nor gcc found — cannot run Static Analyzer!"
        TOTAL_FAILS=$((TOTAL_FAILS + 1))
    fi

    if [[ -n "${ANALYZER_MODE}" ]]; then
        # Prepare out-of-tree web_index_hex.h for src/
        GEN_INC="${TMP_DIR}/gen_inc"
        mkdir -p "${GEN_INC}"
        if [[ -f "${ROOT_DIR}/src/build/web_index_hex.h" ]]; then
            cp "${ROOT_DIR}/src/build/web_index_hex.h" "${GEN_INC}/web_index_hex.h"
        elif [[ -f "${ROOT_DIR}/web/index.html" ]]; then
            python3 -B - "${ROOT_DIR}/web/index.html" "${GEN_INC}/web_index_hex.h" <<'PYEOF'
import sys
data = open(sys.argv[1], "rb").read()
out = [
    "#ifndef Q4_WEB_INDEX_HEX_H\n#define Q4_WEB_INDEX_HEX_H\n",
    "#include <stddef.h>\n#include <stdint.h>\n",
    f"static const size_t q4_web_index_html_len = {len(data)}u;\n",
    "static const uint8_t q4_web_index_html[] = {\n",
]
for i in range(0, len(data), 16):
    out.append("  " + ",".join(f"0x{b:02x}" for b in data[i:i+16]) + ",\n")
out.append("  0x00\n};\n#endif\n")
open(sys.argv[2], "wb").write("".join(out).encode("ascii"))
PYEOF
        fi

        extract_core_srcs() {
            local script_path="$1"
            local module_dir="$2"
            python3 -B - "${script_path}" "${module_dir}" <<'PYEOF'
import os, re, sys
script_path, mod_dir = sys.argv[1], sys.argv[2]
txt = open(script_path, "r", encoding="utf-8").read()
m = re.search(r'CORE_SRCS=\((.*?)\)', txt, re.DOTALL)
if not m:
    sys.exit(1)
for tok in re.findall(r'"([^"]+)"', m.group(1)):
    base = os.path.basename(tok)
    cand = os.path.join(mod_dir, base)
    if os.path.isfile(cand):
        print(cand)
PYEOF
        }

        ANALYZE_LOG_DIR="${TMP_DIR}/analyze_logs"
        mkdir -p "${ANALYZE_LOG_DIR}"

        run_module_analyze() {
            local mod_name="$1"
            local cflags="$2"
            shift 2
            local srcs=("$@")
            local mod_dir="${ANALYZE_LOG_DIR}/${mod_name}"
            mkdir -p "${mod_dir}"

            local pids=()
            for s in "${srcs[@]}"; do
                local base="$(basename "${s}")"
                local out_log="${mod_dir}/${base}.log"
                local rc_file="${mod_dir}/${base}.rc"
                (
                    set +e
                    if [[ "${ANALYZER_MODE}" == "clang" ]]; then
                        # shellcheck disable=SC2086
                        "${CLANG_BIN}" --analyze \
                            -Xanalyzer -analyzer-output=text \
                            -Xanalyzer "-analyzer-checker=core,unix,security,deadcode${ARRAY_BOUND_CHECKER}" \
                            ${cflags} "${s}" -o "${mod_dir}/${base}.plist" \
                            > "${out_log}" 2>&1
                    else
                        # shellcheck disable=SC2086
                        "${GCC_BIN}" -fanalyzer -c -o /dev/null \
                            ${cflags} "${s}" \
                            > "${out_log}" 2>&1
                    fi
                    echo "$?" > "${rc_file}"
                ) &
                pids+=($!)
                if [[ ${#pids[@]} -ge ${JOBS} ]]; then
                    wait "${pids[0]}" || true
                    pids=("${pids[@]:1}")
                fi
            done
            for p in "${pids[@]}"; do
                wait "${p}" || true
            done

            # Aggregate findings cleanly via Python
            python3 -B - "${mod_name}" "${mod_dir}" "${ROOT_DIR}" "${STRICT_HIGH_BUGS}" "${ANALYZER_MODE}" <<'PYEOF'
import collections, os, re, sys

mod_name, mod_dir, root_dir, strict_high, mode = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
logs = sorted(f for f in os.listdir(mod_dir) if f.endswith(".log"))
compile_errs = 0
total_warns = 0
by_checker = collections.Counter()
high_findings = []

CLANG_HIGH_PREFIXES = (
    "core.NullDereference",
    "core.DivideZero",
    "core.UndefinedBinaryOperatorResult",
    "core.uninitialized.",
    "core.StackAddressEscape",
    "core.NonNullParamChecker",
    "core.CallAndMessage",
    "unix.Malloc",
    "unix.MallocSizeof",
    "unix.MismatchedDeallocator",
    "unix.Errno",
    "unix.BlockInCriticalSection",
    "deadcode.DeadStores",
    "security.insecureAPI.strcpy",
    "security.insecureAPI.gets",
    "security.ArrayBound",
    "alpha.security.ArrayBound",
)
GCC_HIGH_PREFIXES = (
    "-Wanalyzer-null-dereference",
    "-Wanalyzer-use-after-free",
    "-Wanalyzer-double-free",
    "-Wanalyzer-out-of-bounds",
    "-Wanalyzer-malloc-leak",
    "-Wanalyzer-use-of-uninitialized-value",
    "-Wanalyzer-shift-count-overflow",
)

warn_re = re.compile(r'^(.+?):(\d+):(\d+): warning: (.+?) \[([^\]]+)\]$')

for lf in logs:
    base = lf[:-4]
    rc_path = os.path.join(mod_dir, base + ".rc")
    rc = int(open(rc_path).read().strip()) if os.path.isfile(rc_path) else 1
    txt = open(os.path.join(mod_dir, lf), "r", encoding="utf-8", errors="replace").read()
    if rc != 0:
        compile_errs += 1
        print(f"  [ERR] {mod_name}/{base} failed {mode} analyzer (rc={rc})")
        for line in txt.splitlines()[:10]:
            print("       ", line)
        continue
    for line in txt.splitlines():
        m = warn_re.match(line)
        if not m:
            continue
        fpath, lno, col, msg, checker = m.groups()
        if mode == "clang":
            if "." not in checker:
                continue
            is_high = any(checker.startswith(p) for p in CLANG_HIGH_PREFIXES)
        else:
            if not checker.startswith("-Wanalyzer-"):
                continue
            is_high = any(checker.startswith(p) for p in GCC_HIGH_PREFIXES)
        total_warns += 1
        by_checker[checker] += 1
        rel = os.path.relpath(fpath, root_dir).replace("\\", "/") if fpath.startswith(root_dir) else fpath
        if is_high:
            high_findings.append(f"{rel}:{lno}:{col} [{checker}] {msg}")

top_str = ", ".join(f"{k}={v}" for k, v in by_checker.most_common(6)) or "none"
status = "FAIL" if (compile_errs > 0 or (strict_high and len(high_findings) > 0)) else "PASS"
print(f"  [{status}] {mod_name:6s} | TUs={len(logs):2d} | compile_errs={compile_errs} | analyzer_warns={total_warns:3d} | high={len(high_findings):2d} | checkers: {top_str}")
for hf in high_findings[:60]:
    print(f"    [HIGH] {hf}")
if len(high_findings) > 60:
    print(f"    ... ({len(high_findings) - 60} more high findings; see {mod_dir})")
sys.exit(1 if status == "FAIL" else 0)
PYEOF
        }

        if module_enabled "host"; then
            mapfile -t HOST_SRCS < <(extract_core_srcs "${ROOT_DIR}/src/build_host.sh" "${ROOT_DIR}/src")
            [[ -f "${ROOT_DIR}/src/cli_main.c" ]] && HOST_SRCS+=("${ROOT_DIR}/src/cli_main.c")
            DEQ_FLAGS=""
            if [[ -f "${ROOT_DIR}/dsp/q4_dequant_ref.c" && -f "${ROOT_DIR}/dsp/q4_iq_tables.c" ]]; then
                HOST_SRCS+=("${ROOT_DIR}/dsp/q4_dequant_ref.c" "${ROOT_DIR}/dsp/q4_iq_tables.c")
                DEQ_FLAGS="-DQ4_HAVE_DEQUANT_REF -I${ROOT_DIR}/dsp"
            fi
            HOST_FLAGS="-std=c11 -O1 -I${ROOT_DIR}/src -I${GEN_INC} -I${ROOT_DIR}/include ${DEQ_FLAGS} -DQ4_CPU_REF -DQ4_NO_ASM"
            run_module_analyze "host" "${HOST_FLAGS}" "${HOST_SRCS[@]}" || TOTAL_FAILS=$((TOTAL_FAILS + 1))
        fi

        if module_enabled "img"; then
            mapfile -t IMG_SRCS < <(extract_core_srcs "${ROOT_DIR}/src_img/build_img_host.sh" "${ROOT_DIR}/src_img")
            [[ -f "${ROOT_DIR}/src_img/q4_img_cli.c" ]] && IMG_SRCS+=("${ROOT_DIR}/src_img/q4_img_cli.c")
            IMG_FLAGS="-std=c11 -O1 -I${ROOT_DIR}/src_img -I${ROOT_DIR}/include -I${ROOT_DIR}/dsp_img"
            run_module_analyze "img" "${IMG_FLAGS}" "${IMG_SRCS[@]}" || TOTAL_FAILS=$((TOTAL_FAILS + 1))
        fi

        if module_enabled "ocr"; then
            mapfile -t OCR_SRCS < <(extract_core_srcs "${ROOT_DIR}/src_ocr/build_ocr_host.sh" "${ROOT_DIR}/src_ocr")
            [[ -f "${ROOT_DIR}/src_ocr/q4_ocr_cli.c" ]] && OCR_SRCS+=("${ROOT_DIR}/src_ocr/q4_ocr_cli.c")
            OCR_FLAGS="-std=c11 -O1 -I${ROOT_DIR}/src_ocr -I${ROOT_DIR}/include -I${ROOT_DIR}/dsp_img"
            run_module_analyze "ocr" "${OCR_FLAGS}" "${OCR_SRCS[@]}" || TOTAL_FAILS=$((TOTAL_FAILS + 1))
        fi

        if module_enabled "reflex"; then
            mapfile -t REFLEX_SRCS < <(extract_core_srcs "${ROOT_DIR}/src_reflex/build_reflex_host.sh" "${ROOT_DIR}/src_reflex")
            [[ -f "${ROOT_DIR}/src_reflex/q4_reflex_cli.c" ]] && REFLEX_SRCS+=("${ROOT_DIR}/src_reflex/q4_reflex_cli.c")
            REFLEX_FLAGS="-std=c11 -O1 -I${ROOT_DIR}/src_reflex"
            run_module_analyze "reflex" "${REFLEX_FLAGS}" "${REFLEX_SRCS[@]}" || TOTAL_FAILS=$((TOTAL_FAILS + 1))
        fi

        if module_enabled "audio"; then
            mapfile -t AUDIO_SRCS < <(extract_core_srcs "${ROOT_DIR}/src_audio/build_audio.sh" "${ROOT_DIR}/src_audio")
            [[ -f "${ROOT_DIR}/src_audio/q4_audio_cli.c" ]] && AUDIO_SRCS+=("${ROOT_DIR}/src_audio/q4_audio_cli.c")
            AUDIO_FLAGS="-std=c11 -O1 -I${ROOT_DIR}/src_audio"
            run_module_analyze "audio" "${AUDIO_FLAGS}" "${AUDIO_SRCS[@]}" || TOTAL_FAILS=$((TOTAL_FAILS + 1))
        fi

        if module_enabled "tools"; then
            TOOLS_SRCS=()
            for tf in \
                "${ROOT_DIR}/tools/q4_recv.c" \
                "${ROOT_DIR}/tools/q4_fastrecv.c" \
                "${ROOT_DIR}/tools/pack_engram.c" \
                "${ROOT_DIR}/tools/hf_intelligence_eval/q4_dequant_bridge.c"; do
                [[ -f "${tf}" ]] && TOOLS_SRCS+=("${tf}")
            done
            if [[ ${#TOOLS_SRCS[@]} -gt 0 ]]; then
                TOOLS_FLAGS="-std=c11 -O1 -D_GNU_SOURCE -D_FILE_OFFSET_BITS=64 -I${ROOT_DIR}/include -I${ROOT_DIR}/dsp -I${ROOT_DIR}/tools -I${ROOT_DIR}/hw_quant/v4 -I${ROOT_DIR}/hw_quant/engram"
                run_module_analyze "tools" "${TOOLS_FLAGS}" "${TOOLS_SRCS[@]}" || TOTAL_FAILS=$((TOTAL_FAILS + 1))
            fi
        fi

        if module_enabled "dsp"; then
            DSP_SRCS=()
            for df in \
                "${ROOT_DIR}/dsp/deltanet_hmx.c" \
                "${ROOT_DIR}/dsp/moe_fused.c" \
                "${ROOT_DIR}/dsp/q4_dequant_ref.c" \
                "${ROOT_DIR}/dsp/q4_engine.c" \
                "${ROOT_DIR}/dsp/q4_fitq_ops.c" \
                "${ROOT_DIR}/dsp/q4_iq_tables.c" \
                "${ROOT_DIR}/dsp/q4_matmul.c" \
                "${ROOT_DIR}/dsp/qsa_attn.c" \
                "${ROOT_DIR}/dsp/spec_dfly2.c" \
                "${ROOT_DIR}/dsp/spec_draft.c" \
                "${ROOT_DIR}/dsp/vision_vit.c" \
                "${ROOT_DIR}/dsp_img/img_attn.c" \
                "${ROOT_DIR}/dsp_img/img_gemm.c" \
                "${ROOT_DIR}/dsp_img/img_ocr_reader.c" \
                "${ROOT_DIR}/dsp_img/img_s3_block.c" \
                "${ROOT_DIR}/dsp_img/img_video_dit.c"; do
                [[ -f "${df}" ]] && DSP_SRCS+=("${df}")
            done
            if [[ ${#DSP_SRCS[@]} -gt 0 ]]; then
                DSP_FLAGS="-std=c11 -O1 -D_POSIX_C_SOURCE=200809L -DQ4_HOST_REF -I${ROOT_DIR}/include -I${ROOT_DIR}/dsp -I${ROOT_DIR}/dsp_img -I${ROOT_DIR}/hw_quant/v4 -I${ROOT_DIR}/hw_quant/engram"
                run_module_analyze "dsp" "${DSP_FLAGS}" "${DSP_SRCS[@]}" || TOTAL_FAILS=$((TOTAL_FAILS + 1))
            fi
        fi
    fi
fi

echo ""
echo "========================================================================"
echo "[static-gate] FINAL SUMMARY: total_fails=${TOTAL_FAILS}"
echo "========================================================================"
exit "${TOTAL_FAILS}"
