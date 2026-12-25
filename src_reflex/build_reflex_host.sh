#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# build_reflex_host.sh — Build Bare-Metal ARM64 I8MM/SDOT Tier-0 Reflex Runtime
#
# Modes:
#   ./build_reflex_host.sh cpu [--clean]          Host gcc CLI + unit tests (-Werror)
#   ./build_reflex_host.sh android [--clean]      ARM64 Android API 31 standalone CLI (q4-reflex)
#   ./build_reflex_host.sh android-jni [--clean]  ARM64 Android API 31 16KB JNI libharmony_reflex_engine.so
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
MODE="cpu"
CLEAN="${Q4_CLEAN:-0}"

for arg in "$@"; do
    case "${arg}" in
        --clean) CLEAN=1 ;;
        cpu|android|android-jni) MODE="${arg}" ;;
        *)
            echo "Usage: $0 [cpu|android|android-jni] [--clean]" >&2
            exit 2
            ;;
    esac
done

mkdir -p "${BUILD_DIR}"

CORE_SRCS=(
    "${SCRIPT_DIR}/q4_reflex_math.c"
    "${SCRIPT_DIR}/q4_reflex_engine.c"
    "${SCRIPT_DIR}/q4_reflex_fastpath.c"
)

COMMON_FLAGS=(-std=c11 -Wall -Wextra -Werror "-I${SCRIPT_DIR}")
ANDROID_API="${ANDROID_API:-31}"
# Base ARMv8.0-A for C TUs (zero SIGILL on base ARMv8.0 CPUs); reflex_gemm_aarch64.S
# uses per-function .arch directives gated at runtime via AT_HWCAP/AT_HWCAP2.
ANDROID_MARCH="${ANDROID_MARCH:-armv8-a}"
ANDROID_HARDEN=(-fstack-protector-strong -D_FORTIFY_SOURCE=2)

case "${MODE}" in
    cpu)
        CC="${CC:-gcc}"
        OBJ_DIR="${BUILD_DIR}/obj_cpu"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        CFLAGS=("${COMMON_FLAGS[@]}" -O2 -g)
        echo "[build_reflex] Native host build (${CC}, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        "${CC}" "${CFLAGS[@]}" -c "${SCRIPT_DIR}/q4_reflex_cli.c" -o "${OBJ_DIR}/q4_reflex_cli.c.o"
        "${CC}" "${CFLAGS[@]}" -c "${SCRIPT_DIR}/test_reflex_unit.c" -o "${OBJ_DIR}/test_reflex_unit.c.o"
        "${CC}" -O2 -g "${OBJS[@]}" "${OBJ_DIR}/q4_reflex_cli.c.o" \
            -o "${BUILD_DIR}/q4-reflex-cpu" -pthread -lm
        "${CC}" -O2 -g "${OBJS[@]}" "${OBJ_DIR}/test_reflex_unit.c.o" \
            -o "${BUILD_DIR}/test_reflex_unit" -pthread -lm
        ls -lh "${BUILD_DIR}/q4-reflex-cpu" "${BUILD_DIR}/test_reflex_unit"
        ;;

    android)
        NDK="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"
        CC="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android${ANDROID_API}-clang"
        OBJ_DIR="${BUILD_DIR}/obj_android"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        CFLAGS=("${COMMON_FLAGS[@]}" -O3 -fno-math-errno -fno-trapping-math "-march=${ANDROID_MARCH}" "${ANDROID_HARDEN[@]}" -fPIE)
        ASM_FLAGS=(-O3 "-march=${ANDROID_MARCH}" -fPIE -Wall -Wextra -Werror)
        echo "[build_reflex] ARM64 Android API ${ANDROID_API} standalone CLI (q4-reflex, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}" "${SCRIPT_DIR}/q4_reflex_cli.c"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        "${CC}" "${ASM_FLAGS[@]}" -c "${SCRIPT_DIR}/asm/reflex_gemm_aarch64.S" -o "${OBJ_DIR}/reflex_gemm_aarch64.S.o"
        OBJS+=("${OBJ_DIR}/reflex_gemm_aarch64.S.o")
        "${CC}" -O3 "-march=${ANDROID_MARCH}" -fstack-protector-strong -fPIE -pie -Wl,-z,max-page-size=16384 \
            "${OBJS[@]}" -lm -o "${BUILD_DIR}/q4-reflex.tmp.$$"
        "${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" -s "${BUILD_DIR}/q4-reflex.tmp.$$" || true
        mv -f "${BUILD_DIR}/q4-reflex.tmp.$$" "${BUILD_DIR}/q4-reflex"
        ls -lh "${BUILD_DIR}/q4-reflex"
        ;;

    android-jni)
        NDK="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"
        LLVM_BIN="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin"
        CC="${LLVM_BIN}/aarch64-linux-android${ANDROID_API}-clang"
        LLVM_OBJCOPY="${LLVM_BIN}/llvm-objcopy"
        LLVM_STRIP="${LLVM_BIN}/llvm-strip"
        OBJ_DIR="${BUILD_DIR}/obj_android_jni"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        VERSION_MAP="${SCRIPT_DIR}/harmony_reflex_jni.map"
        DEBUG_FLAGS=(-g1 "-fdebug-prefix-map=${ROOT_DIR}=." -fdebug-compilation-dir=.)
        CFLAGS=("${COMMON_FLAGS[@]}" -O3 "${DEBUG_FLAGS[@]}" -fno-math-errno -fno-trapping-math "-march=${ANDROID_MARCH}" "${ANDROID_HARDEN[@]}" -fPIC)
        ASM_FLAGS=(-O3 "${DEBUG_FLAGS[@]}" "-march=${ANDROID_MARCH}" -fPIC -Wall -Wextra -Werror)
        SYM_DIR="${BUILD_DIR}/symbols/arm64-v8a"
        DBG_OUT="${SYM_DIR}/libharmony_reflex_engine.so.dbg"
        echo "[build_reflex] ARM64 Android API ${ANDROID_API} 16KB JNI (libharmony_reflex_engine.so, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}" "${SCRIPT_DIR}/harmony_reflex_jni.c"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        "${CC}" "${ASM_FLAGS[@]}" -c "${SCRIPT_DIR}/asm/reflex_gemm_aarch64.S" -o "${OBJ_DIR}/reflex_gemm_aarch64.S.o"
        OBJS+=("${OBJ_DIR}/reflex_gemm_aarch64.S.o")
        mkdir -p "${SYM_DIR}"
        "${CC}" -shared -fPIC -O3 -g1 "-march=${ANDROID_MARCH}" -fstack-protector-strong \
            -Wl,-z,max-page-size=16384 \
            -Wl,--build-id=sha1 \
            -Wl,--soname,libharmony_reflex_engine.so \
            -Wl,--version-script="${VERSION_MAP}" \
            -Wl,--exclude-libs,ALL \
            "${OBJS[@]}" -lc -lm -llog \
            -o "${BUILD_DIR}/libharmony_reflex_engine.so.tmp.$$"
        "${LLVM_OBJCOPY}" --only-keep-debug \
            "${BUILD_DIR}/libharmony_reflex_engine.so.tmp.$$" \
            "${DBG_OUT}.tmp.$$"
        mv -f "${DBG_OUT}.tmp.$$" "${DBG_OUT}"
        "${LLVM_STRIP}" --strip-unneeded \
            "${BUILD_DIR}/libharmony_reflex_engine.so.tmp.$$"
        mv -f "${BUILD_DIR}/libharmony_reflex_engine.so.tmp.$$" "${BUILD_DIR}/libharmony_reflex_engine.so"
        ls -lh "${BUILD_DIR}/libharmony_reflex_engine.so" "${DBG_OUT}"
        ;;
esac
