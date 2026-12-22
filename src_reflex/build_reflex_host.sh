#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# build_reflex_host.sh — Build Bare-Metal ARM64 I8MM/SDOT Tier-0 Reflex Runtime
#
# Modes:
#   ./build_reflex_host.sh cpu [--clean]          Host gcc CLI + unit tests (-Werror)
#   ./build_reflex_host.sh android [--clean]      ARM64 Android 35 standalone CLI (q4-reflex)
#   ./build_reflex_host.sh android-jni [--clean]  ARM64 Android 35 16KB JNI libharmony_reflex_engine.so
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
)

COMMON_FLAGS="-std=c11 -Wall -Wextra -Werror -I${SCRIPT_DIR}"

case "${MODE}" in
    cpu)
        CC="${CC:-gcc}"
        OBJ_DIR="${BUILD_DIR}/obj_cpu"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        CFLAGS="${COMMON_FLAGS} -O2 -g"
        echo "[build_reflex] Native host build (${CC}, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            # shellcheck disable=SC2086
            "${CC}" ${CFLAGS} -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        # shellcheck disable=SC2086
        "${CC}" ${CFLAGS} -c "${SCRIPT_DIR}/q4_reflex_cli.c" -o "${OBJ_DIR}/q4_reflex_cli.c.o"
        # shellcheck disable=SC2086
        "${CC}" ${CFLAGS} -c "${SCRIPT_DIR}/test_reflex_unit.c" -o "${OBJ_DIR}/test_reflex_unit.c.o"
        "${CC}" -O2 -g "${OBJS[@]}" "${OBJ_DIR}/q4_reflex_cli.c.o" \
            -o "${BUILD_DIR}/q4-reflex-cpu" -pthread -lm
        "${CC}" -O2 -g "${OBJS[@]}" "${OBJ_DIR}/test_reflex_unit.c.o" \
            -o "${BUILD_DIR}/test_reflex_unit" -pthread -lm
        ls -lh "${BUILD_DIR}/q4-reflex-cpu" "${BUILD_DIR}/test_reflex_unit"
        ;;

    android)
        NDK="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"
        CC="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang"
        OBJ_DIR="${BUILD_DIR}/obj_android"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        CFLAGS="${COMMON_FLAGS} -O3 -fno-math-errno -fno-trapping-math -march=armv8.2-a+fp16+dotprod -fPIE"
        ASM_FLAGS="-O3 -march=armv8.2-a+fp16+dotprod -fPIE -Wall -Wextra -Werror"
        echo "[build_reflex] ARM64 Android API 35 standalone CLI (q4-reflex, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}" "${SCRIPT_DIR}/q4_reflex_cli.c"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            # shellcheck disable=SC2086
            "${CC}" ${CFLAGS} -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        # shellcheck disable=SC2086
        "${CC}" ${ASM_FLAGS} -c "${SCRIPT_DIR}/asm/reflex_gemm_aarch64.S" -o "${OBJ_DIR}/reflex_gemm_aarch64.S.o"
        OBJS+=("${OBJ_DIR}/reflex_gemm_aarch64.S.o")
        "${CC}" -O3 -march=armv8.2-a+fp16+dotprod -fPIE -pie -Wl,-z,max-page-size=16384 \
            "${OBJS[@]}" -lm -o "${BUILD_DIR}/q4-reflex.tmp.$$"
        "${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" -s "${BUILD_DIR}/q4-reflex.tmp.$$" || true
        mv -f "${BUILD_DIR}/q4-reflex.tmp.$$" "${BUILD_DIR}/q4-reflex"
        ls -lh "${BUILD_DIR}/q4-reflex"
        ;;

    android-jni)
        NDK="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"
        CC="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang"
        OBJ_DIR="${BUILD_DIR}/obj_android_jni"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        VERSION_MAP="${SCRIPT_DIR}/harmony_reflex_jni.map"
        CFLAGS="${COMMON_FLAGS} -O3 -fno-math-errno -fno-trapping-math -march=armv8.2-a+fp16+dotprod -fPIC"
        ASM_FLAGS="-O3 -march=armv8.2-a+fp16+dotprod -fPIC -Wall -Wextra -Werror"
        echo "[build_reflex] ARM64 Android API 35 16KB JNI (libharmony_reflex_engine.so, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}" "${SCRIPT_DIR}/harmony_reflex_jni.c"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            # shellcheck disable=SC2086
            "${CC}" ${CFLAGS} -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        # shellcheck disable=SC2086
        "${CC}" ${ASM_FLAGS} -c "${SCRIPT_DIR}/asm/reflex_gemm_aarch64.S" -o "${OBJ_DIR}/reflex_gemm_aarch64.S.o"
        OBJS+=("${OBJ_DIR}/reflex_gemm_aarch64.S.o")
        "${CC}" -shared -fPIC -O3 -march=armv8.2-a+fp16+dotprod \
            -Wl,-z,max-page-size=16384 \
            -Wl,--soname,libharmony_reflex_engine.so \
            -Wl,--version-script="${VERSION_MAP}" \
            -Wl,--exclude-libs,ALL \
            "${OBJS[@]}" -lc -lm -llog \
            -o "${BUILD_DIR}/libharmony_reflex_engine.so.tmp.$$"
        "${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" --strip-unneeded \
            "${BUILD_DIR}/libharmony_reflex_engine.so.tmp.$$" || true
        mv -f "${BUILD_DIR}/libharmony_reflex_engine.so.tmp.$$" "${BUILD_DIR}/libharmony_reflex_engine.so"
        ls -lh "${BUILD_DIR}/libharmony_reflex_engine.so"
        ;;
esac
