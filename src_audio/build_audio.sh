#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# build_audio.sh — Build Bare-Metal Pure-C11/ARM64-NEON Bilingual Offline Audio Engine
#
# Modes:
#   ./build_audio.sh cpu [--clean]          Host gcc CLI (q4-audio-host) + unit tests (-Werror)
#   ./build_audio.sh android [--clean]      ARM64 Android API 31 standalone CLI (q4-audio, 16KB PT_LOAD)
#   ./build_audio.sh android-jni [--clean]  ARM64 Android API 31 16KB JNI (libharmony_audio_engine.so)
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
    "${SCRIPT_DIR}/q4_audio_loader.c"
    "${SCRIPT_DIR}/q4_audio_dsp.c"
    "${SCRIPT_DIR}/q4_audio_vad.c"
    "${SCRIPT_DIR}/q4_audio_pipeline.c"
    "${SCRIPT_DIR}/q4_asr_qwen3.c"
    "${SCRIPT_DIR}/q4_asr_cohere2.c"
    "${SCRIPT_DIR}/q4_tts_silma.c"
    "${SCRIPT_DIR}/q4_tts_audar.c"
    "${SCRIPT_DIR}/q4_tts_supertonic3.c"
    "${SCRIPT_DIR}/q4_eager_duplex.c"
)

COMMON_FLAGS=(-std=c11 -Wall -Wextra -Werror "-I${SCRIPT_DIR}")
ANDROID_API="${ANDROID_API:-31}"
# Base ARMv8.0-A for C TUs (zero SIGILL on base ARMv8.0 CPUs); audio_gemm_aarch64.S
# enables per-function .arch directives gated at runtime via AT_HWCAP/AT_HWCAP2.
ANDROID_MARCH="${ANDROID_MARCH:-armv8-a}"
ANDROID_HARDEN=(-fstack-protector-strong -D_FORTIFY_SOURCE=2)

case "${MODE}" in
    cpu)
        CC="${CC:-gcc}"
        OBJ_DIR="${BUILD_DIR}/obj_cpu"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        CFLAGS=("${COMMON_FLAGS[@]}" -O2 -g)
        echo "[build_audio] Host CPU build (${CC}, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        "${CC}" "${CFLAGS[@]}" -c "${SCRIPT_DIR}/q4_audio_cli.c" -o "${OBJ_DIR}/q4_audio_cli.c.o"
        "${CC}" "${CFLAGS[@]}" -c "${SCRIPT_DIR}/test_audio_unit.c" -o "${OBJ_DIR}/test_audio_unit.c.o"
        "${CC}" -O2 -g "${OBJS[@]}" "${OBJ_DIR}/q4_audio_cli.c.o" \
            -o "${BUILD_DIR}/q4-audio-host" -pthread -lm
        "${CC}" -O2 -g "${OBJS[@]}" "${OBJ_DIR}/test_audio_unit.c.o" \
            -o "${BUILD_DIR}/test_audio_unit" -pthread -lm
        ls -lh "${BUILD_DIR}/q4-audio-host" "${BUILD_DIR}/test_audio_unit"
        ;;

    android)
        NDK="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"
        CC="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android${ANDROID_API}-clang"
        OBJ_DIR="${BUILD_DIR}/obj_android"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        CFLAGS=("${COMMON_FLAGS[@]}" -O3 -fno-math-errno -fno-trapping-math "-march=${ANDROID_MARCH}" "${ANDROID_HARDEN[@]}" -fPIE)
        ASM_FLAGS=(-O3 "-march=${ANDROID_MARCH}" -fPIE -Wall -Wextra -Werror)
        echo "[build_audio] ARM64 Android API ${ANDROID_API} standalone CLI (q4-audio, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}" "${SCRIPT_DIR}/q4_audio_cli.c"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        if [[ -f "${SCRIPT_DIR}/asm/audio_gemm_aarch64.S" ]]; then
            "${CC}" "${ASM_FLAGS[@]}" -c "${SCRIPT_DIR}/asm/audio_gemm_aarch64.S" -o "${OBJ_DIR}/audio_gemm_aarch64.S.o"
            OBJS+=("${OBJ_DIR}/audio_gemm_aarch64.S.o")
        fi
        "${CC}" -O3 "-march=${ANDROID_MARCH}" -fstack-protector-strong -fPIE -pie -Wl,-z,max-page-size=16384 \
            "${OBJS[@]}" -lm -o "${BUILD_DIR}/q4-audio.tmp.$$"
        "${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" -s "${BUILD_DIR}/q4-audio.tmp.$$" || true
        mv -f "${BUILD_DIR}/q4-audio.tmp.$$" "${BUILD_DIR}/q4-audio"
        ls -lh "${BUILD_DIR}/q4-audio"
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
        VERSION_MAP="${SCRIPT_DIR}/harmony_audio_jni.map"
        DEBUG_FLAGS=(-g1 "-fdebug-prefix-map=${ROOT_DIR}=." -fdebug-compilation-dir=.)
        CFLAGS=("${COMMON_FLAGS[@]}" -O3 "${DEBUG_FLAGS[@]}" -fno-math-errno -fno-trapping-math "-march=${ANDROID_MARCH}" "${ANDROID_HARDEN[@]}" -fPIC)
        ASM_FLAGS=(-O3 "${DEBUG_FLAGS[@]}" "-march=${ANDROID_MARCH}" -fPIC -Wall -Wextra -Werror)
        SYM_DIR="${BUILD_DIR}/symbols/arm64-v8a"
        DBG_OUT="${SYM_DIR}/libharmony_audio_engine.so.dbg"
        echo "[build_audio] ARM64 Android API ${ANDROID_API} 16KB JNI (libharmony_audio_engine.so, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}" "${SCRIPT_DIR}/q4_audio_jni.c"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        if [[ -f "${SCRIPT_DIR}/asm/audio_gemm_aarch64.S" ]]; then
            "${CC}" "${ASM_FLAGS[@]}" -c "${SCRIPT_DIR}/asm/audio_gemm_aarch64.S" -o "${OBJ_DIR}/audio_gemm_aarch64.S.o"
            OBJS+=("${OBJ_DIR}/audio_gemm_aarch64.S.o")
        fi
        mkdir -p "${SYM_DIR}"
        "${CC}" -shared -fPIC -O3 -g1 "-march=${ANDROID_MARCH}" -fstack-protector-strong \
            -Wl,-z,max-page-size=16384 \
            -Wl,--build-id=sha1 \
            -Wl,--soname,libharmony_audio_engine.so \
            -Wl,--version-script="${VERSION_MAP}" \
            -Wl,--exclude-libs,ALL \
            "${OBJS[@]}" -lc -lm -llog \
            -o "${BUILD_DIR}/libharmony_audio_engine.so.tmp.$$"
        "${LLVM_OBJCOPY}" --only-keep-debug \
            "${BUILD_DIR}/libharmony_audio_engine.so.tmp.$$" \
            "${DBG_OUT}.tmp.$$"
        mv -f "${DBG_OUT}.tmp.$$" "${DBG_OUT}"
        "${LLVM_STRIP}" --strip-unneeded \
            "${BUILD_DIR}/libharmony_audio_engine.so.tmp.$$"
        mv -f "${BUILD_DIR}/libharmony_audio_engine.so.tmp.$$" "${BUILD_DIR}/libharmony_audio_engine.so"
        ls -lh "${BUILD_DIR}/libharmony_audio_engine.so" "${DBG_OUT}"
        ;;
esac
