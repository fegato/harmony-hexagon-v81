#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# build_img_host.sh — Build Standalone Bare-Metal Harmony Host Image Engine
#
# Modes:
#   ./build_img_host.sh cpu [--clean]          Host gcc CPU-ref CLI + unit tests (-Werror)
#   ./build_img_host.sh android [--clean]      ARM64 Android API 31 standalone CLI (q4-img, dlopen)
#   ./build_img_host.sh android-jni [--clean]  ARM64 Android API 31 16KB JNI libharmony_image_engine.so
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
    "${SCRIPT_DIR}/q4_img_loader.c"
    "${SCRIPT_DIR}/q4_img_stream.c"
    "${SCRIPT_DIR}/q4_img_math.c"
    "${SCRIPT_DIR}/q4_img_scheduler.c"
    "${SCRIPT_DIR}/q4_img_vae.c"
    "${SCRIPT_DIR}/q4_img_vae_ocl.c"
    "${SCRIPT_DIR}/q4_img_tokcache.c"
    "${SCRIPT_DIR}/q4_img_dit_ming.c"
    "${SCRIPT_DIR}/q4_img_te_ming.c"
    "${SCRIPT_DIR}/q4_img_dit_flux2.c"
    "${SCRIPT_DIR}/q4_img_te_qwen3.c"
    "${SCRIPT_DIR}/q4_img_fastrpc_dl.c"
    "${SCRIPT_DIR}/q4_img_fastrpc.c"
    "${SCRIPT_DIR}/q4_img_runtime.c"
)

COMMON_FLAGS=(-std=c11 -Wall -Wextra -Werror "-I${SCRIPT_DIR}" "-I${ROOT_DIR}/include" "-I${ROOT_DIR}/dsp_img")
ANDROID_API="${ANDROID_API:-31}"
# Base ARMv8.0-A (zero SIGILL on base ARMv8.0 CPUs; arm64_img_neon.S uses standard ARMv8.0 NEON)
ANDROID_MARCH="${ANDROID_MARCH:-armv8-a}"
ANDROID_HARDEN=(-fstack-protector-strong -D_FORTIFY_SOURCE=2)

case "${MODE}" in
    cpu)
        CC="${CC:-gcc}"
        OBJ_DIR="${BUILD_DIR}/obj_cpu"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        CFLAGS=("${COMMON_FLAGS[@]}" -O2 -g)
        echo "[build_img] CPU-ref native host build (${CC}, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        "${CC}" "${CFLAGS[@]}" -c "${SCRIPT_DIR}/q4_img_cli.c" -o "${OBJ_DIR}/q4_img_cli.c.o"
        "${CC}" "${CFLAGS[@]}" -c "${SCRIPT_DIR}/test_img_host_unit.c" -o "${OBJ_DIR}/test_img_host_unit.c.o"
        "${CC}" -O2 -g "${OBJS[@]}" "${OBJ_DIR}/q4_img_cli.c.o" \
            -o "${BUILD_DIR}/q4-img-cpu" -pthread -lm -ldl
        "${CC}" -O2 -g "${OBJS[@]}" "${OBJ_DIR}/test_img_host_unit.c.o" \
            -o "${BUILD_DIR}/test_img_host_unit" -pthread -lm -ldl
        ls -lh "${BUILD_DIR}/q4-img-cpu" "${BUILD_DIR}/test_img_host_unit"
        ;;

    android)
        NDK="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"
        SDK="${HEXAGON_SDK_ROOT:-/opt/hexagon/6.7.0.0}"
        CC="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android${ANDROID_API}-clang"
        RPC_INC=("-I${SDK}/incs" "-I${SDK}/incs/stddef" "-I${SDK}/ipc/fastrpc/incs")
        OBJ_DIR="${BUILD_DIR}/obj_android"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        STUB_SRC=""
        STUB_DEF=()
        if [[ -f "${ROOT_DIR}/dsp_img/build/q4_img_dsp_stub.c" ]]; then
            STUB_SRC="${ROOT_DIR}/dsp_img/build/q4_img_dsp_stub.c"
            RPC_INC+=("-I${ROOT_DIR}/dsp_img/build")
            STUB_DEF=(-DQ4_IMG_HAVE_DSP_STUB)
            if grep -q "q4_img_dsp_moe_chunk" "${ROOT_DIR}/dsp_img/build/q4_img_dsp.h" 2>/dev/null; then
                STUB_DEF+=(-DQ4_IMG_HAVE_DSP_MOE_CHUNK)
            fi
            if grep -q "q4_img_dsp_yield_vtcm" "${ROOT_DIR}/dsp_img/build/q4_img_dsp.h" 2>/dev/null; then
                STUB_DEF+=(-DQ4_IMG_HAVE_DSP_PREEMPT)
            fi
            if grep -q "q4_img_dsp_ocr_reader_run" "${ROOT_DIR}/dsp_img/build/q4_img_dsp.h" 2>/dev/null; then
                STUB_DEF+=(-DQ4_IMG_HAVE_DSP_OCR_READER)
            fi
        fi
        # Dynamic dlopen("libcdsprpc.so") so q4-img ALSO has 0 vendor DT_NEEDED!
        CFLAGS=("${COMMON_FLAGS[@]}" "${RPC_INC[@]}" "${STUB_DEF[@]}" -DQ4_IMG_APK_DLOPEN -O3 "-march=${ANDROID_MARCH}" "${ANDROID_HARDEN[@]}" -fPIE)
        ASM_FLAGS=(-O3 "-march=${ANDROID_MARCH}" -fPIE -Wall -Wextra -Werror)
        STUB_CFLAGS=(-std=c11 "${RPC_INC[@]}" -O3 "-march=${ANDROID_MARCH}" "${ANDROID_HARDEN[@]}" -fPIE -Wno-unused-parameter -Wno-incompatible-pointer-types)
        echo "[build_img] ARM64 Android API ${ANDROID_API} standalone CLI (q4-img, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}" "${SCRIPT_DIR}/q4_img_cli.c"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        if [[ -f "${SCRIPT_DIR}/asm/arm64_img_neon.S" ]]; then
            "${CC}" "${ASM_FLAGS[@]}" -c "${SCRIPT_DIR}/asm/arm64_img_neon.S" -o "${OBJ_DIR}/arm64_img_neon.S.o"
            OBJS+=("${OBJ_DIR}/arm64_img_neon.S.o")
        fi
        if [[ -n "${STUB_SRC}" ]]; then
            "${CC}" "${STUB_CFLAGS[@]}" -c "${STUB_SRC}" -o "${OBJ_DIR}/q4_img_dsp_stub.c.o"
            OBJS+=("${OBJ_DIR}/q4_img_dsp_stub.c.o")
        fi
        "${CC}" -O3 "-march=${ANDROID_MARCH}" -fstack-protector-strong -fPIE -pie -Wl,-z,max-page-size=16384 \
            "${OBJS[@]}" -lm -ldl -o "${BUILD_DIR}/q4-img.tmp.$$"
        "${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" -s "${BUILD_DIR}/q4-img.tmp.$$" || true
        mv -f "${BUILD_DIR}/q4-img.tmp.$$" "${BUILD_DIR}/q4-img"
        ls -lh "${BUILD_DIR}/q4-img"
        ;;

    android-jni)
        NDK="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"
        SDK="${HEXAGON_SDK_ROOT:-/opt/hexagon/6.7.0.0}"
        LLVM_BIN="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin"
        CC="${LLVM_BIN}/aarch64-linux-android${ANDROID_API}-clang"
        LLVM_OBJCOPY="${LLVM_BIN}/llvm-objcopy"
        LLVM_STRIP="${LLVM_BIN}/llvm-strip"
        RPC_INC=("-I${SDK}/incs" "-I${SDK}/incs/stddef" "-I${SDK}/ipc/fastrpc/incs")
        OBJ_DIR="${BUILD_DIR}/obj_android_jni"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        STUB_SRC=""
        STUB_DEF=()
        if [[ -f "${ROOT_DIR}/dsp_img/build/q4_img_dsp_stub.c" ]]; then
            STUB_SRC="${ROOT_DIR}/dsp_img/build/q4_img_dsp_stub.c"
            RPC_INC+=("-I${ROOT_DIR}/dsp_img/build")
            STUB_DEF=(-DQ4_IMG_HAVE_DSP_STUB)
            if grep -q "q4_img_dsp_moe_chunk" "${ROOT_DIR}/dsp_img/build/q4_img_dsp.h" 2>/dev/null; then
                STUB_DEF+=(-DQ4_IMG_HAVE_DSP_MOE_CHUNK)
            fi
            if grep -q "q4_img_dsp_yield_vtcm" "${ROOT_DIR}/dsp_img/build/q4_img_dsp.h" 2>/dev/null; then
                STUB_DEF+=(-DQ4_IMG_HAVE_DSP_PREEMPT)
            fi
            if grep -q "q4_img_dsp_ocr_reader_run" "${ROOT_DIR}/dsp_img/build/q4_img_dsp.h" 2>/dev/null; then
                STUB_DEF+=(-DQ4_IMG_HAVE_DSP_OCR_READER)
            fi
        fi
        VERSION_MAP="${SCRIPT_DIR}/harmony_image_jni.map"
        DEBUG_FLAGS=(-g1 "-fdebug-prefix-map=${ROOT_DIR}=." -fdebug-compilation-dir=.)
        CFLAGS=("${COMMON_FLAGS[@]}" "${RPC_INC[@]}" "${STUB_DEF[@]}" -DQ4_IMG_APK_DLOPEN -O3 "${DEBUG_FLAGS[@]}" "-march=${ANDROID_MARCH}" "${ANDROID_HARDEN[@]}" -fPIC)
        ASM_FLAGS=(-O3 "${DEBUG_FLAGS[@]}" "-march=${ANDROID_MARCH}" -fPIC -Wall -Wextra -Werror)
        STUB_CFLAGS=(-std=c11 "${RPC_INC[@]}" -O3 "${DEBUG_FLAGS[@]}" "-march=${ANDROID_MARCH}" "${ANDROID_HARDEN[@]}" -fPIC -Wno-unused-parameter -Wno-incompatible-pointer-types)
        SYM_DIR="${BUILD_DIR}/symbols/arm64-v8a"
        DBG_OUT="${SYM_DIR}/libharmony_image_engine.so.dbg"
        echo "[build_img] ARM64 Android API ${ANDROID_API} 16KB JNI (libharmony_image_engine.so, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}" "${SCRIPT_DIR}/q4_img_jni.c"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        if [[ -f "${SCRIPT_DIR}/asm/arm64_img_neon.S" ]]; then
            "${CC}" "${ASM_FLAGS[@]}" -c "${SCRIPT_DIR}/asm/arm64_img_neon.S" -o "${OBJ_DIR}/arm64_img_neon.S.o"
            OBJS+=("${OBJ_DIR}/arm64_img_neon.S.o")
        fi
        if [[ -n "${STUB_SRC}" ]]; then
            "${CC}" "${STUB_CFLAGS[@]}" -c "${STUB_SRC}" -o "${OBJ_DIR}/q4_img_dsp_stub.c.o"
            OBJS+=("${OBJ_DIR}/q4_img_dsp_stub.c.o")
        fi
        mkdir -p "${SYM_DIR}"
        "${CC}" -shared -fPIC -O3 -g1 "-march=${ANDROID_MARCH}" -fstack-protector-strong \
            -Wl,-z,max-page-size=16384 \
            -Wl,--build-id=sha1 \
            -Wl,--soname,libharmony_image_engine.so \
            -Wl,--version-script="${VERSION_MAP}" \
            -Wl,--exclude-libs,ALL \
            "${OBJS[@]}" -lc -lm -ldl -llog \
            -o "${BUILD_DIR}/libharmony_image_engine.so.tmp.$$"
        "${LLVM_OBJCOPY}" --only-keep-debug \
            "${BUILD_DIR}/libharmony_image_engine.so.tmp.$$" \
            "${DBG_OUT}.tmp.$$"
        mv -f "${DBG_OUT}.tmp.$$" "${DBG_OUT}"
        "${LLVM_STRIP}" --strip-unneeded \
            "${BUILD_DIR}/libharmony_image_engine.so.tmp.$$"
        mv -f "${BUILD_DIR}/libharmony_image_engine.so.tmp.$$" "${BUILD_DIR}/libharmony_image_engine.so"
        ls -lh "${BUILD_DIR}/libharmony_image_engine.so" "${DBG_OUT}"
        ;;
esac
