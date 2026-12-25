#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Reusable cross-build script for Redmagic 11 Pro (SM8850 / Hexagon v81 / Android 16)
# Run inside Docker: ghcr.io/snapdragon-toolchain/arm64-android:v0.8
# Example from WSL2:
#   docker run --rm -v ./probe:/work \
#     ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash ./build_probe.sh
set -euo pipefail

WORK_DIR="${WORK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
OUT_DIR="${OUT_DIR:-$WORK_DIR/build}"
GEN_DIR="$OUT_DIR/gen"

HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-/opt/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04}"
ANDROID_NDK_ROOT="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"

QAIC="$HEXAGON_SDK_ROOT/ipc/fastrpc/qaic/bin/qaic"
HEX_CC="$HEXAGON_TOOLS_ROOT/Tools/bin/hexagon-clang"
ARM_CC="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang"

QURT_INC="$HEXAGON_SDK_ROOT/rtos/qurt/computev81/include"
QHL_HMX_DIR="$HEXAGON_SDK_ROOT/libs/qhl_hmx"
QHL_HVX_INT="$HEXAGON_SDK_ROOT/libs/qhl_hvx/inc/internal"
HEX_LIB_PIC="$HEXAGON_TOOLS_ROOT/Tools/target/hexagon/lib/v81/G0/pic"
CDSPRPC_LIB="$HEXAGON_SDK_ROOT/ipc/fastrpc/remote/ship/android_aarch64"

mkdir -p "$GEN_DIR"

echo "[1/3] Running qaic on npu_probe.idl..."
"$QAIC" -mdll \
    -I"$HEXAGON_SDK_ROOT/incs" \
    -I"$HEXAGON_SDK_ROOT/incs/stddef" \
    -I"$HEXAGON_SDK_ROOT/ipc/fastrpc/incs" \
    -o "$GEN_DIR" \
    "$WORK_DIR/npu_probe.idl"
ls -la "$GEN_DIR"

echo "[2/3] Building libnpu_probe_skel.so (Hexagon v81, HVX 128B, HMX)..."
HEX_CFLAGS=(
    -mv81
    -mhvx
    -mhvx-length=128B
    -mhmx
    -O3
    -G0
    -fPIC
    -Wall
    -Wextra
    -Wno-unused-parameter
    -Wno-missing-field-initializers
    -D__V_DYNAMIC__
    -I"$GEN_DIR"
    -I"$WORK_DIR"
    -I"$HEXAGON_SDK_ROOT/incs"
    -I"$HEXAGON_SDK_ROOT/incs/stddef"
    -I"$HEXAGON_SDK_ROOT/ipc/fastrpc/incs"
    -I"$QURT_INC"
    -I"$QURT_INC/qurt"
    -I"$QURT_INC/posix"
    -I"$QHL_HMX_DIR/inc/qhblas_hmx"
    -I"$QHL_HVX_INT"
)

"$HEX_CC" "${HEX_CFLAGS[@]}" -c "$GEN_DIR/npu_probe_skel.c" -o "$OUT_DIR/npu_probe_skel_idl.o"
"$HEX_CC" "${HEX_CFLAGS[@]}" -c "$WORK_DIR/npu_probe_skel.c" -o "$OUT_DIR/npu_probe_skel_impl.o"
"$HEX_CC" "${HEX_CFLAGS[@]}" -c "$WORK_DIR/hvx_bw.S" -o "$OUT_DIR/hvx_bw.o"
"$HEX_CC" "${HEX_CFLAGS[@]}" -c "$QHL_HMX_DIR/src/qhblas_hmx/qhblas_hmx_matrix_matrix_mpy_hf_sm.S" -o "$OUT_DIR/qhblas_hmx_mpy_hf_sm.o"
"$HEX_CC" "${HEX_CFLAGS[@]}" -c "$QHL_HMX_DIR/src/qhblas_hmx/qhblas_hmx_matrix_matrix_mpy_ahf.c" -o "$OUT_DIR/qhblas_hmx_mpy_ahf.o"
"$HEX_CC" "${HEX_CFLAGS[@]}" -c "$QHL_HMX_DIR/src/qhblas_hmx/qhblas_hmx_transfer_row_ahf.c" -o "$OUT_DIR/qhblas_hmx_xfer_row.o"
"$HEX_CC" "${HEX_CFLAGS[@]}" -c "$QHL_HMX_DIR/src/qhblas_hmx/qhblas_hmx_transfer_column_ahf.c" -o "$OUT_DIR/qhblas_hmx_xfer_col.o"

# Optional extra HMX ISA assembly test (check whether INT8/FP8/INT4 assemble on v81)
EXTRA_HMX_OBJ=""
if [[ -f "$WORK_DIR/hmx_extra.S" ]]; then
    if "$HEX_CC" "${HEX_CFLAGS[@]}" -c "$WORK_DIR/hmx_extra.S" -o "$OUT_DIR/hmx_extra.o" 2>"$OUT_DIR/hmx_extra_asm.log"; then
        EXTRA_HMX_OBJ="$OUT_DIR/hmx_extra.o"
        echo "  hmx_extra.S assembled cleanly!"
    else
        echo "  hmx_extra.S assembly warnings/errors (see build/hmx_extra_asm.log)"
    fi
fi

QURT_LIB_PIC="$HEXAGON_SDK_ROOT/rtos/qurt/computev81/lib/pic/libqurt.a"
(cd "$OUT_DIR" && ar x "$QURT_LIB_PIC" qurt_hmx_asm.o qurt_user_dma.o)

"$HEX_CC" \
    -mv81 -G0 -fPIC -shared \
    -nodefaultlibs \
    -Wl,-soname,libnpu_probe_skel.so \
    -Wl,-Bsymbolic \
    -Wl,--build-id \
    -Wl,--no-threads \
    -Wl,--unresolved-symbols=ignore-all \
    -Wl,-L"$HEX_LIB_PIC" \
    -o "$OUT_DIR/libnpu_probe_skel.so" \
    "$OUT_DIR/npu_probe_skel_idl.o" \
    "$OUT_DIR/npu_probe_skel_impl.o" \
    "$OUT_DIR/hvx_bw.o" \
    "$OUT_DIR/qhblas_hmx_mpy_hf_sm.o" \
    "$OUT_DIR/qhblas_hmx_mpy_ahf.o" \
    "$OUT_DIR/qhblas_hmx_xfer_row.o" \
    "$OUT_DIR/qhblas_hmx_xfer_col.o" \
    "$OUT_DIR/qurt_hmx_asm.o" \
    "$OUT_DIR/qurt_user_dma.o" \
    ${EXTRA_HMX_OBJ:+$EXTRA_HMX_OBJ} \
    "$HEX_LIB_PIC/libgcc.a" \
    "$HEX_LIB_PIC/libm.a"

echo "[3/3] Building npu_probe_host (Android aarch64 API 35)..."
ARM_CFLAGS=(
    -O3
    -fPIE
    -Wall
    -Wextra
    -Wno-unused-parameter
    -Wno-incompatible-pointer-types
    -I"$GEN_DIR"
    -I"$WORK_DIR"
    -I"$HEXAGON_SDK_ROOT/incs"
    -I"$HEXAGON_SDK_ROOT/incs/stddef"
    -I"$HEXAGON_SDK_ROOT/ipc/fastrpc/incs"
)

"$ARM_CC" "${ARM_CFLAGS[@]}" \
    -pie \
    -Wl,--rpath,/vendor/lib64 \
    "$GEN_DIR/npu_probe_stub.c" \
    "$WORK_DIR/npu_probe_host.c" \
    -L"$CDSPRPC_LIB" \
    -lcdsprpc -ldl -lm \
    -o "$OUT_DIR/npu_probe_host"

if [[ -f "$WORK_DIR/soc_noc_bench.c" && -f "$WORK_DIR/sme_probe.c" ]]; then
    echo "[4/4] Building soc_noc_bench (Oryon SME + Adreno 840v2 OpenCL + NPU NoC)..."
    "$ARM_CC" -O3 -march=armv9-a+sme -fPIE -Wall -Wextra -Wno-unused-parameter \
        -c "$WORK_DIR/sme_probe.c" -o "$OUT_DIR/sme_probe.o"
    "$ARM_CC" "${ARM_CFLAGS[@]}" \
        -pie \
        -Wl,--rpath,/vendor/lib64 \
        "$GEN_DIR/npu_probe_stub.c" \
        "$WORK_DIR/soc_noc_bench.c" \
        "$OUT_DIR/sme_probe.o" \
        -L"$CDSPRPC_LIB" \
        -lcdsprpc -ldl -lm \
        -o "$OUT_DIR/soc_noc_bench"
    ls -lh "$OUT_DIR/soc_noc_bench"
fi

if [[ -f "$WORK_DIR/map_udma_probe.c" ]]; then
    echo "[5/6] Building map_udma_probe (verified uDMA + multi-GB fastrpc_mmap)..."
    "$ARM_CC" "${ARM_CFLAGS[@]}" \
        -pie \
        -Wl,--rpath,/vendor/lib64 \
        "$GEN_DIR/npu_probe_stub.c" \
        "$WORK_DIR/map_udma_probe.c" \
        -L"$CDSPRPC_LIB" \
        -lcdsprpc -ldl -lm \
        -o "$OUT_DIR/map_udma_probe"
    ls -lh "$OUT_DIR/map_udma_probe"
fi

if [[ -f "$WORK_DIR/tier2_hybrid_probe.c" ]]; then
    echo "[6/6] Building tier2_hybrid_probe (Tier-2 Hybrid Offloading A/B probe)..."
    "$ARM_CC" "${ARM_CFLAGS[@]}" \
        -march=armv8.4-a+dotprod+fp16 \
        -Wno-missing-field-initializers \
        -pie \
        -Wl,--rpath,/vendor/lib64 \
        "$GEN_DIR/npu_probe_stub.c" \
        "$WORK_DIR/tier2_hybrid_probe.c" \
        -L"$CDSPRPC_LIB" \
        -lcdsprpc -ldl -lm \
        -o "$OUT_DIR/tier2_hybrid_probe"
    ls -lh "$OUT_DIR/tier2_hybrid_probe"
fi

echo "=== BUILD COMPLETE ==="
ls -lh "$OUT_DIR/libnpu_probe_skel.so" "$OUT_DIR/npu_probe_host"
command -v file >/dev/null 2>&1 && file "$OUT_DIR/libnpu_probe_skel.so" "$OUT_DIR/npu_probe_host" || true
