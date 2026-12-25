#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standalone Docker cross-build for Hexagon v81 40-bit uDMA (desc_type=10) & FastRPC QoS probe
# Zero ADB calls! Run inside: ghcr.io/snapdragon-toolchain/arm64-android:v0.8
#   docker run --rm -v ./probe:/work \
#     ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash ./build_dma40_probe.sh
set -euo pipefail

WORK_DIR="${WORK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
OUT_DIR="${OUT_DIR:-$WORK_DIR/build}"
GEN_DIR="$OUT_DIR/gen_dma40"

HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-/opt/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04}"
ANDROID_NDK_ROOT="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"

QAIC="$HEXAGON_SDK_ROOT/ipc/fastrpc/qaic/bin/qaic"
HEX_CC="$HEXAGON_TOOLS_ROOT/Tools/bin/hexagon-clang"
HEX_READELF="$HEXAGON_TOOLS_ROOT/Tools/bin/hexagon-llvm-readelf"
HEX_OBJDUMP="$HEXAGON_TOOLS_ROOT/Tools/bin/hexagon-llvm-objdump"
ARM_CC="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang"
ARM_READELF="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readelf"

QURT_INC="$HEXAGON_SDK_ROOT/rtos/qurt/computev81/include"
QURT_LIB_PIC="$HEXAGON_SDK_ROOT/rtos/qurt/computev81/lib/pic/libqurt.a"
HEX_LIB_PIC="$HEXAGON_TOOLS_ROOT/Tools/target/hexagon/lib/v81/G0/pic"
CDSPRPC_LIB="$HEXAGON_SDK_ROOT/ipc/fastrpc/remote/ship/android_aarch64"

mkdir -p "$GEN_DIR"

echo "[1/3] Running qaic on dma40_qos_probe.idl..."
"$QAIC" -mdll \
    -I"$HEXAGON_SDK_ROOT/incs" \
    -I"$HEXAGON_SDK_ROOT/incs/stddef" \
    -I"$HEXAGON_SDK_ROOT/ipc/fastrpc/incs" \
    -o "$GEN_DIR" \
    "$WORK_DIR/dma40_qos_probe.idl"

echo "[2/3] Building libdma40_qos_probe_skel.so (Hexagon v81, 0 DT_NEEDED)..."
HEX_CFLAGS=(
    -std=gnu11
    -mv81
    -mhvx
    -mhvx-length=128B
    -mhmx
    -O3
    -G0
    -fPIC
    -Wall
    -Wextra
    -Werror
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
)

"$HEX_CC" "${HEX_CFLAGS[@]}" -Wno-error -c "$GEN_DIR/dma40_qos_probe_skel.c" -o "$OUT_DIR/dma40_qos_skel_idl.o"
"$HEX_CC" "${HEX_CFLAGS[@]}" -c "$WORK_DIR/dma40_qos_skel.c" -o "$OUT_DIR/dma40_qos_skel_impl.o"
(cd "$OUT_DIR" && ar x "$QURT_LIB_PIC" qurt_user_dma.o)

"$HEX_CC" \
    -mv81 -G0 -fPIC -shared \
    -nodefaultlibs \
    -Wl,-soname,libdma40_qos_probe_skel.so \
    -Wl,-Bsymbolic \
    -Wl,--build-id \
    -Wl,--no-threads \
    -Wl,--unresolved-symbols=ignore-all \
    -Wl,-L"$HEX_LIB_PIC" \
    -o "$OUT_DIR/libdma40_qos_probe_skel.so" \
    "$OUT_DIR/dma40_qos_skel_idl.o" \
    "$OUT_DIR/dma40_qos_skel_impl.o" \
    "$OUT_DIR/qurt_user_dma.o" \
    "$HEX_LIB_PIC/libgcc.a" \
    "$HEX_LIB_PIC/libm.a"

echo "[3/3] Building dma40_qos_probe (Android aarch64 API 35 PIE)..."
"$ARM_CC" \
    -O3 -fPIE -Wall -Wextra -Werror \
    -Wno-unused-parameter -Wno-incompatible-pointer-types -Wno-missing-field-initializers \
    -I"$GEN_DIR" \
    -I"$WORK_DIR" \
    -I"$HEXAGON_SDK_ROOT/incs" \
    -I"$HEXAGON_SDK_ROOT/incs/stddef" \
    -I"$HEXAGON_SDK_ROOT/ipc/fastrpc/incs" \
    -pie -Wl,--rpath,/vendor/lib64 \
    "$GEN_DIR/dma40_qos_probe_stub.c" \
    "$WORK_DIR/dma40_qos_host.c" \
    -L"$CDSPRPC_LIB" -lcdsprpc -ldl -lm \
    -o "$OUT_DIR/dma40_qos_probe"

echo "=== ELF AUDIT ==="
ls -la "$OUT_DIR/libdma40_qos_probe_skel.so" "$OUT_DIR/dma40_qos_probe"
echo "--- Skel ELF header flags ---"
"$HEX_READELF" -h "$OUT_DIR/libdma40_qos_probe_skel.so" | grep -E "Machine|Flags|Class"
echo "--- Skel DT_NEEDED (MUST be empty!) ---"
NEEDED=$("$HEX_READELF" -d "$OUT_DIR/libdma40_qos_probe_skel.so" | grep NEEDED || true)
if [[ -n "$NEEDED" ]]; then
    echo "FAIL: unexpected DT_NEEDED: $NEEDED"
    exit 1
fi
echo "  PASS: 0 DT_NEEDED"
echo "--- Skel weak HAP_* undefined symbols ---"
"$HEX_READELF" --dyn-syms "$OUT_DIR/libdma40_qos_probe_skel.so" | grep -E "HAP_mem_request|HAP_mmap" || true
echo "--- Verify release():at, dmstart, dmlink, dmpoll, dmwait, pause emitted ---"
"$HEX_OBJDUMP" -d "$OUT_DIR/dma40_qos_skel_impl.o" | grep -E "release\(|dmstart|dmlink|dmpoll|dmwait|pause\(" | head -n 30
echo "--- Host NEEDED + RUNPATH ---"
"$ARM_READELF" -d "$OUT_DIR/dma40_qos_probe" | grep -E "NEEDED|RUNPATH|RPATH"
echo "--- SHA-256 ---"
sha256sum "$OUT_DIR/libdma40_qos_probe_skel.so" "$OUT_DIR/dma40_qos_probe"
