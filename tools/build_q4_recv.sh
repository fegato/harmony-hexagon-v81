#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build standalone tools/q4_recv_arm64 (Android 12+ API 31 PIE, NDK r29)
# and optional native Linux host binary tools/q4_recv_linux.
#
# Usage (from repo root):
#   docker run --rm -v "$(pwd)/tools:/work" \
#     ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash /work/build_q4_recv.sh android
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-android}"
CFLAGS=(-std=c11 -O3 -Wall -Wextra -Werror -D_GNU_SOURCE -D_FILE_OFFSET_BITS=64 -fstack-protector-strong -D_FORTIFY_SOURCE=2)

case "$MODE" in
  android)
    NDK="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"
    CC="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang"
    STRIP="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip"
    OUT="${SCRIPT_DIR}/q4_recv_arm64"
    echo "[build] ARM64 Android API 31 PIE -> ${OUT}"
    "${CC}" "${CFLAGS[@]}" -march=armv8.2-a -fPIE -pie -Wl,-z,max-page-size=16384 \
      "${SCRIPT_DIR}/q4_recv.c" -o "${OUT}"
    "${STRIP}" -s "${OUT}"
    chmod 755 "${OUT}"
    ls -la "${OUT}"
    ;;
  linux)
    CC="${CC:-gcc}"
    OUT="${SCRIPT_DIR}/q4_recv_linux"
    echo "[build] Native Linux host -> ${OUT}"
    "${CC}" "${CFLAGS[@]}" -pthread "${SCRIPT_DIR}/q4_recv.c" -o "${OUT}"
    chmod 755 "${OUT}"
    ls -la "${OUT}"
    ;;
  *)
    echo "Usage: $0 [android|linux]" >&2
    exit 2
    ;;
esac
