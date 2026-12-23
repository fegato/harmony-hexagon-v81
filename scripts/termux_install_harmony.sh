#!/usr/bin/env sh
# SPDX-License-Identifier: Apache-2.0
# termux_install_harmony.sh - One-command Android 16 Termux installer for Harmony Qwen4-35B-A3B
#
# Layout (Android 16 SELinux + noexec compliant):
#   - Executables + DSP skel : $HOME/harmony/{q4-npu,libq4_dsp_skel.so,termux_launch.sh}
#   - CLI wrapper            : $PREFIX/bin/harmony
#   - Large model weights    : /sdcard/Android/data/com.termux/files/harmony/
#   - Termux:Widget 1-tap    : $HOME/.shortcuts/Harmony-API.sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "${SCRIPT_DIR}/.." && pwd)"
HARMONY_DIR="${HARMONY_HOME:-${HOME}/harmony}"
WEIGHT_DIR="/sdcard/Android/data/com.termux/files/harmony"

BIN_SRC=""
SKEL_SRC=""
INSTALL_WIDGET=1

while [ $# -gt 0 ]; do
    case "$1" in
        --bin)
            [ $# -ge 2 ] || { echo "[install] ERROR: --bin requires a path" >&2; exit 2; }
            BIN_SRC="$2"
            shift 2
            ;;
        --skel)
            [ $# -ge 2 ] || { echo "[install] ERROR: --skel requires a path" >&2; exit 2; }
            SKEL_SRC="$2"
            shift 2
            ;;
        --no-widget)
            INSTALL_WIDGET=0
            shift
            ;;
        -h|--help)
            cat <<'EOF'
Usage: termux_install_harmony.sh [--bin <path/to/q4-npu>] [--skel <path/to/libq4_dsp_skel.so>] [--no-widget]

Installs Harmony Qwen4-35B-A3B for Android 16 Termux:
  1. Copies q4-npu, libq4_dsp_skel.so, and termux_launch.sh into $HOME/harmony/
  2. Installs $PREFIX/bin/harmony command wrapper
  3. Prepares /sdcard/Android/data/com.termux/files/harmony/ for large weights
  4. Generates optional Termux:Widget 1-tap ~/.shortcuts/Harmony-API.sh
EOF
            exit 0
            ;;
        *)
            echo "[install] Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

# Auto-discover q4-npu & libq4_dsp_skel.so if not passed explicitly
if [ -z "${BIN_SRC}" ]; then
    for cand in \
        "${SCRIPT_DIR}/q4-npu" \
        "${REPO_ROOT}/src/build/q4-npu" \
        "${REPO_ROOT}/src/build/q4-npu-v49" \
        "${WEIGHT_DIR}/q4-npu" \
        "/data/local/tmp/q4/q4-npu"; do
        if [ -f "${cand}" ]; then
            BIN_SRC="${cand}"
            break
        fi
    done
fi

if [ -z "${SKEL_SRC}" ]; then
    for cand in \
        "${SCRIPT_DIR}/libq4_dsp_skel.so" \
        "${REPO_ROOT}/dsp/build/libq4_dsp_skel.so" \
        "${WEIGHT_DIR}/libq4_dsp_skel.so" \
        "/data/local/tmp/q4/libq4_dsp_skel.so"; do
        if [ -f "${cand}" ]; then
            SKEL_SRC="${cand}"
            break
        fi
    done
fi

echo "=== Installing Harmony Qwen4-35B-A3B into ${HARMONY_DIR} ==="
mkdir -p "${HARMONY_DIR}"

cp -f "${SCRIPT_DIR}/termux_launch.sh" "${HARMONY_DIR}/termux_launch.sh"
chmod 755 "${HARMONY_DIR}/termux_launch.sh"
echo "  [OK]   Installed ${HARMONY_DIR}/termux_launch.sh"

if [ -n "${BIN_SRC}" ] && [ -f "${BIN_SRC}" ]; then
    cp -f "${BIN_SRC}" "${HARMONY_DIR}/q4-npu"
    chmod 755 "${HARMONY_DIR}/q4-npu"
    echo "  [OK]   Installed ${HARMONY_DIR}/q4-npu (from ${BIN_SRC})"
else
    echo "  [WARN] q4-npu binary not found; pass --bin <path> or copy it into ${HARMONY_DIR}/q4-npu"
fi

if [ -n "${SKEL_SRC}" ] && [ -f "${SKEL_SRC}" ]; then
    cp -f "${SKEL_SRC}" "${HARMONY_DIR}/libq4_dsp_skel.so"
    chmod 644 "${HARMONY_DIR}/libq4_dsp_skel.so"
    echo "  [OK]   Installed ${HARMONY_DIR}/libq4_dsp_skel.so (from ${SKEL_SRC})"
else
    echo "  [WARN] libq4_dsp_skel.so not found; pass --skel <path> or copy it into ${HARMONY_DIR}/libq4_dsp_skel.so"
fi

sh_quote() {
    # Emit a POSIX-shell single-quoted literal safe for any characters in $1
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

# Install $PREFIX/bin/harmony wrapper when running inside Termux
if [ -n "${PREFIX:-}" ] && [ -d "${PREFIX}/bin" ]; then
    WRAPPER="${PREFIX}/bin/harmony"
    QUOTED_LAUNCHER="$(sh_quote "${HARMONY_DIR}/termux_launch.sh")"
    {
        printf '%s\n' '#!/usr/bin/env sh'
        printf 'exec %s "$@"\n' "${QUOTED_LAUNCHER}"
    } > "${WRAPPER}"
    chmod 755 "${WRAPPER}"
    echo "  [OK]   Installed wrapper ${WRAPPER}"
else
    echo "  [INFO] \$PREFIX/bin not detected; invoke directly via ${HARMONY_DIR}/termux_launch.sh"
fi

# Prepare shared Android 16 weight staging directory
if mkdir -p "${WEIGHT_DIR}" 2>/dev/null; then
    echo "  [OK]   Weight directory ready: ${WEIGHT_DIR}"
else
    echo "  [INFO] Could not create ${WEIGHT_DIR} (run termux-setup-storage if using /sdcard)"
fi

# Optional Termux:Widget 1-tap API server shortcut
if [ "${INSTALL_WIDGET}" -eq 1 ]; then
    SHORTCUT_DIR="${HOME}/.shortcuts"
    if mkdir -p "${SHORTCUT_DIR}" 2>/dev/null; then
        WIDGET_SH="${SHORTCUT_DIR}/Harmony-API.sh"
        QUOTED_LAUNCHER="$(sh_quote "${HARMONY_DIR}/termux_launch.sh")"
        {
            printf '%s\n' '#!/usr/bin/env sh'
            printf '%s\n' '# 1-tap Termux:Widget launcher for Harmony OpenAI API + Web UI'
            printf 'exec %s serve --port 8080\n' "${QUOTED_LAUNCHER}"
        } > "${WIDGET_SH}"
        chmod 755 "${WIDGET_SH}"
        echo "  [OK]   Installed Termux:Widget 1-tap shortcut: ${WIDGET_SH}"
    fi
fi

echo ""
echo "=== Running harmony doctor ==="
"${HARMONY_DIR}/termux_launch.sh" doctor || true
