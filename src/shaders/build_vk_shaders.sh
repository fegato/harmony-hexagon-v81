#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
#
# build_vk_shaders.sh - Offline SPIR-V 1.6 compiler & guardrail audito
# Compiles src/shaders/*.comp -> src/vk_spirv_blobs.h via Khronos glslang (>= 16.7.0).
#
# Usage:
#   GLSLANG=/path/to/glslang ./src/shaders/build_vk_shaders.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_HDR="${SRC_DIR}/vk_spirv_blobs.h"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/harmony_vk_spv.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

GLSLANG_BIN="${GLSLANG:-}"
if [[ -z "${GLSLANG_BIN}" ]]; then
    if command -v glslang >/dev/null 2>&1; then
        GLSLANG_BIN="$(command -v glslang)"
    elif command -v glslangValidator >/dev/null 2>&1; then
        GLSLANG_BIN="$(command -v glslangValidator)"
    else
        echo "ERROR: glslang (>= 16.7.0) not found on PATH; set GLSLANG=/path/to/glslang" >&2
        exit 1
    fi
fi

echo "[vk-spv] Using shader compiler: ${GLSLANG_BIN}"
"${GLSLANG_BIN}" --version | head -n 4

# 1. Hard static Adreno 830/840 driver guardrail gate (G1, G2, G6)
echo "[vk-spv] Running static Adreno 830/840 guardrail audit..."
if grep -rnE '\b(unpack8|pack32\s*\(\s*[iu]8vec4|subgroupAdd|subgroupMax|subgroupMin)\s*\(' "${SCRIPT_DIR}"/*.comp "${SCRIPT_DIR}"/*.glsl; then
    echo "ERROR: Forbidden Adreno 840 bug-triggering GLSL intrinsic detected (llama.cpp#30821 / ggml-vulkan:5288)!" >&2
    exit 1
fi

compile_spv() {
    local sym="$1"
    local src="$2"
    shift 2
    local spv="${TMP_DIR}/${sym}.spv"
    local dis="${TMP_DIR}/${sym}.spvasm"
    "${GLSLANG_BIN}" -V --target-env vulkan1.3 -g0 -O --spirv-val "$@" "${src}" -o "${spv}"
    if command -v spirv-val >/dev/null 2>&1; then
        spirv-val --target-env vulkan1.3 "${spv}"
    fi
    "${GLSLANG_BIN}" -V --target-env vulkan1.3 -g0 -O --spirv-dis "$@" "${src}" -o /dev/null > "${dis}"
    # Guardrail disassembly audit:
    # - ZERO OpGroupNonUniformFAdd / OpGroupNonUniformIAdd (subgroupAdd ban, G2)
    # - ZERO OpUDotKHR / OpUDotAccSatKHR in FITQ DP4A shaders (signed OpSDotAccSatKHR required!)
    if grep -qE 'OpGroupNonUniform(FAdd|IAdd|FMax|SMax|UMax)' "${dis}"; then
        echo "ERROR: ${sym} emitted forbidden OpGroupNonUniform add/max instruction!" >&2
        exit 1
    fi
    if grep -qE 'OpUDot(KHR|AccSatKHR)?\b' "${dis}"; then
        echo "ERROR: ${sym} emitted unsigned OpUDot instead of signed OpSDotAccSatKHR!" >&2
        exit 1
    fi
    if [[ "${sym}" == *_xor ]]; then
        if grep -q 'GroupNonUniformRotateKHR' "${dis}"; then
            echo "ERROR: ${sym} (_xor fallback) must NOT declare GroupNonUniformRotateKHR!" >&2
            exit 1
        fi
    fi
    if [[ "${sym}" == *gu_* || "${sym}" == *down_t* ]]; then
        if ! grep -q 'OpSDotAccSat' "${dis}"; then
            echo "ERROR: ${sym} did not emit signed OpSDotAccSat!" >&2
            exit 1
        fi
    fi
    local nbytes
    nbytes="$(wc -c < "${spv}")"
    printf '  [PASS] %-30s %6u B (%4u words)\n' "${sym}" "${nbytes}" "$((nbytes / 4))"
}

echo "[vk-spv] Compiling & validating 15 SPIR-V 1.6 compute modules..."
compile_spv "spv_vk_fitq_quant_x_xor"       "${SCRIPT_DIR}/vk_fitq_quant_x.comp"       -DQVK_USE_ROTATE=0
compile_spv "spv_vk_fitq_quant_x_rot"       "${SCRIPT_DIR}/vk_fitq_quant_x.comp"       -DQVK_USE_ROTATE=1
compile_spv "spv_vk_fitq_gu_t2"             "${SCRIPT_DIR}/vk_fitq_gu_t2.comp"
compile_spv "spv_vk_fitq_gu_t2p5"           "${SCRIPT_DIR}/vk_fitq_gu_t2p5.comp"
compile_spv "spv_vk_fitq_gu_t3"             "${SCRIPT_DIR}/vk_fitq_gu_t3.comp"
compile_spv "spv_vk_fitq_gu_t4"             "${SCRIPT_DIR}/vk_fitq_gu_t4.comp"
compile_spv "spv_vk_fitq_swiglu_quant_xor"  "${SCRIPT_DIR}/vk_fitq_swiglu_quant.comp"  -DQVK_USE_ROTATE=0
compile_spv "spv_vk_fitq_swiglu_quant_rot"  "${SCRIPT_DIR}/vk_fitq_swiglu_quant.comp"  -DQVK_USE_ROTATE=1
compile_spv "spv_vk_fitq_down_t2"           "${SCRIPT_DIR}/vk_fitq_down_t2.comp"
compile_spv "spv_vk_fitq_down_t2p5"         "${SCRIPT_DIR}/vk_fitq_down_t2p5.comp"
compile_spv "spv_vk_fitq_down_t3"           "${SCRIPT_DIR}/vk_fitq_down_t3.comp"
compile_spv "spv_vk_fitq_down_t4"           "${SCRIPT_DIR}/vk_fitq_down_t4.comp"
compile_spv "spv_vk_fitq_down_epilogue_xor" "${SCRIPT_DIR}/vk_fitq_down_epilogue.comp" -DQVK_USE_ROTATE=0
compile_spv "spv_vk_fitq_down_epilogue_rot" "${SCRIPT_DIR}/vk_fitq_down_epilogue.comp" -DQVK_USE_ROTATE=1
compile_spv "spv_vk_fitq_reduce_y"          "${SCRIPT_DIR}/vk_fitq_reduce_y.comp"

# 2. Pack all validated SPIR-V modules into deterministic C11 header src/vk_spirv_blobs.h
python3 - "${TMP_DIR}" "${OUT_HDR}" <<'PYEOF'
import os, struct, sys

tmp_dir, out_hdr = sys.argv[1], sys.argv[2]
names = [
    "spv_vk_fitq_quant_x_xor",
    "spv_vk_fitq_quant_x_rot",
    "spv_vk_fitq_gu_t2",
    "spv_vk_fitq_gu_t2p5",
    "spv_vk_fitq_gu_t3",
    "spv_vk_fitq_gu_t4",
    "spv_vk_fitq_swiglu_quant_xor",
    "spv_vk_fitq_swiglu_quant_rot",
    "spv_vk_fitq_down_t2",
    "spv_vk_fitq_down_t2p5",
    "spv_vk_fitq_down_t3",
    "spv_vk_fitq_down_t4",
    "spv_vk_fitq_down_epilogue_xor",
    "spv_vk_fitq_down_epilogue_rot",
    "spv_vk_fitq_reduce_y",
]

lines = [
    "/* Auto-generated by src/shaders/build_vk_shaders.sh - do not edit manually.",
    " * Pre-compiled SPIR-V 1.6 compute shaders for Wave-11A Vulkan 1.4 FITQ_TILE32 MoE.",
    " * Compiled via Khronos glslang (-V --target-env vulkan1.3 -g0 -O --spirv-val).",
    " * SPDX-License-Identifier: Apache-2.0",
    " */",
    "#ifndef Q4_VK_SPIRV_BLOBS_H",
    "#define Q4_VK_SPIRV_BLOBS_H",
    "",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "",
    "#define Q4_VK_FITQ_SPIRV_COUNT 15u",
    "",
]

total_bytes = 0
for name in names:
    p = os.path.join(tmp_dir, f"{name}.spv")
    raw = open(p, "rb").read()
    assert len(raw) >= 20 and (len(raw) % 4) == 0, f"Invalid SPIR-V length for {name}: {len(raw)}"
    words = struct.unpack(f"<{len(raw)//4}I", raw)
    assert words[0] == 0x07230203, f"Bad SPIR-V magic for {name}: 0x{words[0]:08x}"
    total_bytes += len(raw)
    lines.append(f"static const uint32_t {name}[{len(words)}] = {{")
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i:i+8])
        lines.append(f"    {chunk},")
    lines.append("};")
    lines.append("")

lines.append("typedef struct q4_vk_spv_entry {")
lines.append("    const char     *name;")
lines.append("    const uint32_t *words;")
lines.append("    size_t          bytes;")
lines.append("} q4_vk_spv_entry_t;")
lines.append("")
lines.append("static const q4_vk_spv_entry_t q4_vk_fitq_spv_table[Q4_VK_FITQ_SPIRV_COUNT] = {")
for name in names:
    lines.append(f'    {{ "{name}", {name}, sizeof({name}) }},')
lines.append("};")
lines.append("")
lines.append("#endif /* Q4_VK_SPIRV_BLOBS_H */")
lines.append("")

content = "\n".join(lines).encode("ascii")
tmp_out = f"{out_hdr}.tmp.{os.getpid()}"
with open(tmp_out, "wb") as f:
    f.write(content)
os.replace(tmp_out, out_hdr)
print(f"[vk-spv] Wrote {out_hdr}: {len(names)} modules, {total_bytes} bytes ({total_bytes/1024.0:.1f} KiB) .rodata")
PYEOF
