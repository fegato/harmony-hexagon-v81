#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
#
# build_vk_pb_shaders.sh - Offline SPIR-V 1.6 compiler & G1-G4 auditor for
# Engine v2.0 Pass B Vulkan CoopMat FP16 + SINT8 shaders -> src/vk_pb_coop_spv.h.
#
# CRITICAL GUARDRAIL G4 (llama.cpp#29952):
#   All CoopMat shaders (vk_pb_coop_gemm.comp, vk_pb_coop_gemm_i8.comp) MUST be
#   compiled WITHOUT -O / spirv-opt (0 OpPhi on CooperativeMatrixKHR, 0 OpFunctionCall).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_HDR="${SRC_DIR}/vk_pb_coop_spv.h"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/harmony_vk_pb_spv.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

GLSLANG_BIN="${GLSLANG:-}"
if [[ -z "${GLSLANG_BIN}" ]]; then
    if [[ -x "/var/tmp/glslang167/bin/glslang" ]]; then
        GLSLANG_BIN="/var/tmp/glslang167/bin/glslang"
    elif [[ -x "/tmp/glslang167/bin/glslang" ]]; then
        GLSLANG_BIN="/tmp/glslang167/bin/glslang"
    elif command -v glslang >/dev/null 2>&1; then
        GLSLANG_BIN="$(command -v glslang)"
    elif command -v glslangValidator >/dev/null 2>&1; then
        GLSLANG_BIN="$(command -v glslangValidator)"
    else
        echo "ERROR: glslang (>= 16.7.0) not found on PATH; set GLSLANG=/path/to/glslang" >&2
        exit 1
    fi
fi

echo "[vk-pb-spv] Using shader compiler: ${GLSLANG_BIN}"
"${GLSLANG_BIN}" --version | head -n 4

# Static Adreno 830/840 guardrail audit (G1, G2)
if grep -rnE '\b(unpack8|pack32\s*\(\s*[iu]8vec4|subgroupAdd|subgroupMax|subgroupMin)\s*\(' "${SCRIPT_DIR}"/vk_pb_*.comp "${SCRIPT_DIR}"/vk_pb_*.glsl; then
    echo "ERROR: Forbidden Adreno 840 intrinsic detected (G1/G2)!" >&2
    exit 1
fi

# is_coop:
#   0 = non-CoopMat stage shader (-O, zero Int8, zero 8-bit storage)
#   1 = FP16 CoopMat GEMM (NO -O, zero OpPhi/OpFunctionCall, zero Int8/8-bit storage)
#   2 = SINT8 CoopMat GEMM (NO -O, zero OpPhi/OpFunctionCall, allows OpCapability Int8 ONLY,
#       strictly forbids StorageBuffer8BitAccess & WorkgroupStorage8Bit!)
compile_spv() {
    local sym="$1"
    local src="$2"
    local is_coop="$3"
    shift 3
    local spv="${TMP_DIR}/${sym}.spv"
    local dis="${TMP_DIR}/${sym}.spvasm"

    if [[ "${is_coop}" != "0" ]]; then
        # G4: STRICTLY WITHOUT -O / spirv-opt!
        "${GLSLANG_BIN}" -V --target-env vulkan1.3 -g0 --spirv-val "$@" "${src}" -o "${spv}"
        "${GLSLANG_BIN}" -V --target-env vulkan1.3 -g0 --spirv-dis "$@" "${src}" -o /dev/null > "${dis}"
    else
        "${GLSLANG_BIN}" -V --target-env vulkan1.3 -g0 -O --spirv-val "$@" "${src}" -o "${spv}"
        "${GLSLANG_BIN}" -V --target-env vulkan1.3 -g0 -O --spirv-dis "$@" "${src}" -o /dev/null > "${dis}"
    fi

    if grep -qE 'OpGroupNonUniform(FAdd|IAdd|FMax|SMax|UMax|FMin|SMin|UMin)' "${dis}"; then
        echo "ERROR: ${sym} emitted forbidden OpGroupNonUniform reduction (G2)!" >&2
        exit 1
    fi
    if [[ "${is_coop}" == "2" ]]; then
        if grep -qE 'StorageBuffer8BitAccess|UniformAndStorageBuffer8BitAccess|WorkgroupStorage8Bit' "${dis}"; then
            echo "ERROR: ${sym} emitted forbidden 8-bit storage capability (G1)!" >&2
            exit 1
        fi
    else
        if grep -qE 'OpCapability\s+Int8|StorageBuffer8BitAccess|WorkgroupStorage8Bit' "${dis}"; then
            echo "ERROR: ${sym} emitted forbidden Int8/8-bit storage capability (G1)!" >&2
            exit 1
        fi
    fi
    if [[ "${sym}" == *_xor ]]; then
        if grep -q 'GroupNonUniformRotateKHR' "${dis}"; then
            echo "ERROR: ${sym} (_xor fallback) must NOT declare GroupNonUniformRotateKHR!" >&2
            exit 1
        fi
    fi
    if [[ "${is_coop}" != "0" ]]; then
        if grep -qE '\bOpFunctionCall\b' "${dis}"; then
            echo "ERROR: ${sym} emitted OpFunctionCall in CoopMat shader (G4)!" >&2
            exit 1
        fi
        if grep -qE '\bOpPhi\b' "${dis}"; then
            echo "ERROR: ${sym} emitted OpPhi in CoopMat shader (G4)!" >&2
            exit 1
        fi
        if grep -qE 'OpSelect\s+%_ptr_PhysicalStorageBuffer' "${dis}"; then
            echo "ERROR: ${sym} emitted OpSelect on PhysicalStorageBuffer pointer in CoopMat shader (G4)!" >&2
            exit 1
        fi
        if ! grep -q 'OpCooperativeMatrixMulAddKHR' "${dis}"; then
            echo "ERROR: ${sym} missing OpCooperativeMatrixMulAddKHR!" >&2
            exit 1
        fi
    fi

    local nbytes
    nbytes="$(wc -c < "${spv}")"
    printf '  [PASS] %-36s %6u B (%4u words) mode=%s\n' "${sym}" "${nbytes}" "$((nbytes / 4))" "${is_coop}"
}

echo "[vk-pb-spv] Compiling & auditing 47 Engine v2.0 Pass B SPIR-V 1.6 modules (v2-FP16 + v2-INT8 + audit)..."
# 9 FP16 + shared stage shaders
compile_spv "spv_vk_pb_prep_x_f16_xor"      "${SCRIPT_DIR}/vk_pb_prep_x_f16.comp"    0 -DQVK_USE_ROTATE=0
compile_spv "spv_vk_pb_prep_x_f16_rot"      "${SCRIPT_DIR}/vk_pb_prep_x_f16.comp"    0 -DQVK_USE_ROTATE=1
compile_spv "spv_vk_pb_swiglu_f16_xor"      "${SCRIPT_DIR}/vk_pb_swiglu_f16.comp"    0 -DQVK_USE_ROTATE=0
compile_spv "spv_vk_pb_swiglu_f16_rot"      "${SCRIPT_DIR}/vk_pb_swiglu_f16.comp"    0 -DQVK_USE_ROTATE=1
compile_spv "spv_vk_pb_down_epi_f16_xor"    "${SCRIPT_DIR}/vk_pb_down_epi_f16.comp"  0 -DQVK_USE_ROTATE=0
compile_spv "spv_vk_pb_down_epi_f16_rot"    "${SCRIPT_DIR}/vk_pb_down_epi_f16.comp"  0 -DQVK_USE_ROTATE=1
compile_spv "spv_vk_pb_zero_f32"            "${SCRIPT_DIR}/vk_pb_zero_f32.comp"      0
compile_spv "spv_vk_pb_reduce_y_active"     "${SCRIPT_DIR}/vk_pb_reduce_y_active.comp" 0
compile_spv "spv_vk_pb_audit_copy_u32"      "${SCRIPT_DIR}/vk_pb_audit_copy_u32.comp"  0

# 6 v2-INT8 stage shaders (pure uint32/int32/int64, ZERO Int8/8-bit storage!)
compile_spv "spv_vk_pb_prep_x_i8_xor"       "${SCRIPT_DIR}/vk_pb_prep_x_i8.comp"     0 -DQVK_USE_ROTATE=0
compile_spv "spv_vk_pb_prep_x_i8_rot"       "${SCRIPT_DIR}/vk_pb_prep_x_i8.comp"     0 -DQVK_USE_ROTATE=1
compile_spv "spv_vk_pb_swiglu_i8_xor"       "${SCRIPT_DIR}/vk_pb_swiglu_i8.comp"     0 -DQVK_USE_ROTATE=0
compile_spv "spv_vk_pb_swiglu_i8_rot"       "${SCRIPT_DIR}/vk_pb_swiglu_i8.comp"     0 -DQVK_USE_ROTATE=1
compile_spv "spv_vk_pb_down_epi_i8_xor"     "${SCRIPT_DIR}/vk_pb_down_epi_i8.comp"   0 -DQVK_USE_ROTATE=0
compile_spv "spv_vk_pb_down_epi_i8_rot"     "${SCRIPT_DIR}/vk_pb_down_epi_i8.comp"   0 -DQVK_USE_ROTATE=1

# 16 CoopMat FP16 GEMM variants: 4 M-buckets (M16/M32/M48/M64) x 4 FITQ32 codes (t2/t2p5/t3/t4)
for cid in 0 1 2 3; do
    case "${cid}" in
        0) cname="t2" ;;
        1) cname="t2p5" ;;
        2) cname="t3" ;;
        3) cname="t4" ;;
    esac
    compile_spv "spv_vk_pb_coop_m16_${cname}" "${SCRIPT_DIR}/vk_pb_coop_gemm.comp" 1 -DCODE_ID="${cid}" -DNUM_WAVES=1 -DCOOP_N=16 -DDBL_BUF=0
    compile_spv "spv_vk_pb_coop_m32_${cname}" "${SCRIPT_DIR}/vk_pb_coop_gemm.comp" 1 -DCODE_ID="${cid}" -DNUM_WAVES=2 -DCOOP_N=16 -DDBL_BUF=1
    compile_spv "spv_vk_pb_coop_m48_${cname}" "${SCRIPT_DIR}/vk_pb_coop_gemm.comp" 1 -DCODE_ID="${cid}" -DNUM_WAVES=3 -DCOOP_N=16 -DDBL_BUF=1
    compile_spv "spv_vk_pb_coop_m64_${cname}" "${SCRIPT_DIR}/vk_pb_coop_gemm.comp" 1 -DCODE_ID="${cid}" -DNUM_WAVES=4 -DCOOP_N=16 -DDBL_BUF=1
done

# 16 CoopMat SINT8 GEMM variants (64x16x32 -> SINT32): 4 M-buckets x 4 FITQ32 codes
for cid in 0 1 2 3; do
    case "${cid}" in
        0) cname="t2" ;;
        1) cname="t2p5" ;;
        2) cname="t3" ;;
        3) cname="t4" ;;
    esac
    compile_spv "spv_vk_pb_coop_i8_m16_${cname}" "${SCRIPT_DIR}/vk_pb_coop_gemm_i8.comp" 2 -DCODE_ID="${cid}" -DNUM_WAVES=1 -DCOOP_N=16 -DDBL_BUF=0
    compile_spv "spv_vk_pb_coop_i8_m32_${cname}" "${SCRIPT_DIR}/vk_pb_coop_gemm_i8.comp" 2 -DCODE_ID="${cid}" -DNUM_WAVES=2 -DCOOP_N=16 -DDBL_BUF=1
    compile_spv "spv_vk_pb_coop_i8_m48_${cname}" "${SCRIPT_DIR}/vk_pb_coop_gemm_i8.comp" 2 -DCODE_ID="${cid}" -DNUM_WAVES=3 -DCOOP_N=16 -DDBL_BUF=1
    compile_spv "spv_vk_pb_coop_i8_m64_${cname}" "${SCRIPT_DIR}/vk_pb_coop_gemm_i8.comp" 2 -DCODE_ID="${cid}" -DNUM_WAVES=4 -DCOOP_N=16 -DDBL_BUF=1
done

python3 - "${TMP_DIR}" "${OUT_HDR}" <<'PYEOF'
import os, struct, sys

tmp_dir, out_hdr = sys.argv[1], sys.argv[2]
names = [
    "spv_vk_pb_prep_x_f16_xor",
    "spv_vk_pb_prep_x_f16_rot",
    "spv_vk_pb_swiglu_f16_xor",
    "spv_vk_pb_swiglu_f16_rot",
    "spv_vk_pb_down_epi_f16_xor",
    "spv_vk_pb_down_epi_f16_rot",
    "spv_vk_pb_zero_f32",
    "spv_vk_pb_reduce_y_active",
    "spv_vk_pb_audit_copy_u32",
    "spv_vk_pb_prep_x_i8_xor",
    "spv_vk_pb_prep_x_i8_rot",
    "spv_vk_pb_swiglu_i8_xor",
    "spv_vk_pb_swiglu_i8_rot",
    "spv_vk_pb_down_epi_i8_xor",
    "spv_vk_pb_down_epi_i8_rot",
]
for mtag in ("m16", "m32", "m48", "m64"):
    for cname in ("t2", "t2p5", "t3", "t4"):
        names.append(f"spv_vk_pb_coop_{mtag}_{cname}")
for mtag in ("m16", "m32", "m48", "m64"):
    for cname in ("t2", "t2p5", "t3", "t4"):
        names.append(f"spv_vk_pb_coop_i8_{mtag}_{cname}")

lines = [
    "/* Auto-generated by src/shaders/build_vk_pb_shaders.sh - do not edit manually.",
    " * Pre-compiled SPIR-V 1.6 compute shaders for Engine v2.0 Pass B Vulkan CoopMat FP16 + SINT8.",
    " * CoopMat shaders compiled strictly WITHOUT -O / spirv-opt (Guardrail G4).",
    " * SPDX-License-Identifier: Apache-2.0",
    " */",
    "#ifndef Q4_VK_PB_COOP_SPV_H",
    "#define Q4_VK_PB_COOP_SPV_H",
    "",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "",
    f"#define Q4_VK_PB_SPIRV_COUNT {len(names)}u",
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

lines.append("typedef struct q4_vk_pb_spv_entry {")
lines.append("    const char     *name;")
lines.append("    const uint32_t *words;")
lines.append("    size_t          bytes;")
lines.append("} q4_vk_pb_spv_entry_t;")
lines.append("")
lines.append("static const q4_vk_pb_spv_entry_t q4_vk_pb_spv_table[Q4_VK_PB_SPIRV_COUNT] = {")
for name in names:
    lines.append(f'    {{ "{name}", {name}, sizeof({name}) }},')
lines.append("};")
lines.append("")
lines.append("#endif /* Q4_VK_PB_COOP_SPV_H */")
lines.append("")

content = "\n".join(lines).encode("ascii")
tmp_out = f"{out_hdr}.tmp.{os.getpid()}"
with open(tmp_out, "wb") as f:
    f.write(content)
os.replace(tmp_out, out_hdr)
print(f"[vk-pb-spv] Wrote {out_hdr}: {len(names)} modules, {total_bytes} bytes ({total_bytes/1024.0:.1f} KiB) .rodata")
PYEOF
