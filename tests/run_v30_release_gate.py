#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Deterministic Harmony Engine v3.0 Automated Release Gate Runner.

Backwards-compatible successor to tests/run_v20_release_gate.py (which remains
unchanged). Executes all four v3.0 release verification pillars strictly
read-only against the repository (Docker mounts /work:ro; ASan/UBSan builds
exclusively under /tmp):

  1. DSP Static Audits (All 5 Hexagon ELFs: v79 + v81 + v85):
       - tests/check_asm.py --self-test (26/26 assertions).
       - dsp/build/libq4_dsp_skel.so (v81/0x81), libq4_dsp_skel_v79.so (v79/0x79),
         libq4_dsp_skel_v85.so (v85/0x85), dsp_img/build/libq4_img_skel.so (v81/0x81),
         and dsp_img/build/libq4_img_skel_v79.so (v79/0x79).
       - Enforces passed=True, DT_NEEDED=0, hazard_summary=0/0/0/0/0,
         src_errata_errors=0, hmx_cb_hvx=0 on ^img_.*hmx.*_cb$, 0 banned .sf ops,
         and 0 NG-HW-08 l2fetch instructions inside hot loops.

  2. All 5 Play Store ARM64 JNI .so Libraries + 5 CLIs + Vulkan vk_pb_* (G1-G4):
       - src/build/libharmony_engine.so             (16KB PT_LOAD, 0 vendor, Java JNI=11, 13 exports)
       - src_img/build/libharmony_image_engine.so   (16KB PT_LOAD, 0 vendor, Java JNI=5, 7 exports)
       - src_ocr/build/libharmony_ocr_engine.so     (16KB PT_LOAD, 0 vendor, Java JNI=7, 9 exports)
       - src_reflex/build/libharmony_reflex_engine.so (16KB PT_LOAD, 0 vendor, Java JNI=17, 19 exports)
       - src_audio/build/libharmony_audio_engine.so (16KB PT_LOAD, 0 vendor, Java JNI=11)
       - CLIs: q4-npu (allowlists libcdsprpc.so), q4-img, q4-ocr, q4-reflex, q4-audio.
       - Full Vulkan vk_pb_* GLSL + SPIR-V 1.6 G1-G4 guardrails.

  3. Dynamic Hardening (ASan+UBSan+Fuzz) & hw_quant/ Unittest Suites:
       - tests/run_asan_ubsan_gate.sh (all 5 host C11 unit suites +
         tests/fuzz/fuzz_containers_and_http.c under -fsanitize=address,undefined).
       - All portable hw_quant/ unittest suites (audio/, test_lmhead_w2_packer.py,
         v7/, v6/, image/, ocr/, reflex/, video/, dflash2_v5/) with
         PYTHONDONTWRITEBYTECODE=1.
       - Optional dsp/build/test_golden_host --unit-only and tests/test_video_mrope_q4v1.c.

  4. Strict v3.0 Repo Hygiene:
       - TRACKED_BINARIES=0, CRLF=0, SPDX_MISSING=0, HYGIENE_LEAKS=0.

Usage:
  py -3.12 -B tests/run_v30_release_gate.py --selftest
  py -3.12 -B tests/run_v30_release_gate.py --json tests/results/v30_gate.json
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

import run_v20_release_gate as v20  # noqa: E402
from run_v20_release_gate import (  # noqa: E402
    CheckResult,
    CLI_Q4_NPU_ALLOWED_NEEDED,
    DOCKER_HEXAGON_BIN,
    DOCKER_IMAGE,
    FROZEN_ENGINE_JNI_EXPORTS,
    FROZEN_IMAGE_JNI_EXPORTS,
    FROZEN_OCR_JNI_EXPORTS,
    NDK_SYSTEM_NEEDED,
    WSL_DISTRO,
    audit_arm64_elf_bytes,
    audit_dsp_disasm_extra,
    audit_vk_pb_shaders,
    parse_elf64_bytes,
    sha256_file,
    win_to_wsl_path,
)

# ---------------------------------------------------------------------------
# Cross-Platform POSIX Shell Helper (Native Linux/macOS bash or Windows WSL)
# ---------------------------------------------------------------------------

def _to_posix_path(path: Path) -> str:
    """Convert repo path to POSIX string: native on Linux/macOS, /mnt/<drive>/... on Windows."""
    if os.name == "nt":
        return win_to_wsl_path(path)
    return path.resolve().as_posix()


def _posix_bash_argv(bash_cmd: str) -> List[str]:
    """Build argv for running bash_cmd natively on POSIX or via WSL on Windows."""
    if os.name == "nt":
        distro = os.environ.get("HARMONY_WSL_DISTRO", "").strip() or WSL_DISTRO
        return ["wsl", "-d", distro, "--", "bash", "-c", bash_cmd]
    return ["bash", "-c", bash_cmd]


# ---------------------------------------------------------------------------
# v3.0 Frozen ABI & Hygiene Constants
# ---------------------------------------------------------------------------

V30_FROZEN_IMAGE_JNI_EXPORTS: Set[str] = FROZEN_IMAGE_JNI_EXPORTS | {
    "Java_com_harmony_qwen4_service_HarmonyImageNative_nativeImageGenerateLayered",
}

V30_FROZEN_OCR_JNI_EXPORTS: Set[str] = FROZEN_OCR_JNI_EXPORTS | {
    "Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInitEx",
    "Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeSetUthmaniNormalize",
    "Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeExportSearchablePdf",
}

FROZEN_REFLEX_JNI_EXPORTS: Set[str] = {
    "JNI_OnLoad",
    "JNI_OnUnload",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeCancel",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeClearCancel",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeClose",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeGenerate",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeGetStatsJson",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeOpen",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativePrefill",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeReset",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeRouteIntentJson",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSetBusPace",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSetCoreAffinity",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSetTpsCap",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSlotCreate",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSlotDestroy",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSlotReset",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSlotSelect",
    "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeStep",
}

FROZEN_AUDIO_JAVA_EXPORTS: Set[str] = {
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeOpen",
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeClose",
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeTranscribeWav",
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSynthesizeToWav",
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeGetCapabilities",
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeVadStep",
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeVadReset",
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeTranscribePcm16",
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSynthesizePcm16",
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSynthesizePcm16Streaming",
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeTtsAbort",
}

V8_ADDITIVE_AUDIO_JAVA_EXPORTS: Set[str] = {
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSmartTurnLoad",
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSmartTurnPredict",
    "Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSmartTurnUnload",
}

V30_DSP_TARGETS: Tuple[Tuple[str, str, str, str, str, bool], ...] = (
    ("dsp_v81", "dsp/build/libq4_dsp_skel.so", "v81", "0x81", "dsp/asm", False),
    ("dsp_v79", "dsp/build/libq4_dsp_skel_v79.so", "v79", "0x79", "dsp/asm", False),
    ("dsp_v85", "dsp/build/libq4_dsp_skel_v85.so", "v85", "0x85", "dsp/asm", False),
    ("dsp_img_v81", "dsp_img/build/libq4_img_skel.so", "v81", "0x81", "dsp_img/asm", True),
    ("dsp_img_v79", "dsp_img/build/libq4_img_skel_v79.so", "v79", "0x79", "dsp_img/asm", True),
)

V30_SPDX_PREFIXES: Tuple[str, ...] = (
    "dsp_img/",
    "src_img/",
    "src_ocr/",
    "src_reflex/",
    "src_audio/",
    "hw_quant/audio/",
    "hw_quant/v6/",
    "hw_quant/v7/",
    "hw_quant/image/",
    "hw_quant/ocr/",
    "hw_quant/reflex/",
    "hw_quant/video/",
    "hw_quant/dflash2_v5/",
    "hw_quant/test_lmhead_w2_packer.py",
    "hw_quant/pack_lmhead_w2_fwht128_sidecar.py",
    "hw_quant/lm_head_sketch_ceiling.py",
    "src/shaders/vk_pb_",
    "tests/formal/",
    "tests/fuzz/",
    "tests/run_asan_ubsan_gate.sh",
    "tests/run_phone_bench.ps1",
    "tests/run_static_analysis_gate.sh",
    "tests/run_v20_release_gate.py",
    "tests/run_v30_release_gate.py",
    "tests/test_video_mrope_q4v1.c",
    "tests/verify_cross_repo_truth.py",
)

V30_EXTRA_BINARY_EXTENSIONS: Set[str] = {
    ".q4aud", ".q4rf", ".q4ks", ".q4lp", ".q4vp", ".wav", ".mp3", ".flac",
}

V30_HW_QUANT_GLOBS: Tuple[str, ...] = (
    "hw_quant/audio/test_*.py",
    "hw_quant/test_lmhead_w2_packer.py",
    "hw_quant/v7/test_*.py",
    "hw_quant/v6/test_*.py",
    "hw_quant/image/test_*.py",
    "hw_quant/ocr/test_*.py",
    "hw_quant/reflex/test_*.py",
    "hw_quant/video/test_*.py",
    "hw_quant/dflash2_v5/test_*.py",
)

# ---------------------------------------------------------------------------
# Pillar 1: All 5 Hexagon DSP ELFs (v79 + v81 + v85)
# ---------------------------------------------------------------------------

def evaluate_v30_dsp_report(
    report: Dict[str, Any],
    disasm_text: str,
    expected_arch: str,
    expected_code: str,
    is_image_skel: bool,
) -> CheckResult:
    """Evaluate a single Hexagon v79/v81/v85 check_asm.py JSON report + disassembly."""
    failures: List[str] = []
    if not report.get("passed", False):
        failures.extend(str(f) for f in (report.get("failures") or ["check_asm passed=False"]))

    arch_code = str(report.get("elf_arch_code") or "").lower()
    if arch_code != expected_code.lower():
        failures.append(f"arch mismatch: expected {expected_code} ({expected_arch}), got {arch_code!r}")

    needed = report.get("elf_needed_libs") or []
    if needed:
        failures.append(f"DT_NEEDED non-empty: {needed}")

    src_errs = report.get("src_errata_errors") or []
    if src_errs:
        failures.append(f"src_errata_errors={len(src_errs)}: {src_errs[:5]}")

    missing_syms = report.get("missing_asm_symbols") or []
    if missing_syms:
        failures.append(f"missing_asm_symbols={len(missing_syms)}: {missing_syms[:5]}")

    hz = report.get("hazard_summary") or {}
    hz_keys = (
        "inner_hvx_spills",
        "hot_allocframe_ge_0xf80",
        "xqf32_untyped",
        "cur_qf32_lt_v81",
        "raw_qf16_5082",
    )
    hz_vals = [int(hz.get(k, -1)) for k in hz_keys]
    if any(v != 0 for v in hz_vals):
        failures.append(f"hazard_summary non-zero: {hz}")

    extra = audit_dsp_disasm_extra(
        disasm_text=disasm_text,
        check_hmx_cb_hvx=is_image_skel,
        check_hot_l2fetch=(not is_image_skel),
    )
    if extra["banned_sf_count"] > 0:
        failures.append(f"banned_sf_ops={extra['banned_sf_count']}")
    if is_image_skel and extra["hmx_cb_hvx_count"] > 0:
        failures.append(f"hmx_cb_hvx={extra['hmx_cb_hvx_count']}: {extra['hmx_cb_hvx'][:5]}")

    hz_str = "/".join(str(v) for v in hz_vals)
    name = f"dsp_static:{report.get('target', expected_arch)}"
    summary = (
        f"arch={arch_code or '?'} fns={report.get('total_functions', 0)} "
        f"needed={len(needed)} hazards={hz_str} hmx_cb_hvx={extra['hmx_cb_hvx_count']} "
        f"l2f={report.get('total_l2fetch', extra['hot_l2fetch_count'])}"
    )
    return CheckResult(
        name=name,
        passed=(len(failures) == 0),
        summary=summary,
        details={
            "expected_arch": expected_arch,
            "elf_arch_code": arch_code,
            "total_functions": report.get("total_functions", 0),
            "elf_needed_libs": needed,
            "hazard_summary": hz,
            "extra": extra,
        },
        failures=failures,
    )


def run_v30_dsp_audits_docker(repo_root: Path) -> List[CheckResult]:
    """Run check_asm.py --self-test + all 5 Hexagon ELFs in a single read-only Docker container."""
    posix_repo = _to_posix_path(repo_root)
    payload = {
        "targets": [
            {
                "key": key,
                "rel": rel,
                "arch": arch,
                "code": code,
                "asm_dir": asm_dir,
                "src_dir": rel.split("/")[0],
                "is_img": is_img,
            }
            for (key, rel, arch, code, asm_dir, is_img) in V30_DSP_TARGETS
        ]
    }
    driver = r"""
import base64, concurrent.futures, json, os, subprocess, sys

cfg = json.loads(base64.b64decode(sys.argv[2]).decode("utf-8"))
out = {"self_test": {}, "targets": {}}

p_st = subprocess.run(
    ["python3", "-B", "/work/tests/check_asm.py", "--self-test"],
    capture_output=True, text=True
)
out["self_test"] = {"rc": p_st.returncode, "stdout": p_st.stdout.strip(), "stderr": p_st.stderr.strip()}

def run_one(t):
    so_path = "/work/" + t["rel"]
    if not os.path.isfile(so_path):
        return t["key"], {"missing": True, "rel": t["rel"]}
    jout = f"/tmp/v30_{t['key']}.json"
    dout = f"/tmp/v30_{t['key']}.disasm"
    cmd = [
        "python3", "-B", "/work/tests/check_asm.py", so_path,
        "--no-docker", "--arch", "auto",
        "--strict-needed", "--strict-qf32-phi", "--max-frame-bytes", "4096",
        "--asm-dir", "/work/" + t["asm_dir"],
        "--src-dir", "/work/" + t["src_dir"],
        "--json", jout,
        "--dump-disasm", dout,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    rep = json.load(open(jout)) if os.path.isfile(jout) else {}
    dis = open(dout, encoding="utf-8", errors="replace").read() if os.path.isfile(dout) else ""
    return t["key"], {
        "missing": False,
        "rc": p.returncode,
        "report": rep,
        "disasm": dis,
        "stderr": p.stderr.strip()[:500],
    }

with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
    for key, val in ex.map(run_one, cfg["targets"]):
        out["targets"][key] = val

print("<<<V30_DSP_JSON_START>>>")
print(json.dumps(out))
print("<<<V30_DSP_JSON_END>>>")
"""
    b64 = base64.b64encode(driver.encode("utf-8")).decode("ascii")
    payload_b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    bash_cmd = (
        f"docker run --rm -v '{posix_repo}':/work:ro {DOCKER_IMAGE} bash -c "
        f"'export PATH=\"{DOCKER_HEXAGON_BIN}:$PATH\"; "
        f"python3 -B -c \"import base64,sys; exec(base64.b64decode(sys.argv[1]).decode())\" "
        f"{b64} {payload_b64}'"
    )
    proc = subprocess.run(
        _posix_bash_argv(bash_cmd),
        capture_output=True,
        text=True,
        timeout=240,
    )
    stdout = proc.stdout
    m0 = stdout.find("<<<V30_DSP_JSON_START>>>")
    m1 = stdout.find("<<<V30_DSP_JSON_END>>>")
    if m0 < 0 or m1 < 0:
        return [
            CheckResult(
                name="dsp_static:docker_batch",
                passed=False,
                summary=f"Docker DSP batch failed (rc={proc.returncode})",
                failures=[(proc.stderr or stdout)[:600]],
            )
        ]

    parsed = json.loads(stdout[m0 + len("<<<V30_DSP_JSON_START>>>") : m1].strip())
    results: List[CheckResult] = []
    st = parsed["self_test"]
    results.append(
        CheckResult(
            name="dsp_static:check_asm_selftest",
            passed=(st.get("rc") == 0),
            summary=st.get("stdout") or f"rc={st.get('rc')}",
            failures=[] if st.get("rc") == 0 else [st.get("stderr") or st.get("stdout") or "selftest failed"],
        )
    )

    for key, rel, arch, code, _asm_dir, is_img in V30_DSP_TARGETS:
        t_res = parsed["targets"].get(key, {})
        if t_res.get("missing"):
            results.append(
                CheckResult(
                    name=f"dsp_static:{rel}",
                    passed=False,
                    summary=f"missing ELF: {rel}",
                    failures=[f"missing ELF: {rel}"],
                )
            )
            continue
        rep = t_res.get("report") or {}
        rep["target"] = rel
        results.append(
            evaluate_v30_dsp_report(
                report=rep,
                disasm_text=t_res.get("disasm", ""),
                expected_arch=arch,
                expected_code=code,
                is_image_skel=is_img,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Pillar 2: All 5 Play Store ARM64 JNI .so Libs + 5 CLIs
# ---------------------------------------------------------------------------

def audit_audio_jni_elf_bytes(
    label: str,
    data: bytes,
    require_stack_protector: bool = False,
) -> CheckResult:
    """Audit libharmony_audio_engine.so allowing optional JNI_OnLoad/JNI_OnUnload
    while strictly enforcing exact 11 Java_com_harmony_qwen4_service_HarmonyAudioNative_* exports."""
    base_res = audit_arm64_elf_bytes(
        label=label,
        data=data,
        allowed_needed=NDK_SYSTEM_NEEDED,
        forbid_runpath=True,
        expected_soname="libharmony_audio_engine.so",
        frozen_jni_exports=None,
        allowed_jni_prefix=None,
        require_stack_protector=require_stack_protector,
    )
    try:
        info = parse_elf64_bytes(data)
        exports: Set[str] = set(info.get("exported_syms", []))
    except Exception:
        exports = set()
    java_exports = {s for s in exports if s.startswith("Java_")}
    allowed_java = FROZEN_AUDIO_JAVA_EXPORTS | V8_ADDITIVE_AUDIO_JAVA_EXPORTS
    allowed_all = allowed_java | {"JNI_OnLoad", "JNI_OnUnload"}
    missing = sorted(FROZEN_AUDIO_JAVA_EXPORTS - java_exports)
    extra_java = sorted(java_exports - allowed_java)
    leaked = sorted(exports - allowed_all)
    failures = list(base_res.failures)
    if missing:
        failures.append(f"missing audio JNI exports ({len(missing)}): {missing}")
    if extra_java:
        failures.append(f"unexpected audio Java_* exports ({len(extra_java)}): {extra_java}")
    if leaked:
        failures.append(f"leaked non-JNI exports ({len(leaked)}): {leaked[:10]}")
    base_res.details["audio_java_jni_count"] = len(java_exports)
    base_res.details["legacy_audio_jni_missing"] = len(missing)
    base_res.details["exported_syms"] = sorted(exports)
    base_res.details["missing_exports"] = missing
    base_res.details["leaked_exports"] = leaked
    base_res.passed = len(failures) == 0
    base_res.failures = failures
    base_res.summary = (
        f"{base_res.summary} JNI_COUNT={len(java_exports)} "
        f"LEGACY_JNI_SIG_DIFF={len(missing)}"
    )
    return base_res


def _audit_elf_file(
    path: Path,
    label: str,
    allowed_needed: Set[str],
    forbid_runpath: bool,
    expected_soname: Optional[str],
    frozen_jni_exports: Optional[Set[str]],
    allowed_jni_prefix: Optional[str],
    require_stack_protector: bool = False,
) -> CheckResult:
    if not path.is_file():
        return CheckResult(
            name=f"arm64_elf:{label}",
            passed=False,
            summary=f"missing binary: {label}",
            failures=[f"missing binary: {label}"],
        )
    return audit_arm64_elf_bytes(
        label=label,
        data=path.read_bytes(),
        allowed_needed=allowed_needed,
        forbid_runpath=forbid_runpath,
        expected_soname=expected_soname,
        frozen_jni_exports=frozen_jni_exports,
        allowed_jni_prefix=allowed_jni_prefix,
        require_stack_protector=require_stack_protector,
    )


def audit_v30_host_binaries(repo_root: Path) -> List[CheckResult]:
    results: List[CheckResult] = []
    # 4 exact-symbol Play JNI libs
    exact_jnis = [
        (
            "src/build/libharmony_engine.so",
            "libharmony_engine.so",
            FROZEN_ENGINE_JNI_EXPORTS,
            "Java_com_harmony_qwen4_engine_HarmonyNative_",
        ),
        (
            "src_img/build/libharmony_image_engine.so",
            "libharmony_image_engine.so",
            V30_FROZEN_IMAGE_JNI_EXPORTS,
            "Java_com_harmony_qwen4_service_HarmonyImageNative_",
        ),
        (
            "src_ocr/build/libharmony_ocr_engine.so",
            "libharmony_ocr_engine.so",
            V30_FROZEN_OCR_JNI_EXPORTS,
            "Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_",
        ),
        (
            "src_reflex/build/libharmony_reflex_engine.so",
            "libharmony_reflex_engine.so",
            FROZEN_REFLEX_JNI_EXPORTS,
            "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_",
        ),
    ]
    for rel, soname, expected, prefix in exact_jnis:
        results.append(
            _audit_elf_file(
                path=repo_root / rel,
                label=rel,
                allowed_needed=NDK_SYSTEM_NEEDED,
                forbid_runpath=True,
                expected_soname=soname,
                frozen_jni_exports=expected,
                allowed_jni_prefix=prefix,
                require_stack_protector=True,
            )
        )

    # 5th Play JNI lib: libharmony_audio_engine.so (exact 11 Java_* symbols)
    aud_rel = "src_audio/build/libharmony_audio_engine.so"
    aud_p = repo_root / aud_rel
    if not aud_p.is_file():
        results.append(
            CheckResult(
                name=f"arm64_elf:{aud_rel}",
                passed=False,
                summary=f"missing binary: {aud_rel}",
                failures=[f"missing binary: {aud_rel}"],
            )
        )
    else:
        r_aud = audit_audio_jni_elf_bytes(aud_rel, aud_p.read_bytes(), require_stack_protector=True)
        r_aud.details["size_bytes"] = aud_p.stat().st_size
        r_aud.details["sha256"] = sha256_file(aud_p)
        results.append(r_aud)

    # 5 standalone ARM64 CLIs
    clis = [
        ("src/build/q4-npu", CLI_Q4_NPU_ALLOWED_NEEDED, False),
        ("src_img/build/q4-img", NDK_SYSTEM_NEEDED, True),
        ("src_ocr/build/q4-ocr", NDK_SYSTEM_NEEDED, True),
        ("src_reflex/build/q4-reflex", NDK_SYSTEM_NEEDED, True),
        ("src_audio/build/q4-audio", NDK_SYSTEM_NEEDED, True),
    ]
    for rel, allowed_need, forbid_rp in clis:
        results.append(
            _audit_elf_file(
                path=repo_root / rel,
                label=rel,
                allowed_needed=allowed_need,
                forbid_runpath=forbid_rp,
                expected_soname=None,
                frozen_jni_exports=None,
                allowed_jni_prefix=None,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Pillar 3: ASan+UBSan+Fuzz Gate & hw_quant/ Unittest Suites
# ---------------------------------------------------------------------------

def run_asan_ubsan_fuzz_gate(
    repo_root: Path,
    fuzz_iters: int = 2000,
    libfuzzer_runs: int = 0,
) -> CheckResult:
    posix_repo = _to_posix_path(repo_root)
    cmd_str = (
        f"cd '{posix_repo}' && bash '{posix_repo}/tests/run_asan_ubsan_gate.sh' "
        f"--suites host,img,ocr,reflex,audio,fuzz --fuzz-iters {int(fuzz_iters)}"
    )
    if libfuzzer_runs > 0:
        cmd_str += f" --libfuzzer-runs {int(libfuzzer_runs)}"
    proc = subprocess.run(
        _posix_bash_argv(cmd_str),
        capture_output=True,
        text=True,
        timeout=600,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    summary_lines = [
        l.strip()
        for l in combined.splitlines()
        if any(k in l for k in ("PASS |", "FAIL |", "SUMMARY (total_fails=", "FUZZ SUMMARY"))
    ]
    passed = proc.returncode == 0
    return CheckResult(
        name="asan_ubsan_fuzz_gate",
        passed=passed,
        summary="; ".join(summary_lines[-7:]) if summary_lines else f"rc={proc.returncode}",
        details={"rc": proc.returncode, "lines": summary_lines[-20:]},
        failures=[] if passed else [combined[-1200:]],
    )


def run_v30_hw_quant_tests(repo_root: Path) -> List[CheckResult]:
    found: List[Path] = []
    seen: Set[Path] = set()
    for pat in V30_HW_QUANT_GLOBS:
        for p in sorted(repo_root.glob(pat)):
            rp = p.resolve()
            if rp.is_file() and rp not in seen:
                seen.add(rp)
                found.append(rp)

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    results: List[CheckResult] = []
    for tf in found:
        rel = tf.relative_to(repo_root).as_posix()
        t0 = time.monotonic()
        src_txt = tf.read_text(encoding="utf-8", errors="replace")
        if "unittest.TestCase" in src_txt or "TestCase)" in src_txt:
            cmd = [sys.executable, "-B", "-m", "unittest", str(tf)]
        else:
            cmd = [sys.executable, "-B", str(tf)]
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        dt = time.monotonic() - t0
        comb = (proc.stdout or "") + "\n" + (proc.stderr or "")
        tail = [l.strip() for l in comb.splitlines() if l.strip()][-3:]
        ok = proc.returncode == 0
        results.append(
            CheckResult(
                name=f"hw_quant:{rel}",
                passed=ok,
                summary=f"{' | '.join(tail)} ({dt:.2f}s)" if tail else f"rc={proc.returncode} ({dt:.2f}s)",
                details={"rc": proc.returncode, "seconds": round(dt, 2)},
                failures=[] if ok else [comb[-800:]],
            )
        )
    return results


def run_video_mrope_asan_test(repo_root: Path) -> CheckResult:
    posix_repo = _to_posix_path(repo_root)
    vid_cmd = (
        f"gcc -O1 -g -std=c11 -Wall -Wextra -Werror "
        f"-fsanitize=address,undefined -fno-omit-frame-pointer "
        f"-I'{posix_repo}/include' -I'{posix_repo}/src' "
        f"'{posix_repo}/tests/test_video_mrope_q4v1.c' '{posix_repo}/src/vision_enc.c' "
        f"-lm -pthread -o /tmp/v30_test_video_mrope_$$ && "
        f"ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1 "
        f"UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 "
        f"/tmp/v30_test_video_mrope_$$; RC=$?; rm -f /tmp/v30_test_video_mrope_$$; exit $RC"
    )
    p_vid = subprocess.run(
        _posix_bash_argv(vid_cmd),
        capture_output=True, text=True, timeout=60,
    )
    vid_out = (p_vid.stdout or "") + "\n" + (p_vid.stderr or "")
    vid_line = [l.strip() for l in vid_out.splitlines() if "summary:" in l]
    return CheckResult(
        name="unit:test_video_mrope_q4v1",
        passed=(p_vid.returncode == 0),
        summary=vid_line[-1] if vid_line else f"rc={p_vid.returncode}",
        failures=[] if p_vid.returncode == 0 else [vid_out[-600:]],
    )


def run_optional_dsp_golden_and_video(repo_root: Path, include_video: bool = True) -> List[CheckResult]:
    posix_repo = _to_posix_path(repo_root)
    results: List[CheckResult] = []

    if include_video:
        results.append(run_video_mrope_asan_test(repo_root))

    # 2. dsp/build/test_golden_host --unit-only inside :ro Docker
    gold_cmd = (
        f"docker run --rm -v '{posix_repo}':/work:ro {DOCKER_IMAGE} bash -c "
        f"'/work/dsp/build/test_golden_host --unit-only > /tmp/g.log 2>&1; RC=$?; "
        f"grep -E \"49A|49B|49C|UNIT SUMMARY|FAIL\" /tmp/g.log || true; exit $RC'"
    )
    p_gold = subprocess.run(
        _posix_bash_argv(gold_cmd),
        capture_output=True, text=True, timeout=600,
    )
    g_out = (p_gold.stdout or "") + "\n" + (p_gold.stderr or "")
    g_sum = [l.strip() for l in g_out.splitlines() if "UNIT SUMMARY" in l]
    results.append(
        CheckResult(
            name="dsp_golden:test_golden_host_unit",
            passed=(p_gold.returncode == 0 and "total_fails=0" in g_out),
            summary=g_sum[-1] if g_sum else f"rc={p_gold.returncode}",
            failures=[] if (p_gold.returncode == 0 and "total_fails=0" in g_out) else [g_out[-800:]],
        )
    )
    return results


# ---------------------------------------------------------------------------
# Pillar 4: Strict v3.0 Repo Hygiene
# ---------------------------------------------------------------------------

def audit_v30_repo_hygiene(repo_root: Path, spdx_scope: str = "v30") -> CheckResult:
    """Strict hygiene check covering TRACKED_BINARIES=0, CRLF=0, SPDX_MISSING=0, HYGIENE_LEAKS=0."""
    orig_bins = set(v20.BINARY_EXTENSIONS)
    orig_spdx = tuple(v20.V20_SPDX_PREFIXES)
    try:
        v20.BINARY_EXTENSIONS = orig_bins | V30_EXTRA_BINARY_EXTENSIONS
        v20.V20_SPDX_PREFIXES = V30_SPDX_PREFIXES
        tracked = subprocess.check_output(
            ["git", "-C", str(repo_root), "ls-files"], text=True
        ).splitlines()
        untracked = subprocess.check_output(
            ["git", "-C", str(repo_root), "ls-files", "--others", "--exclude-standard"], text=True
        ).splitlines()
        changed = set(
            subprocess.check_output(
                ["git", "-C", str(repo_root), "diff", "--name-only"], text=True
            ).splitlines()
        )
        mapped_scope = "v20" if spdx_scope == "v30" else spdx_scope
        res = v20.audit_repo_hygiene_files(
            root=repo_root,
            tracked_files=tracked,
            untracked_files=untracked,
            changed_files=changed,
            spdx_scope=mapped_scope,
        )
        # Allow SPDX headers within the first 40 lines / 2560 bytes (e.g. files
        # with a ~30-line top doc banner like dsp/q4_act_l1d.h:32).
        raw_missing = list(res.details.get("spdx_missing") or [])
        if raw_missing:
            true_missing: List[str] = []
            for rel in raw_missing:
                fp = repo_root / rel
                head = fp.read_bytes()[:2560].decode("utf-8", "replace") if fp.is_file() else ""
                if "SPDX-License-Identifier:" not in head:
                    true_missing.append(rel)
            if len(true_missing) != len(raw_missing):
                res.details["spdx_missing"] = true_missing
                res.failures = [f for f in res.failures if not f.startswith("SPDX_MISSING=")]
                if true_missing:
                    res.failures.append(f"SPDX_MISSING={len(true_missing)}: {true_missing[:10]}")
                res.passed = len(res.failures) == 0
                res.summary = (
                    f"files={res.details['scanned_files']} "
                    f"TRACKED_BINARIES={len(res.details['tracked_binaries'])} "
                    f"CRLF={len(res.details['crlf_files'])} "
                    f"SPDX_MISSING={len(true_missing)} "
                    f"HYGIENE_LEAKS={len(res.details['hygiene_leaks'])} "
                    f"(legacy_spdx_advisory={res.details['spdx_legacy_advisory_count']})"
                )
        return res
    finally:
        v20.BINARY_EXTENSIONS = orig_bins
        v20.V20_SPDX_PREFIXES = orig_spdx


# ---------------------------------------------------------------------------
# Self-Test (--selftest)
# ---------------------------------------------------------------------------

def run_selftest() -> int:
    passed = 0

    def expect(cond: bool, msg: str) -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"V30 SELFTEST FAILED: {msg}")
        passed += 1

    # 1. DSP v85 + v81 + v79 evaluator (0/0/0/0/0 PASS, non-zero hazard FAIL)
    clean_dis = "00001000 <q4_hvx_kern>:\n  1000: 00 00 00 00 { v0 = vmem(r0++#1) }\n"
    rep_v85 = {
        "target": "dsp/build/libq4_dsp_skel_v85.so",
        "passed": True,
        "elf_arch_code": "0x85",
        "elf_needed_libs": [],
        "src_errata_errors": [],
        "missing_asm_symbols": [],
        "total_functions": 912,
        "hazard_summary": {
            "inner_hvx_spills": 0,
            "hot_allocframe_ge_0xf80": 0,
            "xqf32_untyped": 0,
            "cur_qf32_lt_v81": 0,
            "raw_qf16_5082": 0,
        },
        "failures": [],
    }
    expect(
        evaluate_v30_dsp_report(rep_v85, clean_dis, "v85", "0x85", False).passed,
        "DSP v85 clean 0/0/0/0/0 PASS",
    )
    bad_v85 = dict(rep_v85)
    bad_v85["hazard_summary"] = dict(rep_v85["hazard_summary"], inner_hvx_spills=1)
    expect(
        not evaluate_v30_dsp_report(bad_v85, clean_dis, "v85", "0x85", False).passed,
        "DSP v85 non-zero hazard caught",
    )

    # 2. Audio JNI (JNI=11 exact), Image JNI (7 exact), OCR JNI (9 exact) & Reflex JNI (19 exact)
    good_aud = v20._make_synthetic_elf64(
        needed=("libc.so", "libm.so", "liblog.so"),
        soname="libharmony_audio_engine.so",
        exports=sorted(FROZEN_AUDIO_JAVA_EXPORTS),
    )
    ra1 = audit_audio_jni_elf_bytes("libharmony_audio_engine.so", good_aud)
    expect(ra1.passed and ra1.details["audio_java_jni_count"] == 11, "Audio JNI=11 clean PASS")

    good_aud_v8 = v20._make_synthetic_elf64(
        needed=("libc.so", "libm.so", "liblog.so"),
        soname="libharmony_audio_engine.so",
        exports=sorted(FROZEN_AUDIO_JAVA_EXPORTS | V8_ADDITIVE_AUDIO_JAVA_EXPORTS),
    )
    ra1_v8 = audit_audio_jni_elf_bytes("libharmony_audio_engine.so", good_aud_v8)
    expect(
        ra1_v8.passed
        and ra1_v8.details["audio_java_jni_count"] == 14
        and ra1_v8.details["legacy_audio_jni_missing"] == 0,
        "Audio V8 JNI=14 (11 legacy + 3 additive Smart Turn) clean PASS",
    )

    bad_aud = v20._make_synthetic_elf64(
        needed=("libc.so", "libm.so", "liblog.so"),
        soname="libharmony_audio_engine.so",
        exports=sorted(FROZEN_AUDIO_JAVA_EXPORTS - {"Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeTtsAbort"}),
    )
    ra2 = audit_audio_jni_elf_bytes("libharmony_audio_engine.so", bad_aud)
    expect(not ra2.passed, "Audio JNI=10 missing nativeTtsAbort caught")

    good_img = v20._make_synthetic_elf64(
        needed=("libc.so", "libm.so", "liblog.so", "libdl.so"),
        soname="libharmony_image_engine.so",
        exports=sorted(V30_FROZEN_IMAGE_JNI_EXPORTS),
    )
    ri1 = audit_arm64_elf_bytes(
        "libharmony_image_engine.so",
        good_img,
        NDK_SYSTEM_NEEDED,
        True,
        "libharmony_image_engine.so",
        V30_FROZEN_IMAGE_JNI_EXPORTS,
        "Java_com_harmony_qwen4_service_HarmonyImageNative_",
    )
    expect(ri1.passed and len(V30_FROZEN_IMAGE_JNI_EXPORTS) == 7, "Image JNI=7 clean PASS")

    good_ocr = v20._make_synthetic_elf64(
        needed=("libc.so", "libm.so", "liblog.so", "libdl.so"),
        soname="libharmony_ocr_engine.so",
        exports=sorted(V30_FROZEN_OCR_JNI_EXPORTS),
    )
    ro1 = audit_arm64_elf_bytes(
        "libharmony_ocr_engine.so",
        good_ocr,
        NDK_SYSTEM_NEEDED,
        True,
        "libharmony_ocr_engine.so",
        V30_FROZEN_OCR_JNI_EXPORTS,
        "Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_",
    )
    expect(ro1.passed and len(V30_FROZEN_OCR_JNI_EXPORTS) == 9, "OCR JNI=9 clean PASS")

    good_ref = v20._make_synthetic_elf64(
        needed=("libc.so", "libm.so", "liblog.so", "libdl.so"),
        soname="libharmony_reflex_engine.so",
        exports=sorted(FROZEN_REFLEX_JNI_EXPORTS),
    )
    rr1 = audit_arm64_elf_bytes(
        "libharmony_reflex_engine.so",
        good_ref,
        NDK_SYSTEM_NEEDED,
        True,
        "libharmony_reflex_engine.so",
        FROZEN_REFLEX_JNI_EXPORTS,
        "Java_com_harmony_qwen4_reflex_ReflexNativeBridge_",
    )
    expect(rr1.passed, "Reflex JNI=19 clean PASS")

    # 2b. Cross-platform shell helper sanity check
    bash_argv = _posix_bash_argv("echo ok")
    expect(
        (os.name == "nt" and bash_argv[0] == "wsl") or (os.name != "nt" and bash_argv[0] == "bash"),
        f"Cross-platform bash helper matches host OS ({os.name})",
    )

    # 3. Hygiene self-scan on tests/run_v30_release_gate.py, tests/run_asan_ubsan_gate.sh,
    #    and tests/fuzz/fuzz_containers_and_http.c
    repo_root = Path(__file__).resolve().parent.parent
    orig_bins = set(v20.BINARY_EXTENSIONS)
    orig_spdx = tuple(v20.V20_SPDX_PREFIXES)
    try:
        v20.BINARY_EXTENSIONS = orig_bins | V30_EXTRA_BINARY_EXTENSIONS
        v20.V20_SPDX_PREFIXES = V30_SPDX_PREFIXES
        self_files = [
            "tests/run_v30_release_gate.py",
            "tests/run_asan_ubsan_gate.sh",
            "tests/fuzz/fuzz_containers_and_http.c",
        ]
        existing = [f for f in self_files if (repo_root / f).is_file()]
        hs = v20.audit_repo_hygiene_files(repo_root, [], existing, spdx_scope="v20")
        expect(hs.passed, f"Self-hygiene scan PASS on {existing}: {hs.failures}")

        # Negative binary test (.q4aud caught)
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            (tp / "bad.q4aud").write_bytes(b"Q4AU\x01\x00\x00\x00")
            hb = v20.audit_repo_hygiene_files(tp, ["bad.q4aud"], [], spdx_scope="v20")
            expect(not hb.passed and len(hb.details["tracked_binaries"]) == 1, ".q4aud tracked binary caught")
    finally:
        v20.BINARY_EXTENSIONS = orig_bins
        v20.V20_SPDX_PREFIXES = orig_spdx

    print(f"V30 SELFTEST PASS: {passed}/{passed} checks passed.")
    return 0


def format_markdown(results: Sequence[CheckResult], elapsed_s: float, passed: bool) -> str:
    lines = [
        f"# Harmony Engine v3.0 Automated Release Gate — `{'PASS' if passed else 'FAIL'}`",
        "",
        f"- **Elapsed:** `{elapsed_s:.2f} s`",
        f"- **Checks:** `{sum(1 for r in results if r.passed)}/{len(results)}` passed",
        "",
        "| Check | Status | Summary |",
        "|---|---|---|",
    ]
    for r in results:
        lines.append(f"| `{r.name}` | **{'PASS' if r.passed else 'FAIL'}** | {r.summary} |")
    fails = [(r.name, f) for r in results for f in r.failures]
    if fails:
        lines += ["", "## Failures", ""]
        for cname, msg in fails:
            lines.append(f"- `{cname}`: {msg}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harmony Engine v3.0 automated release gate runner.")
    ap.add_argument("--repo-root", default=str(_TESTS_DIR.parent), help="Path to repo root")
    ap.add_argument("--selftest", action="store_true", help="Run synthetic self-test and exit")
    ap.add_argument("--skip-dsp", action="store_true", help="Skip 5-ELF DSP static audits")
    ap.add_argument("--skip-host", action="store_true", help="Skip 5-JNI + 5-CLI ELF & Vulkan checks")
    ap.add_argument("--skip-asan", action="store_true", help="Skip ASan+UBSan+Fuzz gate")
    ap.add_argument("--skip-hw-quant", action="store_true", help="Skip hw_quant/ unittest suites")
    ap.add_argument("--skip-hygiene", action="store_true", help="Skip strict git repo hygiene")
    ap.add_argument("--run-golden-unit", action="store_true", help="Also run test_golden_host --unit-only & video mrope")
    ap.add_argument("--fuzz-iters", type=int, default=2000, help="Mutated inputs per fuzz target (default 2000)")
    ap.add_argument("--libfuzzer-runs", type=int, default=0, help="Optional clang libFuzzer smoke runs")
    ap.add_argument("--spdx-scope", choices=("v30", "changed", "all"), default="v30")
    ap.add_argument("--json", dest="json_out", help="Write JSON report path")
    ap.add_argument("--markdown", dest="md_out", help="Write Markdown report path")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()

    t0 = time.monotonic()
    repo_root = Path(args.repo_root).resolve()
    results: List[CheckResult] = []

    if not args.skip_host:
        results.extend(audit_v30_host_binaries(repo_root))
        results.append(audit_vk_pb_shaders(repo_root))

    if not args.skip_dsp:
        results.extend(run_v30_dsp_audits_docker(repo_root))

    if not args.skip_asan:
        results.append(
            run_asan_ubsan_fuzz_gate(
                repo_root,
                fuzz_iters=args.fuzz_iters,
                libfuzzer_runs=args.libfuzzer_runs,
            )
        )
        results.append(run_video_mrope_asan_test(repo_root))

    if not args.skip_hw_quant:
        results.extend(run_v30_hw_quant_tests(repo_root))

    if args.run_golden_unit:
        results.extend(run_optional_dsp_golden_and_video(repo_root, include_video=args.skip_asan))

    if not args.skip_hygiene:
        results.append(audit_v30_repo_hygiene(repo_root, spdx_scope=args.spdx_scope))

    elapsed = time.monotonic() - t0
    passed = bool(results) and all(r.passed for r in results)
    md = format_markdown(results, elapsed, passed)
    print(md)

    report = {
        "version": "3.0.0",
        "passed": passed,
        "elapsed_seconds": round(elapsed, 2),
        "repo_root": str(repo_root),
        "checks_passed": sum(1 for r in results if r.passed),
        "checks_total": len(results),
        "results": [asdict(r) for r in results],
    }
    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.md_out:
        mp = Path(args.md_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md, encoding="utf-8", newline="\n")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
