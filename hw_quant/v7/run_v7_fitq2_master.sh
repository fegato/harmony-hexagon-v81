#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
#
# hw_quant/v7/run_v7_fitq2_master.sh
# ==================================
# Crash-proof, `.ok`-resumable GPU master orchestrator for Harmony V7 x FITQ 2.0.0 (`v2.0.0`)
# matching `HARMONY_V7_BUILD_RECIPE.md` (`Qwen/Qwen4-35B-A3B` primary trunk, optional
# `--base-model inclusionAI/Agent-Venus-35BA3B` Phase A gating, hard <= 12,168,454,144 B cap).
#
# Stages (all idempotent via `.ok` SHA-256 markers; run any stage with `--only <id>`):
#   0 : Preflight (`fitq probe`, GPU/RAM/disk/`ninja`/`/dev/shm`), pin `Morrowmake/fitq`
#       at `v2.0.0`, run `check_spec_20.py` + `--plant-fault` RED control, download base model,
#       build Arabic/CUA/agentic calibration supplement (`build_v7_calib.py`), verify 0-overlap
#       vs Phase E held-out agentic probes, and run Phase A gate checks if `--base-model` is
#       `inclusionAI/Agent-Venus-35BA3B`.
#   1 : `fitq plan --size <BUDGET> --vision omit --table int8` +
#       `fitq convert --size <BUDGET> --max-expert-codes 3 --heal --eval -y` +
#       `fitq verify` (sharded `safetensors` + canonical `fitq_manifest.json`).
#   2 : `fitq drafter` (`DFlash2`, generic `(model_type, config_sha256)` pairing) +
#       `fitq verify` on drafter checkpoint.
#   3 : `pack_v7_fitq2_q4rm.py` (`input_major` -> HVX `TILE32` `FTQ2` `.q4rm`, `--verify-bitexact`) ->
#       `cluster_v7_experts.py` (2 MiB SMMU/TLB 0-ULP expert clustering) ->
#       `pack_v7_fitq2_q4rm.py --verify-only` + hard `<= 12,168,454,144 B` cap check ->
#       `build_stratified_frspec_vocab.py` (64K `Q4VP` pinning 100% of 8,826 Arabic tokens) ->
#       `RELEASE_V7_FITQ2_SHA256SUMS.txt`.
#   4 : Phase E zero-VM held-out Agentic/CUA/Browser/MCP schema + safety + efficiency +
#       `<think>` repeat-ngram-loop & anti-leakage gate (`eval_v7_agentic_gate.py`).
#
# Usage:
#   bash run_v7_fitq2_master.sh                                        # all stages (auto-resumes)
#   bash run_v7_fitq2_master.sh --only 1                               # run one stage (0|1|2|3|4|all)
#   bash run_v7_fitq2_master.sh --force                                # ignore .ok markers
#   bash run_v7_fitq2_master.sh --dry-run                              # print resolved commands only
#   bash run_v7_fitq2_master.sh --base-model inclusionAI/Agent-Venus-35BA3B --dry-run
#   bash run_v7_fitq2_master.sh --primary-model inclusionAI/Agent-Venus-35BA3B \
#        --fallback-model Qwen/Qwen4-35B-A3B --auto-select-parent --dry-run
#
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
# Apache-2.0 / CC-BY-4.0.

set -euo pipefail

# ---------------------------------------------------------------------------
# Configurable Paths & Knobs (override via env or CLI; 0 hardcoded local paths)
# ---------------------------------------------------------------------------
PYTHON_BIN="${PYTHON_BIN:-python3}"
WORK_DIR="${WORK_DIR:-/content/v7_fitq2}"
HARMONY_REPO="${HARMONY_REPO:-/content/harmony-hexagon-v81}"
FITQ_REPO="${FITQ_REPO:-/content/fitq-v2}"
FITQ_URL="${FITQ_URL:-https://github.com/Morrowmake/fitq.git}"
FITQ_REF="${FITQ_REF:-v2.0.0}"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen4-35B-A3B}"
PRIMARY_MODEL="${PRIMARY_MODEL:-inclusionAI/Agent-Venus-35BA3B}"
FALLBACK_MODEL="${FALLBACK_MODEL:-Qwen/Qwen4-35B-A3B}"
AUTO_SELECT_PARENT="${AUTO_SELECT_PARENT:-0}"
PARENT_SHOOTOUT_METRICS_JSON="${PARENT_SHOOTOUT_METRICS_JSON:-}"
PARENT_SHOOTOUT_EFFORT="${PARENT_SHOOTOUT_EFFORT:-low}"
PARENT_MAX_GENERAL_DROP_PP="${PARENT_MAX_GENERAL_DROP_PP:-1.0}"
PARENT_MAX_BENIGN_DROP_PP="${PARENT_MAX_BENIGN_DROP_PP:-3.0}"
USE_BILINGUAL_CALIB="${USE_BILINGUAL_CALIB:-1}"
BILINGUAL_DOMAIN_WEIGHTS="${BILINGUAL_DOMAIN_WEIGHTS:-arabic=0.52,general=0.48}"
USE_ARABIC_PERSONALIZE="${USE_ARABIC_PERSONALIZE:-1}"
MODEL_DIR="${MODEL_DIR:-}"
PRIMARY_MODEL_DIR="${PRIMARY_MODEL_DIR:-/content/hf_cache/agent_venus_35ba3b}"
FALLBACK_MODEL_DIR="${FALLBACK_MODEL_DIR:-/content/hf_cache/qwen4_35b_a3b}"
DRAFTER_ID="${DRAFTER_ID:-OceanZ/Qwen4-35B-A3B-DFlash2}"
DRAFTER_SRC_DIR="${DRAFTER_SRC_DIR:-/content/hf_cache/dflash2}"
BASE_Q4RM="${BASE_Q4RM:-}"

# Hard 16 GB phone 100%-RAM trunk container ceiling & disk safety threshold
MAX_Q4RM_BYTES="${MAX_Q4RM_BYTES:-12168454144}"
MIN_FREE_DISK_GB="${MIN_FREE_DISK_GB:-80}"
FITQ_SIZE="${FITQ_SIZE:-11.3G}"
FITQ_VISION="${FITQ_VISION:-omit}"
FITQ_TABLE="${FITQ_TABLE:-int8}"
# Hexagon v81 HVX Cycle-Gate Barbell Lock: fq1p5 cold tail (68,859 pcyc) + fq3 hot/Arabic
# (83,079 pcyc) + fq4 dense trunk (reused t4 HVX), unconditionally banning HARD NO-GO fq2p5!
FITQ_ROLE_WIDTHS="${FITQ_ROLE_WIDTHS:-core=fq4,experts=fq1p5,fq3}"
BAN_EXPERT_CODES="${BAN_EXPERT_CODES:-fq2p5}"
MAX_EXPERT_CODES="${MAX_EXPERT_CODES:-3}"
FITQ_STARTS="${FITQ_STARTS:-1}"
FITQ_SHARD_GB="${FITQ_SHARD_GB:-auto}"
FITQ_GPUS="${FITQ_GPUS:-auto}"
# Single-SoC mobile serving (no multi-node TP): wide rot_in=512 permits whole-token A8 KL gate
SINGLE_NODE="${SINGLE_NODE:-1}"
COMPARE_WHOLE_A8="${COMPARE_WHOLE_A8:-1}"
FAST_CONVERSION="${FAST_CONVERSION:-0}"
LOW_DISK_NORESUME="${LOW_DISK_NORESUME:-0}"
DRAFTER_LINEAR="${DRAFTER_LINEAR:-plain8}"
RUN_DRAFTER="${RUN_DRAFTER:-1}"
ENGRAM_Q4E2="${ENGRAM_Q4E2:-}"
VISION_Q4V="${VISION_Q4V:-}"
OCR_Q4OCR="${OCR_Q4OCR:-}"
DRAFTER_Q4D="${DRAFTER_Q4D:-}"
TOKENIZER_Q4T="${TOKENIZER_Q4T:-}"
HF_RELEASE_REPO="${HF_RELEASE_REPO:-MidhatN/Qwen4-35B-A3B-HexagonV81}"
PIN_BUDGET_GIB="${PIN_BUDGET_GIB:-8.0}"
FRSPEC_V_EFF="${FRSPEC_V_EFF:-65536}"
FRSPEC_M_STATIC="${FRSPEC_M_STATIC:-60000}"
INSTALL_DEPS="${INSTALL_DEPS:-1}"
KEEP_INTERMEDIATES="${KEEP_INTERMEDIATES:-0}"
AGENTIC_CANDIDATE_JSONL="${AGENTIC_CANDIDATE_JSONL:-}"
AGENTIC_BASELINE_JSONL="${AGENTIC_BASELINE_JSONL:-}"
BILINGUAL_CALIB_JSONL="${BILINGUAL_CALIB_JSONL:-}"
ARABIC_EVAL_JSONL="${ARABIC_EVAL_JSONL:-}"
DOMAIN_WEIGHTS="${DOMAIN_WEIGHTS:-}"

# CLI flags
ONLY_STEP="all"
FORCE_RUN=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only)
      [[ $# -ge 2 ]] || { echo "ERROR: --only requires 0|1|2|3|4|all" >&2; exit 2; }
      ONLY_STEP="${2,,}"
      shift 2
      ;;
    --force)
      FORCE_RUN=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --base-model)
      [[ $# -ge 2 ]] || { echo "ERROR: --base-model requires a Hugging Face repo ID or local path" >&2; exit 2; }
      BASE_MODEL="$2"
      shift 2
      ;;
    --primary-model)
      [[ $# -ge 2 ]] || { echo "ERROR: --primary-model requires a Hugging Face repo ID or local path" >&2; exit 2; }
      PRIMARY_MODEL="$2"
      shift 2
      ;;
    --fallback-model)
      [[ $# -ge 2 ]] || { echo "ERROR: --fallback-model requires a Hugging Face repo ID or local path" >&2; exit 2; }
      FALLBACK_MODEL="$2"
      shift 2
      ;;
    --auto-select-parent)
      AUTO_SELECT_PARENT=1
      shift
      ;;
    --size)
      [[ $# -ge 2 ]] || { echo "ERROR: --size requires a byte budget (e.g. 11.3G)" >&2; exit 2; }
      FITQ_SIZE="$2"
      shift 2
      ;;
    --max-expert-codes)
      [[ $# -ge 2 ]] || { echo "ERROR: --max-expert-codes requires 0|1|2|3" >&2; exit 2; }
      MAX_EXPERT_CODES="$2"
      shift 2
      ;;
    --role-widths)
      [[ $# -ge 2 ]] || { echo "ERROR: --role-widths requires ROLE=W1,W2,... (or empty string to unlock)" >&2; exit 2; }
      FITQ_ROLE_WIDTHS="$2"
      shift 2
      ;;
    --ban-codes)
      [[ $# -ge 2 ]] || { echo "ERROR: --ban-codes requires comma-separated codes (e.g. fq2p5)" >&2; exit 2; }
      BAN_EXPERT_CODES="$2"
      shift 2
      ;;
    --single-node)
      SINGLE_NODE=1
      shift
      ;;
    --multi-node)
      SINGLE_NODE=0
      shift
      ;;
    --fast-conversion)
      FAST_CONVERSION=1
      shift
      ;;
    --bilingual-calib)
      [[ $# -ge 2 ]] || { echo "ERROR: --bilingual-calib requires a JSONL/JSONL.GZ path" >&2; exit 2; }
      BILINGUAL_CALIB_JSONL="$2"
      shift 2
      ;;
    --arabic-eval)
      [[ $# -ge 2 ]] || { echo "ERROR: --arabic-eval requires a held-out Arabic JSONL/JSONL.GZ path" >&2; exit 2; }
      ARABIC_EVAL_JSONL="$2"
      shift 2
      ;;
    --domain-weights)
      [[ $# -ge 2 ]] || { echo "ERROR: --domain-weights requires comma-separated weights (e.g. arabic=0.5,general=0.5)" >&2; exit 2; }
      DOMAIN_WEIGHTS="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '4,38p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "${ONLY_STEP}" in
  all|0|1|2|3|4) ;;
  *)
    echo "ERROR: Invalid --only value '${ONLY_STEP}' (expected 0|1|2|3|4|all)" >&2
    exit 2
    ;;
esac

case "${MAX_EXPERT_CODES}" in
  0|1|2|3) ;;
  *)
    echo "ERROR: Invalid --max-expert-codes '${MAX_EXPERT_CODES}' (expected 0|1|2|3)" >&2
    exit 2
    ;;
esac

# Detect optional Agent-Venus-35BA3B Phase A gating or automated Stage 0 parent shootout
IS_AGENT_VENUS=0
MODEL_SLUG="qwen4_35b_a3b"
USER_PROFILE_LABEL="${PROFILE_LABEL:-}"
PROFILE_LABEL="${USER_PROFILE_LABEL:-Q4-RM11-FITQ2-V7}"
if [[ "${AUTO_SELECT_PARENT}" -eq 1 ]]; then
  BASE_MODEL="${PRIMARY_MODEL}"
fi
if [[ "${BASE_MODEL}" == *"Agent-Venus-35BA3B"* ]]; then
  IS_AGENT_VENUS=1
  MODEL_SLUG="agent_venus_35ba3b"
  if [[ -z "${USER_PROFILE_LABEL}" ]]; then
    PROFILE_LABEL="Q4-RM11-FITQ2-V7-VENUS"
  fi
fi
if [[ -z "${MODEL_DIR}" ]]; then
  MODEL_DIR="/content/hf_cache/${MODEL_SLUG}"
fi

# ---------------------------------------------------------------------------
# Helpers, /dev/shm Cleanup Trap & Disk/RAM Safety Guards
# ---------------------------------------------------------------------------
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

log() {
  printf '[v7-fitq2-master %s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

die() {
  printf '[v7-fitq2-master ERROR] %s\n' "$*" >&2
  exit 1
}

reap_dev_shm() {
  if [[ "${DRY_RUN}" -eq 0 && -d /dev/shm ]]; then
    rm -f /dev/shm/fitq_* /dev/shm/psm_* 2>/dev/null || true
  fi
}

trap reap_dev_shm EXIT

check_disk_guard() {
  local label="$1"
  local min_gb="$2"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 0
  fi
  local avail_gb
  avail_gb="$(df -BG --output=avail "${WORK_DIR}" 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
  log "[Disk Guard: ${label}] free=${avail_gb} GiB (min=${min_gb} GiB)"
  if [[ -n "${avail_gb}" && "${avail_gb}" -gt 0 && "${avail_gb}" -lt "${min_gb}" ]]; then
    die "Insufficient free disk under ${WORK_DIR}: ${avail_gb} GiB < ${min_gb} GiB required for ${label}"
  fi
}

run_cmd() {
  log "EXEC: $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

should_run() {
  [[ "${ONLY_STEP}" == "all" || "${ONLY_STEP}" == "$1" ]]
}

mark_ok() {
  local marker="$1"
  local target="${2:-}"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    if [[ -n "${target}" && -f "${target}" ]]; then
      sha256sum "${target}" > "${marker}.tmp"
    else
      date -u +'%Y-%m-%dT%H:%M:%SZ OK' > "${marker}.tmp"
    fi
    mv -f "${marker}.tmp" "${marker}"
  fi
}

is_done() {
  local marker="$1"
  local target="${2:-}"
  [[ "${FORCE_RUN}" -eq 0 && -f "${marker}" ]] || return 1
  if [[ -n "${target}" ]]; then
    [[ -e "${target}" ]] || return 1
  fi
  return 0
}

# Derived Paths
CALIB_DIR="${WORK_DIR}/calib"
BILINGUAL_CALIB_DIR="${CALIB_DIR}/bilingual_v7"
BILINGUAL_AR_GZ="${BILINGUAL_CALIB_DIR}/v7_bilingual_calib_arabic.jsonl.gz"
BILINGUAL_GEN_GZ="${BILINGUAL_CALIB_DIR}/v7_bilingual_calib_general.jsonl.gz"
BILINGUAL_PERS_GZ="${BILINGUAL_CALIB_DIR}/v7_arabic_personalize.jsonl.gz"
BILINGUAL_AR_EVAL_GZ="${BILINGUAL_CALIB_DIR}/v7_arabic_heldout_eval.jsonl.gz"
V7_EXTRA_GZ="${CALIB_DIR}/v7_extra_64x4096.jsonl.gz"
V7_CALIB_GZ="${CALIB_DIR}/v7_calib_320x4096.jsonl.gz"
V7_EVAL_GZ="${CALIB_DIR}/v7_eval_40.jsonl.gz"
AGENTIC_SUITE_JSONL="${CALIB_DIR}/v7_phase_e_agentic_suite.jsonl"

PLAN_DIR="${WORK_DIR}/plan"
PROBE_JSON="${PLAN_DIR}/fitq_probe.json"
PLAN_TXT="${PLAN_DIR}/fitq_plan_${MODEL_SLUG}.txt"
VENUS_GATE_JSON="${PLAN_DIR}/phase_a_agent_venus_gate.json"
PARENT_SHOOTOUT_JSON="${PLAN_DIR}/stage0_parent_shootout.json"
SELECTED_PARENT_ENV="${PLAN_DIR}/selected_parent.env"

FITQ2_OUT_DIR="${WORK_DIR}/fitq2_${MODEL_SLUG}"
FITQ2_WORK_DIR="${WORK_DIR}/fitq2_${MODEL_SLUG}.work"
FITQ2_DRAFTER_DIR="${WORK_DIR}/fitq2_dflash2_${DRAFTER_LINEAR}"

EVAL_DIR="${WORK_DIR}/eval"
EVAL_V5_JSON="${EVAL_DIR}/eval_fitq2_v5_full.json"
EVAL_CUA_AR_JSON="${EVAL_DIR}/eval_fitq2_cua_ar.json"
EVAL_AGENTIC_JSON="${EVAL_DIR}/eval_phase_e_agentic_gate.json"

RELEASE_DIR="${WORK_DIR}/release_v7_fitq2"
RAW_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V7-FITQ2_raw.q4rm"
FINAL_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V7-FITQ2_pmi.q4rm"
PACK_REPORT_JSON="${RELEASE_DIR}/pack_v7_fitq2_report.json"
CORE_PACK_MANIFEST_JSON="${RELEASE_DIR}/harmony_v7_core_pack.json"
EXPERT_PERM_Q4EP="${RELEASE_DIR}/v7_fitq2_expert_perm.q4ep"
VOCAB_PERM_Q4VP="${RELEASE_DIR}/frspec_vocab_perm_${FRSPEC_V_EFF}.q4vp"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${CALIB_DIR}" "${PLAN_DIR}" "${EVAL_DIR}" "${RELEASE_DIR}"
fi

log "=== Harmony V7 x FITQ 2.0.0 (${FITQ_REF}) Master Pipeline ==="
log "  WORK_DIR         = ${WORK_DIR}"
log "  HARMONY_REPO     = ${HARMONY_REPO}"
log "  FITQ_REPO        = ${FITQ_REPO} (pinned ${FITQ_REF})"
log "  BASE_MODEL       = ${BASE_MODEL} (agent_venus_gate=${IS_AGENT_VENUS}, auto_select_parent=${AUTO_SELECT_PARENT})"
if [[ "${AUTO_SELECT_PARENT}" -eq 1 ]]; then
  log "  PARENT_SHOOTOUT  = primary=${PRIMARY_MODEL} vs fallback=${FALLBACK_MODEL}"
fi
log "  MODEL_DIR        = ${MODEL_DIR}"
log "  FITQ_SIZE        = ${FITQ_SIZE} | VISION=${FITQ_VISION} | TABLE=${FITQ_TABLE}"
log "  ROLE_WIDTHS      = ${FITQ_ROLE_WIDTHS:-<unconstrained>} | BAN_CODES=${BAN_EXPERT_CODES:-<none>}"
log "  MAX_EXPERT_CODES = ${MAX_EXPERT_CODES} | STARTS=${FITQ_STARTS} | SINGLE_NODE=${SINGLE_NODE} | COMPARE_WHOLE_A8=${COMPARE_WHOLE_A8}"
log "  MAX_Q4RM_BYTES   = ${MAX_Q4RM_BYTES} (hard 16 GB phone 100%-RAM cap)"
log "  ONLY_STEP        = ${ONLY_STEP} | FORCE=${FORCE_RUN} | DRY_RUN=${DRY_RUN}"

# ---------------------------------------------------------------------------
# STAGE 0: Pin FITQ 2.0.0, Conformance Check, Hardware Probe, Calib & Phase A
# ---------------------------------------------------------------------------
if should_run "0"; then
  if is_done "${WORK_DIR}/.stage0.ok" "${V7_EVAL_GZ}"; then
    log "[Stage 0] Already complete; skipping."
  else
    reap_dev_shm
    check_disk_guard "Stage 0" "${MIN_FREE_DISK_GB}"

    if [[ "${INSTALL_DEPS}" -eq 1 ]]; then
      if ! command -v ninja >/dev/null 2>&1; then
        log "[Stage 0] Installing ninja for FITQ 2.0 CUDA/HIP JIT kernels ..."
        run_cmd "${PYTHON_BIN}" -m pip install -q ninja
      fi
      run_cmd "${PYTHON_BIN}" -m pip install -q --upgrade pip datasets huggingface_hub safetensors transformers accelerate
    fi

    # Pin Morrowmake/fitq strictly at tag v2.0.0 (Apache-2.0 / CC BY 4.0)
    if [[ ! -d "${FITQ_REPO}/.git" ]]; then
      run_cmd git clone --depth 1 --branch "${FITQ_REF}" "${FITQ_URL}" "${FITQ_REPO}"
    else
      run_cmd git -C "${FITQ_REPO}" fetch --depth 1 origin "refs/tags/${FITQ_REF}:refs/tags/${FITQ_REF}"
      run_cmd git -C "${FITQ_REPO}" checkout --force "${FITQ_REF}"
    fi
    if [[ "${INSTALL_DEPS}" -eq 1 ]]; then
      run_cmd "${PYTHON_BIN}" -m pip install -q -e "${FITQ_REPO}[cuda]"
    fi

    # Phase A Step 1: Verify FITQ 2.0.0 normative conformance (GREEN + planted-fault RED control!)
    run_cmd "${PYTHON_BIN}" "${FITQ_REPO}/check_spec_20.py"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      log "EXEC: ! ${PYTHON_BIN} ${FITQ_REPO}/check_spec_20.py --plant-fault  # MUST exit non-zero"
    else
      if "${PYTHON_BIN}" "${FITQ_REPO}/check_spec_20.py" --plant-fault >/dev/null 2>&1; then
        die "check_spec_20.py --plant-fault exited 0 (RED control MUST fail loudly!)"
      fi
      log "[Stage 0] check_spec_20.py --plant-fault RED control failed as expected."
    fi

    # Verify independent zero-PyTorch reader normative weights_sha256 vector
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/fitq2_manifest_reader.py" --self-test

    # Hardware probe (GPU tier, VRAM, RAM, /dev/shm, free disk, nvcc/ninja)
    run_cmd fitq probe --json
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      fitq probe --json > "${PROBE_JSON}"
    fi

    # Download base checkpoint(s) if not already local
    if [[ "${AUTO_SELECT_PARENT}" -eq 1 ]]; then
      if [[ ! -f "${PRIMARY_MODEL_DIR}/config.json" ]]; then
        run_cmd "${PYTHON_BIN}" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])' "${PRIMARY_MODEL}" "${PRIMARY_MODEL_DIR}"
      fi
      if [[ ! -f "${FALLBACK_MODEL_DIR}/config.json" ]]; then
        run_cmd "${PYTHON_BIN}" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])' "${FALLBACK_MODEL}" "${FALLBACK_MODEL_DIR}"
      fi
      log "[Stage 0 | Parent Shootout] Auto-selecting ONE mandatory V7 parent (${PRIMARY_MODEL} vs ${FALLBACK_MODEL}, matched reasoning_effort=${PARENT_SHOOTOUT_EFFORT}) ..."
      run_cmd "${PYTHON_BIN}" -c '
import json, pathlib, shlex, sys

(
    primary_model,
    fallback_model,
    primary_dir_s,
    fallback_dir_s,
    effort,
    metrics_s,
    max_gen_drop_s,
    max_benign_drop_s,
    shootout_json_s,
    selected_env_s,
    user_profile_label,
) = sys.argv[1:12]

p_dir = pathlib.Path(primary_dir_s)
f_dir = pathlib.Path(fallback_dir_s)
assert effort in ("off", "low", "high", "xhigh"), f"Unsupported Qwen4 HF reasoning_effort={effort!r} (never pass medium!)"
p_cfg = json.loads((p_dir / "config.json").read_text(encoding="utf-8"))
f_cfg = json.loads((f_dir / "config.json").read_text(encoding="utf-8"))
ptc, ftc = p_cfg.get("text_config", p_cfg), f_cfg.get("text_config", f_cfg)
arch_ok = (
    p_cfg.get("model_type") in ("qwen4_moe", "qwen4_exp")
    and ptc.get("num_hidden_layers") == ftc.get("num_hidden_layers") == 40
    and ptc.get("num_experts") == ftc.get("num_experts") == 256
    and ptc.get("hidden_size") == ftc.get("hidden_size") == 2048
    and ptc.get("vocab_size") == ftc.get("vocab_size") == 248320
)
# Compare PLE/Vision tensor key parity & sidecar hash deltas (reuse .q4e2/.q4v if identical; always rebuild .q4d!)
ple_repack, vis_repack = False, False
p_idx_p, f_idx_p = p_dir / "model.safetensors.index.json", f_dir / "model.safetensors.index.json"
if p_idx_p.is_file() and f_idx_p.is_file():
    p_wm = json.loads(p_idx_p.read_text(encoding="utf-8")).get("weight_map", {})
    f_wm = json.loads(f_idx_p.read_text(encoding="utf-8")).get("weight_map", {})
    keys_match = (set(p_wm.keys()) == set(f_wm.keys()))
else:
    keys_match = True
metrics_p = pathlib.Path(metrics_s) if metrics_s else None
gate_reasons = []
if not arch_ok or not keys_match:
    gate_reasons.append(f"arch_or_keys_mismatch(arch_ok={arch_ok},keys_match={keys_match})")
if metrics_p is not None and metrics_p.is_file():
    m = json.loads(metrics_p.read_text(encoding="utf-8"))
    if not m.get("arabic_parity_passed", False):
        gate_reasons.append("arabic_parity_failed")
    gdrop = m.get("general_lm_eval_drop_pp", 99.0)
    bdrop = m.get("benign_refusal_drop_pp", 99.0)
    if float(gdrop) > float(max_gen_drop_s):
        gate_reasons.append(f"general_drop_exceeded({gdrop})")
    if float(bdrop) > float(max_benign_drop_s):
        gate_reasons.append(f"benign_refusal_drop_exceeded({bdrop})")
    ple_repack = bool(m.get("ple_weights_changed", False))
    vis_repack = bool(m.get("visual_weights_changed", False))
else:
    gate_reasons.append("missing_shootout_metrics_json_defaulting_to_verified_fallback")
use_primary = (len(gate_reasons) == 0)
winner_id = primary_model if use_primary else fallback_model
winner_dir = str(p_dir if use_primary else f_dir)
winner_is_venus = ("Agent-Venus-35BA3B" in winner_id)
winner_slug = "agent_venus_35ba3b" if winner_is_venus else "qwen4_35b_a3b"
winner_profile = user_profile_label if user_profile_label else ("Q4-RM11-FITQ2-V7-VENUS" if winner_is_venus else "Q4-RM11-FITQ2-V7")
rep = {
    "primary_model": primary_model,
    "fallback_model": fallback_model,
    "matched_reasoning_effort": effort,
    "selected_model": winner_id,
    "selected_dir": winner_dir,
    "selected_slug": winner_slug,
    "selected_profile_label": winner_profile,
    "is_agent_venus": winner_is_venus,
    "primary_passed": use_primary,
    "reasons": gate_reasons,
    "ple_repack_required": ple_repack if use_primary else False,
    "vision_repack_required": vis_repack if use_primary else False,
    "drafter_rebuild_required": True,
}
pathlib.Path(shootout_json_s).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
ple_i = 1 if rep["ple_repack_required"] else 0
vis_i = 1 if rep["vision_repack_required"] else 0
pathlib.Path(selected_env_s).write_text(
    f"BASE_MODEL={shlex.quote(winner_id)}\n"
    f"MODEL_DIR={shlex.quote(winner_dir)}\n"
    f"MODEL_SLUG={shlex.quote(winner_slug)}\n"
    f"IS_AGENT_VENUS={1 if winner_is_venus else 0}\n"
    f"PROFILE_LABEL={shlex.quote(winner_profile)}\n"
    f"PLE_REPACK_REQUIRED={ple_i}\n"
    f"VISION_REPACK_REQUIRED={vis_i}\n",
    encoding="utf-8",
    newline="\n",
)
print(json.dumps(rep, indent=2))
' "${PRIMARY_MODEL}" "${FALLBACK_MODEL}" "${PRIMARY_MODEL_DIR}" "${FALLBACK_MODEL_DIR}" \
  "${PARENT_SHOOTOUT_EFFORT}" "${PARENT_SHOOTOUT_METRICS_JSON}" \
  "${PARENT_MAX_GENERAL_DROP_PP}" "${PARENT_MAX_BENIGN_DROP_PP}" \
  "${PARENT_SHOOTOUT_JSON}" "${SELECTED_PARENT_ENV}" "${USER_PROFILE_LABEL}"
      if [[ "${DRY_RUN}" -eq 0 && -f "${SELECTED_PARENT_ENV}" ]]; then
        # shellcheck disable=SC1090
        source "${SELECTED_PARENT_ENV}"
        FITQ2_OUT_DIR="${WORK_DIR}/fitq2_${MODEL_SLUG}"
        FITQ2_WORK_DIR="${WORK_DIR}/fitq2_${MODEL_SLUG}.work"
        PLAN_TXT="${PLAN_DIR}/fitq_plan_${MODEL_SLUG}.txt"
      fi
    elif [[ ! -f "${MODEL_DIR}/config.json" ]]; then
      run_cmd "${PYTHON_BIN}" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])' "${BASE_MODEL}" "${MODEL_DIR}"
    fi
    if [[ "${RUN_DRAFTER}" -eq 1 && ! -f "${DRAFTER_SRC_DIR}/config.json" ]]; then
      run_cmd "${PYTHON_BIN}" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])' "${DRAFTER_ID}" "${DRAFTER_SRC_DIR}"
    fi

    # Phase A Step 4: Optional standalone Agent-Venus-35BA3B compatibility pre-quant gate
    if [[ "${IS_AGENT_VENUS}" -eq 1 && "${AUTO_SELECT_PARENT}" -eq 0 ]]; then
      log "[Stage 0 | Phase A Gate] Inspecting inclusionAI/Agent-Venus-35BA3B config & tensor parity before quantizing ..."
      run_cmd "${PYTHON_BIN}" -c '
import json, pathlib, sys
model_dir_s, base_model, out_json_s = sys.argv[1:4]
cfg = json.loads((pathlib.Path(model_dir_s) / "config.json").read_text(encoding="utf-8"))
tc = cfg.get("text_config", cfg)
mt = cfg.get("model_type")
assert mt in ("qwen4_moe", "qwen4_exp"), f"Unexpected model_type: {mt}"
assert tc.get("num_hidden_layers") == 40 and tc.get("num_experts") == 256 and tc.get("hidden_size") == 2048
rep = {
  "base_model": base_model,
  "model_type": cfg.get("model_type"),
  "num_hidden_layers": tc.get("num_hidden_layers"),
  "num_experts": tc.get("num_experts"),
  "hidden_size": tc.get("hidden_size"),
  "vocab_size": tc.get("vocab_size"),
  "gate_note": "Verify Arabic KL, 9-task lm_eval, OR-Bench benign compliance, and PLE/ViT/MTP shard delta before shipping as primary trunk.",
}
pathlib.Path(out_json_s).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(rep, indent=2))
' "${MODEL_DIR}" "${BASE_MODEL}" "${VENUS_GATE_JSON}"
    fi

    # Export Phase E held-out agentic suite FIRST so build_v7_calib.py enforces --eval-guard against it!
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/eval_v7_agentic_gate.py" \
      --export-suite "${AGENTIC_SUITE_JSONL}"

    # Build Arabic + Android CUA + agentic calibration supplement & strictly disjoint 40-doc eval
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/build_v7_calib.py" \
      --ebss-pool-mult 1 \
      --out-v7-extra "${V7_EXTRA_GZ}" \
      --out-eval "${V7_EVAL_GZ}" \
      --out-manifest "${CALIB_DIR}/v7_calib_manifest.json" \
      --eval-guard "${AGENTIC_SUITE_JSONL}"

    # Build V7 bilingual >=50% Arabic / <=50% EN+Code+Agentic calibration + disjoint 64-doc Arabic eval
    if [[ "${USE_BILINGUAL_CALIB}" -eq 1 && -z "${BILINGUAL_CALIB_JSONL}" ]]; then
      run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/build_v7_bilingual_calib.py" \
        --out-dir "${BILINGUAL_CALIB_DIR}" \
        --fitq-default-calib "${FITQ_REPO}/fitq/text/default_calib.jsonl.gz" \
        --tokenizer "${MODEL_DIR}" \
        --eval-guard "${FITQ_REPO}/fitq/text/default_eval.jsonl.gz" "${AGENTIC_SUITE_JSONL}" "${V7_EVAL_GZ}"
    fi

    # Double-check 0-overlap anti-leakage between Stage 0 calib (incl. bilingual Arabic+EN) and Phase E probes
    LEAK_CMD=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/eval_v7_agentic_gate.py"
      --check-leakage
      --calib "${V7_EXTRA_GZ}"
      --eval-suite "${AGENTIC_SUITE_JSONL}"
    )
    if [[ -n "${BILINGUAL_CALIB_JSONL}" ]]; then
      LEAK_CMD+=(--calib "${BILINGUAL_CALIB_JSONL}")
    elif [[ "${USE_BILINGUAL_CALIB}" -eq 1 && ( -f "${BILINGUAL_AR_GZ}" || "${DRY_RUN}" -eq 1 ) ]]; then
      LEAK_CMD+=(--calib "${BILINGUAL_AR_GZ}" --calib "${BILINGUAL_GEN_GZ}")
    fi
    run_cmd "${LEAK_CMD[@]}"

    mark_ok "${WORK_DIR}/.stage0.ok" "${V7_EVAL_GZ}"
    log "[Stage 0] COMPLETE."
  fi
fi

# Load Stage 0 auto-selected parent winner on resumed Stage 1..4 runs
if [[ "${AUTO_SELECT_PARENT}" -eq 1 && "${DRY_RUN}" -eq 0 && -f "${SELECTED_PARENT_ENV}" ]]; then
  # shellcheck disable=SC1090
  source "${SELECTED_PARENT_ENV}"
  FITQ2_OUT_DIR="${WORK_DIR}/fitq2_${MODEL_SLUG}"
  FITQ2_WORK_DIR="${WORK_DIR}/fitq2_${MODEL_SLUG}.work"
  PLAN_TXT="${PLAN_DIR}/fitq_plan_${MODEL_SLUG}.txt"
fi

# ---------------------------------------------------------------------------
# STAGE 1: FITQ 2.0.0 Plan -> Convert (Fused Fisher+H_out, --heal, --eval) -> Verify
# ---------------------------------------------------------------------------
if should_run "1"; then
  if is_done "${WORK_DIR}/.stage1.ok" "${FITQ2_OUT_DIR}/fitq_manifest.json"; then
    log "[Stage 1] Already complete; skipping."
  else
    reap_dev_shm
    check_disk_guard "Stage 1" "${MIN_FREE_DISK_GB}"

    # 1A: CPU-only header plan checking exact budget & Hexagon v81 barbell protection hierarchy
    PLAN_CMD=(
      fitq plan "${MODEL_DIR}"
      --size "${FITQ_SIZE}"
      --vision "${FITQ_VISION}"
      --table "${FITQ_TABLE}"
    )
    if [[ -n "${FITQ_ROLE_WIDTHS}" ]]; then
      PLAN_CMD+=(--role-widths "${FITQ_ROLE_WIDTHS}")
    fi
    if [[ "${SINGLE_NODE}" -eq 1 ]]; then
      PLAN_CMD+=(--single-node)
    fi
    run_cmd "${PLAN_CMD[@]}"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      "${PLAN_CMD[@]}" > "${PLAN_TXT}"
    fi

    # 1B: End-to-end FITQ 2.0.0 conversion with fused 1-Bwd Fisher + 2-sided H_out, +0 B heal & bs=1 eval
    CONVERT_CMD=(
      fitq convert "${MODEL_DIR}" "${FITQ2_OUT_DIR}"
      --size "${FITQ_SIZE}"
      --vision "${FITQ_VISION}"
      --table "${FITQ_TABLE}"
      --max-expert-codes "${MAX_EXPERT_CODES}"
      --starts "${FITQ_STARTS}"
      --shard-gb "${FITQ_SHARD_GB}"
      --gpus "${FITQ_GPUS}"
      --work "${FITQ2_WORK_DIR}"
      --heal
      --eval
      -y
    )
    if [[ -n "${FITQ_ROLE_WIDTHS}" ]]; then
      CONVERT_CMD+=(--role-widths "${FITQ_ROLE_WIDTHS}")
    fi
    DOMAIN_WEIGHTS_EMITTED=0
    if [[ -n "${BILINGUAL_CALIB_JSONL}" ]]; then
      CONVERT_CMD+=(
        --calib "bilingual=${BILINGUAL_CALIB_JSONL}"
        --calib "cua_ar=${V7_EXTRA_GZ}"
      )
    elif [[ "${USE_BILINGUAL_CALIB}" -eq 1 && ( -f "${BILINGUAL_AR_GZ}" || "${DRY_RUN}" -eq 1 ) ]]; then
      CONVERT_CMD+=(
        --calib "arabic=${BILINGUAL_AR_GZ}"
        --calib "general=${BILINGUAL_GEN_GZ}"
        --domain-weights "${DOMAIN_WEIGHTS:-${BILINGUAL_DOMAIN_WEIGHTS}}"
      )
      DOMAIN_WEIGHTS_EMITTED=1
      if [[ "${USE_ARABIC_PERSONALIZE}" -eq 1 && ( -f "${BILINGUAL_PERS_GZ}" || "${DRY_RUN}" -eq 1 ) ]]; then
        CONVERT_CMD+=(--personalize "${BILINGUAL_PERS_GZ}")
      fi
    elif [[ -f "${V7_EXTRA_GZ}" || "${DRY_RUN}" -eq 1 ]]; then
      CONVERT_CMD+=(
        --calib "general=${FITQ_REPO}/fitq/text/default_calib.jsonl.gz"
        --calib "cua_ar=${V7_EXTRA_GZ}"
      )
    fi
    if [[ -n "${DOMAIN_WEIGHTS}" && "${DOMAIN_WEIGHTS_EMITTED}" -eq 0 ]]; then
      CONVERT_CMD+=(--domain-weights "${DOMAIN_WEIGHTS}")
    fi
    if [[ "${SINGLE_NODE}" -eq 1 ]]; then
      CONVERT_CMD+=(--single-node)
    fi
    if [[ "${FAST_CONVERSION}" -eq 1 ]]; then
      CONVERT_CMD+=(--fast-conversion)
    fi
    if [[ "${LOW_DISK_NORESUME}" -eq 1 ]]; then
      CONVERT_CMD+=(--low-disk-noresume)
    fi
    run_cmd "${CONVERT_CMD[@]}"

    # 1C: Independent cryptographic verification (fitq verify + zero-PyTorch reader + banned-code guard)
    run_cmd fitq verify "${FITQ2_OUT_DIR}"
    VERIFY_1C_CMD=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/pack_v7_fitq2_q4rm.py"
      --verify-only "${FITQ2_OUT_DIR}"
      --max-expert-codes "${MAX_EXPERT_CODES}"
    )
    [[ -n "${BAN_EXPERT_CODES}" ]] && VERIFY_1C_CMD+=(--ban-codes "${BAN_EXPERT_CODES}")
    run_cmd "${VERIFY_1C_CMD[@]}"

    # 1D: Held-out FITQ 2.0 v5 full eval (288 docs) + V7 CUA/Arabic 40-doc eval (bs=1, block-128 A8)
    run_cmd fitq eval "${MODEL_DIR}" "${FITQ2_OUT_DIR}" \
      --full \
      --activation a8 \
      --gpus "${FITQ_GPUS}" \
      --out "${EVAL_V5_JSON}"
    run_cmd fitq eval "${MODEL_DIR}" "${FITQ2_OUT_DIR}" \
      --eval-set "${V7_EVAL_GZ}" \
      --activation a8 \
      --gpus "${FITQ_GPUS}" \
      --out "${EVAL_CUA_AR_JSON}"
    # 1E: Gate block-128 A8 vs weights-only A16 (and whole-token A8 parity on non-TP rot_in=512
    # to avoid +13.6..18.6% unfused k=4 block-128 overhead if KL parity holds!)
    if [[ "${COMPARE_WHOLE_A8}" -eq 1 ]]; then
      run_cmd fitq eval "${MODEL_DIR}" "${FITQ2_OUT_DIR}" \
        --eval-set "${V7_EVAL_GZ}" \
        --activation a16 \
        --gpus "${FITQ_GPUS}" \
        --out "${EVAL_DIR}/eval_fitq2_cua_ar_a16_ref.json"
      log "[Stage 1E | A8 Gate] Compare block-128 A8 (${EVAL_CUA_AR_JSON}) vs A16 ref & whole-token A8 (rot_in=512) before fusing block-128 in HVX."
    fi
    if [[ -n "${ARABIC_EVAL_JSONL}" ]]; then
      run_cmd fitq eval "${MODEL_DIR}" "${FITQ2_OUT_DIR}" \
        --eval-set "${ARABIC_EVAL_JSONL}" \
        --activation a8 \
        --gpus "${FITQ_GPUS}" \
        --out "${EVAL_DIR}/eval_fitq2_arabic_heldout.json"
    elif [[ "${USE_BILINGUAL_CALIB}" -eq 1 && ( -f "${BILINGUAL_AR_EVAL_GZ}" || "${DRY_RUN}" -eq 1 ) ]]; then
      run_cmd fitq eval "${MODEL_DIR}" "${FITQ2_OUT_DIR}" \
        --eval-set "${BILINGUAL_AR_EVAL_GZ}" \
        --activation a8 \
        --gpus "${FITQ_GPUS}" \
        --out "${EVAL_DIR}/eval_fitq2_arabic_heldout.json"
    fi

    mark_ok "${WORK_DIR}/.stage1.ok" "${FITQ2_OUT_DIR}/fitq_manifest.json"
    log "[Stage 1] COMPLETE -> ${FITQ2_OUT_DIR}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 2: Speculative Drafter (`fitq drafter`, generic pairing) + Verify
# ---------------------------------------------------------------------------
if should_run "2"; then
  if [[ "${RUN_DRAFTER}" -eq 0 ]]; then
    log "[Stage 2] RUN_DRAFTER=0; skipping."
  elif is_done "${WORK_DIR}/.stage2.ok" "${FITQ2_DRAFTER_DIR}/fitq_manifest.json"; then
    log "[Stage 2] Already complete; skipping."
  else
    reap_dev_shm
    check_disk_guard "Stage 2" 25

    run_cmd fitq drafter "${DRAFTER_SRC_DIR}" "${FITQ2_OUT_DIR}" "${FITQ2_DRAFTER_DIR}" \
      --linear "${DRAFTER_LINEAR}"
    run_cmd fitq verify "${FITQ2_DRAFTER_DIR}"
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/fitq2_manifest_reader.py" "${FITQ2_DRAFTER_DIR}"

    mark_ok "${WORK_DIR}/.stage2.ok" "${FITQ2_DRAFTER_DIR}/fitq_manifest.json"
    log "[Stage 2] COMPLETE -> ${FITQ2_DRAFTER_DIR}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 3: Pack `.q4rm` (`FTQ2` TILE32) -> 2 MiB PMI Expert Cluster -> 64K FR-Spec -> Hard Cap
# ---------------------------------------------------------------------------
if should_run "3"; then
  if is_done "${WORK_DIR}/.stage3.ok" "${FINAL_Q4RM}"; then
    log "[Stage 3] Already complete; skipping."
  else
    reap_dev_shm
    check_disk_guard "Stage 3" 45

    if [[ -z "${BASE_Q4RM}" ]]; then
      for cand in \
        "${WORK_DIR}/qwen4_rm11_A_iq_v2.q4rm" \
        "/content/v6b/qwen4_rm11_A_iq_v2.q4rm" \
        "${HARMONY_REPO}/hw_quant/out_v2/qwen4_rm11_A_iq_v2.q4rm"; do
        if [[ -f "${cand}" ]]; then
          BASE_Q4RM="${cand}"
          break
        fi
      done
    fi

    # 3A: Pack verified FITQ 2.0 sharded safetensors -> Harmony HVX TILE32 `.q4rm`
    PACK_CMD=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/pack_v7_fitq2_q4rm.py"
      --fitq2-dir "${FITQ2_OUT_DIR}"
      --out "${RAW_Q4RM}"
      --max-expert-codes "${MAX_EXPERT_CODES}"
      --max-q4rm-bytes "${MAX_Q4RM_BYTES}"
      --profile-label "${PROFILE_LABEL}"
      --pin-budget-gib "${PIN_BUDGET_GIB}"
      --verify-bitexact
      --report-json "${PACK_REPORT_JSON}"
    )
    if [[ -n "${BAN_EXPERT_CODES}" ]]; then
      PACK_CMD+=(--ban-codes "${BAN_EXPERT_CODES}")
    fi
    if [[ -n "${BASE_Q4RM}" ]]; then
      PACK_CMD+=(--base "${BASE_Q4RM}")
    fi
    run_cmd "${PACK_CMD[@]}"

    # 3B: Offline Window-8 PMI Tiered Fiedler 2 MiB Page-Aligned 0-ULP Expert Clustering
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/cluster_v7_experts.py" \
      --in-q4rm "${RAW_Q4RM}" \
      --out-q4rm "${FINAL_Q4RM}" \
      --out-perm "${EXPERT_PERM_Q4EP}" \
      --out-report "${RELEASE_DIR}/v7_fitq2_expert_cluster_report.json"

    # 3C: Double-verify final `.q4rm` & enforce hard <= 12,168,454,144 B (16 GB phone RAM) cap + banned-code guard!
    VERIFY_3C_CMD=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/pack_v7_fitq2_q4rm.py"
      --verify-only "${FINAL_Q4RM}"
      --max-expert-codes "${MAX_EXPERT_CODES}"
      --max-q4rm-bytes "${MAX_Q4RM_BYTES}"
    )
    [[ -n "${BAN_EXPERT_CODES}" ]] && VERIFY_3C_CMD+=(--ban-codes "${BAN_EXPERT_CODES}")
    run_cmd "${VERIFY_3C_CMD[@]}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      FINAL_SZ="$(stat -c%s "${FINAL_Q4RM}")"
      log "[Stage 3C] Final V7 FITQ2 .q4rm size = ${FINAL_SZ} B (hard cap = ${MAX_Q4RM_BYTES} B)"
      if [[ "${FINAL_SZ}" -gt "${MAX_Q4RM_BYTES}" ]]; then
        die "Final V7 FITQ2 .q4rm (${FINAL_SZ} B) exceeds 16 GB phone cap (${MAX_Q4RM_BYTES} B)!"
      fi
      if [[ "${KEEP_INTERMEDIATES}" -eq 0 ]]; then
        rm -f "${RAW_Q4RM}" "${RAW_Q4RM}.sha256"
      fi
    fi

    # 3D: Stratified 64K FR-Spec Vocab Permutation (`Q4VP` pinning 100.0% of all 8,826 Arabic tokens)
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/build_stratified_frspec_vocab.py" \
      --vocab-json "${MODEL_DIR}/vocab.json" \
      --v-eff "${FRSPEC_V_EFF}" \
      --static-size "${FRSPEC_M_STATIC}" \
      --out-dir "${RELEASE_DIR}"

    # 3E: Emit harmony_v7_core_pack.json for Harmony Android 1-click Core AI pack swap
    MANIFEST_CMD=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/pack_v7_fitq2_q4rm.py"
      --emit-core-pack-manifest "${CORE_PACK_MANIFEST_JSON}"
      --trunk-q4rm "${FINAL_Q4RM}"
      --vocab-q4vp "${VOCAB_PERM_Q4VP}"
      --expert-perm-q4ep "${EXPERT_PERM_Q4EP}"
      --hf-repo "${HF_RELEASE_REPO}"
      --max-q4rm-bytes "${MAX_Q4RM_BYTES}"
    )
    [[ -n "${ENGRAM_Q4E2}" ]] && MANIFEST_CMD+=(--engram-q4e2 "${ENGRAM_Q4E2}")
    [[ -n "${VISION_Q4V}" ]] && MANIFEST_CMD+=(--vision-q4v "${VISION_Q4V}")
    [[ -n "${OCR_Q4OCR}" ]] && MANIFEST_CMD+=(--ocr-q4ocr "${OCR_Q4OCR}")
    [[ -n "${DRAFTER_Q4D}" ]] && MANIFEST_CMD+=(--drafter-q4d "${DRAFTER_Q4D}")
    [[ -n "${TOKENIZER_Q4T}" ]] && MANIFEST_CMD+=(--tokenizer-q4t "${TOKENIZER_Q4T}")
    run_cmd "${MANIFEST_CMD[@]}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      SUMS="${RELEASE_DIR}/RELEASE_V7_FITQ2_SHA256SUMS.txt"
      : > "${SUMS}.tmp"
      for art in "${FINAL_Q4RM}" "${EXPERT_PERM_Q4EP}" "${VOCAB_PERM_Q4VP}" "${PACK_REPORT_JSON}" "${CORE_PACK_MANIFEST_JSON}"; do
        if [[ -f "${art}" ]]; then
          (cd "${RELEASE_DIR}" && sha256sum "$(basename "${art}")") >> "${SUMS}.tmp"
        fi
      done
      mv -f "${SUMS}.tmp" "${SUMS}"
      cat "${SUMS}"
    fi

    mark_ok "${WORK_DIR}/.stage3.ok" "${FINAL_Q4RM}"
    log "[Stage 3] COMPLETE -> ${FINAL_Q4RM}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 4: Phase E Zero-VM Agentic/CUA/Safety/Efficiency & Anti-Leakage Gate
# ---------------------------------------------------------------------------
if should_run "4"; then
  if is_done "${WORK_DIR}/.stage4.ok" "${EVAL_AGENTIC_JSON}"; then
    log "[Stage 4] Already complete; skipping."
  else
    GATE_CMD=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/eval_v7_agentic_gate.py"
      --out-report "${EVAL_AGENTIC_JSON}"
    )
    if [[ -n "${AGENTIC_CANDIDATE_JSONL}" ]]; then
      GATE_CMD+=(--candidate "${AGENTIC_CANDIDATE_JSONL}")
      if [[ -n "${AGENTIC_BASELINE_JSONL}" ]]; then
        GATE_CMD+=(--baseline "${AGENTIC_BASELINE_JSONL}")
      fi
      if [[ -f "${FITQ2_OUT_DIR}/fitq_stats.json" ]]; then
        GATE_CMD+=(--calib "${FITQ2_OUT_DIR}/fitq_stats.json")
      elif [[ -f "${V7_EXTRA_GZ}" ]]; then
        GATE_CMD+=(--calib "${V7_EXTRA_GZ}")
      fi
      if [[ -n "${BILINGUAL_CALIB_JSONL}" && -f "${BILINGUAL_CALIB_JSONL}" ]]; then
        GATE_CMD+=(--calib "${BILINGUAL_CALIB_JSONL}")
      elif [[ "${USE_BILINGUAL_CALIB}" -eq 1 ]]; then
        [[ -f "${BILINGUAL_AR_GZ}" ]] && GATE_CMD+=(--calib "${BILINGUAL_AR_GZ}")
        [[ -f "${BILINGUAL_GEN_GZ}" ]] && GATE_CMD+=(--calib "${BILINGUAL_GEN_GZ}")
      fi
    else
      GATE_CMD+=(--self-test)
    fi
    run_cmd "${GATE_CMD[@]}"
    mark_ok "${WORK_DIR}/.stage4.ok" "${EVAL_AGENTIC_JSON}"
    log "[Stage 4] COMPLETE -> ${EVAL_AGENTIC_JSON}"
  fi
fi

log "=== Harmony V7 FITQ 2.0.0 Pipeline Done (DRY_RUN=${DRY_RUN}) ==="
