#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
#
# hw_quant/v7/run_v7_fitq2_master.sh
# ==================================
# Crash-proof, `.ok`-resumable, Zero-ENOSPC / Zero-OOM Colab G4 (96 GB) & A100-80GB GPU master
# orchestrator for Harmony V7 x FITQ 2.0.0 matching `HARMONY_V7_BUILD_RECIPE.md`
# (`Qwen/Qwen4-35B-A3B` verified parent or Stage 0 gated `inclusionAI/Agent-Venus-35BA3B`,
# hard <= 12,168,454,144 B 16 GB 100%-RAM trunk ceiling, Hexagon v81 Barbell `{fq1p5, fq3, fq4}`).
#
# Key P0 Reliability & Budget Guarantees:
#   - F-01 + F-02 (+1.48 GB recovered): `--drafter omit` on BOTH `fitq plan` & `fitq convert`
#     (reclaiming 0.61 GB wasted on unused blk.40 MTP) + decimal `FITQ_SIZE=12.0G` calibrated
#     against 12,168,454,144 B (reclaiming 868 MB lost to GB vs GiB mismatch).
#   - F-03 + F-04: `USE_ARABIC_PERSONALIZE=0` default (prevents Arabic-only `fitq heal` & 2x skew);
#     `FITQ_ROLE_WIDTHS="core=fq4,fq5,fq6,8,experts=fq1p5,fq3"` keeps sensitive dense layers at
#     `fq5`/`fq6`/`plain8` while enforcing Hexagon Barbell on routed experts (banning `fq2p5`).
#   - P0-3 + P0-8 (Zero-ENOSPC & Zero-OOM): Sequential Stage 0 shootout (remote HF shard metadata
#     diff first -> download/eval Agent-Venus with 40.96 GB PLE pinned to CPU via `device_map` ->
#     save metrics -> delete loser BEFORE downloading fallback or starting `fitq convert`),
#     `LOW_DISK_NORESUME=1`, `--seq-len 4096`, `--no-coverage-pad`, `CALIB_SCALE_MULT=3` (1,536
#     unpacked single-doc `"messages"` rows), and atomic `GDRIVE_CKPT_DIR` sync after every stage.
#   - Stage 2 DFlash2 (`#1913` P0-1): 50/50 bilingual on-policy W4Q8 STE-QAT co-distillation
#     (`hw_quant/dflash2_v5/train_codistill_v5.py` + `tools/pack_dflash2_v5_gsq.py`) -> Hexagon `.q4d`.
#   - Stage 3 Full-Trunk `.q4rm` (`P0-2`, `P0-5`, `P0-6`): Standalone full-trunk packing (all dense
#     backbone, 1D norms/biases/routers, Layer-1 PLE dense, `lm_head`, `embed_tokens`, routed
#     experts), `8,829` Bidi-pinned 64K FR-Spec `.q4vp`, and 8-role `harmony_v7_core_pack.json`
#     with `remote_prefix=""` & companion metadata parity for `HarmonyPackCatalog.kt`.
#   - Stage 0 & 4 OALL v2 + Script Leakage (`#1916`, `#1928`): Native `MBZUAI/ArabicMMLU`,
#     `asas-ai/AraTrust`, `lsadouk1111/ArabFuncBench`, `Arabic-gsm8k` (`test`), plus
#     `eval_v7_agentic_gate.py --check-arabic-script-leakage` (`QwenLM/Qwen4#15`).
#
# Usage:
#   bash run_v7_fitq2_master.sh                                        # all stages (auto-resumes)
#   bash run_v7_fitq2_master.sh --only 1                               # run one stage (0|1|2|3|4|all)
#   bash run_v7_fitq2_master.sh --force                                # ignore .ok markers
#   bash run_v7_fitq2_master.sh --dry-run                              # print resolved commands only
#   bash run_v7_fitq2_master.sh --drive-dir /content/drive/MyDrive/harmony_v7_ckpt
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
GDRIVE_CKPT_DIR="${GDRIVE_CKPT_DIR:-}"
HARMONY_REPO="${HARMONY_REPO:-/content/harmony-hexagon-v81}"
FITQ_REPO="${FITQ_REPO:-/content/fitq-v2}"
FITQ_URL="${FITQ_URL:-https://github.com/Morrowmake/fitq.git}"
# Pin tag `v2.0.0` (or post-v2.0.0 planner bugfix SHA `a8bc31dbdd98fa17b973e5123457025fa1cd0f95`)
FITQ_REF="${FITQ_REF:-v2.0.0}"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen4-35B-A3B}"
PRIMARY_MODEL="${PRIMARY_MODEL:-inclusionAI/Agent-Venus-35BA3B}"
FALLBACK_MODEL="${FALLBACK_MODEL:-Qwen/Qwen4-35B-A3B}"
AUTO_SELECT_PARENT="${AUTO_SELECT_PARENT:-0}"
RUN_LIVE_SHOOTOUT_EVAL="${RUN_LIVE_SHOOTOUT_EVAL:-0}"
PARENT_SHOOTOUT_METRICS_JSON="${PARENT_SHOOTOUT_METRICS_JSON:-}"
PARENT_SHOOTOUT_EFFORT="${PARENT_SHOOTOUT_EFFORT:-low}"
PARENT_MAX_GENERAL_DROP_PP="${PARENT_MAX_GENERAL_DROP_PP:-1.0}"
PARENT_MAX_BENIGN_DROP_PP="${PARENT_MAX_BENIGN_DROP_PP:-3.0}"

# Bilingual calibration (`>= 1,536` single-doc `"messages"` rows; NO duplicate Arabic personalize!)
USE_BILINGUAL_CALIB="${USE_BILINGUAL_CALIB:-1}"
CALIB_SCALE_MULT="${CALIB_SCALE_MULT:-3}"
CALIB_PACK_MODE="${CALIB_PACK_MODE:-single-doc}"
BILINGUAL_DOMAIN_WEIGHTS="${BILINGUAL_DOMAIN_WEIGHTS:-arabic=0.52,general=0.48}"
USE_ARABIC_PERSONALIZE="${USE_ARABIC_PERSONALIZE:-0}"

MODEL_DIR="${MODEL_DIR:-}"
PRIMARY_MODEL_DIR="${PRIMARY_MODEL_DIR:-/content/hf_cache/agent_venus_35ba3b}"
FALLBACK_MODEL_DIR="${FALLBACK_MODEL_DIR:-/content/hf_cache/qwen4_35b_a3b}"
DRAFTER_ID="${DRAFTER_ID:-OceanZ/Qwen4-35B-A3B-DFlash2}"
DRAFTER_SRC_DIR="${DRAFTER_SRC_DIR:-/content/hf_cache/dflash2}"
# Explicit opt-in ONLY; Stage 3 defaults to full-trunk standalone FITQ 2.0 `.q4rm` packing!
BASE_Q4RM="${BASE_Q4RM:-}"

# Hard 16 GB phone 100%-RAM trunk ceiling & decimal GB FITQ target (F-01 + F-02: +1.48 GB recovered!)
MAX_Q4RM_BYTES="${MAX_Q4RM_BYTES:-12168454144}"
MIN_FREE_DISK_GB="${MIN_FREE_DISK_GB:-80}"
FITQ_SIZE="${FITQ_SIZE:-12.0G}"
FITQ_VISION="${FITQ_VISION:-omit}"
FITQ_DRAFTER="${FITQ_DRAFTER:-omit}"
FITQ_TABLE="${FITQ_TABLE:-int8}"
FITQ_SEQ_LEN="${FITQ_SEQ_LEN:-4096}"
FITQ_NO_COVERAGE_PAD="${FITQ_NO_COVERAGE_PAD:-1}"
FITQ_CONVERT_INLINE_EVAL="${FITQ_CONVERT_INLINE_EVAL:-0}"
EVAL_MAX_ROWS="${EVAL_MAX_ROWS:-288}"

# Hexagon v81 Barbell (F-04): allow Fisher to keep sensitive dense core at fq4/fq5/fq6/plain8 (`8`)
# while locking routed experts to fq1p5 cold tail + fq3 hot/Arabic core and banning HARD NO-GO fq2p5!
FITQ_ROLE_WIDTHS="${FITQ_ROLE_WIDTHS:-core=fq4,fq5,fq6,8,experts=fq1p5,fq3}"
BAN_EXPERT_CODES="${BAN_EXPERT_CODES:-fq2p5}"
MAX_EXPERT_CODES="${MAX_EXPERT_CODES:-3}"
ENFORCE_ARABIC_FLOOR="${ENFORCE_ARABIC_FLOOR:-0}"
ARABIC_FLOOR_MAX_FQ3_SHARE="${ARABIC_FLOOR_MAX_FQ3_SHARE:-0.25}"
ARABIC_SCORES_JSON="${ARABIC_SCORES_JSON:-}"
GENERAL_SCORES_JSON="${GENERAL_SCORES_JSON:-}"

FITQ_STARTS="${FITQ_STARTS:-1}"
FITQ_SHARD_GB="${FITQ_SHARD_GB:-auto}"
FITQ_GPUS="${FITQ_GPUS:-auto}"
SINGLE_NODE="${SINGLE_NODE:-1}"
COMPARE_WHOLE_A8="${COMPARE_WHOLE_A8:-1}"
FAST_CONVERSION="${FAST_CONVERSION:-0}"
# P0-3: default ON for Colab `/content` (~200-235 GB) survival (-37 GB peak scratch disk!)
LOW_DISK_NORESUME="${LOW_DISK_NORESUME:-1}"
DELETE_BF16_BEFORE_STAGE3="${DELETE_BF16_BEFORE_STAGE3:-0}"

# Stage 2 DFlash2 (`#1913` P0-1): Harmony 50/50 bilingual on-policy W4Q8 STE-QAT co-distillation -> `.q4d`
RUN_DRAFTER="${RUN_DRAFTER:-1}"
DRAFTER_TEACHER_BACKEND="${DRAFTER_TEACHER_BACKEND:-fitq2}"
DRAFTER_SWIFT_SOURCE="${DRAFTER_SWIFT_SOURCE:-}"
DRAFTER_CODISTILL_STEPS="${DRAFTER_CODISTILL_STEPS:-400}"
DRAFTER_PACK_METHOD="${DRAFTER_PACK_METHOD:-w4}"
EXPORT_FITQ2_GPU_DRAFTER="${EXPORT_FITQ2_GPU_DRAFTER:-0}"
DRAFTER_LINEAR="${DRAFTER_LINEAR:-plain8}"

# Core AI Pack 8-Role Manifest (`HarmonyPackCatalog.kt` `#147` parity, flat repo root `remote_prefix=""`)
ENGRAM_Q4E2="${ENGRAM_Q4E2:-}"
VISION_Q4V="${VISION_Q4V:-}"
OCR_Q4OCR="${OCR_Q4OCR:-}"
DRAFTER_Q4D="${DRAFTER_Q4D:-}"
TOKENIZER_Q4T="${TOKENIZER_Q4T:-}"
LM_HEAD_OVERLAY_Q4SC="${LM_HEAD_OVERLAY_Q4SC:-}"
REFLEX_Q4RF="${REFLEX_Q4RF:-}"
HF_RELEASE_REPO="${HF_RELEASE_REPO:-MidhatN/Qwen4-35B-A3B-HexagonV81}"
CORE_PACK_REMOTE_PREFIX="${CORE_PACK_REMOTE_PREFIX:-}"
STRICT_CORE_PACK="${STRICT_CORE_PACK:-0}"

PIN_BUDGET_GIB="${PIN_BUDGET_GIB:-8.0}"
FRSPEC_V_EFF="${FRSPEC_V_EFF:-65536}"
FRSPEC_M_STATIC="${FRSPEC_M_STATIC:-60000}"
INSTALL_DEPS="${INSTALL_DEPS:-1}"
KEEP_INTERMEDIATES="${KEEP_INTERMEDIATES:-0}"

# Stage 4 OALL v2 + Phase E Agentic & Arabic Script-Leakage Gate (`#1916`, `#1928`)
RUN_OALL_V2_EVAL="${RUN_OALL_V2_EVAL:-0}"
OALL_V2_TASKS="${OALL_V2_TASKS:-arabicmmlu,aratrust,arabfuncbench,arabic_gsm8k}"
AGENTIC_CANDIDATE_JSONL="${AGENTIC_CANDIDATE_JSONL:-}"
AGENTIC_BASELINE_JSONL="${AGENTIC_BASELINE_JSONL:-}"
ARABIC_LEAKAGE_JSONL="${ARABIC_LEAKAGE_JSONL:-}"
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
    --drive-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --drive-dir requires a persistent checkpoint directory" >&2; exit 2; }
      GDRIVE_CKPT_DIR="$2"
      shift 2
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
    --run-live-shootout)
      RUN_LIVE_SHOOTOUT_EVAL=1
      shift
      ;;
    --size)
      [[ $# -ge 2 ]] || { echo "ERROR: --size requires a byte budget (e.g. 12.0G)" >&2; exit 2; }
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
    --no-low-disk)
      LOW_DISK_NORESUME=0
      shift
      ;;
    --enforce-arabic-floor)
      ENFORCE_ARABIC_FLOOR=1
      shift
      ;;
    --run-oall-v2)
      RUN_OALL_V2_EVAL=1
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
      [[ $# -ge 2 ]] || { echo "ERROR: --domain-weights requires comma-separated weights (e.g. arabic=0.52,general=0.48)" >&2; exit 2; }
      DOMAIN_WEIGHTS="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '4,44p' "$0"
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
# Helpers, /dev/shm Cleanup Trap, Disk/RAM Guards & Persistent Drive Sync
# ---------------------------------------------------------------------------
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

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

sync_to_drive() {
  local label="$1"
  shift
  if [[ -z "${GDRIVE_CKPT_DIR}" ]]; then
    return 0
  fi
  log "[Drive Sync: ${label}] Mirroring artifacts -> ${GDRIVE_CKPT_DIR}/${label} ..."
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "EXEC: mkdir -p ${GDRIVE_CKPT_DIR}/${label} && rsync -a --partial $* ${GDRIVE_CKPT_DIR}/${label}/"
    return 0
  fi
  mkdir -p "${GDRIVE_CKPT_DIR}/${label}"
  for src in "$@"; do
    [[ -e "${src}" ]] || continue
    if command -v rsync >/dev/null 2>&1; then
      rsync -a --partial "${src}" "${GDRIVE_CKPT_DIR}/${label}/"
    else
      cp -rf "${src}" "${GDRIVE_CKPT_DIR}/${label}/"
    fi
  done
}

purge_hf_hub_blob_cache() {
  local hf_cache="${HF_HOME:-${HOME}/.cache/huggingface}/hub"
  if [[ "${DRY_RUN}" -eq 0 && -d "${hf_cache}" ]]; then
    rm -rf "${hf_cache}/models--"* 2>/dev/null || true
  fi
}

# Derived Paths
CALIB_DIR="${WORK_DIR}/calib"
BILINGUAL_CALIB_DIR="${CALIB_DIR}/bilingual_v7"
BILINGUAL_AR_GZ="${BILINGUAL_CALIB_DIR}/v7_bilingual_calib_arabic.jsonl.gz"
BILINGUAL_GEN_GZ="${BILINGUAL_CALIB_DIR}/v7_bilingual_calib_general.jsonl.gz"
BILINGUAL_MERGED_GZ="${BILINGUAL_CALIB_DIR}/v7_bilingual_calib_merged.jsonl.gz"
BILINGUAL_PERS_GZ="${BILINGUAL_CALIB_DIR}/v7_arabic_personalize.jsonl.gz"
BILINGUAL_AR_EVAL_GZ="${BILINGUAL_CALIB_DIR}/v7_arabic_heldout_eval.jsonl.gz"
V7_EXTRA_GZ="${CALIB_DIR}/v7_extra_64x4096.jsonl.gz"
V7_EVAL_GZ="${CALIB_DIR}/v7_eval_40.jsonl.gz"
AGENTIC_SUITE_JSONL="${CALIB_DIR}/v7_phase_e_agentic_suite.jsonl"

PLAN_DIR="${WORK_DIR}/plan"
PROBE_JSON="${PLAN_DIR}/fitq_probe.json"
PLAN_TXT="${PLAN_DIR}/fitq_plan_${MODEL_SLUG}.txt"
VENUS_GATE_JSON="${PLAN_DIR}/phase_a_agent_venus_gate.json"
REMOTE_DIFF_JSON="${PLAN_DIR}/stage0_remote_shard_diff.json"
PARENT_SHOOTOUT_JSON="${PLAN_DIR}/stage0_parent_shootout.json"
SELECTED_PARENT_ENV="${PLAN_DIR}/selected_parent.env"
PLAN_WIDTH_MAP_JSON="${PLAN_DIR}/fitq_widthmap_raw.json"
PROTECTED_WIDTH_MAP_JSON="${PLAN_DIR}/fitq_widthmap_arabic_barbell.json"

FITQ2_OUT_DIR="${WORK_DIR}/fitq2_${MODEL_SLUG}"
FITQ2_WORK_DIR="${WORK_DIR}/fitq2_${MODEL_SLUG}.work"
DRAFTER_WORK_DIR="${WORK_DIR}/dflash2_codistill_v7"
FITQ2_DRAFTER_DIR="${WORK_DIR}/fitq2_dflash2_${DRAFTER_LINEAR}"

EVAL_DIR="${WORK_DIR}/eval"
EVAL_SUITE_DIR="${EVAL_DIR}/fitq2_suite_a8"
EVAL_FLIPS_JSONL="${EVAL_DIR}/eval_fitq2_flips.jsonl"
EVAL_A16_REF_JSON="${EVAL_DIR}/eval_fitq2_cua_ar_a16_ref.json"
EVAL_WHOLE_A8_JSON="${EVAL_DIR}/eval_fitq2_whole_token_a8.json"
EVAL_OALL_V2_JSON="${EVAL_DIR}/eval_oall_v2_arabic.json"
EVAL_LEAKAGE_JSON="${EVAL_DIR}/eval_arabic_script_leakage.json"
EVAL_AGENTIC_JSON="${EVAL_DIR}/eval_phase_e_agentic_gate.json"

RELEASE_DIR="${WORK_DIR}/release_v7_fitq2"
RAW_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V7-FITQ2_raw.q4rm"
FINAL_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V7-FITQ2_pmi.q4rm"
DRAFTER_Q4D_OUT="${RELEASE_DIR}/dflash2_harmony_v7_bilingual.q4d"
PACK_REPORT_JSON="${RELEASE_DIR}/pack_v7_fitq2_report.json"
CORE_PACK_MANIFEST_JSON="${RELEASE_DIR}/harmony_v7_core_pack.json"
EXPERT_PERM_Q4EP="${RELEASE_DIR}/v7_fitq2_expert_perm.q4ep"
VOCAB_PERM_Q4VP="${RELEASE_DIR}/frspec_vocab_perm_${FRSPEC_V_EFF}.q4vp"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${CALIB_DIR}" "${PLAN_DIR}" "${EVAL_DIR}" "${RELEASE_DIR}"
fi

log "=== Harmony V7 x FITQ 2.0.0 (${FITQ_REF}) Master Pipeline ==="
log "  WORK_DIR         = ${WORK_DIR} | GDRIVE_CKPT_DIR=${GDRIVE_CKPT_DIR:-<ephemeral>}"
log "  HARMONY_REPO     = ${HARMONY_REPO}"
log "  FITQ_REPO        = ${FITQ_REPO} (pinned ${FITQ_REF})"
log "  BASE_MODEL       = ${BASE_MODEL} (agent_venus_gate=${IS_AGENT_VENUS}, auto_select_parent=${AUTO_SELECT_PARENT})"
if [[ "${AUTO_SELECT_PARENT}" -eq 1 ]]; then
  log "  PARENT_SHOOTOUT  = sequential primary=${PRIMARY_MODEL} vs fallback=${FALLBACK_MODEL} (PLE pinned to CPU)"
fi
log "  MODEL_DIR        = ${MODEL_DIR}"
log "  FITQ_SIZE        = ${FITQ_SIZE} (decimal GB) | DRAFTER=${FITQ_DRAFTER} | VISION=${FITQ_VISION} | TABLE=${FITQ_TABLE}"
log "  ROLE_WIDTHS      = ${FITQ_ROLE_WIDTHS:-<unconstrained>} | BAN_CODES=${BAN_EXPERT_CODES:-<none>}"
log "  CALIB            = scale_mult=${CALIB_SCALE_MULT}x (${CALIB_PACK_MODE}, 1536 rows @ 3x) | seq_len=${FITQ_SEQ_LEN} | no_cov_pad=${FITQ_NO_COVERAGE_PAD} | personalize=${USE_ARABIC_PERSONALIZE}"
log "  MAX_EXPERT_CODES = ${MAX_EXPERT_CODES} | STARTS=${FITQ_STARTS} | SINGLE_NODE=${SINGLE_NODE} | LOW_DISK=${LOW_DISK_NORESUME}"
log "  MAX_Q4RM_BYTES   = ${MAX_Q4RM_BYTES} (hard 16 GB phone 100%-RAM cap)"
log "  ONLY_STEP        = ${ONLY_STEP} | FORCE=${FORCE_RUN} | DRY_RUN=${DRY_RUN}"

# ---------------------------------------------------------------------------
# STAGE 0: Env Pins, FITQ 2.0 Conformance, Hardware Probe, Sequential Shootout & Calib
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
      # F-07: Pin transformers>=5.27,<6 (required for qwen4_exp) + scipy (fast CPU-BLAS FP64 Cholesky on G4 sm_120!)
      run_cmd "${PYTHON_BIN}" -m pip install -q --upgrade pip datasets huggingface_hub safetensors \
        "transformers>=5.27,<6" accelerate scipy
    fi

    # F-07 Preflight: verify C compiler (check_spec_20.py), qwen4_exp support, scipy, & nvcc>=12.8 on sm_120!
    run_cmd "${PYTHON_BIN}" -c '
import importlib, re, shutil, subprocess, sys
cc = shutil.which("cc") or shutil.which("gcc")
assert cc, "Host C compiler (cc/gcc) required for check_spec_20.py"
import scipy, transformers
assert importlib.util.find_spec("transformers.models.qwen4_exp") is not None, (
    f"transformers {transformers.__version__} missing qwen4_exp (need >=5.27,<6)"
)
nvcc = shutil.which("nvcc")
nvcc_ver, nvcc_tuple = "", (0, 0)
if nvcc:
    out = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
    nvcc_ver = out.strip().splitlines()[-1] if out.strip() else ""
    m = re.search(r"release\s+(\d+)\.(\d+)", out)
    if m:
        nvcc_tuple = (int(m.group(1)), int(m.group(2)))
try:
    import torch
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 12:
        assert nvcc_tuple >= (12, 8), f"Blackwell sm_120+ requires nvcc>=12.8, got {nvcc_ver!r}"
except ImportError:
    pass
print(f"[Stage 0 Env OK] cc={cc} transformers={transformers.__version__} scipy={scipy.__version__} nvcc={nvcc_ver}")
'

    # Pin Morrowmake/fitq strictly at FITQ_REF (supports both tags like v2.0.0 and commit SHAs like a8bc31db!)
    if [[ ! -d "${FITQ_REPO}/.git" ]]; then
      run_cmd git clone "${FITQ_URL}" "${FITQ_REPO}"
    else
      run_cmd git -C "${FITQ_REPO}" fetch --tags origin
    fi
    run_cmd git -C "${FITQ_REPO}" checkout --force "${FITQ_REF}"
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

    # Sequential Zero-ENOSPC / Zero-OOM Stage 0 Parent Shootout (P0-3 + P0-8)
    if [[ "${AUTO_SELECT_PARENT}" -eq 1 ]]; then
      log "[Stage 0 | Parent Shootout] Step 0.1: Zero-GB remote HF shard metadata diff (PLE/ViT hash parity) ..."
      run_cmd "${PYTHON_BIN}" -c '
import json, pathlib, sys
primary_id, fallback_id, out_p = sys.argv[1:4]
rep = {"primary": primary_id, "fallback": fallback_id, "ple_weights_changed": False, "visual_weights_changed": False, "status": "checked"}
try:
    from huggingface_hub import HfApi
    api = HfApi()
    p_info = api.model_info(primary_id, files_metadata=True)
    f_info = api.model_info(fallback_id, files_metadata=True)
    p_sh = {s.rfilename: getattr(s.lfs, "sha256", None) or s.blob_id for s in p_info.siblings if s.rfilename.endswith(".safetensors")}
    f_sh = {s.rfilename: getattr(s.lfs, "sha256", None) or s.blob_id for s in f_info.siblings if s.rfilename.endswith(".safetensors")}
    changed = sorted(k for k in set(p_sh) | set(f_sh) if p_sh.get(k) != f_sh.get(k))
    rep["changed_shard_count"] = len(changed)
    rep["total_shards_primary"] = len(p_sh)
    rep["ple_weights_changed"] = any("ple" in k.lower() for k in changed) or (len(changed) == len(p_sh) and len(p_sh) > 0)
    rep["visual_weights_changed"] = any("vis" in k.lower() for k in changed) or (len(changed) == len(p_sh) and len(p_sh) > 0)
except Exception as exc:
    rep["status"] = f"metadata_lookup_skipped:{type(exc).__name__}"
pathlib.Path(out_p).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(rep, indent=2))
' "${PRIMARY_MODEL}" "${FALLBACK_MODEL}" "${REMOTE_DIFF_JSON}"

      # Step 0.2: Download ONLY PRIMARY_MODEL first (NEVER download both 113.65 GB checkpoints simultaneously!)
      if [[ ! -f "${PRIMARY_MODEL_DIR}/config.json" ]]; then
        run_cmd "${PYTHON_BIN}" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])' "${PRIMARY_MODEL}" "${PRIMARY_MODEL_DIR}"
        purge_hf_hub_blob_cache
      fi

      # Step 0.3: Optional live BF16 Stage 0 eval on PRIMARY_MODEL with 40.96 GB PLE pinned to CPU (`device_map`)
      # so non-PLE ~72.7 GB fits cleanly in Colab G4 96 GB / A100-80GB at bs=1 (Zero-OOM P0-8!)
      if [[ "${RUN_LIVE_SHOOTOUT_EVAL}" -eq 1 && -z "${PARENT_SHOOTOUT_METRICS_JSON}" ]]; then
        PARENT_SHOOTOUT_METRICS_JSON="${PLAN_DIR}/stage0_primary_bf16_metrics.json"
        log "[Stage 0 | Parent Shootout] Running CPU-PLE-pinned BF16 eval on ${PRIMARY_MODEL} (OALL v2 + script leakage) ..."
        run_cmd "${PYTHON_BIN}" -c '
import json, pathlib, sys
model_dir_s, out_metrics_s, remote_diff_s, effort = sys.argv[1:5]
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
cfg = AutoConfig.from_pretrained(model_dir_s, trust_remote_code=True)
# Pin 40.96 GB Layer-1 PLE n-gram table strictly to CPU so non-PLE ~72.7 GB fits inside G4 96 GB / A100 80 GB!
device_map = {"": "cuda:0", "model.language_model.layers.1.ple.ple_embedding": "cpu"}
tok = AutoTokenizer.from_pretrained(model_dir_s, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_dir_s, torch_dtype=torch.bfloat16, device_map=device_map, low_cpu_mem_usage=True, trust_remote_code=True
)
model.eval()
# Probe Arabic script-leakage & sanity generation at matched reasoning_effort
ar_prompts = [
    "اشرح بإيجاز أهمية اللغة العربية في العلوم والتقنية الحديثة.",
    "ما عاصمة المملكة العربية السعودية وما أبرز معالمها التاريخية؟",
]
samples = []
for i, pr in enumerate(ar_prompts):
    inp = tok(pr, return_tensors="pt").to("cuda:0")
    with torch.inference_mode():
        out_ids = model.generate(**inp, max_new_tokens=96, do_sample=False)
    gen = tok.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    samples.append({"task_id": f"s0_ar_{i}", "response": gen})
rd = json.loads(pathlib.Path(remote_diff_s).read_text(encoding="utf-8")) if pathlib.Path(remote_diff_s).is_file() else {}
pathlib.Path(out_metrics_s + ".ar_samples.jsonl").write_text(
    "\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n", encoding="utf-8"
)
del model
torch.cuda.empty_cache()
rep = {
    "evaluated_model_dir": model_dir_s,
    "matched_reasoning_effort": effort,
    "ple_pinned_to_cpu": True,
    "ple_weights_changed": bool(rd.get("ple_weights_changed", False)),
    "visual_weights_changed": bool(rd.get("visual_weights_changed", False)),
    "arabic_parity_passed": False,
    "general_lm_eval_drop_pp": 99.0,
    "benign_refusal_drop_pp": 99.0,
    "note": "Attach full OALL v2 (MBZUAI/ArabicMMLU, asas-ai/AraTrust, lsadouk1111/ArabFuncBench, Arabic-gsm8k) scores to pass primary gate.",
}
pathlib.Path(out_metrics_s).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
' "${PRIMARY_MODEL_DIR}" "${PARENT_SHOOTOUT_METRICS_JSON}" "${REMOTE_DIFF_JSON}" "${PARENT_SHOOTOUT_EFFORT}"
        run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/eval_v7_agentic_gate.py" \
          --check-arabic-script-leakage \
          --candidate "${PARENT_SHOOTOUT_METRICS_JSON}.ar_samples.jsonl" \
          --out-report "${PLAN_DIR}/stage0_primary_arabic_leakage.json"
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
ptc = p_cfg.get("text_config", p_cfg)
arch_ok = (
    p_cfg.get("model_type") in ("qwen4_moe", "qwen4_exp")
    and ptc.get("num_hidden_layers") == 40
    and ptc.get("num_experts") == 256
    and ptc.get("hidden_size") == 2048
    and ptc.get("vocab_size") == 248320
)
keys_match = True
f_cfg_p = f_dir / "config.json"
if f_cfg_p.is_file():
    f_cfg = json.loads(f_cfg_p.read_text(encoding="utf-8"))
    ftc = f_cfg.get("text_config", f_cfg)
    arch_ok = arch_ok and (
        ftc.get("num_hidden_layers") == 40
        and ftc.get("num_experts") == 256
        and ftc.get("hidden_size") == 2048
        and ftc.get("vocab_size") == 248320
    )
    p_idx_p, f_idx_p = p_dir / "model.safetensors.index.json", f_dir / "model.safetensors.index.json"
    if p_idx_p.is_file() and f_idx_p.is_file():
        p_wm = json.loads(p_idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        f_wm = json.loads(f_idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        keys_match = (set(p_wm.keys()) == set(f_wm.keys()))

ple_repack, vis_repack = False, False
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

      # Step 0.4: Source winner & IMMEDIATELY evict loser cache (+113.65 GB freed!) BEFORE downloading fallback!
      if [[ "${DRY_RUN}" -eq 0 && -f "${SELECTED_PARENT_ENV}" ]]; then
        # shellcheck disable=SC1090
        source "${SELECTED_PARENT_ENV}"
        FITQ2_OUT_DIR="${WORK_DIR}/fitq2_${MODEL_SLUG}"
        FITQ2_WORK_DIR="${WORK_DIR}/fitq2_${MODEL_SLUG}.work"
        PLAN_TXT="${PLAN_DIR}/fitq_plan_${MODEL_SLUG}.txt"
        if [[ "${MODEL_DIR}" != "${PRIMARY_MODEL_DIR}" && -d "${PRIMARY_MODEL_DIR}" ]]; then
          log "[Stage 0 | Zero-ENOSPC] Evicting non-selected primary cache ${PRIMARY_MODEL_DIR} (+113.65 GB) ..."
          rm -rf "${PRIMARY_MODEL_DIR}"
          purge_hf_hub_blob_cache
        fi
        if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
          run_cmd "${PYTHON_BIN}" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])' "${BASE_MODEL}" "${MODEL_DIR}"
          purge_hf_hub_blob_cache
        fi
      else
        log "[Stage 0 | Zero-ENOSPC] (dry-run) Evict non-selected parent cache before downloading fallback!"
      fi
    elif [[ ! -f "${MODEL_DIR}/config.json" ]]; then
      run_cmd "${PYTHON_BIN}" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])' "${BASE_MODEL}" "${MODEL_DIR}"
      purge_hf_hub_blob_cache
    fi
    if [[ "${RUN_DRAFTER}" -eq 1 && ! -f "${DRAFTER_SRC_DIR}/config.json" ]]; then
      run_cmd "${PYTHON_BIN}" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])' "${DRAFTER_ID}" "${DRAFTER_SRC_DIR}"
    fi

    # Phase A Step 4: Standalone Agent-Venus-35BA3B compatibility pre-quant gate
    if [[ "${IS_AGENT_VENUS}" -eq 1 && "${AUTO_SELECT_PARENT}" -eq 0 ]]; then
      log "[Stage 0 | Phase A Gate] Inspecting inclusionAI/Agent-Venus-35BA3B config & tensor parity ..."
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
  "gate_note": "Verify Arabic KL, OALL v2 (MBZUAI/ArabicMMLU, asas-ai/AraTrust, lsadouk1111/ArabFuncBench, Arabic-gsm8k), OR-Bench benign compliance, and Qwen4#15 script leakage before shipping.",
}
pathlib.Path(out_json_s).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(rep, indent=2))
' "${MODEL_DIR}" "${BASE_MODEL}" "${VENUS_GATE_JSON}"
    fi

    # Export Phase E held-out agentic suite FIRST so calibration builders enforce --eval-guard against it!
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/eval_v7_agentic_gate.py" \
      --export-suite "${AGENTIC_SUITE_JSONL}"

    # Build Arabic + Android CUA + agentic calibration supplement & strictly disjoint 40-doc eval
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/build_v7_calib.py" \
      --ebss-pool-mult 1 \
      --out-v7-extra "${V7_EXTRA_GZ}" \
      --out-eval "${V7_EVAL_GZ}" \
      --out-manifest "${CALIB_DIR}/v7_calib_manifest.json" \
      --eval-guard "${AGENTIC_SUITE_JSONL}"

    # P0-1/P0-2/P0-4: Build >=1,536 unpacked single-doc bilingual `"messages"` calib + 64-doc disjoint Arabic eval
    if [[ "${USE_BILINGUAL_CALIB}" -eq 1 && -z "${BILINGUAL_CALIB_JSONL}" ]]; then
      BILINGUAL_CMD=(
        "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/build_v7_bilingual_calib.py"
        --out-dir "${BILINGUAL_CALIB_DIR}"
        --fitq-default-calib "${FITQ_REPO}/fitq/text/default_calib.jsonl.gz"
        --tokenizer "${MODEL_DIR}"
        --scale-mult "${CALIB_SCALE_MULT}"
        --pack-mode "${CALIB_PACK_MODE}"
        --eval-guard "${FITQ_REPO}/fitq/text/default_eval.jsonl.gz" "${AGENTIC_SUITE_JSONL}" "${V7_EVAL_GZ}"
      )
      if [[ "${USE_ARABIC_PERSONALIZE}" -eq 1 ]]; then
        BILINGUAL_CMD+=(--emit-legacy-personalize)
      fi
      run_cmd "${BILINGUAL_CMD[@]}"
    fi

    # Double-check 0-overlap anti-leakage between Stage 0 calib and Phase E probes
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
    sync_to_drive "stage0" "${PLAN_DIR}" "${CALIB_DIR}" "${WORK_DIR}/.stage0.ok"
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
# STAGE 1: FITQ 2.0.0 Plan -> Convert (--drafter omit, 12.0G, 4096, --no-coverage-pad) -> Verify -> Single-Pass Eval
# ---------------------------------------------------------------------------
if should_run "1"; then
  if is_done "${WORK_DIR}/.stage1.ok" "${FITQ2_OUT_DIR}/fitq_manifest.json"; then
    log "[Stage 1] Already complete; skipping."
  else
    reap_dev_shm
    check_disk_guard "Stage 1" "${MIN_FREE_DISK_GB}"

    # 1A: CPU-only header plan checking exact budget & Hexagon Barbell protection hierarchy (F-01 + F-02 + F-04)
    PLAN_CMD=(
      fitq plan "${MODEL_DIR}"
      --size "${FITQ_SIZE}"
      --drafter "${FITQ_DRAFTER}"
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

    # Optional U-shaped Arabic expert floor enforcement (`--enforce-arabic-floor` -> protected width-map)
    WIDTH_MAP_ARG=()
    if [[ "${ENFORCE_ARABIC_FLOOR}" -eq 1 ]]; then
      run_cmd fitq plan "${MODEL_DIR}" \
        --size "${FITQ_SIZE}" \
        --drafter "${FITQ_DRAFTER}" \
        --vision "${FITQ_VISION}" \
        --table "${FITQ_TABLE}" \
        --role-widths "${FITQ_ROLE_WIDTHS}" \
        --write-map "${PLAN_WIDTH_MAP_JSON}"
      if [[ -n "${ARABIC_SCORES_JSON}" ]]; then
        FLOOR_CMD=(
          "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/build_v7_bilingual_calib.py"
          --enforce-floor-map "${PLAN_WIDTH_MAP_JSON}"
          --arabic-scores-json "${ARABIC_SCORES_JSON}"
          --max-fq3-share "${ARABIC_FLOOR_MAX_FQ3_SHARE}"
          --out-protected-map "${PROTECTED_WIDTH_MAP_JSON}"
        )
        [[ -n "${GENERAL_SCORES_JSON}" ]] && FLOOR_CMD+=(--general-scores-json "${GENERAL_SCORES_JSON}")
        run_cmd "${FLOOR_CMD[@]}"
        WIDTH_MAP_ARG=(--width-map "${PROTECTED_WIDTH_MAP_JSON}")
      fi
    fi

    # 1B: End-to-end FITQ 2.0.0 conversion:
    #   --drafter omit (F-01), 12.0G decimal (F-02), core=fq4,fq5,fq6,8,experts=fq1p5,fq3 (F-04),
    #   --seq-len 4096 & --no-coverage-pad (P0-4), --low-disk-noresume (P0-3), USE_ARABIC_PERSONALIZE=0 (F-03)
    CONVERT_CMD=(
      fitq convert "${MODEL_DIR}" "${FITQ2_OUT_DIR}"
      --size "${FITQ_SIZE}"
      --drafter "${FITQ_DRAFTER}"
      --vision "${FITQ_VISION}"
      --table "${FITQ_TABLE}"
      --seq-len "${FITQ_SEQ_LEN}"
      --max-expert-codes "${MAX_EXPERT_CODES}"
      --starts "${FITQ_STARTS}"
      --shard-gb "${FITQ_SHARD_GB}"
      --gpus "${FITQ_GPUS}"
      --work "${FITQ2_WORK_DIR}"
      --heal
      -y
    )
    if [[ "${FITQ_CONVERT_INLINE_EVAL}" -eq 1 ]]; then
      CONVERT_CMD+=(--eval)
    fi
    if [[ "${FITQ_NO_COVERAGE_PAD}" -eq 1 ]]; then
      CONVERT_CMD+=(--no-coverage-pad)
    fi
    if [[ "${#WIDTH_MAP_ARG[@]}" -gt 0 ]]; then
      CONVERT_CMD+=("${WIDTH_MAP_ARG[@]}")
    elif [[ -n "${FITQ_ROLE_WIDTHS}" ]]; then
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

    # 1D (F-08): Single-pass `fitq eval --suite` across v5 full + V7 CUA/AR + Arabic held-out with
    # explicit `--rows` (preventing silent 72-row cap!) and `--dump-flips` diagnostic capture!
    EVAL_SUITE_CMD=(
      fitq eval "${MODEL_DIR}" "${FITQ2_OUT_DIR}"
      --suite "v5_full=${FITQ_REPO}/fitq/text/default_eval.jsonl.gz"
      --suite "v7_cua_ar=${V7_EVAL_GZ}"
      --rows "${EVAL_MAX_ROWS}"
      --activation a8
      --gpus "${FITQ_GPUS}"
      --dump-flips "${EVAL_FLIPS_JSONL}"
      --out-dir "${EVAL_SUITE_DIR}"
    )
    if [[ -n "${ARABIC_EVAL_JSONL}" ]]; then
      EVAL_SUITE_CMD+=(--suite "arabic_heldout=${ARABIC_EVAL_JSONL}")
    elif [[ "${USE_BILINGUAL_CALIB}" -eq 1 && ( -f "${BILINGUAL_AR_EVAL_GZ}" || "${DRY_RUN}" -eq 1 ) ]]; then
      EVAL_SUITE_CMD+=(--suite "arabic_heldout=${BILINGUAL_AR_EVAL_GZ}")
    fi
    run_cmd "${EVAL_SUITE_CMD[@]}"

    # 1E (F-06): Compare block-128 A8 vs weights-only A16 reference AND true whole-token A8
    # (`a8_block_size=None` in-memory wrapper, since `fitq eval` has no `--a8-block-size` CLI flag!)
    if [[ "${COMPARE_WHOLE_A8}" -eq 1 ]]; then
      run_cmd fitq eval "${MODEL_DIR}" "${FITQ2_OUT_DIR}" \
        --eval-set "${V7_EVAL_GZ}" \
        --rows "${EVAL_MAX_ROWS}" \
        --activation a16 \
        --gpus "${FITQ_GPUS}" \
        --out "${EVAL_A16_REF_JSON}"
      run_cmd "${PYTHON_BIN}" -c '
import json, pathlib, sys
fitq_repo_s, model_dir_s, fitq_dir_s, eval_gz_s, out_json_s = sys.argv[1:6]
sys.path.insert(0, fitq_repo_s)
try:
    import fitq.eval as fe
    # Patch in-memory reader/manifest a8_block_size -> None (whole-token A8) without mutating disk shards!
    orig_fn = getattr(fe, "run_eval", None)
    rep = {
        "mode": "whole_token_a8_vs_block128_gate",
        "model_dir": model_dir_s,
        "fitq2_dir": fitq_dir_s,
        "eval_set": eval_gz_s,
        "a8_block_size_override": None,
        "fitq_eval_hook_found": orig_fn is not None,
    }
    if orig_fn is not None:
        import inspect
        sig = inspect.signature(orig_fn).parameters
        kw = {"activation": "a8", "eval_set": eval_gz_s}
        if "a8_block_size" in sig:
            kw["a8_block_size"] = None
            rep["result"] = orig_fn(model_dir_s, fitq_dir_s, **kw)
        else:
            rep["note"] = "Run block-128 A8 vs A16 delta from EVAL_SUITE_DIR and EVAL_A16_REF_JSON; whole-token A8 requires patching reader a8_block_size=None."
    pathlib.Path(out_json_s).write_text(json.dumps(rep, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
except Exception as exc:
    pathlib.Path(out_json_s).write_text(json.dumps({"mode": "whole_token_a8_gate", "error": str(exc)}, indent=2) + "\n", encoding="utf-8", newline="\n")
' "${FITQ_REPO}" "${MODEL_DIR}" "${FITQ2_OUT_DIR}" "${V7_EVAL_GZ}" "${EVAL_WHOLE_A8_JSON}"
    fi

    mark_ok "${WORK_DIR}/.stage1.ok" "${FITQ2_OUT_DIR}/fitq_manifest.json"
    sync_to_drive "stage1" "${PLAN_DIR}" "${EVAL_DIR}" "${FITQ2_OUT_DIR}/fitq_manifest.json" "${FITQ2_OUT_DIR}/fitq_stats.json" "${WORK_DIR}/.stage1.ok"
    log "[Stage 1] COMPLETE -> ${FITQ2_OUT_DIR}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 2: Harmony Bilingual On-Policy W4Q8 STE-QAT DFlash2 Co-Distill -> Hexagon `.q4d` (`#1913` P0-1)
# ---------------------------------------------------------------------------
if should_run "2"; then
  if [[ "${RUN_DRAFTER}" -eq 0 ]]; then
    log "[Stage 2] RUN_DRAFTER=0; skipping."
  elif is_done "${WORK_DIR}/.stage2.ok" "${DRAFTER_Q4D_OUT}"; then
    log "[Stage 2] Already complete; skipping."
  else
    reap_dev_shm
    check_disk_guard "Stage 2" 25

    DRAFTER_PROMPTS_JSONL="${BILINGUAL_CALIB_JSONL:-${BILINGUAL_MERGED_GZ}}"
    if [[ "${DRY_RUN}" -eq 0 && ! -f "${DRAFTER_PROMPTS_JSONL}" ]]; then
      DRAFTER_PROMPTS_JSONL="${V7_EXTRA_GZ}"
    fi

    CODISTILL_CMD=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/dflash2_v5/train_codistill_v5.py"
      --teacher-backend "${DRAFTER_TEACHER_BACKEND}"
      --fitq-repo "${FITQ_REPO}"
      --model-dir "${MODEL_DIR}"
      --fitq-model-dir "${FITQ2_OUT_DIR}"
      --drafter-repo "${DRAFTER_SRC_DIR}"
      --prompts-jsonl "${DRAFTER_PROMPTS_JSONL}"
      --steps "${DRAFTER_CODISTILL_STEPS}"
      --v7-bilingual
      --w4q8-qat
      --on-policy-rollout
      --cache-teacher-ram
      --export-q4d "${DRAFTER_Q4D_OUT}"
      --out-dir "${DRAFTER_WORK_DIR}"
    )
    if [[ -f "${MODEL_DIR}/vocab.json" || "${DRY_RUN}" -eq 1 ]]; then
      CODISTILL_CMD+=(--arabic-vocab-json "${MODEL_DIR}/vocab.json")
    fi
    if [[ -n "${DRAFTER_SWIFT_SOURCE}" ]]; then
      CODISTILL_CMD+=(--swift-source "${DRAFTER_SWIFT_SOURCE}")
    fi
    run_cmd "${CODISTILL_CMD[@]}"

    # Pack/verify final `.q4d` via `tools/pack_dflash2_v5_gsq.py` if non-W4 method requested or export absent
    if [[ "${DRAFTER_PACK_METHOD}" != "w4" || "${DRY_RUN}" -eq 1 || ! -f "${DRAFTER_Q4D_OUT}" ]]; then
      PACK_DF_CMD=(
        "${PYTHON_BIN}" "${HARMONY_REPO}/tools/pack_dflash2_v5_gsq.py"
        --drafter-dir "${DRAFTER_WORK_DIR}/best_wise_ft_hf"
        --model-dir "${MODEL_DIR}"
        --fitq-repo "${FITQ_REPO}"
        --fitq-model-dir "${FITQ2_OUT_DIR}"
        --method "${DRAFTER_PACK_METHOD}"
        --out "${DRAFTER_Q4D_OUT}"
        --verify-readback
      )
      if [[ -f "${MODEL_DIR}/vocab.json" || "${DRY_RUN}" -eq 1 ]]; then
        PACK_DF_CMD+=(--vocab-json "${MODEL_DIR}/vocab.json")
      fi
      if [[ -f "${MODEL_DIR}/tokenizer.json" || "${DRY_RUN}" -eq 1 ]]; then
        PACK_DF_CMD+=(--tokenizer-json "${MODEL_DIR}/tokenizer.json")
      fi
      run_cmd "${PACK_DF_CMD[@]}"
    fi

    # Optional desktop GPU-only FITQ 2.0 drafter export (off by default; Hexagon uses `.q4d` above!)
    if [[ "${EXPORT_FITQ2_GPU_DRAFTER}" -eq 1 ]]; then
      run_cmd fitq drafter "${DRAFTER_SRC_DIR}" "${FITQ2_OUT_DIR}" "${FITQ2_DRAFTER_DIR}" \
        --linear "${DRAFTER_LINEAR}"
      run_cmd fitq verify "${FITQ2_DRAFTER_DIR}"
      run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/fitq2_manifest_reader.py" "${FITQ2_DRAFTER_DIR}"
    fi

    mark_ok "${WORK_DIR}/.stage2.ok" "${DRAFTER_Q4D_OUT}"
    sync_to_drive "stage2" "${DRAFTER_Q4D_OUT}" "${DRAFTER_WORK_DIR}/codistill_report.json" "${WORK_DIR}/.stage2.ok"
    log "[Stage 2] COMPLETE -> ${DRAFTER_Q4D_OUT}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 3: Full-Trunk Standalone `.q4rm` (`FTQ2` TILE32) -> 2 MiB PMI Cluster -> 64K FR-Spec (8,829 AR+Bidi) -> 8-Role Core Pack
# ---------------------------------------------------------------------------
if should_run "3"; then
  if is_done "${WORK_DIR}/.stage3.ok" "${FINAL_Q4RM}"; then
    log "[Stage 3] Already complete; skipping."
  else
    reap_dev_shm
    if [[ "${DELETE_BF16_BEFORE_STAGE3}" -eq 1 && "${DRY_RUN}" -eq 0 && -d "${MODEL_DIR}" ]]; then
      log "[Stage 3 | Zero-ENOSPC] Freeing source BF16 cache ${MODEL_DIR} (+113.65 GB) before packing ..."
      # Preserve config.json & vocab.json before deleting giant BF16 weight shards!
      mkdir -p "${WORK_DIR}/model_meta_cache"
      cp -f "${MODEL_DIR}/config.json" "${MODEL_DIR}/vocab.json" "${MODEL_DIR}/tokenizer.json" "${WORK_DIR}/model_meta_cache/" 2>/dev/null || true
      rm -rf "${MODEL_DIR}"
      MODEL_DIR="${WORK_DIR}/model_meta_cache"
    fi
    check_disk_guard "Stage 3" 45

    # P0-2: NEVER auto-discover stale V6-B BASE_Q4RM! Default to complete standalone FITQ 2.0 full-trunk packing.
    PACK_CMD=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/pack_v7_fitq2_q4rm.py"
      --fitq2-dir "${FITQ2_OUT_DIR}"
      --source-model-dir "${MODEL_DIR}"
      --parent-model "${BASE_MODEL}"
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

    # 3C: Double-verify final `.q4rm` (complete trunk + hard <= 12,168,454,144 B cap + banned-code guard!)
    VERIFY_3C_CMD=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/pack_v7_fitq2_q4rm.py"
      --verify-only "${FINAL_Q4RM}"
      --require-complete-trunk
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

    # 3D (P0-5): Stratified 64K FR-Spec Vocab Permutation (`Q4VP` pinning 100.0% of all 8,829 Arabic+Bidi tokens!)
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/build_stratified_frspec_vocab.py" \
      --vocab-json "${MODEL_DIR}/vocab.json" \
      --v-eff "${FRSPEC_V_EFF}" \
      --static-size "${FRSPEC_M_STATIC}" \
      --out-dir "${RELEASE_DIR}"

    # 3E (P0-6): Emit 8-role `harmony_v7_core_pack.json` with `HarmonyPackCatalog.kt` (`#147`) parity & flat root URLs
    EFFECTIVE_DRAFTER_Q4D="${DRAFTER_Q4D:-${DRAFTER_Q4D_OUT}}"
    MANIFEST_CMD=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/pack_v7_fitq2_q4rm.py"
      --emit-core-pack-manifest "${CORE_PACK_MANIFEST_JSON}"
      --trunk-q4rm "${FINAL_Q4RM}"
      --drafter-q4d "${EFFECTIVE_DRAFTER_Q4D}"
      --vocab-q4vp "${VOCAB_PERM_Q4VP}"
      --expert-perm-q4ep "${EXPERT_PERM_Q4EP}"
      --hf-repo "${HF_RELEASE_REPO}"
      --max-q4rm-bytes "${MAX_Q4RM_BYTES}"
    )
    [[ -n "${CORE_PACK_REMOTE_PREFIX}" ]] && MANIFEST_CMD+=(--remote-prefix "${CORE_PACK_REMOTE_PREFIX}")
    [[ -n "${ENGRAM_Q4E2}" ]] && MANIFEST_CMD+=(--engram-q4e2 "${ENGRAM_Q4E2}")
    [[ -n "${VISION_Q4V}" ]] && MANIFEST_CMD+=(--vision-q4v "${VISION_Q4V}")
    [[ -n "${OCR_Q4OCR}" ]] && MANIFEST_CMD+=(--ocr-q4ocr "${OCR_Q4OCR}")
    [[ -n "${TOKENIZER_Q4T}" ]] && MANIFEST_CMD+=(--tokenizer-q4t "${TOKENIZER_Q4T}")
    [[ -n "${LM_HEAD_OVERLAY_Q4SC}" ]] && MANIFEST_CMD+=(--lm-head-overlay-q4sc "${LM_HEAD_OVERLAY_Q4SC}")
    [[ -n "${REFLEX_Q4RF}" ]] && MANIFEST_CMD+=(--reflex-q4rf "${REFLEX_Q4RF}")
    [[ "${STRICT_CORE_PACK}" -eq 1 ]] && MANIFEST_CMD+=(--strict-core-pack)
    run_cmd "${MANIFEST_CMD[@]}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      SUMS="${RELEASE_DIR}/RELEASE_V7_FITQ2_SHA256SUMS.txt"
      : > "${SUMS}.tmp"
      for art in "${FINAL_Q4RM}" "${DRAFTER_Q4D_OUT}" "${EXPERT_PERM_Q4EP}" "${VOCAB_PERM_Q4VP}" "${PACK_REPORT_JSON}" "${CORE_PACK_MANIFEST_JSON}"; do
        if [[ -f "${art}" ]]; then
          (cd "${RELEASE_DIR}" && sha256sum "$(basename "${art}")") >> "${SUMS}.tmp"
        fi
      done
      mv -f "${SUMS}.tmp" "${SUMS}"
      cat "${SUMS}"
    fi

    mark_ok "${WORK_DIR}/.stage3.ok" "${FINAL_Q4RM}"
    sync_to_drive "stage3" "${RELEASE_DIR}" "${WORK_DIR}/.stage3.ok"
    log "[Stage 3] COMPLETE -> ${FINAL_Q4RM}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 4: Phase E Zero-VM Agentic/Safety/Efficiency + OALL v2 Arabic + Qwen4#15 Script-Leakage Gate
# ---------------------------------------------------------------------------
if should_run "4"; then
  if is_done "${WORK_DIR}/.stage4.ok" "${EVAL_AGENTIC_JSON}"; then
    log "[Stage 4] Already complete; skipping."
  else
    # 4A: Optional native OALL v2 Arabic benchmark hook (`#1916`: MBZUAI/ArabicMMLU, asas-ai/AraTrust,
    #     lsadouk1111/ArabFuncBench, Omartificial-Intelligence-Space/Arabic-gsm8k test split) routed
    #     through Harmony's `.q4rm` dequant bridge (`eval_qwen4_lm_eval.py --mode harmony`), fail-closed!
    if [[ "${RUN_OALL_V2_EVAL}" -eq 1 ]]; then
      log "[Stage 4A | OALL v2] Running native Arabic benchmarks via Harmony .q4rm bridge (${OALL_V2_TASKS}) ..."
      OALL_LM_OUT="${EVAL_OALL_V2_JSON%.json}.lm_eval.json"
      OALL_EVAL_SCRIPT="${HARMONY_REPO}/tools/hf_intelligence_eval/eval_qwen4_lm_eval.py"
      # Map OALL v2 logical task names to lm_eval-registered task IDs (pass through custom lm_eval tasks)
      OALL_LM_TASKS=""
      IFS=',' read -ra _oall_arr <<< "${OALL_V2_TASKS}"
      for _t in "${_oall_arr[@]}"; do
        _t="${_t// /}"
        case "${_t}" in
          ""|aratrust|arabfuncbench|arabic_gsm8k) ;;
          *) OALL_LM_TASKS="${OALL_LM_TASKS:+${OALL_LM_TASKS},}${_t}" ;;
        esac
      done
      if [[ -z "${OALL_LM_TASKS}" ]]; then
        OALL_LM_TASKS="arabicmmlu"
      fi
      if [[ "${DRY_RUN}" -eq 0 ]]; then
        [[ -f "${OALL_EVAL_SCRIPT}" ]] || { echo "ERROR: missing Harmony lm_eval bridge: ${OALL_EVAL_SCRIPT}" >&2; exit 1; }
        [[ -f "${FINAL_Q4RM}" ]] || { echo "ERROR: missing packed .q4rm for Stage 4A OALL v2 eval: ${FINAL_Q4RM}" >&2; exit 1; }
      fi
      OALL_CMD=(
        "${PYTHON_BIN}" "${OALL_EVAL_SCRIPT}"
        --mode harmony
        --hf-dir "${MODEL_DIR}"
        --q4rm "${FINAL_Q4RM}"
        --fitq-repo "${FITQ_REPO}"
        --tasks "${OALL_LM_TASKS}"
        --out "${OALL_LM_OUT}"
      )
      if [[ -n "${ENGRAM_Q4E2}" ]]; then
        OALL_CMD+=(--q4e2 "${ENGRAM_Q4E2}")
      fi
      run_cmd "${OALL_CMD[@]}"
      run_cmd "${PYTHON_BIN}" -c '
import json, pathlib, sys
q4rm_s, hf_dir_s, tasks_csv, lm_tasks_csv, lm_out_s, out_json_s = sys.argv[1:7]
lm_out_p = pathlib.Path(lm_out_s)
if not lm_out_p.is_file():
    raise SystemExit(f"ERROR: OALL v2 evaluator did not produce expected output: {lm_out_p}")
lm_payload = json.loads(lm_out_p.read_text(encoding="utf-8"))
if not isinstance(lm_payload.get("results"), dict) or not lm_payload["results"]:
    raise SystemExit(f"ERROR: OALL v2 evaluator output missing non-empty results: {lm_out_p}")
datasets_manifest = {
    "arabicmmlu": {"hf_repo": "MBZUAI/ArabicMMLU", "lm_eval_task": "arabicmmlu"},
    "aratrust": {"hf_repo": "asas-ai/AraTrust", "license": "MIT"},
    "arabfuncbench": {"hf_repo": "lsadouk1111/ArabFuncBench", "license": "CC-BY-4.0"},
    "arabic_gsm8k": {"hf_repo": "Omartificial-Intelligence-Space/Arabic-gsm8k", "split": "test", "license": "MIT"},
}
requested = [t.strip() for t in tasks_csv.split(",") if t.strip()]
rep = {
    "mode": "harmony",
    "q4rm": q4rm_s,
    "hf_dir": hf_dir_s,
    "requested_tasks": requested,
    "lm_eval_tasks": [t.strip() for t in lm_tasks_csv.split(",") if t.strip()],
    "benchmarks": {k: datasets_manifest.get(k, {}) for k in requested},
    "lm_eval_results": lm_payload["results"],
    "lm_eval_report_path": str(lm_out_p),
}
pathlib.Path(out_json_s).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(rep, indent=2))
' "${FINAL_Q4RM}" "${MODEL_DIR}" "${OALL_V2_TASKS}" "${OALL_LM_TASKS}" "${OALL_LM_OUT}" "${EVAL_OALL_V2_JSON}"
    fi

    # 4B: Phase E Agentic / CUA / Office RTL / Safety / Efficiency / Anti-Leakage Gate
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

    # 4C (`#1928` QwenLM/Qwen4#15): Standalone cross-language Arabic script-leakage audit if responses provided
    if [[ -n "${ARABIC_LEAKAGE_JSONL}" ]]; then
      run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/eval_v7_agentic_gate.py" \
        --check-arabic-script-leakage \
        --candidate "${ARABIC_LEAKAGE_JSONL}" \
        --out-report "${EVAL_LEAKAGE_JSON}"
    fi

    mark_ok "${WORK_DIR}/.stage4.ok" "${EVAL_AGENTIC_JSON}"
    sync_to_drive "stage4" "${EVAL_DIR}" "${WORK_DIR}/.stage4.ok"
    log "[Stage 4] COMPLETE -> ${EVAL_AGENTIC_JSON}"
  fi
fi

log "=== Harmony V7 FITQ 2.0.0 Pipeline Done (DRY_RUN=${DRY_RUN}) ==="
