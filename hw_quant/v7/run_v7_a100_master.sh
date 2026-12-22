#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
#
# hw_quant/v7/run_v7_a100_master.sh
# =================================
# Crash-proof, auto-resumable end-to-end A100-80GB / H100 High-RAM master orchestrator
# for Harmony V7 (`Qwen4-35B-A3B`, <= 12,168,454,144 B 100%-RAM trunk on 16 GB phones).
#
# Incorporates every operational lesson from live V6-B A100 runs:
#   - Verifies `ninja` before CUDA extension builds (`flash-linear-attention`/`causal-conv1d`)
#   - Reaps stale `/dev/shm/fitq_*` & `/dev/shm/psm_*` segments on start & exit trap
#   - Checks free disk space before heavy stages & cleans `hout` immediately AFTER `fitq.verify`
#   - Uses `--save-every 8 --resume` on Degrade-One KL probe & SHA-256 `.ok` markers per stage
#   - Zero hardcoded secrets, usernames, private IPs, or host-specific local paths
#
# Stages (all idempotent via `.ok` markers; run any stage with `--only <id>`):
#   0  : Preflight GPU/RAM/disk/`ninja`/`/dev/shm`, clone FITQ repos, download BF16 Qwen4,
#        run `build_v7_calib.py` (320x4096 / 640 EBSS pool + disjoint 40-doc eval) + EBSS.
#   1a : `fitq.convert.hout` + `fitq.budget.auto_sensitivity` +
#        `probe_degrade_one_kl.py --save-every 8 --resume` (llama.cpp#33794) +
#        `plan_v7_width_map.py` (hard protection pins, zero Q1_0, <= 12,168,454,144 B cap).
#   1b : `fitq.convert --bits 2 --low-disk` (native `rot_in=128` on `ssm_out`) +
#        `fitq.verify --write-sha256` + safe `hout` cleanup after verified checksum.
#   2a : `recalibrate_router_norms_v7.py` (fitq#41 +0 B post-quant router + shared-gate +
#        1D-norm recalibration with 2.5x CUA/Arabic focal KL) + held-out base evals.
#   2b : `AlphaCentauri` `tail-focus` distill + post-AC held-out evals (`default_eval` + `v7_eval`).
#   3  : Export -> Merge -> `P12B` lossless repack -> Stage-3B `W4_G64+FWHT64` repack ->
#        `cluster_v7_experts.py` (offline Window-8 PMI tiered Fiedler 2 MiB 0-ULP `.q4rm`) ->
#        `build_stratified_frspec_vocab.py` (64K `Q4VP` pinning 100% of 8,826 Arabic tokens) ->
#        Swift overlay + DFlash2 co-distill -> hard cap check + SHA-256 manifest.
#
# Usage:
#   bash run_v7_a100_master.sh                  # run all stages (auto-resumes via .ok)
#   bash run_v7_a100_master.sh --only 1a        # run one stage (0|1a|1b|2a|2b|3|all)
#   bash run_v7_a100_master.sh --force          # ignore .ok markers and re-run
#   bash run_v7_a100_master.sh --dry-run        # print resolved commands only

set -euo pipefail

# ---------------------------------------------------------------------------
# Configurable Paths & Knobs (override via env; 0 hardcoded personal paths)
# ---------------------------------------------------------------------------
PYTHON_BIN="${PYTHON_BIN:-python3}"
WORK_DIR="${WORK_DIR:-/content/v7}"
HARMONY_REPO="${HARMONY_REPO:-/content/harmony-hexagon-v81}"
FITQ_MAIN_REPO="${FITQ_MAIN_REPO:-/content/fitq-main}"
FITQ_AC_REPO="${FITQ_AC_REPO:-/content/fitq-ac}"

FITQ_MAIN_URL="${FITQ_MAIN_URL:-https://github.com/Morrowmake/fitq.git}"
FITQ_MAIN_REF="${FITQ_MAIN_REF:-main}"
FITQ_AC_URL="${FITQ_AC_URL:-https://github.com/radbrad86/fitq.git}"
FITQ_AC_REF="${FITQ_AC_REF:-feat/v104-work}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B}"
MODEL_DIR="${MODEL_DIR:-/content/hf_cache/qwen4}"
SWIFT_ID="${SWIFT_ID:-ukisai/Swift-Qwen4-35B-A3B}"
SWIFT_SOURCE="${SWIFT_SOURCE:-/content/hf_cache/Swift-Qwen4-35B-A3B}"
DRAFTER_REPO="${DRAFTER_REPO:-OceanZ/Qwen4-35B-A3B-DFlash2}"
BASE_Q4RM="${BASE_Q4RM:-}"
FLOOR_WIDTH_MAP="${FLOOR_WIDTH_MAP:-}"
MTP_FITQ="${MTP_FITQ:-}"

# Hard 16 GB phone 100%-RAM container ceiling & disk safety threshold
MAX_Q4RM_BYTES="${MAX_Q4RM_BYTES:-12168454144}"
MIN_FREE_DISK_GB="${MIN_FREE_DISK_GB:-45}"
PROFILE_LABEL="${PROFILE_LABEL:-Q4-RM11-FITQ-V7-AC}"
PIN_BUDGET_GIB="${PIN_BUDGET_GIB:-8.0}"

# Stage 0 / 1 knobs
CALIB_ROWS="${CALIB_ROWS:-320}"
POOL_ROWS="${POOL_ROWS:-320}"
SEQ_LEN="${SEQ_LEN:-4096}"
MOE_COVER_N="${MOE_COVER_N:-4096}"
SENS_MAX_ROWS="${SENS_MAX_ROWS:-64}"
SENS_ROUTE_ROWS="${SENS_ROUTE_ROWS:-auto}"
SENS_MAX_HOST_RAM="${SENS_MAX_HOST_RAM:-110G}"
SENS_MAX_TOKENS="${SENS_MAX_TOKENS:-1024}"
PROBE_SAVE_EVERY="${PROBE_SAVE_EVERY:-8}"
PROBE_DOCS_PER_DOMAIN="${PROBE_DOCS_PER_DOMAIN:-6}"
PROBE_SEQ_LEN="${PROBE_SEQ_LEN:-512}"
DOMAIN_ALPHAS="${DOMAIN_ALPHAS:-multilingual=1.35,cua=1.25,chat=1.20,agentic=1.15}"
FREQ_POWER="${FREQ_POWER:-0.85}"
MAX_T5_DENSE="${MAX_T5_DENSE:-11}"
TAIL_SHARE_FLOOR="${TAIL_SHARE_FLOOR:-0.02}"
DROP_W1_SIGN="${DROP_W1_SIGN:-1}"
INSTALL_DEPS="${INSTALL_DEPS:-1}"

# Stage 2A +0 B router & 1D-norm recalibration knobs
RECAL_STEPS="${RECAL_STEPS:-120}"
RECAL_LR_MAX="${RECAL_LR_MAX:-3e-4}"
RECAL_LR_MIN="${RECAL_LR_MIN:-1e-5}"
RECAL_FOCAL_WEIGHT="${RECAL_FOCAL_WEIGHT:-2.5}"
RECAL_SEQ_LEN="${RECAL_SEQ_LEN:-1024}"
RECAL_MAX_DOCS="${RECAL_MAX_DOCS:-64}"
RECAL_GRAD_ACCUM="${RECAL_GRAD_ACCUM:-4}"

# Stage 2B AlphaCentauri knobs
AC_TRAIN_4K="${AC_TRAIN_4K:-320}"
AC_VAL_4K="${AC_VAL_4K:-32}"
AC_TRAIN_LONG="${AC_TRAIN_LONG:-16}"
AC_VAL_LONG="${AC_VAL_LONG:-4}"
AC_HEAD_SOFT_MIN="${AC_HEAD_SOFT_MIN:-1}"
AC_HEAD_MIN_COUNT="${AC_HEAD_MIN_COUNT:-8}"

# Stage 3 knobs (PMI expert clustering, 64K FR-Spec vocab, Swift, DFlash2)
FRSPEC_V_EFF="${FRSPEC_V_EFF:-65536}"
FRSPEC_M_STATIC="${FRSPEC_M_STATIC:-60000}"
CODISTILL_STEPS="${CODISTILL_STEPS:-400}"
CODISTILL_GRAD_ACCUM="${CODISTILL_GRAD_ACCUM:-8}"
CODISTILL_SEQS_PER_SWEEP="${CODISTILL_SEQS_PER_SWEEP:-16}"
CODISTILL_SWIFT_RATIO="${CODISTILL_SWIFT_RATIO:-0.40}"
RUN_SWIFT="${RUN_SWIFT:-1}"
RUN_DFLASH2="${RUN_DFLASH2:-1}"
KEEP_INTERMEDIATES="${KEEP_INTERMEDIATES:-0}"

# CLI flags
ONLY_STEP="all"
FORCE_RUN=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only)
      [[ $# -ge 2 ]] || { echo "ERROR: --only requires 0|1a|1b|2a|2b|3|all" >&2; exit 2; }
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
    -h|--help)
      sed -n '4,36p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "${ONLY_STEP}" in
  all|0|1a|1b|2a|2b|3) ;;
  *)
    echo "ERROR: Invalid --only value '${ONLY_STEP}' (expected 0|1a|1b|2a|2b|3|all)" >&2
    exit 2
    ;;
esac

# ---------------------------------------------------------------------------
# Helpers, /dev/shm Cleanup Trap & Disk/RAM Safety Guards
# ---------------------------------------------------------------------------
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

log() {
  printf '[v7-master %s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

die() {
  printf '[v7-master ERROR] %s\n' "$*" >&2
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
V7_EXTRA_POOL_GZ="${CALIB_DIR}/v7_extra_128x4096.jsonl.gz"
V7_CAND_POOL_GZ="${CALIB_DIR}/v7_candidates_640x4096.jsonl.gz"
V7_CALIB_320_GZ="${CALIB_DIR}/v7_calib_320x4096.jsonl.gz"
V7_EVAL_GZ="${CALIB_DIR}/v7_eval_40.jsonl.gz"
EBSS_PACKED_DIR="${CALIB_DIR}/ebss_packed_320x4096"
PACKED_320_DIR="${CALIB_DIR}/packed_320x4096"

HOUT_DIR="${WORK_DIR}/hout_320x4096"
SENS_DIR="${WORK_DIR}/sensitivity_320x4096"
PROBE_JSON="${SENS_DIR}/degrade_one_kl_v7.json"
MERGED_SENS_JSON="${SENS_DIR}/sensitivity_v7_merged.json"

PLAN_DIR="${WORK_DIR}/plan_v7"
FITQ_WIDTH_MAP="${PLAN_DIR}/auto_width_map_v7_fitq.json"
REPACK_MAP="${PLAN_DIR}/v7_dense_repack_map.json"
PLAN_REPORT="${PLAN_DIR}/v7_plan_report.json"

FITQ_BASE_DIR="${WORK_DIR}/fitq_model_v7_base"
FITQ_RECAL_DIR="${WORK_DIR}/fitq_model_v7_recal"
FITQ_AC_DIR="${WORK_DIR}/fitq_model_v7_ac"

EVAL_DIR="${WORK_DIR}/eval"
EVAL_RECAL_JSON="${EVAL_DIR}/eval_v7_recal.json"
EVAL_RECAL_V7_JSON="${EVAL_DIR}/eval_v7_recal_cua_ar.json"
EVAL_AC_JSON="${EVAL_DIR}/eval_v7_ac.json"
EVAL_AC_V7_JSON="${EVAL_DIR}/eval_v7_ac_cua_ar.json"

SIDECARS_DIR="${WORK_DIR}/sidecars_v7"
LAYERS_PT_DIR="${WORK_DIR}/layers_pt_v7"
RELEASE_DIR="${WORK_DIR}/release_v7"
RAW_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V7_raw.q4rm"
P12_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V7_p12.q4rm"
REPACKED_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V7_repacked.q4rm"
FINAL_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V7_fitq_pmi_ac.q4rm"
EXPERT_PERM_Q4EP="${RELEASE_DIR}/v7_expert_perm.q4ep"
VOCAB_PERM_Q4VP="${RELEASE_DIR}/v7_frspec_vocab_64k.q4vp"
SWIFT_Q4SC="${RELEASE_DIR}/swift_attn_overlay_v7.q4sc"
DFLASH2_Q4D="${RELEASE_DIR}/dflash2_harmony_v7_ac_swift_w4q8.q4d"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${CALIB_DIR}" "${SENS_DIR}" "${PLAN_DIR}" "${EVAL_DIR}" "${SIDECARS_DIR}" "${LAYERS_PT_DIR}" "${RELEASE_DIR}"
fi

log "=== Harmony V7 A100/H100 Master Pipeline ==="
log "  WORK_DIR       = ${WORK_DIR}"
log "  HARMONY_REPO   = ${HARMONY_REPO}"
log "  MAX_Q4RM_BYTES = ${MAX_Q4RM_BYTES} (hard 12.17 GB 100%-RAM cap)"
log "  ONLY_STEP      = ${ONLY_STEP} | FORCE=${FORCE_RUN} | DRY_RUN=${DRY_RUN}"

# ---------------------------------------------------------------------------
# STAGE 0: Preflight (`ninja`, `/dev/shm`, disk), Repos, BF16 Model & V7 Calib
# ---------------------------------------------------------------------------
if should_run "0"; then
  if is_done "${WORK_DIR}/.stage0.ok" "${V7_EVAL_GZ}"; then
    log "[Stage 0] Already complete; skipping."
  else
    reap_dev_shm
    check_disk_guard "Stage 0" "${MIN_FREE_DISK_GB}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
      fi
      df -h "${WORK_DIR}" /dev/shm || true
    fi

    # Critical V6-B lesson: guarantee `ninja` is installed before flash-linear-attention / CUDA builds
    if [[ "${INSTALL_DEPS}" -eq 1 ]]; then
      if ! command -v ninja >/dev/null 2>&1; then
        log "[Stage 0] Installing ninja for fast CUDA extension compilation ..."
        run_cmd "${PYTHON_BIN}" -m pip install -q ninja
      fi
      run_cmd "${PYTHON_BIN}" -m pip install -q --upgrade pip datasets huggingface_hub safetensors transformers accelerate
      run_cmd "${PYTHON_BIN}" -m pip install -q flash-linear-attention causal-conv1d xgrammar || \
        log "[Stage 0 WARN] Optional fla/causal-conv1d/xgrammar wheel install skipped; continuing with PyTorch kernels."
    fi

    if [[ ! -d "${FITQ_MAIN_REPO}/.git" ]]; then
      run_cmd git clone --depth 1 --branch "${FITQ_MAIN_REF}" "${FITQ_MAIN_URL}" "${FITQ_MAIN_REPO}"
    fi
    if [[ ! -d "${FITQ_AC_REPO}/.git" ]]; then
      run_cmd git clone --depth 1 --branch "${FITQ_AC_REF}" "${FITQ_AC_URL}" "${FITQ_AC_REPO}"
    fi

    if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
      run_cmd "${PYTHON_BIN}" -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_ID}', local_dir='${MODEL_DIR}')"
    fi
    if [[ "${RUN_SWIFT}" -eq 1 && ! -f "${SWIFT_SOURCE}/config.json" ]]; then
      run_cmd "${PYTHON_BIN}" -c "from huggingface_hub import snapshot_download; snapshot_download('${SWIFT_ID}', local_dir='${SWIFT_SOURCE}')"
    fi

    DEFAULT_CALIB_GZ="${FITQ_MAIN_REPO}/fitq/text/default_calib.jsonl.gz"
    DEFAULT_EVAL_GZ="${FITQ_MAIN_REPO}/fitq/text/default_eval.jsonl.gz"

    # Build V7 640-doc EBSS candidate pool (512 V6-B base + 128 V7 CUA/AR/Agentic) & disjoint 40-doc eval
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/build_v7_calib.py" \
      --ebss-pool-mult 2 \
      --out-v7-extra "${V7_EXTRA_POOL_GZ}" \
      --out-eval "${V7_EVAL_GZ}" \
      --out-manifest "${CALIB_DIR}/v7_calib_manifest.json" \
      --v6b-calib "${CALIB_DIR}/v6b_candidates_512x4096.jsonl.gz" \
      --out-merged-calib "${V7_CAND_POOL_GZ}"

    # Run router-guided EBSS concave-log coverage selection -> 320x4096 balanced calibration
    if [[ -f "${V7_CAND_POOL_GZ}" || "${DRY_RUN}" -eq 1 ]]; then
      run_cmd env PYTHONPATH="${FITQ_AC_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.text.calib_build \
        --model "${MODEL_DIR}" \
        --out "${EBSS_PACKED_DIR}" \
        --candidates "${V7_CAND_POOL_GZ}" \
        --eval-guard "${DEFAULT_EVAL_GZ}" \
        --base-rows "${CALIB_ROWS}" \
        --pool-rows "${POOL_ROWS}" \
        --seq-len "${SEQ_LEN}" \
        --cover-n "${MOE_COVER_N}" \
        --tau 512.0 \
        --lambda-dom 10.0 \
        --no-stitch \
        --trust-remote-code
    fi

    # Build 1x 320-row JSONL.GZ fallback for AlphaCentauri & recalibration
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/build_v7_calib.py" \
      --ebss-pool-mult 1 \
      --out-v7-extra "${CALIB_DIR}/v7_extra_64x4096.jsonl.gz" \
      --out-eval "${V7_EVAL_GZ}" \
      --out-manifest "${CALIB_DIR}/v7_calib_1x_manifest.json" \
      --out-merged-calib "${V7_CALIB_320_GZ}"

    mark_ok "${WORK_DIR}/.stage0.ok" "${V7_EVAL_GZ}"
    log "[Stage 0] COMPLETE."
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 1A: H_out + auto_sensitivity + Degrade-One Delta-KL Probe + V7 Width Map
# ---------------------------------------------------------------------------
if should_run "1a"; then
  if is_done "${WORK_DIR}/.stage1a.ok" "${FITQ_WIDTH_MAP}"; then
    log "[Stage 1A] Already complete; skipping."
  else
    reap_dev_shm
    check_disk_guard "Stage 1A" "${MIN_FREE_DISK_GB}"

    PACKED_TEXT_DIR="${PACKED_320_DIR}"
    if [[ -d "${EBSS_PACKED_DIR}" && -f "${EBSS_PACKED_DIR}/tokens.pt" ]]; then
      PACKED_TEXT_DIR="${EBSS_PACKED_DIR}"
    else
      run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.text.ingest \
        --specs "${V7_CALIB_320_GZ}" \
        --model "${MODEL_DIR}" \
        --out "${PACKED_320_DIR}" \
        --rows "${CALIB_ROWS}" \
        --extra-coverage-rows "${POOL_ROWS}" \
        --seq-len "${SEQ_LEN}" \
        --pack-mode single-doc \
        --no-stitch \
        --no-coverage-pad \
        --trust-remote-code
    fi

    if [[ "${FORCE_RUN}" -eq 0 && -f "${HOUT_DIR}/manifest.json" ]]; then
      log "[Stage 1A] Reusing existing H_out (${HOUT_DIR}/manifest.json)."
    else
      run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.convert.hout \
        --model "${MODEL_DIR}" \
        --text "${PACKED_TEXT_DIR}" \
        --rows "${CALIB_ROWS}" \
        --row-len "${SEQ_LEN}" \
        --segment auto \
        --expert-source copy \
        --out "${HOUT_DIR}"
    fi

    if [[ "${FORCE_RUN}" -eq 0 && -f "${SENS_DIR}/sensitivity.json" ]]; then
      log "[Stage 1A] Reusing existing sensitivity (${SENS_DIR}/sensitivity.json)."
    else
      run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.budget.auto_sensitivity \
        --model "${MODEL_DIR}" \
        --text "${PACKED_TEXT_DIR}" \
        --out "${SENS_DIR}" \
        --max-rows "${SENS_MAX_ROWS}" \
        --route-rows "${SENS_ROUTE_ROWS}" \
        --max-host-ram "${SENS_MAX_HOST_RAM}" \
        --max-tokens "${SENS_MAX_TOKENS}" \
        --sensitivity-mode 2pt-fp32 \
        --expert-source copy
    fi

    # Stage 1A-2: 2-stage Degrade-One Delta-KL probe with atomic --save-every 8 --resume!
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/probe_degrade_one_kl.py" \
      --model "${MODEL_DIR}" \
      --calib "${V7_CALIB_320_GZ}" \
      --base-sensitivity "${SENS_DIR}/sensitivity.json" \
      --out "${PROBE_JSON}" \
      --out-merged-sensitivity "${MERGED_SENS_JSON}" \
      --max-docs-per-domain "${PROBE_DOCS_PER_DOMAIN}" \
      --seq-len "${PROBE_SEQ_LEN}" \
      --save-every "${PROBE_SAVE_EVERY}" \
      --resume

    # Stage 1A-3: Plan Harmony V7 width map (2-stage Degrade-One + Colla-Q p=0.85 MCKP + hard pins)
    DROP_FLAG="--drop-w1-sign"
    if [[ "${DROP_W1_SIGN}" -eq 0 ]]; then
      DROP_FLAG="--keep-w1-sign"
    fi
    PLAN_ARGS=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/plan_v7_width_map.py"
      --sensitivity "${MERGED_SENS_JSON}"
      --out-fitq-map "${FITQ_WIDTH_MAP}"
      --out-repack-map "${REPACK_MAP}"
      --out-report "${PLAN_REPORT}"
      --domain-alphas "${DOMAIN_ALPHAS}"
      --freq-power "${FREQ_POWER}"
      --max-t5-dense "${MAX_T5_DENSE}"
      --tail-share-floor "${TAIL_SHARE_FLOOR}"
      --max-q4rm-bytes "${MAX_Q4RM_BYTES}"
      "${DROP_FLAG}"
    )
    if [[ -n "${FLOOR_WIDTH_MAP}" && -f "${FLOOR_WIDTH_MAP}" ]]; then
      PLAN_ARGS+=(--floor-width-map "${FLOOR_WIDTH_MAP}")
    fi
    run_cmd "${PLAN_ARGS[@]}"

    mark_ok "${WORK_DIR}/.stage1a.ok" "${FITQ_WIDTH_MAP}"
    log "[Stage 1A] COMPLETE -> ${FITQ_WIDTH_MAP}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 1B: FITQ Conversion + fitq.verify + Immediate `hout` Cleanup
# ---------------------------------------------------------------------------
if should_run "1b"; then
  if is_done "${WORK_DIR}/.stage1b.ok" "${FITQ_BASE_DIR}/config.json"; then
    log "[Stage 1B] Already complete; skipping."
  else
    reap_dev_shm
    check_disk_guard "Stage 1B" "${MIN_FREE_DISK_GB}"

    CONVERT_TEXT_ARG="${PACKED_320_DIR}"
    CONVERT_EXTRA=()
    if [[ -d "${EBSS_PACKED_DIR}" && -f "${EBSS_PACKED_DIR}/tokens.pt" ]]; then
      CONVERT_TEXT_ARG="${EBSS_PACKED_DIR}"
      CONVERT_EXTRA+=(--coverage "${EBSS_PACKED_DIR}")
    elif [[ -d "${PACKED_320_DIR}" && -f "${PACKED_320_DIR}/coverage.pt" ]]; then
      CONVERT_EXTRA+=(--coverage "${PACKED_320_DIR}")
    fi

    # Omit --single-node so 28x linear_attn.out_proj natively use rot_in=128!
    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.convert \
      --model "${MODEL_DIR}" \
      --out "${FITQ_BASE_DIR}" \
      --bits 2 \
      --low-disk \
      --text "${CONVERT_TEXT_ARG}" \
      "${CONVERT_EXTRA[@]}" \
      --hout "${HOUT_DIR}" \
      --width-map "${FITQ_WIDTH_MAP}" \
      --calib-n "${CALIB_ROWS}" \
      --row-len "${SEQ_LEN}" \
      --moe-cover-n "${MOE_COVER_N}" \
      --rot-in-max 512 \
      --rot-out-max 128 \
      --allow-split-groups \
      --allow-lowbit \
      --expert-source copy

    # Verify converted payloads & write SHA-256 BEFORE reclaiming hout disk space!
    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.verify \
      "${FITQ_BASE_DIR}" --write-sha256

    # Critical V6-B lesson: reclaim ~60+ GiB H_out directory immediately after fitq.verify succeeds!
    if [[ "${DRY_RUN}" -eq 0 && "${KEEP_INTERMEDIATES}" -eq 0 && -d "${HOUT_DIR}" ]]; then
      log "[Stage 1B] fitq.verify PASSED; reclaiming ${HOUT_DIR} to preserve Colab SSD headroom."
      rm -rf "${HOUT_DIR}"
    fi

    mark_ok "${WORK_DIR}/.stage1b.ok" "${FITQ_BASE_DIR}/config.json"
    log "[Stage 1B] COMPLETE -> ${FITQ_BASE_DIR}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 2A: +0 B Post-Quant Router & 1D-Norm Focal KL Recalibration + Base Eval
# ---------------------------------------------------------------------------
if should_run "2a"; then
  if is_done "${WORK_DIR}/.stage2a.ok" "${EVAL_RECAL_JSON}"; then
    log "[Stage 2A] Already complete; skipping."
  else
    reap_dev_shm
    check_disk_guard "Stage 2A" 30

    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/recalibrate_router_norms_v7.py" \
      --orig "${MODEL_DIR}" \
      --quant-in "${FITQ_BASE_DIR}" \
      --quant-out "${FITQ_RECAL_DIR}" \
      --calib "${V7_CALIB_320_GZ}" \
      --fitq-repo "${FITQ_MAIN_REPO}" \
      --out-deltas "${FITQ_RECAL_DIR}/router_norm_deltas_v7.safetensors" \
      --out-report "${FITQ_RECAL_DIR}/router_norm_recalib_report_v7.json" \
      --steps "${RECAL_STEPS}" \
      --lr-max "${RECAL_LR_MAX}" \
      --lr-min "${RECAL_LR_MIN}" \
      --focal-weight "${RECAL_FOCAL_WEIGHT}" \
      --seq-len "${RECAL_SEQ_LEN}" \
      --max-docs "${RECAL_MAX_DOCS}" \
      --grad-accum "${RECAL_GRAD_ACCUM}"

    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.eval \
      --orig "${MODEL_DIR}" \
      --quant "${FITQ_RECAL_DIR}" \
      --preset full \
      --activation a8 \
      --dtype bf16 \
      --kl-mask auto \
      --trust-remote-code \
      --out "${EVAL_RECAL_JSON}"

    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.eval \
      --orig "${MODEL_DIR}" \
      --quant "${FITQ_RECAL_DIR}" \
      --text "${V7_EVAL_GZ}" \
      --activation a8 \
      --dtype bf16 \
      --kl-mask auto \
      --trust-remote-code \
      --dump-flips "${EVAL_DIR}/flips_v7_recal_cua_ar.jsonl" \
      --out "${EVAL_RECAL_V7_JSON}"

    mark_ok "${WORK_DIR}/.stage2a.ok" "${EVAL_RECAL_JSON}"
    log "[Stage 2A] COMPLETE -> ${FITQ_RECAL_DIR}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 2B: AlphaCentauri `tail-focus` Multilingual/CUA/Agentic Distill
# ---------------------------------------------------------------------------
if should_run "2b"; then
  if is_done "${WORK_DIR}/.stage2b.ok" "${FITQ_AC_DIR}/promotion_report.json"; then
    log "[Stage 2B] Already complete; skipping."
  else
    reap_dev_shm
    check_disk_guard "Stage 2B" 30

    run_cmd env PYTHONPATH="${FITQ_AC_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.distill \
      --orig "${MODEL_DIR}" \
      --quant-in "${FITQ_RECAL_DIR}" \
      --quant-out "${FITQ_AC_DIR}" \
      --recipe tail-focus \
      --corpus "${V7_CALIB_320_GZ}" \
      --train-4k "${AC_TRAIN_4K}" \
      --val-4k "${AC_VAL_4K}" \
      --train-long "${AC_TRAIN_LONG}" \
      --val-long "${AC_VAL_LONG}" \
      --seq-4k "${SEQ_LEN}" \
      --head-freq-damp \
      --head-soft-min-count "${AC_HEAD_SOFT_MIN}" \
      --head-min-count "${AC_HEAD_MIN_COUNT}" \
      --margin-weight 0.10 \
      --kl-focal-beta 2.5 \
      --router-kl-weight 0.03 \
      --router-margin-weight 0.02 \
      --mine-hard-rows \
      --hard-top-frac 0.30 \
      --hard-oversample 2 \
      --guard-rev-kl \
      --guard-flips \
      --max-flip-regress 0 \
      --select-metric composite \
      --swa-top-k 3 \
      --eval-after \
      --eval-preset full \
      --baseline-eval "${EVAL_RECAL_JSON}" \
      --promote-out "${FITQ_AC_DIR}/promotion_report.json"

    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.eval \
      --orig "${MODEL_DIR}" \
      --quant "${FITQ_AC_DIR}" \
      --text "${V7_EVAL_GZ}" \
      --activation a8 \
      --dtype bf16 \
      --kl-mask auto \
      --trust-remote-code \
      --dump-flips "${EVAL_DIR}/flips_v7_ac_cua_ar.jsonl" \
      --out "${EVAL_AC_V7_JSON}"

    mark_ok "${WORK_DIR}/.stage2b.ok" "${FITQ_AC_DIR}/promotion_report.json"
    log "[Stage 2B] COMPLETE -> ${FITQ_AC_DIR}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 3: Export -> Merge -> P12B -> W4_G64 -> PMI 2 MiB Cluster -> 64K Q4VP -> Swift -> DFlash2
# ---------------------------------------------------------------------------
if should_run "3"; then
  if is_done "${WORK_DIR}/.stage3.ok" "${FINAL_Q4RM}"; then
    log "[Stage 3] Already complete; skipping."
  else
    reap_dev_shm
    check_disk_guard "Stage 3" 40

    if [[ -z "${BASE_Q4RM}" ]]; then
      for cand in \
        "${WORK_DIR}/qwen4_rm11_A_iq_v2.q4rm" \
        "/content/v6b/qwen4_rm11_A_iq_v2.q4rm" \
        "/content/v5a/qwen4_rm11_A_iq_v2.q4rm" \
        "${HARMONY_REPO}/hw_quant/out_v2/qwen4_rm11_A_iq_v2.q4rm"; do
        if [[ -f "${cand}" ]]; then
          BASE_Q4RM="${cand}"
          break
        fi
      done
    fi
    if [[ "${DRY_RUN}" -eq 0 && ( -z "${BASE_Q4RM}" || ! -f "${BASE_Q4RM}" ) ]]; then
      die "BASE_Q4RM not found; set BASE_Q4RM=/path/to/qwen4_rm11_A_iq_v2.q4rm"
    fi

    # 3A: Export native FTQ1-t4 dense + W6 lm_head + recalibrated BF16 routers/norms + 40L experts
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v4/export_ac_dense_sidecars.py" \
      --fitq-model "${FITQ_AC_DIR}" \
      --fitq-repo "${FITQ_MAIN_REPO}" \
      --out-dir "${SIDECARS_DIR}" \
      --dense-policy v4-hybrid \
      --native-fitq-t4-dense \
      --extract-experts-dir "${LAYERS_PT_DIR}"

    # 3B: Merge + lossless P12B repack
    MERGE_ARGS=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v4/merge_v4_fitq_q4rm.py"
      --base "${BASE_Q4RM:-/content/qwen4_rm11_A_iq_v2.q4rm}"
      --v4-dir "${LAYERS_PT_DIR}"
      --dense-sidecar "${SIDECARS_DIR}/ac_dense_all.q4sc"
      --lm-head-sidecar "${SIDECARS_DIR}/lm_head_w6_g64.q4sc"
      --profile-label "${PROFILE_LABEL}"
      --pin-budget-gib "${PIN_BUDGET_GIB}"
      --out "${RAW_Q4RM}"
      --verify
    )
    if [[ -n "${MTP_FITQ}" && -f "${MTP_FITQ}" ]]; then
      MERGE_ARGS+=(--mtp-fitq "${MTP_FITQ}")
    fi
    run_cmd "${MERGE_ARGS[@]}"

    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/tools/pack_p12_q4rm.py" \
      --in "${RAW_Q4RM}" \
      --out "${P12_Q4RM}" \
      --verify-bitexact \
      --report-json "${RELEASE_DIR}/p12_repack_report_v7.json"

    DROP_FLAG="--drop-w1-sign"
    if [[ "${DROP_W1_SIGN}" -eq 0 ]]; then
      DROP_FLAG="--keep-w1-sign"
    fi
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v6/repack_v5a_to_v6e.py" \
      --in-q4rm "${P12_Q4RM}" \
      --out-q4rm "${REPACKED_Q4RM}" \
      --width-map "${REPACK_MAP}" \
      "${DROP_FLAG}" \
      --device cuda

    # 3C: Offline Window-8 PMI Tiered Fiedler 2 MiB Page-Aligned 0-ULP Expert Clustering!
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/cluster_v7_experts.py" \
      --sensitivity "${MERGED_SENS_JSON}" \
      --in-q4rm "${REPACKED_Q4RM}" \
      --out-q4rm "${FINAL_Q4RM}" \
      --out-perm "${EXPERT_PERM_Q4EP}" \
      --out-report "${RELEASE_DIR}/v7_expert_cluster_report.json"

    # Double-verify final .q4rm & enforce hard <= 12,168,454,144 B (12.17 GB) cap!
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v4/merge_v4_fitq_q4rm.py" \
      --verify-only "${FINAL_Q4RM}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      FINAL_SZ="$(stat -c%s "${FINAL_Q4RM}")"
      log "[Stage 3C] Final V7 .q4rm size = ${FINAL_SZ} B (hard cap = ${MAX_Q4RM_BYTES} B)"
      if [[ "${FINAL_SZ}" -gt "${MAX_Q4RM_BYTES}" ]]; then
        die "Final V7 .q4rm (${FINAL_SZ} B) exceeds 16 GB phone cap (${MAX_Q4RM_BYTES} B)!"
      fi
      if [[ "${KEEP_INTERMEDIATES}" -eq 0 ]]; then
        rm -f "${RAW_Q4RM}" "${P12_Q4RM}" "${REPACKED_Q4RM}"
      fi
    fi

    # 3D: Stratified 64K FR-Spec Vocab Permutation (`Q4VP` pinning 100.0% of all 8,826 Arabic tokens!)
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v7/build_stratified_frspec_vocab.py" \
      --vocab-json "${MODEL_DIR}/vocab.json" \
      --v-eff "${FRSPEC_V_EFF}" \
      --m-static "${FRSPEC_M_STATIC}" \
      --out-q4vp "${VOCAB_PERM_Q4VP}" \
      --out-report "${RELEASE_DIR}/v7_frspec_vocab_report.json"

    # 3E: Optional Swift attention overlay + DFlash2 co-distilled drafter
    if [[ "${RUN_SWIFT}" -eq 1 ]]; then
      run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v5/build_swift_v5a_overlay.py" \
        --input "${SWIFT_SOURCE}" \
        --target-q4rm "${FINAL_Q4RM}" \
        --out "${SWIFT_Q4SC}" \
        --vhead-order auto \
        --min-cos 0.50 \
        --diff-report "${RELEASE_DIR}/swift_attn_diff_report_v7.json" \
        --fitq-repo "${FITQ_MAIN_REPO}" \
        --device auto
      run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v5/build_swift_v5a_overlay.py" \
        --verify-only "${SWIFT_Q4SC}" "${FINAL_Q4RM}"
    fi

    if [[ "${RUN_DFLASH2}" -eq 1 ]]; then
      SWIFT_TEACHER="${SWIFT_SOURCE}"
      if [[ -f "${SWIFT_Q4SC}" ]]; then
        SWIFT_TEACHER="${SWIFT_Q4SC}"
      fi
      run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/dflash2_v5/train_codistill_v5.py" \
        --teacher-backend fitq \
        --fitq-repo "${FITQ_MAIN_REPO}" \
        --model-dir "${MODEL_DIR}" \
        --fitq-model-dir "${FITQ_AC_DIR}" \
        --swift-source "${SWIFT_TEACHER}" \
        --drafter-repo "${DRAFTER_REPO}" \
        --out-dir "${RELEASE_DIR}/dflash2_codistill_v7" \
        --steps "${CODISTILL_STEPS}" \
        --grad-accum "${CODISTILL_GRAD_ACCUM}" \
        --seqs-per-sweep "${CODISTILL_SEQS_PER_SWEEP}" \
        --swift-ratio "${CODISTILL_SWIFT_RATIO}" \
        --seq-len 1024 \
        --amp-dtype bf16 \
        --teacher-hx-device auto \
        --lm-chunk-tokens 256 \
        --dpace-gamma 2.5 \
        --rkl-weight 0.25 \
        --rkl-clip 5.0 \
        --opd-error-frac 0.70 \
        --grad-checkpoint \
        --eval-every 50 \
        --save-every 100 \
        --export-q4d "${DFLASH2_Q4D}"
    fi

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      SUMS="${RELEASE_DIR}/RELEASE_V7_SHA256SUMS.txt"
      : > "${SUMS}.tmp"
      for art in "${FINAL_Q4RM}" "${EXPERT_PERM_Q4EP}" "${VOCAB_PERM_Q4VP}" "${SWIFT_Q4SC}" "${SWIFT_Q4SC}.json" "${DFLASH2_Q4D}"; do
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

log "=== Harmony V7 Pipeline Done (DRY_RUN=${DRY_RUN}) ==="
