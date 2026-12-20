#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
#
# hw_quant/v6/run_v6b_a100_master.sh
# ==================================
# Crash-proof, auto-resumable end-to-end Colab A100-80GB / H100 master driver for
# Harmony V6-B (`Qwen4-35B-A3B`, <= 12,168,454,144 B 100%-RAM trunk on 16 GB phones).
#
# Dual-Repo Upstream Strategy (code-verified against live Dec 2026 upstream HEADs):
#   - `FITQ_MAIN_REPO` (`Morrowmake/fitq@main >= 6d336d29`):
#       Stages 1A/1B/2A (`fitq.text.ingest`, `fitq.convert.hout`, `fitq.budget.auto_sensitivity`,
#       `fitq.convert`, `fitq.verify`, `fitq.eval`).
#       Omits `--single-node` so all 28 non-L0/L1 `linear_attn.out_proj` (`ssm_out`)
#       natively receive `rot_in=128` (commuting with 128-col GDN V-head order, 0 fallbacks!),
#       uses `--segment auto`, `--expert-source copy`, `--no-stitch`, `--no-coverage-pad`,
#       and includes `7ebb1fd3` (FP64 PSD VRAM fix) & `794c838a` (`PROT_READ` fix).
#   - `FITQ_AC_REPO` (`radbrad86/fitq@feat/v104-work`, `c913cf2e`):
#       Stage 0B (`fitq.text.calib_build` EBSS concave-log MoE set-cover) and
#       Stage 2B (`AlphaCentauri` `tail-focus` with `--head-freq-damp --head-soft-min-count 1
#       --head-min-count 8 --eval-preset full`).
#
# Stages (all idempotent via SHA-256 `.ok` markers; resume any stage with `--only <id>`):
#   0  : Preflight GPU/disk, install deps (`fla`, `causal-conv1d`, `xgrammar`), clone repos,
#        download BF16 Qwen4 + Swift, build 512x4096 permissive candidate pool + held-out
#        Arabic MSA/Saudi eval, run `fitq.text.calib_build` EBSS -> 256x4096 (0/256 starved!).
#   1a : `fitq.text.ingest` (if needed) + `fitq.convert.hout --segment auto` +
#        `fitq.budget.auto_sensitivity --sensitivity-mode 2pt-fp32` + `plan_v6b_width_map.py`.
#   1b : `fitq.convert --bits 2 --low-disk` with `auto_width_map_v6b_fitq.json` (`105` native
#        `FTQ1-t4` dense, `--moe-cover-n 4096`, `--expert-source copy`) + `fitq.verify`.
#   2a : Full held-out `fitq.eval` on BOTH `default_eval.jsonl.gz` (`--preset full`)
#        AND `v6b_arabic_eval.jsonl.gz` -> `eval_v6b_base.json` & `eval_v6b_base_arabic.json`.
#   2b : `AlphaCentauri` `tail-focus` multilingual/factual/creative distill (`--head-soft-min-count 1
#        --head-min-count 8 --eval-after --eval-preset full`) + post-AC Arabic eval.
#   3  : Export native `FTQ1-t4` dense + 40L experts -> merge -> `P12B` lossless repack ->
#        Stage 3B `repack_v5a_to_v6e.py` (`233` `hc_*`/`shared_exp` -> `W4_G64+FWHT64`,
#        drop `61.1 MiB` `W1_SIGN`, enforce `<= 12,168,454,144 B` hard cap, double-verify!) ->
#        `swift_attn_overlay_v6b.q4sc` -> co-distilled `dflash2_harmony_v6b_ac_swift_w4q8.q4d`.
#
# Usage:
#   bash run_v6b_a100_master.sh                  # run all stages (auto-resumes via .ok)
#   bash run_v6b_a100_master.sh --only 1a        # run one stage (0|1a|1b|2a|2b|3|all)
#   bash run_v6b_a100_master.sh --force          # ignore .ok markers and re-run
#   bash run_v6b_a100_master.sh --dry-run        # print resolved commands only

set -euo pipefail

# ---------------------------------------------------------------------------
# Configurable Colab Paths & Knobs
# ---------------------------------------------------------------------------
PYTHON_BIN="${PYTHON_BIN:-python3}"
WORK_DIR="${WORK_DIR:-/content/v6b}"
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
MTP_FITQ="${MTP_FITQ:-}"

# Hard 16 GB phone 100%-RAM container ceiling (matches shipped V5-A exact byte cap!)
MAX_Q4RM_BYTES="${MAX_Q4RM_BYTES:-12168454144}"
PROFILE_LABEL="${PROFILE_LABEL:-Q4-RM11-FITQ-V6B-AC}"
PIN_BUDGET_GIB="${PIN_BUDGET_GIB:-8.0}"

# Stage 0 / 1 knobs
CALIB_ROWS="${CALIB_ROWS:-256}"
POOL_ROWS="${POOL_ROWS:-256}"
SEQ_LEN="${SEQ_LEN:-4096}"
MOE_COVER_N="${MOE_COVER_N:-4096}"
SENS_MAX_ROWS="${SENS_MAX_ROWS:-64}"
SENS_ROUTE_ROWS="${SENS_ROUTE_ROWS:-auto}"
SENS_MAX_HOST_RAM="${SENS_MAX_HOST_RAM:-110G}"
SENS_MAX_TOKENS="${SENS_MAX_TOKENS:-1024}"
DOMAIN_ALPHAS="${DOMAIN_ALPHAS:-multilingual=1.35,chat=1.20}"
FREQ_POWER="${FREQ_POWER:-0.85}"
TAIL_SHARE_FLOOR="${TAIL_SHARE_FLOOR:-0.02}"
DROP_W1_SIGN="${DROP_W1_SIGN:-1}"
INSTALL_DEPS="${INSTALL_DEPS:-1}"

# Stage 2B AlphaCentauri knobs (code-verified against radbrad86/fitq@c913cf2e)
AC_TRAIN_4K="${AC_TRAIN_4K:-256}"
AC_VAL_4K="${AC_VAL_4K:-32}"
AC_TRAIN_LONG="${AC_TRAIN_LONG:-16}"
AC_VAL_LONG="${AC_VAL_LONG:-4}"
AC_HEAD_SOFT_MIN="${AC_HEAD_SOFT_MIN:-1}"
AC_HEAD_MIN_COUNT="${AC_HEAD_MIN_COUNT:-8}"

# Stage 3D DFlash2 co-distill knobs
CODISTILL_STEPS="${CODISTILL_STEPS:-400}"
CODISTILL_GRAD_ACCUM="${CODISTILL_GRAD_ACCUM:-8}"
CODISTILL_SEQS_PER_SWEEP="${CODISTILL_SEQS_PER_SWEEP:-16}"
CODISTILL_SWIFT_RATIO="${CODISTILL_SWIFT_RATIO:-0.40}"
RUN_DFLASH2="${RUN_DFLASH2:-1}"
RUN_SWIFT="${RUN_SWIFT:-1}"
KEEP_INTERMEDIATES="${KEEP_INTERMEDIATES:-0}"

# CLI Flags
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
      sed -n '4,42p' "$0"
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
# Helpers & Derived Paths
# ---------------------------------------------------------------------------
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

log() {
  printf '[v6b-master %s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

die() {
  printf '[v6b-master ERROR] %s\n' "$*" >&2
  exit 1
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

CALIB_DIR="${WORK_DIR}/calib"
CAND_POOL_GZ="${CALIB_DIR}/v6b_candidates_512x4096.jsonl.gz"
ARABIC_EVAL_GZ="${CALIB_DIR}/v6b_arabic_eval.jsonl.gz"
EBSS_PACKED_DIR="${CALIB_DIR}/ebss_packed_256x4096"
PACKED_256_DIR="${CALIB_DIR}/packed_256x4096"
CALIB_256_GZ="${CALIB_DIR}/v6b_calib_256x4096.jsonl.gz"

HOUT_DIR="${WORK_DIR}/hout_256x4096"
SENS_DIR="${WORK_DIR}/sensitivity_256x4096"
PLAN_DIR="${WORK_DIR}/plan_v6b"
FITQ_WIDTH_MAP="${PLAN_DIR}/auto_width_map_v6b_fitq.json"
REPACK_MAP="${PLAN_DIR}/v6b_dense_repack_map.json"
PLAN_REPORT="${PLAN_DIR}/v6b_plan_report.json"

FITQ_BASE_DIR="${WORK_DIR}/fitq_model_v6b_base"
FITQ_AC_DIR="${WORK_DIR}/fitq_model_v6b_ac"
EVAL_DIR="${WORK_DIR}/eval"
EVAL_BASE_JSON="${EVAL_DIR}/eval_v6b_base.json"
EVAL_BASE_AR_JSON="${EVAL_DIR}/eval_v6b_base_arabic.json"
EVAL_AC_JSON="${EVAL_DIR}/eval_v6b_ac.json"
EVAL_AC_AR_JSON="${EVAL_DIR}/eval_v6b_ac_arabic.json"

SIDECARS_DIR="${WORK_DIR}/sidecars_v6b"
LAYERS_PT_DIR="${WORK_DIR}/layers_pt_v6b"
RELEASE_DIR="${WORK_DIR}/release_v6b"
RAW_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V6B_raw.q4rm"
P12_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V6B_p12_pre_repack.q4rm"
FINAL_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm"
SWIFT_Q4SC="${RELEASE_DIR}/swift_attn_overlay_v6b.q4sc"
DFLASH2_Q4D="${RELEASE_DIR}/dflash2_harmony_v6b_ac_swift_w4q8.q4d"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${CALIB_DIR}" "${PLAN_DIR}" "${EVAL_DIR}" "${SIDECARS_DIR}" "${LAYERS_PT_DIR}" "${RELEASE_DIR}"
fi

log "=== Harmony V6-B Colab A100/H100 Master Pipeline ==="
log "  WORK_DIR       = ${WORK_DIR}"
log "  HARMONY_REPO   = ${HARMONY_REPO}"
log "  FITQ_MAIN_REPO = ${FITQ_MAIN_REPO} (Stage 1/2A: native rot_in=128 on ssm_out!)"
log "  FITQ_AC_REPO   = ${FITQ_AC_REPO} (Stage 0B EBSS + Stage 2B AlphaCentauri)"
log "  MAX_Q4RM_BYTES = ${MAX_Q4RM_BYTES} (hard 12.17 GB 100%-RAM cap)"
log "  ONLY_STEP      = ${ONLY_STEP} | FORCE=${FORCE_RUN} | DRY_RUN=${DRY_RUN}"

# ---------------------------------------------------------------------------
# STAGE 0: Preflight, Deps, Dual FITQ Clone, BF16 Download, 512x4096 -> EBSS 256x4096
# ---------------------------------------------------------------------------
if should_run "0"; then
  if is_done "${WORK_DIR}/.stage0.ok" "${CALIB_256_GZ}"; then
    log "[Stage 0] Already complete; skipping."
  else
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
      fi
      df -h "${WORK_DIR}" /dev/shm || true
      # Reap any stale /dev/shm fitq segments from prior crashed Colab runs
      rm -f /dev/shm/fitq_* /dev/shm/psm_* 2>/dev/null || true
    fi

    if [[ "${INSTALL_DEPS}" -eq 1 ]]; then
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

    # Download Qwen4-35B-A3B BF16 if not already staged
    if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
      run_cmd "${PYTHON_BIN}" -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_ID}', local_dir='${MODEL_DIR}')"
    fi
    if [[ "${RUN_SWIFT}" -eq 1 && ! -f "${SWIFT_SOURCE}/config.json" ]]; then
      run_cmd "${PYTHON_BIN}" -c "from huggingface_hub import snapshot_download; snapshot_download('${SWIFT_ID}', local_dir='${SWIFT_SOURCE}')"
    fi

    # Build 512x4096 permissive candidate pool + strictly disjoint 32-doc Arabic MSA/Saudi eval!
    DEFAULT_CALIB_GZ="${FITQ_MAIN_REPO}/fitq/text/default_calib.jsonl.gz"
    DEFAULT_EVAL_GZ="${FITQ_MAIN_REPO}/fitq/text/default_eval.jsonl.gz"

    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v6/build_v6b_calib.py" \
      --out-calib "${CAND_POOL_GZ}" \
      --out-arabic-eval "${ARABIC_EVAL_GZ}" \
      --out-manifest "${CALIB_DIR}/v6b_calib_manifest.json" \
      --fitq-default-calib "${DEFAULT_CALIB_GZ}" \
      --fitq-default-eval "${DEFAULT_EVAL_GZ}" \
      --tokenizer "${MODEL_DIR}" \
      --min-tokens 4200 \
      --ebss-pool-mult 2

    # Run router-guided EBSS concave-log coverage selection (`radbrad86/fitq` `calib_build.py`) -> 0/256 starved!
    run_cmd env PYTHONPATH="${FITQ_AC_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.text.calib_build \
      --model "${MODEL_DIR}" \
      --out "${EBSS_PACKED_DIR}" \
      --candidates "${CAND_POOL_GZ}" \
      --eval-guard "${DEFAULT_EVAL_GZ}" \
      --base-rows "${CALIB_ROWS}" \
      --pool-rows "${POOL_ROWS}" \
      --seq-len "${SEQ_LEN}" \
      --cover-n "${MOE_COVER_N}" \
      --tau 512.0 \
      --lambda-dom 10.0 \
      --no-stitch \
      --trust-remote-code

    # Also build direct 256x4096 JSONL.GZ (for AlphaCentauri --corpus & ingest fallback)
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v6/build_v6b_calib.py" \
      --out-calib "${CALIB_256_GZ}" \
      --out-arabic-eval "${ARABIC_EVAL_GZ}" \
      --out-manifest "${CALIB_DIR}/v6b_calib_256_manifest.json" \
      --fitq-default-calib "${DEFAULT_CALIB_GZ}" \
      --fitq-default-eval "${DEFAULT_EVAL_GZ}" \
      --tokenizer "${MODEL_DIR}" \
      --min-tokens 4200 \
      --ebss-pool-mult 1

    mark_ok "${WORK_DIR}/.stage0.ok" "${CALIB_256_GZ}"
    log "[Stage 0] COMPLETE."
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 1A: Pack/Ingest + H_out (`fitq.convert.hout`) + `auto_sensitivity` + V6-B Plan
# ---------------------------------------------------------------------------
if should_run "1a"; then
  if is_done "${WORK_DIR}/.stage1a.ok" "${FITQ_WIDTH_MAP}"; then
    log "[Stage 1A] Already complete; skipping."
  else
    PACKED_TEXT_DIR="${PACKED_256_DIR}"
    if [[ -d "${EBSS_PACKED_DIR}" && -f "${EBSS_PACKED_DIR}/tokens.pt" ]]; then
      PACKED_TEXT_DIR="${EBSS_PACKED_DIR}"
      log "[Stage 1A] Reusing EBSS-balanced packed dir ${PACKED_TEXT_DIR}"
    else
      log "[Stage 1A] Packing ${CALIB_256_GZ} via fitq.text.ingest -> ${PACKED_256_DIR} ..."
      run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.text.ingest \
        --specs "${CALIB_256_GZ}" \
        --model "${MODEL_DIR}" \
        --out "${PACKED_256_DIR}" \
        --rows "${CALIB_ROWS}" \
        --extra-coverage-rows "${POOL_ROWS}" \
        --seq-len "${SEQ_LEN}" \
        --pack-mode single-doc \
        --no-stitch \
        --no-coverage-pad \
        --trust-remote-code
    fi

    if [[ "${FORCE_RUN}" -eq 0 && -f "${HOUT_DIR}/manifest.json" ]]; then
      log "[Stage 1A] Reusing existing H_out (${HOUT_DIR}/manifest.json); skipping fitq.convert.hout."
    else
      log "[Stage 1A] Computing 256x4096 H_out (--segment auto) ..."
      run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.convert.hout \
        --model "${MODEL_DIR}" \
        --text "${PACKED_TEXT_DIR}" \
        --rows "${CALIB_ROWS}" \
        --row-len "${SEQ_LEN}" \
        --segment auto \
        --expert-source copy \
        --out "${HOUT_DIR}"
    fi

    # Omit --single-node so 28x ssm_out sensitivity matches native rot_in=128 conversion!
    # Bound --max-rows (64) and --max-host-ram (110G) to stay OOM-proof on 167 GiB Colab HIGHMEM.
    if [[ "${FORCE_RUN}" -eq 0 && -f "${SENS_DIR}/sensitivity.json" ]]; then
      log "[Stage 1A] Reusing existing sensitivity (${SENS_DIR}/sensitivity.json); skipping auto_sensitivity."
    else
      log "[Stage 1A] Computing 2pt-fp32 sensitivity (max_rows=${SENS_MAX_ROWS}, route_rows=${SENS_ROUTE_ROWS}, max_host_ram=${SENS_MAX_HOST_RAM}) ..."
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

    DROP_FLAG="--drop-w1-sign"
    if [[ "${DROP_W1_SIGN}" -eq 0 ]]; then
      DROP_FLAG="--keep-w1-sign"
    fi

    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v6/plan_v6b_width_map.py" \
      --sensitivity "${SENS_DIR}/sensitivity.json" \
      --out-fitq-map "${FITQ_WIDTH_MAP}" \
      --out-repack-map "${REPACK_MAP}" \
      --out-report "${PLAN_REPORT}" \
      --domain-alphas "${DOMAIN_ALPHAS}" \
      --freq-power "${FREQ_POWER}" \
      --tail-share-floor "${TAIL_SHARE_FLOOR}" \
      "${DROP_FLAG}"

    mark_ok "${WORK_DIR}/.stage1a.ok" "${FITQ_WIDTH_MAP}"
    log "[Stage 1A] COMPLETE -> ${FITQ_WIDTH_MAP}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 1B: FITQ Conversion (Morrowmake/fitq@main, NO --single-node -> rot_in=128!)
# ---------------------------------------------------------------------------
if should_run "1b"; then
  if is_done "${WORK_DIR}/.stage1b.ok" "${FITQ_BASE_DIR}/config.json"; then
    log "[Stage 1B] Already complete; skipping."
  else
    log "[Stage 1B] Running Morrowmake/fitq@main conversion with V6-B width map (native rot_in=128 on ssm_out!) ..."
    CONVERT_TEXT_ARG="${PACKED_256_DIR}"
    CONVERT_EXTRA=()
    if [[ -d "${EBSS_PACKED_DIR}" && -f "${EBSS_PACKED_DIR}/tokens.pt" ]]; then
      CONVERT_TEXT_ARG="${EBSS_PACKED_DIR}"
      CONVERT_EXTRA+=(--coverage "${EBSS_PACKED_DIR}")
    elif [[ -d "${PACKED_256_DIR}" && -f "${PACKED_256_DIR}/coverage.pt" ]]; then
      CONVERT_EXTRA+=(--coverage "${PACKED_256_DIR}")
    fi

    # IMPORTANT: Do NOT pass --single-node so 28x linear_attn.out_proj natively use rot_in=128!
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

    # Verify payloads + write model.fitq.sha256 (positional target arg in fitq.verify)
    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.verify \
      "${FITQ_BASE_DIR}" --write-sha256

    mark_ok "${WORK_DIR}/.stage1b.ok" "${FITQ_BASE_DIR}/config.json"
    log "[Stage 1B] COMPLETE -> ${FITQ_BASE_DIR}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 2A: Full Held-Out Base Eval (`default_eval` --preset full + `v6b_arabic_eval`)
# ---------------------------------------------------------------------------
if should_run "2a"; then
  if is_done "${WORK_DIR}/.stage2a.ok" "${EVAL_BASE_JSON}"; then
    log "[Stage 2A] Already complete; skipping."
  else
    log "[Stage 2A] Evaluating V6-B base on default_eval (--preset full) + v6b_arabic_eval ..."
    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.eval \
      --orig "${MODEL_DIR}" \
      --quant "${FITQ_BASE_DIR}" \
      --preset full \
      --activation a8 \
      --dtype bf16 \
      --kl-mask auto \
      --trust-remote-code \
      --out "${EVAL_BASE_JSON}"

    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.eval \
      --orig "${MODEL_DIR}" \
      --quant "${FITQ_BASE_DIR}" \
      --text "${ARABIC_EVAL_GZ}" \
      --activation a8 \
      --dtype bf16 \
      --kl-mask auto \
      --trust-remote-code \
      --dump-flips "${EVAL_DIR}/flips_v6b_base_arabic.jsonl" \
      --out "${EVAL_BASE_AR_JSON}"

    mark_ok "${WORK_DIR}/.stage2a.ok" "${EVAL_BASE_JSON}"
    log "[Stage 2A] COMPLETE -> ${EVAL_BASE_JSON} & ${EVAL_BASE_AR_JSON}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 2B: AlphaCentauri `tail-focus` Multilingual/Factual/Creative Distill
# ---------------------------------------------------------------------------
if should_run "2b"; then
  if is_done "${WORK_DIR}/.stage2b.ok" "${FITQ_AC_DIR}/promotion_report.json"; then
    log "[Stage 2B] Already complete; skipping."
  else
    log "[Stage 2B] Running AlphaCentauri tail-focus (--head-soft-min-count ${AC_HEAD_SOFT_MIN} --head-min-count ${AC_HEAD_MIN_COUNT}) ..."
    run_cmd env PYTHONPATH="${FITQ_AC_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.distill \
      --orig "${MODEL_DIR}" \
      --quant-in "${FITQ_BASE_DIR}" \
      --quant-out "${FITQ_AC_DIR}" \
      --recipe tail-focus \
      --corpus "${CALIB_256_GZ}" \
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
      --baseline-eval "${EVAL_BASE_JSON}" \
      --promote-out "${FITQ_AC_DIR}/promotion_report.json"

    # Held-out Arabic MSA + Saudi/Gulf post-AC eval
    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m fitq.eval \
      --orig "${MODEL_DIR}" \
      --quant "${FITQ_AC_DIR}" \
      --text "${ARABIC_EVAL_GZ}" \
      --activation a8 \
      --dtype bf16 \
      --kl-mask auto \
      --trust-remote-code \
      --dump-flips "${EVAL_DIR}/flips_v6b_ac_arabic.jsonl" \
      --out "${EVAL_AC_AR_JSON}"

    mark_ok "${WORK_DIR}/.stage2b.ok" "${FITQ_AC_DIR}/promotion_report.json"
    log "[Stage 2B] COMPLETE -> ${FITQ_AC_DIR}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 3: Export -> Merge -> P12B -> Stage-3B W4_G64 Demote -> Swift -> DFlash2
# ---------------------------------------------------------------------------
if should_run "3"; then
  if is_done "${WORK_DIR}/.stage3.ok" "${FINAL_Q4RM}"; then
    log "[Stage 3] Already complete; skipping."
  else
    if [[ -z "${BASE_Q4RM}" ]]; then
      for cand in \
        "${WORK_DIR}/qwen4_rm11_A_iq_v2.q4rm" \
        "/content/v5a/qwen4_rm11_A_iq_v2.q4rm" \
        "/content/v4_v104/qwen4_rm11_A_iq_v2.q4rm" \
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

    # Stage 3A: Export all 105 native FTQ1-t4 dense mats + W6 lm_head + BF16 PLE/router + 40L experts
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v4/export_ac_dense_sidecars.py" \
      --fitq-model "${FITQ_AC_DIR}" \
      --fitq-repo "${FITQ_MAIN_REPO}" \
      --out-dir "${SIDECARS_DIR}" \
      --dense-policy v4-hybrid \
      --native-fitq-t4-dense \
      --extract-experts-dir "${LAYERS_PT_DIR}"

    # Merge + lossless P12B repack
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
      --report-json "${RELEASE_DIR}/p12_repack_report_v6b.json"

    # Stage 3B: Demote the 233 low-sensitivity hc_* & shared_exp tensors -> W4_G64+FWHT64 & drop W1_SIGN!
    DROP_FLAG="--drop-w1-sign"
    if [[ "${DROP_W1_SIGN}" -eq 0 ]]; then
      DROP_FLAG="--keep-w1-sign"
    fi
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v6/repack_v5a_to_v6e.py" \
      --in-q4rm "${P12_Q4RM}" \
      --out-q4rm "${FINAL_Q4RM}" \
      --width-map "${REPACK_MAP}" \
      "${DROP_FLAG}" \
      --device cuda

    # Independent double-verification + hard 12,168,454,144 B (12.17 GB) container ceiling gate!
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v4/merge_v4_fitq_q4rm.py" \
      --verify-only "${FINAL_Q4RM}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      FINAL_SZ="$(stat -c%s "${FINAL_Q4RM}")"
      log "[Stage 3B] Final V6-B .q4rm size = ${FINAL_SZ} B (hard cap = ${MAX_Q4RM_BYTES} B)"
      if [[ "${FINAL_SZ}" -gt "${MAX_Q4RM_BYTES}" ]]; then
        die "Final V6-B .q4rm (${FINAL_SZ} B) exceeds 16 GB phone cap (${MAX_Q4RM_BYTES} B)!"
      fi
      if [[ "${KEEP_INTERMEDIATES}" -eq 0 ]]; then
        rm -f "${RAW_Q4RM}" "${P12_Q4RM}"
      fi
    fi

    # Stage 3C: Swift attention overlay matching all 130 V6-B trunk slots (105 FTQ1-t4 + W6/Q8!)
    if [[ "${RUN_SWIFT}" -eq 1 ]]; then
      run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v5/build_swift_v5a_overlay.py" \
        --input "${SWIFT_SOURCE}" \
        --target-q4rm "${FINAL_Q4RM}" \
        --out "${SWIFT_Q4SC}" \
        --vhead-order auto \
        --min-cos 0.50 \
        --diff-report "${RELEASE_DIR}/swift_attn_diff_report_v6b.json" \
        --fitq-repo "${FITQ_MAIN_REPO}" \
        --device auto
      run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v5/build_swift_v5a_overlay.py" \
        --verify-only "${SWIFT_Q4SC}" "${FINAL_Q4RM}"
    fi

    # Stage 3D: Co-distilled Base+Swift DFlash2 drafter aligned to V6-B trunk!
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
        --out-dir "${RELEASE_DIR}/dflash2_codistill_v6b" \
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
      SUMS="${RELEASE_DIR}/RELEASE_V6B_SHA256SUMS.txt"
      : > "${SUMS}.tmp"
      for art in "${FINAL_Q4RM}" "${SWIFT_Q4SC}" "${SWIFT_Q4SC}.json" "${DFLASH2_Q4D}"; do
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

log "=== Harmony V6-B Pipeline Done (DRY_RUN=${DRY_RUN}) ==="
