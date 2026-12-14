#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
#
# hw_quant/v5/run_v5a_post_stage3_colab.sh
# ========================================
# Resumable, idempotent Colab A100-80GB post-Stage-3 V5-A Release Pipeline.
# Upload to `/content/v5a/run_v5a_post_stage3.sh` and run after Stage 3
# (`export_ac_dense_sidecars.py --native-fitq-t4-dense --extract-experts-dir`)
# completes:
#
#   Step 4A: Merge & P12-repack `Qwen4-35B-A3B-Harmony-V5A_fitq_10g_ac.q4rm`
#            + bit-exact P12 & full FTQ1/FITQ32/CRC32 verification + SHA-256.
#   Step 4B: Build & fail-closed verify `swift_attn_overlay_v5a.q4sc` matching
#            130/130 exact V5-A trunk slots (75x FTQ1-t4 + 11x W6_G64 + 44x Q8_G64,
#            Rule #1 diff + GDN V-head audit + C-contract vrc=0) + SHA-256.
#   Step 4C: Run Track-2 Online Co-Resident Base+Swift DFlash2 Co-Distillation
#            (`train_codistill_v5.py` on A100 BF16) + 2D WiSE-FT Pareto gate
#            + export `dflash2_harmony_v5_ac_swift_w4q8.q4d` + SHA-256.
#
# Usage:
#   bash run_v5a_post_stage3.sh                  # run all steps (resumes via .ok)
#   bash run_v5a_post_stage3.sh --only 4a        # run only Step 4A (4a|4b|4c)
#   bash run_v5a_post_stage3.sh --force          # ignore .ok markers and re-run
#   bash run_v5a_post_stage3.sh --dry-run        # print resolved commands only

set -euo pipefail

# ---------------------------------------------------------------------------
# Configurable Colab Paths & Knobs (override via environment variables)
# ---------------------------------------------------------------------------
PYTHON_BIN="${PYTHON_BIN:-python3}"
HARMONY_REPO="${HARMONY_REPO:-/content/harmony-hexagon-v81}"
FITQ_REPO="${FITQ_REPO:-/content/fitq-ac}"
V5A_DIR="${V5A_DIR:-/content/v5a}"

FITQ_MODEL_DIR="${FITQ_MODEL_DIR:-${V5A_DIR}/fitq_model_v5a_ac}"
SIDECARS_DIR="${SIDECARS_DIR:-${V5A_DIR}/sidecars_v5a}"
LAYERS_PT_DIR="${LAYERS_PT_DIR:-${V5A_DIR}/layers_pt_v5a}"
MODEL_DIR="${MODEL_DIR:-/content/hf_cache/qwen4}"
SWIFT_SOURCE="${SWIFT_SOURCE:-/content/hf_cache/Swift-Qwen4-35B-A3B}"
DRAFTER_REPO="${DRAFTER_REPO:-/content/hf_cache/dflash2_oceanz}"
BASE_Q4RM="${BASE_Q4RM:-}"
MTP_FITQ="${MTP_FITQ:-}"
PROMPTS_JSONL="${PROMPTS_JSONL:-}"

OUT_DIR="${OUT_DIR:-${V5A_DIR}/release_v5a}"
CODISTILL_OUT_DIR="${CODISTILL_OUT_DIR:-${OUT_DIR}/dflash2_codistill_v5a}"
PROFILE_LABEL="${PROFILE_LABEL:-Q4-RM11-FITQ-V5A-AC}"
PIN_BUDGET_GIB="${PIN_BUDGET_GIB:-8.0}"
KEEP_RAW_Q4RM="${KEEP_RAW_Q4RM:-0}"

# Step 4B: Swift overlay knobs
SWIFT_MIN_COS="${SWIFT_MIN_COS:-0.50}"
SWIFT_VHEAD_ORDER="${SWIFT_VHEAD_ORDER:-auto}"

# Step 4C: Track-2 Online Base+Swift DFlash2 Co-Distillation knobs (A100 80 GB)
CODISTILL_STEPS="${CODISTILL_STEPS:-400}"
CODISTILL_GRAD_ACCUM="${CODISTILL_GRAD_ACCUM:-8}"
CODISTILL_SEQS_PER_SWEEP="${CODISTILL_SEQS_PER_SWEEP:-16}"
CODISTILL_SWIFT_RATIO="${CODISTILL_SWIFT_RATIO:-0.40}"
CODISTILL_SEQ_LEN="${CODISTILL_SEQ_LEN:-1024}"
CODISTILL_AMP_DTYPE="${CODISTILL_AMP_DTYPE:-bf16}"
CODISTILL_TEACHER_HX_DEV="${CODISTILL_TEACHER_HX_DEV:-auto}"
CODISTILL_LM_CHUNK="${CODISTILL_LM_CHUNK:-256}"
CODISTILL_EVAL_EVERY="${CODISTILL_EVAL_EVERY:-50}"
CODISTILL_SAVE_EVERY="${CODISTILL_SAVE_EVERY:-100}"
CODISTILL_USE_QUANT_SWIFT="${CODISTILL_USE_QUANT_SWIFT:-1}"
EXPORT_W3_GATE="${EXPORT_W3_GATE:-0}"
W3_METHOD="${W3_METHOD:-gptq_w3}"

# CLI Flags
ONLY_STEP="all"
FORCE_RUN=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only)
      [[ $# -ge 2 ]] || { echo "ERROR: --only requires 4a, 4b, 4c, or all" >&2; exit 2; }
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
      sed -n '4,24p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "${ONLY_STEP}" in
  all|4a|4b|4c) ;;
  *)
    echo "ERROR: Invalid --only value '${ONLY_STEP}' (expected all|4a|4b|4c)" >&2
    exit 2
    ;;
esac

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN="${HF_HUB_DISABLE_IMPLICIT_TOKEN:-1}"

log() {
  printf '[v5a-post3 %s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

die() {
  printf '[v5a-post3 ERROR] %s\n' "$*" >&2
  exit 1
}

run_cmd() {
  log "EXEC: $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

sha256_file() {
  sha256sum "$1" | awk '{print $1}'
}

verify_marker_ok() {
  local target="$1"
  local marker="$2"
  [[ "${FORCE_RUN}" -eq 0 ]] || return 1
  [[ -f "${target}" && -f "${marker}" ]] || return 1
  local exp_sha got_sha
  exp_sha="$(awk 'NR==1 {print $1}' "${marker}")"
  [[ ${#exp_sha} -eq 64 ]] || return 1
  got_sha="$(sha256_file "${target}")"
  [[ "${exp_sha}" == "${got_sha}" ]]
}

write_marker_ok() {
  local target="$1"
  local marker="$2"
  local sha
  sha="$(sha256_file "${target}")"
  printf '%s  %s\n' "${sha}" "$(basename "${target}")" > "${marker}.tmp"
  mv -f "${marker}.tmp" "${marker}"
  printf '%s  %s\n' "${sha}" "$(basename "${target}")" > "${target}.sha256.tmp"
  mv -f "${target}.sha256.tmp" "${target}.sha256"
  log "VERIFIED SHA-256: ${sha}  $(basename "${target}")"
}

should_run() {
  [[ "${ONLY_STEP}" == "all" || "${ONLY_STEP}" == "$1" ]]
}

# ---------------------------------------------------------------------------
# Preflight & Path Resolution
# ---------------------------------------------------------------------------
if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${OUT_DIR}"
fi

RAW_Q4RM="${OUT_DIR}/Qwen4-35B-A3B-Harmony-V5A_fitq_10g_ac_raw.q4rm"
FINAL_Q4RM="${OUT_DIR}/Qwen4-35B-A3B-Harmony-V5A_fitq_10g_ac.q4rm"
P12_REPORT="${OUT_DIR}/p12_repack_report.json"
SWIFT_Q4SC="${OUT_DIR}/swift_attn_overlay_v5a.q4sc"
SWIFT_DIFF_REPORT="${OUT_DIR}/swift_attn_diff_report_v5a.json"
DFLASH2_W4Q8_Q4D="${OUT_DIR}/dflash2_harmony_v5_ac_swift_w4q8.q4d"
DFLASH2_W3_Q4D="${OUT_DIR}/dflash2_harmony_v5_ac_swift_${W3_METHOD}.q4d"

STEP4A_OK="${OUT_DIR}/.step4a_q4rm.ok"
STEP4B_OK="${OUT_DIR}/.step4b_swift.ok"
STEP4C_OK="${OUT_DIR}/.step4c_dflash2.ok"

# Auto-detect BASE_Q4RM if not explicitly set
if [[ -z "${BASE_Q4RM}" ]]; then
  for cand in \
    "${V5A_DIR}/qwen4_rm11_A_iq_v2.q4rm" \
    "${V5A_DIR}/base.q4rm" \
    "/content/v4_v104/qwen4_rm11_A_iq_v2.q4rm" \
    "/content/qwen4_rm11_A_iq_v2.q4rm" \
    "${HARMONY_REPO}/hw_quant/out_v2/qwen4_rm11_A_iq_v2.q4rm"; do
    if [[ -f "${cand}" ]]; then
      BASE_Q4RM="${cand}"
      break
    fi
  done
fi

# Auto-detect optional MTP layer_40_mtp.pt if present
if [[ -z "${MTP_FITQ}" && -f "${LAYERS_PT_DIR}/layer_40_mtp.pt" ]]; then
  MTP_FITQ="${LAYERS_PT_DIR}/layer_40_mtp.pt"
fi

# Fall back to HuggingFace repo ID for OceanZ DFlash2 if local dir not present
if [[ ! -d "${DRAFTER_REPO}" ]]; then
  DRAFTER_REPO="OceanZ/Qwen4-35B-A3B-DFlash2"
fi

log "=== Harmony V5-A Post-Stage-3 Pipeline ==="
log "  HARMONY_REPO   = ${HARMONY_REPO}"
log "  FITQ_REPO      = ${FITQ_REPO}"
log "  FITQ_MODEL_DIR = ${FITQ_MODEL_DIR}"
log "  SIDECARS_DIR   = ${SIDECARS_DIR}"
log "  LAYERS_PT_DIR  = ${LAYERS_PT_DIR}"
log "  BASE_Q4RM      = ${BASE_Q4RM:-<unset>}"
log "  SWIFT_SOURCE   = ${SWIFT_SOURCE}"
log "  DRAFTER_REPO   = ${DRAFTER_REPO}"
log "  OUT_DIR        = ${OUT_DIR}"
log "  ONLY_STEP      = ${ONLY_STEP} | FORCE=${FORCE_RUN} | DRY_RUN=${DRY_RUN}"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  [[ -d "${HARMONY_REPO}" ]] || die "HARMONY_REPO not found: ${HARMONY_REPO}"
  command -v "${PYTHON_BIN}" >/dev/null 2>&1 || die "Python not found: ${PYTHON_BIN}"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu --format=csv,noheader || true
  fi
fi

# ---------------------------------------------------------------------------
# STEP 4A: Merge + Lossless HVX_P12_BF16 Repack + Full Container Verification
# ---------------------------------------------------------------------------
if should_run "4a"; then
  if verify_marker_ok "${FINAL_Q4RM}" "${STEP4A_OK}"; then
    log "[Step 4A] Already verified (${FINAL_Q4RM}); skipping (pass --force to rebuild)."
  else
    log "[Step 4A] Merging V5-A dense FTQ1-t4 + W6 lm_head + 40L mixed FITQ32 experts -> P12 repack ..."
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      [[ -n "${BASE_Q4RM}" && -f "${BASE_Q4RM}" ]] || die "BASE_Q4RM not found; set BASE_Q4RM=/path/to/qwen4_rm11_A_iq_v2.q4rm"
      [[ -f "${SIDECARS_DIR}/ac_dense_all.q4sc" ]] || die "Missing Stage 3 output: ${SIDECARS_DIR}/ac_dense_all.q4sc"
      [[ -f "${SIDECARS_DIR}/ac_dense_all.q4sc.json" ]] || die "Missing Stage 3 manifest: ${SIDECARS_DIR}/ac_dense_all.q4sc.json"
      [[ -f "${SIDECARS_DIR}/lm_head_w6_g64.q4sc" ]] || die "Missing Stage 3 output: ${SIDECARS_DIR}/lm_head_w6_g64.q4sc"
      [[ -d "${LAYERS_PT_DIR}" ]] || die "Missing Stage 3 experts dir: ${LAYERS_PT_DIR}"
      for l in $(seq -w 0 39); do
        [[ -f "${LAYERS_PT_DIR}/layer_${l}.pt" || -f "${LAYERS_PT_DIR}/layer_${l}.npz" ]] \
          || die "Missing Stage 3 expert layer: ${LAYERS_PT_DIR}/layer_${l}.pt"
      done
    fi

    MERGE_ARGS=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v4/merge_v4_fitq_q4rm.py"
      --base "${BASE_Q4RM}"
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
      --out "${FINAL_Q4RM}" \
      --verify-bitexact \
      --report-json "${P12_REPORT}"

    # Full container + 75 dense FTQ1 + P12B guard-tail + 10,240 FITQ32 experts + CRC32 gate!
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v4/merge_v4_fitq_q4rm.py" \
      --verify-only "${FINAL_Q4RM}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      write_marker_ok "${FINAL_Q4RM}" "${STEP4A_OK}"
      if [[ "${KEEP_RAW_Q4RM}" -eq 0 && -f "${RAW_Q4RM}" ]]; then
        log "[Step 4A] Removing intermediate raw pre-P12 file ${RAW_Q4RM} to free Colab disk ..."
        rm -f "${RAW_Q4RM}" "${RAW_Q4RM}.sha256"
      fi
    fi
    log "[Step 4A] COMPLETE -> ${FINAL_Q4RM}"
  fi
fi

# ---------------------------------------------------------------------------
# STEP 4B: Pack & Fail-Closed Verify `swift_attn_overlay_v5a.q4sc`
#          (130/130 Exact V5-A Trunk Parity: 75 FTQ1-t4 + 11 W6 + 44 Q8)
# ---------------------------------------------------------------------------
if should_run "4b"; then
  if verify_marker_ok "${SWIFT_Q4SC}" "${STEP4B_OK}" && [[ -f "${SWIFT_Q4SC}.json" ]]; then
    log "[Step 4B] Already verified (${SWIFT_Q4SC}); skipping (pass --force to rebuild)."
  else
    log "[Step 4B] Building & verifying 130-tensor V5-A Swift attention overlay -> ${SWIFT_Q4SC} ..."
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      [[ -f "${FINAL_Q4RM}" ]] || die "Step 4B requires built V5-A trunk: ${FINAL_Q4RM} (run Step 4A first)"
      [[ -e "${SWIFT_SOURCE}" ]] || die "SWIFT_SOURCE not found: ${SWIFT_SOURCE} (download ukisai/Swift-Qwen4-35B-A3B or GGUF first)"
    fi

    SWIFT_ARGS=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v5/build_swift_v5a_overlay.py"
      --input "${SWIFT_SOURCE}"
      --target-q4rm "${FINAL_Q4RM}"
      --out "${SWIFT_Q4SC}"
      --vhead-order "${SWIFT_VHEAD_ORDER}"
      --min-cos "${SWIFT_MIN_COS}"
      --diff-report "${SWIFT_DIFF_REPORT}"
      --device auto
    )
    if [[ -d "${FITQ_REPO}" ]]; then
      SWIFT_ARGS+=(--fitq-repo "${FITQ_REPO}")
    fi
    run_cmd "${SWIFT_ARGS[@]}"

    # Standalone fail-closed C-contract re-check (`q4_dense_overlay_apply_slabs`, vrc == 0)
    run_cmd "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/v5/build_swift_v5a_overlay.py" \
      --verify-only "${SWIFT_Q4SC}" "${FINAL_Q4RM}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      write_marker_ok "${SWIFT_Q4SC}" "${STEP4B_OK}"
    fi
    log "[Step 4B] COMPLETE -> ${SWIFT_Q4SC} (+ .q4sc.json)"
  fi
fi

# ---------------------------------------------------------------------------
# STEP 4C: Track-2 Online Co-Resident Base+Swift DFlash2 Co-Distillation
#          + 2D Decoupled WiSE-FT Pareto Gate + `.q4d` Export
# ---------------------------------------------------------------------------
if should_run "4c"; then
  if verify_marker_ok "${DFLASH2_W4Q8_Q4D}" "${STEP4C_OK}"; then
    log "[Step 4C] Already verified (${DFLASH2_W4Q8_Q4D}); skipping (pass --force to re-train)."
  else
    log "[Step 4C] Launching Track-2 Online Base+Swift DFlash2 Co-Distillation -> ${DFLASH2_W4Q8_Q4D} ..."
    CODISTILL_SWIFT_ARG="${SWIFT_SOURCE}"
    if [[ "${CODISTILL_USE_QUANT_SWIFT}" -eq 1 && -f "${SWIFT_Q4SC}" ]]; then
      # Train against exact on-device quantized V5-A Swift overlay (eliminates FTQ1-t4 drift!)
      CODISTILL_SWIFT_ARG="${SWIFT_Q4SC}"
    fi

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      [[ -d "${FITQ_REPO}" ]] || die "FITQ_REPO not found: ${FITQ_REPO}"
      [[ -d "${MODEL_DIR}" ]] || die "MODEL_DIR (Qwen4 HF base dir) not found: ${MODEL_DIR}"
      [[ -e "${FITQ_MODEL_DIR}" ]] || die "FITQ_MODEL_DIR not found: ${FITQ_MODEL_DIR}"
      [[ -e "${CODISTILL_SWIFT_ARG}" ]] || die "Swift source for co-distillation not found: ${CODISTILL_SWIFT_ARG}"
    fi

    CD_ARGS=(
      "${PYTHON_BIN}" "${HARMONY_REPO}/hw_quant/dflash2_v5/train_codistill_v5.py"
      --teacher-backend fitq
      --fitq-repo "${FITQ_REPO}"
      --model-dir "${MODEL_DIR}"
      --fitq-model-dir "${FITQ_MODEL_DIR}"
      --swift-source "${CODISTILL_SWIFT_ARG}"
      --drafter-repo "${DRAFTER_REPO}"
      --out-dir "${CODISTILL_OUT_DIR}"
      --steps "${CODISTILL_STEPS}"
      --grad-accum "${CODISTILL_GRAD_ACCUM}"
      --seqs-per-sweep "${CODISTILL_SEQS_PER_SWEEP}"
      --swift-ratio "${CODISTILL_SWIFT_RATIO}"
      --seq-len "${CODISTILL_SEQ_LEN}"
      --amp-dtype "${CODISTILL_AMP_DTYPE}"
      --teacher-hx-device "${CODISTILL_TEACHER_HX_DEV}"
      --lm-chunk-tokens "${CODISTILL_LM_CHUNK}"
      --dpace-gamma 2.5
      --rkl-weight 0.25
      --rkl-clip 5.0
      --opd-error-frac 0.70
      --grad-checkpoint
      --eval-every "${CODISTILL_EVAL_EVERY}"
      --save-every "${CODISTILL_SAVE_EVERY}"
      --export-q4d "${DFLASH2_W4Q8_Q4D}"
    )
    if [[ -n "${PROMPTS_JSONL}" && -f "${PROMPTS_JSONL}" ]]; then
      CD_ARGS+=(--prompts-jsonl "${PROMPTS_JSONL}")
    fi
    if [[ "${EXPORT_W3_GATE}" -eq 1 ]]; then
      CD_ARGS+=(--export-w3-gate "${DFLASH2_W3_Q4D}" --w3-method "${W3_METHOD}")
    fi
    run_cmd "${CD_ARGS[@]}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      [[ -f "${DFLASH2_W4Q8_Q4D}" ]] || die "Expected exported drafter missing: ${DFLASH2_W4Q8_Q4D}"
      # Print Pareto AL_base & AL_swift gate summary from codistill_report.json
      "${PYTHON_BIN}" - "${CODISTILL_OUT_DIR}/codistill_report.json" <<'PYEOF'
import json, sys
rep = json.load(open(sys.argv[1], encoding="utf-8"))
b = rep["eval_before"]
w = rep["wise_ft_sweep"]["winner"]
print(
    f"[Step 4C PARETO] BEFORE: AL_base={b['al_k4_base']:.4f} AL_swift={b['al_k4_swift']:.4f} "
    f"(min={b['min_al_k4']:.4f}, mean={b['mean_al_k4']:.4f})"
)
print(
    f"[Step 4C PARETO] WINNER (a_bb={w['alpha_bb']}, a_fc={w['alpha_fc']}, a_sel={w['alpha_sel']}): "
    f"AL_base={w['al_k4_base']:.4f} AL_swift={w['al_k4_swift']:.4f} "
    f"(min={w['min_al_k4']:.4f}, mean={w['mean_al_k4']:.4f})"
)
q4d = rep.get("q4d_exports", {}).get("w4q8", {})
rb = q4d.get("readback") or {}
if rb.get("status") != "PASS":
    raise SystemExit(f"ERROR: Q4D W4Q8 readback check failed: {rb}")
print(
    f"[Step 4C Q4D] W4Q8={q4d.get('mib')} MiB | readback={rb.get('status')} "
    f"tensors={rb.get('tensors_verified')} max_err={rb.get('max_dequant_abs_err')}"
)
PYEOF
      write_marker_ok "${DFLASH2_W4Q8_Q4D}" "${STEP4C_OK}"
      if [[ "${EXPORT_W3_GATE}" -eq 1 && -f "${DFLASH2_W3_Q4D}" ]]; then
        write_marker_ok "${DFLASH2_W3_Q4D}" "${OUT_DIR}/.step4c_dflash2_w3.ok"
      fi
    fi
    log "[Step 4C] COMPLETE -> ${DFLASH2_W4Q8_Q4D}"
  fi
fi

# ---------------------------------------------------------------------------
# Final Release Checksum Manifest
# ---------------------------------------------------------------------------
if [[ "${DRY_RUN}" -eq 0 ]]; then
  SUMS_FILE="${OUT_DIR}/RELEASE_V5A_SHA256SUMS.txt"
  : > "${SUMS_FILE}.tmp"
  for art in \
    "${FINAL_Q4RM}" \
    "${SWIFT_Q4SC}" \
    "${SWIFT_Q4SC}.json" \
    "${DFLASH2_W4Q8_Q4D}" \
    "${DFLASH2_W3_Q4D}"; do
    if [[ -f "${art}" ]]; then
      (cd "${OUT_DIR}" && sha256sum "$(basename "${art}")") >> "${SUMS_FILE}.tmp"
    fi
  done
  mv -f "${SUMS_FILE}.tmp" "${SUMS_FILE}"
  log "=== Harmony V5-A Release Manifest (${SUMS_FILE}) ==="
  cat "${SUMS_FILE}"
else
  log "=== DRY RUN COMPLETE (0 actions executed) ==="
fi
