#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
#
# hw_quant/v6/run_v6b_ws2_8xv100.sh
# =================================
# Crash-proof, idempotent, NUMA-pinned full-utilization master driver for
# Harmony V6-B (Monotonic-Plus, <= 12,168,454,144 B 100%-RAM trunk) on ws2:
#   - 8x NVIDIA Tesla V100-SXM2-16GB (128 GiB HBM2, 1.0 PFLOPS native FP16 TC, sm_70)
#     NUMA 0: GPU 0<->1 (NV6 300 GB/s), GPU 2<->3 (NV6 300 GB/s)
#     NUMA 1: GPU 4<->5 (NV6 300 GB/s), GPU 6<->7 (NV6 300 GB/s)
#   - 2x Intel Xeon Gold 6252 (48C / 96T AVX-512F/BW/VL/VNNI)
#   - 376 GiB DDR4 RAM + 189 GiB /dev/shm RAMDISK + 2.2 TB NVMe
#
# STRICT POLICY: ZERO `pip install` or `apt install` calls! Uses pre-installed
# PY_MAIN (PyTorch + transformers + fitq) and PY_DATA (datasets + zstandard).
#
# Stages (all idempotent via .ok markers; resume any stage with `--only <id>`):
#   0  : Idle-hardware preflight + 512x4096 permissive calib + EBSS 256x4096 (ZERO installs)
#   1a : 8-GPU NUMA-pinned H_out (/dev/shm) + 8-GPU 2pt-fp32 auto_sensitivity +
#        build_monotonic_plus_v6b.py (hard V5-A 0-downgrade floor, p=0.70, 11x t5 dense)
#   1b : 8-GPU fitq.convert (--expert-workers lead + 7x --worker) + fitq.verify
#   2a : 8-GPU fitq.eval (--gpus 0..7) on default_eval (--preset full) + Arabic eval
#   2b : Surgical 8x-V100 zero-offload AlphaCentauri FP16 TC (--multi-gpu-layers 0..7,
#        --save-every 8, --resume) + 8-GPU post-AC Arabic eval
#   3  : Build 96T AVX-512 VNNI C accelerator -> Export -> Merge -> P12B -> Stage-3B
#        AVX-512 W4_G64 repack -> hard <= 12,168,454,144 B gate -> Swift .q4sc ->
#        NV6 2-GPU FP16 DFlash2 co-distill .q4d -> ThinkingCap 10s weight-diff -> SHA256SUMS
#
# Usage:
#   bash run_v6b_ws2_8xv100.sh                  # run all stages (auto-resumes)
#   bash run_v6b_ws2_8xv100.sh --only 1a        # run one stage (0|1a|1b|2a|2b|3|all)
#   bash run_v6b_ws2_8xv100.sh --force          # ignore .ok markers and re-run
#   bash run_v6b_ws2_8xv100.sh --dry-run        # print resolved commands only

set -euo pipefail

# ---------------------------------------------------------------------------
# Configurable ws2 Paths, Pre-Installed Interpreters & Hardware Knobs
# ---------------------------------------------------------------------------
WORK_DIR="${WORK_DIR:-${HOME}/harmony_v6b}"
PY_MAIN="${PY_MAIN:-${HOME}/ws2-studio/comfy-venv/bin/python}"
PY_DATA="${PY_DATA:-${HOME}/ws2-llm-foundry/venv/bin/python}"

HARMONY_REPO="${HARMONY_REPO:-${WORK_DIR}/harmony-hexagon-v81}"
FITQ_MAIN_REPO="${FITQ_MAIN_REPO:-${WORK_DIR}/fitq-main}"
FITQ_AC_REPO="${FITQ_AC_REPO:-${WORK_DIR}/fitq-ac}"

MODEL_DIR="${MODEL_DIR:-${WORK_DIR}/models/Qwen4-35B-A3B}"
SWIFT_SOURCE="${SWIFT_SOURCE:-${WORK_DIR}/models/Swift-Qwen4-35B-A3B}"
THINKING_CAP_DIR="${THINKING_CAP_DIR:-${WORK_DIR}/models/ThinkingCap-Qwen4-35B-A3B}"
DRAFTER_REPO="${DRAFTER_REPO:-OceanZ/Qwen4-35B-A3B-DFlash2}"
BASE_Q4RM="${BASE_Q4RM:-}"
MTP_FITQ="${MTP_FITQ:-}"

# Hardware topology (8x V100-SXM2-16GB + 96T 2x Xeon Gold 6252 + 189 GiB /dev/shm)
NUM_GPUS="${NUM_GPUS:-8}"
GPU_LIST="${GPU_LIST:-0,1,2,3,4,5,6,7}"
THREADS_PER_GPU="${THREADS_PER_GPU:-12}"   # 8 x 12 = 96 threads exact!
TOTAL_CPU_THREADS="${TOTAL_CPU_THREADS:-96}"
SHM_ROOT="${SHM_ROOT:-/dev/shm/v6b_ws2}"
MAX_IDLE_UTIL="${MAX_IDLE_UTIL:-5}"
MAX_IDLE_VRAM_MIB="${MAX_IDLE_VRAM_MIB:-1024}"

# Hard 16 GB phone 100%-RAM container ceiling (matches shipped V5-A exact byte cap!)
MAX_Q4RM_BYTES="${MAX_Q4RM_BYTES:-12168454144}"
PROFILE_LABEL="${PROFILE_LABEL:-Q4-RM11-FITQ-V6B-MP-AC}"
PIN_BUDGET_GIB="${PIN_BUDGET_GIB:-8.0}"

# Stage 0 / 1 Monotonic-Plus knobs
CALIB_ROWS="${CALIB_ROWS:-256}"
POOL_ROWS="${POOL_ROWS:-256}"
SEQ_LEN="${SEQ_LEN:-4096}"
MOE_COVER_N="${MOE_COVER_N:-4096}"
SENS_MAX_ROWS="${SENS_MAX_ROWS:-64}"
SENS_ROUTE_ROWS="${SENS_ROUTE_ROWS:-auto}"
SENS_MAX_HOST_RAM="${SENS_MAX_HOST_RAM:-320G}"
SENS_MAX_TOKENS="${SENS_MAX_TOKENS:-1024}"
DOMAIN_ALPHAS="${DOMAIN_ALPHAS:-multilingual=1.35,chat=1.20}"
FREQ_POWER="${FREQ_POWER:-0.70}"
MAX_T5_DENSE="${MAX_T5_DENSE:-11}"
TAIL_SHARE_FLOOR="${TAIL_SHARE_FLOOR:-0.02}"
DROP_W1_SIGN="${DROP_W1_SIGN:-1}"

# Stage 2B AlphaCentauri 8x-V100 FP16 Tensor Core knobs
AC_TRAIN_4K="${AC_TRAIN_4K:-256}"
AC_VAL_4K="${AC_VAL_4K:-32}"
AC_TRAIN_LONG="${AC_TRAIN_LONG:-16}"
AC_VAL_LONG="${AC_VAL_LONG:-4}"
AC_HEAD_SOFT_MIN="${AC_HEAD_SOFT_MIN:-1}"
AC_HEAD_MIN_COUNT="${AC_HEAD_MIN_COUNT:-8}"
AC_SAVE_EVERY="${AC_SAVE_EVERY:-8}"
AC_GRAD_SCALE="${AC_GRAD_SCALE:-1024}"

# Stage 3 knobs
CODISTILL_STEPS="${CODISTILL_STEPS:-400}"
CODISTILL_GRAD_ACCUM="${CODISTILL_GRAD_ACCUM:-8}"
CODISTILL_SEQS_PER_SWEEP="${CODISTILL_SEQS_PER_SWEEP:-16}"
CODISTILL_SWIFT_RATIO="${CODISTILL_SWIFT_RATIO:-0.40}"
RUN_DFLASH2="${RUN_DFLASH2:-1}"
RUN_SWIFT="${RUN_SWIFT:-1}"
RUN_THINKING_CAP_DIFF="${RUN_THINKING_CAP_DIFF:-1}"
KEEP_INTERMEDIATES="${KEEP_INTERMEDIATES:-0}"

# CLI Flags
ONLY_STEP="all"
FORCE_RUN=0
DRY_RUN=0
SKIP_IDLE_CHECK=0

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
    --skip-idle-check)
      SKIP_IDLE_CHECK=1
      shift
      ;;
    -h|--help)
      sed -n '4,40p' "$0"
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
# Helpers, NUMA Topology & Strict Idle-Hardware Preflight
# ---------------------------------------------------------------------------
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"

log() {
  printf '[v6b-ws2 %s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

die() {
  printf '[v6b-ws2 ERROR] %s\n' "$*" >&2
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

numa_for_gpu() {
  local gpu_id="$1"
  if [[ "${gpu_id}" -lt 4 ]]; then
    echo "0"
  else
    echo "1"
  fi
}

launch_on_gpu() {
  # Usage: launch_on_gpu <gpu_id> <log_file> <cmd...>
  local gpu_id="$1"
  local log_file="$2"
  shift 2
  local numa_node
  numa_node="$(numa_for_gpu "${gpu_id}")"
  local numa_prefix=()
  if command -v numactl >/dev/null 2>&1; then
    numa_prefix=(numactl --cpunodebind="${numa_node}" --membind="${numa_node}")
  fi
  log "GPU${gpu_id} (NUMA${numa_node}, ${THREADS_PER_GPU}T) -> ${log_file}: $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    CUDA_VISIBLE_DEVICES="${gpu_id}" \
      OMP_NUM_THREADS="${THREADS_PER_GPU}" \
      MKL_NUM_THREADS="${THREADS_PER_GPU}" \
      OPENBLAS_NUM_THREADS="${THREADS_PER_GPU}" \
      "${numa_prefix[@]}" "$@" > "${log_file}" 2>&1 &
  fi
}

wait_pids() {
  local rc=0
  for pid in "$@"; do
    if ! wait "${pid}"; then
      rc=1
    fi
  done
  return "${rc}"
}

idle_hardware_preflight() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "[Preflight DRY-RUN] Would verify ${NUM_GPUS} idle GPUs (util < ${MAX_IDLE_UTIL}%, VRAM < ${MAX_IDLE_VRAM_MIB} MiB), PY_MAIN, PY_DATA, numactl, gcc, /dev/shm."
    return 0
  fi
  [[ -x "${PY_MAIN}" ]] || die "PY_MAIN not executable: ${PY_MAIN}"
  [[ -x "${PY_DATA}" ]] || die "PY_DATA not executable: ${PY_DATA}"
  if [[ "${SKIP_IDLE_CHECK}" -eq 1 ]]; then
    log "[Preflight WARN] --skip-idle-check enabled; bypassing GPU idle gate."
    return 0
  fi
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found on PATH"
  local gpu_count=0
  while IFS=, read -r idx name util mem_used mem_tot; do
    idx="$(echo "${idx}" | xargs)"
    name="$(echo "${name}" | xargs)"
    util="$(echo "${util}" | xargs)"
    mem_used="$(echo "${mem_used}" | xargs)"
    mem_tot="$(echo "${mem_tot}" | xargs)"
    [[ -n "${idx}" ]] || continue
    gpu_count=$((gpu_count + 1))
    log "  [GPU ${idx}] ${name} | util=${util}% | vram=${mem_used}/${mem_tot} MiB"
    if [[ "${util}" -ge "${MAX_IDLE_UTIL}" ]]; then
      die "Idle preflight FAILED: GPU ${idx} utilization ${util}% >= ${MAX_IDLE_UTIL}%"
    fi
    if [[ "${mem_used}" -ge "${MAX_IDLE_VRAM_MIB}" ]]; then
      die "Idle preflight FAILED: GPU ${idx} memory used ${mem_used} MiB >= ${MAX_IDLE_VRAM_MIB} MiB"
    fi
  done < <(nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits)

  if [[ "${gpu_count}" -lt "${NUM_GPUS}" ]]; then
    die "Idle preflight FAILED: found ${gpu_count} GPUs, expected >= ${NUM_GPUS}"
  fi
  df -h "${WORK_DIR}" /dev/shm || true
  log "[Preflight PASS] All ${gpu_count} GPUs idle (<${MAX_IDLE_UTIL}% util, <${MAX_IDLE_VRAM_MIB} MiB VRAM)."
}

# ---------------------------------------------------------------------------
# Derived Paths
# ---------------------------------------------------------------------------
LOG_DIR="${WORK_DIR}/logs"
CALIB_DIR="${WORK_DIR}/calib"
CAND_POOL_GZ="${CALIB_DIR}/v6b_candidates_512x4096.jsonl.gz"
ARABIC_EVAL_GZ="${CALIB_DIR}/v6b_arabic_eval.jsonl.gz"
EBSS_PACKED_DIR="${CALIB_DIR}/ebss_packed_256x4096"
PACKED_256_DIR="${CALIB_DIR}/packed_256x4096"
CALIB_256_GZ="${CALIB_DIR}/v6b_calib_256x4096.jsonl.gz"

HOUT_BLOCKS_DIR="${WORK_DIR}/hout_blocks_8x"
HOUT_DIR="${WORK_DIR}/hout_256x4096"
SENS_DIR="${WORK_DIR}/sensitivity_256x4096"
PLAN_DIR="${WORK_DIR}/plan_v6b"
FITQ_WIDTH_MAP="${PLAN_DIR}/auto_width_map_v6b_fitq.json"
REPACK_MAP="${PLAN_DIR}/v6b_dense_repack_map.json"
PLAN_REPORT="${PLAN_DIR}/v6b_plan_report.json"

CONVERT_WORK_DIR="${WORK_DIR}/convert_work"
FITQ_BASE_DIR="${WORK_DIR}/fitq_model_v6b_base"
FITQ_AC_DIR="${WORK_DIR}/fitq_model_v6b_ac"
EVAL_DIR="${WORK_DIR}/eval"
EVAL_BASE_JSON="${EVAL_DIR}/eval_v6b_base.json"
EVAL_BASE_AR_JSON="${EVAL_DIR}/eval_v6b_base_arabic.json"
EVAL_AC_AR_JSON="${EVAL_DIR}/eval_v6b_ac_arabic.json"

SIDECARS_DIR="${WORK_DIR}/sidecars_v6b"
LAYERS_PT_DIR="${WORK_DIR}/layers_pt_v6b"
RELEASE_DIR="${WORK_DIR}/release_v6b"
RAW_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V6B_raw.q4rm"
P12_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V6B_p12_pre_repack.q4rm"
FINAL_Q4RM="${RELEASE_DIR}/Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm"
SWIFT_Q4SC="${RELEASE_DIR}/swift_attn_overlay_v6b.q4sc"
DFLASH2_Q4D="${RELEASE_DIR}/dflash2_harmony_v6b_ac_swift_w4q8.q4d"
AVX512_SO="${WORK_DIR}/build/libv6b_avx512_pack.so"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${LOG_DIR}" "${CALIB_DIR}" "${HOUT_BLOCKS_DIR}" "${SENS_DIR}" "${PLAN_DIR}" \
           "${EVAL_DIR}" "${SIDECARS_DIR}" "${LAYERS_PT_DIR}" "${RELEASE_DIR}" "${WORK_DIR}/build" "${SHM_ROOT}"
fi

log "=== Harmony V6-B ws2 (8x V100-SXM2-16GB + 96T AVX-512 VNNI) Master Pipeline ==="
log "  WORK_DIR       = ${WORK_DIR}"
log "  PY_MAIN        = ${PY_MAIN}"
log "  PY_DATA        = ${PY_DATA}"
log "  SHM_ROOT       = ${SHM_ROOT} (189 GiB RAMDISK)"
log "  GPUS           = ${GPU_LIST} (NUMA0: 0-3, NUMA1: 4-7 | ${THREADS_PER_GPU}T/GPU)"
log "  MAX_Q4RM_BYTES = ${MAX_Q4RM_BYTES} | FREQ_POWER=${FREQ_POWER} | MAX_T5_DENSE=${MAX_T5_DENSE}"
log "  ONLY_STEP      = ${ONLY_STEP} | FORCE=${FORCE_RUN} | DRY_RUN=${DRY_RUN}"

idle_hardware_preflight

# ---------------------------------------------------------------------------
# STAGE 0: Permissive 512x4096 Pool + Arabic Eval + EBSS 256x4096 (ZERO installs!)
# ---------------------------------------------------------------------------
if should_run "0"; then
  if is_done "${WORK_DIR}/.stage0.ok" "${CALIB_256_GZ}"; then
    log "[Stage 0] Already complete; skipping."
  else
    DEFAULT_CALIB_GZ="${FITQ_MAIN_REPO}/fitq/text/default_calib.jsonl.gz"
    DEFAULT_EVAL_GZ="${FITQ_MAIN_REPO}/fitq/text/default_eval.jsonl.gz"

    run_cmd "${PY_DATA}" "${HARMONY_REPO}/hw_quant/v6/build_v6b_calib.py" \
      --out-calib "${CAND_POOL_GZ}" \
      --out-arabic-eval "${ARABIC_EVAL_GZ}" \
      --out-manifest "${CALIB_DIR}/v6b_calib_manifest.json" \
      --fitq-default-calib "${DEFAULT_CALIB_GZ}" \
      --fitq-default-eval "${DEFAULT_EVAL_GZ}" \
      --tokenizer "${MODEL_DIR}" \
      --min-tokens 4200 \
      --ebss-pool-mult 2

    run_cmd env CUDA_VISIBLE_DEVICES=0 PYTHONPATH="${FITQ_AC_REPO}:${PYTHONPATH:-}" \
      "${PY_MAIN}" -m fitq.text.calib_build \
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

    run_cmd "${PY_DATA}" "${HARMONY_REPO}/hw_quant/v6/build_v6b_calib.py" \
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
# STAGE 1A: 8-GPU H_out (/dev/shm) + 8-GPU 2pt-fp32 auto_sensitivity + Monotonic-Plus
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
      run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.text.ingest \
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

    # 1A-i: 8-GPU NUMA-pinned H_out blocks -> 48-proc merge
    if [[ "${FORCE_RUN}" -eq 0 && -f "${HOUT_DIR}/manifest.json" ]]; then
      log "[Stage 1A] Reusing existing H_out (${HOUT_DIR}/manifest.json); skipping fitq.convert.hout."
    else
      HOUT_SHM_WORK="${SHM_ROOT}/hout_work"
      HOUT_SHM_CHUNKS="${SHM_ROOT}/hout_chunks"
      if [[ "${DRY_RUN}" -eq 0 ]]; then
        mkdir -p "${HOUT_SHM_WORK}" "${HOUT_SHM_CHUNKS}"
      fi
      PIDS=()
      BLOCK_DIRS=()
      for ((i = 0; i < NUM_GPUS; i++)); do
        bdir="${HOUT_BLOCKS_DIR}/b${i}"
        BLOCK_DIRS+=("${bdir}")
        launch_on_gpu "${i}" "${LOG_DIR}/hout_b${i}.log" \
          env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.convert.hout \
            --model "${MODEL_DIR}" \
            --text "${PACKED_TEXT_DIR}" \
            --rows "${CALIB_ROWS}" \
            --row-len "${SEQ_LEN}" \
            --block "${i}/${NUM_GPUS}" \
            --mem-divisor "${NUM_GPUS}" \
            --threads "${THREADS_PER_GPU}" \
            --device cuda:0 \
            --segment auto \
            --expert-source copy \
            --max-minutes 0 \
            --work "${HOUT_SHM_WORK}/b${i}" \
            --chunk-dir "${HOUT_SHM_CHUNKS}/b${i}" \
            --out "${bdir}"
        if [[ "${DRY_RUN}" -eq 0 ]]; then PIDS+=("$!"); fi
      done
      if [[ "${DRY_RUN}" -eq 0 ]]; then
        wait_pids "${PIDS[@]}" || die "One or more 8-GPU H_out blocks failed (check ${LOG_DIR}/hout_b*.log)"
      fi

      run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.convert.hout \
        --model "${MODEL_DIR}" \
        --text "${PACKED_TEXT_DIR}" \
        --rows "${CALIB_ROWS}" \
        --row-len "${SEQ_LEN}" \
        --merge "${BLOCK_DIRS[@]}" \
        --merge-procs 48 \
        --out "${HOUT_DIR}"

      if [[ "${DRY_RUN}" -eq 0 ]]; then
        rm -rf "${HOUT_SHM_WORK}" "${HOUT_SHM_CHUNKS}"
      fi
    fi

    # 1A-ii: 8-GPU clean-shard -> clean-merge -> 8-GPU sensitivity shard -> merge (NO --single-node!)
    if [[ "${FORCE_RUN}" -eq 0 && -f "${SENS_DIR}/sensitivity.json" ]]; then
      log "[Stage 1A] Reusing existing sensitivity (${SENS_DIR}/sensitivity.json); skipping auto_sensitivity."
    else
      CLEAN_CACHE_SHM="${SHM_ROOT}/clean_cache"
      if [[ "${DRY_RUN}" -eq 0 ]]; then
        rm -rf "${CLEAN_CACHE_SHM}"
        mkdir -p "${CLEAN_CACHE_SHM}"
      fi

      PIDS=()
      for ((i = 0; i < NUM_GPUS; i++)); do
        launch_on_gpu "${i}" "${LOG_DIR}/sens_clean_${i}.log" \
          env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.budget.auto_sensitivity \
            --model "${MODEL_DIR}" \
            --text "${PACKED_TEXT_DIR}" \
            --out "${SENS_DIR}" \
            --device cuda:0 \
            --clean-cache "${CLEAN_CACHE_SHM}" \
            --clean-shard "${i}/${NUM_GPUS}" \
            --max-rows "${SENS_MAX_ROWS}" \
            --route-rows "${SENS_ROUTE_ROWS}" \
            --max-tokens "${SENS_MAX_TOKENS}" \
            --max-host-ram "${SENS_MAX_HOST_RAM}" \
            --sensitivity-mode 2pt-fp32 \
            --expert-source copy
        if [[ "${DRY_RUN}" -eq 0 ]]; then PIDS+=("$!"); fi
      done
      if [[ "${DRY_RUN}" -eq 0 ]]; then
        wait_pids "${PIDS[@]}" || die "One or more clean-shards failed (check ${LOG_DIR}/sens_clean_*.log)"
      fi

      run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.budget.auto_sensitivity \
        --out "${SENS_DIR}" \
        --clean-cache "${CLEAN_CACHE_SHM}" \
        --clean-merge "${NUM_GPUS}"

      PIDS=()
      SHARD_DIRS=()
      for ((i = 0; i < NUM_GPUS; i++)); do
        sdir="${SENS_DIR}/shard_${i}"
        SHARD_DIRS+=("${sdir}")
        launch_on_gpu "${i}" "${LOG_DIR}/sens_shard_${i}.log" \
          env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.budget.auto_sensitivity \
            --model "${MODEL_DIR}" \
            --text "${PACKED_TEXT_DIR}" \
            --out "${sdir}" \
            --device cuda:0 \
            --clean-cache "${CLEAN_CACHE_SHM}" \
            --shard "${i}/${NUM_GPUS}" \
            --max-rows "${SENS_MAX_ROWS}" \
            --route-rows "${SENS_ROUTE_ROWS}" \
            --max-tokens "${SENS_MAX_TOKENS}" \
            --max-host-ram "${SENS_MAX_HOST_RAM}" \
            --sensitivity-mode 2pt-fp32 \
            --expert-source copy
        if [[ "${DRY_RUN}" -eq 0 ]]; then PIDS+=("$!"); fi
      done
      if [[ "${DRY_RUN}" -eq 0 ]]; then
        wait_pids "${PIDS[@]}" || die "One or more sensitivity shards failed (check ${LOG_DIR}/sens_shard_*.log)"
      fi

      run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.budget.auto_sensitivity \
        --out "${SENS_DIR}" \
        --merge "${SHARD_DIRS[@]}"

      if [[ "${DRY_RUN}" -eq 0 ]]; then
        rm -rf "${CLEAN_CACHE_SHM}"
      fi
    fi

    # 1A-iii: Build V6-B Monotonic-Plus width map (0 downgrades vs V5-A, p=0.70, 11x t5 dense!)
    DROP_FLAG="--drop-w1-sign"
    if [[ "${DROP_W1_SIGN}" -eq 0 ]]; then
      DROP_FLAG="--keep-w1-sign"
    fi
    run_cmd "${PY_MAIN}" "${HARMONY_REPO}/hw_quant/v6/build_monotonic_plus_v6b.py" \
      --sensitivity "${SENS_DIR}/sensitivity.json" \
      --v5a-width-map "${HARMONY_REPO}/hw_quant/v5/auto_width_map_v5a.json" \
      --v5a-report "${HARMONY_REPO}/hw_quant/v5/v5a_plan_report.json" \
      --out-fitq-map "${FITQ_WIDTH_MAP}" \
      --out-repack-map "${REPACK_MAP}" \
      --out-report "${PLAN_REPORT}" \
      --domain-alphas "${DOMAIN_ALPHAS}" \
      --freq-power "${FREQ_POWER}" \
      --max-t5-dense "${MAX_T5_DENSE}" \
      --tail-share-floor "${TAIL_SHARE_FLOOR}" \
      --max-q4rm-bytes "${MAX_Q4RM_BYTES}" \
      "${DROP_FLAG}"

    mark_ok "${WORK_DIR}/.stage1a.ok" "${FITQ_WIDTH_MAP}"
    log "[Stage 1A] COMPLETE -> ${FITQ_WIDTH_MAP}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 1B: 8-GPU fitq.convert (--expert-workers Lead + 7x Workers) + verify
# ---------------------------------------------------------------------------
if should_run "1b"; then
  if is_done "${WORK_DIR}/.stage1b.ok" "${FITQ_BASE_DIR}/config.json"; then
    log "[Stage 1B] Already complete; skipping."
  else
    CONVERT_TEXT_ARG="${PACKED_256_DIR}"
    CONVERT_EXTRA=()
    if [[ -d "${EBSS_PACKED_DIR}" && -f "${EBSS_PACKED_DIR}/tokens.pt" ]]; then
      CONVERT_TEXT_ARG="${EBSS_PACKED_DIR}"
      CONVERT_EXTRA+=(--coverage "${EBSS_PACKED_DIR}")
    elif [[ -d "${PACKED_256_DIR}" && -f "${PACKED_256_DIR}/coverage.pt" ]]; then
      CONVERT_EXTRA+=(--coverage "${PACKED_256_DIR}")
    fi

    CONV_TRANSIENT_SHM="${SHM_ROOT}/convert_transient"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      mkdir -p "${CONVERT_WORK_DIR}" "${CONV_TRANSIENT_SHM}"
    fi

    # Omit --single-node so non-protected ssm_out natively get rot_in=128!
    COMMON_CONV_ARGS=(
      env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.convert
      --model "${MODEL_DIR}"
      --out "${FITQ_BASE_DIR}"
      --work "${CONVERT_WORK_DIR}"
      --transient "${CONV_TRANSIENT_SHM}"
      --bits 2
      --text "${CONVERT_TEXT_ARG}"
      "${CONVERT_EXTRA[@]}"
      --hout "${HOUT_DIR}"
      --width-map "${FITQ_WIDTH_MAP}"
      --calib-n "${CALIB_ROWS}"
      --row-len "${SEQ_LEN}"
      --moe-cover-n "${MOE_COVER_N}"
      --rot-in-max 512
      --rot-out-max 128
      --allow-split-groups
      --allow-lowbit
      --expert-source copy
      --device cuda:0
      --threads "${THREADS_PER_GPU}"
      --read-threads 8
    )

    PIDS=()
    # Lead process on GPU 0 (NUMA 0)
    launch_on_gpu 0 "${LOG_DIR}/convert_lead_gpu0.log" \
      "${COMMON_CONV_ARGS[@]}" \
      --expert-workers \
      --pipeline 2 \
      --write-procs 24 \
      --write-threads 2
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      LEAD_PID="$!"
      PIDS+=("${LEAD_PID}")
      sleep 5
    fi

    # 7x expert card workers on GPU 1..7 (NUMA-pinned)
    for ((i = 1; i < NUM_GPUS; i++)); do
      launch_on_gpu "${i}" "${LOG_DIR}/convert_worker_gpu${i}.log" \
        "${COMMON_CONV_ARGS[@]}" \
        --worker \
        --idle-exit-min 15
      if [[ "${DRY_RUN}" -eq 0 ]]; then PIDS+=("$!"); fi
    done

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      wait_pids "${PIDS[@]}" || die "8-GPU fitq.convert failed (check ${LOG_DIR}/convert_*.log)"
      rm -rf "${CONV_TRANSIENT_SHM}"
    fi

    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.verify \
      "${FITQ_BASE_DIR}" --write-sha256

    mark_ok "${WORK_DIR}/.stage1b.ok" "${FITQ_BASE_DIR}/config.json"
    log "[Stage 1B] COMPLETE -> ${FITQ_BASE_DIR}"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 2A: 8-GPU Held-Out Base Eval (--gpus 0,1,2,3,4,5,6,7)
# ---------------------------------------------------------------------------
if should_run "2a"; then
  if is_done "${WORK_DIR}/.stage2a.ok" "${EVAL_BASE_JSON}"; then
    log "[Stage 2A] Already complete; skipping."
  else
    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.eval \
      --orig "${MODEL_DIR}" \
      --quant "${FITQ_BASE_DIR}" \
      --gpus "${GPU_LIST}" \
      --preset full \
      --activation a8 \
      --dtype bf16 \
      --kl-mask auto \
      --trust-remote-code \
      --out "${EVAL_BASE_JSON}"

    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.eval \
      --orig "${MODEL_DIR}" \
      --quant "${FITQ_BASE_DIR}" \
      --gpus "${GPU_LIST}" \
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
# STAGE 2B: 8x-V100 Zero-Offload AlphaCentauri FP16 TC + Durable Resume
# ---------------------------------------------------------------------------
if should_run "2b"; then
  if is_done "${WORK_DIR}/.stage2b.ok" "${FITQ_AC_DIR}/promotion_report.json"; then
    log "[Stage 2B] Already complete; skipping."
  else
    # Idempotently apply 8x-V100 FP16 + multi-GPU + checkpoint patch to fitq-ac/fitq/distill.py
    run_cmd "${PY_MAIN}" "${HARMONY_REPO}/hw_quant/v6/patch_fitq_ac_ws2_8xv100.py" \
      --target "${FITQ_AC_REPO}/fitq/distill.py" \
      --apply

    run_cmd env PYTHONPATH="${FITQ_AC_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.distill \
      --orig "${MODEL_DIR}" \
      --quant-in "${FITQ_BASE_DIR}" \
      --quant-out "${FITQ_AC_DIR}" \
      --recipe tail-focus \
      --amp-dtype fp16 \
      --grad-scale "${AC_GRAD_SCALE}" \
      --multi-gpu-layers "${GPU_LIST}" \
      --teacher-gpus "${GPU_LIST}" \
      --eval-gpus "${GPU_LIST}" \
      --save-every "${AC_SAVE_EVERY}" \
      --resume \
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

    run_cmd env PYTHONPATH="${FITQ_MAIN_REPO}:${PYTHONPATH:-}" "${PY_MAIN}" -m fitq.eval \
      --orig "${MODEL_DIR}" \
      --quant "${FITQ_AC_DIR}" \
      --gpus "${GPU_LIST}" \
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
# STAGE 3: 96T AVX-512 VNNI + Multi-GPU Export/Merge/P12B/V6-B/Swift/DFlash2
# ---------------------------------------------------------------------------
if should_run "3"; then
  if is_done "${WORK_DIR}/.stage3.ok" "${FINAL_Q4RM}"; then
    log "[Stage 3] Already complete; skipping."
  else
    # Compile 96T AVX-512 VNNI shared library on ws2 (zero external deps)
    run_cmd gcc -O3 -march=native -mavx512f -mavx512bw -mavx512vl -mavx512vnni \
      -fopenmp -shared -fPIC -Wall -Wextra -Werror \
      "${HARMONY_REPO}/hw_quant/v6/avx512_vnni_pack.c" \
      -o "${AVX512_SO}" -lm

    export OMP_NUM_THREADS="${TOTAL_CPU_THREADS}"
    export V6B_AVX512_LIB="${AVX512_SO}"

    if [[ -z "${BASE_Q4RM}" ]]; then
      for cand in \
        "${WORK_DIR}/qwen4_rm11_A_iq_v2.q4rm" \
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

    # Stage 3A: Export native FTQ1-t4 dense + W6 lm_head + BF16 PLE/router + 40L experts
    run_cmd env CUDA_VISIBLE_DEVICES=0 "${PY_MAIN}" "${HARMONY_REPO}/hw_quant/v4/export_ac_dense_sidecars.py" \
      --fitq-model "${FITQ_AC_DIR}" \
      --fitq-repo "${FITQ_MAIN_REPO}" \
      --out-dir "${SIDECARS_DIR}" \
      --dense-policy v4-hybrid \
      --native-fitq-t4-dense \
      --extract-experts-dir "${LAYERS_PT_DIR}"

    MERGE_ARGS=(
      "${PY_MAIN}" "${HARMONY_REPO}/hw_quant/v4/merge_v4_fitq_q4rm.py"
      --base "${BASE_Q4RM:-${WORK_DIR}/qwen4_rm11_A_iq_v2.q4rm}"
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

    run_cmd "${PY_MAIN}" "${HARMONY_REPO}/tools/pack_p12_q4rm.py" \
      --in "${RAW_Q4RM}" \
      --out "${P12_Q4RM}" \
      --verify-bitexact \
      --report-json "${RELEASE_DIR}/p12_repack_report_v6b.json"

    # Stage 3B: 96T AVX-512 W4_G64+FWHT64 demotion of hc_* & shared_exp + drop W1_SIGN
    DROP_FLAG="--drop-w1-sign"
    if [[ "${DROP_W1_SIGN}" -eq 0 ]]; then
      DROP_FLAG="--keep-w1-sign"
    fi
    run_cmd "${PY_MAIN}" "${HARMONY_REPO}/hw_quant/v6/repack_v5a_to_v6e.py" \
      --in-q4rm "${P12_Q4RM}" \
      --out-q4rm "${FINAL_Q4RM}" \
      --width-map "${REPACK_MAP}" \
      "${DROP_FLAG}" \
      --device avx512

    run_cmd "${PY_MAIN}" "${HARMONY_REPO}/hw_quant/v4/merge_v4_fitq_q4rm.py" \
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

    # Stage 3C: Swift attention overlay on GPU 0 (NUMA 0)
    if [[ "${RUN_SWIFT}" -eq 1 ]]; then
      run_cmd env CUDA_VISIBLE_DEVICES=0 "${PY_MAIN}" "${HARMONY_REPO}/hw_quant/v5/build_swift_v5a_overlay.py" \
        --input "${SWIFT_SOURCE}" \
        --target-q4rm "${FINAL_Q4RM}" \
        --out "${SWIFT_Q4SC}" \
        --vhead-order auto \
        --min-cos 0.50 \
        --diff-report "${RELEASE_DIR}/swift_attn_diff_report_v6b.json" \
        --fitq-repo "${FITQ_MAIN_REPO}" \
        --device cuda
      run_cmd "${PY_MAIN}" "${HARMONY_REPO}/hw_quant/v5/build_swift_v5a_overlay.py" \
        --verify-only "${SWIFT_Q4SC}" "${FINAL_Q4RM}"
    fi

    # Stage 3D: Co-distilled Base+Swift DFlash2 drafter on NV6 pair (GPU 0 teacher, GPU 1 drafter, FP16 TC!)
    if [[ "${RUN_DFLASH2}" -eq 1 ]]; then
      SWIFT_TEACHER="${SWIFT_SOURCE}"
      if [[ -f "${SWIFT_Q4SC}" ]]; then
        SWIFT_TEACHER="${SWIFT_Q4SC}"
      fi
      run_cmd env CUDA_VISIBLE_DEVICES=0,1 "${PY_MAIN}" "${HARMONY_REPO}/hw_quant/dflash2_v5/train_codistill_v5.py" \
        --teacher-backend fitq \
        --fitq-repo "${FITQ_MAIN_REPO}" \
        --model-dir "${MODEL_DIR}" \
        --fitq-model-dir "${FITQ_AC_DIR}" \
        --swift-source "${SWIFT_TEACHER}" \
        --drafter-repo "${DRAFTER_REPO}" \
        --out-dir "${RELEASE_DIR}/dflash2_codistill_v6b" \
        --teacher-device cuda:0 \
        --drafter-device cuda:1 \
        --cache-teacher-ram \
        --steps "${CODISTILL_STEPS}" \
        --grad-accum "${CODISTILL_GRAD_ACCUM}" \
        --seqs-per-sweep "${CODISTILL_SEQS_PER_SWEEP}" \
        --swift-ratio "${CODISTILL_SWIFT_RATIO}" \
        --seq-len 1024 \
        --amp-dtype fp16 \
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

    # Stage 3E: ThinkingCap 10s safetensors weight-diff check (optional when staged on NVMe)
    if [[ "${RUN_THINKING_CAP_DIFF}" -eq 1 && ( "${DRY_RUN}" -eq 1 || -d "${THINKING_CAP_DIR}" ) ]]; then
      run_cmd "${PY_MAIN}" -c "
import json, pathlib, time
from safetensors import safe_open
t0 = time.time()
base_d, cap_d = pathlib.Path('${MODEL_DIR}'), pathlib.Path('${THINKING_CAP_DIR}')
b_idx = json.loads((base_d / 'model.safetensors.index.json').read_text())['weight_map']
c_idx = json.loads((cap_d / 'model.safetensors.index.json').read_text())['weight_map']
changed, unchanged = {}, 0
by_shard = {}
for k, sf in c_idx.items():
    if k in b_idx: by_shard.setdefault((b_idx[k], sf), []).append(k)
for (bsf, csf), keys in by_shard.items():
    with safe_open(base_d / bsf, framework='pt', device='cpu') as bf, safe_open(cap_d / csf, framework='pt', device='cpu') as cf:
        for k in keys:
            tb, tc = bf.get_tensor(k).float(), cf.get_tensor(k).float()
            d = float((tc - tb).abs().max().item())
            if d > 1e-6:
                changed[k] = round(d, 6)
            else:
                unchanged += 1
rep = {'changed_count': len(changed), 'unchanged_count': unchanged, 'elapsed_s': round(time.time() - t0, 2), 'top_changed': sorted(changed.items(), key=lambda x: -x[1])[:30]}
pathlib.Path('${RELEASE_DIR}/thinkingcap_weight_diff_v6b.json').write_text(json.dumps(rep, indent=2) + '\n')
print(json.dumps({k: v for k, v in rep.items() if k != 'top_changed'}, indent=2))
"
    fi

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      SUMS="${RELEASE_DIR}/RELEASE_V6B_SHA256SUMS.txt"
      : > "${SUMS}.tmp"
      for art in "${FINAL_Q4RM}" "${SWIFT_Q4SC}" "${SWIFT_Q4SC}.json" "${DFLASH2_Q4D}" "${RELEASE_DIR}/thinkingcap_weight_diff_v6b.json"; do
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

log "=== Harmony V6-B ws2 Pipeline Done (DRY_RUN=${DRY_RUN}) ==="
