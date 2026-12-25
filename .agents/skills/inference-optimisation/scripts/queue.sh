#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Serialized accelerator queue: runs bench.py on each config in order, one job at a time.
#   queue.sh ctl cand ctl                   # interleave controls around each candidate
#   BENCH_FLAGS="--long 131072" queue.sh cand
#   QUEUE_LOCK="$HOME/gpu.lock" queue.sh ctl cand ctl
#
# Patched from sybil-solutions/inference-optimisation-skill (MIT, fda968e):
#   - PR #4:  Unique run_id & log filename per position so `ctl cand ctl` never overwrites C1's log!
#   - PR #5:  Portable atomic `mkdir` PID-takeover lock fallback when `flock` is unavailable (macOS).
#   - PR #28: `flock -w` timeout + propagates non-zero exit status on any failed arm.
set -euo pipefail

lock=${QUEUE_LOCK:-/tmp/inference-hillclimb.lock}
timeout_s=${QUEUE_LOCK_TIMEOUT_S:-7200}

if command -v flock >/dev/null 2>&1; then
  exec 9>"$lock" || exit 1
  flock -w "$timeout_s" 9 || exit 1
else
  lockdir="${lock}.d"
  deadline=$(( $(date +%s) + timeout_s ))
  while ! mkdir "$lockdir" 2>/dev/null; do
    if [ -f "$lockdir/pid" ]; then
      holder=$(cat "$lockdir/pid" 2>/dev/null || true)
      if [ -n "$holder" ] && ! kill -0 "$holder" 2>/dev/null; then
        rm -rf "$lockdir"
        continue
      fi
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      echo "queue lock timeout: $lockdir" >&2
      exit 1
    fi
    sleep 2
  done
  echo "$$" > "$lockdir/pid"
  trap 'rm -rf "$lockdir"' EXIT INT TERM
fi

bench_py="${BENCH:-$(dirname "$0")/bench.py}"
group_ts=$(date +%Y%m%d-%H%M%S)
idx=0
status=0
for n in "$@"; do
  idx=$((idx + 1))
  run_id="${n}-${group_ts}-${idx}"
  log_file="runs-${run_id}.log"
  # shellcheck disable=SC2086
  if python3 "$bench_py" run "configs/${n}.json" --run-id "$run_id" ${BENCH_FLAGS:-} > "$log_file" 2>&1; then
    echo "passed $run_id ($log_file)"
  else
    rc=$?
    echo "failed $run_id (exit $rc). See $log_file" >&2
    status=1
  fi
done
exit "$status"
