#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Print real memory footprint (bytes) of a model server, for bench.py's memory watchdog.
#   mem.sh CONTAINER [auto|unified|nvidia|metal|android]
#
# Patched from sybil-solutions/inference-optimisation-skill (MIT, fda968e):
#   - PR #4:  Parses B / KiB / MiB / GiB units per line on Linux `drm-resident-*` (fixes 1024x undercount!).
#   - PR #14: POSIX dedup (Bash 3.2 safe, no `declare -A`) + Apple Metal `ioreg` branch.
#   - PR #30: Sums multi-row `nvidia-smi` entries per PID (`{s+=$2}`).
#   - Android SM8850 note: on Qualcomm Android (`q4-npu`), `VmRSS` excludes FastRPC `rpcmem` DMA-BUF slabs
#     (e.g., 7,142 MiB T1+T2 mapped while VmRSS = 50 MB). Use `mem.sh <pid> android` on-device to report
#     `VmRSS + (MemTotal - MemAvailable)` or parse engine-logged `T1 + T2` DMA-BUF MiB alongside `MemAvailable`.
set -euo pipefail
c=${1:?container_or_pid}; mode=${2:-auto}

if [ "$mode" = "android" ]; then
  rss_kb=$(awk '/^VmRSS:/{print $2}' "/proc/$c/status" 2>/dev/null || echo 0)
  dmabuf_b=0
  if [ -r /sys/kernel/dmabuf/buffers ]; then
    dmabuf_b=$(awk '{s+=$1} END{print s+0}' /sys/kernel/dmabuf/buffers 2>/dev/null || echo 0)
  fi
  echo $((rss_kb * 1024 + dmabuf_b))
  exit 0
fi

if [ "$mode" = "metal" ] || [ "$(uname -s)" = "Darwin" ]; then
  metal_b=$(ioreg -r -c IOAccelerator 2>/dev/null | awk -F= '/"In use system memory"/{gsub(/[^0-9]/,"",$2); s+=$2} END{print s+0}')
  rss_kb=$(ps -o rss= -p "$c" 2>/dev/null | awk '{s+=$1} END{print s+0}' || echo 0)
  echo $((metal_b + rss_kb * 1024))
  exit 0
fi

pids=$(docker top "$c" -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ')
[ -z "$pids" ] && { echo 0; exit 0; }
cid=$(docker inspect -f '{{.Id}}' "$c")
cg=$(ls -d /sys/fs/cgroup/system.slice/docker-"$cid".scope /sys/fs/cgroup/docker/"$cid" 2>/dev/null | head -1 || true)
anon=$(awk '/^anon /{print $2}' "$cg/memory.stat" 2>/dev/null || echo 0)
gpu=0
if [ "$mode" != "unified" ] && command -v nvidia-smi >/dev/null 2>&1; then
  for p in $pids; do
    m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits \
        | awk -F', ' -v p="$p" '$1==p{s+=$2} END{print s+0}')
    gpu=$((gpu + m * 1048576))
  done
else
  seen=" "
  for p in $pids; do
    for f in /proc/"$p"/fdinfo/*; do
      [ -r "$f" ] || continue
      id=$(awk '/drm-client-id/{print $2}' "$f" 2>/dev/null) || continue
      [ -z "$id" ] && continue
      case "$seen" in *" $id "*) continue ;; esac
      seen="$seen$id "
      bytes=$(awk '/^drm-resident-/{
        val=$2; unit=$3;
        if (unit ~ /^GiB/) val *= 1073741824;
        else if (unit ~ /^MiB/) val *= 1048576;
        else if (unit ~ /^KiB/) val *= 1024;
        s += val
      } END{printf "%.0f\n", s+0}' "$f")
      gpu=$((gpu + bytes))
    done
  done
fi
echo $((gpu + ${anon:-0}))
