#!/usr/bin/env bash
# Background 30s GPU + disk + clock-throttle telemetry monitor and zombie VRAM sweeper.
# Usage:
#   bash harness/gpu_monitor.sh sweep              # kill orphaned GPU procs & assert <500 MiB VRAM
#   bash harness/gpu_monitor.sh daemon OUT_CSV     # run 30s telemetry logger in background
set -euo pipefail

CMD="${1:-sweep}"

sweep_zombies() {
  local pids
  pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' || true)"
  if [ -n "$pids" ]; then
    echo "[gpu_monitor] Sweeping compute PIDs: $pids"
    for p in $pids; do
      kill -TERM "$p" 2>/dev/null || true
    done
    sleep 3
    pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' || true)"
    for p in $pids; do
      kill -KILL "$p" 2>/dev/null || true
    done
    sleep 2
  fi
  local used_mib
  used_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  echo "[gpu_monitor] GPU VRAM after sweep: ${used_mib} MiB"
  if [ "${used_mib:-99999}" -gt 500 ]; then
    echo "[gpu_monitor] ERROR: VRAM still > 500 MiB (${used_mib} MiB)" >&2
    nvidia-smi >&2
    exit 1
  fi
}

run_daemon() {
  local out_csv="${1:-/mnt/nvme/results/gpu_health.csv}"
  mkdir -p "$(dirname "$out_csv")"
  if [ ! -f "$out_csv" ]; then
    echo "utc_ts,temp_c,power_w,sm_mhz,mem_mhz,vram_mib,gpu_util_pct,throttle_reasons,nvme_used_pct" > "$out_csv"
  fi
  while true; do
    local ts nvme_pct gpu_row
    ts="$(date -u +%FT%TZ)"
    nvme_pct="$(df --output=pcent /mnt/nvme 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
    gpu_row="$(nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used,utilization.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo "NA,NA,NA,NA,NA,NA,NA")"
    echo "${ts},${gpu_row},${nvme_pct}" >> "$out_csv"
    sleep 30
  done
}

case "$CMD" in
  sweep) sweep_zombies ;;
  daemon) run_daemon "${2:-/mnt/nvme/results/gpu_health.csv}" ;;
  *) echo "Usage: $0 {sweep|daemon OUT_CSV}" >&2; exit 2 ;;
esac
