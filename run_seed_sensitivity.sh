#!/bin/bash
# run_seed_sensitivity.sh — local wrapper for seed-sensitivity batch runs.
#
# Sets MPLBACKEND=Agg, optional CPU frequency cap (thermal / reproducibility),
# and forwards env-based defaults to run_seed_sensitivity.py.
#
# Run as your normal user with conda/venv active (nibabel and deps on PATH).
# Do NOT run: sudo ./run_seed_sensitivity.sh
# The script may prompt for sudo only to write cpufreq scaling_max_freq (glob tee).
#
# Usage (from repo root; you may chmod +x this file):
#   ./run_seed_sensitivity.sh
#   CPU_CAP_MHZ=2500 ./run_seed_sensitivity.sh
#   SMOKE=1 ./run_seed_sensitivity.sh
#   RUN_MODE=smoke ./run_seed_sensitivity.sh
#
# Extra CLI flags are passed through, e.g.:
#   ./run_seed_sensitivity.sh --mock
#   SMOKE=1 ./run_seed_sensitivity.sh --viz-run 0 --viz-subject H_001
#
# Environment (defaults match run_seed_sensitivity.py):
#   N, SEED, TOLERANCE, DATA_DIR, SAMPLING_DIR, OUTPUT, METRICS, LETTERS
#   PYTHON (default: python3 on PATH) — interpreter for run_seed_sensitivity.py
#   CPU_CAP_MHZ (default 3000) — cap all CPUs via scaling_max_freq (kHz)
#   SMOKE=1 or RUN_MODE=smoke — N=5, OUTPUT=seed_sensitivity_out_smoke

set -u

export MPLBACKEND=Agg

PYTHON="${PYTHON:-python3}"
if ! command -v "${PYTHON}" >/dev/null 2>&1; then
  echo "run_seed_sensitivity.sh: ${PYTHON} not found in PATH (activate conda/venv first)" >&2
  exit 1
fi

FREQ_CAP_ENABLED=0
FREQ_SYSFS=/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq
FREQ_HW_MAX=/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq
ORIGINAL_FREQ=""
CPU_CAP_KHZ=""

_freq_ghz() {
  awk -v khz="$1" 'BEGIN { printf "%.2f", khz / 1000000 }'
}

restore_cpu_freq() {
  if [[ "${FREQ_CAP_ENABLED}" -eq 0 ]]; then
    return 0
  fi
  if echo "${ORIGINAL_FREQ}" | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq > /dev/null 2>&1; then
    echo "run_seed_sensitivity.sh: CPU frequency restored to $(_freq_ghz "${ORIGINAL_FREQ}") GHz" >&2
  fi
  FREQ_CAP_ENABLED=0
}

if [[ -r "${FREQ_SYSFS}" ]] && [[ -r "${FREQ_HW_MAX}" ]]; then
  ORIGINAL_FREQ="$(cat "${FREQ_HW_MAX}")"
  cpu_cap_mhz="${CPU_CAP_MHZ:-3000}"
  CPU_CAP_KHZ=$((cpu_cap_mhz * 1000))
  echo "run_seed_sensitivity.sh: hardware CPU max $(_freq_ghz "${ORIGINAL_FREQ}") GHz; capping at $(_freq_ghz "${CPU_CAP_KHZ}") GHz (${cpu_cap_mhz} MHz)" >&2
  if echo "${CPU_CAP_KHZ}" | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq > /dev/null 2>&1; then
    FREQ_CAP_ENABLED=1
    trap restore_cpu_freq EXIT
  else
    echo "run_seed_sensitivity.sh: CPU cap not available (sudo denied or missing); continuing without cap" >&2
    FREQ_CAP_ENABLED=0
  fi
else
  echo "run_seed_sensitivity.sh: cpufreq sysfs not available; continuing without CPU cap" >&2
  FREQ_CAP_ENABLED=0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}" || exit 1

if [[ "${SMOKE:-}" == "1" ]] || [[ "${RUN_MODE:-}" == "smoke" ]]; then
  N="${N:-5}"
  OUTPUT="${OUTPUT:-seed_sensitivity_out_smoke}"
else
  N="${N:-100}"
  OUTPUT="${OUTPUT:-seed_sensitivity_out}"
fi

SEED="${SEED:-42}"
TOLERANCE="${TOLERANCE:-0.1}"
DATA_DIR="${DATA_DIR:-Data}"
SAMPLING_DIR="${SAMPLING_DIR:-Data_sampling}"
METRICS="${METRICS:-ncc}"
LETTERS="${LETTERS:-A,D,E}"

exec "${PYTHON}" run_seed_sensitivity.py \
  --N "${N}" \
  --seed "${SEED}" \
  --tolerance "${TOLERANCE}" \
  --data-dir "${DATA_DIR}" \
  --sampling-dir "${SAMPLING_DIR}" \
  --output "${OUTPUT}" \
  --metrics "${METRICS}" \
  --letters "${LETTERS}" \
  "$@"