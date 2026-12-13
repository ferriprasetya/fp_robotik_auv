#!/usr/bin/env bash
# Standardized ROS 2 Bag Recorder for E1-E4 Quantitative Experiments (PIC: Anggota 8)
# Usage:
#   ./evaluation/scripts/record_experiment_bag.sh <scenario:E1|E2|E3|E4> <controller:sac|ppo|pid|sac_nodr> <trial:01..10> [duration_sec]
#
# Example:
#   ./evaluation/scripts/record_experiment_bag.sh E2 sac 01 120

set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <scenario:E1|E2|E3|E4> <controller:sac|ppo|pid|sac_nodr> <trial:01..10> [duration_sec]"
  exit 1
fi

SCENARIO="$1"
CONTROLLER="$2"
TRIAL="$3"
DURATION="${4:-0}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${REPO_ROOT}/evaluation/bags/${SCENARIO}/${CONTROLLER}/trial_${TRIAL}"
mkdir -p "$(dirname "${OUT_DIR}")"

if [[ -e "${OUT_DIR}" ]]; then
  echo "[Error] Bag path already exists: ${OUT_DIR}"
  exit 1
fi

TOPICS=(
  /clock
  /odom/filtered
  /target_pose
  /fsm/state
  /mission/markers
  /inspect_surface
  /cmd_wrench
  /thrusters/pwm
  /sonar
  /lidar/points
  /scan
  /tf
  /tf_static
)

echo "[Record] Scenario=${SCENARIO} | Controller=${CONTROLLER} | Trial=${TRIAL}"
echo "[Record] Output: ${OUT_DIR}"

CMD=(ros2 bag record -o "${OUT_DIR}" --use-sim-time "${TOPICS[@]}")

if [[ "${DURATION}" -gt 0 ]]; then
  echo "[Record] Auto-stopping after ${DURATION}s..."
  timeout -s INT "${DURATION}" "${CMD[@]}" || true
else
  echo "[Record] Press Ctrl+C to stop recording."
  "${CMD[@]}"
fi

echo "[Record] Done. Evaluate with:"
echo "  python3 evaluation/scripts/evaluate_bag.py --bag ${OUT_DIR} --world oil_rig"

