#!/usr/bin/env bash
# End-to-end local runner for RL Worker 2 (Anggota 5 — Main SAC Seed 101, --dr)
#
# Usage (from repo root or rl_training/):
#   bash rl_training/training/run_worker2_a5.sh
#
# Optional flags:
#   --n-envs 4               Parallel environments (default: 4)
#   --device auto            PyTorch device: auto | cuda | cpu (default: auto)
#   --total-timesteps 1200000 Override total timesteps (default: 1200000 from v2_main.yaml)
#   --resume PATH            Resume from an existing SB3 .zip checkpoint
#   --wandb                  Enable Weights & Biases logging
#   --skip-train             Skip training; only run 30-episode eval + ONNX export
#   --eval-episodes 30       Number of deterministic eval episodes (default: 30)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${RL_DIR}/.." && pwd)"

CONFIG_PATH="${RL_DIR}/training/configs/v2_main.yaml"
RUN_NAME="inspect_policy_v2_main_sac_dr1_s101"
CKPT_DIR="${RL_DIR}/checkpoints/${RUN_NAME}"
ONNX_OUT="${REPO_ROOT}/ros2_ws/src/auv_autonomy/models/inspect_policy_s101.onnx"

N_ENVS=4
DEVICE="auto"
TOTAL_TIMESTEPS=""
RESUME_PATH=""
USE_WANDB=0
SKIP_TRAIN=0
EVAL_EPISODES=30

while [[ $# -gt 0 ]]; do
  case "$1" in
    --n-envs) N_ENVS="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --total-timesteps) TOTAL_TIMESTEPS="$2"; shift 2 ;;
    --resume) RESUME_PATH="$2"; shift 2 ;;
    --wandb) USE_WANDB=1; shift ;;
    --skip-train) SKIP_TRAIN=1; shift ;;
    --eval-episodes) EVAL_EPISODES="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "[Error] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

cd "${RL_DIR}"

# 1. Setup / activate virtualenv
if [[ ! -d "${RL_DIR}/.venv" ]]; then
  echo "[Setup] Creating Python virtualenv at ${RL_DIR}/.venv ..."
  python3 -m venv "${RL_DIR}/.venv"
  # shellcheck disable=SC1091
  source "${RL_DIR}/.venv/bin/activate"
  pip install --upgrade pip
  pip install -r "${RL_DIR}/requirements.txt"
else
  # shellcheck disable=SC1091
  source "${RL_DIR}/.venv/bin/activate"
fi

# 2. Hardware & environment pre-flight check
echo "============================================================"
echo "  RL Worker 2 (Anggota 5) — Main SAC Seed 101 (--dr)"
echo "============================================================"
python - <<'PY'
import os
import torch
from envs import SubmergedInspectEnv

cuda_ok = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "None (CPU)"
print(f"[Hardware] CPU cores: {os.cpu_count()} | CUDA: {cuda_ok} | Device: {gpu_name}")

env = SubmergedInspectEnv(
    enable_dr=True,
    config={"world_mode": "oil_rig", "enable_lidar": True, "enable_fish": True},
)
obs, info = env.reset(seed=101)
assert obs.shape == (40,), f"Expected 40-dim obs, got {obs.shape}"
env.close()
print(f"[EnvCheck] OK | world={info['world_mode']} | obs_dim={obs.shape[0]}")
PY

# 3. Training
if [[ "${SKIP_TRAIN}" -eq 0 ]]; then
  TRAIN_ARGS=(
    training/train.py
    --config "${CONFIG_PATH}"
    --algo sac
    --seed 101
    --dr
    --n-envs "${N_ENVS}"
    --device "${DEVICE}"
  )
  if [[ -n "${TOTAL_TIMESTEPS}" ]]; then
    TRAIN_ARGS+=(--total-timesteps "${TOTAL_TIMESTEPS}")
  fi
  if [[ -n "${RESUME_PATH}" ]]; then
    TRAIN_ARGS+=(--resume "${RESUME_PATH}")
  fi
  if [[ "${USE_WANDB}" -eq 1 ]]; then
    TRAIN_ARGS+=(--wandb)
  fi

  echo "[Train] Running: python ${TRAIN_ARGS[*]}"
  echo "[Tip]   Monitor in another terminal: tensorboard --logdir ${RL_DIR}/logs/tensorboard"
  python "${TRAIN_ARGS[@]}"
else
  echo "[Train] Skipped (--skip-train)"
fi

# 4. Deterministic 30-episode evaluation (oil_rig, --no-dr, seeds 1000..1029)
BEST_MODEL="${CKPT_DIR}/best_model.zip"
FINAL_MODEL="${CKPT_DIR}/final_model.zip"

if [[ -f "${BEST_MODEL}" ]]; then
  echo "[Eval] Evaluating best_model.zip (${EVAL_EPISODES} deterministic episodes)..."
  python training/eval_worker.py \
    --model "${BEST_MODEL}" \
    --algo sac \
    --episodes "${EVAL_EPISODES}" \
    --seed-start 1000 \
    --no-dr \
    --output-json "${CKPT_DIR}/eval_best_s101.json"
else
  echo "[Warn] ${BEST_MODEL} not found, skipping best_model evaluation."
fi

if [[ -f "${FINAL_MODEL}" ]]; then
  echo "[Eval] Evaluating final_model.zip (${EVAL_EPISODES} deterministic episodes)..."
  python training/eval_worker.py \
    --model "${FINAL_MODEL}" \
    --algo sac \
    --episodes "${EVAL_EPISODES}" \
    --seed-start 1000 \
    --no-dr \
    --output-json "${CKPT_DIR}/eval_final_s101.json"
fi

# 5. Export best_model.zip to ONNX + verify
EXPORT_SRC="${BEST_MODEL}"
if [[ ! -f "${EXPORT_SRC}" && -f "${FINAL_MODEL}" ]]; then
  EXPORT_SRC="${FINAL_MODEL}"
fi

if [[ -f "${EXPORT_SRC}" ]]; then
  echo "[Export] Exporting ${EXPORT_SRC} -> ${ONNX_OUT}"
  python training/export_onnx.py \
    --model "${EXPORT_SRC}" \
    --algo sac \
    --output "${ONNX_OUT}"

  echo "[Eval] Verifying exported ONNX on ${EVAL_EPISODES} deterministic episodes..."
  python training/eval_worker.py \
    --model "${ONNX_OUT}" \
    --config "${CONFIG_PATH}" \
    --episodes "${EVAL_EPISODES}" \
    --seed-start 1000 \
    --no-dr \
    --output-json "${CKPT_DIR}/eval_onnx_s101.json"
else
  echo "[Error] Neither best_model.zip nor final_model.zip found in ${CKPT_DIR}" >&2
  exit 1
fi

echo "============================================================"
echo "[Done] Worker 2 (Anggota 5 — SAC Seed 101) selesai!"
echo "  Checkpoints : ${CKPT_DIR}"
echo "  ONNX output : ${ONNX_OUT}"
echo "  Next steps  :"
echo "    1. Catat metrik di TRAINING_PLAN.md (baris RL Worker 2)"
echo "    2. Upload best_model.zip & run_config.yaml ke Google Drive tim (JANGAN commit .zip/logs)"
echo "    3. Commit & push inspect_policy_s101.onnx + TRAINING_PLAN.md"
echo "============================================================"

