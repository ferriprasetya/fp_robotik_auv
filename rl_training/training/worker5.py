"""Run from rl_training with .venv/Scripts/python training/worker5.py."""
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "worker5"


def train(seed, device, smoke=False):
    tag = "smoke_a3" if smoke else "v2_main"
    name = f"inspect_policy_{tag}_ppo_dr1_s{seed}"
    folder = ROOT / "checkpoints" / name
    steps = 20000 if smoke else 2000000
    if folder.exists():
        raise FileExistsError(f"Preserving existing run {folder}")
    cmd = [sys.executable, "-u", "training/train.py", "--config",
           "training/configs/v2_main.yaml", "--algo", "ppo", "--seed", str(seed),
           "--dr", "--n-envs", "8", "--device", device, "--total-timesteps", str(steps),
           "--run-tag", tag]
    with (LOG / f"{name}.log").open("x") as log, subprocess.Popen(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as proc:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if line.startswith(("[", "Using", "Eval num_timesteps", "Success rate")):
                print(line, end="", flush=True)
        if proc.wait():
            raise RuntimeError((LOG / f"{name}.log").read_text()[-3000:])
    return folder


def verify(folder, seed, steps):
    import yaml
    import numpy as np
    from stable_baselines3 import PPO

    cfg = yaml.safe_load((folder / "run_config.yaml").read_text())
    expected = dict(seed=seed, algorithm="ppo", enable_dr=True, n_envs=8, total_timesteps=steps)
    if any(cfg[k] != v for k, v in expected.items()):
        raise ValueError(folder)
    model = PPO.load(folder / "best_model.zip", device="cpu")
    action, _ = model.predict(np.zeros(40, dtype=np.float32), deterministic=True)
    if action.shape != (4,) or not np.isfinite(action).all() or model.seed != seed:
        raise ValueError("Invalid policy")
    if PPO.load(folder / "final_model.zip", device="cpu").num_timesteps < steps:
        raise ValueError("Incomplete training")
    with np.load(folder / "eval_logs/evaluations.npz") as data:
        rewards = data["results"].mean(axis=1)
        if not np.isfinite(rewards).all() or data["timesteps"][-1] < steps:
            raise ValueError("Incomplete evaluations")
        print(folder.name, "best mean reward", rewards.max(), "at",
              data["timesteps"][rewards.argmax()], flush=True)


if __name__ == "__main__":
    LOG.mkdir(parents=True, exist_ok=True)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    device = parser.parse_args().device
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable GPU in Kaggle Settings")
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(hardware, flush=True)
    verify(train(42, device, smoke=True), 42, 20000)
    runs = []
    for seed in (42, 101):
        folder = train(seed, device)
        verify(folder, seed, 2000000)
        runs.append(folder)
    with ZipFile(ROOT / "checkpoints/worker5_ppo.zip", "x") as archive:
        archive.writestr("device.txt", f"{device} | {hardware} | torch {torch.__version__}")
        for folder in runs:
            for file in ("best_model.zip", "run_config.yaml", "eval_logs/evaluations.npz"):
                archive.write(folder / file, f"{folder.name}/{file}")
