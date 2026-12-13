"""Evaluate both Kaggle v3 PPO checkpoints on the same randomized scenarios."""
import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO

from envs import SubmergedInspectEnv

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parent / "evaluation/results/anggota_3"


def load_policy(path, env):
    # Discard training state serialized by Python 3.13 / NumPy 2 on Kaggle.
    overrides = dict.fromkeys((
        "_last_obs", "_last_episode_starts", "_last_original_obs",
        "ep_info_buffer", "ep_success_buffer", "lr_schedule",
    ))
    overrides.update(observation_space=env.observation_space,
                     action_space=env.action_space, clip_range=0.2)
    return PPO.load(path, device="cpu", custom_objects=overrides)


def evaluate(seed, writer):
    folder = ROOT / f"checkpoints/kaggle_v3/inspect_policy_v2_main_ppo_dr1_s{seed}"
    cfg = yaml.safe_load((folder / "run_config.yaml").read_text())
    env = SubmergedInspectEnv(config=cfg["env"], reward_weights=cfg["reward_weights"],
                              enable_dr=True)
    try:
        model = load_policy(folder / "best_model.zip", env)
        if model.seed != seed:
            raise ValueError(f"Unexpected model seed in {folder}")
        for scenario in range(3000, 3020):
            obs, _ = env.reset(seed=scenario)
            squared_errors = []
            for step in range(1, cfg["env"]["max_steps"] + 1):
                action, _ = model.predict(obs, deterministic=True)
                if action.shape != (4,) or not np.isfinite(action).all():
                    raise ValueError("Invalid PPO action")
                obs, _, done, truncated, info = env.step(action)
                if info["phase"] == "STATION_KEEP":
                    squared_errors.append(info["target_distance"] ** 2)
                if done or truncated:
                    break
            writer.writerow([
                seed, scenario, info["scenario_type"], int(info["is_success"]),
                int(info["structure_collision"]), int(info["fish_collision"]),
                step, len(squared_errors), sum(squared_errors),
            ])
    finally:
        env.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "ppo_dr.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model_seed", "scenario_seed", "scenario", "success",
                         "structure_collision", "fish_collision", "steps",
                         "station_samples", "station_squared_error_m2"])
        for seed in (42, 101):
            evaluate(seed, writer)
