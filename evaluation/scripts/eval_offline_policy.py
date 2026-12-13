#!/usr/bin/env python3
"""Offline Policy Evaluator for Sim-to-Sim Transfer Gap Baseline (PIC: Anggota 8).

Evaluates a trained ONNX or SB3 (.zip) policy inside `SubmergedInspectEnv`
and exports `offline_eval_metrics.json` compatible with `evaluate_bag.py --offline-metrics`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RL_DIR = REPO_ROOT / "rl_training"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))


def _load_policy_fn(model_path: Path, algo: str) -> Callable[[np.ndarray], np.ndarray]:
    if model_path.suffix.lower() == ".onnx":
        import onnxruntime as ort

        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

        def _predict_onnx(obs: np.ndarray) -> np.ndarray:
            arr = np.asarray(obs, dtype=np.float32)[None, :]
            out = sess.run(None, {in_name: arr})[0]
            return np.asarray(out[0], dtype=np.float32)

        return _predict_onnx

    from stable_baselines3 import PPO, SAC

    cls = SAC if algo.lower() == "sac" else PPO
    model = cls.load(str(model_path), device="cpu")

    def _predict_sb3(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    return _predict_sb3


def evaluate_offline(
    model_path: Path,
    config_path: Path,
    algo: str = "sac",
    enable_dr: bool = True,
    n_episodes: int = 20,
    seed: int = 2000,
) -> Dict[str, Any]:
    from training.train import make_env

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    predict_fn = _load_policy_fn(model_path, algo)
    env = make_env(cfg["reward_weights"], enable_dr, cfg["env"], rank=0, seed=seed)()

    rewards: List[float] = []
    lengths: List[int] = []
    successes: List[float] = []
    collisions: List[float] = []
    struct_cols: List[float] = []
    fish_cols: List[float] = []
    station_errs: List[float] = []

    try:
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            ep_rew = 0.0
            ep_len = 0
            ep_dists: List[float] = []
            last_info: Dict[str, Any] = {}
            while not done:
                action = predict_fn(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_rew += float(reward)
                ep_len += 1
                dist = info.get("target_distance", info.get("dist_to_target"))
                if dist is not None:
                    ep_dists.append(float(dist))
                last_info = info
                done = bool(terminated or truncated)

            rewards.append(ep_rew)
            lengths.append(ep_len)
            successes.append(1.0 if last_info.get("is_success", False) else 0.0)
            collisions.append(1.0 if last_info.get("collision", False) else 0.0)
            struct_cols.append(1.0 if last_info.get("structure_collision", False) else 0.0)
            fish_cols.append(1.0 if last_info.get("fish_collision", False) else 0.0)
            if ep_dists:
                tail = ep_dists[-50:]
                station_errs.append(float(np.sqrt(np.mean(np.square(tail)))))
    finally:
        env.close()

    return {
        "model_path": str(model_path),
        "config_path": str(config_path),
        "enable_dr": enable_dr,
        "n_episodes": n_episodes,
        "mean_reward": round(float(np.mean(rewards)), 3),
        "std_reward": round(float(np.std(rewards)), 3),
        "mean_episode_length": round(float(np.mean(lengths)), 2),
        "success_rate": round(float(np.mean(successes)), 4),
        "collision_rate": round(float(np.mean(collisions)), 4),
        "structure_collision_rate": round(float(np.mean(struct_cols)), 4),
        "fish_collision_rate": round(float(np.mean(fish_cols)), 4),
        "station_keeping_rmse_m": round(float(np.mean(station_errs)), 5) if station_errs else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate offline RL policy in SubmergedInspectEnv")
    parser.add_argument("--model", type=str, required=True, help="Path to .onnx or SB3 .zip model")
    parser.add_argument(
        "--config",
        type=str,
        default=str(RL_DIR / "training" / "configs" / "v2_main.yaml"),
        help="Path to RL YAML config",
    )
    parser.add_argument("--algo", type=str, default="sac", choices=["sac", "ppo"])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--output", type=str, required=True, help="Output JSON file path")
    args = parser.parse_args()

    model_path = Path(args.model)
    config_path = Path(args.config)
    res = {
        "model": model_path.name,
        "eval_no_dr": evaluate_offline(model_path, config_path, args.algo, enable_dr=False, n_episodes=args.episodes, seed=args.seed),
        "eval_with_dr": evaluate_offline(model_path, config_path, args.algo, enable_dr=True, n_episodes=args.episodes, seed=args.seed + 500),
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

