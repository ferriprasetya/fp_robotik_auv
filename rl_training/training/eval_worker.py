"""Deterministic offline evaluator for RL Worker checkpoints (.zip) and ONNX policies.

Standardized to match the 30-episode deterministic oil_rig benchmark (seeds 1000..1029,
enable_dr=False) reported in TRAINING_PLAN.md so Worker 1 (s42), Worker 2 (s101),
and Worker 7 (s202) can be compared apple-to-apple for mean +/- std reporting.

Examples:
    python training/eval_worker.py \
        --model checkpoints/inspect_policy_v2_main_sac_dr1_s101/best_model.zip \
        --episodes 30 --seed-start 1000 --no-dr

    python training/eval_worker.py \
        --model ../ros2_ws/src/auv_autonomy/models/inspect_policy_s101.onnx \
        --config training/configs/v2_main.yaml \
        --episodes 30 --seed-start 1000 --no-dr
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any, Callable, Optional

import numpy as np
import yaml

RL_TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(RL_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(RL_TRAINING_DIR))

from envs import SubmergedInspectEnv  # noqa: E402


@dataclass
class EpisodeMetrics:
    seed: int
    scenario_type: str
    steps: int
    total_reward: float
    is_success: bool
    collision: bool
    structure_collision: bool
    fish_collision: bool
    timeout: bool
    final_target_distance: float
    max_station_keep_time: float
    station_keep_mean_error: Optional[float]


def _infer_algo(model_path: Path, explicit_algo: Optional[str]) -> str:
    if explicit_algo is not None:
        return explicit_algo.lower()
    cfg_path = model_path.parent / 'run_config.yaml'
    if cfg_path.exists():
        with open(cfg_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
        if 'algorithm' in cfg:
            return str(cfg['algorithm']).lower()
    return 'ppo' if 'ppo' in str(model_path).lower() else 'sac'


def _load_policy(
    model_path: Path,
    algo: Optional[str],
    device: str,
) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    """Load an SB3 (.zip) or ONNX (.onnx) policy and return a deterministic predictor."""
    suffix = model_path.suffix.lower()
    if suffix == '.onnx':
        import onnxruntime as ort  # noqa: PLC0415

        session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name

        def _predict_onnx(obs: np.ndarray) -> np.ndarray:
            batch = np.asarray(obs, dtype=np.float32)[None, :]
            action = session.run([output_name], {input_name: batch})[0][0]
            return np.asarray(action, dtype=np.float32)

        return _predict_onnx, 'onnx'

    from stable_baselines3 import PPO, SAC  # noqa: PLC0415

    resolved_algo = _infer_algo(model_path, algo)
    cls = SAC if resolved_algo == 'sac' else PPO
    sb3_model = cls.load(str(model_path), device=device)

    def _predict_sb3(obs: np.ndarray) -> np.ndarray:
        action, _ = sb3_model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    return _predict_sb3, resolved_algo


def _load_eval_config(model_path: Path, config_arg: Optional[str]) -> dict[str, Any]:
    """Load env/reward configuration from explicit --config, sibling run_config.yaml, or v2_main."""
    if config_arg is not None:
        cfg_path = Path(config_arg)
    else:
        sibling_cfg = model_path.parent / 'run_config.yaml'
        cfg_path = (
            sibling_cfg
            if sibling_cfg.exists()
            else Path(__file__).resolve().parent / 'configs' / 'v2_main.yaml'
        )
    with open(cfg_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def evaluate_policy(
    model_path: Path,
    cfg: dict[str, Any],
    episodes: int = 30,
    seed_start: int = 1000,
    enable_dr: bool = False,
    algo: Optional[str] = None,
    device: str = 'cpu',
) -> dict[str, Any]:
    """Run deterministic offline rollouts and aggregate benchmark metrics."""
    predict_fn, backend = _load_policy(model_path, algo=algo, device=device)
    env_cfg = dict(cfg.get('env', {}))
    reward_weights = cfg.get('reward_weights')

    env = SubmergedInspectEnv(
        reward_weights=reward_weights,
        enable_dr=enable_dr,
        config=env_cfg,
    )

    episode_results: list[EpisodeMetrics] = []
    try:
        for i in range(episodes):
            ep_seed = seed_start + i
            obs, info = env.reset(seed=ep_seed)
            done = False
            ep_reward = 0.0
            steps = 0
            max_sk_time = 0.0
            sk_errors: list[float] = []
            last_info = info

            while not done:
                action = predict_fn(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += float(reward)
                steps += 1
                last_info = info
                max_sk_time = max(max_sk_time, float(info.get('station_keep_time', 0.0)))
                if str(info.get('phase', '')).upper() == 'STATION_KEEP':
                    sk_errors.append(float(info.get('target_distance', 0.0)))
                done = bool(terminated or truncated)

            is_success = bool(last_info.get('is_success', False))
            collision = bool(last_info.get('collision', False))
            timeout = not is_success and not collision
            episode_results.append(
                EpisodeMetrics(
                    seed=ep_seed,
                    scenario_type=str(last_info.get('scenario_type', 'unknown')),
                    steps=steps,
                    total_reward=ep_reward,
                    is_success=is_success,
                    collision=collision,
                    structure_collision=bool(last_info.get('structure_collision', False)),
                    fish_collision=bool(last_info.get('fish_collision', False)),
                    timeout=timeout,
                    final_target_distance=float(last_info.get('target_distance', 0.0)),
                    max_station_keep_time=max_sk_time,
                    station_keep_mean_error=float(np.mean(sk_errors)) if sk_errors else None,
                )
            )
    finally:
        env.close()

    rewards = np.array([e.total_reward for e in episode_results], dtype=np.float64)
    final_dists = np.array([e.final_target_distance for e in episode_results], dtype=np.float64)
    sk_means = [
        e.station_keep_mean_error
        for e in episode_results
        if e.station_keep_mean_error is not None
    ]

    successes = sum(1 for e in episode_results if e.is_success)
    collisions = sum(1 for e in episode_results if e.collision)
    structure_collisions = sum(1 for e in episode_results if e.structure_collision)
    fish_collisions = sum(1 for e in episode_results if e.fish_collision)
    timeouts = sum(1 for e in episode_results if e.timeout)

    summary: dict[str, Any] = {
        'model': str(model_path),
        'backend': backend,
        'world_mode': env_cfg.get('world_mode', 'oil_rig'),
        'enable_dr': enable_dr,
        'episodes': episodes,
        'seed_range': [seed_start, seed_start + episodes - 1],
        'successes': successes,
        'success_rate_pct': round(100.0 * successes / max(1, episodes), 2),
        'collisions': collisions,
        'collision_rate_pct': round(100.0 * collisions / max(1, episodes), 2),
        'structure_collisions': structure_collisions,
        'fish_collisions': fish_collisions,
        'timeouts': timeouts,
        'reward_mean': round(float(np.mean(rewards)), 2),
        'reward_std': round(float(np.std(rewards)), 2),
        'final_distance_mean_m': round(float(np.mean(final_dists)), 4),
        'station_keep_error_mean_m': round(float(np.mean(sk_means)), 4) if sk_means else None,
        'station_keep_episodes': len(sk_means),
        'per_episode': [asdict(e) for e in episode_results],
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Deterministic offline evaluation for RL Worker checkpoints / ONNX models'
    )
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to SB3 .zip checkpoint or exported .onnx model',
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Optional YAML config (defaults to sibling run_config.yaml or v2_main.yaml)',
    )
    parser.add_argument('--algo', type=str, choices=['sac', 'ppo'], default=None)
    parser.add_argument('--episodes', type=int, default=30, help='Number of evaluation episodes')
    parser.add_argument('--seed-start', type=int, default=1000, help='Starting episode seed')
    parser.add_argument(
        '--dr',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Enable/disable domain randomization during eval (default: --no-dr)',
    )
    parser.add_argument('--device', type=str, default='cpu', help='PyTorch device for SB3 eval')
    parser.add_argument(
        '--output-json',
        type=str,
        default=None,
        help='Optional path to write full JSON summary',
    )
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f'Model not found: {model_path}')

    cfg = _load_eval_config(model_path, args.config)
    summary = evaluate_policy(
        model_path=model_path,
        cfg=cfg,
        episodes=args.episodes,
        seed_start=args.seed_start,
        enable_dr=args.dr,
        algo=args.algo,
        device=args.device,
    )

    print(
        f"[Eval] model={model_path.name} ({summary['backend']}) | "
        f"world={summary['world_mode']} | dr={summary['enable_dr']} | "
        f"seeds={summary['seed_range'][0]}..{summary['seed_range'][1]}"
    )
    print(
        f"  Success    : {summary['successes']}/{summary['episodes']} "
        f"({summary['success_rate_pct']:.1f}%)"
    )
    print(
        f"  Collisions : {summary['collisions']}/{summary['episodes']} "
        f"(structure={summary['structure_collisions']}, fish={summary['fish_collisions']})"
    )
    print(f"  Timeouts   : {summary['timeouts']}/{summary['episodes']}")
    print(f"  Reward     : {summary['reward_mean']:.2f} +/- {summary['reward_std']:.2f}")
    sk_err = summary['station_keep_error_mean_m']
    sk_text = f"{sk_err:.4f} m ({summary['station_keep_episodes']} eps)" if sk_err is not None else 'N/A'
    print(f"  StationKeep: {sk_text} | Final dist mean: {summary['final_distance_mean_m']:.4f} m")

    if args.output_json:
        out_path = Path(args.output_json).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        print(f"[Saved] {out_path}")


if __name__ == '__main__':
    main()

