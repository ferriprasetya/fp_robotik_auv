"""Training entry point for SAC / PPO inspect_policy (PIC: Anggota 6).

Supports TensorBoard (default, local) and optional Weights & Biases (W&B) tracking.
Run TensorBoard with:
    tensorboard --logdir rl_training/logs/tensorboard
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Callable, Dict

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
import yaml

RL_TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(RL_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(RL_TRAINING_DIR))

from envs import SubmergedInspectEnv  # noqa: E402


def make_env(
    reward_weights: Dict[str, float],
    enable_dr: bool,
    rank: int,
    seed: int,
) -> Callable[[], Monitor]:
    """Create a monitored SubmergedInspectEnv factory for vectorized training."""

    def _init() -> Monitor:
        env = SubmergedInspectEnv(
            reward_weights=reward_weights,
            enable_dr=enable_dr,
        )
        env.reset(seed=seed + rank)
        return Monitor(env, info_keywords=('is_success', 'collision', 'waypoint_index'))

    return _init


def build_model(
    algo: str,
    env: Any,
    cfg: Dict[str, Any],
    tb_dir: Path,
    seed: int,
    device: str,
):
    """Instantiate SB3 SAC or PPO model from YAML config."""
    hp = cfg['hyperparams']
    net_arch = hp.get('net_arch', [256, 256])

    common_kwargs: Dict[str, Any] = {
        'policy': 'MlpPolicy',
        'env': env,
        'learning_rate': float(hp.get('learning_rate', 3e-4)),
        'gamma': float(hp.get('gamma', 0.99)),
        'tensorboard_log': str(tb_dir),
        'seed': seed,
        'device': device,
        'verbose': 1,
    }

    if algo == 'sac':
        return SAC(
            **common_kwargs,
            batch_size=int(hp.get('batch_size', 256)),
            buffer_size=int(hp.get('buffer_size', 300_000)),
            learning_starts=int(hp.get('learning_starts', 5_000)),
            tau=float(hp.get('tau', 0.005)),
            ent_coef=hp.get('ent_coef', 'auto'),
            gradient_steps=int(hp.get('gradient_steps', 2)),
            policy_kwargs={'net_arch': net_arch},
        )

    if algo == 'ppo':
        return PPO(
            **common_kwargs,
            batch_size=int(hp.get('batch_size', 256)),
            n_steps=int(hp.get('n_steps', 2048)),
            n_epochs=int(hp.get('n_epochs', 10)),
            clip_range=float(hp.get('clip_range', 0.2)),
            gae_lambda=float(hp.get('gae_lambda', 0.95)),
            ent_coef=float(hp.get('ppo_ent_coef', 0.005)),
            policy_kwargs={'net_arch': {'pi': net_arch, 'vf': net_arch}},
        )

    raise ValueError(f"Unsupported algorithm '{algo}'. Choose 'sac' or 'ppo'.")


def main() -> None:
    parser = argparse.ArgumentParser(description='Train AUV Inspection RL Policy')
    parser.add_argument(
        '--config',
        type=str,
        default=str(Path(__file__).resolve().parent / 'configs' / 'default_config.yaml'),
    )
    parser.add_argument('--seed', type=int, default=None, help='Override random seed')
    parser.add_argument('--algo', type=str, choices=['sac', 'ppo'], default=None)
    parser.add_argument('--total-timesteps', type=int, default=None, help='Override total_timesteps')
    parser.add_argument('--n-envs', type=int, default=4, help='Number of parallel environments')
    parser.add_argument('--device', type=str, default='auto', help='PyTorch device (auto, cpu, cuda)')
    parser.add_argument(
        '--dr',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='Override enable_dr (--dr / --no-dr) for ablation',
    )
    parser.add_argument('--wandb', action='store_true', help='Enable W&B tracking')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    algo = (args.algo or cfg['algorithm']).lower()
    seed = args.seed if args.seed is not None else int(cfg['seed'])
    total_timesteps = args.total_timesteps or int(cfg['total_timesteps'])
    enable_dr = cfg['enable_dr'] if args.dr is None else args.dr
    set_random_seed(seed)

    tb_dir = RL_TRAINING_DIR / cfg['tracking']['tensorboard_log_dir']
    tb_dir.mkdir(parents=True, exist_ok=True)

    wandb_cfg = cfg['tracking']['wandb']
    use_wandb = args.wandb or bool(wandb_cfg.get('enabled', False))
    run_name = f"{wandb_cfg['run_name_prefix']}_{algo}_dr{int(enable_dr)}_s{seed}"

    ckpt_dir = RL_TRAINING_DIR / 'checkpoints' / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resolved_cfg = {
        **cfg,
        'algorithm': algo,
        'seed': seed,
        'total_timesteps': total_timesteps,
        'enable_dr': enable_dr,
        'n_envs': args.n_envs,
    }
    with open(ckpt_dir / 'run_config.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(resolved_cfg, f, sort_keys=False)

    wandb_run = None
    if use_wandb:
        import wandb  # noqa: PLC0415

        wandb_run = wandb.init(
            project=wandb_cfg['project'],
            entity=wandb_cfg.get('entity'),
            name=run_name,
            config=resolved_cfg,
            sync_tensorboard=True,
        )

    env_fns = [
        make_env(cfg['reward_weights'], enable_dr, rank=i, seed=seed)
        for i in range(args.n_envs)
    ]
    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    train_env = vec_cls(env_fns)
    # Normalize rewards only so raw 24-dim observations match ROS 2 sensor_processor_node
    train_env = VecNormalize(train_env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    eval_env = DummyVecEnv(
        [make_env(cfg['reward_weights'], enable_dr=False, rank=99, seed=seed)]
    )
    eval_env = VecNormalize(eval_env, training=False, norm_obs=False, norm_reward=False)

    eval_freq = max(1_000, min(20_000, total_timesteps // 10) // max(1, args.n_envs))
    ckpt_freq = max(2_000, min(50_000, total_timesteps // 5) // max(1, args.n_envs))

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(ckpt_dir),
            log_path=str(ckpt_dir / 'eval_logs'),
            eval_freq=eval_freq,
            n_eval_episodes=5,
            deterministic=True,
        ),
        CheckpointCallback(
            save_freq=ckpt_freq,
            save_path=str(ckpt_dir),
            name_prefix='ckpt',
        ),
    ]

    if use_wandb:
        from wandb.integration.sb3 import WandbCallback  # noqa: PLC0415

        callbacks.append(WandbCallback(verbose=1))

    device = 'cpu' if (args.device == 'auto' and algo == 'ppo') else args.device
    model = build_model(algo, train_env, cfg, tb_dir, seed, device)
    print(f"[Train] run={run_name} | algo={algo.upper()} | dr={enable_dr} | envs={args.n_envs}")
    print(f"[Tracking] tensorboard_log={tb_dir} | checkpoints={ckpt_dir}")

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=CallbackList(callbacks),
            tb_log_name=run_name,
            progress_bar=False,
        )
        final_path = ckpt_dir / 'final_model'
        model.save(str(final_path))
        print(f"[Done] Saved final model to {final_path}.zip")
    finally:
        train_env.close()
        eval_env.close()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == '__main__':
    main()
