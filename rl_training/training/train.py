"""Training entry point for SAC / PPO inspect_policy (PIC: Anggota 6).

Supports TensorBoard (default, local) and optional Weights & Biases (W&B) tracking,
plus v2 locked oil_rig environment (360-deg LiDAR, tight pipe gaps, 7-species marine life,
and Copernicus Java Sea waves/currents).

Run TensorBoard with:
    tensorboard --logdir rl_training/logs/tensorboard
"""

import argparse
from math import isfinite
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Optional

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
    env_cfg: Dict[str, Any],
    rank: int,
    seed: int,
) -> Callable[[], Monitor]:
    """Create a monitored SubmergedInspectEnv factory for vectorized training."""

    def _init() -> Monitor:
        env = SubmergedInspectEnv(
            reward_weights=reward_weights,
            enable_dr=enable_dr,
            config=env_cfg,
        )
        env.reset(seed=seed + rank)
        return Monitor(
            env,
            info_keywords=(
                'is_success',
                'collision',
                'structure_collision',
                'fish_collision',
                'waypoint_index',
            ),
        )

    return _init


def build_model(
    algo: str,
    env: Any,
    cfg: Dict[str, Any],
    tb_dir: Path,
    seed: int,
    device: str,
    resume_path: Optional[str] = None,
    resume_learning_rate: Optional[float] = None,
):
    """Instantiate or resume SB3 SAC or PPO model from YAML config."""
    if resume_path:
        cls = SAC if algo == 'sac' else PPO
        overrides = {} if resume_learning_rate is None else {'learning_rate': resume_learning_rate}
        model = cls.load(resume_path, env=env, device=device, **overrides)
        model.tensorboard_log = str(tb_dir)
        if algo == 'sac':
            rb_path = Path(resume_path).resolve().parent / 'replay_buffer.pkl'
            if rb_path.is_file():
                model.load_replay_buffer(str(rb_path))
                print(f"[Resume] Loaded SAC replay buffer from {rb_path}")
        return model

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
        target_entropy = hp.get('target_entropy', 'auto')
        if target_entropy != 'auto':
            target_entropy = float(target_entropy)
        return SAC(
            **common_kwargs,
            batch_size=int(hp.get('batch_size', 512)),
            buffer_size=int(hp.get('buffer_size', 500_000)),
            learning_starts=int(hp.get('learning_starts', 5_000)),
            tau=float(hp.get('tau', 0.005)),
            ent_coef=hp.get('ent_coef', 'auto'),
            target_entropy=target_entropy,
            train_freq=int(hp.get('train_freq', 2)),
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
        default=str(Path(__file__).resolve().parent / 'configs' / 'v2_main.yaml'),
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
    parser.add_argument(
        '--world-mode',
        type=str,
        choices=['oil_rig', 'submerged_pier'],
        default=None,
        help='Override env world_mode',
    )
    parser.add_argument(
        '--lidar',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='Override enable_lidar (--lidar / --no-lidar)',
    )
    parser.add_argument(
        '--fish',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='Override enable_fish (--fish / --no-fish)',
    )
    parser.add_argument(
        '--fish-density',
        type=str,
        choices=['standard', 'stress_test', 'controlled_encounter'],
        default=None,
        help='Override marine life density preset',
    )
    parser.add_argument('--run-tag', type=str, default=None, help='Optional suffix tag for run_name')
    parser.add_argument('--resume', type=str, default=None, help='Path to SB3 .zip checkpoint to resume')
    parser.add_argument(
        '--resume-learning-rate', type=float, default=None,
        help='Override the learning rate stored in the resumed checkpoint',
    )
    parser.add_argument('--wandb', action='store_true', help='Enable W&B tracking')
    args = parser.parse_args()
    if args.resume_learning_rate is not None:
        if not args.resume or not isfinite(args.resume_learning_rate) or args.resume_learning_rate <= 0:
            parser.error('--resume-learning-rate requires --resume and a positive finite rate')

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    algo = (args.algo or cfg['algorithm']).lower()
    seed = args.seed if args.seed is not None else int(cfg['seed'])
    total_timesteps = args.total_timesteps or int(cfg['total_timesteps'])
    enable_dr = cfg['enable_dr'] if args.dr is None else args.dr
    set_random_seed(seed)

    env_cfg: Dict[str, Any] = dict(cfg.get('env', {}))
    if args.world_mode is not None:
        env_cfg['world_mode'] = args.world_mode
    if args.lidar is not None:
        env_cfg['enable_lidar'] = args.lidar
    if args.fish is not None:
        env_cfg['enable_fish'] = args.fish
    if args.fish_density is not None:
        env_cfg['fish_density'] = args.fish_density

    tb_dir = RL_TRAINING_DIR / cfg['tracking']['tensorboard_log_dir']
    tb_dir.mkdir(parents=True, exist_ok=True)

    wandb_cfg = cfg['tracking']['wandb']
    use_wandb = args.wandb or bool(wandb_cfg.get('enabled', False))
    tag = args.run_tag or cfg.get('run_tag', '')
    tag_part = f'_{tag}' if tag else ''
    run_name = f"{wandb_cfg['run_name_prefix']}{tag_part}_{algo}_dr{int(enable_dr)}_s{seed}"

    ckpt_dir = RL_TRAINING_DIR / 'checkpoints' / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resolved_cfg = {
        **cfg,
        'algorithm': algo,
        'seed': seed,
        'total_timesteps': total_timesteps,
        'enable_dr': enable_dr,
        'env': env_cfg,
        'n_envs': args.n_envs,
        'run_tag': tag,
    }
    if args.resume_learning_rate is not None:
        resolved_cfg['hyperparams'] = {**cfg['hyperparams'], 'learning_rate': args.resume_learning_rate}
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
        make_env(cfg['reward_weights'], enable_dr, env_cfg, rank=i, seed=seed)
        for i in range(args.n_envs)
    ]
    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    train_env = vec_cls(env_fns)

    eval_env_cfg = dict(env_cfg)
    eval_env = DummyVecEnv(
        [make_env(cfg['reward_weights'], enable_dr=False, env_cfg=eval_env_cfg, rank=99, seed=seed)]
    )

    # Use VecNormalize(norm_reward=True) only for on-policy PPO; keep raw stationary rewards for off-policy SAC
    if algo == 'ppo':
        train_env = VecNormalize(train_env, norm_obs=False, norm_reward=True, clip_reward=10.0)
        eval_env = VecNormalize(eval_env, training=False, norm_obs=False, norm_reward=False)

    eval_freq = max(1_000, min(25_000, total_timesteps // 10) // max(1, args.n_envs))
    ckpt_freq = max(2_000, min(100_000, total_timesteps // 5) // max(1, args.n_envs))

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(ckpt_dir),
            log_path=str(ckpt_dir / 'eval_logs'),
            eval_freq=eval_freq,
            n_eval_episodes=10,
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
    model = build_model(
        algo, train_env, cfg, tb_dir, seed, device,
        resume_path=args.resume, resume_learning_rate=args.resume_learning_rate,
    )
    obs_dim = train_env.observation_space.shape[0]
    print(
        f"[Train] run={run_name} | algo={algo.upper()} | obs_dim={obs_dim} | "
        f"world={env_cfg.get('world_mode', 'submerged_pier')} | dr={enable_dr} | envs={args.n_envs}"
    )
    print(f"[Tracking] tensorboard_log={tb_dir} | checkpoints={ckpt_dir}")

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=CallbackList(callbacks),
            tb_log_name=run_name,
            reset_num_timesteps=(args.resume is None),
            progress_bar=False,
        )
        final_path = ckpt_dir / 'final_model'
        model.save(str(final_path))
        if algo == 'sac':
            rb_path = ckpt_dir / 'replay_buffer.pkl'
            model.save_replay_buffer(str(rb_path))
            print(f"[Done] Saved SAC replay buffer to {rb_path}")
        print(f"[Done] Saved final model to {final_path}.zip")
    finally:
        train_env.close()
        eval_env.close()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == '__main__':
    main()
