"""Training entry point for SAC / PPO inspect_policy (PIC: Anggota 6).

Supports TensorBoard (default, local) and optional Weights & Biases (W&B) tracking.
Run TensorBoard with:
    tensorboard --logdir rl_training/logs/tensorboard
"""

import argparse
from pathlib import Path
import sys
import yaml

sys.path.append(str(Path(__file__).resolve().parents[1]))
from envs import SubmergedInspectEnv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description='Train AUV Inspection RL Policy')
    parser.add_argument(
        '--config',
        type=str,
        default=str(Path(__file__).resolve().parent / 'configs' / 'default_config.yaml'),
    )
    parser.add_argument('--seed', type=int, default=None, help='Override random seed')
    parser.add_argument('--algo', type=str, choices=['sac', 'ppo'], default=None)
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    algo = args.algo or cfg['algorithm']
    seed = args.seed if args.seed is not None else cfg['seed']
    tb_dir = Path(__file__).resolve().parents[1] / cfg['tracking']['tensorboard_log_dir']
    tb_dir.mkdir(parents=True, exist_ok=True)

    wandb_cfg = cfg['tracking']['wandb']
    run_name = f"{wandb_cfg['run_name_prefix']}_{algo}_dr{int(cfg['enable_dr'])}_s{seed}"

    if wandb_cfg.get('enabled', False):
        import wandb  # noqa: PLC0415

        wandb.init(
            project=wandb_cfg['project'],
            entity=wandb_cfg.get('entity'),
            name=run_name,
            config=cfg,
            sync_tensorboard=True,
        )

    env = SubmergedInspectEnv(
        reward_weights=cfg['reward_weights'],
        enable_dr=cfg['enable_dr'],
    )
    print(f"[Tracking] run={run_name}, tensorboard_log={tb_dir}")
    print(f"[Env] obs={env.observation_space.shape}, act={env.action_space.shape}")
    print("TODO (Anggota 6): Wire SB3 SAC/PPO model.learn(total_timesteps=..., tb_log_name=run_name).")


if __name__ == '__main__':
    main()
