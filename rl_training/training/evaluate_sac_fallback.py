"""Compare a SAC policy and a timed fallback on identical simulator seeds."""

import argparse
from collections import Counter
from pathlib import Path

import onnxruntime as ort
import yaml

from train import RL_TRAINING_DIR, SubmergedInspectEnv
from envs.submerged_inspect_env import DEFAULT_HYDRO_PATH

MODEL_DIR = RL_TRAINING_DIR.parent / 'ros2_ws/src/auv_autonomy/models'


def load_policy(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(path, sess_options=options, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    def predict(observation):
        return session.run(None, {input_name: observation[None, :]})[0][0]

    return predict


def evaluate(primary, fallback, config, seeds, limit, switch_step):
    env = SubmergedInspectEnv(
        reward_weights=config['reward_weights'],
        enable_dr=False,
        config={**config['env'], 'max_steps': limit},
    )
    counts = Counter(success=0, collision=0, timeout=0)
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            for step in range(limit):
                policy = primary if step < switch_step else fallback
                action = policy(observation)
                observation, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    if info['is_success']:
                        counts['success'] += 1
                    elif info['collision']:
                        counts['collision'] += 1
                    else:
                        counts['timeout'] += 1
                    break
    finally:
        env.close()
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', type=Path, default=MODEL_DIR / 'inspect_policy_s202.onnx')
    parser.add_argument('--fallback', type=Path, default=MODEL_DIR / 'inspect_policy_s202_fallback.onnx')
    parser.add_argument('--config', type=Path, default=RL_TRAINING_DIR / 'training/configs/v2_main.yaml')
    parser.add_argument('--seconds', type=float, default=60)
    parser.add_argument('--switch-seconds', type=float, default=40)
    parser.add_argument('--seed-start', type=int, default=2000)
    parser.add_argument('--episodes', type=int, default=30)
    args = parser.parse_args()
    if not 0 < args.switch_seconds < args.seconds or args.episodes < 1 or args.seed_start < 0:
        parser.error('Require 0 < switch-seconds < seconds, episodes >= 1 and seed-start >= 0')

    config = yaml.safe_load(args.config.read_text())
    dt = yaml.safe_load(DEFAULT_HYDRO_PATH.read_text())['environment']['control_dt']
    limit = round(args.seconds / dt)
    switch_step = round(args.switch_seconds / dt)
    if not 0 < switch_step < limit:
        parser.error('Switch and episode limit must fall on separate positive simulation steps')
    primary = load_policy(args.primary)
    fallback = load_policy(args.fallback)
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    print('Primary only', evaluate(primary, primary, config, seeds, limit, limit), flush=True)
    print('Timed fallback', evaluate(primary, fallback, config, seeds, limit, switch_step), flush=True)


if __name__ == '__main__':
    main()
