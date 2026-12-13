"""Export trained SB3 policy to ONNX for ROS 2 rl_policy_node (PIC: Anggota 6)."""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import onnx
import onnxruntime as ort
from stable_baselines3 import PPO, SAC
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / 'ros2_ws' / 'src' / 'auv_autonomy' / 'models' / 'inspect_policy.onnx'


class SacOnnxActor(nn.Module):
    """Deterministic SAC actor wrapper mapping (B, obs_dim) -> (B, 4) in [-1, 1]."""

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.actor = policy.actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs, deterministic=True)


class PpoOnnxActor(nn.Module):
    """Deterministic PPO actor wrapper mapping (B, obs_dim) -> (B, 4) in [-1, 1]."""

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.features_extractor = policy.pi_features_extractor
        self.mlp_extractor = policy.mlp_extractor
        self.action_net = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.features_extractor(obs)
        latent_pi = self.mlp_extractor.forward_actor(features)
        return torch.clamp(self.action_net(latent_pi), -1.0, 1.0)


def infer_algo(model_path: Path, explicit_algo: Optional[str]) -> str:
    if explicit_algo is not None:
        return explicit_algo.lower()

    cfg_path = model_path.parent / 'run_config.yaml'
    if cfg_path.exists():
        with open(cfg_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        if 'algorithm' in cfg:
            return str(cfg['algorithm']).lower()

    name_lower = str(model_path).lower()
    if 'ppo' in name_lower:
        return 'ppo'
    return 'sac'


def verify_onnx(onnx_path: Path, sb3_model: SAC | PPO, obs_dim: int = 24) -> None:
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    rng = np.random.default_rng(0)
    test_obs = rng.normal(size=(5, obs_dim)).astype(np.float32)

    ort_actions = session.run([output_name], {input_name: test_obs})[0]
    sb3_actions, _ = sb3_model.predict(test_obs, deterministic=True)

    max_diff = float(np.max(np.abs(ort_actions - sb3_actions)))
    if not np.allclose(ort_actions, sb3_actions, atol=1e-5):
        raise RuntimeError(f"ONNX output mismatch vs SB3! max_diff={max_diff:.6e}")

    print(
        f"[Verify] OK | input='{input_name}' {session.get_inputs()[0].shape} "
        f"-> output='{output_name}' {session.get_outputs()[0].shape} | "
        f"max_diff={max_diff:.2e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Export SB3 SAC/PPO policy to ONNX')
    parser.add_argument('--model', type=str, required=True, help='Path to SB3 .zip checkpoint')
    parser.add_argument('--algo', type=str, choices=['sac', 'ppo'], default=None)
    parser.add_argument('--output', type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument('--opset', type=int, default=17)
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    algo = infer_algo(model_path, args.algo)
    cls = SAC if algo == 'sac' else PPO
    model = cls.load(str(model_path), device='cpu')
    model.policy.set_training_mode(False)

    obs_dim = int(model.observation_space.shape[0])
    wrapper = SacOnnxActor(model.policy) if algo == 'sac' else PpoOnnxActor(model.policy)
    wrapper.eval()

    dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)
    export_kwargs = {
        'export_params': True,
        'opset_version': args.opset,
        'do_constant_folding': True,
        'input_names': ['observation'],
        'output_names': ['action'],
        'dynamic_axes': {'observation': {0: 'batch_size'}, 'action': {0: 'batch_size'}},
    }
    import inspect  # noqa: PLC0415
    if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
        export_kwargs['dynamo'] = False
    torch.onnx.export(wrapper, dummy_obs, str(output_path), **export_kwargs)
    print(f"[Export] Saved {algo.upper()} policy to {output_path}")
    verify_onnx(output_path, model, obs_dim=obs_dim)


if __name__ == '__main__':
    main()
