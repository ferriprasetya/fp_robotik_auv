"""Fossen 6-DOF Gymnasium Environment for Underwater Pier Inspection (PIC: Anggota 5).

Mengikuti kontrak:
- contracts/topics_contract.md: O_t (24-dim float32), A_t (4-dim [-1, 1] float32)
- contracts/hydrodynamics_params.yaml: parameter M, D, buoyancy, wrench limits
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import yaml


class SubmergedInspectEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(
        self,
        hydro_params_path: Optional[str] = None,
        reward_weights: Optional[Dict[str, float]] = None,
        enable_dr: bool = True,
    ) -> None:
        super().__init__()
        self.enable_dr = enable_dr

        if hydro_params_path is None:
            hydro_params_path = str(
                Path(__file__).resolve().parents[2] / 'contracts' / 'hydrodynamics_params.yaml'
            )
        with open(hydro_params_path, 'r', encoding='utf-8') as f:
            self.hydro_params = yaml.safe_load(f)

        self.reward_weights = reward_weights or {
            'w1_progress': 1.0,
            'w2_heading': 0.5,
            'w3_standoff': 0.5,
            'w4_action': 0.01,
            'w5_proximity': 1.0,
            'r_station': 0.5,
            'r_collision': 50.0,
        }

        # O_t: [dx, dy, dz, sin(dpsi), cos(dpsi), u, v, w, r, sonar_0..14] = 24 dims
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(24,), dtype=np.float32
        )
        # A_t: [tau_x, tau_y, tau_z, tau_psi] normalized in [-1, 1]
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

        self._step_count = 0
        self._max_steps = 1000

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._step_count = 0
        # TODO (Anggota 5): Initialize 6-DOF state, waypoints, pier geometry & DR params
        obs = np.zeros(24, dtype=np.float32)
        return obs, {}

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._step_count += 1
        # TODO (Anggota 5): Integrate Fossen 6-DOF dynamics, 3D raycast sonar, compute reward
        obs = np.zeros(24, dtype=np.float32)
        reward = 0.0
        terminated = False
        truncated = self._step_count >= self._max_steps
        info: Dict[str, Any] = {}
        return obs, reward, terminated, truncated, info

