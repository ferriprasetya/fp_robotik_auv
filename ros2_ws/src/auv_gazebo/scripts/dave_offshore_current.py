"""DAVE-inspired offshore ocean current, turbulence, and wave orbital physics.

Ports the core physical models from Field-Robotics-Lab/dave (which targets ROS 1 /
Gazebo Classic) to pure Python for ROS 2 & Gazebo Harmonic, and integrates empirical
Java Sea metocean profiles from Copernicus Marine Service (GLOBAL_MULTIYEAR_PHY_001_030).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any, Dict, Optional, Sequence, Tuple

from current_profile import CurrentProfile


def default_java_sea_profile_path() -> Optional[Path]:
    """Locate contracts/java_sea_env_profile.json from source or installed workspace."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / 'contracts' / 'java_sea_env_profile.json'
        if candidate.is_file():
            return candidate
    return None


def load_java_sea_profile(profile_path: Optional[str | Path] = None) -> Optional[Dict[str, Any]]:
    """Load Java Sea metocean profile JSON if available."""
    path = Path(profile_path) if profile_path else default_java_sea_profile_path()
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


class GaussMarkovProcess:
    """First-order bounded Gauss-Markov stochastic process (ported from DAVE)."""

    def __init__(
        self,
        mean: float = 0.0,
        min_val: float = -1.0,
        max_val: float = 1.0,
        mu: float = 0.1,
        noise_amp: float = 0.05,
        seed: int = 42,
    ) -> None:
        if min_val >= max_val:
            raise ValueError('min_val must be < max_val')
        if min_val > mean or max_val < mean:
            raise ValueError('mean must be within [min_val, max_val]')
        if noise_amp < 0.0:
            raise ValueError('noise_amp must be >= 0')
        if not (0.0 <= mu <= 1.0):
            raise ValueError('mu must be in [0, 1]')

        self.mean = float(mean)
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.mu = float(mu)
        self.noise_amp = float(noise_amp)
        self._rng = random.Random(int(seed))
        self.var = self.mean
        self.last_update = 0.0

    def reset(self) -> None:
        self.var = self.mean
        self.last_update = 0.0

    def update(self, sim_time_s: float) -> float:
        step = max(0.0, float(sim_time_s) - self.last_update)
        rand_centered = self._rng.random() - 0.5
        self.var = (1.0 - step * self.mu) * self.var + self.noise_amp * rand_centered
        self.var = min(max(self.var, self.min_val), self.max_val)
        self.last_update = float(sim_time_s)
        return self.var


class StratifiedCurrentTable:
    """Depth-dependent current speed multiplier (ported from DAVE stratified current)."""

    DEFAULT_PROFILE: Tuple[Tuple[float, float], ...] = (
        (0.0, 1.25),
        (-2.0, 1.10),
        (-3.65, 1.00),
        (-6.0, 0.72),
        (-7.85, 0.42),
    )

    def __init__(self, profile: Sequence[Tuple[float, float]] = DEFAULT_PROFILE) -> None:
        self._points = sorted(
            [(float(z), float(scale)) for z, scale in profile],
            key=lambda item: item[0],
            reverse=True,
        )
        if len(self._points) < 2:
            raise ValueError('Stratified profile needs at least 2 depth points')

    def scale_at_depth(self, z_enu: float) -> float:
        """Linearly interpolate current speed multiplier for ENU depth z <= 0."""
        z = float(z_enu)
        if z >= self._points[0][0]:
            return self._points[0][1]
        if z <= self._points[-1][0]:
            return self._points[-1][1]

        for (z_hi, s_hi), (z_lo, s_lo) in zip(self._points[:-1], self._points[1:]):
            if z_lo <= z <= z_hi:
                frac = (z - z_lo) / max(z_hi - z_lo, 1e-9)
                return s_lo + frac * (s_hi - s_lo)
        return 1.0


def _interp_1d(z: float, z_desc: Sequence[float], values: Sequence[float]) -> float:
    """Linearly interpolate value at z given descending depth levels."""
    if z >= z_desc[0]:
        return float(values[0])
    if z <= z_desc[-1]:
        return float(values[-1])
    for i in range(len(z_desc) - 1):
        z_hi, z_lo = z_desc[i], z_desc[i + 1]
        if z_lo <= z <= z_hi:
            frac = (z - z_lo) / max(z_hi - z_lo, 1e-9)
            return float(values[i + 1]) + frac * (float(values[i]) - float(values[i + 1]))
    return float(values[-1])


class OffshoreWaveOrbitalModel:
    """Multi-component Airy orbital wave velocity with exponential depth decay."""

    def __init__(
        self,
        amplitude_m: float = 0.35,
        period_s: float = 6.5,
        direction_deg: float = 90.0,
        gravity: float = 9.81,
    ) -> None:
        dir_rad = math.radians(float(direction_deg))
        self._components = [
            (float(amplitude_m), float(period_s), dir_rad, 0.0),
            (float(amplitude_m) * 0.40, max(float(period_s) * 0.58, 2.0), dir_rad + 0.35, 1.1),
        ]
        self._gravity = float(gravity)

    def velocity(self, sim_time_s: float, z_enu: float) -> Tuple[float, float, float]:
        """Return 3D orbital wave velocity (vx, vy, vz) in world ENU frame."""
        z_clamped = min(float(z_enu), 0.0)
        vx = 0.0
        vy = 0.0
        vz = 0.0
        for amp, period, theta, phase in self._components:
            if amp <= 0.0 or period <= 0.0:
                continue
            omega = 2.0 * math.pi / period
            wavenumber = (omega * omega) / self._gravity
            atten = math.exp(wavenumber * z_clamped)
            arg = omega * float(sim_time_s) + phase
            u_orb = amp * omega * atten * math.cos(arg)
            w_orb = amp * omega * atten * math.sin(arg)
            vx += u_orb * math.cos(theta)
            vy += u_orb * math.sin(theta)
            vz += w_orb
        return (vx, vy, vz)


class DaveOffshoreCurrentModel:
    """Combined DAVE stratified current + Gauss-Markov turbulence + offshore wave orbitals."""

    def __init__(
        self,
        scenario: str = 'E3',
        seed: int = 42,
        knot_period_s: float = 8.0,
        constant_speed_mps: float = 0.5,
        constant_direction_deg: float = 90.0,
        min_speed_mps: float = 0.2,
        max_speed_mps: float = 0.6,
        wave_amplitude_m: float = 0.35,
        wave_period_s: float = 6.5,
        turbulence_amp: float = 0.08,
        java_sea_preset: str = '',
        profile_path: Optional[str | Path] = None,
    ) -> None:
        self.profile_data = load_java_sea_profile(profile_path)
        self.preset_data: Optional[Dict[str, Any]] = None

        if java_sea_preset:
            if self.profile_data is None:
                raise FileNotFoundError('contracts/java_sea_env_profile.json not found')
            presets = self.profile_data.get('evaluation_presets', {})
            if java_sea_preset not in presets:
                raise ValueError(
                    f'Unknown java_sea_preset {java_sea_preset!r}; '
                    f'expected one of {sorted(presets.keys())}'
                )
            self.preset_data = presets[java_sea_preset]
            wave_amplitude_m = float(self.preset_data['wave_amplitude_m'])
            wave_period_s = float(self.preset_data['wave_period_s'])
            turbulence_amp = float(self.preset_data['turbulence_amp'])
            constant_direction_deg = float(self.preset_data['surface_direction_deg'])
            self.base_profile = None
        else:
            self.base_profile = CurrentProfile(
                scenario=scenario,
                seed=seed,
                knot_period_s=knot_period_s,
                constant_speed_mps=constant_speed_mps,
                constant_direction_deg=constant_direction_deg,
                min_speed_mps=min_speed_mps,
                max_speed_mps=max_speed_mps,
            )

        if self.profile_data is not None and 'domain_randomization' in self.profile_data:
            strat_pts = self.profile_data['domain_randomization']['stratified_depth_scale']
            self.stratified = StratifiedCurrentTable(strat_pts)
        else:
            self.stratified = StratifiedCurrentTable()

        self.waves = OffshoreWaveOrbitalModel(
            amplitude_m=wave_amplitude_m,
            period_s=wave_period_s,
            direction_deg=constant_direction_deg,
        )
        self.gm_speed = GaussMarkovProcess(
            mean=0.0, min_val=-0.20, max_val=0.20, mu=0.15, noise_amp=turbulence_amp, seed=seed + 101
        )
        self.gm_angle = GaussMarkovProcess(
            mean=0.0, min_val=-0.35, max_val=0.35, mu=0.12, noise_amp=turbulence_amp * 1.5, seed=seed + 202
        )
        self.gm_vert = GaussMarkovProcess(
            mean=0.0, min_val=-0.12, max_val=0.12, mu=0.20, noise_amp=turbulence_amp * 0.6, seed=seed + 303
        )

    def density_at_depth(self, depth_z_enu: float = -3.65) -> float:
        """Return Copernicus-derived seawater density (kg/m^3) for active preset or nominal."""
        if self.preset_data is not None:
            return _interp_1d(
                float(depth_z_enu),
                self.preset_data['depth_levels_enu_m'],
                self.preset_data['density_kg_m3'],
            )
        if self.profile_data is not None and 'domain_randomization' in self.profile_data:
            return float(self.profile_data['domain_randomization']['nominal_density_kg_m3'])
        return 1025.0

    def vector(self, sim_time_s: float, depth_z_enu: float = -3.65) -> Tuple[float, float, float]:
        """Compute 3D offshore fluid velocity (vx, vy, vz) in world ENU frame."""
        if self.preset_data is not None:
            z_levels = self.preset_data['depth_levels_enu_m']
            bx = _interp_1d(depth_z_enu, z_levels, self.preset_data['uo_mps'])
            by = _interp_1d(depth_z_enu, z_levels, self.preset_data['vo_mps'])
            depth_scale = 1.0  # Already resolved per depth level in Copernicus profile
        else:
            assert self.base_profile is not None
            bx, by, _ = self.base_profile.vector(sim_time_s)
            depth_scale = self.stratified.scale_at_depth(depth_z_enu)

        base_speed = math.hypot(bx, by)
        base_angle = math.atan2(by, bx) if base_speed > 1e-9 else 0.0

        dv_turb = self.gm_speed.update(sim_time_s)
        dtheta = self.gm_angle.update(sim_time_s)
        dw_turb = self.gm_vert.update(sim_time_s)

        eff_speed = max(0.0, base_speed * depth_scale + dv_turb) if base_speed > 1e-9 else abs(dv_turb) * 0.25
        eff_angle = base_angle + dtheta

        wx, wy, wz = self.waves.velocity(sim_time_s, depth_z_enu)
        return (
            eff_speed * math.cos(eff_angle) + wx,
            eff_speed * math.sin(eff_angle) + wy,
            dw_turb + wz,
        )
