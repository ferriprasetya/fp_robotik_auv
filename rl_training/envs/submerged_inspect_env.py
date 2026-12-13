"""Offline 6-DOF BlueROV2 inspection environment for Gymnasium."""

import json
from math import atan2, cos, exp, hypot, pi, sin
from pathlib import Path
from typing import Any, Mapping

import gymnasium as gym
import numpy as np
import yaml


DEFAULT_REWARD_WEIGHTS = {
    'w1_progress': 1.0,
    'w2_heading': 0.5,
    'w3_standoff': 0.5,
    'w4_action': 0.01,
    'w5_proximity': 1.0,
    'r_station': 0.5,
    'r_collision': 50.0,
}

DEFAULT_HYDRO_PATH = Path(__file__).resolve().parents[2] / 'contracts/hydrodynamics_params.yaml'
DEFAULT_JAVA_SEA_PROFILE_PATH = (
    Path(__file__).resolve().parents[2] / 'contracts/java_sea_env_profile.json'
)

# Shaft and sensor geometry from the Gazebo inspection world and BlueROV2 SDF.
PIER_CENTER = np.array([3.0, 0.0, -3.65])
PIER_RADIUS = 0.55
PIER_HALF_HEIGHT = 3.5
SONAR_OFFSET = np.array([0.156437, 0.0, 0.195842])
SONAR_MIN_RANGE = 0.10
SEABED_Z = -7.85
HULL_RADIUS = 0.30


def _skew(vector: np.ndarray) -> np.ndarray:
    """Return the matrix for the cross product with vector."""
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


class SubmergedInspectEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(
        self,
        hydro_params_path: str | Path | None = None,
        reward_weights: Mapping[str, float] | None = None,
        enable_dr: bool | None = None,
        *,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            config = {}
        self.enable_dr = enable_dr if enable_dr is not None else config.get('enable_dr', True)
        self.reward_weights = DEFAULT_REWARD_WEIGHTS.copy()
        self.reward_weights.update(config.get('reward_weights', {}))
        if reward_weights is not None:
            self.reward_weights.update(reward_weights)

        with open(hydro_params_path or DEFAULT_HYDRO_PATH, encoding='utf-8') as stream:
            self.hydro_params = yaml.safe_load(stream)

        environment = self.hydro_params['environment']
        robot = self.hydro_params['robot']
        inspection = self.hydro_params['inspection']
        self.dt = float(environment['control_dt'])
        self._current_range = environment['dr_current_range']
        self._gravity = float(environment['gravity'])
        self._nominal_density = float(environment['fluid_density'])
        self._buoyancy_volume = float(robot['buoyancy_volume'])
        self._weight = robot['mass'] * self._gravity
        self._buoyancy = self._buoyancy_volume * self._nominal_density * self._gravity

        self._java_sea_profile: dict[str, Any] | None = None
        java_sea_path = Path(config.get('java_sea_profile_path', DEFAULT_JAVA_SEA_PROFILE_PATH))
        if java_sea_path.is_file():
            self._java_sea_profile = json.loads(java_sea_path.read_text(encoding='utf-8'))
        default_mode = 'java_sea' if self._java_sea_profile is not None else 'legacy'
        self._default_offshore_mode = str(config.get('offshore_mode', default_mode))
        self._active_offshore_mode = self._default_offshore_mode
        self._cog = np.array(robot['cog'], dtype=float)
        self._cob = np.array(robot['cob'], dtype=float)
        cog_skew = _skew(self._cog)
        mass = robot['mass']
        self._rigid_mass = np.block([
            [mass * np.eye(3), -mass * cog_skew],
            [mass * cog_skew, np.diag(robot['inertia_diagonal']) - mass * cog_skew @ cog_skew],
        ])
        self._added_mass = np.array(robot['added_mass_diagonal'], dtype=float)
        self._inverse_mass = np.linalg.inv(self._rigid_mass + np.diag(self._added_mass))
        self._nominal_drag = np.array([
            robot['linear_drag_diagonal'], robot['quadratic_drag_diagonal']
        ], dtype=float)

        limits = self.hydro_params['actuation']['wrench_limits']
        self._wrench_limits = np.array([
            limits['fx_max'], limits['fy_max'], limits['fz_max'], limits['tau_psi_max'],
        ])
        self._ideal_standoff = inspection['ideal_standoff_distance']
        self._minimum_standoff = inspection['standoff_min']
        self._position_tolerance = inspection['station_keep_error_tol']
        self._station_steps_required = int(np.ceil(inspection['station_keep_duration'] / self.dt))
        self._sonar_max_range = inspection['sonar_max_range']

        # One ray per sector, in elevation-major order as on the simulated sonar.
        azimuth = np.linspace(-pi / 3, pi / 3, inspection['sonar_azimuth_bins'])
        elevation = np.linspace(-pi / 12, pi / 12, inspection['sonar_elevation_bins'])
        azimuth, elevation = np.meshgrid(azimuth, elevation)
        self._sonar_rays = np.column_stack((
            (np.cos(elevation) * np.cos(azimuth)).ravel(),
            (np.cos(elevation) * np.sin(azimuth)).ravel(),
            np.sin(elevation).ravel(),
        ))
        position_limit = self._sonar_max_range
        self.observation_space = gym.spaces.Box(
            low=np.array([-position_limit] * 3 + [-1.0] * 2 + [-np.inf] * 4
                         + [0.0] * len(self._sonar_rays), dtype=np.float32),
            high=np.array([position_limit] * 3 + [1.0] * 2 + [np.inf] * 4
                          + [1.0] * len(self._sonar_rays), dtype=np.float32),
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

        # Start west of the shaft, then follow one loop with varying depth.
        bearings = np.linspace(pi, 3 * pi, 9)
        radius = PIER_RADIUS + self._ideal_standoff
        self._waypoints = PIER_CENTER + np.column_stack((
            radius * np.cos(bearings), radius * np.sin(bearings), 0.5 * np.sin(bearings),
        ))
        self._waypoint_headings = bearings - pi
        self._max_steps = 1000

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if options is None:
            options = {}
        self._step_count = 0
        self._station_steps = 0
        self._phase = 'TRANSIT'
        self._waypoint_index = 0
        self._position = self._waypoints[0].copy()
        self._position[0] -= 0.5
        self._rotation = np.eye(3)
        self._velocity = np.zeros(6)
        self._drag = self._nominal_drag.copy()
        self._active_offshore_mode = str(options.get('offshore_mode', self._default_offshore_mode))
        self._active_preset: dict[str, Any] | None = None
        self._gm_state = [0.0, 0.0, 0.0]  # [dv_speed, dtheta, dw_vert]
        self._wave_params = (0.0, 6.5, 0.0)  # (amp_m, period_s, dir_rad)
        self._turb_amp = 0.0
        self._base_speed = 0.0
        self._base_angle = 0.0

        preset_name = options.get('java_sea_preset')
        if preset_name and self._java_sea_profile is not None:
            presets = self._java_sea_profile['evaluation_presets']
            if preset_name not in presets:
                raise ValueError(f'Unknown java_sea_preset {preset_name!r}')
            self._active_preset = presets[preset_name]
            self._active_offshore_mode = 'java_sea'
            self._wave_params = (
                float(self._active_preset['wave_amplitude_m']),
                float(self._active_preset['wave_period_s']),
                float(np.radians(self._active_preset['surface_direction_deg'])),
            )
            self._turb_amp = float(self._active_preset['turbulence_amp'])
            rho = float(np.interp(
                self._position[2],
                self._active_preset['depth_levels_enu_m'][::-1],
                self._active_preset['density_kg_m3'][::-1],
            ))
            self._buoyancy = self._buoyancy_volume * rho * self._gravity
            self._fluid_density = rho
        elif self._active_offshore_mode == 'java_sea' and self._java_sea_profile is not None:
            dr = self._java_sea_profile['domain_randomization']
            if self.enable_dr:
                self._base_speed = float(self.np_random.uniform(*dr['speed_range_mps']))
                self._base_angle = float(self.np_random.uniform(-pi, pi))
                self._drag *= self.np_random.uniform(0.8, 1.2, size=self._drag.shape)
                rho = float(self.np_random.uniform(*dr['density_range_kg_m3']))
                wave_amp = float(self.np_random.uniform(*dr['wave_amplitude_range_m']))
                wave_period = float(self.np_random.uniform(*dr['wave_period_range_s']))
                wave_dir = self._base_angle + float(self.np_random.uniform(-0.35, 0.35))
                self._wave_params = (wave_amp, wave_period, wave_dir)
                self._turb_amp = float(self.np_random.uniform(*dr['turbulence_amp_range']))
            else:
                self._base_speed = 0.0
                self._base_angle = 0.0
                rho = float(dr['nominal_density_kg_m3'])
                self._wave_params = (0.0, 6.5, 0.0)
                self._turb_amp = 0.0
            self._buoyancy = self._buoyancy_volume * rho * self._gravity
            self._fluid_density = rho
        else:
            if self.enable_dr:
                current_speed = float(self.np_random.uniform(*self._current_range))
                self._drag *= self.np_random.uniform(0.8, 1.2, size=self._drag.shape)
            else:
                current_speed = 0.0
            current_speed = float(options.get('current_speed', current_speed))
            if not 0.0 <= current_speed <= self._current_range[1]:
                raise ValueError(f"current_speed must be in [0, {self._current_range[1]}] m/s")
            self._base_speed = current_speed
            self._base_angle = pi / 2.0
            self._buoyancy = self._buoyancy_volume * self._nominal_density * self._gravity
            self._fluid_density = self._nominal_density

        if 'current_speed' in options and self._active_preset is None:
            self._base_speed = float(options['current_speed'])
            self._base_angle = float(options.get('current_angle_rad', pi / 2.0))

        self._current_world = np.zeros(3)
        self._update_offshore_current()
        error = self._waypoints[0] - self._position
        return self._observation(error), self._info(float(np.linalg.norm(error)))

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(action, -1.0, 1.0)
        self._step_count += 1
        target = self._waypoints[self._waypoint_index]
        previous_distance = float(np.linalg.norm(target - self._position))
        self._integrate(action)
        distance = float(np.linalg.norm(target - self._position))
        radial_distance = hypot(*(self._position[:2] - PIER_CENTER[:2]))
        height_from_center = abs(self._position[2] - PIER_CENTER[2])
        distance_to_shaft = hypot(
            max(0.0, radial_distance - PIER_RADIUS),
            max(0.0, height_from_center - PIER_HALF_HEIGHT),
        )
        collision = bool(
            distance_to_shaft <= HULL_RADIUS
            or self._position[2] <= SEABED_Z + HULL_RADIUS
            or self._position[2] >= -HULL_RADIUS
        )
        station_step = self._phase == 'STATION_KEEP' and distance < self._position_tolerance
        self._station_steps = self._station_steps + 1 if station_step else 0
        success = self._station_steps >= self._station_steps_required and not collision
        heading_error = self._heading_error()
        weights = self.reward_weights
        reward = (
            weights['w1_progress'] * (previous_distance - distance)
            - weights['w2_heading'] * abs(heading_error)
            - weights['w3_standoff'] * abs(distance_to_shaft - self._ideal_standoff)
            - weights['w4_action'] * float(action @ action)
            - weights['w5_proximity'] * max(0.0, self._minimum_standoff - distance_to_shaft)
            + weights['r_station'] * station_step
            - weights['r_collision'] * collision
        )

        terminated = collision or success
        if not terminated and distance < self._position_tolerance:
            if self._waypoint_index == len(self._waypoints) - 1:
                self._phase = 'STATION_KEEP'
            else:
                self._phase = 'INSPECT_SCAN'
                self._waypoint_index += 1
        error = self._waypoints[self._waypoint_index] - self._position
        info = self._info(float(np.linalg.norm(error)), collision, success)
        truncated = not terminated and self._step_count >= self._max_steps
        return self._observation(error), float(reward), terminated, truncated, info

    def _update_offshore_current(self) -> None:
        """Update 3D fluid current from Java Sea stratified profile, waves, and turbulence."""
        if self._active_offshore_mode != 'java_sea' or self._java_sea_profile is None:
            self._current_world[0] = self._base_speed * cos(self._base_angle)
            self._current_world[1] = self._base_speed * sin(self._base_angle)
            self._current_world[2] = 0.0
            return

        z = float(self._position[2])
        if self._active_preset is not None:
            z_asc = self._active_preset['depth_levels_enu_m'][::-1]
            bx = float(np.interp(z, z_asc, self._active_preset['uo_mps'][::-1]))
            by = float(np.interp(z, z_asc, self._active_preset['vo_mps'][::-1]))
            base_speed = hypot(bx, by)
            base_angle = atan2(by, bx) if base_speed > 1e-9 else 0.0
            depth_scale = 1.0
        else:
            base_speed = self._base_speed
            base_angle = self._base_angle
            strat = self._java_sea_profile['domain_randomization']['stratified_depth_scale']
            # strat is sorted descending from 0.0 down to -9.573
            z_asc = [pt[0] for pt in reversed(strat)]
            s_asc = [pt[1] for pt in reversed(strat)]
            depth_scale = float(np.interp(z, z_asc, s_asc))

        if self._turb_amp > 0.0:
            r0 = float(self.np_random.random()) - 0.5
            r1 = float(self.np_random.random()) - 0.5
            r2 = float(self.np_random.random()) - 0.5
            self._gm_state[0] = float(np.clip((1.0 - self.dt * 0.15) * self._gm_state[0] + self._turb_amp * r0, -0.20, 0.20))
            self._gm_state[1] = float(np.clip((1.0 - self.dt * 0.12) * self._gm_state[1] + self._turb_amp * 1.5 * r1, -0.35, 0.35))
            self._gm_state[2] = float(np.clip((1.0 - self.dt * 0.20) * self._gm_state[2] + self._turb_amp * 0.6 * r2, -0.12, 0.12))

        eff_speed = max(0.0, base_speed * depth_scale + self._gm_state[0]) if base_speed > 1e-9 else abs(self._gm_state[0]) * 0.25
        eff_angle = base_angle + self._gm_state[1]

        vx = eff_speed * cos(eff_angle)
        vy = eff_speed * sin(eff_angle)
        vz = self._gm_state[2]

        amp, period, theta = self._wave_params
        if amp > 0.0 and period > 0.0:
            t_sim = self._step_count * self.dt
            x_w, y_w, z_c = float(self._position[0]), float(self._position[1]), min(z, 0.0)
            # 3-component irregular Trochoid/Gerstner wave decomposition (asv_wave_sim convention)
            omega_mean = 2.0 * pi / period
            k_mean = (omega_mean * omega_mean) / self._gravity
            mean_dx, mean_dy = cos(theta), sin(theta)
            # Normalized scale factors for scale=1.5, n in (-1, 0, +1) -> norm = sqrt((1/1.5)^2 + 1 + 1.5^2)
            norm = 1.922093765778466
            for idx, (n_idx, sf) in enumerate(((-1, 1.0 / 1.5), (0, 1.0), (1, 1.5))):
                a_i = amp * (sf / norm)
                k_i = k_mean / sf
                omega_i = (self._gravity * k_i) ** 0.5
                ca, sa = cos(n_idx * 0.4), sin(n_idx * 0.4)
                dx_i = ca * mean_dx - sa * mean_dy
                dy_i = sa * mean_dx + ca * mean_dy
                atten = exp(k_i * z_c)
                arg = k_i * (dx_i * x_w + dy_i * y_w) - omega_i * t_sim + 0.7 * idx
                u_orb = a_i * omega_i * atten * cos(arg)
                vx += u_orb * dx_i
                vy += u_orb * dy_i
                vz += a_i * omega_i * atten * sin(arg)

        self._current_world[0] = vx
        self._current_world[1] = vy
        self._current_world[2] = vz

    def _integrate(self, action: np.ndarray) -> None:
        """Integrate the Fossen equations with 3D offshore current in the world frame."""
        self._update_offshore_current()
        rotation = self._rotation
        current_body = rotation.T @ self._current_world
        relative_velocity = self._velocity.copy()
        relative_velocity[:3] -= current_body
        angular_velocity = self._velocity[3:]

        wrench = np.zeros(6)
        wrench[[0, 1, 2, 5]] = action * self._wrench_limits
        # Roll/pitch inner loop uses the gains and torque cap of the allocator.
        roll = atan2(rotation[2, 1], rotation[2, 2])
        pitch = atan2(-rotation[2, 0], hypot(rotation[0, 0], rotation[1, 0]))
        attitude_torque = -4.0 * np.array([roll, pitch]) - angular_velocity[:2]
        wrench[3:5] = np.clip(attitude_torque, -5.0, 5.0)

        rb_momentum = self._rigid_mass @ self._velocity
        added_momentum = self._added_mass * relative_velocity
        linear_momentum = rb_momentum[:3] + added_momentum[:3]
        angular_momentum = rb_momentum[3:] + added_momentum[3:]
        coriolis_force = np.cross(angular_velocity, linear_momentum)
        coriolis_torque = (
            np.cross(angular_velocity, angular_momentum)
            + np.cross(self._velocity[:3], rb_momentum[:3])
            + np.cross(relative_velocity[:3], added_momentum[:3])
        )
        # A fixed world current changes coordinates as base_link rotates.
        current_rate = -np.cross(angular_velocity, current_body)
        wrench[:3] += self._added_mass[:3] * current_rate - coriolis_force
        wrench[3:] -= coriolis_torque

        linear_drag, quadratic_drag = self._drag
        wrench -= (linear_drag + quadratic_drag * np.abs(relative_velocity)) * relative_velocity
        world_up_body = rotation[2]
        buoyancy_force = self._buoyancy * world_up_body
        weight_force = -self._weight * world_up_body
        wrench[:3] += buoyancy_force + weight_force
        wrench[3:] += np.cross(self._cob, buoyancy_force) + np.cross(self._cog, weight_force)

        self._velocity += self.dt * (self._inverse_mass @ wrench)
        self._position += self.dt * (rotation @ self._velocity[:3])
        # Rodrigues' formula integrates body angular velocity without an Euler singularity.
        delta = self.dt * self._velocity[3:]
        angle = float(np.linalg.norm(delta))
        if angle > 1e-12:
            axis_skew = _skew(delta / angle)
            increment = sin(angle) * axis_skew + (2 * sin(angle / 2) ** 2) * (axis_skew @ axis_skew)
            self._rotation = rotation + rotation @ increment

    def _sonar_distances(self, rotation: np.ndarray) -> np.ndarray:
        """Return distances to the closed cylinder, using max range for misses."""
        origin = self._position + rotation @ SONAR_OFFSET - PIER_CENTER
        directions = self._sonar_rays @ rotation.T
        horizontal = directions[:, :2]
        a = np.sum(horizontal ** 2, axis=1)
        b = horizontal @ origin[:2]
        c = origin[:2] @ origin[:2] - PIER_RADIUS ** 2
        discriminant = b ** 2 - a * c
        roots = np.sqrt(np.maximum(discriminant, 0.0))
        distances = np.full(len(directions), self._sonar_max_range)
        vertical = directions[:, 2]
        for numerator in (-b - roots, -b + roots):
            t = numerator / np.maximum(a, 1e-12)
            valid = (a > 1e-12) & (discriminant >= 0.0) & (t >= 0.0)
            valid &= np.abs(origin[2] + t * vertical) <= PIER_HALF_HEIGHT
            distances = np.minimum(distances, np.where(valid, t, self._sonar_max_range))

        for cap_z in (-PIER_HALF_HEIGHT, PIER_HALF_HEIGHT):
            t = (cap_z - origin[2]) / np.where(np.abs(vertical) > 1e-12, vertical, np.inf)
            cap_hits = origin[:2] + t[:, None] * horizontal
            valid = (np.abs(vertical) > 1e-12) & (t >= 0.0)
            valid &= np.sum(cap_hits ** 2, axis=1) <= PIER_RADIUS ** 2
            distances = np.minimum(distances, np.where(valid, t, self._sonar_max_range))
        return distances

    def _heading_error(self) -> float:
        yaw = atan2(self._rotation[1, 0], self._rotation[0, 0])
        difference = self._waypoint_headings[self._waypoint_index] - yaw
        return atan2(sin(difference), cos(difference))

    def _observation(self, position_error: np.ndarray) -> np.ndarray:
        observation = np.empty(self.observation_space.shape, dtype=np.float32)
        observation[:3] = self._rotation.T @ position_error
        heading_error = self._heading_error()
        observation[5:8] = self._velocity[:3]
        observation[8] = self._velocity[5]
        sonar = self._sonar_distances(self._rotation)
        if self.enable_dr:
            observation[:3] += self.np_random.normal(0.0, 0.01, size=3)
            heading_error += self.np_random.normal(0.0, 0.005)
            observation[5:9] += self.np_random.normal(0.0, 0.01, size=4)
            hits = sonar < self._sonar_max_range
            sonar[hits] += self.np_random.normal(0.0, 0.02, size=np.count_nonzero(hits))
        observation[3:5] = sin(heading_error), cos(heading_error)
        sonar = np.clip(sonar, SONAR_MIN_RANGE, self._sonar_max_range)
        observation[9:] = sonar / self._sonar_max_range
        return np.clip(observation, self.observation_space.low, self.observation_space.high)

    def _info(
        self, distance: float, collision: bool = False, success: bool = False,
    ) -> dict[str, Any]:
        return {
            'phase': self._phase,
            'waypoint_index': self._waypoint_index,
            'target_distance': distance,
            'station_keep_time': self._station_steps * self.dt,
            'current_speed': float(hypot(self._current_world[0], self._current_world[1])),
            'fluid_density': float(self._fluid_density),
            'offshore_mode': self._active_offshore_mode,
            'collision': collision,
            'is_success': success,
        }
