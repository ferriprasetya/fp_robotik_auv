"""Offline 6-DOF BlueROV2 inspection environment for Gymnasium.

Supports both:
  - Legacy single-pillar mode (`world_mode="submerged_pier"`, O_t in R^24)
  - Locked v2 offshore oil rig mode (`world_mode="oil_rig"`, O_t in R^40 with 360-deg LiDAR,
    multi-pipe battered legs, horizontal/diagonal X-bracing, 3x6 tight conductor pipe bay,
    7-species dynamic marine life obstacles, and Copernicus Java Sea waves/currents).
"""

from __future__ import annotations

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

# Legacy single-pillar geometry (submerged_pier.sdf)
PIER_CENTER = np.array([3.0, 0.0, -3.65])
PIER_RADIUS = 0.55
PIER_HALF_HEIGHT = 3.5
PIER_SEABED_Z = -7.85

# Oil rig geometry (oil_rig.sdf / rig.obj)
OIL_RIG_SEABED_Z = -40.15

# Sensor mounting offsets in base_link (bluerov2_heavy.sdf)
SONAR_OFFSET = np.array([0.156437, 0.0, 0.195842])
SONAR_MIN_RANGE = 0.10
LIDAR_OFFSET = np.array([0.0, 0.0, 0.22])
LIDAR_MIN_RANGE = 0.15
LIDAR_MAX_RANGE = 12.0
LIDAR_AZIMUTH_BINS = 16
LIDAR_ELEVATION_RAYS = 3
HULL_RADIUS = 0.30

# 7 marine life species calibrated from ros2_ws/src/auv_gazebo/config/marine_life.yaml
# (name, radius_min, radius_max, speed_min, speed_max, weight)
MARINE_SPECIES = (
    ('whale', 1.40, 2.20, 0.40, 0.90, 0.08),
    ('shark', 0.60, 1.00, 0.60, 1.50, 0.14),
    ('dolphin', 0.50, 0.80, 0.80, 1.80, 0.08),
    ('manta_ray', 0.45, 0.70, 0.35, 0.85, 0.08),
    ('medium_fish_1', 0.25, 0.42, 0.25, 1.10, 0.14),
    ('medium_fish_2', 0.25, 0.42, 0.25, 1.10, 0.14),
    ('small_fish', 0.12, 0.22, 0.15, 1.00, 0.34),
)
MARINE_SPECIES_WEIGHTS = np.array([s[5] for s in MARINE_SPECIES], dtype=np.float64)
MARINE_SPECIES_WEIGHTS /= MARINE_SPECIES_WEIGHTS.sum()

FISH_DENSITY_PRESETS = {
    'standard': {'count': 4, 'crossing_prob': 0.45},
    'stress_test': {'count': 8, 'crossing_prob': 0.75},
    'controlled_encounter': {'count': 2, 'crossing_prob': 1.00},
}


def _skew(vector: np.ndarray) -> np.ndarray:
    """Return the matrix for the cross product with vector."""
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _build_oil_rig_segments() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 3D pipe/capsule segments (A, B, R) approximating oil_rig/rig.obj underwater jacket.

    Includes:
      - 8 battered main legs (x in [-14.2..-17.8, +14.2..+17.8], y in {-31, -9, +9, +31}, z in [0, -40.15])
      - Horizontal framing beams at z = -12.0 m and z = -38.0 m
      - Diagonal X-bracing between tiers on west/east and transverse frames
      - 3x6 = 18 vertical conductor pipes in x in {3.5, 6.0, 8.5}, y in [13.0..25.0] (clear gap ~1.7-1.8 m)
    """
    seg_a: list[list[float]] = []
    seg_b: list[list[float]] = []
    seg_r: list[float] = []

    def add(p0: tuple[float, float, float], p1: tuple[float, float, float], r: float) -> None:
        seg_a.append([float(p0[0]), float(p0[1]), float(p0[2])])
        seg_b.append([float(p1[0]), float(p1[1]), float(p1[2])])
        seg_r.append(float(r))

    def leg_xy(sx: float, sy: float, z: float) -> tuple[float, float]:
        # Linear batter from z=0 (x=14.2, y=9/30) to z=-40 (x=17.8, y=9/32)
        frac = min(1.0, max(0.0, -z / 40.0))
        x = sx * (14.2 + 3.6 * frac)
        y_base = 9.0 if abs(sy) < 1.5 else 30.0
        y_slope = 0.0 if abs(sy) < 1.5 else 2.0
        y = (1.0 if sy > 0 else -1.0) * (y_base + y_slope * frac)
        return x, y

    # 1. 8 battered jacket legs
    for sx in (-1.0, 1.0):
        for sy in (-2.0, -1.0, 1.0, 2.0):
            x0, y0 = leg_xy(sx, sy, 0.0)
            x1, y1 = leg_xy(sx, sy, OIL_RIG_SEABED_Z)
            add((x0, y0, 0.0), (x1, y1, OIL_RIG_SEABED_Z), 0.60)

    # 2. Horizontal framing beams at z = -12.0 and z = -38.0
    for z_tier in (-12.0, -38.0):
        # Transverse beams (west <-> east)
        for sy in (-2.0, -1.0, 1.0, 2.0):
            p_w = (*leg_xy(-1.0, sy, z_tier), z_tier)
            p_e = (*leg_xy(1.0, sy, z_tier), z_tier)
            add(p_w, p_e, 0.38)
        # Longitudinal beams along west and east faces
        for sx in (-1.0, 1.0):
            for sy0, sy1 in ((-2.0, -1.0), (-1.0, 1.0), (1.0, 2.0)):
                p0 = (*leg_xy(sx, sy0, z_tier), z_tier)
                p1 = (*leg_xy(sx, sy1, z_tier), z_tier)
                add(p0, p1, 0.38)

    # 3. Diagonal X-bracing between z=0..-12 and z=-12..-38
    for z_top, z_bot in ((0.0, -12.0), (-12.0, -38.0)):
        # Side faces (west & east)
        for sx in (-1.0, 1.0):
            for sy0, sy1 in ((-2.0, -1.0), (-1.0, 1.0), (1.0, 2.0)):
                t0 = (*leg_xy(sx, sy0, z_top), z_top)
                t1 = (*leg_xy(sx, sy1, z_top), z_top)
                b0 = (*leg_xy(sx, sy0, z_bot), z_bot)
                b1 = (*leg_xy(sx, sy1, z_bot), z_bot)
                add(t0, b1, 0.32)
                add(t1, b0, 0.32)
        # Inner transverse faces (y = -9 and y = +9)
        for sy in (-1.0, 1.0):
            tw = (*leg_xy(-1.0, sy, z_top), z_top)
            te = (*leg_xy(1.0, sy, z_top), z_top)
            bw = (*leg_xy(-1.0, sy, z_bot), z_bot)
            be = (*leg_xy(1.0, sy, z_bot), z_bot)
            add(tw, be, 0.32)
            add(te, bw, 0.32)

    # 4. 3x6 = 18 vertical conductor pipes (x in {3.5, 6.0, 8.5}, y in [13.0..25.0])
    # Center-to-center spacing: 2.5 m (X), 2.4 m (Y); radius 0.35 m -> clear gap 1.7-1.8 m
    for cx in (3.5, 6.0, 8.5):
        for cy in (13.0, 15.4, 17.8, 20.2, 22.6, 25.0):
            add((cx, cy, 0.0), (cx, cy, OIL_RIG_SEABED_Z), 0.35)

    return (
        np.asarray(seg_a, dtype=np.float64),
        np.asarray(seg_b, dtype=np.float64),
        np.asarray(seg_r, dtype=np.float64),
    )


def _ray_capsules_distances(
    origin: np.ndarray,
    directions: np.ndarray,
    seg_a: np.ndarray,
    seg_ab: np.ndarray,
    seg_len_sq: np.ndarray,
    seg_r: np.ndarray,
    max_range: float,
) -> np.ndarray:
    """Vectorized ray vs finite-cylinder/capsule intersection for M rays and K segments.

    Returns (M,) array of minimum hit distances clipped to max_range.
    """
    n_rays = directions.shape[0]
    if seg_a.shape[0] == 0:
        return np.full(n_rays, max_range, dtype=np.float64)

    # Vector from segment start A to ray origin: (K, 3)
    w0 = origin[None, :] - seg_a  # (K, 3)
    # Segment unit axis u: (K, 3)
    seg_len = np.sqrt(np.maximum(seg_len_sq, 1e-12))
    u = seg_ab / seg_len[:, None]  # (K, 3)

    # Project ray direction D (M, 3) and w0 (K, 3) onto plane perpendicular to u
    # d_dot_u: (M, K)
    d_dot_u = directions @ u.T
    # w_dot_u: (K,)
    w_dot_u = np.sum(w0 * u, axis=1)

    # Quadratic coefficients for infinite cylinder: a*t^2 + 2*b*t + c = 0
    # a = 1 - (d.u)^2   (since |d| = 1)
    a = np.maximum(1.0 - d_dot_u * d_dot_u, 0.0)  # (M, K)
    # b = d.w0 - (d.u)(w0.u)
    b = (directions @ w0.T) - d_dot_u * w_dot_u[None, :]  # (M, K)
    # c = |w0|^2 - (w0.u)^2 - r^2
    c = np.sum(w0 * w0, axis=1) - w_dot_u * w_dot_u - seg_r * seg_r  # (K,)

    disc = b * b - a * c[None, :]  # (M, K)
    valid_cyl = (a > 1e-10) & (disc >= 0.0)
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    t_hit = (-b - sqrt_disc) / np.where(a > 1e-10, a, 1.0)  # (M, K)

    # Check axial coordinate s along segment u: s = w0.u + t * (d.u) in [0, seg_len]
    s_hit = w_dot_u[None, :] + t_hit * d_dot_u
    valid_hit = valid_cyl & (t_hit >= 0.0) & (t_hit < max_range) & (s_hit >= 0.0) & (s_hit <= seg_len[None, :])
    t_masked = np.where(valid_hit, t_hit, max_range)
    return np.min(t_masked, axis=1)


def _ray_spheres_distances(
    origin: np.ndarray,
    directions: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    max_range: float,
) -> np.ndarray:
    """Vectorized ray vs sphere intersection for M rays and F moving marine life obstacles."""
    n_rays = directions.shape[0]
    if centers.shape[0] == 0:
        return np.full(n_rays, max_range, dtype=np.float64)

    oc = origin[None, :] - centers  # (F, 3)
    b = directions @ oc.T  # (M, F)
    c = np.sum(oc * oc, axis=1) - radii * radii  # (F,)
    disc = b * b - c[None, :]  # (M, F)
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    t_hit = -b - sqrt_disc
    valid = (disc >= 0.0) & (t_hit >= 0.0) & (t_hit < max_range)
    return np.min(np.where(valid, t_hit, max_range), axis=1)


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
        self.enable_dr = enable_dr if enable_dr is not None else bool(config.get('enable_dr', True))
        self.world_mode = str(config.get('world_mode', 'submerged_pier')).lower()
        if self.world_mode not in ('submerged_pier', 'oil_rig'):
            raise ValueError(f"Unsupported world_mode={self.world_mode!r}; use 'submerged_pier' or 'oil_rig'")

        default_lidar = self.world_mode == 'oil_rig'
        default_fish = self.world_mode == 'oil_rig'
        self.enable_lidar = bool(config.get('enable_lidar', default_lidar))
        self.enable_fish = bool(config.get('enable_fish', default_fish))
        self.fish_density = str(config.get('fish_density', 'standard')).lower()
        if self.fish_density not in FISH_DENSITY_PRESETS:
            raise ValueError(
                f"Unknown fish_density={self.fish_density!r}; expected one of {sorted(FISH_DENSITY_PRESETS)}"
            )
        self.pipe_gap_prob = float(config.get('pipe_gap_prob', 0.35 if self.world_mode == 'oil_rig' else 0.0))
        self.stress_scale = float(config.get('stress_scale', 1.0))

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
        self._ideal_standoff = float(inspection['ideal_standoff_distance'])
        self._minimum_standoff = float(inspection['standoff_min'])
        self._position_tolerance = float(inspection['station_keep_error_tol'])
        self._station_steps_required = int(np.ceil(inspection['station_keep_duration'] / self.dt))
        self._sonar_max_range = float(inspection['sonar_max_range'])
        self._seabed_z = OIL_RIG_SEABED_Z if self.world_mode == 'oil_rig' else PIER_SEABED_Z

        # Precompute oil rig 3D segments once
        if self.world_mode == 'oil_rig':
            self._seg_a, self._seg_b, self._seg_r = _build_oil_rig_segments()
            self._seg_ab = self._seg_b - self._seg_a
            self._seg_len_sq = np.sum(self._seg_ab * self._seg_ab, axis=1)
            self._seg_mid = 0.5 * (self._seg_a + self._seg_b)
            self._seg_half_len = 0.5 * np.sqrt(self._seg_len_sq) + self._seg_r
        else:
            self._seg_a = np.empty((0, 3), dtype=np.float64)
            self._seg_b = np.empty((0, 3), dtype=np.float64)
            self._seg_r = np.empty((0,), dtype=np.float64)
            self._seg_ab = np.empty((0, 3), dtype=np.float64)
            self._seg_len_sq = np.empty((0,), dtype=np.float64)
            self._seg_mid = np.empty((0, 3), dtype=np.float64)
            self._seg_half_len = np.empty((0,), dtype=np.float64)

        # Front 15-sector sonar rays (elevation-major: 3 x 5)
        azimuth = np.linspace(-pi / 3, pi / 3, inspection['sonar_azimuth_bins'])
        elevation = np.linspace(-pi / 12, pi / 12, inspection['sonar_elevation_bins'])
        az_grid, el_grid = np.meshgrid(azimuth, elevation)
        self._sonar_rays = np.column_stack((
            (np.cos(el_grid) * np.cos(az_grid)).ravel(),
            (np.cos(el_grid) * np.sin(az_grid)).ravel(),
            np.sin(el_grid).ravel(),
        ))

        # 360-deg LiDAR rays (16 horizontal bins x 3 vertical elevations within +-20 deg)
        lidar_az = np.linspace(-pi, pi, LIDAR_AZIMUTH_BINS, endpoint=False) + (pi / LIDAR_AZIMUTH_BINS)
        lidar_el = np.array([-pi / 12, 0.0, pi / 12], dtype=np.float64)
        l_az, l_el = np.meshgrid(lidar_az, lidar_el)
        self._lidar_rays = np.column_stack((
            (np.cos(l_el) * np.cos(l_az)).ravel(),
            (np.cos(l_el) * np.sin(l_az)).ravel(),
            np.sin(l_el).ravel(),
        ))

        position_limit = LIDAR_MAX_RANGE if self.enable_lidar else self._sonar_max_range
        sensor_bins = len(self._sonar_rays) + (LIDAR_AZIMUTH_BINS if self.enable_lidar else 0)
        self.observation_space = gym.spaces.Box(
            low=np.array([-position_limit] * 3 + [-1.0] * 2 + [-np.inf] * 4
                         + [0.0] * sensor_bins, dtype=np.float32),
            high=np.array([position_limit] * 3 + [1.0] * 2 + [np.inf] * 4
                          + [1.0] * sensor_bins, dtype=np.float32),
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

        # Default legacy waypoints (overwritten per episode in oil_rig mode)
        bearings = np.linspace(pi, 3 * pi, 9)
        radius = PIER_RADIUS + self._ideal_standoff
        self._legacy_waypoints = PIER_CENTER + np.column_stack((
            radius * np.cos(bearings), radius * np.sin(bearings), 0.5 * np.sin(bearings),
        ))
        self._legacy_headings = bearings - pi
        self._waypoints = self._legacy_waypoints.copy()
        self._waypoint_headings = self._legacy_headings.copy()
        self._scenario_type = 'pier'
        self._max_steps = int(config.get('max_steps', 1200 if self.world_mode == 'oil_rig' else 1000))

        # Dynamic marine life arrays
        self._fish_pos = np.empty((0, 3), dtype=np.float64)
        self._fish_vel = np.empty((0, 3), dtype=np.float64)
        self._fish_rad = np.empty((0,), dtype=np.float64)
        self._fish_bounds_center = np.zeros(3, dtype=np.float64)

    def _sample_oil_rig_episode(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Generate either a battered-leg inspection or a tight pipe-gap traversal episode."""
        if self.np_random.random() < self.pipe_gap_prob:
            # Tight conductor pipe bay traversal: x in {3.5, 6.0, 8.5}, y in [13.0..25.0]
            # Corridor midlines: x in {4.75, 7.25}, y in {14.2, 16.6, 19.0, 21.4, 23.8}
            # Keep total path length (~9-10 m) physically feasible within 1200 steps + 5s station-keep
            z0 = float(self.np_random.uniform(-16.0, -4.0))
            corridor_x = float(self.np_random.choice([4.75, 7.25]))
            y_entry = 11.8
            y_turn = float(self.np_random.choice([14.2, 16.6]))
            other_x = 7.25 if corridor_x < 6.0 else 4.75
            waypoints = np.array([
                [corridor_x, 13.0, z0],
                [corridor_x, y_turn, z0 - 0.2],
                [other_x, y_turn, z0 + 0.2],
                [other_x, y_turn + 2.4, z0],
                [other_x, y_turn + 4.4, z0],
            ], dtype=np.float64)
            start_pos = np.array([corridor_x, y_entry, z0], dtype=np.float64)
            headings = np.zeros(len(waypoints), dtype=np.float64)
            for i in range(len(waypoints)):
                prev = start_pos if i == 0 else waypoints[i - 1]
                d = waypoints[i] - prev
                headings[i] = atan2(d[1], d[0])
            return start_pos, waypoints, headings, 'pipe_gap'

        # Battered inner leg inspection (matching Crack_01..15 locations on x=+-15..17.5, y=+-9)
        sx = float(self.np_random.choice([-1.0, 1.0]))
        sy = float(self.np_random.choice([-1.0, 1.0]))
        z_start = float(self.np_random.uniform(-22.0, -5.0))
        z_dir = 1.0 if z_start < -15.0 else -1.0
        leg_r = 0.60
        standoff = leg_r + self._ideal_standoff  # 2.10 m from leg centerline

        n_wp = 7
        z_vals = np.clip(np.linspace(z_start, z_start + z_dir * 6.0, n_wp), -34.0, -3.5)
        base_bearing = pi if sx < 0 else 0.0
        bearings = base_bearing + np.linspace(-0.75, 0.75, n_wp)

        waypoints = np.zeros((n_wp, 3), dtype=np.float64)
        headings = np.zeros(n_wp, dtype=np.float64)
        for i, (z_i, b_i) in enumerate(zip(z_vals, bearings)):
            frac = min(1.0, max(0.0, -z_i / 40.0))
            lx = sx * (14.2 + 3.6 * frac)
            ly = sy * 9.0
            waypoints[i] = [lx + standoff * cos(b_i), ly + standoff * sin(b_i), z_i]
            headings[i] = atan2(ly - waypoints[i, 1], lx - waypoints[i, 0])

        start_pos = waypoints[0].copy()
        start_pos[0] += 0.6 * cos(bearings[0])
        start_pos[1] += 0.6 * sin(bearings[0])
        return start_pos, waypoints, headings, 'battered_leg'

    def _spawn_fish_single(self, robot_pos: np.ndarray, crossing: bool) -> tuple[np.ndarray, np.ndarray, float]:
        if self._scenario_type == 'pipe_gap':
            # Only small/medium fish fit inside the 1.7 m conductor pipe bay (matching Gazebo)
            small_indices = [4, 5, 6]
            w = np.array([MARINE_SPECIES[i][5] for i in small_indices], dtype=np.float64)
            w /= w.sum()
            idx = int(self.np_random.choice(small_indices, p=w))
        else:
            idx = int(self.np_random.choice(len(MARINE_SPECIES), p=MARINE_SPECIES_WEIGHTS))
        _, r_min, r_max, v_min, v_max, _ = MARINE_SPECIES[idx]
        radius = float(self.np_random.uniform(r_min, r_max))
        speed = float(self.np_random.uniform(v_min, v_max))

        angle = float(self.np_random.uniform(-pi, pi))
        spawn_r = float(self.np_random.uniform(5.5, 11.0))
        z_off = float(self.np_random.uniform(-2.5, 2.5))
        pos = np.array([
            robot_pos[0] + spawn_r * cos(angle),
            robot_pos[1] + spawn_r * sin(angle),
            float(np.clip(robot_pos[2] + z_off, self._seabed_z + radius + 1.0, -radius - 0.8)),
        ], dtype=np.float64)

        if crossing:
            # Aim near a point slightly ahead of the robot so the agent must actively evade
            aim = robot_pos + self.np_random.uniform(-1.5, 1.5, size=3)
            aim[2] = float(np.clip(aim[2], self._seabed_z + radius + 1.0, -radius - 0.8))
            direction = aim - pos
        else:
            swim_yaw = float(self.np_random.uniform(-pi, pi))
            direction = np.array([cos(swim_yaw), sin(swim_yaw), float(self.np_random.uniform(-0.15, 0.15))])
        norm = float(np.linalg.norm(direction))
        vel = (direction / max(norm, 1e-6)) * speed
        return pos, vel, radius

    def _init_marine_life(self, robot_pos: np.ndarray) -> None:
        if not self.enable_fish:
            self._fish_pos = np.empty((0, 3), dtype=np.float64)
            self._fish_vel = np.empty((0, 3), dtype=np.float64)
            self._fish_rad = np.empty((0,), dtype=np.float64)
            return

        preset = FISH_DENSITY_PRESETS[self.fish_density]
        count = preset['count']
        c_prob = preset['crossing_prob']
        positions, velocities, radii = [], [], []
        for _ in range(count):
            crossing = bool(self.np_random.random() < c_prob)
            p, v, r = self._spawn_fish_single(robot_pos, crossing)
            positions.append(p)
            velocities.append(v)
            radii.append(r)
        self._fish_pos = np.asarray(positions, dtype=np.float64)
        self._fish_vel = np.asarray(velocities, dtype=np.float64)
        self._fish_rad = np.asarray(radii, dtype=np.float64)

    def _step_marine_life(self) -> None:
        if self._fish_pos.shape[0] == 0:
            return
        self._fish_pos += self._fish_vel * self.dt
        # Respawn fish that swim far away (> 14 m from robot) to maintain continuous encounters
        dists = np.linalg.norm(self._fish_pos - self._position[None, :], axis=1)
        preset = FISH_DENSITY_PRESETS[self.fish_density]
        for i in np.flatnonzero(dists > 14.0):
            crossing = bool(self.np_random.random() < preset['crossing_prob'])
            p, v, r = self._spawn_fish_single(self._position, crossing)
            self._fish_pos[i] = p
            self._fish_vel[i] = v
            self._fish_rad[i] = r

    def _distance_to_structure(self, pos: np.ndarray) -> float:
        if self.world_mode == 'submerged_pier':
            radial_distance = hypot(*(pos[:2] - PIER_CENTER[:2]))
            height_from_center = abs(pos[2] - PIER_CENTER[2])
            return hypot(
                max(0.0, radial_distance - PIER_RADIUS),
                max(0.0, height_from_center - PIER_HALF_HEIGHT),
            )
        # Vectorized point-to-capsule distance across all oil rig segments
        ap = pos[None, :] - self._seg_a
        t = np.clip(np.sum(ap * self._seg_ab, axis=1) / np.maximum(self._seg_len_sq, 1e-12), 0.0, 1.0)
        closest = self._seg_a + t[:, None] * self._seg_ab
        dists = np.linalg.norm(pos[None, :] - closest, axis=1) - self._seg_r
        return float(np.min(dists))

    def _nearby_segments_mask(self, origin: np.ndarray, max_range: float) -> np.ndarray:
        dists_to_mid = np.linalg.norm(self._seg_mid - origin[None, :], axis=1)
        return dists_to_mid <= (self._seg_half_len + max_range)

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

        if self.world_mode == 'oil_rig':
            start_pos, waypoints, headings, scenario_type = self._sample_oil_rig_episode()
            self._position = start_pos
            self._waypoints = waypoints
            self._waypoint_headings = headings
            self._scenario_type = scenario_type
            init_yaw = float(headings[0])
            cy, sy = cos(init_yaw), sin(init_yaw)
            self._rotation = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        else:
            self._waypoints = self._legacy_waypoints.copy()
            self._waypoint_headings = self._legacy_headings.copy()
            self._scenario_type = 'pier'
            self._position = self._waypoints[0].copy()
            self._position[0] -= 0.5
            self._rotation = np.eye(3)

        self._velocity = np.zeros(6)
        self._drag = self._nominal_drag.copy()
        self._active_offshore_mode = str(options.get('offshore_mode', self._default_offshore_mode))
        self._active_preset: dict[str, Any] | None = None
        self._gm_state = [0.0, 0.0, 0.0]
        self._wave_params = (0.0, 6.5, 0.0)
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
                s_lo, s_hi = dr['speed_range_mps']
                w_lo, w_hi = dr['wave_amplitude_range_m']
                t_lo, t_hi = dr['turbulence_amp_range']
                self._base_speed = float(self.np_random.uniform(s_lo, s_hi * self.stress_scale))
                self._base_angle = float(self.np_random.uniform(-pi, pi))
                self._drag *= self.np_random.uniform(0.8, 1.2, size=self._drag.shape)
                rho = float(self.np_random.uniform(*dr['density_range_kg_m3']))
                wave_amp = float(self.np_random.uniform(w_lo, w_hi * self.stress_scale))
                wave_period = float(self.np_random.uniform(*dr['wave_period_range_s']))
                wave_dir = self._base_angle + float(self.np_random.uniform(-0.35, 0.35))
                self._wave_params = (wave_amp, wave_period, wave_dir)
                self._turb_amp = float(self.np_random.uniform(t_lo, t_hi * self.stress_scale))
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
        self._init_marine_life(self._position)
        error = self._waypoints[0] - self._position
        return self._observation(error), self._info(float(np.linalg.norm(error)))

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(action, -1.0, 1.0)
        self._step_count += 1
        target = self._waypoints[self._waypoint_index]
        previous_distance = float(np.linalg.norm(target - self._position))
        self._integrate(action)
        self._step_marine_life()

        distance = float(np.linalg.norm(target - self._position))
        distance_to_structure = self._distance_to_structure(self._position)

        if self._fish_pos.shape[0] > 0:
            fish_clearance = float(
                np.min(np.linalg.norm(self._fish_pos - self._position[None, :], axis=1) - self._fish_rad)
            )
        else:
            fish_clearance = float('inf')

        structure_collision = bool(
            distance_to_structure <= HULL_RADIUS
            or self._position[2] <= self._seabed_z + HULL_RADIUS
            or self._position[2] >= -HULL_RADIUS
        )
        fish_collision = bool(fish_clearance <= HULL_RADIUS)
        collision = structure_collision or fish_collision

        station_step = self._phase == 'STATION_KEEP' and distance < self._position_tolerance
        # Gentle decay on 1-frame wave gusts instead of instant wipeout (still requires 250 net steps < 0.15 m)
        self._station_steps = self._station_steps + 1 if station_step else max(0, self._station_steps - 2)
        success = self._station_steps >= self._station_steps_required and not collision
        heading_error = self._heading_error()

        # Adapt stand-off & proximity thresholds inside narrow conductor pipe corridors (~1.7-1.8 m gap)
        if self._scenario_type == 'pipe_gap':
            target_standoff = min(self._ideal_standoff, 0.85)
            min_clearance_thresh = 0.65
            standoff_scale = 0.25  # Avoid pushing robot away from pipe-bay entrance
        else:
            target_standoff = self._ideal_standoff
            min_clearance_thresh = self._minimum_standoff
            standoff_scale = 1.0

        min_obstacle_clearance = min(distance_to_structure, fish_clearance)
        weights = self.reward_weights

        # Smooth station-keeping gradient so policy actively locks within < 0.15 m against waves
        if self._phase == 'STATION_KEEP':
            station_reward = weights['r_station'] * (
                1.0 if station_step else 0.4 * exp(-distance / 0.25)
            )
        else:
            station_reward = 0.0

        waypoint_reached = (not collision and not success and distance < self._position_tolerance)
        waypoint_bonus = 0.0
        if waypoint_reached:
            if self._waypoint_index == len(self._waypoints) - 1:
                if self._phase != 'STATION_KEEP':
                    waypoint_bonus = 15.0
                self._phase = 'STATION_KEEP'
            else:
                waypoint_bonus = 15.0
                self._phase = 'INSPECT_SCAN'
                self._waypoint_index += 1

        success_bonus = 100.0 if success else 0.0
        reward = (
            weights['w1_progress'] * (previous_distance - distance)
            - weights['w2_heading'] * abs(heading_error)
            - weights['w3_standoff'] * standoff_scale * abs(distance_to_structure - target_standoff)
            - weights['w4_action'] * float(action @ action)
            - weights['w5_proximity'] * max(0.0, min_clearance_thresh - min_obstacle_clearance)
            + station_reward
            + waypoint_bonus
            + success_bonus
            - weights['r_collision'] * collision
        )

        terminated = collision or success
        error = self._waypoints[self._waypoint_index] - self._position
        info = self._info(
            float(np.linalg.norm(error)),
            collision=collision,
            success=success,
            structure_collision=structure_collision,
            fish_collision=fish_collision,
        )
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
            omega_mean = 2.0 * pi / period
            k_mean = (omega_mean * omega_mean) / self._gravity
            mean_dx, mean_dy = cos(theta), sin(theta)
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
        delta = self.dt * self._velocity[3:]
        angle = float(np.linalg.norm(delta))
        if angle > 1e-12:
            axis_skew = _skew(delta / angle)
            increment = sin(angle) * axis_skew + (2 * sin(angle / 2) ** 2) * (axis_skew @ axis_skew)
            self._rotation = rotation + rotation @ increment

    def _raycast_world(
        self, origin: np.ndarray, directions: np.ndarray, max_range: float,
    ) -> np.ndarray:
        """Raycast rays against active static structure + seabed + moving marine life."""
        if self.world_mode == 'submerged_pier':
            rel_origin = origin - PIER_CENTER
            horizontal = directions[:, :2]
            a = np.sum(horizontal ** 2, axis=1)
            b = horizontal @ rel_origin[:2]
            c = rel_origin[:2] @ rel_origin[:2] - PIER_RADIUS ** 2
            discriminant = b ** 2 - a * c
            roots = np.sqrt(np.maximum(discriminant, 0.0))
            distances = np.full(len(directions), max_range, dtype=np.float64)
            vertical = directions[:, 2]
            for numerator in (-b - roots, -b + roots):
                t = numerator / np.maximum(a, 1e-12)
                valid = (a > 1e-12) & (discriminant >= 0.0) & (t >= 0.0)
                valid &= np.abs(rel_origin[2] + t * vertical) <= PIER_HALF_HEIGHT
                distances = np.minimum(distances, np.where(valid, t, max_range))

            for cap_z in (-PIER_HALF_HEIGHT, PIER_HALF_HEIGHT):
                t = (cap_z - rel_origin[2]) / np.where(np.abs(vertical) > 1e-12, vertical, np.inf)
                cap_hits = rel_origin[:2] + t[:, None] * horizontal
                valid = (np.abs(vertical) > 1e-12) & (t >= 0.0)
                valid &= np.sum(cap_hits ** 2, axis=1) <= PIER_RADIUS ** 2
                distances = np.minimum(distances, np.where(valid, t, max_range))
        else:
            mask = self._nearby_segments_mask(origin, max_range)
            distances = _ray_capsules_distances(
                origin,
                directions,
                self._seg_a[mask],
                self._seg_ab[mask],
                self._seg_len_sq[mask],
                self._seg_r[mask],
                max_range,
            )

        # Seabed plane intersection
        vertical = directions[:, 2]
        down = vertical < -1e-6
        t_seabed = (self._seabed_z - origin[2]) / np.where(down, vertical, -1.0)
        seabed_valid = down & (t_seabed >= 0.0) & (t_seabed < max_range)
        distances = np.minimum(distances, np.where(seabed_valid, t_seabed, max_range))

        # Dynamic marine life sphere intersections
        if self._fish_pos.shape[0] > 0:
            fish_dists = _ray_spheres_distances(
                origin, directions, self._fish_pos, self._fish_rad, max_range
            )
            distances = np.minimum(distances, fish_dists)

        return distances

    def _sonar_distances(self, rotation: np.ndarray) -> np.ndarray:
        origin = self._position + rotation @ SONAR_OFFSET
        directions = self._sonar_rays @ rotation.T
        return self._raycast_world(origin, directions, self._sonar_max_range)

    def _lidar_distances(self, rotation: np.ndarray) -> np.ndarray:
        origin = self._position + rotation @ LIDAR_OFFSET
        directions = self._lidar_rays @ rotation.T
        raw = self._raycast_world(origin, directions, LIDAR_MAX_RANGE)
        # Reshape (3 elevations, 16 azimuth bins) and take min across elevation
        return np.min(raw.reshape(LIDAR_ELEVATION_RAYS, LIDAR_AZIMUTH_BINS), axis=0)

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
        lidar = self._lidar_distances(self._rotation) if self.enable_lidar else None

        if self.enable_dr:
            observation[:3] += self.np_random.normal(0.0, 0.01, size=3)
            heading_error += self.np_random.normal(0.0, 0.005)
            observation[5:9] += self.np_random.normal(0.0, 0.01, size=4)
            hits = sonar < self._sonar_max_range
            sonar[hits] += self.np_random.normal(0.0, 0.02, size=np.count_nonzero(hits))
            if lidar is not None:
                l_hits = lidar < LIDAR_MAX_RANGE
                lidar[l_hits] += self.np_random.normal(0.0, 0.02, size=np.count_nonzero(l_hits))

        observation[3:5] = sin(heading_error), cos(heading_error)
        sonar = np.clip(sonar, SONAR_MIN_RANGE, self._sonar_max_range)
        observation[9:24] = sonar / self._sonar_max_range
        if lidar is not None:
            lidar = np.clip(lidar, LIDAR_MIN_RANGE, LIDAR_MAX_RANGE)
            observation[24:40] = lidar / LIDAR_MAX_RANGE
        return np.clip(observation, self.observation_space.low, self.observation_space.high)

    def _info(
        self,
        distance: float,
        collision: bool = False,
        success: bool = False,
        structure_collision: bool = False,
        fish_collision: bool = False,
    ) -> dict[str, Any]:
        return {
            'phase': self._phase,
            'scenario_type': self._scenario_type,
            'world_mode': self.world_mode,
            'waypoint_index': self._waypoint_index,
            'target_distance': distance,
            'station_keep_time': self._station_steps * self.dt,
            'current_speed': float(hypot(self._current_world[0], self._current_world[1])),
            'fluid_density': float(self._fluid_density),
            'offshore_mode': self._active_offshore_mode,
            'collision': collision,
            'structure_collision': structure_collision,
            'fish_collision': fish_collision,
            'is_success': success,
        }
