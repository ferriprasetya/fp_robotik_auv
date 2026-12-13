"""Pure-Python dynamic marine life lifecycle, trajectory, and SDF engine.

Manages randomized spawn scheduling, collision-safe 3D spline trajectories,
swimming orientation/undulation, despawn rules, and object pooling without
requiring a live ROS 2 or Gazebo runtime (enabling fast unit testing).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml


@dataclass(frozen=True)
class CylinderObstacle:
    name: str
    x: float
    y: float
    radius: float
    z_min: float
    z_max: float


@dataclass(frozen=True)
class SpeciesSpec:
    name: str
    category: str
    mesh_uri: str
    base_dims: Tuple[float, float, float]
    size_axis: int
    size_min: float
    size_max: float
    speed_min: float
    speed_max: float
    max_active: int
    weight: float


@dataclass
class MarineLifeConfig:
    enabled: bool = True
    random_seed: int = 42
    max_active_entities: int = 13
    spawn_interval_min: float = 5.0
    spawn_interval_max: float = 20.0
    initial_active_count: int = 4
    enable_swimming_animation: bool = True
    enable_collision: bool = True
    encounter_probability: float = 0.30
    min_spawn_distance_from_robot: float = 7.0
    min_despawn_distance_from_robot: float = 6.8
    use_object_pooling: bool = True
    update_rate_hz: float = 15.0
    controlled_crossing: bool = False
    world_name: str = "submerged_pier_inspection"
    bounds_xy: Tuple[float, float] = (-13.5, 13.5)
    depth_min_z: float = -7.10
    depth_max_z: float = -0.90
    park_pose_z: float = -50.0
    static_obstacles: List[CylinderObstacle] = field(default_factory=list)
    species: Dict[str, SpeciesSpec] = field(default_factory=dict)


@dataclass
class FishEntity:
    entity_name: str
    species: str
    category: str
    scale: float
    speed_mps: float
    waypoints: np.ndarray  # shape (N, 3)
    segment_lengths: np.ndarray  # shape (N-1,)
    total_length: float
    distance_traveled: float = 0.0
    phase_offset: float = 0.0
    active: bool = True
    spawned_in_sim: bool = False
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class StepActions:
    to_spawn: List[Tuple[FishEntity, str]] = field(default_factory=list)
    to_update: List[FishEntity] = field(default_factory=list)
    to_park: List[FishEntity] = field(default_factory=list)
    to_remove: List[str] = field(default_factory=list)


def load_marine_life_config(
    yaml_path: str | Path,
    preset: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> MarineLifeConfig:
    with open(yaml_path, "r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)

    preset_name = preset or raw.get("default_preset", "standard")
    presets = raw.get("presets", {})
    if preset_name not in presets:
        raise ValueError(
            f"Unknown marine_life preset {preset_name!r}; choose from {list(presets.keys())}"
        )

    p_cfg = dict(presets[preset_name])
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                p_cfg[k] = v

    world_cfg = raw.get("world", {})
    obstacles = [
        CylinderObstacle(
            name=str(obs["name"]),
            x=float(obs["x"]),
            y=float(obs["y"]),
            radius=float(obs["radius"]),
            z_min=float(obs["z_min"]),
            z_max=float(obs["z_max"]),
        )
        for obs in world_cfg.get("static_obstacles", [])
    ]

    species_map: Dict[str, SpeciesSpec] = {}
    for s_name, s_val in raw.get("species", {}).items():
        dims = tuple(float(x) for x in s_val["base_dims"])
        species_map[s_name] = SpeciesSpec(
            name=s_name,
            category=str(s_val["category"]),
            mesh_uri=str(s_val["mesh_uri"]),
            base_dims=(dims[0], dims[1], dims[2]),
            size_axis=int(s_val["size_axis"]),
            size_min=float(s_val["size_min"]),
            size_max=float(s_val["size_max"]),
            speed_min=float(s_val["speed_min"]),
            speed_max=float(s_val["speed_max"]),
            max_active=int(s_val["max_active"]),
            weight=float(s_val["weight"]),
        )

    bounds = world_cfg.get("bounds_xy", [-13.5, 13.5])
    return MarineLifeConfig(
        enabled=bool(p_cfg.get("enabled", True)),
        random_seed=int(p_cfg.get("random_seed", 42)),
        max_active_entities=int(p_cfg.get("max_active_entities", 13)),
        spawn_interval_min=float(p_cfg.get("spawn_interval_min", 5.0)),
        spawn_interval_max=float(p_cfg.get("spawn_interval_max", 20.0)),
        initial_active_count=int(p_cfg.get("initial_active_count", 4)),
        enable_swimming_animation=bool(p_cfg.get("enable_swimming_animation", True)),
        enable_collision=bool(p_cfg.get("enable_collision", True)),
        encounter_probability=float(p_cfg.get("encounter_probability", 0.30)),
        min_spawn_distance_from_robot=float(p_cfg.get("min_spawn_distance_from_robot", 7.0)),
        min_despawn_distance_from_robot=float(p_cfg.get("min_despawn_distance_from_robot", 6.8)),
        use_object_pooling=bool(p_cfg.get("use_object_pooling", True)),
        update_rate_hz=float(p_cfg.get("update_rate_hz", 15.0)),
        controlled_crossing=bool(p_cfg.get("controlled_crossing", False)),
        world_name=str(world_cfg.get("name", "submerged_pier_inspection")),
        bounds_xy=(float(bounds[0]), float(bounds[1])),
        depth_min_z=float(world_cfg.get("depth_min_z", -7.10)),
        depth_max_z=float(world_cfg.get("depth_max_z", -0.90)),
        park_pose_z=float(world_cfg.get("park_pose_z", -50.0)),
        static_obstacles=obstacles,
        species=species_map,
    )


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """Convert Euler RPY (radians) to quaternion (x, y, z, w)."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def build_fish_sdf(
    entity_name: str,
    spec: SpeciesSpec,
    scale: float,
    enable_collision: bool = True,
) -> str:
    """Build a lightweight static SDF 1.9 model with visual GLB mesh and box collision."""
    # Tight collision box covering ~85% of the bounding box for realistic FCL contact
    cx = max(0.08, spec.base_dims[0] * scale * 0.85)
    cy = max(0.05, spec.base_dims[1] * scale * 0.85)
    cz = max(0.05, spec.base_dims[2] * scale * 0.85)

    collision_xml = ""
    if enable_collision:
        collision_xml = (
            f"      <collision name='body_collision'>\n"
            f"        <geometry><box><size>{cx:.4f} {cy:.4f} {cz:.4f}</size></box></geometry>\n"
            f"      </collision>\n"
        )

    return (
        "<?xml version='1.0'?>\n"
        "<sdf version='1.9'>\n"
        f"  <model name='{entity_name}'>\n"
        "    <static>true</static>\n"
        "    <link name='body'>\n"
        f"{collision_xml}"
        "      <visual name='body_visual'>\n"
        "        <geometry>\n"
        "          <mesh>\n"
        f"            <uri>{spec.mesh_uri}</uri>\n"
        f"            <scale>{scale:.4f} {scale:.4f} {scale:.4f}</scale>\n"
        "          </mesh>\n"
        "        </geometry>\n"
        "      </visual>\n"
        "    </link>\n"
        "  </model>\n"
        "</sdf>\n"
    )


def _catmull_rom_chain(control_pts: np.ndarray, samples_per_seg: int = 12) -> np.ndarray:
    """Evaluate a smooth Catmull-Rom spline through 3D control points."""
    n = len(control_pts)
    if n < 2:
        return control_pts.copy()

    padded = np.vstack([control_pts[0], control_pts, control_pts[-1]])
    out: List[np.ndarray] = []
    for i in range(n - 1):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(i == n - 2))
        for t in ts:
            t2 = t * t
            t3 = t2 * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pt)
    return np.asarray(out, dtype=np.float64)


class MarineLifeEngine:
    """Deterministic, seeded manager for dynamic marine life entities."""

    def __init__(self, config: MarineLifeConfig) -> None:
        self.cfg = config
        self.rng = np.random.default_rng(config.random_seed)
        self.entities: Dict[str, FishEntity] = {}
        self._pool: Dict[str, List[FishEntity]] = {}
        self._id_counter = 0
        self._next_spawn_time: float = 0.0
        self._initialized = False
        self._total_spawned = 0
        self._total_despawned = 0

    @property
    def active_entities(self) -> List[FishEntity]:
        return [e for e in self.entities.values() if e.active]

    def _category_active_count(self, category: str) -> int:
        return sum(1 for e in self.entities.values() if e.active and e.category == category)

    def _is_point_clear_of_structures(
        self, point: Sequence[float], clearance: float
    ) -> bool:
        x, y, z = float(point[0]), float(point[1]), float(point[2])
        if z < self.cfg.depth_min_z or z > self.cfg.depth_max_z:
            return False
        for obs in self.cfg.static_obstacles:
            if obs.z_min - clearance <= z <= obs.z_max + clearance:
                dist = math.hypot(x - obs.x, y - obs.y)
                if dist < obs.radius + clearance:
                    return False
        return True

    def _push_point_clear(self, point: np.ndarray, clearance: float) -> np.ndarray:
        pt = point.astype(np.float64).copy()
        pt[2] = float(np.clip(pt[2], self.cfg.depth_min_z, self.cfg.depth_max_z))
        for obs in self.cfg.static_obstacles:
            if obs.z_min - clearance <= pt[2] <= obs.z_max + clearance:
                dx = pt[0] - obs.x
                dy = pt[1] - obs.y
                dist = math.hypot(dx, dy)
                min_dist = obs.radius + clearance
                if dist < min_dist:
                    if dist < 1e-6:
                        dx, dy, dist = 1.0, 0.0, 1.0
                    pt[0] = obs.x + (dx / dist) * min_dist
                    pt[1] = obs.y + (dy / dist) * min_dist
        return pt

    def _choose_species(self) -> Optional[SpeciesSpec]:
        candidates: List[SpeciesSpec] = []
        weights: List[float] = []
        for spec in self.cfg.species.values():
            if self._category_active_count(spec.category) < spec.max_active:
                candidates.append(spec)
                weights.append(spec.weight)
        if not candidates:
            return None
        probs = np.asarray(weights, dtype=np.float64)
        probs /= probs.sum()
        idx = int(self.rng.choice(len(candidates), p=probs))
        return candidates[idx]

    def _generate_trajectory(
        self,
        spec: SpeciesSpec,
        scale: float,
        robot_pos: np.ndarray,
    ) -> Optional[np.ndarray]:
        half_len = 0.5 * spec.base_dims[0] * scale
        half_wid = 0.5 * spec.base_dims[1] * scale
        clearance = max(half_len, half_wid) + 0.55

        if self.cfg.controlled_crossing:
            # Deterministic crossing trajectory 1.6 m ahead of robot (+X) from -Y to +Y
            rx, ry, rz = float(robot_pos[0]), float(robot_pos[1]), float(robot_pos[2])
            cross_x = rx + 1.4
            cross_z = float(np.clip(rz, self.cfg.depth_min_z + 0.3, self.cfg.depth_max_z - 0.3))
            ctrl = np.array(
                [
                    [cross_x, ry - 4.5, cross_z - 0.15],
                    [cross_x - 0.1, ry - 1.5, cross_z],
                    [cross_x, ry + 0.5, cross_z + 0.1],
                    [cross_x + 0.1, ry + 4.5, cross_z],
                    [cross_x + 0.2, ry + 8.5, cross_z],
                ],
                dtype=np.float64,
            )
            spline = _catmull_rom_chain(ctrl, samples_per_seg=14)
            return np.array([self._push_point_clear(p, clearance) for p in spline])

        pier_center = np.array([3.0, 0.0], dtype=np.float64)
        b_min, b_max = self.cfg.bounds_xy
        max_r = min(abs(b_min), abs(b_max)) - 1.0

        for _ in range(30):
            entry_angle = float(self.rng.uniform(0.0, 2.0 * math.pi))
            entry_r = float(self.rng.uniform(8.5, min(11.5, max_r)))
            start_xy = pier_center + entry_r * np.array(
                [math.cos(entry_angle), math.sin(entry_angle)]
            )
            start_z = float(self.rng.uniform(self.cfg.depth_min_z + 0.4, self.cfg.depth_max_z - 0.4))
            start = np.array([start_xy[0], start_xy[1], start_z], dtype=np.float64)

            if float(np.linalg.norm(start - robot_pos)) < self.cfg.min_spawn_distance_from_robot:
                continue
            if not self._is_point_clear_of_structures(start, clearance):
                continue

            exit_angle = entry_angle + math.pi + float(self.rng.uniform(-0.7, 0.7))
            exit_r = float(self.rng.uniform(9.5, min(12.0, max_r)))
            end_xy = pier_center + exit_r * np.array(
                [math.cos(exit_angle), math.sin(exit_angle)]
            )
            end_z = float(
                np.clip(
                    start_z + float(self.rng.uniform(-1.2, 1.2)),
                    self.cfg.depth_min_z + 0.4,
                    self.cfg.depth_max_z - 0.4,
                )
            )
            end = np.array([end_xy[0], end_xy[1], end_z], dtype=np.float64)

            # Decide whether this fish passes near the inspection corridor (encounter)
            is_encounter = float(self.rng.random()) < self.cfg.encounter_probability
            if is_encounter:
                offset_xy = self.rng.uniform(-1.5, 1.5, size=2)
                mid = np.array(
                    [
                        robot_pos[0] + 1.2 + offset_xy[0],
                        robot_pos[1] + offset_xy[1],
                        float(
                            np.clip(
                                robot_pos[2] + float(self.rng.uniform(-0.8, 0.8)),
                                self.cfg.depth_min_z + 0.4,
                                self.cfg.depth_max_z - 0.4,
                            )
                        ),
                    ],
                    dtype=np.float64,
                )
            else:
                mid_angle = entry_angle + float(self.rng.choice([-1.0, 1.0])) * float(
                    self.rng.uniform(0.9, 1.8)
                )
                mid_r = float(self.rng.uniform(4.0, 7.5))
                mid_xy = pier_center + mid_r * np.array(
                    [math.cos(mid_angle), math.sin(mid_angle)]
                )
                mid_z = float(
                    np.clip(
                        0.5 * (start_z + end_z) + float(self.rng.uniform(-0.9, 0.9)),
                        self.cfg.depth_min_z + 0.4,
                        self.cfg.depth_max_z - 0.4,
                    )
                )
                mid = np.array([mid_xy[0], mid_xy[1], mid_z], dtype=np.float64)

            p1 = self._push_point_clear(0.5 * (start + mid), clearance)
            p2 = self._push_point_clear(mid, clearance)
            p3 = self._push_point_clear(0.5 * (mid + end), clearance)
            ctrl = np.vstack([start, p1, p2, p3, end])
            spline = _catmull_rom_chain(ctrl, samples_per_seg=24)
            spline = np.array([self._push_point_clear(p, clearance) for p in spline])
            # Reject trajectories where obstacle push caused a sharp jump across a pillar
            if float(np.max(np.linalg.norm(np.diff(spline, axis=0), axis=1))) > 0.8:
                continue
            return spline

        return None

    def _sample_pose(
        self, entity: FishEntity, sim_time: float
    ) -> Tuple[np.ndarray, Tuple[float, float, float]]:
        d = float(np.clip(entity.distance_traveled, 0.0, entity.total_length))
        cum = np.concatenate([[0.0], np.cumsum(entity.segment_lengths)])
        idx = int(np.searchsorted(cum, d, side="right")) - 1
        idx = max(0, min(idx, len(entity.segment_lengths) - 1))
        seg_len = max(float(entity.segment_lengths[idx]), 1e-6)
        alpha = (d - float(cum[idx])) / seg_len
        p0 = entity.waypoints[idx]
        p1 = entity.waypoints[idx + 1]
        pos = p0 + alpha * (p1 - p0)
        spec = self.cfg.species.get(entity.species)
        if spec is not None:
            clearance = 0.5 * max(spec.base_dims[0], spec.base_dims[1]) * entity.scale + 0.35
            pos = self._push_point_clear(pos, clearance)

        tangent = p1 - p0
        horiz = math.hypot(float(tangent[0]), float(tangent[1]))
        yaw = math.atan2(float(tangent[1]), float(tangent[0])) if horiz > 1e-6 else entity.rpy[2]
        pitch = -math.atan2(float(tangent[2]), max(horiz, 1e-6))
        pitch = float(np.clip(pitch, -0.55, 0.55))
        roll = 0.0

        if self.cfg.enable_swimming_animation:
            # Subtle natural swimming undulation (tail-wag yaw + gentle roll)
            freq = 1.6 + 1.8 * entity.speed_mps
            phase = 2.0 * math.pi * freq * sim_time + entity.phase_offset
            yaw += 0.06 * math.sin(phase)
            roll += 0.04 * math.sin(phase)

        return pos, (roll, pitch, yaw)

    def _spawn_one(
        self, sim_time: float, robot_pos: np.ndarray, actions: StepActions
    ) -> bool:
        if len(self.active_entities) >= self.cfg.max_active_entities:
            return False

        spec = self._choose_species()
        if spec is None:
            return False

        target_size = float(self.rng.uniform(spec.size_min, spec.size_max))
        scale = target_size / spec.base_dims[spec.size_axis]
        speed = float(self.rng.uniform(spec.speed_min, spec.speed_max))
        waypoints = self._generate_trajectory(spec, scale, robot_pos)
        if waypoints is None:
            return False

        seg_vecs = np.diff(waypoints, axis=0)
        seg_lens = np.linalg.norm(seg_vecs, axis=1)
        total_len = float(np.sum(seg_lens))
        if total_len < 1.0:
            return False

        # Try reusing a parked entity from the pool of the same species
        pooled_list = self._pool.get(spec.name, [])
        if self.cfg.use_object_pooling and pooled_list:
            entity = pooled_list.pop()
            entity.speed_mps = speed
            entity.waypoints = waypoints
            entity.segment_lengths = seg_lens
            entity.total_length = total_len
            entity.distance_traveled = 0.0
            entity.phase_offset = float(self.rng.uniform(0.0, 2.0 * math.pi))
            entity.active = True
            entity.position, entity.rpy = self._sample_pose(entity, sim_time)
            actions.to_update.append(entity)
            self._total_spawned += 1
            return True

        self._id_counter += 1
        entity_name = f"marine_life_{spec.name}_{self._id_counter:03d}"
        entity = FishEntity(
            entity_name=entity_name,
            species=spec.name,
            category=spec.category,
            scale=scale,
            speed_mps=speed,
            waypoints=waypoints,
            segment_lengths=seg_lens,
            total_length=total_len,
            distance_traveled=0.0,
            phase_offset=float(self.rng.uniform(0.0, 2.0 * math.pi)),
            active=True,
            spawned_in_sim=False,
        )
        entity.position, entity.rpy = self._sample_pose(entity, sim_time)
        self.entities[entity_name] = entity
        sdf_xml = build_fish_sdf(
            entity_name=entity_name,
            spec=spec,
            scale=scale,
            enable_collision=self.cfg.enable_collision,
        )
        actions.to_spawn.append((entity, sdf_xml))
        self._total_spawned += 1
        return True

    def step(
        self, sim_time: float, dt: float, robot_pos: Sequence[float]
    ) -> StepActions:
        """Advance all marine life entities by dt seconds of simulation time."""
        actions = StepActions()
        if not self.cfg.enabled:
            return actions

        r_pos = np.asarray(robot_pos, dtype=np.float64)

        if not self._initialized:
            self._initialized = True
            for _ in range(min(self.cfg.initial_active_count, self.cfg.max_active_entities)):
                self._spawn_one(sim_time, r_pos, actions)
            self._next_spawn_time = sim_time + float(
                self.rng.uniform(self.cfg.spawn_interval_min, self.cfg.spawn_interval_max)
            )
            return actions

        # Advance active entities & check natural despawn
        for entity in list(self.active_entities):
            entity.distance_traveled += entity.speed_mps * max(0.0, dt)
            entity.position, entity.rpy = self._sample_pose(entity, sim_time)

            dist_to_robot = float(np.linalg.norm(entity.position - r_pos))
            out_of_bounds = (
                abs(float(entity.position[0])) > abs(self.cfg.bounds_xy[1])
                or abs(float(entity.position[1])) > abs(self.cfg.bounds_xy[1])
            )
            finished = entity.distance_traveled >= entity.total_length

            if finished and (
                dist_to_robot >= self.cfg.min_despawn_distance_from_robot or out_of_bounds
            ):
                entity.active = False
                self._total_despawned += 1
                if self.cfg.use_object_pooling:
                    entity.position = np.array([0.0, 0.0, self.cfg.park_pose_z], dtype=np.float64)
                    entity.rpy = (0.0, 0.0, 0.0)
                    self._pool.setdefault(entity.species, []).append(entity)
                    actions.to_park.append(entity)
                else:
                    del self.entities[entity.entity_name]
                    actions.to_remove.append(entity.entity_name)
            else:
                actions.to_update.append(entity)

        # Scheduled randomized spawn
        if sim_time >= self._next_spawn_time:
            self._spawn_one(sim_time, r_pos, actions)
            self._next_spawn_time = sim_time + float(
                self.rng.uniform(self.cfg.spawn_interval_min, self.cfg.spawn_interval_max)
            )

        return actions

    def summary(self) -> Dict[str, Any]:
        active = self.active_entities
        by_cat: Dict[str, int] = {}
        for e in active:
            by_cat[e.category] = by_cat.get(e.category, 0) + 1
        return {
            "active_count": len(active),
            "pooled_count": sum(len(v) for v in self._pool.values()),
            "total_spawned": self._total_spawned,
            "total_despawned": self._total_despawned,
            "by_category": by_cat,
        }
