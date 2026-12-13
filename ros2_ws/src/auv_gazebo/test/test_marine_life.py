"""Unit and integration-contract tests for dynamic marine life obstacles."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PKG_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from marine_life_engine import (  # noqa: E402
    MarineLifeEngine,
    build_fish_sdf,
    load_marine_life_config,
)

CONFIG_PATH = PKG_ROOT / "config" / "marine_life.yaml"
MESHES_DIR = PKG_ROOT / "models" / "marine_life" / "meshes"
ATTRIBUTION_PATH = PKG_ROOT / "models" / "marine_life" / "ATTRIBUTION.md"


def test_assets_and_attribution_exist() -> None:
    cfg = load_marine_life_config(CONFIG_PATH, preset="standard")
    assert len(cfg.species) == 7
    for name, spec in cfg.species.items():
        glb = MESHES_DIR / f"{name}.glb"
        assert glb.is_file(), f"Missing GLB mesh: {glb}"
        data = glb.read_bytes()
        assert data[:4] == b"glTF", f"Invalid GLB header for {glb}"
        assert len(data) > 5_000

        sdf_str = build_fish_sdf(f"test_{name}", spec, scale=1.0, enable_collision=True)
        root = ET.fromstring(sdf_str)
        assert root.find(".//mesh/uri").text == spec.mesh_uri
        assert root.find(".//collision/geometry/box/size") is not None

        sdf_no_col = build_fish_sdf(f"test_{name}", spec, scale=1.0, enable_collision=False)
        root_no_col = ET.fromstring(sdf_no_col)
        assert root_no_col.find(".//collision") is None

    attr_text = ATTRIBUTION_PATH.read_text(encoding="utf-8")
    assert "Quaternius" in attr_text
    assert "CC0" in attr_text


@pytest.mark.parametrize("preset", ["decorative", "standard", "stress_test", "controlled_encounter"])
def test_presets_load_and_disabled_toggle(preset: str) -> None:
    cfg = load_marine_life_config(CONFIG_PATH, preset=preset)
    assert cfg.enabled is True
    assert cfg.max_active_entities > 0

    cfg_off = load_marine_life_config(CONFIG_PATH, preset=preset, overrides={"enabled": False})
    engine = MarineLifeEngine(cfg_off)
    actions = engine.step(0.0, 0.1, [0.95, 0.0, -3.65])
    assert not actions.to_spawn
    assert not actions.to_update
    assert len(engine.active_entities) == 0


def test_oil_rig_keeps_one_shark_and_dolphin_in_outer_inspection_lane() -> None:
    cfg = load_marine_life_config(CONFIG_PATH, preset="standard", overrides={"site_mode": "oil_rig"})
    engine = MarineLifeEngine(cfg)
    robot = np.array([-17.0, -9.0, -4.0])
    engine.step(0.0, 0.1, robot)

    for species in ("shark", "dolphin"):
        matching = [entity for entity in engine.active_entities if entity.species == species]
        assert len(matching) == 1
        route = matching[0].waypoints
        assert np.all((-28.0 <= route[:, 0]) & (route[:, 0] <= -25.0))
        assert np.linalg.norm(route[0] - robot) >= cfg.min_spawn_distance_from_robot
        assert np.min(np.linalg.norm(route - robot, axis=1)) < 12.0
    assert len(engine.active_entities) == cfg.initial_active_count


def test_oil_rig_fish_routes_clear_the_default_inspection_area() -> None:
    cfg = load_marine_life_config(
        CONFIG_PATH, preset="standard",
        overrides={"site_mode": "oil_rig", "exterior_route_probability": 0.0},
    )
    engine = MarineLifeEngine(cfg)
    robot = np.array([-17.0, -9.0, -6.0])
    inspection_center = np.array([-16.0, -9.0])
    for _ in range(50):
        route = engine._generate_oil_rig_trajectory(cfg.species["small_fish"], 1.0, robot, 0.7)
        assert route is not None
        assert np.min(np.linalg.norm(route[:, :2] - inspection_center, axis=1)) >= 7.7


def test_lifecycle_bounds_collision_safety_and_pooling() -> None:
    cfg = load_marine_life_config(CONFIG_PATH, preset="stress_test", overrides={"random_seed": 77})
    engine = MarineLifeEngine(cfg)
    robot_pos = np.array([0.95, 0.0, -3.65])

    dt = 0.2
    prev_positions: dict[str, np.ndarray] = {}
    max_observed_active = 0

    for step_idx in range(1500):  # 300 sim seconds
        t = step_idx * dt
        actions = engine.step(t, dt, robot_pos)

        # Mark newly spawned as active in sim
        for ent, _ in actions.to_spawn:
            ent.spawned_in_sim = True
            dist_robot = float(np.linalg.norm(ent.position - robot_pos))
            assert dist_robot >= cfg.min_spawn_distance_from_robot - 1e-6

        active = engine.active_entities
        max_observed_active = max(max_observed_active, len(active))
        assert len(active) <= cfg.max_active_entities

        # Category caps respected
        for spec in cfg.species.values():
            cat_count = sum(1 for e in active if e.category == spec.category)
            assert cat_count <= spec.max_active

        # Smooth movement, depth bounds, and no penetration of pier/steel_pile
        for ent in active:
            x, y, z = float(ent.position[0]), float(ent.position[1]), float(ent.position[2])
            assert cfg.depth_min_z - 1e-6 <= z <= cfg.depth_max_z + 1e-6
            for obs in cfg.static_obstacles:
                if obs.z_min <= z <= obs.z_max:
                    assert math.hypot(x - obs.x, y - obs.y) > obs.radius

            if ent.entity_name in prev_positions and ent.distance_traveled > ent.speed_mps * dt * 1.5:
                disp = float(np.linalg.norm(ent.position - prev_positions[ent.entity_name]))
                max_step = max(ent.current_speed_mps, ent.speed_mps * 1.95) * dt * 1.3 + 0.12
                assert disp <= max_step
            prev_positions[ent.entity_name] = ent.position.copy()

        for ent in actions.to_park:
            prev_positions.pop(ent.entity_name, None)

    summary = engine.summary()
    assert max_observed_active > 0
    assert summary["total_despawned"] > 0, "Entities should naturally despawn over 300s"
    assert len(engine.entities) <= cfg.max_active_entities + len(cfg.species) * 2


def test_seeded_reproducibility() -> None:
    cfg1 = load_marine_life_config(CONFIG_PATH, preset="standard", overrides={"random_seed": 123})
    cfg2 = load_marine_life_config(CONFIG_PATH, preset="standard", overrides={"random_seed": 123})
    e1 = MarineLifeEngine(cfg1)
    e2 = MarineLifeEngine(cfg2)
    robot = [0.95, 0.0, -3.65]
    for i in range(50):
        e1.step(i * 0.2, 0.2, robot)
        e2.step(i * 0.2, 0.2, robot)
    p1 = {e.entity_name: e.position.tolist() for e in e1.active_entities}
    p2 = {e.entity_name: e.position.tolist() for e in e2.active_entities}
    assert p1 == p2


def test_controlled_encounter_crosses_robot_fov() -> None:
    cfg = load_marine_life_config(CONFIG_PATH, preset="controlled_encounter")
    engine = MarineLifeEngine(cfg)
    robot = np.array([0.95, 0.0, -3.65])

    min_dist_to_front = float("inf")
    front_target = robot + np.array([1.4, 0.0, 0.0])
    for i in range(400):  # 40 sim seconds
        engine.step(i * 0.1, 0.1, robot)
        for ent in engine.active_entities:
            d = float(np.linalg.norm(ent.position - front_target))
            min_dist_to_front = min(min_dist_to_front, d)

    assert min_dist_to_front < 1.0, f"Controlled fish did not cross robot front (min_dist={min_dist_to_front})"
