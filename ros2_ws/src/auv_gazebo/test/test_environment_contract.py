"""Offline contract checks for A2 assets; no ROS or Gazebo process required."""

from __future__ import annotations

import json
import math
import re
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))
from current_profile import CurrentProfile  # noqa: E402


class EnvironmentContractTest(unittest.TestCase):
    def test_all_sdf_and_model_configs_are_well_formed_xml(self):
        xml_files = list((PACKAGE / "worlds").glob("*.sdf"))
        xml_files += list((PACKAGE / "models").rglob("*.sdf"))
        xml_files += list((PACKAGE / "models").rglob("model.config"))
        self.assertGreaterEqual(len(xml_files), 7)
        for path in xml_files:
            with self.subTest(path=str(path.relative_to(PACKAGE))):
                ET.parse(path)

    def test_world_has_required_physics_and_world_systems(self):
        root = ET.parse(PACKAGE / "worlds" / "submerged_pier.sdf").getroot()
        world = root.find("world")
        self.assertIsNotNone(world)
        self.assertEqual(world.findtext("gravity"), "0 0 -9.81")
        self.assertEqual(world.findtext("physics/max_step_size"), "0.001")
        self.assertEqual(world.findtext("physics/dart/collision_detector"), "fcl")
        plugins = {plugin.attrib.get("filename") for plugin in world.findall("plugin")}
        for required in (
            "gz-sim-physics-system",
            "gz-sim-user-commands-system",
            "gz-sim-scene-broadcaster-system",
            "gz-sim-sensors-system",
            "gz-sim-imu-system",
            "gz-sim-buoyancy-system",
        ):
            self.assertIn(required, plugins)
        buoyancy = world.find("plugin[@filename='gz-sim-buoyancy-system']")
        self.assertEqual(buoyancy.findtext("uniform_fluid_density"), "1025")
        self.assertEqual(buoyancy.findtext("enable"), "bluerov2_heavy::base_link")

    def test_referenced_model_meshes_exist(self):
        for path in (PACKAGE / "models").rglob("*.sdf"):
            root = ET.parse(path).getroot()
            for uri in root.findall(".//uri"):
                value = (uri.text or "").strip()
                if not value.startswith("model://"):
                    continue
                relative = Path(*value.removeprefix("model://").split("/"))
                candidate = PACKAGE / "models" / relative
                self.assertTrue(candidate.is_file(), f"missing model asset: {value}")

    def test_bridge_contract_mapping(self):
        bridge = (PACKAGE / "config" / "ros_gz_bridge.yaml").read_text(encoding="utf-8")
        required = {
            '"/clock"', '"/bluerov2/imu"', '"/bluerov2/dvl/velocity"',
            '"/bluerov2/depth/pressure"', '"/bluerov2/camera/image"',
            '"/bluerov2/sonar/points"', '"/environment/ocean_current"',
            '"/model/bluerov2_heavy/ocean_current"',
        }
        for topic in range(1, 9):
            required.add(f'"/thrusters/cmd_{topic}"')
            required.add(f'"/model/bluerov2_heavy/joint/thruster_{topic}_joint/cmd_thrust"')
        for value in required:
            with self.subTest(value=value):
                self.assertIn(value, bridge)
        self.assertIn('ros_topic_name: "/dvl/vel_raw"', bridge)
        ros_topics = re.findall(r'^- ros_topic_name: "([^"]+)"$', bridge, re.MULTILINE)
        self.assertEqual(len(ros_topics), len(set(ros_topics)), "ROS bridge topics must be unique")

    def test_bridge_names_match_the_a1_sensor_and_thruster_model(self):
        repo_root = PACKAGE.parents[2]
        model_path = repo_root / "ros2_ws" / "src" / "auv_description" / "urdf" / "bluerov2_heavy.sdf"
        model = ET.parse(model_path).getroot()
        model_topics = {node.text.strip() for node in model.findall(".//sensor/topic") if node.text}
        model_topics |= {node.text.strip() for node in model.findall(".//plugin/topic") if node.text}
        for expected in (
            "/bluerov2/imu", "/bluerov2/dvl/velocity", "/bluerov2/depth/pressure",
            "/bluerov2/camera/image", "/bluerov2/sonar",
        ):
            with self.subTest(topic=expected):
                self.assertIn(expected, model_topics)
        model_text = model_path.read_text(encoding="utf-8")
        bridge = (PACKAGE / "config" / "ros_gz_bridge.yaml").read_text(encoding="utf-8")
        self.assertIn('gz_topic_name: "/bluerov2/sonar/points"', bridge)
        for index in range(1, 9):
            self.assertIn(f"thruster_{index}_joint", model_text)

    def test_procedural_defect_meshes_sit_on_the_declared_structure_surfaces(self):
        expectations = (
            ("marine_biofouling/meshes/algae.obj", 0.560, 3.5),
            ("steel_corrosion/meshes/rust.obj", 0.148, 3.4),
        )
        for relative, expected_radius, max_abs_z in expectations:
            vertices = []
            path = PACKAGE / "models" / relative
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("v "):
                    _, x, y, z = line.split()
                    vertices.append((float(x), float(y), float(z)))
            self.assertGreater(len(vertices), 20)
            radii = [math.hypot(x, y) for x, y, _ in vertices]
            self.assertLess(max(abs(radius - expected_radius) for radius in radii), 1e-5)
            self.assertLessEqual(max(abs(z) for _, _, z in vertices), max_abs_z)

        crack_model = ET.parse(PACKAGE / "models" / "concrete_cracks" / "model.sdf").getroot()
        crack_visuals = crack_model.findall(".//visual")
        self.assertEqual(len(crack_visuals), 3)
        for visual in crack_visuals:
            fields = [float(value) for value in (visual.findtext("pose") or "").split()]
            radial_center = math.hypot(fields[0], fields[1])
            texture = visual.findtext("material/pbr/metal/albedo_map")
            self.assertAlmostEqual(radial_center, 0.557, places=5)
            self.assertTrue(texture.startswith("model://submerged_pier/materials/crack_underwater_"))
            self.assertTrue((PACKAGE / "models" / texture.removeprefix("model://")).is_file())
            self.assertEqual(visual.findtext("geometry/mesh/uri"), "model://concrete_cracks/meshes/cracks.obj")
        mesh_text = (PACKAGE / "models" / "concrete_cracks" / "meshes" / "cracks.obj").read_text(encoding="utf-8")
        self.assertIn("vt 0.00000000 0.00000000", mesh_text)
        self.assertIn("f 1/1/1 2/2/2", mesh_text)

    def test_ground_truth_structure_centers_match_world_includes(self):
        truth = json.loads((PACKAGE / "config" / "defect_ground_truth.json").read_text(encoding="utf-8"))
        world = ET.parse(PACKAGE / "worlds" / "submerged_pier.sdf").getroot()
        includes = {
            include.findtext("name"): [float(value) for value in include.findtext("pose").split()[:3]]
            for include in world.findall(".//include")
        }
        self.assertEqual(truth["pier"]["center_m"], includes["submerged_pier"])
        self.assertEqual(truth["steel_pile"]["center_m"], includes["steel_pile"])

    def test_scenarios_and_ground_truth_have_required_classes(self):
        scenarios = json.loads((PACKAGE / "config" / "scenarios.json").read_text(encoding="utf-8"))
        self.assertEqual(set(scenarios), {"E1", "E2", "E3", "E4"})
        self.assertEqual(scenarios["E2"]["speed_mps"], 0.5)
        truth = json.loads((PACKAGE / "config" / "defect_ground_truth.json").read_text(encoding="utf-8"))
        self.assertEqual({entry["class"] for entry in truth["defects"]}, {"crack", "corrosion", "biofouling"})
        for entry in truth["defects"]:
            self.assertEqual(len(entry["position_m"]), 3)
            self.assertEqual(len(entry["extent_m"]), 3)

    def test_current_profiles_and_seed_reproducibility(self):
        self.assertEqual(CurrentProfile("E1", 12).vector(2.0), (0.0, 0.0, 0.0))
        e2_vector = CurrentProfile("E2", 12).vector(2.0)
        self.assertAlmostEqual(e2_vector[0], 0.0, places=12)
        self.assertAlmostEqual(e2_vector[1], 0.5, places=12)
        self.assertEqual(e2_vector[2], 0.0)
        first = CurrentProfile("E3", 42)
        repeat = CurrentProfile("E3", 42)
        other = CurrentProfile("E3", 43)
        values = [first.vector(index * 0.25) for index in range(481)]
        for vector in values:
            speed = math.hypot(vector[0], vector[1])
            self.assertGreaterEqual(speed, 0.2 - 1e-9)
            self.assertLessEqual(speed, 0.6 + 1e-9)
        self.assertEqual(values, [repeat.vector(index * 0.25) for index in range(481)])
        self.assertNotEqual(values, [other.vector(index * 0.25) for index in range(481)])
        self.assertEqual(first.vector(0.0), CurrentProfile("E4", 42).vector(0.0))

    def test_launch_and_runtime_scripts_are_syntax_valid(self):
        for path in (
            PACKAGE / "launch" / "simulation.launch.py",
            PACKAGE / "scripts" / "current_disturbance_node.py",
            PACKAGE / "scripts" / "dvl_stamp_relay.py",
            PACKAGE / "scripts" / "robot_response_recorder.py",
            PACKAGE / "scripts" / "generate_defect_meshes.py",
            PACKAGE / "scripts" / "generate_defect_textures.py",
            PACKAGE / "scripts" / "generate_sdnet_underwater_textures.py",
            PACKAGE / "scripts" / "measure_sensor_rates.py",
            PACKAGE / "scripts" / "thruster_surge_probe.py",
            PACKAGE / "scripts" / "thruster_channel_probe.py",
        ):
            compile(path.read_text(encoding="utf-8"), str(path), "exec")

    def test_generated_texture_assets_are_valid_png_files(self):
        for relative in (
            "submerged_pier/materials/concrete_albedo.png",
            "steel_pile/materials/steel_albedo.png",
            "submerged_pier/materials/crack_underwater_01.png",
            "submerged_pier/materials/crack_underwater_02.png",
            "submerged_pier/materials/crack_underwater_03.png",
        ):
            data = (PACKAGE / "models" / relative).read_bytes()
            with self.subTest(asset=relative):
                self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(data), 1000)

    def test_sdnet_crack_sources_are_kept_and_cited_by_ground_truth(self):
        truth = json.loads((PACKAGE / "config" / "defect_ground_truth.json").read_text(encoding="utf-8"))
        crack_entries = [entry for entry in truth["defects"] if entry["class"] == "crack"]
        self.assertEqual(len(crack_entries), 3)
        for entry in crack_entries:
            source_path = PACKAGE / "models" / entry["source_image"]
            self.assertTrue(source_path.is_file())
            self.assertEqual(entry["extent_m"], [0.30, 0.002, 0.30])
            self.assertEqual(entry["texture_scale_factor"], 5.0)


if __name__ == "__main__":
    unittest.main()
