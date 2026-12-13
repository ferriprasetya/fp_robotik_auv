"""Contract checks for the Anggota 1 deliverables (T2.1).

These tests do not need Gazebo; they catch parameter drift between the SDF,
the YAML mirror, the URDF frames, and contracts/hydrodynamics_params.yaml.
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SDF_PATH = PACKAGE_ROOT / "urdf" / "bluerov2_heavy.sdf"
URDF_PATH = PACKAGE_ROOT / "urdf" / "bluerov2_heavy.urdf.xacro"
YAML_PATH = PACKAGE_ROOT / "config" / "gazebo_params.yaml"
WORLD_PATH = PACKAGE_ROOT / "worlds" / "auv_test.sdf"

EXPECTED_THRUSTERS = [
    (1, (0.1355, -0.100, -0.0725), (0.7071, 0.7071, 0.0), (0.0, 1.5708, 0.7854)),
    (2, (0.1355, 0.100, -0.0725), (0.7071, -0.7071, 0.0), (0.0, 1.5708, -0.7854)),
    (3, (-0.1475, -0.100, -0.0725), (-0.7071, 0.7071, 0.0), (0.0, 1.5708, 2.3562)),
    (4, (-0.1475, 0.100, -0.0725), (-0.7071, -0.7071, 0.0), (0.0, 1.5708, -2.3562)),
    (5, (0.120, -0.218, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
    (6, (0.120, 0.218, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
    (7, (-0.120, -0.218, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
    (8, (-0.120, 0.218, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
]


@pytest.fixture(scope="module")
def sdf():
    return ET.parse(SDF_PATH).getroot()


@pytest.fixture(scope="module")
def params():
    with YAML_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _model(root):
    model = root.find("model")
    assert model is not None
    return model


def _link(model, name):
    link = model.find(f"link[@name='{name}']")
    assert link is not None, f"missing link {name}"
    return link


def _pose_text(element):
    pose = element.find("pose")
    return (0.0,) * 6 if pose is None else tuple(float(v) for v in pose.text.split())


def _sensor(model, name):
    sensor = model.find(f".//sensor[@name='{name}']")
    assert sensor is not None, f"missing sensor {name}"
    return sensor


def _rpy_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _mat_vec(matrix, vector):
    return tuple(sum(matrix[i][j] * vector[j] for j in range(3)) for i in range(3))


def _close(a, b, tol=1e-3):
    return abs(a - b) <= tol


def test_mass_and_inertia(sdf):
    model = _model(sdf)
    mass = sum(float(link.find("inertial/mass").text) for link in model.findall("link"))
    assert _close(mass, 11.5, 1e-6)

    base = _link(model, "base_link")
    inertia = base.find("inertial/inertia")
    assert _close(float(inertia.find("ixx").text), 0.16)
    assert _close(float(inertia.find("iyy").text), 0.16)
    assert _close(float(inertia.find("izz").text), 0.28)


def test_buoyancy_volume_and_cob(sdf, params):
    model = _model(sdf)
    base = _link(model, "base_link")
    collision = base.find("collision[@name='buoyancy_displacement']")
    assert collision is not None

    size = [float(v) for v in collision.find("geometry/box/size").text.split()]
    volume = size[0] * size[1] * size[2]
    assert _close(volume, params["robot"]["buoyancy_volume"], 1e-5)

    pose = _pose_text(collision)
    assert _close(pose[2], params["robot"]["cob"][2], 1e-9)

    displaced_mass = params["environment"]["fluid_density"] * volume
    assert _close(displaced_mass, params["robot"]["mass"], 2e-3)


def test_thruster_geometry_and_plugins(sdf, params):
    model = _model(sdf)
    plugins = [
        plugin
        for plugin in model.findall("plugin")
        if plugin.get("name") == "gz::sim::systems::Thruster"
    ]
    assert len(plugins) == params["actuation"]["num_thrusters"] == 8

    plugin_by_joint = {
        plugin.find("joint_name").text: plugin for plugin in plugins
    }

    for thruster_id, position, direction, _rpy in EXPECTED_THRUSTERS:
        link = _link(model, f"thruster_{thruster_id}")
        pose = _pose_text(link)
        for actual, expected in zip(pose[:3], position):
            assert _close(actual, expected, 1e-6)

        axis = _mat_vec(_rpy_matrix(*pose[3:]), (0.0, 0.0, 1.0))
        for actual, expected in zip(axis, direction):
            assert _close(actual, expected, 1e-5)

        joint = model.find(f"joint[@name='thruster_{thruster_id}_joint']")
        assert joint is not None
        assert [float(v) for v in joint.find("axis/xyz").text.split()] == [0.0, 0.0, 1.0]

        plugin = plugin_by_joint[f"thruster_{thruster_id}_joint"]
        assert plugin.find("namespace").text == "bluerov2_heavy"
        assert _close(float(plugin.find("max_thrust_cmd").text), 40.0)
        assert _close(float(plugin.find("min_thrust_cmd").text), -40.0)


def test_hydrodynamics_matches_yaml(sdf, params):
    model = _model(sdf)
    plugin = model.find("plugin[@name='gz::sim::systems::Hydrodynamics']")
    assert plugin is not None
    assert plugin.find("link_name").text == "base_link"

    assert plugin.find("disable_added_mass").text == "true"

    base = _link(model, "base_link")
    added_mass = base.find("inertial/fluid_added_mass")
    assert added_mass is not None
    for element, value in zip(
        ("xx", "yy", "zz", "pp", "qq", "rr"),
        params["robot"]["added_mass_diagonal"],
    ):
        assert _close(float(added_mass.find(element).text), value)

    mapping = {
        "xU": "linear_drag_diagonal",
        "xUabsU": "quadratic_drag_diagonal",
    }
    for sdf_name, yaml_name in mapping.items():
        values = params["robot"][yaml_name]
        assert _close(float(plugin.find(sdf_name).text), -values[0], 1e-6)

    assert _close(float(plugin.find("yV").text), -6.22)
    assert _close(float(plugin.find("zW").text), -5.18)
    assert _close(float(plugin.find("yVabsV").text), -21.66)
    assert _close(float(plugin.find("zWabsW").text), -36.99)


def test_sensors(sdf, params):
    model = _model(sdf)

    imu = _sensor(model, "imu_sensor")
    assert imu.get("type") == "imu"
    assert imu.find("topic").text == params["sensors"]["imu"]["gazebo_topic"]
    assert _close(float(imu.find("update_rate").text), 200.0)
    assert imu.find("gz_frame_id").text == "imu_link"

    camera = _sensor(model, "camera_sensor")
    assert camera.get("type") == "camera"
    assert camera.find("topic").text == params["sensors"]["camera"]["gazebo_topic"]
    assert _close(float(camera.find("update_rate").text), 30.0)
    assert int(camera.find("camera/image/width").text) == 640
    assert int(camera.find("camera/image/height").text) == 480
    assert _close(float(camera.find("camera/horizontal_fov").text), math.pi / 2, 1e-4)

    sonar = _sensor(model, "sonar_sensor")
    assert sonar.get("type") == "gpu_lidar"
    assert sonar.find("topic").text == "/bluerov2/sonar"
    assert _close(float(sonar.find("update_rate").text), 15.0)
    assert int(sonar.find("lidar/scan/horizontal/samples").text) == 5
    assert int(sonar.find("lidar/scan/vertical/samples").text) == 3
    assert _close(float(sonar.find("lidar/range/max").text), 6.0)

    lidar_360 = _sensor(model, "lidar_360_sensor")
    assert lidar_360.get("type") == "gpu_lidar"
    assert lidar_360.find("topic").text == "/bluerov2/lidar"
    assert _close(float(lidar_360.find("update_rate").text), 10.0)
    assert int(lidar_360.find("lidar/scan/horizontal/samples").text) == 360
    assert int(lidar_360.find("lidar/scan/vertical/samples").text) == 16
    assert _close(float(lidar_360.find("lidar/scan/horizontal/min_angle").text), -math.pi, 1e-4)
    assert _close(float(lidar_360.find("lidar/scan/horizontal/max_angle").text), math.pi, 1e-4)
    assert _close(float(lidar_360.find("lidar/range/max").text), 12.0)

    dvl = model.find("plugin[@name='auv::systems::DvlSensorSystem']")
    assert dvl is not None
    # base_link, because fixed child links are lumped by the physics engine.
    assert dvl.find("link_name").text == "base_link"
    assert params["sensors"]["dvl"]["link"] == "dvl_link"
    assert dvl.find("topic").text == "/bluerov2/dvl/velocity"
    assert _close(float(dvl.find("update_rate").text), 10.0)

    depth = model.find("plugin[@name='auv::systems::DepthPressureSystem']")
    assert depth is not None
    assert depth.find("link_name").text == "base_link"
    assert _close(float(depth.find("z_offset").text), 0.067992)
    assert depth.find("topic").text == "/bluerov2/depth/pressure"
    assert _close(float(depth.find("update_rate").text), 20.0)
    assert _close(float(depth.find("fluid_density").text), 1025.0)


def test_sensor_poses_match_yaml(sdf, params):
    model = _model(sdf)
    for sensor in ("imu", "camera", "sonar"):
        element = _sensor(model, f"{sensor}_sensor")
        pose = _pose_text(element)
        for actual, expected in zip(pose[:3], params["sensors"][sensor]["pose"]):
            assert _close(actual, expected, 1e-6), sensor


def test_urdf_frames():
    text = URDF_PATH.read_text(encoding="utf-8")
    for frame in (
        "base_link",
        "imu_link",
        "dvl_link",
        "depth_link",
        "camera_link",
        "sonar_link",
        "lidar_link",
        "thruster_1",
        "thruster_8",
    ):
        assert f'name="{frame}"' in text


def test_mesh_files_exist(sdf):
    model = _model(sdf)
    for mesh in model.findall(".//mesh"):
        uri = mesh.find("uri").text
        if "://" in uri:
            continue
        assert (SDF_PATH.parent / uri).resolve().exists(), uri


def test_world_physics_and_buoyancy():
    text = WORLD_PATH.read_text(encoding="utf-8")
    assert "<max_step_size>0.001</max_step_size>" in text
    assert "<uniform_fluid_density>1025</uniform_fluid_density>" in text
    assert "<enable>bluerov2_heavy::base_link</enable>" in text
