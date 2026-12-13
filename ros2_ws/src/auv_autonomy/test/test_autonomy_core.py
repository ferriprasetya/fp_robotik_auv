"""Unit tests for auv_autonomy sensor compression, ONNX inference, and waypoint math."""

from __future__ import annotations

from math import pi
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import onnxruntime as ort

# Allow running pure-math + ONNX tests outside a sourced ROS 2 environment
if 'rclpy' not in sys.modules:
    try:
        import rclpy  # noqa: F401
    except ImportError:
        for mod_name in (
            'rclpy',
            'rclpy.node',
            'rclpy.qos',
            'geometry_msgs',
            'geometry_msgs.msg',
            'nav_msgs',
            'nav_msgs.msg',
            'sensor_msgs',
            'sensor_msgs.msg',
            'std_msgs',
            'std_msgs.msg',
        ):
            m = ModuleType(mod_name)
            sys.modules[mod_name] = m
        sys.modules['rclpy.node'].Node = object
        sys.modules['rclpy.qos'].qos_profile_sensor_data = None
        sys.modules['geometry_msgs.msg'].PoseStamped = object
        sys.modules['nav_msgs.msg'].Odometry = object
        sys.modules['sensor_msgs.msg'].LaserScan = object
        sys.modules['sensor_msgs.msg'].PointCloud2 = object
        sys.modules['sensor_msgs.msg'].PointField = type('PointField', (), {'FLOAT32': 7})
        sys.modules['std_msgs.msg'].Float32MultiArray = object

from auv_autonomy.sensor_processor_node import (  # noqa: E402
    LIDAR_MAX_RANGE,
    SONAR_MAX_RANGE,
    _quat_to_rot_matrix,
    compress_lidar_points,
    compress_sonar_points,
)


MODELS_DIR = Path(__file__).resolve().parents[1] / 'models'


def test_compress_sonar_empty_returns_ones() -> None:
    sectors = compress_sonar_points(np.empty((0, 3), dtype=np.float32))
    assert sectors.shape == (15,)
    assert np.allclose(sectors, 1.0)


def test_compress_sonar_center_hit() -> None:
    # Point directly ahead at 3.0 m -> elevation bin 1 (0 deg), azimuth bin 2 (0 deg) => flat idx 7
    pts = np.array([[3.0, 0.0, 0.0]], dtype=np.float32)
    sectors = compress_sonar_points(pts)
    assert np.isclose(sectors[7], 3.0 / SONAR_MAX_RANGE, atol=1e-5)
    other = np.delete(sectors, 7)
    assert np.allclose(other, 1.0)


def test_compress_lidar_360_bins() -> None:
    # Point directly ahead (+X, az=0) -> bin 8; directly behind (-X, az=-pi) -> bin 0
    pts = np.array([[6.0, 0.0, 0.0], [-3.0, -0.01, 0.0]], dtype=np.float32)
    sectors = compress_lidar_points(pts)
    assert sectors.shape == (16,)
    assert np.isclose(sectors[8], 6.0 / LIDAR_MAX_RANGE, atol=1e-5)
    assert np.isclose(sectors[0], 3.0 / LIDAR_MAX_RANGE, atol=1e-5)


def test_quat_to_rot_matrix_yaw_90() -> None:
    rot = _quat_to_rot_matrix(0.0, 0.0, np.sin(pi / 4), np.cos(pi / 4))
    # World +Y should map to body +X when rotated +90 deg around Z
    rel_body = rot.T @ np.array([0.0, 2.0, 0.0])
    assert np.allclose(rel_body, [2.0, 0.0, 0.0], atol=1e-6)


def test_shipped_onnx_models_inference() -> None:
    for name in ('inspect_policy.onnx', 'inspect_policy_nodr.onnx', 'inspect_policy_s202.onnx'):
        model_path = MODELS_DIR / name
        if not model_path.is_file():
            continue
        sess = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
        inp = sess.get_inputs()[0]
        obs_dim = int(inp.shape[1])
        assert obs_dim in (24, 40)
        dummy = np.zeros((1, obs_dim), dtype=np.float32)
        out = sess.run([sess.get_outputs()[0].name], {inp.name: dummy})[0]
        assert out.shape == (1, 4)
        assert np.all(np.isfinite(out))
