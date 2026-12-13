"""Unit, CNN ONNX, and Gazebo-frame regression tests for defect_detector_node (PIC: Anggota 4)."""

from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from auv_perception_baseline.defect_detector_node import (
    DetectorConfig,
    OnnxDefectClassifier,
    VALID_DEFECT_TYPES,
    analyze_lidar_surface_anomalies,
    detect_surface_defect,
    extract_standoff_from_points,
    project_defect_to_odom,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
A2_RESULTS_DIR = REPO_ROOT / 'evaluation' / 'results' / 'anggota_2'
ONNX_MODEL_PATH = Path(__file__).resolve().parents[1] / 'models' / 'defect_cnn.onnx'


def test_clean_surface_returns_none() -> None:
    cfg = DetectorConfig()
    img = np.full((480, 640, 3), 140, dtype=np.uint8)
    res = detect_surface_defect(img, cfg)
    assert res.defect_type == 'none'
    assert res.confidence == 0.0


def test_empty_image_is_safe() -> None:
    res = detect_surface_defect(np.empty((0, 0, 3), dtype=np.uint8))
    assert res.defect_type == 'none'
    assert res.confidence == 0.0


def test_detect_crack_synthetic() -> None:
    cfg = DetectorConfig()
    img = np.full((480, 640, 3), 160, dtype=np.uint8)
    cv2.line(img, (100, 50), (500, 420), (15, 15, 15), 6)
    res = detect_surface_defect(img, cfg)
    assert res.defect_type == 'crack'
    assert res.defect_type in VALID_DEFECT_TYPES
    assert cfg.min_confidence <= res.confidence <= 1.0


def test_detect_corrosion_synthetic() -> None:
    cfg = DetectorConfig()
    img = np.full((480, 640, 3), 140, dtype=np.uint8)
    cv2.rectangle(img, (180, 120), (420, 360), (20, 90, 200), -1)
    res = detect_surface_defect(img, cfg)
    assert res.defect_type == 'corrosion'
    assert cfg.min_confidence <= res.confidence <= 1.0


def test_detect_biofouling_synthetic() -> None:
    cfg = DetectorConfig()
    img = np.full((480, 640, 3), 140, dtype=np.uint8)
    cv2.rectangle(img, (150, 100), (450, 380), (40, 170, 50), -1)
    res = detect_surface_defect(img, cfg)
    assert res.defect_type == 'biofouling'
    assert cfg.min_confidence <= res.confidence <= 1.0


def test_extract_standoff_filters_nans_and_out_of_fov() -> None:
    pts = np.array([
        [np.nan, 0.0, 0.0],
        [np.inf, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.5, 2.0, 0.0],
        [8.5, 0.0, 0.0],
        [1.4, 0.05, 0.0],
        [1.6, -0.05, 0.0],
    ])
    dist = extract_standoff_from_points(
        pts, min_range=0.1, max_range=6.0, front_fov_rad=0.5236, default_distance=1.5
    )
    assert 1.35 <= dist <= 1.65

    empty_dist = extract_standoff_from_points(np.empty((0, 3)), default_distance=1.5)
    assert empty_dist == pytest.approx(1.5)


def test_project_defect_to_odom_with_yaw90() -> None:
    q_yaw90 = (0.0, 0.0, np.sin(np.pi / 4.0), np.cos(np.pi / 4.0))
    wx, wy, wz = project_defect_to_odom((1.0, 2.0, -3.0), q_yaw90, 1.5)
    assert wx == pytest.approx(1.0, abs=1e-6)
    assert wy == pytest.approx(3.5, abs=1e-6)
    assert wz == pytest.approx(-3.0, abs=1e-6)


def test_project_defect_with_sensor_offset_and_centroid() -> None:
    q_id = (0.0, 0.0, 0.0, 1.0)
    wx, wy, wz = project_defect_to_odom(
        odom_pos=(0.95, 0.0, -3.65),
        odom_quat_xyzw=q_id,
        standoff_distance=1.26,
        sensor_offset=(0.24, 0.0, 0.12),
        centroid_norm=(0.1, -0.1),
        camera_hfov_rad=1.5708,
    )
    assert wx == pytest.approx(2.45, abs=1e-3)
    assert wy < 0.0
    assert wz > -3.65 + 0.12


@pytest.mark.parametrize(
    ('filename', 'expected_class'),
    [
        ('camera_sdnet_pier.png', 'crack'),
        ('camera_pier_defects.png', 'biofouling'),
        ('camera_steel_corrosion.png', 'corrosion'),
    ],
)
def test_onnx_cnn_real_gazebo_frames(filename: str, expected_class: str) -> None:
    img_path = A2_RESULTS_DIR / filename
    if not (ONNX_MODEL_PATH.exists() and img_path.exists()):
        pytest.skip('ONNX model or Gazebo sample image not present')

    clf = OnnxDefectClassifier(ONNX_MODEL_PATH, input_size=128, cfg=DetectorConfig(min_confidence=0.5))
    bgr = cv2.imread(str(img_path))
    assert bgr is not None
    res = clf.predict(bgr)
    assert res.defect_type == expected_class
    assert 0.80 <= res.confidence <= 1.0


def test_onnx_cnn_negative_samples_and_empty_image() -> None:
    pier_path = A2_RESULTS_DIR / 'camera_pier_defects.png'
    steel_path = A2_RESULTS_DIR / 'camera_steel_corrosion.png'
    if not (ONNX_MODEL_PATH.exists() and pier_path.exists() and steel_path.exists()):
        pytest.skip('ONNX model or Gazebo sample images not present')

    clf = OnnxDefectClassifier(ONNX_MODEL_PATH, input_size=128, cfg=DetectorConfig(min_confidence=0.5))
    assert clf.predict(np.empty((0, 0, 3), dtype=np.uint8)).defect_type == 'none'

    pier_bgr = cv2.imread(str(pier_path))
    steel_bgr = cv2.imread(str(steel_path))
    assert pier_bgr is not None and steel_bgr is not None

    clean_concrete = cv2.resize(pier_bgr[120:210, 340:415], (640, 480))
    water_seabed = cv2.resize(steel_bgr[:, :250], (640, 480))

    assert clf.predict(clean_concrete).defect_type == 'none'
    assert clf.predict(water_seabed).defect_type == 'none'


def test_onnx_cnn_cpu_latency_meets_nfr02() -> None:
    img_path = A2_RESULTS_DIR / 'camera_sdnet_pier.png'
    if not (ONNX_MODEL_PATH.exists() and img_path.exists()):
        pytest.skip('ONNX model or Gazebo sample image not present')

    clf = OnnxDefectClassifier(ONNX_MODEL_PATH, input_size=128)
    bgr = cv2.imread(str(img_path))
    assert bgr is not None
    # Warm-up
    clf.predict(bgr)
    t0 = time.perf_counter()
    for _ in range(20):
        clf.predict(bgr)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    # NFR-02 target: >= 15 fps (<= 66 ms/frame on CPU)
    assert avg_ms <= 66.0


@pytest.mark.parametrize(
    ('filename', 'expected_class'),
    [
        ('camera_frame_E1.png', 'crack'),
        ('camera_pier_defects.png', 'biofouling'),
        ('camera_steel_corrosion.png', 'corrosion'),
    ],
)
def test_opencv_fallback_real_gazebo_frames(filename: str, expected_class: str) -> None:
    img_path = A2_RESULTS_DIR / filename
    if not img_path.exists():
        pytest.skip(f'Gazebo sample image not present: {img_path}')

    bgr = cv2.imread(str(img_path))
    assert bgr is not None
    cfg = DetectorConfig()
    res = detect_surface_defect(bgr, cfg)
    assert res.defect_type == expected_class
    assert cfg.min_confidence <= res.confidence <= 1.0


def test_lidar_surface_anomaly_detection_crack_corrosion_and_clean() -> None:
    y_vals = np.linspace(-0.3, 0.3, 6)
    z_vals = np.linspace(-0.3, 0.3, 4)
    yy, zz = np.meshgrid(y_vals, z_vals)
    flat_pts = np.column_stack([np.full(yy.size, 2.0), yy.ravel(), zz.ravel()])

    # 1. Clean flat rig leg surface -> 'none'
    dtype, conf, _, _ = analyze_lidar_surface_anomalies(flat_pts)
    assert dtype == 'none'
    assert conf == 0.0

    # 2. Moderate distributed roughness (rust/corrosion pitting) -> 'corrosion'
    rng = np.random.default_rng(7)
    rust_pts = flat_pts.copy()
    rust_pts[:, 0] += rng.uniform(-0.025, 0.025, size=rust_pts.shape[0])
    dtype_rust, conf_rust, _, dist_rust = analyze_lidar_surface_anomalies(rust_pts)
    assert dtype_rust == 'corrosion'
    assert conf_rust >= 0.50
    assert 1.8 <= dist_rust <= 2.2

    # 3. Deep sharp crack groove in rear sector (-X, 360-deg coverage) -> 'crack'
    crack_pts = flat_pts.copy()
    crack_pts[:, 0] = -2.0
    crack_pts[:4, 0] = -2.12  # 12 cm crack indentation
    dtype_crack, conf_crack, centroid_crack, _ = analyze_lidar_surface_anomalies(crack_pts)
    assert dtype_crack == 'crack'
    assert conf_crack >= 0.55
    assert centroid_crack[0] < 0.0
