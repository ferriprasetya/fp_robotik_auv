"""Unit and Gazebo-frame regression tests for defect_detector_node (PIC: Anggota 4)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from auv_perception_baseline.defect_detector_node import (
    DetectorConfig,
    VALID_DEFECT_TYPES,
    detect_surface_defect,
    extract_standoff_from_points,
    project_defect_to_odom,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
A2_RESULTS_DIR = REPO_ROOT / 'evaluation' / 'results' / 'anggota_2'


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
        [-1.0, 0.0, 0.0],   # behind sonar
        [0.5, 2.0, 0.0],    # outside front FOV cone
        [8.5, 0.0, 0.0],    # beyond max_range
        [1.4, 0.05, 0.0],   # valid
        [1.6, -0.05, 0.0],  # valid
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
    # Camera at +0.24x, +0.12z; standoff 1.0m; defect slightly right (+cx) and up (-cy)
    wx, wy, wz = project_defect_to_odom(
        odom_pos=(0.95, 0.0, -3.65),
        odom_quat_xyzw=q_id,
        standoff_distance=1.26,
        sensor_offset=(0.24, 0.0, 0.12),
        centroid_norm=(0.1, -0.1),
        camera_hfov_rad=1.5708,
    )
    assert wx == pytest.approx(2.45, abs=1e-3)
    assert wy < 0.0  # right in image is -Y in base_link FLU
    assert wz > -3.65 + 0.12  # up in image is +Z in base_link FLU


@pytest.mark.parametrize(
    ('filename', 'expected_class'),
    [
        ('camera_frame_E1.png', 'crack'),
        ('camera_pier_defects.png', 'biofouling'),
        ('camera_steel_corrosion.png', 'corrosion'),
    ],
)
def test_real_gazebo_camera_frames_classification(filename: str, expected_class: str) -> None:
    img_path = A2_RESULTS_DIR / filename
    if not img_path.exists():
        pytest.skip(f'Gazebo sample image not present: {img_path}')

    bgr = cv2.imread(str(img_path))
    assert bgr is not None
    cfg = DetectorConfig()
    res = detect_surface_defect(bgr, cfg)
    assert res.defect_type == expected_class
    assert cfg.min_confidence <= res.confidence <= 1.0


def test_real_gazebo_negative_regions_return_none() -> None:
    pier_path = A2_RESULTS_DIR / 'camera_pier_defects.png'
    steel_path = A2_RESULTS_DIR / 'camera_steel_corrosion.png'
    if not (pier_path.exists() and steel_path.exists()):
        pytest.skip('Gazebo sample images not present')

    cfg = DetectorConfig()
    pier_bgr = cv2.imread(str(pier_path))
    steel_bgr = cv2.imread(str(steel_path))
    assert pier_bgr is not None and steel_bgr is not None

    clean_concrete = cv2.resize(pier_bgr[120:210, 340:415], (640, 480))
    water_seabed = cv2.resize(steel_bgr[:, :250], (640, 480))

    assert detect_surface_defect(clean_concrete, cfg).defect_type == 'none'
    assert detect_surface_defect(water_seabed, cfg).defect_type == 'none'
