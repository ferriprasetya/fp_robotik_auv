"""Unit tests for defect_detector_node core vision and geometry functions (PIC: Anggota 4)."""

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
