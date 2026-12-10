"""Unit tests for baseline_pid_node 6-DOF PID + APF logic (PIC: Anggota 4)."""

import numpy as np
import pytest

from auv_perception_baseline.baseline_pid_node import (
    PidApfConfig,
    PidApfController,
    compute_apf_repulsion,
    compute_attitude_error_body,
)


def test_body_frame_force_direction_when_yawed() -> None:
    ctrl = PidApfController()
    q_yaw90 = (0.0, 0.0, np.sin(np.pi / 4.0), np.cos(np.pi / 4.0))
    wrench = ctrl.compute_wrench(
        current_pos=(0.0, 0.0, 0.0),
        current_quat_xyzw=q_yaw90,
        target_pos=(0.0, 2.0, 0.0),
        target_quat_xyzw=q_yaw90,
        dt=0.02,
    )
    assert wrench[0] > 0.0
    assert abs(wrench[1]) < 1e-6
    assert abs(wrench[2]) < 1e-6


def test_attitude_error_yaw_shortest_path() -> None:
    q_identity = (0.0, 0.0, 0.0, 1.0)
    q_pos45 = (0.0, 0.0, np.sin(np.pi / 8.0), np.cos(np.pi / 8.0))
    q_neg45 = (0.0, 0.0, -np.sin(np.pi / 8.0), np.cos(np.pi / 8.0))

    err_pos = compute_attitude_error_body(q_identity, q_pos45)
    err_neg = compute_attitude_error_body(q_identity, q_neg45)

    assert err_pos[2] == pytest.approx(np.pi / 4.0, abs=1e-6)
    assert err_neg[2] == pytest.approx(-np.pi / 4.0, abs=1e-6)


def test_wrench_limits_clamping() -> None:
    cfg = PidApfConfig()
    ctrl = PidApfController(cfg)
    q_id = (0.0, 0.0, 0.0, 1.0)
    q_180 = (0.0, 0.0, 1.0, 0.0)

    wrench = ctrl.compute_wrench(
        current_pos=(0.0, 0.0, 0.0),
        current_quat_xyzw=q_id,
        target_pos=(100.0, -100.0, 100.0),
        target_quat_xyzw=q_180,
        dt=0.02,
    )
    assert np.all(np.abs(wrench) <= cfg.wrench_limits + 1e-9)


def test_integral_anti_windup_and_reset() -> None:
    cfg = PidApfConfig()
    ctrl = PidApfController(cfg)
    q_id = (0.0, 0.0, 0.0, 1.0)

    for _ in range(500):
        ctrl.compute_wrench((0.0, 0.0, 0.0), q_id, (5.0, 0.0, 0.0), q_id, dt=0.02)

    assert np.all(np.abs(ctrl._integral) <= cfg.integral_limit + 1e-9)
    ctrl.reset()
    assert np.allclose(ctrl._integral, 0.0)
    assert ctrl._prev_error is None


def test_apf_repulsion_pushes_away_from_close_obstacle() -> None:
    f_close = compute_apf_repulsion(
        np.array([[0.6, 0.0, 0.0]]),
        safe_distance=1.2,
        repulsive_gain=18.0,
        max_force=40.0,
    )
    assert f_close[0] < 0.0
    assert np.linalg.norm(f_close) <= 40.0 + 1e-9

    f_far = compute_apf_repulsion(np.array([[2.5, 0.0, 0.0]]), safe_distance=1.2)
    assert np.allclose(f_far, 0.0)

    f_nan = compute_apf_repulsion(np.array([[np.nan, 0.0, 0.0]]), safe_distance=1.2)
    assert np.allclose(f_nan, 0.0)
