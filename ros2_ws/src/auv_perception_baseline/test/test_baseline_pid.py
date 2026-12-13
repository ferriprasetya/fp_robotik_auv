"""Unit and closed-loop hydrodynamics tests for baseline_pid_node (PIC: Anggota 4)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from auv_perception_baseline.baseline_pid_node import (
    PidApfConfig,
    PidApfController,
    compute_apf_repulsion,
    compute_attitude_error_body,
)
from auv_perception_baseline.defect_detector_node import quat_to_rotation_matrix

REPO_ROOT = Path(__file__).resolve().parents[4]
HYDRO_CONTRACT = REPO_ROOT / 'contracts' / 'hydrodynamics_params.yaml'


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

    assert ctrl._integral[0] == 0.0
    assert np.all(np.abs(ctrl._integral) <= cfg.integral_limit + 1e-9)
    ctrl.reset()
    assert np.allclose(ctrl._integral, 0.0)
    assert ctrl._prev_error is None


def test_velocity_damping_avoids_waypoint_derivative_kick() -> None:
    ctrl = PidApfController()
    q_id = (0.0, 0.0, 0.0, 1.0)
    # Step target from 0m to 1m while robot is stationary (twist = 0)
    ctrl.compute_wrench((0.0, 0.0, 0.0), q_id, (0.0, 0.0, 0.0), q_id, 0.02, current_twist_body=(0.0,) * 6)
    w_step = ctrl.compute_wrench((0.0, 0.0, 0.0), q_id, (1.0, 0.0, 0.0), q_id, 0.02, current_twist_body=(0.0,) * 6)
    expected_fx = ctrl.cfg.kp[0] * 1.0 + ctrl.cfg.ki[0] * 0.02
    assert w_step[0] == pytest.approx(expected_fx, abs=1e-6)


def test_apf_repulsion_pushes_away_from_close_obstacle() -> None:
    f_close = compute_apf_repulsion(
        np.array([[0.6, 0.0, 0.0]]),
        safe_distance=1.2,
        repulsive_gain=18.0,
        max_force=40.0,
    )
    assert f_close[0] < 0.0
    assert np.linalg.norm(f_close) <= 40.0 + 1e-9

    # With sonar_offset (+0.156m forward), obstacle 1.15m ahead of sonar is 1.306m from base_link (> 1.2m)
    f_offset_safe = compute_apf_repulsion(
        np.array([[1.15, 0.0, 0.0]]),
        safe_distance=1.2,
        sonar_offset=(0.156437, 0.0, 0.195842),
    )
    assert np.allclose(f_offset_safe, 0.0)

    f_far = compute_apf_repulsion(np.array([[2.5, 0.0, 0.0]]), safe_distance=1.2)
    assert np.allclose(f_far, 0.0)

    f_nan = compute_apf_repulsion(np.array([[np.nan, 0.0, 0.0]]), safe_distance=1.2)
    assert np.allclose(f_nan, 0.0)


def test_pid_yaml_matches_defaults() -> None:
    path = Path(__file__).resolve().parents[1] / 'config' / 'perception_baseline.yaml'
    params = yaml.safe_load(path.read_text(encoding='utf-8'))['baseline_pid_node']['ros__parameters']
    defaults = PidApfConfig()
    for key in ('kp', 'ki', 'kd', 'integral_limit'):
        np.testing.assert_allclose(params['pid'][key], getattr(defaults, key))


@pytest.mark.parametrize('scenario', [
    'E1', 'E2', 'E3', 'offshore', 'java_sea_transition',
    'java_sea_west_monsoon', 'java_sea_east_monsoon',
])
def test_closed_loop_station_keeping_under_contract_hydrodynamics(scenario, monkeypatch) -> None:
    if not HYDRO_CONTRACT.exists():
        pytest.skip('contracts/hydrodynamics_params.yaml not found')

    monkeypatch.syspath_prepend(str(REPO_ROOT / 'ros2_ws/src/auv_gazebo/scripts'))
    from current_profile import CurrentProfile
    from dave_offshore_current import DaveOffshoreCurrentModel

    offshore = scenario not in ('E1', 'E2', 'E3')
    if offshore:
        preset = '' if scenario == 'offshore' else scenario
        model = DaveOffshoreCurrentModel(scenario='E3', seed=1, java_sea_preset=preset)
    else:
        model = CurrentProfile(scenario, seed=1)

    contract = yaml.safe_load(HYDRO_CONTRACT.read_text(encoding='utf-8'))
    thrusters = sorted(contract['actuation']['thrusters'], key=lambda t: t['id'])
    pos_t = np.array([t['position'] for t in thrusters], dtype=np.float64)
    dir_t = np.array([t['direction'] for t in thrusters], dtype=np.float64)
    dir_t /= np.linalg.norm(dir_t, axis=1, keepdims=True)
    tam = np.vstack((dir_t.T, np.cross(pos_t, dir_t).T))
    tam_pinv = np.linalg.pinv(tam)
    t_limit = float(contract['actuation']['max_thrust_per_thruster'])

    rob = contract['robot']
    mass_mat = np.diag([rob['mass']] * 3 + rob['inertia_diagonal']) + np.diag(
        rob['added_mass_diagonal']
    )
    mass_inv = np.linalg.inv(mass_mat)
    d_lin = np.array(rob['linear_drag_diagonal'], dtype=np.float64)
    d_quad = np.array(rob['quadratic_drag_diagonal'], dtype=np.float64)

    ctrl = PidApfController()
    pos = np.array([0.95, 0.0, -3.65], dtype=np.float64)
    yaw = 0.0
    vel = np.zeros(6, dtype=np.float64)
    target_pos = np.array([1.2, 0.5, -3.2], dtype=np.float64)
    target_yaw = 0.25
    target_q = (0.0, 0.0, float(np.sin(target_yaw / 2.0)), float(np.cos(target_yaw / 2.0)))
    dt = float(contract['environment']['control_dt'])

    max_thrust = 0.0
    station_errs = []
    for step in range(500):  # 10 s total; last 5 s evaluated as station-keeping
        cq = (0.0, 0.0, float(np.sin(yaw / 2.0)), float(np.cos(yaw / 2.0)))
        w_cmd = ctrl.compute_wrench(
            tuple(pos),
            cq,
            tuple(target_pos),
            target_q,
            dt,
            current_twist_body=tuple(vel),
        )
        thrust = np.clip(tam_pinv @ w_cmd, -t_limit, t_limit)
        max_thrust = max(max_thrust, float(np.max(np.abs(thrust))))

        rot = quat_to_rotation_matrix(*cq)
        v_rel = vel.copy()
        t = step * dt
        current = model.vector(t, depth_z_enu=pos[2]) if offshore else model.vector(t)
        v_rel[:3] -= rot.T @ np.asarray(current)
        drag = d_lin * v_rel + d_quad * np.abs(v_rel) * v_rel
        vel += (mass_inv @ (tam @ thrust - drag)) * dt
        pos += (rot @ vel[:3]) * dt
        yaw += vel[5] * dt

        if step >= 250:
            station_errs.append(float(np.linalg.norm(target_pos - pos)))

    rmse = float(np.sqrt(np.mean(np.square(station_errs))))
    assert max(station_errs) < contract['inspection']['station_keep_error_tol']
    assert rmse < 0.10
    assert max_thrust < t_limit


def test_360_lidar_apf_avoids_rear_and_side_obstacles() -> None:
    ctrl = PidApfController(PidApfConfig())
    q_id = (0.0, 0.0, 0.0, 1.0)

    # Fish / obstacle approaching from behind (-X) in lidar_link frame
    rear_fish = np.array([[-0.6, 0.0, -0.22], [-0.65, 0.05, -0.22]], dtype=np.float64)
    wrench_rear = ctrl.compute_wrench(
        (0.0, 0.0, 0.0), q_id, (0.0, 0.0, 0.0), q_id, 0.02, lidar_points=rear_fish
    )
    assert wrench_rear[0] > 0.0  # Pushes robot forward (+X) away from rear obstacle

    # Fish / obstacle on the port side (+Y)
    ctrl.reset()
    left_fish = np.array([[0.0, 0.6, -0.22], [0.05, 0.65, -0.22]], dtype=np.float64)
    wrench_left = ctrl.compute_wrench(
        (0.0, 0.0, 0.0), q_id, (0.0, 0.0, 0.0), q_id, 0.02, lidar_points=left_fish
    )
    assert wrench_left[1] < 0.0  # Pushes robot starboard (-Y) away from port obstacle
