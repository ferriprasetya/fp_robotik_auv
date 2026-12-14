"""Baseline 6-DOF PID + Artificial Potential Field (APF) Controller Node (PIC: Anggota 4).

Subscribes:
  - /odom/filtered (nav_msgs/Odometry)
  - /sonar (sensor_msgs/PointCloud2)
  - /target_pose (geometry_msgs/PoseStamped)

Publishes:
  - /cmd_wrench (geometry_msgs/WrenchStamped)
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

from geometry_msgs.msg import PoseStamped, Vector3, WrenchStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2

from auv_perception_baseline.defect_detector_node import quat_to_rotation_matrix


@dataclass
class PidApfConfig:
    """Parameters for 6-DOF body-frame PID and sonar APF obstacle avoidance."""

    kp: np.ndarray = field(
        default_factory=lambda: np.array([75.0, 95.0, 100.0, 0.0, 0.0, 12.0], dtype=np.float64)
    )
    ki: np.ndarray = field(
        default_factory=lambda: np.array([25.0, 32.0, 34.0, 0.0, 0.0, 1.5], dtype=np.float64)
    )
    kd: np.ndarray = field(
        default_factory=lambda: np.array([52.0, 68.0, 74.0, 0.0, 0.0, 4.5], dtype=np.float64)
    )
    integral_limit: np.ndarray = field(
        default_factory=lambda: np.array([1.2, 0.9375, 0.88, 0.5, 0.5, 1.5], dtype=np.float64)
    )
    wrench_limits: np.ndarray = field(
        default_factory=lambda: np.array([320.0, 320.0, 360.0, 25.0, 25.0, 60.0], dtype=np.float64)
    )
    apf_enabled: bool = True
    apf_safe_distance: float = 1.2
    apf_repulsive_gain: float = 18.0
    apf_max_force: float = 40.0
    sonar_min_range: float = 0.1
    sonar_max_range: float = 6.0
    sonar_offset: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0], dtype=np.float64)
    )
    lidar_min_range: float = 0.15
    lidar_max_range: float = 12.0
    lidar_offset: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.22], dtype=np.float64)
    )
    pos_to_vel_gain: np.ndarray = field(
        default_factory=lambda: np.array([0.8, 0.8, 1.0], dtype=np.float64)
    )
    max_lin_vel: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 1.0, 0.8], dtype=np.float64)
    )
    vel_kp: np.ndarray = field(
        default_factory=lambda: np.array([98.0, 139.0, 151.0], dtype=np.float64)
    )
    vel_ki: np.ndarray = field(
        default_factory=lambda: np.array([55.0, 78.0, 85.0], dtype=np.float64)
    )
    vel_integral_limit: np.ndarray = field(
        default_factory=lambda: np.array([3.0, 3.0, 3.2], dtype=np.float64)
    )


def compute_attitude_error_body(
    current_quat_xyzw: Tuple[float, float, float, float],
    target_quat_xyzw: Tuple[float, float, float, float],
) -> np.ndarray:
    """Compute 3D orientation error (rad) in current body frame using shortest-arc axis-angle."""
    cx, cy, cz, cw = current_quat_xyzw
    tx, ty, tz, tw = target_quat_xyzw

    c_norm = np.sqrt(cx * cx + cy * cy + cz * cz + cw * cw)
    t_norm = np.sqrt(tx * tx + ty * ty + tz * tz + tw * tw)
    if c_norm < 1e-12 or t_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)

    cx, cy, cz, cw = -cx / c_norm, -cy / c_norm, -cz / c_norm, cw / c_norm
    tx, ty, tz, tw = tx / t_norm, ty / t_norm, tz / t_norm, tw / t_norm

    ex = cw * tx + cx * tw + cy * tz - cz * ty
    ey = cw * ty - cx * tz + cy * tw + cz * tx
    ez = cw * tz + cx * ty - cy * tx + cz * tw
    ew = cw * tw - cx * tx - cy * ty - cz * tz

    if ew < 0.0:
        ex, ey, ez, ew = -ex, -ey, -ez, -ew

    vec = np.array([ex, ey, ez], dtype=np.float64)
    v_norm = float(np.linalg.norm(vec))
    if v_norm < 1e-9:
        return 2.0 * vec

    angle = 2.0 * float(np.arctan2(v_norm, np.clip(ew, -1.0, 1.0)))
    return (angle / v_norm) * vec


def _filter_and_shift_points(
    points: Optional[np.ndarray],
    min_range: float,
    max_range: float,
    sensor_offset: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Filter finite sensor points within [min_range, max_range] and shift to base_link."""
    if points is None or points.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)

    raw_dists = np.linalg.norm(pts, axis=1)
    pts = pts[(raw_dists >= min_range) & (raw_dists <= max_range)]
    if pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)

    if sensor_offset is not None:
        pts = pts + np.asarray(sensor_offset, dtype=np.float64).reshape(1, 3)
    return pts


def compute_apf_repulsion(
    points: Optional[np.ndarray],
    safe_distance: float = 1.2,
    repulsive_gain: float = 18.0,
    max_force: float = 40.0,
    min_range: float = 0.1,
    max_range: float = 6.0,
    sonar_offset: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Compute 3D repulsive force [fx, fy, fz] in base_link frame from obstacle points."""
    if points is None or points.size == 0 or safe_distance <= min_range:
        return np.zeros(3, dtype=np.float64)

    pts = _filter_and_shift_points(
        points, min_range=min_range, max_range=max_range, sensor_offset=sonar_offset
    )
    if pts.shape[0] == 0:
        return np.zeros(3, dtype=np.float64)

    dists = np.linalg.norm(pts, axis=1)
    mask = (dists >= min_range) & (dists <= safe_distance)
    if not np.any(mask):
        return np.zeros(3, dtype=np.float64)

    close_pts = pts[mask]
    close_dists = dists[mask]

    inv_d = 1.0 / close_dists
    inv_safe = 1.0 / safe_distance
    mags = repulsive_gain * (inv_d - inv_safe) * (inv_d * inv_d)
    dirs = -close_pts / close_dists[:, np.newaxis]
    force = np.mean(mags[:, np.newaxis] * dirs, axis=0)

    force_norm = float(np.linalg.norm(force))
    if force_norm > max_force and force_norm > 1e-9:
        force = force * (max_force / force_norm)
    return force


class PidApfController:
    """Stateful 6-DOF body-frame PID + APF controller."""

    def __init__(self, config: Optional[PidApfConfig] = None) -> None:
        super().__init__() if False else None
        self.cfg = config or PidApfConfig()
        self._integral = np.zeros(6, dtype=np.float64)
        self._prev_error: Optional[np.ndarray] = None
        self.last_pos_error_body = np.zeros(3, dtype=np.float64)
        self.last_apf_force = np.zeros(3, dtype=np.float64)
        # Wave low-pass filter, slow current-only DOB & slew-rate limiter states
        self._v_filt: Optional[np.ndarray] = None
        self._dob_z = np.zeros(3, dtype=np.float64)
        self._prev_force_lin = np.zeros(3, dtype=np.float64)
        self._prev_wrench = np.zeros(6, dtype=np.float64)
        self._dob_mass = np.array([17.0, 24.2, 26.07], dtype=np.float64)
        self._dob_d_lin = np.array([4.03, 6.22, 5.18], dtype=np.float64)
        self._dob_d_quad = np.array([18.18, 21.66, 36.99], dtype=np.float64)
        self._dob_gain = np.array([0.45, 0.45, 0.55], dtype=np.float64)
        self._dob_limit = np.array([45.0, 45.0, 55.0], dtype=np.float64)

    def reset(self) -> None:
        """Reset integrator and derivative memory (used on timeout/fail-safe)."""
        self._integral.fill(0.0)
        self._prev_error = None
        self.last_pos_error_body.fill(0.0)
        self.last_apf_force.fill(0.0)
        self._v_filt = None
        self._dob_z.fill(0.0)
        self._prev_force_lin.fill(0.0)
        self._prev_wrench.fill(0.0)

    def compute_wrench(
        self,
        current_pos: Tuple[float, float, float],
        current_quat_xyzw: Tuple[float, float, float, float],
        target_pos: Tuple[float, float, float],
        target_quat_xyzw: Tuple[float, float, float, float],
        dt: float,
        sonar_points: Optional[np.ndarray] = None,
        current_twist_body: Optional[Tuple[float, float, float, float, float, float]] = None,
        lidar_points: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute clamped 6-DOF wrench [fx, fy, fz, tx, ty, tz] in base_link frame."""
        dt_safe = max(float(dt), 1e-4)

        rot_world_from_body = quat_to_rotation_matrix(*current_quat_xyzw)
        pos_err_world = np.asarray(target_pos, dtype=np.float64) - np.asarray(
            current_pos, dtype=np.float64
        )
        pos_err_body = rot_world_from_body.T @ pos_err_world
        att_err_body = compute_attitude_error_body(current_quat_xyzw, target_quat_xyzw)

        error = np.concatenate([pos_err_body, att_err_body])

        # Outer loop: Smooth C-infinity Position -> Bounded Velocity (Cascaded Control)
        safe_vmax = np.maximum(self.cfg.max_lin_vel, 1e-3)
        desired_vel_body = safe_vmax * np.tanh(
            (self.cfg.pos_to_vel_gain * pos_err_body) / safe_vmax
        )

        has_twist = (
            current_twist_body is not None
            and np.asarray(current_twist_body, dtype=np.float64).shape == (6,)
            and np.isfinite(current_twist_body).all()
        )
        if has_twist:
            twist_arr = np.asarray(current_twist_body, dtype=np.float64)
            v_raw = twist_arr[:3]
            # Light low-pass filter (tau = 0.04 s, < 5 deg phase lag) to clean sensor noise
            alpha_w = dt_safe / (0.04 + dt_safe)
            if self._v_filt is None:
                self._v_filt = v_raw.copy()
            else:
                self._v_filt = alpha_w * v_raw + (1.0 - alpha_w) * self._v_filt

            vel_err_body = desired_vel_body - self._v_filt
            ang_derivative = -twist_arr[3:]
            # Exact Fossen added-mass Coriolis (Munk moment) feedforward cancellation:
            # X_udot=5.5, Y_vdot=12.7, Z_wdot=14.57 => C_A(v)v = [1.87*v*w, -9.07*u*w, 7.20*u*v]
            u_b, v_b, w_b = self._v_filt
            tau_munk_ff = np.clip(
                np.array([1.87 * v_b * w_b, -9.07 * u_b * w_b, 7.20 * u_b * v_b], dtype=np.float64),
                -np.array([15.0, 20.0, 15.0], dtype=np.float64),
                np.array([15.0, 20.0, 15.0], dtype=np.float64),
            )
        else:
            twist_arr = np.zeros(6, dtype=np.float64)
            vel_err_body = desired_vel_body
            tau_munk_ff = np.zeros(3, dtype=np.float64)
            ang_derivative = (
                np.zeros(3, dtype=np.float64)
                if self._prev_error is None
                else (att_err_body - self._prev_error[3:]) / dt_safe
            )

        self._prev_error = error.copy()

        # Inner loop: Pole-Placed Velocity PI + Hydrodynamic Drag FF + Munk-Moment Cancellation
        inner_err = np.concatenate([vel_err_body, att_err_body])
        eff_int_limit = self.cfg.integral_limit.copy()
        eff_int_limit[:3] = np.maximum(eff_int_limit[:3], self.cfg.vel_integral_limit)
        candidate = np.clip(
            self._integral + inner_err * dt_safe,
            -eff_int_limit,
            eff_int_limit,
        )

        drag_ff = (
            self._dob_d_lin * desired_vel_body
            + self._dob_d_quad * np.abs(desired_vel_body) * desired_vel_body
        )
        force_lin = drag_ff + self.cfg.vel_kp * vel_err_body + self.cfg.vel_ki * candidate[:3]
        torque_ang = (
            tau_munk_ff
            + self.cfg.kp[3:] * att_err_body
            + self.cfg.ki[3:] * candidate[3:]
            + self.cfg.kd[3:] * ang_derivative
        )
        wrench = np.concatenate([force_lin, torque_ang])
        self.last_pos_error_body = pos_err_body.copy()
        apf_force = np.zeros(3, dtype=np.float64)

        # Freeze only axes where integration would drive saturation further.
        blocked = (np.abs(wrench) > self.cfg.wrench_limits) & (wrench * inner_err > 0)
        self._integral = np.where(blocked, self._integral, candidate)

        if self.cfg.apf_enabled and (sonar_points is not None or lidar_points is not None):
            obstacle_chunks = []
            if sonar_points is not None:
                s_pts = _filter_and_shift_points(
                    sonar_points,
                    min_range=self.cfg.sonar_min_range,
                    max_range=self.cfg.sonar_max_range,
                    sensor_offset=self.cfg.sonar_offset,
                )
                if s_pts.shape[0] > 0:
                    obstacle_chunks.append(s_pts)
            if lidar_points is not None:
                l_pts = _filter_and_shift_points(
                    lidar_points,
                    min_range=self.cfg.lidar_min_range,
                    max_range=self.cfg.lidar_max_range,
                    sensor_offset=self.cfg.lidar_offset,
                )
                if l_pts.shape[0] > 0:
                    obstacle_chunks.append(l_pts)
            if obstacle_chunks:
                combined_pts = np.vstack(obstacle_chunks)
                effective_min = min(self.cfg.sonar_min_range, self.cfg.lidar_min_range)
                effective_max = max(self.cfg.sonar_max_range, self.cfg.lidar_max_range)
                apf_force = compute_apf_repulsion(
                    combined_pts,
                    safe_distance=self.cfg.apf_safe_distance,
                    repulsive_gain=self.cfg.apf_repulsive_gain,
                    max_force=self.cfg.apf_max_force,
                    min_range=effective_min,
                    max_range=effective_max,
                    sonar_offset=None,
                )
                wrench[:3] += apf_force
                if float(np.linalg.norm(apf_force)) > 1.0:
                    # Prevent integral windup fighting APF obstacle repulsion
                    self._integral[:3] *= 0.95

        self.last_apf_force = apf_force
        clamped = np.clip(wrench, -self.cfg.wrench_limits, self.cfg.wrench_limits)
        # Slew-rate limiter prevents sudden thruster slamming in waves while keeping fast response
        max_delta = np.array([300.0, 300.0, 350.0, 35.0, 35.0, 60.0], dtype=np.float64) * dt_safe
        clamped = self._prev_wrench + np.clip(
            clamped - self._prev_wrench, -max_delta, max_delta
        )
        self._prev_wrench = clamped.copy()
        self._prev_force_lin = clamped[:3].copy()
        return clamped


def _to_vec(values: Sequence[float], expected_len: int) -> np.ndarray:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.shape != (expected_len,):
        raise ValueError(f'Expected {expected_len} elements, got {arr.shape}')
    return arr


class BaselinePidNode(Node):
    """ROS 2 node executing 6-DOF PID + APF control at 50 Hz."""

    def __init__(self) -> None:
        super().__init__('baseline_pid_node')

        self.declare_parameter('odom_topic', '/odom/filtered')
        self.declare_parameter('sonar_topic', '/sonar')
        self.declare_parameter('lidar_topic', '/lidar/points')
        self.declare_parameter('target_pose_topic', '/target_pose')
        self.declare_parameter('cmd_wrench_topic', '/cmd_wrench')
        self.declare_parameter('base_frame_id', 'base_link')
        self.declare_parameter('control_rate_hz', 50.0)
        self.declare_parameter('sensor_timeout_sec', 0.5)

        defaults = PidApfConfig()
        self.declare_parameter('pid.kp', defaults.kp.tolist())
        self.declare_parameter('pid.ki', defaults.ki.tolist())
        self.declare_parameter('pid.kd', defaults.kd.tolist())
        self.declare_parameter('pid.integral_limit', defaults.integral_limit.tolist())

        self.declare_parameter('wrench_limits.fx_max', 320.0)
        self.declare_parameter('wrench_limits.fy_max', 320.0)
        self.declare_parameter('wrench_limits.fz_max', 360.0)
        self.declare_parameter('wrench_limits.tx_max', 25.0)
        self.declare_parameter('wrench_limits.ty_max', 25.0)
        self.declare_parameter('wrench_limits.tz_max', 60.0)

        self.declare_parameter('apf.enabled', True)
        self.declare_parameter('apf.safe_distance', 1.2)
        self.declare_parameter('apf.repulsive_gain', 18.0)
        self.declare_parameter('apf.max_repulsive_force', 40.0)
        self.declare_parameter('apf.sonar_min_range', 0.1)
        self.declare_parameter('apf.sonar_max_range', 6.0)
        self.declare_parameter('apf.sonar_offset', [0.156437, 0.0, 0.195842])
        self.declare_parameter('apf.lidar_min_range', 0.15)
        self.declare_parameter('apf.lidar_max_range', 12.0)
        self.declare_parameter('apf.lidar_offset', [0.0, 0.0, 0.22])

        self.declare_parameter('cascaded.pos_to_vel_gain', defaults.pos_to_vel_gain.tolist())
        self.declare_parameter('cascaded.max_lin_vel', defaults.max_lin_vel.tolist())
        self.declare_parameter('cascaded.vel_kp', defaults.vel_kp.tolist())
        self.declare_parameter('cascaded.vel_ki', defaults.vel_ki.tolist())
        self.declare_parameter('cascaded.vel_integral_limit', defaults.vel_integral_limit.tolist())

        cfg = PidApfConfig(
            kp=_to_vec(self.get_parameter('pid.kp').value, 6),
            ki=_to_vec(self.get_parameter('pid.ki').value, 6),
            kd=_to_vec(self.get_parameter('pid.kd').value, 6),
            integral_limit=_to_vec(self.get_parameter('pid.integral_limit').value, 6),
            wrench_limits=np.array([
                float(self.get_parameter('wrench_limits.fx_max').value),
                float(self.get_parameter('wrench_limits.fy_max').value),
                float(self.get_parameter('wrench_limits.fz_max').value),
                float(self.get_parameter('wrench_limits.tx_max').value),
                float(self.get_parameter('wrench_limits.ty_max').value),
                float(self.get_parameter('wrench_limits.tz_max').value),
            ], dtype=np.float64),
            apf_enabled=bool(self.get_parameter('apf.enabled').value),
            apf_safe_distance=float(self.get_parameter('apf.safe_distance').value),
            apf_repulsive_gain=float(self.get_parameter('apf.repulsive_gain').value),
            apf_max_force=float(self.get_parameter('apf.max_repulsive_force').value),
            pos_to_vel_gain=_to_vec(self.get_parameter('cascaded.pos_to_vel_gain').value, 3),
            max_lin_vel=_to_vec(self.get_parameter('cascaded.max_lin_vel').value, 3),
            vel_kp=_to_vec(self.get_parameter('cascaded.vel_kp').value, 3),
            vel_ki=_to_vec(self.get_parameter('cascaded.vel_ki').value, 3),
            vel_integral_limit=_to_vec(self.get_parameter('cascaded.vel_integral_limit').value, 3),
            sonar_min_range=float(self.get_parameter('apf.sonar_min_range').value),
            sonar_max_range=float(self.get_parameter('apf.sonar_max_range').value),
            sonar_offset=_to_vec(self.get_parameter('apf.sonar_offset').value, 3),
            lidar_min_range=float(self.get_parameter('apf.lidar_min_range').value),
            lidar_max_range=float(self.get_parameter('apf.lidar_max_range').value),
            lidar_offset=_to_vec(self.get_parameter('apf.lidar_offset').value, 3),
        )

        self.controller = PidApfController(cfg)
        self.base_frame_id = str(self.get_parameter('base_frame_id').value)
        rate_hz = max(float(self.get_parameter('control_rate_hz').value), 1.0)
        self.control_dt = 1.0 / rate_hz
        self.sensor_timeout_sec = float(self.get_parameter('sensor_timeout_sec').value)

        self._latest_odom: Optional[Odometry] = None
        self._latest_target: Optional[PoseStamped] = None
        self._latest_sonar_pts: Optional[np.ndarray] = None
        self._latest_lidar_pts: Optional[np.ndarray] = None
        self._last_odom_time_ns: Optional[int] = None
        self._first_odom_time_ns: Optional[int] = None
        self._last_target_time_ns: Optional[int] = None
        self._last_tick_ns: Optional[int] = None

        odom_topic = str(self.get_parameter('odom_topic').value)
        sonar_topic = str(self.get_parameter('sonar_topic').value)
        lidar_topic = str(self.get_parameter('lidar_topic').value)
        target_topic = str(self.get_parameter('target_pose_topic').value)
        cmd_topic = str(self.get_parameter('cmd_wrench_topic').value)

        self.create_subscription(Odometry, odom_topic, self._on_odom, 10)
        self.create_subscription(PointCloud2, sonar_topic, self._on_sonar, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, lidar_topic, self._on_lidar, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, target_topic, self._on_target, 10)
        self.wrench_pub = self.create_publisher(WrenchStamped, cmd_topic, 10)
        self.pid_error_pub = self.create_publisher(Vector3, '/pid/error', 10)
        self.pid_apf_pub = self.create_publisher(Vector3, '/pid/apf_force', 10)
        self.pid_wrench_pub = self.create_publisher(Vector3, '/pid/wrench', 10)

        self.create_timer(self.control_dt, self._control_step)
        self.get_logger().info(
            f'baseline_pid_node ready ({rate_hz:.1f} Hz, cmd={cmd_topic}, apf={cfg.apf_enabled})'
        )

    def _on_odom(self, msg: Odometry) -> None:
        now_ns = self.get_clock().now().nanoseconds
        self._latest_odom = msg
        self._last_odom_time_ns = now_ns
        if self._first_odom_time_ns is None:
            self._first_odom_time_ns = now_ns

    def _on_target(self, msg: PoseStamped) -> None:
        self._latest_target = msg
        self._last_target_time_ns = self.get_clock().now().nanoseconds

    def _on_sonar(self, msg: PointCloud2) -> None:
        try:
            self._latest_sonar_pts = point_cloud2.read_points_numpy(
                msg, field_names=('x', 'y', 'z'), skip_nans=True
            )
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f'Failed to parse /sonar PointCloud2: {exc}')

    def _on_lidar(self, msg: PointCloud2) -> None:
        try:
            self._latest_lidar_pts = point_cloud2.read_points_numpy(
                msg, field_names=('x', 'y', 'z'), skip_nans=True
            )
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f'Failed to parse /lidar/points PointCloud2: {exc}')

    def _publish_zero_wrench(self, now_msg) -> None:
        msg = WrenchStamped()
        msg.header.stamp = now_msg
        msg.header.frame_id = self.base_frame_id
        self.wrench_pub.publish(msg)

    def _control_step(self) -> None:
        now = self.get_clock().now()
        now_ns = now.nanoseconds
        now_msg = now.to_msg()

        # Guard against Gazebo simulation reset / clock rewind
        if self._last_tick_ns is not None and now_ns < self._last_tick_ns:
            self._latest_odom = None
            self._latest_target = None
            self._latest_sonar_pts = None
            self._latest_lidar_pts = None
            self._last_odom_time_ns = None
            self._first_odom_time_ns = None
            self._last_target_time_ns = None
            self.controller.reset()
        self._last_tick_ns = now_ns

        if self._latest_odom is None or self._latest_target is None:
            self.controller.reset()
            self._publish_zero_wrench(now_msg)
            return

        timeout_ns = int(self.sensor_timeout_sec * 1e9)
        if (
            self._last_odom_time_ns is None
            or self._last_target_time_ns is None
            or (now_ns - self._last_odom_time_ns) > timeout_ns
            or (now_ns - self._last_target_time_ns) > timeout_ns
        ):
            self.controller.reset()
            self._publish_zero_wrench(now_msg)
            return

        cp = self._latest_odom.pose.pose.position
        if cp.z > 0.15:
            # Wait until touching water surface before engaging thrusters
            self.controller.reset()
            self._publish_zero_wrench(now_msg)
            return

        cq = self._latest_odom.pose.pose.orientation
        cv_lin = self._latest_odom.twist.twist.linear
        cv_ang = self._latest_odom.twist.twist.angular
        tp = self._latest_target.pose.position
        tq = self._latest_target.pose.orientation

        wrench = self.controller.compute_wrench(
            current_pos=(cp.x, cp.y, cp.z),
            current_quat_xyzw=(cq.x, cq.y, cq.z, cq.w),
            target_pos=(tp.x, tp.y, tp.z),
            target_quat_xyzw=(tq.x, tq.y, tq.z, tq.w),
            dt=self.control_dt,
            sonar_points=self._latest_sonar_pts,
            lidar_points=self._latest_lidar_pts,
            current_twist_body=(
                cv_lin.x, cv_lin.y, cv_lin.z,
                cv_ang.x, cv_ang.y, cv_ang.z,
            ),
        )

        # Smooth 1.5 s soft-start ramp after first EKF odom arrives
        if self._first_odom_time_ns is not None:
            ramp_s = max(0.0, (now_ns - self._first_odom_time_ns) * 1e-9)
            if ramp_s < 1.5:
                wrench = wrench * (ramp_s / 1.5)

        out = WrenchStamped()
        out.header.stamp = now_msg
        out.header.frame_id = self.base_frame_id
        out.wrench.force.x = float(wrench[0])
        out.wrench.force.y = float(wrench[1])
        out.wrench.force.z = float(wrench[2])
        out.wrench.torque.x = float(wrench[3])
        out.wrench.torque.y = float(wrench[4])
        out.wrench.torque.z = float(wrench[5])
        self.wrench_pub.publish(out)

        err = self.controller.last_pos_error_body
        apf = self.controller.last_apf_force
        self.pid_error_pub.publish(Vector3(x=float(err[0]), y=float(err[1]), z=float(err[2])))
        self.pid_apf_pub.publish(Vector3(x=float(apf[0]), y=float(apf[1]), z=float(apf[2])))
        self.pid_wrench_pub.publish(Vector3(x=float(wrench[0]), y=float(wrench[1]), z=float(wrench[2])))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BaselinePidNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
