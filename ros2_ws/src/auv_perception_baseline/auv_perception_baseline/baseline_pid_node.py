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
        default_factory=lambda: np.array([75.0, 95.0, 100.0, 2.0, 2.0, 14.0], dtype=np.float64)
    )
    ki: np.ndarray = field(
        default_factory=lambda: np.array([25.0, 32.0, 34.0, 0.0, 0.0, 2.0], dtype=np.float64)
    )
    kd: np.ndarray = field(
        default_factory=lambda: np.array([52.0, 68.0, 74.0, 0.8, 0.8, 5.0], dtype=np.float64)
    )
    integral_limit: np.ndarray = field(
        default_factory=lambda: np.array([1.2, 0.9375, 0.88, 0.5, 0.5, 1.5], dtype=np.float64)
    )
    wrench_limits: np.ndarray = field(
        default_factory=lambda: np.array([80.0, 80.0, 100.0, 15.0, 15.0, 25.0], dtype=np.float64)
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

    def reset(self) -> None:
        """Reset integrator and derivative memory (used on timeout/fail-safe)."""
        self._integral.fill(0.0)
        self._prev_error = None
        self.last_pos_error_body.fill(0.0)
        self.last_apf_force.fill(0.0)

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

        candidate = np.clip(
            self._integral + error * dt_safe,
            -self.cfg.integral_limit,
            self.cfg.integral_limit,
        )

        # Prefer EKF body-frame twist damping (derivative-on-measurement) to avoid
        # waypoint-step derivative kick and sensor differentiation noise.
        if current_twist_body is not None:
            twist_arr = np.asarray(current_twist_body, dtype=np.float64)
            if twist_arr.shape == (6,) and np.isfinite(twist_arr).all():
                derivative = -twist_arr
            else:
                derivative = np.zeros(6, dtype=np.float64)
        elif self._prev_error is None:
            derivative = np.zeros(6, dtype=np.float64)
        else:
            derivative = (error - self._prev_error) / dt_safe
        self._prev_error = error.copy()

        wrench = (
            self.cfg.kp * error
            + self.cfg.ki * candidate
            + self.cfg.kd * derivative
        )
        self.last_pos_error_body = pos_err_body.copy()
        apf_force = np.zeros(3, dtype=np.float64)

        # Freeze only axes where integration would drive saturation further.
        blocked = (np.abs(wrench) > self.cfg.wrench_limits) & (wrench * error > 0)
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
        return np.clip(wrench, -self.cfg.wrench_limits, self.cfg.wrench_limits)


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

        self.declare_parameter('wrench_limits.fx_max', 80.0)
        self.declare_parameter('wrench_limits.fy_max', 80.0)
        self.declare_parameter('wrench_limits.fz_max', 100.0)
        self.declare_parameter('wrench_limits.tx_max', 15.0)
        self.declare_parameter('wrench_limits.ty_max', 15.0)
        self.declare_parameter('wrench_limits.tz_max', 25.0)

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
