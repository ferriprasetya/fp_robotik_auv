"""Sensor Processor Node (PIC: Anggota 7).

Builds the exact observation vector O_t in R^40 (v2 oil_rig + 360-deg LiDAR)
or R^24 (legacy enable_lidar=False) matching SubmergedInspectEnv and
contracts/topics_contract.md:
  0..2  : relative target position in base_link, clipped to [-12, 12] (or [-6, 6])
  3..4  : sin(heading_error), cos(heading_error)
  5..8  : linear velocity (u, v, w) and yaw rate (r) in base_link
  9..23 : 15-sector front 3D sonar (3 elevation x 5 azimuth, elevation-major, / 6.0 m)
  24..39: 16-sector 360-deg LiDAR ([-pi, pi), min across +-20 deg elevation, / 12.0 m)

Subscribes: /odom/filtered, /target_pose, /sonar, /lidar/points, /scan
Publishes:  /rl/observation (std_msgs/Float32MultiArray)
"""

from __future__ import annotations

from math import atan2, cos, pi, sin
from typing import Optional

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from std_msgs.msg import Float32MultiArray


SONAR_MIN_RANGE = 0.10
SONAR_MAX_RANGE = 6.0
SONAR_ELEVATION_BINS = 3
SONAR_AZIMUTH_BINS = 5

LIDAR_MIN_RANGE = 0.15
LIDAR_MAX_RANGE = 12.0
LIDAR_AZIMUTH_BINS = 16


def _quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert quaternion (x, y, z, w) to 3x3 rotation matrix R_wb (body -> odom)."""
    n = qx * qx + qy * qy + qz * qz + qw * qw
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n
    xx, yy, zz = qx * qx * s, qy * qy * s, qz * qz * s
    xy, xz, yz = qx * qy * s, qx * qz * s, qy * qz * s
    wx, wy, wz = qw * qx * s, qw * qy * s, qw * qz * s
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def _quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    return atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _extract_xyz_from_pointcloud2(msg: PointCloud2) -> np.ndarray:
    """Fast vectorized extraction of (N, 3) float32 XYZ points from PointCloud2."""
    n_points = int(msg.width) * int(msg.height)
    if n_points == 0 or msg.point_step == 0 or not msg.data:
        return np.empty((0, 3), dtype=np.float32)

    offsets = {}
    for field in msg.fields:
        if field.name in ('x', 'y', 'z') and field.datatype == PointField.FLOAT32:
            offsets[field.name] = field.offset
    if len(offsets) < 3:
        return np.empty((0, 3), dtype=np.float32)

    dtype = np.dtype(
        {
            'names': ['x', 'y', 'z'],
            'formats': ['<f4', '<f4', '<f4'],
            'offsets': [offsets['x'], offsets['y'], offsets['z']],
            'itemsize': msg.point_step,
        }
    )
    raw = np.frombuffer(msg.data, dtype=dtype, count=n_points)
    pts = np.column_stack((raw['x'], raw['y'], raw['z']))
    finite = np.all(np.isfinite(pts), axis=1)
    return pts[finite]


def compress_sonar_points(
    pts: np.ndarray,
    min_range: float = SONAR_MIN_RANGE,
    max_range: float = SONAR_MAX_RANGE,
) -> np.ndarray:
    """Compress front sonar XYZ points into 15 normalized sectors (3 el x 5 az, el-major)."""
    bins = np.full((SONAR_ELEVATION_BINS, SONAR_AZIMUTH_BINS), max_range, dtype=np.float32)
    if pts.shape[0] == 0:
        return (bins / max_range).ravel()

    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]
    dist = np.sqrt(x * x + y * y + z * z)
    valid = (x > 0.0) & (dist >= min_range) & (dist <= max_range)
    if not np.any(valid):
        return (bins / max_range).ravel()

    x, y, z, dist = x[valid], y[valid], z[valid], dist[valid]
    az = np.arctan2(y, x)
    el = np.arctan2(z, np.hypot(x, y))

    # Match SubmergedInspectEnv: az in [-pi/3, pi/3] (5 bins), el in [-pi/12, pi/12] (3 bins)
    az_half = pi / 3.0 + (pi / 12.0)
    el_half = pi / 12.0 + (pi / 24.0)
    in_fov = (np.abs(az) <= az_half) & (np.abs(el) <= el_half)
    if not np.any(in_fov):
        return (bins / max_range).ravel()

    az, el, dist = az[in_fov], el[in_fov], dist[in_fov]
    az_centers = np.linspace(-pi / 3.0, pi / 3.0, SONAR_AZIMUTH_BINS)
    el_centers = np.linspace(-pi / 12.0, pi / 12.0, SONAR_ELEVATION_BINS)

    az_idx = np.argmin(np.abs(az[:, None] - az_centers[None, :]), axis=1)
    el_idx = np.argmin(np.abs(el[:, None] - el_centers[None, :]), axis=1)

    flat_idx = el_idx * SONAR_AZIMUTH_BINS + az_idx
    flat_bins = bins.ravel()
    np.minimum.at(flat_bins, flat_idx, dist.astype(np.float32))
    np.clip(flat_bins, min_range, max_range, out=flat_bins)
    return flat_bins / max_range


def compress_lidar_points(
    pts: np.ndarray,
    min_range: float = LIDAR_MIN_RANGE,
    max_range: float = LIDAR_MAX_RANGE,
) -> np.ndarray:
    """Compress 360-deg LiDAR XYZ points into 16 normalized horizontal bins on [-pi, pi)."""
    bins = np.full(LIDAR_AZIMUTH_BINS, max_range, dtype=np.float32)
    if pts.shape[0] == 0:
        return bins / max_range

    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]
    dist = np.sqrt(x * x + y * y + z * z)
    el = np.arctan2(z, np.hypot(x, y))
    # Filter within +-20 deg vertical FOV and valid range
    valid = (dist >= min_range) & (dist <= max_range) & (np.abs(el) <= (pi / 9.0 + 1e-3))
    if not np.any(valid):
        return bins / max_range

    az = np.arctan2(y[valid], x[valid])  # [-pi, pi]
    idx = np.floor((az + pi) / (2.0 * pi) * LIDAR_AZIMUTH_BINS).astype(np.int64)
    idx = np.clip(idx, 0, LIDAR_AZIMUTH_BINS - 1)
    np.minimum.at(bins, idx, dist[valid].astype(np.float32))
    np.clip(bins, min_range, max_range, out=bins)
    return bins / max_range


def compress_laserscan(
    msg: LaserScan,
    min_range: float = LIDAR_MIN_RANGE,
    max_range: float = LIDAR_MAX_RANGE,
) -> np.ndarray:
    """Fallback 16-sector 360-deg LiDAR compression from 2D /scan."""
    bins = np.full(LIDAR_AZIMUTH_BINS, max_range, dtype=np.float32)
    ranges = np.asarray(msg.ranges, dtype=np.float32)
    if ranges.size == 0:
        return bins / max_range

    angles = msg.angle_min + np.arange(ranges.size, dtype=np.float32) * msg.angle_increment
    # Wrap angles into [-pi, pi)
    angles = np.arctan2(np.sin(angles), np.cos(angles))
    valid = np.isfinite(ranges) & (ranges >= min_range) & (ranges <= max_range)
    if not np.any(valid):
        return bins / max_range

    idx = np.floor((angles[valid] + pi) / (2.0 * pi) * LIDAR_AZIMUTH_BINS).astype(np.int64)
    idx = np.clip(idx, 0, LIDAR_AZIMUTH_BINS - 1)
    np.minimum.at(bins, idx, ranges[valid])
    np.clip(bins, min_range, max_range, out=bins)
    return bins / max_range


class SensorProcessorNode(Node):
    def __init__(self) -> None:
        super().__init__('sensor_processor_node')

        self.declare_parameter('enable_lidar', True)
        self.declare_parameter('publish_rate_hz', 50.0)
        self.declare_parameter('sonar_max_range', SONAR_MAX_RANGE)
        self.declare_parameter('lidar_max_range', LIDAR_MAX_RANGE)

        self._enable_lidar = bool(self.get_parameter('enable_lidar').value)
        rate_hz = max(1.0, float(self.get_parameter('publish_rate_hz').value))
        self._sonar_max = float(self.get_parameter('sonar_max_range').value)
        self._lidar_max = float(self.get_parameter('lidar_max_range').value)
        self._pos_limit = self._lidar_max if self._enable_lidar else self._sonar_max

        self._robot_pos: Optional[np.ndarray] = None
        self._robot_rot: np.ndarray = np.eye(3, dtype=np.float64)
        self._robot_yaw: float = 0.0
        self._robot_vel: np.ndarray = np.zeros(4, dtype=np.float32)  # u, v, w, r

        self._target_pos: Optional[np.ndarray] = None
        self._target_yaw: float = 0.0

        self._sonar_sectors = np.ones(SONAR_ELEVATION_BINS * SONAR_AZIMUTH_BINS, dtype=np.float32)
        self._lidar_sectors = np.ones(LIDAR_AZIMUTH_BINS, dtype=np.float32)
        self._have_lidar_pc = False

        # Subscribers
        self.create_subscription(Odometry, '/odom/filtered', self._odom_cb, 10)
        self.create_subscription(PoseStamped, '/target_pose', self._target_cb, 10)
        self.create_subscription(
            PointCloud2, '/sonar', self._sonar_cb, qos_profile_sensor_data
        )
        if self._enable_lidar:
            self.create_subscription(
                PointCloud2, '/lidar/points', self._lidar_cb, qos_profile_sensor_data
            )
            self.create_subscription(
                LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data
            )

        self._obs_pub = self.create_publisher(Float32MultiArray, '/rl/observation', 10)
        self.create_timer(1.0 / rate_hz, self._publish_observation)

        obs_dim = 40 if self._enable_lidar else 24
        self.get_logger().info(
            f'sensor_processor_node ready | obs_dim={obs_dim} | rate={rate_hz:.1f} Hz'
        )

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        t = msg.twist.twist
        self._robot_pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        self._robot_rot = _quat_to_rot_matrix(q.x, q.y, q.z, q.w)
        self._robot_yaw = _quat_to_yaw(q.x, q.y, q.z, q.w)
        self._robot_vel = np.array(
            [t.linear.x, t.linear.y, t.linear.z, t.angular.z], dtype=np.float32
        )

    def _target_cb(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        q = msg.pose.orientation
        self._target_pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        self._target_yaw = _quat_to_yaw(q.x, q.y, q.z, q.w)

    def _sonar_cb(self, msg: PointCloud2) -> None:
        pts = _extract_xyz_from_pointcloud2(msg)
        self._sonar_sectors = compress_sonar_points(pts, SONAR_MIN_RANGE, self._sonar_max)

    def _lidar_cb(self, msg: PointCloud2) -> None:
        pts = _extract_xyz_from_pointcloud2(msg)
        self._lidar_sectors = compress_lidar_points(pts, LIDAR_MIN_RANGE, self._lidar_max)
        self._have_lidar_pc = True

    def _scan_cb(self, msg: LaserScan) -> None:
        if not self._have_lidar_pc:
            self._lidar_sectors = compress_laserscan(msg, LIDAR_MIN_RANGE, self._lidar_max)

    def _publish_observation(self) -> None:
        if self._robot_pos is None or self._target_pos is None:
            return

        pos_err_odom = self._target_pos - self._robot_pos
        rel_body = self._robot_rot.T @ pos_err_odom
        rel_body = np.clip(rel_body, -self._pos_limit, self._pos_limit).astype(np.float32)

        diff = self._target_yaw - self._robot_yaw
        heading_err = atan2(sin(diff), cos(diff))

        obs_dim = 40 if self._enable_lidar else 24
        obs = np.empty(obs_dim, dtype=np.float32)
        obs[0:3] = rel_body
        obs[3] = sin(heading_err)
        obs[4] = cos(heading_err)
        obs[5:9] = self._robot_vel
        obs[9:24] = self._sonar_sectors
        if self._enable_lidar:
            obs[24:40] = self._lidar_sectors

        msg = Float32MultiArray()
        msg.data = obs.tolist()
        self._obs_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SensorProcessorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
