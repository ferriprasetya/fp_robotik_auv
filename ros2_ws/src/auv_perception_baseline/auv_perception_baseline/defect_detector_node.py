"""Optical & Acoustic Defect Detector Node (PIC: Anggota 4).

Subscribes:
  - /cam/rgb (sensor_msgs/Image)
  - /sonar (sensor_msgs/PointCloud2)
  - /odom/filtered (nav_msgs/Odometry)

Publishes:
  - /inspect_surface (auv_interfaces/DefectDetection)
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from auv_interfaces.msg import DefectDetection
import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2


VALID_DEFECT_TYPES = ('crack', 'corrosion', 'biofouling', 'none')


@dataclass
class DetectorConfig:
    """Configuration thresholds for underwater defect detection."""

    enable_clahe: bool = True
    clahe_clip_limit: float = 2.0
    min_confidence: float = 0.35
    crack_canny_low: int = 60
    crack_canny_high: int = 160
    crack_min_area_ratio: float = 0.004
    corrosion_min_area_ratio: float = 0.015
    biofouling_min_area_ratio: float = 0.02


@dataclass
class DetectionResult:
    """Structured result from 2D image defect classification."""

    defect_type: str
    confidence: float
    centroid_norm: Tuple[float, float] = (0.0, 0.0)


def quat_to_rotation_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Convert quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    norm = np.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm

    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def preprocess_underwater_image(
    bgr_image: np.ndarray,
    enable_clahe: bool = True,
    clip_limit: float = 2.0,
) -> np.ndarray:
    """Enhance low-contrast turbid underwater images using LAB-space CLAHE."""
    if not enable_clahe or bgr_image.size == 0:
        return bgr_image

    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _mask_centroid_norm(mask: np.ndarray) -> Tuple[float, float]:
    """Return normalized centroid (cx, cy) in [-0.5, 0.5] relative to image center."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return (0.0, 0.0)
    h, w = mask.shape[:2]
    cx = float(np.mean(xs)) / max(w, 1) - 0.5
    cy = float(np.mean(ys)) / max(h, 1) - 0.5
    return (cx, cy)


def detect_surface_defect(
    bgr_image: np.ndarray,
    cfg: Optional[DetectorConfig] = None,
) -> DetectionResult:
    """Detect concrete cracks, steel corrosion, or biofouling in a BGR frame."""
    if cfg is None:
        cfg = DetectorConfig()

    if bgr_image is None or bgr_image.size == 0:
        return DetectionResult(defect_type='none', confidence=0.0)

    enhanced = preprocess_underwater_image(
        bgr_image,
        enable_clahe=cfg.enable_clahe,
        clip_limit=cfg.clahe_clip_limit,
    )
    total_pixels = float(enhanced.shape[0] * enhanced.shape[1])
    if total_pixels <= 0.0:
        return DetectionResult(defect_type='none', confidence=0.0)

    hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)

    # 1. Corrosion: rust / orange-brown hues
    corr_low = np.array([5, 70, 50], dtype=np.uint8)
    corr_high = np.array([25, 255, 255], dtype=np.uint8)
    corr_mask = cv2.inRange(hsv, corr_low, corr_high)
    corr_mask = cv2.morphologyEx(corr_mask, cv2.MORPH_OPEN, kernel)
    corr_ratio = float(cv2.countNonZero(corr_mask)) / total_pixels

    # 2. Biofouling: green / moss / algae hues
    bio_low = np.array([35, 50, 40], dtype=np.uint8)
    bio_high = np.array([85, 255, 255], dtype=np.uint8)
    bio_mask = cv2.inRange(hsv, bio_low, bio_high)
    bio_mask = cv2.morphologyEx(bio_mask, cv2.MORPH_OPEN, kernel)
    bio_ratio = float(cv2.countNonZero(bio_mask)) / total_pixels

    # 3. Concrete cracks: dark linear edge structures
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, cfg.crack_canny_low, cfg.crack_canny_high)
    dark_mask = (blurred < 85).astype(np.uint8) * 255
    crack_mask = cv2.bitwise_and(edges, cv2.dilate(dark_mask, kernel, iterations=1))
    crack_mask = cv2.dilate(crack_mask, np.ones((3, 3), np.uint8), iterations=1)
    crack_ratio = float(cv2.countNonZero(crack_mask)) / total_pixels

    candidates = []
    if corr_ratio >= cfg.corrosion_min_area_ratio:
        conf = min(1.0, corr_ratio / max(cfg.corrosion_min_area_ratio * 4.0, 1e-6))
        candidates.append(('corrosion', float(conf), _mask_centroid_norm(corr_mask)))

    if bio_ratio >= cfg.biofouling_min_area_ratio:
        conf = min(1.0, bio_ratio / max(cfg.biofouling_min_area_ratio * 4.0, 1e-6))
        candidates.append(('biofouling', float(conf), _mask_centroid_norm(bio_mask)))

    if crack_ratio >= cfg.crack_min_area_ratio:
        conf = min(1.0, crack_ratio / max(cfg.crack_min_area_ratio * 4.0, 1e-6))
        candidates.append(('crack', float(conf), _mask_centroid_norm(crack_mask)))

    if not candidates:
        return DetectionResult(defect_type='none', confidence=0.0)

    best_type, best_conf, best_centroid = max(candidates, key=lambda item: item[1])
    if best_conf < cfg.min_confidence:
        return DetectionResult(defect_type='none', confidence=float(best_conf))

    return DetectionResult(
        defect_type=best_type,
        confidence=float(np.clip(best_conf, 0.0, 1.0)),
        centroid_norm=best_centroid,
    )


def extract_standoff_from_points(
    points: np.ndarray,
    min_range: float = 0.1,
    max_range: float = 6.0,
    front_fov_rad: float = 0.5236,
    default_distance: float = 1.5,
) -> float:
    """Extract surface standoff distance (m) from forward-facing sonar points (+X)."""
    if points is None or points.size == 0:
        return float(default_distance)

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    finite_mask = np.isfinite(pts).all(axis=1)
    pts = pts[finite_mask]
    if pts.shape[0] == 0:
        return float(default_distance)

    ranges = np.linalg.norm(pts, axis=1)
    x = pts[:, 0]
    lateral = np.hypot(pts[:, 1], pts[:, 2])
    angles = np.arctan2(lateral, np.maximum(x, 1e-9))

    valid = (
        (x > 0.0)
        & (ranges >= min_range)
        & (ranges <= max_range)
        & (angles <= front_fov_rad)
    )
    valid_ranges = ranges[valid]
    if valid_ranges.size == 0:
        return float(default_distance)

    # 10th percentile resists isolated outlier noise while tracking nearest surface
    return float(np.percentile(valid_ranges, 10))


def project_defect_to_odom(
    odom_pos: Tuple[float, float, float],
    odom_quat_xyzw: Tuple[float, float, float, float],
    standoff_distance: float,
) -> Tuple[float, float, float]:
    """Project forward surface point (+X * standoff_distance) from base_link into odom."""
    rot = quat_to_rotation_matrix(*odom_quat_xyzw)
    local_point = np.array([float(standoff_distance), 0.0, 0.0], dtype=np.float64)
    world_point = np.asarray(odom_pos, dtype=np.float64) + rot @ local_point
    return (float(world_point[0]), float(world_point[1]), float(world_point[2]))


class DefectDetectorNode(Node):
    """ROS 2 node fusing /cam/rgb, /sonar, and /odom/filtered into /inspect_surface."""

    def __init__(self) -> None:
        super().__init__('defect_detector_node')

        self.declare_parameter('camera_topic', '/cam/rgb')
        self.declare_parameter('sonar_topic', '/sonar')
        self.declare_parameter('odom_topic', '/odom/filtered')
        self.declare_parameter('output_topic', '/inspect_surface')
        self.declare_parameter('output_frame_id', 'odom')

        self.declare_parameter('sonar_min_range', 0.1)
        self.declare_parameter('sonar_max_range', 6.0)
        self.declare_parameter('sonar_front_fov_rad', 0.5236)
        self.declare_parameter('default_standoff_distance', 1.5)

        self.declare_parameter('enable_clahe', True)
        self.declare_parameter('clahe_clip_limit', 2.0)
        self.declare_parameter('min_confidence', 0.35)
        self.declare_parameter('publish_none', False)
        self.declare_parameter('crack_canny_low', 60)
        self.declare_parameter('crack_canny_high', 160)
        self.declare_parameter('crack_min_area_ratio', 0.004)
        self.declare_parameter('corrosion_min_area_ratio', 0.015)
        self.declare_parameter('biofouling_min_area_ratio', 0.02)

        self.cfg = DetectorConfig(
            enable_clahe=bool(self.get_parameter('enable_clahe').value),
            clahe_clip_limit=float(self.get_parameter('clahe_clip_limit').value),
            min_confidence=float(self.get_parameter('min_confidence').value),
            crack_canny_low=int(self.get_parameter('crack_canny_low').value),
            crack_canny_high=int(self.get_parameter('crack_canny_high').value),
            crack_min_area_ratio=float(self.get_parameter('crack_min_area_ratio').value),
            corrosion_min_area_ratio=float(self.get_parameter('corrosion_min_area_ratio').value),
            biofouling_min_area_ratio=float(self.get_parameter('biofouling_min_area_ratio').value),
        )
        self.publish_none = bool(self.get_parameter('publish_none').value)
        self.output_frame_id = str(self.get_parameter('output_frame_id').value)
        self.sonar_min_range = float(self.get_parameter('sonar_min_range').value)
        self.sonar_max_range = float(self.get_parameter('sonar_max_range').value)
        self.sonar_front_fov_rad = float(self.get_parameter('sonar_front_fov_rad').value)
        self.default_standoff = float(self.get_parameter('default_standoff_distance').value)

        self.bridge = CvBridge()
        self._latest_standoff: float = self.default_standoff
        self._latest_odom: Optional[Odometry] = None

        cam_topic = str(self.get_parameter('camera_topic').value)
        sonar_topic = str(self.get_parameter('sonar_topic').value)
        odom_topic = str(self.get_parameter('odom_topic').value)
        out_topic = str(self.get_parameter('output_topic').value)

        self.create_subscription(Image, cam_topic, self._on_image, 10)
        self.create_subscription(PointCloud2, sonar_topic, self._on_sonar, 10)
        self.create_subscription(Odometry, odom_topic, self._on_odom, 10)
        self.defect_pub = self.create_publisher(DefectDetection, out_topic, 10)

        self.get_logger().info(
            f'defect_detector_node ready (cam={cam_topic}, sonar={sonar_topic}, out={out_topic})'
        )

    def _on_odom(self, msg: Odometry) -> None:
        self._latest_odom = msg

    def _on_sonar(self, msg: PointCloud2) -> None:
        try:
            raw_pts = point_cloud2.read_points_numpy(
                msg, field_names=('x', 'y', 'z'), skip_nans=True
            )
            self._latest_standoff = extract_standoff_from_points(
                raw_pts,
                min_range=self.sonar_min_range,
                max_range=self.sonar_max_range,
                front_fov_rad=self.sonar_front_fov_rad,
                default_distance=self.default_standoff,
            )
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f'Failed to parse /sonar PointCloud2: {exc}')

    def _on_image(self, msg: Image) -> None:
        try:
            bgr_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as exc:
            self.get_logger().warn(f'CvBridge error on /cam/rgb: {exc}')
            return

        result = detect_surface_defect(bgr_frame, self.cfg)
        if result.defect_type == 'none' and not self.publish_none:
            return

        if self._latest_odom is not None:
            p = self._latest_odom.pose.pose.position
            q = self._latest_odom.pose.pose.orientation
            wx, wy, wz = project_defect_to_odom(
                (p.x, p.y, p.z),
                (q.x, q.y, q.z, q.w),
                self._latest_standoff,
            )
        else:
            wx, wy, wz = self._latest_standoff, 0.0, 0.0

        out_msg = DefectDetection()
        out_msg.header.stamp = (
            msg.header.stamp
            if (msg.header.stamp.sec != 0 or msg.header.stamp.nanosec != 0)
            else self.get_clock().now().to_msg()
        )
        out_msg.header.frame_id = self.output_frame_id
        out_msg.defect_type = result.defect_type
        out_msg.confidence = float(result.confidence)
        out_msg.position = Point(x=wx, y=wy, z=wz)
        out_msg.standoff_distance = float(self._latest_standoff)
        self.defect_pub.publish(out_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DefectDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
