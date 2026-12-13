"""Optical & Acoustic Defect Detector Node (PIC: Anggota 4).

Supports two CPU-only inference backends configurable via YAML:
  - "cnn" (default): Lightweight Depthwise-Separable CNN exported to models/defect_cnn.onnx
    and executed via OpenCV cv2.dnn.readNetFromONNX() (no PyTorch runtime dependency).
  - "opencv": Classical HSV + LAB-CLAHE Black-Hat detector (automatic fallback if ONNX missing).

Subscribes:
  - /cam/rgb (sensor_msgs/Image)
  - /sonar (sensor_msgs/PointCloud2)
  - /odom/filtered (nav_msgs/Odometry)

Publishes:
  - /inspect_surface (auv_interfaces/DefectDetection)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

from ament_index_python.packages import get_package_share_directory
from auv_interfaces.msg import DefectDetection
import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String


VALID_DEFECT_TYPES = ('crack', 'corrosion', 'biofouling', 'none')


@dataclass
class DetectorConfig:
    """Configuration thresholds for underwater defect detection."""

    roi_margin_x: float = 0.22
    roi_margin_y: float = 0.05
    enable_clahe: bool = True
    clahe_clip_limit: float = 3.0
    min_confidence: float = 0.35
    crack_blackhat_threshold: int = 16
    crack_min_area_ratio: float = 0.003
    corrosion_min_area_ratio: float = 0.008
    biofouling_min_area_ratio: float = 0.010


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


def _crop_inspection_roi(
    bgr_image: np.ndarray,
    roi_margin_x: float,
    roi_margin_y: float,
) -> Tuple[np.ndarray, int, int, int, int]:
    """Return (roi_bgr, x0, y0, full_w, full_h)."""
    full_h, full_w = bgr_image.shape[:2]
    mx = float(np.clip(roi_margin_x, 0.0, 0.45))
    my = float(np.clip(roi_margin_y, 0.0, 0.45))
    x0, x1 = int(full_w * mx), int(full_w * (1.0 - mx))
    y0, y1 = int(full_h * my), int(full_h * (1.0 - my))
    return bgr_image[y0:y1, x0:x1], x0, y0, full_w, full_h


def _mask_centroid_norm(
    mask: np.ndarray,
    x_offset: int,
    y_offset: int,
    full_w: int,
    full_h: int,
) -> Tuple[float, float]:
    """Return normalized centroid (cx, cy) in [-0.5, 0.5] relative to full image center."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return (0.0, 0.0)
    cx = (float(np.mean(xs)) + x_offset) / max(full_w, 1) - 0.5
    cy = (float(np.mean(ys)) + y_offset) / max(full_h, 1) - 0.5
    return (cx, cy)


def _estimate_class_centroid_norm(
    roi_bgr: np.ndarray,
    defect_type: str,
    x0: int,
    y0: int,
    full_w: int,
    full_h: int,
    cfg: DetectorConfig,
) -> Tuple[float, float]:
    """Estimate normalized 2D defect centroid inside ROI for 3D projection."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    k5 = np.ones((5, 5), np.uint8)

    if defect_type == 'corrosion':
        mask = cv2.inRange(
            hsv,
            np.array([8, 100, 50], dtype=np.uint8),
            np.array([28, 255, 255], dtype=np.uint8),
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5)
        return _mask_centroid_norm(mask, x0, y0, full_w, full_h)

    if defect_type == 'biofouling':
        mask = cv2.inRange(
            hsv,
            np.array([38, 110, 55], dtype=np.uint8),
            np.array([74, 255, 255], dtype=np.uint8),
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5)
        return _mask_centroid_norm(mask, x0, y0, full_w, full_h)

    if defect_type == 'crack':
        # SDNET underwater crack patch has slightly bluer-teal hue (H in [92..106], V < 90)
        # and/or dark Black-Hat ridges inside the structure interior.
        sdnet_mask = cv2.inRange(
            hsv,
            np.array([92, 85, 35], dtype=np.uint8),
            np.array([108, 190, 88], dtype=np.uint8),
        )
        sdnet_mask = cv2.morphologyEx(sdnet_mask, cv2.MORPH_OPEN, k5)
        if cv2.countNonZero(sdnet_mask) >= 50:
            return _mask_centroid_norm(sdnet_mask, x0, y0, full_w, full_h)

        lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
        lum = cv2.createCLAHE(
            clipLimit=float(cfg.clahe_clip_limit), tileGridSize=(8, 8)
        ).apply(cv2.split(lab)[0])
        bh = cv2.morphologyEx(
            cv2.GaussianBlur(lum, (3, 3), 0),
            cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        )
        _, mask = cv2.threshold(bh, int(cfg.crack_blackhat_threshold), 255, cv2.THRESH_BINARY)
        return _mask_centroid_norm(mask, x0, y0, full_w, full_h)

    return (0.0, 0.0)


class OnnxDefectClassifier:
    """CPU-only lightweight CNN classifier powered by OpenCV cv2.dnn.readNetFromONNX."""

    def __init__(
        self,
        model_path: str | Path,
        input_size: int = 128,
        cfg: Optional[DetectorConfig] = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f'ONNX model not found: {self.model_path}')
        self.input_size = int(input_size)
        self.cfg = cfg or DetectorConfig()
        self.net = cv2.dnn.readNetFromONNX(str(self.model_path))

    def predict(self, bgr_image: np.ndarray) -> DetectionResult:
        """Run lightweight CNN classification on a BGR frame."""
        if bgr_image is None or bgr_image.size == 0:
            return DetectionResult(defect_type='none', confidence=0.0)

        roi, x0, y0, full_w, full_h = _crop_inspection_roi(
            bgr_image, self.cfg.roi_margin_x, self.cfg.roi_margin_y
        )
        if roi.size == 0:
            return DetectionResult(defect_type='none', confidence=0.0)

        resized = cv2.resize(
            roi, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        blob = rgb.transpose(2, 0, 1).astype(np.float32)[np.newaxis, ...] / 255.0

        self.net.setInput(blob)
        logits = self.net.forward().reshape(-1).astype(np.float64)
        shifted = logits - float(np.max(logits))
        probs = np.exp(shifted) / float(np.sum(np.exp(shifted)))

        best_idx = int(np.argmax(probs))
        best_type = VALID_DEFECT_TYPES[best_idx]
        best_conf = float(np.clip(probs[best_idx], 0.0, 1.0))

        if best_type == 'none' or best_conf < self.cfg.min_confidence:
            return DetectionResult(defect_type='none', confidence=best_conf)

        centroid = _estimate_class_centroid_norm(
            roi, best_type, x0, y0, full_w, full_h, self.cfg
        )
        return DetectionResult(
            defect_type=best_type,
            confidence=best_conf,
            centroid_norm=centroid,
        )


def detect_surface_defect(
    bgr_image: np.ndarray,
    cfg: Optional[DetectorConfig] = None,
) -> DetectionResult:
    """Classical OpenCV fallback detector for concrete cracks, corrosion, or biofouling."""
    if cfg is None:
        cfg = DetectorConfig()

    if bgr_image is None or bgr_image.size == 0:
        return DetectionResult(defect_type='none', confidence=0.0)

    roi, x0, y0, full_w, full_h = _crop_inspection_roi(
        bgr_image, cfg.roi_margin_x, cfg.roi_margin_y
    )
    total_pixels = float(roi.shape[0] * roi.shape[1])
    if total_pixels <= 0.0:
        return DetectionResult(defect_type='none', confidence=0.0)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    k5 = np.ones((5, 5), np.uint8)

    corr_mask = cv2.inRange(
        hsv,
        np.array([8, 100, 50], dtype=np.uint8),
        np.array([28, 255, 255], dtype=np.uint8),
    )
    corr_mask = cv2.morphologyEx(corr_mask, cv2.MORPH_OPEN, k5)
    corr_ratio = float(cv2.countNonZero(corr_mask)) / total_pixels

    bio_mask = cv2.inRange(
        hsv,
        np.array([38, 110, 55], dtype=np.uint8),
        np.array([74, 255, 255], dtype=np.uint8),
    )
    bio_mask = cv2.morphologyEx(bio_mask, cv2.MORPH_OPEN, k5)
    bio_ratio = float(cv2.countNonZero(bio_mask)) / total_pixels

    water_mask = cv2.inRange(
        hsv,
        np.array([88, 90, 80], dtype=np.uint8),
        np.array([112, 190, 155], dtype=np.uint8),
    )
    seabed_mask = cv2.inRange(
        hsv,
        np.array([40, 15, 60], dtype=np.uint8),
        np.array([75, 60, 120], dtype=np.uint8),
    )
    bg_exclude = cv2.dilate(
        cv2.bitwise_or(water_mask, seabed_mask),
        np.ones((17, 17), np.uint8),
        iterations=1,
    )
    decal_exclude = cv2.dilate(
        cv2.bitwise_or(corr_mask, bio_mask),
        np.ones((11, 11), np.uint8),
        iterations=1,
    )
    interior_mask = cv2.bitwise_not(cv2.bitwise_or(bg_exclude, decal_exclude))

    if cfg.enable_clahe:
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        l_chan = cv2.split(lab)[0]
        clahe = cv2.createCLAHE(clipLimit=float(cfg.clahe_clip_limit), tileGridSize=(8, 8))
        lum = clahe.apply(l_chan)
    else:
        lum = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(lum, (3, 3), 0)
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, bh_kernel)
    _, crack_mask = cv2.threshold(
        blackhat, int(cfg.crack_blackhat_threshold), 255, cv2.THRESH_BINARY
    )
    crack_mask = cv2.bitwise_and(crack_mask, interior_mask)
    crack_mask = cv2.morphologyEx(crack_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    crack_ratio = float(cv2.countNonZero(crack_mask)) / total_pixels

    candidates = []
    if corr_ratio >= cfg.corrosion_min_area_ratio:
        conf = min(1.0, corr_ratio / max(cfg.corrosion_min_area_ratio * 3.0, 1e-6))
        candidates.append((
            'corrosion',
            float(conf),
            _mask_centroid_norm(corr_mask, x0, y0, full_w, full_h),
        ))

    if bio_ratio >= cfg.biofouling_min_area_ratio:
        conf = min(1.0, bio_ratio / max(cfg.biofouling_min_area_ratio * 3.0, 1e-6))
        candidates.append((
            'biofouling',
            float(conf),
            _mask_centroid_norm(bio_mask, x0, y0, full_w, full_h),
        ))

    if crack_ratio >= cfg.crack_min_area_ratio:
        conf = min(1.0, crack_ratio / max(cfg.crack_min_area_ratio * 3.0, 1e-6))
        candidates.append((
            'crack',
            float(conf),
            _mask_centroid_norm(crack_mask, x0, y0, full_w, full_h),
        ))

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

    return float(np.percentile(valid_ranges, 10))


def analyze_lidar_surface_anomalies(
    points: Optional[np.ndarray],
    min_range: float = 0.15,
    max_range: float = 12.0,
    inspect_range: float = 4.0,
    crack_roughness_threshold: float = 0.025,
    corrosion_roughness_threshold: float = 0.012,
    min_sector_points: int = 12,
    num_sectors: int = 12,
    lidar_offset: Tuple[float, float, float] = (0.0, 0.0, 0.22),
) -> Tuple[str, float, Tuple[float, float, float], float]:
    """Detect 3D geometric surface anomalies (crack/corrosion) in 360° LiDAR point clouds.

    Divides the 360° horizontal scan around the robot into azimuthal sectors, fits a
    local plane (SVD) to nearby structure points within ``inspect_range``, and uses
    the plane-fit residual standard deviation and peak deviation to classify sharp
    geometric cracks vs. distributed corrosion/roughness.

    Returns ``(defect_type, confidence, centroid_base_link, standoff_distance)``.
    """
    if points is None or points.size == 0:
        return ('none', 0.0, (0.0, 0.0, 0.0), float(inspect_range))

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] < min_sector_points:
        return ('none', 0.0, (0.0, 0.0, 0.0), float(inspect_range))

    ranges = np.linalg.norm(pts, axis=1)
    effective_max = min(float(max_range), float(inspect_range))
    pts = pts[(ranges >= float(min_range)) & (ranges <= effective_max)]
    if pts.shape[0] < min_sector_points:
        return ('none', 0.0, (0.0, 0.0, 0.0), float(inspect_range))

    angles = np.arctan2(pts[:, 1], pts[:, 0])
    sector_edges = np.linspace(-np.pi, np.pi, int(num_sectors) + 1)
    offset_arr = np.asarray(lidar_offset, dtype=np.float64)

    best_type = 'none'
    best_conf = 0.0
    best_centroid = (0.0, 0.0, 0.0)
    best_dist = float(inspect_range)

    for idx in range(int(num_sectors)):
        lo, hi = sector_edges[idx], sector_edges[idx + 1]
        in_sector = (angles >= lo) & (angles <= hi if idx == int(num_sectors) - 1 else angles < hi)
        s_pts = pts[in_sector]
        if s_pts.shape[0] < int(min_sector_points):
            continue

        mean_pt = np.mean(s_pts, axis=0)
        centered = s_pts - mean_pt
        try:
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
        except np.linalg.LinAlgError:
            continue

        normal = vh[-1]
        signed_residuals = centered @ normal
        residual_std = float(np.std(signed_residuals))
        max_residual = float(np.max(np.abs(signed_residuals)))
        sector_dist = float(np.linalg.norm(mean_pt))

        if residual_std >= crack_roughness_threshold or max_residual >= 3.0 * crack_roughness_threshold:
            defect_type = 'crack'
            ratio = max(residual_std / max(crack_roughness_threshold, 1e-6),
                        max_residual / max(3.0 * crack_roughness_threshold, 1e-6))
            conf = float(np.clip(0.55 + 0.25 * (ratio - 1.0), 0.55, 0.95))
        elif residual_std >= corrosion_roughness_threshold:
            defect_type = 'corrosion'
            ratio = residual_std / max(corrosion_roughness_threshold, 1e-6)
            conf = float(np.clip(0.50 + 0.22 * (ratio - 1.0), 0.50, 0.90))
        else:
            continue

        if conf > best_conf or (abs(conf - best_conf) < 1e-6 and sector_dist < best_dist):
            c_base = mean_pt + offset_arr
            best_type = defect_type
            best_conf = conf
            best_centroid = (float(c_base[0]), float(c_base[1]), float(c_base[2]))
            best_dist = sector_dist

    return (best_type, best_conf, best_centroid, best_dist)


def project_defect_to_odom(
    odom_pos: Tuple[float, float, float],
    odom_quat_xyzw: Tuple[float, float, float, float],
    standoff_distance: float,
    sensor_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    centroid_norm: Tuple[float, float] = (0.0, 0.0),
    camera_hfov_rad: float = 1.5708,
    image_aspect: float = 4.0 / 3.0,
) -> Tuple[float, float, float]:
    """Project detected surface defect from base_link into odom frame."""
    rot = quat_to_rotation_matrix(*odom_quat_xyzw)
    d = float(standoff_distance)
    cx, cy = float(centroid_norm[0]), float(centroid_norm[1])
    half_w_at_d = d * float(np.tan(0.5 * camera_hfov_rad))
    half_h_at_d = half_w_at_d / max(float(image_aspect), 1e-6)

    local_point = np.array([
        float(sensor_offset[0]) + d,
        float(sensor_offset[1]) - 2.0 * cx * half_w_at_d,
        float(sensor_offset[2]) - 2.0 * cy * half_h_at_d,
    ], dtype=np.float64)
    world_point = np.asarray(odom_pos, dtype=np.float64) + rot @ local_point
    return (float(world_point[0]), float(world_point[1]), float(world_point[2]))


def _to_vec3(values: Sequence[float]) -> Tuple[float, float, float]:
    vals = [float(v) for v in values]
    if len(vals) != 3:
        raise ValueError(f'Expected 3 elements, got {len(vals)}')
    return (vals[0], vals[1], vals[2])


def resolve_default_onnx_path() -> Optional[Path]:
    """Resolve installed or source-tree models/defect_cnn.onnx path if available."""
    try:
        pkg_share = Path(get_package_share_directory('auv_perception_baseline'))
        installed = pkg_share / 'models' / 'defect_cnn.onnx'
        if installed.exists():
            return installed
    except Exception:  # noqa: BLE001
        pass

    local_src = Path(__file__).resolve().parents[1] / 'models' / 'defect_cnn.onnx'
    if local_src.exists():
        return local_src
    return None


class DefectDetectorNode(Node):
    """ROS 2 node fusing /cam/rgb, /sonar, and /odom/filtered into /inspect_surface."""

    def __init__(self) -> None:
        super().__init__('defect_detector_node')

        self.declare_parameter('camera_topic', '/cam/rgb')
        self.declare_parameter('sonar_topic', '/sonar')
        self.declare_parameter('lidar_topic', '/lidar/points')
        self.declare_parameter('odom_topic', '/odom/filtered')
        self.declare_parameter('output_topic', '/inspect_surface')
        self.declare_parameter('output_frame_id', 'odom')

        self.declare_parameter('camera_offset', [0.240000, 0.0, 0.115842])
        self.declare_parameter('sonar_offset', [0.156437, 0.0, 0.195842])
        self.declare_parameter('lidar_offset', [0.0, 0.0, 0.22])
        self.declare_parameter('camera_hfov_rad', 1.5708)

        self.declare_parameter('sonar_min_range', 0.1)
        self.declare_parameter('sonar_max_range', 6.0)
        self.declare_parameter('sonar_front_fov_rad', 0.5236)
        self.declare_parameter('lidar_min_range', 0.15)
        self.declare_parameter('lidar_max_range', 12.0)
        self.declare_parameter('lidar_inspect_range', 4.0)
        self.declare_parameter('enable_lidar_defect_detection', True)
        self.declare_parameter('lidar_crack_roughness_threshold', 0.025)
        self.declare_parameter('lidar_corrosion_roughness_threshold', 0.012)
        self.declare_parameter('lidar_publish_period_sec', 0.5)
        self.declare_parameter('default_standoff_distance', 1.5)

        self.declare_parameter('detector_backend', 'cnn')
        self.declare_parameter('cnn_model_path', '')
        self.declare_parameter('cnn_input_size', 128)

        self.declare_parameter('roi_margin_x', 0.22)
        self.declare_parameter('roi_margin_y', 0.05)
        self.declare_parameter('enable_clahe', True)
        self.declare_parameter('clahe_clip_limit', 3.0)
        self.declare_parameter('min_confidence', 0.50)
        self.declare_parameter('publish_none', False)
        self.declare_parameter('crack_blackhat_threshold', 16)
        self.declare_parameter('crack_min_area_ratio', 0.003)
        self.declare_parameter('corrosion_min_area_ratio', 0.008)
        self.declare_parameter('biofouling_min_area_ratio', 0.010)

        self.cfg = DetectorConfig(
            roi_margin_x=float(self.get_parameter('roi_margin_x').value),
            roi_margin_y=float(self.get_parameter('roi_margin_y').value),
            enable_clahe=bool(self.get_parameter('enable_clahe').value),
            clahe_clip_limit=float(self.get_parameter('clahe_clip_limit').value),
            min_confidence=float(self.get_parameter('min_confidence').value),
            crack_blackhat_threshold=int(self.get_parameter('crack_blackhat_threshold').value),
            crack_min_area_ratio=float(self.get_parameter('crack_min_area_ratio').value),
            corrosion_min_area_ratio=float(self.get_parameter('corrosion_min_area_ratio').value),
            biofouling_min_area_ratio=float(self.get_parameter('biofouling_min_area_ratio').value),
        )
        self.publish_none = bool(self.get_parameter('publish_none').value)
        self.output_frame_id = str(self.get_parameter('output_frame_id').value)
        self.camera_offset = _to_vec3(self.get_parameter('camera_offset').value)
        self.sonar_offset = _to_vec3(self.get_parameter('sonar_offset').value)
        self.lidar_offset = _to_vec3(self.get_parameter('lidar_offset').value)
        self.camera_hfov_rad = float(self.get_parameter('camera_hfov_rad').value)
        self.sonar_min_range = float(self.get_parameter('sonar_min_range').value)
        self.sonar_max_range = float(self.get_parameter('sonar_max_range').value)
        self.sonar_front_fov_rad = float(self.get_parameter('sonar_front_fov_rad').value)
        self.lidar_min_range = float(self.get_parameter('lidar_min_range').value)
        self.lidar_max_range = float(self.get_parameter('lidar_max_range').value)
        self.lidar_inspect_range = float(self.get_parameter('lidar_inspect_range').value)
        self.enable_lidar_defect_detection = bool(
            self.get_parameter('enable_lidar_defect_detection').value
        )
        self.lidar_crack_roughness_threshold = float(
            self.get_parameter('lidar_crack_roughness_threshold').value
        )
        self.lidar_corrosion_roughness_threshold = float(
            self.get_parameter('lidar_corrosion_roughness_threshold').value
        )
        self.lidar_publish_period_ns = int(
            max(float(self.get_parameter('lidar_publish_period_sec').value), 0.1) * 1e9
        )
        self.default_standoff = float(self.get_parameter('default_standoff_distance').value)

        requested_backend = str(self.get_parameter('detector_backend').value).lower()
        cnn_model_param = str(self.get_parameter('cnn_model_path').value).strip()
        cnn_input_size = int(self.get_parameter('cnn_input_size').value)

        self.cnn_classifier: Optional[OnnxDefectClassifier] = None
        if requested_backend == 'cnn':
            model_path = Path(cnn_model_param) if cnn_model_param else resolve_default_onnx_path()
            if model_path is not None and model_path.exists():
                self.cnn_classifier = OnnxDefectClassifier(
                    model_path=model_path,
                    input_size=cnn_input_size,
                    cfg=self.cfg,
                )
                self.active_backend = f'cnn ({model_path.name})'
            else:
                self.get_logger().warn(
                    f'ONNX model not found ({model_path}); falling back to classical OpenCV backend.'
                )
                self.active_backend = 'opencv (fallback)'
        else:
            self.active_backend = 'opencv'

        self.bridge = CvBridge()
        self._latest_standoff: float = self.default_standoff
        self._latest_odom: Optional[Odometry] = None
        self._last_lidar_pub_ns: int = 0

        cam_topic = str(self.get_parameter('camera_topic').value)
        sonar_topic = str(self.get_parameter('sonar_topic').value)
        lidar_topic = str(self.get_parameter('lidar_topic').value)
        odom_topic = str(self.get_parameter('odom_topic').value)
        out_topic = str(self.get_parameter('output_topic').value)

        self.create_subscription(Image, cam_topic, self._on_image, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, sonar_topic, self._on_sonar, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, lidar_topic, self._on_lidar, qos_profile_sensor_data)
        self.create_subscription(Odometry, odom_topic, self._on_odom, 10)
        self.defect_pub = self.create_publisher(DefectDetection, out_topic, 10)
        self.defect_summary_pub = self.create_publisher(String, '/inspect_surface/summary', 10)

        self.get_logger().info(
            f'defect_detector_node ready (backend={self.active_backend}, '
            f'cam={cam_topic}, sonar={sonar_topic}, lidar={lidar_topic}, out={out_topic})'
        )

    def _on_odom(self, msg: Odometry) -> None:
        self._latest_odom = msg

    def _on_sonar(self, msg: PointCloud2) -> None:
        try:
            raw_pts = point_cloud2.read_points_numpy(
                msg, field_names=('x', 'y', 'z'), skip_nans=True
            )
            sonar_dist = extract_standoff_from_points(
                raw_pts,
                min_range=self.sonar_min_range,
                max_range=self.sonar_max_range,
                front_fov_rad=self.sonar_front_fov_rad,
                default_distance=max(self.default_standoff - self.sonar_offset[0], 0.1),
            )
            self._latest_standoff = float(sonar_dist + self.sonar_offset[0])
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f'Failed to parse /sonar PointCloud2: {exc}')

    def _on_lidar(self, msg: PointCloud2) -> None:
        try:
            raw_pts = point_cloud2.read_points_numpy(
                msg, field_names=('x', 'y', 'z'), skip_nans=True
            )
            lidar_dist = extract_standoff_from_points(
                raw_pts,
                min_range=self.lidar_min_range,
                max_range=self.lidar_max_range,
                front_fov_rad=self.sonar_front_fov_rad,
                default_distance=max(self.default_standoff - self.lidar_offset[0], 0.1),
            )
            self._latest_standoff = float(lidar_dist + self.lidar_offset[0])

            if not self.enable_lidar_defect_detection:
                return

            now_ns = self.get_clock().now().nanoseconds
            if now_ns < self._last_lidar_pub_ns:
                self._last_lidar_pub_ns = 0
            if (now_ns - self._last_lidar_pub_ns) < self.lidar_publish_period_ns:
                return

            defect_type, conf, centroid_base, standoff = analyze_lidar_surface_anomalies(
                raw_pts,
                min_range=self.lidar_min_range,
                max_range=self.lidar_max_range,
                inspect_range=self.lidar_inspect_range,
                crack_roughness_threshold=self.lidar_crack_roughness_threshold,
                corrosion_roughness_threshold=self.lidar_corrosion_roughness_threshold,
                lidar_offset=self.lidar_offset,
            )
            if defect_type == 'none' or conf < self.cfg.min_confidence:
                return

            if self._latest_odom is not None:
                p = self._latest_odom.pose.pose.position
                q = self._latest_odom.pose.pose.orientation
                rot = quat_to_rotation_matrix(q.x, q.y, q.z, q.w)
                wp = np.asarray([p.x, p.y, p.z], dtype=np.float64) + rot @ np.asarray(
                    centroid_base, dtype=np.float64
                )
                wx, wy, wz = float(wp[0]), float(wp[1]), float(wp[2])
            else:
                wx, wy, wz = centroid_base

            out_msg = DefectDetection()
            out_msg.header.stamp = (
                msg.header.stamp
                if (msg.header.stamp.sec != 0 or msg.header.stamp.nanosec != 0)
                else self.get_clock().now().to_msg()
            )
            out_msg.header.frame_id = self.output_frame_id
            out_msg.defect_type = defect_type
            out_msg.confidence = float(conf)
            out_msg.position = Point(x=wx, y=wy, z=wz)
            out_msg.standoff_distance = float(standoff)
            self.defect_pub.publish(out_msg)
            self.defect_summary_pub.publish(String(
                data=f'[LiDAR] {defect_type.upper()} ({conf * 100:.0f}%) @ ({wx:.1f}, {wy:.1f}, {wz:.1f}) d={standoff:.2f}m'
            ))
            self._last_lidar_pub_ns = now_ns
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f'Failed to parse /lidar/points PointCloud2: {exc}')

    def _on_image(self, msg: Image) -> None:
        try:
            bgr_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as exc:
            self.get_logger().warn(f'CvBridge error on /cam/rgb: {exc}')
            return

        if self.cnn_classifier is not None:
            result = self.cnn_classifier.predict(bgr_frame)
        else:
            result = detect_surface_defect(bgr_frame, self.cfg)

        if result.defect_type == 'none' and not self.publish_none:
            return

        h, w = bgr_frame.shape[:2]
        aspect = float(w) / max(float(h), 1.0)
        cam_dist = max(self._latest_standoff - self.camera_offset[0], 0.1)

        if self._latest_odom is not None:
            p = self._latest_odom.pose.pose.position
            q = self._latest_odom.pose.pose.orientation
            wx, wy, wz = project_defect_to_odom(
                (p.x, p.y, p.z),
                (q.x, q.y, q.z, q.w),
                standoff_distance=cam_dist,
                sensor_offset=self.camera_offset,
                centroid_norm=result.centroid_norm,
                camera_hfov_rad=self.camera_hfov_rad,
                image_aspect=aspect,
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
        self.defect_summary_pub.publish(String(
            data=f'[CAM] {result.defect_type.upper()} ({result.confidence * 100:.0f}%) @ ({wx:.1f}, {wy:.1f}, {wz:.1f}) d={self._latest_standoff:.2f}m'
        ))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DefectDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
