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
import json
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


def extract_lidar_spatial_features(points: Optional[np.ndarray]) -> np.ndarray:
    """Compute 9-dim LiDAR spatial features matching multimodal_corrosion.onnx training."""
    defaults = np.array([-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if points is None or points.size == 0:
        return defaults

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] == 0:
        return defaults

    ranges = np.linalg.norm(pts, axis=1)
    valid = (ranges >= 0.15) & (ranges <= 12.0)
    pts = pts[valid]
    ranges = ranges[valid]
    if pts.shape[0] == 0:
        return defaults

    x = pts[:, 0]
    lateral = np.hypot(pts[:, 1], pts[:, 2])
    angles = np.arctan2(lateral, np.maximum(x, 1e-9))
    front_mask = (x > 0.0) & (angles <= 0.5236) & (ranges <= 6.0)
    front_pts = pts[front_mask]
    front_ranges = ranges[front_mask]

    standoff = float(np.percentile(front_ranges, 10)) if front_ranges.size > 0 else -1.0
    roughness_std = 0.0
    max_res = 0.0
    nx, ny, nz = 0.0, 0.0, 0.0
    if front_pts.shape[0] >= 6:
        centered = front_pts - np.mean(front_pts, axis=0)
        try:
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            normal = vh[-1]
            if normal[0] > 0:
                normal = -normal
            signed_res = centered @ normal
            roughness_std = float(np.std(signed_res))
            max_res = float(np.max(np.abs(signed_res)))
            nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
        except np.linalg.LinAlgError:
            pass

    return np.array([
        standoff,
        float(np.min(ranges)),
        float(front_pts.shape[0]),
        float(pts.shape[0]),
        roughness_std,
        max_res,
        nx,
        ny,
        nz,
    ], dtype=np.float32)


class OnnxDefectClassifier:
    """CPU-only lightweight CNN (or RGB+LiDAR multimodal) classifier via OpenCV DNN."""

    def __init__(
        self,
        model_path: str | Path,
        input_size: int = 128,
        cfg: Optional[DetectorConfig] = None,
        lidar_scaler_path: Optional[str | Path] = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f'ONNX model not found: {self.model_path}')
        self.input_size = int(input_size)
        self.cfg = cfg or DetectorConfig()
        self.net = cv2.dnn.readNetFromONNX(str(self.model_path))

        self.is_multimodal = False
        self.lidar_mean = np.zeros(9, dtype=np.float32)
        self.lidar_std = np.ones(9, dtype=np.float32)
        scaler_candidate = (
            Path(lidar_scaler_path)
            if lidar_scaler_path is not None
            else self.model_path.parent / 'lidar_scaler.json'
        )
        if 'multimodal' in self.model_path.name and scaler_candidate.exists():
            scaler_data = json.loads(scaler_candidate.read_text(encoding='utf-8'))
            self.lidar_mean = np.asarray(scaler_data['mean'], dtype=np.float32)
            self.lidar_std = np.asarray(scaler_data['std'], dtype=np.float32)
            self.is_multimodal = True

    def predict(
        self,
        bgr_image: np.ndarray,
        lidar_points: Optional[np.ndarray] = None,
    ) -> DetectionResult:
        """Run lightweight CNN (or multimodal RGB+LiDAR) classification on a BGR frame."""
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

        if self.is_multimodal:
            raw_feats = extract_lidar_spatial_features(lidar_points)
            norm_feats = ((raw_feats - self.lidar_mean) / self.lidar_std).astype(np.float32)
            self.net.setInput(blob, 'rgb')
            self.net.setInput(norm_feats[np.newaxis, :], 'lidar_feats')
        else:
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


def detect_corrosion_cielab(
    bgr_image: np.ndarray,
    cfg: Optional[DetectorConfig] = None,
    min_cooccur_ratio: float = 0.0025,
    min_crack_ratio: float = 0.0010,
) -> DetectionResult:
    """Calibrated CIELAB corrosion (dark-brown + black) and dark-crack detector for oil_rig.

    Rejects bright orange splash_zone, clean green marine_growth pipes, anodes, and blue open water,
    while detecting both brown/black oxide corrosion and thin dark cracks embedded on green legs.
    """
    if cfg is None:
        cfg = DetectorConfig()
    if bgr_image is None or bgr_image.size == 0:
        return DetectionResult(defect_type='none', confidence=0.0)

    roi, x0, y0, full_w, full_h = _crop_inspection_roi(
        bgr_image, min(cfg.roi_margin_x, 0.08), min(cfg.roi_margin_y, 0.05)
    )
    total_pixels = float(roi.shape[0] * roi.shape[1])
    if total_pixels <= 0.0:
        return DetectionResult(defect_type='none', confidence=0.0)

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # 1. Calibrated oxide brown (L* in [16..48], a* in [130..146], b* in [134..150])
    brown_mask = (
        (l_ch >= 16) & (l_ch <= 48)
        & (a_ch >= 130) & (a_ch <= 146)
        & (b_ch >= 134) & (b_ch <= 150)
    ).astype(np.uint8) * 255

    # Calibrated dark/black pitting pixels (L* <= 28, excluding blue open water)
    black_mask = ((l_ch <= 28) & (b_ch >= 120)).astype(np.uint8) * 255

    black_dil = cv2.dilate(black_mask, np.ones((7, 7), np.uint8), iterations=1)
    cooccur_mask = cv2.bitwise_and(brown_mask, black_dil)
    cooccur_ratio = float(cv2.countNonZero(cooccur_mask)) / total_pixels

    if cooccur_ratio >= min_cooccur_ratio:
        conf = float(np.clip(0.55 + 0.45 * min(1.0, (cooccur_ratio - min_cooccur_ratio) / 0.025), 0.55, 0.99))
        if conf >= cfg.min_confidence:
            centroid = _mask_centroid_norm(cooccur_mask, x0, y0, full_w, full_h)
            return DetectionResult(
                defect_type='corrosion',
                confidence=conf,
                centroid_norm=centroid,
            )

    # 2. Thin dark crack embedded on submerged green pipe (L* <= 24 with strong blackhat contrast)
    k_bh = max(7, int(min(roi.shape[:2]) * 0.04) | 1)
    bh = cv2.morphologyEx(
        l_ch,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bh, k_bh)),
    )
    dark_slit = ((l_ch <= 24) & (bh >= 18)).astype(np.uint8) * 255
    green_pipe = (
        (l_ch >= 28) & (l_ch <= 105) & (a_ch <= 125) & (b_ch >= 132)
    ).astype(np.uint8) * 255
    green_dil = cv2.dilate(green_pipe, np.ones((9, 9), np.uint8), iterations=1)
    crack_mask = cv2.bitwise_and(dark_slit, green_dil)

    n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(crack_mask, connectivity=8)
    valid_px = 0
    best_area = 0
    best_centroid = (0.5, 0.5)
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh_box = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area >= 6 and max(bw, bh_box) >= 6:
            valid_px += area
            if area > best_area:
                best_area = area
                best_centroid = (
                    float(np.clip((x0 + centroids[i][0]) / max(float(full_w), 1.0), 0.0, 1.0)),
                    float(np.clip((y0 + centroids[i][1]) / max(float(full_h), 1.0), 0.0, 1.0)),
                )

    crack_ratio = float(valid_px) / total_pixels
    if crack_ratio >= min_crack_ratio:
        conf = float(np.clip(0.60 + 0.39 * min(1.0, (crack_ratio - min_crack_ratio) / 0.012), 0.60, 0.99))
        if conf >= cfg.min_confidence:
            return DetectionResult(
                defect_type='crack',
                confidence=conf,
                centroid_norm=best_centroid,
            )

    return DetectionResult(defect_type='none', confidence=0.0)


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


def _annotate_defect_snapshot(
    bgr_frame: np.ndarray,
    defect_type: str,
    confidence: float,
    centroid_norm: Tuple[float, float],
    standoff_m: float,
    source_tag: str = 'CAM',
) -> np.ndarray:
    """Draw classification label banner and target box on a BGR frame copy."""
    vis = bgr_frame.copy()
    h, w = vis.shape[:2]

    palette = {
        'crack': (48, 59, 255),       # Red (BGR)
        'corrosion': (0, 140, 255),   # Orange (BGR)
        'biofouling': (80, 200, 60),  # Green (BGR)
    }
    color = palette.get(defect_type, (255, 220, 0))

    # Draw bounding box around normalized defect centroid
    cx = int(np.clip((0.5 + float(centroid_norm[0])) * w, 30, w - 31))
    cy = int(np.clip((0.5 + float(centroid_norm[1])) * h, 45, h - 31))
    bw, bh = max(w // 8, 48), max(h // 8, 48)
    cv2.rectangle(vis, (cx - bw, cy - bh), (cx + bw, cy + bh), color, 3)
    cv2.drawMarker(vis, (cx, cy), color, cv2.MARKER_CROSS, 18, 2)

    # Top classification banner
    cv2.rectangle(vis, (0, 0), (w, 38), (18, 24, 30), -1)
    cv2.rectangle(vis, (0, 0), (10, 38), color, -1)
    label = f'[{source_tag}] {defect_type.upper()}  {confidence * 100:.0f}%  |  d={standoff_m:.2f}m'
    cv2.putText(vis, label, (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def resolve_default_onnx_path(model_filename: str = 'defect_cnn.onnx') -> Optional[Path]:
    """Resolve installed or source-tree models/<model_filename> path if available."""
    try:
        pkg_share = Path(get_package_share_directory('auv_perception_baseline'))
        installed = pkg_share / 'models' / model_filename
        if installed.exists():
            return installed
    except Exception:  # noqa: BLE001
        pass

    local_src = Path(__file__).resolve().parents[1] / 'models' / model_filename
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
        self.declare_parameter('inference_period_sec', 0.2)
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
        self.inference_period_ns = int(
            max(float(self.get_parameter('inference_period_sec').value), 0.0) * 1e9
        )
        self.default_standoff = float(self.get_parameter('default_standoff_distance').value)

        requested_backend = str(self.get_parameter('detector_backend').value).lower()
        cnn_model_param = str(self.get_parameter('cnn_model_path').value).strip()
        cnn_input_size = int(self.get_parameter('cnn_input_size').value)

        self.cnn_classifier: Optional[OnnxDefectClassifier] = None
        if requested_backend == 'cnn':
            if cnn_model_param:
                explicit = Path(cnn_model_param)
                model_path = explicit if explicit.exists() else resolve_default_onnx_path(cnn_model_param)
            else:
                model_path = resolve_default_onnx_path()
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
            self.active_backend = requested_backend or 'opencv'

        self.bridge = CvBridge()
        self._latest_standoff: float = self.default_standoff
        self._latest_odom: Optional[Odometry] = None
        self._latest_bgr_frame: Optional[np.ndarray] = None
        self._latest_lidar_pts: Optional[np.ndarray] = None
        self._last_lidar_pub_ns: int = 0
        self._last_snapshot_pub_ns: int = 0
        self._last_inference_ns: int = 0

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
        self.defect_snapshot_pub = self.create_publisher(Image, '/inspect_surface/snapshot', 10)

        self.get_logger().info(
            f'defect_detector_node ready (backend={self.active_backend}, '
            f'cam={cam_topic}, sonar={sonar_topic}, lidar={lidar_topic}, out={out_topic})'
        )

    def _publish_snapshot(
        self,
        bgr_frame: Optional[np.ndarray],
        defect_type: str,
        confidence: float,
        centroid_norm: Tuple[float, float],
        standoff_m: float,
        stamp,
        source_tag: str,
    ) -> None:
        if bgr_frame is None or defect_type == 'none':
            return
        now_ns = self.get_clock().now().nanoseconds
        if now_ns < self._last_snapshot_pub_ns:
            self._last_snapshot_pub_ns = 0
        if (now_ns - self._last_snapshot_pub_ns) < 600_000_000:  # ~1.6 Hz max so snapshot is readable
            return
        annotated_bgr = _annotate_defect_snapshot(
            bgr_frame, defect_type, confidence, centroid_norm, standoff_m, source_tag=source_tag
        )
        rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        snap_msg = self.bridge.cv2_to_imgmsg(rgb, encoding='rgb8')
        snap_msg.header.stamp = stamp
        snap_msg.header.frame_id = 'camera_link'
        self.defect_snapshot_pub.publish(snap_msg)
        self._last_snapshot_pub_ns = now_ns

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
            self._latest_lidar_pts = np.asarray(raw_pts, dtype=np.float32).reshape(-1, 3)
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
            self._publish_snapshot(
                self._latest_bgr_frame, defect_type, conf, (0.0, 0.0), standoff, out_msg.header.stamp, 'LiDAR'
            )
            self._last_lidar_pub_ns = now_ns
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f'Failed to parse /lidar/points PointCloud2: {exc}')

    def _on_image(self, msg: Image) -> None:
        try:
            bgr_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as exc:
            self.get_logger().warn(f'CvBridge error on /cam/rgb: {exc}')
            return
        self._latest_bgr_frame = bgr_frame

        now_ns = self.get_clock().now().nanoseconds
        if now_ns < self._last_inference_ns:
            self._last_inference_ns = 0
        if self.inference_period_ns > 0 and (now_ns - self._last_inference_ns) < self.inference_period_ns:
            return
        self._last_inference_ns = now_ns

        if self.active_backend.startswith('cielab'):
            result = detect_corrosion_cielab(bgr_frame, self.cfg)
        elif self.cnn_classifier is not None:
            result = self.cnn_classifier.predict(bgr_frame, lidar_points=self._latest_lidar_pts)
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
        self._publish_snapshot(
            bgr_frame,
            result.defect_type,
            result.confidence,
            result.centroid_norm,
            self._latest_standoff,
            out_msg.header.stamp,
            'CAM',
        )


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
