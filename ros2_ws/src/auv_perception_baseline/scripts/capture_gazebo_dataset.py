#!/usr/bin/env python3
"""Auto-capture a balanced underwater defect dataset directly from Gazebo (PIC: Anggota 4).

Reads ground-truth defect coordinates from auv_gazebo/config/defect_ground_truth.json,
launches submerged_pier.sdf headless with a 640x480 camera matching BlueROV2 Heavy optics
(HFOV=1.5708 rad), teleports the camera around each defect and defect-free surface via
/world/submerged_pier_inspection/set_pose, and saves labeled frames + manifest.csv.

Usage:
    source /opt/ros/<distro>/setup.bash
    python3 ros2_ws/src/auv_perception_baseline/scripts/capture_gazebo_dataset.py \
        --samples-per-class 300 \
        --output ros2_ws/src/auv_perception_baseline/dataset
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import Image


WORLD_NAME = 'submerged_pier_inspection'
CAMERA_MODEL_NAME = 'dataset_capture_cam'
CAMERA_TOPIC = '/dataset_capture/camera/image'
DEFECT_MODEL_INCLUDES = (
    'model://concrete_cracks',
    'model://marine_biofouling',
    'model://steel_corrosion',
)


@dataclass
class CaptureSample:
    """One camera pose target for Gazebo dataset capture."""

    label: str
    source_id: str
    structure: str
    standoff_m: float
    pos: Tuple[float, float, float]
    rpy: Tuple[float, float, float]


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """Convert Euler RPY (rad) to quaternion (x, y, z, w)."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def look_at_rpy(
    cam_pos: np.ndarray,
    target_pos: np.ndarray,
    roll_jitter: float = 0.0,
    pitch_jitter: float = 0.0,
    yaw_jitter: float = 0.0,
) -> Tuple[float, float, float]:
    """Compute camera RPY (+X optical axis) pointing from cam_pos toward target_pos."""
    delta = target_pos - cam_pos
    horiz = math.hypot(float(delta[0]), float(delta[1]))
    yaw = math.atan2(float(delta[1]), float(delta[0])) + yaw_jitter
    # Positive pitch tilts +X nose downward in ENU
    pitch = -math.atan2(float(delta[2]), max(horiz, 1e-6)) + pitch_jitter
    return (roll_jitter, pitch, yaw)


def build_defect_samples(
    gt: Dict,
    samples_per_class: int,
    rng: np.random.Generator,
) -> List[CaptureSample]:
    """Generate diverse 3D inspection viewpoints around all positive defects."""
    pier_xy = np.array(gt['pier']['center_m'][:2], dtype=np.float64)
    steel_xy = np.array(gt['steel_pile']['center_m'][:2], dtype=np.float64)

    by_class: Dict[str, List[Dict]] = {'crack': [], 'corrosion': [], 'biofouling': []}
    for d in gt['defects']:
        cls = d['class']
        if cls in by_class:
            by_class[cls].append(d)

    samples: List[CaptureSample] = []
    for cls, items in by_class.items():
        if not items:
            continue
        base_n = samples_per_class // len(items)
        rem = samples_per_class % len(items)

        for idx, defect in enumerate(items):
            count = base_n + (1 if idx < rem else 0)
            target = np.array(defect['position_m'], dtype=np.float64)
            structure = str(defect['structure'])
            axis_xy = steel_xy if 'steel' in structure else pier_xy

            radial = target[:2] - axis_xy
            r_norm = float(np.linalg.norm(radial))
            base_az = math.atan2(float(radial[1]), float(radial[0])) if r_norm > 1e-6 else math.pi

            # Tighter distance & angle envelope on narrow steel_pile so patch stays in ROI
            is_steel = 'steel' in structure
            d_min, d_max = (0.90, 1.75) if is_steel else (1.05, 1.95)
            az_spread = math.radians(18.0 if is_steel else 22.0)
            dz_spread = 0.16 if is_steel else 0.22
            yaw_jit_max = math.radians(7.0 if is_steel else 10.0)
            pitch_jit_max = math.radians(6.0 if is_steel else 8.0)
            roll_jit_max = math.radians(6.0)

            for _ in range(count):
                standoff = float(rng.uniform(d_min, d_max))
                az = base_az + float(rng.uniform(-az_spread, az_spread))
                dz = float(rng.uniform(-dz_spread, dz_spread))

                cam_x = float(target[0]) + standoff * math.cos(az)
                cam_y = float(target[1]) + standoff * math.sin(az)
                cam_z = float(np.clip(target[2] + dz, -7.2, -1.2))
                cam_pos = np.array([cam_x, cam_y, cam_z], dtype=np.float64)

                rpy = look_at_rpy(
                    cam_pos,
                    target,
                    roll_jitter=float(rng.uniform(-roll_jit_max, roll_jit_max)),
                    pitch_jitter=float(rng.uniform(-pitch_jit_max, pitch_jit_max)),
                    yaw_jitter=float(rng.uniform(-yaw_jit_max, yaw_jit_max)),
                )
                samples.append(
                    CaptureSample(
                        label=cls,
                        source_id=str(defect['id']),
                        structure=structure,
                        standoff_m=standoff,
                        pos=(cam_x, cam_y, cam_z),
                        rpy=rpy,
                    )
                )
    return samples


def build_negative_samples(
    gt: Dict,
    num_samples: int,
    rng: np.random.Generator,
) -> List[CaptureSample]:
    """Generate clean negative viewpoints (clean concrete, clean steel, water/seabed)."""
    pier_center = np.array(gt['pier']['center_m'], dtype=np.float64)
    pier_r = float(gt['pier']['shaft_radius_m'])
    steel_center = np.array(gt['steel_pile']['center_m'], dtype=np.float64)
    steel_r = float(gt['steel_pile']['radius_m'])

    n_concrete = int(num_samples * 0.48)
    n_steel = int(num_samples * 0.34)
    n_open = num_samples - n_concrete - n_steel

    samples: List[CaptureSample] = []

    # 1. Clean concrete pier around full 360 deg and varied depths
    for i in range(n_concrete):
        az = float(rng.uniform(-math.pi, math.pi))
        z_surf = float(rng.uniform(-6.6, -2.0))
        standoff = float(rng.uniform(1.05, 2.00))
        surf = np.array([
            pier_center[0] + pier_r * math.cos(az),
            pier_center[1] + pier_r * math.sin(az),
            z_surf,
        ], dtype=np.float64)
        cam_pos = np.array([
            surf[0] + standoff * math.cos(az),
            surf[1] + standoff * math.sin(az),
            float(np.clip(z_surf + rng.uniform(-0.25, 0.25), -7.2, -1.2)),
        ], dtype=np.float64)
        rpy = look_at_rpy(
            cam_pos,
            surf,
            roll_jitter=float(rng.uniform(-0.10, 0.10)),
            pitch_jitter=float(rng.uniform(-0.14, 0.14)),
            yaw_jitter=float(rng.uniform(-0.18, 0.18)),
        )
        samples.append(
            CaptureSample(
                label='none',
                source_id=f'clean_concrete_{i % 6:02d}',
                structure='submerged_pier.shaft',
                standoff_m=standoff,
                pos=(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])),
                rpy=rpy,
            )
        )

    # 2. Clean steel pile around full 360 deg and varied depths
    for i in range(n_steel):
        az = float(rng.uniform(-math.pi, math.pi))
        z_surf = float(rng.uniform(-6.6, -2.0))
        standoff = float(rng.uniform(0.95, 1.85))
        surf = np.array([
            steel_center[0] + steel_r * math.cos(az),
            steel_center[1] + steel_r * math.sin(az),
            z_surf,
        ], dtype=np.float64)
        cam_pos = np.array([
            surf[0] + standoff * math.cos(az),
            surf[1] + standoff * math.sin(az),
            float(np.clip(z_surf + rng.uniform(-0.20, 0.20), -7.2, -1.2)),
        ], dtype=np.float64)
        rpy = look_at_rpy(
            cam_pos,
            surf,
            roll_jitter=float(rng.uniform(-0.10, 0.10)),
            pitch_jitter=float(rng.uniform(-0.12, 0.12)),
            yaw_jitter=float(rng.uniform(-0.14, 0.14)),
        )
        samples.append(
            CaptureSample(
                label='none',
                source_id=f'clean_steel_{i % 6:02d}',
                structure='steel_pile',
                standoff_m=standoff,
                pos=(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])),
                rpy=rpy,
            )
        )

    # 3. Open water and seabed views looking away from structures
    for i in range(n_open):
        cam_pos = np.array([
            float(rng.uniform(-3.0, 0.0)),
            float(rng.uniform(-4.0, 4.0)),
            float(rng.uniform(-7.0, -2.0)),
        ], dtype=np.float64)
        yaw = float(rng.uniform(math.pi * 0.65, math.pi * 1.35))
        pitch = float(rng.uniform(-0.20, 0.45))
        roll = float(rng.uniform(-0.10, 0.10))
        samples.append(
            CaptureSample(
                label='none',
                source_id=f'open_water_{i % 4:02d}',
                structure='water_seabed',
                standoff_m=6.0,
                pos=(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])),
                rpy=(roll, pitch, yaw),
            )
        )

    return samples


def prepare_capture_world(base_world_path: Path, strip_defects: bool) -> Path:
    """Create a temporary world SDF with the static capture camera model injected."""
    text = base_world_path.read_text(encoding='utf-8')
    if strip_defects:
        lines = [
            line
            for line in text.splitlines()
            if not any(inc in line for inc in DEFECT_MODEL_INCLUDES)
        ]
        text = '\n'.join(lines)

    cam_sdf = f"""
    <model name="{CAMERA_MODEL_NAME}">
      <static>true</static>
      <pose>0.95 0.0 -3.65 0 0 0</pose>
      <link name="link">
        <sensor name="camera_sensor" type="camera">
          <topic>{CAMERA_TOPIC}</topic>
          <update_rate>30</update_rate>
          <always_on>1</always_on>
          <camera>
            <horizontal_fov>1.5708</horizontal_fov>
            <image>
              <width>640</width>
              <height>480</height>
              <format>R8G8B8</format>
            </image>
            <clip>
              <near>0.10</near>
              <far>20.0</far>
            </clip>
          </camera>
        </sensor>
      </link>
    </model>
"""
    if '</world>' not in text:
        raise RuntimeError(f'Invalid world SDF: missing </world> in {base_world_path}')
    patched = text.replace('</world>', cam_sdf + '\n  </world>', 1)

    tmp = tempfile.NamedTemporaryFile(
        mode='w',
        suffix='_capture.sdf',
        prefix='auv_dataset_',
        delete=False,
        encoding='utf-8',
    )
    tmp.write(patched)
    tmp.close()
    return Path(tmp.name)


class GazeboCaptureClient(Node):
    """ROS 2 client that moves the Gazebo camera via SetEntityPose and records fresh frames."""

    def __init__(self) -> None:
        super().__init__('gazebo_dataset_capture_client')
        self.bridge = CvBridge()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_count: int = 0
        self.create_subscription(Image, CAMERA_TOPIC, self._on_image, qos_profile_sensor_data)
        self.pose_client = self.create_client(
            SetEntityPose, f'/world/{WORLD_NAME}/set_pose'
        )

    def _on_image(self, msg: Image) -> None:
        self._latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self._frame_count += 1

    def wait_ready(self, timeout_sec: float = 20.0) -> None:
        if not self.pose_client.wait_for_service(timeout_sec=timeout_sec):
            raise RuntimeError(f'Service /world/{WORLD_NAME}/set_pose did not become available')
        t0 = time.monotonic()
        while self._frame_count < 2 and (time.monotonic() - t0) < timeout_sec:
            rclpy.spin_once(self, timeout_sec=0.05)
        if self._frame_count < 2:
            raise RuntimeError(f'No camera frames received on {CAMERA_TOPIC}')

    def capture_pose(
        self,
        pos: Tuple[float, float, float],
        rpy: Tuple[float, float, float],
        settle_frames: int = 2,
    ) -> np.ndarray:
        req = SetEntityPose.Request()
        req.entity.name = CAMERA_MODEL_NAME
        req.entity.type = 2  # MODEL
        req.pose.position.x = float(pos[0])
        req.pose.position.y = float(pos[1])
        req.pose.position.z = float(pos[2])
        qx, qy, qz, qw = rpy_to_quat(*rpy)
        req.pose.orientation.x = qx
        req.pose.orientation.y = qy
        req.pose.orientation.z = qz
        req.pose.orientation.w = qw

        future = self.pose_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        resp = future.result()
        if resp is None or not resp.success:
            raise RuntimeError(f'SetEntityPose failed for pos={pos}')

        target_count = self._frame_count + max(settle_frames, 1)
        t0 = time.monotonic()
        while self._frame_count < target_count and (time.monotonic() - t0) < 5.0:
            rclpy.spin_once(self, timeout_sec=0.01)

        if self._latest_frame is None:
            raise RuntimeError('Camera frame buffer unexpectedly empty')
        return self._latest_frame.copy()


def run_capture_pass(
    world_path: Path,
    models_dir: Path,
    samples: List[CaptureSample],
    output_dir: Path,
    strip_defects: bool,
    jpeg_quality: int,
    start_index: int,
) -> List[Dict[str, object]]:
    """Launch Gazebo + ros_gz_bridge for one pass and capture all requested viewpoints."""
    tmp_world = prepare_capture_world(world_path, strip_defects=strip_defects)
    env = os.environ.copy()
    existing_res = env.get('GZ_SIM_RESOURCE_PATH', '')
    env['GZ_SIM_RESOURCE_PATH'] = (
        f'{models_dir}:{existing_res}' if existing_res else str(models_dir)
    )

    gz_proc = subprocess.Popen(
        ['gz', 'sim', '-s', '-r', str(tmp_world)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    bridge_proc = subprocess.Popen(
        [
            'ros2',
            'run',
            'ros_gz_bridge',
            'parameter_bridge',
            f'{CAMERA_TOPIC}@sensor_msgs/msg/Image[gz.msgs.Image',
            f'/world/{WORLD_NAME}/set_pose@ros_gz_interfaces/srv/SetEntityPose',
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    rows: List[Dict[str, object]] = []
    node: Optional[GazeboCaptureClient] = None
    try:
        rclpy.init()
        node = GazeboCaptureClient()
        node.wait_ready(timeout_sec=25.0)

        t_start = time.monotonic()
        for offset, sample in enumerate(samples):
            frame = node.capture_pose(sample.pos, sample.rpy, settle_frames=2)
            cls_dir = output_dir / sample.label
            cls_dir.mkdir(parents=True, exist_ok=True)
            img_idx = start_index + offset
            rel_path = f'{sample.label}/{sample.label}_{sample.source_id}_{img_idx:04d}.jpg'
            full_path = output_dir / rel_path
            cv2.imwrite(str(full_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])

            rows.append({
                'image_path': rel_path,
                'label': sample.label,
                'source_id': sample.source_id,
                'structure': sample.structure,
                'standoff_m': round(sample.standoff_m, 4),
                'x': round(sample.pos[0], 4),
                'y': round(sample.pos[1], 4),
                'z': round(sample.pos[2], 4),
                'roll': round(sample.rpy[0], 4),
                'pitch': round(sample.rpy[1], 4),
                'yaw': round(sample.rpy[2], 4),
            })

            if (offset + 1) % 100 == 0 or (offset + 1) == len(samples):
                elapsed = time.monotonic() - t_start
                rate = (offset + 1) / max(elapsed, 1e-6)
                tag = 'negative' if strip_defects else 'positive'
                print(
                    f'[{tag}] captured {offset + 1}/{len(samples)} frames '
                    f'({rate:.1f} frames/s)',
                    flush=True,
                )
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        bridge_proc.terminate()
        gz_proc.terminate()
        try:
            bridge_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            bridge_proc.kill()
        try:
            gz_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            gz_proc.kill()
        tmp_world.unlink(missing_ok=True)

    return rows


def main() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    default_gt = repo_root / 'ros2_ws' / 'src' / 'auv_gazebo' / 'config' / 'defect_ground_truth.json'
    default_world = repo_root / 'ros2_ws' / 'src' / 'auv_gazebo' / 'worlds' / 'submerged_pier.sdf'
    default_models = repo_root / 'ros2_ws' / 'src' / 'auv_gazebo' / 'models'
    default_out = Path(__file__).resolve().parents[1] / 'dataset'

    parser = argparse.ArgumentParser(description='Auto-capture Gazebo underwater defect dataset')
    parser.add_argument('--ground-truth', type=Path, default=default_gt)
    parser.add_argument('--world', type=Path, default=default_world)
    parser.add_argument('--models', type=Path, default=default_models)
    parser.add_argument('--output', type=Path, default=default_out)
    parser.add_argument('--samples-per-class', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--jpeg-quality', type=int, default=95)
    args = parser.parse_args()

    gt = json.loads(args.ground_truth.read_text(encoding='utf-8'))
    rng = np.random.default_rng(args.seed)

    pos_samples = build_defect_samples(gt, args.samples_per_class, rng)
    neg_samples = build_negative_samples(gt, args.samples_per_class, rng)

    args.output.mkdir(parents=True, exist_ok=True)
    print(
        f'Starting Gazebo auto-capture: {len(pos_samples)} defect frames + '
        f'{len(neg_samples)} clean negative frames -> {args.output}',
        flush=True,
    )

    pos_rows = run_capture_pass(
        args.world,
        args.models,
        pos_samples,
        args.output,
        strip_defects=False,
        jpeg_quality=args.jpeg_quality,
        start_index=0,
    )
    neg_rows = run_capture_pass(
        args.world,
        args.models,
        neg_samples,
        args.output,
        strip_defects=True,
        jpeg_quality=args.jpeg_quality,
        start_index=len(pos_rows),
    )

    all_rows = pos_rows + neg_rows
    manifest_path = args.output / 'manifest.csv'
    fieldnames = [
        'image_path', 'label', 'source_id', 'structure', 'standoff_m',
        'x', 'y', 'z', 'roll', 'pitch', 'yaw',
    ]
    with manifest_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    counts: Dict[str, int] = {}
    for row in all_rows:
        lbl = str(row['label'])
        counts[lbl] = counts.get(lbl, 0) + 1

    summary = {
        'total_frames': len(all_rows),
        'class_counts': counts,
        'seed': args.seed,
        'world': str(args.world.name),
        'resolution': [640, 480],
    }
    (args.output / 'dataset_summary.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8'
    )
    print(f'Capture complete: {json.dumps(summary)}', flush=True)


if __name__ == '__main__':
    main()
